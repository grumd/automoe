// kernels::vision: the ops of the Qwen4 vision tower (layer norm, tanh GELU, patch embed, learned position resize,
// vision RoPE, dense attention). The math is copied from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit
// c59af87cb91392d754ec61674829e3cd2644682c: ggml/src/ggml-cuda/norm.cu (norm_f32), unary.cuh
// (ggml_cuda_op_gelu_single), rope.cu (rope_vision), ggml/src/ggml-cpu/ops.cpp (interpolate), tools/mtmd/models/
// qwen3vl.cpp and tools/mtmd/mtmd-graph.cpp. MIT license, Copyright (c) 2023-2026 The ggml authors.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/quant/common.cuh"
#include "kernels/vision.h"
#include "kernels/vision_attn.cuh"

#include <algorithm>
#include <cmath>
#include <mutex>

namespace am::kernels {

namespace {

// The dynamic shared memory a block may use without opting in, as in float/gemm.cu.
constexpr int kSmemNoOptIn = 48 * 1024;
constexpr int kBlockSize = 256;

bool aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15) == 0;
}

__device__ __forceinline__ int64_t clamp_i64(int64_t v, int64_t lo, int64_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ float clamp_f32(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// ---------------------------------------------------------------------------------------------------------------------
// layer_norm

__global__ void k_layer_norm(const float* __restrict__ x, const float* __restrict__ weight,
                             const float* __restrict__ bias, float* __restrict__ out, int n_cols, float eps) {
    __shared__ float s_sum[kBlockSize / WARP_SIZE];
    __shared__ float s_sq[kBlockSize / WARP_SIZE];
    __shared__ float s_stats[2];

    const int64_t row = blockIdx.x;
    const float* xr = x + row * n_cols;
    float* dr = out + row * n_cols;
    const int tid = int(threadIdx.x);

    float sum = 0.0f, sq = 0.0f;
    for (int c = tid; c < n_cols; c += kBlockSize) {
        const float v = xr[c];
        sum += v;
        sq = fmaf(v, v, sq);
    }
    sum = warp_reduce_sum(sum);
    sq = warp_reduce_sum(sq);
    constexpr int kWarps = kBlockSize / WARP_SIZE;
    if (tid % WARP_SIZE == 0) {
        s_sum[tid / WARP_SIZE] = sum;
        s_sq[tid / WARP_SIZE] = sq;
    }
    __syncthreads();
    if (tid < WARP_SIZE) {
        sum = tid < kWarps ? s_sum[tid] : 0.0f;
        sq = tid < kWarps ? s_sq[tid] : 0.0f;
        sum = warp_reduce_sum(sum);
        sq = warp_reduce_sum(sq);
    }
    if (tid == 0) {
        const float mean = sum / float(n_cols);
        const float var = sq / float(n_cols) - mean * mean;
        s_stats[0] = mean;
        s_stats[1] = rsqrtf(var + eps);
    }
    __syncthreads();
    const float mean = s_stats[0], inv = s_stats[1];
    for (int c = tid; c < n_cols; c += kBlockSize) {
        const float v = (xr[c] - mean) * inv * weight[c];
        dr[c] = bias != nullptr ? v + bias[c] : v;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// tanh GELU

__device__ __forceinline__ float gelu_tanh_f32(float v) {
    constexpr float kCoefA = 0.044715f;
    constexpr float kSqrt2OverPi = 0.79788456080286535587989211986876f;
    return 0.5f * v * (1.0f + tanhf(kSqrt2OverPi * v * (1.0f + kCoefA * v * v)));
}

__global__ void k_gelu(const float4* __restrict__ x, float4* __restrict__ out, int64_t n4) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4)
        return;
    const float4 v = x[i];
    out[i] = make_float4(gelu_tanh_f32(v.x), gelu_tanh_f32(v.y), gelu_tanh_f32(v.z), gelu_tanh_f32(v.w));
}

__global__ void k_gelu_scalar(const float* __restrict__ x, float* __restrict__ out, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = gelu_tanh_f32(x[i]);
}

// ---------------------------------------------------------------------------------------------------------------------
// patch embed: fold the two temporal conv halves, gather patches, matmul, add the bias

__device__ __forceinline__ float load_any(QuantType type, const void* p, int64_t i) {
    switch (type) {
    case QuantType::F32:
        return static_cast<const float*>(p)[i];
    case QuantType::F16:
        return __half2float(static_cast<const __half*>(p)[i]);
    case QuantType::BF16:
        return __bfloat162float(static_cast<const nv_bfloat16*>(p)[i]);
    default:
        return 0.0f;
    }
}

__global__ void k_patch_fold(QuantType type, const void* w0, const void* w1, float* folded, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n)
        folded[i] = load_any(type, w0, i) + load_any(type, w1, i);
}

// One thread per (token, patch row): copies `patch` pixels of one (ic, kh) row of the patch vector.
__global__ void k_patch_gather(const float* __restrict__ raw, float* __restrict__ patch_vec, int64_t nx, int64_t ny,
                               int patch, int64_t t0, int64_t n_tokens) {
    const int64_t rows = 3 * patch; // (ic, kh) rows of one patch vector
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_tokens * rows)
        return;
    const int64_t t = idx / rows, r = idx - t * rows;
    const int ic = int(r) / patch, kh = int(r) % patch;
    const int64_t y = (t0 + t) / nx, x = (t0 + t) - y * nx;
    const float* src = raw + (int64_t(ic) * (ny * patch) + y * patch + kh) * (nx * patch) + x * patch;
    float* dst = patch_vec + t * rows * patch + r * patch;
    for (int i = 0; i < patch; ++i)
        dst[i] = src[i];
}

__global__ void k_add_bias(float* __restrict__ out, const float* __restrict__ bias, int64_t n_cols) {
    // Tokens on x and columns on y: a block grid's y dimension is capped at 65,535 but a large image has more patches.
    const int64_t o = int64_t(blockIdx.y) * blockDim.x + threadIdx.x;
    const int64_t t = blockIdx.x;
    if (o < n_cols)
        out[t * n_cols + o] += bias[o];
}

__global__ void k_patch_merge_reorder(const float* __restrict__ src, float* __restrict__ dst, int64_t nx,
                                     int64_t n_embd) {
    const int64_t t = blockIdx.x; // destination row: image token t/4, sub-patch (dx, dy) = (t&1, (t>>1)&1)
    const int64_t i = t >> 2;
    const int64_t tx = i % nx, ty = i / nx;
    const int64_t r = (2 * ty + ((t >> 1) & 1)) * (2 * nx) + 2 * tx + (t & 1);
    const float* s = src + r * n_embd;
    float* d = dst + t * n_embd;
    for (int64_t c = threadIdx.x; c < n_embd; c += blockDim.x)
        d[c] = s[c];
}

// ---------------------------------------------------------------------------------------------------------------------
// learned position-embedding resize (bilinear, align corners)

// ggml's per-axis source coordinate: sf = (out - 1) / (in - 1) under align-corners (else out / in), coordinate i / sf.
// Both divisions are IEEE even under -use_fast_math: the compiler's fast reciprocal would make an identity resize
// (out == in) land a few ulp off the source instead of exactly on it.
__device__ __forceinline__ void resize_axis(int i, int out, int in, int& i0, int& i1, float& f) {
    const float sf = out > 1 && in > 1 ? __fdiv_rn(float(out - 1), float(in - 1)) : __fdiv_rn(float(out), float(in));
    const float v = __fdiv_rn(float(i), sf);
    int64_t v0 = int64_t(floorf(v));
    int64_t v1 = v0 + 1;
    v0 = clamp_i64(v0, 0, in - 1);
    v1 = clamp_i64(v1, 0, in - 1);
    const float d = clamp_f32(v - float(v0), 0.0f, 1.0f);
    i0 = int(v0);
    i1 = int(v1);
    f = d;
}

__global__ void k_pos_resize(const float* __restrict__ pos, float* __restrict__ out, int grid, int nx, int ny,
                             int n_embd) {
    const int64_t t = blockIdx.x;
    const int64_t ox = t % nx, oy = t / nx;
    int x0, x1, y0, y1;
    float dx, dy;
    resize_axis(int(ox), nx, grid, x0, x1, dx);
    resize_axis(int(oy), ny, grid, y0, y1, dy);

    const float* p00 = pos + (int64_t(y0) * grid + x0) * n_embd;
    const float* p10 = pos + (int64_t(y0) * grid + x1) * n_embd;
    const float* p01 = pos + (int64_t(y1) * grid + x0) * n_embd;
    const float* p11 = pos + (int64_t(y1) * grid + x1) * n_embd;
    float* dr = out + t * n_embd;
    const float w00 = (1.0f - dx) * (1.0f - dy), w10 = dx * (1.0f - dy);
    const float w01 = (1.0f - dx) * dy, w11 = dx * dy;
    for (int c = int(threadIdx.x); c < n_embd; c += kBlockSize)
        dr[c] = p00[c] * w00 + p10[c] * w10 + p01[c] * w01 + p11[c] * w11;
}

// ---------------------------------------------------------------------------------------------------------------------
// vision RoPE

__global__ void k_rope_vision(const float* __restrict__ x, const int32_t* __restrict__ positions,
                              float* __restrict__ out, int n_heads, int head_dim, int rope_dims, int section_y,
                              int64_t n_tokens, float theta_scale) {
    const int p = int(blockIdx.y) * int(blockDim.x) + int(threadIdx.x);
    if (p >= rope_dims)
        return;
    const int64_t row = blockIdx.x;
    const int64_t tok = row / n_heads;

    const int sector = p % rope_dims;
    const int exponent = sector < section_y ? sector : sector - section_y;
    const int32_t pos = sector < section_y ? positions[tok] : positions[n_tokens + tok];
    const float theta = float(pos) * powf(theta_scale, float(exponent));
    const float cos_t = cosf(theta);
    const float sin_t = sinf(theta);

    const float* xr = x + row * head_dim;
    float* dr = out + row * head_dim;
    const float x0 = xr[p];
    const float x1 = xr[p + rope_dims];
    dr[p] = x0 * cos_t - x1 * sin_t;
    dr[p + rope_dims] = x0 * sin_t + x1 * cos_t;
}

// ---------------------------------------------------------------------------------------------------------------------
// dense attention: the fp32 SM 7.5 path (attention_dense) and the vision attention dispatch

constexpr int kAttnWarps = 8;          // warps per block
constexpr int kAttnQueriesPerWarp = 8; // queries the online softmax of one warp carries
constexpr int kAttnBlockQueries = kAttnWarps * kAttnQueriesPerWarp;
constexpr int kAttnSlack = WARP_SIZE; // floats past the last staged row, so the padded lane reads stay finite
constexpr float kAttnNegInf = -1.0e38f;

int attn_key_tile(int64_t head_dim) {
    int kt = 64;
    while (kt > 8 && (2 * int64_t(kt) * head_dim + kAttnSlack) * int64_t(sizeof(float)) > kSmemNoOptIn)
        kt /= 2;
    if ((2 * int64_t(kt) * head_dim + kAttnSlack) * int64_t(sizeof(float)) > kSmemNoOptIn)
        fatal("attention_dense: head_dim {} leaves no room for a key tile in {} bytes", head_dim, kSmemNoOptIn);
    return kt;
}

// One warp per kAttnQueriesPerWarp queries. A query's running (max, sum, weighted V) is merged with a per-tile partial
// after each staged K/V tile: the tile's own chain is at most key_tile adds and only one merge per tile reaches the
// running value, so the fp32 accumulation error stays at eps * sqrt(tiles) rather than the eps * sqrt(tokens) of a
// per-key online update. All lanes of a warp hold the same score after the reduction, so the branch below does not
// diverge.
// SM 7.5 only: attention_dense_tc (SM 8.0+) needs Ampere's m16n8k16 f16 MMA and its half2 accumulator.
template <int NSLOTS>
__global__ void k_attention_dense(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                                  float* __restrict__ out, int n_tokens, int n_heads, int head_dim, int key_tile,
                                  float scale) {
    constexpr int QW = kAttnQueriesPerWarp;
    const int lane = int(threadIdx.x), warp = int(threadIdx.y);
    const int tid = warp * WARP_SIZE + lane;
    const int head = int(blockIdx.y);
    const int64_t q0 = (int64_t(blockIdx.x) * kAttnWarps + warp) * QW;

    extern __shared__ float smem[];
    float* const sk = smem;                                // [key_tile][head_dim]
    float* const sv = smem + int64_t(key_tile) * head_dim; // [key_tile][head_dim]
    // Zero the staging buffer once per block. A lane of the last slot reads up to 31 floats past its row, i.e. into
    // the next row, and every tile but the last stages all of its rows -- but a first tile that is already partial
    // (fewer tokens than key_tile, e.g. a 96x96 image's 36 patches) would read a row no launch here wrote, which may
    // hold -inf or NaN left by the previous kernel on this SM. Wiping those bytes keeps the read finite; the lanes
    // carry a zero q, so it adds nothing to the score.
    for (int i = tid; i < 2 * key_tile * head_dim + kAttnSlack; i += WARP_SIZE * kAttnWarps)
        smem[i] = 0.0f;
    __syncthreads();

    float qv[QW][NSLOTS];
    float m[QW], l[QW], acc[QW][NSLOTS];
#pragma unroll
    for (int w = 0; w < QW; ++w) {
        const int64_t tok = q0 + w;
        const bool valid = tok < n_tokens;
#pragma unroll
        for (int j = 0; j < NSLOTS; ++j) {
            const int d = j * WARP_SIZE + lane;
            qv[w][j] = valid && d < head_dim ? q[(tok * n_heads + head) * head_dim + d] : 0.0f;
            acc[w][j] = 0.0f;
        }
        m[w] = kAttnNegInf;
        l[w] = 0.0f;
    }

    for (int64_t t0 = 0; t0 < n_tokens; t0 += key_tile) {
        const int kt = int(n_tokens - t0 < key_tile ? n_tokens - t0 : key_tile);
        for (int r = warp; r < kt; r += kAttnWarps) {
            const int64_t g = ((t0 + r) * n_heads + head) * head_dim;
            float* const kd = sk + int64_t(r) * head_dim;
            float* const vd = sv + int64_t(r) * head_dim;
            for (int c = lane; c < head_dim; c += WARP_SIZE) {
                kd[c] = k[g + c];
                vd[c] = v[g + c];
            }
        }
        __syncthreads();

        float mt[QW], lt[QW], ta[QW][NSLOTS];
#pragma unroll
        for (int w = 0; w < QW; ++w) {
            mt[w] = kAttnNegInf;
            lt[w] = 0.0f;
#pragma unroll
            for (int j = 0; j < NSLOTS; ++j)
                ta[w][j] = 0.0f;
        }
        for (int ki = 0; ki < kt; ++ki) {
            const float* const kr = sk + int64_t(ki) * head_dim;
            const float* const vr = sv + int64_t(ki) * head_dim;
            float kreg[NSLOTS], vreg[NSLOTS];
#pragma unroll
            for (int j = 0; j < NSLOTS; ++j) {
                kreg[j] = kr[j * WARP_SIZE + lane];
                vreg[j] = vr[j * WARP_SIZE + lane];
            }
            // Queries past n_tokens have a zero q, so their scores are 0 and nothing is written for them.
#pragma unroll
            for (int w = 0; w < QW; ++w) {
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < NSLOTS; ++j)
                    dot = fmaf(qv[w][j], kreg[j], dot);
                const float s = warp_reduce_sum(dot) * scale;
                float p;
                if (s > mt[w]) {
                    const float a = expf(mt[w] - s);
                    lt[w] *= a;
#pragma unroll
                    for (int j = 0; j < NSLOTS; ++j)
                        ta[w][j] *= a;
                    mt[w] = s;
                    p = 1.0f;
                } else {
                    p = expf(s - mt[w]);
                }
                lt[w] += p;
#pragma unroll
                for (int j = 0; j < NSLOTS; ++j)
                    ta[w][j] = fmaf(p, vreg[j], ta[w][j]);
            }
        }
#pragma unroll
        for (int w = 0; w < QW; ++w) {
            const float mn = fmaxf(m[w], mt[w]);
            const float a = expf(m[w] - mn), b = expf(mt[w] - mn);
            l[w] = l[w] * a + lt[w] * b;
#pragma unroll
            for (int j = 0; j < NSLOTS; ++j)
                acc[w][j] = acc[w][j] * a + ta[w][j] * b;
            m[w] = mn;
        }
        __syncthreads();
    }

#pragma unroll
    for (int w = 0; w < QW; ++w) {
        const int64_t tok = q0 + w;
        if (tok >= n_tokens)
            break;
        float* const dr = out + (tok * n_heads + head) * head_dim;
        const float inv_l = l[w] > 0.0f ? 1.0f / l[w] : 0.0f;
#pragma unroll
        for (int j = 0; j < NSLOTS; ++j) {
            const int d = j * WARP_SIZE + lane;
            if (d < head_dim)
                dr[d] = acc[w][j] * inv_l;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// F32 -> F16

__global__ void k_f32_to_f16(const float2* __restrict__ x, __half2* __restrict__ out, int64_t n2) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n2)
        out[i] = __float22half2_rn(x[i]);
}

__global__ void k_f32_to_f16_scalar(const float* __restrict__ x, __half* __restrict__ out, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = __float2half_rn(x[i]);
}

} // namespace

void layer_norm(const float* x, const float* weight, const float* bias, float* out, int64_t n_rows, int64_t n_cols,
                float eps, cudaStream_t stream) {
    if (n_rows <= 0)
        return;
    if (n_cols <= 0 || n_cols > INT32_MAX)
        fatal("layer_norm: invalid n_cols {}", n_cols);
    if (eps < 0.0f)
        fatal("layer_norm: negative eps {}", eps);
    k_layer_norm<<<unsigned(n_rows), kBlockSize, 0, stream>>>(x, weight, bias, out, int(n_cols), eps);
    gpu::check_last_error("layer_norm");
}

void gelu_tanh(const float* x, float* out, int64_t n, cudaStream_t stream) {
    if (n <= 0)
        return;
    if (n % 4 == 0 && aligned16(x) && aligned16(out)) {
        const int64_t n4 = n / 4;
        const int64_t blocks = (n4 + kBlockSize - 1) / kBlockSize;
        k_gelu<<<unsigned(blocks), kBlockSize, 0, stream>>>(reinterpret_cast<const float4*>(x),
                                                            reinterpret_cast<float4*>(out), n4);
    } else {
        const int64_t blocks = (n + kBlockSize - 1) / kBlockSize;
        k_gelu_scalar<<<unsigned(blocks), kBlockSize, 0, stream>>>(x, out, n);
    }
    gpu::check_last_error("gelu_tanh");
}

void add_bias(float* out, const float* bias, int64_t n_rows, int64_t n_cols, cudaStream_t stream) {
    if (n_rows <= 0 || n_cols <= 0)
        return;
    if (n_cols > INT32_MAX)
        fatal("add_bias: invalid n_cols {}", n_cols);
    const dim3 grid(unsigned(n_rows), unsigned((n_cols + kBlockSize - 1) / kBlockSize), 1);
    k_add_bias<<<grid, kBlockSize, 0, stream>>>(out, bias, n_cols);
    gpu::check_last_error("add_bias");
}

void patch_merge_reorder(const float* src, float* dst, int64_t nx, int64_t ny, int64_t n_embd, cudaStream_t stream) {
    if (nx <= 0 || ny <= 0 || n_embd <= 0)
        return;
    if (n_embd > INT32_MAX)
        fatal("patch_merge_reorder: invalid n_embd {}", n_embd);
    k_patch_merge_reorder<<<unsigned(4 * nx * ny), kBlockSize, 0, stream>>>(src, dst, nx, n_embd);
    gpu::check_last_error("patch_merge_reorder");
}

void patch_embed_fold(QuantType type, const void* w0, const void* w1, float* folded, int64_t n_out, int64_t patch,
                      cudaStream_t stream) {
    if (n_out <= 0)
        return;
    if (type != QuantType::F32 && type != QuantType::F16 && type != QuantType::BF16)
        fatal("patch_embed_fold: unsupported type {}", quant_info(type)->name);
    const int64_t n = n_out * patch * patch * 3;
    const int64_t blocks = (n + kBlockSize - 1) / kBlockSize;
    k_patch_fold<<<unsigned(blocks), kBlockSize, 0, stream>>>(type, w0, w1, folded, n);
    gpu::check_last_error("patch_embed_fold");
}

size_t patch_embed_workspace_bytes(int64_t patch, int64_t n_tokens) {
    if (n_tokens <= 0)
        return 0;
    if (patch <= 0)
        fatal("patch_embed: invalid patch {}", patch);
    return size_t(std::min(n_tokens, kPatchEmbedChunk)) * size_t(3 * patch * patch) * sizeof(float);
}

void patch_embed(const float* raw, const float* folded, const float* bias, float* out, int64_t nx, int64_t ny,
                 int64_t patch, int64_t n_out, Workspace ws, cudaStream_t stream) {
    const int64_t n_tokens = nx * ny;
    if (n_tokens <= 0 || n_out <= 0)
        return;
    const int64_t n_in = 3 * patch * patch;
    if (n_in % 16 != 0)
        fatal("patch_embed: patch {} gives a row of {} values, not a multiple of 16", patch, n_in);
    const int64_t chunk = std::min(n_tokens, kPatchEmbedChunk);
    const size_t need = patch_embed_workspace_bytes(patch, n_tokens);
    if (ws.data == nullptr || ws.bytes < need)
        fatal("patch_embed: workspace of {} bytes, needs {}", ws.bytes, need);
    const WeightView w{folded, QuantType::F32, n_in, n_out, uint64_t(n_in) * sizeof(float)};

    auto* patch_vec = static_cast<float*>(ws.data);
    for (int64_t t0 = 0; t0 < n_tokens; t0 += chunk) {
        const int64_t n = std::min(chunk, n_tokens - t0);
        const int64_t rows = n * 3 * patch;
        k_patch_gather<<<unsigned((rows + kBlockSize - 1) / kBlockSize), kBlockSize, 0, stream>>>(
            raw, patch_vec, nx, ny, int(patch), t0, n);
        matmul(w, patch_vec, out + t0 * n_out, n, Workspace{}, stream);
    }
    const dim3 grid(unsigned(n_tokens), unsigned((n_out + kBlockSize - 1) / kBlockSize), 1);
    k_add_bias<<<grid, kBlockSize, 0, stream>>>(out, bias, n_out);
    gpu::check_last_error("patch_embed");
}

void position_embed_resize(const float* pos, float* out, int64_t grid, int64_t nx, int64_t ny, int64_t n_embd,
                           cudaStream_t stream) {
    if (nx <= 0 || ny <= 0 || n_embd <= 0)
        return;
    if (grid <= 0 || grid > INT32_MAX || nx > INT32_MAX || ny > INT32_MAX || n_embd > INT32_MAX)
        fatal("position_embed_resize: invalid sizes");
    k_pos_resize<<<unsigned(nx * ny), kBlockSize, 0, stream>>>(pos, out, int(grid), int(nx), int(ny), int(n_embd));
    gpu::check_last_error("position_embed_resize");
}

void rope_vision(const float* x, const int32_t* positions, float* out, int64_t n_tokens, int64_t n_heads,
                 int64_t head_dim, int64_t rope_dims, int64_t section_y, float freq_base, cudaStream_t stream) {
    if (n_tokens <= 0 || n_heads <= 0)
        return;
    if (head_dim <= 0 || (head_dim & 1) != 0 || rope_dims != head_dim / 2)
        fatal("rope_vision: head_dim {} needs rope_dims {} (vision RoPE rotates the whole head)", head_dim,
              head_dim / 2);
    if (section_y <= 0 || section_y >= rope_dims)
        fatal("rope_vision: section_y {} must be in (0, {})", section_y, rope_dims);
    if (freq_base <= 0.0f)
        fatal("rope_vision: freq_base {} must be positive", freq_base);

    const int64_t n_rows = n_tokens * n_heads;
    const float theta_scale = std::pow(freq_base, -2.0f / float(rope_dims));
    const int block_x = std::min(int(rope_dims), 32);
    const int grid_y = int((rope_dims + block_x - 1) / block_x);
    const dim3 grid(unsigned(n_rows), unsigned(grid_y), 1);
    k_rope_vision<<<grid, block_x, 0, stream>>>(x, positions, out, int(n_heads), int(head_dim), int(rope_dims),
                                                int(section_y), n_tokens, theta_scale);
    gpu::check_last_error("rope_vision");
}

void attention_dense(const float* q, const float* k, const float* v, float* out, int64_t n_tokens, int64_t n_heads,
                     int64_t head_dim, float scale, cudaStream_t stream) {
    if (n_tokens <= 0 || n_heads <= 0)
        return;
    if (head_dim <= 0 || head_dim > kAttentionMaxHeadDim)
        fatal("attention_dense: head_dim {} is outside (0, {}]", head_dim, kAttentionMaxHeadDim);
    if (n_tokens > INT32_MAX || n_heads > INT32_MAX)
        fatal("attention_dense: n_tokens {} or n_heads {} exceeds int", n_tokens, n_heads);
    if (scale <= 0.0f)
        scale = 1.0f / std::sqrt(float(head_dim));

    const int kt = attn_key_tile(head_dim);
    const size_t smem = (2 * size_t(kt) * size_t(head_dim) + kAttnSlack) * sizeof(float);
    const dim3 grid(unsigned((n_tokens + kAttnBlockQueries - 1) / kAttnBlockQueries), unsigned(n_heads), 1);
    const dim3 block(WARP_SIZE, kAttnWarps, 1);
    const int slots = int((head_dim + WARP_SIZE - 1) / WARP_SIZE);
    switch (slots) {
    case 1:
        k_attention_dense<1>
            <<<grid, block, smem, stream>>>(q, k, v, out, int(n_tokens), int(n_heads), int(head_dim), kt, scale);
        break;
    case 2:
        k_attention_dense<2>
            <<<grid, block, smem, stream>>>(q, k, v, out, int(n_tokens), int(n_heads), int(head_dim), kt, scale);
        break;
    case 3:
        k_attention_dense<3>
            <<<grid, block, smem, stream>>>(q, k, v, out, int(n_tokens), int(n_heads), int(head_dim), kt, scale);
        break;
    case 4:
        k_attention_dense<4>
            <<<grid, block, smem, stream>>>(q, k, v, out, int(n_tokens), int(n_heads), int(head_dim), kt, scale);
        break;
    default:
        fatal("attention_dense: head_dim {} needs more slots than compiled", head_dim);
    }
    gpu::check_last_error("attention_dense");
}

Status vision_init() {
    static std::once_flag logged;
    std::call_once(logged, [] {
        log_info("vision: attention on {}", attention_tc_supported()
                                                ? "tensor cores (f16 q/k/v, 64 queries x 64 keys per block)"
                                                : "fp32 (SM 7.5: the tensor-core kernel needs SM 8.0)");
    });
    return {};
}

bool attention_tc_supported() {
    const gpu::DeviceInfo& info = gpu::current_device_info();
    return highest_compiled_arch(info.cc_major * 100 + info.cc_minor * 10) >= CC_AMPERE;
}

void f32_to_f16(const float* x, __half* out, int64_t n, cudaStream_t stream) {
    if (n <= 0)
        return;
    if (n % 2 == 0 && aligned16(x) && aligned16(out)) {
        const int64_t n2 = n / 2;
        const int64_t blocks = (n2 + kBlockSize - 1) / kBlockSize;
        k_f32_to_f16<<<unsigned(blocks), kBlockSize, 0, stream>>>(reinterpret_cast<const float2*>(x),
                                                                  reinterpret_cast<__half2*>(out), n2);
    } else {
        const int64_t blocks = (n + kBlockSize - 1) / kBlockSize;
        k_f32_to_f16_scalar<<<unsigned(blocks), kBlockSize, 0, stream>>>(x, out, n);
    }
    gpu::check_last_error("f32_to_f16");
}

void attention_dense_tc(const __half* q, const __half* k, const __half* v, float* out, int64_t n_tokens,
                        int64_t n_heads, int64_t head_dim, float scale, cudaStream_t stream) {
    if (n_tokens <= 0 || n_heads <= 0)
        return;
    if (head_dim != kAttentionTcHeadDim)
        fatal("attention_dense_tc: head_dim {} is not the vision tower's {}", head_dim, kAttentionTcHeadDim);
    if (n_tokens > INT32_MAX || n_heads > INT32_MAX)
        fatal("attention_dense_tc: n_tokens {} or n_heads {} exceeds int", n_tokens, n_heads);
    if ((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k) | reinterpret_cast<uintptr_t>(v)) % 16 != 0)
        fatal("attention_dense_tc: q/k/v must be 16-byte aligned for the staged K/V copies");
    if (!attention_tc_supported())
        fatal("attention_dense_tc: no tensor-core attention compiled for this device (it needs SM 8.0+)");
    if (scale <= 0.0f)
        scale = 1.0f / std::sqrt(float(head_dim));

    const dim3 grid(unsigned((n_tokens + attn_tc::kQueries - 1) / attn_tc::kQueries), unsigned(n_heads), 1);
    const dim3 block(WARP_SIZE, attn_tc::kWarps, 1);
    attn_tc::k_attention<<<grid, block, attn_tc::kSmemBytes, stream>>>(q, k, v, out, n_tokens, int(n_heads), scale);
    gpu::check_last_error("attention_dense_tc");
}

} // namespace am::kernels
