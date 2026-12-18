// kernels::pixtral_vision: the ops of the NemoChonk (Pixtral-style) vision tower. The patch conv, 2D RoPE, patch
// merger order and attention follow Mistral's vLLM reference (vllm/model_executor/models/pixtral.py); the tensor-core
// attention kernel reuses the Qwen4 vision attention implementation (vision_attn.cuh) at its 128-wide geometry, and
// RMS norm / SwiGLU / tanh GELU reuse the shared kernels.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/arch/pixtral_vision.h"
#include "kernels/arch/vision_attn.cuh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <type_traits>

namespace am::kernels {

namespace {

constexpr int kBlockSize = 256;

// ---------------------------------------------------------------------------------------------------------------------
// patch embed

constexpr int kPeBm = 32; // output columns per block
constexpr int kPeBn = 32; // tokens per block
constexpr int kPeBk = 32;
constexpr int kPeThreads = 256;

template <typename T>
__device__ __forceinline__ float load_t(const char* p) {
    if constexpr (std::is_same_v<T, float>)
        return *reinterpret_cast<const float*>(p);
    else if constexpr (std::is_same_v<T, __half>)
        return __half2float(*reinterpret_cast<const __half*>(p));
    else
        return __bfloat162float(*reinterpret_cast<const nv_bfloat16*>(p));
}

template <typename T>
__global__ __launch_bounds__(kPeThreads) void k_pixtral_patch_embed_t(
    const float* __restrict__ raw, const char* __restrict__ weight, uint64_t row_bytes, const float* __restrict__ bias,
    float* __restrict__ out, int nx, int ny, int patch, int n_in, int n_out) {
    __shared__ float sw[kPeBm][kPeBk + 1];
    __shared__ float sx[kPeBn][kPeBk + 1];

    const int tid = int(threadIdx.x);
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int t0 = int(blockIdx.x) * kPeBn;
    const int o0 = int(blockIdx.y) * kPeBm;

    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
    const int w = nx * patch;
    const int h = ny * patch;
    constexpr uint64_t kElem = sizeof(T);

    for (int k0 = 0; k0 < n_in; k0 += kPeBk) {
        for (int idx = tid; idx < kPeBm * kPeBk; idx += kPeThreads) {
            const int r = idx / kPeBk;
            const int c = idx - r * kPeBk;
            const int o = o0 + r;
            const int k = k0 + c;
            sw[r][c] = (o < n_out && k < n_in)
                           ? load_t<T>(weight + uint64_t(o) * row_bytes + uint64_t(k) * kElem)
                           : 0.0f;
        }
        for (int idx = tid; idx < kPeBn * kPeBk; idx += kPeThreads) {
            const int r = idx / kPeBk;
            const int c = idx - r * kPeBk;
            const int t = t0 + r;
            const int k = k0 + c;
            float v = 0.0f;
            if (t < nx * ny && k < n_in) {
                const int kw = k % patch;
                const int kh = (k / patch) % patch;
                const int ic = k / (patch * patch);
                const int y = t / nx;
                const int x = t - y * nx;
                v = raw[(int64_t(ic) * h + y * patch + kh) * w + x * patch + kw];
            }
            sx[r][c] = v;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < kPeBk; ++kk) {
            const float x0 = sx[2 * tx][kk];
            const float x1 = sx[2 * tx + 1][kk];
            const float w0 = sw[2 * ty][kk];
            const float w1 = sw[2 * ty + 1][kk];
            acc00 = fmaf(x0, w0, acc00);
            acc01 = fmaf(x0, w1, acc01);
            acc10 = fmaf(x1, w0, acc10);
            acc11 = fmaf(x1, w1, acc11);
        }
        __syncthreads();
    }

    const int oa = o0 + 2 * ty;
    const int ob = oa + 1;
    const int ta = t0 + 2 * tx;
    const int tb = ta + 1;
    const float ba = (bias != nullptr && oa < n_out) ? bias[oa] : 0.0f;
    const float bb = (bias != nullptr && ob < n_out) ? bias[ob] : 0.0f;
    if (oa < n_out) {
        if (ta < nx * ny)
            out[int64_t(ta) * n_out + oa] = acc00 + ba;
        if (tb < nx * ny)
            out[int64_t(tb) * n_out + oa] = acc10 + ba;
    }
    if (ob < n_out) {
        if (ta < nx * ny)
            out[int64_t(ta) * n_out + ob] = acc01 + bb;
        if (tb < nx * ny)
            out[int64_t(tb) * n_out + ob] = acc11 + bb;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 2D RoPE

__global__ void k_pixtral_rope(const float* __restrict__ x, const int32_t* __restrict__ positions,
                               float* __restrict__ out, int n_tokens, int n_heads, int head_dim, float freq_base) {
    const int n_pairs = head_dim / 2;
    const int t = int(blockIdx.x);
    const int half_pairs = head_dim / 4;
    for (int pair = int(threadIdx.x); pair < n_pairs; pair += int(blockDim.x)) {
        const bool y_axis = pair < half_pairs;
        const int k = y_axis ? 2 * pair : 2 * (pair - half_pairs) + 1;
        const int32_t pos = y_axis ? positions[t] : positions[n_tokens + t];
        const float theta = float(pos) * powf(freq_base, -2.0f * float(k) / float(head_dim));
        const float c = cosf(theta);
        const float s = sinf(theta);
        for (int h = 0; h < n_heads; ++h) {
            const int64_t base = (int64_t(t) * n_heads + h) * head_dim + 2 * pair;
            const float x0 = x[base];
            const float x1 = x[base + 1];
            out[base] = x0 * c - x1 * s;
            out[base + 1] = x0 * s + x1 * c;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 2x2 patch merge reorder

__global__ void k_pixtral_patch_merge(const float* __restrict__ src, float* __restrict__ dst, int nx, int out_tx,
                                      int hidden, int feature_begin, int out_cols, int merge) {
    const int i = int(blockIdx.x); // merged token
    const int tx = i % out_tx;
    const int ty = i / out_tx;
    const int cols = out_cols * merge * merge;
    const int col = int(blockIdx.y) * kBlockSize + int(threadIdx.x);
    if (col >= cols)
        return;
    const int cl = col / (merge * merge);
    const int sub = col - cl * (merge * merge);
    const int dy = sub / merge;
    const int dx = sub - dy * merge;
    const int64_t row = int64_t(ty * merge + dy) * nx + (tx * merge + dx);
    dst[int64_t(i) * cols + col] = src[row * hidden + (feature_begin + cl)];
}

} // namespace

Status pixtral_vision_init() {
    static std::once_flag logged;
    std::call_once(logged, [] {
        log_info("pixtral vision: {} (f16 dense attention, head_dim {})",
                 vision_tc_supported() ? "tensor cores" : "no tensor cores (SM 8.0+ required)", kPixtralVisionHeadDim);
    });
    return {};
}

void pixtral_patch_embed(const float* raw, const WeightView& weight, const float* bias, float* out, int64_t nx,
                         int64_t ny, int64_t patch, cudaStream_t stream) {
    const int64_t n_tokens = nx * ny;
    if (n_tokens <= 0 || weight.n_out <= 0)
        return;
    if (patch <= 0)
        fatal("pixtral_patch_embed: invalid patch {}", patch);
    if (weight.n_in != 3 * patch * patch)
        fatal("pixtral_patch_embed: weight n_in {} != 3*patch*patch {}", weight.n_in, 3 * patch * patch);
    if (weight.n_out > INT32_MAX || n_tokens > INT32_MAX || nx > INT32_MAX || ny > INT32_MAX ||
        weight.n_in > INT32_MAX)
        fatal("pixtral_patch_embed: sizes exceed int");
    const uint64_t elem = weight.type == QuantType::F32      ? 4
                          : weight.type == QuantType::F16    ? 2
                          : weight.type == QuantType::BF16   ? 2
                                                             : 0;
    if (elem == 0)
        fatal("pixtral_patch_embed: unsupported weight type {}", quant_info(weight.type)->name);
    if (weight.row_bytes < uint64_t(weight.n_in) * elem)
        fatal("pixtral_patch_embed: row_bytes {} is smaller than one row", weight.row_bytes);
    const dim3 grid(unsigned((n_tokens + kPeBn - 1) / kPeBn), unsigned((weight.n_out + kPeBm - 1) / kPeBm), 1);
    const auto* w = static_cast<const char*>(weight.data);
    switch (weight.type) {
    case QuantType::F32:
        k_pixtral_patch_embed_t<float>
            <<<grid, kPeThreads, 0, stream>>>(raw, w, weight.row_bytes, bias, out, int(nx), int(ny), int(patch),
                                              int(weight.n_in), int(weight.n_out));
        break;
    case QuantType::F16:
        k_pixtral_patch_embed_t<__half>
            <<<grid, kPeThreads, 0, stream>>>(raw, w, weight.row_bytes, bias, out, int(nx), int(ny), int(patch),
                                              int(weight.n_in), int(weight.n_out));
        break;
    case QuantType::BF16:
        k_pixtral_patch_embed_t<nv_bfloat16>
            <<<grid, kPeThreads, 0, stream>>>(raw, w, weight.row_bytes, bias, out, int(nx), int(ny), int(patch),
                                              int(weight.n_in), int(weight.n_out));
        break;
    default:
        fatal("pixtral_patch_embed: unsupported weight type {}", quant_info(weight.type)->name);
    }
    gpu::check_last_error("pixtral_patch_embed");
}

void pixtral_rope_2d(const float* x, const int32_t* positions, float* out, int64_t n_tokens, int64_t n_heads,
                     int64_t head_dim, float freq_base, cudaStream_t stream) {
    if (n_tokens <= 0 || n_heads <= 0)
        return;
    if (head_dim <= 0 || head_dim % 4 != 0)
        fatal("pixtral_rope_2d: head_dim {} must be a positive multiple of 4", head_dim);
    if (freq_base <= 0.0f)
        fatal("pixtral_rope_2d: freq_base {} must be positive", freq_base);
    if (n_tokens > INT32_MAX || n_heads > INT32_MAX || head_dim > INT32_MAX)
        fatal("pixtral_rope_2d: sizes exceed int");
    const int threads = int(std::min<int64_t>(std::max<int64_t>(head_dim / 2, 32), 256));
    k_pixtral_rope<<<unsigned(n_tokens), threads, 0, stream>>>(x, positions, out, int(n_tokens), int(n_heads),
                                                              int(head_dim), freq_base);
    gpu::check_last_error("pixtral_rope_2d");
}

void pixtral_patch_merge_reorder(const float* src, float* dst, int64_t nx, int64_t ny, int64_t hidden,
                                 int64_t feature_begin, int64_t feature_count, int64_t merge, cudaStream_t stream) {
    if (nx <= 0 || ny <= 0)
        return;
    if (hidden <= 0 || merge <= 0 || nx % merge != 0 || ny % merge != 0)
        fatal("pixtral_patch_merge_reorder: invalid grid {}x{} or merge {} for hidden {}", nx, ny, merge, hidden);
    if (feature_begin < 0 || feature_count <= 0 || feature_begin + feature_count > hidden)
        fatal("pixtral_patch_merge_reorder: feature slice [{}, {}) is outside hidden {}", feature_begin,
              feature_begin + feature_count, hidden);
    if (merge * merge > INT32_MAX || feature_count * merge * merge > INT32_MAX || nx > INT32_MAX || ny > INT32_MAX ||
        hidden > INT32_MAX)
        fatal("pixtral_patch_merge_reorder: sizes exceed int");
    const int64_t out_tx = nx / merge;
    const int64_t out_ty = ny / merge;
    const int64_t out_cols = feature_count * merge * merge;
    const dim3 grid(unsigned(out_tx * out_ty), unsigned((out_cols + kBlockSize - 1) / kBlockSize), 1);
    k_pixtral_patch_merge<<<grid, kBlockSize, 0, stream>>>(src, dst, int(nx), int(out_tx), int(hidden),
                                                           int(feature_begin), int(feature_count), int(merge));
    gpu::check_last_error("pixtral_patch_merge_reorder");
}

void pixtral_attention_dense_tc(const __half* q, const __half* k, const __half* v, float* out, int64_t n_tokens,
                                int64_t n_heads, int64_t head_dim, float scale, cudaStream_t stream) {
    if (n_tokens <= 0 || n_heads <= 0)
        return;
    if (head_dim != kPixtralVisionHeadDim)
        fatal("pixtral_attention_dense_tc: head_dim {} is not the Pixtral tower's {}", head_dim, kPixtralVisionHeadDim);
    if (n_tokens > INT32_MAX || n_heads > INT32_MAX)
        fatal("pixtral_attention_dense_tc: n_tokens {} or n_heads {} exceeds int", n_tokens, n_heads);
    if ((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k) | reinterpret_cast<uintptr_t>(v) |
         reinterpret_cast<uintptr_t>(out)) %
            8 !=
        0)
        fatal("pixtral_attention_dense_tc: q/k/v/out must be 8-byte aligned for the staged K/V copies and float2 "
              "stores");
    if (!vision_tc_supported())
        fatal("pixtral_attention_dense_tc: no tensor-core attention compiled for this device (it needs SM 8.0+)");
    if (scale <= 0.0f)
        scale = 1.0f / std::sqrt(float(head_dim));

    const dim3 grid(unsigned((n_tokens + attn_tc::kQueries - 1) / attn_tc::kQueries), unsigned(n_heads), 1);
    const dim3 block(WARP_SIZE, attn_tc::kWarps, 1);
    attn_tc::k_attention<int(kPixtralVisionHeadDim)>
        <<<grid, block, attn_tc::Geometry<int(kPixtralVisionHeadDim)>::kSmemBytes, stream>>>(
            q, k, v, out, n_tokens, int(n_heads), scale);
    gpu::check_last_error("pixtral_attention_dense_tc");
}

} // namespace am::kernels
