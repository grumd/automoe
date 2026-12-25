// DFly2.1 speculative-decoding kernels for hy_v4_flash.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/arch/dfly.h"
#include "kernels/norm.cuh"

#include <cstdint>

namespace am::kernels {

namespace {

constexpr int kDflyBlockSize = 256;

bool is_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15) == 0;
}

// One block per (row, half): blockIdx.x = row in [0, n_rows), blockIdx.y = 0 for a or 1 for b.
template <bool kVec>
__global__ void k_dfly_norm_concat(const float* __restrict__ a, const float* __restrict__ w_a,
                                   const float* __restrict__ b, const float* __restrict__ w_b, float* __restrict__ out,
                                   int64_t dim, float eps) {
    constexpr int kWarps = kDflyBlockSize / WARP_SIZE;
    __shared__ float smem[kWarps];

    const int64_t row = int64_t(blockIdx.x);
    const bool is_b = (blockIdx.y != 0);
    const float* x = (is_b ? b : a) + row * dim;
    const float* w = is_b ? w_b : w_a;
    float* dst = out + (row * 2 + (is_b ? 1 : 0)) * dim;
    const int tid = int(threadIdx.x);

    float sum = 0.0f;
    if constexpr (kVec) {
        const int64_t n4 = dim / 4;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4* dst4 = reinterpret_cast<float4*>(dst);
        for (int64_t i = tid; i < n4; i += kDflyBlockSize) {
            const float4 v = x4[i];
            sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        sum = block_reduce_sum<kDflyBlockSize>(sum, smem);
        const float scale = rsqrtf(sum / float(dim) + eps);
        if (w != nullptr) {
            const float4* w4 = reinterpret_cast<const float4*>(w);
            for (int64_t i = tid; i < n4; i += kDflyBlockSize) {
                const float4 v = x4[i];
                const float4 gw = w4[i];
                dst4[i] =
                    make_float4(v.x * scale * gw.x, v.y * scale * gw.y, v.z * scale * gw.z, v.w * scale * gw.w);
            }
        } else {
            for (int64_t i = tid; i < n4; i += kDflyBlockSize) {
                const float4 v = x4[i];
                dst4[i] = make_float4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
            }
        }
    } else {
        for (int64_t i = tid; i < dim; i += kDflyBlockSize) {
            const float v = x[i];
            sum += v * v;
        }
        sum = block_reduce_sum<kDflyBlockSize>(sum, smem);
        const float scale = rsqrtf(sum / float(dim) + eps);
        if (w != nullptr) {
            for (int64_t i = tid; i < dim; i += kDflyBlockSize)
                dst[i] = x[i] * scale * w[i];
        } else {
            for (int64_t i = tid; i < dim; i += kDflyBlockSize)
                dst[i] = x[i] * scale;
        }
    }
}

template <bool kVec>
__global__ void k_dfly_fuse012_add(float* __restrict__ blocks, const float* __restrict__ fused,
                                   const float* __restrict__ gate, const float* __restrict__ gate1,
                                   const float* __restrict__ gate2, int64_t width, int64_t dim) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if constexpr (kVec) {
        const int64_t n4 = dim / 4;
        if (idx >= n4)
            return;
        const float4 f = reinterpret_cast<const float4*>(fused)[idx];
        {
            float4* b0 = reinterpret_cast<float4*>(blocks);
            const float4 g0 = reinterpret_cast<const float4*>(gate)[idx];
            float4 v = b0[idx];
            v.x += g0.x * f.x;
            v.y += g0.y * f.y;
            v.z += g0.z * f.z;
            v.w += g0.w * f.w;
            b0[idx] = v;
        }
        if (gate1 != nullptr && width > 1) {
            float4* b1 = reinterpret_cast<float4*>(blocks + dim);
            const float4 g1 = reinterpret_cast<const float4*>(gate1)[idx];
            float4 v = b1[idx];
            v.x += g1.x * f.x;
            v.y += g1.y * f.y;
            v.z += g1.z * f.z;
            v.w += g1.w * f.w;
            b1[idx] = v;
        }
        if (gate2 != nullptr && width > 2) {
            float4* b2 = reinterpret_cast<float4*>(blocks + 2 * dim);
            const float4 g2 = reinterpret_cast<const float4*>(gate2)[idx];
            float4 v = b2[idx];
            v.x += g2.x * f.x;
            v.y += g2.y * f.y;
            v.z += g2.z * f.z;
            v.w += g2.w * f.w;
            b2[idx] = v;
        }
    } else {
        if (idx >= dim)
            return;
        const float f = fused[idx];
        blocks[idx] += gate[idx] * f;
        if (gate1 != nullptr && width > 1)
            blocks[dim + idx] += gate1[idx] * f;
        if (gate2 != nullptr && width > 2)
            blocks[2 * dim + idx] += gate2[idx] * f;
    }
}

// One block per draft slot s in [0, width).
__global__ void k_dfly_build_sparse_pos(const int32_t* __restrict__ captured_topk, int32_t n_captured, int32_t n_done,
                                        int32_t out_stride, int32_t* __restrict__ out_pos) {
    constexpr int kWarps = kDflyBlockSize / WARP_SIZE;
    __shared__ int32_t s_warp_totals[kWarps];

    const int32_t s = int32_t(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    int32_t* row = out_pos + int64_t(s) * out_stride;

    const int32_t n_self = s + 1;
    const int32_t max_hist = out_stride > n_self ? (out_stride - n_self) : 0;

    if (captured_topk == nullptr || n_captured <= 0) {
        const int32_t hist_count = n_done < max_hist ? n_done : max_hist;
        for (int32_t i = tid; i < out_stride; i += kDflyBlockSize) {
            if (i < hist_count)
                row[i] = i;
            else if (i < hist_count + n_self)
                row[i] = n_done + (i - hist_count);
            else
                row[i] = -1;
        }
        return;
    }

    // Stream-compact valid captured_topk entries (0 <= p < n_done) in deterministic order.
    int32_t written = 0;
    for (int32_t base = 0; base < n_captured && written < max_hist; base += kDflyBlockSize) {
        const int32_t idx = base + tid;
        const int32_t p = (idx < n_captured) ? captured_topk[idx] : -1;
        const int valid = (p >= 0 && p < n_done) ? 1 : 0;
        const uint32_t mask = __ballot_sync(0xffffffffu, valid);
        const int32_t lane_off = __popc(mask & ((1u << lane) - 1u));
        const int32_t warp_tot = __popc(mask);
        if (lane == 0)
            s_warp_totals[warp] = warp_tot;
        __syncthreads();

        int32_t warp_off = 0;
        int32_t chunk_tot = 0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (w < warp)
                warp_off += s_warp_totals[w];
            chunk_tot += s_warp_totals[w];
        }

        const int32_t out_i = written + warp_off + lane_off;
        if (valid && out_i < max_hist)
            row[out_i] = p;

        written += chunk_tot;
        if (written > max_hist)
            written = max_hist;
        __syncthreads();
    }

    for (int32_t i = written + tid; i < out_stride; i += kDflyBlockSize) {
        if (i < written + n_self)
            row[i] = n_done + (i - written);
        else
            row[i] = -1;
    }
}

template <bool kVec>
__global__ void k_dfly_scale_f32(float* __restrict__ x, const float* __restrict__ slot_scale, int32_t slot, int64_t n) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const float s = slot_scale[slot];
    if constexpr (kVec) {
        if (idx >= n)
            return;
        float4* x4 = reinterpret_cast<float4*>(x);
        float4 v = x4[idx];
        v.x *= s;
        v.y *= s;
        v.z *= s;
        v.w *= s;
        x4[idx] = v;
    } else {
        if (idx >= n)
            return;
        x[idx] *= s;
    }
}

template <bool kVec>
__global__ void k_dfly_add_f32(float* __restrict__ dst, const float* __restrict__ src, int64_t n) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if constexpr (kVec) {
        if (idx >= n)
            return;
        float4* d4 = reinterpret_cast<float4*>(dst);
        const float4* s4 = reinterpret_cast<const float4*>(src);
        float4 v = d4[idx];
        const float4 a = s4[idx];
        v.x += a.x;
        v.y += a.y;
        v.z += a.z;
        v.w += a.w;
        d4[idx] = v;
    } else {
        if (idx >= n)
            return;
        dst[idx] += src[idx];
    }
}

__global__ void k_dfly_confidence_score(const float* __restrict__ hidden, int64_t hidden_dim,
                                        const float* __restrict__ lc_low, int64_t lc_rank,
                                        const float* __restrict__ weight, const float* __restrict__ bias,
                                        float* __restrict__ out_prob) {
    constexpr int kWarps = kDflyBlockSize / WARP_SIZE;
    __shared__ float smem[kWarps];

    const int tid = int(threadIdx.x);
    float acc = 0.0f;
    for (int64_t i = tid; i < hidden_dim; i += kDflyBlockSize)
        acc += hidden[i] * weight[i];

    if (lc_low != nullptr && lc_rank > 0) {
        const float* w_lc = weight + hidden_dim;
        for (int64_t j = tid; j < lc_rank; j += kDflyBlockSize)
            acc += lc_low[j] * w_lc[j];
    }

    acc = block_reduce_sum<kDflyBlockSize>(acc, smem);
    if (tid == 0) {
        if (bias != nullptr)
            acc += bias[0];
        *out_prob = sigmoid_f32(acc);
    }
}

} // namespace

void dfly_norm_concat(const float* a, const float* w_a, const float* b, const float* w_b, float* out, int64_t n_rows,
                      int64_t dim, float eps, cudaStream_t stream) {
    if (n_rows <= 0)
        return;
    if (dim <= 0)
        fatal("dfly_norm_concat: invalid dim={}", dim);
    if (eps < 0.0f)
        fatal("dfly_norm_concat: negative eps={}", eps);

    const bool vec = (dim % 4 == 0) && is_aligned16(a) && is_aligned16(b) && is_aligned16(out) &&
                     (w_a == nullptr || is_aligned16(w_a)) && (w_b == nullptr || is_aligned16(w_b));
    const dim3 grid(unsigned(n_rows), 2, 1);
    if (vec)
        k_dfly_norm_concat<true><<<grid, kDflyBlockSize, 0, stream>>>(a, w_a, b, w_b, out, dim, eps);
    else
        k_dfly_norm_concat<false><<<grid, kDflyBlockSize, 0, stream>>>(a, w_a, b, w_b, out, dim, eps);
    gpu::check_last_error("dfly_norm_concat");
}

void dfly_fuse012_add(float* blocks, const float* fused, const float* gate, const float* gate1, const float* gate2,
                     int64_t width, int64_t dim, cudaStream_t stream) {
    if (width <= 0)
        return;
    if (dim <= 0)
        fatal("dfly_fuse012_add: invalid dim={}", dim);

    const bool vec = (dim % 4 == 0) && is_aligned16(blocks) && is_aligned16(fused) && is_aligned16(gate) &&
                     (gate1 == nullptr || is_aligned16(gate1)) && (gate2 == nullptr || is_aligned16(gate2));
    if (vec) {
        const int64_t n4 = dim / 4;
        const int64_t grid_x = (n4 + kDflyBlockSize - 1) / kDflyBlockSize;
        k_dfly_fuse012_add<true>
            <<<unsigned(grid_x), kDflyBlockSize, 0, stream>>>(blocks, fused, gate, gate1, gate2, width, dim);
    } else {
        const int64_t grid_x = (dim + kDflyBlockSize - 1) / kDflyBlockSize;
        k_dfly_fuse012_add<false>
            <<<unsigned(grid_x), kDflyBlockSize, 0, stream>>>(blocks, fused, gate, gate1, gate2, width, dim);
    }
    gpu::check_last_error("dfly_fuse012_add");
}

void dfly_build_sparse_pos(const int32_t* captured_topk, int32_t n_captured, int32_t n_done, int32_t width,
                           int32_t out_stride, int32_t* out_pos, cudaStream_t stream) {
    if (width <= 0)
        return;
    if (out_stride <= 0 || n_done < 0 || n_captured < 0)
        fatal("dfly_build_sparse_pos: invalid args n_captured={} n_done={} out_stride={}", n_captured, n_done,
              out_stride);

    k_dfly_build_sparse_pos<<<unsigned(width), kDflyBlockSize, 0, stream>>>(captured_topk, n_captured, n_done,
                                                                            out_stride, out_pos);
    gpu::check_last_error("dfly_build_sparse_pos");
}

void dfly_scale_f32(float* x, const float* slot_scale, int32_t slot, int64_t n, cudaStream_t stream) {
    if (n <= 0)
        return;
    if (slot < 0)
        fatal("dfly_scale_f32: negative slot={}", slot);

    if ((n % 4 == 0) && is_aligned16(x)) {
        const int64_t n4 = n / 4;
        const int64_t grid_x = (n4 + kDflyBlockSize - 1) / kDflyBlockSize;
        k_dfly_scale_f32<true><<<unsigned(grid_x), kDflyBlockSize, 0, stream>>>(x, slot_scale, slot, n4);
    } else {
        const int64_t grid_x = (n + kDflyBlockSize - 1) / kDflyBlockSize;
        k_dfly_scale_f32<false><<<unsigned(grid_x), kDflyBlockSize, 0, stream>>>(x, slot_scale, slot, n);
    }
    gpu::check_last_error("dfly_scale_f32");
}

void dfly_add_f32(float* dst, const float* src, int64_t n, cudaStream_t stream) {
    if (n <= 0)
        return;

    if ((n % 4 == 0) && is_aligned16(dst) && is_aligned16(src)) {
        const int64_t n4 = n / 4;
        const int64_t grid_x = (n4 + kDflyBlockSize - 1) / kDflyBlockSize;
        k_dfly_add_f32<true><<<unsigned(grid_x), kDflyBlockSize, 0, stream>>>(dst, src, n4);
    } else {
        const int64_t grid_x = (n + kDflyBlockSize - 1) / kDflyBlockSize;
        k_dfly_add_f32<false><<<unsigned(grid_x), kDflyBlockSize, 0, stream>>>(dst, src, n);
    }
    gpu::check_last_error("dfly_add_f32");
}

void dfly_confidence_score(const float* hidden, int64_t hidden_dim, const float* lc_low, int64_t lc_rank,
                           const float* weight, const float* bias, float* out_prob, cudaStream_t stream) {
    if (hidden_dim <= 0)
        fatal("dfly_confidence_score: invalid hidden_dim={}", hidden_dim);
    if (lc_rank < 0)
        fatal("dfly_confidence_score: invalid lc_rank={}", lc_rank);

    k_dfly_confidence_score<<<1, kDflyBlockSize, 0, stream>>>(hidden, hidden_dim, lc_low, lc_rank, weight, bias,
                                                              out_prob);
    gpu::check_last_error("dfly_confidence_score");
}

} // namespace am::kernels
