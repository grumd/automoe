// Hyper-connection (HC) kernels: hc_init, hc_down_silu, hc_pre_gated, hc_post, hc_post_rms_norm.
// Pre/post mixer formulas match llama.cpp (https://github.com/ggml-org/llama.cpp) at commit
// c59af87cb91392d754ec61674829e3cd2644682c, file ggml/src/ggml-cuda/dsv4-hc.cu. MIT license,
// Copyright (c) 2023-2026 The ggml authors.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/hc.h"
#include "kernels/norm.cuh"

#include <climits>
#include <cstdint>

namespace am::kernels {

namespace {

constexpr int kHcBlockSize = 256;

bool is_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15) == 0;
}

__global__ void k_hc_init(const float* __restrict__ embd, float* __restrict__ residual, int64_t n_embd, int64_t hc,
                          int64_t n_total) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_total)
        return;
    const int64_t i = idx % n_embd;
    const int64_t t = idx / (n_embd * hc);
    residual[idx] = embd[t * n_embd + i];
}

__global__ void k_hc_down_silu(const float* in, int64_t in_stride, float* lo_out, int64_t low_rank, float scale,
                               int64_t n_total) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_total)
        return;
    const int64_t t = idx / low_rank;
    const int64_t c = idx - t * low_rank;
    const float v = in[t * in_stride + c] * scale;
    lo_out[idx] = v / (1.0f + expf(-v));
}

__global__ void k_hc_pre_gated(const float* __restrict__ xn, const float* __restrict__ gate, float* __restrict__ out,
                               int64_t n_embd, int64_t hc, int64_t n_total, float scale) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_total)
        return;
    const int64_t t = idx / n_embd;
    const int64_t i = idx - t * n_embd;
    const int64_t base = t * hc * n_embd + i;

    float sum = 0.0f;
    for (int64_t s = 0; s < hc; ++s) {
        const int64_t off = base + s * n_embd;
        sum += xn[off] * sigmoid_f32(gate[off]);
    }
    out[idx] = scale * sum;
}

__global__ void k_hc_post(float* residual, const float* __restrict__ block_out,
                          const float* __restrict__ block_out_peer, const float* __restrict__ inject,
                          int64_t inject_stride, float inject_scale, int64_t n_embd, int64_t hc, int64_t n_total) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_total)
        return;
    const int64_t row = idx / n_embd;
    const int64_t i = idx - row * n_embd;
    const int64_t t = row / hc;
    const int64_t s = row - t * hc;

    float b = block_out[t * n_embd + i];
    if (block_out_peer != nullptr)
        b += block_out_peer[t * n_embd + i];
    const float p = 2.0f * sigmoid_f32(inject[t * inject_stride + s] * inject_scale);
    residual[idx] = b * p + residual[idx];
}

template <int block_size, int vpt, bool do_vec, bool do_gamma, bool do_peer>
__global__ void k_hc_post_rms_norm(float* residual, const float* __restrict__ block_out,
                                   const float* __restrict__ block_out_peer, const float* __restrict__ inject,
                                   int64_t inject_stride, float inject_scale, const float* __restrict__ gamma,
                                   float eps, float* xn_out, int ncols, int64_t hc) {
    constexpr int smem_n = block_size > WARP_SIZE ? block_size / WARP_SIZE : 1;
    __shared__ float smem[smem_n];

    const int64_t row = blockIdx.x;
    const int64_t t = row / hc;
    const int64_t s = row - t * hc;

    const float p = 2.0f * sigmoid_f32(inject[t * inject_stride + s] * inject_scale);
    float* r_row = residual + row * ncols;
    const float* b_row = block_out + t * ncols;
    const float* p_row = do_peer ? block_out_peer + t * ncols : nullptr;
    const float* g_row = do_gamma ? gamma + s * ncols : nullptr;
    float* dst_row = xn_out + row * ncols;

    if constexpr (do_vec) {
        const int ncols4 = ncols / 4;
        const int tid = threadIdx.x;
        float4* r4 = reinterpret_cast<float4*>(r_row);
        const float4* b4 = reinterpret_cast<const float4*>(b_row);
        const float4* p4 = reinterpret_cast<const float4*>(p_row);
        float4 xs[vpt];
#pragma unroll
        for (int k = 0; k < vpt; ++k) {
            const int i = tid + k * block_size;
            if (i < ncols4) {
                float4 rv = r4[i];
                float4 bv = b4[i];
                if constexpr (do_peer) {
                    const float4 pv = p4[i];
                    bv.x += pv.x;
                    bv.y += pv.y;
                    bv.z += pv.z;
                    bv.w += pv.w;
                }
                rv.x = bv.x * p + rv.x;
                rv.y = bv.y * p + rv.y;
                rv.z = bv.z * p + rv.z;
                rv.w = bv.w * p + rv.w;
                r4[i] = rv;
                xs[k] = rv;
            }
        }
        const float scale = rms_norm_scale_vec<block_size, vpt>(xs, ncols, eps, smem);
        rms_norm_store_vec<block_size, vpt, do_gamma, false>(xs, dst_row, ncols, scale, g_row, nullptr, 1.0f);
    } else {
        for (int col = threadIdx.x; col < ncols; col += block_size) {
            float b = b_row[col];
            if constexpr (do_peer)
                b += p_row[col];
            r_row[col] = b * p + r_row[col];
        }
        rms_norm_row_scalar<block_size, do_gamma, false>(r_row, dst_row, ncols, eps, g_row, nullptr, 1.0f, smem);
    }
}

template <bool do_gamma, bool do_peer>
void launch_hc_post_rms_norm(float* residual, const float* block_out, const float* block_out_peer, const float* inject,
                             int64_t inject_stride, float inject_scale, const float* gamma, float eps, float* xn_out,
                             int ncols, int64_t hc, int64_t n_rows, cudaStream_t stream) {
    const dim3 grid(unsigned(n_rows), 1, 1);

    bool vec = (ncols % 4 == 0) && is_aligned16(residual) && is_aligned16(block_out) && is_aligned16(xn_out);
    if constexpr (do_gamma)
        vec = vec && is_aligned16(gamma);
    if constexpr (do_peer)
        vec = vec && is_aligned16(block_out_peer);

#define AM_LAUNCH_HC_POST_RMS(BS, VPT, VEC)                                                                            \
    k_hc_post_rms_norm<BS, VPT, VEC, do_gamma, do_peer><<<grid, BS, 0, stream>>>(                                     \
        residual, block_out, block_out_peer, inject, inject_stride, inject_scale, gamma, eps, xn_out, ncols, hc)

    // Same block_size / vpt dispatch as norm.cu so the fused kernel matches hc_post + rms_norm bit-identically.
    const int n4 = ncols / 4;
    if (vec) {
        if (n4 <= 32)
            AM_LAUNCH_HC_POST_RMS(32, 1, true);
        else if (n4 <= 128)
            AM_LAUNCH_HC_POST_RMS(128, 1, true);
        else if (n4 <= 256)
            AM_LAUNCH_HC_POST_RMS(256, 1, true);
        else if (n4 <= 512)
            AM_LAUNCH_HC_POST_RMS(512, 1, true);
        else if (n4 <= 1024)
            AM_LAUNCH_HC_POST_RMS(1024, 1, true);
        else if (n4 <= 4096)
            AM_LAUNCH_HC_POST_RMS(1024, 4, true);
        else
            AM_LAUNCH_HC_POST_RMS(1024, 1, false);
    } else if (ncols < 1024) {
        AM_LAUNCH_HC_POST_RMS(256, 1, false);
    } else {
        AM_LAUNCH_HC_POST_RMS(1024, 1, false);
    }
#undef AM_LAUNCH_HC_POST_RMS

    gpu::check_last_error("hc_post_rms_norm");
}

} // namespace

void hc_init(const float* embd, float* residual, int64_t n_embd, int64_t hc, int64_t n_tokens, cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    if (n_embd <= 0 || hc <= 0)
        fatal("hc_init: invalid shape n_embd={} hc={}", n_embd, hc);
    const int64_t n_total = n_tokens * hc * n_embd;
    const int64_t blocks = (n_total + kHcBlockSize - 1) / kHcBlockSize;
    k_hc_init<<<unsigned(blocks), kHcBlockSize, 0, stream>>>(embd, residual, n_embd, hc, n_total);
    gpu::check_last_error("hc_init");
}

void hc_down_silu(const float* in, int64_t in_stride, float* lo_out, int64_t low_rank, float scale, int64_t n_tokens,
                  cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    if (low_rank <= 0)
        fatal("hc_down_silu: invalid low_rank {}", low_rank);
    const int64_t stride = in_stride == 0 ? low_rank : in_stride;
    if (stride < low_rank)
        fatal("hc_down_silu: in_stride {} < low_rank {}", stride, low_rank);
    const int64_t n_total = n_tokens * low_rank;
    const int64_t blocks = (n_total + kHcBlockSize - 1) / kHcBlockSize;
    k_hc_down_silu<<<unsigned(blocks), kHcBlockSize, 0, stream>>>(in, stride, lo_out, low_rank, scale, n_total);
    gpu::check_last_error("hc_down_silu");
}

void hc_pre_gated(const float* xn, const float* gate, float* out, int64_t n_embd, int64_t hc, int64_t n_tokens,
                  cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    if (n_embd <= 0 || hc <= 0)
        fatal("hc_pre_gated: invalid shape n_embd={} hc={}", n_embd, hc);
    const int64_t n_total = n_tokens * n_embd;
    const int64_t blocks = (n_total + kHcBlockSize - 1) / kHcBlockSize;
    const float scale = 1.0f / float(hc);
    k_hc_pre_gated<<<unsigned(blocks), kHcBlockSize, 0, stream>>>(xn, gate, out, n_embd, hc, n_total, scale);
    gpu::check_last_error("hc_pre_gated");
}

void hc_post(float* residual, const float* block_out, const float* inject, int64_t inject_stride, float inject_scale,
             int64_t n_embd, int64_t hc, int64_t n_tokens, cudaStream_t stream, const float* block_out_peer) {
    if (n_tokens <= 0)
        return;
    if (n_embd <= 0 || hc <= 0)
        fatal("hc_post: invalid shape n_embd={} hc={}", n_embd, hc);
    const int64_t stride = inject_stride == 0 ? hc : inject_stride;
    if (stride < hc)
        fatal("hc_post: inject_stride {} < hc {}", stride, hc);
    const int64_t n_total = n_tokens * hc * n_embd;
    const int64_t blocks = (n_total + kHcBlockSize - 1) / kHcBlockSize;
    k_hc_post<<<unsigned(blocks), kHcBlockSize, 0, stream>>>(residual, block_out, block_out_peer, inject, stride,
                                                             inject_scale, n_embd, hc, n_total);
    gpu::check_last_error("hc_post");
}

void hc_post_rms_norm(float* residual, const float* block_out, const float* inject, int64_t inject_stride,
                      float inject_scale, const float* gamma, float eps, float* xn_out, int64_t n_embd, int64_t hc,
                      int64_t n_tokens, cudaStream_t stream, const float* block_out_peer) {
    if (n_tokens <= 0)
        return;
    if (n_embd <= 0 || n_embd > INT32_MAX || hc <= 0)
        fatal("hc_post_rms_norm: invalid shape n_embd={} hc={}", n_embd, hc);
    if (eps < 0.0f)
        fatal("hc_post_rms_norm: negative eps {}", eps);
    const int64_t stride = inject_stride == 0 ? hc : inject_stride;
    if (stride < hc)
        fatal("hc_post_rms_norm: inject_stride {} < hc {}", stride, hc);
    const int64_t n_rows = n_tokens * hc;
    if (gamma != nullptr) {
        if (block_out_peer != nullptr)
            launch_hc_post_rms_norm<true, true>(residual, block_out, block_out_peer, inject, stride, inject_scale,
                                                gamma, eps, xn_out, int(n_embd), hc, n_rows, stream);
        else
            launch_hc_post_rms_norm<true, false>(residual, block_out, nullptr, inject, stride, inject_scale, gamma, eps,
                                                 xn_out, int(n_embd), hc, n_rows, stream);
    } else {
        if (block_out_peer != nullptr)
            launch_hc_post_rms_norm<false, true>(residual, block_out, block_out_peer, inject, stride, inject_scale,
                                                 nullptr, eps, xn_out, int(n_embd), hc, n_rows, stream);
        else
            launch_hc_post_rms_norm<false, false>(residual, block_out, nullptr, inject, stride, inject_scale, nullptr,
                                                  eps, xn_out, int(n_embd), hc, n_rows, stream);
    }
}

namespace {

__global__ void mtp_concat_eh_kernel(const float* __restrict__ e_norm, const float* __restrict__ h_norm,
                                     float* __restrict__ out, int64_t n_embd, int64_t hc, int64_t n_tokens) {
    const int64_t row = int64_t(blockIdx.x);
    if (row >= n_tokens * hc)
        return;
    const int64_t t = row / hc;
    const float* e_row = e_norm + t * n_embd;
    const float* h_row = h_norm + row * n_embd;
    float* dst = out + row * (2 * n_embd);
    for (int64_t i = threadIdx.x; i < n_embd; i += blockDim.x) {
        dst[i] = e_row[i];
        dst[n_embd + i] = h_row[i];
    }
}

} // namespace

void mtp_concat_eh(const float* e_norm, const float* h_norm, float* out, int64_t n_embd, int64_t hc, int64_t n_tokens,
                   cudaStream_t stream) {
    if (n_tokens <= 0 || hc <= 0 || n_embd <= 0)
        return;
    const int64_t rows = n_tokens * hc;
    const int threads = 256;
    mtp_concat_eh_kernel<<<static_cast<unsigned int>(rows), threads, 0, stream>>>(e_norm, h_norm, out, n_embd, hc,
                                                                                  n_tokens);
    gpu::check_last_error("mtp_concat_eh");
}

} // namespace am::kernels
