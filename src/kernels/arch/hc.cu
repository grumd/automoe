// Hyper-connection (HC) kernels: hc_init, hc_down_silu, hc_pre_gated, hc_post, hc_post_rms_norm.
// Pre/post mixer formulas match llama.cpp (https://github.com/ggml-org/llama.cpp) at commit
// c59af87cb91392d754ec61674829e3cd2644682c, file ggml/src/ggml-cuda/dsv4-hc.cu. MIT license,
// Copyright (c) 2023-2026 The ggml authors.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/arch/hc.h"
#include "kernels/norm.cuh"
#include "kernels/quant/quantize.cuh"

#include <climits>
#include <cstdint>
#include <cuda_fp16.h>

namespace am::kernels {

namespace {

constexpr int kHcBlockSize = 256;

bool is_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15) == 0;
}

bool is_aligned8(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 7) == 0;
}

// The flat producers map one thread per value in kHcBlockSize-thread blocks; each warp must stay inside one row, so
// a consumer row starts on a 32-value block boundary. The store helper writes a short row's padding tail itself.
void check_flat_q8_1(const Q8_1Out& q8_1, int64_t n_total, const char* what) {
    if (q8_1.data == nullptr)
        return;
    if (q8_1.n_in <= 0 || q8_1.n_in % QK8_1 != 0 || n_total % q8_1.n_in != 0)
        fatal("{}: q8_1 row width {} does not tile {} values in {}-value blocks", what, q8_1.n_in, n_total, QK8_1);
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
                               int64_t n_total, void* q8_1, int64_t q8_1_n_in) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_total)
        return;
    const int64_t t = idx / low_rank;
    const int64_t c = idx - t * low_rank;
    const float v = in[t * in_stride + c] * scale;
    const float out = v / (1.0f + expf(-v));
    lo_out[idx] = out;
    if (q8_1 != nullptr)
        q8_1_store_flat(out, idx, q8_1_n_in, q8_1);
}

__global__ void k_hc_pre_gated(const float* __restrict__ xn, const float* __restrict__ gate, float* __restrict__ out,
                               int64_t n_embd, int64_t hc, int64_t n_total, float scale, void* q8_1,
                               int64_t q8_1_n_in) {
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
    const float v = scale * sum;
    out[idx] = v;
    if (q8_1 != nullptr)
        q8_1_store_flat(v, idx, q8_1_n_in, q8_1);
}

__global__ void k_hc_post(float* residual, const float* __restrict__ block_out,
                          const __half* __restrict__ block_out_peer, const float* __restrict__ inject,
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
        b += __half2float(block_out_peer[t * n_embd + i]);
    const float p = 2.0f * sigmoid_f32(inject[t * inject_stride + s] * inject_scale);
    residual[idx] = b * p + residual[idx];
}

template <int block_size, int vpt, bool do_vec, bool do_gamma, bool do_peer>
__global__ void k_hc_post_rms_norm(float* residual, const float* __restrict__ block_out,
                                   const __half* __restrict__ block_out_peer, const float* __restrict__ inject,
                                   int64_t inject_stride, float inject_scale, const float* __restrict__ gamma,
                                   float eps, float* xn_out, int ncols, int64_t hc, void* q8_1, int64_t q8_1_n_in) {
    constexpr int smem_n = block_size > WARP_SIZE ? block_size / WARP_SIZE : 1;
    __shared__ float smem[smem_n];

    const int64_t row = blockIdx.x;
    const int64_t t = row / hc;
    const int64_t s = row - t * hc;

    const float p = 2.0f * sigmoid_f32(inject[t * inject_stride + s] * inject_scale);
    float* r_row = residual + row * ncols;
    const float* b_row = block_out + t * ncols;
    const __half* p_row = do_peer ? block_out_peer + t * ncols : nullptr;
    const float* g_row = do_gamma ? gamma + s * ncols : nullptr;
    float* dst_row = xn_out + row * ncols;

    if constexpr (do_vec) {
        const int ncols4 = ncols / 4;
        const int tid = threadIdx.x;
        float4* r4 = reinterpret_cast<float4*>(r_row);
        const float4* b4 = reinterpret_cast<const float4*>(b_row);
        const uint2* p2 = reinterpret_cast<const uint2*>(p_row);
        float4 xs[vpt];
#pragma unroll
        for (int k = 0; k < vpt; ++k) {
            const int i = tid + k * block_size;
            if (i < ncols4) {
                float4 rv = r4[i];
                float4 bv = b4[i];
                if constexpr (do_peer) {
                    const uint2 raw = p2[i];
                    const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
                    const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
                    bv.x += p0.x;
                    bv.y += p0.y;
                    bv.z += p1.x;
                    bv.w += p1.y;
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
                b += __half2float(p_row[col]);
            r_row[col] = b * p + r_row[col];
        }
        rms_norm_row_scalar<block_size, do_gamma, false>(r_row, dst_row, ncols, eps, g_row, nullptr, 1.0f, smem);
    }
    if (q8_1 != nullptr) {
        __syncthreads();
        q8_1_store_norm_row(dst_row, row, ncols, q8_1_n_in, q8_1, block_size / WARP_SIZE);
    }
}

template <bool do_gamma, bool do_peer>
void launch_hc_post_rms_norm(float* residual, const float* block_out, const __half* block_out_peer, const float* inject,
                             int64_t inject_stride, float inject_scale, const float* gamma, float eps, float* xn_out,
                             int ncols, int64_t hc, int64_t n_rows, cudaStream_t stream, const Q8_1Out& q8_1) {
    const dim3 grid(unsigned(n_rows), 1, 1);

    bool vec = (ncols % 4 == 0) && is_aligned16(residual) && is_aligned16(block_out) && is_aligned16(xn_out);
    if constexpr (do_gamma)
        vec = vec && is_aligned16(gamma);
    if constexpr (do_peer)
        vec = vec && is_aligned8(block_out_peer);

#define AM_LAUNCH_HC_POST_RMS(BS, VPT, VEC)                                                                            \
    k_hc_post_rms_norm<BS, VPT, VEC, do_gamma, do_peer>                                                                \
        <<<grid, BS, 0, stream>>>(residual, block_out, block_out_peer, inject, inject_stride, inject_scale, gamma,     \
                                  eps, xn_out, ncols, hc, q8_1.data, q8_1.n_in)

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
                  cudaStream_t stream, const Q8_1Out& q8_1) {
    if (n_tokens <= 0)
        return;
    if (low_rank <= 0)
        fatal("hc_down_silu: invalid low_rank {}", low_rank);
    const int64_t stride = in_stride == 0 ? low_rank : in_stride;
    if (stride < low_rank)
        fatal("hc_down_silu: in_stride {} < low_rank {}", stride, low_rank);
    const int64_t n_total = n_tokens * low_rank;
    check_flat_q8_1(q8_1, n_total, "hc_down_silu");
    const int64_t blocks = (n_total + kHcBlockSize - 1) / kHcBlockSize;
    k_hc_down_silu<<<unsigned(blocks), kHcBlockSize, 0, stream>>>(in, stride, lo_out, low_rank, scale, n_total,
                                                                  q8_1.data, q8_1.n_in);
    gpu::check_last_error("hc_down_silu");
}

void hc_pre_gated(const float* xn, const float* gate, float* out, int64_t n_embd, int64_t hc, int64_t n_tokens,
                  cudaStream_t stream, const Q8_1Out& q8_1) {
    if (n_tokens <= 0)
        return;
    if (n_embd <= 0 || hc <= 0)
        fatal("hc_pre_gated: invalid shape n_embd={} hc={}", n_embd, hc);
    const int64_t n_total = n_tokens * n_embd;
    check_flat_q8_1(q8_1, n_total, "hc_pre_gated");
    const int64_t blocks = (n_total + kHcBlockSize - 1) / kHcBlockSize;
    const float scale = 1.0f / float(hc);
    k_hc_pre_gated<<<unsigned(blocks), kHcBlockSize, 0, stream>>>(xn, gate, out, n_embd, hc, n_total, scale, q8_1.data,
                                                                  q8_1.n_in);
    gpu::check_last_error("hc_pre_gated");
}

void hc_post(float* residual, const float* block_out, const float* inject, int64_t inject_stride, float inject_scale,
             int64_t n_embd, int64_t hc, int64_t n_tokens, cudaStream_t stream, const uint16_t* block_out_peer) {
    if (n_tokens <= 0)
        return;
    if (n_embd <= 0 || hc <= 0)
        fatal("hc_post: invalid shape n_embd={} hc={}", n_embd, hc);
    const int64_t stride = inject_stride == 0 ? hc : inject_stride;
    if (stride < hc)
        fatal("hc_post: inject_stride {} < hc {}", stride, hc);
    const int64_t n_total = n_tokens * hc * n_embd;
    const int64_t blocks = (n_total + kHcBlockSize - 1) / kHcBlockSize;
    k_hc_post<<<unsigned(blocks), kHcBlockSize, 0, stream>>>(
        residual, block_out, reinterpret_cast<const __half*>(block_out_peer), inject, stride, inject_scale, n_embd, hc,
        n_total);
    gpu::check_last_error("hc_post");
}

void hc_post_rms_norm(float* residual, const float* block_out, const float* inject, int64_t inject_stride,
                      float inject_scale, const float* gamma, float eps, float* xn_out, int64_t n_embd, int64_t hc,
                      int64_t n_tokens, cudaStream_t stream, const uint16_t* block_out_peer, const Q8_1Out& q8_1) {
    if (n_tokens <= 0)
        return;
    if (n_embd <= 0 || n_embd > INT32_MAX || hc <= 0)
        fatal("hc_post_rms_norm: invalid shape n_embd={} hc={}", n_embd, hc);
    if (eps < 0.0f)
        fatal("hc_post_rms_norm: negative eps {}", eps);
    const int64_t stride = inject_stride == 0 ? hc : inject_stride;
    if (stride < hc)
        fatal("hc_post_rms_norm: inject_stride {} < hc {}", stride, hc);
    if (q8_1.data != nullptr && (q8_1.n_in != n_embd * hc || q8_1.n_in % QK8_1 != 0))
        fatal("hc_post_rms_norm: q8_1 row width {} instead of hc*n_embd = {}", q8_1.n_in, n_embd * hc);
    const int64_t n_rows = n_tokens * hc;
    const auto* peer_h = reinterpret_cast<const __half*>(block_out_peer);
    if (gamma != nullptr) {
        if (peer_h != nullptr)
            launch_hc_post_rms_norm<true, true>(residual, block_out, peer_h, inject, stride, inject_scale, gamma, eps,
                                                xn_out, int(n_embd), hc, n_rows, stream, q8_1);
        else
            launch_hc_post_rms_norm<true, false>(residual, block_out, nullptr, inject, stride, inject_scale, gamma, eps,
                                                 xn_out, int(n_embd), hc, n_rows, stream, q8_1);
    } else {
        if (peer_h != nullptr)
            launch_hc_post_rms_norm<false, true>(residual, block_out, peer_h, inject, stride, inject_scale, nullptr,
                                                 eps, xn_out, int(n_embd), hc, n_rows, stream, q8_1);
        else
            launch_hc_post_rms_norm<false, false>(residual, block_out, nullptr, inject, stride, inject_scale, nullptr,
                                                  eps, xn_out, int(n_embd), hc, n_rows, stream, q8_1);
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
