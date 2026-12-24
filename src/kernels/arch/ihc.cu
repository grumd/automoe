// Identity hyper-connection (iHC) kernels: ihc_init, ihc_pre_reduce, ihc_head_reduce, ihc_post_add.
// Pre/post/head equations match llama.cpp (https://github.com/ggml-org/llama.cpp) at commit
// 055a5ff6dc75d2d1bd8b98ea808ee3dac367a904, files src/models/hy-v4-flash.cpp (build_hc_pre/post/head) and
// ggml/src/ggml-cuda/dsv4-hc.cu. MIT license, Copyright (c) 2023-2026 The ggml authors.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/arch/hc.h"
#include "kernels/arch/ihc.h"
#include "kernels/norm.cuh"
#include "kernels/quant/quantize.cuh"

#include <climits>
#include <cstdint>
#include <cuda_fp16.h>

namespace am::kernels {

namespace {

constexpr int kIhcBlockSize = 256;

bool is_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15) == 0;
}

bool is_aligned8(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 7) == 0;
}

// The q8_1 copy is written by the producer kernel itself; each warp covers one 32-value block of a token row,
// so the output row width must be the activation row width and a whole number of blocks.
void check_q8_1(const Q8_1Out& q8_1, int64_t n_embd, const char* what) {
    if (q8_1.data == nullptr)
        return;
    if (q8_1.n_in != n_embd || q8_1.n_in <= 0 || q8_1.n_in % QK8_1 != 0)
        fatal("{}: q8_1 row width {} must equal n_embd {} (multiple of {})", what, q8_1.n_in, n_embd, QK8_1);
}

// One block per token: gates are computed once into shared memory, then all output elements reduce the streams.
template <bool kVec>
__global__ void k_ihc_pre_reduce(const float* __restrict__ x, const float* __restrict__ mixes,
                                 const float* __restrict__ scale, const float* __restrict__ base,
                                 float* __restrict__ out, float* __restrict__ post_out, int64_t n_embd, int64_t hc,
                                 float hc_eps, float hc_magnitude, void* q8_1, int64_t q8_1_n_in) {
    extern __shared__ float s_pre[];
    const int64_t t = int64_t(blockIdx.x);
    const float* m = mixes + t * (2 * hc);
    const float s0 = scale[0];
    const float s1 = scale[1];
    for (int64_t s = int64_t(threadIdx.x); s < hc; s += blockDim.x) {
        const float pre = sigmoid_f32(m[s] * s0 + base[s]) + hc_eps;
        const float post = hc_magnitude * sigmoid_f32(m[hc + s] * s1 + base[hc + s]) + hc_eps;
        s_pre[s] = pre;
        if (post_out != nullptr)
            post_out[t * hc + s] = post;
    }
    __syncthreads();

    const int64_t tid = int64_t(threadIdx.x);
    if constexpr (kVec) {
        const int64_t n4 = n_embd / 4;
        const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
        float4* __restrict__ out4 = reinterpret_cast<float4*>(out + t * n_embd);
        for (int64_t k = tid; k < n4; k += blockDim.x) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int64_t s = 0; s < hc; ++s) {
                const float4 v = x4[(t * hc + s) * n4 + k];
                const float p = s_pre[s];
                acc.x += v.x * p;
                acc.y += v.y * p;
                acc.z += v.z * p;
                acc.w += v.w * p;
            }
            out4[k] = acc;
        }
        if (q8_1 != nullptr) {
            __syncthreads();
            for (int64_t i = tid; i < n_embd; i += blockDim.x) {
                const int64_t idx = t * n_embd + i;
                q8_1_store_flat(out[idx], idx, q8_1_n_in, q8_1);
            }
        }
    } else {
        float* __restrict__ out_row = out + t * n_embd;
        for (int64_t i = tid; i < n_embd; i += blockDim.x) {
            float acc = 0.0f;
            for (int64_t s = 0; s < hc; ++s)
                acc += x[(t * hc + s) * n_embd + i] * s_pre[s];
            out_row[i] = acc;
            if (q8_1 != nullptr)
                q8_1_store_flat(acc, t * n_embd + i, q8_1_n_in, q8_1);
        }
    }
}

template <bool kVec>
__global__ void k_ihc_head_reduce(const float* __restrict__ x, const float* __restrict__ mixes, float scale,
                                  const float* __restrict__ base, float hc_eps, float* __restrict__ out, int64_t n_embd,
                                  int64_t hc) {
    extern __shared__ float s_pre[];
    const int64_t t = int64_t(blockIdx.x);
    const float* m = mixes + t * hc;
    for (int64_t s = int64_t(threadIdx.x); s < hc; s += blockDim.x)
        s_pre[s] = sigmoid_f32(m[s] * scale + base[s]) + hc_eps;
    __syncthreads();

    const int64_t tid = int64_t(threadIdx.x);
    if constexpr (kVec) {
        const int64_t n4 = n_embd / 4;
        const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
        float4* __restrict__ out4 = reinterpret_cast<float4*>(out + t * n_embd);
        for (int64_t k = tid; k < n4; k += blockDim.x) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int64_t s = 0; s < hc; ++s) {
                const float4 v = x4[(t * hc + s) * n4 + k];
                const float p = s_pre[s];
                acc.x += v.x * p;
                acc.y += v.y * p;
                acc.z += v.z * p;
                acc.w += v.w * p;
            }
            out4[k] = acc;
        }
    } else {
        float* __restrict__ out_row = out + t * n_embd;
        for (int64_t i = tid; i < n_embd; i += blockDim.x) {
            float acc = 0.0f;
            for (int64_t s = 0; s < hc; ++s)
                acc += x[(t * hc + s) * n_embd + i] * s_pre[s];
            out_row[i] = acc;
        }
    }
}

template <bool kVec, bool kPeer>
__global__ void k_ihc_post_add_flat(float* __restrict__ residual, const float* __restrict__ block_out,
                                    const float* __restrict__ post, const __half* __restrict__ block_out_peer,
                                    int64_t n_embd, int64_t hc, int64_t n_total) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_total)
        return;
    if constexpr (kVec) {
        const int64_t n4 = n_embd / 4;
        const int64_t t = idx / (hc * n4);
        const int64_t r = idx - t * hc * n4;
        const int64_t s = r / n4;
        const int64_t k = r - s * n4;
        float4* r4 = reinterpret_cast<float4*>(residual);
        float4 rv = r4[idx];
        const float4 bv0 = reinterpret_cast<const float4*>(block_out + t * n_embd)[k];
        float4 bv = bv0;
        if constexpr (kPeer) {
            const uint2 raw = reinterpret_cast<const uint2*>(block_out_peer + t * n_embd)[k];
            const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
            const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
            bv.x += p0.x;
            bv.y += p0.y;
            bv.z += p1.x;
            bv.w += p1.y;
        }
        const float p = post[t * hc + s];
        rv.x = bv.x * p + rv.x;
        rv.y = bv.y * p + rv.y;
        rv.z = bv.z * p + rv.z;
        rv.w = bv.w * p + rv.w;
        r4[idx] = rv;
    } else {
        const int64_t t = idx / (hc * n_embd);
        const int64_t rem = idx - t * hc * n_embd;
        const int64_t s = rem / n_embd;
        const int64_t i = rem - s * n_embd;
        float b = block_out[t * n_embd + i];
        if constexpr (kPeer)
            b += __half2float(block_out_peer[t * n_embd + i]);
        residual[idx] = b * post[t * hc + s] + residual[idx];
    }
}

template <int block_size, int vpt, bool kVec, bool kPeer>
__global__ void k_ihc_post_add_norm(float* __restrict__ residual, const float* __restrict__ block_out,
                                    const float* __restrict__ post, const __half* __restrict__ block_out_peer,
                                    float eps, float* __restrict__ norm_out, int n_embd, int64_t hc) {
    constexpr int smem_n = block_size > WARP_SIZE ? block_size / WARP_SIZE : 1;
    __shared__ float smem[smem_n];

    const int64_t t = int64_t(blockIdx.x);
    const int ncols = n_embd * int(hc);
    float* r_row = residual + t * ncols;
    float* dst_row = norm_out + t * ncols;
    const float* b_row = block_out + t * n_embd;
    const float* p_row = post + t * hc;
    const __half* peer_row = kPeer ? block_out_peer + t * n_embd : nullptr;

    if constexpr (kVec) {
        const int n4 = n_embd / 4;
        const int ncols4 = ncols / 4;
        const int tid = int(threadIdx.x);
        float4* r4 = reinterpret_cast<float4*>(r_row);
        const float4* b4 = reinterpret_cast<const float4*>(b_row);
        const uint2* peer2 = reinterpret_cast<const uint2*>(peer_row);
        float4 xs[vpt];
#pragma unroll
        for (int k = 0; k < vpt; ++k) {
            const int i = tid + k * block_size;
            if (i < ncols4) {
                const int s = i / n4;
                const int j = i - s * n4;
                const float pw = p_row[s];
                float4 rv = r4[i];
                float4 bv = b4[j];
                if constexpr (kPeer) {
                    const uint2 raw = peer2[j];
                    const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
                    const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
                    bv.x += p0.x;
                    bv.y += p0.y;
                    bv.z += p1.x;
                    bv.w += p1.y;
                }
                rv.x = bv.x * pw + rv.x;
                rv.y = bv.y * pw + rv.y;
                rv.z = bv.z * pw + rv.z;
                rv.w = bv.w * pw + rv.w;
                r4[i] = rv;
                xs[k] = rv;
            }
        }
        const float scale = rms_norm_scale_vec<block_size, vpt>(xs, ncols, eps, smem);
        rms_norm_store_vec<block_size, vpt, false, false>(xs, dst_row, ncols, scale, nullptr, nullptr, 1.0f);
    } else {
        const int tid = int(threadIdx.x);
        float tmp = 0.0f;
        for (int col = tid; col < ncols; col += block_size) {
            const int s = col / n_embd;
            const int i = col - s * n_embd;
            float b = b_row[i];
            if constexpr (kPeer)
                b += __half2float(peer_row[i]);
            const float v = b * p_row[s] + r_row[col];
            r_row[col] = v;
            tmp += v * v;
        }
        tmp = block_reduce_sum<block_size>(tmp, smem);
        const float scale = rsqrtf(tmp / float(ncols) + eps);
        for (int col = tid; col < ncols; col += block_size)
            dst_row[col] = scale * r_row[col];
    }
}

template <bool kPeer>
void launch_ihc_post_add_norm(float* residual, const float* block_out, const float* post, const __half* block_out_peer,
                              float eps, float* norm_out, int64_t n_embd, int64_t hc, int64_t n_tokens, bool vec,
                              cudaStream_t stream) {
    const int ncols = int(n_embd * hc);
    const dim3 grid(unsigned(n_tokens), 1, 1);
    const int n4 = ncols / 4;

#define AM_LAUNCH_IHC_NORM(BS, VPT, VEC)                                                                               \
    k_ihc_post_add_norm<BS, VPT, VEC, kPeer>                                                                           \
        <<<grid, BS, 0, stream>>>(residual, block_out, post, block_out_peer, eps, norm_out, int(n_embd), hc)

    // Same block_size / vpt dispatch as norm.cu so the fused norm matches rms_norm on the updated residual.
    if (vec) {
        if (n4 <= 32)
            AM_LAUNCH_IHC_NORM(32, 1, true);
        else if (n4 <= 128)
            AM_LAUNCH_IHC_NORM(128, 1, true);
        else if (n4 <= 256)
            AM_LAUNCH_IHC_NORM(256, 1, true);
        else if (n4 <= 512)
            AM_LAUNCH_IHC_NORM(512, 1, true);
        else if (n4 <= 1024)
            AM_LAUNCH_IHC_NORM(1024, 1, true);
        else if (n4 <= 4096)
            AM_LAUNCH_IHC_NORM(1024, 4, true);
        else
            AM_LAUNCH_IHC_NORM(1024, 1, false);
    } else if (ncols < 1024) {
        AM_LAUNCH_IHC_NORM(256, 1, false);
    } else {
        AM_LAUNCH_IHC_NORM(1024, 1, false);
    }
#undef AM_LAUNCH_IHC_NORM
}

} // namespace

void ihc_init(const float* embd, float* residual, int64_t n_embd, int64_t hc, int64_t n_tokens, cudaStream_t stream) {
    hc_init(embd, residual, n_embd, hc, n_tokens, stream);
}

void ihc_pre_reduce(const float* x, const float* mixes, const float* scale, const float* base, float* out,
                    float* post_out, int64_t n_embd, int64_t hc, int64_t n_tokens, float hc_eps, float hc_magnitude,
                    cudaStream_t stream, const Q8_1Out& q8_1) {
    if (n_tokens <= 0)
        return;
    if (n_embd <= 0 || hc <= 0)
        fatal("ihc_pre_reduce: invalid shape n_embd={} hc={}", n_embd, hc);
    check_q8_1(q8_1, n_embd, "ihc_pre_reduce");
    const bool vec = (n_embd % 4 == 0) && is_aligned16(x) && is_aligned16(out);
    const size_t smem = size_t(hc) * sizeof(float);
    const dim3 grid(unsigned(n_tokens), 1, 1);
    if (vec)
        k_ihc_pre_reduce<true><<<grid, kIhcBlockSize, smem, stream>>>(x, mixes, scale, base, out, post_out, n_embd, hc,
                                                                      hc_eps, hc_magnitude, q8_1.data, q8_1.n_in);
    else
        k_ihc_pre_reduce<false><<<grid, kIhcBlockSize, smem, stream>>>(x, mixes, scale, base, out, post_out, n_embd, hc,
                                                                       hc_eps, hc_magnitude, q8_1.data, q8_1.n_in);
    gpu::check_last_error("ihc_pre_reduce");
}

void ihc_head_reduce(const float* x, const float* mixes, float scale, const float* base, float hc_eps, float* out,
                     int64_t n_embd, int64_t hc, int64_t n_tokens, cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    if (n_embd <= 0 || hc <= 0)
        fatal("ihc_head_reduce: invalid shape n_embd={} hc={}", n_embd, hc);
    const bool vec = (n_embd % 4 == 0) && is_aligned16(x) && is_aligned16(out);
    const size_t smem = size_t(hc) * sizeof(float);
    const dim3 grid(unsigned(n_tokens), 1, 1);
    if (vec)
        k_ihc_head_reduce<true><<<grid, kIhcBlockSize, smem, stream>>>(x, mixes, scale, base, hc_eps, out, n_embd, hc);
    else
        k_ihc_head_reduce<false><<<grid, kIhcBlockSize, smem, stream>>>(x, mixes, scale, base, hc_eps, out, n_embd, hc);
    gpu::check_last_error("ihc_head_reduce");
}

void ihc_post_add(float* residual, const float* block_out, const float* post, float* norm_out, float eps,
                  int64_t n_embd, int64_t hc, int64_t n_tokens, cudaStream_t stream, const uint16_t* block_out_peer) {
    if (n_tokens <= 0)
        return;
    if (n_embd <= 0 || hc <= 0)
        fatal("ihc_post_add: invalid shape n_embd={} hc={}", n_embd, hc);
    const int64_t ncols = hc * n_embd;
    const auto* peer_h = reinterpret_cast<const __half*>(block_out_peer);

    if (norm_out == nullptr) {
        bool vec = (n_embd % 4 == 0) && is_aligned16(residual) && is_aligned16(block_out);
        if (peer_h != nullptr)
            vec = vec && is_aligned8(block_out_peer);
        if (vec) {
            const int64_t total = n_tokens * hc * (n_embd / 4);
            const int64_t blocks = (total + kIhcBlockSize - 1) / kIhcBlockSize;
            if (peer_h != nullptr)
                k_ihc_post_add_flat<true, true><<<unsigned(blocks), kIhcBlockSize, 0, stream>>>(
                    residual, block_out, post, peer_h, n_embd, hc, total);
            else
                k_ihc_post_add_flat<true, false><<<unsigned(blocks), kIhcBlockSize, 0, stream>>>(
                    residual, block_out, post, nullptr, n_embd, hc, total);
        } else {
            const int64_t total = n_tokens * hc * n_embd;
            const int64_t blocks = (total + kIhcBlockSize - 1) / kIhcBlockSize;
            if (peer_h != nullptr)
                k_ihc_post_add_flat<false, true><<<unsigned(blocks), kIhcBlockSize, 0, stream>>>(
                    residual, block_out, post, peer_h, n_embd, hc, total);
            else
                k_ihc_post_add_flat<false, false><<<unsigned(blocks), kIhcBlockSize, 0, stream>>>(
                    residual, block_out, post, nullptr, n_embd, hc, total);
        }
    } else {
        if (ncols > INT32_MAX)
            fatal("ihc_post_add: flattened row width {} exceeds int32", ncols);
        if (eps < 0.0f)
            fatal("ihc_post_add: negative eps {}", eps);
        bool vec = (n_embd % 4 == 0) && is_aligned16(residual) && is_aligned16(norm_out) && is_aligned16(block_out);
        if (peer_h != nullptr)
            vec = vec && is_aligned8(block_out_peer);
        if (peer_h != nullptr)
            launch_ihc_post_add_norm<true>(residual, block_out, post, peer_h, eps, norm_out, n_embd, hc, n_tokens, vec,
                                           stream);
        else
            launch_ihc_post_add_norm<false>(residual, block_out, post, nullptr, eps, norm_out, n_embd, hc, n_tokens,
                                            vec, stream);
    }
    gpu::check_last_error("ihc_post_add");
}

} // namespace am::kernels
