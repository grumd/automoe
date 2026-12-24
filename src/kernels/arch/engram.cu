// Engram kernels: engram_norm_mask and engram_fuse_apply.
// Equations match llama.cpp (https://github.com/ggml-org/llama.cpp) at commit
// 055a5ff6dc75d2d1bd8b98ea808ee3dac367a904, file src/models/hy-v4-flash.cpp (build_engram).
// MIT license, Copyright (c) 2023-2026 The ggml authors.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/arch/engram.h"
#include "kernels/norm.cuh"
#include "kernels/quant/quantize.cuh"

#include <climits>
#include <cmath>
#include <cstdint>

namespace am::kernels {

namespace {

constexpr int kNormMaskBlockSize = 256;
constexpr int kFuseApplyBlockSize = 256;

bool is_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15) == 0;
}

// The q8_1 copy is written by the producer kernel itself as a whole output row; the row width must be a whole
// number of 32-value blocks so every warp covers one block.
void check_q8_1(const Q8_1Out& q8_1, int64_t row_width, const char* what) {
    if (q8_1.data == nullptr)
        return;
    if (q8_1.n_in != row_width || q8_1.n_in <= 0 || q8_1.n_in % QK8_1 != 0)
        fatal("{}: q8_1 row width {} must equal output row width {} (multiple of {})", what, q8_1.n_in, row_width,
              QK8_1);
    if (row_width > INT_MAX)
        fatal("{}: output row width {} exceeds int32", what, row_width);
}

// One block per token; each warp norms and scales one head row at a time, then the whole block writes the q8_1
// copy of the token row.
template <bool kVec>
__global__ void k_engram_norm_mask(const float* __restrict__ rows, const float* __restrict__ lookup_norm,
                                   const float* __restrict__ valid, float* __restrict__ out, int64_t n_cols,
                                   int64_t head_dim, float eps, void* q8_1, int64_t q8_1_n_in) {
    constexpr int kWarps = kNormMaskBlockSize / WARP_SIZE;
    const int64_t t = int64_t(blockIdx.x);
    const int warp = int(threadIdx.x) / WARP_SIZE;
    const int lane = int(threadIdx.x) % WARP_SIZE;
    const int64_t row_width = n_cols * head_dim;
    const float* rows_t = rows + t * row_width;
    float* out_t = out + t * row_width;
    const float* valid_t = valid + t * n_cols;

    for (int64_t c = warp; c < n_cols; c += kWarps) {
        const float* hr = rows_t + c * head_dim;
        const float* lr = lookup_norm + c * head_dim;
        float* orow = out_t + c * head_dim;
        const float v = valid_t[c];
        float sum = 0.0f;
        if constexpr (kVec) {
            const int64_t n4 = head_dim / 4;
            const float4* hr4 = reinterpret_cast<const float4*>(hr);
            const float4* lr4 = reinterpret_cast<const float4*>(lr);
            float4* or4 = reinterpret_cast<float4*>(orow);
            for (int64_t k = lane; k < n4; k += WARP_SIZE) {
                const float4 a = hr4[k];
                sum += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
            }
            sum = warp_reduce_sum(sum);
            const float scale = rsqrtf(sum / float(head_dim) + eps);
            for (int64_t k = lane; k < n4; k += WARP_SIZE) {
                const float4 a = hr4[k];
                const float4 l = lr4[k];
                or4[k] = make_float4(a.x * scale * l.x * v, a.y * scale * l.y * v, a.z * scale * l.z * v,
                                     a.w * scale * l.w * v);
            }
        } else {
            for (int64_t d = lane; d < head_dim; d += WARP_SIZE)
                sum += hr[d] * hr[d];
            sum = warp_reduce_sum(sum);
            const float scale = rsqrtf(sum / float(head_dim) + eps);
            for (int64_t d = lane; d < head_dim; d += WARP_SIZE)
                orow[d] = hr[d] * scale * lr[d] * v;
        }
    }
    if (q8_1 != nullptr) {
        __syncthreads();
        q8_1_store_norm_row(out_t, t, int(row_width), q8_1_n_in, q8_1, kWarps);
    }
}

// One block per token: computes per-stream gates from x and key, then updates all hc streams in place with the
// normed value. Gates live in dynamic shared memory so x is updated only after every stream's dot is read.
template <bool kVec>
__global__ void k_engram_fuse_apply(float* x, const float* __restrict__ kv, const float* __restrict__ kv_b,
                                    const float* __restrict__ gate_w, const float* __restrict__ pre_gamma,
                                    const float* __restrict__ hc_scale, const float* __restrict__ valid, int64_t hc,
                                    int64_t n_embd, int64_t n_cols, float eps, float inv_sqrt_embd) {
    constexpr int kWarps = kFuseApplyBlockSize / WARP_SIZE;
    __shared__ float smem[kWarps];
    extern __shared__ float s_gate[];

    const int64_t t = int64_t(blockIdx.x);
    const int tid = int(threadIdx.x);
    float* x_t = x + t * hc * n_embd;
    const float* kv_t = kv + t * (hc + 1) * n_embd;
    const float* valid_t = valid + t * n_cols;

    float valid_sum = 0.0f;
    for (int64_t c = tid; c < n_cols; c += kFuseApplyBlockSize)
        valid_sum += valid_t[c];
    valid_sum = block_reduce_sum<kFuseApplyBlockSize>(valid_sum, smem);
    if (valid_sum <= 0.0f)
        return;

    if constexpr (kVec) {
        const int64_t n4 = n_embd / 4;
        for (int64_t s = 0; s < hc; ++s) {
            const float4* x4 = reinterpret_cast<const float4*>(x_t + s * n_embd);
            const float4* k4 = reinterpret_cast<const float4*>(kv_t + s * n_embd);
            const float4* b4 = reinterpret_cast<const float4*>(kv_b + s * n_embd);
            const float4* g4 = reinterpret_cast<const float4*>(gate_w + s * n_embd);
            float sx2 = 0.0f;
            float sk2 = 0.0f;
            for (int64_t i = tid; i < n4; i += kFuseApplyBlockSize) {
                const float4 a = x4[i];
                const float4 k = k4[i];
                const float4 b = b4[i];
                const float k0 = k.x + b.x;
                const float k1 = k.y + b.y;
                const float k2 = k.z + b.z;
                const float k3 = k.w + b.w;
                sx2 += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
                sk2 += k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
            }
            sx2 = block_reduce_sum<kFuseApplyBlockSize>(sx2, smem);
            sk2 = block_reduce_sum<kFuseApplyBlockSize>(sk2, smem);
            const float nx = rsqrtf(sx2 / float(n_embd) + eps);
            const float nk = rsqrtf(sk2 / float(n_embd) + eps);

            float dot_sum = 0.0f;
            for (int64_t i = tid; i < n4; i += kFuseApplyBlockSize) {
                const float4 a = x4[i];
                const float4 k = k4[i];
                const float4 b = b4[i];
                const float4 g = g4[i];
                dot_sum += (a.x * nx) * ((k.x + b.x) * nk) * g.x + (a.y * nx) * ((k.y + b.y) * nk) * g.y +
                           (a.z * nx) * ((k.z + b.z) * nk) * g.z + (a.w * nx) * ((k.w + b.w) * nk) * g.w;
            }
            dot_sum = block_reduce_sum<kFuseApplyBlockSize>(dot_sum, smem);
            const float dot = dot_sum * inv_sqrt_embd;
            const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
            // ggml's step(-dot) sign: +1 for dot >= 0, including both signed zeros.
            const float sgn = dot < 0.0f ? -1.0f : 1.0f;
            const float g = sigmoid_f32(sgn * mag);
            if (tid == 0)
                s_gate[s] = g;
            __syncthreads();
        }

        {
            const float4* v4 = reinterpret_cast<const float4*>(kv_t + hc * n_embd);
            const float4* vb4 = reinterpret_cast<const float4*>(kv_b + hc * n_embd);
            const float4* pg4 = reinterpret_cast<const float4*>(pre_gamma);
            float sv2 = 0.0f;
            for (int64_t i = tid; i < n4; i += kFuseApplyBlockSize) {
                const float4 v = v4[i];
                const float4 b = vb4[i];
                const float v0 = v.x + b.x;
                const float v1 = v.y + b.y;
                const float v2 = v.z + b.z;
                const float v3 = v.w + b.w;
                sv2 += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
            }
            sv2 = block_reduce_sum<kFuseApplyBlockSize>(sv2, smem);
            const float nv = rsqrtf(sv2 / float(n_embd) + eps);

            for (int64_t i = tid; i < n4; i += kFuseApplyBlockSize) {
                const float4 v = v4[i];
                const float4 b = vb4[i];
                const float4 pg = pg4[i];
                const float sig0 = (v.x + b.x) * nv * pg.x;
                const float sig1 = (v.y + b.y) * nv * pg.y;
                const float sig2 = (v.z + b.z) * nv * pg.z;
                const float sig3 = (v.w + b.w) * nv * pg.w;
                for (int64_t s = 0; s < hc; ++s) {
                    float4* xs4 = reinterpret_cast<float4*>(x_t + s * n_embd);
                    const float4* hs4 = reinterpret_cast<const float4*>(hc_scale + s * n_embd);
                    const float g = s_gate[s];
                    const float4 hs = hs4[i];
                    float4 xv = xs4[i];
                    xv.x += sig0 * (g + hs.x);
                    xv.y += sig1 * (g + hs.y);
                    xv.z += sig2 * (g + hs.z);
                    xv.w += sig3 * (g + hs.w);
                    xs4[i] = xv;
                }
            }
        }
    } else {
        for (int64_t s = 0; s < hc; ++s) {
            const float* xs = x_t + s * n_embd;
            const float* ks = kv_t + s * n_embd;
            const float* bs = kv_b + s * n_embd;
            const float* gs = gate_w + s * n_embd;
            float sx2 = 0.0f;
            float sk2 = 0.0f;
            for (int64_t i = tid; i < n_embd; i += kFuseApplyBlockSize) {
                const float xv = xs[i];
                const float kv = ks[i] + bs[i];
                sx2 += xv * xv;
                sk2 += kv * kv;
            }
            sx2 = block_reduce_sum<kFuseApplyBlockSize>(sx2, smem);
            sk2 = block_reduce_sum<kFuseApplyBlockSize>(sk2, smem);
            const float nx = rsqrtf(sx2 / float(n_embd) + eps);
            const float nk = rsqrtf(sk2 / float(n_embd) + eps);

            float dot_sum = 0.0f;
            for (int64_t i = tid; i < n_embd; i += kFuseApplyBlockSize)
                dot_sum += (xs[i] * nx) * ((ks[i] + bs[i]) * nk) * gs[i];
            dot_sum = block_reduce_sum<kFuseApplyBlockSize>(dot_sum, smem);
            const float dot = dot_sum * inv_sqrt_embd;
            const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
            const float sgn = dot < 0.0f ? -1.0f : 1.0f;
            const float g = sigmoid_f32(sgn * mag);
            if (tid == 0)
                s_gate[s] = g;
            __syncthreads();
        }

        {
            const float* vs = kv_t + hc * n_embd;
            const float* vb = kv_b + hc * n_embd;
            float sv2 = 0.0f;
            for (int64_t i = tid; i < n_embd; i += kFuseApplyBlockSize) {
                const float v = vs[i] + vb[i];
                sv2 += v * v;
            }
            sv2 = block_reduce_sum<kFuseApplyBlockSize>(sv2, smem);
            const float nv = rsqrtf(sv2 / float(n_embd) + eps);

            for (int64_t i = tid; i < n_embd; i += kFuseApplyBlockSize) {
                const float signal = (vs[i] + vb[i]) * nv * pre_gamma[i];
                for (int64_t s = 0; s < hc; ++s) {
                    const float scale = s_gate[s] + hc_scale[s * n_embd + i];
                    x_t[s * n_embd + i] += signal * scale;
                }
            }
        }
    }
}

} // namespace

void engram_norm_mask(const float* rows, const float* lookup_norm, const float* valid, float* out, int64_t n_cols,
                      int64_t head_dim, int64_t n_tokens, float eps, cudaStream_t stream, const Q8_1Out& q8_1) {
    if (n_tokens <= 0)
        return;
    if (n_cols <= 0 || head_dim <= 0)
        fatal("engram_norm_mask: invalid shape n_cols={} head_dim={}", n_cols, head_dim);
    int64_t row_width = 0;
    if (__builtin_mul_overflow(n_cols, head_dim, &row_width))
        fatal("engram_norm_mask: row width overflow ({} * {})", n_cols, head_dim);
    check_q8_1(q8_1, row_width, "engram_norm_mask");

    const bool vec = (head_dim % 4 == 0) && is_aligned16(rows) && is_aligned16(lookup_norm) && is_aligned16(out);
    const dim3 grid(unsigned(n_tokens), 1, 1);
    if (vec)
        k_engram_norm_mask<true><<<grid, kNormMaskBlockSize, 0, stream>>>(rows, lookup_norm, valid, out, n_cols,
                                                                          head_dim, eps, q8_1.data, q8_1.n_in);
    else
        k_engram_norm_mask<false><<<grid, kNormMaskBlockSize, 0, stream>>>(rows, lookup_norm, valid, out, n_cols,
                                                                           head_dim, eps, q8_1.data, q8_1.n_in);
    gpu::check_last_error("engram_norm_mask");
}

void engram_fuse_apply(float* x, const float* kv, const float* kv_b, const float* gate, const float* pre_gamma,
                       const float* hc_scale, const float* valid, int64_t hc, int64_t n_embd, int64_t n_cols,
                       int64_t n_tokens, float eps, cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    if (hc <= 0 || n_embd <= 0 || n_cols <= 0)
        fatal("engram_fuse_apply: invalid shape hc={} n_embd={} n_cols={}", hc, n_embd, n_cols);

    const float inv_sqrt_embd = 1.0f / std::sqrt(float(n_embd));
    bool vec = (n_embd % 4 == 0) && is_aligned16(x) && is_aligned16(kv) && is_aligned16(kv_b) && is_aligned16(gate) &&
               is_aligned16(pre_gamma) && is_aligned16(hc_scale);
    const size_t smem = size_t(hc) * sizeof(float);
    const dim3 grid(unsigned(n_tokens), 1, 1);
    if (vec)
        k_engram_fuse_apply<true><<<grid, kFuseApplyBlockSize, smem, stream>>>(
            x, kv, kv_b, gate, pre_gamma, hc_scale, valid, hc, n_embd, n_cols, eps, inv_sqrt_embd);
    else
        k_engram_fuse_apply<false><<<grid, kFuseApplyBlockSize, smem, stream>>>(
            x, kv, kv_b, gate, pre_gamma, hc_scale, valid, hc, n_embd, n_cols, eps, inv_sqrt_embd);
    gpu::check_last_error("engram_fuse_apply");
}

} // namespace am::kernels
