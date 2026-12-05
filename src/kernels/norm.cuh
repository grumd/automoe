#pragma once

// Per-row RMS norm device helpers, reusable by fused kernels (e.g. HC combine + grouped RMS norm).
// Ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit c59af87cb91392d754ec61674829e3cd2644682c,
// files ggml/src/ggml-cuda/norm.cu (rms_norm_f32) and ggml/src/ggml-cuda/common.cuh (block_reduce). MIT license,
// Copyright (c) 2023-2026 The ggml authors.

#include "kernels/quant/common.cuh"

namespace am::kernels {

// Block-wide sum reduction for a 1D block of block_size threads.
// When block_size > WARP_SIZE, smem must hold at least block_size / WARP_SIZE floats.
template <int block_size>
static __device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    val = warp_reduce_sum(val);
    if constexpr (block_size > WARP_SIZE) {
        static_assert(block_size <= 1024 && block_size % WARP_SIZE == 0);
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0)
            smem[warp_id] = val;
        __syncthreads();
        val = lane_id < (block_size / WARP_SIZE) ? smem[lane_id] : 0.0f;
        __syncthreads();
        val = warp_reduce_sum(val);
    }
    return val;
}

static __device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Computes rsqrt(mean(xs^2) + eps) for a row already loaded into float4 registers (ncols % 4 == 0).
template <int block_size, int vpt>
static __device__ __forceinline__ float rms_norm_scale_vec(const float4 (&xs)[vpt], int ncols, float eps, float* smem) {
    const int ncols4 = ncols / 4;
    const int tid = threadIdx.x;
    float tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < vpt; ++k) {
        const int i = tid + k * block_size;
        if (i < ncols4)
            tmp += xs[k].x * xs[k].x + xs[k].y * xs[k].y + xs[k].z * xs[k].z + xs[k].w * xs[k].w;
    }
    tmp = block_reduce_sum<block_size>(tmp, smem);
    return rsqrtf(tmp / float(ncols) + eps);
}

// Applies scale and optional gamma / sigmoid(gate) / scale_out to in-register float4 values and stores to dst.
template <int block_size, int vpt, bool do_gamma, bool do_gate>
static __device__ __forceinline__ void rms_norm_store_vec(const float4 (&xs)[vpt], float* dst, int ncols, float scale,
                                                          const float* gamma, const float* gate, float scale_out) {
    const int ncols4 = ncols / 4;
    const int tid = threadIdx.x;
    const float4* gamma4 = reinterpret_cast<const float4*>(gamma);
    const float4* gate4 = reinterpret_cast<const float4*>(gate);
    float4* dst4 = reinterpret_cast<float4*>(dst);
    const bool has_scale_out = scale_out != 1.0f;
#pragma unroll
    for (int k = 0; k < vpt; ++k) {
        const int i = tid + k * block_size;
        if (i < ncols4) {
            float4 r = make_float4(scale * xs[k].x, scale * xs[k].y, scale * xs[k].z, scale * xs[k].w);
            if constexpr (do_gamma) {
                const float4 g = gamma4[i];
                r.x *= g.x;
                r.y *= g.y;
                r.z *= g.z;
                r.w *= g.w;
            }
            if constexpr (do_gate) {
                const float4 z = gate4[i];
                r.x *= sigmoid_f32(z.x);
                r.y *= sigmoid_f32(z.y);
                r.z *= sigmoid_f32(z.z);
                r.w *= sigmoid_f32(z.w);
            }
            if (has_scale_out) {
                r.x *= scale_out;
                r.y *= scale_out;
                r.z *= scale_out;
                r.w *= scale_out;
            }
            dst4[i] = r;
        }
    }
}

// Vectorized per-row RMS norm (x, dst, and present gamma/gate must be 16-byte aligned and ncols % 4 == 0).
template <int block_size, int vpt, bool do_gamma, bool do_gate>
static __device__ __forceinline__ void rms_norm_row_vec(const float* x, float* dst, int ncols, float eps,
                                                        const float* gamma, const float* gate, float scale_out,
                                                        float* smem) {
    const int ncols4 = ncols / 4;
    const int tid = threadIdx.x;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float4 xs[vpt];
#pragma unroll
    for (int k = 0; k < vpt; ++k) {
        const int i = tid + k * block_size;
        if (i < ncols4)
            xs[k] = x4[i];
    }
    const float scale = rms_norm_scale_vec<block_size, vpt>(xs, ncols, eps, smem);
    rms_norm_store_vec<block_size, vpt, do_gamma, do_gate>(xs, dst, ncols, scale, gamma, gate, scale_out);
}

// Scalar per-row RMS norm for arbitrary row lengths and alignments.
template <int block_size, bool do_gamma, bool do_gate>
static __device__ __forceinline__ void rms_norm_row_scalar(const float* x, float* dst, int ncols, float eps,
                                                           const float* gamma, const float* gate, float scale_out,
                                                           float* smem) {
    const int tid = threadIdx.x;
    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        tmp += xi * xi;
    }
    tmp = block_reduce_sum<block_size>(tmp, smem);
    const float scale = rsqrtf(tmp / float(ncols) + eps);
    const bool has_scale_out = scale_out != 1.0f;
    for (int col = tid; col < ncols; col += block_size) {
        float r = scale * x[col];
        if constexpr (do_gamma)
            r *= gamma[col];
        if constexpr (do_gate)
            r *= sigmoid_f32(gate[col]);
        if (has_scale_out)
            r *= scale_out;
        dst[col] = r;
    }
}

} // namespace am::kernels
