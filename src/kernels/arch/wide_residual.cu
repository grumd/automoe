// Wide-residual stream kernels: init, read/readout, fused read + RMS norm, and in-place write with retention.
// Formulas follow the Mistral vLLM reference (vllm/models/mistral/mistral_large5/nvidia/wide_residual.py).

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/arch/wide_residual.h"
#include "kernels/norm.cuh"

#include <cstdint>

namespace am::kernels {

namespace {

constexpr int kWideBlockSize = 256;

bool aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15) == 0;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__global__ void k_wide_init(const float* __restrict__ embd, float* __restrict__ residual, int64_t n_embd,
                            int64_t n_streams, int64_t n_total) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_total)
        return;
    const int64_t i = idx % n_embd;
    const int64_t t = idx / (n_embd * n_streams);
    residual[idx] = embd[t * n_embd + i];
}

__global__ void k_wide_read(const float* __restrict__ residual, const float* __restrict__ read_logit,
                            float* __restrict__ out, int64_t n_embd, int64_t n_streams, int64_t n_tokens) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_tokens * n_embd)
        return;
    const int64_t t = idx / n_embd;
    const int64_t i = idx - t * n_embd;
    const int64_t base = t * n_streams * n_embd + i;
    float mix = 0.0f;
    for (int64_t s = 0; s < n_streams; ++s)
        mix = fmaf(sigmoid_f32(read_logit[s]), residual[base + s * n_embd], mix);
    out[idx] = mix;
}

__global__ void k_wide_write(float* __restrict__ residual, const float* __restrict__ update,
                             const float* __restrict__ extra_update, const float* __restrict__ write_logit,
                             const float* __restrict__ retention_logit, float max_forget, int64_t n_embd,
                             int64_t n_streams, int64_t n_total) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_total)
        return;
    const int64_t i = idx % n_embd;
    const int64_t row = idx / n_embd;
    const int64_t s = row % n_streams;
    const int64_t t = row / n_streams;
    float upd = update[t * n_embd + i];
    if (extra_update != nullptr)
        upd += extra_update[t * n_embd + i];
    const float write = 2.0f * sigmoid_f32(write_logit[s]);
    const float retention = fmaf(-max_forget, sigmoid_f32(-retention_logit[s]), 1.0f);
    residual[idx] = fmaf(upd, write, residual[idx] * retention);
}

// Fused read + RMS norm. One block per token row.
template <int block_size, int vpt, bool do_vec, bool do_gamma>
__global__ void k_wide_read_norm(const float* __restrict__ residual, const float* __restrict__ read_logit,
                                 const float* __restrict__ gamma, float eps, float* __restrict__ out, int ncols,
                                 int64_t n_streams) {
    constexpr int smem_n = block_size > WARP_SIZE ? block_size / WARP_SIZE : 1;
    __shared__ float smem[smem_n];
    const int64_t t = blockIdx.x;
    const int tid = threadIdx.x;

    if constexpr (do_vec) {
        const int ncols4 = ncols / 4;
        const float4* r4 = reinterpret_cast<const float4*>(residual + t * n_streams * ncols);
        const float4* g4 = reinterpret_cast<const float4*>(gamma);
        float4* dst4 = reinterpret_cast<float4*>(out + t * ncols);
        float4 xs[vpt];
        for (int k = 0; k < vpt; ++k) {
            const int i = tid + k * block_size;
            if (i < ncols4) {
                float4 mix = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int64_t s = 0; s < n_streams; ++s) {
                    const float4 x = r4[s * ncols4 + i];
                    const float f = sigmoid_f32(read_logit[s]);
                    mix.x = fmaf(f, x.x, mix.x);
                    mix.y = fmaf(f, x.y, mix.y);
                    mix.z = fmaf(f, x.z, mix.z);
                    mix.w = fmaf(f, x.w, mix.w);
                }
                xs[k] = mix;
            }
        }
        const float scale = rms_norm_scale_vec<block_size, vpt>(xs, ncols, eps, smem);
        if constexpr (do_gamma) {
            for (int k = 0; k < vpt; ++k) {
                const int i = tid + k * block_size;
                if (i < ncols4) {
                    const float4 g = g4[i];
                    float4 r = xs[k];
                    r.x *= scale * g.x;
                    r.y *= scale * g.y;
                    r.z *= scale * g.z;
                    r.w *= scale * g.w;
                    dst4[i] = r;
                }
            }
        } else {
            rms_norm_store_vec<block_size, vpt, false, false>(xs, out + t * ncols, ncols, scale, nullptr, nullptr,
                                                              1.0f);
        }
    } else {
        const float* rrow = residual + t * n_streams * ncols;
        float* drow = out + t * ncols;
        float tmp = 0.0f;
        for (int col = tid; col < ncols; col += block_size) {
            float mix = 0.0f;
            for (int64_t s = 0; s < n_streams; ++s)
                mix = fmaf(sigmoid_f32(read_logit[s]), rrow[s * ncols + col], mix);
            tmp += mix * mix;
        }
        tmp = block_reduce_sum<block_size>(tmp, smem);
        const float scale = rsqrtf(tmp / float(ncols) + eps);
        for (int col = tid; col < ncols; col += block_size) {
            float mix = 0.0f;
            for (int64_t s = 0; s < n_streams; ++s)
                mix = fmaf(sigmoid_f32(read_logit[s]), rrow[s * ncols + col], mix);
            float v = scale * mix;
            if constexpr (do_gamma)
                v *= gamma[col];
            drow[col] = v;
        }
    }
}

template <bool do_gamma>
void launch_read_norm(const float* residual, const float* read_logit, const float* gamma, float eps, float* out,
                      int ncols, int64_t n_streams, int64_t n_tokens, cudaStream_t stream) {
    const dim3 grid(unsigned(n_tokens), 1, 1);
    bool vec = (ncols % 4 == 0) && aligned16(residual) && aligned16(out);
    if constexpr (do_gamma)
        vec = vec && aligned16(gamma);

#define AM_LAUNCH_WIDE_READ_NORM(BS, VPT, VEC)                                                                         \
    k_wide_read_norm<BS, VPT, VEC, do_gamma><<<grid, BS, 0, stream>>>(residual, read_logit, gamma, eps, out, ncols,   \
                                                                       n_streams)

    const int n4 = ncols / 4;
    if (vec) {
        if (n4 <= 32)
            AM_LAUNCH_WIDE_READ_NORM(32, 1, true);
        else if (n4 <= 128)
            AM_LAUNCH_WIDE_READ_NORM(128, 1, true);
        else if (n4 <= 256)
            AM_LAUNCH_WIDE_READ_NORM(256, 1, true);
        else if (n4 <= 512)
            AM_LAUNCH_WIDE_READ_NORM(512, 1, true);
        else if (n4 <= 1024)
            AM_LAUNCH_WIDE_READ_NORM(1024, 1, true);
        else if (n4 <= 4096)
            AM_LAUNCH_WIDE_READ_NORM(1024, 4, true);
        else
            AM_LAUNCH_WIDE_READ_NORM(1024, 1, false);
    } else if (ncols < 1024) {
        AM_LAUNCH_WIDE_READ_NORM(256, 1, false);
    } else {
        AM_LAUNCH_WIDE_READ_NORM(1024, 1, false);
    }
#undef AM_LAUNCH_WIDE_READ_NORM
    gpu::check_last_error("wide_residual_read_norm");
}

} // namespace

void wide_residual_init(const float* embd, float* residual, int64_t n_embd, int64_t n_streams, int64_t n_tokens,
                        cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    if (n_embd <= 0 || n_streams <= 0)
        fatal("wide_residual_init: invalid shape n_embd={} n_streams={}", n_embd, n_streams);
    if (embd == nullptr || residual == nullptr)
        fatal("wide_residual_init: null embd or residual pointer");
    const int64_t n_total = n_tokens * n_streams * n_embd;
    const unsigned blocks = unsigned((n_total + kWideBlockSize - 1) / kWideBlockSize);
    k_wide_init<<<blocks, kWideBlockSize, 0, stream>>>(embd, residual, n_embd, n_streams, n_total);
    gpu::check_last_error("wide_residual_init");
}

void wide_residual_read(const float* residual, const float* read_logit, float* out, int64_t n_embd, int64_t n_streams,
                        int64_t n_tokens, cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    if (n_embd <= 0 || n_streams <= 0)
        fatal("wide_residual_read: invalid shape n_embd={} n_streams={}", n_embd, n_streams);
    if (residual == nullptr || read_logit == nullptr || out == nullptr)
        fatal("wide_residual_read: null residual, read_logit or out pointer");
    const int64_t n_total = n_tokens * n_embd;
    const unsigned blocks = unsigned((n_total + kWideBlockSize - 1) / kWideBlockSize);
    k_wide_read<<<blocks, kWideBlockSize, 0, stream>>>(residual, read_logit, out, n_embd, n_streams, n_tokens);
    gpu::check_last_error("wide_residual_read");
}

void wide_residual_read_norm(const float* residual, const float* read_logit, const float* gamma, float eps, float* out,
                             int64_t n_embd, int64_t n_streams, int64_t n_tokens, cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    if (n_embd <= 0 || n_embd > INT32_MAX || n_streams <= 0)
        fatal("wide_residual_read_norm: invalid shape n_embd={} n_streams={}", n_embd, n_streams);
    if (eps < 0.0f)
        fatal("wide_residual_read_norm: negative eps {}", eps);
    if (residual == nullptr || read_logit == nullptr || out == nullptr)
        fatal("wide_residual_read_norm: null residual, read_logit or out pointer");
    if (gamma != nullptr)
        launch_read_norm<true>(residual, read_logit, gamma, eps, out, int(n_embd), n_streams, n_tokens, stream);
    else
        launch_read_norm<false>(residual, read_logit, nullptr, eps, out, int(n_embd), n_streams, n_tokens, stream);
}

void wide_residual_readout(const float* residual, const float* read_logit, float* out, int64_t n_embd,
                           int64_t n_streams, int64_t n_tokens, cudaStream_t stream) {
    wide_residual_read(residual, read_logit, out, n_embd, n_streams, n_tokens, stream);
}

void wide_residual_write(float* residual, const float* update, const float* extra_update, const float* write_logit,
                         const float* retention_logit, float max_forget, int64_t n_embd, int64_t n_streams,
                         int64_t n_tokens, cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    if (n_embd <= 0 || n_streams <= 0)
        fatal("wide_residual_write: invalid shape n_embd={} n_streams={}", n_embd, n_streams);
    if (residual == nullptr || update == nullptr || write_logit == nullptr || retention_logit == nullptr)
        fatal("wide_residual_write: missing residual, update, write_logit or retention_logit");
    const int64_t n_total = n_tokens * n_streams * n_embd;
    const unsigned blocks = unsigned((n_total + kWideBlockSize - 1) / kWideBlockSize);
    k_wide_write<<<blocks, kWideBlockSize, 0, stream>>>(residual, update, extra_update, write_logit,
                                                        retention_logit, max_forget, n_embd, n_streams, n_total);
    gpu::check_last_error("wide_residual_write");
}

} // namespace am::kernels
