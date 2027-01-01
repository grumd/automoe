// Wide-residual stream kernels: init, read/readout, fused read + RMS norm, and in-place write with retention.
// Formulas follow the Mistral vLLM reference (vllm/models/mistral/mistral_large5/nvidia/wide_residual.py), with the
// read/write/retention transforms pre-applied by the GGUF converter (see wide_residual.h).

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

__global__ void k_wide_init(const float* __restrict__ embd, float* __restrict__ residual, int64_t n_embd,
                            int64_t n_streams, int64_t n_total) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_total)
        return;
    const int64_t i = idx % n_embd;
    const int64_t t = idx / (n_embd * n_streams);
    residual[idx] = embd[t * n_embd + i];
}

__global__ void k_wide_read(const float* __restrict__ residual, const float* __restrict__ read_scale,
                            float* __restrict__ out, int64_t n_embd, int64_t n_streams, int64_t n_tokens) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_tokens * n_embd)
        return;
    const int64_t t = idx / n_embd;
    const int64_t i = idx - t * n_embd;
    const int64_t base = t * n_streams * n_embd + i;
    float mix = 0.0f;
    for (int64_t s = 0; s < n_streams; ++s)
        mix = fmaf(read_scale[s], residual[base + s * n_embd], mix);
    out[idx] = mix;
}

__global__ void k_wide_write(float* __restrict__ residual, const float* __restrict__ update,
                             const float* __restrict__ extra_update, const float* __restrict__ write_scale,
                             const float* __restrict__ retention, int64_t n_embd, int64_t n_streams,
                             int64_t n_total) {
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
    residual[idx] = fmaf(upd, write_scale[s], residual[idx] * retention[s]);
}

// Shared row body of the fused read + RMS norm: one block computes one token row `t`.
template <int block_size, int vpt, bool do_vec, bool do_gamma>
__device__ __forceinline__ void wide_read_norm_row(const float* __restrict__ residual,
                                                   const float* __restrict__ read_scale,
                                                   const float* __restrict__ gamma, float eps,
                                                   float* __restrict__ out, int64_t t, int ncols,
                                                   int64_t n_streams, float* smem) {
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
                    const float f = read_scale[s];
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
                mix = fmaf(read_scale[s], rrow[s * ncols + col], mix);
            tmp += mix * mix;
        }
        tmp = block_reduce_sum<block_size>(tmp, smem);
        const float scale = rsqrtf(tmp / float(ncols) + eps);
        for (int col = tid; col < ncols; col += block_size) {
            float mix = 0.0f;
            for (int64_t s = 0; s < n_streams; ++s)
                mix = fmaf(read_scale[s], rrow[s * ncols + col], mix);
            float v = scale * mix;
            if constexpr (do_gamma)
                v *= gamma[col];
            drow[col] = v;
        }
    }
}

// Fused read + RMS norm. One block per token row.
template <int block_size, int vpt, bool do_vec, bool do_gamma>
__global__ void k_wide_read_norm(const float* __restrict__ residual, const float* __restrict__ read_scale,
                                 const float* __restrict__ gamma, float eps, float* __restrict__ out, int ncols,
                                 int64_t n_streams) {
    constexpr int smem_n = block_size > WARP_SIZE ? block_size / WARP_SIZE : 1;
    __shared__ float smem[smem_n];
    wide_read_norm_row<block_size, vpt, do_vec, do_gamma>(residual, read_scale, gamma, eps, out, blockIdx.x, ncols,
                                                         n_streams, smem);
}

// Fused wide-residual write followed by stream mix + RMS norm: bit-identical to wide_residual_write then
// wide_residual_read_norm, one block per token row so the RMS reduction has the same geometry.
template <int block_size, int vpt, bool do_vec, bool do_gamma>
__global__ void k_wide_write_read_norm(float* __restrict__ residual, const float* __restrict__ update,
                                       const float* __restrict__ extra_update,
                                       const float* __restrict__ write_scale, const float* __restrict__ retention,
                                       const float* __restrict__ read_scale, const float* __restrict__ gamma,
                                       float eps, float* __restrict__ out, int ncols, int64_t n_streams,
                                       bool upd_vec) {
    constexpr int smem_n = block_size > WARP_SIZE ? block_size / WARP_SIZE : 1;
    __shared__ float smem[smem_n];
    const int64_t t = blockIdx.x;
    const int tid = threadIdx.x;
    const float* upd_row = update + t * ncols;
    const float* ex_row = extra_update != nullptr ? extra_update + t * ncols : nullptr;

    if constexpr (do_vec) {
        const int ncols4 = ncols / 4;
        float4* r4 = reinterpret_cast<float4*>(residual + t * n_streams * ncols);
        for (int k = 0; k < vpt; ++k) {
            const int i = tid + k * block_size;
            if (i >= ncols4)
                continue;
            float4 upd;
            if (upd_vec) {
                upd = reinterpret_cast<const float4*>(upd_row)[i];
                if (ex_row != nullptr) {
                    const float4 ex = reinterpret_cast<const float4*>(ex_row)[i];
                    upd.x += ex.x;
                    upd.y += ex.y;
                    upd.z += ex.z;
                    upd.w += ex.w;
                }
            } else {
                const int64_t c = int64_t(i) * 4;
                upd = make_float4(upd_row[c], upd_row[c + 1], upd_row[c + 2], upd_row[c + 3]);
                if (ex_row != nullptr) {
                    upd.x += ex_row[c];
                    upd.y += ex_row[c + 1];
                    upd.z += ex_row[c + 2];
                    upd.w += ex_row[c + 3];
                }
            }
            for (int64_t s = 0; s < n_streams; ++s) {
                const float ws = write_scale[s];
                const float rt = retention[s];
                float4* rp = r4 + s * ncols4 + i;
                const float4 r = *rp;
                *rp = make_float4(fmaf(upd.x, ws, r.x * rt), fmaf(upd.y, ws, r.y * rt),
                                  fmaf(upd.z, ws, r.z * rt), fmaf(upd.w, ws, r.w * rt));
            }
        }
        __syncthreads();
    } else {
        for (int col = tid; col < ncols; col += block_size) {
            float upd = upd_row[col];
            if (ex_row != nullptr)
                upd += ex_row[col];
            float* r = residual + t * n_streams * ncols + col;
            for (int64_t s = 0; s < n_streams; ++s)
                r[s * ncols] = fmaf(upd, write_scale[s], r[s * ncols] * retention[s]);
        }
        __syncthreads();
    }
    wide_read_norm_row<block_size, vpt, do_vec, do_gamma>(residual, read_scale, gamma, eps, out, t, ncols,
                                                         n_streams, smem);
}

template <bool do_gamma>
void launch_read_norm(const float* residual, const float* read_scale, const float* gamma, float eps, float* out,
                      int ncols, int64_t n_streams, int64_t n_tokens, cudaStream_t stream) {
    const dim3 grid(unsigned(n_tokens), 1, 1);
    bool vec = (ncols % 4 == 0) && aligned16(residual) && aligned16(out);
    if constexpr (do_gamma)
        vec = vec && aligned16(gamma);

#define AM_LAUNCH_WIDE_READ_NORM(BS, VPT, VEC)                                                                         \
    k_wide_read_norm<BS, VPT, VEC, do_gamma><<<grid, BS, 0, stream>>>(residual, read_scale, gamma, eps, out, ncols,   \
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

template <bool do_gamma>
void launch_write_read_norm(float* residual, const float* update, const float* extra_update, const float* write_scale,
                            const float* retention, const float* read_scale, const float* gamma, float eps, float* out,
                            int ncols, int64_t n_streams, int64_t n_tokens, cudaStream_t stream) {
    const dim3 grid(unsigned(n_tokens), 1, 1);
    bool vec = (ncols % 4 == 0) && aligned16(residual) && aligned16(out) && aligned16(update);
    if (extra_update != nullptr)
        vec = vec && aligned16(extra_update);
    if constexpr (do_gamma)
        vec = vec && aligned16(gamma);
    // The row kernel preserves the separate read_norm's vector/scalar geometry; upd_vec only selects scalar loads of
    // the update row when update alignment differs, leaving the write arithmetic identical.
    bool read_vec = (ncols % 4 == 0) && aligned16(residual) && aligned16(out);
    if constexpr (do_gamma)
        read_vec = read_vec && aligned16(gamma);

#define AM_LAUNCH_WIDE_WRITE_READ_NORM(BS, VPT, VEC)                                                                   \
    k_wide_write_read_norm<BS, VPT, VEC, do_gamma><<<grid, BS, 0, stream>>>(                                           \
        residual, update, extra_update, write_scale, retention, read_scale, gamma, eps, out, ncols, n_streams, vec)

    const int n4 = ncols / 4;
    if (read_vec) {
        if (n4 <= 32)
            AM_LAUNCH_WIDE_WRITE_READ_NORM(32, 1, true);
        else if (n4 <= 128)
            AM_LAUNCH_WIDE_WRITE_READ_NORM(128, 1, true);
        else if (n4 <= 256)
            AM_LAUNCH_WIDE_WRITE_READ_NORM(256, 1, true);
        else if (n4 <= 512)
            AM_LAUNCH_WIDE_WRITE_READ_NORM(512, 1, true);
        else if (n4 <= 1024)
            AM_LAUNCH_WIDE_WRITE_READ_NORM(1024, 1, true);
        else if (n4 <= 4096)
            AM_LAUNCH_WIDE_WRITE_READ_NORM(1024, 4, true);
        else
            AM_LAUNCH_WIDE_WRITE_READ_NORM(1024, 1, false);
    } else if (ncols < 1024) {
        AM_LAUNCH_WIDE_WRITE_READ_NORM(256, 1, false);
    } else {
        AM_LAUNCH_WIDE_WRITE_READ_NORM(1024, 1, false);
    }
#undef AM_LAUNCH_WIDE_WRITE_READ_NORM
    gpu::check_last_error("wide_residual_write_read_norm");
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

void wide_residual_read(const float* residual, const float* read_scale, float* out, int64_t n_embd,
                        int64_t n_streams, int64_t n_tokens, cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    if (n_embd <= 0 || n_streams <= 0)
        fatal("wide_residual_read: invalid shape n_embd={} n_streams={}", n_embd, n_streams);
    if (residual == nullptr || read_scale == nullptr || out == nullptr)
        fatal("wide_residual_read: null residual, read_scale or out pointer");
    const int64_t n_total = n_tokens * n_embd;
    const unsigned blocks = unsigned((n_total + kWideBlockSize - 1) / kWideBlockSize);
    k_wide_read<<<blocks, kWideBlockSize, 0, stream>>>(residual, read_scale, out, n_embd, n_streams, n_tokens);
    gpu::check_last_error("wide_residual_read");
}

void wide_residual_read_norm(const float* residual, const float* read_scale, const float* gamma, float eps, float* out,
                             int64_t n_embd, int64_t n_streams, int64_t n_tokens, cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    if (n_embd <= 0 || n_embd > INT32_MAX || n_streams <= 0)
        fatal("wide_residual_read_norm: invalid shape n_embd={} n_streams={}", n_embd, n_streams);
    if (eps < 0.0f)
        fatal("wide_residual_read_norm: negative eps {}", eps);
    if (residual == nullptr || read_scale == nullptr || out == nullptr)
        fatal("wide_residual_read_norm: null residual, read_scale or out pointer");
    if (gamma != nullptr)
        launch_read_norm<true>(residual, read_scale, gamma, eps, out, int(n_embd), n_streams, n_tokens, stream);
    else
        launch_read_norm<false>(residual, read_scale, nullptr, eps, out, int(n_embd), n_streams, n_tokens, stream);
}

void wide_residual_readout(const float* residual, const float* read_scale, float* out, int64_t n_embd,
                           int64_t n_streams, int64_t n_tokens, cudaStream_t stream) {
    wide_residual_read(residual, read_scale, out, n_embd, n_streams, n_tokens, stream);
}

void wide_residual_write(float* residual, const float* update, const float* extra_update, const float* write_scale,
                         const float* retention, int64_t n_embd, int64_t n_streams, int64_t n_tokens,
                         cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    if (n_embd <= 0 || n_streams <= 0)
        fatal("wide_residual_write: invalid shape n_embd={} n_streams={}", n_embd, n_streams);
    if (residual == nullptr || update == nullptr || write_scale == nullptr || retention == nullptr)
        fatal("wide_residual_write: missing residual, update, write_scale or retention");
    const int64_t n_total = n_tokens * n_streams * n_embd;
    const unsigned blocks = unsigned((n_total + kWideBlockSize - 1) / kWideBlockSize);
    k_wide_write<<<blocks, kWideBlockSize, 0, stream>>>(residual, update, extra_update, write_scale, retention, n_embd,
                                                        n_streams, n_total);
    gpu::check_last_error("wide_residual_write");
}

void wide_residual_write_read_norm(float* residual, const float* update, const float* extra_update,
                                   const float* write_scale, const float* retention, const float* read_scale,
                                   const float* gamma, float eps, float* out, int64_t n_embd, int64_t n_streams,
                                   int64_t n_tokens, cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    if (n_embd <= 0 || n_embd > INT32_MAX || n_streams <= 0)
        fatal("wide_residual_write_read_norm: invalid shape n_embd={} n_streams={}", n_embd, n_streams);
    if (eps < 0.0f)
        fatal("wide_residual_write_read_norm: negative eps {}", eps);
    if (residual == nullptr || update == nullptr || write_scale == nullptr || retention == nullptr ||
        read_scale == nullptr || out == nullptr)
        fatal("wide_residual_write_read_norm: missing residual, update, scale, retention, read_scale or out");
    if (gamma != nullptr)
        launch_write_read_norm<true>(residual, update, extra_update, write_scale, retention, read_scale, gamma, eps, out,
                                     int(n_embd), n_streams, n_tokens, stream);
    else
        launch_write_read_norm<false>(residual, update, extra_update, write_scale, retention, read_scale, nullptr, eps,
                                      out, int(n_embd), n_streams, n_tokens, stream);
}

} // namespace am::kernels
