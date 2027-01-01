// kernels::rms_norm: RMS norm family (plain, per-head, per-stream, gated, scaled without gamma).
// Ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit c59af87cb91392d754ec61674829e3cd2644682c,
// file ggml/src/ggml-cuda/norm.cu (rms_norm_f32). MIT license, Copyright (c) 2023-2026 The ggml authors.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/comm_host.cuh"
#include "kernels/norm.cuh"
#include "kernels/norm.h"
#include "kernels/p2p_ll.cuh"
#include "kernels/pdl.cuh"
#include "kernels/quant/quantize.cuh"

#include <cstdint>

namespace am::kernels {

namespace {

template <int block_size, int vpt, bool do_vec, bool do_gamma, bool do_gate>
__device__ __forceinline__ void
rms_norm_one_row(const float* __restrict__ x, const float* __restrict__ gamma, const float* __restrict__ gate,
                 float* dst, int64_t row, int ncols, int64_t x_stride, uint3 group_rows_fd, int64_t x_group_stride,
                 int64_t gate_group_stride, uint3 gamma_rows_fd, float eps, float scale_out, float* smem) {
    const float* xr = nullptr;
    const float* zr = nullptr;
    if (group_rows_fd.z > 0) {
        const uint32_t g = fastdiv(uint32_t(row), group_rows_fd);
        const uint32_t r = uint32_t(row) - g * group_rows_fd.z;
        xr = x + int64_t(g) * x_group_stride + int64_t(r) * x_stride;
        if constexpr (do_gate)
            zr = gate + int64_t(g) * gate_group_stride + int64_t(r) * ncols;
    } else {
        xr = x + row * x_stride;
        if constexpr (do_gate)
            zr = gate + row * ncols;
    }
    float* dr = dst + row * ncols;
    const float* gr = nullptr;
    if constexpr (do_gamma) {
        const uint32_t g_row = gamma_rows_fd.z == 1 ? 0 : fastmodulo(uint32_t(row), gamma_rows_fd);
        gr = gamma + int64_t(g_row) * ncols;
    }

    pdl_wait();
    if constexpr (do_vec)
        rms_norm_row_vec<block_size, vpt, do_gamma, do_gate>(xr, dr, ncols, eps, gr, zr, scale_out, smem);
    else
        rms_norm_row_scalar<block_size, do_gamma, do_gate>(xr, dr, ncols, eps, gr, zr, scale_out, smem);
}

template <int block_size, int vpt, bool do_vec, bool do_gamma, bool do_gate>
__global__ void k_rms_norm(const float* x, const float* __restrict__ gamma, const float* __restrict__ gate, float* dst,
                           int ncols, int64_t x_stride, uint3 group_rows_fd, int64_t x_group_stride,
                           int64_t gate_group_stride, uint3 gamma_rows_fd, float eps, float scale_out, void* q8_1,
                           int64_t q8_1_n_in) {
    pdl_trigger();
    constexpr int smem_n = block_size > WARP_SIZE ? block_size / WARP_SIZE : 1;
    __shared__ float smem[smem_n];

    const int64_t row = blockIdx.x;
    rms_norm_one_row<block_size, vpt, do_vec, do_gamma, do_gate>(x, gamma, gate, dst, row, ncols, x_stride,
                                                                 group_rows_fd, x_group_stride, gate_group_stride,
                                                                 gamma_rows_fd, eps, scale_out, smem);
    if (q8_1 != nullptr) {
        __syncthreads();
        q8_1_store_norm_row(dst + row * ncols, row, ncols, q8_1_n_in, q8_1, block_size / WARP_SIZE);
    }
}

// The same row code for two buffers in one launch: grid blocks [0, n_rows) norm (x0, out0), the rest (x1, out1).
template <int block_size, int vpt, bool do_vec, bool do_gamma, bool do_gate>
__global__ void k_rms_norm_pair(const float* x0, const float* x1, const float* __restrict__ gamma,
                                const float* __restrict__ gate, float* out0, float* out1, int64_t n_rows, int ncols,
                                int64_t x_stride, uint3 group_rows_fd, int64_t x_group_stride,
                                int64_t gate_group_stride, uint3 gamma_rows_fd, float eps, float scale_out) {
    pdl_trigger();
    constexpr int smem_n = block_size > WARP_SIZE ? block_size / WARP_SIZE : 1;
    __shared__ float smem[smem_n];

    const bool second = int64_t(blockIdx.x) >= n_rows;
    const int64_t row = int64_t(blockIdx.x) - (second ? n_rows : 0);
    rms_norm_one_row<block_size, vpt, do_vec, do_gamma, do_gate>(
        second ? x1 : x0, gamma, gate, second ? out1 : out0, row, ncols, x_stride, group_rows_fd, x_group_stride,
        gate_group_stride, gamma_rows_fd, eps, scale_out, smem);
}

bool is_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15) == 0;
}

template <bool do_gamma, bool do_gate>
void launch_rms_norm(const float* x, const float* gamma, const float* gate, float* out, int64_t n_rows, int ncols,
                     int64_t x_stride, uint3 group_rows_fd, int64_t x_group_stride, int64_t gate_group_stride,
                     uint3 gamma_rows_fd, float eps, float scale_out, cudaStream_t stream, const Q8_1Out& q8_1) {
    const dim3 grid(unsigned(n_rows), 1, 1);

    bool vec = (ncols % 4 == 0) && (x_stride % 4 == 0) && is_aligned16(x) && is_aligned16(out);
    if (group_rows_fd.z > 0)
        vec = vec && (x_group_stride % 4 == 0);
    if constexpr (do_gamma)
        vec = vec && is_aligned16(gamma);
    if constexpr (do_gate) {
        vec = vec && is_aligned16(gate);
        if (group_rows_fd.z > 0)
            vec = vec && (gate_group_stride % 4 == 0);
    }

#define AM_LAUNCH_RMS(BS, VPT, VEC)                                                                                    \
    launch_pdl(k_rms_norm<BS, VPT, VEC, do_gamma, do_gate>, grid, BS, 0, stream, x, gamma, gate, out, ncols, x_stride, \
               group_rows_fd, x_group_stride, gate_group_stride, gamma_rows_fd, eps, scale_out, q8_1.data, q8_1.n_in)

    const int n4 = ncols / 4;
    if (vec) {
        if (n4 <= 32)
            AM_LAUNCH_RMS(32, 1, true);
        else if (n4 <= 128)
            AM_LAUNCH_RMS(128, 1, true);
        else if (n4 <= 256)
            AM_LAUNCH_RMS(256, 1, true);
        else if (n4 <= 512)
            AM_LAUNCH_RMS(512, 1, true);
        else if (n4 <= 1024)
            AM_LAUNCH_RMS(1024, 1, true);
        else if (n4 <= 4096)
            AM_LAUNCH_RMS(1024, 4, true);
        else
            AM_LAUNCH_RMS(1024, 1, false);
    } else if (ncols < 1024) {
        AM_LAUNCH_RMS(256, 1, false);
    } else {
        AM_LAUNCH_RMS(1024, 1, false);
    }
#undef AM_LAUNCH_RMS

    gpu::check_last_error("rms_norm");
}

template <int block_size, int vpt, bool do_vec, bool do_gamma>
__global__ void k_rms_norm_add(float* __restrict__ residual, const float* __restrict__ add,
                               const float* __restrict__ gamma, float* __restrict__ dst, int ncols, float eps,
                               void* q8_1, int64_t q8_1_n_in) {
    pdl_trigger();
    constexpr int smem_n = block_size > WARP_SIZE ? block_size / WARP_SIZE : 1;
    __shared__ float smem[smem_n];
    const int64_t row = blockIdx.x;
    float* rr = residual + row * ncols;
    const float* ar = add + row * ncols;
    float* dr = dst + row * ncols;
    const int n4 = ncols / 4;
    const int tid = int(threadIdx.x);
    pdl_wait();
    if constexpr (do_vec) {
        float4* rw4 = reinterpret_cast<float4*>(rr);
        const float4* ar4 = reinterpret_cast<const float4*>(ar);
        float4 xs[vpt];
#pragma unroll
        for (int k = 0; k < vpt; ++k) {
            const int i = tid + k * block_size;
            if (i < n4) {
                const float4 x = rw4[i];
                const float4 a = ar4[i];
                xs[k] = make_float4(x.x + a.x, x.y + a.y, x.z + a.z, x.w + a.w);
                rw4[i] = xs[k];
            }
        }
        const float scale = rms_norm_scale_vec<block_size, vpt>(xs, ncols, eps, smem);
        rms_norm_store_vec<block_size, vpt, do_gamma, false>(xs, dr, ncols, scale, do_gamma ? gamma : nullptr, nullptr,
                                                             1.0f);
    } else {
        float tmp = 0.0f;
        for (int col = tid; col < ncols; col += block_size) {
            const float v = rr[col] + ar[col];
            rr[col] = v;
            tmp += v * v;
        }
        tmp = block_reduce_sum<block_size>(tmp, smem);
        const float scale = rsqrtf(tmp / float(ncols) + eps);
        for (int col = tid; col < ncols; col += block_size) {
            float r = scale * rr[col];
            if constexpr (do_gamma)
                r *= gamma[col];
            dr[col] = r;
        }
    }
    if (q8_1 != nullptr) {
        __syncthreads();
        q8_1_store_norm_row(dr, row, ncols, q8_1_n_in, q8_1, block_size / WARP_SIZE);
    }
}

template <int block_size, int vpt, bool do_vec>
__global__ void k_rms_norm_dual(const float* __restrict__ x, const float* __restrict__ gamma0,
                                const float* __restrict__ gamma1, float* __restrict__ out0, float* __restrict__ out1,
                                int ncols, float eps, float scale1, uint3 gamma_rows_fd) {
    pdl_trigger();
    constexpr int smem_n = block_size > WARP_SIZE ? block_size / WARP_SIZE : 1;
    __shared__ float smem[smem_n];
    const int64_t row = blockIdx.x;
    const uint32_t g_row = gamma_rows_fd.z == 1 ? 0 : fastmodulo(uint32_t(row), gamma_rows_fd);
    const float* xr = x + row * ncols;
    const float* g0 = gamma0 + int64_t(g_row) * ncols;
    const float* g1 = gamma1 + int64_t(g_row) * ncols;
    float* o0 = out0 + row * ncols;
    float* o1 = out1 + row * ncols;
    const int n4 = ncols / 4;
    const int tid = int(threadIdx.x);
    pdl_wait();
    if constexpr (do_vec) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        float4 xs[vpt];
#pragma unroll
        for (int k = 0; k < vpt; ++k) {
            const int i = tid + k * block_size;
            if (i < n4)
                xs[k] = x4[i];
        }
        const float scale = rms_norm_scale_vec<block_size, vpt>(xs, ncols, eps, smem);
        rms_norm_store_vec<block_size, vpt, true, false>(xs, o0, ncols, scale, g0, nullptr, 1.0f);
        rms_norm_store_vec<block_size, vpt, true, false>(xs, o1, ncols, scale, g1, nullptr, scale1);
    } else {
        float tmp = 0.0f;
        for (int col = tid; col < ncols; col += block_size)
            tmp += xr[col] * xr[col];
        tmp = block_reduce_sum<block_size>(tmp, smem);
        const float scale = rsqrtf(tmp / float(ncols) + eps);
        for (int col = tid; col < ncols; col += block_size) {
            const float r = scale * xr[col];
            o0[col] = r * g0[col];
            o1[col] = (r * g1[col]) * scale1;
        }
    }
}

template <bool do_gamma>
void launch_rms_norm_add(float* residual, const float* add, const float* gamma, float* out, int64_t n_rows, int ncols,
                         float eps, cudaStream_t stream, const Q8_1Out& q8_1) {
    const dim3 grid(unsigned(n_rows), 1, 1);
    bool vec = (ncols % 4 == 0) && is_aligned16(residual) && is_aligned16(add) && is_aligned16(out);
    if constexpr (do_gamma)
        vec = vec && is_aligned16(gamma);

#define AM_LAUNCH_RMS_ADD(BS, VPT, VEC)                                                                                \
    launch_pdl(k_rms_norm_add<BS, VPT, VEC, do_gamma>, grid, BS, 0, stream, residual, add, gamma, out, ncols, eps,     \
               q8_1.data, q8_1.n_in)

    const int n4 = ncols / 4;
    if (vec) {
        if (n4 <= 32)
            AM_LAUNCH_RMS_ADD(32, 1, true);
        else if (n4 <= 128)
            AM_LAUNCH_RMS_ADD(128, 1, true);
        else if (n4 <= 256)
            AM_LAUNCH_RMS_ADD(256, 1, true);
        else if (n4 <= 512)
            AM_LAUNCH_RMS_ADD(512, 1, true);
        else if (n4 <= 1024)
            AM_LAUNCH_RMS_ADD(1024, 1, true);
        else if (n4 <= 4096)
            AM_LAUNCH_RMS_ADD(1024, 4, true);
        else
            AM_LAUNCH_RMS_ADD(1024, 1, false);
    } else if (ncols < 1024) {
        AM_LAUNCH_RMS_ADD(256, 1, false);
    } else {
        AM_LAUNCH_RMS_ADD(1024, 1, false);
    }
#undef AM_LAUNCH_RMS_ADD
    gpu::check_last_error("rms_norm_add");
}

void launch_rms_norm_dual(const float* x, const float* gamma0, float* out0, const float* gamma1, float* out1,
                          int64_t n_rows, int ncols, float eps, float scale1, uint3 gamma_rows_fd,
                          cudaStream_t stream) {
    const dim3 grid(unsigned(n_rows), 1, 1);
    bool vec = (ncols % 4 == 0) && is_aligned16(x) && is_aligned16(out0) && is_aligned16(out1) &&
               is_aligned16(gamma0) && is_aligned16(gamma1);

#define AM_LAUNCH_RMS_DUAL(BS, VPT, VEC)                                                                               \
    launch_pdl(k_rms_norm_dual<BS, VPT, VEC>, grid, BS, 0, stream, x, gamma0, gamma1, out0, out1, ncols, eps, scale1,  \
               gamma_rows_fd)

    const int n4 = ncols / 4;
    if (vec) {
        if (n4 <= 32)
            AM_LAUNCH_RMS_DUAL(32, 1, true);
        else if (n4 <= 128)
            AM_LAUNCH_RMS_DUAL(128, 1, true);
        else if (n4 <= 256)
            AM_LAUNCH_RMS_DUAL(256, 1, true);
        else if (n4 <= 512)
            AM_LAUNCH_RMS_DUAL(512, 1, true);
        else if (n4 <= 1024)
            AM_LAUNCH_RMS_DUAL(1024, 1, true);
        else if (n4 <= 4096)
            AM_LAUNCH_RMS_DUAL(1024, 4, true);
        else
            AM_LAUNCH_RMS_DUAL(1024, 1, false);
    } else if (ncols < 1024) {
        AM_LAUNCH_RMS_DUAL(256, 1, false);
    } else {
        AM_LAUNCH_RMS_DUAL(1024, 1, false);
    }
#undef AM_LAUNCH_RMS_DUAL
    gpu::check_last_error("rms_norm_dual");
}

template <bool do_gamma, bool do_gate>
void launch_rms_norm_pair(const float* x0, const float* x1, const float* gamma, const float* gate, float* out0,
                          float* out1, int64_t n_rows, int ncols, int64_t x_stride, uint3 group_rows_fd,
                          int64_t x_group_stride, int64_t gate_group_stride, uint3 gamma_rows_fd, float eps,
                          float scale_out, cudaStream_t stream) {
    const dim3 grid(unsigned(2 * n_rows), 1, 1);

    bool vec = (ncols % 4 == 0) && (x_stride % 4 == 0) && is_aligned16(x0) && is_aligned16(x1) && is_aligned16(out0) &&
               is_aligned16(out1);
    if (group_rows_fd.z > 0)
        vec = vec && (x_group_stride % 4 == 0);
    if constexpr (do_gamma)
        vec = vec && is_aligned16(gamma);
    if constexpr (do_gate) {
        vec = vec && is_aligned16(gate);
        if (group_rows_fd.z > 0)
            vec = vec && (gate_group_stride % 4 == 0);
    }

#define AM_LAUNCH_RMS_PAIR(BS, VPT, VEC)                                                                               \
    launch_pdl(k_rms_norm_pair<BS, VPT, VEC, do_gamma, do_gate>, grid, BS, 0, stream, x0, x1, gamma, gate, out0, out1, \
               n_rows, ncols, x_stride, group_rows_fd, x_group_stride, gate_group_stride, gamma_rows_fd, eps,          \
               scale_out)

    const int n4 = ncols / 4;
    if (vec) {
        if (n4 <= 32)
            AM_LAUNCH_RMS_PAIR(32, 1, true);
        else if (n4 <= 128)
            AM_LAUNCH_RMS_PAIR(128, 1, true);
        else if (n4 <= 256)
            AM_LAUNCH_RMS_PAIR(256, 1, true);
        else if (n4 <= 512)
            AM_LAUNCH_RMS_PAIR(512, 1, true);
        else if (n4 <= 1024)
            AM_LAUNCH_RMS_PAIR(1024, 1, true);
        else if (n4 <= 4096)
            AM_LAUNCH_RMS_PAIR(1024, 4, true);
        else
            AM_LAUNCH_RMS_PAIR(1024, 1, false);
    } else if (ncols < 1024) {
        AM_LAUNCH_RMS_PAIR(256, 1, false);
    } else {
        AM_LAUNCH_RMS_PAIR(1024, 1, false);
    }
#undef AM_LAUNCH_RMS_PAIR

    gpu::check_last_error("rms_norm_pair");
}

template <int block_size, int vpt, bool do_vec, bool do_gamma>
__global__ void __launch_bounds__(block_size)
    k_rms_norm_allreduce_ll(float* __restrict__ x, const float* __restrict__ gamma, int ncols, float eps,
                            uint64_t* seq_dev, const uint2* my_lines, uint2* peer_lines, int64_t slot_lines) {
    constexpr int smem_n = block_size > WARP_SIZE ? block_size / WARP_SIZE : 1;
    __shared__ float smem[smem_n];
    const P2pLlCall c = p2p_ll_begin(seq_dev, slot_lines);
    for (int col = threadIdx.x; col < ncols; col += block_size)
        p2p_ll_store(peer_lines, c.off + col, __float_as_uint(x[col]), c.flag);
    for (int col = threadIdx.x; col < ncols; col += block_size)
        x[col] = x[col] + p2p_ll_wait_value(my_lines, c.off + col, c.flag);
    p2p_ll_end(seq_dev, c.seq);
    if constexpr (do_vec)
        rms_norm_row_vec<block_size, vpt, do_gamma, false>(x, x, ncols, eps, gamma, nullptr, 1.0f, smem);
    else
        rms_norm_row_scalar<block_size, do_gamma, false>(x, x, ncols, eps, gamma, nullptr, 1.0f, smem);
}

template <bool do_gamma>
void launch_rms_norm_allreduce_ll(float* x, const float* gamma, int ncols, float eps, uint64_t* seq_dev,
                                  const uint2* my_lines, uint2* peer_lines, int64_t slot_lines, cudaStream_t stream) {
    bool vec = (ncols % 4 == 0) && is_aligned16(x);
    if constexpr (do_gamma)
        vec = vec && is_aligned16(gamma);
#define AM_LAUNCH_LL_NORM(BS, VPT, VEC)                                                                                \
    k_rms_norm_allreduce_ll<BS, VPT, VEC, do_gamma>                                                                    \
        <<<1, BS, 0, stream>>>(x, gamma, ncols, eps, seq_dev, my_lines, peer_lines, slot_lines)
    const int n4 = ncols / 4;
    if (vec) {
        if (n4 <= 32)
            AM_LAUNCH_LL_NORM(32, 1, true);
        else if (n4 <= 128)
            AM_LAUNCH_LL_NORM(128, 1, true);
        else if (n4 <= 256)
            AM_LAUNCH_LL_NORM(256, 1, true);
        else if (n4 <= 512)
            AM_LAUNCH_LL_NORM(512, 1, true);
        else if (n4 <= 1024)
            AM_LAUNCH_LL_NORM(1024, 1, true);
        else if (n4 <= 4096)
            AM_LAUNCH_LL_NORM(1024, 4, true);
        else
            AM_LAUNCH_LL_NORM(1024, 1, false);
    } else if (ncols < 1024) {
        AM_LAUNCH_LL_NORM(256, 1, false);
    } else {
        AM_LAUNCH_LL_NORM(1024, 1, false);
    }
#undef AM_LAUNCH_LL_NORM
    gpu::check_last_error("rms_norm_allreduce_f32_ll");
}

template <int block_size, int vpt, bool do_vec, bool do_gamma>
__global__ void __launch_bounds__(block_size)
    k_rms_norm_allreduce_host(float* __restrict__ x, const float* __restrict__ gamma, int ncols, float eps, int rank,
                              int world_size, uint64_t* seq_dev, float* host_data, uint64_t* host_flags,
                              int64_t slot_stride) {
    constexpr int smem_n = block_size > WARP_SIZE ? block_size / WARP_SIZE : 1;
    __shared__ float smem[smem_n];
    comm_host_ll_allreduce_cta<block_size, do_vec>(x, ncols, rank, world_size, seq_dev, host_data, host_flags,
                                                   slot_stride);
    if constexpr (do_vec)
        rms_norm_row_vec<block_size, vpt, do_gamma, false>(x, x, ncols, eps, gamma, nullptr, 1.0f, smem);
    else
        rms_norm_row_scalar<block_size, do_gamma, false>(x, x, ncols, eps, gamma, nullptr, 1.0f, smem);
}

template <bool do_gamma>
void launch_rms_norm_allreduce_host(float* x, const float* gamma, int ncols, float eps, int rank, int world_size,
                                    uint64_t* seq_dev, float* host_data, uint64_t* host_flags, int64_t slot_stride,
                                    cudaStream_t stream) {
    bool vec = (ncols % 4 == 0) && is_aligned16(x) && is_aligned16(host_data) && ((slot_stride & 3) == 0);
    if constexpr (do_gamma)
        vec = vec && is_aligned16(gamma);
#define AM_LAUNCH_HOST_NORM(BS, VPT, VEC)                                                                              \
    k_rms_norm_allreduce_host<BS, VPT, VEC, do_gamma><<<1, BS, 0, stream>>>(                                           \
        x, gamma, ncols, eps, rank, world_size, seq_dev, host_data, host_flags, slot_stride)
    const int n4 = ncols / 4;
    if (vec) {
        if (n4 <= 32)
            AM_LAUNCH_HOST_NORM(32, 1, true);
        else if (n4 <= 128)
            AM_LAUNCH_HOST_NORM(128, 1, true);
        else if (n4 <= 256)
            AM_LAUNCH_HOST_NORM(256, 1, true);
        else if (n4 <= 512)
            AM_LAUNCH_HOST_NORM(512, 1, true);
        else if (n4 <= 1024)
            AM_LAUNCH_HOST_NORM(1024, 1, true);
        else if (n4 <= 4096)
            AM_LAUNCH_HOST_NORM(1024, 4, true);
        else
            AM_LAUNCH_HOST_NORM(1024, 1, false);
    } else if (ncols < 1024) {
        AM_LAUNCH_HOST_NORM(256, 1, false);
    } else {
        AM_LAUNCH_HOST_NORM(1024, 1, false);
    }
#undef AM_LAUNCH_HOST_NORM
    gpu::check_last_error("rms_norm_allreduce_f32_host");
}

} // namespace

void rms_norm_allreduce_f32_ll(float* x, const float* gamma, int64_t row_size, float eps, uint64_t* seq_dev,
                               const void* my_lines, void* peer_lines, int64_t slot_lines, cudaStream_t stream) {
    if (row_size <= 0)
        return;
    if (row_size > slot_lines)
        fatal("rms_norm_allreduce_f32_ll: {} elements exceed the {}-element LL slot", row_size, slot_lines);
    if (x == nullptr || seq_dev == nullptr || my_lines == nullptr || peer_lines == nullptr)
        fatal("rms_norm_allreduce_f32_ll: missing buffer");
    const auto* my = static_cast<const uint2*>(my_lines);
    auto* peer = static_cast<uint2*>(peer_lines);
    if (gamma != nullptr)
        launch_rms_norm_allreduce_ll<true>(x, gamma, int(row_size), eps, seq_dev, my, peer, slot_lines, stream);
    else
        launch_rms_norm_allreduce_ll<false>(x, nullptr, int(row_size), eps, seq_dev, my, peer, slot_lines, stream);
}

void rms_norm_allreduce_f32_host(float* x, const float* gamma, int64_t row_size, float eps, int rank, int world_size,
                                 uint64_t* seq_dev, float* host_data, uint64_t* host_flags, int64_t slot_stride,
                                 cudaStream_t stream) {
    if (row_size <= 0)
        return;
    if (row_size > slot_stride)
        fatal("rms_norm_allreduce_f32_host: {} elements exceed the {}-element slot", row_size, slot_stride);
    if (x == nullptr || seq_dev == nullptr || host_data == nullptr || host_flags == nullptr)
        fatal("rms_norm_allreduce_f32_host: missing buffer");
    if (gamma != nullptr)
        launch_rms_norm_allreduce_host<true>(x, gamma, int(row_size), eps, rank, world_size, seq_dev, host_data,
                                             host_flags, slot_stride, stream);
    else
        launch_rms_norm_allreduce_host<false>(x, nullptr, int(row_size), eps, rank, world_size, seq_dev, host_data,
                                              host_flags, slot_stride, stream);
}

void rms_norm(const float* x, const float* gamma, float* out, int64_t n_rows, int64_t row_size, int64_t gamma_rows,
              float eps, const RmsNormEpilogue& epilogue, cudaStream_t stream, const Q8_1Out& q8_1) {
    if (n_rows <= 0)
        return;
    if (row_size <= 0 || row_size > INT32_MAX)
        fatal("rms_norm: invalid row_size {}", row_size);
    if (eps < 0.0f)
        fatal("rms_norm: negative eps {}", eps);
    if (gamma != nullptr && gamma_rows <= 0)
        fatal("rms_norm: gamma_rows {} must be >= 1 when gamma is non-null", gamma_rows);
    const int64_t x_stride = epilogue.x_stride == 0 ? row_size : epilogue.x_stride;
    if (x_stride < row_size)
        fatal("rms_norm: x_stride {} < row_size {}", x_stride, row_size);
    if (q8_1.data != nullptr &&
        (q8_1.n_in <= 0 || q8_1.n_in % row_size != 0 || (n_rows * row_size) % q8_1.n_in != 0 || row_size % QK8_1 != 0))
        fatal("rms_norm: q8_1 row width {} does not tile {} rows of {}", q8_1.n_in, n_rows, row_size);

    if (epilogue.group_rows < 0)
        fatal("rms_norm: negative group_rows {}", epilogue.group_rows);
    const uint3 group_rows_fd =
        epilogue.group_rows > 0 ? init_fastdiv_values(uint64_t(epilogue.group_rows)) : make_uint3(0, 0, 0);
    const int64_t x_group_stride =
        epilogue.x_group_stride == 0 ? epilogue.group_rows * x_stride : epilogue.x_group_stride;
    const int64_t gate_group_stride =
        epilogue.gate_group_stride == 0 ? epilogue.group_rows * row_size : epilogue.gate_group_stride;

    const uint3 gamma_rows_fd = gamma != nullptr ? init_fastdiv_values(uint64_t(gamma_rows)) : make_uint3(0, 0, 0);
    const bool has_gamma = gamma != nullptr;
    const bool has_gate = epilogue.gate != nullptr;

    if (has_gamma && has_gate)
        launch_rms_norm<true, true>(x, gamma, epilogue.gate, out, n_rows, int(row_size), x_stride, group_rows_fd,
                                    x_group_stride, gate_group_stride, gamma_rows_fd, eps, epilogue.scale, stream,
                                    q8_1);
    else if (has_gamma)
        launch_rms_norm<true, false>(x, gamma, nullptr, out, n_rows, int(row_size), x_stride, group_rows_fd,
                                     x_group_stride, gate_group_stride, gamma_rows_fd, eps, epilogue.scale, stream,
                                     q8_1);
    else if (has_gate)
        launch_rms_norm<false, true>(x, nullptr, epilogue.gate, out, n_rows, int(row_size), x_stride, group_rows_fd,
                                     x_group_stride, gate_group_stride, gamma_rows_fd, eps, epilogue.scale, stream,
                                     q8_1);
    else
        launch_rms_norm<false, false>(x, nullptr, nullptr, out, n_rows, int(row_size), x_stride, group_rows_fd,
                                      x_group_stride, gate_group_stride, gamma_rows_fd, eps, epilogue.scale, stream,
                                      q8_1);
}

void rms_norm(const float* x, const float* gamma, float* out, int64_t n_rows, int64_t row_size, int64_t gamma_rows,
              float eps, cudaStream_t stream, const Q8_1Out& q8_1) {
    rms_norm(x, gamma, out, n_rows, row_size, gamma_rows, eps, RmsNormEpilogue{}, stream, q8_1);
}

void rms_norm_add(float* residual, const float* add, const float* gamma, float* out, int64_t n_rows, int64_t row_size,
                  int64_t gamma_rows, float eps, cudaStream_t stream, const Q8_1Out& q8_1) {
    if (n_rows <= 0)
        return;
    if (row_size <= 0 || row_size > INT32_MAX)
        fatal("rms_norm_add: invalid row_size {}", row_size);
    if (eps < 0.0f)
        fatal("rms_norm_add: negative eps {}", eps);
    if (gamma_rows <= 0)
        fatal("rms_norm_add: gamma_rows {} must be >= 1", gamma_rows);
    if (q8_1.data != nullptr &&
        (q8_1.n_in <= 0 || q8_1.n_in % row_size != 0 || (n_rows * row_size) % q8_1.n_in != 0 || row_size % QK8_1 != 0))
        fatal("rms_norm_add: q8_1 row width {} does not tile {} rows of {}", q8_1.n_in, n_rows, row_size);
    if (gamma_rows != 1)
        fatal("rms_norm_add: gamma_rows {} > 1 is not supported", gamma_rows);
    launch_rms_norm_add<true>(residual, add, gamma, out, n_rows, int(row_size), eps, stream, q8_1);
}

void rms_norm_dual(const float* x, const float* gamma0, float* out0, const float* gamma1, float* out1, int64_t n_rows,
                   int64_t row_size, int64_t gamma_rows, float eps, float scale1, cudaStream_t stream) {
    if (n_rows <= 0)
        return;
    if (row_size <= 0 || row_size > INT32_MAX)
        fatal("rms_norm_dual: invalid row_size {}", row_size);
    if (eps < 0.0f)
        fatal("rms_norm_dual: negative eps {}", eps);
    if (gamma_rows <= 0)
        fatal("rms_norm_dual: gamma_rows {} must be >= 1", gamma_rows);
    const uint3 gamma_rows_fd = gamma_rows == 1 ? make_uint3(1, 0, 1) : init_fastdiv_values(uint64_t(gamma_rows));
    launch_rms_norm_dual(x, gamma0, out0, gamma1, out1, n_rows, int(row_size), eps, scale1, gamma_rows_fd, stream);
}

void rms_norm_pair(const float* x0, const float* x1, const float* gamma, float* out0, float* out1, int64_t n_rows,
                   int64_t row_size, int64_t gamma_rows, float eps, const RmsNormEpilogue& epilogue,
                   cudaStream_t stream) {
    if (n_rows <= 0)
        return;
    if (row_size <= 0 || row_size > INT32_MAX)
        fatal("rms_norm_pair: invalid row_size {}", row_size);
    if (eps < 0.0f)
        fatal("rms_norm_pair: negative eps {}", eps);
    if (gamma != nullptr && gamma_rows <= 0)
        fatal("rms_norm_pair: gamma_rows {} must be >= 1 when gamma is non-null", gamma_rows);
    const int64_t x_stride = epilogue.x_stride == 0 ? row_size : epilogue.x_stride;
    if (x_stride < row_size)
        fatal("rms_norm_pair: x_stride {} < row_size {}", x_stride, row_size);
    if (epilogue.group_rows < 0)
        fatal("rms_norm_pair: negative group_rows {}", epilogue.group_rows);
    const uint3 group_rows_fd =
        epilogue.group_rows > 0 ? init_fastdiv_values(uint64_t(epilogue.group_rows)) : make_uint3(0, 0, 0);
    const int64_t x_group_stride =
        epilogue.x_group_stride == 0 ? epilogue.group_rows * x_stride : epilogue.x_group_stride;
    const int64_t gate_group_stride =
        epilogue.gate_group_stride == 0 ? epilogue.group_rows * row_size : epilogue.gate_group_stride;
    const uint3 gamma_rows_fd = gamma != nullptr ? init_fastdiv_values(uint64_t(gamma_rows)) : make_uint3(0, 0, 0);

    if (gamma != nullptr && epilogue.gate != nullptr)
        launch_rms_norm_pair<true, true>(x0, x1, gamma, epilogue.gate, out0, out1, n_rows, int(row_size), x_stride,
                                         group_rows_fd, x_group_stride, gate_group_stride, gamma_rows_fd, eps,
                                         epilogue.scale, stream);
    else if (gamma != nullptr)
        launch_rms_norm_pair<true, false>(x0, x1, gamma, nullptr, out0, out1, n_rows, int(row_size), x_stride,
                                          group_rows_fd, x_group_stride, gate_group_stride, gamma_rows_fd, eps,
                                          epilogue.scale, stream);
    else if (epilogue.gate != nullptr)
        launch_rms_norm_pair<false, true>(x0, x1, nullptr, epilogue.gate, out0, out1, n_rows, int(row_size), x_stride,
                                          group_rows_fd, x_group_stride, gate_group_stride, gamma_rows_fd, eps,
                                          epilogue.scale, stream);
    else
        launch_rms_norm_pair<false, false>(x0, x1, nullptr, nullptr, out0, out1, n_rows, int(row_size), x_stride,
                                           group_rows_fd, x_group_stride, gate_group_stride, gamma_rows_fd, eps,
                                           epilogue.scale, stream);
}

} // namespace am::kernels
