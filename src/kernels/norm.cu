// kernels::rms_norm: RMS norm family (plain, per-head, per-stream, gated, scaled without gamma).
// Ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit c59af87cb91392d754ec61674829e3cd2644682c,
// file ggml/src/ggml-cuda/norm.cu (rms_norm_f32). MIT license, Copyright (c) 2023-2026 The ggml authors.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/norm.cuh"
#include "kernels/norm.h"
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
    k_rms_norm<BS, VPT, VEC, do_gamma, do_gate>                                                                        \
        <<<grid, BS, 0, stream>>>(x, gamma, gate, out, ncols, x_stride, group_rows_fd, x_group_stride,                 \
                                  gate_group_stride, gamma_rows_fd, eps, scale_out, q8_1.data, q8_1.n_in)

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
    k_rms_norm_pair<BS, VPT, VEC, do_gamma, do_gate>                                                                   \
        <<<grid, BS, 0, stream>>>(x0, x1, gamma, gate, out0, out1, n_rows, ncols, x_stride, group_rows_fd,             \
                                  x_group_stride, gate_group_stride, gamma_rows_fd, eps, scale_out)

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

} // namespace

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
