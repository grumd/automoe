// kernels::swiglu and kernels::sigmoid_mul.
// Ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit c59af87cb91392d754ec61674829e3cd2644682c,
// files ggml/src/ggml-cuda/unary.cu and unary.cuh. MIT license, Copyright (c) 2023-2026 The ggml authors.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/activations.h"

#include <cstdint>

namespace am::kernels {

namespace {

constexpr int kActBlockSize = 256;

__global__ void k_swiglu(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ out,
                         int64_t n_total, int64_t row_size, int64_t gate_stride, int64_t up_stride) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_total)
        return;
    const int64_t row = i / row_size;
    const int64_t col = i - row * row_size;
    const float g = gate[row * gate_stride + col];
    const float u = up[row * up_stride + col];
    out[i] = (g / (1.0f + expf(-g))) * u;
}

__global__ void k_sigmoid_mul_flat(const float* x, const float* __restrict__ gate, float* out, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    out[i] = x[i] * (1.0f / (1.0f + expf(-gate[i])));
}

__global__ void k_add_inplace(float* dst, const float* __restrict__ src, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n)
        dst[i] += src[i];
}

__global__ void k_sigmoid_mul_strided(const float* x, const float* __restrict__ gate, float* out, int64_t n_total,
                                      int64_t row_size, int64_t gate_stride) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_total)
        return;
    const int64_t row = i / row_size;
    const int64_t col = i - row * row_size;
    out[i] = x[i] * (1.0f / (1.0f + expf(-gate[row * gate_stride + col])));
}

void launch_swiglu(const float* gate, const float* up, float* out, int64_t n_rows, int64_t row_size,
                   int64_t gate_stride, int64_t up_stride, cudaStream_t stream) {
    if (n_rows <= 0)
        return;
    if (row_size <= 0)
        fatal("swiglu: invalid row_size {}", row_size);
    const int64_t n_total = n_rows * row_size;
    const int64_t blocks = (n_total + kActBlockSize - 1) / kActBlockSize;
    k_swiglu<<<unsigned(blocks), kActBlockSize, 0, stream>>>(gate, up, out, n_total, row_size, gate_stride, up_stride);
    gpu::check_last_error("swiglu");
}

} // namespace

void swiglu(const float* gate, const float* up, float* out, int64_t n_rows, int64_t row_size, cudaStream_t stream) {
    launch_swiglu(gate, up, out, n_rows, row_size, row_size, row_size, stream);
}

void swiglu(const float* gate_up, float* out, int64_t n_rows, int64_t row_size, cudaStream_t stream) {
    if (n_rows <= 0)
        return;
    launch_swiglu(gate_up, gate_up + row_size, out, n_rows, row_size, 2 * row_size, 2 * row_size, stream);
}

void sigmoid_mul(const float* x, const float* gate, float* out, int64_t n, cudaStream_t stream) {
    if (n <= 0)
        return;
    const int64_t blocks = (n + kActBlockSize - 1) / kActBlockSize;
    k_sigmoid_mul_flat<<<unsigned(blocks), kActBlockSize, 0, stream>>>(x, gate, out, n);
    gpu::check_last_error("sigmoid_mul");
}

void sigmoid_mul(const float* x, const float* gate, float* out, int64_t n_rows, int64_t row_size, int64_t gate_stride,
                 cudaStream_t stream) {
    if (n_rows <= 0)
        return;
    if (row_size <= 0)
        fatal("sigmoid_mul: invalid row_size {}", row_size);
    if (gate_stride == 0 || gate_stride == row_size) {
        sigmoid_mul(x, gate, out, n_rows * row_size, stream);
        return;
    }
    if (gate_stride < row_size)
        fatal("sigmoid_mul: gate_stride {} < row_size {}", gate_stride, row_size);
    const int64_t n_total = n_rows * row_size;
    const int64_t blocks = (n_total + kActBlockSize - 1) / kActBlockSize;
    k_sigmoid_mul_strided<<<unsigned(blocks), kActBlockSize, 0, stream>>>(x, gate, out, n_total, row_size, gate_stride);
    gpu::check_last_error("sigmoid_mul");
}

void add_inplace(float* dst, const float* src, int64_t n, cudaStream_t stream) {
    if (n <= 0)
        return;
    const int64_t blocks = (n + kActBlockSize - 1) / kActBlockSize;
    k_add_inplace<<<unsigned(blocks), kActBlockSize, 0, stream>>>(dst, src, n);
    gpu::check_last_error("add_inplace");
}

} // namespace am::kernels
