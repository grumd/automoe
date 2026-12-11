#pragma once

// Small elementwise activations and gates: SwiGLU and sigmoid output gate.

#include "kernels/q8_1_out.h"

#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

// out[r, c] = silu(gate[r, c]) * up[r, c], where silu(x) = x / (1 + exp(-x)).
// Separate contiguous [n_rows, row_size] inputs:
void swiglu(const float* gate, const float* up, float* out, int64_t n_rows, int64_t row_size, cudaStream_t stream,
            const Q8_1Out& q8_1 = {});
// Merged [n_rows, 2 * row_size] input laid out as [gate | up] per row:
void swiglu(const float* gate_up, float* out, int64_t n_rows, int64_t row_size, cudaStream_t stream,
            const Q8_1Out& q8_1 = {});

// out[i] = x[i] * sigmoid(gate[i]), where sigmoid(g) = 1 / (1 + exp(-g)).
// Flat contiguous form over n elements (out may alias x):
void sigmoid_mul(const float* x, const float* gate, float* out, int64_t n, cudaStream_t stream,
                 const Q8_1Out& q8_1 = {});
// Row-strided gate form (e.g. interleaved [q | gate] per head from attn_q):
// x and out are contiguous [n_rows, row_size]; gate rows are gate_stride floats apart (out may alias x).
void sigmoid_mul(const float* x, const float* gate, float* out, int64_t n_rows, int64_t row_size, int64_t gate_stride,
                 cudaStream_t stream, const Q8_1Out& q8_1 = {});

// dst[i] += src[i] over n contiguous elements. Materialises an all-reduce peer partial before a debug dump.
void add_inplace(float* dst, const float* src, int64_t n, cudaStream_t stream);

} // namespace am::kernels
