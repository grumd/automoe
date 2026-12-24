#pragma once

// Small elementwise activations and gates: gated linear units (SwiGLU, GeGLU), sigmoid output gate, scale and
// softcap.

#include "kernels/q8_1_out.h"

#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

// The activation applied to the gate half of a gated linear unit:
// - Silu: silu(g) = g / (1 + exp(-g)) (SwiGLU).
// - GeluTanh: gelu(g) = 0.5 g (1 + tanh(sqrt(2 / pi) g (1 + 0.044715 g^2))) (GeGLU with the tanh GELU, ggml_geglu).
enum class GluAct : uint8_t { Silu, GeluTanh };

// Unary activations for ungated FFNs (no gate half to multiply).
// - ClampedSqrRelu: relu(16 * tanh(x / 16))^2.
enum class UnaryAct : uint8_t { ClampedSqrRelu };

// out[r, c] = act(gate[r, c]) * up[r, c].
// A positive `clamp` (SwiGLU only) applies upstream ggml_swiglu_clamp: gate = min(gate, clamp),
// up = clamp(up, -clamp, clamp), then act(gate) * up. 0 disables it; negative/non-finite limits and a positive
// clamp with GeluTanh are fatal.
// Separate contiguous [n_rows, row_size] inputs (out may alias up: each element is read before it is written):
void glu(GluAct act, const float* gate, const float* up, float* out, int64_t n_rows, int64_t row_size,
         cudaStream_t stream, float clamp = 0.0f, const Q8_1Out& q8_1 = {});
// Merged [n_rows, 2 * row_size] input laid out as [gate | up] per row:
void glu(GluAct act, const float* gate_up, float* out, int64_t n_rows, int64_t row_size, cudaStream_t stream,
         float clamp = 0.0f, const Q8_1Out& q8_1 = {});

// out[i] = act(x[i]) over n contiguous elements (out may alias x).
void unary_act(UnaryAct act, const float* x, float* out, int64_t n, cudaStream_t stream, const Q8_1Out& q8_1 = {});

// out[i] = x[i] * sigmoid(gate[i]), where sigmoid(g) = 1 / (1 + exp(-g)).
// Flat contiguous form over n elements (out may alias x):
void sigmoid_mul(const float* x, const float* gate, float* out, int64_t n, cudaStream_t stream,
                 const Q8_1Out& q8_1 = {});
// Row-strided gate form (e.g. interleaved [q | gate] per head from attn_q):
// x and out are contiguous [n_rows, row_size]; gate rows are gate_stride floats apart (out may alias x).
void sigmoid_mul(const float* x, const float* gate, float* out, int64_t n_rows, int64_t row_size, int64_t gate_stride,
                 cudaStream_t stream, const Q8_1Out& q8_1 = {});

// out[i] = s * x[i] over n contiguous elements (out may alias x), as ggml_scale.
void scale(const float* x, float* out, int64_t n, float s, cudaStream_t stream);

// out[i] = tanh(x[i] * (1 / cap)) * cap over n contiguous elements (out may alias x): ggml's scale(1 / cap), tanh,
// scale(cap), which its CUDA backend fuses into this one expression. Requires cap > 0.
void softcap(const float* x, float* out, int64_t n, float cap, cudaStream_t stream);

// dst[i] += src[i] over n contiguous elements. Materialises an all-reduce peer partial before a debug dump.
void add_inplace(float* dst, const float* src, int64_t n, cudaStream_t stream);

} // namespace am::kernels
