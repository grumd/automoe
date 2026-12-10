#pragma once

// CPU matmul kernels for expert computation (ARCHITECTURE.md sections 3, 5).
// Activations stay in fp32; runtime ISA dispatch selects Scalar, Avx2, or Avx512 once at startup. Quantized types
// dequantize their blocks; BF16 widens the stored values.

#include "base/cpu.h"
#include "gguf/quant.h"

#include <cstdint>

namespace am::kernels {

// Active CPU ISA selected once at startup from detect_cpu().isa, clamped to what this build compiled.
CpuIsa cpu_quant_isa();

// Computes out[k * out_stride + (r - row_begin)] = sum_{i=0..n_in-1} dequant(W[r, i]) * x_ptrs[k][i]
// for k in [0, n_tokens) and r in [row_begin, row_end).
// `x_ptrs` points to `n_tokens` fp32 rows of length `n_in` (may be non-contiguous, e.g. routes gathered to one expert).
// `n_in` must be a multiple of the type's block size; `row_bytes` must be >= quant row bytes for `n_in`.
// `row_begin == row_end` or `n_tokens == 0` is a no-op.
void cpu_quant_gemm(QuantType type, const void* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin,
                    int64_t row_end, const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride);

// Single-token convenience wrapper: out[r - row_begin] = dot(W[r], x).
inline void cpu_quant_gemv(QuantType type, const void* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin,
                           int64_t row_end, const float* x, float* out) {
    cpu_quant_gemm(type, weights, row_bytes, n_in, row_begin, row_end, &x, 1, out, row_end - row_begin);
}

// Explicit ISA dispatch for unit/oracle tests (clamped to the host and build capabilities).
void cpu_quant_gemm_for_isa(CpuIsa isa, QuantType type, const void* weights, uint64_t row_bytes, int64_t n_in,
                            int64_t row_begin, int64_t row_end, const float* const* x_ptrs, int n_tokens, float* out,
                            int64_t out_stride);

} // namespace am::kernels
