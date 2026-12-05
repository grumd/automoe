#pragma once

// Partial NEOX RoPE for text positions (QSA Q/K and indexer Q / pooled K).

#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

// Partial NEOX RoPE over x[n_tokens, n_heads, head_dim]:
// - Rotates dimensions [0, rope_dims) by pairing j with j + rope_dims / 2.
// - Dimensions [rope_dims, head_dim) are copied unchanged (untouched when out == x).
// - positions[t] is the int32 position for token t (shared across all n_heads of token t).
// - head_dim and rope_dims must be even, with 0 < rope_dims <= head_dim.
void rope_neox(const float* x, const int32_t* positions, float* out, int64_t n_tokens, int64_t n_heads,
               int64_t head_dim, int64_t rope_dims, float freq_base, cudaStream_t stream);

} // namespace am::kernels
