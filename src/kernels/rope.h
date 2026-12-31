#pragma once

// Partial NEOX RoPE for text positions, and IMROPE for staged 4-tuples (QSA Q/K and indexer Q / pooled K).

#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

// Linear / YaRN RoPE scaling parameters (matching ggml_rope_ext / llama.cpp).
// Default-initialized values mean no scaling (bit-identical to unscaled RoPE).
struct RopeYarn {
    float freq_scale = 1.0f;  // 1 / rope.scaling.factor (1.0 = unscaled)
    float ext_factor = 0.0f;  // 0.0 = none/linear, >0 = YaRN (default 1.0 for YaRN)
    float attn_factor = 1.0f; // matches ggml's attn_factor parameter (pre-mscale when ext_factor != 0)
    float beta_fast = 32.0f;
    float beta_slow = 1.0f;
    int32_t n_ctx_orig = 0; // required > 0 when ext_factor != 0

    bool is_scaled() const { return freq_scale != 1.0f || ext_factor != 0.0f || attn_factor != 1.0f; }
};

// Partial NEOX RoPE over x[n_tokens, n_heads, head_dim]:
// - Rotates dimensions [0, rope_dims) by pairing j with j + rope_dims / 2.
// - Dimensions [rope_dims, head_dim) are copied unchanged (untouched when out == x).
// - positions[t] is the int32 position for token t (shared across all n_heads of token t).
// - head_dim and rope_dims must be even, with 0 < rope_dims <= head_dim.
// - freq_factors, when non-null, is [rope_dims / 2] fp32 on the device: pair p's angle is divided by
//   freq_factors[p] (ggml_rope_ext's freq factors; a huge factor leaves that pair unrotated). nullptr divides by
//   nothing.
void rope_neox(const float* x, const int32_t* positions, float* out, int64_t n_tokens, int64_t n_heads,
               int64_t head_dim, int64_t rope_dims, float freq_base, cudaStream_t stream,
               const float* freq_factors = nullptr, RopeYarn yarn = {});

// IMROPE (ggml GGML_ROPE_TYPE_IMROPE) over x[n_tokens, n_heads, head_dim]:
// - positions is section-major [4][n_tokens]: section s of token t is positions[s * n_tokens + t]. Sections are
//   (t, y, x, z).
// - sections is {11, 11, 10, 0} and must be non-negative with sum == rope_dims / 2. Rotated pair p takes y when
//   p % 3 == 1, x when p % 3 == 2 and t when p % 3 == 0 (ggml's rule; z is unused while it is zero).
// - Everything else matches rope_neox, and four equal values for a token make the result bit-identical to
//   rope_neox on that token.
void rope_mrope(const float* x, const int32_t* positions, float* out, int64_t n_tokens, int64_t n_heads,
                int64_t head_dim, int64_t rope_dims, const int32_t* sections, float freq_base, cudaStream_t stream,
                RopeYarn yarn = {});

} // namespace am::kernels
