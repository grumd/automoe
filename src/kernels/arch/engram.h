#pragma once

// Engram kernels for hy_v4_flash:
// - engram_norm_mask: per-head RMSNorm of looked-up n-gram rows, scaled by the lookup norm and valid mask
// - engram_fuse_apply: gate/value fusion into the hyper-connection residual streams
//
// Layouts follow the token-major fp32 convention: rows are contiguous [n_tokens, n_cols, head_dim], the
// residual and fused key/value activations are contiguous [n_tokens, hc, n_embd] / [n_tokens, hc + 1, n_embd]
// (matching GGUF [head_dim, n_cols, nt] / [n_embd, hc, nt] memory order).
//
// Equations match llama.cpp src/models/hy-v4-flash.cpp (build_engram) at the pinned oracle commit:
//   r[t, c, d] = valid[t, c] * lookup_norm[c, d] * rows[t, c, d] / sqrt(mean_d(rows[t, c, d]^2) + eps)
//   dot[t, s]  = sum_i(rms_norm(x[t, s]) * rms_norm(key[t, s]) * gate[s]) / sqrt(n_embd)
//   gate[t, s] = sigmoid(copysign(sqrt(max(|dot[t, s]|, 1e-6)), dot[t, s]))   (sign(0) = +1)
//   signal[t]  = rms_norm(value[t]) * pre_gamma
//   delta[t, s, i] = signal[t, i] * (gate[t, s] + hc_scale[s, i]) * any_valid[t]

#include "kernels/q8_1_out.h"

#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

// Per-head RMS norm, lookup-norm scale, and valid mask:
// - rows: contiguous [n_tokens, n_cols, head_dim].
// - lookup_norm: contiguous row-major [n_cols, head_dim] (GGUF [head_dim, n_cols] has the same memory order).
// - valid: contiguous [n_tokens, n_cols].
// - out: contiguous [n_tokens, n_cols * head_dim].
// - eps: RMS norm epsilon (the model passes 1.1920929e-7f).
// - q8_1, when set, is the mmvq copy of out: n_in must equal n_cols * head_dim (a multiple of 32).
void engram_norm_mask(const float* rows, const float* lookup_norm, const float* valid, float* out, int64_t n_cols,
                      int64_t head_dim, int64_t n_tokens, float eps, cudaStream_t stream, const Q8_1Out& q8_1 = {});

// Engram gate/value fusion in place:
// - x: contiguous [n_tokens, hc, n_embd] (updated in place).
// - kv: contiguous [n_tokens, hc + 1, n_embd]; the first hc streams are keys, the last stream is the value,
//   before bias.
// - kv_b: contiguous [hc + 1, n_embd] bias added to every key/value stream.
// - gate: contiguous row-major [hc, n_embd] (GGUF [n_embd, hc] has the same memory order).
// - pre_gamma: [n_embd]; hc_scale: contiguous row-major [hc, n_embd] (GGUF [n_embd, hc], same memory order).
// - valid: contiguous [n_tokens, n_cols]; any_valid[t] = sum_c valid[t, c] > 0 ? 1 : 0. When it is zero, the
//   whole per-token delta is zero even with a nonzero kv_b.
// - eps: RMS norm epsilon for x, key, and value (the model passes 1.1920929e-7f).
void engram_fuse_apply(float* x, const float* kv, const float* kv_b, const float* gate, const float* pre_gamma,
                       const float* hc_scale, const float* valid, int64_t hc, int64_t n_embd, int64_t n_cols,
                       int64_t n_tokens, float eps, cudaStream_t stream);

} // namespace am::kernels
