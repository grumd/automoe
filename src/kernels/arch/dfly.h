#pragma once

// DFly2.1 speculative-decoding kernels for hy_v4_flash:
// - dfly_norm_concat: per-row RMSNorm of two [n_rows, dim] inputs concatenated into [n_rows, 2 * dim]
// - dfly_fuse012_add: gated projection add into draft block slots 0..2 (fuse012 or slot0 mode)
// - dfly_build_sparse_pos: per-slot causal sparse attention position table reusing target top-k indices
// - dfly_scale_f32: in-place per-slot scalar scaling for logit correction
// - dfly_add_f32: in-place vector addition for logit correction residual
// - dfly_confidence_score: sigmoid(dot([hidden, lc_low], weight) + bias) for draft early stopping

#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

// Per-row RMSNorm of `a` (with `w_a`) and `b` (with `w_b`), concatenated into `out`:
// - a, b: contiguous [n_rows, dim] fp32.
// - w_a, w_b: [dim] fp32 gamma weights (nullable; nullptr uses unit weight).
// - out: contiguous [n_rows, 2 * dim] fp32; row r receives [rms_norm(a[r], w_a, eps), rms_norm(b[r], w_b, eps)].
void dfly_norm_concat(const float* a, const float* w_a, const float* b, const float* w_b, float* out, int64_t n_rows,
                      int64_t dim, float eps, cudaStream_t stream);

// Adds gated `fused` projection into the leading draft block slots in place:
// - blocks: contiguous [width, dim] fp32 (updated in place).
// - fused: [dim] fp32.
// - gate: [dim] fp32; always added to slot 0: blocks[0, d] += gate[d] * fused[d].
// - gate1: optional [dim] fp32; if non-null and width > 1, blocks[1, d] += gate1[d] * fused[d].
// - gate2: optional [dim] fp32; if non-null and width > 2, blocks[2, d] += gate2[d] * fused[d].
// - Slots >= 3 are untouched.
void dfly_fuse012_add(float* blocks, const float* fused, const float* gate, const float* gate1, const float* gate2,
                     int64_t width, int64_t dim, cudaStream_t stream);

// Builds per-slot sparse causal attention position rows [width, out_stride]:
// - For each slot s in [0, width), row s contains:
//   1. History positions:
//      - When captured_topk != nullptr && n_captured > 0: valid entries (p >= 0 && p < n_done) compacted from
//        captured_topk[0..n_captured-1] in order, up to max(0, out_stride - (s + 1)) entries.
//      - Otherwise (full history fallback): 0, 1, ..., min(n_done, max(0, out_stride - (s + 1))) - 1.
//   2. Causal draft-block positions: n_done + 0, n_done + 1, ..., n_done + s (truncated if out_stride < s + 1).
//   3. Padding with -1 up to out_stride.
void dfly_build_sparse_pos(const int32_t* captured_topk, int32_t n_captured, int32_t n_done, int32_t width,
                           int32_t out_stride, int32_t* out_pos, cudaStream_t stream);

// In-place scalar scaling: x[i] *= slot_scale[slot] for i in [0, n).
void dfly_scale_f32(float* x, const float* slot_scale, int32_t slot, int64_t n, cudaStream_t stream);

// In-place vector addition: dst[i] += src[i] for i in [0, n).
void dfly_add_f32(float* dst, const float* src, int64_t n, cudaStream_t stream);

// Confidence head probability:
//   *out_prob = sigmoid(dot([hidden, lc_low], weight) + (bias ? bias[0] : 0))
// - hidden: [hidden_dim] fp32.
// - lc_low: optional [lc_rank] fp32; concatenated after hidden when lc_low != nullptr && lc_rank > 0.
// - weight: [hidden_dim + (lc_low && lc_rank > 0 ? lc_rank : 0)] fp32.
// - bias: optional [1] fp32.
// - out_prob: [1] fp32 output probability.
void dfly_confidence_score(const float* hidden, int64_t hidden_dim, const float* lc_low, int64_t lc_rank,
                           const float* weight, const float* bias, float* out_prob, cudaStream_t stream);

} // namespace am::kernels
