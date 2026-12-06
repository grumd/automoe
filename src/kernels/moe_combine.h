#pragma once

// MoE combine: fp32 weighted sum of routed expert outputs plus the gated shared expert.

#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

// out[t, c] = sum_{j < top_k, ids[t, j] >= 0} weights[t, j] * routed[t, j, c]
//           + sigmoid(gate_logits[t * gate_stride]) * shared[t, c]
// - routed: [n_tokens, top_k, n_embd] contiguous, as matmul_ids writes it.
// - weights: [n_tokens, top_k] contiguous.
// - ids: [n_tokens, top_k] int32 contiguous; routes with id < 0 contribute nothing. May be nullptr (all active).
// - shared: optional [n_tokens, n_embd] shared expert output; pass nullptr if none.
// - gate_logits: optional per-token shared-gate logits spaced by gate_stride floats (0 or 1 means contiguous [T];
//   257 reads the last column of a merged [T, 257] router+shared-gate output). Ignored when shared == nullptr;
//   if shared != nullptr and gate_logits == nullptr, shared is added unscaled.
// - cpu_out: optional [n_tokens, n_embd] fp32 partial sum computed on the CPU; added in fp32 when cpu_out != nullptr
//   and (cpu_count == nullptr || *cpu_count > 0), keeping a single rounding to `out`.
// - out: [n_tokens, n_embd] contiguous.
void moe_combine(const float* routed, const float* weights, const int32_t* ids, const float* shared,
                 const float* gate_logits, int64_t gate_stride, float* out, int64_t n_tokens, int top_k, int64_t n_embd,
                 cudaStream_t stream, const float* cpu_out = nullptr, const int32_t* cpu_count = nullptr);

} // namespace am::kernels
