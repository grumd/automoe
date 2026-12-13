#pragma once

// Per-Layer Embedding (PLE) CUDA kernels for qwen4exp:
// - ple_gate: per-stream dot product, signed sqrt + sigmoid gate, and value broadcast
// - ple_conv_silu: dilated depthwise causal 1D conv (F16 or BF16 weights, fp32 history) + SiLU + optional fused
//   residual add

#include "gguf/quant.h"

#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

// Computes per-stream PLE gate and broadcasts value across HC streams:
//   s_dot[t, s] = (1 / sqrt(n_embd)) * sum_{i=0}^{n_embd-1} key[t, s, i] * query[t, s, i]
//   gate[t, s]  = sigmoid(sgn(s_dot) * sqrt(max(|s_dot|, 1e-6)))    (with sgn(0.0) == 0.0)
//   gated[t, s, i] = value[t, i] * gate[t, s]
//
// - key, query: contiguous [n_tokens, hc, n_embd] (grouped-RMS-normed).
// - value: contiguous [n_tokens, n_embd].
// - gated: contiguous [n_tokens, hc, n_embd].
// - gate_out: optional contiguous [n_tokens, hc] (written when non-null).
void ple_gate(const float* key, const float* query, const float* value, float* gated, float* gate_out, int64_t n_tokens,
              int64_t hc, int64_t n_embd, cudaStream_t stream);

// Dilated depthwise causal 1D conv + SiLU with optional fused residual add (residual += gated + conv_out).
// - x: contiguous [n_seqs * n_seq_tokens, channels] (grouped-RMS-normed ple_gated_value).
// - weight: [channels, kernel_size] at weight_type, which must be F16 or BF16 (stored as uint16_t; row c holds
//   kernel_size weights oldest to newest, matching GGUF ne = [kernel_size, channels]).
// - conv_state: indexed by slot_ids[seq] with stride conv_state_slot_stride floats.
//   Within each slot, history is time-major [hist, channels] where hist = (kernel_size - 1) * dilation
//   (j = 0 oldest, j = hist - 1 newest).
// - slot_ids: [n_seqs] device int32 slot indices (non-negative).
// - conv_out: optional contiguous [n_seqs * n_seq_tokens, channels] (may be nullptr when gated + residual are set).
// - gated, residual: optional contiguous [n_seqs * n_seq_tokens, channels] (must both be non-null or both nullptr).
//   When non-null, updates residual[i] += gated[i] + conv_out[i] in place.
// - Normal mode (stash_conv_out == nullptr): updates conv_state[slot_ids[seq]] in place with the last hist inputs.
// - Verify mode (stash_conv_out != nullptr): leaves conv_state untouched and writes the post-step [hist, channels]
//   history after each token w in [0, n_seq_tokens) into
//   stash_conv_out + (seq * stash_max_width + w) * stash_entry_stride.
// - Optional snapshot (prefix cache): when snapshot_pos is in (0, n_seq_tokens], writes the [hist, channels] history
//   at snapshot_pos tokens into each seq's chunk (the inputs before it, older ones from the slot's history before the
//   chunk) into snapshot_out + seq * snapshot_slot_stride. Pass snapshot_pos = -1 when unused.
void ple_conv_silu(const float* x, const uint16_t* weight, QuantType weight_type, float* conv_state,
                   int64_t conv_state_slot_stride, const int32_t* slot_ids, float* conv_out, const float* gated,
                   float* residual, float* stash_conv_out, int64_t stash_entry_stride, int64_t stash_max_width,
                   int64_t snapshot_pos, float* snapshot_out, int64_t snapshot_slot_stride, int64_t n_seqs,
                   int64_t n_seq_tokens, int64_t channels, int64_t kernel_size, int64_t dilation,
                   cudaStream_t stream);

} // namespace am::kernels
