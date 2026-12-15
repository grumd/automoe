#pragma once

// Gated Delta Net (GDN) linear-attention kernels:
// - gdn_gates: beta = sigmoid(beta_in), g = softplus(alpha_in + ssm_dt) * ssm_a
// - gdn_conv_silu: causal depthwise 1D conv + SiLU with per-slot fp32 conv history (normal or verify)
// - gdn_recurrent: recurrent gated delta rule for decode, short batches, and non-mutating verify
// - gdn_prefill_recurrent: the same recurrence for prefill, one block per (key head, 16-column block), state in
//   registers, tokens staged ahead; any token count, any sequence count, optional state snapshot at any position
// - gdn_commit_verify: device-indexed commit of verify scratch entries into committed slots

#include "kernels/kernels.h"

#include <cstddef>
#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

// Computes beta = sigmoid(beta_in) and g = softplus(alpha_in + ssm_dt) * ssm_a.
// - beta_in, alpha_in: [n_tokens, ba_stride] (ba_stride == 0 means contiguous n_v_heads).
//   For merged [beta | alpha] output of ssm_beta_alpha, pass beta_in = ba, alpha_in = ba + n_v_heads,
//   ba_stride = 2 * n_v_heads.
// - ssm_dt, ssm_a: [n_v_heads] (ssm_a is negative, i.e. -exp(A_log) as stored in GGUF).
// - beta_out, g_out: contiguous [n_tokens, n_v_heads].
void gdn_gates(const float* beta_in, const float* alpha_in, int64_t ba_stride, const float* ssm_dt, const float* ssm_a,
               float* beta_out, float* g_out, int64_t n_tokens, int64_t n_v_heads, cudaStream_t stream);

// Causal depthwise 1D conv (width d_conv >= 2, fast path d_conv == 4) + SiLU.
// - qkv_in: [n_seqs * n_seq_tokens, qkv_in_stride] where the first conv_dim floats are [Q | K | V]
//   (qkv_in_stride == 0 means contiguous conv_dim; e.g. conv_dim + value_dim directly from attn_qkv_gate).
// - weight: [conv_dim, d_conv] (row c holds d_conv weights, oldest to newest).
// - conv_state: indexed by slot_ids[seq] with stride conv_state_slot_stride floats.
//   Within each slot, history is time-major [d_conv - 1, conv_dim] (j = 0 oldest, j = d_conv - 2 newest).
// - slot_ids: [n_seqs] device int32 slot indices (non-negative).
// - qkv_out: contiguous [n_seqs * n_seq_tokens, conv_dim].
// - Normal mode (stash_conv_out == nullptr): updates conv_state[slot_ids[seq]] in place.
// - Verify mode (stash_conv_out != nullptr): leaves conv_state untouched and writes the post-step
//   (d_conv - 1) history after each token w in [0, n_seq_tokens) into
//   stash_conv_out + (seq * stash_max_width + w) * stash_entry_stride.
// - Optional snapshot (prefix cache): when snapshot_pos is in (0, n_seq_tokens], writes the (d_conv - 1) history
//   at snapshot_pos tokens into each seq's chunk (the inputs before it, older ones from the slot's history before the
//   chunk) into snapshot_out + seq * snapshot_slot_stride. Pass snapshot_pos = -1 when unused.
void gdn_conv_silu(const float* qkv_in, int64_t qkv_in_stride, const float* weight, float* conv_state,
                   int64_t conv_state_slot_stride, const int32_t* slot_ids, float* qkv_out, float* stash_conv_out,
                   int64_t stash_entry_stride, int64_t stash_max_width, int64_t snapshot_pos, float* snapshot_out,
                   int64_t snapshot_slot_stride, int64_t n_seqs, int64_t n_seq_tokens, int64_t conv_dim, int64_t d_conv,
                   cudaStream_t stream);

// Recurrent gated delta rule for n_seqs sequences x n_seq_tokens tokens.
// - q, k: [n_seqs, n_seq_tokens, n_k_heads, head_dim] with token stride q_tok_stride / k_tok_stride
//   (0 means contiguous n_k_heads * head_dim). Tiled head order: k_head = v_head % n_k_heads.
// - v: [n_seqs, n_seq_tokens, n_v_heads, head_dim] with token stride v_tok_stride
//   (0 means contiguous n_v_heads * head_dim; e.g. conv_dim when reading directly from qkv_out).
// - g, beta: contiguous [n_seqs, n_seq_tokens, n_v_heads].
// - state: indexed by slot_ids[seq] with stride state_slot_stride floats.
//   Within each slot: [n_v_heads, head_dim, head_dim] (row-major [h, v_col, k_row], K varies fastest).
// - out: contiguous [n_seqs, n_seq_tokens, n_v_heads, head_dim].
// - Normal mode (stash_state_out == nullptr): updates state[slot_ids[seq]] in place.
// - Verify mode (stash_state_out != nullptr): leaves state untouched and writes the state after each
//   token w in [0, n_seq_tokens) into stash_state_out + (seq * stash_max_width + w) * stash_entry_stride.
void gdn_recurrent(const float* q, int64_t q_tok_stride, const float* k, int64_t k_tok_stride, const float* v,
                   int64_t v_tok_stride, const float* g, const float* beta, float* state, int64_t state_slot_stride,
                   const int32_t* slot_ids, float* out, float* stash_state_out, int64_t stash_entry_stride,
                   int64_t stash_max_width, int64_t n_seqs, int64_t n_seq_tokens, int64_t n_v_heads, int64_t n_k_heads,
                   int64_t head_dim, cudaStream_t stream);

// Workspace bytes for the Ampere+ Chunked WY GDN prefill path (capped so long prefills super-chunk in bounded VRAM).
// Returns 0 when the sequence is too short or the device/head_dim falls back to the workspace-free recurrent kernel.
size_t gdn_prefill_workspace_bytes(int64_t n_seqs, int64_t n_seq_tokens, int64_t n_v_heads, int64_t head_dim);

// Prefill gated delta rule for n_seqs equal-length sequences of any n_seq_tokens >= 1.
// Uses Ampere+ F16 tensor-core Chunked WY (C=64) when `ws` is supplied and `n_seq_tokens >= 64` on head_dim 64/128;
// otherwise runs the workspace-free token-serial register-state kernel (bit-identical to gdn_recurrent).
// Same tensor layouts and tiled head order as gdn_recurrent; needs n_v_heads == 2 * n_k_heads, head_dim a multiple
// of 16, and q/k/v 16-byte aligned with token strides a multiple of 4.
// - Updates state[slot_ids[seq]] in place after all n_seq_tokens tokens.
// - Optional snapshot: when snapshot_pos is in (0, n_seq_tokens] and snapshot_state_out != nullptr, writes the state
//   after token (snapshot_pos - 1) for each seq into snapshot_state_out + seq * snapshot_slot_stride, at any position.
//   Pass snapshot_pos = -1 when unused.
void gdn_prefill_recurrent(const float* q, int64_t q_tok_stride, const float* k, int64_t k_tok_stride, const float* v,
                           int64_t v_tok_stride, const float* g, const float* beta, float* state,
                           int64_t state_slot_stride, const int32_t* slot_ids, float* out, int64_t snapshot_pos,
                           float* snapshot_state_out, int64_t snapshot_slot_stride, int64_t n_seqs,
                           int64_t n_seq_tokens, int64_t n_v_heads, int64_t n_k_heads, int64_t head_dim,
                           cudaStream_t stream, Workspace ws = {});

// Logs once per process, from the first kernels::init() call: the GDN prefill kernel's occupancy and block shape,
// queried on that call's device.
Status gdn_init();

// Copies stashed verify entries into committed slots on device (CUDA-graph capturable for any L in [0, max_accepted]).
// For each seq in [0, n_seqs): if L = n_accepted_dev[seq] is in [1, max_accepted], copies n_elems floats from
// scratch_base + (seq * scratch_max_width + (L - 1)) * scratch_entry_stride to
// dst_base + slot_ids_dev[seq] * dst_slot_stride. No-op when L <= 0 or L > max_accepted.
void gdn_commit_verify(const float* scratch_base, int64_t scratch_entry_stride, int64_t scratch_max_width,
                       float* dst_base, int64_t dst_slot_stride, const int32_t* slot_ids_dev,
                       const int32_t* n_accepted_dev, int64_t n_seqs, int64_t max_accepted, int64_t n_elems,
                       cudaStream_t stream);

} // namespace am::kernels
