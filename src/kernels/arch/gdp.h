#pragma once

// Gated DeltaProduct (GDP) linear-attention kernels (Mistral 5 / NemoChonk):
// - gdp_gates: per-token log decay g = -exp(A_log) * softplus(decay + dt_bias) (optional lower-bound clamp) and
//   beta = sigmoid(beta_logit).
// - gdp_conv_silu: causal depthwise conv (width 4) + SiLU over packed [Q | K(hh) | V(hh)] channels. Shares the
//   GDN conv kernel's history, stash (verify) and snapshot semantics.
// - gdp_recurrent / gdp_prefill_recurrent: one token applies its decay, then num_householder gated delta-rule
//   updates (q/k L2-normalized inside the kernel, eps 1e-6, scale 1/sqrt(key_dim)), then reads the state with q.
//   Each update j is k_hh = k[t, k_head, j, :], v_hh = v[t, v_head, j, :], beta = beta[t, v_head, j] and
//   g applies only to update 0 (later steps have log decay 0, matching Mistral's expansion).
//
// Layouts:
// - q [tokens, n_k_heads, key_dim], k [tokens, n_k_heads, hh, key_dim], v [tokens, n_v_heads, hh, value_dim],
//   g [tokens, n_v_heads], beta [tokens, n_v_heads, hh], out [tokens, n_v_heads, value_dim].
// - state is fp32 [slot, n_v_heads, value_dim, key_dim] (row = value column, key varies fastest), matching GDN.
// - token strides are in floats; 0 means the contiguous width for that tensor (e.g. pass conv_dim to read q/k/v
//   slices of the packed [Q | K | V] conv output).

#include "kernels/kernels.h"

#include <cstddef>
#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

// Logs once per process the GDP kernel's launch shape / occupancy on the current device.
Status gdp_init();

// decay_logit, a_log, dt_bias: [n_tokens, n_v_heads] / [n_v_heads] / [n_v_heads]; beta_logit: [n_tokens, n_v_heads,
// num_householder]. g_out: [n_tokens, n_v_heads]; beta_out: [n_tokens, n_v_heads, num_householder].
// g = -exp(a_log) * softplus(decay_logit + dt_bias), clamped from below to `decay_lower_bound` when
// clamp_decay is true. softplus uses the same (x > 20 ? x : log1p(exp(x))) form as GGML/FLA.
void gdp_gates(const float* decay_logit, const float* beta_logit, const float* a_log, const float* dt_bias,
               float* g_out, float* beta_out, int64_t n_tokens, int64_t n_v_heads, int64_t num_householder,
               bool clamp_decay, float decay_lower_bound, cudaStream_t stream);

// Causal depthwise 1D conv, width 4, + SiLU over `conv_dim` channels with per-slot fp32 history. `weight` is
// [conv_dim, 4] (oldest to newest); normal/verify/snapshot semantics match gdn_conv_silu with d_conv == 4.
// For GDP conv_dim = q_dim + num_householder * (k_dim + v_dim).
void gdp_conv_silu(const float* qkv_in, int64_t qkv_in_stride, const float* weight, float* conv_state,
                   int64_t conv_state_slot_stride, const int32_t* slot_ids, float* qkv_out, float* stash_conv_out,
                   int64_t stash_entry_stride, int64_t stash_max_width, int64_t snapshot_pos, float* snapshot_out,
                   int64_t snapshot_slot_stride, int64_t n_seqs, int64_t n_seq_tokens, int64_t conv_dim,
                   cudaStream_t stream);

// Decode / short step: n_seqs sequences x n_seq_tokens tokens. Normal mode (stash_state_out == nullptr) updates
// state[slot_ids[seq]] in place; verify mode (stash_state_out != nullptr) leaves it untouched and writes the state
// after each token w in [0, n_seq_tokens) to stash_state_out + (seq * stash_max_width + w) * stash_entry_stride.
// Requires n_v_heads % n_k_heads == 0 (h_k = h_v % n_k_heads), key_dim in {16, 32, 64, 128}, num_householder >= 1.
void gdp_recurrent(const float* q, int64_t q_tok_stride, const float* k, int64_t k_tok_stride, const float* v,
                   int64_t v_tok_stride, const float* g, const float* beta, float* state, int64_t state_slot_stride,
                   const int32_t* slot_ids, float* out, float* stash_state_out, int64_t stash_entry_stride,
                   int64_t stash_max_width, int64_t n_seqs, int64_t n_seq_tokens, int64_t n_v_heads,
                   int64_t n_k_heads, int64_t key_dim, int64_t value_dim, int64_t num_householder,
                   cudaStream_t stream);

// Prefill for n_seqs equal-length sequences of any n_seq_tokens >= 1; bit-compatible with gdp_recurrent.
// Optional snapshot: when snapshot_pos is in (0, n_seq_tokens] and snapshot_state_out != nullptr, writes the state
// after token (snapshot_pos - 1) for each sequence to snapshot_state_out + seq * snapshot_slot_stride.
void gdp_prefill_recurrent(const float* q, int64_t q_tok_stride, const float* k, int64_t k_tok_stride,
                           const float* v, int64_t v_tok_stride, const float* g, const float* beta, float* state,
                           int64_t state_slot_stride, const int32_t* slot_ids, float* out, int64_t snapshot_pos,
                           float* snapshot_state_out, int64_t snapshot_slot_stride, int64_t n_seqs,
                           int64_t n_seq_tokens, int64_t n_v_heads, int64_t n_k_heads, int64_t key_dim,
                           int64_t value_dim, int64_t num_householder, cudaStream_t stream);

} // namespace am::kernels
