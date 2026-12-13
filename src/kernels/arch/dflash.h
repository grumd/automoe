#pragma once

// DFlash2 draft kernels: target-tap mean, the dynamic grouped conv, ring attention, the selector top-k and the
// selector score. The math is copied from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit
// c59af87cb91392d754ec61674829e3cd2644682c, files src/models/dflash.cpp (build_layers, build_dflash2_conv) and
// src/models/dflash2.cpp (build_dflash2_selector); MIT license, Copyright (c) 2023-2026 the ggml authors.
//
// The draft runs one noise block per sequence: the anchor plus block_size - 1 MASK rows, at absolute positions
// n_committed .. n_committed + tokens_per_seq - 1. Block rows are laid out sequence-major,
// t = seq * tokens_per_seq + i, the layout of llama.cpp's [.., tokens_per_block, n_blocks] reshapes.
//
// Ring KV: each draft layer keeps the injected prefix in F16 rows indexed by absolute position,
// slot = pos % ring_tokens, one ring per sequence. F16 is llama.cpp's cache type, and flash attention casts the
// block's F32 K/V to it, so the block and the ring meet in the same precision. Attention reads only positions
// [valid_from, n_committed) and those inside the sliding window, so a cold prefix (a prefix-cache hit) never reads
// an unwritten slot.

#include "kernels/kernels.h"

#include <cstddef>
#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

// Top-k over the draft vocabulary. The models use 16 (dflash.selector_top_k); the kernel supports up to 32.
inline constexpr int kDflashSelectorTopK = 16;
inline constexpr int kDflashMaxTopK = 32;

// ---------------------------------------------------------------------------------------------------------------------
// tap mean

// out[r, i] = (1 / n_streams) * sum_{s=0}^{n_streams-1} x[n_tokens - n_keep + r, s, i], summed in ascending stream
// order like llama.cpp's hc_stream_mean. x is the target residual [n_tokens, n_streams, n_embd] (the GGUF
// [n_embd, hc, T] layout); only the retained tail n_keep rows are written, because the draft ring keeps the last
// window. Requires n_keep <= n_tokens. out_stride is the float stride between written rows: n_embd for a contiguous
// [n_keep, n_embd] result, or larger to interleave the taps of one token (the target taps use n_layers * n_embd). A
// non-positive stride means n_embd.
void dflash_tap_mean(const float* x, float* out, int64_t n_tokens, int64_t n_keep, int64_t n_streams, int64_t n_embd,
                     cudaStream_t stream, int64_t out_stride = -1);

// ---------------------------------------------------------------------------------------------------------------------
// dynamic grouped conv

// One side of the DFlash2 dynamic conv (llama.cpp build_dflash2_conv). For token t of block b = t / tokens_per_block
// at block position i = t % tokens_per_block:
//
//   out[t, c] = sum_{tap < min(kernel, tokens_per_block)} (
//                   coeffs[t, c / group + groups * tap + groups * kernel * side]
//                 + base[c + n_embd * tap + n_embd * kernel * side]) * hidden[b * tokens_per_block + i - tap, c]
//
// with groups = n_embd / group: channels are grouped in contiguous runs of `group`, and the `group` channels of a
// run share the projection coefficient. A tap at or past the block start reads zero (block-local, never the
// previous block). The 512-wide conv_proj output holds side 0 in its first groups*kernel columns and side 1 in the
// last; both sides use the projection of the same normed input.
// - hidden: [n_tokens, n_embd] fp32, n_tokens = tokens_per_block * n_blocks (sequence-major).
// - coeffs: [n_tokens, 2 * kernel * groups] fp32, the conv_proj matmul output.
// - base: [n_embd, kernel, 2] fp32.
// - out: [n_tokens, n_embd] fp32, must not alias hidden (a tap reads a neighbouring row).
void dflash_conv(const float* hidden, const float* coeffs, const float* base, float* out, int64_t n_tokens,
                 int64_t tokens_per_block, int64_t n_embd, int64_t kernel, int64_t group, int side,
                 cudaStream_t stream);

// ---------------------------------------------------------------------------------------------------------------------
// attention

// Workspace bytes for dflash_attn: the per-head normed and rotated Q and block K (fp32), laid out
// [n_tokens, n_head * head_dim] then [n_tokens, n_kv_heads * head_dim]. The attention reads them from there, so they
// stay readable after the call (the parity dumps).
size_t dflash_attn_workspace_bytes(int64_t n_tokens, int64_t n_head, int64_t n_kv_heads, int64_t head_dim);

// Causal GQA over the ring plus the current block, with the draft's Q/K transforms (llama.cpp build_layers):
// 1. Q' = RoPE(RMSNorm(Q, q_norm, eps)) per head, K' likewise with k_norm (NEOX pairs over the whole head_dim,
//    which is ggml's MROPE with sections {head_dim/2, 0, 0, 0} and equal temporal positions). The KQ dot and the
//    PV sum round Q/K/V to F16, as llama.cpp's flash attention does for a F16 cache (its block F32 K/V are cast).
//    The softmax and the accumulators stay fp32.
// 2. A query at absolute position p attends ring positions
//      max(valid_from[seq], p - window + 1) <= pos < min(n_committed[seq], p + 1)
//    and block positions q of the same sequence with p - window < positions[q] <= p.
// 3. out = softmax(Q' K'^T * scale) V, computed flash-style in one pass per query head: no [T, T] or
//    [T, window] score matrix is materialised, and the online softmax runs in fp32.
//
// Layouts:
// - q [n_tokens, n_head * head_dim], k, v [n_tokens, n_kv_heads * head_dim], out [n_tokens, n_head * head_dim],
//   all fp32 and contiguous; block rows are sequence-major (n_tokens % tokens_per_seq == 0).
// - q_norm, k_norm: [head_dim] fp32 gamma.
// - ring_k, ring_v: [n_seqs, ring_tokens, n_kv_heads * head_dim] F16, slot = pos % ring_tokens;
//   ring_seq_stride is the element stride between sequence rings (>= ring_tokens * n_kv_heads * head_dim).
// - positions: [n_tokens] int32 absolute positions. valid_from, n_committed: [n_seqs] int32 device arrays.
// - Q head h reads KV head h / (n_head / n_kv_heads) (ggml's contiguous GQA broadcast); head_dim is a multiple of
//   32 and at most 256. scale <= 0 uses 1 / sqrt(head_dim). Requires ring_tokens >= window.
// - The ring is read only; dflash_ring_write appends new rows.
void dflash_attn(const float* q, const float* k, const float* v, const float* q_norm, const float* k_norm,
                 const uint16_t* ring_k, const uint16_t* ring_v, int64_t ring_seq_stride, const int32_t* positions,
                 const int32_t* valid_from, const int32_t* n_committed, float* out, int64_t n_tokens,
                 int64_t tokens_per_seq, int64_t ring_tokens, int64_t n_head, int64_t n_kv_heads, int64_t head_dim,
                 int64_t window, float eps, float rope_base, float scale, Workspace ws, cudaStream_t stream);

// Appends rows to the ring: for token t, ring[seq_ids[t], positions[t] % ring_tokens, :] = f16(k[t, :]) and the
// same for v. k, v are [n_tokens, width] fp32 (width = n_kv_heads * head_dim); seq_ids is [n_tokens] (nullptr
// means sequence 0). The cast rounds to nearest even, like ggml's fp32 -> fp16 cast.
void dflash_ring_write(const float* k, const float* v, uint16_t* ring_k, uint16_t* ring_v, int64_t ring_seq_stride,
                       const int32_t* positions, const int32_t* seq_ids, int64_t n_tokens, int64_t width,
                       int64_t ring_tokens, cudaStream_t stream);

// ---------------------------------------------------------------------------------------------------------------------
// selector

// Top-k over logits [n_rows, n_vocab], 1 <= k <= kDflashMaxTopK, ties to the lower token id:
// - ids [n_rows, k] are sorted ascending by token id (the fixture's canonical candidate order);
// - values [n_rows, k] hold the transformed logit at each id: logit_scale (> 0, 1.0 keeps it) then the final
//   softcap softcap * tanh(v / softcap) when softcap > 0 (as llama.cpp's build_logits). Both transforms are
//   monotone, so they do not change which ids are selected. The selector walk computes q from these fp32 values.
// - When n_vocab < k, the valid slots come first sorted by id and the rest are id -1, value -inf.
void dflash_top_k(const float* logits, int32_t* ids, float* values, int64_t n_rows, int64_t n_vocab, int k,
                  float logit_scale, float logit_softcap, cudaStream_t stream);

// Workspace bytes for dflash_selector_score: the gathered predecessor and successor rows, fp32.
size_t dflash_selector_workspace_bytes(int64_t n_positions, int64_t n_pred, int64_t n_succ, int64_t rank);

// The DFlash2 selector score of every block position (llama.cpp build_dflash2_selector, score_run):
//   score[q, p, s] = successor[succ_ids[q, s]] . (gate[q, :] * predecessor[pred_ids[q, p], :]) + unary[q, s]
// followed by the optional post-correction softcap softcap * tanh(score / softcap) when softcap > 0.
// - predecessor and successor are the [rank, n_vocab] weight tables (same type: Q8_0, Q4_K or Q6_K), whose rows
//   are rank values with row_bytes between rows; they are gathered to fp32 with get_rows and dotted in fp32.
// - pred_ids [n_positions, n_pred], succ_ids [n_positions, n_succ] int32 token ids. At the first block position
//   the predecessor is the anchor token, so its n_pred rows repeat the anchor id (the walk starts at pred = 0).
// - gate [n_positions, rank] fp32 (selector_hidden applied to the block hidden), unary [n_positions, n_succ] fp32
//   (the dflash_top_k values).
// - score [n_positions, n_pred, n_succ] fp32 contiguous.
void dflash_selector_score(QuantType type, const void* predecessor, uint64_t pred_row_bytes, const void* successor,
                           uint64_t succ_row_bytes, const int32_t* pred_ids, const int32_t* succ_ids,
                           int64_t n_positions, int64_t n_pred, int64_t n_succ, int64_t rank, const float* gate,
                           const float* unary, float* score, Workspace ws, cudaStream_t stream,
                           float softcap = 0.0f);

} // namespace am::kernels