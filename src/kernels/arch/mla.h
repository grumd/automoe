#pragma once

// MLA core kernels for hy_v4_flash:
// - mla_rope_interleaved_mrope: GGUF interleaved-pair M-RoPE written in NeoX-halves order (matching
//   hy_v4_flash_rope_to_neox + ggml_rope_multi(GGML_ROPE_TYPE_IMROPE)).
// - mla_absorb_q / mla_expand_v: per-head absorbed Q/V projections over a BankView with GGUF weight types.
// - mla_append_kv: K-only paged KV append for V-aliases-K MLA, with optional raw indexer side rows, host slabs and
//   resident tier mirror.
// - mla_pool_keys: IndexPool gated-softmax key pooling with RMS norm and partial interleaved M-RoPE.
//
// Layouts follow the token-major fp32 convention: activations are contiguous [n_tokens, ...] (a GGUF [D, H, T]
// tensor is a row-major [T, H, D] array here). KV rows are 576 values [kv_cmpr 512 | k_pe 64], stored in the KV
// slab's KvType (F16: 1152 bytes; Q8_0: 624 bytes with 18 scales at byte offset 576); V aliases the first 512 dims of
// K so no V slab is written. Side rows are always F16: raw [iv(idx_dim) | ig(idx_dim)] per cell, pooled idx_dim per
// kpool block.
//
// Equations and layouts match llama.cpp src/models/hy-v4-flash.cpp at the pinned oracle commit.

#include "gguf/quant.h"
#include "kernels/kernels.h"
#include "kernels/kv_tier.h"

#include <cstddef>
#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

// One-time setup of the MLA architecture kernels, called from arch_init() per device. Idempotent; logs once per
// process.
Status mla_init();

// Interleaved M-RoPE over [n_tokens, n_heads, head_dim] fp32 rows:
// - x/out: contiguous [n_tokens, n_heads, head_dim] (out may equal x). Only the slice [rope_offset, rope_offset +
//   rope_dims) is rotated; the other dims are copied unchanged when out != x.
// - The rotated slice of x stores GGUF interleaved pairs (2p, 2p + 1) for p < rope_dims / 2. The kernel applies the
//   IMROPE angle of pair p (mrope_section_of_pair(p, sections), matching ggml's IMROPE rule) and writes the rotated
//   pair to NeoX-half positions p and p + rope_dims / 2 of the slice in out. Front dims before rope_offset stay
//   unchanged (e.g. indexer rows use rope_offset = head_dim - rope_dims = 64 to preserve the first 64 nope dims).
// - positions: section-major [4][n_tokens] int32 (plane t, y, x, z; with sections {12, 10, 10, 0} the 4th plane is
//   t, as in the model's 4-tuple position {t, y, x, t}).
// - sections: host array [4], non-negative and summing to rope_dims / 2 (e.g. {12, 10, 10, 0}).
// - freq_base: positive; theta_scale = pow(freq_base, -2 / rope_dims).
// Zero-token guarded and CUDA-graph capturable.
void mla_rope_interleaved_mrope(const float* x, const int32_t* positions, float* out, int64_t n_tokens, int64_t n_heads,
                                int64_t head_dim, int64_t rope_dims, int64_t rope_offset, const int32_t* sections,
                                float freq_base, cudaStream_t stream);

// Workspace bytes for the Ampere+ F16 tensor-core prefill path of mla_absorb_q / mla_expand_v
// (a contiguous [n_heads, n_out, n_in] F16 dequantized weight bank, 16-byte aligned).
size_t mla_project_workspace_bytes(int64_t n_heads, int64_t n_in, int64_t n_out);

// Per-head absorbed query projection:
// - wk_b: BankView of n_matrices = n_heads matrices with n_in = q_nope dim, n_out = kv_lora_rank (192 -> 512 for the
//   model), row_bytes per output row and matrix_bytes per head; offsets, when set, are device byte offsets from
//   wk_b.data. Supports F32, F16, BF16 and the AM_GPU_GATHER_TYPES quantized types.
// - q_nope: contiguous fp32 [n_tokens, n_heads, wk_b.n_in].
// - q_pe: contiguous fp32 [n_tokens, n_heads, qk_rope_dim] already rotated; may be nullptr when qk_rope_dim == 0.
// - q_cur: contiguous fp32 [n_tokens, n_heads, wk_b.n_out + qk_rope_dim]; the first wk_b.n_out dims are the per-head
//   dot with dequantized wk_b, the last qk_rope_dim dims copy q_pe. For the model call: n_in = 192, n_out = 512,
//   qk_rope_dim = 64 (row width 576).
// - ws / ws_bytes: optional workspace (>= mla_project_workspace_bytes) enabling the Ampere+ F16 tensor-core prefill
//   path from 16 tokens.
// - out_scale: optional scalar GGUF .scale applied to the projected FP32 output (not q_pe).
// Zero-token guarded, validates geometry/alignment, and is CUDA-graph capturable.
void mla_absorb_q(const BankView& wk_b, const float* q_nope, const float* q_pe, float* q_cur, int64_t n_tokens,
                  int64_t qk_rope_dim, cudaStream_t stream, void* ws = nullptr, size_t ws_bytes = 0,
                  float out_scale = 1.0f);

// Per-head value expansion:
// - wv_b: BankView of n_matrices = n_heads matrices with n_in = kv_lora_rank, n_out = v_head_dim (512 -> 256 for the
//   model) and the same weight-type support and layout contract as wk_b.
// - attn_latent: contiguous fp32 [n_tokens, n_heads, wv_b.n_in].
// - gate: optional contiguous fp32 [n_tokens, n_heads, wv_b.n_out]; when non-null the result is multiplied by
//   sigmoid(gate), otherwise the expansion is ungated.
// - attn: contiguous fp32 [n_tokens, n_heads, wv_b.n_out].
// - ws / ws_bytes: optional workspace (>= mla_project_workspace_bytes) enabling the Ampere+ F16 tensor-core prefill
//   path from 16 tokens.
// - out_scale: optional scalar GGUF .scale applied to the projected FP32 output.
// Zero-token guarded, validates geometry/alignment, and is CUDA-graph capturable.
void mla_expand_v(const BankView& wv_b, const float* attn_latent, const float* gate, float* attn, int64_t n_tokens,
                  cudaStream_t stream, void* ws = nullptr, size_t ws_bytes = 0, float out_scale = 1.0f);

// K-only paged KV append for V-aliases-K MLA (no V slab is ever written; V reads the first 512 dims of K):
// - kv_cmpr: contiguous fp32 [n_tokens, 512] (normed); k_pe: contiguous fp32 [n_tokens, 64] (rotated).
// - iv, ig: optional contiguous fp32 [n_tokens, idx_dim] raw indexer value/gate. When all of iv, ig and
//   side_raw_cache are non-null (and idx_dim > 0), writes the F16 raw side row [iv(idx_dim) | ig(idx_dim)] at the
//   token's paged cell in side_raw_cache; otherwise the side write is skipped.
// - cells, seq_ids, page_table/page_table_stride: token cell ordinals (cells[t] < 0 skips the token), optional
//   sequence ids (nullptr = sequence 0), and the page table indexed [seq * page_table_stride + cell / page_tokens].
// - k_cache/k_page_stride_bytes: paged VRAM K slab (one 576-wide K row per token; byte row stride across cells is
//   kv_row_bytes(kv_type, 576)). Writes are skipped when nullptr unless host_kv/tier is targeted.
// - host_kv: when slab_ptrs is non-null, writes K into the mapped pinned host slab at k_off_bytes (no V write) instead
//   of k_cache.
// - tier_block_to_slot/tier_k_vram/block_tokens: when tier_block_to_slot and tier_k_vram are non-null, also mirrors
//   the encoded K row into the resident tier block slot at
//   (slot * block_tokens + cell % block_tokens) * row_bytes; slots < 0 are skipped.
// - kv_type: F16 or Q8_0 (the Q8_0 K row is 624 bytes, 18 scales at byte offset 576). F16 uses the same rounding as
//   kv_encode; Q8_0 reuses kv_encode::q8_0_group/store_q8_0.
// Zero-token guarded, validates geometry/strides, skips cells < 0, and is CUDA-graph capturable.
void mla_append_kv(const float* kv_cmpr, const float* k_pe, const float* iv, const float* ig, const int32_t* cells,
                   const int32_t* seq_ids, const int32_t* page_table, int64_t page_table_stride, void* k_cache,
                   int64_t k_page_stride_bytes, uint16_t* side_raw_cache, int64_t side_raw_page_stride,
                   int64_t n_tokens, int64_t page_tokens, int64_t idx_dim, KvType kv_type, cudaStream_t stream,
                   const int32_t* tier_block_to_slot = nullptr, void* tier_k_vram = nullptr, int64_t block_tokens = 0,
                   KvHostSlabs host_kv = {});

// IndexPool key pooling from the F16 raw side cache to the F16 pooled side cache:
// - For every token with cell >= 0 and (cell + 1) % kpool == 0, reads the kpool raw side rows of the completed block
//   (cell's block is cells [cell - kpool + 1, cell]; page_tokens % kpool == 0 keeps them in one page), each row
//   [iv(idx_dim) | ig(idx_dim)].
// - Per channel d: logits[m] = ig[m, d] + ape[m, d] (ape fp32 row-major [kpool, idx_dim]), softmax over m,
//   pooled[d] = sum_m softmax[m] * iv[m, d].
// - RMSNorm over d with comp_norm_gamma (nullptr = unit) and eps: normed[d] = pooled[d] * rsqrt(mean(pooled^2) + eps)
//   * gamma[d].
// - Partial interleaved M-RoPE on the trailing rope_dims dims of idx_dim (rope_offset = idx_dim - rope_dims), using
//   the pool_pos 4-tuple of the block's first cell staged at the completing token index tok (not the completing
//   token's own position): pool_pos is section-major [4][pool_pos_stride], with sections {12, 10, 10, 0} plane 3 is t.
//   Writes NeoX-halves order in the trailing rope_dims while the front dims [0, rope_offset) stay normed. When
//   pool_pos is nullptr, all sections use the block's first cell ordinal (block_id * kpool) like the text fallback.
// - Writes the F16 [idx_dim] pooled row to side_pool_cache at the block's paged position
//   (page_table[seq * page_table_stride + block_id / (page_tokens / kpool)] * side_pool_page_stride +
//   (block_id % (page_tokens / kpool)) * idx_dim).
// - side_raw_page_stride / side_pool_page_stride are F16-element page strides; side_raw has 2 * idx_dim per cell
//   and side_pool has (page_tokens / kpool) rows of idx_dim.
// Only completing tokens write; incomplete groups are untouched. Zero-token guarded, validates geometry, and is
// CUDA-graph capturable.
void mla_pool_keys(const uint16_t* side_raw_cache, int64_t side_raw_page_stride, const float* comp_norm_gamma,
                   float eps, int64_t rope_dims, float freq_base, const int32_t* cells, const int32_t* pool_pos,
                   int64_t pool_pos_stride, const int32_t* sections, const int32_t* seq_ids, const int32_t* page_table,
                   int64_t page_table_stride, uint16_t* side_pool_cache, int64_t side_pool_page_stride,
                   int64_t n_tokens, int64_t page_tokens, int64_t idx_dim, int64_t kpool, const float* ape,
                   cudaStream_t stream);

// ---------------------------------------------------------------------------------------------------------------------
// MLA lightning indexer selection over F16 paged pooled side keys (16 heads x 128 dims) and TP exchange helpers.
//
// Pooled key for history pool p (a complete kpool-cell group): page = page_table[seq * page_table_stride +
// p / blocks_per_page], row at page * side_pool_page_stride + (p % blocks_per_page) * idx_dim, where
// blocks_per_page = page_tokens / kpool. Token t's complete history pools are n_visible = min(cells[t] / kpool,
// max_pools) with max_pools = max_context / kpool (cells[t] < 0 means no cells). The score of pool p is
//   sum_{h < n_idx_heads} (weights[t, h] / sqrt(idx_dim * n_idx_heads)) * relu(dot(idx_q[t, h, :], pool_key[p, :]))
// with weights passed raw; the kernel applies 1/sqrt(idx_dim * n_idx_heads) internally. n_idx_heads is in [1, 16]
// and idx_dim in [1, 128] (the model uses 16 x 128).
//
// The selected history pools are the top min(n_visible, pool_cap) pools with deterministic ties broken by lower
// pool index, where pool_cap = top_k / kpool - (select_tail ? 1 : 0). Requires top_k > 0, top_k % kpool == 0,
// page_tokens % kpool == 0, and top_k / kpool >= 2 when select_tail is true. select_tail appends the token's own
// partial group cells (cell - cell % kpool .. cell) as unique cells after the expanded selected history pools.

// Workspace bytes for split-K decode scoring (scores of at most max_context / kpool pools per token, reused across
// tokens). Returns 0 when n_tokens <= 0, max_context <= 0, or all visible history pools always fit in pool_cap (fast
// path never scores). Validates page_tokens/kpool/top_k/select_tail geometry when a workspace could be needed.
size_t mla_indexer_select_workspace_bytes(int64_t n_tokens, int64_t max_context, int64_t page_tokens, int64_t kpool,
                                          int64_t top_k, bool select_tail);

// Full selection:
// - sel_pos_out: [n_tokens, top_k] int32 selected cells in ascending order; unused slots are -1.
// - sel_count_out: [n_tokens] int32 number of selected cells (selected history pools * kpool + unique tail cells).
// When all visible history pools fit in pool_cap no scoring is needed (contiguous cells 0..n_visible*kpool-1 plus
// the tail cells). With a workspace >= workspace_bytes() and n_tokens <= 8, small decode steps use multi-CTA split-K
// scoring with dynamic device-side chunking (CUDA-graph safe, device values drive the chunk counts); otherwise the
// single-CTA streaming tensor-core select path is used. Both paths produce identical results.
void mla_indexer_select(const float* idx_q, const float* weights, const uint16_t* side_pool_cache,
                        int64_t side_pool_page_stride, const int32_t* cells, const int32_t* seq_ids,
                        const int32_t* page_table, int64_t page_table_stride, int32_t* sel_pos_out,
                        int32_t* sel_count_out, int64_t n_tokens, int64_t max_context, int64_t page_tokens,
                        int64_t n_idx_heads, int64_t idx_dim, int64_t kpool, int64_t top_k, bool select_tail,
                        Workspace ws, cudaStream_t stream);

// Range-limited pool selection over absolute history pool range [pool_begin, pool_end) (clamped to
// [0, max_context / kpool)) intersected with each token's visible history pools:
// - Output is the local top min(local_visible, pool_cap) pool candidates, NOT expanded cells:
//   sel_pos_out [n_tokens, top_k / kpool] int32 pool ids in ascending order, unused slots -1;
//   sel_count_out [n_tokens] int32 number of selected pools;
//   sel_scores_out optional [n_tokens, top_k / kpool] fp32: matching score for each selected pool slot (unused slots
//   are untouched). Ties break by lower pool index.
// This is the pool-candidate contract consumed by mla_indexer_tp_pack / mla_indexer_tp_merge.
void mla_indexer_select_range(const float* idx_q, const float* weights, const uint16_t* side_pool_cache,
                              int64_t side_pool_page_stride, const int32_t* cells, const int32_t* seq_ids,
                              const int32_t* page_table, int64_t page_table_stride, int32_t* sel_pos_out,
                              float* sel_scores_out, int32_t* sel_count_out, int64_t n_tokens, int64_t max_context,
                              int64_t page_tokens, int64_t n_idx_heads, int64_t idx_dim, int64_t kpool, int64_t top_k,
                              bool select_tail, int64_t pool_begin, int64_t pool_end, Workspace ws,
                              cudaStream_t stream);

// Dynamic per-token context split for TP context-split decode. Each token's live visible history span
// n_visible = min(cells[t] / kpool, max_context / kpool) is partitioned on-device across split_size ranks:
//   [floor(n_visible * split_rank / split_size), floor(n_visible * (split_rank + 1) / split_size)).
// Output contract matches mla_indexer_select_range: sel_pos_out [n_tokens, top_k / kpool] local top pool ids
// (ascending, -1 padded), sel_scores_out optional matching scores, sel_count_out local selected pool counts. The
// split is computed from device cells so graph-captured decode stays balanced across ranks at every depth; each
// rank's candidate list can be passed to mla_indexer_tp_pack, then merged by mla_indexer_tp_merge into exactly
// mla_indexer_select's cells.
void mla_indexer_select_tp_split(const float* idx_q, const float* weights, const uint16_t* side_pool_cache,
                                 int64_t side_pool_page_stride, const int32_t* cells, const int32_t* seq_ids,
                                 const int32_t* page_table, int64_t page_table_stride, int32_t* sel_pos_out,
                                 float* sel_scores_out, int32_t* sel_count_out, int64_t n_tokens, int64_t max_context,
                                 int64_t page_tokens, int64_t n_idx_heads, int64_t idx_dim, int64_t kpool,
                                 int64_t top_k, bool select_tail, int split_rank, int split_size, Workspace ws,
                                 cudaStream_t stream);

// TP exchange helpers (TP=2):
// - mla_indexer_tp_merge_workspace_bytes: workspace bytes for one token's [idx0, idx1, score0, score1] regions
//   (each n_pool_slots = top_k / kpool floats). Returns 0 when top_k <= 0.
// - mla_indexer_tp_encode_inplace / decode_inplace: token-sharded prefill exchange over final selected-cell rows
//   [n_tokens, top_k] int32 in place (encode owned tokens as +1-offset float bits, zero peer-owned rows; after a
//   float all-reduce decode recovers cells and rebuilds sel_count).
// - mla_indexer_tp_pack: packs one rank's local pool candidates from mla_indexer_select_range/tp_split into ws at
//   its rank regions, zeroes the peer regions and invalid slots; valid local scores already written by the
//   range/split call into ws + (2 + rank) * n_pool_slots are preserved. `sel_pos` is one token row of n_pool_slots
//   pools.
// - mla_indexer_tp_merge: single-token (T == 1) decode merge over ws after all_reduce_f32(4 * n_pool_slots floats).
//   Merges the global top pool_cap history pools globally before expanding to kpool cells each, appends the
//   unique tail cells from cells[0] when select_tail is set, and writes sel_pos_out [top_k] ascending cells /
//   sel_count_out [1], matching mla_indexer_select for the same token exactly.
size_t mla_indexer_tp_merge_workspace_bytes(int64_t top_k, int64_t kpool);
void mla_indexer_tp_encode_inplace(int32_t* sel_pos, int64_t n_tokens, int64_t top_k, int64_t split_tokens, int rank,
                                   cudaStream_t stream);
void mla_indexer_tp_decode_inplace(int32_t* sel_pos, int32_t* sel_count, int64_t n_tokens, int64_t top_k,
                                   cudaStream_t stream);
void mla_indexer_tp_pack(float* ws, const int32_t* sel_pos, int64_t top_k, int64_t kpool, int rank,
                         cudaStream_t stream);
void mla_indexer_tp_merge(const float* ws, int64_t top_k, int64_t kpool, bool select_tail, const int32_t* cells,
                          int32_t* sel_pos_out, int32_t* sel_count_out, cudaStream_t stream);

// ---------------------------------------------------------------------------------------------------------------------
// Absorbed MLA attention (k_dim = 576, v_dim = 512 aliasing the first 512 dims of K, n_kv_heads = 1):
// - mla_attend_swa: causal sliding-window attention (c <= cells[t] and cells[t] - c < window when window > 0; full
//   causal when window == 0). The model uses 64 query heads, window = 512, scale = 1 / sqrt(256).
// - mla_attend_sparse: gather-based sparse attention over explicit sel_pos [n_tokens, n_sel_max] (-1 padded) and
//   optional sel_count [n_tokens]. The model uses 32 query heads, up to 2048 selected cells, scale = 1 / sqrt(256).
//   Supports flat-indexed KV cache when page_table == nullptr (sel_pos holds flat slot indices into k_cache, for
//   tiered VRAM cache).
//
// Both support F16 (1152 B/row) and Q8_0 (624 B/row, 18 half scales at byte offset 576; V reads the first 512 int8s
// and first 16 scales of the same K row), optional per-head attn_sinks [n_q_heads] folded once into the final softmax
// denominator as exp(sink[h] - m), split-K + LSE combine for CUDA-graph-capturable decode across varying contexts,
// and an Ampere+ tensor-core prefill path.

// True when this build and device run the Ampere+ f16 MMA tensor-core attention kernel.
bool mla_attend_tensor_core_supported();

// Path selector for MLA attention (auto_select uses tensor_core from kMlaAttendTcMinTokens on Ampere+, SIMT below).
enum class MlaAttendPath { auto_select, simt, tensor_core };

constexpr int64_t kMlaAttendTcMinTokens = 16;

// Workspace bytes for mla_attend_swa / mla_attend_sparse on the current device (0 when single-pass split=1 is chosen).
size_t mla_attend_swa_workspace_bytes(int64_t n_tokens, int64_t n_q_heads, int64_t max_context, int64_t window);
size_t mla_attend_sparse_workspace_bytes(int64_t n_tokens, int64_t n_q_heads, int64_t n_sel_max);

void mla_attend_swa(const float* q, const void* k_cache, int64_t k_page_stride_bytes, const float* attn_sinks,
                    const int32_t* cells, const int32_t* seq_ids, const int32_t* page_table, int64_t page_table_stride,
                    float* out, int64_t n_tokens, int64_t max_context, int64_t window, int64_t page_tokens,
                    int64_t n_q_heads, float scale, KvType kv_type, Workspace ws, cudaStream_t stream,
                    MlaAttendPath path = MlaAttendPath::auto_select);

void mla_attend_sparse(const float* q, const void* k_cache, int64_t k_page_stride_bytes, const float* attn_sinks,
                       const int32_t* sel_pos, const int32_t* sel_count, const int32_t* seq_ids,
                       const int32_t* page_table, int64_t page_table_stride, float* out, int64_t n_tokens,
                       int64_t n_sel_max, int64_t page_tokens, int64_t n_q_heads, float scale, KvType kv_type,
                       Workspace ws, cudaStream_t stream, MlaAttendPath path = MlaAttendPath::auto_select);

} // namespace am::kernels
