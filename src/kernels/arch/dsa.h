#pragma once

// DeepSeek-style Sparse Attention (DSA) kernels for NemoChonk / Mistral 5:
// - dsa_append_kv: writes paged F16/Q8_0 K/V rows and LayerNorm'ed per-token F16 indexer keys into the raw side
//   rows (no pooled side-row slab; block_tokens is the optional tier mirror granularity).
// - dsa_indexer_score / dsa_indexer_select: 4-head x 128-dim weighted lightning indexer over per-token F16 keys
//   with no RoPE/compression. Score = sum_h weights[t,h] * relu(dot(q[t,h], k[b])) / sqrt(idx_dim * n_heads).
//   Scoring uses F16 tensor-core tiles with an F16 hi/lo query split. Selection fuses scoring, ReLU + head-weight
//   reduction and a streaming per-token top-k in shared memory (no full [T, ctx] score workspace). It keeps exact
//   top_k tokens (ties broken by lower cell index), emits them in ascending cell order and has a full-causal fast
//   path when the visible span is <= top_k.
// - dsa_attend_sparse: thin wrapper over the shared QSA sparse-gather attention (supports DSA's head_dim 256,
//   16 Q heads / 1 KV head, no RoPE); the attention math is identical once positions are selected.

#include "gguf/quant.h"
#include "kernels/kernels.h"
#include "kernels/kv_tier.h"

#include <cstddef>
#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

// Logs once per process the DSA selection/kernel launch parameters on the current device.
Status dsa_init();

// Writes K/V at each token's cell and LayerNorm(idx_k) -> F16 into idx_raw_cache at the same cell.
// - k, v: [n_tokens, n_kv_heads * head_dim] fp32.
// - idx_k: [n_tokens, idx_dim] fp32 or nullptr (K/V only); k_norm_weight/bias are [idx_dim] or nullptr (1 / 0).
// - cells[t] < 0 skips token t; seq_ids may be nullptr (all sequence 0); page_table is [n_seqs,
//   page_table_stride] page ids, stride in int32s.
// - idx_raw_cache is F16 with per-page stride idx_raw_page_stride in F16 elements; rows are [cell][idx_dim].
// - When tier_block_to_slot is non-null, also mirrors K/V into the resident tier cache (block_tokens cells/block).
void dsa_append_kv(const float* k, const float* v, const float* idx_k, const float* k_norm_weight,
                   const float* k_norm_bias, float k_norm_eps, const int32_t* cells, const int32_t* seq_ids,
                   const int32_t* page_table, int64_t page_table_stride, void* k_cache, int64_t k_page_stride_bytes,
                   void* v_cache, int64_t v_page_stride_bytes, uint16_t* idx_raw_cache, int64_t idx_raw_page_stride,
                   int64_t n_tokens, int64_t page_tokens, int64_t n_kv_heads, int64_t head_dim, int64_t idx_dim,
                   cudaStream_t stream, const int32_t* tier_block_to_slot = nullptr, void* tier_k_vram = nullptr,
                   void* tier_v_vram = nullptr, int64_t block_tokens = 0, KvType kv_type = KvType::F16,
                   KvHostSlabs host_kv = {});

// Computes indexer scores [n_tokens, max_cells] fp32 for visible cells b < min(cells[t]+1, max_cells):
//   scores[t,b] = (sum_h weights[t,h] * relu(dot(idx_q[t,h], idx_raw[b]))) / sqrt(idx_dim * n_heads).
// - idx_q: [n_tokens, n_idx_heads, idx_dim]; weights: [n_tokens, n_idx_heads]; n_idx_heads in [1, 4]; idx_dim <= 128.
// - idx_raw_cache holds F16 keys per cell with page stride idx_raw_page_stride (F16 elements).
// Only the visible prefix is written; callers may read only b < n_visible.
void dsa_indexer_score(const float* idx_q, const float* weights, const uint16_t* idx_raw_cache,
                       int64_t idx_raw_page_stride, const int32_t* cells, const int32_t* seq_ids,
                       const int32_t* page_table, int64_t page_table_stride, float* scores_out, int64_t n_tokens,
                       int64_t max_cells, int64_t page_tokens, int64_t n_idx_heads, int64_t idx_dim,
                       cudaStream_t stream);

// Workspace bytes for multi-CTA split-KV decode indexer selection (0 for non-positive max_context).
size_t dsa_indexer_select_workspace_bytes(int64_t max_context);

// Exact top-k per-token selection over per-token F16 indexer keys (no compression):
// - sel_pos_out [n_tokens, top_k] int32 cells in ascending cell order, unused slots -1.
// - sel_count_out [n_tokens] int32 valid selected count.
// - If max_context <= top_k, emits 0..cell directly without scoring. For small steps (1 <= n_tokens <= 8) with
//   large contexts and a valid workspace (`dsa_indexer_select_workspace_bytes(max_context)`), splits KV scoring
//   and top-k selection across SMs sequentially per token using dynamic device-side chunking (CUDA-graph safe).
//   Otherwise fuses tensor-core scoring with streaming per-token top-k in shared memory.
void dsa_indexer_select(const float* idx_q, const float* weights, const uint16_t* idx_raw_cache,
                        int64_t idx_raw_page_stride, const int32_t* cells, const int32_t* seq_ids,
                        const int32_t* page_table, int64_t page_table_stride, int32_t* sel_pos_out,
                        int32_t* sel_count_out, int64_t n_tokens, int64_t max_context, int64_t page_tokens,
                        int64_t n_idx_heads, int64_t idx_dim, int64_t top_k, Workspace ws, cudaStream_t stream);

// Range-limited selection (used by TP decode's context split): selects the top min(local_visible, top_k) cells
// whose absolute cell index lies in [cell_begin, min(cell_end, max_context)) and b < cells[t] + 1, emitting
// absolute cells in ascending order. If sel_scores_out is non-null, writes the matching selected score into
// sel_scores_out[t, slot]. Unused slots of sel_pos_out are -1; sel_scores_out unused slots are untouched.
void dsa_indexer_select_range(const float* idx_q, const float* weights, const uint16_t* idx_raw_cache,
                              int64_t idx_raw_page_stride, const int32_t* cells, const int32_t* seq_ids,
                              const int32_t* page_table, int64_t page_table_stride, int32_t* sel_pos_out,
                              float* sel_scores_out, int32_t* sel_count_out, int64_t n_tokens, int64_t max_context,
                              int64_t page_tokens, int64_t n_idx_heads, int64_t idx_dim, int64_t top_k,
                              int64_t cell_begin, int64_t cell_end, Workspace ws, cudaStream_t stream);

// Dynamic TP context-split selection: computes each token's live visible span full_vis = min(cells[t] + 1, max_context)
// on-device and partitions it evenly across split_size ranks:
//   [floor(full_vis * split_rank / split_size), floor(full_vis * (split_rank + 1) / split_size)).
// Safe to capture in any context-bucket CUDA graph while keeping all ranks balanced at every depth.
void dsa_indexer_select_tp_split(const float* idx_q, const float* weights, const uint16_t* idx_raw_cache,
                                 int64_t idx_raw_page_stride, const int32_t* cells, const int32_t* seq_ids,
                                 const int32_t* page_table, int64_t page_table_stride, int32_t* sel_pos_out,
                                 float* sel_scores_out, int32_t* sel_count_out, int64_t n_tokens, int64_t max_context,
                                 int64_t page_tokens, int64_t n_idx_heads, int64_t idx_dim, int64_t top_k,
                                 int split_rank, int split_size, Workspace ws, cudaStream_t stream);

// Workspace bytes of the TP=2 indexer exchanges:
// - dsa_indexer_tp_merge_workspace_bytes: fixed exchange/merge buffer for T == 1 context-split decode.
// - TP prefill token sharding exchanges compact indices in place in sel_pos (no extra workspace).
size_t dsa_indexer_tp_merge_workspace_bytes(int64_t top_k);

// TP token-sharded prefill: encodes each rank's owned token rows' int32 top-k cells as +1-offset floats and
// zeroes the rows owned by the other rank (in place over [n_tokens, top_k] int32; caller then all-reduces the
// float view so peer rows become the other rank's indices). Counts are rebuilt by dsa_indexer_tp_decode_inplace.
void dsa_indexer_tp_encode_inplace(int32_t* sel_pos, int64_t n_tokens, int64_t top_k, int64_t split_tokens,
                                   int rank, cudaStream_t stream);
void dsa_indexer_tp_decode_inplace(int32_t* sel_pos, int32_t* sel_count, int64_t n_tokens, int64_t top_k,
                                   cudaStream_t stream);

// TP T == 1 context-split decode exchange on `ws` (size dsa_indexer_tp_merge_workspace_bytes(top_k), float view):
// layout is [idx0, idx1, score0, score1] each top_k floats. `dsa_indexer_select_range` writes this rank's local
// scores into score_rank; pack encodes its sel_pos indices and zeroes the peer's index/score regions; after
// all_reduce_f32 on 4 * top_k floats the merge picks the global top_k from both local lists into sel_pos/sel_count.
void dsa_indexer_tp_pack(float* ws, const int32_t* sel_pos, int64_t top_k, int rank, cudaStream_t stream);
void dsa_indexer_tp_merge(const float* ws, int64_t top_k, int32_t* sel_pos_out, int32_t* sel_count_out,
                          cudaStream_t stream);

// Workspace bytes needed by dsa_attend_sparse on the current device (0 when single-pass split=1 is chosen).
size_t dsa_attend_workspace_bytes(int64_t n_tokens, int64_t n_q_heads, int64_t n_kv_heads, int64_t head_dim,
                                  int64_t n_sel_max);

// Sparse MQA attention over selected cells; shared core with QSA (q has no gate interleave, contiguous
// [n_tokens, n_q_heads, head_dim]). scale <= 0 uses 1/sqrt(head_dim). n_q_heads % n_kv_heads == 0.
void dsa_attend_sparse(const float* q, const void* k_cache, int64_t k_page_stride_bytes, const void* v_cache,
                       int64_t v_page_stride_bytes, const int32_t* sel_pos, const int32_t* sel_count,
                       const int32_t* seq_ids, const int32_t* page_table, int64_t page_table_stride, float* out,
                       int64_t n_tokens, int64_t n_sel_max, int64_t page_tokens, int64_t n_q_heads,
                       int64_t n_kv_heads, int64_t head_dim, float scale, Workspace ws, cudaStream_t stream,
                       KvType kv_type = KvType::F16);

} // namespace am::kernels
