#pragma once

// DeepSeek-style Sparse Attention (DSA) kernels for NemoChonk / Mistral 5:
// - dsa_append_kv: writes paged F16/Q8_0 K/V rows and LayerNorm'ed per-token F16 indexer keys into the raw side
//   rows (no pooled side-row slab; block_tokens is the optional tier mirror granularity).
// - dsa_indexer_score / dsa_indexer_select: 4-head x 128-dim weighted lightning indexer over per-token F16 keys
//   with no RoPE/compression. Score = sum_h weights[t,h] * relu(dot(q[t,h], k[b])) / sqrt(idx_dim * n_heads).
//   Selection keeps exact top_k tokens (ties broken by lower cell index), emits them in ascending cell order and
//   has a full-causal fast path when the visible span is <= top_k. Workspace is chunked so a 1,048,576-cell row
//   (4 MiB) stays bounded.
// - dsa_attend_sparse: thin wrapper over the shared QSA sparse-gather attention (supports DSA's head_dim 256,
//   16 Q heads / 1 KV head, no RoPE); the attention math is identical once positions are selected.

#include "gguf/quant.h"
#include "kernels/kernels.h"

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
                   void* tier_v_vram = nullptr, int64_t block_tokens = 0, KvType kv_type = KvType::F16);

// Computes indexer scores [n_tokens, max_cells] fp32 for visible cells b < min(cells[t]+1, max_cells):
//   scores[t,b] = (sum_h weights[t,h] * relu(dot(idx_q[t,h], idx_raw[b]))) / sqrt(idx_dim * n_heads).
// - idx_q: [n_tokens, n_idx_heads, idx_dim]; weights: [n_tokens, n_idx_heads]; n_idx_heads in [1, 4].
// - idx_raw_cache holds F16 keys per cell with page stride idx_raw_page_stride (F16 elements).
// Only the visible prefix is written; callers may read only b < n_visible.
void dsa_indexer_score(const float* idx_q, const float* weights, const uint16_t* idx_raw_cache,
                       int64_t idx_raw_page_stride, const int32_t* cells, const int32_t* seq_ids,
                       const int32_t* page_table, int64_t page_table_stride, float* scores_out, int64_t n_tokens,
                       int64_t max_cells, int64_t page_tokens, int64_t n_idx_heads, int64_t idx_dim,
                       cudaStream_t stream);

// Workspace bytes needed by dsa_indexer_select (0 when max_context <= top_k, the no-workspace fast path).
size_t dsa_indexer_workspace_bytes(int64_t n_tokens, int64_t max_context, int64_t top_k);

// Exact top-k per-token selection over per-token F16 indexer keys (no compression):
// - sel_pos_out [n_tokens, top_k] int32 cells in ascending cell order, unused slots -1.
// - sel_count_out [n_tokens] int32 valid selected count.
// - If max_context <= top_k, emits 0..cell directly without scoring. Otherwise scores visible cells in
//   workspace-bounded query chunks and selects the top min(visible, top_k) by score (ties lower cell first).
void dsa_indexer_select(const float* idx_q, const float* weights, const uint16_t* idx_raw_cache,
                        int64_t idx_raw_page_stride, const int32_t* cells, const int32_t* seq_ids,
                        const int32_t* page_table, int64_t page_table_stride, int32_t* sel_pos_out,
                        int32_t* sel_count_out, int64_t n_tokens, int64_t max_context, int64_t page_tokens,
                        int64_t n_idx_heads, int64_t idx_dim, int64_t top_k, Workspace ws, cudaStream_t stream);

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
