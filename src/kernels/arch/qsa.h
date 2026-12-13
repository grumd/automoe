#pragma once

// QSA (Query-Sparse Attention) kernels:
// - qsa_append_kv: writes F32 K, V, and raw indexer K cast to F16 into paged KvPool slabs.
// - qsa_pool_keys: pools completed blocks of `compress_ratio` raw indexer keys (mean -> RMS norm -> partial IMROPE
//   at the block's first cell or, when positions are staged, at that cell's 4-tuple -> F16).
//
// A token's KV cell is its ordinal in the sequence: pages, indexer pool membership and selection are cells. Its RoPE
// position (four IMROPE sections t, y, x, z) is a separate value; text has cell == position.
// - qsa_indexer_score: scores complete visible pooled blocks against normed + rotated indexer queries.
// - qsa_indexer_select: workspace-bounded scoring, exact top-k block selection (ties broken by lower block index),
//   and incomplete causal tail expansion.
// - qsa_attend_sparse: gather-based sparse GQA over the selected logical positions with split-K + LSE merge.

#include "gguf/quant.h"
#include "kernels/kernels.h"

#include <cstddef>
#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

// Logs once per process, from the first kernels::init() call: the indexer score kernel's tile shape, smem and
// occupancy, and the CTAs per SM its grid uses. Informational; the launch itself reads only n_tokens, the SM count
// and the occupancy it measures.
Status qsa_init();

// Writes F32 K [n_tokens, n_kv_heads, head_dim], V [n_tokens, n_kv_heads, head_dim], and optional raw indexer K
// [n_tokens, idx_dim] (always F16) into the paged KvPool slabs at each token's KV cell (seq_ids[t], cells[t]).
// K/V are stored in `kv_type` format with byte page strides. When seq_ids is nullptr, all tokens belong to sequence 0.
// When tier_block_to_slot is non-null, also mirrors the encoded K/V directly from registers into any resident VRAM
// cache block without reading back from host RAM.
void qsa_append_kv(const float* k, const float* v, const float* idx_k_raw, const int32_t* cells,
                   const int32_t* seq_ids, const int32_t* page_table, int64_t page_table_stride, void* k_cache,
                   int64_t k_page_stride_bytes, void* v_cache, int64_t v_page_stride_bytes, uint16_t* idx_raw_cache,
                   int64_t idx_raw_page_stride, int64_t n_tokens, int64_t page_tokens, int64_t n_kv_heads,
                   int64_t head_dim, int64_t idx_dim, cudaStream_t stream,
                   const int32_t* tier_block_to_slot = nullptr, void* tier_k_vram = nullptr,
                   void* tier_v_vram = nullptr, int64_t compress_ratio = 0, KvType kv_type = KvType::F16);

// For every token t with (cells[t] + 1) % compress_ratio == 0, averages the `compress_ratio` raw F16 keys of
// logical block b = cells[t] / compress_ratio in fp32, applies RMS norm (k_norm_gamma, eps), applies partial IMROPE
// (rope_dims, freq_base), and writes the F16 pooled key to idx_pool_cache. k_norm_gamma may be nullptr (unit weights).
// - pool_pos == nullptr: rotate at position b * compress_ratio (text, exactly the pre-split behaviour).
// - otherwise pool_pos is section-major [4][pool_pos_stride]; the completing token reads the 4-tuple of the block's
//   first cell and sections is {11, 11, 10, 0} (sum == rope_dims / 2).
void qsa_pool_keys(const uint16_t* idx_raw_cache, int64_t idx_raw_page_stride, const float* k_norm_gamma, float eps,
                   int64_t rope_dims, float freq_base, const int32_t* cells, const int32_t* seq_ids,
                   const int32_t* page_table, int64_t page_table_stride, uint16_t* idx_pool_cache,
                   int64_t idx_pool_page_stride, int64_t n_tokens, int64_t page_tokens, int64_t idx_dim,
                   int64_t compress_ratio, const int32_t* pool_pos, int64_t pool_pos_stride, const int32_t* sections,
                   cudaStream_t stream);

// Computes indexer scores [n_tokens, max_blocks] in fp32:
//   scores[t, b] = sum_{h=0}^{n_idx_heads-1} relu(dot(idx_q[t, h], idx_pool[b])) / sqrt(idx_dim)
// for visible complete blocks b < min((cells[t] + 1) / compress_ratio, max_blocks). Only that visible prefix is
// written: the tail b >= n_visible is left as it was, and no caller may read it (the radix select reads b < n_visible
// only). The token range is grouped by sequence: each sequence's tokens are contiguous in [0, n_tokens), so a tile
// whose first and last token share a sequence has one sequence throughout. The launcher's grid is fixed per n_tokens
// and device (its measured occupancy included), so the kernel stays graph-capturable. The kernel carries 4 head slots
// (a model with fewer heads has its unused slots staged as zeros) and is instantiated for idx_dim 16, 32, 64 and 128
// (the qwen4exp family, its MTP block and the tiny test models); another dim is a new instantiation in qsa.cu, and the
// launch rejects it until then.
void qsa_indexer_score(const float* idx_q, const uint16_t* idx_pool_cache, int64_t idx_pool_page_stride,
                       const int32_t* cells, const int32_t* seq_ids, const int32_t* page_table,
                       int64_t page_table_stride, float* scores_out, int64_t n_tokens, int64_t max_blocks,
                       int64_t page_tokens, int64_t n_idx_heads, int64_t idx_dim, int64_t compress_ratio,
                       cudaStream_t stream);

// Workspace bytes needed by qsa_indexer_select for up to n_tokens queries and context up to max_context tokens.
// Returns 0 when max_context <= top_k + compress_ratio - 1 (fast-path needs no scoring workspace).
size_t qsa_indexer_workspace_bytes(int64_t n_tokens, int64_t max_context, int64_t compress_ratio, int64_t top_k);

// Scores visible complete blocks, selects the exact top min(n_visible, top_k / compress_ratio) blocks (ties broken by
// lower block index), expands them to logical token positions plus the incomplete causal tail, and writes:
// - sel_pos_out [n_tokens, n_sel_max] (n_sel_max = top_k + compress_ratio - 1; unused slots set to -1)
// - sel_count_out [n_tokens] (number of valid selected tokens for token t), both in KV cells
// Fast-paths to writing 0..cells[t] directly when max_context <= n_sel_max (or per-token when cell + 1 <= n_sel_max).
void qsa_indexer_select(const float* idx_q, const uint16_t* idx_pool_cache, int64_t idx_pool_page_stride,
                        const int32_t* cells, const int32_t* seq_ids, const int32_t* page_table,
                        int64_t page_table_stride, int32_t* sel_pos_out, int32_t* sel_count_out, int64_t n_tokens,
                        int64_t max_context, int64_t page_tokens, int64_t n_idx_heads, int64_t idx_dim,
                        int64_t compress_ratio, int64_t top_k, Workspace ws, cudaStream_t stream);

// Workspace bytes needed by qsa_attend_sparse on the current device (0 when single-pass split=1 is chosen).
size_t qsa_attend_workspace_bytes(int64_t n_tokens, int64_t n_q_heads, int64_t n_kv_heads, int64_t head_dim,
                                  int64_t n_sel_max);

// True when this build and device run the tensor-core attention kernel: the f16 MMA is compiled in for the device's
// architecture and the device is Ampere or newer. This is the dispatch's own predicate.
bool qsa_attend_tensor_core_supported();

// Which QSA attention kernel to run. Auto takes the tensor-core kernel for prefill-sized steps and the SIMT kernel
// otherwise; the other two force one path (kernel tests and A/B runs). Forcing tensor_core is a no-op where
// qsa_attend_tensor_core_supported() is false: the SIMT kernel runs instead.
enum class AttendPath { auto_select, simt, tensor_core };

// Auto takes the tensor-core kernel from this many tokens on (Ampere+ only). The constant is step geometry, not a
// measured crossover: it is twice the decode/verify step ceiling (8 tokens per sequence), so decode attention cannot
// change with it. The kernel A/B measures the crossover below one token. Printed at startup.
constexpr int64_t kQsaAttendTcMinTokens = 16;

// Gather-based sparse GQA over the selected KV cells sel_pos [n_tokens, n_sel_max] (with optional per-token valid
// counts sel_count [n_tokens]; unused slots marked -1).
// - q: fp32 [n_tokens, n_q_heads, head_dim] with optional strides:
//     q_head_stride == 0 -> head_dim; q_token_stride == 0 -> n_q_heads * q_head_stride.
//   To read directly from [q | gate] interleaved per head, pass q_head_stride = 2 * head_dim and
//   q_token_stride = n_q_heads * 2 * head_dim.
// - scale <= 0 uses 1 / sqrt(head_dim).
// - out: contiguous fp32 [n_tokens, n_q_heads, head_dim].
// - path: auto_select runs the tensor-core kernel from kQsaAttendTcMinTokens tokens on (Ampere and newer) and the SIMT
//   kernel below; both share the workspace size, split count and partial/LSE layout.
void qsa_attend_sparse(const float* q, int64_t q_token_stride, int64_t q_head_stride, const void* k_cache,
                       int64_t k_page_stride_bytes, const void* v_cache, int64_t v_page_stride_bytes,
                       const int32_t* sel_pos, const int32_t* sel_count, const int32_t* seq_ids,
                       const int32_t* page_table, int64_t page_table_stride, float* out, int64_t n_tokens,
                       int64_t n_sel_max, int64_t page_tokens, int64_t n_q_heads, int64_t n_kv_heads, int64_t head_dim,
                       float scale, Workspace ws, cudaStream_t stream, AttendPath path = AttendPath::auto_select,
                       KvType kv_type = KvType::F16);

// KV RAM tier: resolves selected KV cells into the per-layer VRAM block cache using a parallel CLOCK
// policy, fetches only missed 4-token blocks from mapped pinned host K/V across all SMs, and writes
// `sel_pos_cache` (flat token indices into k_vram/v_vram) for qsa_attend_sparse. CUDA-graph capturable.
// `ctl` must hold at least 4 int32_t entries ([0]=epoch, [1]=hand, [2]=nmiss, [3]=reserved).
void qsa_kv_tier_resolve(const void* k_host, int64_t k_page_stride_bytes, const void* v_host,
                         int64_t v_page_stride_bytes, const int32_t* sel_pos, const int32_t* seq_ids,
                         const int32_t* page_table, int64_t page_table_stride, int32_t* block_to_slot,
                         int32_t* slot_block, int32_t* slot_stamp, int32_t* slot_ref, int32_t* ctl,
                         int32_t* miss_block, int32_t* miss_slot, void* k_vram, void* v_vram, int32_t* sel_pos_cache,
                         int64_t n_tokens, int64_t n_sel_max, int64_t page_tokens, int64_t compress_ratio,
                         int64_t n_cache_slots, int64_t n_kv_heads, int64_t kv_row_bytes, cudaStream_t stream);

// KV RAM tier: stages `n_pages` of one attention layer from pinned host K/V into a contiguous VRAM staging buffer
// (`stage_page_stride_bytes` bytes between pages, K at offset 0 and V at `stage_v`) for fast prefill attention.
void qsa_kv_tier_stage_layer(const void* k_host, int64_t k_page_stride_bytes, const void* v_host,
                             int64_t v_page_stride_bytes, void* stage_k, void* stage_v,
                             int64_t stage_page_stride_bytes, int64_t n_pages, int64_t page_tokens, int64_t n_kv_heads,
                             int64_t kv_row_bytes, cudaStream_t stream);

// KV RAM tier: drops any cached block of `page` (its host K/V no longer matches the VRAM copy). Takes the page by
// value so callers never pass a host pointer to an async kernel.
void qsa_kv_tier_invalidate_page(int32_t page, int64_t blocks_per_page, int32_t* block_to_slot, int32_t* slot_block,
                                 cudaStream_t stream);

} // namespace am::kernels
