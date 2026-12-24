#pragma once

// KV RAM tier: a block cache in VRAM over pinned host K/V.
// - kv_tier_resolve: maps selected cells to cached blocks (parallel CLOCK) and fetches the missed blocks.
// - kv_tier_stage_layer: stages whole pages of one layer into a contiguous VRAM buffer.
// - kv_tier_invalidate_page: drops the cached blocks of a page.

#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

// Slab-addressed mapped-pinned host K/V backing for the KV RAM tier.
// Page `p` of a layer lives at:
//   slab_ptrs[p >> slab_shift] + (p & slab_mask) * page_stride_bytes + k_off_bytes (or v_off_bytes).
// `slab_ptrs` lives at a fixed mapped-pinned VA for the table's lifetime so captured CUDA graphs stay valid as slabs
// are added lazily.
// When `v_aliases_k` is set, V reads the leading value dims of each K row (a logical prefix, not a separate slab):
// v_off_bytes is ignored, v_vram/stage_v alias K, and fetch/stage copy only the K blocks.
struct KvHostSlabs {
    void* const* slab_ptrs = nullptr;
    int64_t page_stride_bytes = 0;
    int64_t k_off_bytes = 0;
    int64_t v_off_bytes = 0;
    int slab_shift = 0;
    int slab_mask = 0;
    bool v_aliases_k = false;
};

// Resolves selected KV cells into the per-layer VRAM block cache using a parallel CLOCK policy, fetches only
// missed `block_tokens`-token blocks from mapped pinned host K/V slabs across all SMs, and writes `sel_pos_cache`
// (flat token indices into k_vram/v_vram). When `host.v_aliases_k` is set, only K blocks are fetched.
// CUDA-graph capturable.
// `ctl` must hold at least 4 int32_t entries ([0]=epoch, [1]=hand, [2]=nmiss, [3]=reserved).
void kv_tier_resolve(KvHostSlabs host, const int32_t* sel_pos, const int32_t* seq_ids, const int32_t* page_table,
                     int64_t page_table_stride, int32_t* block_to_slot, int32_t* slot_block, int32_t* slot_stamp,
                     int32_t* slot_ref, int32_t* ctl, int32_t* miss_block, int32_t* miss_slot, void* k_vram,
                     void* v_vram, int32_t* sel_pos_cache, int64_t n_tokens, int64_t n_sel_max, int64_t page_tokens,
                     int64_t block_tokens, int64_t n_cache_slots, int64_t n_kv_heads, int64_t kv_row_bytes,
                     cudaStream_t stream);

// Stages `n_pages` of one attention layer from pinned host K/V slabs into a contiguous VRAM staging buffer
// (`stage_page_stride_bytes` bytes between pages, K at offset 0 and V at `stage_v`) for fast prefill attention.
// When `host.v_aliases_k` is set, only K is staged and V is left untouched (callers alias stage_v to stage_k).
void kv_tier_stage_layer(KvHostSlabs host, void* stage_k, void* stage_v, int64_t stage_page_stride_bytes,
                         int64_t n_pages, int64_t page_tokens, int64_t n_kv_heads, int64_t kv_row_bytes,
                         cudaStream_t stream);

// Drops any cached block of `page` (its host K/V no longer matches the VRAM copy). Takes the page by value so
// callers never pass a host pointer to an async kernel.
void kv_tier_invalidate_page(int32_t page, int64_t blocks_per_page, int32_t* block_to_slot, int32_t* slot_block,
                             cudaStream_t stream);

} // namespace am::kernels
