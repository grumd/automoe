#pragma once

#include "base/result.h"
#include "gguf/quant.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "runtime/host_tier.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace am {

// Paged KV storage for attention layers (K, V, and optional raw/pooled indexer K).
// A page holds `page_tokens` positions of every attention layer, so one page id serves all layers.
// Pages live in VRAM or, moved out by the prefix cache, in the RAM tier, with ids of their own there.
struct KvGeometry {
    int n_attn_layers = 0;
    int page_tokens = 0;        // must be positive (and a multiple of compress_ratio when idx_dim > 0)
    int n_kv_heads = 0;
    int head_dim = 0;
    KvType kv_type = KvType::F16;
    int idx_dim = 0;            // 0 = standard attention (no indexer slabs)
    int compress_ratio = 0;     // > 0 only when idx_dim > 0
    size_t bytes_per_token = 0; // informational per-layer estimate

    bool has_indexer() const { return idx_dim > 0; }
    bool operator==(const KvGeometry&) const = default;
};

enum class PageLocation : uint8_t { Vram, Host };

class KvPool {
public:
    // Fixed-size standalone pool (owns a private ChunkPool); for unit tests and standalone callers.
    static Result<KvPool> create(int device, const KvGeometry& geometry, int n_pages);
    // Elastic pool backed by `pool`: reserves VA for `max_pages` and maps `initial_pages`. `pool` must outlive KvPool.
    static Result<KvPool> create(gpu::ChunkPool& pool, const KvGeometry& geometry, int max_pages, int initial_pages);
    // Tiered KV RAM pool: indexer keys live in elastic VRAM (`pool`), K/V live in mapped pinned host RAM
    // (`max_pages`), and a fixed VRAM block cache of `cache_blocks_per_layer` blocks per layer serves decode/verify.
    static Result<KvPool> create_tiered(gpu::ChunkPool& pool, const KvGeometry& geometry, int max_pages,
                                        int initial_pages, int cache_blocks_per_layer);
    // Bytes per page across all attention layers for `geometry` (full VRAM, or indexer-only when tiered).
    static size_t page_stride_bytes(const KvGeometry& geometry);
    static size_t idx_page_stride_bytes(const KvGeometry& geometry);
    static size_t kv_page_stride_bytes(const KvGeometry& geometry);
    static size_t tier_vram_bytes_for(const KvGeometry& geometry, int max_pages, int cache_blocks_per_layer);
    KvPool(KvPool&&) noexcept;
    KvPool& operator=(KvPool&&) noexcept;
    ~KvPool();

    const KvGeometry& geometry() const;
    int n_pages() const;              // currently mapped/usable pages
    int max_pages() const;            // VA capacity in pages
    int used_pages() const;           // currently allocated pages
    size_t page_bytes() const;        // total allocated bytes per page per layer
    size_t page_stride_bytes() const; // bytes per page across all attention layers
    size_t mapped_bytes() const;      // physical bytes mapped in the underlying VirtualBuffer

    // Grows or shrinks the mapped prefix within [0, max_pages()]. Shrinking fails without mutating if any page
    // >= n_pages is currently allocated.
    // Shrinking invalidates the dropped pages' VRAM tier cache entries when `stream` is given.
    Status resize(int n_pages, cudaStream_t stream = nullptr);

    // Per-layer base pointers and page strides.
    // K/V slabs use byte pointers and byte strides (format determined by geometry().kv_type):
    //   page p of layer l starts at static_cast<std::byte*>(*_base(l)) + int64_t(p) * *_page_stride_bytes().
    // Indexer slabs are always F16 (uint16_t* with F16-element strides); nullptr / 0 when geometry().idx_dim == 0.
    void* k_base(int attn_layer) const;
    int64_t k_page_stride_bytes() const;
    void* v_base(int attn_layer) const;
    int64_t v_page_stride_bytes() const;
    uint16_t* idx_raw_base(int attn_layer) const;
    int64_t idx_raw_page_stride() const;
    uint16_t* idx_pool_base(int attn_layer) const;
    int64_t idx_pool_page_stride() const;

    int allocate(); // the lowest free page, -1 when full
    void release(int page);

    // RAM tier (PageLocation::Host): pages in `tier`'s blocks, with ids of their own. Attach once before use.
    void attach_host(HostTier& tier);
    int allocate_host(); // -1 when the tier is full
    void release_host(int host_page);
    int used_host_pages() const;
    // Copies whole pages pairwise on `stream`; stream order fences the reuse of the ids either side frees after.
    void copy_to_host(std::span<const int32_t> pages, std::span<const int32_t> host_pages,
                      const gpu::Stream& stream) const;
    void copy_to_vram(std::span<const int32_t> host_pages, std::span<const int32_t> pages,
                      const gpu::Stream& stream) const;

    // KV RAM tier accessors; is_tiered() is false for plain VRAM pools.
    bool is_tiered() const;
    int tier_cache_blocks() const;
    int tier_stage_capacity_pages(int n_slots = 1) const;
    int active_page_limit() const;
    size_t tier_vram_bytes() const;
    size_t tier_host_bytes() const;
    const int32_t* tier_block_to_slot(int attn_layer) const;
    void* tier_k_vram(int attn_layer) const;
    void* tier_v_vram(int attn_layer) const;
    const void* tier_stage_k(int slot = 0, int n_slots = 1) const;
    const void* tier_stage_v(int slot = 0, int n_slots = 1) const;
    int64_t tier_stage_page_stride_bytes() const;
    const int32_t* tier_zero_page() const;
    void tier_resolve(int attn_layer, const int32_t* sel_pos, const int32_t* seq_ids, const int32_t* page_table,
                      int64_t page_table_stride, int32_t* sel_pos_cache, int64_t n_tokens, int64_t n_sel_max,
                      cudaStream_t stream) const;
    // Clears all layers' block-cache metadata before prefill reuses the KV data slab for staging.
    void tier_reset_cache(cudaStream_t stream) const;
    // Stages pages [0, n_pages) of `attn_layer` from pinned host K/V into slot `slot` of `n_slots` in the VRAM slab.
    void tier_stage_layer(int attn_layer, int n_pages, cudaStream_t stream, int slot = 0, int n_slots = 1) const;
    // Drops the VRAM cache entries of `pages` (their host K/V content no longer matches a cached block).
    void invalidate_pages(std::span<const int32_t> pages, cudaStream_t stream) const;

private:
    struct Impl;
    explicit KvPool(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace am
