#pragma once

#include "base/result.h"
#include "gguf/quant.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kv_tier.h"
#include "runtime/host_tier.h"
#include "runtime/kv_slab_table.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace am {

// Paged KV storage for attention layers: K, V, and optional per-cell F16 side rows with a pooled row per block.
// One pool is one page table: a page holds `page_tokens` cells of every layer of every group, page-major, so one page
// id serves all layers even when their shapes differ.
// Pages live in VRAM or, moved out by the prefix cache, in the RAM tier, with ids of their own there.

// One shape shared by `n_layers` consecutive layer caches of a pool.
struct KvGroup {
    int n_layers = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    // V-aliases-K mode: no V slab is allocated; V reads the first v_head_dim dims of each K row.
    int v_head_dim = 0;      // required 0 < v_head_dim <= head_dim when k_only_mla; 0 otherwise
    bool k_only_mla = false; // true = V aliases K; false = separate V slab of head_dim
    int side_raw_dim = 0;  // F16 raw side row width per cell; 0 = none
    int side_pool_dim = 0; // F16 pooled side row width per block_tokens block; requires side_raw_dim > 0

    bool operator==(const KvGroup&) const = default;
};

// Whether a KV table's K/V heads are sharded across TP ranks (each rank has its own heads) or replicated across ranks
// (every rank sees identical K/V, so tiered host KV can share one KvSlabTable written by rank 0).
enum class KvSharing : uint8_t {
    Sharded,
    Replicated,
};

struct KvGeometry {
    std::vector<KvGroup> groups; // layer l of the pool is the running index over groups
    // 0 = every cell kept; > 0 = a query at cell p reads cells (p - window, p], so pages wholly older than that are
    // dead weight. The pool itself does not use it: it is the page table's policy.
    int window = 0;
    int page_tokens = 0;         // must be positive (and a multiple of block_tokens when block_tokens > 0)
    KvType kv_type = KvType::F16;
    // Tier block granularity in cells. Required (and page_tokens a multiple of it) when a group has pooled side rows;
    // optional for raw-only side rows, where 0 disables the KV RAM tier. When > 0 it also sizes the tier cache.
    int block_tokens = 0;
    KvSharing sharing = KvSharing::Sharded;

    int n_layers() const {
        int n = 0;
        for (const KvGroup& g : groups)
            n += g.n_layers;
        return n;
    }
    bool has_side_rows() const {
        for (const KvGroup& g : groups)
            if (g.side_raw_dim > 0)
                return true;
        return false;
    }
    bool has_pooled_side_rows() const {
        for (const KvGroup& g : groups)
            if (g.side_raw_dim > 0 && g.side_pool_dim > 0)
                return true;
        return false;
    }
    bool operator==(const KvGeometry&) const = default;
};

// A model's KV page tables, one KvPool each: at most one table with window 0 (the layers that keep every cell, of any
// shapes, as groups) and one per distinct window.
using KvLayout = std::vector<KvGeometry>;

enum class PageLocation : uint8_t { Vram, Host };

// Prefill chunks above this width stage one layer's active pages into the elastic VRAM staging buffer instead of
// running decode's per-block CLOCK cache (tier_resolve).
inline constexpr int64_t kKvTierStageMinTokens = 128;

class KvPool {
public:
    // Fixed-size standalone pool (owns a private ChunkPool); for unit tests and standalone callers.
    static Result<KvPool> create(int device, const KvGeometry& geometry, int n_pages);
    // Elastic pool backed by `pool`: reserves VA for `max_pages` and maps `initial_pages`. `pool` must outlive KvPool.
    static Result<KvPool> create(gpu::ChunkPool& pool, const KvGeometry& geometry, int max_pages, int initial_pages);
    // Tiered KV RAM pool: side rows live in elastic VRAM (`pool`), K/V live in lazily-grown mapped pinned host RAM
    // slabs (`KvSlabTable`), and a fixed VRAM block cache of `cache_blocks_per_layer` blocks per layer serves
    // decode/verify. Requires one group, with side rows, and a positive `block_tokens` (the cache is keyed by block).
    // When `shared_host` is non-null (replicated TP), the pool shares that slab table; `is_writer` marks which rank
    // writes into it.
    static Result<KvPool> create_tiered(gpu::ChunkPool& pool, const KvGeometry& geometry, int max_pages,
                                        int initial_pages, int cache_blocks_per_layer,
                                        std::shared_ptr<KvSlabTable> shared_host = nullptr, bool is_writer = true,
                                        uint64_t keep_free_ram_bytes = 0,
                                        size_t target_slab_bytes = KvSlabTable::kTargetSlabBytes);
    // Bytes per page across all layers for `geometry`: everything in VRAM, or (tiered) the VRAM side rows and the
    // pinned host K/V.
    static size_t page_stride_bytes(const KvGeometry& geometry);
    static size_t side_page_stride_bytes(const KvGeometry& geometry);
    static size_t kv_page_stride_bytes(const KvGeometry& geometry);
    // Total host KV bytes across all `tp_size` ranks for `pages` pages (1x when Replicated, tp_size x when Sharded).
    static size_t tier_host_bytes_for(const KvGeometry& geometry, int pages, int tp_size);
    // Whether create_tiered accepts `geometry`.
    static bool tier_capable(const KvGeometry& geometry);
    static size_t tier_vram_bytes_for(const KvGeometry& geometry, int max_pages, int cache_blocks_per_layer);
    KvPool(KvPool&&) noexcept;
    KvPool& operator=(KvPool&&) noexcept;
    ~KvPool();

    const KvGeometry& geometry() const;
    int n_pages() const;              // currently mapped/usable pages
    int max_pages() const;            // VA capacity in pages
    int used_pages() const;           // currently allocated pages
    size_t page_stride_bytes() const; // bytes per page across all layers
    size_t mapped_bytes() const;      // physical bytes mapped in the underlying VirtualBuffer
    size_t mapped_prefill_bytes() const; // physical bytes mapped in the elastic prefill staging buffer

    // Grows or shrinks the mapped prefix within [0, max_pages()]. Shrinking fails without mutating if any page
    // >= n_pages is currently allocated.
    // Shrinking invalidates the dropped pages' VRAM tier cache entries when `stream` is given.
    Status resize(int n_pages, cudaStream_t stream = nullptr);

    // Per-layer base pointers and page strides; the stride is one value for every layer of the pool.
    // K/V slabs use byte pointers and byte strides (format determined by geometry().kv_type):
    //   page p of layer l starts at static_cast<std::byte*>(*_base(l)) + int64_t(p) * *_page_stride_bytes().
    // Side-row slabs are always F16 (uint16_t* with F16-element strides); the base is nullptr for a layer whose group
    // has no such rows (raw-only layers have no pooled base), and the stride is 0 when no group has them. Raw rows
    // hold side_raw_dim values per cell; pooled rows hold side_pool_dim values per block_tokens block.
    // For a k_only_mla group, v_base returns k_base for a VRAM pool and the V page stride equals the K page stride.
    void* k_base(int attn_layer) const;
    int64_t k_page_stride_bytes() const;
    void* v_base(int attn_layer) const;
    int64_t v_page_stride_bytes() const;
    uint16_t* side_raw_base(int attn_layer) const;
    int64_t side_raw_page_stride() const;
    uint16_t* side_pool_base(int attn_layer) const; // nullptr for raw-only groups
    int64_t side_pool_page_stride() const;

    int allocate(); // the lowest free page, -1 when full
    void release(int page);

    // RAM tier (PageLocation::Host): pages in `tier`'s blocks, with ids of their own. Attach once before use.
    // For a replicated tiered pool, pass `shared_kv_tier` on the writer rank so VRAM side rows live in `tier`
    // (lockstep across ranks) while the single copy of host K/V lives in `shared_kv_tier` (no 2x duplication).
    void attach_host(HostTier& tier, HostTier* shared_kv_tier = nullptr);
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
    bool is_replicated() const;
    bool is_host_writer() const;
    int tier_cache_blocks() const;
    size_t prefill_stage_chunks_for(int n_pages, int n_slots = 1) const;
    Status resize_prefill_stage(int n_pages, int n_slots = 1);
    int tier_stage_capacity_pages(int n_slots = 1) const;
    int active_page_limit() const;
    size_t tier_vram_bytes() const;
    size_t tier_host_bytes() const;     // currently pinned host KV bytes in the slab table
    size_t tier_host_max_bytes() const; // worst-case host KV bytes at max_pages
    const void* tier_host_id() const;   // fixed pointer identity of the host slab table (for graph keys)
    const std::shared_ptr<KvSlabTable>& tier_host_table() const;
    kernels::KvHostSlabs tier_host_slabs(int attn_layer) const;
    std::byte* tier_host_page_ptr(int page) const;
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
    // Stages pages [0, n_pages) of `attn_layer` from pinned host K/V into slot `slot` of `n_slots` in the elastic
    // prefill staging buffer (mapped via resize_prefill_stage).
    void tier_stage_layer(int attn_layer, int n_pages, cudaStream_t stream, int slot = 0, int n_slots = 1) const;
    // Drops the VRAM cache entries of `pages` (their host K/V content no longer matches a cached block).
    void invalidate_pages(std::span<const int32_t> pages, cudaStream_t stream) const;

private:
    struct Impl;
    explicit KvPool(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace am
