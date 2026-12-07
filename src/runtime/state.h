#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "gpu/doorbell.h"
#include "gpu/memory.h"
#include "gpu/stream.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace am {

// Paged KV storage for QSA attention layers (all K, V, raw indexer K, and pooled indexer K are F16).
// A page holds `page_tokens` positions of every attention layer, so one page id serves all layers.
// Pages live in VRAM or, moved out by the prefix cache, in the RAM tier, with ids of their own there.
struct KvGeometry {
    int n_attn_layers = 0;
    int page_tokens = 0; // must be positive and a multiple of compress_ratio
    int n_kv_heads = 0;
    int head_dim = 0;
    int idx_dim = 0;
    int compress_ratio = 0;
    size_t bytes_per_token = 0; // informational per-layer estimate (populated by Qwen4Config::kv_geometry)

    bool operator==(const KvGeometry&) const = default;
};

enum class PageLocation : uint8_t { Vram, Host };

// The RAM tier: pinned host memory for KV pages and snapshot slots moved out of VRAM. Blocks of one size
// are pinned on first use, up to a byte budget, and stay pinned (freeing pinned memory can synchronize the device).
// KvPool and StateSlots carve their RAM pages and slots from free blocks. Pinned, not pageable: copies are then
// asynchronous on the stream (has the measurement). It must outlive the pools attached to it.
class HostTier {
public:
    HostTier(uint64_t budget_bytes, size_t block_bytes);
    HostTier(HostTier&&) noexcept;
    HostTier& operator=(HostTier&&) noexcept;
    ~HostTier();

    uint64_t budget_bytes() const;
    size_t block_bytes() const;
    uint64_t pinned_bytes() const; // blocks pinned so far
    uint64_t used_bytes() const;   // blocks holding pages or slots

    // The lowest free block, pinning a new one within the budget; -1 when the budget is used up or pinning fails.
    int acquire();
    void release(int block);
    char* block(int id) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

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
    size_t page_bytes() const;        // total allocated bytes per page per layer (all 4 slabs)
    size_t page_stride_bytes() const; // bytes per page across all attention layers
    size_t mapped_bytes() const;      // physical bytes mapped in the underlying VirtualBuffer

    // Grows or shrinks the mapped prefix within [0, max_pages()]. Shrinking fails without mutating if any page
    // >= n_pages is currently allocated.
    // Shrinking invalidates the dropped pages' VRAM tier cache entries when `stream` is given.
    Status resize(int n_pages, cudaStream_t stream = nullptr);

    // Per-layer base pointers (F16 elements stored as uint16_t) and page strides in F16 elements.
    // Page p of layer l starts at *_base(l) + int64_t(p) * *_page_stride().
    uint16_t* k_base(int attn_layer) const;
    int64_t k_page_stride() const;
    uint16_t* v_base(int attn_layer) const;
    int64_t v_page_stride() const;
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
    size_t tier_vram_bytes() const;
    size_t tier_host_bytes() const;
    const uint16_t* tier_k_vram(int attn_layer) const;
    const uint16_t* tier_v_vram(int attn_layer) const;
    const int32_t* tier_zero_page() const;
    void tier_mirror(int attn_layer, const int32_t* positions, const int32_t* seq_ids, const int32_t* page_table,
                     int64_t page_table_stride, int64_t n_tokens, cudaStream_t stream) const;
    void tier_resolve(int attn_layer, const int32_t* sel_pos, const int32_t* seq_ids, const int32_t* page_table,
                      int64_t page_table_stride, int32_t* sel_pos_cache, int64_t n_tokens, int64_t n_sel_max,
                      cudaStream_t stream) const;
    // Drops the VRAM cache entries of `pages` (their host K/V content no longer matches a cached block).
    void invalidate_pages(std::span<const int32_t> pages, cudaStream_t stream) const;

private:
    struct Impl;
    explicit KvPool(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

// Model-agnostic geometry of a single recurrent-state slot (all buffers are fp32, ARCHITECTURE.md 8).
struct StateLayout {
    int n_gdn_layers = 0;
    int64_t gdn_state_elems = 0; // floats per GDN layer per slot (n_v_heads * head_dim * head_dim)
    int64_t gdn_conv_elems = 0;  // floats per GDN layer per slot ((d_conv - 1) * conv_dim)
    int n_ple_layers = 0;
    int64_t ple_conv_elems = 0; // floats per PLE layer per slot ((ple_d_conv - 1) * ple_conv_dim)

    bool operator==(const StateLayout&) const = default;
};

// Stashed per-token states for non-mutating speculative verify of up to max_seqs x max_width tokens.
// Uses the same per-entry layout as StateSlots so StateSlots::commit() is a single device copy.
class VerifyScratch {
public:
    static Result<VerifyScratch> create(int device, const StateLayout& layout, int max_seqs, int max_width);
    VerifyScratch(VerifyScratch&&) noexcept;
    VerifyScratch& operator=(VerifyScratch&&) noexcept;
    ~VerifyScratch();

    const StateLayout& layout() const;
    int max_seqs() const;
    int max_width() const;
    int64_t entry_stride() const; // floats between consecutive (seq, w) entries

    // Per-layer base pointers; entry (seq, w) is at base(l) + (seq * max_width + w) * entry_stride().
    float* gdn_state_base(int gdn_layer) const;
    float* gdn_conv_base(int gdn_layer) const;
    float* ple_conv_base(int ple_layer) const;
    const float* raw_base() const;

private:
    struct Impl;
    explicit VerifyScratch(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

// Recurrent state pool per sequence in VRAM: GDN recurrent states, GDN conv histories, and
// PLE conv histories across all layers. A slot is a sequence's state; a snapshot is a saved copy of one.
class StateSlots {
public:
    // Fixed-size standalone pool (owns a private ChunkPool).
    static Result<StateSlots> create(int device, const StateLayout& layout, int n_slots);
    // Elastic pool backed by `pool`: reserves VA for `max_slots` and maps `initial_slots`. `pool` must outlive it.
    static Result<StateSlots> create(gpu::ChunkPool& pool, const StateLayout& layout, int max_slots, int initial_slots);
    StateSlots(StateSlots&&) noexcept;
    StateSlots& operator=(StateSlots&&) noexcept;
    ~StateSlots();

    const StateLayout& layout() const;
    int n_slots() const;
    int max_slots() const;
    int used_slots() const;
    size_t bytes_per_slot() const;
    size_t mapped_bytes() const;

    // Grows or shrinks the mapped prefix within [0, max_slots()]. Shrinking fails without mutating if any slot
    // >= n_slots is currently allocated.
    Status resize(int n_slots);

    int allocate(); // the lowest free slot, -1 when full
    void release(int slot);

    // Typed per-layer base pointers; slot s is at base(l) + s * *_slot_stride().
    float* gdn_state_base(int gdn_layer) const;
    int64_t gdn_state_slot_stride() const;
    float* gdn_conv_base(int gdn_layer) const;
    int64_t gdn_conv_slot_stride() const;
    float* ple_conv_base(int ple_layer) const;
    int64_t ple_conv_slot_stride() const;

    void reset(int slot, const gpu::Stream& stream) const;
    void copy(int dst_slot, int src_slot, const gpu::Stream& stream) const;

    // RAM tier (as KvPool's): slots in `tier`'s blocks, with ids of their own.
    void attach_host(HostTier& tier);
    int allocate_host(); // -1 when the tier is full
    void release_host(int host_slot);
    int used_host_slots() const;
    void copy_to_host(int slot, int host_slot, const gpu::Stream& stream) const;
    void copy_to_vram(int host_slot, int slot, const gpu::Stream& stream) const;

    // On-device commit: for each seq in [0, n_seqs), when L = n_accepted_dev[seq] > 0, copies the
    // (L - 1)-th stashed entry from `scratch` into slot_ids_dev[seq] for all GDN states, GDN conv
    // histories, and PLE conv histories. No-op when L == 0. CUDA-graph capturable.
    void commit(const int32_t* slot_ids_dev, const int32_t* n_accepted_dev, int n_seqs, int max_width,
                const VerifyScratch& scratch, const gpu::Stream& stream) const;

private:
    struct Impl;
    explicit StateSlots(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

// Reads rows of a large GGUF tensor that stays on disk (the PLE table) into pinned memory.
class RowStore {
public:
    static Result<RowStore> open(const TensorInfo& tensor, const std::string& path, int io_threads);
    RowStore(RowStore&&) noexcept;
    RowStore& operator=(RowStore&&) noexcept;
    ~RowStore();

    uint64_t row_bytes() const;
    int64_t n_rows() const;
    // Blocking gather of rows[i] into dst + i * row_bytes().
    Status gather(std::span<const int64_t> rows, void* dst) const;
    // Asynchronous gather on the I/O worker pool (at most one in flight at a time). Validates `rows` and `dst`
    // upfront; returns immediately while workers read into `dst`. When all reads finish (or fail), rings
    // `doorbell->cpu_ring(ring_value)` if `doorbell != nullptr` so a waiting GPU stream never hangs.
    Status start_async(std::vector<int64_t> rows, void* dst, const gpu::Doorbell* doorbell = nullptr,
                       uint64_t ring_value = 0) const;
    // Waits up to `timeout` for the in-flight async gather (no-op if none). On timeout (watchdog), rings `doorbell`
    // if set so the GPU stream unblocks, logs an error, and returns an error Status.
    Status wait_async(std::chrono::milliseconds timeout = std::chrono::seconds(10)) const;
    // Injects a fixed sleep on async I/O workers before pread, for deterministic watchdog tests.
    void set_io_delay_for_test(std::chrono::milliseconds delay) const;

private:
    struct Impl;
    explicit RowStore(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace am
