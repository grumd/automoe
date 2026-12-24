#pragma once

#include "base/result.h"
#include "kernels/kv_tier.h"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace am {

// Lazily-grown mapped-pinned host RAM backing for tiered KV pages, sharable across TP ranks
// (cudaHostAllocMapped | cudaHostAllocPortable). Slabs hold a fixed power-of-2 page count (~256 MiB); `slab_ptrs()`
// lives at a fixed mapped-pinned VA for the table's lifetime so captured CUDA graphs stay valid across growth.
class KvSlabTable {
public:
    static constexpr size_t kTargetSlabBytes = size_t(256) << 20;

    static Result<std::shared_ptr<KvSlabTable>> create(size_t page_stride_bytes, int max_pages, int initial_pages,
                                                       uint64_t keep_free_ram_bytes = 0,
                                                       size_t target_slab_bytes = kTargetSlabBytes);
    ~KvSlabTable();
    KvSlabTable(const KvSlabTable&) = delete;
    KvSlabTable& operator=(const KvSlabTable&) = delete;

    // Ensures slabs covering [0, n_pages) are pinned, checking live available host RAM against keep_free_ram_bytes.
    // Fails without mutating existing slabs when host RAM is insufficient or pinning fails.
    Status ensure_pages(int n_pages);
    // Releases trailing slabs strictly past [0, n_pages), keeping at least `min_slabs` slabs (default 1 when
    // previously allocated). Caller must ensure all GPU streams on every rank using this table are synchronized.
    void shrink_to(int n_pages, int min_slabs = 1);

    int max_pages() const;
    int capacity_pages() const;     // pages backed by currently pinned slabs (<= max_pages)
    int pages_per_slab() const;     // power of 2
    int slab_shift() const;
    int slab_mask() const;
    size_t page_stride_bytes() const;
    size_t slab_bytes() const;      // nominal full slab size in bytes
    size_t pinned_bytes() const;    // currently pinned host RAM across live slabs + pointer table
    size_t max_bytes() const;       // worst-case pinned host RAM at max_pages
    void* const* slab_ptrs() const; // fixed-VA mapped-pinned pointer array (max_slabs entries)
    std::byte* page_host_ptr(int page) const;
    kernels::KvHostSlabs view(int64_t k_off_bytes, int64_t v_off_bytes, bool v_aliases_k = false) const;

private:
    struct Impl;
    explicit KvSlabTable(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace am
