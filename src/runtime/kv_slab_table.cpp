#include "runtime/kv_slab_table.h"

#include "base/host_memory.h"
#include "base/log.h"
#include "gpu/memory.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>
#include <vector>

namespace am {

struct KvSlabTable::Impl {
    size_t page_stride_bytes = 0;
    int max_pages = 0;
    int pages_per_slab = 1;
    int slab_shift = 0;
    int slab_mask = 0;
    int max_slabs = 0;
    uint64_t keep_free_ram_bytes = 0;
    size_t max_bytes = 0;
    size_t live_slab_bytes = 0;
    gpu::PinnedBuffer ptrs_buf; // fixed-VA mapped-pinned array of `max_slabs` void* entries
    std::vector<gpu::PinnedBuffer> slabs;

    Impl(gpu::PinnedBuffer ptrs) : ptrs_buf(std::move(ptrs)) {}

    size_t bytes_for_slab(int slab_idx) const {
        const int first_page = slab_idx * pages_per_slab;
        const int pages = std::min(pages_per_slab, max_pages - first_page);
        return size_t(pages) * page_stride_bytes;
    }

    int slabs_for_pages(int n_pages) const {
        if (n_pages <= 0)
            return 0;
        return (n_pages + pages_per_slab - 1) / pages_per_slab;
    }

    void** ptr_table() const { return static_cast<void**>(ptrs_buf.host()); }
};

KvSlabTable::KvSlabTable(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
KvSlabTable::~KvSlabTable() = default;

Result<std::shared_ptr<KvSlabTable>> KvSlabTable::create(size_t page_stride_bytes, int max_pages, int initial_pages,
                                                         uint64_t keep_free_ram_bytes, size_t target_slab_bytes) {
    if (page_stride_bytes == 0)
        return make_error("KvSlabTable: page_stride_bytes must be positive");
    if (max_pages <= 0)
        return make_error("KvSlabTable: max_pages ({}) must be positive", max_pages);
    if (initial_pages < 0 || initial_pages > max_pages)
        return make_error("KvSlabTable: initial_pages ({}) out of range [0, {}]", initial_pages, max_pages);
    if (size_t(max_pages) > SIZE_MAX / page_stride_bytes)
        return make_error("KvSlabTable: max_pages ({}) * page_stride_bytes ({}) overflows", max_pages,
                          page_stride_bytes);

    const size_t target = std::max(page_stride_bytes, target_slab_bytes);
    const size_t raw_pages = std::max<size_t>(1, target / page_stride_bytes);
    const size_t cap_pow2 = std::bit_ceil(size_t(max_pages));
    const size_t pps = std::min(cap_pow2, std::bit_ceil(raw_pages));
    const int pages_per_slab = int(pps);
    const int slab_shift = std::countr_zero(pps);
    const int slab_mask = pages_per_slab - 1;
    const int max_slabs = (max_pages + pages_per_slab - 1) / pages_per_slab;

    const size_t ptrs_bytes = std::max<size_t>(256, size_t(max_slabs) * sizeof(void*));
    AM_TRY(gpu::PinnedBuffer ptrs_buf, gpu::PinnedBuffer::create(ptrs_bytes));
    std::memset(ptrs_buf.host(), 0, ptrs_bytes);

    auto impl = std::make_unique<Impl>(std::move(ptrs_buf));
    impl->page_stride_bytes = page_stride_bytes;
    impl->max_pages = max_pages;
    impl->pages_per_slab = pages_per_slab;
    impl->slab_shift = slab_shift;
    impl->slab_mask = slab_mask;
    impl->max_slabs = max_slabs;
    impl->keep_free_ram_bytes = keep_free_ram_bytes;
    impl->max_bytes = size_t(max_pages) * page_stride_bytes + ptrs_bytes;
    impl->slabs.reserve(size_t(max_slabs));

    std::shared_ptr<KvSlabTable> table(new KvSlabTable(std::move(impl)));
    if (initial_pages > 0)
        AM_CHECK(table->ensure_pages(initial_pages));
    return table;
}

Status KvSlabTable::ensure_pages(int n_pages) {
    if (n_pages < 0 || n_pages > impl_->max_pages)
        return make_error("KvSlabTable::ensure_pages({}): out of range [0, {}]", n_pages, impl_->max_pages);
    const int need_slabs = impl_->slabs_for_pages(n_pages);
    const int cur_slabs = int(impl_->slabs.size());
    if (need_slabs <= cur_slabs)
        return {};

    uint64_t add_bytes = 0;
    for (int s = cur_slabs; s < need_slabs; ++s)
        add_bytes += impl_->bytes_for_slab(s);

    if (impl_->keep_free_ram_bytes > 0) {
        AM_TRY(const uint64_t avail, available_ram_bytes());
        if (avail < impl_->keep_free_ram_bytes || add_bytes > avail - impl_->keep_free_ram_bytes) {
            return make_error("KvSlabTable: pinning {:.0f} MiB for {} KV pages would breach the {:.0f} MiB free-RAM "
                              "reserve ({:.0f} MiB available)",
                              double(add_bytes) / double(1ull << 20), n_pages,
                              double(impl_->keep_free_ram_bytes) / double(1ull << 20),
                              double(avail) / double(1ull << 20));
        }
    }

    std::vector<gpu::PinnedBuffer> added;
    added.reserve(size_t(need_slabs - cur_slabs));
    for (int s = cur_slabs; s < need_slabs; ++s) {
        const size_t sb = impl_->bytes_for_slab(s);
        auto buf = gpu::PinnedBuffer::create(sb);
        if (!buf)
            return make_error("KvSlabTable: pinning {:.0f} MiB slab {} failed: {}", double(sb) / double(1ull << 20), s,
                              buf.error().message);
        added.push_back(std::move(buf).value());
    }

    void** table = impl_->ptr_table();
    for (size_t i = 0; i < added.size(); ++i) {
        const int s = cur_slabs + int(i);
        table[s] = added[i].device_ptr();
        impl_->live_slab_bytes += added[i].bytes();
        impl_->slabs.push_back(std::move(added[i]));
    }
    std::atomic_thread_fence(std::memory_order_release);
    return {};
}

void KvSlabTable::shrink_to(int n_pages, int min_slabs) {
    const int cur = int(impl_->slabs.size());
    if (cur == 0)
        return;
    const int keep = std::max(std::clamp(min_slabs, 0, cur), impl_->slabs_for_pages(std::max(0, n_pages)));
    if (keep >= cur)
        return;
    void** table = impl_->ptr_table();
    for (int s = cur - 1; s >= keep; --s) {
        table[s] = nullptr;
        impl_->live_slab_bytes -= impl_->slabs[size_t(s)].bytes();
        impl_->slabs.pop_back();
    }
    std::atomic_thread_fence(std::memory_order_release);
}

int KvSlabTable::max_pages() const {
    return impl_->max_pages;
}

int KvSlabTable::capacity_pages() const {
    return std::min(impl_->max_pages, int(impl_->slabs.size()) * impl_->pages_per_slab);
}

int KvSlabTable::pages_per_slab() const {
    return impl_->pages_per_slab;
}

int KvSlabTable::slab_shift() const {
    return impl_->slab_shift;
}

int KvSlabTable::slab_mask() const {
    return impl_->slab_mask;
}

size_t KvSlabTable::page_stride_bytes() const {
    return impl_->page_stride_bytes;
}

size_t KvSlabTable::slab_bytes() const {
    return size_t(impl_->pages_per_slab) * impl_->page_stride_bytes;
}

size_t KvSlabTable::pinned_bytes() const {
    return impl_->live_slab_bytes + impl_->ptrs_buf.bytes();
}

size_t KvSlabTable::max_bytes() const {
    return impl_->max_bytes;
}

void* const* KvSlabTable::slab_ptrs() const {
    return static_cast<void* const*>(impl_->ptrs_buf.device_ptr());
}

std::byte* KvSlabTable::page_host_ptr(int page) const {
    const int s = page >> impl_->slab_shift;
    if (page < 0 || page >= impl_->max_pages || s >= int(impl_->slabs.size()))
        fatal("KvSlabTable::page_host_ptr: page {} not backed (capacity {})", page, capacity_pages());
    return static_cast<std::byte*>(impl_->slabs[size_t(s)].host()) +
           size_t(page & impl_->slab_mask) * impl_->page_stride_bytes;
}

kernels::KvHostSlabs KvSlabTable::view(int64_t k_off_bytes, int64_t v_off_bytes, bool v_aliases_k) const {
    return {.slab_ptrs = slab_ptrs(),
            .page_stride_bytes = int64_t(impl_->page_stride_bytes),
            .k_off_bytes = k_off_bytes,
            .v_off_bytes = v_off_bytes,
            .slab_shift = impl_->slab_shift,
            .slab_mask = impl_->slab_mask,
            .v_aliases_k = v_aliases_k};
}

} // namespace am
