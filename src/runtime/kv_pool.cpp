#include "runtime/kv_pool.h"

#include "base/log.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "kernels/arch/qsa.h"
#include "runtime/pool_internal.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

namespace am {

using runtime_detail::checked_add_i64;
using runtime_detail::checked_align_bytes;
using runtime_detail::checked_mul_i64;
using runtime_detail::copy_units;
using runtime_detail::create_private_pool;
using runtime_detail::HostUnits;
using runtime_detail::pop_free;
using runtime_detail::push_free;

namespace {

// Page-major layout: page p holds all n_attn_layers contiguously in [p * page_stride_bytes, (p + 1) * page_stride_bytes),
// so growing or shrinking maps/unmaps pages at the tail while keeping every layer base pointer and stride fixed.
struct KvOffsets {
    bool tiered = false;
    int64_t v_off_bytes = 0;         // byte offset from layer start to V within a page
    int64_t idx_raw_off_bytes = 0;   // byte offset from layer start to raw indexer K within a page
    int64_t idx_pool_off_bytes = 0;  // byte offset from layer start to pooled indexer K within a page
    int64_t layer_stride_bytes = 0;  // bytes per page of one layer in VRAM buf (all 4 slabs, or idx-only if tiered)
    size_t page_bytes = 0;           // bytes per page per layer in VRAM buf
    size_t page_stride_bytes = 0;    // bytes per page across all attention layers in VRAM buf
    size_t max_bytes = 0;            // total VA bytes in VRAM buf for max_pages
    // Tiered mode only: K/V layout in pinned host buffer.
    int64_t kv_layer_stride_bytes = 0;
    size_t kv_page_stride_bytes = 0;
    size_t kv_max_bytes = 0;
};

Result<KvOffsets> compute_kv_offsets(const KvGeometry& g, int max_pages, bool tiered = false) {
    if (max_pages <= 0)
        return make_error("KvPool: max_pages ({}) must be positive", max_pages);
    if (g.n_attn_layers <= 0 || g.page_tokens <= 0 || g.n_kv_heads <= 0 || g.head_dim <= 0)
        return make_error("KvPool: geometry dimensions must all be positive");
    if (g.kv_type != KvType::F16 && g.kv_type != KvType::Q8_0)
        return make_error("KvPool: unsupported kv_type ({})", int(g.kv_type));
    if (g.kv_type == KvType::Q8_0 && g.head_dim % kKvQ8GroupSize != 0)
        return make_error("KvPool: Q8_0 requires head_dim ({}) to be a multiple of {}", g.head_dim, kKvQ8GroupSize);
    if (g.idx_dim < 0 || g.compress_ratio < 0)
        return make_error("KvPool: idx_dim ({}) and compress_ratio ({}) must be non-negative", g.idx_dim,
                          g.compress_ratio);
    if (g.has_indexer()) {
        if (g.compress_ratio <= 0)
            return make_error("KvPool: compress_ratio ({}) must be positive when idx_dim > 0", g.compress_ratio);
        if (g.page_tokens % g.compress_ratio != 0)
            return make_error("KvPool: page_tokens ({}) must be a multiple of compress_ratio ({})", g.page_tokens,
                              g.compress_ratio);
    } else {
        if (g.compress_ratio != 0)
            return make_error("KvPool: compress_ratio ({}) must be 0 when idx_dim is 0", g.compress_ratio);
        if (tiered)
            return make_error("KvPool: tiered KV mode requires indexer (idx_dim > 0)");
    }

    KvOffsets o{};
    o.tiered = tiered;
    const int64_t blocks_per_page = g.has_indexer() ? int64_t(g.page_tokens / g.compress_ratio) : 0;
    const int64_t row_b = int64_t(kv_row_bytes(g.kv_type, g.head_dim));
    int64_t kv_tok_bytes = 0;
    int64_t kv_page_raw = 0;
    int64_t idx_raw_elems = 0;
    int64_t idx_pool_elems = 0;
    int64_t idx_raw_page_raw = 0;
    int64_t idx_pool_page_raw = 0;
    int64_t k_bytes = 0;
    int64_t v_bytes = 0;
    int64_t idx_raw_bytes = 0;
    int64_t idx_pool_bytes = 0;
    int64_t page_stride_i64 = 0;
    int64_t total_bytes_i64 = 0;

    if (!checked_mul_i64(int64_t(g.n_kv_heads), row_b, kv_tok_bytes) ||
        !checked_mul_i64(int64_t(g.page_tokens), kv_tok_bytes, kv_page_raw) ||
        !checked_mul_i64(int64_t(g.page_tokens), int64_t(g.idx_dim), idx_raw_elems) ||
        !checked_mul_i64(blocks_per_page, int64_t(g.idx_dim), idx_pool_elems) ||
        !checked_mul_i64(idx_raw_elems, int64_t(sizeof(uint16_t)), idx_raw_page_raw) ||
        !checked_mul_i64(idx_pool_elems, int64_t(sizeof(uint16_t)), idx_pool_page_raw) ||
        !checked_align_bytes(kv_page_raw, k_bytes) || !checked_align_bytes(kv_page_raw, v_bytes) ||
        !checked_align_bytes(idx_raw_page_raw, idx_raw_bytes) ||
        !checked_align_bytes(idx_pool_page_raw, idx_pool_bytes)) {
        return make_error("KvPool: allocation size overflow");
    }
    o.v_off_bytes = k_bytes;
    if (tiered) {
        int64_t kv_page_stride_i64 = 0;
        int64_t kv_total_i64 = 0;
        o.idx_raw_off_bytes = 0;
        o.idx_pool_off_bytes = idx_raw_bytes;
        if (!checked_add_i64(idx_raw_bytes, idx_pool_bytes, o.layer_stride_bytes) ||
            !checked_mul_i64(int64_t(g.n_attn_layers), o.layer_stride_bytes, page_stride_i64) ||
            !checked_mul_i64(int64_t(max_pages), page_stride_i64, total_bytes_i64) ||
            !checked_add_i64(k_bytes, v_bytes, o.kv_layer_stride_bytes) ||
            !checked_mul_i64(int64_t(g.n_attn_layers), o.kv_layer_stride_bytes, kv_page_stride_i64) ||
            !checked_mul_i64(int64_t(max_pages), kv_page_stride_i64, kv_total_i64)) {
            return make_error("KvPool: allocation size overflow");
        }
        o.page_bytes = size_t(o.layer_stride_bytes);
        o.page_stride_bytes = size_t(page_stride_i64);
        o.max_bytes = size_t(total_bytes_i64);
        o.kv_page_stride_bytes = size_t(kv_page_stride_i64);
        o.kv_max_bytes = size_t(kv_total_i64);
    } else if (g.has_indexer()) {
        if (!checked_add_i64(k_bytes, v_bytes, o.idx_raw_off_bytes) ||
            !checked_add_i64(o.idx_raw_off_bytes, idx_raw_bytes, o.idx_pool_off_bytes) ||
            !checked_add_i64(o.idx_pool_off_bytes, idx_pool_bytes, o.layer_stride_bytes) ||
            !checked_mul_i64(int64_t(g.n_attn_layers), o.layer_stride_bytes, page_stride_i64) ||
            !checked_mul_i64(int64_t(max_pages), page_stride_i64, total_bytes_i64)) {
            return make_error("KvPool: allocation size overflow");
        }
        o.page_bytes = size_t(o.layer_stride_bytes);
        o.page_stride_bytes = size_t(page_stride_i64);
        o.max_bytes = size_t(total_bytes_i64);
    } else {
        if (!checked_add_i64(k_bytes, v_bytes, o.layer_stride_bytes) ||
            !checked_mul_i64(int64_t(g.n_attn_layers), o.layer_stride_bytes, page_stride_i64) ||
            !checked_mul_i64(int64_t(max_pages), page_stride_i64, total_bytes_i64)) {
            return make_error("KvPool: allocation size overflow");
        }
        o.page_bytes = size_t(o.layer_stride_bytes);
        o.page_stride_bytes = size_t(page_stride_i64);
        o.max_bytes = size_t(total_bytes_i64);
    }
    return o;
}

// Layout of tier_vram: all layers' K/V slabs sit contiguously at [0, kv_slab_bytes) so large prefill steps can
// reuse that region to stage one full attention layer's active pages without touching the metadata that follows.
struct TierCacheLayout {
    size_t v_vram_off = 0;       // offset from layer's k_vram to layer's v_vram
    size_t kv_layer_bytes = 0;   // bytes per layer in the KV data slab (k_vram + v_vram)
    size_t kv_slab_bytes = 0;    // total contiguous KV data slab across all attention layers
    size_t meta_base_off = 0;    // start of per-layer metadata slabs
    size_t b2s_off = 0;          // relative to layer's metadata base
    size_t slot_block_off = 0;
    size_t ff_reset_bytes = 0;   // [b2s_off, b2s_off + ff_reset_bytes) resets to 0xFF (-1)
    size_t slot_stamp_off = 0;
    size_t slot_ref_off = 0;
    size_t ctl_off = 0;
    size_t zero_reset_bytes = 0; // [slot_stamp_off, slot_stamp_off + zero_reset_bytes) resets to 0
    size_t miss_block_off = 0;
    size_t miss_slot_off = 0;
    size_t meta_layer_bytes = 0;
    size_t zero_page_off = 0;
    size_t total_bytes = 0;
    int64_t total_blocks = 0;
};

TierCacheLayout compute_tier_layout(const KvGeometry& g, int max_pages, int cache_blocks) {
    auto align256 = [](size_t n) { return (n + 255) / 256 * 256; };
    TierCacheLayout l{};
    l.total_blocks = int64_t(max_pages) * int64_t(g.page_tokens / g.compress_ratio);
    const size_t kv_bytes = align256(size_t(cache_blocks) * size_t(g.compress_ratio) * size_t(g.n_kv_heads) *
                                     kv_row_bytes(g.kv_type, g.head_dim));
    const size_t b2s_bytes = align256(size_t(l.total_blocks) * sizeof(int32_t));
    const size_t slot_bytes = align256(size_t(cache_blocks) * sizeof(int32_t));
    const size_t ctl_bytes = align256(4 * sizeof(int32_t));

    l.v_vram_off = kv_bytes;
    l.kv_layer_bytes = 2 * kv_bytes;
    l.kv_slab_bytes = size_t(g.n_attn_layers) * l.kv_layer_bytes;
    l.meta_base_off = l.kv_slab_bytes;

    size_t off = 0;
    l.b2s_off = off;
    off += b2s_bytes;
    l.slot_block_off = off;
    off += slot_bytes;
    l.ff_reset_bytes = off - l.b2s_off;
    l.slot_stamp_off = off;
    off += slot_bytes;
    l.slot_ref_off = off;
    off += slot_bytes;
    l.ctl_off = off;
    off += ctl_bytes;
    l.zero_reset_bytes = off - l.slot_stamp_off;
    l.miss_block_off = off;
    off += slot_bytes;
    l.miss_slot_off = off;
    off += slot_bytes;
    l.meta_layer_bytes = off;

    l.zero_page_off = l.meta_base_off + size_t(g.n_attn_layers) * l.meta_layer_bytes;
    l.total_bytes = l.zero_page_off + align256(sizeof(int32_t));
    return l;
}

} // namespace


struct KvPool::Impl {
    KvGeometry geometry{};
    KvOffsets off{};
    int max_pages = 0;
    int n_pages = 0;
    int used_pages = 0;
    // Declaration order matters: buf must be destroyed (unmapping chunks) before owned_pool.
    std::optional<gpu::ChunkPool> owned_pool;
    gpu::VirtualBuffer buf;
    std::vector<int> free_list;
    std::vector<uint8_t> in_use;
    HostUnits host;
    // Tiered KV RAM mode.
    std::optional<gpu::PinnedBuffer> kv_host;
    std::optional<gpu::DeviceBuffer> tier_vram;
    TierCacheLayout tier_layout{};
    int tier_cache_blocks = 0;

    Impl(KvGeometry g, KvOffsets o, int max_p, int init_p, std::optional<gpu::ChunkPool> own, gpu::VirtualBuffer b)
        : geometry(g), off(o), max_pages(max_p), n_pages(init_p), owned_pool(std::move(own)), buf(std::move(b)),
          in_use(size_t(max_p), 0) {
        free_list.reserve(size_t(max_p));
        for (int p = 0; p < init_p; ++p)
            free_list.push_back(p);
        std::ranges::make_heap(free_list, std::greater<>());
    }

    void check_layer(int layer, const char* what) const {
        if (layer < 0 || layer >= geometry.n_attn_layers)
            fatal("KvPool::{}: layer {} out of range [0, {})", what, layer, geometry.n_attn_layers);
    }

    void check_page(int page, const char* what) const {
        if (page < 0 || page >= n_pages)
            fatal("KvPool::{}: page {} out of range [0, {})", what, page, n_pages);
    }

    std::byte* layer_ptr(int layer) const {
        return static_cast<std::byte*>(buf.data()) + int64_t(layer) * off.layer_stride_bytes;
    }

    std::byte* host_kv_layer_ptr(int layer) const {
        return static_cast<std::byte*>(kv_host->device_ptr()) + int64_t(layer) * off.kv_layer_stride_bytes;
    }

    std::byte* tier_kv_base(int layer) const {
        return static_cast<std::byte*>(tier_vram->data()) + size_t(layer) * tier_layout.kv_layer_bytes;
    }

    std::byte* tier_meta_base(int layer) const {
        return static_cast<std::byte*>(tier_vram->data()) + tier_layout.meta_base_off +
               size_t(layer) * tier_layout.meta_layer_bytes;
    }

    size_t tier_stage_slot_bytes(int n_slots) const {
        if (n_slots <= 1)
            return tier_layout.kv_slab_bytes;
        return (tier_layout.kv_slab_bytes / size_t(n_slots)) & ~size_t(255);
    }

    std::byte* tier_stage_base(int slot, int n_slots) const {
        if (n_slots < 1 || slot < 0 || slot >= n_slots)
            fatal("KvPool: invalid tier stage slot {}/{}", slot, n_slots);
        return static_cast<std::byte*>(tier_vram->data()) + size_t(slot) * tier_stage_slot_bytes(n_slots);
    }
};

KvPool::KvPool(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
KvPool::KvPool(KvPool&&) noexcept = default;
KvPool& KvPool::operator=(KvPool&&) noexcept = default;
KvPool::~KvPool() = default;

Result<KvPool> KvPool::create(gpu::ChunkPool& pool, const KvGeometry& geometry, int max_pages, int initial_pages) {
    if (initial_pages < 0 || initial_pages > max_pages)
        return make_error("KvPool: initial_pages ({}) out of range [0, {}]", initial_pages, max_pages);
    AM_TRY(const KvOffsets off, compute_kv_offsets(geometry, max_pages));
    AM_TRY(auto buf, gpu::VirtualBuffer::reserve(pool, off.max_bytes, {pool.device()}));
    if (initial_pages > 0)
        AM_CHECK(buf.resize(size_t(initial_pages) * off.page_stride_bytes));
    return KvPool(std::make_unique<Impl>(geometry, off, max_pages, initial_pages, std::nullopt, std::move(buf)));
}

Result<KvPool> KvPool::create_tiered(gpu::ChunkPool& pool, const KvGeometry& geometry, int max_pages, int initial_pages,
                                     int cache_blocks_per_layer) {
    if (initial_pages < 0 || initial_pages > max_pages)
        return make_error("KvPool: initial_pages ({}) out of range [0, {}]", initial_pages, max_pages);
    if (cache_blocks_per_layer < 1)
        return make_error("KvPool: cache_blocks_per_layer ({}) must be positive", cache_blocks_per_layer);
    AM_TRY(const KvOffsets off, compute_kv_offsets(geometry, max_pages, /*tiered=*/true));
    AM_TRY(auto buf, gpu::VirtualBuffer::reserve(pool, off.max_bytes, {pool.device()}));
    if (initial_pages > 0)
        AM_CHECK(buf.resize(size_t(initial_pages) * off.page_stride_bytes));
    AM_TRY(gpu::PinnedBuffer kv_host, gpu::PinnedBuffer::create(off.kv_max_bytes));
    const TierCacheLayout tl = compute_tier_layout(geometry, max_pages, cache_blocks_per_layer);
    AM_TRY(gpu::DeviceBuffer tier_vram, gpu::DeviceBuffer::create(pool.device(), tl.total_bytes));

    // Initialize cache metadata: block_to_slot and slot_block to -1; slot_stamp, slot_ref, ctl, zero_page to 0.
    AM_TRY(gpu::Stream init_stream, gpu::Stream::create(pool.device()));
    gpu::set_device(pool.device());
    gpu::memset_async(tier_vram.data(), 0, tl.total_bytes, init_stream);
    auto* meta_base = static_cast<std::byte*>(tier_vram.data()) + tl.meta_base_off;
    for (int l = 0; l < geometry.n_attn_layers; ++l) {
        std::byte* mb = meta_base + size_t(l) * tl.meta_layer_bytes;
        gpu::memset_async(mb + tl.b2s_off, 0xFF, tl.ff_reset_bytes, init_stream);
    }
    init_stream.sync();

    auto impl = std::make_unique<Impl>(geometry, off, max_pages, initial_pages, std::nullopt, std::move(buf));
    impl->kv_host.emplace(std::move(kv_host));
    impl->tier_vram.emplace(std::move(tier_vram));
    impl->tier_layout = tl;
    impl->tier_cache_blocks = cache_blocks_per_layer;
    KvPool out(std::move(impl));
    // Warm the tier kernels once so CUDA allocates any per-kernel launch state at startup, not on the first request.
    if (initial_pages > 0) {
        const int32_t* z = out.tier_zero_page();
        std::byte* mb0 = out.impl_->tier_meta_base(0);
        out.tier_resolve(0, z, nullptr, z, 1, reinterpret_cast<int32_t*>(mb0 + tl.miss_slot_off), 1, 1,
                         init_stream.get());
        if (out.tier_stage_capacity_pages() > 0)
            out.tier_stage_layer(0, 1, init_stream.get());
        out.tier_reset_cache(init_stream.get());
        init_stream.sync();
    }
    return out;
}

Result<KvPool> KvPool::create(int device, const KvGeometry& geometry, int n_pages) {
    AM_TRY(const KvOffsets off, compute_kv_offsets(geometry, n_pages));
    AM_TRY(auto own, create_private_pool(device, off.max_bytes));
    AM_TRY(auto buf, gpu::VirtualBuffer::reserve(own, off.max_bytes, {device}));
    AM_CHECK(buf.resize(off.max_bytes));
    return KvPool(std::make_unique<Impl>(geometry, off, n_pages, n_pages, std::move(own), std::move(buf)));
}

const KvGeometry& KvPool::geometry() const {
    return impl_->geometry;
}

int KvPool::n_pages() const {
    return impl_->n_pages;
}

int KvPool::max_pages() const {
    return impl_->max_pages;
}

int KvPool::used_pages() const {
    return impl_->used_pages;
}

size_t KvPool::page_bytes() const {
    return impl_->off.page_bytes;
}

size_t KvPool::page_stride_bytes(const KvGeometry& geometry) {
    const Result<KvOffsets> off = compute_kv_offsets(geometry, 1, /*tiered=*/false);
    return off ? off.value().page_stride_bytes : 0;
}

size_t KvPool::idx_page_stride_bytes(const KvGeometry& geometry) {
    const Result<KvOffsets> off = compute_kv_offsets(geometry, 1, /*tiered=*/true);
    return off ? off.value().page_stride_bytes : 0;
}

size_t KvPool::kv_page_stride_bytes(const KvGeometry& geometry) {
    const Result<KvOffsets> off = compute_kv_offsets(geometry, 1, /*tiered=*/true);
    return off ? off.value().kv_page_stride_bytes : 0;
}

size_t KvPool::tier_vram_bytes_for(const KvGeometry& geometry, int max_pages, int cache_blocks_per_layer) {
    if (max_pages <= 0 || cache_blocks_per_layer <= 0 || !geometry.has_indexer() || geometry.compress_ratio <= 0)
        return 0;
    return compute_tier_layout(geometry, max_pages, cache_blocks_per_layer).total_bytes;
}

size_t KvPool::page_stride_bytes() const {
    return impl_->off.page_stride_bytes;
}

size_t KvPool::mapped_bytes() const {
    return impl_->buf.mapped_bytes();
}

Status KvPool::resize(int n_pages, cudaStream_t stream) {
    if (n_pages < 0 || n_pages > impl_->max_pages)
        return make_error("KvPool::resize({}): out of range [0, {}]", n_pages, impl_->max_pages);
    if (n_pages == impl_->n_pages)
        return {};
    if (n_pages > impl_->n_pages) {
        AM_CHECK(impl_->buf.resize(size_t(n_pages) * impl_->off.page_stride_bytes));
        for (int p = impl_->n_pages; p < n_pages; ++p)
            impl_->free_list.push_back(p);
        std::ranges::make_heap(impl_->free_list, std::greater<>());
        impl_->n_pages = n_pages;
        return {};
    }
    for (int p = n_pages; p < impl_->n_pages; ++p) {
        if (impl_->in_use[size_t(p)])
            return make_error("KvPool::resize({}): page {} is still in use", n_pages, p);
    }
    if (impl_->off.tiered && stream != nullptr) {
        std::vector<int32_t> dropped;
        for (int p = n_pages; p < impl_->n_pages; ++p)
            dropped.push_back(int32_t(p));
        invalidate_pages(dropped, stream);
    }
    AM_CHECK(impl_->buf.resize(size_t(n_pages) * impl_->off.page_stride_bytes));
    std::erase_if(impl_->free_list, [n_pages](int p) { return p >= n_pages; });
    std::ranges::make_heap(impl_->free_list, std::greater<>());
    impl_->n_pages = n_pages;
    return {};
}

void* KvPool::k_base(int attn_layer) const {
    impl_->check_layer(attn_layer, "k_base");
    return impl_->off.tiered ? impl_->host_kv_layer_ptr(attn_layer) : impl_->layer_ptr(attn_layer);
}

int64_t KvPool::k_page_stride_bytes() const {
    return int64_t(impl_->off.tiered ? impl_->off.kv_page_stride_bytes : impl_->off.page_stride_bytes);
}

void* KvPool::v_base(int attn_layer) const {
    impl_->check_layer(attn_layer, "v_base");
    return (impl_->off.tiered ? impl_->host_kv_layer_ptr(attn_layer) : impl_->layer_ptr(attn_layer)) +
           impl_->off.v_off_bytes;
}

int64_t KvPool::v_page_stride_bytes() const {
    return int64_t(impl_->off.tiered ? impl_->off.kv_page_stride_bytes : impl_->off.page_stride_bytes);
}

uint16_t* KvPool::idx_raw_base(int attn_layer) const {
    impl_->check_layer(attn_layer, "idx_raw_base");
    if (!impl_->geometry.has_indexer())
        return nullptr;
    return reinterpret_cast<uint16_t*>(impl_->layer_ptr(attn_layer) + impl_->off.idx_raw_off_bytes);
}

int64_t KvPool::idx_raw_page_stride() const {
    return impl_->geometry.has_indexer() ? int64_t(impl_->off.page_stride_bytes / sizeof(uint16_t)) : 0;
}

uint16_t* KvPool::idx_pool_base(int attn_layer) const {
    impl_->check_layer(attn_layer, "idx_pool_base");
    if (!impl_->geometry.has_indexer())
        return nullptr;
    return reinterpret_cast<uint16_t*>(impl_->layer_ptr(attn_layer) + impl_->off.idx_pool_off_bytes);
}

int64_t KvPool::idx_pool_page_stride() const {
    return impl_->geometry.has_indexer() ? int64_t(impl_->off.page_stride_bytes / sizeof(uint16_t)) : 0;
}

int KvPool::allocate() {
    if (impl_->free_list.empty())
        return -1;
    const int page = pop_free(impl_->free_list);
    impl_->in_use[size_t(page)] = 1;
    ++impl_->used_pages;
    return page;
}

void KvPool::release(int page) {
    impl_->check_page(page, "release");
    if (!impl_->in_use[size_t(page)])
        fatal("KvPool::release: page {} is not allocated", page);
    impl_->in_use[size_t(page)] = 0;
    --impl_->used_pages;
    push_free(impl_->free_list, page);
}

void KvPool::attach_host(HostTier& tier) {
    const size_t unit =
        impl_->off.tiered ? (impl_->off.page_stride_bytes + impl_->off.kv_page_stride_bytes) : impl_->off.page_stride_bytes;
    impl_->host.attach(tier, unit, "KvPool");
}

int KvPool::allocate_host() {
    return impl_->host.allocate("KvPool");
}

void KvPool::release_host(int host_page) {
    impl_->host.release(host_page, "KvPool");
}

int KvPool::used_host_pages() const {
    return impl_->host.n_used;
}

void KvPool::copy_to_host(std::span<const int32_t> pages, std::span<const int32_t> host_pages,
                          const gpu::Stream& stream) const {
    for (int32_t p : pages)
        impl_->check_page(p, "copy_to_host");
    if (!impl_->off.tiered) {
        copy_units(impl_->host, static_cast<char*>(impl_->buf.data()), pages, host_pages, true, stream,
                   "KvPool::copy_to_host");
        return;
    }
    const size_t idx_b = impl_->off.page_stride_bytes;
    const size_t kv_b = impl_->off.kv_page_stride_bytes;
    auto* vram_idx = static_cast<char*>(impl_->buf.data());
    auto* pinned_kv = static_cast<char*>(impl_->kv_host->host());
    for (size_t i = 0; i < pages.size(); ++i) {
        char* h = impl_->host.ptr(host_pages[i], "KvPool::copy_to_host");
        gpu::copy_async(h, vram_idx + size_t(pages[i]) * idx_b, idx_b, stream);
        gpu::copy_async(h + idx_b, pinned_kv + size_t(pages[i]) * kv_b, kv_b, stream);
    }
}

void KvPool::copy_to_vram(std::span<const int32_t> host_pages, std::span<const int32_t> pages,
                          const gpu::Stream& stream) const {
    for (int32_t p : pages)
        impl_->check_page(p, "copy_to_vram");
    if (!impl_->off.tiered) {
        copy_units(impl_->host, static_cast<char*>(impl_->buf.data()), pages, host_pages, false, stream,
                   "KvPool::copy_to_vram");
        return;
    }
    const size_t idx_b = impl_->off.page_stride_bytes;
    const size_t kv_b = impl_->off.kv_page_stride_bytes;
    auto* vram_idx = static_cast<char*>(impl_->buf.data());
    auto* pinned_kv = static_cast<char*>(impl_->kv_host->host());
    for (size_t i = 0; i < pages.size(); ++i) {
        const char* h = impl_->host.ptr(host_pages[i], "KvPool::copy_to_vram");
        gpu::copy_async(vram_idx + size_t(pages[i]) * idx_b, h, idx_b, stream);
        gpu::copy_async(pinned_kv + size_t(pages[i]) * kv_b, h + idx_b, kv_b, stream);
    }
    // Drop the restored pages' block cache entries so they are fetched fresh from host K/V.
    invalidate_pages(pages, stream.get());
}

void KvPool::invalidate_pages(std::span<const int32_t> pages, cudaStream_t stream) const {
    if (!impl_->off.tiered || pages.empty())
        return;
    const TierCacheLayout& tl = impl_->tier_layout;
    const int64_t blocks_per_page = impl_->geometry.page_tokens / impl_->geometry.compress_ratio;
    for (int l = 0; l < impl_->geometry.n_attn_layers; ++l) {
        std::byte* mb = impl_->tier_meta_base(l);
        for (int32_t page : pages)
            kernels::qsa_kv_tier_invalidate_page(page, blocks_per_page,
                                                 reinterpret_cast<int32_t*>(mb + tl.b2s_off),
                                                 reinterpret_cast<int32_t*>(mb + tl.slot_block_off), stream);
    }
}

bool KvPool::is_tiered() const {
    return impl_->off.tiered;
}

int KvPool::tier_cache_blocks() const {
    return impl_->tier_cache_blocks;
}

int KvPool::tier_stage_capacity_pages(int n_slots) const {
    if (!impl_->off.tiered || impl_->off.kv_layer_stride_bytes <= 0 || n_slots < 1)
        return 0;
    return int(impl_->tier_stage_slot_bytes(n_slots) / size_t(impl_->off.kv_layer_stride_bytes));
}

int KvPool::active_page_limit() const {
    for (int p = impl_->n_pages - 1; p >= 0; --p) {
        if (impl_->in_use[size_t(p)])
            return p + 1;
    }
    return 0;
}

size_t KvPool::tier_vram_bytes() const {
    return impl_->tier_vram ? impl_->tier_vram->bytes() : 0;
}

size_t KvPool::tier_host_bytes() const {
    return impl_->kv_host ? impl_->kv_host->bytes() : 0;
}

const int32_t* KvPool::tier_block_to_slot(int attn_layer) const {
    impl_->check_layer(attn_layer, "tier_block_to_slot");
    return reinterpret_cast<const int32_t*>(impl_->tier_meta_base(attn_layer) + impl_->tier_layout.b2s_off);
}

void* KvPool::tier_k_vram(int attn_layer) const {
    impl_->check_layer(attn_layer, "tier_k_vram");
    return impl_->tier_kv_base(attn_layer);
}

void* KvPool::tier_v_vram(int attn_layer) const {
    impl_->check_layer(attn_layer, "tier_v_vram");
    return impl_->tier_kv_base(attn_layer) + impl_->tier_layout.v_vram_off;
}

const void* KvPool::tier_stage_k(int slot, int n_slots) const {
    return impl_->tier_stage_base(slot, n_slots);
}

const void* KvPool::tier_stage_v(int slot, int n_slots) const {
    return impl_->tier_stage_base(slot, n_slots) + impl_->off.v_off_bytes;
}

int64_t KvPool::tier_stage_page_stride_bytes() const {
    return impl_->off.kv_layer_stride_bytes;
}

const int32_t* KvPool::tier_zero_page() const {
    return reinterpret_cast<const int32_t*>(static_cast<const std::byte*>(impl_->tier_vram->data()) +
                                            impl_->tier_layout.zero_page_off);
}

void KvPool::tier_resolve(int attn_layer, const int32_t* sel_pos, const int32_t* seq_ids, const int32_t* page_table,
                          int64_t page_table_stride, int32_t* sel_pos_cache, int64_t n_tokens, int64_t n_sel_max,
                          cudaStream_t stream) const {
    impl_->check_layer(attn_layer, "tier_resolve");
    std::byte* kb = impl_->tier_kv_base(attn_layer);
    std::byte* mb = impl_->tier_meta_base(attn_layer);
    const TierCacheLayout& tl = impl_->tier_layout;
    const KvGeometry& g = impl_->geometry;
    kernels::qsa_kv_tier_resolve(
        k_base(attn_layer), k_page_stride_bytes(), v_base(attn_layer), v_page_stride_bytes(), sel_pos, seq_ids,
        page_table, page_table_stride, reinterpret_cast<int32_t*>(mb + tl.b2s_off),
        reinterpret_cast<int32_t*>(mb + tl.slot_block_off), reinterpret_cast<int32_t*>(mb + tl.slot_stamp_off),
        reinterpret_cast<int32_t*>(mb + tl.slot_ref_off), reinterpret_cast<int32_t*>(mb + tl.ctl_off),
        reinterpret_cast<int32_t*>(mb + tl.miss_block_off), reinterpret_cast<int32_t*>(mb + tl.miss_slot_off), kb,
        kb + tl.v_vram_off, sel_pos_cache, n_tokens, n_sel_max, g.page_tokens, g.compress_ratio,
        impl_->tier_cache_blocks, g.n_kv_heads, int64_t(kv_row_bytes(g.kv_type, g.head_dim)), stream);
}

void KvPool::tier_reset_cache(cudaStream_t stream) const {
    if (!impl_->off.tiered)
        return;
    const TierCacheLayout& tl = impl_->tier_layout;
    for (int l = 0; l < impl_->geometry.n_attn_layers; ++l) {
        std::byte* mb = impl_->tier_meta_base(l);
        gpu::memset_async(mb + tl.b2s_off, 0xFF, tl.ff_reset_bytes, stream);
        gpu::memset_async(mb + tl.slot_stamp_off, 0, tl.zero_reset_bytes, stream);
    }
}

void KvPool::tier_stage_layer(int attn_layer, int n_pages, cudaStream_t stream, int slot, int n_slots) const {
    impl_->check_layer(attn_layer, "tier_stage_layer");
    if (n_pages <= 0)
        return;
    const int cap = tier_stage_capacity_pages(n_slots);
    if (n_pages > cap)
        fatal("KvPool::tier_stage_layer: {} pages exceed staging capacity {} ({} slots)", n_pages, cap, n_slots);
    std::byte* stage_k = impl_->tier_stage_base(slot, n_slots);
    std::byte* stage_v = stage_k + impl_->off.v_off_bytes;
    const KvGeometry& g = impl_->geometry;
    kernels::qsa_kv_tier_stage_layer(k_base(attn_layer), k_page_stride_bytes(), v_base(attn_layer),
                                     v_page_stride_bytes(), stage_k, stage_v, impl_->off.kv_layer_stride_bytes, n_pages,
                                     g.page_tokens, g.n_kv_heads, int64_t(kv_row_bytes(g.kv_type, g.head_dim)), stream);
}


} // namespace am
