#include "runtime/kv_pool.h"

#include "base/log.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "kernels/kv_tier.h"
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

// Page-major layout: page p holds every layer contiguously in [p * page_stride_bytes, (p + 1) * page_stride_bytes),
// layer after layer in group order, so growing or shrinking maps/unmaps pages at the tail while keeping every layer
// base pointer and the one page stride fixed. A layer holds [K | V | side raw | side pooled], each slab aligned.
struct KvGroupOffsets {
    int first_layer = 0;
    int n_layers = 0;
    int64_t base_bytes = 0;          // the group's first layer within a VRAM page
    int64_t layer_stride_bytes = 0;  // bytes per page of one layer in VRAM buf (all 4 slabs, or side-only if tiered)
    int64_t v_off_bytes = 0;         // byte offset from layer start to V within a page (VRAM, or host when tiered)
    int64_t side_raw_off_bytes = 0;  // byte offset from VRAM layer start to the raw side rows; -1 = none
    int64_t side_pool_off_bytes = 0; // byte offset from VRAM layer start to the pooled side rows; -1 = none
    // K/V-only layout: the pinned host buffer when tiered (also the tier's stage page stride).
    int64_t kv_base_bytes = 0;
    int64_t kv_layer_stride_bytes = 0;
    bool k_only_mla = false; // V aliases K: v_off_bytes is 0 and no V bytes are allocated
};

struct KvOffsets {
    bool tiered = false;
    std::vector<KvGroupOffsets> groups;
    size_t page_stride_bytes = 0; // bytes per page across all layers in VRAM buf
    size_t max_bytes = 0;         // total VA bytes in VRAM buf for max_pages
    // K/V bytes per page across all layers, and their total for max_pages: the pinned host buffer when tiered.
    size_t kv_page_stride_bytes = 0;
    size_t kv_max_bytes = 0;

    const KvGroupOffsets& group_of(int layer) const {
        for (const KvGroupOffsets& g : groups)
            if (layer < g.first_layer + g.n_layers)
                return g;
        return groups.back();
    }
};

Result<KvOffsets> compute_kv_offsets(const KvGeometry& g, int max_pages, bool tiered = false) {
    if (max_pages <= 0)
        return make_error("KvPool: max_pages ({}) must be positive", max_pages);
    if (g.groups.empty() || g.page_tokens <= 0)
        return make_error("KvPool: geometry needs at least one layer group and positive page_tokens");
    if (g.kv_type != KvType::F16 && g.kv_type != KvType::Q8_0)
        return make_error("KvPool: unsupported kv_type ({})", int(g.kv_type));
    if (g.block_tokens < 0)
        return make_error("KvPool: block_tokens ({}) must be non-negative", g.block_tokens);
    for (const KvGroup& grp : g.groups) {
        if (grp.n_layers <= 0 || grp.n_kv_heads <= 0 || grp.head_dim <= 0)
            return make_error("KvPool: group dimensions must all be positive");
        if (grp.k_only_mla) {
            if (grp.v_head_dim <= 0 || grp.v_head_dim > grp.head_dim)
                return make_error("KvPool: k_only_mla requires 0 < v_head_dim ({}) <= head_dim ({})", grp.v_head_dim,
                                  grp.head_dim);
        } else if (grp.v_head_dim != 0) {
            return make_error("KvPool: v_head_dim ({}) must be 0 unless k_only_mla is set", grp.v_head_dim);
        }
        if (grp.side_raw_dim < 0)
            return make_error("KvPool: side_raw_dim ({}) must be non-negative", grp.side_raw_dim);
        if (grp.side_pool_dim < 0)
            return make_error("KvPool: side_pool_dim ({}) must be non-negative", grp.side_pool_dim);
        if (grp.side_pool_dim > 0 && grp.side_raw_dim == 0)
            return make_error("KvPool: side_pool_dim ({}) requires positive side_raw_dim", grp.side_pool_dim);
        if (g.kv_type == KvType::Q8_0 && grp.head_dim % kKvQ8GroupSize != 0)
            return make_error("KvPool: Q8_0 requires head_dim ({}) to be a multiple of {}", grp.head_dim,
                              kKvQ8GroupSize);
        if (g.kv_type == KvType::Q8_0 && grp.k_only_mla && grp.v_head_dim % kKvQ8GroupSize != 0)
            return make_error("KvPool: Q8_0 requires v_head_dim ({}) to be a multiple of {}", grp.v_head_dim,
                              kKvQ8GroupSize);
    }
    if (g.has_side_rows()) {
        if (g.has_pooled_side_rows() && g.block_tokens <= 0)
            return make_error("KvPool: block_tokens ({}) must be positive with pooled side rows", g.block_tokens);
        if (g.block_tokens > 0 && g.page_tokens % g.block_tokens != 0)
            return make_error("KvPool: page_tokens ({}) must be a multiple of block_tokens ({})", g.page_tokens,
                              g.block_tokens);
    } else if (g.block_tokens != 0) {
        return make_error("KvPool: block_tokens ({}) must be 0 without side rows", g.block_tokens);
    }
    if (tiered) {
        if (g.groups.size() != 1 || g.groups[0].side_raw_dim <= 0)
            return make_error("KvPool: tiered KV mode requires one layer group with side rows");
        if (g.block_tokens <= 0)
            return make_error("KvPool: tiered KV mode requires positive block_tokens (got {})", g.block_tokens);
    }

    KvOffsets o{};
    o.tiered = tiered;
    const int64_t blocks_per_page =
        g.has_pooled_side_rows() ? int64_t(g.page_tokens / g.block_tokens) : 0;
    int64_t page_stride_i64 = 0;      // every slab of every layer
    int64_t side_page_stride_i64 = 0; // side rows only (the VRAM part when tiered)
    int64_t kv_page_stride_i64 = 0;   // K/V only (the host part when tiered)
    int64_t n_layers = 0;
    for (const KvGroup& grp : g.groups) {
        const int64_t row_b = int64_t(kv_row_bytes(g.kv_type, grp.head_dim));
        int64_t kv_tok_bytes = 0;
        int64_t kv_page_raw = 0;
        int64_t side_raw_elems = 0;
        int64_t side_pool_elems = 0;
        int64_t side_raw_page_raw = 0;
        int64_t side_pool_page_raw = 0;
        int64_t k_bytes = 0;
        int64_t side_raw_bytes = 0;
        int64_t side_pool_bytes = 0;
        int64_t kv_bytes = 0;
        if (!checked_mul_i64(int64_t(grp.n_kv_heads), row_b, kv_tok_bytes) ||
            !checked_mul_i64(int64_t(g.page_tokens), kv_tok_bytes, kv_page_raw) ||
            !checked_mul_i64(int64_t(g.page_tokens), int64_t(grp.side_raw_dim), side_raw_elems) ||
            !checked_mul_i64(blocks_per_page, int64_t(grp.side_pool_dim), side_pool_elems) ||
            !checked_mul_i64(side_raw_elems, int64_t(sizeof(uint16_t)), side_raw_page_raw) ||
            !checked_mul_i64(side_pool_elems, int64_t(sizeof(uint16_t)), side_pool_page_raw) ||
            !checked_align_bytes(kv_page_raw, k_bytes) || !checked_align_bytes(side_raw_page_raw, side_raw_bytes) ||
            !checked_align_bytes(side_pool_page_raw, side_pool_bytes)) {
            return make_error("KvPool: allocation size overflow");
        }
        const int64_t v_bytes = grp.k_only_mla ? 0 : k_bytes;
        if (!checked_add_i64(k_bytes, v_bytes, kv_bytes))
            return make_error("KvPool: allocation size overflow");
        int64_t side_bytes = 0;
        int64_t full_bytes = 0;
        if (!checked_add_i64(side_raw_bytes, side_pool_bytes, side_bytes) ||
            !checked_add_i64(kv_bytes, side_bytes, full_bytes))
            return make_error("KvPool: allocation size overflow");
        const bool side = grp.side_raw_dim > 0;
        KvGroupOffsets go{};
        go.first_layer = int(n_layers);
        go.n_layers = grp.n_layers;
        go.base_bytes = tiered ? side_page_stride_i64 : page_stride_i64;
        go.layer_stride_bytes = tiered ? side_bytes : full_bytes;
        go.v_off_bytes = grp.k_only_mla ? 0 : k_bytes;
        go.side_raw_off_bytes = !side ? -1 : tiered ? 0 : kv_bytes;
        go.side_pool_off_bytes = !side || grp.side_pool_dim <= 0 ? -1 : go.side_raw_off_bytes + side_raw_bytes;
        go.kv_base_bytes = kv_page_stride_i64;
        go.kv_layer_stride_bytes = kv_bytes;
        go.k_only_mla = grp.k_only_mla;
        int64_t group_bytes = 0;
        int64_t group_side_bytes = 0;
        int64_t group_kv_bytes = 0;
        if (!checked_mul_i64(int64_t(grp.n_layers), full_bytes, group_bytes) ||
            !checked_add_i64(page_stride_i64, group_bytes, page_stride_i64) ||
            !checked_mul_i64(int64_t(grp.n_layers), side_bytes, group_side_bytes) ||
            !checked_add_i64(side_page_stride_i64, group_side_bytes, side_page_stride_i64) ||
            !checked_mul_i64(int64_t(grp.n_layers), kv_bytes, group_kv_bytes) ||
            !checked_add_i64(kv_page_stride_i64, group_kv_bytes, kv_page_stride_i64) ||
            !checked_add_i64(n_layers, int64_t(grp.n_layers), n_layers) || n_layers > INT32_MAX) {
            return make_error("KvPool: allocation size overflow");
        }
        o.groups.push_back(go);
    }
    if (tiered)
        page_stride_i64 = side_page_stride_i64;
    int64_t total_bytes_i64 = 0;
    int64_t kv_total_i64 = 0;
    if (!checked_mul_i64(int64_t(max_pages), page_stride_i64, total_bytes_i64) ||
        !checked_mul_i64(int64_t(max_pages), kv_page_stride_i64, kv_total_i64))
        return make_error("KvPool: allocation size overflow");
    o.page_stride_bytes = size_t(page_stride_i64);
    o.max_bytes = size_t(total_bytes_i64);
    o.kv_page_stride_bytes = size_t(kv_page_stride_i64);
    o.kv_max_bytes = size_t(kv_total_i64);
    return o;
}

// Layout of tier_vram: per-layer K/V block caches at [0, kv_slab_bytes) followed by per-layer CLOCK metadata.
// Prefill layer staging uses a separate elastic VirtualBuffer in ChunkPool so decode's block cache is never clobbered.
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
    if (g.block_tokens <= 0)
        fatal("KvPool: tiered layout requires positive block_tokens (got {})", g.block_tokens);
    TierCacheLayout l{};
    const KvGroup& grp = g.groups[0]; // tiered pools hold one group
    l.total_blocks = int64_t(max_pages) * int64_t(g.page_tokens / g.block_tokens);
    const size_t kv_bytes = align256(size_t(cache_blocks) * size_t(g.block_tokens) * size_t(grp.n_kv_heads) *
                                     kv_row_bytes(g.kv_type, grp.head_dim));
    const size_t b2s_bytes = align256(size_t(l.total_blocks) * sizeof(int32_t));
    const size_t slot_bytes = align256(size_t(cache_blocks) * sizeof(int32_t));
    const size_t ctl_bytes = align256(4 * sizeof(int32_t));

    // V-aliases-K keeps one K-sized cache slab per layer; V points at K (offset 0) instead of a second slab.
    l.v_vram_off = grp.k_only_mla ? 0 : kv_bytes;
    l.kv_layer_bytes = grp.k_only_mla ? kv_bytes : 2 * kv_bytes;
    l.kv_slab_bytes = size_t(g.n_layers()) * l.kv_layer_bytes;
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

    l.zero_page_off = l.meta_base_off + size_t(g.n_layers()) * l.meta_layer_bytes;
    l.total_bytes = l.zero_page_off + align256(sizeof(int32_t));
    return l;
}

} // namespace


struct KvPool::Impl {
    KvGeometry geometry{};
    KvOffsets off{};
    int n_layers = 0;
    int max_pages = 0;
    int n_pages = 0;
    int used_pages = 0;
    // Declaration order matters: buf and tier_stage_buf must be destroyed (unmapping chunks) before owned_pool.
    std::optional<gpu::ChunkPool> owned_pool;
    gpu::VirtualBuffer buf;
    std::optional<gpu::VirtualBuffer> tier_stage_buf;
    size_t chunk_bytes = 0;
    int tier_stage_pages = 0;
    int tier_stage_slots = 0;
    size_t tier_stage_slot_stride = 0;
    std::vector<int> free_list;
    std::vector<uint8_t> in_use;
    HostUnits host;
    HostUnits host_kv;              // optional separate HostTier units for replicated host KV (writer rank only)
    std::vector<int32_t> host_kv_id; // maps side host_page id -> host_kv unit id
    bool host_split_kv = false;     // true when `host` holds VRAM side rows only (replicated tiered pool)
    // Tiered KV RAM mode.
    std::shared_ptr<KvSlabTable> kv_host;
    bool is_host_writer = true;
    std::optional<gpu::DeviceBuffer> tier_vram;
    TierCacheLayout tier_layout{};
    int tier_cache_blocks = 0;

    Impl(KvGeometry g, KvOffsets o, int max_p, int init_p, std::optional<gpu::ChunkPool> own, gpu::VirtualBuffer b)
        : geometry(std::move(g)), off(std::move(o)), n_layers(geometry.n_layers()), max_pages(max_p), n_pages(init_p), owned_pool(std::move(own)), buf(std::move(b)),
          in_use(size_t(max_p), 0) {
        free_list.reserve(size_t(max_p));
        for (int p = 0; p < init_p; ++p)
            free_list.push_back(p);
        std::ranges::make_heap(free_list, std::greater<>());
    }

    void check_layer(int layer, const char* what) const {
        if (layer < 0 || layer >= n_layers)
            fatal("KvPool::{}: layer {} out of range [0, {})", what, layer, n_layers);
    }

    void check_page(int page, const char* what) const {
        if (page < 0 || page >= n_pages)
            fatal("KvPool::{}: page {} out of range [0, {})", what, page, n_pages);
    }

    std::byte* layer_ptr(int layer) const {
        const KvGroupOffsets& g = off.group_of(layer);
        return static_cast<std::byte*>(buf.data()) + g.base_bytes +
               int64_t(layer - g.first_layer) * g.layer_stride_bytes;
    }

    int64_t host_kv_layer_off(int layer) const {
        const KvGroupOffsets& g = off.group_of(layer);
        return g.kv_base_bytes + int64_t(layer - g.first_layer) * g.kv_layer_stride_bytes;
    }

    // K/V slab start of `layer` (VRAM only; tiered pools use slab-addressed tier_host_slabs()).
    std::byte* kv_layer_ptr(int layer) const { return off.tiered ? nullptr : layer_ptr(layer); }

    uint16_t* side_ptr(int layer, bool pooled) const {
        const KvGroupOffsets& g = off.group_of(layer);
        const int64_t o = pooled ? g.side_pool_off_bytes : g.side_raw_off_bytes;
        return o < 0 ? nullptr : reinterpret_cast<uint16_t*>(layer_ptr(layer) + o);
    }

    std::byte* tier_kv_base(int layer) const {
        return static_cast<std::byte*>(tier_vram->data()) + size_t(layer) * tier_layout.kv_layer_bytes;
    }

    std::byte* tier_meta_base(int layer) const {
        return static_cast<std::byte*>(tier_vram->data()) + tier_layout.meta_base_off +
               size_t(layer) * tier_layout.meta_layer_bytes;
    }

    bool tier_stage_layout(int pages, int n_slots, size_t& slot_stride, size_t& total_bytes) const {
        if (!off.tiered || pages < 0 || pages > max_pages || n_slots < 1 || n_slots > 2)
            return false;
        if (pages == 0) {
            slot_stride = 0;
            total_bytes = 0;
            return true;
        }
        const int64_t layer_kv = off.groups[0].kv_layer_stride_bytes;
        if (layer_kv <= 0)
            return false;
        const size_t raw = size_t(pages) * size_t(layer_kv);
        slot_stride = (raw + 255) & ~size_t(255);
        total_bytes = slot_stride * size_t(n_slots);
        return true;
    }

    std::byte* tier_stage_base(int slot, int n_slots) const {
        if (!tier_stage_buf || tier_stage_pages <= 0 || n_slots < 1 || n_slots > tier_stage_slots || slot < 0 ||
            slot >= n_slots)
            fatal("KvPool: invalid tier stage slot {}/{} (mapped {} pages x {} slots)", slot, n_slots, tier_stage_pages,
                  tier_stage_slots);
        return static_cast<std::byte*>(tier_stage_buf->data()) + size_t(slot) * tier_stage_slot_stride;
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
                                     int cache_blocks_per_layer, std::shared_ptr<KvSlabTable> shared_host,
                                     bool is_writer, uint64_t keep_free_ram_bytes, size_t target_slab_bytes) {
    if (initial_pages < 0 || initial_pages > max_pages)
        return make_error("KvPool: initial_pages ({}) out of range [0, {}]", initial_pages, max_pages);
    if (cache_blocks_per_layer < 1)
        return make_error("KvPool: cache_blocks_per_layer ({}) must be positive", cache_blocks_per_layer);
    AM_TRY(const KvOffsets off, compute_kv_offsets(geometry, max_pages, /*tiered=*/true));

    std::shared_ptr<KvSlabTable> kv_host = std::move(shared_host);
    if (kv_host) {
        if (kv_host->page_stride_bytes() != off.kv_page_stride_bytes || kv_host->max_pages() < max_pages)
            return make_error("KvPool: shared KvSlabTable mismatch (stride {} vs {}, max_pages {} vs {})",
                              kv_host->page_stride_bytes(), off.kv_page_stride_bytes, kv_host->max_pages(), max_pages);
        if (initial_pages > 0)
            AM_CHECK(kv_host->ensure_pages(initial_pages));
    } else {
        AM_TRY(kv_host, KvSlabTable::create(off.kv_page_stride_bytes, max_pages, initial_pages, keep_free_ram_bytes,
                                            target_slab_bytes));
    }

    AM_TRY(auto buf, gpu::VirtualBuffer::reserve(pool, off.max_bytes, {pool.device()}));
    if (initial_pages > 0)
        AM_CHECK(buf.resize(size_t(initial_pages) * off.page_stride_bytes));
    const size_t max_stage_slot =
        ((size_t(max_pages) * size_t(off.groups[0].kv_layer_stride_bytes)) + 255) & ~size_t(255);
    AM_TRY(auto stage_buf, gpu::VirtualBuffer::reserve(pool, max_stage_slot * 2, {pool.device()}));
    const TierCacheLayout tl = compute_tier_layout(geometry, max_pages, cache_blocks_per_layer);
    AM_TRY(gpu::DeviceBuffer tier_vram, gpu::DeviceBuffer::create(pool.device(), tl.total_bytes));

    // Initialize cache metadata: block_to_slot and slot_block to -1; slot_stamp, slot_ref, ctl, zero_page to 0.
    AM_TRY(gpu::Stream init_stream, gpu::Stream::create(pool.device()));
    gpu::set_device(pool.device());
    gpu::memset_async(tier_vram.data(), 0, tl.total_bytes, init_stream);
    auto* meta_base = static_cast<std::byte*>(tier_vram.data()) + tl.meta_base_off;
    for (int l = 0; l < geometry.n_layers(); ++l) {
        std::byte* mb = meta_base + size_t(l) * tl.meta_layer_bytes;
        gpu::memset_async(mb + tl.b2s_off, 0xFF, tl.ff_reset_bytes, init_stream);
    }
    init_stream.sync();

    auto impl = std::make_unique<Impl>(geometry, off, max_pages, initial_pages, std::nullopt, std::move(buf));
    impl->tier_stage_buf.emplace(std::move(stage_buf));
    impl->chunk_bytes = pool.chunk_bytes();
    impl->kv_host = std::move(kv_host);
    impl->is_host_writer = is_writer;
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
        gpu::memset_async(mb0 + tl.b2s_off, 0xFF, tl.ff_reset_bytes, init_stream);
        gpu::memset_async(mb0 + tl.slot_stamp_off, 0, tl.zero_reset_bytes, init_stream);
        const size_t stage_chunks = out.prefill_stage_chunks_for(1, 1);
        if (stage_chunks > 0 && stage_chunks <= pool.free_chunks()) {
            AM_CHECK(out.resize_prefill_stage(1, 1));
            out.tier_stage_layer(0, 1, init_stream.get());
            init_stream.sync();
            AM_CHECK(out.resize_prefill_stage(0));
        } else {
            init_stream.sync();
        }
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

size_t KvPool::page_stride_bytes(const KvGeometry& geometry) {
    const Result<KvOffsets> off = compute_kv_offsets(geometry, 1, /*tiered=*/false);
    return off ? off.value().page_stride_bytes : 0;
}

size_t KvPool::side_page_stride_bytes(const KvGeometry& geometry) {
    const Result<KvOffsets> off = compute_kv_offsets(geometry, 1, /*tiered=*/false);
    return off ? off.value().page_stride_bytes - off.value().kv_page_stride_bytes : 0;
}

size_t KvPool::kv_page_stride_bytes(const KvGeometry& geometry) {
    const Result<KvOffsets> off = compute_kv_offsets(geometry, 1, /*tiered=*/false);
    return off ? off.value().kv_page_stride_bytes : 0;
}

size_t KvPool::tier_host_bytes_for(const KvGeometry& geometry, int pages, int tp_size) {
    if (pages <= 0 || tp_size <= 0)
        return 0;
    const size_t per_page = kv_page_stride_bytes(geometry);
    const size_t copies = geometry.sharing == KvSharing::Replicated ? 1 : size_t(tp_size);
    return size_t(pages) * per_page * copies;
}

bool KvPool::tier_capable(const KvGeometry& geometry) {
    return compute_kv_offsets(geometry, 1, /*tiered=*/true).ok();
}

size_t KvPool::tier_vram_bytes_for(const KvGeometry& geometry, int max_pages, int cache_blocks_per_layer) {
    if (max_pages <= 0 || cache_blocks_per_layer <= 0 || !tier_capable(geometry))
        return 0;
    return compute_tier_layout(geometry, max_pages, cache_blocks_per_layer).total_bytes;
}

size_t KvPool::page_stride_bytes() const {
    return impl_->off.page_stride_bytes;
}

size_t KvPool::mapped_bytes() const {
    return impl_->buf.mapped_bytes();
}

size_t KvPool::mapped_prefill_bytes() const {
    return impl_->tier_stage_buf ? impl_->tier_stage_buf->mapped_bytes() : 0;
}

Status KvPool::resize(int n_pages, cudaStream_t stream) {
    if (n_pages < 0 || n_pages > impl_->max_pages)
        return make_error("KvPool::resize({}): out of range [0, {}]", n_pages, impl_->max_pages);
    if (n_pages == impl_->n_pages)
        return {};
    if (n_pages > impl_->n_pages) {
        if (impl_->off.tiered)
            AM_CHECK(impl_->kv_host->ensure_pages(n_pages));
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
    if (impl_->off.tiered && impl_->is_host_writer)
        impl_->kv_host->shrink_to(n_pages, n_pages > 0 ? 1 : 0);
    std::erase_if(impl_->free_list, [n_pages](int p) { return p >= n_pages; });
    std::ranges::make_heap(impl_->free_list, std::greater<>());
    impl_->n_pages = n_pages;
    return {};
}

void* KvPool::k_base(int attn_layer) const {
    impl_->check_layer(attn_layer, "k_base");
    return impl_->kv_layer_ptr(attn_layer);
}

int64_t KvPool::k_page_stride_bytes() const {
    return int64_t(impl_->off.tiered ? impl_->off.kv_page_stride_bytes : impl_->off.page_stride_bytes);
}

void* KvPool::v_base(int attn_layer) const {
    impl_->check_layer(attn_layer, "v_base");
    if (impl_->off.tiered)
        return nullptr;
    return impl_->kv_layer_ptr(attn_layer) + impl_->off.group_of(attn_layer).v_off_bytes;
}

int64_t KvPool::v_page_stride_bytes() const {
    return int64_t(impl_->off.tiered ? impl_->off.kv_page_stride_bytes : impl_->off.page_stride_bytes);
}

uint16_t* KvPool::side_raw_base(int attn_layer) const {
    impl_->check_layer(attn_layer, "side_raw_base");
    return impl_->side_ptr(attn_layer, /*pooled=*/false);
}

int64_t KvPool::side_raw_page_stride() const {
    return impl_->geometry.has_side_rows() ? int64_t(impl_->off.page_stride_bytes / sizeof(uint16_t)) : 0;
}

uint16_t* KvPool::side_pool_base(int attn_layer) const {
    impl_->check_layer(attn_layer, "side_pool_base");
    return impl_->side_ptr(attn_layer, /*pooled=*/true);
}

int64_t KvPool::side_pool_page_stride() const {
    return impl_->geometry.has_pooled_side_rows() ? int64_t(impl_->off.page_stride_bytes / sizeof(uint16_t)) : 0;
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

void KvPool::attach_host(HostTier& tier, HostTier* shared_kv_tier) {
    if (impl_->off.tiered && impl_->geometry.sharing == KvSharing::Replicated &&
        (shared_kv_tier != nullptr || !impl_->is_host_writer)) {
        // Replicated tiered KV: VRAM side rows live in each rank's lockstep HostTier; the single copy of host K/V
        // lives in `shared_kv_tier` on the writer rank only (no 2x duplication).
        impl_->host_split_kv = true;
        impl_->host.attach(tier, impl_->off.page_stride_bytes, "KvPool");
        if (impl_->is_host_writer && shared_kv_tier != nullptr)
            impl_->host_kv.attach(*shared_kv_tier, impl_->off.kv_page_stride_bytes, "KvPool::kv");
        return;
    }
    const size_t unit =
        impl_->off.tiered ? (impl_->off.page_stride_bytes + impl_->off.kv_page_stride_bytes) : impl_->off.page_stride_bytes;
    impl_->host.attach(tier, unit, "KvPool");
}

int KvPool::allocate_host() {
    const int id = impl_->host.allocate("KvPool");
    if (id < 0)
        return -1;
    if (impl_->host_split_kv && impl_->host_kv.tier != nullptr) {
        const int kv_id = impl_->host_kv.allocate("KvPool::kv");
        if (kv_id < 0) {
            impl_->host.release(id, "KvPool");
            return -1;
        }
        if (size_t(id) >= impl_->host_kv_id.size())
            impl_->host_kv_id.resize(size_t(id) + 1, -1);
        impl_->host_kv_id[size_t(id)] = kv_id;
    }
    return id;
}

void KvPool::release_host(int host_page) {
    if (impl_->host_split_kv && impl_->host_kv.tier != nullptr) {
        if (host_page < 0 || size_t(host_page) >= impl_->host_kv_id.size() || impl_->host_kv_id[size_t(host_page)] < 0)
            fatal("KvPool::release_host: {} has no shared KV host slot", host_page);
        impl_->host_kv.release(impl_->host_kv_id[size_t(host_page)], "KvPool::kv");
        impl_->host_kv_id[size_t(host_page)] = -1;
    }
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
    const size_t side_b = impl_->off.page_stride_bytes;
    const size_t kv_b = impl_->off.kv_page_stride_bytes;
    auto* vram_side = static_cast<char*>(impl_->buf.data());
    for (size_t i = 0; i < pages.size(); ++i) {
        char* h = impl_->host.ptr(host_pages[i], "KvPool::copy_to_host");
        gpu::copy_async(h, vram_side + size_t(pages[i]) * side_b, side_b, stream);
        if (!impl_->is_host_writer)
            continue;
        std::byte* kv_src = impl_->kv_host->page_host_ptr(pages[i]);
        char* kv_dst = impl_->host_split_kv
                           ? impl_->host_kv.ptr(impl_->host_kv_id[size_t(host_pages[i])], "KvPool::copy_to_host")
                           : (h + side_b);
        gpu::copy_async(kv_dst, kv_src, kv_b, stream);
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
    const size_t side_b = impl_->off.page_stride_bytes;
    const size_t kv_b = impl_->off.kv_page_stride_bytes;
    auto* vram_side = static_cast<char*>(impl_->buf.data());
    for (size_t i = 0; i < pages.size(); ++i) {
        const char* h = impl_->host.ptr(host_pages[i], "KvPool::copy_to_vram");
        gpu::copy_async(vram_side + size_t(pages[i]) * side_b, h, side_b, stream);
        if (impl_->is_host_writer) {
            std::byte* kv_dst = impl_->kv_host->page_host_ptr(pages[i]);
            const char* kv_src =
                impl_->host_split_kv
                    ? impl_->host_kv.ptr(impl_->host_kv_id[size_t(host_pages[i])], "KvPool::copy_to_vram")
                    : (h + side_b);
            gpu::copy_async(kv_dst, kv_src, kv_b, stream);
        }
    }
    // Drop the restored pages' block cache entries so they are fetched fresh from host K/V.
    invalidate_pages(pages, stream.get());
}

void KvPool::invalidate_pages(std::span<const int32_t> pages, cudaStream_t stream) const {
    if (!impl_->off.tiered || pages.empty())
        return;
    const TierCacheLayout& tl = impl_->tier_layout;
    if (impl_->geometry.block_tokens <= 0)
        return; // raw-only tiered pools cannot exist without block_tokens; guard the division anyway
    const int64_t blocks_per_page = impl_->geometry.page_tokens / impl_->geometry.block_tokens;
    for (int l = 0; l < impl_->n_layers; ++l) {
        std::byte* mb = impl_->tier_meta_base(l);
        for (int32_t page : pages)
            kernels::kv_tier_invalidate_page(page, blocks_per_page, reinterpret_cast<int32_t*>(mb + tl.b2s_off),
                                             reinterpret_cast<int32_t*>(mb + tl.slot_block_off), stream);
    }
}

bool KvPool::is_tiered() const {
    return impl_->off.tiered;
}

bool KvPool::is_replicated() const {
    return impl_->geometry.sharing == KvSharing::Replicated;
}

bool KvPool::is_host_writer() const {
    return impl_->is_host_writer;
}

int KvPool::tier_cache_blocks() const {
    return impl_->tier_cache_blocks;
}

size_t KvPool::prefill_stage_chunks_for(int n_pages, int n_slots) const {
    if (!impl_->off.tiered || n_pages <= 0)
        return 0;
    size_t slot_stride = 0;
    size_t total_bytes = 0;
    if (!impl_->tier_stage_layout(n_pages, n_slots, slot_stride, total_bytes) || impl_->chunk_bytes == 0)
        return SIZE_MAX;
    return (total_bytes + impl_->chunk_bytes - 1) / impl_->chunk_bytes;
}

Status KvPool::resize_prefill_stage(int n_pages, int n_slots) {
    if (!impl_->off.tiered || !impl_->tier_stage_buf) {
        if (n_pages <= 0)
            return {};
        return make_error("KvPool::resize_prefill_stage: pool is not tiered");
    }
    if (n_pages <= 0) {
        if (impl_->tier_stage_buf->mapped_bytes() > 0)
            AM_CHECK(impl_->tier_stage_buf->resize(0));
        impl_->tier_stage_pages = 0;
        impl_->tier_stage_slots = 0;
        impl_->tier_stage_slot_stride = 0;
        return {};
    }
    size_t slot_stride = 0;
    size_t total_bytes = 0;
    if (!impl_->tier_stage_layout(n_pages, n_slots, slot_stride, total_bytes))
        return make_error("KvPool::resize_prefill_stage: invalid ({} pages, {} slots; max_pages={})", n_pages, n_slots,
                          impl_->max_pages);
    if (n_pages == impl_->tier_stage_pages && n_slots == impl_->tier_stage_slots)
        return {};
    AM_CHECK(impl_->tier_stage_buf->resize(total_bytes));
    impl_->tier_stage_pages = n_pages;
    impl_->tier_stage_slots = n_slots;
    impl_->tier_stage_slot_stride = slot_stride;
    return {};
}

int KvPool::tier_stage_capacity_pages(int n_slots) const {
    if (!impl_->off.tiered || impl_->tier_stage_pages <= 0 || n_slots < 1 || n_slots > impl_->tier_stage_slots)
        return 0;
    return impl_->tier_stage_pages;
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
    return impl_->kv_host ? impl_->kv_host->pinned_bytes() : 0;
}

size_t KvPool::tier_host_max_bytes() const {
    return impl_->kv_host ? impl_->kv_host->max_bytes() : 0;
}

const void* KvPool::tier_host_id() const {
    return impl_->kv_host ? static_cast<const void*>(impl_->kv_host->slab_ptrs()) : nullptr;
}

const std::shared_ptr<KvSlabTable>& KvPool::tier_host_table() const {
    return impl_->kv_host;
}

kernels::KvHostSlabs KvPool::tier_host_slabs(int attn_layer) const {
    impl_->check_layer(attn_layer, "tier_host_slabs");
    if (!impl_->off.tiered || !impl_->kv_host)
        return {};
    const KvGroupOffsets& g = impl_->off.group_of(attn_layer);
    const int64_t k_off = impl_->host_kv_layer_off(attn_layer);
    const int64_t v_off = k_off + g.v_off_bytes;
    return impl_->kv_host->view(k_off, v_off, g.k_only_mla);
}

std::byte* KvPool::tier_host_page_ptr(int page) const {
    if (!impl_->off.tiered || !impl_->kv_host)
        fatal("KvPool::tier_host_page_ptr: not a tiered pool");
    return impl_->kv_host->page_host_ptr(page);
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
    return impl_->tier_stage_base(slot, n_slots) + impl_->off.groups[0].v_off_bytes;
}

int64_t KvPool::tier_stage_page_stride_bytes() const {
    return impl_->off.groups[0].kv_layer_stride_bytes;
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
    kernels::kv_tier_resolve(
        tier_host_slabs(attn_layer), sel_pos, seq_ids, page_table, page_table_stride,
        reinterpret_cast<int32_t*>(mb + tl.b2s_off), reinterpret_cast<int32_t*>(mb + tl.slot_block_off),
        reinterpret_cast<int32_t*>(mb + tl.slot_stamp_off), reinterpret_cast<int32_t*>(mb + tl.slot_ref_off),
        reinterpret_cast<int32_t*>(mb + tl.ctl_off), reinterpret_cast<int32_t*>(mb + tl.miss_block_off),
        reinterpret_cast<int32_t*>(mb + tl.miss_slot_off), kb, kb + tl.v_vram_off, sel_pos_cache, n_tokens, n_sel_max,
        g.page_tokens, g.block_tokens, impl_->tier_cache_blocks, g.groups[0].n_kv_heads,
        int64_t(kv_row_bytes(g.kv_type, g.groups[0].head_dim)), stream);
}

void KvPool::tier_stage_layer(int attn_layer, int n_pages, cudaStream_t stream, int slot, int n_slots) const {
    impl_->check_layer(attn_layer, "tier_stage_layer");
    if (n_pages <= 0)
        return;
    const int cap = tier_stage_capacity_pages(n_slots);
    if (n_pages > cap)
        fatal("KvPool::tier_stage_layer: {} pages exceed staging capacity {} ({} slots)", n_pages, cap, n_slots);
    std::byte* stage_k = impl_->tier_stage_base(slot, n_slots);
    const KvGroupOffsets& go = impl_->off.groups[0];
    std::byte* stage_v = stage_k + go.v_off_bytes;
    const KvGeometry& g = impl_->geometry;
    kernels::kv_tier_stage_layer(tier_host_slabs(attn_layer), stage_k, stage_v, go.kv_layer_stride_bytes, n_pages,
                                 g.page_tokens, g.groups[0].n_kv_heads,
                                 int64_t(kv_row_bytes(g.kv_type, g.groups[0].head_dim)), stream);
}

} // namespace am
