#include "runtime/state.h"

#include "base/log.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "kernels/gdn.h"
#include "kernels/qsa.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <utility>
#include <vector>

namespace am {

namespace {

// Align every sub-buffer to 256 bytes (64 floats or 128 F16 values) so every slot, page, and layer base is
// 256-byte aligned.
constexpr int64_t kAlignFloats = 64;
constexpr int64_t kAlignHalves = 128;

bool checked_align_floats(int64_t n, int64_t& out) {
    int64_t padded = 0;
    if (__builtin_add_overflow(n, kAlignFloats - 1, &padded))
        return false;
    out = (padded / kAlignFloats) * kAlignFloats;
    return true;
}

bool checked_align_halves(int64_t n, int64_t& out) {
    int64_t padded = 0;
    if (__builtin_add_overflow(n, kAlignHalves - 1, &padded))
        return false;
    out = (padded / kAlignHalves) * kAlignHalves;
    return true;
}

bool checked_mul_i64(int64_t a, int64_t b, int64_t& out) {
    return !__builtin_mul_overflow(a, b, &out);
}

bool checked_add_i64(int64_t a, int64_t b, int64_t& out) {
    return !__builtin_add_overflow(a, b, &out);
}

bool checked_mul_size(size_t a, size_t b, size_t& out) {
    return !__builtin_mul_overflow(a, b, &out);
}

struct SlotOffsets {
    int64_t gdn_state_stride = 0; // floats between consecutive GDN layers within one slot
    int64_t gdn_conv_stride = 0;
    int64_t ple_conv_stride = 0;
    int64_t gdn_conv_off = 0;
    int64_t ple_conv_off = 0;
    int64_t slot_stride = 0; // total floats per slot
};

Result<SlotOffsets> compute_offsets(const StateLayout& layout) {
    if (layout.n_gdn_layers < 0 || layout.n_ple_layers < 0 || layout.gdn_state_elems < 0 || layout.gdn_conv_elems < 0 ||
        layout.ple_conv_elems < 0)
        return make_error("StateLayout: negative count or element size");

    SlotOffsets o{};
    int64_t gdn_state_total = 0;
    int64_t gdn_conv_total = 0;
    int64_t ple_conv_total = 0;
    size_t slot_bytes = 0;
    if (!checked_align_floats(layout.gdn_state_elems, o.gdn_state_stride) ||
        !checked_align_floats(layout.gdn_conv_elems, o.gdn_conv_stride) ||
        !checked_align_floats(layout.ple_conv_elems, o.ple_conv_stride) ||
        !checked_mul_i64(int64_t(layout.n_gdn_layers), o.gdn_state_stride, gdn_state_total) ||
        !checked_mul_i64(int64_t(layout.n_gdn_layers), o.gdn_conv_stride, gdn_conv_total) ||
        !checked_mul_i64(int64_t(layout.n_ple_layers), o.ple_conv_stride, ple_conv_total) ||
        !checked_add_i64(gdn_state_total, gdn_conv_total, o.ple_conv_off) ||
        !checked_add_i64(o.ple_conv_off, ple_conv_total, o.slot_stride) ||
        !checked_mul_size(size_t(o.slot_stride), sizeof(float), slot_bytes)) {
        return make_error("StateLayout: slot size overflow");
    }
    o.gdn_conv_off = gdn_state_total;
    if (o.slot_stride == 0)
        return make_error("StateLayout: total slot size is zero");
    return o;
}

// Free lists are min-heaps (std::greater<>), so allocate() pops the lowest free id in O(log n): held ids pack low and
// an idle shrink can stop just above the highest one (ARCHITECTURE.md 4, prefix cache).
void push_free(std::vector<int>& free_list, int id) {
    free_list.push_back(id);
    std::ranges::push_heap(free_list, std::greater<>());
}

int pop_free(std::vector<int>& free_list) {
    std::ranges::pop_heap(free_list, std::greater<>());
    const int id = free_list.back();
    free_list.pop_back();
    return id;
}

// Fixed-size units (KV pages or state slots) in HostTier blocks: unit id = block * per_block + index in the block.
struct HostUnits {
    HostTier* tier = nullptr;
    size_t unit_bytes = 0;
    int per_block = 0;
    int n_used = 0;
    std::vector<uint8_t> used; // by unit id
    std::map<int, int> blocks; // block -> units in use

    void attach(HostTier& t, size_t unit, const char* what) {
        if (tier != nullptr)
            fatal("{}::attach_host: already attached", what);
        if (unit == 0 || unit > t.block_bytes())
            fatal("{}::attach_host: a {} B unit doesn't fit the tier's {} B blocks", what, unit, t.block_bytes());
        tier = &t;
        unit_bytes = unit;
        per_block = int(t.block_bytes() / unit);
    }

    int allocate(const char* what) {
        if (tier == nullptr)
            fatal("{}::allocate_host: no RAM tier attached", what);
        int block = -1;
        for (const auto& [b, n] : blocks)
            if (n < per_block) {
                block = b;
                break;
            }
        if (block < 0) {
            block = tier->acquire();
            if (block < 0)
                return -1;
            blocks[block] = 0;
        }
        const size_t first = size_t(block) * size_t(per_block);
        if (used.size() < first + size_t(per_block))
            used.resize(first + size_t(per_block), 0);
        for (int i = 0; i < per_block; ++i)
            if (!used[first + size_t(i)]) {
                used[first + size_t(i)] = 1;
                ++blocks[block];
                ++n_used;
                return int(first) + i;
            }
        fatal("{}::allocate_host: block {} miscounted", what, block);
    }

    void release(int id, const char* what) {
        if (id < 0 || size_t(id) >= used.size() || !used[size_t(id)])
            fatal("{}::release_host: {} is not allocated", what, id);
        used[size_t(id)] = 0;
        --n_used;
        const int block = id / per_block;
        if (--blocks[block] == 0) {
            blocks.erase(block);
            tier->release(block);
        }
    }

    char* ptr(int id, const char* what) const {
        if (id < 0 || size_t(id) >= used.size() || !used[size_t(id)])
            fatal("{}: RAM unit {} is not allocated", what, id);
        return tier->block(id / per_block) + size_t(id % per_block) * unit_bytes;
    }
};

// Pairwise copies of `n` units between VRAM (base + id * unit) and the RAM tier, merging runs that are consecutive on
// both sides within one block.
void copy_units(const HostUnits& host, char* vram_base, std::span<const int32_t> vram,
                std::span<const int32_t> host_ids, bool to_host, const gpu::Stream& stream, const char* what) {
    if (vram.size() != host_ids.size())
        fatal("{}: {} VRAM ids for {} RAM ids", what, vram.size(), host_ids.size());
    size_t i = 0;
    while (i < vram.size()) {
        size_t n = 1;
        while (i + n < vram.size() && vram[i + n] == vram[i] + int32_t(n) &&
               host_ids[i + n] == host_ids[i] + int32_t(n) &&
               host_ids[i + n] / host.per_block == host_ids[i] / host.per_block)
            ++n;
        char* h = host.ptr(host_ids[i], what);
        char* d = vram_base + size_t(vram[i]) * host.unit_bytes;
        if (to_host)
            gpu::copy_async(h, d, n * host.unit_bytes, stream);
        else
            gpu::copy_async(d, h, n * host.unit_bytes, stream);
        i += n;
    }
}

Result<gpu::ChunkPool> create_private_pool(int device, size_t min_bytes) {
    AM_TRY(const auto devices, gpu::list_devices());
    if (device < 0 || device >= int(devices.size()))
        return make_error("invalid CUDA device {} ({} visible)", device, devices.size());
    const size_t gran = devices[size_t(device)].vram_granularity;
    if (gran == 0 || min_bytes > SIZE_MAX - gran)
        return make_error("ChunkPool size overflow ({} B, granularity {} B)", min_bytes, gran);
    const size_t pool_bytes = std::max(gran, (min_bytes + gran - 1) / gran * gran);
    return gpu::ChunkPool::create(device, pool_bytes);
}

// Page-major layout: page p holds all n_attn_layers contiguously in [p * page_stride, (p + 1) * page_stride),
// so growing or shrinking maps/unmaps pages at the tail while keeping every layer base pointer and stride fixed.
struct KvOffsets {
    bool tiered = false;
    int64_t v_off = 0;            // F16 offset from layer start to V within a page
    int64_t idx_raw_off = 0;      // F16 offset from layer start to raw indexer K within a page
    int64_t idx_pool_off = 0;     // F16 offset from layer start to pooled indexer K within a page
    int64_t layer_stride = 0;     // F16 elements per page of one layer in VRAM buf (all 4 slabs, or idx-only if tiered)
    int64_t page_stride = 0;      // F16 elements per page across all attention layers in VRAM buf
    size_t page_bytes = 0;        // bytes per page per layer in VRAM buf
    size_t page_stride_bytes = 0; // bytes per page across all attention layers in VRAM buf
    size_t max_bytes = 0;         // total VA bytes in VRAM buf for max_pages
    // Tiered mode only: K/V layout in pinned host buffer.
    int64_t kv_layer_stride = 0;
    int64_t kv_page_stride = 0;
    size_t kv_page_stride_bytes = 0;
    size_t kv_max_bytes = 0;
};

Result<KvOffsets> compute_kv_offsets(const KvGeometry& g, int max_pages, bool tiered = false) {
    if (max_pages <= 0)
        return make_error("KvPool: max_pages ({}) must be positive", max_pages);
    if (g.n_attn_layers <= 0 || g.page_tokens <= 0 || g.n_kv_heads <= 0 || g.head_dim <= 0 || g.idx_dim <= 0 ||
        g.compress_ratio <= 0)
        return make_error("KvPool: geometry dimensions must all be positive");
    if (g.page_tokens % g.compress_ratio != 0)
        return make_error("KvPool: page_tokens ({}) must be a multiple of compress_ratio ({})", g.page_tokens,
                          g.compress_ratio);

    KvOffsets o{};
    o.tiered = tiered;
    const int64_t blocks_per_page = int64_t(g.page_tokens / g.compress_ratio);
    int64_t kv_tok_elems = 0;
    int64_t kv_page_raw = 0;
    int64_t idx_raw_page_raw = 0;
    int64_t idx_pool_page_raw = 0;
    int64_t k_elems = 0;
    int64_t v_elems = 0;
    int64_t idx_raw_elems = 0;
    int64_t idx_pool_elems = 0;
    int64_t total_elems = 0;

    if (!checked_mul_i64(int64_t(g.n_kv_heads), int64_t(g.head_dim), kv_tok_elems) ||
        !checked_mul_i64(int64_t(g.page_tokens), kv_tok_elems, kv_page_raw) ||
        !checked_mul_i64(int64_t(g.page_tokens), int64_t(g.idx_dim), idx_raw_page_raw) ||
        !checked_mul_i64(blocks_per_page, int64_t(g.idx_dim), idx_pool_page_raw) ||
        !checked_align_halves(kv_page_raw, k_elems) || !checked_align_halves(kv_page_raw, v_elems) ||
        !checked_align_halves(idx_raw_page_raw, idx_raw_elems) ||
        !checked_align_halves(idx_pool_page_raw, idx_pool_elems)) {
        return make_error("KvPool: allocation size overflow");
    }
    o.v_off = k_elems;
    if (tiered) {
        int64_t kv_total_elems = 0;
        o.idx_raw_off = 0;
        o.idx_pool_off = idx_raw_elems;
        if (!checked_add_i64(idx_raw_elems, idx_pool_elems, o.layer_stride) ||
            !checked_mul_size(size_t(o.layer_stride), sizeof(uint16_t), o.page_bytes) ||
            !checked_mul_i64(int64_t(g.n_attn_layers), o.layer_stride, o.page_stride) ||
            !checked_mul_size(size_t(o.page_stride), sizeof(uint16_t), o.page_stride_bytes) ||
            !checked_mul_i64(int64_t(max_pages), o.page_stride, total_elems) ||
            !checked_mul_size(size_t(total_elems), sizeof(uint16_t), o.max_bytes) ||
            !checked_add_i64(k_elems, v_elems, o.kv_layer_stride) ||
            !checked_mul_i64(int64_t(g.n_attn_layers), o.kv_layer_stride, o.kv_page_stride) ||
            !checked_mul_size(size_t(o.kv_page_stride), sizeof(uint16_t), o.kv_page_stride_bytes) ||
            !checked_mul_i64(int64_t(max_pages), o.kv_page_stride, kv_total_elems) ||
            !checked_mul_size(size_t(kv_total_elems), sizeof(uint16_t), o.kv_max_bytes)) {
            return make_error("KvPool: allocation size overflow");
        }
    } else {
        if (!checked_add_i64(k_elems, v_elems, o.idx_raw_off) ||
            !checked_add_i64(o.idx_raw_off, idx_raw_elems, o.idx_pool_off) ||
            !checked_add_i64(o.idx_pool_off, idx_pool_elems, o.layer_stride) ||
            !checked_mul_size(size_t(o.layer_stride), sizeof(uint16_t), o.page_bytes) ||
            !checked_mul_i64(int64_t(g.n_attn_layers), o.layer_stride, o.page_stride) ||
            !checked_mul_size(size_t(o.page_stride), sizeof(uint16_t), o.page_stride_bytes) ||
            !checked_mul_i64(int64_t(max_pages), o.page_stride, total_elems) ||
            !checked_mul_size(size_t(total_elems), sizeof(uint16_t), o.max_bytes)) {
            return make_error("KvPool: allocation size overflow");
        }
    }
    return o;
}

struct TierCacheLayout {
    size_t k_vram_off = 0;
    size_t v_vram_off = 0;
    size_t b2s_off = 0;
    size_t slot_block_off = 0;
    size_t slot_stamp_off = 0;
    size_t slot_ref_off = 0;
    size_t ctl_off = 0;
    size_t miss_block_off = 0;
    size_t miss_slot_off = 0;
    size_t layer_bytes = 0;
    size_t zero_page_off = 0;
    size_t total_bytes = 0;
    int64_t total_blocks = 0;
};

TierCacheLayout compute_tier_layout(const KvGeometry& g, int max_pages, int cache_blocks) {
    auto align256 = [](size_t n) { return (n + 255) / 256 * 256; };
    TierCacheLayout l{};
    l.total_blocks = int64_t(max_pages) * int64_t(g.page_tokens / g.compress_ratio);
    const size_t kv_bytes = align256(size_t(cache_blocks) * size_t(g.compress_ratio) * size_t(g.n_kv_heads) *
                                     size_t(g.head_dim) * sizeof(uint16_t));
    const size_t b2s_bytes = align256(size_t(l.total_blocks) * sizeof(int32_t));
    const size_t slot_bytes = align256(size_t(cache_blocks) * sizeof(int32_t));
    const size_t ctl_bytes = align256(4 * sizeof(int32_t));
    size_t off = 0;
    l.k_vram_off = off;
    off += kv_bytes;
    l.v_vram_off = off;
    off += kv_bytes;
    l.b2s_off = off;
    off += b2s_bytes;
    l.slot_block_off = off;
    off += slot_bytes;
    l.slot_stamp_off = off;
    off += slot_bytes;
    l.slot_ref_off = off;
    off += slot_bytes;
    l.ctl_off = off;
    off += ctl_bytes;
    l.miss_block_off = off;
    off += slot_bytes;
    l.miss_slot_off = off;
    off += slot_bytes;
    l.layer_bytes = off;
    l.zero_page_off = size_t(g.n_attn_layers) * off;
    l.total_bytes = l.zero_page_off + align256(sizeof(int32_t));
    return l;
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------------
// HostTier

struct HostTier::Impl {
    uint64_t budget = 0;
    size_t block = 0;
    std::vector<gpu::PinnedBuffer> blocks;
    std::vector<uint8_t> in_use;
    int n_used = 0;
};

HostTier::HostTier(uint64_t budget_bytes, size_t block_bytes) : impl_(std::make_unique<Impl>()) {
    if (block_bytes == 0)
        fatal("HostTier: zero block size");
    impl_->budget = budget_bytes;
    impl_->block = block_bytes;
}
HostTier::HostTier(HostTier&&) noexcept = default;
HostTier& HostTier::operator=(HostTier&&) noexcept = default;
HostTier::~HostTier() = default;

uint64_t HostTier::budget_bytes() const {
    return impl_->budget;
}

size_t HostTier::block_bytes() const {
    return impl_->block;
}

uint64_t HostTier::pinned_bytes() const {
    return uint64_t(impl_->blocks.size()) * impl_->block;
}

uint64_t HostTier::used_bytes() const {
    return uint64_t(impl_->n_used) * impl_->block;
}

int HostTier::acquire() {
    Impl& m = *impl_;
    int id = -1;
    for (size_t i = 0; i < m.in_use.size() && id < 0; ++i)
        if (!m.in_use[i])
            id = int(i);
    if (id < 0) {
        if (pinned_bytes() + m.block > m.budget)
            return -1;
        Result<gpu::PinnedBuffer> b = gpu::PinnedBuffer::create(m.block);
        if (!b) {
            log_warn("RAM tier: pinning a {} MiB block failed: {}", m.block >> 20, b.error().message);
            return -1;
        }
        m.blocks.push_back(std::move(b).value());
        m.in_use.push_back(0);
        id = int(m.blocks.size()) - 1;
    }
    m.in_use[size_t(id)] = 1;
    ++m.n_used;
    return id;
}

void HostTier::release(int block) {
    if (block < 0 || size_t(block) >= impl_->in_use.size() || !impl_->in_use[size_t(block)])
        fatal("HostTier::release: block {} is not in use", block);
    impl_->in_use[size_t(block)] = 0;
    --impl_->n_used;
}

char* HostTier::block(int id) const {
    if (id < 0 || size_t(id) >= impl_->blocks.size())
        fatal("HostTier::block: {} out of range [0, {})", id, impl_->blocks.size());
    return static_cast<char*>(impl_->blocks[size_t(id)].host());
}

// ---------------------------------------------------------------------------------------------------------------------
// KvPool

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

    uint16_t* layer_ptr(int layer) const {
        return static_cast<uint16_t*>(buf.data()) + int64_t(layer) * off.layer_stride;
    }

    uint16_t* host_kv_layer_ptr(int layer) const {
        return static_cast<uint16_t*>(kv_host->device_ptr()) + int64_t(layer) * off.kv_layer_stride;
    }

    std::byte* tier_layer_base(int layer) const {
        return static_cast<std::byte*>(tier_vram->data()) + size_t(layer) * tier_layout.layer_bytes;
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
    auto* base = static_cast<std::byte*>(tier_vram.data());
    for (int l = 0; l < geometry.n_attn_layers; ++l) {
        std::byte* lb = base + size_t(l) * tl.layer_bytes;
        gpu::memset_async(lb + tl.b2s_off, 0xFF, size_t(tl.total_blocks) * sizeof(int32_t), init_stream);
        gpu::memset_async(lb + tl.slot_block_off, 0xFF, size_t(cache_blocks_per_layer) * sizeof(int32_t), init_stream);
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
        out.tier_mirror(0, z, nullptr, z, 1, 1, init_stream.get());
        auto* lb0 = static_cast<std::byte*>(out.impl_->tier_vram->data());
        out.tier_resolve(0, z, nullptr, z, 1, reinterpret_cast<int32_t*>(lb0 + tl.miss_slot_off), 1, 1,
                         init_stream.get());
        gpu::memset_async(lb0 + tl.b2s_off, 0xFF, size_t(tl.total_blocks) * sizeof(int32_t), init_stream);
        gpu::memset_async(lb0 + tl.slot_block_off, 0xFF, size_t(cache_blocks_per_layer) * sizeof(int32_t), init_stream);
        gpu::memset_async(lb0 + tl.slot_stamp_off, 0, size_t(cache_blocks_per_layer) * sizeof(int32_t), init_stream);
        gpu::memset_async(lb0 + tl.slot_ref_off, 0, size_t(cache_blocks_per_layer) * sizeof(int32_t), init_stream);
        gpu::memset_async(lb0 + tl.ctl_off, 0, 4 * sizeof(int32_t), init_stream);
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
    if (max_pages <= 0 || cache_blocks_per_layer <= 0 || geometry.compress_ratio <= 0)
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

uint16_t* KvPool::k_base(int attn_layer) const {
    impl_->check_layer(attn_layer, "k_base");
    return impl_->off.tiered ? impl_->host_kv_layer_ptr(attn_layer) : impl_->layer_ptr(attn_layer);
}

int64_t KvPool::k_page_stride() const {
    return impl_->off.tiered ? impl_->off.kv_page_stride : impl_->off.page_stride;
}

uint16_t* KvPool::v_base(int attn_layer) const {
    impl_->check_layer(attn_layer, "v_base");
    return (impl_->off.tiered ? impl_->host_kv_layer_ptr(attn_layer) : impl_->layer_ptr(attn_layer)) + impl_->off.v_off;
}

int64_t KvPool::v_page_stride() const {
    return impl_->off.tiered ? impl_->off.kv_page_stride : impl_->off.page_stride;
}

uint16_t* KvPool::idx_raw_base(int attn_layer) const {
    impl_->check_layer(attn_layer, "idx_raw_base");
    return impl_->layer_ptr(attn_layer) + impl_->off.idx_raw_off;
}

int64_t KvPool::idx_raw_page_stride() const {
    return impl_->off.page_stride;
}

uint16_t* KvPool::idx_pool_base(int attn_layer) const {
    impl_->check_layer(attn_layer, "idx_pool_base");
    return impl_->layer_ptr(attn_layer) + impl_->off.idx_pool_off;
}

int64_t KvPool::idx_pool_page_stride() const {
    return impl_->off.page_stride;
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
        std::byte* lb = impl_->tier_layer_base(l);
        for (int32_t page : pages)
            kernels::qsa_kv_tier_invalidate_page(page, blocks_per_page,
                                                 reinterpret_cast<int32_t*>(lb + tl.b2s_off),
                                                 reinterpret_cast<int32_t*>(lb + tl.slot_block_off), stream);
    }
}

bool KvPool::is_tiered() const {
    return impl_->off.tiered;
}

int KvPool::tier_cache_blocks() const {
    return impl_->tier_cache_blocks;
}

size_t KvPool::tier_vram_bytes() const {
    return impl_->tier_vram ? impl_->tier_vram->bytes() : 0;
}

size_t KvPool::tier_host_bytes() const {
    return impl_->kv_host ? impl_->kv_host->bytes() : 0;
}

const uint16_t* KvPool::tier_k_vram(int attn_layer) const {
    impl_->check_layer(attn_layer, "tier_k_vram");
    return reinterpret_cast<const uint16_t*>(impl_->tier_layer_base(attn_layer) + impl_->tier_layout.k_vram_off);
}

const uint16_t* KvPool::tier_v_vram(int attn_layer) const {
    impl_->check_layer(attn_layer, "tier_v_vram");
    return reinterpret_cast<const uint16_t*>(impl_->tier_layer_base(attn_layer) + impl_->tier_layout.v_vram_off);
}

const int32_t* KvPool::tier_zero_page() const {
    return reinterpret_cast<const int32_t*>(static_cast<const std::byte*>(impl_->tier_vram->data()) +
                                            impl_->tier_layout.zero_page_off);
}

void KvPool::tier_mirror(int attn_layer, const int32_t* positions, const int32_t* seq_ids, const int32_t* page_table,
                         int64_t page_table_stride, int64_t n_tokens, cudaStream_t stream) const {
    impl_->check_layer(attn_layer, "tier_mirror");
    std::byte* lb = impl_->tier_layer_base(attn_layer);
    const TierCacheLayout& tl = impl_->tier_layout;
    const KvGeometry& g = impl_->geometry;
    kernels::qsa_kv_tier_mirror(k_base(attn_layer), k_page_stride(), v_base(attn_layer), v_page_stride(), positions,
                                seq_ids, page_table, page_table_stride,
                                reinterpret_cast<const int32_t*>(lb + tl.b2s_off),
                                reinterpret_cast<uint16_t*>(lb + tl.k_vram_off),
                                reinterpret_cast<uint16_t*>(lb + tl.v_vram_off), n_tokens, g.page_tokens,
                                g.compress_ratio, g.n_kv_heads, g.head_dim, stream);
}

void KvPool::tier_resolve(int attn_layer, const int32_t* sel_pos, const int32_t* seq_ids, const int32_t* page_table,
                          int64_t page_table_stride, int32_t* sel_pos_cache, int64_t n_tokens, int64_t n_sel_max,
                          cudaStream_t stream) const {
    impl_->check_layer(attn_layer, "tier_resolve");
    std::byte* lb = impl_->tier_layer_base(attn_layer);
    const TierCacheLayout& tl = impl_->tier_layout;
    const KvGeometry& g = impl_->geometry;
    kernels::qsa_kv_tier_resolve(
        k_base(attn_layer), k_page_stride(), v_base(attn_layer), v_page_stride(), sel_pos, seq_ids, page_table,
        page_table_stride, reinterpret_cast<int32_t*>(lb + tl.b2s_off),
        reinterpret_cast<int32_t*>(lb + tl.slot_block_off), reinterpret_cast<int32_t*>(lb + tl.slot_stamp_off),
        reinterpret_cast<int32_t*>(lb + tl.slot_ref_off), reinterpret_cast<int32_t*>(lb + tl.ctl_off),
        reinterpret_cast<int32_t*>(lb + tl.miss_block_off), reinterpret_cast<int32_t*>(lb + tl.miss_slot_off),
        reinterpret_cast<uint16_t*>(lb + tl.k_vram_off), reinterpret_cast<uint16_t*>(lb + tl.v_vram_off),
        sel_pos_cache, n_tokens, n_sel_max, g.page_tokens, g.compress_ratio, impl_->tier_cache_blocks, g.n_kv_heads,
        g.head_dim, stream);
}

// ---------------------------------------------------------------------------------------------------------------------
// VerifyScratch

struct VerifyScratch::Impl {
    StateLayout layout{};
    SlotOffsets off{};
    int max_seqs = 0;
    int max_width = 0;
    gpu::DeviceBuffer buf;

    Impl(StateLayout l, SlotOffsets o, int seqs, int width, gpu::DeviceBuffer b)
        : layout(l), off(o), max_seqs(seqs), max_width(width), buf(std::move(b)) {}
};

VerifyScratch::VerifyScratch(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
VerifyScratch::VerifyScratch(VerifyScratch&&) noexcept = default;
VerifyScratch& VerifyScratch::operator=(VerifyScratch&&) noexcept = default;
VerifyScratch::~VerifyScratch() = default;

Result<VerifyScratch> VerifyScratch::create(int device, const StateLayout& layout, int max_seqs, int max_width) {
    if (max_seqs <= 0 || max_width <= 0)
        return make_error("VerifyScratch: max_seqs ({}) and max_width ({}) must be positive", max_seqs, max_width);
    AM_TRY(const SlotOffsets off, compute_offsets(layout));

    size_t entries = 0;
    size_t total_floats = 0;
    size_t total_bytes = 0;
    if (!checked_mul_size(size_t(max_seqs), size_t(max_width), entries) ||
        !checked_mul_size(entries, size_t(off.slot_stride), total_floats) ||
        !checked_mul_size(total_floats, sizeof(float), total_bytes))
        return make_error("VerifyScratch: allocation size overflow");
    AM_TRY(auto buf, gpu::DeviceBuffer::create(device, total_bytes));
    return VerifyScratch(std::make_unique<Impl>(layout, off, max_seqs, max_width, std::move(buf)));
}

const StateLayout& VerifyScratch::layout() const {
    return impl_->layout;
}

int VerifyScratch::max_seqs() const {
    return impl_->max_seqs;
}

int VerifyScratch::max_width() const {
    return impl_->max_width;
}

int64_t VerifyScratch::entry_stride() const {
    return impl_->off.slot_stride;
}

float* VerifyScratch::gdn_state_base(int gdn_layer) const {
    if (gdn_layer < 0 || gdn_layer >= impl_->layout.n_gdn_layers)
        fatal("VerifyScratch::gdn_state_base: layer {} out of range [0, {})", gdn_layer, impl_->layout.n_gdn_layers);
    return static_cast<float*>(impl_->buf.data()) + int64_t(gdn_layer) * impl_->off.gdn_state_stride;
}

float* VerifyScratch::gdn_conv_base(int gdn_layer) const {
    if (gdn_layer < 0 || gdn_layer >= impl_->layout.n_gdn_layers)
        fatal("VerifyScratch::gdn_conv_base: layer {} out of range [0, {})", gdn_layer, impl_->layout.n_gdn_layers);
    return static_cast<float*>(impl_->buf.data()) + impl_->off.gdn_conv_off +
           int64_t(gdn_layer) * impl_->off.gdn_conv_stride;
}

float* VerifyScratch::ple_conv_base(int ple_layer) const {
    if (ple_layer < 0 || ple_layer >= impl_->layout.n_ple_layers)
        fatal("VerifyScratch::ple_conv_base: layer {} out of range [0, {})", ple_layer, impl_->layout.n_ple_layers);
    return static_cast<float*>(impl_->buf.data()) + impl_->off.ple_conv_off +
           int64_t(ple_layer) * impl_->off.ple_conv_stride;
}

const float* VerifyScratch::raw_base() const {
    return static_cast<const float*>(impl_->buf.data());
}

// ---------------------------------------------------------------------------------------------------------------------
// StateSlots

struct StateSlots::Impl {
    StateLayout layout{};
    SlotOffsets off{};
    int max_slots = 0;
    int n_slots = 0;
    int used_slots = 0;
    // Declaration order matters: buf must be destroyed (unmapping chunks) before owned_pool.
    std::optional<gpu::ChunkPool> owned_pool;
    gpu::VirtualBuffer buf;
    std::vector<int> free_list;
    std::vector<uint8_t> in_use;
    HostUnits host;

    Impl(StateLayout l, SlotOffsets o, int max_s, int init_s, std::optional<gpu::ChunkPool> own, gpu::VirtualBuffer b)
        : layout(l), off(o), max_slots(max_s), n_slots(init_s), owned_pool(std::move(own)), buf(std::move(b)),
          in_use(size_t(max_s), 0) {
        free_list.reserve(size_t(max_s));
        for (int s = 0; s < init_s; ++s)
            free_list.push_back(s);
        std::ranges::make_heap(free_list, std::greater<>());
    }

    size_t slot_bytes() const { return size_t(off.slot_stride) * sizeof(float); }

    void check_slot(int slot, const char* what) const {
        if (slot < 0 || slot >= n_slots)
            fatal("StateSlots::{}: slot {} out of range [0, {})", what, slot, n_slots);
    }
};

StateSlots::StateSlots(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
StateSlots::StateSlots(StateSlots&&) noexcept = default;
StateSlots& StateSlots::operator=(StateSlots&&) noexcept = default;
StateSlots::~StateSlots() = default;

Result<StateSlots> StateSlots::create(gpu::ChunkPool& pool, const StateLayout& layout, int max_slots,
                                      int initial_slots) {
    if (max_slots <= 0)
        return make_error("StateSlots: max_slots ({}) must be positive", max_slots);
    if (initial_slots < 0 || initial_slots > max_slots)
        return make_error("StateSlots: initial_slots ({}) out of range [0, {}]", initial_slots, max_slots);
    AM_TRY(const SlotOffsets off, compute_offsets(layout));

    size_t total_floats = 0;
    size_t max_bytes = 0;
    if (!checked_mul_size(size_t(max_slots), size_t(off.slot_stride), total_floats) ||
        !checked_mul_size(total_floats, sizeof(float), max_bytes))
        return make_error("StateSlots: allocation size overflow");
    AM_TRY(auto buf, gpu::VirtualBuffer::reserve(pool, max_bytes, {pool.device()}));
    if (initial_slots > 0)
        AM_CHECK(buf.resize(size_t(initial_slots) * size_t(off.slot_stride) * sizeof(float)));
    return StateSlots(std::make_unique<Impl>(layout, off, max_slots, initial_slots, std::nullopt, std::move(buf)));
}

Result<StateSlots> StateSlots::create(int device, const StateLayout& layout, int n_slots) {
    if (n_slots <= 0)
        return make_error("StateSlots: n_slots ({}) must be positive", n_slots);
    AM_TRY(const SlotOffsets off, compute_offsets(layout));

    size_t total_floats = 0;
    size_t total_bytes = 0;
    if (!checked_mul_size(size_t(n_slots), size_t(off.slot_stride), total_floats) ||
        !checked_mul_size(total_floats, sizeof(float), total_bytes))
        return make_error("StateSlots: allocation size overflow");
    AM_TRY(auto own, create_private_pool(device, total_bytes));
    AM_TRY(auto buf, gpu::VirtualBuffer::reserve(own, total_bytes, {device}));
    AM_CHECK(buf.resize(total_bytes));
    return StateSlots(std::make_unique<Impl>(layout, off, n_slots, n_slots, std::move(own), std::move(buf)));
}

const StateLayout& StateSlots::layout() const {
    return impl_->layout;
}

int StateSlots::n_slots() const {
    return impl_->n_slots;
}

int StateSlots::max_slots() const {
    return impl_->max_slots;
}

int StateSlots::used_slots() const {
    return impl_->used_slots;
}

size_t StateSlots::bytes_per_slot() const {
    return impl_->slot_bytes();
}

size_t StateSlots::mapped_bytes() const {
    return impl_->buf.mapped_bytes();
}

Status StateSlots::resize(int n_slots) {
    if (n_slots < 0 || n_slots > impl_->max_slots)
        return make_error("StateSlots::resize({}): out of range [0, {}]", n_slots, impl_->max_slots);
    if (n_slots == impl_->n_slots)
        return {};
    if (n_slots > impl_->n_slots) {
        AM_CHECK(impl_->buf.resize(size_t(n_slots) * impl_->slot_bytes()));
        for (int s = impl_->n_slots; s < n_slots; ++s)
            impl_->free_list.push_back(s);
        std::ranges::make_heap(impl_->free_list, std::greater<>());
        impl_->n_slots = n_slots;
        return {};
    }
    for (int s = n_slots; s < impl_->n_slots; ++s) {
        if (impl_->in_use[size_t(s)])
            return make_error("StateSlots::resize({}): slot {} is still in use", n_slots, s);
    }
    AM_CHECK(impl_->buf.resize(size_t(n_slots) * impl_->slot_bytes()));
    std::erase_if(impl_->free_list, [n_slots](int s) { return s >= n_slots; });
    std::ranges::make_heap(impl_->free_list, std::greater<>());
    impl_->n_slots = n_slots;
    return {};
}

int StateSlots::allocate() {
    if (impl_->free_list.empty())
        return -1;
    const int slot = pop_free(impl_->free_list);
    impl_->in_use[size_t(slot)] = 1;
    ++impl_->used_slots;
    return slot;
}

void StateSlots::release(int slot) {
    impl_->check_slot(slot, "release");
    if (!impl_->in_use[size_t(slot)])
        fatal("StateSlots::release: slot {} is not allocated", slot);
    impl_->in_use[size_t(slot)] = 0;
    --impl_->used_slots;
    push_free(impl_->free_list, slot);
}

float* StateSlots::gdn_state_base(int gdn_layer) const {
    if (gdn_layer < 0 || gdn_layer >= impl_->layout.n_gdn_layers)
        fatal("StateSlots::gdn_state_base: layer {} out of range [0, {})", gdn_layer, impl_->layout.n_gdn_layers);
    return static_cast<float*>(impl_->buf.data()) + int64_t(gdn_layer) * impl_->off.gdn_state_stride;
}

int64_t StateSlots::gdn_state_slot_stride() const {
    return impl_->off.slot_stride;
}

float* StateSlots::gdn_conv_base(int gdn_layer) const {
    if (gdn_layer < 0 || gdn_layer >= impl_->layout.n_gdn_layers)
        fatal("StateSlots::gdn_conv_base: layer {} out of range [0, {})", gdn_layer, impl_->layout.n_gdn_layers);
    return static_cast<float*>(impl_->buf.data()) + impl_->off.gdn_conv_off +
           int64_t(gdn_layer) * impl_->off.gdn_conv_stride;
}

int64_t StateSlots::gdn_conv_slot_stride() const {
    return impl_->off.slot_stride;
}

float* StateSlots::ple_conv_base(int ple_layer) const {
    if (ple_layer < 0 || ple_layer >= impl_->layout.n_ple_layers)
        fatal("StateSlots::ple_conv_base: layer {} out of range [0, {})", ple_layer, impl_->layout.n_ple_layers);
    return static_cast<float*>(impl_->buf.data()) + impl_->off.ple_conv_off +
           int64_t(ple_layer) * impl_->off.ple_conv_stride;
}

int64_t StateSlots::ple_conv_slot_stride() const {
    return impl_->off.slot_stride;
}

void StateSlots::reset(int slot, const gpu::Stream& stream) const {
    impl_->check_slot(slot, "reset");
    auto* dst = static_cast<char*>(impl_->buf.data()) + size_t(slot) * bytes_per_slot();
    gpu::memset_async(dst, 0, bytes_per_slot(), stream);
}

void StateSlots::attach_host(HostTier& tier) {
    impl_->host.attach(tier, bytes_per_slot(), "StateSlots");
}

int StateSlots::allocate_host() {
    return impl_->host.allocate("StateSlots");
}

void StateSlots::release_host(int host_slot) {
    impl_->host.release(host_slot, "StateSlots");
}

int StateSlots::used_host_slots() const {
    return impl_->host.n_used;
}

void StateSlots::copy_to_host(int slot, int host_slot, const gpu::Stream& stream) const {
    impl_->check_slot(slot, "copy_to_host");
    const int32_t v = slot;
    const int32_t h = host_slot;
    copy_units(impl_->host, static_cast<char*>(impl_->buf.data()), {&v, 1}, {&h, 1}, true, stream,
               "StateSlots::copy_to_host");
}

void StateSlots::copy_to_vram(int host_slot, int slot, const gpu::Stream& stream) const {
    impl_->check_slot(slot, "copy_to_vram");
    const int32_t v = slot;
    const int32_t h = host_slot;
    copy_units(impl_->host, static_cast<char*>(impl_->buf.data()), {&v, 1}, {&h, 1}, false, stream,
               "StateSlots::copy_to_vram");
}

void StateSlots::copy(int dst_slot, int src_slot, const gpu::Stream& stream) const {
    impl_->check_slot(dst_slot, "copy(dst)");
    impl_->check_slot(src_slot, "copy(src)");
    if (dst_slot == src_slot)
        return;
    auto* base = static_cast<char*>(impl_->buf.data());
    gpu::copy_async(base + size_t(dst_slot) * bytes_per_slot(), base + size_t(src_slot) * bytes_per_slot(),
                    bytes_per_slot(), stream);
}

void StateSlots::commit(const int32_t* slot_ids_dev, const int32_t* n_accepted_dev, int n_seqs, int max_width,
                        const VerifyScratch& scratch, const gpu::Stream& stream) const {
    if (n_seqs <= 0)
        return;
    if (scratch.layout() != impl_->layout)
        fatal("StateSlots::commit: VerifyScratch layout does not match StateSlots layout");
    if (n_seqs > scratch.max_seqs() || max_width <= 0 || max_width > scratch.max_width())
        fatal("StateSlots::commit: (n_seqs={}, max_width={}) exceeds VerifyScratch ({}, {})", n_seqs, max_width,
              scratch.max_seqs(), scratch.max_width());

    kernels::gdn_commit_verify(scratch.raw_base(), scratch.entry_stride(), scratch.max_width(),
                               static_cast<float*>(impl_->buf.data()), impl_->off.slot_stride, slot_ids_dev,
                               n_accepted_dev, n_seqs, max_width, impl_->off.slot_stride, stream.get());
}

} // namespace am
