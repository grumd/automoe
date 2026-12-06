#include "runtime/state.h"

#include "base/log.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "kernels/gdn.h"

#include <algorithm>
#include <cstdint>
#include <functional>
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

// Free lists are sorted descending, so allocate() pops the lowest free id: held ids pack low and an idle shrink can
// stop just above the highest one (ARCHITECTURE.md 4, prefix cache).
void insert_free(std::vector<int>& free_list, int id) {
    free_list.insert(std::upper_bound(free_list.begin(), free_list.end(), id, std::greater<>()), id);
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
    int64_t v_off = 0;            // F16 offset from layer start to V within a page
    int64_t idx_raw_off = 0;      // F16 offset from layer start to raw indexer K within a page
    int64_t idx_pool_off = 0;     // F16 offset from layer start to pooled indexer K within a page
    int64_t layer_stride = 0;     // F16 elements per page of one layer (all 4 slabs, 256-byte aligned)
    int64_t page_stride = 0;      // F16 elements per page across all attention layers
    size_t page_bytes = 0;        // bytes per page per layer (all 4 slabs)
    size_t page_stride_bytes = 0; // bytes per page across all attention layers
    size_t max_bytes = 0;         // total VA bytes for max_pages
};

Result<KvOffsets> compute_kv_offsets(const KvGeometry& g, int max_pages) {
    if (max_pages <= 0)
        return make_error("KvPool: max_pages ({}) must be positive", max_pages);
    if (g.n_attn_layers <= 0 || g.page_tokens <= 0 || g.n_kv_heads <= 0 || g.head_dim <= 0 || g.idx_dim <= 0 ||
        g.compress_ratio <= 0)
        return make_error("KvPool: geometry dimensions must all be positive");
    if (g.page_tokens % g.compress_ratio != 0)
        return make_error("KvPool: page_tokens ({}) must be a multiple of compress_ratio ({})", g.page_tokens,
                          g.compress_ratio);

    KvOffsets o{};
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
        !checked_align_halves(idx_pool_page_raw, idx_pool_elems) || !checked_add_i64(k_elems, v_elems, o.idx_raw_off) ||
        !checked_add_i64(o.idx_raw_off, idx_raw_elems, o.idx_pool_off) ||
        !checked_add_i64(o.idx_pool_off, idx_pool_elems, o.layer_stride) ||
        !checked_mul_size(size_t(o.layer_stride), sizeof(uint16_t), o.page_bytes) ||
        !checked_mul_i64(int64_t(g.n_attn_layers), o.layer_stride, o.page_stride) ||
        !checked_mul_size(size_t(o.page_stride), sizeof(uint16_t), o.page_stride_bytes) ||
        !checked_mul_i64(int64_t(max_pages), o.page_stride, total_elems) ||
        !checked_mul_size(size_t(total_elems), sizeof(uint16_t), o.max_bytes)) {
        return make_error("KvPool: allocation size overflow");
    }
    o.v_off = k_elems;
    return o;
}

} // namespace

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

    Impl(KvGeometry g, KvOffsets o, int max_p, int init_p, std::optional<gpu::ChunkPool> own, gpu::VirtualBuffer b)
        : geometry(g), off(o), max_pages(max_p), n_pages(init_p), owned_pool(std::move(own)), buf(std::move(b)),
          in_use(size_t(max_p), 0) {
        free_list.reserve(size_t(max_p));
        for (int p = init_p - 1; p >= 0; --p)
            free_list.push_back(p);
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
    const Result<KvOffsets> off = compute_kv_offsets(geometry, 1);
    return off ? off.value().page_stride_bytes : 0;
}

size_t KvPool::page_stride_bytes() const {
    return impl_->off.page_stride_bytes;
}

size_t KvPool::mapped_bytes() const {
    return impl_->buf.mapped_bytes();
}

Status KvPool::resize(int n_pages) {
    if (n_pages < 0 || n_pages > impl_->max_pages)
        return make_error("KvPool::resize({}): out of range [0, {}]", n_pages, impl_->max_pages);
    if (n_pages == impl_->n_pages)
        return {};
    if (n_pages > impl_->n_pages) {
        AM_CHECK(impl_->buf.resize(size_t(n_pages) * impl_->off.page_stride_bytes));
        for (int p = impl_->n_pages; p < n_pages; ++p)
            impl_->free_list.push_back(p);
        std::ranges::sort(impl_->free_list, std::greater<>());
        impl_->n_pages = n_pages;
        return {};
    }
    for (int p = n_pages; p < impl_->n_pages; ++p) {
        if (impl_->in_use[size_t(p)])
            return make_error("KvPool::resize({}): page {} is still in use", n_pages, p);
    }
    AM_CHECK(impl_->buf.resize(size_t(n_pages) * impl_->off.page_stride_bytes));
    std::erase_if(impl_->free_list, [n_pages](int p) { return p >= n_pages; });
    impl_->n_pages = n_pages;
    return {};
}

uint16_t* KvPool::k_base(int attn_layer) const {
    impl_->check_layer(attn_layer, "k_base");
    return impl_->layer_ptr(attn_layer);
}

int64_t KvPool::k_page_stride() const {
    return impl_->off.page_stride;
}

uint16_t* KvPool::v_base(int attn_layer) const {
    impl_->check_layer(attn_layer, "v_base");
    return impl_->layer_ptr(attn_layer) + impl_->off.v_off;
}

int64_t KvPool::v_page_stride() const {
    return impl_->off.page_stride;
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
    const int page = impl_->free_list.back();
    impl_->free_list.pop_back();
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
    insert_free(impl_->free_list, page);
}

PageLocation KvPool::location(int page) const {
    impl_->check_page(page, "location");
    return PageLocation::Vram;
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

    Impl(StateLayout l, SlotOffsets o, int max_s, int init_s, std::optional<gpu::ChunkPool> own, gpu::VirtualBuffer b)
        : layout(l), off(o), max_slots(max_s), n_slots(init_s), owned_pool(std::move(own)), buf(std::move(b)),
          in_use(size_t(max_s), 0) {
        free_list.reserve(size_t(max_s));
        for (int s = init_s - 1; s >= 0; --s)
            free_list.push_back(s);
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
        std::ranges::sort(impl_->free_list, std::greater<>());
        impl_->n_slots = n_slots;
        return {};
    }
    for (int s = n_slots; s < impl_->n_slots; ++s) {
        if (impl_->in_use[size_t(s)])
            return make_error("StateSlots::resize({}): slot {} is still in use", n_slots, s);
    }
    AM_CHECK(impl_->buf.resize(size_t(n_slots) * impl_->slot_bytes()));
    std::erase_if(impl_->free_list, [n_slots](int s) { return s >= n_slots; });
    impl_->n_slots = n_slots;
    return {};
}

int StateSlots::allocate() {
    if (impl_->free_list.empty())
        return -1;
    const int slot = impl_->free_list.back();
    impl_->free_list.pop_back();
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
    insert_free(impl_->free_list, slot);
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
