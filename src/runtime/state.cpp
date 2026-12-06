#include "runtime/state.h"

#include "base/log.h"
#include "gpu/memory.h"
#include "kernels/gdn.h"

#include <cstdint>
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

struct KvOffsets {
    int64_t k_page_stride = 0;        // F16 elements per page of K (aligned to 256 B)
    int64_t v_page_stride = 0;        // F16 elements per page of V (aligned to 256 B)
    int64_t idx_raw_page_stride = 0;  // F16 elements per page of raw indexer K (aligned to 256 B)
    int64_t idx_pool_page_stride = 0; // F16 elements per page of pooled indexer K (aligned to 256 B)
    int64_t v_layer_off = 0;          // F16 offset from layer base to V slab
    int64_t idx_raw_layer_off = 0;    // F16 offset from layer base to raw indexer K slab
    int64_t idx_pool_layer_off = 0;   // F16 offset from layer base to pooled indexer K slab
    int64_t layer_stride = 0;         // total F16 elements for all n_pages of one layer
    size_t page_bytes = 0;            // total bytes per page per layer (all 4 slabs)
    size_t total_bytes = 0;           // total allocation bytes across all layers and pages
};

Result<KvOffsets> compute_kv_offsets(const KvGeometry& g, int n_pages) {
    if (n_pages <= 0)
        return make_error("KvPool: n_pages ({}) must be positive", n_pages);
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
    int64_t k_slab = 0;
    int64_t v_slab = 0;
    int64_t idx_raw_slab = 0;
    int64_t idx_pool_slab = 0;
    int64_t per_page_elems_0 = 0;
    int64_t per_page_elems_1 = 0;
    int64_t per_page_elems = 0;
    int64_t total_elems = 0;

    if (!checked_mul_i64(int64_t(g.n_kv_heads), int64_t(g.head_dim), kv_tok_elems) ||
        !checked_mul_i64(int64_t(g.page_tokens), kv_tok_elems, kv_page_raw) ||
        !checked_mul_i64(int64_t(g.page_tokens), int64_t(g.idx_dim), idx_raw_page_raw) ||
        !checked_mul_i64(blocks_per_page, int64_t(g.idx_dim), idx_pool_page_raw) ||
        !checked_align_halves(kv_page_raw, o.k_page_stride) || !checked_align_halves(kv_page_raw, o.v_page_stride) ||
        !checked_align_halves(idx_raw_page_raw, o.idx_raw_page_stride) ||
        !checked_align_halves(idx_pool_page_raw, o.idx_pool_page_stride) ||
        !checked_mul_i64(int64_t(n_pages), o.k_page_stride, k_slab) ||
        !checked_mul_i64(int64_t(n_pages), o.v_page_stride, v_slab) ||
        !checked_mul_i64(int64_t(n_pages), o.idx_raw_page_stride, idx_raw_slab) ||
        !checked_mul_i64(int64_t(n_pages), o.idx_pool_page_stride, idx_pool_slab) ||
        !checked_add_i64(k_slab, v_slab, o.idx_raw_layer_off) ||
        !checked_add_i64(o.idx_raw_layer_off, idx_raw_slab, o.idx_pool_layer_off) ||
        !checked_add_i64(o.idx_pool_layer_off, idx_pool_slab, o.layer_stride) ||
        !checked_add_i64(o.k_page_stride, o.v_page_stride, per_page_elems_0) ||
        !checked_add_i64(per_page_elems_0, o.idx_raw_page_stride, per_page_elems_1) ||
        !checked_add_i64(per_page_elems_1, o.idx_pool_page_stride, per_page_elems) ||
        !checked_mul_size(size_t(per_page_elems), sizeof(uint16_t), o.page_bytes) ||
        !checked_mul_i64(int64_t(g.n_attn_layers), o.layer_stride, total_elems) ||
        !checked_mul_size(size_t(total_elems), sizeof(uint16_t), o.total_bytes)) {
        return make_error("KvPool: allocation size overflow");
    }
    o.v_layer_off = k_slab;
    return o;
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------------
// KvPool

struct KvPool::Impl {
    KvGeometry geometry{};
    KvOffsets off{};
    int n_pages = 0;
    gpu::DeviceBuffer buf;
    std::vector<int> free_list;
    std::vector<uint8_t> in_use;

    Impl(KvGeometry g, KvOffsets o, int pages, gpu::DeviceBuffer b)
        : geometry(g), off(o), n_pages(pages), buf(std::move(b)), in_use(size_t(pages), 0) {
        free_list.reserve(size_t(pages));
        for (int p = pages - 1; p >= 0; --p)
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

Result<KvPool> KvPool::create(int device, const KvGeometry& geometry, int n_pages) {
    AM_TRY(const KvOffsets off, compute_kv_offsets(geometry, n_pages));
    AM_TRY(auto buf, gpu::DeviceBuffer::create(device, off.total_bytes));
    // Zeroed once, so a read of a position no step wrote (the engine's warm-up at the deepest context) is finite.
    AM_TRY(const gpu::Stream stream, gpu::Stream::create(device));
    gpu::memset_async(buf.data(), 0, buf.bytes(), stream);
    stream.sync();
    return KvPool(std::make_unique<Impl>(geometry, off, n_pages, std::move(buf)));
}

const KvGeometry& KvPool::geometry() const {
    return impl_->geometry;
}

int KvPool::n_pages() const {
    return impl_->n_pages;
}

size_t KvPool::page_bytes() const {
    return impl_->off.page_bytes;
}

uint16_t* KvPool::k_base(int attn_layer) const {
    impl_->check_layer(attn_layer, "k_base");
    return impl_->layer_ptr(attn_layer);
}

int64_t KvPool::k_page_stride() const {
    return impl_->off.k_page_stride;
}

uint16_t* KvPool::v_base(int attn_layer) const {
    impl_->check_layer(attn_layer, "v_base");
    return impl_->layer_ptr(attn_layer) + impl_->off.v_layer_off;
}

int64_t KvPool::v_page_stride() const {
    return impl_->off.v_page_stride;
}

uint16_t* KvPool::idx_raw_base(int attn_layer) const {
    impl_->check_layer(attn_layer, "idx_raw_base");
    return impl_->layer_ptr(attn_layer) + impl_->off.idx_raw_layer_off;
}

int64_t KvPool::idx_raw_page_stride() const {
    return impl_->off.idx_raw_page_stride;
}

uint16_t* KvPool::idx_pool_base(int attn_layer) const {
    impl_->check_layer(attn_layer, "idx_pool_base");
    return impl_->layer_ptr(attn_layer) + impl_->off.idx_pool_layer_off;
}

int64_t KvPool::idx_pool_page_stride() const {
    return impl_->off.idx_pool_page_stride;
}

int KvPool::allocate() {
    if (impl_->free_list.empty())
        return -1;
    const int page = impl_->free_list.back();
    impl_->free_list.pop_back();
    impl_->in_use[size_t(page)] = 1;
    return page;
}

void KvPool::release(int page) {
    impl_->check_page(page, "release");
    if (!impl_->in_use[size_t(page)])
        fatal("KvPool::release: page {} is not allocated", page);
    impl_->in_use[size_t(page)] = 0;
    impl_->free_list.push_back(page);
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
    int n_slots = 0;
    gpu::DeviceBuffer buf;
    std::vector<int> free_list;
    std::vector<uint8_t> in_use;

    Impl(StateLayout l, SlotOffsets o, int slots, gpu::DeviceBuffer b)
        : layout(l), off(o), n_slots(slots), buf(std::move(b)), in_use(size_t(slots), 0) {
        free_list.reserve(size_t(slots));
        for (int s = slots - 1; s >= 0; --s)
            free_list.push_back(s);
    }

    void check_slot(int slot, const char* what) const {
        if (slot < 0 || slot >= n_slots)
            fatal("StateSlots::{}: slot {} out of range [0, {})", what, slot, n_slots);
    }
};

StateSlots::StateSlots(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
StateSlots::StateSlots(StateSlots&&) noexcept = default;
StateSlots& StateSlots::operator=(StateSlots&&) noexcept = default;
StateSlots::~StateSlots() = default;

Result<StateSlots> StateSlots::create(int device, const StateLayout& layout, int n_slots) {
    if (n_slots <= 0)
        return make_error("StateSlots: n_slots ({}) must be positive", n_slots);
    AM_TRY(const SlotOffsets off, compute_offsets(layout));

    size_t total_floats = 0;
    size_t total_bytes = 0;
    if (!checked_mul_size(size_t(n_slots), size_t(off.slot_stride), total_floats) ||
        !checked_mul_size(total_floats, sizeof(float), total_bytes))
        return make_error("StateSlots: allocation size overflow");
    AM_TRY(auto buf, gpu::DeviceBuffer::create(device, total_bytes));
    return StateSlots(std::make_unique<Impl>(layout, off, n_slots, std::move(buf)));
}

const StateLayout& StateSlots::layout() const {
    return impl_->layout;
}

int StateSlots::n_slots() const {
    return impl_->n_slots;
}

size_t StateSlots::bytes_per_slot() const {
    return size_t(impl_->off.slot_stride) * sizeof(float);
}

int StateSlots::allocate() {
    if (impl_->free_list.empty())
        return -1;
    const int slot = impl_->free_list.back();
    impl_->free_list.pop_back();
    impl_->in_use[size_t(slot)] = 1;
    return slot;
}

void StateSlots::release(int slot) {
    impl_->check_slot(slot, "release");
    if (!impl_->in_use[size_t(slot)])
        fatal("StateSlots::release: slot {} is not allocated", slot);
    impl_->in_use[size_t(slot)] = 0;
    impl_->free_list.push_back(slot);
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
