#include "runtime/state_slots.h"

#include "base/log.h"
#include "gpu/memory.h"
#include "kernels/commit_rows.h"
#include "runtime/pool_internal.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

namespace am {

using runtime_detail::checked_add_i64;
using runtime_detail::checked_align_floats;
using runtime_detail::checked_mul_i64;
using runtime_detail::checked_mul_size;
using runtime_detail::copy_units;
using runtime_detail::create_private_pool;
using runtime_detail::HostUnits;
using runtime_detail::pop_free;
using runtime_detail::push_free;

namespace {

struct RegionOffsets {
    int64_t offset = 0;       // floats from slot start to layer 0 of this region
    int64_t layer_stride = 0; // floats between consecutive layers within one slot
};

struct SlotOffsets {
    std::vector<RegionOffsets> regions;
    int64_t slot_stride = 0; // total floats per slot (0 for empty / zero-size layouts)
};

Result<SlotOffsets> compute_offsets(const StateLayout& layout) {
    SlotOffsets o{};
    o.regions.reserve(layout.regions.size());
    int64_t running = 0;
    for (const StateRegionSpec& spec : layout.regions) {
        if (spec.n_layers < 0 || spec.elems_per_layer < 0)
            return make_error("StateLayout: negative count or element size");
        int64_t layer_stride = 0;
        int64_t region_total = 0;
        int64_t next = 0;
        if (!checked_align_floats(spec.elems_per_layer, layer_stride) ||
            !checked_mul_i64(int64_t(spec.n_layers), layer_stride, region_total) ||
            !checked_add_i64(running, region_total, next)) {
            return make_error("StateLayout: slot size overflow");
        }
        o.regions.push_back(RegionOffsets{.offset = running, .layer_stride = layer_stride});
        running = next;
    }
    o.slot_stride = running;
    size_t slot_bytes = 0;
    if (!checked_mul_size(size_t(o.slot_stride), sizeof(float), slot_bytes))
        return make_error("StateLayout: slot size overflow");
    return o;
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------------
// VerifyScratch

struct VerifyScratch::Impl {
    StateLayout layout{};
    SlotOffsets off{};
    int max_seqs = 0;
    int max_width = 0;
    std::optional<gpu::DeviceBuffer> buf;

    Impl(StateLayout l, SlotOffsets o, int seqs, int width, std::optional<gpu::DeviceBuffer> b)
        : layout(std::move(l)), off(std::move(o)), max_seqs(seqs), max_width(width), buf(std::move(b)) {}
};

VerifyScratch::VerifyScratch(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
VerifyScratch::VerifyScratch(VerifyScratch&&) noexcept = default;
VerifyScratch& VerifyScratch::operator=(VerifyScratch&&) noexcept = default;
VerifyScratch::~VerifyScratch() = default;

Result<VerifyScratch> VerifyScratch::create(int device, const StateLayout& layout, int max_seqs, int max_width) {
    if (max_seqs <= 0 || max_width <= 0)
        return make_error("VerifyScratch: max_seqs ({}) and max_width ({}) must be positive", max_seqs, max_width);
    AM_TRY(SlotOffsets off, compute_offsets(layout));

    if (off.slot_stride == 0)
        return VerifyScratch(std::make_unique<Impl>(layout, std::move(off), max_seqs, max_width, std::nullopt));

    size_t entries = 0;
    size_t total_floats = 0;
    size_t total_bytes = 0;
    if (!checked_mul_size(size_t(max_seqs), size_t(max_width), entries) ||
        !checked_mul_size(entries, size_t(off.slot_stride), total_floats) ||
        !checked_mul_size(total_floats, sizeof(float), total_bytes))
        return make_error("VerifyScratch: allocation size overflow");
    AM_TRY(auto buf, gpu::DeviceBuffer::create(device, total_bytes));
    return VerifyScratch(std::make_unique<Impl>(layout, std::move(off), max_seqs, max_width, std::move(buf)));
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

float* VerifyScratch::region_base(int region, int layer) const {
    if (region < 0 || size_t(region) >= impl_->layout.regions.size())
        fatal("VerifyScratch::region_base: region {} out of range [0, {})", region, impl_->layout.regions.size());
    const StateRegionSpec& spec = impl_->layout.regions[size_t(region)];
    if (layer < 0 || layer >= spec.n_layers)
        fatal("VerifyScratch::region_base: region {} layer {} out of range [0, {})", region, layer, spec.n_layers);
    if (!impl_->buf || spec.elems_per_layer == 0)
        return nullptr;
    const RegionOffsets& ro = impl_->off.regions[size_t(region)];
    return static_cast<float*>(impl_->buf->data()) + ro.offset + int64_t(layer) * ro.layer_stride;
}

const float* VerifyScratch::raw_base() const {
    return impl_->buf ? static_cast<const float*>(impl_->buf->data()) : nullptr;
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
    std::optional<gpu::VirtualBuffer> buf;
    std::vector<int> free_list;
    std::vector<uint8_t> in_use;
    HostUnits host;

    Impl(StateLayout l, SlotOffsets o, int max_s, int init_s, std::optional<gpu::ChunkPool> own,
         std::optional<gpu::VirtualBuffer> b)
        : layout(std::move(l)), off(std::move(o)), max_slots(max_s), n_slots(init_s), owned_pool(std::move(own)),
          buf(std::move(b)), in_use(size_t(max_s), 0) {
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
    AM_TRY(SlotOffsets off, compute_offsets(layout));

    if (off.slot_stride == 0) {
        return StateSlots(
            std::make_unique<Impl>(layout, std::move(off), max_slots, initial_slots, std::nullopt, std::nullopt));
    }

    size_t total_floats = 0;
    size_t max_bytes = 0;
    if (!checked_mul_size(size_t(max_slots), size_t(off.slot_stride), total_floats) ||
        !checked_mul_size(total_floats, sizeof(float), max_bytes))
        return make_error("StateSlots: allocation size overflow");
    AM_TRY(auto buf, gpu::VirtualBuffer::reserve(pool, max_bytes, {pool.device()}));
    if (initial_slots > 0)
        AM_CHECK(buf.resize(size_t(initial_slots) * size_t(off.slot_stride) * sizeof(float)));
    return StateSlots(
        std::make_unique<Impl>(layout, std::move(off), max_slots, initial_slots, std::nullopt, std::move(buf)));
}

Result<StateSlots> StateSlots::create(int device, const StateLayout& layout, int n_slots) {
    if (n_slots <= 0)
        return make_error("StateSlots: n_slots ({}) must be positive", n_slots);
    AM_TRY(SlotOffsets off, compute_offsets(layout));

    if (off.slot_stride == 0) {
        return StateSlots(
            std::make_unique<Impl>(layout, std::move(off), n_slots, n_slots, std::nullopt, std::nullopt));
    }

    size_t total_floats = 0;
    size_t total_bytes = 0;
    if (!checked_mul_size(size_t(n_slots), size_t(off.slot_stride), total_floats) ||
        !checked_mul_size(total_floats, sizeof(float), total_bytes))
        return make_error("StateSlots: allocation size overflow");
    AM_TRY(auto own, create_private_pool(device, total_bytes));
    AM_TRY(auto buf, gpu::VirtualBuffer::reserve(own, total_bytes, {device}));
    AM_CHECK(buf.resize(total_bytes));
    return StateSlots(
        std::make_unique<Impl>(layout, std::move(off), n_slots, n_slots, std::move(own), std::move(buf)));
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
    return impl_->buf ? impl_->buf->mapped_bytes() : 0;
}

Status StateSlots::resize(int n_slots) {
    if (n_slots < 0 || n_slots > impl_->max_slots)
        return make_error("StateSlots::resize({}): out of range [0, {}]", n_slots, impl_->max_slots);
    if (n_slots == impl_->n_slots)
        return {};
    if (n_slots > impl_->n_slots) {
        if (impl_->buf)
            AM_CHECK(impl_->buf->resize(size_t(n_slots) * impl_->slot_bytes()));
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
    if (impl_->buf)
        AM_CHECK(impl_->buf->resize(size_t(n_slots) * impl_->slot_bytes()));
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

float* StateSlots::region_base(int region, int layer) const {
    if (region < 0 || size_t(region) >= impl_->layout.regions.size())
        fatal("StateSlots::region_base: region {} out of range [0, {})", region, impl_->layout.regions.size());
    const StateRegionSpec& spec = impl_->layout.regions[size_t(region)];
    if (layer < 0 || layer >= spec.n_layers)
        fatal("StateSlots::region_base: region {} layer {} out of range [0, {})", region, layer, spec.n_layers);
    if (!impl_->buf || spec.elems_per_layer == 0)
        return nullptr;
    const RegionOffsets& ro = impl_->off.regions[size_t(region)];
    return static_cast<float*>(impl_->buf->data()) + ro.offset + int64_t(layer) * ro.layer_stride;
}

int64_t StateSlots::region_slot_stride(int region) const {
    if (region < 0 || size_t(region) >= impl_->layout.regions.size())
        fatal("StateSlots::region_slot_stride: region {} out of range [0, {})", region, impl_->layout.regions.size());
    return impl_->off.slot_stride;
}

void StateSlots::reset(int slot, const gpu::Stream& stream) const {
    impl_->check_slot(slot, "reset");
    if (!impl_->buf)
        return;
    auto* dst = static_cast<char*>(impl_->buf->data()) + size_t(slot) * bytes_per_slot();
    gpu::memset_async(dst, 0, bytes_per_slot(), stream);
}

void StateSlots::attach_host(HostTier& tier) {
    if (bytes_per_slot() == 0)
        return;
    impl_->host.attach(tier, bytes_per_slot(), "StateSlots");
}

int StateSlots::allocate_host() {
    if (bytes_per_slot() == 0)
        return -1;
    return impl_->host.allocate("StateSlots");
}

void StateSlots::release_host(int host_slot) {
    if (bytes_per_slot() == 0)
        return;
    impl_->host.release(host_slot, "StateSlots");
}

int StateSlots::used_host_slots() const {
    return impl_->host.n_used;
}

void StateSlots::copy_to_host(int slot, int host_slot, const gpu::Stream& stream) const {
    impl_->check_slot(slot, "copy_to_host");
    if (!impl_->buf)
        return;
    const int32_t v = slot;
    const int32_t h = host_slot;
    copy_units(impl_->host, static_cast<char*>(impl_->buf->data()), {&v, 1}, {&h, 1}, true, stream,
               "StateSlots::copy_to_host");
}

void StateSlots::copy_to_vram(int host_slot, int slot, const gpu::Stream& stream) const {
    impl_->check_slot(slot, "copy_to_vram");
    if (!impl_->buf)
        return;
    const int32_t v = slot;
    const int32_t h = host_slot;
    copy_units(impl_->host, static_cast<char*>(impl_->buf->data()), {&v, 1}, {&h, 1}, false, stream,
               "StateSlots::copy_to_vram");
}

void StateSlots::copy(int dst_slot, int src_slot, const gpu::Stream& stream) const {
    impl_->check_slot(dst_slot, "copy(dst)");
    impl_->check_slot(src_slot, "copy(src)");
    if (dst_slot == src_slot || !impl_->buf)
        return;
    auto* base = static_cast<char*>(impl_->buf->data());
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
    if (!impl_->buf || impl_->off.slot_stride == 0)
        return;

    kernels::select_commit_rows(scratch.raw_base(), scratch.entry_stride(), scratch.max_width(),
                                static_cast<float*>(impl_->buf->data()), impl_->off.slot_stride, slot_ids_dev,
                                n_accepted_dev, n_seqs, max_width, impl_->off.slot_stride, stream.get());
}

} // namespace am
