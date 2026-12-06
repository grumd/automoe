#include "runtime/state.h"

#include "base/log.h"
#include "gpu/memory.h"
#include "kernels/gdn.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace am {

namespace {

// Align every sub-buffer to 256 bytes (64 floats) so every slot and layer base is 256-byte aligned.
constexpr int64_t kAlignFloats = 64;

int64_t align_floats(int64_t n) {
    return (n + kAlignFloats - 1) / kAlignFloats * kAlignFloats;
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
    o.gdn_state_stride = align_floats(layout.gdn_state_elems);
    o.gdn_conv_stride = align_floats(layout.gdn_conv_elems);
    o.ple_conv_stride = align_floats(layout.ple_conv_elems);
    o.gdn_conv_off = int64_t(layout.n_gdn_layers) * o.gdn_state_stride;
    o.ple_conv_off = o.gdn_conv_off + int64_t(layout.n_gdn_layers) * o.gdn_conv_stride;
    o.slot_stride = o.ple_conv_off + int64_t(layout.n_ple_layers) * o.ple_conv_stride;
    if (o.slot_stride == 0)
        return make_error("StateLayout: total slot size is zero");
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

    const size_t total_bytes = size_t(max_seqs) * size_t(max_width) * size_t(off.slot_stride) * sizeof(float);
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

    const size_t total_bytes = size_t(n_slots) * size_t(off.slot_stride) * sizeof(float);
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

    kernels::gdn_commit_verify(scratch.raw_base(), scratch.entry_stride(), static_cast<float*>(impl_->buf.data()),
                               impl_->off.slot_stride, slot_ids_dev, n_accepted_dev, n_seqs, max_width,
                               impl_->off.slot_stride, stream.get());
}

} // namespace am
