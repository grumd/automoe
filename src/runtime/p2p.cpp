#include "runtime/p2p.h"

#include "base/log.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/activations.h"
#include "kernels/p2p.h"

#include <algorithm>
#include <array>
#include <utility>

namespace am {

struct TpComm::Impl {
    std::array<int, 2> devices = {0, 0};
    int64_t stage_elems = 0;
    int64_t stage_slot_stride = 0; // 8-element padded stride in uint16_t (16-byte aligned per parity slot)
    struct RankBufs {
        std::optional<gpu::DeviceBuffer> ll_inbox;    // 2 * kLlSlotLines uint2s
        std::optional<gpu::DeviceBuffer> ll_seq;      // 1 uint64_t
        std::optional<gpu::DeviceBuffer> stage;       // 2 * stage_slot_stride uint16_t (FP16 recv parity slots)
        std::optional<gpu::DeviceBuffer> send_stage;  // stage_slot_stride uint16_t (local FP16 send buffer)
        std::optional<gpu::DeviceBuffer> stage_flag;  // 2 uint2s
        std::optional<gpu::DeviceBuffer> logits_flag; // 2 uint2s
        std::optional<gpu::DeviceBuffer> logits_seq;  // 1 uint64_t
        std::optional<gpu::DeviceBuffer> hidden;      // draft head share, rank 0 -> rank 1
    };
    std::array<RankBufs, 2> bufs;
    int64_t hidden_elems = 0;
    std::optional<gpu::Event> hidden_done; // rank 0's copy completed; rank 1 waits on it
    // Host-side sequence per rank for the staged path: its slot and flag are known before the DMA copy is enqueued. The
    // two ranks drive it in lockstep (one engine thread), so each rank's counter and flags match the peer's.
    mutable std::array<uint64_t, 2> stage_seq = {0, 0};
    size_t per_gpu_bytes = 0;
    float* rank0_logits = nullptr;
};

Result<TpComm> TpComm::create(std::span<const int> devices, int64_t stage_elems, int64_t hidden_elems) {
    if (devices.size() != 2)
        return make_error("TpComm: expected 2 devices, got {}", devices.size());
    if (devices[0] == devices[1])
        return make_error("TpComm: duplicate device ordinal {}", devices[0]);
    if (stage_elems <= 0 || stage_elems > (int64_t(1) << 31))
        return make_error("TpComm: invalid stage size {}", stage_elems);
    if (hidden_elems < 0 || hidden_elems > (int64_t(1) << 20))
        return make_error("TpComm: invalid hidden size {}", hidden_elems);

    AM_CHECK(gpu::enable_peer_access(devices[0], devices[1]));
    AM_CHECK(gpu::enable_peer_access(devices[1], devices[0]));

    auto impl = std::make_unique<Impl>();
    impl->devices = {devices[0], devices[1]};
    impl->stage_elems = stage_elems;
    impl->stage_slot_stride = (stage_elems + 7) & ~int64_t(7);
    impl->hidden_elems = hidden_elems;

    const size_t ll_bytes = size_t(2) * size_t(kLlSlotLines) * sizeof(uint2);
    const size_t stage_bytes = size_t(2) * size_t(impl->stage_slot_stride) * sizeof(uint16_t);
    const size_t send_stage_bytes = size_t(impl->stage_slot_stride) * sizeof(uint16_t);
    const size_t flag_bytes = 2 * sizeof(uint2);
    const size_t seq_bytes = sizeof(uint64_t);
    const size_t hidden_bytes = size_t(hidden_elems) * sizeof(float);
    impl->per_gpu_bytes = ll_bytes + stage_bytes + send_stage_bytes + 2 * flag_bytes + 2 * seq_bytes + hidden_bytes;

    for (int r = 0; r < 2; ++r) {
        const int dev = devices[size_t(r)];
        auto& b = impl->bufs[size_t(r)];
        AM_TRY(b.ll_inbox, gpu::DeviceBuffer::create(dev, ll_bytes));
        AM_TRY(b.ll_seq, gpu::DeviceBuffer::create(dev, seq_bytes));
        AM_TRY(b.stage, gpu::DeviceBuffer::create(dev, stage_bytes));
        AM_TRY(b.send_stage, gpu::DeviceBuffer::create(dev, send_stage_bytes));
        AM_TRY(b.stage_flag, gpu::DeviceBuffer::create(dev, flag_bytes));
        AM_TRY(b.logits_flag, gpu::DeviceBuffer::create(dev, flag_bytes));
        AM_TRY(b.logits_seq, gpu::DeviceBuffer::create(dev, seq_bytes));
        if (hidden_bytes > 0) {
            AM_TRY(b.hidden, gpu::DeviceBuffer::create(dev, hidden_bytes));
        }

        AM_TRY(gpu::Stream s, gpu::Stream::create(dev));
        gpu::memset_async(b.ll_inbox->data(), 0, ll_bytes, s);
        gpu::memset_async(b.ll_seq->data(), 0, seq_bytes, s);
        gpu::memset_async(b.stage_flag->data(), 0, flag_bytes, s);
        gpu::memset_async(b.logits_flag->data(), 0, flag_bytes, s);
        gpu::memset_async(b.logits_seq->data(), 0, seq_bytes, s);
        s.sync();
    }
    if (hidden_bytes > 0) {
        AM_TRY(impl->hidden_done, gpu::Event::create(devices[0], /*timing=*/false));
    }

    log_info("p2p: GPU {} <-> GPU {}, {:.1f} MiB fixed buffers", devices[0], devices[1],
             double(impl->per_gpu_bytes) / double(1 << 20));
    return TpComm(std::move(impl));
}

TpComm::TpComm(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
TpComm::TpComm(TpComm&&) noexcept = default;
TpComm& TpComm::operator=(TpComm&&) noexcept = default;
TpComm::~TpComm() = default;

int TpComm::world_size() const {
    return 2;
}
int TpComm::device(int rank) const {
    return impl_->devices[size_t(rank)];
}
size_t TpComm::device_bytes() const {
    return impl_->per_gpu_bytes;
}

const uint16_t* TpComm::reduce_f32(int rank, float* x, int64_t n_elems, cudaStream_t stream) const {
    if (n_elems <= 0)
        return nullptr;
    const auto& me = impl_->bufs[size_t(rank)];
    const auto& peer = impl_->bufs[size_t(1 - rank)];
    if (n_elems <= kLlSlotLines) {
        kernels::p2p_allreduce_f32_ll(x, n_elems, static_cast<uint64_t*>(me.ll_seq->data()),
                                      static_cast<const uint2*>(me.ll_inbox->data()),
                                      static_cast<uint2*>(peer.ll_inbox->data()), kLlSlotLines, stream);
        return nullptr;
    }
    if (n_elems > impl_->stage_elems)
        fatal("TpComm::reduce_f32: {} elements exceed the {}-element stage", n_elems, impl_->stage_elems);
    const uint64_t seq = ++impl_->stage_seq[size_t(rank)];
    const uint32_t flag = uint32_t(seq) == 0u ? 1u : uint32_t(seq);
    const int slot = int(seq & 1u);
    auto* my_send = static_cast<uint16_t*>(me.send_stage->data());
    auto* my_stage = static_cast<uint16_t*>(me.stage->data()) + int64_t(slot) * impl_->stage_slot_stride;
    auto* peer_stage = static_cast<uint16_t*>(peer.stage->data()) + int64_t(slot) * impl_->stage_slot_stride;
    kernels::p2p_narrow_f32_to_f16(x, my_send, n_elems, stream);
    gpu::copy_peer_async(peer_stage, impl_->devices[size_t(1 - rank)], my_send, impl_->devices[size_t(rank)],
                         size_t(n_elems) * sizeof(uint16_t), stream);
    kernels::p2p_stage_barrier(flag, slot, static_cast<const uint2*>(me.stage_flag->data()),
                               static_cast<uint2*>(peer.stage_flag->data()), stream);
    return my_stage;
}

void TpComm::all_reduce_f32(int rank, float* x, int64_t n_elems, cudaStream_t stream) const {
    if (n_elems <= 0)
        return;
    // Reuse the 2-slot stage buffer as FP32 (half as many floats per parity slot) so callers like vision::Model keep
    // exact FP32 all-reduces with zero extra P2P VRAM.
    const int64_t fp32_slot_elems = std::max<int64_t>(1, impl_->stage_slot_stride / 2);
    const auto& me = impl_->bufs[size_t(rank)];
    const auto& peer = impl_->bufs[size_t(1 - rank)];
    for (int64_t off = 0; off < n_elems; off += fp32_slot_elems) {
        const int64_t chunk = std::min(fp32_slot_elems, n_elems - off);
        if (chunk <= kLlSlotLines) {
            kernels::p2p_allreduce_f32_ll(x + off, chunk, static_cast<uint64_t*>(me.ll_seq->data()),
                                          static_cast<const uint2*>(me.ll_inbox->data()),
                                          static_cast<uint2*>(peer.ll_inbox->data()), kLlSlotLines, stream);
            continue;
        }
        const uint64_t seq = ++impl_->stage_seq[size_t(rank)];
        const uint32_t flag = uint32_t(seq) == 0u ? 1u : uint32_t(seq);
        const int slot = int(seq & 1u);
        auto* my_stage = static_cast<float*>(me.stage->data()) + int64_t(slot) * fp32_slot_elems;
        auto* peer_stage = static_cast<float*>(peer.stage->data()) + int64_t(slot) * fp32_slot_elems;
        gpu::copy_peer_async(peer_stage, impl_->devices[size_t(1 - rank)], x + off, impl_->devices[size_t(rank)],
                             size_t(chunk) * sizeof(float), stream);
        kernels::p2p_stage_barrier(flag, slot, static_cast<const uint2*>(me.stage_flag->data()),
                                   static_cast<uint2*>(peer.stage_flag->data()), stream);
        kernels::add_inplace(x + off, my_stage, chunk, stream);
    }
}

void TpComm::set_rank0_logits(float* ptr) {
    impl_->rank0_logits = ptr;
}
float* TpComm::rank0_logits() const {
    return impl_->rank0_logits;
}

void TpComm::gather_logits_f32(int rank, const float* local_logits, int64_t n_rows, int64_t local_vocab,
                               int64_t vocab_offset, int64_t full_vocab, cudaStream_t stream) const {
    if (n_rows <= 0 || local_vocab <= 0)
        return;
    float* dst = impl_->rank0_logits + vocab_offset;
    if (rank == 0) {
        if (local_logits != dst || n_rows > 1)
            kernels::p2p_copy_rows_f32(dst, full_vocab, local_logits, local_vocab, n_rows, local_vocab, stream);
        const auto& me = impl_->bufs[0];
        kernels::p2p_wait(static_cast<uint64_t*>(me.logits_seq->data()),
                          static_cast<const uint2*>(me.logits_flag->data()), stream);
    } else {
        kernels::p2p_copy_rows_f32(dst, full_vocab, local_logits, local_vocab, n_rows, local_vocab, stream);
        const auto& me = impl_->bufs[1];
        const auto& r0 = impl_->bufs[0];
        kernels::p2p_signal(static_cast<uint64_t*>(me.logits_seq->data()),
                            static_cast<uint2*>(r0.logits_flag->data()), stream);
    }
}

Result<const float*> TpComm::share_hidden_f32(int rank, const float* h, int64_t n_elems, cudaStream_t stream) const {
    if (rank < 0 || rank > 1)
        return make_error("TpComm::share_hidden_f32: rank {} is outside 0..1", rank);
    if (n_elems <= 0)
        return make_error("TpComm::share_hidden_f32: {} elements", n_elems);
    if (n_elems > impl_->hidden_elems || !impl_->bufs[0].hidden || !impl_->bufs[1].hidden)
        return make_error("TpComm::share_hidden_f32: {} elements exceed the {}-element hidden slot", n_elems,
                          impl_->hidden_elems);
    if (rank == 0) {
        if (h == nullptr)
            return make_error("TpComm::share_hidden_f32: rank 0 has no hidden rows to share");
        auto& peer = impl_->bufs[1];
        gpu::copy_peer_async(peer.hidden->data(), impl_->devices[1], h, impl_->devices[0],
                             size_t(n_elems) * sizeof(float), stream);
        impl_->hidden_done->record(stream);
        return h;
    }
    impl_->hidden_done->make_wait(stream);
    return static_cast<const float*>(impl_->bufs[1].hidden->data());
}

} // namespace am
