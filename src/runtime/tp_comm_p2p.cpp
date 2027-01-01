#include "runtime/tp_comm_internal.h"

#include "base/log.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/comm.h"
#include "kernels/norm.h"

#include <algorithm>
#include <array>
#include <optional>
#include <utility>

namespace am::detail {

namespace {

// Two-rank direct P2P backend: fixed peer-accessible DeviceBuffers outside the elastic ChunkPool.
class P2pBackend final : public TpComm::Backend {
public:
    struct RankBufs {
        std::optional<gpu::DeviceBuffer> ll_inbox;       // 2 * ll_slot_lines uint2s
        std::optional<gpu::DeviceBuffer> ll_seq;         // 1 uint64_t
        std::optional<gpu::DeviceBuffer> stage;          // 2 * stage_slot_stride uint16_t (FP16 recv parity slots)
        std::optional<gpu::DeviceBuffer> send_stage;     // stage_slot_stride uint16_t (local FP16 send buffer)
        std::optional<gpu::DeviceBuffer> stage_flag;     // 2 uint2s
        std::optional<gpu::DeviceBuffer> logits_flag;    // 2 uint2s
        std::optional<gpu::DeviceBuffer> logits_seq;     // 1 uint64_t
        std::optional<gpu::DeviceBuffer> barrier_flag;   // 2 uint2s
        std::optional<gpu::DeviceBuffer> barrier_seq;    // 1 uint64_t
        std::optional<gpu::DeviceBuffer> broadcast_flag; // 2 uint2s
        std::optional<gpu::DeviceBuffer> broadcast_seq;  // 1 uint64_t
        std::optional<gpu::DeviceBuffer> broadcast;      // rank 0 -> rank 1 slot (rank 0's unused)
    };

    std::array<int, 2> devices = {0, 0};
    int64_t ll_slot_lines_ = TpComm::kLlSlotLines;
    int64_t stage_elems = 0;
    int64_t stage_slot_stride = 0; // 8-element padded stride in uint16_t (16-byte aligned per parity slot)
    std::array<RankBufs, 2> bufs;
    size_t broadcast_bytes = 0;
    mutable std::array<uint64_t, 2> stage_seq = {0, 0};
    size_t per_gpu_bytes = 0;
    float* rank0_logits_ = nullptr;

    int world_size() const override { return 2; }
    int device(int rank) const override { return devices[size_t(rank)]; }
    CommTransport transport() const override { return CommTransport::P2p; }
    size_t device_bytes() const override { return per_gpu_bytes; }
    size_t host_bytes() const override { return 0; }
    int64_t ll_slot_lines() const override { return ll_slot_lines_; }
    std::vector<int> rank0_logits_access_devices() const override { return {devices[0], devices[1]}; }

    const uint16_t* reduce_f32(int rank, float* x, int64_t n_elems, cudaStream_t stream) const override {
        if (n_elems <= 0)
            return nullptr;
        const auto& me = bufs[size_t(rank)];
        const auto& peer = bufs[size_t(1 - rank)];
        if (n_elems <= ll_slot_lines_) {
            kernels::comm_allreduce_f32_p2p_ll(x, n_elems, static_cast<uint64_t*>(me.ll_seq->data()),
                                               static_cast<const uint2*>(me.ll_inbox->data()),
                                               static_cast<uint2*>(peer.ll_inbox->data()), ll_slot_lines_, stream);
            return nullptr;
        }
        if (n_elems > stage_elems)
            fatal("TpComm::reduce_f32: {} elements exceed the {}-element stage", n_elems, stage_elems);
        const uint64_t seq = ++stage_seq[size_t(rank)];
        const uint32_t flag = uint32_t(seq) == 0u ? 1u : uint32_t(seq);
        const int slot = int(seq & 1u);
        auto* my_send = static_cast<uint16_t*>(me.send_stage->data());
        auto* my_stage = static_cast<uint16_t*>(me.stage->data()) + int64_t(slot) * stage_slot_stride;
        auto* peer_stage = static_cast<uint16_t*>(peer.stage->data()) + int64_t(slot) * stage_slot_stride;
        kernels::comm_narrow_f32_to_f16(x, my_send, n_elems, stream);
        gpu::copy_peer_async(peer_stage, devices[size_t(1 - rank)], my_send, devices[size_t(rank)],
                             size_t(n_elems) * sizeof(uint16_t), stream);
        kernels::comm_stage_barrier_p2p(flag, slot, static_cast<const uint2*>(me.stage_flag->data()),
                                        static_cast<uint2*>(peer.stage_flag->data()), stream);
        return my_stage;
    }

    void all_reduce_f32(int rank, float* x, int64_t n_elems, cudaStream_t stream) const override {
        if (n_elems <= 0)
            return;
        // Reuse the 2-slot stage buffer as FP32 (half as many floats per parity slot) for exact FP32 reduces.
        const int64_t fp32_slot_elems = std::max<int64_t>(1, stage_slot_stride / 2);
        const auto& me = bufs[size_t(rank)];
        const auto& peer = bufs[size_t(1 - rank)];
        for (int64_t off = 0; off < n_elems; off += fp32_slot_elems) {
            const int64_t chunk = std::min(fp32_slot_elems, n_elems - off);
            if (chunk <= ll_slot_lines_) {
                kernels::comm_allreduce_f32_p2p_ll(x + off, chunk, static_cast<uint64_t*>(me.ll_seq->data()),
                                                   static_cast<const uint2*>(me.ll_inbox->data()),
                                                   static_cast<uint2*>(peer.ll_inbox->data()), ll_slot_lines_, stream);
                continue;
            }
            const uint64_t seq = ++stage_seq[size_t(rank)];
            const uint32_t flag = uint32_t(seq) == 0u ? 1u : uint32_t(seq);
            const int slot = int(seq & 1u);
            auto* my_stage = static_cast<float*>(me.stage->data()) + int64_t(slot) * fp32_slot_elems;
            auto* peer_stage = static_cast<float*>(peer.stage->data()) + int64_t(slot) * fp32_slot_elems;
            gpu::copy_peer_async(peer_stage, devices[size_t(1 - rank)], x + off, devices[size_t(rank)],
                                 size_t(chunk) * sizeof(float), stream);
            kernels::comm_stage_wait_add_f32_p2p(flag, slot, static_cast<const uint2*>(me.stage_flag->data()),
                                                 static_cast<uint2*>(peer.stage_flag->data()), x + off, my_stage, chunk,
                                                 stream);
        }
    }

    void all_reduce_f32_rms_norm(int rank, float* x, const float* gamma, int64_t n_rows, int64_t row_size,
                                 int64_t gamma_rows, float eps, cudaStream_t stream) const override {
        if (n_rows <= 0)
            return;
        if (row_size <= 0 || gamma_rows <= 0)
            fatal("TpComm::all_reduce_f32_rms_norm: invalid shape {} x {} (gamma rows {})", n_rows, row_size,
                  gamma_rows);
        const int64_t n_elems = n_rows * row_size;
        if (n_rows == 1 && n_elems <= ll_slot_lines_) {
            const auto& me = bufs[size_t(rank)];
            const auto& peer = bufs[size_t(1 - rank)];
            kernels::rms_norm_allreduce_f32_ll(x, gamma, row_size, eps, static_cast<uint64_t*>(me.ll_seq->data()),
                                               me.ll_inbox->data(), peer.ll_inbox->data(), ll_slot_lines_, stream);
            return;
        }
        all_reduce_f32(rank, x, n_elems, stream);
        kernels::rms_norm(x, gamma, x, n_rows, row_size, gamma_rows, eps, stream);
    }

    void set_rank0_logits(float* ptr) override { rank0_logits_ = ptr; }
    float* rank0_logits() const override { return rank0_logits_; }

    void gather_logits_f32(int rank, const float* local_logits, int64_t n_rows, int64_t local_vocab,
                           int64_t vocab_offset, int64_t full_vocab, cudaStream_t stream) const override {
        if (n_rows <= 0 || local_vocab <= 0)
            return;
        float* dst = rank0_logits_ + vocab_offset;
        if (rank == 0) {
            if (local_logits != dst || n_rows > 1)
                kernels::comm_copy_rows_f32(dst, full_vocab, local_logits, local_vocab, n_rows, local_vocab, stream);
            const auto& me = bufs[0];
            kernels::comm_wait_p2p(static_cast<uint64_t*>(me.logits_seq->data()),
                                   static_cast<const uint2*>(me.logits_flag->data()), stream);
        } else {
            kernels::comm_copy_rows_f32(dst, full_vocab, local_logits, local_vocab, n_rows, local_vocab, stream);
            const auto& me = bufs[1];
            const auto& r0 = bufs[0];
            kernels::comm_signal_p2p(static_cast<uint64_t*>(me.logits_seq->data()),
                                     static_cast<uint2*>(r0.logits_flag->data()), stream);
        }
    }

    void barrier(int rank, cudaStream_t stream) const override {
        if (rank < 0 || rank > 1)
            fatal("TpComm::barrier: rank {} is outside 0..1", rank);
        const auto& me = bufs[size_t(rank)];
        const auto& peer = bufs[size_t(1 - rank)];
        kernels::comm_barrier_p2p(static_cast<uint64_t*>(me.barrier_seq->data()),
                                  static_cast<const uint2*>(me.barrier_flag->data()),
                                  static_cast<uint2*>(peer.barrier_flag->data()), stream);
    }

    Result<const void*> broadcast(int rank, const void* src, size_t bytes, cudaStream_t stream) const override {
        if (rank < 0 || rank > 1)
            return make_error("TpComm::broadcast: rank {} is outside 0..1", rank);
        if (bytes == 0)
            return make_error("TpComm::broadcast: 0 bytes");
        if (bytes > broadcast_bytes || !bufs[1].broadcast)
            return make_error("TpComm::broadcast: {} bytes exceed the {}-byte slot", bytes, broadcast_bytes);
        if (rank == 0) {
            if (src == nullptr)
                return make_error("TpComm::broadcast: rank 0 has nothing to send");
            const auto& r0 = bufs[0];
            const auto& r1 = bufs[1];
            // Unified addressing copy_async (cudaMemcpyDefault) is graph-capturable across P2P devices, whereas
            // cudaMemcpyPeerAsync is rejected during stream capture.
            gpu::copy_async(r1.broadcast->data(), src, bytes, stream);
            kernels::comm_signal_p2p(static_cast<uint64_t*>(r0.broadcast_seq->data()),
                                     static_cast<uint2*>(r1.broadcast_flag->data()), stream);
            return src;
        }
        const auto& r1 = bufs[1];
        kernels::comm_wait_p2p(static_cast<uint64_t*>(r1.broadcast_seq->data()),
                               static_cast<const uint2*>(r1.broadcast_flag->data()), stream);
        return static_cast<const void*>(r1.broadcast->data());
    }
};

} // namespace

Result<std::unique_ptr<TpComm::Backend>> create_p2p_backend(std::span<const int> devices, const TpCommConfig& cfg) {
    if (devices.size() != 2)
        return make_error("TpComm[p2p]: direct P2P currently supports 2 devices, got {}", devices.size());

    AM_CHECK(gpu::enable_peer_access(devices[0], devices[1]));
    AM_CHECK(gpu::enable_peer_access(devices[1], devices[0]));

    auto b = std::make_unique<P2pBackend>();
    b->devices = {devices[0], devices[1]};
    b->ll_slot_lines_ = cfg.ll_slot_lines;
    b->stage_elems = cfg.stage_elems;
    b->stage_slot_stride = (cfg.stage_elems + 7) & ~int64_t(7);
    b->broadcast_bytes = cfg.broadcast_bytes;

    const size_t ll_bytes = size_t(2) * size_t(b->ll_slot_lines_) * sizeof(uint2);
    const size_t stage_bytes = size_t(2) * size_t(b->stage_slot_stride) * sizeof(uint16_t);
    const size_t send_stage_bytes = size_t(b->stage_slot_stride) * sizeof(uint16_t);
    const size_t flag_bytes = 2 * sizeof(uint2);
    const size_t seq_bytes = sizeof(uint64_t);
    b->per_gpu_bytes =
        ll_bytes + stage_bytes + send_stage_bytes + 4 * flag_bytes + 4 * seq_bytes + cfg.broadcast_bytes;

    for (int r = 0; r < 2; ++r) {
        const int dev = devices[size_t(r)];
        auto& rb = b->bufs[size_t(r)];
        AM_TRY(rb.ll_inbox, gpu::DeviceBuffer::create(dev, ll_bytes));
        AM_TRY(rb.ll_seq, gpu::DeviceBuffer::create(dev, seq_bytes));
        AM_TRY(rb.stage, gpu::DeviceBuffer::create(dev, stage_bytes));
        AM_TRY(rb.send_stage, gpu::DeviceBuffer::create(dev, send_stage_bytes));
        AM_TRY(rb.stage_flag, gpu::DeviceBuffer::create(dev, flag_bytes));
        AM_TRY(rb.logits_flag, gpu::DeviceBuffer::create(dev, flag_bytes));
        AM_TRY(rb.logits_seq, gpu::DeviceBuffer::create(dev, seq_bytes));
        AM_TRY(rb.barrier_flag, gpu::DeviceBuffer::create(dev, flag_bytes));
        AM_TRY(rb.barrier_seq, gpu::DeviceBuffer::create(dev, seq_bytes));
        AM_TRY(rb.broadcast_flag, gpu::DeviceBuffer::create(dev, flag_bytes));
        AM_TRY(rb.broadcast_seq, gpu::DeviceBuffer::create(dev, seq_bytes));
        if (cfg.broadcast_bytes > 0) {
            AM_TRY(rb.broadcast, gpu::DeviceBuffer::create(dev, cfg.broadcast_bytes));
        }

        AM_TRY(gpu::Stream s, gpu::Stream::create(dev));
        gpu::memset_async(rb.ll_inbox->data(), 0, ll_bytes, s);
        gpu::memset_async(rb.ll_seq->data(), 0, seq_bytes, s);
        gpu::memset_async(rb.stage_flag->data(), 0, flag_bytes, s);
        gpu::memset_async(rb.logits_flag->data(), 0, flag_bytes, s);
        gpu::memset_async(rb.logits_seq->data(), 0, seq_bytes, s);
        gpu::memset_async(rb.barrier_flag->data(), 0, flag_bytes, s);
        gpu::memset_async(rb.barrier_seq->data(), 0, seq_bytes, s);
        gpu::memset_async(rb.broadcast_flag->data(), 0, flag_bytes, s);
        gpu::memset_async(rb.broadcast_seq->data(), 0, seq_bytes, s);
        s.sync();
    }

    return std::unique_ptr<TpComm::Backend>(std::move(b));
}

} // namespace am::detail
