#include "runtime/tp_comm_internal.h"

#include "base/log.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/activations.h"
#include "kernels/comm.h"
#include "kernels/norm.h"

#include <algorithm>
#include <cstring>
#include <optional>
#include <utility>
#include <vector>

namespace am::detail {

namespace {

// N-rank mapped-pinned host RAM backend (works on any PCIe/NUMA topology without P2P):
// - Small tensors (<= ll_slot_lines): zero-copy float4 kernel with single-thread release/acquire polling
//   and canonical 0..world_size-1 FP32 reduction order (graph-capturable).
// - Large tensors (> ll_slot_lines): hardware DMA (cudaMemcpyAsync) through 2-slot pinned host stage.
// - gather_logits_f32 & broadcast: 1 fixed pinned host buffer + hidden backpressure flag (graph-capturable DMA).
// - barrier: 64-bit monotonic system-fenced flags in pinned host RAM (graph-capturable).
class HostBackend final : public TpComm::Backend {
public:
    struct RankBufs {
        std::optional<gpu::DeviceBuffer> ll_seq;           // 1 uint64_t
        std::optional<gpu::DeviceBuffer> ll_cta_done;      // 1 uint32_t
        std::optional<gpu::DeviceBuffer> stage;            // 2 * stage_slot_stride uint16_t (local recv buffer)
        std::optional<gpu::DeviceBuffer> send_stage;       // stage_slot_stride uint16_t (local FP16 send buffer)
        std::optional<gpu::DeviceBuffer> logits_ready_seq; // 1 uint64_t
        std::optional<gpu::DeviceBuffer> logits_done_seq;  // 1 uint64_t
        std::optional<gpu::DeviceBuffer> barrier_seq;      // 1 uint64_t
        std::optional<gpu::DeviceBuffer> bcast_ready_seq;  // 1 uint64_t
        std::optional<gpu::DeviceBuffer> bcast_done_seq;   // 1 uint64_t
        std::optional<gpu::DeviceBuffer> broadcast;        // fixed local VRAM broadcast recv slot
    };

    std::vector<int> devices;
    int world_size_ = 0;
    int64_t ll_slot_lines_ = TpComm::kLlSlotLines;
    int64_t ll_slot_stride = 0;    // 4-element padded float stride (16-byte aligned per slot)
    int64_t stage_elems = 0;
    int64_t stage_slot_stride = 0; // 8-element padded uint16_t stride (16-byte aligned per slot)
    int64_t logits_stage_elems = 0;
    size_t broadcast_bytes = 0;

    std::vector<RankBufs> bufs;
    mutable std::vector<uint64_t> stage_seq;

    // Shared mapped-pinned host buffers (accessible zero-copy and via DMA from every GPU).
    std::optional<gpu::PinnedBuffer> host_ll_data;            // [W, 2, ll_slot_stride] floats
    std::optional<gpu::PinnedBuffer> host_ll_flags;           // [W, kHostLlMaxBlocks, kHostFlagStrideU64] u64
    std::optional<gpu::PinnedBuffer> host_stage;              // [W, 2, stage_slot_stride] uint16_t
    std::optional<gpu::PinnedBuffer> host_stage_flags;        // [W, kHostFlagStrideU64] u64
    std::optional<gpu::PinnedBuffer> host_logits;             // [logits_stage_elems] floats
    std::optional<gpu::PinnedBuffer> host_logits_ready_flags; // [W, kHostFlagStrideU64] u64
    std::optional<gpu::PinnedBuffer> host_logits_done_flags;  // [W, kHostFlagStrideU64] u64
    std::optional<gpu::PinnedBuffer> host_barrier_flags;      // [W, kHostFlagStrideU64] u64
    std::optional<gpu::PinnedBuffer> host_bcast;              // broadcast_bytes
    std::optional<gpu::PinnedBuffer> host_bcast_ready_flags;  // [W, kHostFlagStrideU64] u64
    std::optional<gpu::PinnedBuffer> host_bcast_done_flags;   // [W, kHostFlagStrideU64] u64

    size_t per_gpu_bytes = 0;
    size_t shared_host_bytes = 0;
    float* rank0_logits_ = nullptr;

    void check_rank(int rank, const char* fn) const {
        if (rank < 0 || rank >= world_size_)
            fatal("TpComm::{}: rank {} is outside 0..{}", fn, rank, world_size_ - 1);
    }

    uint16_t* host_stage_f16(int rank, int slot) const {
        return static_cast<uint16_t*>(host_stage->device_ptr()) +
               (int64_t(rank) * 2 + int64_t(slot)) * stage_slot_stride;
    }

    float* host_stage_f32(int rank, int slot, int64_t fp32_slot_elems) const {
        return static_cast<float*>(host_stage->device_ptr()) + (int64_t(rank) * 2 + int64_t(slot)) * fp32_slot_elems;
    }

    static uint64_t* flag_of(const std::optional<gpu::PinnedBuffer>& buf, int rank) {
        return static_cast<uint64_t*>(buf->device_ptr()) + int64_t(rank) * kernels::kHostFlagStrideU64;
    }

    int world_size() const override { return world_size_; }
    int device(int rank) const override { return devices[size_t(rank)]; }
    CommTransport transport() const override { return CommTransport::Host; }
    size_t device_bytes() const override { return per_gpu_bytes; }
    size_t host_bytes() const override { return shared_host_bytes; }
    int64_t ll_slot_lines() const override { return ll_slot_lines_; }
    std::vector<int> rank0_logits_access_devices() const override { return {devices[0]}; }

    const uint16_t* reduce_f32(int rank, float* x, int64_t n_elems, cudaStream_t stream) const override {
        if (n_elems <= 0)
            return nullptr;
        check_rank(rank, "reduce_f32");
        const auto& me = bufs[size_t(rank)];
        if (n_elems <= ll_slot_lines_) {
            kernels::comm_allreduce_f32_host(x, n_elems, rank, world_size_, static_cast<uint64_t*>(me.ll_seq->data()),
                                             static_cast<uint32_t*>(me.ll_cta_done->data()),
                                             static_cast<float*>(host_ll_data->device_ptr()),
                                             static_cast<uint64_t*>(host_ll_flags->device_ptr()), ll_slot_stride,
                                             stream);
            return nullptr;
        }
        if (n_elems > stage_elems)
            fatal("TpComm::reduce_f32: {} elements exceed the {}-element stage", n_elems, stage_elems);

        const uint64_t seq = ++stage_seq[size_t(rank)];
        const int slot = int(seq & 1u);
        auto* my_send = static_cast<uint16_t*>(me.send_stage->data());
        auto* my_recv = static_cast<uint16_t*>(me.stage->data()) + int64_t(slot) * stage_slot_stride;
        const size_t bytes = size_t(n_elems) * sizeof(uint16_t);

        kernels::comm_narrow_f32_to_f16(x, my_send, n_elems, stream);
        gpu::copy_async(host_stage_f16(rank, slot), my_send, bytes, stream);
        kernels::comm_stage_barrier_host(seq, static_cast<uint64_t*>(host_stage_flags->device_ptr()), rank, world_size_,
                                         stream);

        if (world_size_ == 2) {
            gpu::copy_async(my_recv, host_stage_f16(1 - rank, slot), bytes, stream);
            return my_recv;
        }

        // N > 2: accumulate in canonical rank order 0..W-1 for bit-identical FP32 sums across all ranks.
        if (rank != 0) {
            gpu::memset_async(x, 0, size_t(n_elems) * sizeof(float), stream);
            for (int r = 0; r < world_size_; ++r) {
                if (r == rank) {
                    kernels::comm_add_f16_inplace(x, my_send, n_elems, stream);
                } else {
                    gpu::copy_async(my_recv, host_stage_f16(r, slot), bytes, stream);
                    kernels::comm_add_f16_inplace(x, my_recv, n_elems, stream);
                }
            }
        } else {
            for (int r = 1; r < world_size_; ++r) {
                gpu::copy_async(my_recv, host_stage_f16(r, slot), bytes, stream);
                kernels::comm_add_f16_inplace(x, my_recv, n_elems, stream);
            }
        }
        return nullptr;
    }

    void all_reduce_f32(int rank, float* x, int64_t n_elems, cudaStream_t stream) const override {
        if (n_elems <= 0)
            return;
        check_rank(rank, "all_reduce_f32");
        const int64_t fp32_slot_elems = std::max<int64_t>(1, stage_slot_stride / 2);
        const auto& me = bufs[size_t(rank)];
        for (int64_t off = 0; off < n_elems; off += fp32_slot_elems) {
            const int64_t chunk = std::min(fp32_slot_elems, n_elems - off);
            if (chunk <= ll_slot_lines_) {
                kernels::comm_allreduce_f32_host(x + off, chunk, rank, world_size_,
                                                 static_cast<uint64_t*>(me.ll_seq->data()),
                                                 static_cast<uint32_t*>(me.ll_cta_done->data()),
                                                 static_cast<float*>(host_ll_data->device_ptr()),
                                                 static_cast<uint64_t*>(host_ll_flags->device_ptr()), ll_slot_stride,
                                                 stream);
                continue;
            }
            const uint64_t seq = ++stage_seq[size_t(rank)];
            const int slot = int(seq & 1u);
            auto* my_recv = static_cast<float*>(me.stage->data()) + int64_t(slot) * fp32_slot_elems;
            const size_t bytes = size_t(chunk) * sizeof(float);

            gpu::copy_async(host_stage_f32(rank, slot, fp32_slot_elems), x + off, bytes, stream);
            kernels::comm_stage_barrier_host(seq, static_cast<uint64_t*>(host_stage_flags->device_ptr()), rank,
                                             world_size_, stream);
            if (world_size_ == 2) {
                gpu::copy_async(my_recv, host_stage_f32(1 - rank, slot, fp32_slot_elems), bytes, stream);
                kernels::add_inplace(x + off, my_recv, chunk, stream);
            } else {
                // Canonical 0..W-1 FP32 sum order across all ranks.
                if (rank != 0)
                    gpu::copy_async(x + off, host_stage_f32(0, slot, fp32_slot_elems), bytes, stream);
                for (int r = 1; r < world_size_; ++r) {
                    gpu::copy_async(my_recv, host_stage_f32(r, slot, fp32_slot_elems), bytes, stream);
                    kernels::add_inplace(x + off, my_recv, chunk, stream);
                }
            }
        }
    }

    void all_reduce_f32_rms_norm(int rank, float* x, const float* gamma, int64_t n_rows, int64_t row_size,
                                 int64_t gamma_rows, float eps, cudaStream_t stream) const override {
        if (n_rows <= 0)
            return;
        check_rank(rank, "all_reduce_f32_rms_norm");
        if (row_size <= 0 || gamma_rows <= 0)
            fatal("TpComm::all_reduce_f32_rms_norm: invalid shape {} x {} (gamma rows {})", n_rows, row_size,
                  gamma_rows);
        const int64_t n_elems = n_rows * row_size;
        if (n_rows == 1 && n_elems <= ll_slot_lines_) {
            const auto& me = bufs[size_t(rank)];
            kernels::rms_norm_allreduce_f32_host(x, gamma, row_size, eps, rank, world_size_,
                                                 static_cast<uint64_t*>(me.ll_seq->data()),
                                                 static_cast<float*>(host_ll_data->device_ptr()),
                                                 static_cast<uint64_t*>(host_ll_flags->device_ptr()), ll_slot_stride,
                                                 stream);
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
        check_rank(rank, "gather_logits_f32");
        if (full_vocab <= 0 || full_vocab > logits_stage_elems)
            fatal("TpComm::gather_logits_f32: row width {} exceeds host logits stage {}", full_vocab,
                  logits_stage_elems);
        const int64_t max_chunk_rows = logits_stage_elems / full_vocab;
        auto* h_logits = static_cast<float*>(host_logits->device_ptr());
        const auto& me = bufs[size_t(rank)];

        for (int64_t row = 0; row < n_rows; row += max_chunk_rows) {
            const int64_t chunk_rows = std::min(max_chunk_rows, n_rows - row);
            const float* src = local_logits + row * local_vocab;

            if (rank == 0) {
                if (vocab_offset != 0)
                    fatal("TpComm::gather_logits_f32: expected rank 0 vocab_offset 0, got {}", vocab_offset);
                float* dst = rank0_logits_ + row * full_vocab;
                if (src != dst || chunk_rows > 1)
                    kernels::comm_copy_rows_f32(dst, full_vocab, src, local_vocab, chunk_rows, local_vocab, stream);

                kernels::comm_wait_all_host(static_cast<uint64_t*>(me.logits_ready_seq->data()),
                                            static_cast<const uint64_t*>(host_logits_ready_flags->device_ptr()), 0,
                                            world_size_, /*prior_seq=*/false, stream);

                const int64_t peer_vocab = full_vocab - local_vocab;
                if (peer_vocab > 0) {
                    if (chunk_rows == 1) {
                        gpu::copy_async(dst + local_vocab, h_logits + local_vocab, size_t(peer_vocab) * sizeof(float),
                                        stream);
                    } else {
                        Status st = gpu::copy_2d_async(dst + local_vocab, size_t(full_vocab) * sizeof(float),
                                                       h_logits + local_vocab, size_t(full_vocab) * sizeof(float),
                                                       size_t(peer_vocab) * sizeof(float), size_t(chunk_rows), stream);
                        if (!st.ok())
                            fatal("TpComm::gather_logits_f32: H2D copy failed: {}", st.error().message);
                    }
                }
                kernels::comm_signal_all_host(static_cast<uint64_t*>(me.logits_done_seq->data()),
                                              static_cast<uint64_t*>(host_logits_done_flags->device_ptr()), 0,
                                              world_size_, stream);
            } else {
                // Hidden backpressure: wait until rank 0 finished H2D reading the previous gather chunk.
                kernels::comm_wait_host(static_cast<uint64_t*>(me.logits_done_seq->data()),
                                        flag_of(host_logits_done_flags, rank), /*prior_seq=*/true, stream);
                if (chunk_rows == 1) {
                    gpu::copy_async(h_logits + vocab_offset, src, size_t(local_vocab) * sizeof(float), stream);
                } else {
                    Status st = gpu::copy_2d_async(h_logits + vocab_offset, size_t(full_vocab) * sizeof(float), src,
                                                   size_t(local_vocab) * sizeof(float),
                                                   size_t(local_vocab) * sizeof(float), size_t(chunk_rows), stream);
                    if (!st.ok())
                        fatal("TpComm::gather_logits_f32: D2H copy failed: {}", st.error().message);
                }
                kernels::comm_signal_host(static_cast<uint64_t*>(me.logits_ready_seq->data()),
                                          flag_of(host_logits_ready_flags, rank), stream);
            }
        }
    }

    void barrier(int rank, cudaStream_t stream) const override {
        check_rank(rank, "barrier");
        const auto& me = bufs[size_t(rank)];
        kernels::comm_barrier_host(static_cast<uint64_t*>(me.barrier_seq->data()),
                                   static_cast<uint64_t*>(host_barrier_flags->device_ptr()), rank, world_size_, stream);
    }

    Result<const void*> broadcast(int rank, const void* src, size_t bytes, cudaStream_t stream) const override {
        if (rank < 0 || rank >= world_size_)
            return make_error("TpComm::broadcast: rank {} is outside 0..{}", rank, world_size_ - 1);
        if (bytes == 0)
            return make_error("TpComm::broadcast: 0 bytes");
        if (bytes > broadcast_bytes || !host_bcast)
            return make_error("TpComm::broadcast: {} bytes exceed the {}-byte slot", bytes, broadcast_bytes);

        const auto& me = bufs[size_t(rank)];
        if (rank == 0) {
            if (src == nullptr)
                return make_error("TpComm::broadcast: rank 0 has nothing to send");
            kernels::comm_wait_all_host(static_cast<uint64_t*>(me.bcast_done_seq->data()),
                                        static_cast<const uint64_t*>(host_bcast_done_flags->device_ptr()), 0,
                                        world_size_, /*prior_seq=*/true, stream);
            gpu::copy_async(host_bcast->device_ptr(), src, bytes, stream);
            kernels::comm_signal_all_host(static_cast<uint64_t*>(me.bcast_ready_seq->data()),
                                          static_cast<uint64_t*>(host_bcast_ready_flags->device_ptr()), 0, world_size_,
                                          stream);
            return src;
        }
        kernels::comm_wait_host(static_cast<uint64_t*>(me.bcast_ready_seq->data()),
                                flag_of(host_bcast_ready_flags, rank), /*prior_seq=*/false, stream);
        gpu::copy_async(me.broadcast->data(), host_bcast->device_ptr(), bytes, stream);
        kernels::comm_signal_host(static_cast<uint64_t*>(me.bcast_done_seq->data()),
                                  flag_of(host_bcast_done_flags, rank), stream);
        return static_cast<const void*>(me.broadcast->data());
    }
};

Result<gpu::PinnedBuffer> alloc_zeroed_pinned(size_t bytes) {
    AM_TRY(gpu::PinnedBuffer buf, gpu::PinnedBuffer::create(bytes));
    std::memset(buf.host(), 0, bytes);
    return buf;
}

} // namespace

Result<std::unique_ptr<TpComm::Backend>> create_host_backend(std::span<const int> devices, const TpCommConfig& cfg) {
    auto b = std::make_unique<HostBackend>();
    b->devices.assign(devices.begin(), devices.end());
    b->world_size_ = int(devices.size());
    b->ll_slot_lines_ = cfg.ll_slot_lines;
    b->ll_slot_stride = (cfg.ll_slot_lines + 3) & ~int64_t(3);
    b->stage_elems = cfg.stage_elems;
    b->stage_slot_stride = (cfg.stage_elems + 7) & ~int64_t(7);
    b->logits_stage_elems = cfg.logits_stage_elems;
    b->broadcast_bytes = cfg.broadcast_bytes;
    b->bufs.resize(devices.size());
    b->stage_seq.assign(devices.size(), 0);

    const size_t W = devices.size();
    const size_t stage_bytes = size_t(2) * size_t(b->stage_slot_stride) * sizeof(uint16_t);
    const size_t send_stage_bytes = size_t(b->stage_slot_stride) * sizeof(uint16_t);
    const size_t seq_bytes = sizeof(uint64_t);
    const size_t cta_done_bytes = sizeof(uint32_t);
    b->per_gpu_bytes = stage_bytes + send_stage_bytes + 6 * seq_bytes + cta_done_bytes + cfg.broadcast_bytes;

    for (size_t r = 0; r < W; ++r) {
        const int dev = devices[r];
        auto& rb = b->bufs[r];
        AM_TRY(rb.ll_seq, gpu::DeviceBuffer::create(dev, seq_bytes));
        AM_TRY(rb.ll_cta_done, gpu::DeviceBuffer::create(dev, cta_done_bytes));
        AM_TRY(rb.stage, gpu::DeviceBuffer::create(dev, stage_bytes));
        AM_TRY(rb.send_stage, gpu::DeviceBuffer::create(dev, send_stage_bytes));
        AM_TRY(rb.logits_ready_seq, gpu::DeviceBuffer::create(dev, seq_bytes));
        AM_TRY(rb.logits_done_seq, gpu::DeviceBuffer::create(dev, seq_bytes));
        AM_TRY(rb.barrier_seq, gpu::DeviceBuffer::create(dev, seq_bytes));
        AM_TRY(rb.bcast_ready_seq, gpu::DeviceBuffer::create(dev, seq_bytes));
        AM_TRY(rb.bcast_done_seq, gpu::DeviceBuffer::create(dev, seq_bytes));
        if (cfg.broadcast_bytes > 0) {
            AM_TRY(rb.broadcast, gpu::DeviceBuffer::create(dev, cfg.broadcast_bytes));
        }

        AM_TRY(gpu::Stream s, gpu::Stream::create(dev));
        gpu::memset_async(rb.ll_seq->data(), 0, seq_bytes, s);
        gpu::memset_async(rb.ll_cta_done->data(), 0, cta_done_bytes, s);
        gpu::memset_async(rb.logits_ready_seq->data(), 0, seq_bytes, s);
        gpu::memset_async(rb.logits_done_seq->data(), 0, seq_bytes, s);
        gpu::memset_async(rb.barrier_seq->data(), 0, seq_bytes, s);
        gpu::memset_async(rb.bcast_ready_seq->data(), 0, seq_bytes, s);
        gpu::memset_async(rb.bcast_done_seq->data(), 0, seq_bytes, s);
        s.sync();
    }

    const size_t flag_rank_bytes = W * size_t(kernels::kHostFlagStrideU64) * sizeof(uint64_t);
    const size_t host_ll_data_bytes = W * size_t(2) * size_t(b->ll_slot_stride) * sizeof(float);
    const size_t host_ll_flags_bytes = W * size_t(kernels::kHostLlMaxBlocks) * size_t(kernels::kHostFlagStrideU64) *
                                       sizeof(uint64_t);
    const size_t host_stage_bytes = W * size_t(2) * size_t(b->stage_slot_stride) * sizeof(uint16_t);
    const size_t host_logits_bytes = size_t(b->logits_stage_elems) * sizeof(float);

    AM_TRY(b->host_ll_data, alloc_zeroed_pinned(host_ll_data_bytes));
    AM_TRY(b->host_ll_flags, alloc_zeroed_pinned(host_ll_flags_bytes));
    AM_TRY(b->host_stage, alloc_zeroed_pinned(host_stage_bytes));
    AM_TRY(b->host_stage_flags, alloc_zeroed_pinned(flag_rank_bytes));
    AM_TRY(b->host_logits, alloc_zeroed_pinned(host_logits_bytes));
    AM_TRY(b->host_logits_ready_flags, alloc_zeroed_pinned(flag_rank_bytes));
    AM_TRY(b->host_logits_done_flags, alloc_zeroed_pinned(flag_rank_bytes));
    AM_TRY(b->host_barrier_flags, alloc_zeroed_pinned(flag_rank_bytes));
    AM_TRY(b->host_bcast_ready_flags, alloc_zeroed_pinned(flag_rank_bytes));
    AM_TRY(b->host_bcast_done_flags, alloc_zeroed_pinned(flag_rank_bytes));
    if (cfg.broadcast_bytes > 0) {
        AM_TRY(b->host_bcast, alloc_zeroed_pinned(cfg.broadcast_bytes));
    }

    b->shared_host_bytes = host_ll_data_bytes + host_ll_flags_bytes + host_stage_bytes + host_logits_bytes +
                           6 * flag_rank_bytes + cfg.broadcast_bytes;

    return std::unique_ptr<TpComm::Backend>(std::move(b));
}

} // namespace am::detail
