#pragma once

#include "base/result.h"

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <span>

namespace am {

// Two-GPU tensor-parallel P2P communicator (ARCHITECTURE.md 7).
// Owns fixed P2P DeviceBuffers on both ranks (outside the elastic ChunkPool so remaps never touch peer access):
// - 1-CTA LL inbox (2 parity slots of 65,536 floats = 1 MiB/GPU) for low-latency graph-capturable decode all-reduce
// - 2-slot FP16 staging buffer + 1-slot local FP16 send buffer (12 MiB/GPU at 2M elems) for prefill all-reduce
// - 2-slot one-way signal flags for LM head logits gather to rank 0
// - an optional one-way rank 0 -> rank 1 broadcast slot and its event (e.g. a drafter's rows for the shared LM head)
class TpComm {
public:
    static constexpr int64_t kLlSlotLines = 65536;    // 32 tokens x 2048 floats (512 KiB/slot, 1 MiB/GPU)
    static constexpr int64_t kStageElems = 2 << 20;   // fallback stage size: 2M floats = 8 MiB/slot, 16 MiB/GPU

    // `stage_elems` is the largest tensor one all_reduce_f32 call may hand over (one per parity slot).
    // `broadcast_bytes` sizes the fixed one-way rank 0 -> rank 1 broadcast slot; 0 allocates nothing. The slot is
    // allocated on both ranks (rank 0's stays unused) so both GPUs' fixed P2P footprint stays symmetric.
    // `ll_slot_lines` sizes each parity slot of the 1-CTA graph-capturable LL inbox (floats; floored at kLlSlotLines).
    static Result<TpComm> create(std::span<const int> devices, int64_t stage_elems = kStageElems,
                                 size_t broadcast_bytes = 0, int64_t ll_slot_lines = kLlSlotLines);
    TpComm(TpComm&&) noexcept;
    TpComm& operator=(TpComm&&) noexcept;
    ~TpComm();

    int world_size() const;
    int device(int rank) const;
    size_t device_bytes() const; // fixed P2P VRAM per GPU
    int64_t ll_slot_lines() const;

    // In-place FP32 sum across both ranks on `rank`'s stream for small tensors (the 1-CTA LL kernel, bit-exact FP32).
    // For large tensors (> kLlSlotLines) it narrows this rank's partial to FP16 (rounding `x` in place to the same
    // FP16 values so both ranks produce bit-identical FP32 sums), peer-copies the FP16 payload into the peer's stage
    // slot, waits at the peer's barrier, and returns this rank's FP16 stage slot holding the peer's partial; the caller
    // widens and adds it to `x` in FP32 (the model folds that add into its HC consumer). Returns nullptr when the sum
    // is already in `x` (the LL path, single GPU, or n <= 0).
    const uint16_t* reduce_f32(int rank, float* x, int64_t n_elems, cudaStream_t stream) const;

    // In-place FP32 sum across both ranks for any tensor size, chunked into `stage_elems` slices when larger than
    // the P2P stage buffer. The final sum is always materialized in `x`.
    void all_reduce_f32(int rank, float* x, int64_t n_elems, cudaStream_t stream) const;

    // In-place FP32 sum followed by RMS norm over each row. For one-row decode-sized tensors this uses the fused
    // LL kernel (one launch, exact FP32); otherwise it is equivalent to all_reduce_f32 + rms_norm.
    void all_reduce_f32_rms_norm(int rank, float* x, const float* gamma, int64_t n_rows, int64_t row_size,
                                 int64_t gamma_rows, float eps, cudaStream_t stream) const;

    // Raw device pointers of this rank's 1-CTA LL all-reduce inbox slot (for fused kernels that use the same
    // protocol without a separate pass).
    struct LlSlot {
        uint64_t* seq_dev = nullptr;
        const void* my_lines = nullptr;
        void* peer_lines = nullptr;
        int64_t slot_lines = 0;
    };
    LlSlot ll_slot(int rank) const;

    // Registers rank 0's full logits destination buffer [n_out, n_vocab] (fixed DeviceBuffer address) so rank 1 can
    // write its vocab slice directly into it inside a captured graph.
    void set_rank0_logits(float* ptr);
    float* rank0_logits() const;

    // Gathers each rank's local logits [n_rows, local_vocab] into rank 0's full logits [n_rows, full_vocab].
    // Rank 0 writes its slice [0, vocab_offset_r0 + local_vocab) and waits for rank 1's P2P write;
    // Rank 1 writes its slice [vocab_offset, vocab_offset + local_vocab) directly into rank 0's buffer and signals.
    void gather_logits_f32(int rank, const float* local_logits, int64_t n_rows, int64_t local_vocab,
                           int64_t vocab_offset, int64_t full_vocab, cudaStream_t stream) const;

    // Graph-capturable two-rank barrier with system-scope memory fences on entry and exit (orders mapped-pinned host
    // writes on one rank before reads on the peer).
    void barrier(int rank, cudaStream_t stream) const;

    // Rank 0 peer-copies `bytes` of `src` into rank 1's fixed slot and records an event; rank 1 waits and reads its
    // slot (its `src` is ignored). Returns rank 0's `src`, or rank 1's slot. Rank 0's call must be enqueued first, and
    // successive broadcasts must be ordered after rank 1's consumer (e.g. by the gather_logits signal). Uses a
    // cross-device event, so it is not graph-capturable.
    Result<const void*> broadcast(int rank, const void* src, size_t bytes, cudaStream_t stream) const;

private:
    struct Impl;
    explicit TpComm(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace am
