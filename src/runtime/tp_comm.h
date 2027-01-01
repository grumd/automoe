#pragma once

#include "base/result.h"

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <span>
#include <vector>

namespace am {

enum class CommMode {
    Auto, // Use direct P2P when bidirectional peer access works across all devices, otherwise Host.
    P2p,  // Require direct P2P; fail at startup if unavailable.
    Host, // Force mapped-pinned host communication even when P2P is available.
};

enum class CommTransport {
    P2p,
    Host,
};

const char* comm_mode_name(CommMode mode);
const char* comm_transport_name(CommTransport transport);

struct TpCommConfig {
    // Largest tensor (elements) one reduce_f32 / all_reduce_f32 staged call may hand over (per parity slot).
    int64_t stage_elems = 2 << 20;
    // Fixed rank 0 -> peers broadcast slot size in bytes; 0 allocates nothing.
    size_t broadcast_bytes = 0;
    // Graph-capturable low-latency all-reduce capacity in floats (floored at TpComm::kLlSlotLines).
    int64_t ll_slot_lines = 65536;
    // Host-backed logits staging capacity in floats (0 -> TpComm::kDefaultLogitsStageElems).
    // Decode/verify gathers fitting within this run in a single graph-capturable DMA; larger eager gathers chunk.
    int64_t logits_stage_elems = 0;
    CommMode mode = CommMode::Auto;
};

// Multi-GPU tensor-parallel communicator (ARCHITECTURE.md).
// Transparently selects direct P2P or mapped-pinned host RAM based on system topology and CommMode:
// - Graph-capturable exact-FP32 low-latency all-reduce (and fused 1-row RMS norm) for decode/verify
// - Staged FP16/FP32 all-reduce for large prefill/vision tensors
// - Graph-capturable vocab logits gather to rank 0, system-fenced barrier, and rank 0 -> peers broadcast
class TpComm {
public:
    struct Backend;
    static constexpr int64_t kLlSlotLines = 65536;                // 32 tokens x 2048 floats
    static constexpr int64_t kStageElems = 2 << 20;               // default prefill stage: 2M floats
    static constexpr int64_t kDefaultLogitsStageElems = 8 << 20;  // 32 MiB pinned host RAM for host logits gather

    static Result<TpComm> create(std::span<const int> devices, const TpCommConfig& cfg = {});
    TpComm(TpComm&&) noexcept;
    TpComm& operator=(TpComm&&) noexcept;
    ~TpComm();

    int world_size() const;
    int device(int rank) const;
    CommTransport transport() const;
    const char* transport_name() const;
    size_t device_bytes() const; // fixed comm VRAM per GPU
    size_t host_bytes() const;   // fixed pinned host RAM shared across ranks (0 for P2P)
    int64_t ll_slot_lines() const;

    // Devices that require VMM access to rank 0's elastic logits gather buffer (`tp_logits_buf`):
    // every device on P2P, or only `{device(0)}` on Host.
    std::vector<int> rank0_logits_access_devices() const;

    // In-place FP32 sum across all ranks on `rank`'s stream for small tensors (<= ll_slot_lines, exact FP32,
    // graph-capturable). For larger tensors on 2-rank setups it narrows this rank's partial to FP16 (rounding `x` in
    // place to the same FP16 values so ranks hold bit-identical sums), transfers the FP16 payload, synchronizes, and
    // returns a local-VRAM FP16 pointer holding the peer's partial so the caller can fold the add into its consumer
    // (e.g. HC post norm). Returns nullptr whenever the full sum is already materialized in `x` (LL path, world_size
    // > 2, or n_elems <= 0).
    const uint16_t* reduce_f32(int rank, float* x, int64_t n_elems, cudaStream_t stream) const;

    // In-place exact-FP32 sum across all ranks for any tensor size, chunked into stage slices when larger than the
    // stage buffer. The final sum is always materialized in `x`.
    void all_reduce_f32(int rank, float* x, int64_t n_elems, cudaStream_t stream) const;

    // In-place FP32 sum followed by RMS norm over each row. For single-row decode-sized tensors this uses a fused
    // 1-CTA kernel (exact FP32, graph-capturable); otherwise equivalent to all_reduce_f32 + rms_norm.
    void all_reduce_f32_rms_norm(int rank, float* x, const float* gamma, int64_t n_rows, int64_t row_size,
                                 int64_t gamma_rows, float eps, cudaStream_t stream) const;

    // Registers rank 0's full logits destination buffer [n_out, n_vocab] (fixed DeviceBuffer or elastic VirtualBuffer).
    void set_rank0_logits(float* ptr);
    float* rank0_logits() const;

    // Gathers each rank's local logits [n_rows, local_vocab] into rank 0's full logits [n_rows, full_vocab].
    // Graph-capturable when [n_rows, full_vocab] fits in the gather stage (all decode/verify steps).
    void gather_logits_f32(int rank, const float* local_logits, int64_t n_rows, int64_t local_vocab,
                           int64_t vocab_offset, int64_t full_vocab, cudaStream_t stream) const;

    // Graph-capturable symmetric barrier with system-scope memory fences on entry and exit (orders mapped-pinned host
    // writes on one rank before reads on peers).
    void barrier(int rank, cudaStream_t stream) const;

    // Rank 0 sends `bytes` of `src` to all non-zero ranks' fixed local-VRAM slots; non-zero ranks wait and return
    // their local slot (their `src` is ignored). Graph-capturable and enqueue-order independent.
    Result<const void*> broadcast(int rank, const void* src, size_t bytes, cudaStream_t stream) const;

private:
    explicit TpComm(std::unique_ptr<Backend> backend);
    std::unique_ptr<Backend> backend_;
};

} // namespace am
