#pragma once

#include "base/cpu.h"
#include "base/result.h"
#include "gguf/gguf.h"
#include "kernels/kernels.h"

#include <memory>
#include <span>
#include <string>
#include <vector>

namespace am {

// What a model tells the runtime about one MoE layer's routed experts. The runtime knows MoE FFNs
// (gate, up, down, an activation), never the model around them.
struct MoeLayerDesc {
    int layer = 0;
    int n_expert = 0;
    int top_k = 0;
    // Either gate and up as separate banks, or one fused gate_up bank (GGUF files use both forms).
    const TensorInfo* gate = nullptr;
    const TensorInfo* up = nullptr;
    const TensorInfo* gate_up = nullptr;
    const TensorInfo* down = nullptr;
};

// Where every routed expert's bytes live: all banks in pinned host RAM (ARCHITECTURE.md section 4); the VRAM cache
// is MoeExecutor's. Later locations (RAM saver re-reads from the GGUF) change only this class's bookkeeping.
class ExpertStore {
public:
    // Copies every bank of `layers` from the GGUF mmap into one pinned buffer, on one I/O thread per physical
    // core of `cpu`. Fails before allocating when the banks don't fit `ram_budget_bytes` (total RAM minus the
    // --keep-free-ram-mib reserve), capped by MemAvailable.
    static Result<ExpertStore> load(std::span<const MoeLayerDesc> layers, const CpuInfo& cpu,
                                    uint64_t ram_budget_bytes);
    ExpertStore(ExpertStore&&) noexcept;
    ExpertStore& operator=(ExpertStore&&) noexcept;
    ~ExpertStore();

    struct LayerBanks {
        int top_k = 0;
        kernels::BankView gate, up, gate_up, down; // views into pinned host memory, zero-copy readable
    };
    bool has_layer(int layer) const;
    int layer_end() const;                         // one past the highest layer index (0 when empty)
    const LayerBanks& host_banks(int layer) const; // calls fatal() for a layer that has no banks
    size_t bytes() const;                          // the pinned buffer, alignment padding included

private:
    struct Impl;
    explicit ExpertStore(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

// What the expert cache counted since create(), for logs and benchmarks.
struct MoeCacheStats {
    struct Pool {
        std::string layout; // gate/up/down (or gate_up/down) quant types
        int slots = 0;
        int experts = 0; // the pool's layers x n_expert
    };
    struct Layer {
        int pool = -1;       // -1: not a MoE layer
        uint64_t calls = 0;  // run() calls with tokens
        uint64_t active = 0; // distinct experts routed, summed over calls
        uint64_t misses = 0; // of those, the ones fetched into a slot
    };
    std::vector<Pool> pools;
    std::vector<Layer> layers; // indexed by model layer
};

// Computes one MoE layer's routed experts, wherever they live:
//   out[t] = sum_j topk_weights[t, j] * down_e(silu(gate_e(x[t])) * up_e(x[t])),  e = topk_ids[t, j]
//          + sigmoid(shared_gate_logits[t * shared_gate_stride]) * shared_out[t]  (when shared_out != nullptr)
// Experts are computed from a fixed-size VRAM cache (ARCHITECTURE.md section 4). There is one slot pool per
// expert layout; each call classifies its routes on the GPU, fetches the misses from the ExpertStore's pinned banks
// into least recently used slots, then multiplies on the slots. No host sync, so run() is graph-capturable.
// An optional CPU pool takes a share; callers don't change. `store` must outlive the MoeExecutor.
class MoeExecutor {
public:
    // Splits cache_bytes between the pools by layer count, rounded down to whole slots (at most one per expert).
    // Fails when a pool gets fewer slots than its layers' n_expert (one call can route to every expert of a layer).
    static Result<MoeExecutor> create(ExpertStore& store, int device, int max_tokens, size_t cache_bytes);
    // The smallest cache_bytes that create() accepts for `store`.
    static size_t cache_floor_bytes(const ExpertStore& store);
    // The VRAM create() allocates, in one allocation, for these arguments; SIZE_MAX when create() would fail.
    static size_t device_bytes(const ExpertStore& store, int max_tokens, size_t cache_bytes);
    MoeExecutor(MoeExecutor&&) noexcept;
    MoeExecutor& operator=(MoeExecutor&&) noexcept;
    ~MoeExecutor();

    int max_tokens() const;
    size_t cache_bytes() const;   // VRAM of the slots
    size_t scratch_bytes() const; // VRAM of the slot tables, counters and per-call buffers

    void run(int layer, const float* x, const int32_t* topk_ids, const float* topk_weights, int64_t n_tokens,
             float* out, cudaStream_t stream, const float* shared_out = nullptr,
             const float* shared_gate_logits = nullptr, int64_t shared_gate_stride = 0);

    // Copies the counters back after the work queued on `stream`, and syncs it. Not for the hot path.
    MoeCacheStats stats(cudaStream_t stream) const;

private:
    struct Impl;
    explicit MoeExecutor(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace am
