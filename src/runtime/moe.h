#pragma once

#include "base/cpu.h"
#include "base/result.h"
#include "gguf/gguf.h"
#include "kernels/kernels.h"

#include <memory>
#include <span>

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

// Where every routed expert's bytes live: all banks in pinned host RAM (ARCHITECTURE.md section 4).
// Later locations (VRAM slots, RAM saver re-reads from the GGUF) change only this class's bookkeeping.
class ExpertStore {
public:
    // Copies every bank of `layers` from the GGUF mmap into one pinned buffer, on one I/O thread per physical
    // core of `cpu`. Fails before allocating when MemAvailable can't hold the banks plus a margin.
    static Result<ExpertStore> load(std::span<const MoeLayerDesc> layers, const CpuInfo& cpu);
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

// Computes one MoE layer's routed experts, wherever they live:
//   out[t] = sum_j topk_weights[t, j] * down_e(silu(gate_e(x[t])) * up_e(x[t])),  e = topk_ids[t, j]
//          + sigmoid(shared_gate_logits[t * shared_gate_stride]) * shared_out[t]  (when shared_out != nullptr)
// Reads every expert zero-copy from pinned RAM; a VRAM cache and a CPU share can come without changing callers.
// `store` must outlive the MoeExecutor.
class MoeExecutor {
public:
    static Result<MoeExecutor> create(ExpertStore& store, int device, int max_tokens);
    MoeExecutor(MoeExecutor&&) noexcept;
    MoeExecutor& operator=(MoeExecutor&&) noexcept;
    ~MoeExecutor();

    int max_tokens() const;

    void run(int layer, const float* x, const int32_t* topk_ids, const float* topk_weights, int64_t n_tokens,
             float* out, cudaStream_t stream, const float* shared_out = nullptr,
             const float* shared_gate_logits = nullptr, int64_t shared_gate_stride = 0);

private:
    struct Impl;
    explicit MoeExecutor(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace am
