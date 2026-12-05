#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "model/qwen4_config.h"
#include "model/qwen4_weights.h"
#include "runtime/moe.h"
#include "runtime/state.h"

#include <memory>
#include <span>
#include <vector>

namespace am {

// One sequence's part of a step. Decode steps have n_tokens = 1 (or W when verifying a draft);
// a prefill chunk is one sequence with many tokens (ARCHITECTURE.md section 5).
struct SeqSlice {
    int state_slot = 0;  // StateSlots index
    int first_token = 0; // into StepPlan::tokens
    int n_tokens = 0;
    int64_t start_pos = 0;             // position of the first token
    std::span<const int32_t> kv_pages; // pages covering [0, start_pos + n_tokens)
};

struct StepPlan {
    std::span<const int32_t> tokens;
    std::vector<SeqSlice> seqs;
    bool all_logits = false; // logits for every token (parity tests), else for each sequence's last token
};

// The services the model uses. Owned by the engine; the model holds no memory policy of its own.
struct ModelRuntime {
    MoeExecutor* moe = nullptr;
    KvPool* kv = nullptr;
    StateSlots* states = nullptr;
    RowStore* ple_rows = nullptr;
};

class Qwen4 {
public:
    // Validates the config, binds every tensor to its role, uploads the dense weights to one VRAM arena on
    // `device` and describes the routed experts to the runtime (moe_layers()). `model` must outlive the Qwen4.
    static Result<Qwen4> load(const GgufModel& model, int device);
    Qwen4(Qwen4&&) noexcept;
    Qwen4& operator=(Qwen4&&) noexcept;
    ~Qwen4();

    const Qwen4Config& config() const;
    const Qwen4Weights& weights() const;
    std::span<const MoeLayerDesc> moe_layers() const;
    size_t dense_bytes() const; // the VRAM arena, alignment padding included

    // Enqueues one step on `stream` and returns device logits [n_out, n_vocab]. The pointer stays valid
    // until the next forward() call. When `dump` is set, writes per-layer activations in the format of
    // the llama.cpp reference fixtures (--debug dump=layers).
    Result<const float*> forward(const StepPlan& plan, const ModelRuntime& rt, cudaStream_t stream,
                                 const char* dump_dir = nullptr);

private:
    struct Impl;
    explicit Qwen4(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace am
