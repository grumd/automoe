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
    int64_t start_pos = 0;                    // position of the first token
    std::span<const int32_t> kv_pages;        // pages covering [0, start_pos + n_tokens)
    std::span<const int32_t> ple_prev_tokens; // oldest-first (ple_ngram - 1) tokens before first_token (empty at pos 0)
};

struct StepPlan {
    std::span<const int32_t> tokens;
    std::vector<SeqSlice> seqs;
    bool all_logits = false; // logits for every token (parity tests), else for each sequence's last token
};

// The largest step forward() will be given. reserve() sizes every step buffer for it once, so forward() never
// allocates; a step beyond these limits fails.
struct StepLimits {
    int max_tokens = 0;      // tokens in one step
    int max_seqs = 0;        // sequences in one step
    int64_t max_context = 0; // positions of the longest sequence, the step's own tokens included
    int max_logit_rows = 0;  // logits per step: one per sequence, or one per token with all_logits
    int page_tokens = 0;     // the KvPool's page size, which bounds the page table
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

    // Allocates the step buffers for steps up to `limits`, replacing an earlier reservation. Call it before the
    // first step: forward() and the *_for_test calls fail without it.
    Status reserve(const StepLimits& limits);
    // The VRAM reserve() allocates for `limits` (SIZE_MAX for limits it rejects).
    size_t step_bytes(const StepLimits& limits) const;

    // Enqueues one step on `stream` and returns device logits [n_out, n_vocab]. The pointer stays valid
    // until the next forward() call. When `dump_dir` is set, writes per-layer activations in the format of
    // the llama.cpp reference fixtures (--debug dump=layers).
    Result<const float*> forward(const StepPlan& plan, const ModelRuntime& rt, cudaStream_t stream,
                                 const char* dump_dir = nullptr);

    // Runs a single trunk layer `layer` in isolation, updating device residual `residual_dev`
    // [n_tokens, hc_count, n_embd] in place to the layer's output residual (`l_last`).
    // Optional `router_ids_out` / `router_weights_out` receive [n_tokens, n_expert_used] on device.
    Status forward_layer_for_test(int layer, const StepPlan& plan, const ModelRuntime& rt, float* residual_dev,
                                  cudaStream_t stream, int32_t* router_ids_out = nullptr,
                                  float* router_weights_out = nullptr);

    // Runs the final HC mixer and LM head on device residual `residual_dev` [n_tokens, hc_count, n_embd],
    // returning device logits [n_out, n_vocab].
    Result<const float*> forward_head_for_test(const StepPlan& plan, const float* residual_dev, cudaStream_t stream);

private:
    struct Impl;
    explicit Qwen4(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace am
