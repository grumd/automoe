#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "model/gemma4/gemma4_config.h"
#include "model/gemma4/gemma4_weights.h"
#include "model/model.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace am {

// Gemma 4 (the mixture-of-experts 26B-A4B): text only, one GPU. Every layer runs paged attention (sliding-window or
// global, each kind in its own KV page table), then a dense GeGLU MLP and the routed experts side by side. No
// recurrent state, so ModelRuntime::states is unused.
class Gemma4 : public Model {
public:
    // Validates the config, binds every tensor to its role, uploads the dense weights to one VRAM arena on `device`
    // and describes the routed experts to the runtime (moe_layers()). `model` must outlive the Gemma4.
    static Result<Gemma4> load(const GgufModel& model, int device, int page_tokens = 64, KvType kv_type = KvType::F16);
    Gemma4(Gemma4&&) noexcept;
    Gemma4& operator=(Gemma4&&) noexcept;
    ~Gemma4() override;

    const ModelSpec& spec() const override;
    const Gemma4Config& config() const;
    const Gemma4Weights& weights() const;
    std::span<const MoeLayerDesc> moe_layers() const;
    size_t dense_bytes() const override;
    float* logits_ptr() const override; // the fixed decode logits [max_logit_rows, n_vocab]

    // Step buffers: the same contract as every model (model.h). The two-chunk prefill pipeline is TP-only, so
    // `split` fails and pipeline_capable() is false.
    Status reserve(const StepLimits& limits) override;
    Status reserve_elastic(gpu::ChunkPool& pool, const StepLimits& decode_limits,
                           const StepLimits& max_prefill_limits) override;
    void release_elastic() override;
    Status resize_prefill(int max_tokens, bool split = false) override;
    bool pipeline_capable(int64_t n_tokens, int64_t min_tokens) const override;
    int64_t prefill_step_capacity() const override;
    size_t step_bytes(const StepLimits& limits) const override;
    size_t prefill_chunks_for(int max_tokens, bool split = false) const override;
    size_t prefill_chunks_for(const StepLimits& limits, size_t chunk_bytes, bool split = false) const override;
    size_t mapped_prefill_bytes() const override;
    size_t fixed_step_bytes() const override;

    // prepare() + enqueue() + fence_staging(). Returns device logits [n_out, n_vocab] (softcapped), valid until the
    // next step. `dump_dir` writes the activations llama.cpp's fixtures name (--debug dump=layers).
    Result<const float*> forward(const StepPlan& plan, const ModelRuntime& rt, cudaStream_t stream,
                                 const char* dump_dir = nullptr) override;
    // Validates `plan` against the reserved limits and the runtime, waits for the previous step's staging fence and
    // writes the step metadata (tokens, cells, positions, sequence ids, both page tables) to the pinned staging.
    Result<StepShape> prepare(const StepPlan& plan, const ModelRuntime& rt) override;
    // Capturable: copies the staging to the device and enqueues the step on `stream`.
    Result<const float*> enqueue(const StepShape& shape, const ModelRuntime& rt, cudaStream_t stream,
                                 const char* dump_dir = nullptr) override;
    void fence_staging(cudaStream_t stream) override;

    const float* residual_ptr() const; // device residual [T, n_embd] after the last eager step

    // Runs layer `layer` alone on device residual `residual_dev` [n_tokens, n_embd], in place, writing its KV cells.
    // Optional `router_ids_out` / `router_weights_out` receive [n_tokens, n_expert_used]; `dump_dir` writes the
    // layer's intermediate activations.
    Status forward_layer_for_test(int layer, const StepPlan& plan, const ModelRuntime& rt, float* residual_dev,
                                  cudaStream_t stream, int32_t* router_ids_out = nullptr,
                                  float* router_weights_out = nullptr, const char* dump_dir = nullptr);
    // The final norm, LM head and softcap on device residual `residual_dev` [n_tokens, n_embd].
    Result<const float*> forward_head_for_test(const StepPlan& plan, const float* residual_dev, cudaStream_t stream);

private:
    struct Impl;
    explicit Gemma4(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace am
