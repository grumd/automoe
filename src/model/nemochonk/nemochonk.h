#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "model/model.h"
#include "model/nemochonk/nemochonk_config.h"
#include "model/nemochonk/nemochonk_weights.h"
#include "model/nemochonk/vision/vision.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace am {

// NemoChonk (Mistral 5 Nano): 40-block hybrid wide-residual transformer with GDP linear-attention and sparse-MQA
// blocks, latent shortcut MoE, clamped squared-ReLU FFNs, a sparse indexer, optional inline/companion MTP and a
// Pixtral vision projector. This class owns the family's config, dense weights (one arena), routed expert
// descriptors, optional vision encoder and the single-GPU step buffers/forward pass.
class Nemochonk : public Model {
public:
    // Validates the config, binds every tensor to its role, uploads the dense weights to one VRAM arena on `device`
    // and describes the routed experts to the runtime (moe_layers()). When `load_mtp` is true, binds/uploads the
    // target's inline or companion MTP block if present; otherwise, if `mtp_draft` is non-null, binds/uploads the
    // standalone MTP draft GGUF's block and nextn heads into the same arena and reserves the MTP KV layer. `model`
    // and `mtp_draft` must outlive the Nemochonk.
    static Result<Nemochonk> load(const GgufModel& model, int device, int tp_rank = 0, int tp_size = 1,
                                  bool load_mtp = false, int page_tokens = 64, KvType kv_type = KvType::F16,
                                  const GgufModel* mtp_draft = nullptr);
    Nemochonk(Nemochonk&&) noexcept;
    Nemochonk& operator=(Nemochonk&&) noexcept;
    ~Nemochonk() override;

    const ModelSpec& spec() const override;
    const NemochonkConfig& config() const;
    const NemochonkWeights& weights() const;
    int n_layers() const;
    bool has_mtp() const;
    std::span<const MoeLayerDesc> moe_layers() const;
    size_t dense_bytes() const override;
    nemochonk::vision::Model* vision() override;
    const nemochonk::vision::Model* vision() const override;
    size_t vision_max_image_tokens() const override;
    Result<const float*> encode_image_copy(const vision::Preprocessed& image, float* dst, cudaStream_t stream,
                                           const TpComm* tp = nullptr) override;
    float* logits_ptr() const override;

    const float* residual_ptr() const; // device streams [T, n_stream, n_embd] from the last eager step
    const float* h_nextn_ptr() const;  // device final normed readout [T, n_embd] before the LM head
    // Fixed decode/verify hidden readout [T, n_embd] (survives decode graph replays, unlike h_nextn_ptr()).
    const float* decode_h_ptr() const;

    // Step buffer & elastic prefill lifecycle.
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
    int prefill_moe_tokens(int tokens) const override;
    size_t mapped_prefill_bytes() const override;
    size_t fixed_step_bytes() const override;

    Result<const float*> forward(const StepPlan& plan, const ModelRuntime& rt, cudaStream_t stream,
                                 const char* dump_dir = nullptr) override;
    Result<StepShape> prepare(const StepPlan& plan, const ModelRuntime& rt) override;
    Result<const float*> enqueue(const StepShape& shape, const ModelRuntime& rt, cudaStream_t stream,
                                 const char* dump_dir = nullptr) override;
    void fence_staging(cudaStream_t stream) override;

    // Reserved decode step max_context (0 before reserve()).
    int64_t reserved_max_context() const;

    // Runs the MTP block (blk.<n_layer>) on `plan`'s tokens and trunk/prev-draft hidden `h_dev` [T, n_embd].
    // Split into prepare_mtp() (host staging & validation) and enqueue_mtp() (pure GPU enqueue, graph-capturable).
    // Writes the MTP block's normalized output [T, n_embd] to `h_out_dev` when non-null. When `need_logits` is
    // true, projects the MTP LM head (nextn.output.weight when narrower, else shared output.weight) and returns
    // device logits [n_out, n_vocab]; otherwise returns nullptr.
    Result<StepShape> prepare_mtp(const StepPlan& plan, const ModelRuntime& rt, bool need_logits);
    Result<const float*> enqueue_mtp(const StepShape& shape, const float* h_dev, const ModelRuntime& rt,
                                     cudaStream_t stream, bool need_logits, float* h_out_dev = nullptr);
    Result<const float*> mtp_forward(const StepPlan& plan, const float* h_dev, const ModelRuntime& rt,
                                     cudaStream_t stream, bool need_logits = true, float* h_out_dev = nullptr);

    // Runs a single trunk layer `layer` in isolation, updating device streams `residual_dev`
    // [n_tokens, n_stream, n_embd] in place to the layer's output (`l_out`). Optional router outputs receive
    // [n_tokens, n_expert_used] on device.
    Status forward_layer_for_test(int layer, const StepPlan& plan, const ModelRuntime& rt, float* residual_dev,
                                  cudaStream_t stream, int32_t* router_ids_out = nullptr,
                                  float* router_weights_out = nullptr, const char* dump_dir = nullptr);
    // Runs the final HC readout, output norm and LM head on device streams `residual_dev`
    // [n_tokens, n_stream, n_embd], returning device logits [n_out, n_vocab].
    Result<const float*> forward_head_for_test(const StepPlan& plan, const float* residual_dev, cudaStream_t stream);

private:
    struct Impl;
    explicit Nemochonk(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace am
