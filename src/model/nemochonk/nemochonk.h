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
// descriptors and optional vision encoder; step execution is added in the following phase.
class Nemochonk : public Model {
public:
    // Validates the config, binds every tensor to its role, uploads the dense weights to one VRAM arena on `device`
    // and describes the routed experts to the runtime (moe_layers()). When `load_mtp` is true and the GGUF carries
    // an MTP block (inline or companion), binds/uploads it too. `model` must outlive the Nemochonk.
    static Result<Nemochonk> load(const GgufModel& model, int device, int tp_rank = 0, int tp_size = 1,
                                  bool load_mtp = false, int page_tokens = 64, KvType kv_type = KvType::F16);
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

    // Step buffer & elastic prefill lifecycle (implemented with the forward pass).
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

    Result<const float*> forward(const StepPlan& plan, const ModelRuntime& rt, cudaStream_t stream,
                                 const char* dump_dir = nullptr) override;
    Result<StepShape> prepare(const StepPlan& plan, const ModelRuntime& rt) override;
    Result<const float*> enqueue(const StepShape& shape, const ModelRuntime& rt, cudaStream_t stream,
                                 const char* dump_dir = nullptr) override;
    void fence_staging(cudaStream_t stream) override;

private:
    struct Impl;
    explicit Nemochonk(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace am
