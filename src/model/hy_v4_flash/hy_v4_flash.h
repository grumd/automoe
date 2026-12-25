#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "model/hy_v4_flash/hy_v4_flash_config.h"
#include "model/hy_v4_flash/hy_v4_flash_weights.h"
#include "model/hy_v4_flash/vision/vision.h"
#include "model/model.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace am {

// Read-only view of target hidden states and sparse indexer top-k cells captured for DFly2.1.
struct DflyTapView {
    const float* hidden = nullptr; // [max_rows, n_embd] post-output_norm hidden states
    const int32_t* topk = nullptr; // [n_layers, max_rows, top_k] captured indexer cell positions
    int max_rows = 0;
    int n_layers = 0;
    int top_k = 0;
};

class HyV4Flash : public Model {
public:
    // Validates the config, binds every trunk tensor to its role, uploads the dense weights to one VRAM arena on
    // `device`, opens the disk-backed Engram RowStore (when present), and describes the routed experts to the runtime.
    // `model` must outlive the HyV4Flash.
    static Result<HyV4Flash> load(const GgufModel& model, int device, int page_tokens = 64,
                                  KvType kv_type = KvType::F16, int tp_rank = 0, int tp_size = 1);
    HyV4Flash(HyV4Flash&&) noexcept;
    HyV4Flash& operator=(HyV4Flash&&) noexcept;
    ~HyV4Flash() override;

    // Pairs a non-zero TP rank with rank 0 so both share rank 0's EngramIo staging buffers and doorbell.
    Status read_step_inputs_from(const HyV4Flash& rank0);

    const ModelSpec& spec() const override;
    const HyV4FlashConfig& config() const;
    const HyV4FlashWeights& weights() const;
    int n_layers() const;
    std::span<const MoeLayerDesc> moe_layers() const;
    size_t dense_bytes() const override;
    hy_v4_flash::vision::Model* vision() override;
    const hy_v4_flash::vision::Model* vision() const override;
    size_t vision_max_image_tokens() const override;
    Result<const float*> encode_image_copy(const vision::Preprocessed& image, float* dst, cudaStream_t stream,
                                           const TpComm* tp = nullptr) override;
    float* logits_ptr() const override;
    const float* residual_ptr() const; // device residual [T, hc_count, n_embd] from the last eager forward/enqueue

    // Optional DFly2.1 target taps (zero cost when not enabled). Call before reserve().
    Status enable_dfly_taps(std::span<const int> index_layers);
    DflyTapView dfly_taps() const;
    size_t dfly_tap_bytes() const;
    int64_t local_vocab() const;
    int64_t vocab_offset() const;
    int tp_rank() const;
    int tp_size() const;

    Status await_io(std::chrono::milliseconds timeout) override;
    void prefetch(const StepLookahead& next) override;
    uint64_t lookahead_hits() const;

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
    size_t prefill_fixed_bytes(int max_prefill_tokens) const override;

    Result<const float*> forward(const StepPlan& plan, const ModelRuntime& rt, cudaStream_t stream,
                                 const char* dump_dir = nullptr) override;
    Result<StepShape> prepare(const StepPlan& plan, const ModelRuntime& rt) override;
    Result<const float*> enqueue(const StepShape& shape, const ModelRuntime& rt, cudaStream_t stream,
                                 const char* dump_dir = nullptr) override;
    void fence_staging(cudaStream_t stream) override;

    // Runs a single trunk layer `layer` in isolation, updating device residual `residual_dev`
    // [n_tokens, hc_count, n_embd] in place to the layer's output residual (`l_out`).
    Status forward_layer_for_test(int layer, const StepPlan& plan, const ModelRuntime& rt, float* residual_dev,
                                  cudaStream_t stream, int32_t* router_ids_out = nullptr,
                                  float* router_weights_out = nullptr, const char* dump_dir = nullptr);

    // Runs the final iHC head mixer and LM head on device residual `residual_dev` [n_tokens, hc_count, n_embd],
    // returning device logits [n_out, n_vocab].
    Result<const float*> forward_head_for_test(const StepPlan& plan, const float* residual_dev, cudaStream_t stream,
                                               const char* dump_dir = nullptr);

private:
    struct Impl;
    explicit HyV4Flash(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace am
