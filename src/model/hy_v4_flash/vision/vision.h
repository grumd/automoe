#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "model/hy_v4_flash/vision/vision_config.h"
#include "model/hy_v4_flash/vision/vision_weights.h"
#include "model/vision_encoder.h"
#include "model/vision_image.h"

#include <cstddef>
#include <cstdint>
#include <driver_types.h>
#include <memory>
#include <string>

namespace am::hy_v4_flash::vision {

// Optional per-block capture for parity tests: encode copies each block's output [n_patch, hidden] into the matching
// buffer right after the block. A null pointer or null layer entry is skipped.
struct EncodeCapture {
    float* const* layer_out = nullptr; // [block_count] block outputs
};

// The loaded Hy4.1-flash SigLIP2 + Conv2d projector: config, weights in one device arena, and the fixed tower
// workspace. In TP=2, attention QKV/out, FFN up/down, and projector mm.0/mm.2 are tensor-sharded across ranks; patch
// embed, position table, norms, residual stream, and image_newline stay replicated.
class Model : public VisionEncoder {
public:
    static Result<Model> load(const GgufModel& model, int device, int tp_rank = 0, int tp_size = 1);
    Model(Model&&) noexcept;
    Model& operator=(Model&&) noexcept;
    ~Model() override;

    // Encodes one preprocessed image through the ViT blocks, pre-projector RMSNorm, stride-merge Conv2d projector,
    // and per-row image_newline append, returning [(ow + 1) * oh, projection_dim] F32 on device.
    Result<const float*> encode(const am::vision::Preprocessed& image, cudaStream_t stream, const TpComm* tp = nullptr,
                                EncodeCapture* capture = nullptr);
    Result<const float*> encode_preprocessed(const am::vision::Preprocessed& image, cudaStream_t stream,
                                             const TpComm* tp = nullptr) override {
        return encode(image, stream, tp, nullptr);
    }
    Result<const float*> encode_image_copy(const am::vision::Preprocessed& image, float* dst, cudaStream_t stream,
                                           const TpComm* tp = nullptr);

    const Config& config() const;
    const Weights& weights() const;
    am::vision::PreprocessConfig preprocess_config() const override;
    am::vision::PromptSpec prompt_spec() const override;
    const std::string& path() const override;
    uint64_t weight_bytes() const override;
    size_t workspace_bytes() const override;
    size_t vram_bytes() const override;
    const std::string& type_summary() const override;

private:
    struct Impl;
    explicit Model(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace am::hy_v4_flash::vision
