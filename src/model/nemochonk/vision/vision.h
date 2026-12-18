#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "model/nemochonk/vision/vision_config.h"
#include "model/nemochonk/vision/vision_weights.h"
#include "model/vision_encoder.h"
#include "model/vision_image.h"

#include <cstddef>
#include <cstdint>
#include <driver_types.h>
#include <memory>
#include <string>

namespace am::nemochonk::vision {

// Optional per-block capture for the parity tests: encode copies each block's output [n_patch, hidden] into the
// matching buffer right after the block, so the caller reads them all after one synchronization. A null pointer or
// null layer entry is skipped.
struct EncodeCapture {
    float* const* layer_out = nullptr; // [block_count] block outputs
};

// The loaded Pixtral-style projector: config, weights in one device arena and the fixed tower workspace sized for
// the largest image. In TP=2, attention Q/K/V heads and O-proj, FFN gate/up/down, the patch merger's input feature
// slice and the adapter are tensor-sharded across ranks; the patch conv, norms, residual stream and img_break vector
// stay replicated. Attention/FFN outputs, the merger's partial features and the adapter output are all-reduced.
class Model : public VisionEncoder {
public:
    static Result<Model> load(const GgufModel& model, int device, int tp_rank = 0, int tp_size = 1);
    Model(Model&&) noexcept;
    Model& operator=(Model&&) noexcept;
    ~Model() override;

    // Encodes one image through the 30 Pixtral blocks, pre-projector RMS norm, 2x2 patch merger, pre-projector GELU
    // adapter and returns the device embeddings [image_tokens, projection_dim] F32, valid until the next encode.
    // Everything is enqueued on `stream` and nothing is synchronized; the workspace and every buffer are fixed at
    // load. The image data is staged through the tower's pinned buffer, so consecutive encodes must be serialized
    // (encode_image_copy waits for the staging read).
    Result<const float*> encode(const am::vision::Preprocessed& image, cudaStream_t stream, const TpComm* tp = nullptr,
                                EncodeCapture* capture = nullptr);
    Result<const float*> encode_preprocessed(const am::vision::Preprocessed& image, cudaStream_t stream,
                                             const TpComm* tp = nullptr) override {
        return encode(image, stream, tp, nullptr);
    }
    // Encodes one image and copies its [image_tokens, projection_dim] block to `dst`, waiting for the copy so the
    // pinned staging buffer can be reused by the next encode.
    Result<const float*> encode_image_copy(const am::vision::Preprocessed& image, float* dst, cudaStream_t stream,
                                           const TpComm* tp = nullptr);

    const Config& config() const;
    const Weights& weights() const;
    am::vision::PreprocessConfig preprocess_config() const override;
    am::vision::PromptSpec prompt_spec() const override;
    const std::string& path() const override;         // the mmproj file
    uint64_t weight_bytes() const override;           // tensor bytes, alignment padding excluded
    size_t workspace_bytes() const override;          // the fixed tower workspace: activations, staging and matmul scratch
    size_t vram_bytes() const override;               // the arena, alignment padding included, plus the workspace
    const std::string& type_summary() const override; // "F32 x224, BF16 x110", for the startup log

private:
    struct Impl;
    explicit Model(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace am::nemochonk::vision
