#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "model/vision_encoder.h"
#include "model/qwen4/vision/vision_config.h"
#include "model/vision_image.h"
#include "model/qwen4/vision/vision_weights.h"

#include <cstddef>
#include <cstdint>
#include <driver_types.h>
#include <memory>
#include <string>

namespace am::vision {

// The most image tokens an image can have: the preprocessor's max_pixels at its default 32x32-pixel image token
// (4,194,304 / 1,024 = 4,096). The tower's workspace is sized for it once at load and encode() rejects a larger image.
constexpr int kMaxImageTokens = [] {
    constexpr PreprocessConfig config{};
    constexpr int side = config.patch * config.spatial_merge;
    return config.max_pixels / (side * side);
}();

// Optional per-stage capture for the parity tests: encode copies each activation into the matching device buffer on
// the stream right after computing it, so the caller reads them all after one synchronization. Every buffer is F32;
// sizes at T image tokens are [4T, hidden] for patch_bias, inp_pos_emb, norm_b and each layer output, [T, 4*hidden] for
// ffn_up_b and [T, projection_dim] for ffn_down. A null pointer (or a null layer entry) is skipped.
struct EncodeCapture {
    float* patch_bias = nullptr;             // the patch conv + patch bias, before the learned positions
    float* inp_pos_emb = nullptr;            // patch_bias + the bilinear-resized learned position embedding
    float* const* layer_out = nullptr;       // [block_count] block outputs
    float* norm_b = nullptr;                 // the post LayerNorm
    float* ffn_up_b = nullptr;               // merger mm.0 + bias, before GELU
    float* ffn_down = nullptr;               // merger mm.2, before its bias
};

// The loaded vision projector: config, weights in one device arena and the fixed tower workspace. In TP=2,
// QKV/attn_out, FFN up/down and merger mm.0/mm.2 are tensor-sharded across ranks; patch conv, norms and residual
// buffers are replicated.
class Model : public VisionEncoder {
public:
    static Result<Model> load(const GgufModel& model, int device, int tp_rank = 0, int tp_size = 1);
    Model(Model&&) noexcept;
    Model& operator=(Model&&) noexcept;
    ~Model() override;

    // Encodes one image through the 27 blocks and the qwen3vl_merger projector and returns the device embeddings
    // [image_tokens, projection_dim] F32, valid until the next encode. Everything is enqueued on `stream` and nothing
    // is synchronized; the workspace and every buffer are fixed at load, so a steady-state encode allocates nothing.
    // The image data is staged through the tower's pinned buffer, so a second encode must not be enqueued before the
    // first one's copy has completed (serialize encodes, as the engine does).
    Result<const float*> encode(const Preprocessed& image, cudaStream_t stream, EncodeCapture* capture = nullptr,
                                const TpComm* tp = nullptr);
    Result<const float*> encode_preprocessed(const Preprocessed& image, cudaStream_t stream,
                                             const TpComm* tp = nullptr) override {
        return encode(image, stream, nullptr, tp);
    }

    const Config& config() const;
    const Weights& weights() const;
    PreprocessConfig preprocess_config() const override;
    PromptSpec prompt_spec() const override;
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

} // namespace am::vision
