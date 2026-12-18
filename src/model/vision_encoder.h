#pragma once

#include "base/result.h"
#include "model/vision_image.h"

#include <cstddef>
#include <cstdint>
#include <driver_types.h>
#include <string>

namespace am {

class TpComm;

// Model-agnostic interface for an optional multimodal vision encoder attached to a Model.
class VisionEncoder {
public:
    virtual ~VisionEncoder() = default;

    // Encodes one preprocessed image on `stream` and returns its device embeddings [image_tokens, projection_dim] F32.
    virtual Result<const float*> encode_preprocessed(const vision::Preprocessed& image, cudaStream_t stream,
                                                     const TpComm* tp = nullptr) = 0;

    // The image preprocessing constants and image-prompt expansion spec for this encoder.
    virtual vision::PreprocessConfig preprocess_config() const = 0;
    virtual vision::PromptSpec prompt_spec() const = 0;

    virtual const std::string& path() const = 0;
    virtual uint64_t weight_bytes() const = 0;
    virtual size_t workspace_bytes() const = 0;
    virtual size_t vram_bytes() const = 0;
    virtual const std::string& type_summary() const = 0;
};

} // namespace am
