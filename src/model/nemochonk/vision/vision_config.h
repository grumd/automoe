#pragma once

#include "base/result.h"
#include "gguf/gguf.h"

#include <array>
#include <string>

namespace am::nemochonk::vision {

// The Pixtral-style vision tower's shape, read from the mmproj companion. NemoChonk's tower adds the patch merger
// (2x2 spatial merge), pre-projector RMS norm, SiLU SwiGLU FFNs and the tanh-GELU adapter; files missing those
// capabilities are rejected rather than run with different semantics.
struct Config {
    std::string projector_type;
    int block_count = 0;
    int hidden = 0;
    int ffn = 0;
    int n_head = 0;
    int head_dim = 0;
    int patch = 0;
    int image_size = 0;
    int max_image_size = 0; // clip.vision.preproc_image_size: the longest edge cap
    int spatial_merge = 0;
    float eps = 0;
    float rope_theta = 0;
    std::array<float, 3> image_mean{};
    std::array<float, 3> image_std{};
    bool use_silu = false;
    int projection_dim = 0; // must equal the text model's n_embd
    std::string image_resize_algo;

    // Max image-token grid side after the longest-edge resize and ceil alignment to patch * spatial_merge.
    int tokens_per_side() const {
        const int side = patch * spatial_merge;
        return side > 0 ? (max_image_size + side - 1) / side : 0;
    }
    int max_image_tokens() const {
        const int side = tokens_per_side();
        return side * side;
    }
    int max_patch_tokens() const {
        const int side = tokens_per_side() * spatial_merge;
        return side * side;
    }

    // Validates every key the tower relies on and fails with the key and value when one is unsupported.
    static Result<Config> from_mmproj(const GgufModel& model);
};

} // namespace am::nemochonk::vision
