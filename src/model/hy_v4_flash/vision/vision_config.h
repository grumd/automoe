#pragma once

#include "base/result.h"
#include "gguf/gguf.h"

#include <algorithm>
#include <array>
#include <string>

namespace am::hy_v4_flash::vision {

// The Hy4.1-flash SigLIP2 + Conv2d projector vision tower's shape, read from the mmproj companion.
struct Config {
    std::string projector_type;
    int block_count = 0;
    int hidden = 0;
    int ffn = 0;
    int n_head = 0;
    int head_dim = 0;
    int patch = 0;
    int spatial_merge = 0;
    int n_grid = 0; // sqrt(v.position_embd.weight.ne[1]); learned table is [hidden, n_grid * n_grid]
    int min_pixels = 0;
    int max_pixels = 0;
    float eps = 0.0f;
    std::array<float, 3> image_mean{0.5f, 0.5f, 0.5f};
    std::array<float, 3> image_std{0.5f, 0.5f, 0.5f};
    int oc_mid = 0;         // mm.0 output channels
    int projection_dim = 0; // must equal the text model's hy_v4_flash.embedding_length

    int position_count() const { return n_grid * n_grid; }

    // Maximum merged tokens (ow * oh) under max_pixels.
    int max_merged_tokens() const {
        const int side = patch * spatial_merge;
        return side > 0 ? std::max(1, max_pixels / (side * side)) : 0;
    }

    // Maximum raw patch tokens (pw * ph = ow * oh * spatial_merge^2).
    int max_patch_tokens() const { return max_merged_tokens() * spatial_merge * spatial_merge; }

    // Maximum output tokens ((ow + 1) * oh = ow * oh + oh); worst case is ow = 1, oh = max_merged_tokens().
    int max_output_tokens() const { return max_merged_tokens() * 2; }

    static Result<Config> from_mmproj(const GgufModel& model);
};

} // namespace am::hy_v4_flash::vision
