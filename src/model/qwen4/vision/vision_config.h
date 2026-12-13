#pragma once

#include "base/result.h"
#include "gguf/gguf.h"

#include <array>
#include <string>

namespace am::vision {

// The qwen3vl_merger vision tower's shape, read from the mmproj companion. One struct: the tower has no variants
// beyond the optional deepstack, which this engine rejects rather than ignores.
struct Config {
    std::string projector_type;
    int block_count = 0;
    int hidden = 0;
    int ffn = 0;
    int n_head = 0;
    int head_dim = 0;
    int patch = 0;
    int image_size = 0;
    int position_grid = 0; // image_size / patch; the learned position grid is position_grid^2
    int spatial_merge = 0;
    float eps = 0;
    std::array<float, 3> image_mean{};
    std::array<float, 3> image_std{};
    bool use_gelu = false;
    int projection_dim = 0; // must equal the text model's n_embd

    int position_count() const { return position_grid * position_grid; }

    // Validates every key the tower relies on and fails with the key and value when one is unsupported.
    static Result<Config> from_mmproj(const GgufModel& model);
};

} // namespace am::vision
