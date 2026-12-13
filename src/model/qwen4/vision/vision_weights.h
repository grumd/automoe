#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "model/qwen4/vision/vision_config.h"

#include <array>
#include <vector>

namespace am::vision {

// One tensor of the projector bound to its role: its GGUF source and, once Model::load has uploaded it, its
// place in the vision arena.
struct Weight {
    const TensorInfo* tensor = nullptr;
    const void* data = nullptr;
    // The uploaded copy's type: tensor->type, or F16 when the loader had to dequantize a quantized weight whose rows
    // are not a whole 256-value matmul K tile (kernels.h's quantized contract). The matmul views use this.
    QuantType storage = QuantType::F32;
};

// The qwen3vl_merger tensor groups. ln1/ln2 are LayerNorm, the FFN is up -> bias -> GELU -> down -> bias.
struct BlockWeights {
    Weight ln1_weight, ln1_bias;
    Weight ln2_weight, ln2_bias;
    Weight attn_qkv_weight, attn_qkv_bias;
    Weight attn_out_weight, attn_out_bias;
    Weight ffn_up_weight, ffn_up_bias;
    Weight ffn_down_weight, ffn_down_bias;
};

struct Weights {
    std::array<Weight, 2> patch_embd; // the two temporal halves of the 3-D patch conv, summed for a still image
    Weight patch_bias;
    Weight position_embd;
    std::vector<BlockWeights> blocks;
    Weight post_ln_weight, post_ln_bias;
    Weight mm0_weight, mm0_bias;
    Weight mm2_weight, mm2_bias;
};

// Binds every tensor of the mmproj companion to exactly one role, checking its shape and type against `config`,
// and returns the weights in upload order. Fails on a missing, duplicate, unexpected or wrong-shape/type tensor,
// or one from another file. Accepted matmul types are BF16, F16 and Q8_0; norms, biases and position embeddings
// are F32; the patch conv kernels are F32, F16 or BF16 (the F16 file stores them F16).
Result<std::vector<Weight*>> bind_vision_weights(const GgufModel& model, const Config& config, Weights& w);

} // namespace am::vision
