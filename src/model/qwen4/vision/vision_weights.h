#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "gpu/memory.h"
#include "model/qwen4/vision/vision_config.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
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
    // Local matrix dimensions after TP sharding (initialized to tensor->ne[0], tensor->ne[1]).
    int64_t n_in = 0;
    int64_t n_out = 0;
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

// Result of binding, TP-sharding, dequantizing (if needed), and uploading all vision weights into one device arena.
struct UploadedWeights {
    Weights weights;
    gpu::DeviceBuffer arena;
    uint64_t tensor_bytes = 0;
    std::string type_summary;
    size_t n_dequantized = 0;
};

// Splits a 16-aligned dimension (such as ffn = 4304) into `tp_size` 16-aligned slices for float matmul K alignment.
struct TpSlice {
    int64_t start = 0;
    int64_t count = 0;
};
constexpr int64_t kFloatMatmulAlign = 16;

inline TpSlice tp_aligned_slice(int64_t total, int tp_rank, int tp_size) {
    if (tp_size <= 1)
        return {0, total};
    const int64_t blocks = total / kFloatMatmulAlign;
    const int64_t base = blocks / tp_size;
    const int64_t rem = blocks % tp_size;
    const int64_t start = (int64_t(tp_rank) * base + std::min<int64_t>(tp_rank, rem)) * kFloatMatmulAlign;
    const int64_t count = (base + (tp_rank < rem ? 1 : 0)) * kFloatMatmulAlign;
    return {start, count};
}

// Binds and uploads the mmproj weights to `device` for TP rank `tp_rank`/`tp_size`.
Result<UploadedWeights> upload_vision_weights(const GgufModel& model, const Config& config, int device,
                                              int tp_rank = 0, int tp_size = 1);

} // namespace am::vision
