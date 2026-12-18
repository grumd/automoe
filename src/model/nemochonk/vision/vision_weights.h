#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "gpu/memory.h"
#include "model/dense_arena.h"
#include "model/nemochonk/vision/vision_config.h"
#include "model/vision_tp.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace am::nemochonk::vision {

// One tensor of the Pixtral projector bound to its role: its GGUF source and, once uploaded, its place in the
// vision arena.
struct Weight {
    const TensorInfo* tensor = nullptr;
    const void* data = nullptr;
    // Local matrix dimensions after TP sharding (initialized to tensor->ne[0], tensor->ne[1]).
    int64_t n_in = 0;
    int64_t n_out = 0;
};

struct BlockWeights {
    Weight ln1_weight, ln2_weight;
    Weight attn_q, attn_k, attn_v, attn_out;
    Weight ffn_gate, ffn_up, ffn_down;
};

struct Weights {
    Weight patch_embd;
    Weight patch_bias; // optional
    Weight pre_ln;
    std::vector<BlockWeights> blocks;
    Weight pre_mm_norm;   // mm.input_norm (pre-projector RMS norm)
    Weight patch_merger;  // mm.patch_merger
    Weight adapter_in;    // mm.1
    Weight adapter_in_bias; // optional
    Weight adapter_out;   // mm.2
    Weight adapter_out_bias; // optional
    Weight img_break;     // v.token_embd.img_break ([IMG_BREAK] text embedding, validated but not uploaded)
};

// Binds every tensor of the mmproj companion to exactly one role, checking its shape and type against `config`,
// and returns the weights in upload order. Fails on a missing, duplicate, unexpected or wrong-shape/type tensor,
// or one from another file. Accepted matmul types are F32, BF16, F16 and Q8_0; norms and biases are F32;
// the img_break embedding may be F32, F16 or BF16; the patch conv is F32, F16 or BF16.
Result<std::vector<Weight*>> bind_vision_weights(const GgufModel& model, const Config& config, Weights& w);

// Result of binding, TP-sharding and uploading all vision weights into one device arena.
struct UploadedWeights {
    Weights weights;
    DenseArena arena;
    uint64_t tensor_bytes = 0;
    std::string type_summary;
};

// Binds and uploads the mmproj weights to `device` for TP rank `tp_rank`/`tp_size`.
Result<UploadedWeights> upload_vision_weights(const GgufModel& model, const Config& config, int device,
                                              int tp_rank = 0, int tp_size = 1);

} // namespace am::nemochonk::vision
