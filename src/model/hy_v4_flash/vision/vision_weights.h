#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "gpu/memory.h"
#include "model/dense_arena.h"
#include "model/hy_v4_flash/vision/vision_config.h"
#include "model/vision_tp.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace am::hy_v4_flash::vision {

// One tensor of the Hy4.1-flash vision projector bound to its role: its GGUF source and, once uploaded, its place
// in the vision arena. For 4D conv2d projector weights (mm.0.weight, mm.2.weight), full_n_in/n_in/n_out hold the
// flattened 2D matrix dimensions ([merge*merge*hidden, oc_mid] and [oc_mid, projection_dim]) and is_matmul is true.
struct Weight {
    const TensorInfo* tensor = nullptr;
    const void* data = nullptr;
    int64_t full_n_in = 0; // unsharded row width for matmul/vector upload
    int64_t n_in = 0;      // local row width after TP sharding
    int64_t n_out = 0;     // local row count after TP sharding
    bool is_matmul = false;
};

struct BlockWeights {
    Weight ln1_weight, ln1_bias;
    Weight ln2_weight, ln2_bias;
    bool fused_qkv = false;
    Weight attn_qkv_weight, attn_qkv_bias;
    Weight attn_q_weight, attn_q_bias;
    Weight attn_k_weight, attn_k_bias;
    Weight attn_v_weight, attn_v_bias;
    Weight attn_out_weight, attn_out_bias;
    Weight ffn_up_weight, ffn_up_bias;
    Weight ffn_down_weight, ffn_down_bias;
};

struct Weights {
    Weight patch_embd;
    Weight patch_bias; // optional
    Weight position_embd;
    Weight pre_ln_weight, pre_ln_bias; // optional
    std::vector<BlockWeights> blocks;
    Weight post_ln_weight, post_ln_bias; // optional
    Weight mm_pre_norm;                  // mm.pre_norm.weight (RMS norm)
    Weight mm0_weight, mm0_bias;         // mm.0.{weight,bias}
    Weight mm2_weight, mm2_bias;         // mm.2.{weight,bias}
    Weight image_newline;                // v.image_newline
};

// Binds every tensor of the mmproj companion to exactly one role, checking its shape and type against `config`,
// and returns the weights in upload order. Fails on a missing, duplicate, unexpected or wrong-shape/type tensor.
Result<std::vector<Weight*>> bind_vision_weights(const GgufModel& model, const Config& config, Weights& w);

struct UploadedWeights {
    Weights weights;
    DenseArena arena;
    uint64_t tensor_bytes = 0;
    std::string type_summary;
};

// Binds, TP-shards and uploads the mmproj weights to `device` for TP rank `tp_rank`/`tp_size`.
Result<UploadedWeights> upload_vision_weights(const GgufModel& model, const Config& config, int device, int tp_rank = 0,
                                              int tp_size = 1);

} // namespace am::hy_v4_flash::vision
