#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "model/dense_arena.h"
#include "model/hy_v4_flash/dfly_config.h"
#include "model/hy_v4_flash/hy_v4_flash_config.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace am {

struct DflyLayerWeights {
    DenseWeight attn_norm;
    DenseWeight wq_a;
    DenseWeight attn_q_a_norm;
    DenseWeight wq_b;
    DenseWeight wkv_a_mqa;
    DenseWeight attn_kv_a_norm;
    DenseWeight wk_b;
    DenseWeight wv_b;
    DenseWeight attn_gate;
    DenseWeight attn_output;
    DenseWeight attn_post_proj_norm; // optional
    DenseWeight attn_sinks;          // optional

    DenseWeight ffn_norm;
    DenseWeight ffn_gate;
    DenseWeight ffn_up;
    DenseWeight ffn_down;
};

struct DflyFusionWeights {
    DenseWeight enorm;
    DenseWeight hnorm;
    DenseWeight eh_proj;
    DenseWeight gate;
    DenseWeight gate1; // present when fuse012
    DenseWeight gate2; // present when fuse012
};

struct DflyLogitCorrectionWeights {
    DenseWeight hidden_norm;
    DenseWeight embed_norm;
    DenseWeight gate_proj;
    DenseWeight up_proj;
    DenseWeight down_proj;
    DenseWeight out_proj;
    DenseWeight slot_scale; // optional
};

struct DflyConfidenceWeights {
    DenseWeight proj_weight;
    DenseWeight proj_bias; // optional
};

// Bound and uploaded DFly2.1 weights for one TP rank.
struct DflyWeights {
    std::vector<DflyLayerWeights> layers;
    DenseWeight output_norm;
    DflyFusionWeights fusion;
    DflyLogitCorrectionWeights lc;
    DflyConfidenceWeights conf;
    std::optional<DenseArena> arena;

    uint64_t total_bytes() const { return arena ? arena->total_bytes() : 0; }

    static Result<DflyWeights> load(const GgufModel& model, const DflyConfig& dc, const HyV4FlashConfig& target,
                                    int device, int tp_rank, int tp_size);
};

// Binds every dfly.* tensor of `model` into `w`, checking shapes and types against `dc` and `target`.
Result<std::vector<DenseWeight*>> bind_dfly_weights(const GgufModel& model, const DflyConfig& dc,
                                                    const HyV4FlashConfig& target, DflyWeights& w);

} // namespace am
