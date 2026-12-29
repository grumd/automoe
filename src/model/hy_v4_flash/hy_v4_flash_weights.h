#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "model/dense_arena.h"
#include "model/hy_v4_flash/hy_v4_flash_config.h"
#include "runtime/moe.h"

#include <vector>

namespace am {

// Sparse pooled indexer weights (only present on layers with has_indexer).
struct HyV4FlashIndexerWeights {
    DenseWeight attn_k;
    DenseWeight k_norm;
    DenseWeight kpool_value;
    DenseWeight kpool_gate;
    DenseWeight kpool_ape;
    DenseWeight comp_norm;
    DenseWeight attn_q_b;
    DenseWeight proj;
};

// Engram module weights (only present on layers listed in hy_v4_flash.ple.layers).
struct HyV4FlashEngramWeights {
    DenseWeight kv;
    DenseWeight kv_b;
    DenseWeight gate;
    DenseWeight lookup_norm;
    DenseWeight pre_gamma;
    DenseWeight hc_scale;
};

// Dense SwiGLU FFN weights (leading dense layers: il < n_layer_dense_lead).
struct HyV4FlashDenseFfnWeights {
    DenseWeight gate;
    DenseWeight up;
    DenseWeight down;
};

// LatentMoE weights (il >= n_layer_dense_lead). Routed expert banks live in HyV4FlashWeights::moe.
struct HyV4FlashMoeWeights {
    DenseWeight gate_inp;    // router
    DenseWeight exp_probs_b; // optional router bias
    DenseWeight routed_down; // optional when n_expert_latent == 0
    DenseWeight routed_up;   // optional when n_expert_latent == 0
    DenseWeight gate_shexp;  // shared expert gate
    DenseWeight up_shexp;    // shared expert up
    DenseWeight down_shexp;  // shared expert down
};

struct HyV4FlashLayerWeights {
    DenseWeight attn_norm;
    DenseWeight attn_sinks;
    DenseWeight wq_a;
    DenseWeight attn_q_a_norm;
    DenseWeight wq_b;
    DenseWeight wkv_a_mqa;
    DenseWeight attn_kv_a_norm;
    DenseWeight wk_b;
    DenseWeight wv_b;
    DenseWeight wo;
    DenseWeight wqkv_gate;
    DenseWeight attn_post_norm;

    DenseWeight hc_attn_fn;
    DenseWeight hc_attn_base;
    DenseWeight hc_attn_scale;
    DenseWeight hc_ffn_fn;
    DenseWeight hc_ffn_base;
    DenseWeight hc_ffn_scale;

    DenseWeight ffn_norm;
    DenseWeight ffn_post_norm;

    HyV4FlashIndexerWeights indexer;
    HyV4FlashEngramWeights engram;
    HyV4FlashDenseFfnWeights dense_ffn;
    HyV4FlashMoeWeights moe;
};

struct HyV4FlashGlobalWeights {
    DenseWeight token_embd;
    DenseWeight output_norm;
    DenseWeight output;
    DenseWeight hc_head_fn;
    DenseWeight hc_head_base;
    DenseWeight hc_head_scale;
};

struct HyV4FlashWeights {
    HyV4FlashGlobalWeights global;
    const TensorInfo* per_layer_tok_embd = nullptr; // disk-backed Engram table (not in dense upload list)
    float per_layer_tok_embd_scale = 1.0f;          // optional per_layer_token_embd.scale (F32 scalar)
    std::vector<HyV4FlashLayerWeights> layers;
    std::vector<MoeLayerDesc> moe;
};

// Binds every trunk tensor of `model` to its role in `w`, checking shapes and types against `config`, and returns
// the dense weights in binding order (the upload list). NextN/MTP tensors (blk.i.* for i >= n_layer) and mmproj
// companion tensors are skipped cleanly.
Result<std::vector<DenseWeight*>> bind_hy_v4_flash_weights(const GgufModel& model, const HyV4FlashConfig& config,
                                                           HyV4FlashWeights& w);

} // namespace am
