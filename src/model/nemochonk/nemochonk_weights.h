#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "model/dense_arena.h"
#include "model/nemochonk/nemochonk_config.h"
#include "runtime/moe.h"

#include <vector>

namespace am {

// GDP (linear-attention) mixer weights. `conv1d` is [conv_kernel, conv_dim] F32; `ssm_a` is the converter's stored
// -exp(A_log) vector.
struct NemochonkGdpWeights {
    DenseWeight q, k, v, out, gate, conv1d;
    DenseWeight alpha, beta, a, dt_bias, norm;
};

// Sparse-MQA mixer and its per-token LayerNorm'ed indexer.
struct NemochonkSparseMqaWeights {
    DenseWeight q, k, v, out;
    DenseWeight index_q_norm, index_q_norm_bias;
    DenseWeight index_k_norm, index_k_norm_bias;
    DenseWeight index_q, index_k, index_proj;
};

// Ungated clamped-squared-ReLU dense FFN (2 matrices: up, down).
struct NemochonkDenseFfnWeights {
    DenseWeight up, down;
};

// Latent shortcut MoE: the routed path runs in the `moe_latent` space with the shared expert in `n_embd`.
// `pre_exp_norm` is optional on the MTP block and required on trunk MoE blocks.
struct NemochonkMoeWeights {
    DenseWeight pre_exp_norm;
    DenseWeight router;     // F32 ffn_gate_inp
    DenseWeight probs_bias; // F32 exp_probs_b.bias
    DenseWeight latent_down, latent_up, routed_norm;
    DenseWeight shared_up, shared_down;
};

// One decoder block. The mixer/FFN members not used by the block's kind stay unbound (tensor == nullptr).
struct NemochonkLayerWeights {
    DenseWeight attn_norm;
    DenseWeight hc_attn_read, hc_attn_write, hc_attn_mix;
    NemochonkGdpWeights gdp;
    NemochonkSparseMqaWeights mqa;
    DenseWeight ffn_norm;
    DenseWeight hc_ffn_read, hc_ffn_write, hc_ffn_mix;
    DenseWeight hc_moe_read;
    NemochonkDenseFfnWeights dense_ffn;
    NemochonkMoeWeights moe;
};

struct NemochonkGlobalWeights {
    DenseWeight token_embd; // gathered by row
    DenseWeight output;     // separate LM head
    DenseWeight output_norm;
    DenseWeight hc_head_read;
};

// The inline MTP block (blk.<n_layer>.*) and its nextn attachment heads.
struct NemochonkMtpWeights {
    DenseWeight eh_proj;
    DenseWeight enorm, hnorm;
    DenseWeight shared_head_norm;
    DenseWeight output; // optional narrower LM head (nextn.output.weight or narrower draft output.weight)
    NemochonkLayerWeights layer;
};

struct NemochonkWeights {
    NemochonkGlobalWeights global;
    std::vector<NemochonkLayerWeights> layers; // the trunk
    NemochonkMtpWeights mtp;
    std::vector<MoeLayerDesc> moe; // routed expert banks in layer order (trunk, plus MTP when loaded)
    bool has_mtp = false;
};

// Binds every tensor of `model` to exactly one role in `w`, checking each shape and type against `config`, and
// returns the dense weights in binding order (the upload list). With `load_mtp && config.has_mtp`, binds the inline
// or companion-pack MTP block and its nextn heads; otherwise ignores MTP block tensors. Fails on a missing,
// unexpected or wrong-shape/type tensor or an mmproj mismatch.
Result<std::vector<DenseWeight*>> bind_nemochonk_weights(const GgufModel& model, const NemochonkConfig& config,
                                                         NemochonkWeights& w, bool load_mtp = false);

// Binds a standalone MTP draft GGUF's MTP block and nextn heads onto an already bound target weight set `w`
// (whose trunk/global weights stay from the target), returning the appended dense upload list. An optional copy of
// token_embd is validated against `config` (shape, type and GPU role) but not bound; an optional output.weight is
// bound to w.mtp.output when strictly smaller in bytes than w.global.output, else validated only. Unexpected draft
// tensors fail.
Result<std::vector<DenseWeight*>> bind_nemochonk_mtp_weights(const GgufModel& model, const NemochonkConfig& config,
                                                             NemochonkWeights& w);

} // namespace am
