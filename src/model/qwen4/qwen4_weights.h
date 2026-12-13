#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "kernels/kernels.h"
#include "model/qwen4/qwen4_config.h"
#include "runtime/moe.h"

#include <vector>

namespace am {

// One dense tensor bound to a role: its GGUF source and, once uploaded, its place in the device arena.
struct DenseWeight {
    const TensorInfo* tensor = nullptr; // nullptr for roles a layer doesn't have
    const void* data = nullptr;         // device pointer into the dense arena
    int64_t n_in = 0;                   // device columns (0 -> tensor->ne[0]; set when TP-sharded)
    int64_t n_out = 0;                  // device rows (0 -> tensor->ne[1]; set when TP-sharded)

    // A matmul weight in GGUF layout: n_in inputs per row, n_out rows.
    kernels::WeightView view() const;
    // An F32 vector (norm gammas, biases, ssm_a, the shared-expert gate); binding checks the type.
    const float* f32() const { return static_cast<const float*>(data); }
};

// One hyper-connection mixer: grouped RMS norm, the fused down projection with the inject logits, up.
struct HcWeights {
    DenseWeight norm, down_inject, up;
};

struct GdnWeights {
    DenseWeight qkv_gate;   // fused: q, k, v (the conv input), then the output gate z
    DenseWeight beta_alpha; // fused: beta, then alpha
    DenseWeight conv1d, dt_bias, a, norm, out;
};

struct QsaWeights {
    DenseWeight q; // q and the output gate, interleaved per head
    DenseWeight k, v, out, q_norm, k_norm;
    DenseWeight index_q, index_k, index_q_norm, index_k_norm;
};

struct PleWeights {
    DenseWeight key, value, norm_key, norm_query, norm_conv, conv1d;
};

// The dense part of a MoE FFN. The routed experts are described by Qwen4Weights::moe and live in the ExpertStore.
struct FfnWeights {
    DenseWeight router;       // F32
    DenseWeight shared_scale; // sigmoid(shared_scale . x) scales the shared expert; in the arena right after the router
    DenseWeight shared_gate, shared_up, shared_down;

    // The router and the shared-expert scale as one F32 matmul of n_expert + 1 rows: the router logits, then the
    // shared scale's logit. One launch instead of two, and no one-row matmul (Lowtide does the same).
    kernels::WeightView router_and_shared_scale() const;
};

// Dense SwiGLU FFN weights for layers with FfnKind::Dense (no router or routed experts).
struct DenseFfnWeights {
    DenseWeight gate, up, down;
};

// A trunk layer. Only the mixer of the layer's kind is bound, ple only on PLE layers,
// and either `ffn` (when `is_moe`) or `dense_ffn` (when `!is_moe`).
struct LayerWeights {
    HcWeights hc_attn, hc_ffn;
    GdnWeights gdn;
    QsaWeights qsa;
    PleWeights ple;
    bool is_moe = true;
    FfnWeights ffn;
    DenseFfnWeights dense_ffn;
};

struct GlobalWeights {
    DenseWeight token_embd;                                   // rows are gathered, never multiplied
    DenseWeight output;                                       // the LM head
    DenseWeight output_hc_norm, output_hc_down, output_hc_up; // the final HC mixer, which is the output norm
    const TensorInfo* ple_table = nullptr;                    // read by row from the file (RowStore), never uploaded
};

// MTP draft block (blk.<n_layer>): nextn projections + one QSA + MoE layer, sharing token_embd and output.weight.
struct MtpWeights {
    DenseWeight eh_proj;
    DenseWeight enorm, hnorm;
    DenseWeight hc_head_norm, hc_head_down, hc_head_up;
    LayerWeights layer;
};

struct Qwen4Weights {
    GlobalWeights global;
    std::vector<LayerWeights> layers; // the trunk
    std::vector<MoeLayerDesc> moe;    // the routed expert banks of every MoE layer (trunk, plus MTP when loaded)
    MtpWeights mtp;
    bool has_mtp = false;
};

// Binds every tensor of `model` to exactly one role in `w`, checking each shape against `config`, and returns
// the dense weights in binding order: the upload list, pointing into `w`. Fails on a missing tensor, a shape
// mismatch, an unsupported type or an unknown tensor name. When `load_mtp && config.has_mtp`, binds the inline
// MTP block (`blk.<n_layer>.*` + `nextn.*`); otherwise ignores MTP blocks.
Result<std::vector<DenseWeight*>> bind_qwen4_weights(const GgufModel& model, const Qwen4Config& config,
                                                     Qwen4Weights& w, bool load_mtp = false);

} // namespace am
