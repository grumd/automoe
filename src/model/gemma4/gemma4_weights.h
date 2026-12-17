#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "model/dense_arena.h"
#include "model/gemma4/gemma4_config.h"
#include "runtime/moe.h"

#include <vector>

namespace am {

// One layer. `v` is unbound on layers without attn_v (the global ones in 26B-A4B), whose V is their K projection.
// The routed experts are described by Gemma4Weights::moe and live in the ExpertStore.
struct Gemma4LayerWeights {
    DenseWeight attn_norm;
    DenseWeight q, k, v, out;
    DenseWeight q_norm, k_norm;
    DenseWeight attn_post_norm;

    // The dense GeGLU MLP and its norms
    DenseWeight ffn_norm, ffn_gate, ffn_up, ffn_down, post_ffw_norm_1;
    // The routed experts' input norm, router (F32) and its input scale, output norm and per-expert output scale
    DenseWeight pre_ffw_norm_2, router, router_scale, post_ffw_norm_2;
    DenseWeight expert_scale;  // ffn_down_exps.scale [n_expert]; unbound when the file has none
    DenseWeight post_ffw_norm; // after the MLP and expert outputs are summed

    float out_scale = 1.0f; // layer_output_scale, read on the host at bind time
};

struct Gemma4GlobalWeights {
    DenseWeight token_embd; // gathered by row, and the LM head when the file has no output.weight
    DenseWeight output;     // the LM head; unbound when tied to token_embd
    DenseWeight output_norm;
    DenseWeight rope_freqs; // the global layers' RoPE frequency factors [global rope dims / 2]

    const DenseWeight& lm_head() const { return output.tensor != nullptr ? output : token_embd; }
};

struct Gemma4Weights {
    Gemma4GlobalWeights global;
    std::vector<Gemma4LayerWeights> layers;
    std::vector<MoeLayerDesc> moe; // one per layer, GeGLU (GluAct::GeluTanh)
};

// Binds every tensor of `model` to exactly one role in `w`, checking each shape against `config`, and returns the
// dense weights in binding order: the upload list, pointing into `w`. Fails on a missing tensor, a shape mismatch, an
// unsupported type or a tensor the gemma4 layout this engine loads has no role for.
Result<std::vector<DenseWeight*>> bind_gemma4_weights(const GgufModel& model, const Gemma4Config& config,
                                                      Gemma4Weights& w);

} // namespace am
