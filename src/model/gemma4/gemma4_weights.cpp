#include "model/gemma4/gemma4_weights.h"

#include "kernels/kernels.h"
#include "model/weight_binder.h"

#include <cstring>
#include <format>
#include <string>
#include <string_view>

namespace am {

namespace {

Status bind_layer(WeightBinder& b, const GgufModel& m, Gemma4LayerWeights& w, std::vector<MoeLayerDesc>& moe,
                  const Gemma4Config& c, int il) {
    const auto name = [&](std::string_view part) { return std::format("blk.{}.{}", il, part); };
    const Gemma4Attention& a = c.attention(il);
    const int64_t n_embd = c.n_embd;
    const int64_t q_dim = int64_t(c.n_head) * a.head_dim;
    const int64_t kv_dim = int64_t(a.n_head_kv) * a.head_dim;

    AM_CHECK(b.dense(w.attn_norm, name("attn_norm.weight"), WeightRole::F32, {n_embd}));
    AM_CHECK(b.dense(w.q, name("attn_q.weight"), WeightRole::Matrix, {n_embd, q_dim},
                     "only separate Q/K/V projections are supported"));
    AM_CHECK(b.dense(w.k, name("attn_k.weight"), WeightRole::Matrix, {n_embd, kv_dim}));
    // Without attn_v the layer's V is its K projection (llama.cpp: use_alternative_attention).
    if (m.tensor(name("attn_v.weight")) != nullptr)
        AM_CHECK(b.dense(w.v, name("attn_v.weight"), WeightRole::Matrix, {n_embd, kv_dim}));
    AM_CHECK(b.dense(w.out, name("attn_output.weight"), WeightRole::Matrix, {q_dim, n_embd}));
    AM_CHECK(b.dense(w.q_norm, name("attn_q_norm.weight"), WeightRole::F32, {a.head_dim}));
    AM_CHECK(b.dense(w.k_norm, name("attn_k_norm.weight"), WeightRole::F32, {a.head_dim}));
    AM_CHECK(b.dense(w.attn_post_norm, name("post_attention_norm.weight"), WeightRole::F32, {n_embd}));

    AM_CHECK(b.dense(w.ffn_norm, name("ffn_norm.weight"), WeightRole::F32, {n_embd}));
    AM_CHECK(b.dense(w.ffn_gate, name("ffn_gate.weight"), WeightRole::Matrix, {n_embd, c.dense_ffn}));
    AM_CHECK(b.dense(w.ffn_up, name("ffn_up.weight"), WeightRole::Matrix, {n_embd, c.dense_ffn}));
    AM_CHECK(b.dense(w.ffn_down, name("ffn_down.weight"), WeightRole::Matrix, {c.dense_ffn, n_embd}));
    AM_CHECK(b.dense(w.post_ffw_norm_1, name("post_ffw_norm_1.weight"), WeightRole::F32, {n_embd}));

    AM_CHECK(b.dense(w.pre_ffw_norm_2, name("pre_ffw_norm_2.weight"), WeightRole::F32, {n_embd}));
    AM_CHECK(b.dense(w.router, name("ffn_gate_inp.weight"), WeightRole::F32, {n_embd, c.n_expert}));
    AM_CHECK(b.dense(w.router_scale, name("ffn_gate_inp.scale"), WeightRole::F32, {n_embd}));
    AM_CHECK(b.dense(w.post_ffw_norm_2, name("post_ffw_norm_2.weight"), WeightRole::F32, {n_embd}));
    // A per-expert scale on the down projection's output (llama.cpp's weight scale of ffn_down_exps).
    if (m.tensor(name("ffn_down_exps.scale")) != nullptr)
        AM_CHECK(b.dense(w.expert_scale, name("ffn_down_exps.scale"), WeightRole::F32, {c.n_expert}));
    AM_CHECK(b.dense(w.post_ffw_norm, name("post_ffw_norm.weight"), WeightRole::F32, {n_embd}));

    if (m.tensor(name("layer_output_scale.weight")) != nullptr) {
        AM_TRY(const TensorInfo* s, b.take(name("layer_output_scale.weight"), {1}));
        if (s->type != QuantType::F32)
            return make_error("tensor '{}' has type {}, expected F32", s->name, quant_info(s->type)->name);
        AM_CHECK(read_tensor_range(*s, 0, &w.out_scale, sizeof(float)));
    }

    MoeLayerDesc d;
    d.layer = il;
    d.n_expert = c.n_expert;
    d.top_k = c.n_expert_used;
    d.act = kernels::GluAct::GeluTanh;
    if (m.tensor(name("ffn_gate_up_exps.weight")) != nullptr) {
        AM_CHECK(b.bank(d.gate_up, d.gate_up_scale, name("ffn_gate_up_exps.weight"),
                        {n_embd, 2 * int64_t(c.expert_ffn), c.n_expert}));
    } else {
        AM_CHECK(b.bank(d.gate, d.gate_scale, name("ffn_gate_exps.weight"), {n_embd, c.expert_ffn, c.n_expert}));
        AM_CHECK(b.bank(d.up, d.up_scale, name("ffn_up_exps.weight"), {n_embd, c.expert_ffn, c.n_expert}));
    }
    // Gemma 4 folds ffn_down_exps.scale into the routing weights (w.expert_scale above), so use the 2-arg bank()
    // overload that leaves .scale ownership to the family rather than MoeExecutor.
    AM_TRY(d.down, b.bank(name("ffn_down_exps.weight"), {c.expert_ffn, n_embd, c.n_expert}));
    moe.push_back(d);
    return {};
}

} // namespace

Result<std::vector<DenseWeight*>> bind_gemma4_weights(const GgufModel& model, const Gemma4Config& c, Gemma4Weights& w) {
    std::vector<DenseWeight*> dense;
    WeightBinder b(model, dense);

    Gemma4GlobalWeights& g = w.global;
    AM_CHECK(b.dense(g.token_embd, "token_embd.weight", WeightRole::Rows, {c.n_embd, c.n_vocab}));
    if (model.tensor("output.weight") != nullptr) {
        AM_CHECK(b.dense(g.output, "output.weight", WeightRole::Matrix, {c.n_embd, c.n_vocab}));
    } else if (!kernels::gpu_supports(g.token_embd.tensor->type)) {
        // The LM head is tied to the token embeddings, so they are multiplied as well as gathered.
        return make_error("tensor 'token_embd.weight' has type {}, which has no GPU matmul (it is the tied LM head)",
                          quant_info(g.token_embd.tensor->type)->name);
    }
    AM_CHECK(b.dense(g.output_norm, "output_norm.weight", WeightRole::F32, {c.n_embd}));
    if (c.n_global_layers() > 0)
        AM_CHECK(b.dense(g.rope_freqs, "rope_freqs.weight", WeightRole::F32, {c.global.rope_dims / 2}));

    w.layers.assign(size_t(c.n_layer), {});
    w.moe.clear();
    for (int il = 0; il < c.n_layer; ++il)
        AM_CHECK(bind_layer(b, model, w.layers[size_t(il)], w.moe, c, il));

    if (const TensorInfo* t = b.first_unbound([](const TensorInfo&) { return false; }); t != nullptr)
        return make_error("unknown tensor '{}': not part of the gemma4 layout this engine loads", t->name);
    return dense;
}

} // namespace am
