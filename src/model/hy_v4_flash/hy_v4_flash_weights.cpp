#include "model/hy_v4_flash/hy_v4_flash_weights.h"

#include "kernels/activations.h"
#include "model/weight_binder.h"

#include <charconv>
#include <format>
#include <string>
#include <string_view>

namespace am {

namespace {

// The block index of a "blk.N." name, or -1.
int block_of(std::string_view name) {
    if (!name.starts_with("blk."))
        return -1;
    name.remove_prefix(4);
    int il = -1;
    auto [end, ec] = std::from_chars(name.data(), name.data() + name.size(), il);
    return ec == std::errc{} && end < name.data() + name.size() && *end == '.' ? il : -1;
}

Status bind_global(WeightBinder& b, const HyV4FlashConfig& c, HyV4FlashWeights& w) {
    const int64_t n_embd = c.n_embd;
    const int64_t n_vocab = c.n_vocab;
    const int64_t hc = c.hc_count;
    HyV4FlashGlobalWeights& g = w.global;

    AM_CHECK(b.dense(g.token_embd, "token_embd.weight", WeightRole::Rows, {n_embd, n_vocab}));
    AM_CHECK(b.dense(g.output_norm, "output_norm.weight", WeightRole::F32, {n_embd}));
    AM_CHECK(
        b.dense(g.output, "output.weight", WeightRole::Matrix, {n_embd, n_vocab}, "a tied LM head is not supported"));
    AM_CHECK(b.dense(g.hc_head_fn, "output_hc_fn.weight", WeightRole::Matrix, {hc * n_embd, hc}));
    AM_CHECK(b.dense(g.hc_head_base, "output_hc_base.weight", WeightRole::F32, {hc}));
    AM_CHECK(b.dense(g.hc_head_scale, "output_hc_scale.weight", WeightRole::F32, {1}));

    if (c.engram_n_heads() > 0 && c.n_engram_modules() > 0) {
        AM_TRY(w.per_layer_tok_embd,
               b.take("per_layer_token_embd.weight", {int64_t(c.ple_head_dim), c.engram_total_rows()},
                      "Engram table tensor is required when hy_v4_flash.ple.layers is set"));
    }
    return {};
}

Status bind_layer(WeightBinder& b, const GgufModel& model, HyV4FlashLayerWeights& lw, std::vector<MoeLayerDesc>& moe,
                  const HyV4FlashConfig& c, int il) {
    const auto name = [&](std::string_view part) { return std::format("blk.{}.{}", il, part); };
    const HyV4FlashLayerConfig& lc = c.layers[size_t(il)];

    const int64_t n_embd = c.n_embd;
    const int64_t n_head_l = lc.n_head;
    const int64_t k_mla = c.head_dim_k;
    const int64_t v_mla = c.head_dim_v;
    const int64_t n_rot = c.n_rot;
    const int64_t n_nope = c.head_dim_qk_nope();
    const int64_t q_lora = c.q_lora_rank;
    const int64_t kv_lora = c.kv_lora_rank;
    const int64_t hc = c.hc_count;

    // Attention + MLA projections
    AM_CHECK(b.dense(lw.attn_norm, name("attn_norm.weight"), WeightRole::F32, {n_embd}));
    AM_CHECK(b.dense(lw.attn_sinks, name("attn_sinks.weight"), WeightRole::F32, {n_head_l}));
    AM_CHECK(b.dense(lw.wq_a, name("attn_q_a.weight"), WeightRole::Matrix, {n_embd, q_lora}));
    AM_CHECK(b.dense(lw.attn_q_a_norm, name("attn_q_a_norm.weight"), WeightRole::F32, {q_lora}));
    AM_CHECK(b.dense(lw.wq_b, name("attn_q_b.weight"), WeightRole::Matrix, {q_lora, n_head_l * k_mla}));
    AM_CHECK(b.dense(lw.wkv_a_mqa, name("attn_kv_a_mqa.weight"), WeightRole::Matrix, {n_embd, kv_lora + n_rot}));
    AM_CHECK(b.dense(lw.attn_kv_a_norm, name("attn_kv_a_norm.weight"), WeightRole::F32, {kv_lora}));
    AM_CHECK(b.dense(lw.wk_b, name("attn_k_b.weight"), WeightRole::Matrix, {n_nope, kv_lora, n_head_l}));
    AM_CHECK(b.dense(lw.wv_b, name("attn_v_b.weight"), WeightRole::Matrix, {kv_lora, v_mla, n_head_l}));
    AM_CHECK(b.dense(lw.wo, name("attn_output.weight"), WeightRole::Matrix, {n_head_l * v_mla, n_embd}));
    AM_CHECK(b.dense(lw.wqkv_gate, name("attn_gate.weight"), WeightRole::Matrix, {n_embd, n_head_l * v_mla}));
    AM_CHECK(b.dense(lw.attn_post_norm, name("post_attention_norm.weight"), WeightRole::F32, {n_embd}));

    // Hyper-connections (iHC)
    AM_CHECK(b.dense(lw.hc_attn_fn, name("hc_attn_fn.weight"), WeightRole::Matrix, {hc * n_embd, 2 * hc}));
    AM_CHECK(b.dense(lw.hc_attn_base, name("hc_attn_base.weight"), WeightRole::F32, {2 * hc}));
    AM_CHECK(b.dense(lw.hc_attn_scale, name("hc_attn_scale.weight"), WeightRole::F32, {2}));
    AM_CHECK(b.dense(lw.hc_ffn_fn, name("hc_ffn_fn.weight"), WeightRole::Matrix, {hc * n_embd, 2 * hc}));
    AM_CHECK(b.dense(lw.hc_ffn_base, name("hc_ffn_base.weight"), WeightRole::F32, {2 * hc}));
    AM_CHECK(b.dense(lw.hc_ffn_scale, name("hc_ffn_scale.weight"), WeightRole::F32, {2}));

    // FFN norms
    AM_CHECK(b.dense(lw.ffn_norm, name("ffn_norm.weight"), WeightRole::F32, {n_embd}));
    AM_CHECK(b.dense(lw.ffn_post_norm, name("post_ffw_norm.weight"), WeightRole::F32, {n_embd}));

    // Sparse pooled indexer
    if (lc.has_indexer) {
        const int64_t n_idx = c.indexer_head_size;
        const int64_t n_idx_head = c.indexer_n_head;
        const int64_t kpool = c.indexer_kpool;
        HyV4FlashIndexerWeights& idx = lw.indexer;
        AM_CHECK(b.dense(idx.attn_k, name("indexer.attn_k.weight"), WeightRole::Matrix, {n_embd, n_idx}));
        AM_CHECK(b.dense(idx.k_norm, name("indexer.k_norm.weight"), WeightRole::F32, {n_idx}));
        AM_CHECK(b.dense(idx.kpool_value, name("indexer_compressor_value.weight"), WeightRole::Matrix, {n_idx, n_idx}));
        AM_CHECK(b.dense(idx.kpool_gate, name("indexer_compressor_gate.weight"), WeightRole::Matrix, {n_idx, n_idx}));
        AM_CHECK(b.dense(idx.kpool_ape, name("indexer_compressor_ape.weight"), WeightRole::F32, {n_idx, kpool}));
        AM_CHECK(b.dense(idx.comp_norm, name("indexer_compressor_norm.weight"), WeightRole::F32, {n_idx}));
        AM_CHECK(
            b.dense(idx.attn_q_b, name("indexer.attn_q_b.weight"), WeightRole::Matrix, {q_lora, n_idx * n_idx_head}));
        AM_CHECK(b.dense(idx.proj, name("indexer.proj.weight"), WeightRole::Matrix, {n_embd, n_idx_head}));
    }

    // Engram
    if (lc.engram_index >= 0) {
        const int64_t n_heads = c.engram_n_heads();
        const int64_t head_dim = c.ple_head_dim;
        HyV4FlashEngramWeights& eng = lw.engram;
        AM_CHECK(
            b.dense(eng.kv, name("engram_kv.weight"), WeightRole::Matrix, {n_heads * head_dim, n_embd * (hc + 1)}));
        AM_CHECK(b.dense(eng.kv_b, name("engram_kv_b.weight"), WeightRole::F32, {n_embd, hc + 1}));
        AM_CHECK(b.dense(eng.gate, name("engram_gate.weight"), WeightRole::F32, {n_embd, hc}));
        AM_CHECK(b.dense(eng.lookup_norm, name("engram_lookup_norm.weight"), WeightRole::F32, {head_dim, n_heads}));
        AM_CHECK(b.dense(eng.pre_gamma, name("engram_pre_gamma.weight"), WeightRole::F32, {n_embd}));
        AM_CHECK(b.dense(eng.hc_scale, name("engram_hc_scale.weight"), WeightRole::F32, {n_embd, hc}));
    }

    // Dense leading FFN vs LatentMoE
    if (il < c.n_layer_dense_lead) {
        const int64_t n_ff = lc.n_ff;
        if (n_ff <= 0)
            return make_error("hy_v4_flash: dense layer {} has feed_forward_length {}", il, n_ff);
        AM_CHECK(b.dense(lw.dense_ffn.gate, name("ffn_gate.weight"), WeightRole::Matrix, {n_embd, n_ff}));
        AM_CHECK(b.dense(lw.dense_ffn.down, name("ffn_down.weight"), WeightRole::Matrix, {n_ff, n_embd}));
        AM_CHECK(b.dense(lw.dense_ffn.up, name("ffn_up.weight"), WeightRole::Matrix, {n_embd, n_ff}));
    } else {
        const int64_t n_ff_exp = lc.n_ff_exp;
        const int64_t n_exp = c.n_expert;
        const int64_t n_shared = c.n_expert_shared;
        const int64_t n_latent = c.expert_latent_dim();
        if (n_ff_exp <= 0)
            return make_error("hy_v4_flash: MoE layer {} has expert_feed_forward_length {}", il, n_ff_exp);

        HyV4FlashMoeWeights& mw = lw.moe;
        AM_CHECK(b.dense(mw.gate_inp, name("ffn_gate_inp.weight"), WeightRole::F32, {n_embd, n_exp}));
        if (model.tensor(name("exp_probs_b.bias")) != nullptr)
            AM_CHECK(b.dense(mw.exp_probs_b, name("exp_probs_b.bias"), WeightRole::F32, {n_exp}));
        if (c.n_expert_latent > 0) {
            AM_CHECK(b.dense(mw.routed_down, name("ffn_routed_down.weight"), WeightRole::Matrix, {n_embd, n_latent}));
            AM_CHECK(b.dense(mw.routed_up, name("ffn_routed_up.weight"), WeightRole::Matrix, {n_latent, n_embd}));
        }

        MoeLayerDesc d;
        d.layer = il;
        d.n_expert = c.n_expert;
        d.top_k = c.n_expert_used;
        d.act = kernels::GluAct::Silu;
        d.glu_clamp = lc.swiglu_clamp_exp;
        d.ungated = false;
        AM_CHECK(b.bank(d.gate, d.gate_scale, d.gate_input_scale, name("ffn_gate_exps.weight"),
                        {n_latent, n_ff_exp, n_exp}));
        AM_CHECK(b.bank(d.up, d.up_scale, d.up_input_scale, name("ffn_up_exps.weight"), {n_latent, n_ff_exp, n_exp}));
        AM_CHECK(b.bank(d.down, d.down_scale, d.down_input_scale, name("ffn_down_exps.weight"),
                        {n_ff_exp, n_latent, n_exp}));
        moe.push_back(d);

        if (n_shared > 0) {
            AM_CHECK(b.dense(mw.gate_shexp, name("ffn_gate_shexp.weight"), WeightRole::Matrix,
                             {n_embd, n_ff_exp * n_shared}));
            AM_CHECK(b.dense(mw.down_shexp, name("ffn_down_shexp.weight"), WeightRole::Matrix,
                             {n_ff_exp * n_shared, n_embd}));
            AM_CHECK(
                b.dense(mw.up_shexp, name("ffn_up_shexp.weight"), WeightRole::Matrix, {n_embd, n_ff_exp * n_shared}));
        }
    }
    return {};
}

} // namespace

Result<std::vector<DenseWeight*>> bind_hy_v4_flash_weights(const GgufModel& model, const HyV4FlashConfig& c,
                                                           HyV4FlashWeights& w) {
    w = {};
    std::vector<DenseWeight*> dense;
    WeightBinder b(model, dense);
    AM_CHECK(bind_global(b, c, w));

    w.layers.assign(size_t(c.n_layer), {});
    for (int il = 0; il < c.n_layer; ++il)
        AM_CHECK(bind_layer(b, model, w.layers[size_t(il)], w.moe, c, il));

    const TensorInfo* t = b.first_unbound([&](const TensorInfo& x) {
        if (model.has_mmproj() && x.file_index == model.mmproj_file())
            return true;
        // Skip DFly2.1 speculative drafter tensors (bound separately by DflyWeights).
        if (x.name.starts_with("dfly."))
            return true;
        // Skip NextN/MTP blocks (blk.i.* for i >= n_layer).
        const int il = block_of(x.name);
        if (il >= c.n_layer)
            return true;
        return false;
    });
    if (t != nullptr)
        return make_error("unknown tensor '{}': not part of the hy_v4_flash text layout this engine loads", t->name);
    return dense;
}

} // namespace am
