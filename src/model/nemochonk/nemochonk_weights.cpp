#include "model/nemochonk/nemochonk_weights.h"

#include "kernels/kernels.h"
#include "model/weight_binder.h"

#include <charconv>
#include <format>
#include <initializer_list>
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

Status bind_gdp(WeightBinder& b, NemochonkGdpWeights& g, const NemochonkConfig& c, int il) {
    const auto name = [&](std::string_view part) { return std::format("blk.{}.{}", il, part); };
    const int64_t q_dim = c.gdp_q_dim();
    const int64_t conv_dim = c.gdp_conv_dim();
    AM_CHECK(b.dense(g.q, name("attn_q.weight"), WeightRole::Matrix, {c.n_embd, q_dim}));
    AM_CHECK(b.dense(g.k, name("attn_k.weight"), WeightRole::Matrix, {c.n_embd, c.gdp_k_dim()}));
    AM_CHECK(b.dense(g.v, name("attn_v.weight"), WeightRole::Matrix, {c.n_embd, c.gdp_v_dim()}));
    AM_CHECK(b.dense(g.out, name("attn_output.weight"), WeightRole::Matrix, {c.ssm_inner, c.n_embd}));
    AM_CHECK(b.dense(g.gate, name("attn_gate.weight"), WeightRole::Matrix, {c.n_embd, c.ssm_inner}));
    AM_CHECK(b.dense(g.conv1d, name("ssm_conv1d.weight"), WeightRole::Conv, {c.ssm_conv_kernel, conv_dim}));
    if (g.conv1d.tensor->type != QuantType::F32)
        return make_error("tensor '{}' has type {}, expected F32 for GDP conv1d", g.conv1d.tensor->name,
                          quant_info(g.conv1d.tensor->type)->name);
    AM_CHECK(b.dense(g.alpha, name("ssm_alpha.weight"), WeightRole::Matrix, {c.n_embd, c.ssm_n_v_head}));
    AM_CHECK(b.dense(g.beta, name("ssm_beta.weight"), WeightRole::Matrix,
                     {c.n_embd, int64_t(c.ssm_n_v_head) * c.gdp_householder}));
    AM_CHECK(b.dense(g.a, name("ssm_a.weight"), WeightRole::F32, {c.ssm_n_v_head}));
    AM_CHECK(b.dense(g.dt_bias, name("ssm_dt.bias"), WeightRole::F32, {c.ssm_n_v_head}));
    AM_CHECK(b.dense(g.norm, name("ssm_norm.weight"), WeightRole::F32, {c.ssm_inner}));
    return {};
}

Status bind_mqa(WeightBinder& b, NemochonkSparseMqaWeights& q, const NemochonkConfig& c, int il) {
    const auto name = [&](std::string_view part) { return std::format("blk.{}.{}", il, part); };
    const int64_t q_dim = c.mqa_q_dim();
    const int64_t kv_dim = c.mqa_kv_dim();
    AM_CHECK(b.dense(q.q, name("attn_q.weight"), WeightRole::Matrix, {c.n_embd, q_dim}));
    AM_CHECK(b.dense(q.k, name("attn_k.weight"), WeightRole::Matrix, {c.n_embd, kv_dim}));
    AM_CHECK(b.dense(q.v, name("attn_v.weight"), WeightRole::Matrix, {c.n_embd, kv_dim}));
    AM_CHECK(b.dense(q.out, name("attn_output.weight"), WeightRole::Matrix, {q_dim, c.n_embd}));

    AM_CHECK(b.dense(q.index_q_norm, name("indexer.q_norm.weight"), WeightRole::F32, {c.n_embd}));
    AM_CHECK(b.dense(q.index_q_norm_bias, name("indexer.q_norm.bias"), WeightRole::F32, {c.n_embd}));
    AM_CHECK(b.dense(q.index_k_norm, name("indexer.k_norm.weight"), WeightRole::F32, {c.index_head_dim}));
    AM_CHECK(b.dense(q.index_k_norm_bias, name("indexer.k_norm.bias"), WeightRole::F32, {c.index_head_dim}));
    AM_CHECK(b.dense(q.index_q, name("indexer.attn_q_b.weight"), WeightRole::Matrix,
                     {c.n_embd, int64_t(c.index_n_head) * c.index_head_dim}));
    AM_CHECK(b.dense(q.index_k, name("indexer.attn_k.weight"), WeightRole::Matrix, {c.n_embd, c.index_head_dim}));
    AM_CHECK(b.dense(q.index_proj, name("indexer.proj.weight"), WeightRole::Matrix, {c.n_embd, c.index_n_head}));
    return {};
}

Status bind_layer(WeightBinder& b, const GgufModel& model, NemochonkLayerWeights& w, std::vector<MoeLayerDesc>& moe,
                  const NemochonkConfig& c, int il, const NemochonkLayerConfig& lc, bool is_mtp) {
    const auto name = [&](std::string_view part) { return std::format("blk.{}.{}", il, part); };
    const int64_t n_embd = c.n_embd;

    AM_CHECK(b.dense(w.attn_norm, name("attn_norm.weight"), WeightRole::F32, {n_embd}));
    if (!is_mtp) {
        AM_CHECK(b.dense(w.hc_attn_read, name("hc_attn_read.weight"), WeightRole::F32, {c.n_stream}));
        AM_CHECK(b.dense(w.hc_attn_write, name("hc_attn_write.weight"), WeightRole::F32, {c.n_stream}));
        AM_CHECK(b.dense(w.hc_attn_mix, name("hc_attn_mix.weight"), WeightRole::F32, {c.n_stream, c.n_stream}));
    }

    if (lc.mixer == NemochonkMixerKind::Gdp) {
        AM_CHECK(bind_gdp(b, w.gdp, c, il));
    } else {
        AM_CHECK(bind_mqa(b, w.mqa, c, il));
    }

    if (lc.ffn == NemochonkFfnKind::None)
        return {};

    AM_CHECK(b.dense(w.ffn_norm, name("ffn_norm.weight"), WeightRole::F32, {n_embd}));
    if (!is_mtp) {
        AM_CHECK(b.dense(w.hc_ffn_read, name("hc_ffn_read.weight"), WeightRole::F32, {c.n_stream}));
        AM_CHECK(b.dense(w.hc_ffn_write, name("hc_ffn_write.weight"), WeightRole::F32, {c.n_stream}));
        AM_CHECK(b.dense(w.hc_ffn_mix, name("hc_ffn_mix.weight"), WeightRole::F32, {c.n_stream, c.n_stream}));
    }

    if (lc.ffn == NemochonkFfnKind::Dense) {
        AM_CHECK(b.dense(w.dense_ffn.up, name("ffn_up.weight"), WeightRole::Matrix, {n_embd, c.dense_ffn}));
        AM_CHECK(b.dense(w.dense_ffn.down, name("ffn_down.weight"), WeightRole::Matrix, {c.dense_ffn, n_embd}));
        return {};
    }

    // MoE: shortcut latent routing plus one shared expert. The MTP block is a single-residual-stream layer, so it
    // has no HC shortcut read and may omit the shortcut pre-norm.
    NemochonkMoeWeights& m = w.moe;
    if (!is_mtp)
        AM_CHECK(b.dense(w.hc_moe_read, name("hc_moe_read.weight"), WeightRole::F32, {c.n_stream}));
    // The MTP block may omit the shortcut pre-norm (its routed path then reads the FFN norm's input); trunk MoE
    // blocks require it.
    if (!is_mtp || model.tensor(name("ffn_pre_exp_norm.weight")) != nullptr)
        AM_CHECK(b.dense(m.pre_exp_norm, name("ffn_pre_exp_norm.weight"), WeightRole::F32, {n_embd}));
    AM_CHECK(b.dense(m.router, name("ffn_gate_inp.weight"), WeightRole::F32, {n_embd, c.n_expert}));
    AM_CHECK(b.dense(m.probs_bias, name("exp_probs_b.bias"), WeightRole::F32, {c.n_expert}));
    AM_CHECK(b.dense(m.latent_down, name("ffn_latent_down.weight"), WeightRole::Matrix, {n_embd, c.moe_latent}));
    AM_CHECK(b.dense(m.latent_up, name("ffn_latent_up.weight"), WeightRole::Matrix, {c.moe_latent, n_embd}));
    AM_CHECK(b.dense(m.routed_norm, name("ffn_routed_norm.weight"), WeightRole::F32, {c.moe_latent}));
    AM_CHECK(b.dense(m.shared_up, name("ffn_up_shexp.weight"), WeightRole::Matrix, {n_embd, c.expert_ffn}));
    AM_CHECK(b.dense(m.shared_down, name("ffn_down_shexp.weight"), WeightRole::Matrix, {c.expert_ffn, n_embd}));

    MoeLayerDesc d;
    d.layer = il;
    d.n_expert = c.n_expert;
    d.top_k = c.n_expert_used;
    d.ungated = true;
    d.unary_act = kernels::UnaryAct::ClampedSqrRelu;
    AM_TRY(d.up, b.bank(name("ffn_up_exps.weight"), {c.moe_latent, c.expert_ffn, c.n_expert}));
    AM_TRY(d.down, b.bank(name("ffn_down_exps.weight"), {c.expert_ffn, c.moe_latent, c.n_expert}));
    moe.push_back(d);
    return {};
}

Status bind_global(WeightBinder& b, NemochonkGlobalWeights& g, const NemochonkConfig& c) {
    AM_CHECK(b.dense(g.token_embd, "token_embd.weight", WeightRole::Rows, {c.n_embd, c.n_vocab}));
    AM_CHECK(b.dense(g.output, "output.weight", WeightRole::Matrix, {c.n_embd, c.n_vocab},
                     "a tied LM head is not supported"));
    AM_CHECK(b.dense(g.output_norm, "output_norm.weight", WeightRole::F32, {c.n_embd}));
    AM_CHECK(b.dense(g.hc_head_read, "hc_head_read.weight", WeightRole::F32, {c.n_stream}));
    return {};
}

Status check_optional_global(WeightBinder& b, const GgufModel& model, std::string_view name, WeightRole role,
                             std::initializer_list<int64_t> shape) {
    const TensorInfo* t = model.tensor(name);
    if (t == nullptr)
        return {};
    AM_TRY(const TensorInfo* bound, b.take(std::string(name), shape));
    (void)bound;
    const bool ok = role == WeightRole::Rows ? kernels::gpu_gathers(t->type) : kernels::gpu_supports(t->type);
    if (!ok)
        return make_error("tensor '{}' has type {}, which has no GPU {}", name, quant_info(t->type)->name,
                          role == WeightRole::Rows ? "row gather" : "matmul");
    return {};
}

// Binds the MTP block and its nextn attachment heads from `model` into an existing weight set. The MTP block is
// always the layer after the trunk (`config.n_layer`).
Status bind_mtp_block(WeightBinder& b, const GgufModel& model, const NemochonkConfig& c, NemochonkWeights& w) {
    AM_CHECK(bind_layer(b, model, w.mtp.layer, w.moe, c, c.n_layer, c.mtp_layer, /*is_mtp=*/true));
    const auto name = [&](std::string_view part) { return std::format("blk.{}.nextn.{}", c.n_layer, part); };
    AM_CHECK(b.dense(w.mtp.eh_proj, name("eh_proj.weight"), WeightRole::Matrix, {2 * int64_t(c.n_embd), c.n_embd}));
    AM_CHECK(b.dense(w.mtp.enorm, name("enorm.weight"), WeightRole::F32, {c.n_embd}));
    AM_CHECK(b.dense(w.mtp.hnorm, name("hnorm.weight"), WeightRole::F32, {c.n_embd}));
    AM_CHECK(b.dense(w.mtp.shared_head_norm, name("shared_head_norm.weight"), WeightRole::F32, {c.n_embd}));
    if (model.tensor("nextn.output.weight") != nullptr)
        AM_CHECK(b.dense(w.mtp.output, "nextn.output.weight", WeightRole::Matrix, {c.n_embd, c.n_vocab}));
    w.has_mtp = true;
    return {};
}

} // namespace

Result<std::vector<DenseWeight*>> bind_nemochonk_weights(const GgufModel& model, const NemochonkConfig& c,
                                                         NemochonkWeights& w, bool load_mtp) {
    if (load_mtp && !c.has_mtp)
        return make_error("the GGUF has no MTP block (nextn_predict_layers is 0 and no companion MTP pack)");
    const bool bind_mtp = load_mtp && c.has_mtp;

    std::vector<DenseWeight*> dense;
    WeightBinder b(model, dense);
    AM_CHECK(bind_global(b, w.global, c));

    w.layers.clear();
    w.moe.clear();
    w.has_mtp = false;
    w.layers.assign(size_t(c.n_layer), {});
    for (int il = 0; il < c.n_layer; ++il)
        AM_CHECK(bind_layer(b, model, w.layers[size_t(il)], w.moe, c, il, c.layers[size_t(il)], /*is_mtp=*/false));
    if (bind_mtp)
        AM_CHECK(bind_mtp_block(b, model, c, w));

    const TensorInfo* t = b.first_unbound([&](const TensorInfo& x) {
        if (model.has_mmproj() && x.file_index == model.mmproj_file())
            return true;
        // Without load_mtp the inline/companion MTP block and its nextn heads are ignored.
        if (!bind_mtp && c.has_mtp && (block_of(x.name) == c.n_layer || x.name == "nextn.output.weight"))
            return true;
        return false;
    });
    if (t != nullptr)
        return make_error("unknown tensor '{}': not part of the nemochonk text layout this engine loads", t->name);
    return dense;
}

Result<std::vector<DenseWeight*>> bind_nemochonk_mtp_weights(const GgufModel& model, const NemochonkConfig& c,
                                                             NemochonkWeights& w) {
    if (!c.has_mtp)
        return make_error("the draft GGUF has no MTP block (nextn_predict_layers is 0)");
    std::vector<DenseWeight*> dense;
    WeightBinder b(model, dense);
    // The standalone draft may carry copies of the shared embedding table and LM head; validate their shapes/types
    // here, keep the target's embedding table, and keep the draft's LM head only when it is strictly smaller.
    AM_CHECK(check_optional_global(b, model, "token_embd.weight", WeightRole::Rows, {c.n_embd, c.n_vocab}));
    const TensorInfo* draft_out = model.tensor("output.weight");
    const bool use_draft_out =
        draft_out != nullptr && w.global.output.tensor != nullptr && draft_out->bytes < w.global.output.tensor->bytes;
    if (use_draft_out)
        AM_CHECK(b.dense(w.mtp.output, "output.weight", WeightRole::Matrix, {c.n_embd, c.n_vocab}));
    else
        AM_CHECK(check_optional_global(b, model, "output.weight", WeightRole::Matrix, {c.n_embd, c.n_vocab}));
    w.has_mtp = false;
    AM_CHECK(bind_mtp_block(b, model, c, w));
    const TensorInfo* t =
        b.first_unbound([&](const TensorInfo& x) { return model.has_mmproj() && x.file_index == model.mmproj_file(); });
    if (t != nullptr)
        return make_error("unknown tensor '{}': not part of the nemochonk MTP draft layout this engine loads", t->name);
    return dense;
}

} // namespace am
