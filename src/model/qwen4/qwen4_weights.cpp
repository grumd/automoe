#include "model/qwen4/qwen4_weights.h"

#include "model/weight_binder.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <format>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>

namespace am {

kernels::WeightView FfnWeights::router_and_shared_scale() const {
    kernels::WeightView v = router.view();
    v.n_out += 1;
    return v;
}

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

// Every tensor not bound must belong to an ignored MTP block or the vision projector.
Status check_all_bound(const WeightBinder& b, const GgufModel& m, const Qwen4Config& c) {
    const TensorInfo* t = b.first_unbound([&](const TensorInfo& x) {
        return (m.has_mmproj() && x.file_index == m.mmproj_file()) ||
               (c.has_mtp && (block_of(x.name) >= c.n_layer || x.name == "nextn.output.weight"));
    });
    if (t != nullptr)
        return make_error("unknown tensor '{}': not part of the qwen4exp layout this engine loads", t->name);
    return {};
}

// Binds a fused matrix tensor when present, or falls back to the unfused pair (concatenated along ne[1] at upload).
Status bind_fused_or_pair(WeightBinder& b, const GgufModel& m, DenseWeight& w, const std::string& fused,
                          const std::string& first, const std::string& second, int64_t n_in, int64_t n_out1,
                          int64_t n_out2) {
    if (m.tensor(fused) != nullptr)
        return b.dense(w, fused, WeightRole::Matrix, {n_in, n_out1 + n_out2});
    AM_CHECK(b.dense(w, first, WeightRole::Matrix, {n_in, n_out1}));
    AM_TRY(w.second, b.take(second, {n_in, n_out2}));
    if (w.second->type != w.tensor->type)
        return make_error("unfused pair '{}' ({}) and '{}' ({}) have different types", first,
                          quant_info(w.tensor->type)->name, second, quant_info(w.second->type)->name);
    return {};
}

Status bind_hc(WeightBinder& b, const GgufModel& m, HcWeights& w, const Qwen4Config& c, int il,
               std::string_view mixer) {
    const int64_t hc_dim = int64_t(c.hc_count) * c.n_embd;
    const auto name = [&](std::string_view part) { return std::format("blk.{}.hc_{}_{}.weight", il, mixer, part); };
    AM_CHECK(b.dense(w.norm, name("norm"), WeightRole::F32, {hc_dim}));
    AM_CHECK(bind_fused_or_pair(b, m, w.down_inject, name("down_inject"), name("down"), name("inject"), hc_dim,
                                c.hc_rank, c.hc_count));
    AM_CHECK(b.dense(w.up, name("up"), WeightRole::Matrix, {c.hc_rank, hc_dim}));
    return {};
}

Status bind_layer(WeightBinder& b, const GgufModel& m, LayerWeights& w, std::vector<MoeLayerDesc>& moe,
                  const Qwen4Config& c, int il, const LayerConfig& lc) {
    const auto name = [&](std::string_view part) { return std::format("blk.{}.{}", il, part); };
    const int64_t n_embd = c.n_embd;
    const int64_t hc_dim = int64_t(c.hc_count) * c.n_embd;
    AM_CHECK(bind_hc(b, m, w.hc_attn, c, il, "attn"));
    AM_CHECK(bind_hc(b, m, w.hc_ffn, c, il, "ffn"));

    if (lc.mixer == MixerKind::Gdn) {
        GdnWeights& g = w.gdn;
        const int64_t key_dim = int64_t(c.ssm_n_k_head) * c.ssm_state;
        const int64_t value_dim = c.ssm_inner;
        const int64_t conv_dim = 2 * key_dim + value_dim;
        AM_CHECK(bind_fused_or_pair(b, m, g.qkv_gate, name("attn_qkv_gate.weight"), name("attn_qkv.weight"),
                                    name("attn_gate.weight"), n_embd, conv_dim, value_dim));
        AM_CHECK(bind_fused_or_pair(b, m, g.beta_alpha, name("ssm_beta_alpha.weight"), name("ssm_beta.weight"),
                                    name("ssm_alpha.weight"), n_embd, c.ssm_n_v_head, c.ssm_n_v_head));
        AM_CHECK(b.dense(g.conv1d, name("ssm_conv1d.weight"), WeightRole::Conv, {c.ssm_conv_kernel, conv_dim}));
        AM_CHECK(b.dense(g.dt_bias, name("ssm_dt.bias"), WeightRole::F32, {c.ssm_n_v_head}));
        AM_CHECK(b.dense(g.a, name("ssm_a"), WeightRole::F32, {c.ssm_n_v_head}));
        AM_CHECK(b.dense(g.norm, name("ssm_norm.weight"), WeightRole::F32, {c.ssm_state}));
        AM_CHECK(b.dense(g.out, name("ssm_out.weight"), WeightRole::Matrix, {value_dim, n_embd}));
    } else {
        QsaWeights& q = w.qsa;
        const int64_t q_dim = int64_t(c.n_head) * c.head_dim;
        const int64_t kv_dim = int64_t(c.n_head_kv) * c.head_dim;
        AM_CHECK(b.dense(q.q, name("attn_q.weight"), WeightRole::Matrix, {n_embd, 2 * q_dim}));
        AM_CHECK(b.dense(q.k, name("attn_k.weight"), WeightRole::Matrix, {n_embd, kv_dim}));
        AM_CHECK(b.dense(q.v, name("attn_v.weight"), WeightRole::Matrix, {n_embd, kv_dim}));
        AM_CHECK(b.dense(q.out, name("attn_output.weight"), WeightRole::Matrix, {q_dim, n_embd}));
        AM_CHECK(b.dense(q.q_norm, name("attn_q_norm.weight"), WeightRole::F32, {c.head_dim}));
        AM_CHECK(b.dense(q.k_norm, name("attn_k_norm.weight"), WeightRole::F32, {c.head_dim}));
        AM_CHECK(b.dense(q.index_q, name("indexer.q_proj.weight"), WeightRole::Matrix,
                         {n_embd, int64_t(c.index_n_head) * c.index_head_dim}));
        AM_CHECK(b.dense(q.index_k, name("indexer.k_proj.weight"), WeightRole::Matrix, {n_embd, c.index_head_dim}));
        AM_CHECK(b.dense(q.index_q_norm, name("indexer.q_norm.weight"), WeightRole::F32, {c.index_head_dim}));
        AM_CHECK(b.dense(q.index_k_norm, name("indexer.k_norm.weight"), WeightRole::F32, {c.index_head_dim}));
    }

    if (lc.ple) {
        PleWeights& p = w.ple;
        const int64_t emb_dim = int64_t(c.ple_n_heads()) * c.ple_head_dim; // the gathered rows, flattened
        AM_CHECK(b.dense(p.key, name("ple_key.weight"), WeightRole::Matrix, {emb_dim, hc_dim}));
        AM_CHECK(b.dense(p.value, name("ple_value.weight"), WeightRole::Matrix, {emb_dim, n_embd}));
        AM_CHECK(b.dense(p.norm_key, name("ple_norm_key.weight"), WeightRole::F32, {hc_dim}));
        AM_CHECK(b.dense(p.norm_query, name("ple_norm_query.weight"), WeightRole::F32, {hc_dim}));
        AM_CHECK(b.dense(p.norm_conv, name("ple_norm_conv.weight"), WeightRole::F32, {hc_dim}));
        AM_CHECK(b.dense(p.conv1d, name("ple_conv1d.weight"), WeightRole::Conv, {c.ple_conv_kernel, hc_dim}));
    }

    w.is_moe = (lc.ffn == FfnKind::Moe);
    if (w.is_moe) {
        FfnWeights& f = w.ffn;
        // The shared scale is bound (and so uploaded) right after the router: together they are one matmul
        // (router_and_shared_scale), which Qwen4::load checks.
        AM_CHECK(b.dense(f.router, name("ffn_gate_inp.weight"), WeightRole::F32, {n_embd, c.n_expert}));
        AM_CHECK(b.dense(f.shared_scale, name("ffn_gate_inp_shexp.weight"), WeightRole::F32, {n_embd}));
        AM_CHECK(b.dense(f.shared_gate, name("ffn_gate_shexp.weight"), WeightRole::Matrix, {n_embd, c.shared_ffn}));
        AM_CHECK(b.dense(f.shared_up, name("ffn_up_shexp.weight"), WeightRole::Matrix, {n_embd, c.shared_ffn}));
        AM_CHECK(b.dense(f.shared_down, name("ffn_down_shexp.weight"), WeightRole::Matrix, {c.shared_ffn, n_embd}));

        MoeLayerDesc d;
        d.layer = il;
        d.n_expert = c.n_expert;
        d.top_k = c.n_expert_used;
        AM_CHECK(b.bank(d.gate, d.gate_scale, d.gate_input_scale, name("ffn_gate_exps.weight"),
                        {n_embd, c.expert_ffn, c.n_expert}));
        AM_CHECK(b.bank(d.up, d.up_scale, d.up_input_scale, name("ffn_up_exps.weight"),
                        {n_embd, c.expert_ffn, c.n_expert}));
        AM_CHECK(b.bank(d.down, d.down_scale, d.down_input_scale, name("ffn_down_exps.weight"),
                        {c.expert_ffn, n_embd, c.n_expert}));
        moe.push_back(d);
    } else {
        DenseFfnWeights& df = w.dense_ffn;
        AM_CHECK(b.dense(df.gate, name("ffn_gate.weight"), WeightRole::Matrix, {n_embd, c.dense_ffn}));
        AM_CHECK(b.dense(df.up, name("ffn_up.weight"), WeightRole::Matrix, {n_embd, c.dense_ffn}));
        AM_CHECK(b.dense(df.down, name("ffn_down.weight"), WeightRole::Matrix, {c.dense_ffn, n_embd}));
    }
    return {};
}

} // namespace

Result<std::vector<DenseWeight*>> bind_qwen4_weights(const GgufModel& model, const Qwen4Config& c, Qwen4Weights& w,
                                                     bool load_mtp) {
    std::vector<DenseWeight*> dense;
    WeightBinder b(model, dense);
    const int64_t hc_dim = int64_t(c.hc_count) * c.n_embd;

    GlobalWeights& g = w.global;
    AM_CHECK(b.dense(g.token_embd, "token_embd.weight", WeightRole::Rows, {c.n_embd, c.n_vocab}));
    AM_CHECK(b.dense(g.output, "output.weight", WeightRole::Matrix, {c.n_embd, c.n_vocab},
                     "an LM head tied to the token embeddings is not supported"));
    AM_CHECK(b.dense(g.output_hc_norm, "output_hc_norm.weight", WeightRole::F32, {hc_dim}));
    AM_CHECK(b.dense(g.output_hc_down, "output_hc_down.weight", WeightRole::Matrix, {hc_dim, c.hc_rank}));
    AM_CHECK(b.dense(g.output_hc_up, "output_hc_up.weight", WeightRole::Matrix, {c.hc_rank, hc_dim}));

    if (std::ranges::any_of(c.layers, &LayerConfig::ple)) {
        // The converter pads the table; the hash heads address rows below max(offset + vocab).
        int64_t rows = 0;
        for (size_t h = 0; h < c.ple_head_offsets.size(); ++h)
            rows = std::max(rows, int64_t(c.ple_head_offsets[h]) + c.ple_head_vocab[h]);
        const TensorInfo* t = model.tensor("per_layer_token_embd.weight");
        if (t != nullptr && t->ne[1] >= rows)
            rows = t->ne[1];
        AM_TRY(g.ple_table, b.take("per_layer_token_embd.weight", {c.ple_head_dim, rows}));
        // The table is read by get_rows straight from the file, so its type and row width are checked here, at
        // load, rather than faulting mid-decode inside the kernel.
        const QuantType type = g.ple_table->type;
        const std::string_view type_name = quant_info(type)->name;
        if (!kernels::gpu_gathers(type))
            return make_error("tensor '{}' has type {}, which has no GPU row gather", "per_layer_token_embd.weight",
                              type_name);
        // Block divisibility is already guaranteed by the parser and the shape pin above.
        const int64_t width = int64_t(c.ple_head_dim);
        if (width % 2 != 0)
            return make_error("tensor '{}' has type {} with row width {}, expected a multiple of 2 values",
                              "per_layer_token_embd.weight", type_name, width);
        if (model.tensor("per_layer_token_embd.scale") != nullptr) {
            AM_TRY(const TensorInfo* ps, b.take("per_layer_token_embd.scale", {1}));
            if (ps->type != QuantType::F32)
                return make_error("tensor 'per_layer_token_embd.scale' has type {}, expected F32",
                                  quant_info(ps->type)->name);
            float scale = 1.0f;
            AM_CHECK(read_tensor_range(*ps, 0, &scale, sizeof(scale)));
            if (!std::isfinite(scale))
                return make_error("tensor 'per_layer_token_embd.scale' has non-finite value");
            // Only apply the scale if it belongs to the same file as the active PLE table (a companion --ple
            // override replaces per_layer_token_embd.weight with an unscaled table).
            if (ps->file_index == g.ple_table->file_index)
                g.ple_scale = scale;
        }
    }

    w.layers.assign(size_t(c.n_layer), {});
    w.moe.clear();
    w.has_mtp = false;
    for (int il = 0; il < c.n_layer; ++il)
        AM_CHECK(bind_layer(b, model, w.layers[size_t(il)], w.moe, c, il, c.layers[size_t(il)]));

    if (load_mtp && c.has_mtp) {
        const int il = c.n_layer;
        const auto name = [&](std::string_view part) { return std::format("blk.{}.{}", il, part); };
        const LayerConfig mtp_lc = mtp_layer_config(c.n_expert > 0 ? FfnKind::Moe : FfnKind::Dense);
        AM_CHECK(bind_layer(b, model, w.mtp.layer, w.moe, c, il, mtp_lc));
        AM_CHECK(b.dense(w.mtp.eh_proj, name("nextn.eh_proj.weight"), WeightRole::Matrix, {2 * int64_t(c.n_embd), c.n_embd}));
        AM_CHECK(b.dense(w.mtp.enorm, name("nextn.enorm.weight"), WeightRole::F32, {c.n_embd}));
        AM_CHECK(b.dense(w.mtp.hnorm, name("nextn.hnorm.weight"), WeightRole::F32, {hc_dim}));
        AM_CHECK(b.dense(w.mtp.hc_head_norm, name("nextn.hc_head_norm.weight"), WeightRole::F32, {hc_dim}));
        AM_CHECK(b.dense(w.mtp.hc_head_down, name("nextn.hc_head_down.weight"), WeightRole::Matrix, {hc_dim, c.hc_rank}));
        AM_CHECK(b.dense(w.mtp.hc_head_up, name("nextn.hc_head_up.weight"), WeightRole::Matrix, {c.hc_rank, hc_dim}));
        w.has_mtp = true;
    }

    AM_CHECK(check_all_bound(b, model, c));
    return dense;
}

} // namespace am
