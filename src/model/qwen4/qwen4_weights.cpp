#include "model/qwen4/qwen4_weights.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <format>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>

namespace am {

kernels::WeightView DenseWeight::view() const {
    const int64_t in = n_in > 0 ? n_in : tensor->ne[0];
    const int64_t out = n_out > 0 ? n_out : tensor->ne[1];
    return {data, tensor->type, in, out, row_bytes(*quant_info(tensor->type), in)};
}

kernels::WeightView FfnWeights::router_and_shared_scale() const {
    kernels::WeightView v = router.view();
    v.n_out += 1;
    return v;
}

namespace {

std::string shape_str(std::span<const int64_t> ne) {
    std::string s = "[";
    for (size_t i = 0; i < ne.size(); ++i)
        s += std::format("{}{}", i ? ", " : "", ne[i]);
    return s + "]";
}

bool is_float(QuantType t) {
    return t == QuantType::F32 || t == QuantType::F16 || t == QuantType::BF16;
}

// The block index of a "blk.N." name, or -1.
int block_of(std::string_view name) {
    if (!name.starts_with("blk."))
        return -1;
    name.remove_prefix(4);
    int il = -1;
    auto [end, ec] = std::from_chars(name.data(), name.data() + name.size(), il);
    return ec == std::errc{} && end < name.data() + name.size() && *end == '.' ? il : -1;
}

enum class Role {
    F32,    // F32 only: vectors (norm gammas, biases), and the router, which shares a matmul with a vector
    Matrix, // a matmul weight: a type with GPU matmul kernels (quantized, F32, F16 or BF16)
    Conv,   // a depthwise conv weight (ssm_conv1d, ple_conv1d): F32, F16 or BF16; F16 has no matmul
    Rows,   // gathered by row (token embeddings): a type get_rows handles
};

class Binder {
public:
    Binder(const GgufModel& m, std::vector<DenseWeight*>& dense)
        : m_(m), dense_(dense), bound_(m.tensors().size(), false) {}

    // Looks up `name`, checks its shape and marks it bound. `hint` explains a missing tensor.
    Result<const TensorInfo*> take(const std::string& name, std::initializer_list<int64_t> shape,
                                   std::string_view hint = {}) {
        const TensorInfo* t = m_.tensor(name);
        if (t == nullptr)
            return make_error("missing tensor '{}'{}{}", name, hint.empty() ? "" : ": ", hint);
        bound_[size_t(t - m_.tensors().data())] = true;
        std::array<int64_t, 4> want{1, 1, 1, 1};
        std::ranges::copy(shape, want.begin());
        if (t->ne != want)
            return make_error("tensor '{}' has shape {}, expected {}", name,
                              shape_str(std::span(t->ne).first(size_t(t->n_dims))),
                              shape_str(std::span(want).first(shape.size())));
        return t;
    }

    Status dense(DenseWeight& f, const std::string& name, Role role, std::initializer_list<int64_t> shape,
                 std::string_view hint = {}) {
        AM_TRY(f.tensor, take(name, shape, hint));
        const QuantType type = f.tensor->type;
        const std::string_view type_name = quant_info(type)->name;
        if (role == Role::F32 && type != QuantType::F32)
            return make_error("tensor '{}' has type {}, expected F32", name, type_name);
        if (role == Role::Matrix && !kernels::gpu_supports(type))
            return make_error("tensor '{}' has type {}, which has no GPU matmul", name, type_name);
        if (role == Role::Conv && !is_float(type))
            return make_error("tensor '{}' has type {}, expected F32, F16 or BF16", name, type_name);
        if (role == Role::Rows && !kernels::gpu_gathers(type))
            return make_error("tensor '{}' has type {}, which has no GPU row gather", name, type_name);
        dense_.push_back(&f);
        return {};
    }

    // An expert bank: binds and checks it before ExpertStore pins anything (the banks are most of the file).
    Result<const TensorInfo*> bank(const std::string& name, std::initializer_list<int64_t> shape) {
        AM_TRY(const TensorInfo* t, take(name, shape));
        if (!kernels::gpu_supports_ids(t->type))
            return make_error("expert bank '{}' has type {}, which has no GPU expert matmul", name,
                              quant_info(t->type)->name);
        return t;
    }

    // Every tensor not bound must belong to an ignored MTP block or the vision projector.
    Status check_all_bound(const Qwen4Config& c) const {
        for (size_t i = 0; i < bound_.size(); ++i) {
            const TensorInfo& t = m_.tensors()[i];
            if (bound_[i] || (m_.has_mmproj() && t.file_index == m_.mmproj_file()))
                continue;
            if (c.has_mtp && block_of(t.name) >= c.n_layer)
                continue;
            return make_error("unknown tensor '{}': not part of the qwen4exp layout this engine loads", t.name);
        }
        return {};
    }

private:
    const GgufModel& m_;
    std::vector<DenseWeight*>& dense_;
    std::vector<bool> bound_;
};

constexpr std::string_view kUnfused = "only the fused form is supported (the unfused layout is a later variant)";

Status bind_hc(Binder& b, HcWeights& w, const Qwen4Config& c, int il, std::string_view mixer) {
    const int64_t hc_dim = int64_t(c.hc_count) * c.n_embd;
    const auto name = [&](std::string_view part) { return std::format("blk.{}.hc_{}_{}.weight", il, mixer, part); };
    AM_CHECK(b.dense(w.norm, name("norm"), Role::F32, {hc_dim}));
    AM_CHECK(b.dense(w.down_inject, name("down_inject"), Role::Matrix, {hc_dim, c.hc_rank + c.hc_count}, kUnfused));
    AM_CHECK(b.dense(w.up, name("up"), Role::Matrix, {c.hc_rank, hc_dim}));
    return {};
}

Status bind_layer(Binder& b, LayerWeights& w, std::vector<MoeLayerDesc>& moe, const Qwen4Config& c, int il,
                  const LayerConfig& lc) {
    const auto name = [&](std::string_view part) { return std::format("blk.{}.{}", il, part); };
    const int64_t n_embd = c.n_embd;
    const int64_t hc_dim = int64_t(c.hc_count) * c.n_embd;
    AM_CHECK(bind_hc(b, w.hc_attn, c, il, "attn"));
    AM_CHECK(bind_hc(b, w.hc_ffn, c, il, "ffn"));

    if (lc.mixer == MixerKind::Gdn) {
        GdnWeights& g = w.gdn;
        const int64_t key_dim = int64_t(c.ssm_n_k_head) * c.ssm_state;
        const int64_t value_dim = c.ssm_inner;
        const int64_t conv_dim = 2 * key_dim + value_dim;
        AM_CHECK(
            b.dense(g.qkv_gate, name("attn_qkv_gate.weight"), Role::Matrix, {n_embd, conv_dim + value_dim}, kUnfused));
        AM_CHECK(
            b.dense(g.beta_alpha, name("ssm_beta_alpha.weight"), Role::Matrix, {n_embd, 2 * c.ssm_n_v_head}, kUnfused));
        AM_CHECK(b.dense(g.conv1d, name("ssm_conv1d.weight"), Role::Conv, {c.ssm_conv_kernel, conv_dim}));
        AM_CHECK(b.dense(g.dt_bias, name("ssm_dt.bias"), Role::F32, {c.ssm_n_v_head}));
        AM_CHECK(b.dense(g.a, name("ssm_a"), Role::F32, {c.ssm_n_v_head}));
        AM_CHECK(b.dense(g.norm, name("ssm_norm.weight"), Role::F32, {c.ssm_state}));
        AM_CHECK(b.dense(g.out, name("ssm_out.weight"), Role::Matrix, {value_dim, n_embd}));
    } else {
        QsaWeights& q = w.qsa;
        const int64_t q_dim = int64_t(c.n_head) * c.head_dim;
        const int64_t kv_dim = int64_t(c.n_head_kv) * c.head_dim;
        AM_CHECK(b.dense(q.q, name("attn_q.weight"), Role::Matrix, {n_embd, 2 * q_dim}));
        AM_CHECK(b.dense(q.k, name("attn_k.weight"), Role::Matrix, {n_embd, kv_dim}));
        AM_CHECK(b.dense(q.v, name("attn_v.weight"), Role::Matrix, {n_embd, kv_dim}));
        AM_CHECK(b.dense(q.out, name("attn_output.weight"), Role::Matrix, {q_dim, n_embd}));
        AM_CHECK(b.dense(q.q_norm, name("attn_q_norm.weight"), Role::F32, {c.head_dim}));
        AM_CHECK(b.dense(q.k_norm, name("attn_k_norm.weight"), Role::F32, {c.head_dim}));
        AM_CHECK(b.dense(q.index_q, name("indexer.q_proj.weight"), Role::Matrix,
                         {n_embd, int64_t(c.index_n_head) * c.index_head_dim}));
        AM_CHECK(b.dense(q.index_k, name("indexer.k_proj.weight"), Role::Matrix, {n_embd, c.index_head_dim}));
        AM_CHECK(b.dense(q.index_q_norm, name("indexer.q_norm.weight"), Role::F32, {c.index_head_dim}));
        AM_CHECK(b.dense(q.index_k_norm, name("indexer.k_norm.weight"), Role::F32, {c.index_head_dim}));
    }

    if (lc.ple) {
        PleWeights& p = w.ple;
        const int64_t emb_dim = int64_t(c.ple_n_heads()) * c.ple_head_dim; // the gathered rows, flattened
        AM_CHECK(b.dense(p.key, name("ple_key.weight"), Role::Matrix, {emb_dim, hc_dim}));
        AM_CHECK(b.dense(p.value, name("ple_value.weight"), Role::Matrix, {emb_dim, n_embd}));
        AM_CHECK(b.dense(p.norm_key, name("ple_norm_key.weight"), Role::F32, {hc_dim}));
        AM_CHECK(b.dense(p.norm_query, name("ple_norm_query.weight"), Role::F32, {hc_dim}));
        AM_CHECK(b.dense(p.norm_conv, name("ple_norm_conv.weight"), Role::F32, {hc_dim}));
        AM_CHECK(b.dense(p.conv1d, name("ple_conv1d.weight"), Role::Conv, {c.ple_conv_kernel, hc_dim}));
    }

    w.is_moe = (lc.ffn == FfnKind::Moe);
    if (w.is_moe) {
        FfnWeights& f = w.ffn;
        // The shared scale is bound (and so uploaded) right after the router: together they are one matmul
        // (router_and_shared_scale), which Qwen4::load checks.
        AM_CHECK(b.dense(f.router, name("ffn_gate_inp.weight"), Role::F32, {n_embd, c.n_expert}));
        AM_CHECK(b.dense(f.shared_scale, name("ffn_gate_inp_shexp.weight"), Role::F32, {n_embd}));
        AM_CHECK(b.dense(f.shared_gate, name("ffn_gate_shexp.weight"), Role::Matrix, {n_embd, c.shared_ffn}));
        AM_CHECK(b.dense(f.shared_up, name("ffn_up_shexp.weight"), Role::Matrix, {n_embd, c.shared_ffn}));
        AM_CHECK(b.dense(f.shared_down, name("ffn_down_shexp.weight"), Role::Matrix, {c.shared_ffn, n_embd}));

        MoeLayerDesc d;
        d.layer = il;
        d.n_expert = c.n_expert;
        d.top_k = c.n_expert_used;
        AM_TRY(d.gate, b.bank(name("ffn_gate_exps.weight"), {n_embd, c.expert_ffn, c.n_expert}));
        AM_TRY(d.up, b.bank(name("ffn_up_exps.weight"), {n_embd, c.expert_ffn, c.n_expert}));
        AM_TRY(d.down, b.bank(name("ffn_down_exps.weight"), {c.expert_ffn, n_embd, c.n_expert}));
        moe.push_back(d);
    } else {
        DenseFfnWeights& df = w.dense_ffn;
        AM_CHECK(b.dense(df.gate, name("ffn_gate.weight"), Role::Matrix, {n_embd, c.dense_ffn}));
        AM_CHECK(b.dense(df.up, name("ffn_up.weight"), Role::Matrix, {n_embd, c.dense_ffn}));
        AM_CHECK(b.dense(df.down, name("ffn_down.weight"), Role::Matrix, {c.dense_ffn, n_embd}));
    }
    return {};
}

} // namespace

Result<std::vector<DenseWeight*>> bind_qwen4_weights(const GgufModel& model, const Qwen4Config& c, Qwen4Weights& w,
                                                     bool load_mtp) {
    std::vector<DenseWeight*> dense;
    Binder b(model, dense);
    const int64_t hc_dim = int64_t(c.hc_count) * c.n_embd;

    GlobalWeights& g = w.global;
    AM_CHECK(b.dense(g.token_embd, "token_embd.weight", Role::Rows, {c.n_embd, c.n_vocab}));
    AM_CHECK(b.dense(g.output, "output.weight", Role::Matrix, {c.n_embd, c.n_vocab},
                     "an LM head tied to the token embeddings is not supported"));
    AM_CHECK(b.dense(g.output_hc_norm, "output_hc_norm.weight", Role::F32, {hc_dim}));
    AM_CHECK(b.dense(g.output_hc_down, "output_hc_down.weight", Role::Matrix, {hc_dim, c.hc_rank}));
    AM_CHECK(b.dense(g.output_hc_up, "output_hc_up.weight", Role::Matrix, {c.hc_rank, hc_dim}));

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
    }

    w.layers.assign(size_t(c.n_layer), {});
    w.moe.clear();
    w.has_mtp = false;
    for (int il = 0; il < c.n_layer; ++il)
        AM_CHECK(bind_layer(b, w.layers[size_t(il)], w.moe, c, il, c.layers[size_t(il)]));

    if (load_mtp && c.has_mtp) {
        const int il = c.n_layer;
        const auto name = [&](std::string_view part) { return std::format("blk.{}.{}", il, part); };
        const LayerConfig mtp_lc = mtp_layer_config(c.n_expert > 0 ? FfnKind::Moe : FfnKind::Dense);
        AM_CHECK(bind_layer(b, w.mtp.layer, w.moe, c, il, mtp_lc));
        AM_CHECK(b.dense(w.mtp.eh_proj, name("nextn.eh_proj.weight"), Role::Matrix, {2 * int64_t(c.n_embd), c.n_embd}));
        AM_CHECK(b.dense(w.mtp.enorm, name("nextn.enorm.weight"), Role::F32, {c.n_embd}));
        AM_CHECK(b.dense(w.mtp.hnorm, name("nextn.hnorm.weight"), Role::F32, {hc_dim}));
        AM_CHECK(b.dense(w.mtp.hc_head_norm, name("nextn.hc_head_norm.weight"), Role::F32, {hc_dim}));
        AM_CHECK(b.dense(w.mtp.hc_head_down, name("nextn.hc_head_down.weight"), Role::Matrix, {hc_dim, c.hc_rank}));
        AM_CHECK(b.dense(w.mtp.hc_head_up, name("nextn.hc_head_up.weight"), Role::Matrix, {c.hc_rank, hc_dim}));
        w.has_mtp = true;
    }

    AM_CHECK(b.check_all_bound(c));
    return dense;
}

} // namespace am
