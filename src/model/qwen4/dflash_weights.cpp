#include "model/qwen4/dflash_weights.h"

#include "base/log.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <format>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>

namespace am {

namespace {

std::string shape_str(std::span<const int64_t> ne) {
    std::string s = "[";
    for (size_t i = 0; i < ne.size(); ++i)
        s += std::format("{}{}", i ? ", " : "", ne[i]);
    return s + "]";
}

// The matmul types the two published draft files use (Q8_0, and Q4_K_M's Q4_K with its Q6_K outliers).
bool is_matrix(QuantType t) {
    return t == QuantType::Q8_0 || t == QuantType::Q4_K || t == QuantType::Q6_K;
}

class Binder {
public:
    Binder(const GgufModel& m) : m_(m), bound_(m.tensors().size(), false) {}

    // Looks up `name`, checks its shape and marks it bound.
    Result<const TensorInfo*> take(const std::string& name, std::initializer_list<int64_t> shape) {
        const TensorInfo* t = m_.tensor(name);
        if (t == nullptr)
            return make_error("missing tensor '{}'", name);
        const size_t i = size_t(t - m_.tensors().data());
        if (bound_[i])
            return make_error("tensor '{}' is bound to two roles", name);
        bound_[i] = true;
        std::array<int64_t, 4> want{1, 1, 1, 1};
        std::ranges::copy(shape, want.begin());
        if (t->ne != want)
            return make_error("tensor '{}' has shape {}, expected {}", name,
                              shape_str(std::span(t->ne).first(size_t(t->n_dims))),
                              shape_str(std::span(want).first(shape.size())));
        return t;
    }

    // Binds a dense tensor to `w`. `matrix` selects the matmul or the F32 role.
    Status dense(DenseWeight& w, const std::string& name, bool matrix, std::initializer_list<int64_t> shape) {
        AM_TRY(w.tensor, take(name, shape));
        const QuantType type = w.tensor->type;
        if (matrix && !is_matrix(type))
            return make_error("tensor '{}' has type {}, expected Q8_0, Q4_K or Q6_K", name, quant_info(type)->name);
        if (!matrix && type != QuantType::F32)
            return make_error("tensor '{}' has type {}, expected F32", name, quant_info(type)->name);
        return {};
    }

    // Every tensor must be one of the 81 bound roles. A draft claiming its own embeddings, LM head or d2t map is
    // rejected by name: it has to use the target's.
    Status check_all_bound() const {
        for (size_t i = 0; i < bound_.size(); ++i) {
            const TensorInfo& t = m_.tensors()[i];
            if (bound_[i])
                continue;
            if (t.name == "token_embd.weight" || t.name == "output.weight" || t.name == "d2t")
                return make_error(
                    "tensor '{}' is not allowed: the DFlash2 draft uses the target's token_embd and output", t.name);
            return make_error("unknown tensor '{}': not part of the DFlash2 draft layout", t.name);
        }
        return {};
    }

private:
    const GgufModel& m_;
    std::vector<bool> bound_;
};

} // namespace

Result<DflashWeights> bind_dflash_weights(const GgufModel& model, const DflashConfig& c) {
    Binder b(model);
    DflashWeights w;

    const int64_t n_embd = c.n_embd;
    const int64_t q_dim = c.q_dim();
    const int64_t kv_dim = c.kv_dim();
    const int64_t conv_proj = c.conv_proj_dim();

    AM_CHECK(b.dense(w.fc, "fc.weight", /*matrix=*/true, {c.tap_dim(), n_embd}));
    AM_CHECK(b.dense(w.enc_output_norm, "enc.output_norm.weight", /*matrix=*/false, {n_embd}));
    AM_CHECK(b.dense(w.output_norm, "output_norm.weight", /*matrix=*/false, {n_embd}));
    AM_CHECK(b.dense(w.selector_hidden, "selector_hidden.weight", /*matrix=*/true, {n_embd, c.selector_rank}));
    AM_CHECK(
        b.dense(w.selector_predecessor, "selector_predecessor.weight", /*matrix=*/true, {c.selector_rank, c.n_vocab}));
    AM_CHECK(b.dense(w.selector_successor, "selector_successor.weight", /*matrix=*/true, {c.selector_rank, c.n_vocab}));

    w.layers.assign(size_t(c.n_layer), {});
    for (int il = 0; il < c.n_layer; ++il) {
        DflashLayerWeights& l = w.layers[size_t(il)];
        const auto name = [&](std::string_view part) { return std::format("blk.{}.{}", il, part); };
        AM_CHECK(b.dense(l.attn_norm, name("attn_norm.weight"), /*matrix=*/false, {n_embd}));
        AM_CHECK(b.dense(l.attn_q, name("attn_q.weight"), /*matrix=*/true, {n_embd, q_dim}));
        AM_CHECK(b.dense(l.attn_k, name("attn_k.weight"), /*matrix=*/true, {n_embd, kv_dim}));
        AM_CHECK(b.dense(l.attn_v, name("attn_v.weight"), /*matrix=*/true, {n_embd, kv_dim}));
        AM_CHECK(b.dense(l.attn_q_norm, name("attn_q_norm.weight"), /*matrix=*/false, {c.head_dim}));
        AM_CHECK(b.dense(l.attn_k_norm, name("attn_k_norm.weight"), /*matrix=*/false, {c.head_dim}));
        AM_CHECK(b.dense(l.attn_output, name("attn_output.weight"), /*matrix=*/true, {q_dim, n_embd}));
        AM_CHECK(b.dense(l.attn_conv_base, name("attn_conv_base"), /*matrix=*/false, {n_embd, c.conv_kernel, 2}));
        AM_CHECK(b.dense(l.attn_conv_proj, name("attn_conv_proj.weight"), /*matrix=*/true, {n_embd, conv_proj}));
        AM_CHECK(b.dense(l.ffn_norm, name("ffn_norm.weight"), /*matrix=*/false, {n_embd}));
        AM_CHECK(b.dense(l.ffn_gate, name("ffn_gate.weight"), /*matrix=*/true, {n_embd, c.n_ff}));
        AM_CHECK(b.dense(l.ffn_up, name("ffn_up.weight"), /*matrix=*/true, {n_embd, c.n_ff}));
        AM_CHECK(b.dense(l.ffn_down, name("ffn_down.weight"), /*matrix=*/true, {c.n_ff, n_embd}));
        AM_CHECK(b.dense(l.ffn_conv_base, name("ffn_conv_base"), /*matrix=*/false, {n_embd, c.conv_kernel, 2}));
        AM_CHECK(b.dense(l.ffn_conv_proj, name("ffn_conv_proj.weight"), /*matrix=*/true, {n_embd, conv_proj}));
    }

    AM_CHECK(b.check_all_bound());
    return w;
}

Result<DflashDraft> DflashDraft::load(const GgufModel& model) {
    AM_TRY(DflashConfig config, DflashConfig::from_gguf(model));
    AM_TRY(DflashWeights weights, bind_dflash_weights(model, config));
    uint64_t bytes = 0;
    for (const TensorInfo& t : model.tensors())
        bytes += t.bytes;
    log_info("dflash: {} tensors, {:.1f} MiB, {} blocks, {} taps, {} vocab, mask {}", model.tensors().size(),
             double(bytes) / (1024.0 * 1024.0), config.n_layer, config.target_layers.size(), config.n_vocab,
             config.mask_token);
    DflashDraft draft;
    draft.config_ = std::move(config);
    draft.weights_ = std::move(weights);
    draft.n_tensor_ = int(model.tensors().size());
    draft.weight_bytes_ = bytes;
    return draft;
}

} // namespace am
