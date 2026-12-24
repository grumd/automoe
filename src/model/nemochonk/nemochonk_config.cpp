#include "model/nemochonk/nemochonk_config.h"

#include "base/log.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <string>
#include <string_view>

namespace am {

namespace {

std::string key(std::string_view name) {
    return std::format("nemochonk.{}", name);
}

Result<int> checked_int(std::string_view k, int64_t v, int64_t min) {
    if (v < min || v > std::numeric_limits<int>::max())
        return make_error("{} is {}, expected at least {}", k, v, min);
    return int(v);
}

Result<int> get_int(const GgufModel& m, std::string_view name, int64_t min) {
    const std::string k = key(name);
    AM_TRY(int64_t v, m.i64(k));
    return checked_int(k, v, min);
}

Result<int> get_int_or(const GgufModel& m, std::string_view name, int64_t def, int64_t min) {
    const std::string k = key(name);
    if (!m.has(k))
        return int(def);
    AM_TRY(int64_t v, m.i64(k));
    return checked_int(k, v, min);
}

Result<float> get_positive_float(const GgufModel& m, std::string_view name) {
    const std::string k = key(name);
    AM_TRY(double v, m.f64(k));
    if (!(v > 0.0) || !std::isfinite(v))
        return make_error("{} is {}, expected a positive finite value", k, v);
    return float(v);
}

// A scalar metadata key holding one value for every block (some converters write it as a per-block array).
Result<int> get_uniform_int(const GgufModel& m, std::string_view name, int n_blocks, int64_t min) {
    const std::string k = key(name);
    AM_TRY(std::vector<int64_t> v, m.per_layer_ints(k, n_blocks));
    if (v.empty())
        return make_error("{} is empty", k);
    if (std::ranges::any_of(v, [&](int64_t x) { return x != v[0]; }))
        return make_error("{} differs between blocks: one value for every block is supported", k);
    return checked_int(k, v[0], min);
}

bool is_supported_gdp_key_dim(int64_t d) {
    return d == 16 || d == 32 || d == 64 || d == 128;
}

bool is_supported_attention_head_dim(int64_t d) {
    return d == 64 || d == 128 || d == 256;
}

} // namespace

int NemochonkConfig::n_gdp_layers() const {
    return int(std::ranges::count(layers, NemochonkMixerKind::Gdp, &NemochonkLayerConfig::mixer));
}

int NemochonkConfig::n_sparse_layers() const {
    return int(std::ranges::count(layers, NemochonkMixerKind::SparseMqa, &NemochonkLayerConfig::mixer));
}

int NemochonkConfig::n_dense_ffn_layers() const {
    return int(std::ranges::count(layers, NemochonkFfnKind::Dense, &NemochonkLayerConfig::ffn));
}

int NemochonkConfig::n_moe_ffn_layers() const {
    return int(std::ranges::count(layers, NemochonkFfnKind::Moe, &NemochonkLayerConfig::ffn));
}

int NemochonkConfig::n_gdp_only_layers() const {
    return int(std::ranges::count_if(layers, [](const NemochonkLayerConfig& l) {
        return l.mixer == NemochonkMixerKind::Gdp && l.ffn == NemochonkFfnKind::None;
    }));
}

KvGeometry NemochonkConfig::kv_geometry(int page_tokens, bool include_mtp, KvType kv_type) const {
    if (page_tokens <= 0)
        fatal("NemochonkConfig::kv_geometry: page_tokens {} must be positive", page_tokens);
    KvGroup grp{.n_kv_heads = n_head_kv, .head_dim = head_dim, .side_dim = index_head_dim, .side_pooled = false};
    for (const NemochonkLayerConfig& l : layers)
        grp.n_layers += l.mixer == NemochonkMixerKind::SparseMqa ? 1 : 0;
    if (include_mtp && has_mtp)
        grp.n_layers += 1;
    return KvGeometry{.groups = {grp},
                      .page_tokens = page_tokens,
                      .kv_type = kv_type,
                      .block_tokens = 1,
                      .sharing = KvSharing::Replicated};
}

StateLayout NemochonkConfig::state_layout() const {
    const int n_gdp = n_gdp_layers();
    const int64_t value_dim = gdp_value_dim();
    const int64_t state_elems = int64_t(ssm_n_v_head) * value_dim * ssm_state;
    const int64_t conv_elems = int64_t(ssm_conv_kernel - 1) * gdp_conv_dim();
    StateLayout s;
    s.regions = {
        StateRegionSpec{.n_layers = n_gdp, .elems_per_layer = state_elems},
        StateRegionSpec{.n_layers = n_gdp, .elems_per_layer = conv_elems},
    };
    return s;
}

size_t NemochonkConfig::state_bytes_per_slot() const {
    const StateLayout s = state_layout();
    size_t elems = 0;
    for (const StateRegionSpec& r : s.regions)
        elems += size_t(r.n_layers) * size_t(r.elems_per_layer);
    return elems * sizeof(float);
}

Result<NemochonkConfig> NemochonkConfig::from_gguf(const GgufModel& m) {
    if (m.arch() != "nemochonk")
        return make_error("{}: unsupported architecture '{}': only nemochonk is supported", m.files().front(),
                          m.arch());
    NemochonkConfig c;

    AM_TRY(const int block_count, get_int(m, "block_count", 1));
    AM_TRY(const int n_mtp_meta, get_int_or(m, "nextn_predict_layers", 0, 0));
    if (n_mtp_meta > 1)
        return make_error("{} is {}: expected 0 or 1 (Nano has at most one MTP block)", key("nextn_predict_layers"),
                          n_mtp_meta);

    // The merged converter's standalone MTP draft carries nextn_predict_layers=1 and block_count includes it.
    // A companion MTP pack merged into the text model keeps the target's metadata (block_count = trunk layers) and
    // adds blk.<block_count>.nextn.* tensors.
    bool has_mtp = n_mtp_meta == 1;
    if (!has_mtp) {
        const std::string pack_prefix = std::format("blk.{}.nextn.", block_count);
        for (const TensorInfo& t : m.tensors())
            if (t.name.starts_with(pack_prefix)) {
                has_mtp = true;
                break;
            }
    }
    const int n_layer = block_count - n_mtp_meta;
    if (n_layer < 1)
        return make_error("{} is {}, which leaves no trunk layers", key("block_count"), block_count);
    c.n_layer = n_layer;
    c.has_mtp = has_mtp;
    c.mtp_block = has_mtp ? n_layer : -1;

    AM_TRY(c.n_ctx_train, m.i64(key("context_length")));
    if (c.n_ctx_train < 1)
        return make_error("{} is {}, expected a positive value", key("context_length"), c.n_ctx_train);
    AM_TRY(c.n_embd, get_int(m, "embedding_length", 1));
    AM_TRY(c.rms_eps, get_positive_float(m, "attention.layer_norm_rms_epsilon"));
    AM_TRY(c.index_norm_eps, get_positive_float(m, "attention.layer_norm_epsilon"));

    // The vocab is the tokenizer's; a separate output vocab is not supported.
    for (const MetaValue& v : m.metadata())
        if (v.key == "tokenizer.ggml.tokens" && v.is_array) {
            if (v.count == 0 || v.count > uint64_t(std::numeric_limits<int>::max()))
                return make_error("metadata key 'tokenizer.ggml.tokens' has an invalid count {}", v.count);
            c.n_vocab = int(v.count);
        }
    if (c.n_vocab == 0)
        return make_error("missing metadata key 'tokenizer.ggml.tokens' (the vocab)");
    if (m.has(key("vocab_size"))) {
        AM_TRY(const int n_vocab_out, get_int(m, "vocab_size", 1));
        if (n_vocab_out != c.n_vocab)
            return make_error("{} is {}, but the tokenizer has {} tokens: a separate output vocab is not supported",
                              key("vocab_size"), n_vocab_out, c.n_vocab);
    }

    AM_TRY(c.n_stream, get_int(m, "hyper_connection.count", 1));
    if (c.n_stream != 3)
        return make_error("{} is {}, expected 3 (Nano's wide residual uses three streams)",
                          key("hyper_connection.count"), c.n_stream);

    // Attention
    AM_TRY(c.n_head, get_uniform_int(m, "attention.head_count", block_count, 1));
    AM_TRY(c.head_dim, get_int(m, "attention.key_length", 1));
    AM_TRY(const int value_length, get_int(m, "attention.value_length", 1));
    if (value_length != c.head_dim)
        return make_error("{} ({}) differs from {} ({}): sparse MQA has one key and value head dim",
                          key("attention.value_length"), value_length, key("attention.key_length"), c.head_dim);
    if (!is_supported_attention_head_dim(c.head_dim))
        return make_error("{} is {}: sparse MQA supports head dims 64, 128 or 256", key("attention.key_length"),
                          c.head_dim);
    AM_TRY(c.index_n_head, get_int(m, "attention.indexer.head_count", 1));
    if (c.index_n_head > 4)
        return make_error("{} is {}: the indexer kernel supports at most 4 heads", key("attention.indexer.head_count"),
                          c.index_n_head);
    AM_TRY(c.index_head_dim, get_int(m, "attention.indexer.key_length", 1));
    AM_TRY(c.index_top_k, get_int(m, "attention.indexer.top_k", 1));

    // GDP (gated DeltaProduct) linear attention
    AM_TRY(c.ssm_conv_kernel, get_int(m, "ssm.conv_kernel", 1));
    if (c.ssm_conv_kernel != 4)
        return make_error("{} is {}, expected the GDP conv width 4", key("ssm.conv_kernel"), c.ssm_conv_kernel);
    AM_TRY(c.ssm_inner, get_int(m, "ssm.inner_size", 1));
    AM_TRY(c.ssm_state, get_int(m, "ssm.state_size", 1));
    if (!is_supported_gdp_key_dim(c.ssm_state))
        return make_error("{} is {}: GDP supports key dims 16, 32, 64 or 128", key("ssm.state_size"), c.ssm_state);
    AM_TRY(c.ssm_n_v_head, get_int(m, "ssm.time_step_rank", 1));
    AM_TRY(c.ssm_n_k_head, get_int(m, "ssm.group_count", 1));
    if (c.ssm_n_k_head > 256)
        return make_error("{} is {}, expected at most 256", key("ssm.group_count"), c.ssm_n_k_head);
    if (c.ssm_n_v_head % c.ssm_n_k_head != 0)
        return make_error("{} ({}) is not a multiple of {} ({})", key("ssm.time_step_rank"), c.ssm_n_v_head,
                          key("ssm.group_count"), c.ssm_n_k_head);
    if (c.ssm_inner % c.ssm_n_v_head != 0)
        return make_error("{} ({}) is not a multiple of {} ({})", key("ssm.inner_size"), c.ssm_inner,
                          key("ssm.time_step_rank"), c.ssm_n_v_head);
    if (m.has(key("ssm.decay_min"))) {
        AM_TRY(double decay_min, m.f64(key("ssm.decay_min")));
        if (!std::isfinite(decay_min))
            return make_error("{} is {}, expected a finite value", key("ssm.decay_min"), decay_min);
        c.gdp_decay_min = float(decay_min);
        // llama.cpp clamps only a negative lower bound; 0 means "no lower bound".
        c.gdp_decay_clamp = decay_min < 0.0;
    }

    // MoE / shared expert configuration
    AM_TRY(c.n_expert, get_int(m, "expert_count", 1));
    AM_TRY(c.n_expert_used, get_int(m, "expert_used_count", 1));
    if (c.n_expert_used > c.n_expert)
        return make_error("{} is {}, expected 1 to {} ({})", key("expert_used_count"), c.n_expert_used, c.n_expert,
                          key("expert_count"));
    AM_TRY(c.n_expert_shared, get_int(m, "expert_shared_count", 0));
    if (c.n_expert_shared != 1)
        return make_error("{} is {}, expected 1 shared expert", key("expert_shared_count"), c.n_expert_shared);
    AM_TRY(c.moe_latent, get_int(m, "moe_latent_size", 1));
    AM_TRY(c.expert_scale, get_positive_float(m, "expert_weights_scale"));
    AM_TRY(c.expert_norm, m.boolean(key("expert_weights_norm")));
    if (!c.expert_norm)
        return make_error("{} is false: normalized sigmoid routing is required", key("expert_weights_norm"));
    AM_TRY(c.expert_gating, get_int(m, "expert_gating_func", 0));
    if (c.expert_gating != 2)
        return make_error("{} is {}, expected 2 (sigmoid)", key("expert_gating_func"), c.expert_gating);
    AM_TRY(const std::string bias_space, m.str(key("router_bias_space")));
    if (bias_space == "score")
        c.router_bias_space = kernels::RouterBiasSpace::Score;
    else if (bias_space == "logit")
        c.router_bias_space = kernels::RouterBiasSpace::Logit;
    else
        return make_error("{} is '{}', expected 'score' or 'logit'", key("router_bias_space"), bias_space);

    // Per-block kinds from the converter's arrays: 0 KV heads is GDP, 1 is sparse MQA; feed_forward_length is the
    // dense width or 0, expert_feed_forward_length is the expert width or 0.
    AM_TRY(std::vector<int64_t> n_kv, m.per_layer_ints(key("attention.head_count_kv"), block_count));
    AM_TRY(std::vector<int64_t> dense_w, m.per_layer_ints(key("feed_forward_length"), block_count));
    AM_TRY(std::vector<int64_t> expert_w, m.per_layer_ints(key("expert_feed_forward_length"), block_count));
    auto derive = [&](int il, NemochonkLayerConfig& out, bool is_mtp) -> Status {
        const int64_t kv = n_kv[size_t(il)];
        if (kv == 0)
            out.mixer = NemochonkMixerKind::Gdp;
        else if (kv == 1) {
            out.mixer = NemochonkMixerKind::SparseMqa;
            c.n_head_kv = 1;
        } else
            return make_error("{} gives block {} {} KV heads, expected 0 (GDP) or 1 (sparse MQA)",
                              key("attention.head_count_kv"), il, kv);
        const int64_t dw = dense_w[size_t(il)];
        const int64_t ew = expert_w[size_t(il)];
        if (dw < 0 || ew < 0)
            return make_error("{} / {} are negative for block {} ({}, {})", key("feed_forward_length"),
                              key("expert_feed_forward_length"), il, dw, ew);
        if (dw > 0 && ew > 0)
            return make_error("block {} has both {} ({}) and {} ({})", il, key("feed_forward_length"), dw,
                              key("expert_feed_forward_length"), ew);
        out.ffn = dw > 0 ? NemochonkFfnKind::Dense : ew > 0 ? NemochonkFfnKind::Moe : NemochonkFfnKind::None;
        if (out.mixer == NemochonkMixerKind::SparseMqa && out.ffn != NemochonkFfnKind::Moe)
            return make_error("block {} is sparse MQA with no expert FFN: {} / {} are {}, {}", il,
                              key("feed_forward_length"), key("expert_feed_forward_length"), dw, ew);
        if (is_mtp && (out.mixer != NemochonkMixerKind::SparseMqa || out.ffn != NemochonkFfnKind::Moe))
            return make_error("MTP block {} must be sparse MQA with a MoE FFN ({}={}, {}={})", il,
                              key("attention.head_count_kv"), kv, key("expert_feed_forward_length"), ew);
        if (dw > 0) {
            AM_TRY(const int width, checked_int(key("feed_forward_length"), dw, 1));
            if (c.dense_ffn == 0)
                c.dense_ffn = width;
            else if (c.dense_ffn != width)
                return make_error(
                    "{} gives block {} dense width {}, another dense layer has {} (one width is supported)",
                    key("feed_forward_length"), il, dw, c.dense_ffn);
        }
        if (ew > 0) {
            AM_TRY(const int width, checked_int(key("expert_feed_forward_length"), ew, 1));
            if (c.expert_ffn == 0)
                c.expert_ffn = width;
            else if (c.expert_ffn != width)
                return make_error(
                    "{} gives block {} expert width {}, another MoE layer has {} (one width is supported)",
                    key("expert_feed_forward_length"), il, ew, c.expert_ffn);
        }
        return {};
    };

    c.layers.assign(size_t(n_layer), {});
    for (int il = 0; il < n_layer; ++il)
        AM_CHECK(derive(il, c.layers[size_t(il)], /*is_mtp=*/false));
    if (has_mtp) {
        if (n_mtp_meta == 1)
            AM_CHECK(derive(n_layer, c.mtp_layer, /*is_mtp=*/true));
        else { // companion pack: the MTP layer is one sparse MQA + MoE block after the trunk
            c.mtp_layer = {.mixer = NemochonkMixerKind::SparseMqa, .ffn = NemochonkFfnKind::Moe};
            c.n_head_kv = 1;
        }
    }

    if (c.n_sparse_layers() == 0)
        return make_error("{} gives every block 0 KV heads: a NemoChonk model needs at least one sparse-MQA block",
                          key("attention.head_count_kv"));
    // MTP is a sparse MQA + MoE block too; validate its metadata even when the companion path fixed its kind.
    if (has_mtp && c.expert_ffn == 0)
        return make_error("{} is 0 but the MTP block needs an expert FFN width", key("expert_feed_forward_length"));
    return c;
}

bool has_target_layout(const GgufModel& model) {
    return model.tensor("blk.0.attn_norm.weight") != nullptr && model.tensor("output_norm.weight") != nullptr;
}

Status validate_nemochonk_mtp_config(const NemochonkConfig& target, const NemochonkConfig& draft) {
    if (!draft.has_mtp)
        return make_error("--draft-model: the draft GGUF has no MTP block (nextn_predict_layers is 0)");
    if (draft.n_layer != target.n_layer)
        return make_error("--draft-model: the draft has {} trunk layers, the target has {}", draft.n_layer,
                          target.n_layer);
    const auto mismatch = [&](const char* what, auto a, auto b) -> Status {
        if (a == b)
            return {};
        return make_error("--draft-model: the draft's {} ({}) differs from the target's ({})", what, a, b);
    };
    AM_CHECK(mismatch("embedding length", draft.n_embd, target.n_embd));
    AM_CHECK(mismatch("vocabulary", draft.n_vocab, target.n_vocab));
    AM_CHECK(mismatch("context length", draft.n_ctx_train, target.n_ctx_train));
    AM_CHECK(mismatch("RMS epsilon", draft.rms_eps, target.rms_eps));
    AM_CHECK(mismatch("indexer LayerNorm epsilon", draft.index_norm_eps, target.index_norm_eps));
    AM_CHECK(mismatch("residual stream count", draft.n_stream, target.n_stream));
    AM_CHECK(mismatch("attention head count", draft.n_head, target.n_head));
    AM_CHECK(mismatch("attention KV head count", draft.n_head_kv, target.n_head_kv));
    AM_CHECK(mismatch("attention head dim", draft.head_dim, target.head_dim));
    AM_CHECK(mismatch("indexer head count", draft.index_n_head, target.index_n_head));
    AM_CHECK(mismatch("indexer head dim", draft.index_head_dim, target.index_head_dim));
    AM_CHECK(mismatch("indexer top-k", draft.index_top_k, target.index_top_k));
    AM_CHECK(mismatch("GDP conv width", draft.ssm_conv_kernel, target.ssm_conv_kernel));
    AM_CHECK(mismatch("GDP inner size", draft.ssm_inner, target.ssm_inner));
    AM_CHECK(mismatch("GDP state size", draft.ssm_state, target.ssm_state));
    AM_CHECK(mismatch("GDP time-step rank", draft.ssm_n_v_head, target.ssm_n_v_head));
    AM_CHECK(mismatch("GDP group count", draft.ssm_n_k_head, target.ssm_n_k_head));
    AM_CHECK(mismatch("expert count", draft.n_expert, target.n_expert));
    AM_CHECK(mismatch("expert used count", draft.n_expert_used, target.n_expert_used));
    AM_CHECK(mismatch("expert shared count", draft.n_expert_shared, target.n_expert_shared));
    AM_CHECK(mismatch("dense FFN width", draft.dense_ffn, target.dense_ffn));
    AM_CHECK(mismatch("expert FFN width", draft.expert_ffn, target.expert_ffn));
    AM_CHECK(mismatch("MoE latent size", draft.moe_latent, target.moe_latent));
    AM_CHECK(mismatch("expert scale", draft.expert_scale, target.expert_scale));
    const auto bias_name = [](kernels::RouterBiasSpace space) {
        return space == kernels::RouterBiasSpace::Score ? "score" : "logit";
    };
    AM_CHECK(mismatch("router bias space", bias_name(draft.router_bias_space), bias_name(target.router_bias_space)));
    return {};
}

Status validate_nemochonk_tp_config(const NemochonkConfig& c, int tp_size) {
    if (tp_size == 1)
        return {};
    if (tp_size < 1 || tp_size > 2)
        return make_error("nemochonk: tensor parallelism supports tp_size 1 or 2, got {}", tp_size);
    const auto divisible = [&](const char* what, int64_t value) -> Status {
        if (value % tp_size != 0)
            return make_error("nemochonk: tensor parallelism (tp_size {}) requires {} {} to be divisible by {}",
                              tp_size, what, value, tp_size);
        return {};
    };
    AM_CHECK(divisible("attention.head_count", c.n_head));
    AM_CHECK(divisible("ssm.group_count", c.ssm_n_k_head));
    AM_CHECK(divisible("ssm.time_step_rank", c.ssm_n_v_head));
    AM_CHECK(divisible("ssm.inner_size", c.ssm_inner));
    if (c.dense_ffn > 0)
        AM_CHECK(divisible("feed_forward_length", c.dense_ffn));
    if (c.expert_ffn > 0)
        AM_CHECK(divisible("expert_feed_forward_length", c.expert_ffn));
    if (c.n_vocab < tp_size)
        return make_error("nemochonk: tensor parallelism (tp_size {}) needs at least {} tokens of vocabulary, got {}",
                          tp_size, tp_size, c.n_vocab);
    return {};
}

} // namespace am
