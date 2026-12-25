#include "model/hy_v4_flash/hy_v4_flash_config.h"

#include "base/log.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <string>
#include <string_view>

namespace am {

namespace {

constexpr size_t kMaxPleHeads = 256;

std::string key(std::string_view name) {
    return std::format("hy_v4_flash.{}", name);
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

Result<float> get_float_or(const GgufModel& m, std::string_view name, double def) {
    const std::string k = key(name);
    if (!m.has(k))
        return float(def);
    AM_TRY(double v, m.f64(k));
    if (!std::isfinite(v))
        return make_error("{} is {}, expected a finite value", k, v);
    return float(v);
}

Result<bool> get_bool_or(const GgufModel& m, std::string_view name, bool def) {
    const std::string k = key(name);
    if (!m.has(k))
        return def;
    return m.boolean(k);
}

const MetaValue* find_meta(const GgufModel& m, std::string_view k) {
    for (const MetaValue& v : m.metadata())
        if (v.key == k)
            return &v;
    return nullptr;
}

// Reads a GGUF integer array into uint64_t without rejecting U64 values > INT64_MAX (e.g. Engram multipliers).
Result<std::vector<uint64_t>> get_u64_array(const GgufModel& m, std::string_view name) {
    const std::string k = key(name);
    const MetaValue* v = find_meta(m, k);
    if (v == nullptr)
        return make_error("missing metadata key '{}'", k);
    if (!v->is_array)
        return make_error("metadata key '{}' is not an array", k);

    std::vector<uint64_t> out(static_cast<size_t>(v->count));
    const std::byte* p = v->raw.data();
    auto load_scalar = [&]<typename T>(size_t i) -> T {
        T val{};
        std::memcpy(&val, p + i * sizeof(T), sizeof(T));
        return val;
    };
    switch (v->type) {
    case GgufType::U8:
        for (size_t i = 0; i < out.size(); ++i)
            out[i] = load_scalar.template operator()<uint8_t>(i);
        return out;
    case GgufType::U16:
        for (size_t i = 0; i < out.size(); ++i)
            out[i] = load_scalar.template operator()<uint16_t>(i);
        return out;
    case GgufType::U32:
        for (size_t i = 0; i < out.size(); ++i)
            out[i] = load_scalar.template operator()<uint32_t>(i);
        return out;
    case GgufType::U64:
        for (size_t i = 0; i < out.size(); ++i)
            out[i] = load_scalar.template operator()<uint64_t>(i);
        return out;
    case GgufType::I8:
    case GgufType::I16:
    case GgufType::I32:
    case GgufType::I64: {
        AM_TRY(std::vector<int64_t> signed_vals, m.ints(k));
        for (size_t i = 0; i < signed_vals.size(); ++i) {
            if (signed_vals[i] < 0)
                return make_error("{}[{}] is {}, expected non-negative", k, i, signed_vals[i]);
            out[i] = uint64_t(signed_vals[i]);
        }
        return out;
    }
    default:
        return make_error("metadata key '{}' is not an integer array", k);
    }
}

Result<std::vector<float>> get_per_layer_floats_or(const GgufModel& m, std::string_view name, int n_layers, float def) {
    const std::string k = key(name);
    const MetaValue* v = find_meta(m, k);
    if (v == nullptr)
        return std::vector<float>(size_t(n_layers), def);
    if (!v->is_array) {
        AM_TRY(double x, m.f64(k));
        if (!std::isfinite(x))
            return make_error("{} is {}, expected a finite value", k, x);
        return std::vector<float>(size_t(n_layers), float(x));
    }
    AM_TRY(std::vector<double> vals, m.floats(k));
    if (vals.size() != size_t(n_layers))
        return make_error("{} has {} entries, expected {}", k, vals.size(), n_layers);
    std::vector<float> out(static_cast<size_t>(n_layers));
    for (size_t i = 0; i < vals.size(); ++i) {
        if (!std::isfinite(vals[i]))
            return make_error("{}[{}] is {}, expected a finite value", k, i, vals[i]);
        out[i] = float(vals[i]);
    }
    return out;
}

Result<std::vector<bool>> get_per_layer_bools_or(const GgufModel& m, std::string_view name, int n_layers, bool def) {
    const std::string k = key(name);
    const MetaValue* v = find_meta(m, k);
    if (v == nullptr)
        return std::vector<bool>(size_t(n_layers), def);
    if (v->type == GgufType::Bool) {
        if (!v->is_array) {
            AM_TRY(bool b, m.boolean(k));
            return std::vector<bool>(size_t(n_layers), b);
        }
        AM_TRY(std::vector<bool> bs, m.bools(k));
        if (bs.size() != size_t(n_layers))
            return make_error("{} has {} entries, expected {}", k, bs.size(), n_layers);
        return bs;
    }
    AM_TRY(std::vector<int64_t> ivs, m.per_layer_ints(k, n_layers));
    std::vector<bool> out(static_cast<size_t>(n_layers));
    for (size_t i = 0; i < ivs.size(); ++i)
        out[i] = ivs[i] != 0;
    return out;
}

Status read_engram(const GgufModel& m, HyV4FlashConfig& c) {
    const std::string layers_key = key("ple.layers");
    if (!m.has(layers_key))
        return {};
    AM_TRY(std::vector<int64_t> e_layers_raw, m.ints(layers_key));
    if (e_layers_raw.empty())
        return {};

    AM_TRY(c.ple_ngram_size, get_int(m, "ple.ngram_size", 2));
    AM_TRY(c.ple_heads_per_ngram, get_int(m, "ple.heads_per_ngram", 1));
    AM_TRY(c.ple_head_dim, get_int(m, "embedding_length_per_layer_input", 1));
    AM_TRY(std::vector<uint64_t> mult, get_u64_array(m, "ple.layer_multipliers"));
    AM_TRY(std::vector<uint64_t> offsets, get_u64_array(m, "ple.head_offsets"));
    AM_TRY(std::vector<uint64_t> primes, get_u64_array(m, "ple.head_vocab_sizes"));
    AM_TRY(uint64_t pad_id, m.u64(key("engram.pad_token_id")));
    AM_TRY(std::vector<int64_t> token_map, m.ints(key("engram.token_map")));

    const size_t n_e = e_layers_raw.size();
    const size_t n_gram = size_t(c.ple_ngram_size);
    const size_t n_cols = n_gram >= 2 ? (n_gram - 1) * size_t(c.ple_heads_per_ngram) : 0;
    if (n_cols == 0 || c.ple_head_dim == 0 || mult.size() != n_e * n_gram || primes.size() != n_e * n_cols ||
        offsets.size() != n_e * n_cols || primes.size() > kMaxPleHeads || pad_id >= token_map.size()) {
        return make_error("hy_v4_flash engram metadata is inconsistent");
    }

    c.engram_layers.resize(n_e);
    for (size_t e = 0; e < n_e; ++e) {
        const int64_t il = e_layers_raw[e];
        if (il < 0 || il >= c.n_layer || (e > 0 && il <= e_layers_raw[e - 1]))
            return make_error("hy_v4_flash engram layer {} is out of range or out of order", il);
        c.engram_layers[e] = int(il);
        c.layers[size_t(il)].engram_index = int(e);
    }

    c.engram_head_offsets.resize(n_e * n_cols);
    c.engram_head_vocab_sizes.resize(n_e * n_cols);
    for (size_t col = 0; col < n_e * n_cols; ++col) {
        if (primes[col] < 2 || offsets[col] > uint64_t(std::numeric_limits<int32_t>::max()) ||
            primes[col] > uint64_t(std::numeric_limits<int32_t>::max()) - offsets[col]) {
            return make_error("hy_v4_flash engram head {}: bucket range out of range", col);
        }
        c.engram_head_offsets[col] = uint32_t(offsets[col]);
        c.engram_head_vocab_sizes[col] = uint32_t(primes[col]);
    }

    c.engram_multipliers = std::move(mult);
    c.engram_pad_id = uint32_t(pad_id);
    c.engram_token_map = std::move(token_map);
    return {};
}

} // namespace

int64_t HyV4FlashConfig::engram_total_rows() const {
    const size_t total_heads = size_t(n_engram_modules()) * size_t(engram_n_heads());
    int64_t n_rows = 0;
    for (size_t c = 0; c < total_heads; ++c)
        n_rows = std::max(n_rows, int64_t(engram_head_offsets[c]) + int64_t(engram_head_vocab_sizes[c]));
    return n_rows;
}

int HyV4FlashConfig::n_sparse_layers() const {
    return int(std::ranges::count(layers, false, &HyV4FlashLayerConfig::is_swa));
}

int HyV4FlashConfig::n_swa_layers() const {
    return int(std::ranges::count(layers, true, &HyV4FlashLayerConfig::is_swa));
}

KvLayout HyV4FlashConfig::kv_layout(int page_tokens, KvType kv_type) const {
    if (page_tokens <= 0)
        fatal("HyV4FlashConfig::kv_layout: page_tokens {} must be positive", page_tokens);
    if (indexer_kpool > 0 && page_tokens % indexer_kpool != 0)
        fatal("HyV4FlashConfig::kv_layout: page_tokens {} is not a multiple of indexer_kpool {}", page_tokens,
              indexer_kpool);

    KvLayout out;
    out.push_back(KvGeometry{
        .groups = {{.n_layers = n_sparse_layers(),
                    .n_kv_heads = 1,
                    .head_dim = kv_head_dim_k(),
                    .v_head_dim = kv_head_dim_v(),
                    .k_only_mla = true,
                    .side_raw_dim = 2 * indexer_head_size,
                    .side_pool_dim = indexer_head_size}},
        .window = 0,
        .page_tokens = page_tokens,
        .kv_type = kv_type,
        .block_tokens = indexer_kpool,
        .sharing = KvSharing::Replicated,
    });
    out.push_back(KvGeometry{
        .groups = {{.n_layers = n_swa_layers(),
                    .n_kv_heads = 1,
                    .head_dim = kv_head_dim_k(),
                    .v_head_dim = kv_head_dim_v(),
                    .k_only_mla = true}},
        .window = window,
        .page_tokens = page_tokens,
        .kv_type = kv_type,
        .block_tokens = 0,
        .sharing = KvSharing::Replicated,
    });
    return out;
}

ModelSpec HyV4FlashConfig::model_spec(int page_tokens, std::vector<MoeLayerDesc> moe_layers, KvType kv_type) const {
    return ModelSpec{
        .arch = "hy_v4_flash",
        .n_vocab = n_vocab,
        .n_ctx_train = n_ctx_train,
        .n_embd = n_embd,
        .page_tokens = page_tokens,
        .kv = kv_layout(page_tokens, kv_type),
        .state = {},
        .max_select_blocks = indexer_kpool > 0 ? indexer_top_k / indexer_kpool : 0,
        .moe_layers = std::move(moe_layers),
        .sampling_defaults = sampling_defaults,
    };
}

Result<HyV4FlashConfig> HyV4FlashConfig::from_gguf(const GgufModel& m) {
    if (m.arch() != "hy_v4_flash")
        return make_error("{}: unsupported architecture '{}': only hy_v4_flash is supported", m.files().front(),
                          m.arch());

    HyV4FlashConfig c;
    AM_TRY(c.n_layer_all, get_int(m, "block_count", 1));
    AM_TRY(const int n_mtp, get_int_or(m, "nextn_predict_layers", 0, 0));
    if (n_mtp >= c.n_layer_all)
        return make_error("{} is {}, which leaves no trunk layers of {} {}", key("nextn_predict_layers"), n_mtp,
                          key("block_count"), c.n_layer_all);
    c.n_layer = c.n_layer_all - n_mtp;

    AM_TRY(c.n_ctx_train, m.i64(key("context_length")));
    if (c.n_ctx_train < 1)
        return make_error("{} is {}, expected a positive value", key("context_length"), c.n_ctx_train);
    AM_TRY(c.n_embd, get_int(m, "embedding_length", 1));
    AM_TRY(c.rms_eps, get_positive_float(m, "attention.layer_norm_rms_epsilon"));
    AM_TRY(c.n_layer_dense_lead, get_int_or(m, "leading_dense_block_count", 0, 0));

    for (const MetaValue& v : m.metadata())
        if (v.key == "tokenizer.ggml.tokens" && v.is_array) {
            if (v.count == 0 || v.count > uint64_t(std::numeric_limits<int>::max()))
                return make_error("metadata key 'tokenizer.ggml.tokens' has an invalid count {}", v.count);
            c.n_vocab = int(v.count);
        }
    if (c.n_vocab == 0)
        return make_error("missing metadata key 'tokenizer.ggml.tokens' (the vocab)");

    // MLA geometry
    AM_TRY(c.q_lora_rank, get_int(m, "attention.q_lora_rank", 1));
    AM_TRY(c.kv_lora_rank, get_int(m, "attention.kv_lora_rank", 1));
    AM_TRY(c.head_dim_k, get_int(m, "attention.key_length_mla", 1));
    AM_TRY(c.head_dim_v, get_int(m, "attention.value_length_mla", 1));
    AM_TRY(c.n_rot, get_int(m, "rope.dimension_count", 2));
    if (c.n_rot % 2 != 0 || c.n_rot >= c.head_dim_k)
        return make_error("{} is {}: must be even and smaller than {} ({})", key("rope.dimension_count"), c.n_rot,
                          key("attention.key_length_mla"), c.head_dim_k);
    AM_TRY(c.rope_freq_base, get_positive_float(m, "rope.freq_base"));
    AM_TRY(c.rope_freq_base_swa, get_positive_float(m, "rope.freq_base_swa"));

    if (m.has(key("rope.dimension_sections"))) {
        AM_TRY(std::vector<int64_t> sec, m.per_layer_ints(key("rope.dimension_sections"), 4));
        int64_t sum = 0;
        for (int i = 0; i < 4; ++i) {
            if (sec[size_t(i)] < 0)
                return make_error("hy_v4_flash: rope sections must sum to n_rot / 2");
            c.rope_sections[size_t(i)] = int(sec[size_t(i)]);
            sum += sec[size_t(i)];
        }
        c.use_mrope = sum > 0;
        if (c.use_mrope && 2 * sum != int64_t(c.n_rot))
            return make_error("hy_v4_flash: rope sections must sum to n_rot / 2");
    }

    // Both layer types must share one MLA geometry.
    AM_TRY(const int head_dim_k_swa, get_int_or(m, "attention.key_length_mla_swa", 0, 0));
    AM_TRY(const int head_dim_v_swa, get_int_or(m, "attention.value_length_mla_swa", 0, 0));
    if ((head_dim_k_swa != 0 && head_dim_k_swa != c.head_dim_k) ||
        (head_dim_v_swa != 0 && head_dim_v_swa != c.head_dim_v)) {
        return make_error("hy_v4_flash: needs one MLA geometry for both layer types, but the sliding-window layers "
                          "declare key/value {}/{} against {}/{}",
                          head_dim_k_swa, head_dim_v_swa, c.head_dim_k, c.head_dim_v);
    }

    // Hyper-connections
    AM_TRY(c.hc_count, get_int(m, "hyper_connection.count", 1));
    AM_TRY(c.hc_eps, get_positive_float(m, "hyper_connection.epsilon"));
    AM_TRY(c.hc_magnitude, get_positive_float(m, "hyper_connection.magnitude"));

    // MoE
    AM_TRY(c.n_expert, get_int(m, "expert_count", 1));
    AM_TRY(c.n_expert_used, get_int(m, "expert_used_count", 1));
    if (c.n_expert_used > c.n_expert)
        return make_error("{} is {}, expected 1 to {} ({})", key("expert_used_count"), c.n_expert_used, c.n_expert,
                          key("expert_count"));
    AM_TRY(c.n_expert_shared, get_int(m, "expert_shared_count", 0));
    AM_TRY(c.expert_weights_scale, get_float_or(m, "expert_weights_scale", 1.0));
    AM_TRY(c.expert_weights_norm, get_bool_or(m, "expert_weights_norm", false));
    AM_TRY(c.expert_gating_func, get_int_or(m, "expert_gating_func", 0, 0));
    AM_TRY(c.n_expert_latent, get_int_or(m, "expert_latent_length", 0, 0));

    // Sliding window pattern (covers trunk or all layers; llama.cpp uses get_arr into is_swa_impl)
    AM_TRY(c.window, get_int(m, "attention.sliding_window", 1));
    AM_TRY(std::vector<bool> swa_pattern, m.bools(key("attention.sliding_window_pattern")));
    if (swa_pattern.size() != size_t(c.n_layer) && swa_pattern.size() != size_t(c.n_layer_all))
        return make_error("{} has {} entries, expected {} or {}", key("attention.sliding_window_pattern"),
                          swa_pattern.size(), c.n_layer, c.n_layer_all);

    // Per-layer head counts, FFN widths, and swiglu clamp
    AM_TRY(std::vector<int64_t> n_head_arr, m.per_layer_ints(key("attention.head_count"), c.n_layer_all));
    AM_TRY(std::vector<int64_t> n_kv_arr, m.per_layer_ints(key("attention.head_count_kv"), c.n_layer_all));
    AM_TRY(std::vector<int64_t> n_ff_arr, m.per_layer_ints(key("feed_forward_length"), c.n_layer_all));
    AM_TRY(std::vector<int64_t> n_ff_exp_arr, m.per_layer_ints(key("expert_feed_forward_length"), c.n_layer_all));
    AM_TRY(std::vector<float> clamp_arr, get_per_layer_floats_or(m, "swiglu_clamp_exp", c.n_layer_all, 0.0f));

    // MLA runs as MQA: one latent row per token.
    for (int il = 0; il < c.n_layer; ++il) {
        if (n_kv_arr[size_t(il)] != 1)
            return make_error("hy_v4_flash: layer {} has n_head_kv {}, expected 1 for MLA", il, n_kv_arr[size_t(il)]);
    }

    // Sparse pooled indexer
    AM_TRY(c.indexer_top_k, get_int(m, "attention.indexer.top_k", 1));
    AM_TRY(c.indexer_n_head, get_int(m, "attention.indexer.head_count", 1));
    AM_TRY(c.indexer_head_size, get_int(m, "attention.indexer.key_length", 1));
    AM_TRY(c.indexer_kpool, get_int(m, "attention.indexer.kpool", 1));
    AM_TRY(c.indexer_kpool_select_tail, get_bool_or(m, "attention.indexer.kpool_select_tail", false));
    AM_TRY(std::vector<bool> indexer_arr, get_per_layer_bools_or(m, "attention.indexer.types", c.n_layer, true));

    bool any_indexer = false;
    for (bool has : indexer_arr)
        any_indexer = any_indexer || has;
    if (!any_indexer)
        return make_error("hy_v4_flash: no layer owns an indexer");
    if (c.indexer_kpool < 2 || c.indexer_top_k % c.indexer_kpool != 0)
        return make_error("hy_v4_flash: indexer top_k {} must be a multiple of the pool size {}", c.indexer_top_k,
                          c.indexer_kpool);
    if (c.indexer_kpool_select_tail && c.indexer_top_k / c.indexer_kpool < 2)
        return make_error("hy_v4_flash: indexer top_k must reserve at least one history group and one tail group");

    c.layers.resize(size_t(c.n_layer));
    int sparse_idx = 0;
    int swa_idx = 0;
    for (int il = 0; il < c.n_layer; ++il) {
        HyV4FlashLayerConfig& lc = c.layers[size_t(il)];
        lc.is_swa = swa_pattern[size_t(il)];
        lc.has_indexer = indexer_arr[size_t(il)];
        AM_TRY(lc.n_head, checked_int(key("attention.head_count"), n_head_arr[size_t(il)], 1));
        AM_TRY(lc.n_ff, checked_int(key("feed_forward_length"), n_ff_arr[size_t(il)], 0));
        AM_TRY(lc.n_ff_exp, checked_int(key("expert_feed_forward_length"), n_ff_exp_arr[size_t(il)], 0));
        if (clamp_arr[size_t(il)] < 0.0f)
            return make_error("{}[{}] is {}, expected >= 0", key("swiglu_clamp_exp"), il, clamp_arr[size_t(il)]);
        lc.swiglu_clamp_exp = clamp_arr[size_t(il)];
        if (lc.has_indexer) {
            if (lc.is_swa)
                return make_error("hy_v4_flash: layer {} is a sliding-window layer and cannot own an indexer", il);
            if (c.n_rot >= c.indexer_head_size)
                return make_error("hy_v4_flash: layer {} indexer key length {} must be larger than the rope "
                                  "dimension {}",
                                  il, c.indexer_head_size, c.n_rot);
        }
        if (lc.is_swa) {
            lc.kv_table = 1;
            lc.kv_layer = swa_idx++;
        } else {
            lc.kv_table = 0;
            lc.kv_layer = sparse_idx++;
        }
    }

    if (swa_idx == 0)
        return make_error("hy_v4_flash: no sliding-window layer, expected a hybrid stack");
    if (sparse_idx == 0)
        return make_error("hy_v4_flash: no sparse layer, expected a hybrid stack");

    AM_CHECK(read_engram(m, c));
    c.sampling_defaults = sampling_defaults_from_gguf(m);
    return c;
}

Status validate_hy_v4_flash_tp_config(const HyV4FlashConfig& c, int tp_size) {
    if (tp_size == 1)
        return {};
    if (tp_size < 1 || tp_size > 2)
        return make_error("hy_v4_flash: tensor parallelism supports tp_size 1 or 2, got {}", tp_size);
    if (c.n_vocab < tp_size)
        return make_error("hy_v4_flash: tensor parallelism (tp_size {}) needs at least {} tokens of vocabulary, got {}",
                          tp_size, tp_size, c.n_vocab);
    for (int il = 0; il < c.n_layer; ++il) {
        const HyV4FlashLayerConfig& lc = c.layers[size_t(il)];
        if (lc.n_head % tp_size != 0)
            return make_error(
                "hy_v4_flash: tensor parallelism (tp_size {}) requires layer {} attention.head_count {} to be "
                "divisible by {}",
                tp_size, il, lc.n_head, tp_size);
        if (il < c.n_layer_dense_lead) {
            if (lc.n_ff % tp_size != 0)
                return make_error(
                    "hy_v4_flash: tensor parallelism (tp_size {}) requires dense layer {} feed_forward_length {} to "
                    "be divisible by {}",
                    tp_size, il, lc.n_ff, tp_size);
        } else {
            if (lc.n_ff_exp % tp_size != 0)
                return make_error(
                    "hy_v4_flash: tensor parallelism (tp_size {}) requires MoE layer {} expert_feed_forward_length {} "
                    "to be divisible by {}",
                    tp_size, il, lc.n_ff_exp, tp_size);
        }
    }
    return {};
}

} // namespace am
