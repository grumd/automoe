#include "model/qwen4/qwen4_config.h"

#include "base/log.h"

#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <string>
#include <string_view>

namespace am {

namespace {

std::string key(std::string_view name) {
    return std::format("qwen4exp.{}", name);
}

Result<int> checked_int(std::string_view k, int64_t v, int64_t min) {
    if (v < min || v > std::numeric_limits<int>::max())
        return make_error("{} is {}, expected at least {}", k, v, min);
    return int(v);
}

// A required integer key of at least `min`.
Result<int> get_int(const GgufModel& m, std::string_view name, int64_t min) {
    const std::string k = key(name);
    AM_TRY(int64_t v, m.i64(k));
    return checked_int(k, v, min);
}

// An optional integer key: `def` when absent.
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
    if (!(v > 0) || !std::isfinite(v))
        return make_error("{} is {}, expected a positive value", k, v);
    return float(v);
}

Result<float> get_positive_float_or(const GgufModel& m, std::string_view name, float def) {
    if (!m.has(key(name)))
        return def;
    return get_positive_float(m, name);
}

// Keys the engine doesn't implement: absent, or set to the value that means "off".
Status check_defaults(const GgufModel& m) {
    if (m.has(key("attention.causal"))) {
        AM_TRY(bool causal, m.boolean(key("attention.causal")));
        if (!causal)
            return make_error("{} is false: only causal attention is supported", key("attention.causal"));
    }
    if (m.has(key("rope.section_order"))) {
        AM_TRY(std::string order, m.str(key("rope.section_order")));
        // Both orders give text tokens the same position in every section, so text needs no field for it.
        if (order != "tyxz" && order != "zyxt")
            return make_error("{} is '{}', expected tyxz or zyxt", key("rope.section_order"), order);
    }
    for (std::string_view name : {"expert_group_count", "expert_group_used_count"}) {
        AM_TRY(int v, get_int_or(m, name, 0, 0));
        if (v != 0)
            return make_error("{} is {}: grouped expert routing is not supported", key(name), v);
    }
    // embedding_length_out is not read: qwen4exp sets it to hc_count x n_embd (the MTP input).
    return {};
}

// Linear and YaRN RoPE scaling metadata (matches llama.cpp's load_hparams + llama_context init).
Status read_rope_scaling(const GgufModel& m, Qwen4Config& c) {
    std::string type = "linear";
    if (m.has(key("rope.scaling.type"))) {
        AM_TRY(type, m.str(key("rope.scaling.type")));
        if (type != "none" && type != "linear" && type != "yarn")
            return make_error("{} is '{}': only none, linear, and yarn RoPE scaling are supported",
                              key("rope.scaling.type"), type);
    }

    float freq_scale = 1.0f;
    const std::string_view factor_key =
        m.has(key("rope.scaling.factor")) ? "rope.scaling.factor" : "rope.scale_linear";
    if (m.has(key(factor_key))) {
        AM_TRY(double f, m.f64(key(factor_key)));
        if (f < 0.0 || !std::isfinite(f))
            return make_error("{} is {}, expected a non-negative finite value", key(factor_key), f);
        if (f > 0.0)
            freq_scale = 1.0f / float(f);
    }
    if (type == "none")
        freq_scale = 1.0f;

    AM_TRY(const int orig_ctx, get_int_or(m, "rope.scaling.original_context_length", c.n_ctx_train, 1));
    AM_TRY(const float rope_attn_factor, get_positive_float_or(m, "rope.scaling.attn_factor", 1.0f));
    AM_TRY(const float yarn_attn_factor, get_positive_float_or(m, "rope.scaling.yarn_attn_factor", 1.0f));
    AM_TRY(const float beta_fast, get_positive_float_or(m, "rope.scaling.yarn_beta_fast", 32.0f));
    AM_TRY(const float beta_slow, get_positive_float_or(m, "rope.scaling.yarn_beta_slow", 1.0f));

    float ext_factor = -1.0f;
    if (m.has(key("rope.scaling.yarn_ext_factor"))) {
        AM_TRY(double ef, m.f64(key("rope.scaling.yarn_ext_factor")));
        if (!std::isfinite(ef))
            return make_error("{} is {}, expected a finite value", key("rope.scaling.yarn_ext_factor"), ef);
        ext_factor = float(ef);
    }
    if (ext_factor < 0.0f)
        ext_factor = (type == "yarn") ? 1.0f : 0.0f;

    float attn_factor = yarn_attn_factor;
    if (ext_factor != 0.0f) {
        const float factor = 1.0f / freq_scale;
        const float mscale = factor <= 1.0f ? 1.0f : (0.1f * std::log(factor) + 1.0f);
        // ggml's rope_yarn multiplies by (1 + 0.1 * log(factor)) when ext_factor != 0, so cancel it here.
        attn_factor = mscale / (1.0f + 0.1f * std::log(factor));
    }
    attn_factor *= rope_attn_factor;

    c.rope_yarn = kernels::RopeYarn{
        .freq_scale = freq_scale,
        .ext_factor = ext_factor,
        .attn_factor = attn_factor,
        .beta_fast = beta_fast,
        .beta_slow = beta_slow,
        .n_ctx_orig = orig_ctx,
    };
    return {};
}

Status read_ple(const GgufModel& m, Qwen4Config& c) {
    if (!m.has(key("ple.layers")))
        return {};
    AM_TRY(std::vector<int64_t> ple_layers, m.ints(key("ple.layers")));
    if (ple_layers.empty())
        return {};
    // One set of hash constants, as in llama.cpp.
    if (ple_layers.size() != 1)
        return make_error("{} lists {} layers, but only one PLE layer is supported", key("ple.layers"),
                          ple_layers.size());
    const int64_t il = ple_layers[0];
    if (il < 0 || il >= c.n_layer)
        return make_error("{} names layer {}, outside the trunk's {} layers", key("ple.layers"), il, c.n_layer);
    // The PLE conv history lives in the recurrent state next to a GDN layer's.
    if (c.layers[size_t(il)].mixer != MixerKind::Gdn)
        return make_error("{} names layer {}, which is not a GDN layer", key("ple.layers"), il);
    c.layers[size_t(il)].ple = true;

    AM_TRY(c.ple_ngram, get_int(m, "ple.ngram_size", 2));
    AM_TRY(c.ple_heads_per_ngram, get_int(m, "ple.heads_per_ngram", 1));
    AM_TRY(c.ple_conv_kernel, get_int(m, "ple.conv_kernel", 1));
    AM_TRY(c.ple_head_dim, get_int(m, "embedding_length_per_layer_input", 1));
    AM_TRY(uint64_t eos, m.u64(key("ple.eos_token_id")));
    if (eos > std::numeric_limits<uint32_t>::max())
        return make_error("{} is {}, not a token id", key("ple.eos_token_id"), eos);
    c.ple_eos_token = uint32_t(eos);
    c.ple_image_token = c.ple_eos_token;
    if (m.has(key("ple.image_token_id"))) {
        AM_TRY(uint64_t image, m.u64(key("ple.image_token_id")));
        if (image > std::numeric_limits<uint32_t>::max())
            return make_error("{} is {}, not a token id", key("ple.image_token_id"), image);
        if (image != 0)
            c.ple_image_token = uint32_t(image);
    }

    AM_TRY(std::vector<int64_t> multipliers, m.ints(key("ple.layer_multipliers")));
    if (multipliers.size() != size_t(c.ple_ngram))
        return make_error("{} has {} entries, expected one per n-gram position ({})", key("ple.layer_multipliers"),
                          multipliers.size(), c.ple_ngram);
    for (int64_t v : multipliers)
        c.ple_multipliers.push_back(uint64_t(v));

    AM_TRY(std::vector<int64_t> offsets, m.ints(key("ple.head_offsets")));
    AM_TRY(std::vector<int64_t> vocab, m.ints(key("ple.head_vocab_sizes")));
    const size_t n_heads = size_t(c.ple_n_heads());
    if (offsets.size() != n_heads || vocab.size() != n_heads)
        return make_error("{} and {} have {} and {} entries, expected one per PLE head ({})", key("ple.head_offsets"),
                          key("ple.head_vocab_sizes"), offsets.size(), vocab.size(), n_heads);
    for (size_t h = 0; h < n_heads; ++h) {
        // The gather indexes rows with int32, as in llama.cpp.
        if (vocab[h] <= 0 || offsets[h] < 0 || offsets[h] + vocab[h] > std::numeric_limits<int32_t>::max())
            return make_error("PLE head {} covers rows [{}, {} + {}), which do not fit an int32 row index ({}, {})", h,
                              offsets[h], offsets[h], vocab[h], key("ple.head_offsets"), key("ple.head_vocab_sizes"));
        c.ple_head_offsets.push_back(uint32_t(offsets[h]));
        c.ple_head_vocab.push_back(uint32_t(vocab[h]));
    }
    return {};
}

} // namespace

Result<Qwen4Config> Qwen4Config::from_gguf(const GgufModel& m) {
    if (m.arch() != "qwen4exp")
        return make_error("{}: unsupported architecture '{}': only qwen4exp is supported", m.files().front(), m.arch());
    AM_CHECK(check_defaults(m));
    Qwen4Config c;

    AM_TRY(const int n_block, get_int(m, "block_count", 1));
    AM_TRY(const int n_mtp, get_int_or(m, "nextn_predict_layers", 0, 0));
    if (n_mtp >= n_block)
        return make_error("{} is {}, which leaves no trunk layers of {} {}", key("nextn_predict_layers"), n_mtp,
                          key("block_count"), n_block);
    c.n_layer = n_block - n_mtp;
    c.has_mtp = n_mtp > 0;

    AM_TRY(c.n_ctx_train, get_int(m, "context_length", 1));
    AM_TRY(c.n_embd, get_int(m, "embedding_length", 1));
    AM_TRY(c.rms_eps, get_positive_float(m, "attention.layer_norm_rms_epsilon"));

    // The vocab is the tokenizer's; an LM head of another size is not supported.
    for (const MetaValue& v : m.metadata())
        if (v.key == "tokenizer.ggml.tokens" && v.is_array)
            c.n_vocab = int(v.count);
    if (c.n_vocab == 0)
        return make_error("missing metadata key 'tokenizer.ggml.tokens' (the vocab)");
    AM_TRY(const int n_vocab_out, get_int_or(m, "vocab_size_out", c.n_vocab, 1));
    if (n_vocab_out != c.n_vocab)
        return make_error("{} is {}, but the tokenizer has {} tokens: a separate output vocab is not supported",
                          key("vocab_size_out"), n_vocab_out, c.n_vocab);

    AM_TRY(c.hc_count, get_int(m, "hyper_connection.count", 2));
    AM_TRY(c.hc_rank, get_int(m, "hyper_connection.low_rank", 1));

    AM_TRY(c.n_head, get_int(m, "attention.head_count", 1));
    AM_TRY(c.n_head_kv, get_int(m, "attention.head_count_kv", 1));
    if (c.n_head % c.n_head_kv != 0)
        return make_error("{} ({}) is not a multiple of {} ({})", key("attention.head_count"), c.n_head,
                          key("attention.head_count_kv"), c.n_head_kv);
    AM_TRY(c.head_dim, get_int(m, "attention.key_length", 1));
    AM_TRY(const int value_length, get_int(m, "attention.value_length", 1));
    if (value_length != c.head_dim)
        return make_error("{} ({}) differs from {} ({}): QSA needs one head dim", key("attention.value_length"),
                          value_length, key("attention.key_length"), c.head_dim);
    AM_TRY(c.rope_base, get_positive_float(m, "rope.freq_base"));
    AM_TRY(c.rope_dims, get_int(m, "rope.dimension_count", 2));
    AM_CHECK(read_rope_scaling(m, c));
    AM_TRY(std::vector<int64_t> sections, m.ints(key("rope.dimension_sections")));
    if (sections.size() != c.rope_sections.size())
        return make_error("{} has {} entries, expected {}", key("rope.dimension_sections"), sections.size(),
                          c.rope_sections.size());
    int64_t section_pairs = 0;
    for (size_t i = 0; i < sections.size(); ++i) {
        AM_TRY(c.rope_sections[i], checked_int(key("rope.dimension_sections"), sections[i], 0));
        section_pairs += sections[i];
    }

    AM_TRY(c.index_n_head, get_int(m, "attention.indexer.head_count", 1));
    AM_TRY(c.index_head_dim, get_int(m, "attention.indexer.key_length", 1));
    AM_TRY(c.index_top_k, get_int(m, "attention.indexer.top_k", 1));
    if (c.rope_dims % 2 != 0 || c.rope_dims > c.head_dim || c.rope_dims > c.index_head_dim ||
        2 * section_pairs != c.rope_dims)
        return make_error("{} is {}: it must be even, at most the QSA and indexer head dims ({}, {}) and twice the "
                          "sum of {} ({})",
                          key("rope.dimension_count"), c.rope_dims, c.head_dim, c.index_head_dim,
                          key("rope.dimension_sections"), section_pairs);

    AM_TRY(c.ssm_conv_kernel, get_int(m, "ssm.conv_kernel", 1));
    AM_TRY(c.ssm_inner, get_int(m, "ssm.inner_size", 1));
    AM_TRY(c.ssm_state, get_int(m, "ssm.state_size", 1));
    AM_TRY(c.ssm_n_v_head, get_int(m, "ssm.time_step_rank", 1));
    AM_TRY(c.ssm_n_k_head, get_int(m, "ssm.group_count", 1));
    if (c.ssm_n_v_head % c.ssm_n_k_head != 0)
        return make_error("{} ({}) is not a multiple of {} ({})", key("ssm.time_step_rank"), c.ssm_n_v_head,
                          key("ssm.group_count"), c.ssm_n_k_head);
    if (int64_t(c.ssm_inner) != int64_t(c.ssm_n_v_head) * c.ssm_state)
        return make_error("{} is {}, expected {} x {} = {}", key("ssm.inner_size"), c.ssm_inner,
                          key("ssm.time_step_rank"), key("ssm.state_size"), int64_t(c.ssm_n_v_head) * c.ssm_state);

    AM_TRY(c.n_expert, get_int_or(m, "expert_count", 0, 0));
    AM_TRY(c.n_expert_used, get_int_or(m, "expert_used_count", 0, 0));
    AM_TRY(c.dense_ffn, get_int_or(m, "feed_forward_length", 0, 0));
    if (c.n_expert > 0) {
        if (c.n_expert_used < 1 || c.n_expert_used > c.n_expert)
            return make_error("{} is {}, expected 1 to {} ({})", key("expert_used_count"), c.n_expert_used,
                              key("expert_count"), c.n_expert);
        AM_TRY(c.expert_ffn, get_int(m, "expert_feed_forward_length", 1));
        AM_TRY(c.shared_ffn, get_int(m, "expert_shared_feed_forward_length", 1));
    } else {
        if (c.n_expert_used != 0)
            return make_error("{} is {}, but {} is 0", key("expert_used_count"), c.n_expert_used, key("expert_count"));
        if (c.dense_ffn == 0)
            return make_error("{} is missing or 0, and a dense FFN needs it", key("feed_forward_length"));
    }

    // Layer kinds over every block (MTP blocks included), as llama.cpp reads them.
    std::vector<bool> recurrent(size_t(n_block), false);
    if (m.has(key("attention.recurrent_layers"))) {
        AM_TRY(recurrent, m.bools(key("attention.recurrent_layers")));
        if (recurrent.size() != size_t(n_block))
            return make_error("{} has {} entries, expected one per block ({})", key("attention.recurrent_layers"),
                              recurrent.size(), n_block);
    } else {
        AM_TRY(const int interval, get_int_or(m, "full_attention_interval", 4, 1));
        for (int i = 0; i < c.n_layer; ++i)
            recurrent[size_t(i)] = (i + 1) % interval != 0;
    }
    for (int i = 0; i < c.n_layer; ++i)
        c.layers.push_back({recurrent[size_t(i)] ? MixerKind::Gdn : MixerKind::Qsa,
                            c.n_expert > 0 ? FfnKind::Moe : FfnKind::Dense, false});

    AM_TRY(std::vector<int64_t> ratios, m.per_layer_ints(key("attention.compress_ratios"), n_block));
    for (int64_t r : ratios) {
        if (r == 0)
            continue;
        if (c.index_compress_ratio != 0 && r != c.index_compress_ratio)
            return make_error("{} holds {} and {}: QSA layers must share one ratio", key("attention.compress_ratios"),
                              c.index_compress_ratio, r);
        AM_TRY(c.index_compress_ratio, checked_int(key("attention.compress_ratios"), r, 2));
    }
    if (c.index_compress_ratio != 0 && c.index_top_k % c.index_compress_ratio != 0)
        return make_error("{} ({}) is not a multiple of the compress ratio {} ({})", key("attention.indexer.top_k"),
                          c.index_top_k, c.index_compress_ratio, key("attention.compress_ratios"));
    for (int i = 0; i < c.n_layer; ++i)
        if (c.layers[size_t(i)].mixer == MixerKind::Qsa && ratios[size_t(i)] == 0)
            return make_error("{} is 0 for QSA layer {}", key("attention.compress_ratios"), i);

    AM_CHECK(read_ple(m, c));
    return c;
}

KvGeometry Qwen4Config::kv_geometry(int page_tokens, bool include_mtp, KvType kv_type) const {
    if (page_tokens <= 0 || (index_compress_ratio > 0 && page_tokens % index_compress_ratio != 0))
        fatal("kv_geometry: page_tokens {} is not a positive multiple of the compress ratio {}", page_tokens,
              index_compress_ratio);
    // One group: every QSA layer (and the MTP head's) shares a shape; the indexer keys are the side rows.
    KvGroup grp{
        .n_kv_heads = n_head_kv, .head_dim = head_dim, .side_raw_dim = index_head_dim, .side_pool_dim = index_head_dim};
    for (const LayerConfig& l : layers)
        grp.n_layers += l.mixer == MixerKind::Qsa ? 1 : 0;
    if (include_mtp && has_mtp)
        grp.n_layers += 1;
    return KvGeometry{
        .groups = {grp}, .page_tokens = page_tokens, .kv_type = kv_type, .block_tokens = index_compress_ratio};
}

StateLayout Qwen4Config::state_layout() const {
    int n_gdn_layers = 0;
    int n_ple_layers = 0;
    for (const LayerConfig& l : layers) {
        n_gdn_layers += l.mixer == MixerKind::Gdn ? 1 : 0;
        n_ple_layers += l.ple ? 1 : 0;
    }
    const int64_t conv_channels = 2 * int64_t(ssm_n_k_head) * ssm_state + ssm_inner;
    const int64_t gdn_state_elems = n_gdn_layers > 0 ? int64_t(ssm_n_v_head) * ssm_state * ssm_state : 0;
    const int64_t gdn_conv_elems = n_gdn_layers > 0 ? int64_t(ssm_conv_kernel - 1) * conv_channels : 0;
    const int64_t ple_conv_elems = n_ple_layers > 0 ? int64_t(ple_conv_kernel - 1) * ple_ngram * hc_count * n_embd : 0;
    StateLayout s;
    s.regions = {
        StateRegionSpec{.n_layers = n_gdn_layers, .elems_per_layer = gdn_state_elems},
        StateRegionSpec{.n_layers = n_gdn_layers, .elems_per_layer = gdn_conv_elems},
        StateRegionSpec{.n_layers = n_ple_layers, .elems_per_layer = ple_conv_elems},
    };
    return s;
}

size_t Qwen4Config::state_bytes_per_slot() const {
    constexpr size_t f32 = 4;
    const size_t conv_channels = 2 * size_t(ssm_n_k_head) * size_t(ssm_state) + size_t(ssm_inner); // q, k, v
    const size_t gdn =
        size_t(ssm_n_v_head) * size_t(ssm_state) * size_t(ssm_state) + size_t(ssm_conv_kernel - 1) * conv_channels;
    // The PLE conv is dilated by the n-gram size, so its history spans (kernel - 1) x ngram tokens.
    const size_t ple = size_t(ple_conv_kernel - 1) * size_t(ple_ngram) * size_t(hc_count) * size_t(n_embd);
    size_t total = 0;
    for (const LayerConfig& l : layers)
        total += (l.mixer == MixerKind::Gdn ? gdn : 0) + (l.ple ? ple : 0);
    return f32 * total;
}

} // namespace am
