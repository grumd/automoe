#include "model/qwen4/dflash_config.h"

#include <cmath>
#include <format>
#include <limits>
#include <string>
#include <string_view>

namespace am {

namespace {

std::string key(std::string_view name) {
    return std::format("dflash.{}", name);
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

Result<float> get_positive_float(const GgufModel& m, std::string_view name) {
    const std::string k = key(name);
    AM_TRY(double v, m.f64(k));
    if (!(v > 0) || !std::isfinite(v))
        return make_error("{} is {}, expected a positive value", k, v);
    return float(v);
}

// An optional float key: `def` when absent.
Result<float> get_float_or(const GgufModel& m, std::string_view name, double def) {
    const std::string k = key(name);
    if (!m.has(k))
        return float(def);
    AM_TRY(double v, m.f64(k));
    if (!std::isfinite(v))
        return make_error("{} is {}, expected a finite value", k, v);
    return float(v);
}

} // namespace

Result<DflashConfig> DflashConfig::from_gguf(const GgufModel& m) {
    if (m.arch() != "dflash")
        return make_error("{}: unsupported architecture '{}': a DFlash2 draft has 'dflash'", m.files().front(),
                          m.arch());
    DflashConfig c;

    AM_TRY(c.n_layer, get_int(m, "block_count", 1));
    AM_TRY(c.n_embd, get_int(m, "embedding_length", 1));
    AM_TRY(c.n_ff, get_int(m, "feed_forward_length", 1));
    AM_TRY(c.n_ctx_train, m.i64(key("context_length")));
    if (c.n_ctx_train < 1)
        return make_error("{} is {}, expected a positive value", key("context_length"), c.n_ctx_train);
    AM_TRY(c.rms_eps, get_positive_float(m, "attention.layer_norm_rms_epsilon"));

    AM_TRY(c.n_head, get_int(m, "attention.head_count", 1));
    AM_TRY(c.n_head_kv, get_int(m, "attention.head_count_kv", 1));
    if (c.n_head % c.n_head_kv != 0)
        return make_error("{} ({}) is not a multiple of {} ({})", key("attention.head_count"), c.n_head,
                          key("attention.head_count_kv"), c.n_head_kv);
    AM_TRY(c.head_dim, get_int(m, "attention.key_length", 1));
    AM_TRY(const int value_length, get_int(m, "attention.value_length", 1));
    if (value_length != c.head_dim)
        return make_error("{} ({}) differs from {} ({}): the draft has one head dim", key("attention.value_length"),
                          value_length, key("attention.key_length"), c.head_dim);

    AM_TRY(c.rope_base, get_positive_float(m, "rope.freq_base"));
    AM_TRY(c.rope_dims, get_int(m, "rope.dimension_count", 2));
    AM_TRY(std::vector<int64_t> sections, m.ints(key("rope.dimension_sections")));
    if (sections.size() != c.rope_sections.size())
        return make_error("{} has {} entries, expected {}", key("rope.dimension_sections"), sections.size(),
                          c.rope_sections.size());
    int64_t section_pairs = 0;
    for (size_t i = 0; i < sections.size(); ++i) {
        AM_TRY(c.rope_sections[i], checked_int(key("rope.dimension_sections"), sections[i], 0));
        section_pairs += sections[i];
    }
    if (c.rope_dims % 2 != 0 || c.rope_dims > c.head_dim || 2 * section_pairs != c.rope_dims)
        return make_error("{} is {}: it must be even, at most {} ({}) and twice the sum of {} ({})",
                          key("rope.dimension_count"), c.rope_dims, key("attention.key_length"), c.head_dim,
                          key("rope.dimension_sections"), section_pairs);

    // Every draft layer slides: the forward has one windowed attention path.
    AM_TRY(c.n_swa, get_int(m, "attention.sliding_window", 1));
    AM_TRY(std::vector<bool> swa, m.bools(key("attention.sliding_window_pattern")));
    if (swa.size() != size_t(c.n_layer))
        return make_error("{} has {} entries, expected one per block ({})", key("attention.sliding_window_pattern"),
                          swa.size(), c.n_layer);
    for (size_t i = 0; i < swa.size(); ++i)
        if (!swa[i])
            return make_error("{} marks block {} dense: every DFlash2 draft layer slides",
                              key("attention.sliding_window_pattern"), i);
    if (m.has(key("attention.causal"))) {
        AM_TRY(bool causal, m.boolean(key("attention.causal")));
        if (!causal)
            return make_error("{} is false: only causal attention is supported", key("attention.causal"));
    }

    AM_TRY(c.block_size, get_int(m, "block_size", 1));
    AM_TRY(c.conv_kernel, get_int(m, "conv_kernel_size", 1));
    AM_TRY(c.conv_group, get_int(m, "conv_group_size", 1));
    if (c.n_embd % c.conv_group != 0)
        return make_error("{} ({}) does not divide {} ({})", key("conv_group_size"), c.conv_group,
                          key("embedding_length"), c.n_embd);

    AM_TRY(c.selector_rank, get_int(m, "selector_rank", 1));
    AM_TRY(c.selector_top_k, get_int(m, "selector_top_k", 1));
    if (int64_t(c.selector_top_k) * (c.selector_top_k + 1) > c.n_embd)
        return make_error("{} ({}) needs at least {} x {} hidden values for the selector lattice, but {} is {}",
                          key("selector_top_k"), c.selector_top_k, c.selector_top_k, c.selector_top_k + 1,
                          key("embedding_length"), c.n_embd);

    AM_TRY(c.logit_scale, get_float_or(m, "logit_scale", 0));
    AM_TRY(c.final_logit_softcapping, get_float_or(m, "final_logit_softcapping", 0));
    if (c.logit_scale < 0 || c.final_logit_softcapping < 0)
        return make_error("{} ({}) and {} ({}) must not be negative", key("logit_scale"), c.logit_scale,
                          key("final_logit_softcapping"), c.final_logit_softcapping);
    if (m.has(key("selector_softcap_after_correction"))) {
        AM_TRY(c.selector_softcap_post, m.boolean(key("selector_softcap_after_correction")));
    }

    AM_TRY(std::vector<int64_t> targets, m.ints(key("target_layers")));
    if (targets.empty())
        return make_error("{} is empty: the draft needs at least one target tap", key("target_layers"));
    int previous = -1;
    for (int64_t v : targets) {
        AM_TRY(const int layer, checked_int(key("target_layers"), v, 0));
        if (layer <= previous)
            return make_error("{} is not strictly increasing at {}", key("target_layers"), layer);
        previous = layer;
        c.target_layers.push_back(layer);
    }

    // The vocab is the tokenizer's: the draft has no embedding table and no LM head of its own.
    for (const MetaValue& v : m.metadata())
        if (v.key == "tokenizer.ggml.tokens" && v.is_array) {
            if (v.count == 0 || v.count > uint64_t(std::numeric_limits<int>::max()))
                return make_error("metadata key 'tokenizer.ggml.tokens' has an invalid count {}", v.count);
            c.n_vocab = int(v.count);
        }
    if (c.n_vocab == 0)
        return make_error("missing metadata key 'tokenizer.ggml.tokens' (the vocab)");

    AM_TRY(uint64_t mask, m.u64("tokenizer.ggml.mask_token_id"));
    if (mask >= uint64_t(c.n_vocab))
        return make_error("tokenizer.ggml.mask_token_id is {}, outside the vocab of {} tokens", mask, c.n_vocab);
    c.mask_token = int(mask);

    if (c.selector_top_k > c.n_vocab)
        return make_error("{} ({}) exceeds the vocab ({})", key("selector_top_k"), c.selector_top_k, c.n_vocab);
    return c;
}

} // namespace am
