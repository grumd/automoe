#include "model/gemma4/gemma4_config.h"

#include <algorithm>
#include <cstdint>
#include <format>
#include <limits>
#include <string>
#include <string_view>

namespace am {

namespace {

std::string key(std::string_view name) {
    return std::format("gemma4.{}", name);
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

// A positive float key; `def` when absent, or required when `def` is 0.
Result<float> get_positive_float_or(const GgufModel& m, std::string_view name, double def) {
    const std::string k = key(name);
    double v = def;
    if (m.has(k) || def == 0) {
        AM_TRY(v, m.f64(k));
    }
    if (!(v > 0))
        return make_error("{} is {}, expected a positive value", k, v);
    return float(v);
}

// A key that holds one value for every layer or a per-layer array (llama.cpp's get_key_or_arr) whose entries must
// all be equal: the forward pass has one width per kind.
Result<int> get_uniform_int(const GgufModel& m, std::string_view name, int n_layer, int64_t min) {
    const std::string k = key(name);
    AM_TRY(std::vector<int64_t> v, m.per_layer_ints(k, n_layer));
    if (v.empty())
        return make_error("missing metadata key '{}'", k);
    if (std::ranges::any_of(v, [&](int64_t x) { return x != v[0]; }))
        return make_error("{} differs between layers: only one value for every layer is supported", k);
    return checked_int(k, v[0], min);
}

// Keys the engine doesn't implement: absent, or set to the value that means "off".
Status check_defaults(const GgufModel& m) {
    if (m.has(key("attention.causal"))) {
        AM_TRY(bool causal, m.boolean(key("attention.causal")));
        if (!causal)
            return make_error("{} is false: only causal attention is supported", key("attention.causal"));
    }
    if (m.has(key("rope.scaling.type"))) {
        AM_TRY(std::string type, m.str(key("rope.scaling.type")));
        if (type != "none" && type != "linear")
            return make_error("{} is '{}': RoPE scaling is not supported", key("rope.scaling.type"), type);
    }
    for (std::string_view name : {"rope.scaling.factor", "rope.scaling.attn_factor"}) {
        if (!m.has(key(name)))
            continue;
        AM_TRY(double v, m.f64(key(name)));
        if (v != 1 && !(name == "rope.scaling.factor" && v == 0)) // llama.cpp reads a factor of 0 as none
            return make_error("{} is {}: RoPE scaling is not supported", key(name), v);
    }
    for (std::string_view name : {"expert_group_count", "expert_group_used_count"}) {
        AM_TRY(int v, get_int_or(m, name, 0, 0));
        if (v != 0)
            return make_error("{} is {}: grouped expert routing is not supported", key(name), v);
    }
    AM_TRY(const int shared_kv, get_int_or(m, "attention.shared_kv_layers", 0, 0));
    if (shared_kv != 0)
        return make_error("{} is {}: layers reading another layer's KV cache (the smaller Gemma 4 models) are not "
                          "supported",
                          key("attention.shared_kv_layers"), shared_kv);
    // llama.cpp requires the key; 0 means no per-layer embeddings.
    AM_TRY(const int ple, get_int(m, "embedding_length_per_layer_input", 0));
    if (ple != 0)
        return make_error("{} is {}: per-layer embeddings (the smaller Gemma 4 models) are not supported",
                          key("embedding_length_per_layer_input"), ple);
    return {};
}

// One layer kind's attention shape: head dims, rotated dims and RoPE base, from its keys (llama.cpp's defaults).
Result<Gemma4Attention> read_attention(const GgufModel& m, std::string_view suffix, int n_kv, int def_head_dim,
                                       int def_rope_dims, double def_base, std::string_view base_key) {
    Gemma4Attention a;
    a.n_head_kv = n_kv;
    AM_TRY(a.head_dim, get_int_or(m, std::format("attention.key_length{}", suffix), def_head_dim, 1));
    AM_TRY(const int v_dim, get_int_or(m, std::format("attention.value_length{}", suffix), a.head_dim, 1));
    if (v_dim != a.head_dim)
        return make_error("{} ({}) differs from {} ({}): Gemma 4 needs one key and value head dim",
                          key(std::format("attention.value_length{}", suffix)), v_dim,
                          key(std::format("attention.key_length{}", suffix)), a.head_dim);
    AM_TRY(a.rope_dims, get_int_or(m, std::format("rope.dimension_count{}", suffix), def_rope_dims, 2));
    if (a.rope_dims % 2 != 0 || a.rope_dims > a.head_dim)
        return make_error("{} is {}: it must be even and at most the head dim {}",
                          key(std::format("rope.dimension_count{}", suffix)), a.rope_dims, a.head_dim);
    AM_TRY(a.rope_base, get_positive_float_or(m, base_key, def_base));
    return a;
}

} // namespace

int Gemma4Config::n_global_layers() const {
    return int(std::ranges::count(layers, false, &Gemma4LayerConfig::sliding));
}

int Gemma4Config::n_sliding_layers() const {
    return int(std::ranges::count(layers, true, &Gemma4LayerConfig::sliding));
}

int Gemma4Config::kv_layer(int il) const {
    const bool kind = layers[size_t(il)].sliding;
    return int(std::count_if(layers.begin(), layers.begin() + il,
                             [&](const Gemma4LayerConfig& l) { return l.sliding == kind; }));
}

size_t Gemma4Config::kv_table(int il) const {
    return layers[size_t(il)].sliding && n_global_layers() > 0 ? 1 : 0;
}

KvLayout Gemma4Config::kv_layout(int page_tokens, KvType kv_type) const {
    KvLayout out;
    if (const int n = n_global_layers(); n > 0)
        out.push_back({.groups = {{.n_layers = n, .n_kv_heads = global.n_head_kv, .head_dim = global.head_dim}},
                       .window = 0,
                       .page_tokens = page_tokens,
                       .kv_type = kv_type});
    if (const int n = n_sliding_layers(); n > 0)
        out.push_back({.groups = {{.n_layers = n, .n_kv_heads = sliding.n_head_kv, .head_dim = sliding.head_dim}},
                       .window = window,
                       .page_tokens = page_tokens,
                       .kv_type = kv_type});
    return out;
}

Result<Gemma4Config> Gemma4Config::from_gguf(const GgufModel& m) {
    if (m.arch() != "gemma4")
        return make_error("{}: unsupported architecture '{}': only gemma4 is supported", m.files().front(), m.arch());
    AM_CHECK(check_defaults(m));
    Gemma4Config c;

    AM_TRY(c.n_layer, get_int(m, "block_count", 1));
    AM_TRY(c.n_ctx_train, get_int(m, "context_length", 1));
    AM_TRY(c.n_embd, get_int(m, "embedding_length", 1));
    AM_TRY(c.rms_eps, get_positive_float_or(m, "attention.layer_norm_rms_epsilon", 0));

    // The vocab is the tokenizer's; an LM head of another size is not supported.
    for (const MetaValue& v : m.metadata())
        if (v.key == "tokenizer.ggml.tokens" && v.is_array)
            c.n_vocab = int(v.count);
    if (c.n_vocab == 0)
        return make_error("missing metadata key 'tokenizer.ggml.tokens' (the vocab)");

    // Layer kinds: the pattern lists every layer, true for a sliding-window one.
    AM_TRY(std::vector<bool> pattern, m.bools(key("attention.sliding_window_pattern")));
    if (pattern.size() != size_t(c.n_layer))
        return make_error("{} has {} entries, expected one per layer ({})", key("attention.sliding_window_pattern"),
                          pattern.size(), c.n_layer);
    for (bool sliding : pattern)
        c.layers.push_back({.sliding = sliding});
    if (c.n_sliding_layers() > 0) {
        AM_TRY(c.window, get_int(m, "attention.sliding_window", 1));
    }

    AM_TRY(c.n_head, get_uniform_int(m, "attention.head_count", c.n_layer, 1));
    AM_TRY(std::vector<int64_t> n_kv, m.per_layer_ints(key("attention.head_count_kv"), c.n_layer));
    if (n_kv.size() != size_t(c.n_layer))
        return make_error("{} has {} entries, expected one per layer ({})", key("attention.head_count_kv"), n_kv.size(),
                          c.n_layer);
    // One KV head count per kind: the first layer of the kind sets it, the others must agree.
    int kv_global = 0, kv_sliding = 0;
    for (int il = 0; il < c.n_layer; ++il) {
        int& want = c.layers[size_t(il)].sliding ? kv_sliding : kv_global;
        AM_TRY(const int h, checked_int(key("attention.head_count_kv"), n_kv[size_t(il)], 1));
        if (want != 0 && h != want)
            return make_error("{} gives layer {} {} KV heads, but another {} layer has {}: one count per layer kind is "
                              "supported",
                              key("attention.head_count_kv"), il, h,
                              c.layers[size_t(il)].sliding ? "sliding" : "global", want);
        if (c.n_head % h != 0)
            return make_error("{} ({}) is not a multiple of layer {}'s {} KV heads", key("attention.head_count"),
                              c.n_head, il, h);
        want = h;
    }
    AM_TRY(c.global, read_attention(m, "", kv_global, c.n_embd / c.n_head, 0, 10000.0, "rope.freq_base"));
    if (c.global.rope_dims == 0) // rope.dimension_count absent: the head dim
        c.global.rope_dims = c.global.head_dim;
    AM_TRY(c.sliding,
           read_attention(m, "_swa", kv_sliding, c.global.head_dim, c.global.rope_dims, 10000.0, "rope.freq_base_swa"));

    AM_TRY(c.dense_ffn, get_uniform_int(m, "feed_forward_length", c.n_layer, 1));
    AM_TRY(c.n_expert, get_int_or(m, "expert_count", 0, 0));
    if (c.n_expert == 0)
        return make_error("{} is missing or 0: only the mixture-of-experts Gemma 4 (26B-A4B) is supported",
                          key("expert_count"));
    AM_TRY(c.n_expert_used, get_int(m, "expert_used_count", 1));
    if (c.n_expert_used > c.n_expert)
        return make_error("{} is {}, expected 1 to {} ({})", key("expert_used_count"), c.n_expert_used,
                          key("expert_count"), c.n_expert);
    AM_TRY(c.expert_ffn, get_uniform_int(m, "expert_feed_forward_length", c.n_layer, 1));

    if (m.has(key("final_logit_softcapping"))) {
        AM_TRY(double cap, m.f64(key("final_logit_softcapping")));
        if (cap < 0)
            return make_error("{} is {}, expected 0 (none) or a positive cap", key("final_logit_softcapping"), cap);
        c.final_logit_softcap = float(cap);
    }
    return c;
}

} // namespace am
