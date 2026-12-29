// Gemma 4 config parsing, validation, KV layout and role binding on tiny synthetic gemma4 files, and the loader's
// rejections that come before any GPU work. No GPU.
#include "../support/gguf_writer.h"
#include "model/gemma4/gemma4.h"
#include "model/gemma4/gemma4_loader.h"

#include <cmath>
#include <doctest.h>
#include <functional>
#include <set>
#include <string>
#include <vector>

using namespace am;
using am::test::GgufWriter;
using am::test::TempDir;

namespace {

// A 6-layer gemma4 with the 26B-A4B layout at toy sizes: layers 0-4 sliding (2 KV heads x 64, window 128), layer 5
// global (1 KV head x 128, V = K, RoPE factors), a dense MLP and 4 routed experts per layer.
struct TinyGemma {
    int n_layer = 6;
    int n_embd = 256;
    int n_head = 4;
    int n_vocab = 32;
    std::vector<uint8_t> pattern{1, 1, 1, 1, 1, 0};
    std::vector<int32_t> n_kv{2, 2, 2, 2, 2, 1};
    int64_t shared_kv = 0;
    int64_t ple = 0;
    int64_t n_expert = 4;
    uint32_t rope_dims_swa = 64;
    bool fused_experts = true;
    bool global_v = false;     // give the global layer an attn_v
    bool extra_tensor = false; // a tensor no role binds
    QuantType expert_type = QuantType::Q4_K;
    QuantType down_type = QuantType::Q8_0;
    std::function<void(GgufWriter&)> extra_meta;

    std::string write(const TempDir& dir) const {
        GgufWriter w;
        w.str("general.architecture", "gemma4");
        w.u32("gemma4.block_count", uint32_t(n_layer));
        w.u32("gemma4.context_length", 4096);
        w.u32("gemma4.embedding_length", uint32_t(n_embd));
        w.u32("gemma4.feed_forward_length", 128);
        w.u32("gemma4.attention.head_count", uint32_t(n_head));
        w.array("gemma4.attention.head_count_kv", GgufType::I32, n_kv);
        w.scalar("gemma4.attention.layer_norm_rms_epsilon", GgufType::F32, 1e-6f);
        w.u32("gemma4.attention.key_length", 128);
        w.u32("gemma4.attention.value_length", 128);
        w.u32("gemma4.attention.key_length_swa", 64);
        w.u32("gemma4.attention.value_length_swa", 64);
        w.u32("gemma4.rope.dimension_count", 128);
        w.u32("gemma4.rope.dimension_count_swa", rope_dims_swa);
        w.scalar("gemma4.rope.freq_base", GgufType::F32, 1e6f);
        w.scalar("gemma4.rope.freq_base_swa", GgufType::F32, 1e4f);
        w.u32("gemma4.attention.sliding_window", 128);
        w.array("gemma4.attention.sliding_window_pattern", GgufType::Bool, pattern);
        w.u32("gemma4.attention.shared_kv_layers", uint32_t(shared_kv));
        w.u32("gemma4.embedding_length_per_layer_input", uint32_t(ple));
        w.u32("gemma4.expert_count", uint32_t(n_expert));
        w.u32("gemma4.expert_used_count", 2);
        w.u32("gemma4.expert_feed_forward_length", 64);
        w.scalar("gemma4.final_logit_softcapping", GgufType::F32, 30.0f);
        std::vector<std::string> tokens;
        for (int i = 0; i < n_vocab; ++i)
            tokens.push_back("t" + std::to_string(i));
        w.str_array("tokenizer.ggml.tokens", tokens);
        if (extra_meta)
            extra_meta(w);

        const int64_t E = n_embd;
        w.tensor("token_embd.weight", QuantType::Q8_0, {E, n_vocab});
        w.tensor("output_norm.weight", QuantType::F32, {E});
        w.tensor("rope_freqs.weight", QuantType::F32, {64});
        for (int il = 0; il < n_layer; ++il) {
            const auto name = [&](const char* part) { return "blk." + std::to_string(il) + "." + part; };
            const bool sliding = il < int(pattern.size()) && pattern[size_t(il)] != 0;
            const int64_t hd = sliding ? 64 : 128;
            const int64_t kv = int64_t(n_kv[size_t(il)]) * hd;
            const int64_t q = int64_t(n_head) * hd;
            w.tensor(name("attn_norm.weight"), QuantType::F32, {E});
            w.tensor(name("attn_q.weight"), QuantType::Q8_0, {E, q});
            w.tensor(name("attn_k.weight"), QuantType::Q8_0, {E, kv});
            if (sliding || global_v)
                w.tensor(name("attn_v.weight"), QuantType::Q8_0, {E, kv});
            w.tensor(name("attn_output.weight"), QuantType::Q8_0, {q, E});
            w.tensor(name("attn_q_norm.weight"), QuantType::F32, {hd});
            w.tensor(name("attn_k_norm.weight"), QuantType::F32, {hd});
            w.tensor(name("post_attention_norm.weight"), QuantType::F32, {E});
            w.tensor(name("ffn_norm.weight"), QuantType::F32, {E});
            w.tensor(name("ffn_gate.weight"), QuantType::Q8_0, {E, 128});
            w.tensor(name("ffn_up.weight"), QuantType::Q8_0, {E, 128});
            w.tensor(name("ffn_down.weight"), QuantType::Q8_0, {128, E});
            w.tensor(name("post_ffw_norm_1.weight"), QuantType::F32, {E});
            w.tensor(name("pre_ffw_norm_2.weight"), QuantType::F32, {E});
            w.tensor(name("ffn_gate_inp.weight"), QuantType::F32, {E, n_expert});
            w.tensor(name("ffn_gate_inp.scale"), QuantType::F32, {E});
            w.tensor(name("post_ffw_norm_2.weight"), QuantType::F32, {E});
            w.tensor(name("post_ffw_norm.weight"), QuantType::F32, {E});
            if (fused_experts) {
                w.tensor(name("ffn_gate_up_exps.weight"), expert_type, {E, 128, n_expert});
            } else {
                w.tensor(name("ffn_gate_exps.weight"), expert_type, {E, 64, n_expert});
                w.tensor(name("ffn_up_exps.weight"), expert_type, {E, 64, n_expert});
            }
            w.tensor(name("ffn_down_exps.weight"), down_type, {64, E, n_expert});
            w.tensor(name("ffn_down_exps.scale"), QuantType::F32, {n_expert});
            w.tensor(name("layer_output_scale.weight"), QuantType::F32, {1});
        }
        if (extra_tensor)
            w.tensor("blk.0.per_layer_proj.weight", QuantType::F32, {E, E});
        const std::string path = dir.file("tiny_gemma4.gguf");
        w.write(path);
        return path;
    }
};

GgufModel open_model(const std::string& path) {
    std::vector<std::string> paths{path};
    auto m = GgufModel::open(paths);
    if (!m.ok())
        FAIL(m.error().message);
    return std::move(m).value();
}

Gemma4Config parse(const TinyGemma& tiny) {
    TempDir dir;
    GgufModel m = open_model(tiny.write(dir));
    auto c = Gemma4Config::from_gguf(m);
    if (!c.ok())
        FAIL(c.error().message);
    return std::move(c).value();
}

// The first error of config parsing and binding, or "" when both pass.
std::string load_error(const TinyGemma& tiny) {
    TempDir dir;
    GgufModel m = open_model(tiny.write(dir));
    auto c = Gemma4Config::from_gguf(m);
    if (!c)
        return c.error().message;
    Gemma4Weights w;
    auto b = bind_gemma4_weights(m, c.value(), w);
    return b ? std::string() : b.error().message;
}

void check_fails(const TinyGemma& tiny, std::initializer_list<std::string_view> needles) {
    const std::string e = load_error(tiny);
    REQUIRE_MESSAGE(!e.empty(), "expected an error mentioning ", *needles.begin());
    for (std::string_view n : needles)
        CHECK_MESSAGE(e.find(n) != std::string::npos, "'", n, "' not in: ", e);
}

} // namespace

TEST_CASE("gemma4 config: layer pattern, head shapes, RoPE and FFN") {
    const Gemma4Config c = parse(TinyGemma{});
    CHECK(c.n_layer == 6);
    CHECK(c.n_embd == 256);
    CHECK(c.n_vocab == 32);
    CHECK(c.n_ctx_train == 4096);
    CHECK(c.rms_eps == doctest::Approx(1e-6));
    CHECK(c.n_head == 4);
    CHECK(c.window == 128);
    CHECK(c.n_sliding_layers() == 5);
    CHECK(c.n_global_layers() == 1);
    for (int il = 0; il < 5; ++il)
        CHECK(c.layers[size_t(il)].sliding);
    CHECK_FALSE(c.layers[5].sliding);

    CHECK(c.sliding.n_head_kv == 2);
    CHECK(c.sliding.head_dim == 64);
    CHECK(c.sliding.rope_dims == 64);
    CHECK(c.sliding.rope_base == doctest::Approx(1e4));
    CHECK(c.global.n_head_kv == 1);
    CHECK(c.global.head_dim == 128);
    CHECK(c.global.rope_dims == 128);
    CHECK(c.global.rope_base == doctest::Approx(1e6));
    CHECK(&c.attention(0) == &c.sliding);
    CHECK(&c.attention(5) == &c.global);

    CHECK(c.dense_ffn == 128);
    CHECK(c.n_expert == 4);
    CHECK(c.n_expert_used == 2);
    CHECK(c.expert_ffn == 64);
    CHECK(c.final_logit_softcap == doctest::Approx(30));
}

TEST_CASE("gemma4 KV layout: the global table first, then the sliding table") {
    const Gemma4Config c = parse(TinyGemma{});
    const KvLayout kv = c.kv_layout(64);
    REQUIRE(kv.size() == 2);
    CHECK(kv[0].window == 0);
    REQUIRE(kv[0].groups.size() == 1);
    CHECK(kv[0].groups[0].n_layers == 1);
    CHECK(kv[0].groups[0].n_kv_heads == 1);
    CHECK(kv[0].groups[0].head_dim == 128);
    CHECK(kv[1].window == 128);
    REQUIRE(kv[1].groups.size() == 1);
    CHECK(kv[1].groups[0].n_layers == 5);
    CHECK(kv[1].groups[0].n_kv_heads == 2);
    CHECK(kv[1].groups[0].head_dim == 64);
    for (const KvGeometry& g : kv) {
        CHECK(g.page_tokens == 64);
        CHECK(g.kv_type == KvType::F16);
    }
    for (int il = 0; il < 5; ++il) {
        CHECK(c.kv_table(il) == 1);
        CHECK(c.kv_layer(il) == il);
    }
    CHECK(c.kv_table(5) == 0);
    CHECK(c.kv_layer(5) == 0);

    // The 26B-A4B pattern: every sixth layer global.
    TinyGemma big;
    big.n_layer = 12;
    big.pattern = {1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0};
    big.n_kv = {2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 1};
    const Gemma4Config cb = parse(big);
    CHECK(cb.kv_layer(11) == 1);
    CHECK(cb.kv_layer(6) == 5);
    CHECK(cb.kv_layer(10) == 9);
    CHECK(cb.kv_layout(64)[0].groups[0].n_layers == 2);
    CHECK(cb.kv_layout(64)[1].groups[0].n_layers == 10);

    // All sliding: one table, the sliding one.
    TinyGemma all_sliding;
    all_sliding.pattern = {1, 1, 1, 1, 1, 1};
    all_sliding.n_kv = {2, 2, 2, 2, 2, 2};
    const Gemma4Config cs = parse(all_sliding);
    REQUIRE(cs.kv_layout(64).size() == 1);
    CHECK(cs.kv_layout(64)[0].window == 128);
    CHECK(cs.kv_table(5) == 0);
}

TEST_CASE("gemma4 binding: every tensor has one role, two expert layouts") {
    TempDir dir;
    TinyGemma tiny;
    GgufModel m = open_model(tiny.write(dir));
    const Gemma4Config c = Gemma4Config::from_gguf(m).value();
    Gemma4Weights w;
    auto dense = bind_gemma4_weights(m, c, w);
    if (!dense.ok())
        FAIL(dense.error().message);
    CHECK(w.layers.size() == 6);
    CHECK(w.moe.size() == 6);
    CHECK(w.global.output.tensor == nullptr);
    CHECK(&w.global.lm_head() == &w.global.token_embd);
    CHECK(w.global.rope_freqs.tensor != nullptr);
    CHECK(w.layers[0].v.tensor != nullptr);
    CHECK(w.layers[5].v.tensor == nullptr); // the global layer's V is its K
    for (const MoeLayerDesc& d : w.moe) {
        CHECK(d.gate_up != nullptr);
        CHECK(d.gate == nullptr);
        CHECK(d.act == kernels::GluAct::GeluTanh);
        CHECK(d.glu_clamp == 0.0f);
        CHECK(d.n_expert == 4);
        CHECK(d.top_k == 2);
    }
    CHECK(w.layers[3].expert_scale.tensor != nullptr);
    CHECK(w.moe[3].down_scale == nullptr); // folded into the routing weights, not applied by the matmul as well
    CHECK(std::isfinite(w.layers[0].out_scale));
    std::set<const DenseWeight*> unique(dense.value().begin(), dense.value().end());
    CHECK(unique.size() == dense.value().size());

    TinyGemma nvfp4;
    nvfp4.fused_experts = false;
    nvfp4.expert_type = nvfp4.down_type = QuantType::NVFP4;
    GgufModel mn = open_model(nvfp4.write(dir));
    Gemma4Weights wn;
    REQUIRE(bind_gemma4_weights(mn, Gemma4Config::from_gguf(mn).value(), wn).ok());
    for (int il = 0; il < 6; ++il) {
        CHECK(wn.layers[size_t(il)].expert_scale.tensor != nullptr);
        CHECK(wn.moe[size_t(il)].down_scale == nullptr);
    }

    TinyGemma split;
    split.fused_experts = false;
    CHECK(load_error(split).empty());
    TinyGemma with_v;
    with_v.global_v = true;
    CHECK(load_error(with_v).empty());
    TinyGemma q5;
    q5.expert_type = QuantType::Q5_K;
    CHECK(load_error(q5).empty());
}

TEST_CASE("gemma4 rejects the variants this engine does not run") {
    TinyGemma shared;
    shared.shared_kv = 2;
    check_fails(shared, {"shared_kv_layers", "not supported"});

    TinyGemma ple;
    ple.ple = 256;
    check_fails(ple, {"embedding_length_per_layer_input", "per-layer embeddings"});

    TinyGemma dense_only;
    dense_only.n_expert = 0;
    check_fails(dense_only, {"expert_count", "mixture-of-experts"});

    TinyGemma short_pattern;
    short_pattern.pattern = {1, 1, 1, 0};
    check_fails(short_pattern, {"sliding_window_pattern", "one per layer"});

    TinyGemma mixed_kv;
    mixed_kv.n_kv = {2, 2, 1, 2, 2, 1};
    check_fails(mixed_kv, {"head_count_kv", "one count per layer kind"});

    TinyGemma scaled;
    scaled.extra_meta = [](GgufWriter& w) { w.str("gemma4.rope.scaling.type", "yarn"); };
    check_fails(scaled, {"rope.scaling.type", "not supported"});

    TinyGemma odd_rope;
    odd_rope.rope_dims_swa = 128;
    check_fails(odd_rope, {"dimension_count_swa", "at most the head dim"});

    TinyGemma unknown;
    unknown.extra_tensor = true;
    check_fails(unknown, {"unknown tensor", "per_layer_proj"});
}

TEST_CASE("gemma4 loader rejects TP and its own drafters before touching a GPU") {
    TempDir dir;
    GgufModel m = open_model(TinyGemma{}.write(dir));
    const ModelLoader& loader = gemma4_loader();
    CHECK(loader.arch() == "gemma4");

    const int two[2] = {0, 1};
    auto tp = loader.load(m, {.devices = two, .drafts = {}});
    REQUIRE_FALSE(tp.ok());
    CHECK(tp.error().message.find("tensor parallelism") != std::string::npos);

    const int one[1] = {0};
    const DraftConfig mtp{.kind = "mtp"};
    auto spec = loader.load(m, {.devices = one, .drafts = std::span(&mtp, 1)});
    REQUIRE_FALSE(spec.ok());
    CHECK(spec.error().message.find("--spec mtp") != std::string::npos);

}
