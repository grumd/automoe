// Config parsing, validation and role binding on tiny synthetic qwen4exp files. No GPU.
#include "model/dense_arena.h"
#include "model/qwen4/qwen4.h"
#include "tiny_model.h"

#include <doctest.h>
#include <set>
#include <string>
#include <vector>

using am::FfnKind;
using am::GgufModel;
using am::MixerKind;
using am::Qwen4Config;
using am::Qwen4Weights;
using am::test::TempDir;
using am::test::TinyModel;

namespace {

GgufModel open_model(const std::string& path) {
    std::vector<std::string> paths{path};
    auto m = GgufModel::open(paths);
    REQUIRE_MESSAGE(m.ok(), m.error().message);
    return std::move(m).value();
}

Qwen4Config parse(const TinyModel& tiny) {
    TempDir dir;
    GgufModel m = open_model(tiny.write(dir));
    auto c = Qwen4Config::from_gguf(m);
    REQUIRE_MESSAGE(c.ok(), c.error().message);
    return std::move(c).value();
}

// The first error of config parsing and binding, or "" when both pass.
std::string load_error(const TinyModel& tiny) {
    TempDir dir;
    GgufModel m = open_model(tiny.write(dir));
    auto c = Qwen4Config::from_gguf(m);
    if (!c)
        return c.error().message;
    Qwen4Weights w;
    auto b = am::bind_qwen4_weights(m, c.value(), w);
    return b ? std::string() : b.error().message;
}

void check_fails(const TinyModel& tiny, std::initializer_list<std::string_view> needles) {
    const std::string e = load_error(tiny);
    REQUIRE_MESSAGE(!e.empty(), "expected an error mentioning ", *needles.begin());
    for (std::string_view n : needles)
        CHECK_MESSAGE(e.find(n) != std::string::npos, "'", n, "' not in: ", e);
}

} // namespace

TEST_CASE("config of the tiny model") {
    const Qwen4Config c = parse(TinyModel{});
    CHECK(c.n_layer == 4);
    CHECK_FALSE(c.has_mtp);
    CHECK(c.n_embd == 64);
    CHECK(c.n_vocab == 32);
    CHECK(c.n_ctx_train == 4096);
    CHECK(c.rms_eps == doctest::Approx(1e-6));
    CHECK(c.hc_count == 2);
    CHECK(c.hc_rank == 32);
    CHECK(c.n_head == 4);
    CHECK(c.n_head_kv == 2);
    CHECK(c.head_dim == 32);
    CHECK(c.rope_base == doctest::Approx(1e7));
    CHECK(c.rope_dims == 16);
    CHECK(c.rope_sections == std::array{3, 3, 2, 0});
    CHECK(c.index_n_head == 2);
    CHECK(c.index_head_dim == 16);
    CHECK(c.index_top_k == 64);
    CHECK(c.index_compress_ratio == 4);
    CHECK(c.ssm_conv_kernel == 4);
    CHECK(c.ssm_inner == 64);
    CHECK(c.ssm_state == 16);
    CHECK(c.ssm_n_v_head == 4);
    CHECK(c.ssm_n_k_head == 2);
    CHECK(c.n_expert == 8);
    CHECK(c.n_expert_used == 2);
    CHECK(c.expert_ffn == 32);
    CHECK(c.shared_ffn == 32);
    CHECK(c.dense_ffn == 0);
    CHECK(c.ple_ngram == 3);
    CHECK(c.ple_heads_per_ngram == 2);
    CHECK(c.ple_n_heads() == 4);
    CHECK(c.ple_conv_kernel == 4);
    CHECK(c.ple_head_dim == 32);
    CHECK(c.ple_eos_token == 5);
    CHECK(c.ple_image_token == 6);
    CHECK(c.ple_multipliers == std::vector<uint64_t>{3, 5, 7});
    CHECK(c.ple_head_offsets == std::vector<uint32_t>{0, 10, 20, 30});
    CHECK(c.ple_head_vocab == std::vector<uint32_t>{10, 10, 10, 10});
    REQUIRE(c.layers.size() == 4);
    for (int il = 0; il < 4; ++il) {
        CHECK(c.layers[size_t(il)].mixer == (il == 3 ? MixerKind::Qsa : MixerKind::Gdn));
        CHECK(c.layers[size_t(il)].ffn == FfnKind::Moe);
        CHECK(c.layers[size_t(il)].ple == (il == 1));
    }
}

TEST_CASE("an MTP block is not part of the trunk") {
    TinyModel tiny;
    tiny.mtp = true;
    const Qwen4Config c = parse(tiny);
    CHECK(c.n_layer == 4);
    CHECK(c.has_mtp);
    CHECK(c.layers.size() == 4);
}

TEST_CASE("layer kinds fall back to full_attention_interval") {
    TinyModel tiny;
    tiny.recurrent_key = false; // default interval 4: GDN, GDN, GDN, QSA
    Qwen4Config c = parse(tiny);
    CHECK(c.layers[2].mixer == MixerKind::Gdn);
    CHECK(c.layers[3].mixer == MixerKind::Qsa);

    tiny.gdn = {true, false, true, false};
    tiny.ints["qwen4exp.full_attention_interval"] = 2;
    tiny.ple_layer = 0;
    c = parse(tiny);
    for (int il = 0; il < 4; ++il)
        CHECK(c.layers[size_t(il)].mixer == (il % 2 == 1 ? MixerKind::Qsa : MixerKind::Gdn));
    CHECK(c.layers[0].ple);
    CHECK(load_error(tiny).empty());
}

TEST_CASE("the image token defaults to EOS") {
    TinyModel tiny;
    tiny.drop.insert("qwen4exp.ple.image_token_id");
    CHECK(parse(tiny).ple_image_token == 5);
}

TEST_CASE("metadata errors name the key") {
    TinyModel tiny;
    SUBCASE("missing key") {
        tiny.drop.insert("qwen4exp.ssm.state_size");
        check_fails(tiny, {"qwen4exp.ssm.state_size", "missing"});
    }
    SUBCASE("value dim disagrees with the heads") {
        tiny.ints["qwen4exp.ssm.inner_size"] = 63;
        check_fails(tiny, {"qwen4exp.ssm.inner_size", "63"});
    }
    SUBCASE("query heads are not a multiple of the KV heads") {
        tiny.ints["qwen4exp.attention.head_count_kv"] = 3;
        check_fails(tiny, {"qwen4exp.attention.head_count"});
    }
    SUBCASE("one HC stream") {
        tiny.ints["qwen4exp.hyper_connection.count"] = 1;
        check_fails(tiny, {"qwen4exp.hyper_connection.count"});
    }
    SUBCASE("rope dims disagree with the sections") {
        tiny.ints["qwen4exp.rope.dimension_count"] = 12;
        check_fails(tiny, {"qwen4exp.rope.dimension_count"});
    }
    SUBCASE("PLE arrays of different lengths") {
        tiny.ple_offsets = {0, 10, 20};
        check_fails(tiny, {"qwen4exp.ple.head_offsets"});
    }
    SUBCASE("PLE on a QSA layer") {
        tiny.ple_layer = 3;
        check_fails(tiny, {"qwen4exp.ple.layers", "not a GDN layer"});
    }
    SUBCASE("top-k beyond the experts") {
        tiny.ints["qwen4exp.expert_used_count"] = 9;
        check_fails(tiny, {"qwen4exp.expert_used_count"});
    }
    SUBCASE("RoPE scaling unsupported type") {
        tiny.strs["qwen4exp.rope.scaling.type"] = "longrope";
        check_fails(tiny, {"qwen4exp.rope.scaling.type", "longrope"});
    }
    SUBCASE("RoPE scaling negative factor") {
        tiny.floats["qwen4exp.rope.scaling.factor"] = -2.0f;
        check_fails(tiny, {"qwen4exp.rope.scaling.factor"});
    }
    SUBCASE("grouped routing") {
        tiny.ints["qwen4exp.expert_group_count"] = 2;
        check_fails(tiny, {"qwen4exp.expert_group_count"});
    }
    SUBCASE("another architecture") {
        tiny.arch = "qwen35moe";
        check_fails(tiny, {"qwen35moe"});
    }
    SUBCASE("recurrent_layers of the wrong length") {
        tiny.ints["qwen4exp.block_count"] = 5;
        check_fails(tiny, {"qwen4exp.attention.recurrent_layers", "4", "5"});
    }
    SUBCASE("no trunk layers") {
        tiny.ints["qwen4exp.nextn_predict_layers"] = 4;
        check_fails(tiny, {"qwen4exp.nextn_predict_layers"});
    }
}

TEST_CASE("YaRN and linear RoPE scaling metadata parsing") {
    SUBCASE("default is unscaled") {
        TinyModel tiny;
        const Qwen4Config c = parse(tiny);
        CHECK_FALSE(c.rope_yarn.is_scaled());
        CHECK(c.rope_yarn.freq_scale == doctest::Approx(1.0f));
        CHECK(c.rope_yarn.ext_factor == doctest::Approx(0.0f));
        CHECK(c.rope_yarn.attn_factor == doctest::Approx(1.0f));
    }
    SUBCASE("YaRN with Agnes 3.1 Pro parameters") {
        TinyModel tiny;
        tiny.ints["qwen4exp.context_length"] = 1000000;
        tiny.strs["qwen4exp.rope.scaling.type"] = "yarn";
        tiny.floats["qwen4exp.rope.scaling.factor"] = 4.0f;
        tiny.ints["qwen4exp.rope.scaling.original_context_length"] = 262144;
        const Qwen4Config c = parse(tiny);
        CHECK(c.rope_yarn.is_scaled());
        CHECK(c.rope_yarn.freq_scale == doctest::Approx(0.25f));
        CHECK(c.rope_yarn.ext_factor == doctest::Approx(1.0f));
        CHECK(c.rope_yarn.attn_factor == doctest::Approx(1.0f));
        CHECK(c.rope_yarn.beta_fast == doctest::Approx(32.0f));
        CHECK(c.rope_yarn.beta_slow == doctest::Approx(1.0f));
        CHECK(c.rope_yarn.n_ctx_orig == 262144);
    }
    SUBCASE("linear scaling") {
        TinyModel tiny;
        tiny.strs["qwen4exp.rope.scaling.type"] = "linear";
        tiny.floats["qwen4exp.rope.scaling.factor"] = 2.0f;
        const Qwen4Config c = parse(tiny);
        CHECK(c.rope_yarn.is_scaled());
        CHECK(c.rope_yarn.freq_scale == doctest::Approx(0.5f));
        CHECK(c.rope_yarn.ext_factor == doctest::Approx(0.0f));
        CHECK(c.rope_yarn.attn_factor == doctest::Approx(1.0f));
    }
    SUBCASE("type none ignores factor") {
        TinyModel tiny;
        tiny.strs["qwen4exp.rope.scaling.type"] = "none";
        tiny.floats["qwen4exp.rope.scaling.factor"] = 4.0f;
        const Qwen4Config c = parse(tiny);
        CHECK_FALSE(c.rope_yarn.is_scaled());
        CHECK(c.rope_yarn.freq_scale == doctest::Approx(1.0f));
    }
}

TEST_CASE("a .scale is bound for tensor-scaled matmuls, tables, and unfused pairs; .input_scale is ignored") {
    const auto value = [](const GgufModel& m, const char* name) {
        const am::TensorInfo* t = m.tensor(name);
        REQUIRE(t != nullptr);
        float v = 0.0f;
        REQUIRE(am::read_tensor_range(*t, 0, &v, sizeof(v)).ok());
        return v;
    };
    TinyModel tiny;
    tiny.types["blk.0.ssm_out.weight"] = am::QuantType::NVFP4;
    tiny.types["blk.1.ssm_out.weight"] = am::QuantType::NVFP4; // missing .scale -> defaults to 1.0f
    tiny.types["blk.0.attn_qkv.weight"] = am::QuantType::NVFP4;
    tiny.types["blk.0.attn_gate.weight"] = am::QuantType::NVFP4;
    tiny.types["blk.0.ffn_gate_exps.weight"] = am::QuantType::NVFP4;
    tiny.types["per_layer_token_embd.weight"] = am::QuantType::F8_E4M3;
    tiny.drop.insert("blk.0.attn_qkv_gate.weight");
    tiny.extra = {{"blk.0.attn_qkv.weight", {64, 128}},
                  {"blk.0.attn_qkv.scale", {1}},
                  {"blk.0.attn_gate.weight", {64, 64}},
                  {"blk.0.attn_gate.scale", {1}},
                  {"blk.0.attn_gate.input_scale", {1}},
                  {"blk.0.ssm_out.scale", {1}},
                  {"token_embd.scale", {1}},
                  {"token_embd.input_scale", {1}}, // ignored with warning (never fails badly-made GGUFs)
                  {"per_layer_token_embd.scale", {1}},
                  {"blk.0.ffn_gate_exps.scale", {8}}};
    TempDir dir;
    const GgufModel m = open_model(tiny.write(dir));
    const Qwen4Config c = Qwen4Config::from_gguf(m).value();
    Qwen4Weights w;
    const auto b = am::bind_qwen4_weights(m, c, w);
    REQUIRE_MESSAGE(b.ok(), b.error().message);
    CHECK(w.layers[0].gdn.qkv_gate.tensor == nullptr);
    CHECK(w.layers[0].gdn.qkv.scale == value(m, "blk.0.attn_qkv.scale"));
    CHECK(w.layers[0].gdn.gate.scale == value(m, "blk.0.attn_gate.scale"));
    CHECK(w.layers[0].gdn.qkv.scale != w.layers[0].gdn.gate.scale);
    CHECK(w.layers[0].gdn.out.scale == value(m, "blk.0.ssm_out.scale"));
    CHECK(w.layers[1].gdn.out.scale == 1.0f);
    CHECK(w.global.token_embd.scale == value(m, "token_embd.scale"));
    CHECK(w.global.ple_scale == value(m, "per_layer_token_embd.scale"));
    CHECK(w.moe[0].gate_scale == m.tensor("blk.0.ffn_gate_exps.scale"));

    // Unscaled F8_E4M3 PLE table (AngelSlim style) defaults to 1.0f cleanly.
    TinyModel unscaled_fp8;
    unscaled_fp8.types["per_layer_token_embd.weight"] = am::QuantType::F8_E4M3;
    const GgufModel mu = open_model(unscaled_fp8.write(dir, "unscaled_fp8.gguf"));
    Qwen4Weights wu;
    REQUIRE(am::bind_qwen4_weights(mu, Qwen4Config::from_gguf(mu).value(), wu).ok());
    CHECK(wu.global.ple_scale == 1.0f);
}

TEST_CASE("tensor errors name the tensor") {
    TinyModel tiny;
    SUBCASE("a stray .scale on a non-tensor-scaled matmul weight") {
        tiny.extra.push_back({"output.scale", {1}});
        check_fails(tiny, {"unknown tensor", "output.scale"});
    }
    SUBCASE("shape mismatch") {
        tiny.shapes["blk.0.ssm_out.weight"] = {64, 63};
        check_fails(tiny, {"blk.0.ssm_out.weight", "[64, 63]", "[64, 64]"});
    }
    SUBCASE("expert bank shape mismatch") {
        tiny.shapes["blk.2.ffn_down_exps.weight"] = {32, 64, 7};
        check_fails(tiny, {"blk.2.ffn_down_exps.weight"});
    }
    SUBCASE("unknown tensor") {
        tiny.extra.push_back({"blk.0.mystery.weight", {4}});
        check_fails(tiny, {"unknown tensor", "blk.0.mystery.weight"});
    }
    SUBCASE("missing tensor") {
        tiny.drop.insert("blk.3.indexer.k_norm.weight");
        check_fails(tiny, {"missing tensor", "blk.3.indexer.k_norm.weight"});
    }
    SUBCASE("unfused GDN in-projection loads cleanly") {
        tiny.drop.insert("blk.0.attn_qkv_gate.weight");
        tiny.extra.push_back({"blk.0.attn_qkv.weight", {64, 128}});
        tiny.extra.push_back({"blk.0.attn_gate.weight", {64, 64}});
        CHECK(load_error(tiny).empty());
    }
    SUBCASE("unfused HC down and inject loads cleanly") {
        tiny.drop.insert("blk.2.hc_ffn_down_inject.weight");
        tiny.extra.push_back({"blk.2.hc_ffn_down.weight", {128, 32}});
        tiny.extra.push_back({"blk.2.hc_ffn_inject.weight", {128, 2}});
        CHECK(load_error(tiny).empty());
    }
    SUBCASE("a norm that isn't F32") {
        tiny.types["blk.0.ssm_norm.weight"] = am::QuantType::F16;
        check_fails(tiny, {"blk.0.ssm_norm.weight", "F16", "expected F32"});
    }
    SUBCASE("a matmul weight of a type without GPU kernels") {
        tiny.types["blk.0.ssm_out.weight"] = am::QuantType::F8_E4M3;
        check_fails(tiny, {"blk.0.ssm_out.weight", "F8_E4M3"});
    }
    SUBCASE("a router that isn't F32 (it shares a matmul with the F32 shared-expert scale)") {
        tiny.types["blk.1.ffn_gate_inp.weight"] = am::QuantType::BF16;
        check_fails(tiny, {"blk.1.ffn_gate_inp.weight", "BF16", "expected F32"});
    }
    SUBCASE("an expert bank of a float type (the routed float matmul takes it)") {
        tiny.types["blk.2.ffn_up_exps.weight"] = am::QuantType::BF16;
        CHECK(load_error(tiny).empty());
    }
    SUBCASE("a matmul weight of F16 (the float matmul takes it)") {
        tiny.types["blk.0.ssm_out.weight"] = am::QuantType::F16;
        CHECK(load_error(tiny).empty());
    }
    SUBCASE("token embeddings of a type without a GPU gather") {
        tiny.types["token_embd.weight"] = am::QuantType::MXFP4;
        check_fails(tiny, {"token_embd.weight", "MXFP4", "gather"});
    }
    SUBCASE("token embeddings and PLE accept newly supported gather types") {
        for (am::QuantType q : {am::QuantType::Q4_0, am::QuantType::Q4_1, am::QuantType::Q2_0}) {
            TinyModel ok = tiny;
            ok.types["token_embd.weight"] = q;
            CHECK(load_error(ok).empty());
        }
        for (am::QuantType q : {am::QuantType::Q4_0, am::QuantType::Q4_1}) {
            TinyModel ok = tiny;
            ok.types["per_layer_token_embd.weight"] = q;
            CHECK(load_error(ok).empty());
        }
    }
    SUBCASE("the PLE table has fewer rows than the heads address") {
        tiny.shapes["per_layer_token_embd.weight"] = {32, 39};
        check_fails(tiny, {"per_layer_token_embd.weight", "40"});
    }
    SUBCASE("the PLE table has a type without a GPU row gather") {
        tiny.types["per_layer_token_embd.weight"] = am::QuantType::MXFP4;
        tiny.ints["qwen4exp.embedding_length_per_layer_input"] = 64;
        tiny.shapes["per_layer_token_embd.weight"] = {64, 48};
        check_fails(tiny, {"per_layer_token_embd.weight", "MXFP4", "no GPU row gather"});
    }
    SUBCASE("a Q2_0 PLE table narrower than one block is rejected at load") {
        tiny.types["per_layer_token_embd.weight"] = am::QuantType::Q2_0;
        TempDir dir;
        std::vector<std::string> paths{tiny.write(dir)};
        auto m = GgufModel::open(paths);
        REQUIRE_FALSE(m.ok());
        const std::string e = m.error().message;
        for (std::string_view n : {"per_layer_token_embd.weight", "Q2_0", "32", "64"})
            CHECK_MESSAGE(e.find(n) != std::string::npos, "'", n, "' not in: ", e);
    }
    SUBCASE("the PLE table has an odd row width") {
        // BF16 blocks are single values, so the parser accepts any width; the binder's even-width check is what
        // rejects an odd ple_head_dim (get_rows writes value pairs).
        tiny.types["per_layer_token_embd.weight"] = am::QuantType::BF16;
        tiny.ints["qwen4exp.embedding_length_per_layer_input"] = 33;
        tiny.shapes["per_layer_token_embd.weight"] = {33, 48};
        check_fails(tiny, {"per_layer_token_embd.weight", "BF16", "33", "multiple of 2"});
    }
    SUBCASE("a Q5_K PLE table narrower than one block is rejected at load") {
        // The GGUF parser rejects ne[0] that is not a whole number of blocks before the binder runs.
        tiny.types["per_layer_token_embd.weight"] = am::QuantType::Q5_K;
        tiny.ints["qwen4exp.embedding_length_per_layer_input"] = 128;
        tiny.shapes["per_layer_token_embd.weight"] = {128, 48};
        TempDir dir;
        std::vector<std::string> paths{tiny.write(dir)};
        auto m = GgufModel::open(paths);
        REQUIRE_FALSE(m.ok());
        const std::string e = m.error().message;
        for (std::string_view n : {"per_layer_token_embd.weight", "Q5_K", "128", "256"})
            CHECK_MESSAGE(e.find(n) != std::string::npos, "'", n, "' not in: ", e);
    }
    SUBCASE("MTP tensors without an MTP block") {
        tiny.extra.push_back({"blk.4.nextn.enorm.weight", {64}});
        check_fails(tiny, {"unknown tensor", "blk.4.nextn.enorm.weight"});
    }
}

TEST_CASE("dense FFN models parse and bind cleanly") {
    TinyModel tiny;
    tiny.ints["qwen4exp.expert_count"] = 0;
    tiny.drop.insert("qwen4exp.expert_used_count");
    tiny.ints["qwen4exp.feed_forward_length"] = 128;
    const Qwen4Config c = parse(tiny);
    CHECK(c.n_expert == 0);
    CHECK(c.dense_ffn == 128);
    CHECK(c.layers[0].ffn == FfnKind::Dense);

    TempDir dir;
    GgufModel m = open_model(tiny.write(dir));
    Qwen4Weights w;
    auto r = am::bind_qwen4_weights(m, c, w);
    REQUIRE_MESSAGE(r.ok(), r.error().message);
    CHECK(w.moe.empty());
    for (const am::LayerWeights& lw : w.layers) {
        CHECK_FALSE(lw.is_moe);
        CHECK(lw.dense_ffn.gate.tensor != nullptr);
        CHECK(lw.dense_ffn.up.tensor != nullptr);
        CHECK(lw.dense_ffn.down.tensor != nullptr);
    }
}

TEST_CASE("every tensor is bound to one role or ignored") {
    for (bool mtp : {false, true}) {
        CAPTURE(mtp);
        TinyModel tiny;
        tiny.mtp = mtp;
        TempDir dir;
        GgufModel m = open_model(tiny.write(dir));
        auto c = Qwen4Config::from_gguf(m);
        REQUIRE_MESSAGE(c.ok(), c.error().message);
        Qwen4Weights w;
        auto r = am::bind_qwen4_weights(m, c.value(), w);
        REQUIRE_MESSAGE(r.ok(), r.error().message);
        const std::vector<am::DenseWeight*>& dense = r.value();

        // 5 globals; per layer 6 HC, 5 FFN, plus 7 GDN or 10 QSA, plus 6 PLE on layer 1.
        CHECK(dense.size() == 5 + 3 * (6 + 5 + 7) + (6 + 5 + 10) + 6);
        std::multiset<std::string> bound;
        for (const am::DenseWeight* d : dense)
            bound.insert(d->tensor->name);
        for (const am::MoeLayerDesc& d : w.moe)
            for (const am::TensorInfo* t : {d.gate, d.up, d.down})
                bound.insert(t->name);
        bound.insert(w.global.ple_table->name);
        std::multiset<std::string> expected;
        for (const am::TensorInfo& t : m.tensors())
            if (!t.name.starts_with("blk.4."))
                expected.insert(t.name);
        CHECK(bound == expected);
    }
}

TEST_CASE("roles hold the right tensors") {
    TempDir dir;
    GgufModel m = open_model(TinyModel{}.write(dir));
    const Qwen4Config c = Qwen4Config::from_gguf(m).value();
    Qwen4Weights w;
    REQUIRE(am::bind_qwen4_weights(m, c, w).ok());

    CHECK(w.global.token_embd.tensor->name == "token_embd.weight");
    CHECK(w.global.output.tensor->name == "output.weight");
    CHECK(w.global.output_hc_down.tensor->name == "output_hc_down.weight");
    CHECK(w.global.ple_table->name == "per_layer_token_embd.weight");
    REQUIRE(w.layers.size() == 4);
    CHECK(w.layers[0].hc_attn.down_inject.tensor->name == "blk.0.hc_attn_down_inject.weight");
    CHECK(w.layers[0].hc_ffn.up.tensor->name == "blk.0.hc_ffn_up.weight");
    CHECK(w.layers[0].gdn.qkv_gate.tensor->name == "blk.0.attn_qkv_gate.weight");
    CHECK(w.layers[0].gdn.a.tensor->name == "blk.0.ssm_a");
    CHECK(w.layers[0].qsa.q.tensor == nullptr);
    CHECK(w.layers[0].ple.key.tensor == nullptr);
    CHECK(w.layers[1].ple.conv1d.tensor->name == "blk.1.ple_conv1d.weight");
    CHECK(w.layers[3].gdn.out.tensor == nullptr);
    CHECK(w.layers[3].qsa.out.tensor->name == "blk.3.attn_output.weight");
    CHECK(w.layers[3].qsa.index_k.tensor->name == "blk.3.indexer.k_proj.weight");
    CHECK(w.layers[2].ffn.shared_scale.tensor->name == "blk.2.ffn_gate_inp_shexp.weight");

    REQUIRE(w.moe.size() == 4);
    CHECK(w.moe[2].layer == 2);
    CHECK(w.moe[2].n_expert == 8);
    CHECK(w.moe[2].top_k == 2);
    CHECK(w.moe[2].glu_clamp == 0.0f);
    CHECK(w.moe[2].gate->name == "blk.2.ffn_gate_exps.weight");
    CHECK(w.moe[2].up->name == "blk.2.ffn_up_exps.weight");
    CHECK(w.moe[2].gate_up == nullptr);
    CHECK(w.moe[2].down->name == "blk.2.ffn_down_exps.weight");

    const am::kernels::WeightView v = w.layers[0].gdn.out.view();
    CHECK(v.type == am::QuantType::Q8_0);
    CHECK(v.n_in == 64);
    CHECK(v.n_out == 64);
    CHECK(v.row_bytes == 64 / 32 * 34);
}

TEST_CASE("KV and state sizes") {
    const Qwen4Config c = parse(TinyModel{});
    const am::KvGeometry g = c.kv_geometry(64);
    REQUIRE(g.groups.size() == 1);
    CHECK(g.groups[0] ==
          am::KvGroup{.n_layers = 1, .n_kv_heads = 2, .head_dim = 32, .side_raw_dim = 16, .side_pool_dim = 16});
    CHECK(g.page_tokens == 64);
    // F16: K and V are 2 KV heads x 32 each per cell; the indexer keeps a raw and a pooled 16-dim key.
    CHECK(am::KvPool::kv_page_stride_bytes(g) == 64 * 2 * (2 * 32) * 2);
    CHECK(am::KvPool::side_page_stride_bytes(g) == (64 + 64 / size_t(g.block_tokens)) * 16 * 2);
    // fp32 per GDN layer: 4 heads x 16 x 16 state, 3 x 128 conv history; three GDN layers.
    // PLE layer: (4 - 1) x 3 tokens of history over 2 x 64 channels.
    CHECK(c.state_bytes_per_slot() == 4 * (3 * (4 * 16 * 16 + 3 * 128) + 3 * 3 * 128));
    CHECK(c.state_bytes_per_slot() == 21504);
}

TEST_CASE("DenseArena lays weights out aligned, each followed by its zeroed matmul tail") {
    using am::DenseArena;
    // A float vector has no tail; a Q8_0 row of 2112 values (66 blocks of 34 bytes) is read up to 2304 values (72
    // blocks): 204 bytes, rounded up to whole 16-byte chunks.
    const DenseArena::Item vec = DenseArena::matrix(am::QuantType::F32, 10, 1);
    const DenseArena::Item q8 = DenseArena::matrix(am::QuantType::Q8_0, 2112, 4);
    CHECK(vec.bytes == 40);
    CHECK(vec.tail == 0);
    CHECK(q8.bytes == 4 * 66 * 34);
    CHECK(q8.tail == 224);
    CHECK(DenseArena::matrix(am::QuantType::Q8_0, 2048, 4).tail == 0);

    const std::vector<DenseArena::Item> items{vec, q8, vec};
    const DenseArena a = DenseArena::plan(items);
    REQUIRE(a.size() == 3);
    CHECK(a.offset(0) == 0);
    CHECK(a.offset(1) == DenseArena::kAlign);
    CHECK(a.offset(2) == (DenseArena::kAlign + q8.bytes + q8.tail + 255) / 256 * 256);
    CHECK(a.total_bytes() == a.offset(2) + vec.bytes);
    CHECK(a.item_bytes(1) == q8.bytes);
}
