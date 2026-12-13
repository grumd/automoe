// DFlash2 draft load: both published GGUFs, the config values and bytes, and negative cases on a tiny synthetic
// file. Load-only, no GPU.
#include "../support/gguf_writer.h"
#include "../support/test_env.h"
#include "model/qwen4/dflash_weights.h"
#include "tiny_dflash.h"
#include "tiny_model.h"

#include <array>
#include <cstdlib>
#include <doctest.h>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

using am::DflashConfig;
using am::DflashDraft;
using am::GgufModel;
using am::QuantType;
using am::test::TempDir;
using am::test::TinyDflash;

namespace {

GgufModel open_model(const std::string& path) {
    std::vector<std::string> paths{path};
    auto m = GgufModel::open(paths);
    REQUIRE_MESSAGE(m.ok(), m.error().message);
    return std::move(m).value();
}

// The first error of opening, config parsing and binding, or "" when all pass.
std::string load_error(const TinyDflash& tiny) {
    TempDir dir;
    std::vector<std::string> paths{tiny.write(dir)};
    auto m = GgufModel::open(paths);
    if (!m)
        return m.error().message;
    auto d = DflashDraft::load(m.value());
    return d ? std::string() : d.error().message;
}

void check_fails(const TinyDflash& tiny, std::initializer_list<std::string_view> needles) {
    const std::string e = load_error(tiny);
    REQUIRE_MESSAGE(!e.empty(), "expected an error mentioning ", *needles.begin());
    for (std::string_view n : needles)
        CHECK_MESSAGE(e.find(n) != std::string::npos, "'", n, "' not in: ", e);
}

// $AUTOMOE_TEST_MODEL_DIR/MTP/dflash-Qwen4-35B-A3B-<quant>.gguf. Unset skips; a set-but-missing file fails.
std::optional<std::filesystem::path> draft_file(std::string_view quant) {
    if (!am::test::env_set("AUTOMOE_TEST_MODEL_DIR")) {
        am::test::skip("AUTOMOE_TEST_MODEL_DIR is not set");
        return std::nullopt;
    }
    const std::filesystem::path dir(std::getenv("AUTOMOE_TEST_MODEL_DIR"));
    if (!std::filesystem::is_directory(dir)) {
        FAIL("AUTOMOE_TEST_MODEL_DIR is not a directory: ", dir.string());
        return std::nullopt;
    }
    const std::filesystem::path p = dir / "MTP" / ("dflash-Qwen4-35B-A3B-" + std::string(quant) + ".gguf");
    if (!std::filesystem::exists(p)) {
        FAIL("dflash draft not found: ", p.string(), " (check AUTOMOE_TEST_MODEL_DIR)");
        return std::nullopt;
    }
    return p;
}

QuantType type_of(const am::DenseWeight& w) {
    return w.tensor->type;
}

} // namespace

TEST_CASE("the published dflash drafts load") {
    for (const std::string_view quant : {"Q8_0", "Q4_K_M"}) {
        CAPTURE(quant);
        const auto path = draft_file(quant);
        if (!path)
            return;
        GgufModel model = open_model(path->string());
        CHECK(model.tensors().size() == 81);

        auto loaded = DflashDraft::load(model);
        REQUIRE_MESSAGE(loaded.ok(), loaded.error().message);
        const DflashDraft& draft = loaded.value();
        const DflashConfig& c = draft.config();

        CHECK(draft.n_tensor() == 81);
        CHECK(c.n_layer == 5);
        CHECK(c.n_embd == 2048);
        CHECK(c.n_ff == 6144);
        CHECK(c.n_ctx_train == 1048576);
        CHECK(c.rms_eps == doctest::Approx(1e-6));
        CHECK(c.n_head == 16);
        CHECK(c.n_head_kv == 2);
        CHECK(c.head_dim == 128);
        CHECK(c.q_dim() == 2048);
        CHECK(c.kv_dim() == 256);
        CHECK(c.rope_base == doctest::Approx(1e7));
        CHECK(c.rope_dims == 128);
        CHECK(c.rope_sections == std::array{64, 0, 0, 0});
        CHECK(c.n_swa == 2048);
        CHECK(c.causal);
        CHECK(c.block_size == 8);
        CHECK(c.conv_kernel == 2);
        CHECK(c.conv_group == 16);
        CHECK(c.conv_groups() == 128);
        CHECK(c.conv_proj_dim() == 512);
        CHECK(c.selector_rank == 256);
        CHECK(c.selector_top_k == 16);
        CHECK(c.logit_scale == doctest::Approx(1.0f));
        CHECK(c.final_logit_softcapping == 0);
        CHECK_FALSE(c.selector_softcap_post);
        CHECK(c.target_layers == std::vector<int>{20, 24, 28, 32, 36});
        CHECK(c.tap_dim() == 10240);
        CHECK(c.n_vocab == 248320);
        CHECK(c.mask_token == 248077);

        REQUIRE(draft.weights().layers.size() == 5);
        CHECK(type_of(draft.weights().fc) == (quant == "Q8_0" ? QuantType::Q8_0 : QuantType::Q4_K));
        CHECK(type_of(draft.weights().enc_output_norm) == QuantType::F32);
        CHECK(type_of(draft.weights().output_norm) == QuantType::F32);
        CHECK(type_of(draft.weights().selector_hidden) == (quant == "Q8_0" ? QuantType::Q8_0 : QuantType::Q4_K));
        CHECK(type_of(draft.weights().selector_predecessor) == (quant == "Q8_0" ? QuantType::Q8_0 : QuantType::Q4_K));
        CHECK(type_of(draft.weights().layers[0].attn_norm) == QuantType::F32);
        CHECK(type_of(draft.weights().layers[0].attn_conv_base) == QuantType::F32);
        CHECK(type_of(draft.weights().layers[0].ffn_conv_proj) ==
              (quant == "Q8_0" ? QuantType::Q8_0 : QuantType::Q4_K));
        if (quant == "Q4_K_M") {
            CHECK(type_of(draft.weights().layers[0].ffn_down) == QuantType::Q4_K);
            CHECK(type_of(draft.weights().layers[2].ffn_down) == QuantType::Q6_K);
            CHECK(type_of(draft.weights().layers[2].attn_v) == QuantType::Q6_K);
            CHECK(type_of(draft.weights().layers[4].ffn_down) == QuantType::Q6_K);
        } else {
            CHECK(type_of(draft.weights().layers[2].ffn_down) == QuantType::Q8_0);
        }

        const uint64_t expected = quant == "Q8_0" ? 420172800u : 229405696u;
        CHECK(draft.weight_bytes() == expected);

        std::map<QuantType, int> counts;
        for (const am::TensorInfo& t : model.tensors())
            ++counts[t.type];
        if (quant == "Q8_0") {
            CHECK(counts[QuantType::Q8_0] == 49);
            CHECK(counts[QuantType::F32] == 32);
        } else {
            CHECK(counts[QuantType::Q4_K] == 45);
            CHECK(counts[QuantType::Q6_K] == 4);
            CHECK(counts[QuantType::F32] == 32);
        }
    }
}

TEST_CASE("a qwen4exp main file is not a dflash draft") {
    TempDir dir;
    std::vector<std::string> paths{am::test::TinyModel{}.write(dir, "main.gguf")};
    auto m = GgufModel::open(paths);
    REQUIRE_MESSAGE(m.ok(), m.error().message);
    auto c = DflashConfig::from_gguf(m.value());
    REQUIRE_FALSE(c.ok());
    CHECK(c.error().message.find("qwen4exp") != std::string::npos);
}

TEST_CASE("a dflash draft cannot be a companion of a qwen4exp main") {
    TempDir dir;
    std::vector<std::string> paths{am::test::TinyModel{}.write(dir, "main.gguf"), TinyDflash{}.write(dir)};
    auto m = GgufModel::open(paths);
    REQUIRE_FALSE(m.ok());
    CHECK(m.error().message.find("general.architecture") != std::string::npos);
}

TEST_CASE("dflash config errors name the key") {
    TinyDflash tiny;
    SUBCASE("conv group does not divide the hidden size") {
        tiny.ints["dflash.conv_group_size"] = 10;
        check_fails(tiny, {"dflash.conv_group_size", "10"});
    }
    SUBCASE("mask token outside the vocab") {
        tiny.ints["tokenizer.ggml.mask_token_id"] = 40;
        check_fails(tiny, {"tokenizer.ggml.mask_token_id", "40"});
    }
    SUBCASE("zero sliding window") {
        tiny.ints["dflash.attention.sliding_window"] = 0;
        check_fails(tiny, {"dflash.attention.sliding_window"});
    }
    SUBCASE("a dense layer in the pattern") {
        tiny.swa_pattern = {true, false};
        check_fails(tiny, {"dflash.attention.sliding_window_pattern", "1"});
    }
    SUBCASE("non-causal attention") {
        tiny.causal = false;
        check_fails(tiny, {"dflash.attention.causal"});
    }
    SUBCASE("selector top-k does not fit the hidden size") {
        tiny.ints["dflash.selector_top_k"] = 64;
        check_fails(tiny, {"dflash.selector_top_k", "64"});
    }
    SUBCASE("rope dimensions disagree with the sections") {
        tiny.ints["dflash.rope.dimension_count"] = 12;
        check_fails(tiny, {"dflash.rope.dimension_count"});
    }
    SUBCASE("target layers are not increasing") {
        tiny.target_layers = {5, 3};
        check_fails(tiny, {"dflash.target_layers", "increasing"});
    }
    SUBCASE("no target layers") {
        tiny.target_layers.clear();
        check_fails(tiny, {"dflash.target_layers"});
    }
    SUBCASE("a KV head count that does not divide the query heads") {
        tiny.ints["dflash.attention.head_count_kv"] = 3;
        check_fails(tiny, {"dflash.attention.head_count"});
    }
    SUBCASE("value and key head dims differ") {
        tiny.ints["dflash.attention.value_length"] = 8;
        check_fails(tiny, {"dflash.attention.value_length"});
    }
}

TEST_CASE("dflash tensor errors name the tensor") {
    TinyDflash tiny;
    SUBCASE("missing layer tensor") {
        tiny.drop.insert("blk.1.ffn_up.weight");
        check_fails(tiny, {"blk.1.ffn_up.weight", "missing"});
    }
    SUBCASE("missing global tensor") {
        tiny.drop.insert("selector_successor.weight");
        check_fails(tiny, {"selector_successor.weight", "missing"});
    }
    SUBCASE("a matmul weight of the wrong type") {
        tiny.types["blk.0.attn_q.weight"] = QuantType::F16;
        check_fails(tiny, {"blk.0.attn_q.weight", "Q8_0, Q4_K or Q6_K"});
    }
    SUBCASE("a norm of the wrong type") {
        tiny.types["blk.1.attn_norm.weight"] = QuantType::Q8_0;
        check_fails(tiny, {"blk.1.attn_norm.weight", "F32"});
    }
    SUBCASE("a wrong shape") {
        tiny.shapes["blk.1.ffn_down.weight"] = {64, 128};
        check_fails(tiny, {"blk.1.ffn_down.weight", "shape"});
    }
    SUBCASE("a selector with the wrong vocab") {
        tiny.shapes["selector_predecessor.weight"] = {32, 31};
        check_fails(tiny, {"selector_predecessor.weight", "shape"});
    }
    SUBCASE("its own token embeddings") {
        tiny.extra.push_back({"token_embd.weight", QuantType::Q8_0, {64, 32}});
        check_fails(tiny, {"token_embd.weight", "target"});
    }
    SUBCASE("its own LM head") {
        tiny.extra.push_back({"output.weight", QuantType::Q8_0, {64, 32}});
        check_fails(tiny, {"output.weight", "target"});
    }
    SUBCASE("a d2t map") {
        tiny.extra.push_back({"d2t", QuantType::I64, {32}});
        check_fails(tiny, {"d2t", "target"});
    }
    SUBCASE("an unknown tensor") {
        tiny.extra.push_back({"blk.0.bogus.weight", QuantType::Q8_0, {64, 64}});
        check_fails(tiny, {"blk.0.bogus.weight", "unknown"});
    }
}

TEST_CASE("a duplicate tensor is rejected at open") {
    TempDir dir;
    am::test::GgufWriter w = TinyDflash{}.writer();
    w.tensor("fc.weight", QuantType::Q8_0, {TinyDflash::tap_dim, TinyDflash::n_embd});
    const std::string dup = dir.file("dup.gguf");
    w.write(dup);
    std::vector<std::string> paths{dup};
    auto m = GgufModel::open(paths);
    REQUIRE_FALSE(m.ok());
    CHECK(m.error().message.find("duplicate tensor 'fc.weight'") != std::string::npos);
}

TEST_CASE("the tiny synthetic draft loads") {
    TempDir dir;
    std::vector<std::string> paths{TinyDflash{}.write(dir)};
    auto m = GgufModel::open(paths);
    REQUIRE_MESSAGE(m.ok(), m.error().message);
    auto d = DflashDraft::load(m.value());
    REQUIRE_MESSAGE(d.ok(), d.error().message);
    CHECK(d.value().n_tensor() == 2 * 15 + 6);
    CHECK(d.value().config().tap_dim() == TinyDflash::tap_dim);
    CHECK(d.value().weight_bytes() > 0);
}
