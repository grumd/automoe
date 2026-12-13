// The mmproj companion's config and weights: the 3 reference projectors and tiny synthetic files. No GPU.
#include "../support/gguf_writer.h"
#include "../support/test_env.h"
#include "model/qwen4/qwen4_config.h"
#include "model/qwen4/vision/vision_config.h"
#include "model/qwen4/vision/vision_weights.h"
#include "tiny_model.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <doctest.h>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using am::GgufModel;
using am::GgufType;
using am::QuantType;
using am::test::GgufWriter;
using am::test::TempDir;
using am::test::TinyModel;

namespace {

namespace fs = std::filesystem;

struct Projector {
    std::string name;
    std::string path;
};

// The reference mmprojs: BF16 and F16 next to the snapshot, Q8_0 from AUTOMOE_TEST_VISION_Q8_MMPROJ.
std::optional<std::vector<Projector>> reference_projectors() {
    if (!am::test::env_set("AUTOMOE_TEST_MODEL_DIR"))
        return std::nullopt;
    const fs::path dir(std::getenv("AUTOMOE_TEST_MODEL_DIR"));
    if (!fs::is_directory(dir))
        FAIL("AUTOMOE_TEST_MODEL_DIR is not a directory: ", dir.string());
    std::vector<Projector> out;
    for (const char* name : {"BF16", "F16"}) {
        const fs::path p = dir / ("mmproj-" + std::string(name) + ".gguf");
        if (!fs::exists(p))
            FAIL("reference projector not found: ", p.string(), " (check AUTOMOE_TEST_MODEL_DIR)");
        out.push_back({name, p.string()});
    }
    if (am::test::env_set("AUTOMOE_TEST_VISION_Q8_MMPROJ")) {
        const fs::path p(std::getenv("AUTOMOE_TEST_VISION_Q8_MMPROJ"));
        if (!fs::exists(p))
            FAIL("Q8_0 projector not found: ", p.string(), " (check AUTOMOE_TEST_VISION_Q8_MMPROJ)");
        out.push_back({"Q8_0", p.string()});
    } else {
        MESSAGE("[SKIP] AUTOMOE_TEST_VISION_Q8_MMPROJ is not set; the Q8_0 projector is not tested");
    }
    return out;
}

std::string reference_main() {
    const fs::path p =
        fs::path(std::getenv("AUTOMOE_TEST_MODEL_DIR")) / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
    if (!fs::exists(p))
        FAIL("reference model file not found: ", p.string());
    return p.string();
}

GgufModel open_pair(const TinyModel& tiny, const GgufWriter& mm, const TempDir& dir) {
    const std::string main = tiny.write(dir);
    mm.write(dir.file("mmproj.gguf"));
    std::vector<std::string> paths{main, dir.file("mmproj.gguf")};
    auto r = GgufModel::open(paths);
    REQUIRE_MESSAGE(r.ok(), r.error().message);
    return std::move(r).value();
}

// A metadata-only mmproj whose values make Config::from_mmproj pass against TinyModel (n_embd 64).
struct Meta {
    std::string projector = "qwen3vl_merger";
    int block_count = 27;
    int hidden = 1152;
    int ffn = 4304;
    int heads = 16;
    int patch = 16;
    int image_size = 768;
    int merge = 2;
    float eps = 1e-6f;
    std::array<float, 3> mean{0.5f, 0.5f, 0.5f};
    std::array<float, 3> std{0.5f, 0.5f, 0.5f};
    bool gelu = true;
    int projection = 64;
    std::vector<uint8_t> deepstack = std::vector<uint8_t>(27, 0);
};

GgufWriter metadata_mmproj(const Meta& v) {
    GgufWriter w;
    w.str("general.architecture", "clip");
    w.str("general.type", "mmproj");
    w.scalar<uint8_t>("clip.has_vision_encoder", GgufType::Bool, 1);
    w.str("clip.projector_type", v.projector);
    w.u32("clip.vision.block_count", uint32_t(v.block_count));
    w.u32("clip.vision.embedding_length", uint32_t(v.hidden));
    w.u32("clip.vision.feed_forward_length", uint32_t(v.ffn));
    w.u32("clip.vision.attention.head_count", uint32_t(v.heads));
    w.u32("clip.vision.patch_size", uint32_t(v.patch));
    w.u32("clip.vision.image_size", uint32_t(v.image_size));
    w.u32("clip.vision.spatial_merge_size", uint32_t(v.merge));
    w.scalar<float>("clip.vision.attention.layer_norm_epsilon", GgufType::F32, v.eps);
    w.array<float>("clip.vision.image_mean", GgufType::F32, {v.mean[0], v.mean[1], v.mean[2]});
    w.array<float>("clip.vision.image_std", GgufType::F32, {v.std[0], v.std[1], v.std[2]});
    w.scalar<uint8_t>("clip.use_gelu", GgufType::Bool, v.gelu ? 1 : 0);
    w.u32("clip.vision.projection_dim", uint32_t(v.projection));
    w.array<uint8_t>("clip.vision.is_deepstack_layers", GgufType::Bool, v.deepstack);
    return w;
}

void check_config_fails(const GgufWriter& mm, std::initializer_list<std::string_view> needles) {
    TempDir dir;
    GgufModel m = open_pair(TinyModel{}, mm, dir);
    auto c = am::vision::Config::from_mmproj(m);
    REQUIRE_FALSE(c.ok());
    for (std::string_view n : needles)
        CHECK_MESSAGE(c.error().message.find(n) != std::string::npos, "'", n, "' not in: ", c.error().message);
}

// A tiny projector matching TinyModel's 64-wide text model. Hidden 32, FFN 64, 2 blocks: the tensor shapes
// exercise every role with matmuls wide enough for Q8_0's 32-element blocks.
am::vision::Config tiny_config(int blocks = 2) {
    am::vision::Config c;
    c.projector_type = "qwen3vl_merger";
    c.block_count = blocks;
    c.hidden = 32;
    c.ffn = 64;
    c.n_head = 2;
    c.head_dim = 16;
    c.patch = 2;
    c.image_size = 4;
    c.position_grid = 2;
    c.spatial_merge = 2;
    c.eps = 1e-6f;
    c.use_gelu = true;
    c.projection_dim = 64;
    return c;
}

void erase_tensor(GgufWriter& w, std::string_view name) {
    const auto it =
        std::find_if(w.tensors.begin(), w.tensors.end(), [&](const GgufWriter::Tensor& t) { return t.name == name; });
    REQUIRE(it != w.tensors.end());
    w.tensors.erase(it);
}

GgufWriter tiny_mmproj(int blocks = 2) {
    GgufWriter w;
    w.str("general.architecture", "clip");
    w.str("general.type", "mmproj");
    w.scalar<uint8_t>("clip.has_vision_encoder", GgufType::Bool, 1);
    w.str("clip.projector_type", "qwen3vl_merger");
    using Q = QuantType;
    w.tensor("v.patch_embd.weight", Q::F32, {2, 2, 3, 32});
    w.tensor("v.patch_embd.weight.1", Q::F16, {2, 2, 3, 32});
    w.tensor("v.patch_embd.bias", Q::F32, {32});
    w.tensor("v.position_embd.weight", Q::F32, {32, 4});
    for (int il = 0; il < blocks; ++il) {
        const auto n = [&](const char* part) { return "v.blk." + std::to_string(il) + "." + part; };
        w.tensor(n("ln1.weight"), Q::F32, {32});
        w.tensor(n("ln1.bias"), Q::F32, {32});
        w.tensor(n("ln2.weight"), Q::F32, {32});
        w.tensor(n("ln2.bias"), Q::F32, {32});
        w.tensor(n("attn_qkv.weight"), Q::Q8_0, {32, 96});
        w.tensor(n("attn_qkv.bias"), Q::F32, {96});
        w.tensor(n("attn_out.weight"), Q::F16, {32, 32});
        w.tensor(n("attn_out.bias"), Q::F32, {32});
        w.tensor(n("ffn_up.weight"), Q::BF16, {32, 64});
        w.tensor(n("ffn_up.bias"), Q::F32, {64});
        w.tensor(n("ffn_down.weight"), Q::Q8_0, {64, 32});
        w.tensor(n("ffn_down.bias"), Q::F32, {32});
    }
    w.tensor("v.post_ln.weight", Q::F32, {32});
    w.tensor("v.post_ln.bias", Q::F32, {32});
    w.tensor("mm.0.weight", Q::BF16, {128, 128});
    w.tensor("mm.0.bias", Q::F32, {128});
    w.tensor("mm.2.weight", Q::Q8_0, {128, 64});
    w.tensor("mm.2.bias", Q::F32, {64});
    return w;
}

void check_bind_fails(const TinyModel& tiny, const GgufWriter& mm, const am::vision::Config& config,
                      std::initializer_list<std::string_view> needles) {
    TempDir dir;
    GgufModel m = open_pair(tiny, mm, dir);
    am::vision::Weights weights;
    auto r = am::vision::bind_vision_weights(m, config, weights);
    REQUIRE_FALSE(r.ok());
    for (std::string_view n : needles)
        CHECK_MESSAGE(r.error().message.find(n) != std::string::npos, "'", n, "' not in: ", r.error().message);
}

void check_bind_fails(const TinyModel& tiny, const GgufWriter& mm, std::initializer_list<std::string_view> needles) {
    check_bind_fails(tiny, mm, tiny_config(), needles);
}

} // namespace

TEST_CASE("the three reference projectors: config and weights") {
    const auto projectors = reference_projectors();
    if (!projectors) {
        am::test::skip("AUTOMOE_TEST_MODEL_DIR is not set");
        return;
    }
    const std::string main = reference_main();

    for (const Projector& p : *projectors) {
        CAPTURE(p.name);
        std::vector<std::string> paths{main, p.path};
        auto opened = GgufModel::open(paths);
        REQUIRE_MESSAGE(opened.ok(), opened.error().message);
        const GgufModel& m = opened.value();
        REQUIRE(m.has_mmproj());
        CHECK(m.mmproj_file() == int(m.files().size()) - 1); // the main set is a split: 2 parts, then the mmproj
        CHECK(m.arch() == "qwen4exp");

        // The 334 tensors are all in the mmproj file and are all v.* / mm.*.
        size_t n_tensors = 0;
        uint64_t tensor_bytes = 0;
        std::map<QuantType, int> types;
        for (const am::TensorInfo& t : m.tensors()) {
            if (t.file_index != m.mmproj_file())
                continue;
            ++n_tensors;
            tensor_bytes += t.bytes;
            ++types[t.type];
            CHECK((t.name.starts_with("v.") || t.name.starts_with("mm.")));
        }
        CHECK(n_tensors == 334);
        CHECK(m.tensor("v.patch_embd.weight")->file_index == m.mmproj_file());
        CHECK(m.tensor("mm.2.weight")->file_index == m.mmproj_file());

        const uint64_t want_bytes = p.name == "BF16" ? 902802368 : p.name == "F16" ? 899263424 : 614174528;
        CHECK(tensor_bytes == want_bytes);
        if (p.name == "BF16") {
            CHECK(types[QuantType::BF16] == 110);
            CHECK(types[QuantType::F32] == 224);
        } else if (p.name == "F16") {
            CHECK(types[QuantType::F16] == 112);
            CHECK(types[QuantType::F32] == 222);
        } else {
            CHECK(types[QuantType::Q8_0] == 83);
            CHECK(types[QuantType::F16] == 27);
            CHECK(types[QuantType::F32] == 224);
        }

        auto config = am::vision::Config::from_mmproj(m);
        REQUIRE_MESSAGE(config.ok(), config.error().message);
        const am::vision::Config& c = config.value();
        CHECK(c.projector_type == "qwen3vl_merger");
        CHECK(c.block_count == 27);
        CHECK(c.hidden == 1152);
        CHECK(c.ffn == 4304);
        CHECK(c.n_head == 16);
        CHECK(c.head_dim == 72);
        CHECK(c.patch == 16);
        CHECK(c.image_size == 768);
        CHECK(c.position_grid == 48);
        CHECK(c.position_count() == 2304);
        CHECK(c.spatial_merge == 2);
        CHECK(c.eps == doctest::Approx(1e-6));
        CHECK(c.image_mean == std::array<float, 3>{0.5f, 0.5f, 0.5f});
        CHECK(c.image_std == std::array<float, 3>{0.5f, 0.5f, 0.5f});
        CHECK(c.use_gelu);
        CHECK(c.projection_dim == 2048);

        am::vision::Weights weights;
        auto bound = am::vision::bind_vision_weights(m, c, weights);
        REQUIRE_MESSAGE(bound.ok(), bound.error().message);
        CHECK(bound.value().size() == 334);
        CHECK(weights.blocks.size() == 27);
        uint64_t bound_bytes = 0;
        for (const am::vision::Weight* w : bound.value())
            bound_bytes += w->tensor->bytes;
        CHECK(bound_bytes == tensor_bytes);

        // The F16 file stores the two patch conv kernels in F16; the others keep them F32.
        const QuantType patch_type = p.name == "F16" ? QuantType::F16 : QuantType::F32;
        CHECK(weights.patch_embd[0].tensor->type == patch_type);
        CHECK(weights.patch_embd[1].tensor->type == patch_type);
        CHECK(weights.patch_embd[0].tensor->ne == std::array<int64_t, 4>{16, 16, 3, 1152});
        CHECK(weights.position_embd.tensor->ne == std::array<int64_t, 4>{1152, 2304, 1, 1});
        CHECK(weights.blocks[26].attn_qkv_weight.tensor->ne == std::array<int64_t, 4>{1152, 3456, 1, 1});
        CHECK(weights.mm0_weight.tensor->ne == std::array<int64_t, 4>{4608, 4608, 1, 1});
        CHECK(weights.mm2_weight.tensor->ne == std::array<int64_t, 4>{4608, 2048, 1, 1});
    }
}

TEST_CASE("a second mmproj fails and a lone mmproj is not a text model") {
    const auto projectors = reference_projectors();
    if (!projectors || projectors->size() < 2) {
        am::test::skip("AUTOMOE_TEST_MODEL_DIR and two projectors are required");
        return;
    }
    const std::string main = reference_main();
    std::vector<std::string> two{main, (*projectors)[0].path, (*projectors)[1].path};
    auto r = GgufModel::open(two);
    REQUIRE_FALSE(r.ok());
    CHECK(r.error().message.find("more than one mmproj") != std::string::npos);
    CHECK(r.error().message.find((*projectors)[0].path) != std::string::npos);
    CHECK(r.error().message.find((*projectors)[1].path) != std::string::npos);

    // A projector alone is not a text model: GgufModel opens it (arch clip), the model layer rejects it.
    std::vector<std::string> lone{(*projectors)[0].path};
    auto l = GgufModel::open(lone);
    REQUIRE_MESSAGE(l.ok(), l.error().message);
    auto c = am::Qwen4Config::from_gguf(l.value());
    REQUIRE_FALSE(c.ok());
    CHECK(c.error().message.find((*projectors)[0].path) != std::string::npos);
    CHECK(c.error().message.find("clip") != std::string::npos);
    CHECK(c.error().message.find("qwen4exp") != std::string::npos);
}

TEST_CASE("config values are validated against the mmproj metadata") {
    const GgufWriter valid = metadata_mmproj(Meta{});
    SUBCASE("the valid metadata parses") {
        TempDir dir;
        GgufModel m = open_pair(TinyModel{}, valid, dir);
        auto c = am::vision::Config::from_mmproj(m);
        REQUIRE_MESSAGE(c.ok(), c.error().message);
        CHECK(c.value().projection_dim == 64);
    }
    SUBCASE("another projector") {
        Meta v;
        v.projector = "llava";
        check_config_fails(metadata_mmproj(v), {"clip.projector_type", "llava", "qwen3vl_merger"});
    }
    SUBCASE("the wrong block count") {
        Meta v;
        v.block_count = 26;
        check_config_fails(metadata_mmproj(v), {"clip.vision.block_count", "26", "27"});
    }
    SUBCASE("the wrong hidden width") {
        Meta v;
        v.hidden = 1024;
        check_config_fails(metadata_mmproj(v), {"clip.vision.embedding_length", "1024", "1152"});
    }
    SUBCASE("the wrong FFN width") {
        Meta v;
        v.ffn = 4096;
        check_config_fails(metadata_mmproj(v), {"clip.vision.feed_forward_length", "4096", "4304"});
    }
    SUBCASE("the wrong head count") {
        Meta v;
        v.heads = 12;
        check_config_fails(metadata_mmproj(v), {"clip.vision.attention.head_count", "12", "16"});
    }
    SUBCASE("the wrong patch size") {
        Meta v;
        v.patch = 8;
        check_config_fails(metadata_mmproj(v), {"clip.vision.patch_size", "8", "16"});
    }
    SUBCASE("the wrong image size") {
        Meta v;
        v.image_size = 1024;
        check_config_fails(metadata_mmproj(v), {"clip.vision.image_size", "1024", "768"});
    }
    SUBCASE("the wrong spatial merge") {
        Meta v;
        v.merge = 4;
        check_config_fails(metadata_mmproj(v), {"clip.vision.spatial_merge_size", "4", "2"});
    }
    SUBCASE("the wrong layer norm epsilon") {
        Meta v;
        v.eps = 1e-5f;
        check_config_fails(metadata_mmproj(v), {"layer_norm_epsilon"});
    }
    SUBCASE("the wrong image mean") {
        Meta v;
        v.mean = {0.5f, 0.25f, 0.5f};
        check_config_fails(metadata_mmproj(v), {"clip.vision.image_mean", "0.25", "0.5"});
    }
    SUBCASE("the wrong image std") {
        Meta v;
        v.std = {1.0f, 1.0f, 1.0f};
        check_config_fails(metadata_mmproj(v), {"clip.vision.image_std", "[1, 1, 1]"});
    }
    SUBCASE("GELU turned off") {
        Meta v;
        v.gelu = false;
        check_config_fails(metadata_mmproj(v), {"clip.use_gelu", "false"});
    }
    SUBCASE("a projection width that differs from the text model") {
        Meta v;
        v.projection = 2048;
        check_config_fails(metadata_mmproj(v), {"clip.vision.projection_dim", "2048", "64"});
    }
    SUBCASE("deepstack") {
        Meta v;
        v.deepstack[5] = 1;
        check_config_fails(metadata_mmproj(v), {"is_deepstack_layers", "block 5", "deepstack"});
    }
    SUBCASE("a deepstack mask of the wrong length") {
        Meta v;
        v.deepstack.resize(26);
        check_config_fails(metadata_mmproj(v), {"is_deepstack_layers", "26", "27"});
    }
    SUBCASE("no companion at all") {
        TempDir dir;
        std::vector<std::string> paths{TinyModel{}.write(dir)};
        auto m = GgufModel::open(paths);
        REQUIRE_MESSAGE(m.ok(), m.error().message);
        auto c = am::vision::Config::from_mmproj(m.value());
        REQUIRE_FALSE(c.ok());
        CHECK(c.error().message.find("no mmproj") != std::string::npos);
    }
}

TEST_CASE("the tiny projector binds every role") {
    TempDir dir;
    GgufModel m = open_pair(TinyModel{}, tiny_mmproj(), dir);
    am::vision::Weights w;
    auto r = am::vision::bind_vision_weights(m, tiny_config(), w);
    REQUIRE_MESSAGE(r.ok(), r.error().message);
    // 4 patch/position + 2 blocks x 12 + 2 post-LN + 4 merger.
    CHECK(r.value().size() == 4 + 2 * 12 + 6);
    CHECK(w.patch_embd[0].tensor->name == "v.patch_embd.weight");
    CHECK(w.patch_embd[1].tensor->type == QuantType::F16);
    CHECK(w.blocks[0].attn_qkv_weight.tensor->type == QuantType::Q8_0);
    CHECK(w.blocks[1].ffn_up_weight.tensor->type == QuantType::BF16);
    CHECK(w.mm2_bias.tensor->name == "mm.2.bias");
    CHECK(w.mm2_weight.tensor->ne == std::array<int64_t, 4>{128, 64, 1, 1});
    for (const am::vision::Weight* x : r.value())
        CHECK(x->tensor->file_index == 1);
}

TEST_CASE("tensor errors name the tensor") {
    SUBCASE("a missing tensor") {
        GgufWriter mm = tiny_mmproj();
        erase_tensor(mm, "v.blk.0.ln1.weight");
        check_bind_fails(TinyModel{}, mm, {"missing tensor", "v.blk.0.ln1.weight"});
    }
    SUBCASE("a wrong shape") {
        GgufWriter mm = tiny_mmproj();
        for (auto& t : mm.tensors)
            if (t.name == "v.blk.1.ffn_down.weight")
                t.ne = {64, 16};
        check_bind_fails(TinyModel{}, mm, {"v.blk.1.ffn_down.weight", "[64, 16]", "[64, 32]"});
    }
    SUBCASE("a norm that is not F32") {
        GgufWriter mm = tiny_mmproj();
        for (auto& t : mm.tensors)
            if (t.name == "v.blk.0.ln2.weight")
                t.type = uint32_t(QuantType::F16);
        check_bind_fails(TinyModel{}, mm, {"v.blk.0.ln2.weight", "F16", "expected F32"});
    }
    SUBCASE("a matmul of F32") {
        GgufWriter mm = tiny_mmproj();
        for (auto& t : mm.tensors)
            if (t.name == "v.blk.0.attn_out.weight")
                t.type = uint32_t(QuantType::F32);
        check_bind_fails(TinyModel{}, mm, {"v.blk.0.attn_out.weight", "F32", "BF16, F16 or Q8_0"});
    }
    SUBCASE("a matmul of a quantized type the tower does not take") {
        GgufWriter mm = tiny_mmproj();
        for (auto& t : mm.tensors)
            if (t.name == "mm.2.weight")
                t.type = uint32_t(QuantType::Q4_0);
        check_bind_fails(TinyModel{}, mm, {"mm.2.weight", "Q4_0"});
    }
    SUBCASE("a patch kernel of Q8_0") {
        GgufWriter mm = tiny_mmproj();
        for (auto& t : mm.tensors)
            if (t.name == "v.patch_embd.weight") {
                t.ne = {32, 32, 3, 32};
                t.type = uint32_t(QuantType::Q8_0);
            }
        am::vision::Config config = tiny_config();
        config.patch = 32;
        check_bind_fails(TinyModel{}, mm, config, {"v.patch_embd.weight", "Q8_0", "F32, F16 or BF16"});
    }
    SUBCASE("an unknown tensor in the mmproj") {
        GgufWriter mm = tiny_mmproj();
        mm.tensor("v.mystery.weight", QuantType::F32, {32});
        check_bind_fails(TinyModel{}, mm, {"unknown tensor", "v.mystery.weight"});
    }
    SUBCASE("a tensor from the main file") {
        TinyModel tiny;
        tiny.extra.push_back({"v.post_ln.weight", {32}});
        GgufWriter mm = tiny_mmproj();
        erase_tensor(mm, "v.post_ln.weight");
        check_bind_fails(tiny, mm, {"v.post_ln.weight", "not in the mmproj"});
    }
    SUBCASE("no mmproj companion") {
        TempDir dir;
        std::vector<std::string> paths{TinyModel{}.write(dir)};
        auto m = GgufModel::open(paths);
        REQUIRE_MESSAGE(m.ok(), m.error().message);
        am::vision::Weights w;
        auto r = am::vision::bind_vision_weights(m.value(), tiny_config(), w);
        REQUIRE_FALSE(r.ok());
        CHECK(r.error().message.find("no mmproj") != std::string::npos);
    }
}

TEST_CASE("the text model keeps its own tokenizer metadata") {
    TempDir dir;
    GgufWriter text;
    text.str("general.architecture", "qwen4exp");
    text.str_array("tokenizer.ggml.tokens", {"a", "b", "c"});
    text.str("tokenizer.chat_template", "text-template");
    text.tensor("token_embd.weight", QuantType::F32, {8, 4});
    text.write(dir.file("text.gguf"));

    GgufWriter mm;
    mm.str("general.architecture", "clip");
    mm.str("general.type", "mmproj");
    mm.scalar<uint8_t>("clip.has_vision_encoder", GgufType::Bool, 1);
    mm.str_array("tokenizer.ggml.tokens", {"x", "y"});
    mm.str("tokenizer.chat_template", "mmproj-template");
    mm.write(dir.file("mmproj.gguf"));

    std::vector<std::string> paths{dir.file("text.gguf"), dir.file("mmproj.gguf")};
    auto r = GgufModel::open(paths);
    REQUIRE_MESSAGE(r.ok(), r.error().message);
    CHECK(r.value().strs("tokenizer.ggml.tokens").value() == std::vector<std::string>{"a", "b", "c"});
    CHECK(r.value().str("tokenizer.chat_template").value() == "text-template");
    CHECK(r.value().mmproj_meta().strs("tokenizer.ggml.tokens").value() == std::vector<std::string>{"x", "y"});
}
