// The NemoChonk (Pixtral) mmproj companion's config and weights: metadata validation and tiny synthetic files.
// No GPU.
#include "../support/gguf_writer.h"
#include "model/nemochonk/vision/vision_config.h"
#include "model/nemochonk/vision/vision_weights.h"

#include <algorithm>
#include <array>
#include <doctest.h>
#include <string>
#include <string_view>
#include <vector>

using am::GgufModel;
using am::GgufType;
using am::QuantType;
using am::test::GgufWriter;
using am::test::TempDir;

namespace {

struct MainModel {
    explicit MainModel(int64_t e = 3072) : embd(e) {}
    int64_t embd = 3072;
    std::vector<std::pair<std::string, std::vector<int64_t>>> extra;

    std::string write(const TempDir& dir) const {
        GgufWriter w;
        w.str("general.architecture", "nemochonk");
        w.u32("nemochonk.embedding_length", uint32_t(embd));
        for (const auto& [name, ne] : extra)
            w.tensor(name, QuantType::F32, ne);
        const std::string path = dir.file("main.gguf");
        w.write(path);
        return path;
    }
};

GgufModel open_pair(const MainModel& main, const GgufWriter& mm, const TempDir& dir) {
    const std::string text = main.write(dir);
    mm.write(dir.file("mmproj.gguf"));
    std::vector<std::string> paths{text, dir.file("mmproj.gguf")};
    auto r = GgufModel::open(paths);
    REQUIRE_MESSAGE(r.ok(), r.error().message);
    return std::move(r).value();
}

struct Meta {
    std::string projector = "pixtral";
    int block_count = 30;
    int hidden = 2048;
    int ffn = 6144;
    int heads = 16;
    int patch = 14;
    int image_size = 1540;
    int preproc = 1540;
    int merge = 2;
    float eps = 1e-5f;
    float rope = 10000.0f;
    std::array<float, 3> mean{0.48145466f, 0.4578275f, 0.40821073f};
    std::array<float, 3> std{0.26862954f, 0.26130258f, 0.27577711f};
    bool use_silu = true;
    bool use_gelu = false;
    std::string resize_algo = "bicubic_opencv";
    int projection = 3072;
    bool rope_nested = false;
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
    w.u32("clip.vision.preproc_image_size", uint32_t(v.preproc));
    w.u32("clip.vision.spatial_merge_size", uint32_t(v.merge));
    w.scalar<float>("clip.vision.attention.layer_norm_epsilon", GgufType::F32, v.eps);
    w.scalar<float>(v.rope_nested ? "clip.vision.rope.freq_base" : "clip.rope.freq_base", GgufType::F32, v.rope);
    w.array<float>("clip.vision.image_mean", GgufType::F32, {v.mean[0], v.mean[1], v.mean[2]});
    w.array<float>("clip.vision.image_std", GgufType::F32, {v.std[0], v.std[1], v.std[2]});
    w.scalar<uint8_t>("clip.use_silu", GgufType::Bool, v.use_silu ? 1 : 0);
    if (v.use_gelu)
        w.scalar<uint8_t>("clip.use_gelu", GgufType::Bool, 1);
    w.str("clip.vision.image_resize_algo", v.resize_algo);
    w.u32("clip.vision.projection_dim", uint32_t(v.projection));
    return w;
}

void check_config_fails(const GgufWriter& mm, std::initializer_list<std::string_view> needles,
                        int64_t text_embd = 3072) {
    TempDir dir;
    GgufModel m = open_pair(MainModel(text_embd), mm, dir);
    auto c = am::nemochonk::vision::Config::from_mmproj(m);
    REQUIRE_FALSE(c.ok());
    for (std::string_view n : needles)
        CHECK_MESSAGE(c.error().message.find(n) != std::string::npos, "'", n, "' not in: ", c.error().message);
}

am::nemochonk::vision::Config tiny_config(int blocks = 2) {
    am::nemochonk::vision::Config c;
    c.projector_type = "pixtral";
    c.block_count = blocks;
    c.hidden = 32;
    c.ffn = 64;
    c.n_head = 2;
    c.head_dim = 16;
    c.patch = 2;
    c.image_size = 8;
    c.max_image_size = 8;
    c.spatial_merge = 2;
    c.eps = 1e-5f;
    c.rope_theta = 10000.0f;
    c.image_mean = {0.48145466f, 0.4578275f, 0.40821073f};
    c.image_std = {0.26862954f, 0.26130258f, 0.27577711f};
    c.use_silu = true;
    c.projection_dim = 64;
    c.image_resize_algo = "bicubic_opencv";
    return c;
}

void erase_tensor(GgufWriter& w, std::string_view name) {
    const auto it =
        std::find_if(w.tensors.begin(), w.tensors.end(), [&](const GgufWriter::Tensor& t) { return t.name == name; });
    REQUIRE(it != w.tensors.end());
    w.tensors.erase(it);
}

GgufWriter tiny_mmproj(int blocks = 2, bool optional_biases = false, bool patch_bias = true) {
    GgufWriter w;
    w.str("general.architecture", "clip");
    w.str("general.type", "mmproj");
    w.scalar<uint8_t>("clip.has_vision_encoder", GgufType::Bool, 1);
    w.str("clip.projector_type", "pixtral");
    using Q = QuantType;
    w.tensor("v.patch_embd.weight", Q::F32, {2, 2, 3, 32});
    if (patch_bias)
        w.tensor("v.patch_embd.bias", Q::F32, {32});
    w.tensor("v.pre_ln.weight", Q::F32, {32});
    for (int il = 0; il < blocks; ++il) {
        const auto n = [&](const char* part) { return "v.blk." + std::to_string(il) + "." + part; };
        w.tensor(n("ln1.weight"), Q::F32, {32});
        w.tensor(n("ln2.weight"), Q::F32, {32});
        w.tensor(n("attn_q.weight"), Q::Q8_0, {32, 32});
        w.tensor(n("attn_k.weight"), Q::F16, {32, 32});
        w.tensor(n("attn_v.weight"), Q::BF16, {32, 32});
        w.tensor(n("attn_out.weight"), Q::F32, {32, 32});
        w.tensor(n("ffn_gate.weight"), Q::F16, {32, 64});
        w.tensor(n("ffn_up.weight"), Q::BF16, {32, 64});
        w.tensor(n("ffn_down.weight"), Q::Q8_0, {64, 32});
    }
    w.tensor("mm.input_norm.weight", Q::F32, {32});
    w.tensor("mm.patch_merger.weight", Q::F32, {128, 32});
    w.tensor("mm.1.weight", Q::BF16, {32, 64});
    if (optional_biases)
        w.tensor("mm.1.bias", Q::F32, {64});
    w.tensor("mm.2.weight", Q::Q8_0, {64, 64});
    if (optional_biases)
        w.tensor("mm.2.bias", Q::F32, {64});
    w.tensor("v.token_embd.img_break", Q::F32, {64});
    return w;
}

void check_bind_fails(const MainModel& main, const GgufWriter& mm, const am::nemochonk::vision::Config& config,
                      std::initializer_list<std::string_view> needles) {
    TempDir dir;
    GgufModel m = open_pair(main, mm, dir);
    am::nemochonk::vision::Weights weights;
    auto r = am::nemochonk::vision::bind_vision_weights(m, config, weights);
    REQUIRE_FALSE(r.ok());
    for (std::string_view n : needles)
        CHECK_MESSAGE(r.error().message.find(n) != std::string::npos, "'", n, "' not in: ", r.error().message);
}

void check_bind_fails(const GgufWriter& mm, std::initializer_list<std::string_view> needles) {
    check_bind_fails(MainModel{}, mm, tiny_config(), needles);
}

} // namespace

TEST_CASE("a NemoChonk mmproj config parses the Pixtral metadata and rejects unsupported variants") {
    SUBCASE("the valid metadata parses") {
        TempDir dir;
        GgufModel m = open_pair(MainModel{}, metadata_mmproj(Meta{}), dir);
        auto c = am::nemochonk::vision::Config::from_mmproj(m);
        REQUIRE_MESSAGE(c.ok(), c.error().message);
        const am::nemochonk::vision::Config& v = c.value();
        CHECK(v.projector_type == "pixtral");
        CHECK(v.block_count == 30);
        CHECK(v.hidden == 2048);
        CHECK(v.ffn == 6144);
        CHECK(v.n_head == 16);
        CHECK(v.head_dim == 128);
        CHECK(v.patch == 14);
        CHECK(v.image_size == 1540);
        CHECK(v.max_image_size == 1540);
        CHECK(v.spatial_merge == 2);
        CHECK(v.eps == doctest::Approx(1e-5));
        CHECK(v.rope_theta == doctest::Approx(10000.0));
        CHECK(v.image_mean == std::array<float, 3>{0.48145466f, 0.4578275f, 0.40821073f});
        CHECK(v.image_std == std::array<float, 3>{0.26862954f, 0.26130258f, 0.27577711f});
        CHECK(v.use_silu);
        CHECK(v.projection_dim == 3072);
        CHECK(v.image_resize_algo == "bicubic_opencv");
        CHECK(v.tokens_per_side() == 55);
        CHECK(v.max_image_tokens() == 3025);
        CHECK(v.max_patch_tokens() == 12100);
    }
    SUBCASE("the follow-up conversion's bicubic_f32 and nested rope key are accepted") {
        Meta v;
        v.resize_algo = "bicubic_f32";
        v.rope_nested = true;
        TempDir dir;
        GgufModel m = open_pair(MainModel{}, metadata_mmproj(v), dir);
        auto c = am::nemochonk::vision::Config::from_mmproj(m);
        REQUIRE_MESSAGE(c.ok(), c.error().message);
        CHECK(c.value().image_resize_algo == "bicubic_f32");
        CHECK(c.value().rope_theta == doctest::Approx(10000.0));
    }
    SUBCASE("another projector") {
        Meta v;
        v.projector = "qwen3vl_merger";
        check_config_fails(metadata_mmproj(v), {"clip.projector_type", "qwen3vl_merger", "pixtral"});
    }
    SUBCASE("a wrong head dimension") {
        Meta v;
        v.heads = 32; // hidden / 32 = 64
        check_config_fails(metadata_mmproj(v), {"head_dim", "128", "64"});
    }
    SUBCASE("hidden not divisible by heads") {
        Meta v;
        v.heads = 3;
        check_config_fails(metadata_mmproj(v), {"embedding_length", "head_count"});
    }
    SUBCASE("a wrong spatial merge") {
        Meta v;
        v.merge = 4;
        check_config_fails(metadata_mmproj(v), {"spatial_merge_size", "4", "expected 2"});
    }
    SUBCASE("a mismatched preproc image size") {
        Meta v;
        v.preproc = 1024;
        check_config_fails(metadata_mmproj(v), {"preproc_image_size", "1024", "1540"});
    }
    SUBCASE("a wrong layer norm epsilon") {
        Meta v;
        v.eps = 0.0f;
        check_config_fails(metadata_mmproj(v), {"layer_norm_epsilon"});
    }
    SUBCASE("a missing rope base") {
        Meta v;
        v.rope = 0.0f;
        check_config_fails(metadata_mmproj(v), {"rope.freq_base"});
    }
    SUBCASE("an unknown resize algorithm") {
        Meta v;
        v.resize_algo = "bilinear";
        check_config_fails(metadata_mmproj(v), {"image_resize_algo", "bilinear", "bicubic_opencv"});
    }
    SUBCASE("SiLU turned off") {
        Meta v;
        v.use_silu = false;
        check_config_fails(metadata_mmproj(v), {"clip.use_silu", "false"});
    }
    SUBCASE("GELU turned on") {
        Meta v;
        v.use_gelu = true;
        check_config_fails(metadata_mmproj(v), {"clip.use_gelu", "true"});
    }
    SUBCASE("a bad image std") {
        Meta v;
        v.std = {0.2f, 0.0f, 0.2f};
        check_config_fails(metadata_mmproj(v), {"clip.vision.image_std"});
    }
    SUBCASE("a projection width that differs from the text model") {
        Meta v;
        v.projection = 2048;
        check_config_fails(metadata_mmproj(v), {"clip.vision.projection_dim", "2048", "3072"});
    }
    SUBCASE("no companion at all") {
        TempDir dir;
        std::vector<std::string> paths{MainModel{}.write(dir)};
        auto m = GgufModel::open(paths);
        REQUIRE_MESSAGE(m.ok(), m.error().message);
        auto c = am::nemochonk::vision::Config::from_mmproj(m.value());
        REQUIRE_FALSE(c.ok());
        CHECK(c.error().message.find("no mmproj") != std::string::npos);
    }
}

TEST_CASE("the tiny Pixtral projector binds every role and optional biases") {
    TempDir dir;
    GgufModel m = open_pair(MainModel(64), tiny_mmproj(2, false, true), dir);
    am::nemochonk::vision::Weights w;
    auto r = am::nemochonk::vision::bind_vision_weights(m, tiny_config(), w);
    REQUIRE_MESSAGE(r.ok(), r.error().message);
    // Uploaded roles: 1 patch weight + patch bias + 1 pre_ln + 2 blocks x 9 + 1 pre_mm_norm + 1 patch_merger +
    // 1 adapter_in + 1 adapter_out = 25; img_break is validated but not uploaded.
    CHECK(r.value().size() == 25);
    CHECK(w.patch_embd.tensor->name == "v.patch_embd.weight");
    CHECK(w.patch_bias.tensor->name == "v.patch_embd.bias");
    CHECK(w.blocks[0].attn_q.tensor->type == QuantType::Q8_0);
    CHECK(w.blocks[0].attn_k.tensor->type == QuantType::F16);
    CHECK(w.blocks[0].attn_v.tensor->type == QuantType::BF16);
    CHECK(w.blocks[0].attn_out.tensor->type == QuantType::F32);
    CHECK(w.blocks[1].ffn_up.tensor->type == QuantType::BF16);
    CHECK(w.patch_merger.tensor->ne == std::array<int64_t, 4>{128, 32, 1, 1});
    CHECK(w.adapter_in_bias.tensor == nullptr);
    CHECK(w.adapter_out_bias.tensor == nullptr);
    CHECK(w.img_break.tensor->name == "v.token_embd.img_break");
    CHECK(w.img_break.tensor->ne == std::array<int64_t, 4>{64, 1, 1, 1});
    CHECK(w.img_break.data == nullptr);
    for (const am::nemochonk::vision::Weight* x : r.value())
        CHECK(x->tensor->file_index == 1);

    // Optional biases and the patch bias bind when present.
    TempDir dir2;
    GgufModel m2 = open_pair(MainModel(64), tiny_mmproj(2, true, false), dir2);
    am::nemochonk::vision::Weights w2;
    auto r2 = am::nemochonk::vision::bind_vision_weights(m2, tiny_config(), w2);
    REQUIRE_MESSAGE(r2.ok(), r2.error().message);
    CHECK(r2.value().size() == 26); // + mm.1.bias + mm.2.bias, no patch bias
    CHECK(w2.patch_bias.tensor == nullptr);
    CHECK(w2.adapter_in_bias.tensor->ne == std::array<int64_t, 4>{64, 1, 1, 1});
    CHECK(w2.adapter_out_bias.tensor->ne == std::array<int64_t, 4>{64, 1, 1, 1});
}

TEST_CASE("Pixtral tensor errors name the tensor") {
    SUBCASE("a missing tensor") {
        GgufWriter mm = tiny_mmproj();
        erase_tensor(mm, "v.blk.0.ln1.weight");
        check_bind_fails(mm, {"missing tensor", "v.blk.0.ln1.weight"});
    }
    SUBCASE("a wrong shape") {
        GgufWriter mm = tiny_mmproj();
        for (auto& t : mm.tensors)
            if (t.name == "v.blk.1.ffn_down.weight")
                t.ne = {64, 16};
        check_bind_fails(mm, {"v.blk.1.ffn_down.weight", "[64, 16]", "[64, 32]"});
    }
    SUBCASE("a norm that is not F32") {
        GgufWriter mm = tiny_mmproj();
        for (auto& t : mm.tensors)
            if (t.name == "v.blk.0.ln2.weight")
                t.type = uint32_t(QuantType::F16);
        check_bind_fails(mm, {"v.blk.0.ln2.weight", "F16", "expected F32"});
    }
    SUBCASE("a patch kernel of Q8_0") {
        GgufWriter mm = tiny_mmproj();
        for (auto& t : mm.tensors)
            if (t.name == "v.patch_embd.weight") {
                t.ne = {32, 32, 3, 32};
                t.type = uint32_t(QuantType::Q8_0);
            }
        am::nemochonk::vision::Config config = tiny_config();
        config.patch = 32;
        check_bind_fails(MainModel(64), mm, config, {"v.patch_embd.weight", "Q8_0", "F32, F16 or BF16"});
    }
    SUBCASE("an unknown tensor in the mmproj") {
        GgufWriter mm = tiny_mmproj();
        mm.tensor("v.mystery.weight", QuantType::F32, {32});
        check_bind_fails(mm, {"unknown tensor", "v.mystery.weight"});
    }
    SUBCASE("a tensor from the main file") {
        MainModel main;
        main.embd = 64;
        main.extra.push_back({"v.pre_ln.weight", {32}});
        GgufWriter mm = tiny_mmproj();
        erase_tensor(mm, "v.pre_ln.weight");
        check_bind_fails(main, mm, tiny_config(), {"v.pre_ln.weight", "not in the mmproj"});
    }
    SUBCASE("a non-F32 img_break embedding is accepted but not uploaded") {
        GgufWriter mm = tiny_mmproj();
        for (auto& t : mm.tensors)
            if (t.name == "v.token_embd.img_break")
                t.type = uint32_t(QuantType::F16);
        TempDir dir;
        GgufModel m = open_pair(MainModel(64), mm, dir);
        am::nemochonk::vision::Weights w;
        auto r = am::nemochonk::vision::bind_vision_weights(m, tiny_config(), w);
        REQUIRE_MESSAGE(r.ok(), r.error().message);
        CHECK(w.img_break.tensor->type == QuantType::F16);
        CHECK(w.img_break.data == nullptr);
    }
    SUBCASE("no mmproj companion") {
        TempDir dir;
        std::vector<std::string> paths{MainModel(64).write(dir)};
        auto m = GgufModel::open(paths);
        REQUIRE_MESSAGE(m.ok(), m.error().message);
        am::nemochonk::vision::Weights w;
        auto r = am::nemochonk::vision::bind_vision_weights(m.value(), tiny_config(), w);
        REQUIRE_FALSE(r.ok());
        CHECK(r.error().message.find("no mmproj") != std::string::npos);
        auto up = am::nemochonk::vision::upload_vision_weights(m.value(), tiny_config(), 0);
        REQUIRE_FALSE(up.ok());
        CHECK(up.error().message.find("no mmproj") != std::string::npos);
    }
}
