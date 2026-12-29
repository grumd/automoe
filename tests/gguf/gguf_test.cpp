#include "../support/gguf_writer.h"
#include "gguf/gguf.h"

#include <cstdint>
#include <cstring>
#include <doctest.h>
#include <limits>
#include <string>
#include <vector>

using am::GgufModel;
using am::GgufType;
using am::QuantType;
using am::test::GgufWriter;
using am::test::TempDir;

namespace {

am::Result<GgufModel> open_files(std::vector<std::string> paths) {
    return GgufModel::open(paths);
}

// Opening must fail with a message that contains every needle.
void check_fails(const am::Result<GgufModel>& r, std::initializer_list<std::string_view> needles) {
    REQUIRE_FALSE(r.ok());
    for (std::string_view n : needles)
        CHECK_MESSAGE(r.error().message.find(n) != std::string::npos, "'", n, "' not in: ", r.error().message);
}

void check_error(const am::Error& e, std::initializer_list<std::string_view> needles) {
    for (std::string_view n : needles)
        CHECK_MESSAGE(e.message.find(n) != std::string::npos, "'", n, "' not in: ", e.message);
}

GgufWriter minimal() {
    GgufWriter w;
    w.str("general.architecture", "test");
    return w;
}

// A small valid file with metadata of several kinds and two tensors; its last byte is tensor data.
GgufWriter small_valid() {
    GgufWriter w = minimal();
    w.u32("test.block_count", 2);
    w.str_array("test.names", {"a", "", "ccc"});
    w.array<float>("test.scales", GgufType::F32, {1.0f, 2.5f});
    w.tensor("a.weight", QuantType::Q8_0, {64, 2});
    w.tensor("b.weight", QuantType::F32, {3});
    return w;
}

} // namespace

TEST_CASE("metadata: every value type and getter") {
    TempDir dir;
    GgufWriter w = minimal();
    w.scalar<uint8_t>("v.u8", GgufType::U8, 200);
    w.scalar<int8_t>("v.i8", GgufType::I8, -5);
    w.scalar<int8_t>("v.i8_pos", GgufType::I8, 5);
    w.scalar<uint16_t>("v.u16", GgufType::U16, 60000);
    w.scalar<int16_t>("v.i16", GgufType::I16, -30000);
    w.u32("v.u32", 4000000000u);
    w.scalar<int32_t>("v.i32", GgufType::I32, -1);
    w.scalar<float>("v.f32", GgufType::F32, 0.25f);
    w.scalar<uint8_t>("v.bool", GgufType::Bool, 1);
    w.str("v.str", "hello world");
    w.str("v.empty", "");
    w.scalar<uint64_t>("v.u64", GgufType::U64, std::numeric_limits<uint64_t>::max());
    w.scalar<uint64_t>("v.u64_small", GgufType::U64, 7);
    w.scalar<int64_t>("v.i64", GgufType::I64, std::numeric_limits<int64_t>::min());
    w.scalar<double>("v.f64", GgufType::F64, -1.5e300);
    w.array<uint8_t>("a.u8", GgufType::U8, {1, 255});
    w.array<int8_t>("a.i8", GgufType::I8, {-128, 127});
    w.array<uint16_t>("a.u16", GgufType::U16, {65535});
    w.array<int16_t>("a.i16", GgufType::I16, {-2, 3});
    w.array<uint32_t>("a.u32", GgufType::U32, {1, 2, 3});
    w.array<int32_t>("a.i32", GgufType::I32, {-7, 8, 9});
    w.array<uint64_t>("a.u64", GgufType::U64, {10, std::numeric_limits<uint64_t>::max()});
    w.array<int64_t>("a.i64", GgufType::I64, {-11, 12});
    w.array<float>("a.f32", GgufType::F32, {0.5f, -2.0f});
    w.array<double>("a.f64", GgufType::F64, {1e-300, 3.0});
    w.array<uint8_t>("a.bool", GgufType::Bool, {1, 0});
    w.array<int32_t>("a.empty", GgufType::I32, {});
    w.str_array("a.str", {"x", "", "yz"});
    w.array<int32_t>("layers.arr", GgufType::I32, {4, 5, 6});
    w.write(dir.file("m.gguf"));

    auto r = open_files({dir.file("m.gguf")});
    REQUIRE_MESSAGE(r.ok(), r.error().message);
    const GgufModel& m = r.value();
    CHECK(m.arch() == "test");
    CHECK(m.has("v.u8"));
    CHECK_FALSE(m.has("v.nope"));

    // metadata() lists every key in file order, nothing decoded.
    const auto meta = m.metadata();
    REQUIRE(meta.size() == 30);
    CHECK(meta[0].key == "general.architecture");
    CHECK(meta[1].key == "v.u8");
    CHECK(meta[1].type == GgufType::U8);
    CHECK_FALSE(meta[1].is_array);
    const am::MetaValue& strs = meta[28];
    CHECK(strs.key == "a.str");
    CHECK(strs.is_array);
    CHECK(strs.type == GgufType::Str);
    CHECK(strs.count == 3);
    CHECK(strs.raw.size() == 3 * 8 + 3);

    // Integers widen to u64 and i64 when they fit.
    CHECK(m.u64("v.u8").value() == 200);
    CHECK(m.u64("v.i8_pos").value() == 5);
    CHECK(m.u64("v.u16").value() == 60000);
    CHECK(m.u64("v.u32").value() == 4000000000u);
    CHECK(m.u64("v.u64").value() == std::numeric_limits<uint64_t>::max());
    CHECK(m.i64("v.i8").value() == -5);
    CHECK(m.i64("v.i16").value() == -30000);
    CHECK(m.i64("v.i32").value() == -1);
    CHECK(m.i64("v.u32").value() == 4000000000);
    CHECK(m.i64("v.u64_small").value() == 7);
    CHECK(m.i64("v.i64").value() == std::numeric_limits<int64_t>::min());

    // Narrowing that loses the value fails and names the key and its type.
    check_error(m.u64("v.i32").error(), {"v.i32", "i32", "-1"});
    check_error(m.u64("v.i64").error(), {"v.i64", "i64"});
    check_error(m.i64("v.u64").error(), {"v.u64", "u64"});

    CHECK(m.f64("v.f32").value() == 0.25);
    CHECK(m.f64("v.f64").value() == -1.5e300);
    CHECK(m.boolean("v.bool").value());
    CHECK(m.str("v.str").value() == "hello world");
    CHECK(m.str("v.empty").value().empty());

    CHECK(m.ints("a.u8").value() == std::vector<int64_t>{1, 255});
    CHECK(m.ints("a.i8").value() == std::vector<int64_t>{-128, 127});
    CHECK(m.ints("a.u16").value() == std::vector<int64_t>{65535});
    CHECK(m.ints("a.i16").value() == std::vector<int64_t>{-2, 3});
    CHECK(m.ints("a.u32").value() == std::vector<int64_t>{1, 2, 3});
    CHECK(m.ints("a.i32").value() == std::vector<int64_t>{-7, 8, 9});
    CHECK(m.ints("a.i64").value() == std::vector<int64_t>{-11, 12});
    CHECK(m.ints("a.empty").value().empty());
    check_error(m.ints("a.u64").error(), {"a.u64", "arr[u64]"});
    CHECK(m.floats("a.f32").value() == std::vector<double>{0.5, -2.0});
    CHECK(m.floats("a.f64").value() == std::vector<double>{1e-300, 3.0});
    CHECK(m.strs("a.str").value() == std::vector<std::string>{"x", "", "yz"});
    CHECK(m.bools("a.bool").value() == std::vector<bool>{true, false});

    // Wrong types and missing keys name the key and the type found.
    check_error(m.u64("v.str").error(), {"v.str", "str", "integer"});
    check_error(m.u64("v.f32").error(), {"v.f32", "f32"});
    check_error(m.u64("v.bool").error(), {"v.bool", "bool"});
    check_error(m.i64("a.i32").error(), {"a.i32", "arr[i32]"});
    check_error(m.f64("v.u32").error(), {"v.u32", "u32"});
    check_error(m.boolean("v.u8").error(), {"v.u8", "u8"});
    check_error(m.str("a.str").error(), {"a.str", "arr[str]"});
    check_error(m.ints("v.u32").error(), {"v.u32", "u32"});
    check_error(m.ints("a.f32").error(), {"a.f32", "arr[f32]"});
    check_error(m.floats("a.i32").error(), {"a.i32", "arr[i32]"});
    check_error(m.strs("a.bool").error(), {"a.bool", "arr[bool]"});
    check_error(m.bools("a.u8").error(), {"a.u8", "arr[u8]"});
    check_error(m.bools("v.bool").error(), {"v.bool", "bool"});
    check_error(m.u64("v.nope").error(), {"missing", "v.nope"});
    check_error(m.strs("v.nope").error(), {"missing", "v.nope"});

    // per_layer_ints: one value for every layer, or one per layer.
    CHECK(m.per_layer_ints("v.u16", 3).value() == std::vector<int64_t>{60000, 60000, 60000});
    CHECK(m.per_layer_ints("layers.arr", 3).value() == std::vector<int64_t>{4, 5, 6});
    check_error(m.per_layer_ints("layers.arr", 4).error(), {"layers.arr", "3", "4"});
    check_error(m.per_layer_ints("v.str", 3).error(), {"v.str", "str"});
    check_error(m.per_layer_ints("v.nope", 3).error(), {"v.nope"});
    check_error(m.per_layer_ints("v.u16", -1).error(), {"v.u16", "-1"});
}

TEST_CASE("tensors point into the mapped file") {
    TempDir dir;
    GgufWriter w = minimal();
    w.alignment(64);
    w.tensor("q8.weight", QuantType::Q8_0, {64, 3});
    w.tensor("q4k.weight", QuantType::Q4_K, {256, 2, 2});
    w.tensor("norm.weight", QuantType::F32, {5});
    w.tensor("mx.weight", QuantType::MXFP4, {32, 1, 1, 2});
    w.write(dir.file("m.gguf"));

    auto r = open_files({dir.file("m.gguf")});
    REQUIRE_MESSAGE(r.ok(), r.error().message);
    const GgufModel& m = r.value();
    REQUIRE(m.files().size() == 1);
    CHECK(m.files()[0] == dir.file("m.gguf"));
    REQUIRE(m.tensors().size() == 4);
    CHECK(m.tensor("missing") == nullptr);

    const uint64_t want_bytes[] = {2 * 34 * 3, 144 * 4, 20, 17 * 2};
    const int want_dims[] = {2, 3, 1, 4};
    for (size_t i = 0; i < 4; ++i) {
        const am::TensorInfo& t = m.tensors()[i];
        CHECK(m.tensor(t.name) == &t);
        CHECK(t.n_dims == want_dims[i]);
        CHECK(t.bytes == want_bytes[i]);
        CHECK(t.file_index == 0);
        CHECK(t.file_offset % 64 == 0);
        CHECK(t.data == nullptr);
        std::vector<std::byte> buf(size_t(t.bytes));
        REQUIRE(am::read_tensor_range(t, 0, buf).ok());
        for (uint64_t k = 0; k < t.bytes; ++k)
            REQUIRE(buf[size_t(k)] == GgufWriter::pattern(i, k));
    }
    const am::TensorInfo* q4k = m.tensor("q4k.weight");
    CHECK(q4k->type == QuantType::Q4_K);
    CHECK(q4k->ne == std::array<int64_t, 4>{256, 2, 2, 1});
    CHECK(m.tensor("norm.weight")->ne == std::array<int64_t, 4>{5, 1, 1, 1});

    // The model can be moved without invalidating anything.
    GgufModel moved = std::move(r.value());
    std::byte first{};
    REQUIRE(am::read_tensor_range(*moved.tensor("norm.weight"), 0, &first, 1).ok());
    CHECK(first == GgufWriter::pattern(2, 0));
    CHECK(moved.arch() == "test");
}

TEST_CASE("a numbered split is opened by its first part") {
    TempDir dir;
    auto part = [&](int i) { return dir.file("model-0000" + std::to_string(i + 1) + "-of-00003.gguf"); };
    auto write_parts = [&](uint16_t bad_no_for_part, int skip_part, int32_t declared) {
        for (int i = 0; i < 3; ++i) {
            if (i == skip_part)
                continue;
            GgufWriter w = i == 0 ? minimal() : GgufWriter{};
            w.scalar<uint16_t>("split.no", GgufType::U16, i == 2 ? bad_no_for_part : uint16_t(i));
            w.scalar<uint16_t>("split.count", GgufType::U16, 3);
            w.scalar<int32_t>("split.tensors.count", GgufType::I32, declared);
            w.tensor("t" + std::to_string(i) + ".a", QuantType::F32, {8});
            w.tensor("t" + std::to_string(i) + ".b", QuantType::F16, {4, 2});
            w.write(part(i));
        }
    };

    SUBCASE("all parts") {
        write_parts(2, -1, 6);
        auto r = open_files({part(0)});
        REQUIRE_MESSAGE(r.ok(), r.error().message);
        const GgufModel& m = r.value();
        REQUIRE(m.files().size() == 3);
        for (int i = 0; i < 3; ++i)
            CHECK(m.files()[size_t(i)] == part(i));
        REQUIRE(m.tensors().size() == 6);
        CHECK(m.tensor("t2.b")->file_index == 2);
        CHECK(m.tensor("t1.a")->file_index == 1);
        std::byte b0{};
        REQUIRE(am::read_tensor_range(*m.tensor("t2.b"), 0, &b0, 1).ok());
        CHECK(b0 == GgufWriter::pattern(1, 0));
        CHECK(m.arch() == "test");
        CHECK(m.u64("split.count").value() == 3);
    }
    SUBCASE("a part with the wrong split.no") {
        write_parts(1, -1, 6);
        check_fails(open_files({part(0)}), {part(2), "split.no is 1, expected 2"});
    }
    SUBCASE("a missing part whose tensors no other file holds fails") {
        write_parts(2, 1, 6);
        check_fails(open_files({part(0)}), {part(1), "supply the part"});
    }
    SUBCASE("a missing part loads when another file holds its tensors") {
        write_parts(2, 1, 6);
        GgufWriter fill;
        fill.tensor("t1.a", QuantType::F32, {8});
        fill.tensor("t1.b", QuantType::F16, {4, 2});
        fill.write(dir.file("fill.gguf"));
        auto r = open_files({part(0), dir.file("fill.gguf")});
        REQUIRE_MESSAGE(r.ok(), r.error().message);
        const GgufModel& m = r.value();
        REQUIRE(m.files().size() == 3);
        CHECK(m.files()[0] == part(0));
        CHECK(m.files()[1] == part(2));
        CHECK(m.files()[2] == dir.file("fill.gguf"));
        REQUIRE(m.tensors().size() == 6);
        CHECK(m.tensor("t0.a")->file_index == 0); // part 0
        CHECK(m.tensor("t2.a")->file_index == 1); // part 2, the first opened after the gap
        CHECK(m.tensor("t1.a")->file_index == 2); // from the companion
        CHECK(m.tensor("t1.b")->type == QuantType::F16);
        CHECK(m.arch() == "test");
    }
    SUBCASE("a wrong split.tensors.count") {
        write_parts(2, -1, 7);
        check_fails(open_files({part(0)}), {"split.tensors.count is 7", "6 tensors"});
    }
    SUBCASE("a part opened under a non-split name fails") {
        write_parts(2, -1, 6);
        std::filesystem::copy_file(part(0), dir.file("renamed.gguf"));
        check_fails(open_files({dir.file("renamed.gguf")}), {"renamed.gguf", "split.count is 3", "-00001-of-00003"});
        // As a companion it is exempt: its tensors are simply added.
        GgufWriter main = minimal();
        main.write(dir.file("main.gguf"));
        std::filesystem::copy_file(part(1), dir.file("renamed2.gguf"));
        auto r = open_files({dir.file("main.gguf"), dir.file("renamed2.gguf")});
        REQUIRE_MESSAGE(r.ok(), r.error().message);
        CHECK(r.value().tensors().size() == 2);
    }
    SUBCASE("a lone -00001-of-00001 file needs no split keys") {
        minimal().write(dir.file("solo-00001-of-00001.gguf"));
        auto r = open_files({dir.file("solo-00001-of-00001.gguf")});
        REQUIRE_MESSAGE(r.ok(), r.error().message);
        CHECK(r.value().files().size() == 1);
    }
    SUBCASE("secondary split shards may restate the same general.architecture") {
        for (int i = 0; i < 2; ++i) {
            GgufWriter w = minimal();
            if (i == 0)
                w.u32("test.block_count", 2);
            w.scalar<uint16_t>("split.no", GgufType::U16, uint16_t(i));
            w.scalar<uint16_t>("split.count", GgufType::U16, 2);
            w.scalar<int32_t>("split.tensors.count", GgufType::I32, 2);
            w.tensor("t" + std::to_string(i), QuantType::F32, {8});
            w.write(dir.file("dup-0000" + std::to_string(i + 1) + "-of-00002.gguf"));
        }
        auto r = open_files({dir.file("dup-00001-of-00002.gguf")});
        REQUIRE_MESSAGE(r.ok(), r.error().message);
        CHECK(r.value().arch() == "test");
        CHECK(r.value().u64("test.block_count").value() == 2);

        GgufWriter mismatch;
        mismatch.str("general.architecture", "other");
        mismatch.scalar<uint16_t>("split.no", GgufType::U16, 1);
        mismatch.scalar<uint16_t>("split.count", GgufType::U16, 2);
        mismatch.scalar<int32_t>("split.tensors.count", GgufType::I32, 2);
        mismatch.tensor("t1", QuantType::F32, {8});
        mismatch.write(dir.file("dup-00002-of-00002.gguf"));
        check_fails(open_files({dir.file("dup-00001-of-00002.gguf")}), {"general.architecture"});
    }
}

TEST_CASE("companions") {
    TempDir dir;
    GgufWriter main = minimal();
    main.tensor("token_embd.weight", QuantType::F32, {8, 4});
    main.tensor("per_layer_token_embd.weight", QuantType::F16, {32, 4});
    main.write(dir.file("main.gguf"));

    SUBCASE("a PLE-only companion replaces the main file's table") {
        GgufWriter ple;
        ple.scalar<int32_t>("split.tensors.count", GgufType::I32, 99); // only logged
        ple.tensor("per_layer_token_embd.weight", QuantType::Q8_0, {32, 4});
        ple.write(dir.file("engram.gguf_file"));

        auto r = open_files({dir.file("main.gguf"), dir.file("engram.gguf_file")});
        REQUIRE_MESSAGE(r.ok(), r.error().message);
        const GgufModel& m = r.value();
        REQUIRE(m.files().size() == 2);
        REQUIRE(m.tensors().size() == 2);
        const am::TensorInfo* t = m.tensor("per_layer_token_embd.weight");
        REQUIRE(t != nullptr);
        CHECK(t == &m.tensors()[1]); // replaced in place
        CHECK(t->file_index == 1);
        CHECK(t->type == QuantType::Q8_0);
        CHECK(t->bytes == 4 * 34);
        std::byte b0{};
        REQUIRE(am::read_tensor_range(*t, 0, &b0, 1).ok());
        CHECK(b0 == GgufWriter::pattern(0, 0));
        CHECK(m.tensor("token_embd.weight")->file_index == 0);
    }
    SUBCASE("the main file's PLE scale goes with the table that a companion replaces") {
        main.tensor("per_layer_token_embd.scale", QuantType::F32, {1});
        main.write(dir.file("main.gguf"));
        GgufWriter ple;
        ple.tensor("per_layer_token_embd.weight", QuantType::Q8_0, {32, 4});
        ple.write(dir.file("plain.gguf"));
        ple.str("general.architecture", "test");
        ple.tensor("per_layer_token_embd.scale", QuantType::F32, {1});
        ple.write(dir.file("scaled.gguf"));

        auto alone = open_files({dir.file("main.gguf")});
        REQUIRE_MESSAGE(alone.ok(), alone.error().message);
        CHECK(alone.value().tensor("per_layer_token_embd.scale") != nullptr);
        auto plain = open_files({dir.file("main.gguf"), dir.file("plain.gguf")});
        REQUIRE_MESSAGE(plain.ok(), plain.error().message);
        CHECK(plain.value().tensor("per_layer_token_embd.scale") == nullptr);
        auto scaled = open_files({dir.file("main.gguf"), dir.file("scaled.gguf")});
        REQUIRE_MESSAGE(scaled.ok(), scaled.error().message);
        REQUIRE(scaled.value().tensor("per_layer_token_embd.scale") != nullptr);
        CHECK(scaled.value().tensor("per_layer_token_embd.scale")->file_index == 1);
        CHECK(scaled.value().tensor("per_layer_token_embd.weight")->file_index == 1);
    }
    SUBCASE("an MTP pack replacing a block weight drops or replaces main's .scale and .input_scale") {
        GgufWriter trunk = minimal();
        trunk.tensor("token_embd.weight", QuantType::F32, {8, 4});
        trunk.tensor("blk.40.attn_q.weight", QuantType::NVFP4, {64, 4});
        trunk.tensor("blk.40.attn_q.scale", QuantType::F32, {1});
        trunk.tensor("blk.40.attn_q.input_scale", QuantType::F32, {1});
        trunk.tensor("blk.40.nextn.eh_proj.weight", QuantType::F32, {8});
        trunk.write(dir.file("trunk.gguf"));

        GgufWriter plain_mtp = minimal();
        plain_mtp.tensor("blk.40.attn_q.weight", QuantType::BF16, {64, 4});
        plain_mtp.tensor("blk.40.nextn.eh_proj.weight", QuantType::BF16, {8});
        plain_mtp.write(dir.file("plain_mtp.gguf"));

        auto plain = open_files({dir.file("trunk.gguf"), dir.file("plain_mtp.gguf")});
        REQUIRE_MESSAGE(plain.ok(), plain.error().message);
        CHECK(plain.value().tensor("blk.40.attn_q.weight")->file_index == 1);
        CHECK(plain.value().tensor("blk.40.attn_q.scale") == nullptr);
        CHECK(plain.value().tensor("blk.40.attn_q.input_scale") == nullptr);

        GgufWriter scaled_mtp = minimal();
        scaled_mtp.tensor("blk.40.attn_q.weight", QuantType::NVFP4, {64, 4});
        scaled_mtp.tensor("blk.40.attn_q.scale", QuantType::F32, {1});
        scaled_mtp.tensor("blk.40.nextn.eh_proj.weight", QuantType::BF16, {8});
        scaled_mtp.write(dir.file("scaled_mtp.gguf"));

        auto scaled = open_files({dir.file("trunk.gguf"), dir.file("scaled_mtp.gguf")});
        REQUIRE_MESSAGE(scaled.ok(), scaled.error().message);
        REQUIRE(scaled.value().tensor("blk.40.attn_q.scale") != nullptr);
        CHECK(scaled.value().tensor("blk.40.attn_q.scale")->file_index == 1);
        CHECK(scaled.value().tensor("blk.40.attn_q.input_scale") == nullptr);
    }
    SUBCASE("a companion adding new tensors") {
        GgufWriter mtp;
        mtp.tensor("mtp.weight", QuantType::F32, {8});
        mtp.write(dir.file("mtp.gguf"));
        auto r = open_files({dir.file("main.gguf"), dir.file("mtp.gguf")});
        REQUIRE_MESSAGE(r.ok(), r.error().message);
        CHECK(r.value().tensor("mtp.weight")->file_index == 1);
    }
    SUBCASE("an MTP pack replaces its block and keeps the trunk embeddings") {
        GgufWriter trunk = minimal();
        trunk.tensor("token_embd.weight", QuantType::F32, {8, 4});
        trunk.tensor("blk.40.attn_q.weight", QuantType::F32, {8});
        trunk.tensor("blk.40.nextn.eh_proj.weight", QuantType::F32, {8});
        trunk.write(dir.file("trunk.gguf"));

        GgufWriter pk = minimal(); // restates general.architecture, like the standalone draft files
        pk.tensor("token_embd.weight", QuantType::Q8_0, {32, 4});
        pk.tensor("output.weight", QuantType::Q8_0, {32, 4});
        pk.tensor("blk.40.attn_q.weight", QuantType::Q8_0, {32, 4});
        pk.tensor("blk.40.nextn.eh_proj.weight", QuantType::Q8_0, {32, 4});
        pk.write(dir.file("mtp_pack.gguf"));

        auto r = open_files({dir.file("trunk.gguf"), dir.file("mtp_pack.gguf")});
        REQUIRE_MESSAGE(r.ok(), r.error().message);
        const GgufModel& m = r.value();
        CHECK(m.arch() == "test");
        CHECK(m.tensor("blk.40.attn_q.weight")->file_index == 1);
        CHECK(m.tensor("blk.40.attn_q.weight")->type == QuantType::Q8_0);
        CHECK(m.tensor("blk.40.nextn.eh_proj.weight")->file_index == 1);
        CHECK(m.tensor("token_embd.weight")->file_index == 0); // the pack's replica is dropped
        CHECK(m.tensor("token_embd.weight")->type == QuantType::F32);
        CHECK(m.tensor("output.weight")->file_index == 1); // not in the trunk, so it is kept
    }
    SUBCASE("an MTP pack adds the block when the trunk has none, and a second pack fails") {
        GgufWriter pk = minimal();
        pk.tensor("blk.40.nextn.eh_proj.weight", QuantType::Q8_0, {32, 4});
        pk.write(dir.file("pack_a.gguf"));
        auto r = open_files({dir.file("main.gguf"), dir.file("pack_a.gguf")});
        REQUIRE_MESSAGE(r.ok(), r.error().message);
        CHECK(r.value().tensor("blk.40.nextn.eh_proj.weight")->file_index == 1);

        pk.write(dir.file("pack_b.gguf"));
        check_fails(open_files({dir.file("main.gguf"), dir.file("pack_a.gguf"), dir.file("pack_b.gguf")}),
                    {"blk.40.nextn.eh_proj.weight"});
    }
    SUBCASE("an MTP pack preserves a narrower output.weight as nextn.output.weight") {
        GgufWriter trunk = minimal();
        trunk.tensor("token_embd.weight", QuantType::F32, {32, 4});
        trunk.tensor("output.weight", QuantType::BF16, {32, 4});
        trunk.write(dir.file("trunk_bf16.gguf"));

        GgufWriter narrow = minimal();
        narrow.tensor("output.weight", QuantType::Q8_0, {32, 4});
        narrow.tensor("blk.40.nextn.eh_proj.weight", QuantType::Q8_0, {32, 4});
        narrow.write(dir.file("pack_q8.gguf"));

        auto r = open_files({dir.file("trunk_bf16.gguf"), dir.file("pack_q8.gguf")});
        REQUIRE_MESSAGE(r.ok(), r.error().message);
        const GgufModel& m = r.value();
        REQUIRE(m.tensor("output.weight") != nullptr);
        CHECK(m.tensor("output.weight")->file_index == 0);
        CHECK(m.tensor("output.weight")->type == QuantType::BF16);
        REQUIRE(m.tensor("nextn.output.weight") != nullptr);
        CHECK(m.tensor("nextn.output.weight")->file_index == 1);
        CHECK(m.tensor("nextn.output.weight")->type == QuantType::Q8_0);

        // Equal or wider output.weight is dropped so no extra tensor is added.
        GgufWriter trunk_q8 = minimal();
        trunk_q8.tensor("token_embd.weight", QuantType::F32, {32, 4});
        trunk_q8.tensor("output.weight", QuantType::Q8_0, {32, 4});
        trunk_q8.write(dir.file("trunk_q8.gguf"));

        auto r_eq = open_files({dir.file("trunk_q8.gguf"), dir.file("pack_q8.gguf")});
        REQUIRE_MESSAGE(r_eq.ok(), r_eq.error().message);
        CHECK(r_eq.value().tensor("output.weight")->file_index == 0);
        CHECK(r_eq.value().tensor("nextn.output.weight") == nullptr);

        GgufWriter wide = minimal();
        wide.tensor("output.weight", QuantType::F32, {32, 4});
        wide.tensor("blk.40.nextn.eh_proj.weight", QuantType::Q8_0, {32, 4});
        wide.write(dir.file("pack_f32.gguf"));
        auto r_wide = open_files({dir.file("trunk_bf16.gguf"), dir.file("pack_f32.gguf")});
        REQUIRE_MESSAGE(r_wide.ok(), r_wide.error().message);
        CHECK(r_wide.value().tensor("output.weight")->file_index == 0);
        CHECK(r_wide.value().tensor("nextn.output.weight") == nullptr);

        // A second pack carrying a narrower output.weight fails on the duplicate alias.
        GgufWriter narrow2 = minimal();
        narrow2.tensor("output.weight", QuantType::Q8_0, {32, 4});
        narrow2.tensor("blk.41.nextn.eh_proj.weight", QuantType::Q8_0, {32, 4});
        narrow2.write(dir.file("pack_q8_2.gguf"));
        check_fails(open_files({dir.file("trunk_bf16.gguf"), dir.file("pack_q8.gguf"), dir.file("pack_q8_2.gguf")}),
                    {"nextn.output.weight"});
    }
    SUBCASE("a non-PLE companion with a duplicate name fails") {
        GgufWriter other;
        other.tensor("per_layer_token_embd.weight", QuantType::Q8_0, {32, 4});
        other.tensor("extra.weight", QuantType::F32, {8});
        other.write(dir.file("other.gguf"));
        check_fails(open_files({dir.file("main.gguf"), dir.file("other.gguf")}),
                    {"per_layer_token_embd.weight", "main.gguf", "other.gguf"});
    }
    SUBCASE("a PLE-only companion may not replace another companion's table") {
        GgufWriter ple;
        ple.tensor("per_layer_token_embd.weight", QuantType::Q8_0, {32, 4});
        ple.write(dir.file("ple.gguf"));
        GgufWriter no_ple = minimal();
        no_ple.tensor("token_embd.weight", QuantType::F32, {8, 4});
        no_ple.write(dir.file("no_ple.gguf"));
        check_fails(open_files({dir.file("no_ple.gguf"), dir.file("ple.gguf"), dir.file("ple.gguf")}),
                    {"per_layer_token_embd.weight"});
    }
    SUBCASE("metadata comes from the one file that defines general.architecture") {
        GgufWriter meta_only;
        meta_only.tensor("x.weight", QuantType::F32, {8});
        meta_only.write(dir.file("plain.gguf"));
        auto r = open_files({dir.file("plain.gguf"), dir.file("main.gguf")});
        REQUIRE_MESSAGE(r.ok(), r.error().message);
        CHECK(r.value().arch() == "test");
        CHECK(r.value().metadata().size() == 1);

        check_fails(open_files({dir.file("plain.gguf")}), {"general.architecture"});
        GgufWriter second = minimal();
        second.write(dir.file("second.gguf"));
        check_fails(open_files({dir.file("main.gguf"), dir.file("second.gguf")}),
                    {"general.architecture", "main.gguf", "second.gguf"});
    }
    SUBCASE("a mmproj companion adds its tensors and keeps its metadata apart") {
        GgufWriter text = minimal();
        text.str_array("tokenizer.ggml.tokens", {"t0", "t1", "t2", "t3"});
        text.str("tokenizer.chat_template", "main-template");
        text.tensor("token_embd.weight", QuantType::F32, {8, 4});
        text.write(dir.file("text.gguf"));

        GgufWriter mm;
        mm.str("general.architecture", "clip"); // must not replace the text model's arch
        mm.str("general.type", "mmproj");
        mm.scalar<uint8_t>("clip.has_vision_encoder", GgufType::Bool, 1);
        mm.str("clip.projector_type", "qwen3vl_merger");
        mm.str("tokenizer.chat_template", "proj-template");
        mm.str_array("tokenizer.ggml.tokens", {"p0", "p1", "p2", "p3", "p4"});
        mm.tensor("v.patch_embd.weight", QuantType::F32, {16, 16, 3, 1152});
        mm.tensor("mm.0.weight", QuantType::BF16, {4608, 4608});
        mm.write(dir.file("mmproj.gguf"));

        auto r = open_files({dir.file("text.gguf"), dir.file("mmproj.gguf")});
        REQUIRE_MESSAGE(r.ok(), r.error().message);
        const GgufModel& m = r.value();
        CHECK(m.has_mmproj());
        CHECK(m.mmproj_file() == 1);
        CHECK(m.arch() == "test");
        CHECK(m.tensor("v.patch_embd.weight")->file_index == 1);
        CHECK(m.tensor("mm.0.weight")->file_index == 1);
        CHECK(m.mmproj_meta().str("clip.projector_type").value() == "qwen3vl_merger");
        CHECK_FALSE(m.has("clip.projector_type")); // the text model's metadata is untouched
        CHECK(m.strs("tokenizer.ggml.tokens").value() == std::vector<std::string>{"t0", "t1", "t2", "t3"});
        CHECK(m.str("tokenizer.chat_template").value() == "main-template");
        CHECK(m.mmproj_meta().str("tokenizer.chat_template").value() == "proj-template");
    }
    SUBCASE("a positive clip.vision.block_count also marks a vision encoder") {
        GgufWriter mm;
        mm.str("general.type", "mmproj");
        mm.scalar<uint8_t>("clip.has_vision_encoder", GgufType::Bool, 0);
        mm.u32("clip.vision.block_count", 27);
        mm.write(dir.file("mmproj.gguf"));
        auto r = open_files({dir.file("main.gguf"), dir.file("mmproj.gguf")});
        REQUIRE_MESSAGE(r.ok(), r.error().message);
        CHECK(r.value().has_mmproj());
    }
    SUBCASE("a second mmproj fails") {
        GgufWriter a;
        a.str("general.type", "mmproj");
        a.scalar<uint8_t>("clip.has_vision_encoder", GgufType::Bool, 1);
        a.write(dir.file("mmproj_a.gguf"));
        a.write(dir.file("mmproj_b.gguf"));
        check_fails(open_files({dir.file("main.gguf"), dir.file("mmproj_a.gguf"), dir.file("mmproj_b.gguf")}),
                    {"more than one mmproj", "mmproj_a.gguf", "mmproj_b.gguf"});
    }
    SUBCASE("a general.type=mmproj file without a vision encoder fails") {
        GgufWriter mm;
        mm.str("general.type", "mmproj");
        mm.scalar<uint8_t>("clip.has_vision_encoder", GgufType::Bool, 0);
        mm.write(dir.file("mmproj.gguf"));
        check_fails(open_files({dir.file("main.gguf"), dir.file("mmproj.gguf")}),
                    {"mmproj.gguf", "vision encoder", "clip.has_vision_encoder"});
    }
    SUBCASE("an mmproj alone opens as a clip file, and the model layer rejects it") {
        GgufWriter mm;
        mm.str("general.architecture", "clip");
        mm.str("general.type", "mmproj");
        mm.scalar<uint8_t>("clip.has_vision_encoder", GgufType::Bool, 1);
        mm.write(dir.file("mmproj.gguf"));
        auto r = open_files({dir.file("mmproj.gguf")});
        REQUIRE_MESSAGE(r.ok(), r.error().message);
        CHECK(r.value().arch() == "clip"); // GgufModel is architecture-agnostic; Qwen4Config checks qwen4exp
    }
    SUBCASE("a text model passed after the mmproj defines a second architecture") {
        GgufWriter mm;
        mm.str("general.architecture", "clip");
        mm.str("general.type", "mmproj");
        mm.scalar<uint8_t>("clip.has_vision_encoder", GgufType::Bool, 1);
        mm.write(dir.file("mmproj.gguf"));
        check_fails(open_files({dir.file("mmproj.gguf"), dir.file("main.gguf")}),
                    {"general.architecture", "mmproj.gguf", "main.gguf"});
    }
    SUBCASE("a file that is both a mmproj and an MTP pack fails") {
        GgufWriter mm;
        mm.str("general.type", "mmproj");
        mm.scalar<uint8_t>("clip.has_vision_encoder", GgufType::Bool, 1);
        mm.tensor("blk.40.nextn.eh_proj.weight", QuantType::F32, {8});
        mm.write(dir.file("both.gguf"));
        check_fails(open_files({dir.file("main.gguf"), dir.file("both.gguf")}), {"both.gguf", "mmproj", "MTP pack"});
    }
    SUBCASE("without a mmproj the view is empty") {
        auto r = open_files({dir.file("main.gguf")});
        REQUIRE_MESSAGE(r.ok(), r.error().message);
        CHECK_FALSE(r.value().has_mmproj());
        CHECK(r.value().mmproj_file() == -1);
        CHECK(r.value().mmproj_meta().values().empty());
    }
}

TEST_CASE("every truncation of a valid file fails cleanly") {
    TempDir dir;
    const std::vector<std::byte> full = small_valid().bytes();
    GgufWriter::write_bytes(dir.file("full.gguf"), full);
    REQUIRE_MESSAGE(open_files({dir.file("full.gguf")}).ok(), "the untruncated file must open");
    for (size_t len = 0; len < full.size(); ++len) {
        GgufWriter::write_bytes(dir.file("cut.gguf"), {full.begin(), full.begin() + ptrdiff_t(len)});
        auto r = open_files({dir.file("cut.gguf")});
        REQUIRE_MESSAGE(!r.ok(), "truncated to ", len, " bytes of ", full.size(), " still opened");
    }
}

TEST_CASE("corrupt files fail with a clear message") {
    TempDir dir;
    const std::string path = dir.file("bad.gguf");
    auto open_bytes = [&](const std::vector<std::byte>& b) {
        GgufWriter::write_bytes(path, b);
        return open_files({path});
    };
    auto open_writer = [&](const GgufWriter& w) { return open_bytes(w.bytes()); };

    SUBCASE("bad magic") {
        auto b = small_valid().bytes();
        b[0] = std::byte{'X'};
        check_fails(open_bytes(b), {path, "magic"});
    }
    SUBCASE("version 2") {
        GgufWriter w = small_valid();
        w.version = 2;
        check_fails(open_writer(w), {path, "version 2"});
    }
    SUBCASE("unknown tensor type id") {
        GgufWriter w = minimal();
        w.tensors.push_back({"t.weight", 34, {256}, std::nullopt});
        check_fails(open_writer(w), {"t.weight", "unknown type id 34"});
    }
    SUBCASE("tensor data outside the file") {
        GgufWriter w = minimal();
        w.tensors.push_back({"t.weight", uint32_t(QuantType::F32), {8}, uint64_t(4096)});
        check_fails(open_writer(w), {"t.weight", "outside the file"});
    }
    SUBCASE("misaligned tensor offset") {
        GgufWriter w = small_valid();
        w.tensors.push_back({"t.weight", uint32_t(QuantType::F32), {1}, uint64_t(16)});
        check_fails(open_writer(w), {"t.weight", "alignment"});
    }
    SUBCASE("ne[0] not a multiple of the block size") {
        GgufWriter w = minimal();
        w.tensor("t.weight", QuantType::Q4_K, {128, 2});
        check_fails(open_writer(w), {"t.weight", "Q4_K", "128", "256"});
    }
    SUBCASE("array of arrays") {
        GgufWriter w = minimal();
        w.array_of_arrays("a.nested");
        check_fails(open_writer(w), {"a.nested", "array of arrays"});
    }
    SUBCASE("unknown metadata type") {
        GgufWriter w = minimal();
        w.scalar<uint32_t>("a.weird", GgufType(13), 0);
        check_fails(open_writer(w), {"a.weird", "unknown type id 13"});
    }
    SUBCASE("dimension counts outside 1..4") {
        GgufWriter w = minimal();
        w.tensor("t.weight", QuantType::F32, {});
        check_fails(open_writer(w), {"t.weight", "0 dimensions"});
        GgufWriter w5 = minimal();
        w5.tensor("t.weight", QuantType::F32, {1, 1, 1, 1, 1});
        check_fails(open_writer(w5), {"t.weight", "5 dimensions"});
    }
    SUBCASE("negative or overflowing shapes") {
        GgufWriter w = minimal();
        w.tensors.push_back({"t.weight", uint32_t(QuantType::F32), {4, -1}, 0});
        check_fails(open_writer(w), {"t.weight", "ne[1] = -1"});
        GgufWriter big = minimal();
        big.tensors.push_back({"t.weight", uint32_t(QuantType::F32), {int64_t(1) << 40, int64_t(1) << 40}, 0});
        check_fails(open_writer(big), {"t.weight", "too many elements"});
        GgufWriter bytes = minimal();
        bytes.tensors.push_back({"t.weight", uint32_t(QuantType::F64), {int64_t(1) << 31, int64_t(1) << 31}, 0});
        check_fails(open_writer(bytes), {"t.weight", "too many bytes"});
        GgufWriter far = minimal();
        far.tensors.push_back({"t.weight", uint32_t(QuantType::F64), {int64_t(1) << 30, int64_t(1) << 30}, 0});
        check_fails(open_writer(far), {"t.weight", "outside the file"});
    }
    SUBCASE("duplicates within a file") {
        GgufWriter w = minimal();
        w.u32("k", 1);
        w.u32("k", 2);
        check_fails(open_writer(w), {"duplicate metadata key 'k'"});
        GgufWriter t = minimal();
        t.tensor("t.weight", QuantType::F32, {1});
        t.tensor("t.weight", QuantType::F32, {1});
        check_fails(open_writer(t), {"duplicate tensor 't.weight'"});
    }
    SUBCASE("bad general.alignment") {
        GgufWriter w = minimal();
        w.u32("general.alignment", 48);
        check_fails(open_writer(w), {"general.alignment", "48"});
        GgufWriter t = minimal();
        t.scalar<uint64_t>("general.alignment", GgufType::U64, 32);
        check_fails(open_writer(t), {"general.alignment", "u64"});
    }
    SUBCASE("huge counts and lengths") {
        GgufWriter w = minimal();
        w.array<uint8_t>("a.u8", GgufType::U8, {1, 2, 3});
        auto b = w.bytes();
        // Patch the array length (after the key, its type and the element type) to 2^62.
        const std::string_view text(reinterpret_cast<const char*>(b.data()), b.size());
        const size_t len_at = text.find("a.u8") + 4 + 4 + 4;
        const uint64_t huge = uint64_t(1) << 62;
        std::memcpy(b.data() + len_at, &huge, 8);
        check_fails(open_bytes(b), {"a.u8", "truncated"});
        auto c = small_valid().bytes();
        std::memcpy(c.data() + 8, &huge, 8); // tensor count
        check_fails(open_bytes(c), {path});
        auto d = small_valid().bytes();
        std::memcpy(d.data() + 16, &huge, 8); // metadata count
        check_fails(open_bytes(d), {path});
    }
    SUBCASE("not a file") {
        check_fails(open_files({dir.file("nope.gguf")}), {"nope.gguf", "No such file"});
        check_fails(open_files({dir.path.string()}), {"not a regular file"});
        check_fails(open_files({}), {"no GGUF files"});
    }
}
