// The five reference images must decode and preprocess like llama.cpp mtmd. The fixture's
// inp_raw is the exact planar normalized RGB tensor the tower saw, so this compares the whole CPU path
// (stb_image decode, smart_resize, Pillow bicubic, normalize) without a GPU or a model load.
#include "../support/dump_reader.h"
#include "../support/test_env.h"
#include "model/vision_image.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <doctest.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using am::vision::Image;
using am::vision::PreprocessConfig;

struct ReferenceImage {
    const char* stem;
    const char* file; // under $AUTOMOE_TEST_VISION_IMAGES
    int source_width;
    int source_height;
    int target_width;
    int target_height;
    int grid_x;
    int grid_y;
    int image_tokens;
};

// The fixture images, in the fixtures' order. Preprocessing is weight-independent, so the BF16 mmproj
// directory is enough.
constexpr std::array<ReferenceImage, 5> kReference{{
    {"IMG_5210", "IMG_5210.JPG", 2731, 4096, 1664, 2496, 52, 78, 4056},
    {"square_avatar", "square_avatar.png", 697, 697, 704, 704, 22, 22, 484},
    {"IMG_2986", "IMG_2986.JPG", 3088, 2056, 2496, 1664, 78, 52, 4056},
    {"Screenshot_20260403_005959", "Screenshot_20260403_005959.png", 519, 313, 512,
     320, 16, 10, 160},
    {"Screenshot_20251224_010306", "Screenshot_20251224_010306.png", 2024, 1019, 2016,
     1024, 63, 32, 2016},
}};

// Normalized units. Measured bit-exact on all five images (max-abs 0, rel-rms 0): the decode is the same
// stb_image, the resize is Pillow's integer fixed point and (x/255 - 0.5)/0.5 is exactly representable, so
// this is a reproducible equality, not a lucky float match.
constexpr double kMaxAbs = 0.0;

std::vector<std::byte> read_bytes(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    REQUIRE_MESSAGE(file, "cannot open ", path.string());
    file.seekg(0, std::ios::end);
    const std::streamoff size = file.tellg();
    REQUIRE(size >= 0);
    file.seekg(0, std::ios::beg);
    std::vector<std::byte> bytes(static_cast<size_t>(size));
    file.read(reinterpret_cast<char*>(bytes.data()), size);
    REQUIRE_MESSAGE(file, "short read of ", path.string());
    return bytes;
}

struct Metrics {
    double max_abs = 0.0;
    double rel_rms = 0.0;
};

Metrics compare(const std::vector<float>& got, const std::vector<float>& ref) {
    REQUIRE(got.size() == ref.size());
    double sum_diff2 = 0.0;
    double sum_ref2 = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = double(got[i]) - double(ref[i]);
        sum_diff2 += d * d;
        sum_ref2 += double(ref[i]) * double(ref[i]);
        max_abs = std::max(max_abs, std::abs(d));
    }
    return {max_abs, sum_ref2 > 0.0 ? std::sqrt(sum_diff2 / sum_ref2) : std::sqrt(sum_diff2)};
}

Image synthetic_image(int width, int height) {
    Image image;
    image.width = width;
    image.height = height;
    image.rgb8.resize(static_cast<size_t>(width) * height * 3);
    for (size_t i = 0; i < image.rgb8.size(); ++i)
        image.rgb8[i] = static_cast<uint8_t>((i * 37 + i / 5) & 0xff);
    return image;
}

struct TransformCase {
    int width;
    int height;
    int target_width;
    int target_height;
};

} // namespace

TEST_CASE("the five reference images preprocess like llama.cpp") {
    const auto root = am::test::data_dir("vision/mmproj-BF16");
    const auto images = am::test::vision_images();
    if (!root || !images) {
        am::test::skip("the vision fixtures or AUTOMOE_TEST_VISION_IMAGES are not present");
        return;
    }

    const PreprocessConfig config;
    double worst_max_abs = 0.0;
    double worst_rel_rms = 0.0;
    std::string worst_image;

    for (const ReferenceImage& ref : kReference) {
        CAPTURE(ref.stem);
        const fs::path path = *images / ref.file;
        REQUIRE_MESSAGE(fs::exists(path), "source image not found: ", path.string());
        const fs::path dir = *root / ref.stem;
        REQUIRE_MESSAGE(fs::is_directory(dir), "fixture directory missing: ", dir.string());
        auto dump = am::test::DumpReader::open(dir);
        REQUIRE_MESSAGE(dump.ok(), dump.error().message);

        auto image = am::vision::load(read_bytes(path));
        REQUIRE_MESSAGE(image.ok(), image.error().message);
        CHECK(image.value().width == ref.source_width);
        CHECK(image.value().height == ref.source_height);

        auto pre = am::vision::preprocess(image.value(), config);
        REQUIRE_MESSAGE(pre.ok(), pre.error().message);
        const am::vision::Preprocessed& p = pre.value();
        CHECK(p.width == ref.target_width);
        CHECK(p.height == ref.target_height);
        CHECK(p.grid.nx == ref.grid_x);
        CHECK(p.grid.ny == ref.grid_y);
        CHECK(p.image_tokens() == ref.image_tokens);
        CHECK(p.prompt_tokens() == ref.image_tokens + 2);

        const std::vector<float> expected = dump.value().read_f32("inp_raw");
        const Metrics m = compare(p.data, expected);
        std::printf("%-28s target %4dx%-4d grid %2dx%-2d tokens %4d prompt %4d  max-abs %.3e  rel-rms %.3e\n", ref.stem,
                    p.width, p.height, p.grid.nx, p.grid.ny, p.image_tokens(), p.prompt_tokens(), m.max_abs, m.rel_rms);
        CHECK_MESSAGE(m.max_abs <= kMaxAbs, ref.stem, ": max-abs ", m.max_abs, " exceeds ", kMaxAbs);
        if (worst_image.empty() || m.max_abs > worst_max_abs) {
            worst_max_abs = m.max_abs;
            worst_rel_rms = m.rel_rms;
            worst_image = ref.stem;
        }
    }

    std::printf("worst image %s: max-abs %.3e, rel-rms %.3e\n", worst_image.c_str(), worst_max_abs, worst_rel_rms);
}

TEST_CASE("smart_resize clamps and half-even rounding") {
    const PreprocessConfig config;
    // 1x1 hits the min-pixel upscale; 3000x3000 hits the max-pixel downscale exactly; 10000x10 has a 312.5
    // half-even edge (312, not 313) and is held to the 32-pixel minimum edge; 128x64 is exactly min_pixels and
    // skips the resize.
    const std::array<TransformCase, 4> cases{{
        {1, 1, 96, 96},
        {10000, 10, 9984, 32},
        {3000, 3000, 2048, 2048},
        {128, 64, 128, 64},
    }};
    for (const TransformCase& c : cases) {
        CAPTURE(c.width);
        CAPTURE(c.height);
        auto pre = am::vision::preprocess(synthetic_image(c.width, c.height), config);
        REQUIRE_MESSAGE(pre.ok(), pre.error().message);
        CHECK(pre.value().width == c.target_width);
        CHECK(pre.value().height == c.target_height);
        CHECK(pre.value().grid.nx * 32 == c.target_width);
        CHECK(pre.value().grid.ny * 32 == c.target_height);
        CHECK(pre.value().data.size() == static_cast<size_t>(c.target_width) * c.target_height * 3);
    }
}

TEST_CASE("a degenerate aspect ratio is rejected before the resize") {
    // max_pixels bounds the area, not one side: this would target ~916,000 x 32 pixels.
    auto pre = am::vision::preprocess(synthetic_image(200000, 1), PreprocessConfig{});
    REQUIRE_FALSE(pre.ok());
    CHECK(pre.error().message.find("per-side limit") != std::string::npos);
}

TEST_CASE("a solid 1x1 pixel stays constant through the upscale and is normalized per plane") {
    Image image;
    image.width = 1;
    image.height = 1;
    image.rgb8 = {255, 0, 128};
    auto pre = am::vision::preprocess(image, PreprocessConfig{});
    REQUIRE_MESSAGE(pre.ok(), pre.error().message);
    REQUIRE(pre.value().width == 96);
    REQUIRE(pre.value().height == 96);
    const size_t plane = 96 * 96;
    REQUIRE(pre.value().data.size() == plane * 3);
    const float expected = (128.0f / 255.0f - 0.5f) / 0.5f;
    for (size_t i = 0; i < plane; ++i) {
        CHECK(pre.value().data[i] == 1.0f);
        CHECK(pre.value().data[plane + i] == -1.0f);
        CHECK(pre.value().data[2 * plane + i] == expected);
    }
}

TEST_CASE("malformed image bytes fail cleanly") {
    SUBCASE("empty input") {
        auto r = am::vision::load({});
        REQUIRE_FALSE(r.ok());
        CHECK(r.error().message.find("empty") != std::string::npos);
    }
    SUBCASE("unknown bytes") {
        std::vector<std::byte> bytes(64, std::byte{0x5a});
        auto r = am::vision::load(bytes);
        REQUIRE_FALSE(r.ok());
        CHECK(r.error().message.starts_with("cannot decode image"));
    }
    SUBCASE("a PNG signature without a body") {
        const std::array<std::byte, 8> bytes{std::byte{0x89}, std::byte{'P'},  std::byte{'N'},  std::byte{'G'},
                                             std::byte{0x0d}, std::byte{0x0a}, std::byte{0x1a}, std::byte{0x0a}};
        auto r = am::vision::load(bytes);
        REQUIRE_FALSE(r.ok());
        CHECK(r.error().message.starts_with("cannot decode image"));
    }
    SUBCASE("a truncated JPEG") {
        const auto images = am::test::vision_images();
        if (!images) {
            am::test::skip("AUTOMOE_TEST_VISION_IMAGES is not set");
            return;
        }
        const fs::path path = *images / kReference[2].file; // IMG_2986
        if (!fs::exists(path)) {
            am::test::skip("source image not found: " + path.string());
            return;
        }
        std::vector<std::byte> bytes = read_bytes(path);
        bytes.resize(1024);
        auto r = am::vision::load(bytes);
        REQUIRE_FALSE(r.ok());
        CHECK(r.error().message.starts_with("cannot decode image"));
    }
    SUBCASE("preprocess rejects an inconsistent image") {
        Image image;
        image.width = 4;
        image.height = 4;
        image.rgb8.assign(4 * 4 * 3 - 1, 0);
        auto r = am::vision::preprocess(image, PreprocessConfig{});
        REQUIRE_FALSE(r.ok());
        CHECK(r.error().message.find("expected") != std::string::npos);
    }
    SUBCASE("preprocess rejects a zero standard deviation") {
        PreprocessConfig config;
        config.std[1] = 0.0f;
        auto r = am::vision::preprocess(synthetic_image(64, 64), config);
        REQUIRE_FALSE(r.ok());
        CHECK(r.error().message.find("std[1]") != std::string::npos);
    }
}