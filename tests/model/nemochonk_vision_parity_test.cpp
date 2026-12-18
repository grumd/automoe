// The NemoChonk Pixtral vision tower against llama.cpp's mtmd per-image dumps
// (tools/fixtures/nemochonk_vision_fixtures.py): preprocessing pixels/grid/target size, every block output and the
// final image embeddings for the three reference images.
//
// The end-to-end image_embd tolerance is wide because this tower amplifies small numeric differences by ~100x: its
// residual stream grows to rms 3049 at layer_out-29 (outlier channels up to 3.67e5), and each block's BF16 matmuls
// round slight input differences to different BF16 values. llama.cpp computes its patch conv as F16 im2col +
// CUBLAS_COMPUTE_16F (F16 accumulation, order not reproducible; ~1.3e-3 at pre_ln), while automoe's patch conv is
// exact F32; our attention kernel is bit-identical to llama.cpp's fattn-mma-f16 over the same F16 q/k/v (checked
// against the dump's kqv_out-0), and with the reference's pre_ln fed into block 0 our block output is 4.9e-4 at L0.
// Feeding the exact reference pre_ln still reaches 5.2e-2 at image_embd from the per-op BF16/F16 rounding alone, so
// the measured 9-12% is the tower's conditioning, not a broken op: layer_out-0 stays <= 4.1e-3 and the bounds below
// leave room for the measured spread while catching a structural error (which is O(1)) by an order of magnitude.

#include "../gpu/gpu_test.h"
#include "../support/dump_reader.h"
#include "../support/nemochonk_env.h"
#include "../support/parity_metrics.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/arch/arch.h"
#include "kernels/kernels.h"
#include "model/nemochonk/vision/vision.h"
#include "model/vision_image.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <doctest.h>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <string>
#include <vector>

using namespace am;
using am::test::compare_f32;
using am::test::DumpReader;
using am::test::Metrics;
using am::test::must;

namespace {

std::vector<std::byte> read_bytes(const std::filesystem::path& path) {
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

std::map<std::string, std::string> read_manifest(const std::filesystem::path& dir) {
    std::ifstream in(dir / "manifest.txt");
    REQUIRE_MESSAGE(in, "cannot open ", (dir / "manifest.txt").string());
    std::map<std::string, std::string> out;
    std::string line;
    while (std::getline(in, line)) {
        const size_t space = line.find(' ');
        if (space != std::string::npos)
            out[line.substr(0, space)] = line.substr(space + 1);
    }
    return out;
}

std::array<int, 2> parse_size(const std::string& text) {
    const size_t x = text.find('x');
    REQUIRE(x != std::string::npos);
    return {std::atoi(text.substr(0, x).c_str()), std::atoi(text.substr(x + 1).c_str())};
}

constexpr std::array<const char*, 3> kImages = {"san_juan_valley", "tornado_count_2019", "kinsey_mess_hall"};

} // namespace

TEST_CASE("the NemoChonk vision tower matches llama.cpp image embeddings for the three reference images") {
    const std::optional<std::string> model_path = test::nemochonk_model_path();
    const std::optional<std::string> mmproj_path = test::nemochonk_mmproj_path();
    if (!model_path || !mmproj_path) {
        test::skip("AUTOMOE_TEST_NEMOCHONK_DIR with an mmproj-*.gguf is required");
        return;
    }
    const std::filesystem::path mmproj(*mmproj_path);
    const std::string strip = mmproj.stem().string();
    const auto root = test::nemochonk_fixture("vision/" + strip);
    if (!root) {
        test::skip("the NemoChonk vision fixtures are not present");
        return;
    }
    must(kernels::init());
    must(kernels::arch_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    const GgufModel gguf = must(GgufModel::open(std::vector<std::string>{*model_path, *mmproj_path}));
    am::nemochonk::vision::Model tower = must(am::nemochonk::vision::Model::load(gguf, 0));
    const auto& config = tower.config();
    auto d_out = must(gpu::DeviceBuffer::create(0, size_t(config.max_image_tokens()) * size_t(config.projection_dim) *
                                                       sizeof(float)));
    const size_t max_patch_elems = size_t(config.max_patch_tokens()) * size_t(config.hidden);
    auto d_capture =
        must(gpu::DeviceBuffer::create(0, size_t(config.block_count) * max_patch_elems * sizeof(float)));
    std::vector<float*> capture_ptrs(size_t(config.block_count));
    for (int il = 0; il < config.block_count; ++il)
        capture_ptrs[size_t(il)] = static_cast<float*>(d_capture.data()) + size_t(il) * max_patch_elems;
    am::nemochonk::vision::EncodeCapture capture{.layer_out = capture_ptrs.data()};

    for (const char* stem : kImages) {
        CAPTURE(stem);
        const std::filesystem::path dir = *root / stem;
        REQUIRE_MESSAGE(std::filesystem::is_directory(dir), "fixture not found: ", dir.string());
        const auto manifest = read_manifest(dir);
        const std::filesystem::path source = manifest.at("image");
        REQUIRE_MESSAGE(std::filesystem::exists(source), "source image not found: ", source.string());
        const auto decoded = must(am::vision::load(read_bytes(source)));
        auto pre_r = am::vision::preprocess(decoded, tower.preprocess_config());
        REQUIRE_MESSAGE(pre_r.ok(), pre_r.error().message);
        am::vision::Preprocessed& pp = pre_r.value();
        const auto target = parse_size(manifest.at("target_size"));
        CHECK(pp.width == target[0]);
        CHECK(pp.height == target[1]);
        const int nx = pp.width / (config.patch * config.spatial_merge);
        const int ny = pp.height / (config.patch * config.spatial_merge);
        CHECK(pp.grid.nx == nx);
        CHECK(pp.grid.ny == ny);
        CHECK(pp.image_tokens() == nx * ny);

        const DumpReader dump = must(DumpReader::open(dir));
        if (dump.has("inp_raw")) {
            const std::vector<float> want_pixels = dump.read_f32("inp_raw");
            const Metrics mp = compare_f32(pp.data, want_pixels);
            std::printf("[nemochonk_vision] %s inp_raw: rel_rms %.3e max_abs %.3e\n", stem, mp.rel_rms, mp.max_abs);
            CHECK(mp.rel_rms < 3e-3);
        }

        const size_t n_out = size_t(pp.image_tokens()) * size_t(config.projection_dim);
        REQUIRE(d_out.bytes() >= n_out * sizeof(float));
        const float* dev = must(tower.encode(pp, stream.get(), nullptr, &capture));
        gpu::copy_async(static_cast<float*>(d_out.data()), dev, n_out * sizeof(float), stream);
        stream.sync();
        std::vector<float> got(n_out);
        gpu::copy_async(got.data(), d_out.data(), n_out * sizeof(float), stream);
        stream.sync();

        // Determinism: a second encode is bit-identical.
        const float* dev2 = must(tower.encode(pp, stream.get()));
        gpu::copy_async(static_cast<float*>(d_out.data()), dev2, n_out * sizeof(float), stream);
        stream.sync();
        std::vector<float> got_again(n_out);
        gpu::copy_async(got_again.data(), d_out.data(), n_out * sizeof(float), stream);
        stream.sync();
        CHECK(std::memcmp(got.data(), got_again.data(), n_out * sizeof(float)) == 0);

        // Per-block parity against llama.cpp's layer_out-N (all patch tokens).
        const int64_t n_patch = int64_t(pp.image_tokens()) * int64_t(config.spatial_merge) * config.spatial_merge;
        double worst_layer = 0.0;
        int worst_il = -1;
        for (int il = 0; il < config.block_count; ++il) {
            const std::string name = std::format("layer_out-{}", il);
            if (!dump.has(name))
                continue;
            const std::vector<float> want_l = dump.read_f32(name);
            REQUIRE(int64_t(want_l.size()) == n_patch * config.hidden);
            std::vector<float> got_l(size_t(want_l.size()));
            gpu::copy_async(got_l.data(), capture_ptrs[size_t(il)], got_l.size() * sizeof(float), stream);
            stream.sync();
            const Metrics lm = compare_f32(got_l, want_l);
            if (il == 0)
                CHECK(lm.rel_rms < 8e-3);
            CHECK(lm.rel_rms < 1.6e-1);
            if (lm.rel_rms > worst_layer) {
                worst_layer = lm.rel_rms;
                worst_il = il;
            }
        }
        std::printf("[nemochonk_vision] %s layer_out worst: L%02d rel_rms %.3e\n", stem, worst_il, worst_layer);

        // llama.cpp's Pixtral image_embd keeps [IMG_BREAK] rows (one per row except the last) in the image chunk;
        // automoe splices only the nx*ny image embeddings and uses the token embedding for the break cells.
        const std::vector<float> dump_embd = dump.read_f32("image_embd");
        const size_t projection = size_t(config.projection_dim);
        const int64_t n_dump_tokens = int64_t(dump_embd.size() / projection);
        REQUIRE(n_dump_tokens == int64_t(nx) * ny + ny - 1);
        std::vector<float> want(n_out);
        for (int row = 0; row < ny; ++row) {
            for (int col = 0; col < nx; ++col) {
                const int64_t src_row = int64_t(row) * (nx + 1) + col;
                std::copy_n(dump_embd.data() + src_row * int64_t(projection), projection,
                            want.data() + (size_t(row) * nx + size_t(col)) * projection);
            }
        }
        const Metrics m = compare_f32(got, want);
        std::printf("[nemochonk_vision] %s: %d image tokens, image_embd rel_rms %.3e max_abs %.3e\n", stem,
                    pp.image_tokens(), m.rel_rms, m.max_abs);
        CHECK(m.rel_rms < 1.6e-1);
    }
}
