// The assembled vision tower against llama.cpp's per-tensor dumps for the 3 reference images and
// the 3 mmproj quants: the patch embed, the position add, every block output, the post LayerNorm, the merger and the
// final embeddings, plus a determinism check and the encode time. GPU + parity tiers.
#include "../gpu/gpu_test.h"
#include "../support/dump_reader.h"
#include "../support/reference_model.h"
#include "../support/test_env.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"
#include "kernels/arch/arch.h"
#include "kernels/arch/vision.h"
#include "model/qwen4/vision/vision.h"
#include "model/vision_image.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <doctest.h>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using am::gpu::DeviceBuffer;
using am::gpu::Event;
using am::gpu::Stream;
using am::test::DumpReader;
using am::test::must;

// The reference projector files and the per-stage bounds (rel-RMS).
struct Projector {
    const char* name;
    const char* dir;
    const char* env; // the mmproj file's variable, or null for the BF16/F16 files next to the reference model
    double layer_bound;
};

constexpr std::array<Projector, 3> kProjectors{{
    {"BF16", "mmproj-BF16", nullptr, 1.4e-3},
    {"F16", "mmproj-F16", nullptr, 1.4e-3},
    {"Q8_0", "mmproj-Q8_0", "AUTOMOE_TEST_VISION_Q8_MMPROJ", 1.4e-3},
}};

// The patch conv follows the reference's F16 path: F16 im2col columns, the two F32 kernels packed to F16, one
// F16 GEMM per temporal conv with f16 accumulation (CUBLAS_COMPUTE_16F), the two results summed and the bias added in
// f32. llama.cpp's accumulation order inside cuBLAS cannot be reproduced, so the patch stage is that path's
// arithmetic class rather than bit-exact; measured 1.05e-3 at patch_bias / inp_pos_emb (tornado_count_2019, the same
// on all three projectors), and the 27 blocks amplify it to the envelope below. Rounding the patch inputs and kernels
// the way the reference does is what keeps the BF16 image embeddings at 0.83e-2..1.18e-2.
//
// The attention is llama.cpp's own fattn-mma-f16, bit-identical to the dumps' kqv_out. What remains in
// this envelope is not attention but the accumulation class of the rest:
// - The F16 projector's matmuls accumulate in f16 in the reference (CUBLAS_COMPUTE_16F, 3.5e-3 per matmul per the kernel
//   oracle); ours accumulate in fp32. The Q8_0 projector's 1152-wide matmuls are int8 MMQ on both sides (the same
//   kernel, bit-identical per op), but they quantize their activations to q8_1, which amplifies the patch seed more
//   than the float projectors do. BF16 matches ours (bf16 inputs, f32 accumulate), so its rows are the patch seed alone.
// The patch bound is the measured 1.05e-3 + 30%. The block, post-LN and merger stages and the final embeddings use the
// worst measured value per image and projector plus 30%, rounded up to two digits (the per-image `downstream` and
// `image_embd` values this test prints); they still catch structural errors by 10-100x. kernels_oracle is where the
// ops themselves are checked against ggml.
struct ImageBound {
    const char* stem;
    std::array<double, 3> downstream; // blocks, post-LN and merger; BF16, F16, Q8_0
    std::array<double, 3> final;      // image_embd; BF16, F16, Q8_0
};

constexpr std::array<ImageBound, 3> kImages{{
    {"san_juan_valley", {1.2e-2, 4.5e-2, 7.5e-2}, {1.1e-2, 2.8e-2, 4.4e-2}},
    {"tornado_count_2019", {2.9e-2, 3.2e-2, 7.9e-2}, {1.6e-2, 2.0e-2, 3.6e-2}},
    {"kinsey_mess_hall", {1.8e-2, 2.2e-2, 5.2e-2}, {1.6e-2, 1.7e-2, 4.6e-2}},
}};

struct Metrics {
    double rel_rms = 0.0;
    double max_abs = 0.0;
};

Metrics compare(const float* got, const std::vector<float>& want) {
    double sum_d2 = 0.0;
    double sum_r2 = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double d = double(got[i]) - double(want[i]);
        sum_d2 += d * d;
        sum_r2 += double(want[i]) * double(want[i]);
        max_abs = std::max(max_abs, std::abs(d));
    }
    return {sum_r2 > 0.0 ? std::sqrt(sum_d2 / sum_r2) : std::sqrt(sum_d2), max_abs};
}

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

// One "key value" line per entry, as vision_fixtures.py writes manifest.txt.
std::map<std::string, std::string> read_manifest(const fs::path& dir) {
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

std::vector<float> read_device(const float* src, size_t n, const Stream& stream) {
    std::vector<float> out(n);
    am::gpu::copy_async(out.data(), src, n * sizeof(float), stream);
    stream.sync();
    return out;
}

// The per-stage capture slices inside one arena, at the widest image's stride so every image reuses them.
struct Capture {
    explicit Capture(DeviceBuffer a) : arena(std::move(a)) {}

    DeviceBuffer arena;
    float* patch_bias = nullptr;
    float* inp_pos_emb = nullptr;
    std::vector<float*> layers;
    float* norm_b = nullptr;
    float* ffn_up_b = nullptr;
    float* ffn_down = nullptr;

    am::vision::EncodeCapture view() {
        return {patch_bias, inp_pos_emb, layers.data(), norm_b, ffn_up_b, ffn_down};
    }
};

} // namespace

TEST_CASE("the vision tower matches llama.cpp per tensor for 3 images x 3 mmprojs") {
    must(am::kernels::init());
    must(am::kernels::arch_init());
    const auto root = am::test::data_dir("vision");
    if (!root) {
        am::test::skip("the vision fixtures are not present");
        return;
    }
    const auto paths = am::test::reference_paths();
    if (!paths) {
        am::test::skip("AUTOMOE_TEST_MODEL_DIR is not set");
        return;
    }
    const Stream stream = must(Stream::create(0));

    // Preprocess the three images once: the fixture manifest names the source file and the exact grid and target.
    struct ImageCase {
        const char* stem;
        std::array<double, 3> downstream;
        std::array<double, 3> final;
        am::vision::Preprocessed image;
    };
    std::vector<ImageCase> images;
    int64_t max_tokens = 0;
    for (const ImageBound& entry : kImages) {
        const fs::path dir = *root / "mmproj-BF16" / entry.stem;
        if (!fs::is_directory(dir))
            FAIL("fixture directory not found: ", dir.string());
        const auto manifest = read_manifest(dir);
        const fs::path source = manifest.at("image");
        REQUIRE_MESSAGE(fs::exists(source), "source image not found: ", source.string());
        auto decoded = am::vision::load(read_bytes(source));
        REQUIRE_MESSAGE(decoded.ok(), decoded.error().message);
        auto preprocessed = am::vision::preprocess(decoded.value(), am::vision::PreprocessConfig{});
        REQUIRE_MESSAGE(preprocessed.ok(), preprocessed.error().message);
        am::vision::Preprocessed& pp = preprocessed.value();
        CAPTURE(entry.stem);
        const auto grid = parse_size(manifest.at("grid"));
        const auto target = parse_size(manifest.at("target_size"));
        CHECK(pp.grid.nx == grid[0]);
        CHECK(pp.grid.ny == grid[1]);
        CHECK(pp.width == target[0]);
        CHECK(pp.height == target[1]);
        max_tokens = std::max<int64_t>(max_tokens, pp.image_tokens());
        images.push_back({entry.stem, entry.downstream, entry.final, std::move(pp)});
    }

    for (const Projector& projector : kProjectors) {
        CAPTURE(projector.name);
        if (projector.env != nullptr && !am::test::env_set(projector.env)) {
            MESSAGE("[SKIP] ", projector.env, " is not set; ", std::string(projector.name), " is not tested");
            continue;
        }
        const fs::path fixture = *root / projector.dir;
        if (!fs::is_directory(fixture))
            FAIL("fixture directory not found: ", fixture.string());
        const fs::path model_dir = std::getenv("AUTOMOE_TEST_MODEL_DIR");
        const std::string mmproj = projector.env != nullptr
                                       ? std::string(std::getenv(projector.env))
                                       : (model_dir / std::format("mmproj-{}.gguf", projector.name)).string();
        std::vector<std::string> files = *paths;
        files.push_back(mmproj);
        const am::GgufModel model = must(am::GgufModel::open(files));
        am::vision::Model tower = must(am::vision::Model::load(model, 0));
        const am::vision::Config& config = tower.config();
        const int64_t hidden = config.hidden;
        const int64_t merger_in = hidden * config.spatial_merge * config.spatial_merge;
        const int64_t projection = config.projection_dim;
        const size_t max_patch_floats = size_t(max_tokens * config.spatial_merge * config.spatial_merge) * size_t(hidden);
        // patch_bias, inp_pos_emb, the block outputs, norm_b, ffn_up_b ([T, 4*hidden] = the same size) and ffn_down.
        const int64_t n_stage = 2 + config.block_count + 1;
        const size_t arena_floats = size_t(n_stage + 2) * max_patch_floats + size_t(max_tokens * projection);

        Capture capture(must(DeviceBuffer::create(0, arena_floats * sizeof(float))));
        auto* base = static_cast<float*>(capture.arena.data());
        capture.patch_bias = base;
        capture.inp_pos_emb = base + max_patch_floats;
        capture.layers.resize(size_t(config.block_count));
        for (int64_t i = 0; i < config.block_count; ++i)
            capture.layers[size_t(i)] = base + size_t(2 + i) * max_patch_floats;
        capture.norm_b = base + size_t(2 + config.block_count) * max_patch_floats;
        capture.ffn_up_b = base + size_t(n_stage) * max_patch_floats;
        capture.ffn_down = base + size_t(n_stage + 1) * max_patch_floats;
        MESSAGE(std::string(projector.name), ": ", tower.weight_bytes() >> 20, " MiB weights, ",
                tower.workspace_bytes() >> 20, " MiB fixed workspace, ", tower.vram_bytes() >> 20, " MiB VRAM, ",
                capture.arena.bytes() >> 20, " MiB capture");

        double worst_patch = 0.0;
        std::string worst_patch_where;
        double worst_downstream = 0.0;
        std::string worst_downstream_where;
        double worst_final = 0.0;
        std::string worst_final_where;
        double worst_final_max_abs = 0.0;

        const size_t projector_index = size_t(&projector - kProjectors.data());
        for (const ImageCase& image : images) {
            CAPTURE(image.stem);
            const double downstream_bound = image.downstream[projector_index];
            const double final_bound = image.final[projector_index];
            const am::vision::Preprocessed& pp = image.image;
            const int64_t tokens = pp.image_tokens();
            const int64_t n_patch = tokens * config.spatial_merge * config.spatial_merge;
            const DumpReader dump = must(DumpReader::open(fixture / image.stem));

            am::vision::EncodeCapture view = capture.view();
            const float* embeddings = must(tower.encode(pp, stream.get(), &view));
            const std::vector<float> got_embd = read_device(embeddings, size_t(tokens * projection), stream);

            // One row per dumped activation: name, our device buffer, its element count and its bound.
            struct Stage {
                std::string name;
                const float* data;
                size_t n;
                double bound;
                bool final;
            };
            std::vector<Stage> stages;
            stages.push_back({"patch_bias", capture.patch_bias, size_t(n_patch * hidden), projector.layer_bound, false});
            stages.push_back(
                {"inp_pos_emb", capture.inp_pos_emb, size_t(n_patch * hidden), projector.layer_bound, false});
            for (int64_t i = 0; i < config.block_count; ++i)
                stages.push_back({std::format("layer_out-{}", i), capture.layers[size_t(i)],
                                  size_t(n_patch * hidden), downstream_bound, false});
            stages.push_back({"norm_b-27", capture.norm_b, size_t(n_patch * hidden), downstream_bound, false});
            stages.push_back({"ffn_up_b", capture.ffn_up_b, size_t(tokens * merger_in), downstream_bound, false});
            stages.push_back({"ffn_down", capture.ffn_down, size_t(tokens * projection), downstream_bound, false});
            stages.push_back({"image_embd", embeddings, size_t(tokens * projection), final_bound, true});

            Metrics final_m;
            Metrics first_m; // layer_out-0: one block's worth of the reference noise, before it compounds
            std::string image_worst;
            double image_worst_rel = 0.0;
            double image_downstream = 0.0; // the worst non-final stage, what the downstream bound is set from
            double image_worst_max_abs = 0.0;
            for (const Stage& stage : stages) {
                const std::vector<float> want = dump.read_f32(stage.name);
                REQUIRE_MESSAGE(want.size() == stage.n, stage.name, ": the dump has ", want.size(), " values, ours ",
                                stage.n);
                const std::vector<float> got = read_device(stage.data, stage.n, stream);
                const Metrics m = compare(got.data(), want);
                CHECK_MESSAGE(m.rel_rms <= stage.bound, projector.name, "/", image.stem, " ", stage.name,
                              " rel-rms ", m.rel_rms, " exceeds ", stage.bound);
                if (stage.name == "patch_bias" || stage.name == "inp_pos_emb") {
                    if (m.rel_rms > worst_patch) {
                        worst_patch = m.rel_rms;
                        worst_patch_where = std::format("{} {}", image.stem, stage.name);
                    }
                } else if (stage.name == "layer_out-0") {
                    first_m = m;
                }
                if (stage.final) {
                    final_m = m;
                    if (m.rel_rms > worst_final) {
                        worst_final = m.rel_rms;
                        worst_final_where = std::format("{} {}", image.stem, stage.name);
                    }
                    worst_final_max_abs = std::max(worst_final_max_abs, m.max_abs);
                } else {
                    image_downstream = std::max(image_downstream, m.rel_rms);
                    if (m.rel_rms > worst_downstream) {
                        worst_downstream = m.rel_rms;
                        worst_downstream_where = std::format("{} {}", image.stem, stage.name);
                    }
                }
                if (m.rel_rms > image_worst_rel) {
                    image_worst_rel = m.rel_rms;
                    image_worst_max_abs = m.max_abs;
                    image_worst = stage.name;
                }
            }

            // Determinism: a second encode of the same image is bit-identical, with capture off.
            auto start = must(Event::create(0, true));
            auto stop = must(Event::create(0, true));
            start.record(stream);
            const float* again = must(tower.encode(pp, stream.get()));
            stop.record(stream);
            stop.sync();
            const std::vector<float> got_again = read_device(again, size_t(tokens * projection), stream);
            REQUIRE(got_again.size() == got_embd.size());
            const bool identical =
                std::memcmp(got_again.data(), got_embd.data(), got_embd.size() * sizeof(float)) == 0;
            CHECK_MESSAGE(identical, projector.name, "/", image.stem, ": the second encode differs");
            MESSAGE(std::format("{}/{}: {} image tokens, layer_out-0 {:.3e}, worst {} rel-rms {:.3e} max-abs {:.3e}, "
                                "downstream {:.3e}, image_embd rel-rms {:.3e} max-abs {:.3e}, {:.1f} ms",
                                projector.name, image.stem, tokens, first_m.rel_rms, image_worst, image_worst_rel,
                                image_worst_max_abs, image_downstream, final_m.rel_rms, final_m.max_abs,
                                stop.elapsed_ms_since(start)));
        }

        MESSAGE(std::format("{}: worst patch {:.3e} ({}), worst downstream {:.3e} ({}), worst image_embd {:.3e} "
                            "(max-abs {:.3e}, {})",
                            projector.name, worst_patch, worst_patch_where, worst_downstream, worst_downstream_where,
                            worst_final, worst_final_max_abs, worst_final_where));
        CHECK(worst_patch <= projector.layer_bound);
    }
}
