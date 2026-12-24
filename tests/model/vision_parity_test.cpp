// The assembled vision tower against llama.cpp's per-tensor dumps for the 3 reference images and
// the 3 mmproj quants: the patch embed, the position add, every block output, the post LayerNorm, the merger and the
// final embeddings, plus a determinism check and the encode time. GPU + parity tiers.
#include "../gpu/gpu_test.h"
#include "../support/dump_reader.h"
#include "../support/gguf_writer.h"
#include "../support/page_tables.h"
#include "../support/ram_budget.h"
#include "../support/reference_model.h"
#include "../support/test_env.h"
#include "../support/text_view.h"
#include "base/cpu.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"
#include "kernels/arch/arch.h"
#include "kernels/arch/vision.h"
#include "model/qwen4/qwen4.h"
#include "model/qwen4/vision/vision.h"
#include "model/vision_image.h"
#include "runtime/kv_pool.h"
#include "runtime/moe.h"
#include "runtime/state_slots.h"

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

std::vector<std::byte> read_device_bytes(const void* src, size_t bytes, const Stream& stream) {
    std::vector<std::byte> out(bytes);
    am::gpu::copy_async(out.data(), src, bytes, stream);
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

TEST_CASE("the reference model loads its vision projector and counts it in dense bytes") {
    const std::optional<std::vector<std::string>> paths = am::test::reference_paths();
    if (!paths) {
        am::test::skip("AUTOMOE_TEST_MODEL_DIR is not set");
        return;
    }
    const std::filesystem::path dir(std::getenv("AUTOMOE_TEST_MODEL_DIR"));
    const std::string mmproj = (dir / "mmproj-BF16.gguf").string();
    REQUIRE_MESSAGE(std::filesystem::exists(mmproj), "mmproj not found: ", mmproj);

    std::vector<std::string> with_vision = *paths;
    with_vision.push_back(mmproj);
    const am::GgufModel model = must(am::GgufModel::open(with_vision));
    CHECK(model.has_mmproj());

    am::Qwen4 q = must(am::Qwen4::load(model, 0));
    REQUIRE(q.has_vision());
    const am::vision::Model* v = q.vision();
    REQUIRE(v != nullptr);
    CHECK(v->path() == mmproj);
    CHECK(v->config().block_count == 27);
    CHECK(v->config().hidden == 1152);
    CHECK(v->weight_bytes() == 902802368);
    CHECK(v->vram_bytes() - v->workspace_bytes() == 902807552); // 256-byte aligned starts
    CHECK(v->workspace_bytes() >= (size_t(850) << 20));          // the fixed tower workspace, sized for 16,384 vision tokens
    CHECK(v->type_summary().find("BF16 x110") != std::string::npos);

    // A few uploaded tensors equal their mapped bytes.
    const am::gpu::Stream stream = must(am::gpu::Stream::create(0));
    const auto check_weight = [&](const am::vision::Weight& w) {
        REQUIRE(w.tensor != nullptr);
        REQUIRE(w.data != nullptr);
        const size_t n = std::min<size_t>(4096, w.tensor->bytes);
        std::vector<std::byte> got(n);
        std::vector<std::byte> expected(n);
        REQUIRE(am::read_tensor_range(*w.tensor, 0, expected).ok());
        am::gpu::copy_async(got.data(), w.data, n, stream);
        stream.sync();
        CHECK(std::memcmp(got.data(), expected.data(), n) == 0);
    };
    check_weight(v->weights().patch_embd[0]);
    check_weight(v->weights().blocks[26].ffn_down_weight);
    check_weight(v->weights().mm2_weight);

    // The Qwen4::encode_image wrapper runs the same tower and rejects an image whose grid does not match its pixels.
    am::vision::Preprocessed image;
    image.width = 128;
    image.height = 96;
    image.grid = {4, 3};
    image.data.resize(size_t(128 * 96 * 3));
    for (size_t i = 0; i < image.data.size(); ++i)
        image.data[i] = float(int(i * 37 % 255)) / 127.5f - 1.0f;
    const size_t embd_bytes = size_t(12 * v->config().projection_dim) * 4;
    const std::vector<std::byte> first =
        read_device_bytes(must(q.encode_image(image, stream.get())), embd_bytes, stream);
    const std::vector<std::byte> second =
        read_device_bytes(must(q.encode_image(image, stream.get())), embd_bytes, stream);
    CHECK(std::memcmp(first.data(), second.data(), embd_bytes) == 0);
    size_t finite = 0;
    for (size_t i = 0; i < embd_bytes / 4; ++i)
        finite += std::isfinite(reinterpret_cast<const float*>(first.data())[i]);
    CHECK(finite == embd_bytes / 4);
    am::vision::Preprocessed wrong = image;
    wrong.grid.nx = 3;
    CHECK_FALSE(q.encode_image(wrong, stream.get()).ok());

    // The dense plan covers the text tensors and the projector.
    uint64_t text_bytes = 0;
    for (const am::TensorInfo& t : model.tensors()) {
        const bool mtp = t.name.starts_with("blk.40.");
        const bool expert = t.name.ends_with("_exps.weight");
        const bool mm = t.file_index == model.mmproj_file();
        const bool ple = t.name == "per_layer_token_embd.weight";
        if (!mtp && !expert && !ple && !mm)
            text_bytes += t.bytes;
    }
    CHECK(q.dense_bytes() >= text_bytes + v->vram_bytes()); // the projector's weights and its workspace
}

TEST_CASE("two images encode independently through the tower's shared staging buffer") {
    const std::optional<std::vector<std::string>> paths = am::test::reference_paths();
    if (!paths) {
        am::test::skip("AUTOMOE_TEST_MODEL_DIR is not set");
        return;
    }
    const auto root = am::test::data_dir("vision/mmproj-BF16");
    if (!root) {
        am::test::skip("the vision fixtures are not present");
        return;
    }
    const std::filesystem::path model_dir(std::getenv("AUTOMOE_TEST_MODEL_DIR"));
    std::vector<std::string> with_vision = *paths;
    with_vision.push_back((model_dir / "mmproj-BF16.gguf").string());
    const am::GgufModel model = must(am::GgufModel::open(with_vision));
    am::Qwen4 q = must(am::Qwen4::load(model, 0));
    const am::vision::Model* v = q.vision();
    REQUIRE(v != nullptr);
    const am::gpu::Stream stream = must(am::gpu::Stream::create(0));

    // Two different images, 4,056 and 770 tokens: the tower's one pinned staging buffer must not carry image 0's
    // pixels into image 1's encode, and each paired result must equal the image's solo encode bit for bit.
    const auto preprocess_fixture = [&](const char* stem, int64_t tokens) {
        const std::filesystem::path dir = *root / stem;
        const std::filesystem::path source = read_manifest(dir).at("image");
        REQUIRE_MESSAGE(std::filesystem::exists(source), "source image not found: ", source.string());
        am::vision::Image decoded = must(am::vision::load(read_bytes(source)));
        am::vision::Preprocessed prepared = must(am::vision::preprocess(decoded, am::vision::PreprocessConfig{}));
        CHECK(prepared.image_tokens() == tokens);
        return prepared;
    };
    const am::vision::Preprocessed a = preprocess_fixture("san_juan_valley", 4056);
    const am::vision::Preprocessed b = preprocess_fixture("tornado_count_2019", 770);
    const size_t row_bytes = size_t(q.config().n_embd) * sizeof(float);
    const size_t bytes_a = size_t(a.image_tokens()) * row_bytes;
    const size_t bytes_b = size_t(b.image_tokens()) * row_bytes;
    am::gpu::DeviceBuffer solo_a = must(am::gpu::DeviceBuffer::create(0, bytes_a));
    am::gpu::DeviceBuffer solo_b = must(am::gpu::DeviceBuffer::create(0, bytes_b));
    am::gpu::DeviceBuffer pair_a = must(am::gpu::DeviceBuffer::create(0, bytes_a));
    am::gpu::DeviceBuffer pair_b = must(am::gpu::DeviceBuffer::create(0, bytes_b));
    must(q.encode_image_copy(a, static_cast<float*>(solo_a.data()), stream.get()));
    must(q.encode_image_copy(b, static_cast<float*>(solo_b.data()), stream.get()));
    must(q.encode_image_copy(a, static_cast<float*>(pair_a.data()), stream.get()));
    must(q.encode_image_copy(b, static_cast<float*>(pair_b.data()), stream.get()));
    CHECK(read_device_bytes(solo_a.data(), bytes_a, stream) == read_device_bytes(pair_a.data(), bytes_a, stream));
    CHECK(read_device_bytes(solo_b.data(), bytes_b, stream) == read_device_bytes(pair_b.data(), bytes_b, stream));
}

TEST_CASE("a prefill chunk that starts inside an image copies only its subrange") {
    const std::optional<std::vector<std::string>> paths = am::test::reference_paths();
    if (!paths) {
        am::test::skip("AUTOMOE_TEST_MODEL_DIR is not set");
        return;
    }
    const std::filesystem::path model_dir(std::getenv("AUTOMOE_TEST_MODEL_DIR"));
    std::vector<std::string> with_vision = *paths;
    with_vision.push_back((model_dir / "mmproj-BF16.gguf").string());
    const am::GgufModel model = must(am::GgufModel::open(with_vision));
    am::Qwen4 q = must(am::Qwen4::load(model, 0));
    const am::Qwen4Config& c = q.config();
    const am::gpu::Stream stream = must(am::gpu::Stream::create(0));

    // Four text cells, vision_start, a 4x3 image (12 cells), vision_end, seven text cells: 25 cells total.
    constexpr int kFirstImage = 5;
    constexpr int kImageTokens = 12;
    std::vector<int32_t> tokens{248045, 846, 198, 248045, 248053};
    tokens.resize(tokens.size() + kImageTokens, 248056);
    tokens.push_back(248054);
    for (const int32_t id : {198, 248045, 74455, 198, 248068, 13, 198})
        tokens.push_back(id);
    const int64_t T = int64_t(tokens.size());
    REQUIRE(T == 25);
    std::vector<int32_t> flat_positions(size_t(4 * T));
    std::vector<std::array<int32_t, 4>> positions(static_cast<size_t>(T));
    for (int64_t i = 0; i < T; ++i) {
        std::array<int32_t, 4> p{};
        if (i >= kFirstImage && i < kFirstImage + kImageTokens) {
            const int row = int(i - kFirstImage) / 4;
            const int col = int(i - kFirstImage) % 4;
            p = {5, 5 + row, 5 + col, 0};
        } else if (i < kFirstImage) {
            p = {int32_t(i), int32_t(i), int32_t(i), 0};
        } else {
            const int32_t pos = 10 + int32_t(i - (kFirstImage + kImageTokens + 1));
            p = {pos, pos, pos, 0};
        }
        positions[size_t(i)] = p;
        for (int s = 0; s < 4; ++s)
            flat_positions[size_t(4 * i + s)] = p[size_t(s)];
    }
    // The history: the model derives each token's indexer block-first position and PLE predecessors from it.
    const am::SequenceView view{.id = 1, .tokens = tokens, .prompt_positions = positions, .n_prompt = T, .gen_pos0 = T};

    am::vision::Preprocessed image;
    image.width = 128;
    image.height = 96;
    image.grid = {4, 3};
    image.data.resize(size_t(image.width) * image.height * 3);
    for (size_t i = 0; i < image.data.size(); ++i)
        image.data[i] = float(int(i * 37 % 255)) / 127.5f - 1.0f;

    am::ExpertStore store =
        must(am::ExpertStore::load(q.moe_layers(), am::detect_cpu(), am::test::default_ram_budget()));
    am::MoeExecutor moe = must(am::MoeExecutor::create(store, 0, int(T), am::MoeExecutor::cache_floor_bytes(store)));
    am::KvPool kv = must(am::KvPool::create(0, c.kv_geometry(64), 2));
    am::StateSlots states = must(am::StateSlots::create(0, c.state_layout(), 2));
    must(q.reserve({.max_tokens = int(T), .max_seqs = 1, .max_context = 64, .max_logit_rows = 1, .page_tokens = 64}));
    const am::ModelRuntime rt{.moe = &moe, .kv = std::span(&kv, 1), .states = &states};

    am::gpu::DeviceBuffer embeddings =
        must(am::gpu::DeviceBuffer::create(0, size_t(kImageTokens) * size_t(c.n_embd) * sizeof(float)));
    must(q.encode_image_copy(image, static_cast<float*>(embeddings.data()), stream.get()));
    std::vector<int32_t> image_cells;
    for (int32_t r = 0; r < kImageTokens; ++r)
        image_cells.push_back(kFirstImage + r);
    const am::ImageSlice slice{.cells = image_cells,
                               .embeddings = {static_cast<const float*>(embeddings.data()), nullptr}};

    am::test::TempDir dir;
    const std::filesystem::path full_dir = dir.path / "full";
    const std::filesystem::path chunk_dir = dir.path / "chunk";
    std::filesystem::create_directories(full_dir);
    std::filesystem::create_directories(chunk_dir);
    const int page_full = kv.allocate();
    const int page_chunk = kv.allocate();
    REQUIRE(page_full >= 0);
    REQUIRE(page_chunk >= 0);
    const am::test::OneTable pt_full(std::span<const int32_t>(&page_full, 1));
    const am::test::OneTable pt_chunk(std::span<const int32_t>(&page_chunk, 1));
    const int slot_full = states.allocate();
    const int slot_chunk = states.allocate();
    REQUIRE(slot_full >= 0);
    REQUIRE(slot_chunk >= 0);

    // The reference: the whole prompt in one chunk.
    am::StepPlan full;
    full.tokens = tokens;
    full.seqs = {{.state_slot = slot_full,
                  .first_token = 0,
                  .n_tokens = int(T),
                  .start_pos = 0,
                  .start_tok = 0,
                  .positions = flat_positions,
                  .kv_pages = pt_full,
                  .seq = &view,
                  .snapshot_slot = -1,
                  .snapshot_tok = -1,
                  .images = std::span<const am::ImageSlice>(&slice, 1)}};
    must(q.forward(full, rt, stream.get(), full_dir.string().c_str()));

    // Chunks [0, 10) and [10, 25): the second starts at image row 5, so its splice copy has src_row = 5.
    am::StepPlan first;
    first.tokens = std::span(tokens).first(10);
    first.seqs = {{.state_slot = slot_chunk,
                   .first_token = 0,
                   .n_tokens = 10,
                   .start_pos = 0,
                   .start_tok = 0,
                   .positions = std::span(flat_positions).first(40),
                   .kv_pages = pt_chunk,
                   .seq = &view,
                   .snapshot_slot = -1,
                   .snapshot_tok = -1,
                   .images = std::span<const am::ImageSlice>(&slice, 1)}};
    must(q.forward(first, rt, stream.get()));
    am::StepPlan second;
    second.tokens = std::span(tokens).subspan(10);
    second.seqs = {{.state_slot = slot_chunk,
                    .first_token = 0,
                    .n_tokens = int(T) - 10,
                    .start_pos = positions[10][0],
                    .start_tok = 10,
                    .positions = std::span(flat_positions).subspan(40),
                    .kv_pages = pt_chunk,
                    .seq = &view,
                    .snapshot_slot = -1,
                    .snapshot_tok = -1,
                    .images = std::span<const am::ImageSlice>(&slice, 1)}};
    must(q.forward(second, rt, stream.get(), chunk_dir.string().c_str()));

    const am::test::DumpReader full_dump = must(am::test::DumpReader::open(full_dir));
    const am::test::DumpReader chunk_dump = must(am::test::DumpReader::open(chunk_dir));
    const std::vector<float> full_embed = full_dump.read_f32("model.input_embed");
    const std::vector<float> chunk_embed = chunk_dump.read_f32("model.input_embed");
    REQUIRE(full_embed.size() == size_t(c.n_embd) * size_t(T));
    REQUIRE(chunk_embed.size() == size_t(c.n_embd) * size_t(T - 10));
    // Cells 10..16 are image rows 5..11 in both dumps; they must be identical.
    CHECK(std::memcmp(full_embed.data() + 10 * c.n_embd, chunk_embed.data(), 7 * size_t(c.n_embd) * sizeof(float)) ==
          0);
}
