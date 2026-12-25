// Real-weight Hy4.1-flash SigLIP2 + Conv2d vision tower parity against llama.cpp mtmd image_embd dumps.
#include "../gpu/gpu_test.h"
#include "../support/dump_reader.h"
#include "../support/parity_metrics.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"
#include "model/hy_v4_flash/vision/vision.h"
#include "model/vision_image.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <doctest.h>
#include <filesystem>
#include <fstream>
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

} // namespace

TEST_CASE("HyV4Flash vision tower matches llama.cpp mtmd image_embd across aspect ratios") {
    const char* model_env = std::getenv("AUTOMOE_HY4_VISION_MODEL");
    const char* mmproj_env = std::getenv("AUTOMOE_HY4_VISION_MMPROJ");
    const char* dump_env = std::getenv("AUTOMOE_HY4_VISION_DUMP_DIR");
    if (!model_env || !mmproj_env || !dump_env || !*model_env || !*mmproj_env || !*dump_env) {
        test::skip("AUTOMOE_HY4_VISION_{MODEL,MMPROJ,DUMP_DIR} are required");
        return;
    }

    gpu::set_device(0);
    must(kernels::init());
    gpu::Stream stream = must(gpu::Stream::create(0));

    const GgufModel gguf = must(GgufModel::open(std::vector<std::string>{model_env, mmproj_env}));
    am::hy_v4_flash::vision::Model tower = must(am::hy_v4_flash::vision::Model::load(gguf, 0));
    const int64_t proj_dim = tower.config().projection_dim;

    const std::filesystem::path root(dump_env);
    for (const char* name : {"square", "wide", "tall"}) {
        const std::filesystem::path img_path = root / (std::string(name) + ".png");
        const std::filesystem::path dump_dir = root / (std::string("dump_") + name);
        INFO("image: ", name);

        const auto decoded = must(am::vision::load(read_bytes(img_path)));
        const am::vision::Preprocessed pp = must(am::vision::preprocess(decoded, tower.preprocess_config()));
        const float* d_emb = must(tower.encode(pp, stream.get()));
        const size_t n_floats = size_t(pp.image_tokens()) * size_t(proj_dim);
        std::vector<float> got(n_floats);
        gpu::copy_async(got.data(), d_emb, n_floats * sizeof(float), stream);
        stream.sync();

        const DumpReader dump = must(DumpReader::open(dump_dir));
        const std::vector<float> ref = dump.read_f32("image_embd");
        REQUIRE(ref.size() == got.size());

        const Metrics m = compare_f32(got, ref);
        std::printf("[hy_v4_flash_vision] %s: %d tokens, image_embd rel_rms %.3e max_abs %.3e\n", name,
                    pp.image_tokens(), m.rel_rms, m.max_abs);
        CHECK(m.rel_rms < 5e-2);
    }
}
