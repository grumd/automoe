// NemoChonk end-to-end parity against llama.cpp (tools/fixtures/nemochonk_model_fixtures.py): the logits of dump/short
// (one step, and a chunked prefill plus token-by-token decode), dump/code and dump/long; then greedy generation
// through the engine against llama-server's tokens; and prefix-cache reproduction with one-page chunks.

#include "../support/dump_reader.h"
#include "../support/nemochonk_env.h"
#include "../support/parity_metrics.h"
#include "engine/engine.h"
#include "model/nemochonk/nemochonk_loader.h"
#include "nemochonk_rig.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <doctest.h>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>
#include <thread>
#include <vector>

using namespace am;
using namespace std::chrono_literals;
using am::test::compare_f32;
using am::test::compute_kld;
using am::test::DumpReader;
using am::test::KldStats;
using am::test::Metrics;
using am::test::must;
using am::test::top1_matches;

namespace {

std::vector<float> to_host(const float* d, size_t n, const gpu::Stream& stream) {
    std::vector<float> h(n);
    gpu::copy_async(h.data(), d, n * sizeof(float), stream);
    stream.sync();
    return h;
}

void check_logits(const char* what, const std::vector<float>& got, const std::vector<float>& ref, int64_t rows,
                  int64_t n_vocab) {
    const Metrics m = compare_f32(got, ref);
    const int t1 = top1_matches(got, ref, rows, n_vocab);
    const KldStats kl = compute_kld(got, ref, rows, n_vocab);
    std::printf("[nemochonk_parity] %s: rel_rms %.3e max_abs %.3e top1 %d/%lld KLD mean %.4f median %.4f max %.3f\n",
                what, m.rel_rms, m.max_abs, t1, (long long)rows, kl.mean, kl.median, kl.max);
    CHECK(m.rel_rms < 0.25);
    CHECK(kl.median < 0.10);
}

// Prefills tokens [0, end) in chunks of at most `chunk`; the last chunk is `last` tokens with all logits.
std::vector<float> prefill(test::NemochonkRig& rig, std::span<const int32_t> tokens, int64_t chunk, int64_t last,
                           const gpu::Stream& stream) {
    const int64_t T = int64_t(tokens.size());
    int64_t pos = 0;
    while (pos < T - last) {
        const int64_t n = std::min(chunk, T - last - pos);
        must(rig.model->forward(rig.plan(tokens, pos, n, false), rig.rt(), stream.get()));
        pos += n;
    }
    const float* d = must(rig.model->forward(rig.plan(tokens, pos, last, true), rig.rt(), stream.get()));
    return to_host(d, size_t(last * rig.model->config().n_vocab), stream);
}

std::vector<float> rows_of(const std::vector<float>& v, int64_t first, int64_t n, int64_t width) {
    return {v.begin() + first * width, v.begin() + (first + n) * width};
}

struct Generated {
    std::vector<int32_t> tokens;
    FinishReason reason = FinishReason::Length;
    int cached_tokens = 0;
};

Generated generate(Engine& engine, const std::vector<int32_t>& prompt, int max_tokens) {
    std::shared_ptr<Channel> ch = engine.submit({.prompt = prompt,
                                                 .sampling = {},
                                                 .max_tokens = max_tokens,
                                                 .images = {},
                                                 .image_spans = {},
                                                 .stop_tokens = {}});
    Generated out;
    const auto deadline = std::chrono::steady_clock::now() + 900s;
    for (;;) {
        Channel::Events ev = ch->read(100ms);
        out.tokens.insert(out.tokens.end(), ev.tokens.begin(), ev.tokens.end());
        if (ev.finish) {
            out.reason = ev.finish->reason;
            out.cached_tokens = ev.finish->cached_tokens;
            return out;
        }
        if (std::chrono::steady_clock::now() > deadline)
            FAIL("no finish event within 900 s");
    }
}

} // namespace

TEST_CASE("NemoChonk end-to-end logits vs llama.cpp: short, chunked decode, code and long") {
    const std::optional<std::string> path = test::nemochonk_model_path();
    const auto short_dir = test::nemochonk_fixture("dump/short");
    const auto code_dir = test::nemochonk_fixture("dump/code");
    const auto long_dir = test::nemochonk_fixture("dump/long");
    if (!path || !short_dir || !code_dir || !long_dir) {
        test::skip("AUTOMOE_TEST_NEMOCHONK_DIR and the NemoChonk dumps under AUTOMOE_TEST_DATA are required");
        return;
    }
    const DumpReader short_dump = must(DumpReader::open(*short_dir));
    const DumpReader code_dump = must(DumpReader::open(*code_dir));
    const DumpReader long_dump = must(DumpReader::open(*long_dir));
    constexpr int kChunk = 2048;
    const int64_t max_context =
        std::max<int64_t>(int64_t(long_dump.tokens().size()), int64_t(code_dump.tokens().size())) + 64;
    auto rig = test::NemochonkRig::create(*path, int(kChunk), max_context,
                                          int(std::max<int64_t>(int64_t(short_dump.tokens().size()), 64)));
    const NemochonkConfig& c = rig->model->config();
    const int64_t V = c.n_vocab;
    const gpu::Stream& stream = *rig->stream;

    // 1. dump/short in one step
    const std::vector<int32_t>& st = short_dump.tokens();
    const int64_t T_short = int64_t(st.size());
    const std::vector<float> ref_short = short_dump.read_f32("result_output");
    {
        rig->reset_state();
        const float* d = must(rig->model->forward(rig->plan(st, 0, T_short, true), rig->rt(), stream.get()));
        check_logits("short, one step", to_host(d, size_t(T_short * V), stream), ref_short, T_short, V);
    }

    // 2. dump/short as a 32-token prefill, then one token per step (the decode shapes)
    {
        constexpr int64_t kPrefill = 32;
        rig->reset_state();
        const float* d = must(rig->model->forward(rig->plan(st, 0, kPrefill, false), rig->rt(), stream.get()));
        std::vector<float> got = to_host(d, size_t(V), stream);
        for (int64_t t = kPrefill; t < T_short; ++t) {
            d = must(rig->model->forward(rig->plan(st, t, 1, false), rig->rt(), stream.get()));
            const std::vector<float> row = to_host(d, size_t(V), stream);
            got.insert(got.end(), row.begin(), row.end());
        }
        check_logits("short, prefill 32 + decode", got, rows_of(ref_short, kPrefill - 1, T_short - kPrefill + 1, V),
                     T_short - kPrefill + 1, V);
    }

    // 3. dump/code: 64-token shared-block and MoE paths, last 64 logits
    {
        const std::vector<int32_t>& ct = code_dump.tokens();
        rig->reset_state();
        const std::vector<float> got = prefill(*rig, ct, kChunk, 64, stream);
        check_logits("code, last 64", got, code_dump.read_f32("result_output"), 64, V);
    }

    // 4. dump/long: past the top-2048 indexer boundary, last 64 logits
    {
        const std::vector<int32_t>& lt = long_dump.tokens();
        rig->reset_state();
        const std::vector<float> got = prefill(*rig, lt, kChunk, 64, stream);
        check_logits("long, last 64", got, long_dump.read_f32("result_output"), 64, V);
    }
}

TEST_CASE("NemoChonk greedy generation through the engine vs llama-server") {
    const std::optional<std::string> path = test::nemochonk_model_path();
    const auto greedy_dir = test::nemochonk_fixture("greedy");
    if (!path || !greedy_dir) {
        test::skip(
            "AUTOMOE_TEST_NEMOCHONK_DIR and the NemoChonk greedy references under AUTOMOE_TEST_DATA are required");
        return;
    }
    std::vector<std::filesystem::path> files;
    for (const auto& e : std::filesystem::directory_iterator(*greedy_dir))
        if (e.path().extension() == ".json")
            files.push_back(e.path());
    std::sort(files.begin(), files.end());
    REQUIRE(files.size() == 21);

    const GgufModel model = must(GgufModel::open(std::vector<std::string>{*path}));
    Engine engine = must(Engine::create(model, nemochonk_loader(),
                                        {.keep_free_ram_bytes = uint64_t(2048) << 20,
                                         .max_seqs = 1,
                                         .max_context = 8448,
                                         .max_chunk = 2048,
                                         .autotune = false,
                                         .probe_min_h2d_s = 0.0}));
    std::thread runner([&] { engine.run(); });

    int identical = 0;
    int within_noise = 0;
    int failed = 0;
    for (const std::filesystem::path& f : files) {
        CAPTURE(f.filename().string());
        std::ifstream in(f);
        const nlohmann::json j = nlohmann::json::parse(in);
        const std::vector<int32_t> prompt = j["prompt"].get<std::vector<int32_t>>();
        const std::vector<int32_t> ref = j["tokens"].get<std::vector<int32_t>>();
        const Generated got = generate(engine, prompt, int(ref.size()));
        size_t i = 0;
        while (i < ref.size() && i < got.tokens.size() && got.tokens[i] == ref[i])
            ++i;
        if (i == ref.size()) {
            ++identical;
            std::printf("[nemochonk_greedy] %-14s prompt %5zu: %zu/%zu tokens identical\n", f.stem().string().c_str(),
                        prompt.size(), ref.size(), ref.size());
            continue;
        }
        const nlohmann::json& top = j["steps"][i]["top"];
        const double margin = top[0][1].get<double>() - top[1][1].get<double>();
        // Llama's top-2 margin is a logit gap; round-trip to the CPU expert split gives end-to-end logits up to
        // ~3 max-abs from llama.cpp on the native MXFP4 model, so a top-2 swap below 2 logits or any near-tie below
        // 0.25 is within the measured numerical noise (the offloaded experts use the CPU MXFP4 path).
        const double bound = 2.0;
        const int32_t got_tok = i < got.tokens.size() ? got.tokens[i] : -1;
        const bool swap = (margin < bound && got_tok == top[1][0].get<int>()) || margin < 0.25;
        std::printf("[nemochonk_greedy] %-14s prompt %5zu: first divergence at token %zu/%zu (ours %d, llama.cpp "
                    "%d, llama.cpp top-2 %d/%d, margin %.3e)%s\n",
                    f.stem().string().c_str(), prompt.size(), i, ref.size(), got_tok, ref[i], top[0][0].get<int>(),
                    top[1][0].get<int>(), margin, swap ? " top-2 swap within noise" : "");
        if (swap)
            ++within_noise;
        else
            ++failed;
        CHECK_MESSAGE(swap, "divergence at a top-2 margin of ", margin, " (ours ", got_tok, ")");
    }
    std::printf("[nemochonk_greedy] %d/%zu identical, %d diverged by a top-2 swap within llama noise, %d elsewhere\n",
                identical, files.size(), within_noise, failed);
    engine.stop();
    runner.join();
}

TEST_CASE("NemoChonk prefix cache resumes at the turn edge and reproduces the uncached tokens") {
    const std::optional<std::string> path = test::nemochonk_model_path();
    if (!path) {
        test::skip("AUTOMOE_TEST_NEMOCHONK_DIR is required");
        return;
    }
    const GgufModel model = must(GgufModel::open(std::vector<std::string>{*path}));
    Engine engine = must(Engine::create(model, nemochonk_loader(),
                                        {.keep_free_vram_bytes = uint64_t(1024) << 20,
                                         .keep_free_ram_bytes = uint64_t(2048) << 20,
                                         .max_seqs = 1,
                                         .max_context = 512,
                                         .max_chunk = 64,
                                         .autotune = false,
                                         .probe_min_h2d_s = 0.0}));
    std::thread runner([&] { engine.run(); });
    std::vector<int32_t> prompt(200);
    for (size_t i = 0; i < prompt.size(); ++i)
        prompt[i] = int32_t(1000 + (i * 37) % 5000);
    const Generated first = generate(engine, prompt, 8);
    const Generated second = generate(engine, prompt, 8);
    engine.stop();
    runner.join();
    CHECK(first.cached_tokens == 0);
    CHECK(second.cached_tokens == (200 - 16) / 64 * 64);
    CHECK(second.tokens == first.tokens);
    CHECK(first.tokens.size() == 8);
}
