// Gemma 4 end-to-end parity against llama.cpp (tools/fixtures/gemma4_model_fixtures.py): the logits of dump/short (one
// step, and a chunked prefill plus token-by-token decode), dump/code (2072 tokens) and dump/long (7909 tokens, last
// layer output and logits at both edges); then greedy generation through the engine, token by token against
// llama-server's, where a divergence is allowed only at a near-tie of llama.cpp's top-2 logits.

#include "../support/dump_reader.h"
#include "../support/gemma4_env.h"
#include "../support/gguf_writer.h"
#include "../support/parity_metrics.h"
#include "engine/engine.h"
#include "gemma4_rig.h"
#include "model/gemma4/gemma4_loader.h"

#include <chrono>
#include <cstdio>
#include <doctest.h>
#include <filesystem>
#include <format>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>
#include <thread>
#include <vector>

using namespace am;
using namespace std::chrono_literals;
using am::test::as;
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

// Logits parity of `rows` rows. The UD-Q4_K_XL activations are chaotic under q8_1 rounding: llama.cpp against
// itself (fusion on/off, -ub 16/512) shows median KLD up to 0.10, output rel-RMS up to 0.08 and l_out deviations up
// to 0.3 on these prompts. The bounds sit just above that noise.
void check_logits(const char* what, const std::vector<float>& got, const std::vector<float>& ref, int64_t rows,
                  int64_t n_vocab) {
    const Metrics m = compare_f32(got, ref);
    const int t1 = top1_matches(got, ref, rows, n_vocab);
    const KldStats kl = compute_kld(got, ref, rows, n_vocab);
    std::printf("[gemma4_parity] %s: rel_rms %.3e max_abs %.3e top1 %d/%lld KLD mean %.4f median %.4f max %.3f\n", what,
                m.rel_rms, m.max_abs, t1, (long long)rows, kl.mean, kl.median, kl.max);
    CHECK(m.rel_rms < 0.25);
    CHECK(kl.median < 0.10);
}

// Prefills tokens [0, end) of `tokens` in chunks of at most `chunk`; the last chunk is `last` tokens with all logits.
// Returns the last chunk's logits.
std::vector<float> prefill(test::Gemma4Rig& rig, std::span<const int32_t> tokens, int64_t chunk, int64_t last,
                           const gpu::Stream& stream, std::vector<float>* first_rows = nullptr) {
    const int64_t T = int64_t(tokens.size());
    const int64_t E = rig.model->config().n_embd;
    int64_t pos = 0;
    while (pos < T - last) {
        const int64_t n = std::min(chunk, T - last - pos);
        must(rig.model->forward(rig.plan(tokens, pos, n, false), rig.rt, stream.get()));
        if (pos == 0 && first_rows != nullptr)
            *first_rows = to_host(rig.model->residual_ptr(), size_t(64 * E), stream);
        pos += n;
    }
    const float* d = must(rig.model->forward(rig.plan(tokens, pos, last, true), rig.rt, stream.get()));
    return to_host(d, size_t(last * rig.model->config().n_vocab), stream);
}

std::vector<float> rows_of(const std::vector<float>& v, int64_t first, int64_t n, int64_t width) {
    return {v.begin() + first * width, v.begin() + (first + n) * width};
}

} // namespace

TEST_CASE("gemma4 end-to-end logits vs llama.cpp: short, chunked decode, code and long") {
    const std::optional<std::string> path = test::gemma4_model_path();
    const auto short_dir = test::gemma4_fixture("dump/short");
    const auto code_dir = test::gemma4_fixture("dump/code");
    const auto long_dir = test::gemma4_fixture("dump/long");
    if (!path || !short_dir || !code_dir || !long_dir) {
        test::skip("AUTOMOE_TEST_GEMMA4_DIR and the gemma4 dumps under AUTOMOE_TEST_DATA are required");
        return;
    }
    const DumpReader short_dump = must(DumpReader::open(*short_dir));
    const DumpReader code_dump = must(DumpReader::open(*code_dir));
    const DumpReader long_dump = must(DumpReader::open(*long_dir));
    constexpr int kChunk = 2048;
    auto rig = test::Gemma4Rig::create(*path, kChunk, 8192, 64, size_t(6) << 30);
    const Gemma4Config& c = rig->model->config();
    const int64_t V = c.n_vocab;
    const int64_t E = c.n_embd;
    const gpu::Stream stream = must(gpu::Stream::create(0));

    // 1. dump/short in one step, with the activation dump
    const std::vector<int32_t>& st = short_dump.tokens();
    const int64_t T_short = int64_t(st.size());
    const std::vector<float> ref_short = short_dump.read_f32("result_output");
    {
        const test::TempDir tmp;
        const std::string dir = tmp.file("short");
        const float* d = must(rig->model->forward(rig->plan(st, 0, T_short, true), rig->rt, stream.get(), dir.c_str()));
        check_logits("short, one step", to_host(d, size_t(T_short * V), stream), ref_short, T_short, V);
        const DumpReader got = must(DumpReader::open(dir));
        const Metrics emb = compare_f32(got.read_f32("inp_scaled"), short_dump.read_f32("inp_scaled"));
        std::printf("[gemma4_parity] inp_scaled: rel_rms %.3e max_abs %.3e\n", emb.rel_rms, emb.max_abs);
        CHECK(emb.max_abs == 0.0);
        // How the difference grows through the layers (each one alone stays below 3e-3, gemma4_layer_parity).
        std::printf("[gemma4_parity] short l_out rel_rms by layer:");
        for (int il = 0; il < c.n_layer; ++il) {
            const std::string n = std::format("l_out-{}", il);
            std::printf("%s %.1e", il % 10 == 0 ? "\n   " : "",
                        compare_f32(got.read_f32(n), short_dump.read_f32(n)).rel_rms);
        }
        std::printf("\n");
    }

    // 2. dump/short as a 32-token prefill, then one token per step (the decode shapes)
    {
        constexpr int64_t kPrefill = 32;
        std::vector<float> got;
        const float* d = must(rig->model->forward(rig->plan(st, 0, kPrefill, false), rig->rt, stream.get()));
        got = to_host(d, size_t(V), stream);
        for (int64_t t = kPrefill; t < T_short; ++t) {
            d = must(rig->model->forward(rig->plan(st, t, 1, false), rig->rt, stream.get()));
            const std::vector<float> row = to_host(d, size_t(V), stream);
            got.insert(got.end(), row.begin(), row.end());
        }
        check_logits("short, prefill 32 + decode", got, rows_of(ref_short, kPrefill - 1, T_short - kPrefill + 1, V),
                     T_short - kPrefill + 1, V);
    }

    // 3. dump/code: 2072 tokens, the last 64 with logits
    {
        const std::vector<int32_t>& ct = code_dump.tokens();
        const std::vector<float> got = prefill(*rig, ct, kChunk, 64, stream);
        check_logits("code (2072 tokens), last 64", got, code_dump.read_f32("result_output"), 64, V);
    }

    // 4. dump/long: 7909 tokens; the last layer's output at both edges and the last 64 logits
    {
        const std::vector<int32_t>& lt = long_dump.tokens();
        const int64_t T = int64_t(lt.size());
        std::vector<float> first_rows;
        const std::vector<float> got = prefill(*rig, lt, kChunk, 64, stream, &first_rows);
        check_logits("long (7909 tokens), last 64", got, long_dump.read_f32("result_output"), 64, V);
        const std::vector<float> ref_l = long_dump.read_f32("l_out-29"); // rows 0-63, then T-64..T-1
        REQUIRE(int64_t(ref_l.size()) == 128 * E);
        const std::vector<float> last_rows = to_host(rig->model->residual_ptr(), size_t(64 * E), stream);
        const Metrics m0 = compare_f32(first_rows, rows_of(ref_l, 0, 64, E));
        const Metrics m1 = compare_f32(last_rows, rows_of(ref_l, 64, 64, E));
        std::printf("[gemma4_parity] long l_out-29 rows 0-63: rel_rms %.3e; rows %lld-%lld: rel_rms %.3e\n", m0.rel_rms,
                    (long long)(T - 64), (long long)(T - 1), m1.rel_rms);
        CHECK(m0.rel_rms < 0.25);
        CHECK(m1.rel_rms < 0.25);
    }
}

namespace {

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
    const auto deadline = std::chrono::steady_clock::now() + 600s;
    for (;;) {
        Channel::Events ev = ch->read(100ms);
        out.tokens.insert(out.tokens.end(), ev.tokens.begin(), ev.tokens.end());
        if (ev.finish) {
            out.reason = ev.finish->reason;
            out.cached_tokens = ev.finish->cached_tokens;
            return out;
        }
        if (std::chrono::steady_clock::now() > deadline)
            FAIL("no finish event within 600 s");
    }
}

} // namespace

TEST_CASE("gemma4 greedy generation through the engine vs llama-server") {
    const std::optional<std::string> path = test::gemma4_model_path();
    const auto greedy_dir = test::gemma4_fixture("greedy");
    if (!path || !greedy_dir) {
        test::skip("AUTOMOE_TEST_GEMMA4_DIR and the gemma4 greedy references under AUTOMOE_TEST_DATA are required");
        return;
    }
    std::vector<std::filesystem::path> files;
    for (const auto& e : std::filesystem::directory_iterator(*greedy_dir))
        if (e.path().extension() == ".json")
            files.push_back(e.path());
    std::sort(files.begin(), files.end());
    REQUIRE(files.size() == 21);

    const GgufModel model = must(GgufModel::open(std::vector<std::string>{*path}));
    Engine engine = must(Engine::create(
        model, gemma4_loader(), {.keep_free_ram_bytes = uint64_t(2048) << 20, .max_context = 8448, .autotune = false}));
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
            std::printf("[gemma4_greedy] %-14s prompt %5zu: %zu/%zu tokens identical\n", f.stem().string().c_str(),
                        prompt.size(), ref.size(), ref.size());
            continue;
        }
        // At a divergence, llama.cpp's top-2 log-probabilities at that step differ by its top-2 logit margin. The
        // quantized model is sensitive to op order: llama.cpp against itself (fusion on/off or -ub 16 vs 512)
        // diverges at margins up to 0.56 on the short prompts and 1.755 on long_8k, so only a swap between its top-2
        // below that noise bound is accepted. Every divergence we see is exactly such a swap (ours = llama's #2).
        const nlohmann::json& top = j["steps"][i]["top"];
        const double margin = top[0][1].get<double>() - top[1][1].get<double>();
        const double bound = prompt.size() <= 1024 ? 0.6 : 2.0;
        const int32_t got_tok = i < got.tokens.size() ? got.tokens[i] : -1;
        const bool swap = margin < bound && got_tok == top[1][0].get<int>();
        std::printf("[gemma4_greedy] %-14s prompt %5zu: first divergence at token %zu/%zu (ours %d, llama.cpp %d, "
                    "llama.cpp top-2 %d/%d, margin %.3e)%s\n",
                    f.stem().string().c_str(), prompt.size(), i, ref.size(), got_tok, ref[i], top[0][0].get<int>(),
                    top[1][0].get<int>(), margin, swap ? " top-2 swap within noise" : "");
        if (swap)
            ++within_noise;
        else
            ++failed;
        CHECK_MESSAGE(swap, "divergence at a top-2 margin of ", margin, " (ours ", got_tok, ")");
    }
    std::printf("[gemma4_greedy] %d/%zu identical, %d diverged by a top-2 swap within llama noise, %d elsewhere\n",
                identical, files.size(), within_noise, failed);
    engine.stop();
    runner.join();
}

// B2: with one-page prefill chunks a cache hit computes the same suffix chunk as the cache-off run, so the greedy
// tokens must be bit-identical. (With the default 32k chunk the prefix-cache hit changes the suffix chunk length,
// and Gemma's q8_1 activations make that a different-but-valid numerical path; the exact schedule is the gate.)
TEST_CASE("gemma4 prefix cache resumes at the turn edge and reproduces the uncached tokens") {
    const std::optional<std::string> path = test::gemma4_model_path();
    if (!path) {
        test::skip("AUTOMOE_TEST_GEMMA4_DIR is required");
        return;
    }
    const GgufModel model = must(GgufModel::open(std::vector<std::string>{*path}));
    Engine engine = must(Engine::create(model, gemma4_loader(),
                                        {.keep_free_vram_bytes = uint64_t(1024) << 20,
                                         .keep_free_ram_bytes = uint64_t(2048) << 20,
                                         .max_context = 512,
                                         .max_chunk = 64,
                                         .autotune = false}));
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
