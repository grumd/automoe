// Engine integration on a tiny forward-valid Hy4.1-flash model: chunked prefill + greedy decode determinism,
// SWA window-page freeing, prefix-cache hit/restore, and --spec ngram speculation.
#include "../gpu/gpu_test.h"
#include "../model/tiny_hy_v4_flash.h"
#include "engine/engine.h"
#include "gpu/device.h"
#include "kernels/kernels.h"
#include "model/hy_v4_flash/hy_v4_flash_loader.h"

#include <chrono>
#include <doctest.h>
#include <optional>
#include <string>
#include <thread>
#include <vector>

using am::test::must;
using namespace std::chrono_literals;

namespace {

struct Output {
    std::vector<int32_t> tokens;
    am::Finish finish;
};

Output collect(am::Channel& ch, std::chrono::seconds limit = 120s) {
    Output out;
    const auto deadline = std::chrono::steady_clock::now() + limit;
    for (;;) {
        am::Channel::Events ev = ch.read(100ms);
        out.tokens.insert(out.tokens.end(), ev.tokens.begin(), ev.tokens.end());
        if (ev.finish) {
            out.finish = *ev.finish;
            return out;
        }
        if (std::chrono::steady_clock::now() > deadline)
            FAIL("no finish event within the time limit");
    }
}

struct Running {
    am::Engine engine;
    std::thread thread;
    explicit Running(am::Engine e) : engine(std::move(e)), thread([this] { engine.run(); }) {}
    ~Running() {
        engine.stop();
        thread.join();
    }
    std::shared_ptr<am::Channel> submit(am::Request r) { return engine.submit(std::move(r)); }
};

struct Fixture {
    am::test::TempDir dir;
    std::string path;
    std::optional<am::GgufModel> model;
    explicit Fixture() {
        am::gpu::set_device(0);
        must(am::kernels::init());
        path = am::test::write_tiny_hy_v4_flash(dir);
        model.emplace(must(am::GgufModel::open(std::vector<std::string>{path})));
    }
};

am::Request greedy(std::vector<int32_t> prompt, int max_tokens) {
    return {.prompt = std::move(prompt),
            .sampling = {},
            .max_tokens = max_tokens,
            .images = {},
            .image_spans = {},
            .stop_tokens = {}};
}

std::vector<int32_t> prompt_of(int n, int salt = 0) {
    std::vector<int32_t> p;
    p.reserve(size_t(n));
    for (int i = 0; i < n; ++i)
        p.push_back(int32_t((i * 5 + salt * 7 + 1) % 32));
    return p;
}

std::vector<int32_t> run_once(const am::GgufModel& model, am::EngineOptions o, am::Request req) {
    o.probe_min_h2d_s = 0.0;
    o.probe_vram = false;
    Running r(must(am::Engine::create(model, am::hy_v4_flash_loader(), o)));
    const Output out = collect(*r.submit(std::move(req)));
    REQUIRE(out.finish.reason == am::FinishReason::Length);
    return out.tokens;
}

} // namespace

TEST_CASE("HyV4Flash engine: chunked prefill and greedy decode are deterministic across chunk sizes and graphs") {
    Fixture fx;
    const std::vector<int32_t> prompt = prompt_of(20, 1);
    const std::vector<int32_t> base = run_once(
        *fx.model, {.max_seqs = 1, .max_context = 256, .max_chunk = 4, .decode_graphs = false}, greedy(prompt, 6));
    const std::vector<int32_t> graph = run_once(
        *fx.model, {.max_seqs = 1, .max_context = 256, .max_chunk = 4, .decode_graphs = true}, greedy(prompt, 6));
    const std::vector<int32_t> big_chunk = run_once(
        *fx.model, {.max_seqs = 1, .max_context = 256, .max_chunk = 32, .decode_graphs = false}, greedy(prompt, 6));
    CHECK(base.size() == 6);
    CHECK(graph == base);
    CHECK(big_chunk == base);
}

TEST_CASE("HyV4Flash engine: SWA window-page freeing produces identical output past window and page boundaries") {
    Fixture fx;
    // tiny_hy_v4_flash has sliding_window=16 and Engine uses page_tokens=64.
    // Prompt 85 + 10 generated = 95 cells, so logical page 0 [0..63] is wholly behind the window (95 - 16 = 79 > 63).
    // Engine asserts kv_accounting_error(..., window_free) after every committed step.
    const std::vector<int32_t> prompt = prompt_of(85, 3);
    const am::EngineOptions freed{.max_seqs = 1,
                                  .max_context = 256,
                                  .max_chunk = 32,
                                  .decode_graphs = true,
                                  .prefix_cache = false,
                                  .window_free = true};
    am::EngineOptions kept = freed;
    kept.window_free = false;
    const std::vector<int32_t> tokens_freed = run_once(*fx.model, freed, greedy(prompt, 10));
    const std::vector<int32_t> tokens_kept = run_once(*fx.model, kept, greedy(prompt, 10));
    CHECK(tokens_freed.size() == 10);
    CHECK(tokens_freed == tokens_kept);
}

TEST_CASE("HyV4Flash engine: prefix cache hits on shared prefix and matches cold run") {
    Fixture fx;
    const std::vector<int32_t> prompt = prompt_of(100, 5);
    const std::vector<int32_t> cold = run_once(
        *fx.model, {.max_seqs = 1, .max_context = 256, .max_chunk = 16, .decode_graphs = false, .prefix_cache = false},
        greedy(prompt, 6));

    am::EngineOptions o{.max_seqs = 1,
                        .max_context = 256,
                        .max_chunk = 16,
                        .decode_graphs = true,
                        .probe_min_h2d_s = 0.0,
                        .probe_vram = false,
                        .prefix_cache = true};
    Running r(must(am::Engine::create(*fx.model, am::hy_v4_flash_loader(), o)));
    const Output first = collect(*r.submit(greedy(prompt, 6)));
    const Output second = collect(*r.submit(greedy(prompt, 6)));
    CHECK(first.finish.reason == am::FinishReason::Length);
    CHECK(second.finish.reason == am::FinishReason::Length);
    CHECK(first.tokens == cold);
    CHECK(second.tokens == cold);
    CHECK(second.finish.cached_tokens == 64);
}

TEST_CASE("HyV4Flash engine: --spec ngram matches plain greedy decode") {
    Fixture fx;
    std::vector<int32_t> repeated;
    for (int i = 0; i < 4; ++i)
        for (int t : {1, 2, 3, 4})
            repeated.push_back(t);
    const am::EngineOptions plain_opts{.max_seqs = 2, .max_context = 256, .max_chunk = 8, .decode_graphs = true};
    const std::vector<int32_t> plain = run_once(*fx.model, plain_opts, greedy(repeated, 8));

    am::EngineOptions spec_opts = plain_opts;
    spec_opts.probe_min_h2d_s = 0.0;
    spec_opts.probe_vram = false;
    spec_opts.drafts = {am::DraftConfig{.kind = "ngram", .n_max = 3, .p_min = 0.0f}};
    Running r(must(am::Engine::create(*fx.model, am::hy_v4_flash_loader(), spec_opts)));
    const Output out = collect(*r.submit(greedy(repeated, 8)));
    CHECK(out.finish.reason == am::FinishReason::Length);
    CHECK(out.tokens == plain);
}
