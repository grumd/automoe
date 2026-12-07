// 2-GPU Engine test: creation, decode CUDA graphs, greedy parity vs 1-GPU, and prefix cache hit/restore.
#include "../gpu/gpu_test.h"
#include "../model/tiny_model.h"
#include "engine/engine.h"
#include "gpu/device.h"

#include <chrono>
#include <doctest.h>
#include <thread>
#include <vector>

using am::test::must;

namespace {

bool have_two_p2p_gpus() {
    auto devs = am::gpu::list_devices();
    if (!devs || devs.value().size() < 2)
        return false;
    return am::gpu::can_access_peer(0, 1) && am::gpu::can_access_peer(1, 0);
}

std::pair<std::vector<int32_t>, am::Finish> run_req(am::Engine& eng, am::Request req) {
    auto ch = eng.submit(std::move(req));
    std::vector<int32_t> out;
    for (;;) {
        auto ev = ch->read(std::chrono::milliseconds(5000));
        out.insert(out.end(), ev.tokens.begin(), ev.tokens.end());
        if (ev.finish)
            return {out, *ev.finish};
    }
}

} // namespace

TEST_CASE("Engine TP=2: decode graphs, 1-GPU parity, and prefix cache") {
    if (!have_two_p2p_gpus())
        return;

    am::test::TempDir dir;
    const std::string path = am::test::write_forward_tiny_gguf(dir, /*tp_scale=*/2);
    const std::vector<std::string> paths{path};
    const am::GgufModel gguf = must(am::GgufModel::open(paths));

    const am::EngineOptions opt1{.device = 0,
                                 .max_seqs = 2,
                                 .max_context = 512,
                                 .max_chunk = 128,
                                 .decode_graphs = true,
                                 .autotune = false,
                                 .probe_min_h2d_s = 0.0,
                                 .prefix_cache = true};
    am::EngineOptions opt2 = opt1;
    opt2.devices = {0, 1};

    am::Engine eng1 = must(am::Engine::create(gguf, opt1));
    am::Engine eng2 = must(am::Engine::create(gguf, opt2));
    std::thread t1([&] { eng1.run(); });
    std::thread t2([&] { eng2.run(); });

    std::vector<int32_t> prompt(96);
    for (size_t i = 0; i < prompt.size(); ++i)
        prompt[i] = int32_t((i * 5 + 1) % am::test::kForwardTinyVocab);

    const am::kernels::SamplingParams greedy{.temperature = 0.0f};
    auto [tok1, fin1] = run_req(eng1, {.prompt = prompt, .sampling = greedy, .max_tokens = 12, .stop_tokens = {}});
    auto [tok2, fin2] = run_req(eng2, {.prompt = prompt, .sampling = greedy, .max_tokens = 12, .stop_tokens = {}});
    CHECK(fin1.reason == am::FinishReason::Length);
    CHECK(fin2.reason == am::FinishReason::Length);
    CHECK(tok1 == tok2);

    // Second turn sharing prefix: verify prefix cache hits on TP=2 and produces identical tokens.
    std::vector<int32_t> prompt2 = prompt;
    for (int i = 0; i < 16; ++i)
        prompt2.push_back(int32_t((i * 3 + 2) % am::test::kForwardTinyVocab));
    auto [tok2_a, fin2_a] = run_req(eng1, {.prompt = prompt2, .sampling = greedy, .max_tokens = 8, .stop_tokens = {}});
    auto [tok2_b, fin2_b] = run_req(eng2, {.prompt = prompt2, .sampling = greedy, .max_tokens = 8, .stop_tokens = {}});
    CHECK(fin2_b.cached_tokens > 0);
    CHECK(fin2_b.cached_tokens == fin2_a.cached_tokens);
    CHECK(tok2_b == tok2_a);

    eng1.stop();
    eng2.stop();
    t1.join();
    t2.join();
}
