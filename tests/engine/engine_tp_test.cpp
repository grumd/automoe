// 2-GPU Engine test: creation, decode CUDA graphs, greedy parity vs 1-GPU, prefix cache hit/restore, speculation.
#include "../gpu/gpu_test.h"
#include "../model/tiny_dflash.h"
#include "../model/tiny_model.h"
#include "engine/engine.h"
#include "gpu/device.h"
#include "model/qwen4/qwen4_loader.h"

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

// Speculation counters pinned from the pre-Drafter engine (step 3): refactors must keep them identical.
void check_totals(const am::SpecTotals& got, const am::SpecTotals& want) {
    INFO("rounds ", got.rounds, ", plain ", got.plain, ", drafted ", got.drafted, ", accepted ", got.accepted);
    CHECK(got.rounds == want.rounds);
    CHECK(got.plain == want.plain);
    CHECK(got.drafted == want.drafted);
    CHECK(got.accepted == want.accepted);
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
                                 .probe_vram = false,
                                 .prefix_cache = true};
    am::EngineOptions opt2 = opt1;
    opt2.devices = {0, 1};

    am::Engine eng1 = must(am::Engine::create(gguf, am::qwen4_loader(), opt1));
    am::Engine eng2 = must(am::Engine::create(gguf, am::qwen4_loader(), opt2));
    std::thread t1([&] { eng1.run(); });
    std::thread t2([&] { eng2.run(); });

    std::vector<int32_t> prompt(96);
    for (size_t i = 0; i < prompt.size(); ++i)
        prompt[i] = int32_t((i * 5 + 1) % am::test::kForwardTinyVocab);

    const am::kernels::SamplingParams greedy{.temperature = 0.0f};
    auto [tok1, fin1] = run_req(
        eng1,
        {.prompt = prompt, .sampling = greedy, .max_tokens = 12, .images = {}, .image_spans = {}, .stop_tokens = {}});
    auto [tok2, fin2] = run_req(
        eng2,
        {.prompt = prompt, .sampling = greedy, .max_tokens = 12, .images = {}, .image_spans = {}, .stop_tokens = {}});
    CHECK(fin1.reason == am::FinishReason::Length);
    CHECK(fin2.reason == am::FinishReason::Length);
    CHECK(tok1 == tok2);

    // Second turn sharing prefix: verify prefix cache hits on TP=2 and produces identical tokens.
    std::vector<int32_t> prompt2 = prompt;
    for (int i = 0; i < 16; ++i)
        prompt2.push_back(int32_t((i * 3 + 2) % am::test::kForwardTinyVocab));
    auto [tok2_a, fin2_a] = run_req(
        eng1,
        {.prompt = prompt2, .sampling = greedy, .max_tokens = 8, .images = {}, .image_spans = {}, .stop_tokens = {}});
    auto [tok2_b, fin2_b] = run_req(
        eng2,
        {.prompt = prompt2, .sampling = greedy, .max_tokens = 8, .images = {}, .image_spans = {}, .stop_tokens = {}});
    CHECK(fin2_b.cached_tokens > 0);
    CHECK(fin2_b.cached_tokens == fin2_a.cached_tokens);
    CHECK(tok2_b == tok2_a);

    eng1.stop();
    eng2.stop();
    t1.join();
    t2.join();
}

TEST_CASE("Engine TP=2: MTP speculation matches plain decode on both GPU counts") {
    if (!have_two_p2p_gpus())
        return;

    am::test::TempDir dir;
    const std::string path = am::test::write_forward_tiny_gguf(dir, /*tp_scale=*/2, /*with_mtp=*/true);
    const std::vector<std::string> paths{path};
    const am::GgufModel gguf = must(am::GgufModel::open(paths));

    const am::EngineOptions base{.device = 0,
                                 .max_seqs = 2,
                                 .max_context = 512,
                                 .max_chunk = 128,
                                 .decode_graphs = true,
                                 .autotune = false,
                                 .probe_min_h2d_s = 0.0,
                                 .probe_vram = false,
                                 .prefix_cache = false};
    am::EngineOptions plain2 = base;
    plain2.devices = {0, 1};
    am::EngineOptions mtp1 = base;
    mtp1.drafts = {{.kind = "mtp", .n_max = 2, .p_min = 0.0f}}; // the tiny head rarely clears 0.5: keep every draft
    am::EngineOptions mtp2 = mtp1;
    mtp2.devices = {0, 1};

    am::Engine eng_p2 = must(am::Engine::create(gguf, am::qwen4_loader(), plain2));
    am::Engine eng_m1 = must(am::Engine::create(gguf, am::qwen4_loader(), mtp1));
    am::Engine eng_m2 = must(am::Engine::create(gguf, am::qwen4_loader(), mtp2));
    std::thread tp([&] { eng_p2.run(); });
    std::thread t1([&] { eng_m1.run(); });
    std::thread t2([&] { eng_m2.run(); });

    std::vector<int32_t> prompt(96);
    for (size_t i = 0; i < prompt.size(); ++i)
        prompt[i] = int32_t((i * 5 + 1) % am::test::kForwardTinyVocab);
    const am::kernels::SamplingParams greedy{.temperature = 0.0f};
    const am::Request req{
        .prompt = prompt, .sampling = greedy, .max_tokens = 12, .images = {}, .image_spans = {}, .stop_tokens = {}};
    auto [tok_p2, fin_p2] = run_req(eng_p2, req);
    auto [tok_m1, fin_m1] = run_req(eng_m1, req);
    auto [tok_m2, fin_m2] = run_req(eng_m2, req);
    CHECK(fin_p2.reason == am::FinishReason::Length);
    CHECK(fin_m1.reason == am::FinishReason::Length);
    CHECK(fin_m2.reason == am::FinishReason::Length);
    CHECK(tok_m1 == tok_p2);
    CHECK(tok_m2 == tok_p2);

    eng_p2.stop();
    eng_m1.stop();
    eng_m2.stop();
    tp.join();
    t1.join();
    t2.join();
    check_totals(eng_m2.spec_totals(), {.rounds = 10, .plain = 1, .drafted = 19, .accepted = 0});
}

TEST_CASE("Engine TP=2: DFlash speculation matches plain decode on both GPU counts") {
    if (!have_two_p2p_gpus())
        return;

    am::test::TempDir dir;
    const std::string path = am::test::write_forward_tiny_gguf(dir, /*tp_scale=*/2);
    // The draft's width must equal the target's n_embd, which tp_scale leaves at 256.
    using TinyDraft = am::test::TinyDflashT<256, 8, 32, 256>;
    TinyDraft tiny;
    tiny.block_size = 8;         // the published block width, so the verify is W = 8
    tiny.target_layers = {1, 3}; // the tiny target has four trunk blocks
    const std::string draft_path = tiny.write_finite(dir);
    const std::vector<std::string> paths{path};
    const std::vector<std::string> draft_paths{draft_path};
    const am::GgufModel gguf = must(am::GgufModel::open(paths));
    const am::GgufModel draft = must(am::GgufModel::open(draft_paths));

    const am::EngineOptions base{.device = 0,
                                 .max_seqs = 2,
                                 .max_context = 512,
                                 .max_chunk = 128,
                                 .decode_graphs = true,
                                 .autotune = false,
                                 .probe_min_h2d_s = 0.0,
                                 .probe_vram = false,
                                 .prefix_cache = false};
    am::EngineOptions plain2 = base;
    plain2.devices = {0, 1};
    am::EngineOptions df1 = base;
    df1.drafts = {{.kind = "dflash", .n_max = 7, .p_min = 0.0f, .model = &draft}}; // p_min 0: every proposal
    am::EngineOptions df2 = df1;
    df2.devices = {0, 1};

    am::Engine eng_p2 = must(am::Engine::create(gguf, am::qwen4_loader(), plain2));
    am::Engine eng_d1 = must(am::Engine::create(gguf, am::qwen4_loader(), df1));
    am::Engine eng_d2 = must(am::Engine::create(gguf, am::qwen4_loader(), df2));
    std::thread tp([&] { eng_p2.run(); });
    std::thread t1([&] { eng_d1.run(); });
    std::thread t2([&] { eng_d2.run(); });

    std::vector<int32_t> prompt(96);
    for (size_t i = 0; i < prompt.size(); ++i)
        prompt[i] = int32_t((i * 5 + 1) % am::test::kForwardTinyVocab);
    const am::kernels::SamplingParams greedy{.temperature = 0.0f};
    const am::Request req{
        .prompt = prompt, .sampling = greedy, .max_tokens = 24, .images = {}, .image_spans = {}, .stop_tokens = {}};
    auto [tok_p2, fin_p2] = run_req(eng_p2, req);
    auto [tok_d1, fin_d1] = run_req(eng_d1, req);
    auto [tok_d2, fin_d2] = run_req(eng_d2, req);
    CHECK(fin_p2.reason == am::FinishReason::Length);
    CHECK(fin_d1.reason == am::FinishReason::Length);
    CHECK(fin_d2.reason == am::FinishReason::Length);
    CHECK(tok_d1 == tok_p2);
    CHECK(tok_d2 == tok_p2);

    eng_p2.stop();
    eng_d1.stop();
    eng_d2.stop();
    tp.join();
    t1.join();
    t2.join();
    check_totals(eng_d2.spec_totals(), {.rounds = 20, .plain = 1, .drafted = 125, .accepted = 2});
}

TEST_CASE("Engine TP=2: hybrid CPU decode at the cache floor matches 1-GPU hybrid and plain") {
    if (!have_two_p2p_gpus())
        return;

    am::test::TempDir dir;
    const std::string path = am::test::write_forward_tiny_gguf(dir, /*tp_scale=*/2);
    const std::vector<std::string> paths{path};
    const am::GgufModel gguf = must(am::GgufModel::open(paths));

    // The cache floor forces the residency fit test to create a pool on every rank: the tiny
    // store does not fit in a one-layer-per-pool cache. Uncapped it is fully resident and gets no pool.
    const uint64_t floor = [&] {
        am::Engine probe = must(am::Engine::create(
            gguf, am::qwen4_loader(), {.device = 0, .max_seqs = 2, .max_context = 512, .max_chunk = 128, .autotune = false}));
        return probe.memory_plan().cache_floor;
    }();

    const am::EngineOptions base{.device = 0,
                                 .max_seqs = 2,
                                 .max_context = 512,
                                 .max_chunk = 128,
                                 .cache_bytes = floor,
                                 .decode_graphs = true,
                                 .autotune = false,
                                 .decode_fetch_share = 0.5f,
                                 .probe_min_h2d_s = 0.0,
                                 .probe_vram = false,
                                 .prefix_cache = false};
    am::EngineOptions hybrid2 = base;
    hybrid2.devices = {0, 1};
    am::EngineOptions plain1 = base;
    plain1.decode_fetch_share = -1.0f;
    am::EngineOptions plain2 = plain1;
    plain2.devices = {0, 1};

    am::Engine eng_h1 = must(am::Engine::create(gguf, am::qwen4_loader(), base));
    am::Engine eng_h2 = must(am::Engine::create(gguf, am::qwen4_loader(), hybrid2));
    am::Engine eng_p1 = must(am::Engine::create(gguf, am::qwen4_loader(), plain1));
    am::Engine eng_p2 = must(am::Engine::create(gguf, am::qwen4_loader(), plain2));
    std::thread th1([&] { eng_h1.run(); });
    std::thread th2([&] { eng_h2.run(); });
    std::thread tp1([&] { eng_p1.run(); });
    std::thread tp2([&] { eng_p2.run(); });

    std::vector<int32_t> prompt(96);
    for (size_t i = 0; i < prompt.size(); ++i)
        prompt[i] = int32_t((i * 5 + 1) % am::test::kForwardTinyVocab);
    const am::kernels::SamplingParams greedy{.temperature = 0.0f};
    const am::Request req{
        .prompt = prompt, .sampling = greedy, .max_tokens = 12, .images = {}, .image_spans = {}, .stop_tokens = {}};
    auto [tok_h1, fin_h1] = run_req(eng_h1, req);
    auto [tok_h2, fin_h2] = run_req(eng_h2, req);
    auto [tok_p1, fin_p1] = run_req(eng_p1, req);
    auto [tok_p2, fin_p2] = run_req(eng_p2, req);
    CHECK(fin_h1.reason == am::FinishReason::Length);
    CHECK(fin_h2.reason == am::FinishReason::Length);
    CHECK(fin_p1.reason == am::FinishReason::Length);
    CHECK(fin_p2.reason == am::FinishReason::Length);
    // Per-rank pools compute each rank's shard: TP=2 hybrid is token-equal to 1-GPU hybrid (the tiny
    // model's logits are far from ties, as the TP=2 parity test above relies on).
    CHECK(tok_h2 == tok_h1);
    // Plain-arm control at TP=2 with the same floor cache still matches the plain tokens, and the hybrid
    // arm does not change the distribution on this model.
    CHECK(tok_p2 == tok_p1);
    CHECK(tok_h1 == tok_p1);

    eng_h1.stop();
    eng_h2.stop();
    eng_p1.stop();
    eng_p2.stop();
    th1.join();
    th2.join();
    tp1.join();
    tp2.join();
}

TEST_CASE("Engine TP=2: pipelined prefill with KV RAM offload matches unpipelined") {
    if (!have_two_p2p_gpus())
        return;

    am::test::TempDir dir;
    const std::string path = am::test::write_forward_tiny_gguf(dir, /*tp_scale=*/2);
    const std::vector<std::string> paths{path};
    const am::GgufModel gguf = must(am::GgufModel::open(paths));

    const am::EngineOptions base{.device = 0,
                                 .devices = {0, 1},
                                 .max_seqs = 1,
                                 .max_context = 2048,
                                 .max_chunk = 1024,
                                 .decode_graphs = false,
                                 .prefill_pipeline = true,
                                 .autotune = false,
                                 .probe_min_h2d_s = 0.0,
                                 .probe_vram = false,
                                 .prefix_cache = false,
                                 .kv_ram_offload = am::KvRamOffload::On};
    am::EngineOptions nopipe = base;
    nopipe.prefill_pipeline = false;

    am::Engine eng_pipe = must(am::Engine::create(gguf, am::qwen4_loader(), base));
    am::Engine eng_nopipe = must(am::Engine::create(gguf, am::qwen4_loader(), nopipe));
    std::thread t_pipe([&] { eng_pipe.run(); });
    std::thread t_nopipe([&] { eng_nopipe.run(); });

    std::vector<int32_t> prompt(1024);
    for (size_t i = 0; i < prompt.size(); ++i)
        prompt[i] = int32_t((i * 7 + 3) % am::test::kForwardTinyVocab);
    const am::kernels::SamplingParams greedy{.temperature = 0.0f};
    const am::Request req{
        .prompt = prompt, .sampling = greedy, .max_tokens = 8, .images = {}, .image_spans = {}, .stop_tokens = {}};
    auto [tok_pipe, fin_pipe] = run_req(eng_pipe, req);
    auto [tok_nopipe, fin_nopipe] = run_req(eng_nopipe, req);
    CHECK(fin_pipe.reason == am::FinishReason::Length);
    CHECK(fin_nopipe.reason == am::FinishReason::Length);
    CHECK(tok_pipe == tok_nopipe);

    eng_pipe.stop();
    eng_nopipe.stop();
    t_pipe.join();
    t_nopipe.join();
}
