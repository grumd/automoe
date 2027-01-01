// 2-GPU Engine test: creation, decode CUDA graphs, greedy parity vs 1-GPU, prefix cache hit/restore, speculation.
#include "../gpu/gpu_test.h"
#include "../model/tiny_dflash.h"
#include "../model/tiny_model.h"
#include "engine/engine.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "model/qwen4/qwen4_loader.h"

#include <chrono>
#include <cmath>
#include <doctest.h>
#include <thread>
#include <vector>

using am::test::must;

namespace {

bool have_two_gpus() {
    auto devs = am::gpu::list_devices();
    return devs && devs.value().size() >= 2;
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
    if (!have_two_gpus())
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
    if (!have_two_gpus())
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
    if (!have_two_gpus())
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
    if (!have_two_gpus())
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
    if (!have_two_gpus())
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

TEST_CASE("Engine TP=2: prefill_logits borrows from pinned MoE cache and returns all chunks") {
    if (!have_two_gpus())
        return;

    const size_t unit = must(am::gpu::list_devices())[0].vram_granularity;
    am::test::TempDir dir;
    // Larger expert count gives multiple borrowable chunks above cache_floor on TP=2.
    const std::string path = am::test::write_forward_tiny_gguf(dir, /*tp_scale=*/2, /*with_mtp=*/false,
                                                               /*index_top_k=*/64, /*n_expert=*/16);
    const std::vector<std::string> paths{path};
    const am::GgufModel gguf = must(am::GgufModel::open(paths));

    const am::EngineOptions probe_opts{.device = 0,
                                       .devices = {0, 1},
                                       .max_seqs = 1,
                                       .max_context = 2048,
                                       .max_chunk = 512,
                                       .decode_graphs = false,
                                       .autotune = false,
                                       .probe_min_h2d_s = 0.0,
                                       .probe_vram = false,
                                       .prefix_cache = false,
                                       .kv_ram_offload = am::KvRamOffload::Off};
    // First probe with uncapped pool to measure the exact resting KV + state + full cache footprint.
    uint64_t tight_pool_bytes = 0;
    uint64_t cap_cache_bytes = 0;
    uint64_t floor_bytes = 0;
    {
        am::EngineOptions pinned_probe = probe_opts;
        pinned_probe.max_pool_bytes = uint64_t(128) << 20;
        am::Engine probe = must(am::Engine::create(gguf, am::qwen4_loader(), pinned_probe));
        const am::ElasticSnapshot snap = probe.elastic_snapshot();
        floor_bytes = probe.memory_plan().cache_floor;
        const uint64_t base_mapped = snap.mapped_kv_bytes + snap.mapped_state_bytes;
        // Leave 0 free chunks at idle so tp_logits_buf (and prefill workspace) must borrow from the expert cache.
        cap_cache_bytes = snap.cache_bytes;
        tight_pool_bytes = base_mapped + snap.mapped_cache_bytes;
        REQUIRE(snap.mapped_cache_bytes >= 4 * unit);
        REQUIRE(cap_cache_bytes > floor_bytes + unit);
    }

    am::EngineOptions opts = probe_opts;
    opts.cache_bytes = cap_cache_bytes;
    opts.max_pool_bytes = tight_pool_bytes;
    opts.kv_step_tokens = 64;
    am::Engine eng = must(am::Engine::create(gguf, am::qwen4_loader(), opts));
    const am::ElasticSnapshot init = eng.elastic_snapshot();
    REQUIRE(init.free_chunks == 0);
    REQUIRE(init.mapped_cache_bytes > 0);
    REQUIRE(init.mapped_prefill_bytes == 0);

    // 1. Multi-chunk prefill_logits covering all tokens: tp_logits_buf borrows from cache, prefill workspace maps
    //    on top (so Cleanup hits return_prefill_workspace() while tp_logits_buf is mapped), and KV stays valid.
    std::vector<int32_t> prompt(1024);
    for (size_t i = 0; i < prompt.size(); ++i)
        prompt[i] = int32_t((i * 7 + 3) % am::test::kForwardTinyVocab);
    int64_t rows_seen = 0;
    uint64_t min_cache_seen = init.mapped_cache_bytes;
    const am::Request req{
        .prompt = prompt, .sampling = {.temperature = 0.0f}, .max_tokens = 0, .images = {}, .image_spans = {},
        .stop_tokens = {}};
    must(eng.prefill_logits(req, /*first_logit_tok=*/0,
                            [&](const float*, int n_rows, int64_t, cudaStream_t) -> am::Status {
                                rows_seen += n_rows;
                                min_cache_seen = std::min(min_cache_seen, eng.elastic_snapshot().mapped_cache_bytes);
                                return {};
                            }));
    CHECK(rows_seen == int64_t(prompt.size()));
    CHECK(min_cache_seen < init.mapped_cache_bytes);
    const am::ElasticSnapshot after_long = eng.elastic_snapshot();
    CHECK(after_long.mapped_prefill_bytes == 0);
    CHECK(after_long.mapped_cache_bytes == init.mapped_cache_bytes);
    CHECK(after_long.free_chunks == init.free_chunks);

    // 2. Tiny 1-token prompt (<= max_decode_tokens, so mapped_prefill_bytes stays 0): tp_logits_buf still borrows
    //    from the expert cache and Cleanup must still return those borrowed chunks on exit.
    rows_seen = 0;
    const am::Request tiny_req{
        .prompt = {1}, .sampling = {.temperature = 0.0f}, .max_tokens = 0, .images = {}, .image_spans = {},
        .stop_tokens = {}};
    must(eng.prefill_logits(tiny_req, /*first_logit_tok=*/0,
                            [&](const float*, int n_rows, int64_t, cudaStream_t) -> am::Status {
                                rows_seen += n_rows;
                                return {};
                            }));
    CHECK(rows_seen == 1);
    const am::ElasticSnapshot after_tiny = eng.elastic_snapshot();
    CHECK(after_tiny.mapped_prefill_bytes == 0);
    CHECK(after_tiny.mapped_cache_bytes == init.mapped_cache_bytes);
    CHECK(after_tiny.free_chunks == init.free_chunks);

    // 3. Early callback error while tp_logits_buf and prefill workspace are mapped: Cleanup must still sync streams,
    //    release tp_logits_buf before returning prefill workspace, and restore the full expert cache.
    const am::Result<void> err = eng.prefill_logits(
        req, /*first_logit_tok=*/0,
        [&](const float*, int, int64_t, cudaStream_t) -> am::Status { return am::make_error("stop early"); });
    CHECK(!err);
    const am::ElasticSnapshot after_err = eng.elastic_snapshot();
    CHECK(after_err.mapped_prefill_bytes == 0);
    CHECK(after_err.mapped_cache_bytes == init.mapped_cache_bytes);
    CHECK(after_err.free_chunks == init.free_chunks);
}

TEST_CASE("Engine TP=2: per-GPU keep_free_vram creates asymmetric elastic pools and expert caches") {
    if (!have_two_gpus())
        return;

    const auto devs = must(am::gpu::list_devices());
    am::test::TempDir dir;
    const std::string path = am::test::write_forward_tiny_gguf(dir, /*tp_scale=*/2, /*with_mtp=*/false,
                                                               /*index_top_k=*/64, /*n_expert=*/64);
    const std::vector<std::string> paths{path};
    const am::GgufModel gguf = must(am::GgufModel::open(paths));

    // Reject invalid per-GPU reserve vector length.
    {
        am::EngineOptions bad{
            .device = 0,
            .devices = {0, 1},
            .keep_free_vram_bytes_per_gpu = {uint64_t(512) << 20, uint64_t(512) << 20, uint64_t(512) << 20},
            .max_seqs = 1,
            .max_context = 512,
            .probe_vram = false};
        auto res = am::Engine::create(gguf, am::qwen4_loader(), bad);
        CHECK(!res);
    }

    // Measure baseline symmetric TP=2 generation and resting pool footprint.
    const std::vector<int32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    auto run_one = [&](am::Engine& eng) -> std::vector<int32_t> {
        std::thread worker([&] { eng.run(); });
        am::Request req{.prompt = prompt,
                        .sampling = {.temperature = 0.0f},
                        .max_tokens = 8,
                        .images = {},
                        .image_spans = {},
                        .stop_tokens = {}};
        auto ch = eng.submit(std::move(req));
        std::vector<int32_t> out;
        for (;;) {
            auto ev = ch->read(std::chrono::milliseconds(5000));
            out.insert(out.end(), ev.tokens.begin(), ev.tokens.end());
            if (ev.finish)
                break;
        }
        eng.stop();
        worker.join();
        return out;
    };

    am::EngineOptions base_opts{.device = 0,
                                .devices = {0, 1},
                                .max_seqs = 1,
                                .max_context = 1024,
                                .kv_step_tokens = 64,
                                .max_chunk = 1024,
                                .decode_graphs = true,
                                .autotune = false,
                                .probe_min_h2d_s = 0.0,
                                .probe_vram = false,
                                .prefix_cache = false,
                                .kv_ram_offload = am::KvRamOffload::Off};
    std::vector<int32_t> ref_tokens;
    uint64_t full_cache_bytes = 0;
    uint64_t floor_bytes = 0;
    uint64_t fixed_est_bytes = 0;
    {
        am::Engine ref = must(am::Engine::create(gguf, am::qwen4_loader(), base_opts));
        const am::MemoryPlan& p = ref.memory_plan();
        REQUIRE(p.ranks.size() == 2);
        full_cache_bytes = p.ranks[0].cache;
        floor_bytes = p.ranks[0].cache_floor;
        REQUIRE(full_cache_bytes > floor_bytes);
        fixed_est_bytes = p.ranks[0].context + p.ranks[0].dense + p.workspace + p.graphs + p.kv + p.states;
        ref_tokens = run_one(ref);
        REQUIRE(ref_tokens.size() == 8);
    }

    // Constrain one GPU so its elastic pool holds only partial expert cache (RAM-backed), while the other GPU
    // has ample VRAM and stays 100% VRAM-resident with a larger elastic pool. Test both orientations (0 tight / 1
    // generous, and 0 generous / 1 tight).
    const uint64_t partial_cache = floor_bytes + (full_cache_bytes - floor_bytes) / 3;
    const uint64_t tight_target_budget = fixed_est_bytes + partial_cache;
    for (int tight_rank : {0, 1}) {
        const int big_rank = 1 - tight_rank;
        const uint64_t tight_total = devs[size_t(tight_rank)].vram_total;
        if (tight_total <= tight_target_budget + (uint64_t(64) << 20))
            continue;
        am::EngineOptions opts = base_opts;
        opts.keep_free_vram_bytes_per_gpu = {uint64_t(512) << 20, uint64_t(512) << 20};
        opts.keep_free_vram_bytes_per_gpu[size_t(tight_rank)] = tight_total - tight_target_budget;

        am::Engine eng = must(am::Engine::create(gguf, am::qwen4_loader(), opts));
        const am::MemoryPlan& p = eng.memory_plan();
        const am::ElasticSnapshot snap = eng.elastic_snapshot();
        REQUIRE(p.ranks.size() == 2);
        REQUIRE(snap.ranks.size() == 2);

        CHECK(p.ranks[size_t(big_rank)].elastic_pool > p.ranks[size_t(tight_rank)].elastic_pool);
        CHECK(p.ranks[size_t(big_rank)].cache > p.ranks[size_t(tight_rank)].cache);
        CHECK(p.ranks[size_t(big_rank)].vram_resident_experts);
        CHECK_FALSE(p.ranks[size_t(tight_rank)].vram_resident_experts);
        CHECK(snap.ranks[size_t(big_rank)].cache_bytes == p.ranks[size_t(big_rank)].cache);
        CHECK(snap.ranks[size_t(tight_rank)].cache_bytes == p.ranks[size_t(tight_rank)].cache);

        // Generation must match the symmetric baseline bit-for-bit.
        const std::vector<int32_t> got = run_one(eng);
        CHECK(got == ref_tokens);
    }

    // Exercise autotune=true with asymmetric CPU offload:
    // (a) one GPU VRAM-resident + one GPU partial cache (both orientations), and
    // (b) both GPUs RAM-backed with unequal partial caches (~35% vs ~70%) and weighted CPU pools.
    const uint64_t mid_cache = floor_bytes + (full_cache_bytes - floor_bytes) * 2 / 3;
    const uint64_t mid_target_budget = fixed_est_bytes + mid_cache;
    for (int tight_rank : {0, 1}) {
        const int other_rank = 1 - tight_rank;
        const uint64_t tight_total = devs[size_t(tight_rank)].vram_total;
        const uint64_t other_total = devs[size_t(other_rank)].vram_total;
        if (tight_total <= tight_target_budget + (uint64_t(64) << 20) ||
            other_total <= mid_target_budget + (uint64_t(64) << 20))
            continue;

        // (a) One VRAM-resident, one partial with autotune=true (probes only the RAM-backed rank, mixed split/plain).
        {
            am::EngineOptions opts = base_opts;
            opts.autotune = true;
            opts.keep_free_vram_bytes_per_gpu = {uint64_t(512) << 20, uint64_t(512) << 20};
            opts.keep_free_vram_bytes_per_gpu[size_t(tight_rank)] = tight_total - tight_target_budget;
            am::Engine eng = must(am::Engine::create(gguf, am::qwen4_loader(), opts));
            const am::MemoryPlan& p = eng.memory_plan();
            CHECK(p.ranks[size_t(other_rank)].vram_resident_experts);
            CHECK_FALSE(p.ranks[size_t(tight_rank)].vram_resident_experts);
            CHECK(run_one(eng) == ref_tokens);
        }

        // (b) Both RAM-backed with unequal reserves and autotune=true (weighted CPU cores + per-rank probing).
        {
            am::EngineOptions opts = base_opts;
            opts.autotune = true;
            opts.keep_free_vram_bytes_per_gpu = {uint64_t(512) << 20, uint64_t(512) << 20};
            opts.keep_free_vram_bytes_per_gpu[size_t(tight_rank)] = tight_total - tight_target_budget;
            opts.keep_free_vram_bytes_per_gpu[size_t(other_rank)] = other_total - mid_target_budget;
            am::Engine eng = must(am::Engine::create(gguf, am::qwen4_loader(), opts));
            const am::MemoryPlan& p = eng.memory_plan();
            CHECK_FALSE(p.ranks[0].vram_resident_experts);
            CHECK_FALSE(p.ranks[1].vram_resident_experts);
            CHECK(p.ranks[size_t(other_rank)].cache > p.ranks[size_t(tight_rank)].cache);
            CHECK(run_one(eng) == ref_tokens);
        }
    }
}

TEST_CASE("Engine TP=2: CommMode::Host parity, prefix cache, prefill_logits, pipeline, and DFlash") {
    if (!have_two_gpus())
        return;

    am::test::TempDir dir;
    const std::string path = am::test::write_forward_tiny_gguf(dir, /*tp_scale=*/2);
    const std::vector<std::string> paths{path};
    const am::GgufModel gguf = must(am::GgufModel::open(paths));

    const am::kernels::SamplingParams greedy{.temperature = 0.0f};
    std::vector<int32_t> prompt(96);
    for (size_t i = 0; i < prompt.size(); ++i)
        prompt[i] = int32_t((i * 5 + 1) % am::test::kForwardTinyVocab);

    // 1. 1-GPU vs TP=2 (CommMode::Host) greedy token parity + prefix cache replay with decode graphs.
    {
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
        opt2.tp_comm_mode = am::CommMode::Host;

        am::Engine eng1 = must(am::Engine::create(gguf, am::qwen4_loader(), opt1));
        am::Engine eng2 = must(am::Engine::create(gguf, am::qwen4_loader(), opt2));
        std::thread t1([&] { eng1.run(); });
        std::thread t2([&] { eng2.run(); });

        auto [tok1, fin1] = run_req(
            eng1,
            {.prompt = prompt, .sampling = greedy, .max_tokens = 12, .images = {}, .image_spans = {},
             .stop_tokens = {}});
        auto [tok2, fin2] = run_req(
            eng2,
            {.prompt = prompt, .sampling = greedy, .max_tokens = 12, .images = {}, .image_spans = {},
             .stop_tokens = {}});
        CHECK(fin1.reason == am::FinishReason::Length);
        CHECK(fin2.reason == am::FinishReason::Length);
        CHECK(tok1 == tok2);

        std::vector<int32_t> prompt2 = prompt;
        for (int i = 0; i < 16; ++i)
            prompt2.push_back(int32_t((i * 3 + 2) % am::test::kForwardTinyVocab));
        auto [tok2_a, fin2_a] = run_req(
            eng1,
            {.prompt = prompt2, .sampling = greedy, .max_tokens = 8, .images = {}, .image_spans = {},
             .stop_tokens = {}});
        auto [tok2_b, fin2_b] = run_req(
            eng2,
            {.prompt = prompt2, .sampling = greedy, .max_tokens = 8, .images = {}, .image_spans = {},
             .stop_tokens = {}});
        CHECK(fin2_b.cached_tokens > 0);
        CHECK(fin2_b.cached_tokens == fin2_a.cached_tokens);
        CHECK(tok2_b == tok2_a);

        eng1.stop();
        eng2.stop();
        t1.join();
        t2.join();
    }

    // 2. prefill_logits parity under CommMode::Host (rank-0-only tp_logits_buf VMM access + host logits gather).
    {
        const am::EngineOptions opt1{.device = 0,
                                     .max_seqs = 1,
                                     .max_context = 512,
                                     .max_chunk = 128,
                                     .decode_graphs = true,
                                     .autotune = false,
                                     .probe_min_h2d_s = 0.0,
                                     .probe_vram = false,
                                     .prefix_cache = false,
                                     .kv_ram_offload = am::KvRamOffload::Off};
        am::EngineOptions opt2 = opt1;
        opt2.devices = {0, 1};
        opt2.tp_comm_mode = am::CommMode::Host;

        am::Engine eng1 = must(am::Engine::create(gguf, am::qwen4_loader(), opt1));
        am::Engine eng2 = must(am::Engine::create(gguf, am::qwen4_loader(), opt2));

        std::vector<int32_t> long_prompt(300);
        for (size_t i = 0; i < long_prompt.size(); ++i)
            long_prompt[i] = int32_t((i * 7 + 3) % am::test::kForwardTinyVocab);
        const am::Request req{
            .prompt = long_prompt, .sampling = greedy, .max_tokens = 0, .images = {}, .image_spans = {},
            .stop_tokens = {}};

        auto collect_logits = [&](am::Engine& eng) {
            std::vector<float> out(long_prompt.size() * size_t(am::test::kForwardTinyVocab));
            int64_t rows_seen = 0;
            must(eng.prefill_logits(req, /*first_logit_tok=*/0,
                                    [&](const float* d_logits, int n_rows, int64_t first_tok,
                                        cudaStream_t stream) -> am::Status {
                                        am::gpu::set_device(0);
                                        const size_t n_elems = size_t(n_rows) * size_t(am::test::kForwardTinyVocab);
                                        am::gpu::copy_async(out.data() + size_t(first_tok) * size_t(am::test::kForwardTinyVocab),
                                                            d_logits, n_elems * sizeof(float), stream);
                                        am::gpu::sync_stream(stream);
                                        rows_seen += n_rows;
                                        return {};
                                    }));
            CHECK(rows_seen == int64_t(long_prompt.size()));
            return out;
        };

        const std::vector<float> ref_logits = collect_logits(eng1);
        const std::vector<float> host_logits = collect_logits(eng2);
        CHECK(eng2.elastic_snapshot().mapped_prefill_bytes == 0);
        double d2 = 0.0, r2 = 0.0;
        for (size_t i = 0; i < ref_logits.size(); ++i) {
            REQUIRE(std::isfinite(host_logits[i]));
            const double d = double(host_logits[i]) - double(ref_logits[i]);
            d2 += d * d;
            r2 += double(ref_logits[i]) * double(ref_logits[i]);
        }
        const double rms = r2 > 0.0 ? std::sqrt(d2 / r2) : std::sqrt(d2);
        CHECK(rms < 1e-2);
    }

    // 3. Pipelined prefill under CommMode::Host (dual TpComm instances) matches unpipelined.
    {
        const am::EngineOptions pipe_opts{.device = 0,
                                          .devices = {0, 1},
                                          .max_seqs = 1,
                                          .max_context = 2048,
                                          .max_chunk = 1024,
                                          .decode_graphs = true,
                                          .prefill_pipeline = true,
                                          .autotune = false,
                                          .probe_min_h2d_s = 0.0,
                                          .probe_vram = false,
                                          .prefix_cache = false,
                                          .kv_ram_offload = am::KvRamOffload::On,
                                          .tp_comm_mode = am::CommMode::Host};
        am::EngineOptions nopipe_opts = pipe_opts;
        nopipe_opts.prefill_pipeline = false;

        am::Engine eng_pipe = must(am::Engine::create(gguf, am::qwen4_loader(), pipe_opts));
        am::Engine eng_nopipe = must(am::Engine::create(gguf, am::qwen4_loader(), nopipe_opts));
        std::thread tp([&] { eng_pipe.run(); });
        std::thread tnp([&] { eng_nopipe.run(); });

        std::vector<int32_t> long_prompt(1024);
        for (size_t i = 0; i < long_prompt.size(); ++i)
            long_prompt[i] = int32_t((i * 7 + 3) % am::test::kForwardTinyVocab);
        const am::Request req{
            .prompt = long_prompt, .sampling = greedy, .max_tokens = 8, .images = {}, .image_spans = {},
            .stop_tokens = {}};
        auto [tok_p, fin_p] = run_req(eng_pipe, req);
        auto [tok_np, fin_np] = run_req(eng_nopipe, req);
        CHECK(fin_p.reason == am::FinishReason::Length);
        CHECK(fin_np.reason == am::FinishReason::Length);
        CHECK(tok_p == tok_np);

        eng_pipe.stop();
        eng_nopipe.stop();
        tp.join();
        tnp.join();
    }

    // 4. DFlash speculation under CommMode::Host (exercises Host broadcast + gather + LL all-reduce in graphs).
    {
        using TinyDraft = am::test::TinyDflashT<256, 8, 32, 256>;
        TinyDraft tiny;
        tiny.block_size = 8;
        tiny.target_layers = {1, 3};
        const std::string draft_path = tiny.write_finite(dir);
        const std::vector<std::string> draft_paths{draft_path};
        const am::GgufModel draft = must(am::GgufModel::open(draft_paths));

        const am::EngineOptions plain_opts{.device = 0,
                                           .devices = {0, 1},
                                           .max_seqs = 2,
                                           .max_context = 512,
                                           .max_chunk = 128,
                                           .decode_graphs = true,
                                           .autotune = false,
                                           .probe_min_h2d_s = 0.0,
                                           .probe_vram = false,
                                           .prefix_cache = false,
                                           .tp_comm_mode = am::CommMode::Host};
        am::EngineOptions df_opts = plain_opts;
        df_opts.drafts = {{.kind = "dflash", .n_max = 7, .p_min = 0.0f, .model = &draft}};

        am::Engine eng_plain = must(am::Engine::create(gguf, am::qwen4_loader(), plain_opts));
        am::Engine eng_df = must(am::Engine::create(gguf, am::qwen4_loader(), df_opts));
        std::thread tp([&] { eng_plain.run(); });
        std::thread td([&] { eng_df.run(); });

        const am::Request req{
            .prompt = prompt, .sampling = greedy, .max_tokens = 24, .images = {}, .image_spans = {},
            .stop_tokens = {}};
        auto [tok_p, fin_p] = run_req(eng_plain, req);
        auto [tok_d, fin_d] = run_req(eng_df, req);
        CHECK(fin_p.reason == am::FinishReason::Length);
        CHECK(fin_d.reason == am::FinishReason::Length);
        CHECK(tok_d == tok_p);

        eng_plain.stop();
        eng_df.stop();
        tp.join();
        td.join();
        check_totals(eng_df.spec_totals(), {.rounds = 20, .plain = 1, .drafted = 125, .accepted = 2});
    }
}
