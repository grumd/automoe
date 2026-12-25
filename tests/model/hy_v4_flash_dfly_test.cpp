// DFly2.1 speculative decoding integration tests on a tiny forward-valid Hy4.1-flash model:
// config/weight loading (inline & companion GGUF), lossless greedy equivalence (TP=1, dfly,ngram, p_min/n_max),
// and multi-GPU TP=2 equivalence.
#include "../gpu/gpu_test.h"
#include "../model/tiny_hy_v4_flash.h"
#include "engine/engine.h"
#include "gpu/device.h"
#include "kernels/kernels.h"
#include "model/hy_v4_flash/dfly_config.h"
#include "model/hy_v4_flash/dfly_weights.h"
#include "model/hy_v4_flash/hy_v4_flash_config.h"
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

am::Request greedy(std::vector<int32_t> prompt, int max_tokens) {
    return {.prompt = std::move(prompt),
            .sampling = {},
            .max_tokens = max_tokens,
            .images = {},
            .image_spans = {},
            .stop_tokens = {}};
}

std::vector<int32_t> repeated_prompt() {
    std::vector<int32_t> p;
    for (int i = 0; i < 4; ++i)
        for (int t : {1, 2, 3, 4})
            p.push_back(t);
    return p;
}

bool have_two_p2p_gpus() {
    auto devs = am::gpu::list_devices();
    if (!devs || devs.value().size() < 2)
        return false;
    return am::gpu::can_access_peer(0, 1) && am::gpu::can_access_peer(1, 0);
}

am::test::TinyDflyOptions default_dfly_opts() {
    am::test::TinyDflyOptions d;
    d.enabled = true;
    return d;
}

std::pair<std::vector<int32_t>, am::SpecTotals> run_once(const am::GgufModel& model, am::EngineOptions o,
                                                         am::Request req) {
    o.probe_min_h2d_s = 0.0;
    o.probe_vram = false;
    am::Engine engine = must(am::Engine::create(model, am::hy_v4_flash_loader(), o));
    std::thread thread([&] { engine.run(); });
    const Output out = collect(*engine.submit(std::move(req)));
    engine.stop();
    thread.join();
    REQUIRE(out.finish.reason == am::FinishReason::Length);
    return {out.tokens, engine.spec_totals()};
}

void init_gpu0() {
    am::gpu::set_device(0);
    must(am::kernels::init());
}

} // namespace

TEST_CASE("HyV4Flash DFly2.1: config and weight loading (inline and companion)") {
    init_gpu0();
    am::test::TempDir dir;

    // 1. Base model without DFly weights fails cleanly when --spec dfly is requested.
    {
        const std::string base_path = am::test::write_tiny_hy_v4_flash(dir, {.filename = "base.gguf"});
        am::GgufModel base = must(am::GgufModel::open(std::vector<std::string>{base_path}));
        CHECK_FALSE(am::DflyConfig::present_in(base));

        am::EngineOptions o{.max_seqs = 1,
                            .max_context = 256,
                            .max_chunk = 16,
                            .decode_graphs = true,
                            .probe_min_h2d_s = 0.0,
                            .probe_vram = false,
                            .drafts = {am::DraftConfig{.kind = "dfly", .n_max = 7, .p_min = 0.0f}}};
        auto res = am::Engine::create(base, am::hy_v4_flash_loader(), o);
        REQUIRE_FALSE(res.ok());
        CHECK(res.error().message.find("dfly") != std::string::npos);
    }

    // 2. Inline DFly2.1 GGUF parses config and loads weights cleanly.
    {
        am::test::TinyHyV4FlashOptions opts;
        opts.dfly = default_dfly_opts();
        opts.filename = "inline_dfly.gguf";
        const std::string path = am::test::write_tiny_hy_v4_flash(dir, opts);
        am::GgufModel m = must(am::GgufModel::open(std::vector<std::string>{path}));
        CHECK(am::DflyConfig::present_in(m));
        const am::HyV4FlashConfig tc = must(am::HyV4FlashConfig::from_gguf(m));
        const am::DflyConfig dc = must(am::DflyConfig::from_gguf(m, tc));
        CHECK(dc.n_layer == 2);
        CHECK(dc.block_size == 8);
        CHECK(dc.fuse012);
        CHECK(dc.lc_enabled);
        CHECK(dc.conf_enabled);
        const am::DflyWeights dw = must(am::DflyWeights::load(m, dc, tc, 0, 0, 1));
        CHECK(dw.total_bytes() > 0);
        CHECK(dw.layers.size() == 2);
        CHECK(dw.layers[0].attn_post_proj_norm.data != nullptr);
        CHECK(dw.layers[0].attn_sinks.data != nullptr);
        CHECK(dw.fusion.gate1.data != nullptr);
        CHECK(dw.fusion.gate2.data != nullptr);
        CHECK(dw.lc.slot_scale.data != nullptr);
        CHECK(dw.conf.proj_bias.data != nullptr);
    }

    // 3. Standalone companion DFly2.1 GGUF merges cleanly via GgufModel::open.
    {
        const std::string base_path = am::test::write_tiny_hy_v4_flash(dir, {.filename = "main_for_comp.gguf"});
        am::test::TinyDflyOptions dopts = default_dfly_opts();
        dopts.filename = "companion_dfly.gguf";
        const std::string comp_path = am::test::write_tiny_hy_v4_flash_dfly_companion(dir, dopts);
        am::GgufModel merged = must(am::GgufModel::open(std::vector<std::string>{base_path, comp_path}));
        CHECK(am::DflyConfig::present_in(merged));
        const am::HyV4FlashConfig tc = must(am::HyV4FlashConfig::from_gguf(merged));
        const am::DflyConfig dc = must(am::DflyConfig::from_gguf(merged, tc));
        CHECK(dc.n_layer == 2);
        CHECK(dc.lc_enabled);
        CHECK(dc.conf_enabled);
        const am::DflyWeights dw = must(am::DflyWeights::load(merged, dc, tc, 0, 0, 1));
        CHECK(dw.total_bytes() > 0);
    }
}

TEST_CASE("HyV4Flash DFly2.1: lossless greedy equivalence on TP=1") {
    init_gpu0();
    am::test::TempDir dir;

    am::test::TinyHyV4FlashOptions inline_opts;
    inline_opts.dfly = default_dfly_opts();
    inline_opts.filename = "inline_eq.gguf";
    const std::string inline_path = am::test::write_tiny_hy_v4_flash(dir, inline_opts);
    am::GgufModel inline_model = must(am::GgufModel::open(std::vector<std::string>{inline_path}));

    const std::string base_path = am::test::write_tiny_hy_v4_flash(dir, {.filename = "base_eq.gguf"});
    am::test::TinyDflyOptions comp_opts = default_dfly_opts();
    comp_opts.filename = "comp_eq.gguf";
    const std::string comp_path = am::test::write_tiny_hy_v4_flash_dfly_companion(dir, comp_opts);
    am::GgufModel comp_model = must(am::GgufModel::open(std::vector<std::string>{base_path, comp_path}));

    const std::vector<int32_t> prompt = repeated_prompt();
    constexpr int max_tokens = 12;
    const am::EngineOptions base{.max_seqs = 2, .max_context = 256, .max_chunk = 8, .decode_graphs = true};

    // Baseline: --spec off
    const auto [plain_tokens, plain_stats] = run_once(inline_model, base, greedy(prompt, max_tokens));
    CHECK(plain_tokens.size() == size_t(max_tokens));
    CHECK(plain_stats.rounds == 0);

    // Inline: --spec dfly
    {
        am::EngineOptions o = base;
        o.drafts = {am::DraftConfig{.kind = "dfly", .n_max = 7, .p_min = 0.0f}};
        const auto [toks, stats] = run_once(inline_model, o, greedy(prompt, max_tokens));
        CHECK(toks == plain_tokens);
        CHECK(stats.rounds > 0);
        CHECK(stats.drafted > 0);
    }

    // Companion: --spec dfly (baseline computed on base_eq.gguf since header metadata offsets differ from inline_eq.gguf)
    {
        const auto [comp_plain_tokens, comp_plain_stats] = run_once(comp_model, base, greedy(prompt, max_tokens));
        CHECK(comp_plain_tokens.size() == size_t(max_tokens));
        CHECK(comp_plain_stats.rounds == 0);

        am::EngineOptions o = base;
        o.drafts = {am::DraftConfig{.kind = "dfly", .n_max = 7, .p_min = 0.0f}};
        const auto [toks, stats] = run_once(comp_model, o, greedy(prompt, max_tokens));
        CHECK(toks == comp_plain_tokens);
        CHECK(stats.rounds > 0);
        CHECK(stats.drafted > 0);
    }

    // Inline: --spec dfly,ngram (repeated prompt triggers ngram alongside dfly)
    {
        am::EngineOptions o = base;
        o.drafts = {am::DraftConfig{.kind = "dfly", .n_max = 7, .p_min = 0.0f},
                    am::DraftConfig{.kind = "ngram", .n_max = 4, .p_min = 0.0f}};
        const auto [toks, stats] = run_once(inline_model, o, greedy(prompt, max_tokens));
        CHECK(toks == plain_tokens);
        CHECK(stats.rounds > 0);
        CHECK(stats.drafted > 0);
    }

    // Inline: confidence_head gating (p_min > 0) and n_max = 3 clamping
    {
        am::EngineOptions o = base;
        o.drafts = {am::DraftConfig{.kind = "dfly", .n_max = 3, .p_min = 0.5f}};
        const auto [toks, stats] = run_once(inline_model, o, greedy(prompt, max_tokens));
        CHECK(toks == plain_tokens);
    }
}

TEST_CASE("HyV4Flash DFly2.1: multi-GPU TP=2 equivalence") {
    if (!have_two_p2p_gpus())
        return;
    init_gpu0();
    am::test::TempDir dir;

    am::test::TinyHyV4FlashOptions opts;
    opts.expert_ffn = 64; // MXFP4 block width is 32, so TP=2 local width needs >= 64
    opts.dfly = default_dfly_opts();
    opts.filename = "tp2_dfly.gguf";
    const std::string path = am::test::write_tiny_hy_v4_flash(dir, opts);
    am::GgufModel model = must(am::GgufModel::open(std::vector<std::string>{path}));

    const std::vector<int32_t> prompt = repeated_prompt();
    constexpr int max_tokens = 10;
    const am::EngineOptions tp_base{.devices = {0, 1},
                                    .max_seqs = 2,
                                    .max_context = 256,
                                    .max_chunk = 8,
                                    .decode_graphs = true,
                                    .autotune = false,
                                    .prefix_cache = false};

    const auto [plain_tokens, plain_stats] = run_once(model, tp_base, greedy(prompt, max_tokens));
    CHECK(plain_tokens.size() == size_t(max_tokens));

    am::EngineOptions tp_dfly = tp_base;
    tp_dfly.drafts = {am::DraftConfig{.kind = "dfly", .n_max = 5, .p_min = 0.0f}};
    const auto [dfly_tokens, dfly_stats] = run_once(model, tp_dfly, greedy(prompt, max_tokens));
    CHECK(dfly_tokens == plain_tokens);
    CHECK(dfly_stats.rounds > 0);
    CHECK(dfly_stats.drafted > 0);
}
