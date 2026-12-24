// NemoChonk engine integration for MTP speculation: inline and separate draft GGUF packaging, depth 3, prefix
// cache restore, n-gram shared rounds, and KV RAM offload with tiered prefill.
#include "../gpu/gpu_test.h"
#include "../model/tiny_nemochonk.h"
#include "engine/engine.h"
#include "gpu/device.h"
#include "kernels/kernels.h"
#include "model/nemochonk/nemochonk_loader.h"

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
    explicit Fixture(bool with_mtp = false) {
        am::gpu::set_device(0);
        must(am::kernels::init());
        path = am::test::write_forward_tiny_nemochonk(dir, with_mtp, true, /*all_f32=*/true);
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
    for (int i = 0; i < n; ++i)
        p.push_back(int32_t((i * 5 + salt * 7 + 1) % 32));
    return p;
}

bool have_two_p2p_gpus() {
    auto devs = am::gpu::list_devices();
    if (!devs || devs.value().size() < 2)
        return false;
    return am::gpu::can_access_peer(0, 1) && am::gpu::can_access_peer(1, 0);
}

std::vector<int32_t> run_once(const am::GgufModel& model, am::EngineOptions o, am::Request req) {
    o.probe_min_h2d_s = 0.0;
    o.probe_vram = false;
    Running r(must(am::Engine::create(model, am::nemochonk_loader(), o)));
    const Output out = collect(*r.submit(std::move(req)));
    REQUIRE(out.finish.reason == am::FinishReason::Length);
    return out.tokens;
}

} // namespace

TEST_CASE("NemoChonk MTP: inline and separate drafts match plain greedy decode and report stats") {
    const std::vector<int32_t> prompt = prompt_of(40, 9);
    const std::vector<int32_t> repeated = [] {
        std::vector<int32_t> p;
        for (int i = 0; i < 4; ++i)
            for (int t : {1, 2, 3, 4})
                p.push_back(t);
        return p;
    }();
    const am::EngineOptions base{.max_seqs = 2,
                                 .max_context = 256,
                                 .max_chunk = 16,
                                 .decode_graphs = true,
                                 .prefix_cache = true,
                                 .kv_ram_offload = am::KvRamOffload::Off};
    Fixture inline_fx(true);
    const std::vector<int32_t> want_prompt = run_once(*inline_fx.model, base, greedy(prompt, 8));
    const std::vector<int32_t> want_repeated = run_once(*inline_fx.model, base, greedy(repeated, 6));

    // Inline MTP: ungated rounds verify drafts; greedy tokens equal the non-spec baseline.
    {
        am::EngineOptions o = base;
        o.probe_min_h2d_s = 0.0;
    o.probe_vram = false;
        o.drafts = {{.kind = "mtp", .n_max = 2, .p_min = 0.0f}};
        am::Engine engine = must(am::Engine::create(*inline_fx.model, am::nemochonk_loader(), o));
        std::thread thread([&] { engine.run(); });
        const Output a = collect(*engine.submit(greedy(prompt, 8)));
        const Output b = collect(*engine.submit(greedy(repeated, 6)));
        engine.stop();
        thread.join();
        CHECK(a.tokens == want_prompt);
        CHECK(b.tokens == want_repeated);
        CHECK(a.finish.reason == am::FinishReason::Length);
        CHECK(b.finish.reason == am::FinishReason::Length);
        const am::SpecTotals totals = engine.spec_totals();
        CHECK(totals.rounds > 0);
        CHECK(totals.drafted > 0);
    }
    // With the n-gram drafter sharing rounds, MTP follows n-gram rounds and plain steps without drifting.
    {
        am::EngineOptions o = base;
        o.probe_min_h2d_s = 0.0;
    o.probe_vram = false;
        o.drafts = {{.kind = "mtp", .n_max = 3, .p_min = 0.0f}, {.kind = "ngram", .n_max = 8, .p_min = 0.0f}};
        am::Engine engine = must(am::Engine::create(*inline_fx.model, am::nemochonk_loader(), o));
        std::thread thread([&] { engine.run(); });
        const Output a = collect(*engine.submit(greedy(repeated, 6)));
        engine.stop();
        thread.join();
        CHECK(a.tokens == want_repeated);
        const am::SpecTotals totals = engine.spec_totals();
        CHECK(totals.rounds > 0);
        CHECK(totals.drafted > 0);
    }
    // Prefix-cache restore of the MTP KV layer: the second request reuses the cached prefix and drafts on top.
    {
        const std::vector<int32_t> long_prompt = prompt_of(100, 5);
        am::EngineOptions plain_o = base;
        plain_o.probe_min_h2d_s = 0.0;
        plain_o.probe_vram = false;
        am::EngineOptions mtp_o = plain_o;
        mtp_o.drafts = {{.kind = "mtp", .n_max = 2, .p_min = 0.0f}};
        am::Engine plain_engine = must(am::Engine::create(*inline_fx.model, am::nemochonk_loader(), plain_o));
        std::thread plain_thread([&] { plain_engine.run(); });
        const Output p1 = collect(*plain_engine.submit(greedy(long_prompt, 4)));
        const Output p2 = collect(*plain_engine.submit(greedy(long_prompt, 4)));
        plain_engine.stop();
        plain_thread.join();
        REQUIRE(p2.finish.cached_tokens > 0);
        am::Engine mtp_engine = must(am::Engine::create(*inline_fx.model, am::nemochonk_loader(), mtp_o));
        std::thread mtp_thread([&] { mtp_engine.run(); });
        const Output m1 = collect(*mtp_engine.submit(greedy(long_prompt, 4)));
        const Output m2 = collect(*mtp_engine.submit(greedy(long_prompt, 4)));
        mtp_engine.stop();
        mtp_thread.join();
        CHECK(m1.tokens == p1.tokens);
        CHECK(m2.tokens == p2.tokens);
        CHECK(m2.finish.cached_tokens == p2.finish.cached_tokens);
        const am::SpecTotals totals = mtp_engine.spec_totals();
        CHECK(totals.rounds > 0);
        CHECK(totals.drafted > 0);
    }
    // Companion MTP GGUF: target has no inline MTP; companion merge via GgufModel::open supplies the block.
    {
        Fixture fx(false);
        const std::string draft_path = am::test::write_forward_tiny_nemochonk(
            fx.dir, /*with_mtp=*/false, /*mtp_pre_norm=*/true, /*all_f32=*/true, 32, /*mtp_only=*/true,
            /*draft_shared_tensors=*/false);
        const std::vector<std::string> merged_paths{fx.path, draft_path};
        am::GgufModel merged = must(am::GgufModel::open(merged_paths));
        am::EngineOptions o = base;
        o.probe_min_h2d_s = 0.0;
        o.probe_vram = false;
        o.drafts = {{.kind = "mtp", .n_max = 2, .p_min = 0.0f}};
        const std::vector<int32_t> plain = run_once(*fx.model, base, greedy(prompt, 8));
        am::Engine engine = must(am::Engine::create(merged, am::nemochonk_loader(), o));
        std::thread thread([&] { engine.run(); });
        const Output out = collect(*engine.submit(greedy(prompt, 8)));
        engine.stop();
        thread.join();
        CHECK(out.tokens == plain);
        CHECK(out.finish.reason == am::FinishReason::Length);
        const am::SpecTotals totals = engine.spec_totals();
        CHECK(totals.rounds > 0);
        CHECK(totals.drafted > 0);
    }
    // A companion MTP pack carrying copies of the shared embedding/LM head is accepted too.
    {
        Fixture fx(false);
        const std::string draft_path = am::test::write_forward_tiny_nemochonk(
            fx.dir, /*with_mtp=*/false, /*mtp_pre_norm=*/true, /*all_f32=*/true, 32, /*mtp_only=*/true,
            /*draft_shared_tensors=*/true);
        const std::vector<std::string> merged_paths{fx.path, draft_path};
        am::GgufModel merged = must(am::GgufModel::open(merged_paths));
        am::EngineOptions o = base;
        o.probe_min_h2d_s = 0.0;
        o.probe_vram = false;
        o.drafts = {{.kind = "mtp", .n_max = 2, .p_min = 0.5f}};
        const std::vector<int32_t> plain = run_once(*fx.model, base, greedy(prompt, 4));
        const std::vector<int32_t> got = run_once(merged, o, greedy(prompt, 4));
        CHECK(got == plain);
    }
}

TEST_CASE("NemoChonk MTP: depth 3 runs with KV RAM offload and tiered prefill") {
    Fixture fx(true);
    const std::vector<int32_t> prompt = prompt_of(140, 11);
    const am::EngineOptions base{.max_seqs = 2,
                                 .max_context = 256,
                                 .max_chunk = 144,
                                 .decode_graphs = false,
                                 .kv_ram_offload = am::KvRamOffload::Off};
    const std::vector<int32_t> plain = run_once(*fx.model, base, greedy(prompt, 4));
    for (am::KvType kv_type : {am::KvType::F16, am::KvType::Q8_0}) {
        CAPTURE(int(kv_type));
        am::EngineOptions o = base;
        o.probe_min_h2d_s = 0.0;
    o.probe_vram = false;
        o.kv_type = kv_type;
        o.decode_graphs = true;
        o.kv_ram_offload = am::KvRamOffload::On;
        o.drafts = {{.kind = "mtp", .n_max = 3, .p_min = 0.0f}};
        am::Engine engine = must(am::Engine::create(*fx.model, am::nemochonk_loader(), o));
        std::thread thread([&] { engine.run(); });
        const Output out = collect(*engine.submit(greedy(prompt, 4)));
        engine.stop();
        thread.join();
        CHECK(out.finish.reason == am::FinishReason::Length);
        if (kv_type == am::KvType::F16)
            CHECK(out.tokens == plain);
        const am::SpecTotals totals = engine.spec_totals();
        CHECK(totals.rounds > 0);
        CHECK(totals.drafted >= 3);
    }
}

TEST_CASE("NemoChonk MTP: TP=2 inline and separate drafts match plain greedy decode") {
    if (!have_two_p2p_gpus())
        return;
    const std::vector<int32_t> prompt = prompt_of(30, 9);
    const am::EngineOptions base{.max_seqs = 2,
                                 .max_context = 256,
                                 .max_chunk = 16,
                                 .decode_graphs = true,
                                 .autotune = false,
                                 .probe_min_h2d_s = 0.0,
                                 .probe_vram = false,
                                 .prefix_cache = false,
                                 .kv_ram_offload = am::KvRamOffload::Off};
    am::EngineOptions tp = base;
    tp.devices = {0, 1};
    {
        Fixture fx(true);
        const std::vector<int32_t> plain = run_once(*fx.model, base, greedy(prompt, 6));
        am::EngineOptions o = tp;
        o.drafts = {{.kind = "mtp", .n_max = 2, .p_min = 0.0f}};
        am::Engine engine = must(am::Engine::create(*fx.model, am::nemochonk_loader(), o));
        std::thread thread([&] { engine.run(); });
        const Output out = collect(*engine.submit(greedy(prompt, 6)));
        engine.stop();
        thread.join();
        CHECK(out.tokens == plain);
        CHECK(out.finish.reason == am::FinishReason::Length);
        const am::SpecTotals totals = engine.spec_totals();
        CHECK(totals.rounds > 0);
        CHECK(totals.drafted > 0);
    }
    {
        Fixture fx(false);
        const std::string draft_path = am::test::write_forward_tiny_nemochonk(
            fx.dir, /*with_mtp=*/false, /*mtp_pre_norm=*/true, /*all_f32=*/true, 32, /*mtp_only=*/true,
            /*draft_shared_tensors=*/false);
        const std::vector<std::string> merged_paths{fx.path, draft_path};
        am::GgufModel merged = must(am::GgufModel::open(merged_paths));
        const std::vector<int32_t> plain = run_once(*fx.model, tp, greedy(prompt, 6));
        am::EngineOptions o = tp;
        o.drafts = {{.kind = "mtp", .n_max = 2, .p_min = 0.0f}};
        am::Engine engine = must(am::Engine::create(merged, am::nemochonk_loader(), o));
        std::thread thread([&] { engine.run(); });
        const Output out = collect(*engine.submit(greedy(prompt, 6)));
        engine.stop();
        thread.join();
        CHECK(out.tokens == plain);
        CHECK(out.finish.reason == am::FinishReason::Length);
        const am::SpecTotals totals = engine.spec_totals();
        CHECK(totals.rounds > 0);
        CHECK(totals.drafted > 0);
    }
}
