// Engine integration on a tiny forward-valid NemoChonk model: greedy output, concurrent sequences, n-gram
// speculation, Q8_0 KV, KV RAM offload and prefix-cache reuse.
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
    am::Engine create(am::EngineOptions o) {
        o.probe_min_h2d_s = 0.0;
    o.probe_vram = false;
        return must(am::Engine::create(*model, am::nemochonk_loader(), o));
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

bool have_two_gpus() {
    auto devs = am::gpu::list_devices();
    return devs && devs.value().size() >= 2;
}

std::vector<int32_t> run_once(const am::GgufModel& model, am::EngineOptions o, am::Request req) {
    o.probe_min_h2d_s = 0.0;
    o.probe_vram = false;
    Running r(must(am::Engine::create(model, am::nemochonk_loader(), o)));
    const Output out = collect(*r.submit(std::move(req)));
    REQUIRE(out.finish.reason == am::FinishReason::Length);
    return out.tokens;
}

void run_tp2_replicated_tiered_kv_test(am::CommMode comm_mode) {
    // Exercise both max_context > top_k (indexer all-reduce path) and max_context <= top_k (no indexer all-reduce,
    // relying on TpComm::barrier for rank 0 -> rank 1 host-KV visibility).
    for (int top_k : {4, 256}) {
        CAPTURE(top_k);
        am::test::TempDir dir;
        const std::string path =
            am::test::write_forward_tiny_nemochonk(dir, /*with_mtp=*/false, /*mtp_pre_norm=*/true, /*all_f32=*/true,
                                                   /*index_top_k=*/top_k);
        const am::GgufModel model = must(am::GgufModel::open(std::vector<std::string>{path}));
        const std::vector<int32_t> prompt = prompt_of(100, 11 + top_k);

        for (am::KvType kv_type : {am::KvType::F16, am::KvType::Q8_0}) {
            CAPTURE(int(kv_type));
            am::EngineOptions vram_opts{.devices = {0, 1},
                                        .max_seqs = 2,
                                        .max_context = 256,
                                        .kv_step_tokens = 64,
                                        .max_chunk = 32,
                                        .decode_graphs = true,
                                        .autotune = false,
                                        .probe_min_h2d_s = 0.0,
                                        .probe_vram = false,
                                        .prefix_cache = true,
                                        .kv_ram_offload = am::KvRamOffload::Off,
                                        .kv_type = kv_type,
                                        .tp_comm_mode = comm_mode};
            am::EngineOptions tier_opts = vram_opts;
            tier_opts.kv_ram_offload = am::KvRamOffload::On;

            const std::vector<int32_t> ref = run_once(model, vram_opts, greedy(prompt, 6));
            Running r(must(am::Engine::create(model, am::nemochonk_loader(), tier_opts)));
            const Output first = collect(*r.submit(greedy(prompt, 6)));
            const Output second = collect(*r.submit(greedy(prompt, 6)));
            CHECK(first.finish.reason == am::FinishReason::Length);
            CHECK(first.tokens == ref);
            CHECK(second.tokens == ref);
            CHECK(second.finish.cached_tokens == 64);
        }
    }
}

} // namespace

TEST_CASE("NemoChonk engine: greedy output matches across chunk sizes and graph modes") {
    Fixture fx;
    const std::vector<int32_t> prompt = prompt_of(10);
    const std::vector<int32_t> base = run_once(
        *fx.model, {.max_seqs = 1, .max_context = 256, .max_chunk = 4, .decode_graphs = false}, greedy(prompt, 5));
    const std::vector<int32_t> graph = run_once(
        *fx.model, {.max_seqs = 1, .max_context = 256, .max_chunk = 4, .decode_graphs = true}, greedy(prompt, 5));
    const std::vector<int32_t> big_chunk = run_once(
        *fx.model, {.max_seqs = 1, .max_context = 256, .max_chunk = 16, .decode_graphs = false}, greedy(prompt, 5));
    CHECK(base.size() == 5);
    CHECK(graph == base);
    CHECK(big_chunk == base);
}

TEST_CASE("NemoChonk engine: concurrent sequences and n-gram speculation") {
    Fixture fx;
    const std::vector<int32_t> pa = prompt_of(9, 1);
    const std::vector<int32_t> pb = prompt_of(7, 3);
    const am::EngineOptions opts{.max_seqs = 2, .max_context = 256, .max_chunk = 8, .decode_graphs = true};
    const std::vector<int32_t> base_a = run_once(*fx.model, opts, greedy(pa, 4));
    const std::vector<int32_t> base_b = run_once(*fx.model, opts, greedy(pb, 4));
    {
        am::EngineOptions o = opts;
        o.probe_min_h2d_s = 0.0;
    o.probe_vram = false;
        Running r(must(am::Engine::create(*fx.model, am::nemochonk_loader(), o)));
        auto ca = r.submit(greedy(pa, 4));
        auto cb = r.submit(greedy(pb, 4));
        const Output oa = collect(*ca);
        const Output ob = collect(*cb);
        CHECK(oa.tokens == base_a);
        CHECK(ob.tokens == base_b);
    }
    {
        am::EngineOptions o = opts;
        o.probe_min_h2d_s = 0.0;
    o.probe_vram = false;
        const am::DraftConfig d{.kind = "ngram", .n_max = 3, .p_min = 0.0f};
        o.drafts = {d};
        Running r(must(am::Engine::create(*fx.model, am::nemochonk_loader(), o)));
        std::vector<int32_t> repeated;
        for (int i = 0; i < 4; ++i)
            for (int t : {1, 2, 3, 4})
                repeated.push_back(t);
        am::EngineOptions plain_opts = opts;
        plain_opts.probe_min_h2d_s = 0.0;
        plain_opts.probe_vram = false;
        const std::vector<int32_t> plain = run_once(*fx.model, plain_opts, greedy(repeated, 6));
        const Output out = collect(*r.submit(greedy(repeated, 6)));
        CHECK(out.finish.reason == am::FinishReason::Length);
        CHECK(out.tokens == plain);
    }
}

TEST_CASE("NemoChonk engine: Q8_0 KV, prefix cache and KV RAM offload") {
    Fixture fx;
    const std::vector<int32_t> prompt = prompt_of(100, 5);
    const std::vector<int32_t> base = run_once(
        *fx.model, {.max_seqs = 1, .max_context = 256, .max_chunk = 8, .decode_graphs = false}, greedy(prompt, 4));

    // Second identical request reuses the prefix cache and produces the same tokens.
    {
        am::EngineOptions o{.max_seqs = 1, .max_context = 256, .max_chunk = 8, .decode_graphs = true};
        o.probe_min_h2d_s = 0.0;
    o.probe_vram = false;
        Running r(must(am::Engine::create(*fx.model, am::nemochonk_loader(), o)));
        const Output first = collect(*r.submit(greedy(prompt, 4)));
        const Output second = collect(*r.submit(greedy(prompt, 4)));
        CHECK(first.tokens == base);
        CHECK(second.tokens == base);
        CHECK(second.finish.cached_tokens == 64);
    }

    // KV RAM offload with both F16 and Q8_0 KV, and graphs enabled (warm-up captures the tier path). Each mode
    // must produce the same greedy tokens as its VRAM-resident baseline.
    const std::vector<int32_t> q8_base = run_once(*fx.model,
                                                  {.max_seqs = 2,
                                                   .max_context = 256,
                                                   .max_chunk = 8,
                                                   .decode_graphs = false,
                                                   .kv_ram_offload = am::KvRamOffload::Off,
                                                   .kv_type = am::KvType::Q8_0},
                                                  greedy(prompt, 4));
    for (am::KvType kv_type : {am::KvType::F16, am::KvType::Q8_0}) {
        CAPTURE(int(kv_type));
        am::EngineOptions o{.max_seqs = 2,
                            .max_context = 256,
                            .max_chunk = 8,
                            .decode_graphs = true,
                            .kv_ram_offload = am::KvRamOffload::On,
                            .kv_type = kv_type};
        o.probe_min_h2d_s = 0.0;
    o.probe_vram = false;
        Running r(must(am::Engine::create(*fx.model, am::nemochonk_loader(), o)));
        const Output out = collect(*r.submit(greedy(prompt, 4)));
        CHECK(out.finish.reason == am::FinishReason::Length);
        CHECK(out.tokens == (kv_type == am::KvType::F16 ? base : q8_base));
        CHECK(r.engine.elastic_snapshot().mapped_kv_bytes > 0);
    }
}

TEST_CASE("NemoChonk engine: TP=2 greedy output and prefix cache match 1-GPU") {
    if (!have_two_gpus())
        return;
    Fixture fx;
    const std::vector<int32_t> prompt = prompt_of(100, 7);
    const am::EngineOptions base{.max_seqs = 2,
                                 .max_context = 256,
                                 .max_chunk = 8,
                                 .decode_graphs = true,
                                 .autotune = false,
                                 .probe_min_h2d_s = 0.0,
                                 .probe_vram = false,
                                 .prefix_cache = true};
    am::EngineOptions tp = base;
    tp.devices = {0, 1};
    const std::vector<int32_t> single = run_once(*fx.model, base, greedy(prompt, 6));
    const std::vector<int32_t> two_gpu = run_once(*fx.model, tp, greedy(prompt, 6));
    CHECK(two_gpu == single);

    // A second shared-prefix request reuses the TP prefix cache and matches the 1-GPU continuation.
    am::Engine eng1 = must(am::Engine::create(*fx.model, am::nemochonk_loader(), base));
    am::Engine eng2 = must(am::Engine::create(*fx.model, am::nemochonk_loader(), tp));
    std::thread t1([&] { eng1.run(); });
    std::thread t2([&] { eng2.run(); });
    const Output a = collect(*eng1.submit(greedy(prompt, 4)));
    const Output b = collect(*eng2.submit(greedy(prompt, 4)));
    const Output a2 = collect(*eng1.submit(greedy(prompt, 4)));
    const Output b2 = collect(*eng2.submit(greedy(prompt, 4)));
    eng1.stop();
    eng2.stop();
    t1.join();
    t2.join();
    CHECK(a.tokens == b.tokens);
    CHECK(a2.tokens == b2.tokens);
    CHECK(b2.finish.cached_tokens == a2.finish.cached_tokens);
    CHECK(b2.finish.cached_tokens > 0);
}

TEST_CASE("NemoChonk engine: TP=2 replicated tiered KV matches VRAM baseline with graphs and prefix cache") {
    if (!have_two_gpus())
        return;
    run_tp2_replicated_tiered_kv_test(am::CommMode::Auto);
}

TEST_CASE("NemoChonk engine: TP=2 CommMode::Host with replicated tiered KV, graphs, and prefix cache") {
    if (!have_two_gpus())
        return;
    run_tp2_replicated_tiered_kv_test(am::CommMode::Host);
}
