// Engine on the tiny synthetic model: scheduling, stop conditions, cancellation, the channel under
// concurrent use, deterministic sampling, the memory plan and no device allocation in steady state.
#include "../gpu/gpu_test.h"
#include "../model/tiny_dflash.h"
#include "../model/tiny_model.h"
#include "../support/page_tables.h"
#include "../support/ram_budget.h"
#include "../support/text_view.h"
#include "base/cpu.h"
#include "base/host_memory.h"
#include "engine/engine.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"
#include "kernels/sampler.h"
#include "model/qwen4/qwen4.h"
#include "model/qwen4/qwen4_loader.h"
#include "runtime/kv_pool.h"
#include "runtime/moe.h"
#include "runtime/state_slots.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <doctest.h>
#include <fstream>
#include <map>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

using am::test::must;
using namespace std::chrono_literals;

namespace {

struct Output {
    std::vector<int32_t> tokens;
    am::Finish finish;
};

// Reads a channel to its finish event; fails the test if that takes longer than `limit`.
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

// Reads until at least `n` tokens arrived; returns them.
std::vector<int32_t> read_at_least(am::Channel& ch, size_t n) {
    std::vector<int32_t> got;
    const auto deadline = std::chrono::steady_clock::now() + 60s;
    while (got.size() < n) {
        am::Channel::Events ev = ch.read(100ms);
        got.insert(got.end(), ev.tokens.begin(), ev.tokens.end());
        REQUIRE_MESSAGE(!ev.finish, "the request finished early");
        REQUIRE(std::chrono::steady_clock::now() < deadline);
    }
    return got;
}

// An engine with its run() thread.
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

struct TinyFixture {
    am::test::TempDir dir;
    std::string path;
    std::optional<am::GgufModel> model;
    explicit TinyFixture(bool with_mtp = false, int index_top_k = 64) {
        am::gpu::set_device(0);
        must(am::kernels::init());
        path = am::test::write_forward_tiny_gguf(dir, 1, with_mtp, index_top_k);
        const std::vector<std::string> paths{path};
        model.emplace(must(am::GgufModel::open(paths)));
    }
    static TinyFixture& get(bool with_mtp = false, int index_top_k = 64) {
        static std::map<std::pair<bool, int>, TinyFixture> cache;
        const auto key = std::pair{with_mtp, index_top_k};
        auto it = cache.find(key);
        if (it == cache.end())
            it = cache.emplace(std::piecewise_construct, std::forward_as_tuple(key),
                               std::forward_as_tuple(with_mtp, index_top_k))
                     .first;
        return it->second;
    }
    am::Engine create(am::EngineOptions o, const am::ModelLoader& loader = am::qwen4_loader()) {
        o.probe_min_h2d_s = 0.0;
        o.probe_vram = false;
        return must(am::Engine::create(*model, loader, o));
    }
};

uint64_t cached_cache_floor(TinyFixture& fx, int max_seqs) {
    static std::map<int, uint64_t> cache;
    auto it = cache.find(max_seqs);
    if (it == cache.end())
        it = cache.emplace(max_seqs,
                           fx.create({.max_seqs = max_seqs, .decode_graphs = false}).memory_plan().cache_floor)
                 .first;
    return it->second;
}

size_t cached_floor_chunks(TinyFixture& fx, int max_seqs) {
    static std::map<int, size_t> cache;
    auto it = cache.find(max_seqs);
    if (it == cache.end()) {
        const size_t unit = must(am::gpu::list_devices())[0].vram_granularity;
        const uint64_t floor = cached_cache_floor(fx, max_seqs);
        const size_t chunks =
            fx.create({.max_seqs = max_seqs, .cache_bytes = floor, .decode_graphs = false})
                .memory_plan()
                .cache_mapped /
            unit;
        it = cache.emplace(max_seqs, chunks).first;
    }
    return it->second;
}

// The Qwen4 loader, remembering the rank 0 model it handed the engine (the engine owns it).
struct WatchingLoader final : am::ModelLoader {
    mutable const am::Qwen4* rank0 = nullptr;
    std::string_view arch() const override { return am::qwen4_loader().arch(); }
    am::Result<am::LoadedModel> load(const am::GgufModel& gguf, const am::LoadRequest& req) const override {
        AM_TRY(am::LoadedModel out, am::qwen4_loader().load(gguf, req));
        rank0 = static_cast<const am::Qwen4*>(out.ranks[0].get());
        return out;
    }
};

std::vector<int32_t> prompt_of(int n, int salt = 0) {
    std::vector<int32_t> p;
    for (int i = 0; i < n; ++i)
        p.push_back(int32_t((i * 7 + salt * 13 + 3) % am::test::kForwardTinyVocab));
    return p;
}

// "{1, 2, 3}", to paste a pinned token list from a failure message.
std::string token_list(const std::vector<int32_t>& t) {
    std::string out = "{";
    for (size_t i = 0; i < t.size(); ++i)
        out += (i ? ", " : "") + std::to_string(t[i]);
    return out + "}";
}

// Speculation counters pinned from the pre-Drafter engine (step 3): refactors must keep them identical.
void check_totals(const am::SpecTotals& got, const am::SpecTotals& want) {
    INFO("rounds ", got.rounds, ", plain ", got.plain, ", drafted ", got.drafted, ", accepted ", got.accepted);
    CHECK(got.rounds == want.rounds);
    CHECK(got.plain == want.plain);
    CHECK(got.drafted == want.drafted);
    CHECK(got.accepted == want.accepted);
}

am::Request greedy(std::vector<int32_t> prompt, int max_tokens, std::vector<int32_t> stops = {}) {
    return {.prompt = std::move(prompt),
            .sampling = {},
            .max_tokens = max_tokens,
            .images = {},
            .image_spans = {},
            .stop_tokens = std::move(stops)};
}

} // namespace

TEST_CASE("engine: a greedy request gives the tokens of a hand-written forward loop with the same chunking") {
    TinyFixture& fx = TinyFixture::get();
    constexpr int kChunk = 8, kPage = 64, kGen = 12;
    const std::vector<int32_t> prompt = prompt_of(21);

    // The reference: Qwen4::forward + sample_greedy, chunks of 8, then one token per step.
    std::vector<int32_t> expected;
    {
        am::Qwen4 q = must(am::Qwen4::load(*fx.model, 0));
        const am::Qwen4Config& c = q.config();
        am::ExpertStore store =
            must(am::ExpertStore::load(q.moe_layers(), am::detect_cpu(), am::test::default_ram_budget()));
        am::MoeExecutor moe =
            must(am::MoeExecutor::create(store, 0, kChunk, am::MoeExecutor::cache_floor_bytes(store)));
        am::KvPool kv = must(am::KvPool::create(0, c.kv_geometry(kPage), 1));
        am::StateSlots states = must(am::StateSlots::create(0, c.state_layout(), 1));
        must(q.reserve(
            {.max_tokens = kChunk, .max_seqs = 1, .max_context = kPage, .max_logit_rows = 1, .page_tokens = kPage}));
        const am::gpu::Stream stream = must(am::gpu::Stream::create(0));
        am::gpu::PinnedBuffer id = must(am::gpu::PinnedBuffer::create(sizeof(int32_t)));
        const am::ModelRuntime rt{.moe = &moe, .kv = std::span(&kv, 1), .states = &states};
        const int slot = states.allocate();
        const int32_t page_ids[1] = {kv.allocate()};
        const am::test::OneTable pages(page_ids);
        states.reset(slot, stream);

        std::vector<int32_t> tokens = prompt;
        const auto step = [&](int64_t start, int n, bool sample) {
            const am::SequenceView view = am::test::text_view(tokens);
            am::StepPlan plan;
            plan.tokens = std::span(tokens).subspan(size_t(start), size_t(n));
            plan.seqs = {{.state_slot = slot,
                          .first_token = 0,
                          .n_tokens = n,
                          .start_pos = start,
                          .kv_pages = pages,
                          .seq = &view}};
            const float* logits = must(q.forward(plan, rt, stream.get()));
            if (sample)
                am::kernels::sample_greedy(logits, 1, c.n_vocab, static_cast<int32_t*>(id.device_ptr()), stream.get());
            stream.sync();
            if (sample)
                tokens.push_back(*static_cast<int32_t*>(id.host()));
        };
        const int64_t n_prompt = int64_t(prompt.size());
        for (int64_t b = 0; b < n_prompt; b += kChunk)
            step(b, int(std::min<int64_t>(kChunk, n_prompt - b)), b + kChunk >= n_prompt);
        while (int(tokens.size()) < n_prompt + kGen)
            step(int64_t(tokens.size()) - 1, 1, true);
        expected.assign(tokens.begin() + n_prompt, tokens.end());
    }

    Running r(fx.create({.max_chunk = kChunk, .decode_graphs = false}));
    const Output out = collect(*r.submit(greedy(prompt, kGen)));
    CHECK(out.finish.reason == am::FinishReason::Length);
    CHECK(out.finish.prompt_tokens == 21);
    CHECK(out.finish.completion_tokens == kGen);
    CHECK(out.tokens == expected);
}

TEST_CASE("engine: max_tokens, stop tokens, rejected prompts and a full KV budget") {
    TinyFixture& fx = TinyFixture::get();
    Running r(fx.create({.max_seqs = 2, .max_context = 256, .max_chunk = 8, .decode_graphs = false}));
    const std::vector<int32_t> prompt = prompt_of(9, 1);

    // max_tokens and an empty stop set run to max_tokens; a stop token ends it without being pushed.
    {
        const Output five = collect(*r.submit(greedy(prompt, 5)));
        CHECK(five.finish.reason == am::FinishReason::Length);
        CHECK(five.tokens.size() == 5);
        CHECK(five.finish.completion_tokens == 5);

        const Output forty = collect(*r.submit(greedy(prompt, 40)));
        CHECK(forty.finish.reason == am::FinishReason::Length);
        REQUIRE(forty.tokens.size() == 40);
        CHECK(std::equal(five.tokens.begin(), five.tokens.end(), forty.tokens.begin()));

        // The stop token is the 11th token's value; the sequence stops at its first occurrence.
        const int32_t stop = forty.tokens[10];
        const size_t first = size_t(std::ranges::find(forty.tokens, stop) - forty.tokens.begin());
        const Output stopped = collect(*r.submit(greedy(prompt, 40, {stop, am::test::kForwardTinyVocab + 5})));
        CHECK(stopped.finish.reason == am::FinishReason::Stop);
        CHECK(stopped.tokens == std::vector<int32_t>(forty.tokens.begin(), forty.tokens.begin() + long(first)));
        CHECK(stopped.finish.completion_tokens == int(first) + 1);
    }

    // Invalid requests are finished with an error at once.
    {
        const auto check_error = [&](am::Request req, const char* what) {
            CAPTURE(what);
            const Output out = collect(*r.submit(std::move(req)), 1s);
            CHECK(out.finish.reason == am::FinishReason::Error);
            CHECK(out.tokens.empty());
            CHECK(!out.finish.error.empty());
            CHECK(out.finish.completion_tokens == 0);
        };
        check_error(greedy({}, 4), "empty prompt");
        check_error(greedy(prompt_of(257), 4), "prompt longer than the KV budget");
        check_error(greedy({1, 2, am::test::kForwardTinyVocab}, 4), "token outside the vocabulary");
        check_error(greedy(prompt, 0), "max_tokens 0");
        // The image/span boundary rejects a count mismatch before indexing either vector.
        const auto image_error = [&](am::Request req, const char* expected) {
            const Output out = collect(*r.submit(std::move(req)), 1s);
            CHECK(out.finish.reason == am::FinishReason::Error);
            CHECK(out.finish.error.find(expected) != std::string::npos);
        };
        am::Request missing_span = greedy(prompt, 1);
        missing_span.images.emplace_back();
        image_error(std::move(missing_span), "1 images but 0 image spans");
        am::Request extra_span = greedy(prompt, 1);
        extra_span.image_spans.push_back({.cells = {0}});
        image_error(std::move(extra_span), "0 images but 1 image spans");
        // Both non-empty: these are the cases the old empty()!=empty() check let through.
        am::Request two_images_one_span = greedy(prompt, 1);
        two_images_one_span.images.emplace_back();
        two_images_one_span.images.emplace_back();
        two_images_one_span.image_spans.push_back({.cells = {0}});
        image_error(std::move(two_images_one_span), "2 images but 1 image spans");
        am::Request one_image_two_spans = greedy(prompt, 1);
        one_image_two_spans.images.emplace_back();
        one_image_two_spans.image_spans.push_back({.cells = {0}});
        one_image_two_spans.image_spans.push_back({.cells = {1}});
        image_error(std::move(one_image_two_spans), "1 images but 2 image spans");
        // A prompt of exactly the KV budget is accepted: it samples one token, then the KV is full.
        const Output full = collect(*r.submit(greedy(prompt_of(256), 4)));
        CHECK(full.finish.reason == am::FinishReason::Length);
        CHECK(full.finish.completion_tokens == 1);
    }

    // A sequence that can't get a KV page finishes with length, and its pages are returned.
    {
        const Output out = collect(*r.submit(greedy(prompt_of(200), 1000)));
        CHECK(out.finish.reason == am::FinishReason::Length);
        // Positions 200..255 are fed, each producing the next token, plus the token sampled by the prefill.
        CHECK(out.finish.completion_tokens == 256 - 200 + 1);
        CHECK(out.tokens.size() == 57);
        // Every page is free again: a prompt of 250 tokens fits.
        const Output again = collect(*r.submit(greedy(prompt_of(250), 3)));
        CHECK(again.finish.reason == am::FinishReason::Length);
        CHECK(again.tokens.size() == 3);
    }
}

TEST_CASE("engine: cancellation mid-prefill and mid-decode returns the slot and the pages") {
    TinyFixture& fx = TinyFixture::get();
    {
        Running r(fx.create({.max_seqs = 2, .max_context = 4096, .max_chunk = 8, .decode_graphs = false}));
        auto decoding = r.submit(greedy(prompt_of(5), 100000));
        read_at_least(*decoding, 1);
        decoding->read(0ms); // drain
        // 2000 prompt tokens are 250 chunks, each followed by a decode step of the running sequence: three of its
        // tokens mean the prefill has started, and it is far from done.
        auto long_prefill = r.submit(greedy(prompt_of(2000), 4));
        read_at_least(*decoding, 3);
        long_prefill->cancel();
        const Output cancelled = collect(*long_prefill);
        CHECK(cancelled.finish.reason == am::FinishReason::Cancelled);
        CHECK(cancelled.finish.completion_tokens == 0);
        CHECK(cancelled.tokens.empty());
        decoding->cancel();
        CHECK(collect(*decoding).finish.reason == am::FinishReason::Cancelled);
        // Both slots and every page are free again.
        const Output after = collect(*r.submit(greedy(prompt_of(4090, 2), 2)));
        CHECK(after.finish.reason == am::FinishReason::Length);
        CHECK(after.tokens.size() == 2);
    }

    // With a cap of 1, a second request queues until the first is cancelled mid-decode.
    Running r(fx.create({.max_seqs = 1, .max_context = 2048, .max_chunk = 8, .decode_graphs = false}));
    auto a = r.submit(greedy(prompt_of(10), 100000));
    auto b = r.submit(greedy(prompt_of(12, 3), 6));
    const std::vector<int32_t> first = read_at_least(*a, 3);
    const am::Channel::Events queued = b->read(0ms);
    CHECK(queued.tokens.empty());
    CHECK(!queued.finish);
    a->cancel();
    const Output a_out = collect(*a);
    CHECK(a_out.finish.reason == am::FinishReason::Cancelled);
    CHECK(a_out.finish.completion_tokens == int(first.size() + a_out.tokens.size()));
    const Output b_out = collect(*b);
    CHECK(b_out.finish.reason == am::FinishReason::Length);
    CHECK(b_out.tokens.size() == 6);
}

TEST_CASE("engine: a prefill longer than one chunk alternates with decode steps of a running sequence") {
    TinyFixture& fx = TinyFixture::get();
    Running r(fx.create({.max_seqs = 2, .max_context = 4096, .max_chunk = 8, .decode_graphs = false}));
    auto decoding = r.submit(greedy(prompt_of(5), 100000));
    read_at_least(*decoding, 1);
    decoding->read(0ms); // drain

    constexpr int kChunks = 50;
    auto prefilling = r.submit(greedy(prompt_of(8 * kChunks, 4), 2));
    read_at_least(*prefilling, 1);
    // Each of the 50 chunks but the last is followed by a decode step of the running sequence.
    const am::Channel::Events during = decoding->read(0ms);
    CHECK(during.tokens.size() >= kChunks - 1);
    decoding->cancel();
    CHECK(collect(*decoding).finish.reason == am::FinishReason::Cancelled);
    CHECK(collect(*prefilling).finish.reason == am::FinishReason::Length);
}

TEST_CASE("engine: requests from many threads at once, more than the cap, all finish with their own counts") {
    TinyFixture& fx = TinyFixture::get();
    Running r(fx.create({.max_seqs = 3, .max_context = 4096, .max_chunk = 16, .decode_graphs = false}));
    constexpr int kThreads = 6, kPerThread = 2;
    std::vector<Output> outs(kThreads * kPerThread);
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            std::vector<std::shared_ptr<am::Channel>> chs;
            for (int k = 0; k < kPerThread; ++k) {
                const int i = t * kPerThread + k;
                chs.push_back(r.submit(greedy(prompt_of(5 + 3 * i, i), 3 + i)));
            }
            for (int k = 0; k < kPerThread; ++k)
                outs[size_t(t * kPerThread + k)] = collect(*chs[size_t(k)]);
        });
    }
    for (std::thread& th : threads)
        th.join();
    for (int i = 0; i < kThreads * kPerThread; ++i) {
        CAPTURE(i);
        CHECK(outs[size_t(i)].finish.reason == am::FinishReason::Length);
        CHECK(outs[size_t(i)].finish.prompt_tokens == 5 + 3 * i);
        CHECK(outs[size_t(i)].finish.completion_tokens == 3 + i);
        CHECK(outs[size_t(i)].tokens.size() == size_t(3 + i));
    }
}

TEST_CASE("engine: the same seed gives the same tokens") {
    TinyFixture& fx = TinyFixture::get();
    Running r(fx.create({.max_seqs = 2, .max_context = 1024, .max_chunk = 8, .decode_graphs = false}));
    const auto sampled = [&](uint64_t seed) {
        am::Request req = greedy(prompt_of(11, 5), 32);
        req.sampling = {.temperature = 1.5f, .top_p = 0.95f, .seed = seed};
        return collect(*r.submit(std::move(req))).tokens;
    };
    const std::vector<int32_t> a = sampled(1234);
    CHECK(a.size() == 32);
    CHECK(sampled(1234) == a);
    CHECK(sampled(99) != a);
}

TEST_CASE("engine: channel and queue under many submitters and random cancels") {
    TinyFixture& fx = TinyFixture::get();
    Running r(fx.create({.max_seqs = 4, .max_context = 4096, .max_chunk = 8, .decode_graphs = false}));
    constexpr int kThreads = 8, kPerThread = 12;
    std::atomic<int> finished{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            std::mt19937 rng(uint32_t(100 + t));
            std::vector<std::pair<std::shared_ptr<am::Channel>, am::Request>> mine;
            for (int k = 0; k < kPerThread; ++k) {
                am::Request req = greedy(prompt_of(1 + int(rng() % 60), t * kPerThread + k), 1 + int(rng() % 30));
                if (rng() % 3 == 0)
                    req.stop_tokens = {int32_t(rng() % am::test::kForwardTinyVocab)};
                auto ch = r.submit(req);
                if (rng() % 4 == 0) {
                    std::this_thread::sleep_for(std::chrono::microseconds(rng() % 3000));
                    ch->cancel();
                }
                mine.emplace_back(std::move(ch), std::move(req));
            }
            for (auto& [ch, req] : mine) {
                const Output out = collect(*ch);
                const am::Finish& f = out.finish;
                CHECK(f.prompt_tokens == int(req.prompt.size()));
                if (f.reason == am::FinishReason::Stop)
                    CHECK(int(out.tokens.size()) == f.completion_tokens - 1);
                else
                    CHECK(int(out.tokens.size()) == f.completion_tokens);
                if (f.reason == am::FinishReason::Length)
                    CHECK(f.completion_tokens == req.max_tokens);
                CHECK(f.completion_tokens <= req.max_tokens);
                CHECK(f.reason != am::FinishReason::Error);
                finished.fetch_add(1);
            }
        });
    }
    for (std::thread& th : threads)
        th.join();
    CHECK(finished.load() == kThreads * kPerThread);
}

TEST_CASE("engine: the memory plan adds up, fails below the cache floor, and steps allocate nothing") {
    TinyFixture& fx = TinyFixture::get();
    const uint64_t total = am::gpu::current_device_info().vram_total;
    am::MemoryPlan plan;
    {
        Running r(fx.create({}));
        plan = r.engine.memory_plan();
        CHECK(plan.max_seqs == 8);
        CHECK(plan.max_context == 4096); // tiny model's context_length (auto)
        // The context is in the budget; no CUDA context is below 64 MiB or above 1 GiB.
        CHECK(plan.context > (uint64_t(64) << 20));
        CHECK(plan.context < (uint64_t(1) << 30));
        CHECK(plan.budget == std::min(total, plan.context + plan.vram_allocatable));
        CHECK(plan.cache >= plan.cache_floor);
        CHECK(plan.kv + plan.states + plan.cache_mapped <= plan.elastic_pool);
        CHECK(int64_t(plan.context + plan.dense + plan.elastic_pool + plan.workspace + plan.graphs) + plan.unaccounted +
                  plan.left ==
              int64_t(plan.budget));
        CHECK(plan.left >= 0);

        // After create, nothing a step can do allocates or captures a graph: long and short prefills, a prefill-only
        // request, greedy and sampled decode, several sequences decoding at once (the warm-up launched every kernel).
        const size_t before = am::gpu::vram_free(0);
        const uint64_t captures_before = am::gpu::Graph::capture_count();
        const Output out = collect(*r.submit(greedy(prompt_of(3000), 300)));
        CHECK(out.finish.reason == am::FinishReason::Length);
        CHECK(out.tokens.size() == 300);
        CHECK(am::gpu::vram_free(0) == before);
        CHECK(collect(*r.submit(greedy(prompt_of(3), 1))).tokens.size() == 1);
        CHECK(am::gpu::vram_free(0) == before);
        am::Request sampled = greedy(prompt_of(7, 1), 40);
        sampled.sampling = {.temperature = 0.7f, .top_k = 5, .top_p = 0.9f, .min_p = 0.02f, .seed = 3};
        CHECK(collect(*r.submit(sampled)).tokens.size() == 40);
        CHECK(am::gpu::vram_free(0) == before);
        std::vector<std::shared_ptr<am::Channel>> many;
        for (int i = 0; i < 8; ++i) {
            am::Request req = greedy(prompt_of(5 + i, i), 30);
            if (i % 2 == 1)
                req.sampling = {.temperature = 1.0f, .top_p = 0.95f, .seed = uint64_t(i)};
            many.push_back(r.submit(std::move(req)));
        }
        for (const auto& ch : many)
            CHECK(collect(*ch).tokens.size() == 30);
        CHECK(am::gpu::vram_free(0) == before);
        CHECK(am::gpu::Graph::capture_count() == captures_before);
    }

    // A binding --keep-free-vram-mib keeps that much free with the engine up: the context counts in the budget.
    {
        const uint64_t keep_free = total - (plan.context + plan.vram_allocatable) + (uint64_t(512) << 20);
        Running r(fx.create({.keep_free_vram_bytes = keep_free}));
        const am::MemoryPlan& p = r.engine.memory_plan();
        CHECK(p.budget == total - keep_free);
        // Free now = free at startup + the context - (budget - left): what the budget left, plus what other
        // processes don't use of the reserve.
        const int64_t other = int64_t(total) - int64_t(p.vram_free) - int64_t(p.context);
        CHECK(int64_t(am::gpu::vram_free(0)) == int64_t(keep_free) + p.left - other);
    }

    // --debug cache-mib sets the expert cache; below its floor it fails. (The tiny model's experts all fit in any
    // budget, so the upper bound is not reachable here.)
    {
        const uint64_t floor = plan.cache_floor;
        Running r(fx.create({.cache_bytes = floor, .decode_graphs = false}));
        CHECK(r.engine.memory_plan().cache == floor);
        const auto e =
            am::Engine::create(*fx.model, am::qwen4_loader(), {.cache_bytes = floor - 1, .decode_graphs = false});
        REQUIRE(!e);
        CHECK(e.error().message.find("--debug cache-mib") != std::string::npos);
    }

    // A reserve that leaves less than the fixed regions plus the minimum elastic pool fails, naming the reserve. The
    // driver keeps a destroyed graph's memory, which moves a later engine's free-VRAM baseline, so this exact
    // boundary is measured and probed without graphs.
    const am::MemoryPlan eager = fx.create({.decode_graphs = false}).memory_plan();
    const int64_t fixed = int64_t(eager.budget) - eager.left - int64_t(eager.elastic_pool);
    const uint64_t short_budget = uint64_t(fixed) + plan.cache_floor - (uint64_t(1) << 20);
    for (const uint64_t keep_free : {total - short_budget, total - (uint64_t(1) << 20), total}) {
        CAPTURE(keep_free);
        const auto r = am::Engine::create(*fx.model, am::qwen4_loader(), {.keep_free_vram_bytes = keep_free, .decode_graphs = false});
        REQUIRE(!r);
        CHECK(r.error().message.find("--keep-free-vram-mib") != std::string::npos);
    }
}

TEST_CASE("engine: elastic grow at admission, shrink at idle, graph replay across cycles, and --max-context") {
    TinyFixture& fx = TinyFixture::get();

    SUBCASE("--max-context validation at startup") {
        // Too small (< one page of 64 tokens).
        const auto small =
            am::Engine::create(*fx.model, am::qwen4_loader(), {.max_context = 32, .decode_graphs = false});
        REQUIRE(!small);
        CHECK(small.error().message.find("--max-context") != std::string::npos);

        // Larger than model context_length (4096).
        const auto big =
            am::Engine::create(*fx.model, am::qwen4_loader(), {.max_context = 8192, .decode_graphs = false});
        REQUIRE(!big);
        CHECK(big.error().message.find("--max-context") != std::string::npos);

        // Valid explicit cap (rounded down to whole pages).
        const am::Engine e = fx.create({.max_context = 512, .decode_graphs = false});
        CHECK(e.memory_plan().max_context == 512);
    }

    SUBCASE("concurrent prompts whose combined pages exceed max_context defer admission and both finish normally") {
        // max_context = 256 (4 pages); two 200-token prompts each need 4 pages (combined 8 > 4), so the second must
        // wait in the queue until the first finishes and releases its pages.
        Running r(fx.create(
            {.max_seqs = 2, .max_context = 256, .kv_step_tokens = 128, .max_chunk = 32, .decode_graphs = false}));
        auto a = r.submit(greedy(prompt_of(200, 10), 16));
        auto b = r.submit(greedy(prompt_of(200, 20), 16));
        const Output out_a = collect(*a);
        const Output out_b = collect(*b);
        CHECK(out_a.finish.reason == am::FinishReason::Length);
        CHECK(out_a.finish.completion_tokens == 16);
        CHECK(out_a.tokens.size() == 16);
        CHECK(out_b.finish.reason == am::FinishReason::Length);
        CHECK(out_b.finish.completion_tokens == 16);
        CHECK(out_b.tokens.size() == 16);
    }

    SUBCASE("grow at admission, shrink at idle, bit-identical graph replay across multiple cycles") {
        const auto wait_idle_shrink = [](const am::Engine& eng, int want_pages, int want_slots) {
            const auto deadline = std::chrono::steady_clock::now() + 10s;
            while (std::chrono::steady_clock::now() < deadline) {
                const am::ElasticSnapshot s = eng.elastic_snapshot();
                if (s.kv_pages == want_pages && s.state_slots == want_slots)
                    return true;
                std::this_thread::sleep_for(5ms);
            }
            return false;
        };

        const auto run_cycles = [&](bool graphs) {
            // kv_step_tokens = 128 -> initial 2 pages (128 tokens), 1 state slot; grows on longer prompts / batches.
            // Without the prefix cache, which keeps pages and slots over idle (its own test below).
            Running r(fx.create({.max_seqs = 4,
                                 .max_context = 2048,
                                 .kv_step_tokens = 128,
                                 .max_chunk = 32,
                                 .decode_graphs = graphs,
                                 .prefix_cache = false}));
            const uint64_t captures_after = am::gpu::Graph::capture_count();
            const am::ElasticSnapshot init = r.engine.elastic_snapshot();
            CHECK(init.kv_pages == 2);
            CHECK(init.state_slots == 1);

            std::vector<Output> outs;
            for (int cycle = 0; cycle < 3; ++cycle) {
                // Submit 3 concurrent requests whose combined prompts (> 500 tokens) force KV and StateSlots growth.
                auto a = r.submit(greedy(prompt_of(220, cycle * 3 + 0), 20));
                auto b = r.submit(greedy(prompt_of(180, cycle * 3 + 1), 15));
                auto c = r.submit(greedy(prompt_of(140, cycle * 3 + 2), 25));

                // Poll briefly during execution or check outputs; all 3 finish cleanly.
                outs.push_back(collect(*a));
                outs.push_back(collect(*b));
                outs.push_back(collect(*c));

                // Once idle, KV shrinks back to initial 2 pages and StateSlots back to 1 slot.
                CHECK(wait_idle_shrink(r.engine, 2, 1));
                const am::ElasticSnapshot after = r.engine.elastic_snapshot();
                CHECK(after.cache_bytes == init.cache_bytes);
                CHECK(after.free_chunks == init.free_chunks);
            }
            // Also verify a single request that crosses the initial 128-token KV boundary during decode grows KV.
            outs.push_back(collect(*r.submit(greedy(prompt_of(120, 99), 20))));
            CHECK(wait_idle_shrink(r.engine, 2, 1));
            CHECK(am::gpu::Graph::capture_count() == captures_after);
            return outs;
        };

        const std::vector<Output> eager = run_cycles(/*graphs=*/false);
        const std::vector<Output> graphed = run_cycles(/*graphs=*/true);
        REQUIRE(eager.size() == graphed.size());
        for (size_t i = 0; i < eager.size(); ++i) {
            CAPTURE(i);
            CHECK(graphed[i].finish.reason == eager[i].finish.reason);
            CHECK(graphed[i].tokens == eager[i].tokens);
        }
    }
}

TEST_CASE("engine: graph decode is bit-identical to eager across changing batches, pages, and indexer cutoff") {
    TinyFixture& fx = TinyFixture::get();
    // Prompts cross KV page boundaries (64) and the tiny model's QSA indexer cutoff (n_sel_max = 19), while
    // staggered max_tokens vary the active decode batch size as sequences join and finish.
    const auto run = [&](bool graphs) {
        Running r(fx.create({.decode_graphs = graphs}));
        const uint64_t captures_after = am::gpu::Graph::capture_count();
        std::vector<std::shared_ptr<am::Channel>> chs;
        chs.push_back(r.submit(greedy(prompt_of(12, 0), 80)));  // crosses page 0 -> 1 and indexer cutoff
        chs.push_back(r.submit(greedy(prompt_of(60, 1), 24)));  // crosses page 0 -> 1, finishes early
        chs.push_back(r.submit(greedy(prompt_of(5, 2), 45)));   // medium length
        chs.push_back(r.submit(greedy(prompt_of(125, 3), 16))); // crosses page 1 -> 2, finishes earliest
        std::vector<Output> outs;
        for (const auto& ch : chs)
            outs.push_back(collect(*ch));
        CHECK(am::gpu::Graph::capture_count() == captures_after);
        return outs;
    };

    const std::vector<Output> eager = run(/*graphs=*/false);
    const std::vector<Output> graphed = run(/*graphs=*/true);
    REQUIRE(eager.size() == graphed.size());
    for (size_t i = 0; i < eager.size(); ++i) {
        CAPTURE(i);
        CHECK(graphed[i].finish.reason == eager[i].finish.reason);
        CHECK(graphed[i].tokens == eager[i].tokens);
    }
}

TEST_CASE("engine: elastic prefill borrow returns 100% of chunks before decode and keeps graphs valid") {
    TinyFixture& fx = TinyFixture::get();
    const auto run_case = [&](bool graphs) {
        Running r(fx.create({.max_seqs = 2,
                             .max_context = 2048,
                             .max_chunk = 1024,
                             .concurrent_max_chunk = 128,
                             .decode_graphs = graphs}));
        const uint64_t captures_after = am::gpu::Graph::capture_count();
        const am::ElasticSnapshot init = r.engine.elastic_snapshot();
        CHECK(init.mapped_prefill_bytes == 0);

        // Solo 600-token prompt (> kDefaultStreamCutoff = 512): borrows elastic prefill workspace + streaming double
        // buffer, runs streamed prefill, returns 100% of prefill chunks before decode step 1, then replays decode
        // graph.
        const Output solo = collect(*r.submit(greedy(prompt_of(600, 7), 24)));
        CHECK(solo.finish.reason == am::FinishReason::Length);
        CHECK(solo.tokens.size() == 24);

        // Wait for idle shrink and verify 0 mapped prefill bytes and full cache reclamation.
        const auto deadline = std::chrono::steady_clock::now() + 10s;
        while (std::chrono::steady_clock::now() < deadline) {
            const am::ElasticSnapshot s = r.engine.elastic_snapshot();
            if (s.mapped_prefill_bytes == 0 && s.free_chunks == init.free_chunks && s.cache_bytes == init.cache_bytes)
                break;
            std::this_thread::sleep_for(5ms);
        }
        const am::ElasticSnapshot after = r.engine.elastic_snapshot();
        CHECK(after.mapped_prefill_bytes == 0);
        CHECK(after.cache_bytes == init.cache_bytes);
        CHECK(after.free_chunks == init.free_chunks);
        CHECK(am::gpu::Graph::capture_count() == captures_after);
        return solo;
    };

    const Output eager = run_case(/*graphs=*/false);
    const Output graphed = run_case(/*graphs=*/true);
    CHECK(graphed.tokens == eager.tokens);
}

TEST_CASE("qwen4: a prefetched prefill chunk gives the logits of its own PLE read") {
    TinyFixture& fx = TinyFixture::get();
    constexpr int kChunk = 16, kPage = 64;
    const std::vector<int32_t> prompt = prompt_of(2 * kChunk, 5);
    const std::vector<int32_t> other = prompt_of(1, 9);

    am::Qwen4 q = must(am::Qwen4::load(*fx.model, 0));
    const am::Qwen4Config& c = q.config();
    am::ExpertStore store =
        must(am::ExpertStore::load(q.moe_layers(), am::detect_cpu(), am::test::default_ram_budget()));
    am::MoeExecutor moe = must(am::MoeExecutor::create(store, 0, kChunk, am::MoeExecutor::cache_floor_bytes(store)));
    am::KvPool kv = must(am::KvPool::create(0, c.kv_geometry(kPage), 2));
    am::StateSlots states = must(am::StateSlots::create(0, c.state_layout(), 2));
    must(q.reserve({.max_tokens = kChunk,
                    .max_seqs = 1,
                    .max_context = kPage,
                    .max_logit_rows = kChunk,
                    .page_tokens = kPage}));
    const am::gpu::Stream stream = must(am::gpu::Stream::create(0));
    const int32_t pages[2] = {kv.allocate(), kv.allocate()};
    am::SequenceView view = am::test::text_view(prompt);
    view.id = 1;
    am::SequenceView other_view = am::test::text_view(other);
    other_view.id = 2;
    uint64_t seq = 0;

    // One step the way the engine drives it: await, a doorbell sequence when `async`, enqueue, await, the hint.
    const auto step = [&](const am::SequenceView& v, int slot, int page, int64_t start, int n, bool async,
                          const am::StepLookahead* next) {
        const am::test::OneTable step_pages{std::span(pages).subspan(size_t(page), 1)};
        am::StepPlan plan;
        plan.tokens = v.tokens.subspan(size_t(start), size_t(n));
        plan.seqs = {{.state_slot = slot,
                      .first_token = 0,
                      .n_tokens = n,
                      .start_pos = start,
                      .kv_pages = step_pages,
                      .seq = &v}};
        plan.all_logits = true;
        const am::ModelRuntime rt{.moe = &moe, .kv = std::span(&kv, 1), .states = &states, .step_seq = async ? ++seq : 0};
        must(q.await_io(10s));
        const am::StepShape shape = must(q.prepare(plan, rt));
        const float* logits = must(q.enqueue(shape, rt, stream.get()));
        q.fence_staging(stream.get());
        must(q.await_io(10s));
        if (next != nullptr)
            q.prefetch(*next);
        std::vector<float> out(size_t(n) * size_t(c.n_vocab));
        am::gpu::copy_async(out.data(), logits, out.size() * sizeof(float), stream);
        stream.sync();
        return std::pair{out, shape.staging_set};
    };
    // Two chunks of `view`, optionally with a decode step of another sequence in between; returns chunk 2's logits.
    const auto run = [&](bool async, const am::StepLookahead* next, bool interleave, int want_set) {
        states.reset(0, stream);
        states.reset(1, stream);
        (void)step(view, 0, 0, 0, kChunk, async, next);
        if (interleave)
            CHECK(step(other_view, 1, 1, 0, 1, async, nullptr).second == 0);
        const auto [logits, set] = step(view, 0, 0, kChunk, kChunk, async, nullptr);
        CHECK(set == want_set);
        return logits;
    };

    const std::vector<float> ref = run(/*async=*/false, nullptr, false, 0);
    const am::StepLookahead chunk2{.seq = &view, .first_cell = kChunk, .n_tokens = kChunk};
    const am::StepLookahead wrong_n{.seq = &view, .first_cell = kChunk, .n_tokens = kChunk - 1};
    const am::StepLookahead wrong_seq{.seq = &other_view, .first_cell = 0, .n_tokens = 1};

    SUBCASE("async reads, no read-ahead") {
        CHECK(run(/*async=*/true, nullptr, false, 0) == ref);
        CHECK(q.lookahead_hits() == 0);
    }
    SUBCASE("the read-ahead serves the next chunk") {
        CHECK(run(/*async=*/true, &chunk2, false, 1) == ref);
        CHECK(q.lookahead_hits() == 1);
    }
    SUBCASE("a decode step in between keeps the read-ahead") {
        CHECK(run(/*async=*/true, &chunk2, true, 1) == ref);
        CHECK(q.lookahead_hits() == 1);
    }
    SUBCASE("blocking steps consume a read-ahead too") {
        CHECK(run(/*async=*/false, &chunk2, false, 1) == ref);
        CHECK(q.lookahead_hits() == 1);
    }
    SUBCASE("a read-ahead of another chunk is not used") {
        CHECK(run(/*async=*/true, &wrong_n, false, 0) == ref);
        CHECK(run(/*async=*/true, &wrong_seq, false, 0) == ref);
        CHECK(q.lookahead_hits() == 0);
    }
}

TEST_CASE("engine: multi-chunk prefill with PLE read-ahead matches single-chunk and eager decode") {
    TinyFixture& fx = TinyFixture::get();
    // Prompt of 95 tokens:
    // - single-chunk engine (max_chunk = 128) runs 1 prefill chunk (no read-ahead)
    // - multi-chunk engine (max_chunk = 16) runs 6 prefill chunks (exercises ping-pong ple_ahead_buf[0/1])
    //   both with decode_graphs = true (in-graph PLE doorbell wait) and decode_graphs = false.
    const std::vector<int32_t> prompt = prompt_of(95, 11);
    const std::vector<int32_t> second = prompt_of(45, 29);

    // Every chunk after the first must come from the read-ahead its predecessor started: a missed one only costs a
    // synchronous read, so the tokens alone cannot tell.
    const auto run_single = [&](const std::vector<int32_t>& p, int max_chunk, bool graphs) {
        const WatchingLoader loader;
        Running r(fx.create({.max_seqs = 2, .max_context = 512, .max_chunk = max_chunk, .decode_graphs = graphs},
                            loader));
        const Output out = collect(*r.submit(greedy(p, 20)));
        CHECK(out.finish.reason == am::FinishReason::Length);
        CHECK(out.tokens.size() == 20);
        const int n_chunks = (int(p.size()) + max_chunk - 1) / max_chunk;
        CHECK(loader.rank0->lookahead_hits() == uint64_t(n_chunks - 1));
        return out.tokens;
    };

    const auto ref_single_chunk = run_single(prompt, /*max_chunk=*/128, /*graphs=*/false);
    const auto multi_chunk_eager = run_single(prompt, /*max_chunk=*/16, /*graphs=*/false);
    const auto multi_chunk_graph = run_single(prompt, /*max_chunk=*/16, /*graphs=*/true);
    CHECK(multi_chunk_eager == ref_single_chunk);
    CHECK(multi_chunk_graph == ref_single_chunk);

    // Concurrent multi-chunk prefill interleaved with decode steps: read-ahead must survive decode interleaving
    // and produce bit-identical tokens to eager.
    const auto run_concurrent = [&](bool graphs) {
        const WatchingLoader loader;
        Running r(fx.create(
            {.max_seqs = 2, .max_context = 512, .max_chunk = 16, .concurrent_max_chunk = 16, .decode_graphs = graphs},
            loader));
        auto a = r.submit(greedy(prompt, 16));
        auto b = r.submit(greedy(second, 16));
        auto out = std::pair{collect(*a).tokens, collect(*b).tokens};
        // 6 + 3 chunks; a decode step between two chunks keeps the read-ahead.
        CHECK(loader.rank0->lookahead_hits() >= 6);
        return out;
    };
    const auto [ea, eb] = run_concurrent(/*graphs=*/false);
    const auto [ga, gb] = run_concurrent(/*graphs=*/true);
    CHECK(ga == ea);
    CHECK(gb == eb);
    CHECK(ga == std::vector<int32_t>(ref_single_chunk.begin(), ref_single_chunk.begin() + 16));
}

TEST_CASE("engine: plain and CPU-split decode graphs switch without re-capture") {
    TinyFixture& fx = TinyFixture::get();
    const std::vector<int32_t> prompt = prompt_of(32, 19);
    // Cache at the floor so the fit test creates the CPU pool on this otherwise fully resident
    // tiny model; uncapped it would (correctly) create none and there would be no split arm to switch to.
    const uint64_t floor = cached_cache_floor(fx, 2);

    Running r(fx.create(
        {.max_seqs = 2, .max_context = 256, .cache_bytes = floor, .decode_graphs = true, .decode_fetch_share = -1.0f}));
    const uint64_t captures_after_init = am::gpu::Graph::capture_count();

    // Plain arm.
    const Output plain_out = collect(*r.submit(greedy(prompt, 16)));
    CHECK(plain_out.finish.reason == am::FinishReason::Length);
    CHECK(plain_out.tokens.size() == 16);

    // Switch to CPU-split arm (share 0.0 -> all misses on CPU, then 0.25) with zero graph re-captures.
    r.engine.set_decode_share(0.0f);
    const Output cpu_only_out = collect(*r.submit(greedy(prompt, 16)));
    CHECK(cpu_only_out.finish.reason == am::FinishReason::Length);
    CHECK(cpu_only_out.tokens.size() == 16);

    r.engine.set_decode_share(0.25f);
    const Output split_out = collect(*r.submit(greedy(prompt, 16)));
    CHECK(split_out.finish.reason == am::FinishReason::Length);
    CHECK(split_out.tokens.size() == 16);

    r.engine.set_decode_share(std::nullopt);
    const Output plain_again = collect(*r.submit(greedy(prompt, 16)));
    CHECK(plain_again.tokens == plain_out.tokens);
    CHECK(am::gpu::Graph::capture_count() == captures_after_init);
}

TEST_CASE("engine: auto-tuner explores decode share without graph re-capture") {
    TinyFixture& fx = TinyFixture::get();
    const std::vector<int32_t> prompt = prompt_of(32, 23);

    // Cache at the floor so a CPU pool exists for the probe/tuner (fit test); uncapped tiny is
    // fully resident and would have no pool to tune.
    const uint64_t floor = cached_cache_floor(fx, 2);
    // Run 40 decode steps so ShareTuner executes multiple 8-step blocks and switches arms cleanly.
    Running r(
        fx.create({.max_seqs = 2, .max_context = 256, .cache_bytes = floor, .decode_graphs = true, .autotune = true}));
    const uint64_t captures_after_init = am::gpu::Graph::capture_count();

    const Output out = collect(*r.submit(greedy(prompt, 40)));
    CHECK(out.finish.reason == am::FinishReason::Length);
    CHECK(out.tokens.size() == 40);
    CHECK(am::gpu::Graph::capture_count() == captures_after_init);
}

TEST_CASE("engine: a fully resident model creates no CPU pool or split graphs") {
    TinyFixture& fx = TinyFixture::get();
    const uint64_t floor = cached_cache_floor(fx, 2);
    const std::vector<int32_t> prompt = prompt_of(32, 24);

    // Uncapped tiny model: the whole store fits at the target context, so no pool is created and only the
    // plain graph arm is captured (in warm-up and again for the permanent executors).
    const uint64_t before_uncapped = am::gpu::Graph::capture_count();
    const Output plain_out = [&] {
        Running r(fx.create({.max_seqs = 2, .max_context = 256, .decode_graphs = true, .autotune = false}));
        return collect(*r.submit(greedy(prompt, 8)));
    }();
    const uint64_t uncapped_dCaptures = am::gpu::Graph::capture_count() - before_uncapped;
    CHECK(plain_out.finish.reason == am::FinishReason::Length);

    // The same model capped at the cache floor does not fit, so a pool is created and the split arm is
    // captured as well: strictly more captures, and the plain-plan tokens are unchanged.
    const uint64_t before_capped = am::gpu::Graph::capture_count();
    const Output capped_out = [&] {
        Running r(fx.create(
            {.max_seqs = 2, .max_context = 256, .cache_bytes = floor, .decode_graphs = true, .autotune = false}));
        return collect(*r.submit(greedy(prompt, 8)));
    }();
    const uint64_t capped_dCaptures = am::gpu::Graph::capture_count() - before_capped;
    CHECK(capped_out.finish.reason == am::FinishReason::Length);
    CHECK(capped_dCaptures > uncapped_dCaptures);
    CHECK(capped_out.tokens == plain_out.tokens);
}

// Prefix cache.
namespace {

// Two engines that differ only in the prefix cache, fed the same requests.
struct CacheAB {
    Running on;
    Running off;
    CacheAB(TinyFixture& fx, am::EngineOptions o) : on(fx.create(with(o, true))), off(fx.create(with(o, false))) {}
    static am::EngineOptions with(am::EngineOptions o, bool cache) {
        o.prefix_cache = cache;
        return o;
    }
    // Runs `req` on both; the greedy tokens must agree. Returns the cache-on output.
    Output run(const am::Request& req) {
        const Output a = collect(*on.submit(req));
        const Output b = collect(*off.submit(req));
        CHECK(b.finish.cached_tokens == 0);
        CHECK(a.finish.reason == b.finish.reason);
        CHECK(a.finish.prompt_tokens == b.finish.prompt_tokens);
        CHECK(a.tokens == b.tokens);
        return a;
    }
};

std::vector<int32_t> concat(std::vector<int32_t> a, const std::vector<int32_t>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

int floor64(int64_t n) {
    return int(n / 64 * 64);
}

// Waits until the engine's idle snapshot satisfies `pred`.
template <class Pred>
am::ElasticSnapshot wait_snapshot(const am::Engine& e, Pred&& pred) {
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    am::ElasticSnapshot s = e.elastic_snapshot();
    while (!pred(s) && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(5ms);
        s = e.elastic_snapshot();
    }
    return s;
}

} // namespace

TEST_CASE("engine prefix cache: the same prompt twice resumes from its turn edge and gives the same tokens") {
    TinyFixture& fx = TinyFixture::get();
    // One-page chunks on both engines: a hit at a page boundary keeps the cache-off step schedule.
    CacheAB ab(fx, {.max_seqs = 2, .max_context = 1024, .max_chunk = 64});
    const uint64_t captures = am::gpu::Graph::capture_count();
    const std::vector<int32_t> prompt = prompt_of(200, 3);
    const Output first = ab.run(greedy(prompt, 20));
    CHECK(first.finish.cached_tokens == 0);
    const Output second = ab.run(greedy(prompt, 20));
    CHECK(second.finish.cached_tokens == floor64(200 - 16));
    CHECK(second.tokens == first.tokens);
    // Shorter than the margin plus a page: no tip, no hit.
    ab.run(greedy(prompt_of(79, 4), 5));
    CHECK(ab.run(greedy(prompt_of(79, 4), 5)).finish.cached_tokens == 0);
    CHECK(am::gpu::Graph::capture_count() == captures);
}

TEST_CASE("engine prefix cache: a multi-turn agent-like script gives the cache-off tokens, resuming each turn") {
    TinyFixture& fx = TinyFixture::get();
    for (const int max_chunk : {64, 16384}) {
        CAPTURE(max_chunk);
        CacheAB ab(fx, {.max_seqs = 2, .max_context = 4096, .max_chunk = max_chunk});
        const uint64_t captures = am::gpu::Graph::capture_count();
        std::vector<int32_t> history = prompt_of(150, 7);
        int64_t tip = 0;
        for (int turn = 0; turn < 6; ++turn) {
            CAPTURE(turn);
            const am::Request req = greedy(history, 40);
            const Output out = max_chunk == 64 ? ab.run(req) : collect(*ab.on.submit(req));
            // Each turn resumes from the previous turn's tip (its turn edge), which its prompt extends.
            CHECK(out.finish.cached_tokens == tip);
            tip = floor64(int64_t(history.size()) - 16);
            // The next prompt keeps the reply on even turns and drops it on odd ones, then adds new tokens.
            if (turn % 2 == 0)
                history = concat(history, out.tokens);
            history = concat(history, prompt_of(50 + 13 * turn, 8 + turn));
        }
        // One tip per conversation in VRAM; the older ones were discarded (fewer than 8192 tokens apart).
        const am::ElasticSnapshot s =
            wait_snapshot(ab.on.engine, [](const am::ElasticSnapshot& e) { return e.mapped_prefill_bytes == 0; });
        CHECK(s.cached_snapshots == 1);
        CHECK(s.ram_snapshots == 0);
        CHECK(am::gpu::Graph::capture_count() == captures);
    }
}

TEST_CASE("engine prefix cache: rewinds and branches resume from the older snapshots kept in RAM") {
    TinyFixture& fx = TinyFixture::get();
    // Older snapshots 512 tokens apart (8192 on the real model): turns end at 300, 600, 900, 1200 tokens, so the tips
    // are at 256, 576, 832 and 1152. 256 is discarded (< 512 past the start), 576 kept in RAM, 832 discarded (256 past
    // 576), 1152 is the VRAM tip.
    CacheAB ab(fx,
               {.max_seqs = 2,
                .max_context = 2048,
                .max_chunk = 64,
                .decode_graphs = false,
                .older_snapshot_spacing = 512});
    const std::vector<int32_t> convo = prompt_of(1200, 21);
    const auto head = [&](int n) { return std::vector<int32_t>(convo.begin(), convo.begin() + n); };
    int64_t tip = 0;
    for (const int n : {300, 600, 900, 1200}) {
        CAPTURE(n);
        CHECK(ab.run(greedy(head(n), 8)).finish.cached_tokens == tip);
        tip = floor64(n - 16);
    }
    am::ElasticSnapshot s =
        wait_snapshot(ab.on.engine, [](const am::ElasticSnapshot& e) { return e.ram_snapshots == 1; });
    CHECK(s.cached_snapshots == 1);
    CHECK(s.ram_snapshots == 1);
    CHECK(s.ram_pages == 0); // the tip at 1152 still needs [0, 576) in VRAM
    CHECK(s.ram_pinned_bytes > 0);

    // A rewind to 1000 tokens, then other tokens: the older snapshot at 576, from RAM.
    CHECK(ab.run(greedy(concat(head(1000), prompt_of(30, 22)), 8)).finish.cached_tokens == 576);
    // A branch at 700 tokens: 576 again; at 500: nothing kept before it (256 was discarded).
    CHECK(ab.run(greedy(concat(head(700), prompt_of(30, 23)), 8)).finish.cached_tokens == 576);
    CHECK(ab.run(greedy(concat(head(500), prompt_of(30, 24)), 8)).finish.cached_tokens == 0);
    // The conversation itself still resumes from its tip.
    CHECK(ab.run(greedy(concat(convo, prompt_of(40, 25)), 8)).finish.cached_tokens == 1152);
}

namespace {

// A tiny-model engine whose elastic pool is the expert cache floor, 2 state slots and `kv_chunks` chunks for KV, so
// max_context comes from VRAM and every growth has to make room.
am::EngineOptions tight_pool(TinyFixture& fx, int kv_chunks) {
    const size_t unit = must(am::gpu::list_devices())[0].vram_granularity;
    const size_t floor_chunks = cached_floor_chunks(fx, 2);
    return {.max_seqs = 2,
            .kv_step_tokens = 64,
            .max_chunk = 64,
            .max_pool_bytes = uint64_t(floor_chunks + 1 + size_t(kv_chunks)) * unit};
}

} // namespace

TEST_CASE("engine prefix cache: tips move to RAM under pressure, and a warm cache still takes a max_context prompt") {
    TinyFixture& fx = TinyFixture::get();
    const am::EngineOptions o = tight_pool(fx, 1);
    CacheAB ab(fx, o);
    const int max_context = ab.on.engine.memory_plan().max_context;
    CHECK(max_context == ab.off.engine.memory_plan().max_context);
    REQUIRE(max_context < 4096); // from VRAM, not the model
    REQUIRE(max_context >= 1024);
    const uint64_t captures = am::gpu::Graph::capture_count();

    // Conversations of max_context / 2 tokens: each new one needs the pages the previous tips hold, so they go to RAM.
    const int n = max_context / 2;
    for (int i = 0; i < 3; ++i) {
        CAPTURE(i);
        CHECK(ab.run(greedy(prompt_of(n, 30 + i), 8)).finish.cached_tokens == 0);
    }
    am::ElasticSnapshot s =
        wait_snapshot(ab.on.engine, [](const am::ElasticSnapshot& e) { return e.mapped_prefill_bytes == 0; });
    CHECK(s.ram_snapshots >= 1);
    CHECK(s.ram_pages > 0);

    // Run sequentially on the same warmed CacheAB to avoid re-creating the engines and re-running the 3-conversation
    // warmup three times.
    // 1. A tip pushed to RAM resumes from RAM.
    {
        const Output hit = ab.run(greedy(concat(prompt_of(n, 30), prompt_of(20, 40)), 8));
        CHECK(hit.finish.cached_tokens == floor64(n - 16));
    }
    // 2. A prompt of max_context fits.
    {
        const Output full = ab.run(greedy(prompt_of(max_context, 41), 4));
        CHECK(full.finish.reason == am::FinishReason::Length);
        CHECK(full.finish.completion_tokens == 1); // the context is full after the first token
    }
    // 3. A sequence decodes to max_context.
    {
        const int prompt = max_context - 150;
        const Output out = ab.run(greedy(prompt_of(prompt, 42), 100000));
        CHECK(out.finish.reason == am::FinishReason::Length);
        CHECK(out.finish.completion_tokens == max_context - prompt + 1);
    }
    CHECK(am::gpu::Graph::capture_count() == captures);
}

TEST_CASE("engine: prefill steps down cleanly when durable KV/state growth exhausts free chunks at cache floor") {
    TinyFixture& fx = TinyFixture::get();
    const size_t unit = must(am::gpu::list_devices())[0].vram_granularity;
    const uint64_t floor = cached_cache_floor(fx, 8);
    const size_t floor_chunks = cached_floor_chunks(fx, 8);
    am::EngineOptions tp = tight_pool(fx, 1);
    tp.decode_graphs = false;
    const int one_kv_chunk_ctx = fx.create(tp).memory_plan().max_context;
    REQUIRE(one_kv_chunk_ctx >= 2048);

    // Measure the exact elastic chunk count needed for a 128-token prefill workspace (no hardcoded constants).
    am::EngineOptions pf_probe;
    pf_probe.max_seqs = 2;
    pf_probe.max_context = one_kv_chunk_ctx;
    pf_probe.kv_step_tokens = one_kv_chunk_ctx;
    pf_probe.max_chunk = 128;
    pf_probe.cache_bytes = floor;
    pf_probe.decode_graphs = false;
    pf_probe.prefix_cache = false;
    const size_t pf128_chunks = fx.create(pf_probe).elastic_snapshot().free_chunks;
    REQUIRE(pf128_chunks >= 1);

    // Pin expert cache at floor (0 borrowable chunks) and hold 1 full KV chunk, leaving exactly `pf128_chunks` free
    // chunks in the elastic pool (just enough for a 128-token prefill workspace before StateSlots grows). On
    // TinyFixture, 1 StateSlots chunk (2 MiB) holds 8 slots: admitting 8 concurrent sequences locks all 8 slots in
    // chunk 1 (leaving `pf128_chunks` free chunks), so the first sequence's take_slot() for its prefix-cache tip
    // allocates slot 9 and crosses into chunk 2 during prefill, dropping free_chunks to `pf128_chunks - 1`. Prefill
    // must step down cleanly instead of failing with "cannot borrow ... without breaching cache floor".
    am::EngineOptions tight;
    tight.max_seqs = 8;
    tight.max_context = one_kv_chunk_ctx;
    tight.kv_step_tokens = one_kv_chunk_ctx;
    tight.max_chunk = 128;
    tight.concurrent_max_chunk = 128;
    tight.cache_bytes = floor;
    tight.max_pool_bytes = uint64_t(floor_chunks + 1 + 1 + pf128_chunks) * unit;
    tight.decode_graphs = false;
    tight.prefix_cache = true;
    Running r(fx.create(tight));

    const am::ElasticSnapshot init = r.engine.elastic_snapshot();
    REQUIRE(init.free_chunks == pf128_chunks);
    REQUIRE(init.mapped_state_bytes == unit);

    // Reference engine with ample elastic pool to verify token-exact parity under step-down.
    am::EngineOptions ref_opts = tight;
    ref_opts.max_pool_bytes = 0;
    Running ref(fx.create(ref_opts));

    std::vector<std::shared_ptr<am::Channel>> tight_chs;
    std::vector<std::shared_ptr<am::Channel>> ref_chs;
    for (int i = 0; i < 8; ++i) {
        const std::vector<int32_t> p = prompt_of(128, 70 + i);
        tight_chs.push_back(r.submit(greedy(p, 4)));
        ref_chs.push_back(ref.submit(greedy(p, 4)));
    }
    bool saw_state_grow = false;
    for (int i = 0; i < 8; ++i) {
        CAPTURE(i);
        const Output out = collect(*tight_chs[size_t(i)]);
        const Output expected = collect(*ref_chs[size_t(i)]);
        if (r.engine.elastic_snapshot().mapped_state_bytes > init.mapped_state_bytes)
            saw_state_grow = true;
        CHECK(out.finish.reason == am::FinishReason::Length);
        CHECK(out.finish.error.empty());
        CHECK(out.tokens == expected.tokens);
    }
    const am::ElasticSnapshot after =
        wait_snapshot(r.engine, [](const am::ElasticSnapshot& e) { return e.mapped_prefill_bytes == 0; });
    CHECK((saw_state_grow || after.mapped_state_bytes > init.mapped_state_bytes));
}

TEST_CASE("engine prefix cache: a full RAM tier drops its least recently used entries") {
    TinyFixture& fx = TinyFixture::get();
    am::EngineOptions o = tight_pool(fx, 1);
    o.decode_graphs = false;
    const am::MemoryPlan p = fx.create(o).memory_plan();
    const uint64_t total = must(am::total_ram_bytes());
    // A RAM tier of 1 MiB: one spilled 1000-token tip (15 pages of ~42 KiB and a 0.2 MiB snapshot) fits, two don't.
    am::EngineOptions small = o;
    small.keep_free_ram_bytes = total - p.ram_pinned - (uint64_t(1) << 20);
    Running r(fx.create(small));
    CHECK(r.engine.memory_plan().ram_tier == uint64_t(1) << 20);
    const int n = 1000;
    REQUIRE(r.engine.memory_plan().max_context >= 3 * n);
    // VRAM holds the running request and a tip or two: later conversations push the earlier tips to RAM, where each
    // new one drops the one before.
    constexpr int kConversations = 8;
    for (int i = 0; i < kConversations; ++i)
        CHECK(collect(*r.submit(greedy(prompt_of(n, 50 + i), 4))).finish.cached_tokens == 0);
    const am::ElasticSnapshot s =
        wait_snapshot(r.engine, [](const am::ElasticSnapshot& e) { return e.mapped_prefill_bytes == 0; });
    CHECK(s.ram_pinned_bytes > 0);
    CHECK(s.ram_pinned_bytes <= uint64_t(1) << 20);
    CHECK(s.ram_snapshots == 1);
    // The oldest conversation was dropped; the newest is still in VRAM.
    CHECK(collect(*r.submit(greedy(concat(prompt_of(n, 50), prompt_of(20, 60)), 4))).finish.cached_tokens == 0);
    CHECK(collect(*r.submit(greedy(concat(prompt_of(n, 50 + kConversations - 1), prompt_of(20, 61)), 4)))
              .finish.cached_tokens == floor64(n - 16));
}

TEST_CASE("engine prefix cache: idle shrink keeps the VRAM tips, which stay valid") {
    TinyFixture& fx = TinyFixture::get();
    CacheAB ab(fx, {.max_seqs = 4, .max_context = 2048, .kv_step_tokens = 128, .max_chunk = 64});
    const uint64_t captures = am::gpu::Graph::capture_count();
    const std::vector<int32_t> prompt = prompt_of(200, 40);
    ab.run(greedy(prompt, 20));
    // The tip holds [0, 128) on the lowest pages 0-1 and its snapshot in slot 1 (slot 0 was the live state), so KV
    // shrinks to its 2-page floor and the states to 2 slots, not 1.
    am::ElasticSnapshot s =
        wait_snapshot(ab.on.engine, [](const am::ElasticSnapshot& e) { return e.kv_pages == 2 && e.state_slots == 2; });
    CHECK(s.kv_pages == 2);
    CHECK(s.state_slots == 2);
    CHECK(s.cached_pages == 2);
    CHECK(s.cached_snapshots == 1);
    s = wait_snapshot(ab.off.engine,
                      [](const am::ElasticSnapshot& e) { return e.kv_pages == 2 && e.state_slots == 1; });
    CHECK(s.state_slots == 1);

    // Concurrent requests grow both regions again; one of them resumes from the tip, decoding with the graphs.
    for (int cycle = 0; cycle < 2; ++cycle) {
        CAPTURE(cycle);
        auto hit_on = ab.on.submit(greedy(concat(prompt, prompt_of(30, 41 + cycle)), 100));
        auto other_on = ab.on.submit(greedy(prompt_of(300, 50 + cycle), 70));
        auto hit_off = ab.off.submit(greedy(concat(prompt, prompt_of(30, 41 + cycle)), 100));
        auto other_off = ab.off.submit(greedy(prompt_of(300, 50 + cycle), 70));
        const Output hit = collect(*hit_on);
        CHECK(hit.finish.cached_tokens >= 128);
        CHECK(hit.tokens == collect(*hit_off).tokens);
        CHECK(collect(*other_on).tokens == collect(*other_off).tokens);
        s = wait_snapshot(ab.on.engine, [](const am::ElasticSnapshot& e) { return e.mapped_prefill_bytes == 0; });
        CHECK(s.kv_pages >= s.cached_pages);
        CHECK(s.state_slots >= s.cached_snapshots);
    }
    CHECK(am::gpu::Graph::capture_count() == captures);
}

TEST_CASE("engine prefix cache: concurrent sequences sharing a prefix, and cancels before and after the tip") {
    TinyFixture& fx = TinyFixture::get();
    SUBCASE("two sequences sharing a prefix at once, then a third") {
        CacheAB ab(fx, {.max_seqs = 2, .max_context = 2048, .max_chunk = 64, .decode_graphs = false});
        const std::vector<int32_t> prefix = prompt_of(300, 9);
        const auto suffixed = [&](int salt) { return concat(prefix, prompt_of(20, salt)); };
        auto a_on = ab.on.submit(greedy(suffixed(1), 30));
        auto b_on = ab.on.submit(greedy(suffixed(2), 30));
        auto a_off = ab.off.submit(greedy(suffixed(1), 30));
        auto b_off = ab.off.submit(greedy(suffixed(2), 30));
        const Output a = collect(*a_on);
        const Output b = collect(*b_on);
        CHECK(a.tokens == collect(*a_off).tokens);
        CHECK(b.tokens == collect(*b_off).tokens);
        // Both were admitted before either had a tip; both write the same tip at floor64(320 - 16) = 256 on [0, 300).
        CHECK(a.finish.cached_tokens == 0);
        CHECK(b.finish.cached_tokens == 0);
        const Output c = ab.run(greedy(suffixed(3), 10));
        CHECK(c.finish.cached_tokens == 256);
    }
    SUBCASE("a cancel before the tip leaves nothing; after it, the tip") {
        CacheAB ab(fx, {.max_seqs = 2, .max_context = 4096, .max_chunk = 64, .decode_graphs = false});
        auto decoding = ab.on.submit(greedy(prompt_of(5), 100000));
        read_at_least(*decoding, 1);
        decoding->read(0ms);
        const std::vector<int32_t> long_prompt = prompt_of(2000, 11);
        auto long_prefill = ab.on.submit(greedy(long_prompt, 4));
        read_at_least(*decoding, 5); // a few 64-token chunks of 31, each followed by a decode step
        long_prefill->cancel();
        const Output cancelled = collect(*long_prefill);
        CHECK(cancelled.finish.reason == am::FinishReason::Cancelled);
        CHECK(cancelled.finish.completion_tokens == 0);
        decoding->cancel();
        CHECK(collect(*decoding).finish.reason == am::FinishReason::Cancelled);
        CHECK(ab.run(greedy(concat(long_prompt, prompt_of(10, 12)), 5)).finish.cached_tokens == 0);

        const std::vector<int32_t> prompt = prompt_of(100, 13);
        auto ch = ab.on.submit(greedy(prompt, 100000));
        read_at_least(*ch, 50);
        ch->cancel();
        CHECK(collect(*ch).finish.reason == am::FinishReason::Cancelled);
        CHECK(ab.run(greedy(concat(prompt, prompt_of(5, 14)), 10)).finish.cached_tokens == floor64(100 - 16));
    }
}

TEST_CASE("engine: n-gram speculation and KV RAM tier match plain decode bit-exactly") {
    TinyFixture& fx = TinyFixture::get();
    // Repeating prompt triggers n-gram lookup matches during greedy decode.
    std::vector<int32_t> prompt;
    for (int rep = 0; rep < 6; ++rep)
        for (int i = 1; i <= 16; ++i)
            prompt.push_back(i);

    am::EngineOptions base_opt{.max_seqs = 2,
                               .max_context = 512,
                               .max_chunk = 128,
                               .decode_graphs = false,
                               .autotune = false,
                               .probe_min_h2d_s = 0.0,
                               .prefix_cache = true,
                               .kv_ram_offload = am::KvRamOffload::Off};
    am::EngineOptions ngram_opt = base_opt;
    ngram_opt.drafts = {{.kind = "ngram", .n_max = 8}};
    am::EngineOptions kv_tier_opt = base_opt;
    kv_tier_opt.drafts = {{.kind = "ngram", .n_max = 8}};
    kv_tier_opt.kv_ram_offload = am::KvRamOffload::On;

    const auto run_with = [&](const am::EngineOptions& opt) {
        auto eng = am::Engine::create(*fx.model, am::qwen4_loader(), opt);
        REQUIRE(eng.ok());
        std::thread th([&] { eng.value().run(); });
        auto ch1 = eng.value().submit(greedy(prompt, 32));
        Output out1 = collect(*ch1);
        // Second turn reuses prefix cache (exercises tiered KV + prefix cache together).
        auto prompt2 = concat(prompt, prompt_of(12, 3));
        auto ch2 = eng.value().submit(greedy(prompt2, 24));
        Output out2 = collect(*ch2);
        eng.value().stop();
        th.join();
        return std::pair{out1, out2};
    };

    const auto [ref1, ref2] = run_with(base_opt);
    const auto [ng1, ng2] = run_with(ngram_opt);
    const auto [kt1, kt2] = run_with(kv_tier_opt);
    CHECK(ng1.tokens == ref1.tokens);
    CHECK(ng2.tokens == ref2.tokens);
    CHECK(kt1.tokens == ref1.tokens);
    CHECK(kt2.tokens == ref2.tokens);
    CHECK(kt2.finish.cached_tokens == ref2.finish.cached_tokens);
}

TEST_CASE("engine: tiered KV prefill falls back cleanly to tier_resolve when elastic stage buffer does not fit") {
    TinyFixture& fx = TinyFixture::get();
    const size_t unit = must(am::gpu::list_devices())[0].vram_granularity;
    const uint64_t floor = cached_cache_floor(fx, 1);
    const size_t floor_chunks = cached_floor_chunks(fx, 1);

    // Pin expert cache at floor (0 borrowable chunks) and size the elastic pool with 0 free chunks above
    // floor + 1 KV side chunk + 1 state chunk, so a >kKvTierStageMinTokens prefill cannot map the KV stage buffer
    // and must fall back to tier_resolve without failing.
    am::EngineOptions tight;
    tight.max_seqs = 1;
    tight.max_context = 512;
    tight.kv_step_tokens = 512;
    tight.max_chunk = 256;
    tight.cache_bytes = floor;
    tight.max_pool_bytes = uint64_t(floor_chunks + 1 + 1) * unit;
    tight.decode_graphs = false;
    tight.autotune = false;
    tight.probe_min_h2d_s = 0.0;
    tight.prefix_cache = false;
    tight.kv_ram_offload = am::KvRamOffload::On;
    Running r(fx.create(tight));
    REQUIRE(r.engine.elastic_snapshot().free_chunks == 0);

    am::EngineOptions ref_opts = tight;
    ref_opts.max_pool_bytes = 0;
    Running ref(fx.create(ref_opts));
    REQUIRE(ref.engine.elastic_snapshot().free_chunks >= 2);

    const std::vector<int32_t> prompt = prompt_of(256, 91);
    const Output out = collect(*r.submit(greedy(prompt, 16)));
    const Output expected = collect(*ref.submit(greedy(prompt, 16)));
    CHECK(out.finish.reason == am::FinishReason::Length);
    CHECK(out.finish.error.empty());
    CHECK(out.tokens == expected.tokens);
    const am::ElasticSnapshot after =
        wait_snapshot(r.engine, [](const am::ElasticSnapshot& e) { return e.mapped_prefill_bytes == 0; });
    CHECK(after.mapped_prefill_bytes == 0);
}

TEST_CASE("engine: MTP speculation matches plain decode bit-exactly") {
    TinyFixture& fx = TinyFixture::get(/*with_mtp=*/true);

    // Long enough for a prefix-cache tip at floor64(n - 16) = 64 on the second turn.
    std::vector<int32_t> prompt;
    for (int i = 1; i <= 96; ++i)
        prompt.push_back(i % am::test::kForwardTinyVocab);
    std::vector<int32_t> prompt2 = prompt;
    for (int i = 1; i <= 8; ++i)
        prompt2.push_back(int32_t((i * 5 + 2) % am::test::kForwardTinyVocab));

    am::EngineOptions base_opt{.max_seqs = 2,
                               .max_context = 512,
                               .max_chunk = 128,
                               .decode_graphs = false,
                               .autotune = false,
                               .probe_min_h2d_s = 0.0,
                               .prefix_cache = true,
                               .kv_ram_offload = am::KvRamOffload::Off};
    am::EngineOptions mtp_opt = base_opt;
    mtp_opt.drafts = {{.kind = "mtp", .n_max = 2, .p_min = 0.5f}};
    am::EngineOptions both_opt = mtp_opt;
    both_opt.drafts.push_back({.kind = "ngram", .n_max = 8});
    am::EngineOptions gated_opt = base_opt;
    // every draft below p = 1 is dropped; the round falls back to a plain step
    gated_opt.drafts = {{.kind = "mtp", .n_max = 2, .p_min = 1.0f}};
    am::EngineOptions ungated_opt = base_opt;
    // the tiny head rarely clears 0.5: keep every draft so rounds verify
    ungated_opt.drafts = {{.kind = "mtp", .n_max = 2, .p_min = 0.0f}};

    am::SpecTotals totals;
    const auto run_with = [&](const am::EngineOptions& opt) {
        auto eng = fx.create(opt);
        std::thread th([&] { eng.run(); });
        Output first = collect(*eng.submit(greedy(prompt, 32)));
        Output second = collect(*eng.submit(greedy(prompt2, 24)));
        eng.stop();
        th.join();
        totals = eng.spec_totals();
        return std::pair{first, second};
    };

    const auto [ref1, ref2] = run_with(base_opt);
    const auto [mtp1, mtp2] = run_with(mtp_opt);
    check_totals(totals, {.rounds = 0, .plain = 54, .drafted = 0, .accepted = 0});
    const auto [both1, both2] = run_with(both_opt);
    const auto [gated1, gated2] = run_with(gated_opt);
    check_totals(totals, {.rounds = 0, .plain = 54, .drafted = 0, .accepted = 0});
    const auto [ungated1, ungated2] = run_with(ungated_opt);
    check_totals(totals, {.rounds = 52, .plain = 2, .drafted = 102, .accepted = 0});
    CHECK(mtp1.tokens == ref1.tokens);
    CHECK(mtp2.tokens == ref2.tokens);
    CHECK(both1.tokens == ref1.tokens);
    CHECK(both2.tokens == ref2.tokens);
    CHECK(gated1.tokens == ref1.tokens);
    CHECK(gated2.tokens == ref2.tokens);
    CHECK(ungated1.tokens == ref1.tokens);
    CHECK(ungated2.tokens == ref2.tokens);
    CHECK(mtp2.finish.cached_tokens == ref2.finish.cached_tokens);
    CHECK(mtp2.finish.cached_tokens > 0);
}

TEST_CASE("engine: sampled MTP runs and is reproducible for a seed") {
    TinyFixture& fx = TinyFixture::get(/*with_mtp=*/true);
    std::vector<int32_t> prompt;
    for (int i = 1; i <= 48; ++i)
        prompt.push_back(i % am::test::kForwardTinyVocab);

    am::EngineOptions opt{.max_seqs = 2,
                          .max_context = 512,
                          .max_chunk = 128,
                          .decode_graphs = false,
                          .autotune = false,
                          .probe_min_h2d_s = 0.0,
                          .prefix_cache = true,
                          // keep every draft so rounds verify by rejection sampling
                          .drafts = {{.kind = "mtp", .n_max = 2, .p_min = 0.0f}},
                          .kv_ram_offload = am::KvRamOffload::Off};

    am::SpecTotals sampled_totals;
    const auto run_with = [&](uint64_t seed) {
        auto eng = fx.create(opt);
        std::thread th([&] { eng.run(); });
        am::Request req = greedy(prompt, 32);
        req.sampling = {.temperature = 1.0f, .top_p = 0.95f, .seed = seed};
        Output out = collect(*eng.submit(std::move(req)));
        eng.stop();
        th.join();
        sampled_totals = eng.spec_totals();
        return out;
    };

    const Output a = run_with(7);
    const Output b = run_with(7);
    const Output c = run_with(8);
    CHECK(a.finish.reason == am::FinishReason::Length);
    CHECK(a.tokens.size() == 32);
    CHECK(a.tokens == b.tokens);
    CHECK(a.tokens != c.tokens);
    // Pinned from the pre-Drafter engine (step 3).
    const std::vector<int32_t> pinned = {28, 4,  15, 14, 2, 27, 5,  27, 11, 10, 30, 26, 14, 0,  31, 29,
                                         10, 10, 24, 28, 1, 3,  15, 23, 10, 28, 22, 17, 17, 19, 23, 23};
    CHECK(sampled_totals.rounds > 0);
    INFO("seed 7: ", token_list(a.tokens));
    CHECK(a.tokens == pinned);
}

TEST_CASE("engine 0085: DFlash2 speculation matches plain decode and rejects bad drafts") {
    am::test::TempDir dir;
    am::gpu::set_device(0);
    must(am::kernels::init());
    const std::string target_path = am::test::write_forward_tiny_gguf(dir, 1, /*with_mtp=*/false, 64);
    using TinyDraft = am::test::TinyDflashT<256, 8, 32, 256>;
    TinyDraft tiny;
    tiny.block_size = 8;         // the published block width, so the verify is W = 8
    tiny.target_layers = {1, 3}; // the tiny target has four trunk blocks
    const std::string draft_path = tiny.write_finite(dir);
    const std::vector<std::string> target_paths{target_path};
    const std::vector<std::string> draft_paths{draft_path};
    am::GgufModel target = must(am::GgufModel::open(target_paths));
    am::GgufModel dflash = must(am::GgufModel::open(draft_paths));

    // Long enough for a prefix-cache tip at floor64(96 - 16) = 64 on the second turn.
    std::vector<int32_t> prompt;
    for (int i = 1; i <= 96; ++i)
        prompt.push_back(i % am::test::kForwardTinyVocab);
    std::vector<int32_t> prompt2 = prompt;
    for (int i = 1; i <= 8; ++i)
        prompt2.push_back(int32_t((i * 5 + 2) % am::test::kForwardTinyVocab));

    am::EngineOptions base_opt{.max_seqs = 2,
                               .max_context = 512,
                               .max_chunk = 128,
                               .decode_graphs = false,
                               .autotune = false,
                               .probe_min_h2d_s = 0.0,
                               .prefix_cache = true,
                               .kv_ram_offload = am::KvRamOffload::Off};
    // p_min 0 exercises every proposal; the tiny draft is random, not the real one.
    const auto with_draft = [&](const am::GgufModel* draft) {
        am::EngineOptions o = base_opt;
        o.drafts = {{.kind = "dflash", .n_max = 7, .p_min = 0.0f, .model = draft}};
        return o;
    };
    const am::EngineOptions dflash_opt = with_draft(&dflash);

    am::SpecTotals totals;
    const auto run_with = [&](const am::EngineOptions& opt, am::kernels::SamplingParams sampling = {}) {
        auto eng = am::Engine::create(target, am::qwen4_loader(), opt);
        REQUIRE_MESSAGE(eng.ok(), eng.error().message);
        std::thread th([&] { eng.value().run(); });
        am::Request r1 = greedy(prompt, 32);
        am::Request r2 = greedy(prompt2, 24);
        r1.sampling = sampling;
        r2.sampling = sampling;
        Output first = collect(*eng.value().submit(std::move(r1)));
        Output second = collect(*eng.value().submit(std::move(r2)));
        eng.value().stop();
        th.join();
        totals = eng.value().spec_totals();
        return std::pair{first, second};
    };

    const auto [ref1, ref2] = run_with(base_opt);
    const auto [df1, df2] = run_with(dflash_opt);
    check_totals(totals, {.rounds = 51, .plain = 2, .drafted = 315, .accepted = 1});
    CHECK(df1.tokens == ref1.tokens);
    CHECK(df2.tokens == ref2.tokens);
    CHECK(df2.finish.cached_tokens == ref2.finish.cached_tokens);
    CHECK(df2.finish.cached_tokens > 0);

    // Sampled DFlash (rejection sampling over the selector's candidates) is reproducible; re-pinned after
    // matmul_ids x_per_route moved W=6 MoE down projection from MMQ to MMVQ (fp32 summation order).
    const am::kernels::SamplingParams sampled{.temperature = 1.0f, .top_p = 0.95f, .seed = 7};
    const auto [sa1, sa2] = run_with(dflash_opt, sampled);
    const auto [sb1, sb2] = run_with(dflash_opt, sampled);
    CHECK(sa1.tokens == sb1.tokens);
    CHECK(sa2.tokens == sb2.tokens);
    const std::vector<int32_t> pinned1 = {12, 9, 27, 2,  19, 0,  16, 11, 26, 22, 3,  19, 30, 0,  21, 8,
                                          3,  8, 25, 6,  16, 3,  18, 9,  28, 16, 15, 13, 21, 2,  31, 26};
    const std::vector<int32_t> pinned2 = {21, 19, 0,  14, 26, 31, 4,  23, 8,  0,  0,  6,
                                          22, 31, 18, 11, 20, 15, 26, 11, 30, 11, 31, 30};
    INFO("sampled: ", token_list(sa1.tokens), " / ", token_list(sa2.tokens));
    CHECK(sa1.tokens == pinned1);
    CHECK(sa2.tokens == pinned2);

    // Misuse fails at startup, before any allocation.
    {
        const auto eng = am::Engine::create(target, am::qwen4_loader(), with_draft(nullptr));
        REQUIRE(!eng);
        CHECK(eng.error().message.find("requires a DFlash2 GGUF") != std::string::npos);
    }
    {
        am::EngineOptions o = base_opt;
        o.drafts = {{.kind = "mtp", .n_max = 2, .p_min = 0.5f, .model = &dflash}};
        const auto eng = am::Engine::create(target, am::qwen4_loader(), o);
        REQUIRE(!eng);
        CHECK(eng.error().message.find("only valid with --spec dflash") != std::string::npos);
    }
    {
        am::EngineOptions o = base_opt;
        o.drafts = {{.kind = "eagle", .n_max = 4}};
        const auto eng = am::Engine::create(target, am::qwen4_loader(), o);
        REQUIRE(!eng);
        CHECK(eng.error().message.find("not a drafter") != std::string::npos);
    }
    {
        TinyDraft bad = tiny;
        bad.target_layers = {1, 4}; // the target has blocks 0..3
        const std::string path = bad.write(dir, "dflash_bad_layer.gguf");
        const std::vector<std::string> paths{path};
        am::GgufModel bad_model = must(am::GgufModel::open(paths));
        const auto eng = am::Engine::create(target, am::qwen4_loader(), with_draft(&bad_model));
        REQUIRE(!eng);
        CHECK(eng.error().message.find("outside the target's") != std::string::npos);
    }
    {
        TinyDraft bad = tiny;
        bad.tokens.resize(TinyDraft::n_vocab);
        for (int i = 0; i < TinyDraft::n_vocab; ++i)
            bad.tokens[size_t(i)] = "t" + std::to_string(i);
        bad.tokens[7] = "not-the-target-token";
        const std::string path = bad.write(dir, "dflash_bad_vocab.gguf");
        const std::vector<std::string> paths{path};
        am::GgufModel bad_model = must(am::GgufModel::open(paths));
        const auto eng = am::Engine::create(target, am::qwen4_loader(), with_draft(&bad_model));
        REQUIRE(!eng);
        CHECK(eng.error().message.find("tokenizer differs") != std::string::npos);
    }
}

TEST_CASE("engine: --spec mtp on a checkpoint without MTP fails loudly") {
    TinyFixture& fx = TinyFixture::get(); // no nextn block
    am::EngineOptions opt{.max_seqs = 2,
                          .max_context = 256,
                          .max_chunk = 128,
                          .decode_graphs = false,
                          .autotune = false,
                          .probe_min_h2d_s = 0.0,
                          .drafts = {{.kind = "mtp", .n_max = 2, .p_min = 0.5f}}};
    const auto eng = am::Engine::create(*fx.model, am::qwen4_loader(), opt);
    REQUIRE(!eng);
    CHECK(eng.error().message.find("no MTP") != std::string::npos);
}

TEST_CASE("engine: a position table drives cells and IMROPE positions separately and skips the prefix cache") {
    TinyFixture& fx = TinyFixture::get();
    constexpr int kChunk = 64, kPage = 64, kContext = 256;
    // Four cells that are one image-like 2x2 block: one temporal position, y/x from the grid. The block's first cell
    // is cell 0, so qsa_pool_keys rotates the completed block at (2, 2, 2, 0).
    std::vector<int32_t> pos4{2, 2, 2, 0, 2, 2, 3, 0, 2, 3, 2, 0, 2, 3, 3, 0};
    const std::vector<std::array<int32_t, 4>> table{{2, 2, 2, 0}, {2, 2, 3, 0}, {2, 3, 2, 0}, {2, 3, 3, 0}};
    const std::vector<int32_t> prompt = prompt_of(4, 11);

    std::vector<float> direct;
    {
        am::Qwen4 q = must(am::Qwen4::load(*fx.model, 0));
        const am::Qwen4Config& c = q.config();
        am::ExpertStore store =
            must(am::ExpertStore::load(q.moe_layers(), am::detect_cpu(), am::test::default_ram_budget()));
        am::MoeExecutor moe =
            must(am::MoeExecutor::create(store, 0, kChunk, am::MoeExecutor::cache_floor_bytes(store)));
        am::KvPool kv = must(am::KvPool::create(0, c.kv_geometry(kPage), 1));
        am::StateSlots states = must(am::StateSlots::create(0, c.state_layout(), 1));
        must(q.reserve(
            {.max_tokens = kChunk, .max_seqs = 1, .max_context = kContext, .max_logit_rows = 1, .page_tokens = kPage}));
        const am::gpu::Stream stream = must(am::gpu::Stream::create(0));
        const am::ModelRuntime rt{.moe = &moe, .kv = std::span(&kv, 1), .states = &states};
        const int slot = states.allocate();
        const int32_t page_ids[1] = {kv.allocate()};
        const am::test::OneTable pages(page_ids);
        states.reset(slot, stream);
        const am::SequenceView view{.tokens = prompt, .prompt_positions = table, .n_prompt = 4, .gen_pos0 = 5};
        am::StepPlan plan;
        plan.tokens = prompt;
        plan.seqs = {{.state_slot = slot,
                      .first_token = 0,
                      .n_tokens = int(prompt.size()),
                      .start_pos = 2,
                      .start_tok = 0,
                      .positions = pos4,
                      .kv_pages = pages,
                      .seq = &view}};
        const float* logits = must(q.forward(plan, rt, stream.get()));
        direct.resize(size_t(c.n_vocab));
        am::gpu::copy_async(direct.data(), logits, direct.size() * sizeof(float), stream);
        stream.sync();
    }

    const std::string dump = fx.dir.file("position_table_logits.bin");
    Running r(fx.create({.max_seqs = 2,
                         .max_context = kContext,
                         .max_chunk = kChunk,
                         .dump_dir = "",
                         .decode_graphs = false,
                         .logit_dump = dump,
                         .autotune = false}));
    am::Request req = greedy(prompt, 1);
    req.prompt_positions = table;
    req.next_pos = 5; // p + 2 + max(nx, ny) for p = 1, a 2x2 grid
    const Output out = collect(*r.submit(std::move(req)));
    REQUIRE(out.finish.reason == am::FinishReason::Length);
    CHECK(out.finish.prompt_tokens == 4); // cells, not temporal positions
    CHECK(out.finish.cached_tokens == 0);

    std::ifstream in(dump, std::ios::binary);
    REQUIRE(in.good());
    std::vector<float> engine(direct.size());
    in.read(reinterpret_cast<char*>(engine.data()), std::streamsize(engine.size() * sizeof(float)));
    REQUIRE(size_t(in.gcount()) == engine.size() * sizeof(float));
    CHECK(engine == direct); // the engine's first prefill step is the direct plan, bit for bit

    SUBCASE("a request with a position table never matches or inserts in the prefix cache") {
        // A long text prompt writes a tip at the 64-cell page boundary; the same ids then hit it. The same ids with a
        // position table must not match that tip (its KV was computed with text positions), so cached_tokens stays 0.
        const std::vector<int32_t> long_prompt = prompt_of(80, 23);
        const Output text1 = collect(*r.submit(greedy(long_prompt, 1)));
        CHECK(text1.finish.cached_tokens == 0);
        const Output text2 = collect(*r.submit(greedy(long_prompt, 1)));
        CHECK(text2.finish.cached_tokens == 64);
        am::Request image = greedy(long_prompt, 1);
        image.prompt_positions.assign(long_prompt.size(), {0, 0, 0, 0});
        for (size_t i = 0; i < image.prompt_positions.size(); ++i)
            image.prompt_positions[i] = {int32_t(i), int32_t(i), int32_t(i), int32_t(i)};
        const Output image_out = collect(*r.submit(std::move(image)));
        CHECK(image_out.finish.prompt_tokens == 80);
        CHECK(image_out.finish.cached_tokens == 0);
    }
}

TEST_CASE("engine: a decode step after a position table rotates the completed indexer block at the block-first tuple") {
    // index_top_k = 4 selects one 4-cell block, so the pooled key of the block that completes during decode decides
    // which cells attention reads. With the old cell fallback the block is rotated at 4 instead of its first cell's
    // (1, 2, 2, 0), and the activations differ.
    TinyFixture& fx = TinyFixture::get(/*with_mtp=*/false, /*index_top_k=*/4);
    constexpr int kChunk = 64, kPage = 64, kContext = 256;
    // 6-cell prompt: vision_start at t=0, a 2x2 image at t=1 (y/x 1..2), vision_end at t=3; first generated t=4.
    // Cells 4..7 are indexer block 1: cell 4 is the image's bottom-right cell, and the block completes at generated
    // cell 7.
    const std::vector<int32_t> prompt_pos4{0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 2, 0, 1, 2, 1, 0, 1, 2, 2, 0, 3, 3, 3, 3};
    const std::vector<std::array<int32_t, 4>> request_positions{{0, 0, 0, 0}, {1, 1, 1, 0}, {1, 1, 2, 0},
                                                                {1, 2, 1, 0}, {1, 2, 2, 0}, {3, 3, 3, 3}};

    // Direct reference model. A correct sequence and a sequence whose cell 7 step falls back to a cell must disagree
    // for at least one prompt, or the comparison cannot prove anything; search a few prompts for one.
    am::Qwen4 q = must(am::Qwen4::load(*fx.model, 0));
    const am::Qwen4Config& c = q.config();
    am::ExpertStore store =
        must(am::ExpertStore::load(q.moe_layers(), am::detect_cpu(), am::test::default_ram_budget()));
    am::MoeExecutor moe = must(am::MoeExecutor::create(store, 0, kChunk, am::MoeExecutor::cache_floor_bytes(store)));
    am::KvPool kv = must(am::KvPool::create(0, c.kv_geometry(kPage), 2));
    am::StateSlots states = must(am::StateSlots::create(0, c.state_layout(), 2));
    must(q.reserve(
        {.max_tokens = kChunk, .max_seqs = 1, .max_context = kContext, .max_logit_rows = 1, .page_tokens = kPage}));
    const am::gpu::Stream stream = must(am::gpu::Stream::create(0));
    const am::ModelRuntime rt{.moe = &moe, .kv = std::span(&kv, 1), .states = &states};
    const int slot0 = states.allocate(), slot1 = states.allocate();
    const int page0 = kv.allocate(), page1 = kv.allocate();
    REQUIRE(slot0 >= 0);
    REQUIRE(slot1 >= 0);
    REQUIRE(page0 >= 0);
    REQUIRE(page1 >= 0);

    const auto sample_last = [&](const float* logits) {
        std::vector<float> row(size_t(c.n_vocab));
        am::gpu::copy_async(row.data(), logits, row.size() * sizeof(float), stream);
        stream.sync();
        return int32_t(std::max_element(row.begin(), row.end()) - row.begin());
    };
    // Runs prefill cells 0..5, then cells 6 and 7, sampling greedily. table_at_seven = false is the old cell fallback:
    // the Q/K rotation still uses the true position, but the pooled indexer key rotates at cell 4 instead of (1,2,2,0).
    const auto run_direct = [&](uint64_t salt, int slot, int page, bool table_at_seven, const std::string& dump,
                                std::vector<int32_t>* tokens) {
        const std::vector<int32_t> prompt = prompt_of(6, int(salt));
        std::vector<int32_t> history = prompt;
        states.reset(slot, stream);
        const int32_t page_ids[1] = {int32_t(page)};
        const am::test::OneTable pages(page_ids);
        // The model derives the block-first tuple (cell 4's (1, 2, 2, 0)) from the history's position table.
        const auto view = [&] {
            return am::SequenceView{
                .tokens = history, .prompt_positions = request_positions, .n_prompt = 6, .gen_pos0 = 4};
        };
        const auto step = [&](int64_t cell, int32_t token, bool table, const char* dump_dir) {
            std::vector<int32_t> positions;
            if (table) {
                const int64_t t = cell < 6 ? int64_t(prompt_pos4[size_t(4 * cell)]) : 4 + (cell - 6);
                positions = {int32_t(t), int32_t(t), int32_t(t), int32_t(t)};
            }
            const am::SequenceView v = view();
            am::StepPlan p;
            p.tokens = std::span(&token, 1);
            p.seqs = {{.state_slot = slot,
                       .first_token = 0,
                       .n_tokens = 1,
                       .start_pos = table ? positions[0] : int32_t(4 + (cell - 6)),
                       .start_tok = cell,
                       .positions = positions,
                       .kv_pages = pages,
                       .seq = &v}};
            return q.forward(p, rt, stream.get(), dump_dir);
        };
        {
            const am::SequenceView v = view();
            am::StepPlan p;
            p.tokens = prompt;
            p.seqs = {{.state_slot = slot,
                       .first_token = 0,
                       .n_tokens = 6,
                       .start_pos = 0,
                       .start_tok = 0,
                       .positions = prompt_pos4,
                       .kv_pages = pages,
                       .seq = &v}};
            tokens->push_back(sample_last(must(q.forward(p, rt, stream.get()))));
            history.push_back(tokens->back());
            tokens->push_back(sample_last(must(step(6, tokens->at(0), true, nullptr))));
            history.push_back(tokens->back());
            tokens->push_back(sample_last(must(step(7, tokens->at(1), table_at_seven, dump.c_str()))));
        }
    };
    const std::string direct_dump = fx.dir.file("decode_table_direct");
    const std::string wrong_dump = fx.dir.file("decode_table_cell_fallback");
    const auto slurp = [](const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        std::ostringstream ss;
        ss << in.rdbuf();
        return ss.str();
    };
    std::vector<int32_t> direct_tokens;
    uint64_t salt = 0;
    bool distinguishable = false;
    for (; salt < 8 && !distinguishable; ++salt) {
        direct_tokens.clear();
        run_direct(salt, slot0, page0, /*table_at_seven=*/true, direct_dump, &direct_tokens);
        std::vector<int32_t> ignored;
        run_direct(salt, slot1, page1, /*table_at_seven=*/false, wrong_dump, &ignored);
        distinguishable = slurp(direct_dump + "/tensors.bin") != slurp(wrong_dump + "/tensors.bin");
    }
    REQUIRE_MESSAGE(distinguishable, "no prompt made the pooled-key rotation change the cell 7 activations");
    --salt; // the loop's increment ran past the found prompt

    // The engine request with that prompt. Its last served step is the cell 7 decode.
    const std::string engine_dump = fx.dir.file("decode_table_engine");
    Running r(fx.create({.max_seqs = 1,
                         .max_context = kContext,
                         .max_chunk = kChunk,
                         .dump_dir = engine_dump,
                         .decode_graphs = false,
                         .autotune = false}));
    am::Request req = greedy(prompt_of(6, int(salt)), 3);
    req.prompt_positions = request_positions;
    req.next_pos = 4;
    const Output out = collect(*r.submit(std::move(req)));
    REQUIRE(out.finish.reason == am::FinishReason::Length);
    REQUIRE(out.tokens.size() == 3);
    CHECK(out.finish.prompt_tokens == 6);
    const bool same_tokens = std::equal(out.tokens.begin(), out.tokens.end(), direct_tokens.begin());
    CHECK(same_tokens);
    for (const char* file : {"tensors.bin", "index.txt", "tokens.txt"}) {
        CAPTURE(file);
        CHECK(slurp(engine_dump + "/" + file) == slurp(direct_dump + "/" + file));
    }
}

TEST_CASE("Engine: prefix-cache-ram-mib caps HostTier and VRAM-resident experts use 0 pinned expert RAM") {
    TinyFixture& fx = TinyFixture::get();
    const std::vector<int32_t> prompt = prompt_of(96, 17);

    // 1. Default prefix-cache-ram-mib is 8192 MiB; VRAM-resident experts use 0 pinned RAM on this tiny MoE model.
    // Reuse this same engine to capture out_vram for check 4 below.
    Output out_vram;
    {
        Running r(fx.create({.max_seqs = 2,
                             .max_context = 512,
                             .max_chunk = 128,
                             .decode_graphs = false,
                             .autotune = false,
                             .probe_min_h2d_s = 0.0,
                             .kv_ram_offload = am::KvRamOffload::Off}));
        const am::MemoryPlan& p = r.engine.memory_plan();
        CHECK(p.ram_pinned == 0);
        CHECK(p.ram_tier <= (uint64_t(8192) << 20));
        CHECK(p.ram_tier <= p.ram_budget);
        out_vram = collect(*r.submit(greedy(prompt, 16)));
    }

    // 2. Explicit small cap (64 MiB) and 0 (VRAM-only prefix cache) are honored.
    {
        am::Engine eng_64 = fx.create({.max_seqs = 2,
                                       .max_context = 512,
                                       .max_chunk = 128,
                                       .decode_graphs = false,
                                       .autotune = false,
                                       .probe_min_h2d_s = 0.0,
                                       .prefix_cache_ram_bytes = uint64_t(64) << 20,
                                       .kv_ram_offload = am::KvRamOffload::Off});
        CHECK(eng_64.memory_plan().ram_tier <= (uint64_t(64) << 20));

        am::Engine eng_0 = fx.create({.max_seqs = 2,
                                      .max_context = 512,
                                      .max_chunk = 128,
                                      .decode_graphs = false,
                                      .autotune = false,
                                      .probe_min_h2d_s = 0.0,
                                      .prefix_cache_ram_bytes = uint64_t(0),
                                      .kv_ram_offload = am::KvRamOffload::Off});
        CHECK(eng_0.memory_plan().ram_tier == 0);
    }

    // 3. Auto (nullopt) uses remaining RAM budget beyond 8192 MiB when available.
    {
        am::Engine eng_auto = fx.create({.max_seqs = 2,
                                         .max_context = 512,
                                         .max_chunk = 128,
                                         .decode_graphs = false,
                                         .autotune = false,
                                         .probe_min_h2d_s = 0.0,
                                         .prefix_cache_ram_bytes = std::nullopt,
                                         .kv_ram_offload = am::KvRamOffload::Off});
        const am::MemoryPlan& p = eng_auto.memory_plan();
        if (p.ram_budget > (uint64_t(12000) << 20))
            CHECK(p.ram_tier > (uint64_t(8192) << 20));
    }

    // 4. VRAM-resident experts match RAM-backed experts (forced via decode_fetch_share = 0.0) bit-for-bit.
    Output out_pinned;
    {
        Running r(fx.create({.max_seqs = 2,
                             .max_context = 512,
                             .max_chunk = 128,
                             .decode_graphs = false,
                             .autotune = false,
                             .decode_fetch_share = 0.0f, // forces pinned ExpertStore
                             .probe_min_h2d_s = 0.0,
                             .kv_ram_offload = am::KvRamOffload::Off}));
        CHECK(r.engine.memory_plan().ram_pinned > 0);
        out_pinned = collect(*r.submit(greedy(prompt, 16)));
    }
    CHECK(out_vram.tokens == out_pinned.tokens);
}

TEST_CASE("Engine: Q8_0 KV cache works in VRAM, tiered KV RAM offload, and with prefix cache") {
    TinyFixture& fx = TinyFixture::get();

    const std::vector<int32_t> prompt = prompt_of(96, 23);

    // 1. Q8_0 KV in VRAM + prefix cache reuse on a second request sharing the prefix.
    Output out_vram;
    {
        Running r(fx.create({.max_seqs = 2,
                             .max_context = 512,
                             .max_chunk = 128,
                             .decode_graphs = false,
                             .autotune = false,
                             .probe_min_h2d_s = 0.0,
                             .prefix_cache = true,
                             .kv_ram_offload = am::KvRamOffload::Off,
                             .kv_type = am::KvType::Q8_0}));
        out_vram = collect(*r.submit(greedy(prompt, 12)));
        REQUIRE(out_vram.finish.reason == am::FinishReason::Length);
        REQUIRE(out_vram.tokens.size() == 12);

        // Second request with the same prompt hits the prefix cache and produces identical tokens.
        const Output out_cached = collect(*r.submit(greedy(prompt, 12)));
        REQUIRE(out_cached.finish.reason == am::FinishReason::Length);
        CHECK(out_cached.finish.cached_tokens > 0);
        CHECK(out_cached.tokens == out_vram.tokens);
    }

    // 2. Q8_0 KV with tiered KV RAM offload produces the exact same tokens as VRAM Q8_0.
    {
        Running r(fx.create({.max_seqs = 2,
                             .max_context = 512,
                             .max_chunk = 128,
                             .decode_graphs = false,
                             .autotune = false,
                             .probe_min_h2d_s = 0.0,
                             .prefix_cache = true,
                             .kv_ram_offload = am::KvRamOffload::On,
                             .kv_type = am::KvType::Q8_0}));
        const Output out_tiered = collect(*r.submit(greedy(prompt, 12)));
        REQUIRE(out_tiered.finish.reason == am::FinishReason::Length);
        CHECK(out_tiered.tokens == out_vram.tokens);
    }
}
