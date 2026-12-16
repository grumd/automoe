// Engine on the reference model: one request reproduces the generation smoke output, and two
// chat requests submitted at once both answer coherently, with the memory plan at the default reserves.
#include "../gpu/gpu_test.h"
#include "../support/ram_budget.h"
#include "../support/reference_model.h"
#include "base/cpu.h"
#include "engine/engine.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"
#include "model/qwen4/qwen4.h"
#include "model/qwen4/qwen4_loader.h"
#include "runtime/moe.h"
#include "runtime/kv_pool.h"
#include "runtime/row_store.h"
#include "runtime/state_slots.h"
#include "text/chat_template.h"
#include "text/tokenizer.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <doctest.h>
#include <format>
#include <nlohmann/json.hpp>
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

Output collect(am::Channel& ch) {
    Output out;
    const auto deadline = std::chrono::steady_clock::now() + 300s;
    for (;;) {
        am::Channel::Events ev = ch.read(100ms);
        out.tokens.insert(out.tokens.end(), ev.tokens.begin(), ev.tokens.end());
        if (ev.finish) {
            out.finish = *ev.finish;
            return out;
        }
        if (std::chrono::steady_clock::now() > deadline)
            FAIL("no finish event within 300 s");
    }
}

std::string detokenize(const am::Tokenizer& tok, const std::vector<int32_t>& ids) {
    am::Detokenizer d(tok);
    std::string s;
    for (int32_t id : ids)
        s += d.push(id);
    return s + d.flush();
}

} // namespace

TEST_CASE("engine on UD-Q4_K_XL: the smoke output, and two chat requests at once") {
    const std::optional<std::vector<std::string>> paths = am::test::reference_paths();
    if (!paths) {
        am::test::skip("AUTOMOE_TEST_MODEL_DIR is not set");
        return;
    }
    const am::GgufModel model = must(am::GgufModel::open(*paths));
    const am::Tokenizer tok = must(am::Tokenizer::from_gguf(model));
    const am::ChatTemplate tmpl = must(am::ChatTemplate::from_gguf(model, tok));
    const auto chat = [&](const char* question) {
        const nlohmann::ordered_json req = {
            {"messages", {{{"role", "user"}, {"content", question}}}},
            {"chat_template_kwargs", {{"enable_thinking", false}}},
        };
        return tok.encode(must(tmpl.apply(req, /*add_generation_prompt=*/true)), /*parse_special=*/true);
    };

    // The default reserves: no VRAM kept free, 2048 MiB of RAM.
    const std::vector<int32_t> france = chat("What is the capital of France? Answer in one short sentence.");
    const std::vector<int32_t> planet = chat("Which planet in the solar system is the largest? Answer briefly.");

    std::vector<int32_t> graph_a;
    std::vector<int32_t> graph_b;
    {
        // Disable online auto-tuning so graph and eager runs both stay on the GPU-only path for exact parity.
        am::Engine engine =
            must(am::Engine::create(model, am::qwen4_loader(), {.keep_free_ram_bytes = uint64_t(2048) << 20, .autotune = false}));
        const am::MemoryPlan& plan = engine.memory_plan();
        CHECK(plan.max_seqs == 8);
        CHECK(plan.left >= 0);
        std::thread runner([&] { engine.run(); });
        const size_t free_before = am::gpu::vram_free(0);
        const uint64_t captures_before = am::gpu::Graph::capture_count();

        // 16 greedy tokens for this prompt, with no stop tokens.
        const Output smoke = collect(*engine.submit(
            {.prompt = france, .sampling = {}, .max_tokens = 16, .images = {}, .image_spans = {}, .stop_tokens = {}}));
        const std::string smoke_text = detokenize(tok, smoke.tokens);
        std::printf("[engine_parity] smoke (16 greedy tokens): \"%s\"\n", smoke_text.c_str());
        CHECK(smoke.finish.reason == am::FinishReason::Length);
        // The continuation after <|endoftext|> is junk, and which junk depends on near-ties (e.g. TC vs SIMT fp32
        // accumulation order when KV tier sub-chunks a short prompt at 16 tokens). Check the answer and EOS tokens.
        CHECK(smoke_text.starts_with("The capital of France is Paris.<|im_end|>\n<|endoftext|># "));

        // Two requests at once with different lengths: batched decode (n=2) transitioning to n=1.
        auto a = engine.submit(
            {.prompt = france, .sampling = {}, .max_tokens = 64, .images = {}, .image_spans = {}, .stop_tokens = {}});
        auto b = engine.submit(
            {.prompt = planet, .sampling = {}, .max_tokens = 32, .images = {}, .image_spans = {}, .stop_tokens = {}});
        const Output a_out = collect(*a);
        const Output b_out = collect(*b);
        const std::string a_text = detokenize(tok, a_out.tokens);
        const std::string b_text = detokenize(tok, b_out.tokens);
        std::printf("[engine_parity] a (64 tokens): \"%s\"\n[engine_parity] b (32 tokens): \"%s\"\n", a_text.c_str(),
                    b_text.c_str());
        CHECK(a_out.finish.reason == am::FinishReason::Length);
        CHECK(b_out.finish.reason == am::FinishReason::Length);
        CHECK(a_out.tokens.size() == 64);
        CHECK(b_out.tokens.size() == 32);
        for (const Output* o : {&a_out, &b_out})
            for (int32_t id : o->tokens)
                CHECK((id >= 0 && id < tok.vocab_size()));
        CHECK(a_text.find("Paris") != std::string::npos);
        CHECK(b_text.find("Jupiter") != std::string::npos);

        // No device allocation and no graph capture while serving.
        CHECK(am::gpu::vram_free(0) == free_before);
        CHECK(am::gpu::Graph::capture_count() == captures_before);
        graph_a = a_out.tokens;
        graph_b = b_out.tokens;
        engine.stop();
        runner.join();
    }

    // Eager decode (--debug graphs=off) must produce bit-identical tokens for the same batched run.
    // Keep 1024 MiB free on the second engine in the same process: CUDA retains destroyed plain+split graph pools
    // (~464 MiB) from the first engine.
    {
        am::Engine eager = must(am::Engine::create(model, am::qwen4_loader(), {.keep_free_vram_bytes = uint64_t(1024) << 20,
                                                           .keep_free_ram_bytes = uint64_t(2048) << 20,
                                                           .decode_graphs = false,
                                                           .autotune = false}));
        std::thread runner([&] { eager.run(); });
        auto a = eager.submit(
            {.prompt = france, .sampling = {}, .max_tokens = 64, .images = {}, .image_spans = {}, .stop_tokens = {}});
        auto b = eager.submit(
            {.prompt = planet, .sampling = {}, .max_tokens = 32, .images = {}, .image_spans = {}, .stop_tokens = {}});
        CHECK(collect(*a).tokens == graph_a);
        CHECK(collect(*b).tokens == graph_b);
        eager.stop();
        runner.join();
    }
}

// The prefix cache changes which positions a prompt computes, not the answer. Both sessions are 5 agent-like
// turns after a long system prompt; the cache-on run picks the replies, so both runs read the same prompts. Each turn
// resumes from the previous turn's tip, its turn edge floor64(n - 16).
// - Exact: one-page chunks and replies left out of the next prompt. Every resume point is then a chunk boundary of the
//   cache-off run too, so both runs take the same steps and must give bit-identical tokens.
// - Realistic: the default chunking and the replies re-rendered through the chat template. The cache-on run computes
//   each prompt as [P, n) instead of [0, n), and end-to-end logits depend on the step schedule (base chunkings already
//   differ by rel-RMS 0.03-0.40, $AUTOMOE_TEST_DATA/t36_gap/logit_gap.txt), so a reply may diverge at a near-tie. It
//   only reports.
TEST_CASE("engine on UD-Q4_K_XL: 5-turn agent-like sessions with the prefix cache on and off") {
    const std::optional<std::vector<std::string>> paths = am::test::reference_paths();
    if (!paths) {
        am::test::skip("AUTOMOE_TEST_MODEL_DIR is not set");
        return;
    }
    const am::GgufModel model = must(am::GgufModel::open(*paths));
    const am::Tokenizer tok = must(am::Tokenizer::from_gguf(model));
    const am::ChatTemplate tmpl = must(am::ChatTemplate::from_gguf(model, tok));

    std::string system = "You are a coding agent. You read files with the read_file tool and answer briefly.\n";
    for (int i = 0; i < 60; ++i)
        system += "Rule " + std::to_string(i) +
                  ": keep answers short, cite the file and line you read, and never invent a file that the user "
                  "did not mention.\n";
    const auto tool_result = [](int turn) {
        std::string r = "File src/engine/part" + std::to_string(turn) + ".cpp:\n";
        for (int i = 0; i < 20 + 25 * turn; ++i)
            r += std::to_string(i + 1) + "  // step " + std::to_string(i * 7 % 13) + " of the engine loop\n";
        return r + "Summarise this file in one sentence.";
    };
    const std::vector<int32_t> stops = tok.end_of_generation();
    constexpr int kTurns = 5;
    constexpr int kReply = 96;
    // Keep 1024 MiB free: CUDA retains the destroyed graph pools of earlier engines in this process.
    const auto create = [&](bool cache, int max_chunk) {
        return must(am::Engine::create(model, am::qwen4_loader(), {.keep_free_vram_bytes = uint64_t(1024) << 20,
                                               .keep_free_ram_bytes = uint64_t(2048) << 20,
                                               .max_chunk = max_chunk,
                                               .autotune = false,
                                               .prefix_cache = cache}));
    };
    // Runs `prompt_of(turn, replies so far)` for every turn on a new engine, destroyed before the next one starts.
    const auto session = [&](bool cache, int max_chunk, const auto& prompt_of) {
        am::Engine engine = create(cache, max_chunk);
        std::thread runner([&] { engine.run(); });
        std::vector<Output> outs;
        for (int turn = 0; turn < kTurns; ++turn)
            outs.push_back(collect(*engine.submit({.prompt = prompt_of(turn, outs),
                                                   .sampling = {},
                                                   .max_tokens = kReply,
                                                   .images = {},
                                                   .image_spans = {},
                                                   .stop_tokens = stops})));
        engine.stop();
        runner.join();
        return outs;
    };
    const auto compare = [&](const char* name, const std::vector<std::vector<int32_t>>& prompts,
                             const std::vector<Output>& on, const std::vector<Output>& off) {
        int reused = 0;
        for (int turn = 0; turn < kTurns; ++turn) {
            const Output& a = on[size_t(turn)];
            const Output& b = off[size_t(turn)];
            size_t same = 0;
            while (same < a.tokens.size() && same < b.tokens.size() && a.tokens[same] == b.tokens[same])
                ++same;
            std::printf("[engine_parity] %s turn %d: %zu prompt tokens, %d cached, %zu / %zu reply tokens, %s\n", name,
                        turn, prompts[size_t(turn)].size(), a.finish.cached_tokens, a.tokens.size(), b.tokens.size(),
                        a.tokens == b.tokens ? "identical" : std::format("first difference at {}", same).c_str());
            CHECK(b.finish.cached_tokens == 0);
            reused += a.finish.cached_tokens;
        }
        CHECK(on[0].finish.cached_tokens == 0);
        CHECK(reused > 0);
    };

    SUBCASE("exact: one-page chunks, replies left out") {
        const nlohmann::ordered_json first = {{"messages",
                                               {{{"role", "system"}, {"content", system}},
                                                {{"role", "user"}, {"content", "Summarise the files in src/engine."}}}},
                                              {"chat_template_kwargs", {{"enable_thinking", false}}}};
        std::vector<std::vector<int32_t>> prompts{
            tok.encode(must(tmpl.apply(first, /*add_generation_prompt=*/true)), /*parse_special=*/true)};
        for (int turn = 1; turn < kTurns; ++turn) {
            std::vector<int32_t> p = prompts.back();
            const std::vector<int32_t> more = tok.encode(
                "<|im_end|>\n<|im_start|>user\n" + tool_result(turn) + "<|im_end|>\n<|im_start|>assistant\n", true);
            p.insert(p.end(), more.begin(), more.end());
            prompts.push_back(std::move(p));
        }
        const auto prompt_of = [&](int turn, const std::vector<Output>&) { return prompts[size_t(turn)]; };
        const std::vector<Output> on = session(true, 64, prompt_of);
        const std::vector<Output> off = session(false, 64, prompt_of);
        compare("exact", prompts, on, off);
        for (int turn = 0; turn < kTurns; ++turn) {
            CAPTURE(turn);
            CHECK(on[size_t(turn)].finish.cached_tokens ==
                  (turn == 0 ? 0 : (int(prompts[size_t(turn - 1)].size()) - 16) / 64 * 64));
            CHECK(on[size_t(turn)].tokens == off[size_t(turn)].tokens);
        }
    }

    SUBCASE("realistic: default chunks, replies re-rendered") {
        std::vector<std::vector<int32_t>> prompts;
        const auto prompt_of = [&](int turn, const std::vector<Output>& replies) {
            nlohmann::ordered_json messages =
                nlohmann::ordered_json::array({{{"role", "system"}, {"content", system}},
                                               {{"role", "user"}, {"content", "Summarise the files in src/engine."}}});
            for (int t = 0; t < turn; ++t) {
                messages.push_back({{"role", "assistant"}, {"content", detokenize(tok, replies[size_t(t)].tokens)}});
                messages.push_back({{"role", "user"}, {"content", tool_result(t + 1)}});
            }
            const nlohmann::ordered_json req = {{"messages", messages},
                                                {"chat_template_kwargs", {{"enable_thinking", false}}}};
            if (int(prompts.size()) <= turn) // the cache-on run renders; the cache-off run reads the same prompts
                prompts.push_back(tok.encode(must(tmpl.apply(req, true)), true));
            return prompts[size_t(turn)];
        };
        const std::vector<Output> on = session(true, 16384, prompt_of);
        const std::vector<Output> off = session(false, 16384, prompt_of);
        compare("realistic", prompts, on, off);
    }
}

// The snapshot hooks and a restore are bit-exact on the reference model.
// - At a chunk end: [0, B) with its snapshot at B. Computing [B, n) from that snapshot, copied within VRAM or through
//   the RAM tier, gives the logits of computing [B, n) from the live state, bit for bit.
// - Inside a chunk: [0, n) with its snapshot at B < n. The restores from VRAM and from RAM give the same logits as
//   the snapshot slot itself. Against [0, B) then [B, n) they can't be bit-identical on this model: the tokens
//   before B come out of a 448-token chunk in one run and a 256-token chunk in the other, and the kernels' numerics
//   depend on the chunk length (the KV alone moves the logits by rel-RMS 0.1). That gap is
//   reported and kept within layer_parity's chunked-vs-single-shot bound.
TEST_CASE("UD-Q4_K_XL: the snapshot hooks and restores from VRAM and RAM are bit-exact") {
    const std::optional<std::vector<std::string>> paths = am::test::reference_paths();
    if (!paths) {
        am::test::skip("AUTOMOE_TEST_MODEL_DIR is not set");
        return;
    }
    const am::GgufModel model = must(am::GgufModel::open(*paths));
    const am::Tokenizer tok = must(am::Tokenizer::from_gguf(model));
    must(am::kernels::init());
    am::Qwen4 q = must(am::Qwen4::load(model, 0));
    const am::Qwen4Config& c = q.config();
    am::ExpertStore store =
        must(am::ExpertStore::load(q.moe_layers(), am::detect_cpu(), am::test::default_ram_budget()));
    constexpr int kPage = 64;
    constexpr int kB = 256; // the snapshot
    constexpr int kN = 448;
    am::MoeExecutor moe = must(am::MoeExecutor::create(store, 0, kN, am::MoeExecutor::cache_floor_bytes(store)));
    am::KvPool kv = must(am::KvPool::create(0, c.kv_geometry(kPage), 8 * kN / kPage));
    am::StateSlots states = must(am::StateSlots::create(0, c.state_layout(), 8));
    must(q.reserve({.max_tokens = kN, .max_seqs = 1, .max_context = kN, .max_logit_rows = kN, .page_tokens = kPage}));
    am::RowStore ple_rows = must(am::RowStore::open(*q.weights().global.ple_table, (*paths)[1], 4));
    const am::ModelRuntime rt{.moe = &moe, .kv = &kv, .states = &states, .ple_rows = &ple_rows};
    const am::gpu::Stream stream = must(am::gpu::Stream::create(0));
    const size_t page = kv.page_stride_bytes();
    const size_t block = (states.bytes_per_slot() + page - 1) / page * page;
    am::HostTier tier(uint64_t(8) * block, block);
    kv.attach_host(tier);
    states.attach_host(tier);

    std::string text;
    for (int i = 0; text.size() < 16 * kN; ++i)
        text += "Line " + std::to_string(i) + ": the engine resumes a conversation from a cached snapshot. ";
    std::vector<int32_t> tokens = tok.encode(text, false);
    REQUIRE(int(tokens.size()) >= kN);
    tokens.resize(kN);
    const int n_prev = c.ple_ngram - 1;
    const auto take_pages = [&](int n) {
        std::vector<int32_t> p;
        for (int i = 0; i < n; ++i)
            p.push_back(kv.allocate());
        return p;
    };
    // Computes tokens [start, end) on `slot` and `pages`; returns every row's logits.
    const auto run = [&](int start, int end, int slot, std::span<const int32_t> pages, int snapshot_slot = -1,
                         int64_t snapshot_tok = -1) {
        am::StepPlan plan;
        plan.tokens = std::span(tokens).subspan(size_t(start), size_t(end - start));
        plan.seqs = {{.state_slot = slot,
                      .first_token = 0,
                      .n_tokens = end - start,
                      .start_pos = start,
                      .kv_pages = pages,
                      .ple_prev_tokens = start == 0 ? std::span<const int32_t>()
                                                    : std::span(tokens).subspan(size_t(start - n_prev), size_t(n_prev)),
                      .snapshot_slot = snapshot_slot,
                      .snapshot_tok = snapshot_tok}};
        plan.all_logits = true;
        const float* d = must(q.forward(plan, rt, stream.get()));
        std::vector<float> out(size_t(end - start) * size_t(c.n_vocab));
        am::gpu::copy_async(out.data(), d, out.size() * sizeof(float), stream);
        stream.sync();
        return out;
    };
    // Computes [B, n) from `snapshot` with the pages before B: from the slot itself, from a copy in VRAM, and from a
    // round trip through the RAM tier (into other pages and slots, the originals clobbered last).
    const auto resume = [&](int snapshot, std::span<const int32_t> head) {
        std::vector<std::vector<float>> out;
        std::vector<int32_t> table(head.begin(), head.end());
        const std::vector<int32_t> tail = take_pages((kN - kB) / kPage);
        table.insert(table.end(), tail.begin(), tail.end());
        const int direct = states.allocate();
        states.copy(direct, snapshot, stream); // a resume writes its slot: keep the snapshot itself for the others
        out.push_back(run(kB, kN, direct, table));
        const int copied = states.allocate();
        states.copy(copied, snapshot, stream);
        out.push_back(run(kB, kN, copied, table));
        std::vector<int32_t> host_pages;
        for (size_t i = 0; i < head.size(); ++i)
            host_pages.push_back(kv.allocate_host());
        const int host_slot = states.allocate_host();
        REQUIRE(host_slot >= 0);
        kv.copy_to_host(head, host_pages, stream);
        states.copy_to_host(snapshot, host_slot, stream);
        std::vector<int32_t> back = take_pages(kN / kPage);
        kv.copy_to_vram(host_pages, std::span(back).first(head.size()), stream);
        const int restored = states.allocate();
        states.copy_to_vram(host_slot, restored, stream);
        stream.sync();
        out.push_back(run(kB, kN, restored, back));
        for (int32_t h : host_pages)
            kv.release_host(h);
        states.release_host(host_slot);
        for (int slot : {direct, copied, restored})
            states.release(slot);
        for (int32_t p : back)
            kv.release(p);
        for (int32_t p : tail)
            kv.release(p);
        return out;
    };

    // [0, B), then [B, n) from the live state: the reference for both checks.
    const int live = states.allocate();
    const int at_end = states.allocate();
    states.reset(live, stream);
    const std::vector<int32_t> pages = take_pages(kN / kPage);
    run(0, kB, live, pages, at_end, kB);
    const std::vector<int32_t> head(pages.begin(), pages.begin() + kB / kPage);
    const std::vector<std::vector<float>> from_end = resume(at_end, head);
    const std::vector<float> ref = run(kB, kN, live, pages);
    CHECK(from_end[0] == ref);
    CHECK(from_end[1] == ref);
    CHECK(from_end[2] == ref);

    // [0, n) with the snapshot at B inside the chunk.
    const int live2 = states.allocate();
    const int inside = states.allocate();
    states.reset(live2, stream);
    const std::vector<int32_t> pages2 = take_pages(kN / kPage);
    run(0, kN, live2, pages2, inside, kB);
    const std::vector<int32_t> head2(pages2.begin(), pages2.begin() + kB / kPage);
    const std::vector<std::vector<float>> from_inside = resume(inside, head2);
    CHECK(from_inside[1] == from_inside[0]);
    CHECK(from_inside[2] == from_inside[0]);
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        num += double(from_inside[0][i] - ref[i]) * double(from_inside[0][i] - ref[i]);
        den += double(ref[i]) * double(ref[i]);
    }
    const double rel_rms = std::sqrt(num / den);
    std::printf("[engine_parity] snapshot inside a 448-token chunk vs [0, 256) then [256, 448): logits rel-RMS %.3e\n",
                rel_rms);
    CHECK(rel_rms < 0.25);
}
