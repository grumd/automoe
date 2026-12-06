// Engine on the reference model: one request reproduces the generation smoke output, and two
// chat requests submitted at once both answer coherently, with the memory plan at the default reserves.
#include "../gpu/gpu_test.h"
#include "../support/reference_model.h"
#include "engine/engine.h"
#include "gpu/device.h"
#include "gpu/stream.h"
#include "text/chat_template.h"
#include "text/tokenizer.h"

#include <chrono>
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
    const std::vector<std::string> paths = am::test::reference_paths();
    const am::GgufModel model = must(am::GgufModel::open(paths));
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
            must(am::Engine::create(model, {.keep_free_ram_bytes = uint64_t(2048) << 20, .autotune = false}));
        const am::MemoryPlan& plan = engine.memory_plan();
        CHECK(plan.max_seqs == 8);
        CHECK(plan.left >= 0);
        std::thread runner([&] { engine.run(); });
        const size_t free_before = am::gpu::vram_free(0);
        const uint64_t captures_before = am::gpu::Graph::capture_count();

        // 16 greedy tokens for this prompt, with no stop tokens.
        const Output smoke =
            collect(*engine.submit({.prompt = france, .sampling = {}, .max_tokens = 16, .stop_tokens = {}}));
        const std::string smoke_text = detokenize(tok, smoke.tokens);
        std::printf("[engine_parity] smoke (16 greedy tokens): \"%s\"\n", smoke_text.c_str());
        CHECK(smoke.finish.reason == am::FinishReason::Length);
        CHECK(smoke_text == "The capital of France is Paris.<|im_end|>\n<|endoftext|># 10xcms");

        // Two requests at once with different lengths: batched decode (n=2) transitioning to n=1.
        auto a = engine.submit({.prompt = france, .sampling = {}, .max_tokens = 64, .stop_tokens = {}});
        auto b = engine.submit({.prompt = planet, .sampling = {}, .max_tokens = 32, .stop_tokens = {}});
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
        am::Engine eager = must(am::Engine::create(model, {.keep_free_vram_bytes = uint64_t(1024) << 20,
                                                           .keep_free_ram_bytes = uint64_t(2048) << 20,
                                                           .decode_graphs = false,
                                                           .autotune = false}));
        std::thread runner([&] { eager.run(); });
        auto a = eager.submit({.prompt = france, .sampling = {}, .max_tokens = 64, .stop_tokens = {}});
        auto b = eager.submit({.prompt = planet, .sampling = {}, .max_tokens = 32, .stop_tokens = {}});
        CHECK(collect(*a).tokens == graph_a);
        CHECK(collect(*b).tokens == graph_b);
        eager.stop();
        runner.join();
    }
}

// The prefix cache changes which positions a prompt computes, not the answer. Both sessions are 5 agent-like
// turns after a long system prompt; the cache-on run picks the replies, so both runs read the same prompts.
// - Exact: one-page chunks and replies left out of the next prompt. Every reuse point is then a chunk boundary of the
//   cache-off run too, so both runs take the same steps and must give bit-identical tokens.
// - Realistic: the default chunking and the replies re-rendered through the chat template. The cache-on run computes
//   each prompt as [P, n) instead of [0, n) and resumes from decode snapshots, and end-to-end logits depend on the
//   step schedule (layer_parity accepts rel-RMS < 0.25 between chunked and single-shot runs), so a reply may diverge at
//   a near-tie. It only reports.
TEST_CASE("engine on UD-Q4_K_XL: 5-turn agent-like sessions with the prefix cache on and off") {
    const std::vector<std::string> paths = am::test::reference_paths();
    const am::GgufModel model = must(am::GgufModel::open(paths));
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
        return must(am::Engine::create(model, {.keep_free_vram_bytes = uint64_t(1024) << 20,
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
            outs.push_back(collect(*engine.submit(
                {.prompt = prompt_of(turn, outs), .sampling = {}, .max_tokens = kReply, .stop_tokens = stops})));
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
                  (turn == 0 ? 0 : int(prompts[size_t(turn - 1)].size()) / 64 * 64));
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
