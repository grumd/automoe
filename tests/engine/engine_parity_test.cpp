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
