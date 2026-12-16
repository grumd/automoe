// Decode benchmark: loads the model as automoe_kld does, prefills the first --depth tokens of
// tools/bench/prompts/corpus.txt, then greedy-decodes --tokens tokens one at a time. Standalone, so the automoe
// binary gets no flags.
//
// Usage: automoe_decode --model <gguf> [--ple <engram.gguf>] [--depth N] [--tokens N] [--device D]
//                       [--cache-mib N | --engine]
// --cache-mib sets the VRAM expert cache; the default is the cache floor. --engine runs the same request through
// Engine with the default reserves (VRAM 0, RAM 2048 MiB) and its memory plan, timing tokens as they
// arrive on the channel.

#include "../support/ram_budget.h"
#include "base/cpu.h"
#include "base/time.h"
#include "engine/engine.h"
#include "gguf/gguf.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"
#include "kernels/sampler.h"
#include "model/qwen4/qwen4.h"
#include "model/qwen4/qwen4_loader.h"
#include "runtime/moe.h"
#include "runtime/kv_pool.h"
#include "runtime/row_store.h"
#include "runtime/state_slots.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <clocale>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kChunk = 2048; // prefill chunk, and the MoeExecutor's max_tokens
constexpr int kPageTokens = 64;

template <typename T>
T must(am::Result<T> r, const char* what) {
    if (!r) {
        std::fprintf(stderr, "error: %s: %s\n", what, r.error().message.c_str());
        std::exit(1);
    }
    return std::move(r).value();
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// The request through Engine: one greedy request with no stop tokens, timed as its tokens reach this thread.
int run_engine(const am::GgufModel& gguf, int device, const std::vector<int32_t>& prompt, int n_gen, int depth) {
    am::Engine engine = must(am::Engine::create(gguf, am::qwen4_loader(), {.device = device, .keep_free_ram_bytes = uint64_t(2048) << 20}),
                             "Engine::create");
    const am::MemoryPlan plan = engine.memory_plan();
    std::thread runner([&] { engine.run(); });
    const int64_t t_start = am::now_ns();
    auto ch = engine.submit(
        {.prompt = prompt, .sampling = {}, .max_tokens = n_gen, .images = {}, .image_spans = {}, .stop_tokens = {}});
    std::vector<int64_t> t_tok; // when each generated token reached this thread
    std::optional<am::Finish> finish;
    while (!finish) {
        am::Channel::Events ev = ch->read(std::chrono::milliseconds(1000));
        const int64_t now = am::now_ns();
        t_tok.insert(t_tok.end(), ev.tokens.size(), now);
        finish = ev.finish;
    }
    engine.stop();
    runner.join();
    if (finish->reason != am::FinishReason::Length || int(t_tok.size()) != n_gen) {
        std::fprintf(stderr, "error: the request finished with %zu of %d tokens: %s\n", t_tok.size(), n_gen,
                     finish->error.c_str());
        return 1;
    }
    std::vector<double> step_ms;
    for (size_t i = 1; i < t_tok.size(); ++i)
        step_ms.push_back(double(t_tok[i] - t_tok[i - 1]) * 1e-6);
    const double decode_s = double(t_tok.back() - t_tok.front()) * 1e-9;
    std::printf(
        "automoe_decode: engine, depth %d (%zu prompt tokens), %d generated tokens, device %d, cache %llu MiB\n", depth,
        prompt.size(), n_gen, device, (unsigned long long)(plan.cache >> 20));
    std::printf("prefill: %.1f ms\n", double(t_tok.front() - t_start) * 1e-6);
    std::printf("decode: %.2f tok/s, median step %.3f ms\n", double(n_gen - 1) / decode_s, median(step_ms));
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::setlocale(LC_NUMERIC, "C");

    std::string model_path;
    std::string ple_path;
    int depth = 0;
    int n_gen = 256;
    int device = 0;
    size_t cache_mib = 0;
    bool engine = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "error: %s requires a value\n", a.c_str());
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--model")
            model_path = need();
        else if (a == "--ple")
            ple_path = need();
        else if (a == "--depth")
            depth = std::stoi(need());
        else if (a == "--tokens")
            n_gen = std::stoi(need());
        else if (a == "--device")
            device = std::stoi(need());
        else if (a == "--cache-mib")
            cache_mib = std::stoull(need());
        else if (a == "--engine")
            engine = true;
        else {
            std::fprintf(stderr, "error: unknown flag %s\n", a.c_str());
            return 1;
        }
    }
    if (model_path.empty() || depth < 0 || n_gen < 2 || (engine && cache_mib > 0)) {
        std::fprintf(stderr,
                     "usage: %s --model <gguf> [--ple <engram.gguf>] [--depth N] [--tokens N >= 2] "
                     "[--device D] [--cache-mib N | --engine]\n",
                     argv[0]);
        return 1;
    }

    std::vector<std::string> paths{model_path};
    if (!ple_path.empty())
        paths.push_back(ple_path);
    am::gpu::set_device(device);
    if (auto st = am::kernels::init(); !st) {
        std::fprintf(stderr, "error: kernels::init: %s\n", st.error().message.c_str());
        return 1;
    }
    const am::GgufModel gguf = must(am::GgufModel::open(paths), "GgufModel::open");
    const am::Tokenizer tok = must(am::Tokenizer::from_gguf(gguf), "Tokenizer::from_gguf");

    // The prompt: the corpus' first max(depth, 1) tokens (depth 0 still needs one token to start from).
    const std::string corpus_path = std::string(AUTOMOE_SOURCE_DIR) + "/tools/bench/prompts/corpus.txt";
    std::ifstream f(corpus_path, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    std::vector<int32_t> tokens = tok.encode(ss.str(), false);
    const int n_prompt = std::max(depth, 1);
    if (!f || int64_t(tokens.size()) < n_prompt) {
        std::fprintf(stderr, "error: %s holds %zu tokens, need %d\n", corpus_path.c_str(), tokens.size(), n_prompt);
        return 1;
    }
    tokens.resize(size_t(n_prompt));
    if (engine)
        return run_engine(gguf, device, tokens, n_gen, depth);

    am::Qwen4 q = must(am::Qwen4::load(gguf, device), "Qwen4::load");
    const am::Qwen4Config& c = q.config();
    const am::CpuInfo cpu = am::detect_cpu();
    am::ExpertStore store =
        must(am::ExpertStore::load(q.moe_layers(), cpu, am::test::default_ram_budget()), "ExpertStore::load");
    const size_t cache_bytes = cache_mib > 0 ? cache_mib << 20 : am::MoeExecutor::cache_floor_bytes(store);
    am::MoeExecutor moe = must(am::MoeExecutor::create(store, device, kChunk, cache_bytes), "MoeExecutor::create");
    const int n_pages = (n_prompt + n_gen + kPageTokens - 1) / kPageTokens;
    am::KvPool kv = must(am::KvPool::create(device, c.kv_geometry(kPageTokens), n_pages), "KvPool::create");
    am::StateSlots states = must(am::StateSlots::create(device, c.state_layout(), 1), "StateSlots::create");
    if (auto st = q.reserve({.max_tokens = kChunk,
                             .max_seqs = 1,
                             .max_context = int64_t(n_pages) * kPageTokens,
                             .max_logit_rows = 1,
                             .page_tokens = kPageTokens});
        !st) {
        std::fprintf(stderr, "error: Qwen4::reserve: %s\n", st.error().message.c_str());
        return 1;
    }
    std::optional<am::RowStore> ple_rows;
    if (q.weights().global.ple_table != nullptr) {
        const std::string& file = gguf.files()[size_t(q.weights().global.ple_table->file_index)];
        const int io_threads = std::max(1, std::min(int(cpu.physical_core_cpus.size()), 4));
        ple_rows.emplace(must(am::RowStore::open(*q.weights().global.ple_table, file, io_threads), "RowStore::open"));
    }
    const am::gpu::Stream stream = must(am::gpu::Stream::create(device), "Stream::create");
    am::gpu::PinnedBuffer next_id = must(am::gpu::PinnedBuffer::create(sizeof(int32_t)), "PinnedBuffer::create");
    auto* next_host = static_cast<int32_t*>(next_id.host());

    const int slot = states.allocate();
    std::vector<int32_t> pages;
    for (int p = 0; p < n_pages; ++p)
        pages.push_back(kv.allocate());
    const am::ModelRuntime rt{.moe = &moe, .kv = &kv, .states = &states, .ple_rows = ple_rows ? &*ple_rows : nullptr};
    states.reset(slot, stream);
    stream.sync();

    // One forward over tokens[start, start + n); with `sample`, the greedy pick of its last token is appended.
    const auto step = [&](int64_t start, int n, bool sample) {
        // PLE n-gram predecessors, oldest first; -1 before the sequence start.
        std::vector<int32_t> prev;
        for (int64_t p = start - (c.ple_ngram - 1); start > 0 && p < start; ++p)
            prev.push_back(p < 0 ? -1 : tokens[size_t(p)]);
        am::StepPlan plan;
        plan.tokens = std::span(tokens).subspan(size_t(start), size_t(n));
        plan.seqs = {{
            .state_slot = slot,
            .first_token = 0,
            .n_tokens = n,
            .start_pos = start,
            .kv_pages = std::span(pages).subspan(0, size_t((start + n + kPageTokens - 1) / kPageTokens)),
            .ple_prev_tokens = prev,
        }};
        const float* logits = must(q.forward(plan, rt, stream.get()), "Qwen4::forward");
        if (sample)
            am::kernels::sample_greedy(logits, 1, c.n_vocab, static_cast<int32_t*>(next_id.device_ptr()), stream.get());
        stream.sync();
        if (sample)
            tokens.push_back(*next_host);
    };

    tokens.reserve(size_t(n_prompt + n_gen));
    const int64_t t_start = am::now_ns();
    for (int64_t b = 0; b < n_prompt; b += kChunk)
        step(b, int(std::min<int64_t>(kChunk, n_prompt - b)), b + kChunk >= n_prompt);
    const am::MoeCacheStats before = moe.stats(stream.get());
    std::vector<int64_t> t_tok{am::now_ns()}; // when each generated token reached the host
    for (int i = 1; i < n_gen; ++i) {
        step(int64_t(tokens.size()) - 1, 1, true);
        t_tok.push_back(am::now_ns());
    }
    const am::MoeCacheStats after = moe.stats(stream.get());

    std::vector<double> step_ms;
    for (size_t i = 1; i < t_tok.size(); ++i)
        step_ms.push_back(double(t_tok[i] - t_tok[i - 1]) * 1e-6);
    const double decode_s = double(t_tok.back() - t_tok.front()) * 1e-9;
    std::printf("automoe_decode: depth %d (%d prompt tokens), %d generated tokens, device %d, cache %zu MiB\n", depth,
                n_prompt, n_gen, device, cache_bytes >> 20);
    std::printf("prefill: %.1f ms\n", double(t_tok.front() - t_start) * 1e-6);
    std::printf("decode: %.2f tok/s, median step %.3f ms\n", double(n_gen - 1) / decode_s, median(step_ms));

    // Hit rate over the decode steps: 1 - misses / distinct experts routed, per pool and overall.
    std::vector<uint64_t> active(after.pools.size()), misses(after.pools.size());
    for (size_t l = 0; l < after.layers.size(); ++l) {
        if (after.layers[l].pool < 0)
            continue;
        active[size_t(after.layers[l].pool)] += after.layers[l].active - before.layers[l].active;
        misses[size_t(after.layers[l].pool)] += after.layers[l].misses - before.layers[l].misses;
    }
    uint64_t all_active = 0, all_misses = 0;
    for (size_t p = 0; p < after.pools.size(); ++p) {
        std::printf("hit rate: pool %s (%d slots, %d experts): %.2f%%\n", after.pools[p].layout.c_str(),
                    after.pools[p].slots, after.pools[p].experts,
                    100.0 * (1.0 - double(misses[p]) / double(active[p])));
        all_active += active[p];
        all_misses += misses[p];
    }
    std::printf("hit rate: overall %.2f%%\n", 100.0 * (1.0 - double(all_misses) / double(all_active)));
    return 0;
}
