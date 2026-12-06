#include "engine/engine.h"

#include "base/cpu.h"
#include "base/host_memory.h"
#include "base/log.h"
#include "base/time.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"
#include "model/qwen4.h"
#include "runtime/moe.h"
#include "runtime/state.h"

#include <algorithm>
#include <cstddef>
#include <deque>
#include <format>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace am {

namespace {

// A multiple of the indexer's compress ratio, and the x64 boundary GDN snapshots use (ARCHITECTURE.md 4).
constexpr int kPageTokens = 64;
constexpr size_t kAlign = 256;

double gib(int64_t bytes) {
    return double(bytes) / double(1ll << 30);
}

double mib(int64_t bytes) {
    return double(bytes) / double(1ll << 20);
}

size_t align_up(size_t n) {
    return (n + kAlign - 1) / kAlign * kAlign;
}

// The sampler's device buffers for up to n_seqs sequences: their parameters, then its workspace.
size_t sampler_bytes(int n_seqs, int64_t n_vocab) {
    return align_up(size_t(n_seqs) * sizeof(kernels::SamplingParams)) +
           align_up(kernels::sample_workspace_bytes(n_seqs, n_vocab));
}

struct Pending {
    Request request;
    std::shared_ptr<Channel> channel;
};

struct Sequence {
    std::shared_ptr<Channel> channel;
    Request request;
    std::vector<int32_t> tokens; // the prompt, then every sampled token
    int n_prompt = 0;
    int64_t n_done = 0; // tokens whose KV and state are written
    int n_generated = 0;
    int slot = -1;
    std::vector<int32_t> pages;
    bool done = false;

    bool prefilling() const { return n_done < n_prompt; }
};

} // namespace

struct Engine::Impl {
    // Set by create(), read-only afterwards.
    int device = 0;
    MemoryPlan plan;
    int64_t n_vocab = 0;
    int n_prev = 0; // PLE n-gram predecessors per token
    int max_step_tokens = 0;
    std::string dump_dir; // --debug dump: served steps only, not the warm-up
    std::optional<Qwen4> model;
    std::optional<ExpertStore> store;
    std::optional<RowStore> ple_rows;
    std::optional<KvPool> kv;
    std::optional<StateSlots> states;
    std::optional<MoeExecutor> moe; // after store, which it points into
    std::optional<gpu::Stream> stream;
    std::optional<gpu::Event> step_done;
    std::optional<gpu::DeviceBuffer> sampler_dev;  // [max_seqs] params, then the sampler workspace
    std::optional<gpu::PinnedBuffer> sampler_host; // [max_seqs] params staging, then [max_seqs] sampled ids (mapped)
    kernels::SamplingParams* params_dev = nullptr;
    void* sample_ws = nullptr;
    size_t sample_ws_bytes = 0;
    kernels::SamplingParams* params_host = nullptr;
    int32_t* sampled_ids = nullptr;
    bool use_graphs = false;
    std::vector<gpu::Graph> decode_graphs; // [n - 1]: a decode step of n sequences, sampling included

    // Shared with submit() and stop(), under mu.
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Pending> queue;
    bool stopping = false;

    // Engine thread only.
    std::vector<Sequence> running; // oldest first
    bool last_was_prefill = false;
    std::vector<Sequence*> step_batch;
    std::vector<int32_t> step_tokens;
    std::vector<int32_t> step_prev;
    std::vector<kernels::SamplingParams> step_params;
    StepPlan step_plan;

    ModelRuntime runtime() {
        return {.moe = &*moe, .kv = &*kv, .states = &*states, .ple_rows = ple_rows ? &*ple_rows : nullptr};
    }
    StepLimits limits(int max_seqs) const {
        return {.max_tokens = max_step_tokens,
                .max_seqs = max_seqs,
                .max_context = plan.kv_tokens,
                .max_logit_rows = max_seqs,
                .page_tokens = kPageTokens};
    }
    // Decode steps are bounded by the KV budget, not their own depth, so one graph per sequence count serves them all.
    StepShape decode_shape(int n_seqs) const {
        return {.n_seqs = n_seqs, .n_seq_tokens = 1, .max_context = plan.kv_tokens, .all_logits = false};
    }
    Status carve_sampler(int max_seqs);
    Status enqueue_step(const StepShape& shape, int n_sampled, const char* dump);
    Status capture_decode_graphs();
    Result<std::span<const int32_t>> run_step(const StepPlan& step, std::span<const kernels::SamplingParams> params,
                                              bool decode, bool served = true);
    Status warm_up();

    std::span<const int32_t> predecessors(const Sequence& s, int64_t start, int32_t* out) const;
    bool grow_pages(Sequence& s, int64_t end_pos);
    void finish(Sequence& s, FinishReason reason, std::string error = {});
    void take_token(Sequence& s, int32_t id);
    kernels::SamplingParams sampling_of(const Sequence& s) const;
    void admit(Pending p);
    void prefill_step(Sequence& s);
    void decode_step();
    void step();
    void finish_all(const std::string& error);
};

Status Engine::Impl::carve_sampler(int max_seqs) {
    AM_TRY(gpu::DeviceBuffer dev, gpu::DeviceBuffer::create(device, sampler_bytes(max_seqs, n_vocab)));
    AM_TRY(gpu::PinnedBuffer host,
           gpu::PinnedBuffer::create(align_up(size_t(max_seqs) * sizeof(kernels::SamplingParams)) +
                                     size_t(max_seqs) * sizeof(int32_t)));
    auto* d = static_cast<std::byte*>(dev.data());
    auto* h = static_cast<std::byte*>(host.host());
    const size_t params_bytes = align_up(size_t(max_seqs) * sizeof(kernels::SamplingParams));
    params_dev = reinterpret_cast<kernels::SamplingParams*>(d);
    sample_ws = d + params_bytes;
    sample_ws_bytes = dev.bytes() - params_bytes;
    params_host = reinterpret_cast<kernels::SamplingParams*>(h);
    sampled_ids = reinterpret_cast<int32_t*>(h + params_bytes);
    sampler_dev.emplace(std::move(dev));
    sampler_host.emplace(std::move(host));
    return {};
}

// The capturable part of a step: the model, then one token per sampled row, from the pinned parameters into the
// mapped id buffer. Eager steps and the decode graphs both run this.
Status Engine::Impl::enqueue_step(const StepShape& shape, int n_sampled, const char* dump) {
    AM_TRY(const float* logits, model->enqueue(shape, runtime(), stream->get(), dump));
    if (n_sampled > 0) {
        gpu::copy_async(params_dev, params_host, size_t(n_sampled) * sizeof(kernels::SamplingParams), *stream);
        kernels::sample_tokens(logits, n_sampled, n_vocab, params_dev, sampled_ids, sample_ws, sample_ws_bytes,
                               stream->get());
    }
    return {};
}

// A decode graph for every sequence count. They hold the executor's addresses, so they are captured again when it
// is replaced. The driver keeps a destroyed graph's memory for the next one (a second capture takes no more VRAM), so
// the first capture measures what the graphs cost.
Status Engine::Impl::capture_decode_graphs() {
    const bool first = decode_graphs.empty();
    decode_graphs.clear();
    const int64_t free_before = int64_t(gpu::vram_free(device));
    for (int n = 1; n <= plan.max_seqs; ++n) {
        gpu::Graph::begin_capture(*stream);
        const Status enqueued = enqueue_step(decode_shape(n), n, nullptr);
        Result<gpu::Graph> graph = gpu::Graph::end_capture(*stream);
        AM_CHECK(enqueued);
        if (!graph)
            return graph.error();
        decode_graphs.push_back(std::move(graph).value());
    }
    if (first)
        plan.graphs = uint64_t(std::max<int64_t>(0, free_before - int64_t(gpu::vram_free(device))));
    return {};
}

// One step on the engine's stream and, with params, one sampled token per sequence: the host work, then a decode
// graph's replay or the eager enqueue. Waits for the step: one sync per step.
Result<std::span<const int32_t>> Engine::Impl::run_step(const StepPlan& step,
                                                        std::span<const kernels::SamplingParams> params, bool decode,
                                                        bool served) {
    const char* dump = served && !dump_dir.empty() ? dump_dir.c_str() : nullptr;
    AM_TRY(const StepShape shape, model->prepare(step, runtime()));
    if (decode && params.size() != size_t(shape.n_seqs))
        fatal("Engine: a decode step of {} sequences samples {} rows", shape.n_seqs, params.size());
    std::copy(params.begin(), params.end(), params_host);
    Status enqueued;
    if (decode && use_graphs)
        decode_graphs[size_t(shape.n_seqs - 1)].launch(*stream, 0);
    else
        enqueued = enqueue_step(decode ? decode_shape(shape.n_seqs) : shape, int(params.size()), dump);
    model->fence_staging(stream->get());
    AM_CHECK(enqueued);
    step_done->record(*stream);
    step_done->sync();
    return std::span<const int32_t>(sampled_ids, params.size());
}

// The largest prefill chunk at position 0, then a decode step of every sequence count at the deepest positions with
// greedy and stochastic rows, through the decode graphs when they are on. So every step buffer, graph and kernel
// variant exists and the kernels' local memory is reserved before the plan is measured: it leaves no headroom.
Status Engine::Impl::warm_up() {
    const int n_seqs = plan.max_seqs;
    const int n_pages = kv->n_pages();
    std::vector<int32_t> pages(static_cast<size_t>(n_pages));
    std::iota(pages.begin(), pages.end(), 0);
    for (int slot = 0; slot < n_seqs; ++slot)
        states->reset(slot, *stream);

    const int n = std::min(plan.max_chunk, plan.kv_tokens);
    std::vector<int32_t> tokens(size_t(std::max(n, n_seqs)), 0);
    const std::vector<int32_t> prev(size_t(n_prev), 0);
    // Every filter of the stochastic path on, in every other row.
    std::vector<kernels::SamplingParams> sampling(static_cast<size_t>(n_seqs));
    for (size_t i = 0; i < sampling.size(); i += 2)
        sampling[i] = {.temperature = 1.0f, .top_k = 0, .top_p = 0.95f, .min_p = 0.05f, .seed = 1, .step = 0};

    StepPlan p;
    p.tokens = std::span(tokens).first(size_t(n));
    p.seqs = {{.state_slot = 0,
               .first_token = 0,
               .n_tokens = n,
               .start_pos = 0,
               .kv_pages = std::span(pages).first(size_t((n + kPageTokens - 1) / kPageTokens)),
               .ple_prev_tokens = {}}};
    if (auto r = run_step(p, std::span(sampling).first(1), /*decode=*/false, /*served=*/false); !r)
        return r.error();

    if (use_graphs)
        AM_CHECK(capture_decode_graphs());
    // Distinct positions, so no two sequences write the same KV row.
    for (int batch = 1; batch <= n_seqs; ++batch) {
        p.tokens = std::span(tokens).first(size_t(batch));
        p.seqs.clear();
        for (int i = 0; i < batch; ++i)
            p.seqs.push_back({.state_slot = i,
                              .first_token = i,
                              .n_tokens = 1,
                              .start_pos = plan.kv_tokens - 1 - i,
                              .kv_pages = pages,
                              .ple_prev_tokens = prev});
        if (auto r = run_step(p, std::span(sampling).first(size_t(batch)), /*decode=*/true, /*served=*/false); !r)
            return r.error();
    }
    return {};
}

std::span<const int32_t> Engine::Impl::predecessors(const Sequence& s, int64_t start, int32_t* out) const {
    if (start == 0 || n_prev == 0)
        return {};
    for (int k = 0; k < n_prev; ++k) {
        const int64_t pos = start - n_prev + k;
        out[k] = pos < 0 ? -1 : s.tokens[size_t(pos)];
    }
    return {out, size_t(n_prev)};
}

bool Engine::Impl::grow_pages(Sequence& s, int64_t end_pos) {
    while (int64_t(s.pages.size()) * kPageTokens < end_pos) {
        const int page = kv->allocate();
        if (page < 0)
            return false;
        s.pages.push_back(page);
    }
    return true;
}

void Engine::Impl::finish(Sequence& s, FinishReason reason, std::string error) {
    s.channel->finish(
        {.reason = reason, .error = std::move(error), .prompt_tokens = s.n_prompt, .completion_tokens = s.n_generated});
    for (int page : s.pages)
        kv->release(page);
    s.pages.clear();
    states->release(s.slot);
    s.done = true;
}

void Engine::Impl::take_token(Sequence& s, int32_t id) {
    s.tokens.push_back(id);
    ++s.n_generated;
    if (std::ranges::find(s.request.stop_tokens, id) != s.request.stop_tokens.end()) {
        finish(s, FinishReason::Stop);
        return;
    }
    s.channel->push(id);
    if (s.n_generated >= s.request.max_tokens)
        finish(s, FinishReason::Length);
}

// Sampling is deterministic per (seed, position): the step is the position of the token being sampled.
kernels::SamplingParams Engine::Impl::sampling_of(const Sequence& s) const {
    kernels::SamplingParams p = s.request.sampling;
    p.step = uint64_t(s.tokens.size());
    return p;
}

void Engine::Impl::admit(Pending p) {
    Sequence s;
    s.channel = std::move(p.channel);
    s.tokens = std::move(p.request.prompt);
    s.n_prompt = int(s.tokens.size());
    s.request = std::move(p.request);
    s.slot = states->allocate();
    if (s.slot < 0)
        fatal("Engine: no free state slot for an admitted request ({} running, cap {})", running.size(), plan.max_seqs);
    states->reset(s.slot, *stream);
    // No sequence outgrows the KV budget by more than its last sampled token.
    s.tokens.reserve(size_t(std::min(s.n_prompt + int64_t(s.request.max_tokens), int64_t(plan.kv_tokens) + 1)));
    running.push_back(std::move(s));
}

void Engine::Impl::prefill_step(Sequence& s) {
    const int64_t start = s.n_done;
    const int n = int(std::min<int64_t>(plan.max_chunk, s.n_prompt - start));
    if (!grow_pages(s, start + n)) {
        finish(s, FinishReason::Length);
        return;
    }
    step_prev.resize(size_t(n_prev));
    step_plan.tokens = std::span(s.tokens).subspan(size_t(start), size_t(n));
    step_plan.seqs = {{.state_slot = s.slot,
                       .first_token = 0,
                       .n_tokens = n,
                       .start_pos = start,
                       .kv_pages = s.pages,
                       .ple_prev_tokens = predecessors(s, start, step_prev.data())}};
    const bool last = start + n == s.n_prompt;
    step_params.assign(last ? 1 : 0, sampling_of(s));
    auto ids = run_step(step_plan, step_params, /*decode=*/false);
    if (!ids) {
        log_error("engine: prefill step failed: {}", ids.error().message);
        finish(s, FinishReason::Error, ids.error().message);
        return;
    }
    s.n_done += n;
    if (last)
        take_token(s, ids.value()[0]);
}

void Engine::Impl::decode_step() {
    std::vector<Sequence*>& batch = step_batch;
    batch.clear();
    for (Sequence& s : running) {
        if (s.done || s.prefilling())
            continue;
        if (!grow_pages(s, s.n_done + 1)) {
            finish(s, FinishReason::Length);
            continue;
        }
        batch.push_back(&s);
    }
    if (batch.empty())
        return;
    step_tokens.clear();
    step_prev.resize(batch.size() * size_t(n_prev));
    step_params.clear();
    step_plan.seqs.clear();
    for (size_t i = 0; i < batch.size(); ++i) {
        const Sequence& s = *batch[i];
        step_tokens.push_back(s.tokens[size_t(s.n_done)]);
        step_params.push_back(sampling_of(s));
        step_plan.seqs.push_back({.state_slot = s.slot,
                                  .first_token = int(i),
                                  .n_tokens = 1,
                                  .start_pos = s.n_done,
                                  .kv_pages = s.pages,
                                  .ple_prev_tokens = predecessors(s, s.n_done, step_prev.data() + i * size_t(n_prev))});
    }
    step_plan.tokens = step_tokens;
    auto ids = run_step(step_plan, step_params, /*decode=*/true);
    if (!ids) {
        log_error("engine: decode step failed: {}", ids.error().message);
        for (Sequence* s : batch)
            finish(*s, FinishReason::Error, ids.error().message);
        return;
    }
    for (size_t i = 0; i < batch.size(); ++i) {
        ++batch[i]->n_done;
        take_token(*batch[i], ids.value()[i]);
    }
}

// A prefill chunk of the oldest sequence still prefilling, or a decode step over every other running sequence;
// when both are waiting they alternate, so running sequences keep producing tokens during a long prefill.
void Engine::Impl::step() {
    Sequence* prefill = nullptr;
    bool decode = false;
    for (Sequence& s : running) {
        if (s.prefilling() && prefill == nullptr)
            prefill = &s;
        decode = decode || !s.prefilling();
    }
    if (prefill != nullptr && (!decode || !last_was_prefill)) {
        prefill_step(*prefill);
        last_was_prefill = true;
    } else if (decode) {
        decode_step();
        last_was_prefill = false;
    }
    std::erase_if(running, [](const Sequence& s) { return s.done; });
}

void Engine::Impl::finish_all(const std::string& error) {
    for (Sequence& s : running)
        finish(s, FinishReason::Error, error);
    running.clear();
    std::lock_guard lock(mu);
    for (Pending& p : queue)
        p.channel->finish({.reason = FinishReason::Error,
                           .error = error,
                           .prompt_tokens = int(p.request.prompt.size()),
                           .completion_tokens = 0});
    queue.clear();
}

Result<Engine> Engine::create(const GgufModel& model, const EngineOptions& options) {
    const Stopwatch timer;
    const EngineOptions& o = options;
    if (o.max_seqs < 1 || o.max_chunk < 1 || o.kv_tokens < o.max_seqs ||
        o.kv_tokens > std::numeric_limits<int>::max() - kPageTokens)
        return make_error("Engine::create: invalid limits: {} sequences, {}-token chunks, {} KV tokens", o.max_seqs,
                          o.max_chunk, o.kv_tokens);
    AM_TRY(const std::vector<gpu::DeviceInfo> devices, gpu::list_devices());
    if (o.device < 0 || o.device >= int(devices.size()))
        return make_error("Engine::create: device {} doesn't exist ({} visible)", o.device, devices.size());
    gpu::set_device(o.device);
    AM_CHECK(kernels::init());

    auto impl = std::make_unique<Impl>();
    Impl& m = *impl;
    MemoryPlan& plan = m.plan;
    m.device = o.device;
    m.dump_dir = o.dump_dir;

    // 1. Budgets. The first query creates the CUDA context, so free VRAM is measured with it, and the
    // context counts inside the budget. The driver keeps part of the free VRAM back, so "what is free" is the largest
    // allocation it grants.
    plan.vram_total = devices[size_t(o.device)].vram_total;
    plan.vram_free = gpu::vram_free(o.device);
    plan.context = gpu::context_bytes(o.device);
    plan.vram_allocatable = gpu::vram_allocatable(o.device);
    if (o.keep_free_vram_bytes >= plan.vram_total)
        return make_error("too little memory for the minimum configuration: --keep-free-vram-mib {} keeps all of "
                          "device {}'s {:.0f} MiB free",
                          o.keep_free_vram_bytes >> 20, o.device, mib(int64_t(plan.vram_total)));
    const uint64_t vram_by_reserve = plan.vram_total - o.keep_free_vram_bytes;
    const uint64_t vram_by_free = plan.context + plan.vram_allocatable;
    plan.budget = std::min(vram_by_reserve, vram_by_free);
    log_info("memory plan: VRAM budget {:.2f} GiB on device {}: total {:.2f} GiB minus --keep-free-vram-mib {} is "
             "{:.2f} GiB; the CUDA context takes {:.0f} MiB (measured: the free VRAM a second context takes); "
             "{:.2f} GiB was free after it, of which the driver grants {:.2f} GiB (measured, it keeps {:.0f} MiB); {}",
             gib(int64_t(plan.budget)), o.device, gib(int64_t(plan.vram_total)), o.keep_free_vram_bytes >> 20,
             gib(int64_t(vram_by_reserve)), mib(int64_t(plan.context)), gib(int64_t(plan.vram_free)),
             gib(int64_t(plan.vram_allocatable)), mib(int64_t(plan.vram_free - plan.vram_allocatable)),
             vram_by_reserve <= vram_by_free
                 ? "the reserve bounds it"
                 : std::format("free VRAM bounds it (context plus what the driver grants), {:.2f} GiB short (the "
                               "driver, other processes)",
                               gib(int64_t(vram_by_reserve - vram_by_free))));
    // The engine's own allocations: free VRAM at startup minus free VRAM now. The context is already in use then.
    const auto used = [&] { return int64_t(plan.vram_free) - int64_t(gpu::vram_free(o.device)); };
    const int64_t engine_budget = int64_t(plan.budget) - int64_t(plan.context);

    AM_TRY(const uint64_t ram_total, total_ram_bytes());
    if (o.keep_free_ram_bytes >= ram_total)
        return make_error("too little memory for the minimum configuration: --keep-free-ram-mib {} keeps all of the "
                          "{:.0f} MiB of RAM free",
                          o.keep_free_ram_bytes >> 20, mib(int64_t(ram_total)));
    const uint64_t ram_budget = ram_total - o.keep_free_ram_bytes;
    log_info("memory plan: RAM budget {:.2f} GiB: total {:.2f} GiB minus --keep-free-ram-mib {}, capped by what is "
             "available when the experts are pinned",
             gib(int64_t(ram_budget)), gib(int64_t(ram_total)), o.keep_free_ram_bytes >> 20);

    // 2. The model, its experts in pinned RAM and the PLE rows on disk.
    AM_TRY(Qwen4 q, Qwen4::load(model, o.device));
    m.model.emplace(std::move(q));
    const Qwen4Config& c = m.model->config();
    m.n_vocab = c.n_vocab;
    m.n_prev = std::max(0, c.ple_ngram - 1);
    plan.dense = m.model->dense_bytes();
    const CpuInfo cpu = detect_cpu();
    AM_TRY(ExpertStore store, ExpertStore::load(m.model->moe_layers(), cpu, ram_budget));
    m.store.emplace(std::move(store));
    if (const TensorInfo* table = m.model->weights().global.ple_table) {
        const int io_threads = std::max(1, int(cpu.physical_core_cpus.size()));
        AM_TRY(RowStore rows, RowStore::open(*table, model.files()[size_t(table->file_index)], io_threads));
        m.ple_rows.emplace(std::move(rows));
        log_info("engine: PLE rows read from disk by {} I/O threads (one per physical core, from CpuInfo)", io_threads);
    }

    // 3. The fixed KV budget, in whole pages.
    if (c.index_compress_ratio > 0 && kPageTokens % c.index_compress_ratio != 0)
        return make_error("Engine::create: KV pages of {} tokens are not a multiple of the compress ratio {}",
                          kPageTokens, c.index_compress_ratio);
    const int n_pages = (o.kv_tokens + kPageTokens - 1) / kPageTokens;
    plan.kv_tokens = n_pages * kPageTokens;
    plan.max_chunk = o.max_chunk;
    m.max_step_tokens = std::max(o.max_chunk, o.max_seqs);
    const KvGeometry kvg = c.kv_geometry(kPageTokens);
    AM_TRY(KvPool kv, KvPool::create(o.device, kvg, n_pages));
    m.kv.emplace(std::move(kv));
    plan.kv = uint64_t(m.kv->page_bytes()) * uint64_t(kvg.n_attn_layers) * uint64_t(n_pages);

    // 4. The expert cache at its floor while the rest is measured.
    plan.cache_floor = MoeExecutor::cache_floor_bytes(*m.store);
    AM_TRY(MoeExecutor floor_moe, MoeExecutor::create(*m.store, o.device, m.max_step_tokens, plan.cache_floor));
    m.moe.emplace(std::move(floor_moe));

    // 5. The sequence cap: the default, lowered until its state slots and step buffers fit what is left.
    const size_t state_bytes = c.state_bytes_per_slot();
    const int64_t left_for_seqs = engine_budget - used();
    const auto seq_bytes = [&](int n) -> int64_t {
        const size_t steps = m.model->step_bytes(m.limits(n));
        size_t total = 0;
        if (steps == SIZE_MAX || __builtin_mul_overflow(size_t(n), state_bytes, &total) ||
            __builtin_add_overflow(total, steps, &total) ||
            __builtin_add_overflow(total, sampler_bytes(n, m.n_vocab), &total) ||
            total > size_t(std::numeric_limits<int64_t>::max()))
            return std::numeric_limits<int64_t>::max();
        return int64_t(total);
    };
    int cap = o.max_seqs;
    while (cap >= 1 && seq_bytes(cap) > left_for_seqs)
        --cap;
    if (cap < 1)
        return make_error("too little memory for the minimum configuration: one sequence needs {:.0f} MiB of VRAM "
                          "for its state and step buffers, but {:.0f} MiB of the {:.0f} MiB budget is left after the "
                          "dense weights, the KV and the expert cache floor; lower --keep-free-vram-mib",
                          mib(seq_bytes(1)), mib(left_for_seqs), mib(int64_t(plan.budget)));
    plan.max_seqs = cap;
    log_info("engine: sequence cap {} ({}), {} KV tokens shared by all sequences ({} pages of {}), prefill chunks "
             "of up to {} tokens",
             cap,
             cap == o.max_seqs ? std::format("the {}", o.max_seqs)
                               : std::format("lowered from {}: the states and step buffers of more sequences "
                                             "don't fit next to the expert cache floor",
                                             o.max_seqs),
             plan.kv_tokens, n_pages, kPageTokens, plan.max_chunk);

    // 6. States, step buffers, the stream and the warm-up.
    AM_TRY(StateSlots states, StateSlots::create(o.device, c.state_layout(), cap));
    m.states.emplace(std::move(states));
    AM_CHECK(m.model->reserve(m.limits(cap)));
    AM_CHECK(m.carve_sampler(cap));
    AM_TRY(gpu::Stream stream, gpu::Stream::create(o.device));
    m.stream.emplace(std::move(stream));
    AM_TRY(gpu::Event done, gpu::Event::create(o.device, /*timing=*/false));
    m.step_done.emplace(std::move(done));
    m.running.reserve(size_t(cap));
    m.step_batch.reserve(size_t(cap));
    m.step_tokens.reserve(size_t(cap));
    m.step_prev.reserve(size_t(cap) * size_t(m.n_prev));
    m.step_params.reserve(size_t(cap));
    // A dump syncs inside the step, which a graph can't hold.
    m.use_graphs = o.decode_graphs && o.dump_dir.empty();
    const Stopwatch warm;
    AM_CHECK(m.warm_up());
    const double warm_ms = warm.elapsed_ms();
    const int64_t used_warm = used();

    // 7. The expert cache gets the rest of the budget: the largest whose executor, one allocation in whole
    // granularity units, fits what the warm-up left.
    const int64_t floor_cache = int64_t(m.moe->cache_bytes());
    m.moe.reset();
    const int64_t unit = int64_t(devices[size_t(o.device)].vram_granularity);
    const int64_t room = std::max<int64_t>(0, engine_budget - used()) / unit * unit;
    const auto fits = [&](size_t cache) {
        return MoeExecutor::device_bytes(*m.store, m.max_step_tokens, cache) <= size_t(room);
    };
    if (!fits(plan.cache_floor))
        return make_error("too little memory for the minimum configuration: the expert cache needs at least {:.0f} "
                          "MiB of VRAM with its tables and scratch, but {:.0f} MiB of the {:.0f} MiB budget is left "
                          "for it; lower --keep-free-vram-mib",
                          mib(int64_t(MoeExecutor::device_bytes(*m.store, m.max_step_tokens, plan.cache_floor))),
                          mib(room), mib(int64_t(plan.budget)));
    size_t lo = plan.cache_floor; // fits
    size_t hi = size_t(room) + 1; // a request above the room can't fit more slots
    while (hi - lo > 1) {
        const size_t mid = lo + (hi - lo) / 2;
        (fits(mid) ? lo : hi) = mid;
    }
    if (o.cache_bytes > 0) {
        if (o.cache_bytes < plan.cache_floor || !fits(o.cache_bytes))
            return make_error("--debug cache-mib {}: the expert cache must be between its floor {:.0f} MiB and the "
                              "{:.0f} MiB that fit the budget",
                              o.cache_bytes >> 20, mib(int64_t(plan.cache_floor)), mib(int64_t(lo)));
        lo = o.cache_bytes;
    }
    AM_TRY(MoeExecutor moe, MoeExecutor::create(*m.store, o.device, m.max_step_tokens, lo));
    m.moe.emplace(std::move(moe));
    const Stopwatch capture;
    if (m.use_graphs)
        AM_CHECK(m.capture_decode_graphs());
    const double capture_ms = capture.elapsed_ms();

    // 8. The plan as measured.
    plan.states = uint64_t(cap) * m.states->bytes_per_slot();
    plan.workspace = m.model->step_bytes(m.limits(cap)) + m.moe->scratch_bytes() + m.sampler_dev->bytes();
    plan.cache = m.moe->cache_bytes();
    const int64_t used_final = used();
    plan.unaccounted =
        used_final - int64_t(plan.dense + plan.kv + plan.states + plan.workspace + plan.graphs + plan.cache);
    plan.left = engine_budget - used_final;
    if (m.use_graphs)
        log_info("engine: decode steps replay a CUDA graph per sequence count 1..{}, captured in {:.0f} ms; prefill "
                 "chunks run eagerly",
                 cap, capture_ms);
    else
        log_info("engine: decode steps run eagerly ({})",
                 o.decode_graphs ? "--debug dump syncs inside the step" : "--debug graphs=off");
    log_info("memory plan: CUDA context {:.2f} GiB (measured, see the budget)", gib(int64_t(plan.context)));
    log_info("memory plan: dense weights {:.2f} GiB (the model's dense tensors)", gib(int64_t(plan.dense)));
    log_info("memory plan: KV {:.2f} GiB ({} tokens x {} QSA layers, the fixed budget)", gib(int64_t(plan.kv)),
             plan.kv_tokens, kvg.n_attn_layers);
    log_info("memory plan: states {:.2f} GiB ({} slots x {:.1f} MiB, one per sequence of the cap)",
             gib(int64_t(plan.states)), cap, mib(int64_t(m.states->bytes_per_slot())));
    log_info("memory plan: workspace {:.2f} GiB (step buffers for {}-token steps of up to {} sequences at context {}: "
             "{:.0f} MiB; expert tables and scratch {:.0f} MiB; sampler {:.0f} MiB)",
             gib(int64_t(plan.workspace)), m.max_step_tokens, cap, plan.kv_tokens,
             mib(int64_t(m.model->step_bytes(m.limits(cap)))), mib(int64_t(m.moe->scratch_bytes())),
             mib(int64_t(m.sampler_dev->bytes())));
    log_info("memory plan: decode graphs {:.0f} MiB (measured: free VRAM before and after their first capture)",
             mib(int64_t(plan.graphs)));
    log_info("memory plan: expert cache {:.2f} GiB ({}: {:.2f} GiB was in use after a {:.0f} ms warm-up with the cache "
             "at its {:.2f} GiB floor; floor {:.2f} GiB)",
             gib(int64_t(plan.cache)), o.cache_bytes > 0 ? "set by --debug cache-mib" : "the rest of the budget",
             gib(used_warm), warm_ms, gib(floor_cache), gib(int64_t(plan.cache_floor)));
    log_info("memory plan: unaccounted {:.0f} MiB (measured use minus the regions: kernel local memory, allocation "
             "rounding); {:.0f} MiB of the budget left free",
             mib(plan.unaccounted), mib(plan.left));
    log_info("engine: ready in {:.0f} ms", timer.elapsed_ms());
    return Engine(std::move(impl));
}

Engine::Engine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Engine::Engine(Engine&&) noexcept = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

Engine::~Engine() {
    if (impl_)
        impl_->finish_all("engine stopped");
}

const MemoryPlan& Engine::memory_plan() const {
    return impl_->plan;
}

std::shared_ptr<Channel> Engine::submit(Request request) {
    auto channel = std::make_shared<Channel>();
    const Impl& m = *impl_;
    const int prompt_tokens = int(std::min<size_t>(request.prompt.size(), std::numeric_limits<int>::max()));
    const auto reject = [&](std::string error) {
        channel->finish({.reason = FinishReason::Error,
                         .error = std::move(error),
                         .prompt_tokens = prompt_tokens,
                         .completion_tokens = 0});
        return channel;
    };
    if (request.prompt.empty())
        return reject("the prompt is empty");
    if (request.prompt.size() > size_t(m.plan.kv_tokens))
        return reject(std::format("the prompt has {} tokens, more than the {}-token context", request.prompt.size(),
                                  m.plan.kv_tokens));
    for (int32_t t : request.prompt)
        if (t < 0 || t >= m.n_vocab)
            return reject(std::format("prompt token {} is outside the vocabulary [0, {})", t, m.n_vocab));
    if (request.max_tokens < 1)
        return reject(std::format("max_tokens is {}, must be at least 1", request.max_tokens));
    {
        std::lock_guard lock(impl_->mu);
        if (impl_->stopping)
            return reject("engine stopped");
        impl_->queue.push_back({std::move(request), channel});
    }
    impl_->cv.notify_one();
    return channel;
}

void Engine::stop() {
    {
        std::lock_guard lock(impl_->mu);
        impl_->stopping = true;
    }
    impl_->cv.notify_all();
}

void Engine::run() {
    Impl& m = *impl_;
    gpu::set_device(m.device);
    for (;;) {
        std::vector<Pending> admitted;
        {
            std::unique_lock lock(m.mu);
            if (m.running.empty())
                m.cv.wait(lock, [&] { return m.stopping || !m.queue.empty(); });
            if (m.stopping)
                break;
            std::erase_if(m.queue, [](Pending& p) {
                if (!p.channel->cancelled())
                    return false;
                p.channel->finish({.reason = FinishReason::Cancelled,
                                   .error = {},
                                   .prompt_tokens = int(p.request.prompt.size()),
                                   .completion_tokens = 0});
                return true;
            });
            while (!m.queue.empty() && m.running.size() + admitted.size() < size_t(m.plan.max_seqs)) {
                admitted.push_back(std::move(m.queue.front()));
                m.queue.pop_front();
            }
        }
        for (Pending& p : admitted)
            m.admit(std::move(p));
        for (Sequence& s : m.running)
            if (s.channel->cancelled())
                m.finish(s, FinishReason::Cancelled);
        std::erase_if(m.running, [](const Sequence& s) { return s.done; });
        m.step();
    }
    m.finish_all("engine stopped");
}

} // namespace am
