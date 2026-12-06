#include "engine/engine.h"

#include "base/cpu.h"
#include "base/host_memory.h"
#include "base/log.h"
#include "base/time.h"
#include "engine/prefix_cache.h"
#include "gpu/device.h"
#include "gpu/doorbell.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"
#include "model/qwen4.h"
#include "runtime/cpu_moe.h"
#include "runtime/moe.h"
#include "runtime/ple_hash.h"
#include "runtime/state.h"
#include "runtime/tuner.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <deque>
#include <format>
#include <limits>
#include <map>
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
// Prefix cache policy (Lowtide scheduler/cache.py): prefixes the last 4 admissions touched are evicted last, and a
// decoding sequence keeps its latest 2 snapshots in ping-pong slots until it finishes.
constexpr int kKeepRequests = 4;
constexpr int kDecodeSnapshotSlots = 2;
// Short decode graph bucket: avoids paying 500k+ indexer early-exit block-launch overhead at shallow depths.
constexpr int kShortGraphContext = 65536;
constexpr size_t kAlign = 256;
// Watchdog timeout for async PLE I/O doorbell waits (ARCHITECTURE.md 9).
constexpr std::chrono::milliseconds kPleWatchdogTimeout = std::chrono::seconds(10);

double gib(int64_t bytes) {
    return double(bytes) / double(1ll << 30);
}

double mib(int64_t bytes) {
    return double(bytes) / double(1ll << 20);
}

size_t align_up(size_t n) {
    return (n + kAlign - 1) / kAlign * kAlign;
}

size_t ceil_div(size_t a, size_t b) {
    return a == 0 ? 0 : (a - 1) / b + 1;
}

int64_t floor_page(int64_t tokens) {
    return tokens / kPageTokens * kPageTokens;
}

int pages_for(int64_t tokens) {
    return int((tokens + kPageTokens - 1) / kPageTokens);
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
    uint64_t id = 0;
    std::shared_ptr<Channel> channel;
    Request request;
    std::vector<int32_t> tokens; // the prompt, then every sampled token
    int n_prompt = 0;
    int64_t n_done = 0; // tokens whose KV and state are written
    int n_generated = 0;
    int slot = -1;
    std::vector<int32_t> pages; // the page table: [0, cached_pages) the cache's or in dup_pages, then private
    bool done = false;
    // Prefix cache (ARCHITECTURE.md 4). The sequence locks the deepest cached node it reads through, which ends at
    // cached_pages pages; dup_pages are its own copies of pages the cache got from another sequence first.
    PrefixCache::Node* lock = nullptr;
    int cached_tokens = 0; // reused at admission (Finish::cached_tokens)
    int cached_pages = 0;
    std::vector<int32_t> dup_pages;
    int prefill_slot = -1; // receives the state at a chunk's last page boundary, then goes to the cache
    std::array<int, kDecodeSnapshotSlots> decode_slot{-1, -1};
    std::array<int64_t, kDecodeSnapshotSlots> decode_pos{0, 0};
    int next_decode = 0;

    bool prefilling() const { return n_done < n_prompt; }
};

struct PleReadAhead {
    bool valid = false;
    bool in_flight = false;
    uint64_t seq_id = 0;
    int64_t start_pos = 0;
    int n_tokens = 0;
    int buf_idx = 0;
};

struct NextPleAhead {
    const Sequence* seq = nullptr;
    int64_t start_pos = 0;
    int n_tokens = 0;
    int buf_idx = 0;
};

} // namespace

struct Engine::Impl {
    // Set by create(), read-only afterwards.
    int device = 0;
    MemoryPlan plan;
    int64_t n_vocab = 0;
    int n_prev = 0; // PLE n-gram predecessors per token
    int concurrent_max_chunk = 0;
    int prefill_max_tokens = 0;
    int kv_step_pages = 0;
    int initial_kv_pages = 0;
    size_t cache_cap_bytes = 0; // 0 = uncapped (up to moe->max_cache_bytes()); >0 = --debug cache-mib
    std::string dump_dir;       // --debug dump: served steps only, not the warm-up
    // Declaration order matters: model, kv, states, moe hold VirtualBuffers into chunk_pool and must be destroyed
    // before it.
    std::optional<gpu::ChunkPool> chunk_pool;
    std::optional<Qwen4> model;
    std::optional<ExpertStore> store;
    std::optional<CpuMoePool> cpu_pool; // after store, before moe (~MoeExecutor unbinds before ~CpuMoePool)
    // ple_ready and ple_ahead_buf outlive ple_rows so ~RowStore() joins I/O workers before freeing them.
    std::optional<gpu::Doorbell> ple_ready;
    std::array<std::optional<gpu::PinnedBuffer>, 2> ple_ahead_buf;
    std::optional<RowStore> ple_rows;
    std::optional<KvPool> kv;
    std::optional<StateSlots> states;
    std::optional<PrefixCache> cache; // nullopt with --debug prefix-cache=off
    std::optional<MoeExecutor> moe;   // after store, cpu_pool, and chunk_pool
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
    std::vector<int> graph_buckets;              // ascending max_context buckets, ending with max_context
    std::vector<gpu::Graph> decode_graphs;       // plain arm: [bucket * max_seqs + (n - 1)]
    std::vector<gpu::Graph> decode_split_graphs; // CPU-split arm: [bucket * max_seqs + (n - 1)]
    std::atomic<float> decode_share_cfg{-1.0f};  // < 0 = plain arm; [0, 1] = CPU-split fetch share (when locked)
    std::atomic<bool> tune_decode{false};        // true while decode share is tuned online by ShareTuner
    float applied_decode_share = -1.0f;          // last share uploaded to device (engine thread only)
    bool routed_use_cpu = true;                  // whether routed prefill splits least-routed misses to CPU
    bool tune_routed = false;                    // true while routed prefill share follows cache residency
    bool tune_cutoff = false;                    // true while prefill stream cutoff is tuned online by CutoffTuner
    std::optional<HostProfile> host_profile;
    int decode_seed_index = ShareTuner::kPlainIndex;
    std::map<std::pair<int, int>, ShareTuner> share_tuners; // keyed by (batch_size, verify_width)
    std::optional<CutoffTuner> cutoff_tuner;
    size_t last_tuned_cache_bytes = 0;

    ShareTuner& share_tuner_for(int batch_size, int verify_width = 1) {
        auto [it, inserted] = share_tuners.try_emplace({batch_size, verify_width}, decode_seed_index);
        (void)inserted;
        return it->second;
    }

    // Shared with submit(), stop(), and elastic_snapshot(), under mu.
    mutable std::mutex mu;
    std::condition_variable cv;
    std::deque<Pending> queue;
    bool stopping = false;
    ElasticSnapshot snapshot;

    // Engine thread only.
    uint64_t ple_seq = 0;
    uint64_t next_seq_id = 0;
    PleReadAhead ple_ahead;
    std::vector<int32_t> ahead_prev;
    std::vector<Sequence> running; // oldest first
    bool last_was_prefill = false;
    int cur_prefill_tokens = 0;
    bool cur_prefill_streamed = false;
    std::vector<Sequence*> step_batch;
    std::vector<int32_t> step_tokens;
    std::vector<int32_t> step_prev;
    std::vector<kernels::SamplingParams> step_params;
    StepPlan step_plan;

    ModelRuntime runtime(uint64_t ple_wait_seq = 0, const void* ple_prefetched_raw = nullptr) {
        return {.moe = &*moe,
                .kv = &*kv,
                .states = &*states,
                .ple_rows = ple_rows ? &*ple_rows : nullptr,
                .ple_ready = (ple_ready && ple_wait_seq > 0) ? &*ple_ready : nullptr,
                .ple_wait_seq = ple_wait_seq,
                .ple_prefetched_raw = ple_prefetched_raw};
    }
    StepLimits decode_limits(int max_seqs, int max_context) const {
        return {.max_tokens = max_seqs,
                .max_seqs = max_seqs,
                .max_context = max_context,
                .max_logit_rows = max_seqs,
                .page_tokens = kPageTokens};
    }
    StepLimits prefill_limits(int max_tokens, int max_context) const {
        return {.max_tokens = max_tokens,
                .max_seqs = 1,
                .max_context = max_context,
                .max_logit_rows = 1,
                .page_tokens = kPageTokens};
    }
    StepShape decode_shape(int n_seqs, int max_context) const {
        return {.n_seqs = n_seqs, .n_seq_tokens = 1, .max_context = max_context, .all_logits = false};
    }
    Status carve_sampler(int max_seqs);
    Status enqueue_step(const StepShape& shape, int n_sampled, const char* dump, const ModelRuntime& rt);
    Status capture_decode_graphs(int max_context);
    Status drain_ple_ahead();
    void cancel_ple_ahead();
    void start_ple_ahead(const NextPleAhead& next);
    Result<std::span<const int32_t>> run_step(const StepPlan& step, std::span<const kernels::SamplingParams> params,
                                              bool decode, int max_context, bool served = true,
                                              const void* ple_prefetched_raw = nullptr,
                                              const NextPleAhead* next_ahead = nullptr);
    Status warm_up(int max_context, int warm_prefill, bool warm_stream);

    size_t cache_target_for_chunks(size_t budget_chunks) const;
    size_t prefill_workspace_chunks(int chunk_tokens, bool streamed) const;
    int choose_prefill_chunk(int64_t start, int64_t end, bool others_decoding, bool& out_streamed,
                             bool allow_probe = false);
    Status prepare_prefill_workspace(int chunk_tokens, bool streamed);
    void return_prefill_workspace();
    void record_snapshot();
    bool ensure_elastic_capacity(int needed_pages, int needed_slots);
    bool make_room(int pages, int slots);
    int take_slot();
    void give_back(const PrefixCache::Evicted& e);
    void cache_snapshot(Sequence& s, int64_t tokens, int& slot);
    void snapshot_decode(Sequence& s);
    void shrink_at_idle();

    std::span<const int32_t> predecessors(const Sequence& s, int64_t start, int32_t* out) const;
    bool grow_pages(Sequence& s, int64_t end_pos);
    void finish(Sequence& s, FinishReason reason, std::string error = {});
    void take_token(Sequence& s, int32_t id);
    kernels::SamplingParams sampling_of(const Sequence& s) const;
    void admit(Pending p, PrefixCache::Match hit);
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
Status Engine::Impl::enqueue_step(const StepShape& shape, int n_sampled, const char* dump, const ModelRuntime& rt) {
    AM_TRY(const float* logits, model->enqueue(shape, rt, stream->get(), dump));
    if (n_sampled > 0) {
        gpu::copy_async(params_dev, params_host, size_t(n_sampled) * sizeof(kernels::SamplingParams), *stream);
        kernels::sample_tokens(logits, n_sampled, n_vocab, params_dev, sampled_ids, sample_ws, sample_ws_bytes,
                               stream->get());
    }
    return {};
}

// Decode graphs for every (context bucket, sequence count). They hold the VirtualBuffers' fixed addresses, so they
// stay valid across elastic resizes. The driver keeps a destroyed graph's memory for the next one, so the first
// capture measures what the graphs cost.
Status Engine::Impl::capture_decode_graphs(int max_context) {
    const bool first = plan.graphs == 0 && decode_graphs.empty();
    decode_graphs.clear();
    decode_split_graphs.clear();
    graph_buckets.clear();
    if (max_context > kShortGraphContext)
        graph_buckets.push_back(kShortGraphContext);
    graph_buckets.push_back(max_context);

    // Placeholder seq 1 for doorbell wait nodes; Graph::launch patches them to each step's monotonic seq.
    const ModelRuntime capture_rt = runtime(ple_ready ? 1 : 0, nullptr);
    const int64_t free_before = int64_t(gpu::vram_free(device));
    auto capture_arm = [&](bool split, std::vector<gpu::Graph>& out_graphs) -> Status {
        moe->set_decode_use_cpu(split);
        if (split)
            moe->begin_decode_step(1, /*use_cpu=*/false);
        for (int bucket_ctx : graph_buckets) {
            for (int n = 1; n <= plan.max_seqs; ++n) {
                gpu::Graph::begin_capture(*stream);
                const Status enqueued = enqueue_step(decode_shape(n, bucket_ctx), n, nullptr, capture_rt);
                Result<gpu::Graph> graph = gpu::Graph::end_capture(*stream);
                AM_CHECK(enqueued);
                if (!graph)
                    return graph.error();
                out_graphs.push_back(std::move(graph).value());
            }
        }
        return {};
    };
    moe->set_routed_use_cpu(false);
    moe->set_prefill_streamed(false);
    AM_CHECK(capture_arm(false, decode_graphs));
    if (cpu_pool.has_value())
        AM_CHECK(capture_arm(true, decode_split_graphs));
    moe->set_decode_use_cpu(false);
    moe->set_routed_use_cpu(routed_use_cpu);
    if (first)
        plan.graphs = uint64_t(std::max<int64_t>(0, free_before - int64_t(gpu::vram_free(device))));
    return {};
}

Status Engine::Impl::drain_ple_ahead() {
    if (!ple_ahead.in_flight)
        return {};
    ple_ahead.in_flight = false;
    Status st = ple_rows->wait_async(kPleWatchdogTimeout);
    if (!st)
        ple_ahead.valid = false;
    return st;
}

void Engine::Impl::cancel_ple_ahead() {
    if (ple_ahead.in_flight) {
        if (Status st = drain_ple_ahead(); !st)
            log_warn("engine: PLE read-ahead drain failed: {}", st.error().message);
    }
    ple_ahead.valid = false;
}

void Engine::Impl::start_ple_ahead(const NextPleAhead& next) {
    if (!ple_rows || next.seq == nullptr || next.n_tokens <= 0)
        return;
    const Qwen4Config& c = model->config();
    const int64_t n_heads = c.ple_n_heads();
    const size_t need_bytes = size_t(prefill_max_tokens) * size_t(n_heads) * size_t(ple_rows->row_bytes());
    auto& buf = ple_ahead_buf[size_t(next.buf_idx)];
    if (!buf) {
        auto created = gpu::PinnedBuffer::create(need_bytes);
        if (!created) {
            log_warn("engine: PLE read-ahead buffer allocation ({:.1f} MiB) failed: {}", mib(int64_t(need_bytes)),
                     created.error().message);
            return;
        }
        buf.emplace(std::move(created).value());
    }
    const PleHashConfig hcfg{
        .ngram_size = c.ple_ngram,
        .heads_per_ngram = c.ple_heads_per_ngram,
        .eos_token_id = c.ple_eos_token,
        .multipliers = c.ple_multipliers,
        .head_vocab_sizes = c.ple_head_vocab,
        .head_offsets = c.ple_head_offsets,
    };
    std::vector<int64_t> row_ids(size_t(next.n_tokens) * size_t(n_heads));
    ahead_prev.resize(size_t(n_prev));
    const auto tok_span = std::span(next.seq->tokens).subspan(size_t(next.start_pos), size_t(next.n_tokens));
    const auto prev_span = predecessors(*next.seq, next.start_pos, ahead_prev.data());
    if (Status st = ple_hash_tokens(hcfg, tok_span, prev_span, row_ids); !st) {
        log_warn("engine: PLE read-ahead hash failed: {}", st.error().message);
        return;
    }
    if (Status st = ple_rows->start_async(std::move(row_ids), buf->host(), nullptr, 0); !st) {
        log_warn("engine: PLE read-ahead start failed: {}", st.error().message);
        return;
    }
    ple_ahead = {.valid = true,
                 .in_flight = true,
                 .seq_id = next.seq->id,
                 .start_pos = next.start_pos,
                 .n_tokens = next.n_tokens,
                 .buf_idx = next.buf_idx};
}

// One step on the engine's stream and, with params, one sampled token per sequence: the host work (and async PLE
// dispatch), then a decode graph's replay or the eager enqueue. Overlaps PLE I/O with layers before the PLE layer,
// and optionally starts the next prefill chunk's PLE read-ahead while the GPU finishes the current chunk.
Result<std::span<const int32_t>> Engine::Impl::run_step(const StepPlan& step,
                                                        std::span<const kernels::SamplingParams> params, bool decode,
                                                        int max_context, bool served, const void* ple_prefetched_raw,
                                                        const NextPleAhead* next_ahead) {
    const char* dump = served && !dump_dir.empty() ? dump_dir.c_str() : nullptr;
    const bool async_ple = ple_rows.has_value() && ple_prefetched_raw == nullptr;
    if (async_ple) {
        if (Status st = drain_ple_ahead(); !st)
            log_warn("engine: PLE read-ahead drain failed: {}", st.error().message);
    }
    const Stopwatch step_sw;
    const uint64_t seq = ++ple_seq;
    const uint64_t wait_seq = async_ple ? seq : 0;
    const ModelRuntime rt = runtime(wait_seq, ple_prefetched_raw);
    AM_TRY(const StepShape shape, model->prepare(step, rt));
    if (decode && params.size() != size_t(shape.n_seqs))
        fatal("Engine: a decode step of {} sequences samples {} rows", shape.n_seqs, params.size());
    std::copy(params.begin(), params.end(), params_host);

    const bool active_decode_tuner =
        decode && served && cpu_pool.has_value() && tune_decode.load(std::memory_order_acquire) && dump == nullptr;
    float chosen_share = decode_share_cfg.load(std::memory_order_acquire);
    if (active_decode_tuner) {
        const std::optional<float> arm = share_tuner_for(shape.n_seqs, 1).arm();
        chosen_share = arm.has_value() ? *arm : -1.0f;
    }
    const bool use_cpu = decode && cpu_pool.has_value() && chosen_share >= 0.0f && dump == nullptr;
    const bool prefill_routed_cpu =
        !decode && cpu_pool.has_value() && routed_use_cpu && dump == nullptr && !cur_prefill_streamed;
    moe->set_prefill_streamed(!decode && cur_prefill_streamed);
    if (use_cpu && chosen_share != applied_decode_share) {
        moe->set_decode_fetch_share(chosen_share, stream->get());
        applied_decode_share = chosen_share;
    }
    moe->begin_decode_step(seq, use_cpu || prefill_routed_cpu);

    Status enqueued;
    if (decode && use_graphs) {
        size_t bucket = graph_buckets.size() - 1;
        for (size_t b = 0; b < graph_buckets.size(); ++b) {
            if (shape.max_context <= graph_buckets[b]) {
                bucket = b;
                break;
            }
        }
        const size_t idx = bucket * size_t(plan.max_seqs) + size_t(shape.n_seqs - 1);
        auto& graphs = (use_cpu && !decode_split_graphs.empty()) ? decode_split_graphs : decode_graphs;
        graphs[idx].launch(*stream, seq);
    } else {
        moe->set_decode_use_cpu(use_cpu);
        enqueued = enqueue_step(decode ? decode_shape(shape.n_seqs, max_context) : shape, int(params.size()), dump, rt);
    }
    model->fence_staging(stream->get());
    step_done->record(*stream);
    Status ple_io;
    if (async_ple)
        ple_io = ple_rows->wait_async(kPleWatchdogTimeout);
    if (enqueued.ok() && ple_io.ok() && next_ahead != nullptr)
        start_ple_ahead(*next_ahead);
    step_done->sync();
    moe->end_decode_step();
    const double step_ms = step_sw.elapsed_ms();
    if (enqueued.ok() && ple_io.ok()) {
        if (active_decode_tuner) {
            ShareTuner& st = share_tuner_for(shape.n_seqs, 1);
            if (st.observe_step(step_ms)) {
                const auto cur = st.current();
                log_info("autotune: decode (batch={}) -> {}", shape.n_seqs,
                         cur ? std::format("split share {:.2f}", *cur) : std::string("plain (GPU-only)"));
            }
        } else if (!decode && served && tune_cutoff && cutoff_tuner && dump == nullptr) {
            if (cutoff_tuner->observe_chunk(int(step.tokens.size()), !cur_prefill_streamed, step_ms)) {
                moe->set_stream_cutoff(cutoff_tuner->cutoff());
                log_info("autotune: prefill stream cutoff -> {} tokens", cutoff_tuner->cutoff());
            }
        }
    }
    AM_CHECK(enqueued);
    AM_CHECK(ple_io);
    return std::span<const int32_t>(sampled_ids, params.size());
}

// A warm-up prefill chunk at position 0 (mapping and releasing elastic prefill buffers), then a decode step of every
// sequence count at the deepest positions with greedy and stochastic rows, through the decode graphs when they are on.
// Uses mapped pages modulo kv->n_pages() so warm-up exercises the full max_context indexer path without mapping the
// entire KV VA.
Status Engine::Impl::warm_up(int max_context, int warm_prefill, bool warm_stream) {
    const int n_seqs = plan.max_seqs;
    const int mapped_pages = kv->n_pages();
    const int total_pages = (max_context + kPageTokens - 1) / kPageTokens;
    std::vector<int32_t> pages(static_cast<size_t>(total_pages));
    for (int i = 0; i < total_pages; ++i)
        pages[size_t(i)] = i % mapped_pages;
    for (int slot = 0; slot < n_seqs; ++slot)
        states->reset(slot, *stream);

    const int n = std::min(warm_prefill, mapped_pages * kPageTokens);
    std::vector<int32_t> tokens(size_t(std::max(n, n_seqs)), 0);
    const std::vector<int32_t> prev(size_t(n_prev), 0);
    std::vector<kernels::SamplingParams> sampling(static_cast<size_t>(n_seqs));
    for (size_t i = 0; i < sampling.size(); i += 2)
        sampling[i] = {.temperature = 1.0f, .top_k = 0, .top_p = 0.95f, .min_p = 0.05f, .seed = 1, .step = 0};

    AM_CHECK(model->resize_prefill(n));
    AM_CHECK(moe->resize_prefill(n, warm_stream));
    StepPlan p;
    p.tokens = std::span(tokens).first(size_t(n));
    p.seqs = {{.state_slot = 0,
               .first_token = 0,
               .n_tokens = n,
               .start_pos = 0,
               .kv_pages = std::span(pages).first(size_t((n + kPageTokens - 1) / kPageTokens)),
               .ple_prev_tokens = {}}};
    if (auto r = run_step(p, std::span(sampling).first(1), /*decode=*/false, max_context, /*served=*/false); !r)
        return r.error();
    // Release elastic prefill buffers before decode graph capture and replay.
    stream->sync();
    AM_CHECK(model->resize_prefill(0));
    AM_CHECK(moe->resize_prefill(0, false));

    if (use_graphs)
        AM_CHECK(capture_decode_graphs(max_context));
    // Distinct positions in the last page, so no two sequences write the same KV row.
    for (int batch = 1; batch <= n_seqs; ++batch) {
        p.tokens = std::span(tokens).first(size_t(batch));
        p.seqs.clear();
        for (int i = 0; i < batch; ++i)
            p.seqs.push_back({.state_slot = i,
                              .first_token = i,
                              .n_tokens = 1,
                              .start_pos = max_context - 1 - i,
                              .kv_pages = pages,
                              .ple_prev_tokens = prev});
        if (auto r = run_step(p, std::span(sampling).first(size_t(batch)), /*decode=*/true, max_context,
                              /*served=*/false);
            !r)
            return r.error();
    }
    return {};
}

// Largest target_cache_bytes <= cache cap whose chunk count fits within `budget_chunks`, or 0 if floor doesn't fit.
size_t Engine::Impl::cache_target_for_chunks(size_t budget_chunks) const {
    if (moe->chunks_needed_for(plan.cache_floor) > budget_chunks)
        return 0;
    const size_t cap = cache_cap_bytes > 0 ? std::min(cache_cap_bytes, moe->max_cache_bytes()) : moe->max_cache_bytes();
    // Upper bound for the binary search: enough to reach max_slots in every pool.
    size_t lo = plan.cache_floor;
    size_t hi = std::max(lo, cap) + 1;
    // Note: split_pool_slots takes cache_bytes as the total across pools, which can be larger than sum(slot_bytes) when
    // pools have unequal slot sizes; double hi until chunks_needed_for(hi) hits the cap or exceeds budget_chunks.
    if (cache_cap_bytes == 0) {
        while (hi < (size_t(1) << 44) && moe->chunks_needed_for(hi) <= budget_chunks &&
               moe->chunks_needed_for(hi) < moe->chunks_needed_for(size_t(1) << 44)) {
            lo = hi;
            hi *= 2;
        }
    }
    if (moe->chunks_needed_for(hi - 1) <= budget_chunks)
        return hi - 1;
    while (hi - lo > 1) {
        const size_t mid = lo + (hi - lo) / 2;
        (moe->chunks_needed_for(mid) <= budget_chunks ? lo : hi) = mid;
    }
    return lo;
}

size_t Engine::Impl::prefill_workspace_chunks(int chunk_tokens, bool streamed) const {
    const size_t mc = model->prefill_chunks_for(chunk_tokens);
    const size_t ec = moe->prefill_chunks_for(chunk_tokens, streamed);
    if (mc == SIZE_MAX || ec == SIZE_MAX)
        return SIZE_MAX;
    return mc + ec;
}

// Chooses the largest prefill chunk of [start, end) up to min(remaining, cap) that fits free chunks plus borrowable
// expert cache chunks above the cache floor. Picks exact `remaining` when it fits so we never over-borrow.
int Engine::Impl::choose_prefill_chunk(int64_t start, int64_t end, bool others_decoding, bool& out_streamed,
                                       bool allow_probe) {
    const int64_t remaining = end - start;
    const int cap = std::min(others_decoding ? concurrent_max_chunk : plan.max_chunk, prefill_max_tokens);
    int want = int(std::min<int64_t>(remaining, std::max(1, cap)));
    // A chunk that isn't the last ends on a page boundary, where its snapshot is a reuse point (Lowtide
    // prefill_chunk_align); from an aligned start, the smaller candidates below are whole pages too.
    if (want < remaining && floor_page(start + want) > start)
        want = int(floor_page(start + want) - start);

    const size_t chunk = chunk_pool->chunk_bytes();
    const size_t cur_pf = (model->mapped_prefill_bytes() + moe->mapped_prefill_bytes()) / chunk;
    const size_t cur_cache = moe->mapped_cache_bytes() / chunk;
    const size_t floor_chunks = moe->chunks_needed_for(plan.cache_floor);
    const size_t borrowable = cur_cache > floor_chunks ? cur_cache - floor_chunks : 0;
    const size_t avail = cur_pf + chunk_pool->free_chunks() + borrowable;

    const auto try_size = [&](int t, bool streamed) { return prefill_workspace_chunks(t, streamed) <= avail; };

    const int cutoff = moe->stream_cutoff();
    const bool want_routed =
        (allow_probe && tune_cutoff && cutoff_tuner) ? cutoff_tuner->use_routed(want) : (want <= cutoff);
    // Exact remaining tokens (or cap) first.
    if (!want_routed && try_size(want, true)) {
        out_streamed = true;
        return want;
    }
    if (want_routed && try_size(want, false)) {
        out_streamed = false;
        return want;
    }

    // Step down through power-of-two candidates: streamed above cutoff, routed at/below cutoff.
    constexpr int kCandidates[] = {16384, 8192, 4096, 2048, 1024, 512, 256, 128, 64, 32};
    for (int c : kCandidates) {
        if (c >= want)
            continue;
        const bool streamed = c > cutoff;
        if (try_size(c, streamed)) {
            out_streamed = streamed;
            return c;
        }
    }
    // If double-buffered streaming didn't fit, try routed without double buffer up to want.
    if (want > cutoff && try_size(want, false)) {
        out_streamed = false;
        return want;
    }
    // Fallback: fixed decode buffers (0 elastic chunks).
    out_streamed = false;
    return std::min(want, plan.max_seqs);
}

// Maps elastic prefill workspace for (chunk_tokens, streamed), borrowing from expert cache (down to floor) if needed.
Status Engine::Impl::prepare_prefill_workspace(int chunk_tokens, bool streamed) {
    if (chunk_tokens == cur_prefill_tokens && streamed == cur_prefill_streamed)
        return {};
    const size_t need = prefill_workspace_chunks(chunk_tokens, streamed);
    if (need == SIZE_MAX)
        return make_error("elastic: prefill workspace size for {} tokens is invalid", chunk_tokens);

    stream->sync();
    // Release any previous prefill mapping first so old and new sizes never coexist.
    AM_CHECK(model->resize_prefill(0));
    AM_CHECK(moe->resize_prefill(0, false));
    cur_prefill_tokens = 0;
    cur_prefill_streamed = false;

    const size_t free = chunk_pool->free_chunks();
    if (need > free) {
        const size_t chunk = chunk_pool->chunk_bytes();
        const size_t cur_cache = moe->mapped_cache_bytes() / chunk;
        const size_t shortfall = need - free;
        const size_t target_chunks = cur_cache > shortfall ? cur_cache - shortfall : 0;
        const size_t cache_target = cache_target_for_chunks(target_chunks);
        if (cache_target == 0)
            return make_error("elastic: cannot borrow {} chunks for {}-token prefill without breaching cache floor",
                              shortfall, chunk_tokens);
        AM_CHECK(moe->resize(cache_target, stream->get()));
    }
    AM_CHECK(model->resize_prefill(chunk_tokens));
    AM_CHECK(moe->resize_prefill(chunk_tokens, streamed));
    cur_prefill_tokens = chunk_tokens;
    cur_prefill_streamed = streamed;
    record_snapshot();
    return {};
}

// Releases all elastic prefill chunks and returns 100% of them to the expert cache (before decode step 1 or at idle).
void Engine::Impl::return_prefill_workspace() {
    if (model->mapped_prefill_bytes() == 0 && moe->mapped_prefill_bytes() == 0)
        return;
    stream->sync();
    if (Status st = model->resize_prefill(0); !st)
        fatal("elastic: release model prefill workspace failed: {}", st.error().message);
    if (Status st = moe->resize_prefill(0, false); !st)
        fatal("elastic: release MoE prefill workspace failed: {}", st.error().message);
    cur_prefill_tokens = 0;
    cur_prefill_streamed = false;

    const size_t chunk = chunk_pool->chunk_bytes();
    const size_t kv_chunks = kv->mapped_bytes() / chunk;
    const size_t st_chunks = states->mapped_bytes() / chunk;
    const size_t avail_cache_chunks = chunk_pool->total_chunks() - kv_chunks - st_chunks;
    const size_t cache_target = cache_target_for_chunks(avail_cache_chunks);
    if (cache_target > 0) {
        if (Status st = moe->resize(cache_target, stream->get()); !st)
            fatal("elastic: return prefill workspace cache grow failed: {}", st.error().message);
    }
    record_snapshot();
}

void Engine::Impl::record_snapshot() {
    const ElasticSnapshot s{
        .kv_pages = kv->n_pages(),
        .state_slots = states->n_slots(),
        .cache_bytes = moe->cache_bytes(),
        .mapped_kv_bytes = kv->mapped_bytes(),
        .mapped_state_bytes = states->mapped_bytes(),
        .mapped_cache_bytes = moe->mapped_cache_bytes(),
        .mapped_prefill_bytes = model->mapped_prefill_bytes() + moe->mapped_prefill_bytes(),
        .free_chunks = chunk_pool->free_chunks(),
        .cached_pages = cache ? cache->pages() : 0,
        .cached_snapshots = cache ? cache->snapshots() : 0,
    };
    // When elastic VRAM resizes the resting expert cache by >10% (not a temporary prefill borrow), notify tuners.
    if (cur_prefill_tokens == 0 && last_tuned_cache_bytes > 0) {
        const size_t diff = s.cache_bytes > last_tuned_cache_bytes ? s.cache_bytes - last_tuned_cache_bytes
                                                                   : last_tuned_cache_bytes - s.cache_bytes;
        if (diff * 10 >= last_tuned_cache_bytes) {
            last_tuned_cache_bytes = s.cache_bytes;
            if (tune_decode.load(std::memory_order_acquire)) {
                for (auto& [key, st] : share_tuners)
                    st.on_cache_resized();
            }
            if (tune_routed && host_profile && store && store->bytes() > 0) {
                const double res = double(s.cache_bytes) / double(store->bytes());
                const TunedParams tp =
                    derive_initial_params(*host_profile, res, model->config().n_expert, model->config().n_expert_used);
                routed_use_cpu = tp.routed_share.has_value();
                moe->set_routed_use_cpu(routed_use_cpu);
                if (tp.routed_share)
                    moe->set_routed_fetch_share(*tp.routed_share, stream->get());
            }
        }
    }
    std::lock_guard lock(mu);
    snapshot = s;
}

// Grows KV and/or StateSlots to at least (needed_pages, needed_slots), shrinking MoeExecutor with hot-first compaction
// if needed (never below cache_floor). Runs on the engine thread between fenced steps only.
bool Engine::Impl::ensure_elastic_capacity(int needed_pages, int needed_slots) {
    if (needed_pages > kv->max_pages() || needed_slots > states->max_slots())
        return false;
    needed_pages = std::max(needed_pages, kv->n_pages());
    needed_slots = std::max(needed_slots, states->n_slots());
    if (needed_pages == kv->n_pages() && needed_slots == states->n_slots())
        return true;

    // Return any borrowed prefill workspace before computing cache shrink for KV/state growth.
    return_prefill_workspace();

    const size_t chunk = chunk_pool->chunk_bytes();
    const size_t total = chunk_pool->total_chunks();
    const size_t kv_chunks = ceil_div(size_t(needed_pages) * kv->page_stride_bytes(), chunk);
    const size_t st_chunks = ceil_div(size_t(needed_slots) * states->bytes_per_slot(), chunk);
    if (kv_chunks + st_chunks > total)
        return false;

    const size_t avail_cache_chunks = total - kv_chunks - st_chunks;
    const size_t cur_cache_chunks = moe->mapped_cache_bytes() / chunk;
    size_t cache_target = 0;
    const bool need_shrink = cur_cache_chunks > avail_cache_chunks;
    if (need_shrink) {
        cache_target = cache_target_for_chunks(avail_cache_chunks);
        if (cache_target == 0)
            return false;
    }

    const int old_pages = kv->n_pages();
    const int old_slots = states->n_slots();
    const uint64_t old_cache = moe->cache_bytes();

    // Host-side fence before any VMM remap (ARCHITECTURE.md 4).
    stream->sync();
    if (need_shrink) {
        if (Status st = moe->resize(cache_target, stream->get()); !st) {
            log_error("elastic: expert cache shrink failed: {}", st.error().message);
            return false;
        }
    }
    if (needed_pages > old_pages) {
        if (Status st = kv->resize(needed_pages); !st) {
            log_error("elastic: KV grow to {} pages failed: {}", needed_pages, st.error().message);
            return false;
        }
    }
    if (needed_slots > old_slots) {
        if (Status st = states->resize(needed_slots); !st) {
            log_error("elastic: StateSlots grow to {} slots failed: {}", needed_slots, st.error().message);
            return false;
        }
    }
    record_snapshot();
    log_info("elastic: grow kv {} -> {} pages ({} -> {} tokens), states {} -> {} slots, cache {:.2f} -> {:.2f} GiB",
             old_pages, kv->n_pages(), old_pages * kPageTokens, kv->n_pages() * kPageTokens, old_slots,
             states->n_slots(), gib(int64_t(old_cache)), gib(int64_t(moe->cache_bytes())));
    return true;
}

// Makes `pages` KV pages and `slots` state slots free: cold cached prefixes go first, then KV and StateSlots grow
// (taking expert cache slots down to the floor), then warm cached prefixes go, least recently used first (Lowtide
// scheduler/cache.py:825-840).
bool Engine::Impl::make_room(int pages, int slots) {
    const auto fits = [&] {
        return kv->n_pages() - kv->used_pages() >= pages && states->n_slots() - states->used_slots() >= slots;
    };
    if (fits())
        return true;
    if (cache)
        give_back(cache->evict_cold());
    for (;;) {
        if (fits())
            return true;
        const int need_pages = std::max(kv->n_pages(), kv->used_pages() + pages);
        const int need_slots = std::max(states->n_slots(), states->used_slots() + slots);
        // KV grows by whole steps (hysteresis), with a page to spare for the first decode step.
        const int stepped =
            need_pages == kv->n_pages()
                ? need_pages
                : std::min(kv->max_pages(), (need_pages + kv_step_pages) / kv_step_pages * kv_step_pages);
        if (need_pages <= kv->max_pages() && need_slots <= states->max_slots() &&
            (ensure_elastic_capacity(stepped, need_slots) || ensure_elastic_capacity(need_pages, need_slots)))
            return fits();
        if (!cache)
            return false;
        const PrefixCache::Evicted e = cache->evict_lru();
        if (e.empty())
            return false;
        give_back(e);
    }
}

// A state slot for a snapshot, or -1 when none can be had: snapshots are best effort.
int Engine::Impl::take_slot() {
    return make_room(0, 1) ? states->allocate() : -1;
}

void Engine::Impl::give_back(const PrefixCache::Evicted& e) {
    for (int32_t page : e.pages)
        kv->release(page);
    for (int slot : e.slots)
        states->release(slot);
}

// Gives the cache tokens[0, tokens) with the snapshot in `slot` (the state after them). Pages the cache already had
// stay this sequence's until it finishes; `slot` becomes -1 when the cache took it.
void Engine::Impl::cache_snapshot(Sequence& s, int64_t tokens, int& slot) {
    if (tokens <= int64_t(s.cached_pages) * kPageTokens)
        return;
    const int n_pages = int(tokens / kPageTokens);
    const PrefixCache::Inserted r = cache->insert(std::span(s.tokens).first(size_t(tokens)),
                                                  std::span(s.pages).first(size_t(n_pages)), slot, s.lock);
    for (int i = s.cached_pages; i < r.shared_tokens / kPageTokens; ++i)
        s.dup_pages.push_back(s.pages[size_t(i)]);
    s.cached_pages = n_pages;
    if (r.took_slot)
        slot = -1;
    give_back(r.evicted);
}

// Candidate A's decode cadence (ARCHITECTURE.md 4): at every page boundary of the reply, the live state is copied into
// the older of two ping-pong slots on the stream, before the step that advances it (outside the decode graph).
// finish() gives the cache both.
void Engine::Impl::snapshot_decode(Sequence& s) {
    if (s.n_done % kPageTokens != 0 || s.n_done <= s.n_prompt)
        return;
    int& slot = s.decode_slot[size_t(s.next_decode)];
    if (slot < 0)
        slot = take_slot();
    if (slot < 0)
        return;
    states->copy(slot, s.slot, *stream);
    s.decode_pos[size_t(s.next_decode)] = s.n_done;
    s.next_decode = (s.next_decode + 1) % kDecodeSnapshotSlots;
}

// Shrinks KV and StateSlots back to their idle hysteresis floors, or to just above the highest page and slot the
// prefix cache holds (cached prefixes survive idle: that is the time between agent turns), and reclaims freed chunks
// into MoeExecutor.
void Engine::Impl::shrink_at_idle() {
    return_prefill_workspace();
    const int kv_floor = std::max(initial_kv_pages, cache ? cache->max_page() + 1 : 0);
    const int st_floor = std::max(1, cache ? cache->max_slot() + 1 : 0);
    if (kv->n_pages() <= kv_floor && states->n_slots() <= st_floor) {
        record_snapshot();
        return;
    }
    const int old_pages = kv->n_pages();
    const int old_slots = states->n_slots();
    const uint64_t old_cache = moe->cache_bytes();

    stream->sync();
    if (kv->n_pages() > kv_floor) {
        if (Status st = kv->resize(kv_floor); !st)
            fatal("elastic: idle KV shrink failed: {}", st.error().message);
    }
    if (states->n_slots() > st_floor) {
        if (Status st = states->resize(st_floor); !st)
            fatal("elastic: idle StateSlots shrink failed: {}", st.error().message);
    }

    const size_t chunk = chunk_pool->chunk_bytes();
    const size_t kv_chunks = kv->mapped_bytes() / chunk;
    const size_t st_chunks = states->mapped_bytes() / chunk;
    const size_t avail_cache_chunks = chunk_pool->total_chunks() - kv_chunks - st_chunks;
    const size_t cache_target = cache_target_for_chunks(avail_cache_chunks);
    if (cache_target > 0) {
        if (Status st = moe->resize(cache_target, stream->get()); !st)
            fatal("elastic: idle expert cache grow failed: {}", st.error().message);
    }
    record_snapshot();
    log_info("elastic: idle shrink kv {} -> {} pages ({} -> {} tokens), states {} -> {} slots, cache {:.2f} -> {:.2f} "
             "GiB",
             old_pages, kv->n_pages(), old_pages * kPageTokens, kv->n_pages() * kPageTokens, old_slots,
             states->n_slots(), gib(int64_t(old_cache)), gib(int64_t(moe->cache_bytes())));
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
    if (end_pos > plan.max_context)
        return false;
    const int need = pages_for(end_pos) - int(s.pages.size());
    if (need > 0 && !make_room(need, 0))
        return false;
    while (int64_t(s.pages.size()) * kPageTokens < end_pos)
        s.pages.push_back(kv->allocate());
    return true;
}

// Stop, Length and Cancelled give the cache the pending decode snapshots, shallowest first, then the live state
// itself (no copy) when it ends on a page boundary. Then everything the cache didn't take is freed.
void Engine::Impl::finish(Sequence& s, FinishReason reason, std::string error) {
    if (ple_ahead.valid && ple_ahead.seq_id == s.id)
        cancel_ple_ahead();
    s.channel->finish({.reason = reason,
                       .error = std::move(error),
                       .prompt_tokens = s.n_prompt,
                       .completion_tokens = s.n_generated,
                       .cached_tokens = s.cached_tokens});
    if (cache && reason != FinishReason::Error) {
        if (s.decode_pos[0] > s.decode_pos[1]) {
            std::swap(s.decode_pos[0], s.decode_pos[1]);
            std::swap(s.decode_slot[0], s.decode_slot[1]);
        }
        for (size_t i = 0; i < s.decode_slot.size(); ++i)
            if (s.decode_slot[i] >= 0)
                cache_snapshot(s, s.decode_pos[i], s.decode_slot[i]);
        if (s.n_done % kPageTokens == 0)
            cache_snapshot(s, s.n_done, s.slot);
    }
    if (cache)
        give_back(cache->release(s.lock));
    s.lock = nullptr;
    for (size_t i = size_t(s.cached_pages); i < s.pages.size(); ++i)
        kv->release(s.pages[i]);
    for (int32_t page : s.dup_pages)
        kv->release(page);
    s.pages.clear();
    s.dup_pages.clear();
    for (int slot : {s.slot, s.prefill_slot, s.decode_slot[0], s.decode_slot[1]})
        if (slot >= 0)
            states->release(slot);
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

// A hit restores the cached snapshot into the live slot with a copy and starts the page table with the cached pages,
// so prefill starts at P (ARCHITECTURE.md 4).
void Engine::Impl::admit(Pending p, PrefixCache::Match hit) {
    Sequence s;
    s.id = ++next_seq_id;
    s.channel = std::move(p.channel);
    s.tokens = std::move(p.request.prompt);
    s.n_prompt = int(s.tokens.size());
    s.request = std::move(p.request);
    s.slot = states->allocate();
    if (s.slot < 0)
        fatal("Engine: no free state slot for an admitted request ({} running, cap {})", running.size(), plan.max_seqs);
    if (hit.tokens > 0)
        states->copy(s.slot, hit.snapshot_slot, *stream);
    else
        states->reset(s.slot, *stream);
    s.pages = std::move(hit.pages);
    s.n_done = hit.tokens;
    s.cached_tokens = hit.tokens;
    s.cached_pages = hit.tokens / kPageTokens;
    s.lock = hit.lock;
    if (cache) {
        cache->admitted(s.lock);
        if (floor_page(s.n_prompt) > s.n_done)
            s.prefill_slot = take_slot();
    }
    // No sequence outgrows max_context by more than its last sampled token.
    s.tokens.reserve(size_t(std::min(s.n_prompt + int64_t(s.request.max_tokens), int64_t(plan.max_context) + 1)));
    running.push_back(std::move(s));
}

void Engine::Impl::prefill_step(Sequence& s) {
    const int64_t start = s.n_done;
    bool others_decoding = false;
    for (const Sequence& other : running) {
        if (&other != &s && !other.done && !other.prefilling()) {
            others_decoding = true;
            break;
        }
    }
    bool streamed = false;
    const int n = choose_prefill_chunk(start, s.n_prompt, others_decoding, streamed, /*allow_probe=*/true);
    if (!grow_pages(s, start + n)) {
        finish(s, FinishReason::Length);
        return;
    }
    if (Status st = prepare_prefill_workspace(n, streamed); !st) {
        log_error("engine: prefill workspace resize failed: {}", st.error().message);
        finish(s, FinishReason::Error, st.error().message);
        return;
    }

    const void* prefetched_raw = nullptr;
    int used_ahead_buf = -1;
    if (ple_rows && ple_ahead.valid) {
        if (ple_ahead.seq_id == s.id && ple_ahead.start_pos == start && ple_ahead.n_tokens == n) {
            if (Status st = drain_ple_ahead(); !st) {
                log_error("engine: PLE read-ahead failed: {}", st.error().message);
                finish(s, FinishReason::Error, st.error().message);
                return;
            }
            prefetched_raw = ple_ahead_buf[size_t(ple_ahead.buf_idx)]->host();
            used_ahead_buf = ple_ahead.buf_idx;
            ple_ahead.valid = false;
        } else {
            cancel_ple_ahead();
        }
    }

    NextPleAhead next_ahead;
    const NextPleAhead* next_ahead_ptr = nullptr;
    const int64_t end_pos = start + n;
    if (ple_rows && end_pos < s.n_prompt) {
        bool next_streamed = false;
        const int next_n = choose_prefill_chunk(end_pos, s.n_prompt, others_decoding, next_streamed);
        if (next_n > 0) {
            next_ahead = {.seq = &s,
                          .start_pos = end_pos,
                          .n_tokens = next_n,
                          .buf_idx = used_ahead_buf >= 0 ? (1 - used_ahead_buf) : 0};
            next_ahead_ptr = &next_ahead;
        }
    }

    // The chunk's last page boundary B gets a snapshot through the GDN and PLE hooks (a chunk from a page boundary,
    // which every chunk is unless it follows a starved non-page chunk).
    const int64_t boundary = floor_page(end_pos);
    const bool snap = s.prefill_slot >= 0 && start % kPageTokens == 0 && boundary > start;
    step_prev.resize(size_t(n_prev));
    step_plan.tokens = std::span(s.tokens).subspan(size_t(start), size_t(n));
    step_plan.seqs = {{.state_slot = s.slot,
                       .first_token = 0,
                       .n_tokens = n,
                       .start_pos = start,
                       .kv_pages = s.pages,
                       .ple_prev_tokens = predecessors(s, start, step_prev.data()),
                       .snapshot_slot = snap ? s.prefill_slot : -1,
                       .snapshot_pos = snap ? boundary : -1}};
    const bool last = end_pos == s.n_prompt;
    step_params.assign(last ? 1 : 0, sampling_of(s));
    auto ids = run_step(step_plan, step_params, /*decode=*/false, plan.max_context, /*served=*/true, prefetched_raw,
                        next_ahead_ptr);
    if (!ids) {
        log_error("engine: prefill step failed: {}", ids.error().message);
        finish(s, FinishReason::Error, ids.error().message);
        return;
    }
    s.n_done += n;
    if (snap)
        cache_snapshot(s, boundary, s.prefill_slot);
    const bool more_boundaries = floor_page(s.n_prompt) > s.n_done;
    if (cache && more_boundaries && s.prefill_slot < 0)
        s.prefill_slot = take_slot();
    if (!more_boundaries && s.prefill_slot >= 0) {
        states->release(s.prefill_slot);
        s.prefill_slot = -1;
    }
    if (last)
        take_token(s, ids.value()[0]);
}

void Engine::Impl::decode_step() {
    // Return 100% of elastic prefill workspace to the expert cache before decode step 1.
    return_prefill_workspace();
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
    if (cache)
        for (Sequence* s : batch)
            snapshot_decode(*s);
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
    auto ids = run_step(step_plan, step_params, /*decode=*/true, plan.max_context);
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
    cancel_ple_ahead();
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
    if (o.max_seqs < 1 || o.max_chunk < 1 || o.concurrent_max_chunk < 1 || o.max_context < 0 || o.kv_step_tokens < 1 ||
        o.max_context > std::numeric_limits<int>::max() - kPageTokens || o.max_cached_snapshots < 0 ||
        o.max_cached_snapshots > 4096)
        return make_error("Engine::create: invalid limits: {} sequences, {}-token chunks, {} max_context, {} kv_step, "
                          "{} cached snapshots",
                          o.max_seqs, o.max_chunk, o.max_context, o.kv_step_tokens, o.max_cached_snapshots);
    AM_TRY(const std::vector<gpu::DeviceInfo> devices, gpu::list_devices());
    if (o.device < 0 || o.device >= int(devices.size()))
        return make_error("Engine::create: device {} doesn't exist ({} visible)", o.device, devices.size());
    const size_t unit = devices[size_t(o.device)].vram_granularity;
    gpu::set_device(o.device);
    AM_CHECK(kernels::init());

    auto impl = std::make_unique<Impl>();
    Impl& m = *impl;
    MemoryPlan& plan = m.plan;
    m.device = o.device;
    m.dump_dir = o.dump_dir;
    m.cache_cap_bytes = o.cache_bytes;
    m.kv_step_pages = std::max(1, (o.kv_step_tokens + kPageTokens - 1) / kPageTokens);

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
        AM_CHECK(gpu::probe_memops(o.device));
        AM_TRY(gpu::Doorbell db, gpu::Doorbell::create());
        m.ple_ready.emplace(std::move(db));
        const int io_threads = std::max(1, int(cpu.physical_core_cpus.size()));
        AM_TRY(RowStore rows, RowStore::open(*table, model.files()[size_t(table->file_index)], io_threads));
        m.ple_rows.emplace(std::move(rows));
        log_info("engine: PLE rows read from disk by {} I/O threads (one per physical core, from CpuInfo), "
                 "overlapped via stream memops (probe ok)",
                 io_threads);
    }

    // 3. Validate KV geometry and explicit --max-context against model limits.
    if (c.index_compress_ratio > 0 && kPageTokens % c.index_compress_ratio != 0)
        return make_error("Engine::create: KV pages of {} tokens are not a multiple of the compress ratio {}",
                          kPageTokens, c.index_compress_ratio);
    const int model_max_pages =
        int(std::min<int64_t>(c.n_ctx_train, std::numeric_limits<int>::max() - kPageTokens) / kPageTokens);
    if (model_max_pages < 1)
        return make_error("Engine::create: model context length {} is smaller than one KV page ({})", c.n_ctx_train,
                          kPageTokens);
    if (o.max_context > 0) {
        if (o.max_context < kPageTokens)
            return make_error("--max-context {}: must be at least one KV page ({} tokens)", o.max_context, kPageTokens);
        if (int64_t(o.max_context) > c.n_ctx_train)
            return make_error("--max-context {}: exceeds the model's context length ({} tokens)", o.max_context,
                              c.n_ctx_train);
    }
    const int est_max_pages = o.max_context > 0 ? o.max_context / kPageTokens : model_max_pages;
    const int est_max_context = est_max_pages * kPageTokens;

    plan.max_chunk = o.max_chunk;
    m.concurrent_max_chunk = std::min(o.concurrent_max_chunk, o.max_chunk);
    m.prefill_max_tokens = std::min(o.max_chunk, est_max_context);
    const KvGeometry kvg = c.kv_geometry(kPageTokens);
    const size_t kv_page_bytes = KvPool::page_stride_bytes(kvg);
    if (kv_page_bytes == 0)
        return make_error("Engine::create: invalid KV geometry");
    const size_t state_bytes = c.state_bytes_per_slot();
    plan.cache_floor = MoeExecutor::cache_floor_bytes(*m.store);
    const size_t floor_chunks = MoeExecutor::cache_chunks_for(*m.store, plan.cache_floor, unit);
    const size_t max_cache_req = o.cache_bytes > 0 ? o.cache_bytes : size_t(1) << 44;
    if (o.cache_bytes > 0 && o.cache_bytes < plan.cache_floor)
        return make_error("--debug cache-mib {}: below the expert cache floor ({:.0f} MiB)", o.cache_bytes >> 20,
                          mib(int64_t(plan.cache_floor)));
    if (floor_chunks == SIZE_MAX)
        return make_error("Engine::create: failed to size MoeExecutor");

    // 4. Sequence cap: the cap, lowered until warm-up (cap states + minimal KV + cache floor + fixed decode
    // step buffers) fits the VRAM budget.
    const int64_t left_after_dense = engine_budget - used();
    const int warm_kv_pages =
        std::max(1, (std::min({plan.max_chunk, est_max_context, 1024}) + kPageTokens - 1) / kPageTokens);
    const size_t warm_kv_chunks = ceil_div(size_t(warm_kv_pages) * kv_page_bytes, unit);
    const size_t ple_iota_extra =
        std::ranges::any_of(c.layers, &LayerConfig::ple)
            ? align_up(size_t(m.prefill_max_tokens) * size_t(c.ple_n_heads()) * sizeof(int32_t))
            : 0;
    const auto min_needed_for_seqs = [&](int n) -> int64_t {
        const size_t steps = m.model->step_bytes(m.decode_limits(n, est_max_context));
        const size_t ms = MoeExecutor::scratch_bytes_for(*m.store, n, max_cache_req);
        const size_t st_chunks = ceil_div(size_t(n) * state_bytes, unit);
        const size_t elastic_min = (floor_chunks + st_chunks + warm_kv_chunks) * unit;
        size_t total = 0;
        if (steps == SIZE_MAX || ms == SIZE_MAX || __builtin_add_overflow(steps, ple_iota_extra, &total) ||
            __builtin_add_overflow(total, sampler_bytes(n, m.n_vocab), &total) ||
            __builtin_add_overflow(total, ms, &total) || __builtin_add_overflow(total, elastic_min, &total) ||
            total > size_t(std::numeric_limits<int64_t>::max()))
            return std::numeric_limits<int64_t>::max();
        return int64_t(total);
    };
    int cap = o.max_seqs;
    while (cap >= 1 && min_needed_for_seqs(cap) > left_after_dense)
        --cap;
    if (cap < 1)
        return make_error("too little memory for the minimum configuration: one sequence needs {:.0f} MiB of VRAM "
                          "for its step buffers, state, minimal KV and expert cache floor, but {:.0f} MiB of the "
                          "{:.0f} MiB budget is left after dense weights; lower --keep-free-vram-mib",
                          mib(min_needed_for_seqs(1)), mib(left_after_dense), mib(int64_t(plan.budget)));
    plan.max_seqs = cap;
    // State slots: each sequence's live state, its prefill snapshot and its decode ping-pong pair; the cache's cap;
    // and one snapshot per sequence the cache keeps past the cap while that sequence holds it.
    const int max_slots = o.prefix_cache ? cap * (3 + kDecodeSnapshotSlots) + o.max_cached_snapshots : cap;
    const size_t moe_scratch = MoeExecutor::scratch_bytes_for(*m.store, cap, max_cache_req);
    if (moe_scratch == SIZE_MAX)
        return make_error("Engine::create: failed to size MoeExecutor");

    // 5. Reserve fixed decode buffers (sampler, stream) and run warm-up on a temporary minimal ChunkPool so kernel
    // local memory and decode graph memory are reserved and measured before sizing the elastic ChunkPool.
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
    m.use_graphs = o.decode_graphs && o.dump_dir.empty();
    m.decode_share_cfg.store(o.decode_fetch_share.value_or(-1.0f), std::memory_order_release);
    m.routed_use_cpu = o.routed_fetch_share.value_or(0.35f) >= 0.0f && o.dump_dir.empty();
    if (m.store->layer_end() > 0) {
        if (auto pool = CpuMoePool::create(*m.store, cpu, o.cpu_threads, cap))
            m.cpu_pool.emplace(std::move(pool).value());
        else
            log_warn("engine: CPU MoE offload disabled ({})", pool.error().message);
    }

    const Stopwatch warm;
    int64_t graph_reserve = 0;
    {
        const size_t warm_st_chunks = ceil_div(size_t(cap) * state_bytes, unit);
        // Exercise streamed prefill (>512) during warm-up when the budget allows; fall back to fixed decode size on
        // tight --keep-free-vram-mib budgets so warm-up never OOMs.
        int warm_prefill = std::min({plan.max_chunk, est_max_context, 1024});
        bool warm_stream = warm_prefill > MoeExecutor::kDefaultStreamCutoff;
        const size_t base_temp_chunks = floor_chunks + warm_st_chunks + warm_kv_chunks;
        const size_t fixed_est = m.model->step_bytes(m.decode_limits(cap, est_max_context)) + ple_iota_extra +
                                 MoeExecutor::scratch_bytes_for(*m.store, cap, plan.cache_floor);
        const int64_t avail_warm = std::max<int64_t>(0, engine_budget - used() - int64_t(fixed_est));
        const auto warm_extra_chunks = [&](int t, bool st) -> size_t {
            const size_t mc = t > cap ? m.model->prefill_chunks_for(m.prefill_limits(t, est_max_context), unit) : 0;
            const size_t ec = MoeExecutor::prefill_chunks_for(*m.store, cap, t, plan.cache_floor, st, unit);
            return (mc == SIZE_MAX || ec == SIZE_MAX) ? SIZE_MAX : mc + ec;
        };
        size_t extra = warm_extra_chunks(warm_prefill, warm_stream);
        if (extra == SIZE_MAX || (base_temp_chunks + extra) * unit > size_t(avail_warm)) {
            warm_stream = false;
            warm_prefill = std::min(warm_prefill, cap);
            extra = 0;
        }
        const size_t temp_chunks = base_temp_chunks + extra;
        AM_TRY(gpu::ChunkPool temp_pool, gpu::ChunkPool::create(o.device, temp_chunks * unit));
        m.chunk_pool.emplace(std::move(temp_pool));
        AM_CHECK(m.model->reserve_elastic(*m.chunk_pool, m.decode_limits(cap, est_max_context),
                                          m.prefill_limits(std::max(warm_prefill, cap), est_max_context)));
        AM_TRY(KvPool temp_kv, KvPool::create(*m.chunk_pool, kvg, est_max_pages, warm_kv_pages));
        m.kv.emplace(std::move(temp_kv));
        AM_TRY(StateSlots temp_st, StateSlots::create(*m.chunk_pool, c.state_layout(), cap, cap));
        m.states.emplace(std::move(temp_st));
        AM_TRY(MoeExecutor temp_moe,
               MoeExecutor::create(*m.store, *m.chunk_pool, cap, plan.cache_floor, plan.cache_floor, warm_prefill));
        m.moe.emplace(std::move(temp_moe));
        m.moe->set_stream_cutoff(o.stream_cutoff.value_or(MoeExecutor::kDefaultStreamCutoff));
        m.moe->set_routed_use_cpu(false); // warm-up exercises GPU kernels cleanly without allocating prefill CPU IO
        if (m.cpu_pool)
            AM_CHECK(m.moe->attach_cpu_pool(&*m.cpu_pool));
        AM_CHECK(m.warm_up(est_max_context, warm_prefill, warm_stream));
        // Measure any VRAM that clearing the temporary decode graphs returns to the driver so the elastic ChunkPool
        // leaves room to re-capture the permanent decode graphs.
        const int64_t free_with_graphs = int64_t(gpu::vram_free(o.device));
        m.decode_graphs.clear();
        m.decode_split_graphs.clear();
        graph_reserve = std::max<int64_t>(0, int64_t(gpu::vram_free(o.device)) - free_with_graphs);
        m.model->release_elastic();
        m.moe.reset();
        m.states.reset();
        m.kv.reset();
        m.chunk_pool.reset();
    }
    const double warm_ms = warm.elapsed_ms();

    // 6. Create the single elastic ChunkPool covering all remaining VRAM in the budget (leaving room for MoeExecutor's
    // fixed tables/decode scratch, ple_iota growth, and decode graph re-capture, and capped by the model's maximum
    // useful elastic capacity).
    const size_t fixed_reserve = ceil_div(moe_scratch + ple_iota_extra, unit) * unit;
    const size_t graph_reserve_aligned = ceil_div(size_t(graph_reserve), unit) * unit;
    const int64_t avail_for_pool =
        std::max<int64_t>(0, engine_budget - used() - int64_t(fixed_reserve) - int64_t(graph_reserve_aligned));
    const size_t max_pf_model_chunks =
        m.prefill_max_tokens > cap
            ? m.model->prefill_chunks_for(m.prefill_limits(m.prefill_max_tokens, est_max_context), unit)
            : 0;
    const size_t max_pf_moe_chunks =
        MoeExecutor::prefill_chunks_for(*m.store, cap, m.prefill_max_tokens, max_cache_req,
                                        m.prefill_max_tokens > MoeExecutor::kDefaultStreamCutoff, unit);
    const size_t max_pf_chunks = (max_pf_model_chunks == SIZE_MAX || max_pf_moe_chunks == SIZE_MAX)
                                     ? 0
                                     : max_pf_model_chunks + max_pf_moe_chunks;
    const size_t max_useful_chunks = ceil_div(size_t(est_max_pages) * kv_page_bytes, unit) +
                                     ceil_div(size_t(max_slots) * state_bytes, unit) +
                                     MoeExecutor::cache_chunks_for(*m.store, max_cache_req, unit) + max_pf_chunks;
    size_t pool_chunks = std::min(size_t(avail_for_pool) / unit, max_useful_chunks);
    const size_t one_state_chunks = ceil_div(state_bytes, unit);
    const size_t min_kv_chunks = ceil_div(kv_page_bytes, unit);
    const size_t min_pool_chunks = floor_chunks + one_state_chunks + min_kv_chunks;
    if (pool_chunks < min_pool_chunks)
        return make_error("too little memory for the minimum configuration: the elastic pool needs at least {:.0f} MiB "
                          "(expert cache floor + 1 state slot + 1 KV page), but {:.0f} MiB of the {:.0f} MiB budget "
                          "is left after dense weights, step buffers and warm-up; lower --keep-free-vram-mib",
                          mib(int64_t(min_pool_chunks * unit)), mib(int64_t(pool_chunks * unit)),
                          mib(int64_t(plan.budget)));

    // cuMemCreate of thousands of 2 MiB chunks carries small driver page-table overhead; if the full budget OOMs or
    // leaves less than fixed_reserve + graph_reserve free, back off by small steps until it fits cleanly.
    std::optional<gpu::ChunkPool> elastic_pool;
    for (;;) {
        auto res = gpu::ChunkPool::create(o.device, pool_chunks * unit);
        if (res) {
            const int64_t rem = engine_budget - used();
            if (rem >= int64_t(fixed_reserve + graph_reserve_aligned) || pool_chunks <= min_pool_chunks) {
                elastic_pool.emplace(std::move(res).value());
                break;
            }
            const size_t over = ceil_div(size_t(int64_t(fixed_reserve + graph_reserve_aligned) - rem), unit);
            res = make_error("over budget"); // release pool before retrying smaller
            pool_chunks = pool_chunks > min_pool_chunks + over ? pool_chunks - over : min_pool_chunks;
            continue;
        }
        if (pool_chunks <= min_pool_chunks)
            return make_error("too little memory for the minimum configuration: elastic pool allocation ({:.0f} MiB) "
                              "failed: {}; lower --keep-free-vram-mib",
                              mib(int64_t(pool_chunks * unit)), res.error().message);
        const size_t step = std::max<size_t>(1, std::min<size_t>(16, pool_chunks - min_pool_chunks));
        pool_chunks -= step;
    }
    m.chunk_pool.emplace(std::move(*elastic_pool));
    plan.elastic_pool = m.chunk_pool->total_chunks() * m.chunk_pool->chunk_bytes();

    // 7. Determine max_context (auto or explicit --max-context) within the elastic pool.
    const size_t avail_kv_chunks = pool_chunks - floor_chunks - one_state_chunks;
    const int max_kv_pages_by_vram = int(std::min<uint64_t>(
        (uint64_t(avail_kv_chunks) * uint64_t(unit)) / uint64_t(kv_page_bytes), uint64_t(model_max_pages)));
    int max_pages = 0;
    if (o.max_context > 0) {
        const int req_pages = o.max_context / kPageTokens;
        const size_t req_kv_chunks = ceil_div(size_t(req_pages) * kv_page_bytes, unit);
        if (floor_chunks + one_state_chunks + req_kv_chunks > pool_chunks)
            return make_error("--max-context {} ({} pages, {:.2f} GiB KV) does not fit in the {:.2f} GiB elastic "
                              "VRAM pool alongside the {:.2f} GiB expert cache floor and 1 state slot (max fitting "
                              "context: {} tokens); lower --max-context or --keep-free-vram-mib",
                              o.max_context, req_pages, gib(int64_t(req_kv_chunks * unit)),
                              gib(int64_t(plan.elastic_pool)), gib(int64_t(floor_chunks * unit)),
                              max_kv_pages_by_vram * kPageTokens);
        max_pages = req_pages;
    } else {
        if (max_kv_pages_by_vram < 1)
            return make_error("too little memory for the minimum configuration: no KV page fits in the {:.2f} GiB "
                              "elastic pool alongside the expert cache floor; lower --keep-free-vram-mib",
                              gib(int64_t(plan.elastic_pool)));
        max_pages = max_kv_pages_by_vram;
    }
    plan.max_context = max_pages * kPageTokens;
    m.prefill_max_tokens = std::min(plan.max_chunk, plan.max_context);
    m.initial_kv_pages = std::min(m.kv_step_pages, max_pages);
    plan.initial_kv_tokens = m.initial_kv_pages * kPageTokens;

    // 8. Reserve fixed decode + elastic prefill buffers on the permanent ChunkPool, plus elastic KvPool, StateSlots,
    // and MoeExecutor. Prefill workspace starts at 0 mapped chunks, lending 100% of its chunks to the expert cache.
    AM_CHECK(m.model->reserve_elastic(*m.chunk_pool, m.decode_limits(cap, plan.max_context),
                                      m.prefill_limits(std::max(m.prefill_max_tokens, cap), plan.max_context)));
    AM_TRY(KvPool kv, KvPool::create(*m.chunk_pool, kvg, max_pages, m.initial_kv_pages));
    m.kv.emplace(std::move(kv));
    AM_TRY(StateSlots states, StateSlots::create(*m.chunk_pool, c.state_layout(), max_slots, /*initial_slots=*/1));
    m.states.emplace(std::move(states));
    if (o.prefix_cache)
        m.cache.emplace(kPageTokens, o.max_cached_snapshots, kKeepRequests);

    const size_t free_for_cache = m.chunk_pool->free_chunks();
    if (MoeExecutor::cache_chunks_for(*m.store, plan.cache_floor, unit) > free_for_cache)
        return make_error("too little memory for the minimum configuration: expert cache floor ({:.2f} GiB) does not "
                          "fit in the {:.2f} GiB left in the elastic pool after initial KV and 1 state slot; lower "
                          "--keep-free-vram-mib",
                          gib(int64_t(floor_chunks * unit)), gib(int64_t(free_for_cache * unit)));

    size_t init_cache_lo = plan.cache_floor;
    size_t init_cache_hi = std::max(init_cache_lo, plan.elastic_pool * 2) + 1;
    while (init_cache_hi - init_cache_lo > 1) {
        const size_t mid = init_cache_lo + (init_cache_hi - init_cache_lo) / 2;
        (MoeExecutor::cache_chunks_for(*m.store, mid, unit) <= free_for_cache ? init_cache_lo : init_cache_hi) = mid;
    }
    if (o.cache_bytes > 0) {
        if (MoeExecutor::cache_chunks_for(*m.store, o.cache_bytes, unit) > free_for_cache)
            return make_error("--debug cache-mib {}: the expert cache must be between its floor {:.0f} MiB and the "
                              "{:.0f} MiB that fit the elastic pool",
                              o.cache_bytes >> 20, mib(int64_t(plan.cache_floor)), mib(int64_t(init_cache_lo)));
        init_cache_lo = o.cache_bytes;
    }
    AM_TRY(MoeExecutor moe,
           MoeExecutor::create(*m.store, *m.chunk_pool, cap, max_cache_req, init_cache_lo, m.prefill_max_tokens));
    m.moe.emplace(std::move(moe));

    if (m.cpu_pool)
        AM_CHECK(m.moe->attach_cpu_pool(&*m.cpu_pool));

    // Startup HostProfile probe and initial TunedParams derivation (ARCHITECTURE.md section 6).
    const bool run_probe = m.cpu_pool.has_value() && o.autotune && o.dump_dir.empty();
    TunedParams tp{
        .cpu_workers = m.cpu_pool ? m.cpu_pool->n_threads() : 0,
        .decode_share = std::nullopt,
        .routed_share = 0.35f,
        .stream_cutoff = MoeExecutor::kDefaultStreamCutoff,
    };
    const double init_residency = m.store->bytes() > 0 ? double(m.moe->cache_bytes()) / double(m.store->bytes()) : 1.0;
    if (run_probe) {
        if (auto prof = probe_host(*m.store, *m.cpu_pool, o.device, cpu, o.probe_min_h2d_s)) {
            const HostProfile& hp = prof.value();
            m.host_profile.emplace(hp);
            tp = derive_initial_params(hp, init_residency, c.n_expert, c.n_expert_used);
            log_info("host profile: PCIe Gen{} x{}, H2D {:.1f} GB/s ({:.0f} us/exp), CPU {} ({} workers, {} phys "
                     "cores) {:.1f} GB/s ({:.0f} us/exp @1t, +{:.1f} us/tok), concurrent H2D {:.1f} + CPU {:.1f} GB/s",
                     hp.pcie.gen, hp.pcie.width, hp.h2d_gb_s, hp.fetch_us, cpu_isa_name(hp.cpu_isa), hp.cpu_workers,
                     hp.physical_cores, hp.cpu_gb_s, hp.cpu_us, hp.cpu_token_us, hp.concurrent_h2d_gb_s,
                     hp.concurrent_cpu_gb_s);
        } else {
            log_warn("autotune: host probe skipped ({})", prof.error().message);
        }
    }

    // Apply each knob: explicit --debug override locks that knob; otherwise autotune owns it.
    if (o.decode_fetch_share.has_value()) {
        m.tune_decode.store(false, std::memory_order_release);
        m.decode_share_cfg.store(*o.decode_fetch_share, std::memory_order_release);
        if (*o.decode_fetch_share >= 0.0f) {
            m.moe->set_decode_fetch_share(*o.decode_fetch_share, m.stream->get());
            m.applied_decode_share = *o.decode_fetch_share;
        }
    } else if (run_probe && m.host_profile) {
        m.decode_seed_index = ShareTuner::snap(tp.decode_share);
        m.tune_decode.store(true, std::memory_order_release);
        if (tp.decode_share) {
            m.moe->set_decode_fetch_share(*tp.decode_share, m.stream->get());
            m.applied_decode_share = *tp.decode_share;
        }
    }

    if (o.routed_fetch_share.has_value()) {
        m.tune_routed = false;
        m.routed_use_cpu = *o.routed_fetch_share >= 0.0f && o.dump_dir.empty();
        m.moe->set_routed_use_cpu(m.routed_use_cpu);
        if (*o.routed_fetch_share >= 0.0f)
            m.moe->set_routed_fetch_share(*o.routed_fetch_share, m.stream->get());
    } else if (run_probe && m.host_profile) {
        m.tune_routed = true;
        m.routed_use_cpu = tp.routed_share.has_value();
        m.moe->set_routed_use_cpu(m.routed_use_cpu);
        if (tp.routed_share)
            m.moe->set_routed_fetch_share(*tp.routed_share, m.stream->get());
    } else {
        m.routed_use_cpu = false;
        m.moe->set_routed_use_cpu(false);
    }

    const int init_cutoff = o.stream_cutoff.value_or(tp.stream_cutoff);
    m.moe->set_stream_cutoff(init_cutoff);
    if (!o.stream_cutoff.has_value() && run_probe && m.host_profile) {
        m.tune_cutoff = true;
        m.cutoff_tuner.emplace(init_cutoff, 512, 4096);
    }
    m.last_tuned_cache_bytes = m.moe->cache_bytes();
    m.stream->sync();

    log_info(
        "autotune: decode={}, routed prefill={}, stream cutoff={} tokens ({}, cache residency {:.0f}%)",
        o.decode_fetch_share
            ? (*o.decode_fetch_share < 0.0f ? std::string("plain (--debug decode-share)")
                                            : std::format("split {:.2f} (--debug decode-share)", *o.decode_fetch_share))
            : (m.tune_decode.load()
                   ? std::format("online A/B seeded at {}",
                                 tp.decode_share ? std::format("split {:.2f}", *tp.decode_share) : std::string("plain"))
                   : std::string("plain (autotune off)")),
        o.routed_fetch_share
            ? (*o.routed_fetch_share < 0.0f
                   ? std::string("GPU-only (--debug routed-share)")
                   : std::format("hybrid {:.2f} (--debug routed-share)", *o.routed_fetch_share))
            : (!run_probe || !m.host_profile
                   ? std::string("GPU-only (autotune off)")
                   : (m.routed_use_cpu ? std::format("hybrid {:.2f} (from HostProfile)", *tp.routed_share)
                                       : std::string("GPU-only (high cache residency)"))),
        init_cutoff,
        o.stream_cutoff ? "--debug stream-cutoff"
                        : (m.tune_cutoff ? "online CutoffTuner seeded from HostProfile" : "default, autotune off"),
        init_residency * 100.0);

    // 9. Capture final decode graphs once over the permanent fixed decode + VirtualBuffer addresses.
    const Stopwatch capture;
    if (m.use_graphs)
        AM_CHECK(m.capture_decode_graphs(plan.max_context));
    const double capture_ms = capture.elapsed_ms();

    // 10. Finalize and log the memory plan.
    plan.kv = m.kv->mapped_bytes();
    plan.states = m.states->mapped_bytes();
    plan.workspace = m.model->fixed_step_bytes() + m.moe->scratch_bytes() + m.sampler_dev->bytes();
    plan.cache = m.moe->cache_bytes();
    plan.cache_mapped = m.moe->mapped_cache_bytes();
    const int64_t used_final = used();
    plan.unaccounted = used_final - int64_t(plan.dense + plan.elastic_pool + plan.workspace + plan.graphs);
    plan.left = engine_budget - used_final;
    m.record_snapshot();

    log_info("engine: sequence cap {} ({}), max_context {} ({}, {} pages of {}, initial {} tokens), prefill chunks "
             "of up to {} tokens (solo) / {} tokens (concurrent)",
             cap,
             cap == o.max_seqs ? std::format("the {}", o.max_seqs)
                               : std::format("lowered from {}: states and step buffers don't fit next to the cache "
                                             "floor",
                                             o.max_seqs),
             plan.max_context, o.max_context > 0 ? "from --max-context" : "auto: largest fitting elastic pool",
             max_pages, kPageTokens, plan.initial_kv_tokens, m.prefill_max_tokens, m.concurrent_max_chunk);
    if (m.use_graphs)
        log_info("engine: decode steps replay a CUDA graph per sequence count 1..{} across {} context bucket(s) ({}), "
                 "captured in {:.0f} ms (valid across elastic resizes); prefill chunks run eagerly",
                 cap, m.graph_buckets.size(), m.cpu_pool ? "plain + CPU-split arms" : "plain arm", capture_ms);
    else
        log_info("engine: decode steps run eagerly ({})",
                 o.decode_graphs ? "--debug dump syncs inside the step" : "--debug graphs=off");
    log_info("memory plan: CUDA context {:.2f} GiB (measured, see the budget)", gib(int64_t(plan.context)));
    log_info("memory plan: dense weights {:.2f} GiB (the model's dense tensors)", gib(int64_t(plan.dense)));
    log_info("memory plan: fixed decode workspace {:.0f} MiB (step buffers for up to {} sequences at context {}: "
             "{:.0f} MiB; expert tables and decode scratch {:.0f} MiB; sampler {:.0f} MiB; prefill workspace is "
             "elastic)",
             mib(int64_t(plan.workspace)), cap, plan.max_context, mib(int64_t(m.model->fixed_step_bytes())),
             mib(int64_t(m.moe->scratch_bytes())), mib(int64_t(m.sampler_dev->bytes())));
    if (m.use_graphs)
        log_info("memory plan: decode graphs {:.0f} MiB (measured: free VRAM before and after their first capture)",
                 mib(int64_t(plan.graphs)));
    log_info("memory plan: elastic pool {:.2f} GiB ({} chunks of {} MiB, sized after {:.0f} ms warm-up):",
             gib(int64_t(plan.elastic_pool)), m.chunk_pool->total_chunks(), unit >> 20, warm_ms);
    log_info("memory plan:   KV {:.2f} GiB mapped ({} / {} tokens, {} / {} pages x {} QSA layers)",
             gib(int64_t(plan.kv)), plan.initial_kv_tokens, plan.max_context, m.initial_kv_pages, max_pages,
             kvg.n_attn_layers);
    log_info("memory plan:   states {:.2f} GiB mapped (1 / {} slots x {:.1f} MiB)", gib(int64_t(plan.states)),
             max_slots, mib(int64_t(m.states->bytes_per_slot())));
    log_info("memory plan:   expert cache {:.2f} GiB logical, {:.2f} GiB mapped ({}; floor {:.2f} GiB); {} chunks free",
             gib(int64_t(plan.cache)), gib(int64_t(plan.cache_mapped)),
             o.cache_bytes > 0 ? "capped by --debug cache-mib" : "reclaims all remaining chunks",
             gib(int64_t(plan.cache_floor)), m.chunk_pool->free_chunks());
    log_info("memory plan: unaccounted {:.0f} MiB (measured use minus the regions: kernel local memory, allocation "
             "rounding); {:.0f} MiB of the budget left free",
             mib(plan.unaccounted), mib(plan.left));
    if (m.cache) {
        const MoeCacheStats stats = m.moe->stats(m.stream->get());
        int expert_slots = 0;
        for (const MoeCacheStats::Pool& pool : stats.pools)
            expert_slots += pool.slots;
        const double slot_bytes = expert_slots > 0 ? double(m.moe->cache_bytes()) / expert_slots : 0.0;
        log_info("prefix cache: up to {} GDN snapshots (policy default), prefixes the last {} admissions touched "
                 "evicted last; snapshots at the last page boundary of each prefill chunk and every {} decode tokens "
                 "({} ping-pong slots per sequence); one snapshot is {:.1f} MiB = {:.1f} expert slots of {:.2f} MiB "
                 "(the cache's mean)",
                 m.cache->max_snapshots(), m.cache->keep_requests(), kPageTokens, kDecodeSnapshotSlots,
                 mib(int64_t(m.states->bytes_per_slot())),
                 slot_bytes > 0.0 ? double(m.states->bytes_per_slot()) / slot_bytes : 0.0,
                 slot_bytes / double(1 << 20));
    } else {
        log_info("prefix cache: off (--debug prefix-cache=off)");
    }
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

ElasticSnapshot Engine::elastic_snapshot() const {
    std::lock_guard lock(impl_->mu);
    return impl_->snapshot;
}

void Engine::set_decode_share(std::optional<float> share) {
    impl_->tune_decode.store(false, std::memory_order_release);
    impl_->decode_share_cfg.store(share ? std::clamp(*share, 0.0f, 1.0f) : -1.0f, std::memory_order_release);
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
    if (request.prompt.size() > size_t(m.plan.max_context))
        return reject(std::format("the prompt has {} tokens, more than the {}-token context", request.prompt.size(),
                                  m.plan.max_context));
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
        // 1. Wait when idle; shrink elastic KV/states back to hysteresis floors before sleeping.
        {
            std::unique_lock lock(m.mu);
            if (m.running.empty() && m.queue.empty() && !m.stopping) {
                lock.unlock();
                m.shrink_at_idle();
                lock.lock();
            }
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
        }

        // 2. Admit queued requests while sequence cap and elastic VRAM allow.
        while (m.running.size() < size_t(m.plan.max_seqs)) {
            Pending cand;
            {
                std::lock_guard lock(m.mu);
                if (m.queue.empty())
                    break;
                cand = std::move(m.queue.front());
                m.queue.pop_front();
            }
            if (cand.channel->cancelled()) {
                cand.channel->finish({.reason = FinishReason::Cancelled,
                                      .error = {},
                                      .prompt_tokens = int(cand.request.prompt.size()),
                                      .completion_tokens = 0});
                continue;
            }
            // KV for the prompt past the cached prefix and for the running prompts' pages not allocated yet, and the
            // live state slot. The hit stays locked while room is made, so it can't be evicted for it.
            PrefixCache::Match hit = m.cache ? m.cache->match(cand.request.prompt) : PrefixCache::Match{};
            int pages = pages_for(int64_t(cand.request.prompt.size())) - hit.tokens / kPageTokens;
            for (const Sequence& s : m.running)
                if (!s.done)
                    pages += std::max(0, pages_for(s.n_prompt) - int(s.pages.size()));
            if (!m.make_room(pages, 1)) {
                if (m.cache)
                    m.give_back(m.cache->release(hit.lock));
                if (m.running.empty()) {
                    cand.channel->finish({.reason = FinishReason::Error,
                                          .error = "prompt does not fit in elastic VRAM",
                                          .prompt_tokens = int(cand.request.prompt.size()),
                                          .completion_tokens = 0});
                    continue;
                }
                // Concurrent sequences exceed elastic VRAM: defer admission until a running sequence finishes.
                std::lock_guard lock(m.mu);
                m.queue.push_front(std::move(cand));
                break;
            }
            m.admit(std::move(cand), std::move(hit));
        }

        for (Sequence& s : m.running)
            if (s.channel->cancelled())
                m.finish(s, FinishReason::Cancelled);
        std::erase_if(m.running, [](const Sequence& s) { return s.done; });
        m.step();
    }
    m.finish_all("engine stopped");
}

} // namespace am
