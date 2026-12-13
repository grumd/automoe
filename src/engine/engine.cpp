#include "engine/engine.h"

#include "base/cpu.h"
#include "base/host_memory.h"
#include "base/log.h"
#include "base/time.h"
#include "engine/prefix_cache.h"
#include "engine/spec.h"
#include "gpu/device.h"
#include "gpu/doorbell.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"
#include "model/qwen4/dflash_draft.h"
#include "model/qwen4/mtp_draft.h"
#include "model/qwen4/qwen4.h"
#include "model/qwen4/vision/vision.h"
#include "runtime/cpu_moe.h"
#include "runtime/moe.h"
#include "runtime/p2p.h"
#include "model/qwen4/ple_hash.h"
#include "runtime/host_tier.h"
#include "runtime/kv_pool.h"
#include "runtime/row_store.h"
#include "runtime/state_slots.h"
#include "runtime/tuner.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <deque>
#include <format>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace am {

namespace {

// A multiple of the indexer's compress ratio, and the x64 boundary GDN snapshots use (ARCHITECTURE.md 4).
constexpr int kPageTokens = 64;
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

int pages_for(int64_t tokens) {
    return int((tokens + kPageTokens - 1) / kPageTokens);
}

// Proposal candidate rows carried from the draft step into the verify kernel (both device and pinned upload staging).
size_t spec_candidate_bytes(int verify_max_w) {
    if (verify_max_w <= 1)
        return 0;
    const size_t n = size_t(verify_max_w - 1) * size_t(kernels::kDraftCandidates);
    return align_up(n * sizeof(int32_t)) + align_up(n * sizeof(float));
}

// The sampler's device buffers for up to n_seqs sequences and verify width verify_max_w:
// params, optional spec meta (drafts, slot, n_accepted, proposal candidates), then the sampler workspace.
size_t sampler_bytes(int n_seqs, int verify_max_w, int64_t n_vocab) {
    const size_t ws =
        std::max(kernels::sample_workspace_bytes(n_seqs, n_vocab),
                 verify_max_w > 1 ? kernels::speculative_accept_workspace_bytes(1, verify_max_w, n_vocab) : size_t(0));
    const size_t spec_meta = verify_max_w > 1 ? align_up(size_t(verify_max_w) * sizeof(int32_t)) +
                                                    2 * align_up(sizeof(int32_t)) + spec_candidate_bytes(verify_max_w)
                                              : 0;
    return align_up(size_t(n_seqs) * sizeof(kernels::SamplingParams)) + spec_meta + align_up(ws);
}

constexpr int kMaxNgramDraft = 16; // hard cap for --spec-ngram-n-max (DraftPolicy::kMaxWidth)
// The two-chunk prefill pipeline stops losing to the eager path at this chunk length. Measured on the reference
// machine at 1k/2k/4k; below it the fill/drain layer outweighs the hidden all-reduce.
constexpr int kPrefillPipelineMinTokens = 1024;
// Conservative per-rank estimate of one CPU-split decode/verify graph set, subtracted in the CPU-pool fit
// bound. Split graphs are captured during warm-up, before the measured graph reserve exists; the
// measured plain set on the reference config is ~262 MiB, so 512 MiB over-estimates and errs toward creating
// a pool (the cost of a needless pool is sleeping threads; the cost of a missing one is a GPU-only engine).
constexpr size_t kEstSplitGraphReserveBytes = size_t(512) << 20;

// A draft round's candidate distribution, in the shape the verify path stages: [n_tokens, n_cand] host rows.
struct ProposalCandidates {
    int n_tokens = 0;
    const int32_t* cand_ids = nullptr;
    const float* cand_q = nullptr;
    int n_cand = 0;
};

// Per-request speed reports: decode every 5 s, prefill at every chunk boundary.
constexpr int64_t kDecodeReportNs = 5'000'000'000;
// UTF-8 plus-minus, so the source stays ASCII.
constexpr const char* kPlusMinus = "\xC2\xB1";

// Throughput of one request's own steps: total tokens over total time, with the sample SD of the per-step rates.
struct SpeedMeter {
    int64_t tokens = 0;
    double ms = 0.0;
    int samples = 0;
    double mean_tps = 0.0;
    double tps_m2 = 0.0;

    void observe(int n, double elapsed_ms) {
        if (n <= 0 || elapsed_ms <= 0.0)
            return;
        tokens += n;
        ms += elapsed_ms;
        ++samples;
        const double tps = 1000.0 * double(n) / elapsed_ms;
        const double delta = tps - mean_tps;
        mean_tps += delta / double(samples);
        tps_m2 += delta * (tps - mean_tps);
    }

    double tps() const { return ms > 0.0 ? 1000.0 * double(tokens) / ms : 0.0; }
    double sd() const {
        if (samples < 2)
            return 0.0;
        const double var = tps_m2 / double(samples - 1);
        return var > 0.0 ? std::sqrt(var) : 0.0;
    }
};

std::string speed_text(const SpeedMeter& meter) {
    return std::format("{:.0f}{}{:.0f} t/s", meter.tps(), kPlusMinus, meter.sd());
}

struct Pending {
    Request request;
    std::shared_ptr<Channel> channel;
};

// A request's images after the tower ran on rank 0: the persistent per-rank embedding blocks and the prompt spans
// that point into them.
struct EncodedImages {
    std::vector<gpu::DeviceBuffer> buffers; // rank r's [total_rows, n_embd] block
    std::vector<ImageSlice> slices;         // per-rank pointers into buffers
    size_t rows = 0;
    std::optional<gpu::Event> encode_start; // timing events on rank 0's stream, read after the first chunk
    std::optional<gpu::Event> encode_end;
};

struct Sequence {
    uint64_t id = 0;
    std::shared_ptr<Channel> channel;
    Request request;
    std::vector<int32_t> tokens; // the prompt, then every sampled token
    // A token's KV cell (its ordinal: pages, PLE rank, snapshots, context bound) and its IMROPE position are
    // separate. Text has cell == position and prompt_positions stays empty; an image's cells can share one t.
    std::vector<std::array<int32_t, 4>> prompt_positions; // one (t,y,x,z) per prompt cell; empty for text
    int64_t gen_pos0 = 0;   // position of the first generated token
    int64_t next_pos = 0;   // position of tokens[n_done]
    bool cache_this_request = true; // false for a request with a position table (prefix-cache v1)
    int n_prompt = 0;
    int64_t n_done = 0; // cells whose KV and state are written
    int n_generated = 0;
    int slot = -1;
    std::vector<int32_t> pages; // the page table: [0, cached_tokens) the cache's, then the sequence's own
    bool done = false;
    // Image requests: the tower's embeddings, one [N, n_embd] block per rank, alive from admission until
    // the last prefill chunk is enqueued. Decode steps never see them.
    std::vector<gpu::DeviceBuffer> image_buffers;
    std::vector<ImageSlice> image_slices;
    size_t image_rows = 0;                        // rows held in the engine's vision headroom (image_buffers' capacity)
    std::optional<gpu::Event> image_encode_start; // GPU encode time, reported after the first prefill chunk
    std::optional<gpu::Event> image_encode_end;
    // Prefix cache (ARCHITECTURE.md 4). The sequence locks the node it resumed from (the cache's pages it
    // reads); at finish its tip goes to the cache and the node it resumed from retires.
    PrefixCache::Node* lock = nullptr;
    PrefixCache::Node* resumed = nullptr;
    int cached_tokens = 0; // P, reused at admission (Finish::cached_tokens)
    int64_t tip = 0;       // the turn edge T; a snapshot there when T > P
    int tip_slot = -1;     // the snapshot at T, from the prefill chunk containing T until finish
    bool tip_written = false;
    // Speculative decoding and DFlash2.
    SuffixDrafter drafter;
    int mtp_slot = -1;    // this sequence's MtpDraft chain, -1 when MTP is off
    int dflash_slot = -1; // this sequence's DFlash2 draft ring, -1 when DFlash is off
    // Speculation, per request (logged at finish; the engine keeps the session totals).
    uint64_t spec_rounds = 0;
    uint64_t spec_plain = 0;
    uint64_t spec_ngram = 0;
    uint64_t spec_drafted = 0;
    uint64_t spec_accepted = 0;
    uint64_t spec_mtp_rounds = 0;    // rounds whose drafts came from the MTP chain
    uint64_t spec_dflash_rounds = 0; // rounds whose drafts came from the DFlash2 draft
    uint64_t spec_dflash_gated = 0;  // dflash drafts dropped by --spec-dflash-p-min
    double spec_dflash_block_ms = 0; // the draft block forward, summed over calls
    double spec_dflash_selector_ms = 0;
    double spec_dflash_verify_ms = 0; // the target verify steps a dflash round took
    // Rounds accepting draft position i (prefix-inclusive): the draft chain's acceptance per position, for the logs.
    std::array<uint64_t, kMaxNgramDraft> spec_acc_pos{};
    uint64_t spec_mtp_ready_miss = 0; // n-gram had no window and the MTP chain was not ready
    uint64_t spec_mtp_fail = 0;       // n-gram had no window, the MTP draft call failed
    uint64_t spec_mtp_gated = 0;      // n-gram had no window, every MTP draft was below p_min
    // Per-request speed reports.
    SpeedMeter prefill_speed;
    SpeedMeter decode_speed;
    int64_t decode_report_ns = 0;

    bool prefilling() const { return n_done < n_prompt; }

    // The one place that knows the sequence's positions: text is (cell, cell, cell, cell); a vision prompt cell reads
    // its table; a generated (text) cell advances from gen_pos0.
    std::array<int32_t, 4> pos4_of_cell(int64_t cell) const {
        if (prompt_positions.empty())
            return {int32_t(cell), int32_t(cell), int32_t(cell), int32_t(cell)};
        if (cell < int64_t(prompt_positions.size()))
            return prompt_positions[size_t(cell)];
        const int64_t t = gen_pos0 + cell - n_prompt;
        return {int32_t(t), int32_t(t), int32_t(t), int32_t(t)};
    }
};

void log_prefill(const Sequence& s) {
    log_info("req {}: prefill {} ({}/{} tokens, {} cached, {:.1f} s)", s.id, speed_text(s.prefill_speed),
             s.n_done - s.cached_tokens, s.n_prompt - s.cached_tokens, s.cached_tokens, s.prefill_speed.ms / 1000.0);
}

// The draft chain's acceptance per draft position, "68%/31%/12%" down to its deepest accepted one. Empty when the
// request never drafted, so the n-gram-only and spec-off runs are unchanged.
std::string spec_accept_text(const Sequence& s) {
    if (s.spec_mtp_rounds == 0 && s.spec_dflash_rounds == 0)
        return {};
    const uint64_t rounds = s.spec_dflash_rounds > 0 ? s.spec_dflash_rounds : s.spec_mtp_rounds;
    std::string out = s.spec_dflash_rounds > 0 ? "dflash accept " : "mtp accept ";
    for (size_t i = 0; i < s.spec_acc_pos.size(); ++i) {
        if (i > 0) {
            if (s.spec_acc_pos[i] == 0)
                break;
            out += '/';
        }
        out += std::format("{}%", 100 * s.spec_acc_pos[i] / rounds);
    }
    return out;
}

// Adds one decode step or speculative round and reports every 5 s of decode time.
void note_decode(Sequence& s, int tokens, double elapsed_ms) {
    s.decode_speed.observe(tokens, elapsed_ms);
    const int64_t now = now_ns();
    if (s.decode_report_ns == 0) {
        s.decode_report_ns = now;
        return;
    }
    if (now - s.decode_report_ns < kDecodeReportNs)
        return;
    s.decode_report_ns = now;
    const std::string accept = spec_accept_text(s);
    log_info("req {}: decode {} ({} tokens){}", s.id, speed_text(s.decode_speed), s.decode_speed.tokens,
             accept.empty() ? "" : ", " + accept);
}

void log_decode_final(const Sequence& s, const char* state) {
    const std::string accept = spec_accept_text(s);
    const std::string extra = accept.empty() ? "" : ", " + accept;
    if (s.decode_speed.samples == 0)
        log_info("req {}: decode {}, n/a (0 tokens){}", s.id, state, extra);
    else
        log_info("req {}: decode {}, {} ({} tokens, {:.1f} s){}", s.id, state, speed_text(s.decode_speed),
                 s.decode_speed.tokens, s.decode_speed.ms / 1000.0, extra);
}

struct PleReadAhead {
    bool valid = false;
    bool in_flight = false;
    uint64_t seq_id = 0;
    int64_t start_tok = 0;
    int n_tokens = 0;
    int buf_idx = 0;
};

struct NextPleAhead {
    const Sequence* seq = nullptr;
    int64_t start_tok = 0;
    int n_tokens = 0;
    int buf_idx = 0;
};

} // namespace

struct Engine::Impl {
    // Per-GPU state for rank r (1 rank for single GPU, 2 ranks for TP=2).
    // Declaration order matters: model, kv, states, moe hold VirtualBuffers into chunk_pool (destroyed before it);
    // moe uses store (destroyed before it); kv and states attach to host_tier (destroyed before it).
    struct Rank {
        int device = 0;
        std::optional<gpu::ChunkPool> chunk_pool;
        std::optional<Qwen4> model;
        std::optional<ExpertStore> store;
        std::optional<HostTier> host_tier;
        std::optional<KvPool> kv;
        std::optional<StateSlots> states;
        std::optional<MoeExecutor> moe;
        std::optional<gpu::Stream> stream;
        std::optional<gpu::Stream> stream_b; // two-chunk prefill: the second chunk's stream (TP=2 only)
        std::optional<gpu::Event> step_done;
        std::vector<gpu::Graph> decode_graphs;                    // plain arm: [bucket * max_seqs + (n - 1)]
        std::vector<gpu::Graph> decode_split_graphs;              // CPU-split arm (ranks with a pool)
        std::vector<std::vector<gpu::Graph>> verify_graphs;       // MTP verify plain: [W - 2][bucket]
        std::vector<std::vector<gpu::Graph>> verify_split_graphs; // MTP verify CPU-split: [W - 2][bucket]
        std::optional<VerifyScratch> verify_scratch;              // non-mutating verify stash (1 seq x verify_max_w)
        std::optional<gpu::DeviceBuffer> spec_commit; // rank > 0: 2 int32s (slot, n_acc) for StateSlots::commit
    };

    // Set by create(), read-only afterwards.
    int device = 0; // rank 0 device
    MemoryPlan plan;
    int64_t n_vocab = 0;
    int n_prev = 0; // PLE n-gram predecessors per token
    int concurrent_max_chunk = 0;
    int prefill_max_tokens = 0;
    int kv_step_pages = 0;
    int initial_kv_pages = 0;
    size_t cache_cap_bytes = 0; // 0 = uncapped (up to moe->max_cache_bytes()); >0 = --debug cache-mib
    size_t image_rows_in_use = 0; // rows of the per-GPU vision headroom held by admitted image requests
    std::string dump_dir;       // --debug dump: served steps only, not the warm-up
    // ple_ready and ple_ahead_buf outlive ple_rows so ~RowStore() joins I/O workers before freeing them.
    std::optional<gpu::Doorbell> ple_ready;
    std::array<std::optional<gpu::PinnedBuffer>, 2> ple_ahead_buf;
    std::optional<RowStore> ple_rows;
    // cpu_pools (one per rank over that rank's sliced store) and tp outlive ranks (~MoeExecutor
    // unbinds from its pool; models reference tp). Indexed by rank; all-or-none across ranks.
    std::vector<std::optional<CpuMoePool>> cpu_pools;
    std::optional<TpComm> tp;
    std::optional<TpComm> tp_b; // the second stream's communicator (two-chunk prefill)
    std::vector<Rank> ranks;
    std::optional<PrefixCache> cache;              // nullopt with --debug prefix-cache=off
    std::optional<gpu::DeviceBuffer> sampler_dev;  // [max_seqs] params, then the sampler workspace (rank 0)
    std::optional<gpu::PinnedBuffer> sampler_host; // [max_seqs] params staging, then [max_seqs] sampled ids (mapped)
    kernels::SamplingParams* params_dev = nullptr;
    void* sample_ws = nullptr;
    size_t sample_ws_bytes = 0;
    kernels::SamplingParams* params_host = nullptr;
    int32_t* sampled_ids = nullptr;
    // Speculative decoding: verify accept/commit buffers (rank 0) + policy + MTP state.
    int32_t* spec_drafts_dev = nullptr;
    int32_t* spec_slot_dev = nullptr;
    int32_t* spec_n_acc_dev = nullptr;
    int32_t* spec_cand_ids_dev = nullptr;
    float* spec_cand_q_dev = nullptr;
    int32_t* spec_drafts_host = nullptr;
    int32_t* spec_slot_host = nullptr;
    int32_t* spec_out_tokens_host = nullptr;
    int32_t* spec_n_acc_host = nullptr;
    int32_t* spec_cand_ids_host = nullptr;
    float* spec_cand_q_host = nullptr;
    bool use_mtp = false;
    bool use_ngram = false;
    int mtp_k = 0;
    int ngram_k = 0;             // --spec-ngram-n-max: n-gram drafts per round
    float mtp_p_min = 0.0f;      // drop MTP drafts below this proposal probability
    bool use_dflash = false;     // --spec dflash loaded and enabled
    int dflash_k = 0;            // --spec-dflash-n-max
    float dflash_p_min = 0.0f;   // --spec-dflash-p-min
    DflashConfig dflash_config;
    std::optional<DflashDraft> dflash_draft; // bound draft weights; the caller's GgufModel must outlive the engine
    std::optional<DflashModel> dflash;       // rank-0 draft state and forward
    std::vector<int> free_dflash_slots;      // draft ring slots, one per running sequence
    int verify_max_w = 1;                   // 1 when speculation is off
    std::optional<MtpDraft> mtp;            // the model's MTP draft chains, one per running sequence
    DraftPolicy draft_policy{DraftPolicy::kMaxWidth};
    uint64_t spec_rounds = 0;
    uint64_t spec_drafted = 0;
    uint64_t spec_accepted = 0;
    uint64_t spec_plain = 0;        // rounds that ran as a plain W=1 step while speculation was on
    uint64_t spec_gated = 0;        // MTP drafts dropped by --spec-mtp-p-min
    uint64_t spec_dflash_rounds = 0; // DFlash2 rounds (also counted in spec_rounds)
    uint64_t spec_dflash_gated = 0;  // DFlash2 proposals dropped by --spec-dflash-p-min
    bool use_graphs = false;
    std::vector<int> graph_buckets;             // ascending max_context buckets, ending with max_context
    std::atomic<float> decode_share_cfg{-1.0f}; // < 0 = plain arm; [0, 1] = CPU-split fetch share (when locked)
    std::atomic<bool> tune_decode{false};       // true while decode share is tuned online by ShareTuner
    float applied_decode_share = -1.0f;         // last share uploaded to device (engine thread only)
    bool routed_use_cpu = true;                 // whether routed prefill splits least-routed misses to CPU
    bool tune_routed = false;                   // true while routed prefill share follows cache residency
    bool tune_cutoff = false;                   // true while prefill stream cutoff is tuned online by CutoffTuner
    std::optional<HostProfile> host_profile;
    int decode_seed_index = ShareTuner::kPlainIndex;
    std::map<std::pair<int, int>, ShareTuner> share_tuners; // keyed by (batch_size, verify_width)
    std::optional<CutoffTuner> cutoff_tuner;
    size_t last_tuned_cache_bytes = 0;

    Rank& r0() { return ranks[0]; }
    const Rank& r0() const { return ranks[0]; }
    // Pools are created symmetrically (all ranks or none), so rank 0's presence decides.
    bool has_cpu_pools() const { return !cpu_pools.empty() && cpu_pools[0].has_value(); }
    // The one shared "fully resident" predicate: every expert fits in the VRAM cache. The pool
    // fit test in create() is this predicate's conservative pre-warmup bound estimate, used only because the
    // cache does not exist yet when pools must be created so warm-up can capture the split arm.
    bool cache_fully_resident() const {
        return r0().store && r0().store->bytes() > 0 && r0().moe && r0().moe->cache_bytes() >= r0().store->bytes();
    }
    void sync_all_streams() {
        for (Rank& rk : ranks) {
            if (rk.stream_b)
                rk.stream_b->sync();
            rk.stream->sync();
        }
    }
    int alloc_kv_page() {
        const int id = r0().kv->allocate();
        for (size_t r = 1; r < ranks.size(); ++r)
            if (ranks[r].kv->allocate() != id)
                fatal("Engine: KvPool page allocation diverged across TP ranks");
        return id;
    }
    void release_kv_page(int32_t page) {
        for (Rank& rk : ranks) {
            gpu::set_device(rk.device);
            rk.kv->invalidate_pages(std::span(&page, 1), rk.stream->get());
            rk.kv->release(page);
        }
    }
    int alloc_state_slot() {
        const int id = r0().states->allocate();
        for (size_t r = 1; r < ranks.size(); ++r)
            if (ranks[r].states->allocate() != id)
                fatal("Engine: StateSlots allocation diverged across TP ranks");
        return id;
    }
    void release_state_slot(int slot) {
        for (Rank& rk : ranks)
            rk.states->release(slot);
    }
    void reset_state_slot(int slot) {
        for (Rank& rk : ranks) {
            gpu::set_device(rk.device);
            rk.states->reset(slot, *rk.stream);
        }
    }
    void copy_state_slot(int dst, int src) {
        for (Rank& rk : ranks) {
            gpu::set_device(rk.device);
            rk.states->copy(dst, src, *rk.stream);
        }
    }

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
    bool cur_prefill_split = false;
    bool pipeline_enabled = true;       // --debug pipeline=off
    int pipeline_min_tokens = 0;        // plan-derived floor for the two-chunk pipeline
    std::string logit_dump;             // --debug logit-dump=FILE
    const float* last_logits = nullptr; // rank 0's logits row from the last eager step
    std::vector<Sequence*> step_batch;
    std::vector<int32_t> step_tokens;
    std::vector<int32_t> step_prev;
    std::vector<kernels::SamplingParams> step_params;
    StepPlan step_plan;

    ModelRuntime runtime(size_t r, uint64_t ple_wait_seq = 0, const void* ple_prefetched_raw = nullptr,
                         bool verify = false) {
        Rank& rk = ranks[r];
        const void* ple_ptr = ple_prefetched_raw;
        if (r > 0 && ple_ptr == nullptr && ple_rows.has_value())
            ple_ptr = r0().model->ple_raw_ptr();
        return {.moe = &*rk.moe,
                .kv = &*rk.kv,
                .states = &*rk.states,
                .ple_rows = ple_rows ? &*ple_rows : nullptr,
                .ple_ready = (ple_ready && ple_wait_seq > 0) ? &*ple_ready : nullptr,
                .ple_wait_seq = ple_wait_seq,
                .ple_prefetched_raw = ple_ptr,
                .tp = tp ? &*tp : nullptr,
                .tp_b = tp_b ? &*tp_b : nullptr,
                .stream_b = rk.stream_b ? rk.stream_b->get() : nullptr,
                .verify_scratch = (verify && rk.verify_scratch) ? &*rk.verify_scratch : nullptr};
    }
    // The MTP block's services on every rank: no PLE read-ahead and no verify scratch.
    std::vector<ModelRuntime> mtp_runtimes() {
        std::vector<ModelRuntime> rts;
        rts.reserve(ranks.size());
        for (size_t r = 0; r < ranks.size(); ++r)
            rts.push_back(runtime(r, 0, nullptr, /*verify=*/false));
        return rts;
    }
    StepLimits decode_limits(int max_seqs, int max_context) const {
        const int max_tok = std::max(max_seqs, verify_max_w);
        // The draft block always projects its whole 8-row block through the target's LM head, even when fewer rows
        // are proposed, so the fixed logits rows cover the block size too.
        const int logit_rows = std::max(max_tok, use_dflash ? dflash_config.block_size : 0);
        return {.max_tokens = max_tok,
                .max_seqs = max_seqs,
                .max_context = max_context,
                .max_logit_rows = logit_rows,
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
    // The decode/verify graph bucket that covers `shape` (buckets ascend; the last spans max_context).
    size_t graph_bucket_for(const StepShape& shape) const {
        for (size_t b = 0; b < graph_buckets.size(); ++b)
            if (shape.max_context <= graph_buckets[b])
                return b;
        return graph_buckets.size() - 1;
    }
    // Replays one graph per rank on its stream (the caller picked plain vs CPU-split arm).
    template <class PickGraph>
    void launch_graph_ranks(int64_t seq, PickGraph&& pick) {
        for (size_t r = 0; r < ranks.size(); ++r) {
            Rank& rk = ranks[r];
            gpu::set_device(rk.device);
            pick(r).launch(*rk.stream, seq);
        }
    }
    // Eager enqueue on every rank. With two ranks they launch concurrently: 40 eager layers exceed one GPU's command
    // pushbuffer (~1024 kernels), so launching rank 0 first would stall at its first P2P all-reduce.
    template <class Enqueue>
    Status launch_eager_ranks(const StepShape& shape, bool use_cpu, Enqueue&& enqueue) {
        if (ranks.size() == 2) {
            Status r1_st;
            std::thread t1([&] {
                gpu::set_device(ranks[1].device);
                ranks[1].moe->set_decode_use_cpu(use_cpu);
                r1_st = enqueue(1, shape);
            });
            gpu::set_device(ranks[0].device);
            ranks[0].moe->set_decode_use_cpu(use_cpu);
            Status st = enqueue(0, shape);
            t1.join();
            return st.ok() && !r1_st.ok() ? std::move(r1_st) : std::move(st);
        }
        gpu::set_device(ranks[0].device);
        ranks[0].moe->set_decode_use_cpu(use_cpu);
        return enqueue(0, shape);
    }
    // Fence the step's staging and record its done event on every rank; sync_step_done waits for them and closes the
    // MoeExecutor step. Split so run_step can start the next PLE read-ahead while the GPU finishes.
    void record_step_done() {
        for (Rank& rk : ranks) {
            rk.model->fence_staging(rk.stream->get());
            rk.step_done->record(*rk.stream);
        }
    }
    void sync_step_done() {
        for (Rank& rk : ranks)
            rk.step_done->sync();
        for (Rank& rk : ranks)
            rk.moe->end_decode_step();
    }
    StepShape verify_shape(int W, int max_context) const {
        return {.n_seqs = 1, .n_seq_tokens = W, .max_context = max_context, .all_logits = true};
    }
    Status carve_sampler(int max_seqs);
    Status enqueue_step(size_t r, const StepShape& shape, int n_sampled, const char* dump, const ModelRuntime& rt);
    Status enqueue_verify(size_t r, const StepShape& shape, const ModelRuntime& rt);
    Status capture_decode_graphs(int max_context);
    Result<int> run_verify_step(Sequence& s, std::span<const int32_t> drafts, const ProposalCandidates* proposal,
                                double& out_ms);
    void spec_decode_single(Sequence& s);
    // Injects one served target step's taps into the sequence's draft ring (rank 0).
    Status dflash_after_step(Sequence& s, int64_t pos0, int n, int64_t first_row);
    void release_dflash_slot(Sequence& s);
    Status drain_ple_ahead();
    void cancel_ple_ahead();
    void start_ple_ahead(const NextPleAhead& next);
    Result<std::span<const int32_t>> run_step(const StepPlan& step, std::span<const kernels::SamplingParams> params,
                                              bool decode, int max_context, bool served = true,
                                              const void* ple_prefetched_raw = nullptr,
                                              const NextPleAhead* next_ahead = nullptr);
    Status warm_up(int max_context, int warm_prefill, bool warm_stream);

    size_t cache_target_for_chunks(size_t budget_chunks) const;
    size_t prefill_workspace_chunks(int chunk_tokens, bool streamed, bool split) const;
    bool prefill_pipeline_available() const;
    bool want_prefill_split(int chunk_tokens) const;
    int choose_prefill_chunk(int64_t start, int64_t end, bool others_decoding, bool& out_streamed,
                             bool allow_probe = false);
    Status prepare_prefill_workspace(int chunk_tokens, bool streamed, bool split);
    void return_prefill_workspace();
    void record_snapshot();
    bool ensure_elastic_capacity(int needed_pages, int needed_slots);
    bool make_room(int pages, int slots);
    bool spill_one();
    bool take_ram(int pages, int slots, std::vector<int32_t>& host_pages, int& host_slot);
    void shrink_states_to_held();
    int take_slot();
    void give_back(const PrefixCache::Freed& f);
    void shrink_at_idle();

    std::span<const int32_t> predecessors(const Sequence& s, int64_t start_cell, int32_t* out) const;
    bool grow_pages(Sequence& s, int64_t end_tok);
    void finish(Sequence& s, FinishReason reason, std::string error = {});
    void take_token(Sequence& s, int32_t id);
    kernels::SamplingParams sampling_of(const Sequence& s) const;
    Status encode_images(const Request& request, EncodedImages& out);
    void release_images(Sequence& s);
    void admit(Pending p, PrefixCache::Match hit, EncodedImages images);
    void prefill_step(Sequence& s);
    void decode_step();
    void step();
    void finish_all(const std::string& error);
};

Status Engine::Impl::carve_sampler(int max_seqs) {
    AM_TRY(gpu::DeviceBuffer dev, gpu::DeviceBuffer::create(device, sampler_bytes(max_seqs, verify_max_w, n_vocab)));
    const size_t params_bytes = align_up(size_t(max_seqs) * sizeof(kernels::SamplingParams));
    const size_t sampled_bytes = align_up(size_t(max_seqs) * sizeof(int32_t));
    const size_t spec_draft_bytes = verify_max_w > 1 ? align_up(size_t(verify_max_w) * sizeof(int32_t)) : 0;
    const size_t spec_i32_bytes = verify_max_w > 1 ? align_up(sizeof(int32_t)) : 0;
    const size_t spec_cand_n = verify_max_w > 1 ? size_t(verify_max_w - 1) * size_t(kernels::kDraftCandidates) : 0;
    const size_t spec_cand_id_bytes = verify_max_w > 1 ? align_up(spec_cand_n * sizeof(int32_t)) : 0;
    const size_t spec_cand_q_bytes = verify_max_w > 1 ? align_up(spec_cand_n * sizeof(float)) : 0;
    const size_t spec_cand_bytes = spec_cand_id_bytes + spec_cand_q_bytes;
    const size_t host_bytes = params_bytes + sampled_bytes +
                              (verify_max_w > 1 ? 2 * (spec_draft_bytes + spec_i32_bytes + spec_cand_bytes) : 0);
    AM_TRY(gpu::PinnedBuffer host, gpu::PinnedBuffer::create(host_bytes));
    auto* d = static_cast<std::byte*>(dev.data());
    auto* h = static_cast<std::byte*>(host.host());
    params_dev = reinterpret_cast<kernels::SamplingParams*>(d);
    size_t doff = params_bytes;
    if (verify_max_w > 1) {
        spec_drafts_dev = reinterpret_cast<int32_t*>(d + doff);
        doff += spec_draft_bytes;
        spec_slot_dev = reinterpret_cast<int32_t*>(d + doff);
        doff += spec_i32_bytes;
        spec_n_acc_dev = reinterpret_cast<int32_t*>(d + doff);
        doff += spec_i32_bytes;
        spec_cand_ids_dev = reinterpret_cast<int32_t*>(d + doff);
        doff += spec_cand_id_bytes;
        spec_cand_q_dev = reinterpret_cast<float*>(d + doff);
        doff += spec_cand_q_bytes;
    }
    sample_ws = d + doff;
    sample_ws_bytes = dev.bytes() - doff;

    params_host = reinterpret_cast<kernels::SamplingParams*>(h);
    size_t hoff = params_bytes;
    sampled_ids = reinterpret_cast<int32_t*>(h + hoff);
    hoff += sampled_bytes;
    if (verify_max_w > 1) {
        spec_drafts_host = reinterpret_cast<int32_t*>(h + hoff);
        hoff += spec_draft_bytes;
        spec_out_tokens_host = reinterpret_cast<int32_t*>(h + hoff);
        hoff += spec_draft_bytes;
        spec_slot_host = reinterpret_cast<int32_t*>(h + hoff);
        hoff += spec_i32_bytes;
        spec_n_acc_host = reinterpret_cast<int32_t*>(h + hoff);
        hoff += spec_i32_bytes;
        spec_cand_ids_host = reinterpret_cast<int32_t*>(h + hoff);
        hoff += spec_cand_id_bytes;
        spec_cand_q_host = reinterpret_cast<float*>(h + hoff);
        hoff += spec_cand_q_bytes;
    }
    sampler_dev.emplace(std::move(dev));
    sampler_host.emplace(std::move(host));
    return {};
}

// The capturable part of a step on rank `r`: the model, and on rank 0 one token per sampled row.
Status Engine::Impl::enqueue_step(size_t r, const StepShape& shape, int n_sampled, const char* dump,
                                  const ModelRuntime& rt) {
    Rank& rk = ranks[r];
    AM_TRY(const float* logits, rk.model->enqueue(shape, rt, rk.stream->get(), r == 0 ? dump : nullptr));
    if (r == 0)
        last_logits = logits;
    if (r == 0 && n_sampled > 0) {
        gpu::copy_async(params_dev, params_host, size_t(n_sampled) * sizeof(kernels::SamplingParams), *rk.stream);
        kernels::sample_tokens(logits, n_sampled, n_vocab, params_dev, sampled_ids, sample_ws, sample_ws_bytes,
                               rk.stream->get());
    }
    return {};
}

// The capturable part of a single-sequence verify step of width W on rank `r`:
// non-mutating trunk forward + speculative acceptance + on-device StateSlots::commit(L) (rank 0).
Status Engine::Impl::enqueue_verify(size_t r, const StepShape& shape, const ModelRuntime& rt) {
    Rank& rk = ranks[r];
    AM_TRY(const float* logits, rk.model->enqueue(shape, rt, rk.stream->get(), nullptr));
    if (r == 0) {
        const int W = int(shape.n_seq_tokens);
        gpu::copy_async(params_dev, params_host, sizeof(kernels::SamplingParams), *rk.stream);
        if (W > 1)
            gpu::copy_async(spec_drafts_dev, spec_drafts_host, size_t(W - 1) * sizeof(int32_t), *rk.stream);
        gpu::copy_async(spec_slot_dev, spec_slot_host, sizeof(int32_t), *rk.stream);
        const size_t n_cand = size_t(std::min(kernels::kDraftCandidates, int(n_vocab)));
        const size_t cand_n = size_t(W - 1) * n_cand;
        if (cand_n > 0) {
            gpu::copy_async(spec_cand_ids_dev, spec_cand_ids_host, cand_n * sizeof(int32_t), *rk.stream);
            gpu::copy_async(spec_cand_q_dev, spec_cand_q_host, cand_n * sizeof(float), *rk.stream);
        }
        kernels::speculative_accept(logits, 1, W, n_vocab, params_dev, spec_drafts_dev, spec_cand_ids_dev,
                                    spec_cand_q_dev, int64_t(n_cand), spec_out_tokens_host, spec_n_acc_dev, sample_ws,
                                    sample_ws_bytes, rk.stream->get(), /*block_verify=*/use_dflash);
        rk.states->commit(spec_slot_dev, spec_n_acc_dev, 1, W, *rk.verify_scratch, *rk.stream);
        gpu::copy_async(spec_n_acc_host, spec_n_acc_dev, sizeof(int32_t), *rk.stream);
    }
    return {};
}

// Decode graphs for every (context bucket, sequence count) on every rank. They hold the VirtualBuffers' fixed
// addresses, so they stay valid across elastic resizes. The driver keeps a destroyed graph's memory for the next one,
// so the first capture measures what the graphs cost.
Status Engine::Impl::capture_decode_graphs(int max_context) {
    const bool first = plan.graphs == 0 && r0().decode_graphs.empty();
    for (Rank& rk : ranks) {
        rk.decode_graphs.clear();
        rk.decode_split_graphs.clear();
        rk.verify_graphs.clear();
        rk.verify_split_graphs.clear();
    }
    graph_buckets.clear();
    if (max_context > kShortGraphContext)
        graph_buckets.push_back(kShortGraphContext);
    graph_buckets.push_back(max_context);

    std::vector<int64_t> free_before(ranks.size());
    for (size_t r = 0; r < ranks.size(); ++r)
        free_before[r] = int64_t(gpu::vram_free(ranks[r].device));

    for (size_t r = 0; r < ranks.size(); ++r) {
        Rank& rk = ranks[r];
        gpu::set_device(rk.device);
        // Placeholder seq 1 for doorbell wait nodes; Graph::launch patches them to each step's monotonic seq.
        const ModelRuntime capture_rt = runtime(r, ple_ready ? 1 : 0, nullptr);
        auto capture_arm = [&](bool split, std::vector<gpu::Graph>& out_graphs) -> Status {
            rk.moe->set_decode_use_cpu(split);
            if (split)
                rk.moe->begin_decode_step(1, /*use_cpu=*/false);
            for (int bucket_ctx : graph_buckets) {
                for (int n = 1; n <= plan.max_seqs; ++n) {
                    gpu::Graph::begin_capture(*rk.stream);
                    const Status enqueued = enqueue_step(r, decode_shape(n, bucket_ctx), n, nullptr, capture_rt);
                    Result<gpu::Graph> graph = gpu::Graph::end_capture(*rk.stream);
                    AM_CHECK(enqueued);
                    if (!graph)
                        return graph.error();
                    out_graphs.push_back(std::move(graph).value());
                }
            }
            return {};
        };
        rk.moe->set_routed_use_cpu(false);
        rk.moe->set_prefill_streamed(false);
        AM_CHECK(capture_arm(false, rk.decode_graphs));
        if (r < cpu_pools.size() && cpu_pools[r].has_value())
            AM_CHECK(capture_arm(true, rk.decode_split_graphs));
        if (verify_max_w > 1 && rk.verify_scratch.has_value()) {
            const ModelRuntime verify_rt = runtime(r, ple_ready ? 1 : 0, nullptr, /*verify=*/true);
            auto capture_verify_arm = [&](bool split, std::vector<std::vector<gpu::Graph>>& out_graphs) -> Status {
                rk.moe->set_decode_use_cpu(split);
                if (split)
                    rk.moe->begin_decode_step(1, /*use_cpu=*/false);
                for (int w = 2; w <= verify_max_w; ++w) {
                    out_graphs.emplace_back();
                    for (int bucket_ctx : graph_buckets) {
                        gpu::Graph::begin_capture(*rk.stream);
                        const Status enqueued = enqueue_verify(r, verify_shape(w, bucket_ctx), verify_rt);
                        Result<gpu::Graph> graph = gpu::Graph::end_capture(*rk.stream);
                        AM_CHECK(enqueued);
                        if (!graph)
                            return graph.error();
                        out_graphs.back().push_back(std::move(graph).value());
                    }
                }
                return {};
            };
            AM_CHECK(capture_verify_arm(false, rk.verify_graphs));
            if (r < cpu_pools.size() && cpu_pools[r].has_value())
                AM_CHECK(capture_verify_arm(true, rk.verify_split_graphs));
        }
        rk.moe->set_decode_use_cpu(false);
        rk.moe->set_routed_use_cpu(routed_use_cpu);
    }
    if (first) {
        uint64_t max_graph_bytes = 0;
        for (size_t r = 0; r < ranks.size(); ++r)
            max_graph_bytes = std::max<uint64_t>(
                max_graph_bytes,
                uint64_t(std::max<int64_t>(0, free_before[r] - int64_t(gpu::vram_free(ranks[r].device)))));
        plan.graphs = max_graph_bytes;
    }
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
    const Qwen4Config& c = r0().model->config();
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
    const auto tok_span = std::span(next.seq->tokens).subspan(size_t(next.start_tok), size_t(next.n_tokens));
    const auto prev_span = predecessors(*next.seq, next.start_tok, ahead_prev.data());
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
                 .start_tok = next.start_tok,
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
    std::vector<ModelRuntime> rts;
    rts.reserve(ranks.size());
    StepShape shape{};
    for (size_t r = 0; r < ranks.size(); ++r) {
        rts.push_back(runtime(r, wait_seq, ple_prefetched_raw));
        AM_TRY(const StepShape sh, ranks[r].model->prepare(step, rts[r]));
        if (r == 0)
            shape = sh;
    }
    if (decode && params.size() != size_t(shape.n_seqs))
        fatal("Engine: a decode step of {} sequences samples {} rows", shape.n_seqs, params.size());
    std::copy(params.begin(), params.end(), params_host);

    const bool active_decode_tuner =
        decode && served && has_cpu_pools() && tune_decode.load(std::memory_order_acquire) && dump == nullptr;
    float chosen_share = decode_share_cfg.load(std::memory_order_acquire);
    if (active_decode_tuner) {
        const std::optional<float> arm = share_tuner_for(shape.n_seqs, 1).arm();
        chosen_share = arm.has_value() ? *arm : -1.0f;
    }
    const bool use_cpu = decode && has_cpu_pools() && chosen_share >= 0.0f && dump == nullptr;
    const bool prefill_routed_cpu =
        !decode && has_cpu_pools() && routed_use_cpu && dump == nullptr && !cur_prefill_streamed;
    for (Rank& rk : ranks)
        rk.moe->set_prefill_streamed(!decode && cur_prefill_streamed);
    if (use_cpu && chosen_share != applied_decode_share) {
        for (Rank& rk : ranks) {
            gpu::set_device(rk.device);
            rk.moe->set_decode_fetch_share(chosen_share, rk.stream->get());
        }
        applied_decode_share = chosen_share;
    }
    for (Rank& rk : ranks)
        rk.moe->begin_decode_step(seq, use_cpu || prefill_routed_cpu);

    Status enqueued;
    // A decode step with a position table cannot replay a captured graph: the graph was captured with pool_pos null
    // (text) and would rotate the completed indexer block at a cell. Such steps run eagerly on the prepared shape.
    if (decode && use_graphs && !shape.position_table) {
        const size_t bucket = graph_bucket_for(shape);
        const size_t idx = bucket * size_t(plan.max_seqs) + size_t(shape.n_seqs - 1);
        launch_graph_ranks(seq, [&](size_t r) -> gpu::Graph& {
            Rank& rk = ranks[r];
            return (use_cpu && !rk.decode_split_graphs.empty()) ? rk.decode_split_graphs[idx] : rk.decode_graphs[idx];
        });
    } else {
        const StepShape launch_shape =
            decode && !shape.position_table ? decode_shape(shape.n_seqs, max_context) : shape;
        enqueued = launch_eager_ranks(launch_shape, use_cpu, [&](size_t r, const StepShape& sh) {
            return enqueue_step(r, sh, int(params.size()), r == 0 ? dump : nullptr, rts[r]);
        });
    }
    record_step_done();
    Status ple_io;
    if (async_ple)
        ple_io = ple_rows->wait_async(kPleWatchdogTimeout);
    if (enqueued.ok() && ple_io.ok() && next_ahead != nullptr)
        start_ple_ahead(*next_ahead);
    sync_step_done();
    const double step_ms = step_sw.elapsed_ms();
    if (enqueued.ok() && ple_io.ok()) {
        if (decode && served && use_ngram && shape.n_seqs == 1)
            draft_policy.observe_cost(1, step_ms);
        if (active_decode_tuner) {
            ShareTuner& st = share_tuner_for(shape.n_seqs, 1);
            if (st.observe_step(step_ms)) {
                const auto cur = st.current();
                log_info("autotune: decode (batch={}) -> {}", shape.n_seqs,
                         cur ? std::format("split share {:.2f}", *cur) : std::string("plain (GPU-only)"));
            }
        } else if (!decode && served && tune_cutoff && cutoff_tuner && dump == nullptr && !cur_prefill_split) {
            if (cutoff_tuner->observe_chunk(int(step.tokens.size()), !cur_prefill_streamed, step_ms)) {
                for (Rank& rk : ranks)
                    rk.moe->set_stream_cutoff(cutoff_tuner->cutoff());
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
    const int mapped_pages = r0().kv->n_pages();
    const int total_pages = (max_context + kPageTokens - 1) / kPageTokens;
    std::vector<int32_t> pages(static_cast<size_t>(total_pages));
    for (int i = 0; i < total_pages; ++i)
        pages[size_t(i)] = i % mapped_pages;
    for (int slot = 0; slot < n_seqs; ++slot)
        reset_state_slot(slot);

    const int n = std::min(warm_prefill, mapped_pages * kPageTokens);
    std::vector<int32_t> tokens(size_t(std::max(n, n_seqs)), 0);
    const std::vector<int32_t> prev(size_t(n_prev), 0);
    std::vector<kernels::SamplingParams> sampling(static_cast<size_t>(n_seqs));
    for (size_t i = 0; i < sampling.size(); i += 2)
        sampling[i] = {.temperature = 1.0f, .top_k = 0, .top_p = 0.95f, .min_p = 0.05f, .seed = 1, .step = 0};

    for (Rank& rk : ranks) {
        AM_CHECK(rk.model->resize_prefill(n));
        AM_CHECK(rk.moe->resize_prefill(n, warm_stream));
    }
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
    if (use_mtp) {
        // Warm MTP Q5_K dense MMQ (T > 8) and MMVQ (T = 1) while prefill workspace is mapped.
        const int mtp_n = std::min(n, 32);
        StepPlan mp;
        mp.tokens = std::span(tokens).first(size_t(mtp_n));
        mp.seqs = {{.state_slot = 0,
                    .first_token = 0,
                    .n_tokens = mtp_n,
                    .start_pos = 0,
                    .kv_pages = std::span(pages).first(1),
                    .ple_prev_tokens = {}}};
        AM_CHECK(mtp->warm_up(mp, /*zero_h=*/false, /*need_logits=*/false, /*write_draft_h=*/false, mtp_runtimes()));
    }
    // Release elastic prefill buffers before decode graph capture and replay.
    sync_all_streams();
    for (Rank& rk : ranks) {
        AM_CHECK(rk.model->resize_prefill(0));
        AM_CHECK(rk.moe->resize_prefill(0, false));
    }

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
    if (use_mtp) {
        StepPlan mp;
        mp.tokens = std::span(tokens).first(1);
        mp.seqs = {{.state_slot = 0,
                    .first_token = 0,
                    .n_tokens = 1,
                    .start_pos = 0,
                    .kv_pages = std::span(pages).first(1),
                    .ple_prev_tokens = {}}};
        AM_CHECK(mtp->warm_up(mp, /*zero_h=*/true, /*need_logits=*/true, /*write_draft_h=*/true, mtp_runtimes()));
    }
    if (verify_max_w > 1) {
        // Warm speculative_accept + StateSlots::commit local memory so served requests allocate 0 bytes.
        const int W = use_mtp ? (mtp_k + 1) : (use_dflash ? dflash_k + 1 : 2);
        std::vector<int32_t> wtoks(size_t(W), 0);
        StepPlan vp;
        vp.tokens = wtoks;
        vp.all_logits = true;
        vp.seqs = {{.state_slot = 0,
                    .first_token = 0,
                    .n_tokens = W,
                    .start_pos = 0,
                    .kv_pages = std::span(pages).first(1),
                    .ple_prev_tokens = prev}};
        params_host[0] = sampling[0];
        std::fill_n(spec_drafts_host, size_t(W - 1), int32_t(0));
        spec_slot_host[0] = 0;
        const int n_cand = std::min(kernels::kDraftCandidates, int(n_vocab));
        for (int j = 0; j < W - 1; ++j) {
            for (int c = 0; c < n_cand; ++c) {
                const size_t at = size_t(j) * size_t(n_cand) + size_t(c);
                spec_cand_ids_host[at] = c == 0 ? 0 : -1;
                spec_cand_q_host[at] = c == 0 ? 1.0f : 0.0f;
            }
        }
        std::vector<ModelRuntime> rts;
        for (size_t r = 0; r < ranks.size(); ++r) {
            rts.push_back(runtime(r, 0, nullptr, /*verify=*/true));
            AM_TRY(const StepShape sh, ranks[r].model->prepare(vp, rts[r]));
            (void)sh;
        }
        const StepShape vsh = verify_shape(W, max_context);
        if (use_graphs && (use_mtp || use_dflash) && !r0().verify_graphs.empty()) {
            for (Rank& rk : ranks) {
                gpu::set_device(rk.device);
                rk.verify_graphs[size_t(W - 2)][0].launch(*rk.stream, 1);
            }
        } else if (ranks.size() == 2) {
            Status r1_st;
            std::thread t1([&] {
                gpu::set_device(ranks[1].device);
                ranks[1].moe->set_decode_use_cpu(false);
                r1_st = enqueue_verify(1, vsh, rts[1]);
            });
            gpu::set_device(ranks[0].device);
            ranks[0].moe->set_decode_use_cpu(false);
            Status r0_st = enqueue_verify(0, vsh, rts[0]);
            t1.join();
            AM_CHECK(r0_st);
            AM_CHECK(r1_st);
        } else {
            gpu::set_device(ranks[0].device);
            ranks[0].moe->set_decode_use_cpu(false);
            AM_CHECK(enqueue_verify(0, vsh, rts[0]));
        }
        for (Rank& rk : ranks)
            rk.model->fence_staging(rk.stream->get());
        sync_all_streams();
    }
    return {};
}

// Largest target_cache_bytes <= cache cap whose chunk count fits within `budget_chunks`, or 0 if floor doesn't fit.
size_t Engine::Impl::cache_target_for_chunks(size_t budget_chunks) const {
    const MoeExecutor& moe0 = *r0().moe;
    if (moe0.chunks_needed_for(plan.cache_floor) > budget_chunks)
        return 0;
    const size_t cap = cache_cap_bytes > 0 ? std::min(cache_cap_bytes, moe0.max_cache_bytes()) : moe0.max_cache_bytes();
    // Upper bound for the binary search: enough to reach max_slots in every pool.
    size_t lo = plan.cache_floor;
    size_t hi = std::max(lo, cap) + 1;
    // Note: split_pool_slots takes cache_bytes as the total across pools, which can be larger than sum(slot_bytes) when
    // pools have unequal slot sizes; double hi until chunks_needed_for(hi) hits the cap or exceeds budget_chunks.
    if (cache_cap_bytes == 0) {
        while (hi < (size_t(1) << 44) && moe0.chunks_needed_for(hi) <= budget_chunks &&
               moe0.chunks_needed_for(hi) < moe0.chunks_needed_for(size_t(1) << 44)) {
            lo = hi;
            hi *= 2;
        }
    }
    if (moe0.chunks_needed_for(hi - 1) <= budget_chunks)
        return hi - 1;
    while (hi - lo > 1) {
        const size_t mid = lo + (hi - lo) / 2;
        (moe0.chunks_needed_for(mid) <= budget_chunks ? lo : hi) = mid;
    }
    return lo;
}

size_t Engine::Impl::prefill_workspace_chunks(int chunk_tokens, bool streamed, bool split) const {
    const size_t mc = r0().model->prefill_chunks_for(chunk_tokens, split);
    const size_t ec = r0().moe->prefill_chunks_for(chunk_tokens, streamed);
    if (mc == SIZE_MAX || ec == SIZE_MAX)
        return SIZE_MAX;
    return mc + ec;
}

// The pipeline needs both ranks, the next-chunk schedule, and an eager run (activation dumps run unpipelined).
bool Engine::Impl::prefill_pipeline_available() const {
    return ranks.size() == 2 && dump_dir.empty() && pipeline_enabled;
}

// Whether this prefill chunk runs as two token halves, one layer apart (TP=2 only). Any solo chunk at or above the
// plan-derived floor splits; the engine only asks for contiguous single-sequence chunks.
bool Engine::Impl::want_prefill_split(int chunk_tokens) const {
    if (!prefill_pipeline_available())
        return false;
    if (chunk_tokens <= 0 || chunk_tokens > prefill_max_tokens)
        return false;
    return r0().model->pipeline_capable(chunk_tokens, pipeline_min_tokens);
}

// Chooses the largest prefill chunk of [start, end) up to min(remaining, cap) that fits free chunks plus borrowable
// expert cache chunks above the cache floor. Picks exact `remaining` when it fits so we never over-borrow.
int Engine::Impl::choose_prefill_chunk(int64_t start, int64_t end, bool others_decoding, bool& out_streamed,
                                       bool allow_probe) {
    const int64_t remaining = end - start;
    const int cap = std::min(others_decoding ? concurrent_max_chunk : plan.max_chunk, prefill_max_tokens);
    int want = int(std::min<int64_t>(remaining, std::max(1, cap)));
    // Two equal halves need an even chunk. Trim one token only when this chunk would actually split, so the A/B arms
    // see the same boundary; the leftover token runs as the next (tiny) chunk in both.
    if (prefill_pipeline_available() && want > 1 && want % 2 != 0 &&
        r0().model->pipeline_capable(want - 1, pipeline_min_tokens))
        --want;

    const size_t chunk = r0().chunk_pool->chunk_bytes();
    const size_t cur_pf = (r0().model->mapped_prefill_bytes() + r0().moe->mapped_prefill_bytes()) / chunk;
    const size_t cur_cache = r0().moe->mapped_cache_bytes() / chunk;
    const size_t floor_chunks = r0().moe->chunks_needed_for(plan.cache_floor);
    const size_t borrowable = cur_cache > floor_chunks ? cur_cache - floor_chunks : 0;
    const size_t avail = cur_pf + r0().chunk_pool->free_chunks() + borrowable;

    const auto try_size = [&](int t, bool streamed) {
        const bool split = want_prefill_split(t);
        return prefill_workspace_chunks(t, streamed && !split, split) <= avail;
    };

    // When every routed expert fits in the VRAM cache (and autotune owns the cutoff), routed prefill avoids
    // copying all experts through the streaming double buffer on every chunk.
    const bool full_cache = tune_cutoff && cache_fully_resident();
    const int cutoff = r0().moe->stream_cutoff();
    const bool want_routed =
        full_cache ? true
                   : ((allow_probe && tune_cutoff && cutoff_tuner) ? cutoff_tuner->use_routed(want) : (want <= cutoff));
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
        const bool streamed = !full_cache && c > cutoff;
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
Status Engine::Impl::prepare_prefill_workspace(int chunk_tokens, bool streamed, bool split) {
    if (chunk_tokens == cur_prefill_tokens && streamed == cur_prefill_streamed && split == cur_prefill_split)
        return {};
    const size_t need = prefill_workspace_chunks(chunk_tokens, streamed, split);
    if (need == SIZE_MAX)
        return make_error("elastic: prefill workspace size for {} tokens is invalid", chunk_tokens);

    sync_all_streams();
    // Release any previous prefill mapping first so old and new sizes never coexist.
    for (Rank& rk : ranks) {
        AM_CHECK(rk.model->resize_prefill(0));
        AM_CHECK(rk.moe->resize_prefill(0, false));
    }
    cur_prefill_tokens = 0;
    cur_prefill_streamed = false;
    cur_prefill_split = false;

    const size_t free = r0().chunk_pool->free_chunks();
    if (need > free) {
        const size_t chunk = r0().chunk_pool->chunk_bytes();
        const size_t cur_cache = r0().moe->mapped_cache_bytes() / chunk;
        const size_t shortfall = need - free;
        const size_t target_chunks = cur_cache > shortfall ? cur_cache - shortfall : 0;
        const size_t cache_target = cache_target_for_chunks(target_chunks);
        if (cache_target == 0)
            return make_error("elastic: cannot borrow {} chunks for {}-token prefill without breaching cache floor",
                              shortfall, chunk_tokens);
        for (Rank& rk : ranks) {
            gpu::set_device(rk.device);
            AM_CHECK(rk.moe->resize(cache_target, rk.stream->get()));
        }
    }
    for (Rank& rk : ranks) {
        AM_CHECK(rk.model->resize_prefill(chunk_tokens, split));
        AM_CHECK(rk.moe->resize_prefill(chunk_tokens, streamed));
    }
    cur_prefill_tokens = chunk_tokens;
    cur_prefill_streamed = streamed;
    cur_prefill_split = split;
    record_snapshot();
    return {};
}

// Releases all elastic prefill chunks and returns 100% of them to the expert cache (before decode step 1 or at idle).
void Engine::Impl::return_prefill_workspace() {
    if (r0().model->mapped_prefill_bytes() == 0 && r0().moe->mapped_prefill_bytes() == 0)
        return;
    sync_all_streams();
    for (Rank& rk : ranks) {
        if (Status st = rk.model->resize_prefill(0); !st)
            fatal("elastic: release model prefill workspace failed: {}", st.error().message);
        if (Status st = rk.moe->resize_prefill(0, false); !st)
            fatal("elastic: release MoE prefill workspace failed: {}", st.error().message);
    }
    cur_prefill_tokens = 0;
    cur_prefill_streamed = false;
    cur_prefill_split = false;

    const size_t chunk = r0().chunk_pool->chunk_bytes();
    const size_t kv_chunks = r0().kv->mapped_bytes() / chunk;
    const size_t st_chunks = r0().states->mapped_bytes() / chunk;
    const size_t avail_cache_chunks = r0().chunk_pool->total_chunks() - kv_chunks - st_chunks;
    const size_t cache_target = cache_target_for_chunks(avail_cache_chunks);
    if (cache_target > 0) {
        for (Rank& rk : ranks) {
            gpu::set_device(rk.device);
            if (Status st = rk.moe->resize(cache_target, rk.stream->get()); !st)
                fatal("elastic: return prefill workspace cache grow failed: {}", st.error().message);
        }
    }
    record_snapshot();
}

void Engine::Impl::record_snapshot() {
    uint64_t total_ram_pinned = 0;
    for (const Rank& rk : ranks)
        if (rk.host_tier)
            total_ram_pinned += rk.host_tier->pinned_bytes();
    const ElasticSnapshot s{
        .kv_pages = r0().kv->n_pages(),
        .state_slots = r0().states->n_slots(),
        .cache_bytes = r0().moe->cache_bytes(),
        .mapped_kv_bytes = r0().kv->mapped_bytes(),
        .mapped_state_bytes = r0().states->mapped_bytes(),
        .mapped_cache_bytes = r0().moe->mapped_cache_bytes(),
        .mapped_prefill_bytes = r0().model->mapped_prefill_bytes() + r0().moe->mapped_prefill_bytes(),
        .free_chunks = r0().chunk_pool->free_chunks(),
        .cached_pages = cache ? cache->pages(PageLocation::Vram) : 0,
        .cached_snapshots = cache ? cache->snapshots(PageLocation::Vram) : 0,
        .ram_pages = cache ? cache->pages(PageLocation::Host) : 0,
        .ram_snapshots = cache ? cache->snapshots(PageLocation::Host) : 0,
        .ram_pinned_bytes = total_ram_pinned,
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
            if (tune_routed && host_profile && r0().store && r0().store->bytes() > 0) {
                const double res = double(s.cache_bytes) / double(r0().store->bytes());
                const TunedParams tp_p = derive_initial_params(*host_profile, res, r0().model->config().n_expert,
                                                               r0().model->config().n_expert_used);
                routed_use_cpu = tp_p.routed_share.has_value();
                for (Rank& rk : ranks) {
                    gpu::set_device(rk.device);
                    rk.moe->set_routed_use_cpu(routed_use_cpu);
                    if (tp_p.routed_share)
                        rk.moe->set_routed_fetch_share(*tp_p.routed_share, rk.stream->get());
                }
            }
        }
    }
    std::lock_guard lock(mu);
    snapshot = s;
}

// Grows KV and/or StateSlots to at least (needed_pages, needed_slots), shrinking MoeExecutor with hot-first compaction
// if needed (never below cache_floor). Runs on the engine thread between fenced steps only.
bool Engine::Impl::ensure_elastic_capacity(int needed_pages, int needed_slots) {
    if (needed_pages > r0().kv->max_pages() || needed_slots > r0().states->max_slots())
        return false;
    needed_pages = std::max(needed_pages, r0().kv->n_pages());
    needed_slots = std::max(needed_slots, r0().states->n_slots());
    if (needed_pages == r0().kv->n_pages() && needed_slots == r0().states->n_slots())
        return true;

    // Return any borrowed prefill workspace before computing cache shrink for KV/state growth.
    return_prefill_workspace();

    const size_t chunk = r0().chunk_pool->chunk_bytes();
    const size_t total = r0().chunk_pool->total_chunks();
    const size_t kv_chunks = ceil_div(size_t(needed_pages) * r0().kv->page_stride_bytes(), chunk);
    const size_t st_chunks = ceil_div(size_t(needed_slots) * r0().states->bytes_per_slot(), chunk);
    if (kv_chunks + st_chunks > total)
        return false;

    const size_t avail_cache_chunks = total - kv_chunks - st_chunks;
    const size_t cur_cache_chunks = r0().moe->mapped_cache_bytes() / chunk;
    size_t cache_target = 0;
    const bool need_shrink = cur_cache_chunks > avail_cache_chunks;
    if (need_shrink) {
        cache_target = cache_target_for_chunks(avail_cache_chunks);
        if (cache_target == 0)
            return false;
    }

    const int old_pages = r0().kv->n_pages();
    const int old_slots = r0().states->n_slots();
    const uint64_t old_cache = r0().moe->cache_bytes();

    // Host-side fence before any VMM remap (ARCHITECTURE.md 4).
    sync_all_streams();
    if (need_shrink) {
        for (Rank& rk : ranks) {
            gpu::set_device(rk.device);
            if (Status st = rk.moe->resize(cache_target, rk.stream->get()); !st) {
                log_error("elastic: expert cache shrink failed: {}", st.error().message);
                return false;
            }
        }
    }
    if (needed_pages > old_pages) {
        for (Rank& rk : ranks) {
            if (Status st = rk.kv->resize(needed_pages); !st) {
                log_error("elastic: KV grow to {} pages failed: {}", needed_pages, st.error().message);
                return false;
            }
        }
    }
    if (needed_slots > old_slots) {
        for (Rank& rk : ranks) {
            if (Status st = rk.states->resize(needed_slots); !st) {
                log_error("elastic: StateSlots grow to {} slots failed: {}", needed_slots, st.error().message);
                return false;
            }
        }
    }
    record_snapshot();
    log_info("elastic: kv {} -> {} tokens, states {} -> {} slots, cache {:.2f} -> {:.2f} GiB", old_pages * kPageTokens,
             r0().kv->n_pages() * kPageTokens, old_slots, r0().states->n_slots(), gib(int64_t(old_cache)),
             gib(int64_t(r0().moe->cache_bytes())));
    return true;
}

// Makes `pages` KV pages and `slots` state slots free: unlocked cached tips move to RAM first, least
// recently used first; then StateSlots shrink to the highest slot held; only then do KV and StateSlots grow into the
// expert cache. Cached data never takes expert cache memory from a request, so a prompt of max_context fits.
bool Engine::Impl::make_room(int pages, int slots) {
    const auto fits = [&] {
        return r0().kv->n_pages() - r0().kv->used_pages() >= pages &&
               r0().states->n_slots() - r0().states->used_slots() >= slots;
    };
    if (fits())
        return true;
    if (cache) {
        while (spill_one())
            if (fits())
                return true;
        shrink_states_to_held();
    }
    const int need_pages = std::max(r0().kv->n_pages(), r0().kv->used_pages() + pages);
    const int need_slots = std::max(r0().states->n_slots(), r0().states->used_slots() + slots);
    // KV grows by whole steps (hysteresis), with a page to spare for the first decode step.
    const int stepped =
        need_pages == r0().kv->n_pages()
            ? need_pages
            : std::min(r0().kv->max_pages(), (need_pages + kv_step_pages) / kv_step_pages * kv_step_pages);
    return need_pages <= r0().kv->max_pages() && need_slots <= r0().states->max_slots() &&
           (ensure_elastic_capacity(stepped, need_slots) || ensure_elastic_capacity(need_pages, need_slots)) && fits();
}

// Moves the least recently used unlocked tip to RAM (its snapshot and the VRAM pages only it needs), dropping the
// least recently used RAM entries while the tier is full; drops the tip itself when even that can't make room.
// False when nothing was freed.
bool Engine::Impl::spill_one() {
    for (;;) {
        const PrefixCache::Spill sp = cache->spill_lru_tip();
        if (sp.node == nullptr)
            return false;
        std::vector<int32_t> host_pages;
        int host_slot = -1;
        if (take_ram(int(sp.pages.size()), sp.slot >= 0 ? 1 : 0, host_pages, host_slot)) {
            for (Rank& rk : ranks) {
                gpu::set_device(rk.device);
                rk.kv->copy_to_host(sp.pages, host_pages, *rk.stream);
                if (sp.slot >= 0)
                    rk.states->copy_to_host(sp.slot, host_slot, *rk.stream);
            }
            give_back(cache->spilled(sp, host_pages, host_slot)); // stream order fences the VRAM ids' reuse
            return true;
        }
        if (const PrefixCache::Freed f = cache->drop_lru_ram(); !f.empty()) {
            give_back(f);
            continue; // the drop may have changed what moves
        }
        const PrefixCache::Freed f = cache->drop(sp);
        give_back(f);
        return !f.empty();
    }
}

// RAM tier ids for `pages` pages and `slots` (0 or 1) slots, all or none (in lockstep across ranks).
bool Engine::Impl::take_ram(int pages, int slots, std::vector<int32_t>& host_pages, int& host_slot) {
    host_pages.clear();
    host_slot = -1;
    bool ok = true;
    for (int i = 0; i < pages; ++i) {
        int h = -1;
        for (size_t r = 0; r < ranks.size(); ++r) {
            const int hr = ranks[r].kv->allocate_host();
            if (hr < 0) {
                for (size_t j = 0; j < r; ++j)
                    ranks[j].kv->release_host(h);
                ok = false;
                break;
            }
            if (r == 0)
                h = hr;
            else if (hr != h)
                fatal("Engine: HostTier KV page allocation diverged across TP ranks");
        }
        if (!ok)
            break;
        host_pages.push_back(h);
    }
    if (ok && slots > 0) {
        int hs = -1;
        for (size_t r = 0; r < ranks.size(); ++r) {
            const int hr = ranks[r].states->allocate_host();
            if (hr < 0) {
                for (size_t j = 0; j < r; ++j)
                    ranks[j].states->release_host(hs);
                ok = false;
                break;
            }
            if (r == 0)
                hs = hr;
            else if (hr != hs)
                fatal("Engine: HostTier state slot allocation diverged across TP ranks");
        }
        if (ok)
            host_slot = hs;
    }
    if (ok)
        return true;
    for (int32_t h : host_pages)
        for (Rank& rk : ranks)
            rk.kv->release_host(h);
    host_pages.clear();
    host_slot = -1;
    return false;
}

// Running sequences' slots move down to the lowest free ids (a device copy each), then StateSlots shrink to just above
// the highest slot held (behind the host fence).
void Engine::Impl::shrink_states_to_held() {
    const auto move_down = [&](int& slot) {
        if (slot < 0)
            return;
        const int low = alloc_state_slot();
        if (low >= 0 && low < slot) {
            copy_state_slot(low, slot);
            release_state_slot(slot);
            slot = low;
        } else if (low >= 0) {
            release_state_slot(low);
        }
    };
    int top = cache->max_slot();
    for (Sequence& s : running) {
        if (s.done)
            continue;
        move_down(s.slot);
        move_down(s.tip_slot);
        top = std::max({top, s.slot, s.tip_slot});
    }
    const int n_slots = std::max(1, top + 1);
    if (r0().states->n_slots() <= n_slots)
        return;
    const int old_slots = r0().states->n_slots();
    sync_all_streams(); // the copies above read slots past n_slots
    for (Rank& rk : ranks) {
        if (Status st = rk.states->resize(n_slots); !st)
            fatal("elastic: StateSlots shrink failed: {}", st.error().message);
    }
    record_snapshot();
    log_info("elastic: states {} -> {} slots", old_slots, n_slots);
}

// A state slot for a snapshot, or -1 when none can be had: snapshots are best effort.
int Engine::Impl::take_slot() {
    return make_room(0, 1) ? alloc_state_slot() : -1;
}

void Engine::Impl::give_back(const PrefixCache::Freed& f) {
    for (Rank& rk : ranks) {
        gpu::set_device(rk.device);
        rk.kv->invalidate_pages(f.pages, rk.stream->get());
        for (int32_t page : f.pages)
            rk.kv->release(page);
        for (int32_t page : f.host_pages)
            rk.kv->release_host(page);
        for (int slot : f.slots)
            rk.states->release(slot);
        for (int slot : f.host_slots)
            rk.states->release_host(slot);
    }
}

// Shrinks KV and StateSlots back to their idle hysteresis floors, or to just above the highest page and slot the
// prefix cache holds (cached prefixes survive idle: that is the time between agent turns), and reclaims freed chunks
// into MoeExecutor.
void Engine::Impl::shrink_at_idle() {
    return_prefill_workspace();
    const int kv_floor = std::max(initial_kv_pages, cache ? cache->max_page() + 1 : 0);
    const int st_floor = std::max(1, cache ? cache->max_slot() + 1 : 0);
    if (r0().kv->n_pages() <= kv_floor && r0().states->n_slots() <= st_floor) {
        record_snapshot();
        return;
    }
    const int old_pages = r0().kv->n_pages();
    const int old_slots = r0().states->n_slots();
    const uint64_t old_cache = r0().moe->cache_bytes();

    sync_all_streams();
    if (r0().kv->n_pages() > kv_floor) {
        for (Rank& rk : ranks) {
            if (Status st = rk.kv->resize(kv_floor, rk.stream->get()); !st)
                fatal("elastic: idle KV shrink failed: {}", st.error().message);
        }
    }
    if (r0().states->n_slots() > st_floor) {
        for (Rank& rk : ranks) {
            if (Status st = rk.states->resize(st_floor); !st)
                fatal("elastic: idle StateSlots shrink failed: {}", st.error().message);
        }
    }

    const size_t chunk = r0().chunk_pool->chunk_bytes();
    const size_t kv_chunks = r0().kv->mapped_bytes() / chunk;
    const size_t st_chunks = r0().states->mapped_bytes() / chunk;
    const size_t avail_cache_chunks = r0().chunk_pool->total_chunks() - kv_chunks - st_chunks;
    const size_t cache_target = cache_target_for_chunks(avail_cache_chunks);
    if (cache_target > 0) {
        for (Rank& rk : ranks) {
            gpu::set_device(rk.device);
            if (Status st = rk.moe->resize(cache_target, rk.stream->get()); !st)
                fatal("elastic: idle expert cache grow failed: {}", st.error().message);
        }
    }
    record_snapshot();
    log_info("elastic: idle shrink kv {} -> {} tokens, states {} -> {} slots, cache {:.2f} -> {:.2f} GiB",
             old_pages * kPageTokens, r0().kv->n_pages() * kPageTokens, old_slots, r0().states->n_slots(),
             gib(int64_t(old_cache)), gib(int64_t(r0().moe->cache_bytes())));
}

std::span<const int32_t> Engine::Impl::predecessors(const Sequence& s, int64_t start_cell, int32_t* out) const {
    if (start_cell == 0 || n_prev == 0)
        return {};
    for (int k = 0; k < n_prev; ++k) {
        const int64_t cell = start_cell - n_prev + k;
        out[k] = cell < 0 ? -1 : s.tokens[size_t(cell)];
    }
    return {out, size_t(n_prev)};
}

bool Engine::Impl::grow_pages(Sequence& s, int64_t end_tok) {
    if (end_tok > plan.max_context)
        return false;
    const int need = pages_for(end_tok) - int(s.pages.size());
    if (need > 0 && !make_room(need, 0))
        return false;
    while (int64_t(s.pages.size()) * kPageTokens < end_tok)
        s.pages.push_back(alloc_kv_page());
    return true;
}

// Stop, Length and Cancelled give the cache the request's tip, if prefill wrote it: its tokens and pages up
// to T and the snapshot there, as a VRAM tip. The tip the request resumed from becomes an older snapshot: into RAM
// when it is far enough past the previous one, else discarded. Then everything the cache didn't take is freed.
void Engine::Impl::finish(Sequence& s, FinishReason reason, std::string error) {
    if (ple_ahead.valid && ple_ahead.seq_id == s.id)
        cancel_ple_ahead();
    s.channel->finish({.reason = reason,
                       .error = std::move(error),
                       .prompt_tokens = s.n_prompt,
                       .completion_tokens = s.n_generated,
                       .cached_tokens = s.cached_tokens});
    if (s.n_generated > 0) {
        if (reason == FinishReason::Stop || reason == FinishReason::Length)
            log_decode_final(s, "finished");
        else if (reason == FinishReason::Cancelled)
            log_decode_final(s, "cancelled");
    }
    const uint64_t req_rounds = s.spec_rounds + s.spec_plain;
    if (req_rounds > 0) {
        const double pct = s.spec_drafted > 0 ? 100.0 * double(s.spec_accepted) / double(s.spec_drafted) : 0.0;
        std::string extra;
        if (s.spec_dflash_rounds > 0) {
            const double rounds = double(s.spec_dflash_rounds);
            extra = std::format("; dflash rounds {}, gated {}, block {:.2f} ms, selector {:.2f} ms, "
                                "verify {:.2f} ms/round",
                                s.spec_dflash_rounds, s.spec_dflash_gated, s.spec_dflash_block_ms / rounds,
                                s.spec_dflash_selector_ms / rounds, s.spec_dflash_verify_ms / rounds);
        } else {
            extra = std::format("; mtp misses: ready {}, fail {}, gated {}", s.spec_mtp_ready_miss, s.spec_mtp_fail,
                                s.spec_mtp_gated);
        }
        log_info("req {}: speculate {} rounds ({} plain, {} n-gram), {} drafts, {} accepted ({:.1f}%), "
                 "{:.2f} tokens/round{}",
                 s.id, req_rounds, s.spec_plain, s.spec_ngram, s.spec_drafted, s.spec_accepted, pct,
                 double(req_rounds + s.spec_accepted) / double(req_rounds), extra);
    }
    // The page table: [0, P) the cache's; then the sequence's own, of which the cache may take [P, T).
    size_t own_from = size_t(s.cached_tokens / kPageTokens);
    std::vector<int32_t> dups;
    if (cache && s.cache_this_request && reason != FinishReason::Error && s.tip_written) {
        const size_t n_tip = size_t(s.tip / kPageTokens);
        PrefixCache::Inserted r = cache->insert_tip(std::span(s.tokens).first(size_t(s.tip)),
                                                    std::span(s.pages).first(n_tip), s.tip_slot, s.lock);
        give_back(r.freed);
        if (r.took_slot)
            s.tip_slot = -1;
        dups = std::move(r.dups);
        own_from = n_tip;
        if (cache->keeps(s.resumed)) {
            const PrefixCache::Snapshot old = cache->snapshot(s.resumed);
            int host_slot = -1;
            if (old.at == PageLocation::Vram) {
                // The node is on this sequence's locked path, so dropping RAM entries for room never touches it.
                std::vector<int32_t> none;
                while (!take_ram(0, 1, none, host_slot))
                    if (const PrefixCache::Freed f = cache->drop_lru_ram(); !f.empty())
                        give_back(f);
                    else
                        break;
                if (host_slot >= 0) {
                    for (Rank& rk : ranks) {
                        gpu::set_device(rk.device);
                        rk.states->copy_to_host(old.slot, host_slot, *rk.stream);
                    }
                }
            }
            give_back(cache->retire(s.resumed, host_slot));
        } else if (cache->snapshot(s.resumed).tip) {
            give_back(cache->retire(s.resumed, -1));
        }
    }
    if (cache)
        cache->release(s.lock);
    s.lock = nullptr;
    s.resumed = nullptr;
    for (size_t i = own_from; i < s.pages.size(); ++i)
        release_kv_page(s.pages[i]);
    for (int32_t page : dups)
        release_kv_page(page);
    s.pages.clear();
    for (int slot : {s.slot, s.tip_slot})
        if (slot >= 0)
            release_state_slot(slot);
    if (mtp && s.mtp_slot >= 0) {
        mtp->release(s.mtp_slot);
        s.mtp_slot = -1;
    }
    release_dflash_slot(s);
    release_images(s);
    s.done = true;
}

void Engine::Impl::take_token(Sequence& s, int32_t id) {
    s.tokens.push_back(id);
    if (use_ngram && s.cache_this_request)
        s.drafter.append(id);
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

// Encodes every image of a request once on rank 0, copies the blocks into one persistent per-rank buffer, and
// records the prompt spans. Nothing here runs per decode step; the buffers stay alive until the last prefill chunk
// is enqueued. Called on the engine thread between steps.
Status Engine::Impl::encode_images(const Request& request, EncodedImages& out) {
    out = {};
    if (request.images.empty())
        return {};
    // The span shape and bounds were checked once in submit(); this only sums them and checks the shared headroom.
    const int64_t n_embd = r0().model->config().n_embd;
    size_t rows = 0;
    for (const ImageSpan& span : request.image_spans) {
        if (size_t(span.n_tokens) > std::numeric_limits<size_t>::max() - rows)
            return make_error("image token rows overflow a byte count");
        rows += size_t(span.n_tokens);
    }
    const size_t capacity = size_t(plan.max_seqs) * size_t(vision::kMaxImageTokens);
    if (rows > capacity || image_rows_in_use > capacity - rows)
        return make_error("image request needs {} embedding rows, {} of the {}-row vision headroom are free", rows,
                          capacity - std::min(capacity, image_rows_in_use), capacity);
    const size_t floats = rows * size_t(n_embd);
    if (size_t(n_embd) <= 0 || (floats / size_t(n_embd) != rows) ||
        floats > std::numeric_limits<size_t>::max() / sizeof(float))
        return make_error("image embeddings of {} rows x {} columns overflow a byte count", rows, n_embd);
    const size_t bytes = floats * sizeof(float);

    gpu::set_device(device);
    AM_TRY(gpu::Event encode_start, gpu::Event::create(device, /*timing=*/true));
    encode_start.record(*ranks[0].stream);
    AM_TRY(gpu::DeviceBuffer rank0, gpu::DeviceBuffer::create(device, bytes));
    auto* dst = static_cast<float*>(rank0.data());
    size_t at = 0;
    out.slices.reserve(request.images.size());
    for (size_t i = 0; i < request.images.size(); ++i) {
        const ImageSpan& span = request.image_spans[i];
        AM_TRY(const float* copied, r0().model->encode_image_copy(request.images[i], dst + at, ranks[0].stream->get()));
        (void)copied;
        out.slices.push_back({.first_token = span.first_token, .n_tokens = span.n_tokens, .embeddings = {}});
        out.slices.back().embeddings[0] = dst + at;
        at += size_t(span.n_tokens) * size_t(n_embd);
    }
    out.buffers.push_back(std::move(rank0));
    if (ranks.size() > 1) {
        gpu::set_device(ranks[1].device);
        AM_TRY(gpu::DeviceBuffer rank1, gpu::DeviceBuffer::create(ranks[1].device, bytes));
        gpu::copy_peer_async(rank1.data(), ranks[1].device, out.buffers[0].data(), device, bytes, *ranks[0].stream);
        AM_TRY(gpu::Event ready, gpu::Event::create(device, /*timing=*/false));
        ready.record(*ranks[0].stream);
        ready.make_wait(*ranks[1].stream);
        for (ImageSlice& slice : out.slices)
            slice.embeddings[1] = static_cast<const float*>(rank1.data()) +
                                  (slice.embeddings[0] - static_cast<const float*>(out.buffers[0].data()));
        out.buffers.push_back(std::move(rank1));
        gpu::set_device(device);
    }
    AM_TRY(gpu::Event encode_end, gpu::Event::create(device, /*timing=*/true));
    encode_end.record(*ranks[0].stream);
    out.encode_start = std::move(encode_start);
    out.encode_end = std::move(encode_end);
    out.rows = rows;
    log_info("vision: enqueued {} image(s), {} tokens, {:.1f} MiB per rank", out.slices.size(), rows,
             double(bytes) / (1 << 20));
    return {};
}

// Returns a sequence's image embedding rows to the vision headroom. Idempotent: the last prefill chunk releases
// them, and finish() covers a request that is cancelled or fails before that.
void Engine::Impl::release_images(Sequence& s) {
    if (s.image_rows > 0) {
        image_rows_in_use -= s.image_rows;
        s.image_rows = 0;
    }
    s.image_slices.clear();
    s.image_buffers.clear();
    s.request.images.clear();
}

// A hit restores the cached snapshot into the live slot with a copy and starts the page table with the cached pages,
// so prefill starts at P (ARCHITECTURE.md 4). Pages and a snapshot in RAM are copied back first (make_room made room
// for the pages).
void Engine::Impl::admit(Pending p, PrefixCache::Match hit, EncodedImages images) {
    Sequence s;
    s.id = ++next_seq_id;
    s.channel = std::move(p.channel);
    s.tokens = std::move(p.request.prompt);
    s.n_prompt = int(s.tokens.size());
    s.request = std::move(p.request);
    s.image_buffers = std::move(images.buffers);
    s.image_slices = std::move(images.slices);
    s.image_rows = images.rows;
    s.image_encode_start = std::move(images.encode_start);
    s.image_encode_end = std::move(images.encode_end);
    image_rows_in_use += s.image_rows;
    s.prompt_positions = s.request.prompt_positions;
    s.gen_pos0 = s.request.next_pos;
    s.cache_this_request = s.prompt_positions.empty();
    s.slot = alloc_state_slot();
    if (s.slot < 0)
        fatal("Engine: no free state slot for an admitted request ({} running, cap {})", running.size(), plan.max_seqs);
    if (hit.tokens > 0) {
        if (!hit.host_pages.empty()) {
            std::vector<int32_t> pages;
            for (size_t i = 0; i < hit.host_pages.size(); ++i) {
                pages.push_back(alloc_kv_page());
                if (pages.back() < 0)
                    fatal("Engine: no free KV page to restore a cached prefix into");
            }
            for (Rank& rk : ranks) {
                gpu::set_device(rk.device);
                rk.kv->copy_to_vram(hit.host_pages, pages, *rk.stream);
            }
            give_back(cache->restored(hit.lock, pages)); // stream order fences the RAM pages' reuse
            hit.pages.insert(hit.pages.end(), pages.begin(), pages.end());
        }
        if (hit.snapshot_at == PageLocation::Host) {
            for (Rank& rk : ranks) {
                gpu::set_device(rk.device);
                rk.states->copy_to_vram(hit.snapshot_slot, s.slot, *rk.stream);
            }
        } else {
            copy_state_slot(s.slot, hit.snapshot_slot);
        }
    } else {
        reset_state_slot(s.slot);
    }
    s.pages = std::move(hit.pages);
    s.n_done = hit.tokens;
    s.next_pos = s.pos4_of_cell(s.n_done)[0];
    s.cached_tokens = hit.tokens;
    s.channel->admitted(hit.tokens);
    s.lock = s.resumed = hit.lock;
    if (cache && s.cache_this_request)
        s.tip = PrefixCache::turn_edge(s.n_prompt, kPageTokens);
    // v1: a position-table (image) request runs as a plain batched decode, so it holds no draft state at all.
    if (use_ngram && s.cache_this_request)
        s.drafter.append(s.tokens);
    if (use_mtp && s.cache_this_request)
        s.mtp_slot = mtp->acquire(hit.tokens);
    if (use_dflash && s.cache_this_request && !free_dflash_slots.empty()) {
        // A prefix-cache hit starts the ring cold at P: the first after_step's gap sets valid_from = P. There are no
        // draft KV snapshots, so the output stays exact and only the acceptance is lower.
        s.dflash_slot = free_dflash_slots.back();
        free_dflash_slots.pop_back();
        gpu::set_device(device);
        if (Status st = dflash->reset_slot(s.dflash_slot, r0().stream->get()); !st) {
            log_warn("engine: DFlash slot reset failed: {}", st.error().message);
            release_dflash_slot(s);
        }
    }
    // No sequence outgrows max_context by more than its last sampled token.
    s.tokens.reserve(size_t(std::min(s.n_prompt + int64_t(s.request.max_tokens), int64_t(plan.max_context) + 1)));
    if (!s.image_slices.empty() && (use_mtp || use_ngram || use_dflash))
        log_info("req {}: speculation is off for this image request (position table)", s.id);
    running.push_back(std::move(s));
}

void Engine::Impl::prefill_step(Sequence& s) {
    const Stopwatch chunk_sw;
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
    // A position table is prefill-only and cannot be split across the two pipeline halves (each half would need its
    // own cell and position slices). Image-like requests always run the unpipelined eager path.
    const bool table = !s.prompt_positions.empty();
    const bool split = !table && want_prefill_split(n);
    // The pipeline takes the routed MoE path (one executor call at a time), never the streaming double buffer:
    // mapping it would only waste chunks and would mislabel the timed path as streamed.
    if (split)
        streamed = false;
    // The chunk that contains the tip T writes the snapshot there, into a slot taken now (before the
    // prefill workspace borrows from the expert cache).
    const bool tip_here = cache && s.cache_this_request && !s.tip_written && s.tip > start && s.tip <= start + n;
    if (tip_here && s.tip_slot < 0)
        s.tip_slot = take_slot();
    const bool hook = tip_here && s.tip_slot >= 0;
    if (Status st = prepare_prefill_workspace(n, streamed, split); !st) {
        log_error("engine: prefill workspace resize failed: {}", st.error().message);
        finish(s, FinishReason::Error, st.error().message);
        return;
    }

    const void* prefetched_raw = nullptr;
    int used_ahead_buf = -1;
    if (ple_rows && ple_ahead.valid) {
        if (ple_ahead.seq_id == s.id && ple_ahead.start_tok == start && ple_ahead.n_tokens == n) {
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
                          .start_tok = end_pos,
                          .n_tokens = next_n,
                          .buf_idx = used_ahead_buf >= 0 ? (1 - used_ahead_buf) : 0};
            next_ahead_ptr = &next_ahead;
        }
    }

    // A request with a position table stages its chunk's 4-tuples (AoS) plus, for each token, the 4-tuple of the
    // block-first cell that qsa_pool_keys rotates the completed block with. Text stages neither: cell == position.
    std::span<const int32_t> positions;
    std::vector<int32_t> pool_positions;
    if (table) {
        const auto* prompt_pos = reinterpret_cast<const int32_t*>(s.prompt_positions.data());
        positions = {prompt_pos + 4 * start, size_t(4 * n)};
        const int ratio = r0().model->config().index_compress_ratio;
        pool_positions.resize(size_t(4 * n));
        for (int64_t j = 0; j < n; ++j)
            std::copy_n(prompt_pos + 4 * (((start + j) / ratio) * ratio), 4, pool_positions.begin() + 4 * j);
    }
    step_prev.resize(size_t(n_prev));
    step_plan.all_logits = false;
    step_plan.tokens = std::span(s.tokens).subspan(size_t(start), size_t(n));
    step_plan.seqs = {{.state_slot = s.slot,
                       .first_token = 0,
                       .n_tokens = n,
                       .start_pos = s.next_pos,
                       .start_tok = start,
                       .positions = positions,
                       .pool_positions = pool_positions,
                       .kv_pages = s.pages,
                       .ple_prev_tokens = predecessors(s, start, step_prev.data()),
                       .snapshot_slot = hook ? s.tip_slot : -1,
                       .snapshot_tok = hook ? s.tip : -1,
                       .images = s.image_slices}};
    const bool last = end_pos == s.n_prompt;
    step_params.assign(last ? 1 : 0, sampling_of(s));
    auto ids = run_step(step_plan, step_params, /*decode=*/false, plan.max_context, /*served=*/true, prefetched_raw,
                        next_ahead_ptr);
    if (!ids) {
        log_error("engine: prefill step failed: {}", ids.error().message);
        finish(s, FinishReason::Error, ids.error().message);
        return;
    }
    if (use_dflash) {
        // The tap scratch keeps the step's last min(T, window) rows at row 0; both eager and pipelined prefill use
        // that convention.
        const int keep = std::min(n, dflash_config.n_swa);
        if (Status st = dflash_after_step(s, start + n - keep, keep, 0); !st)
            log_warn("engine: DFlash tap injection after prefill failed: {}", st.error().message);
    }
    if (last && !logit_dump.empty() && last_logits != nullptr) {
        std::vector<float> row(static_cast<size_t>(n_vocab));
        gpu::copy_async(row.data(), last_logits, row.size() * sizeof(float), *r0().stream);
        r0().stream->sync();
        std::ofstream out(logit_dump, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(row.data()), std::streamsize(row.size() * sizeof(float)));
        if (!out)
            log_warn("engine: could not write the logit dump to {}", logit_dump);
    }
    s.n_done += n;
    if (s.image_encode_end && s.image_encode_start) {
        log_info("req {}: vision encode {:.0f} ms for {} image tokens", s.id,
                 s.image_encode_end->elapsed_ms_since(*s.image_encode_start), s.image_rows);
        s.image_encode_start.reset();
        s.image_encode_end.reset();
    }
    if (s.n_done == s.n_prompt && !s.image_buffers.empty()) {
        // The last chunk's image copies are enqueued and the step is fenced: decode never carries image spans.
        release_images(s);
    }
    s.next_pos = s.pos4_of_cell(s.n_done)[0];
    if (use_mtp && s.mtp_slot >= 0) {
        std::vector<ModelRuntime> rts = mtp_runtimes();
        if (Status st = mtp->after_prefill(s.mtp_slot, step_plan, start, n, rts); !st)
            log_warn("engine: MTP prefill KV update failed: {}", st.error().message);
    }
    s.prefill_speed.observe(n, chunk_sw.elapsed_ms());
    log_prefill(s);
    s.tip_written = s.tip_written || hook;
    if (last)
        take_token(s, ids.value()[0]);
}

Result<int> Engine::Impl::run_verify_step(Sequence& s, std::span<const int32_t> drafts,
                                          const ProposalCandidates* proposal, double& out_ms) {
    const int W = int(drafts.size()) + 1;
    const int n_cand = std::min(kernels::kDraftCandidates, int(n_vocab));
    step_tokens.clear();
    step_tokens.push_back(s.tokens[size_t(s.n_done)]);
    step_tokens.insert(step_tokens.end(), drafts.begin(), drafts.end());
    // A table request stages every verify cell's position and the block-first tuple for its indexer block. Text
    // (empty prompt_positions) keeps the old path: no table, rope_neox, null pool positions.
    std::vector<int32_t> positions;
    std::vector<int32_t> pool_positions;
    if (!s.prompt_positions.empty()) {
        const int ratio = r0().model->config().index_compress_ratio;
        positions.resize(size_t(4 * W));
        pool_positions.resize(size_t(4 * W));
        for (int j = 0; j < W; ++j) {
            const int64_t cell = s.n_done + j;
            const auto p4 = s.pos4_of_cell(cell);
            const auto b4 = s.pos4_of_cell((cell / ratio) * ratio);
            std::copy(p4.begin(), p4.end(), positions.begin() + 4 * j);
            std::copy(b4.begin(), b4.end(), pool_positions.begin() + 4 * j);
        }
    }
    step_prev.resize(size_t(n_prev));
    step_plan.tokens = step_tokens;
    step_plan.all_logits = true;
    step_plan.seqs = {{.state_slot = s.slot,
                       .first_token = 0,
                       .n_tokens = W,
                       .start_pos = s.next_pos,
                       .start_tok = s.n_done,
                       .positions = positions,
                       .pool_positions = pool_positions,
                       .kv_pages = s.pages,
                       .ple_prev_tokens = predecessors(s, s.n_done, step_prev.data())}};

    const bool async_ple = ple_rows.has_value();
    if (async_ple) {
        if (Status st = drain_ple_ahead(); !st)
            log_warn("engine: PLE read-ahead drain failed: {}", st.error().message);
    }
    const Stopwatch sw;
    const uint64_t seq = ++ple_seq;
    const uint64_t wait_seq = async_ple ? seq : 0;
    std::vector<ModelRuntime> rts;
    rts.reserve(ranks.size());
    StepShape shape{};
    for (size_t r = 0; r < ranks.size(); ++r) {
        rts.push_back(runtime(r, wait_seq, nullptr, /*verify=*/true));
        AM_TRY(const StepShape sh, ranks[r].model->prepare(step_plan, rts[r]));
        if (r == 0)
            shape = sh;
    }
    params_host[0] = sampling_of(s);
    std::copy(drafts.begin(), drafts.end(), spec_drafts_host);
    spec_slot_host[0] = s.slot;
    if (proposal != nullptr) {
        if (proposal->n_tokens != W - 1 || proposal->cand_ids == nullptr || proposal->cand_q == nullptr ||
            proposal->n_cand != n_cand) {
            return make_error("engine: proposal shape ({}, {} candidates) != verify width {} with {}",
                              proposal->n_tokens, proposal->n_cand, W, n_cand);
        }
        std::copy(proposal->cand_ids, proposal->cand_ids + size_t(W - 1) * size_t(n_cand), spec_cand_ids_host);
        std::copy(proposal->cand_q, proposal->cand_q + size_t(W - 1) * size_t(n_cand), spec_cand_q_host);
    } else {
        // N-gram (and any point-mass) drafts: q is one-hot on the draft token.
        for (int j = 0; j < W - 1; ++j) {
            for (int c = 0; c < n_cand; ++c) {
                const size_t at = size_t(j) * size_t(n_cand) + size_t(c);
                spec_cand_ids_host[at] = c == 0 ? drafts[size_t(j)] : -1;
                spec_cand_q_host[at] = c == 0 ? 1.0f : 0.0f;
            }
        }
    }

    const bool active_tuner = has_cpu_pools() && tune_decode.load(std::memory_order_acquire) && dump_dir.empty();
    float chosen_share = decode_share_cfg.load(std::memory_order_acquire);
    if (active_tuner) {
        const std::optional<float> arm = share_tuner_for(1, W).arm();
        chosen_share = arm.has_value() ? *arm : -1.0f;
    }
    const bool use_cpu = has_cpu_pools() && chosen_share >= 0.0f && dump_dir.empty();
    for (Rank& rk : ranks)
        rk.moe->set_prefill_streamed(false);
    if (use_cpu && chosen_share != applied_decode_share) {
        for (Rank& rk : ranks) {
            gpu::set_device(rk.device);
            rk.moe->set_decode_fetch_share(chosen_share, rk.stream->get());
        }
        applied_decode_share = chosen_share;
    }
    for (Rank& rk : ranks)
        rk.moe->begin_decode_step(seq, use_cpu);

    Status enqueued;
    // A table verify step runs eagerly: the captured graph has pool_pos null and would rotate at a cell.
    const bool graphed =
        use_graphs && W >= 2 && W <= verify_max_w && !r0().verify_graphs.empty() && !shape.position_table;
    if (graphed) {
        const size_t bucket = graph_bucket_for(shape);
        launch_graph_ranks(seq, [&](size_t r) -> gpu::Graph& {
            Rank& rk = ranks[r];
            return (use_cpu && !rk.verify_split_graphs.empty()) ? rk.verify_split_graphs[size_t(W - 2)][bucket]
                                                                : rk.verify_graphs[size_t(W - 2)][bucket];
        });
    } else {
        const StepShape launch_shape = shape.position_table ? shape : verify_shape(W, plan.max_context);
        enqueued = launch_eager_ranks(launch_shape, use_cpu,
                                      [&](size_t r, const StepShape& sh) { return enqueue_verify(r, sh, rts[r]); });
    }
    record_step_done();
    Status ple_io;
    if (async_ple)
        ple_io = ple_rows->wait_async(kPleWatchdogTimeout);
    sync_step_done();
    AM_CHECK(enqueued);
    AM_CHECK(ple_io);

    const int L = std::clamp(spec_n_acc_host[0], 1, W);
    // Only the committed prefix of the window enters the draft ring: the rejected draft rows were injected by the
    // target's forward but must never be draft context.
    if (Status st = dflash_after_step(s, s.n_done, L, 0); !st)
        log_warn("engine: DFlash tap injection after verify failed: {}", st.error().message);
    if (ranks.size() == 2) {
        Rank& r1 = ranks[1];
        gpu::set_device(r1.device);
        const int32_t pair[2] = {s.slot, L};
        auto* dev_pair = static_cast<int32_t*>(r1.spec_commit->data());
        gpu::copy_async(dev_pair, pair, sizeof(pair), *r1.stream);
        r1.states->commit(dev_pair, dev_pair + 1, 1, W, *r1.verify_scratch, *r1.stream);
        r1.stream->sync();
    }
    out_ms = sw.elapsed_ms();
    if (active_tuner) {
        ShareTuner& st = share_tuner_for(1, W);
        if (st.observe_step(out_ms)) {
            const auto cur = st.current();
            log_info("autotune: verify (W={}) -> {}", W,
                     cur ? std::format("split share {:.2f}", *cur) : std::string("plain (GPU-only)"));
        }
    }
    return L;
}

Status Engine::Impl::dflash_after_step(Sequence& s, int64_t pos0, int n, int64_t first_row) {
    if (!use_dflash || s.dflash_slot < 0 || n <= 0)
        return {};
    gpu::set_device(device);
    return dflash->after_step(s.dflash_slot, pos0, n, first_row, r0().model->dflash_taps(), r0().stream->get());
}

void Engine::Impl::release_dflash_slot(Sequence& s) {
    if (s.dflash_slot >= 0) {
        free_dflash_slots.push_back(s.dflash_slot);
        s.dflash_slot = -1;
    }
}

void Engine::Impl::spec_decode_single(Sequence& s) {
    const int rem_gen = s.request.max_tokens - s.n_generated;
    const int rem_ctx = plan.max_context - int(s.n_done) - 1;
    const int max_k = std::min({verify_max_w - 1, rem_gen - 1, rem_ctx});

    std::vector<int32_t> drafts;
    bool from_ngram = false;
    int ngram_match = 0;

    if (use_ngram && max_k >= 1) {
        SuffixDrafter::Proposal prop = s.drafter.propose(max_k);
        const int nk = draft_policy.choose(int(prop.drafts.size()), prop.match_len);
        if (nk > 0) {
            drafts.assign(prop.drafts.begin(), prop.drafts.begin() + nk);
            from_ngram = true;
            ngram_match = prop.match_len;
        }
    }

    const Stopwatch round_sw;
    std::vector<ModelRuntime> mtp_rts;
    if (use_mtp && s.mtp_slot >= 0)
        mtp_rts = mtp_runtimes();
    MtpDraft::Proposal proposal;
    ProposalCandidates proposal_view;
    const ProposalCandidates* proposal_ptr = nullptr;
    bool from_dflash = false;
    // DFlash rows the verify path stages: one slot per proposal row, padded to the verify candidate width.
    std::vector<int32_t> dflash_cand_ids;
    std::vector<float> dflash_cand_q;
    if (drafts.empty() && use_mtp && s.mtp_slot >= 0 && max_k >= 1) {
        if (!mtp->ready(s.mtp_slot)) {
            ++s.spec_mtp_ready_miss;
        } else {
            const int mk = std::min(mtp_k, max_k);
            if (grow_pages(s, s.n_done + mk + 1)) {
                if (mtp->draft(s.mtp_slot, s.n_done, s.next_pos, mk, s.tokens, s.pages, s.slot, sampling_of(s),
                               mtp_p_min, proposal, mtp_rts)) {
                    drafts = proposal.tokens;
                    spec_gated += uint64_t(proposal.gated);
                    if (proposal.tokens.empty())
                        ++s.spec_mtp_gated;
                    proposal_view = {int(proposal.tokens.size()), proposal.cand_ids, proposal.cand_q, proposal.n_cand};
                    proposal_ptr = &proposal_view;
                } else {
                    ++s.spec_mtp_fail;
                }
            }
        }
    }
    if (drafts.empty() && use_dflash && s.dflash_slot >= 0 && max_k >= 1) {
        const int dk = std::min({dflash_k, max_k, dflash_config.block_size - 1});
        if (grow_pages(s, s.n_done + dk + 1)) {
            DflashProposal dp;
            gpu::set_device(device);
            const Status st = dflash->draft(s.dflash_slot, s.n_done, s.tokens[size_t(s.n_done)], dk, sampling_of(s),
                                            dflash_p_min, dp, r0().stream->get());
            s.spec_dflash_block_ms += dflash->timing().block_ms;
            s.spec_dflash_selector_ms += dflash->timing().selector_ms;
            if (!st) {
                log_warn("engine: DFlash draft failed: {}", st.error().message);
            } else if (dp.tokens.empty()) {
                ++spec_dflash_gated;
                ++s.spec_dflash_gated;
            } else {
                drafts = dp.tokens;
                from_dflash = true;
                const int n_cand = std::min(kernels::kDraftCandidates, int(n_vocab));
                const int top_k = int(dp.cand_ids.size() / dp.tokens.size());
                dflash_cand_ids.assign(size_t(drafts.size()) * size_t(n_cand), -1);
                dflash_cand_q.assign(size_t(drafts.size()) * size_t(n_cand), 0.0f);
                for (size_t j = 0; j < drafts.size(); ++j)
                    for (int c = 0; c < top_k && c < n_cand; ++c) {
                        dflash_cand_ids[j * size_t(n_cand) + size_t(c)] =
                            dp.cand_ids[j * size_t(top_k) + size_t(c)];
                        dflash_cand_q[j * size_t(n_cand) + size_t(c)] = dp.cand_q[j * size_t(top_k) + size_t(c)];
                    }
                proposal_view = {int(drafts.size()), dflash_cand_ids.data(), dflash_cand_q.data(), n_cand};
                proposal_ptr = &proposal_view;
            }
        }
    }

    if (drafts.empty()) {
        // Plain W = 1 decode step.
        ++spec_plain;
        ++s.spec_plain;
        step_tokens.assign(1, s.tokens[size_t(s.n_done)]);
        step_prev.resize(size_t(n_prev));
        step_params.assign(1, sampling_of(s));
        step_plan.all_logits = false;
        step_plan.tokens = step_tokens;
        step_plan.seqs = {{.state_slot = s.slot,
                           .first_token = 0,
                           .n_tokens = 1,
                           .start_pos = s.next_pos,
                           .start_tok = s.n_done,
                           .kv_pages = s.pages,
                           .ple_prev_tokens = predecessors(s, s.n_done, step_prev.data())}};
        auto ids = run_step(step_plan, step_params, /*decode=*/true, plan.max_context);
        if (!ids) {
            log_error("engine: decode step failed: {}", ids.error().message);
            finish(s, FinishReason::Error, ids.error().message);
            return;
        }
        if (Status st = dflash_after_step(s, s.n_done, 1, 0); !st)
            log_warn("engine: DFlash tap injection after decode failed: {}", st.error().message);
        if (use_mtp && s.mtp_slot >= 0) {
            if (use_ngram && mtp->ready(s.mtp_slot)) {
                const Status synced =
                    mtp->after_plain(s.mtp_slot, s.n_done, s.next_pos, s.tokens, s.pages, s.slot, mtp_rts);
                if (!synced)
                    log_warn("engine: MTP plain-step sync failed: {}", synced.error().message);
            } else {
                mtp->after_decode(s.mtp_slot, mtp_rts);
            }
        }
        note_decode(s, 1, round_sw.elapsed_ms());
        ++s.n_done;
        s.next_pos = s.pos4_of_cell(s.n_done)[0];
        take_token(s, ids.value()[0]);
        return;
    }

    const int W = int(drafts.size()) + 1;
    if (!grow_pages(s, s.n_done + W)) {
        finish(s, FinishReason::Length);
        return;
    }
    double verify_ms = 0.0;
    auto res = run_verify_step(s, drafts, proposal_ptr, verify_ms);
    if (!res) {
        log_error("engine: verify step failed: {}", res.error().message);
        finish(s, FinishReason::Error, res.error().message);
        return;
    }
    const int L = res.value();
    const int64_t C = s.n_done;
    const int64_t verify_pos = s.next_pos; // position of the window's first token, cell C
    s.n_done += L;
    s.next_pos = s.pos4_of_cell(s.n_done)[0];
    // Roll back any excess tail KV pages allocated for rejected draft positions.
    const int keep_pages = pages_for(s.n_done);
    while (int(s.pages.size()) > keep_pages) {
        release_kv_page(s.pages.back());
        s.pages.pop_back();
    }
    if (use_mtp && s.mtp_slot >= 0) {
        if (Status st =
                mtp->after_verify(s.mtp_slot, L, C, verify_pos, s.tokens, drafts, from_ngram, s.pages, s.slot, mtp_rts);
            !st)
            log_warn("engine: MTP verify update failed: {}", st.error().message);
    }

    ++spec_rounds;
    spec_drafted += uint64_t(W - 1);
    spec_accepted += uint64_t(L - 1);
    ++s.spec_rounds;
    s.spec_drafted += uint64_t(W - 1);
    s.spec_accepted += uint64_t(L - 1);
    if (from_dflash) {
        ++spec_dflash_rounds;
        ++s.spec_dflash_rounds;
        s.spec_dflash_verify_ms += verify_ms;
    } else if (!from_ngram) {
        ++s.spec_mtp_rounds;
    }
    if (from_dflash || !from_ngram) {
        for (int i = 0; i < L - 1 && i < int(s.spec_acc_pos.size()); ++i)
            ++s.spec_acc_pos[size_t(i)];
    }
    if (from_ngram)
        ++s.spec_ngram;
    const double round_ms = round_sw.elapsed_ms();
    if (use_ngram) {
        draft_policy.observe_cost(W, round_ms);
        if (from_ngram)
            draft_policy.observe_round(W - 1, L - 1, ngram_match);
    }
    note_decode(s, L, round_ms);

    for (int j = 0; j < L && !s.done; ++j)
        take_token(s, spec_out_tokens_host[j]);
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
    // A table request runs as a plain batched decode in v1: the MTP/n-gram draft and verify plans would need the
    // same per-cell pool table before they can be exact (0069 wires image requests end to end).
    if (batch.size() == 1 && verify_max_w > 1 && dump_dir.empty() && batch[0]->prompt_positions.empty()) {
        spec_decode_single(*batch[0]);
        return;
    }
    // If any sequence in this step carries a position table, every sequence stages one: a table can complete an
    // indexer block whose first cell is in an earlier step, which stage() cannot derive from the step alone. Text
    // slices get equal positions and their block-first cell's position, so IMROPE is bit-identical to rope_neox.
    const bool table = std::ranges::any_of(batch, [](const Sequence* s) { return !s->prompt_positions.empty(); });
    std::vector<int32_t> positions;
    std::vector<int32_t> pool_positions;
    if (table) {
        const int ratio = r0().model->config().index_compress_ratio;
        positions.resize(4 * batch.size());
        pool_positions.resize(4 * batch.size());
        for (size_t i = 0; i < batch.size(); ++i) {
            const auto p4 = batch[i]->pos4_of_cell(batch[i]->n_done);
            const auto b4 = batch[i]->pos4_of_cell((batch[i]->n_done / ratio) * ratio);
            std::copy(p4.begin(), p4.end(), positions.begin() + 4 * std::ptrdiff_t(i));
            std::copy(b4.begin(), b4.end(), pool_positions.begin() + 4 * std::ptrdiff_t(i));
        }
    }
    step_tokens.clear();
    step_prev.resize(batch.size() * size_t(n_prev));
    step_params.clear();
    step_plan.all_logits = false;
    step_plan.seqs.clear();
    for (size_t i = 0; i < batch.size(); ++i) {
        const Sequence& s = *batch[i];
        step_tokens.push_back(s.tokens[size_t(s.n_done)]);
        step_params.push_back(sampling_of(s));
        step_plan.seqs.push_back(
            {.state_slot = s.slot,
             .first_token = int(i),
             .n_tokens = 1,
             .start_pos = s.next_pos,
             .start_tok = s.n_done,
             .positions = table ? std::span<const int32_t>(positions).subspan(4 * i, 4) : std::span<const int32_t>{},
             .pool_positions =
                 table ? std::span<const int32_t>(pool_positions).subspan(4 * i, 4) : std::span<const int32_t>{},
             .kv_pages = s.pages,
             .ple_prev_tokens = predecessors(s, s.n_done, step_prev.data() + i * size_t(n_prev))});
    }
    step_plan.tokens = step_tokens;
    const Stopwatch step_sw;
    auto ids = run_step(step_plan, step_params, /*decode=*/true, plan.max_context);
    if (!ids) {
        log_error("engine: decode step failed: {}", ids.error().message);
        for (Sequence* s : batch)
            finish(*s, FinishReason::Error, ids.error().message);
        return;
    }
    const double step_ms = step_sw.elapsed_ms();
    // The tap scratch holds one row per step token in plan order; each sequence's row is its batch index.
    for (size_t i = 0; i < batch.size(); ++i) {
        if (Status st = dflash_after_step(*batch[i], batch[i]->n_done, 1, int64_t(i)); !st)
            log_warn("engine: DFlash tap injection after decode failed: {}", st.error().message);
    }
    for (size_t i = 0; i < batch.size(); ++i) {
        note_decode(*batch[i], 1, step_ms);
        ++batch[i]->n_done;
        batch[i]->next_pos = batch[i]->pos4_of_cell(batch[i]->n_done)[0];
        if (use_mtp && batch[i]->mtp_slot >= 0)
            mtp->invalidate(batch[i]->mtp_slot);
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

Result<Engine> Engine::create(const GgufModel& model, const EngineOptions& options, const GgufModel* dflash_gguf) {
    const EngineOptions& o = options;
    if (o.max_seqs < 1 || o.max_chunk < 1 || o.concurrent_max_chunk < 1 || o.max_context < 0 || o.kv_step_tokens < 1 ||
        o.max_context > std::numeric_limits<int>::max() - kPageTokens || o.older_snapshot_spacing < 0)
        return make_error("Engine::create: invalid limits: {} sequences, {}-token chunks, {} max_context, {} kv_step",
                          o.max_seqs, o.max_chunk, o.max_context, o.kv_step_tokens);
    if (o.spec_dflash && dflash_gguf == nullptr)
        return make_error("--spec dflash needs --draft-model PATH");
    if (!o.spec_dflash && dflash_gguf != nullptr)
        return make_error("--draft-model is only valid with --spec dflash");
    if (o.spec_dflash && (o.spec_mtp || o.spec_ngram))
        return make_error("--spec dflash cannot be combined with mtp or ngram");
    if (o.spec_dflash_n_max < 1 || o.spec_dflash_n_max > 7)
        return make_error("--spec-dflash-n-max {}: expected an integer in [1, 7]", o.spec_dflash_n_max);
    if (o.spec_dflash_p_min < 0.0f || o.spec_dflash_p_min > 1.0f)
        return make_error("--spec-dflash-p-min {}: expected a float in [0, 1]", o.spec_dflash_p_min);
    AM_TRY(const std::vector<gpu::DeviceInfo> devices, gpu::list_devices());
    const std::vector<int> devs = o.devices.empty() ? std::vector<int>{o.device} : o.devices;
    if (devs.empty() || devs.size() > 2)
        return make_error("Engine::create: expected 1 or 2 GPUs, got {}", devs.size());
    if (devs.size() == 2 && devs[0] == devs[1])
        return make_error("Engine::create: duplicate device ordinal {}", devs[0]);
    for (int d : devs) {
        if (d < 0 || d >= int(devices.size()))
            return make_error("Engine::create: device {} doesn't exist ({} visible)", d, devices.size());
        gpu::set_device(d);
        AM_CHECK(kernels::init());
    }
    const int tp_size = int(devs.size());
    const size_t unit = devices[size_t(devs[0])].vram_granularity;
    for (int d : devs) {
        if (devices[size_t(d)].vram_granularity != unit)
            return make_error("Engine::create: GPU {} has VMM granularity {} != GPU {}'s {}", d,
                              devices[size_t(d)].vram_granularity, devs[0], unit);
    }

    auto impl = std::make_unique<Impl>();
    Impl& m = *impl;
    using Rank = Impl::Rank;
    MemoryPlan& plan = m.plan;
    m.device = devs[0];
    m.dump_dir = o.dump_dir;
    m.cache_cap_bytes = o.cache_bytes;
    m.kv_step_pages = std::max(1, (o.kv_step_tokens + kPageTokens - 1) / kPageTokens);
    m.ranks.resize(devs.size());
    for (size_t r = 0; r < devs.size(); ++r)
        m.ranks[r].device = devs[r];

    // 1. Budgets. Measure each GPU and take the symmetric minimum so both ranks stay in lockstep.
    std::vector<uint64_t> vram_free_init(devs.size());
    int64_t engine_budget = std::numeric_limits<int64_t>::max();
    for (size_t r = 0; r < devs.size(); ++r) {
        const int d = devs[r];
        const uint64_t d_total = devices[size_t(d)].vram_total;
        const uint64_t d_free = gpu::vram_free(d);
        const uint64_t d_ctx = gpu::context_bytes(d);
        const uint64_t d_alloc = gpu::vram_allocatable(d);
        vram_free_init[r] = d_free;
        if (o.keep_free_vram_bytes >= d_total)
            return make_error("too little memory for the minimum configuration: --keep-free-vram-mib {} keeps all of "
                              "device {}'s {:.0f} MiB free",
                              o.keep_free_vram_bytes >> 20, d, mib(int64_t(d_total)));
        const uint64_t vram_by_reserve = d_total - o.keep_free_vram_bytes;
        const uint64_t vram_by_free = d_ctx + d_alloc;
        const uint64_t d_budget = std::min(vram_by_reserve, vram_by_free);
        const int64_t d_eng = int64_t(d_budget) - int64_t(d_ctx);
        if (r == 0 || d_eng < engine_budget) {
            plan.vram_total = d_total;
            plan.vram_free = d_free;
            plan.context = d_ctx;
            plan.vram_allocatable = d_alloc;
            plan.budget = d_budget;
            engine_budget = d_eng;
        }
        log_info("memory plan: VRAM {:.2f} GiB (device {}), reserve {:.2f} GiB, budget {:.2f} GiB; context {:.2f} "
                 "GiB, driver grants {:.2f} GiB; {}",
                 gib(int64_t(d_total)), d, gib(int64_t(o.keep_free_vram_bytes)), gib(int64_t(d_budget)),
                 gib(int64_t(d_ctx)), gib(int64_t(d_alloc)),
                 vram_by_reserve <= vram_by_free ? "reserve bounds it"
                                                 : std::format("free VRAM bounds it ({:.2f} GiB short)",
                                                               gib(int64_t(vram_by_reserve - vram_by_free))));
    }
    const auto used = [&] {
        int64_t mx = 0;
        for (size_t r = 0; r < devs.size(); ++r)
            mx = std::max(mx, int64_t(vram_free_init[r]) - int64_t(gpu::vram_free(devs[r])));
        return mx;
    };

    AM_TRY(const uint64_t ram_total, total_ram_bytes());
    if (o.keep_free_ram_bytes >= ram_total)
        return make_error("too little memory for the minimum configuration: --keep-free-ram-mib {} keeps all of the "
                          "{:.0f} MiB of RAM free",
                          o.keep_free_ram_bytes >> 20, mib(int64_t(ram_total)));
    const uint64_t ram_budget = ram_total - o.keep_free_ram_bytes;
    plan.ram_budget = ram_budget;
    log_info("memory plan: RAM {:.2f} GiB, reserve {:.2f} GiB, budget {:.2f} GiB", gib(int64_t(ram_total)),
             gib(int64_t(o.keep_free_ram_bytes)), gib(int64_t(ram_budget)));

    // 2. The model, its experts in pinned RAM and the PLE rows on disk.
    // Speculation is opt-in (--spec). Dumps are per-step, so they disable it; warn rather than surprise.
    const bool want_mtp = o.spec_mtp;
    const bool want_ngram = o.spec_ngram;
    const bool want_dflash = o.spec_dflash;
    if (!o.dump_dir.empty() && (want_mtp || want_ngram || want_dflash))
        log_warn("speculative decoding is disabled while --debug dump is on (dumps are per-step)");
    const bool spec = o.dump_dir.empty() && (want_mtp || want_ngram || want_dflash);
    const CpuInfo cpu = detect_cpu();
    uint64_t ram_left = ram_budget;
    plan.ram_pinned = 0;
    for (size_t r = 0; r < devs.size(); ++r) {
        AM_TRY(Qwen4 q, Qwen4::load(model, devs[r], int(r), tp_size, spec && want_mtp));
        m.ranks[r].model.emplace(std::move(q));
        AM_TRY(ExpertStore store, ExpertStore::load(m.ranks[r].model->moe_layers(), cpu, ram_left, int(r), tp_size));
        const uint64_t sb = store.bytes();
        plan.ram_pinned += sb;
        ram_left = ram_left > sb ? ram_left - sb : 0;
        m.ranks[r].store.emplace(std::move(store));
    }
    const Qwen4Config& c = m.r0().model->config();
    m.n_vocab = c.n_vocab;
    m.n_prev = std::max(0, c.ple_ngram - 1);
    m.use_mtp = m.r0().model->has_mtp();
    m.use_ngram = spec && want_ngram;
    m.mtp_k = m.use_mtp ? o.spec_mtp_n_max : 0;
    m.mtp_p_min = o.spec_mtp_p_min;
    m.ngram_k = m.use_ngram ? std::clamp(o.spec_ngram_n_max, 1, kMaxNgramDraft) : 0;
    if (spec && want_dflash) {
        // The draft is its own GGUF: load it after the target, validate it against the target's tables,
        // then enable the target taps it consumes. Tap scratch joins dense_bytes(), so this happens before reserve.
        AM_TRY(DflashDraft loaded, DflashDraft::load(*dflash_gguf));
        const DflashConfig dc = loaded.config();
        if (dc.n_embd != c.n_embd)
            return make_error("--draft-model: the draft's embedding width {} differs from the target's {}", dc.n_embd,
                              c.n_embd);
        if (dc.n_vocab != m.n_vocab)
            return make_error("--draft-model: the draft vocabulary {} differs from the target's {}", dc.n_vocab,
                              m.n_vocab);
        for (int layer : dc.target_layers)
            if (layer >= c.n_layer)
                return make_error("--draft-model: target tap {} is outside the target's {} blocks", layer, c.n_layer);
        if (dc.selector_top_k > kernels::kDraftCandidates)
            return make_error("--draft-model: selector top-k {} exceeds the {}-candidate verify staging", dc.selector_top_k,
                              kernels::kDraftCandidates);
        AM_TRY(std::vector<std::string> target_tokens, model.strs("tokenizer.ggml.tokens"));
        AM_TRY(std::vector<std::string> draft_tokens, dflash_gguf->strs("tokenizer.ggml.tokens"));
        if (target_tokens != draft_tokens) {
            size_t at = 0;
            while (at < target_tokens.size() && at < draft_tokens.size() && target_tokens[at] == draft_tokens[at])
                ++at;
            return make_error("--draft-model: the draft tokenizer differs from the target's ({} vs {} tokens, first "
                              "difference at {})",
                              draft_tokens.size(), target_tokens.size(), at);
        }
        AM_CHECK(m.r0().model->enable_dflash_taps(dc.target_layers, dc.n_swa));
        m.use_dflash = true;
        m.dflash_k = o.spec_dflash_n_max;
        m.dflash_p_min = o.spec_dflash_p_min;
        m.dflash_config = dc;
        m.dflash_draft.emplace(std::move(loaded));
        log_info("dflash: {} blocks, {} taps, block {} (mask {}), selector top-k {}, window {}; p_min {:.2f}, k {}",
                 dc.n_layer, dc.target_layers.size(), dc.block_size, dc.mask_token, dc.selector_top_k, dc.n_swa,
                 m.dflash_p_min, m.dflash_k);
    }
    m.verify_max_w = std::max({1, m.use_mtp ? m.mtp_k + 1 : 1, m.use_ngram ? m.ngram_k + 1 : 1,
                               m.use_dflash ? m.dflash_k + 1 : 1});
    m.draft_policy = DraftPolicy(m.verify_max_w);
    if (o.spec_mtp && o.dump_dir.empty() && !m.r0().model->has_mtp())
        return make_error("--spec mtp: this checkpoint has no MTP block (nextn.* tensors)");
    plan.dense = m.r0().model->dense_bytes();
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
    // Plan-derived profitability floor for the two-chunk prefill pipeline: the largest chunk the scheduler
    // can hand over, gated by the chunk length at which the fill/drain layer is paid for by the hidden reduces.
    if (tp_size == 2) {
        m.pipeline_min_tokens =
            plan.max_chunk >= kPrefillPipelineMinTokens ? kPrefillPipelineMinTokens : plan.max_chunk + 1;
        // The first communicator serves every TP prefill reduce; the second only half chunks. Create it when any even
        // chunk at or above the floor fits the plan (the scheduler trims an odd prompt chunk to the even size).
        const int split_chunk = m.prefill_max_tokens % 2 == 0 ? m.prefill_max_tokens : m.prefill_max_tokens - 1;
        const bool split = m.r0().model->pipeline_capable(split_chunk, m.pipeline_min_tokens);
        log_info("engine: prefill pipeline from {} tokens (max chunk {}, context {}): {}", m.pipeline_min_tokens,
                 plan.max_chunk, est_max_context, split ? "enabled" : "never engages");
        // One stage slot holds a whole reduced tensor (one per parity slot), so the model's consumer can fold the
        // peer add into its next kernel instead of a separate pass. The first context serves every TP prefill
        // reduce; the second only serves the pipeline's half chunks, so it costs VRAM only when the plan can split.
        const int64_t stage_elems = int64_t(m.prefill_max_tokens) * int64_t(c.n_embd);
        // The draft head's fixed rank 0 -> rank 1 hidden slot is 8 x n_embd; only rank 0 runs the draft block.
        const int64_t hidden_elems = m.use_dflash ? int64_t(m.dflash_config.block_size) * int64_t(c.n_embd) : 0;
        AM_TRY(TpComm comm, TpComm::create(devs, stage_elems, hidden_elems));
        m.tp.emplace(std::move(comm));
        if (split) {
            AM_TRY(TpComm comm_b, TpComm::create(devs, stage_elems / 2));
            m.tp_b.emplace(std::move(comm_b));
        }
    }
    if (const TensorInfo* table = m.r0().model->weights().global.ple_table) {
        for (int d : devs)
            AM_CHECK(gpu::probe_memops(d));
        AM_TRY(gpu::Doorbell db, gpu::Doorbell::create());
        m.ple_ready.emplace(std::move(db));
        const int io_threads = std::max(1, int(cpu.physical_core_cpus.size()));
        AM_TRY(RowStore rows, RowStore::open(*table, model.files()[size_t(table->file_index)], io_threads));
        m.ple_rows.emplace(std::move(rows));
        log_info("engine: PLE rows: {} I/O threads", io_threads);
    }

    const KvGeometry kvg = c.kv_geometry(kPageTokens, m.use_mtp);
    const size_t full_kv_page_bytes = KvPool::page_stride_bytes(kvg);
    const size_t idx_kv_page_bytes = KvPool::idx_page_stride_bytes(kvg);
    const size_t host_kv_page_bytes = KvPool::kv_page_stride_bytes(kvg);
    if (full_kv_page_bytes == 0 || idx_kv_page_bytes == 0 || host_kv_page_bytes == 0)
        return make_error("Engine::create: invalid KV geometry");
    const size_t state_bytes = c.state_bytes_per_slot();
    plan.cache_floor = MoeExecutor::cache_floor_bytes(*m.r0().store);
    const size_t floor_chunks = MoeExecutor::cache_chunks_for(*m.r0().store, plan.cache_floor, unit);
    const size_t max_cache_req = o.cache_bytes > 0 ? o.cache_bytes : size_t(1) << 44;
    if (o.cache_bytes > 0 && o.cache_bytes < plan.cache_floor)
        return make_error("--debug cache-mib {}: below the expert cache floor ({:.0f} MiB)", o.cache_bytes >> 20,
                          mib(int64_t(plan.cache_floor)));
    if (floor_chunks == SIZE_MAX)
        return make_error("Engine::create: failed to size MoeExecutor");

    // Decide KV RAM tier: in auto mode, enable only when full VRAM KV cannot fit the target context
    // (explicit --max-context, or 256k tokens in auto mode) alongside the expert cache floor and fixed overhead.
    if (m.use_dflash) {
        // The draft's weights, ring and scratch are fixed VRAM on rank 0, allocated before the pool and before the
        // sequence-cap fit test so both see the cost. It is sized for the configured cap; a lowered cap just leaves
        // the extra ring slots unused. The tap scratch is already part of dense_bytes().
        gpu::set_device(m.device);
        const int inject_rows = std::min(m.dflash_config.n_swa, std::max(1, m.prefill_max_tokens));
        AM_TRY(DflashModel dm,
               DflashModel::create(*m.dflash_draft,
                                   {.device = m.device, .max_seqs = o.max_seqs, .max_inject_rows = inject_rows}));
        const uint64_t weights = dm.weight_bytes();
        const uint64_t ring = dm.ring_bytes();
        const uint64_t scratch = dm.scratch_bytes();
        plan.dflash = weights + ring + scratch;
        m.dflash.emplace(std::move(dm));
        log_info("dflash: fixed {:.1f} MiB on GPU {} (weights {:.1f}, ring {:.1f} for up to {} sequences, scratch "
                 "{:.1f}); target taps {:.1f} MiB in dense; the elastic pool and sequence cap are sized after both",
                 mib(int64_t(plan.dflash)), m.device, mib(int64_t(weights)), mib(int64_t(ring)), o.max_seqs,
                 mib(int64_t(scratch)), mib(int64_t(m.r0().model->dflash_bytes())));
    }
    constexpr int kKvTierCacheBlocks = 4096; // 16,384 tokens/layer in fixed VRAM block cache
    const int64_t left_after_dense = engine_budget - used();
    AM_TRY(const uint64_t avail_ram_now, available_ram_bytes());
    const uint64_t ram_for_kv_and_prefix = std::min(ram_left, avail_ram_now);
    const int target_vram_kv_pages = o.max_context > 0 ? est_max_pages : std::min(est_max_pages, 262144 / kPageTokens);
    const uint64_t target_vram_kv_bytes = uint64_t(target_vram_kv_pages) * full_kv_page_bytes;
    const uint64_t vram_kv_reserve = plan.cache_floor + uint64_t(2) * state_bytes + (512ull << 20);
    const bool vram_tight_for_kv = int64_t(target_vram_kv_bytes + vram_kv_reserve) > left_after_dense;
    const uint64_t min_tier_ram = uint64_t(est_max_pages) * host_kv_page_bytes * uint64_t(tp_size);
    const uint64_t auto_ram_headroom = 4ull << 30;
    bool use_kv_tier = false;
    if (o.kv_ram_offload == KvRamOffload::On) {
        use_kv_tier = true;
    } else if (o.kv_ram_offload == KvRamOffload::Auto) {
        use_kv_tier = vram_tight_for_kv && ram_for_kv_and_prefix >= min_tier_ram + auto_ram_headroom;
    }
    const size_t kv_page_bytes = use_kv_tier ? idx_kv_page_bytes : full_kv_page_bytes;
    const size_t tier_vram_est = use_kv_tier ? KvPool::tier_vram_bytes_for(kvg, est_max_pages, kKvTierCacheBlocks) : 0;

    // 4. Sequence cap: the cap, lowered until warm-up (cap states + minimal KV + cache floor + fixed decode
    // step buffers) fits the VRAM budget.
    const int warm_kv_pages =
        std::max(1, (std::min({plan.max_chunk, est_max_context, 1024}) + kPageTokens - 1) / kPageTokens);
    const size_t warm_kv_chunks = ceil_div(size_t(warm_kv_pages) * full_kv_page_bytes, unit);
    const size_t ple_iota_extra =
        std::ranges::any_of(c.layers, &LayerConfig::ple)
            ? align_up(size_t(m.prefill_max_tokens) * size_t(c.ple_n_heads()) * sizeof(int32_t))
            : 0;
    const size_t verify_scratch_bytes = m.verify_max_w > 1 ? size_t(m.verify_max_w) * state_bytes : 0;
    // Free VRAM kept for the per-request image embedding buffers: each admitted sequence may hold the largest image's
    // rows. They are allocated outside the elastic pool, so the plan must not map this headroom.
    const bool has_vision = m.r0().model->has_vision();
    const auto image_reserve_bytes = [&](int n) {
        return has_vision ? size_t(n) * size_t(vision::kMaxImageTokens) * size_t(c.n_embd) * sizeof(float) : 0;
    };
    const auto min_needed_for_seqs = [&](int n) -> int64_t {
        const int dec_tok = std::max(n, m.verify_max_w);
        const size_t steps = m.r0().model->step_bytes(m.decode_limits(n, est_max_context));
        const size_t ms = MoeExecutor::scratch_bytes_for(*m.r0().store, dec_tok, max_cache_req);
        const size_t st_chunks = ceil_div(size_t(n) * state_bytes, unit);
        const size_t elastic_min = (floor_chunks + st_chunks + warm_kv_chunks) * unit;
        size_t total = 0;
        if (steps == SIZE_MAX || ms == SIZE_MAX || __builtin_add_overflow(steps, ple_iota_extra, &total) ||
            __builtin_add_overflow(total, sampler_bytes(n, m.verify_max_w, m.n_vocab), &total) ||
            __builtin_add_overflow(total, verify_scratch_bytes, &total) ||
            __builtin_add_overflow(total, image_reserve_bytes(n), &total) ||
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
    m.free_dflash_slots.resize(size_t(cap));
    for (int i = 0; i < cap; ++i)
        m.free_dflash_slots[size_t(i)] = cap - 1 - i; // pop_back hands out 0, 1, ...
    const int decode_max_tok = std::max(cap, m.verify_max_w);
    // State slots a running sequence holds: its live state and, with the prefix cache, the snapshot at its tip.
    const int seq_slots = o.prefix_cache ? 2 : 1;
    const size_t moe_scratch = MoeExecutor::scratch_bytes_for(*m.r0().store, decode_max_tok, max_cache_req);
    if (moe_scratch == SIZE_MAX)
        return make_error("Engine::create: failed to size MoeExecutor");

    // 5. Reserve fixed decode buffers (sampler on rank 0, streams on all ranks) and run warm-up on a temporary minimal
    // ChunkPool so kernel local memory and decode graph memory are reserved and measured before sizing the elastic
    // pool.
    AM_CHECK(m.carve_sampler(cap));
    for (size_t r = 0; r < m.ranks.size(); ++r) {
        Rank& rk = m.ranks[r];
        AM_TRY(gpu::Stream stream, gpu::Stream::create(rk.device));
        rk.stream.emplace(std::move(stream));
        if (m.ranks.size() == 2) {
            AM_TRY(gpu::Stream stream_b, gpu::Stream::create(rk.device));
            rk.stream_b.emplace(std::move(stream_b));
        }
        AM_TRY(gpu::Event done, gpu::Event::create(rk.device, /*timing=*/false));
        rk.step_done.emplace(std::move(done));
        if (m.verify_max_w > 1) {
            AM_TRY(VerifyScratch vs,
                   VerifyScratch::create(rk.device, c.state_layout(), /*max_seqs=*/1, m.verify_max_w));
            rk.verify_scratch.emplace(std::move(vs));
            if (r > 0) {
                AM_TRY(gpu::DeviceBuffer sc, gpu::DeviceBuffer::create(rk.device, 2 * sizeof(int32_t)));
                rk.spec_commit.emplace(std::move(sc));
            }
        }
    }
    if (m.use_mtp) {
        std::vector<MtpDraft::Rank> views;
        views.reserve(m.ranks.size());
        for (Rank& rk : m.ranks)
            views.push_back({.model = &*rk.model, .stream = &*rk.stream, .device = rk.device});
        AM_TRY(MtpDraft draft, MtpDraft::create(std::move(views), cap, decode_max_tok, std::max(1, m.mtp_k)));
        m.mtp.emplace(std::move(draft));
    }
    m.running.reserve(size_t(cap));
    m.step_batch.reserve(size_t(cap));
    m.step_tokens.reserve(size_t(decode_max_tok));
    m.step_prev.reserve(size_t(cap) * size_t(m.n_prev));
    m.step_params.reserve(size_t(cap));
    m.use_graphs = o.decode_graphs && o.dump_dir.empty();
    m.pipeline_enabled = o.prefill_pipeline;
    m.logit_dump = o.logit_dump;
    m.decode_share_cfg.store(o.decode_fetch_share.value_or(-1.0f), std::memory_order_release);
    m.routed_use_cpu = o.routed_fetch_share.value_or(0.35f) >= 0.0f && o.dump_dir.empty();

    // CPU expert offload is sized by residency, not topology: one pool per rank over that rank's
    // sliced store, created only when the experts cannot fit at the target context (the conservative bound
    // below, the pre-warmup estimate of cache_fully_resident()). TP=1 and TP=2 only - this engine rejects
    // more than two GPUs above. An explicit --debug CPU share forces creation so the A/B switches stay
    // meaningful on a fully resident config.
    const bool cpu_has_moe = m.r0().store->layer_end() > 0;
    const int cpu_target_context = o.max_context > 0 ? est_max_context : std::min(est_max_context, 262144);
    const bool cpu_force_pool = (o.decode_fetch_share && *o.decode_fetch_share >= 0.0f) ||
                                (o.routed_fetch_share && *o.routed_fetch_share >= 0.0f);
    uint64_t cpu_max_store_bytes = 0;
    for (const Rank& rk : m.ranks)
        cpu_max_store_bytes = std::max(cpu_max_store_bytes, rk.store->bytes());
    int64_t cpu_cache_bound = 0;
    {
        const size_t step_est = m.r0().model->step_bytes(m.decode_limits(cap, est_max_context));
        if (step_est != SIZE_MAX && moe_scratch != SIZE_MAX) {
            const uint64_t target_kv_bytes = uint64_t(cpu_target_context / kPageTokens) * uint64_t(kv_page_bytes);
            const uint64_t state_bytes_total = uint64_t(cap) * uint64_t(seq_slots) * uint64_t(state_bytes);
            int64_t b = engine_budget - used() - int64_t(step_est) - int64_t(ple_iota_extra) - int64_t(moe_scratch) -
                        int64_t(target_kv_bytes) - int64_t(state_bytes_total) - int64_t(kEstSplitGraphReserveBytes);
            if (target_kv_bytes > uint64_t(std::numeric_limits<int64_t>::max()) ||
                state_bytes_total > uint64_t(std::numeric_limits<int64_t>::max()))
                b = -1;
            if (o.cache_bytes > 0)
                b = std::min(b, int64_t(o.cache_bytes));
            if (o.max_pool_bytes > 0)
                b = std::min(b, int64_t(o.max_pool_bytes));
            cpu_cache_bound = std::max<int64_t>(0, b);
        }
    }
    const bool cpu_experts_fit = cpu_max_store_bytes <= uint64_t(cpu_cache_bound);
    // Every rank's banks must have CPU kernels; one unsupported rank disables the CPU path on all ranks
    // (lockstep symmetry), logged per rank below.
    std::string cpu_unsupported;
    for (size_t r = 0; r < m.ranks.size() && cpu_unsupported.empty(); ++r) {
        const ExpertStore& store = *m.ranks[r].store;
        for (int l = 0; l < store.layer_end() && cpu_unsupported.empty(); ++l) {
            if (!store.has_layer(l))
                continue;
            const ExpertStore::LayerBanks& b = store.host_banks(l);
            const auto unsupported = [&](const char* what, QuantType t) {
                const QuantInfo* q = quant_info(t);
                cpu_unsupported = std::format("rank {} layer {} {} type {} has no CPU kernel", r, l, what,
                                              q != nullptr ? std::string(q->name) : std::string("unknown"));
            };
            if (b.gate_up.data != nullptr) {
                if (!kernels::cpu_supports(b.gate_up.type))
                    unsupported("gate_up", b.gate_up.type);
            } else if (!kernels::cpu_supports(b.gate.type)) {
                unsupported("gate", b.gate.type);
            } else if (!kernels::cpu_supports(b.up.type)) {
                unsupported("up", b.up.type);
            }
            if (cpu_unsupported.empty() && !kernels::cpu_supports(b.down.type))
                unsupported("down", b.down.type);
        }
    }
    // Core partition: physical core 0 (the first entry) stays with the engine thread; the
    // remaining physical cores split evenly across ranks, leftovers unassigned. Symmetric lanes only.
    std::vector<std::vector<int>> cpu_lanes;
    cpu_lanes.resize(size_t(tp_size));
    {
        const int phys = int(cpu.physical_core_cpus.size());
        if (phys >= 2) {
            const int per_rank = std::max(1, (phys - 1) / tp_size);
            for (int r = 0; r < tp_size; ++r) {
                const int begin = 1 + r * per_rank;
                if (begin < phys) {
                    const int end = std::min(phys, begin + per_rank);
                    cpu_lanes[size_t(r)].assign(cpu.physical_core_cpus.begin() + begin,
                                                cpu.physical_core_cpus.begin() + end);
                }
            }
        }
    }
    m.cpu_pools.resize(size_t(tp_size));
    std::string cpu_pool_fail;
    if (cpu_has_moe && cpu_unsupported.empty() && (!cpu_experts_fit || cpu_force_pool)) {
        for (size_t r = 0; r < m.ranks.size(); ++r) {
            auto pool = CpuMoePool::create(*m.ranks[r].store, cpu, o.cpu_threads, decode_max_tok, cpu_lanes[r]);
            if (!pool) {
                cpu_pool_fail = std::format("rank {}: {}", r, pool.error().message);
                for (auto& p : m.cpu_pools)
                    p.reset();
                break;
            }
            m.cpu_pools[r].emplace(std::move(pool).value());
        }
        if (!cpu_pool_fail.empty())
            log_warn("engine: CPU MoE offload disabled on all ranks ({})", cpu_pool_fail);
    }
    std::string cpu_pool_off_reason;
    if (!cpu_has_moe)
        cpu_pool_off_reason = "no MoE layers";
    else if (!cpu_unsupported.empty())
        cpu_pool_off_reason = cpu_unsupported;
    else if (!cpu_pool_fail.empty())
        cpu_pool_off_reason = cpu_pool_fail;
    else if (cpu_experts_fit && !cpu_force_pool)
        cpu_pool_off_reason = "experts fit at the target context";

    const Stopwatch warm;
    int64_t graph_reserve = 0;
    {
        const size_t warm_st_chunks = ceil_div(size_t(cap) * state_bytes, unit);
        int warm_prefill = std::min({plan.max_chunk, est_max_context, 1024});
        bool warm_stream = warm_prefill > MoeExecutor::kDefaultStreamCutoff;
        const size_t base_temp_chunks = floor_chunks + warm_st_chunks + warm_kv_chunks;
        const size_t fixed_est = m.r0().model->step_bytes(m.decode_limits(cap, est_max_context)) + ple_iota_extra +
                                 MoeExecutor::scratch_bytes_for(*m.r0().store, decode_max_tok, plan.cache_floor);
        const int64_t avail_warm = std::max<int64_t>(0, engine_budget - used() - int64_t(fixed_est));
        const auto warm_extra_chunks = [&](int t, bool st) -> size_t {
            const size_t mc =
                t > decode_max_tok ? m.r0().model->prefill_chunks_for(m.prefill_limits(t, est_max_context), unit) : 0;
            const size_t ec =
                MoeExecutor::prefill_chunks_for(*m.r0().store, decode_max_tok, t, plan.cache_floor, st, unit);
            return (mc == SIZE_MAX || ec == SIZE_MAX) ? SIZE_MAX : mc + ec;
        };
        size_t extra = warm_extra_chunks(warm_prefill, warm_stream);
        if (extra == SIZE_MAX || (base_temp_chunks + extra) * unit > size_t(avail_warm)) {
            warm_stream = false;
            warm_prefill = std::min(warm_prefill, decode_max_tok);
            extra = 0;
        }
        const size_t temp_chunks = base_temp_chunks + extra;
        for (size_t r = 0; r < m.ranks.size(); ++r) {
            Rank& rk = m.ranks[r];
            AM_TRY(gpu::ChunkPool temp_pool, gpu::ChunkPool::create(rk.device, temp_chunks * unit));
            rk.chunk_pool.emplace(std::move(temp_pool));
            AM_CHECK(
                rk.model->reserve_elastic(*rk.chunk_pool, m.decode_limits(cap, est_max_context),
                                          m.prefill_limits(std::max(warm_prefill, decode_max_tok), est_max_context)));
            AM_TRY(KvPool temp_kv, KvPool::create(*rk.chunk_pool, kvg, est_max_pages, warm_kv_pages));
            rk.kv.emplace(std::move(temp_kv));
            AM_TRY(StateSlots temp_st, StateSlots::create(*rk.chunk_pool, c.state_layout(), cap, cap));
            rk.states.emplace(std::move(temp_st));
            AM_TRY(MoeExecutor temp_moe, MoeExecutor::create(*rk.store, *rk.chunk_pool, decode_max_tok,
                                                             plan.cache_floor, plan.cache_floor, warm_prefill));
            rk.moe.emplace(std::move(temp_moe));
            rk.moe->set_stream_cutoff(o.stream_cutoff.value_or(MoeExecutor::kDefaultStreamCutoff));
            rk.moe->set_routed_use_cpu(false);
            if (m.cpu_pools[r])
                AM_CHECK(rk.moe->attach_cpu_pool(&*m.cpu_pools[r]));
        }
        if (m.tp)
            m.tp->set_rank0_logits(m.r0().model->logits_ptr());
        if (m.tp_b)
            m.tp_b->set_rank0_logits(m.r0().model->logits_ptr());
        AM_CHECK(m.warm_up(est_max_context, warm_prefill, warm_stream));
        std::vector<int64_t> free_with_graphs(devs.size());
        for (size_t r = 0; r < devs.size(); ++r) {
            free_with_graphs[r] = int64_t(gpu::vram_free(devs[r]));
            m.ranks[r].decode_graphs.clear();
            m.ranks[r].decode_split_graphs.clear();
            m.ranks[r].verify_graphs.clear();
            m.ranks[r].verify_split_graphs.clear();
        }
        for (size_t r = 0; r < devs.size(); ++r)
            graph_reserve = std::max<int64_t>(
                graph_reserve, std::max<int64_t>(0, int64_t(gpu::vram_free(devs[r])) - free_with_graphs[r]));
        for (Rank& rk : m.ranks) {
            rk.model->release_elastic();
            rk.moe.reset();
            rk.states.reset();
            rk.kv.reset();
            rk.chunk_pool.reset();
        }
    }
    const double warm_ms = warm.elapsed_ms();

    // 6. Create the single elastic ChunkPool per GPU covering all remaining VRAM in the symmetric budget.
    // Tiered KV adds 20 graph nodes per decode/verify graph beyond the non-tiered warm-up graphs.
    const size_t tier_graph_pad = use_kv_tier ? (64ull << 20) : 0;
    const size_t image_reserve = image_reserve_bytes(cap);
    plan.vision = image_reserve;
    const size_t fixed_reserve =
        ceil_div(moe_scratch + ple_iota_extra + tier_vram_est + tier_graph_pad + image_reserve, unit) * unit;
    const size_t graph_reserve_aligned = ceil_div(size_t(graph_reserve), unit) * unit;
    const int64_t avail_for_pool =
        std::max<int64_t>(0, engine_budget - used() - int64_t(fixed_reserve) - int64_t(graph_reserve_aligned));
    // When the plan can split, the mapped prefill workspace is the shared residual plus two half sets, not one full
    // set; bound the pool by that (the reserve below uses the same split size).
    const int even_chunk = m.prefill_max_tokens % 2 == 0 ? m.prefill_max_tokens : m.prefill_max_tokens - 1;
    const bool can_split = m.r0().model->pipeline_capable(even_chunk, m.pipeline_min_tokens);
    const int bound_chunk = can_split ? even_chunk : m.prefill_max_tokens;
    const size_t max_pf_model_chunks =
        m.prefill_max_tokens > decode_max_tok
            ? m.r0().model->prefill_chunks_for(m.prefill_limits(bound_chunk, est_max_context), unit, can_split)
            : 0;
    const size_t max_pf_moe_chunks =
        MoeExecutor::prefill_chunks_for(*m.r0().store, decode_max_tok, m.prefill_max_tokens, max_cache_req,
                                        m.prefill_max_tokens > MoeExecutor::kDefaultStreamCutoff, unit);
    const size_t max_pf_chunks = (max_pf_model_chunks == SIZE_MAX || max_pf_moe_chunks == SIZE_MAX)
                                     ? 0
                                     : max_pf_model_chunks + max_pf_moe_chunks;
    const size_t max_useful_chunks = ceil_div(size_t(est_max_pages) * kv_page_bytes, unit) +
                                     ceil_div(size_t(cap * seq_slots) * state_bytes, unit) +
                                     MoeExecutor::cache_chunks_for(*m.r0().store, max_cache_req, unit) + max_pf_chunks;
    size_t pool_chunks = std::min(size_t(avail_for_pool) / unit, max_useful_chunks);
    if (o.max_pool_bytes > 0)
        pool_chunks = std::min(pool_chunks, size_t(o.max_pool_bytes / unit));
    const size_t one_state_chunks = ceil_div(size_t(seq_slots) * state_bytes, unit);
    const size_t min_kv_chunks = ceil_div(kv_page_bytes, unit);
    const size_t min_pool_chunks = floor_chunks + one_state_chunks + min_kv_chunks;
    if (pool_chunks < min_pool_chunks)
        return make_error("too little memory for the minimum configuration: the elastic pool needs at least {:.0f} MiB "
                          "(expert cache floor + {} state slots + 1 KV page), but {:.0f} MiB of the {:.0f} MiB budget "
                          "is left after dense weights, step buffers and warm-up; lower --keep-free-vram-mib",
                          mib(int64_t(min_pool_chunks * unit)), seq_slots, mib(int64_t(pool_chunks * unit)),
                          mib(int64_t(plan.budget)));

    for (;;) {
        bool all_ok = true;
        std::string fail_msg;
        for (Rank& rk : m.ranks) {
            auto res = gpu::ChunkPool::create(rk.device, pool_chunks * unit);
            if (!res) {
                all_ok = false;
                fail_msg = res.error().message;
                break;
            }
            rk.chunk_pool.emplace(std::move(res).value());
        }
        if (all_ok) {
            const int64_t rem = engine_budget - used();
            if (rem >= int64_t(fixed_reserve + graph_reserve_aligned) || pool_chunks <= min_pool_chunks)
                break;
            const size_t over = ceil_div(size_t(int64_t(fixed_reserve + graph_reserve_aligned) - rem), unit);
            for (Rank& rk : m.ranks)
                rk.chunk_pool.reset();
            pool_chunks = pool_chunks > min_pool_chunks + over ? pool_chunks - over : min_pool_chunks;
            continue;
        }
        for (Rank& rk : m.ranks)
            rk.chunk_pool.reset();
        if (pool_chunks <= min_pool_chunks)
            return make_error("too little memory for the minimum configuration: elastic pool allocation ({:.0f} MiB) "
                              "failed: {}; lower --keep-free-vram-mib",
                              mib(int64_t(pool_chunks * unit)), fail_msg);
        const size_t step = std::max<size_t>(1, std::min<size_t>(16, pool_chunks - min_pool_chunks));
        pool_chunks -= step;
    }
    plan.elastic_pool = m.r0().chunk_pool->total_chunks() * m.r0().chunk_pool->chunk_bytes();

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
                              "VRAM pool alongside the {:.2f} GiB expert cache floor and {} state slots (max fitting "
                              "context: {} tokens); lower --max-context or --keep-free-vram-mib",
                              o.max_context, req_pages, gib(int64_t(req_kv_chunks * unit)),
                              gib(int64_t(plan.elastic_pool)), gib(int64_t(floor_chunks * unit)), seq_slots,
                              max_kv_pages_by_vram * kPageTokens);
        max_pages = req_pages;
    } else {
        if (max_kv_pages_by_vram < 1)
            return make_error("too little memory for the minimum configuration: no KV page fits in the {:.2f} GiB "
                              "elastic pool alongside the expert cache floor; lower --keep-free-vram-mib",
                              gib(int64_t(plan.elastic_pool)));
        max_pages = max_kv_pages_by_vram;
        if (use_kv_tier) {
            const uint64_t kv_ram_cap =
                (o.kv_ram_offload == KvRamOffload::Auto && ram_for_kv_and_prefix > auto_ram_headroom)
                    ? (ram_for_kv_and_prefix - auto_ram_headroom)
                    : ram_for_kv_and_prefix;
            const int max_kv_pages_by_ram = int(std::min<uint64_t>(
                kv_ram_cap / (uint64_t(host_kv_page_bytes) * uint64_t(tp_size)), uint64_t(model_max_pages)));
            max_pages = std::min(max_pages, max_kv_pages_by_ram);
            if (max_pages < 1)
                return make_error("too little RAM for --kv-ram-offload: available RAM after pinning experts ({:.2f} "
                                  "GiB) cannot hold 1 KV page; lower --keep-free-ram-mib or pass --kv-ram-offload off",
                                  gib(int64_t(ram_for_kv_and_prefix)));
        }
    }
    if (use_kv_tier && o.max_context > 0) {
        const uint64_t need_ram = uint64_t(max_pages) * uint64_t(host_kv_page_bytes) * uint64_t(tp_size);
        if (need_ram > ram_for_kv_and_prefix)
            return make_error("--max-context {} with --kv-ram-offload needs {:.2f} GiB of pinned RAM, but only {:.2f} "
                              "GiB is available after experts; lower --max-context or --keep-free-ram-mib",
                              o.max_context, gib(int64_t(need_ram)), gib(int64_t(ram_for_kv_and_prefix)));
    }
    plan.max_context = max_pages * kPageTokens;
    m.prefill_max_tokens = std::min(plan.max_chunk, plan.max_context);
    m.initial_kv_pages = std::min(m.kv_step_pages, max_pages);
    plan.initial_kv_tokens = m.initial_kv_pages * kPageTokens;

    // 8. Reserve fixed decode + elastic prefill buffers on the permanent ChunkPool, plus elastic KvPool, StateSlots,
    // and MoeExecutor on every rank.
    const int max_slots =
        o.prefix_cache ? std::max(cap * seq_slots, int(std::min<size_t>(pool_chunks * unit / state_bytes, 1 << 20)))
                       : cap;
    for (Rank& rk : m.ranks) {
        AM_CHECK(rk.model->reserve_elastic(
            *rk.chunk_pool, m.decode_limits(cap, plan.max_context),
            m.prefill_limits(std::max(m.prefill_max_tokens, decode_max_tok), plan.max_context)));
        if (use_kv_tier) {
            AM_TRY(KvPool kv,
                   KvPool::create_tiered(*rk.chunk_pool, kvg, max_pages, m.initial_kv_pages, kKvTierCacheBlocks));
            plan.ram_pinned += kv.tier_host_bytes();
            rk.kv.emplace(std::move(kv));
        } else {
            AM_TRY(KvPool kv, KvPool::create(*rk.chunk_pool, kvg, max_pages, m.initial_kv_pages));
            rk.kv.emplace(std::move(kv));
        }
        AM_TRY(StateSlots states, StateSlots::create(*rk.chunk_pool, c.state_layout(), max_slots, /*initial_slots=*/1));
        rk.states.emplace(std::move(states));
    }
    if (m.tp)
        m.tp->set_rank0_logits(m.r0().model->logits_ptr());
    if (m.tp_b)
        m.tp_b->set_rank0_logits(m.r0().model->logits_ptr());
    if (o.prefix_cache) {
        AM_TRY(const uint64_t available, available_ram_bytes());
        plan.ram_tier = std::min(plan.ram_budget > plan.ram_pinned ? plan.ram_budget - plan.ram_pinned : 0, available);
        const size_t page_bytes = use_kv_tier ? (idx_kv_page_bytes + host_kv_page_bytes) : full_kv_page_bytes;
        const size_t block = std::max<size_t>(1, ceil_div(m.r0().states->bytes_per_slot(), page_bytes)) * page_bytes;
        const uint64_t per_rank_ram = plan.ram_tier / uint64_t(tp_size);
        for (Rank& rk : m.ranks) {
            rk.host_tier.emplace(per_rank_ram, block);
            rk.kv->attach_host(*rk.host_tier);
            rk.states->attach_host(*rk.host_tier);
        }
        m.cache.emplace(kPageTokens, o.older_snapshot_spacing);
    }

    const size_t free_for_cache = m.r0().chunk_pool->free_chunks();
    if (MoeExecutor::cache_chunks_for(*m.r0().store, plan.cache_floor, unit) > free_for_cache)
        return make_error("too little memory for the minimum configuration: expert cache floor ({:.2f} GiB) does not "
                          "fit in the {:.2f} GiB left in the elastic pool after initial KV and 1 state slot; lower "
                          "--keep-free-vram-mib",
                          gib(int64_t(floor_chunks * unit)), gib(int64_t(free_for_cache * unit)));

    size_t init_cache_lo = plan.cache_floor;
    size_t init_cache_hi = std::max(init_cache_lo, plan.elastic_pool * 2) + 1;
    while (init_cache_hi - init_cache_lo > 1) {
        const size_t mid = init_cache_lo + (init_cache_hi - init_cache_lo) / 2;
        (MoeExecutor::cache_chunks_for(*m.r0().store, mid, unit) <= free_for_cache ? init_cache_lo : init_cache_hi) =
            mid;
    }
    if (o.cache_bytes > 0) {
        if (MoeExecutor::cache_chunks_for(*m.r0().store, o.cache_bytes, unit) > free_for_cache)
            return make_error("--debug cache-mib {}: the expert cache must be between its floor {:.0f} MiB and the "
                              "{:.0f} MiB that fit the elastic pool",
                              o.cache_bytes >> 20, mib(int64_t(plan.cache_floor)), mib(int64_t(init_cache_lo)));
        init_cache_lo = o.cache_bytes;
    }
    for (size_t r = 0; r < m.ranks.size(); ++r) {
        Rank& rk = m.ranks[r];
        AM_TRY(MoeExecutor moe, MoeExecutor::create(*rk.store, *rk.chunk_pool, decode_max_tok, max_cache_req,
                                                    init_cache_lo, m.prefill_max_tokens));
        rk.moe.emplace(std::move(moe));
        if (m.cpu_pools[r])
            AM_CHECK(rk.moe->attach_cpu_pool(&*m.cpu_pools[r]));
    }
    if (m.use_dflash) {
        // The draft's selector reads the target's fixed logits buffer and TP gather, so the head is bound once the
        // permanent model is reserved and the communicator has rank 0's logits address.
        ModelRuntime head_rt = m.runtime(0);
        Qwen4* peer = m.ranks.size() > 1 ? &*m.ranks[1].model : nullptr;
        ModelRuntime peer_rt = m.ranks.size() > 1 ? m.runtime(1) : ModelRuntime{};
        cudaStream_t peer_stream = m.ranks.size() > 1 ? m.ranks[1].stream->get() : nullptr;
        AM_TRY(DflashHead head, DflashHead::create(*m.ranks[0].model, head_rt, m.dflash_config.block_size, m.n_vocab,
                                                   peer, peer_rt, peer_stream, m.device));
        m.dflash->set_head(std::move(head));
    }

    // One line per rank: store, cache bound at the target context, residency, pool and why, cores.
    for (size_t r = 0; r < m.ranks.size(); ++r) {
        const Rank& rk = m.ranks[r];
        const double residency =
            rk.store->bytes() > 0 ? double(rk.moe->cache_bytes()) / double(rk.store->bytes()) : 1.0;
        std::string pool_state;
        if (m.cpu_pools[r]) {
            pool_state = std::format("on ({} workers{})", m.cpu_pools[r]->n_threads(),
                                     cpu_force_pool && cpu_experts_fit ? ", --debug" : ", store > cache bound");
        } else {
            pool_state = std::format("off ({})", cpu_pool_off_reason);
        }
        log_info("cpu offload rank {}/{}: {:.2f} GiB store, {:.2f} GiB cache bound at {} tokens, {:.0f}% residency, "
                 "pool {}",
                 r, m.ranks.size(), gib(int64_t(rk.store->bytes())), gib(cpu_cache_bound), cpu_target_context,
                 residency * 100.0, pool_state);
    }

    // Startup HostProfile probe and initial TunedParams derivation (ARCHITECTURE.md section 6).
    // The probe runs on rank 0's pool only (host symmetric), so cpu_workers/cpu_us reflect the
    // per-rank worker count; the derived share is then applied to every rank below.
    const bool run_probe = m.has_cpu_pools() && o.autotune && o.dump_dir.empty();
    TunedParams tp_params{
        .cpu_workers = m.has_cpu_pools() ? m.cpu_pools[0]->n_threads() : 0,
        .decode_share = std::nullopt,
        .routed_share = 0.35f,
        .stream_cutoff = MoeExecutor::kDefaultStreamCutoff,
    };
    const double init_residency =
        m.r0().store->bytes() > 0 ? double(m.r0().moe->cache_bytes()) / double(m.r0().store->bytes()) : 1.0;
    if (run_probe) {
        if (auto prof = probe_host(*m.r0().store, *m.cpu_pools[0], m.device, cpu, o.probe_min_h2d_s)) {
            const HostProfile& hp = prof.value();
            m.host_profile.emplace(hp);
            tp_params = derive_initial_params(hp, init_residency, c.n_expert, c.n_expert_used);
            log_info("host profile: PCIe {}.0 x{}, H2D {:.1f} GB/s ({:.0f} us/exp); CPU {} {} workers, {:.1f} GB/s "
                     "({:.0f} us/exp, +{:.1f} us/tok); concurrent H2D {:.1f} + CPU {:.1f} GB/s",
                     hp.pcie.gen, hp.pcie.width, hp.h2d_gb_s, hp.fetch_us, cpu_isa_name(hp.cpu_isa), hp.cpu_workers,
                     hp.cpu_gb_s, hp.cpu_us, hp.cpu_token_us, hp.concurrent_h2d_gb_s, hp.concurrent_cpu_gb_s);
        } else {
            log_warn("autotune: host probe skipped ({})", prof.error().message);
        }
    }

    // Apply each knob: explicit --debug override locks that knob; otherwise autotune owns it.
    if (o.decode_fetch_share.has_value()) {
        m.tune_decode.store(false, std::memory_order_release);
        m.decode_share_cfg.store(*o.decode_fetch_share, std::memory_order_release);
        if (m.has_cpu_pools() && *o.decode_fetch_share >= 0.0f) {
            for (Rank& rk : m.ranks) {
                gpu::set_device(rk.device);
                rk.moe->set_decode_fetch_share(*o.decode_fetch_share, rk.stream->get());
            }
            m.applied_decode_share = *o.decode_fetch_share;
        }
    } else if (run_probe && m.host_profile) {
        m.decode_seed_index = ShareTuner::snap(tp_params.decode_share);
        m.tune_decode.store(true, std::memory_order_release);
        if (tp_params.decode_share) {
            for (Rank& rk : m.ranks) {
                gpu::set_device(rk.device);
                rk.moe->set_decode_fetch_share(*tp_params.decode_share, rk.stream->get());
            }
            m.applied_decode_share = *tp_params.decode_share;
        }
    }

    if (o.routed_fetch_share.has_value()) {
        m.tune_routed = false;
        m.routed_use_cpu = m.has_cpu_pools() && *o.routed_fetch_share >= 0.0f && o.dump_dir.empty();
        for (Rank& rk : m.ranks)
            rk.moe->set_routed_use_cpu(m.routed_use_cpu);
        if (m.has_cpu_pools() && *o.routed_fetch_share >= 0.0f) {
            for (Rank& rk : m.ranks) {
                gpu::set_device(rk.device);
                rk.moe->set_routed_fetch_share(*o.routed_fetch_share, rk.stream->get());
            }
        }
    } else if (run_probe && m.host_profile) {
        m.tune_routed = true;
        m.routed_use_cpu = tp_params.routed_share.has_value();
        for (Rank& rk : m.ranks)
            rk.moe->set_routed_use_cpu(m.routed_use_cpu);
        if (tp_params.routed_share) {
            for (Rank& rk : m.ranks) {
                gpu::set_device(rk.device);
                rk.moe->set_routed_fetch_share(*tp_params.routed_share, rk.stream->get());
            }
        }
    } else {
        m.routed_use_cpu = false;
        for (Rank& rk : m.ranks)
            rk.moe->set_routed_use_cpu(false);
    }

    const int init_cutoff = o.stream_cutoff.value_or(tp_params.stream_cutoff);
    for (Rank& rk : m.ranks)
        rk.moe->set_stream_cutoff(init_cutoff);
    if (!o.stream_cutoff.has_value() && o.autotune && o.dump_dir.empty() &&
        (tp_size > 1 || (run_probe && m.host_profile))) {
        m.tune_cutoff = true;
        m.cutoff_tuner.emplace(init_cutoff, 512, 4096);
    }
    m.last_tuned_cache_bytes = m.r0().moe->cache_bytes();
    m.sync_all_streams();

    log_info(
        "autotune: decode {}, routed prefill {}, cutoff {} tokens ({}), cache residency {:.0f}%",
        o.decode_fetch_share
            ? (*o.decode_fetch_share < 0.0f ? std::string("plain (--debug)")
                                            : std::format("split {:.2f} (--debug)", *o.decode_fetch_share))
            : (m.tune_decode.load()
                   ? (tp_params.decode_share ? std::format("split {:.2f} (online)", *tp_params.decode_share)
                                             : std::string("plain (online)"))
                   : (m.has_cpu_pools() ? std::string("plain (autotune off)") : std::string("plain (no CPU pool)"))),
        o.routed_fetch_share
            ? (*o.routed_fetch_share < 0.0f ? std::string("GPU-only (--debug)")
                                            : std::format("hybrid {:.2f} (--debug)", *o.routed_fetch_share))
            : (!run_probe || !m.host_profile
                   ? (m.has_cpu_pools() ? std::string("GPU-only (autotune off)")
                                        : std::string("GPU-only (no CPU pool)"))
                   : (m.routed_use_cpu ? std::format("hybrid {:.2f} (probe)", *tp_params.routed_share)
                                       : std::string("GPU-only (high residency)"))),
        init_cutoff, o.stream_cutoff ? "--debug" : (m.tune_cutoff ? "online" : "default"), init_residency * 100.0);

    // 9. Capture final decode graphs once over the permanent fixed decode + VirtualBuffer addresses.
    const Stopwatch capture;
    if (m.use_graphs)
        AM_CHECK(m.capture_decode_graphs(plan.max_context));
    const double capture_ms = capture.elapsed_ms();

    // 10. Finalize and log the memory plan (per GPU when TP=2).
    plan.kv = m.r0().kv->mapped_bytes();
    plan.states = m.r0().states->mapped_bytes();
    const size_t p2p_bytes = (m.tp ? m.tp->device_bytes() : 0) + (m.tp_b ? m.tp_b->device_bytes() : 0);
    plan.workspace = m.r0().model->fixed_step_bytes() + m.r0().moe->scratch_bytes() + m.sampler_dev->bytes() +
                     p2p_bytes + verify_scratch_bytes + m.r0().kv->tier_vram_bytes();
    plan.cache = m.r0().moe->cache_bytes();
    plan.cache_mapped = m.r0().moe->mapped_cache_bytes();
    const int64_t used_final = used();
    plan.unaccounted =
        used_final - int64_t(plan.dense + plan.dflash + plan.elastic_pool + plan.workspace + plan.graphs);
    plan.left = engine_budget - used_final;
    m.record_snapshot();

    log_info("engine: {} GPU{}, {} sequences{}, context {} ({}), prefill chunk {} solo / {} concurrent", tp_size,
             tp_size == 1 ? "" : "s", cap,
             cap == o.max_seqs ? std::string() : std::format(" (lowered from {})", o.max_seqs), plan.max_context,
             o.max_context > 0 ? "from --max-context" : "auto", m.prefill_max_tokens, m.concurrent_max_chunk);
    if (m.use_graphs)
        log_info("engine: decode graphs 1..{} sequences x {} bucket{}, {:.0f} ms capture, {}; prefill eager", cap,
                 m.graph_buckets.size(), m.graph_buckets.size() == 1 ? "" : "s", capture_ms,
                 m.has_cpu_pools() ? "plain + CPU-split" : "plain");
    else
        log_info("engine: decode eager ({})", o.decode_graphs ? "dump syncs in-step" : "--debug graphs=off");
    log_info("memory plan: context {:.2f} GiB, dense {:.2f} GiB/GPU, dflash {:.2f} GiB (rank 0), workspace {:.0f} "
             "MiB, graphs {:.0f} MiB",
             gib(int64_t(plan.context)), gib(int64_t(plan.dense)), gib(int64_t(plan.dflash)),
             mib(int64_t(plan.workspace)), mib(int64_t(plan.graphs)));
    if (plan.vision > 0)
        log_info("memory plan: vision headroom {:.0f} MiB for image embedding buffers", mib(int64_t(plan.vision)));
    log_info("memory plan: elastic pool {:.2f} GiB/GPU ({} x {} MiB, sized after {:.0f} ms warm-up): KV {:.2f} GiB "
             "mapped ({}/{} tokens), states {:.2f} GiB ({} slots), expert cache {:.2f} GiB logical / {:.2f} GiB "
             "mapped ({}, floor {:.2f} GiB), {} chunks free",
             gib(int64_t(plan.elastic_pool)), m.r0().chunk_pool->total_chunks(), unit >> 20, warm_ms,
             gib(int64_t(plan.kv)), plan.initial_kv_tokens, plan.max_context, gib(int64_t(plan.states)), max_slots,
             gib(int64_t(plan.cache)), gib(int64_t(plan.cache_mapped)),
             o.cache_bytes > 0 ? "capped by --debug cache-mib" : "all remaining chunks", gib(int64_t(plan.cache_floor)),
             m.r0().chunk_pool->free_chunks());
    log_info("memory plan: unaccounted {:.0f} MiB, {:.0f} MiB free", mib(plan.unaccounted), mib(plan.left));
    if (m.cache) {
        log_info("prefix cache: snapshot per request at turn edge (>= {} tokens), {:.1f} MiB/GPU; older snapshots in "
                 "RAM, >= {} tokens apart",
                 PrefixCache::kTurnEdgeMargin, mib(int64_t(m.r0().states->bytes_per_slot())), o.older_snapshot_spacing);
        log_info("prefix cache: RAM tier {:.2f} GiB of {:.2f} GiB budget, {:.1f} MiB blocks pinned on first use",
                 gib(int64_t(plan.ram_tier)), gib(int64_t(plan.ram_budget)),
                 mib(int64_t(m.r0().host_tier->block_bytes())));
    } else {
        log_info("prefix cache: off (--debug prefix-cache=off)");
    }
    if (m.verify_max_w > 1) {
        log_info("speculative decoding: MTP {}, n-gram {}, dflash {}, W={}, scratch {:.0f} MiB/GPU",
                 m.use_mtp ? std::format("on (k={})", m.mtp_k) : std::string("off"),
                 m.use_ngram ? std::format("on (k={})", m.ngram_k) : std::string("off"),
                 m.use_dflash ? std::format("on (k={}, p_min={:.2f}, rank 0)", m.dflash_k, m.dflash_p_min)
                              : std::string("off"),
                 m.verify_max_w, mib(int64_t(verify_scratch_bytes)));
    } else {
        log_info("speculative decoding: off (--spec not set)");
    }
    if (use_kv_tier) {
        log_info(
            "KV RAM tier: on ({}), {:.2f} GiB pinned host K/V/GPU, {:.0f} MiB VRAM cache ({} blocks x {} tok/layer)",
            o.kv_ram_offload == KvRamOffload::On ? "--kv-ram-offload on" : "auto",
            gib(int64_t(m.r0().kv->tier_host_bytes())), mib(int64_t(m.r0().kv->tier_vram_bytes())), kKvTierCacheBlocks,
            c.index_compress_ratio);
    } else {
        log_info("KV RAM tier: off ({})", o.kv_ram_offload == KvRamOffload::Off ? "--kv-ram-offload off" : "auto");
    }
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

bool Engine::has_vision() const {
    return impl_->r0().model && impl_->r0().model->has_vision();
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
    if (request.next_pos < -1)
        return reject(std::format("next_pos is {}, must be -1 or non-negative", request.next_pos));
    if (!request.prompt_positions.empty()) {
        if (request.prompt_positions.size() != request.prompt.size())
            return reject(std::format("{} prompt positions for {} prompt cells", request.prompt_positions.size(),
                                      request.prompt.size()));
        for (size_t i = 0; i < request.prompt_positions.size(); ++i)
            for (int32_t v : request.prompt_positions[i])
                if (v < 0)
                    return reject(std::format("prompt position {} at cell {} is negative", v, i));
        // The table's last temporal position is the last cell's; the first generated token follows it.
        if (request.next_pos < 0)
            request.next_pos = int64_t(request.prompt_positions.back()[0]) + 1;
    } else if (request.next_pos < 0) {
        request.next_pos = int64_t(request.prompt.size());
    }
    if (request.next_pos > std::numeric_limits<int32_t>::max())
        return reject(std::format("next_pos is {}, beyond the int32 positions", request.next_pos));
    if (request.images.size() != request.image_spans.size())
        return reject(std::format("{} images but {} image spans", request.images.size(), request.image_spans.size()));
    if (!request.images.empty()) {
        if (!m.r0().model->has_vision())
            return reject("the model does not support image input");
        if (request.prompt_positions.empty())
            return reject("an image request needs a prompt position table");
        for (size_t i = 0; i < request.images.size(); ++i) {
            const ImageSpan& span = request.image_spans[i];
            const int tokens = request.images[i].image_tokens();
            if (tokens <= 0)
                return reject(std::format("image {} has an empty {}x{} token grid", i, request.images[i].grid.nx,
                                          request.images[i].grid.ny));
            if (span.n_tokens != tokens)
                return reject(std::format("image {} span has {} rows, the {}x{} grid has {}", i, span.n_tokens,
                                          request.images[i].grid.nx, request.images[i].grid.ny, tokens));
            if (span.first_token < 0 || size_t(span.first_token) + size_t(span.n_tokens) > request.prompt.size())
                return reject(std::format("image {} span [{}, {}) is outside the {}-token prompt", i, span.first_token,
                                          span.first_token + span.n_tokens, request.prompt.size()));
            if (i > 0 &&
                request.image_spans[i - 1].first_token + request.image_spans[i - 1].n_tokens > span.first_token)
                return reject(std::format("image spans {} and {} overlap", i - 1, i));
        }
    }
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
            // Prefix-cache v1: the key is token ids only, so two images of the same size would collide.
            // Image-like requests skip matching (and finish() skips the tip insertion), leaving cached_tokens 0.
            PrefixCache::Match hit = m.cache && cand.request.prompt_positions.empty()
                                         ? m.cache->match(cand.request.prompt)
                                         : PrefixCache::Match{};
            // A hit's pages in RAM come back into VRAM pages.
            int pages = pages_for(int64_t(cand.request.prompt.size())) - int(hit.pages.size());
            for (const Sequence& s : m.running)
                if (!s.done)
                    pages += std::max(0, pages_for(s.n_prompt) - int(s.pages.size()));
            if (!m.make_room(pages, 1)) {
                if (m.cache)
                    m.cache->release(hit.lock);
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
            EncodedImages images;
            if (Status st = m.encode_images(cand.request, images); !st) {
                if (m.cache)
                    m.cache->release(hit.lock);
                cand.channel->finish({.reason = FinishReason::Error,
                                      .error = st.error().message,
                                      .prompt_tokens = int(cand.request.prompt.size()),
                                      .completion_tokens = 0});
                continue;
            }
            m.admit(std::move(cand), std::move(hit), std::move(images));
        }

        for (Sequence& s : m.running)
            if (s.channel->cancelled())
                m.finish(s, FinishReason::Cancelled);
        std::erase_if(m.running, [](const Sequence& s) { return s.done; });
        m.step();
    }
    const uint64_t rounds = m.spec_rounds + m.spec_plain;
    if (rounds > 0) {
        const double accepted_pct = m.spec_drafted > 0 ? 100.0 * double(m.spec_accepted) / double(m.spec_drafted) : 0.0;
        log_info("speculative decoding: {} rounds ({} plain), {} drafts, {} accepted ({:.1f}% of drafts, {:.2f} "
                 "tokens/round)",
                 rounds, m.spec_plain, m.spec_drafted, m.spec_accepted, accepted_pct,
                 double(rounds + m.spec_accepted) / double(rounds));
    }
    if (m.spec_gated > 0)
        log_info("speculative decoding: {} drafts dropped below --spec-mtp-p-min {:.2f}", m.spec_gated, m.mtp_p_min);
    if (m.spec_dflash_rounds > 0)
        log_info("dflash: {} rounds, {} proposals dropped below --spec-dflash-p-min {:.2f}", m.spec_dflash_rounds,
                 m.spec_dflash_gated, m.dflash_p_min);
    m.finish_all("engine stopped");
}

} // namespace am
