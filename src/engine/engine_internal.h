#pragma once

#include "base/log.h"
#include "base/time.h"
#include "engine/engine.h"
#include "engine/prefix_cache.h"
#include "engine/spec.h"
#include "gpu/device.h"
#include "gpu/doorbell.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"
#include "model/model.h"
#include "runtime/cpu_moe.h"
#include "runtime/host_tier.h"
#include "runtime/kv_pool.h"
#include "runtime/moe.h"
#include "runtime/p2p.h"
#include "runtime/row_store.h"
#include "runtime/state_slots.h"
#include "runtime/tuner.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <format>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace am {

namespace engine_detail {

// A multiple of the indexer's compress ratio, and the x64 boundary GDN snapshots use (ARCHITECTURE.md 4).
inline constexpr int kPageTokens = 64;
// Short decode graph bucket: avoids paying 500k+ indexer early-exit block-launch overhead at shallow depths.
inline constexpr int kShortGraphContext = 65536;
inline constexpr size_t kAlign = 256;
// Watchdog timeout for async PLE I/O doorbell waits (ARCHITECTURE.md 9).
inline constexpr std::chrono::milliseconds kPleWatchdogTimeout = std::chrono::seconds(10);
inline constexpr int kMaxNgramDraft = 16; // hard cap for --spec-ngram-n-max (DraftPolicy::kMaxWidth)
// The two-chunk prefill pipeline stops losing to the eager path at this chunk length. Measured on the reference
// machine at 1k/2k/4k; below it the fill/drain layer outweighs the hidden all-reduce.
inline constexpr int kPrefillPipelineMinTokens = 1024;
// Conservative per-rank estimate of one CPU-split decode/verify graph set, subtracted in the CPU-pool fit
// bound. Split graphs are captured during warm-up, before the measured graph reserve exists; the
// measured plain set on the reference config is ~262 MiB, so 512 MiB over-estimates and errs toward creating
// a pool (the cost of a needless pool is sleeping threads; the cost of a missing one is a GPU-only engine).
inline constexpr size_t kEstSplitGraphReserveBytes = size_t(512) << 20;
// Per-request speed reports: decode every 5 s, prefill at every chunk boundary.
inline constexpr int64_t kDecodeReportNs = 5'000'000'000;
// UTF-8 plus-minus, so the source stays ASCII.
inline constexpr const char* kPlusMinus = "\xC2\xB1";

inline double gib(int64_t bytes) {
    return double(bytes) / double(1ll << 30);
}

inline double mib(int64_t bytes) {
    return double(bytes) / double(1ll << 20);
}

inline size_t align_up(size_t n) {
    return (n + kAlign - 1) / kAlign * kAlign;
}

inline size_t ceil_div(size_t a, size_t b) {
    return a == 0 ? 0 : (a - 1) / b + 1;
}

inline int pages_for(int64_t tokens) {
    return int((tokens + kPageTokens - 1) / kPageTokens);
}

inline size_t state_layout_bytes(const StateLayout& layout) {
    size_t elems = 0;
    for (const StateRegionSpec& r : layout.regions)
        elems += size_t(r.n_layers) * size_t(r.elems_per_layer);
    return elems * sizeof(float);
}

// Inputs for deciding whether to place QSA K/V pages in pinned host RAM with a fixed VRAM block cache.
struct KvTierDecisionInput {
    KvRamOffload mode = KvRamOffload::Auto;
    bool has_indexer = false;
    bool auto_max_context = false;    // true when --max-context was not set explicitly
    int64_t vram_after_dense = 0;     // per-rank VRAM left after dense weights and fixed startup buffers
    uint64_t full_expert_bytes = 0;   // per-rank bytes to keep all experts (or capped cache) in VRAM; 0 for dense
    uint64_t fixed_vram_reserve = 0;  // per-rank non-KV/non-expert overhead (states + workspace + graphs)
    uint64_t full_kv_bytes = 0;       // per-rank full VRAM KV bytes for the advertised est_max_context
    uint64_t tier_kv_vram_bytes = 0;  // per-rank VRAM bytes with KV tier (idx pages + fixed tier cache slab)
    uint64_t tier_host_ram_bytes = 0; // total pinned host RAM for KV across all ranks at est_max_context
    uint64_t min_kv_ram_to_beat_vram = 0; // in auto max_context, host KV RAM needed to exceed VRAM-only max_context
    uint64_t avail_ram_bytes = 0;         // available host RAM after experts (or before experts if VRAM-resident)
    uint64_t auto_ram_headroom = 4ull << 30;
};

// In auto mode, keep KV in VRAM only when full model (all experts + full KV at est_max_context) fits in VRAM,
// or when tiering would not save VRAM, or when host RAM lacks headroom for the pinned KV buffer.
inline bool should_enable_kv_tier(const KvTierDecisionInput& in) {
    if (in.mode == KvRamOffload::On)
        return true;
    if (in.mode == KvRamOffload::Off || !in.has_indexer)
        return false;
    if (in.full_kv_bytes <= in.tier_kv_vram_bytes)
        return false;
    bool fits_full_in_vram = false;
    if (in.vram_after_dense >= 0) {
        const uint64_t avail = uint64_t(in.vram_after_dense);
        if (in.fixed_vram_reserve <= avail && in.full_expert_bytes <= avail - in.fixed_vram_reserve &&
            in.full_kv_bytes <= avail - in.fixed_vram_reserve - in.full_expert_bytes) {
            fits_full_in_vram = true;
        }
    }
    if (fits_full_in_vram)
        return false;
    if (in.avail_ram_bytes < in.auto_ram_headroom)
        return false;
    const uint64_t ram_for_kv = in.avail_ram_bytes - in.auto_ram_headroom;
    if (ram_for_kv >= in.tier_host_ram_bytes)
        return true;
    return in.auto_max_context && in.min_kv_ram_to_beat_vram > 0 && ram_for_kv > in.min_kv_ram_to_beat_vram;
}

// Inputs for deciding whether all routed experts can live permanently in VRAM (0 GiB pinned host RAM).
struct ExpertPlacementInput {
    bool has_moe = false;
    bool force_host_store = false;         // explicit CPU offload debug flags or cache/pool caps
    int64_t vram_after_dense = 0;          // per-rank VRAM left after dense weights and fixed startup buffers
    uint64_t full_expert_bytes = 0;        // per-rank VRAM bytes for 100% expert residency
    uint64_t fixed_vram_reserve = 0;       // per-rank states + workspace + graphs
    uint64_t min_prefill_vram = 0;         // per-rank workspace for a minimal routed prefill chunk
    uint64_t kv_vram_at_max = 0;           // per-rank KV VRAM at est_max_context (full KV or tiered idx + slab)
    uint64_t min_kv_vram = 0;              // per-rank minimal KV VRAM (1 page, plus tier slab if tiered)
    uint64_t total_expert_ram = 0;         // total pinned host RAM for ExpertStore across all ranks
    uint64_t avail_ram_before_experts = 0; // min(ram_budget, available_ram_bytes())
};

// Keep experts VRAM-only (0 pinned host RAM, non-evictable) when:
// 1. 100% of experts + max-context KV + min prefill fits in VRAM (saves tens of GiB of RAM for free), OR
// 2. Host RAM cannot pin ExpertStore, but 100% of experts + minimal KV + min prefill fits in VRAM (so auto
//    max_context shrinks gracefully instead of failing startup).
inline bool should_use_vram_resident_experts(const ExpertPlacementInput& in) {
    if (!in.has_moe || in.force_host_store || in.full_expert_bytes == 0 || in.vram_after_dense < 0)
        return false;
    const uint64_t avail = uint64_t(in.vram_after_dense);
    const auto fits = [&](uint64_t kv_bytes) {
        if (in.fixed_vram_reserve > avail)
            return false;
        const uint64_t rem1 = avail - in.fixed_vram_reserve;
        if (in.full_expert_bytes > rem1)
            return false;
        const uint64_t rem2 = rem1 - in.full_expert_bytes;
        if (in.min_prefill_vram > rem2)
            return false;
        return kv_bytes <= rem2 - in.min_prefill_vram;
    };
    if (fits(in.kv_vram_at_max))
        return true;
    const bool fits_ram = in.avail_ram_before_experts >= in.total_expert_ram;
    return !fits_ram && fits(in.min_kv_vram);
}

// Proposal candidate rows carried from the draft step into the verify kernel (both device and pinned upload staging).
inline size_t spec_candidate_bytes(int verify_max_w) {
    if (verify_max_w <= 1)
        return 0;
    const size_t n = size_t(verify_max_w - 1) * size_t(kernels::kDraftCandidates);
    return align_up(n * sizeof(int32_t)) + align_up(n * sizeof(float));
}

// The sampler's device buffers for up to n_seqs sequences and verify width verify_max_w:
// params, optional spec meta (drafts, slot, n_accepted, proposal candidates), then the sampler workspace.
inline size_t sampler_bytes(int n_seqs, int verify_max_w, int64_t n_vocab) {
    const size_t ws =
        std::max(kernels::sample_workspace_bytes(n_seqs, n_vocab),
                 verify_max_w > 1 ? kernels::speculative_accept_workspace_bytes(1, verify_max_w, n_vocab) : size_t(0));
    const size_t spec_meta = verify_max_w > 1 ? align_up(size_t(verify_max_w) * sizeof(int32_t)) +
                                                    2 * align_up(sizeof(int32_t)) + spec_candidate_bytes(verify_max_w)
                                              : 0;
    return align_up(size_t(n_seqs) * sizeof(kernels::SamplingParams)) + spec_meta + align_up(ws);
}

// A draft round's candidate distribution, in the shape the verify path stages: [n_tokens, n_cand] host rows.
struct ProposalCandidates {
    int n_tokens = 0;
    const int32_t* cand_ids = nullptr;
    const float* cand_q = nullptr;
    int n_cand = 0;
};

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

inline std::string speed_text(const SpeedMeter& meter) {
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
    int64_t gen_pos0 = 0;                                 // position of the first generated token
    int64_t next_pos = 0;                                 // position of tokens[n_done]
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

inline void log_prefill(const Sequence& s) {
    log_info("req {}: prefill {} ({}/{} tokens, {} cached, {:.1f} s)", s.id, speed_text(s.prefill_speed),
             s.n_done - s.cached_tokens, s.n_prompt - s.cached_tokens, s.cached_tokens, s.prefill_speed.ms / 1000.0);
}

// The draft chain's acceptance per draft position, "68%/31%/12%" down to its deepest accepted one. Empty when the
// request never drafted, so the n-gram-only and spec-off runs are unchanged.
inline std::string spec_accept_text(const Sequence& s) {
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
inline void note_decode(Sequence& s, int tokens, double elapsed_ms) {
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

inline void log_decode_final(const Sequence& s, const char* state) {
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

// Concrete drafter instances (MtpDraft, DflashDraft, DflashModel) live behind this opaque handle,
// keeping model-specific drafter headers isolated to spec_controller.cpp.
struct SpecState;
struct SpecStateDeleter {
    void operator()(SpecState* p) const;
};

} // namespace engine_detail

struct Engine::Impl {
    // Per-GPU state for rank r (1 rank for single GPU, 2 ranks for TP=2).
    // Declaration order matters: model, kv, states, moe hold VirtualBuffers into chunk_pool (destroyed before it);
    // moe uses store (destroyed before it); kv and states attach to host_tier (destroyed before it).
    struct Rank {
        int device = 0;
        std::optional<gpu::ChunkPool> chunk_pool;
        std::unique_ptr<Model> model;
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
    SamplingDefaults sampling_defaults;
    int64_t n_vocab = 0;
    int n_prev = 0; // PLE n-gram predecessors per token
    int n_expert = 0;
    int n_expert_used = 0;
    int concurrent_max_chunk = 0;
    int prefill_max_tokens = 0;
    int kv_step_pages = 0;
    int initial_kv_pages = 0;
    size_t cache_cap_bytes = 0;   // 0 = uncapped (up to moe->max_cache_bytes()); >0 = --debug cache-mib
    size_t image_rows_in_use = 0; // rows of the per-GPU vision headroom held by admitted image requests
    std::string dump_dir;         // --debug dump: served steps only, not the warm-up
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
    // Speculative decoding: verify accept/commit buffers (rank 0) + policy + opaque drafter state.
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
    int ngram_k = 0;           // --spec-ngram-n-max: n-gram drafts per round
    float mtp_p_min = 0.0f;    // drop MTP drafts below this proposal probability
    bool use_dflash = false;   // --spec dflash loaded and enabled
    int dflash_k = 0;          // --spec-dflash-n-max
    float dflash_p_min = 0.0f; // --spec-dflash-p-min
    int dflash_block_size = 0;
    int dflash_n_swa = 0;
    std::vector<int> free_dflash_slots; // draft ring slots, one per running sequence
    int verify_max_w = 1;               // 1 when speculation is off
    std::unique_ptr<engine_detail::SpecState, engine_detail::SpecStateDeleter> spec;
    DraftPolicy draft_policy{DraftPolicy::kMaxWidth};
    uint64_t spec_rounds = 0;
    uint64_t spec_drafted = 0;
    uint64_t spec_accepted = 0;
    uint64_t spec_plain = 0;         // rounds that ran as a plain W=1 step while speculation was on
    uint64_t spec_gated = 0;         // MTP drafts dropped by --spec-mtp-p-min
    uint64_t spec_dflash_rounds = 0; // DFlash2 rounds (also counted in spec_rounds)
    uint64_t spec_dflash_gated = 0;  // DFlash2 proposals dropped by --spec-dflash-p-min
    bool use_graphs = false;
    std::vector<int> graph_buckets;             // ascending max_context buckets, ending with max_context
    std::atomic<float> decode_share_cfg{-1.0f}; // < 0 = plain arm; [0, 1] = CPU-split fetch share (when locked)
    std::atomic<bool> tune_decode{false};       // true while decode share is tuned online by ShareTuner
    float applied_decode_share = -1.0f;         // last share uploaded to device (engine thread only)
    float applied_routed_share = -1.0f;         // last routed prefill share uploaded to device (engine thread only)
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
    bool has_moe() const { return !ranks.empty() && r0().moe.has_value(); }
    bool has_state() const { return !ranks.empty() && r0().states.has_value(); }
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
        if (!has_state())
            return -1;
        const int id = r0().states->allocate();
        for (size_t r = 1; r < ranks.size(); ++r)
            if (ranks[r].states->allocate() != id)
                fatal("Engine: StateSlots allocation diverged across TP ranks");
        return id;
    }
    void release_state_slot(int slot) {
        if (!has_state() || slot < 0)
            return;
        for (Rank& rk : ranks)
            rk.states->release(slot);
    }
    void reset_state_slot(int slot) {
        if (!has_state() || slot < 0)
            return;
        for (Rank& rk : ranks) {
            gpu::set_device(rk.device);
            rk.states->reset(slot, *rk.stream);
        }
    }
    void copy_state_slot(int dst, int src) {
        if (!has_state() || dst < 0 || src < 0)
            return;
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
    std::deque<engine_detail::Pending> queue;
    bool stopping = false;
    ElasticSnapshot snapshot;

    // Engine thread only.
    uint64_t ple_seq = 0;
    uint64_t next_seq_id = 0;
    engine_detail::PleReadAhead ple_ahead;
    std::vector<int32_t> ahead_prev;
    std::vector<engine_detail::Sequence> running; // oldest first
    bool last_was_prefill = false;
    int cur_prefill_tokens = 0;
    bool cur_prefill_streamed = false;
    bool cur_prefill_split = false;
    bool pipeline_enabled = true;       // --debug pipeline=off
    int pipeline_min_tokens = 0;        // plan-derived floor for the two-chunk pipeline
    std::string logit_dump;             // --debug logit-dump=FILE
    const float* last_logits = nullptr; // rank 0's logits row from the last eager step
    std::vector<engine_detail::Sequence*> step_batch;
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
        return {.moe = rk.moe ? &*rk.moe : nullptr,
                .kv = rk.kv ? &*rk.kv : nullptr,
                .states = rk.states ? &*rk.states : nullptr,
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
        const int logit_rows = std::max(max_tok, use_dflash ? dflash_block_size : 0);
        return {.max_tokens = max_tok,
                .max_seqs = max_seqs,
                .max_context = max_context,
                .max_logit_rows = logit_rows,
                .page_tokens = engine_detail::kPageTokens};
    }
    StepLimits prefill_limits(int max_tokens, int max_context) const {
        return {.max_tokens = max_tokens,
                .max_seqs = 1,
                .max_context = max_context,
                .max_logit_rows = 1,
                .page_tokens = engine_detail::kPageTokens};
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
    // Runs `fn(rank)` on every rank with its CUDA device selected. With two ranks they launch concurrently: many eager
    // layers exceed one GPU's command pushbuffer (~1024 kernels), so launching rank 0 first would stall at its first
    // P2P all-reduce.
    template <class Fn>
    Status run_on_ranks(Fn&& fn) {
        if (ranks.size() == 2) {
            Status r1_st;
            std::thread t1([&] {
                gpu::set_device(ranks[1].device);
                r1_st = fn(1);
            });
            gpu::set_device(ranks[0].device);
            Status st = fn(0);
            t1.join();
            return st.ok() && !r1_st.ok() ? std::move(r1_st) : std::move(st);
        }
        gpu::set_device(ranks[0].device);
        return fn(0);
    }
    template <class Enqueue>
    Status launch_eager_ranks(const StepShape& shape, bool use_cpu, Enqueue&& enqueue) {
        return run_on_ranks([&](size_t r) {
            if (ranks[r].moe)
                ranks[r].moe->set_decode_use_cpu(use_cpu);
            return enqueue(r, shape);
        });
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
            if (rk.moe)
                rk.moe->end_decode_step();
    }
    StepShape verify_shape(int W, int max_context) const {
        return {.n_seqs = 1, .n_seq_tokens = W, .max_context = max_context, .all_logits = true};
    }

    // step_runner.cpp
    Status carve_sampler(int max_seqs);
    Status enqueue_step(size_t r, const StepShape& shape, int n_sampled, const char* dump, const ModelRuntime& rt);
    Status enqueue_verify(size_t r, const StepShape& shape, const ModelRuntime& rt);
    Status capture_decode_graphs(int max_context);
    Status drain_ple_ahead();
    void cancel_ple_ahead();
    void start_ple_ahead(const engine_detail::NextPleAhead& next);
    Result<std::span<const int32_t>> run_step(const StepPlan& step, std::span<const kernels::SamplingParams> params,
                                              bool decode, int max_context, bool served = true,
                                              const void* ple_prefetched_raw = nullptr,
                                              const engine_detail::NextPleAhead* next_ahead = nullptr);
    Status warm_up(int max_context, int warm_prefill, bool warm_stream);
    void prefill_step(engine_detail::Sequence& s);
    void decode_step();
    void step();

    // spec_controller.cpp
    Status init_dflash_draft(const GgufModel& model, const GgufModel& dflash_gguf, const EngineOptions& o);
    Status init_dflash_model(int max_seqs);
    Status init_mtp_drafter(int cap, int decode_max_tok);
    Status init_dflash_head();
    Status mtp_warm_up_prefill(const StepPlan& mp);
    Status mtp_warm_up_decode(const StepPlan& mp);
    Status mtp_after_prefill(engine_detail::Sequence& s, const StepPlan& plan, int64_t start, int n);
    void mtp_after_decode(engine_detail::Sequence& s);
    void spec_on_admit(engine_detail::Sequence& s, int cached_tokens);
    void spec_on_finish(engine_detail::Sequence& s);
    Result<int> run_verify_step(engine_detail::Sequence& s, std::span<const int32_t> drafts,
                                const engine_detail::ProposalCandidates* proposal, double& out_ms);
    void spec_decode_single(engine_detail::Sequence& s);
    // Injects one served target step's taps into the sequence's draft ring (rank 0).
    Status dflash_after_step(engine_detail::Sequence& s, int64_t pos0, int n, int64_t first_row);
    void release_dflash_slot(engine_detail::Sequence& s);

    // memory_planner.cpp
    struct PrefillChoice {
        int tokens = 0;
        bool streamed = false;
        bool split = false;
    };
    struct PrefillStepPlan {
        int tokens = 0;
        bool hook_tip = false;
        bool out_of_context = false;
    };
    enum class AdmitResult { Admitted, Deferred, Rejected };

    size_t cache_target_for_chunks(size_t budget_chunks) const;
    size_t prefill_workspace_chunks(int chunk_tokens, bool streamed, bool split) const;
    size_t prefill_avail_chunks() const;
    bool prefill_pipeline_available() const;
    bool want_prefill_split(int chunk_tokens) const;
    PrefillChoice choose_prefill_chunk(int64_t start, int64_t end, bool others_decoding, bool allow_split,
                                       bool allow_probe = false);
    Status prepare_prefill_workspace(int chunk_tokens, bool streamed, bool split);
    Result<PrefillStepPlan> prepare_prefill_step(engine_detail::Sequence& s, bool others_decoding);
    void return_prefill_workspace();
    void record_snapshot();
    bool ensure_elastic_capacity(int needed_pages, int needed_slots);
    bool make_room(int pages, int slots);
    bool reserve_for_admission(int64_t prompt_tokens, int cached_vram_pages);
    bool grow_pages(engine_detail::Sequence& s, int64_t end_tok);
    bool spill_one();
    bool take_ram(int pages, int slots, std::vector<int32_t>& host_pages, int& host_slot);
    int retire_snapshot_to_ram(int vram_slot);
    void restore_cached_prefix(PrefixCache::Match& hit, int live_slot);
    void shrink_states_to_held();
    int take_slot();
    void give_back(const PrefixCache::Freed& f);
    void shrink_at_idle();

    // sequence_manager.cpp
    std::span<const int32_t> predecessors(const engine_detail::Sequence& s, int64_t start_cell, int32_t* out) const;
    void finish(engine_detail::Sequence& s, FinishReason reason, std::string error = {});
    void take_token(engine_detail::Sequence& s, int32_t id);
    kernels::SamplingParams sampling_of(const engine_detail::Sequence& s) const;
    Status encode_images(const Request& request, engine_detail::EncodedImages& out);
    void release_images(engine_detail::Sequence& s);
    AdmitResult try_admit(engine_detail::Pending& cand);
    void admit(engine_detail::Pending p, PrefixCache::Match hit, engine_detail::EncodedImages images);
    void finish_all(const std::string& error);
};

} // namespace am
