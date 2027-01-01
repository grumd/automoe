#pragma once

#include "base/log.h"
#include "base/time.h"
#include "engine/draft_arbiter.h"
#include "engine/engine.h"
#include "engine/kv_pages.h"
#include "engine/prefix_cache.h"
#include "engine/spec_stats.h"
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
#include "kernels/comm.h"
#include "runtime/tp_comm.h"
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
#include <functional>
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
// Watchdog for a model's host input reads (Model::await_io): a hung read fails the step instead of the engine.
inline constexpr std::chrono::milliseconds kStepIoTimeout = std::chrono::seconds(10);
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

inline size_t state_layout_bytes(const StateLayout& layout) {
    size_t elems = 0;
    for (const StateRegionSpec& r : layout.regions)
        elems += size_t(r.n_layers) * size_t(r.elems_per_layer);
    return elems * sizeof(float);
}

// Fixed VRAM blocks per layer in the KV RAM tier block cache. The base 8192 covers prefill staging and small
// selections; a sparse model needs one slot per touched context block for every concurrently decoding sequence, so
// the cache scales with max_seqs * max_select_blocks (per-token top-2048 DSA needs at least 2048 blocks/sequence).
inline int kv_tier_cache_blocks(int max_seqs, int max_select_blocks) {
    const int64_t need = int64_t(std::max(1, max_seqs)) * int64_t(std::max(1, max_select_blocks));
    return int(std::max<int64_t>(8192, std::min<int64_t>(need, std::numeric_limits<int>::max())));
}

// Inputs for deciding whether to place K/V pages in pinned host RAM with a fixed VRAM block cache.
struct KvTierDecisionInput {
    KvRamOffload mode = KvRamOffload::Auto;
    bool tier_capable = false;        // KvPool::tier_capable(geometry): side rows select the blocks decode reads
    bool auto_max_context = false;      // true when --max-context was not set explicitly
    bool per_token_tier_blocks = false; // true when block_tokens == 1 (raw-only KV; per-token PCIe scatter reads)
    int64_t vram_after_dense = 0;       // per-rank VRAM left after dense weights and fixed startup buffers
    uint64_t full_expert_bytes = 0;     // per-rank bytes to keep all experts (or capped cache) in VRAM; 0 for dense
    uint64_t expert_floor_bytes = 0;    // per-rank minimum expert cache bytes reserved before elastic KV
    uint64_t fixed_vram_reserve = 0;    // per-rank non-KV/non-expert overhead (states + workspace + graphs)
    uint64_t min_prefill_vram = 0;      // per-rank minimal prefill workspace reserved before elastic KV
    uint64_t full_kv_bytes = 0;         // per-rank full VRAM KV bytes for the advertised est_max_context
    uint64_t working_kv_bytes = 0;      // per-rank full VRAM KV bytes for min(est_max_context, 262144) tokens
    uint64_t tier_kv_vram_bytes = 0;  // per-rank VRAM bytes with KV tier (side-row pages + fixed tier cache slab)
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
    if (in.mode == KvRamOffload::Off || !in.tier_capable)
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
    // For raw-only sparse KV (block_tokens == 1), tiering pays per-token PCIe scatter reads on every decode step and
    // reserves an eager VRAM block cache + graph pad. In auto mode with auto max_context, keep KV in VRAM when a
    // 262K-token working set takes at most 25% of elastic VRAM (after dense, fixed reserve, expert floor, min prefill).
    if (in.auto_max_context && in.per_token_tier_blocks && in.working_kv_bytes > 0 && in.vram_after_dense > 0) {
        const uint64_t avail = uint64_t(in.vram_after_dense);
        uint64_t reserved = 0;
        const bool ok = !__builtin_add_overflow(in.fixed_vram_reserve, in.expert_floor_bytes, &reserved) &&
                        !__builtin_add_overflow(reserved, in.min_prefill_vram, &reserved) && reserved < avail;
        if (ok && in.working_kv_bytes <= (avail - reserved) / 4)
            return false;
    }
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
inline size_t spec_candidate_bytes(int max_seqs, int verify_max_w) {
    if (verify_max_w <= 1 || max_seqs < 1)
        return 0;
    const size_t n = size_t(max_seqs) * size_t(verify_max_w - 1) * size_t(kernels::kDraftCandidates);
    return align_up(n * sizeof(int32_t)) + align_up(n * sizeof(float));
}

// The sampler's device buffers for up to n_seqs sequences and verify width verify_max_w:
// params, optional spec meta (drafts, slots, n_accepted, proposal candidates), then the sampler workspace.
inline size_t sampler_bytes(int n_seqs, int verify_max_w, int64_t n_vocab) {
    const size_t ws = std::max(
        kernels::sample_workspace_bytes(n_seqs, n_vocab),
        verify_max_w > 1 ? kernels::speculative_accept_workspace_bytes(n_seqs, verify_max_w, n_vocab) : size_t(0));
    const size_t spec_meta =
        verify_max_w > 1 ? align_up(size_t(n_seqs) * size_t(verify_max_w) * sizeof(int32_t)) +
                               2 * align_up(size_t(n_seqs) * sizeof(int32_t)) +
                               spec_candidate_bytes(n_seqs, verify_max_w)
                         : 0;
    return align_up(size_t(n_seqs) * sizeof(kernels::SamplingParams)) + spec_meta + align_up(ws);
}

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
// that point into them. `cells` owns the explicit prompt cell lists backing each slice's span so it stays valid when
// this struct or Sequence moves.
struct EncodedImages {
    std::vector<gpu::DeviceBuffer> buffers;      // rank r's [total_rows, n_embd] block
    std::vector<std::vector<int32_t>> cells;     // one cell list per image (backing storage for slices)
    std::vector<ImageSlice> slices;              // per-rank pointers into buffers
    size_t rows = 0;
    std::optional<gpu::Event> encode_start;      // timing events on rank 0's stream, read after the first chunk
    std::optional<gpu::Event> encode_end;
};

struct Sequence {
    uint64_t id = 0;
    std::shared_ptr<Channel> channel;
    Request request;
    std::vector<int32_t> tokens; // the prompt, then every sampled token
    // A token's KV cell (its ordinal: pages, per-cell model inputs, snapshots, context bound) and its IMROPE position
    // are separate. Text has cell == position and prompt_positions stays empty; an image's cells can share one t.
    std::vector<std::array<int32_t, 4>> prompt_positions; // one (t,y,x,z) per prompt cell; empty for text
    int64_t gen_pos0 = 0;                                 // position of the first generated token
    int64_t next_pos = 0;                                 // position of tokens[n_done]
    bool cache_this_request = true; // false for an image or position-table request (prefix-cache v1)
    int n_prompt = 0;
    int64_t n_done = 0; // cells whose KV and state are written
    int n_generated = 0;
    int slot = -1;
    SeqPages pages; // one page table per KV table; table 0's [0, cached_tokens) are the cache's, the rest its own
    bool done = false;
    // Image requests: the tower's embeddings, one [N, n_embd] block per rank, alive from admission until
    // the last prefill chunk is enqueued. Decode steps never see them.
    std::vector<gpu::DeviceBuffer> image_buffers;
    std::vector<std::vector<int32_t>> image_cells; // backing storage for image_slices' cell spans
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
    // Speculative decoding.
    int draft_slot = -1; // this sequence's draft slot (DraftArbiter), -1 without one
    // Speculation, per request (logged at finish, then added to the session totals).
    SpecStats spec_stats;
    // Per-request speed reports.
    SpeedMeter prefill_speed;
    SpeedMeter decode_speed;
    int64_t decode_report_ns = 0;

    bool prefilling() const { return n_done < n_prompt; }

    // The history a step's SeqSlice carries. Rebuilt every step: take_token may reallocate tokens.
    SequenceView view() const {
        return {.id = id,
                .tokens = tokens,
                .prompt_positions = prompt_positions,
                .n_prompt = n_prompt,
                .gen_pos0 = gen_pos0};
    }
    std::array<int32_t, 4> pos4_of_cell(int64_t cell) const { return view().pos4(cell); }
};

inline void log_prefill(const Sequence& s) {
    log_info("req {}: prefill {} ({}/{} tokens, {} cached, {:.1f} s)", s.id, speed_text(s.prefill_speed),
             s.n_done - s.cached_tokens, s.n_prompt - s.cached_tokens, s.cached_tokens, s.prefill_speed.ms / 1000.0);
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
    const std::string accept = spec_accept_text(s.spec_stats);
    log_info("req {}: decode {} ({} tokens){}", s.id, speed_text(s.decode_speed), s.decode_speed.tokens,
             accept.empty() ? "" : ", " + accept);
}

inline void log_decode_final(const Sequence& s, const char* state) {
    const std::string accept = spec_accept_text(s.spec_stats);
    const std::string extra = accept.empty() ? "" : ", " + accept;
    if (s.decode_speed.samples == 0)
        log_info("req {}: decode {}, n/a (0 tokens){}", s.id, state, extra);
    else
        log_info("req {}: decode {}, {} ({} tokens, {:.1f} s){}", s.id, state, speed_text(s.decode_speed),
                 s.decode_speed.tokens, s.decode_speed.ms / 1000.0, extra);
}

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
        std::vector<KvPool> kv; // one pool per KvLayout table
        std::optional<StateSlots> states;
        std::optional<MoeExecutor> moe;
        std::optional<gpu::Stream> stream;
        std::optional<gpu::Stream> stream_b; // two-chunk prefill: the second chunk's stream (TP=2 only)
        std::optional<gpu::Event> step_done;
        std::vector<gpu::Graph> decode_graphs;        // plain arm: [bucket * max_seqs + (n - 1)]
        std::vector<gpu::Graph> decode_split_graphs;  // CPU-split arm (ranks with a pool)
        std::vector<gpu::Graph> verify_graphs;        // verify plain: [((n - 1) * (W_max - 1) + (W - 2)) * nb + b]
        std::vector<gpu::Graph> verify_split_graphs;  // verify CPU-split
        std::optional<VerifyScratch> verify_scratch;  // non-mutating verify stash (max_seqs x verify_max_w)
        std::optional<gpu::DeviceBuffer> spec_commit; // rank > 0: 2 * max_seqs int32s (slots, n_acc)
        bool vram_resident_experts = false;           // true when all experts live in VRAM (store not pinned)
        size_t cache_floor = 0;                       // minimum expert cache bytes on this rank
        bool cur_prefill_streamed = false;            // whether this rank's mapped prefill workspace has stream_vb
        std::optional<HostProfile> host_profile;      // startup hardware probe for this rank's device + CPU pool
        float applied_decode_share = -1.0f;           // last decode fetch share uploaded to this rank
        float applied_routed_share = -1.0f;           // last routed prefill share uploaded to this rank
        bool routed_use_cpu = false;                  // whether routed prefill splits misses to CPU on this rank
        std::optional<float> seeded_decode_share;     // probed initial decode share when not driven by ShareTuner
        size_t last_tuned_cache_bytes = 0;            // resting cache size at last residency-triggered retune
    };

    // Set by create(), read-only afterwards.
    int device = 0; // rank 0 device
    MemoryPlan plan;
    SamplingDefaults sampling_defaults;
    int64_t n_vocab = 0;
    int n_expert = 0;
    int n_expert_used = 0;
    int concurrent_max_chunk = 0;
    int prefill_max_tokens = 0;
    KvLayout kv_layout; // ModelSpec::kv: the page tables, one KvPool each per rank
    int cache_full_table = -1; // the table whose pages are on the prefix-cache radix path (window 0)
    int kv_step_pages = 0;
    int initial_kv_pages = 0;
    size_t cache_cap_bytes = 0;   // 0 = uncapped (up to moe->max_cache_bytes()); >0 = --debug cache-mib
    bool window_free = true;      // false = --debug window-free=off: keep pages behind sliding windows (A/B)
    size_t image_rows_in_use = 0; // rows of the per-GPU vision headroom held by admitted image requests
    std::string dump_dir;         // --debug dump: served steps only, not the warm-up
    // cpu_pools (one per rank over that rank's sliced store) and tp outlive ranks (~MoeExecutor
    // unbinds from its pool; models reference tp). Indexed by rank; all-or-none across ranks.
    std::vector<std::optional<CpuMoePool>> cpu_pools;
    std::optional<TpComm> tp;
    std::optional<TpComm> tp_b; // the second stream's communicator (two-chunk prefill)
    // Shared prefix-cache HostTier for replicated tiered KV (rank 0 attaches to it; outlives ranks).
    std::optional<HostTier> shared_kv_host_tier;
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
    DraftStaging draft_staging() const {
        return {.tokens = spec_drafts_host,
                .cand_ids = spec_cand_ids_host,
                .cand_q = spec_cand_q_host,
                .n_cand = std::min(kernels::kDraftCandidates, int(n_vocab))};
    }
    int verify_max_w = 1; // 1 when speculation is off
    DraftArbiter drafts;  // the --spec drafters; destroyed before the ranks whose models they read
    // Session totals of the finished requests; by_drafter in cascade order.
    SpecStats spec_stats;
    bool use_graphs = false;
    std::vector<int> graph_buckets;             // ascending max_context buckets, ending with max_context
    std::atomic<float> decode_share_cfg{-1.0f}; // < 0 = plain arm; [0, 1] = CPU-split fetch share (when locked)
    std::atomic<bool> tune_decode{false};       // true while decode share is tuned online by ShareTuner
    bool tune_routed = false;                   // true while routed prefill share follows cache residency
    bool tune_cutoff = false;                   // true while prefill stream cutoff is tuned online by CutoffTuner
    int decode_seed_index = ShareTuner::kPlainIndex;
    int decode_tuner_rank = -1; // -1 = lockstep all CPU-pool ranks (symmetric); >= 0 = tune that bottleneck rank
    std::map<std::pair<int, int>, ShareTuner> share_tuners; // keyed by (batch_size, verify_width)
    std::optional<CutoffTuner> cutoff_tuner;

    Rank& r0() { return ranks[0]; }
    const Rank& r0() const { return ranks[0]; }
    bool has_moe() const { return !ranks.empty() && r0().moe.has_value(); }
    bool has_state() const { return !ranks.empty() && r0().states.has_value(); }
    // True when at least one rank has an attached CPU offload pool.
    bool has_cpu_pools() const {
        for (const auto& p : cpu_pools)
            if (p.has_value())
                return true;
        return false;
    }
    bool rank_has_cpu_pool(size_t r) const { return r < cpu_pools.size() && cpu_pools[r].has_value(); }
    // Whether rank `r` currently holds 100% of its experts in VRAM.
    bool rank_cache_fully_resident(size_t r) const {
        return r < ranks.size() && ranks[r].store && ranks[r].store->bytes() > 0 && ranks[r].moe &&
               ranks[r].moe->cache_bytes() >= ranks[r].store->bytes();
    }
    // True when every rank holds 100% of its experts in VRAM.
    bool cache_fully_resident() const {
        if (!has_moe())
            return false;
        for (size_t r = 0; r < ranks.size(); ++r)
            if (!rank_cache_fully_resident(r))
                return false;
        return true;
    }
    // Whether rank `r` should map and use the streaming double buffer for a streamed prefill chunk.
    // A VRAM-resident or fully cached rank runs routed (100% hits, no stream buffer needed).
    bool rank_want_streamed(size_t r, bool want_streamed) const {
        return want_streamed && r < ranks.size() && ranks[r].store && ranks[r].store->is_pinned() &&
               !rank_cache_fully_resident(r);
    }
    void sync_all_streams() {
        for (Rank& rk : ranks) {
            if (rk.stream_b)
                rk.stream_b->sync();
            rk.stream->sync();
        }
    }
    // A page of table `table` on every rank, in lockstep; -1 when the table is full.
    int alloc_kv_page(size_t table) {
        const int id = r0().kv[table].allocate();
        for (size_t r = 1; r < ranks.size(); ++r)
            if (ranks[r].kv[table].allocate() != id)
                fatal("Engine: KvPool page allocation of table {} diverged across TP ranks", table);
        return id;
    }
    void release_kv_page(size_t table, int32_t page) {
        for (Rank& rk : ranks) {
            gpu::set_device(rk.device);
            rk.kv[table].invalidate_pages(std::span(&page, 1), rk.stream->get());
            rk.kv[table].release(page);
        }
    }
    // Rank 0's pool occupancy per table (ranks allocate in lockstep).
    std::vector<engine_detail::KvTableUse> kv_use() const {
        std::vector<engine_detail::KvTableUse> use;
        use.reserve(r0().kv.size());
        for (const KvPool& kv : r0().kv)
            use.push_back({.n_pages = kv.n_pages(), .used = kv.used_pages(), .max = kv.max_pages()});
        return use;
    }
    size_t mapped_kv_bytes() const {
        size_t bytes = 0;
        for (const KvPool& kv : r0().kv)
            bytes += kv.mapped_bytes();
        return bytes;
    }
    size_t rank_mapped_kv_prefill_bytes(size_t r) const {
        size_t bytes = 0;
        for (const KvPool& kv : ranks[r].kv)
            bytes += kv.mapped_prefill_bytes();
        return bytes;
    }
    size_t mapped_kv_prefill_bytes() const { return rank_mapped_kv_prefill_bytes(0); }
    size_t rank_mapped_prefill_bytes(size_t r) const {
        const Rank& rk = ranks[r];
        return rk.model->mapped_prefill_bytes() + (rk.moe ? rk.moe->mapped_prefill_bytes() : 0) +
               rank_mapped_kv_prefill_bytes(r);
    }
    size_t mapped_prefill_bytes() const {
        size_t mx = 0;
        for (size_t r = 0; r < ranks.size(); ++r)
            mx = std::max(mx, rank_mapped_prefill_bytes(r));
        return mx;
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
    uint64_t step_seq = 0; // the doorbell sequence of the last step (ModelRuntime::step_seq)
    uint64_t next_seq_id = 0;
    std::vector<engine_detail::Sequence> running; // oldest first
    bool last_was_prefill = false;
    int cur_prefill_tokens = 0;
    bool cur_prefill_streamed = false;
    bool cur_prefill_split = false;
    int cur_prefill_kv_stage_pages = 0;
    int cur_prefill_kv_stage_slots = 0;
    bool pipeline_enabled = true;       // --debug pipeline=off
    int pipeline_min_tokens = 0;        // plan-derived floor for the two-chunk pipeline
    std::string logit_dump;             // --debug logit-dump=FILE
    const float* last_logits = nullptr; // rank 0's logits row from the last eager step
    std::atomic<bool> running_loop{false}; // true while Engine::run() is active
    int prefill_logits_cap = 0;            // max_logit_rows currently reserved in model prefill buffers (0 = default 1)
    std::optional<gpu::VirtualBuffer> tp_logits_buf; // rank 0 TP=2 gather buffer for prefill_logits all_logits chunks
    std::vector<engine_detail::Sequence*> step_batch;
    std::vector<int32_t> step_tokens;
    std::vector<SequenceView> step_views; // step_plan.seqs[i].seq; resized before any address is taken
    std::vector<kernels::SamplingParams> step_params;
    StepPlan step_plan;

    ModelRuntime runtime(size_t r, uint64_t seq = 0, bool verify = false) {
        Rank& rk = ranks[r];
        return {.moe = rk.moe ? &*rk.moe : nullptr,
                .kv = rk.kv,
                .states = rk.states ? &*rk.states : nullptr,
                .step_seq = seq,
                .tp = tp ? &*tp : nullptr,
                .tp_b = tp_b ? &*tp_b : nullptr,
                .stream_b = rk.stream_b ? rk.stream_b->get() : nullptr,
                .verify_scratch = (verify && rk.verify_scratch) ? &*rk.verify_scratch : nullptr};
    }
    // The drafters' services on every rank: no doorbell (step_seq 0) and no verify scratch.
    std::vector<ModelRuntime> draft_runtimes() {
        std::vector<ModelRuntime> rts;
        rts.reserve(ranks.size());
        for (size_t r = 0; r < ranks.size(); ++r)
            rts.push_back(runtime(r, 0, /*verify=*/false));
        return rts;
    }
    int decode_max_tokens(int max_seqs) const {
        return verify_max_w > 1 ? max_seqs * verify_max_w : max_seqs;
    }
    StepLimits decode_limits(int max_seqs, int max_context) const {
        const int max_tok = decode_max_tokens(max_seqs);
        // A drafter may project more rows through the target's LM head than it proposes (a whole draft block).
        const int logit_rows = std::max(max_tok, drafts.min_logit_rows());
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
    // Runs `fn(rank)` on every rank with its CUDA device selected. With multiple ranks they launch concurrently:
    // many eager layers exceed one GPU's command pushbuffer (~1024 kernels), so launching rank 0 first would stall
    // at its first collective.
    template <class Fn>
    Status run_on_ranks(Fn&& fn) {
        if (ranks.size() > 1) {
            std::vector<Status> peer_st(ranks.size() - 1);
            std::vector<std::thread> workers;
            workers.reserve(ranks.size() - 1);
            for (size_t r = 1; r < ranks.size(); ++r) {
                workers.emplace_back([&, r] {
                    gpu::set_device(ranks[r].device);
                    peer_st[r - 1] = fn(r);
                });
            }
            gpu::set_device(ranks[0].device);
            Status st = fn(0);
            for (std::thread& t : workers)
                t.join();
            if (st.ok()) {
                for (Status& pst : peer_st) {
                    if (!pst.ok())
                        return std::move(pst);
                }
            }
            return st;
        }
        gpu::set_device(ranks[0].device);
        return fn(0);
    }
    template <class Enqueue>
    Status launch_eager_ranks(const StepShape& shape, std::span<const bool> use_cpu, Enqueue&& enqueue) {
        return run_on_ranks([&](size_t r) {
            if (ranks[r].moe)
                ranks[r].moe->set_decode_use_cpu(r < use_cpu.size() && use_cpu[r]);
            return enqueue(r, shape);
        });
    }
    // Fence the step's staging and record its done event on every rank; sync_step_done waits for them and closes the
    // MoeExecutor step. Split so run_step can await the models' input reads and hint the next step while the GPU
    // finishes.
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
    size_t verify_graph_index(int n_seqs, int W, size_t bucket) const {
        const size_t n_w = size_t(verify_max_w - 1);
        return (size_t(n_seqs - 1) * n_w + size_t(W - 2)) * graph_buckets.size() + bucket;
    }
    StepShape verify_shape(int n_seqs, int W, int max_context) const {
        return {.n_seqs = n_seqs, .n_seq_tokens = W, .max_context = max_context, .all_logits = true};
    }

    // step_runner.cpp
    Status carve_sampler(int max_seqs);
    void enqueue_sample_rank0(const float* logits, int n_sampled);
    void enqueue_verify_accept_rank0(const float* logits, const StepShape& shape);
    Status enqueue_model(size_t r, const StepShape& shape, const char* dump, const ModelRuntime& rt);
    Status capture_decode_graphs(int max_context);
    // Awaits every rank's input reads (outside the timed region); a failure only logs, the step reads its own.
    void await_step_io();
    // Awaits every rank's input reads after enqueue; the first failure fails the step.
    Status await_enqueued_io();
    Result<std::span<const int32_t>> run_step(const StepPlan& step, std::span<const kernels::SamplingParams> params,
                                              bool decode, int max_context, bool served = true,
                                              const StepLookahead* next = nullptr);
    Status warm_up(int max_context, int warm_prefill, bool warm_stream);
    void prefill_step(engine_detail::Sequence& s);
    Result<void> prefill_logits(const Request& request, int64_t first_logit_tok, const LogitCallback& on_chunk);
    void decode_step();
    void step();

    // spec_controller.cpp
    void spec_on_admit(engine_detail::Sequence& s, int cached_tokens);
    void spec_on_finish(engine_detail::Sequence& s);
    // Drafts and candidate rows for all `batch.size()` sequences are already packed in spec_drafts_host /
    // spec_cand_*_host (stride W - 1). `on_accepted(Ls)` runs once accepted counts are read, before rank 1 commits.
    Result<std::vector<int>> run_verify_batch(std::span<engine_detail::Sequence* const> batch, int W,
                                              std::span<const int> seq_draft_counts,
                                              const std::function<void(std::span<const int>)>& on_accepted,
                                              double& out_ms);
    void spec_decode_batch(std::span<engine_detail::Sequence* const> batch);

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

    size_t cache_target_for_chunks(size_t r, size_t budget_chunks) const;
    std::optional<size_t> available_cache_chunks(size_t r, size_t kv_chunks, size_t st_chunks) const;
    void regrow_expert_cache(const char* what);
    size_t prefill_workspace_chunks(size_t r, int chunk_tokens, bool streamed, bool split) const;
    int want_kv_stage_pages(int chunk_tokens) const;
    size_t kv_stage_chunks(int chunk_tokens, bool split) const;
    size_t prefill_avail_chunks(size_t r, int chunk_tokens = 0) const;
    bool prefill_pipeline_available() const;
    bool want_prefill_split(int chunk_tokens) const;
    PrefillChoice choose_prefill_chunk(int64_t start, int64_t end, bool others_decoding, bool allow_split,
                                       bool allow_probe = false);
    Status release_prefill_buffers();
    Status borrow_cache_chunks(size_t r, size_t shortfall, int chunk_tokens);
    Status prepare_prefill_workspace(int chunk_tokens, bool streamed, bool split);
    Result<PrefillStepPlan> prepare_prefill_step(engine_detail::Sequence& s, bool others_decoding);
    void return_prefill_workspace();
    Status ensure_prefill_logits_capacity(int logit_rows);
    void record_snapshot();
    bool ensure_elastic_capacity(const engine_detail::TablePages& needed_pages, int needed_slots);
    bool make_room(const engine_detail::TablePages& pages, int slots);
    bool make_room_slots(int slots) { return make_room(engine_detail::TablePages(kv_layout.size(), 0), slots); }
    bool reserve_for_admission(int64_t prompt_tokens, const PrefixCache::Match& hit);
    bool grow_pages(engine_detail::Sequence& s, int64_t end_tok);
    // Frees the pages behind each windowed table's window after a committed step (cells [0, s.n_done)).
    void reclaim_kv_pages(engine_detail::Sequence& s);
    bool spill_one();
    bool take_ram_pages(size_t table, int pages, std::vector<int32_t>& host_pages);
    void free_ram_pages(size_t table, const std::vector<int32_t>& host_pages);
    bool take_ram_slot(int& host_slot);
    void free_ram_slot(int host_slot);
    // Copies a kept older snapshot (state slot and window pages in VRAM) into RAM ids; false on RAM exhaustion.
    bool snapshot_to_ram(const PrefixCache::Snapshot& snap, int& host_slot,
                         std::vector<std::vector<int32_t>>& host_window);
    void restore_cached_prefix(PrefixCache::Match& hit, int live_slot);
    void shrink_states_to_held();
    int take_slot();
    void give_back(const PrefixCache::Freed& f);
    void shrink_at_idle();
    // Calls fatal() when the page books of some table don't balance (kv_accounting_error); cheap, run every step.
    void check_kv_accounting() const;

    // sequence_manager.cpp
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
