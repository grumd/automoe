#pragma once

#include "base/result.h"
#include "gpu/memory.h"
#include "kernels/sampler.h"
#include "model/drafter.h"
#include "model/nemochonk/nemochonk.h"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace am::nemochonk {

// The NemoChonk MTP block drafter (--spec mtp): per draft slot, the trunk's final normed hidden history, the MTP
// block's own sparse-MQA KV length and the draft scratch, kept consistent across the tensor-parallel ranks. The MTP
// KV lives in the target's KvPool. Runtimes are passed per call: the engine rebuilds them as its memory plan changes.
class MtpDraft final : public Drafter {
public:
    // One rank's model (loaded with its MTP block, inline or from a standalone draft GGUF) and CUDA device.
    struct Rank {
        Nemochonk* model = nullptr;
        int device = 0;
    };

    static Result<std::unique_ptr<MtpDraft>> create(std::vector<Rank> ranks, const DraftConfig& cfg);
    ~MtpDraft() override;

    std::string_view name() const override { return "mtp"; }
    std::string config_text() const override;
    DraftRequirements requirements() const override;
    // Allocates the per-slot hidden buffers, the draft scratch and the rank-0 proposal scratch on every rank.
    Status bind(const BoundTarget& target) override;
    // Runs the MTP block once on a warm prefill chunk (dense MMQ) or one token (MMVQ, sampling). Touches no chain.
    Status warm_up(WarmPhase phase, const WarmInputs& in, std::span<const ModelRuntime> rts) override;
    // `cached_cells` is the MTP sparse-MQA KV a prefix-cache hit restores.
    Status on_admit(int seq, int64_t cached_cells) override;
    Status on_target_step(const TargetStep& step) override;
    Proposal propose(const DraftQuery& query, const DraftStaging& staging) override;
    void on_finish(int seq) override;

private:
    // One draft step's sampling: the request's params at the draft position and where its proposal lands.
    struct SampleTarget {
        const kernels::SamplingParams* params = nullptr; // device-visible (mapped pinned)
        float* p = nullptr;                              // mapped-pinned probability of the drawn token
        int32_t* cand_ids = nullptr;
        float* cand_q = nullptr;
    };
    struct Slot {
        int64_t kv_len = 0;    // MTP sparse-MQA KV cells written for [0, kv_len)
        bool has_h = false;    // h(slot) holds the trunk hidden at n_done - 1
        bool has_prev = false; // prev_h(slot) holds the trunk hidden at n_done - 2
    };
    static constexpr int64_t kShortGraphContext = 65536;
    struct GraphKey {
        std::array<const void*, 2> k_base{};
        std::array<const void*, 2> tier_k_base{};
        std::array<const void*, 2> side_raw_base{};
        std::array<const void*, 2> moe{};
        std::array<const void*, 2> tp{};
        std::array<const void*, 2> states{};
        int64_t max_context = 0;
        bool has_p_min = false;
        size_t n_ranks = 0;
        bool operator==(const GraphKey&) const = default;
    };
    struct GraphBucket {
        std::optional<gpu::Graph> draft;
        std::optional<gpu::Graph> catchup;
    };
    struct RankState {
        Rank rank;
        gpu::Stream* stream = nullptr;
        gpu::DeviceBuffer seq_h;      // [max_seqs, h_embd]
        gpu::DeviceBuffer prev_h;     // [max_seqs, h_embd]
        gpu::DeviceBuffer draft_in_h; // [h_embd] fixed input buffer for graphed T=1 steps
        gpu::DeviceBuffer draft_h;    // [h_embd]
        gpu::DeviceBuffer zero_h;     // [h_embd]
        gpu::DeviceBuffer short_h;    // [short_tokens, h_embd]
        std::vector<GraphBucket> graphs;
    };

    MtpDraft() = default;

    bool valid(int slot) const { return slot >= 0 && slot < int(slots_.size()); }
    bool valid_rts(std::span<const ModelRuntime> rts) const { return rts.size() == ranks_.size(); }
    float* h(size_t r, int slot) const { return static_cast<float*>(ranks_[r].seq_h.data()) + size_t(slot) * h_embd_; }
    float* prev_h(size_t r, int slot) const {
        return static_cast<float*>(ranks_[r].prev_h.data()) + size_t(slot) * h_embd_;
    }
    // The trunk hidden history is valid, so a draft can start from it.
    bool ready(int slot) const { return valid(slot) && slots_[size_t(slot)].has_h; }
    // A batched decode step wrote no MTP hidden history: drop it.
    void invalidate(int slot);

    // After a prefill chunk of `n` tokens from `start` (the chunk's plan), populate the MTP KV and move the trunk
    // hidden history to the chunk's last two positions.
    Status after_prefill(int slot, const StepPlan& chunk, int64_t start, int n, std::span<const ModelRuntime> rts);

    // After a plain W=1 decode step, move the hidden history forward.
    void after_decode(int slot, std::span<const ModelRuntime> rts);

    // After a plain W=1 decode step at cell `p`, move the hidden history forward and run the MTP block over that
    // token, so the chain stays at n_done. Used when another drafter may supply rounds (shared_rounds).
    Status after_plain(int slot, int64_t p, int64_t pos, std::span<const int32_t> tokens, KvPageTables pages,
                       int state_slot, std::span<const ModelRuntime> rts);

    // After a verify step that committed `L` tokens from cell `C` (whose first token's position is `pos`), move the
    // hidden history forward, clamp the MTP KV, and fill the MTP KV for the tokens another drafter's round committed
    // (`replay`).
    Status after_verify(int slot, int L, int64_t C, int64_t pos, std::span<const int32_t> tokens,
                        std::span<const int32_t> drafts, bool replay, KvPageTables pages, int state_slot,
                        std::span<const ModelRuntime> rts);

    // Runs up to `k` draft steps from cell `n_done` (whose token's position is `next_pos`), appending the sampled
    // tokens to `out` and their proposal rows to the candidate scratch. Stops before appending a draft whose proposal
    // probability is below p_min; p_min <= 0 never stops. Returns false and clears `out` if a step fails or the
    // chain is not ready; the caller then runs a plain step.
    bool draft(int slot, int64_t n_done, int64_t next_pos, int k, std::span<const int32_t> tokens, KvPageTables pages,
               int state_slot, const kernels::SamplingParams& sampling, std::vector<int32_t>& out,
               std::span<const ModelRuntime> rts);

    // Warm-up only: runs the MTP block once on `plan`, using the target hidden (or a zero h) as input.
    Status warm(const StepPlan& plan, bool zero_h, bool need_logits, bool write_draft_h,
                std::span<const ModelRuntime> rts);

    Status run_step(const StepPlan& plan, std::span<const float*> h_in, bool need_logits, bool write_draft_h,
                    int32_t* out_token, const SampleTarget* sample, std::span<const ModelRuntime> rts,
                    bool allow_graph = true);
    void sync_graph_key(std::span<const ModelRuntime> rts);
    Status ensure_graph(size_t bucket_idx, bool need_logits, std::span<const ModelRuntime> rts);

    std::vector<Rank> models_;     // from create()
    std::vector<RankState> ranks_; // from bind()
    std::vector<Slot> slots_;
    std::optional<gpu::PinnedBuffer> draft_id_;     // mapped-pinned, one int32
    std::optional<gpu::PinnedBuffer> draft_p_;      // mapped-pinned, one float (drawn token's proposal probability)
    std::optional<gpu::PinnedBuffer> draft_params_; // mapped-pinned, one SamplingParams
    std::optional<gpu::PinnedBuffer> draft_cands_;  // mapped-pinned, ids then q, [max_drafts, n_cand]
    std::optional<gpu::PinnedBuffer> step_cands_;   // mapped-pinned single-row scratch for graphed sample_draft
    std::optional<gpu::DeviceBuffer> draft_ws_;     // rank 0 draft-sampler workspace
    int32_t* cand_ids_ = nullptr;                   // mapped-pinned host view of draft_cands_
    float* cand_q_ = nullptr;                       // mapped-pinned host view of draft_cands_
    const int32_t* step_cand_ids_host_ = nullptr;   // host view of step_cands_
    const float* step_cand_q_host_ = nullptr;       // host view of step_cands_
    int32_t* step_cand_ids_dev_ = nullptr;          // device view of step_cands_
    float* step_cand_q_dev_ = nullptr;              // device view of step_cands_
    GraphKey graph_key_{};
    std::vector<int64_t> graph_buckets_;
    int h_embd_ = 0;
    int short_tokens_ = 0; // the largest prefill chunk that still uses the fixed decode step buffers
    int max_drafts_ = 0;   // --spec-mtp-n-max (1..3)
    float p_min_ = 0.0f;   // --spec-mtp-p-min
    int n_cand_ = 0;
    int n_vocab_ = 0;
    bool shared_rounds_ = false;
    std::vector<int32_t> drafted_; // propose()'s draft tokens
};

} // namespace am::nemochonk
