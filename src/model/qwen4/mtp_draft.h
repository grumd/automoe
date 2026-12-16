#pragma once

#include "base/result.h"
#include "gpu/memory.h"
#include "kernels/sampler.h"
#include "model/drafter.h"
#include "model/qwen4/qwen4.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace am {

// The Qwen4 MTP block drafter (--spec mtp): per draft slot, the trunk-residual history, how much of the MTP block's
// own QSA KV is written, and the draft scratch, kept consistent across the tensor-parallel ranks. The MTP KV lives in
// the target's KvPool. Runtimes are passed per call: the engine rebuilds them as its memory plan changes.
class MtpDraft final : public Drafter {
public:
    // One rank's model (loaded with its MTP block) and CUDA device.
    struct Rank {
        Qwen4* model = nullptr;
        int device = 0;
    };

    static Result<std::unique_ptr<MtpDraft>> create(std::vector<Rank> ranks, const DraftConfig& cfg);
    ~MtpDraft() override;

    std::string_view name() const override { return "mtp"; }
    std::string config_text() const override;
    DraftRequirements requirements() const override;
    // Allocates the chains, the residual scratch and the rank-0 proposal scratch on every rank.
    Status bind(const BoundTarget& target) override;
    // Runs the MTP block once on a warm prefill chunk (dense MMQ) or one token (MMVQ, sampling). Touches no chain.
    Status warm_up(WarmPhase phase, const WarmInputs& in, std::span<const ModelRuntime> rts) override;
    // `cached_cells` is the MTP QSA KV a prefix-cache hit restores.
    Status on_admit(int seq, int64_t cached_cells) override;
    Status on_target_step(const TargetStep& step) override;
    Proposal propose(const DraftQuery& query, const DraftStaging& staging) override;
    void on_finish(int seq) override;

private:
    // One draft step's sampling: the request's params at the draft position and where its proposal lands.
    struct SampleTarget {
        const kernels::SamplingParams* params = nullptr; // device-visible
        float* p = nullptr;                              // mapped-pinned probability of the drawn token
        int32_t* cand_ids = nullptr;
        float* cand_q = nullptr;
    };
    struct Slot {
        int64_t kv_len = 0;    // MTP QSA KV cells written for [0, kv_len)
        bool has_h = false;    // h(slot) holds the trunk residual at n_done - 1
        bool has_prev = false; // prev_h(slot) holds the trunk residual at n_done - 2
    };
    struct RankState {
        Rank rank;
        gpu::Stream* stream = nullptr;
        gpu::DeviceBuffer seq_h;   // [max_seqs, hc_dim]
        gpu::DeviceBuffer prev_h;  // [max_seqs, hc_dim]
        gpu::DeviceBuffer draft_h; // [hc_dim]
        gpu::DeviceBuffer zero_h;  // [hc_dim]
        gpu::DeviceBuffer short_h; // [short_tokens, hc_dim]
    };

    MtpDraft() = default;

    bool valid(int slot) const { return slot >= 0 && slot < int(slots_.size()); }
    bool valid_rts(std::span<const ModelRuntime> rts) const { return rts.size() == ranks_.size(); }
    float* h(size_t r, int slot) const { return static_cast<float*>(ranks_[r].seq_h.data()) + size_t(slot) * hc_dim_; }
    float* prev_h(size_t r, int slot) const {
        return static_cast<float*>(ranks_[r].prev_h.data()) + size_t(slot) * hc_dim_;
    }
    // The residual history is valid, so a draft can start from it.
    bool ready(int slot) const { return valid(slot) && slots_[size_t(slot)].has_h; }
    // A batched decode step wrote no MTP residual history: drop it.
    void invalidate(int slot);

    // After a prefill chunk of `n` tokens from `start` (the chunk's plan), populate the MTP KV and move the
    // residual history to the chunk's last two positions.
    Status after_prefill(int slot, const StepPlan& chunk, int64_t start, int n, std::span<const ModelRuntime> rts);

    // After a plain W=1 decode step, move the residual history forward.
    void after_decode(int slot, std::span<const ModelRuntime> rts);

    // After a plain W=1 decode step at cell `p` (the token the trunk just consumed), whose temporal IMROPE position
    // is `pos`, move the residual history forward and run the MTP block over that token, so the chain stays at
    // n_done. A round another drafter supplies cannot rebuild a chain that is more than one position behind, so with
    // shared rounds, plain steps must not let it drift. Generated text is one position per cell, so the catch-up at
    // p - 1 is at pos - 1.
    Status after_plain(int slot, int64_t p, int64_t pos, std::span<const int32_t> tokens,
                       std::span<const int32_t> pages, int state_slot, std::span<const ModelRuntime> rts);

    // After a verify step that committed `L` tokens from cell `C` (whose first token's position is `pos`), move the
    // residual history forward, clamp the MTP KV, and fill the MTP KV for the tokens another drafter's round
    // committed (`replay`).
    Status after_verify(int slot, int L, int64_t C, int64_t pos, std::span<const int32_t> tokens,
                        std::span<const int32_t> drafts, bool replay, std::span<const int32_t> pages, int state_slot,
                        std::span<const ModelRuntime> rts);

    // Runs up to `k` draft steps from cell `n_done` (whose token's position is `next_pos`), appending the sampled
    // tokens to `out` and their proposal rows to the candidate scratch. Stops before appending a draft whose proposal
    // probability is below p_min; p_min <= 0 never stops. Returns false and clears `out` if a step fails or the
    // chain is not ready; the caller then runs a plain step.
    bool draft(int slot, int64_t n_done, int64_t next_pos, int k, std::span<const int32_t> tokens,
               std::span<const int32_t> pages, int state_slot, const kernels::SamplingParams& sampling,
               std::vector<int32_t>& out, std::span<const ModelRuntime> rts);

    // Warm-up only: runs the MTP block once on `plan`, using the trunk residual (or a zero h) as input.
    Status warm(const StepPlan& plan, bool zero_h, bool need_logits, bool write_draft_h,
                std::span<const ModelRuntime> rts);

    Status run_step(const StepPlan& plan, std::span<const float*> h_in, bool need_logits, bool write_draft_h,
                    int32_t* out_token, const SampleTarget* sample, std::span<const ModelRuntime> rts);

    std::vector<Rank> models_;     // from create()
    std::vector<RankState> ranks_; // from bind()
    std::vector<Slot> slots_;
    std::optional<gpu::PinnedBuffer> draft_id_;     // mapped-pinned, one int32
    std::optional<gpu::PinnedBuffer> draft_p_;      // mapped-pinned, one float (drawn token's proposal probability)
    std::optional<gpu::PinnedBuffer> draft_params_; // mapped-pinned, one SamplingParams
    std::optional<gpu::PinnedBuffer> draft_cands_;  // mapped-pinned, ids then q, [max_drafts, n_cand]
    std::optional<gpu::DeviceBuffer> draft_ws_;     // rank 0 draft-sampler workspace
    int32_t* cand_ids_ = nullptr;                   // mapped-pinned host view of draft_cands_
    float* cand_q_ = nullptr;                       // mapped-pinned host view of draft_cands_
    int hc_dim_ = 0;
    int short_tokens_ = 0; // the largest prefill chunk that still uses the fixed decode step buffers
    int max_drafts_ = 0;   // --spec-mtp-n-max
    float p_min_ = 0.0f;   // --spec-mtp-p-min
    int n_cand_ = 0;
    int n_vocab_ = 0;
    bool shared_rounds_ = false;
    std::vector<int32_t> drafted_; // propose()'s draft tokens
};

} // namespace am
