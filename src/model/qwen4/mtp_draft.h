#pragma once

#include "base/result.h"
#include "gpu/memory.h"
#include "kernels/sampler.h"
#include "model/qwen4/qwen4.h"

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace am {

// The Qwen4 MTP block's per-sequence draft chain: the trunk-residual history, how much of the MTP block's own QSA
// KV is written, and the draft scratch. The engine owns one pool and keeps only the policy (when and how many
// tokens to draft); this class keeps the chain consistent across the tensor-parallel ranks.
class MtpDraft {
public:
    // One rank's model and stream. The runtime is passed per call: the engine rebuilds it after the elastic memory
    // plan is final, and this object must not hold a runtime across plan changes.
    struct Rank {
        Qwen4* model = nullptr;
        gpu::Stream* stream = nullptr;
        int device = 0;
    };

    // One draft round's proposal. `tokens` are the draft ids; `cand_ids`/`cand_q` are mapped-pinned host memory,
    // row-major [tokens.size(), n_cand], valid until the next draft() call. Greedy drafts carry a one-hot q.
    struct Proposal {
        std::vector<int32_t> tokens;
        int gated = 0; // drafts sampled and dropped because their probability was below p_min
        const int32_t* cand_ids = nullptr;
        const float* cand_q = nullptr;
        int n_cand = 0;
    };

    // Allocates `max_seqs` chains, the residual scratch and the rank-0 proposal scratch on every rank.
    // `short_tokens` is the largest prefill chunk that still uses the fixed decode step buffers (the model's decode
    // token limit); `max_drafts` bounds the drafts per round (`--spec-mtp-n-max`).
    static Result<MtpDraft> create(std::vector<Rank> ranks, int max_seqs, int short_tokens, int max_drafts);
    MtpDraft(MtpDraft&&) noexcept;
    MtpDraft& operator=(MtpDraft&&) noexcept;
    ~MtpDraft();

    // A chain for one sequence. `kv_len` is the MTP QSA KV cells already valid, which a prefix-cache hit restores.
    // Returns -1 when every slot is in use.
    int acquire(int64_t kv_len);
    void release(int slot);
    // The residual history is valid, so a draft can start from it.
    bool ready(int slot) const;
    // A batched decode step wrote no MTP residual history: drop it.
    void invalidate(int slot);

    // After a prefill chunk of `n` tokens from `start` (the chunk's plan), populate the MTP KV and move the
    // residual history to the chunk's last two positions.
    Status after_prefill(int slot, const StepPlan& chunk, int64_t start, int n, std::span<const ModelRuntime> rts);

    // After a plain W=1 decode step, move the residual history forward.
    void after_decode(int slot, std::span<const ModelRuntime> rts);

    // After a plain W=1 decode step at cell `p` (the token the trunk just consumed), whose temporal IMROPE position
    // is `pos`, move the residual history forward and run the MTP block over that token, so the chain stays at
    // n_done. An n-gram round cannot rebuild a chain that is more than one position behind, so with n-gram drafts
    // on, plain steps must not let it drift. Generated text is one position per cell, so the catch-up at p - 1 is at
    // pos - 1.
    Status after_plain(int slot, int64_t p, int64_t pos, std::span<const int32_t> tokens,
                       std::span<const int32_t> pages, int state_slot, std::span<const ModelRuntime> rts);

    // After a verify step that committed `L` tokens from cell `C` (whose first token's position is `pos`), move the
    // residual history forward, clamp the MTP KV, and fill the MTP KV for the tokens an n-gram round committed.
    Status after_verify(int slot, int L, int64_t C, int64_t pos, std::span<const int32_t> tokens,
                        std::span<const int32_t> drafts, bool from_ngram, std::span<const int32_t> pages,
                        int state_slot, std::span<const ModelRuntime> rts);

    // Runs up to `k` draft steps from cell `n_done` (whose token's position is `next_pos`), appending the sampled
    // tokens and their proposal q to `out`. Stops before appending a draft whose proposal probability is below
    // `p_min`; `p_min <= 0` never stops. Returns false and clears `out` if a step fails or the chain is
    // not ready; the caller then runs a plain step.
    bool draft(int slot, int64_t n_done, int64_t next_pos, int k, std::span<const int32_t> tokens,
               std::span<const int32_t> pages, int state_slot, const kernels::SamplingParams& sampling, float p_min,
               Proposal& out, std::span<const ModelRuntime> rts);

    // Warm-up only: runs the MTP block once on `plan`, using the trunk residual (or a zero h) as input. Touches no
    // chain state.
    Status warm_up(const StepPlan& plan, bool zero_h, bool need_logits, bool write_draft_h,
                   std::span<const ModelRuntime> rts);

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

    Status run_step(const StepPlan& plan, std::span<const float*> h_in, bool need_logits, bool write_draft_h,
                    int32_t* out_token, const SampleTarget* sample, std::span<const ModelRuntime> rts);

    std::vector<RankState> ranks_;
    std::vector<Slot> slots_;
    std::optional<gpu::PinnedBuffer> draft_id_;     // mapped-pinned, one int32
    std::optional<gpu::PinnedBuffer> draft_p_;      // mapped-pinned, one float (drawn token's proposal probability)
    std::optional<gpu::PinnedBuffer> draft_params_; // mapped-pinned, one SamplingParams
    std::optional<gpu::PinnedBuffer> draft_cands_;  // mapped-pinned, ids then q, [max_drafts, n_cand]
    std::optional<gpu::DeviceBuffer> draft_ws_;     // rank 0 draft-sampler workspace
    int32_t* cand_ids_ = nullptr;                   // mapped-pinned host view of draft_cands_
    float* cand_q_ = nullptr;                       // mapped-pinned host view of draft_cands_
    int hc_dim_ = 0;
    int short_tokens_ = 0;
    int max_drafts_ = 0;
    int n_cand_ = 0;
    int n_vocab_ = 0;
    uint64_t used_ = 0;
};

} // namespace am
