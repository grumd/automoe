#pragma once

#include "base/result.h"
#include "gpu/memory.h"
#include "kernels/sampler.h"
#include "model/drafter.h"
#include "model/qwen4/qwen4.h"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace am {

// The Qwen4 MTP block drafter (--spec mtp): per draft slot, the trunk-residual history, how much of the MTP block's
// own QSA KV is written, and the batched draft scratch, kept consistent across the tensor-parallel ranks. The MTP KV
// lives in the target's KvPool. Runtimes are passed per call: the engine rebuilds them as its memory plan changes.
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
    Status on_target_step_batch(std::span<const TargetStep> steps) override;
    bool supports_batched_propose() const override { return true; }
    Proposal propose(const DraftQuery& query, const DraftStaging& staging) override;
    void propose_batch(std::span<const DraftQuery> queries, std::span<const DraftStaging> stagings,
                       std::span<Proposal> out) override;
    void on_finish(int seq) override;

private:
    // One batched draft step's sampling: per-sequence params and where proposals land (mapped-pinned).
    struct SampleTarget {
        const kernels::SamplingParams* params = nullptr; // device-visible [n_seqs]
        float* p = nullptr;                              // device-visible [n_seqs] (null when p_min <= 0)
        int32_t* cand_ids = nullptr;                     // device-visible [n_seqs, n_cand]
        float* cand_q = nullptr;                         // device-visible [n_seqs, n_cand]
    };
    struct Slot {
        int64_t kv_len = 0;    // MTP QSA KV cells written for [0, kv_len)
        bool has_h = false;    // h(slot) holds the trunk residual at n_done - 1
        bool has_prev = false; // prev_h(slot) holds the trunk residual at n_done - 2
    };
    static constexpr int64_t kShortGraphContext = 65536;
    struct GraphKey {
        std::array<const void*, 2> k_base{};
        std::array<const void*, 2> tier_k_base{};
        std::array<const void*, 2> side_raw_base{};
        std::array<const void*, 2> side_pool_base{};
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
        gpu::DeviceBuffer seq_h;      // [max_seqs, hc_dim]
        gpu::DeviceBuffer prev_h;     // [max_seqs, hc_dim]
        gpu::DeviceBuffer draft_in_h; // [max_seqs, hc_dim] fixed input buffer for batched/graphed steps
        gpu::DeviceBuffer draft_h;    // [max_seqs, hc_dim] fixed output buffer for batched/graphed steps
        gpu::DeviceBuffer zero_h;     // [hc_dim]
        gpu::DeviceBuffer short_h;    // [short_tokens, hc_dim]
        std::vector<GraphBucket> graphs; // [(n_seqs - 1) * graph_buckets_.size() + bucket_idx]
    };

    MtpDraft() = default;

    bool valid(int slot) const { return slot >= 0 && slot < int(slots_.size()); }
    bool valid_rts(std::span<const ModelRuntime> rts) const { return rts.size() == ranks_.size(); }
    float* h(size_t r, int slot) const { return static_cast<float*>(ranks_[r].seq_h.data()) + size_t(slot) * hc_dim_; }
    float* prev_h(size_t r, int slot) const {
        return static_cast<float*>(ranks_[r].prev_h.data()) + size_t(slot) * hc_dim_;
    }
    bool ready(int slot) const { return valid(slot) && slots_[size_t(slot)].has_h; }

    Status after_prefill(int slot, const StepPlan& chunk, int64_t start, int n, std::span<const ModelRuntime> rts);
    Status after_decode_batch(std::span<const TargetStep> steps);
    Status after_verify_batch(std::span<const TargetStep> steps);

    Status warm(const StepPlan& plan, bool zero_h, bool need_logits, bool write_draft_h,
                std::span<const ModelRuntime> rts);

    Status run_step(const StepPlan& plan, std::span<const float*> h_in, bool need_logits, bool write_draft_h,
                    int32_t* out_tokens, const SampleTarget* sample, std::span<const ModelRuntime> rts,
                    bool allow_graph = true);
    void sync_graph_key(std::span<const ModelRuntime> rts);
    Status ensure_graph(int n_seqs, size_t bucket_idx, bool need_logits, std::span<const ModelRuntime> rts);

    std::vector<Rank> models_;     // from create()
    std::vector<RankState> ranks_; // from bind()
    std::vector<Slot> slots_;
    std::optional<gpu::PinnedBuffer> draft_id_;     // mapped-pinned [max_seqs] int32
    std::optional<gpu::PinnedBuffer> draft_p_;      // mapped-pinned [max_seqs] float
    std::optional<gpu::PinnedBuffer> draft_params_; // mapped-pinned [max_seqs] SamplingParams
    std::optional<gpu::PinnedBuffer> step_cands_;   // mapped-pinned [max_seqs, n_cand] ids then q
    std::optional<gpu::DeviceBuffer> draft_ws_;     // rank 0 draft-sampler workspace
    const int32_t* step_cand_ids_host_ = nullptr;
    const float* step_cand_q_host_ = nullptr;
    int32_t* step_cand_ids_dev_ = nullptr;
    float* step_cand_q_dev_ = nullptr;
    GraphKey graph_key_{};
    std::vector<int64_t> graph_buckets_;
    int max_seqs_ = 1;
    int hc_dim_ = 0;
    int short_tokens_ = 0; // the largest prefill chunk that still uses the fixed decode step buffers
    int max_drafts_ = 0;   // --spec-mtp-n-max
    float p_min_ = 0.0f;   // --spec-mtp-p-min
    int n_cand_ = 0;
    int n_vocab_ = 0;
    bool shared_rounds_ = false;
};

} // namespace am
