#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "model/drafter.h"
#include "model/qwen4/dflash_draft.h"
#include "model/qwen4/dflash_weights.h"
#include "model/qwen4/qwen4.h"

#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace am {

// The DFlash2 block drafter (--spec dflash): its own GGUF's weights, per-slot KV ring and scratch on rank 0, fed by
// the target's tap rows and projecting through the target's LM head (both halves in TP=2).
class DflashDrafter final : public Drafter {
public:
    // Loads `cfg.model`, checks it against the target (`target_gguf`, rank 0 `target`, rank 1 `peer` or null) and
    // enables the target taps on rank 0. Runs before the target's reserve(): the taps join its dense bytes.
    static Result<std::unique_ptr<DflashDrafter>> create(const GgufModel& target_gguf, const DraftConfig& cfg,
                                                         Qwen4& target, Qwen4* peer, int device);

    std::string_view name() const override { return "dflash"; }
    std::string config_text() const override;
    DraftRequirements requirements() const override;
    Result<size_t> reserve_fixed(const DraftCapacity& cap) override;
    Status bind(const BoundTarget& target) override;
    Status on_admit(int seq, int64_t cached_cells) override;
    Status on_target_step(const TargetStep& step) override;
    bool supports_batched_propose() const override { return true; }
    Proposal propose(const DraftQuery& query, const DraftStaging& staging) override;
    void on_finish(int seq) override { (void)seq; }

private:
    DflashDrafter(DflashDraft draft, Qwen4& target, Qwen4* peer, int device, const DraftConfig& cfg);
    int max_drafts() const;

    DflashDraft draft_; // outlives model_, which reads its weights
    Qwen4* target_ = nullptr;
    Qwen4* peer_ = nullptr;
    int device_ = 0;
    int n_max_ = 0;
    float p_min_ = 0.0f;
    std::optional<DflashModel> model_;
    gpu::Stream* stream_ = nullptr; // rank 0's step stream
};

} // namespace am
