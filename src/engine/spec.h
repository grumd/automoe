#pragma once

// Prompt-lookup n-gram drafter (SuffixDrafter), cost-based adaptive policy (DraftPolicy), and the engine's own
// drafter over both (NgramDrafter). Algorithms derived from Lowtide (commit 8e714fc, scheduler/ngram_spec.py,
// Apache-2.0).

#include "model/drafter.h"

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace am {

// Prompt-lookup drafter over one sequence's token history.
// Indexes trigrams in a linked list of previous end positions; propose() walks the 4 most recent
// matches, extends backwards up to max_match tokens, and continues the longest match (>= min_match).
class SuffixDrafter {
public:
    static constexpr int kWays = 4;
    static constexpr int kMinMatch = 3;
    static constexpr int kMaxMatch = 64;

    struct Proposal {
        std::vector<int32_t> drafts;
        int match_len = 0;
    };

    void append(std::span<const int32_t> tokens);
    void append(int32_t token);
    Proposal propose(int max_k) const;
    size_t size() const { return hist_.size(); }

private:
    static uint64_t trigram_key(int32_t a, int32_t b, int32_t c) {
        return ((uint64_t(uint32_t(a) & 0xFFFFFu) << 20) | uint64_t(uint32_t(b) & 0xFFFFFu)) << 20 |
               uint64_t(uint32_t(c) & 0xFFFFFu);
    }

    std::vector<int32_t> hist_;
    std::vector<int32_t> prev_;
    std::unordered_map<uint64_t, int32_t> head_;
};

// Decides whether an n-gram verify window pays against a plain decode step by comparing
// expected committed tokens per ms: E(k) / cost(k + 1) vs (1 / cost(1)) * (1 + margin).
class DraftPolicy {
public:
    static constexpr int kMaxWidth = 16; // max W = k + 1

    explicit DraftPolicy(int max_t = kMaxWidth, double margin = 0.03);

    // Returns how many drafts k in [0, min(k_avail, max_t - 1)] to verify (0 = skip n-gram).
    int choose(int k_avail, int match_len);
    // Records a measured round (t > 1) or plain step (t == 1) duration in ms.
    void observe_cost(int t, double ms);
    // Records the outcome of a verified n-gram round.
    void observe_round(int drafts, int accepted, int match_len);

    double cost_ms(int t) const;
    double rate(int match_len) const;

private:
    static int bucket(int match_len);

    int max_t_ = kMaxWidth;
    double margin_ = 0.03;
    std::array<double, kMaxWidth + 1> cost_{};
    std::array<double, kMaxWidth + 1> cost_n_{};
    std::array<int, kMaxWidth + 1> tried_{};
    std::array<int, kMaxWidth + 1> warm_{};
    std::array<double, 4> ok_{};
    std::array<double, 4> bad_{};
};

// The engine's own drafter (--spec ngram): prompt lookup over each draft slot's token history, verified only when
// DraftPolicy expects the window to pay. It drafts first in the cascade, before the round clock starts.
class NgramDrafter final : public Drafter {
public:
    explicit NgramDrafter(int n_max);

    std::string_view name() const override { return "ngram"; }
    std::string config_text() const override;
    DraftRequirements requirements() const override;
    Status bind(const BoundTarget& target) override; // one history per draft slot
    Status on_admit(int seq, int64_t cached_cells) override;
    Status on_target_step(const TargetStep& step) override; // its own verified rounds teach the policy
    bool supports_batched_propose() const override { return true; }
    // Syncs the slot's history with the tokens, then drafts up to the query's max_k (the verify window, not n_max).
    Proposal propose(const DraftQuery& query, const DraftStaging& staging) override;
    void on_finish(int seq) override;

    // The policy's window is the engine's verify width, shared with the other drafters.
    void set_window(int verify_width);
    // A measured plain step (width 1) or verify round.
    void observe_cost(int width, double ms);

private:
    struct Slot {
        SuffixDrafter history;
        int match_len = 0; // of the slot's last staged proposal
    };

    int max_drafts_ = 1;
    DraftPolicy policy_;
    std::vector<Slot> slots_;
};

} // namespace am
