#pragma once

// Prompt-lookup n-gram drafter (SuffixDrafter) and cost-based adaptive policy (DraftPolicy).
// Algorithms derived from Lowtide (commit 8e714fc, scheduler/ngram_spec.py, Apache-2.0).

#include <array>
#include <cstdint>
#include <span>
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

} // namespace am
