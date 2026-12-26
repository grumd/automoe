#pragma once

// The speculation cascade: the engine's n-gram drafter, then the family's drafters in the order they are asked for a
// round; the draft slots they share, the verify shape they need, and their per-drafter stats.

#include "base/result.h"
#include "base/time.h"
#include "engine/spec.h"
#include "engine/spec_stats.h"
#include "model/drafter.h"

#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace am {

class DraftArbiter {
public:
    DraftArbiter() = default; // speculation off
    // `family` in the loader's cascade order, after the n-gram drafter when `ngram` is set. Fails when the drafters
    // disagree on the verify mode or ask for an unusable width.
    static Result<DraftArbiter> create(std::vector<std::unique_ptr<Drafter>> family, const DraftConfig* ngram);

    bool active() const { return !drafters_.empty(); }
    bool can_batch() const;
    int verify_width() const; // max(1, max_drafts + 1 over all drafters)
    bool block_verify() const;
    int min_logit_rows() const;
    size_t peer_broadcast_bytes() const;
    int warm_verify_width() const;    // the first family drafter's window, else 2
    bool warm_verify_graphed() const; // a family drafter exists
    // The drafters' settings for the startup line.
    std::string config_text() const;

    // Zeroed stats, one entry per drafter in cascade order.
    SpecStats new_stats() const;
    Result<size_t> reserve_fixed(const DraftCapacity& cap);
    // Sets the shared-rounds flag and the slot free-list.
    Status bind(const BoundTarget& target);
    Status warm_up(WarmPhase phase, const WarmInputs& in, std::span<const ModelRuntime> rts);

    // A draft slot for a new sequence, -1 when none is free or a drafter could not start it.
    int admit(int64_t cached_cells);
    void finish(int seq);
    // Every drafter follows the step; a failure is logged and the sequence keeps decoding.
    void after_step(const TargetStep& step);
    void after_step_batch(std::span<const TargetStep> steps);

    struct Round {
        int n = 0;
        const Drafter* source = nullptr;
        size_t index = 0; // the source's SpecStats::by_drafter entry
        Stopwatch clock;  // started after the n-gram drafter: its cost model times the rest of the round
    };
    // Asks each drafter in order until one stages drafts, counting attempts and their host time into `stats`.
    Round propose(const DraftQuery& query, const DraftStaging& staging, SpecStats& stats);
    std::vector<Round> propose_batch(std::span<const DraftQuery> queries, std::span<const DraftStaging> stagings,
                                     std::span<SpecStats*> stats);
    // Counts a verified round of `width` tokens that committed `n_accepted`; returns the round's time.
    double end_round(const Round& round, int width, int n_accepted, double verify_ms, SpecStats& stats,
                     int batch_size = 1);
    // A served single-sequence plain decode step's time (the n-gram cost model's width 1).
    void observe_plain(double step_ms);

private:
    std::vector<std::unique_ptr<Drafter>> drafters_; // the n-gram drafter first
    std::vector<DraftRequirements> reqs_;
    NgramDrafter* ngram_ = nullptr; // typed: the arbiter built it
    std::vector<int> free_slots_;
};

} // namespace am
