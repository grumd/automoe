#pragma once

// The speculation cascade: the drafters in the order they are asked for a round, the draft slots they share, the
// verify shape they need, and their per-drafter stats.

#include "base/result.h"
#include "base/time.h"
#include "engine/spec_stats.h"
#include "model/drafter.h"

#include <cstddef>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace am {

class DraftArbiter {
public:
    DraftArbiter() = default; // speculation off
    // `drafters` in cascade order. Fails when they disagree on the verify mode or ask for an unusable width.
    static Result<DraftArbiter> create(std::vector<std::unique_ptr<Drafter>> drafters);

    bool active() const { return !drafters_.empty(); }
    int verify_width() const; // max(1, max_drafts + 1 over all drafters)
    bool block_verify() const;
    int min_logit_rows() const;
    size_t peer_broadcast_bytes() const;
    int warm_verify_width() const;    // the first drafter's window, else 2
    bool warm_verify_graphed() const; // a drafter exists
    const Drafter* find(std::string_view name) const;

    // Appends one stats entry per drafter to `stats` (cascade order); propose() counts into them from there.
    void add_stats(SpecStats& stats);
    Result<size_t> reserve_fixed(const DraftCapacity& cap);
    // Sets the shared-rounds flag and the slot free-list; `target.shared_rounds` is the caller's own share.
    Status bind(const BoundTarget& target);
    Status warm_up(WarmPhase phase, const WarmInputs& in, std::span<const ModelRuntime> rts);

    // A draft slot for a new sequence, -1 when none is free or a drafter could not start it.
    int admit(int64_t cached_cells);
    void finish(int seq);
    // Every drafter follows the step; a failure is logged and the sequence keeps decoding.
    void after_step(const TargetStep& step);

    struct Round {
        int n = 0;
        const Drafter* source = nullptr;
        int stats_index = -1; // SpecStats::by_drafter index of the source
    };
    // Asks each drafter in order until one stages drafts, counting attempts and their host time into `stats`.
    Round propose(const DraftQuery& query, const DraftStaging& staging, SpecStats& stats);

private:
    std::vector<std::unique_ptr<Drafter>> drafters_;
    std::vector<DraftRequirements> reqs_;
    std::vector<int> free_slots_;
    size_t stats_base_ = 0;
};

} // namespace am
