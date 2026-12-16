#include "engine/draft_arbiter.h"

#include "base/log.h"

#include <algorithm>
#include <utility>

namespace am {

namespace {

const char* step_name(TargetStep::Kind kind) {
    switch (kind) {
    case TargetStep::Kind::Prefill:
        return "prefill";
    case TargetStep::Kind::Decode:
        return "decode";
    case TargetStep::Kind::Verify:
        return "verify";
    }
    return "step";
}

} // namespace

Result<DraftArbiter> DraftArbiter::create(std::vector<std::unique_ptr<Drafter>> drafters) {
    DraftArbiter out;
    for (std::unique_ptr<Drafter>& d : drafters) {
        const DraftRequirements req = d->requirements();
        if (req.max_drafts < 1 || req.max_drafts > kMaxDraftWidth)
            return make_error("--spec {}: {} drafts per round, expected 1..{}", d->name(), req.max_drafts,
                              kMaxDraftWidth);
        if (!out.reqs_.empty() && req.verify != out.reqs_.front().verify)
            return make_error("--spec {} cannot be combined with {}", d->name(), out.drafters_.front()->name());
        out.reqs_.push_back(req);
        out.drafters_.push_back(std::move(d));
    }
    return out;
}

int DraftArbiter::verify_width() const {
    int w = 1;
    for (const DraftRequirements& r : reqs_)
        w = std::max(w, r.max_drafts + 1);
    return w;
}

bool DraftArbiter::block_verify() const {
    return !reqs_.empty() && reqs_.front().verify == VerifyMode::Block;
}

int DraftArbiter::min_logit_rows() const {
    int rows = 0;
    for (const DraftRequirements& r : reqs_)
        rows = std::max(rows, r.min_logit_rows);
    return rows;
}

size_t DraftArbiter::peer_broadcast_bytes() const {
    size_t bytes = 0;
    for (const DraftRequirements& r : reqs_)
        bytes = std::max(bytes, r.peer_broadcast_bytes);
    return bytes;
}

int DraftArbiter::warm_verify_width() const {
    return reqs_.empty() ? 2 : reqs_.front().max_drafts + 1;
}

bool DraftArbiter::warm_verify_graphed() const {
    return !drafters_.empty();
}

const Drafter* DraftArbiter::find(std::string_view name) const {
    for (const std::unique_ptr<Drafter>& d : drafters_)
        if (d->name() == name)
            return d.get();
    return nullptr;
}

void DraftArbiter::add_stats(SpecStats& stats) {
    stats_base_ = stats.by_drafter.size();
    for (const std::unique_ptr<Drafter>& d : drafters_)
        stats.by_drafter.push_back({.name = d->name()});
}

Result<size_t> DraftArbiter::reserve_fixed(const DraftCapacity& cap) {
    size_t total = 0;
    for (std::unique_ptr<Drafter>& d : drafters_) {
        AM_TRY(const size_t bytes, d->reserve_fixed(cap));
        total += bytes;
    }
    return total;
}

Status DraftArbiter::bind(const BoundTarget& target) {
    BoundTarget t = target;
    t.shared_rounds = target.shared_rounds || drafters_.size() > 1;
    for (std::unique_ptr<Drafter>& d : drafters_)
        AM_CHECK(d->bind(t));
    free_slots_.resize(size_t(target.max_seqs));
    for (int i = 0; i < target.max_seqs; ++i)
        free_slots_[size_t(i)] = target.max_seqs - 1 - i; // pop_back hands out 0, 1, ...
    return {};
}

Status DraftArbiter::warm_up(WarmPhase phase, const WarmInputs& in, std::span<const ModelRuntime> rts) {
    for (std::unique_ptr<Drafter>& d : drafters_)
        AM_CHECK(d->warm_up(phase, in, rts));
    return {};
}

int DraftArbiter::admit(int64_t cached_cells) {
    if (drafters_.empty() || free_slots_.empty())
        return -1;
    const int seq = free_slots_.back();
    free_slots_.pop_back();
    for (std::unique_ptr<Drafter>& d : drafters_) {
        if (Status st = d->on_admit(seq, cached_cells); !st) {
            log_warn("engine: {} could not start draft slot {}: {}", d->name(), seq, st.error().message);
            finish(seq);
            return -1;
        }
    }
    return seq;
}

void DraftArbiter::finish(int seq) {
    if (seq < 0)
        return;
    for (std::unique_ptr<Drafter>& d : drafters_)
        d->on_finish(seq);
    free_slots_.push_back(seq);
}

void DraftArbiter::after_step(const TargetStep& step) {
    if (step.seq < 0)
        return;
    for (std::unique_ptr<Drafter>& d : drafters_)
        if (Status st = d->on_target_step(step); !st)
            log_warn("engine: {} update after a {} step failed: {}", d->name(), step_name(step.kind),
                     st.error().message);
}

DraftArbiter::Round DraftArbiter::propose(const DraftQuery& query, const DraftStaging& staging, SpecStats& stats) {
    Round round;
    if (query.seq < 0 || query.max_k < 1)
        return round;
    for (size_t i = 0; i < drafters_.size() && round.n == 0; ++i) {
        DraftStats& ds = stats.by_drafter[stats_base_ + i];
        const Stopwatch sw;
        const Proposal p = drafters_[i]->propose(query, staging);
        ds.draft_ms += sw.elapsed_ms();
        switch (p.outcome) {
        case DraftOutcome::Proposed:
            round = {.n = p.n, .source = drafters_[i].get(), .stats_index = int(stats_base_ + i)};
            break;
        case DraftOutcome::NotReady:
            ++ds.not_ready;
            break;
        case DraftOutcome::Failed:
            ++ds.failed;
            break;
        case DraftOutcome::Gated:
            ++ds.gated;
            break;
        case DraftOutcome::None:
            break;
        }
    }
    return round;
}

} // namespace am
