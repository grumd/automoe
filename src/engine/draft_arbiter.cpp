#include "engine/draft_arbiter.h"

#include "base/log.h"

#include <algorithm>
#include <array>
#include <format>
#include <utility>

namespace am {

namespace {

const char* step_name(TargetStep::Kind kind) {
    switch (kind) {
    case TargetStep::Kind::Prefill:
        return "prefill";
    case TargetStep::Kind::Decode:
        return "decode";
    case TargetStep::Kind::Accepted:
        return "accepted verify";
    case TargetStep::Kind::Verify:
        return "verify";
    }
    return "step";
}

} // namespace

Result<DraftArbiter> DraftArbiter::create(std::vector<std::unique_ptr<Drafter>> family, const DraftConfig* ngram) {
    DraftArbiter out;
    std::vector<std::unique_ptr<Drafter>> drafters;
    if (ngram != nullptr) {
        auto host = std::make_unique<NgramDrafter>(ngram->n_max);
        out.ngram_ = host.get();
        drafters.push_back(std::move(host));
    }
    for (std::unique_ptr<Drafter>& d : family)
        drafters.push_back(std::move(d));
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
    // The n-gram policy weighs windows up to the engine's verify width, whoever sets it.
    if (out.ngram_ != nullptr)
        out.ngram_->set_window(out.verify_width());
    return out;
}

bool DraftArbiter::can_batch() const {
    return !drafters_.empty() &&
           std::ranges::all_of(drafters_, [](const std::unique_ptr<Drafter>& d) { return d->supports_batched_propose(); });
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
    const size_t first = ngram_ != nullptr ? 1 : 0;
    return reqs_.size() > first ? reqs_[first].max_drafts + 1 : 2;
}

bool DraftArbiter::warm_verify_graphed() const {
    return drafters_.size() > (ngram_ != nullptr ? 1u : 0u);
}

std::string DraftArbiter::config_text() const {
    // The line keeps the layout the golden baseline records: the known kinds in a fixed order, each on or off, then
    // any other drafter.
    static constexpr std::array<std::pair<std::string_view, std::string_view>, 3> kLabels = {
        {{"mtp", "MTP"}, {"ngram", "n-gram"}, {"dflash", "dflash"}}};
    std::string out;
    const auto add = [&](std::string_view label, const Drafter* d) {
        out += std::format("{}{} {}", out.empty() ? "" : ", ", label,
                           d != nullptr ? std::format("on ({})", d->config_text()) : std::string("off"));
    };
    const auto find = [&](std::string_view name) -> const Drafter* {
        for (const std::unique_ptr<Drafter>& d : drafters_)
            if (d->name() == name)
                return d.get();
        return nullptr;
    };
    for (const auto& [name, label] : kLabels)
        add(label, find(name));
    for (const std::unique_ptr<Drafter>& d : drafters_)
        if (std::ranges::none_of(kLabels, [&](const auto& l) { return l.first == d->name(); }))
            add(d->name(), d.get());
    return out;
}

SpecStats DraftArbiter::new_stats() const {
    SpecStats st;
    for (const std::unique_ptr<Drafter>& d : drafters_)
        st.by_drafter.push_back({.name = d->name()});
    return st;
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
    t.shared_rounds = drafters_.size() > 1;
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

void DraftArbiter::after_step_batch(std::span<const TargetStep> steps) {
    if (steps.empty())
        return;
    const TargetStep::Kind kind = steps.front().kind;
    for (std::unique_ptr<Drafter>& d : drafters_)
        if (Status st = d->on_target_step_batch(steps); !st)
            log_warn("engine: {} batch update after a {} step failed: {}", d->name(), step_name(kind),
                     st.error().message);
}

DraftArbiter::Round DraftArbiter::propose(const DraftQuery& query, const DraftStaging& staging, SpecStats& stats) {
    Round round;
    const bool asked = query.seq >= 0 && query.max_k >= 1;
    size_t i = 0;
    if (ngram_ != nullptr) {
        if (asked) {
            const Stopwatch sw;
            const Proposal p = ngram_->propose(query, staging);
            stats.by_drafter[0].draft_ms += sw.elapsed_ms();
            if (p.outcome == DraftOutcome::Proposed && p.n > 0) {
                round.n = p.n;
                round.source = ngram_;
            }
        }
        i = 1;
    }
    // The round's clock starts after the n-gram drafter: a plain step's cost excludes it too.
    round.clock = Stopwatch{};
    for (; asked && i < drafters_.size() && round.n == 0; ++i) {
        DraftStats& ds = stats.by_drafter[i];
        const Stopwatch sw;
        const Proposal p = drafters_[i]->propose(query, staging);
        ds.draft_ms += sw.elapsed_ms();
        switch (p.outcome) {
        case DraftOutcome::Proposed:
            if (p.n > 0) {
                round.n = p.n;
                round.source = drafters_[i].get();
                round.index = i;
            }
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

std::vector<DraftArbiter::Round> DraftArbiter::propose_batch(std::span<const DraftQuery> queries,
                                                             std::span<const DraftStaging> stagings,
                                                             std::span<SpecStats*> stats) {
    const size_t n = queries.size();
    std::vector<Round> rounds(n);
    if (n == 0)
        return rounds;
    if (n == 1) {
        rounds[0] = propose(queries[0], stagings[0], *stats[0]);
        return rounds;
    }

    std::vector<uint8_t> asked(n, 0);
    for (size_t s = 0; s < n; ++s)
        asked[s] = (queries[s].seq >= 0 && queries[s].max_k >= 1) ? 1 : 0;

    size_t start_drafter = 0;
    if (ngram_ != nullptr) {
        for (size_t s = 0; s < n; ++s) {
            if (!asked[s])
                continue;
            const Stopwatch sw;
            const Proposal p = ngram_->propose(queries[s], stagings[s]);
            stats[s]->by_drafter[0].draft_ms += sw.elapsed_ms();
            if (p.outcome == DraftOutcome::Proposed && p.n > 0) {
                rounds[s].n = p.n;
                rounds[s].source = ngram_;
                rounds[s].index = 0;
            }
        }
        start_drafter = 1;
    }

    const Stopwatch round_clock;
    for (size_t s = 0; s < n; ++s)
        rounds[s].clock = round_clock;

    std::vector<size_t> active_idx;
    std::vector<DraftQuery> sub_q;
    std::vector<DraftStaging> sub_st;
    std::vector<Proposal> sub_out;
    active_idx.reserve(n);
    sub_q.reserve(n);
    sub_st.reserve(n);

    for (size_t di = start_drafter; di < drafters_.size(); ++di) {
        active_idx.clear();
        sub_q.clear();
        sub_st.clear();
        for (size_t s = 0; s < n; ++s) {
            if (asked[s] && rounds[s].n == 0) {
                active_idx.push_back(s);
                sub_q.push_back(queries[s]);
                sub_st.push_back(stagings[s]);
            }
        }
        if (active_idx.empty())
            break;
        sub_out.assign(active_idx.size(), {});
        const Stopwatch sw;
        drafters_[di]->propose_batch(sub_q, sub_st, sub_out);
        const double ms = sw.elapsed_ms();
        for (size_t k = 0; k < active_idx.size(); ++k) {
            const size_t s = active_idx[k];
            DraftStats& ds = stats[s]->by_drafter[di];
            ds.draft_ms += ms;
            const Proposal& p = sub_out[k];
            switch (p.outcome) {
            case DraftOutcome::Proposed:
                if (p.n > 0) {
                    rounds[s].n = p.n;
                    rounds[s].source = drafters_[di].get();
                    rounds[s].index = di;
                }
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
    }
    return rounds;
}

double DraftArbiter::end_round(const Round& round, int width, int n_accepted, double verify_ms, SpecStats& stats,
                               int batch_size) {
    if (round.source != nullptr) {
        DraftStats& ds = stats.by_drafter[round.index];
        ++ds.rounds;
        ds.drafts += uint64_t(std::max(0, round.n));
        ds.accepted += uint64_t(std::max(0, n_accepted - 1));
        ds.verify_ms += verify_ms;
        for (int i = 0; i < n_accepted - 1 && i < kMaxDraftWidth; ++i)
            ++ds.accepted_at[size_t(i)];
    } else {
        ++stats.plain;
    }
    const double round_ms = round.clock.elapsed_ms();
    if (ngram_ != nullptr && batch_size == 1 && round.source != nullptr)
        ngram_->observe_cost(width, round_ms);
    return round_ms;
}

void DraftArbiter::observe_plain(double step_ms) {
    if (ngram_ != nullptr)
        ngram_->observe_cost(1, step_ms);
}

} // namespace am
