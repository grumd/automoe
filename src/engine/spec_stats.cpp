#include "engine/spec_stats.h"

#include <format>

namespace am {

SpecStats SpecStats::fresh() const {
    SpecStats out;
    out.by_drafter.reserve(by_drafter.size());
    for (const DraftStats& d : by_drafter)
        out.by_drafter.push_back({.name = d.name});
    return out;
}

SpecStats& SpecStats::operator+=(const SpecStats& o) {
    plain += o.plain;
    if (by_drafter.size() < o.by_drafter.size())
        by_drafter.resize(o.by_drafter.size());
    for (size_t i = 0; i < o.by_drafter.size(); ++i) {
        DraftStats& d = by_drafter[i];
        const DraftStats& s = o.by_drafter[i];
        d.name = s.name;
        d.rounds += s.rounds;
        d.drafts += s.drafts;
        d.accepted += s.accepted;
        d.not_ready += s.not_ready;
        d.failed += s.failed;
        d.gated += s.gated;
        d.draft_ms += s.draft_ms;
        d.verify_ms += s.verify_ms;
        for (size_t j = 0; j < d.accepted_at.size(); ++j)
            d.accepted_at[j] += s.accepted_at[j];
    }
    return *this;
}

uint64_t SpecStats::rounds() const {
    uint64_t n = plain;
    for (const DraftStats& d : by_drafter)
        n += d.rounds;
    return n;
}

uint64_t SpecStats::drafts() const {
    uint64_t n = 0;
    for (const DraftStats& d : by_drafter)
        n += d.drafts;
    return n;
}

uint64_t SpecStats::accepted() const {
    uint64_t n = 0;
    for (const DraftStats& d : by_drafter)
        n += d.accepted;
    return n;
}

std::string spec_stats_text(const SpecStats& st) {
    const uint64_t rounds = st.rounds();
    if (rounds == 0)
        return {};
    const uint64_t drafts = st.drafts();
    const uint64_t accepted = st.accepted();
    const double pct = drafts > 0 ? 100.0 * double(accepted) / double(drafts) : 0.0;
    std::string out = std::format("{} rounds ({} plain), {} drafts, {} accepted ({:.1f}%), {:.2f} tokens/round", rounds,
                                  st.plain, drafts, accepted, pct, double(rounds + accepted) / double(rounds));
    for (const DraftStats& d : st.by_drafter) {
        const double per = d.rounds > 0 ? 1.0 / double(d.rounds) : 0.0;
        out += std::format("; {} rounds {}, drafts {}, accepted {}, not ready {}, failed {}, gated {}, draft {:.2f} "
                           "ms/round, verify {:.2f} ms/round",
                           d.name, d.rounds, d.drafts, d.accepted, d.not_ready, d.failed, d.gated, d.draft_ms * per,
                           d.verify_ms * per);
    }
    return out;
}

std::string spec_accept_text(const SpecStats& st) {
    std::string out;
    for (const DraftStats& d : st.by_drafter) {
        if (d.rounds == 0)
            continue;
        out += std::format("{}{} accept ", out.empty() ? "" : ", ", d.name);
        for (size_t i = 0; i < d.accepted_at.size(); ++i) {
            if (i > 0) {
                if (d.accepted_at[i] == 0)
                    break;
                out += '/';
            }
            out += std::format("{}%", 100 * d.accepted_at[i] / d.rounds);
        }
    }
    return out;
}

} // namespace am
