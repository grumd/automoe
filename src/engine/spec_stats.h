#pragma once

// Speculation counters per drafter: per request (logged at finish) and summed over the session.

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace am {

inline constexpr int kMaxDraftWidth = 16; // most drafts one verify round holds, any drafter

struct DraftStats {
    std::string_view name;  // the drafter's log name (static storage)
    uint64_t rounds = 0;    // verify rounds it drafted
    uint64_t drafts = 0;
    uint64_t accepted = 0;
    uint64_t not_ready = 0; // asked for drafts while it had no state to draft from
    uint64_t failed = 0;    // its draft call failed
    uint64_t gated = 0;     // it drafted, but every draft fell below its p_min
    double draft_ms = 0;    // host time in its draft calls, every attempt
    double verify_ms = 0;   // the verify steps of its rounds
    std::array<uint64_t, kMaxDraftWidth> accepted_at{}; // rounds accepting draft position i (prefix-inclusive)
};

struct SpecStats {
    uint64_t plain = 0;                 // rounds that ran as a plain W = 1 step
    std::vector<DraftStats> by_drafter; // cascade order

    // Zeroed counters for the same drafters.
    SpecStats fresh() const;
    SpecStats& operator+=(const SpecStats& o);
    uint64_t rounds() const; // verify rounds plus plain rounds
    uint64_t drafts() const;
    uint64_t accepted() const;
};

// "R rounds (P plain), D drafts, A accepted (x%), t tokens/round", then per drafter "; <name> rounds r, drafts d,
// accepted a, not ready n, failed f, gated g, draft x ms/round, verify y ms/round". Empty when no round ran.
std::string spec_stats_text(const SpecStats& st);
// Each drafter's acceptance per draft position, "mtp accept 68%/31%/12%" down to its deepest accepted one, for the
// drafters that verified a round. Empty when none did.
std::string spec_accept_text(const SpecStats& st);

} // namespace am
