#include "engine/spec.h"

#include <doctest.h>

#include <vector>

namespace {

using namespace am;

TEST_CASE("SuffixDrafter: trigram match, longest wins, tie breaks to most recent") {
    SuffixDrafter d;
    d.append(std::vector<int32_t>{10, 20, 30, 40, 50, 60});
    CHECK(d.propose(4).drafts.empty());

    // Exact 3-token suffix match -> continues with {40, 50, 60}.
    d.append(std::vector<int32_t>{99, 10, 20, 30});
    auto p1 = d.propose(3);
    CHECK(p1.match_len == 3);
    CHECK(p1.drafts == std::vector<int32_t>{40, 50, 60});

    // Add a longer match later; longest match must win.
    d.append(std::vector<int32_t>{77, 10, 20, 30, 40, 88});
    d.append(std::vector<int32_t>{99, 10, 20, 30, 40});
    auto p2 = d.propose(2);
    CHECK(p2.match_len == 4);
    CHECK(p2.drafts == std::vector<int32_t>{88, 99});
}

TEST_CASE("DraftPolicy: accepts profitable windows and rejects slow ones") {
    DraftPolicy pol(8, 0.03);
    // Warm up plain step cost = 10 ms, verify W=4 cost = 15 ms (3 drafts -> ~2.6 expected tokens / 15 ms > 1 / 10 ms).
    for (int i = 0; i < 6; ++i) {
        pol.observe_cost(1, 10.0);
        pol.observe_cost(4, 15.0);
    }
    const int k = pol.choose(3, 12);
    CHECK(k == 3);

    // If verify W=4 is very slow (50 ms) and acceptance is low, policy rejects it.
    DraftPolicy slow_pol(8, 0.03);
    for (int i = 0; i < 6; ++i) {
        slow_pol.observe_cost(1, 10.0);
        slow_pol.observe_cost(4, 50.0);
    }
    for (int i = 0; i < 20; ++i)
        slow_pol.observe_round(3, 0, 4);
    CHECK(slow_pol.choose(3, 4) == 0);
}

} // namespace
