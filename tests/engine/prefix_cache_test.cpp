// PrefixCache without a GPU: matching, page and slot ownership on insert, coupled eviction, locks,
// keep_requests, the snapshot cap and branching prompts. Pages hold 4 tokens here to keep the token lists short.
#include "engine/prefix_cache.h"

#include <algorithm>
#include <doctest.h>
#include <map>
#include <random>
#include <set>
#include <vector>

using am::PrefixCache;

namespace {

constexpr int kPage = 4;

// Tokens base, base + 1, ... with token `i` replaced by `diff` when diff_at == i.
std::vector<int32_t> toks(int n, int base = 100, int diff_at = -1, int32_t diff = -1) {
    std::vector<int32_t> t;
    for (int i = 0; i < n; ++i)
        t.push_back(i == diff_at ? diff : int32_t(base + i));
    return t;
}

std::vector<int32_t> ids(int first, int n) {
    std::vector<int32_t> v;
    for (int i = 0; i < n; ++i)
        v.push_back(first + i);
    return v;
}

std::vector<int32_t> sorted(std::vector<int32_t> v) {
    std::ranges::sort(v);
    return v;
}

// Inserts without keeping a lock.
PrefixCache::Inserted put(PrefixCache& c, const std::vector<int32_t>& t, const std::vector<int32_t>& pages, int slot,
                          PrefixCache::Evicted* released = nullptr) {
    PrefixCache::Node* lock = nullptr;
    PrefixCache::Inserted r = c.insert(t, pages, slot, lock);
    PrefixCache::Evicted e = c.release(lock);
    if (released != nullptr)
        *released = e;
    c.check();
    return r;
}

} // namespace

TEST_CASE("prefix cache: match finds the deepest snapshot at a page boundary before the last prompt token") {
    PrefixCache c(kPage, 8, 4);
    SUBCASE("no hit in an empty tree") {
        const PrefixCache::Match m = c.match(toks(20));
        CHECK(m.tokens == 0);
        CHECK(m.lock == nullptr);
        CHECK(m.snapshot_slot == -1);
        CHECK(m.pages.empty());
    }
    put(c, toks(8), ids(10, 2), 0);  // snapshot at 8
    put(c, toks(16), ids(20, 4), 1); // and at 16: the tree takes pages 22, 23

    SUBCASE("the n_prompt - 1 rule") {
        PrefixCache::Match m = c.match(toks(8)); // the snapshot at 8 would leave nothing to prefill
        CHECK(m.tokens == 0);
        m = c.match(toks(9));
        CHECK(m.tokens == 8);
        CHECK(m.snapshot_slot == 0);
        CHECK(m.pages == ids(10, 2));
        c.release(m.lock);
        m = c.match(toks(16));
        CHECK(m.tokens == 8);
        c.release(m.lock);
        m = c.match(toks(17));
        CHECK(m.tokens == 16);
        CHECK(m.snapshot_slot == 1);
        CHECK(m.pages == std::vector<int32_t>{10, 11, 22, 23});
        c.release(m.lock);
    }
    SUBCASE("a partial page or a different token stops the match at the last whole node") {
        CHECK(c.match(toks(3)).tokens == 0);
        CHECK(c.match(toks(20, 100, 1, 7)).tokens == 0);     // differs inside the first page
        PrefixCache::Match m = c.match(toks(20, 100, 9, 7)); // differs inside page 3: back to 8
        CHECK(m.tokens == 8);
        c.release(m.lock);
        m = c.match(toks(14)); // stops inside the node [8, 16)
        CHECK(m.tokens == 8);
        c.release(m.lock);
    }
    SUBCASE("an exact page boundary of the prompt") {
        PrefixCache::Match m = c.match(toks(12));
        CHECK(m.tokens == 8);
        c.release(m.lock);
    }
    c.check();
}

TEST_CASE("prefix cache: insert takes only the pages and the snapshot the tree doesn't have") {
    PrefixCache c(kPage, 8, 4);
    PrefixCache::Inserted r = put(c, toks(8), ids(10, 2), 0);
    CHECK(r.shared_tokens == 0);
    CHECK(r.took_slot);
    CHECK(c.pages() == 2);
    CHECK(c.snapshots() == 1);

    // A request computed [0, 12) on its own pages 20..22: pages 20 and 21 duplicate the tree's and stay the caller's.
    r = put(c, toks(12), ids(20, 3), 1);
    CHECK(r.shared_tokens == 8);
    CHECK(r.took_slot);
    CHECK(c.pages() == 3);
    CHECK(c.max_page() == 22);

    // Dedup: a snapshot at 12 exists, so the caller keeps its slot (and every page).
    r = put(c, toks(12), ids(30, 3), 2);
    CHECK(r.shared_tokens == 12);
    CHECK(!r.took_slot);
    CHECK(c.snapshots() == 2);
    CHECK(c.max_slot() == 1);

    // An insert ending inside a node splits it and puts its snapshot at the split.
    PrefixCache c2(kPage, 8, 4);
    put(c2, toks(16), ids(0, 4), 0);
    r = put(c2, toks(8), ids(10, 2), 1);
    CHECK(r.shared_tokens == 8);
    CHECK(r.took_slot);
    CHECK(c2.pages() == 4);
    PrefixCache::Match m = c2.match(toks(9));
    CHECK(m.tokens == 8);
    CHECK(m.snapshot_slot == 1);
    CHECK(m.pages == ids(0, 2));
    c2.release(m.lock);

    // The caller's lock moves to the inserted node, deeper down the same path.
    PrefixCache c3(kPage, 8, 4);
    m = c3.match(toks(30));
    PrefixCache::Node* lock = m.lock;
    CHECK(lock == nullptr);
    c3.insert(toks(8), ids(0, 2), 0, lock);
    PrefixCache::Node* first = lock;
    c3.insert(toks(16), ids(0, 4), 1, lock);
    CHECK(lock != first);
    CHECK(c3.evict_lru().empty()); // the whole path is locked
    c3.check();
    c3.release(lock);
    c3.check();
}

TEST_CASE("prefix cache: coupled eviction leaves no leaf without a snapshot and returns every id once") {
    PrefixCache c(kPage, 8, 4);
    put(c, toks(8), ids(0, 2), 0);
    put(c, toks(16), ids(0, 4), 1);
    put(c, toks(16, 100, 9, 7), ids(10, 4), 2); // branch at 8: pages 12, 13
    CHECK(c.pages() == 6);

    std::vector<int32_t> pages;
    std::vector<int> slots;
    for (;;) {
        const PrefixCache::Evicted e = c.evict_lru();
        c.check();
        if (e.empty())
            break;
        pages.insert(pages.end(), e.pages.begin(), e.pages.end());
        slots.insert(slots.end(), e.slots.begin(), e.slots.end());
    }
    CHECK(sorted(pages) == std::vector<int32_t>{0, 1, 2, 3, 12, 13});
    std::ranges::sort(slots);
    CHECK(slots == std::vector<int>{0, 1, 2});
    CHECK(c.pages() == 0);
    CHECK(c.snapshots() == 0);

    SUBCASE("an internal snapshot dropped by the cap goes alone, and its KV with the last leaf below it") {
        PrefixCache t(kPage, 1, 4);
        PrefixCache::Evicted e;
        put(t, toks(8), ids(0, 2), 0);
        put(t, toks(16), ids(0, 4), 1, &e);
        CHECK(t.snapshots() == 1);
        CHECK(t.pages() == 4);
        e = t.evict_lru();
        CHECK(sorted(e.pages) == ids(0, 4));
        CHECK(e.slots == std::vector<int>{1});
        t.check();
    }
}

TEST_CASE("prefix cache: locked paths are never evicted") {
    PrefixCache c(kPage, 8, 4);
    put(c, toks(8), ids(0, 2), 0);
    put(c, toks(16), ids(0, 4), 1);
    PrefixCache::Match m = c.match(toks(10)); // locks the node at 8, not its child
    REQUIRE(m.tokens == 8);
    c.admitted(m.lock);
    PrefixCache::Evicted e = c.evict_lru();
    CHECK(sorted(e.pages) == ids(2, 2)); // the child [8, 16)
    CHECK(c.evict_lru().empty());
    CHECK(c.evict_cold().empty());
    c.check();
    c.release(m.lock);
    e = c.evict_lru();
    CHECK(sorted(e.pages) == ids(0, 2));
    c.check();
}

TEST_CASE("prefix cache: keep_requests, LRU order and the snapshot cap") {
    SUBCASE("leaves outside the last keep_requests admissions go first, then least recently used") {
        PrefixCache c(kPage, 8, 2);
        for (int i = 0; i < 3; ++i) { // X, Y, Z, one admission each
            c.admitted(nullptr);
            put(c, toks(8, 100 * (i + 1)), ids(10 * i, 2), i);
        }
        // Use X again without an admission: it is the most recently used, but still cold.
        PrefixCache::Match m = c.match(toks(9, 100));
        REQUIRE(m.tokens == 8);
        c.release(m.lock);
        PrefixCache::Evicted e = c.evict_lru();
        CHECK(e.slots == std::vector<int>{0});
        e = c.evict_lru();
        CHECK(e.slots == std::vector<int>{1}); // Y is warm now, but used before Z
        e = c.evict_lru();
        CHECK(e.slots == std::vector<int>{2});
    }
    SUBCASE("evict_cold drops exactly what none of the last keep_requests admissions touched") {
        PrefixCache c(kPage, 8, 2);
        for (int i = 0; i < 3; ++i) {
            c.admitted(nullptr);
            put(c, toks(8, 100 * (i + 1)), ids(10 * i, 2), i);
        }
        // An admission matching X makes it warm again; Y falls out of the window.
        PrefixCache::Match m = c.match(toks(9, 100));
        c.admitted(m.lock);
        c.release(m.lock);
        const PrefixCache::Evicted e = c.evict_cold();
        CHECK(e.slots == std::vector<int>{1});
        CHECK(sorted(e.pages) == ids(10, 2));
        CHECK(c.snapshots() == 2);
        c.check();
    }
    SUBCASE("past the cap the least recently used snapshot goes") {
        PrefixCache c(kPage, 2, 4);
        PrefixCache::Evicted e;
        put(c, toks(8, 100), ids(0, 2), 0, &e);
        put(c, toks(8, 200), ids(10, 2), 1, &e);
        PrefixCache::Node* lock = nullptr;
        PrefixCache::Inserted r = c.insert(toks(8, 300), ids(20, 2), 2, lock);
        CHECK(r.evicted.slots == std::vector<int>{0});
        CHECK(sorted(r.evicted.pages) == ids(0, 2));
        CHECK(c.snapshots() == 2);
        c.release(lock);
        c.check();
    }
    SUBCASE("a lock keeps its snapshot past the cap until it is released") {
        PrefixCache c(kPage, 1, 4);
        PrefixCache::Node* a = nullptr;
        PrefixCache::Node* b = nullptr;
        c.insert(toks(8, 100), ids(0, 2), 0, a);
        const PrefixCache::Inserted r = c.insert(toks(8, 200), ids(10, 2), 1, b);
        CHECK(r.evicted.empty());
        CHECK(c.snapshots() == 2);
        c.check();
        PrefixCache::Evicted e = c.release(a); // a is now the least recently used unlocked snapshot
        CHECK(e.slots == std::vector<int>{0});
        CHECK(c.snapshots() == 1);
        e = c.release(b);
        CHECK(e.empty());
        c.check();
    }
}

TEST_CASE("prefix cache: branching prompts share their common prefix") {
    PrefixCache c(kPage, 8, 4);
    const std::vector<int32_t> a = toks(12);             // P + X
    const std::vector<int32_t> b = toks(12, 100, 9, 7);  // P + Y: differs in page 3
    const std::vector<int32_t> z = toks(20, 100, 10, 5); // P + Z, longer
    put(c, a, ids(0, 3), 0);
    const PrefixCache::Inserted r = put(c, b, ids(10, 3), 1);
    CHECK(r.shared_tokens == 8);
    CHECK(c.pages() == 4); // 0, 1, 2 and 12

    std::vector<int32_t> b_long = b;
    b_long.push_back(1);
    PrefixCache::Match m = c.match(b_long);
    CHECK(m.tokens == 12);
    CHECK(m.snapshot_slot == 1);
    CHECK(m.pages == std::vector<int32_t>{0, 1, 12});
    c.release(m.lock);
    CHECK(c.match(z).tokens == 0); // no snapshot at the branch point yet

    // A snapshot at the branch point (8) makes P reusable for any continuation.
    put(c, toks(8), ids(20, 2), 2);
    m = c.match(z);
    CHECK(m.tokens == 8);
    CHECK(m.snapshot_slot == 2);
    CHECK(m.pages == ids(0, 2));
    c.release(m.lock);

    // A branch inside the first page is a sibling at the root.
    put(c, toks(8, 100, 1, 9), ids(30, 2), 3);
    CHECK(c.pages() == 6);
    c.check();
}

TEST_CASE("prefix cache: random requests keep the invariants and give back every id exactly once") {
    std::mt19937 rng(7);
    PrefixCache c(kPage, 5, 3);
    int next_page = 0;
    int next_slot = 0;
    std::set<int32_t> tree_pages; // pages the tree took and hasn't given back
    std::set<int> tree_slots;
    const auto give_back = [&](const PrefixCache::Evicted& e) {
        for (int32_t p : e.pages)
            REQUIRE(tree_pages.erase(p) == 1);
        for (int s : e.slots)
            REQUIRE(tree_slots.erase(s) == 1);
    };
    struct Open {
        std::vector<int32_t> tokens, pages;
        PrefixCache::Node* lock = nullptr;
        int cached = 0;
    };
    std::vector<Open> open;
    for (int step = 0; step < 3000; ++step) {
        const int op = int(rng() % 10);
        if (op < 3 && open.size() < 3) {
            // A request: one of 3 prefixes, then random tokens.
            Open o;
            const int base = int(rng() % 3) * 1000;
            const int len = 4 + int(rng() % 40);
            const int shared = int(rng() % size_t(len));
            for (int i = 0; i < len; ++i)
                o.tokens.push_back(i < shared ? int32_t(base + i) : int32_t(rng() % 4));
            PrefixCache::Match m = c.match(o.tokens);
            c.admitted(m.lock);
            o.lock = m.lock;
            o.cached = m.tokens;
            o.pages = m.pages;
            open.push_back(std::move(o));
        } else if (op < 6 && !open.empty()) {
            // The request computes up to a later page boundary and inserts it with a snapshot.
            Open& o = open[rng() % open.size()];
            const int top = int(o.tokens.size()) / kPage * kPage;
            if (top > o.cached) {
                const int L = o.cached + kPage * (1 + int(rng() % size_t((top - o.cached) / kPage)));
                while (int(o.pages.size()) * kPage < L)
                    o.pages.push_back(next_page++);
                const int slot = next_slot++;
                const PrefixCache::Inserted r = c.insert(std::span(o.tokens).first(size_t(L)),
                                                         std::span(o.pages).first(size_t(L / kPage)), slot, o.lock);
                for (int i = r.shared_tokens / kPage; i < L / kPage; ++i)
                    REQUIRE(tree_pages.insert(o.pages[size_t(i)]).second);
                if (r.took_slot)
                    tree_slots.insert(slot);
                give_back(r.evicted);
                o.cached = L;
            }
        } else if (op < 8 && !open.empty()) {
            const size_t i = rng() % open.size();
            give_back(c.release(open[i].lock));
            open.erase(open.begin() + long(i));
        } else {
            give_back(op == 8 ? c.evict_lru() : c.evict_cold());
        }
        c.check();
        CHECK(int(tree_pages.size()) == c.pages());
        CHECK(int(tree_slots.size()) == c.snapshots());
    }
    for (Open& o : open)
        give_back(c.release(o.lock));
    for (PrefixCache::Evicted e = c.evict_lru(); !e.empty(); e = c.evict_lru())
        give_back(e);
    c.check();
    CHECK(tree_pages.empty());
    CHECK(tree_slots.empty());
}
