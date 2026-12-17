// PrefixCache without a GPU: matching across the VRAM and RAM tiers, the turn edge, the older
// snapshot spacing, spilling tips to RAM and dropping RAM entries, locks, coupled eviction. Pages hold 4 tokens and
// older snapshots are 16 tokens apart here to keep the token lists short, except where the real values are checked.
#include "engine/prefix_cache.h"

#include <algorithm>
#include <doctest.h>
#include <random>
#include <set>
#include <vector>

using am::PageLocation;
using am::PrefixCache;

namespace {

constexpr int kPage = 4;
constexpr int kSpacing = 16;
constexpr PageLocation kVram = PageLocation::Vram;
constexpr PageLocation kHost = PageLocation::Host;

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

template <class T>
std::vector<T> sorted(std::vector<T> v) {
    std::ranges::sort(v);
    return v;
}

// Inserts a tip without keeping a lock.
PrefixCache::Inserted tip(PrefixCache& c, const std::vector<int32_t>& t, const std::vector<int32_t>& pages, int slot) {
    PrefixCache::Node* lock = nullptr;
    PrefixCache::Inserted r = c.insert_tip(t, pages, slot, lock);
    c.release(lock);
    c.check();
    return r;
}

// Moves the least recently used tip to RAM with RAM ids from `next_host`; returns the VRAM ids freed.
PrefixCache::Freed spill(PrefixCache& c, int& next_host) {
    const PrefixCache::Spill s = c.spill_lru_tip();
    REQUIRE(s.node != nullptr);
    std::vector<int32_t> host;
    for (size_t i = 0; i < s.pages.size(); ++i)
        host.push_back(next_host++);
    const PrefixCache::Freed f = c.spilled(s, host, s.slot >= 0 ? next_host++ : -1);
    c.check();
    return f;
}

} // namespace


// A two-table tree: table 0 is full context, table 1 has an 8-token sliding window.
PrefixCache::Inserted tip_window(PrefixCache& c, const std::vector<int32_t>& t, const std::vector<int32_t>& pages,
                                 const std::vector<std::vector<int32_t>>& window, int slot) {
    PrefixCache::Node* lock = nullptr;
    PrefixCache::Inserted r = c.insert_tip(t, pages, slot, lock, window);
    c.release(lock);
    c.check();
    return r;
}

TEST_CASE("prefix cache: windowed snapshots hold window pages and share them across tips") {
    PrefixCache c(kPage, kSpacing, {0, 8});
    std::vector<std::vector<int32_t>> win(2);
    win[1] = {20, 21}; // at 16 tokens, the 8-token window [9, 16) covers logical pages 2 and 3
    const PrefixCache::Inserted r = tip_window(c, toks(16), ids(10, 4), win, -1);
    CHECK(r.shared_tokens == 0);
    CHECK(r.window_taken.size() == 2);
    CHECK(r.window_taken[0].empty());
    CHECK(r.window_taken[1] == ids(20, 2));
    CHECK(c.pages(kVram, 0) == 4);
    CHECK(c.pages(kVram, 1) == 2);
    CHECK(c.pages(kVram) == 6);
    CHECK(c.snapshots(kVram) == 1);
    CHECK(c.max_page(0) == 13);
    CHECK(c.max_page(1) == 21);
    CHECK(c.max_page() == 21);

    PrefixCache::Match m = c.match(toks(20));
    CHECK(m.tokens == 16);
    CHECK(m.snapshot_slot == -1);
    CHECK(m.pages == ids(10, 4));
    CHECK(m.window_pages.size() == 2);
    CHECK(m.window_pages[1] == ids(20, 2));
    CHECK(m.window_host_pages[1].empty());
    PrefixCache::Node* old = m.lock;
    PrefixCache::Node* lock = m.lock;
    // A tip at 20 tokens resumes at 16: the window [13, 20) covers logical page 3 (borrowed, id 20) and page 4 (new,
    // id 22). The tree holds page 20 for both snapshots (refcount 2).
    std::vector<std::vector<int32_t>> win2(2);
    win2[1] = {20, 22};
    const PrefixCache::Inserted r2 = c.insert_tip(toks(20), ids(10, 5), -1, lock, win2);
    CHECK(r2.shared_tokens == 16);
    CHECK(r2.window_taken[1] == std::vector<int32_t>{20, 22});
    CHECK(c.pages(kVram, 1) == 3); // 20, 21, 22
    c.release(lock);
    c.check();
    // Retiring the old tip frees only the page the new tip doesn't share.
    const PrefixCache::Freed dropped = c.retire(old, -1);
    CHECK(dropped.window_pages.size() == 2);
    CHECK(dropped.window_pages[1] == std::vector<int32_t>{21});
    CHECK(c.pages(kVram, 1) == 2); // 20, 22
    c.check();
    // Spilling the new tip moves its window pages to RAM, then restore updates the snapshot in place.
    const PrefixCache::Spill sp = c.spill_lru_tip();
    REQUIRE(sp.node != nullptr);
    std::vector<std::vector<int32_t>> host_window(2);
    host_window[1] = {50, 51};
    std::vector<int32_t> host_pages(sp.pages.size());
    std::iota(host_pages.begin(), host_pages.end(), 100);
    const PrefixCache::Freed moved = c.spilled(sp, host_pages, sp.slot >= 0 ? 60 : -1, host_window);
    CHECK(sorted(moved.window_pages[1]) == std::vector<int32_t>{20, 22});
    CHECK(c.pages(kVram) == 0);
    CHECK(c.pages(kHost, 1) == 2);
    c.check();
    m = c.match(toks(24));
    CHECK(m.tokens == 20);
    CHECK(m.window_pages[1].empty());
    CHECK(m.window_host_pages[1] == ids(50, 2));
    std::vector<int32_t> new_path(sp.pages.size());
    std::iota(new_path.begin(), new_path.end(), 200);
    const PrefixCache::Freed back = c.restored(m.lock, new_path);
    CHECK(sorted(back.host_pages) == ids(100, int(sp.pages.size())));
    std::vector<std::vector<int32_t>> new_window(2);
    new_window[1] = {60, 61};
    const PrefixCache::Freed wback = c.restored_windows(m.lock, new_window);
    CHECK(wback.window_host_pages.size() == 2);
    CHECK(wback.window_host_pages[1] == ids(50, 2));
    c.release(m.lock);
    c.check();
    CHECK(c.pages(kVram, 1) == 2);
    m = c.match(toks(24));
    CHECK(m.tokens == 20);
    CHECK(m.window_pages[1] == ids(60, 2));
    c.release(m.lock);
    c.check();
}

TEST_CASE("prefix cache: dropping a RAM window snapshot returns its window pages") {
    PrefixCache c(kPage, kSpacing, {0, 8});
    std::vector<std::vector<int32_t>> win(2);
    win[1] = {20, 21};
    tip_window(c, toks(16), ids(10, 4), win, -1);
    const PrefixCache::Spill sp = c.spill_lru_tip();
    REQUIRE(sp.node != nullptr);
    std::vector<std::vector<int32_t>> host_window(2);
    host_window[1] = {50, 51};
    std::vector<int32_t> host_pages(sp.pages.size());
    std::iota(host_pages.begin(), host_pages.end(), 100);
    c.spilled(sp, host_pages, -1, host_window);
    c.check();
    const PrefixCache::Freed d = c.drop_lru_ram();
    CHECK(sorted(d.host_pages) == ids(100, int(sp.pages.size())));
    CHECK(d.window_host_pages.size() == 2);
    CHECK(d.window_host_pages[1] == ids(50, 2));
    CHECK(c.pages(kHost) == 0);
    CHECK(c.pages(kVram) == 0);
    CHECK(c.snapshots(kHost) == 0);
    c.check();
}

TEST_CASE("prefix cache: the turn edge is the last page boundary at least 16 tokens before the prompt end") {
    CHECK(PrefixCache::turn_edge(0, 64) == 0);
    CHECK(PrefixCache::turn_edge(16, 64) == 0);
    CHECK(PrefixCache::turn_edge(79, 64) == 0);
    CHECK(PrefixCache::turn_edge(80, 64) == 64);
    CHECK(PrefixCache::turn_edge(143, 64) == 64);
    CHECK(PrefixCache::turn_edge(144, 64) == 128);
    CHECK(PrefixCache::turn_edge(22675, 64) == 22656);
}

TEST_CASE("prefix cache: match finds the deepest snapshot before the last prompt token, in either tier") {
    PrefixCache c(kPage, kSpacing);
    SUBCASE("no hit in an empty tree") {
        const PrefixCache::Match m = c.match(toks(20));
        CHECK(m.tokens == 0);
        CHECK(m.lock == nullptr);
        CHECK(m.pages.empty());
        CHECK(m.host_pages.empty());
    }
    tip(c, toks(8), ids(10, 2), 0);  // a tip at 8
    tip(c, toks(16), ids(10, 4), 1); // and at 16: the tree takes pages 12, 13

    SUBCASE("the n_prompt - 1 rule and partial pages") {
        CHECK(c.match(toks(8)).tokens == 0); // the snapshot at 8 would leave nothing to prefill
        PrefixCache::Match m = c.match(toks(9));
        CHECK(m.tokens == 8);
        CHECK(m.snapshot_slot == 0);
        CHECK(m.snapshot_at == kVram);
        CHECK(m.pages == ids(10, 2));
        c.release(m.lock);
        m = c.match(toks(16));
        CHECK(m.tokens == 8);
        c.release(m.lock);
        m = c.match(toks(14)); // stops inside the node [8, 16)
        CHECK(m.tokens == 8);
        c.release(m.lock);
        m = c.match(toks(20, 100, 9, 7)); // differs inside page 3
        CHECK(m.tokens == 8);
        c.release(m.lock);
        CHECK(c.match(toks(20, 100, 1, 7)).tokens == 0); // differs inside the first page
        m = c.match(toks(17));
        CHECK(m.tokens == 16);
        CHECK(m.pages == ids(10, 4));
        c.release(m.lock);
    }
    SUBCASE("a tip spilled to RAM stays the resume point, and restoring brings its path back to VRAM") {
        c.release(c.match(toks(9)).lock); // uses the tip at 8 last
        int next_host = 500;
        const PrefixCache::Freed f = spill(c, next_host); // the tip at 16 is the least recently used...
        CHECK(sorted(f.pages) == ids(12, 2));            // ...its own pages go, [0, 8) stays for the tip at 8
        CHECK(f.slots == std::vector<int>{1});
        CHECK(c.pages(kHost) == 2);
        CHECK(c.snapshots(kHost) == 1);
        PrefixCache::Match m = c.match(toks(20));
        CHECK(m.tokens == 16);
        CHECK(m.snapshot_at == kHost);
        CHECK(m.snapshot_slot == 502);
        CHECK(m.pages == ids(10, 2));
        CHECK(m.host_pages == std::vector<int32_t>{500, 501});
        const PrefixCache::Freed back = c.restored(m.lock, std::vector<int32_t>{40, 41});
        CHECK(sorted(back.host_pages) == std::vector<int32_t>{500, 501});
        c.check();
        CHECK(c.pages(kHost) == 0);
        CHECK(c.snapshot(m.lock).at == kHost); // the snapshot stays in RAM until a newer tip retires it
        c.release(m.lock);
        m = c.match(toks(20));
        CHECK(m.pages == std::vector<int32_t>{10, 11, 40, 41});
        CHECK(m.host_pages.empty());
        c.release(m.lock);
    }
    c.check();
}

TEST_CASE("prefix cache: insert_tip takes the pages and the snapshot the tree doesn't have") {
    PrefixCache c(kPage, kSpacing);
    PrefixCache::Inserted r = tip(c, toks(8), ids(10, 2), 0);
    CHECK(r.shared_tokens == 0);
    CHECK(r.took_slot);
    CHECK(r.dups.empty());

    // A request computed [0, 12) on its own pages 20..22: pages 20 and 21 duplicate the tree's and stay the caller's.
    r = tip(c, toks(12), ids(20, 3), 1);
    CHECK(r.shared_tokens == 8);
    CHECK(r.took_slot);
    CHECK(r.dups == ids(20, 2));
    CHECK(c.pages(kVram) == 3);
    CHECK(c.max_page() == 22);

    // A VRAM snapshot exists at 12: the caller keeps its slot and every page.
    r = tip(c, toks(12), ids(30, 3), 2);
    CHECK(!r.took_slot);
    CHECK(r.dups == ids(30, 3));
    CHECK(c.snapshots(kVram) == 2);
    CHECK(c.max_slot() == 1);

    // The caller resumed through the tree's own pages: those aren't duplicates.
    PrefixCache::Match m = c.match(toks(13));
    REQUIRE(m.tokens == 12);
    PrefixCache::Node* lock = m.lock;
    std::vector<int32_t> pages = m.pages;
    pages.push_back(40);
    r = c.insert_tip(toks(16), pages, 3, lock);
    CHECK(r.dups.empty());
    CHECK(r.shared_tokens == 12);
    c.release(lock);
    c.check();

    SUBCASE("RAM nodes on the path take the caller's VRAM pages") {
        int next_host = 500;
        while (c.spill_lru_tip().node != nullptr)
            spill(c, next_host);
        CHECK(c.pages(kVram) == 0);
        CHECK(c.snapshots(kVram) == 0);
        r = tip(c, toks(20), ids(60, 5), 4);
        CHECK(r.dups.empty());
        CHECK(r.freed.host_pages.size() == 4);
        CHECK(c.pages(kVram) == 5);
        CHECK(c.pages(kHost) == 0);
    }
    SUBCASE("an insert ending inside a node splits it and puts its snapshot at the split") {
        PrefixCache c2(kPage, kSpacing);
        tip(c2, toks(16), ids(0, 4), 0);
        r = tip(c2, toks(8), ids(10, 2), 1);
        CHECK(r.shared_tokens == 8);
        CHECK(r.took_slot);
        CHECK(c2.pages(kVram) == 4);
        PrefixCache::Match hit = c2.match(toks(9));
        CHECK(hit.tokens == 8);
        CHECK(hit.snapshot_slot == 1);
        CHECK(hit.pages == ids(0, 2));
        c2.release(hit.lock);
    }
}

TEST_CASE("prefix cache: retire keeps an older snapshot in RAM only 8192 tokens past the previous one") {
    // Pages of one token, so every position is a boundary.
    PrefixCache c(1, 8192);
    const std::vector<int32_t> all = toks(40000);
    int next_slot = 0;
    const auto turn = [&](PrefixCache::Node*& lock, int n) {
        return c.insert_tip(std::span(all).first(size_t(n)), ids(0, n), next_slot++, lock); // page i holds token i
    };
    // A conversation's tips at 8191, then 8192 + ...: a tip retires when the next one is written.
    PrefixCache::Node* lock = nullptr;
    turn(lock, 8191);
    PrefixCache::Node* first = lock;
    CHECK(!c.keeps(first)); // 8191 past the start: discarded
    turn(lock, 8192);
    CHECK(c.keeps(lock) == false); // 1 past the snapshot at 8191, which still exists
    PrefixCache::Freed f = c.retire(first, -1);
    CHECK(f.slots == std::vector<int>{0});
    CHECK(c.snapshot(first).slot == -1);
    PrefixCache::Node* second = lock;
    CHECK(c.keeps(second)); // 8192 past the start, now the previous one is gone: kept
    turn(lock, 16383);
    f = c.retire(second, 900); // the caller copied it to RAM slot 900
    CHECK(f.slots == std::vector<int>{1});
    CHECK(c.snapshot(second).at == PageLocation::Host);
    CHECK(!c.snapshot(second).tip);
    PrefixCache::Node* third = lock;
    CHECK(!c.keeps(third)); // 8191 past the kept one at 8192
    turn(lock, 16384);
    CHECK(c.retire(third, -1).slots == std::vector<int>{2});
    CHECK(c.keeps(lock)); // 8192 past the kept one
    c.release(lock);
    c.check();
    CHECK(c.snapshots(PageLocation::Host) == 1);
    CHECK(c.snapshots(PageLocation::Vram) == 1);
    // A rewind to 10000 resumes from the older snapshot at 8192, in RAM.
    PrefixCache::Match m = c.match(std::span(all).first(10000));
    CHECK(m.tokens == 8192);
    CHECK(m.snapshot_at == PageLocation::Host);
    c.release(m.lock);
    // A retire is a no-op on a node without a tip.
    CHECK(c.retire(second, -1).empty());
}

TEST_CASE("prefix cache: spill and RAM drop go least recently used first and never touch locked nodes") {
    PrefixCache c(kPage, kSpacing);
    tip(c, toks(8, 100), ids(0, 2), 0);
    tip(c, toks(8, 200), ids(2, 2), 1);
    tip(c, toks(8, 300), ids(4, 2), 2);
    PrefixCache::Match m = c.match(toks(9, 100)); // touches and locks the first
    REQUIRE(m.tokens == 8);
    int next_host = 100;
    PrefixCache::Freed f = spill(c, next_host);
    CHECK(f.slots == std::vector<int>{1}); // the second: least recently used and unlocked
    f = spill(c, next_host);
    CHECK(f.slots == std::vector<int>{2});
    CHECK(c.spill_lru_tip().node == nullptr); // only the locked one is left in VRAM
    CHECK(c.snapshots(kHost) == 2);

    m = c.match(toks(9, 300)); // touches the third (in RAM) after the second
    REQUIRE(m.tokens == 8);
    c.release(m.lock);
    f = c.drop_lru_ram();
    CHECK(f.host_slots == std::vector<int>{102});
    CHECK(sorted(f.host_pages) == std::vector<int32_t>{100, 101});
    f = c.drop_lru_ram();
    CHECK(f.host_slots == std::vector<int>{105});
    CHECK(c.drop_lru_ram().empty());
    c.check();
    CHECK(c.snapshots(kVram) == 1);
    CHECK(c.pages(kHost) == 0);
}

TEST_CASE("prefix cache: coupled eviction in both tiers leaves no leaf without a snapshot") {
    PrefixCache c(kPage, kSpacing);
    // A conversation: an older snapshot in RAM at 16, a VRAM tip at 24; a branch at 8 with its own tip.
    PrefixCache::Node* lock = nullptr;
    c.insert_tip(toks(16), ids(0, 4), 0, lock);
    PrefixCache::Node* old = lock;
    c.insert_tip(toks(24), ids(0, 6), 1, lock);
    REQUIRE(c.keeps(old));
    c.retire(old, 50);
    c.release(lock);
    tip(c, toks(12, 100, 9, 7), ids(10, 3), 2);
    c.check();

    int next_host = 100;
    // The tip at 24 was used before the branch: it goes first, with [8, 24) (the older snapshot at 16 is in RAM
    // already); [0, 8) stays for the branch, which goes next, and takes it.
    PrefixCache::Freed f = spill(c, next_host);
    CHECK(sorted(f.pages) == ids(2, 4));
    CHECK(f.slots == std::vector<int>{1});
    f = spill(c, next_host);
    CHECK(sorted(f.pages) == std::vector<int32_t>{0, 1, 12});
    CHECK(f.slots == std::vector<int>{2});
    CHECK(c.pages(kVram) == 0);
    CHECK(c.pages(kHost) == 7);
    // RAM leaves go first, least recently used: the tip at 24 (its parent keeps its older snapshot), then that older
    // snapshot at 16 with [8, 16), then the branch with the rest of the path.
    f = c.drop_lru_ram();
    CHECK(f.host_pages.size() == 2);
    f = c.drop_lru_ram();
    CHECK(f.host_pages.size() == 2);
    CHECK(f.host_slots == std::vector<int>{50});
    f = c.drop_lru_ram();
    CHECK(f.host_pages.size() == 3);
    c.check();
    CHECK(c.pages(kHost) == 0);

    SUBCASE("a tip the RAM tier can't take is dropped with its KV") {
        PrefixCache d(kPage, kSpacing);
        tip(d, toks(8), ids(0, 2), 0);
        const PrefixCache::Spill s = d.spill_lru_tip();
        f = d.drop(s);
        CHECK(sorted(f.pages) == ids(0, 2));
        CHECK(f.slots == std::vector<int>{0});
        d.check();
    }
}

TEST_CASE("prefix cache: retire leaves a held snapshot alone and returns unused RAM ids") {
    PrefixCache c(kPage, kSpacing, {0, 8});
    std::vector<std::vector<int32_t>> win(2);
    win[1] = {20, 21};
    tip_window(c, toks(16), ids(10, 4), win, -1); // stateless windowed snapshot, kept at 16 >= spacing
    PrefixCache::Match m = c.match(toks(20));
    REQUIRE(m.tokens == 16);
    REQUIRE(m.lock != nullptr);
    std::vector<std::vector<int32_t>> host_window(2);
    host_window[1] = {60, 61};
    const PrefixCache::Freed held = c.retire(m.lock, 50, host_window);
    CHECK(held.host_slots == std::vector<int>{50});
    CHECK(held.window_host_pages.size() == 2);
    CHECK(held.window_host_pages[1] == std::vector<int32_t>{60, 61});
    CHECK(c.snapshot(m.lock).snap);
    CHECK(c.snapshot(m.lock).window_at == kVram);
    CHECK(c.pages(kVram, 1) == 2);
    PrefixCache::Node* node = m.lock;
    c.release(m.lock);
    c.check();
    // Once unlocked, the same retire moves the window pages to RAM and frees the VRAM ids.
    const PrefixCache::Freed moved = c.retire(node, -1, host_window);
    CHECK(moved.window_pages.size() == 2);
    CHECK(moved.window_pages[1] == std::vector<int32_t>{20, 21});
    CHECK(c.snapshot(node).window_at == kHost);
    CHECK(c.pages(kVram, 1) == 0);
    CHECK(c.pages(kHost, 1) == 2);
    c.check();
}

TEST_CASE("prefix cache: insert_tip does not replace a snapshot another sequence holds") {
    PrefixCache c(kPage, kSpacing, {0, 8});
    std::vector<std::vector<int32_t>> win(2);
    win[1] = {20, 21};
    tip_window(c, toks(16), ids(10, 4), win, 0); // slot 0
    // Spill the whole snapshot (path pages and slot to RAM), then lock it and restore its path/windows to VRAM,
    // leaving the mixed case: slot in RAM, window pages in VRAM.
    const PrefixCache::Spill sp = c.spill_lru_tip();
    REQUIRE(sp.node != nullptr);
    std::vector<std::vector<int32_t>> host_win(2);
    host_win[1] = {50, 51};
    const PrefixCache::Freed sf = c.spilled(sp, ids(100, 4), 200, host_win);
    CHECK(sf.window_pages[1] == std::vector<int32_t>{20, 21});
    PrefixCache::Match m = c.match(toks(20));
    REQUIRE(m.tokens == 16);
    std::vector<int32_t> new_path = ids(40, 4);
    std::vector<std::vector<int32_t>> new_win(2);
    new_win[1] = {70, 71};
    const PrefixCache::Freed rp = c.restored(m.lock, new_path);
    CHECK(rp.host_pages == ids(100, 4));
    const PrefixCache::Freed rw = c.restored_windows(m.lock, new_win);
    CHECK(rw.window_host_pages[1] == std::vector<int32_t>{50, 51});
    CHECK(c.snapshot(m.lock).at == kHost);
    CHECK(c.snapshot(m.lock).window_at == kVram);
    // A second request reaching the same 16-token node with its own snapshot tries to insert there while m holds it.
    PrefixCache::Node* lock = nullptr;
    std::vector<std::vector<int32_t>> insert_win(2);
    insert_win[1] = {80, 81};
    const PrefixCache::Inserted r = c.insert_tip(toks(16), ids(30, 4), 1, lock, insert_win);
    CHECK(!r.took_slot);
    CHECK(r.dups == ids(30, 4));
    CHECK(r.window_taken.size() == 2);
    CHECK(r.window_taken[0].empty());
    CHECK(r.window_taken[1].empty());
    // The held snapshot and its borrowed window pages are untouched.
    PrefixCache::Snapshot snap = c.snapshot(nullptr);
    CHECK(!snap.snap);
    c.check();
    CHECK(c.snapshot(m.lock).window_at == kVram);
    CHECK(c.snapshot(m.lock).window[1] == std::vector<int32_t>{70, 71});
    c.release(lock);
    c.release(m.lock);
    c.check();
}

TEST_CASE("prefix cache: an all-window layout has no path spill candidate") {
    PrefixCache c(kPage, kSpacing, {8});
    std::vector<std::vector<int32_t>> win(1);
    win[0] = {10, 11};
    tip_window(c, toks(16), {}, win, -1);
    const PrefixCache::Spill sp = c.spill_lru_tip();
    REQUIRE(sp.node != nullptr);
    CHECK(sp.pages.empty());
    CHECK(sp.slot < 0);
    CHECK(sp.window_pages.size() == 1);
    CHECK(sp.window_pages[0] == std::vector<int32_t>{10, 11});
    std::vector<std::vector<int32_t>> host_win(1);
    host_win[0] = {50, 51};
    const PrefixCache::Freed f = c.spilled(sp, {}, -1, host_win);
    CHECK(f.window_pages[0] == std::vector<int32_t>{10, 11});
    CHECK(c.pages(kVram, 0) == 0);
    CHECK(c.pages(kHost, 0) == 2);
    CHECK(c.spill_lru_tip().node == nullptr);
    c.check();
}

TEST_CASE("prefix cache: random requests keep the invariants and give back every id exactly once") {
    std::mt19937 rng(7);
    PrefixCache c(kPage, kSpacing);
    int next_id[4] = {0, 0, 0, 0};      // VRAM pages, RAM pages, VRAM slots, RAM slots
    std::set<int32_t> held[4];          // ids the tree holds
    const auto take = [&](int kind) {
        const int id = next_id[kind]++;
        return id;
    };
    const auto give_back = [&](const PrefixCache::Freed& f) {
        for (int32_t p : f.pages)
            REQUIRE(held[0].erase(p) == 1);
        for (int32_t p : f.host_pages)
            REQUIRE(held[1].erase(p) == 1);
        for (int s : f.slots)
            REQUIRE(held[2].erase(s) == 1);
        for (int s : f.host_slots)
            REQUIRE(held[3].erase(s) == 1);
    };
    struct Open {
        std::vector<int32_t> tokens, pages;
        PrefixCache::Node* lock = nullptr;
        PrefixCache::Node* resumed = nullptr;
        int cached = 0;
    };
    std::vector<Open> open;
    for (int step = 0; step < 4000; ++step) {
        const int op = int(rng() % 10);
        if (op < 3 && open.size() < 3) {
            // A request: one of 3 prefixes, then random tokens. RAM pages on its path come back to VRAM.
            Open o;
            const int base = int(rng() % 3) * 1000;
            const int len = 4 + int(rng() % 60);
            const int shared = int(rng() % size_t(len));
            for (int i = 0; i < len; ++i)
                o.tokens.push_back(i < shared ? int32_t(base + i) : int32_t(rng() % 4));
            PrefixCache::Match m = c.match(o.tokens);
            if (!m.host_pages.empty()) {
                std::vector<int32_t> fresh;
                for (size_t i = 0; i < m.host_pages.size(); ++i)
                    fresh.push_back(take(0));
                give_back(c.restored(m.lock, fresh));
                for (int32_t p : fresh)
                    held[0].insert(p);
                m.pages.insert(m.pages.end(), fresh.begin(), fresh.end());
            }
            o.lock = o.resumed = m.lock;
            o.cached = m.tokens;
            o.pages = m.pages;
            open.push_back(std::move(o));
        } else if (op < 6 && !open.empty()) {
            // The request finishes: a tip at its turn edge, and the tip it resumed from retires.
            const size_t i = rng() % open.size();
            Open& o = open[i];
            const int edge = int(PrefixCache::turn_edge(int64_t(o.tokens.size()), kPage));
            if (edge > o.cached) {
                while (int(o.pages.size()) * kPage < edge)
                    o.pages.push_back(take(0));
                const int slot = take(2);
                const PrefixCache::Inserted r = c.insert_tip(std::span(o.tokens).first(size_t(edge)),
                                                             std::span(o.pages).first(size_t(edge / kPage)), slot,
                                                             o.lock);
                give_back(r.freed);
                const std::set<int32_t> dups(r.dups.begin(), r.dups.end());
                for (int k = 0; k < edge / kPage; ++k) {
                    const int32_t p = o.pages[size_t(k)];
                    if (!dups.contains(p))
                        held[0].insert(p);
                }
                if (r.took_slot)
                    held[2].insert(slot);
                if (o.resumed != nullptr) {
                    int host = -1;
                    if (c.keeps(o.resumed) && c.snapshot(o.resumed).at == kVram && rng() % 4 != 0)
                        host = take(3);
                    if (host >= 0)
                        held[3].insert(host);
                    give_back(c.retire(o.resumed, host));
                }
            }
            c.release(o.lock);
            open.erase(open.begin() + long(i));
        } else if (op < 8) {
            const PrefixCache::Spill s = c.spill_lru_tip();
            if (s.node != nullptr) {
                if (rng() % 5 == 0) {
                    give_back(c.drop(s));
                } else {
                    std::vector<int32_t> host;
                    for (size_t k = 0; k < s.pages.size(); ++k)
                        host.push_back(take(1));
                    const int hs = s.slot >= 0 ? take(3) : -1;
                    held[1].insert(host.begin(), host.end());
                    if (hs >= 0)
                        held[3].insert(hs);
                    give_back(c.spilled(s, host, hs));
                }
            }
        } else {
            give_back(c.drop_lru_ram());
        }
        c.check();
        CHECK(int(held[0].size()) == c.pages(kVram));
        CHECK(int(held[1].size()) == c.pages(kHost));
        CHECK(int(held[2].size()) == c.snapshots(kVram));
        CHECK(int(held[3].size()) == c.snapshots(kHost));
    }
    for (Open& o : open)
        c.release(o.lock);
    // RAM first: then every spill candidate is a VRAM tip, and dropping one always frees something.
    for (bool more = true; more;) {
        more = false;
        for (PrefixCache::Freed f = c.drop_lru_ram(); !f.empty(); f = c.drop_lru_ram(), more = true)
            give_back(f);
        if (const PrefixCache::Spill s = c.spill_lru_tip(); s.node != nullptr) {
            const PrefixCache::Freed f = c.drop(s);
            REQUIRE(!f.empty());
            give_back(f);
            more = true;
        }
    }
    c.check();
    for (const auto& h : held)
        CHECK(h.empty());
}
