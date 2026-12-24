// GPU-free tests of the engine's per-table page bookkeeping, on a synthetic layout with a full-context table and a
// windowed one (Qwen4 only ever has one table).
#include "engine/kv_pages.h"

#include <doctest.h>

#include <map>
#include <set>
#include <vector>

using namespace am;
using namespace am::engine_detail;

namespace {

constexpr int kP = 64;

// Table 0: 2 global layers of 2 x 512, every cell kept. Table 1: 6 sliding layers of 8 x 256, window 1024.
KvLayout two_tables() {
    return {
        KvGeometry{.groups = {{.n_layers = 2, .n_kv_heads = 2, .head_dim = 512}}, .page_tokens = kP},
        KvGeometry{.groups = {{.n_layers = 6, .n_kv_heads = 8, .head_dim = 256}}, .window = 1024, .page_tokens = kP},
    };
}

// A page pool per table: the lowest free id, like KvPool.
struct FakePools {
    std::vector<std::set<int32_t>> free;
    std::vector<int> used;
    explicit FakePools(size_t n_tables, int n_pages) : free(n_tables), used(n_tables, 0) {
        for (auto& f : free)
            for (int32_t p = 0; p < n_pages; ++p)
                f.insert(p);
    }
    int32_t alloc(size_t t) {
        REQUIRE(!free[t].empty());
        const int32_t p = *free[t].begin();
        free[t].erase(free[t].begin());
        ++used[t];
        return p;
    }
    void release(size_t t, int32_t p) {
        REQUIRE(free[t].insert(p).second);
        --used[t];
    }
};

} // namespace

TEST_CASE("validate_kv_layout: one full table at most, distinct windows, the engine's page size") {
    CHECK(validate_kv_layout(two_tables(), kP).ok());
    CHECK(!validate_kv_layout({}, kP).ok());
    CHECK(!validate_kv_layout(two_tables(), 128).ok());
    KvLayout two_full = two_tables();
    two_full[1].window = 0;
    CHECK(!validate_kv_layout(two_full, kP).ok());
    KvLayout same_window = two_tables();
    same_window[0].window = 1024;
    CHECK(!validate_kv_layout(same_window, kP).ok());
    KvLayout windows_only = two_tables();
    windows_only[0].window = 512;
    CHECK(validate_kv_layout(windows_only, kP).ok());
    KvLayout negative = two_tables();
    negative[1].window = -1;
    CHECK(!validate_kv_layout(negative, kP).ok());
    KvLayout bad_block = two_tables();
    bad_block[0].groups[0].side_raw_dim = 16;
    bad_block[0].groups[0].side_pool_dim = 16;
    bad_block[0].block_tokens = 48;
    CHECK(!validate_kv_layout(bad_block, kP).ok());
}

TEST_CASE("per-table demand: every table keeps every page, bytes add up over tables") {
    const KvLayout layout = two_tables();
    for (size_t t = 0; t < 2; ++t) {
        CHECK(table_pages_for(layout, t, 0) == 0);
        CHECK(table_pages_for(layout, t, 1) == 1);
        CHECK(table_pages_for(layout, t, 64) == 1);
        CHECK(table_pages_for(layout, t, 65) == 2);
        CHECK(table_pages_for(layout, t, 4096) == 64);
    }
    const uint64_t page0 = KvPool::page_stride_bytes(layout[0]);
    const uint64_t page1 = KvPool::page_stride_bytes(layout[1]);
    CHECK(page0 == 2 * 2 * uint64_t(kP) * 2 * 512 * 2);
    CHECK(page1 == 6 * 2 * uint64_t(kP) * 8 * 256 * 2);
    CHECK(kv_bytes_for(layout, 130) == 3 * (page0 + page1));
}

TEST_CASE("SeqPages grows, trims and releases every table in lockstep") {
    const KvLayout layout = two_tables();
    FakePools pools(2, 64);
    SeqPages s;
    s.reset(2);
    const auto alloc = [&](size_t t) { return pools.alloc(t); };
    const auto release = [&](size_t t, int32_t p) { pools.release(t, p); };

    TablePages miss;
    CHECK(s.missing(layout, 200, miss));
    CHECK(miss == TablePages{4, 4});
    s.grow(layout, 200, alloc);
    CHECK(s.size(0) == 4);
    CHECK(s.size(1) == 4);
    CHECK(pools.used == std::vector<int>{4, 4});
    CHECK(!s.missing(layout, 256, miss));
    CHECK(miss == TablePages{0, 0});

    // The views a step carries: one per table, the logical page index addressing the cell.
    const KvPageTables views = s.spans();
    REQUIRE(views.size() == 2);
    CHECK(views[0].size() == 4);
    CHECK(views[1][3] == s.table(1)[3]);

    // A verify window grew pages for 6 more cells past 256, then 2 were accepted: the tail goes back.
    s.grow(layout, 262, alloc);
    CHECK(s.size(0) == 5);
    s.trim(layout, 258, release);
    CHECK(s.size(1) == 5);
    s.trim(layout, 256, release);
    CHECK(s.size(0) == 4);
    CHECK(s.size(1) == 4);
    CHECK(pools.used == std::vector<int>{4, 4});

    const std::vector<SeqHold> holds{{.pages = &s, .n_done = 256}};
    CHECK(kv_accounting_error(layout, pools.used, std::vector<int>{0, 0}, holds).empty());

    // Finish: the sequence's own pages go back; table 0's first `from` pages are the prefix cache's.
    s.release_own(1, release);
    CHECK(pools.used == std::vector<int>{1, 0});
    CHECK(s.size(0) == 0);
    CHECK(s.size(1) == 0);
}

TEST_CASE("kv_accounting_error catches drift per table") {
    const KvLayout layout = two_tables();
    FakePools pools(2, 64);
    const auto alloc = [&](size_t t) { return pools.alloc(t); };
    SeqPages a;
    SeqPages b;
    a.reset(2);
    b.reset(2);
    // `b` resumed from 2 cached table-0 pages the prefix cache holds.
    b.assign_cached({pools.alloc(0), pools.alloc(0)});
    a.grow(layout, 100, alloc);
    b.grow(layout, 300, alloc);
    std::vector<SeqHold> holds{{.pages = &a, .n_done = 100},
                               {.pages = &b, .n_done = 128}};
    CHECK(kv_accounting_error(layout, pools.used, std::vector<int>{2, 0}, holds).empty());

    // A leaked page in the windowed table.
    std::vector<int> leaked = pools.used;
    ++leaked[1];
    CHECK(kv_accounting_error(layout, leaked, std::vector<int>{2, 0}, holds).find("table 1") != std::string::npos);
    // The cache's pages miscounted.
    CHECK(!kv_accounting_error(layout, pools.used, std::vector<int>{1, 0}, holds).empty());
    // Written cells past the mapped pages.
    holds[0].n_done = 129;
    CHECK(kv_accounting_error(layout, pools.used, std::vector<int>{2, 0}, holds).find("written cells") != std::string::npos);
    holds[0].n_done = 100;
    // A sequence whose tables don't match the layout.
    SeqPages c;
    c.reset(1);
    holds.push_back({.pages = &c, .n_done = 0});
    CHECK(kv_accounting_error(layout, pools.used, std::vector<int>{2, 0}, holds).find("page tables") != std::string::npos);
}

TEST_CASE("windowed table demand counts live pages") {
    const KvLayout layout = two_tables();
    // A full table keeps every page; the windowed one only ceil((W - 1 + chunk) / P) + 1, capped by the context.
    TablePages pages = context_table_pages(layout, 4096, 32768);
    CHECK(pages == TablePages{4096, 529});
    CHECK(context_table_pages(layout, 4096, 512) == TablePages{4096, 25});
    CHECK(context_table_pages(layout, 2, 128) == TablePages{2, 2});
    CHECK(context_table_pages(layout, 0, 0) == TablePages{0, 0});
    CHECK(table_live_pages_for(layout, 1, 1000) == 16);
    CHECK(table_live_pages_for(layout, 1, 2048) == 16);
    CHECK(table_first_live_page(layout, 1, 2048) == 16);
    CHECK(table_first_live_page(layout, 0, 2048) == 0);
}

TEST_CASE("SeqPages reclaims pages behind a sliding window and keeps the logical table") {
    const KvLayout layout = two_tables();
    FakePools pools(2, 64);
    SeqPages s;
    s.reset(2);
    const auto alloc = [&](size_t t) { return pools.alloc(t); };
    const auto release = [&](size_t t, int32_t p) { pools.release(t, p); };

    s.grow(layout, 2048, alloc);
    CHECK(pools.used == std::vector<int>{32, 32});
    s.reclaim(layout, 2048, release);
    CHECK(pools.used == std::vector<int>{32, 16});
    CHECK(s.size(1) == 32);
    CHECK(s.live(1) == 16);
    CHECK(s.table(1)[0] == -1);
    CHECK(s.table(1)[15] == -1);
    CHECK(s.table(1)[16] >= 0);
    CHECK(s.table(0)[0] >= 0);
    std::vector<SeqHold> holds{{.pages = &s, .n_done = 2048}};
    CHECK(kv_accounting_error(layout, pools.used, std::vector<int>{0, 0}, holds).empty());

    // A verify step grows a tail for rejected tokens; trim returns only the new pages and keeps the hole.
    s.grow(layout, 2240, alloc);
    CHECK(pools.used == std::vector<int>{35, 19});
    CHECK(s.size(1) == 35);
    s.trim(layout, 2048, release);
    CHECK(pools.used == std::vector<int>{32, 16});
    CHECK(s.size(1) == 32);
    CHECK(s.table(1)[0] == -1);

    // After 2240 committed cells the next window pages go; the accounting check requires it when window_free is on
    // and permits the dead pages only with window_free off.
    s.grow(layout, 2240, alloc);
    CHECK(kv_accounting_error(layout, pools.used, std::vector<int>{0, 0}, holds, /*window_free=*/false).empty());
    holds[0].n_done = 2240;
    CHECK(!kv_accounting_error(layout, pools.used, std::vector<int>{0, 0}, holds, /*window_free=*/true).empty());
    s.reclaim(layout, 2240, release);
    CHECK(pools.used == std::vector<int>{35, 16});
    CHECK(s.live(1) == 16);
    CHECK(s.table(1)[19] >= 0);
    CHECK(kv_accounting_error(layout, pools.used, std::vector<int>{0, 0}, holds, /*window_free=*/true).empty());

    s.release_own(0, release);
    CHECK(pools.used == std::vector<int>{0, 0});
    CHECK(s.size(1) == 0);
}

TEST_CASE("kv_growth_targets and kv_chunks_for size each table on its own") {
    // Table 0 has 10 mapped pages, 9 used; table 1 has 10 mapped, 2 used.
    const std::vector<KvTableUse> use{{.n_pages = 10, .used = 9, .max = 40}, {.n_pages = 10, .used = 2, .max = 40}};
    TablePages need;
    TablePages stepped;
    CHECK(kv_growth_targets(use, std::vector<int>{3, 3}, 8, need, stepped));
    CHECK(need == TablePages{12, 10});
    CHECK(stepped == TablePages{16, 10}); // a table that fits stays put
    CHECK(!kv_growth_targets(use, std::vector<int>{32, 0}, 8, need, stepped));
    CHECK(kv_growth_targets(use, std::vector<int>{31, 0}, 8, need, stepped));
    CHECK(stepped[0] == 40); // capped at max

    const std::vector<size_t> page_bytes{3 << 20, 1 << 20};
    const size_t chunk = 2 << 20;
    CHECK(kv_chunks_for(std::vector<int>{1, 1}, page_bytes, chunk) == 2 + 1);
    CHECK(kv_chunks_for(std::vector<int>{2, 4}, page_bytes, chunk) == 3 + 2);
    CHECK(kv_chunks_for(std::vector<int>{0, 0}, page_bytes, chunk) == 0);
}
