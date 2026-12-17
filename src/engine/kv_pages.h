#pragma once

#include "base/result.h"
#include "model/model.h"
#include "runtime/kv_pool.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace am::engine_detail {

// Page bookkeeping over a KvLayout's page tables, kept free of CUDA so the planner's arithmetic is unit-testable.

// A count of KV pages per page table, indexed like the KvLayout.
using TablePages = std::vector<int>;

// Checks what the engine relies on: tables of `page_tokens` cells, at most one table without a window, distinct
// windows.
Status validate_kv_layout(const KvLayout& layout, int page_tokens);

// The one place per-table page demand is computed: the pages table `t` holds for a sequence's cells [0, cells).
// Logical page i covers cells [i*P, (i+1)*P); a full table keeps every page, a windowed one keeps only the live pages
// covering [max(0, cells - window + 1), cells).
int table_pages_for(const KvLayout& layout, size_t t, int64_t cells);
int table_live_pages_for(const KvLayout& layout, size_t t, int64_t cells);
// The first live logical page of table `t` at `cells` written (0 for a full table): pages below it are reclaimed.
int64_t table_first_live_page(const KvLayout& layout, size_t t, int64_t cells);
// Bytes one sequence's cells [0, cells) take across every table.
uint64_t kv_bytes_for(const KvLayout& layout, int64_t cells);
// Pages each table can hold live at a context of `context_pages` pages plus up to `chunk_tokens` more tokens being
// prefilled: a full table keeps context_pages, a windowed table min(context_pages, ceil((W - 1 + chunk) / P) + 1).
TablePages context_table_pages(const KvLayout& layout, int context_pages, int64_t chunk_tokens);

// One sequence's page tables, indexed by table and then logical page (cell / page_tokens), so a kernel addresses
// cell c of table t as tables[t][c / page_tokens]. Pages [0, cached) of table 0 belong to the prefix cache.
class SeqPages {
public:
    void reset(size_t n_tables);
    size_t n_tables() const { return tables_.size(); }
    size_t size(size_t t) const { return tables_[t].size(); }
    std::span<const int32_t> table(size_t t) const { return tables_[t]; }
    // Table 0 starts with the prefix cache's (full-table) pages, marked borrowed from the tree.
    void assign_cached(std::vector<int32_t> pages);
    // Full-table cached prefix pages at `table` (borrowed from the tree).
    void assign_cached_table(size_t table, std::span<const int32_t> pages);
    // Window pages borrowed from a prefix-cache snapshot at `tokens`: the table's logical vector covers up to
    // `tokens` with -1 before the first live page and these pages over the snapshot's live range.
    void assign_cached_window(size_t table, const KvLayout& layout, int64_t tokens, std::span<const int32_t> pages);
    // Views of every table for a step: valid until the next change to the tables.
    KvPageTables spans() const;

    // Pages each table still needs to cover cells [0, cells); false when none does.
    bool missing(const KvLayout& layout, int64_t cells, TablePages& out) const;
    // Logical pages currently holding a pool page (freed entries are -1).
    int live(size_t t) const;
    // Live entries of table t that belong to the prefix cache (the sequence doesn't own them).
    int borrowed_live(size_t t) const;
    // Forgets (sets to -1) entries of table t holding one of `pages` (ownership passed to the tree at finish).
    void forget(size_t t, std::span<const int32_t> pages);
    // Keeps the pages overlapping the sequence's tip window [tip - W + 1, tip) until finish (the tip snapshot needs
    // them); `tip_tokens` 0 clears the protection.
    void protect_window(const KvLayout& layout, int64_t tip_tokens);
    bool is_retained(size_t t, size_t i) const;
    // Frees, oldest first, the logical pages of a windowed table that are behind the window after [0, cells) are
    // committed: page i goes when (i + 1) * P <= cells - window + 1. The freed entry stays in the logical table as -1
    // (a model never reads it); the table's length still runs to the last written cell's page.
    template <class Release>
    void reclaim(const KvLayout& layout, int64_t cells, Release&& release) {
        for (size_t t = 0; t < tables_.size(); ++t) {
            if (layout[t].window <= 0)
                continue;
            const size_t stop = std::min(size_t(table_first_live_page(layout, t, cells)), tables_[t].size());
            for (size_t i = freed_[t]; i < stop; ++i) {
                if (is_retained(t, i))
                    continue; // the prefix cache's tip window keeps it until finish
                if (tables_[t][i] >= 0) {
                    if (!is_borrowed(t, i))
                        release(t, tables_[t][i]);
                    tables_[t][i] = -1;
                }
            }
            freed_[t] = std::max(freed_[t], stop);
        }
    }
    // Appends alloc(t) pages until every table covers cells [0, cells).
    template <class Alloc>
    void grow(const KvLayout& layout, int64_t cells, Alloc&& alloc) {
        for (size_t t = 0; t < tables_.size(); ++t)
            while (int(tables_[t].size()) < table_pages_for(layout, t, cells))
                tables_[t].push_back(alloc(t));
    }
    // Releases, last first, the pages past what cells [0, cells) need (a rejected verify tail).
    template <class Release>
    void trim(const KvLayout& layout, int64_t cells, Release&& release) {
        for (size_t t = 0; t < tables_.size(); ++t) {
            const int keep = table_pages_for(layout, t, cells);
            while (int(tables_[t].size()) > keep) {
                const size_t i = tables_[t].size() - 1;
                if (tables_[t].back() >= 0 && !is_borrowed(t, i))
                    release(t, tables_[t].back());
                tables_[t].pop_back();
            }
        }
    }
    // Releases every table's own pages, except the full table's pages before `from_full` (the caller passed them to
    // the tree), then empties the tables: the sequence's own pages at finish. Borrowed tree pages are never released.
    template <class Release>
    void release_own_from(size_t path_table, size_t from_full, Release&& release) {
        for (size_t t = 0; t < tables_.size(); ++t)
            for (size_t i = t == path_table ? from_full : 0; i < tables_[t].size(); ++i)
                if (tables_[t][i] >= 0 && !is_borrowed(t, i))
                    release(t, tables_[t][i]);
        for (std::vector<int32_t>& v : tables_)
            v.clear();
        std::fill(freed_.begin(), freed_.end(), size_t(0));
        std::fill(borrowed_begin_.begin(), borrowed_begin_.end(), size_t(0));
        std::fill(borrowed_end_.begin(), borrowed_end_.end(), size_t(0));
        std::fill(retained_begin_.begin(), retained_begin_.end(), size_t(0));
        std::fill(retained_end_.begin(), retained_end_.end(), size_t(0));
    }
    template <class Release>
    void release_own(size_t from_table0, Release&& release) {
        release_own_from(0, from_table0, std::forward<Release>(release));
    }

private:
    bool is_borrowed(size_t t, size_t i) const {
        return t < borrowed_begin_.size() && i >= borrowed_begin_[t] && i < borrowed_end_[t];
    }

    std::vector<std::vector<int32_t>> tables_;
    mutable std::vector<std::span<const int32_t>> views_;
    std::vector<size_t> freed_;          // leading logical pages of each table already reclaimed
    std::vector<size_t> borrowed_begin_; // cached prefix range per table
    std::vector<size_t> borrowed_end_;
    std::vector<size_t> retained_begin_; // tip-window range kept until finish
    std::vector<size_t> retained_end_;
};

// One page table's pool occupancy, as make_room sees it.
struct KvTableUse {
    int n_pages = 0; // mapped
    int used = 0;    // allocated
    int max = 0;     // VA capacity
};
// make_room's targets: per table, the mapped pages that leave `extra` more pages free (`need`) and that rounded up to
// whole `step_pages` steps with a page to spare (`stepped`, the growth hysteresis; capped at max). False when some
// table can't reach `need` within its capacity.
bool kv_growth_targets(std::span<const KvTableUse> use, std::span<const int> extra, int step_pages, TablePages& need,
                       TablePages& stepped);
// Chunks the tables take with `pages` mapped each: every pool maps whole chunks of its own.
size_t kv_chunks_for(std::span<const int> pages, std::span<const size_t> page_bytes, size_t chunk_bytes);

// What a running sequence holds, for the accounting check.
struct SeqHold {
    const SeqPages* pages = nullptr;
    int64_t n_done = 0; // cells written: every table must cover them
};
// The page accounting rule after every step: each table's allocated pages are the sequences' own pages plus the
// prefix cache's VRAM pages for that table, and every sequence's tables cover its written cells with one logical
// length. Returns a description of the first violation, empty when the books balance.
// `window_free` false (--debug window-free=off) permits a windowed table to keep its pages behind the window.
std::string kv_accounting_error(const KvLayout& layout, std::span<const int> used_pages,
                                std::span<const int> cache_vram_pages, std::span<const SeqHold> seqs,
                                bool window_free = true);

} // namespace am::engine_detail
