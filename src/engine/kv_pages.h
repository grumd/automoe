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
// Every table keeps every page of a sequence for now, windowed ones included.
int table_pages_for(const KvLayout& layout, size_t t, int64_t cells);
// Bytes one sequence's cells [0, cells) take across every table.
uint64_t kv_bytes_for(const KvLayout& layout, int64_t cells);

// One sequence's page tables, indexed by table and then logical page (cell / page_tokens), so a kernel addresses
// cell c of table t as tables[t][c / page_tokens]. Pages [0, cached) of table 0 belong to the prefix cache.
class SeqPages {
public:
    void reset(size_t n_tables);
    size_t n_tables() const { return tables_.size(); }
    size_t size(size_t t) const { return tables_[t].size(); }
    std::span<const int32_t> table(size_t t) const { return tables_[t]; }
    // Table 0 starts with the prefix cache's pages (a layout with a prefix cache has one table).
    void assign_cached(std::vector<int32_t> pages);
    // Views of every table for a step: valid until the next change to the tables.
    KvPageTables spans() const;

    // Pages each table still needs to cover cells [0, cells); false when none does.
    bool missing(const KvLayout& layout, int64_t cells, TablePages& out) const;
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
                release(t, tables_[t].back());
                tables_[t].pop_back();
            }
        }
    }
    // Releases every table's pages from logical page `from_table0` of table 0 (and all of the other tables), then
    // empties them: the sequence's own pages at finish.
    template <class Release>
    void release_own(size_t from_table0, Release&& release) {
        for (size_t t = 0; t < tables_.size(); ++t)
            for (size_t i = t == 0 ? from_table0 : 0; i < tables_[t].size(); ++i)
                release(t, tables_[t][i]);
        for (std::vector<int32_t>& v : tables_)
            v.clear();
    }

private:
    std::vector<std::vector<int32_t>> tables_;
    mutable std::vector<std::span<const int32_t>> views_;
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
    int cached_pages = 0; // table 0's leading pages that belong to the prefix cache
    int64_t n_done = 0;   // cells written: every table must cover them
};
// The page accounting rule after every step: each table's allocated pages are the sequences' own pages plus, for
// table 0, the prefix cache's VRAM pages, and every sequence's tables cover its written cells with one logical length.
// Returns a description of the first violation, empty when the books balance.
std::string kv_accounting_error(const KvLayout& layout, std::span<const int> used_pages, int cache_vram_pages,
                                std::span<const SeqHold> seqs);

} // namespace am::engine_detail
