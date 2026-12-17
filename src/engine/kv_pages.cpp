#include "engine/kv_pages.h"

#include <algorithm>
#include <format>
#include <set>
#include <utility>

namespace am::engine_detail {

Status validate_kv_layout(const KvLayout& layout, int page_tokens) {
    if (layout.empty())
        return make_error("KV layout has no page table");
    int full_tables = 0;
    std::set<int> windows;
    for (size_t t = 0; t < layout.size(); ++t) {
        const KvGeometry& g = layout[t];
        if (g.page_tokens != page_tokens)
            return make_error("KV table {} holds pages of {} tokens, the engine uses {}", t, g.page_tokens,
                              page_tokens);
        if (g.block_tokens > 0 && page_tokens % g.block_tokens != 0)
            return make_error("KV pages of {} tokens are not a multiple of table {}'s side-row block {}", page_tokens,
                              t, g.block_tokens);
        if (g.window < 0)
            return make_error("KV table {} has a negative window ({})", t, g.window);
        if (g.window == 0)
            ++full_tables;
        else if (!windows.insert(g.window).second)
            return make_error("KV tables share the window {}: layers with one window share one table", g.window);
        if (KvPool::page_stride_bytes(g) == 0)
            return make_error("KV table {} has an invalid geometry", t);
    }
    if (full_tables > 1)
        return make_error("KV layout has {} tables without a window: those layers share one table", full_tables);
    return {};
}

int table_pages_for(const KvLayout& layout, size_t t, int64_t cells) {
    const int64_t p = layout[t].page_tokens;
    return int((std::max<int64_t>(cells, 0) + p - 1) / p);
}

TablePages context_table_pages(const KvLayout& layout, int context_pages, int64_t chunk_tokens) {
    TablePages pages(layout.size(), 0);
    for (size_t t = 0; t < layout.size(); ++t) {
        const KvGeometry& g = layout[t];
        if (context_pages <= 0) {
            pages[t] = 0;
            continue;
        }
        if (g.window <= 0) {
            pages[t] = context_pages;
            continue;
        }
        const int64_t p = g.page_tokens;
        const int64_t chunk = std::min<int64_t>(chunk_tokens, int64_t(context_pages) * p);
        const int64_t peak = (g.window - 1 + chunk + p - 1) / p + 1;
        pages[t] = int(std::min<int64_t>(context_pages, peak));
    }
    return pages;
}

uint64_t kv_bytes_for(const KvLayout& layout, int64_t cells) {
    uint64_t bytes = 0;
    for (size_t t = 0; t < layout.size(); ++t)
        bytes += uint64_t(table_pages_for(layout, t, cells)) * uint64_t(KvPool::page_stride_bytes(layout[t]));
    return bytes;
}

int table_live_pages_for(const KvLayout& layout, size_t t, int64_t cells) {
    return table_pages_for(layout, t, cells) - int(table_first_live_page(layout, t, cells));
}

int64_t table_first_live_page(const KvLayout& layout, size_t t, int64_t cells) {
    const KvGeometry& g = layout[t];
    if (g.window <= 0)
        return 0;
    return std::max<int64_t>(0, cells - g.window + 1) / g.page_tokens;
}

void SeqPages::reset(size_t n_tables) {
    tables_.assign(n_tables, {});
    views_.clear();
    freed_.assign(n_tables, 0);
}

void SeqPages::assign_cached(std::vector<int32_t> pages) {
    tables_[0] = std::move(pages);
    if (freed_.empty())
        freed_.assign(tables_.size(), 0);
    freed_[0] = 0;
}

int SeqPages::live(size_t t) const {
    int n = 0;
    for (int32_t page : tables_[t])
        n += page >= 0 ? 1 : 0;
    return n;
}

KvPageTables SeqPages::spans() const {
    views_.resize(tables_.size());
    for (size_t t = 0; t < tables_.size(); ++t)
        views_[t] = tables_[t];
    return views_;
}

bool SeqPages::missing(const KvLayout& layout, int64_t cells, TablePages& out) const {
    out.assign(tables_.size(), 0);
    bool any = false;
    for (size_t t = 0; t < tables_.size(); ++t) {
        out[t] = std::max(0, table_pages_for(layout, t, cells) - int(tables_[t].size()));
        any = any || out[t] > 0;
    }
    return any;
}

bool kv_growth_targets(std::span<const KvTableUse> use, std::span<const int> extra, int step_pages, TablePages& need,
                       TablePages& stepped) {
    need.assign(use.size(), 0);
    stepped.assign(use.size(), 0);
    bool ok = true;
    for (size_t t = 0; t < use.size(); ++t) {
        const KvTableUse& u = use[t];
        need[t] = std::max(u.n_pages, u.used + extra[t]);
        stepped[t] = need[t] == u.n_pages ? need[t]
                                          : std::min(u.max, (need[t] + step_pages) / step_pages * step_pages);
        ok = ok && need[t] <= u.max;
    }
    return ok;
}

size_t kv_chunks_for(std::span<const int> pages, std::span<const size_t> page_bytes, size_t chunk_bytes) {
    size_t chunks = 0;
    for (size_t t = 0; t < pages.size(); ++t) {
        const size_t bytes = size_t(pages[t]) * page_bytes[t];
        chunks += bytes == 0 ? 0 : (bytes - 1) / chunk_bytes + 1;
    }
    return chunks;
}

std::string kv_accounting_error(const KvLayout& layout, std::span<const int> used_pages, int cache_vram_pages,
                                std::span<const SeqHold> seqs, bool window_free) {
    TablePages held(layout.size(), 0);
    held[0] = cache_vram_pages;
    for (size_t i = 0; i < seqs.size(); ++i) {
        const SeqHold& h = seqs[i];
        if (h.pages->n_tables() == 0)
            continue; // finished: holds nothing
        if (h.pages->n_tables() != layout.size())
            return std::format("sequence {} has {} page tables, the layout {}", i, h.pages->n_tables(), layout.size());
        if (h.cached_pages < 0 || size_t(h.cached_pages) > h.pages->size(0))
            return std::format("sequence {} has {} cached pages but {} in table 0", i, h.cached_pages,
                               h.pages->size(0));
        for (size_t t = 0; t < layout.size(); ++t) {
            if (h.pages->size(t) != h.pages->size(0))
                return std::format("sequence {}: table {} has {} pages, table 0 {}", i, t, h.pages->size(t),
                                   h.pages->size(0));
            if (int(h.pages->size(t)) < table_pages_for(layout, t, h.n_done))
                return std::format("sequence {}: table {} has {} pages for {} written cells", i, t, h.pages->size(t),
                                   h.n_done);
            if (window_free) {
                const int64_t first_live = table_first_live_page(layout, t, h.n_done);
                for (int64_t p = 0; p < first_live; ++p)
                    if (h.pages->table(t)[size_t(p)] >= 0)
                        return std::format("sequence {}: table {} page {} is behind the window but still allocated",
                                           i, t, p);
                for (int64_t p = first_live; p < int64_t(h.pages->size(t)); ++p)
                    if (h.pages->table(t)[size_t(p)] < 0)
                        return std::format("sequence {}: table {} live page {} is freed", i, t, p);
            }
            held[t] += h.pages->live(t) - (t == 0 ? h.cached_pages : 0);
        }
    }
    for (size_t t = 0; t < layout.size(); ++t)
        if (used_pages[t] != held[t])
            return std::format("table {}: {} pages allocated, {} held (sequences{})", t, used_pages[t], held[t],
                               t == 0 ? std::format(" and {} prefix-cache pages", cache_vram_pages) : "");
    return {};
}

} // namespace am::engine_detail
