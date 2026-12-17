#pragma once

#include "runtime/kv_pool.h"
#include "runtime/state_slots.h"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace am {

// The prefix cache (ARCHITECTURE.md 4): a radix tree over whole KV pages, with a snapshot at the end of some nodes.
// A snapshot is an optional GDN state slot plus, for every windowed table, the window pages covering
// [P - window + 1, P) (the full table's pages stay on the radix path). A node's pages and snapshot each live in
// VRAM or the RAM tier (PageLocation). The tree holds ids only (KvPool pages, StateSlots slots, in either tier) and
// returns the ids it lets go; the engine copies and frees them. No CUDA, so it is unit-testable without a GPU.
// Window page ids may be shared by several snapshots (a resumed sequence's new tip overlaps its old snapshot's
// window); the tree reference-counts them and returns an id only when its last snapshot goes.
//
// Snapshots are tips (a conversation's latest turn edge, in VRAM unless memory pressure moved it to RAM) or older
// snapshots (in RAM, at least `older_spacing` tokens apart along a path). A model with no state and no windowed
// table has empty snapshots, so any node boundary resumes without a state slot or window pages. Rules the tree keeps
// after every operation:
// - every leaf ends at a snapshot (coupled eviction: KV past a branch's last snapshot is useless and goes with it);
// - a node whose full-table pages are in RAM has only such nodes below it, and a state snapshot in VRAM has its
//   path pages in VRAM;
// - locked nodes (the paths running sequences read through) and their ancestors are never moved or evicted.
// A page is written once, so the tree and the sequences that read through it share it without copies.
class PrefixCache {
public:
    struct Node;

    // Ids the tree let go of, by tier: the caller frees them. Full-table path pages use pages/host_pages; window pages
    // are per table (empty for tables without a window).
    struct Freed {
        std::vector<int32_t> pages, host_pages;
        std::vector<std::vector<int32_t>> window_pages, window_host_pages;
        std::vector<int> slots, host_slots;
        bool empty() const;
    };
    // A request's resume point: the deepest snapshot at a page boundary P <= prompt size - 1, in either tier, so the
    // last prompt token is always computed.
    struct Match {
        int tokens = 0;                // P, a multiple of the page size (0: no hit)
        Node* lock = nullptr;          // locked until release() (nullptr when P == 0)
        int snapshot_slot = -1;        // the state after P tokens; restore it with a copy (-1: no state)
        PageLocation snapshot_at = PageLocation::Vram;
        std::vector<int32_t> pages;      // the VRAM path pages of [0, P) from the start, then
        std::vector<int32_t> host_pages; // the RAM path pages of the rest: copy them into VRAM, then call restored()
        // Window pages of the snapshot at P, per table: the VRAM ids when the matched snapshot's windows are in VRAM,
        // else the RAM ids to restore (copy into VRAM, then call restored_windows()).
        std::vector<std::vector<int32_t>> window_pages, window_host_pages;
    };
    struct Inserted {
        int shared_tokens = 0;       // the tree already had [0, shared_tokens)
        bool took_slot = false;      // false: the tree already had a VRAM snapshot there, the caller keeps its slot
        std::vector<int32_t> dups;   // the caller's pages the tree didn't take (it had its own): the caller frees them
        Freed freed;                 // RAM ids the caller's pages replaced
        // Window pages the tree now holds from the caller's new snapshot (per table): the caller must not free them.
        std::vector<std::vector<int32_t>> window_taken;
    };
    struct Snapshot {
        bool snap = false; // a snapshot exists (even when slot is -1 and there are no window pages)
        int slot = -1;     // -1: no state slot
        PageLocation at = PageLocation::Vram;
        bool tip = false;
        std::vector<std::vector<int32_t>> window; // per table, at window_at
        PageLocation window_at = PageLocation::Vram;
    };
    // A node to move to RAM under VRAM pressure: its VRAM snapshot (a tip) and the VRAM pages that go with it (those
    // no VRAM snapshot below or lock still needs). Empty (node == nullptr) when nothing can move.
    struct Spill {
        Node* node = nullptr;
        int slot = -1; // its VRAM state slot, -1 when absent or in RAM already
        std::vector<int32_t> pages;
        std::vector<std::vector<int32_t>> window_pages; // per table, VRAM window pages to move to RAM
    };

    // A request's tip, the agent turn's edge: the last page boundary at least kTurnEdgeMargin tokens before
    // the prompt end, which covers templates re-rendering the generation prompt differently on the next turn.
    static constexpr int kTurnEdgeMargin = 16;
    static int64_t turn_edge(int64_t n_prompt, int page_tokens) {
        return n_prompt <= kTurnEdgeMargin ? 0 : (n_prompt - kTurnEdgeMargin) / page_tokens * page_tokens;
    }

    // `windows[t]` is the sliding window of table t (0 = the full table, at most one); empty = one full table.
    PrefixCache(int page_tokens, int older_spacing, std::vector<int> windows = {});
    PrefixCache(PrefixCache&&) noexcept;
    PrefixCache& operator=(PrefixCache&&) noexcept;
    ~PrefixCache();

    // Locks the matched node (if any) and marks its path used.
    Match match(std::span<const int32_t> prompt);
    // The match's RAM pages are now in these VRAM pages (in order): the path's nodes move to VRAM. Returns the RAM
    // pages to free.
    Freed restored(Node* lock, std::span<const int32_t> pages);
    // Gives the tree tokens[0, L) with the caller's VRAM path pages, window pages (per table, covering that table's
    // live pages at L) and a VRAM snapshot of the state after L tokens, as a tip: L is a positive multiple of the page
    // size and deeper than `lock`, which must be the caller's lock on a node of the same path (or nullptr). RAM nodes
    // on the path take the caller's pages instead. `snapshot_slot` may be -1 for a stateless snapshot; `window_pages`
    // may be empty only when no table has a window. `lock` moves to the node at L.
    Inserted insert_tip(std::span<const int32_t> tokens, std::span<const int32_t> pages, int snapshot_slot, Node*& lock,
                        std::span<const std::vector<int32_t>> window_pages = {});
    Snapshot snapshot(const Node* node) const;
    // Whether retire() keeps `node`'s tip as an older snapshot: it is at least older_spacing tokens past the previous
    // snapshot on its path (the start counts as one).
    bool keeps(const Node* node) const;
    // `node`'s tip becomes an older snapshot (a conversation wrote a newer tip below it): kept in RAM when keeps() says
    // so, else discarded. A kept VRAM state slot moves to `host_slot`, its VRAM window pages to `host_window_pages`
    // (which the caller has copied them into; -1 or an empty table vector when the RAM tier couldn't take them:
    // discarded then). No-op unless `node` holds a tip.
    Freed retire(Node* node, int host_slot, std::span<const std::vector<int32_t>> host_window_pages = {});
    // Drops a lock (nullptr is a no-op).
    void release(Node* lock);

    // The least recently used unlocked node with something in VRAM to move to RAM.
    Spill spill_lru_tip() const;
    // `spill`'s snapshot and pages were copied into these RAM ids: the nodes move to RAM. A spilled tip stays its
    // conversation's resume point. Returns the VRAM ids to free.
    Freed spilled(const Spill& spill, std::span<const int32_t> host_pages, int host_slot,
                  std::span<const std::vector<int32_t>> host_window_pages = {});
    // The locked snapshot's RAM window pages were copied into these VRAM ids: the snapshot's window pages move to VRAM.
    // Returns the RAM ids to free.
    Freed restored_windows(Node* lock, std::span<const std::vector<int32_t>> vram_window_pages);
    // Evicts `spill`'s node instead (the RAM tier couldn't take it), coupled with the ancestors it leaves as leaves
    // without a snapshot.
    Freed drop(const Spill& spill);
    // Frees the least recently used unlocked snapshot in RAM: a leaf with its KV (coupled), else an internal one alone.
    // Empty when nothing in RAM can go.
    Freed drop_lru_ram();

    int snapshots(PageLocation at) const;
    int pages(PageLocation at) const;
    int pages(PageLocation at, size_t table) const; // one table's pages in that tier
    int max_page() const;                            // the highest VRAM page id the tree holds, -1 when none
    int max_page(size_t table) const;                // one table's highest VRAM page id, -1 when none
    int max_slot() const; // the highest VRAM snapshot slot the tree holds, -1 when none
    const std::vector<int>& windows() const;
    int full_table() const; // the table whose pages are on the radix path, -1 when every table is windowed
    // Calls fatal() on a broken invariant (tests): the rules above, lock counts, page and slot bookkeeping.
    void check() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace am
