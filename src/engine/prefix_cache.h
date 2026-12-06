#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace am {

// The prefix cache (ARCHITECTURE.md 4): a radix tree over whole KV pages, with a GDN state snapshot at the end of
// some nodes. It holds ids only (KvPool pages, StateSlots slots) and returns the ids it lets go; the engine frees
// them. No CUDA, so it is unit-testable without a GPU.
//
// Rules: a reuse point is a page boundary with a snapshot; every leaf ends at a snapshot (coupled eviction: KV past a
// branch's last snapshot is useless and goes with it); a page is written once, so the tree and the sequences that
// read through it share it without copies. A sequence holds a lock on the deepest node it reads through: locked nodes
// and their ancestors keep their KV, and a lock's own node keeps its snapshot.
class PrefixCache {
public:
    struct Node;

    // What a request can reuse: the deepest snapshot at a page boundary P <= prompt size - 1, so the last prompt
    // token is always computed.
    struct Match {
        int tokens = 0;             // P, a multiple of the page size (0: no hit)
        std::vector<int32_t> pages; // the tree's pages covering [0, P), shared with the request
        int snapshot_slot = -1;     // the state after P tokens (-1 when P == 0); restore it with a copy
        Node* lock = nullptr;       // locked until release() (nullptr when P == 0)
    };
    // Ids the tree let go of: the caller frees them.
    struct Evicted {
        std::vector<int32_t> pages;
        std::vector<int> slots;
        bool empty() const { return pages.empty() && slots.empty(); }
    };
    struct Inserted {
        int shared_tokens = 0;  // the tree already had [0, shared_tokens); the caller keeps its pages there
        bool took_slot = false; // false: the tree already had a snapshot at the end, the caller keeps its slot
        Evicted evicted;        // snapshots trimmed to the cap
    };

    // `max_snapshots` caps the snapshots the tree keeps (a policy value); `keep_requests` is how many of the latest
    // admissions keep what they touched off evict_cold().
    PrefixCache(int page_tokens, int max_snapshots, int keep_requests);
    PrefixCache(PrefixCache&&) noexcept;
    PrefixCache& operator=(PrefixCache&&) noexcept;
    ~PrefixCache();

    // Locks the matched node (if any) and marks its path used.
    Match match(std::span<const int32_t> prompt);
    // Counts one admitted request and marks `lock`'s path as touched by it (nullptr for a request without a hit).
    void admitted(Node* lock);
    // Gives the tree tokens[0, L) with the caller's pages and its snapshot of the state after L tokens: L is a
    // positive multiple of the page size and deeper than `lock`, which must be the caller's lock on a node of the same
    // path (or nullptr). The tree takes the pages it doesn't have yet, and the slot unless it has a snapshot at L
    // already. `lock` moves to the node at L. Past the cap, the least recently used snapshots go.
    Inserted insert(std::span<const int32_t> tokens, std::span<const int32_t> pages, int snapshot_slot, Node*& lock);
    // Drops a lock (nullptr is a no-op). Snapshots the lock kept past the cap go.
    Evicted release(Node* lock);

    // Evicts every unlocked leaf none of the last keep_requests admissions touched, and the ancestors that become
    // such leaves.
    Evicted evict_cold();
    // Evicts the least recently used unlocked leaf, those outside the last keep_requests admissions first, and the
    // ancestors that become leaves without a snapshot. Empty when nothing can go.
    Evicted evict_lru();

    int max_snapshots() const;
    int keep_requests() const;
    int snapshots() const;
    int pages() const;
    int max_page() const; // the highest page id the tree holds, -1 when none
    int max_slot() const; // the highest snapshot slot the tree holds, -1 when none
    // Calls fatal() on a broken invariant (tests): a leaf without a snapshot, lock counts, page and slot bookkeeping.
    void check() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace am
