// The prefix cache's radix tree. Tree shape from Lowtide (https://github.com/grumd/lowtide, commit 8e714fc):
// python/freetoken/kvcache/hybrid_radix_cache.py (lock counts, leaf-first eviction, a snapshot freed with the KV after
// it). No code copied.
#include "engine/prefix_cache.h"

#include "base/log.h"

#include <algorithm>
#include <limits>
#include <map>
#include <numeric>
#include <utility>

namespace am {

namespace {

constexpr PageLocation kVram = PageLocation::Vram;
constexpr PageLocation kHost = PageLocation::Host;

int tier(PageLocation at) {
    return at == kVram ? 0 : 1;
}

} // namespace

struct PrefixCache::Node {
    Node* parent = nullptr;
    std::vector<int32_t> tokens; // whole pages
    std::vector<int32_t> pages;  // the full table's path pages, tokens.size() / page_tokens ids, in `pages_at`
    PageLocation pages_at = kVram;
    int end = 0; // tokens from the root to this node's end
    bool snap = false;
    int slot = -1; // optional state snapshot after `end` tokens, in `slot_at`
    PageLocation slot_at = kVram;
    bool tip = false; // the snapshot is a conversation's tip (else an older snapshot)
    std::vector<std::vector<int32_t>> win; // per table window pages for the snapshot, in `win_at`
    PageLocation win_at = kVram;
    std::vector<std::unique_ptr<Node>> children;
    int locks = 0;   // locks on this node and below: none of this path may move or go
    int holders = 0; // locks on this node itself
    uint64_t last_used = 0;

    bool leaf() const { return children.empty(); }
    bool all_children_in_ram(const Node* except = nullptr) const {
        return std::ranges::all_of(
            children, [&](const std::unique_ptr<Node>& c) { return c.get() == except || c->pages_at == kHost; });
    }
};

struct PrefixCache::Impl {
    int page = 0;
    int spacing = 0;
    std::vector<int> windows; // per table, 0 = the table whose pages are on the radix path
    int full = -1;            // index of the full table, -1 when all tables are windowed
    Node root;
    uint64_t tick = 0;
    // Window page reference counts per tier and table (windowed tables only; other entries stay empty).
    std::vector<std::map<int32_t, int>> win_vram, win_host;

    bool windowed(size_t t) const { return t < windows.size() && windows[t] > 0; }
    bool has_windows() const { return std::ranges::any_of(windows, [](int w) { return w > 0; }); }
    int window_page_count(size_t t, int tokens) const {
        const int pages = (tokens + page - 1) / page;
        const int64_t first = std::max<int64_t>(0, int64_t(tokens) - windows[t] + 1) / page;
        return pages - int(first);
    }
    bool node_windows_present(const Node& n) const {
        return std::ranges::any_of(n.win, [](const std::vector<int32_t>& v) { return !v.empty(); });
    }
    bool snapshot_in_vram(const Node& n) const {
        if (!n.snap)
            return false;
        return (n.slot < 0 || n.slot_at == kVram) && (!node_windows_present(n) || n.win_at == kVram);
    }
    bool snapshot_has_vram_window(const Node& n) const { return node_windows_present(n) && n.win_at == kVram; }
    PageLocation snapshot_tier(const Node& n) const {
        if (n.slot >= 0)
            return n.slot_at;
        if (node_windows_present(n))
            return n.win_at;
        return kVram;
    }
    std::map<int32_t, int>& win_map(PageLocation at, size_t t) {
        return at == kVram ? win_vram[t] : win_host[t];
    }

    void give_window(Freed& out, PageLocation at, size_t t, int32_t id) const {
        auto& v = at == kVram ? out.window_pages : out.window_host_pages;
        if (v.size() < windows.size())
            v.resize(windows.size());
        v[t].push_back(id);
    }
    void hold_window(size_t t, PageLocation at, int32_t id) { ++win_map(at, t)[id]; }
    void release_window(size_t t, PageLocation at, int32_t id, Freed& out) {
        auto& mp = win_map(at, t);
        auto it = mp.find(id);
        if (it == mp.end())
            fatal("PrefixCache: releasing a window page {} of table {} that is not held", id, t);
        if (--it->second == 0) {
            mp.erase(it);
            give_window(out, at, t, id);
        }
    }

    // Adds the snapshot's window refs (node.win into win_vram/host) and slot/snapshot count bookkeeping is derived.
    void hold_node_windows(Node* n) {
        if (n->win.size() < windows.size())
            n->win.resize(windows.size());
        for (size_t t = 0; t < windows.size(); ++t)
            if (!n->win[t].empty())
                for (int32_t id : n->win[t])
                    hold_window(t, n->win_at, id);
    }
    void drop_node_windows(Node* n, Freed& out) {
        const PageLocation at = n->win_at;
        for (size_t t = 0; t < n->win.size(); ++t) {
            for (int32_t id : n->win[t])
                release_window(t, at, id, out);
            n->win[t].clear();
        }
        n->win_at = kVram;
    }
    void clear_snapshot(Node* n, Freed& out) {
        if (!n->snap)
            return;
        if (n->slot >= 0) {
            (n->slot_at == kVram ? out.slots : out.host_slots).push_back(n->slot);
            n->slot = -1;
            n->slot_at = kVram;
        }
        drop_node_windows(n, out);
        n->snap = false;
        n->tip = false;
    }

    bool page_matches(const Node& child, std::span<const int32_t> tokens, size_t pos, size_t page_idx) const {
        const size_t off = page_idx * size_t(page);
        return std::equal(child.tokens.begin() + long(off), child.tokens.begin() + long(off) + page,
                          tokens.begin() + long(pos + off));
    }

    // The child whose first page is tokens[pos, pos + page), if there is one and the tokens have a whole page there.
    Node* child_at(Node& n, std::span<const int32_t> tokens, size_t pos) const {
        if (pos + size_t(page) > tokens.size())
            return nullptr;
        for (auto& c : n.children)
            if (page_matches(*c, tokens, pos, 0))
                return c.get();
        return nullptr;
    }

    void touch(Node* n) {
        for (; n != &root; n = n->parent)
            n->last_used = tick;
    }

    void lock(Node* n) {
        ++n->holders;
        for (; n != &root; n = n->parent)
            ++n->locks;
    }

    void unlock(Node* n) {
        if (n->holders <= 0)
            fatal("PrefixCache: unlocking a node nobody holds");
        --n->holders;
        for (; n != &root; n = n->parent)
            --n->locks;
    }

    // Splits `n` after its first `n_head` pages: the new parent takes them (same tier), `n` keeps the rest (and its
    // snapshot).
    Node* split(Node* n, size_t n_head) {
        auto mid = std::make_unique<Node>();
        const size_t n_tok = n_head * size_t(page);
        mid->parent = n->parent;
        mid->tokens.assign(n->tokens.begin(), n->tokens.begin() + long(n_tok));
        mid->pages.assign(n->pages.begin(), n->pages.begin() + long(n_head));
        mid->pages_at = n->pages_at;
        mid->end = n->end - int(n->tokens.size() - n_tok);
        mid->locks = n->locks;
        mid->last_used = n->last_used;
        mid->win.resize(windows.size());
        n->tokens.erase(n->tokens.begin(), n->tokens.begin() + long(n_tok));
        n->pages.erase(n->pages.begin(), n->pages.begin() + long(n_head));
        Node* raw = mid.get();
        for (auto& c : n->parent->children) {
            if (c.get() == n) {
                mid->children.push_back(std::move(c));
                c = std::move(mid);
                break;
            }
        }
        n->parent = raw;
        return raw;
    }

    template <class F>
    void for_each(F&& f) const {
        std::vector<const Node*> stack{&root};
        while (!stack.empty()) {
            const Node* n = stack.back();
            stack.pop_back();
            if (n != &root)
                f(*n);
            for (const auto& c : n->children)
                stack.push_back(c.get());
        }
    }

    // Every node, for picking victims (the tree holds a few dozen nodes).
    std::vector<Node*> nodes() const {
        std::vector<Node*> out;
        std::vector<Node*> stack{const_cast<Node*>(&root)};
        while (!stack.empty()) {
            Node* n = stack.back();
            stack.pop_back();
            if (n != &root)
                out.push_back(n);
            for (const auto& c : n->children)
                stack.push_back(c.get());
        }
        return out;
    }

    static void give(Freed& out, PageLocation at, int slot) {
        (at == kVram ? out.slots : out.host_slots).push_back(slot);
    }

    static void give(Freed& out, PageLocation at, std::span<const int32_t> pages) {
        std::vector<int32_t>& v = at == kVram ? out.pages : out.host_pages;
        v.insert(v.end(), pages.begin(), pages.end());
    }

    void set_pages(Node* n, std::vector<int32_t> pages, PageLocation at) {
        n->pages = std::move(pages);
        n->pages_at = at;
    }

    // Unlinks an unlocked leaf and gives back its pages and snapshot. Returns its parent.
    Node* remove_leaf(Node* n, Freed& out) {
        if (!n->leaf() || n->locks != 0 || n == &root)
            fatal("PrefixCache: evicting a node that is locked or has children");
        clear_snapshot(n, out);
        if (!n->pages.empty())
            give(out, n->pages_at, n->pages);
        Node* parent = n->parent;
        std::erase_if(parent->children, [n](const std::unique_ptr<Node>& c) { return c.get() == n; });
        return parent;
    }

    // Coupled eviction: a leaf, then every ancestor it leaves as a leaf without a snapshot.
    void evict_leaf(Node* n, Freed& out) {
        Node* p = remove_leaf(n, out);
        while (p != &root && p->leaf() && !p->snap && p->locks == 0)
            p = remove_leaf(p, out);
    }

    // The end of the nearest snapshot above `n` (0 when none: the start counts as one).
    int previous_snapshot_end(const Node* n) const {
        for (const Node* p = n->parent; p != &root; p = p->parent)
            if (p->snap)
                return p->end;
        return 0;
    }
};

bool PrefixCache::Freed::empty() const {
    if (!pages.empty() || !host_pages.empty() || !slots.empty() || !host_slots.empty())
        return false;
    for (const auto& v : window_pages)
        if (!v.empty())
            return false;
    for (const auto& v : window_host_pages)
        if (!v.empty())
            return false;
    return true;
}

PrefixCache::PrefixCache(int page_tokens, int older_spacing, std::vector<int> windows)
    : impl_(std::make_unique<Impl>()) {
    if (page_tokens < 1 || older_spacing < 0)
        fatal("PrefixCache: invalid page size {} or spacing {}", page_tokens, older_spacing);
    if (windows.empty())
        windows = {0};
    int fulls = 0;
    for (size_t t = 0; t < windows.size(); ++t) {
        if (windows[t] < 0)
            fatal("PrefixCache: negative window {} for table {}", windows[t], t);
        if (windows[t] == 0) {
            if (++fulls > 1)
                fatal("PrefixCache: more than one table without a window");
            impl_->full = int(t);
        }
    }
    impl_->page = page_tokens;
    impl_->spacing = older_spacing;
    impl_->windows = std::move(windows);
    impl_->win_vram.resize(impl_->windows.size());
    impl_->win_host.resize(impl_->windows.size());
}

PrefixCache::PrefixCache(PrefixCache&&) noexcept = default;
PrefixCache& PrefixCache::operator=(PrefixCache&&) noexcept = default;
PrefixCache::~PrefixCache() = default;

const std::vector<int>& PrefixCache::windows() const {
    return impl_->windows;
}

int PrefixCache::full_table() const {
    return impl_->full;
}

PrefixCache::Match PrefixCache::match(std::span<const int32_t> prompt) {
    Impl& m = *impl_;
    ++m.tick;
    // A usable node ends at or before the second-to-last prompt token.
    const size_t limit = prompt.empty() ? 0 : prompt.size() - 1;
    Node* node = &m.root;
    Node* best = nullptr;
    size_t pos = 0;
    for (;;) {
        Node* c = m.child_at(*node, prompt, pos);
        if (c == nullptr || pos + c->tokens.size() > limit ||
            !std::equal(c->tokens.begin(), c->tokens.end(), prompt.begin() + long(pos)))
            break;
        node = c;
        pos += c->tokens.size();
        if (node->snap)
            best = node;
    }
    if (best == nullptr)
        return {};
    Match out;
    out.tokens = best->end;
    out.snapshot_slot = best->slot;
    out.snapshot_at = best->slot >= 0 ? best->slot_at : kVram;
    out.lock = best;
    out.window_pages.assign(m.windows.size(), {});
    out.window_host_pages.assign(m.windows.size(), {});
    if (m.node_windows_present(*best)) {
        auto& dst = best->win_at == kVram ? out.window_pages : out.window_host_pages;
        dst = best->win;
    }
    std::vector<const Node*> path;
    for (const Node* n = best; n != &m.root; n = n->parent)
        path.push_back(n);
    for (auto it = path.rbegin(); it != path.rend(); ++it) {
        std::vector<int32_t>& v = (*it)->pages_at == kVram ? out.pages : out.host_pages;
        v.insert(v.end(), (*it)->pages.begin(), (*it)->pages.end());
    }
    m.lock(best);
    m.touch(best);
    return out;
}

PrefixCache::Freed PrefixCache::restored(Node* lock, std::span<const int32_t> pages) {
    Impl& m = *impl_;
    std::vector<Node*> in_ram; // the path's RAM nodes, root side first (a suffix of the path)
    for (Node* n = lock; n != nullptr && n != &m.root; n = n->parent)
        if (n->pages_at == kHost)
            in_ram.push_back(n);
    std::ranges::reverse(in_ram);
    size_t want = 0;
    for (const Node* n : in_ram)
        want += n->pages.size();
    if (lock == nullptr || lock->holders == 0 || want != pages.size())
        fatal("PrefixCache::restored: {} pages for {} RAM pages on a locked path", pages.size(), want);
    Freed out;
    size_t at = 0;
    for (Node* n : in_ram) {
        Impl::give(out, kHost, n->pages);
        std::vector<int32_t> ids(pages.begin() + long(at), pages.begin() + long(at + n->pages.size()));
        at += n->pages.size();
        m.set_pages(n, std::move(ids), kVram);
    }
    return out;
}

PrefixCache::Freed PrefixCache::restored_windows(Node* lock, std::span<const std::vector<int32_t>> vram_window_pages) {
    Impl& m = *impl_;
    Freed out;
    if (lock == nullptr || lock->holders == 0 || !lock->snap || !m.node_windows_present(*lock) ||
        lock->win_at != kHost)
        fatal("PrefixCache::restored_windows: the locked node has no RAM window snapshot");
    if (vram_window_pages.size() != m.windows.size())
        fatal("PrefixCache::restored_windows: {} tables, the layout has {}", vram_window_pages.size(),
              m.windows.size());
    for (size_t t = 0; t < m.windows.size(); ++t) {
        if (lock->win[t].size() != vram_window_pages[t].size())
            fatal("PrefixCache::restored_windows: table {} gets {} pages for {}", t, vram_window_pages[t].size(),
                  lock->win[t].size());
    }
    for (size_t t = 0; t < m.windows.size(); ++t) {
        for (int32_t id : lock->win[t])
            m.release_window(t, kHost, id, out);
        lock->win[t].assign(vram_window_pages[t].begin(), vram_window_pages[t].end());
    }
    lock->win_at = kVram;
    for (size_t t = 0; t < m.windows.size(); ++t)
        for (int32_t id : lock->win[t])
            m.hold_window(t, kVram, id);
    return out;
}

PrefixCache::Inserted PrefixCache::insert_tip(std::span<const int32_t> tokens, std::span<const int32_t> pages,
                                              int snapshot_slot, Node*& lock,
                                              std::span<const std::vector<int32_t>> window_pages) {
    Impl& m = *impl_;
    const size_t page = size_t(m.page);
    const int lock_end = lock != nullptr ? lock->end : 0;
    if (tokens.empty() || tokens.size() % page != 0 || int64_t(tokens.size()) <= lock_end ||
        snapshot_slot < -1 || tokens.size() > size_t(std::numeric_limits<int>::max()))
        fatal("PrefixCache::insert_tip: {} tokens, slot {}, lock at {}", tokens.size(), snapshot_slot, lock_end);
    const size_t n_pages = tokens.size() / page;
    if (m.full >= 0 ? pages.size() != n_pages : !pages.empty())
        fatal("PrefixCache::insert_tip: {} pages for {} tokens (full table {})", pages.size(), tokens.size(), m.full);
    if (!window_pages.empty() && window_pages.size() != m.windows.size())
        fatal("PrefixCache::insert_tip: {} window tables, the layout has {}", window_pages.size(), m.windows.size());
    for (size_t t = 0; t < m.windows.size(); ++t) {
        const size_t want = m.windowed(t) ? size_t(m.window_page_count(t, int(tokens.size()))) : 0;
        const size_t got = window_pages.empty() ? 0 : window_pages[t].size();
        if (got != want)
            fatal("PrefixCache::insert_tip: table {} has {} window pages for {} tokens, expected {}", t, got,
                  tokens.size(), want);
    }
    ++m.tick;
    Inserted out;
    out.window_taken.assign(m.windows.size(), {});
    Node* node = &m.root;
    size_t pos = 0;
    while (pos < tokens.size()) {
        Node* c = m.child_at(*node, tokens, pos);
        if (c == nullptr)
            break;
        size_t matched = 1;
        const size_t child_pages = c->tokens.size() / page;
        const size_t avail = std::min(child_pages, (tokens.size() - pos) / page);
        while (matched < avail && m.page_matches(*c, tokens, pos, matched))
            ++matched;
        if (matched < child_pages)
            c = m.split(c, matched);
        if (m.full >= 0) {
            const std::span<const int32_t> mine = pages.subspan(pos / page, c->pages.size());
            if (c->pages_at == kHost) {
                // The caller computed these pages in VRAM: the node takes them, so nothing in RAM is above VRAM.
                Impl::give(out.freed, kHost, c->pages);
                m.set_pages(c, std::vector<int32_t>(mine.begin(), mine.end()), kVram);
            } else {
                for (size_t i = 0; i < mine.size(); ++i)
                    if (mine[i] != c->pages[i])
                        out.dups.push_back(mine[i]);
            }
        }
        node = c;
        pos += matched * page;
    }
    out.shared_tokens = int(pos);
    if (pos < tokens.size()) {
        auto leaf = std::make_unique<Node>();
        leaf->parent = node;
        leaf->tokens.assign(tokens.begin() + long(pos), tokens.end());
        leaf->end = int(tokens.size());
        leaf->win.resize(m.windows.size());
        Node* raw = leaf.get();
        node->children.push_back(std::move(leaf));
        if (m.full >= 0)
            m.set_pages(raw, std::vector<int32_t>(pages.begin() + long(pos / page), pages.end()), kVram);
        node = raw;
    }
    if (m.node_windows_present(*node))
        node->win.resize(m.windows.size());
    if (m.snapshot_in_vram(*node)) {
        node->tip = true; // another conversation's VRAM snapshot is already here: the caller keeps its ids
    } else if (node->holders != 0) {
        // Another sequence is reading this node's snapshot (possibly a mixed VRAM-window/RAM-slot snapshot after a
        // restore). Replacing it would free pages that sequence borrows. Keep it and let the caller free its own
        // slot/window pages; the caller still gets the radix path and duplicates back.
    } else {
        m.clear_snapshot(node, out.freed);
        node->snap = true;
        node->tip = true;
        node->slot = snapshot_slot >= 0 ? snapshot_slot : -1;
        node->slot_at = kVram;
        if (snapshot_slot >= 0)
            out.took_slot = true;
        node->win.resize(m.windows.size());
        if (!window_pages.empty()) {
            for (size_t t = 0; t < m.windows.size(); ++t)
                node->win[t].assign(window_pages[t].begin(), window_pages[t].end());
            node->win_at = kVram;
            m.hold_node_windows(node);
            out.window_taken = node->win;
        }
    }
    bool on_path = lock == nullptr;
    for (const Node* n = node; !on_path && n != &m.root; n = n->parent)
        on_path = n == lock;
    if (!on_path)
        fatal("PrefixCache::insert_tip: the caller's lock isn't on the inserted path");
    m.lock(node);
    if (lock != nullptr)
        m.unlock(lock);
    lock = node;
    m.touch(node);
    return out;
}

PrefixCache::Snapshot PrefixCache::snapshot(const Node* node) const {
    if (node == nullptr || !node->snap)
        return {};
    return {.snap = true,
            .slot = node->slot,
            .at = node->slot_at,
            .tip = node->tip,
            .window = node->win,
            .window_at = node->win_at};
}

bool PrefixCache::keeps(const Node* node) const {
    return node != nullptr && node->snap && node->tip &&
           node->end - impl_->previous_snapshot_end(node) >= impl_->spacing;
}

PrefixCache::Freed PrefixCache::retire(Node* node, int host_slot,
                                      std::span<const std::vector<int32_t>> host_window_pages) {
    Impl& m = *impl_;
    Freed out;
    if (node == nullptr || !node->snap || !node->tip) {
        if (host_slot >= 0)
            fatal("PrefixCache::retire: a RAM slot for a node without a tip");
        return out;
    }
    // The caller copied a kept snapshot's VRAM slot/window pages into these RAM ids. If a locked node cannot be
    // retired (or the copy turns out unused), return the ids to the caller instead of keeping or leaking them.
    const auto return_unused_windows = [&] {
        if (host_window_pages.size() > out.window_host_pages.size())
            out.window_host_pages.resize(host_window_pages.size());
        for (size_t t = 0; t < host_window_pages.size(); ++t)
            out.window_host_pages[t].insert(out.window_host_pages[t].end(), host_window_pages[t].begin(),
                                            host_window_pages[t].end());
    };
    const auto return_unused_host = [&] {
        if (host_slot >= 0)
            out.host_slots.push_back(host_slot);
        return_unused_windows();
    };
    if (node->holders != 0) {
        // A sequence resumed from this snapshot and still borrows its window pages. Do not move or discard it until
        // that holder finishes and retires it; keeping the tip in VRAM is safe (spill sees its lock and skips it).
        return_unused_host();
        return out;
    }
    const bool keep = keeps(node);
    const bool slot_vram = node->slot >= 0 && node->slot_at == kVram;
    const bool win_vram = m.snapshot_has_vram_window(*node);
    bool can_move = true;
    if (keep && slot_vram && host_slot < 0)
        can_move = false;
    if (keep && win_vram) {
        if (host_window_pages.size() != m.windows.size())
            can_move = false;
        else
            for (size_t t = 0; t < m.windows.size(); ++t)
                if (node->win[t].size() != host_window_pages[t].size())
                    can_move = false;
    }
    if (keep && (!slot_vram && !win_vram)) {
        return_unused_host();
        node->tip = false; // already an empty or all-RAM snapshot
        return out;
    }
    if (keep && can_move) {
        if (slot_vram) {
            Impl::give(out, kVram, node->slot);
            node->slot = host_slot;
            node->slot_at = kHost;
        } else if (host_slot >= 0) {
            out.host_slots.push_back(host_slot); // caller passed a slot for an already-RAM/mixed snapshot
        }
        if (win_vram) {
            for (size_t t = 0; t < m.windows.size(); ++t) {
                for (int32_t id : node->win[t])
                    m.release_window(t, kVram, id, out);
                node->win[t].assign(host_window_pages[t].begin(), host_window_pages[t].end());
            }
            node->win_at = kHost;
            for (size_t t = 0; t < m.windows.size(); ++t)
                for (int32_t id : node->win[t])
                    m.hold_window(t, kHost, id);
        } else {
            return_unused_windows();
        }
        node->tip = false;
        return out;
    }
    if (keep && host_slot >= 0 && !slot_vram)
        fatal("PrefixCache::retire: a RAM slot for a snapshot that isn't kept in VRAM");
    bool any_host_window = false;
    for (const auto& v : host_window_pages)
        any_host_window = any_host_window || !v.empty();
    if (keep && !win_vram && any_host_window)
        fatal("PrefixCache::retire: RAM window pages for a snapshot that isn't kept in VRAM");
    return_unused_host();
    m.clear_snapshot(node, out);
    if (node->leaf() && node->locks == 0)
        m.evict_leaf(node, out);
    return out;
}

void PrefixCache::release(Node* lock) {
    if (lock != nullptr)
        impl_->unlock(lock);
}

PrefixCache::Spill PrefixCache::spill_lru_tip() const {
    const Impl& m = *impl_;
    Spill best;
    uint64_t best_used = 0;
    for (Node* n : m.nodes()) {
        if (n->locks != 0 || (best.node != nullptr && n->last_used >= best_used))
            continue;
        Spill s;
        s.node = n;
        s.window_pages.assign(m.windows.size(), {});
        s.slot = n->snap && n->slot >= 0 && n->slot_at == kVram ? n->slot : -1;
        if (n->snap && m.snapshot_has_vram_window(*n))
            s.window_pages = n->win;
        // Pages go up the path while nothing else in VRAM (a snapshot, a lock, another branch) needs them.
        std::vector<const Node*> path;
        const Node* from = nullptr;
        for (const Node* p = n; p != &m.root; from = p, p = p->parent) {
            const bool snapshot_stays = p != n && p->snap && m.snapshot_tier(*p) == kVram;
            // An all-window layout has no full-table path pages: no node is a path spill candidate.
            if (p->pages.empty() || p->pages_at != kVram || p->locks != 0 || snapshot_stays ||
                !p->all_children_in_ram(from))
                break;
            path.push_back(p);
        }
        bool any_window = false;
        for (const auto& v : s.window_pages)
            any_window = any_window || !v.empty();
        if (s.slot < 0 && path.empty() && !any_window)
            continue;
        for (auto it = path.rbegin(); it != path.rend(); ++it)
            s.pages.insert(s.pages.end(), (*it)->pages.begin(), (*it)->pages.end());
        best = std::move(s);
        best_used = n->last_used;
    }
    return best;
}

PrefixCache::Freed PrefixCache::spilled(const Spill& spill, std::span<const int32_t> host_pages, int host_slot,
                                        std::span<const std::vector<int32_t>> host_window_pages) {
    Impl& m = *impl_;
    Node* n = spill.node;
    if (n == nullptr || n->locks != 0 || host_pages.size() != spill.pages.size() ||
        (spill.slot >= 0) != (host_slot >= 0))
        fatal("PrefixCache::spilled: {} RAM pages for {}, RAM slot {} for VRAM slot {}", host_pages.size(),
              spill.pages.size(), host_slot, spill.slot);
    Freed out;
    bool window_move = false;
    for (const auto& v : spill.window_pages)
        window_move = window_move || !v.empty();
    if (window_move) {
        if (host_window_pages.size() != m.windows.size() || spill.window_pages.size() != m.windows.size())
            fatal("PrefixCache::spilled: {} window tables for {}", host_window_pages.size(), m.windows.size());
        for (size_t t = 0; t < m.windows.size(); ++t)
            if (spill.window_pages[t].size() != host_window_pages[t].size())
                fatal("PrefixCache::spilled: table {} gets {} RAM pages for {}", t, host_window_pages[t].size(),
                      spill.window_pages[t].size());
    }
    if (spill.slot >= 0) {
        Impl::give(out, kVram, n->slot);
        n->slot = host_slot;
        n->slot_at = kHost;
    }
    if (window_move) {
        for (size_t t = 0; t < m.windows.size(); ++t) {
            if (spill.window_pages[t].empty())
                continue;
            for (int32_t id : spill.window_pages[t])
                m.release_window(t, kVram, id, out);
            n->win[t].assign(host_window_pages[t].begin(), host_window_pages[t].end());
        }
        n->win_at = kHost;
        for (size_t t = 0; t < m.windows.size(); ++t) {
            if (spill.window_pages[t].empty())
                continue;
            for (int32_t id : n->win[t])
                m.hold_window(t, kHost, id);
        }
    }
    // The moving nodes, deepest first; their pages are the tail of spill.pages.
    size_t end = spill.pages.size();
    if (end > 0) {
        for (Node* p = n; end > 0; p = p->parent) {
            const size_t k = p->pages.size();
            if (k > end || !std::equal(p->pages.begin(), p->pages.end(), spill.pages.begin() + long(end - k)))
                fatal("PrefixCache::spilled: the tree changed since spill_lru_tip()");
            Impl::give(out, kVram, p->pages);
            m.set_pages(p, std::vector<int32_t>(host_pages.begin() + long(end - k), host_pages.begin() + long(end)),
                        kHost);
            end -= k;
        }
    }
    return out;
}

PrefixCache::Freed PrefixCache::drop(const Spill& spill) {
    Freed out;
    Node* n = spill.node;
    if (n == nullptr || n->locks != 0)
        fatal("PrefixCache::drop: no unlocked node");
    impl_->clear_snapshot(n, out);
    if (n->leaf())
        impl_->evict_leaf(n, out);
    return out;
}

PrefixCache::Freed PrefixCache::drop_lru_ram() {
    Impl& m = *impl_;
    Node* victim = nullptr;
    const auto has_ram_snapshot = [&](const Node* n) {
        if (!n->snap)
            return false;
        if (n->slot >= 0 && n->slot_at == kHost)
            return true;
        return m.node_windows_present(*n) && n->win_at == kHost;
    };
    for (Node* n : m.nodes()) {
        if (n->locks != 0 || !has_ram_snapshot(n))
            continue;
        // Leaves first (they free their KV too), then least recently used.
        const auto key = [](const Node* x) { return std::pair{!x->leaf(), x->last_used}; };
        if (victim == nullptr || key(n) < key(victim))
            victim = n;
    }
    Freed out;
    if (victim == nullptr)
        return out;
    m.clear_snapshot(victim, out);
    if (victim->leaf())
        m.evict_leaf(victim, out);
    return out;
}

int PrefixCache::snapshots(PageLocation at) const {
    int n = 0;
    impl_->for_each([&](const Node& node) {
        if (node.snap && impl_->snapshot_tier(node) == at)
            ++n;
    });
    return n;
}

int PrefixCache::pages(PageLocation at, size_t table) const {
    const Impl& m = *impl_;
    if (table >= m.windows.size())
        fatal("PrefixCache::pages: no table {}", table);
    if (int(table) == m.full) {
        int n = 0;
        m.for_each([&](const Node& node) {
            if (node.pages_at == at)
                n += int(node.pages.size());
        });
        return n;
    }
    if (!m.windowed(table))
        return 0;
    return int((at == kVram ? m.win_vram[table] : m.win_host[table]).size());
}

int PrefixCache::pages(PageLocation at) const {
    int n = 0;
    for (size_t t = 0; t < impl_->windows.size(); ++t)
        n += pages(at, t);
    return n;
}

int PrefixCache::max_page(size_t table) const {
    const Impl& m = *impl_;
    if (table >= m.windows.size())
        fatal("PrefixCache::max_page: no table {}", table);
    int top = -1;
    if (int(table) == m.full) {
        m.for_each([&](const Node& n) {
            if (n.pages_at == kVram)
                for (int32_t p : n.pages)
                    top = std::max(top, int(p));
        });
    } else if (m.windowed(table) && !m.win_vram[table].empty()) {
        top = m.win_vram[table].rbegin()->first;
    }
    return top;
}

int PrefixCache::max_page() const {
    int top = -1;
    for (size_t t = 0; t < impl_->windows.size(); ++t)
        top = std::max(top, max_page(t));
    return top;
}

int PrefixCache::max_slot() const {
    int top = -1;
    impl_->for_each([&](const Node& n) {
        if (n.snap && n.slot >= 0 && n.slot_at == kVram)
            top = std::max(top, n.slot);
    });
    return top;
}

void PrefixCache::check() const {
    const Impl& m = *impl_;
    std::vector<int32_t> path_ids[2];
    std::vector<int> slot_ids[2];
    std::vector<std::map<int32_t, int>> win_vram(m.windows.size()), win_host(m.windows.size());
    m.for_each([&](const Node& n) {
        const size_t npages = size_t(m.page);
        if (n.leaf() && !n.snap)
            fatal("PrefixCache: a leaf at {} without a snapshot", n.end);
        if (!n.snap && (n.slot >= 0 || m.node_windows_present(n) || n.tip))
            fatal("PrefixCache: a node at {} without a snapshot holds snapshot state", n.end);
        if (n.pages_at == kHost && !n.all_children_in_ram())
            fatal("PrefixCache: VRAM pages below RAM pages at {}", n.end);
        if (n.snap && n.slot >= 0 && n.slot_at == kVram && m.full >= 0 && n.pages_at != kVram)
            fatal("PrefixCache: a VRAM snapshot at {} with its pages in RAM", n.end);
        if (n.snap && !n.tip && n.slot >= 0 && n.slot_at != kHost)
            fatal("PrefixCache: an older snapshot at {} in VRAM", n.end);
        if (n.tokens.empty() || n.tokens.size() % npages != 0 ||
            n.end != n.parent->end + int(n.tokens.size()))
            fatal("PrefixCache: node at {} has {} tokens", n.end, n.tokens.size());
        if (m.full >= 0) {
            if (n.tokens.size() != n.pages.size() * npages)
                fatal("PrefixCache: node at {} has {} tokens and {} pages", n.end, n.tokens.size(), n.pages.size());
        } else if (!n.pages.empty()) {
            fatal("PrefixCache: no full table but node at {} holds {} path pages", n.end, n.pages.size());
        }
        if (n.win.size() > m.windows.size())
            fatal("PrefixCache: node at {} has {} window tables, the layout has {}", n.end, n.win.size(),
                  m.windows.size());
        for (size_t t = 0; t < m.windows.size(); ++t) {
            const std::vector<int32_t> empty;
            const std::vector<int32_t>& v = t < n.win.size() ? n.win[t] : empty;
            if (!m.windowed(t)) {
                if (!v.empty())
                    fatal("PrefixCache: node at {} has window pages for full table {}", n.end, t);
                continue;
            }
            if (n.snap) {
                const size_t want = size_t(m.window_page_count(t, n.end));
                if (v.size() != want)
                    fatal("PrefixCache: node at {} table {} has {} window pages, expected {}", n.end, t, v.size(),
                          want);
            } else if (!v.empty()) {
                fatal("PrefixCache: node at {} without snapshot has window pages", n.end);
            }
            auto copy = v;
            std::ranges::sort(copy);
            if (std::ranges::adjacent_find(copy) != copy.end())
                fatal("PrefixCache: node at {} table {} holds a window page twice", n.end, t);
            auto& mp = n.win_at == kVram ? win_vram[t] : win_host[t];
            for (int32_t id : v)
                ++mp[id];
        }
        int child_locks = 0;
        for (size_t i = 0; i < n.children.size(); ++i) {
            child_locks += n.children[i]->locks;
            for (size_t j = 0; j < i; ++j)
                if (m.page_matches(*n.children[i], n.children[j]->tokens, 0, 0))
                    fatal("PrefixCache: two children of the node at {} start with the same page", n.end);
        }
        if (n.locks != n.holders + child_locks || n.holders < 0)
            fatal("PrefixCache: node at {} has {} locks, {} holders and {} below", n.end, n.locks, n.holders,
                  child_locks);
        path_ids[tier(n.pages_at)].insert(path_ids[tier(n.pages_at)].end(), n.pages.begin(), n.pages.end());
        if (n.snap && n.slot >= 0)
            slot_ids[tier(n.slot_at)].push_back(n.slot);
    });
    for (int t = 0; t < 2; ++t) {
        std::ranges::sort(path_ids[t]);
        std::ranges::sort(slot_ids[t]);
        if (std::ranges::adjacent_find(path_ids[t]) != path_ids[t].end())
            fatal("PrefixCache: tier {}: a path page id is held twice", t);
        if (std::ranges::adjacent_find(slot_ids[t]) != slot_ids[t].end())
            fatal("PrefixCache: tier {}: a slot id is held twice", t);
    }
    for (size_t t = 0; t < m.windows.size(); ++t) {
        if (win_vram[t] != m.win_vram[t])
            fatal("PrefixCache: table {} VRAM window refs do not match the nodes", t);
        if (win_host[t] != m.win_host[t])
            fatal("PrefixCache: table {} RAM window refs do not match the nodes", t);
    }
}

} // namespace am
