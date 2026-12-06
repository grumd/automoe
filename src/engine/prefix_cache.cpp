// The prefix cache's radix tree. Tree shape from Lowtide (https://github.com/grumd/lowtide, commit 8e714fc):
// python/freetoken/kvcache/hybrid_radix_cache.py (lock counts, leaf-first eviction, a snapshot freed with the KV after
// it). No code copied.
#include "engine/prefix_cache.h"

#include "base/log.h"

#include <algorithm>
#include <limits>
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
    std::vector<int32_t> pages;  // tokens.size() / page_tokens ids, in `pages_at`
    PageLocation pages_at = kVram;
    int end = 0;   // tokens from the root to this node's end
    int slot = -1; // snapshot of the state after `end` tokens, in `slot_at`
    PageLocation slot_at = kVram;
    bool tip = false; // the snapshot is a conversation's tip (else an older snapshot)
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
    Node root;
    uint64_t tick = 0;
    int n_snapshots[2] = {0, 0};
    int n_pages[2] = {0, 0};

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

    // Splits `n` after its first `n_head` pages: the new parent takes them (same tier), `n` keeps the rest.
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

    void set_slot(Node* n, int slot, PageLocation at, bool tip) {
        if (n->slot >= 0)
            --n_snapshots[tier(n->slot_at)];
        n->slot = slot;
        n->slot_at = at;
        n->tip = slot >= 0 && tip;
        if (slot >= 0)
            ++n_snapshots[tier(at)];
    }

    void drop_slot(Node* n, Freed& out) {
        if (n->slot < 0)
            return;
        give(out, n->slot_at, n->slot);
        set_slot(n, -1, kVram, false);
    }

    void set_pages(Node* n, std::vector<int32_t> pages, PageLocation at) {
        n_pages[tier(n->pages_at)] -= int(n->pages.size());
        n->pages = std::move(pages);
        n->pages_at = at;
        n_pages[tier(at)] += int(n->pages.size());
    }

    // Unlinks an unlocked leaf and gives back its pages and snapshot. Returns its parent.
    Node* remove_leaf(Node* n, Freed& out) {
        if (!n->leaf() || n->locks != 0 || n == &root)
            fatal("PrefixCache: evicting a node that is locked or has children");
        drop_slot(n, out);
        give(out, n->pages_at, n->pages);
        n_pages[tier(n->pages_at)] -= int(n->pages.size());
        Node* parent = n->parent;
        std::erase_if(parent->children, [n](const std::unique_ptr<Node>& c) { return c.get() == n; });
        return parent;
    }

    // Coupled eviction: a leaf, then every ancestor it leaves as a leaf without a snapshot.
    void evict_leaf(Node* n, Freed& out) {
        Node* p = remove_leaf(n, out);
        while (p != &root && p->leaf() && p->slot < 0 && p->locks == 0)
            p = remove_leaf(p, out);
    }

    // The end of the nearest snapshot above `n` (0 when none: the start counts as one).
    int previous_snapshot_end(const Node* n) const {
        for (const Node* p = n->parent; p != &root; p = p->parent)
            if (p->slot >= 0)
                return p->end;
        return 0;
    }
};

PrefixCache::PrefixCache(int page_tokens, int older_spacing) : impl_(std::make_unique<Impl>()) {
    if (page_tokens < 1 || older_spacing < 0)
        fatal("PrefixCache: invalid page size {} or spacing {}", page_tokens, older_spacing);
    impl_->page = page_tokens;
    impl_->spacing = older_spacing;
}

PrefixCache::PrefixCache(PrefixCache&&) noexcept = default;
PrefixCache& PrefixCache::operator=(PrefixCache&&) noexcept = default;
PrefixCache::~PrefixCache() = default;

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
        if (node->slot >= 0)
            best = node;
    }
    if (best == nullptr)
        return {};
    Match out;
    out.tokens = best->end;
    out.snapshot_slot = best->slot;
    out.snapshot_at = best->slot_at;
    out.lock = best;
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

PrefixCache::Inserted PrefixCache::insert_tip(std::span<const int32_t> tokens, std::span<const int32_t> pages,
                                              int snapshot_slot, Node*& lock) {
    Impl& m = *impl_;
    const size_t page = size_t(m.page);
    const int lock_end = lock != nullptr ? lock->end : 0;
    if (tokens.empty() || tokens.size() % page != 0 || pages.size() != tokens.size() / page ||
        int64_t(tokens.size()) <= lock_end || snapshot_slot < 0 ||
        tokens.size() > size_t(std::numeric_limits<int>::max()))
        fatal("PrefixCache::insert_tip: {} tokens, {} pages, slot {} past a lock at {}", tokens.size(), pages.size(),
              snapshot_slot, lock_end);
    ++m.tick;
    Inserted out;
    Node* node = &m.root;
    size_t pos = 0;
    while (pos < tokens.size()) {
        Node* c = m.child_at(*node, tokens, pos);
        if (c == nullptr)
            break;
        size_t matched = 1;
        const size_t avail = std::min(c->pages.size(), (tokens.size() - pos) / page);
        while (matched < avail && m.page_matches(*c, tokens, pos, matched))
            ++matched;
        if (matched < c->pages.size())
            c = m.split(c, matched);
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
        node = c;
        pos += matched * page;
    }
    out.shared_tokens = int(pos);
    if (pos < tokens.size()) {
        auto leaf = std::make_unique<Node>();
        leaf->parent = node;
        leaf->tokens.assign(tokens.begin() + long(pos), tokens.end());
        leaf->end = int(tokens.size());
        Node* raw = leaf.get();
        node->children.push_back(std::move(leaf));
        m.set_pages(raw, std::vector<int32_t>(pages.begin() + long(pos / page), pages.end()), kVram);
        node = raw;
    }
    if (node->slot >= 0 && node->slot_at == kVram) {
        node->tip = true; // another conversation's tip already here: the caller keeps its slot
    } else {
        m.drop_slot(node, out.freed); // an older or spilled snapshot in RAM: the new VRAM tip replaces it
        m.set_slot(node, snapshot_slot, kVram, true);
        out.took_slot = true;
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
    if (node == nullptr || node->slot < 0)
        return {};
    return {.slot = node->slot, .at = node->slot_at, .tip = node->tip};
}

bool PrefixCache::keeps(const Node* node) const {
    return node != nullptr && node->slot >= 0 && node->tip &&
           node->end - impl_->previous_snapshot_end(node) >= impl_->spacing;
}

PrefixCache::Freed PrefixCache::retire(Node* node, int host_slot) {
    Impl& m = *impl_;
    Freed out;
    if (node == nullptr || node->slot < 0 || !node->tip) {
        if (host_slot >= 0)
            fatal("PrefixCache::retire: a RAM slot for a node without a tip");
        return out;
    }
    const bool keep = keeps(node);
    if (keep && node->slot_at == kHost) {
        node->tip = false;
    } else if (keep && host_slot >= 0) {
        Impl::give(out, kVram, node->slot);
        m.set_slot(node, host_slot, kHost, false);
    } else {
        if (host_slot >= 0)
            fatal("PrefixCache::retire: a RAM slot for a snapshot that isn't kept in VRAM");
        m.drop_slot(node, out);
        if (node->leaf() && node->locks == 0)
            m.evict_leaf(node, out);
    }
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
        s.slot = n->slot >= 0 && n->slot_at == kVram ? n->slot : -1;
        // Pages go up the path while nothing else in VRAM (a snapshot, a lock, another branch) needs them.
        std::vector<const Node*> path;
        const Node* from = nullptr;
        for (const Node* p = n; p != &m.root; from = p, p = p->parent) {
            const bool snapshot_stays = p != n && p->slot >= 0 && p->slot_at == kVram;
            if (p->pages_at != kVram || p->locks != 0 || snapshot_stays || !p->all_children_in_ram(from))
                break;
            path.push_back(p);
        }
        if (s.slot < 0 && path.empty())
            continue;
        for (auto it = path.rbegin(); it != path.rend(); ++it)
            s.pages.insert(s.pages.end(), (*it)->pages.begin(), (*it)->pages.end());
        best = std::move(s);
        best_used = n->last_used;
    }
    return best;
}

PrefixCache::Freed PrefixCache::spilled(const Spill& spill, std::span<const int32_t> host_pages, int host_slot) {
    Impl& m = *impl_;
    Node* n = spill.node;
    if (n == nullptr || n->locks != 0 || host_pages.size() != spill.pages.size() ||
        (spill.slot >= 0) != (host_slot >= 0))
        fatal("PrefixCache::spilled: {} RAM pages for {}, RAM slot {} for VRAM slot {}", host_pages.size(),
              spill.pages.size(), host_slot, spill.slot);
    Freed out;
    if (spill.slot >= 0) {
        Impl::give(out, kVram, n->slot);
        m.set_slot(n, host_slot, kHost, n->tip);
    }
    // The moving nodes, deepest first; their pages are the tail of spill.pages.
    size_t end = spill.pages.size();
    for (Node* p = n; end > 0; p = p->parent) {
        const size_t k = p->pages.size();
        if (k > end || !std::equal(p->pages.begin(), p->pages.end(), spill.pages.begin() + long(end - k)))
            fatal("PrefixCache::spilled: the tree changed since spill_lru_tip()");
        Impl::give(out, kVram, p->pages);
        m.set_pages(p, std::vector<int32_t>(host_pages.begin() + long(end - k), host_pages.begin() + long(end)), kHost);
        end -= k;
    }
    return out;
}

PrefixCache::Freed PrefixCache::drop(const Spill& spill) {
    Freed out;
    Node* n = spill.node;
    if (n == nullptr || n->locks != 0)
        fatal("PrefixCache::drop: no unlocked node");
    impl_->drop_slot(n, out);
    if (n->leaf())
        impl_->evict_leaf(n, out);
    return out;
}

PrefixCache::Freed PrefixCache::drop_lru_ram() {
    Impl& m = *impl_;
    Node* victim = nullptr;
    for (Node* n : m.nodes()) {
        if (n->locks != 0 || n->slot < 0 || n->slot_at != kHost)
            continue;
        // Leaves first (they free their KV too), then least recently used.
        const auto key = [](const Node* x) { return std::pair{!x->leaf(), x->last_used}; };
        if (victim == nullptr || key(n) < key(victim))
            victim = n;
    }
    Freed out;
    if (victim == nullptr)
        return out;
    m.drop_slot(victim, out);
    if (victim->leaf())
        m.evict_leaf(victim, out);
    return out;
}

int PrefixCache::snapshots(PageLocation at) const {
    return impl_->n_snapshots[tier(at)];
}

int PrefixCache::pages(PageLocation at) const {
    return impl_->n_pages[tier(at)];
}

int PrefixCache::max_page() const {
    int top = -1;
    impl_->for_each([&](const Node& n) {
        if (n.pages_at == kVram)
            for (int32_t p : n.pages)
                top = std::max(top, int(p));
    });
    return top;
}

int PrefixCache::max_slot() const {
    int top = -1;
    impl_->for_each([&](const Node& n) {
        if (n.slot_at == kVram)
            top = std::max(top, n.slot);
    });
    return top;
}

void PrefixCache::check() const {
    const Impl& m = *impl_;
    int n_snapshots[2] = {0, 0};
    int n_pages[2] = {0, 0};
    std::vector<int32_t> page_ids[2];
    std::vector<int> slot_ids[2];
    m.for_each([&](const Node& n) {
        if (n.leaf() && n.slot < 0)
            fatal("PrefixCache: a leaf at {} without a snapshot", n.end);
        if (n.pages_at == kHost && !n.all_children_in_ram())
            fatal("PrefixCache: VRAM pages below RAM pages at {}", n.end);
        if (n.slot >= 0 && n.slot_at == kVram && n.pages_at != kVram)
            fatal("PrefixCache: a VRAM snapshot at {} with its pages in RAM", n.end);
        if (n.slot >= 0 && !n.tip && n.slot_at != kHost)
            fatal("PrefixCache: an older snapshot at {} in VRAM", n.end);
        if (n.tokens.empty() || n.tokens.size() != n.pages.size() * size_t(m.page) ||
            n.end != n.parent->end + int(n.tokens.size()))
            fatal("PrefixCache: node at {} has {} tokens and {} pages", n.end, n.tokens.size(), n.pages.size());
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
        n_pages[tier(n.pages_at)] += int(n.pages.size());
        page_ids[tier(n.pages_at)].insert(page_ids[tier(n.pages_at)].end(), n.pages.begin(), n.pages.end());
        if (n.slot >= 0) {
            ++n_snapshots[tier(n.slot_at)];
            slot_ids[tier(n.slot_at)].push_back(n.slot);
        }
    });
    for (int t = 0; t < 2; ++t) {
        std::ranges::sort(page_ids[t]);
        std::ranges::sort(slot_ids[t]);
        if (n_snapshots[t] != m.n_snapshots[t] || n_pages[t] != m.n_pages[t] ||
            std::ranges::adjacent_find(page_ids[t]) != page_ids[t].end() ||
            std::ranges::adjacent_find(slot_ids[t]) != slot_ids[t].end())
            fatal("PrefixCache: tier {}: {} snapshots and {} pages counted, {} and {} held, or an id held twice", t,
                  m.n_snapshots[t], m.n_pages[t], n_snapshots[t], n_pages[t]);
    }
}

} // namespace am
