// The prefix cache's radix tree. Design from Lowtide (https://github.com/grumd/lowtide, commit 8e714fc):
// python/freetoken/kvcache/hybrid_radix_cache.py (lock counts, leaf-first LRU eviction, a snapshot freed with the KV
// after it, internal snapshots dropped alone) and python/freetoken/scheduler/cache.py (keep_requests). No code copied.
#include "engine/prefix_cache.h"

#include "base/log.h"

#include <algorithm>
#include <limits>
#include <utility>

namespace am {

struct PrefixCache::Node {
    Node* parent = nullptr;
    std::vector<int32_t> tokens; // whole pages
    std::vector<int32_t> pages;  // tokens.size() / page_tokens ids
    int end = 0;                 // tokens from the root to this node's end
    int slot = -1;               // snapshot of the state after `end` tokens
    std::vector<std::unique_ptr<Node>> children;
    int locks = 0;   // locks on this node and below: none of this path's KV may go
    int holders = 0; // locks on this node itself: its snapshot stays too
    uint64_t last_used = 0;
    uint64_t last_admission = 0;

    bool leaf() const { return children.empty(); }
};

struct PrefixCache::Impl {
    int page = 0;
    int cap = 0;
    int keep = 0;
    Node root;
    uint64_t tick = 0;
    uint64_t admissions = 0;
    int n_snapshots = 0;
    int n_pages = 0;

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

    // Splits `n` after its first `n_head` pages: the new parent takes them, `n` keeps the rest. Returns the parent.
    Node* split(Node* n, size_t n_head) {
        auto mid = std::make_unique<Node>();
        const size_t n_tok = n_head * size_t(page);
        mid->parent = n->parent;
        mid->tokens.assign(n->tokens.begin(), n->tokens.begin() + long(n_tok));
        mid->pages.assign(n->pages.begin(), n->pages.begin() + long(n_head));
        mid->end = n->end - int(n->tokens.size() - n_tok);
        mid->locks = n->locks;
        mid->last_used = n->last_used;
        mid->last_admission = n->last_admission;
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

    // Every node, for picking eviction victims (the tree holds a few dozen nodes).
    std::vector<Node*> nodes() {
        std::vector<Node*> out;
        std::vector<Node*> stack{&root};
        while (!stack.empty()) {
            Node* n = stack.back();
            stack.pop_back();
            if (n != &root)
                out.push_back(n);
            for (auto& c : n->children)
                stack.push_back(c.get());
        }
        return out;
    }

    void drop_slot(Node* n, Evicted& out) {
        if (n->slot < 0)
            return;
        out.slots.push_back(n->slot);
        n->slot = -1;
        --n_snapshots;
    }

    // Unlinks an unlocked leaf and gives back its pages and snapshot. Returns its parent.
    Node* remove_leaf(Node* n, Evicted& out) {
        if (!n->leaf() || n->locks != 0 || n == &root)
            fatal("PrefixCache: evicting a node that is locked or has children");
        drop_slot(n, out);
        out.pages.insert(out.pages.end(), n->pages.begin(), n->pages.end());
        n_pages -= int(n->pages.size());
        Node* parent = n->parent;
        std::erase_if(parent->children, [n](const std::unique_ptr<Node>& c) { return c.get() == n; });
        return parent;
    }

    // Coupled eviction: a leaf, then every ancestor it leaves as a leaf without a snapshot.
    void evict_leaf(Node* n, Evicted& out) {
        Node* p = remove_leaf(n, out);
        while (p != &root && p->leaf() && p->slot < 0 && p->locks == 0)
            p = remove_leaf(p, out);
    }

    // Past the cap, the least recently used snapshots go: a leaf's with its KV, an internal node's alone (its
    // children carry their own). A lock's own snapshot stays.
    void trim(Evicted& out) {
        while (n_snapshots > cap) {
            Node* victim = nullptr;
            for (Node* n : nodes())
                if (n->slot >= 0 && n->holders == 0 && (victim == nullptr || n->last_used < victim->last_used))
                    victim = n;
            if (victim == nullptr)
                return;
            if (victim->leaf())
                evict_leaf(victim, out);
            else
                drop_slot(victim, out);
        }
    }

    bool cold(const Node& n) const { return n.last_admission + uint64_t(keep) <= admissions; }
};

PrefixCache::PrefixCache(int page_tokens, int max_snapshots, int keep_requests) : impl_(std::make_unique<Impl>()) {
    if (page_tokens < 1 || max_snapshots < 0 || keep_requests < 0)
        fatal("PrefixCache: invalid page size {}, cap {} or keep_requests {}", page_tokens, max_snapshots,
              keep_requests);
    impl_->page = page_tokens;
    impl_->cap = max_snapshots;
    impl_->keep = keep_requests;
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
    out.lock = best;
    std::vector<const Node*> path;
    for (const Node* n = best; n != &m.root; n = n->parent)
        path.push_back(n);
    for (auto it = path.rbegin(); it != path.rend(); ++it)
        out.pages.insert(out.pages.end(), (*it)->pages.begin(), (*it)->pages.end());
    m.lock(best);
    m.touch(best);
    return out;
}

void PrefixCache::admitted(Node* lock) {
    Impl& m = *impl_;
    ++m.admissions;
    for (Node* n = lock; n != nullptr && n != &m.root; n = n->parent)
        n->last_admission = m.admissions;
}

PrefixCache::Inserted PrefixCache::insert(std::span<const int32_t> tokens, std::span<const int32_t> pages,
                                          int snapshot_slot, Node*& lock) {
    Impl& m = *impl_;
    const size_t page = size_t(m.page);
    const int lock_end = lock != nullptr ? lock->end : 0;
    if (tokens.empty() || tokens.size() % page != 0 || pages.size() != tokens.size() / page ||
        int64_t(tokens.size()) <= lock_end || snapshot_slot < 0 ||
        tokens.size() > size_t(std::numeric_limits<int>::max()))
        fatal("PrefixCache::insert: {} tokens, {} pages, slot {} past a lock at {}", tokens.size(), pages.size(),
              snapshot_slot, lock_end);
    ++m.tick;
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
        node = c;
        pos += matched * page;
    }
    Inserted out;
    out.shared_tokens = int(pos);
    if (pos < tokens.size()) {
        auto leaf = std::make_unique<Node>();
        leaf->parent = node;
        leaf->tokens.assign(tokens.begin() + long(pos), tokens.end());
        leaf->pages.assign(pages.begin() + long(pos / page), pages.end());
        leaf->end = int(tokens.size());
        m.n_pages += int(leaf->pages.size());
        Node* raw = leaf.get();
        node->children.push_back(std::move(leaf));
        node = raw;
    }
    if (node->slot < 0) {
        node->slot = snapshot_slot;
        ++m.n_snapshots;
        out.took_slot = true;
    }
    m.touch(node);
    for (Node* n = node; n != &m.root; n = n->parent)
        n->last_admission = std::max(n->last_admission, m.admissions);
    bool on_path = lock == nullptr;
    for (const Node* n = node; !on_path && n != &m.root; n = n->parent)
        on_path = n == lock;
    if (!on_path)
        fatal("PrefixCache::insert: the caller's lock isn't on the inserted path");
    m.lock(node);
    if (lock != nullptr)
        m.unlock(lock);
    lock = node;
    m.trim(out.evicted);
    return out;
}

PrefixCache::Evicted PrefixCache::release(Node* lock) {
    Evicted out;
    if (lock == nullptr)
        return out;
    impl_->unlock(lock);
    impl_->trim(out);
    return out;
}

PrefixCache::Evicted PrefixCache::evict_cold() {
    Impl& m = *impl_;
    Evicted out;
    for (;;) {
        Node* victim = nullptr;
        for (Node* n : m.nodes())
            if (n->leaf() && n->locks == 0 && m.cold(*n)) {
                victim = n;
                break;
            }
        if (victim == nullptr)
            return out;
        m.evict_leaf(victim, out);
    }
}

PrefixCache::Evicted PrefixCache::evict_lru() {
    Impl& m = *impl_;
    Evicted out;
    Node* victim = nullptr;
    const auto key = [&](const Node* n) { return std::pair{!m.cold(*n), n->last_used}; };
    for (Node* n : m.nodes())
        if (n->leaf() && n->locks == 0 && (victim == nullptr || key(n) < key(victim)))
            victim = n;
    if (victim != nullptr)
        m.evict_leaf(victim, out);
    return out;
}

int PrefixCache::max_snapshots() const {
    return impl_->cap;
}

int PrefixCache::keep_requests() const {
    return impl_->keep;
}

int PrefixCache::snapshots() const {
    return impl_->n_snapshots;
}

int PrefixCache::pages() const {
    return impl_->n_pages;
}

int PrefixCache::max_page() const {
    int top = -1;
    impl_->for_each([&](const Node& n) {
        for (int32_t p : n.pages)
            top = std::max(top, int(p));
    });
    return top;
}

int PrefixCache::max_slot() const {
    int top = -1;
    impl_->for_each([&](const Node& n) { top = std::max(top, n.slot); });
    return top;
}

void PrefixCache::check() const {
    const Impl& m = *impl_;
    int n_snapshots = 0;
    int n_pages = 0;
    std::vector<int32_t> page_ids;
    std::vector<int> slot_ids;
    m.for_each([&](const Node& n) {
        if (n.leaf() && n.slot < 0)
            fatal("PrefixCache: a leaf at {} without a snapshot", n.end);
        if (n.holders > 0 && n.slot < 0)
            fatal("PrefixCache: a locked node at {} without a snapshot", n.end);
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
        n_snapshots += n.slot >= 0;
        n_pages += int(n.pages.size());
        page_ids.insert(page_ids.end(), n.pages.begin(), n.pages.end());
        if (n.slot >= 0)
            slot_ids.push_back(n.slot);
    });
    std::ranges::sort(page_ids);
    std::ranges::sort(slot_ids);
    if (n_snapshots != m.n_snapshots || n_pages != m.n_pages ||
        std::ranges::adjacent_find(page_ids) != page_ids.end() ||
        std::ranges::adjacent_find(slot_ids) != slot_ids.end())
        fatal("PrefixCache: {} snapshots and {} pages counted, {} and {} held, or an id held twice", m.n_snapshots,
              m.n_pages, n_snapshots, n_pages);
}

} // namespace am
