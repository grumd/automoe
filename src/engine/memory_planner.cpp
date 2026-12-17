#include "engine/engine_internal.h"

namespace am {

using namespace engine_detail;

size_t Engine::Impl::cache_target_for_chunks(size_t budget_chunks) const {
    if (!has_moe())
        return 0;
    const MoeExecutor& moe0 = *r0().moe;
    if (r0().store && !r0().store->is_pinned())
        return moe0.chunks_needed_for(size_t(1) << 44) <= budget_chunks ? (size_t(1) << 44) : 0;
    if (moe0.chunks_needed_for(plan.cache_floor) > budget_chunks)
        return 0;
    const size_t cap = cache_cap_bytes > 0 ? std::min(cache_cap_bytes, moe0.max_cache_bytes()) : moe0.max_cache_bytes();
    // Upper bound for the binary search: enough to reach max_slots in every pool.
    size_t lo = plan.cache_floor;
    size_t hi = std::max(lo, cap) + 1;
    // Note: split_pool_slots takes cache_bytes as the total across pools, which can be larger than sum(slot_bytes) when
    // pools have unequal slot sizes; double hi until chunks_needed_for(hi) hits the cap or exceeds budget_chunks.
    if (cache_cap_bytes == 0) {
        while (hi < (size_t(1) << 44) && moe0.chunks_needed_for(hi) <= budget_chunks &&
               moe0.chunks_needed_for(hi) < moe0.chunks_needed_for(size_t(1) << 44)) {
            lo = hi;
            hi *= 2;
        }
    }
    if (moe0.chunks_needed_for(hi - 1) <= budget_chunks)
        return hi - 1;
    while (hi - lo > 1) {
        const size_t mid = lo + (hi - lo) / 2;
        (moe0.chunks_needed_for(mid) <= budget_chunks ? lo : hi) = mid;
    }
    return lo;
}

size_t Engine::Impl::prefill_workspace_chunks(int chunk_tokens, bool streamed, bool split) const {
    const size_t mc = r0().model->prefill_chunks_for(chunk_tokens, split);
    const size_t ec = has_moe() ? r0().moe->prefill_chunks_for(chunk_tokens, streamed) : 0;
    if (mc == SIZE_MAX || ec == SIZE_MAX)
        return SIZE_MAX;
    return mc + ec;
}

size_t Engine::Impl::prefill_avail_chunks() const {
    const size_t chunk = r0().chunk_pool->chunk_bytes();
    const size_t cur_pf =
        (r0().model->mapped_prefill_bytes() + (has_moe() ? r0().moe->mapped_prefill_bytes() : 0)) / chunk;
    const size_t cur_cache = has_moe() ? r0().moe->mapped_cache_bytes() / chunk : 0;
    const size_t floor_chunks = has_moe() ? r0().moe->chunks_needed_for(plan.cache_floor) : 0;
    const bool locked_in_vram = has_moe() && r0().store && !r0().store->is_pinned();
    const size_t borrowable = (!locked_in_vram && cur_cache > floor_chunks) ? cur_cache - floor_chunks : 0;
    return cur_pf + r0().chunk_pool->free_chunks() + borrowable;
}

// The pipeline needs both ranks, the next-chunk schedule, and an eager run (activation dumps run unpipelined).
bool Engine::Impl::prefill_pipeline_available() const {
    return ranks.size() == 2 && dump_dir.empty() && pipeline_enabled;
}

// Whether this prefill chunk runs as two token halves, one layer apart (TP=2 only). Any solo chunk at or above the
// plan-derived floor splits; the engine only asks for contiguous single-sequence chunks.
bool Engine::Impl::want_prefill_split(int chunk_tokens) const {
    if (!prefill_pipeline_available())
        return false;
    if (chunk_tokens <= 0 || chunk_tokens > prefill_max_tokens)
        return false;
    return r0().model->pipeline_capable(chunk_tokens, pipeline_min_tokens);
}

// Chooses the largest prefill chunk of [start, end) up to min(remaining, cap) that fits free chunks plus borrowable
// expert cache chunks above the cache floor. Picks exact `remaining` when it fits so we never over-borrow.
Engine::Impl::PrefillChoice Engine::Impl::choose_prefill_chunk(int64_t start, int64_t end, bool others_decoding,
                                                               bool allow_split, bool allow_probe) {
    const int64_t remaining = end - start;
    const int cap = std::min(others_decoding ? concurrent_max_chunk : plan.max_chunk, prefill_max_tokens);
    int want = int(std::min<int64_t>(remaining, std::max(1, cap)));
    // Two equal halves need an even chunk. Trim one token only when this chunk would actually split, so the A/B arms
    // see the same boundary; the leftover token runs as the next (tiny) chunk in both.
    if (allow_split && prefill_pipeline_available() && want > 1 && want % 2 != 0 &&
        r0().model->pipeline_capable(want - 1, pipeline_min_tokens))
        --want;

    const size_t avail = prefill_avail_chunks();
    // Chunks above 16k double model activation scratch; only pick >16384 when it fits without borrowing more than
    // half of a pinned-offload expert cache so a single prefill chunk never evicts most of decode's hot experts.
    const size_t chunk_sz = r0().chunk_pool->chunk_bytes();
    const size_t cur_pf_chunks =
        (r0().model->mapped_prefill_bytes() + (has_moe() ? r0().moe->mapped_prefill_bytes() : 0)) / chunk_sz;
    const size_t cur_cache_chunks = has_moe() ? r0().moe->mapped_cache_bytes() / chunk_sz : 0;
    const bool pinned_offload = has_moe() && r0().store && r0().store->is_pinned();
    const size_t avail_above_16k =
        pinned_offload ? std::min(avail, cur_pf_chunks + r0().chunk_pool->free_chunks() + cur_cache_chunks / 2)
                       : avail;
    const auto make_choice = [&](int t, bool streamed) -> PrefillChoice {
        const bool split = allow_split && want_prefill_split(t);
        // The pipeline takes the routed MoE path (one executor call at a time), never the streaming double buffer:
        // mapping it would only waste chunks and would mislabel the timed path as streamed.
        return {.tokens = t, .streamed = streamed && !split, .split = split};
    };
    const auto fits = [&](const PrefillChoice& c) {
        const size_t limit = c.tokens > 16384 ? avail_above_16k : avail;
        return prefill_workspace_chunks(c.tokens, c.streamed, c.split) <= limit;
    };

    // When every routed expert fits in the VRAM cache (and autotune owns the cutoff), routed prefill avoids
    // copying all experts through the streaming double buffer on every chunk.
    const bool full_cache = !has_moe() || (tune_cutoff && cache_fully_resident());
    const int cutoff = has_moe() ? r0().moe->stream_cutoff() : std::numeric_limits<int>::max();
    const bool want_routed =
        full_cache ? true
                   : ((allow_probe && tune_cutoff && cutoff_tuner) ? cutoff_tuner->use_routed(want) : (want <= cutoff));
    // Exact remaining tokens (or cap) first.
    if (!want_routed) {
        if (const PrefillChoice c = make_choice(want, true); fits(c))
            return c;
    } else {
        if (const PrefillChoice c = make_choice(want, false); fits(c))
            return c;
    }

    // Step down through power-of-two candidates: streamed above cutoff, routed at/below cutoff.
    constexpr int kCandidates[] = {32768, 16384, 8192, 4096, 2048, 1024, 512, 256, 128, 64, 32};
    for (int c : kCandidates) {
        if (c >= want)
            continue;
        const bool streamed = !full_cache && c > cutoff;
        if (const PrefillChoice ch = make_choice(c, streamed); fits(ch))
            return ch;
    }
    // If double-buffered streaming didn't fit, try routed without double buffer up to want.
    if (want > cutoff) {
        if (const PrefillChoice c = make_choice(want, false); fits(c))
            return c;
    }
    // Fallback: fixed decode buffers (0 elastic chunks).
    return make_choice(std::min(want, plan.max_seqs), false);
}

// Acquires durable resources (KV pages and snapshot slot) before sizing and mapping the ephemeral prefill workspace.
// Durable-before-ephemeral guarantees the chosen chunk fits the post-growth ChunkPool in a single pass.
Result<Engine::Impl::PrefillStepPlan> Engine::Impl::prepare_prefill_step(Sequence& s, bool others_decoding) {
    const int64_t start = s.n_done;
    const int cap = std::min(others_decoding ? concurrent_max_chunk : plan.max_chunk, prefill_max_tokens);
    const int64_t end_cap = std::min<int64_t>(s.n_prompt, start + std::max(1, cap));

    if (!grow_pages(s, end_cap))
        return PrefillStepPlan{.out_of_context = true};

    // The chunk covering tip T writes the snapshot there; reserve the durable slot before the ephemeral prefill
    // workspace borrows from the expert cache or measures remaining free chunks.
    const bool tip_in_cap = cache && s.cache_this_request && !s.tip_written && s.tip > start && s.tip <= end_cap;
    if (tip_in_cap && s.tip_slot < 0)
        s.tip_slot = take_slot();

    // A position table is prefill-only and cannot be split across the two pipeline halves (each half would need its
    // own cell and position slices). Image-like requests always run the unpipelined eager path.
    const bool allow_split = s.prompt_positions.empty();
    const PrefillChoice c = choose_prefill_chunk(start, end_cap, others_decoding, allow_split, /*allow_probe=*/true);
    AM_CHECK(prepare_prefill_workspace(c.tokens, c.streamed, c.split));

    const bool hook = tip_in_cap && s.tip <= start + c.tokens && s.tip_slot >= 0;
    return PrefillStepPlan{.tokens = c.tokens, .hook_tip = hook};
}

// Maps elastic prefill workspace for (chunk_tokens, streamed), borrowing from expert cache (down to floor) if needed.
Status Engine::Impl::prepare_prefill_workspace(int chunk_tokens, bool streamed, bool split) {
    if (chunk_tokens == cur_prefill_tokens && streamed == cur_prefill_streamed && split == cur_prefill_split)
        return {};
    const size_t need = prefill_workspace_chunks(chunk_tokens, streamed, split);
    if (need == SIZE_MAX)
        return make_error("elastic: prefill workspace size for {} tokens is invalid", chunk_tokens);

    sync_all_streams();
    // Release any previous prefill mapping first so old and new sizes never coexist.
    for (Rank& rk : ranks) {
        AM_CHECK(rk.model->resize_prefill(0));
        if (rk.moe)
            AM_CHECK(rk.moe->resize_prefill(0, false));
    }
    cur_prefill_tokens = 0;
    cur_prefill_streamed = false;
    cur_prefill_split = false;

    const size_t free = r0().chunk_pool->free_chunks();
    if (need > free) {
        if (!has_moe())
            return make_error("elastic: cannot map {} chunks for {}-token prefill ({} chunks free)", need, chunk_tokens,
                              free);
        const size_t chunk = r0().chunk_pool->chunk_bytes();
        const size_t cur_cache = r0().moe->mapped_cache_bytes() / chunk;
        const size_t shortfall = need - free;
        const size_t target_chunks = cur_cache > shortfall ? cur_cache - shortfall : 0;
        const size_t cache_target = cache_target_for_chunks(target_chunks);
        if (cache_target == 0)
            return make_error("elastic: cannot borrow {} chunks for {}-token prefill without breaching cache floor",
                              shortfall, chunk_tokens);
        for (Rank& rk : ranks) {
            gpu::set_device(rk.device);
            AM_CHECK(rk.moe->resize(cache_target, rk.stream->get()));
        }
    }
    for (Rank& rk : ranks) {
        AM_CHECK(rk.model->resize_prefill(chunk_tokens, split));
        if (rk.moe)
            AM_CHECK(rk.moe->resize_prefill(chunk_tokens, streamed));
    }
    cur_prefill_tokens = chunk_tokens;
    cur_prefill_streamed = streamed;
    cur_prefill_split = split;
    record_snapshot();
    return {};
}

// Releases all elastic prefill chunks and returns 100% of them to the expert cache (before decode step 1 or at idle).
void Engine::Impl::return_prefill_workspace() {
    if (r0().model->mapped_prefill_bytes() == 0 && (!has_moe() || r0().moe->mapped_prefill_bytes() == 0))
        return;
    sync_all_streams();
    for (Rank& rk : ranks) {
        if (Status st = rk.model->resize_prefill(0); !st)
            fatal("elastic: release model prefill workspace failed: {}", st.error().message);
        if (rk.moe) {
            if (Status st = rk.moe->resize_prefill(0, false); !st)
                fatal("elastic: release MoE prefill workspace failed: {}", st.error().message);
        }
    }
    cur_prefill_tokens = 0;
    cur_prefill_streamed = false;
    cur_prefill_split = false;

    if (has_moe()) {
        const size_t chunk = r0().chunk_pool->chunk_bytes();
        const size_t kv_chunks = mapped_kv_bytes() / chunk;
        const size_t st_chunks = has_state() ? r0().states->mapped_bytes() / chunk : 0;
        const size_t avail_cache_chunks = r0().chunk_pool->total_chunks() - kv_chunks - st_chunks;
        const size_t cache_target = cache_target_for_chunks(avail_cache_chunks);
        if (cache_target > 0) {
            for (Rank& rk : ranks) {
                gpu::set_device(rk.device);
                if (Status st = rk.moe->resize(cache_target, rk.stream->get()); !st)
                    fatal("elastic: return prefill workspace cache grow failed: {}", st.error().message);
            }
        }
    }
    record_snapshot();
}

void Engine::Impl::record_snapshot() {
    uint64_t total_ram_pinned = 0;
    for (const Rank& rk : ranks)
        if (rk.host_tier)
            total_ram_pinned += rk.host_tier->pinned_bytes();
    const ElasticSnapshot s{
        .kv_pages = r0().kv[0].n_pages(),
        .state_slots = has_state() ? r0().states->n_slots() : 0,
        .cache_bytes = has_moe() ? r0().moe->cache_bytes() : 0,
        .mapped_kv_bytes = mapped_kv_bytes(),
        .mapped_state_bytes = has_state() ? r0().states->mapped_bytes() : 0,
        .mapped_cache_bytes = has_moe() ? r0().moe->mapped_cache_bytes() : 0,
        .mapped_prefill_bytes = r0().model->mapped_prefill_bytes() + (has_moe() ? r0().moe->mapped_prefill_bytes() : 0),
        .free_chunks = r0().chunk_pool->free_chunks(),
        .cached_pages = cache ? cache->pages(PageLocation::Vram) : 0,
        .cached_snapshots = cache ? cache->snapshots(PageLocation::Vram) : 0,
        .ram_pages = cache ? cache->pages(PageLocation::Host) : 0,
        .ram_snapshots = cache ? cache->snapshots(PageLocation::Host) : 0,
        .ram_pinned_bytes = total_ram_pinned,
    };
    // When elastic VRAM resizes the resting expert cache by >10% (not a temporary prefill borrow), notify tuners.
    if (has_moe() && cur_prefill_tokens == 0 && last_tuned_cache_bytes > 0) {
        const size_t diff = s.cache_bytes > last_tuned_cache_bytes ? s.cache_bytes - last_tuned_cache_bytes
                                                                   : last_tuned_cache_bytes - s.cache_bytes;
        if (diff * 10 >= last_tuned_cache_bytes) {
            last_tuned_cache_bytes = s.cache_bytes;
            if (tune_decode.load(std::memory_order_acquire)) {
                for (auto& [key, st] : share_tuners)
                    st.on_cache_resized();
            }
            if (tune_routed && host_profile && r0().store && r0().store->bytes() > 0) {
                const double res = double(s.cache_bytes) / double(r0().store->bytes());
                const TunedParams tp_p = derive_initial_params(*host_profile, res, n_expert, n_expert_used);
                routed_use_cpu = tp_p.routed_share.has_value();
                for (Rank& rk : ranks) {
                    gpu::set_device(rk.device);
                    rk.moe->set_routed_use_cpu(routed_use_cpu);
                    if (tp_p.routed_share)
                        rk.moe->set_routed_fetch_share(*tp_p.routed_share, rk.stream->get());
                }
                if (tp_p.routed_share)
                    applied_routed_share = *tp_p.routed_share;
            }
        }
    }
    std::lock_guard lock(mu);
    snapshot = s;
}

// Grows KV and/or StateSlots to at least (needed_pages per table, needed_slots), shrinking MoeExecutor with hot-first
// compaction if needed (never below cache_floor). Runs on the engine thread between fenced steps only.
bool Engine::Impl::ensure_elastic_capacity(const TablePages& needed_pages, int needed_slots) {
    if (!has_state())
        needed_slots = 0;
    if (has_state() && needed_slots > r0().states->max_slots())
        return false;
    const size_t n_tables = r0().kv.size();
    TablePages target(n_tables);
    TablePages old_pages(n_tables);
    std::vector<size_t> page_bytes(n_tables);
    bool kv_grows = false;
    for (size_t t = 0; t < n_tables; ++t) {
        const KvPool& kv = r0().kv[t];
        if (needed_pages[t] > kv.max_pages())
            return false;
        old_pages[t] = kv.n_pages();
        target[t] = std::max(needed_pages[t], old_pages[t]);
        page_bytes[t] = kv.page_stride_bytes();
        kv_grows = kv_grows || target[t] > old_pages[t];
    }
    if (has_state())
        needed_slots = std::max(needed_slots, r0().states->n_slots());
    const int cur_slots = has_state() ? r0().states->n_slots() : 0;
    if (!kv_grows && needed_slots == cur_slots)
        return true;

    // Return any borrowed prefill workspace before computing cache shrink for KV/state growth.
    return_prefill_workspace();

    const size_t chunk = r0().chunk_pool->chunk_bytes();
    const size_t total = r0().chunk_pool->total_chunks();
    const size_t kv_chunks = kv_chunks_for(target, page_bytes, chunk);
    const size_t st_chunks = has_state() ? ceil_div(size_t(needed_slots) * r0().states->bytes_per_slot(), chunk) : 0;
    if (kv_chunks + st_chunks > total)
        return false;

    const size_t avail_cache_chunks = total - kv_chunks - st_chunks;
    const size_t cur_cache_chunks = has_moe() ? r0().moe->mapped_cache_bytes() / chunk : 0;
    size_t cache_target = 0;
    const bool need_shrink = has_moe() && cur_cache_chunks > avail_cache_chunks;
    if (need_shrink) {
        cache_target = cache_target_for_chunks(avail_cache_chunks);
        if (cache_target == 0)
            return false;
    }

    const int old_slots = cur_slots;
    const uint64_t old_cache = has_moe() ? r0().moe->cache_bytes() : 0;

    // Host-side fence before any VMM remap (ARCHITECTURE.md 4).
    sync_all_streams();
    if (need_shrink) {
        for (Rank& rk : ranks) {
            gpu::set_device(rk.device);
            if (Status st = rk.moe->resize(cache_target, rk.stream->get()); !st) {
                log_error("elastic: expert cache shrink failed: {}", st.error().message);
                return false;
            }
        }
    }
    for (size_t t = 0; t < n_tables; ++t) {
        if (target[t] <= old_pages[t])
            continue;
        for (Rank& rk : ranks) {
            if (Status st = rk.kv[t].resize(target[t]); !st) {
                log_error("elastic: KV table {} grow to {} pages failed: {}", t, target[t], st.error().message);
                return false;
            }
        }
    }
    if (has_state() && needed_slots > old_slots) {
        for (Rank& rk : ranks) {
            if (Status st = rk.states->resize(needed_slots); !st) {
                log_error("elastic: StateSlots grow to {} slots failed: {}", needed_slots, st.error().message);
                return false;
            }
        }
    }
    record_snapshot();
    // Table 0's tokens: the tables grow together while every table keeps every page.
    log_info("elastic: kv {} -> {} tokens, states {} -> {} slots, cache {:.2f} -> {:.2f} GiB",
             old_pages[0] * kPageTokens, r0().kv[0].n_pages() * kPageTokens, old_slots,
             has_state() ? r0().states->n_slots() : 0, gib(int64_t(old_cache)),
             gib(int64_t(has_moe() ? r0().moe->cache_bytes() : 0)));
    return true;
}

// Makes `pages` KV pages of each table and `slots` state slots free: unlocked cached tips move to RAM first, least
// recently used first; then StateSlots shrink to the highest slot held; only then do KV and StateSlots grow into the
// expert cache. Cached data never takes expert cache memory from a request, so a prompt of max_context fits.
bool Engine::Impl::make_room(const TablePages& pages, int slots) {
    if (!has_state())
        slots = 0;
    const auto fits = [&] {
        for (size_t t = 0; t < r0().kv.size(); ++t)
            if (r0().kv[t].n_pages() - r0().kv[t].used_pages() < pages[t])
                return false;
        return !has_state() || r0().states->n_slots() - r0().states->used_slots() >= slots;
    };
    if (fits())
        return true;
    if (cache) {
        while (spill_one())
            if (fits())
                return true;
        shrink_states_to_held();
    }
    TablePages need;
    TablePages stepped;
    const bool kv_ok = kv_growth_targets(kv_use(), pages, kv_step_pages, need, stepped);
    const int need_slots = has_state() ? std::max(r0().states->n_slots(), r0().states->used_slots() + slots) : 0;
    // KV grows by whole steps (hysteresis), with a page to spare for the first decode step.
    return kv_ok && (!has_state() || need_slots <= r0().states->max_slots()) &&
           (ensure_elastic_capacity(stepped, need_slots) || ensure_elastic_capacity(need, need_slots)) && fits();
}

// Reserves elastic VRAM for admitting a prompt with `prompt_tokens` tokens (`cached_vram_pages` of table 0 already in
// VRAM), accounting for unallocated prompt pages of currently running sequences plus one live state slot.
bool Engine::Impl::reserve_for_admission(int64_t prompt_tokens, int cached_vram_pages) {
    TablePages pages(kv_layout.size(), 0);
    TablePages missing;
    // A windowed table needs only the pages live during a prefill chunk, not one per prompt page.
    for (size_t t = 0; t < kv_layout.size(); ++t) {
        if (!window_free || kv_layout[t].window <= 0) {
            pages[t] = table_pages_for(kv_layout, t, prompt_tokens) - (t == 0 ? cached_vram_pages : 0);
        } else {
            const int64_t chunk = std::min<int64_t>(prompt_tokens, plan.max_chunk);
            pages[t] = std::min(table_pages_for(kv_layout, t, prompt_tokens),
                                table_pages_for(kv_layout, t, chunk) -
                                    int(table_first_live_page(kv_layout, t, 0)));
        }
    }
    for (const Sequence& s : running) {
        if (s.done)
            continue;
        s.pages.missing(kv_layout, s.n_prompt, missing);
        for (size_t t = 0; t < kv_layout.size(); ++t) {
            if (!window_free || kv_layout[t].window <= 0) {
                pages[t] += missing[t];
            } else {
                // Peak live pages while its next chunk is in flight minus the pages it already holds.
                const int64_t remaining = std::max<int64_t>(0, s.n_prompt - s.n_done);
                const int64_t chunk = std::min<int64_t>(remaining, plan.max_chunk);
                const int64_t peak = table_pages_for(kv_layout, t, s.n_done + chunk) -
                                     table_first_live_page(kv_layout, t, s.n_done);
                pages[t] += std::max(0, int(peak) - s.pages.live(t));
            }
        }
    }
    return make_room(pages, 1);
}

bool Engine::Impl::grow_pages(Sequence& s, int64_t end_tok) {
    if (end_tok > plan.max_context)
        return false;
    TablePages need;
    if (s.pages.missing(kv_layout, end_tok, need) && !make_room(need, 0))
        return false;
    s.pages.grow(kv_layout, end_tok, [&](size_t t) { return alloc_kv_page(t); });
    return true;
}

void Engine::Impl::reclaim_kv_pages(Sequence& s) {
    if (window_free)
        s.pages.reclaim(kv_layout, s.n_done, [&](size_t t, int32_t page) { release_kv_page(t, page); });
}

// Moves the least recently used unlocked tip to RAM (its snapshot and the VRAM pages only it needs), dropping the
// least recently used RAM entries while the tier is full; drops the tip itself when even that can't make room.
// False when nothing was freed.
bool Engine::Impl::spill_one() {
    for (;;) {
        const PrefixCache::Spill sp = cache->spill_lru_tip();
        if (sp.node == nullptr)
            return false;
        std::vector<int32_t> host_pages;
        int host_slot = -1;
        if (take_ram(int(sp.pages.size()), (has_state() && sp.slot >= 0) ? 1 : 0, host_pages, host_slot)) {
            for (Rank& rk : ranks) {
                gpu::set_device(rk.device);
                rk.kv[0].copy_to_host(sp.pages, host_pages, *rk.stream);
                if (rk.states && sp.slot >= 0)
                    rk.states->copy_to_host(sp.slot, host_slot, *rk.stream);
            }
            give_back(cache->spilled(sp, host_pages, host_slot)); // stream order fences the VRAM ids' reuse
            return true;
        }
        if (const PrefixCache::Freed f = cache->drop_lru_ram(); !f.empty()) {
            give_back(f);
            continue; // the drop may have changed what moves
        }
        const PrefixCache::Freed f = cache->drop(sp);
        give_back(f);
        return !f.empty();
    }
}

// RAM tier ids for `pages` pages and `slots` (0 or 1) slots, all or none (in lockstep across ranks).
bool Engine::Impl::take_ram(int pages, int slots, std::vector<int32_t>& host_pages, int& host_slot) {
    host_pages.clear();
    host_slot = -1;
    bool ok = true;
    for (int i = 0; i < pages; ++i) {
        int h = -1;
        for (size_t r = 0; r < ranks.size(); ++r) {
            const int hr = ranks[r].kv[0].allocate_host();
            if (hr < 0) {
                for (size_t j = 0; j < r; ++j)
                    ranks[j].kv[0].release_host(h);
                ok = false;
                break;
            }
            if (r == 0)
                h = hr;
            else if (hr != h)
                fatal("Engine: HostTier KV page allocation diverged across TP ranks");
        }
        if (!ok)
            break;
        host_pages.push_back(h);
    }
    if (ok && slots > 0 && has_state()) {
        int hs = -1;
        for (size_t r = 0; r < ranks.size(); ++r) {
            const int hr = ranks[r].states->allocate_host();
            if (hr < 0) {
                for (size_t j = 0; j < r; ++j)
                    ranks[j].states->release_host(hs);
                ok = false;
                break;
            }
            if (r == 0)
                hs = hr;
            else if (hr != hs)
                fatal("Engine: HostTier state slot allocation diverged across TP ranks");
        }
        if (ok)
            host_slot = hs;
    }
    if (ok)
        return true;
    for (int32_t h : host_pages)
        for (Rank& rk : ranks)
            rk.kv[0].release_host(h);
    host_pages.clear();
    host_slot = -1;
    return false;
}

// Moves a locked VRAM snapshot into the RAM tier, dropping LRU RAM entries if needed. Returns the host slot id, or -1
// when the RAM tier cannot hold a snapshot.
int Engine::Impl::retire_snapshot_to_ram(int vram_slot) {
    if (!cache || !has_state() || vram_slot < 0)
        return -1;
    std::vector<int32_t> none;
    int host_slot = -1;
    while (!take_ram(0, 1, none, host_slot)) {
        if (const PrefixCache::Freed f = cache->drop_lru_ram(); !f.empty())
            give_back(f);
        else
            return -1;
    }
    for (Rank& rk : ranks) {
        gpu::set_device(rk.device);
        rk.states->copy_to_host(vram_slot, host_slot, *rk.stream);
    }
    return host_slot;
}

// Restores a prefix-cache hit's RAM-tier KV pages and snapshot into VRAM (reserve_for_admission already ensured
// sufficient free VRAM pages for `hit.host_pages`).
void Engine::Impl::restore_cached_prefix(PrefixCache::Match& hit, int live_slot) {
    if (!hit.host_pages.empty()) {
        std::vector<int32_t> pages;
        pages.reserve(hit.host_pages.size());
        for (size_t i = 0; i < hit.host_pages.size(); ++i) {
            pages.push_back(alloc_kv_page(0));
            if (pages.back() < 0)
                fatal("Engine: no free KV page to restore a cached prefix into");
        }
        for (Rank& rk : ranks) {
            gpu::set_device(rk.device);
            rk.kv[0].copy_to_vram(hit.host_pages, pages, *rk.stream);
        }
        give_back(cache->restored(hit.lock, pages)); // stream order fences the RAM pages' reuse
        hit.pages.insert(hit.pages.end(), pages.begin(), pages.end());
    }
    if (has_state()) {
        if (hit.snapshot_at == PageLocation::Host) {
            for (Rank& rk : ranks) {
                gpu::set_device(rk.device);
                rk.states->copy_to_vram(hit.snapshot_slot, live_slot, *rk.stream);
            }
        } else {
            copy_state_slot(live_slot, hit.snapshot_slot);
        }
    }
}

// Running sequences' slots move down to the lowest free ids (a device copy each), then StateSlots shrink to just above
// the highest slot held (behind the host fence).
void Engine::Impl::shrink_states_to_held() {
    if (!has_state())
        return;
    const auto move_down = [&](int& slot) {
        if (slot < 0)
            return;
        const int low = alloc_state_slot();
        if (low >= 0 && low < slot) {
            copy_state_slot(low, slot);
            release_state_slot(slot);
            slot = low;
        } else if (low >= 0) {
            release_state_slot(low);
        }
    };
    int top = cache->max_slot();
    for (Sequence& s : running) {
        if (s.done)
            continue;
        move_down(s.slot);
        move_down(s.tip_slot);
        top = std::max({top, s.slot, s.tip_slot});
    }
    const int n_slots = std::max(1, top + 1);
    if (r0().states->n_slots() <= n_slots)
        return;
    const int old_slots = r0().states->n_slots();
    sync_all_streams(); // the copies above read slots past n_slots
    for (Rank& rk : ranks) {
        if (Status st = rk.states->resize(n_slots); !st)
            fatal("elastic: StateSlots shrink failed: {}", st.error().message);
    }
    record_snapshot();
    log_info("elastic: states {} -> {} slots", old_slots, n_slots);
}

// A state slot for a snapshot, or -1 when none can be had: snapshots are best effort.
int Engine::Impl::take_slot() {
    if (!has_state())
        return -1;
    return make_room_slots(1) ? alloc_state_slot() : -1;
}

void Engine::Impl::give_back(const PrefixCache::Freed& f) {
    for (Rank& rk : ranks) {
        gpu::set_device(rk.device);
        rk.kv[0].invalidate_pages(f.pages, rk.stream->get());
        for (int32_t page : f.pages)
            rk.kv[0].release(page);
        for (int32_t page : f.host_pages)
            rk.kv[0].release_host(page);
        if (rk.states) {
            for (int slot : f.slots)
                rk.states->release(slot);
            for (int slot : f.host_slots)
                rk.states->release_host(slot);
        }
    }
}

// Shrinks KV and StateSlots back to their idle hysteresis floors, or to just above the highest page and slot the
// prefix cache holds (cached prefixes survive idle: that is the time between agent turns), and reclaims freed chunks
// into MoeExecutor.
void Engine::Impl::shrink_at_idle() {
    return_prefill_workspace();
    check_kv_accounting();
    // The prefix cache holds table 0's pages only (a layout with a cache has one table).
    const size_t n_tables = r0().kv.size();
    TablePages kv_floor(n_tables, initial_kv_pages);
    kv_floor[0] = std::max(initial_kv_pages, cache ? cache->max_page() + 1 : 0);
    const int st_floor = has_state() ? std::max(1, cache ? cache->max_slot() + 1 : 0) : 0;
    const int cur_slots = has_state() ? r0().states->n_slots() : 0;
    bool kv_shrinks = false;
    for (size_t t = 0; t < n_tables; ++t)
        kv_shrinks = kv_shrinks || r0().kv[t].n_pages() > kv_floor[t];
    if (!kv_shrinks && cur_slots <= st_floor) {
        record_snapshot();
        return;
    }
    const int old_pages = r0().kv[0].n_pages();
    const int old_slots = cur_slots;
    const uint64_t old_cache = has_moe() ? r0().moe->cache_bytes() : 0;

    sync_all_streams();
    for (size_t t = 0; t < n_tables; ++t) {
        if (r0().kv[t].n_pages() <= kv_floor[t])
            continue;
        for (Rank& rk : ranks) {
            if (Status st = rk.kv[t].resize(kv_floor[t], rk.stream->get()); !st)
                fatal("elastic: idle KV table {} shrink failed: {}", t, st.error().message);
        }
    }
    if (has_state() && cur_slots > st_floor) {
        for (Rank& rk : ranks) {
            if (Status st = rk.states->resize(st_floor); !st)
                fatal("elastic: idle StateSlots shrink failed: {}", st.error().message);
        }
    }

    if (has_moe()) {
        const size_t chunk = r0().chunk_pool->chunk_bytes();
        const size_t kv_chunks = mapped_kv_bytes() / chunk;
        const size_t st_chunks = has_state() ? r0().states->mapped_bytes() / chunk : 0;
        const size_t avail_cache_chunks = r0().chunk_pool->total_chunks() - kv_chunks - st_chunks;
        const size_t cache_target = cache_target_for_chunks(avail_cache_chunks);
        if (cache_target > 0) {
            for (Rank& rk : ranks) {
                gpu::set_device(rk.device);
                if (Status st = rk.moe->resize(cache_target, rk.stream->get()); !st)
                    fatal("elastic: idle expert cache grow failed: {}", st.error().message);
            }
        }
    }
    record_snapshot();
    log_info("elastic: idle shrink kv {} -> {} tokens, states {} -> {} slots, cache {:.2f} -> {:.2f} GiB",
             old_pages * kPageTokens, r0().kv[0].n_pages() * kPageTokens, old_slots,
             has_state() ? r0().states->n_slots() : 0, gib(int64_t(old_cache)),
             gib(int64_t(has_moe() ? r0().moe->cache_bytes() : 0)));
}

void Engine::Impl::check_kv_accounting() const {
    std::vector<int> used(r0().kv.size());
    for (size_t t = 0; t < used.size(); ++t) {
        used[t] = r0().kv[t].used_pages();
        for (size_t r = 1; r < ranks.size(); ++r)
            if (ranks[r].kv[t].used_pages() != used[t])
                fatal("Engine: KV table {} has {} pages allocated on rank 0 but {} on rank {}", t, used[t],
                      ranks[r].kv[t].used_pages(), r);
    }
    std::vector<SeqHold> holds;
    holds.reserve(running.size());
    for (const Sequence& s : running)
        if (!s.done)
            holds.push_back({.pages = &s.pages, .cached_pages = s.cached_tokens / kPageTokens, .n_done = s.n_done});
    if (const std::string err =
            kv_accounting_error(kv_layout, used, cache ? cache->pages(PageLocation::Vram) : 0, holds, window_free);
        !err.empty())
        fatal("Engine: KV page accounting: {}", err);
}

} // namespace am
