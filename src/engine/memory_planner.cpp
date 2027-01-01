#include "engine/engine_internal.h"

namespace am {

using namespace engine_detail;

size_t Engine::Impl::cache_target_for_chunks(size_t r, size_t budget_chunks) const {
    if (!has_moe())
        return 0;
    const Rank& rk = ranks[r];
    const MoeExecutor& moe = *rk.moe;
    if (rk.store && !rk.store->is_pinned())
        return moe.chunks_needed_for(size_t(1) << 44) <= budget_chunks ? (size_t(1) << 44) : 0;
    if (moe.chunks_needed_for(rk.cache_floor) > budget_chunks)
        return 0;
    const size_t cap = cache_cap_bytes > 0 ? std::min(cache_cap_bytes, moe.max_cache_bytes()) : moe.max_cache_bytes();
    // Upper bound for the binary search: enough to reach max_slots in every pool.
    size_t lo = rk.cache_floor;
    size_t hi = std::max(lo, cap) + 1;
    // Note: split_pool_slots takes cache_bytes as the total across pools, which can be larger than sum(slot_bytes) when
    // pools have unequal slot sizes; double hi until chunks_needed_for(hi) hits the cap or exceeds budget_chunks.
    if (cache_cap_bytes == 0) {
        while (hi < (size_t(1) << 44) && moe.chunks_needed_for(hi) <= budget_chunks &&
               moe.chunks_needed_for(hi) < moe.chunks_needed_for(size_t(1) << 44)) {
            lo = hi;
            hi *= 2;
        }
    }
    if (moe.chunks_needed_for(hi - 1) <= budget_chunks)
        return hi - 1;
    while (hi - lo > 1) {
        const size_t mid = lo + (hi - lo) / 2;
        (moe.chunks_needed_for(mid) <= budget_chunks ? lo : hi) = mid;
    }
    return lo;
}

std::optional<size_t> Engine::Impl::available_cache_chunks(size_t r, size_t kv_chunks, size_t st_chunks) const {
    const Rank& rk = ranks[r];
    const size_t chunk = rk.chunk_pool->chunk_bytes();
    const size_t total = rk.chunk_pool->total_chunks();
    // tp_logits_buf is backed only by rank 0's ChunkPool.
    const size_t logits_chunks = (r == 0 && tp_logits_buf) ? tp_logits_buf->mapped_bytes() / chunk : 0;
    const size_t pf_chunks = rank_mapped_prefill_bytes(r) / chunk;
    if (kv_chunks > total)
        return std::nullopt;
    size_t rem = total - kv_chunks;
    if (st_chunks > rem)
        return std::nullopt;
    rem -= st_chunks;
    if (logits_chunks > rem)
        return std::nullopt;
    rem -= logits_chunks;
    if (pf_chunks > rem)
        return std::nullopt;
    return rem - pf_chunks;
}

void Engine::Impl::regrow_expert_cache(const char* what) {
    if (!has_moe())
        return;
    const size_t chunk = r0().chunk_pool->chunk_bytes();
    const size_t kv_chunks = mapped_kv_bytes() / chunk;
    const size_t st_chunks = has_state() ? r0().states->mapped_bytes() / chunk : 0;
    for (size_t r = 0; r < ranks.size(); ++r) {
        Rank& rk = ranks[r];
        if (!rk.moe || (rk.store && !rk.store->is_pinned()))
            continue;
        const std::optional<size_t> avail = available_cache_chunks(r, kv_chunks, st_chunks);
        if (!avail)
            continue;
        const size_t cache_target = cache_target_for_chunks(r, *avail);
        if (cache_target == 0)
            continue;
        const size_t dst_chunks = rk.moe->chunks_needed_for(cache_target);
        const size_t cur_cache_chunks = rk.moe->mapped_cache_bytes() / chunk;
        if (dst_chunks == SIZE_MAX || dst_chunks <= cur_cache_chunks)
            continue;
        gpu::set_device(rk.device);
        if (Status st = rk.moe->resize(cache_target, rk.stream->get()); !st)
            fatal("elastic: {} cache grow failed on rank {}: {}", what, r, st.error().message);
    }
}

size_t Engine::Impl::prefill_workspace_chunks(size_t r, int chunk_tokens, bool streamed, bool split) const {
    const Rank& rk = ranks[r];
    const size_t mc = rk.model->prefill_chunks_for(chunk_tokens, split);
    const int moe_tokens = rk.model->prefill_moe_tokens(chunk_tokens);
    const bool want_stream = rank_want_streamed(r, streamed);
    const size_t ec = rk.moe ? rk.moe->prefill_chunks_for(moe_tokens, want_stream) : 0;
    if (mc == SIZE_MAX || ec == SIZE_MAX)
        return SIZE_MAX;
    return mc + ec;
}

int Engine::Impl::want_kv_stage_pages(int chunk_tokens) const {
    if (r0().kv.size() != 1 || !r0().kv[0].is_tiered() || chunk_tokens <= kKvTierStageMinTokens)
        return 0;
    return r0().kv[0].active_page_limit();
}

size_t Engine::Impl::kv_stage_chunks(int chunk_tokens, bool split) const {
    const int pages = want_kv_stage_pages(chunk_tokens);
    return pages > 0 ? r0().kv[0].prefill_stage_chunks_for(pages, split ? 2 : 1) : 0;
}

size_t Engine::Impl::prefill_avail_chunks(size_t r, int chunk_tokens) const {
    const Rank& rk = ranks[r];
    const size_t chunk = rk.chunk_pool->chunk_bytes();
    const size_t cur_pf = rank_mapped_prefill_bytes(r) / chunk;
    const size_t free = rk.chunk_pool->free_chunks();
    const size_t cur_cache = rk.moe ? rk.moe->mapped_cache_bytes() / chunk : 0;
    const size_t floor_chunks = rk.moe ? rk.moe->chunks_needed_for(rk.cache_floor) : 0;
    const bool locked_in_vram = rk.moe && rk.store && !rk.store->is_pinned();
    const size_t borrowable = (!locked_in_vram && cur_cache > floor_chunks) ? cur_cache - floor_chunks : 0;
    const size_t avail = cur_pf + free + borrowable;
    if (chunk_tokens <= 16384)
        return avail;
    // Chunks above 16k double model activation scratch; only pick >16384 when it fits without borrowing more than
    // half of a pinned-offload expert cache so a single prefill chunk never evicts most of decode's hot experts.
    // A model with span prefill keeps intra-layer activations sized to its sub-chunk, so a >16k span does not double
    // workspace the way a single chunk's activations would; it may borrow the normal prefill availability.
    const ModelSpec& mspec = rk.model->spec();
    const bool span_model = mspec.prefill_span_tokens > 0 && mspec.prefill_subchunk_tokens > 0;
    const bool pinned_offload = rk.moe && rk.store && rk.store->is_pinned();
    return (pinned_offload && !span_model) ? std::min(avail, cur_pf + free + cur_cache / 2) : avail;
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
    const ModelSpec& mspec = r0().model->spec();
    int cap = std::min(others_decoding ? concurrent_max_chunk : plan.max_chunk, prefill_max_tokens);
    if (mspec.prefill_span_tokens > 0)
        cap = std::min(cap, mspec.prefill_span_tokens);
    int want = int(std::min<int64_t>(remaining, std::max(1, cap)));
    // Two equal halves need an even chunk. Trim one token only when this chunk would actually split, so the A/B arms
    // see the same boundary; the leftover token runs as the next (tiny) chunk in both.
    if (allow_split && prefill_pipeline_available() && want > 1 && want % 2 != 0 &&
        r0().model->pipeline_capable(want - 1, pipeline_min_tokens))
        --want;

    std::vector<size_t> avail_by_rank(ranks.size());
    std::vector<size_t> avail_above_16k_by_rank(ranks.size());
    for (size_t r = 0; r < ranks.size(); ++r) {
        avail_by_rank[r] = prefill_avail_chunks(r);
        avail_above_16k_by_rank[r] = prefill_avail_chunks(r, 16385);
    }
    const auto make_choice = [&](int t, bool streamed) -> PrefillChoice {
        const bool split = allow_split && want_prefill_split(t);
        // The pipeline takes the routed MoE path (one executor call at a time), never the streaming double buffer:
        // mapping it would only waste chunks and would mislabel the timed path as streamed.
        return {.tokens = t, .streamed = streamed && !split, .split = split};
    };
    const auto fits = [&](const PrefillChoice& c, bool with_kv_stage) {
        const size_t stage = with_kv_stage ? kv_stage_chunks(c.tokens, c.split) : 0;
        if (with_kv_stage && stage == SIZE_MAX)
            return false;
        for (size_t r = 0; r < ranks.size(); ++r) {
            const size_t limit = c.tokens > 16384 ? avail_above_16k_by_rank[r] : avail_by_rank[r];
            const size_t base = prefill_workspace_chunks(r, c.tokens, c.streamed, c.split);
            if (base == SIZE_MAX || base + stage > limit)
                return false;
        }
        return true;
    };

    // When every routed expert fits in the VRAM cache (and autotune owns the cutoff), routed prefill avoids
    // copying all experts through the streaming double buffer on every chunk.
    const bool full_cache = !has_moe() || (tune_cutoff && cache_fully_resident());
    const int cutoff = has_moe() ? r0().moe->stream_cutoff() : std::numeric_limits<int>::max();
    const bool want_routed =
        full_cache ? true
                   : ((allow_probe && tune_cutoff && cutoff_tuner) ? cutoff_tuner->use_routed(want) : (want <= cutoff));
    // Try to fit with the elastic KV stage buffer first; only if even a stepped-down chunk cannot fit the stage buffer
    // (extreme VRAM pressure), retry without it so prefill gracefully falls back to tier_resolve.
    constexpr int kCandidates[] = {32768, 16384, 8192, 4096, 2048, 1024, 512, 256, 128, 64, 32};
    const bool has_tiered_kv = r0().kv.size() == 1 && r0().kv[0].is_tiered();
    for (int pass = 0; pass < (has_tiered_kv ? 2 : 1); ++pass) {
        const bool with_stage = pass == 0;
        // Exact remaining tokens (or cap) first.
        if (!want_routed) {
            if (const PrefillChoice c = make_choice(want, true); fits(c, with_stage))
                return c;
        } else {
            if (const PrefillChoice c = make_choice(want, false); fits(c, with_stage))
                return c;
        }

        // Step down through power-of-two candidates: streamed above cutoff, routed at/below cutoff.
        for (int c : kCandidates) {
            if (c >= want)
                continue;
            const bool streamed = !full_cache && c > cutoff;
            if (const PrefillChoice ch = make_choice(c, streamed); fits(ch, with_stage))
                return ch;
        }
        // If double-buffered streaming didn't fit, try routed without double buffer up to want.
        if (want > cutoff) {
            if (const PrefillChoice c = make_choice(want, false); fits(c, with_stage))
                return c;
        }
    }
    // Fallback: fixed decode buffers (0 elastic chunks).
    return make_choice(std::min(want, plan.max_seqs), false);
}

// Acquires durable resources (KV pages and snapshot slot) before sizing and mapping the ephemeral prefill workspace.
// Durable-before-ephemeral guarantees the chosen chunk fits the post-growth ChunkPool in a single pass.
Result<Engine::Impl::PrefillStepPlan> Engine::Impl::prepare_prefill_step(Sequence& s, bool others_decoding) {
    const int64_t start = s.n_done;
    const ModelSpec& mspec = r0().model->spec();
    int cap = std::min(others_decoding ? concurrent_max_chunk : plan.max_chunk, prefill_max_tokens);
    if (mspec.prefill_span_tokens > 0)
        cap = std::min(cap, mspec.prefill_span_tokens);
    const int64_t end_cap = std::min<int64_t>(s.n_prompt, start + std::max(1, cap));

    if (!grow_pages(s, end_cap))
        return PrefillStepPlan{.out_of_context = true};

    // The chunk covering tip T writes the snapshot there; reserve the durable slot before the ephemeral prefill
    // workspace borrows from the expert cache or measures remaining free chunks.
    const bool tip_in_cap = cache && s.cache_this_request && !s.tip_written && s.tip > start && s.tip <= end_cap;
    if (tip_in_cap && s.tip_slot < 0)
        s.tip_slot = take_slot();

    // A position table is prefill-only and cannot be split across the two pipeline halves (each half would need its
    // own cell and position slices). Image requests always run the unpipelined eager path too.
    const bool allow_split = s.prompt_positions.empty() && s.image_slices.empty();
    const PrefillChoice c = choose_prefill_chunk(start, end_cap, others_decoding, allow_split, /*allow_probe=*/true);
    AM_CHECK(prepare_prefill_workspace(c.tokens, c.streamed, c.split));

    const bool hook = tip_in_cap && s.tip <= start + c.tokens && (!has_state() || s.tip_slot >= 0);
    return PrefillStepPlan{.tokens = c.tokens, .hook_tip = hook};
}

// Unmaps all elastic prefill buffers across ranks. Caller must sync_all_streams() first so no in-flight kernels
// still reference these VMM mappings.
Status Engine::Impl::release_prefill_buffers() {
    for (Rank& rk : ranks) {
        AM_CHECK(rk.model->resize_prefill(0));
        if (rk.moe)
            AM_CHECK(rk.moe->resize_prefill(0, false));
        for (KvPool& kv : rk.kv)
            AM_CHECK(kv.resize_prefill_stage(0));
        rk.cur_prefill_streamed = false;
    }
    cur_prefill_tokens = 0;
    cur_prefill_streamed = false;
    cur_prefill_split = false;
    cur_prefill_kv_stage_pages = 0;
    cur_prefill_kv_stage_slots = 0;
    return {};
}

Status Engine::Impl::borrow_cache_chunks(size_t r, size_t shortfall, int chunk_tokens) {
    Rank& rk = ranks[r];
    if (!rk.moe)
        return make_error("elastic: cannot borrow {} chunks on rank {} for {}-token prefill (no expert cache)",
                          shortfall, r, chunk_tokens);
    if (rk.store && !rk.store->is_pinned())
        return make_error("elastic: cannot borrow {} chunks on rank {} for {}-token prefill (VRAM-resident experts)",
                          shortfall, r, chunk_tokens);
    const size_t chunk = rk.chunk_pool->chunk_bytes();
    const size_t cur_cache = rk.moe->mapped_cache_bytes() / chunk;
    const size_t target_chunks = cur_cache > shortfall ? cur_cache - shortfall : 0;
    const size_t cache_target = cache_target_for_chunks(r, target_chunks);
    if (cache_target == 0)
        return make_error(
            "elastic: cannot borrow {} chunks on rank {} for {}-token prefill without breaching cache floor", shortfall,
            r, chunk_tokens);
    gpu::set_device(rk.device);
    return rk.moe->resize(cache_target, rk.stream->get());
}

// Maps elastic prefill workspace for (chunk_tokens, streamed, split) plus the tiered KV stage buffer when it fits,
// borrowing from expert cache (down to floor) per rank if needed.
Status Engine::Impl::prepare_prefill_workspace(int chunk_tokens, bool streamed, bool split) {
    const int want_stage_pages = want_kv_stage_pages(chunk_tokens);
    const int want_stage_slots = split ? 2 : 1;
    const size_t stage_need =
        want_stage_pages > 0 ? r0().kv[0].prefill_stage_chunks_for(want_stage_pages, want_stage_slots) : 0;

    bool streamed_matches = true;
    for (size_t r = 0; r < ranks.size(); ++r)
        if (ranks[r].cur_prefill_streamed != rank_want_streamed(r, streamed))
            streamed_matches = false;

    if (chunk_tokens == cur_prefill_tokens && streamed_matches && split == cur_prefill_split) {
        if (want_stage_pages <= cur_prefill_kv_stage_pages &&
            (want_stage_pages == 0 || want_stage_slots <= cur_prefill_kv_stage_slots))
            return {};
        // Active pages grew across chunks of the same prefill: grow only the KV stage buffer without remapping
        // model/MoE prefill scratch.
        const size_t chunk = r0().chunk_pool->chunk_bytes();
        const size_t cur_stage = mapped_kv_prefill_bytes() / chunk;
        const size_t delta = stage_need != SIZE_MAX && stage_need > cur_stage ? stage_need - cur_stage : 0;
        bool stage_fits_all = stage_need != SIZE_MAX;
        for (size_t r = 0; r < ranks.size() && stage_fits_all; ++r) {
            const size_t cur_pf = rank_mapped_prefill_bytes(r) / chunk;
            const size_t avail = prefill_avail_chunks(r, chunk_tokens);
            if (delta > avail - cur_pf)
                stage_fits_all = false;
        }
        sync_all_streams();
        if (stage_fits_all) {
            for (size_t r = 0; r < ranks.size(); ++r) {
                const size_t free = ranks[r].chunk_pool->free_chunks();
                if (delta > free)
                    AM_CHECK(borrow_cache_chunks(r, delta - free, chunk_tokens));
                AM_CHECK(ranks[r].kv[0].resize_prefill_stage(want_stage_pages, want_stage_slots));
            }
            cur_prefill_kv_stage_pages = want_stage_pages;
            cur_prefill_kv_stage_slots = want_stage_slots;
        } else {
            for (Rank& rk : ranks)
                AM_CHECK(rk.kv[0].resize_prefill_stage(0));
            cur_prefill_kv_stage_pages = 0;
            cur_prefill_kv_stage_slots = 0;
        }
        record_snapshot();
        return {};
    }

    std::vector<size_t> need_by_rank(ranks.size());
    for (size_t r = 0; r < ranks.size(); ++r) {
        need_by_rank[r] = prefill_workspace_chunks(r, chunk_tokens, streamed, split);
        if (need_by_rank[r] == SIZE_MAX)
            return make_error("elastic: prefill workspace size for {} tokens is invalid on rank {}", chunk_tokens, r);
    }

    sync_all_streams();
    // Release any previous prefill mapping first so old and new sizes never coexist.
    AM_CHECK(release_prefill_buffers());

    bool map_stage = want_stage_pages > 0 && stage_need != SIZE_MAX;
    for (size_t r = 0; r < ranks.size() && map_stage; ++r) {
        if (need_by_rank[r] + stage_need > prefill_avail_chunks(r, chunk_tokens))
            map_stage = false;
    }

    const int moe_tokens = r0().model->prefill_moe_tokens(chunk_tokens);
    for (size_t r = 0; r < ranks.size(); ++r) {
        Rank& rk = ranks[r];
        const size_t total_need = map_stage ? need_by_rank[r] + stage_need : need_by_rank[r];
        const size_t free = rk.chunk_pool->free_chunks();
        if (total_need > free)
            AM_CHECK(borrow_cache_chunks(r, total_need - free, chunk_tokens));
        const bool want_stream_r = rank_want_streamed(r, streamed);
        AM_CHECK(rk.model->resize_prefill(chunk_tokens, split));
        if (rk.moe)
            AM_CHECK(rk.moe->resize_prefill(moe_tokens, want_stream_r));
        if (map_stage)
            AM_CHECK(rk.kv[0].resize_prefill_stage(want_stage_pages, want_stage_slots));
        rk.cur_prefill_streamed = want_stream_r;
    }
    cur_prefill_tokens = chunk_tokens;
    cur_prefill_streamed = streamed;
    cur_prefill_split = split;
    cur_prefill_kv_stage_pages = map_stage ? want_stage_pages : 0;
    cur_prefill_kv_stage_slots = map_stage ? want_stage_slots : 0;
    record_snapshot();
    return {};
}

// Releases all elastic prefill chunks and returns 100% of them to the expert cache (before decode step 1 or at idle).
void Engine::Impl::return_prefill_workspace() {
    if (mapped_prefill_bytes() == 0)
        return;
    sync_all_streams();
    if (Status st = release_prefill_buffers(); !st)
        fatal("elastic: release prefill workspace failed: {}", st.error().message);

    regrow_expert_cache("return prefill workspace");
    record_snapshot();
}

void Engine::Impl::record_snapshot() {
    uint64_t total_ram_pinned = shared_kv_host_tier ? shared_kv_host_tier->pinned_bytes() : 0;
    for (const Rank& rk : ranks)
        if (rk.host_tier)
            total_ram_pinned += rk.host_tier->pinned_bytes();
    int kv_pages = 0;
    for (const KvPool& kv : r0().kv)
        kv_pages += kv.n_pages();
    ElasticSnapshot s{
        .kv_pages = kv_pages,
        .state_slots = has_state() ? r0().states->n_slots() : 0,
        .cache_bytes = has_moe() ? r0().moe->cache_bytes() : 0,
        .mapped_kv_bytes = mapped_kv_bytes(),
        .mapped_state_bytes = has_state() ? r0().states->mapped_bytes() : 0,
        .mapped_cache_bytes = has_moe() ? r0().moe->mapped_cache_bytes() : 0,
        .mapped_prefill_bytes = rank_mapped_prefill_bytes(0),
        .free_chunks = r0().chunk_pool->free_chunks(),
        .cached_pages = cache ? cache->pages(PageLocation::Vram) : 0,
        .cached_snapshots = cache ? cache->snapshots(PageLocation::Vram) : 0,
        .ram_pages = cache ? cache->pages(PageLocation::Host) : 0,
        .ram_snapshots = cache ? cache->snapshots(PageLocation::Host) : 0,
        .ram_pinned_bytes = total_ram_pinned,
        .ranks = {},
    };
    s.ranks.reserve(ranks.size());
    for (size_t r = 0; r < ranks.size(); ++r) {
        const Rank& rk = ranks[r];
        s.ranks.push_back({
            .device = rk.device,
            .cache_bytes = rk.moe ? rk.moe->cache_bytes() : 0,
            .mapped_cache_bytes = rk.moe ? rk.moe->mapped_cache_bytes() : 0,
            .mapped_prefill_bytes = rank_mapped_prefill_bytes(r),
            .free_chunks = rk.chunk_pool->free_chunks(),
        });
    }
    // When elastic VRAM resizes a rank's resting expert cache by >10% (not a temporary prefill borrow), notify tuners.
    if (has_moe() && cur_prefill_tokens == 0) {
        bool any_tuned_rank_resized = false;
        for (size_t r = 0; r < ranks.size(); ++r) {
            Rank& rk = ranks[r];
            const size_t cur_bytes = rk.moe ? rk.moe->cache_bytes() : 0;
            if (rk.last_tuned_cache_bytes == 0)
                continue;
            const size_t diff = cur_bytes > rk.last_tuned_cache_bytes ? cur_bytes - rk.last_tuned_cache_bytes
                                                                      : rk.last_tuned_cache_bytes - cur_bytes;
            if (diff * 10 < rk.last_tuned_cache_bytes)
                continue;
            rk.last_tuned_cache_bytes = cur_bytes;
            if (decode_tuner_rank < 0 || decode_tuner_rank == int(r))
                any_tuned_rank_resized = true;
            if (rk.host_profile && rk.store && rk.store->bytes() > 0) {
                const double res = double(cur_bytes) / double(rk.store->bytes());
                const TunedParams tp_p = derive_initial_params(*rk.host_profile, res, n_expert, n_expert_used);
                rk.seeded_decode_share = tp_p.decode_share;
                if (tune_routed) {
                    rk.routed_use_cpu = tp_p.routed_share.has_value();
                    gpu::set_device(rk.device);
                    rk.moe->set_routed_use_cpu(rk.routed_use_cpu);
                    if (tp_p.routed_share) {
                        rk.moe->set_routed_fetch_share(*tp_p.routed_share, rk.stream->get());
                        rk.applied_routed_share = *tp_p.routed_share;
                    }
                }
            }
        }
        if (any_tuned_rank_resized && tune_decode.load(std::memory_order_acquire)) {
            for (auto& [key, st] : share_tuners)
                st.on_cache_resized();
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
    const size_t kv_chunks = kv_chunks_for(target, page_bytes, chunk);
    const size_t st_chunks = has_state() ? ceil_div(size_t(needed_slots) * r0().states->bytes_per_slot(), chunk) : 0;

    std::vector<bool> need_shrink(ranks.size(), false);
    std::vector<size_t> cache_target(ranks.size(), 0);
    for (size_t r = 0; r < ranks.size(); ++r) {
        const std::optional<size_t> avail_r = available_cache_chunks(r, kv_chunks, st_chunks);
        if (!avail_r)
            return false;
        const Rank& rk = ranks[r];
        const size_t cur_cache_chunks = rk.moe ? rk.moe->mapped_cache_bytes() / chunk : 0;
        if (rk.moe && cur_cache_chunks > *avail_r) {
            if (rk.store && !rk.store->is_pinned())
                return false;
            need_shrink[r] = true;
            cache_target[r] = cache_target_for_chunks(r, *avail_r);
            if (cache_target[r] == 0)
                return false;
        }
    }

    const int old_slots = cur_slots;
    const uint64_t old_cache = has_moe() ? r0().moe->cache_bytes() : 0;

    // Host-side fence before any VMM remap (ARCHITECTURE.md 4).
    sync_all_streams();
    // Grow lazy tiered host KV slabs BEFORE mutating VRAM (expert cache / VirtualBuffer), so a host-RAM failure
    // leaves VRAM untouched. Distinct shared tables are ensured once.
    for (size_t t = 0; t < n_tables; ++t) {
        if (target[t] <= old_pages[t])
            continue;
        for (Rank& rk : ranks) {
            if (!rk.kv[t].is_tiered() || !rk.kv[t].is_host_writer())
                continue;
            if (Status st = rk.kv[t].tier_host_table()->ensure_pages(target[t]); !st) {
                log_error("elastic: KV table {} host slab grow to {} pages failed: {}", t, target[t],
                          st.error().message);
                return false;
            }
        }
    }
    for (size_t r = 0; r < ranks.size(); ++r) {
        if (!need_shrink[r])
            continue;
        Rank& rk = ranks[r];
        gpu::set_device(rk.device);
        if (Status st = rk.moe->resize(cache_target[r], rk.stream->get()); !st) {
            log_error("elastic: expert cache shrink failed on rank {}: {}", r, st.error().message);
            return false;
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
    // Tables may map different page counts; report their total and, when there is one, its tokens.
    int old_total = 0, new_total = 0;
    for (size_t t = 0; t < n_tables; ++t) {
        old_total += old_pages[t];
        new_total += r0().kv[t].n_pages();
    }
    log_info("elastic: kv {} -> {} pages ({} table{}), states {} -> {} slots, cache {:.2f} -> {:.2f} GiB",
             old_total, new_total, n_tables, n_tables == 1 ? "" : "s", old_slots,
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
bool Engine::Impl::reserve_for_admission(int64_t prompt_tokens, const PrefixCache::Match& hit) {
    TablePages pages(kv_layout.size(), 0);
    TablePages missing;
    // A windowed table needs only the pages live during a prefill chunk, not one per prompt page.
    for (size_t t = 0; t < kv_layout.size(); ++t) {
        const bool full = kv_layout[t].window <= 0 || !window_free;
        if (full) {
            const int cached = [&] {
                if (int(t) == cache_full_table)
                    return int(hit.pages.size());
                if (kv_layout[t].window > 0 && t < hit.window_pages.size())
                    return int(hit.window_pages[t].size());
                return 0;
            }();
            pages[t] = std::max(0, table_pages_for(kv_layout, t, prompt_tokens) - cached);
        } else {
            const int64_t cached = std::max<int64_t>(0, std::min<int64_t>(hit.tokens, prompt_tokens));
            const int64_t chunk = std::min<int64_t>(std::max<int64_t>(0, prompt_tokens - cached), plan.max_chunk);
            if (chunk <= 0) {
                pages[t] = 0;
            } else {
                const int64_t peak = table_pages_for(kv_layout, t, cached + chunk) -
                                     table_first_live_page(kv_layout, t, cached);
                const int borrowed =
                    cached > 0 && t < hit.window_pages.size() ? int(hit.window_pages[t].size()) : 0;
                pages[t] = std::max(0, int(peak) - borrowed);
            }
        }
    }
    TablePages running_missing;
    for (const Sequence& s : running) {
        if (s.done)
            continue;
        s.pages.missing(kv_layout, s.n_prompt, missing);
        for (size_t t = 0; t < kv_layout.size(); ++t) {
            if (!window_free || kv_layout[t].window <= 0) {
                pages[t] += missing[t];
            } else {
                // The next chunk's new logical pages (its grow() allocation), not peak-minus-live: live includes
                // retained tip-window pages behind the window, which peak did not count.
                const int64_t remaining = std::max<int64_t>(0, s.n_prompt - s.n_done);
                const int64_t chunk = std::min<int64_t>(remaining, plan.max_chunk);
                if (chunk <= 0) {
                    continue;
                }
                s.pages.missing(kv_layout, s.n_done + chunk, running_missing);
                pages[t] += running_missing[t];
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
        const size_t n_tables = kv_layout.size();
        bool window_move = false;
        for (const auto& v : sp.window_pages)
            window_move = window_move || !v.empty();
        if (sp.slot < 0 && sp.pages.empty() && !window_move)
            return false; // defensive: an empty spill would make make_room loop without progress
        std::vector<int32_t> host_pages;
        int host_slot = -1;
        std::vector<std::vector<int32_t>> host_window(n_tables);
        bool ok = true;
        if (cache_full_table >= 0 && !sp.pages.empty())
            ok = take_ram_pages(size_t(cache_full_table), int(sp.pages.size()), host_pages);
        else if (!sp.pages.empty())
            ok = false;
        if (ok && sp.slot >= 0)
            ok = has_state() && take_ram_slot(host_slot);
        for (size_t t = 0; ok && t < n_tables; ++t)
            if (t < sp.window_pages.size() && !sp.window_pages[t].empty())
                ok = take_ram_pages(t, int(sp.window_pages[t].size()), host_window[t]);
        if (ok) {
            for (Rank& rk : ranks) {
                gpu::set_device(rk.device);
                if (cache_full_table >= 0 && !sp.pages.empty())
                    rk.kv[size_t(cache_full_table)].copy_to_host(sp.pages, host_pages, *rk.stream);
                if (sp.slot >= 0)
                    rk.states->copy_to_host(sp.slot, host_slot, *rk.stream);
                for (size_t t = 0; t < n_tables; ++t)
                    if (t < sp.window_pages.size() && !sp.window_pages[t].empty())
                        rk.kv[t].copy_to_host(sp.window_pages[t], host_window[t], *rk.stream);
            }
            const PrefixCache::Freed freed = cache->spilled(sp, host_pages, host_slot, host_window);
            give_back(freed); // stream order fences VRAM reuse
            return !freed.empty();
        }
        // Allocation failed: return any RAM ids acquired for this attempt, then evict RAM entries instead.
        if (!host_pages.empty())
            free_ram_pages(size_t(cache_full_table), host_pages);
        if (host_slot >= 0)
            free_ram_slot(host_slot);
        for (size_t t = 0; t < n_tables; ++t)
            if (!host_window[t].empty())
                free_ram_pages(t, host_window[t]);
        if (const PrefixCache::Freed f = cache->drop_lru_ram(); !f.empty()) {
            give_back(f);
            continue; // the drop may have changed what moves
        }
        const PrefixCache::Freed f = cache->drop(sp);
        give_back(f);
        return !f.empty();
    }
}

// RAM tier ids for `pages` pages of `table`, all or none (lockstep across ranks).
bool Engine::Impl::take_ram_pages(size_t table, int pages, std::vector<int32_t>& host_pages) {
    host_pages.clear();
    for (int i = 0; i < pages; ++i) {
        int32_t id = -1;
        size_t done = 0;
        bool ok = true;
        for (size_t r = 0; r < ranks.size(); ++r) {
            const int hr = ranks[r].kv[table].allocate_host();
            if (r == 0)
                id = hr;
            if (hr < 0 || (r > 0 && hr != id)) {
                if (hr >= 0)
                    ranks[r].kv[table].release_host(hr);
                for (size_t j = 0; j < done; ++j)
                    ranks[j].kv[table].release_host(id);
                ok = false;
                break;
            }
            ++done;
        }
        if (!ok) {
            free_ram_pages(table, host_pages);
            host_pages.clear();
            return false;
        }
        host_pages.push_back(id);
    }
    return true;
}

void Engine::Impl::free_ram_pages(size_t table, const std::vector<int32_t>& host_pages) {
    for (int32_t id : host_pages)
        for (Rank& rk : ranks)
            rk.kv[table].release_host(id);
}

bool Engine::Impl::take_ram_slot(int& host_slot) {
    host_slot = -1;
    if (!has_state())
        return false;
    int id = -1;
    size_t done = 0;
    for (size_t r = 0; r < ranks.size(); ++r) {
        const int hr = ranks[r].states->allocate_host();
        if (r == 0)
            id = hr;
        if (hr < 0 || (r > 0 && hr != id)) {
            if (hr >= 0)
                ranks[r].states->release_host(hr);
            for (size_t j = 0; j < done; ++j)
                ranks[j].states->release_host(id);
            return false;
        }
        ++done;
    }
    host_slot = id;
    return true;
}

void Engine::Impl::free_ram_slot(int host_slot) {
    if (host_slot < 0)
        return;
    for (Rank& rk : ranks)
        rk.states->release_host(host_slot);
}

// Copies a kept older snapshot (the VRAM state slot and/or window pages) into RAM ids. Returns false (after freeing
// any ids acquired) when the RAM tier cannot take it.
bool Engine::Impl::snapshot_to_ram(const PrefixCache::Snapshot& snap, int& host_slot,
                                   std::vector<std::vector<int32_t>>& host_window) {
    host_slot = -1;
    host_window.assign(kv_layout.size(), {});
    const bool slot_vram = snap.snap && snap.slot >= 0 && snap.at == PageLocation::Vram;
    bool win_vram = false;
    for (size_t t = 0; t < kv_layout.size(); ++t) {
        const size_t n = snap.window.size() > t ? snap.window[t].size() : 0;
        if (kv_layout[t].window > 0 && n > 0 && snap.window_at == PageLocation::Vram)
            win_vram = true;
    }
    if (slot_vram && !take_ram_slot(host_slot))
        return false;
    if (win_vram) {
        for (size_t t = 0; t < kv_layout.size(); ++t) {
            const size_t n = snap.window.size() > t ? snap.window[t].size() : 0;
            if (kv_layout[t].window > 0 && n > 0 &&
                !take_ram_pages(t, int(n), host_window[t])) {
                if (host_slot >= 0)
                    free_ram_slot(host_slot);
                for (size_t j = 0; j < t; ++j)
                    free_ram_pages(j, host_window[j]);
                return false;
            }
        }
    }
    for (Rank& rk : ranks) {
        gpu::set_device(rk.device);
        if (slot_vram)
            rk.states->copy_to_host(snap.slot, host_slot, *rk.stream);
        if (win_vram) {
            for (size_t t = 0; t < kv_layout.size(); ++t)
                if (kv_layout[t].window > 0 && t < snap.window.size() && !snap.window[t].empty())
                    rk.kv[t].copy_to_host(snap.window[t], host_window[t], *rk.stream);
        }
    }
    return true;
}

// Restores a prefix-cache hit's RAM-tier KV pages and snapshot into VRAM (reserve_for_admission already ensured
// sufficient free VRAM pages for `hit.host_pages` and `hit.window_host_pages`).
void Engine::Impl::restore_cached_prefix(PrefixCache::Match& hit, int live_slot) {
    const int full = cache_full_table;
    if (!hit.host_pages.empty()) {
        if (full < 0)
            fatal("Engine: prefix-cache path pages without a full KV table");
        std::vector<int32_t> pages;
        pages.reserve(hit.host_pages.size());
        for (size_t i = 0; i < hit.host_pages.size(); ++i) {
            pages.push_back(alloc_kv_page(size_t(full)));
            if (pages.back() < 0)
                fatal("Engine: no free KV page to restore a cached prefix into");
        }
        for (Rank& rk : ranks) {
            gpu::set_device(rk.device);
            rk.kv[size_t(full)].copy_to_vram(hit.host_pages, pages, *rk.stream);
        }
        // Replicated tiered KV: rank 0 restored host K/V on its stream; sync before rank 1's next step reads it.
        if (ranks.size() > 1 && r0().kv[size_t(full)].is_tiered() && r0().kv[size_t(full)].is_replicated())
            r0().stream->sync();
        give_back(cache->restored(hit.lock, pages)); // stream order fences the RAM pages' reuse
        hit.pages.insert(hit.pages.end(), pages.begin(), pages.end());
    }
    bool window_host = false;
    for (size_t t = 0; t < hit.window_host_pages.size(); ++t)
        window_host = window_host || !hit.window_host_pages[t].empty();
    if (window_host) {
        std::vector<std::vector<int32_t>> vram(kv_layout.size());
        for (size_t t = 0; t < kv_layout.size(); ++t) {
            if (t >= hit.window_host_pages.size() || hit.window_host_pages[t].empty())
                continue;
            for (size_t i = 0; i < hit.window_host_pages[t].size(); ++i) {
                vram[t].push_back(alloc_kv_page(t));
                if (vram[t].back() < 0)
                    fatal("Engine: no free KV page to restore a cached prefix window into");
            }
            for (Rank& rk : ranks) {
                gpu::set_device(rk.device);
                rk.kv[t].copy_to_vram(hit.window_host_pages[t], vram[t], *rk.stream);
            }
        }
        give_back(cache->restored_windows(hit.lock, vram));
        hit.window_pages = std::move(vram);
    }
    if (has_state() && hit.snapshot_slot >= 0) {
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
    const int full = cache_full_table;
    for (Rank& rk : ranks) {
        gpu::set_device(rk.device);
        if (full >= 0) {
            if (!f.pages.empty())
                rk.kv[size_t(full)].invalidate_pages(f.pages, rk.stream->get());
            for (int32_t page : f.pages)
                rk.kv[size_t(full)].release(page);
            for (int32_t page : f.host_pages)
                rk.kv[size_t(full)].release_host(page);
        } else if (!f.pages.empty() || !f.host_pages.empty()) {
            fatal("Engine: prefix-cache path pages without a full KV table");
        }
        for (size_t t = 0; t < f.window_pages.size() && t < rk.kv.size(); ++t) {
            if (!f.window_pages[t].empty())
                rk.kv[t].invalidate_pages(f.window_pages[t], rk.stream->get());
            for (int32_t page : f.window_pages[t])
                rk.kv[t].release(page);
        }
        for (size_t t = 0; t < f.window_host_pages.size() && t < rk.kv.size(); ++t)
            for (int32_t page : f.window_host_pages[t])
                rk.kv[t].release_host(page);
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
    // The prefix cache may hold VRAM pages of any table; idle shrinking must keep them mapped.
    const size_t n_tables = r0().kv.size();
    TablePages kv_floor(n_tables, initial_kv_pages);
    if (cache)
        for (size_t t = 0; t < n_tables; ++t)
            kv_floor[t] = std::max(initial_kv_pages, cache->max_page(t) + 1);
    const int st_floor = has_state() ? std::max(1, cache ? cache->max_slot() + 1 : 0) : 0;
    const int cur_slots = has_state() ? r0().states->n_slots() : 0;
    bool kv_shrinks = false;
    for (size_t t = 0; t < n_tables; ++t)
        kv_shrinks = kv_shrinks || r0().kv[t].n_pages() > kv_floor[t];
    if (!kv_shrinks && cur_slots <= st_floor) {
        record_snapshot();
        return;
    }
    std::vector<int> old_pages(n_tables);
    for (size_t t = 0; t < n_tables; ++t)
        old_pages[t] = r0().kv[t].n_pages();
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

    regrow_expert_cache("idle expert");
    record_snapshot();
    int old_total = 0, new_total = 0;
    for (size_t t = 0; t < n_tables; ++t) {
        old_total += old_pages[t];
        new_total += r0().kv[t].n_pages();
    }
    log_info("elastic: idle shrink kv {} -> {} pages ({} table{}), states {} -> {} slots, cache {:.2f} -> {:.2f} GiB",
             old_total, new_total, n_tables, n_tables == 1 ? "" : "s", old_slots,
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
            holds.push_back({.pages = &s.pages, .n_done = s.n_done});
    std::vector<int> cache_pages(used.size(), 0);
    if (cache)
        for (size_t t = 0; t < cache_pages.size(); ++t)
            cache_pages[t] = cache->pages(PageLocation::Vram, t);
    if (const std::string err = kv_accounting_error(kv_layout, used, cache_pages, holds, window_free);
        !err.empty())
        fatal("Engine: KV page accounting: {}", err);
}

} // namespace am
