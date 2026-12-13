#include "engine/engine_internal.h"

#include <algorithm>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace am {

using namespace engine_detail;

std::span<const int32_t> Engine::Impl::predecessors(const Sequence& s, int64_t start_cell, int32_t* out) const {
    if (start_cell == 0 || n_prev == 0)
        return {};
    for (int k = 0; k < n_prev; ++k) {
        const int64_t cell = start_cell - n_prev + k;
        out[k] = cell < 0 ? -1 : s.tokens[size_t(cell)];
    }
    return {out, size_t(n_prev)};
}

bool Engine::Impl::grow_pages(Sequence& s, int64_t end_tok) {
    if (end_tok > plan.max_context)
        return false;
    const int need = pages_for(end_tok) - int(s.pages.size());
    if (need > 0 && !make_room(need, 0))
        return false;
    while (int64_t(s.pages.size()) * kPageTokens < end_tok)
        s.pages.push_back(alloc_kv_page());
    return true;
}

// Stop, Length and Cancelled give the cache the request's tip, if prefill wrote it: its tokens and pages up
// to T and the snapshot there, as a VRAM tip. The tip the request resumed from becomes an older snapshot: into RAM
// when it is far enough past the previous one, else discarded. Then everything the cache didn't take is freed.
void Engine::Impl::finish(Sequence& s, FinishReason reason, std::string error) {
    if (ple_ahead.valid && ple_ahead.seq_id == s.id)
        cancel_ple_ahead();
    s.channel->finish({.reason = reason,
                       .error = std::move(error),
                       .prompt_tokens = s.n_prompt,
                       .completion_tokens = s.n_generated,
                       .cached_tokens = s.cached_tokens});
    if (s.n_generated > 0) {
        if (reason == FinishReason::Stop || reason == FinishReason::Length)
            log_decode_final(s, "finished");
        else if (reason == FinishReason::Cancelled)
            log_decode_final(s, "cancelled");
    }
    const uint64_t req_rounds = s.spec_rounds + s.spec_plain;
    if (req_rounds > 0) {
        const double pct = s.spec_drafted > 0 ? 100.0 * double(s.spec_accepted) / double(s.spec_drafted) : 0.0;
        std::string extra;
        if (s.spec_dflash_rounds > 0) {
            const double rounds = double(s.spec_dflash_rounds);
            extra = std::format("; dflash rounds {}, gated {}, block {:.2f} ms, selector {:.2f} ms, "
                                "verify {:.2f} ms/round",
                                s.spec_dflash_rounds, s.spec_dflash_gated, s.spec_dflash_block_ms / rounds,
                                s.spec_dflash_selector_ms / rounds, s.spec_dflash_verify_ms / rounds);
        } else {
            extra = std::format("; mtp misses: ready {}, fail {}, gated {}", s.spec_mtp_ready_miss, s.spec_mtp_fail,
                                s.spec_mtp_gated);
        }
        log_info("req {}: speculate {} rounds ({} plain, {} n-gram), {} drafts, {} accepted ({:.1f}%), "
                 "{:.2f} tokens/round{}",
                 s.id, req_rounds, s.spec_plain, s.spec_ngram, s.spec_drafted, s.spec_accepted, pct,
                 double(req_rounds + s.spec_accepted) / double(req_rounds), extra);
    }
    // The page table: [0, P) the cache's; then the sequence's own, of which the cache may take [P, T).
    size_t own_from = size_t(s.cached_tokens / kPageTokens);
    std::vector<int32_t> dups;
    if (cache && s.cache_this_request && reason != FinishReason::Error && s.tip_written) {
        const size_t n_tip = size_t(s.tip / kPageTokens);
        PrefixCache::Inserted r = cache->insert_tip(std::span(s.tokens).first(size_t(s.tip)),
                                                    std::span(s.pages).first(n_tip), s.tip_slot, s.lock);
        give_back(r.freed);
        if (r.took_slot)
            s.tip_slot = -1;
        dups = std::move(r.dups);
        own_from = n_tip;
        if (cache->keeps(s.resumed)) {
            const PrefixCache::Snapshot old = cache->snapshot(s.resumed);
            int host_slot = -1;
            if (has_state() && old.at == PageLocation::Vram && old.slot >= 0) {
                // The node is on this sequence's locked path, so dropping RAM entries for room never touches it.
                std::vector<int32_t> none;
                while (!take_ram(0, 1, none, host_slot))
                    if (const PrefixCache::Freed f = cache->drop_lru_ram(); !f.empty())
                        give_back(f);
                    else
                        break;
                if (host_slot >= 0) {
                    for (Rank& rk : ranks) {
                        gpu::set_device(rk.device);
                        rk.states->copy_to_host(old.slot, host_slot, *rk.stream);
                    }
                }
            }
            give_back(cache->retire(s.resumed, host_slot));
        } else if (cache->snapshot(s.resumed).tip) {
            give_back(cache->retire(s.resumed, -1));
        }
    }
    if (cache)
        cache->release(s.lock);
    s.lock = nullptr;
    s.resumed = nullptr;
    for (size_t i = own_from; i < s.pages.size(); ++i)
        release_kv_page(s.pages[i]);
    for (int32_t page : dups)
        release_kv_page(page);
    s.pages.clear();
    for (int slot : {s.slot, s.tip_slot})
        if (slot >= 0)
            release_state_slot(slot);
    spec_on_finish(s);
    release_images(s);
    s.done = true;
}

void Engine::Impl::take_token(Sequence& s, int32_t id) {
    s.tokens.push_back(id);
    if (use_ngram && s.cache_this_request)
        s.drafter.append(id);
    ++s.n_generated;
    if (std::ranges::find(s.request.stop_tokens, id) != s.request.stop_tokens.end()) {
        finish(s, FinishReason::Stop);
        return;
    }
    s.channel->push(id);
    if (s.n_generated >= s.request.max_tokens)
        finish(s, FinishReason::Length);
}

// Sampling is deterministic per (seed, position): the step is the position of the token being sampled.
kernels::SamplingParams Engine::Impl::sampling_of(const Sequence& s) const {
    kernels::SamplingParams p = s.request.sampling;
    p.step = uint64_t(s.tokens.size());
    return p;
}

// Encodes every image of a request once on rank 0, copies the blocks into one persistent per-rank buffer, and
// records the prompt spans. Nothing here runs per decode step; the buffers stay alive until the last prefill chunk
// is enqueued. Called on the engine thread between steps.
Status Engine::Impl::encode_images(const Request& request, EncodedImages& out) {
    out = {};
    if (request.images.empty())
        return {};
    // The span shape and bounds were checked once in submit(); this only sums them and checks the shared headroom.
    const int64_t n_embd = r0().model->spec().n_embd;
    size_t rows = 0;
    for (const ImageSpan& span : request.image_spans) {
        if (size_t(span.n_tokens) > std::numeric_limits<size_t>::max() - rows)
            return make_error("image token rows overflow a byte count");
        rows += size_t(span.n_tokens);
    }
    const size_t capacity = size_t(plan.max_seqs) * r0().model->vision_max_image_tokens();
    if (rows > capacity || image_rows_in_use > capacity - rows)
        return make_error("image request needs {} embedding rows, {} of the {}-row vision headroom are free", rows,
                          capacity - std::min(capacity, image_rows_in_use), capacity);
    const size_t floats = rows * size_t(n_embd);
    if (size_t(n_embd) <= 0 || (floats / size_t(n_embd) != rows) ||
        floats > std::numeric_limits<size_t>::max() / sizeof(float))
        return make_error("image embeddings of {} rows x {} columns overflow a byte count", rows, n_embd);
    const size_t bytes = floats * sizeof(float);

    gpu::set_device(device);
    AM_TRY(gpu::Event encode_start, gpu::Event::create(device, /*timing=*/true));
    encode_start.record(*ranks[0].stream);
    AM_TRY(gpu::DeviceBuffer rank0, gpu::DeviceBuffer::create(device, bytes));
    auto* dst = static_cast<float*>(rank0.data());
    size_t at = 0;
    out.slices.reserve(request.images.size());
    for (size_t i = 0; i < request.images.size(); ++i) {
        const ImageSpan& span = request.image_spans[i];
        AM_TRY(const float* copied, r0().model->encode_image_copy(request.images[i], dst + at, ranks[0].stream->get()));
        (void)copied;
        out.slices.push_back({.first_token = span.first_token, .n_tokens = span.n_tokens, .embeddings = {}});
        out.slices.back().embeddings[0] = dst + at;
        at += size_t(span.n_tokens) * size_t(n_embd);
    }
    out.buffers.push_back(std::move(rank0));
    if (ranks.size() > 1) {
        gpu::set_device(ranks[1].device);
        AM_TRY(gpu::DeviceBuffer rank1, gpu::DeviceBuffer::create(ranks[1].device, bytes));
        gpu::copy_peer_async(rank1.data(), ranks[1].device, out.buffers[0].data(), device, bytes, *ranks[0].stream);
        AM_TRY(gpu::Event ready, gpu::Event::create(device, /*timing=*/false));
        ready.record(*ranks[0].stream);
        ready.make_wait(*ranks[1].stream);
        for (ImageSlice& slice : out.slices)
            slice.embeddings[1] = static_cast<const float*>(rank1.data()) +
                                  (slice.embeddings[0] - static_cast<const float*>(out.buffers[0].data()));
        out.buffers.push_back(std::move(rank1));
        gpu::set_device(device);
    }
    AM_TRY(gpu::Event encode_end, gpu::Event::create(device, /*timing=*/true));
    encode_end.record(*ranks[0].stream);
    out.encode_start = std::move(encode_start);
    out.encode_end = std::move(encode_end);
    out.rows = rows;
    log_info("vision: enqueued {} image(s), {} tokens, {:.1f} MiB per rank", out.slices.size(), rows,
             double(bytes) / (1 << 20));
    return {};
}

// Returns a sequence's image embedding rows to the vision headroom. Idempotent: the last prefill chunk releases
// them, and finish() covers a request that is cancelled or fails before that.
void Engine::Impl::release_images(Sequence& s) {
    if (s.image_rows > 0) {
        image_rows_in_use -= s.image_rows;
        s.image_rows = 0;
    }
    s.image_slices.clear();
    s.image_buffers.clear();
    s.request.images.clear();
}

// A hit restores the cached snapshot into the live slot with a copy and starts the page table with the cached pages,
// so prefill starts at P (ARCHITECTURE.md 4). Pages and a snapshot in RAM are copied back first (make_room made room
// for the pages).
void Engine::Impl::admit(Pending p, PrefixCache::Match hit, EncodedImages images) {
    Sequence s;
    s.id = ++next_seq_id;
    s.channel = std::move(p.channel);
    s.tokens = std::move(p.request.prompt);
    s.n_prompt = int(s.tokens.size());
    s.request = std::move(p.request);
    s.image_buffers = std::move(images.buffers);
    s.image_slices = std::move(images.slices);
    s.image_rows = images.rows;
    s.image_encode_start = std::move(images.encode_start);
    s.image_encode_end = std::move(images.encode_end);
    image_rows_in_use += s.image_rows;
    s.prompt_positions = s.request.prompt_positions;
    s.gen_pos0 = s.request.next_pos;
    s.cache_this_request = s.prompt_positions.empty();
    s.slot = alloc_state_slot();
    if (has_state() && s.slot < 0)
        fatal("Engine: no free state slot for an admitted request ({} running, cap {})", running.size(), plan.max_seqs);
    if (hit.tokens > 0) {
        if (!hit.host_pages.empty()) {
            std::vector<int32_t> pages;
            for (size_t i = 0; i < hit.host_pages.size(); ++i) {
                pages.push_back(alloc_kv_page());
                if (pages.back() < 0)
                    fatal("Engine: no free KV page to restore a cached prefix into");
            }
            for (Rank& rk : ranks) {
                gpu::set_device(rk.device);
                rk.kv->copy_to_vram(hit.host_pages, pages, *rk.stream);
            }
            give_back(cache->restored(hit.lock, pages)); // stream order fences the RAM pages' reuse
            hit.pages.insert(hit.pages.end(), pages.begin(), pages.end());
        }
        if (has_state()) {
            if (hit.snapshot_at == PageLocation::Host) {
                for (Rank& rk : ranks) {
                    gpu::set_device(rk.device);
                    rk.states->copy_to_vram(hit.snapshot_slot, s.slot, *rk.stream);
                }
            } else {
                copy_state_slot(s.slot, hit.snapshot_slot);
            }
        }
    } else if (has_state()) {
        reset_state_slot(s.slot);
    }
    s.pages = std::move(hit.pages);
    s.n_done = hit.tokens;
    s.next_pos = s.pos4_of_cell(s.n_done)[0];
    s.cached_tokens = hit.tokens;
    s.channel->admitted(hit.tokens);
    s.lock = s.resumed = hit.lock;
    if (cache && s.cache_this_request)
        s.tip = PrefixCache::turn_edge(s.n_prompt, kPageTokens);
    // v1: a position-table (image) request runs as a plain batched decode, so it holds no draft state at all.
    if (use_ngram && s.cache_this_request)
        s.drafter.append(s.tokens);
    spec_on_admit(s, hit.tokens);
    // No sequence outgrows max_context by more than its last sampled token.
    s.tokens.reserve(size_t(std::min(s.n_prompt + int64_t(s.request.max_tokens), int64_t(plan.max_context) + 1)));
    if (!s.image_slices.empty() && (use_mtp || use_ngram || use_dflash))
        log_info("req {}: speculation is off for this image request (position table)", s.id);
    running.push_back(std::move(s));
}


void Engine::Impl::finish_all(const std::string& error) {
    cancel_ple_ahead();
    for (Sequence& s : running)
        finish(s, FinishReason::Error, error);
    running.clear();
    std::lock_guard lock(mu);
    for (Pending& p : queue)
        p.channel->finish({.reason = FinishReason::Error,
                           .error = error,
                           .prompt_tokens = int(p.request.prompt.size()),
                           .completion_tokens = 0});
    queue.clear();
}


} // namespace am
