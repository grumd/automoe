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
            // The node is on this sequence's locked path, so dropping RAM entries for room never touches it.
            const int host_slot = (old.at == PageLocation::Vram) ? retire_snapshot_to_ram(old.slot) : -1;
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

// Encodes every image of a request once across all TP ranks into persistent per-rank buffers, and records the prompt
// spans. Nothing here runs per decode step; the buffers stay alive until the last prefill chunk is enqueued. Called on
// the engine thread between steps.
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

    out.buffers.reserve(ranks.size());
    for (Rank& rk : ranks) {
        gpu::set_device(rk.device);
        AM_TRY(gpu::DeviceBuffer buf, gpu::DeviceBuffer::create(rk.device, bytes));
        out.buffers.push_back(std::move(buf));
    }
    gpu::set_device(device);

    out.slices.reserve(request.images.size());
    size_t at = 0;
    for (size_t i = 0; i < request.images.size(); ++i) {
        const ImageSpan& span = request.image_spans[i];
        ImageSlice slice{.first_token = span.first_token, .n_tokens = span.n_tokens, .embeddings = {}};
        for (size_t r = 0; r < ranks.size(); ++r)
            slice.embeddings[r] = static_cast<const float*>(out.buffers[r].data()) + at;
        out.slices.push_back(slice);
        at += size_t(span.n_tokens) * size_t(n_embd);
    }

    AM_TRY(gpu::Event encode_start, gpu::Event::create(device, /*timing=*/true));
    encode_start.record(*ranks[0].stream);

    const TpComm* comm = tp ? &*tp : nullptr;
    AM_CHECK(run_on_ranks([&](size_t r) -> Status {
        Rank& rk = ranks[r];
        auto* dst = static_cast<float*>(out.buffers[r].data());
        size_t off = 0;
        for (size_t i = 0; i < request.images.size(); ++i) {
            AM_TRY(const float* copied,
                   rk.model->encode_image_copy(request.images[i], dst + off, rk.stream->get(), comm));
            (void)copied;
            off += size_t(request.image_spans[i].n_tokens) * size_t(n_embd);
        }
        return {};
    }));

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

// Matches the prefix cache, reserves durable elastic VRAM, encodes images, and admits the request. Leaves `cand`
// untouched only when returning Deferred (concurrent sequences fill VRAM; caller re-queues it).
Engine::Impl::AdmitResult Engine::Impl::try_admit(Pending& cand) {
    // Prefix-cache v1: the key is token ids only, so two images of the same size would collide.
    // Image-like requests skip matching (and finish() skips the tip insertion), leaving cached_tokens 0.
    PrefixCache::Match hit =
        cache && cand.request.prompt_positions.empty() ? cache->match(cand.request.prompt) : PrefixCache::Match{};
    // The hit stays locked while room is made, so it can't be evicted for it.
    if (!reserve_for_admission(int64_t(cand.request.prompt.size()), int(hit.pages.size()))) {
        if (cache)
            cache->release(hit.lock);
        if (running.empty()) {
            cand.channel->finish({.reason = FinishReason::Error,
                                  .error = "prompt does not fit in elastic VRAM",
                                  .prompt_tokens = int(cand.request.prompt.size()),
                                  .completion_tokens = 0});
            return AdmitResult::Rejected;
        }
        return AdmitResult::Deferred;
    }
    EncodedImages images;
    if (Status st = encode_images(cand.request, images); !st) {
        if (cache)
            cache->release(hit.lock);
        cand.channel->finish({.reason = FinishReason::Error,
                              .error = st.error().message,
                              .prompt_tokens = int(cand.request.prompt.size()),
                              .completion_tokens = 0});
        return AdmitResult::Rejected;
    }
    admit(std::move(cand), std::move(hit), std::move(images));
    return AdmitResult::Admitted;
}

// A hit restores the cached snapshot into the live slot with a copy and starts the page table with the cached pages,
// so prefill starts at P (ARCHITECTURE.md 4). Pages and a snapshot in RAM are copied back first (reserve_for_admission
// made room for the pages).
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
    if (hit.tokens > 0)
        restore_cached_prefix(hit, s.slot);
    else if (has_state())
        reset_state_slot(s.slot);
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
