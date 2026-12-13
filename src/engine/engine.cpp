#include "engine/engine_internal.h"

#include <algorithm>
#include <utility>

namespace am {

using namespace engine_detail;

Engine::Engine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Engine::Engine(Engine&&) noexcept = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

Engine::~Engine() {
    if (impl_)
        impl_->finish_all("engine stopped");
}

const MemoryPlan& Engine::memory_plan() const {
    return impl_->plan;
}

std::string_view Engine::arch() const {
    return impl_->r0().model ? std::string_view(impl_->r0().model->spec().arch) : std::string_view{};
}

const SamplingDefaults& Engine::sampling_defaults() const {
    return impl_->sampling_defaults;
}

bool Engine::has_vision() const {
    return impl_->r0().model && impl_->r0().model->vision() != nullptr;
}

ElasticSnapshot Engine::elastic_snapshot() const {
    std::lock_guard lock(impl_->mu);
    return impl_->snapshot;
}

void Engine::set_decode_share(std::optional<float> share) {
    impl_->tune_decode.store(false, std::memory_order_release);
    impl_->decode_share_cfg.store(share ? std::clamp(*share, 0.0f, 1.0f) : -1.0f, std::memory_order_release);
}

std::shared_ptr<Channel> Engine::submit(Request request) {
    auto channel = std::make_shared<Channel>();
    const Impl& m = *impl_;
    const int prompt_tokens = int(std::min<size_t>(request.prompt.size(), std::numeric_limits<int>::max()));
    const auto reject = [&](std::string error) {
        channel->finish({.reason = FinishReason::Error,
                         .error = std::move(error),
                         .prompt_tokens = prompt_tokens,
                         .completion_tokens = 0});
        return channel;
    };
    if (request.prompt.empty())
        return reject("the prompt is empty");
    if (request.prompt.size() > size_t(m.plan.max_context))
        return reject(std::format("the prompt has {} tokens, more than the {}-token context", request.prompt.size(),
                                  m.plan.max_context));
    for (int32_t t : request.prompt)
        if (t < 0 || t >= m.n_vocab)
            return reject(std::format("prompt token {} is outside the vocabulary [0, {})", t, m.n_vocab));
    if (request.next_pos < -1)
        return reject(std::format("next_pos is {}, must be -1 or non-negative", request.next_pos));
    if (!request.prompt_positions.empty()) {
        if (request.prompt_positions.size() != request.prompt.size())
            return reject(std::format("{} prompt positions for {} prompt cells", request.prompt_positions.size(),
                                      request.prompt.size()));
        for (size_t i = 0; i < request.prompt_positions.size(); ++i)
            for (int32_t v : request.prompt_positions[i])
                if (v < 0)
                    return reject(std::format("prompt position {} at cell {} is negative", v, i));
        // The table's last temporal position is the last cell's; the first generated token follows it.
        if (request.next_pos < 0)
            request.next_pos = int64_t(request.prompt_positions.back()[0]) + 1;
    } else if (request.next_pos < 0) {
        request.next_pos = int64_t(request.prompt.size());
    }
    if (request.next_pos > std::numeric_limits<int32_t>::max())
        return reject(std::format("next_pos is {}, beyond the int32 positions", request.next_pos));
    if (request.images.size() != request.image_spans.size())
        return reject(std::format("{} images but {} image spans", request.images.size(), request.image_spans.size()));
    if (!request.images.empty()) {
        if (m.r0().model->vision() == nullptr)
            return reject("the model does not support image input");
        if (request.prompt_positions.empty())
            return reject("an image request needs a prompt position table");
        for (size_t i = 0; i < request.images.size(); ++i) {
            const ImageSpan& span = request.image_spans[i];
            const int tokens = request.images[i].image_tokens();
            if (tokens <= 0)
                return reject(std::format("image {} has an empty {}x{} token grid", i, request.images[i].grid.nx,
                                          request.images[i].grid.ny));
            if (span.n_tokens != tokens)
                return reject(std::format("image {} span has {} rows, the {}x{} grid has {}", i, span.n_tokens,
                                          request.images[i].grid.nx, request.images[i].grid.ny, tokens));
            if (span.first_token < 0 || size_t(span.first_token) + size_t(span.n_tokens) > request.prompt.size())
                return reject(std::format("image {} span [{}, {}) is outside the {}-token prompt", i, span.first_token,
                                          span.first_token + span.n_tokens, request.prompt.size()));
            if (i > 0 &&
                request.image_spans[i - 1].first_token + request.image_spans[i - 1].n_tokens > span.first_token)
                return reject(std::format("image spans {} and {} overlap", i - 1, i));
        }
    }
    if (request.max_tokens < 1)
        return reject(std::format("max_tokens is {}, must be at least 1", request.max_tokens));
    {
        std::lock_guard lock(impl_->mu);
        if (impl_->stopping)
            return reject("engine stopped");
        impl_->queue.push_back({std::move(request), channel});
    }
    impl_->cv.notify_one();
    return channel;
}

void Engine::stop() {
    {
        std::lock_guard lock(impl_->mu);
        impl_->stopping = true;
    }
    impl_->cv.notify_all();
}

void Engine::run() {
    Impl& m = *impl_;
    gpu::set_device(m.device);
    for (;;) {
        // 1. Wait when idle; shrink elastic KV/states back to hysteresis floors before sleeping.
        {
            std::unique_lock lock(m.mu);
            if (m.running.empty() && m.queue.empty() && !m.stopping) {
                lock.unlock();
                m.shrink_at_idle();
                lock.lock();
            }
            if (m.running.empty())
                m.cv.wait(lock, [&] { return m.stopping || !m.queue.empty(); });
            if (m.stopping)
                break;
            std::erase_if(m.queue, [](Pending& p) {
                if (!p.channel->cancelled())
                    return false;
                p.channel->finish({.reason = FinishReason::Cancelled,
                                   .error = {},
                                   .prompt_tokens = int(p.request.prompt.size()),
                                   .completion_tokens = 0});
                return true;
            });
        }

        // 2. Admit queued requests while sequence cap and elastic VRAM allow.
        while (m.running.size() < size_t(m.plan.max_seqs)) {
            Pending cand;
            {
                std::lock_guard lock(m.mu);
                if (m.queue.empty())
                    break;
                cand = std::move(m.queue.front());
                m.queue.pop_front();
            }
            if (cand.channel->cancelled()) {
                cand.channel->finish({.reason = FinishReason::Cancelled,
                                      .error = {},
                                      .prompt_tokens = int(cand.request.prompt.size()),
                                      .completion_tokens = 0});
                continue;
            }
            // KV for the prompt past the cached prefix and for the running prompts' pages not allocated yet, and the
            // live state slot. The hit stays locked while room is made, so it can't be evicted for it.
            // Prefix-cache v1: the key is token ids only, so two images of the same size would collide.
            // Image-like requests skip matching (and finish() skips the tip insertion), leaving cached_tokens 0.
            PrefixCache::Match hit = m.cache && cand.request.prompt_positions.empty()
                                         ? m.cache->match(cand.request.prompt)
                                         : PrefixCache::Match{};
            // A hit's pages in RAM come back into VRAM pages.
            int pages = pages_for(int64_t(cand.request.prompt.size())) - int(hit.pages.size());
            for (const Sequence& s : m.running)
                if (!s.done)
                    pages += std::max(0, pages_for(s.n_prompt) - int(s.pages.size()));
            if (!m.make_room(pages, 1)) {
                if (m.cache)
                    m.cache->release(hit.lock);
                if (m.running.empty()) {
                    cand.channel->finish({.reason = FinishReason::Error,
                                          .error = "prompt does not fit in elastic VRAM",
                                          .prompt_tokens = int(cand.request.prompt.size()),
                                          .completion_tokens = 0});
                    continue;
                }
                // Concurrent sequences exceed elastic VRAM: defer admission until a running sequence finishes.
                std::lock_guard lock(m.mu);
                m.queue.push_front(std::move(cand));
                break;
            }
            EncodedImages images;
            if (Status st = m.encode_images(cand.request, images); !st) {
                if (m.cache)
                    m.cache->release(hit.lock);
                cand.channel->finish({.reason = FinishReason::Error,
                                      .error = st.error().message,
                                      .prompt_tokens = int(cand.request.prompt.size()),
                                      .completion_tokens = 0});
                continue;
            }
            m.admit(std::move(cand), std::move(hit), std::move(images));
        }

        for (Sequence& s : m.running)
            if (s.channel->cancelled())
                m.finish(s, FinishReason::Cancelled);
        std::erase_if(m.running, [](const Sequence& s) { return s.done; });
        m.step();
    }
    const uint64_t rounds = m.spec_rounds + m.spec_plain;
    if (rounds > 0) {
        const double accepted_pct = m.spec_drafted > 0 ? 100.0 * double(m.spec_accepted) / double(m.spec_drafted) : 0.0;
        log_info("speculative decoding: {} rounds ({} plain), {} drafts, {} accepted ({:.1f}% of drafts, {:.2f} "
                 "tokens/round)",
                 rounds, m.spec_plain, m.spec_drafted, m.spec_accepted, accepted_pct,
                 double(rounds + m.spec_accepted) / double(rounds));
    }
    if (m.spec_gated > 0)
        log_info("speculative decoding: {} drafts dropped below --spec-mtp-p-min {:.2f}", m.spec_gated, m.mtp_p_min);
    if (m.spec_dflash_rounds > 0)
        log_info("dflash: {} rounds, {} proposals dropped below --spec-dflash-p-min {:.2f}", m.spec_dflash_rounds,
                 m.spec_dflash_gated, m.dflash_p_min);
    m.finish_all("engine stopped");
}

} // namespace am
