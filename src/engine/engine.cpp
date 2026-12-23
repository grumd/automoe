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

int Engine::n_vocab() const {
    return int(impl_->n_vocab);
}

Result<void> Engine::prefill_logits(const Request& request, int64_t first_logit_tok, const LogitCallback& on_chunk) {
    return impl_->prefill_logits(request, first_logit_tok, on_chunk);
}

const SamplingDefaults& Engine::sampling_defaults() const {
    return impl_->sampling_defaults;
}

bool Engine::has_vision() const {
    return impl_->r0().model && impl_->r0().model->vision() != nullptr;
}

Result<vision::PreprocessConfig> Engine::vision_preprocess_config() const {
    const VisionEncoder* vision = impl_->r0().model ? impl_->r0().model->vision() : nullptr;
    if (vision == nullptr)
        return make_error("model has no vision encoder");
    return vision->preprocess_config();
}

Result<vision::PromptSpec> Engine::vision_prompt_spec() const {
    const VisionEncoder* vision = impl_->r0().model ? impl_->r0().model->vision() : nullptr;
    if (vision == nullptr)
        return make_error("model has no vision encoder");
    return vision->prompt_spec();
}

ElasticSnapshot Engine::elastic_snapshot() const {
    std::lock_guard lock(impl_->mu);
    return impl_->snapshot;
}

void Engine::set_decode_share(std::optional<float> share) {
    impl_->tune_decode.store(false, std::memory_order_release);
    impl_->decode_share_cfg.store(share ? std::clamp(*share, 0.0f, 1.0f) : -1.0f, std::memory_order_release);
}

SpecTotals Engine::spec_totals() const {
    const SpecStats& st = impl_->spec_stats;
    return {.rounds = st.rounds() - st.plain, .plain = st.plain, .drafted = st.drafts(), .accepted = st.accepted()};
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
        int64_t previous_last = -1;
        for (size_t i = 0; i < request.images.size(); ++i) {
            const ImageSpan& span = request.image_spans[i];
            const int tokens = request.images[i].image_tokens();
            if (tokens <= 0)
                return reject(std::format("image {} has an empty {}x{} token grid", i, request.images[i].grid.nx,
                                          request.images[i].grid.ny));
            if (int64_t(span.cells.size()) != tokens)
                return reject(std::format("image {} span has {} cells, the {}x{} grid has {}", i, span.cells.size(),
                                          request.images[i].grid.nx, request.images[i].grid.ny, tokens));
            int64_t previous = -1;
            for (size_t row = 0; row < span.cells.size(); ++row) {
                const int32_t cell = span.cells[row];
                if (cell < 0 || size_t(cell) >= request.prompt.size())
                    return reject(std::format("image {} cell {} (row {}) is outside the {}-token prompt", i, cell, row,
                                              request.prompt.size()));
                if (int64_t(cell) <= previous)
                    return reject(std::format("image {} cells are not strictly increasing: cell {} (row {}) follows {}",
                                              i, cell, row, previous));
                previous = cell;
            }
            if (i > 0 && span.cells.front() <= previous_last)
                return reject(std::format("image spans {} and {} overlap", i - 1, i));
            previous_last = span.cells.back();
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
    m.running_loop.store(true, std::memory_order_release);
    struct RunGuard {
        std::atomic<bool>& flag;
        ~RunGuard() { flag.store(false, std::memory_order_release); }
    } guard{m.running_loop};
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
            if (m.try_admit(cand) == Impl::AdmitResult::Deferred) {
                // Concurrent sequences exceed elastic VRAM: defer admission until a running sequence finishes.
                std::lock_guard lock(m.mu);
                m.queue.push_front(std::move(cand));
                break;
            }
        }

        for (Sequence& s : m.running)
            if (s.channel->cancelled())
                m.finish(s, FinishReason::Cancelled);
        std::erase_if(m.running, [](const Sequence& s) { return s.done; });
        m.step();
    }
    // Every request still running finishes first, so the session totals include it.
    m.finish_all("engine stopped");
    if (const std::string text = spec_stats_text(m.spec_stats); !text.empty())
        log_info("speculative decoding: {}", text);
}

} // namespace am
