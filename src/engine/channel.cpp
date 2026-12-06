#include "base/log.h"
#include "engine/engine.h"

#include <utility>

namespace am {

Channel::Events Channel::read(std::chrono::milliseconds timeout) {
    std::unique_lock lock(mu_);
    cv_.wait_for(lock, timeout, [&] { return !tokens_.empty() || finish_.has_value(); });
    Events events;
    events.tokens.swap(tokens_);
    events.finish = finish_;
    events.cached_tokens = cached_tokens_;
    return events;
}

void Channel::cancel() {
    cancelled_.store(true, std::memory_order_relaxed);
}

bool Channel::cancelled() const {
    return cancelled_.load(std::memory_order_relaxed);
}

void Channel::admitted(int cached_tokens) {
    std::lock_guard lock(mu_);
    cached_tokens_ = cached_tokens;
}

void Channel::push(int32_t token) {
    {
        std::lock_guard lock(mu_);
        if (finish_)
            fatal("Channel::push: token {} after the finish event", token);
        tokens_.push_back(token);
    }
    cv_.notify_all();
}

void Channel::finish(Finish finish) {
    {
        std::lock_guard lock(mu_);
        if (finish_)
            fatal("Channel::finish: a second finish event");
        finish_ = std::move(finish);
    }
    cv_.notify_all();
}

} // namespace am
