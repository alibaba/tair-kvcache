#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>

namespace kv_cache_manager {

// Opt in to a deadline for synchronous storage calls on this thread.
class ScopedIoDeadline {
public:
    ScopedIoDeadline(std::chrono::milliseconds budget, const std::atomic<bool> &running)
        : deadline_(Clock::now() + budget), running_(running), previous_(current_) {
        current_ = this;
    }
    ~ScopedIoDeadline() { current_ = previous_; }

    ScopedIoDeadline(const ScopedIoDeadline &) = delete;
    ScopedIoDeadline &operator=(const ScopedIoDeadline &) = delete;

    static bool Active() { return current_ != nullptr; }
    static bool Expired() { return LimitMillis(1) == 0; }

    static int64_t LimitMillis(int64_t timeout_ms) {
        if (!current_) {
            return timeout_ms;
        }
        if (!current_->running_.load()) {
            return 0;
        }
        const auto remaining = std::chrono::ceil<std::chrono::milliseconds>(current_->deadline_ - Clock::now());
        return std::max<int64_t>(0, std::min<int64_t>(timeout_ms, remaining.count()));
    }

private:
    using Clock = std::chrono::steady_clock;
    Clock::time_point deadline_;
    const std::atomic<bool> &running_;
    const ScopedIoDeadline *previous_;
    inline static thread_local const ScopedIoDeadline *current_ = nullptr;
};

} // namespace kv_cache_manager
