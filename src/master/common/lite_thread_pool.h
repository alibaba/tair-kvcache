#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <future>
#include <list>
#include <mutex>
#include <optional>
#include <queue>
#include <thread>
#include <type_traits>
#include <utility>

namespace kv_cache_manager {

// For occasional work. Starts empty and retires every idle worker.
class LiteThreadPool {
public:
    explicit LiteThreadPool(size_t max_threads,
                            size_t max_queue_size = 1024,
                            std::chrono::milliseconds idle_timeout = std::chrono::seconds(30));
    ~LiteThreadPool();

    // Never waits for queue space. Rejected work returns nullopt.
    template <typename F>
    auto Submit(F &&fn) -> std::optional<std::future<std::invoke_result_t<std::decay_t<F> &>>> {
        std::packaged_task<std::invoke_result_t<std::decay_t<F> &>()> task(std::forward<F>(fn));
        auto result = task.get_future();
        if (!Enqueue(std::packaged_task<void()>(std::move(task)))) {
            return std::nullopt;
        }
        return result;
    }

    // Call from outside the pool. Reject new submissions, drain accepted work and join.
    void Stop();

private:
    using Workers = std::list<std::thread>;
    bool Enqueue(std::packaged_task<void()> task);
    void Run(Workers::iterator self);

    const size_t max_threads_;
    const size_t max_queue_size_;
    const std::chrono::milliseconds idle_timeout_;
    std::mutex mutex_;
    std::condition_variable ready_;
    std::queue<std::packaged_task<void()>> tasks_;
    Workers workers_;
    std::thread retired_;
    size_t busy_ = 0;
    bool stopping_ = false;
    std::once_flag stop_once_;
};

} // namespace kv_cache_manager
