#include "src/master/common/lite_thread_pool.h"

#include <stdexcept>

namespace kv_cache_manager {

LiteThreadPool::LiteThreadPool(size_t max_threads, size_t max_queue_size, std::chrono::milliseconds idle_timeout)
    : max_threads_(max_threads), max_queue_size_(max_queue_size), idle_timeout_(idle_timeout) {
    if (!max_threads || !max_queue_size || idle_timeout.count() <= 0) {
        throw std::invalid_argument("LiteThreadPool limits must be positive");
    }
}

LiteThreadPool::~LiteThreadPool() { Stop(); }

bool LiteThreadPool::Enqueue(std::packaged_task<void()> task) {
    std::lock_guard lock(mutex_);
    if (stopping_ || tasks_.size() >= max_queue_size_) {
        return false;
    }
    if (workers_.size() < max_threads_ && tasks_.size() >= workers_.size() - busy_) {
        auto slot = workers_.emplace(workers_.end());
        try {
            *slot = std::thread([this, slot] { Run(slot); });
        } catch (const std::system_error &) {
            workers_.erase(slot);
            return false;
        }
    }
    tasks_.push(std::move(task));
    ready_.notify_one();
    return true;
}

void LiteThreadPool::Run(Workers::iterator self) {
    std::unique_lock lock(mutex_);
    for (;;) {
        if (!ready_.wait_for(lock, idle_timeout_, [this] { return stopping_ || !tasks_.empty(); })) {
            // A thread cannot join itself. Each retiree joins its predecessor
            // outside the lock, leaving at most one handle for Stop().
            std::thread previous = std::move(retired_);
            retired_ = std::move(*self);
            workers_.erase(self);
            lock.unlock();
            if (previous.joinable()) {
                previous.join();
            }
            return;
        }
        if (tasks_.empty()) {
            return;
        }
        ++busy_;
        {
            auto task = std::move(tasks_.front());
            tasks_.pop();
            lock.unlock();
            task();
        }
        lock.lock();
        --busy_;
    }
}

void LiteThreadPool::Stop() {
    std::call_once(stop_once_, [this] {
        Workers workers;
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
            workers.swap(workers_);
        }
        ready_.notify_all();
        for (auto &worker : workers) {
            worker.join();
        }
        if (retired_.joinable()) {
            retired_.join();
        }
    });
}

} // namespace kv_cache_manager
