#pragma once

#include <autil/LockFreeThreadPool.h>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>

namespace kv_cache_manager {

class LockFreeThreadPool {
public:
    LockFreeThreadPool(size_t thread_num,
                       size_t queue_size,
                       const std::string &thread_name,
                       bool stop_if_has_exception = false);
    ~LockFreeThreadPool();

    bool start(const std::string &name = "");
    void stop();
    void waitFinish();
    bool isFull() const;

    template <typename Function>
    auto async(Function &&function) {
        return pool_->async(std::forward<Function>(function));
    }

    template <typename Function>
    auto TryAsync(Function &&function) -> std::optional<std::future<std::invoke_result_t<Function>>> {
        auto task = std::make_shared<std::packaged_task<std::invoke_result_t<Function>()>>(
            std::forward<Function>(function));
        auto future = task->get_future();
        if (pool_->pushTask([task = std::move(task)] { (*task)(); }, false) != autil::ThreadPool::ERROR_NONE) {
            return std::nullopt;
        }
        return future;
    }

private:
    std::unique_ptr<autil::LockFreeThreadPool> pool_;
};

} // namespace kv_cache_manager
