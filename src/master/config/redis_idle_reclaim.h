#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace kv_cache_manager {

class CoordinationRedisBackend;

// Promotion registers a writer. Only the idle worker checks it. Demotion
// releases it after local writes drain, possibly retrying in the background.
class RedisIdleReclaim {
public:
    RedisIdleReclaim(std::shared_ptr<CoordinationRedisBackend> backend,
                     const std::string &lock,
                     const std::string &owner);
    ~RedisIdleReclaim();
    bool Begin(uint64_t epoch);
    bool CanReclaim() const;
    bool End();

private:
    using Writer = std::pair<std::string, std::string>;
    bool ReleaseWriter(const Writer &writer);
    void RetryReleases();
    bool Execute(const std::string &operation) const;
    std::shared_ptr<CoordinationRedisBackend> backend_;
    std::vector<std::string> keys_;
    std::string owner_;
    std::string epoch_;
    std::string writer_;

    // Only locally drained writers enter this queue. A new promotion may
    // replace epoch_ and writer_ while the old tokens are still being retried.
    std::mutex release_mutex_;
    std::condition_variable release_cv_;
    std::deque<Writer> releases_;
    std::thread release_thread_;
    bool stopping_ = false;
};

} // namespace kv_cache_manager
