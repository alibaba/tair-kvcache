#pragma once

#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "src/master/common/error_code.h"

namespace kv_cache_manager {

class CoordinationRedisBackend;

// Only RecordDiscovery runs on request workers. The other operations belong
// to the promotion, idle worker and demotion phases, in that order.
class RedisIdleReclaim {
public:
    RedisIdleReclaim(std::shared_ptr<CoordinationRedisBackend> backend,
                     const std::string &lock,
                     const std::string &owner);
    ~RedisIdleReclaim();
    ErrorCode RecordDiscovery(const std::string &id) const;
    bool Begin(uint64_t epoch);
    bool End();
    bool Refresh(const std::unordered_set<std::string> &ids, std::vector<std::string> &changed);
    bool Claim(const std::string &id);
    void ReleaseClaim(const std::string &id);

private:
    using Writer = std::pair<std::string, std::string>;
    bool ReleaseWriter(const Writer &writer);
    void RetryReleases();
    bool Execute(std::vector<std::string> args, std::string &result);
    std::shared_ptr<CoordinationRedisBackend> backend_;
    std::vector<std::string> keys_;
    std::string owner_;
    std::string epoch_;
    std::string writer_;
    std::string session_;
    std::unordered_map<std::string, std::string> observed_;

    // Only locally drained writers enter this queue. A new promotion may
    // replace epoch_ and writer_ while the old tokens are still being retried.
    std::mutex release_mutex_;
    std::condition_variable release_cv_;
    std::deque<Writer> releases_;
    std::thread release_thread_;
    bool stopping_ = false;
};

} // namespace kv_cache_manager
