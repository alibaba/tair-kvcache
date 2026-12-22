#include "src/master/config/redis_idle_reclaim.h"

#include <chrono>
#include <system_error>

#include "src/master/common/error_code.h"
#include "src/master/common/logger.h"
#include "src/master/common/string_util.h"
#include "src/master/config/coordination_redis_backend.h"

namespace kv_cache_manager {

RedisIdleReclaim::RedisIdleReclaim(std::shared_ptr<CoordinationRedisBackend> backend,
                                   const std::string &lock,
                                   const std::string &owner)
    : backend_(std::move(backend)), owner_(owner) {
    const auto epoch = backend_->GetRedisEpochKey(lock);
    keys_ = {backend_->GetRedisLockKey(lock), epoch, epoch + ":idle_writers"};
}

RedisIdleReclaim::~RedisIdleReclaim() {
    if (release_thread_.joinable()) {
        {
            std::lock_guard lock(release_mutex_);
            stopping_ = true;
        }
        release_cv_.notify_one();
        release_thread_.join();
    }
}

bool RedisIdleReclaim::Execute(const std::string &operation) const {
    // Expiry of an old leader's lease does not imply that its block writes drained.
    static const std::string script = R"(
        if redis.call('GET', KEYS[1]) ~= ARGV[1] or redis.call('GET', KEYS[2]) ~= ARGV[2] then
            return 'stale'
        end
        local writers, epoch, writer = KEYS[3], ARGV[2], ARGV[3]
        local current = redis.call('HGET', writers, epoch)
        if ARGV[4] == 'begin' then
            if current and current ~= writer then return 'stale' end
            redis.call('HSET', writers, epoch, writer)
        elseif current ~= writer or redis.call('HLEN', writers) ~= 1 then
            return 'draining'
        end
        return 'ok'
    )";
    auto client = backend_->AcquireClient();
    std::string result;
    return client && client->Eval(script, keys_, {owner_, epoch_, writer_, operation}, result) == EC_OK &&
           result == "ok";
}

bool RedisIdleReclaim::Begin(uint64_t epoch) {
    epoch_ = std::to_string(epoch);
    writer_ = epoch_ + ":" + StringUtil::GenerateRandomString(24);
    return epoch && Execute("begin");
}

bool RedisIdleReclaim::CanReclaim() const { return Execute("check"); }

bool RedisIdleReclaim::ReleaseWriter(const Writer &writer) {
    auto client = backend_->AcquireClient();
    std::string result;
    static const std::string script = R"(
        if redis.call('HGET', KEYS[1], ARGV[1]) == ARGV[2] then
            redis.call('HDEL', KEYS[1], ARGV[1])
        end
        return 'ok'
    )";
    return client && client->Eval(script, {keys_.back()}, {writer.first, writer.second}, result) == EC_OK &&
           result == "ok";
}

bool RedisIdleReclaim::End() {
    if (ReleaseWriter({epoch_, writer_})) {
        return true;
    }
    // A follower may never become leader again. Retry independently of promotion.
    std::unique_lock lock(release_mutex_);
    releases_.emplace_back(epoch_, writer_);
    if (releases_.size() == 1 || !release_thread_.joinable()) {
        lock.unlock();
        if (release_thread_.joinable()) {
            release_thread_.join();
        }
        try {
            release_thread_ = std::thread(&RedisIdleReclaim::RetryReleases, this);
        } catch (const std::system_error &e) {
            KVCM_LOG_WARN("cannot start idle writer release retry: %s", e.what());
        }
    }
    return false;
}

void RedisIdleReclaim::RetryReleases() {
    auto delay = std::chrono::seconds(2);
    std::unique_lock lock(release_mutex_);
    while (!releases_.empty() && !release_cv_.wait_for(lock, delay, [this] { return stopping_; })) {
        const auto writer = releases_.front();
        lock.unlock();
        const bool released = ReleaseWriter(writer);
        lock.lock();
        delay = std::chrono::seconds(released ? 2 : 10);
        if (released) {
            releases_.pop_front();
            KVCM_LOG_INFO("released drained idle writer for epoch[%s]", writer.first.c_str());
        }
    }
}

} // namespace kv_cache_manager
