#include "src/master/config/redis_idle_reclaim.h"

#include <chrono>
#include <system_error>

#include "src/master/common/jsonizable.h"
#include "src/master/common/logger.h"
#include "src/master/common/string_util.h"
#include "src/master/config/coordination_redis_backend.h"

namespace kv_cache_manager {

RedisIdleReclaim::RedisIdleReclaim(std::shared_ptr<CoordinationRedisBackend> backend,
                                   const std::string &lock,
                                   const std::string &owner)
    : backend_(std::move(backend)), owner_(owner) {
    const auto epoch = backend_->GetRedisEpochKey(lock);
    keys_ = {backend_->GetRedisLockKey(lock), epoch, epoch + ":idle_activity", epoch + ":idle_writers"};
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

ErrorCode RedisIdleReclaim::RecordDiscovery(const std::string &id) const {
    auto client = backend_->AcquireClient();
    if (!client) {
        return EC_TIMEOUT;
    }
    static const std::string script = R"(
        local seq = redis.call('HGET', KEYS[1], ARGV[1])
        if seq == 'closing' then return 'retry' end
        if seq then redis.call('HINCRBY', KEYS[1], ARGV[1], 1) end
        return 'ok'
    )";
    std::string result;
    const auto ec = client->Eval(script, {keys_[2]}, {"i:" + id}, result);
    return ec == EC_OK && result != "ok" ? EC_MISMATCH : ec;
}

bool RedisIdleReclaim::Execute(std::vector<std::string> args, std::string &result) {
    // An old leader can still be draining asynchronous block writes. Never
    // infer completion from lease expiry. Release only our own writer below.
    static const std::string script = R"(
        if redis.call('GET', KEYS[1]) ~= ARGV[1] or redis.call('GET', KEYS[2]) ~= ARGV[2] then
            return 'stale'
        end
        local activity, writers = KEYS[3], KEYS[4]
        local writer, op = ARGV[3], ARGV[4]
        if op == 'begin' then
            local previous = redis.call('HGET', writers, ARGV[2])
            if previous and previous ~= writer then return 'stale' end
            redis.call('HSET', writers, ARGV[2], writer)
            redis.call('DEL', activity)
            return 'ok'
        end
        if redis.call('HLEN', writers) ~= 1 or redis.call('HGET', writers, ARGV[2]) ~= writer then
            return 'draining'
        end
        redis.replicate_commands()
        local run = string.match(redis.call('INFO', 'server'), 'run_id:(%w+)')
        if not run then return 'unknown' end
        local session = ARGV[5] .. ':' .. run
        if op == 'reset' then
            redis.call('DEL', activity)
            redis.call('HSET', activity, '__session__', session)
        elseif redis.call('HGET', activity, '__session__') ~= session then
            return 'changed'
        end
        if op == 'claim' then
            if redis.call('HGET', activity, ARGV[6]) ~= ARGV[7] then return 'changed' end
            redis.call('HSET', activity, ARGV[6], 'closing')
            return 'ok'
        elseif op == 'release' then
            if redis.call('HGET', activity, ARGV[6]) ~= 'closing' then return 'changed' end
            redis.call('HDEL', activity, ARGV[6])
            return 'ok'
        end
        for n = 6, #ARGV, 2 do
            if ARGV[n] == '+' then redis.call('HSETNX', activity, ARGV[n+1], '0')
            else redis.call('HDEL', activity, ARGV[n+1]) end
        end
        return cjson.encode(redis.call('HGETALL', activity))
    )";
    auto client = backend_->AcquireClient();
    if (!client) {
        return false;
    }
    args.insert(args.begin(), {owner_, epoch_, writer_});
    return client->Eval(script, keys_, args, result) == EC_OK;
}

bool RedisIdleReclaim::Begin(uint64_t epoch) {
    epoch_ = std::to_string(epoch);
    writer_ = epoch_ + ":" + StringUtil::GenerateRandomString(24);
    session_.clear();
    observed_.clear();
    std::string result;
    return epoch && Execute({"begin"}, result) && result == "ok";
}

bool RedisIdleReclaim::ReleaseWriter(const Writer &writer) {
    auto client = backend_->AcquireClient();
    std::string result;
    static const std::string script = R"(
        if redis.call('HGET', KEYS[1], ARGV[1]) == ARGV[2] then
            redis.call('HDEL', KEYS[1], ARGV[1])
        end
        return 'ok'
    )";
    return client && client->Eval(script, {keys_[3]}, {writer.first, writer.second}, result) == EC_OK && result == "ok";
}

bool RedisIdleReclaim::End() {
    if (ReleaseWriter({epoch_, writer_})) {
        return true;
    }
    // A follower may never receive a discovery or become leader again.
    // Start one retry worker on demand. An empty queue means it has exited.
    std::unique_lock lock(release_mutex_);
    releases_.emplace_back(epoch_, writer_);
    if (releases_.size() == 1 || !release_thread_.joinable()) {
        lock.unlock();
        if (release_thread_.joinable()) {
            release_thread_.join();
        }
        try {
            release_thread_ = std::thread(&RedisIdleReclaim::RetryReleases, this);
        } catch (const std::system_error &e) { KVCM_LOG_WARN("cannot start idle writer release retry: %s", e.what()); }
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

bool RedisIdleReclaim::Refresh(const std::unordered_set<std::string> &ids, std::vector<std::string> &changed) {
    changed.clear();
    if (ids.empty() && observed_.empty() && session_.empty()) {
        return true;
    }
    const bool reset = session_.empty();
    if (reset) {
        session_ = writer_ + ":" + StringUtil::GenerateRandomString(12);
        observed_.clear();
    }
    std::vector<std::string> args{reset ? "reset" : "read", session_};
    for (const auto &id : ids) {
        if (!observed_.count(id)) {
            args.insert(args.end(), {"+", "i:" + id});
        }
    }
    for (const auto &[id, seq] : observed_) {
        if (!ids.count(id)) {
            args.insert(args.end(), {"-", "i:" + id});
        }
    }
    std::string result;
    std::vector<std::string> fields;
    if (!Execute(args, result) || result.empty() || result.front() != '[' ||
        !Jsonizable::FromJsonString(result, fields) || fields.size() != 2 * (ids.size() + 1)) {
        session_.clear();
        return false;
    }
    for (size_t i = 0; i < fields.size(); i += 2) {
        if (fields[i] == "__session__") {
            continue;
        }
        if (fields[i].compare(0, 2, "i:") != 0) {
            session_.clear();
            return false;
        }
        auto id = fields[i].substr(2);
        if (!ids.count(id) || fields[i + 1] == "closing") {
            session_.clear();
            return false;
        }
        auto &previous = observed_[id];
        if (previous != fields[i + 1]) {
            changed.push_back(id);
            previous = fields[i + 1];
        }
    }
    for (size_t i = 2; i < args.size(); i += 2) {
        if (args[i] == "-") {
            observed_.erase(args[i + 1].substr(2));
        }
    }
    if (ids.empty()) {
        session_.clear();
        observed_.clear();
    }
    return true;
}

bool RedisIdleReclaim::Claim(const std::string &id) {
    const auto it = observed_.find(id);
    std::string result;
    const bool ok = it != observed_.end() && !session_.empty() &&
                    Execute({"claim", session_, "i:" + id, it->second}, result) && result == "ok";
    if (!ok && result != "changed") {
        session_.clear();
    }
    return ok;
}

void RedisIdleReclaim::ReleaseClaim(const std::string &id) {
    std::string result;
    if (!Execute({"release", session_, "i:" + id}, result) || result != "ok") {
        session_.clear();
        return;
    }
    // A rollback or fast re-registration must start a fresh window for this ID only.
    observed_.erase(id);
}

} // namespace kv_cache_manager
