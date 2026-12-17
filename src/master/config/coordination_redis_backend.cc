#include "src/master/config/coordination_redis_backend.h"

#include <charconv>
#include <chrono>
#include <memory>
#include <string>
#include <string_view>

#include "src/master/common/error_code.h"
#include "src/master/common/logger.h"
#include "src/master/common/redis_client_ext.h"
#include "src/master/common/standard_uri.h"

namespace kv_cache_manager {

namespace {
uint16_t RedisSlot(std::string_view value) {
    uint16_t crc = 0;
    for (unsigned char byte : value) {
        crc ^= static_cast<uint16_t>(byte) << 8;
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc & 0x8000) ? (crc << 1) ^ 0x1021 : crc << 1;
        }
    }
    return crc % 16384;
}
ErrorCode DecodeEpochRecord(const std::string &record, std::string &owner, uint64_t &epoch, std::string &payload) {
    owner.clear();
    epoch = 0;
    payload.clear();
    if (record == "absent") {
        return EC_NOENT;
    }
    if (record.rfind("ok\n", 0) != 0) {
        return EC_ERROR;
    }
    const auto size_end = record.find('\n', 3);
    if (size_end == std::string::npos) {
        return EC_ERROR;
    }
    size_t size = 0;
    const auto length = std::from_chars(record.data() + 3, record.data() + size_end, size);
    const auto owner_begin = size_end + 1;
    if (length.ec != std::errc{} || length.ptr != record.data() + size_end || size == 0 ||
        size > record.size() - owner_begin) {
        return EC_ERROR;
    }
    const auto epoch_begin = owner_begin + size;
    const auto epoch_end = record.find('\n', epoch_begin);
    if (epoch_end == std::string::npos) {
        return EC_ERROR;
    }
    uint64_t parsed_epoch = 0;
    const auto parsed = std::from_chars(record.data() + epoch_begin, record.data() + epoch_end, parsed_epoch);
    if (parsed.ec != std::errc{} || parsed.ptr != record.data() + epoch_end || parsed_epoch == 0) {
        return EC_ERROR;
    }
    owner.assign(record, owner_begin, size);
    epoch = parsed_epoch;
    payload.assign(record, epoch_end + 1, std::string::npos);
    return EC_OK;
}

ErrorCode DecodeReadyRecord(const std::string &record,
                            std::string &owner,
                            uint64_t &epoch,
                            std::string &payload,
                            std::string *standby_generation) {
    if (record == "absent") {
        return EC_NOENT;
    }
    const auto end = record.find('\n');
    if (end == std::string::npos || end > 128) {
        return EC_ERROR;
    }
    const auto ec = DecodeEpochRecord(record.substr(end + 1), owner, epoch, payload);
    if (ec == EC_OK && standby_generation) {
        standby_generation->assign(record, 0, end);
    }
    return ec;
}

ErrorCode EpochMutationResult(const std::string &result) {
    if (result == "ok") {
        return EC_OK;
    }
    if (result == "absent") {
        return EC_NOENT;
    }
    return result == "stale" || result == "conflict" ? EC_MISMATCH : EC_ERROR;
}
} // namespace

CoordinationRedisBackend::CoordinationRedisBackend() = default;

CoordinationRedisBackend::~CoordinationRedisBackend() = default;

std::shared_ptr<RedisClientExt> CoordinationRedisBackend::CreateRedisClient(const StandardUri &storage_uri) const {
    return std::make_shared<RedisClientExt>(storage_uri, RedisClient::ConnectionType::kCoordination);
}

ErrorCode CoordinationRedisBackend::Init(const StandardUri &standard_uri) noexcept {
    constexpr int32_t DEFAULT_CLIENT_MAX_POOL_SIZE = 4;
    constexpr int32_t DEFAULT_CLIENT_MIN_POOL_SIZE = 1;

    // 验证URI协议
    if (standard_uri.GetProtocol() != "redis") {
        KVCM_LOG_ERROR("Invalid protocol for Redis lock backend: %s", standard_uri.GetProtocol().c_str());
        return EC_BADARGS;
    }

    if (initialized_.load(std::memory_order_acquire)) {
        KVCM_LOG_WARN("Redis lock backend already initialized");
        return EC_OK;
    }

    storage_uri_ = standard_uri;

    timeout_ms_ = 1000;
    int64_t tmp_timeout_ms = 0;
    storage_uri_.GetParamAs("timeout_ms", tmp_timeout_ms);
    if (tmp_timeout_ms > 0) {
        timeout_ms_ = tmp_timeout_ms;
    }

    int32_t client_max_pool_size = DEFAULT_CLIENT_MAX_POOL_SIZE;
    int32_t client_min_pool_size = DEFAULT_CLIENT_MIN_POOL_SIZE;
    int64_t tmp_client_max_pool_size = 0;
    storage_uri_.GetParamAs("client_max_pool_size", tmp_client_max_pool_size);
    if (tmp_client_max_pool_size > 0) {
        client_max_pool_size = static_cast<int32_t>(tmp_client_max_pool_size);
    }
    int64_t tmp_client_min_pool_size = 0;
    storage_uri_.GetParamAs("client_min_pool_size", tmp_client_min_pool_size);
    if (tmp_client_min_pool_size > 0) {
        client_min_pool_size = static_cast<int32_t>(tmp_client_min_pool_size);
    }
    if (client_max_pool_size <= 0) {
        client_max_pool_size = DEFAULT_CLIENT_MAX_POOL_SIZE;
    }
    if (client_min_pool_size < 0) {
        client_min_pool_size = DEFAULT_CLIENT_MIN_POOL_SIZE;
    }
    if (client_min_pool_size > client_max_pool_size) {
        KVCM_LOG_WARN("coordination redis client_min_pool_size[%d] > client_max_pool_size[%d], clamp min to max",
                      client_min_pool_size,
                      client_max_pool_size);
        client_min_pool_size = client_max_pool_size;
    }

    auto client_pool = std::make_shared<RedisClientPool>(
        [this]() -> std::shared_ptr<RedisClientExt> {
            auto client = CreateRedisClient(storage_uri_);
            if (!client || !client->Open()) {
                return nullptr;
            }
            return client;
        },
        client_min_pool_size,
        client_max_pool_size);
    if (!client_pool->Initialize()) {
        KVCM_LOG_ERROR("Failed to initialize coordination redis client pool");
        return EC_IO_ERROR;
    }

    // 从URI参数中获取cluster_name，用于多KVCM实例共享同一Redis时的key隔离
    std::string cluster_name = standard_uri.GetParam("cluster_name");
    // TODO: 下次做带迁移方案的Redis key重构时，改成 kvcm_lock:<cluster_name>: / kvcm_kv:<cluster_name>: 格式。
    // 目前保留 kvcm_<cluster_name>_lock: / kvcm_<cluster_name>_kv:，避免升级时读写到新key空间。
    std::string base_prefix = "kvcm_";
    if (!cluster_name.empty()) {
        base_prefix += cluster_name + "_";
    } else {
        KVCM_LOG_WARN("cluster_name not set for coordination backend, keys will use global namespace. "
                      "Consider setting cluster_name to avoid conflicts in shared-Redis deployments.");
    }
    lock_key_prefix_ = base_prefix + "lock:";
    kv_key_prefix_ = base_prefix + "kv:";

    auto handle = client_pool->AcquireClient(timeout_ms_);
    if (!handle) {
        KVCM_LOG_ERROR("Failed to acquire coordination redis client for script loading");
        return EC_TIMEOUT;
    }

    std::string try_lock_sha1;
    std::string renew_lock_sha1;
    std::string unlock_sha1;

    // 初始化时加载所有Lua脚本
    ErrorCode ec = handle->LoadScript(LUA_TRY_LOCK, try_lock_sha1);
    if (ec != EC_OK) {
        KVCM_LOG_ERROR("Failed to load TryLock script: ec=%d", ec);
        return ec;
    }

    ec = handle->LoadScript(LUA_RENEW_LOCK, renew_lock_sha1);
    if (ec != EC_OK) {
        KVCM_LOG_ERROR("Failed to load RenewLock script: ec=%d", ec);
        return ec;
    }

    ec = handle->LoadScript(LUA_UNLOCK, unlock_sha1);
    if (ec != EC_OK) {
        KVCM_LOG_ERROR("Failed to load Unlock script: ec=%d", ec);
        return ec;
    }

    try_lock_sha1_ = try_lock_sha1;
    renew_lock_sha1_ = renew_lock_sha1;
    unlock_sha1_ = unlock_sha1;
    client_pool_ = client_pool;
    initialized_.store(true, std::memory_order_release);

    KVCM_LOG_INFO("Redis coordination backend initialized, cluster_name[%s], lock_prefix[%s], kv_prefix[%s], "
                  "client pool min[%d], max[%d]",
                  cluster_name.c_str(),
                  lock_key_prefix_.c_str(),
                  kv_key_prefix_.c_str(),
                  client_min_pool_size,
                  client_max_pool_size);
    return EC_OK;
}

std::string CoordinationRedisBackend::GetRedisLockKey(const std::string &lock_key) const {
    return lock_key_prefix_ + lock_key;
}

CoordinationRedisBackend::RedisClientHandle CoordinationRedisBackend::AcquireClient() {
    if (!client_pool_) {
        return RedisClientHandle(nullptr, nullptr);
    }
    return client_pool_->AcquireClient(timeout_ms_);
}

std::string CoordinationRedisBackend::GetCachedScriptSha1(const std::string &cached_sha1) const {
    std::lock_guard<std::mutex> lock(script_sha_mutex_);
    return cached_sha1;
}

void CoordinationRedisBackend::UpdateCachedScriptSha1(std::string &cached_sha1, const std::string &new_sha1) {
    std::lock_guard<std::mutex> lock(script_sha_mutex_);
    cached_sha1 = new_sha1;
}

ErrorCode
CoordinationRedisBackend::TryLock(const std::string &lock_key, const std::string &lock_value, int64_t ttl_ms) {
    if (!initialized_.load(std::memory_order_acquire)) {
        KVCM_LOG_ERROR("Redis lock backend not initialized");
        return EC_ERROR;
    }

    if (lock_key.empty() || lock_value.empty() || ttl_ms <= 0) {
        KVCM_LOG_ERROR("Invalid arguments for TryLock: key=%s, ttl_ms=%ld", lock_key.c_str(), ttl_ms);
        return EC_BADARGS;
    }

    std::string redis_key = GetRedisLockKey(lock_key);

    // 使用Lua脚本原子性地获取锁
    std::string result;
    std::vector<std::string> keys = {redis_key};
    std::vector<std::string> args = {lock_value, std::to_string(ttl_ms)};

    auto handle = AcquireClient();
    if (!handle) {
        KVCM_INTERVAL_LOG_WARN(10, "try lock fail, fail to acquire coordination redis client");
        return EC_TIMEOUT;
    }

    std::string script_sha1 = GetCachedScriptSha1(try_lock_sha1_);
    ErrorCode ec = handle->ExecuteScriptWithFallback(LUA_TRY_LOCK, keys, args, script_sha1, result);
    if (ec != EC_OK) {
        KVCM_LOG_ERROR("Failed to execute TryLock Lua script: ec=%d", ec);
        return ec;
    }
    UpdateCachedScriptSha1(try_lock_sha1_, script_sha1);

    // 解析Lua脚本结果
    if (result == "1") {
        // 成功获取锁
        return EC_OK;
    } else if (result == "0") {
        // 锁已被其他客户端持有
        return EC_EXIST;
    } else {
        // 其他错误
        KVCM_LOG_ERROR("Unexpected result from TryLock Lua script: %s", result.c_str());
        return EC_ERROR;
    }
}

ErrorCode
CoordinationRedisBackend::RenewLock(const std::string &lock_key, const std::string &lock_value, int64_t ttl_ms) {
    if (!initialized_.load(std::memory_order_acquire)) {
        KVCM_LOG_ERROR("Redis lock backend not initialized");
        return EC_ERROR;
    }

    if (lock_key.empty() || lock_value.empty() || ttl_ms <= 0) {
        KVCM_LOG_ERROR("Invalid arguments for RenewLock: key=%s, ttl_ms=%ld", lock_key.c_str(), ttl_ms);
        return EC_BADARGS;
    }

    std::string redis_key = GetRedisLockKey(lock_key);

    // 使用Lua脚本原子性地续约锁
    std::string result;
    std::vector<std::string> keys = {redis_key};
    std::vector<std::string> args = {lock_value, std::to_string(ttl_ms)};

    auto handle = AcquireClient();
    if (!handle) {
        KVCM_INTERVAL_LOG_WARN(10, "renew lock fail, fail to acquire coordination redis client");
        return EC_TIMEOUT;
    }

    std::string script_sha1 = GetCachedScriptSha1(renew_lock_sha1_);
    ErrorCode ec = handle->ExecuteScriptWithFallback(LUA_RENEW_LOCK, keys, args, script_sha1, result);
    if (ec != EC_OK) {
        KVCM_LOG_ERROR("Failed to execute RenewLock Lua script: ec=%d", ec);
        return ec;
    }
    UpdateCachedScriptSha1(renew_lock_sha1_, script_sha1);

    // 解析Lua脚本结果
    if (result == "1") {
        // 成功续约锁
        return EC_OK;
    } else if (result == "0") {
        // 锁不存在或已过期
        return EC_NOENT;
    } else if (result == "-1") {
        // 值不匹配
        return EC_MISMATCH;
    } else {
        // 其他错误
        KVCM_LOG_ERROR("Unexpected result from RenewLock Lua script: %s", result.c_str());
        return EC_ERROR;
    }
}

ErrorCode CoordinationRedisBackend::Unlock(const std::string &lock_key, const std::string &lock_value) {
    if (!initialized_.load(std::memory_order_acquire)) {
        KVCM_LOG_ERROR("Redis lock backend not initialized");
        return EC_ERROR;
    }

    if (lock_key.empty() || lock_value.empty()) {
        KVCM_LOG_ERROR("Invalid arguments for Unlock: key=%s", lock_key.c_str());
        return EC_BADARGS;
    }

    std::string redis_key = GetRedisLockKey(lock_key);

    // 使用Lua脚本原子性地释放锁
    std::string result;
    std::vector<std::string> keys = {redis_key};
    std::vector<std::string> args = {lock_value};

    auto handle = AcquireClient();
    if (!handle) {
        KVCM_INTERVAL_LOG_WARN(10, "unlock fail, fail to acquire coordination redis client");
        return EC_TIMEOUT;
    }

    std::string script_sha1 = GetCachedScriptSha1(unlock_sha1_);
    ErrorCode ec = handle->ExecuteScriptWithFallback(LUA_UNLOCK, keys, args, script_sha1, result);
    if (ec != EC_OK) {
        KVCM_LOG_ERROR("Failed to execute Unlock Lua script: ec=%d", ec);
        return ec;
    }
    UpdateCachedScriptSha1(unlock_sha1_, script_sha1);

    // 解析Lua脚本结果
    if (result == "1") {
        // 成功释放锁
        return EC_OK;
    } else if (result == "0") {
        // 锁不存在
        return EC_NOENT;
    } else if (result == "-1") {
        // 值不匹配
        return EC_MISMATCH;
    } else {
        // 其他错误
        KVCM_LOG_ERROR("Unexpected result from Unlock Lua script: %s", result.c_str());
        return EC_ERROR;
    }
}

std::string CoordinationRedisBackend::GetRedisEpochKey(const std::string &key) const {
    const auto lock_key = GetRedisLockKey(key);
    const auto open = lock_key.find('{');
    const auto close = open == std::string::npos ? std::string::npos : lock_key.find('}', open + 1);
    std::string tag = lock_key;
    if (close != std::string::npos && close > open + 1) {
        tag = lock_key.substr(open + 1, close - open - 1);
    } else if (lock_key.find('}') != std::string::npos) {
        // Empty or unmatched braces make Redis hash the entire lock key.
        // Find a printable tag for that slot instead of embedding those braces.
        const auto slot = RedisSlot(lock_key);
        uint32_t candidate = 0;
        do {
            tag = std::to_string(candidate++);
        } while (RedisSlot(tag) != slot);
    }
    return "kvcm_epoch:{" + tag + "}:" + lock_key;
}

ErrorCode CoordinationRedisBackend::UpdateEpochLease(
    const std::string &key, const std::string &owner, LeaseAction action, int64_t ttl_ms, uint64_t &epoch) {
    if (key.empty() || owner.empty() || (action != LeaseAction::Release && ttl_ms <= 0)) {
        return EC_BADARGS;
    }
    // Keep the lock value readable by existing discovery. Its epoch key has no TTL.
    static constexpr const char *script = R"(
        -- kvcm:coordination:epoch_lease
        local holder = redis.call('GET', KEYS[1])
        if holder and ARGV[1] ~= 'release' and redis.call('PTTL', KEYS[1]) <= 0 then return 'stale' end
        local epoch = redis.call('GET', KEYS[2])
        if ARGV[1] == 'acquire' then
            if holder then
                if holder ~= ARGV[2] then return 'busy' end
                if not epoch then return 'stale' end
                return epoch
            else
                if not epoch and ARGV[5] ~= '' then
                    redis.call('SET', KEYS[2], ARGV[5])
                end
                redis.call('INCR', KEYS[2])
                epoch = redis.call('GET', KEYS[2])
            end
            redis.call('SET', KEYS[1], ARGV[2], 'PX', ARGV[3])
            return epoch
        end
        if not holder then return 'absent' end
        if holder ~= ARGV[2] or epoch ~= ARGV[4] then return 'stale' end
        if ARGV[1] == 'renew' then redis.call('PEXPIRE', KEYS[1], ARGV[3])
        else redis.call('DEL', KEYS[1]) end
        return epoch
    )";
    auto handle = AcquireClient();
    if (!handle)
        return EC_TIMEOUT;
    const auto epoch_key = GetRedisEpochKey(key);
    const auto legacy_key = GetRedisKVKey(key + ".epoch");
    std::string legacy_epoch;
    if (action == LeaseAction::Acquire) {
        // Preserve counters written before the same-slot key format. All old
        // partition replicas must be stopped before upgrading the cluster.
        const auto ec = handle->Get(legacy_key, legacy_epoch);
        if (ec != EC_OK && ec != EC_NOENT)
            return ec;
        if (ec == EC_OK) {
            int64_t value = 0;
            const auto parsed = std::from_chars(legacy_epoch.data(), legacy_epoch.data() + legacy_epoch.size(), value);
            if (parsed.ec != std::errc{} || parsed.ptr != legacy_epoch.data() + legacy_epoch.size() || value < 0)
                return EC_ERROR;
        }
    }
    const char *op = action == LeaseAction::Acquire ? "acquire" : action == LeaseAction::Renew ? "renew" : "release";
    auto sha = GetCachedScriptSha1(epoch_lease_sha1_);
    std::string result;
    auto ec =
        handle->ExecuteScriptWithFallback(script,
                                          {GetRedisLockKey(key), epoch_key},
                                          {op, owner, std::to_string(ttl_ms), std::to_string(epoch), legacy_epoch},
                                          sha,
                                          result);
    if (ec != EC_OK)
        return ec;
    UpdateCachedScriptSha1(epoch_lease_sha1_, sha);
    if (result == "busy")
        return EC_EXIST;
    if (result == "absent")
        return EC_NOENT;
    if (result == "stale")
        return EC_MISMATCH;
    uint64_t value = 0;
    auto parsed = std::from_chars(result.data(), result.data() + result.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != result.data() + result.size() || !value)
        return EC_ERROR;
    epoch = value;
    return EC_OK;
}

ErrorCode
CoordinationRedisBackend::ValidateEpochLease(const std::string &key, const std::string &owner, uint64_t epoch) {
    if (key.empty() || owner.empty() || epoch == 0) {
        return EC_BADARGS;
    }
    static constexpr const char *script = R"(
        -- kvcm:coordination:validate_epoch_lease
        local holder = redis.call('GET', KEYS[1])
        if not holder then return 'absent' end
        if holder ~= ARGV[1] then return 'stale' end
        if redis.call('GET', KEYS[2]) ~= ARGV[2] then return 'stale' end
        if redis.call('PTTL', KEYS[1]) <= 0 then return 'absent' end
        return 'ok'
    )";
    auto handle = AcquireClient();
    if (!handle) {
        return EC_TIMEOUT;
    }
    auto sha = GetCachedScriptSha1(validate_epoch_lease_sha1_);
    std::string result;
    const auto ec = handle->ExecuteScriptWithFallback(
        script, {GetRedisLockKey(key), GetRedisEpochKey(key)}, {owner, std::to_string(epoch)}, sha, result);
    if (ec != EC_OK) {
        return ec;
    }
    UpdateCachedScriptSha1(validate_epoch_lease_sha1_, sha);
    if (result == "ok") {
        return EC_OK;
    }
    if (result == "absent") {
        return EC_NOENT;
    }
    return result == "stale" ? EC_MISMATCH : EC_ERROR;
}

ErrorCode CoordinationRedisBackend::PublishEpochReady(const std::string &key,
                                                      const std::string &owner,
                                                      uint64_t epoch,
                                                      const std::string &payload) {
    if (!initialized_.load() || key.empty() || owner.empty() || epoch == 0 || payload.empty()) {
        return EC_BADARGS;
    }
    static constexpr const char *script = R"(
        -- kvcm:coordination:publish_epoch_ready
        local holder = redis.call('GET', KEYS[1])
        if not holder or redis.call('PTTL', KEYS[1]) <= 0 then return 'absent' end
        if holder ~= ARGV[1] or redis.call('GET', KEYS[2]) ~= ARGV[2] then return 'stale' end
        if redis.call('HGET', KEYS[3], 'owner') == ARGV[1]
           and redis.call('HGET', KEYS[3], 'epoch') == ARGV[2] then
            if redis.call('HGET', KEYS[3], 'payload') == ARGV[3] then return 'ok' end
            return 'conflict'
        end
        redis.call('HDEL', KEYS[3], 'standby')
        redis.call('HSET', KEYS[3], 'owner', ARGV[1], 'epoch', ARGV[2], 'payload', ARGV[3])
        return 'ok'
    )";
    auto handle = AcquireClient();
    if (!handle) {
        return EC_TIMEOUT;
    }
    auto sha = GetCachedScriptSha1(publish_epoch_ready_sha1_);
    std::string result;
    const auto epoch_key = GetRedisEpochKey(key);
    const auto ec = handle->ExecuteScriptWithFallback(script,
                                                      {GetRedisLockKey(key), epoch_key, epoch_key + ".ready"},
                                                      {owner, std::to_string(epoch), payload},
                                                      sha,
                                                      result);
    if (ec != EC_OK) {
        return ec;
    }
    UpdateCachedScriptSha1(publish_epoch_ready_sha1_, sha);
    return EpochMutationResult(result);
}

ErrorCode CoordinationRedisBackend::SelectEpochStandby(const std::string &key,
                                                       const std::string &owner,
                                                       uint64_t epoch,
                                                       const std::string &generation) {
    if (!initialized_.load() || key.empty() || owner.empty() || epoch == 0 || generation.empty() ||
        generation.size() > 128 || generation.find('\n') != std::string::npos) {
        return EC_BADARGS;
    }
    static constexpr const char *script = R"(
        -- kvcm:coordination:select_epoch_standby
        if redis.call('PTTL', KEYS[1]) <= 0 then return 'absent' end
        if redis.call('GET', KEYS[1]) ~= ARGV[1] or redis.call('GET', KEYS[2]) ~= ARGV[2]
           or redis.call('HGET', KEYS[3], 'owner') ~= ARGV[1]
           or redis.call('HGET', KEYS[3], 'epoch') ~= ARGV[2] then return 'stale' end
        redis.call('HSET', KEYS[3], 'standby', ARGV[3])
        return 'ok'
    )";
    auto handle = AcquireClient();
    if (!handle) {
        return EC_TIMEOUT;
    }
    const auto epoch_key = GetRedisEpochKey(key);
    auto sha = GetCachedScriptSha1(select_epoch_standby_sha1_);
    std::string result;
    const auto ec = handle->ExecuteScriptWithFallback(script,
                                                      {GetRedisLockKey(key), epoch_key, epoch_key + ".ready"},
                                                      {owner, std::to_string(epoch), generation},
                                                      sha,
                                                      result);
    if (ec != EC_OK) {
        return ec;
    }
    UpdateCachedScriptSha1(select_epoch_standby_sha1_, sha);
    return EpochMutationResult(result);
}

ErrorCode CoordinationRedisBackend::GetEpochReady(const std::string &key,
                                                  std::string &owner,
                                                  uint64_t &epoch,
                                                  std::string &payload,
                                                  int64_t *remaining_ttl_ms,
                                                  std::string *standby_generation) {
    if (standby_generation) {
        standby_generation->clear();
    }
    owner.clear();
    epoch = 0;
    payload.clear();
    if (remaining_ttl_ms) {
        *remaining_ttl_ms = 0;
    }
    if (!initialized_.load() || key.empty()) {
        return EC_BADARGS;
    }
    static constexpr const char *script = R"(
        -- kvcm:coordination:get_epoch_ready
        local holder = redis.call('GET', KEYS[1])
        local epoch = redis.call('GET', KEYS[2])
        local ttl = redis.call('PTTL', KEYS[1])
        if not holder or not epoch or ttl <= 0 then return 'absent' end
        if redis.call('HGET', KEYS[3], 'owner') ~= holder
           or redis.call('HGET', KEYS[3], 'epoch') ~= epoch then return 'absent' end
        local payload = redis.call('HGET', KEYS[3], 'payload')
        if not payload then return 'absent' end
        local standby = redis.call('HGET', KEYS[3], 'standby') or ''
        return ttl .. '\n' .. standby .. '\n' .. 'ok\n' .. string.len(holder) .. '\n' .. holder .. epoch .. '\n' .. payload
    )";
    auto handle = AcquireClient();
    if (!handle) {
        return EC_TIMEOUT;
    }
    auto sha = GetCachedScriptSha1(get_epoch_ready_sha1_);
    const auto epoch_key = GetRedisEpochKey(key);
    std::string result;
    const auto ec = handle->ExecuteScriptWithFallback(
        script, {GetRedisLockKey(key), epoch_key, epoch_key + ".ready"}, {}, sha, result);
    if (ec != EC_OK) {
        return ec;
    }
    UpdateCachedScriptSha1(get_epoch_ready_sha1_, sha);
    if (result == "absent") {
        return EC_NOENT;
    }
    const auto end = result.find('\n');
    if (end == std::string::npos) {
        return EC_ERROR;
    }
    int64_t ttl = 0;
    const auto parsed = std::from_chars(result.data(), result.data() + end, ttl);
    if (parsed.ec != std::errc{} || parsed.ptr != result.data() + end || ttl <= 0) {
        return EC_ERROR;
    }
    const auto decoded = DecodeReadyRecord(result.substr(end + 1), owner, epoch, payload, standby_generation);
    if (decoded == EC_OK && remaining_ttl_ms) {
        *remaining_ttl_ms = ttl;
    }
    return decoded;
}

ErrorCode CoordinationRedisBackend::GetLastEpochReady(const std::string &key,
                                                      std::string &owner,
                                                      uint64_t &epoch,
                                                      std::string &payload,
                                                      std::string *standby_generation) {
    if (standby_generation) {
        standby_generation->clear();
    }
    owner.clear();
    epoch = 0;
    payload.clear();
    if (!initialized_.load() || key.empty()) {
        return EC_BADARGS;
    }
    static constexpr const char *script = R"(
        -- kvcm:coordination:get_last_epoch_ready
        local owner = redis.call('HGET', KEYS[1], 'owner')
        local epoch = redis.call('HGET', KEYS[1], 'epoch')
        local payload = redis.call('HGET', KEYS[1], 'payload')
        if not owner or not epoch or not payload then return 'absent' end
        local standby = redis.call('HGET', KEYS[1], 'standby') or ''
        return standby .. '\n' .. 'ok\n' .. string.len(owner) .. '\n' .. owner .. epoch .. '\n' .. payload
    )";
    auto handle = AcquireClient();
    if (!handle) {
        return EC_TIMEOUT;
    }
    auto sha = GetCachedScriptSha1(get_last_epoch_ready_sha1_);
    std::string result;
    const auto ec = handle->ExecuteScriptWithFallback(script, {GetRedisEpochKey(key) + ".ready"}, {}, sha, result);
    if (ec != EC_OK) {
        return ec;
    }
    UpdateCachedScriptSha1(get_last_epoch_ready_sha1_, sha);
    return DecodeReadyRecord(result, owner, epoch, payload, standby_generation);
}

ErrorCode CoordinationRedisBackend::ClaimEpochBootstrap(const std::string &key,
                                                        const std::string &owner,
                                                        uint64_t epoch,
                                                        const std::string &baseline) {
    if (!initialized_.load() || key.empty() || owner.empty() || epoch == 0 || baseline.empty()) {
        return EC_BADARGS;
    }
    static constexpr const char *script = R"(
        -- kvcm:coordination:claim_epoch_bootstrap
        local holder = redis.call('GET', KEYS[1])
        if not holder or redis.call('PTTL', KEYS[1]) <= 0 then return 'absent' end
        if holder ~= ARGV[1] or redis.call('GET', KEYS[2]) ~= ARGV[2] then return 'stale' end
        local baseline = redis.call('GET', KEYS[4])
        if baseline and baseline ~= ARGV[3] then return 'conflict' end
        local previous = redis.call('HGET', KEYS[3], 'owner')
        if previous then
            if previous ~= ARGV[1] or redis.call('HGET', KEYS[3], 'epoch') ~= ARGV[2] then return 'conflict' end
        elseif baseline or redis.call('EXISTS', KEYS[5]) == 1 then
            return 'conflict'
        end
        redis.call('SET', KEYS[4], ARGV[3])
        redis.call('HSET', KEYS[3], 'owner', ARGV[1], 'epoch', ARGV[2])
        return 'ok'
    )";
    auto handle = AcquireClient();
    if (!handle) {
        return EC_TIMEOUT;
    }
    auto sha = GetCachedScriptSha1(claim_epoch_bootstrap_sha1_);
    const auto epoch_key = GetRedisEpochKey(key);
    std::string result;
    const auto ec = handle->ExecuteScriptWithFallback(script,
                                                      {GetRedisLockKey(key),
                                                       epoch_key,
                                                       epoch_key + ".bootstrap/" + baseline,
                                                       epoch_key + ".bootstrap",
                                                       epoch_key + ".ready"},
                                                      {owner, std::to_string(epoch), baseline},
                                                      sha,
                                                      result);
    if (ec != EC_OK) {
        return ec;
    }
    UpdateCachedScriptSha1(claim_epoch_bootstrap_sha1_, sha);
    return EpochMutationResult(result);
}

ErrorCode CoordinationRedisBackend::GetEpochBootstrap(const std::string &key,
                                                      const std::string &baseline,
                                                      std::string &owner,
                                                      uint64_t &epoch) {
    owner.clear();
    epoch = 0;
    if (!initialized_.load() || key.empty() || baseline.empty()) {
        return EC_BADARGS;
    }
    static constexpr const char *script = R"(
        -- kvcm:coordination:get_epoch_bootstrap
        local baseline = redis.call('GET', KEYS[2])
        if baseline and baseline ~= ARGV[1] then return 'conflict' end
        local owner = redis.call('HGET', KEYS[1], 'owner')
        local epoch = redis.call('HGET', KEYS[1], 'epoch')
        if not owner or not epoch then
            if baseline or owner or epoch or redis.call('EXISTS', KEYS[3]) == 1 then return 'conflict' end
            return 'absent'
        end
        return 'ok\n' .. string.len(owner) .. '\n' .. owner .. epoch .. '\n'
    )";
    auto handle = AcquireClient();
    if (!handle) {
        return EC_TIMEOUT;
    }
    auto sha = GetCachedScriptSha1(get_epoch_bootstrap_sha1_);
    std::string result;
    const auto epoch_key = GetRedisEpochKey(key);
    const auto ec = handle->ExecuteScriptWithFallback(
        script,
        {epoch_key + ".bootstrap/" + baseline, epoch_key + ".bootstrap", epoch_key + ".ready"},
        {baseline},
        sha,
        result);
    if (ec != EC_OK) {
        return ec;
    }
    UpdateCachedScriptSha1(get_epoch_bootstrap_sha1_, sha);
    if (result == "conflict") {
        return EC_MISMATCH;
    }
    std::string ignored;
    return DecodeEpochRecord(result, owner, epoch, ignored);
}

ErrorCode CoordinationRedisBackend::GetLockHolder(const std::string &lock_key,
                                                  std::string &out_current_value,
                                                  int64_t &out_expire_time_ms) {
    if (!initialized_.load(std::memory_order_acquire)) {
        KVCM_LOG_ERROR("Redis lock backend not initialized");
        return EC_ERROR;
    }

    if (lock_key.empty()) {
        KVCM_LOG_ERROR("Invalid arguments for GetLockHolder: key is empty");
        return EC_BADARGS;
    }

    std::string redis_key = GetRedisLockKey(lock_key);

    auto handle = AcquireClient();
    if (!handle) {
        KVCM_INTERVAL_LOG_WARN(10, "get lock holder fail, fail to acquire coordination redis client");
        return EC_TIMEOUT;
    }

    // 获取当前锁的值
    ErrorCode ec = handle->Get(redis_key, out_current_value);
    if (ec == EC_NOENT) {
        // 锁不存在
        out_current_value.clear();
        out_expire_time_ms = 0;
        return EC_NOENT;
    } else if (ec != EC_OK) {
        KVCM_LOG_ERROR("Failed to get lock value: ec=%d", ec);
        return ec;
    }

    // 获取锁的剩余过期时间
    int64_t remaining_ttl_ms = 0;
    ec = handle->Pttl(redis_key, remaining_ttl_ms);
    if (ec != EC_OK) {
        KVCM_LOG_ERROR("Failed to get lock TTL: ec=%d", ec);
        return ec;
    }

    // 如果锁已过期，返回不存在
    if (remaining_ttl_ms <= 0) {
        out_current_value.clear();
        out_expire_time_ms = 0;
        return EC_NOENT;
    }

    // 将剩余 TTL 转换为 system_clock 绝对时间戳
    out_expire_time_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch())
            .count() +
        remaining_ttl_ms;

    return EC_OK;
}

std::string CoordinationRedisBackend::GetRedisKVKey(const std::string &key) const { return kv_key_prefix_ + key; }

ErrorCode CoordinationRedisBackend::CreateValue(const std::string &key, const std::string &value) {
    if (!initialized_.load() || key.empty()) {
        return EC_BADARGS;
    }
    auto handle = AcquireClient();
    if (!handle) {
        return EC_TIMEOUT;
    }
    std::string created;
    auto ec = handle->Eval("-- kvcm:coordination:create_value\nreturn redis.call('SETNX', KEYS[1], ARGV[1])",
                           {GetRedisKVKey(key)},
                           {value},
                           created);
    if (ec != EC_OK) {
        return ec;
    }
    if (created == "0") {
        return EC_EXIST;
    }
    return created == "1" ? EC_OK : EC_ERROR;
}

ErrorCode CoordinationRedisBackend::SetValue(const std::string &key, const std::string &value) {
    if (!initialized_.load(std::memory_order_acquire)) {
        KVCM_LOG_ERROR("Redis coordination backend not initialized");
        return EC_ERROR;
    }
    if (key.empty()) {
        KVCM_LOG_ERROR("Invalid arguments for SetValue: key is empty");
        return EC_BADARGS;
    }

    std::string redis_key = GetRedisKVKey(key);
    auto handle = AcquireClient();
    if (!handle) {
        KVCM_INTERVAL_LOG_WARN(10, "set value fail, fail to acquire coordination redis client");
        return EC_TIMEOUT;
    }

    ErrorCode ec = handle->Set(redis_key, value);
    if (ec != EC_OK) {
        KVCM_LOG_ERROR("Failed to set value for key %s: ec=%d", key.c_str(), ec);
        return ec;
    }
    return EC_OK;
}

ErrorCode CoordinationRedisBackend::GetValue(const std::string &key, std::string &out_value) {
    if (!initialized_.load(std::memory_order_acquire)) {
        KVCM_LOG_ERROR("Redis coordination backend not initialized");
        return EC_ERROR;
    }
    if (key.empty()) {
        KVCM_LOG_ERROR("Invalid arguments for GetValue: key is empty");
        return EC_BADARGS;
    }

    std::string redis_key = GetRedisKVKey(key);
    auto handle = AcquireClient();
    if (!handle) {
        KVCM_INTERVAL_LOG_WARN(10, "get value fail, fail to acquire coordination redis client");
        return EC_TIMEOUT;
    }

    ErrorCode ec = handle->Get(redis_key, out_value);
    if (ec == EC_NOENT) {
        return EC_NOENT;
    }
    if (ec != EC_OK) {
        KVCM_LOG_ERROR("Failed to get value for key %s: ec=%d", key.c_str(), ec);
        return ec;
    }
    return EC_OK;
}

} // namespace kv_cache_manager
