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

bool ValidReplicaField(std::string_view value, size_t max_size = 512, bool optional = false) {
    return (optional || !value.empty()) && value.size() <= max_size &&
           value.find_first_of("\n\r\t") == std::string_view::npos && value.find('\0') == std::string_view::npos;
}

bool ValidReplicaMember(const CoordinationBackend::ReplicaMember &member) {
    return member.owner.empty() == member.copy_id.empty() && ValidReplicaField(member.owner, 512, true) &&
           ValidReplicaField(member.copy_id, 512, true) && ValidReplicaField(member.revision, 128);
}

std::string EncodeReplicaMember(const CoordinationBackend::ReplicaMember &member) {
    return member.owner + '\t' + member.copy_id + '\t' + member.revision;
}

bool DecodeReplicaMember(std::string_view line, CoordinationBackend::ReplicaMember &member) {
    if (line.empty()) {
        return true;
    }
    const auto first = line.find('\t');
    const auto second = first == std::string_view::npos ? first : line.find('\t', first + 1);
    if (second == std::string_view::npos) {
        return false;
    }
    member.owner = line.substr(0, first);
    member.copy_id = line.substr(first + 1, second - first - 1);
    member.revision = line.substr(second + 1);
    return ValidReplicaMember(member);
}

template <typename Number> bool ParseReplicaNumber(std::string_view value, Number &number) {
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), number);
    return parsed.ec == std::errc{} && parsed.ptr == value.data() + value.size();
}

ErrorCode DecodeReplicaReady(const std::string &encoded, CoordinationBackend::ReplicaReady &output) {
    if (encoded == "absent") {
        return EC_NOENT;
    }
    std::string_view rest(encoded);
    const auto next = [&](std::string_view &field) {
        const auto end = rest.find('\n');
        if (end == std::string_view::npos) {
            return false;
        }
        field = rest.substr(0, end);
        rest.remove_prefix(end + 1);
        return true;
    };
    CoordinationBackend::ReplicaReady ready;
    std::string_view ttl, topology, version, id, slot, barrier, timeout, primary_slot;
    if (!next(ttl) || !ParseReplicaNumber(ttl, ready.remaining_ttl_ms) || ready.remaining_ttl_ms < 0 ||
        !next(topology) || !ValidReplicaField(topology, 1024) || !next(version) ||
        !ParseReplicaNumber(version, ready.handoff_version) || !next(id) || !next(slot) || !next(barrier) ||
        !next(timeout) || !next(primary_slot) || !ParseReplicaNumber(primary_slot, ready.primary_slot) ||
        ready.primary_slot >= CoordinationBackend::kReplicaSlotCount) {
        return EC_ERROR;
    }
    ready.topology = topology;
    if (!id.empty()) {
        uint32_t target = 0, timeout_ms = 0;
        if (!ParseReplicaNumber(slot, target) || target >= CoordinationBackend::kReplicaSlotCount ||
            !ParseReplicaNumber(timeout, timeout_ms) || timeout_ms == 0 ||
            !ValidReplicaField(id, 128) || !ValidReplicaField(barrier, CoordinationBackend::kMaxReplicaBarrierBytes)) {
            return EC_ERROR;
        }
        ready.handoff = CoordinationBackend::ReplicaHandoff{target, std::string(id), std::string(barrier), timeout_ms};
    } else if (!slot.empty() || !barrier.empty()) {
        return EC_ERROR;
    }
    for (auto &member : ready.members) {
        std::string_view field;
        if (!next(field) || !DecodeReplicaMember(field, member)) {
            return EC_ERROR;
        }
    }
    if (ready.handoff && ready.members[ready.handoff->slot].owner.empty()) {
        return EC_ERROR;
    }
    constexpr std::string_view fallback_marker = "fallback\n";
    if (rest.substr(0, fallback_marker.size()) == fallback_marker) {
        rest.remove_prefix(fallback_marker.size());
        auto &fallback = ready.fallback.emplace();
        std::string_view owner, epoch, history, positions;
        if (ready.handoff || !next(owner) || !ValidReplicaField(owner) || !next(epoch) ||
            !ParseReplicaNumber(epoch, fallback.epoch) || fallback.epoch == 0 || !next(history) ||
            !ValidReplicaField(history) || !next(positions) ||
            !ValidReplicaField(positions, CoordinationBackend::kMaxReplicaBarrierBytes)) {
            return EC_ERROR;
        }
        fallback.owner = owner;
        fallback.history = history;
        fallback.barrier = positions;
        bool eligible = false;
        for (size_t i = 0; i < fallback.members.size(); ++i) {
            std::string_view field;
            auto &member = fallback.members[i];
            if (!ready.members[i].owner.empty() || !next(field) || !DecodeReplicaMember(field, member) ||
                (!field.empty() && (i == ready.primary_slot || member.owner.empty() || member.owner == owner))) {
                return EC_ERROR;
            }
            eligible |= !field.empty();
        }
        if (!eligible) {
            return EC_ERROR;
        }
    }
    const auto ec = DecodeEpochRecord(std::string(rest), ready.owner, ready.epoch, ready.payload);
    if (ec == EC_OK) {
        if (ready.fallback) {
            if (ready.fallback->epoch >= ready.epoch || ready.fallback->owner == ready.owner) {
                return EC_ERROR;
            }
            for (const auto &member : ready.fallback->members) {
                if (member.owner == ready.owner) {
                    return EC_ERROR;
                }
            }
        }
        output = std::move(ready);
    }
    return ec;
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
        if redis.call('HEXISTS', KEYS[3], 'replica_topology') == 1 then return 'conflict' end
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
        if redis.call('HEXISTS', KEYS[3], 'replica_topology') == 1 then return 'conflict' end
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

ErrorCode CoordinationRedisBackend::ExecuteReplicaReadyScript(const std::string &key,
                                                               const std::string &baseline,
                                                               const std::vector<std::string> &args,
                                                               std::string &result) {
    if (!initialized_.load() || key.empty()) {
        return EC_BADARGS;
    }
    // KEYS[1..7] 全部落在现有租约的 slot。租约代次只比较字符串，避免 Lua 数值精度丢失。
    static constexpr const char *script = R"(
        -- kvcm:coordination:replica_ready
        local op = ARGV[1]
        local ready = KEYS[3]
        local owner = redis.call('HGET', ready, 'owner')
        local epoch = redis.call('HGET', ready, 'epoch')
        local topology = redis.call('HGET', ready, 'replica_topology')
        local pin = redis.call('HGET', ready, 'pin_id') or ''
        local pin_slot = redis.call('HGET', ready, 'pin_slot') or ''
        local barrier = redis.call('HGET', ready, 'pin_barrier') or ''
        local version = redis.call('HGET', ready, 'pin_version') or '0'
        local holder = redis.call('GET', KEYS[1])
        local lease_epoch = redis.call('GET', KEYS[2])
        local ttl = redis.call('PTTL', KEYS[1])
        local payload = redis.call('HGET', ready, 'payload')
        local function clear_pin()
            pin, pin_slot, barrier = '', '', ''
            version = tostring(tonumber(version) + 1)
            redis.call('HSET', ready, 'pin_id', '', 'pin_slot', '', 'pin_barrier', '',
                       'pin_version', version, 'pin_waiting', '')
        end
        local function clear_fallback()
            redis.call('HDEL', ready, 'prev_owner', 'prev_epoch', 'prev_history', 'prev_barrier',
                       'prev_slot:0', 'prev_slot:1', 'prev_slot:2', 'prev_slot:3', 'prev_slot:4', 'prev_slot:5')
        end
        local function fallback_fields()
            return redis.call('HMGET', ready, 'prev_owner', 'prev_epoch', 'prev_history', 'prev_barrier',
                              'prev_slot:0', 'prev_slot:1', 'prev_slot:2', 'prev_slot:3', 'prev_slot:4', 'prev_slot:5')
        end
        if op == 'read' then
            if not topology or not owner or not epoch or not payload then return 'absent' end
            local timeout = (pin ~= '' and redis.call('HGET', ready, 'pin_timeout_ms')) or '2000'
            -- A lease held by either the old primary or an activating candidate
            -- protects the pin even if the grace period has elapsed.
            if pin ~= '' and not holder then
                if redis.call('HGET', ready, 'pin_waiting') ~= pin then
                    redis.call('SET', KEYS[6], pin, 'PX', timeout)
                    redis.call('HSET', ready, 'pin_waiting', pin)
                elseif redis.call('EXISTS', KEYS[6]) == 0 then
                    clear_pin()
                end
            end
            local active = ttl > 0 and owner == holder and epoch == lease_epoch
            if ARGV[2] == 'live' and not active then return 'absent' end
            local out = {active and tostring(ttl) or '0', topology, version, pin, pin_slot, barrier, timeout,
                         redis.call('HGET', ready, 'primary_slot') or ''}
            for i = 0, 5 do
                out[#out + 1] = redis.call('HGET', ready, 'slot:' .. i) or ''
            end
            if redis.call('HEXISTS', ready, 'prev_epoch') == 1 then
                out[#out + 1] = 'fallback'
                for _, value in ipairs(fallback_fields()) do
                    out[#out + 1] = value or ''
                end
            end
            return table.concat(out, '\n') .. '\n' .. 'ok\n' .. string.len(owner) .. '\n' ..
                   owner .. epoch .. '\n' .. payload
        end
        if op == 'prefer' then
            if holder then return 'wait' end
            local slot = ARGV[3]
            -- The first current registration atomically clears the previous roster.
            local prefix = redis.call('HEXISTS', ready, 'prev_owner') == 1 and 'prev_slot:' or 'slot:'
            if not topology or not owner or not payload or epoch ~= ARGV[2] or
               redis.call('HGET', ready, prefix .. slot) ~= ARGV[4] then return 'stale' end
            if pin ~= '' then return pin_slot == slot and 'ok' or 'wait' end
            local window = tonumber(ARGV[6])
            if window == 0 then return 'ok' end
            local roster = redis.call('HMGET', ready, prefix .. '0', prefix .. '1', prefix .. '2',
                                      prefix .. '3', prefix .. '4', prefix .. '5')
            local registered = 0
            for _, member in ipairs(roster) do
                if member and string.match(member, '^[^\t]+\t[^\t]+\t[^\t]+$') then registered = registered + 1 end
            end
            if registered == 1 then return 'ok' end
            local election = KEYS[7]
            if redis.call('HGET', ready, 'election_epoch') ~= epoch then
                -- The first candidate owns the clock. Neither retries nor late reports extend the deadline.
                redis.call('HSET', ready, 'election_epoch', epoch)
                redis.call('DEL', election)
                redis.call('HSET', election, 'window', ARGV[6])
                redis.call('PEXPIRE', election, 3 * window)
            end
            local remaining = redis.call('PTTL', election)
            -- The marker outlives the scores so a stalled winner cannot start another collection round.
            if remaining <= 0 then return 'ok' end
            window = tonumber(redis.call('HGET', election, 'window'))
            redis.call('HSET', election, slot, ARGV[5])
            local scores = redis.call('HMGET', election, '0', '1', '2', '3', '4', '5')
            local seen, best = 0, ''
            for _, score in ipairs(scores) do
                if score then
                    seen = seen + 1
                    -- Decimal uint64 values can exceed Lua's exact integer range.
                    if #score > #best or (#score == #best and score > best) then best = score end
                end
            end
            if seen < registered and remaining > 2 * window then return 'wait' end
            return ARGV[5] == best and 'ok' or 'wait'
        end
        if not holder or ttl <= 0 then return 'absent' end
        if holder ~= ARGV[2] or lease_epoch ~= ARGV[3] then return 'stale' end
        local slot = ARGV[5]
        local field = 'slot:' .. slot
        if op == 'publish' then
            if owner == holder and epoch == lease_epoch then
                return (topology == ARGV[4] and payload == ARGV[7] and
                        redis.call('HGET', ready, 'primary_slot') == slot) and 'ok' or 'conflict'
            end
            if redis.call('GET', KEYS[5]) ~= ARGV[10] then return 'conflict' end
            local fallback = ARGV[13] == '1'
            local positions = ARGV[12]
            if ARGV[6] == '0' then
                if redis.call('EXISTS', ready) ~= 0 or redis.call('HGET', KEYS[4], 'owner') ~= holder or
                   redis.call('HGET', KEYS[4], 'epoch') ~= lease_epoch then return 'conflict' end
            else
                if topology ~= ARGV[4] or epoch ~= ARGV[6] or not owner or not payload or pin ~= ARGV[9] or
                   (pin ~= '' and pin_slot ~= slot) then return 'conflict' end
                if fallback then
                    local prev = fallback_fields()
                    if pin ~= '' or ARGV[11] ~= '' or positions == '' or not prev[1] or prev[1] == '' or
                       not prev[2] or not string.match(prev[2], '^[1-9][0-9]*$') or not prev[3] or prev[3] == '' or
                       prev[4] ~= positions or prev[5 + tonumber(slot)] ~= ARGV[8] or
                       redis.call('HGET', ready, 'primary_slot') == slot then return 'conflict' end
                    for i = 0, 5 do
                        local current = redis.call('HGET', ready, 'slot:' .. i) or ''
                        if current ~= '' and not string.match(current, '^\t\t[^\t]+$') then return 'conflict' end
                    end
                elseif ARGV[11] ~= '' and redis.call('HGET', ready, 'primary_slot') == slot then
                    if owner ~= ARGV[11] or ARGV[8] ~= owner then return 'conflict' end
                elseif redis.call('HGET', ready, field) ~= ARGV[8] then return 'conflict' end
            end
            -- The designated target has consumed its pin. Preserve only the verified positions, not the pin.
            if pin ~= '' and positions ~= barrier then return 'conflict' end
            local siblings = {}
            if not fallback and ARGV[6] ~= '0' and ARGV[11] == '' and positions ~= '' then
                for i = 0, 5 do
                    local member = redis.call('HGET', ready, 'slot:' .. i) or ''
                    if tostring(i) ~= slot and string.match(member, '^[^\t]+\t[^\t]+\t[^\t]+$') then
                        siblings[#siblings + 1] = 'prev_slot:' .. i
                        siblings[#siblings + 1] = member
                    end
                end
            end
            local history = payload and string.match(payload, '^([^\n]+)\n')
            if #siblings > 0 and not history then return 'conflict' end
            clear_fallback()
            if #siblings > 0 then
                redis.call('HSET', ready, 'prev_owner', owner, 'prev_epoch', epoch, 'prev_history', history,
                           'prev_barrier', positions, unpack(siblings))
            end
            redis.call('DEL', KEYS[7])
            redis.call('HSET', ready, 'owner', holder, 'epoch', lease_epoch, 'payload', ARGV[7], 'election_epoch', '',
                       'replica_topology', ARGV[4], 'primary_slot', slot, 'standby', '', 'pin_id', '', 'pin_slot', '',
                       'pin_barrier', '', 'pin_version', '0', 'slot:0', '', 'slot:1', '',
                       'slot:2', '', 'slot:3', '', 'slot:4', '', 'slot:5', '')
            return 'ok'
        end
        if topology ~= ARGV[4] or owner ~= holder or epoch ~= lease_epoch then return 'stale' end
        if op == 'member' then
            if redis.call('HGET', ready, 'primary_slot') == slot then return 'conflict' end
            local current = redis.call('HGET', ready, field) or ''
            if current == ARGV[7] then return 'ok' end
            if (pin ~= '' and pin_slot == slot) or string.match(current, '[^\t]*$') ~= ARGV[6] then
                return 'conflict'
            end
            local new_owner, new_copy = string.match(ARGV[7], '^([^\t]*)\t([^\t]*)\t')
            if new_owner ~= '' then
                for i = 0, 5 do
                    if tostring(i) ~= slot then
                        local other = redis.call('HGET', ready, 'slot:' .. i) or ''
                        local other_owner, other_copy = string.match(other, '^([^\t]*)\t([^\t]*)\t')
                        if new_owner == other_owner or new_copy == other_copy then return 'conflict' end
                    end
                end
                clear_fallback()
            end
            redis.call('HSET', ready, field, ARGV[7])
            return 'ok'
        end
        if op == 'pin' then
            if redis.call('HGET', ready, field) ~= ARGV[8] then return 'conflict' end
            if pin ~= '' then
                return (pin == ARGV[6] and pin_slot == slot and barrier == ARGV[7]) and 'ok' or 'conflict'
            end
            if version ~= ARGV[9] or tonumber(version) >= 4294967294 then return 'conflict' end
            redis.call('HSET', ready, 'pin_id', ARGV[6], 'pin_slot', slot, 'pin_barrier', ARGV[7],
                       'pin_version', tostring(tonumber(version) + 1), 'pin_timeout_ms', ARGV[10], 'pin_waiting', '')
            return 'ok'
        end
        if op == 'cancel' then
            if pin ~= ARGV[6] then return 'conflict' end
            clear_pin()
            return 'ok'
        end
        return 'invalid'
    )";
    auto handle = AcquireClient();
    if (!handle) {
        return EC_TIMEOUT;
    }
    auto sha = GetCachedScriptSha1(replica_ready_sha1_);
    const auto epoch_key = GetRedisEpochKey(key);
    const auto ec = handle->ExecuteScriptWithFallback(script,
                                                      {GetRedisLockKey(key), epoch_key, epoch_key + ".ready",
                                                       epoch_key + ".bootstrap/" + baseline, epoch_key + ".bootstrap",
                                                       epoch_key + ".handoff", epoch_key + ".election"},
                                                      args,
                                                      sha,
                                                      result);
    if (ec == EC_OK) {
        UpdateCachedScriptSha1(replica_ready_sha1_, sha);
    }
    return ec;
}

ErrorCode CoordinationRedisBackend::PublishReplicaReady(const std::string &key,
                                                       const std::string &owner,
                                                       uint64_t epoch,
                                                       const std::string &payload,
                                                       const std::string &baseline,
                                                       const std::string &topology,
                                                       const ReplicaActivation &activation) {
    const auto delimiter = payload.find('\n');
    const bool local = !activation.recovered_owner.empty();
    const bool local_primary = local && activation.member_revision.empty();
    const ReplicaMember member{local ? activation.recovered_owner : owner, activation.copy_id,
                               activation.member_revision};
    if (!ValidReplicaField(owner) || epoch == 0 || epoch <= activation.previous_epoch ||
        !ValidReplicaField(topology, 1024) || !ValidReplicaField(baseline) || activation.slot >= kReplicaSlotCount ||
        delimiter == std::string::npos || !ValidReplicaField(std::string_view(payload).substr(0, delimiter)) ||
        payload.substr(delimiter + 1) != baseline ||
        !ValidReplicaField(activation.handoff_id, 128, true) ||
        !ValidReplicaField(activation.barrier, kMaxReplicaBarrierBytes, true) ||
        (activation.use_fallback && (local || activation.previous_epoch == 0 || !activation.handoff_id.empty() ||
                                     activation.barrier.empty())) ||
        (local && (activation.previous_epoch == 0 || !activation.handoff_id.empty() ||
                   !ValidReplicaField(activation.recovered_owner))) ||
        (local_primary && activation.copy_id != activation.recovered_owner) ||
        (activation.previous_epoch > 0 && !local_primary && !ValidReplicaMember(member)) ||
        (activation.previous_epoch == 0 &&
         (!activation.copy_id.empty() || !activation.member_revision.empty() || !activation.handoff_id.empty()))) {
        return EC_BADARGS;
    }
    std::string result;
    const auto ec = ExecuteReplicaReadyScript(key,
                                              baseline,
                                              {"publish", owner, std::to_string(epoch), topology,
                                               std::to_string(activation.slot), std::to_string(activation.previous_epoch),
                                               payload, local_primary ? activation.copy_id : EncodeReplicaMember(member),
                                               activation.handoff_id, baseline, activation.recovered_owner,
                                               activation.barrier, activation.use_fallback ? "1" : "0"},
                                              result);
    return ec == EC_OK ? EpochMutationResult(result) : ec;
}

ErrorCode CoordinationRedisBackend::GetReplicaReady(const std::string &key, bool live_only, ReplicaReady &ready) {
    ready = {};
    std::string result;
    const auto ec = ExecuteReplicaReadyScript(key, "", {"read", live_only ? "live" : "history"}, result);
    return ec == EC_OK ? DecodeReplicaReady(result, ready) : ec;
}

ErrorCode CoordinationRedisBackend::PreferReplicaCandidate(const std::string &key,
                                                           uint64_t previous_epoch,
                                                           uint32_t slot,
                                                           const ReplicaMember &member,
                                                           uint64_t applied,
                                                           uint32_t wait_ms,
                                                           bool &preferred) {
    preferred = false;
    if (previous_epoch == 0 || slot >= kReplicaSlotCount || member.owner.empty() || !ValidReplicaMember(member)) {
        return EC_BADARGS;
    }
    std::string result;
    const auto ec = ExecuteReplicaReadyScript(key,
                                              "",
                                              {"prefer", std::to_string(previous_epoch), std::to_string(slot),
                                               EncodeReplicaMember(member), std::to_string(applied), std::to_string(wait_ms)},
                                              result);
    if (ec != EC_OK) {
        return ec;
    }
    preferred = result == "ok";
    return result == "wait" ? EC_OK : EpochMutationResult(result);
}

ErrorCode CoordinationRedisBackend::UpdateReplicaMember(const std::string &key,
                                                       const std::string &owner,
                                                       uint64_t epoch,
                                                       const std::string &topology,
                                                       uint32_t slot,
                                                       const std::string &expected_revision,
                                                       const ReplicaMember &member) {
    if (!ValidReplicaField(owner) || epoch == 0 || !ValidReplicaField(topology, 1024) || slot >= kReplicaSlotCount ||
        !ValidReplicaField(expected_revision, 128, true) || !ValidReplicaMember(member) || member.owner == owner ||
        member.revision == expected_revision) {
        return EC_BADARGS;
    }
    std::string result;
    const auto ec = ExecuteReplicaReadyScript(key,
                                              "",
                                              {"member", owner, std::to_string(epoch), topology, std::to_string(slot),
                                               expected_revision, EncodeReplicaMember(member)},
                                              result);
    return ec == EC_OK ? EpochMutationResult(result) : ec;
}

ErrorCode CoordinationRedisBackend::PinReplicaHandoff(const std::string &key,
                                                      const std::string &owner,
                                                      uint64_t epoch,
                                                      const std::string &topology,
                                                      uint32_t expected_handoff_version,
                                                      const ReplicaHandoff &handoff,
                                                      const ReplicaMember &expected_member) {
    if (!ValidReplicaField(owner) || epoch == 0 || !ValidReplicaField(topology, 1024) ||
        handoff.slot >= kReplicaSlotCount || handoff.timeout_ms == 0 || !ValidReplicaField(handoff.id, 128) ||
        !ValidReplicaField(handoff.barrier, kMaxReplicaBarrierBytes) || !ValidReplicaMember(expected_member) ||
        expected_member.owner.empty()) {
        return EC_BADARGS;
    }
    std::string result;
    const auto ec = ExecuteReplicaReadyScript(key,
                                              "",
                                              {"pin", owner, std::to_string(epoch), topology, std::to_string(handoff.slot),
                                               handoff.id, handoff.barrier, EncodeReplicaMember(expected_member),
                                               std::to_string(expected_handoff_version),
                                               std::to_string(handoff.timeout_ms)},
                                              result);
    return ec == EC_OK ? EpochMutationResult(result) : ec;
}

ErrorCode CoordinationRedisBackend::CancelReplicaHandoff(const std::string &key,
                                                         const std::string &owner,
                                                         uint64_t epoch,
                                                         const std::string &topology,
                                                         const std::string &handoff_id) {
    if (!ValidReplicaField(owner) || epoch == 0 || !ValidReplicaField(topology, 1024) ||
        !ValidReplicaField(handoff_id, 128)) {
        return EC_BADARGS;
    }
    std::string result;
    const auto ec = ExecuteReplicaReadyScript(
        key, "", {"cancel", owner, std::to_string(epoch), topology, "", handoff_id}, result);
    return ec == EC_OK ? EpochMutationResult(result) : ec;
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
