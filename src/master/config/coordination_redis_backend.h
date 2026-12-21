#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "src/master/common/client_pool.h"
#include "src/master/common/error_code.h"
#include "src/master/common/redis_client_ext.h"
#include "src/master/common/standard_uri.h"
#include "src/master/config/coordination_backend.h"

namespace kv_cache_manager {

class CoordinationRedisBackend : public CoordinationBackend {
public:
    CoordinationRedisBackend();
    ~CoordinationRedisBackend() override;

    // 禁止拷贝、赋值和移动
    CoordinationRedisBackend(const CoordinationRedisBackend &) = delete;
    CoordinationRedisBackend &operator=(const CoordinationRedisBackend &) = delete;
    CoordinationRedisBackend(CoordinationRedisBackend &&) = delete;
    CoordinationRedisBackend &operator=(CoordinationRedisBackend &&) = delete;

public:
    ErrorCode Init(const StandardUri &standard_uri) noexcept override;
    ErrorCode UpdateEpochLease(
        const std::string &key, const std::string &owner, LeaseAction action, int64_t ttl_ms, uint64_t &epoch) override;
    ErrorCode ValidateEpochLease(const std::string &key, const std::string &owner, uint64_t epoch) override;
    ErrorCode PublishEpochReady(const std::string &key,
                                const std::string &owner,
                                uint64_t epoch,
                                const std::string &payload) override;
    ErrorCode GetEpochReady(const std::string &key,
                            std::string &owner,
                            uint64_t &epoch,
                            std::string &payload,
                            int64_t *remaining_ttl_ms = nullptr,
                            std::string *standby_generation = nullptr) override;
    ErrorCode GetLastEpochReady(const std::string &key,
                                std::string &owner,
                                uint64_t &epoch,
                                std::string &payload,
                                std::string *standby_generation = nullptr) override;
    ErrorCode SelectEpochStandby(const std::string &key,
                                 const std::string &owner,
                                 uint64_t epoch,
                                 const std::string &generation) override;
    ErrorCode PublishReplicaReady(const std::string &key,
                                  const std::string &owner,
                                  uint64_t epoch,
                                  const std::string &payload,
                                  const std::string &baseline,
                                  const std::string &topology,
                                  const ReplicaActivation &activation) override;
    ErrorCode GetReplicaReady(const std::string &key, bool live_only, ReplicaReady &ready) override;
    ErrorCode PreferReplicaCandidate(const std::string &key,
                                     uint64_t previous_epoch,
                                     uint32_t slot,
                                     const ReplicaMember &member,
                                     uint64_t applied,
                                     uint32_t wait_ms,
                                     bool &preferred) override;
    ErrorCode UpdateReplicaMember(const std::string &key,
                                  const std::string &owner,
                                  uint64_t epoch,
                                  const std::string &topology,
                                  uint32_t slot,
                                  const std::string &expected_revision,
                                  const ReplicaMember &member) override;
    ErrorCode PinReplicaHandoff(const std::string &key,
                                const std::string &owner,
                                uint64_t epoch,
                                const std::string &topology,
                                uint32_t expected_handoff_version,
                                const ReplicaHandoff &handoff,
                                const ReplicaMember &expected_member) override;
    ErrorCode CancelReplicaHandoff(const std::string &key,
                                   const std::string &owner,
                                   uint64_t epoch,
                                   const std::string &topology,
                                   const std::string &handoff_id) override;
    ErrorCode ClaimEpochBootstrap(const std::string &key,
                                  const std::string &owner,
                                  uint64_t epoch,
                                  const std::string &baseline) override;
    ErrorCode GetEpochBootstrap(const std::string &key,
                                const std::string &baseline,
                                std::string &owner,
                                uint64_t &epoch) override;
    ErrorCode TryLock(const std::string &lock_key, const std::string &lock_value, int64_t ttl_ms) override;
    ErrorCode RenewLock(const std::string &lock_key, const std::string &lock_value, int64_t ttl_ms) override;
    ErrorCode Unlock(const std::string &lock_key, const std::string &lock_value) override;
    ErrorCode
    GetLockHolder(const std::string &lock_key, std::string &out_current_value, int64_t &out_expire_time_ms) override;
    ErrorCode CreateValue(const std::string &key, const std::string &value) override;
    ErrorCode SetValue(const std::string &key, const std::string &value) override;
    ErrorCode GetValue(const std::string &key, std::string &out_value) override;

protected:
    virtual std::shared_ptr<RedisClientExt> CreateRedisClient(const StandardUri &storage_uri) const;

private:
    using RedisClientPool = DynamicClientPool<RedisClientExt>;
    using RedisClientHandle = RedisClientPool::ClientHandle;

    // 生成Redis锁键名
    std::string GetRedisLockKey(const std::string &lock_key) const;

    // 生成Redis KV键名
    std::string GetRedisKVKey(const std::string &key) const;

    // The epoch counter must share the existing lock's Redis Cluster slot.
    std::string GetRedisEpochKey(const std::string &key) const;

    RedisClientHandle AcquireClient();
    ErrorCode ExecuteReplicaReadyScript(const std::string &key,
                                        const std::string &baseline,
                                        const std::vector<std::string> &args,
                                        std::string &result);
    std::string GetCachedScriptSha1(const std::string &cached_sha1) const;
    void UpdateCachedScriptSha1(std::string &cached_sha1, const std::string &new_sha1);

    // Lua 首行的用途标识供 Redis 流量识别，修改脚本实现时保持稳定。
    // Lua脚本：尝试获取锁（原子操作）
    static constexpr const char *LUA_TRY_LOCK = R"(
        -- kvcm:coordination:try_lock
        local value = ARGV[1]
        local ttl_ms = tonumber(ARGV[2])
        
        -- 使用SET NX PX命令原子性地获取锁
        local result = redis.call('SET', KEYS[1], value, 'NX', 'PX', ttl_ms)
        if result then
            -- 成功获取锁
            return 1
        else
            -- 锁已存在，检查值是否匹配（可重入锁）
            local current_value = redis.call('GET', KEYS[1])
            if current_value == value then
                -- 同一个客户端，允许重入
                redis.call('PEXPIRE', KEYS[1], ttl_ms)
                return 1
            else
                -- 锁被其他客户端持有
                return 0
            end
        end
    )";

    // Lua脚本：续约锁（原子操作）
    static constexpr const char *LUA_RENEW_LOCK = R"(
        -- kvcm:coordination:renew_lock
        local value = ARGV[1]
        local ttl_ms = tonumber(ARGV[2])
        
        -- 检查锁是否存在且值匹配
        local current_value = redis.call('GET', KEYS[1])
        if not current_value then
            -- 锁不存在
            return 0
        end
        
        if current_value ~= value then
            -- 值不匹配
            return -1
        end
        
        -- 检查锁是否过期
        local current_ttl = redis.call('PTTL', KEYS[1])
        if current_ttl <= 0 then
            -- 锁已过期
            return 0
        end
        
        -- 续约锁
        redis.call('PEXPIRE', KEYS[1], ttl_ms)
        return 1
    )";

    // Lua脚本：释放锁（原子操作）
    static constexpr const char *LUA_UNLOCK = R"(
        -- kvcm:coordination:unlock
        local value = ARGV[1]
        
        -- 检查锁是否存在且值匹配
        local current_value = redis.call('GET', KEYS[1])
        if not current_value then
            -- 锁不存在
            return 0
        end
        
        if current_value ~= value then
            -- 值不匹配
            return -1
        end
        
        -- 删除锁
        redis.call('DEL', KEYS[1])
        return 1
    )";

private:
    std::shared_ptr<RedisClientPool> client_pool_;
    StandardUri storage_uri_;
    std::string lock_key_prefix_;
    std::string kv_key_prefix_;
    int64_t timeout_ms_{1000};
    std::atomic<bool> initialized_{false};

    // Lua脚本的SHA1缓存
    mutable std::mutex script_sha_mutex_;
    std::string epoch_lease_sha1_;
    std::string validate_epoch_lease_sha1_;
    std::string publish_epoch_ready_sha1_;
    std::string get_epoch_ready_sha1_;
    std::string get_last_epoch_ready_sha1_;
    std::string select_epoch_standby_sha1_;
    std::string replica_ready_sha1_;
    std::string claim_epoch_bootstrap_sha1_;
    std::string get_epoch_bootstrap_sha1_;
    std::string try_lock_sha1_;
    std::string renew_lock_sha1_;
    std::string unlock_sha1_;
};

} // namespace kv_cache_manager
