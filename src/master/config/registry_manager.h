#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "src/master/common/error_code.h"
#include "src/master/config/registry_storage_backend.h"

namespace kv_cache_manager {

class LocationSpecInfo;
class LocationSpecGroup;
class Account;
enum class AccountRole : uint8_t;
class InstanceGroup;
class CacheConfig;
class MetricsRegistry;
class DataStorageManager;
class InstanceInfo;
class ModelDeployment;
class StorageConfig;
class RequestContext;
class Jsonizable;

class RegistryManager {
public:
    RegistryManager(const std::string &registry_uri, std::shared_ptr<MetricsRegistry> metrics_registry);
    ~RegistryManager();
    bool Init();
    ErrorCode DoRecover();
    ErrorCode DoRecoverOnce();
    void StartRecoverRetryLoop();
    void StopRecoverRetryLoop();
    bool IsRecoverComplete() const;
    bool HasRedisRegistry() const;
    // Set once during server initialization, before the first recovery.
    void EnableHaRegistrationGuard() { guard_partial_registration_ = true; }
    ErrorCode DoCleanup();

public:
    ErrorCode AddStorage(RequestContext *request_context, const StorageConfig &storage_config);
    ErrorCode EnableStorage(RequestContext *request_context, const std::string &global_unique_name);
    ErrorCode DisableStorage(RequestContext *request_context, const std::string &global_unique_name);
    ErrorCode RemoveStorage(RequestContext *request_context, const std::string &global_unique_name);
    ErrorCode UpdateStorage(RequestContext *request_context, const StorageConfig &storage_config, bool force_update);
    std::pair<ErrorCode, std::vector<StorageConfig>> ListStorage(RequestContext *request_context);

    ErrorCode CreateInstanceGroup(RequestContext *request_context,
                                  const InstanceGroup &instance_group,
                                  std::string *validation_error = nullptr);
    ErrorCode UpdateInstanceGroup(RequestContext *request_context,
                                  const InstanceGroup &instance_group,
                                  int64_t current_version,
                                  std::string *validation_error = nullptr);
    ErrorCode RemoveInstanceGroup(RequestContext *request_context, const std::string &name);
    std::pair<ErrorCode, std::shared_ptr<const InstanceGroup>> GetInstanceGroup(RequestContext *request_context,
                                                                                const std::string &name);
    std::pair<ErrorCode, std::vector<std::shared_ptr<const InstanceGroup>>>
    ListInstanceGroup(RequestContext *request_context) const; // list all the instance_groups
    struct MetricsSnapshot {
        std::vector<std::shared_ptr<const InstanceGroup>> groups;
        std::map<std::string, std::string> instance_groups;
    };
    // Best-effort, in-memory observation only. Never wait for registry I/O.
    std::optional<MetricsSnapshot> TryGetMetricsSnapshot() const;
    ErrorCode RegisterInstance(RequestContext *request_context,
                               const std::string &instance_group,
                               const std::string &instance_id,
                               int32_t block_size,
                               const std::vector<LocationSpecInfo> &location_spec_infos,
                               const ModelDeployment &model_deployment,
                               const std::vector<LocationSpecGroup> &location_spec_groups,
                               int32_t default_query_type);

    ErrorCode
    RemoveInstance(RequestContext *request_context, const std::string &instance_group, const std::string &instance_id);
    // Keep a durable deletion intent until cache and persistent metadata have been reclaimed.
    ErrorCode BeginRemoveInstance(RequestContext *request_context, const std::string &instance_id);
    ErrorCode BeginIdleInstanceRemoval(const std::shared_ptr<const InstanceInfo> &expected_instance,
                                       const std::shared_ptr<const InstanceGroup> &expected_group,
                                       const std::string &removal_id);
    using IdleReclaimCandidate = std::pair<std::shared_ptr<const InstanceInfo>, std::shared_ptr<const InstanceGroup>>;
    bool HasIdleReclaimGroups() const noexcept { return has_idle_reclaim_groups_.load(std::memory_order_relaxed); }
    std::vector<IdleReclaimCandidate>
    ListIdleReclaimCandidates(std::chrono::steady_clock::time_point &enabled_at) const;
    ErrorCode CompleteRemoveInstance(const std::string &instance_id);
    bool IsInstanceRemovalRetired(const std::string &instance_id) const;
    std::shared_ptr<const InstanceInfo> GetRemovingInstanceInfo(const std::string &instance_id) const;
    std::vector<std::shared_ptr<const InstanceInfo>> ListRemovingInstanceInfos() const;
    std::shared_ptr<const InstanceInfo> GetInstanceInfo(RequestContext *request_context,
                                                        const std::string &instance_id);
    std::pair<ErrorCode, std::vector<std::shared_ptr<const InstanceInfo>>>
    ListInstanceInfo(RequestContext *request_context, const std::string &instance_group);

    ErrorCode AddAccount(RequestContext *request_context,
                         const std::string &user_name,
                         const std::string &password,
                         const AccountRole &role);
    ErrorCode DeleteAccount(RequestContext *request_context, const std::string &user_name);
    std::pair<ErrorCode, std::vector<std::shared_ptr<const Account>>> ListAccount(RequestContext *request_context);
    std::pair<ErrorCode, std::string> GenConfigSnapshot(RequestContext *request_context);
    ErrorCode LoadConfigSnapshot(RequestContext *request_context, const std::string &config_snapshot);

    std::shared_ptr<const CacheConfig> GetCacheConfig(const std::string &instance_group);
    std::shared_ptr<const InstanceGroup> GetInstanceGroupConfig(const std::string &instance_group_name) const;

    std::shared_ptr<DataStorageManager> data_storage_manager() const;
    std::string GetInstanceGroupName(const std::string &instance_id) const;

private:
    bool ValidateAutomaticQuota(const InstanceGroup &group, std::string &invalid_fields) const;
    ErrorCode BeginRemoveInstanceUnsafe(const std::string &instance_id, const std::string &idle_removal_id);
    ErrorCode UpsertRegistryField(const std::string &key, const std::string &id, const Jsonizable *jsonizable);
    ErrorCode DeleteRegistryField(const std::string &key, const std::string &id);
    ErrorCode UpdateStorageAvailableStatus(const std::string &global_unique_name, bool is_available);
    // return error count (0 means success)
    size_t RecoverStorageUnsafe();
    size_t RecoverAccountUnsafe();
    size_t RecoverInstanceGroupUnsafe();
    void RefreshIdleReclaimGroupsUnsafe();
    size_t RecoverInstanceInfoUnsafe();
    bool HasRemovingInstanceInGroupUnsafe(const std::string &instance_group_name) const;

private:
    /***
     * === 成员变量清理说明 ===
     * 所有成员变量必须添加注释说明在主备切换时是否需要清理，并按需要在DoCleanup中添加清理实现。
     * 1. 需要清理的成员：包含DoRecover加载的信息、运行时状态等，必须在 DoCleanup() 中正确处理。
     * 2. 无需清理的成员：只读配置、共享引用、主备切换时无需释放的长期对象（如RegistryStorageBackend）等。
     * ============================================
     */

    // 无需清理 - 只读配置，无运行时状态
    std::string registry_storage_uri_;
    // 无需清理 - 共享引用，且RegistryManager本身没有根据动态信息添加Metrics
    std::shared_ptr<MetricsRegistry> metrics_registry_;
    // 需要清理 - 在DoCleanup()中调用UnRegisterStorage所有存储
    std::shared_ptr<DataStorageManager> data_storage_manager_;
    // 需要清理 - 在DoCleanup()中clear()
    std::unordered_map<std::string, std::shared_ptr<InstanceGroup>> instance_group_configs_;
    // 需要清理 - 在组配置写锁内更新，随 instance_group_configs_ 一起重置。
    std::atomic<bool> has_idle_reclaim_groups_{false};
    // 需要清理 - 从全关切换到开启时的请求队列检查时间，受 mutex_ 保护。
    std::chrono::steady_clock::time_point idle_reclaim_enabled_at_{};
    // 需要清理 - 在DoCleanup()中clear()
    std::unordered_map<std::string, std::shared_ptr<InstanceInfo>> instance_infos_;
    struct RemovingInstanceEntry {
        std::shared_ptr<InstanceInfo> info;
        bool retired = false;
    };
    // 需要清理 - DoRecoverOnce 从持久化删除意图中恢复。
    std::unordered_map<std::string, RemovingInstanceEntry> removing_instance_infos_;
    // 需要清理 - 在DoCleanup()中clear()
    std::unordered_map<std::string, std::shared_ptr<Account>> accounts_;
    // 无需清理 - 主备切换不改变到registry后端存储的配置
    std::unique_ptr<RegistryStorageBackend> storage_;
    // 无需清理 - Redis 主备部署在恢复完成前禁止把尚未加载的 ID 当作新实例注册。
    bool guard_partial_registration_ = false;
    // 无需清理 - 不包含数据
    mutable std::shared_mutex mutex_;

    // 需要清理 - recover 重试线程相关，在DoCleanup()中StopRecoverRetryLoop()
    std::thread recover_retry_thread_;
    std::atomic<bool> recover_retry_stop_{false};
    std::atomic<bool> recover_complete_{false};
};

} // namespace kv_cache_manager
