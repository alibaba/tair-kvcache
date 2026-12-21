#pragma once

#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "src/master/common/error_code.h"
#include "src/master/config/meta_cache_sizing.h"
#include "src/master/config/registry_storage_backend.h"
#include "src/master/metrics/metrics_registry.h"

namespace kv_cache_manager {

class LocationSpecInfo;
class LocationSpecGroup;
class Account;
enum class AccountRole : uint8_t;
class InstanceGroup;
class CacheConfig;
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
    // Server startup only, before any recovery or registration.
    void SetMaxTotalCapacityRatio(double ratio) { max_total_capacity_ratio_ = ratio; }
    double GetMaxTotalCapacityRatio() const { return max_total_capacity_ratio_; }
    bool Init();
    ErrorCode DoRecover();
    ErrorCode DoRecoverOnce();
    void StartRecoverRetryLoop();
    void StopRecoverRetryLoop();
    bool IsRecoverComplete() const;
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
    ErrorCode CompleteRemoveInstance(const std::string &instance_id);
    bool IsInstanceRemovalRetired(const std::string &instance_id) const;
    std::shared_ptr<const InstanceInfo> GetRemovingInstanceInfo(const std::string &instance_id) const;
    std::vector<std::shared_ptr<const InstanceInfo>> ListRemovingInstanceInfos() const;
    std::shared_ptr<const InstanceInfo> GetInstanceInfo(RequestContext *request_context,
                                                        const std::string &instance_id);
    // A failed index build keeps the durable registration but releases its runtime reservation.
    ErrorCode PrepareIndexCreation(RequestContext *request_context,
                                   const std::string &instance_id,
                                   std::shared_ptr<const InstanceInfo> &instance,
                                   std::shared_ptr<const InstanceGroup> &group,
                                   bool removing = false);
    void ReleaseFailedIndex(const std::shared_ptr<const InstanceInfo> &instance);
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
    std::optional<MetaCacheSizing> GetGroupCacheSizing(const InstanceGroup &group) const;
    std::optional<MetaCacheSizing> GetInstanceCacheSizing(const InstanceInfo &instance) const;

    std::shared_ptr<DataStorageManager> data_storage_manager() const;
    std::string GetInstanceGroupName(const std::string &instance_id) const;

private:
    bool ValidateAutomaticQuota(const InstanceGroup &group, std::string &invalid_fields) const;
    bool ValidateCacheSizingUnsafe(const InstanceGroup &group,
                                   std::string &error,
                                   const InstanceGroup *current = nullptr) const;
    bool PrepareIndexConfigUnsafe(const InstanceGroup &group, InstanceInfo &instance, std::string &error) const;
    ErrorCode UpsertRegistryField(const std::string &key, const std::string &id, const Jsonizable *jsonizable);
    ErrorCode DeleteRegistryField(const std::string &key, const std::string &id);
    ErrorCode UpdateStorageAvailableStatus(const std::string &global_unique_name, bool is_available);
    // return error count (0 means success)
    size_t RecoverStorageUnsafe();
    size_t RecoverAccountUnsafe();
    size_t RecoverInstanceGroupUnsafe();
    size_t RecoverInstanceInfoUnsafe();
    bool RemovalBlocksGroupChangeUnsafe(const InstanceGroup &current, const InstanceGroup *updated = nullptr) const;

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
    // 无需清理 - 进程级累计值，主备切换时保留。
    Counter additional_instance_registration_attempts_;
    // Process settings survive leadership changes. Tests can inject a finite limit.
    double max_total_capacity_ratio_ = kDefaultMaxTotalCapacityRatio;
    MemoryLimitProbe memory_limit_probe_ = nullptr;
    uint64_t (*system_memory_probe_)() = nullptr;
    // 需要清理 - 在DoCleanup()中调用UnRegisterStorage所有存储
    std::shared_ptr<DataStorageManager> data_storage_manager_;
    // 需要清理 - 在DoCleanup()中clear()
    std::unordered_map<std::string, std::shared_ptr<InstanceGroup>> instance_group_configs_;
    // 需要清理 - 在DoCleanup()中clear()
    std::unordered_map<std::string, std::shared_ptr<InstanceInfo>> instance_infos_;
    // Rebuilt on each recovery pass and cleared on cleanup. A skipped record still owns its ID.
    std::unordered_set<std::string> pending_recovery_ids_;
    bool instance_list_unavailable_ = false;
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
    // 无需清理 - 不包含数据
    mutable std::shared_mutex mutex_;

    // 需要清理 - recover 重试线程相关，在DoCleanup()中StopRecoverRetryLoop()
    std::thread recover_retry_thread_;
    std::atomic<bool> recover_retry_stop_{false};
    std::atomic<bool> recover_complete_{false};
};

} // namespace kv_cache_manager
