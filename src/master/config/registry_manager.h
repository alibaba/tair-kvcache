#pragma once

#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "src/master/common/error_code.h"
#include "src/master/config/meta_cache_sizing.h"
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

class DataStorageBackend;
class StartupConfig;

class RegistryManager {
public:
    RegistryManager(const std::string &registry_uri, std::shared_ptr<MetricsRegistry> metrics_registry);
    ~RegistryManager();
    // Server startup only, before any recovery or registration.
    void SetMaxTotalIndexCapacityRatio(double ratio) { max_total_index_capacity_ratio_ = ratio; }
    double GetMaxTotalIndexCapacityRatio() const { return max_total_index_capacity_ratio_; }
    bool Init();
    ErrorCode DoRecover(LeaseTerm lease = {}, const std::optional<std::string> &startup_file = std::nullopt);
    bool IsRecoverComplete() const;
    bool HasRedisRegistry() const;
    // Standby observation must not complete a pending seed or a retired deletion.
    ErrorCode LoadStandbyRegistry();
    bool ValidateReplicaSeed(const StartupConfig &seed) const;
    bool CanResumeReplicaSeed(const StartupConfig &seed) const;
    ErrorCode PreflightReplicaStorage(const StartupConfig &seed) const;
    bool ValidateStartupGroupBudget(const InstanceGroup &group, std::string &error) const;
    // Keep the exact registrations of frozen streams until the store transfers them to the manager.
    class ReplicaActivation {
    public:
        ReplicaActivation() = default;
        ReplicaActivation(const ReplicaActivation &) = delete;
        ReplicaActivation &operator=(const ReplicaActivation &) = delete;
        ~ReplicaActivation();
        void Commit() { registry_ = nullptr; }
        const std::vector<std::string> &MissingDeletes() const { return missing_deletes_; }

    private:
        friend class RegistryManager;
        RegistryManager *registry_ = nullptr;
        std::unordered_map<std::string, std::shared_ptr<InstanceInfo>> removed_;
        std::vector<std::string> missing_deletes_;
    };
    ErrorCode ActivateReplica(LeaseTerm lease,
                              const StartupConfig *seed = nullptr,
                              std::vector<std::string> *retired = nullptr,
                              bool resume_seed = false,
                              ReplicaActivation *activation = nullptr);
    void TrackReplicaRetirements() { track_replica_retirements_ = true; }
    bool CanRetainReplicaHistoryOnRemoval(const std::string &instance_id) const;
    std::vector<std::string> ReplicaRetirements() const;
    void DrainReplicaRetirement(LeaseTerm lease, const std::function<bool(const std::string &)> &has_stream);
    void DiscardRetired(const std::vector<std::string> &retired);
    ErrorCode FinishReplicaRetirements(LeaseTerm lease, const std::vector<std::string> &retired);
    using InstanceCatalog = std::map<std::string, std::shared_ptr<const InstanceInfo>>;
    using GroupCatalog = std::map<std::string, std::shared_ptr<const InstanceGroup>>;
    void TrackReplicaDeletes(const InstanceCatalog &deleting);
    ErrorCode AppendStandbyInstances(const InstanceCatalog &instances);
    // Validate the complete snapshot before resizing any live group budgets.
    ErrorCode RefreshReplicaGroupCapacities(const GroupCatalog &groups);
    // Read current persisted configuration without changing loaded objects or running storage lifecycle.
    ErrorCode ReadPersistentInstanceCatalog(InstanceCatalog &instances,
                                            GroupCatalog &groups,
                                            std::map<std::string, StorageConfig> *storages = nullptr,
                                            std::vector<std::string> *retired = nullptr,
                                            InstanceCatalog *deleting = nullptr) const;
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
                               int32_t default_query_type,
                               const std::shared_ptr<const InstanceGroup> &prepared_group = nullptr);

    ErrorCode
    RemoveInstance(RequestContext *request_context, const std::string &instance_group, const std::string &instance_id);
    // Keep a durable deletion intent until cache and persistent metadata have been reclaimed.
    ErrorCode BeginRemoveInstance(RequestContext *request_context, const std::string &instance_id);
    ErrorCode BeginIdleInstanceRemoval(const std::shared_ptr<const InstanceInfo> &expected_instance,
                                       const std::shared_ptr<const InstanceGroup> &expected_group,
                                       const std::string &removal_id);
    using IdleReclaimCandidate = std::pair<std::shared_ptr<const InstanceInfo>, std::shared_ptr<const InstanceGroup>>;
    std::vector<IdleReclaimCandidate> ListIdleReclaimCandidates() const;
    ErrorCode CompleteRemoveInstance(const std::string &instance_id);
    bool IsInstanceRemovalRetired(const std::string &instance_id) const;
    std::shared_ptr<const InstanceInfo> GetRemovingInstanceInfo(const std::string &instance_id) const;
    std::vector<std::shared_ptr<const InstanceInfo>> ListRemovingInstanceInfos() const;
    std::shared_ptr<const InstanceInfo> GetInstanceInfo(RequestContext *request_context,
                                                        const std::string &instance_id);
    // A failed index build keeps the durable registration and retries with the current group configuration.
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
    static bool IndexWriteStopped(const InstanceInfo &instance);
    static bool HasIndexUsage(const InstanceInfo &instance);

    std::shared_ptr<DataStorageManager> data_storage_manager() const;
    std::string GetInstanceGroupName(const std::string &instance_id) const;

private:
    using Startup = RegistryStorageBackend::Startup;
    ErrorCode ReadReplicaSnapshot(RegistryStorageBackend::Snapshot &snapshot) const;
    ErrorCode Bootstrap(const RegistryStorageBackend::Snapshot &snapshot, const std::string &file);
    ErrorCode InstallSeed(const StartupConfig &config, bool resume);
    ErrorCode CommitStorage(RequestContext *ctx, const StorageConfig &config, const StartupConfig *seed = nullptr);
    bool ValidateGroupStorages(const InstanceGroup &group,
                               std::string &invalid_fields,
                               const std::shared_ptr<DataStorageBackend> &staged = {}) const;
    ErrorCode UpsertRegistryField(const std::string &key, const std::string &id, const Jsonizable *jsonizable);
    ErrorCode DeleteRegistryField(const std::string &key, const std::string &id);
    ErrorCode UpdateStorageAvailableStatus(const std::string &global_unique_name, bool is_available);
    ErrorCode Restore(const RegistryStorageBackend::Snapshot &snapshot);
    bool HasBoundMembersUnsafe(const InstanceGroup &group) const;
    bool ValidateCacheSizingUnsafe(const InstanceGroup &group,
                                   std::optional<MetaCacheSizing> &sizing,
                                   std::string &error,
                                   const InstanceGroup *current = nullptr,
                                   std::optional<uint64_t> other_group_bytes = std::nullopt) const;
    bool PrepareInstanceBudgetUnsafe(const InstanceGroup &group, InstanceInfo &instance, std::string &error) const;
    bool RemovalBlocksGroupChangeUnsafe(const InstanceGroup &current, const InstanceGroup *updated = nullptr) const;
    ErrorCode BeginRemoveInstanceUnsafe(const std::string &instance_id, const std::string &idle_removal_id);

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
    // Group creation, updates and recovery cap the sum of configured capacities at this share of effective memory.
    double max_total_index_capacity_ratio_ = kDefaultMaxTotalIndexCapacityRatio;
    // Process settings survive leadership changes. Tests can inject a finite limit.
    MemoryLimitProbe memory_limit_probe_ = nullptr;
    uint64_t (*system_memory_probe_)() = nullptr;
    // 需要清理 - 在DoCleanup()中调用UnRegisterStorage所有存储
    std::shared_ptr<DataStorageManager> data_storage_manager_;
    // 需要清理 - 在DoCleanup()中clear()
    std::unordered_map<std::string, std::shared_ptr<InstanceGroup>> instance_group_configs_;
    // 需要清理 - 在DoCleanup()中clear()
    std::unordered_map<std::string, std::shared_ptr<InstanceInfo>> instance_infos_;
    struct RemovingInstanceEntry {
        std::shared_ptr<InstanceInfo> info;
        bool retired = false;
    };
    // 需要清理 - DoRecover 从持久化删除意图中恢复。
    std::unordered_map<std::string, RemovingInstanceEntry> removing_instance_infos_;
    // A multi-standby primary keeps terminal markers until the last inherited copy has been replaced.
    // The setting survives role changes. Activation rebuilds the queue and DoCleanup clears it.
    bool track_replica_retirements_ = false;
    std::deque<std::string> pending_retirements_;
    // 需要清理 - 在DoCleanup()中clear()
    std::unordered_map<std::string, std::shared_ptr<Account>> accounts_;
    // 无需清理 - 主备切换不改变到registry后端存储的配置
    std::unique_ptr<RegistryStorageBackend> storage_;
    // 无需清理 - 不包含数据
    mutable std::shared_mutex mutex_;

    // Reset at demotion, published only after startup completes.
    std::atomic<bool> recover_complete_{false};
};

} // namespace kv_cache_manager
