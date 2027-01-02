#include "src/master/config/registry_manager.h"

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <sstream>
#include <string_view>
#include <utility>

#include "src/master/common/cgroup_memory.h"
#include "src/master/common/logger.h"
#include "src/master/common/request_context.h"
#include "src/master/common/string_util.h"
#include "src/master/config/account.h"
#include "src/master/config/effective_quota.h"
#include "src/master/config/instance_group.h"
#include "src/master/config/instance_info.h"
#include "src/master/config/kv_meta_instance.h"
#include "src/master/config/meta_cache_sizing.h"
#include "src/master/config/meta_indexer_config.h"
#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/config/registry_nacos_backend.h"
#include "src/master/config/registry_redis_backend.h"
#include "src/master/config/registry_storage_backend_factory.h"
#include "src/master/config/startup_config.h"
#include "src/master/data_storage/data_storage_manager.h"
#include "src/master/data_storage/storage_config.h"

namespace kv_cache_manager {

static constexpr const char *kRegistryStorageKey = "storage";
static constexpr const char *kRegistryGroupKey = "instance_group";
static constexpr const char *kRegistryInstanceKey = "instance";
static constexpr const char *kRegistryRetiredSuffix = ":retired";
static constexpr const char *kRegistryAccountKey = "account";

#define PREFIX_LOG_I(LEVEL, format, args...)                                                                           \
    do {                                                                                                               \
        KVCM_LOG_##LEVEL("trace_id [%s] instance [%s] | " format, trace_id.c_str(), instance_id.c_str(), ##args);      \
    } while (0)

#define PREFIX_LOG_G(LEVEL, format, args...)                                                                           \
    do {                                                                                                               \
        KVCM_LOG_##LEVEL(                                                                                              \
            "trace_id [%s] instance_group [%s] | " format, trace_id.c_str(), instance_group_name.c_str(), ##args);     \
    } while (0)

#define PREFIX_LOG_S(LEVEL, format, args...)                                                                           \
    do {                                                                                                               \
        KVCM_LOG_##LEVEL(                                                                                              \
            "trace_id [%s] storage [%s] | " format, trace_id.c_str(), global_unique_name.c_str(), ##args);             \
    } while (0)

#define PREFIX_LOG_A(LEVEL, format, args...)                                                                           \
    do {                                                                                                               \
        KVCM_LOG_##LEVEL("trace_id [%s] account_name [%s] | " format, trace_id.c_str(), user_name.c_str(), ##args);    \
    } while (0)

#define RETURN_IF_EC_NOT_OK(ec)                                                                                        \
    do {                                                                                                               \
        if ((ec) != EC_OK) {                                                                                           \
            return ec;                                                                                                 \
        }                                                                                                              \
    } while (0)

#define RETURN_IF_EC_NOT_OK_WITH_TYPE(ec, Type)                                                                        \
    do {                                                                                                               \
        if ((ec) != EC_OK) {                                                                                           \
            return {ec, Type()};                                                                                       \
        }                                                                                                              \
    } while (0)

#define RETURN_IF_EC_NOT_OK_WITH_LOG_I(LEVEL, ec, format, args...)                                                     \
    do {                                                                                                               \
        if ((ec) != EC_OK) {                                                                                           \
            PREFIX_LOG_I(LEVEL, format, ##args);                                                                       \
            return ec;                                                                                                 \
        }                                                                                                              \
    } while (0)

#define RETURN_IF_EC_NOT_OK_WITH_LOG_G(LEVEL, ec, format, args...)                                                     \
    do {                                                                                                               \
        if ((ec) != EC_OK) {                                                                                           \
            PREFIX_LOG_G(LEVEL, format, ##args);                                                                       \
            return ec;                                                                                                 \
        }                                                                                                              \
    } while (0)

#define RETURN_IF_EC_NOT_OK_WITH_LOG_S(LEVEL, ec, format, args...)                                                     \
    do {                                                                                                               \
        if ((ec) != EC_OK) {                                                                                           \
            PREFIX_LOG_S(LEVEL, format, ##args);                                                                       \
            return ec;                                                                                                 \
        }                                                                                                              \
    } while (0)

#define RETURN_IF_EC_NOT_OK_WITH_LOG_A(LEVEL, ec, format, args...)                                                     \
    do {                                                                                                               \
        if ((ec) != EC_OK) {                                                                                           \
            PREFIX_LOG_A(LEVEL, format, ##args);                                                                       \
            return ec;                                                                                                 \
        }                                                                                                              \
    } while (0)

#define RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG_I(LEVEL, ec, Type, format, args...)                                          \
    do {                                                                                                               \
        if ((ec) != EC_OK) {                                                                                           \
            PREFIX_LOG_I(LEVEL, format, ##args);                                                                       \
            return {ec, Type()};                                                                                       \
        }                                                                                                              \
    } while (0)

#define RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG_G(LEVEL, ec, Type, format, args...)                                          \
    do {                                                                                                               \
        if ((ec) != EC_OK) {                                                                                           \
            PREFIX_LOG_G(LEVEL, format, ##args);                                                                       \
            return {ec, Type()};                                                                                       \
        }                                                                                                              \
    } while (0)

#define RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG_S(LEVEL, ec, Type, format, args...)                                          \
    do {                                                                                                               \
        if ((ec) != EC_OK) {                                                                                           \
            PREFIX_LOG_S(LEVEL, format, ##args);                                                                       \
            return {ec, Type()};                                                                                       \
        }                                                                                                              \
    } while (0)

#define RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG_A(LEVEL, ec, Type, format, args...)                                          \
    do {                                                                                                               \
        if ((ec) != EC_OK) {                                                                                           \
            PREFIX_LOG_A(LEVEL, format, ##args);                                                                       \
            return {ec, Type()};                                                                                       \
        }                                                                                                              \
    } while (0)

RegistryManager::RegistryManager(const std::string &registry_storage_uri,
                                 std::shared_ptr<MetricsRegistry> metrics_registry)
    : registry_storage_uri_(registry_storage_uri), metrics_registry_(std::move(metrics_registry)) {}

RegistryManager::~RegistryManager() { DoCleanup(); }

bool RegistryManager::ValidateGroupStorages(const InstanceGroup &group,
                                            std::string &invalid_fields,
                                            const std::shared_ptr<DataStorageBackend> &staged) const {
    const auto manager = data_storage_manager();
    const auto associated = GetQuotaStorageNames(group);
    // Candidates can be provisioned after the group. Only registered backends have capabilities to check.
    for (const auto &quota : group.quota().quota_config()) {
        if (!quota.automatic()) {
            continue;
        }
        const auto type = ToBaseType(quota.storage_spec());
        for (const auto &name : associated) {
            const auto backend = staged && name == staged->GetStorageConfig().global_unique_name()
                                     ? staged
                                     : manager->GetDataStorageBackend(name);
            if (backend && ToBaseType(backend->GetType()) == type && !backend->SupportsStorageCapacity()) {
                invalid_fields +=
                    "{quota: storage '" + name + "' does not support automatic capacity; use fixed quota}";
                return false;
            }
        }
    }
    return true;
}

namespace {
bool HasEnvironmentBootstrap() {
    const auto configured = [](const char *name) {
        const auto *value = std::getenv(name);
        return value && std::string_view(value).find_first_not_of(" \t\r\n\f\v") != std::string_view::npos;
    };
    return configured("KVCM_INSTANCE_GROUP") &&
           (configured("KVCM_L1P5_STORAGE") || configured("KVCM_L2P_STORAGE") || configured("KVCM_PACE_STORAGE"));
}

std::shared_ptr<MetaIndexerConfig> LocalIndexConfig(const InstanceGroup &group) {
    const auto cache = group.cache_config();
    const auto index = cache ? cache->meta_indexer_config() : nullptr;
    const auto backend = index ? index->GetMetaStorageBackendConfig() : nullptr;
    if (!backend || (backend->GetStorageType() != "local" && backend->GetStorageType() != "cached")) {
        return nullptr;
    }
    return index;
}

std::string ReplicaDirectory(const InstanceGroup &group) {
    const auto index = LocalIndexConfig(group);
    const auto backend = index ? index->GetMetaStorageBackendConfig() : nullptr;
    if (!backend || backend->GetStorageType() != "cached" || !backend->GetMemoryPrimary()) {
        return {};
    }
    const auto uri = StandardUri::FromUri(backend->GetStorageUri());
    return uri.GetProtocol() == "rocksdb" && uri.GetParam("persistent_type") == "rocksdb" ? uri.GetPath() : "";
}

bool IsCapacityOnlyUpdate(const InstanceGroup &current, const InstanceGroup &updated) {
    const auto previous = LocalIndexConfig(current);
    const auto next = LocalIndexConfig(updated);
    if (!previous || !next) {
        return false;
    }
    const auto &old_uri = previous->GetMetaStorageBackendConfig()->GetStorageUri();
    const auto &new_uri = next->GetMetaStorageBackendConfig()->GetStorageUri();
    const auto &type = previous->GetMetaStorageBackendConfig()->GetStorageType();
    const auto original = old_uri.empty() && type == "local" ? "local://" : MetaIndexerConfig::WithoutCapacityParams(old_uri);
    if (old_uri == new_uri || original != MetaIndexerConfig::WithoutCapacityParams(new_uri)) {
        return false;
    }
    // Compare the full persisted group after allowing just the version and the checked URI.
    InstanceGroup expected;
    if (!expected.FromJsonString(current.ToJsonString())) {
        return false;
    }
    expected.set_version(updated.version());
    expected.cache_config()->meta_indexer_config()->GetMetaStorageBackendConfig()->SetStorageUri(new_uri);
    return expected.ToJsonString() == updated.ToJsonString();
}

std::optional<MetaCacheSizing> GroupPolicy(const InstanceGroup &group, std::string &error, bool stored) {
    const auto index = LocalIndexConfig(group);
    if (!index) {
        return std::nullopt;
    }
    auto raw = index->GetMetaStorageBackendConfig()->GetStorageUri();
    if (raw.empty() && group.name() == "default") {
        // Older built-in seeds omitted capacity. Match the entire old group and keep its
        // persisted JSON intact for pending seed comparisons and replica checks.
        StartupConfig seed;
        const auto seed_index = seed.Load("") ? LocalIndexConfig(seed.instance_group()) : nullptr;
        if (!seed_index) {
            error = "invalid built-in startup config";
            return std::nullopt;
        }
        const auto backend = seed_index->GetMetaStorageBackendConfig();
        const auto uri = backend->GetStorageUri();
        backend->SetStorageUri("");
        if (group.ToJsonString() == seed.instance_group().ToJsonString()) {
            raw = uri;
        }
    }
    StandardUri uri;
    if (!raw.empty() && (!uri.Parse(raw) || !uri.Valid())) {
        error = "invalid local index storage URI";
        return std::nullopt;
    }
    if (!ValidateCapacityQuery(raw, error, stored)) {
        return std::nullopt;
    }
    return stored ? ParseStoredSizingPolicy(uri, error) : ParseSizingPolicy(uri, error);
}

// Called only after the registry write succeeds. Keep the budget identity across updates
// so already running indexes observe new watermarks and capacity without a rebuild.
void BindGroupBudget(InstanceGroup &group, const std::optional<MetaCacheSizing> &sizing, const InstanceGroup *current) {
    if (!sizing) {
        group.set_cache_budget(nullptr);
    } else if (current && current->cache_budget()) {
        group.set_cache_budget(current->cache_budget());
        group.cache_budget()->Update(*sizing);
    } else {
        group.set_cache_budget(std::make_shared<GroupCacheBudget>(*sizing));
    }
}
} // namespace

std::optional<MetaCacheSizing> RegistryManager::GetGroupCacheSizing(const InstanceGroup &group) const {
    // Report policy from this exact group version, even after its shared budget was resized.
    std::string error;
    return GroupPolicy(group, error, /*stored=*/true);
}

std::optional<MetaCacheSizing> RegistryManager::GetInstanceCacheSizing(const InstanceInfo &instance) const {
    const auto &budget = instance.cache_budget();
    return budget ? budget->LiveSizing() : std::nullopt;
}

bool RegistryManager::IndexWriteStopped(const InstanceInfo &instance) {
    const auto &budget = instance.cache_budget();
    return budget && budget->WriteStopped();
}

bool RegistryManager::HasIndexUsage(const InstanceInfo &instance) {
    const auto &budget = instance.cache_budget();
    return budget && budget->HasIndexUsage();
}

bool RegistryManager::HasBoundMembersUnsafe(const InstanceGroup &group) const {
    if (group.cache_budget() && group.cache_budget()->HasLiveCaches()) {
        return true;
    }
    return std::any_of(instance_infos_.begin(), instance_infos_.end(), [&](const auto &entry) {
        // ReleaseFailedIndex clears the binding. The next retry will pick up the new backend.
        return entry.second->instance_group_name() == group.name() && entry.second->has_index_binding();
    });
}

// Group creation, resize and recovery all serialize on mutex_. Charge the group's limit
// once, even while empty. Per-instance LRU limits and current usage are not reservations.
bool RegistryManager::ValidateCacheSizingUnsafe(const InstanceGroup &group,
                                                std::optional<MetaCacheSizing> &sizing,
                                                std::string &error,
                                                const InstanceGroup *current,
                                                std::optional<uint64_t> other_group_bytes) const {
    const auto config = LocalIndexConfig(group);
    const auto previous = current ? LocalIndexConfig(*current) : nullptr;
    if (current && bool(config) != bool(previous) && HasBoundMembersUnsafe(*current)) {
        error = "cannot enable or disable the local index while the group has instances";
        return false;
    }
    if (!config) {
        return true;
    }
    // A metadata-only update need not rewrite a legacy URI. A new backend or URI must pass strict validation.
    const auto &backend = config->GetMetaStorageBackendConfig();
    const auto old_backend = previous ? previous->GetMetaStorageBackendConfig() : nullptr;
    const bool stored = (!current && other_group_bytes.has_value()) ||
                        (old_backend && old_backend->GetStorageType() == backend->GetStorageType() &&
                         old_backend->GetStorageUri() == backend->GetStorageUri());
    auto policy = GroupPolicy(group, error, stored);
    if (!policy && !stored && current && RemovalBlocksGroupChangeUnsafe(*current) &&
        IsCapacityOnlyUpdate(*current, group)) {
        // Cleanup may have to retain a legacy shard option. Strictly validate all editable fields.
        std::string query;
        MetaIndexerConfig::WithoutCapacityParams(backend->GetStorageUri(), &query);
        error.clear();
        if (ValidateCapacityQuery(query, error) && ParseSizingPolicy(StandardUri("local://" + query), error)) {
            policy = GroupPolicy(group, error, /*stored=*/true);
        }
    }
    if (!policy) {
        return false;
    }
    const auto host_bytes = system_memory_probe_ ? system_memory_probe_() : ReadHostMemoryBytes();
    const auto limit = memory_limit_probe_ ? memory_limit_probe_() : DetectContainerMemoryLimit(host_bytes);
    const auto memory = CacheMemoryLimitBytes(limit, host_bytes);
    sizing = CalculateSizing(*policy, memory, error);
    if (!sizing) {
        return false;
    }
    const auto allowed = memory ? CapacityBytes(*memory, max_total_index_capacity_ratio_) : UINT64_MAX;
    // Restore and replica refresh charge the incoming snapshot, not the previous live capacities.
    uint64_t existing = other_group_bytes.value_or(0);
    if (!other_group_bytes) {
        for (const auto &[name, other] : instance_group_configs_) {
            if (name != group.name() && other->cache_budget()) {
                existing += other->cache_budget()->CapacityBytes();
            }
        }
    }
    const auto requested = sizing->EffectiveCapacityBytes();
    if (existing > allowed || requested > allowed - existing) {
        std::ostringstream message;
        message << "LRU capacity budget exceeded (OOM risk): existing=" << existing / kCacheMiB
                << " MiB, requested=" << requested / kCacheMiB << " MiB, allowed=" << allowed / kCacheMiB << " MiB";
        if (limit) {
            message << ", container=" << *limit / kCacheMiB << " MiB";
        }
        if (host_bytes && (!limit || host_bytes < *limit)) {
            message << ", MemTotal=" << host_bytes / kCacheMiB << " MiB";
        }
        message << ", max_total_index_capacity_ratio=" << max_total_index_capacity_ratio_
                << ". Reduce group_index_capacity_ratio or fixed capacity.";
        error = message.str();
        return false;
    }
    if (current && current->cache_budget() && requested < current->cache_budget()->CapacityBytes() &&
        current->cache_budget()->MeasureUsage() > requested) {
        error = "cannot shrink group capacity below the current local index usage";
        return false;
    }
    return true;
}

bool RegistryManager::PrepareInstanceBudgetUnsafe(const InstanceGroup &group,
                                                  InstanceInfo &instance,
                                                  std::string &error) const {
    if (!LocalIndexConfig(group)) {
        const auto cache = group.cache_config();
        if (cache && cache->meta_indexer_config()) {
            instance.BindNonLocalIndex();
        }
        return true;
    }
    if (!group.cache_budget()) {
        error = "LRU capacity budget exceeded or unavailable during group recovery";
        return false;
    }
    instance.set_cache_budget(std::make_shared<MetaCacheBudget>(group.cache_budget()));
    return true;
}

bool RegistryManager::Init() {
    data_storage_manager_.reset(new DataStorageManager(metrics_registry_));
    storage_ = RegistryStorageBackendFactory::CreateAndInitStorageBackend(registry_storage_uri_);
    if (!storage_) {
        KVCM_LOG_ERROR("registry storage backend create and init failed, storage uri[%s]",
                       registry_storage_uri_.c_str());
        return false;
    }
    KVCM_LOG_INFO("registry manager init success, storage uri[%s]", registry_storage_uri_.c_str());
    return true;
}

ErrorCode RegistryManager::CommitStorage(RequestContext *ctx, const StorageConfig &config, const StartupConfig *seed) {
    std::string invalid;
    if (!config.ValidateRequiredFields(invalid)) {
        KVCM_LOG_WARN("Invalid storage=[%s] fields=[%s]", config.global_unique_name().c_str(), invalid.c_str());
        return EC_BADARGS;
    }
    DataStorageManager::PreparedStorage prepared;
    auto ec = data_storage_manager_->PrepareStorage(ctx, config, prepared);
    RETURN_IF_EC_NOT_OK(ec);
    if (seed) {
        if (!ValidateGroupStorages(seed->instance_group(), invalid, prepared.backend)) {
            KVCM_LOG_ERROR("Invalid startup quota: %s", invalid.c_str());
            return EC_BADARGS;
        }
        ec = storage_->SaveStartup({Startup::Pending, seed->ToJsonString()});
        RETURN_IF_EC_NOT_OK(ec);
    }
    ec = UpsertRegistryField(kRegistryStorageKey, config.global_unique_name(), &config);
    RETURN_IF_EC_NOT_OK(ec);
    data_storage_manager_->InstallStorage(std::move(prepared));
    return EC_OK;
}

ErrorCode RegistryManager::AddStorage(RequestContext *ctx, const StorageConfig &config) {
    std::unique_lock lock(mutex_);
    const auto &trace_id = ctx->request_id();
    const auto &global_unique_name = config.global_unique_name();
    if (data_storage_manager_->GetStorageConfig(global_unique_name)) {
        return EC_EXIST;
    }
    auto ec = CommitStorage(ctx, config);
    RETURN_IF_EC_NOT_OK_WITH_LOG_S(WARN, ec, "add storage failed");
    PREFIX_LOG_S(INFO, "add storage OK");
    return ec;
}

ErrorCode RegistryManager::EnableStorage(RequestContext *request_context, const std::string &global_unique_name) {
    std::unique_lock lock(mutex_);
    const auto &trace_id = request_context->request_id();
    auto ec = UpdateStorageAvailableStatus(global_unique_name, /*is_available*/ true);
    RETURN_IF_EC_NOT_OK_WITH_LOG_S(WARN, ec, "update storage available status failed");
    ec = data_storage_manager_->EnableStorage(global_unique_name);
    RETURN_IF_EC_NOT_OK_WITH_LOG_S(WARN, ec, "enable storage failed");
    PREFIX_LOG_S(INFO, "enable storage OK");
    return ec;
}

ErrorCode RegistryManager::DisableStorage(RequestContext *request_context, const std::string &global_unique_name) {
    std::unique_lock lock(mutex_);
    const auto &trace_id = request_context->request_id();
    auto ec = UpdateStorageAvailableStatus(global_unique_name, /*is_available*/ false);
    RETURN_IF_EC_NOT_OK_WITH_LOG_S(WARN, ec, "update storage available status failed");
    ec = data_storage_manager_->DisableStorage(global_unique_name);
    RETURN_IF_EC_NOT_OK_WITH_LOG_S(WARN, ec, "disable storage failed");
    PREFIX_LOG_S(INFO, "disable storage OK");
    return ec;
}

ErrorCode RegistryManager::RemoveStorage(RequestContext *request_context, const std::string &global_unique_name) {
    std::unique_lock lock(mutex_);
    const auto &trace_id = request_context->request_id();
    auto ec = DeleteRegistryField(kRegistryStorageKey, global_unique_name);
    RETURN_IF_EC_NOT_OK_WITH_LOG_S(WARN, ec, "delete storage failed");
    ec = data_storage_manager_->UnRegisterStorage(global_unique_name);
    RETURN_IF_EC_NOT_OK_WITH_LOG_S(WARN, ec, "remove storage failed");
    PREFIX_LOG_S(INFO, "remove storage OK");
    return ec;
}

ErrorCode RegistryManager::UpdateStorage(RequestContext *request_context,
                                         const StorageConfig &storage_config,
                                         bool force_update) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    const auto &trace_id = request_context->request_id();
    const auto &global_unique_name = storage_config.global_unique_name();
    auto current = data_storage_manager_->GetStorageConfig(global_unique_name);
    if (!current) {
        return EC_NOENT;
    }
    const auto current_type = current->type();
    if (current_type != storage_config.type() &&
        (IsTairMempoolStorageType(current_type) || IsTairMempoolStorageType(storage_config.type()))) {
        PREFIX_LOG_S(WARN,
                     "update storage rejected: TairMempool storage type is immutable, current type: [%d], requested "
                     "type: [%d]",
                     static_cast<int>(current_type),
                     static_cast<int>(storage_config.type()));
        return EC_BADARGS;
    }
    if (IsTairMempoolStorageType(current_type)) {
        const auto current_spec = std::dynamic_pointer_cast<TairMemPoolStorageSpec>(current->storage_spec());
        const auto requested_spec = std::dynamic_pointer_cast<TairMemPoolStorageSpec>(storage_config.storage_spec());
        if (current_spec == nullptr || requested_spec == nullptr ||
            current_spec->media_type() != requested_spec->media_type()) {
            PREFIX_LOG_S(WARN,
                         "update storage rejected: TairMempool media type is immutable, current media type: [%d], "
                         "requested media type: [%d]",
                         current_spec == nullptr ? -1 : static_cast<int>(current_spec->media_type()),
                         requested_spec == nullptr ? -1 : static_cast<int>(requested_spec->media_type()));
            return EC_BADARGS;
        }
    }
    auto replacement = storage_config;
    replacement.set_is_available(current->is_available());
    auto ec = CommitStorage(request_context, replacement);
    RETURN_IF_EC_NOT_OK_WITH_LOG_S(WARN, ec, "update storage failed");
    PREFIX_LOG_S(INFO, "update storage OK");
    return ec;
}

std::pair<ErrorCode, std::vector<StorageConfig>> RegistryManager::ListStorage(RequestContext *request_context) {
    std::vector<StorageConfig> storages = data_storage_manager_->ListStorageConfig();
    return {EC_OK, storages};
}

ErrorCode RegistryManager::CreateInstanceGroup(RequestContext *request_context,
                                               const InstanceGroup &instance_group,
                                               std::string *validation_error) {
    const auto &trace_id = request_context->request_id();
    const auto &instance_group_name = instance_group.name();
    std::unique_lock lock(mutex_);
    std::string invalid_fields;
    if (instance_group_name.empty() || !instance_group.cache_config() ||
        !instance_group.quota().ValidateRequiredFields(invalid_fields) ||
        !ValidateGroupStorages(instance_group, invalid_fields)) {
        if (validation_error) {
            *validation_error += invalid_fields;
        }
        PREFIX_LOG_G(WARN, "%s", invalid_fields.c_str());
        return EC_BADARGS;
    }
    if (instance_group_configs_.find(instance_group_name) != instance_group_configs_.end()) {
        RETURN_IF_EC_NOT_OK_WITH_LOG_G(WARN, EC_EXIST, "create instance group failed: instance group already existed");
    }
    // Do not overwrite a pending removal destination.
    if (RemovalBlocksGroupChangeUnsafe(instance_group)) {
        RETURN_IF_EC_NOT_OK_WITH_LOG_G(WARN, EC_ERROR, "create instance group failed: instance removal pending");
    }
    std::optional<MetaCacheSizing> sizing;
    if (!ValidateCacheSizingUnsafe(instance_group, sizing, invalid_fields)) {
        if (validation_error) {
            *validation_error += invalid_fields;
        }
        PREFIX_LOG_G(WARN, "%s", invalid_fields.c_str());
        return EC_BADARGS;
    }
    auto next = std::make_shared<InstanceGroup>(instance_group);
    auto ec = UpsertRegistryField(kRegistryGroupKey, instance_group_name, next.get());
    RETURN_IF_EC_NOT_OK_WITH_LOG_G(WARN, ec, "upsert instance group failed");
    BindGroupBudget(*next, sizing, nullptr);
    instance_group_configs_[instance_group_name] = std::move(next);
    PREFIX_LOG_G(INFO, "create instance group OK");
    return EC_OK;
}

ErrorCode RegistryManager::UpdateInstanceGroup(RequestContext *request_context,
                                               const InstanceGroup &instance_group,
                                               int64_t current_version,
                                               std::string *validation_error) {
    const auto &trace_id = request_context->request_id();
    const auto &instance_group_name = instance_group.name();
    std::unique_lock lock(mutex_);
    std::string invalid_fields;
    if (instance_group_name.empty() || !instance_group.cache_config() ||
        !instance_group.quota().ValidateRequiredFields(invalid_fields) ||
        !ValidateGroupStorages(instance_group, invalid_fields)) {
        if (validation_error) {
            *validation_error += invalid_fields;
        }
        PREFIX_LOG_G(WARN, "%s", invalid_fields.c_str());
        return EC_BADARGS;
    }
    auto iter = instance_group_configs_.find(instance_group_name);
    if (iter == instance_group_configs_.end()) {
        RETURN_IF_EC_NOT_OK_WITH_LOG_G(WARN, EC_NOENT, "update instance group failed: instance group not found");
    }
    auto updated = std::make_shared<InstanceGroup>(instance_group);
    if (!updated->has_empty_instance_idle_timeout_seconds()) {
        updated->set_empty_instance_idle_timeout_seconds(iter->second->empty_instance_idle_timeout_seconds());
    }
    // A prepared registration can outlive an unsuccessful open. Never redirect its retry to an unchecked DB.
    const auto prepared = std::any_of(instance_infos_.begin(), instance_infos_.end(), [&](const auto &entry) {
        return entry.second->has_prepared_storage() && entry.second->instance_group_name() == instance_group_name;
    });
    if (prepared && ReplicaDirectory(*iter->second) != ReplicaDirectory(*updated)) {
        if (validation_error) {
            *validation_error += "cannot replace the prepared RocksDB directory of a registered replica";
        }
        return EC_MISMATCH;
    }
    if (RemovalBlocksGroupChangeUnsafe(*iter->second, updated.get())) {
        RETURN_IF_EC_NOT_OK_WITH_LOG_G(WARN, EC_ERROR, "update instance group failed: instance removal pending");
    }
    if (current_version != iter->second->version() || instance_group.version() <= iter->second->version()) {
        // TODO: 定义错误码
        RETURN_IF_EC_NOT_OK_WITH_LOG_G(WARN,
                                       EC_ERROR,
                                       "update instance group failed: instance group version not match, current "
                                       "version in request: %ld, request version: %ld, current version: %ld",
                                       current_version,
                                       instance_group.version(),
                                       iter->second->version());
    }
    std::optional<MetaCacheSizing> sizing;
    if (!ValidateCacheSizingUnsafe(*updated, sizing, invalid_fields, iter->second.get())) {
        if (validation_error) {
            *validation_error += invalid_fields;
        }
        PREFIX_LOG_G(WARN, "%s", invalid_fields.c_str());
        return EC_BADARGS;
    }
    auto ec = UpsertRegistryField(kRegistryGroupKey, instance_group_name, updated.get());
    RETURN_IF_EC_NOT_OK_WITH_LOG_G(WARN, ec, "upsert instance group failed");
    BindGroupBudget(*updated, sizing, iter->second.get());
    iter->second = std::move(updated);
    PREFIX_LOG_G(INFO, "update instance group OK");
    return EC_OK;
}

ErrorCode RegistryManager::RefreshReplicaGroupCapacities(const GroupCatalog &groups) {
    std::unique_lock lock(mutex_);
    if (groups.size() != instance_group_configs_.size()) {
        return EC_MISMATCH;
    }
    struct Resize {
        std::shared_ptr<InstanceGroup> &current;
        std::shared_ptr<InstanceGroup> updated;
        std::optional<MetaCacheSizing> sizing;
        bool shrink;
    };
    std::vector<Resize> changes;
    uint64_t total = 0;
    for (const auto &[name, observed] : groups) {
        auto it = instance_group_configs_.find(name);
        if (it == instance_group_configs_.end() || !observed || observed->name() != name) {
            return EC_MISMATCH;
        }
        auto &current = it->second;
        if (current->ToJsonString() == observed->ToJsonString()) {
            if (current->cache_budget()) {
                total += current->cache_budget()->CapacityBytes();
            }
            continue;
        }
        if (observed->version() <= current->version() || !IsCapacityOnlyUpdate(*current, *observed)) {
            return EC_MISMATCH;
        }
        changes.push_back({current, std::make_shared<InstanceGroup>(*observed), std::nullopt, false});
    }
    for (auto &change : changes) {
        std::string error;
        if (!ValidateCacheSizingUnsafe(*change.updated, change.sizing, error, change.current.get(), total)) {
            KVCM_INTERVAL_LOG_WARN(
                100, "cannot apply replica capacity update for [%s]: %s", change.updated->name().c_str(), error.c_str());
            return EC_BADARGS;
        }
        const auto requested = change.sizing->EffectiveCapacityBytes();
        const auto &budget = change.current->cache_budget();
        change.shrink = budget && requested < budget->CapacityBytes();
        total += requested;
    }
    // Existing indexes observe their shared budgets directly. Release space before granting it to another group.
    for (bool shrink : {true, false}) {
        for (auto &change : changes) {
            if (change.shrink == shrink) {
                BindGroupBudget(*change.updated, change.sizing, change.current.get());
                change.current = std::move(change.updated);
            }
        }
    }
    return EC_OK;
}

ErrorCode RegistryManager::RemoveInstanceGroup(RequestContext *request_context,
                                               const std::string &instance_group_name) {
    const auto &trace_id = request_context->request_id();
    std::unique_lock<std::shared_mutex> lock(mutex_);
    const auto iter = instance_group_configs_.find(instance_group_name);
    if (iter == instance_group_configs_.end()) {
        RETURN_IF_EC_NOT_OK_WITH_LOG_G(WARN, EC_NOENT, "remove instance group failed: instance group not found");
    }
    if (RemovalBlocksGroupChangeUnsafe(*iter->second)) {
        RETURN_IF_EC_NOT_OK_WITH_LOG_G(WARN, EC_ERROR, "remove instance group failed: instances still present");
    }
    for (const auto &[id, info] : instance_infos_) {
        if (info->instance_group_name() == instance_group_name) {
            PREFIX_LOG_G(WARN, "group is referenced by instance [%s]", id.c_str());
            return EC_BADARGS;
        }
    }
    if (iter->second->cache_budget() && iter->second->cache_budget()->HasLiveCaches()) {
        RETURN_IF_EC_NOT_OK_WITH_LOG_G(WARN, EC_ERROR, "remove instance group failed: live indexes still present");
    }
    // delete from storage backend
    auto ec = DeleteRegistryField(kRegistryGroupKey, instance_group_name);
    RETURN_IF_EC_NOT_OK_WITH_LOG_G(WARN, ec, "delete instance group failed");
    instance_group_configs_.erase(iter);
    PREFIX_LOG_G(INFO, "remove instance group OK");
    return EC_OK;
}

std::pair<ErrorCode, std::vector<std::shared_ptr<const InstanceGroup>>>
RegistryManager::ListInstanceGroup(RequestContext *request_context) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    std::vector<std::shared_ptr<const InstanceGroup>> instance_groups;
    for (const auto &pair : instance_group_configs_) {
        instance_groups.emplace_back(pair.second);
    }
    return std::make_pair(ErrorCode::EC_OK, instance_groups);
}

ErrorCode RegistryManager::RegisterInstance(RequestContext *request_context,
                                            const std::string &instance_group,
                                            const std::string &instance_id,
                                            int32_t block_size,
                                            const std::vector<LocationSpecInfo> &location_spec_infos,
                                            const ModelDeployment &model_deployment,
                                            const std::vector<LocationSpecGroup> &location_spec_groups,
                                            int32_t default_query_type,
                                            const std::shared_ptr<const InstanceGroup> &prepared_group) {
    const auto &trace_id = request_context->trace_id();
    std::unique_lock<std::shared_mutex> lock(mutex_);
    if (instance_id.empty() || instance_id == kRegistryStorageKey || instance_id == kRegistryAccountKey ||
        instance_id == kRegistryGroupKey || instance_id == kRegistryInstanceKey) {
        return EC_BADARGS;
    }
    if (removing_instance_infos_.count(instance_id) != 0) {
        request_context->error_tracer()->AddErrorMsg("register instance failed: instance removal pending");
        return EC_ERROR;
    }
    auto instance_group_iter = instance_group_configs_.find(instance_group);
    if (instance_group_iter == instance_group_configs_.end()) {
        request_context->error_tracer()->AddErrorMsg("register instance failed: instance group '" + instance_group +
                                                     "' not found");
        RETURN_IF_EC_NOT_OK_WITH_LOG_I(
            WARN, EC_NOENT, "register instance failed: instance group not found: %s", instance_group.c_str());
    }
    auto it = instance_infos_.find(instance_id);
    if (it != instance_infos_.end()) {
        const auto &existing = it->second;
        auto mismatched = existing->MismatchFields(
            block_size, location_spec_infos, model_deployment, location_spec_groups, default_query_type);
        if (existing->instance_group_name() != instance_group) {
            mismatched.insert(mismatched.begin(), "instance_group_name");
        }
        if (!mismatched.empty()) {
            auto mismatched_str = StringUtil::Join(mismatched, ", ");
            request_context->error_tracer()->AddErrorMsg(
                "register instance failed: instance_id '" + instance_id +
                "' already exists with different configuration, mismatched fields: [" + mismatched_str + "]");
            RETURN_IF_EC_NOT_OK_WITH_LOG_I(WARN,
                                           EC_DUPLICATE_ENTITY,
                                           "register instance failed: duplicate instance, mismatched fields: [%s]",
                                           mismatched_str.c_str());
        }
        return EC_OK;
    }
    // Disk preparation ran without the registry lock. Reject a changed storage binding.
    if (prepared_group && prepared_group != instance_group_iter->second) {
        return EC_MISMATCH;
    }
    auto instance_info = std::make_shared<InstanceInfo>(instance_group_iter->second->global_quota_group_name(),
                                                        instance_group,
                                                        instance_id,
                                                        block_size,
                                                        location_spec_infos,
                                                        model_deployment,
                                                        location_spec_groups,
                                                        default_query_type);
    if (prepared_group) {
        instance_info->BindPreparedStorage();
    }
    // Both APIs enter this critical section. Checking at the caller leaves a
    // race in which ordinary and generic-object instances join the same group.
    const bool is_kv_meta = IsKvMetaInstance(*instance_info);
    const auto conflicts = [&](const auto &existing) {
        return existing && existing->instance_group_name() == instance_group &&
               IsKvMetaInstance(*existing) != is_kv_meta;
    };
    for (const auto &[_, existing] : instance_infos_) {
        if (conflicts(existing)) {
            request_context->error_tracer()->AddErrorMsg("KVMeta requires a dedicated instance group");
            return EC_CONFIG_ERROR;
        }
    }
    // Removal must finish before the group can change kind: background cleanup
    // can still own the old instance's index and storage allocation.
    for (const auto &[_, removing] : removing_instance_infos_) {
        if (conflicts(removing.info)) {
            request_context->error_tracer()->AddErrorMsg("instance group has incompatible removal pending");
            return EC_CONFIG_ERROR;
        }
    }
    std::string sizing_error;
    if (!PrepareInstanceBudgetUnsafe(*instance_group_iter->second, *instance_info, sizing_error)) {
        PREFIX_LOG_I(ERROR, "registration rejected: %s", sizing_error.c_str());
        request_context->error_tracer()->AddErrorMsg(sizing_error);
        return EC_BADARGS;
    }
    // Keep the full info out of the shared instance index.
    auto ec = storage_->RegisterInstance(kRegistryInstanceKey, instance_id, instance_info->ToJsonString());
    if (ec != EC_OK) {
        request_context->error_tracer()->AddErrorMsg(
            "register instance failed: failed to persist instance info or index to storage backend");
    }
    RETURN_IF_EC_NOT_OK_WITH_LOG_I(WARN, ec, "save instance info or index failed");
    // TODO: add quota_group_name
    instance_infos_[instance_id] = instance_info;
    PREFIX_LOG_I(INFO, "register instance OK");
    return EC_OK;
}

ErrorCode RegistryManager::RemoveInstance(RequestContext *request_context,
                                          const std::string &instance_group,
                                          const std::string &instance_id) {
    const auto &trace_id = request_context->trace_id();
    std::unique_lock<std::shared_mutex> lock(mutex_);
    const auto active = instance_infos_.find(instance_id);
    if (active == instance_infos_.end()) {
        // TODO: 添加错误码
        RETURN_IF_EC_NOT_OK_WITH_LOG_I(
            WARN, EC_NOENT, "remove instance failed: instance not found, group: %s", instance_group.c_str());
    }
    // first, delete instance id from instance key
    auto ec = DeleteRegistryField(kRegistryInstanceKey, instance_id);
    RETURN_IF_EC_NOT_OK_WITH_LOG_I(WARN, ec, "delete instance id failed");
    ec = DeleteRegistryField(instance_id, instance_id);
    RETURN_IF_EC_NOT_OK_WITH_LOG_I(WARN, ec, "delete instance info failed");
    instance_infos_.erase(instance_id);
    PREFIX_LOG_I(INFO, "remove instance OK");
    return EC_OK;
}

ErrorCode RegistryManager::BeginRemoveInstance(RequestContext * /*request_context*/, const std::string &instance_id) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    return BeginRemoveInstanceUnsafe(instance_id, {});
}

ErrorCode RegistryManager::BeginIdleInstanceRemoval(const std::shared_ptr<const InstanceInfo> &expected_instance,
                                                    const std::shared_ptr<const InstanceGroup> &expected_group,
                                                    const std::string &removal_id) {
    std::unique_lock lock(mutex_);
    const auto &id = expected_instance->instance_id();
    const auto instance = instance_infos_.find(id);
    const auto group = instance_group_configs_.find(expected_instance->instance_group_name());
    if (instance == instance_infos_.end() || instance->second != expected_instance ||
        group == instance_group_configs_.end() || group->second != expected_group ||
        expected_group->empty_instance_idle_timeout_seconds() <= 0) {
        return EC_MISMATCH;
    }
    return BeginRemoveInstanceUnsafe(id, removal_id);
}

std::vector<RegistryManager::IdleReclaimCandidate> RegistryManager::ListIdleReclaimCandidates() const {
    std::shared_lock lock(mutex_);
    // The default configuration should not walk every instance on each tick.
    if (std::none_of(instance_group_configs_.begin(), instance_group_configs_.end(), [](const auto &entry) {
            return entry.second->empty_instance_idle_timeout_seconds() > 0;
        })) {
        return {};
    }
    std::vector<IdleReclaimCandidate> candidates;
    for (const auto &[id, instance] : instance_infos_) {
        const auto group = instance_group_configs_.find(instance->instance_group_name());
        if (group != instance_group_configs_.end() && group->second->empty_instance_idle_timeout_seconds() > 0 &&
            !IsKvMetaInstance(*instance)) {
            candidates.emplace_back(instance, group->second);
        }
    }
    return candidates;
}

ErrorCode RegistryManager::BeginRemoveInstanceUnsafe(const std::string &instance_id,
                                                     const std::string &idle_removal_id) {
    auto pending = removing_instance_infos_.find(instance_id);
    if (pending == removing_instance_infos_.end()) {
        const auto active = instance_infos_.find(instance_id);
        if (active == instance_infos_.end()) {
            return EC_NOENT;
        }
        auto removing_info = std::make_shared<InstanceInfo>(*active->second);
        removing_info->set_state(InstanceInfo::State::kDeleting);
        removing_info->set_idle_removal_id(idle_removal_id);
        removing_instance_infos_[instance_id] = {std::move(removing_info)};
        instance_infos_.erase(active);
        pending = removing_instance_infos_.find(instance_id);
    }
    if (pending->second.retired) {
        return EC_OK;
    }
    return UpsertRegistryField(instance_id, instance_id, pending->second.info.get());
}

ErrorCode RegistryManager::CompleteRemoveInstance(const std::string &instance_id) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    const auto pending = removing_instance_infos_.find(instance_id);
    if (pending == removing_instance_infos_.end()) {
        return EC_NOENT;
    }
    pending->second.retired = true;
    // Keep a small terminal marker until both registry records are gone.
    ErrorCode ec = storage_->UpsertField(kRegistryInstanceKey, instance_id, instance_id + kRegistryRetiredSuffix);
    if (ec != EC_OK) {
        return ec;
    }
    if (track_replica_retirements_) {
        // Nacos atomically replaces the detail with the terminal marker.
        pending_retirements_.push_back(instance_id);
        removing_instance_infos_.erase(instance_id);
        return EC_OK;
    }
    ec = DeleteRegistryField(instance_id, instance_id);
    if (ec != EC_OK) {
        return ec;
    }
    ec = DeleteRegistryField(kRegistryInstanceKey, instance_id);
    if (ec != EC_OK) {
        return ec;
    }
    removing_instance_infos_.erase(instance_id);
    return EC_OK;
}

bool RegistryManager::CanRetainReplicaHistoryOnRemoval(const std::string &instance_id) const {
    std::shared_lock lock(mutex_);
    return track_replica_retirements_ && !instance_infos_.empty() && removing_instance_infos_.count(instance_id);
}

bool RegistryManager::IsInstanceRemovalRetired(const std::string &instance_id) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    const auto pending = removing_instance_infos_.find(instance_id);
    return pending != removing_instance_infos_.end() && pending->second.retired;
}

std::shared_ptr<const InstanceInfo> RegistryManager::GetRemovingInstanceInfo(const std::string &instance_id) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    const auto it = removing_instance_infos_.find(instance_id);
    return it == removing_instance_infos_.end() ? nullptr : it->second.info;
}

std::vector<std::shared_ptr<const InstanceInfo>> RegistryManager::ListRemovingInstanceInfos() const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    std::vector<std::shared_ptr<const InstanceInfo>> result;
    result.reserve(removing_instance_infos_.size());
    for (const auto &[id, entry] : removing_instance_infos_) {
        result.push_back(entry.info);
    }
    return result;
}

bool RegistryManager::RemovalBlocksGroupChangeUnsafe(const InstanceGroup &current, const InstanceGroup *updated) const {
    bool pending = false;
    for (const auto &[id, entry] : removing_instance_infos_) {
        if (entry.info->instance_group_name() != current.name()) {
            continue;
        }
        // A recovered deletion may need a smaller capacity before it can open its index for cleanup.
        // Once any removal has a binding, preserve it through retirement and registry cleanup.
        if (!updated || entry.retired || entry.info->has_index_binding()) {
            return true;
        }
        pending = true;
    }
    return pending && !IsCapacityOnlyUpdate(current, *updated);
}

std::pair<ErrorCode, std::shared_ptr<const InstanceGroup>>
RegistryManager::GetInstanceGroup(RequestContext *request_context, const std::string &instance_group_name) {
    const auto &trace_id = request_context->request_id();
    std::shared_lock<std::shared_mutex> lock(mutex_);
    auto iter = instance_group_configs_.find(instance_group_name);
    if (iter == instance_group_configs_.end()) {
        PREFIX_LOG_G(WARN, "get instance group failed: instance group not found");
        return {EC_NOENT, nullptr};
    }
    std::shared_ptr<const InstanceGroup> instance_group = iter->second;
    return {EC_OK, instance_group};
}

ErrorCode RegistryManager::PrepareIndexCreation(RequestContext *request_context,
                                                const std::string &instance_id,
                                                InstanceInfoConstPtr &instance,
                                                std::shared_ptr<const InstanceGroup> &group,
                                                bool removing) {
    std::unique_lock lock(mutex_);
    const auto active = instance_infos_.find(instance_id);
    const auto pending = removing_instance_infos_.find(instance_id);
    if (removing ? pending == removing_instance_infos_.end() || pending->second.retired
                 : active == instance_infos_.end()) {
        request_context->error_tracer()->AddErrorMsg("instance not registered for index creation");
        return EC_ERROR;
    }
    auto &current = removing ? pending->second.info : active->second;
    const auto it = instance_group_configs_.find(current->instance_group_name());
    if (it == instance_group_configs_.end() || !it->second->cache_config()) {
        request_context->error_tracer()->AddErrorMsg("instance group cache config unavailable");
        return EC_ERROR;
    }
    group = it->second;
    if (!group->cache_config()->meta_indexer_config()) {
        request_context->error_tracer()->AddErrorMsg("missing index config");
        return EC_ERROR;
    }
    if (!current->has_index_binding()) {
        // Retry against the current group, under the same budget lock as a new registration.
        auto retry = std::make_shared<InstanceInfo>(*current);
        std::string error;
        if (!PrepareInstanceBudgetUnsafe(*group, *retry, error)) {
            request_context->error_tracer()->AddErrorMsg(error);
            return EC_BADARGS;
        }
        current = std::move(retry);
    }
    instance = current;
    return EC_OK;
}

void RegistryManager::ReleaseFailedIndex(const InstanceInfoConstPtr &instance) {
    std::unique_lock lock(mutex_);
    const auto &id = instance->instance_id();
    const auto active = instance_infos_.find(id);
    const auto pending = removing_instance_infos_.find(id);
    if (active == instance_infos_.end() && pending == removing_instance_infos_.end()) {
        return;
    }
    auto &current = active != instance_infos_.end() ? active->second : pending->second.info;
    if (current != instance) {
        return;
    }
    // Readers may still hold the old snapshot. Never mutate it in place.
    auto failed = std::make_shared<InstanceInfo>(*current);
    failed->set_cache_budget(nullptr);
    current = std::move(failed);
}

InstanceInfoConstPtr RegistryManager::GetInstanceInfo(RequestContext *request_context, const std::string &instance_id) {
    const auto &trace_id = request_context->trace_id();
    std::shared_lock<std::shared_mutex> lock(mutex_);
    auto it = instance_infos_.find(instance_id);
    if (it != instance_infos_.end()) {
        return it->second;
    }
    PREFIX_LOG_I(WARN, "instance not found");
    return nullptr;
}

std::pair<ErrorCode, std::vector<InstanceInfoConstPtr>>
RegistryManager::ListInstanceInfo(RequestContext *request_context, const std::string &instance_group) {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    std::vector<InstanceInfoConstPtr> instances;
    for (auto &instance : instance_infos_) {
        if (instance.second->instance_group_name() == instance_group) {
            instances.push_back(instance.second);
        }
    }
    return {EC_OK, instances};
}

ErrorCode RegistryManager::AddAccount(RequestContext *request_context,
                                      const std::string &user_name,
                                      const std::string &password,
                                      const AccountRole &role) {
    const auto &trace_id = request_context->request_id();
    std::unique_lock<std::shared_mutex> lock(mutex_);
    if (user_name.empty() || (role != AccountRole::ROLE_USER && role != AccountRole::ROLE_ADMIN)) {
        return EC_BADARGS;
    }
    if (accounts_.find(user_name) != accounts_.end()) {
        RETURN_IF_EC_NOT_OK_WITH_LOG_A(WARN, EC_EXIST, "add account failed: account already existed");
    }
    std::shared_ptr<Account> account = std::make_shared<Account>(user_name, password, role);
    auto ec = UpsertRegistryField(kRegistryAccountKey, user_name, account.get());
    RETURN_IF_EC_NOT_OK_WITH_LOG_A(WARN, ec, "upsert account failed");
    accounts_[user_name] = account;
    PREFIX_LOG_A(INFO, "add account OK");
    return EC_OK;
}

ErrorCode RegistryManager::DeleteAccount(RequestContext *request_context, const std::string &user_name) {
    const auto &trace_id = request_context->request_id();
    std::unique_lock<std::shared_mutex> lock(mutex_);
    if (accounts_.find(user_name) == accounts_.end()) {
        RETURN_IF_EC_NOT_OK_WITH_LOG_A(WARN, EC_NOENT, "delete account failed: account not found");
    }
    auto ec = DeleteRegistryField(kRegistryAccountKey, user_name);
    RETURN_IF_EC_NOT_OK_WITH_LOG_A(WARN, ec, "delete account failed");
    accounts_.erase(user_name);
    PREFIX_LOG_A(INFO, "delete account OK");
    return EC_OK;
}

std::pair<ErrorCode, std::vector<std::shared_ptr<const Account>>>
RegistryManager::ListAccount(RequestContext *request_context) {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    std::vector<std::shared_ptr<const Account>> accounts;
    for (auto &account : accounts_) {
        accounts.push_back(account.second);
    }
    return {EC_OK, accounts};
}

std::pair<ErrorCode, std::string> RegistryManager::GenConfigSnapshot(RequestContext *request_context) {
    return {EC_UNIMPLEMENTED, ""};
}

ErrorCode RegistryManager::LoadConfigSnapshot(RequestContext *request_context, const std::string &config_snapshot) {
    return EC_UNIMPLEMENTED;
}

CacheConfigConstPtr RegistryManager::GetCacheConfig(const std::string &instance_group) {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    auto it = instance_group_configs_.find(instance_group);
    if (it != instance_group_configs_.end()) {
        return it->second->cache_config();
    }
    return nullptr;
}

std::shared_ptr<const InstanceGroup>
RegistryManager::GetInstanceGroupConfig(const std::string &instance_group_name) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    auto it = instance_group_configs_.find(instance_group_name);
    if (it != instance_group_configs_.end()) {
        return it->second;
    }
    return nullptr;
}

std::shared_ptr<DataStorageManager> RegistryManager::data_storage_manager() const { return data_storage_manager_; }

ErrorCode
RegistryManager::UpsertRegistryField(const std::string &key, const std::string &id, const Jsonizable *jsonizable) {
    const ErrorCode ec = storage_->UpsertField(key, id, jsonizable ? jsonizable->ToJsonString() : id);
    if (ec != EC_OK) {
        KVCM_LOG_ERROR("Upsert %s to storage backend failed, id[%s], ec[%d]", key.c_str(), id.c_str(), ec);
        return ec;
    }
    return EC_OK;
}

ErrorCode RegistryManager::DeleteRegistryField(const std::string &key, const std::string &id) {
    const ErrorCode ec = storage_->DeleteField(key, id);
    if (ec != EC_OK) {
        KVCM_LOG_ERROR("Delete field in %s from storage backend failed, id[%s], ec[%d]", key.c_str(), id.c_str(), ec);
        return ec;
    }
    return EC_OK;
}

ErrorCode RegistryManager::UpdateStorageAvailableStatus(const std::string &global_unique_name, bool is_available) {
    auto config = data_storage_manager_->GetStorageConfig(global_unique_name);
    if (!config) {
        KVCM_LOG_ERROR("get storage backend failed, name: %s not exist", global_unique_name.c_str());
        return EC_NOENT;
    }
    config->set_is_available(is_available);
    return UpsertRegistryField(kRegistryStorageKey, global_unique_name, &*config);
}

static ErrorCode DecodeAccounts(const RegistryStorageBackend::Fields &fields,
                                std::unordered_map<std::string, std::shared_ptr<Account>> &users) {
    for (const auto &[name, value] : fields) {
        auto account = std::make_shared<Account>();
        if (name.empty() || !account->FromJsonString(value) || account->user_name() != name ||
            (account->role() != AccountRole::ROLE_USER && account->role() != AccountRole::ROLE_ADMIN)) {
            KVCM_LOG_ERROR("Invalid account [%s]", name.c_str());
            return EC_CONFIG_ERROR;
        }
        users.emplace(name, std::move(account));
    }
    return EC_OK;
}

ErrorCode RegistryManager::Restore(const RegistryStorageBackend::Snapshot &snapshot) {
    // Validate the complete registry before opening resources or publishing any record.
    std::vector<StorageConfig> configs;
    decltype(accounts_) users;
    decltype(instance_group_configs_) group_configs;
    decltype(instance_infos_) instances;
    decltype(removing_instance_infos_) removing;
    for (const auto &[name, value] : snapshot.storages) {
        auto &config = configs.emplace_back();
        std::string invalid;
        if (!config.FromJsonString(value) || config.global_unique_name() != name ||
            !config.ValidateRequiredFields(invalid)) {
            KVCM_LOG_ERROR("Invalid registry storage=[%s] fields=[%s]", name.c_str(), invalid.c_str());
            return EC_CONFIG_ERROR;
        }
    }
    const auto account_ec = DecodeAccounts(snapshot.accounts, users);
    RETURN_IF_EC_NOT_OK(account_ec);
    uint64_t restored_bytes = 0;
    for (const auto &[name, value] : snapshot.groups) {
        auto group = std::make_shared<InstanceGroup>();
        std::string invalid;
        if (name.empty() || !group->FromJsonString(value) || group->name() != name || !group->cache_config() ||
            !group->quota().ValidateRequiredFields(invalid)) {
            KVCM_LOG_ERROR("Invalid registry group=[%s] fields=[%s]", name.c_str(), invalid.c_str());
            return EC_CONFIG_ERROR;
        }
        std::optional<MetaCacheSizing> sizing;
        if (!ValidateCacheSizingUnsafe(*group, sizing, invalid, nullptr, restored_bytes)) {
            KVCM_LOG_ERROR("Invalid registry group budget=[%s] error=[%s]", name.c_str(), invalid.c_str());
            return EC_CONFIG_ERROR;
        }
        BindGroupBudget(*group, sizing, nullptr);
        if (sizing) {
            restored_bytes += sizing->EffectiveCapacityBytes();
        }
        group_configs.emplace(name, std::move(group));
    }
    for (const auto &[id, value] : snapshot.instances) {
        auto info = std::make_shared<InstanceInfo>();
        if (!info->FromJsonString(value) || info->instance_id() != id ||
            !group_configs.count(info->instance_group_name())) {
            KVCM_LOG_ERROR("Invalid instance or missing group id=[%s] group=[%s]",
                           id.c_str(),
                           info->instance_group_name().c_str());
            return EC_CONFIG_ERROR;
        }
        if (info->state() == InstanceInfo::State::kDeleting) {
            removing[id].info = std::move(info);
        } else {
            std::string error;
            if (!PrepareInstanceBudgetUnsafe(*group_configs.at(info->instance_group_name()), *info, error)) {
                KVCM_LOG_ERROR("Invalid index for instance=[%s] error=[%s]", id.c_str(), error.c_str());
                return EC_CONFIG_ERROR;
            }
            instances.emplace(id, std::move(info));
        }
    }
    for (const auto &id : snapshot.retired) {
        auto ec = DeleteRegistryField(id, id);
        RETURN_IF_EC_NOT_OK(ec);
        ec = DeleteRegistryField(kRegistryInstanceKey, id);
        RETURN_IF_EC_NOT_OK(ec);
    }

    data_storage_manager_->RestoreStorages(configs);
    accounts_.swap(users);
    instance_group_configs_.swap(group_configs);
    instance_infos_.swap(instances);
    removing_instance_infos_.swap(removing);
    return EC_OK;
}

static bool ReplicaSnapshotReady(const RegistryStorageBackend::Snapshot &snapshot, bool allow_retired) {
    return snapshot.startup.state != RegistryStorageBackend::Startup::Pending &&
           (snapshot.retired.empty() || (allow_retired && !snapshot.instances.empty()));
}

ErrorCode RegistryManager::ReadReplicaSnapshot(RegistryStorageBackend::Snapshot &snapshot) const {
    if (!storage_) {
        return EC_CONFIG_ERROR;
    }
    // Nacos LoadAll claims each bucket for a new writer. Standby polling must be read-only.
    auto *nacos = dynamic_cast<RegistryNacosBackend *>(storage_.get());
    const auto ec = nacos ? nacos->ReadSnapshot(snapshot) : storage_->LoadAll({}, snapshot);
    RETURN_IF_EC_NOT_OK(ec);
    return ReplicaSnapshotReady(snapshot, nacos != nullptr) ? EC_OK : EC_MISMATCH;
}

ErrorCode RegistryManager::LoadStandbyRegistry() {
    std::unique_lock lock(mutex_);
    RegistryStorageBackend::Snapshot snapshot;
    auto ec = ReadReplicaSnapshot(snapshot);
    RETURN_IF_EC_NOT_OK(ec);
    // An empty observer may refresh after the first primary seeds the shared registry.
    // A populated standby must go through coordinated cleanup before replacing its storage.
    if (IsRecoverComplete() && (!instance_infos_.empty() || !removing_instance_infos_.empty())) {
        return EC_EXIST;
    }
    recover_complete_.store(false);
    if (!data_storage_manager_->ListStorageConfig().empty()) {
        const auto cleaned = data_storage_manager_->DoCleanup();
        RETURN_IF_EC_NOT_OK(cleaned);
    }
    // Retired entries are already excluded from the Nacos instance catalog. A standby
    // can load the survivors, but must never perform Restore's writer-only cleanup.
    snapshot.retired.clear();
    ec = Restore(snapshot);
    recover_complete_.store(ec == EC_OK);
    return ec;
}

static bool CompatibleSeed(const RegistryStorageBackend::Snapshot &snapshot, const StartupConfig &seed) {
    using Startup = RegistryStorageBackend::Startup;
    if (!snapshot.instances.empty() || !snapshot.accounts.empty() || !snapshot.retired.empty()) {
        return false;
    }
    if (snapshot.startup.state == Startup::Empty) {
        return snapshot.storages.empty() && snapshot.groups.empty();
    }
    const auto &storage = seed.storage_config();
    const auto &group = seed.instance_group();
    const bool has_storage = snapshot.storages == RegistryStorageBackend::Fields{
        {storage.global_unique_name(), storage.ToJsonString()}};
    const bool has_group = snapshot.groups == RegistryStorageBackend::Fields{{group.name(), group.ToJsonString()}};
    if (snapshot.startup.state == Startup::Pending) {
        return snapshot.startup.seed == seed.ToJsonString() && (snapshot.storages.empty() || has_storage) &&
               (snapshot.groups.empty() || (has_storage && has_group));
    }
    // InstallSeed writes Complete just before the bootstrap instance registration.
    return has_storage && has_group;
}

bool RegistryManager::CanResumeReplicaSeed(const StartupConfig &seed) const {
    auto *nacos = dynamic_cast<RegistryNacosBackend *>(storage_.get());
    RegistryStorageBackend::Snapshot snapshot;
    return nacos && nacos->ReadBootstrapSnapshot(snapshot) == EC_OK && CompatibleSeed(snapshot, seed);
}

ErrorCode RegistryManager::PreflightReplicaStorage(const StartupConfig &seed) const {
    RequestContext context("replica-seed-preflight");
    DataStorageManager::PreparedStorage prepared;
    const auto ec = data_storage_manager_->PrepareStorage(&context, seed.storage_config(), prepared);
    RETURN_IF_EC_NOT_OK(ec);
    std::string error;
    return ValidateGroupStorages(seed.instance_group(), error, prepared.backend) ? EC_OK : EC_BADARGS;
}

static bool MatchesReplicaDelete(const InstanceInfo &active, const InstanceInfo &intent) {
    auto expected = active;
    expected.set_state(InstanceInfo::State::kDeleting);
    expected.set_idle_removal_id(intent.idle_removal_id());
    return expected.ToJsonString() == intent.ToJsonString();
}

RegistryManager::ReplicaActivation::~ReplicaActivation() {
    if (!registry_) {
        return;
    }
    // Only undo local filtering. Persisted delete intents and previously quarantined copies stay intact.
    std::unique_lock lock(registry_->mutex_);
    for (const auto &[id, info] : removed_) {
        registry_->removing_instance_infos_.erase(id);
    }
    registry_->instance_infos_.merge(removed_);
}

ErrorCode RegistryManager::ActivateReplica(LeaseTerm lease,
                                           const StartupConfig *seed,
                                           std::vector<std::string> *retired,
                                           bool resume_seed,
                                           ReplicaActivation *activation) {
    if (activation && (activation->registry_ || !activation->removed_.empty())) {
        return EC_BADARGS;
    }
    if (retired) {
        retired->clear();
    }
    auto *nacos = dynamic_cast<RegistryNacosBackend *>(storage_.get());
    if ((resume_seed ? !seed || !nacos : !IsRecoverComplete()) || !lease.IsValid() || (nacos && !lease.IsBound())) {
        return EC_MISMATCH;
    }
    // Hot adoption already checks the catalog. Do not reopen storage underneath its live index.
    if (!seed && !nacos) {
        return EC_OK;
    }
    RegistryStorageBackend::Snapshot snapshot;
    // Only an explicit bootstrap seed may initialize the Nacos registry. With an existing catalog,
    // fence delayed writes from the previous owner before validating the replica.
    auto ec = seed ? storage_->LoadAll(lease, snapshot) : nacos->ClaimExisting(lease, snapshot);
    RETURN_IF_EC_NOT_OK(ec);
    if (!lease.IsValid() || (!resume_seed && !ReplicaSnapshotReady(snapshot, nacos && !seed && retired))) {
        return EC_MISMATCH;
    }
    if (seed) {
        if ((!resume_seed && snapshot.startup.state != Startup::Empty) || !CompatibleSeed(snapshot, *seed)) {
            return EC_MISMATCH;
        }
        ec = InstallSeed(*seed, snapshot.startup.state != Startup::Empty);
        RETURN_IF_EC_NOT_OK(ec);
        recover_complete_.store(lease.IsValid());
    } else {
        // Accounts may have changed independently since the standby last read the catalog.
        decltype(accounts_) users;
        ec = DecodeAccounts(snapshot.accounts, users);
        RETURN_IF_EC_NOT_OK(ec);
        std::unique_lock lock(mutex_);
        if (!lease.IsValid()) {
            return EC_MISMATCH;
        }
        // Keep the durable intent and the exact registration for a retry of RemoveInstance.
        // A pending delete must neither resurrect an instance nor block unrelated hot copies.
        decltype(removing_instance_infos_) deleting;
        for (const auto &[id, json] : snapshot.instances) {
            auto info = std::make_shared<InstanceInfo>();
            if (!info->FromJsonString(json) || info->instance_id() != id) {
                return EC_MISMATCH;
            }
            if (info->state() != InstanceInfo::State::kDeleting) {
                continue;
            }
            const auto active = instance_infos_.find(id);
            const auto pending = removing_instance_infos_.find(id);
            if (!retired || !snapshot.groups.count(info->instance_group_name()) || IsKvMetaInstance(*info)) {
                return EC_MISMATCH;
            }
            if (active != instance_infos_.end()) {
                if (!MatchesReplicaDelete(*active->second, *info)) {
                    return EC_MISMATCH;
                }
                info->set_cache_budget(active->second->cache_budget());
            } else if (pending == removing_instance_infos_.end() || pending->second.retired ||
                       pending->second.info->ToJsonString() != info->ToJsonString()) {
                return EC_MISMATCH;
            } else {
                info = pending->second.info;
            }
            deleting.emplace(id, RemovingInstanceEntry{std::move(info)});
        }
        if (!deleting.empty() && deleting.size() == snapshot.instances.size()) {
            return EC_MISMATCH;
        }
        // A standby can miss the entire lifetime of a terminal marker after switching sources.
        std::vector<std::string> missing;
        for (const auto &[id, entry] : removing_instance_infos_) {
            const auto &markers = snapshot.retired;
            if (deleting.count(id) || std::find(markers.begin(), markers.end(), id) != markers.end()) {
                continue;
            }
            if (!activation || !retired || snapshot.instances.empty() || snapshot.instances.count(id)) {
                return EC_MISMATCH;
            }
            missing.push_back(id);
        }
        if (activation) {
            activation->missing_deletes_.swap(missing);
            activation->removed_.reserve(deleting.size());
            activation->registry_ = this;
        }
        for (const auto &[id, entry] : deleting) {
            auto node = instance_infos_.extract(id);
            if (activation && !node.empty()) {
                activation->removed_.insert(std::move(node));
            }
        }
        removing_instance_infos_.swap(deleting);
        if (track_replica_retirements_) {
            pending_retirements_.assign(snapshot.retired.begin(), snapshot.retired.end());
        }
        if (retired) {
            retired->swap(snapshot.retired);
        }
        accounts_.swap(users);
    }
    return lease.IsValid() ? EC_OK : EC_MISMATCH;
}

std::vector<std::string> RegistryManager::ReplicaRetirements() const {
    std::shared_lock lock(mutex_);
    return {pending_retirements_.begin(), pending_retirements_.end()};
}

void RegistryManager::DrainReplicaRetirement(LeaseTerm lease,
                                             const std::function<bool(const std::string &)> &has_stream) {
    if (!track_replica_retirements_) {
        return;
    }
    // The caller observed an empty fallback roster in this serving term. Bound each tick to one CAS.
    std::unique_lock lock(mutex_, std::try_to_lock);
    if (!lock.owns_lock() || pending_retirements_.empty()) {
        return;
    }
    const auto id = pending_retirements_.front();
    if (!instance_infos_.empty() && has_stream(id)) {
        // Keep proof of retirement while a peer can still carry this stream.
        pending_retirements_.push_back(id);
        pending_retirements_.pop_front();
        return;
    }
    lock.unlock();
    if (FinishReplicaRetirements(lease, {id}) == EC_OK) {
        lock.lock();
        if (lease.IsValid() && !pending_retirements_.empty() && pending_retirements_.front() == id) {
            pending_retirements_.pop_front();
        }
    }
}

ErrorCode RegistryManager::AppendStandbyInstances(const InstanceCatalog &instances) {
    std::unique_lock lock(mutex_);
    decltype(instance_infos_) added;
    for (const auto &[id, info] : instances) {
        if (instance_infos_.count(id)) {
            continue;
        }
        const auto group = instance_group_configs_.find(info->instance_group_name());
        if (group == instance_group_configs_.end() || removing_instance_infos_.count(id)) {
            return EC_MISMATCH;
        }
        auto instance = std::make_shared<InstanceInfo>(*info);
        std::string error;
        if (!PrepareInstanceBudgetUnsafe(*group->second, *instance, error)) {
            KVCM_LOG_WARN("Invalid index for new replica instance [%s]: %s", id.c_str(), error.c_str());
            return EC_CONFIG_ERROR;
        }
        added.emplace(id, std::move(instance));
    }
    instance_infos_.merge(added);
    return EC_OK;
}

void RegistryManager::TrackReplicaDeletes(const InstanceCatalog &deleting) {
    std::unique_lock lock(mutex_);
    for (const auto &[id, intent] : deleting) {
        if (instance_infos_.erase(id)) {
            removing_instance_infos_.emplace(id, RemovingInstanceEntry{std::make_shared<InstanceInfo>(*intent)});
        }
    }
}

void RegistryManager::DiscardRetired(const std::vector<std::string> &retired) {
    std::unique_lock lock(mutex_);
    for (const auto &id : retired) {
        instance_infos_.erase(id);
        removing_instance_infos_.erase(id);
    }
}

ErrorCode RegistryManager::FinishReplicaRetirements(LeaseTerm lease, const std::vector<std::string> &retired) {
    auto *nacos = dynamic_cast<RegistryNacosBackend *>(storage_.get());
    if (!nacos || !lease.IsBound() || !lease.IsValid()) {
        return EC_MISMATCH;
    }
    for (const auto &id : retired) {
        const auto ec = nacos->ClearRetired(id);
        RETURN_IF_EC_NOT_OK(ec);
    }
    return lease.IsValid() ? EC_OK : EC_MISMATCH;
}

ErrorCode RegistryManager::ReadPersistentInstanceCatalog(InstanceCatalog &instances,
                                                         GroupCatalog &groups,
                                                         std::map<std::string, StorageConfig> *storages,
                                                         std::vector<std::string> *retired,
                                                         InstanceCatalog *deleting) const {
    instances.clear();
    groups.clear();
    if (deleting) {
        deleting->clear();
    }
    if (retired) {
        retired->clear();
    }
    if (storages) {
        storages->clear();
    }
    std::shared_lock lock(mutex_);
    RegistryStorageBackend::Snapshot snapshot;
    const auto ec = ReadReplicaSnapshot(snapshot);
    RETURN_IF_EC_NOT_OK(ec);
    InstanceCatalog fresh_instances, fresh_deleting;
    GroupCatalog fresh_groups;
    std::map<std::string, StorageConfig> fresh_storages;
    for (const auto &[id, json] : snapshot.groups) {
        auto group = std::make_shared<InstanceGroup>();
        if (!group->FromJsonString(json) || group->name() != id) {
            return EC_CORRUPTION;
        }
        fresh_groups.emplace(id, std::move(group));
    }
    for (const auto &[id, json] : snapshot.instances) {
        auto instance = std::make_shared<InstanceInfo>();
        if (!instance->FromJsonString(json) || instance->instance_id() != id ||
            fresh_groups.find(instance->instance_group_name()) == fresh_groups.end()) {
            return EC_MISMATCH;
        }
        if (instance->state() == InstanceInfo::State::kDeleting) {
            if (!dynamic_cast<RegistryNacosBackend *>(storage_.get()) || IsKvMetaInstance(*instance)) {
                return EC_MISMATCH;
            }
            const auto active = instance_infos_.find(id);
            const auto pending = removing_instance_infos_.find(id);
            if (deleting && active != instance_infos_.end()) {
                if (!MatchesReplicaDelete(*active->second, *instance)) {
                    return EC_MISMATCH;
                }
                instance->set_cache_budget(active->second->cache_budget());
            } else if (pending == removing_instance_infos_.end() || pending->second.retired ||
                       pending->second.info->ToJsonString() != instance->ToJsonString()) {
                return EC_MISMATCH;
            }
            if (deleting) {
                fresh_deleting.emplace(id, std::move(instance));
            }
            continue;
        }
        fresh_instances.emplace(id, std::move(instance));
    }
    if (storages) {
        for (const auto &[id, json] : snapshot.storages) {
            StorageConfig config;
            if (!config.FromJsonString(json) || config.global_unique_name() != id) {
                return EC_CORRUPTION;
            }
            fresh_storages.emplace(id, std::move(config));
        }
    }
    instances.swap(fresh_instances);
    groups.swap(fresh_groups);
    if (deleting) {
        deleting->swap(fresh_deleting);
    }
    if (storages) {
        storages->swap(fresh_storages);
    }
    if (retired) {
        retired->swap(snapshot.retired);
    }
    return EC_OK;
}

bool RegistryManager::IsRecoverComplete() const { return recover_complete_.load(); }

bool RegistryManager::HasRedisRegistry() const {
    return dynamic_cast<RegistryRedisBackend *>(storage_.get()) != nullptr;
}

ErrorCode RegistryManager::Bootstrap(const RegistryStorageBackend::Snapshot &snapshot, const std::string &file) {
    const auto &startup = snapshot.startup;
    if (startup.state == Startup::Complete) {
        return EC_OK;
    }
    const bool resume = startup.state == Startup::Pending;
    // An unmarked, valid legacy registry is authoritative, even if an
    // administrator removed either or both of the original seed records.
    if (!resume && (!snapshot.storages.empty() || !snapshot.groups.empty() || !snapshot.accounts.empty() ||
                    !snapshot.instances.empty() || !snapshot.retired.empty())) {
        return storage_->SaveStartup({Startup::Complete, {}});
    }
    // Environment bootstrap creates its own group after the admin service starts.
    // Only skip the implicit seed on a fresh registry, never a pending or explicit seed.
    if (!resume && file.empty() && HasEnvironmentBootstrap()) {
        return storage_->SaveStartup({Startup::Complete, {}});
    }
    StartupConfig config;
    if (!(resume ? config.FromJsonString(startup.seed) : config.Load(file))) {
        if (resume) {
            KVCM_LOG_ERROR("Invalid pending registry seed, bytes=%zu", startup.seed.size());
        }
        return EC_CONFIG_ERROR;
    }
    return InstallSeed(config, resume);
}

bool RegistryManager::ValidateReplicaSeed(const StartupConfig &seed) const {
    return !dynamic_cast<const RegistryNacosBackend *>(storage_.get()) ||
           RegistryNacosBackend::CheckSeed(seed.ToJsonString(), seed.bootstrap_instance()) == EC_OK;
}

bool RegistryManager::ValidateStartupGroupBudget(const InstanceGroup &group, std::string &error) const {
    std::shared_lock lock(mutex_);
    std::optional<MetaCacheSizing> sizing;
    return ValidateCacheSizingUnsafe(group, sizing, error);
}

ErrorCode RegistryManager::InstallSeed(const StartupConfig &config, bool resume) {
    RequestContext ctx("system_startup");
    const auto &storage = config.storage_config();
    const auto &group = config.instance_group();
    std::string invalid;
    if (!storage.ValidateRequiredFields(invalid) || !group.quota().ValidateRequiredFields(invalid) ||
        group.name().empty() || !group.cache_config()) {
        KVCM_LOG_ERROR("Invalid startup storage=[%s] group=[%s] fields=[%s]",
                       storage.global_unique_name().c_str(),
                       group.name().c_str(),
                       invalid.c_str());
        return EC_CONFIG_ERROR;
    }
    auto existing = data_storage_manager_->GetStorageConfig(storage.global_unique_name());
    auto previous = GetInstanceGroupConfig(group.name());
    // A partial seed may only complete the exact same records. Check both
    // before persisting anything, including the initial pending marker.
    if ((existing && existing->ToJsonString() != storage.ToJsonString()) ||
        (previous && previous->ToJsonString() != group.ToJsonString())) {
        KVCM_LOG_ERROR("Conflicting startup records storage=[%s] group=[%s]",
                       storage.global_unique_name().c_str(),
                       group.name().c_str());
        return EC_MISMATCH;
    }
    if (!previous && !ValidateStartupGroupBudget(group, invalid)) {
        KVCM_LOG_ERROR("Invalid startup group budget=[%s] error=[%s]", group.name().c_str(), invalid.c_str());
        return EC_CONFIG_ERROR;
    }
    if (!existing) {
        auto ec = CommitStorage(&ctx, storage, resume ? nullptr : &config);
        if (ec != EC_OK) {
            KVCM_LOG_ERROR("Register storage failed, storage_uniq_name=[%s], error_code=[%d]",
                           storage.global_unique_name().c_str(),
                           ec);
            return ec;
        }
    }
    if (!previous) {
        auto ec = CreateInstanceGroup(&ctx, group);
        if (ec != EC_OK) {
            KVCM_LOG_ERROR("Create instance group failed, instance_group_name=[%s], error_code=[%d]",
                           group.name().c_str(),
                           ec);
            return ec;
        }
    }
    return storage_->SaveStartup({Startup::Complete, {}});
}

ErrorCode RegistryManager::DoRecover(LeaseTerm lease, const std::optional<std::string> &startup_file) {
    if (IsRecoverComplete()) {
        return EC_EXIST; // A new promotion requires cleanup of the previous term.
    }
    RegistryStorageBackend::Snapshot snapshot;
    auto ec = storage_->LoadAll(lease, snapshot);
    RETURN_IF_EC_NOT_OK(ec);
    {
        std::unique_lock lock(mutex_);
        ec = Restore(snapshot);
    }
    RETURN_IF_EC_NOT_OK(ec);
    if (lease.IsValid() && (startup_file || snapshot.startup.state == Startup::Pending)) {
        ec = Bootstrap(snapshot, startup_file.value_or(""));
    }
    if (ec != EC_OK || !lease.IsValid()) {
        DoCleanup();
        return ec == EC_OK ? EC_ERROR : ec;
    }
    std::shared_lock lock(mutex_);
    KVCM_LOG_INFO("registry manager do recover once done, account num[%lu], "
                  "instance group num[%lu], instance info num[%lu], removing instance info num[%lu]",
                  accounts_.size(),
                  instance_group_configs_.size(),
                  instance_infos_.size(),
                  removing_instance_infos_.size());
    recover_complete_.store(true);
    return EC_OK;
}

ErrorCode RegistryManager::DoCleanup() {
    KVCM_LOG_INFO("registry manager start cleanup");

    recover_complete_.store(false);

    std::unique_lock<std::shared_mutex> lock(mutex_);
    if (data_storage_manager_) {
        auto ec = data_storage_manager_->DoCleanup();
        if (ec != EC_OK) {
            KVCM_LOG_WARN("failed during cleanup data_storage_manager, ec[%d]", ec);
        }
    }
    // clear config and infos
    instance_group_configs_.clear();
    instance_infos_.clear();
    removing_instance_infos_.clear();
    pending_retirements_.clear();
    accounts_.clear();

    KVCM_LOG_INFO("registry manager cleanup completed");
    return EC_OK;
}

std::string RegistryManager::GetInstanceGroupName(const std::string &instance_id) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    auto it = instance_infos_.find(instance_id);
    if (it != instance_infos_.end()) {
        return it->second->instance_group_name();
    }
    return "";
}

std::optional<RegistryManager::MetricsSnapshot> RegistryManager::TryGetMetricsSnapshot() const {
    std::shared_lock lock(mutex_, std::try_to_lock);
    if (!lock.owns_lock()) {
        return std::nullopt;
    }
    MetricsSnapshot snapshot;
    for (const auto &[name, group] : instance_group_configs_) {
        snapshot.groups.push_back(group);
    }
    for (const auto &[id, info] : instance_infos_) {
        snapshot.instance_groups.emplace(id, info->instance_group_name());
    }
    return snapshot;
}

} // namespace kv_cache_manager
