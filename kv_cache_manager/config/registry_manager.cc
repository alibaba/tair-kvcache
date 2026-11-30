#include "kv_cache_manager/config/registry_manager.h"

#include <memory>
#include <utility>

#include "kv_cache_manager/common/env_util.h"
#include "kv_cache_manager/common/logger.h"
#include "kv_cache_manager/common/request_context.h"
#include "kv_cache_manager/common/scoped_io_deadline.h"
#include "kv_cache_manager/common/standard_uri.h"
#include "kv_cache_manager/common/string_util.h"
#include "kv_cache_manager/config/account.h"
#include "kv_cache_manager/config/effective_quota.h"
#include "kv_cache_manager/config/instance_group.h"
#include "kv_cache_manager/config/instance_info.h"
#include "kv_cache_manager/config/meta_indexer_config.h"
#include "kv_cache_manager/config/meta_storage_backend_config.h"
#include "kv_cache_manager/config/registry_storage_backend_factory.h"
#include "kv_cache_manager/data_storage/data_storage_manager.h"
#include "kv_cache_manager/data_storage/storage_config.h"
#include "kv_cache_manager/metrics/metrics_registry.h"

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

bool RegistryManager::ValidateAutomaticQuota(const InstanceGroup &group, std::string &invalid_fields) const {
    const auto manager = data_storage_manager();
    if (!manager) {
        return true; // Missing backends remain unknown during recovery.
    }
    const auto associated = GetQuotaStorageNames(group);
    for (const auto &quota : group.quota().quota_config()) {
        if (!quota.automatic()) {
            continue;
        }
        const auto type = ToBaseType(quota.storage_spec());
        for (const auto &name : associated) {
            const auto backend = manager->GetDataStorageBackend(name);
            if (backend && ToBaseType(backend->GetType()) == type && !backend->SupportsStorageCapacity()) {
                invalid_fields += "{quota: storage '" + name + "' does not support automatic capacity; use fixed quota}";
                return false;
            }
        }
    }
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
    KVCM_LOG_INFO("registry manager init and recover success, storage uri[%s]", registry_storage_uri_.c_str());
    return true;
}

ErrorCode RegistryManager::AddStorage(RequestContext *request_context, const StorageConfig &storage_config) {
    const auto &trace_id = request_context->request_id();
    const auto &global_unique_name = storage_config.global_unique_name();
    auto ec = UpsertRegistryField(kRegistryStorageKey, global_unique_name, &storage_config);
    RETURN_IF_EC_NOT_OK_WITH_LOG_S(WARN, ec, "upsert storage failed");
    ec = data_storage_manager_->RegisterStorage(request_context, global_unique_name, storage_config);
    RETURN_IF_EC_NOT_OK_WITH_LOG_S(WARN, ec, "add storage failed");
    PREFIX_LOG_S(INFO, "add storage OK");
    return ec;
}

ErrorCode RegistryManager::EnableStorage(RequestContext *request_context, const std::string &global_unique_name) {
    const auto &trace_id = request_context->request_id();
    auto ec = UpdateStorageAvailableStatus(global_unique_name, /*is_available*/ true);
    RETURN_IF_EC_NOT_OK_WITH_LOG_S(WARN, ec, "update storage available status failed");
    ec = data_storage_manager_->EnableStorage(global_unique_name);
    RETURN_IF_EC_NOT_OK_WITH_LOG_S(WARN, ec, "enable storage failed");
    PREFIX_LOG_S(INFO, "enable storage OK");
    return ec;
}

ErrorCode RegistryManager::DisableStorage(RequestContext *request_context, const std::string &global_unique_name) {
    const auto &trace_id = request_context->request_id();
    auto ec = UpdateStorageAvailableStatus(global_unique_name, /*is_available*/ false);
    RETURN_IF_EC_NOT_OK_WITH_LOG_S(WARN, ec, "update storage available status failed");
    ec = data_storage_manager_->DisableStorage(global_unique_name);
    RETURN_IF_EC_NOT_OK_WITH_LOG_S(WARN, ec, "disable storage failed");
    PREFIX_LOG_S(INFO, "disable storage OK");
    return ec;
}

ErrorCode RegistryManager::RemoveStorage(RequestContext *request_context, const std::string &global_unique_name) {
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
    const auto current_backend = data_storage_manager_->GetDataStorageBackend(global_unique_name);
    const auto current_type = current_backend == nullptr ? DataStorageType::DATA_STORAGE_TYPE_UNKNOWN
                                                         : current_backend->GetStorageConfig().type();
    if (current_backend != nullptr && current_type != storage_config.type() &&
        (IsTairMempoolStorageType(current_type) || IsTairMempoolStorageType(storage_config.type()))) {
        PREFIX_LOG_S(WARN,
                     "update storage rejected: TairMempool storage type is immutable, current type: [%d], requested "
                     "type: [%d]",
                     static_cast<int>(current_type),
                     static_cast<int>(storage_config.type()));
        return EC_BADARGS;
    }
    if (current_backend != nullptr && IsTairMempoolStorageType(current_type) &&
        IsTairMempoolStorageType(storage_config.type())) {
        const auto current_spec =
            std::dynamic_pointer_cast<TairMemPoolStorageSpec>(current_backend->GetStorageConfig().storage_spec());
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
    // 重建期间短暂不可用
    auto ec = RemoveStorage(request_context, global_unique_name);
    RETURN_IF_EC_NOT_OK_WITH_LOG_S(WARN, ec, "update storage failed: remove storage failed");
    ec = AddStorage(request_context, storage_config);
    RETURN_IF_EC_NOT_OK_WITH_LOG_S(WARN, ec, "update storage failed: add storage failed");
    PREFIX_LOG_S(INFO, "update storage OK");
    return EC_OK;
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
    std::string invalid_fields;
    if (!ValidateAutomaticQuota(instance_group, invalid_fields)) {
        if (validation_error) {
            *validation_error += invalid_fields;
        }
        PREFIX_LOG_G(WARN, "%s", invalid_fields.c_str());
        return EC_BADARGS;
    }
    std::unique_lock<std::shared_mutex> lock(mutex_);
    if (instance_group_configs_.find(instance_group_name) != instance_group_configs_.end()) {
        RETURN_IF_EC_NOT_OK_WITH_LOG_G(WARN, EC_EXIST, "create instance group failed: instance group already existed");
    }
    // save to storage backend
    auto ec = UpsertRegistryField(kRegistryGroupKey, instance_group_name, &instance_group);
    RETURN_IF_EC_NOT_OK_WITH_LOG_G(WARN, ec, "upsert instance group failed");
    instance_group_configs_[instance_group_name] = std::make_shared<InstanceGroup>(instance_group);
    PREFIX_LOG_G(INFO, "create instance group OK");
    return EC_OK;
}

ErrorCode RegistryManager::UpdateInstanceGroup(RequestContext *request_context,
                                               const InstanceGroup &instance_group,
                                               int64_t current_version,
                                               std::string *validation_error) {
    const auto &trace_id = request_context->request_id();
    const auto &instance_group_name = instance_group.name();
    std::string invalid_fields;
    if (!ValidateAutomaticQuota(instance_group, invalid_fields)) {
        if (validation_error) {
            *validation_error += invalid_fields;
        }
        PREFIX_LOG_G(WARN, "%s", invalid_fields.c_str());
        return EC_BADARGS;
    }
    std::unique_lock<std::shared_mutex> lock(mutex_);
    auto iter = instance_group_configs_.find(instance_group_name);
    if (iter == instance_group_configs_.end()) {
        RETURN_IF_EC_NOT_OK_WITH_LOG_G(WARN, EC_NOENT, "update instance group failed: instance group not found");
    }
    if (HasRemovingInstanceInGroupUnsafe(instance_group_name)) {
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
    for (const std::pair<const std::string, std::shared_ptr<InstanceInfo>> &entry : instance_infos_) {
        const std::shared_ptr<InstanceInfo> &info = entry.second;
        if (info->instance_group_name() != instance_group_name || !info->disable_write_session()) {
            continue;
        }
        std::string error_message;
        if (!ValidateSimpleInstanceConfig(instance_group, info->location_spec_infos(), error_message)) {
            request_context->error_tracer()->AddErrorMsg("update instance group failed: instance '" + entry.first +
                                                         "': " + error_message);
            PREFIX_LOG_G(WARN,
                         "update instance group failed: simple instance [%s]: %s",
                         entry.first.c_str(),
                         error_message.c_str());
            return EC_BADARGS;
        }
    }
    auto updated = std::make_shared<InstanceGroup>(instance_group);
    if (!updated->has_empty_instance_idle_timeout_seconds()) {
        updated->set_empty_instance_idle_timeout_seconds(iter->second->empty_instance_idle_timeout_seconds());
    }
    auto ec = UpsertRegistryField(kRegistryGroupKey, instance_group_name, updated.get());
    RETURN_IF_EC_NOT_OK_WITH_LOG_G(WARN, ec, "upsert instance group failed");
    iter->second = std::move(updated);
    PREFIX_LOG_G(INFO, "update instance group OK");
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
    if (HasRemovingInstanceInGroupUnsafe(instance_group_name)) {
        RETURN_IF_EC_NOT_OK_WITH_LOG_G(WARN, EC_ERROR, "remove instance group failed: instance removal pending");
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

bool RegistryManager::ValidateSimpleInstanceConfig(const InstanceGroup &instance_group,
                                                   const std::vector<LocationSpecInfo> &location_spec_infos,
                                                   std::string &error_message) {
    const std::shared_ptr<const CacheConfig> cache_config = instance_group.cache_config();
    const std::shared_ptr<MetaIndexerConfig> meta_config = cache_config ? cache_config->meta_indexer_config() : nullptr;
    const std::shared_ptr<MetaStorageBackendConfig> backend_config =
        meta_config ? meta_config->GetMetaStorageBackendConfig() : nullptr;
    if (location_spec_infos.size() != 1 || location_spec_infos.front().name().empty() || !backend_config ||
        backend_config->GetMemoryPrimary()) {
        error_message = "simple metadata requires one named spec and memory_primary=false";
        return false;
    }
    if (meta_config->GetBatchKeySize() == 0) {
        error_message = "simple metadata requires nonzero batch_key_size";
        return false;
    }
    const std::string &storage_type = backend_config->GetStorageType();
    if (storage_type != "local" && storage_type != "cached") {
        error_message = "simple metadata requires local or cached storage";
        return false;
    }
    const bool cached = storage_type == "cached";
    const std::string &storage_uri = backend_config->GetStorageUri();
    StandardUri uri;
    if ((cached || !storage_uri.empty()) && (!uri.Parse(storage_uri) || !uri.Valid())) {
        error_message = "simple metadata has an invalid storage URI";
        return false;
    }
    if (cached) {
        const std::string persistent_type = uri.GetParam("persistent_type");
        const std::string cache_type = uri.GetParam("cache_type");
        if ((!persistent_type.empty() && persistent_type != "redis" && persistent_type != "async_redis") ||
            (!cache_type.empty() && cache_type != "local")) {
            error_message = "simple cached metadata requires Redis/async Redis and local cache";
            return false;
        }
    }
    return true;
}

ErrorCode RegistryManager::RegisterInstance(RequestContext *request_context,
                                            const std::string &instance_group,
                                            const std::string &instance_id,
                                            int32_t block_size,
                                            const std::vector<LocationSpecInfo> &location_spec_infos,
                                            const ModelDeployment &model_deployment,
                                            const std::vector<LocationSpecGroup> &location_spec_groups,
                                            int32_t default_query_type,
                                            std::optional<bool> disable_write_session) {
    const auto &trace_id = request_context->trace_id();
    std::unique_lock<std::shared_mutex> lock(mutex_);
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
        if (disable_write_session.has_value() && existing->disable_write_session() != *disable_write_session) {
            mismatched.emplace_back("disable_write_session");
        }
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
    auto instance_info = std::make_shared<InstanceInfo>(instance_group_iter->second->global_quota_group_name(),
                                                        instance_group,
                                                        instance_id,
                                                        block_size,
                                                        location_spec_infos,
                                                        model_deployment,
                                                        location_spec_groups,
                                                        default_query_type);
    const bool simple = disable_write_session.value_or(
        location_spec_infos.size() == 1 && EnvUtil::GetEnv<bool>("kvcm.disable_write_session_for_one_spec", false));
    if (simple) {
        std::string error_message;
        if (!ValidateSimpleInstanceConfig(*instance_group_iter->second, location_spec_infos, error_message)) {
            request_context->error_tracer()->AddErrorMsg(error_message);
            return EC_BADARGS;
        }
    }
    instance_info->set_disable_write_session(simple);
    // Keep the full info out of the shared instance index.
    auto ec = UpsertRegistryField(instance_id, instance_id, instance_info.get());
    if (ec != EC_OK) {
        request_context->error_tracer()->AddErrorMsg(
            "register instance failed: failed to persist instance info to storage backend");
    }
    RETURN_IF_EC_NOT_OK_WITH_LOG_I(WARN, ec, "save instance info failed");
    ec = UpsertRegistryField(kRegistryInstanceKey, instance_id, nullptr);
    if (ec != EC_OK) {
        request_context->error_tracer()->AddErrorMsg(
            "register instance failed: failed to persist instance id to storage backend");
    }
    RETURN_IF_EC_NOT_OK_WITH_LOG_I(WARN, ec, "save instance id failed");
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
                                                    const std::string &removal_id,
                                                    bool &pending) {
    std::unique_lock lock(mutex_, std::try_to_lock);
    if (!lock.owns_lock() || ScopedIoDeadline::Expired()) {
        return EC_TIMEOUT;
    }
    const auto &id = expected_instance->instance_id();
    if (!expected_instance->idle_removal_id().empty()) {
        const auto it = removing_instance_infos_.find(id);
        if (it == removing_instance_infos_.end() || it->second.info != expected_instance ||
            it->second.info->idle_removal_id() != removal_id) {
            return EC_MISMATCH;
        }
        if (expected_group) {
            const auto group = instance_group_configs_.find(expected_instance->instance_group_name());
            if (group == instance_group_configs_.end() || group->second != expected_group) {
                return EC_MISMATCH;
            }
        }
        pending = true;
        return BeginRemoveInstanceUnsafe(id, removal_id);
    }
    const auto instance = instance_infos_.find(id);
    const auto group = instance_group_configs_.find(expected_instance->instance_group_name());
    if (instance == instance_infos_.end() || instance->second != expected_instance ||
        !expected_group || group == instance_group_configs_.end() || group->second != expected_group ||
        expected_group->empty_instance_idle_timeout_seconds() <= 0) {
        return EC_MISMATCH;
    }
    // A reply can be lost after Redis persists the marker. Keep the gate
    // closed once BeginRemoveInstanceUnsafe may have moved the entry.
    pending = true;
    return BeginRemoveInstanceUnsafe(id, removal_id);
}

std::vector<RegistryManager::IdleReclaimCandidate> RegistryManager::TryListIdleReclaimCandidates() const {
    std::shared_lock lock(mutex_, std::try_to_lock);
    std::vector<IdleReclaimCandidate> candidates;
    if (!lock.owns_lock()) {
        return candidates;
    }
    for (const auto &[id, pending] : removing_instance_infos_) {
        if (!pending.info->idle_removal_id().empty()) {
            const auto group = instance_group_configs_.find(pending.info->instance_group_name());
            candidates.push_back(
                {pending.info, group == instance_group_configs_.end() ? nullptr : group->second, pending.retired});
        }
    }
    const auto enabled = [](const auto &entry) { return entry.second->empty_instance_idle_timeout_seconds() > 0; };
    if (std::none_of(instance_group_configs_.begin(), instance_group_configs_.end(), enabled)) {
        return candidates;
    }
    for (const auto &[id, instance] : instance_infos_) {
        const auto group = instance_group_configs_.find(instance->instance_group_name());
        if (group != instance_group_configs_.end() && enabled(*group)) {
            candidates.push_back({instance, group->second});
        }
    }
    return candidates;
}

bool RegistryManager::TryMatchIdleInstanceRemoval(const std::string &instance_id, std::string_view removal_id) const {
    std::shared_lock lock(mutex_, std::try_to_lock);
    if (!lock.owns_lock()) {
        return false;
    }
    const auto pending = removing_instance_infos_.find(instance_id);
    return pending != removing_instance_infos_.end() && pending->second.info->idle_removal_id() == removal_id;
}

ErrorCode RegistryManager::BeginRemoveInstanceUnsafe(const std::string &instance_id, const std::string &idle_removal_id) {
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

ErrorCode RegistryManager::CompleteRemoveInstance(const std::string &instance_id, std::string_view idle_removal_id) {
    std::unique_lock lock(mutex_, std::defer_lock);
    if (idle_removal_id.empty()) {
        lock.lock();
    } else if (!lock.try_lock() || ScopedIoDeadline::Expired()) {
        return EC_TIMEOUT;
    }
    const auto pending = removing_instance_infos_.find(instance_id);
    if (pending == removing_instance_infos_.end()) {
        return EC_NOENT;
    }
    if (!idle_removal_id.empty() && pending->second.info->idle_removal_id() != idle_removal_id) {
        return EC_MISMATCH;
    }
    pending->second.retired = true;
    // Keep a small terminal marker until both registry records are gone.
    ErrorCode ec = storage_->UpsertField(kRegistryInstanceKey, instance_id, instance_id + kRegistryRetiredSuffix);
    if (ec != EC_OK) {
        return ec;
    }
    if (!idle_removal_id.empty() && ScopedIoDeadline::Expired()) {
        return EC_TIMEOUT;
    }
    ec = DeleteRegistryField(instance_id, instance_id);
    if (ec != EC_OK) {
        return ec;
    }
    if (!idle_removal_id.empty() && ScopedIoDeadline::Expired()) {
        return EC_TIMEOUT;
    }
    ec = DeleteRegistryField(kRegistryInstanceKey, instance_id);
    if (ec != EC_OK) {
        return ec;
    }
    removing_instance_infos_.erase(instance_id);
    return EC_OK;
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

bool RegistryManager::HasRemovingInstanceInGroupUnsafe(const std::string &instance_group_name) const {
    for (const auto &[id, entry] : removing_instance_infos_) {
        if (entry.info->instance_group_name() == instance_group_name) {
            return true;
        }
    }
    return false;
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
    auto storage_backend = data_storage_manager_->GetDataStorageBackend(global_unique_name);
    if (!storage_backend) {
        KVCM_LOG_ERROR("get storage backend failed, name: %s not exist", global_unique_name.c_str());
        return EC_NOENT;
    }
    auto storage_config = storage_backend->GetStorageConfig();
    storage_config.set_is_available(is_available); // for recover
    return UpsertRegistryField(kRegistryStorageKey, global_unique_name, &storage_config);
}

size_t RegistryManager::RecoverStorageUnsafe() {
    size_t error_count = 0;
    auto request_context = std::make_shared<RequestContext>("registry_manager_recover_trace");
    std::map<std::string, std::string> value_map;
    auto ec = storage_->Load(kRegistryStorageKey, value_map);
    if (ec != EC_OK && ec != EC_NOENT) {
        KVCM_LOG_WARN("load registry storage backend failed, will retry later");
        return 1;
    }
    for (const auto &[id, val] : value_map) {
        StorageConfig storage_config;
        if (!storage_config.FromJsonString(val)) {
            KVCM_LOG_WARN("storage config from json string failed, skip. json string[%s]", val.c_str());
            ++error_count;
            continue;
        }
        auto name = storage_config.global_unique_name();
        auto existing_backend = data_storage_manager_->GetDataStorageBackend(name);
        if (existing_backend != nullptr) {
            if (!storage_config.is_available() && existing_backend->Available()) {
                ec = data_storage_manager_->DisableStorage(name);
                if (ec != EC_OK) {
                    KVCM_LOG_WARN("disable existing storage failed when recover, skip. name[%s]", name.c_str());
                    ++error_count;
                }
            }
            continue;
        }
        ec = data_storage_manager_->RegisterStorage(request_context.get(), name, storage_config);
        if (ec != EC_OK) {
            KVCM_LOG_WARN(
                "register storage failed when recover, skip. name[%s], json string[%s]", name.c_str(), val.c_str());
            ++error_count;
            continue;
        }
        if (!storage_config.is_available()) {
            ec = data_storage_manager_->DisableStorage(name);
            if (ec != EC_OK) {
                KVCM_LOG_WARN(
                    "disable storage failed when recover, skip. name[%s], json string[%s]", name.c_str(), val.c_str());
                ++error_count;
                continue;
            }
        }
    }
    return error_count;
}

size_t RegistryManager::RecoverAccountUnsafe() {
    size_t error_count = 0;
    std::map<std::string, std::string> value_map;
    auto ec = storage_->Load(kRegistryAccountKey, value_map);
    if (ec != EC_OK && ec != EC_NOENT) {
        KVCM_LOG_WARN("load registry account failed, will retry later");
        return 1;
    }
    for (const auto &[id, val] : value_map) {
        auto account = std::make_shared<Account>();
        if (!account->FromJsonString(val)) {
            KVCM_LOG_WARN("account from json string failed, skip. json string[%s]", val.c_str());
            ++error_count;
            continue;
        }
        if (accounts_.find(account->user_name()) != accounts_.end()) {
            continue;
        }
        accounts_[account->user_name()] = account;
    }
    return error_count;
}

size_t RegistryManager::RecoverInstanceGroupUnsafe() {
    size_t error_count = 0;
    std::map<std::string, std::string> value_map;
    auto ec = storage_->Load(kRegistryGroupKey, value_map);
    if (ec != EC_OK && ec != EC_NOENT) {
        KVCM_LOG_WARN("load registry instance group failed, will retry later");
        return 1;
    }
    for (const auto &[id, val] : value_map) {
        auto instance_group = std::make_shared<InstanceGroup>();
        if (!instance_group->FromJsonString(val)) {
            KVCM_LOG_WARN("instance group from json string failed, skip. json string[%s]", val.c_str());
            ++error_count;
            continue;
        }
        if (instance_group_configs_.find(instance_group->name()) != instance_group_configs_.end()) {
            continue;
        }
        instance_group_configs_[instance_group->name()] = instance_group;
    }
    return error_count;
}

size_t RegistryManager::RecoverInstanceInfoUnsafe() {
    size_t error_count = 0;
    std::map<std::string, std::string> value_map;
    auto ec = storage_->Load(kRegistryInstanceKey, value_map);
    if (ec != EC_OK && ec != EC_NOENT) {
        KVCM_LOG_WARN("load registry instance info failed, will retry later");
        return 1;
    }
    for (const auto &[id, val] : value_map) {
        // Recovery is incremental: runtime registration/removal owns any already-loaded id.
        // Preserve its object identity and pending-removal phase across partial-recovery retries.
        // DoRecoverOnce and the mutation APIs serialize on mutex_; DoCleanup enables a full reload.
        if (instance_infos_.count(id) != 0 || removing_instance_infos_.count(id) != 0) {
            continue;
        }
        if (val == id + kRegistryRetiredSuffix) {
            ec = DeleteRegistryField(id, id);
            if (ec == EC_OK) {
                ec = DeleteRegistryField(kRegistryInstanceKey, id);
            }
            if (ec != EC_OK) {
                ++error_count;
            }
            continue;
        }
        if (val != id) {
            KVCM_LOG_WARN("invalid registry instance entry, skip. instance id[%s]", id.c_str());
            ++error_count;
            continue;
        }
        std::map<std::string, std::string> instance_map;
        ec = storage_->Load(id, instance_map);
        auto instance_info = std::make_shared<InstanceInfo>();
        if (ec != EC_OK || !instance_info->FromJsonString(instance_map[id])) {
            KVCM_LOG_WARN("load registry instance info failed, skip. instance id[%s]", id.c_str());
            ++error_count;
            continue;
        }
        if (instance_info->instance_id() != id) {
            KVCM_LOG_WARN("instance info id mismatch, skip. instance id[%s]", id.c_str());
            ++error_count;
            continue;
        }
        if (instance_info->state() == InstanceInfo::State::kDeleting) {
            auto &pending = removing_instance_infos_[id];
            if (!pending.info) {
                pending.info = std::move(instance_info);
            }
            instance_infos_.erase(id);
        } else if (removing_instance_infos_.count(id) == 0) {
            instance_infos_[id] = std::move(instance_info);
        }
    }
    return error_count;
}

ErrorCode RegistryManager::DoRecoverOnce() {
    std::unique_lock<std::shared_mutex> lock(mutex_);

    size_t error_count = 0;
    error_count += RecoverStorageUnsafe();
    error_count += RecoverAccountUnsafe();
    error_count += RecoverInstanceGroupUnsafe();
    error_count += RecoverInstanceInfoUnsafe();

    KVCM_LOG_INFO("registry manager do recover once done, error_count[%lu], account num[%lu], "
                  "instance group num[%lu], instance info num[%lu], removing instance info num[%lu]",
                  error_count,
                  accounts_.size(),
                  instance_group_configs_.size(),
                  instance_infos_.size(),
                  removing_instance_infos_.size());
    if (error_count == 0) {
        recover_complete_.store(true);
    }
    return error_count > 0 ? EC_ERROR : EC_OK;
}

bool RegistryManager::IsRecoverComplete() const { return recover_complete_.load(); }

ErrorCode RegistryManager::DoRecover() {
    auto ec = DoRecoverOnce();
    if (ec == EC_OK) {
        return EC_OK;
    }
    KVCM_LOG_WARN("registry manager DoRecover partially failed, starting retry loop in background");
    StartRecoverRetryLoop();
    return EC_OK;
}

void RegistryManager::StartRecoverRetryLoop() {
    StopRecoverRetryLoop();
    recover_retry_stop_.store(false);
    recover_retry_thread_ = std::thread([this]() {
        while (!recover_retry_stop_.load()) {
            for (int i = 0; i < 100 && !recover_retry_stop_.load(); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            if (recover_retry_stop_.load()) {
                break;
            }
            KVCM_LOG_INFO("registry manager recover retry loop executing...");
            auto ec = DoRecoverOnce();
            if (ec == EC_OK) {
                KVCM_LOG_INFO("registry manager recover retry loop completed successfully, stopping retry");
                break;
            }
        }
    });
}

void RegistryManager::StopRecoverRetryLoop() {
    recover_retry_stop_.store(true);
    if (recover_retry_thread_.joinable()) {
        recover_retry_thread_.join();
    }
}
ErrorCode RegistryManager::DoCleanup() {
    KVCM_LOG_INFO("registry manager start cleanup");

    StopRecoverRetryLoop(); // need to be outside of lock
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
