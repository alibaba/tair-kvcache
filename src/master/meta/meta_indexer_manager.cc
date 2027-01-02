#include "src/master/meta/meta_indexer_manager.h"

#include <algorithm>
#include <chrono>
#include <exception>
#include <mutex>
#include <openssl/sha.h>
#include <thread>

#include "src/master/common/logger.h"
#include "src/master/config/instance_info.h"
#include "src/master/config/meta_indexer_config.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/metadata_store_runtime.h"
#include "src/master/meta/query_executor.h"
#include "src/master/metrics/revisit_interval_histogram.h"

namespace kv_cache_manager {
namespace {
std::string Fingerprint(const InstanceInfo &instance, const std::string &config) {
    const auto identity = instance.ToJsonString();
    const std::string serialized = std::to_string(identity.size()) + ":" + identity + config;
    unsigned char digest[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char *>(serialized.data()), serialized.size(), digest);
    constexpr char hex[] = "0123456789abcdef";
    std::string result;
    result.reserve(sizeof(digest) * 2);
    for (const auto byte : digest) {
        result.push_back(hex[byte >> 4]);
        result.push_back(hex[byte & 15]);
    }
    return result;
}
} // namespace

std::string MetaIndexerManager::RegistrationFingerprint(const InstanceInfo &instance, const MetaIndexerConfig &config) {
    return Fingerprint(instance, config.ReplicationConfigJson());
}

std::string MetaIndexerManager::LegacyRegistrationFingerprint(const InstanceInfo &instance,
                                                              const MetaIndexerConfig &config) {
    return Fingerprint(instance, config.ToJsonString());
}

bool MetaIndexerManager::MatchesRegistration(const InstanceInfo &instance,
                                             const MetaIndexerConfig &config,
                                             const std::string &fingerprint) {
    // Old disks include the capacity in their identity. Accept them only on an exact match.
    return RegistrationFingerprint(instance, config) == fingerprint ||
           LegacyRegistrationFingerprint(instance, config) == fingerprint;
}

void MetaIndexerManager::SetRevisitHistogramConfig(std::shared_ptr<MetricsRegistry> registry,
                                                   const std::vector<double> &boundaries) {
    std::unique_lock lifecycle_guard(lifecycle_mutex_);
    metrics_registry_ = std::move(registry);
    revisit_boundaries_ = boundaries;
}

bool MetaIndexerManager::ConfigureQueryExecutor(std::size_t worker_count,
                                                std::size_t parallel_threshold,
                                                std::size_t chunk_size) {
    if (worker_count == 0 || worker_count > 64 || parallel_threshold == 0 || chunk_size == 0 ||
        chunk_size > parallel_threshold) {
        KVCM_LOG_ERROR("invalid query executor config: workers[%zu] threshold[%zu] chunk_size[%zu]",
                       worker_count,
                       parallel_threshold,
                       chunk_size);
        return false;
    }
    std::unique_lock lifecycle_guard(lifecycle_mutex_);
    {
        std::shared_lock read_guard(mutex_);
        if (!meta_indexers_.empty()) {
            KVCM_LOG_ERROR("query executor must be configured before creating meta indexers");
            return false;
        }
    }
    constexpr std::size_t kQueueSlotsPerWorker = 64;
    try {
        query_executor_ =
            std::make_shared<QueryExecutor>(worker_count,
                                            parallel_threshold,
                                            chunk_size,
                                            std::max<std::size_t>(64, worker_count * kQueueSlotsPerWorker));
    } catch (const std::exception &e) {
        KVCM_LOG_ERROR("failed to create query executor: %s", e.what());
        query_executor_.reset();
        return false;
    } catch (...) {
        KVCM_LOG_ERROR("failed to create query executor with unknown exception");
        query_executor_.reset();
        return false;
    }
    KVCM_LOG_INFO("configured query executor: workers[%zu] threshold[%zu] chunk_size[%zu]",
                  worker_count,
                  parallel_threshold,
                  chunk_size);
    return true;
}

ErrorCode MetaIndexerManager::CreateMetaIndexer(const std::string &instance_id,
                                                const std::shared_ptr<MetaIndexerConfig> &config,
                                                const std::vector<double> &boundaries,
                                                std::shared_ptr<const InstanceInfo> instance_info) {
    std::shared_lock lifecycle_guard(lifecycle_mutex_);
    auto instance_mutex = GetInstanceMutex(instance_id);
    std::unique_lock instance_guard(*instance_mutex);
    if (instance_info && instance_info->instance_id() != instance_id) {
        return EC_BADARGS;
    }
    if (GetMetaIndexer(instance_id)) {
        return EC_EXIST;
    }
    if (!config) {
        return EC_BADARGS;
    }
    auto indexer = std::make_shared<MetaIndexer>(std::move(instance_info));
    const std::vector<double> &resolved = boundaries.empty() ? revisit_boundaries_ : boundaries;
    indexer->initial_config_json_ = config->ReplicationConfigJson();
    indexer->initial_histogram_boundaries_ = resolved;
    indexer->SetQueryExecutor(query_executor_);
    const ErrorCode ec = InitMetaIndexer(indexer, instance_id, config);
    if (ec != EC_OK) {
        KVCM_LOG_ERROR("Init meta indexer failed, instance[%s] ec[%d]", instance_id.c_str(), ec);
        return ec;
    }
    // Registration is already persistent. Failed capture must not leave it unusable.
    if (!add_stream_ || !AttachNewStream(*indexer)) {
        if (add_stream_) {
            KVCM_LOG_WARN("Could not extend replication to instance[%s], invalidating source", instance_id.c_str());
        }
        InvalidateReplicationCatalog();
    }
    if (metrics_registry_ && !resolved.empty()) {
        auto histogram = std::make_shared<RevisitIntervalHistogram>();
        if (histogram->Init(metrics_registry_, resolved, instance_id)) {
            indexer->SetRevisitHistogram(std::move(histogram));
        } else {
            KVCM_LOG_WARN("Init revisit histogram failed, instance[%s]", instance_id.c_str());
        }
    }
    indexer->manager_initialized_ = true;
    {
        std::scoped_lock write_guard(mutex_);
        if (!meta_indexers_.emplace(instance_id, indexer).second) {
            return EC_EXIST;
        }
    }
    return EC_OK;
}

ErrorCode MetaIndexerManager::AdoptHotMetaIndexer(const std::shared_ptr<MetaIndexerConfig> &config,
                                                  const std::vector<double> &boundaries,
                                                  std::shared_ptr<const InstanceInfo> instance_info,
                                                  MetadataStoreRuntime &runtime) {
    std::shared_lock lifecycle_guard(lifecycle_mutex_);
    const std::string instance_id = runtime.origin.instance_id;
    auto instance_mutex = GetInstanceMutex(instance_id);
    std::unique_lock instance_guard(*instance_mutex);
    if (GetMetaIndexer(instance_id)) {
        return EC_EXIST;
    }
    if (!config || (instance_info && instance_info->instance_id() != instance_id)) {
        return EC_BADARGS;
    }
    auto indexer = std::make_shared<MetaIndexer>(std::move(instance_info));
    const auto &resolved = boundaries.empty() ? revisit_boundaries_ : boundaries;
    indexer->initial_config_json_ = config->ReplicationConfigJson();
    const auto &origin = runtime.origin;
    if (indexer->instance_info_ &&
        Fingerprint(*indexer->instance_info_, indexer->initial_config_json_) != origin.registration_fingerprint) {
        if (LegacyRegistrationFingerprint(*indexer->instance_info_, *config) != origin.registration_fingerprint) {
            return EC_MISMATCH;
        }
        indexer->legacy_registration_ = std::make_unique<MetaIndexer::LegacyRegistration>(
            MetaIndexer::LegacyRegistration{origin.group_id, origin.baseline_id, origin.registration_fingerprint});
    }
    indexer->initial_histogram_boundaries_ = resolved;
    indexer->SetQueryExecutor(query_executor_);
    std::shared_ptr<RevisitIntervalHistogram> histogram;
    if (metrics_registry_ && !resolved.empty()) {
        histogram = std::make_shared<RevisitIntervalHistogram>();
        if (!histogram->Init(metrics_registry_, resolved, instance_id)) {
            histogram.reset();
        }
    }
    std::map<std::string, std::shared_ptr<MetaIndexer>> staged;
    staged.emplace(instance_id, indexer);
    const auto ec = indexer->InitFromHotRuntime(config, runtime);
    if (ec != EC_OK) {
        return ec;
    }
    if (histogram) {
        indexer->SetRevisitHistogram(std::move(histogram));
    }
    InvalidateReplicationCatalog();
    indexer->manager_initialized_ = true;
    std::scoped_lock write_guard(mutex_);
    meta_indexers_.insert(staged.extract(staged.begin()));
    return EC_OK;
}

ErrorCode MetaIndexerManager::InitMetaIndexer(const std::shared_ptr<MetaIndexer> &indexer,
                                              const std::string &instance_id,
                                              const std::shared_ptr<MetaIndexerConfig> &config) {
    return indexer->Init(instance_id, config);
}

std::shared_ptr<MetaIndexer> MetaIndexerManager::GetMetaIndexer(const std::string &instance_id) const {
    std::shared_lock read_guard(mutex_);
    return GetMetaIndexerUnsafe(instance_id);
}

std::shared_ptr<MetaIndexer> MetaIndexerManager::GetMetaIndexerUnsafe(const std::string &instance_id) const {
    auto iter = meta_indexers_.find(instance_id);
    if (iter != meta_indexers_.end()) {
        return iter->second;
    }
    return nullptr;
}

ErrorCode MetaIndexerManager::GetMetaIndexerForReuse(const std::string &instance_id,
                                                     const std::shared_ptr<MetaIndexerConfig> &config,
                                                     const std::vector<double> &boundaries,
                                                     const std::shared_ptr<const InstanceInfo> &instance_info,
                                                     std::shared_ptr<MetaIndexer> &out_indexer) const {
    out_indexer.reset();
    if (!config || !instance_info || instance_info->instance_id() != instance_id) {
        return EC_BADARGS;
    }
    std::shared_lock lifecycle_guard(lifecycle_mutex_);
    auto instance_mutex = GetInstanceMutex(instance_id);
    std::unique_lock instance_guard(*instance_mutex);
    auto indexer = GetMetaIndexer(instance_id);
    if (!indexer) {
        return EC_NOENT;
    }
    const auto &original_instance = indexer->instance_info_;
    if (!indexer->manager_initialized_ || !indexer->backend_manager_ || indexer->instance_id_ != instance_id ||
        original_instance != instance_info || original_instance.owner_before(instance_info) ||
        instance_info.owner_before(original_instance)) {
        KVCM_LOG_ERROR("cannot reuse meta indexer, instance[%s]: registration or initialization mismatch",
                       instance_id.c_str());
        return EC_MISMATCH;
    }
    const std::vector<double> &resolved = boundaries.empty() ? revisit_boundaries_ : boundaries;
    if (indexer->initial_config_json_ != config->ReplicationConfigJson() || indexer->initial_histogram_boundaries_ != resolved) {
        KVCM_LOG_ERROR("cannot reuse meta indexer, instance[%s]: configuration mismatch", instance_id.c_str());
        return EC_MISMATCH;
    }
    out_indexer = std::move(indexer);
    return EC_OK;
}

std::shared_ptr<std::mutex> MetaIndexerManager::GetInstanceMutex(const std::string &instance_id) const {
    std::scoped_lock write_guard(mutex_);
    for (auto it = instance_mutexes_.begin(); it != instance_mutexes_.end();) {
        if (it->second.expired()) {
            it = instance_mutexes_.erase(it);
        } else {
            ++it;
        }
    }
    auto &entry = instance_mutexes_[instance_id];
    auto instance_mutex = entry.lock();
    if (!instance_mutex) {
        instance_mutex = std::make_shared<std::mutex>();
        entry = instance_mutex;
    }
    return instance_mutex;
}

std::shared_ptr<MetaIndexer> MetaIndexerManager::ExtractMetaIndexer(const std::string &instance_id,
                                                                    bool retain_history) {
    std::shared_lock lifecycle_guard(lifecycle_mutex_);
    auto instance_mutex = GetInstanceMutex(instance_id);
    std::unique_lock instance_guard(*instance_mutex);
    decltype(meta_indexers_)::node_type node;
    {
        std::scoped_lock write_guard(mutex_);
        node = meta_indexers_.extract(instance_id);
    }
    if (!node.empty() && !retain_history) {
        InvalidateReplicationCatalog();
    }
    return node.empty() ? nullptr : std::move(node.mapped());
}

bool MetaIndexerManager::RestoreMetaIndexer(const std::string &instance_id,
                                            std::shared_ptr<MetaIndexer> indexer,
                                            bool retain_history) {
    std::shared_lock lifecycle_guard(lifecycle_mutex_);
    auto instance_mutex = GetInstanceMutex(instance_id);
    std::unique_lock instance_guard(*instance_mutex);
    if (!retain_history) {
        InvalidateReplicationCatalog();
    }
    std::scoped_lock write_guard(mutex_);
    // Retain the local owner so a rejected indexer's slow teardown runs after releasing the map lock.
    return meta_indexers_.emplace(instance_id, indexer).second;
}

std::map<std::string, std::shared_ptr<MetaIndexer>> MetaIndexerManager::GetIndexers() const {
    std::shared_lock read_guard(mutex_);
    return meta_indexers_;
}

std::map<std::string, std::weak_ptr<MetaIndexer>> MetaIndexerManager::TryGetWeakIndexers() const {
    std::shared_lock lock(mutex_, std::try_to_lock);
    if (!lock.owns_lock()) {
        return {};
    }
    return {meta_indexers_.begin(), meta_indexers_.end()};
}

std::optional<MetaIndexerManager::StorageBackendConfigs> MetaIndexerManager::TryGetStorageBackendConfigs() const {
    std::shared_lock lock(mutex_, std::try_to_lock);
    if (!lock.owns_lock()) {
        return std::nullopt;
    }
    StorageBackendConfigs configs;
    for (const auto &[id, indexer] : meta_indexers_) {
        configs.emplace(id, indexer->GetStorageBackendConfig());
    }
    return configs;
}
void MetaIndexerManager::DoCleanup() {
    std::unique_lock lifecycle_guard(lifecycle_mutex_);
    add_stream_ = {};
    InvalidateReplicationCatalog();
    decltype(meta_indexers_) indexers;
    {
        std::scoped_lock write_guard(mutex_);
        indexers.swap(meta_indexers_);
        instance_mutexes_.clear();
    }
}

void MetaIndexerManager::InvalidateReplicationCatalog() noexcept {
    std::lock_guard lock(catalog_mutex_);
    if (replication_buffer_) {
        for (const auto &id : replication_instances_) {
            replication_buffer_->OnCaptureFailure(id);
        }
    }
}

ErrorCode MetaIndexerManager::PrepareReplicationSource(const MetadataReplicationOrigin &base,
                                                       const std::shared_ptr<MetadataReplicationBuffer> &buffer,
                                                       std::vector<MetadataReplicationOrigin> &origins) {
    std::unique_lock lifecycle_guard(lifecycle_mutex_);
    origins.clear();
    if (!buffer || base.history_id.empty() || base.source_id.empty() || base.group_id.empty() ||
        base.baseline_id.empty() || base.leader_epoch == 0 || replication_buffer_) {
        return EC_BADARGS;
    }
    for (const auto &[id, indexer] : meta_indexers_) {
        if (!indexer || !indexer->backend_manager_ || indexer->IsRecovering() || indexer->GetKeyCount() != 0) {
            return EC_MISMATCH;
        }
        auto origin = InstanceOrigin(base, *indexer);
        const auto ec = indexer->backend_manager_->PrepareReplicationBaseline(base.history_id, origin.lane_count);
        if (ec != EC_OK) {
            return ec;
        }
        origins.push_back(std::move(origin));
    }
    return InstallReplicationSource(base, buffer, origins);
}

MetadataReplicationOrigin MetaIndexerManager::InstanceOrigin(const MetadataReplicationOrigin &base,
                                                             const MetaIndexer &indexer) {
    auto origin = base;
    origin.instance_id = indexer.instance_id_;
    origin.instance_generation = base.history_id + ":" + origin.instance_id;
    const auto &legacy = indexer.legacy_registration_;
    if (legacy && legacy->group_id == base.group_id && legacy->baseline_id == base.baseline_id) {
        origin.registration_fingerprint = legacy->fingerprint;
    } else if (indexer.instance_info_) {
        origin.registration_fingerprint = Fingerprint(*indexer.instance_info_, indexer.initial_config_json_);
    }
    return origin;
}

// Attach capture before publishing the new indexer so its first write cannot miss the stream.
bool MetaIndexerManager::AttachNewStream(MetaIndexer &indexer) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (indexer.IsRecovering() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (!indexer.instance_info_ || indexer.IsRecovering() || indexer.GetKeyCount() != 0) {
        return false;
    }
    std::lock_guard lock(catalog_mutex_);
    auto origin = InstanceOrigin(replication_base_, indexer);
    auto &backend = *indexer.backend_manager_;
    if (backend.GetReplicationLaneCount(origin.lane_count) != EC_OK ||
        replication_buffer_->RegisterInstance(origin.instance_id, origin) != EC_OK) {
        return false;
    }
    if (backend.SetMutationObserver(replication_buffer_) != EC_OK || !add_stream_(origin)) {
        (void)backend.SetMutationObserver(nullptr);
        replication_buffer_->UnregisterInstance(origin.instance_id);
        return false;
    }
    indexer.track_mutations_.store(true, std::memory_order_release);
    backend.RecordRecoveryOrigin(origin);
    replication_instances_.push_back(origin.instance_id);
    return true;
}

ErrorCode MetaIndexerManager::PrepareHotReplicationSource(const MetadataReplicationOrigin &base,
                                                          const std::shared_ptr<MetadataReplicationBuffer> &buffer,
                                                          std::vector<MetadataReplicationOrigin> &origins,
                                                          AddStream add_stream) {
    std::unique_lock lifecycle_guard(lifecycle_mutex_);
    origins.clear();
    if (!buffer || buffer == replication_buffer_ || base.history_id.empty() || base.source_id.empty() ||
        base.group_id.empty() || base.baseline_id.empty() || base.leader_epoch == 0) {
        return EC_BADARGS;
    }
    for (const auto &[id, indexer] : meta_indexers_) {
        if (!indexer || !indexer->backend_manager_ || indexer->IsRecovering()) {
            return EC_MISMATCH;
        }
        auto origin = InstanceOrigin(base, *indexer);
        const auto ec = indexer->backend_manager_->GetReplicationLaneCount(origin.lane_count);
        if (ec != EC_OK) {
            return ec;
        }
        origins.push_back(std::move(origin));
    }
    const auto ec = InstallReplicationSource(base, buffer, origins);
    if (ec == EC_OK) {
        add_stream_ = std::move(add_stream);
    }
    return ec;
}

// The caller holds lifecycle_mutex_ exclusively, keeping the indexer set stable.
ErrorCode MetaIndexerManager::InstallReplicationSource(const MetadataReplicationOrigin &base,
                                                       const std::shared_ptr<MetadataReplicationBuffer> &buffer,
                                                       std::vector<MetadataReplicationOrigin> &origins) {
    if (meta_indexers_.empty()) {
        return EC_CONFIG_ERROR;
    }
    for (const auto &origin : origins) {
        const auto ec = buffer->RegisterInstance(origin.instance_id, origin);
        if (ec != EC_OK) {
            buffer->Stop();
            return ec;
        }
    }
    if (replication_buffer_) {
        replication_buffer_->Stop();
    }
    for (const auto &[id, indexer] : meta_indexers_) {
        // Detaching drains only accepted encoding work; disk jobs remain asynchronous.
        (void)indexer->backend_manager_->SetMutationObserver(nullptr);
    }
    replication_buffer_ = buffer;
    replication_base_ = base;
    replication_instances_.clear();
    for (const auto &[id, indexer] : meta_indexers_) {
        replication_instances_.push_back(id);
        const auto ec = indexer->backend_manager_->SetMutationObserver(buffer);
        if (ec != EC_OK) {
            buffer->Stop();
            return ec;
        }
        indexer->track_mutations_.store(true, std::memory_order_release);
    }
    return EC_OK;
}

void MetaIndexerManager::RecordReplicationRecoveryOrigins() noexcept {
    try {
        std::shared_lock lifecycle(lifecycle_mutex_);
        if (!replication_buffer_) {
            return;
        }
        for (const auto &[id, indexer] : GetIndexers()) {
            MetadataReplicationOrigin origin;
            if (indexer && indexer->backend_manager_ && replication_buffer_->GetOrigin(id, origin)) {
                indexer->backend_manager_->RecordRecoveryOrigin(origin);
            }
        }
    } catch (...) {
        KVCM_LOG_WARN("could not record metadata recovery origins");
    }
}

size_t MetaIndexerManager::GetIndexerSize() {
    std::shared_lock read_guard(mutex_);
    return meta_indexers_.size();
}

} // namespace kv_cache_manager
