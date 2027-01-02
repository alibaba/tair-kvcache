#include "src/master/meta/meta_storage_backend_manager.h"

#include <algorithm>
#include <cassert>
#include <climits>
#include <exception>
#include <limits>
#include <string_view>
#include <typeinfo>
#include <unordered_set>
#include <utility>

#include "src/master/common/env_util.h"
#include "src/master/common/error_code.h"
#include "src/master/common/logger.h"
#include "src/master/common/redis_client.h"
#include "src/master/common/request_context.h"
#include "src/master/common/standard_uri.h"
#include "src/master/common/timestamp_util.h"
#include "src/master/config/meta_cache_sizing.h"
#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/data_storage/snapshot_uri_utils.h"
#include "src/master/meta/common.h"
#include "src/master/meta/meta_local_backend.h"
#include "src/master/meta/meta_rocks_backend.h"
#include "src/master/meta/meta_storage_backend_factory.h"
#include "src/master/meta/metadata_encoding_pipeline.h"
#include "src/master/meta/metadata_store_runtime.h"
#include "src/master/meta/utils.h"
#include "src/master/metrics/metrics_collector.h"

namespace kv_cache_manager {

namespace {
constexpr int64_t kRecoverMaxLocationsPerKey = 2048;
constexpr int64_t kRecoverMaxKeyShardPercent = 33;
constexpr size_t kRecoverMinShardPercentEntryBytes = 16 * 1024;
constexpr std::string_view kCacheScanCursorPrefix = "c:";
constexpr std::string_view kPersistentScanCursorPrefix = "p:";

bool ExceedsRecoverLocationLimit(size_t location_count, int64_t max_locations_per_key) {
    return max_locations_per_key > 0 && location_count > static_cast<size_t>(max_locations_per_key);
}

bool ExceedsRecoverShardLimit(size_t entry_bytes, size_t shard_capacity, int64_t max_key_shard_percent) {
    if (max_key_shard_percent <= 0 || shard_capacity == 0) {
        return false;
    }
    if (entry_bytes > shard_capacity) {
        return true;
    }
    return entry_bytes >= kRecoverMinShardPercentEntryBytes &&
           static_cast<unsigned __int128>(entry_bytes) * 100 >
               static_cast<unsigned __int128>(shard_capacity) * static_cast<unsigned __int128>(max_key_shard_percent);
}

// Collects keys where results[i] == EC_NOENT. Returns {missing_keys, missing_indices}.
std::pair<KeyTypeVec, std::vector<size_t>> CollectMissingKeys(const KeyVector &keys,
                                                              const std::vector<ErrorCode> &results) {
    KeyTypeVec missing_keys;
    std::vector<size_t> missing_indices;
    // Callers validate the positional contract before recovery. Keep this
    // helper defensive as well so a newly added caller cannot index a short
    // backend response before its outer layer normalizes the failure.
    const size_t result_count = std::min(keys.size(), results.size());
    for (size_t i = 0; i < result_count; ++i) {
        if (results[i] == EC_NOENT) {
            missing_keys.push_back(keys[i]);
            missing_indices.push_back(i);
        }
    }
    return {std::move(missing_keys), std::move(missing_indices)};
}
} // namespace

MetaStorageBackendManager::~MetaStorageBackendManager() {
    // Close is idempotent and also owns recovery-thread shutdown, so an owner
    // that forgets the explicit lifecycle call cannot leak backend resources.
    (void)Close();
}

ErrorCode MetaStorageBackendManager::CreateCheckpoint(const std::string &directory, MetadataCheckpoint &out) noexcept {
    std::lock_guard lifecycle(lifecycle_mutex_);
    auto *rocks = dynamic_cast<MetaRocksBackend *>(persistent_backend_.get());
    out = {};
    if (!opened_ || !rocks) {
        return EC_MISMATCH;
    }
    // The replication window can publish P0 before the encoder has submitted that job to RocksDB.
    // Only the exporter waits for the captured encoder and writer tickets. Dropped backups stay lost.
    if (!SyncAll()) {
        KVCM_LOG_WARN("cannot drain pending metadata backups for checkpoint, instance[%s]", instance_id_.c_str());
        return EC_ERROR;
    }
    return rocks->CreateCheckpoint(directory, out);
}

void MetaStorageBackendManager::RecordRecoveryOrigin(const MetadataReplicationOrigin &origin) noexcept {
    std::lock_guard lifecycle(lifecycle_mutex_);
    if (auto *rocks = dynamic_cast<MetaRocksBackend *>(persistent_backend_.get()); opened_ && rocks) {
        if (const auto ec = rocks->SubmitRecoveryOrigin(origin); ec != EC_OK) {
            KVCM_LOG_WARN("cannot queue recovery origin for instance[%s], ec=%d", origin.instance_id.c_str(), ec);
        }
    }
}

ErrorCode MetaStorageBackendManager::Init(const std::string &instance_id,
                                          const std::shared_ptr<MetaStorageBackendConfig> &config) noexcept {
    return Init(instance_id, config, nullptr);
}

ErrorCode MetaStorageBackendManager::Init(const std::string &instance_id,
                                          const std::shared_ptr<MetaStorageBackendConfig> &config,
                                          std::unique_ptr<MetaCacheBaseBackend> injected_local) noexcept {
    try {
        std::lock_guard<std::mutex> lifecycle_guard(lifecycle_mutex_);
        if (instance_id.empty()) {
            KVCM_LOG_ERROR("init meta storage backend manager failed, empty instance id");
            return EC_BADARGS;
        }
        if (!config) {
            KVCM_LOG_ERROR("init meta storage backend manager failed, null storage backend config");
            return EC_BADARGS;
        }
        if (persistent_backend_ || cache_backend_ || opened_) {
            KVCM_LOG_ERROR("meta storage backend manager is already initialized, instance[%s]", instance_id_.c_str());
            return EC_ERROR;
        }

        const std::string &storage_uri = config->GetStorageUri();
        const std::string &storage_type = config->GetStorageType();
        if (injected_local && storage_type != META_CACHED_BACKEND_TYPE_STR &&
            storage_type != META_LOCAL_BACKEND_TYPE_STR) {
            return EC_BADARGS;
        }
        if (storage_type != META_CACHED_BACKEND_TYPE_STR) {
            if (config->GetMemoryPrimary()) {
                return EC_BADARGS;
            }
            // The injected local occupies the sole backend slot in pure-local mode.
            std::unique_ptr<MetaStorageBackend> persistent_backend;
            if (injected_local) {
                const ErrorCode init_ec = injected_local->Init(instance_id, config);
                if (init_ec != EC_OK) {
                    return init_ec;
                }
                persistent_backend = std::move(injected_local);
            } else {
                persistent_backend = MetaStorageBackendFactory::CreateAndInitStorageBackend(instance_id, config);
            }
            if (!persistent_backend) {
                KVCM_LOG_ERROR("fail to create persistent backend uri[%s]", storage_uri.c_str());
                return EC_ERROR;
            }
            instance_id_ = instance_id;
            persistent_backend_ = std::move(persistent_backend);
            KVCM_LOG_INFO("meta storage backend manager init ok in single-backend mode, instance[%s] type[%s]",
                          instance_id_.c_str(),
                          config->GetStorageType().c_str());
            return EC_OK;
        }

        assert((config->GetStorageType() == META_CACHED_BACKEND_TYPE_STR));
        std::string persistent_type;
        std::string cache_type;
        StandardUri uri;
        if (!storage_uri.empty()) {
            uri = StandardUri::FromUri(storage_uri);
            if (!uri.Valid()) {
                KVCM_LOG_ERROR("invalid storage uri[%s]", storage_uri.c_str());
                return EC_BADARGS;
            }
            persistent_type = uri.GetParam("persistent_type");
            cache_type = uri.GetParam("cache_type");
        }
        persistent_type = persistent_type.empty() ? META_ASYNC_REDIS_BACKEND_TYPE_STR : persistent_type;
        cache_type = cache_type.empty() ? META_LOCAL_BACKEND_TYPE_STR : cache_type;
        if (config->GetMemoryPrimary() &&
            ((persistent_type != META_ASYNC_REDIS_BACKEND_TYPE_STR && persistent_type != META_ROCKS_BACKEND_TYPE_STR) ||
             cache_type != META_LOCAL_BACKEND_TYPE_STR)) {
            KVCM_LOG_ERROR("memory_primary requires cached local + async_redis or rocksdb");
            return EC_BADARGS;
        }

        auto persistent_config = std::make_shared<MetaStorageBackendConfig>(persistent_type);
        persistent_config->SetStorageUri(storage_uri);
        persistent_config->SetMemoryPrimary(config->GetMemoryPrimary());
        std::unique_ptr<MetaStorageBackend> persistent_backend =
            MetaStorageBackendFactory::CreatePersistentBackend(instance_id, persistent_config);
        if (!persistent_backend) {
            KVCM_LOG_ERROR("fail to create persistent backend uri[%s]", storage_uri.c_str());
            return EC_ERROR;
        }
        auto cache_config = std::make_shared<MetaStorageBackendConfig>(cache_type);
        cache_config->SetStorageUri(storage_uri);
        cache_config->SetCacheBudget(config->GetCacheBudget());
        std::unique_ptr<MetaCacheBaseBackend> cache_backend = std::move(injected_local);
        if (cache_backend) {
            const ErrorCode cache_init_ec = cache_backend->Init(instance_id, cache_config);
            if (cache_init_ec != EC_OK) {
                return cache_init_ec;
            }
        } else {
            cache_backend = MetaStorageBackendFactory::CreateCacheBackend(instance_id, cache_config);
        }
        if (!cache_backend) {
            KVCM_LOG_ERROR("fail to create cache backend uri[%s]", storage_uri.c_str());
            return EC_ERROR;
        }

        // Publish the pair only after both factories have succeeded. A failed
        // dual-backend Init can therefore be retried on the same object and
        // never exposes a half-configured persistent side to Open().
        uint32_t replication_lanes = 1;
        if (persistent_type == META_ROCKS_BACKEND_TYPE_STR) {
            StandardUri::FromUri(storage_uri).GetParamAs("async_queue_count", replication_lanes);
        }
        instance_id_ = instance_id;
        persistent_backend_ = std::move(persistent_backend);
        cache_backend_ = std::move(cache_backend);
        cache_budget_ = config->GetCacheBudget();
        if (persistent_type == META_REDIS_BACKEND_TYPE_STR || persistent_type == META_ASYNC_REDIS_BACKEND_TYPE_STR) {
            recover_pool_cap_ = GetRedisClientMaxPoolSize(uri);
        }
        memory_primary_ = config->GetMemoryPrimary();
        force_deleting_async_enqueue_ = config->GetForceDeletingAsyncEnqueue();
        replication_rocks_ = persistent_type == META_ROCKS_BACKEND_TYPE_STR;
        replication_lane_count_ = replication_lanes;
        if (replication_rocks_) {
            StandardUri::FromUri(storage_uri).GetParamAs("async_sync_timeout_ms", replication_sync_timeout_ms_);
        }
        KVCM_LOG_INFO("meta storage backend manager init ok, instance[%s] cache[%s] persistent[%s]",
                      instance_id_.c_str(),
                      cache_type.c_str(),
                      persistent_type.c_str());
        return EC_OK;
    } catch (const std::exception &e) {
        KVCM_LOG_ERROR(
            "init meta storage backend manager raised, instance[%s] error[%s]", instance_id.c_str(), e.what());
    } catch (...) {
        KVCM_LOG_ERROR("init meta storage backend manager raised unknown exception, instance[%s]", instance_id.c_str());
    }
    return EC_ERROR;
}

ErrorCode MetaStorageBackendManager::AdoptHotRuntime(MetadataStoreRuntime &runtime,
                                                     const std::shared_ptr<MetaCacheBudget> &budget) noexcept {
    try {
        std::lock_guard<std::mutex> guard(lifecycle_mutex_);
        if (opened_ || persistent_backend_ || cache_backend_) {
            return EC_EXIST;
        }
        if (!runtime.local || runtime.origin.instance_id.empty() || runtime.origin.lane_count == 0 ||
            (runtime.rocks && !runtime.rocks->IsMemoryPrimaryBackup())) {
            return EC_BADARGS;
        }
        instance_id_ = runtime.origin.instance_id;
        replication_lane_count_ = runtime.origin.lane_count;
        replication_rocks_ = static_cast<bool>(runtime.rocks);
        memory_primary_ = replication_rocks_;
        // A lagging or incomplete backup can still persist new DELETING markers.
        hot_best_effort_backup_ = !runtime.rocks || runtime.rocks->HasPersistentFailure();
        force_deleting_async_enqueue_ = !runtime.config || runtime.config->GetForceDeletingAsyncEnqueue();
        // The standby created this LRU outside the registry. Bind before either ownership transfer.
        if (budget) {
            auto *local = dynamic_cast<MetaLocalBackend *>(runtime.local.get());
            if (!local) {
                return EC_BADARGS;
            }
            local->BindCacheBudget(budget);
            cache_budget_ = budget;
        }
        if (runtime.rocks) {
            persistent_backend_ = std::move(runtime.rocks);
            cache_backend_ = std::move(runtime.local);
        } else {
            persistent_backend_ = std::move(runtime.local);
        }
        recover_state_.store(RecoverState::kRunning, std::memory_order_release);
        opened_ = true;
        return EC_OK;
    } catch (...) {
        return EC_ERROR;
    }
}

ErrorCode MetaStorageBackendManager::Open() noexcept {
    std::lock_guard<std::mutex> lifecycle_guard(lifecycle_mutex_);
    if (opened_) {
        KVCM_LOG_ERROR("meta storage backend manager is already open, instance[%s]", instance_id_.c_str());
        return EC_ERROR;
    }
    if (!persistent_backend_) {
        KVCM_LOG_ERROR("persistent backend not inited! instance[%s]", instance_id_.c_str());
        return EC_ERROR;
    }

    ErrorCode ec = persistent_backend_->Open();
    if (ec != EC_OK) {
        // Open implementations may have allocated resources before reporting
        // failure. Roll them back even though the manager never publishes an
        // opened state.
        const ErrorCode close_ec = persistent_backend_->Close();
        KVCM_LOG_ERROR(
            "open persistent failed, instance[%s] ec[%d] rollback_close_ec[%d]", instance_id_.c_str(), ec, close_ec);
        return ec;
    }

    if (!cache_backend_) {
        recover_state_.store(RecoverState::kRunning, std::memory_order_release);
        opened_ = true;
        KVCM_LOG_INFO("meta storage backend manager opened in single-backend mode, instance[%s]", instance_id_.c_str());
        return EC_OK;
    }

    ec = cache_backend_->Open();
    if (ec != EC_OK) {
        KVCM_LOG_ERROR("open cache failed, instance[%s] ec[%d]", instance_id_.c_str(), ec);
        // Open is transactional from the manager's point of view. Do not
        // leave the persistent side live when the cache side cannot serve.
        // Also close the cache defensively in case its Open partially
        // initialized resources before returning an error.
        ErrorCode cache_close_ec = cache_backend_->Close();
        ErrorCode persistent_close_ec = persistent_backend_->Close();
        if (cache_close_ec != EC_OK || persistent_close_ec != EC_OK) {
            KVCM_LOG_ERROR("rollback after cache open failure was incomplete, instance[%s] "
                           "cache_close_ec[%d] persistent_close_ec[%d]",
                           instance_id_.c_str(),
                           cache_close_ec,
                           persistent_close_ec);
        }
        return ec;
    }
    recovered_reporters_.clear();
    recover_state_.store(RecoverState::kRecover, std::memory_order_release);
    try {
        recoverer_ = CreateRecoverer();
    } catch (const std::exception &e) {
        KVCM_LOG_ERROR("create async recoverer failed, instance[%s] error[%s]", instance_id_.c_str(), e.what());
    } catch (...) {
        KVCM_LOG_ERROR("create async recoverer failed, instance[%s]", instance_id_.c_str());
    }
    if (!recoverer_ || !recoverer_->Start()) {
        recoverer_.reset();
        const ErrorCode cache_close_ec = cache_backend_->Close();
        const ErrorCode persistent_close_ec = persistent_backend_->Close();
        KVCM_LOG_ERROR("start async recover failed, instance[%s] cache_close_ec[%d] persistent_close_ec[%d]",
                       instance_id_.c_str(),
                       cache_close_ec,
                       persistent_close_ec);
        return EC_ERROR;
    }
    opened_ = true;
    KVCM_LOG_INFO("meta storage backend manager opened, instance[%s], async recover started", instance_id_.c_str());
    return EC_OK;
}

ErrorCode MetaStorageBackendManager::Close() noexcept {
    std::lock_guard<std::mutex> lifecycle_guard(lifecycle_mutex_);
    if (recoverer_) {
        recoverer_->Stop();
        recoverer_.reset();
    }
    if (!opened_) {
        return EC_OK;
    }

    ErrorCode cache_ec = EC_OK;
    ErrorCode persistent_ec = EC_OK;
    const auto pipeline = std::atomic_load(&encoding_pipeline_);
    if (pipeline) {
        persistent_ec = pipeline->Close();
    }
    if (cache_backend_) {
        cache_ec = cache_backend_->Close();
    }
    if (persistent_backend_) {
        const auto close_ec = persistent_backend_->Close();
        if (persistent_ec == EC_OK) {
            persistent_ec = close_ec;
        }
    }
    if (cache_ec != EC_OK) {
        KVCM_LOG_ERROR("close cache failed, instance[%s] ec[%d]", instance_id_.c_str(), cache_ec);
        return cache_ec;
    }
    if (persistent_ec != EC_OK) {
        KVCM_LOG_ERROR("close persistent failed, instance[%s] ec[%d]", instance_id_.c_str(), persistent_ec);
        return persistent_ec;
    }
    opened_ = false;
    KVCM_LOG_INFO("meta storage backend manager closed, instance[%s]", instance_id_.c_str());
    return EC_OK;
}

std::unique_ptr<MetaAsyncRecoverer> MetaStorageBackendManager::CreateRecoverer() {
    const int64_t max_locations_per_key =
        EnvUtil::GetEnv<int64_t>("KVCM_RECOVER_MAX_LOCATIONS_PER_KEY", kRecoverMaxLocationsPerKey);
    const int64_t max_key_shard_percent = std::min<int64_t>(
        100, EnvUtil::GetEnv<int64_t>("KVCM_RECOVER_MAX_KEY_SHARD_PERCENT", kRecoverMaxKeyShardPercent));
    auto backfill = [this, max_locations_per_key, max_key_shard_percent](const KeyTypeVec &keys,
                                                                         const CacheLocationMapVector &locations,
                                                                         const PropertyMapVector &properties,
                                                                         const std::vector<ErrorCode> &results,
                                                                         int64_t &skipped_dirty_keys,
                                                                         bool &success) {
        return BackfillKeysToCache(keys,
                                   locations,
                                   properties,
                                   results,
                                   max_locations_per_key,
                                   max_key_shard_percent,
                                   skipped_dirty_keys,
                                   success);
    };
    return std::make_unique<MetaAsyncRecoverer>(
        instance_id_,
        *persistent_backend_,
        recover_pool_cap_,
        backfill,
        [this] { OnRecoverComplete(); },
        [this] { return cache_budget_ && cache_budget_->WriteStopped(); });
}

void MetaStorageBackendManager::OnRecoverComplete() noexcept {
    // Close holds lifecycle_mutex_ while waiting for the coordinator.
    std::unordered_set<KeyType> deleted;
    std::unique_lock<std::shared_mutex> lock(deleted_keys_mutex_);
    deleted_keys_.swap(deleted);
    recover_state_.store(RecoverState::kRunning, std::memory_order_release);
}

void MetaStorageBackendManager::FilterRecoverFallbackKeys(KeyTypeVec &keys,
                                                          std::vector<size_t> &indices) const noexcept {
    if (keys.empty()) {
        return;
    }
    assert(keys.size() == indices.size());
    std::shared_lock<std::shared_mutex> lock(deleted_keys_mutex_);
    size_t count = 0;
    // Read the phase under the same lock as tombstone cleanup. A caller that
    // saw Recover before cleanup must not fall back after the set is cleared.
    if (GetRecoverState() == RecoverState::kRecover) {
        for (size_t i = 0; i < keys.size(); ++i) {
            if (deleted_keys_.count(keys[i]) == 0) {
                keys[count] = keys[i];
                indices[count++] = indices[i];
            }
        }
    }
    keys.resize(count);
    indices.resize(count);
}

void MetaStorageBackendManager::RecordRecoverDeletedKeys(const KeyVector &keys,
                                                         const std::vector<ErrorCode> &results) noexcept {
    if (!cache_backend_ || GetRecoverState() != RecoverState::kRecover) {
        return;
    }
    assert(keys.size() == results.size());
    std::unique_lock<std::shared_mutex> lock(deleted_keys_mutex_);
    if (GetRecoverState() != RecoverState::kRecover) {
        return;
    }
    for (size_t i = 0; i < keys.size(); ++i) {
        if (results[i] == EC_OK || results[i] == EC_NOENT) {
            deleted_keys_.insert(keys[i]);
        }
    }
}

bool MetaStorageBackendManager::EnsureKeyInCache(RequestContext *request_context,
                                                 const KeyTypeVec &keys,
                                                 std::vector<ErrorCode> *out_results) noexcept {
    if (out_results) {
        out_results->assign(keys.size(), EC_OK);
    }
    if (keys.empty()) {
        return true;
    }
    std::vector<bool> exists_vec;
    std::vector<ErrorCode> exists_results = cache_backend_->Exists(request_context, keys, exists_vec);
    if (exists_results.size() != keys.size() || exists_vec.size() != keys.size()) {
        KVCM_LOG_ERROR("ensure cache Exists results[%lu] values[%lu] mismatch keys[%lu]",
                       exists_results.size(),
                       exists_vec.size(),
                       keys.size());
        if (out_results) {
            out_results->assign(keys.size(), EC_ERROR);
        }
        return false;
    }
    bool fill_succeeded = true;
    KeyTypeVec missing_keys;
    std::vector<size_t> missing_indices;
    for (size_t i = 0; i < keys.size(); ++i) {
        if (exists_results[i] != EC_OK && exists_results[i] != EC_NOENT) {
            if (!out_results) {
                return false;
            }
            (*out_results)[i] = exists_results[i];
            fill_succeeded = false;
            continue;
        }
        if (exists_results[i] == EC_NOENT || !exists_vec[i]) {
            missing_keys.emplace_back(keys[i]);
            missing_indices.push_back(i);
        }
    }
    // A deleted key may still exist in async Redis until its queued DEL runs.
    // Treat it as new instead of filling the cache with old fields or waiting on the queue.
    FilterRecoverFallbackKeys(missing_keys, missing_indices);
    if (missing_keys.empty()) {
        return fill_succeeded;
    }

    CacheLocationMapVector locations;
    PropertyMapVector properties;
    std::vector<ErrorCode> get_results = persistent_backend_->Get(request_context, missing_keys, locations, properties);
    if (get_results.size() != missing_keys.size() || locations.size() != missing_keys.size() ||
        properties.size() != missing_keys.size()) {
        KVCM_LOG_ERROR("ensure cache Get results[%lu] locations[%lu] properties[%lu] mismatch keys[%lu]",
                       get_results.size(),
                       locations.size(),
                       properties.size(),
                       missing_keys.size());
        if (out_results) {
            for (const size_t index : missing_indices) {
                (*out_results)[index] = EC_ERROR;
            }
        }
        return false;
    }
    // PutIfAbsent prevents a stale persistent read from overwriting a newer
    // dual-write that populated the cache after the Exists probe.
    std::vector<ErrorCode> put_results =
        cache_backend_->PutIfAbsent(request_context, missing_keys, locations, properties, get_results);
    if (put_results.size() != missing_keys.size()) {
        KVCM_LOG_ERROR(
            "ensure cache PutIfAbsent results[%lu] mismatch keys[%lu]", put_results.size(), missing_keys.size());
        if (out_results) {
            for (const size_t index : missing_indices) {
                (*out_results)[index] = EC_ERROR;
            }
        }
        return false;
    }
    RecordRecoveredReporters(locations, put_results);
    for (size_t i = 0; i < missing_keys.size(); ++i) {
        if (get_results[i] == EC_NOENT) {
            // The key is genuinely new. The following Upsert can safely
            // create it from the request's fields.
            continue;
        }
        if (get_results[i] != EC_OK || (put_results[i] != EC_OK && put_results[i] != EC_EXIST)) {
            KVCM_LOG_WARN("ensure key[%ld] in cache failed, get_ec[%d] put_ec[%d]",
                          missing_keys[i],
                          get_results[i],
                          put_results[i]);
            if (out_results) {
                (*out_results)[missing_indices[i]] = get_results[i] == EC_OK ? put_results[i] : get_results[i];
            }
            fill_succeeded = false;
        }
    }
    return fill_succeeded;
}

int64_t MetaStorageBackendManager::BackfillKeysToCache(const KeyTypeVec &keys,
                                                       const CacheLocationMapVector &locations,
                                                       const PropertyMapVector &properties,
                                                       const std::vector<ErrorCode> &get_error_codes,
                                                       int64_t max_locations_per_key,
                                                       int64_t max_key_shard_percent,
                                                       int64_t &out_skipped_dirty_keys,
                                                       bool &out_success) noexcept {
    out_success = false;
    out_skipped_dirty_keys = 0;
    if (get_error_codes.size() != keys.size() || locations.size() != keys.size() || properties.size() != keys.size()) {
        KVCM_LOG_ERROR("backfill results[%lu] locations[%lu] properties[%lu] mismatch keys[%lu], skip batch",
                       get_error_codes.size(),
                       locations.size(),
                       properties.size(),
                       keys.size());
        return 0;
    }
    for (size_t i = 0; i < keys.size(); ++i) {
        if (get_error_codes[i] != EC_OK && get_error_codes[i] != EC_NOENT) {
            KVCM_LOG_ERROR("backfill source read failed key[%ld] ec[%d], skip batch", keys[i], get_error_codes[i]);
            return 0;
        }
    }

    std::vector<ErrorCode> merged_error_codes = get_error_codes;
    const size_t max_entry_size = max_key_shard_percent > 0 ? cache_backend_->GetMaxEntrySize() : 0;
    std::vector<size_t> entry_bytes;
    if (max_entry_size > 0) {
        // Skip known tombstones before estimating. Deletes can still arrive during estimation.
        {
            std::shared_lock<std::shared_mutex> lock(deleted_keys_mutex_);
            if (!deleted_keys_.empty()) {
                for (size_t i = 0; i < keys.size(); ++i) {
                    if (deleted_keys_.count(keys[i]) > 0) {
                        merged_error_codes[i] = EC_NOENT;
                    }
                }
            }
        }
        entry_bytes.resize(keys.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            if (merged_error_codes[i] == EC_OK &&
                !ExceedsRecoverLocationLimit(locations[i].size(), max_locations_per_key) &&
                !cache_backend_->EstimateEntrySize(locations[i], properties[i], entry_bytes[i])) {
                entry_bytes[i] = 0;
            }
        }
    }

    std::vector<ErrorCode> put_results;
    std::vector<size_t> dirty_indices;
    bool has_valid_key = false;
    {
        // Recheck tombstones before either counting a dirty key or inserting a live one.
        std::shared_lock<std::shared_mutex> lock(deleted_keys_mutex_);
        for (size_t i = 0; i < keys.size(); ++i) {
            if (merged_error_codes[i] != EC_OK) {
                continue;
            }
            if (deleted_keys_.count(keys[i]) > 0) {
                merged_error_codes[i] = EC_NOENT;
            } else if (ExceedsRecoverLocationLimit(locations[i].size(), max_locations_per_key) ||
                       (max_entry_size > 0 &&
                        ExceedsRecoverShardLimit(entry_bytes[i], max_entry_size, max_key_shard_percent))) {
                merged_error_codes[i] = EC_NOENT;
                dirty_indices.push_back(i);
            } else {
                has_valid_key = true;
            }
        }
        if (has_valid_key) {
            put_results = cache_backend_->PutIfAbsent(nullptr, keys, locations, properties, merged_error_codes);
        }
    }
    out_skipped_dirty_keys = dirty_indices.size();
    for (size_t i : dirty_indices) {
        if (ExceedsRecoverLocationLimit(locations[i].size(), max_locations_per_key)) {
            KVCM_LOG_ERROR("recover skipping dirty key, instance_id[%s] key[%ld] location_count[%zu] "
                           "max_locations_per_key[%ld] reason[location_count]",
                           instance_id_.c_str(),
                           keys[i],
                           locations[i].size(),
                           max_locations_per_key);
            continue;
        }
        KVCM_LOG_ERROR(
            "recover skipping dirty key, instance_id[%s] key[%ld] location_count[%zu] estimated_bytes[%zu] "
            "max_entry_size[%zu] max_locations_per_key[%ld] max_key_shard_percent[%ld] reason[shard_percent]",
            instance_id_.c_str(),
            keys[i],
            locations[i].size(),
            entry_bytes[i],
            max_entry_size,
            max_locations_per_key,
            max_key_shard_percent);
    }
    if (!has_valid_key) {
        out_success = true;
        return 0;
    }
    if (put_results.size() != keys.size()) {
        KVCM_LOG_ERROR(
            "backfill PutIfAbsent results[%lu] mismatch keys[%lu], skip accounting", put_results.size(), keys.size());
        return 0;
    }
    RecordRecoveredReporters(locations, put_results);
    int64_t backfilled_count = 0;
    bool write_complete = true;
    for (size_t i = 0; i < keys.size(); ++i) {
        if (merged_error_codes[i] == EC_OK) {
            if (put_results[i] == EC_OK) {
                ++backfilled_count;
            } else if (put_results[i] != EC_EXIST) {
                KVCM_LOG_WARN("backfill PutIfAbsent failed key[%ld] ec[%d]", keys[i], put_results[i]);
                write_complete = false;
            }
        } else if (put_results[i] != merged_error_codes[i]) {
            // Conditional cache writes must preserve the source error for
            // skipped keys. EC_OK here could mean a tombstoned value was
            // inserted despite the guard, so never publish this cache.
            KVCM_LOG_WARN("backfill PutIfAbsent violated skip contract key[%ld] source_ec[%d] put_ec[%d]",
                          keys[i],
                          merged_error_codes[i],
                          put_results[i]);
            write_complete = false;
        }
    }
    out_success = write_complete;
    return backfilled_count;
}

ErrorCode MetaStorageBackendManager::SetMutationObserver(std::shared_ptr<MetadataMutationObserver> observer) noexcept {
    try {
        std::lock_guard lock(lifecycle_mutex_);
        if (observer && !opened_) {
            return EC_ERROR;
        }
        const auto previous = std::atomic_load(&mutation_observer_);
        if (previous == observer) {
            return EC_OK;
        }
        auto pipeline = std::atomic_load(&encoding_pipeline_);
        if (pipeline && observer) {
            return EC_MISMATCH;
        }
        if (pipeline) {
            const auto ec = pipeline->Close();
            std::atomic_store(&encoding_pipeline_, std::shared_ptr<MetadataEncodingPipeline>{});
            std::atomic_store(&mutation_observer_, std::shared_ptr<MetadataMutationObserver>{});
            mutation_observer_enabled_.store(false, std::memory_order_release);
            if (ec != EC_OK) {
                return ec;
            }
        }
        if (observer && ((memory_primary_ && replication_rocks_) || hot_best_effort_backup_)) {
            auto *rocks = dynamic_cast<MetaRocksBackend *>(persistent_backend_.get());
            if (rocks || hot_best_effort_backup_) {
                MetadataEncodingPipeline::Options options;
                options.lane_count = replication_lane_count_;
                options.worker_count = std::min<uint32_t>(replication_lane_count_, 8);
                options.sync_timeout_ms = replication_sync_timeout_ms_;
                options.force_enqueue = force_deleting_async_enqueue_;
                options.best_effort_backup = hot_best_effort_backup_;
                pipeline = std::make_shared<MetadataEncodingPipeline>(instance_id_, rocks, options);
                const auto ec = pipeline->Open();
                if (ec != EC_OK) {
                    return ec;
                }
                std::atomic_store(&encoding_pipeline_, std::move(pipeline));
            }
        }
        const bool enabled = static_cast<bool>(observer);
        std::atomic_store_explicit(&mutation_observer_, std::move(observer), std::memory_order_release);
        mutation_observer_enabled_.store(enabled, std::memory_order_release);
        return EC_OK;
    } catch (...) {
        return EC_ERROR;
    }
}

ErrorCode MetaStorageBackendManager::GetReplicationLaneCount(uint32_t &out) const noexcept {
    std::lock_guard<std::mutex> lock(lifecycle_mutex_);
    if (!opened_) {
        return EC_ERROR;
    }
    if ((!hot_best_effort_backup_ && (!memory_primary_ || !replication_rocks_ || !cache_backend_)) ||
        replication_lane_count_ == 0) {
        return EC_BADARGS;
    }
    if (GetRecoverState() != RecoverState::kRunning) {
        return EC_TIMEOUT;
    }
    out = replication_lane_count_;
    return EC_OK;
}

ErrorCode MetaStorageBackendManager::PrepareReplicationBaseline(const std::string &history_id,
                                                                uint32_t &lane_count) noexcept {
    try {
        std::lock_guard<std::mutex> lock(lifecycle_mutex_);
        if (!opened_) {
            return EC_ERROR;
        }
        if (!memory_primary_ || !replication_rocks_ || !cache_backend_ || history_id.empty()) {
            return EC_BADARGS;
        }
        if (GetRecoverState() != RecoverState::kRunning) {
            return EC_TIMEOUT;
        }
        std::string next;
        KeyVector keys;
        const auto error = cache_backend_->ListKeys(nullptr, SCAN_BASE_CURSOR, 1, next, keys);
        if (error != EC_OK || !keys.empty()) {
            return error == EC_OK ? EC_MISMATCH : error;
        }
        auto *rocks = dynamic_cast<MetaRocksBackend *>(persistent_backend_.get());
        if (!rocks) {
            return EC_BADARGS;
        }
        const auto initialized = rocks->InitializeReplication(history_id);
        if (initialized == EC_OK) {
            lane_count = replication_lane_count_;
        }
        return initialized;
    } catch (...) {
        return EC_ERROR;
    }
}

std::optional<std::vector<ErrorCode>> MetaStorageBackendManager::SubmitMutation(MetadataMutationKind kind,
                                                                                const KeyVector &keys,
                                                                                BatchMetaData *batch,
                                                                                const LocationIdsPerKey *location_ids,
                                                                                const std::vector<ErrorCode> &results,
                                                                                bool local_primary) noexcept {
    if ((!hot_best_effort_backup_ && (!local_primary || !memory_primary_ || !replication_rocks_)) ||
        GetRecoverState() != RecoverState::kRunning || !mutation_observer_enabled_.load(std::memory_order_acquire)) {
        return std::nullopt;
    }
    auto observer = std::atomic_load_explicit(&mutation_observer_, std::memory_order_acquire);
    if (!observer) {
        return std::nullopt;
    }
    const auto *locations = batch ? &batch->batch_locations : nullptr;
    const auto *properties = batch ? &batch->batch_properties : nullptr;
    if (const auto pipeline = std::atomic_load(&encoding_pipeline_)) {
        if (kind == MetadataMutationKind::kUpsert && batch) {
            static const std::vector<size_t> optional_backup;
            const auto &forced = hot_best_effort_backup_ ? optional_backup : batch->batch_secondary_admission_indices;
            return pipeline->SubmitUpsert(*batch, results, forced, std::move(observer));
        }
        return pipeline->Submit(kind, keys, locations, properties, location_ids, results, {}, std::move(observer));
    }
    try {
        const bool fields = kind == MetadataMutationKind::kPut || kind == MetadataMutationKind::kUpsert;
        const bool deleting = kind == MetadataMutationKind::kDelete || kind == MetadataMutationKind::kDeleteLocations;
        const bool invalid_fields = fields && (!locations || !properties || locations->size() != keys.size() ||
                                               properties->size() != keys.size());
        const bool invalid_erases =
            kind == MetadataMutationKind::kDeleteLocations && (!location_ids || location_ids->size() != keys.size());
        if (results.size() != keys.size() || invalid_fields || invalid_erases) {
            observer->OnCaptureFailure(instance_id_);
            return std::nullopt;
        }
        RedisLocationCodec codec;
        PreparedMetadataMutations captured;
        captured.reserve(keys.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            if (results[i] != EC_OK && !(deleting && results[i] == EC_NOENT)) {
                continue;
            }
            if (kind == MetadataMutationKind::kDeleteLocations && (*location_ids)[i].empty()) {
                continue;
            }
            MetadataMutation mutation(kind, keys[i]);
            if (fields) {
                mutation.fields = codec.SerializeToFieldMap((*locations)[i], (*properties)[i]);
            } else if (kind == MetadataMutationKind::kDeleteLocations) {
                mutation.erase_fields.reserve((*location_ids)[i].size());
                for (const auto &id : (*location_ids)[i]) {
                    mutation.erase_fields.push_back(PROPERTY_LOCATION_PREFIX + id);
                }
            }
            auto record = std::make_shared<MetadataReplicationRecord>(std::move(mutation));
            captured.push_back(std::move(record));
        }
        if (!captured.empty()) {
            observer->OnPreparedMutations(instance_id_, std::move(captured));
        }
        return std::nullopt;
    } catch (...) {
        observer->OnCaptureFailure(instance_id_);
        return std::nullopt;
    }
}

std::vector<ErrorCode> MetaStorageBackendManager::WritePrimary(RequestContext *request_context,
                                                               BatchMetaData &batch,
                                                               const WriteRoute &route,
                                                               bool replace) noexcept {
    auto write =
        [&](const KeyVector &keys, const CacheLocationMapVector &locations, const PropertyMapVector &properties) {
            return replace ? route.primary.Put(request_context, keys, locations, properties)
                           : route.primary.Upsert(request_context, keys, locations, properties);
        };
    if (!cache_backend_ || route.local_primary) {
        return write(batch.batch_keys, batch.batch_locations, batch.batch_properties);
    }
    std::vector<ErrorCode> results(batch.batch_keys.size(), EC_OK);
    bool rejected = false;
    for (size_t i = 0; i < results.size(); ++i) {
        results[i] = cache_backend_->CheckWriteCapacity(
            batch.batch_keys[i], batch.batch_locations[i], batch.batch_properties[i], replace);
        rejected = rejected || results[i] != EC_OK;
    }
    if (!rejected) {
        return write(batch.batch_keys, batch.batch_locations, batch.batch_properties);
    }
    KeyVector keys;
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    std::vector<size_t> indices;
    for (size_t i = 0; i < results.size(); ++i) {
        if (results[i] == EC_OK) {
            keys.push_back(batch.batch_keys[i]);
            locations.push_back(batch.batch_locations[i]);
            properties.push_back(batch.batch_properties[i]);
            indices.push_back(i);
        }
    }
    if (!keys.empty()) {
        const std::vector<ErrorCode> written = write(keys, locations, properties);
        const bool valid = written.size() == indices.size();
        if (!valid) {
            KVCM_LOG_ERROR("primary write results[%lu] mismatch keys[%lu]", written.size(), indices.size());
        }
        for (size_t i = 0; i < indices.size(); ++i) {
            results[indices[i]] = valid ? written[i] : EC_ERROR;
        }
    }
    return results;
}

std::vector<ErrorCode> MetaStorageBackendManager::Put(RequestContext *request_context, BatchMetaData &batch) noexcept {
    const KeyVector &keys = batch.batch_keys;
    batch.EnsureLocationsAndPropertiesResized();
    CacheLocationMapVector &locations = batch.batch_locations;
    PropertyMapVector &properties = batch.batch_properties;
    const WriteRoute route =
        GetWriteRoute(memory_primary_ && recover_state_.load(std::memory_order_acquire) == RecoverState::kRunning);
    const int64_t cache_begin = route.local_primary ? TimestampUtil::GetCurrentTimeUs() : 0;
    std::vector<ErrorCode> primary_results = WritePrimary(request_context, batch, route, true);
    if (route.local_primary && request_context) {
        auto *mc = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
        KVCM_METRICS_COLLECTOR_SET_METRICS(
            mc, meta_indexer, cache_backend_put_time_us, TimestampUtil::GetCurrentTimeUs() - cache_begin);
    }
    auto queued =
        SubmitMutation(MetadataMutationKind::kPut, keys, &batch, nullptr, primary_results, route.local_primary);
    if (primary_results.size() != keys.size()) {
        KVCM_LOG_ERROR("primary Put results[%lu] mismatch keys[%lu]", primary_results.size(), keys.size());
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }
    if (!route.secondary) {
        return primary_results;
    }
    const int64_t secondary_begin = route.local_primary ? 0 : TimestampUtil::GetCurrentTimeUs();
    auto secondary_results = queued
                                 ? std::move(*queued)
                                 : route.secondary->Put(request_context, keys, locations, properties, primary_results);
    if (!route.local_primary && request_context) {
        auto *mc = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
        KVCM_METRICS_COLLECTOR_SET_METRICS(
            mc, meta_indexer, cache_backend_put_time_us, TimestampUtil::GetCurrentTimeUs() - secondary_begin);
    }
    if (route.local_primary) {
        return primary_results;
    }
    if (secondary_results.size() != keys.size()) {
        KVCM_LOG_ERROR("secondary Put results[%lu] mismatch keys[%lu]", secondary_results.size(), keys.size());
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }
    return secondary_results;
}

std::vector<ErrorCode> MetaStorageBackendManager::Upsert(RequestContext *request_context,
                                                         BatchMetaData &batch) noexcept {
    const KeyVector &keys = batch.batch_keys;
    batch.EnsureLocationsAndPropertiesResized();

    const WriteRoute route =
        GetWriteRoute(memory_primary_ && recover_state_.load(std::memory_order_acquire) == RecoverState::kRunning);
    // Upsert may touch only a subset of fields, so missing Recover keys must
    // be filled first to avoid overwriting unmentioned fields with empty values.
    if (cache_backend_ && recover_state_.load(std::memory_order_acquire) == RecoverState::kRecover) {
        if (!EnsureKeyInCache(request_context, keys)) {
            return std::vector<ErrorCode>(keys.size(), EC_ERROR);
        }
    }
    const int64_t cache_begin = route.local_primary ? TimestampUtil::GetCurrentTimeUs() : 0;
    std::vector<ErrorCode> primary_results = WritePrimary(request_context, batch, route, false);
    if (route.local_primary && request_context) {
        auto *mc = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
        KVCM_METRICS_COLLECTOR_SET_METRICS(
            mc, meta_indexer, cache_backend_upsert_time_us, TimestampUtil::GetCurrentTimeUs() - cache_begin);
    }
    return FinishUpsert(request_context, batch, route, std::move(primary_results));
}

std::vector<ErrorCode> MetaStorageBackendManager::FinishUpsert(RequestContext *request_context,
                                                               BatchMetaData &batch,
                                                               const WriteRoute &route,
                                                               std::vector<ErrorCode> primary_results) noexcept {
    const auto &keys = batch.batch_keys;
    auto &locations = batch.batch_locations;
    auto &properties = batch.batch_properties;
    auto queued =
        SubmitMutation(MetadataMutationKind::kUpsert, keys, &batch, nullptr, primary_results, route.local_primary);
    if (primary_results.size() != keys.size()) {
        KVCM_LOG_ERROR("primary Upsert results[%lu] mismatch keys[%lu]", primary_results.size(), keys.size());
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }
    if (!route.secondary) {
        return primary_results;
    }
    const int64_t secondary_begin = route.local_primary ? 0 : TimestampUtil::GetCurrentTimeUs();
    auto secondary_results =
        queued ? std::move(*queued)
               : route.secondary->Upsert(request_context, keys, locations, properties, primary_results);
    if (!route.local_primary && request_context) {
        auto *mc = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
        KVCM_METRICS_COLLECTOR_SET_METRICS(
            mc, meta_indexer, cache_backend_upsert_time_us, TimestampUtil::GetCurrentTimeUs() - secondary_begin);
    }
    if (route.local_primary) {
        if (hot_best_effort_backup_) {
            return primary_results;
        }
        // A DELETING value authorizes a later physical delete after Sync. Its
        // backup must have entered the secondary queue before this Upsert can
        // report success; ordinary memory-primary writes remain best-effort.
        assert(secondary_results.size() == keys.size());
        if (force_deleting_async_enqueue_ && !queued) {
            KeyVector forced_keys;
            CacheLocationMapVector forced_locations;
            PropertyMapVector forced_properties;
            std::vector<size_t> forced_indices;
            for (const size_t i : batch.batch_secondary_admission_indices) {
                assert(i < keys.size());
                if (primary_results[i] == EC_OK && secondary_results[i] != EC_OK) {
                    forced_keys.push_back(keys[i]);
                    forced_indices.push_back(i);
                    forced_locations.push_back(std::move(locations[i]));
                    forced_properties.push_back(std::move(properties[i]));
                }
            }
            if (!forced_keys.empty()) {
                const auto forced_results =
                    route.secondary->ForceUpsert(request_context, forced_keys, forced_locations, forced_properties);
                assert(forced_results.size() == forced_indices.size());
                for (size_t i = 0; i < forced_indices.size(); ++i) {
                    secondary_results[forced_indices[i]] = forced_results[i];
                }
            }
        }
        for (const size_t i : batch.batch_secondary_admission_indices) {
            assert(i < keys.size());
            if (primary_results[i] == EC_OK && secondary_results[i] != EC_OK) {
                primary_results[i] = secondary_results[i];
            }
        }
        return primary_results;
    }
    if (secondary_results.size() != keys.size()) {
        KVCM_LOG_ERROR("secondary Upsert results[%lu] mismatch keys[%lu]", secondary_results.size(), keys.size());
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }
    return secondary_results;
}

ErrorCode MetaStorageBackendManager::CompareAndUpsertLocations(RequestContext *request_context,
                                                               KeyType key,
                                                               const CacheLocationMap &expected,
                                                               const CacheLocationMap &replacement) noexcept {
    if ((memory_primary_ && replication_rocks_) || hot_best_effort_backup_) {
        // A replay may arrive after a diskless takeover. Compare against the serving
        // Local rows and publish the swap (including its tombstone) as one mutation.
        const auto route = GetWriteRoute(memory_primary_);
        const auto ec = route.primary.CompareAndUpsertLocations(request_context, key, expected, replacement);
        if (ec != EC_OK) {
            return ec;
        }
        BatchMetaData batch;
        batch.batch_keys = {key};
        batch.batch_locations = {replacement};
        batch.batch_properties.resize(1);
        batch.batch_secondary_admission_indices = {0};
        return FinishUpsert(request_context, batch, route, {ec}).front();
    }
    const auto ec = persistent_backend_->CompareAndUpsertLocations(request_context, key, expected, replacement);
    if (ec != EC_OK || !cache_backend_) {
        return ec;
    }
    const auto mirror = cache_backend_->Upsert(request_context, {key}, {replacement}, {{}});
    return mirror.size() == 1 ? mirror[0] : EC_ERROR;
}

std::vector<ErrorCode> MetaStorageBackendManager::UpsertSingleLocations(RequestContext *request_context,
                                                                        const KeyVector &keys,
                                                                        const LocationIdRefVector &location_ids,
                                                                        const CacheLocationVector &locations) noexcept {
    if (!SupportsSingleLocationRmw()) {
        KVCM_LOG_ERROR("single-location upsert requires a pure local metadata backend");
        return std::vector<ErrorCode>(keys.size(), EC_UNIMPLEMENTED);
    }
    return persistent_backend_->UpsertSingleLocations(request_context, keys, location_ids, locations);
}

void MetaStorageBackendManager::PrepareSingleLocationRmwScratch(size_t max_count,
                                                                SingleLocationRmwScratch &scratch) noexcept {
    if (!SupportsSingleLocationRmw()) {
        return;
    }
    static_cast<MetaLocalBackend *>(persistent_backend_.get())->PrepareSingleLocationRmwScratch(max_count, scratch);
}

void MetaStorageBackendManager::UpsertSingleLocationsInto(RequestContext *request_context,
                                                          const KeyVector &keys,
                                                          const LocationIdRefVector &location_ids,
                                                          const CacheLocationVector &locations,
                                                          std::vector<ErrorCode> &out_results,
                                                          SingleLocationRmwScratch &scratch) noexcept {
    if (!SupportsSingleLocationRmw()) {
        KVCM_LOG_ERROR("single-location upsert requires a pure local metadata backend");
        out_results.assign(keys.size(), EC_UNIMPLEMENTED);
        return;
    }
    static_cast<MetaLocalBackend *>(persistent_backend_.get())
        ->UpsertSingleLocationsInto(request_context, keys, location_ids, locations, out_results, scratch);
}

void MetaStorageBackendManager::UpsertSingleLocationsUsingRetainedHandlesInto(
    RequestContext *request_context,
    const KeyVector &keys,
    const LocationIdRefVector &location_ids,
    CacheLocationVector &locations,
    const std::vector<size_t> &read_indices,
    std::vector<ErrorCode> &out_results,
    SingleLocationRmwScratch &scratch) noexcept {
    if (!SupportsSingleLocationRmw()) {
        KVCM_LOG_ERROR("retained-handle single-location upsert requires a pure local metadata backend");
        out_results.assign(keys.size(), EC_UNIMPLEMENTED);
        scratch.ReleaseRetainedHandles();
        return;
    }
    static_cast<MetaLocalBackend *>(persistent_backend_.get())
        ->UpsertSingleLocationsUsingRetainedHandlesInto(
            request_context, keys, location_ids, locations, read_indices, out_results, scratch);
}

std::vector<ErrorCode> MetaStorageBackendManager::Delete(RequestContext *request_context,
                                                         const KeyVector &keys) noexcept {
    const WriteRoute route =
        GetWriteRoute(memory_primary_ && recover_state_.load(std::memory_order_acquire) == RecoverState::kRunning);
    const int64_t cache_begin = route.local_primary ? TimestampUtil::GetCurrentTimeUs() : 0;
    std::vector<ErrorCode> primary_results = route.primary.Delete(request_context, keys);
    if (route.local_primary && request_context) {
        auto *mc = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
        KVCM_METRICS_COLLECTOR_SET_METRICS(
            mc, meta_indexer, cache_backend_delete_time_us, TimestampUtil::GetCurrentTimeUs() - cache_begin);
    }
    auto queued =
        SubmitMutation(MetadataMutationKind::kDelete, keys, nullptr, nullptr, primary_results, route.local_primary);
    if (primary_results.size() != keys.size()) {
        KVCM_LOG_ERROR("primary Delete results[%lu] mismatch keys[%lu]", primary_results.size(), keys.size());
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }
    RecordRecoverDeletedKeys(keys, primary_results);
    if (!route.secondary) {
        return primary_results;
    }
    const int64_t secondary_begin = route.local_primary ? 0 : TimestampUtil::GetCurrentTimeUs();
    auto secondary_results =
        queued ? std::move(*queued) : route.secondary->Delete(request_context, keys, primary_results);
    if (!route.local_primary && request_context) {
        auto *mc = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
        KVCM_METRICS_COLLECTOR_SET_METRICS(
            mc, meta_indexer, cache_backend_delete_time_us, TimestampUtil::GetCurrentTimeUs() - secondary_begin);
    }
    if (route.local_primary) {
        return primary_results;
    }
    if (secondary_results.size() != keys.size()) {
        KVCM_LOG_ERROR("secondary Delete results[%lu] mismatch keys[%lu]", secondary_results.size(), keys.size());
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }
    return secondary_results;
}

std::vector<ErrorCode> MetaStorageBackendManager::Delete(RequestContext *request_context,
                                                         const KeyVector &keys,
                                                         const LocationIdsPerKey &location_ids,
                                                         int32_t &out_reclaimed_count) noexcept {
    out_reclaimed_count = 0;
    if (keys.empty()) {
        return {};
    }
    if (location_ids.size() != keys.size()) {
        return std::vector<ErrorCode>(keys.size(), EC_BADARGS);
    }

    const WriteRoute route =
        GetWriteRoute(memory_primary_ && recover_state_.load(std::memory_order_acquire) == RecoverState::kRunning);
    // Partial-delete during Recover: fill cache from persistent first so
    // the conditional mirror write below has the full pre-restart field set
    // to delete against (and async backfill cannot later overwrite us).
    if (cache_backend_ && recover_state_.load(std::memory_order_acquire) == RecoverState::kRecover) {
        if (!EnsureKeyInCache(request_context, keys)) {
            return std::vector<ErrorCode>(keys.size(), EC_ERROR);
        }
    }

    const int64_t cache_begin = route.local_primary ? TimestampUtil::GetCurrentTimeUs() : 0;
    std::vector<ErrorCode> primary_results = route.primary.DeleteLocations(request_context, keys, location_ids);
    if (route.local_primary && request_context) {
        auto *mc = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
        KVCM_METRICS_COLLECTOR_SET_METRICS(
            mc, meta_indexer, cache_backend_delete_time_us, TimestampUtil::GetCurrentTimeUs() - cache_begin);
    }
    auto queued = SubmitMutation(
        MetadataMutationKind::kDeleteLocations, keys, nullptr, &location_ids, primary_results, route.local_primary);
    if (primary_results.size() != keys.size()) {
        KVCM_LOG_ERROR("primary DeleteLocations results[%lu] mismatch keys[%lu]", primary_results.size(), keys.size());
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }
    std::vector<ErrorCode> secondary_results;
    if (route.secondary) {
        const int64_t secondary_begin = route.local_primary ? 0 : TimestampUtil::GetCurrentTimeUs();
        secondary_results =
            queued ? std::move(*queued)
                   : route.secondary->DeleteLocations(request_context, keys, location_ids, primary_results);
        if (!route.local_primary && request_context) {
            auto *mc = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
            KVCM_METRICS_COLLECTOR_SET_METRICS(
                mc, meta_indexer, cache_backend_delete_time_us, TimestampUtil::GetCurrentTimeUs() - secondary_begin);
        }
    }
    const std::vector<ErrorCode> &results =
        route.local_primary || !route.secondary ? primary_results : secondary_results;
    if (results.size() != keys.size()) {
        KVCM_LOG_ERROR("DeleteLocations results[%lu] mismatch keys[%lu]", results.size(), keys.size());
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }

    out_reclaimed_count = MaybeReclaimEmptyKeys(request_context, keys, results);
    return route.local_primary || !route.secondary ? std::move(primary_results) : std::move(secondary_results);
}

ErrorCode MetaStorageBackendManager::TrimPersistentOrphans(RequestContext *request_context,
                                                           const KeyVector &keys,
                                                           KeyVector &out_trimmed_keys) noexcept {
    out_trimmed_keys.clear();
    std::vector<bool> local_exists;
    const auto exists_results = cache_backend_->Exists(request_context, keys, local_exists);
    if (exists_results.size() != keys.size() || local_exists.size() != keys.size()) {
        KVCM_LOG_ERROR("trim persistent orphan Exists results[%lu] values[%lu] mismatch keys[%lu]",
                       exists_results.size(),
                       local_exists.size(),
                       keys.size());
        return EC_MISMATCH;
    }

    out_trimmed_keys.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        if (exists_results[i] != EC_OK) {
            out_trimmed_keys.clear();
            return exists_results[i];
        }
        if (!local_exists[i]) {
            out_trimmed_keys.push_back(keys[i]);
        }
    }
    if (out_trimmed_keys.empty()) {
        return EC_OK;
    }

    const auto pipeline = std::atomic_load(&encoding_pipeline_);
    const auto delete_results = pipeline ? pipeline->SubmitDiskDeletes(out_trimmed_keys)
                                         : persistent_backend_->ForceDelete(request_context, out_trimmed_keys);
    if (delete_results.size() != out_trimmed_keys.size()) {
        KVCM_LOG_ERROR("trim persistent orphan Delete results[%lu] mismatch keys[%lu]",
                       delete_results.size(),
                       out_trimmed_keys.size());
        return EC_MISMATCH;
    }

    ErrorCode ec = EC_OK;
    size_t successful_count = 0;
    for (size_t i = 0; i < delete_results.size(); ++i) {
        if (delete_results[i] == EC_OK || delete_results[i] == EC_NOENT) {
            out_trimmed_keys[successful_count++] = out_trimmed_keys[i];
        } else if (ec == EC_OK) {
            ec = delete_results[i];
        }
    }
    out_trimmed_keys.resize(successful_count);
    return ec;
}

std::pair<ErrorCode, bool> MetaStorageBackendManager::RetireLocationTombstone(RequestContext *request_context,
                                                                              KeyType key,
                                                                              const CacheLocation &expected) noexcept {
    const KeyVector keys{key};
    const LocationIdsPerKey ids{{expected.id()}};
    const auto read_expected = [&](MetaStorageBackend &backend) {
        LocationsPerKey locations;
        const auto results = backend.GetLocationsForMaintenance(request_context, keys, ids, locations);
        if (results.size() != 1 || results[0].size() != 1 || locations.size() != 1 || locations[0].size() != 1) {
            return EC_ERROR;
        }
        const auto ec = results[0][0];
        const auto &row = locations[0][0];
        if ((ec == EC_OK && (!row || !row->Equals(expected))) || (ec == EC_NOENT && row)) {
            return EC_MISMATCH;
        }
        return ec;
    };
    const auto remove_field = [&](MetaStorageBackend &backend) {
        auto results = backend.DeleteLocationsForMaintenance(request_context, keys, ids);
        return results.size() == 1 ? results[0] : EC_ERROR;
    };
    const auto hot_ec = cache_backend_ ? read_expected(*cache_backend_) : EC_OK;
    if (hot_ec != EC_OK && hot_ec != EC_NOENT) {
        return {hot_ec, false};
    }
    if (memory_primary_ || hot_best_effort_backup_) {
        const auto current = cache_backend_ ? hot_ec : read_expected(*persistent_backend_);
        if (current == EC_NOENT) {
            return {EC_OK, false};
        }
        if (current != EC_OK) {
            return {current, false};
        }
        const auto route = GetWriteRoute(memory_primary_);
        const auto removed = remove_field(route.primary);
        if (removed == EC_OK) {
            const auto queued = SubmitMutation(
                MetadataMutationKind::kDeleteLocations, keys, nullptr, &ids, {removed}, route.local_primary);
            if (!queued && route.secondary) {
                route.secondary->DeleteLocationsForMaintenance(request_context, keys, ids, {removed});
            }
        }
        return {removed, removed == EC_OK};
    }
    if (!Sync(keys)) {
        return {EC_TIMEOUT, false};
    }
    const auto primary_ec = read_expected(*persistent_backend_);
    if (primary_ec != EC_OK && primary_ec != EC_NOENT) {
        return {primary_ec, false};
    }
    ErrorCode removed = EC_NOENT;
    if (primary_ec == EC_OK) {
        if (hot_ec == EC_NOENT) {
            return {EC_MISMATCH, false};
        }
        removed = remove_field(*persistent_backend_);
        if (!Sync(keys)) {
            return {EC_TIMEOUT, false};
        }
    }
    // A later queue barrier can succeed even if an earlier HDEL failed.
    LocationIdsPerKey remaining;
    const auto readback = persistent_backend_->GetLocationIdsForMaintenance(request_context, keys, remaining);
    if (readback.size() != 1 || remaining.size() != 1 || (readback[0] != EC_OK && readback[0] != EC_NOENT) ||
        std::find(remaining[0].begin(), remaining[0].end(), expected.id()) != remaining[0].end()) {
        return {removed == EC_OK || removed == EC_NOENT ? EC_ERROR : removed, false};
    }
    if (cache_backend_ && hot_ec == EC_OK) {
        const auto settled = remove_field(*cache_backend_);
        return {settled, settled == EC_OK};
    }
    return {EC_OK, !cache_backend_ && removed == EC_OK};
}

std::vector<ErrorCode> MetaStorageBackendManager::DeleteLocationsForMaintenance(RequestContext *request_context,
                                                                                const KeyVector &keys,
                                                                                const LocationIdsPerKey &location_ids,
                                                                                int32_t &out_reclaimed_count,
                                                                                bool local_primary,
                                                                                bool allow_whole_key_delete) noexcept {
    out_reclaimed_count = 0;
    if (keys.empty()) {
        return {};
    }
    if (keys.size() != location_ids.size()) {
        return std::vector<ErrorCode>(keys.size(), EC_BADARGS);
    }
    const bool recovering = cache_backend_ && GetRecoverState() == RecoverState::kRecover;

    // Cached maintenance validates the complete hot key under the caller's
    // shard lock. Redis can still contain siblings whose removal is queued;
    // consulting those stale IDs would leave an empty hot key unreclaimed.
    // The read source is independent of the captured deletion write route.
    const WriteRoute route = GetWriteRoute(local_primary);
    auto &read_backend = cache_backend_ ? *cache_backend_ : route.primary;
    LocationIdsPerKey existing_location_ids;
    const auto id_ecs = read_backend.GetLocationIdsForMaintenance(request_context, keys, existing_location_ids);

    const char *read_layer = cache_backend_ ? "cache" : "primary";
    if (id_ecs.size() != keys.size() || existing_location_ids.size() != keys.size()) {
        KVCM_LOG_ERROR("%s maintenance location-id results[%lu] values[%lu] mismatch keys[%lu]",
                       read_layer,
                       id_ecs.size(),
                       existing_location_ids.size(),
                       keys.size());
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }

    std::vector<ErrorCode> results(keys.size(), EC_OK);
    std::vector<size_t> whole_key_indexes;
    std::vector<size_t> target_only_indexes;
    for (size_t i = 0; i < keys.size(); ++i) {
        if (id_ecs[i] != EC_OK && id_ecs[i] != EC_NOENT) {
            results[i] = id_ecs[i];
            continue;
        }
        if (id_ecs[i] == EC_NOENT && !existing_location_ids[i].empty()) {
            KVCM_LOG_ERROR(
                "%s maintenance location-id read returned NOENT with values for key[%ld]", read_layer, keys[i]);
            results[i] = EC_ERROR;
            continue;
        }
        if (location_ids[i].empty()) {
            continue;
        }
        if (cache_backend_ && id_ecs[i] == EC_NOENT) {
            // Normal RMW skips missing hot targets at its initial read. Keep
            // a defensive admission gate for direct callers during Recover.
            results[i] = recovering ? EC_OUT_OF_LIMIT : EC_NOENT;
            continue;
        }
        if (cache_backend_ &&
            std::none_of(
                existing_location_ids[i].begin(), existing_location_ids[i].end(), [&](const LocationId &existing_id) {
                    return std::find(location_ids[i].begin(), location_ids[i].end(), existing_id) !=
                           location_ids[i].end();
                })) {
            // An empty hot key or a stale target list is not a whole-key
            // deletion candidate. At least one current target must remain.
            results[i] = EC_NOENT;
            continue;
        }
        const bool delete_whole_key =
            allow_whole_key_delete &&
            std::all_of(
                existing_location_ids[i].begin(), existing_location_ids[i].end(), [&](const LocationId &existing_id) {
                    return std::find(location_ids[i].begin(), location_ids[i].end(), existing_id) !=
                           location_ids[i].end();
                });
        if (delete_whole_key) {
            whole_key_indexes.push_back(i);
        } else {
            target_only_indexes.push_back(i);
        }
    }

    if (!target_only_indexes.empty()) {
        KeyVector target_keys;
        LocationIdsPerKey target_location_ids;
        target_keys.reserve(target_only_indexes.size());
        target_location_ids.reserve(target_only_indexes.size());
        for (const size_t index : target_only_indexes) {
            target_keys.push_back(keys[index]);
            target_location_ids.push_back(location_ids[index]);
        }

        std::vector<ErrorCode> primary_results =
            route.primary.DeleteLocationsForMaintenance(request_context, target_keys, target_location_ids);
        auto queued = SubmitMutation(MetadataMutationKind::kDeleteLocations,
                                     target_keys,
                                     nullptr,
                                     &target_location_ids,
                                     primary_results,
                                     route.local_primary);
        if (primary_results.size() != target_only_indexes.size()) {
            KVCM_LOG_ERROR("primary maintenance target delete results[%lu] mismatch keys[%lu]",
                           primary_results.size(),
                           target_only_indexes.size());
            primary_results.assign(target_only_indexes.size(), EC_ERROR);
        }
        std::vector<ErrorCode> target_results = primary_results;
        if (route.secondary) {
            auto secondary_results = queued ? std::move(*queued)
                                            : route.secondary->DeleteLocationsForMaintenance(
                                                  request_context, target_keys, target_location_ids, primary_results);
            if (!route.local_primary) {
                target_results = std::move(secondary_results);
            }
            if (!route.local_primary && target_results.size() != target_only_indexes.size()) {
                KVCM_LOG_ERROR("secondary maintenance target delete results[%lu] mismatch keys[%lu]",
                               target_results.size(),
                               target_only_indexes.size());
                target_results.assign(target_only_indexes.size(), EC_ERROR);
            }
        }
        for (size_t i = 0; i < target_only_indexes.size(); ++i) {
            const ErrorCode persistent_ec = primary_results[i];
            const ErrorCode hot_ec = target_results[i];
            if (persistent_ec != EC_OK && persistent_ec != EC_NOENT) {
                results[target_only_indexes[i]] = persistent_ec;
            } else if (hot_ec != EC_OK && hot_ec != EC_NOENT) {
                results[target_only_indexes[i]] = hot_ec;
            } else if (persistent_ec == EC_OK || hot_ec == EC_OK) {
                // Either layer actually removed the logical target. Report
                // success so storage usage is accounted exactly once even if
                // the other layer had already converged to NOENT.
                results[target_only_indexes[i]] = EC_OK;
            } else {
                results[target_only_indexes[i]] = EC_NOENT;
            }
        }
    }

    if (!whole_key_indexes.empty()) {
        KeyVector whole_keys;
        whole_keys.reserve(whole_key_indexes.size());
        for (const size_t index : whole_key_indexes) {
            whole_keys.push_back(keys[index]);
        }

        std::vector<ErrorCode> primary_results = route.primary.Delete(request_context, whole_keys);
        auto queued = SubmitMutation(
            MetadataMutationKind::kDelete, whole_keys, nullptr, nullptr, primary_results, route.local_primary);
        if (primary_results.size() != whole_key_indexes.size()) {
            KVCM_LOG_ERROR("primary maintenance whole-key delete results[%lu] mismatch keys[%lu]",
                           primary_results.size(),
                           whole_key_indexes.size());
            primary_results.assign(whole_key_indexes.size(), EC_ERROR);
        }
        // Register before removing the hot key. Backfill either precedes the
        // hot delete, or observes this marker under deleted_keys_mutex_.
        RecordRecoverDeletedKeys(whole_keys, primary_results);
        std::vector<ErrorCode> whole_results = primary_results;
        if (route.secondary) {
            // A key already absent from persistent still needs its hot copy
            // removed in the original mode. Normalize only that local gate;
            // async Redis accepts NOENT as an idempotent backup delete.
            auto secondary_gate = primary_results;
            if (!route.local_primary) {
                for (auto &ec : secondary_gate) {
                    if (ec == EC_NOENT) {
                        ec = EC_OK;
                    }
                }
            }
            auto secondary_results =
                queued ? std::move(*queued) : route.secondary->Delete(request_context, whole_keys, secondary_gate);
            if (!route.local_primary) {
                whole_results = std::move(secondary_results);
            }
            if (!route.local_primary && whole_results.size() != whole_key_indexes.size()) {
                KVCM_LOG_ERROR("secondary maintenance whole-key delete results[%lu] mismatch keys[%lu]",
                               whole_results.size(),
                               whole_key_indexes.size());
                whole_results.assign(whole_key_indexes.size(), EC_ERROR);
            }
        }

        std::unordered_set<KeyType> reclaimed_keys;
        for (size_t i = 0; i < whole_key_indexes.size(); ++i) {
            const size_t original_index = whole_key_indexes[i];
            if (whole_results[i] != EC_OK && whole_results[i] != EC_NOENT) {
                results[original_index] = whole_results[i];
                continue;
            }
            results[original_index] = EC_OK;
            // The preceding expected-value read admitted at least one target.
            // Count a converged whole-key action once even when one layer was
            // already missing due to an earlier partial attempt.
            reclaimed_keys.insert(keys[original_index]);
        }
        out_reclaimed_count = static_cast<int32_t>(reclaimed_keys.size());
    }
    return results;
}

int32_t MetaStorageBackendManager::MaybeReclaimEmptyKeys(RequestContext *request_context,
                                                         const KeyVector &keys,
                                                         const std::vector<ErrorCode> &delete_results) noexcept {
    if (delete_results.size() != keys.size()) {
        KVCM_LOG_ERROR(
            "delete results[%lu] mismatch keys[%lu], skip empty-key reclamation", delete_results.size(), keys.size());
        return 0;
    }

    KeyVector candidate_keys;
    std::unordered_set<KeyType> seen_candidates;
    candidate_keys.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        // A single block may contribute several location-deletion tasks to one
        // RMW batch.  Reclaim and account for that block at most once even when
        // several of its locations become empty in the same request.
        if (delete_results[i] == EC_OK && seen_candidates.insert(keys[i]).second) {
            candidate_keys.push_back(keys[i]);
        }
    }
    if (candidate_keys.empty()) {
        return 0;
    }

    std::vector<bool> has_locations;
    std::vector<ErrorCode> exists_ecs;
    if (cache_backend_) {
        exists_ecs = cache_backend_->ExistsLocation(request_context, candidate_keys, has_locations);
    } else {
        exists_ecs = persistent_backend_->ExistsLocation(request_context, candidate_keys, has_locations);
    }
    if (exists_ecs.size() != candidate_keys.size() || has_locations.size() != candidate_keys.size()) {
        KVCM_LOG_ERROR("ExistsLocation results[%lu] values[%lu] mismatch candidate keys[%lu], "
                       "skip empty-key reclamation",
                       exists_ecs.size(),
                       has_locations.size(),
                       candidate_keys.size());
        return 0;
    }

    KeyVector reclaimed_keys;
    for (size_t i = 0; i < candidate_keys.size(); ++i) {
        if (exists_ecs[i] == EC_OK && !has_locations[i]) {
            reclaimed_keys.push_back(candidate_keys[i]);
        }
    }
    if (reclaimed_keys.empty()) {
        return 0;
    }

    std::vector<ErrorCode> whole_ecs = Delete(request_context, reclaimed_keys);
    if (whole_ecs.size() != reclaimed_keys.size()) {
        KVCM_LOG_ERROR("whole-key delete results[%lu] mismatch reclaimed keys[%lu], "
                       "skip key-count adjustment",
                       whole_ecs.size(),
                       reclaimed_keys.size());
        return 0;
    }
    int32_t reclaimed = 0;
    for (const ErrorCode ec : whole_ecs) {
        if (ec == EC_OK || ec == EC_NOENT) {
            ++reclaimed;
        }
    }
    return reclaimed;
}

std::vector<ErrorCode> MetaStorageBackendManager::Get(RequestContext *request_context,
                                                      const KeyVector &keys,
                                                      CacheLocationMapVector &out_locations,
                                                      PropertyMapVector &out_properties) noexcept {
    if (!cache_backend_) {
        return persistent_backend_->Get(request_context, keys, out_locations, out_properties);
    }

    std::vector<ErrorCode> results = cache_backend_->Get(request_context, keys, out_locations, out_properties);
    if (results.size() != keys.size() || out_locations.size() != keys.size() || out_properties.size() != keys.size()) {
        KVCM_LOG_ERROR("cache Get results[%lu] locations[%lu] properties[%lu] mismatch keys[%lu]",
                       results.size(),
                       out_locations.size(),
                       out_properties.size(),
                       keys.size());
        results.assign(keys.size(), EC_ERROR);
        out_locations.assign(keys.size(), CacheLocationMap{});
        out_properties.assign(keys.size(), PropertyMap{});
    }
    if (recover_state_.load(std::memory_order_acquire) == RecoverState::kRunning) {
        return results;
    }

    auto [missing_keys, missing_indices] = CollectMissingKeys(keys, results);
    for (const size_t index : missing_indices) {
        out_locations[index].clear();
        out_properties[index].clear();
    }
    FilterRecoverFallbackKeys(missing_keys, missing_indices);
    if (missing_keys.empty()) {
        return results;
    }

    CacheLocationMapVector persistent_locations;
    PropertyMapVector persistent_properties;
    std::vector<ErrorCode> persistent_results =
        persistent_backend_->Get(request_context, missing_keys, persistent_locations, persistent_properties);
    if (missing_keys.size() != persistent_results.size() || missing_keys.size() != persistent_locations.size() ||
        missing_keys.size() != persistent_properties.size()) {
        KVCM_LOG_ERROR("persistent Get size mismatch: results[%lu] locations[%lu] properties[%lu] vs keys[%lu]",
                       persistent_results.size(),
                       persistent_locations.size(),
                       persistent_properties.size(),
                       missing_keys.size());
        for (size_t i = 0; i < missing_keys.size(); ++i) {
            const size_t original_idx = missing_indices[i];
            results[original_idx] = EC_ERROR;
            out_locations[original_idx].clear();
            out_properties[original_idx].clear();
        }
        return results;
    }
    for (size_t i = 0; i < missing_keys.size(); ++i) {
        const size_t original_idx = missing_indices[i];
        results[original_idx] = persistent_results[i];
        if (persistent_results[i] == EC_OK) {
            out_locations[original_idx] = std::move(persistent_locations[i]);
            out_properties[original_idx] = std::move(persistent_properties[i]);
        }
    }
    return results;
}

std::vector<ErrorCode> MetaStorageBackendManager::GetLocations(RequestContext *request_context,
                                                               const KeyVector &keys,
                                                               CacheLocationMapVector &out_location_maps) noexcept {
    if (!cache_backend_) {
        return persistent_backend_->GetLocations(request_context, keys, out_location_maps);
    }

    std::vector<ErrorCode> results = cache_backend_->GetLocations(request_context, keys, out_location_maps);
    if (results.size() != keys.size() || out_location_maps.size() != keys.size()) {
        KVCM_LOG_ERROR("cache GetLocations results[%lu] locations[%lu] mismatch keys[%lu]",
                       results.size(),
                       out_location_maps.size(),
                       keys.size());
        results.assign(keys.size(), EC_ERROR);
        out_location_maps.assign(keys.size(), CacheLocationMap{});
    }
    if (recover_state_.load(std::memory_order_acquire) == RecoverState::kRunning) {
        return results;
    }

    auto [missing_keys, missing_indices] = CollectMissingKeys(keys, results);
    for (const size_t index : missing_indices) {
        out_location_maps[index].clear();
    }
    FilterRecoverFallbackKeys(missing_keys, missing_indices);
    if (missing_keys.empty()) {
        return results;
    }

    CacheLocationMapVector persistent_locations;
    std::vector<ErrorCode> persistent_results =
        persistent_backend_->GetLocations(request_context, missing_keys, persistent_locations);
    if (missing_keys.size() != persistent_results.size() || missing_keys.size() != persistent_locations.size()) {
        KVCM_LOG_ERROR("persistent GetLocations results[%lu] locations[%lu] mismatch keys[%lu]",
                       persistent_results.size(),
                       persistent_locations.size(),
                       missing_keys.size());
        for (size_t i = 0; i < missing_keys.size(); ++i) {
            const size_t original_idx = missing_indices[i];
            results[original_idx] = EC_ERROR;
            out_location_maps[original_idx].clear();
        }
        return results;
    }
    for (size_t i = 0; i < missing_keys.size(); ++i) {
        const size_t original_idx = missing_indices[i];
        results[original_idx] = persistent_results[i];
        if (persistent_results[i] == EC_OK) {
            out_location_maps[original_idx] = std::move(persistent_locations[i]);
        }
    }
    return results;
}

std::vector<ErrorCode> MetaStorageBackendManager::GetLocationValues(RequestContext *request_context,
                                                                    const KeyVector &keys,
                                                                    LocationsPerKey &out_locations) noexcept {
    if (!cache_backend_) {
        return persistent_backend_->GetLocationValues(request_context, keys, out_locations);
    }

    std::vector<ErrorCode> results = cache_backend_->GetLocationValues(request_context, keys, out_locations);
    if (results.size() != keys.size() || out_locations.size() != keys.size()) {
        KVCM_LOG_ERROR("cache location values results[%lu] locations[%lu] mismatch keys[%lu]",
                       results.size(),
                       out_locations.size(),
                       keys.size());
        // The two arrays form one positional contract. Once either shape is
        // broken, even an in-range EC_OK cannot be trusted to describe the
        // value at the same index.
        results.assign(keys.size(), EC_ERROR);
        out_locations.assign(keys.size(), CacheLocationVector{});
    }
    if (recover_state_.load(std::memory_order_acquire) == RecoverState::kRunning) {
        return results;
    }

    auto [missing_keys, missing_indices] = CollectMissingKeys(keys, results);
    for (const size_t index : missing_indices) {
        out_locations[index].clear();
    }
    FilterRecoverFallbackKeys(missing_keys, missing_indices);
    if (missing_keys.empty()) {
        return results;
    }

    LocationsPerKey persistent_locations;
    std::vector<ErrorCode> persistent_results =
        persistent_backend_->GetLocationValues(request_context, missing_keys, persistent_locations);
    if (missing_keys.size() != persistent_results.size() || missing_keys.size() != persistent_locations.size()) {
        KVCM_LOG_ERROR("persistent location values results[%lu] locations[%lu] mismatch keys[%lu]",
                       persistent_results.size(),
                       persistent_locations.size(),
                       missing_keys.size());
        for (size_t i = 0; i < missing_keys.size(); ++i) {
            results[missing_indices[i]] = EC_ERROR;
        }
        return results;
    }
    for (size_t i = 0; i < missing_keys.size(); ++i) {
        const size_t original_idx = missing_indices[i];
        results[original_idx] = persistent_results[i];
        if (persistent_results[i] == EC_OK) {
            out_locations[original_idx] = std::move(persistent_locations[i]);
        }
    }
    return results;
}

std::vector<ErrorCode> MetaStorageBackendManager::GetLocationsFromPrimary(
    RequestContext *request_context, const KeyVector &keys, CacheLocationMapVector &out_location_maps) noexcept {
    out_location_maps.clear();
    if (keys.empty()) {
        return {};
    }
    if (!persistent_backend_) {
        KVCM_LOG_ERROR("persistent GetLocations failed, backend is null, instance[%s]", instance_id_.c_str());
        out_location_maps.resize(keys.size());
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }
    std::vector<ErrorCode> results =
        memory_primary_ ? cache_backend_->GetLocationsForMaintenance(request_context, keys, out_location_maps)
                        : persistent_backend_->GetLocations(request_context, keys, out_location_maps);
    if (results.size() != keys.size() || out_location_maps.size() != keys.size()) {
        KVCM_LOG_ERROR("primary GetLocations shape mismatch, instance[%s] keys[%zu] results[%zu] locations[%zu]",
                       instance_id_.c_str(),
                       keys.size(),
                       results.size(),
                       out_location_maps.size());
        out_location_maps.resize(keys.size());
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }
    return results;
}

std::vector<std::vector<ErrorCode>>
MetaStorageBackendManager::GetLocationsFromPrimary(RequestContext *request_context,
                                                   const KeyVector &keys,
                                                   const LocationIdsPerKey &location_ids,
                                                   LocationsPerKey &out_locations) noexcept {
    auto &primary = memory_primary_ ? *cache_backend_ : *persistent_backend_;
    return primary.GetLocationsForMaintenance(request_context, keys, location_ids, out_locations);
}

std::vector<ErrorCode> MetaStorageBackendManager::EnsureCacheForGc(RequestContext *request_context,
                                                                   const KeyVector &keys) noexcept {
    std::vector<ErrorCode> results(keys.size(), EC_OK);
    if (!cache_backend_ || GetRecoverState() != RecoverState::kRecover) {
        return results;
    }
    // Ordinary GC only fills a genuinely missing key during recovery. Existing
    // hot keys may already reflect accepted async writes, so a full overwrite
    // could resurrect removed Locations or discard newer business writes.
    // EnsureKeyInCache rechecks the phase and tombstone before Redis fallback.
    // Its caller holds the shard lock and must reread hot for the target CAS.
    EnsureKeyInCache(request_context, keys, &results);
    return results;
}

std::vector<ErrorCode>
MetaStorageBackendManager::GetLocationValuesCompact(RequestContext *request_context,
                                                    const KeyType *keys,
                                                    size_t key_count,
                                                    CompactLocationsPerKey &out_locations) noexcept {
    if (!cache_backend_) {
        return persistent_backend_->GetLocationValuesCompact(request_context, keys, key_count, out_locations);
    }

    if (recover_state_.load(std::memory_order_acquire) == RecoverState::kRunning) {
        return cache_backend_->GetLocationValuesCompact(request_context, keys, key_count, out_locations);
    }
    // Recovering reads retain the existing Redis fallback and tombstone filtering.
    KeyVector key_vector;
    if (key_count != 0) {
        if (keys == nullptr) {
            out_locations.Clear(key_count);
            for (size_t i = 0; i < key_count; ++i) {
                out_locations.FinishKey();
            }
            return std::vector<ErrorCode>(key_count, EC_BADARGS);
        }
        key_vector.assign(keys, keys + key_count);
    }
    LocationsPerKey locations;
    auto results = GetLocationValues(request_context, key_vector, locations);
    out_locations.Clear(key_count);
    const size_t value_count = std::min(key_count, locations.size());
    for (size_t i = 0; i < key_count; ++i) {
        if (i < value_count) {
            out_locations.values.insert(out_locations.values.end(), locations[i].begin(), locations[i].end());
        }
        out_locations.FinishKey();
    }
    return results;
}

std::vector<std::vector<ErrorCode>> MetaStorageBackendManager::GetLocations(RequestContext *request_context,
                                                                            const KeyVector &keys,
                                                                            const LocationIdsPerKey &location_ids,
                                                                            LocationsPerKey &out_locations) noexcept {
    if (keys.size() != location_ids.size()) {
        out_locations.assign(keys.size(), CacheLocationVector{});
        return std::vector<std::vector<ErrorCode>>(keys.size(), std::vector<ErrorCode>{EC_BADARGS});
    }
    if (!cache_backend_) {
        return persistent_backend_->GetLocations(request_context, keys, location_ids, out_locations);
    }

    std::vector<std::vector<ErrorCode>> results =
        cache_backend_->GetLocations(request_context, keys, location_ids, out_locations);
    if (results.size() != keys.size() || out_locations.size() != keys.size()) {
        KVCM_LOG_ERROR("cache targeted GetLocations results[%lu] locations[%lu] mismatch keys[%lu]",
                       results.size(),
                       out_locations.size(),
                       keys.size());
        out_locations.assign(keys.size(), CacheLocationVector{});
        results.resize(keys.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            results[i].assign(location_ids[i].size(), EC_ERROR);
            out_locations[i].assign(location_ids[i].size(), CacheLocationConstPtr{});
        }
        return results;
    }
    for (size_t i = 0; i < keys.size(); ++i) {
        if (results[i].size() != location_ids[i].size() || out_locations[i].size() != location_ids[i].size()) {
            KVCM_LOG_ERROR("cache targeted GetLocations key[%ld] results[%lu] locations[%lu] mismatch ids[%lu]",
                           keys[i],
                           results[i].size(),
                           out_locations[i].size(),
                           location_ids[i].size());
            results[i].assign(location_ids[i].size(), EC_ERROR);
            out_locations[i].assign(location_ids[i].size(), CacheLocationConstPtr{});
        }
    }
    if (recover_state_.load(std::memory_order_acquire) == RecoverState::kRunning) {
        return results;
    }

    // Per-location EC_NOENT does not say whether the cache missed the whole
    // key or found the key without that location. Mixed OK/NOENT is
    // unambiguously a cache hit and must never fall back to a potentially
    // older persistent value. When every requested location is absent, use a
    // cheap key-existence probe to distinguish the two cases.
    KeyTypeVec ambiguous_keys;
    std::vector<size_t> ambiguous_indices;
    for (size_t i = 0; i < keys.size(); ++i) {
        if (!results[i].empty() &&
            std::all_of(results[i].begin(), results[i].end(), [](ErrorCode ec) { return ec == EC_NOENT; })) {
            ambiguous_keys.push_back(keys[i]);
            ambiguous_indices.push_back(i);
        }
    }

    KeyTypeVec missing_keys;
    std::vector<size_t> missing_indices;
    if (!ambiguous_keys.empty()) {
        std::vector<bool> cache_key_exists;
        const std::vector<ErrorCode> exists_results =
            cache_backend_->Exists(request_context, ambiguous_keys, cache_key_exists);
        if (exists_results.size() != ambiguous_keys.size() || cache_key_exists.size() != ambiguous_keys.size()) {
            KVCM_LOG_ERROR("cache key-existence results[%lu] values[%lu] mismatch ambiguous keys[%lu]",
                           exists_results.size(),
                           cache_key_exists.size(),
                           ambiguous_keys.size());
            for (const size_t original_idx : ambiguous_indices) {
                results[original_idx].assign(location_ids[original_idx].size(), EC_ERROR);
                out_locations[original_idx].assign(location_ids[original_idx].size(), CacheLocationConstPtr{});
            }
            return results;
        }
        for (size_t i = 0; i < ambiguous_keys.size(); ++i) {
            const size_t original_idx = ambiguous_indices[i];
            if (exists_results[i] != EC_OK) {
                results[original_idx].assign(location_ids[original_idx].size(), exists_results[i]);
                out_locations[original_idx].assign(location_ids[original_idx].size(), CacheLocationConstPtr{});
                continue;
            }
            if (!cache_key_exists[i]) {
                missing_keys.push_back(keys[original_idx]);
                missing_indices.push_back(original_idx);
            }
        }
    }
    FilterRecoverFallbackKeys(missing_keys, missing_indices);
    if (missing_keys.empty()) {
        return results;
    }
    LocationIdsPerKey missing_location_ids;
    missing_location_ids.reserve(missing_indices.size());
    for (const size_t index : missing_indices) {
        missing_location_ids.push_back(location_ids[index]);
    }

    LocationsPerKey persistent_locations;
    std::vector<std::vector<ErrorCode>> persistent_results =
        persistent_backend_->GetLocations(request_context, missing_keys, missing_location_ids, persistent_locations);
    if (missing_keys.size() != persistent_results.size() || missing_keys.size() != persistent_locations.size()) {
        KVCM_LOG_ERROR("persistent targeted GetLocations results[%lu] locations[%lu] mismatch keys[%lu]",
                       persistent_results.size(),
                       persistent_locations.size(),
                       missing_keys.size());
        for (size_t i = 0; i < missing_keys.size(); ++i) {
            results[missing_indices[i]].assign(location_ids[missing_indices[i]].size(), EC_ERROR);
        }
        return results;
    }
    for (size_t i = 0; i < missing_keys.size(); ++i) {
        const size_t original_idx = missing_indices[i];
        if (persistent_results[i].size() != missing_location_ids[i].size() ||
            persistent_locations[i].size() != missing_location_ids[i].size()) {
            KVCM_LOG_ERROR("persistent targeted GetLocations key[%ld] results[%lu] locations[%lu] mismatch ids[%lu]",
                           missing_keys[i],
                           persistent_results[i].size(),
                           persistent_locations[i].size(),
                           missing_location_ids[i].size());
            results[original_idx].assign(location_ids[original_idx].size(), EC_ERROR);
            out_locations[original_idx].assign(location_ids[original_idx].size(), CacheLocationConstPtr{});
            continue;
        }
        results[original_idx] = std::move(persistent_results[i]);
        out_locations[original_idx] = std::move(persistent_locations[i]);
    }
    return results;
}

std::vector<std::vector<ErrorCode>>
MetaStorageBackendManager::GetLocationsForMaintenance(RequestContext *request_context,
                                                      const KeyVector &keys,
                                                      const LocationIdsPerKey &location_ids,
                                                      LocationsPerKey &out_locations) noexcept {
    if (keys.size() != location_ids.size()) {
        out_locations.assign(keys.size(), CacheLocationVector{});
        return std::vector<std::vector<ErrorCode>>(keys.size(), std::vector<ErrorCode>{EC_BADARGS});
    }
    if (!cache_backend_) {
        return persistent_backend_->GetLocationsForMaintenance(request_context, keys, location_ids, out_locations);
    }

    // The caller's shard lock serializes ordinary writes and target validation.
    // A hot key was restored or filled as a complete key; neither missing
    // keys nor missing targets may fall back to queued Redis snapshots here.
    auto results = cache_backend_->GetLocationsForMaintenance(request_context, keys, location_ids, out_locations);
    if (results.size() != keys.size() || out_locations.size() != keys.size()) {
        KVCM_LOG_ERROR("maintenance target read shape mismatch, keys[%lu] hot_ecs[%lu] hot_values[%lu]",
                       keys.size(),
                       results.size(),
                       out_locations.size());
        results.resize(keys.size());
        out_locations.resize(keys.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            results[i].assign(location_ids[i].size(), EC_ERROR);
            out_locations[i].assign(location_ids[i].size(), CacheLocationConstPtr{});
        }
        return results;
    }
    for (size_t i = 0; i < keys.size(); ++i) {
        if (results[i].size() != location_ids[i].size() || out_locations[i].size() != location_ids[i].size()) {
            KVCM_LOG_ERROR("maintenance target read key[%ld] shape mismatch, ids[%lu] hot_ecs[%lu] hot_values[%lu]",
                           keys[i],
                           location_ids[i].size(),
                           results[i].size(),
                           out_locations[i].size());
            results[i].assign(location_ids[i].size(), EC_ERROR);
            out_locations[i].assign(location_ids[i].size(), CacheLocationConstPtr{});
            continue;
        }
        for (size_t j = 0; j < location_ids[i].size(); ++j) {
            auto &ec = results[i][j];
            auto &location = out_locations[i][j];
            if ((ec == EC_OK && (!location || location->id() != location_ids[i][j])) || (ec == EC_NOENT && location)) {
                ec = EC_ERROR;
            }
            if (ec != EC_OK) {
                location.reset();
            }
        }
    }
    return results;
}

std::vector<std::vector<ErrorCode>>
MetaStorageBackendManager::GetLocationsWithKeyStatus(RequestContext *request_context,
                                                     const KeyVector &keys,
                                                     const LocationIdsPerKey &location_ids,
                                                     LocationsPerKey &out_locations,
                                                     std::vector<ErrorCode> &out_key_error_codes) noexcept {
    if (keys.size() != location_ids.size()) {
        out_locations.assign(keys.size(), CacheLocationVector{});
        out_key_error_codes.assign(keys.size(), EC_BADARGS);
        return std::vector<std::vector<ErrorCode>>(keys.size(), std::vector<ErrorCode>{EC_BADARGS});
    }
    if (!cache_backend_) {
        return persistent_backend_->GetLocationsWithKeyStatus(
            request_context, keys, location_ids, out_locations, out_key_error_codes);
    }

    std::vector<std::vector<ErrorCode>> results = cache_backend_->GetLocationsWithKeyStatus(
        request_context, keys, location_ids, out_locations, out_key_error_codes);
    auto response_shape_valid = [&keys, &location_ids](const std::vector<std::vector<ErrorCode>> &per_location_ecs,
                                                       const LocationsPerKey &locations,
                                                       const std::vector<ErrorCode> &per_key_ecs) {
        if (per_location_ecs.size() != keys.size() || locations.size() != keys.size() ||
            per_key_ecs.size() != keys.size()) {
            return false;
        }
        for (size_t i = 0; i < keys.size(); ++i) {
            if (per_location_ecs[i].size() != location_ids[i].size() || locations[i].size() != location_ids[i].size()) {
                return false;
            }
        }
        return true;
    };
    if (!response_shape_valid(results, out_locations, out_key_error_codes)) {
        KVCM_LOG_ERROR("cache targeted GetLocationsWithKeyStatus response shape mismatch keys[%lu]", keys.size());
        out_locations.resize(keys.size());
        results.resize(keys.size());
        out_key_error_codes.assign(keys.size(), EC_ERROR);
        for (size_t i = 0; i < keys.size(); ++i) {
            out_locations[i].assign(location_ids[i].size(), CacheLocationConstPtr{});
            results[i].assign(location_ids[i].size(), EC_ERROR);
        }
        return results;
    }
    if (recover_state_.load(std::memory_order_acquire) == RecoverState::kRunning) {
        return results;
    }

    KeyVector missing_keys;
    std::vector<size_t> missing_indices;
    for (size_t i = 0; i < keys.size(); ++i) {
        if (out_key_error_codes[i] == EC_NOENT) {
            missing_keys.push_back(keys[i]);
            missing_indices.push_back(i);
        }
    }
    FilterRecoverFallbackKeys(missing_keys, missing_indices);
    if (missing_keys.empty()) {
        return results;
    }
    LocationIdsPerKey missing_location_ids;
    missing_location_ids.reserve(missing_indices.size());
    for (const size_t index : missing_indices) {
        missing_location_ids.push_back(location_ids[index]);
    }

    LocationsPerKey persistent_locations;
    std::vector<ErrorCode> persistent_key_error_codes;
    std::vector<std::vector<ErrorCode>> persistent_results = persistent_backend_->GetLocationsWithKeyStatus(
        request_context, missing_keys, missing_location_ids, persistent_locations, persistent_key_error_codes);
    const auto persistent_shape_valid =
        [&missing_keys, &missing_location_ids](const std::vector<std::vector<ErrorCode>> &per_location_ecs,
                                               const LocationsPerKey &locations,
                                               const std::vector<ErrorCode> &per_key_ecs) {
            if (per_location_ecs.size() != missing_keys.size() || locations.size() != missing_keys.size() ||
                per_key_ecs.size() != missing_keys.size()) {
                return false;
            }
            for (size_t i = 0; i < missing_keys.size(); ++i) {
                if (per_location_ecs[i].size() != missing_location_ids[i].size() ||
                    locations[i].size() != missing_location_ids[i].size()) {
                    return false;
                }
            }
            return true;
        };
    if (!persistent_shape_valid(persistent_results, persistent_locations, persistent_key_error_codes)) {
        KVCM_LOG_ERROR("persistent targeted GetLocationsWithKeyStatus response shape mismatch keys[%lu]",
                       missing_keys.size());
        for (const size_t original_index : missing_indices) {
            results[original_index].assign(location_ids[original_index].size(), EC_ERROR);
            out_locations[original_index].assign(location_ids[original_index].size(), CacheLocationConstPtr{});
            out_key_error_codes[original_index] = EC_ERROR;
        }
        return results;
    }
    for (size_t i = 0; i < missing_keys.size(); ++i) {
        const size_t original_index = missing_indices[i];
        results[original_index] = std::move(persistent_results[i]);
        out_locations[original_index] = std::move(persistent_locations[i]);
        out_key_error_codes[original_index] = persistent_key_error_codes[i];
    }
    return results;
}

std::vector<ErrorCode>
MetaStorageBackendManager::GetSingleLocationsWithKeyStatus(RequestContext *request_context,
                                                           const KeyVector &keys,
                                                           const LocationIdRefVector &location_ids,
                                                           CacheLocationVector &out_locations,
                                                           std::vector<ErrorCode> &out_key_error_codes) noexcept {
    if (!SupportsSingleLocationRmw()) {
        out_locations.assign(keys.size(), CacheLocationConstPtr{});
        out_key_error_codes.assign(keys.size(), EC_UNIMPLEMENTED);
        return std::vector<ErrorCode>(keys.size(), EC_UNIMPLEMENTED);
    }
    return persistent_backend_->GetSingleLocationsWithKeyStatus(
        request_context, keys, location_ids, out_locations, out_key_error_codes);
}

void MetaStorageBackendManager::GetSingleLocationsWithKeyStatusInto(RequestContext *request_context,
                                                                    const KeyVector &keys,
                                                                    const LocationIdRefVector &location_ids,
                                                                    CacheLocationVector &out_locations,
                                                                    std::vector<ErrorCode> &out_key_error_codes,
                                                                    std::vector<ErrorCode> &out_results,
                                                                    SingleLocationRmwScratch &scratch,
                                                                    bool retain_handles) noexcept {
    if (!SupportsSingleLocationRmw()) {
        out_locations.assign(keys.size(), CacheLocationConstPtr{});
        out_key_error_codes.assign(keys.size(), EC_UNIMPLEMENTED);
        out_results.assign(keys.size(), EC_UNIMPLEMENTED);
        scratch.ReleaseRetainedHandles();
        return;
    }
    static_cast<MetaLocalBackend *>(persistent_backend_.get())
        ->GetSingleLocationsWithKeyStatusInto(request_context,
                                              keys,
                                              location_ids,
                                              out_locations,
                                              out_key_error_codes,
                                              out_results,
                                              scratch,
                                              retain_handles);
}

void MetaStorageBackendManager::GetSingleLocationViewsWithKeyStatusInto(RequestContext *request_context,
                                                                        const KeyVector &keys,
                                                                        const LocationIdRefVector &location_ids,
                                                                        CacheLocationViewVector &out_locations,
                                                                        std::vector<ErrorCode> &out_key_error_codes,
                                                                        std::vector<ErrorCode> &out_results,
                                                                        SingleLocationRmwScratch &scratch) noexcept {
    if (!SupportsSingleLocationRmw()) {
        out_locations.assign(keys.size(), nullptr);
        out_key_error_codes.assign(keys.size(), EC_UNIMPLEMENTED);
        out_results.assign(keys.size(), EC_UNIMPLEMENTED);
        scratch.ReleaseRetainedHandles();
        return;
    }
    static_cast<MetaLocalBackend *>(persistent_backend_.get())
        ->GetSingleLocationViewsWithKeyStatusInto(
            request_context, keys, location_ids, out_locations, out_key_error_codes, out_results, scratch);
}

bool MetaStorageBackendManager::HasCachedAsyncRedisPrimary() const noexcept {
    return cache_backend_ && !memory_primary_ &&
           persistent_backend_->GetStorageType() == META_ASYNC_REDIS_BACKEND_TYPE_STR;
}

bool MetaStorageBackendManager::SupportsConcurrentLocationValueReads() const noexcept {
    return !cache_backend_ && persistent_backend_ &&
           persistent_backend_->GetStorageType() == META_LOCAL_BACKEND_TYPE_STR;
}

bool MetaStorageBackendManager::SupportsSingleLocationRmw() const noexcept {
    // The allocation-light operations bypass the older generic virtual
    // methods. Restrict the fast path to the concrete production backend so a
    // decorator/subclass that overrides those generic methods for additional
    // semantics (fault injection, auditing, admission, etc.) is not bypassed.
    // Such backends retain correctness through the generic targeted RMW.
    return !hot_best_effort_backup_ && SupportsConcurrentLocationValueReads() &&
           typeid(*persistent_backend_) == typeid(MetaLocalBackend);
}

bool MetaStorageBackendManager::GetPureLocalCacheHashSeed(uint32_t &out_hash_seed) const noexcept {
    if (cache_backend_ || !persistent_backend_) {
        return false;
    }
    const auto *local_backend = dynamic_cast<const MetaLocalBackend *>(persistent_backend_.get());
    return local_backend != nullptr && local_backend->GetCacheHashSeed(out_hash_seed);
}

std::vector<ErrorCode> MetaStorageBackendManager::GetLocationIds(RequestContext *request_context,
                                                                 const KeyVector &keys,
                                                                 LocationIdsPerKey &out_location_ids) noexcept {
    if (!cache_backend_) {
        return persistent_backend_->GetLocationIds(request_context, keys, out_location_ids);
    }

    std::vector<ErrorCode> results = cache_backend_->GetLocationIds(request_context, keys, out_location_ids);
    if (results.size() != keys.size() || out_location_ids.size() != keys.size()) {
        KVCM_LOG_ERROR("cache location ids results[%lu] ids[%lu] mismatch keys[%lu]",
                       results.size(),
                       out_location_ids.size(),
                       keys.size());
        results.assign(keys.size(), EC_ERROR);
        out_location_ids.assign(keys.size(), LocationIdVector{});
    }
    if (recover_state_.load(std::memory_order_acquire) == RecoverState::kRunning) {
        return results;
    }

    auto [missing_keys, missing_indices] = CollectMissingKeys(keys, results);
    for (const size_t index : missing_indices) {
        out_location_ids[index].clear();
    }
    FilterRecoverFallbackKeys(missing_keys, missing_indices);
    if (missing_keys.empty()) {
        return results;
    }

    LocationIdsPerKey persistent_location_ids;
    std::vector<ErrorCode> persistent_results =
        persistent_backend_->GetLocationIds(request_context, missing_keys, persistent_location_ids);
    if (missing_keys.size() != persistent_results.size() || missing_keys.size() != persistent_location_ids.size()) {
        KVCM_LOG_ERROR("persistent location ids results[%lu] ids[%lu] mismatch keys[%lu]",
                       persistent_results.size(),
                       persistent_location_ids.size(),
                       missing_keys.size());
        for (size_t i = 0; i < missing_keys.size(); ++i) {
            results[missing_indices[i]] = EC_ERROR;
        }
        return results;
    }
    for (size_t i = 0; i < missing_keys.size(); ++i) {
        const size_t original_idx = missing_indices[i];
        results[original_idx] = persistent_results[i];
        if (persistent_results[i] == EC_OK) {
            out_location_ids[original_idx] = std::move(persistent_location_ids[i]);
        }
    }
    return results;
}

namespace {

// Same cache-first/fallback read view as online reads, without backfilling or
// promoting either layer. A malformed result is a failure, never an empty value.
template <typename Values, typename Read, typename Filter>
std::vector<ErrorCode> ReadForMaintenance(const KeyVector &keys,
                                          MetaStorageBackend *cache,
                                          MetaStorageBackend *persistent,
                                          bool cache_complete,
                                          Values &out,
                                          Read read,
                                          Filter filter) {
    out.clear();
    if (keys.empty()) {
        return {};
    }
    const auto first = cache ? cache : persistent;
    if (!first) {
        out.resize(keys.size());
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }
    auto results = read(first, keys, out);
    if (results.size() != keys.size() || out.size() != keys.size()) {
        out.assign(keys.size(), typename Values::value_type{});
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }
    if (!cache || cache_complete || !persistent) {
        return results;
    }
    KeyVector missing;
    std::vector<size_t> positions;
    for (size_t i = 0; i < keys.size(); ++i) {
        if (results[i] == EC_NOENT) {
            missing.push_back(keys[i]);
            positions.push_back(i);
        }
    }
    filter(missing, positions);
    if (missing.empty()) {
        return results;
    }
    Values fallback;
    const auto fallback_results = read(persistent, missing, fallback);
    const bool valid_shape = fallback_results.size() == missing.size() && fallback.size() == missing.size();
    for (size_t i = 0; i < positions.size(); ++i) {
        results[positions[i]] = valid_shape ? fallback_results[i] : EC_ERROR;
        if (valid_shape && fallback_results[i] == EC_OK) {
            out[positions[i]] = std::move(fallback[i]);
        } else {
            out[positions[i]].clear();
        }
    }
    return results;
}

} // namespace

std::vector<ErrorCode> MetaStorageBackendManager::GetLocationMapsForMaintenance(RequestContext *request_context,
                                                                                const KeyVector &keys,
                                                                                CacheLocationMapVector &out_locations,
                                                                                bool allow_recover_fallback) noexcept {
    return ReadForMaintenance(
        keys,
        cache_backend_.get(),
        persistent_backend_.get(),
        !allow_recover_fallback || recover_state_.load(std::memory_order_acquire) == RecoverState::kRunning,
        out_locations,
        [&](const auto &backend, const auto &batch, auto &out) {
            return backend->GetLocationMapsForMaintenance(request_context, batch, out);
        },
        [&](auto &missing, auto &indices) { FilterRecoverFallbackKeys(missing, indices); });
}

std::vector<ErrorCode> MetaStorageBackendManager::GetProperties(RequestContext *request_context,
                                                                const KeyVector &keys,
                                                                const std::vector<std::string> &field_names,
                                                                PropertyMapVector &out_properties) noexcept {
    if (!cache_backend_) {
        return persistent_backend_->GetProperties(request_context, keys, field_names, out_properties);
    }

    std::vector<ErrorCode> results = cache_backend_->GetProperties(request_context, keys, field_names, out_properties);
    if (results.size() != keys.size() || out_properties.size() != keys.size()) {
        KVCM_LOG_ERROR("cache GetProperties results[%lu] properties[%lu] mismatch keys[%lu]",
                       results.size(),
                       out_properties.size(),
                       keys.size());
        results.assign(keys.size(), EC_ERROR);
        out_properties.assign(keys.size(), PropertyMap{});
    }
    if (recover_state_.load(std::memory_order_acquire) == RecoverState::kRunning) {
        return results;
    }

    auto [missing_keys, missing_indices] = CollectMissingKeys(keys, results);
    for (const size_t index : missing_indices) {
        out_properties[index].clear();
    }
    FilterRecoverFallbackKeys(missing_keys, missing_indices);
    if (missing_keys.empty()) {
        return results;
    }

    PropertyMapVector persistent_properties;
    std::vector<ErrorCode> persistent_results =
        persistent_backend_->GetProperties(request_context, missing_keys, field_names, persistent_properties);
    if (missing_keys.size() != persistent_results.size() || missing_keys.size() != persistent_properties.size()) {
        KVCM_LOG_ERROR("persistent GetProperties results[%lu] properties[%lu] mismatch keys[%lu]",
                       persistent_results.size(),
                       persistent_properties.size(),
                       missing_keys.size());
        for (size_t i = 0; i < missing_keys.size(); ++i) {
            const size_t original_idx = missing_indices[i];
            results[original_idx] = EC_ERROR;
            out_properties[original_idx].clear();
        }
        return results;
    }
    for (size_t i = 0; i < missing_keys.size(); ++i) {
        const size_t original_idx = missing_indices[i];
        results[original_idx] = persistent_results[i];
        if (persistent_results[i] == EC_OK) {
            out_properties[original_idx] = std::move(persistent_properties[i]);
        }
    }
    return results;
}

std::vector<ErrorCode> MetaStorageBackendManager::Exists(RequestContext *request_context,
                                                         const KeyVector &keys,
                                                         std::vector<bool> &out_is_exist_vec) noexcept {
    if (!cache_backend_) {
        return persistent_backend_->Exists(request_context, keys, out_is_exist_vec);
    }
    std::vector<ErrorCode> results = cache_backend_->Exists(request_context, keys, out_is_exist_vec);
    if (results.size() != keys.size() || out_is_exist_vec.size() != keys.size()) {
        KVCM_LOG_ERROR("cache Exists results[%lu] values[%lu] mismatch keys[%lu]",
                       results.size(),
                       out_is_exist_vec.size(),
                       keys.size());
        results.assign(keys.size(), EC_ERROR);
        out_is_exist_vec.assign(keys.size(), false);
    }
    if (recover_state_.load(std::memory_order_acquire) == RecoverState::kRunning) {
        return results;
    }

    KeyTypeVec missing_keys;
    std::vector<size_t> missing_indices;
    for (size_t i = 0; i < keys.size(); ++i) {
        if ((results[i] == EC_OK && !out_is_exist_vec[i]) || results[i] == EC_NOENT) {
            missing_keys.push_back(keys[i]);
            missing_indices.push_back(i);
        }
    }
    FilterRecoverFallbackKeys(missing_keys, missing_indices);
    if (missing_keys.empty()) {
        return results;
    }

    std::vector<bool> persistent_exists;
    std::vector<ErrorCode> persistent_results =
        persistent_backend_->Exists(request_context, missing_keys, persistent_exists);
    if (missing_keys.size() != persistent_results.size() || missing_keys.size() != persistent_exists.size()) {
        KVCM_LOG_ERROR("persistent Exists results[%lu] values[%lu] mismatch keys[%lu]",
                       persistent_results.size(),
                       persistent_exists.size(),
                       missing_keys.size());
        for (size_t i = 0; i < missing_keys.size(); ++i) {
            const size_t original_idx = missing_indices[i];
            results[original_idx] = EC_ERROR;
            out_is_exist_vec[original_idx] = false;
        }
        return results;
    }
    for (size_t i = 0; i < missing_keys.size(); ++i) {
        const size_t original_idx = missing_indices[i];
        results[original_idx] = persistent_results[i];
        out_is_exist_vec[original_idx] = persistent_exists[i];
    }
    return results;
}

ErrorCode MetaStorageBackendManager::ListKeys(RequestContext *request_context,
                                              const std::string &cursor,
                                              const int64_t limit,
                                              std::string &out_next_cursor,
                                              KeyTypeVec &out_keys) noexcept {
    if (!cache_backend_) {
        return persistent_backend_->ListKeys(request_context, cursor, limit, out_next_cursor, out_keys);
    }

    // Keep a continuation on its original backend when async recovery finishes between pages.
    const bool new_scan = cursor == SCAN_BASE_CURSOR;
    std::string_view prefix;
    if (new_scan) {
        prefix = recover_state_.load(std::memory_order_acquire) == RecoverState::kRunning ? kCacheScanCursorPrefix
                                                                                          : kPersistentScanCursorPrefix;
    } else if (std::string_view(cursor).substr(0, kCacheScanCursorPrefix.size()) == kCacheScanCursorPrefix) {
        prefix = kCacheScanCursorPrefix;
    } else if (std::string_view(cursor).substr(0, kPersistentScanCursorPrefix.size()) == kPersistentScanCursorPrefix) {
        prefix = kPersistentScanCursorPrefix;
    } else {
        return EC_BADARGS;
    }

    const std::string backend_cursor = new_scan ? cursor : cursor.substr(prefix.size());
    auto *backend = prefix == kCacheScanCursorPrefix ? static_cast<MetaStorageBackend *>(cache_backend_.get())
                                                     : persistent_backend_.get();
    std::string next_cursor;
    const ErrorCode ec = backend->ListKeys(request_context, backend_cursor, limit, next_cursor, out_keys);
    if (ec == EC_OK) {
        out_next_cursor = next_cursor == SCAN_BASE_CURSOR ? SCAN_BASE_CURSOR : std::string(prefix) + next_cursor;
    }
    return ec;
}

ErrorCode MetaStorageBackendManager::ListPersistentKeys(RequestContext *request_context,
                                                        const std::string &cursor,
                                                        const int64_t limit,
                                                        std::string &out_next_cursor,
                                                        KeyTypeVec &out_keys) noexcept {
    return persistent_backend_->ListKeys(request_context, cursor, limit, out_next_cursor, out_keys);
}

ErrorCode MetaStorageBackendManager::ProbeIdleReclaimKeys(RequestContext *request_context,
                                                          IdleReclaimScan &scan,
                                                          bool &has_keys,
                                                          bool &complete) noexcept {
    has_keys = false;
    complete = false;
    if (GetRecoverState() != RecoverState::kRunning) {
        return EC_MISMATCH;
    }
    const auto type = persistent_backend_->GetStorageType();
    if (type != META_LOCAL_BACKEND_TYPE_STR && type != META_REDIS_BACKEND_TYPE_STR &&
        type != META_ASYNC_REDIS_BACKEND_TYPE_STR) {
        return EC_UNIMPLEMENTED;
    }

    // Match the running read path. A dual-backend probe intentionally ignores Redis-only keys.
    MetaStorageBackend *source = cache_backend_ ? cache_backend_.get() : persistent_backend_.get();
    RedisClient::ScopedIdleScan idle_scan;
    if (scan.shard_count < 0) {
        const auto ec = source->GetScanShardCount(scan.shard_count);
        if (ec != EC_OK || scan.shard_count < 0) {
            return ec == EC_OK ? EC_ERROR : ec;
        }
    }

    KeyTypeVec keys;
    std::string next;
    const int64_t limit = cache_backend_ || type == META_LOCAL_BACKEND_TYPE_STR ? 1 : 256;
    const auto ec = scan.shard_count > 0
                        ? source->ListKeysInShard(request_context, scan.shard, scan.cursor, limit, next, keys)
                        : source->ListKeys(request_context, scan.cursor, limit, next, keys);
    if (ec != EC_OK || next.empty()) {
        return ec == EC_OK ? EC_ERROR : ec;
    }
    has_keys = !keys.empty();
    scan.cursor = std::move(next);
    if (!has_keys && scan.cursor == SCAN_BASE_CURSOR) {
        complete = scan.shard_count == 0 || ++scan.shard == scan.shard_count;
    }
    return EC_OK;
}

ErrorCode MetaStorageBackendManager::ScanLocationsForMaintenance(RequestContext *request_context,
                                                                 const std::string &cursor,
                                                                 const int64_t limit,
                                                                 MaintenanceScanBatch &out) noexcept {
    out.Clear();
    // In dual-backend mode the in-memory backend is the GC discovery view.
    // It is expected to contain the useful metadata working set and avoids a
    // periodic full scan against Redis. Missing or evicted keys are an
    // accepted best-effort tradeoff; deletion admission still performs an
    // expected-value RMW under the ordinary metadata mutation fence.
    MetaStorageBackend *scan_backend = cache_backend_ ? cache_backend_.get() : persistent_backend_.get();
    if (!scan_backend) {
        KVCM_LOG_ERROR("maintenance scan failed, scan backend is null, instance[%s]", instance_id_.c_str());
        return EC_ERROR;
    }

    MaintenanceScanBatch batch;
    ErrorCode ec = scan_backend->ScanLocationsForMaintenance(request_context, cursor, limit, batch);
    if (ec != EC_OK) {
        return ec;
    }
    if (batch.next_cursor.empty() || batch.keys.size() != batch.locations.size() ||
        batch.keys.size() != batch.location_results.size()) {
        KVCM_LOG_ERROR(
            "maintenance scan result invalid, instance[%s] cursor_empty[%d] keys[%zu] locations[%zu] results[%zu]",
            instance_id_.c_str(),
            batch.next_cursor.empty(),
            batch.keys.size(),
            batch.locations.size(),
            batch.location_results.size());
        return EC_ERROR;
    }
    out = std::move(batch);
    return EC_OK;
}

ErrorCode MetaStorageBackendManager::ScanPersistentLocationsForRecovery(RequestContext *request_context,
                                                                        const std::string &cursor,
                                                                        const int64_t limit,
                                                                        MaintenanceScanBatch &out) noexcept {
    out.Clear();
    if (!persistent_backend_) {
        return EC_ERROR;
    }
    const ErrorCode ec = persistent_backend_->ScanLocationsForMaintenance(request_context, cursor, limit, out);
    if (ec != EC_OK) {
        out.Clear();
        return ec;
    }
    if (out.next_cursor.empty() || out.keys.size() != out.locations.size() ||
        out.keys.size() != out.location_results.size()) {
        out.Clear();
        return EC_ERROR;
    }
    return EC_OK;
}

ErrorCode MetaStorageBackendManager::RandomSample(RequestContext *request_context,
                                                  const int64_t count,
                                                  KeyTypeVec &out_keys) noexcept {
    if (cache_backend_ && recover_state_.load(std::memory_order_acquire) == RecoverState::kRunning) {
        return cache_backend_->RandomSample(request_context, count, out_keys);
    }
    return persistent_backend_->RandomSample(request_context, count, out_keys);
}

ErrorCode MetaStorageBackendManager::SampleReclaimKeys(RequestContext *request_context,
                                                       const int64_t count,
                                                       KeyTypeVec &out_keys) noexcept {
    if (count <= 0) {
        return EC_OK;
    }
    // Until recover finishes, the cache backend has not seen every key yet,
    // so we still go to persistent to avoid biased reclamation. In single-
    // backend mode (no cache) we always go to persistent.
    if (cache_backend_ && recover_state_.load(std::memory_order_acquire) == RecoverState::kRunning) {
        return cache_backend_->SampleReclaimKeys(request_context, count, out_keys);
    }
    return persistent_backend_->SampleReclaimKeys(request_context, count, out_keys);
}

bool MetaStorageBackendManager::SupportsParallelReclaimSampling(bool index_only) const noexcept {
    auto *source =
        cache_backend_ && (index_only || recover_state_.load(std::memory_order_acquire) == RecoverState::kRunning)
            ? cache_backend_.get()
            : persistent_backend_.get();
    return source && source->SupportsParallelReclaimSampling();
}

bool MetaStorageBackendManager::PreferSingleTaskReclaimSampling(bool index_only) const noexcept {
    auto *source = persistent_backend_.get();
    if (cache_backend_) {
        if (!index_only && recover_state_.load(std::memory_order_acquire) != RecoverState::kRunning) {
            return false;
        }
        source = cache_backend_.get();
    }
    return source && source->GetStorageType() == META_LOCAL_BACKEND_TYPE_STR;
}

size_t MetaStorageBackendManager::TouchKeysForMaintenance(const KeyTypeVec &keys, bool index_only) noexcept {
    if (keys.empty() || !PreferSingleTaskReclaimSampling(index_only)) {
        return 0;
    }
    auto *source = cache_backend_ ? cache_backend_.get() : persistent_backend_.get();
    return source->TouchKeysForMaintenance(keys);
}

ErrorCode MetaStorageBackendManager::SampleReclaimCandidates(RequestContext *request_context,
                                                             const int64_t count,
                                                             ReclaimCandidateVector &out_candidates,
                                                             bool require_read_success,
                                                             bool index_only,
                                                             ReclaimShardPartition partition) noexcept {
    out_candidates.clear();
    if (count <= 0) {
        return EC_OK;
    }
    // The selected round determines the source. A storage quota may target
    // keys that have not been restored yet, even above the index watermark.
    if (index_only || recover_state_.load(std::memory_order_acquire) == RecoverState::kRunning) {
        auto *source = cache_backend_ ? cache_backend_.get() : persistent_backend_.get();
        if (partition.count == 1 && partition.index == 0) {
            return source->SampleReclaimCandidates(request_context, count, out_candidates, require_read_success);
        }
        return source->SampleReclaimPartition(request_context, count, out_candidates, require_read_success, partition);
    }

    return SamplePersistentReclaimCandidates(request_context, count, out_candidates, require_read_success);
}

ErrorCode MetaStorageBackendManager::SamplePersistentReclaimCandidates(RequestContext *request_context,
                                                                       const int64_t count,
                                                                       ReclaimCandidateVector &out_candidates,
                                                                       bool require_read_success) noexcept {
    out_candidates.clear();
    if (count <= 0) {
        return EC_OK;
    }
    if (!persistent_backend_) {
        return EC_ERROR;
    }

    // The persistent layer is the only complete key source while recovery is
    // backfilling or after hot-cache eviction. Overlay cache hits with their
    // current timestamp; misses retain the persistent timestamp.
    ErrorCode ec =
        persistent_backend_->SampleReclaimCandidates(request_context, count, out_candidates, require_read_success);
    if (ec != EC_OK || out_candidates.empty() || !cache_backend_) {
        if (ec != EC_OK) {
            out_candidates.clear();
        }
        return ec;
    }
    KeyTypeVec keys;
    keys.reserve(out_candidates.size());
    for (const auto &candidate : out_candidates) {
        keys.push_back(candidate.key);
    }

    std::vector<int64_t> cache_access_times;
    const std::vector<ErrorCode> cache_results =
        cache_backend_->GetLastAccessTimesForMaintenance(request_context, keys, cache_access_times);
    if (cache_results.size() != out_candidates.size() || cache_access_times.size() != out_candidates.size()) {
        KVCM_LOG_ERROR("cache reclaim timestamp results[%lu] timestamps[%lu] mismatch candidates[%lu]",
                       cache_results.size(),
                       cache_access_times.size(),
                       out_candidates.size());
        out_candidates.clear();
        return EC_ERROR;
    }

    for (size_t i = 0; i < out_candidates.size(); ++i) {
        if (cache_results[i] == EC_OK) {
            out_candidates[i].last_access_time_us = cache_access_times[i];
        } else if (cache_results[i] != EC_NOENT) {
            KVCM_LOG_ERROR("cache reclaim timestamp lookup failed, key[%ld] ec[%d]",
                           out_candidates[i].key,
                           static_cast<int>(cache_results[i]));
            out_candidates.clear();
            return cache_results[i];
        }
    }
    return EC_OK;
}

ErrorCode MetaStorageBackendManager::PutMetaData(const FieldMap &field_maps) noexcept {
    const auto pipeline = std::atomic_load(&encoding_pipeline_);
    return pipeline && !pipeline->Drain() ? EC_ERROR : persistent_backend_->PutMetaData(field_maps);
}

ErrorCode MetaStorageBackendManager::GetMetaData(FieldMap &field_maps) noexcept {
    const auto pipeline = std::atomic_load(&encoding_pipeline_);
    if (pipeline && !pipeline->Drain()) {
        field_maps.clear();
        return EC_ERROR;
    }
    return persistent_backend_->GetMetaData(field_maps);
}

ErrorCode MetaStorageBackendManager::DeleteMetaData() noexcept {
    const auto pipeline = std::atomic_load(&encoding_pipeline_);
    return pipeline && !pipeline->Drain() ? EC_ERROR : persistent_backend_->DeleteMetaData();
}

bool MetaStorageBackendManager::Sync(const KeyVector &keys) noexcept {
    if (!persistent_backend_) {
        return true;
    }
    const auto pipeline = std::atomic_load(&encoding_pipeline_);
    return pipeline ? pipeline->Sync(keys) : persistent_backend_->Sync(keys);
}

bool MetaStorageBackendManager::SyncDeletedLocations(RequestContext *request_context,
                                                     const KeyVector &keys,
                                                     const LocationIdsPerKey &location_ids,
                                                     std::vector<bool> *confirmed_by_key) noexcept {
    if (confirmed_by_key) {
        confirmed_by_key->assign(keys.size(), false);
    }
    if (keys.size() != location_ids.size() || !persistent_backend_ || !Sync(keys)) {
        return false;
    }
    LocationsPerKey locations;
    const auto results =
        persistent_backend_->GetLocationsForMaintenance(request_context, keys, location_ids, locations);
    if (results.size() != keys.size() || locations.size() != keys.size()) {
        return false;
    }
    bool all_confirmed = true;
    for (std::size_t i = 0; i < keys.size(); ++i) {
        bool confirmed = results[i].size() == location_ids[i].size() && locations[i].size() == location_ids[i].size();
        for (std::size_t j = 0; confirmed && j < location_ids[i].size(); ++j) {
            confirmed = results[i][j] == EC_NOENT && !locations[i][j];
        }
        if (confirmed_by_key) {
            (*confirmed_by_key)[i] = confirmed;
        }
        all_confirmed &= confirmed;
    }
    return all_confirmed;
}

bool MetaStorageBackendManager::ReplicationEncodingDrained() const noexcept {
    const auto pipeline = std::atomic_load(&encoding_pipeline_);
    return pipeline && pipeline->IsReplicationDrained();
}

bool MetaStorageBackendManager::SyncAll() noexcept {
    if (!persistent_backend_) {
        return true;
    }
    const auto pipeline = std::atomic_load(&encoding_pipeline_);
    return pipeline ? pipeline->SyncAll() : persistent_backend_->SyncAll();
}

MetaStorageBackend::AsyncWriteStats MetaStorageBackendManager::GetAsyncWriteStats() noexcept {
    if (!persistent_backend_) {
        return {};
    }
    auto stats = persistent_backend_->GetAsyncWriteStats();
    if (const auto pipeline = std::atomic_load(&encoding_pipeline_)) {
        const auto upstream = pipeline->GetAsyncWriteStats();
        stats.max_async_queue_size += upstream.max_async_queue_size;
        stats.avg_async_queue_size += upstream.avg_async_queue_size;
        stats.pipeline_error_count += upstream.pipeline_error_count;
        stats.dropped_key_count += upstream.dropped_key_count;
    }
    return stats;
}

bool MetaStorageBackendManager::GetRocksStorageStats(MetaRocksBackend::StorageStats &out) const noexcept {
    out = {};
    std::unique_lock lock(lifecycle_mutex_, std::try_to_lock);
    if (!lock.owns_lock() || !opened_) {
        return false;
    }
    if (auto *rocks = dynamic_cast<const MetaRocksBackend *>(persistent_backend_.get())) {
        rocks->GetStorageStats(out);
        return true;
    }
    // A diskless promotion still owns an instance whose RocksDB backup is unavailable.
    out.persistent_failure = hot_best_effort_backup_;
    return hot_best_effort_backup_;
}

void MetaStorageBackendManager::RecordRecoveredReporters(const CacheLocationMapVector &locations,
                                                          const std::vector<ErrorCode> &results) {
    // Use string views while deduplicating a batch. Copy only the distinct reporter identities.
    std::set<std::pair<DataStorageType, std::string_view>> batch;
    for (size_t i = 0; i < locations.size(); ++i) {
        if (results[i] != EC_OK) {
            continue;
        }
        for (const auto &[id, location] : locations[i]) {
            if (!location || !IsEventReportStorageType(location->type())) {
                continue;
            }
            std::string_view type, medium, host;
            if (SnapshotUriUtils::ParseEventReportLocationIdView(id, type, medium, host)) {
                batch.emplace(location->type(), host);
            }
        }
    }
    if (!batch.empty()) {
        std::lock_guard<std::mutex> lock(recovered_reporters_mutex_);
        for (const auto &[type, host] : batch) {
            recovered_reporters_.emplace(type, host);
        }
    }
}

bool MetaStorageBackendManager::RecoveredReporter(DataStorageType type, const std::string &host) const {
    std::lock_guard<std::mutex> lock(recovered_reporters_mutex_);
    return recovered_reporters_.count({type, host}) != 0;
}

bool MetaStorageBackendManager::EstimateRecoveryGrowth(RequestContext *request_context,
                                                       const KeyVector &keys,
                                                       const CacheLocationMapVector &locations,
                                                       size_t &growth) const noexcept {
    const auto *local = dynamic_cast<const MetaLocalBackend *>(cache_backend_.get());
    if (!local || locations.size() != keys.size()) {
        return false;
    }
    const bool recovering = GetRecoverState() == RecoverState::kRecover;
    KeyTypeVec missing_keys;
    std::vector<size_t> missing_indices;
    std::vector<size_t> estimates(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        bool resident = false;
        if (!local->EstimateRecoveryGrowth(keys[i], locations[i], estimates[i], resident)) {
            return false;
        }
        if (recovering && !resident) {
            missing_keys.push_back(keys[i]);
            missing_indices.push_back(i);
        }
    }
    // Mirror EnsureKeyInCache without populating the LRU during admission. Deleted keys
    // and genuine misses keep the new-entry estimate even if a queued delete is pending.
    FilterRecoverFallbackKeys(missing_keys, missing_indices);
    if (!missing_keys.empty()) {
        if (!persistent_backend_) {
            return false;
        }
        CacheLocationMapVector stored;
        PropertyMapVector properties;
        const auto results = persistent_backend_->Get(request_context, missing_keys, stored, properties);
        if (results.size() != missing_keys.size() || stored.size() != missing_keys.size() ||
            properties.size() != missing_keys.size()) {
            return false;
        }
        for (size_t i = 0; i < missing_keys.size(); ++i) {
            if (results[i] == EC_NOENT) {
                continue;
            }
            if (results[i] != EC_OK) {
                return false;
            }
            const size_t index = missing_indices[i];
            estimates[index] = MetaLocalBackend::EstimateColdRecoveryGrowth(stored[i], properties[i], locations[index]);
        }
    }
    growth = 0;
    for (const size_t bytes : estimates) {
        if (bytes > std::numeric_limits<size_t>::max() - growth) {
            return false;
        }
        growth += bytes;
    }
    return true;
}

size_t MetaStorageBackendManager::GetMemUsage() const noexcept {
    size_t usage = 0;
    if (const auto pipeline = std::atomic_load(&encoding_pipeline_)) {
        usage += pipeline->GetMemUsage();
    }
    if (persistent_backend_) {
        usage += persistent_backend_->GetMemUsage();
    }
    if (cache_backend_) {
        usage += cache_backend_->GetMemUsage();
    }
    return usage;
}

int64_t MetaStorageBackendManager::GetOldestAccessTime() const noexcept {
    int64_t oldest = INT64_MAX;
    if (persistent_backend_) {
        oldest = std::min(oldest, persistent_backend_->GetOldestAccessTime());
    }
    if (cache_backend_) {
        oldest = std::min(oldest, cache_backend_->GetOldestAccessTime());
    }
    return oldest;
}

void MetaStorageBackendManager::SetRevisitHistogram(std::shared_ptr<RevisitIntervalHistogram> histogram) {
    // 无条件调用两个 backend 的 SetRevisitHistogram
    // 基类默认实现为空操作（no-op），只有支持重访间隔统计的 backend 才会重写
    if (persistent_backend_) {
        persistent_backend_->SetRevisitHistogram(histogram);
    }
    if (cache_backend_) {
        cache_backend_->SetRevisitHistogram(histogram);
    }
}

} // namespace kv_cache_manager
