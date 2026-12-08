#include "src/master/meta/meta_storage_backend_manager.h"

#include <algorithm>
#include <cassert>
#include <climits>
#include <exception>
#include <string_view>
#include <typeinfo>
#include <unordered_set>
#include <utility>

#include "src/master/common/env_util.h"
#include "src/master/common/error_code.h"
#include "src/master/common/logger.h"
#include "src/master/common/request_context.h"
#include "src/master/common/scoped_jemalloc_arena_rotation.h"
#include "src/master/common/standard_uri.h"
#include "src/master/common/timestamp_util.h"
#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/meta/common.h"
#include "src/master/meta/meta_local_backend.h"
#include "src/master/meta/meta_storage_backend_factory.h"
#include "src/master/metrics/metrics_collector.h"

namespace kv_cache_manager {

namespace {
constexpr int64_t kRecoverScanBatchSize = 1000;
constexpr int kRecoverMaxConsecutiveFailures = 3;
constexpr std::string_view kCacheScanCursorPrefix = "c:";
constexpr std::string_view kPersistentScanCursorPrefix = "p:";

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

ErrorCode MetaStorageBackendManager::Init(const std::string &instance_id,
                                          const std::shared_ptr<MetaStorageBackendConfig> &config) noexcept {
    return Init(instance_id, config, nullptr, {});
}

ErrorCode MetaStorageBackendManager::Init(const std::string &instance_id,
                                          const std::shared_ptr<MetaStorageBackendConfig> &config,
                                          std::unique_ptr<MetaCacheBaseBackend> injected_local,
                                          const SharedLocationSpecName &simple_spec_name) noexcept {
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
        if (!storage_uri.empty()) {
            StandardUri uri = StandardUri::FromUri(storage_uri);
            if (!uri.Valid()) {
                KVCM_LOG_ERROR("invalid storage uri[%s]", storage_uri.c_str());
                return EC_BADARGS;
            }
            persistent_type = uri.GetParam("persistent_type");
            cache_type = uri.GetParam("cache_type");
        }
        // default to redis / local
        persistent_type = persistent_type.empty() ? META_REDIS_BACKEND_TYPE_STR : persistent_type;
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
            MetaStorageBackendFactory::CreatePersistentBackend(instance_id, persistent_config, simple_spec_name);
        if (!persistent_backend) {
            KVCM_LOG_ERROR("fail to create persistent backend uri[%s]", storage_uri.c_str());
            return EC_ERROR;
        }
        auto cache_config = std::make_shared<MetaStorageBackendConfig>(cache_type);
        cache_config->SetStorageUri(storage_uri);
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
        instance_id_ = instance_id;
        persistent_backend_ = std::move(persistent_backend);
        cache_backend_ = std::move(cache_backend);
        memory_primary_ = config->GetMemoryPrimary();
        force_deleting_async_enqueue_ = config->GetForceDeletingAsyncEnqueue();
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

ErrorCode MetaStorageBackendManager::Open() noexcept {
    std::lock_guard<std::mutex> lifecycle_guard(lifecycle_mutex_);
    if (opened_ || IsRetiring()) {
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
        is_closed_.store(true, std::memory_order_release);
        const ErrorCode close_ec = persistent_backend_->Close();
        KVCM_LOG_ERROR(
            "open persistent failed, instance[%s] ec[%d] rollback_close_ec[%d]", instance_id_.c_str(), ec, close_ec);
        return ec;
    }
    is_closed_.store(false, std::memory_order_release);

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
        is_closed_.store(true, std::memory_order_release);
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
    recover_state_.store(RecoverState::kRecover, std::memory_order_release);
    try {
        recover_thread_ = std::thread(&MetaStorageBackendManager::AsyncRecoverTask, this);
    } catch (const std::exception &e) {
        // Open is noexcept, so thread construction must not escape. Roll both
        // backends back to a closed state instead of publishing a manager that
        // can never finish recovery.
        is_closed_.store(true, std::memory_order_release);
        ErrorCode cache_close_ec = cache_backend_->Close();
        ErrorCode persistent_close_ec = persistent_backend_->Close();
        KVCM_LOG_ERROR("start async recover failed, instance[%s] error[%s] "
                       "cache_close_ec[%d] persistent_close_ec[%d]",
                       instance_id_.c_str(),
                       e.what(),
                       cache_close_ec,
                       persistent_close_ec);
        return EC_ERROR;
    } catch (...) {
        is_closed_.store(true, std::memory_order_release);
        ErrorCode cache_close_ec = cache_backend_->Close();
        ErrorCode persistent_close_ec = persistent_backend_->Close();
        KVCM_LOG_ERROR("start async recover failed with unknown exception, instance[%s] "
                       "cache_close_ec[%d] persistent_close_ec[%d]",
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
    is_closed_.store(true, std::memory_order_release);
    if (recover_thread_.joinable()) {
        recover_thread_.join();
    }
    if (!opened_) {
        return EC_OK;
    }

    ErrorCode cache_ec = EC_OK;
    ErrorCode persistent_ec = EC_OK;
    if (cache_backend_) {
        cache_ec = cache_backend_->Close();
    }
    if (persistent_backend_) {
        persistent_ec = persistent_backend_->Close();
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

ErrorCode MetaStorageBackendManager::Retire() noexcept {
    std::lock_guard<std::mutex> lifecycle_guard(lifecycle_mutex_);
    if (!persistent_backend_) {
        return EC_ERROR;
    }
    if (!IsRetiring()) {
        if (!SyncAll()) {
            return EC_ERROR;
        }
        const ErrorCode ec = DeleteMetaData();
        if (ec != EC_OK) {
            return ec;
        }
        if (!SyncAll()) {
            return EC_ERROR;
        }
        retire_prepared_.store(true, std::memory_order_release);
    }
    is_closed_.store(true, std::memory_order_release);
    if (recover_thread_.joinable()) {
        recover_thread_.join();
    }
    return persistent_backend_->Retire();
}

void MetaStorageBackendManager::AsyncRecoverTask() noexcept {
    KVCM_LOG_INFO("meta storage backend manager async recover started, instance[%s]", instance_id_.c_str());
    // TODO(recovery-executor): Arena rotation is a transitional workaround for
    // single-threaded recovery. Introduce a bounded business worker pool shared
    // by HTTP/gRPC request handling and recovery, separate from transport IO.
    // Dispatch cache-object construction/deserialization AND insertion to those
    // workers, rather than only enqueueing already-created objects. This aligns
    // recovery and request allocations without arena switching and allows
    // parallel recovery batches. Preserve retry/write/tombstone protections,
    // bound in-flight work, and drain tasks before publishing recovery complete
    // or closing the backend; retire rotation once this path is validated.
    ScopedJemallocArenaRotation arena_rotation(EnvUtil::GetEnv("KVCM_RECOVER_ARENA_ROTATION_ENABLED", true));
    std::string cursor = SCAN_BASE_CURSOR;
    int64_t total_backfilled_keys = 0;
    int consecutive_failures = 0;
    std::string next_cursor;
    KeyTypeVec scanned_keys;
    FieldMapVec field_maps;
    bool has_pending_batch = false;
    bool recovery_complete = false;
    while (!recovery_complete) {
        if (is_closed_.load(std::memory_order_acquire)) {
            KVCM_LOG_INFO("async recover aborted due to close, instance[%s]", instance_id_.c_str());
            return;
        }

        if (!has_pending_batch) {
            scanned_keys.clear();
            field_maps.clear();
            ErrorCode scan_ec =
                persistent_backend_->ListKeys(nullptr, cursor, kRecoverScanBatchSize, next_cursor, scanned_keys);
            if (scan_ec != EC_OK) {
                ++consecutive_failures;
                KVCM_LOG_ERROR("async recover scan failed, instance[%s] cursor[%s] ec[%d] attempt[%d/%d]",
                               instance_id_.c_str(),
                               cursor.c_str(),
                               scan_ec,
                               consecutive_failures,
                               kRecoverMaxConsecutiveFailures);
                if (consecutive_failures >= kRecoverMaxConsecutiveFailures) {
                    KVCM_LOG_ERROR("async recover giving up after %d consecutive scan failures, "
                                   "leaving backend in Recover, instance[%s]",
                                   kRecoverMaxConsecutiveFailures,
                                   instance_id_.c_str());
                    break;
                }
                continue;
            }

            if (scanned_keys.empty()) {
                consecutive_failures = 0;
                cursor = next_cursor;
                recovery_complete = (cursor == SCAN_BASE_CURSOR);
                continue;
            }
            // Redis SCAN is not a stable snapshot.  Once a cursor yields a
            // batch, retain those exact keys across Get/backfill retries;
            // rescanning the cursor could return a different set and let the
            // failed keys disappear before recovery is published complete.
            // Bind before Get allocates/deserializes the cache objects. Retries
            // keep this batch's arena; scope exit restores the original binding.
            arena_rotation.Rotate();
            has_pending_batch = true;
        }
        CacheLocationMapVector locations;
        PropertyMapVector properties;
        std::vector<ErrorCode> get_error_codes = persistent_backend_->Get(nullptr, scanned_keys, locations, properties);
        if (get_error_codes.size() != scanned_keys.size() || locations.size() != scanned_keys.size() ||
            properties.size() != scanned_keys.size()) {
            KVCM_LOG_ERROR("async recover Get results[%lu] locations[%lu] properties[%lu] mismatch keys[%lu], "
                           "skip batch",
                           get_error_codes.size(),
                           locations.size(),
                           properties.size(),
                           scanned_keys.size());
            ++consecutive_failures;
            if (consecutive_failures >= kRecoverMaxConsecutiveFailures) {
                KVCM_LOG_ERROR("async recover giving up after %d malformed Get responses, "
                               "leaving backend in Recover, instance[%s]",
                               kRecoverMaxConsecutiveFailures,
                               instance_id_.c_str());
                break;
            }
            continue;
        }
        bool get_complete = true;
        for (size_t i = 0; i < scanned_keys.size(); ++i) {
            if (get_error_codes[i] != EC_OK && get_error_codes[i] != EC_NOENT) {
                KVCM_LOG_WARN("async recover key[%ld] get failed ec[%d]", scanned_keys[i], get_error_codes[i]);
                get_complete = false;
            }
        }
        if (!get_complete) {
            ++consecutive_failures;
            if (consecutive_failures >= kRecoverMaxConsecutiveFailures) {
                KVCM_LOG_ERROR("async recover giving up after %d incomplete Get responses, "
                               "leaving backend in Recover, instance[%s]",
                               kRecoverMaxConsecutiveFailures,
                               instance_id_.c_str());
                break;
            }
            continue;
        }

        bool backfill_success = false;
        const int64_t backfilled_keys =
            BackfillKeysToCache(scanned_keys, locations, properties, get_error_codes, &backfill_success);
        if (!backfill_success) {
            ++consecutive_failures;
            KVCM_LOG_ERROR("async recover backfill failed, instance[%s] cursor[%s] attempt[%d/%d]",
                           instance_id_.c_str(),
                           cursor.c_str(),
                           consecutive_failures,
                           kRecoverMaxConsecutiveFailures);
            if (consecutive_failures >= kRecoverMaxConsecutiveFailures) {
                KVCM_LOG_ERROR("async recover giving up after %d consecutive backfill failures, "
                               "leaving backend in Recover, instance[%s]",
                               kRecoverMaxConsecutiveFailures,
                               instance_id_.c_str());
                break;
            }
            continue;
        }

        total_backfilled_keys += backfilled_keys;
        consecutive_failures = 0;
        cursor = next_cursor;
        recovery_complete = (cursor == SCAN_BASE_CURSOR);
        has_pending_batch = false;
    }

    if (!recovery_complete) {
        // Recover mode is deliberately retained. Reads can still fall back to
        // persistent storage, and delete tombstones must remain live so a
        // partial cache cannot resurrect keys through a late backfill.
        KVCM_LOG_ERROR("async recover incomplete, instance[%s] total_backfilled_keys[%ld], "
                       "backend remains in Recover",
                       instance_id_.c_str(),
                       total_backfilled_keys);
        return;
    }

    KVCM_LOG_INFO(
        "async recover completed instance[%s] total_backfilled_keys[%ld]", instance_id_.c_str(), total_backfilled_keys);
    recover_state_.store(RecoverState::kRunning, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lock(deleted_keys_mutex_);
        deleted_keys_.clear();
    }
}

void MetaStorageBackendManager::FilterRecoverFallbackKeys(KeyTypeVec &keys,
                                                          std::vector<size_t> &indices) const noexcept {
    if (keys.empty()) {
        return;
    }
    assert(keys.size() == indices.size());
    std::lock_guard<std::mutex> lock(deleted_keys_mutex_);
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
    std::lock_guard<std::mutex> lock(deleted_keys_mutex_);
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
                                                       bool *out_success) noexcept {
    if (out_success) {
        *out_success = false;
    }
    std::lock_guard<std::mutex> lock(deleted_keys_mutex_);

    // Merge get errors and deleted-key tombstones into a single error vector.
    if (get_error_codes.size() != keys.size() || locations.size() != keys.size() || properties.size() != keys.size()) {
        KVCM_LOG_ERROR("backfill results[%lu] locations[%lu] properties[%lu] mismatch keys[%lu], skip batch",
                       get_error_codes.size(),
                       locations.size(),
                       properties.size(),
                       keys.size());
        return 0;
    }
    int64_t valid_count = 0;
    std::vector<ErrorCode> merged_error_codes = get_error_codes;
    for (size_t i = 0; i < keys.size(); ++i) {
        if (merged_error_codes[i] != EC_OK && merged_error_codes[i] != EC_NOENT) {
            KVCM_LOG_ERROR("backfill source read failed key[%ld] ec[%d], skip batch", keys[i], merged_error_codes[i]);
            return 0;
        }
        if (merged_error_codes[i] == EC_OK && deleted_keys_.count(keys[i]) > 0) {
            merged_error_codes[i] = EC_NOENT;
        }
        valid_count += (merged_error_codes[i] == EC_OK);
    }
    if (valid_count == 0) {
        if (out_success) {
            *out_success = true;
        }
        return 0;
    }

    std::vector<ErrorCode> put_results =
        cache_backend_->PutIfAbsent(nullptr, keys, locations, properties, merged_error_codes);
    if (put_results.size() != keys.size()) {
        KVCM_LOG_ERROR(
            "backfill PutIfAbsent results[%lu] mismatch keys[%lu], skip accounting", put_results.size(), keys.size());
        return 0;
    }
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
    if (out_success) {
        *out_success = write_complete;
    }
    return backfilled_count;
}

ErrorCode MetaStorageBackendManager::StorageHealth() const noexcept {
    const auto failed = persistence_error_.load(std::memory_order_acquire);
    if (failed != EC_OK) {
        return failed;
    }
    return persistent_backend_ && persistent_backend_->SupportsReservedWrite() ? persistent_backend_->GetHealth()
                                                                               : EC_OK;
}

ErrorCode MetaStorageBackendManager::GetHealth() const noexcept {
    const auto health = StorageHealth();
    if (health != EC_OK) {
        return health;
    }
    if (persistent_backend_ && persistent_backend_->SupportsReservedWrite() && cache_backend_ &&
        GetRecoverState() != RecoverState::kRunning) {
        return EC_TIMEOUT;
    }
    return EC_OK;
}

ErrorCode MetaStorageBackendManager::ReserveLocalWrite(const WriteRoute &route,
                                                       MetaWriteKind kind,
                                                       RequestContext *context,
                                                       const KeyVector &keys,
                                                       const CacheLocationMapVector *locations,
                                                       const PropertyMapVector *properties,
                                                       const LocationIdsPerKey *ids,
                                                       std::unique_ptr<MetaWriteReservation> &reservation,
                                                       bool require_persistence) noexcept {
    if (!route.local_primary || !route.secondary || !route.secondary->SupportsReservedWrite()) {
        return EC_OK;
    }
    const auto health = GetHealth();
    if (health != EC_OK) {
        return health;
    }
    const auto status =
        require_persistence
            ? route.secondary->ReserveStrictWrite(kind, context, keys, locations, properties, ids, &reservation)
            : route.secondary->ReserveWrite(kind, context, keys, locations, properties, ids, &reservation);
    if (status == EC_OK && !reservation) {
        return EC_CORRUPTION;
    }
    return status;
}

std::vector<ErrorCode>
MetaStorageBackendManager::PublishLocalWrite(std::unique_ptr<MetaWriteReservation> &reservation,
                                             MetaWriteKind kind,
                                             const KeyVector &keys,
                                             const std::vector<ErrorCode> &local_results) noexcept {
    if (local_results.size() != keys.size()) {
        persistence_error_.store(EC_CORRUPTION, std::memory_order_release);
        return std::vector<ErrorCode>(keys.size(), EC_CORRUPTION);
    }
    auto published = reservation->Publish(local_results);
    if (published.size() != keys.size()) {
        persistence_error_.store(EC_CORRUPTION, std::memory_order_release);
        return std::vector<ErrorCode>(keys.size(), EC_CORRUPTION);
    }
    const bool deleting = kind == MetaWriteKind::kDelete || kind == MetaWriteKind::kDeleteLocations;
    for (size_t i = 0; i < keys.size(); ++i) {
        const bool local_accepted = local_results[i] == EC_OK || (deleting && local_results[i] == EC_NOENT);
        // A WAL wait timeout is an unknown outcome, not a permanent failure.
        // StorageHealth below still fences actual backend failures.
        if (published[i] == EC_TIMEOUT && local_accepted) {
            continue;
        }
        if (published[i] != local_results[i] && !(deleting && local_results[i] == EC_NOENT && published[i] == EC_OK)) {
            persistence_error_.store(published[i] == EC_OK ? EC_CORRUPTION : EC_IO_ERROR, std::memory_order_release);
        }
    }
    const auto health = StorageHealth();
    for (size_t i = 0; i < keys.size(); ++i) {
        if (local_results[i] != EC_OK && !(deleting && local_results[i] == EC_NOENT)) {
            published[i] = local_results[i];
        } else if (health != EC_OK) {
            published[i] = health;
        }
    }
    return published;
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

std::vector<ErrorCode>
MetaStorageBackendManager::Put(RequestContext *request_context, BatchMetaData &batch, WriteOutcome *outcome) noexcept {
    if (outcome) {
        *outcome = {};
    }
    const KeyVector &keys = batch.batch_keys;
    if (const auto health = GetHealth(); health != EC_OK) {
        return std::vector<ErrorCode>(keys.size(), health);
    }

    batch.EnsureLocationsAndPropertiesResized();
    CacheLocationMapVector &locations = batch.batch_locations;
    PropertyMapVector &properties = batch.batch_properties;
    const WriteRoute route =
        GetWriteRoute(memory_primary_ && recover_state_.load(std::memory_order_acquire) == RecoverState::kRunning);
    std::unique_ptr<MetaWriteReservation> reservation;
    const auto reserved = ReserveLocalWrite(
        route, MetaWriteKind::kPut, request_context, keys, &locations, &properties, nullptr, reservation);
    if (reserved != EC_OK) {
        return std::vector<ErrorCode>(keys.size(), reserved);
    }
    const int64_t cache_begin = route.local_primary ? TimestampUtil::GetCurrentTimeUs() : 0;
    std::vector<ErrorCode> primary_results = WritePrimary(request_context, batch, route, true);
    if (route.local_primary && request_context) {
        auto *mc = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
        KVCM_METRICS_COLLECTOR_SET_METRICS(
            mc, meta_indexer, cache_backend_put_time_us, TimestampUtil::GetCurrentTimeUs() - cache_begin);
    }
    if (reservation) {
        auto results = PublishLocalWrite(reservation, MetaWriteKind::kPut, keys, primary_results);
        if (outcome && primary_results.size() == keys.size()) {
            outcome->local_results = std::move(primary_results);
        }
        return results;
    }
    if (primary_results.size() != keys.size()) {
        KVCM_LOG_ERROR("primary Put results[%lu] mismatch keys[%lu]", primary_results.size(), keys.size());
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }
    if (!route.secondary) {
        return primary_results;
    }
    const int64_t secondary_begin = route.local_primary ? 0 : TimestampUtil::GetCurrentTimeUs();
    auto secondary_results = route.secondary->Put(request_context, keys, locations, properties, primary_results);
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
                                                         BatchMetaData &batch,
                                                         WriteOutcome *outcome) noexcept {
    if (outcome) {
        *outcome = {};
    }
    const KeyVector &keys = batch.batch_keys;
    if (const auto health = GetHealth(); health != EC_OK) {
        return std::vector<ErrorCode>(keys.size(), health);
    }

    batch.EnsureLocationsAndPropertiesResized();
    CacheLocationMapVector &locations = batch.batch_locations;
    PropertyMapVector &properties = batch.batch_properties;

    const WriteRoute route =
        GetWriteRoute(memory_primary_ && recover_state_.load(std::memory_order_acquire) == RecoverState::kRunning);
    // Upsert may touch only a subset of fields, so missing Recover keys must
    // be filled first to avoid overwriting unmentioned fields with empty values.
    if (cache_backend_ && recover_state_.load(std::memory_order_acquire) == RecoverState::kRecover) {
        if (!EnsureKeyInCache(request_context, keys)) {
            return std::vector<ErrorCode>(keys.size(), EC_ERROR);
        }
    }
    std::unique_ptr<MetaWriteReservation> reservation;
    // DELETING changes must enter persistence before they can authorize a
    // physical delete, including when forced Redis retries are disabled.
    const auto reserved = ReserveLocalWrite(route,
                                            MetaWriteKind::kUpsert,
                                            request_context,
                                            keys,
                                            &locations,
                                            &properties,
                                            nullptr,
                                            reservation,
                                            !batch.batch_secondary_admission_indices.empty());
    if (reserved != EC_OK) {
        return std::vector<ErrorCode>(keys.size(), reserved);
    }
    const int64_t cache_begin = route.local_primary ? TimestampUtil::GetCurrentTimeUs() : 0;
    std::vector<ErrorCode> primary_results = WritePrimary(request_context, batch, route, false);
    if (route.local_primary && request_context) {
        auto *mc = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
        KVCM_METRICS_COLLECTOR_SET_METRICS(
            mc, meta_indexer, cache_backend_upsert_time_us, TimestampUtil::GetCurrentTimeUs() - cache_begin);
    }
    if (reservation) {
        auto results = PublishLocalWrite(reservation, MetaWriteKind::kUpsert, keys, primary_results);
        if (outcome && primary_results.size() == keys.size()) {
            outcome->local_results = std::move(primary_results);
        }
        return results;
    }
    if (primary_results.size() != keys.size()) {
        KVCM_LOG_ERROR("primary Upsert results[%lu] mismatch keys[%lu]", primary_results.size(), keys.size());
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }
    if (!route.secondary) {
        return primary_results;
    }
    const int64_t secondary_begin = route.local_primary ? 0 : TimestampUtil::GetCurrentTimeUs();
    auto secondary_results = route.secondary->Upsert(request_context, keys, locations, properties, primary_results);
    if (!route.local_primary && request_context) {
        auto *mc = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
        KVCM_METRICS_COLLECTOR_SET_METRICS(
            mc, meta_indexer, cache_backend_upsert_time_us, TimestampUtil::GetCurrentTimeUs() - secondary_begin);
    }
    if (route.local_primary) {
        // A DELETING value authorizes a later physical delete after Sync. Its
        // backup must have entered the secondary queue before this Upsert can
        // report success; ordinary memory-primary writes remain best-effort.
        assert(secondary_results.size() == keys.size());
        if (force_deleting_async_enqueue_) {
            KeyVector forced_keys;
            CacheLocationMapVector forced_locations;
            PropertyMapVector forced_properties;
            std::vector<size_t> forced_indices;
            for (const size_t i : batch.batch_secondary_admission_indices) {
                assert(i < keys.size());
                if (primary_results[i] == EC_OK && secondary_results[i] != EC_OK) {
                    forced_keys.push_back(keys[i]);
                    forced_locations.push_back(std::move(locations[i]));
                    forced_properties.push_back(std::move(properties[i]));
                    forced_indices.push_back(i);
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

std::vector<ErrorCode> MetaStorageBackendManager::UpsertSingleLocations(RequestContext *request_context,
                                                                        const KeyVector &keys,
                                                                        const LocationIdRefVector &location_ids,
                                                                        const CacheLocationVector &locations) noexcept {
    if (const auto health = GetHealth(); health != EC_OK) {
        return std::vector<ErrorCode>(keys.size(), health);
    }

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
    if (const auto health = GetHealth(); health != EC_OK) {
        out_results.assign(keys.size(), health);
        scratch.ReleaseRetainedHandles();
        return;
    }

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
    if (const auto health = GetHealth(); health != EC_OK) {
        out_results.assign(keys.size(), health);
        scratch.ReleaseRetainedHandles();
        return;
    }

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
                                                         const KeyVector &keys,
                                                         WriteOutcome *outcome) noexcept {
    if (outcome) {
        *outcome = {};
    }
    if (const auto health = GetHealth(); health != EC_OK) {
        return std::vector<ErrorCode>(keys.size(), health);
    }

    const WriteRoute route =
        GetWriteRoute(memory_primary_ && recover_state_.load(std::memory_order_acquire) == RecoverState::kRunning);
    std::unique_ptr<MetaWriteReservation> reservation;
    const auto reserved =
        ReserveLocalWrite(route, MetaWriteKind::kDelete, request_context, keys, nullptr, nullptr, nullptr, reservation);
    if (reserved != EC_OK) {
        return std::vector<ErrorCode>(keys.size(), reserved);
    }
    const int64_t cache_begin = route.local_primary ? TimestampUtil::GetCurrentTimeUs() : 0;
    std::vector<ErrorCode> primary_results = route.primary.Delete(request_context, keys);
    if (route.local_primary && request_context) {
        auto *mc = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
        KVCM_METRICS_COLLECTOR_SET_METRICS(
            mc, meta_indexer, cache_backend_delete_time_us, TimestampUtil::GetCurrentTimeUs() - cache_begin);
    }
    if (reservation) {
        auto results = PublishLocalWrite(reservation, MetaWriteKind::kDelete, keys, primary_results);
        if (outcome && primary_results.size() == keys.size()) {
            outcome->local_results = std::move(primary_results);
        }
        return results;
    }
    if (primary_results.size() != keys.size()) {
        KVCM_LOG_ERROR("primary Delete results[%lu] mismatch keys[%lu]", primary_results.size(), keys.size());
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }
    RecordRecoverDeletedKeys(keys, primary_results);
    if (!route.secondary) {
        return primary_results;
    }
    const int64_t secondary_begin = route.local_primary ? 0 : TimestampUtil::GetCurrentTimeUs();
    auto secondary_results = route.secondary->Delete(request_context, keys, primary_results);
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
                                                         int32_t &out_reclaimed_count,
                                                         WriteOutcome *outcome) noexcept {
    if (outcome) {
        *outcome = {};
    }
    if (const auto health = GetHealth(); health != EC_OK) {
        out_reclaimed_count = 0;
        return std::vector<ErrorCode>(keys.size(), health);
    }

    out_reclaimed_count = 0;
    if (keys.empty()) {
        return {};
    }
    if (location_ids.size() != keys.size()) {
        return std::vector<ErrorCode>(keys.size(), EC_BADARGS);
    }

    const bool has_noop =
        std::any_of(location_ids.begin(), location_ids.end(), [](const auto &ids) { return ids.empty(); });
    if (has_noop &&
        std::all_of(location_ids.begin(), location_ids.end(), [](const auto &ids) { return ids.empty(); })) {
        return std::vector<ErrorCode>(keys.size(), EC_OK);
    }
    const auto reclaim_changed_keys = [&](const std::vector<ErrorCode> &results,
                                          int32_t *local_reclaimed_count = nullptr,
                                          const std::vector<ErrorCode> *completion_results = nullptr) {
        if (!has_noop) {
            return MaybeReclaimEmptyKeys(request_context, keys, results, local_reclaimed_count, completion_results);
        }
        auto changed_results = results;
        for (size_t i = 0; i < changed_results.size(); ++i) {
            if (location_ids[i].empty()) {
                changed_results[i] = EC_NOENT;
            }
        }
        return MaybeReclaimEmptyKeys(request_context, keys, changed_results, local_reclaimed_count, completion_results);
    };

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

    std::unique_ptr<MetaWriteReservation> reservation;
    const auto reserved = ReserveLocalWrite(
        route, MetaWriteKind::kDeleteLocations, request_context, keys, nullptr, nullptr, &location_ids, reservation);
    if (reserved != EC_OK) {
        auto results = std::vector<ErrorCode>(keys.size(), reserved);
        for (size_t i = 0; i < keys.size(); ++i) {
            if (location_ids[i].empty()) {
                results[i] = EC_OK;
            }
        }
        return results;
    }
    const int64_t cache_begin = route.local_primary ? TimestampUtil::GetCurrentTimeUs() : 0;
    std::vector<ErrorCode> primary_results = route.primary.DeleteLocations(request_context, keys, location_ids);
    if (route.local_primary && request_context) {
        auto *mc = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
        KVCM_METRICS_COLLECTOR_SET_METRICS(
            mc, meta_indexer, cache_backend_delete_time_us, TimestampUtil::GetCurrentTimeUs() - cache_begin);
    }
    if (reservation) {
        auto results = PublishLocalWrite(reservation, MetaWriteKind::kDeleteLocations, keys, primary_results);
        int32_t local_reclaimed_count = 0;
        out_reclaimed_count = reclaim_changed_keys(primary_results, &local_reclaimed_count, &results);
        if (outcome && primary_results.size() == keys.size()) {
            outcome->local_results = std::move(primary_results);
            outcome->local_reclaimed_count = local_reclaimed_count;
        }
        return results;
    }
    if (primary_results.size() != keys.size()) {
        KVCM_LOG_ERROR("primary DeleteLocations results[%lu] mismatch keys[%lu]", primary_results.size(), keys.size());
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }
    std::vector<ErrorCode> secondary_results;
    if (route.secondary) {
        const int64_t secondary_begin = route.local_primary ? 0 : TimestampUtil::GetCurrentTimeUs();
        secondary_results = route.secondary->DeleteLocations(request_context, keys, location_ids, primary_results);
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

    out_reclaimed_count = reclaim_changed_keys(results);
    return route.local_primary || !route.secondary ? std::move(primary_results) : std::move(secondary_results);
}

ErrorCode MetaStorageBackendManager::TrimPersistentOrphans(RequestContext *request_context,
                                                           const KeyVector &keys,
                                                           KeyVector &out_trimmed_keys) noexcept {
    if (const auto health = GetHealth(); health != EC_OK) {
        out_trimmed_keys.clear();
        return health;
    }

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

    const auto delete_results = persistent_backend_->ForceDelete(request_context, out_trimmed_keys);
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

std::vector<ErrorCode> MetaStorageBackendManager::DeleteLocationsForMaintenance(RequestContext *request_context,
                                                                                const KeyVector &keys,
                                                                                const LocationIdsPerKey &location_ids,
                                                                                int32_t &out_reclaimed_count,
                                                                                bool local_primary,
                                                                                WriteOutcome *outcome) noexcept {
    if (outcome) {
        *outcome = {};
    }
    if (const auto health = GetHealth(); health != EC_OK) {
        out_reclaimed_count = 0;
        return std::vector<ErrorCode>(keys.size(), health);
    }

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
        const bool only_targets = std::all_of(
            existing_location_ids[i].begin(), existing_location_ids[i].end(), [&](const LocationId &existing_id) {
                return std::find(location_ids[i].begin(), location_ids[i].end(), existing_id) != location_ids[i].end();
            });
        if (only_targets) {
            whole_key_indexes.push_back(i);
        } else {
            target_only_indexes.push_back(i);
        }
    }

    const bool track_local =
        outcome && route.local_primary && route.secondary && route.secondary->SupportsReservedWrite();
    bool local_called = false;
    if (track_local) {
        outcome->local_results = results;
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

        std::unique_ptr<MetaWriteReservation> reservation;
        const auto reserved = ReserveLocalWrite(route,
                                                MetaWriteKind::kDeleteLocations,
                                                request_context,
                                                target_keys,
                                                nullptr,
                                                nullptr,
                                                &target_location_ids,
                                                reservation,
                                                true);
        std::vector<ErrorCode> primary_results =
            reserved == EC_OK
                ? route.primary.DeleteLocationsForMaintenance(request_context, target_keys, target_location_ids)
                : std::vector<ErrorCode>(target_keys.size(), reserved);
        std::vector<ErrorCode> target_results =
            reservation ? PublishLocalWrite(reservation, MetaWriteKind::kDeleteLocations, target_keys, primary_results)
                        : primary_results;
        const bool local_applied = reservation != nullptr;
        local_called = local_called || local_applied;
        if (primary_results.size() != target_only_indexes.size()) {
            KVCM_LOG_ERROR("primary maintenance target delete results[%lu] mismatch keys[%lu]",
                           primary_results.size(),
                           target_only_indexes.size());
            primary_results.assign(target_only_indexes.size(), EC_ERROR);
            target_results.assign(target_only_indexes.size(), EC_ERROR);
        }
        if (route.secondary && !reservation && reserved == EC_OK) {
            auto secondary_results = route.secondary->DeleteLocationsForMaintenance(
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
            if (track_local) {
                outcome->local_results[target_only_indexes[i]] =
                    local_applied ? primary_results[i] : results[target_only_indexes[i]];
            }
        }
    }

    if (!whole_key_indexes.empty()) {
        KeyVector whole_keys;
        whole_keys.reserve(whole_key_indexes.size());
        for (const size_t index : whole_key_indexes) {
            whole_keys.push_back(keys[index]);
        }

        std::unique_ptr<MetaWriteReservation> reservation;
        const auto reserved = ReserveLocalWrite(
            route, MetaWriteKind::kDelete, request_context, whole_keys, nullptr, nullptr, nullptr, reservation, true);
        std::vector<ErrorCode> primary_results = reserved == EC_OK
                                                     ? route.primary.Delete(request_context, whole_keys)
                                                     : std::vector<ErrorCode>(whole_keys.size(), reserved);
        std::vector<ErrorCode> whole_results =
            reservation ? PublishLocalWrite(reservation, MetaWriteKind::kDelete, whole_keys, primary_results)
                        : primary_results;
        const bool local_applied = reservation != nullptr;
        local_called = local_called || local_applied;
        if (primary_results.size() != whole_key_indexes.size()) {
            KVCM_LOG_ERROR("primary maintenance whole-key delete results[%lu] mismatch keys[%lu]",
                           primary_results.size(),
                           whole_key_indexes.size());
            primary_results.assign(whole_key_indexes.size(), EC_ERROR);
            whole_results.assign(whole_key_indexes.size(), EC_ERROR);
        }
        // Register before removing the hot key. Backfill either precedes the
        // hot delete, or observes this marker under deleted_keys_mutex_.
        RecordRecoverDeletedKeys(whole_keys, primary_results);
        if (route.secondary && !reservation && reserved == EC_OK) {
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
            auto secondary_results = route.secondary->Delete(request_context, whole_keys, secondary_gate);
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
        std::unordered_set<KeyType> local_reclaimed_keys;
        for (size_t i = 0; i < whole_key_indexes.size(); ++i) {
            const size_t original_index = whole_key_indexes[i];
            if (track_local && local_applied) {
                outcome->local_results[original_index] = primary_results[i];
                if (primary_results[i] == EC_OK) {
                    local_reclaimed_keys.insert(keys[original_index]);
                }
            }
            if (whole_results[i] != EC_OK && whole_results[i] != EC_NOENT) {
                results[original_index] = whole_results[i];
                if (track_local && !local_applied) {
                    outcome->local_results[original_index] = results[original_index];
                }
                continue;
            }
            results[original_index] = EC_OK;
            if (track_local && !local_applied) {
                outcome->local_results[original_index] = results[original_index];
            }
            // The preceding expected-value read admitted at least one target.
            // Count a converged whole-key action once even when one layer was
            // already missing due to an earlier partial attempt.
            reclaimed_keys.insert(keys[original_index]);
        }
        out_reclaimed_count = static_cast<int32_t>(reclaimed_keys.size());
        if (track_local) {
            outcome->local_reclaimed_count = static_cast<int32_t>(local_reclaimed_keys.size());
        }
    }
    if (track_local && !local_called) {
        outcome->local_results.clear();
    }
    return results;
}

int32_t MetaStorageBackendManager::MaybeReclaimEmptyKeys(RequestContext *request_context,
                                                         const KeyVector &keys,
                                                         const std::vector<ErrorCode> &delete_results,
                                                         int32_t *out_local_reclaimed_count,
                                                         const std::vector<ErrorCode> *completion_results) noexcept {
    if (out_local_reclaimed_count) {
        *out_local_reclaimed_count = 0;
    }
    if (delete_results.size() != keys.size() || (completion_results && completion_results->size() != keys.size())) {
        KVCM_LOG_ERROR(
            "delete results[%lu] mismatch keys[%lu], skip empty-key reclamation", delete_results.size(), keys.size());
        return 0;
    }

    KeyVector candidate_keys;
    std::unordered_set<KeyType> seen_candidates;
    std::unordered_set<KeyType> completed_candidates;
    candidate_keys.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        // A single block may contribute several location-deletion tasks to one
        // RMW batch.  Reclaim and account for that block at most once even when
        // several of its locations become empty in the same request.
        if (delete_results[i] == EC_OK && seen_candidates.insert(keys[i]).second) {
            candidate_keys.push_back(keys[i]);
        }
        if (delete_results[i] == EC_OK && completion_results && (*completion_results)[i] == EC_OK) {
            completed_candidates.insert(keys[i]);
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

    WriteOutcome whole_outcome;
    std::vector<ErrorCode> whole_ecs = Delete(request_context, reclaimed_keys, &whole_outcome);
    if (whole_ecs.size() != reclaimed_keys.size()) {
        KVCM_LOG_ERROR("whole-key delete results[%lu] mismatch reclaimed keys[%lu], "
                       "skip key-count adjustment",
                       whole_ecs.size(),
                       reclaimed_keys.size());
        return 0;
    }
    int32_t reclaimed = 0;
    for (size_t i = 0; i < whole_ecs.size(); ++i) {
        if ((whole_ecs[i] == EC_OK || whole_ecs[i] == EC_NOENT) &&
            (!completion_results || completed_candidates.count(reclaimed_keys[i]) != 0)) {
            ++reclaimed;
        }
    }
    if (out_local_reclaimed_count) {
        *out_local_reclaimed_count =
            whole_outcome.local_results.empty()
                ? reclaimed
                : std::count(whole_outcome.local_results.begin(), whole_outcome.local_results.end(), EC_OK);
    }
    return reclaimed;
}

std::vector<ErrorCode> MetaStorageBackendManager::Get(RequestContext *request_context,
                                                      const KeyVector &keys,
                                                      CacheLocationMapVector &out_locations,
                                                      PropertyMapVector &out_properties) noexcept {
    if (const auto health = GetHealth(); health != EC_OK) {
        out_locations.assign(keys.size(), {});
        out_properties.assign(keys.size(), {});
        return std::vector<ErrorCode>(keys.size(), health);
    }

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
    if (const auto health = GetHealth(); health != EC_OK) {
        out_location_maps.assign(keys.size(), {});
        return std::vector<ErrorCode>(keys.size(), health);
    }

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
    if (const auto health = GetHealth(); health != EC_OK) {
        out_locations.assign(keys.size(), {});
        return std::vector<ErrorCode>(keys.size(), health);
    }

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
    if (const auto health = GetHealth(); health != EC_OK) {
        out_location_maps.assign(keys.size(), {});
        return std::vector<ErrorCode>(keys.size(), health);
    }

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

std::vector<ErrorCode> MetaStorageBackendManager::EnsureCacheForGc(RequestContext *request_context,
                                                                   const KeyVector &keys) noexcept {
    if (const auto health = GetHealth(); health != EC_OK) {
        return std::vector<ErrorCode>(keys.size(), health);
    }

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
    if (const auto health = GetHealth(); health != EC_OK) {
        out_locations.Clear(key_count);
        for (size_t i = 0; i < key_count; ++i) {
            out_locations.FinishKey();
        }
        return std::vector<ErrorCode>(key_count, health);
    }

    if (!cache_backend_) {
        return persistent_backend_->GetLocationValuesCompact(request_context, keys, key_count, out_locations);
    }

    if (out_locations.ReadViewsRequested() &&
        recover_state_.load(std::memory_order_acquire) == RecoverState::kRunning) {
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
    if (const auto health = GetHealth(); health != EC_OK) {
        out_locations.assign(keys.size(), {});
        std::vector<std::vector<ErrorCode>> errors(keys.size());
        for (size_t i = 0; i < keys.size() && i < location_ids.size(); ++i) {
            errors[i].assign(location_ids[i].size(), health);
            out_locations[i].assign(location_ids[i].size(), CacheLocationConstPtr{});
        }
        return errors;
    }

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
    if (const auto health = GetHealth(); health != EC_OK) {
        out_locations.assign(keys.size(), {});
        std::vector<std::vector<ErrorCode>> errors(keys.size());
        for (size_t i = 0; i < keys.size() && i < location_ids.size(); ++i) {
            errors[i].assign(location_ids[i].size(), health);
            out_locations[i].assign(location_ids[i].size(), CacheLocationConstPtr{});
        }
        return errors;
    }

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
    if (const auto health = GetHealth(); health != EC_OK) {
        out_locations.assign(keys.size(), {});
        out_key_error_codes.assign(keys.size(), health);
        std::vector<std::vector<ErrorCode>> errors(keys.size());
        for (size_t i = 0; i < keys.size() && i < location_ids.size(); ++i) {
            errors[i].assign(location_ids[i].size(), health);
            out_locations[i].assign(location_ids[i].size(), CacheLocationConstPtr{});
        }
        return errors;
    }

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
    if (const auto health = GetHealth(); health != EC_OK) {
        out_locations.assign(keys.size(), {});
        out_key_error_codes.assign(keys.size(), health);
        return std::vector<ErrorCode>(keys.size(), health);
    }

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
    if (const auto health = GetHealth(); health != EC_OK) {
        out_locations.assign(keys.size(), {});
        out_key_error_codes.assign(keys.size(), health);
        out_results.assign(keys.size(), health);
        scratch.ReleaseRetainedHandles();
        return;
    }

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
    if (const auto health = GetHealth(); health != EC_OK) {
        out_locations.assign(keys.size(), {});
        out_key_error_codes.assign(keys.size(), health);
        out_results.assign(keys.size(), health);
        scratch.ReleaseRetainedHandles();
        return;
    }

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
    return SupportsConcurrentLocationValueReads() && typeid(*persistent_backend_) == typeid(MetaLocalBackend);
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
    if (const auto health = GetHealth(); health != EC_OK) {
        out_location_ids.assign(keys.size(), {});
        return std::vector<ErrorCode>(keys.size(), health);
    }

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

std::vector<ErrorCode> MetaStorageBackendManager::GetLocationMapsForMaintenance(
    RequestContext *request_context, const KeyVector &keys, CacheLocationMapVector &out_locations) noexcept {
    if (const auto health = GetHealth(); health != EC_OK) {
        out_locations.assign(keys.size(), {});
        return std::vector<ErrorCode>(keys.size(), health);
    }

    return ReadForMaintenance(
        keys,
        cache_backend_.get(),
        persistent_backend_.get(),
        recover_state_.load(std::memory_order_acquire) == RecoverState::kRunning,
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
    if (const auto health = GetHealth(); health != EC_OK) {
        out_properties.assign(keys.size(), {});
        return std::vector<ErrorCode>(keys.size(), health);
    }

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
    if (const auto health = GetHealth(); health != EC_OK) {
        out_is_exist_vec.assign(keys.size(), false);
        return std::vector<ErrorCode>(keys.size(), health);
    }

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
    if (const auto health = GetHealth(); health != EC_OK) {
        out_keys.clear();
        out_next_cursor = cursor;
        return health;
    }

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
    if (const auto health = GetHealth(); health != EC_OK) {
        out_keys.clear();
        out_next_cursor = cursor;
        return health;
    }

    return persistent_backend_->ListKeys(request_context, cursor, limit, out_next_cursor, out_keys);
}

ErrorCode MetaStorageBackendManager::ScanLocationsForMaintenance(RequestContext *request_context,
                                                                 const std::string &cursor,
                                                                 const int64_t limit,
                                                                 MaintenanceScanBatch &out) noexcept {
    if (const auto health = GetHealth(); health != EC_OK) {
        out = {};
        return health;
    }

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

ErrorCode MetaStorageBackendManager::RandomSample(RequestContext *request_context,
                                                  const int64_t count,
                                                  KeyTypeVec &out_keys) noexcept {
    if (const auto health = GetHealth(); health != EC_OK) {
        out_keys.clear();
        return health;
    }

    if (cache_backend_ && recover_state_.load(std::memory_order_acquire) == RecoverState::kRunning) {
        return cache_backend_->RandomSample(request_context, count, out_keys);
    }
    return persistent_backend_->RandomSample(request_context, count, out_keys);
}

ErrorCode MetaStorageBackendManager::SampleReclaimKeys(RequestContext *request_context,
                                                       const int64_t count,
                                                       KeyTypeVec &out_keys) noexcept {
    if (const auto health = GetHealth(); health != EC_OK) {
        out_keys.clear();
        return health;
    }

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

bool MetaStorageBackendManager::PreferSingleTaskReclaimSampling() const noexcept {
    auto *source = persistent_backend_.get();
    if (cache_backend_) {
        if (recover_state_.load(std::memory_order_acquire) != RecoverState::kRunning) {
            return false;
        }
        source = cache_backend_.get();
    }
    return source && source->GetStorageType() == META_LOCAL_BACKEND_TYPE_STR;
}

size_t MetaStorageBackendManager::TouchKeysForMaintenance(const KeyTypeVec &keys) noexcept {
    if (const auto health = GetHealth(); health != EC_OK) {
        return 0;
    }

    if (keys.empty() || !PreferSingleTaskReclaimSampling()) {
        return 0;
    }
    auto *source = cache_backend_ ? cache_backend_.get() : persistent_backend_.get();
    return source->TouchKeysForMaintenance(keys);
}

ErrorCode MetaStorageBackendManager::SampleReclaimCandidates(RequestContext *request_context,
                                                             const int64_t count,
                                                             ReclaimCandidateVector &out_candidates,
                                                             bool require_read_success) noexcept {
    if (const auto health = GetHealth(); health != EC_OK) {
        out_candidates.clear();
        return health;
    }

    out_candidates.clear();
    if (count <= 0) {
        return EC_OK;
    }
    if (!cache_backend_) {
        return persistent_backend_->SampleReclaimCandidates(
            request_context, count, out_candidates, require_read_success);
    }

    if (recover_state_.load(std::memory_order_acquire) == RecoverState::kRunning) {
        return cache_backend_->SampleReclaimCandidates(request_context, count, out_candidates, require_read_success);
    }

    // The persistent layer is the only complete key source while recovery is
    // still backfilling the hot cache. Its timestamps can be stale, however,
    // so overlay every cache hit with the current in-memory timestamp using a
    // no-touch exact-key lookup. Cache misses retain the persistent timestamp.
    ErrorCode ec =
        persistent_backend_->SampleReclaimCandidates(request_context, count, out_candidates, require_read_success);
    if (ec != EC_OK) {
        out_candidates.clear();
        return ec;
    }
    if (out_candidates.empty()) {
        return EC_OK;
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
    if (const auto health = StorageHealth(); health != EC_OK) {
        return health;
    }
    return persistent_backend_->PutMetaData(field_maps);
}

ErrorCode MetaStorageBackendManager::GetMetaData(FieldMap &field_maps) noexcept {
    if (const auto health = StorageHealth(); health != EC_OK) {
        field_maps.clear();
        return health;
    }
    return persistent_backend_->GetMetaData(field_maps);
}

ErrorCode MetaStorageBackendManager::DeleteMetaData() noexcept {
    if (const auto health = StorageHealth(); health != EC_OK) {
        return health;
    }
    return persistent_backend_->DeleteMetaData();
}

bool MetaStorageBackendManager::Sync(const KeyVector &keys) noexcept {
    if (StorageHealth() != EC_OK) {
        return false;
    }
    if (!persistent_backend_) {
        return true;
    }
    return persistent_backend_->Sync(keys);
}

bool MetaStorageBackendManager::SyncAll() noexcept {
    if (StorageHealth() != EC_OK) {
        return false;
    }
    if (!persistent_backend_) {
        return true;
    }
    return persistent_backend_->SyncAll();
}

MetaStorageBackend::AsyncWriteStats MetaStorageBackendManager::GetAsyncWriteStats() noexcept {
    if (!persistent_backend_) {
        return {};
    }
    return persistent_backend_->GetAsyncWriteStats();
}

size_t MetaStorageBackendManager::GetMemUsage() const noexcept {
    size_t usage = 0;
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
