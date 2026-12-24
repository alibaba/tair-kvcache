#include "data_storage_manager.h"

#include <memory>
#include <string>
#include <utility>

#include "kv_cache_manager/common/logger.h"
#include "kv_cache_manager/data_storage/dummy_backend.h"
#include "kv_cache_manager/data_storage/event_report_backend.h"
#include "kv_cache_manager/data_storage/hf3fs_backend.h"
#ifdef ENABLE_MOONCAKE
#include "kv_cache_manager/data_storage/mooncake_backend.h"
#endif
#include "kv_cache_manager/data_storage/nfs_backend.h"
#include "kv_cache_manager/data_storage/storage_config.h"
#include "kv_cache_manager/metrics/metrics_collector.h"
#include "kv_cache_manager/metrics/metrics_registry.h"
#include "stub_source/kv_cache_manager/data_storage/tair_mempool_backend.h"
#ifdef ENABLE_VCNS
#include "stub_source/kv_cache_manager/data_storage/vcns_hf3fs_backend.h"
#endif

namespace kv_cache_manager {

DataStorageManager::DataStorageManager(std::shared_ptr<MetricsRegistry> metrics_registry)
    : metrics_registry_(std::move(metrics_registry)) {}

std::map<std::string, StorageCapacitySnapshot>
DataStorageManager::GetCapacitySnapshots(const std::set<std::string> &names) const {
    std::shared_lock<std::shared_mutex> lock(rw_lock_);
    std::map<std::string, StorageCapacitySnapshot> snapshots;
    for (const auto &name : names) {
        const auto storage = storage_map_.find(name);
        if (storage == storage_map_.end()) {
            continue;
        }
        const auto &backend = storage->second;
        auto snapshot = backend->GetStorageCapacity();
        if (snapshot.refresh_code == EC_OK && snapshot.capacity < 0) {
            snapshot.refresh_code = EC_ERROR;
        }
        snapshot.type = backend->GetType();
        snapshots.emplace(name, std::move(snapshot));
    }
    return snapshots;
}

std::vector<std::string> DataStorageManager::GetAllStorageNames() const {
    std::shared_lock<std::shared_mutex> lock(rw_lock_);
    std::vector<std::string> all;
    std::for_each(storage_map_.begin(), storage_map_.end(), [&all](auto const &pair) {
        if (pair.second) {
            all.emplace_back(pair.first);
        }
    });
    return all;
}

std::vector<std::shared_ptr<DataStorageBackend>> DataStorageManager::GetAvailableStorages() {
    // 改到后台更新
    std::shared_lock<std::shared_mutex> lock(rw_lock_);
    std::vector<std::shared_ptr<DataStorageBackend>> availableStorages;
    std::for_each(storage_map_.begin(), storage_map_.end(), [&availableStorages](auto const &pair) {
        if (pair.second && pair.second->Available()) {
            availableStorages.emplace_back(pair.second);
        }
    });
    return availableStorages;
}

std::vector<StorageConfig> DataStorageManager::ListStorageConfig() {
    std::shared_lock<std::shared_mutex> lock(rw_lock_);
    std::vector<StorageConfig> result;
    std::for_each(storage_map_.begin(), storage_map_.end(), [&result](auto const &pair) {
        // TODO: check available
        result.push_back(pair.second->GetStorageConfig());
    });
    return result;
}

std::shared_ptr<DataStorageBackend> DataStorageManager::GetDataStorageBackend(const std::string &name) {
    std::shared_lock<std::shared_mutex> lock(rw_lock_);
    auto it = storage_map_.find(name);
    if (it != storage_map_.end()) {
        return it->second;
    }
    KVCM_LOG_WARN("GetDataStorageBackend failed, name: %s not exist", name.c_str());
    return nullptr;
}

bool DataStorageManager::ShouldSkipConfirmedMissingDelete(const std::string &name) {
    const auto backend = GetDataStorageBackend(name);
    return !backend || backend->ShouldSkipConfirmedMissingBackendDelete();
}

ErrorCode DataStorageManager::EnableStorage(const std::string &name) {
    std::unique_lock<std::shared_mutex> lock(rw_lock_);
    auto iter = storage_map_.find(name);
    if (iter == storage_map_.end()) {
        KVCM_LOG_WARN("EnableStorage failed, name: %s not exist", name.c_str());
        return EC_NOENT;
    }
    iter->second->SetAvailable(true);
    KVCM_LOG_INFO("storage [%s] is enabled", name.c_str());
    return EC_OK;
}

ErrorCode DataStorageManager::DisableStorage(const std::string &name) {
    std::unique_lock<std::shared_mutex> lock(rw_lock_);
    auto iter = storage_map_.find(name);
    if (iter == storage_map_.end()) {
        KVCM_LOG_WARN("DisableStorage failed, name: %s not exist", name.c_str());
        return EC_NOENT;
    }
    iter->second->SetAvailable(false);
    KVCM_LOG_INFO("storage [%s] is disabled", name.c_str());
    return EC_OK;
}

ErrorCode DataStorageManager::RegisterStorage(RequestContext *request_context,
                                              const std::string &name,
                                              const StorageConfig &storage_config,
                                              RetiredStorages *retired) {
    SPAN_TRACER(request_context);
    // Declared before every lock below: a backend that fails to open is destroyed
    // here, and its destructor can block forever in third-party teardown.
    RetiredStorages local_retired;
    RetiredStorages &sink = retired != nullptr ? *retired : local_retired;
    // Reserve before taking ownership of anything. A throw here leaves nothing to
    // destroy, and the hand-off below then cannot allocate while a lock is held.
    sink.reserve(sink.size() + 1);
    std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);
    const std::string &trace_id = request_context->trace_id();
    {
        std::shared_lock<std::shared_mutex> lock(rw_lock_);
        if (storage_map_.find(name) != storage_map_.end()) {
            KVCM_LOG_WARN("RegisterStorage failed, name: %s already exist", name.c_str());
            return EC_EXIST;
        }
    }
    // DoOpen initializes third-party SDKs, starts thread pools and performs network
    // I/O, and on failure destroys those objects again. None of it may run under
    // rw_lock_, which every business reader takes shared. The backend sits in the sink
    // from creation onward, so a throwing Open leaves it there too.
    sink.push_back(CreateStorageBackend(storage_config.type()));
    if (sink.back() == nullptr) {
        sink.pop_back();
        KVCM_LOG_WARN("RegisterStorage failed, name: %s, type: %d, create storage backend failed",
                      name.c_str(),
                      static_cast<uint8_t>(storage_config.type()));
        return EC_ERROR;
    }
    const auto ec = sink.back()->Open(storage_config, trace_id);
    if (ec != EC_OK) {
        KVCM_LOG_WARN("RegisterStorage failed, name: %s, type: %d, open storage backend failed with error code: %d",
                      name.c_str(),
                      static_cast<uint8_t>(storage_config.type()),
                      ec);
        return ec;
    }
    {
        std::unique_lock<std::shared_mutex> lock(rw_lock_);
        // lifecycle_mutex_ excludes every other Register/UnRegister/DoCleanup, so the
        // slot checked above is still free.
        storage_map_[name] = std::move(sink.back());
    }
    sink.pop_back();
    KVCM_LOG_INFO("RegisterStorage success, name: %s", name.c_str());
    return EC_OK;
}

ErrorCode DataStorageManager::UnRegisterStorage(const std::string &name, RetiredStorages *retired) {
    // Declared before every lock below: the last reference must be released with no
    // lock held, and it must outlive Close so that an async-copy completion lease
    // dropped on the backend's own coordinator thread is never the last owner.
    RetiredStorages local_retired;
    RetiredStorages &sink = retired != nullptr ? *retired : local_retired;
    std::shared_ptr<DataStorageBackend> retiring;
    std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);
    {
        // Every dispatch path holds rw_lock_ shared across its backend call, so this
        // acquisition drains in-flight work and the erase blocks new work. That is
        // what makes Close safe against the thread pools it stops.
        std::unique_lock<std::shared_mutex> lock(rw_lock_);
        auto iter = storage_map_.find(name);
        if (iter == storage_map_.end()) {
            KVCM_LOG_WARN("UnRegisterStorage failed, name: %s not exist", name.c_str());
            return EC_NOENT;
        }
        // Reserve before detaching the reference. A throw here leaves the map intact
        // and nothing owned, so the hand-off below cannot allocate under any lock.
        sink.reserve(sink.size() + 1);
        retiring = iter->second;
        const auto ec = retiring->Close();
        if (ec != EC_OK) {
            KVCM_LOG_WARN(
                "UnRegisterStorage failed, name: %s, type: %d, close storage backend failed with error code: %d",
                name.c_str(),
                static_cast<uint8_t>(retiring->GetType()),
                ec);
            return ec;
        }
        if (metrics_registry_) {
            metrics_registry_->RemoveByTagFilter({{"unique_name", name}});
        }
        storage_map_.erase(iter);
    }
    sink.push_back(std::move(retiring));
    return EC_OK;
}

ErrorCode DataStorageManager::DoCleanup(RetiredStorages *retired) {
    // Declared before every lock below: clearing the map used to destroy every
    // backend under rw_lock_, serializing N third-party teardowns in one hold.
    RetiredStorages local_retired;
    RetiredStorages &sink = retired != nullptr ? *retired : local_retired;
    decltype(storage_map_) retiring;
    std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);
    KVCM_LOG_INFO("data storage manager start cleanup");
    ErrorCode result = EC_OK;

    {
        std::unique_lock<std::shared_mutex> lock(rw_lock_);
        // Reserve before the swap. A throw here leaves the map intact and the retiring
        // container empty, so no backend is destroyed while an outer lock is held.
        sink.reserve(sink.size() + storage_map_.size());
        retiring.swap(storage_map_);
        // clean all storage in DataStorageManager
        for (const auto &pair : retiring) {
            auto ec = pair.second->Close();
            if (ec != EC_OK) {
                KVCM_LOG_WARN("close storage backend name: %s, type: %d, failed with error code: %d",
                              pair.first.c_str(),
                              static_cast<uint8_t>(pair.second->GetType()),
                              ec);
                result = ec;
            }
            // The backend is unloaded even if Close failed. Detach all of its
            // metric handles before permitting any new publication or registration.
            if (metrics_registry_) {
                metrics_registry_->RemoveByTagFilter({{"unique_name", pair.first}});
            }
        }
    }
    for (auto &pair : retiring) {
        sink.push_back(std::move(pair.second));
    }

    KVCM_LOG_INFO("data storage manager cleanup completed");
    return result;
}

bool DataStorageManager::PublishMetricsIfCurrent(const std::string &name,
                                                 const std::shared_ptr<DataStorageBackend> &backend,
                                                 const std::function<void()> &publish) const {
    std::shared_lock<std::shared_mutex> lock(rw_lock_);
    const auto it = storage_map_.find(name);
    if (!backend || it == storage_map_.end() || it->second != backend) {
        return false;
    }
    publish();
    return true;
}

std::shared_ptr<DataStorageBackend> DataStorageManager::CreateStorageBackend(const DataStorageType &type) {
    switch (type) {
    case DataStorageType::DATA_STORAGE_TYPE_HF3FS:
        return std::make_shared<Hf3fsBackend>(metrics_registry_);
#ifdef ENABLE_VCNS
    case DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS:
        return std::make_shared<VcnsHf3fsBackend>(metrics_registry_);
#endif
#ifdef ENABLE_MOONCAKE
    case DataStorageType::DATA_STORAGE_TYPE_MOONCAKE:
        return std::make_shared<MooncakeBackend>(metrics_registry_);
#endif
    case DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL:
    case DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD:
        return std::make_shared<TairMempoolBackend>(metrics_registry_);
    case DataStorageType::DATA_STORAGE_TYPE_NFS:
        return std::make_shared<NfsBackend>(metrics_registry_);
    case DataStorageType::DATA_STORAGE_TYPE_DUMMY:
        return std::make_shared<DummyBackend>(metrics_registry_);
    case DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5:
    case DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2:
        return std::make_shared<EventReportBackend>(metrics_registry_);
    default:
        return nullptr;
    }
}

std::vector<std::pair<ErrorCode, DataStorageUri>> DataStorageManager::Create(RequestContext *request_context,
                                                                             const std::string &unique_name,
                                                                             const std::vector<std::string> &keys,
                                                                             size_t size_per_key,
                                                                             std::function<void()> cb) {
    SPAN_TRACER(request_context);
    std::shared_lock<std::shared_mutex> lock(rw_lock_);
    const std::string &trace_id = request_context->trace_id();
    auto iter = storage_map_.find(unique_name);
    if (iter == storage_map_.end()) {
        KVCM_LOG_WARN("Storage name: %s not exist", unique_name.c_str());
        return {};
    }
    auto storage_backend = iter->second;
    // DisableStorage and this check are serialized by rw_lock_. Keep the lock through Create so a
    // target cannot become disabled between admission and backend allocation.
    if (storage_backend == nullptr || !storage_backend->Writable()) {
        KVCM_LOG_WARN("Storage name: %s is not writable, reject create", unique_name.c_str());
        return std::vector<std::pair<ErrorCode, DataStorageUri>>(keys.size(), {EC_NOENT, DataStorageUri{}});
    }
    const auto dsmc = storage_backend->GetMetricsCollector();
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(dsmc, DataStorageCreate);
    std::vector<std::pair<ErrorCode, DataStorageUri>> create_result =
        storage_backend->Create(keys, size_per_key, trace_id, cb);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(dsmc, DataStorageCreate);
    KVCM_METRICS_COLLECTOR_SET_METRICS(dsmc, data_storage, create_keys_qps, keys.size());
    if (request_context) {
        request_context->GetMetricsCollectorsVehicle().AddMetricsCollector(dsmc);
    }
    std::for_each(create_result.begin(), create_result.end(), [&unique_name](auto &pair) {
        if (pair.first == EC_OK) {
            pair.second.SetHostName(unique_name);
        }
    });
    return create_result;
}

DataStorageBatchCreateResult DataStorageManager::CreateBatch(RequestContext *request_context,
                                                             const std::string &unique_name,
                                                             const std::vector<DataStorageCreateRequest> &requests,
                                                             std::function<void()> cb) {
    SPAN_TRACER(request_context);
    size_t key_count = 0;
    for (const auto &request : requests) {
        key_count += request.keys.size();
    }
    DataStorageBatchCreateResult results(requests.size());
    if (key_count != 0) {
        // Hold the existing storage lock until all backend workers complete.
        std::shared_lock<std::shared_mutex> lock(rw_lock_);
        auto iter = storage_map_.find(unique_name);
        if (iter == storage_map_.end() || iter->second == nullptr || !iter->second->Writable()) {
            KVCM_LOG_WARN("Storage name: %s is not writable, reject create batch", unique_name.c_str());
            for (size_t i = 0; i < requests.size(); ++i) {
                results[i].assign(requests[i].keys.size(), {EC_NOENT, DataStorageUri{}});
            }
        } else {
            const auto &storage_backend = iter->second;
            const auto dsmc = storage_backend->GetMetricsCollector();
            KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(dsmc, DataStorageCreate);
            results = storage_backend->CreateBatch(requests, request_context->trace_id(), nullptr);
            KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(dsmc, DataStorageCreate);
            KVCM_METRICS_COLLECTOR_SET_METRICS(dsmc, data_storage, create_keys_qps, key_count);
            if (request_context) {
                request_context->GetMetricsCollectorsVehicle().AddMetricsCollector(dsmc);
            }
            for (auto &result : results) {
                for (auto &[ec, uri] : result) {
                    if (ec == EC_OK) {
                        uri.SetHostName(unique_name);
                    }
                }
            }
        }
    }
    // Callbacks may reenter the manager and acquire its exclusive lock.
    if (cb) {
        cb();
    }
    return results;
}

std::vector<ErrorCode> DataStorageManager::Delete(RequestContext *request_context,
                                                  const std::string &unique_name,
                                                  const std::vector<DataStorageUri> &storage_uris,
                                                  std::function<void()> cb) {
    SPAN_TRACER(request_context);
    if (storage_uris.empty()) {
        return {};
    }
    std::shared_lock<std::shared_mutex> lock(rw_lock_);
    const std::string &trace_id = request_context->trace_id();
    auto iter = storage_map_.find(unique_name);
    if (iter == storage_map_.end()) {
        KVCM_LOG_WARN("Storage name: %s not exist", unique_name.c_str());
        return {};
    }
    auto storage_backend = iter->second;
    return storage_backend->Delete(storage_uris, trace_id, cb);
}

std::vector<ErrorCode> DataStorageManager::Copy(RequestContext *request_context,
                                                const std::string &unique_name,
                                                const std::vector<DataStorageUri> &src_uris,
                                                const std::vector<DataStorageUri> &dst_uris) {
    SPAN_TRACER(request_context);
    if (src_uris.size() != dst_uris.size()) {
        KVCM_LOG_WARN("Copy src/dst size mismatch, storage: %s, src: %zu, dst: %zu",
                      unique_name.c_str(),
                      src_uris.size(),
                      dst_uris.size());
        return std::vector<ErrorCode>(src_uris.size(), ErrorCode::EC_BADARGS);
    }
    if (src_uris.empty()) {
        return {};
    }
    std::shared_lock<std::shared_mutex> lock(rw_lock_);
    const std::string &trace_id = request_context->trace_id();
    auto iter = storage_map_.find(unique_name);
    if (iter == storage_map_.end()) {
        KVCM_LOG_WARN("Storage name: %s not exist", unique_name.c_str());
        return std::vector<ErrorCode>(src_uris.size(), ErrorCode::EC_NOENT);
    }
    auto storage_backend = iter->second;
    return storage_backend->Copy(src_uris, dst_uris, trace_id);
}

bool DataStorageManager::SupportsAsyncCopy(const std::string &unique_name) const {
    std::shared_ptr<DataStorageBackend> storage_backend;
    {
        std::shared_lock<std::shared_mutex> lock(rw_lock_);
        const auto iter = storage_map_.find(unique_name);
        if (iter == storage_map_.end()) {
            return false;
        }
        storage_backend = iter->second;
    }
    return storage_backend != nullptr && storage_backend->SupportsAsyncCopy();
}

AsyncCopySubmitResult DataStorageManager::CopyAsync(RequestContext *request_context,
                                                    const std::string &unique_name,
                                                    const std::vector<DataStorageUri> &src_uris,
                                                    const std::vector<DataStorageUri> &dst_uris,
                                                    const std::string &operation_id,
                                                    const AsyncCopyOptions &options,
                                                    AsyncCopyCompletion completion) {
    SPAN_TRACER(request_context);
    AsyncCopySubmitResult rejected;
    rejected.operation_id = operation_id;
    if (src_uris.size() != dst_uris.size() || src_uris.empty() || !completion) {
        rejected.status = EC_BADARGS;
        rejected.detail = "invalid asynchronous copy input";
        return rejected;
    }

    // CopyAsync only hands work to the local coordinator. Keep this short
    // handoff serialized with Close, without retaining the lock in completion.
    std::shared_lock<std::shared_mutex> lock(rw_lock_);
    std::shared_ptr<DataStorageBackend> storage_backend;
    {
        const auto iter = storage_map_.find(unique_name);
        if (iter == storage_map_.end() || !iter->second) {
            rejected.status = EC_NOENT;
            rejected.detail = "storage does not exist";
            return rejected;
        }
        storage_backend = iter->second;
        if (!storage_backend->Available()) {
            rejected.status = EC_NOENT;
            rejected.detail = "storage is unavailable";
            return rejected;
        }
    }

    if (!storage_backend->SupportsAsyncCopy()) {
        rejected.status = EC_UNIMPLEMENTED;
        rejected.detail = "storage backend does not support asynchronous copy";
        return rejected;
    }
    const std::string trace_id = request_context ? request_context->trace_id() : std::string();
    // Keep the backend alive until the exactly-once completion callback.  The
    // local shared_ptr above only protects the submit call itself; without the
    // capture an unregister could destroy the coordinator while PACE is still
    // executing the operation.
    auto completion_with_backend_lease = [storage_backend, completion = std::move(completion)](
                                             AsyncCopyBatchResult result) mutable { completion(std::move(result)); };
    return storage_backend->CopyAsync(
        src_uris, dst_uris, operation_id, trace_id, options, std::move(completion_with_backend_lease));
}

ErrorCode DataStorageManager::RequestCancelAsyncCopy(const std::string &unique_name, const std::string &operation_id) {
    if (operation_id.empty()) {
        return EC_BADARGS;
    }
    std::shared_lock<std::shared_mutex> lock(rw_lock_);
    std::shared_ptr<DataStorageBackend> storage_backend;
    {
        const auto iter = storage_map_.find(unique_name);
        if (iter == storage_map_.end() || !iter->second) {
            return EC_NOENT;
        }
        storage_backend = iter->second;
    }
    return storage_backend->RequestCancelAsyncCopy(operation_id);
}

std::vector<bool> DataStorageManager::Exist(const std::string &unique_name,
                                            const std::vector<DataStorageUri> &storage_uris) {
    std::shared_lock<std::shared_mutex> lock(rw_lock_);
    const decltype(storage_map_)::const_iterator iter = storage_map_.find(unique_name);
    if (iter == storage_map_.end()) {
        KVCM_LOG_WARN("Storage name: %s not exist", unique_name.c_str());
        return {};
    }
    return iter->second->Exist(storage_uris);
}

std::vector<bool> DataStorageManager::MightExist(std::string_view unique_name,
                                                 const std::vector<std::string_view> &storage_uris) {
    std::shared_lock<std::shared_mutex> lock(rw_lock_);
    const decltype(storage_map_)::const_iterator iter = storage_map_.find(unique_name);
    if (iter == storage_map_.end()) {
        KVCM_LOG_WARN("Storage name: %s not exist", std::string(unique_name).c_str());
        return {};
    }
    return iter->second->MightExist(storage_uris);
}

bool DataStorageManager::SupportsMightExistSpecs(std::string_view unique_name) const {
    std::shared_lock<std::shared_mutex> lock(rw_lock_);
    const decltype(storage_map_)::const_iterator iter = storage_map_.find(unique_name);
    return iter != storage_map_.end() && iter->second && iter->second->SupportsMightExistSpecs();
}

std::vector<bool> DataStorageManager::MightExistSpecs(std::string_view unique_name,
                                                      const std::vector<const LocationSpecStorage *> &storages) {
    std::shared_lock<std::shared_mutex> lock(rw_lock_);
    const decltype(storage_map_)::const_iterator iter = storage_map_.find(unique_name);
    if (iter == storage_map_.end()) {
        KVCM_LOG_WARN("Storage name: %s not exist", std::string(unique_name).c_str());
        return {};
    }
    return iter->second->MightExistSpecs(storages);
}

bool DataStorageManager::HasDrainingNodes(std::string_view unique_name) {
    std::shared_lock<std::shared_mutex> lock(rw_lock_);
    const decltype(storage_map_)::const_iterator iter = storage_map_.find(unique_name);
    if (iter == storage_map_.end()) {
        return false;
    }
    return iter->second->HasDrainingNodes();
}

std::vector<int64_t> DataStorageManager::GetDrainingDeadlineMs(std::string_view unique_name,
                                                               const std::vector<std::string_view> &storage_uris) {
    std::shared_lock<std::shared_mutex> lock(rw_lock_);
    const decltype(storage_map_)::const_iterator iter = storage_map_.find(unique_name);
    if (iter == storage_map_.end()) {
        return {};
    }
    return iter->second->GetDrainingDeadlineMs(storage_uris);
}

bool DataStorageManager::SupportsGetDrainingDeadlineMsSpecs(std::string_view unique_name) const {
    std::shared_lock<std::shared_mutex> lock(rw_lock_);
    const decltype(storage_map_)::const_iterator iter = storage_map_.find(unique_name);
    return iter != storage_map_.end() && iter->second && iter->second->SupportsGetDrainingDeadlineMsSpecs();
}

std::vector<int64_t>
DataStorageManager::GetDrainingDeadlineMsSpecs(std::string_view unique_name,
                                               const std::vector<const LocationSpecStorage *> &storages) {
    std::shared_lock<std::shared_mutex> lock(rw_lock_);
    const decltype(storage_map_)::const_iterator iter = storage_map_.find(unique_name);
    if (iter == storage_map_.end()) {
        // 与 GetDrainingDeadlineMs 一致：未注册是常态，不打日志。空结果表示判定不了，
        // 调用方按长度不符回退。本层不依赖 meta 层，取不到 SpecCount()，无法按 spec 数补 0。
        return {};
    }
    return iter->second->GetDrainingDeadlineMsSpecs(storages);
}

std::vector<ErrorCode> DataStorageManager::Lock(const std::string &unique_name,
                                                const std::vector<DataStorageUri> &storage_uris) {
    std::shared_lock<std::shared_mutex> lock(rw_lock_);
    auto iter = storage_map_.find(unique_name);
    if (iter == storage_map_.end()) {
        KVCM_LOG_WARN("Storage name: %s not exist", unique_name.c_str());
        return {};
    }
    auto storage_backend = iter->second;
    return storage_backend->Lock(storage_uris);
}

std::vector<ErrorCode> DataStorageManager::UnLock(const std::string &unique_name,
                                                  const std::vector<DataStorageUri> &storage_uris) {
    std::shared_lock<std::shared_mutex> lock(rw_lock_);
    auto iter = storage_map_.find(unique_name);
    if (iter == storage_map_.end()) {
        KVCM_LOG_WARN("Storage name: %s not exist", unique_name.c_str());
        return {};
    }
    auto storage_backend = iter->second;
    return storage_backend->UnLock(storage_uris);
}

void DataStorageManager::RecordWriteBytes(const std::string &unique_name, std::uint64_t bytes) {
    if (bytes == 0) {
        return;
    }
    std::shared_lock<std::shared_mutex> lock(rw_lock_);
    auto iter = storage_map_.find(unique_name); // iter->second 指向 DataStorageBackend 对象
    if (iter == storage_map_.end() || iter->second == nullptr) {
        KVCM_LOG_WARN("RecordWriteBytes: storage [%s] not found, drop %llu bytes",
                      unique_name.c_str(),
                      static_cast<unsigned long long>(bytes));
        return;
    }
    const auto collector = iter->second->GetMetricsCollector(); // 指向 DataStorageMetricsCollector 对象
    if (collector == nullptr) {
        return;
    }
    collector->AddWriteBytes(bytes);
}

} // namespace kv_cache_manager
