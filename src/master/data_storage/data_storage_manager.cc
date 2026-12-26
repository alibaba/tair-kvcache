#include "data_storage_manager.h"

#include <chrono>
#include <exception>
#include <memory>
#include <string>
#include <utility>

#include "src/master/common/logger.h"
#include "src/master/data_storage/backend_factory.h"
#include "src/master/data_storage/dummy_backend.h"
#include "src/master/data_storage/event_report_backend.h"
#include "src/master/data_storage/hf3fs_backend.h"
#ifdef ENABLE_MOONCAKE
#include "src/master/data_storage/mooncake_backend.h"
#endif
#include "src/master/data_storage/nfs_backend.h"
#include "src/master/data_storage/storage_config.h"
#include "src/master/metrics/metrics_collector.h"
#include "src/master/metrics/metrics_registry.h"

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
    for (const auto &[name, config] : pending_) {
        all.push_back(name);
    }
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
        result.push_back(pair.second->GetStorageConfig());
        result.back().set_is_available(pair.second->Enabled());
    });
    for (const auto &[name, entry] : pending_) {
        result.push_back(entry.config);
        result.back().set_is_available(false);
    }
    return result;
}

std::optional<StorageConfig> DataStorageManager::GetStorageConfig(const std::string &name) const {
    std::shared_lock lock(rw_lock_);
    if (auto it = pending_.find(name); it != pending_.end()) {
        return it->second.config;
    }
    auto it = storage_map_.find(name);
    if (it == storage_map_.end()) {
        return std::nullopt;
    }
    auto config = it->second->GetStorageConfig();
    config.set_is_available(it->second->Enabled());
    return config;
}

std::shared_ptr<DataStorageBackend> DataStorageManager::GetDataStorageBackend(const std::string &name) {
    std::shared_lock<std::shared_mutex> lock(rw_lock_);
    auto it = storage_map_.find(name);
    if (it != storage_map_.end()) {
        return it->second;
    }
    // Missing and still opening are both expected during selection and recovery.
    return nullptr;
}

bool DataStorageManager::ShouldSkipConfirmedMissingDelete(const std::string &name) {
    std::shared_lock lock(rw_lock_);
    auto it = storage_map_.find(name);
    return it == storage_map_.end() ? !pending_.count(name) : it->second->ShouldSkipConfirmedMissingBackendDelete();
}

ErrorCode DataStorageManager::SetEnabled(const std::string &name, bool enabled) {
    std::unique_lock lock(rw_lock_);
    if (auto it = pending_.find(name); it != pending_.end()) {
        it->second.config.set_is_available(enabled);
        return EC_OK;
    }
    auto it = storage_map_.find(name);
    if (it == storage_map_.end()) {
        KVCM_LOG_WARN("%sStorage failed, name: %s not exist", enabled ? "Enable" : "Disable", name.c_str());
        return EC_NOENT;
    }
    it->second->SetEnabled(enabled);
    KVCM_LOG_INFO("storage [%s] is %s", name.c_str(), enabled ? "enabled" : "disabled");
    return EC_OK;
}

ErrorCode DataStorageManager::EnableStorage(const std::string &name) { return SetEnabled(name, true); }

ErrorCode DataStorageManager::DisableStorage(const std::string &name) { return SetEnabled(name, false); }

ErrorCode DataStorageManager::RegisterStorage(RequestContext *request_context,
                                              const std::string &name,
                                              const StorageConfig &storage_config) {
    SPAN_TRACER(request_context);
    std::unique_lock<std::shared_mutex> lock(rw_lock_);
    if (storage_map_.count(name) || pending_.count(name)) {
        KVCM_LOG_WARN("RegisterStorage failed, name: %s already exist", name.c_str());
        return EC_EXIST;
    }
    PreparedStorage prepared;
    auto ec = PrepareStorage(request_context, storage_config, prepared);
    if (ec != EC_OK) {
        return ec;
    }
    if (!storage_config.is_available()) {
        prepared.backend->SetEnabled(false);
    }
    storage_map_[name] = std::move(prepared.backend);
    KVCM_LOG_INFO("RegisterStorage success, name: %s", name.c_str());
    return EC_OK;
}

DataStorageManager::PreparedStorage::~PreparedStorage() {
    if (backend && backend->Close() != EC_OK) {
        KVCM_LOG_WARN("Failed to close storage backend");
    }
}

// Keep the pool across elections. Only an already running Open can outlive
// its entry, and it owns neither the manager nor a request context.
std::shared_ptr<DataStorageManager::Opening> DataStorageManager::StartOpen(const StorageConfig &config,
                                                                           const std::string &trace) {
    auto backend = CreateStorageBackend(config.type());
    if (!backend) {
        KVCM_INTERVAL_LOG_WARN(12,
                               "Cannot create storage=[%s] type=%d trace=[%s]",
                               config.global_unique_name().c_str(),
                               static_cast<int>(config.type()),
                               trace.c_str());
        return {};
    }
    auto attempt = std::make_shared<Opening>();
    auto result = open_pool_.Submit([weak = std::weak_ptr(attempt), backend, config, trace] {
        auto active = weak.lock();
        if (!active) {
            return EC_ERROR;
        }
        ErrorCode ec = EC_ERROR;
        try {
            ec = backend->Open(config, trace);
        } catch (const std::exception &e) {
            KVCM_INTERVAL_LOG_ERROR(
                12, "Storage Open exception name=[%s] error=%s", config.global_unique_name().c_str(), e.what());
        } catch (...) {
            KVCM_INTERVAL_LOG_ERROR(12, "Storage Open exception name=[%s]", config.global_unique_name().c_str());
        }
        if (ec == EC_OK || backend->IsOpen()) {
            active->candidate.backend = backend;
        }
        return ec;
    });
    if (!result) {
        KVCM_INTERVAL_LOG_WARN(12,
                               "Storage Open submission rejected name=[%s] trace=[%s]",
                               config.global_unique_name().c_str(),
                               trace.c_str());
        return {};
    }
    attempt->result = std::move(*result);
    return attempt;
}

ErrorCode
DataStorageManager::PrepareStorage(RequestContext *ctx, const StorageConfig &config, PreparedStorage &prepared) {
    auto open = StartOpen(config, ctx->trace_id());
    if (!open) {
        return EC_ERROR;
    }
    if (open->result.wait_for(std::chrono::seconds(3)) != std::future_status::ready) {
        KVCM_LOG_WARN("Storage Open timed out name=[%s] timeout_ms=3000", config.global_unique_name().c_str());
        return EC_TIMEOUT;
    }
    auto ec = open->result.get();
    if (ec == EC_OK) {
        prepared.backend = std::move(open->candidate.backend);
    } else {
        KVCM_LOG_WARN("Storage Open failed name=[%s] type=%d ec=%d",
                      config.global_unique_name().c_str(),
                      static_cast<int>(config.type()),
                      ec);
    }
    return ec;
}

void DataStorageManager::InstallStorage(PreparedStorage &&prepared) {
    const auto &config = prepared.backend->GetStorageConfig();
    if (!config.is_available()) {
        prepared.backend->SetEnabled(false);
    }
    std::unique_lock lock(rw_lock_);
    pending_.erase(config.global_unique_name());
    storage_map_[config.global_unique_name()].swap(prepared.backend);
}

void DataStorageManager::RestoreStorages(const std::vector<StorageConfig> &configs) {
    std::unique_lock lock(rw_lock_);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(250);
    for (const auto &config : configs) {
        pending_[config.global_unique_name()] = {config, StartOpen(config, "registry_restore")};
    }
    RetryPending(deadline);
    if (!pending_.empty()) {
        retry_loop_ = LoopThread::CreateWhile(
            [this] {
                std::unique_lock guard(rw_lock_);
                RetryPending(std::chrono::steady_clock::now());
                return !pending_.empty();
            },
            100'000,
            "StorageRetry",
            true);
    }
}

// Called under rw_lock_. Only the initial pass may wait, sharing a single
// deadline across all backends. Retry completion never blocks another Open.
void DataStorageManager::RetryPending(std::chrono::steady_clock::time_point deadline) {
    for (auto it = pending_.begin(); it != pending_.end();) {
        auto &[name, entry] = *it;
        if (!entry.opening && entry.retry_at <= std::chrono::steady_clock::now()) {
            entry.opening = StartOpen(entry.config, "storage_retry");
        }
        if (entry.opening) {
            if (entry.opening->result.wait_until(deadline) != std::future_status::ready) {
                ++it;
                continue;
            }
            auto finished = std::move(entry.opening);
            const auto ec = finished->result.get();
            if (ec == EC_OK) {
                auto &backend = finished->candidate.backend;
                if (!entry.config.is_available()) {
                    backend->SetEnabled(false);
                }
                storage_map_[name] = std::move(backend);
                it = pending_.erase(it);
                continue;
            }
            KVCM_INTERVAL_LOG_WARN(12,
                                   "Storage restore Open failed name=[%s] type=%d ec=%d retry_s=5",
                                   name.c_str(),
                                   static_cast<int>(entry.config.type()),
                                   ec);
        }
        if (entry.retry_at <= std::chrono::steady_clock::now()) {
            entry.retry_at = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        }
        ++it;
    }
}

ErrorCode DataStorageManager::UnRegisterStorage(const std::string &name) {
    std::unique_lock<std::shared_mutex> lock(rw_lock_);
    if (pending_.erase(name)) {
        return EC_OK;
    }
    auto iter = storage_map_.find(name);
    if (iter == storage_map_.end()) {
        KVCM_LOG_WARN("UnRegisterStorage failed, name: %s not exist", name.c_str());
        return EC_NOENT;
    }
    auto ec = iter->second->Close();
    if (ec != EC_OK) {
        KVCM_LOG_WARN("UnRegisterStorage failed, name: %s, type: %d, close storage backend failed with error code: %d",
                      name.c_str(),
                      static_cast<uint8_t>(iter->second->GetType()),
                      ec);
        return ec;
    }
    if (metrics_registry_) {
        metrics_registry_->RemoveByTagFilter({{"unique_name", name}});
    }
    storage_map_.erase(iter);
    return ec;
}

ErrorCode DataStorageManager::DoCleanup() {
    retry_loop_.reset(); // Join before taking the lock used by the callback.
    std::unique_lock<std::shared_mutex> lock(rw_lock_);
    pending_.clear();
    KVCM_LOG_INFO("data storage manager start cleanup");
    ErrorCode result = EC_OK;

    // clean all storage in DataStorageManager
    for (const auto &pair : storage_map_) {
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
    storage_map_.clear();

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
#ifdef ENABLE_MOONCAKE
    case DataStorageType::DATA_STORAGE_TYPE_MOONCAKE:
        return std::make_shared<MooncakeBackend>(metrics_registry_);
#endif
    case DataStorageType::DATA_STORAGE_TYPE_NFS:
        return std::make_shared<NfsBackend>(metrics_registry_);
    case DataStorageType::DATA_STORAGE_TYPE_DUMMY:
        return std::make_shared<DummyBackend>(metrics_registry_);
    case DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5:
    case DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2:
        return std::make_shared<EventReportBackend>(metrics_registry_);
    default:
        return CreateStorageBackendExtension(type, metrics_registry_);
    }
}

std::vector<std::pair<ErrorCode, DataStorageUri>> DataStorageManager::Create(RequestContext *request_context,
                                                                             const std::string &unique_name,
                                                                             const std::vector<std::string> &keys,
                                                                             size_t size_per_key,
                                                                             std::function<void()> cb) {
    return CreateForWrite(request_context, unique_name, keys, size_per_key, std::move(cb), nullptr);
}

DataStorageCreateResult DataStorageManager::CreateForWrite(RequestContext *request_context,
                                                           const std::string &unique_name,
                                                           const std::vector<std::string> &keys,
                                                           size_t size_per_key,
                                                           std::function<void()> cb,
                                                           WriteAllocation *pending) {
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
    DataStorageCreateResult create_result;
    if (pending && storage_backend->RequiresWriteAllocationConfirmation()) {
        pending->backend = storage_backend;
        create_result = storage_backend->CreateForWrite(keys, size_per_key, trace_id, std::move(cb));
    } else {
        create_result = storage_backend->Create(keys, size_per_key, trace_id, std::move(cb));
    }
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
    return CreateBatchForWrite(request_context, unique_name, requests, std::move(cb), nullptr);
}

DataStorageBatchCreateResult DataStorageManager::CreateBatchForWrite(
    RequestContext *request_context,
    const std::string &unique_name,
    const std::vector<DataStorageCreateRequest> &requests,
    std::function<void()> cb,
    WriteAllocation *pending) {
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
            if (pending && storage_backend->RequiresWriteAllocationConfirmation()) {
                pending->backend = storage_backend;
                results = storage_backend->CreateBatchForWrite(requests, request_context->trace_id(), nullptr);
            } else {
                results = storage_backend->CreateBatch(requests, request_context->trace_id(), nullptr);
            }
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

ErrorCode DataStorageManager::ConfirmWriteAllocations(const WriteAllocation &allocation,
                                                      const std::string &trace_id) const {
    if (!allocation.backend || allocation.uris.empty()) {
        return EC_BADARGS;
    }
    const auto &name = allocation.uris.front().GetHostName();
    return WithRegisteredBackend(name, [&](const auto &current) {
        try {
            if (current != allocation.backend || !current->Writable()) {
                return EC_IO_ERROR;
            }
            return current->ConfirmWriteAllocations(allocation.uris, trace_id);
        } catch (...) {
            KVCM_LOG_ERROR("Write allocation confirmation failed, storage [%s], trace_id [%s]",
                           name.c_str(),
                           trace_id.c_str());
            return EC_IO_ERROR;
        }
    });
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

std::vector<LocationPresence>
DataStorageManager::ProbeLocationSpecs(std::string_view unique_name,
                                      const std::vector<const LocationSpecStorage *> &storages) {
    std::shared_lock<std::shared_mutex> lock(rw_lock_);
    const auto iter = storage_map_.find(unique_name);
    // Installation may have replaced the backend since the caller grouped its locations.
    if (iter == storage_map_.end() || !iter->second) {
        return std::vector<LocationPresence>(storages.size(), LocationPresence::kUnknown);
    }
    if (!iter->second->SupportsMightExistSpecs()) {
        return {};
    }
    // Only lack of support permits a legacy URI fallback. An incomplete or failed
    // observation provides neither a hit nor permission to remove any location.
    try {
        auto result = iter->second->ProbeLocationSpecs(storages);
        if (result.size() == storages.size()) {
            return result;
        }
        KVCM_INTERVAL_LOG_WARN(
            10, "Location probe size mismatch, expected[%zu] got[%zu]", storages.size(), result.size());
    } catch (const std::exception &e) {
        KVCM_INTERVAL_LOG_WARN(10, "Location probe failed: %s", e.what());
    } catch (...) {
        KVCM_INTERVAL_LOG_WARN(10, "Location probe failed with a non-standard exception");
    }
    return std::vector<LocationPresence>(storages.size(), LocationPresence::kUnknown);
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
        // Same as GetDrainingDeadlineMs: an unregistered name is normal, so do not log. Empty
        // means "cannot tell" and the caller falls back on a length mismatch. This layer does
        // not depend on meta, so SpecCount() is unavailable and it cannot pad one 0 per spec.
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
