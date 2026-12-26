#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <vector>

#include "src/master/common/lite_thread_pool.h"
#include "src/master/common/loop_thread.h"
#include "src/master/common/request_context.h"
#include "src/master/data_storage/data_storage_backend.h"

namespace kv_cache_manager {

class LocationSpecStorage;
class MetricsRegistry;

class DataStorageManager {
public:
    DataStorageManager() = delete;
    explicit DataStorageManager(std::shared_ptr<MetricsRegistry> metrics_registry);

    DataStorageManager(const DataStorageManager &) = delete;
    DataStorageManager &operator=(const DataStorageManager &) = delete;

public:
    std::vector<std::string> GetAllStorageNames() const;
    std::vector<std::shared_ptr<DataStorageBackend>> GetAvailableStorages();
    std::shared_ptr<DataStorageBackend> GetDataStorageBackend(const std::string &name);
    bool ShouldSkipConfirmedMissingDelete(const std::string &name);
    // Runs synchronously under the registry read lock, passing null if the name is absent.
    // The operation must not reenter this manager.
    template <typename Operation>
    auto WithRegisteredBackend(const std::string &name, Operation &&operation) const {
        std::shared_lock<std::shared_mutex> lock(rw_lock_);
        const auto it = storage_map_.find(name);
        return operation(it == storage_map_.end() ? nullptr : it->second);
    }
    std::vector<StorageConfig> ListStorageConfig();
    std::map<std::string, StorageCapacitySnapshot> GetCapacitySnapshots(const std::set<std::string> &names) const;

    ErrorCode EnableStorage(const std::string &name);
    ErrorCode DisableStorage(const std::string &name);
    ErrorCode
    RegisterStorage(RequestContext *request_context, const std::string &name, const StorageConfig &storage_config);
    // A prepared backend is never visible before installation. Dropping it
    // closes the candidate, swapping it closes the previous backend instead.
    struct PreparedStorage {
        PreparedStorage() = default;
        PreparedStorage(const PreparedStorage &) = delete;
        PreparedStorage &operator=(const PreparedStorage &) = delete;
        ~PreparedStorage();
        std::shared_ptr<DataStorageBackend> backend;
    };
    ErrorCode PrepareStorage(RequestContext *ctx, const StorageConfig &config, PreparedStorage &prepared);
    void InstallStorage(PreparedStorage &&prepared);
    // A valid persisted configuration remains manageable while Open is retried.
    void RestoreStorages(const std::vector<StorageConfig> &configs);
    std::optional<StorageConfig> GetStorageConfig(const std::string &name) const;

    ErrorCode UnRegisterStorage(const std::string &name);
    ErrorCode DoCleanup();

    // Publish only while this exact backend is still registered. The callback
    // must be short, perform no backend/network I/O and not reenter this manager.
    // Unregister/cleanup use the same storage lock to detach metric series.
    bool PublishMetricsIfCurrent(const std::string &name,
                                 const std::shared_ptr<DataStorageBackend> &backend,
                                 const std::function<void()> &publish) const;

    // Only StartWriteCache passes a confirmation target. Keep the allocating backend
    // alive across metadata publication, even if another backend later takes its name.
    struct WriteAllocation {
        std::shared_ptr<DataStorageBackend> backend;
        std::vector<DataStorageUri> uris;
    };
    ErrorCode ConfirmWriteAllocations(const WriteAllocation &allocation, const std::string &trace_id) const;

    std::vector<std::pair<ErrorCode, DataStorageUri>> Create(RequestContext *request_context,
                                                             const std::string &unique_name,
                                                             const std::vector<std::string> &keys,
                                                             size_t size_per_key,
                                                             std::function<void()> cb);
    DataStorageCreateResult CreateForWrite(RequestContext *request_context,
                                          const std::string &unique_name,
                                          const std::vector<std::string> &keys,
                                          size_t size_per_key,
                                          std::function<void()> cb,
                                          WriteAllocation *pending);

    // cb runs once on the calling thread after result processing and releasing
    // the storage lock, so it may reenter this manager.
    DataStorageBatchCreateResult CreateBatch(RequestContext *request_context,
                                             const std::string &unique_name,
                                             const std::vector<DataStorageCreateRequest> &requests,
                                             std::function<void()> cb);
    DataStorageBatchCreateResult CreateBatchForWrite(RequestContext *request_context,
                                                     const std::string &unique_name,
                                                     const std::vector<DataStorageCreateRequest> &requests,
                                                     std::function<void()> cb,
                                                     WriteAllocation *pending);

    std::vector<ErrorCode> Delete(RequestContext *request_context,
                                  const std::string &unique_name,
                                  const std::vector<DataStorageUri> &storage_uris,
                                  std::function<void()> cb);
    // 跨存储层复制：用 unique_name 对应的 backend 执行 src_uris[i] -> dst_uris[i] 的复制。
    // 可选能力，backend 不支持时返回逐项 EC_UNIMPLEMENTED；storage 不存在返回逐项 EC_NOENT。
    std::vector<ErrorCode> Copy(RequestContext *request_context,
                                const std::string &unique_name,
                                const std::vector<DataStorageUri> &src_uris,
                                const std::vector<DataStorageUri> &dst_uris);
    bool SupportsAsyncCopy(const std::string &unique_name) const;
    AsyncCopySubmitResult CopyAsync(RequestContext *request_context,
                                    const std::string &unique_name,
                                    const std::vector<DataStorageUri> &src_uris,
                                    const std::vector<DataStorageUri> &dst_uris,
                                    const std::string &operation_id,
                                    const AsyncCopyOptions &options,
                                    AsyncCopyCompletion completion);
    ErrorCode RequestCancelAsyncCopy(const std::string &unique_name, const std::string &operation_id);
    std::vector<bool> Exist(const std::string &unique_name, const std::vector<DataStorageUri> &storage_uris);
    std::vector<bool> MightExist(std::string_view unique_name, const std::vector<std::string_view> &storage_uris);
    bool SupportsMightExistSpecs(std::string_view unique_name) const;
    std::vector<bool> MightExistSpecs(std::string_view unique_name,
                                      const std::vector<const LocationSpecStorage *> &storages);

    std::vector<LocationPresence> ProbeLocationSpecs(std::string_view unique_name,
                                                     const std::vector<const LocationSpecStorage *> &storages);

    // Draining-node queries: pass through to the backend's cached state for the read hot path.
    // An unknown storage name is normal, so a miss returns false / {} without logging.
    bool HasDrainingNodes(std::string_view unique_name);
    std::vector<int64_t> GetDrainingDeadlineMs(std::string_view unique_name,
                                               const std::vector<std::string_view> &storage_uris);
    // Per-spec deadlines: pass through so callers need not recompose URIs. An unknown storage
    // name likewise returns false / {}, and callers fall back to the URI path on a length mismatch.
    bool SupportsGetDrainingDeadlineMsSpecs(std::string_view unique_name) const;
    std::vector<int64_t> GetDrainingDeadlineMsSpecs(std::string_view unique_name,
                                                    const std::vector<const LocationSpecStorage *> &storages);
    std::vector<ErrorCode> Lock(const std::string &unique_name, const std::vector<DataStorageUri> &storage_uris);
    std::vector<ErrorCode> UnLock(const std::string &unique_name, const std::vector<DataStorageUri> &storage_uris);

    // 写入量统计统一入口：按 unique_name 找到 backend 的 collector 并累加。
    // Adds `bytes` to the named storage's data_storage.write_bytes_dispatched_total
    // counter. Dispatched-view semantics: callers invoke this once a write has been
    // dispatched (locations handed to the client / copy task accepted by executor),
    // NOT when bytes are confirmed written to the backend. See the metric definition
    // in metrics/metrics_collector.h for the full semantic contract.
    void RecordWriteBytes(const std::string &unique_name, std::uint64_t bytes);

private:
    std::shared_ptr<DataStorageBackend> CreateStorageBackend(const DataStorageType &type);
    std::string ToString(DataStorageType type);
    struct Opening {
        PreparedStorage candidate;
        std::future<ErrorCode> result;
    };
    std::shared_ptr<Opening> StartOpen(const StorageConfig &config, const std::string &trace);
    void RetryPending(std::chrono::steady_clock::time_point deadline);
    ErrorCode SetEnabled(const std::string &name, bool enabled);

private:
    mutable std::shared_mutex rw_lock_;
    // stroage unique name -> storage_backend
    std::map<std::string, std::shared_ptr<DataStorageBackend>, std::less<>> storage_map_;
    std::shared_ptr<MetricsRegistry> metrics_registry_;
    // Each attempt belongs to one entry. Erasing it cancels queued work and discards late results.
    struct Pending {
        StorageConfig config;
        std::shared_ptr<Opening> opening;
        std::chrono::steady_clock::time_point retry_at{};
    };
    // Destruction stops retries, drops pending attempts, then joins the Open workers.
    LiteThreadPool open_pool_{16, 16};
    std::map<std::string, Pending> pending_;
    std::shared_ptr<LoopThread> retry_loop_;
};

} // namespace kv_cache_manager
