#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "kv_cache_manager/common/request_context.h"
#include "kv_cache_manager/data_storage/data_storage_backend.h"

namespace kv_cache_manager {

class LocationSpecStorage;
class MetricsRegistry;

// Backend references retired by a lifecycle operation: one whose Open failed, or
// one removed from storage_map_. ~DataStorageBackend can block forever in
// third-party teardown, and a frame that never returns never releases the locks it
// holds. Declare the sink BEFORE every lock guard in the frame that owns it, since
// locals are destroyed in reverse declaration order. Passing nullptr releases the
// references inside DataStorageManager, after its own locks are gone.
using RetiredStorages = std::vector<std::shared_ptr<DataStorageBackend>>;

class DataStorageManager {
public:
    DataStorageManager() = delete;
    explicit DataStorageManager(std::shared_ptr<MetricsRegistry> metrics_registry);
    ~DataStorageManager() = default;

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
    // Constructs and opens the backend with no storage lock held, then publishes it
    // under a short exclusive section. A backend that fails to open goes to `retired`.
    ErrorCode RegisterStorage(RequestContext *request_context,
                              const std::string &name,
                              const StorageConfig &storage_config,
                              RetiredStorages *retired = nullptr);
    // Close and the map erase run under the storage lock, which drains in-flight
    // dispatch. The last reference goes to `retired` for release with no lock held.
    // A failed Close leaves the backend registered and returns its error.
    ErrorCode UnRegisterStorage(const std::string &name, RetiredStorages *retired = nullptr);
    // Same contract as UnRegisterStorage, applied to every registered backend.
    // Returns the last non-OK Close error.
    ErrorCode DoCleanup(RetiredStorages *retired = nullptr);

    // Publish only while this exact backend is still registered. The callback
    // must be short, perform no backend/network I/O and not reenter this manager.
    // Unregister/cleanup use the same storage lock to detach metric series.
    bool PublishMetricsIfCurrent(const std::string &name,
                                 const std::shared_ptr<DataStorageBackend> &backend,
                                 const std::function<void()> &publish) const;

    std::vector<std::pair<ErrorCode, DataStorageUri>> Create(RequestContext *request_context,
                                                             const std::string &unique_name,
                                                             const std::vector<std::string> &keys,
                                                             size_t size_per_key,
                                                             std::function<void()> cb);

    // cb runs once on the calling thread after result processing and releasing
    // the storage lock, so it may reenter this manager.
    DataStorageBatchCreateResult CreateBatch(RequestContext *request_context,
                                             const std::string &unique_name,
                                             const std::vector<DataStorageCreateRequest> &requests,
                                             std::function<void()> cb);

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

    // 排空节点查询：透传到 backend 的缓存态，供读热路径使用。
    // storage 名不存在是常态，未命中直接返回 false / {}，不打日志。
    bool HasDrainingNodes(std::string_view unique_name);
    std::vector<int64_t> GetDrainingDeadlineMs(std::string_view unique_name,
                                               const std::vector<std::string_view> &storage_uris);
    // 按 spec 查排空截止时间：透传到 backend，调用方无需重组 URI。
    // storage 名不存在同样是常态，返回 false / {}，由调用方按长度不符回退到 URI 路径。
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

private:
    mutable std::shared_mutex rw_lock_;
    // Serializes backend lifecycle (construct / Open / Close / retire) against other
    // lifecycle calls only, keeping the serialization rw_lock_ used to provide while
    // rw_lock_ itself covers just storage_map_ mutation and metric detachment. Never
    // taken by a read or dispatch path, and always acquired before rw_lock_.
    std::mutex lifecycle_mutex_;
    // stroage unique name -> storage_backend
    std::map<std::string, std::shared_ptr<DataStorageBackend>, std::less<>> storage_map_;
    std::shared_ptr<MetricsRegistry> metrics_registry_;
};

} // namespace kv_cache_manager
