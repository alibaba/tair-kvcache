#pragma once

#include <atomic>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "kv_cache_manager/client/include/common.h"
#include "kv_cache_manager/client/src/internal/config/client_config.h"
#include "kv_cache_manager/client/src/internal/config/sdk_config.h"
#include "kv_cache_manager/client/src/internal/sdk/sdk_type.h"
#include "src/master/data_storage/data_storage_uri.h"

namespace kv_cache_manager {
class StorageConfig;
class LockFreeThreadPool;
class SdkFactory;
class SdkInterface;

class SdkWrapper {
public:
    SdkWrapper();
    ~SdkWrapper();

public:
    ClientErrorCode Init(const std::unique_ptr<ClientConfig> &client_config,
                         const InitParams &init_params,
                         const std::vector<SharedMemoryRegistration> &host_registrations = {},
                         const std::vector<GpuMemorySpan> &gpu_registrations = {},
                         bool wait_for_completion = false,
                         const std::shared_ptr<GpuMemoryReleaseState> &release_state = {});
    ClientErrorCode Init(const std::unique_ptr<ClientConfig> &client_config, const InitParams &init_params,
                         const KvMetaMemoryRegistrations *memory_registrations,
                         bool wait_for_completion);

    ClientErrorCode TransferRanges(TransferDirection direction, const std::vector<DataStorageUri> &uris,
                                    const BlockBuffers &buffers, const std::vector<uint64_t> &offsets,
                                    int64_t deadline_ms, WriteDrainProbe *late_drain = nullptr);

    bool SupportsTransferRanges() const;
    bool WaitsForCompletion() const { return wait_for_completion_; }
    bool CompletionUnconfirmed() const { return completion_unconfirmed_.load(std::memory_order_acquire); }

    int64_t GetDeadline(int64_t parent_deadline_ms) const;
    ClientErrorCode Get(const std::vector<DataStorageUri> &remote_uris,
                        const BlockBuffers &local_buffers,
                        int64_t parent_deadline_ms = 0,
                        const TransferTraceInfo *trace_info = nullptr,
                        int64_t host_entry_deadline_ms = 0);
    bool QueryReadBufferSafety(const std::string &read_execution_id, int64_t deadline_ms);
    void DiscardReadRecovery(const std::string &read_execution_id);
    int64_t PutDeadline(int64_t parent_deadline_ms) const;
    ClientErrorCode Put(const std::vector<DataStorageUri> &remote_uris,
                        const BlockBuffers &local_buffers,
                        std::shared_ptr<std::vector<DataStorageUri>> actual_remote_uris,
                        int64_t parent_deadline_ms = 0,
                        int64_t host_entry_deadline_ms = 0);

private:
    using GroupFutures = std::vector<std::shared_future<ClientErrorCode>>;
    struct ReadRecovery;
    enum class OpType : uint8_t {
        GET = 0,
        PUT = 1,
    };

    // 按 SDK 分组的 URI 和 buffer 组
    struct SdkGroup {
        std::shared_ptr<SdkInterface> sdk;
        std::vector<size_t> indices; // 原始索引，用于结果重排
        std::vector<DataStorageUri> uris;
        BlockBuffers buffers;
    };

    ClientErrorCode Valid(const std::vector<DataStorageUri> &remote_uris, const BlockBuffers &local_buffers);
    std::shared_ptr<SdkInterface> GetSdk(const DataStorageUri &remote_uri);

    // 按 URI hostname 分组，每组关联对应 SDK；任一 hostname 无对应 SDK 时返回错误
    ClientErrorCode GroupBySdk(const std::vector<DataStorageUri> &remote_uris,
                               const BlockBuffers &local_buffers,
                               std::vector<SdkGroup> &groups);

    struct HostWriteBatch {
        std::vector<DataStorageUri> actual;
        bool pending = false;
        bool destination_drained = false;
    };
    ClientErrorCode RunSynchronousHostIO(std::vector<SdkGroup> groups, int64_t io_deadline_ms,
                                          int64_t return_deadline_ms,
                                          const std::shared_ptr<const std::atomic<bool>> &cancelled,
                                          ReadRecovery *recovery,
                                          HostWriteBatch *write_results = nullptr) const;
    std::string getOpTypeString(OpType op_type) const;
    ClientErrorCode RunWithTimeoutParallel(OpType op_type,
                                           std::vector<std::function<ClientErrorCode()>> &&tasks,
                                           int timeout_ms,
                                           int64_t deadline_ms = 0,
                                           GroupFutures *pending = nullptr,
                                           bool drain_ranges = false) const;
    ClientErrorCode UpdateMooncakeSdkConfig(const std::shared_ptr<SdkBackendConfig> &sdk_backend_config,
                                            RegistSpan *span,
                                            const std::string &self_location_spec_name);
    ClientErrorCode PrepareSharedMemoryRegistration(const SharedMemoryRegistration &shared_memory_registration,
                                                    SharedMemoryRegistration &prepared_registration);
    ClientErrorCode UpdateTairMempoolSdkConfig(const std::shared_ptr<SdkBackendConfig> &sdk_backend_config,
                                               const std::vector<SharedMemoryRegistration> &host_registrations,
                                               const std::vector<GpuMemorySpan> &gpu_registrations,
                                               const std::shared_ptr<GpuMemoryReleaseState> &release_state = {});

private:
    SdkFactory *sdk_factory_;
    std::shared_ptr<SdkWrapperConfig> wrapper_config_;
    std::vector<std::shared_ptr<StorageConfig>> storage_configs_;
    std::unique_ptr<LockFreeThreadPool> wait_task_thread_pool_;
    // storage unique name -> storage_sdk
    std::map<std::string, std::shared_ptr<SdkInterface>> sdk_map_;
    // Duplicated host shm fds, one per registered segment; closed on destruction.
    std::vector<int> owned_shm_fds_;
    std::mutex read_recovery_mu_;
    std::unordered_map<std::string, std::shared_ptr<ReadRecovery>> read_recovery_;
    // KVMeta gives the backend time to drain after its I/O deadline.
    bool wait_for_completion_{false};
    std::shared_ptr<GpuMemoryReleaseState> release_state_;
    mutable std::atomic<bool> completion_unconfirmed_{false};
};

} // namespace kv_cache_manager
