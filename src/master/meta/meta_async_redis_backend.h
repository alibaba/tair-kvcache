#pragma once

#include <atomic>
#include <autil/Thread.h>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "src/master/common/client_pool.h"
#include "src/master/common/redis_client.h"
#include "src/master/meta/meta_storage_backend.h"
#include "src/master/meta/mpsc_write_queue.h"
#include "src/master/meta/redis_metadata_fence.h"
#include "src/master/meta/utils.h"

namespace kv_cache_manager {

class MetaAsyncRedisBackend : public MetaStorageBackend {
public:
    MetaAsyncRedisBackend() = default;
    ~MetaAsyncRedisBackend() override;

    std::string GetStorageType() noexcept override;
    size_t GetMemUsage() const noexcept override { return 0; }
    int64_t GetOldestAccessTime() const noexcept override { return INT64_MAX; }

    ErrorCode Init(const std::string &instance_id,
                   const std::shared_ptr<MetaStorageBackendConfig> &config) noexcept override;
    ErrorCode Open() noexcept override;
    ErrorCode Close() noexcept override;

    // ----- Write (async enqueue) -----
    std::vector<ErrorCode> Put(RequestContext *request_context,
                               const KeyTypeVec &keys,
                               const CacheLocationMapVector &locations,
                               const PropertyMapVector &properties) noexcept override;
    std::vector<ErrorCode> Put(RequestContext *request_context,
                               const KeyTypeVec &keys,
                               const CacheLocationMapVector &locations,
                               const PropertyMapVector &properties,
                               const std::vector<ErrorCode> &previous_error_codes) noexcept override;
    std::vector<ErrorCode> Upsert(RequestContext *request_context,
                                  const KeyTypeVec &keys,
                                  const CacheLocationMapVector &locations,
                                  const PropertyMapVector &properties) noexcept override;
    std::vector<ErrorCode> Upsert(RequestContext *request_context,
                                  const KeyTypeVec &keys,
                                  const CacheLocationMapVector &locations,
                                  const PropertyMapVector &properties,
                                  const std::vector<ErrorCode> &previous_error_codes) noexcept override;
    std::vector<ErrorCode> ForceUpsert(RequestContext *request_context,
                                       const KeyTypeVec &keys,
                                       const CacheLocationMapVector &locations,
                                       const PropertyMapVector &properties) noexcept override;
    std::vector<ErrorCode> ForceDelete(RequestContext *request_context, const KeyTypeVec &keys) noexcept override;
    std::vector<ErrorCode> Delete(RequestContext *request_context, const KeyTypeVec &keys) noexcept override;
    std::vector<ErrorCode> Delete(RequestContext *request_context,
                                  const KeyTypeVec &keys,
                                  const std::vector<ErrorCode> &previous_error_codes) noexcept override;
    std::vector<ErrorCode> DeleteLocations(RequestContext *request_context,
                                           const KeyTypeVec &keys,
                                           const LocationIdsPerKey &location_ids) noexcept override;
    std::vector<ErrorCode> DeleteLocations(RequestContext *request_context,
                                           const KeyTypeVec &keys,
                                           const LocationIdsPerKey &location_ids,
                                           const std::vector<ErrorCode> &previous_error_codes) noexcept override;

    // ----- Read (sync passthrough) -----
    std::vector<ErrorCode> Get(RequestContext *request_context,
                               const KeyTypeVec &keys,
                               CacheLocationMapVector &out_locations,
                               PropertyMapVector &out_properties) noexcept override;
    std::vector<ErrorCode> GetLocations(RequestContext *request_context,
                                        const KeyTypeVec &keys,
                                        CacheLocationMapVector &out_locations) noexcept override;
    std::vector<std::vector<ErrorCode>> GetLocations(RequestContext *request_context,
                                                     const KeyTypeVec &keys,
                                                     const LocationIdsPerKey &location_ids,
                                                     LocationsPerKey &out_locations) noexcept override;
    std::vector<ErrorCode> GetLocationIds(RequestContext *request_context,
                                          const KeyTypeVec &keys,
                                          LocationIdsPerKey &out_location_ids) noexcept override;
    std::vector<ErrorCode> GetProperties(RequestContext *request_context,
                                         const KeyTypeVec &keys,
                                         const std::vector<std::string> &field_names,
                                         PropertyMapVector &out_properties) noexcept override;
    std::vector<ErrorCode> Exists(RequestContext *request_context,
                                  const KeyTypeVec &keys,
                                  std::vector<bool> &out_is_exist_vec) noexcept override;
    std::vector<ErrorCode> ExistsLocation(RequestContext *request_context,
                                          const KeyTypeVec &keys,
                                          std::vector<bool> &out_exists) noexcept override;
    ErrorCode ListKeys(RequestContext *request_context,
                       const std::string &cursor,
                       const int64_t limit,
                       std::string &out_next_cursor,
                       KeyTypeVec &out_keys) noexcept override;
    ErrorCode GetScanShardCount(int32_t &out_shard_count) noexcept override;
    ErrorCode ListKeysInShard(RequestContext *request_context,
                              int32_t shard_idx,
                              const std::string &cursor,
                              int64_t limit,
                              std::string &out_next_cursor,
                              KeyTypeVec &out_keys) noexcept override;
    ErrorCode ProbeIdleReclaimKeys(RequestContext *request_context,
                                   const std::string &cursor,
                                   std::string &next_cursor,
                                   bool &has_keys) noexcept override;
    ErrorCode ScanLocationsForMaintenance(RequestContext *request_context,
                                          const std::string &cursor,
                                          int64_t limit,
                                          MaintenanceScanBatch &out) noexcept override;
    ErrorCode
    RandomSample(RequestContext *request_context, const int64_t count, KeyTypeVec &out_keys) noexcept override;
    ErrorCode
    SampleReclaimKeys(RequestContext *request_context, const int64_t count, KeyTypeVec &out_keys) noexcept override;
    ErrorCode SampleReclaimCandidates(RequestContext *request_context,
                                      int64_t count,
                                      ReclaimCandidateVector &out_candidates,
                                      bool require_read_success = false) noexcept override;

    // ----- MetaData (startup read; bounded async write in memory-primary mode) -----
    ErrorCode BindIdleMetadata(const std::string &registration, uint64_t epoch, bool pending) noexcept override;
    ErrorCode PutMetaData(const FieldMap &field_maps) noexcept override;
    ErrorCode GetMetaData(FieldMap &field_maps) noexcept override;
    ErrorCode DeleteMetaData() noexcept override;

    // ----- Sync -----
    bool Sync(const KeyTypeVec &keys) noexcept override;
    bool SyncAll() noexcept override;

    // ----- Metrics -----
    AsyncWriteStats GetAsyncWriteStats() noexcept override;

private:
    ErrorCode ScanKeys(std::optional<int32_t> shard_idx,
                       const std::string &cursor,
                       int64_t limit,
                       std::string &out_next_cursor,
                       KeyTypeVec &out_keys) noexcept;

    std::vector<ErrorCode> EnqueueWriteOp(RequestContext *request_context,
                                          WriteOpType type,
                                          const KeyTypeVec &keys,
                                          const FieldMapVec *field_maps,
                                          const CacheLocationMapVector *locations,
                                          const LocationIdsPerKey *location_ids,
                                          const std::vector<ErrorCode> *previous_error_codes,
                                          bool force_enqueue = false) noexcept;
    bool ReserveQueueCapacity(int queue_id, int64_t key_count, bool best_effort_backup);
    bool SyncQueues(const std::vector<int> &queue_indices) noexcept;
    void ConsumerLoop(int queue_id);
    void CleanupResources() noexcept;
    void BatchFlush(int queue_id, std::vector<QueueItem> &items, int64_t total_keys);
    void DrainQueue(int queue_id);
    int GetQueueIndexForKey(KeyType key) const noexcept;
    bool ShouldLogReclaimLruWarning(size_t sampled_count,
                                    size_t missing_lru_count = 0,
                                    size_t malformed_lru_count = 0) noexcept;

    using CmdArgs = std::vector<std::string>;
    void CompileWriteOp(WriteOp &op, std::vector<CmdArgs> &cmds);

    // virtual for test
    virtual std::shared_ptr<RedisClient> CreateRedisClient() const;
    virtual autil::ThreadPtr CreateConsumerThread(int queue_id);

private:
    StandardUri storage_uri_;
    std::string instance_id_;
    std::string cache_key_prefix_;
    std::string metadata_key_;
    RedisMetadataFence metadata_fence_;
    int64_t timeout_ms_ = 1000;
    const RedisLocationCodec codec_{};

    // Async config
    int32_t queue_count_ = 64;
    int32_t open_concurrency_ = 8;
    int64_t max_batch_size_ = 204800;
    int64_t batch_wait_timeout_us_ = 1000000;
    int64_t queue_max_size_ = 204800;
    int64_t enqueue_timeout_ms_ = 10;
    int64_t sync_timeout_ms_ = 1000;
    int64_t drain_timeout_ms_ = 30000;
    bool memory_primary_ = false;

    // Runtime state
    std::atomic<bool> is_running_{false};
    std::vector<std::unique_ptr<MpscWriteQueue>> queues_;
    std::vector<autil::ThreadPtr> consumer_threads_;

    // Per-consumer RedisClient (each consumer owns one)
    std::vector<std::shared_ptr<RedisClient>> consumer_clients_;

    // Read client pool (for concurrent read operations)
    std::shared_ptr<DynamicClientPool<RedisClient>> read_client_pool_;

    // Shared by sampling threads for this instance; missing LRU fields do not consume the warning budget.
    std::mutex reclaim_lru_warning_mutex_;
    int64_t next_reclaim_lru_warning_time_us_ = 0;
    size_t suppressed_reclaim_lru_warning_count_ = 0;
    size_t suppressed_reclaim_lru_sampled_count_ = 0;
    size_t suppressed_reclaim_lru_missing_count_ = 0;
    size_t suppressed_reclaim_lru_malformed_count_ = 0;

    // Consumer-thread write stats (atomics, reset on read via CAS)
    std::atomic<int64_t> stats_flush_key_count_{0};
    std::atomic<int64_t> stats_batch_flush_count_{0};
    std::atomic<int64_t> stats_batch_flush_time_us_{0};
    std::atomic<int64_t> stats_pipeline_error_count_{0};
    std::atomic<int64_t> stats_dropped_key_count_{0};
    std::atomic<int64_t> stats_dropped_metadata_count_{0};
};

} // namespace kv_cache_manager
