#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "src/master/meta/meta_storage_backend.h"
#include "src/master/meta/metadata_checkpoint.h"
#include "src/master/meta/metadata_replication.h"

namespace kv_cache_manager {

class MetaRocksBackend : public MetaStorageBackend {
public:
    MetaRocksBackend();
    ~MetaRocksBackend() override;

    std::string GetStorageType() noexcept override;
    size_t GetMemUsage() const noexcept override;
    int64_t GetOldestAccessTime() const noexcept override { return INT64_MAX; }

    ErrorCode Init(const std::string &instance_id,
                   const std::shared_ptr<MetaStorageBackendConfig> &config) noexcept override;
    ErrorCode Open() noexcept override;
    ErrorCode Close() noexcept override;
    // For a retired local copy only. The caller must fence reuse of this instance ID.
    static ErrorCode ClearRetiredInstance(const std::string &instance_id,
                                          const std::shared_ptr<MetaStorageBackendConfig> &config) noexcept;

    std::vector<ErrorCode> Put(RequestContext *request_context,
                               const KeyVector &keys,
                               const CacheLocationMapVector &locations,
                               const PropertyMapVector &properties) noexcept override;
    std::vector<ErrorCode> Put(RequestContext *request_context,
                               const KeyVector &keys,
                               const CacheLocationMapVector &locations,
                               const PropertyMapVector &properties,
                               const std::vector<ErrorCode> &previous_error_codes) noexcept override;
    std::vector<ErrorCode> Upsert(RequestContext *request_context,
                                  const KeyVector &keys,
                                  const CacheLocationMapVector &locations,
                                  const PropertyMapVector &properties) noexcept override;
    std::vector<ErrorCode> Upsert(RequestContext *request_context,
                                  const KeyVector &keys,
                                  const CacheLocationMapVector &locations,
                                  const PropertyMapVector &properties,
                                  const std::vector<ErrorCode> &previous_error_codes) noexcept override;
    std::vector<ErrorCode> ForceUpsert(RequestContext *request_context,
                                       const KeyVector &keys,
                                       const CacheLocationMapVector &locations,
                                       const PropertyMapVector &properties) noexcept override;
    std::vector<ErrorCode> Delete(RequestContext *request_context, const KeyVector &keys) noexcept override;
    std::vector<ErrorCode> Delete(RequestContext *request_context,
                                  const KeyVector &keys,
                                  const std::vector<ErrorCode> &previous_error_codes) noexcept override;
    std::vector<ErrorCode> ForceDelete(RequestContext *request_context, const KeyVector &keys) noexcept override;
    std::vector<ErrorCode> DeleteLocations(RequestContext *request_context,
                                           const KeyVector &keys,
                                           const LocationIdsPerKey &location_ids) noexcept override;
    std::vector<ErrorCode> DeleteLocations(RequestContext *request_context,
                                           const KeyVector &keys,
                                           const LocationIdsPerKey &location_ids,
                                           const std::vector<ErrorCode> &previous_error_codes) noexcept override;

    std::vector<ErrorCode> Get(RequestContext *request_context,
                               const KeyVector &keys,
                               CacheLocationMapVector &out_locations,
                               PropertyMapVector &out_properties) noexcept override;
    std::vector<ErrorCode> GetLocations(RequestContext *request_context,
                                        const KeyVector &keys,
                                        CacheLocationMapVector &out_locations) noexcept override;
    std::vector<std::vector<ErrorCode>> GetLocations(RequestContext *request_context,
                                                     const KeyVector &keys,
                                                     const LocationIdsPerKey &location_ids,
                                                     LocationsPerKey &out_locations) noexcept override;
    std::vector<std::vector<ErrorCode>> GetLocationsForMaintenance(RequestContext *request_context,
                                                                   const KeyVector &keys,
                                                                   const LocationIdsPerKey &location_ids,
                                                                   LocationsPerKey &out_locations) noexcept override;
    std::vector<ErrorCode> GetLocationIds(RequestContext *request_context,
                                          const KeyVector &keys,
                                          LocationIdsPerKey &out_location_ids) noexcept override;
    std::vector<ErrorCode> GetProperties(RequestContext *request_context,
                                         const KeyVector &keys,
                                         const std::vector<std::string> &field_names,
                                         PropertyMapVector &out_properties) noexcept override;
    std::vector<ErrorCode>
    Exists(RequestContext *request_context, const KeyVector &keys, std::vector<bool> &out_exists) noexcept override;
    std::vector<ErrorCode> ExistsLocation(RequestContext *request_context,
                                          const KeyVector &keys,
                                          std::vector<bool> &out_exists) noexcept override;
    ErrorCode ListKeys(RequestContext *request_context,
                       const std::string &cursor,
                       int64_t limit,
                       std::string &out_next_cursor,
                       KeyVector &out_keys) noexcept override;
    ErrorCode ScanLocationsForMaintenance(RequestContext *request_context,
                                          const std::string &cursor,
                                          int64_t limit,
                                          MaintenanceScanBatch &out) noexcept override;
    ErrorCode RandomSample(RequestContext *request_context, int64_t count, KeyVector &out_keys) noexcept override;
    ErrorCode SampleReclaimKeys(RequestContext *request_context, int64_t count, KeyVector &out_keys) noexcept override;
    // Reservoir sampling scans the entire database once per call.
    bool SupportsParallelReclaimSampling() const noexcept override { return false; }
    ErrorCode SampleReclaimCandidates(RequestContext *request_context,
                                      int64_t count,
                                      ReclaimCandidateVector &out_candidates,
                                      bool require_read_success = false) noexcept override;

    ErrorCode PutMetaData(const FieldMap &fields) noexcept override;
    ErrorCode GetMetaData(FieldMap &out_fields) noexcept override;
    ErrorCode DeleteMetaData() noexcept override;
    bool HasSyncPersistentWrites() const noexcept override;
    bool Sync(const KeyVector &keys) noexcept override;
    bool SyncAll() noexcept override;
    AsyncWriteStats GetAsyncWriteStats() noexcept override;

    struct StorageStats {
        std::string directory;
        bool available = false;
        bool persistent_failure = false;
        uint64_t total_sst_bytes = 0;
        uint64_t live_sst_bytes = 0;
        uint64_t estimate_live_data_bytes = 0;
        uint64_t pending_compaction_bytes = 0;
        uint64_t level0_files = 0;
        uint64_t max_background_jobs = 0;
        uint64_t max_subcompactions = 0;
        uint64_t running_compactions = 0;
        uint64_t compaction_pending = 0;
        uint64_t write_stopped = 0;
        uint64_t delayed_write_rate = 0;
        uint64_t background_errors = 0;
    };
    // Samples open DB properties without waiting for queued writes or lifecycle changes.
    bool GetStorageStats(StorageStats &out) const noexcept;

    // Reuse the immutable field bytes captured from successful Local mutations.
    // Admission and positional results follow the ordinary conditional write path.
    std::vector<ErrorCode> SubmitPrepared(RequestContext *request_context,
                                          const KeyVector &keys,
                                          const PreparedMetadataMutations &mutations,
                                          const std::vector<ErrorCode> &previous_error_codes,
                                          bool force_enqueue = false) noexcept;

    // Called before admitting a new replication history. Existing histories
    // require bootstrap rather than silently starting their sequence at zero.
    ErrorCode InitializeReplication(const std::string &history_id) noexcept;
    using ReplicationCompletion = std::function<void(ErrorCode, uint64_t)>;
    // Acceptance never waits for WAL. Rejected jobs do not invoke completion;
    // accepted jobs report their result and continuous durable progress outside
    // the writer queue lock. Missing batches leave that progress unchanged.
    ErrorCode SubmitReplicationBatch(const std::string &history_id,
                                     uint32_t lane_id,
                                     uint64_t first_sequence,
                                     std::shared_ptr<const std::vector<MetadataMutation>> mutations,
                                     ReplicationCompletion completion) noexcept;
    // Only for retrying a rejected replica batch. This neither reserves capacity nor waits
    // for a particular write to become durable. The caller must recheck admission by submitting.
    static constexpr uint32_t kMaxReplicaQueueWaitMs = 5000;
    ErrorCode WaitForReplicationCapacity(uint32_t lane_id,
                                         size_t keys,
                                         uint32_t timeout_ms,
                                         const std::atomic<bool> &admission_closed) noexcept;
    // Stop old-role admission without draining or stopping the shared writer.
    ErrorCode SealReplication(const std::string &history_id) noexcept;
    // Configuration is fixed by Init; this check never waits for disk health.
    bool IsMemoryPrimaryBackup() const noexcept;
    // Once set, subsequent Sync calls fail for the lifetime of this writer.
    bool HasPersistentFailure() const noexcept;
    ErrorCode GetReplicationProgress(uint32_t lane_id, std::string &history_id, uint64_t &sequence) noexcept;

    // Fence immediately on admission failure. Persist the fence from an encoder worker, outside index locks.
    void InvalidateCheckpoint() noexcept;
    ErrorCode PersistCheckpointGap() noexcept;
    // Checkpoints include only writes already accepted by RocksDB, without draining backup queues.
    std::string GetDatabasePath() const;
    ErrorCode CreateCheckpoint(const std::string &directory, MetadataCheckpoint &out) noexcept;
    static ErrorCode ReadCheckpointFile(const MetadataCheckpoint &checkpoint,
                                        const std::string &name,
                                        uint64_t offset,
                                        size_t max_bytes,
                                        std::string &out) noexcept;
    static ErrorCode ValidateCheckpoint(const MetadataCheckpoint &checkpoint) noexcept;
    // Only for a newly downloaded, private (0700) directory. A successful call
    // transfers ownership to the next replica restore, which may consume it.
    static ErrorCode ValidateDownloadedCheckpoint(MetadataCheckpoint &checkpoint, uint64_t min_free_bytes) noexcept;
    // Installs a validated complete image; this backend must be initialized and closed.
    // A replica must not inherit the source's promotion identity before RebaseReplication.
    ErrorCode RestoreCheckpoint(const MetadataCheckpoint &checkpoint, bool clear_source_identity = false) noexcept;

    static ErrorCode ProbeRecoveryOrigin(const std::string &instance_id,
                                         const std::shared_ptr<MetaStorageBackendConfig> &config,
                                         MetadataReplicationOrigin &out) noexcept;
    ErrorCode ReadRecoveryOrigin(MetadataReplicationOrigin &out) noexcept;
    ErrorCode SubmitRecoveryOrigin(const MetadataReplicationOrigin &origin) noexcept;
    // Switch admission immediately and serialize the change behind pending replica writes.
    ErrorCode SubmitReplicationRebase(const MetadataReplicationOrigin &origin) noexcept;
    // A new recovery session establishes a different starting point, not a durable prefix.
    ErrorCode RebaseReplication(const MetadataReplicationOrigin &origin,
                                const std::vector<uint64_t> &memory_start) noexcept;
    using RecoveryBatch =
        std::function<ErrorCode(const KeyVector &, const CacheLocationMapVector &, const PropertyMapVector &)>;
    ErrorCode ScanRecoveryRecords(size_t batch_size, const RecoveryBatch &callback) noexcept;
    static constexpr size_t kMaxRecoveryScanWorkers = 8;
    struct RecoveryScanOptions {
        size_t workers = 1;
        // Both hooks run on the calling thread. A partition must be in [0, workers).
        // Parallel scans can also have one outstanding, callback-free reader.
        std::function<size_t(KeyType)> partition;
        std::function<bool()> cancelled;
    };
    // One snapshot and one iterator. Different partitions may run concurrently,
    // but each sees its records in scan order. All callbacks finish before return.
    using PartitionedRecoveryBatch =
        std::function<ErrorCode(size_t, const KeyVector &, const CacheLocationMapVector &, const PropertyMapVector &)>;
    ErrorCode ScanRecoveryRecords(size_t batch_size,
                                  const RecoveryScanOptions &scan,
                                  const PartitionedRecoveryBatch &callback) noexcept;

    // Runs on the writing thread immediately before DB::Write.
    void SetBeforeWriteHookForTesting(std::function<ErrorCode()> hook);
    void SetBeforeWriteHookForTesting(size_t queue_index, std::function<ErrorCode()> hook);

private:
    enum class WriteKind {
        kPut,
        kUpsert,
        kDelete,
        kDeleteLocations
    };
    struct Impl;
    std::unique_ptr<Impl> impl_;

    std::vector<std::vector<ErrorCode>>
    ReadLocations(const KeyVector &keys, const LocationIdsPerKey &ids, LocationsPerKey &locations, bool timed) noexcept;
    ErrorCode SubmitMetadata(const FieldMap *fields) noexcept;
    std::vector<ErrorCode> Submit(WriteKind kind,
                                  RequestContext *request_context,
                                  const KeyVector &keys,
                                  const CacheLocationMapVector *locations,
                                  const PropertyMapVector *properties,
                                  const LocationIdsPerKey *location_ids,
                                  const std::vector<ErrorCode> *previous_error_codes,
                                  bool force_enqueue = false,
                                  const PreparedMetadataMutations *prepared = nullptr) noexcept;
};
} // namespace kv_cache_manager
