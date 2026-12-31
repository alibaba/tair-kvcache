#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "src/master/config/meta_indexer_config.h"
#include "src/master/data_storage/storage_config.h"
#include "src/master/meta/cache_location.h"
#include "src/master/meta/common.h"
#include "src/master/meta/meta_rocks_backend.h"
#include "src/master/meta/meta_storage_backend_manager.h"
#include "src/master/meta/query_executor.h"
#include "src/master/meta/storage_usage_data.h"
#include "src/master/meta/types.h"
#include "src/master/metrics/revisit_interval_histogram.h"

namespace kv_cache_manager {

class InstanceInfo;
class MetaIndexerConfig;
class RequestContext;
class MetricsCollector;
class MetricsRegistry;

class MetaIndexer {
public:
    // Immutable after Init; observation must use the runtime configuration,
    // not a subsequently replaced InstanceGroup configuration.
    const std::pair<std::string, std::string> &GetStorageBackendConfig() const { return storage_backend_config_; }

    MetaIndexer() = default;
    explicit MetaIndexer(std::shared_ptr<const InstanceInfo> instance_info);
    ~MetaIndexer();

    // Per-key result.
    struct Result {
        ErrorCode ec = EC_OK;
        std::vector<ErrorCode> error_codes; // per_key_ec
        explicit Result(ErrorCode error_code) : ec(error_code) {}
        explicit Result(size_t count) : ec(EC_OK), error_codes(count, EC_OK) {}
    };

    // Per-(key, location_id) result for location-granularity APIs.
    struct LocationResult {
        ErrorCode ec = EC_OK;
        // [i][j] is the ec of keys[i]'s j-th selected location.
        std::vector<std::vector<ErrorCode>> per_location_error_codes;
        DeleteAdmissionFailures admission_failures;
        explicit LocationResult(ErrorCode error_code) : ec(error_code) {}
        explicit LocationResult(const LocationIdsPerKey &location_ids) : ec(EC_OK) {
            per_location_error_codes.resize(location_ids.size());
            for (size_t i = 0; i < location_ids.size(); ++i) {
                per_location_error_codes[i].assign(location_ids[i].size(), EC_OK);
            }
        }
    };

    struct SingleLocationResult {
        ErrorCode ec = EC_OK;
        std::vector<ErrorCode> error_codes;
        explicit SingleLocationResult(ErrorCode error_code) : ec(error_code) {}
        explicit SingleLocationResult(size_t count) : ec(EC_OK), error_codes(count, EC_OK) {}
    };

    struct PrefixLocationResult {
        // First backend error before the visitor stop point; NOENT terminates a normal prefix.
        ErrorCode terminal_ec = EC_OK;
        size_t valid_key_count = 0;
        size_t read_key_count = 0;
        bool stopped_by_visitor = false;
    };

    // Callback-scoped compact view; return the absolute index where reading may stop.
    using PrefixLocationVisitor =
        std::function<size_t(size_t begin, const CompactLocationsPerKey &locations, size_t valid_key_count)>;

    ErrorCode Init(const std::string &instance_id, const std::shared_ptr<MetaIndexerConfig> &config) noexcept;
    ErrorCode InitFromHotRuntime(const std::shared_ptr<MetaIndexerConfig> &config,
                                 MetadataStoreRuntime &runtime) noexcept;

    // Read-only snapshot of the backend recovery state; deletion still revalidates it.
    bool IsRecovering() const noexcept;
    ErrorCode CreateCheckpoint(const std::string &directory, MetadataCheckpoint &out) noexcept;
    void SetMutationsPaused(bool paused) noexcept;
    bool MutationsDrained() const noexcept;
    bool ReplicationEncodingDrained() const noexcept { return backend_manager_->ReplicationEncodingDrained(); }

    // Preserve the global RMW shard boundaries when materializing write payloads lazily.
    std::vector<std::vector<int32_t>> GetWriteBatches(const KeyVector &keys) const;

    // Set revisit interval histogram for tracking cache access patterns.
    void SetRevisitHistogram(std::shared_ptr<RevisitIntervalHistogram> histogram);
    // Injected once by MetaIndexerManager before Init/traffic begins.
    void SetQueryExecutor(std::shared_ptr<QueryExecutor> executor) { query_executor_ = std::move(executor); }

    // ---------- WRITE ----------
    Result Put(RequestContext *request_context,
               const KeyVector &keys,
               CacheLocationMapVector &location_maps,
               PropertyMapVector &properties) noexcept;
    Result Delete(RequestContext *request_context, const KeyVector &keys) noexcept;
    // Block-level RMW: modifier sees only existing location id list per key.
    Result ReadModifyWriteBlock(RequestContext *request_context,
                                const KeyVector &keys,
                                const BlockIdsOnlyModifierFunc &modifier) noexcept;
    Result ReadModifyWriteAllLocations(RequestContext *request_context,
                                       const KeyVector &keys,
                                       const AllLocationsModifierFunc &modifier) noexcept;
    // Only current SERVING/WRITING replicas change. Missing keys are no-ops;
    // replacement is copy-on-write so previously returned snapshots stay valid.
    Result UpdateCacheKeyMeta(RequestContext *request_context,
                              const KeyVector &keys,
                              std::string_view cache_key_meta) noexcept;
    // Update or delete existing keys. Use targeted RMW to create keys.
    // During recovery, fill_missing_cache loads only missing keys and preserves existing hot values.
    LocationResult ReadModifyWriteLocation(RequestContext *request_context,
                                           const KeyVector &keys,
                                           const LocationIdsPerKey &location_ids,
                                           const LocationModifierFunc &modifier,
                                           bool adjust_reclaimed_key_count,
                                           bool fill_missing_cache,
                                           LocationDeleteCheck delete_check = LocationDeleteCheck::kNone) noexcept;
    LocationResult ReadModifyWriteLocationsForMaintenance(RequestContext *request_context,
                                                          const KeyVector &keys,
                                                          const LocationIdsPerKey &location_ids,
                                                          const LocationModifierFunc &modifier,
                                                          bool adjust_reclaimed_key_count,
                                                          bool allow_whole_key_delete = true) noexcept;
    // Targeted upsert RMW that also distinguishes a brand-new key from an
    // existing key missing the requested location. This lets ReportEvent
    // create or merge locations in one shard-lock/read/write pass while
    // keeping max_key_count and key_count exact.
    LocationResult ReadModifyWriteTargetLocations(RequestContext *request_context,
                                                  const KeyVector &keys,
                                                  const LocationIdsPerKey &location_ids,
                                                  const LocationModifierFunc &modifier) noexcept;
    LocationResult RewriteExistingLocations(RequestContext *request_context,
                                            const KeyVector &keys,
                                            const LocationIdsPerKey &location_ids,
                                            const LocationModifierFunc &modifier) noexcept;
    // Pure-local fast path for one target location per unique key. It keeps
    // ids and results flat, avoids per-key temporary maps/vectors, and retains
    // the same metadata shard locking and key-count semantics as the generic
    // targeted RMW.
    SingleLocationResult ReadModifyWriteSingleTargetLocations(RequestContext *request_context,
                                                              const KeyVector &keys,
                                                              const LocationIdRefVector &location_ids,
                                                              const SingleLocationModifierFunc &modifier) noexcept;
    bool SupportsSingleLocationRmw() const noexcept;
    // Local/hot-cache GetLocations already maintains its access clock.
    bool TracksAccessTimeOnRead() const noexcept;
    // ---------- READ ----------
    Result Exist(RequestContext *request_context, const KeyVector &keys, std::vector<bool> &out_exists) noexcept;
    Result Get(RequestContext *request_context,
               const KeyVector &keys,
               CacheLocationMapVector &out_location_maps,
               PropertyMapVector &out_properties) noexcept;
    Result GetLocations(RequestContext *request_context,
                        const KeyVector &keys,
                        CacheLocationMapVector &out_location_maps) noexcept;
    Result
    GetLocationValues(RequestContext *request_context, const KeyVector &keys, LocationsPerKey &out_locations) noexcept;
    Result GetLocationValues(RequestContext *request_context,
                             const KeyVector &keys,
                             CompactLocationsPerKey &out_locations) noexcept;
    // Pure-local prefix reads probe a bounded window before querying the suffix in parallel.
    PrefixLocationResult VisitLocationValuesForPrefix(RequestContext *request_context,
                                                      const KeyVector &keys,
                                                      const PrefixLocationVisitor &visitor) noexcept;
    // Source-of-truth read used by maintenance admission. It never backfills
    // or touches the optional hot-cache backend.
    Result GetLocationsFromPrimary(RequestContext *request_context,
                                   const KeyVector &keys,
                                   CacheLocationMapVector &out_location_maps) noexcept;
    LocationResult GetLocations(RequestContext *request_context,
                                const KeyVector &keys,
                                const LocationIdsPerKey &location_ids,
                                LocationsPerKey &out_locations) noexcept;
    Result GetLocationMapsForMaintenance(RequestContext *request_context,
                                         const KeyVector &keys,
                                         CacheLocationMapVector &out_locations) noexcept;
    Result GetProperties(RequestContext *request_context,
                         const KeyVector &keys,
                         const std::vector<std::string> &property_names,
                         PropertyMapVector &out_properties) noexcept;
    ErrorCode Scan(RequestContext *request_context,
                   const std::string &cursor,
                   const size_t limit,
                   std::string &out_next_cursor,
                   KeyVector &out_keys) noexcept;
    ErrorCode TrimResidues(RequestContext *request_context, size_t scan_batch_size) noexcept;
    ErrorCode ScanLocationsForMaintenance(RequestContext *request_context,
                                          const std::string &cursor,
                                          size_t limit,
                                          MaintenanceScanBatch &out) noexcept;
    ErrorCode ScanPersistentLocationsForRecovery(RequestContext *request_context,
                                                 const std::string &cursor,
                                                 size_t limit,
                                                 MaintenanceScanBatch &out) noexcept;
    ErrorCode RandomSample(RequestContext *request_context, const size_t count, KeyVector &out_keys) const noexcept;
    ErrorCode
    SampleReclaimKeys(RequestContext *request_context, const int64_t count, KeyVector &out_keys) const noexcept;
    ErrorCode SampleReclaimCandidates(RequestContext *request_context,
                                      int64_t count,
                                      ReclaimCandidateVector &out_candidates,
                                      bool require_read_success,
                                      bool index_only = false) const noexcept;
    ErrorCode SamplePersistentReclaimCandidates(RequestContext *request_context,
                                                int64_t count,
                                                ReclaimCandidateVector &out_candidates,
                                                bool require_read_success = false) const noexcept;
    // Local sampling does not need parallel I/O fragments.
    bool PreferSingleTaskReclaimSampling(bool index_only = false) const noexcept;
    size_t TouchKeysForMaintenance(const KeyVector &keys, bool index_only = false) const noexcept;

    // Reuses the same bounded executor for CPU-only query projection/reduction.
    // Directly constructed test/indexer instances without an executor retain
    // serial behavior.
    bool ParallelForQuery(std::size_t count, const QueryExecutor::RangeFunction &fn) const noexcept;

    void PersistMetaData() noexcept;
    // Flush outstanding writes and remove persistent per-instance counters.
    // On success the backend is released so destruction cannot recreate them.
    ErrorCode Retire() noexcept;
    // Remove all object metadata before retiring a KVMeta registration. The
    // remote allocations are deliberately left untouched: an old DMA may
    // still be in flight when an administrator removes the instance.
    ErrorCode RetireKvMeta(RequestContext *request_context) noexcept;
    size_t GetKeyCount() const noexcept;
    // Local container occupancy for monitoring, independent of the persisted logical count.
    size_t GetMaxKeyCount() const noexcept;
    size_t GetMemUsage() const noexcept;
    // Return true for a RocksDB instance, including diskless takeover. Check out.available for a valid sample.
    bool GetRocksStorageStats(MetaRocksBackend::StorageStats &out) const noexcept;
    bool RecoveredReporter(DataStorageType type, const std::string &host) const;
    // Bound full-record reads before admitting a recovery snapshot.
    size_t GetRecoveryBatchKeySize() const noexcept;
    // Includes any full records a snapshot would backfill, without changing the local cache.
    bool EstimateRecoveryGrowth(RequestContext *request_context,
                                const KeyVector &keys,
                                const CacheLocationMapVector &locations,
                                size_t &growth) const noexcept;
    // Logical location count, maintained with the same consistency boundary as key_count.
    size_t GetLocationCount() const noexcept;
    int64_t GetOldestAccessTime() const noexcept;

    // Synchronously flush pending writes for the given keys to persistent storage.
    bool Sync(const KeyVector &keys) noexcept;
    bool CanSyncBeforeRelease() const noexcept { return backend_manager_->CanSyncBeforeRelease(); }
    bool ShouldDeferRollbackSync() const noexcept { return backend_manager_->ShouldDeferRollbackSync(); }
    bool SyncDeletedLocations(RequestContext *request_context,
                              const KeyVector &keys,
                              const LocationIdsPerKey &location_ids,
                              std::vector<bool> *confirmed_by_key = nullptr) noexcept;
    ErrorCode RetireLocationTombstone(RequestContext *request_context,
                                      KeyType key,
                                      const CacheLocation &expected,
                                      uint64_t bytes) noexcept;
    bool ConfirmLocations(RequestContext *request_context,
                          KeyType key,
                          const LocationIdVector &ids,
                          const std::function<bool(const CacheLocationVector &)> &matches) noexcept;
    bool ConfirmLocationsAbsent(RequestContext *request_context, KeyType key, const LocationIdVector &ids) noexcept;
    bool SyncAll() noexcept;
    void BeginIdleReclaimProbe() noexcept { idle_probe_valid_.store(true); }
    void InvalidateIdleReclaimProbe() noexcept {
        if (idle_probe_valid_.load()) {
            idle_probe_valid_.store(false);
        }
    }
    bool IsIdleReclaimProbeValid() const noexcept { return idle_probe_valid_.load(); }
    ErrorCode ProbeIdleReclaimKeys(RequestContext *request_context,
                                   IdleReclaimScan &scan,
                                   bool &has_keys,
                                   bool &complete) noexcept;

    // Returns async write path stats from async backend.
    MetaStorageBackend::AsyncWriteStats GetAsyncWriteStats() noexcept;

    // storage usage interfaces
    [[nodiscard]] std::uint64_t GetStorageUsage() const noexcept;
    [[nodiscard]] std::uint64_t GetStorageUsageByType(const DataStorageType &type) const noexcept;
    void SetStorageUsageByType(const DataStorageType &type, std::uint64_t value) noexcept;
    std::uint64_t AddStorageUsageByType(const DataStorageType &type, std::uint64_t value) noexcept;
    std::uint64_t SubStorageUsageByType(const DataStorageType &type, std::uint64_t value) noexcept;

private:
    void ConfigureBatchingAndPersistence(const MetaIndexerConfig &config);
    ErrorCode ConfigureHotRuntime(const std::string &instance_id,
                                  const std::shared_ptr<MetaIndexerConfig> &config) noexcept;
    class ScopedBatchLock;
    struct DeleteWatch;
    void InvalidateDeleteWatches(int32_t shard, KeyType key) noexcept;
    class MutationAdmission;

    Result ReadModifyWriteBlockImpl(RequestContext *request_context,
                                    const KeyVector &keys,
                                    const BlockIdsOnlyModifierFunc &ids_modifier,
                                    const AllLocationsModifierFunc &all_modifier,
                                    bool require_primary_agreement = false) noexcept;

    LocationResult ReadModifyWriteLocationImpl(RequestContext *request_context,
                                               const KeyVector &keys,
                                               const LocationIdsPerKey &location_ids,
                                               const LocationModifierFunc &modifier,
                                               bool adjust_reclaimed_key_count,
                                               bool track_created_key_count,
                                               bool fill_missing_cache,
                                               bool maintenance_no_touch,
                                               bool allow_whole_key_delete = true,
                                               LocationDeleteCheck delete_check = LocationDeleteCheck::kNone) noexcept;

private:
    int32_t GetMutexShardIndex(KeyType key) const noexcept;
    struct IndexBatch {
        std::vector<int32_t> shard_indices;
        std::vector<int32_t> global_indices;
    };
    size_t GetEffectiveBatchKeySize(bool is_write) const noexcept;
    std::vector<IndexBatch> MakeBatches(const KeyVector &keys) const noexcept;

    ErrorCode RecoverMetaData() noexcept;
    ErrorCode SaveMetaData() noexcept;
    void AdjustKeyCountMeta(const int32_t delta) noexcept;
    void AdjustLocationCountMeta(int64_t delta) noexcept;
    int32_t ProcessErrorCodes(const std::string &trace_id,
                              const std::vector<ErrorCode> &error_codes,
                              const std::vector<int32_t> &indexs,
                              const KeyVector &keys,
                              const std::string &op_name,
                              Result &result) const noexcept;
    void ProcessErrorResult(const std::string &trace_id,
                            const std::string &op_name,
                            const int32_t error_count,
                            const int32_t key_count,
                            Result &result) const noexcept;

    // ----- ReadModifyWrite helpers -----
    struct RmwStats {
        int64_t get_io_time_us = 0;
        int64_t upsert_io_time_us = 0;
        int64_t delete_io_time_us = 0;
        int64_t index_serialize_time_us = 0;
        int64_t index_deserialize_time_us = 0;
        bool has_index_deserialize = false;
        int64_t lock_wait_time_us = 0; // accumulated time waiting for shard locks
        int64_t lock_hold_time_us = 0; // accumulated time holding all shard locks in a batch
        int64_t async_enqueue_timeout_key_count = 0;
        int64_t async_enqueue_time_us = 0;
        int64_t cache_backend_upsert_time_us = 0;
        int64_t cache_backend_delete_time_us = 0;
        int64_t put_key_count = 0;    // brand-new keys created by upsert
        int64_t update_key_count = 0; // existing keys updated by upsert
        int64_t delete_key_count = 0; // keys deleted by whole-key delete
        // Per-key deltas aligned with the current write sub-batches.
        std::vector<int64_t> upsert_location_deltas;
        std::vector<int64_t> delete_location_counts;
    };
    // Returns {error_count, put_success_count}.
    std::pair<int32_t, int32_t> ExecuteRmwUpsert(const std::string &trace_id,
                                                 RequestContext *request_context,
                                                 BatchMetaData &upsert_batch,
                                                 const std::vector<int32_t> &put_global_indexs,
                                                 const KeyVector &all_keys,
                                                 RmwStats &stats,
                                                 Result &result,
                                                 bool preserve_existing_updates_when_full) noexcept;
    // Returns {error_count, delete_success_count}.
    std::pair<int32_t, int32_t> ExecuteRmwDelete(const std::string &trace_id,
                                                 RequestContext *request_context,
                                                 const BatchMetaData &delete_batch,
                                                 const KeyVector &all_keys,
                                                 RmwStats &stats,
                                                 Result &result,
                                                 bool maintenance_no_touch,
                                                 bool maintenance_write_local_primary,
                                                 bool allow_whole_key_delete = true) noexcept;
    void
    EmitRmwMetrics(MetricsCollector *metrics_collector, const RmwStats &stats, size_t total_key_count) const noexcept;

private:
    friend class MetaIndexerManager;

    std::shared_ptr<const InstanceInfo> instance_info_;
    // Immutable after successful manager publication; retained through Extract/Restore.
    bool manager_initialized_ = false;
    std::string initial_config_json_;
    // A promoted legacy copy must keep its peers' exact stream identity within the same baseline.
    struct LegacyRegistration {
        std::string group_id;
        std::string baseline_id;
        std::string fingerprint;
    };
    std::unique_ptr<const LegacyRegistration> legacy_registration_;
    std::vector<double> initial_histogram_boundaries_;
    std::vector<std::unique_ptr<std::mutex>> mutex_shards_;
    // One list head per shard. Nodes belong to in-flight pre-reads only.
    // All links and flags are protected by the corresponding shard mutex.
    std::vector<DeleteWatch *> delete_watches_;
    // Replication sources track whole mutations, including all batches and capture.
    // Independent keys use separate counters to reduce cache-line contention.
    static constexpr uint32_t kMutationPaused = uint32_t{1} << 31;
    struct alignas(64) MutationLane {
        std::atomic<uint32_t> state{0};
    };
    std::array<MutationLane, 16> mutation_lanes_;
    std::atomic<bool> track_mutations_{false};
    std::unique_ptr<MetaStorageBackendManager> backend_manager_;
    std::shared_ptr<QueryExecutor> query_executor_;

    std::atomic<int64_t> key_count_ = {0};
    // A single scanner owns the probe. Only the first overlapping write
    // needs to invalidate it, including batches already running at probe start.
    std::atomic<bool> idle_probe_valid_{false};
    std::atomic<int64_t> location_count_ = {0};
    int64_t last_persist_metadata_time_ = 0;
    int64_t persist_metadata_interval_time_ms_ = 0;
    size_t max_key_count_ = MetaIndexerConfig::kDefaultMaxKeyCount;
    size_t mutex_shard_mask_ = MetaIndexerConfig::kDefaultMutexShardNum - 1;
    uint64_t mutex_shard_hash_seed_ = 0;
    static constexpr size_t kDefaultLocalBatchKeySize = 64;
    size_t batch_key_size_ = MetaIndexerConfig::kDefaultBatchKeySize;
    size_t local_batch_key_size_ = kDefaultLocalBatchKeySize;
    std::string instance_id_;
    std::pair<std::string, std::string> storage_backend_config_;
    StorageUsageData storage_usage_data_;
};

} // namespace kv_cache_manager
