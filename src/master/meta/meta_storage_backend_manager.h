#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <shared_mutex>
#include <string>
#include <unordered_set>
#include <vector>

#include "src/master/common/error_code.h"
#include "src/master/meta/cache_location.h"
#include "src/master/meta/meta_async_recoverer.h"
#include "src/master/meta/meta_cache_base_backend.h"
#include "src/master/meta/meta_rocks_backend.h"
#include "src/master/meta/meta_storage_backend.h"
#include "src/master/meta/metadata_replication.h"
#include "src/master/meta/types.h"

namespace kv_cache_manager {

class MetaStorageBackendConfig;
class MetaCacheBudget;
class RequestContext;
struct SingleLocationRmwScratch;
class MetadataEncodingPipeline;
struct MetadataStoreRuntime;
struct MetadataCheckpoint;

// Backend orchestrator with two modes (auto-selected at Init):
//   * Dual-backend: persistent (source-of-truth) + cache (hot cache).
//     Writes go persistent-first then cache; reads are cache-first,
//     falling back to persistent during Recover.
//     memory_primary keeps that write order during Recover, then makes local
//     the ordinary-write primary after recovery; Redis remains the recovery
//     source and backup.
//   * Single-backend: persistent only (cache is null, no Recover).
//
// MetaIndexer partitions mutations via MakeBatches and holds the shard
// locks through each update. Running cached delete admission may Sync and
// read persistent targets outside those locks. It must revalidate the shard
// generations and hot targets under lock before using that snapshot.
class MetaStorageBackendManager {
public:
    enum class RecoverState {
        kRecover,
        kRunning,
    };

    MetaStorageBackendManager() = default;
    ~MetaStorageBackendManager();

    ErrorCode Init(const std::string &instance_id, const std::shared_ptr<MetaStorageBackendConfig> &config) noexcept;
    // Injected local serves as the sole backend for local, or the hot layer for cached.
    ErrorCode Init(const std::string &instance_id,
                   const std::shared_ptr<MetaStorageBackendConfig> &config,
                   std::unique_ptr<MetaCacheBaseBackend> injected_local) noexcept;

    ErrorCode Open() noexcept;
    ErrorCode Close() noexcept;

    // Internal ownership transfer; the caller separately establishes leader authority.
    ErrorCode AdoptHotRuntime(MetadataStoreRuntime &runtime,
                              const std::shared_ptr<MetaCacheBudget> &budget = nullptr) noexcept;

    RecoverState GetRecoverState() const noexcept { return recover_state_.load(std::memory_order_acquire); }

    ErrorCode SetMutationObserver(std::shared_ptr<MetadataMutationObserver> observer) noexcept;
    bool ReplicationEncodingDrained() const noexcept;
    ErrorCode GetReplicationLaneCount(uint32_t &out) const noexcept;
    ErrorCode PrepareReplicationBaseline(const std::string &history_id, uint32_t &lane_count) noexcept;
    ErrorCode CreateCheckpoint(const std::string &directory, MetadataCheckpoint &out) noexcept;
    void RecordRecoveryOrigin(const MetadataReplicationOrigin &origin) noexcept;

    // ----- Write APIs -----
    // Put / Upsert merge CacheLocations into batch.batch_properties in place.
    std::vector<ErrorCode> Put(RequestContext *request_context, BatchMetaData &batch) noexcept;
    std::vector<ErrorCode> Upsert(RequestContext *request_context, BatchMetaData &batch) noexcept;
    ErrorCode CompareAndUpsertLocations(RequestContext *request_context,
                                        KeyType key,
                                        const CacheLocationMap &expected,
                                        const CacheLocationMap &replacement) noexcept;
    std::vector<ErrorCode> UpsertSingleLocations(RequestContext *request_context,
                                                 const KeyVector &keys,
                                                 const LocationIdRefVector &location_ids,
                                                 const CacheLocationVector &locations) noexcept;
    void PrepareSingleLocationRmwScratch(size_t max_count, SingleLocationRmwScratch &scratch) noexcept;
    void UpsertSingleLocationsInto(RequestContext *request_context,
                                   const KeyVector &keys,
                                   const LocationIdRefVector &location_ids,
                                   const CacheLocationVector &locations,
                                   std::vector<ErrorCode> &out_results,
                                   SingleLocationRmwScratch &scratch) noexcept;
    void UpsertSingleLocationsUsingRetainedHandlesInto(RequestContext *request_context,
                                                       const KeyVector &keys,
                                                       const LocationIdRefVector &location_ids,
                                                       CacheLocationVector &locations,
                                                       const std::vector<size_t> &read_indices,
                                                       std::vector<ErrorCode> &out_results,
                                                       SingleLocationRmwScratch &scratch) noexcept;
    std::vector<ErrorCode> Delete(RequestContext *request_context, const KeyVector &keys) noexcept;
    std::vector<ErrorCode> Delete(RequestContext *request_context,
                                  const KeyVector &keys,
                                  const LocationIdsPerKey &location_ids,
                                  int32_t &out_reclaimed_count) noexcept;
    std::vector<ErrorCode> DeleteLocationsForMaintenance(RequestContext *request_context,
                                                         const KeyVector &keys,
                                                         const LocationIdsPerKey &location_ids,
                                                         int32_t &out_reclaimed_count,
                                                         bool local_primary,
                                                         bool allow_whole_key_delete = true) noexcept;
    std::pair<ErrorCode, bool>
    RetireLocationTombstone(RequestContext *request_context, KeyType key, const CacheLocation &expected) noexcept;
    ErrorCode
    TrimPersistentOrphans(RequestContext *request_context, const KeyVector &keys, KeyVector &out_trimmed_keys) noexcept;

    // ----- Read APIs -----
    std::vector<ErrorCode> GetLocationMapsForMaintenance(RequestContext *request_context,
                                                         const KeyVector &keys,
                                                         CacheLocationMapVector &out_locations,
                                                         bool allow_recover_fallback = true) noexcept;
    std::vector<ErrorCode> Get(RequestContext *request_context,
                               const KeyVector &keys,
                               CacheLocationMapVector &out_locations,
                               PropertyMapVector &out_properties) noexcept;
    std::vector<ErrorCode> GetLocations(RequestContext *request_context,
                                        const KeyVector &keys,
                                        CacheLocationMapVector &out_location_maps) noexcept;
    std::vector<ErrorCode>
    GetLocationValues(RequestContext *request_context, const KeyVector &keys, LocationsPerKey &out_locations) noexcept;
    std::vector<ErrorCode> GetLocationValuesCompact(RequestContext *request_context,
                                                    const KeyType *keys,
                                                    size_t key_count,
                                                    CompactLocationsPerKey &out_locations) noexcept;
    // Read the runtime authority (local in memory-primary mode), without
    // updating its access/LRU state, for maintenance admission.
    std::vector<ErrorCode> GetLocationsFromPrimary(RequestContext *request_context,
                                                   const KeyVector &keys,
                                                   CacheLocationMapVector &out_location_maps) noexcept;
    std::vector<std::vector<ErrorCode>> GetLocationsFromPrimary(RequestContext *request_context,
                                                                const KeyVector &keys,
                                                                const LocationIdsPerKey &location_ids,
                                                                LocationsPerKey &out_locations) noexcept;
    // Fill missing keys completely during Recover before an ordinary GC RMW.
    // Existing hot keys are never overwritten; Running never falls back.
    // The caller must hold the corresponding shard locks and reread hot after
    // this call before authorizing a conditional mutation.
    std::vector<ErrorCode> EnsureCacheForGc(RequestContext *request_context, const KeyVector &keys) noexcept;
    std::vector<std::vector<ErrorCode>> GetLocations(RequestContext *request_context,
                                                     const KeyVector &keys,
                                                     const LocationIdsPerKey &location_ids,
                                                     LocationsPerKey &out_locations) noexcept;
    std::vector<std::vector<ErrorCode>> GetLocationsForMaintenance(RequestContext *request_context,
                                                                   const KeyVector &keys,
                                                                   const LocationIdsPerKey &location_ids,
                                                                   LocationsPerKey &out_locations) noexcept;
    std::vector<std::vector<ErrorCode>> GetLocationsWithKeyStatus(RequestContext *request_context,
                                                                  const KeyVector &keys,
                                                                  const LocationIdsPerKey &location_ids,
                                                                  LocationsPerKey &out_locations,
                                                                  std::vector<ErrorCode> &out_key_error_codes) noexcept;
    std::vector<ErrorCode> GetSingleLocationsWithKeyStatus(RequestContext *request_context,
                                                           const KeyVector &keys,
                                                           const LocationIdRefVector &location_ids,
                                                           CacheLocationVector &out_locations,
                                                           std::vector<ErrorCode> &out_key_error_codes) noexcept;
    void GetSingleLocationsWithKeyStatusInto(RequestContext *request_context,
                                             const KeyVector &keys,
                                             const LocationIdRefVector &location_ids,
                                             CacheLocationVector &out_locations,
                                             std::vector<ErrorCode> &out_key_error_codes,
                                             std::vector<ErrorCode> &out_results,
                                             SingleLocationRmwScratch &scratch,
                                             bool retain_handles = false) noexcept;
    void GetSingleLocationViewsWithKeyStatusInto(RequestContext *request_context,
                                                 const KeyVector &keys,
                                                 const LocationIdRefVector &location_ids,
                                                 CacheLocationViewVector &out_locations,
                                                 std::vector<ErrorCode> &out_key_error_codes,
                                                 std::vector<ErrorCode> &out_results,
                                                 SingleLocationRmwScratch &scratch) noexcept;
    std::vector<ErrorCode> GetLocationIds(RequestContext *request_context,
                                          const KeyVector &keys,
                                          LocationIdsPerKey &out_location_ids) noexcept;
    std::vector<ErrorCode> GetProperties(RequestContext *request_context,
                                         const KeyVector &keys,
                                         const std::vector<std::string> &field_names,
                                         PropertyMapVector &out_properties) noexcept;
    std::vector<ErrorCode>
    Exists(RequestContext *request_context, const KeyVector &keys, std::vector<bool> &out_is_exist_vec) noexcept;

    // ----- Cross-batch APIs (no shard locks) -----
    // Continuation cursors are opaque and retain their source backend in dual-backend mode.
    ErrorCode ListKeys(RequestContext *request_context,
                       const std::string &cursor,
                       const int64_t limit,
                       std::string &out_next_cursor,
                       KeyTypeVec &out_keys) noexcept;
    ErrorCode ListPersistentKeys(RequestContext *request_context,
                                 const std::string &cursor,
                                 int64_t limit,
                                 std::string &out_next_cursor,
                                 KeyTypeVec &out_keys) noexcept;
    ErrorCode ProbeIdleReclaimKeys(RequestContext *request_context,
                                   IdleReclaimScan &scan,
                                   bool &has_keys,
                                   bool &complete) noexcept;
    // Scan the in-memory cache when dual-backend metadata is configured;
    // single-backend deployments scan their only persistent backend.
    ErrorCode ScanLocationsForMaintenance(RequestContext *request_context,
                                          const std::string &cursor,
                                          int64_t limit,
                                          MaintenanceScanBatch &out) noexcept;
    ErrorCode ScanPersistentLocationsForRecovery(RequestContext *request_context,
                                                 const std::string &cursor,
                                                 int64_t limit,
                                                 MaintenanceScanBatch &out) noexcept;
    ErrorCode RandomSample(RequestContext *request_context, const int64_t count, KeyTypeVec &out_keys) noexcept;
    ErrorCode SampleReclaimKeys(RequestContext *request_context, const int64_t count, KeyTypeVec &out_keys) noexcept;
    ErrorCode SampleReclaimCandidates(RequestContext *request_context,
                                      int64_t count,
                                      ReclaimCandidateVector &out_candidates,
                                      bool require_read_success = false,
                                      bool index_only = false) noexcept;
    ErrorCode SamplePersistentReclaimCandidates(RequestContext *request_context,
                                                int64_t count,
                                                ReclaimCandidateVector &out_candidates,
                                                bool require_read_success = false) noexcept;
    // During recovery only index reclamation samples the incomplete local cache.
    bool PreferSingleTaskReclaimSampling(bool index_only = false) const noexcept;
    // Apply the maintenance yield only to the local sampling source.
    size_t TouchKeysForMaintenance(const KeyTypeVec &keys, bool index_only = false) noexcept;

    ErrorCode PutMetaData(const FieldMap &field_maps) noexcept;
    ErrorCode GetMetaData(FieldMap &field_maps) noexcept;
    ErrorCode DeleteMetaData() noexcept;

    // Synchronously flush pending writes for the given keys to persistent storage.
    // Returns true on success, false on failure/timeout.
    bool Sync(const KeyVector &keys) noexcept;
    // A diskless hot standby can drain memory work, but cannot authorize freeing physical storage.
    bool CanSyncBeforeRelease() const noexcept { return !hot_best_effort_backup_; }
    bool ShouldDeferRollbackSync() const noexcept { return replication_rocks_ && CanSyncBeforeRelease(); }
    // Fence concurrent mutations of these IDs, or use IDs retired by the failed write attempt.
    // An async barrier alone cannot prove that an earlier failed/dropped delete persisted.
    // The optional output identifies rows safe to release even when other rows failed.
    bool SyncDeletedLocations(RequestContext *request_context,
                              const KeyVector &keys,
                              const LocationIdsPerKey &location_ids,
                              std::vector<bool> *confirmed_by_key = nullptr) noexcept;
    bool SyncAll() noexcept;
    // Capture once under the RMW shard fence for the deletion write order.
    // Cached maintenance reads always use hot, independently of this route.
    bool UseLocalPrimaryForMaintenance() const noexcept {
        return memory_primary_ && GetRecoverState() == RecoverState::kRunning;
    }
    bool SyncBeforeMaintenanceRead(const KeyVector &keys) noexcept { return cache_backend_ || Sync(keys); }
    bool IsMemoryPrimary() const noexcept { return memory_primary_; }
    bool HasCacheBackend() const noexcept { return cache_backend_ != nullptr; }
    bool HasCachedAsyncRedisPrimary() const noexcept;
    bool HasSyncRemoteWrites() const noexcept {
        return persistent_backend_ && persistent_backend_->HasSyncPersistentWrites();
    }

    // A persistent-only backend has no synchronous hot view that can expose an
    // accepted maintenance delete to the next same-key RMW. Conservatively
    // retain the trailing barrier there (it is a no-op for synchronous
    // backends). Cached mode updates the hot view under the shard fence and
    // preserves persistent write order, so it can unlock without that barrier.
    bool RequiresMaintenancePostDeleteSync() const noexcept { return cache_backend_ == nullptr; }

    // Returns async write stats from persistent backend.
    MetaStorageBackend::AsyncWriteStats GetAsyncWriteStats() noexcept;
    bool GetRocksStorageStats(MetaRocksBackend::StorageStats &out) const noexcept;

    size_t GetMemUsage() const noexcept;
    bool RecoveredReporter(DataStorageType type, const std::string &host) const;
    bool EstimateRecoveryGrowth(RequestContext *request_context,
                                const KeyVector &keys,
                                const CacheLocationMapVector &locations,
                                size_t &growth) const noexcept;
    // Current local view, including partial recovery; never queries persistent key counts.
    int64_t GetOldestAccessTime() const noexcept;

    // Set revisit interval histogram for cache backend (optional, for metrics tracking).
    void SetRevisitHistogram(std::shared_ptr<RevisitIntervalHistogram> histogram);

    // Only the single local backend is safe and useful to fan out: its cache
    // and items are independently sharded/locked and it ignores RequestContext.
    // Redis and cached modes retain their existing batched request semantics.
    bool SupportsConcurrentLocationValueReads() const noexcept;
    bool SupportsSingleLocationRmw() const noexcept;
    bool GetPureLocalCacheHashSeed(uint32_t &out_hash_seed) const noexcept;

private:
    struct WriteRoute {
        MetaStorageBackend &primary;
        MetaStorageBackend *secondary;
        // When true, the local primary result is authoritative; the persistent
        // secondary is a best-effort backup whose result does not fail the operation.
        bool local_primary;
    };
    WriteRoute GetWriteRoute(bool local_primary) noexcept {
        return {local_primary ? *cache_backend_ : *persistent_backend_,
                local_primary ? persistent_backend_.get() : cache_backend_.get(),
                local_primary};
    }
    std::vector<ErrorCode>
    WritePrimary(RequestContext *request_context, BatchMetaData &batch, const WriteRoute &route, bool replace) noexcept;
    std::vector<ErrorCode> FinishUpsert(RequestContext *request_context,
                                        BatchMetaData &batch,
                                        const WriteRoute &route,
                                        std::vector<ErrorCode> primary_results) noexcept;
    std::unique_ptr<MetaAsyncRecoverer> CreateRecoverer();
    void OnRecoverComplete() noexcept;
    int64_t BackfillKeysToCache(const KeyTypeVec &keys,
                                const CacheLocationMapVector &locations,
                                const PropertyMapVector &properties,
                                const std::vector<ErrorCode> &get_error_codes,
                                int64_t max_locations_per_key,
                                int64_t max_key_shard_percent,
                                int64_t &out_skipped_dirty_keys,
                                bool &out_success) noexcept;
    // Fill missing keys from persistent into cache during Recover. Returns
    // false when a backend violates the positional response contract or the
    // full pre-update value cannot be made available safely.
    bool EnsureKeyInCache(RequestContext *request_context,
                          const KeyTypeVec &keys,
                          std::vector<ErrorCode> *out_results = nullptr) noexcept;
    // Input contains only whole-key cache misses. Deleted keys remain logical
    // misses during Recover; after Running no cache miss may fall back at all.
    void FilterRecoverFallbackKeys(KeyTypeVec &keys, std::vector<size_t> &indices) const noexcept;
    void RecordRecoverDeletedKeys(const KeyVector &keys, const std::vector<ErrorCode> &results) noexcept;
    // Delete keys that have no remaining location fields. Returns reclaimed count.
    int32_t MaybeReclaimEmptyKeys(RequestContext *request_context,
                                  const KeyVector &keys,
                                  const std::vector<ErrorCode> &delete_results) noexcept;
    std::optional<std::vector<ErrorCode>> SubmitMutation(MetadataMutationKind kind,
                                                         const KeyVector &keys,
                                                         const CacheLocationMapVector *locations,
                                                         const PropertyMapVector *properties,
                                                         const LocationIdsPerKey *location_ids,
                                                         const std::vector<ErrorCode> &results,
                                                         bool local_primary,
                                                         const std::vector<size_t> &force_indices = {}) noexcept;
    void RecordRecoveredReporters(const CacheLocationMapVector &locations, const std::vector<ErrorCode> &results);
    // Per instance, one entry per reporter, independent of key count. No live ADD grants recovery.
    mutable std::mutex recovered_reporters_mutex_;
    std::set<std::pair<DataStorageType, std::string>> recovered_reporters_;
    std::string instance_id_;
    std::unique_ptr<MetaStorageBackend> persistent_backend_;
    std::unique_ptr<MetaCacheBaseBackend> cache_backend_;
    bool memory_primary_ = false;
    bool hot_best_effort_backup_ = false;
    bool force_deleting_async_enqueue_ = true;
    bool replication_rocks_ = false;
    uint32_t replication_lane_count_ = 1;
    uint64_t replication_sync_timeout_ms_ = 30000;
    std::shared_ptr<MetadataEncodingPipeline> encoding_pipeline_;
    std::shared_ptr<MetadataMutationObserver> mutation_observer_;
    std::atomic<bool> mutation_observer_enabled_{false};

    std::atomic<RecoverState> recover_state_{RecoverState::kRecover};
    std::shared_ptr<MetaCacheBudget> cache_budget_;
    int32_t recover_pool_cap_ = INT32_MAX;
    std::unique_ptr<MetaAsyncRecoverer> recoverer_;
    mutable std::mutex lifecycle_mutex_;
    bool opened_ = false;

    mutable std::shared_mutex deleted_keys_mutex_;
    std::unordered_set<KeyType> deleted_keys_;
};

} // namespace kv_cache_manager
