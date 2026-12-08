#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_set>
#include <vector>

#include "src/master/common/error_code.h"
#include "src/master/meta/cache_location.h"
#include "src/master/meta/meta_cache_base_backend.h"
#include "src/master/meta/meta_storage_backend.h"
#include "src/master/meta/types.h"

namespace kv_cache_manager {

class MetaStorageBackendConfig;
class RequestContext;
struct SingleLocationRmwScratch;

// Backend orchestrator with two modes (auto-selected at Init):
//   * Dual-backend: persistent (source-of-truth) + cache (hot cache).
//     Writes go persistent-first then cache; reads are cache-first,
//     falling back to persistent during Recover.
//     memory_primary makes Local the write primary after recovery. Reserved
//     persistent backends also use Local-first in Running so a WAL timeout
//     cannot leave the serving cache behind a write that completes later.
//   * Single-backend: persistent only (cache is null, no Recover).
//
// Callers must partition requests via MetaIndexer::MakeBatches and hold
// shard locks before invoking the manager.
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
                   std::unique_ptr<MetaCacheBaseBackend> injected_local,
                   const SharedLocationSpecName &simple_spec_name) noexcept;

    ErrorCode Open() noexcept;
    ErrorCode Close() noexcept;
    ErrorCode Retire() noexcept;
    // Metadata deletion is durable; retries must only release resources.
    bool IsRetiring() const noexcept { return retire_prepared_.load(std::memory_order_acquire); }

    RecoverState GetRecoverState() const noexcept { return recover_state_.load(std::memory_order_acquire); }
    // Reserved local-first persistence requires a complete recovered index.
    // Other backends retain their existing recovery and error semantics.
    ErrorCode GetHealth() const noexcept;

    // ----- Write APIs -----
    // Internal accounting follows the actual Local mutation independently of
    // WAL completion. Empty results retain the legacy returned-result contract.
    struct WriteOutcome {
        std::vector<ErrorCode> local_results;
        int32_t local_reclaimed_count = 0;
    };
    // Put / Upsert merge CacheLocations into batch.batch_properties in place.
    std::vector<ErrorCode>
    Put(RequestContext *request_context, BatchMetaData &batch, WriteOutcome *outcome = nullptr) noexcept;
    std::vector<ErrorCode>
    Upsert(RequestContext *request_context, BatchMetaData &batch, WriteOutcome *outcome = nullptr) noexcept;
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
    std::vector<ErrorCode>
    Delete(RequestContext *request_context, const KeyVector &keys, WriteOutcome *outcome = nullptr) noexcept;
    std::vector<ErrorCode> Delete(RequestContext *request_context,
                                  const KeyVector &keys,
                                  const LocationIdsPerKey &location_ids,
                                  int32_t &out_reclaimed_count,
                                  WriteOutcome *outcome = nullptr) noexcept;
    std::vector<ErrorCode> DeleteLocationsForMaintenance(RequestContext *request_context,
                                                         const KeyVector &keys,
                                                         const LocationIdsPerKey &location_ids,
                                                         int32_t &out_reclaimed_count,
                                                         bool local_primary,
                                                         WriteOutcome *outcome = nullptr) noexcept;
    ErrorCode
    TrimPersistentOrphans(RequestContext *request_context, const KeyVector &keys, KeyVector &out_trimmed_keys) noexcept;

    // ----- Read APIs -----
    std::vector<ErrorCode> GetLocationMapsForMaintenance(RequestContext *request_context,
                                                         const KeyVector &keys,
                                                         CacheLocationMapVector &out_locations) noexcept;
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
    // Scan the in-memory cache when dual-backend metadata is configured;
    // single-backend deployments scan their only persistent backend.
    ErrorCode ScanLocationsForMaintenance(RequestContext *request_context,
                                          const std::string &cursor,
                                          int64_t limit,
                                          MaintenanceScanBatch &out) noexcept;
    ErrorCode RandomSample(RequestContext *request_context, const int64_t count, KeyTypeVec &out_keys) noexcept;
    ErrorCode SampleReclaimKeys(RequestContext *request_context, const int64_t count, KeyTypeVec &out_keys) noexcept;
    ErrorCode SampleReclaimCandidates(RequestContext *request_context,
                                      int64_t count,
                                      ReclaimCandidateVector &out_candidates,
                                      bool require_read_success = false) noexcept;
    // Follow the same source selection as SampleReclaimCandidates: cached
    // metadata is complete only after recovery, not merely when configured.
    bool PreferSingleTaskReclaimSampling() const noexcept;
    // Apply the maintenance yield only to a complete Local reclaim source.
    size_t TouchKeysForMaintenance(const KeyTypeVec &keys) noexcept;

    ErrorCode PutMetaData(const FieldMap &field_maps) noexcept;
    ErrorCode GetMetaData(FieldMap &field_maps) noexcept;
    ErrorCode DeleteMetaData() noexcept;

    // Synchronously flush pending writes for the given keys to persistent storage.
    // Returns true on success, false on failure/timeout.
    bool Sync(const KeyVector &keys) noexcept;
    bool SyncAll() noexcept;
    // Capture once under the RMW shard fence for the deletion write order.
    // Cached maintenance reads always use hot, independently of this route.
    bool UseLocalPrimaryForMaintenance() const noexcept {
        return GetRecoverState() == RecoverState::kRunning && (memory_primary_ || UsesReservedLocalWrites());
    }
    bool SyncBeforeMaintenanceRead(const KeyVector &keys) noexcept { return cache_backend_ || Sync(keys); }
    bool IsMemoryPrimary() const noexcept { return memory_primary_; }
    bool HasCacheBackend() const noexcept { return cache_backend_ != nullptr; }

    // A persistent-only backend has no synchronous hot view that can expose an
    // accepted maintenance delete to the next same-key RMW. Conservatively
    // retain the trailing barrier there (it is a no-op for synchronous
    // backends). Cached mode updates the hot view under the shard fence and
    // preserves persistent write order, so it can unlock without that barrier.
    bool RequiresMaintenancePostDeleteSync() const noexcept { return cache_backend_ == nullptr; }

    // Returns async write stats from persistent backend.
    MetaStorageBackend::AsyncWriteStats GetAsyncWriteStats() noexcept;

    size_t GetMemUsage() const noexcept;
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
        // When true, mutate the cache before publishing the persistent backup.
        bool local_primary;
    };
    WriteRoute GetWriteRoute(bool local_primary) noexcept {
        local_primary = local_primary || UsesReservedLocalWrites();
        return {local_primary ? *cache_backend_ : *persistent_backend_,
                local_primary ? persistent_backend_.get() : cache_backend_.get(),
                local_primary};
    }
    bool UsesReservedLocalWrites() const noexcept {
        return cache_backend_ && persistent_backend_ && persistent_backend_->SupportsReservedWrite() &&
               GetRecoverState() == RecoverState::kRunning;
    }
    ErrorCode StorageHealth() const noexcept;
    ErrorCode ReserveLocalWrite(const WriteRoute &,
                                MetaWriteKind,
                                RequestContext *,
                                const KeyVector &,
                                const CacheLocationMapVector *,
                                const PropertyMapVector *,
                                const LocationIdsPerKey *,
                                std::unique_ptr<MetaWriteReservation> &,
                                bool require_persistence = false) noexcept;
    std::vector<ErrorCode> PublishLocalWrite(std::unique_ptr<MetaWriteReservation> &,
                                             MetaWriteKind,
                                             const KeyVector &,
                                             const std::vector<ErrorCode> &) noexcept;
    std::atomic<ErrorCode> persistence_error_{EC_OK};
    std::vector<ErrorCode>
    WritePrimary(RequestContext *request_context, BatchMetaData &batch, const WriteRoute &route, bool replace) noexcept;
    void AsyncRecoverTask() noexcept;
    int64_t BackfillKeysToCache(const KeyTypeVec &keys,
                                const CacheLocationMapVector &locations,
                                const PropertyMapVector &properties,
                                const std::vector<ErrorCode> &get_error_codes,
                                // Reports whether every source entry and
                                // conditional cache write completed safely.
                                bool *out_success = nullptr) noexcept;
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
                                  const std::vector<ErrorCode> &delete_results,
                                  int32_t *out_local_reclaimed_count = nullptr,
                                  const std::vector<ErrorCode> *completion_results = nullptr) noexcept;
    std::string instance_id_;
    std::unique_ptr<MetaStorageBackend> persistent_backend_;
    std::unique_ptr<MetaCacheBaseBackend> cache_backend_;
    bool memory_primary_ = false;
    bool force_deleting_async_enqueue_ = true;

    std::atomic<RecoverState> recover_state_{RecoverState::kRecover};
    std::atomic<bool> is_closed_{false};
    std::thread recover_thread_;
    // Serializes lifecycle transitions and prevents assigning a second
    // recovery thread over an already-joinable std::thread (which would call
    // std::terminate even though Open() is noexcept).
    mutable std::mutex lifecycle_mutex_;
    bool opened_ = false;
    std::atomic<bool> retire_prepared_{false};

    mutable std::mutex deleted_keys_mutex_;
    std::unordered_set<KeyType> deleted_keys_;
};

} // namespace kv_cache_manager
