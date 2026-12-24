#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "src/master/meta/meta_storage_backend.h"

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

    // Runs on the writer thread immediately before DB::Write.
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

    ErrorCode SubmitMetadata(const FieldMap *fields) noexcept;
    std::vector<ErrorCode> Submit(WriteKind kind,
                                  RequestContext *request_context,
                                  const KeyVector &keys,
                                  const CacheLocationMapVector *locations,
                                  const PropertyMapVector *properties,
                                  const LocationIdsPerKey *location_ids,
                                  const std::vector<ErrorCode> *previous_error_codes,
                                  bool force_enqueue = false) noexcept;
};
} // namespace kv_cache_manager
