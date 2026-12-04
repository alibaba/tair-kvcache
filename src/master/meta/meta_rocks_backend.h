#pragma once

#include <functional>
#include <memory>
#include <string>

#include "src/master/meta/meta_storage_backend.h"
#include "src/master/meta/utils.h"

namespace kv_cache_manager {
// Disk-only secondary. The existing local backend remains the online index.
// Queue admission precedes local publication; every published batch uses sync WAL.
class MetaRocksBackend : public MetaStorageBackend {
public:
    MetaRocksBackend();
    explicit MetaRocksBackend(RedisLocationCodec codec);
    ~MetaRocksBackend() override;
    std::string GetStorageType() noexcept override;
    size_t GetMemUsage() const noexcept override;
    int64_t GetOldestAccessTime() const noexcept override { return INT64_MAX; }
    ErrorCode GetHealth() const noexcept override;
    bool SupportsReservedWrite() const noexcept override { return true; }
    ErrorCode Init(const std::string &, const std::shared_ptr<MetaStorageBackendConfig> &) noexcept override;
    ErrorCode Open() noexcept override;
    ErrorCode Close() noexcept override;
    ErrorCode ReserveWrite(MetaWriteKind,
                           RequestContext *,
                           const KeyVector &,
                           const CacheLocationMapVector *,
                           const PropertyMapVector *,
                           const LocationIdsPerKey *,
                           std::unique_ptr<MetaWriteReservation> *) noexcept override;
    std::vector<ErrorCode> Put(RequestContext *,
                               const KeyVector &,
                               const CacheLocationMapVector &,
                               const PropertyMapVector &) noexcept override;
    std::vector<ErrorCode> Put(RequestContext *,
                               const KeyVector &,
                               const CacheLocationMapVector &,
                               const PropertyMapVector &,
                               const std::vector<ErrorCode> &) noexcept override;
    std::vector<ErrorCode> Upsert(RequestContext *,
                                  const KeyVector &,
                                  const CacheLocationMapVector &,
                                  const PropertyMapVector &) noexcept override;
    std::vector<ErrorCode> Upsert(RequestContext *,
                                  const KeyVector &,
                                  const CacheLocationMapVector &,
                                  const PropertyMapVector &,
                                  const std::vector<ErrorCode> &) noexcept override;
    std::vector<ErrorCode> ForceUpsert(RequestContext *,
                                       const KeyVector &,
                                       const CacheLocationMapVector &,
                                       const PropertyMapVector &) noexcept override;
    std::vector<ErrorCode> Delete(RequestContext *, const KeyVector &) noexcept override;
    std::vector<ErrorCode>
    Delete(RequestContext *, const KeyVector &, const std::vector<ErrorCode> &) noexcept override;
    std::vector<ErrorCode> ForceDelete(RequestContext *, const KeyVector &) noexcept override;
    std::vector<ErrorCode>
    DeleteLocations(RequestContext *, const KeyVector &, const LocationIdsPerKey &) noexcept override;
    std::vector<ErrorCode> DeleteLocations(RequestContext *,
                                           const KeyVector &,
                                           const LocationIdsPerKey &,
                                           const std::vector<ErrorCode> &) noexcept override;
    std::vector<ErrorCode>
    Get(RequestContext *, const KeyVector &, CacheLocationMapVector &, PropertyMapVector &) noexcept override;
    std::vector<ErrorCode>
    GetLocations(RequestContext *, const KeyVector &, CacheLocationMapVector &) noexcept override;
    std::vector<std::vector<ErrorCode>>
    GetLocations(RequestContext *, const KeyVector &, const LocationIdsPerKey &, LocationsPerKey &) noexcept override;
    std::vector<ErrorCode> GetLocationIds(RequestContext *, const KeyVector &, LocationIdsPerKey &) noexcept override;
    std::vector<ErrorCode> GetProperties(RequestContext *,
                                         const KeyVector &,
                                         const std::vector<std::string> &,
                                         PropertyMapVector &) noexcept override;
    std::vector<ErrorCode> Exists(RequestContext *, const KeyVector &, std::vector<bool> &) noexcept override;
    std::vector<ErrorCode> ExistsLocation(RequestContext *, const KeyVector &, std::vector<bool> &) noexcept override;
    ErrorCode ListKeys(RequestContext *, const std::string &, int64_t, std::string &, KeyVector &) noexcept override;
    ErrorCode ScanLocationsForMaintenance(RequestContext *,
                                          const std::string &,
                                          int64_t,
                                          MaintenanceScanBatch &) noexcept override;
    ErrorCode RandomSample(RequestContext *, int64_t, KeyVector &) noexcept override;
    ErrorCode SampleReclaimKeys(RequestContext *, int64_t, KeyVector &) noexcept override;
    ErrorCode
    SampleReclaimCandidates(RequestContext *, int64_t, ReclaimCandidateVector &, bool = false) noexcept override;
    ErrorCode PutMetaData(const FieldMap &) noexcept override;
    ErrorCode GetMetaData(FieldMap &) noexcept override;
    ErrorCode DeleteMetaData() noexcept override;
    bool Sync(const KeyVector &) noexcept override;
    bool SyncAll() noexcept override;
    AsyncWriteStats GetAsyncWriteStats() noexcept override;
    // Used only by isolated storage tests; invoked by the writer before DB::Write.
    void SetBeforeWriteHookForTesting(std::function<ErrorCode()> hook);

private:
    ErrorCode SubmitMetadata(const FieldMap *) noexcept;
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::vector<ErrorCode> Submit(MetaWriteKind,
                                  RequestContext *,
                                  const KeyVector &,
                                  const CacheLocationMapVector *,
                                  const PropertyMapVector *,
                                  const LocationIdsPerKey *,
                                  const std::vector<ErrorCode> *) noexcept;
};
} // namespace kv_cache_manager
