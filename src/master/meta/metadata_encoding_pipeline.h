#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "src/master/meta/cache_location.h"
#include "src/master/meta/meta_storage_backend.h"
#include "src/master/meta/metadata_replication.h"

namespace kv_cache_manager {

class MetaRocksBackend;

// Submitted locations follow the same publication contract as async Redis:
// their contents remain immutable after submission. Maps and properties are owned.
class MetadataEncodingPipeline {
public:
    struct Options {
        size_t max_records = 102400;
        size_t max_bytes = 64u << 20;
        uint32_t lane_count = 1;
        uint32_t worker_count = 1;
        uint64_t sync_timeout_ms = 30000;
        bool force_enqueue = true;
        bool best_effort_backup = false;
    };

    MetadataEncodingPipeline(std::string instance_id, MetaRocksBackend *rocks, Options options);
    ~MetadataEncodingPipeline();
    MetadataEncodingPipeline(const MetadataEncodingPipeline &) = delete;
    MetadataEncodingPipeline &operator=(const MetadataEncodingPipeline &) = delete;

    ErrorCode Open() noexcept;
    ErrorCode Close() noexcept;
    std::vector<ErrorCode> Submit(MetadataMutationKind kind,
                                  const KeyVector &keys,
                                  const CacheLocationMapVector *locations,
                                  const PropertyMapVector *properties,
                                  const LocationIdsPerKey *location_ids,
                                  const std::vector<ErrorCode> &previous,
                                  const std::vector<size_t> &must_persist_indices,
                                  std::shared_ptr<MetadataMutationObserver> observer) noexcept;
    // RMW keeps keys and admission indices. Eligible maps may be moved even if enqueue subsequently fails.
    std::vector<ErrorCode> SubmitUpsert(BatchMetaData &batch,
                                        const std::vector<ErrorCode> &previous,
                                        const std::vector<size_t> &must_persist_indices,
                                        std::shared_ptr<MetadataMutationObserver> observer) noexcept;
    std::vector<ErrorCode> SubmitDiskDeletes(const KeyVector &keys) noexcept;
    bool Drain() noexcept;
    bool IsReplicationDrained() const noexcept;
    bool Sync(const KeyVector &keys) noexcept;
    bool SyncAll() noexcept;
    size_t GetMemUsage() const noexcept;
    MetaStorageBackend::AsyncWriteStats GetAsyncWriteStats() noexcept;
    void SetBeforeEncodeHookForTesting(std::function<void()> hook);

private:
    std::vector<ErrorCode> SubmitImpl(MetadataMutationKind kind,
                                      const KeyVector &keys,
                                      const CacheLocationMapVector *locations,
                                      const PropertyMapVector *properties,
                                      const LocationIdsPerKey *location_ids,
                                      const std::vector<ErrorCode> &previous,
                                      const std::vector<size_t> &must_persist_indices,
                                      std::shared_ptr<MetadataMutationObserver> observer,
                                      bool replicate,
                                      BatchMetaData *consume = nullptr) noexcept;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace kv_cache_manager
