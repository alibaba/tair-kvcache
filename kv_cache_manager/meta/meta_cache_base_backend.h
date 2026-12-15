#pragma once

#include "kv_cache_manager/meta/meta_storage_backend.h"

namespace kv_cache_manager {

// Intermediate base class for cache-type backends (e.g. MetaLocalBackend).
// Cache-only capabilities stay here; common conditional writes are declared
// by MetaStorageBackend so either physical backend can be the second stage.
class MetaCacheBaseBackend : public MetaStorageBackend {
public:
    ~MetaCacheBaseBackend() override = default;

    // Check estimated local metadata growth before persistent writes; no reservation.
    virtual ErrorCode CheckWriteCapacity(KeyType /*key*/,
                                         const CacheLocationMap & /*locations*/,
                                         const PropertyMap & /*properties*/,
                                         bool /*replace*/) noexcept {
        return EC_OK;
    }

    virtual size_t GetMaxEntrySize() const noexcept { return 0; }

    virtual bool EstimateEntrySize(const CacheLocationMap & /*locations*/,
                                   const PropertyMap & /*properties*/,
                                   size_t &out_entry_bytes) const noexcept {
        out_entry_bytes = 0;
        return false;
    }

    // Bring base-class write overloads into scope (without previous_error_codes).
    using MetaStorageBackend::Delete;
    using MetaStorageBackend::DeleteLocations;
    using MetaStorageBackend::GetLocationsForMaintenance;
    using MetaStorageBackend::Put;
    using MetaStorageBackend::Upsert;

    virtual std::vector<ErrorCode> GetLocationsForMaintenance(RequestContext *request_context,
                                                              const KeyTypeVec &keys,
                                                              CacheLocationMapVector &out_locations) noexcept = 0;

    // Reads current access timestamps from the hot cache without marking the
    // keys as hits, updating revisit metrics, or changing LRU positions.
    // EC_NOENT means the caller may fall back to the persistent layer.
    virtual std::vector<ErrorCode>
    GetLastAccessTimesForMaintenance(RequestContext *request_context,
                                     const KeyTypeVec &keys,
                                     std::vector<int64_t> &out_last_access_times) noexcept = 0;

    // 写入 locations + properties，仅当 key 在 cache 中不存在时才写入。
    // 若 key 已存在，返回 EC_OK 且不修改已有数据（幂等）。
    // @param request_context    请求上下文；可为 nullptr
    // @param keys               待写入的 key 列表
    // @param locations          每个 key 的 CacheLocationMap
    // @param properties         每个 key 的 PropertyMap
    // @return 每个 key 的错误码：
    //   - EC_OK:    写入成功或 key 已存在（均视为成功）
    //   - EC_ERROR: 写入失败
    virtual std::vector<ErrorCode> PutIfAbsent(RequestContext *request_context,
                                               const KeyTypeVec &keys,
                                               const CacheLocationMapVector &locations,
                                               const PropertyMapVector &properties) noexcept = 0;

    // Conditional PutIfAbsent remains cache-specific.
    // For each key:
    //   - If previous_error_codes[i] != EC_OK → skip, return previous_error_codes[i]
    //   - Otherwise → perform the write normally

    virtual std::vector<ErrorCode> PutIfAbsent(RequestContext *request_context,
                                               const KeyTypeVec &keys,
                                               const CacheLocationMapVector &locations,
                                               const PropertyMapVector &properties,
                                               const std::vector<ErrorCode> &previous_error_codes) noexcept = 0;

protected:
    static size_t PerShardCapacity(size_t capacity, size_t num_shards) noexcept {
        return capacity / num_shards + (capacity % num_shards != 0);
    }
};

} // namespace kv_cache_manager
