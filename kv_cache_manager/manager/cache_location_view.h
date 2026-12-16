#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kv_cache_manager/data_storage/common_define.h"
#include "kv_cache_manager/meta/cache_location.h"
#include "kv_cache_manager/meta/types.h"

namespace kv_cache_manager {

class CacheLocationView {
public:
    explicit CacheLocationView(const CacheLocation &cache_location) : cache_location_(cache_location) {}
    inline DataStorageType type() const { return cache_location_.type(); }
    inline std::string_view cache_key_meta() const { return cache_location_.cache_key_meta(); }
    inline int32_t spec_size() const { return cache_location_.spec_size(); }
    size_t SpecCount() const { return cache_location_.SpecCount(); }
    bool HasSpecs() const { return cache_location_.HasSpecs(); }
    const std::string &SpecName(size_t index) const { return cache_location_.SpecName(index); }
    std::string SpecUriString(size_t index) const { return cache_location_.SpecUriString(index); }
    void AppendSpecUri(size_t index, std::string &out) const { cache_location_.AppendSpecUri(index, out); }
    bool HasSpecChecksum(size_t index) const { return cache_location_.HasSpecChecksum(index); }
    std::string_view SpecChecksum(size_t index) const { return cache_location_.SpecChecksum(index); }

private:
    const CacheLocation &cache_location_;
};

class CacheLocationTransformer {
public:
    CacheLocationView operator()(const CacheLocation &cache_location) const;
};
using CacheLocationViewVec = std::vector<CacheLocationView>;

class CacheLocationViewVecWrapper {
public:
    CacheLocationViewVecWrapper();
    CacheLocationViewVecWrapper(CacheLocationViewVecWrapper &&other);
    explicit CacheLocationViewVecWrapper(CacheLocationVector &&raw_cache_locations);
    inline const CacheLocationViewVec &cache_locations_view() const { return cache_locations_view_; }

private:
    CacheLocationViewVec cache_locations_view_;
    CacheLocationVector raw_cache_locations_;
};

using BatchLocationsView = std::vector<CacheLocationViewVecWrapper>;

class CacheMetaVecWrapper {
public:
    CacheMetaVecWrapper();
    CacheMetaVecWrapper(CacheMetaVecWrapper &&other);
    CacheMetaVecWrapper(std::vector<std::string> &&metas, CacheLocationVector &&raw_cache_locations);
    inline const CacheLocationViewVec &cache_locations_view() const { return locations_.cache_locations_view(); }
    inline const std::vector<std::string> &metas() const { return metas_; }

private:
    std::vector<std::string> metas_;
    CacheLocationViewVecWrapper locations_;
};

struct CacheLocationMetaDetail {
    std::string location_id;
    CacheLocationStatus status = CacheLocationStatus::CLS_NOT_FOUND;
    DataStorageType type = DataStorageType::DATA_STORAGE_TYPE_UNKNOWN;
    int32_t spec_size = 0;
    int64_t create_time = 0;
    std::vector<LocationSpec> location_specs;
};

struct CacheKeyMetaDetail {
    ErrorCode error_code = EC_OK;
    size_t request_index = 0;
    KeyType block_key = 0;
    PropertyMap properties;
    std::vector<CacheLocationMetaDetail> locations;
};

using CacheMetaDetailVec = std::vector<CacheKeyMetaDetail>;

class StartWriteCacheInfo {
public:
    StartWriteCacheInfo() = default;
    StartWriteCacheInfo(StartWriteCacheInfo &&other)
        : write_session_id_(std::move(other.write_session_id_))
        , block_mask_(std::move(other.block_mask_))
        , locations_(std::move(other.locations_)) {}
    StartWriteCacheInfo(std::string &&write_session_id, BlockMask &&block_mask, CacheLocationViewVecWrapper &&locations)
        : write_session_id_(std::move(write_session_id))
        , block_mask_(std::move(block_mask))
        , locations_(std::move(locations)) {}
    // Getter methods for read access
    const std::string &write_session_id() const { return write_session_id_; }
    const BlockMask &block_mask() const { return block_mask_; }
    const CacheLocationViewVecWrapper &locations() const { return locations_; }
    CacheLocationViewVecWrapper &locations_mut() { return locations_; }

private:
    std::string write_session_id_;
    BlockMask block_mask_;
    CacheLocationViewVecWrapper locations_;
};

} // namespace kv_cache_manager
