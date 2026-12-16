#include "kv_cache_manager/manager/cache_location_view.h"

#include "kv_cache_manager/common/logger.h"

namespace kv_cache_manager {

CacheLocationView CacheLocationTransformer::operator()(const CacheLocation &cache_location) const {
    return CacheLocationView(cache_location);
}

CacheLocationViewVecWrapper::CacheLocationViewVecWrapper() = default;

CacheLocationViewVecWrapper::CacheLocationViewVecWrapper(CacheLocationViewVecWrapper &&other)
    : cache_locations_view_(std::move(other.cache_locations_view_))
    , raw_cache_locations_(std::move(other.raw_cache_locations_)) {}

CacheLocationViewVecWrapper::CacheLocationViewVecWrapper(CacheLocationVector &&raw_cache_locations)
    : raw_cache_locations_(std::move(raw_cache_locations)) {

    size_t size = raw_cache_locations_.size();
    if (size) {
        CacheLocationTransformer transformer;
        cache_locations_view_.reserve(size);
        for (const auto &loc_ptr : raw_cache_locations_) {
            assert(loc_ptr);
            cache_locations_view_.push_back(transformer(*loc_ptr));
        }
    }
}

CacheMetaVecWrapper::CacheMetaVecWrapper() = default;

CacheMetaVecWrapper::CacheMetaVecWrapper(CacheMetaVecWrapper &&other)
    : metas_(std::move(other.metas_)), locations_(std::move(other.locations_)) {}

CacheMetaVecWrapper::CacheMetaVecWrapper(std::vector<std::string> &&metas, CacheLocationVector &&raw_cache_locations)
    : metas_(std::move(metas)), locations_(std::move(raw_cache_locations)) {}

} // namespace kv_cache_manager
