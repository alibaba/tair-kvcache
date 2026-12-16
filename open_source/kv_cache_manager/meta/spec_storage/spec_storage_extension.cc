#include "kv_cache_manager/meta/spec_storage/location_spec_storage.h"

namespace kv_cache_manager {

std::shared_ptr<const LocationSpecStorage> CreateLocationSpecStorageExtension(const std::vector<LocationSpecEntry> &) {
    return nullptr;
}

} // namespace kv_cache_manager
