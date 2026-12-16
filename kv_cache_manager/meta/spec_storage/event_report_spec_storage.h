#pragma once

#include <memory>
#include <vector>

#include "kv_cache_manager/meta/spec_storage/location_spec_storage.h"

namespace kv_cache_manager {

std::shared_ptr<const LocationSpecStorage>
TryCreateEventReportSpecStorage(const std::vector<LocationSpecEntry> &entries);

} // namespace kv_cache_manager
