#pragma once

#include "src/master/data_storage/data_storage_backend.h"

namespace kv_cache_manager {

DataStorageCreateResult AllocateStorageFiles(DataStorageType type,
                                             std::string root,
                                             int32_t keys_per_file,
                                             const std::vector<std::string> &keys,
                                             size_t size_per_key);

// Only reclaim identified allocations. Packed files remain until all their blocks are retired.
std::vector<ErrorCode>
RetireStorageFiles(DataStorageType type, const std::string &root, const std::vector<DataStorageUri> &storage_uris);

} // namespace kv_cache_manager
