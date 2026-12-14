#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace kv_cache_manager {

struct MetadataCheckpointFile {
    std::string name;
    uint64_t size = 0;
    std::string sha256;
};

struct MetadataCheckpoint {
    std::string directory;
    std::vector<MetadataCheckpointFile> files;
};

} // namespace kv_cache_manager
