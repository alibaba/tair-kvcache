#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace kv_cache_manager {

struct MetadataDownloadLease;

struct MetadataCheckpointFile {
    std::string name;
    uint64_t size = 0;
    std::string sha256;
};

struct MetadataCheckpoint {
    std::string directory;
    std::vector<MetadataCheckpointFile> files;
    // Local, single-use ownership of a private bootstrap download. Snapshots
    // exported by RocksDB and wire manifests never convey this capability.
    std::shared_ptr<MetadataDownloadLease> download_lease{};
};

} // namespace kv_cache_manager
