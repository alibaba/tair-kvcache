#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "src/master/data_storage/storage_config.h"
#include "src/master/meta/meta_cache_base_backend.h"
#include "src/master/meta/meta_rocks_backend.h"
#include "src/master/meta/metadata_replication.h"

namespace kv_cache_manager {

class MetaStorageBackendConfig;

enum class MetadataBackupQuality {
    kUnknown,
    kHealthy,
    kLagging,
    kGap,
    kIoError,
    kUnavailable,
};

struct MetadataBackupStatus {
    MetadataBackupQuality quality = MetadataBackupQuality::kUnknown;
    uint64_t dropped_batches = 0;
    uint64_t failed_batches = 0;
};

// An internal ownership transfer, not an authorization to serve as leader.
struct MetadataStoreRuntime {
    MetadataReplicationOrigin origin;
    std::shared_ptr<MetaStorageBackendConfig> config;
    std::unique_ptr<MetaCacheBaseBackend> local;
    std::unique_ptr<MetaRocksBackend> rocks;
    uint64_t key_count = 0;
    uint64_t location_count = 0;
    std::array<uint64_t, static_cast<std::size_t>(DataStorageType::COUNT)> storage_usage_by_type{};
    std::vector<uint64_t> memory_progress;
    std::vector<uint64_t> durable_progress;
    MetadataBackupStatus backup_status;
};

} // namespace kv_cache_manager
