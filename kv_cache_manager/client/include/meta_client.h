#pragma once

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "common.h"

// The matching client library exports the cache-key metadata methods.
#define KVCM_HAS_CACHE_KEY_META 1
#define KVCM_HAS_SUB_BLOCK_KEY_META 1
#define KVCM_HAS_SUB_BLOCKS 1
#define KVCM_HAS_START_WRITE_EXISTING_KEY_META 1
#define KVCM_HAS_START_WRITE_SKIPPED_KEY_META KVCM_HAS_START_WRITE_EXISTING_KEY_META

namespace kv_cache_manager {

class MetaClient {
public:
    virtual ~MetaClient() = default;
    static std::unique_ptr<MetaClient> Create(const std::string &config, const InitParams &init_params);

    virtual std::pair<ClientErrorCode, Locations>
    MatchLocation(const std::string &trace_id,
                  QueryType query_type,
                  const std::vector<int64_t> &keys,
                  const std::vector<int64_t> &tokens,
                  const BlockMask &block_mask,
                  int32_t sw_size,
                  const std::vector<std::string> &location_spec_names) = 0;

    virtual std::pair<ClientErrorCode, WriteLocation>
    StartWrite(const std::string &trace_id,
               const std::vector<int64_t> &keys,
               const std::vector<int64_t> &tokens,
               const std::vector<std::string> &location_spec_group_names,
               int64_t write_timeout_seconds,
               int32_t min_replica_count = 0,
               std::optional<StorageReplicaRequirement> storage_replica_requirement = std::nullopt) = 0;
    // Empty metadata means legacy/unknown. Otherwise send one opaque byte string per key.
    // Legacy user-defined clients delegate these methods to their existing write and match
    // implementations and report empty metadata, as an older service does.
    std::pair<ClientErrorCode, WriteLocation>
    StartWriteWithMeta(const std::string &trace_id,
                       const std::vector<int64_t> &keys,
                       const std::vector<int64_t> &tokens,
                       const std::vector<std::string> &location_spec_group_names,
                       int64_t write_timeout_seconds,
                       int32_t min_replica_count,
                       const std::vector<std::string> &cache_key_metas,
                       std::optional<StorageReplicaRequirement> storage_replica_requirement = std::nullopt);
    // Refresh live replicas of each input key whose metadata equals this nonempty value.
    std::pair<ClientErrorCode, WriteLocation>
    StartWriteWithMeta(const std::string &trace_id,
                       const std::vector<int64_t> &keys,
                       const std::vector<int64_t> &tokens,
                       const std::vector<std::string> &location_spec_group_names,
                       int64_t write_timeout_seconds,
                       int32_t min_replica_count,
                       const std::vector<std::string> &cache_key_metas,
                       std::optional<StorageReplicaRequirement> storage_replica_requirement,
                       const std::string &refresh_existing_key_meta);

    // Metadata follows the returned Locations (including empty slots).
    std::pair<ClientErrorCode, Locations>
    MatchLocationWithMeta(const std::string &trace_id,
                          QueryType query_type,
                          const std::vector<int64_t> &keys,
                          const std::vector<int64_t> &tokens,
                          const BlockMask &block_mask,
                          int32_t sw_size,
                          const std::vector<std::string> &location_spec_names,
                          std::vector<std::string> &cache_key_metas);

    // Metadata has exactly the same [key][replica] indices as the returned BackendLocations.
    std::pair<ClientErrorCode, BackendLocations>
    GetCacheLocationsByBackendWithMeta(const std::string &trace_id,
                                       const std::vector<int64_t> &keys,
                                       const std::vector<int64_t> &tokens,
                                       const BlockMask &block_mask,
                                       const std::vector<std::string> &location_spec_names,
                                       StorageType backend_type,
                                       BackendSelectStrategy strategy,
                                       std::vector<std::vector<std::string>> &cache_key_metas);

    std::pair<ClientErrorCode, WriteLocation>
    StartWriteWithSubBlocks(const std::string &trace_id,
                            const std::vector<int64_t> &keys,
                            const std::vector<int64_t> &tokens,
                            const std::vector<std::string> &location_spec_group_names,
                            int64_t write_timeout_seconds,
                            int32_t min_replica_count,
                            const std::vector<std::string> &cache_key_metas,
                            std::optional<StorageReplicaRequirement> storage_replica_requirement,
                            const std::string &refresh_existing_key_meta,
                            const std::vector<SubBlockBinding> &sub_block_bindings);

    std::pair<ClientErrorCode, Locations>
    MatchLocationWithSubBlocks(const std::string &trace_id,
                               QueryType query_type,
                               const std::vector<int64_t> &keys,
                               const std::vector<int64_t> &tokens,
                               const BlockMask &block_mask,
                               int32_t sw_size,
                               const std::vector<std::string> &location_spec_names,
                               std::vector<std::string> *cache_key_metas,
                               bool include_sub_blocks,
                               std::optional<int64_t> fallback_sub_main_key,
                               std::vector<SubBlockLocation> &out_sub_blocks);

    std::pair<ClientErrorCode, BackendLocations>
    GetCacheLocationsByBackendWithSubBlocks(const std::string &trace_id,
                                            const std::vector<int64_t> &keys,
                                            const std::vector<int64_t> &tokens,
                                            const BlockMask &block_mask,
                                            const std::vector<std::string> &location_spec_names,
                                            StorageType backend_type,
                                            BackendSelectStrategy strategy,
                                            std::vector<std::vector<std::string>> *cache_key_metas,
                                            bool include_sub_blocks,
                                            std::optional<int64_t> fallback_sub_main_key,
                                            std::vector<BackendSubBlockLocation> &out_sub_blocks);

    virtual ClientErrorCode FinishWrite(const std::string &trace_id,
                                        const std::string &write_session_id,
                                        const BlockMask &success_block,
                                        const Locations &locations) = 0;

    virtual std::pair<ClientErrorCode, Metas> MatchMeta(const std::string &trace_id,
                                                        const std::vector<int64_t> &keys,
                                                        const std::vector<int64_t> &tokens,
                                                        const BlockMask &block_mask,
                                                        int32_t detail_level) = 0;

    virtual std::pair<ClientErrorCode, int64_t> MatchLocationLen(const std::string &trace_id,
                                                                 QueryType query_type,
                                                                 const std::vector<int64_t> &keys,
                                                                 const std::vector<int64_t> &tokens,
                                                                 int32_t sw_size) = 0;

    virtual ClientErrorCode RemoveCache(const std::string &trace_id,
                                        const std::vector<int64_t> &keys,
                                        const std::vector<int64_t> &tokens,
                                        const BlockMask &block_mask) = 0;

    virtual const std::string &GetStorageConfig() const = 0;

    // This endpoint accepts batch queries only and preserves the key indices.
    virtual std::pair<ClientErrorCode, BackendLocations>
    GetCacheLocationsByBackend(const std::string &trace_id,
                               const std::vector<int64_t> &keys,
                               const std::vector<int64_t> &tokens,
                               const BlockMask &block_mask,
                               const std::vector<std::string> &location_spec_names,
                               StorageType backend_type,
                               BackendSelectStrategy strategy) = 0;

    virtual std::pair<ClientErrorCode, HostCacheState>
    GetHostCacheState(const std::string &trace_id,
                      QueryType query_type,
                      const std::vector<int64_t> &keys,
                      const std::vector<std::string> &medium,
                      int32_t top_k_host_count,
                      const std::vector<StorageType> &backend_types) = 0;

protected:
    MetaClient() = default;
    virtual ClientErrorCode Init(const std::string &config, const InitParams &init_params) = 0;
    virtual void Shutdown() = 0;
};
} // namespace kv_cache_manager
