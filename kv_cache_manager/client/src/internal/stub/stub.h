#pragma once

#include "kv_cache_manager/client/include/common.h"
#include "kv_cache_manager/config/instance_info.h"

namespace kv_cache_manager {

class Stub {
public:
    using KeyType = int64_t;
    using KeyVector = std::vector<KeyType>;
    using TokenIds = int64_t;
    using TokenIdsVector = std::vector<KeyType>;
    using LocationSpecInfoMap = std::map<std::string, int64_t>;
    using LocationSpecGroups = std::map<std::string, std::vector<std::string>>;

    virtual ~Stub() = default;

    virtual ClientErrorCode AddConnection(const std::string &address, uint32_t connection_timeout) = 0;

    virtual void RemoveAllConnections() = 0;

    virtual std::pair<ClientErrorCode, std::string>
    RegisterInstance(const std::string &trace_id,
                     const std::string instance_group,
                     const std::string &instance_id,
                     int32_t block_size,
                     const LocationSpecInfoMap &location_spec_infos,
                     const ModelDeployment &model_deployment,
                     const LocationSpecGroups &location_spec_groups,
                     QueryType default_query_type = QueryType::QT_UNSPECIFIED) = 0;
    virtual std::pair<ClientErrorCode, InstanceInfo> GetInstanceInfo(const std::string &trace_id,
                                                                     const std::string &instance_id) = 0;

    // TODO : remove this
    virtual std::pair<ClientErrorCode, Metas> GetCacheMeta(const std::string &trace_id,
                                                           const std::string &instance_id,
                                                           const KeyVector &keys,
                                                           const TokenIdsVector &tokens,
                                                           const BlockMask &block_mask,
                                                           int32_t detail_level) = 0;

    virtual std::pair<ClientErrorCode, Locations>
    GetCacheLocation(const std::string &trace_id,
                     const std::string &instance_id,
                     QueryType query_type,
                     const KeyVector &keys,
                     const TokenIdsVector &tokens,
                     const BlockMask &block_mask,
                     int32_t sw_size,
                     const std::vector<std::string> &location_spec_names,
                     std::vector<std::string> *cache_key_metas = nullptr,
                     std::optional<int64_t> fallback_sub_main_key = std::nullopt,
                     std::vector<SubBlockLocation> *out_sub_blocks = nullptr) = 0;

    virtual std::pair<ClientErrorCode, int64_t> GetCacheLocationLen(const std::string &trace_id,
                                                                    const std::string &instance_id,
                                                                    QueryType query_type,
                                                                    const KeyVector &keys,
                                                                    const TokenIdsVector &tokens,
                                                                    int32_t sw_size) = 0;

    virtual std::pair<ClientErrorCode, WriteLocation>
    StartWriteCache(const std::string &trace_id,
                    const std::string &instance_id,
                    const KeyVector &keys,
                    const TokenIdsVector &tokens,
                    const std::vector<std::string> &location_spec_group_names,
                    int64_t write_timeout_seconds,
                    int32_t min_replica_count = 0,
                    std::optional<StorageReplicaRequirement> storage_replica_requirement = std::nullopt,
                    const std::vector<std::string> &cache_key_metas = {},
                    const std::string &refresh_existing_key_meta = {},
                    const std::vector<SubBlockBinding> &sub_block_bindings = {}) = 0;
    virtual ClientErrorCode FinishWriteCache(const std::string &trace_id,
                                             const std::string &instance_id,
                                             const std::string write_session_id,
                                             const BlockMask &success_block,
                                             const Locations &locations) = 0;

    virtual ClientErrorCode RemoveCache(const std::string &trace_id,
                                        const std::string &instance_id,
                                        const KeyVector &keys,
                                        const TokenIdsVector &tokens,
                                        const BlockMask &block_mask) = 0;
    virtual bool TrimCache() = 0;

    virtual std::pair<ClientErrorCode, BackendLocations>
    GetCacheLocationsByBackend(const std::string &trace_id,
                               const std::string &instance_id,
                               const KeyVector &keys,
                               const TokenIdsVector &tokens,
                               const BlockMask &block_mask,
                               const std::vector<std::string> &location_spec_names,
                               StorageType backend_type,
                               BackendSelectStrategy strategy,
                               std::vector<std::vector<std::string>> *cache_key_metas = nullptr,
                               std::optional<int64_t> fallback_sub_main_key = std::nullopt,
                               std::vector<BackendSubBlockLocation> *out_sub_blocks = nullptr) = 0;

    virtual std::pair<ClientErrorCode, HostCacheState>
    GetHostCacheState(const std::string &trace_id,
                      const std::string &instance_id,
                      QueryType query_type,
                      const KeyVector &keys,
                      const std::vector<std::string> &medium,
                      int32_t top_k_host_count,
                      const std::vector<StorageType> &backend_types) = 0;

    // leader 节点信息查询失败时 ClusterInfo::leader_endpoint 可能为空，调用方应据此决定是否重试。
    virtual std::pair<ClientErrorCode, ClusterInfo> GetClusterInfo(const std::string &trace_id,
                                                                   const std::string &instance_id) = 0;
};

} // namespace kv_cache_manager
