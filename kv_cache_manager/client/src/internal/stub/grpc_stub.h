#pragma once

#include <atomic>
#include <deque>
#include <grpcpp/channel.h>
#include <grpcpp/support/channel_arguments.h>
#include <memory>
#include <shared_mutex>

#include "kv_cache_manager/client/src/internal/stub/stub.h"
#include "kv_cache_manager/protocol/protobuf/meta_service.grpc.pb.h"

namespace kv_cache_manager {

class GrpcStub : public Stub {
public:
    GrpcStub() = default;
    GrpcStub(uint32_t retry_time, uint32_t call_timeout);
    GrpcStub(uint32_t retry_time, uint32_t match_call_timeout, uint32_t default_call_timeout);
    ClientErrorCode AddConnection(const std::string &address, uint32_t connection_timeout) override;
    void ExpandConnections(const std::string &address,
                           uint32_t connection_timeout,
                           uint32_t match_connection_num,
                           uint32_t extra_default_connection_num) override;

    void RemoveAllConnections() override;

    std::pair<ClientErrorCode, std::string> RegisterInstance(const std::string &trace_id,
                                                             const std::string instance_group,
                                                             const std::string &instance_id,
                                                             int32_t block_size,
                                                             const LocationSpecInfoMap &location_spec_infos,
                                                             const ModelDeployment &model_deployment,
                                                             const LocationSpecGroups &location_spec_groups,
                                                             QueryType default_query_type =
                                                                 QueryType::QT_UNSPECIFIED) override;

    std::pair<ClientErrorCode, InstanceInfo> GetInstanceInfo(const std::string &trace_id,
                                                             const std::string &instance_id) override;

    std::pair<ClientErrorCode, Metas> GetCacheMeta(const std::string &trace_id,
                                                   const std::string &instance_id,
                                                   const KeyVector &keys,
                                                   const TokenIdsVector &tokens,
                                                   const BlockMask &block_mask,
                                                   int32_t detail_level) override;

    std::pair<ClientErrorCode, Locations>
    GetCacheLocation(const std::string &trace_id,
                     const std::string &instance_id,
                     QueryType query_type,
                     const KeyVector &keys,
                     const TokenIdsVector &tokens,
                     const BlockMask &block_mask,
                     int32_t sw_size,
                     const std::vector<std::string> &location_spec_names,
                     std::vector<std::string> *cache_key_metas = nullptr) override;

    std::pair<ClientErrorCode, int64_t> GetCacheLocationLen(const std::string &trace_id,
                                                            const std::string &instance_id,
                                                            QueryType query_type,
                                                            const KeyVector &keys,
                                                            const TokenIdsVector &tokens,
                                                            int32_t sw_size) override;

    std::pair<ClientErrorCode, WriteLocation>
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
                    const std::string &session_id = {}) override;

    ClientErrorCode FinishWriteCache(const std::string &trace_id,
                                     const std::string &instance_id,
                                     const std::string write_session_id,
                                     const BlockMask &success_block,
                                     const Locations &locations) override;

    ClientErrorCode RemoveCache(const std::string &trace_id,
                                const std::string &instance_id,
                                const KeyVector &keys,
                                const TokenIdsVector &tokens,
                                const BlockMask &block_mask) override;

    bool TrimCache() override;

    std::pair<ClientErrorCode, BackendLocations>
    GetCacheLocationsByBackend(const std::string &trace_id,
                               const std::string &instance_id,
                               const KeyVector &keys,
                               const TokenIdsVector &tokens,
                               const BlockMask &block_mask,
                               const std::vector<std::string> &location_spec_names,
                               StorageType backend_type,
                               BackendSelectStrategy strategy,
                               std::vector<std::vector<std::string>> *cache_key_metas = nullptr) override;

    std::pair<ClientErrorCode, HostCacheState>
    GetHostCacheState(const std::string &trace_id,
                      const std::string &instance_id,
                      QueryType query_type,
                      const KeyVector &keys,
                      const std::vector<std::string> &medium,
                      int32_t top_k_host_count,
                      const std::vector<StorageType> &backend_types) override;

    std::pair<ClientErrorCode, ClusterInfo> GetClusterInfo(const std::string &trace_id,
                                                           const std::string &instance_id) override;

private:
    static constexpr uint32_t kDefaultCallTimeoutMs = 100;
    struct StubEntry {
        std::shared_ptr<grpc::Channel> channel;
        std::shared_ptr<proto::meta::MetaService::Stub> stub;
    };
    struct StubPool {
        std::deque<StubEntry> entries;
        mutable std::atomic<size_t> next_index{0};
    };

    static void SetCallDeadline(grpc::ClientContext &context, uint32_t timeout_ms);
    grpc::ChannelArguments BuildChannelArguments(bool use_local_subchannel_pool) const;
    std::shared_ptr<proto::meta::MetaService::Stub> FindReadyInPoolLocked(const StubPool &pool,
                                                                          size_t &start_out) const;
    std::shared_ptr<proto::meta::MetaService::Stub> GetStub() const;
    std::shared_ptr<proto::meta::MetaService::Stub> GetMatchStub() const;

    uint32_t retry_time_ = 3;
    uint32_t match_call_timeout_ = kDefaultCallTimeoutMs;
    uint32_t default_call_timeout_ = kDefaultCallTimeoutMs;
    mutable std::shared_mutex stubs_mutex_;
    StubPool default_pool_;
    StubPool match_pool_;
};

} // namespace kv_cache_manager
