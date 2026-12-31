#pragma once

#include <atomic>
#include <chrono>
#include <grpcpp/support/channel_arguments.h>
#include <cstdint>
#include <memory>
#include <shared_mutex>
#include <vector>

#include "kv_cache_manager/client/src/internal/stub/stub.h"
#include "src/master/protocol/protobuf/meta_service.grpc.pb.h"

namespace kv_cache_manager {

class GrpcStub : public Stub {
public:
    explicit GrpcStub(uint32_t retry_time = 3, uint32_t call_timeout = 100, std::vector<std::string> addresses = {});
    ClientErrorCode AddConnection(const std::string &address, uint32_t connection_timeout) override;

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
    using RpcStub = proto::meta::MetaService::Stub;
    enum class RouteState { Ready, TimedOut, Candidate };
    enum class RouteEvent { Switch, Timeout, Response, Leader };
    struct Route {
        std::shared_ptr<RpcStub> stub;
        uint64_t generation;
        uint64_t round;
        gpr_timespec deadline;
        bool Expired() const { return gpr_time_cmp(gpr_now(GPR_CLOCK_MONOTONIC), deadline) >= 0; }
    };
    Route GetStub() const;
    template <auto Method, typename Request, typename Response>
    grpc::Status Invoke(const Route &route, const Request &request, Response *response);
    void Observe(const Route &route, proto::meta::ErrorCode code, bool leader_only);
    void CheckMissingInstance(const Route &route);
    void UpdateRoute(const Route &route, RouteEvent event, const char *reason);

    std::vector<std::string> addresses_;
    uint32_t retry_time_;
    uint32_t call_timeout_;
    grpc::ChannelArguments args_;
    mutable std::shared_mutex stubs_mutex_;
    std::vector<std::shared_ptr<RpcStub>> stubs_;
    std::chrono::steady_clock::time_point next_probe_{};
    uint64_t generation_ = 0;
    uint64_t round_ = 0;
    size_t active_ = 0;
    std::atomic<RouteState> state_{RouteState::Ready};
};

} // namespace kv_cache_manager
