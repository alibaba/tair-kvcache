#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <type_traits>
#include <utility>

#include "src/master/common/error_code.h"
#include "src/master/protocol/protobuf/meta_service.pb.h"
#include "src/master/service/service_impl_base.h"

namespace kv_cache_manager {

class CacheManager;
class LeaderElector;
class MetadataReplicaStore;
class MetricsReporter;
class MetricsRegistry;
class RequestContext;
class NodeEndpointInfo;

class MetaServiceImpl : public ServiceImplBase {
public:
    struct AccessLogOptions {
        bool include_payload = false;
        bool full_report_event = false;
        bool full_get_host_cache_state = false;
    };

    MetaServiceImpl(std::shared_ptr<CacheManager> cache_manager,
                    std::shared_ptr<MetricsReporter> metrics_reporter,
                    std::shared_ptr<LeaderElector> leader_elector,
                    AccessLogOptions access_log_options);
    ~MetaServiceImpl() override = default;
    void SetReadyLeaderProvider(std::function<ErrorCode(NodeEndpointInfo &)> provider) {
        ready_leader_provider_ = std::move(provider);
    }
    // Installed before serving. A zero read epoch closes the standby path.
    void SetReplicaReadProvider(std::shared_ptr<MetadataReplicaStore> store, std::function<uint64_t()> read_epoch) {
        replica_store_ = std::move(store);
        replica_read_epoch_ = std::move(read_epoch);
    }
    // Share this allowlist with optional routing filters. It does not grant admission.
    template <typename Request>
    static constexpr bool IsReplicaQuery(const Request &) {
        return std::is_same_v<Request, proto::meta::GetCacheLocationRequest> ||
               std::is_same_v<Request, proto::meta::GetCacheLocationsByBackendRequest> ||
               std::is_same_v<Request, proto::meta::GetCacheLocationLenRequest> ||
               std::is_same_v<Request, proto::meta::GetCacheMetaRequest>;
    }

    template <typename Request>
    bool AcceptingMetaRequest(const Request &request) const {
        return AcceptingLeaderRequests() || (IsReplicaQuery(request) && ReplicaReadEpoch() != 0);
    }

    // 实现所有MetaService的接口方法
    void RegisterInstance(RequestContext *request_context,
                          const proto::meta::RegisterInstanceRequest *request,
                          proto::meta::RegisterInstanceResponse *response);

    void GetInstanceInfo(RequestContext *request_context,
                         const proto::meta::GetInstanceInfoRequest *request,
                         proto::meta::GetInstanceInfoResponse *response);

    void GetCacheLocation(RequestContext *request_context,
                          const proto::meta::GetCacheLocationRequest *request,
                          proto::meta::GetCacheLocationResponse *response);

    void GetCacheLocationsByBackend(RequestContext *request_context,
                                    const proto::meta::GetCacheLocationsByBackendRequest *request,
                                    proto::meta::GetCacheLocationsByBackendResponse *response);

    void GetCacheLocationLen(RequestContext *request_context,
                             const proto::meta::GetCacheLocationLenRequest *request,
                             proto::meta::GetCacheLocationLenResponse *response);

    void GetCacheMeta(RequestContext *request_context,
                      const proto::meta::GetCacheMetaRequest *request,
                      proto::meta::GetCacheMetaResponse *response);

    void StartWriteCache(RequestContext *request_context,
                         const proto::meta::StartWriteCacheRequest *request,
                         proto::meta::StartWriteCacheResponse *response);

    void FinishWriteCache(RequestContext *request_context,
                          const proto::meta::FinishWriteCacheRequest *request,
                          proto::meta::CommonResponse *response);

    void RemoveCache(RequestContext *request_context,
                     const proto::meta::RemoveCacheRequest *request,
                     proto::meta::CommonResponse *response);
    // done owns the transport storage and may run inline or on a scheduler worker.
    void RemoveCacheAsync(RequestContext *request_context,
                          const proto::meta::RemoveCacheRequest *request,
                          proto::meta::CommonResponse *response,
                          std::function<void()> done);

    void TrimCache(RequestContext *request_context,
                   const proto::meta::TrimCacheRequest *request,
                   proto::meta::CommonResponse *response);

    void GetClusterInfo(RequestContext *request_context,
                        const proto::meta::GetClusterInfoRequest *request,
                        proto::meta::GetClusterInfoResponse *response);

    void ReportEvent(RequestContext *request_context,
                     const proto::meta::ReportEventRequest *request,
                     proto::meta::ReportEventResponse *response);

    void GetHostCacheState(RequestContext *request_context,
                           const proto::meta::GetHostCacheStateRequest *request,
                           proto::meta::GetHostCacheStateResponse *response);

private:
    struct Admission {
        uint64_t epoch = 0;
        MetadataReplicaStore *replica = nullptr;
    };
    uint64_t ReplicaReadEpoch() const noexcept;
    bool AdmitRequest(bool leader_only, bool replica_query, Admission &admission);
    bool AdmissionCurrent(const Admission &admission) const noexcept;

    std::shared_ptr<CacheManager> cache_manager_;
    std::shared_ptr<MetricsReporter> metrics_reporter_;
    std::shared_ptr<LeaderElector> leader_elector_;
    const AccessLogOptions access_log_options_;
    std::function<ErrorCode(NodeEndpointInfo &)> ready_leader_provider_;
    std::shared_ptr<MetadataReplicaStore> replica_store_;
    std::function<uint64_t()> replica_read_epoch_;
};

} // namespace kv_cache_manager
