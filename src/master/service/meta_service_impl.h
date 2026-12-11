#pragma once

#include <memory>

#include "src/master/protocol/protobuf/meta_service.pb.h"
#include "src/master/service/service_impl_base.h"

namespace kv_cache_manager {

class CacheManager;
class LeaderElector;
class MetricsReporter;
class MetricsRegistry;
class RequestContext;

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

    void FinishWriteCachePartial(RequestContext *request_context,
                                 const proto::meta::FinishWriteCacheRequest *request,
                                 proto::meta::CommonResponse *response);

    void RemoveCache(RequestContext *request_context,
                     const proto::meta::RemoveCacheRequest *request,
                     proto::meta::CommonResponse *response);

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
    void FinishWriteCacheImpl(RequestContext *request_context,
                              const proto::meta::FinishWriteCacheRequest *request,
                              proto::meta::CommonResponse *response,
                              bool partial);

    std::shared_ptr<CacheManager> cache_manager_;
    std::shared_ptr<MetricsReporter> metrics_reporter_;
    std::shared_ptr<LeaderElector> leader_elector_;
    const AccessLogOptions access_log_options_;
};

} // namespace kv_cache_manager
