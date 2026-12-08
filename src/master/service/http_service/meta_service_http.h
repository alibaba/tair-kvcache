#pragma once

#include <functional>
#include <memory>
#include <string_view>

#include "src/master/metrics/metrics_collector.h"
#include "src/master/protocol/protobuf/meta_service.pb.h"
#include "src/master/service/http_service/coro_http_service.h"
#include "src/master/service/meta_service_metrics_base.h"
#include "src/master/service/proxy/meta_route.h"

namespace kv_cache_manager {

class MetaServiceImpl;
class MetaForwarder;
class MetricsRegistry;
class ReportEventBodyBudget;
class RequestContext;
struct MetricsLifecycle;

class MetaServiceHttp : public CoroHttpService, public MetaServiceMetricsBase {
public:
    MetaServiceHttp(std::shared_ptr<MetricsRegistry> metrics_registry,
                    std::shared_ptr<MetaServiceImpl> meta_service_impl,
                    std::shared_ptr<RegistryManager> registry_manager,
                    std::shared_ptr<ServiceRequestExecutor> executor,
                    std::shared_ptr<MetricsLifecycle> metrics_lifecycle,
                    std::shared_ptr<ReportEventBodyBudget> report_event_body_budget,
                    std::function<void()> report_body_budget_rejection);

    void Init() override;
    void SetForwarder(std::shared_ptr<MetaForwarder> forwarder) { forwarder_ = std::move(forwarder); }
    void SetPartitionChecker(std::function<bool(const RouteKey &)> checker) { accepts_route_ = std::move(checker); }
    void RegisterHandler() override;

    async_simple::coro::Lazy<HttpDispatchResult> RegisterInstance(coro_http::coro_http_connection *http_conn,
                                                                  proto::meta::RegisterInstanceRequest *request,
                                                                  proto::meta::RegisterInstanceResponse *response);

    async_simple::coro::Lazy<HttpDispatchResult> GetInstanceInfo(coro_http::coro_http_connection *http_conn,
                                                                 proto::meta::GetInstanceInfoRequest *request,
                                                                 proto::meta::GetInstanceInfoResponse *response);
    async_simple::coro::Lazy<HttpDispatchResult> GetCacheMeta(coro_http::coro_http_connection *http_conn,
                                                              proto::meta::GetCacheMetaRequest *request,
                                                              proto::meta::GetCacheMetaResponse *response);
    async_simple::coro::Lazy<HttpDispatchResult> GetCacheLocation(coro_http::coro_http_connection *http_conn,
                                                                  proto::meta::GetCacheLocationRequest *request,
                                                                  proto::meta::GetCacheLocationResponse *response);
    async_simple::coro::Lazy<HttpDispatchResult>
    GetCacheLocationLen(coro_http::coro_http_connection *http_conn,
                        proto::meta::GetCacheLocationLenRequest *request,
                        proto::meta::GetCacheLocationLenResponse *response);
    async_simple::coro::Lazy<HttpDispatchResult>
    GetCacheLocationsByBackend(coro_http::coro_http_connection *http_conn,
                               proto::meta::GetCacheLocationsByBackendRequest *request,
                               proto::meta::GetCacheLocationsByBackendResponse *response);
    async_simple::coro::Lazy<HttpDispatchResult> StartWriteCache(coro_http::coro_http_connection *http_conn,
                                                                proto::meta::StartWriteCacheRequest *request,
                                                                proto::meta::StartWriteCacheResponse *response,
                                                                std::string_view json_body);

    async_simple::coro::Lazy<HttpDispatchResult> FinishWriteCache(coro_http::coro_http_connection *http_conn,
                                                                  proto::meta::FinishWriteCacheRequest *request,
                                                                  proto::meta::CommonResponse *response);
    async_simple::coro::Lazy<HttpDispatchResult> UpdateCacheKeyMeta(coro_http::coro_http_connection *http_conn,
                                                                  proto::meta::UpdateCacheKeyMetaRequest *request,
                                                                  proto::meta::CommonResponse *response);
    async_simple::coro::Lazy<HttpDispatchResult> RemoveCache(coro_http::coro_http_connection *http_conn,
                                                             proto::meta::RemoveCacheRequest *request,
                                                             proto::meta::CommonResponse *response);
    async_simple::coro::Lazy<HttpDispatchResult> TrimCache(coro_http::coro_http_connection *http_conn,
                                                           proto::meta::TrimCacheRequest *request,
                                                           proto::meta::CommonResponse *response);
    async_simple::coro::Lazy<HttpDispatchResult> GetClusterInfo(coro_http::coro_http_connection *http_conn,
                                                                proto::meta::GetClusterInfoRequest *request,
                                                                proto::meta::GetClusterInfoResponse *response);

    async_simple::coro::Lazy<HttpDispatchResult> ReportEvent(coro_http::coro_http_connection *http_conn,
                                                             proto::meta::ReportEventRequest *request,
                                                             proto::meta::ReportEventResponse *response);

    async_simple::coro::Lazy<HttpDispatchResult> GetHostCacheState(coro_http::coro_http_connection *http_conn,
                                                                   proto::meta::GetHostCacheStateRequest *request,
                                                                   proto::meta::GetHostCacheStateResponse *response);

protected:
    HandlerType LimitReportEventBodyBytes(HandlerType handler);

private:
    CachedJsonResponse TryRejectRequest() override;
    CachedJsonResponse TryRejectRequest(bool over_body_budget);

    template <typename Request, typename Response, typename Callback>
    async_simple::coro::Lazy<HttpDispatchResult> DispatchRequest(coro_http::coro_http_connection *http_conn,
                                                                 Request *request,
                                                                 Response *response,
                                                                 Callback prepare_and_run);

    std::shared_ptr<MetaServiceImpl> meta_service_impl_;
    std::shared_ptr<MetaForwarder> forwarder_;
    std::function<bool(const RouteKey &)> accepts_route_;
    std::shared_ptr<ServiceRequestExecutor> executor_;
    std::shared_ptr<ReportEventBodyBudget> report_event_body_budget_;
    std::function<void()> report_body_budget_rejection_;
};

} // namespace kv_cache_manager
