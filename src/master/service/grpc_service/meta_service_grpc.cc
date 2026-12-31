#include "src/master/service/grpc_service/meta_service_grpc.h"

#include <cassert>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>

#include "src/master/common/logger.h"
#include "src/master/common/request_context.h"
#include "src/master/common/timestamp_util.h"
#include "src/master/metrics/metrics_registry.h"
#include "src/master/protocol/protobuf/meta_service.grpc.pb.h"
#include "src/master/service/grpc_service/async_grpc_dispatcher.h"
#include "src/master/service/grpc_service/kv_meta_service_grpc.h"
#include "src/master/service/meta_service_impl.h"
#include "src/master/service/service_request_executor.h"
#include "src/master/service/util/common.h"

namespace kv_cache_manager {
namespace {

template <typename Response>
constexpr bool kUseArena = std::is_same_v<Response, proto::meta::GetCacheLocationResponse> ||
                           std::is_same_v<Response, proto::meta::GetCacheLocationsByBackendResponse> ||
                           std::is_same_v<Response, proto::meta::GetCacheMetaResponse>;

template <typename Request, typename Response>
bool CheckFilter(const std::shared_ptr<MetaRequestFilter> &filter,
                 const std::shared_ptr<AsyncMetaHandler> &handler,
                 const std::shared_ptr<MetaServiceImpl> &meta_service_impl,
                 bool leader_guard_before_registry_binding,
                 grpc::ServerContext &rpc_context,
                 RequestContext *request_context,
                 const Request &request,
                 Response &response) {
    const char *error = filter ? filter->Reject(&rpc_context, request) : nullptr;
    auto code = proto::meta::SERVICE_NOT_READY;
    if constexpr (!std::is_same_v<Request, proto::meta::GetClusterInfoRequest>) {
        if (!error && !handler && leader_guard_before_registry_binding &&
            (!meta_service_impl || !meta_service_impl->AcceptingMetaRequest(request))) {
            code = proto::meta::SERVER_NOT_LEADER;
            error = "Server is not leader";
        }
    }
    if (!error) {
        return true;
    }
    auto *header = response.mutable_header();
    header->set_request_id(request_context->request_id());
    auto *status = header->mutable_status();
    status->set_code(code);
    status->set_message(error);
    return false;
}

template <typename Request, typename Response>
UnaryMethodOptions<Request, Response>
MakeMetaOptions(const char *name, const Counter &queue_full, const std::shared_ptr<AsyncMetaHandler> &handler) {
    UnaryMethodOptions<Request, Response> options;
    options.name = name;
    options.queue_full_counter = queue_full;
    options.extract_trace_id = [](const auto &, const Request &request) { return request.trace_id(); };
    if (handler) {
        options.async_run = [handler](auto &rpc, RequestContext *, const Request &req, Response &resp, auto done) {
            handler->Handle(req, resp, rpc.deadline(), std::move(done));
        };
    }
    const auto stopping = handler ? proto::meta::SERVICE_NOT_READY : proto::meta::SERVER_NOT_LEADER;
    options.reject = [stopping](const grpc::ServerContext &,
                                const Request &request,
                                const RequestContext *context,
                                Response &response,
                                ServiceRequestExecutor::SubmitResult reason) {
        auto *header = response.mutable_header();
        header->set_request_id(context ? context->request_id()
                                       : request.trace_id() + "_" + std::to_string(TimestampUtil::GetCurrentTimeUs()));
        const bool full = reason == ServiceRequestExecutor::SubmitResult::kFull;
        auto *status = header->mutable_status();
        status->set_code(full ? proto::meta::SERVICE_BUSY : stopping);
        status->set_message(full ? "service request queue is full" : "service is stopping");
        return grpc::Status::OK;
    };
    return options;
}

} // namespace

MetaServiceGRpc::MetaServiceGRpc(std::shared_ptr<MetricsRegistry> metrics_registry,
                                 std::shared_ptr<MetaServiceImpl> meta_service_impl,
                                 std::shared_ptr<RegistryManager> registry_manager,
                                 std::shared_ptr<ServiceRequestExecutor> executor,
                                 std::shared_ptr<MetricsLifecycle> metrics_lifecycle)
    : MetaServiceMetricsBase(std::move(metrics_registry), std::move(registry_manager), std::move(metrics_lifecycle))
    , meta_service_impl_(std::move(meta_service_impl))
    , executor_(std::move(executor)) {}

MetaServiceGRpc::~MetaServiceGRpc() = default;

void MetaServiceGRpc::Init() {
    if (!handler_) {
        MetaServiceMetricsBase::InitMetrics();
    }
}

bool MetaServiceGRpc::RegisterMethods(grpc::ServerBuilder &builder, AsyncGrpcDispatcher &dispatcher) {
    if (using_shared_dispatcher_ || owned_dispatcher_) {
        KVCM_LOG_ERROR("Meta gRPC service already registered with a dispatcher");
        return false;
    }
    if (!RegisterMethodsOnDispatcher(builder, dispatcher)) {
        return false;
    }
    using_shared_dispatcher_ = true;
    return true;
}

bool MetaServiceGRpc::RegisterMethodsOnDispatcher(grpc::ServerBuilder &builder, AsyncGrpcDispatcher &dispatcher) {
    const auto queue_full = dispatcher.GetQueueFullCounter("meta");
#define ADD_METHOD(method, Req, Resp)                                                                                  \
    {                                                                                                                  \
        using Request = proto::meta::Req;                                                                              \
        using Response = proto::meta::Resp;                                                                            \
        auto options = MakeMetaOptions<Request, Response>(#method, queue_full, handler_);                              \
        options.request = AsyncGrpcDispatcher::BindUnaryRequest(this, &MetaServiceGRpc::Request##method);              \
        options.prepare = [this](auto &rpc, auto *context, const auto *req, auto *resp) {                              \
            return CheckFilter(filter_,                                                                                \
                               handler_,                                                                               \
                               meta_service_impl_,                                                                     \
                               leader_guard_before_registry_binding_,                                                  \
                               rpc,                                                                                    \
                               context,                                                                                \
                               *req,                                                                                   \
                               *resp) &&                                                                               \
                   (handler_ || Prepare##method(context, req, resp));                                                  \
        };                                                                                                             \
        options.run = [this](auto &, auto *context, const auto *req, auto *resp) {                                     \
            meta_service_impl_->method(context, req, resp);                                                            \
        };                                                                                                             \
        if (!dispatcher.RegisterUnaryMethod<Request, Response, kUseArena<Response>>(options)) {                        \
            return false;                                                                                              \
        }                                                                                                              \
    }
    KVCM_META_METHODS(ADD_METHOD)
#undef ADD_METHOD
    builder.RegisterService(this);
    return true;
}

bool MetaServiceGRpc::RegisterAsyncServices(grpc::ServerBuilder &builder,
                                            std::size_t poller_count,
                                            KvMetaServiceGRpc *kv_meta_service) {
    if (using_shared_dispatcher_ || owned_dispatcher_) {
        KVCM_LOG_ERROR("Meta gRPC service already registered with a dispatcher");
        return false;
    }
    auto dispatcher = std::make_unique<AsyncGrpcDispatcher>(executor_, GetMetricsRegistry());
    if (!dispatcher->Prepare(builder, poller_count) || !RegisterMethodsOnDispatcher(builder, *dispatcher) ||
        (kv_meta_service && !kv_meta_service->RegisterMethods(builder, *dispatcher)) || !dispatcher->StartPollers()) {
        return false;
    }
    owned_dispatcher_ = std::move(dispatcher);
    return true;
}

void MetaServiceGRpc::StartAccepting() {
    assert(!using_shared_dispatcher_);
    if (owned_dispatcher_) {
        owned_dispatcher_->StartAccepting();
    }
}

void MetaServiceGRpc::StopAccepting() {
    assert(!using_shared_dispatcher_);
    if (owned_dispatcher_) {
        owned_dispatcher_->StopAccepting();
    }
}

void MetaServiceGRpc::WaitForCalls() {
    assert(!using_shared_dispatcher_);
    if (owned_dispatcher_) {
        owned_dispatcher_->WaitForCalls();
    }
}

void MetaServiceGRpc::ShutdownCompletionQueueAndJoin() {
    assert(!using_shared_dispatcher_);
    if (owned_dispatcher_) {
        owned_dispatcher_->ShutdownCompletionQueueAndJoin();
    }
}

bool MetaServiceGRpc::PrepareRegisterInstance(RequestContext *request_context,
                                              const proto::meta::RegisterInstanceRequest *request,
                                              proto::meta::RegisterInstanceResponse *response) {
    request_context->InitMetricsCollector(KVCM_METRICS_COLLECTOR_(RegisterInstance));
    return true;
}

bool MetaServiceGRpc::PrepareGetInstanceInfo(RequestContext *request_context,
                                             const proto::meta::GetInstanceInfoRequest *request,
                                             proto::meta::GetInstanceInfoResponse *response) {
    request_context->InitMetricsCollector(KVCM_METRICS_COLLECTOR_(GetInstanceInfo));
    return true;
}

bool MetaServiceGRpc::PrepareGetCacheMeta(RequestContext *request_context,
                                          const proto::meta::GetCacheMetaRequest *request,
                                          proto::meta::GetCacheMetaResponse *response) {
    API_CONTEXT_GET_AND_INIT_COLLECTOR(GetCacheMeta, false);
    request_context->InitMetricsCollector(std::move(metrics_collector));
    return true;
}

bool MetaServiceGRpc::PrepareGetCacheLocation(RequestContext *request_context,
                                              const proto::meta::GetCacheLocationRequest *request,
                                              proto::meta::GetCacheLocationResponse *response) {
    API_CONTEXT_GET_AND_INIT_COLLECTOR(GetCacheLocation, false);
    request_context->InitMetricsCollector(std::move(metrics_collector));
    return true;
}

bool MetaServiceGRpc::PrepareGetCacheLocationsByBackend(RequestContext *request_context,
                                                        const proto::meta::GetCacheLocationsByBackendRequest *request,
                                                        proto::meta::GetCacheLocationsByBackendResponse *response) {
    API_CONTEXT_GET_AND_INIT_COLLECTOR(GetCacheLocationsByBackend, false);
    request_context->InitMetricsCollector(std::move(metrics_collector));
    return true;
}

bool MetaServiceGRpc::PrepareGetCacheLocationLen(RequestContext *request_context,
                                                 const proto::meta::GetCacheLocationLenRequest *request,
                                                 proto::meta::GetCacheLocationLenResponse *response) {
    API_CONTEXT_GET_AND_INIT_COLLECTOR(GetCacheLocationLen, false);
    request_context->InitMetricsCollector(std::move(metrics_collector));
    return true;
}

bool MetaServiceGRpc::PrepareStartWriteCache(RequestContext *request_context,
                                             const proto::meta::StartWriteCacheRequest *request,
                                             proto::meta::StartWriteCacheResponse *response) {
    API_CONTEXT_GET_AND_INIT_COLLECTOR(StartWriteCache, false);
    request_context->InitMetricsCollector(std::move(metrics_collector));
    return true;
}
bool MetaServiceGRpc::PrepareFinishWriteCache(RequestContext *request_context,
                                              const proto::meta::FinishWriteCacheRequest *request,
                                              proto::meta::CommonResponse *response) {
    API_CONTEXT_GET_AND_INIT_COLLECTOR(FinishWriteCache, false);
    request_context->InitMetricsCollector(std::move(metrics_collector));
    return true;
}
bool MetaServiceGRpc::PrepareRemoveCache(RequestContext *request_context,
                                         const proto::meta::RemoveCacheRequest *request,
                                         proto::meta::CommonResponse *response) {
    API_CONTEXT_GET_AND_INIT_COLLECTOR(RemoveCache, false);
    request_context->InitMetricsCollector(std::move(metrics_collector));
    return true;
}
bool MetaServiceGRpc::PrepareTrimCache(RequestContext *request_context,
                                       const proto::meta::TrimCacheRequest *request,
                                       proto::meta::CommonResponse *response) {
    API_CONTEXT_GET_AND_INIT_COLLECTOR(TrimCache, false);
    request_context->InitMetricsCollector(std::move(metrics_collector));
    return true;
}

bool MetaServiceGRpc::PrepareGetClusterInfo(RequestContext *request_context,
                                            const proto::meta::GetClusterInfoRequest *request,
                                            proto::meta::GetClusterInfoResponse *response) {
    // instance_id 可能尚未注册（如 RegisterInstance 之前），此时 fallback 到全局 collector
    auto metrics_collector = get_metrics_collector_from_map_for_GetClusterInfo(request->instance_id());
    if (metrics_collector == nullptr) {
        metrics_collector = KVCM_METRICS_COLLECTOR_(GetClusterInfo);
    }
    request_context->InitMetricsCollector(std::move(metrics_collector));
    return true;
}

bool MetaServiceGRpc::PrepareReportEvent(RequestContext *request_context,
                                         const proto::meta::ReportEventRequest *request,
                                         proto::meta::ReportEventResponse *response) {
    std::string metrics_type;
    auto metrics_collector = ResolveReportEventMetricsCollector(*request, metrics_type);
    request_context->InitMetricsCollector(std::move(metrics_collector));
    AttachReportEventTypeMetricsCollectors(*request, metrics_type, request_context);
    return true;
}

bool MetaServiceGRpc::PrepareGetHostCacheState(RequestContext *request_context,
                                               const proto::meta::GetHostCacheStateRequest *request,
                                               proto::meta::GetHostCacheStateResponse *response) {
    API_CONTEXT_GET_AND_INIT_COLLECTOR(GetHostCacheState, false);
    request_context->InitMetricsCollector(std::move(metrics_collector));
    return true;
}

} // namespace kv_cache_manager
