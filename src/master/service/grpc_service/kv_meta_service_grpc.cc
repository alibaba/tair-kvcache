#include "src/master/service/grpc_service/kv_meta_service_grpc.h"

#include <memory>
#include <string>
#include <utility>

#include "src/master/common/request_context.h"
#include "src/master/common/timestamp_util.h"
#include "src/master/metrics/metrics_registry.h"
#include "src/master/service/grpc_service/async_grpc_dispatcher.h"
#include "src/master/service/kv_meta_service_impl.h"
#include "src/master/service/service_request_executor.h"

namespace kv_cache_manager {

#define MAKE_KV_META_SERVICE_METRICS_COLLECTOR(method)                                                                 \
    KVCM_MAKE_METRICS_COLLECTOR_(                                                                                      \
        metrics_registry_, KvMeta##method, Service, (MetricsTags{{"api_name", "KvMeta." #method}}))

KvMetaServiceGRpc::KvMetaServiceGRpc(std::shared_ptr<MetricsRegistry> metrics_registry,
                                     std::shared_ptr<KvMetaServiceImpl> service_impl)
    : metrics_registry_(std::move(metrics_registry)), service_impl_(std::move(service_impl)) {}

void KvMetaServiceGRpc::Init() {
    MAKE_KV_META_SERVICE_METRICS_COLLECTOR(RegisterInstance);
    MAKE_KV_META_SERVICE_METRICS_COLLECTOR(GetInstanceInfo);
    MAKE_KV_META_SERVICE_METRICS_COLLECTOR(Get);
    MAKE_KV_META_SERVICE_METRICS_COLLECTOR(PutStart);
    MAKE_KV_META_SERVICE_METRICS_COLLECTOR(PutFinish);
    MAKE_KV_META_SERVICE_METRICS_COLLECTOR(Remove);
}

bool KvMetaServiceGRpc::RegisterMethods(grpc::ServerBuilder &builder, AsyncGrpcDispatcher &dispatcher) {
    builder.RegisterService(this);
    const auto queue_full = dispatcher.GetQueueFullCounter("kv_meta");
    const auto reject = [](const grpc::ServerContext &,
                           const auto &request,
                           const RequestContext *context,
                           auto &response,
                           ServiceRequestExecutor::SubmitResult reason) {
        auto *header = response.mutable_header();
        header->set_request_id(context ? context->request_id()
                                       : request.trace_id() + "_" + std::to_string(TimestampUtil::GetCurrentTimeUs()));
        const bool full = reason == ServiceRequestExecutor::SubmitResult::kFull;
        auto *status = header->mutable_status();
        status->set_code(full ? proto::kv_meta::SERVICE_BUSY : proto::kv_meta::SERVER_NOT_LEADER);
        status->set_message(full ? "service request queue is full" : "service is stopping");
        return grpc::Status::OK;
    };

    using Admission = ServiceRequestExecutor::Admission;
#define ADD_KV_META_METHOD(method, Req, Resp, policy)                                                                  \
    do {                                                                                                               \
        UnaryMethodOptions<proto::kv_meta::Req, proto::kv_meta::Resp> options;                                         \
        options.name = "KvMeta." #method;                                                                              \
        options.queue_full_counter = queue_full;                                                                       \
        options.request = [this](auto *rpc, auto *req, auto *writer, auto *cq, void *tag) {                            \
            Request##method(rpc, req, writer, cq, cq, tag);                                                            \
        };                                                                                                             \
        options.extract_trace_id = [](const auto &, const auto &req) { return req.trace_id(); };                       \
        options.run = [this](auto &, auto *context, const auto *req, auto *resp) { method(context, req, resp); };      \
        options.reject = reject;                                                                                       \
        options.admission = policy;                                                                                    \
        if (!dispatcher.RegisterUnaryMethod(options)) {                                                                \
            return false;                                                                                              \
        }                                                                                                              \
    } while (0)
    ADD_KV_META_METHOD(RegisterInstance, RegisterInstanceRequest, RegisterInstanceResponse, Admission::kRegular);
    ADD_KV_META_METHOD(GetInstanceInfo, GetInstanceInfoRequest, GetInstanceInfoResponse, Admission::kRegular);
    ADD_KV_META_METHOD(Get, GetRequest, GetResponse, Admission::kRegular);
    ADD_KV_META_METHOD(PutStart, PutStartRequest, PutStartResponse, Admission::kRegular);
    ADD_KV_META_METHOD(PutFinish, PutFinishRequest, CommonResponse, Admission::kFinalizer);
    ADD_KV_META_METHOD(Remove, RemoveRequest, CommonResponse, Admission::kRegular);
#undef ADD_KV_META_METHOD
    return true;
}

void KvMetaServiceGRpc::RegisterInstance(RequestContext *context,
                                         const proto::kv_meta::RegisterInstanceRequest *request,
                                         proto::kv_meta::RegisterInstanceResponse *response) {
    context->InitMetricsCollector(KVCM_METRICS_COLLECTOR_(KvMetaRegisterInstance));
    service_impl_->RegisterInstance(context, request, response);
}

void KvMetaServiceGRpc::GetInstanceInfo(RequestContext *context,
                                        const proto::kv_meta::GetInstanceInfoRequest *request,
                                        proto::kv_meta::GetInstanceInfoResponse *response) {
    context->InitMetricsCollector(KVCM_METRICS_COLLECTOR_(KvMetaGetInstanceInfo));
    service_impl_->GetInstanceInfo(context, request, response);
}

void KvMetaServiceGRpc::Get(RequestContext *context,
                            const proto::kv_meta::GetRequest *request,
                            proto::kv_meta::GetResponse *response) {
    context->InitMetricsCollector(KVCM_METRICS_COLLECTOR_(KvMetaGet));
    service_impl_->Get(context, request, response);
}

void KvMetaServiceGRpc::PutStart(RequestContext *context,
                                 const proto::kv_meta::PutStartRequest *request,
                                 proto::kv_meta::PutStartResponse *response) {
    context->InitMetricsCollector(KVCM_METRICS_COLLECTOR_(KvMetaPutStart));
    service_impl_->PutStart(context, request, response);
}

void KvMetaServiceGRpc::PutFinish(RequestContext *context,
                                  const proto::kv_meta::PutFinishRequest *request,
                                  proto::kv_meta::CommonResponse *response) {
    context->InitMetricsCollector(KVCM_METRICS_COLLECTOR_(KvMetaPutFinish));
    service_impl_->PutFinish(context, request, response);
}

void KvMetaServiceGRpc::Remove(RequestContext *context,
                               const proto::kv_meta::RemoveRequest *request,
                               proto::kv_meta::CommonResponse *response) {
    context->InitMetricsCollector(KVCM_METRICS_COLLECTOR_(KvMetaRemove));
    service_impl_->Remove(context, request, response);
}

#undef MAKE_KV_META_SERVICE_METRICS_COLLECTOR

} // namespace kv_cache_manager
