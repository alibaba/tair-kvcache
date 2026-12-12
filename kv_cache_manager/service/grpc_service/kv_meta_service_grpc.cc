#include "kv_cache_manager/service/grpc_service/kv_meta_service_grpc.h"

#include <memory>
#include <utility>

#include "kv_cache_manager/common/request_context.h"
#include "kv_cache_manager/metrics/metrics_registry.h"
#include "kv_cache_manager/service/kv_meta_service_impl.h"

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
