#pragma once

#include <grpcpp/grpcpp.h>
#include <memory>

#include "src/master/metrics/metrics_collector.h"
#include "src/master/protocol/protobuf/kv_meta_service.grpc.pb.h"

namespace kv_cache_manager {

class AsyncGrpcDispatcher;
class KvMetaServiceImpl;
class MetricsRegistry;
class RequestContext;

using KvMetaRpc = proto::kv_meta::MetaService;
// Register async receives only for implemented RPCs. The generated base
// responds to Trim with UNIMPLEMENTED.
using KvMetaAsyncService = KvMetaRpc::WithAsyncMethod_RegisterInstance<
    KvMetaRpc::WithAsyncMethod_GetInstanceInfo<KvMetaRpc::WithAsyncMethod_Get<KvMetaRpc::WithAsyncMethod_PutStart<
        KvMetaRpc::WithAsyncMethod_PutFinish<KvMetaRpc::WithAsyncMethod_Remove<KvMetaRpc::Service>>>>>>;

class KvMetaServiceGRpc final : public KvMetaAsyncService {
public:
    KvMetaServiceGRpc(std::shared_ptr<MetricsRegistry> metrics_registry,
                      std::shared_ptr<KvMetaServiceImpl> service_impl);

    void Init();
    bool RegisterMethods(grpc::ServerBuilder &builder, AsyncGrpcDispatcher &dispatcher);

    void RegisterInstance(RequestContext *context,
                          const proto::kv_meta::RegisterInstanceRequest *request,
                          proto::kv_meta::RegisterInstanceResponse *response);
    void GetInstanceInfo(RequestContext *context,
                         const proto::kv_meta::GetInstanceInfoRequest *request,
                         proto::kv_meta::GetInstanceInfoResponse *response);
    void Get(RequestContext *context, const proto::kv_meta::GetRequest *request, proto::kv_meta::GetResponse *response);
    void PutStart(RequestContext *context,
                  const proto::kv_meta::PutStartRequest *request,
                  proto::kv_meta::PutStartResponse *response);
    void PutFinish(RequestContext *context,
                   const proto::kv_meta::PutFinishRequest *request,
                   proto::kv_meta::CommonResponse *response);
    void Remove(RequestContext *context,
                const proto::kv_meta::RemoveRequest *request,
                proto::kv_meta::CommonResponse *response);

private:
    std::shared_ptr<MetricsRegistry> metrics_registry_;
    std::shared_ptr<KvMetaServiceImpl> service_impl_;
    bool registered_ = false;

    // Keep KVMeta metrics disjoint from the original Meta/Admin APIs. In
    // particular, RegisterInstance and GetInstanceInfo already exist there.
    KVCM_DECLARE_METRICS_COLLECTOR_(KvMetaRegisterInstance);
    KVCM_DECLARE_METRICS_COLLECTOR_(KvMetaGetInstanceInfo);
    KVCM_DECLARE_METRICS_COLLECTOR_(KvMetaGet);
    KVCM_DECLARE_METRICS_COLLECTOR_(KvMetaPutStart);
    KVCM_DECLARE_METRICS_COLLECTOR_(KvMetaPutFinish);
    KVCM_DECLARE_METRICS_COLLECTOR_(KvMetaRemove);
};

} // namespace kv_cache_manager
