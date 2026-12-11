#pragma once

#include <chrono>
#include <functional>
#include <grpcpp/server_context.h>
#include <grpcpp/support/status.h>

#include "src/master/common/timestamp_util.h"
#include "src/master/protocol/protobuf/meta_service.pb.h"

#define KVCM_META_METHODS(M)                                                                                           \
    M(RegisterInstance, RegisterInstanceRequest, RegisterInstanceResponse)                                             \
    M(GetInstanceInfo, GetInstanceInfoRequest, GetInstanceInfoResponse)                                                \
    M(GetCacheMeta, GetCacheMetaRequest, GetCacheMetaResponse)                                                         \
    M(GetCacheLocation, GetCacheLocationRequest, GetCacheLocationResponse)                                             \
    M(GetCacheLocationsByBackend, GetCacheLocationsByBackendRequest, GetCacheLocationsByBackendResponse)               \
    M(GetCacheLocationLen, GetCacheLocationLenRequest, GetCacheLocationLenResponse)                                    \
    M(StartWriteCache, StartWriteCacheRequest, StartWriteCacheResponse)                                                \
    M(FinishWriteCache, FinishWriteCacheRequest, CommonResponse)                                                       \
    M(UpdateCacheKeyMeta, UpdateCacheKeyMetaRequest, CommonResponse)                                                   \
    M(RemoveCache, RemoveCacheRequest, CommonResponse)                                                                 \
    M(TrimCache, TrimCacheRequest, CommonResponse)                                                                     \
    M(GetClusterInfo, GetClusterInfoRequest, GetClusterInfoResponse)                                                   \
    M(ReportEvent, ReportEventRequest, ReportEventResponse)                                                            \
    M(GetHostCacheState, GetHostCacheStateRequest, GetHostCacheStateResponse)
namespace kv_cache_manager {

inline proto::meta::Status *InitResponseStatus(const std::string &trace_id, proto::meta::CommonResponseHeader *header) {
    header->set_request_id(trace_id + "_" + std::to_string(TimestampUtil::GetCurrentTimeUs()));
    return header->mutable_status();
}

// Installed at startup. The transport retains the request and response until done.
class AsyncMetaHandler {
public:
    using Deadline = std::chrono::system_clock::time_point;
    using Done = std::function<void(grpc::Status)>;
    virtual ~AsyncMetaHandler() = default;
#define KVCM_HANDLE(method, request, response)                                                                         \
    virtual void Handle(const proto::meta::request &, proto::meta::response &, Deadline, Done) = 0;
    KVCM_META_METHODS(KVCM_HANDLE)
#undef KVCM_HANDLE
};

// A null context denotes a direct HTTP request. A null result admits the request.
class MetaRequestFilter {
public:
    virtual ~MetaRequestFilter() = default;
#define KVCM_CHECK(method, request, response)                                                                          \
    virtual const char *Reject(const grpc::ServerContext *, const proto::meta::request &) const = 0;
    KVCM_META_METHODS(KVCM_CHECK)
#undef KVCM_CHECK
};
} // namespace kv_cache_manager
