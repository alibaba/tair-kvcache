#include "kv_cache_manager/service/http_service/meta_service_http.h"

#include <charconv>
#include <memory>
#include <string>
#include <utility>

#include "kv_cache_manager/common/logger.h"
#include "kv_cache_manager/common/request_context.h"
#include "kv_cache_manager/metrics/metrics_registry.h"
#include "kv_cache_manager/protocol/protobuf/meta_service.pb.h"
#include "kv_cache_manager/service/meta_service_impl.h"
#include "kv_cache_manager/service/util/common.h"
#include "kv_cache_manager/service/util/report_event_json_parser.h"
#include "rapidjson/document.h"

namespace kv_cache_manager {

#define __NOTHING__ std::nullopt

namespace {
// Generic protobuf JSON parsing ignores unknown enum names. Keep that behavior
// for other fields, but never silently narrow a replica requirement's scope.
const char *ValidateReplicaTypeJson(std::string_view json) {
    rapidjson::Document document;
    document.Parse(json.data(), json.size());
    if (document.HasParseError() || !document.IsObject()) {
        return "invalid JSON for storage_replica_requirement";
    }
    const auto valid_type_name = [](const rapidjson::Value &value) {
        if (!value.IsString()) {
            // Non-string values are preserved or rejected by protobuf parsing;
            // their enum validity is checked by the existing Manager path.
            return true;
        }
        proto::meta::StorageType type;
        if (proto::meta::StorageType_Parse(std::string(value.GetString(), value.GetStringLength()), &type)) {
            return true;
        }
        int number = 0;
        const char *begin = value.GetString();
        const char *end = begin + value.GetStringLength();
        const auto parsed = std::from_chars(begin, end, number);
        return parsed.ec == std::errc() && parsed.ptr == end && proto::meta::StorageType_IsValid(number);
    };
    for (const auto &member : document.GetObject()) {
        const std::string_view name(member.name.GetString(), member.name.GetStringLength());
        if ((name != "storage_replica_requirement" && name != "storageReplicaRequirement") ||
            !member.value.IsObject()) {
            continue;
        }
        for (const auto &field : member.value.GetObject()) {
            const std::string_view field_name(field.name.GetString(), field.name.GetStringLength());
            if (field.value.IsNull()) {
                continue;
            }
            if (field_name == "storage_type" || field_name == "storageType") {
                if (!valid_type_name(field.value)) {
                    return "storage_replica_requirement.storage_type must be a known StorageType name or number";
                }
            } else if (field_name == "excluded_storage_types" || field_name == "excludedStorageTypes") {
                if (!field.value.IsArray()) {
                    return "storage_replica_requirement.excluded_storage_types must be an array";
                }
                for (const auto &value : field.value.GetArray()) {
                    if (!valid_type_name(value)) {
                        return "excluded_storage_types contains an unknown StorageType name or number";
                    }
                }
            }
        }
    }
    return nullptr;
}
} // namespace

MetaServiceHttp::MetaServiceHttp(std::shared_ptr<MetricsRegistry> metrics_registry,
                                 std::shared_ptr<MetaServiceImpl> meta_service_impl,
                                 std::shared_ptr<RegistryManager> registry_manager,
                                 std::shared_ptr<MetricsLifecycle> metrics_lifecycle)
    : MetaServiceMetricsBase(std::move(metrics_registry), registry_manager, std::move(metrics_lifecycle))
    , meta_service_impl_(std::move(meta_service_impl)) {}

void MetaServiceHttp::Init() { MetaServiceMetricsBase::InitMetrics(); }

void MetaServiceHttp::RegisterHandler() {
    REGISTER_HTTP_HANDLER_FOR_META_SERVICE(
        Post, registerInstance, RegisterInstance, RegisterInstance, RegisterInstance);
    REGISTER_HTTP_HANDLER_FOR_META_SERVICE(Post, getInstanceInfo, GetInstanceInfo, GetInstanceInfo, GetInstanceInfo);
    RegisterPostHandler(
        "/api/getCacheMeta",
        GetArenaHandler<MetaServiceHttp, proto::meta::GetCacheMetaRequest, proto::meta::GetCacheMetaResponse>(
            &MetaServiceHttp::GetCacheMeta, nullptr));
    RegisterPostHandler(
        "/api/getCacheLocation",
        GetArenaHandler<MetaServiceHttp, proto::meta::GetCacheLocationRequest, proto::meta::GetCacheLocationResponse>(
            &MetaServiceHttp::GetCacheLocation, nullptr));
    REGISTER_HTTP_HANDLER_FOR_META_SERVICE(
        Post, getCacheLocationLen, GetCacheLocationLen, GetCacheLocationLen, GetCacheLocationLen);
    RegisterPostHandler("/api/getCacheLocationsByBackend",
                        GetArenaHandler<MetaServiceHttp,
                                        proto::meta::GetCacheLocationsByBackendRequest,
                                        proto::meta::GetCacheLocationsByBackendResponse>(
                            &MetaServiceHttp::GetCacheLocationsByBackend, nullptr));
    RegisterPostHandler("/api/startWriteCache", [this](auto &req, auto &res) -> async_simple::coro::Lazy<void> {
        auto handler =
            GetHandler<MetaServiceHttp, proto::meta::StartWriteCacheRequest, proto::meta::StartWriteCacheResponse>(
                [&req](MetaServiceHttp *service, auto *connection, auto *request, auto *response) {
                    return service->StartWriteCache(connection, request, response, req.get_body());
                });
        co_await handler(req, res);
    });
    REGISTER_HTTP_HANDLER_FOR_META_SERVICE(Post, finishWriteCache, FinishWriteCache, Common, FinishWriteCache);
    REGISTER_HTTP_HANDLER_FOR_META_SERVICE(Post, updateCacheKeyMeta, UpdateCacheKeyMeta, Common, UpdateCacheKeyMeta);
    REGISTER_HTTP_HANDLER_FOR_META_SERVICE(Post, removeCache, RemoveCache, Common, RemoveCache);
    REGISTER_HTTP_HANDLER_FOR_META_SERVICE(Post, trimCache, TrimCache, Common, TrimCache);
    REGISTER_HTTP_HANDLER_FOR_META_SERVICE(Post, getClusterInfo, GetClusterInfo, GetClusterInfo, GetClusterInfo);
    RegisterPostHandler(
        "/api/reportEvent",
        GetArenaHandler<MetaServiceHttp, proto::meta::ReportEventRequest, proto::meta::ReportEventResponse>(
            &MetaServiceHttp::ReportEvent, &ReportEventJsonParser::FromMutableNullTerminatedJson));
    REGISTER_HTTP_HANDLER_FOR_META_SERVICE(
        Post, getHostCacheState, GetHostCacheState, GetHostCacheState, GetHostCacheState);
}

CoroHttpService::CachedJsonResponse MetaServiceHttp::RegisterInstance(coro_http::coro_http_connection *http_conn,
                                                                      proto::meta::RegisterInstanceRequest *request,
                                                                      proto::meta::RegisterInstanceResponse *response) {
    API_CONTEXT_INIT_HTTP(RegisterInstance);
    KVCM_LOG_INFO("[traceId: %s] RegisterInstance called with instance id: %s, instance group: %s",
                  request->trace_id().c_str(),
                  request->instance_id().c_str(),
                  request->instance_group().c_str());
    KVCM_LOG_DEBUG("[traceId: %s] RegisterInstance request details: %s",
                   request->trace_id().c_str(),
                   request->model_deployment().ShortDebugString().c_str());
    meta_service_impl_->RegisterInstance(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse MetaServiceHttp::GetInstanceInfo(coro_http::coro_http_connection *http_conn,
                                                                     proto::meta::GetInstanceInfoRequest *request,
                                                                     proto::meta::GetInstanceInfoResponse *response) {
    API_CONTEXT_INIT_HTTP(GetInstanceInfo);
    KVCM_LOG_INFO("[traceId: %s] GetInstanceInfo called with instance id: %s",
                  request->trace_id().c_str(),
                  request->instance_id().c_str());
    meta_service_impl_->GetInstanceInfo(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse MetaServiceHttp::GetCacheLocation(coro_http::coro_http_connection *http_conn,
                                                                      proto::meta::GetCacheLocationRequest *request,
                                                                      proto::meta::GetCacheLocationResponse *response) {
    API_CONTEXT_GET_COLLECTOR_AND_INIT_HTTP(GetCacheLocation, __NOTHING__);
    meta_service_impl_->GetCacheLocation(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse
MetaServiceHttp::GetCacheLocationLen(coro_http::coro_http_connection *http_conn,
                                     proto::meta::GetCacheLocationLenRequest *request,
                                     proto::meta::GetCacheLocationLenResponse *response) {
    API_CONTEXT_GET_COLLECTOR_AND_INIT_HTTP(GetCacheLocationLen, __NOTHING__);
    meta_service_impl_->GetCacheLocationLen(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse
MetaServiceHttp::GetCacheLocationsByBackend(coro_http::coro_http_connection *http_conn,
                                            proto::meta::GetCacheLocationsByBackendRequest *request,
                                            proto::meta::GetCacheLocationsByBackendResponse *response) {
    API_CONTEXT_GET_COLLECTOR_AND_INIT_HTTP(GetCacheLocationsByBackend, __NOTHING__);
    meta_service_impl_->GetCacheLocationsByBackend(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse MetaServiceHttp::GetCacheMeta(coro_http::coro_http_connection *http_conn,
                                                                  proto::meta::GetCacheMetaRequest *request,
                                                                  proto::meta::GetCacheMetaResponse *response) {
    API_CONTEXT_GET_COLLECTOR_AND_INIT_HTTP(GetCacheMeta, __NOTHING__);
    KVCM_LOG_INFO("[traceId: %s] GetCacheMeta called with instance id: %s, block keys count: %d, "
                  "token ids count: %d, detail level: %d",
                  request->trace_id().c_str(),
                  request->instance_id().c_str(),
                  request->block_keys_size(),
                  request->token_ids_size(),
                  request->detail_level());
    KVCM_LOG_DEBUG("[traceId: %s] GetCacheMeta request details: %s",
                   request->trace_id().c_str(),
                   request->ShortDebugString().c_str());
    meta_service_impl_->GetCacheMeta(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse MetaServiceHttp::StartWriteCache(coro_http::coro_http_connection *http_conn,
                                                                     proto::meta::StartWriteCacheRequest *request,
                                                                     proto::meta::StartWriteCacheResponse *response,
                                                                     std::string_view json_body) {
    API_CONTEXT_GET_COLLECTOR_AND_INIT_HTTP(StartWriteCache, __NOTHING__);
    if (request->has_storage_replica_requirement()) {
        if (const auto *error = ValidateReplicaTypeJson(json_body)) {
            auto *status = response->mutable_header()->mutable_status();
            status->set_code(proto::meta::INVALID_ARGUMENT);
            status->set_message(error);
            request_context->set_status_code(status->code());
            return __NOTHING__;
        }
    }
    KVCM_LOG_DEBUG("[traceId: %s] StartWriteCache request details: %s",
                   request->trace_id().c_str(),
                   request->ShortDebugString().c_str());
    meta_service_impl_->StartWriteCache(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse MetaServiceHttp::FinishWriteCache(coro_http::coro_http_connection *http_conn,
                                                                      proto::meta::FinishWriteCacheRequest *request,
                                                                      proto::meta::CommonResponse *response) {
    API_CONTEXT_GET_COLLECTOR_AND_INIT_HTTP(FinishWriteCache, __NOTHING__);
    KVCM_LOG_INFO("[traceId: %s] FinishWriteCache called with instance id: %s, write session id: %s",
                  request->trace_id().c_str(),
                  request->instance_id().c_str(),
                  request->write_session_id().c_str());
    KVCM_LOG_DEBUG("[traceId: %s] FinishWriteCache request details: %s",
                   request->trace_id().c_str(),
                   request->ShortDebugString().c_str());
    meta_service_impl_->FinishWriteCache(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse
MetaServiceHttp::UpdateCacheKeyMeta(coro_http::coro_http_connection *http_conn,
                                    proto::meta::UpdateCacheKeyMetaRequest *request,
                                    proto::meta::CommonResponse *response) {
    API_CONTEXT_GET_COLLECTOR_AND_INIT_HTTP(UpdateCacheKeyMeta, __NOTHING__);
    KVCM_LOG_DEBUG("[traceId: %s] UpdateCacheKeyMeta request details: %s",
                   request->trace_id().c_str(),
                   request->ShortDebugString().c_str());
    meta_service_impl_->UpdateCacheKeyMeta(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse MetaServiceHttp::RemoveCache(coro_http::coro_http_connection *http_conn,
                                                                 proto::meta::RemoveCacheRequest *request,
                                                                 proto::meta::CommonResponse *response) {
    API_CONTEXT_GET_COLLECTOR_AND_INIT_HTTP(RemoveCache, __NOTHING__);
    KVCM_LOG_INFO("[traceId: %s] RemoveCache called with instance id: %s, block keys count: %d, "
                  "token ids count: %d",
                  request->trace_id().c_str(),
                  request->instance_id().c_str(),
                  request->block_keys_size(),
                  request->token_ids_size());
    KVCM_LOG_DEBUG("[traceId: %s] RemoveCache request details: %s",
                   request->trace_id().c_str(),
                   request->ShortDebugString().c_str());
    meta_service_impl_->RemoveCache(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse MetaServiceHttp::TrimCache(coro_http::coro_http_connection *http_conn,
                                                               proto::meta::TrimCacheRequest *request,
                                                               proto::meta::CommonResponse *response) {
    API_CONTEXT_GET_COLLECTOR_AND_INIT_HTTP(TrimCache, __NOTHING__);
    KVCM_LOG_DEBUG("[traceId: %s] TrimCache request details: %s",
                   request->trace_id().c_str(),
                   request->ShortDebugString().c_str());
    meta_service_impl_->TrimCache(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse MetaServiceHttp::GetClusterInfo(coro_http::coro_http_connection *http_conn,
                                                                    proto::meta::GetClusterInfoRequest *request,
                                                                    proto::meta::GetClusterInfoResponse *response) {
    // instance_id 可能尚未注册（如 RegisterInstance 之前），此时 fallback 到全局 collector
    auto metrics_collector = get_metrics_collector_from_map_for_GetClusterInfo(request->instance_id());
    if (metrics_collector == nullptr) {
        metrics_collector = KVCM_METRICS_COLLECTOR_(GetClusterInfo);
    }
    API_CONTEXT_INIT(metrics_collector, GetHttpClientIp, http_conn)
    KVCM_LOG_DEBUG("[traceId: %s] GetClusterInfo request details: %s",
                   request->trace_id().c_str(),
                   request->ShortDebugString().c_str());
    meta_service_impl_->GetClusterInfo(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse MetaServiceHttp::ReportEvent(coro_http::coro_http_connection *http_conn,
                                                                 proto::meta::ReportEventRequest *request,
                                                                 proto::meta::ReportEventResponse *response) {
    std::string metrics_type;
    auto metrics_collector = ResolveReportEventMetricsCollector(*request, metrics_type);
    API_CONTEXT_INIT(metrics_collector, GetHttpClientIp, http_conn)
    std::string first_event_type = "N/A";
    std::string first_block_key = "N/A";
    if (request->events_size() > 0) {
        const auto &first_event = request->events(0);
        first_event_type = proto::meta::ReportEventType_Name(first_event.event_type());
        if (first_event.has_block_add()) {
            first_block_key = first_event.block_add().block_key();
        } else if (first_event.has_block_delete()) {
            first_block_key = first_event.block_delete().block_key();
        } else if (first_event.has_block_snapshot()) {
            if (first_event.block_snapshot().blocks_size() > 0) {
                first_block_key = first_event.block_snapshot().blocks(0).block_key();
            }
        }
    }
    KVCM_LOG_DEBUG("[traceId: %s] ReportEvent called, instance_id: %s, host_ip_port: %s, event_count: %d, "
                   "first_event_type: %s, first_block_key: %s",
                   request->trace_id().c_str(),
                   request->instance_id().c_str(),
                   request->host_ip_port().c_str(),
                   request->events_size(),
                   first_event_type.c_str(),
                   first_block_key.c_str());
    AttachReportEventTypeMetricsCollectors(*request, metrics_type, request_context);
    meta_service_impl_->ReportEvent(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse
MetaServiceHttp::GetHostCacheState(coro_http::coro_http_connection *http_conn,
                                   proto::meta::GetHostCacheStateRequest *request,
                                   proto::meta::GetHostCacheStateResponse *response) {
    API_CONTEXT_GET_COLLECTOR_AND_INIT_HTTP(GetHostCacheState, __NOTHING__);
    KVCM_LOG_DEBUG("[traceId: %s] GetHostCacheState called, instance_id: %s, block_cache_keys_count: %d",
                   request->trace_id().c_str(),
                   request->instance_id().c_str(),
                   request->block_cache_keys_size());
    meta_service_impl_->GetHostCacheState(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

} // namespace kv_cache_manager
