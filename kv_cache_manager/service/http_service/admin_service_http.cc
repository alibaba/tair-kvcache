#include "kv_cache_manager/service/http_service/admin_service_http.h"

#include <memory>
#include <rapidjson/document.h>
#include <string>
#include <utility>

#include "kv_cache_manager/common/logger.h"
#include "kv_cache_manager/common/request_context.h"
#include "kv_cache_manager/common/timestamp_util.h"
#include "kv_cache_manager/metrics/metrics_registry.h"
#include "kv_cache_manager/metrics/prometheus_exporter.h"
#include "kv_cache_manager/protocol/protobuf/admin_service.pb.h"
#include "kv_cache_manager/service/admin_service_impl.h"
#include "kv_cache_manager/service/util/common.h"
#include "kv_cache_manager/service/util/proto_message_json_util.h"

namespace kv_cache_manager {

AdminServiceHttp::AdminServiceHttp(std::shared_ptr<MetricsRegistry> metrics_registry,
                                   std::shared_ptr<AdminServiceImpl> admin_service_impl)
    : metrics_registry_(std::move(metrics_registry)), admin_service_impl_(std::move(admin_service_impl)) {}

AdminServiceHttp::AdminServiceHttp(std::shared_ptr<MetricsRegistry> metrics_registry,
                                   std::shared_ptr<AdminServiceImpl> admin_service_impl,
                                   bool enable_prometheus,
                                   const std::string &prometheus_prefix,
                                   const MetricsTags &prometheus_common_tags)
    : metrics_registry_(std::move(metrics_registry))
    , admin_service_impl_(std::move(admin_service_impl))
    , enable_prometheus_(enable_prometheus)
    , prometheus_prefix_(prometheus_prefix)
    , prometheus_common_tags_(prometheus_common_tags) {}

void AdminServiceHttp::Init() {
    // for storage APIs
    MAKE_SERVICE_METRICS_COLLECTOR(AddStorage);
    MAKE_SERVICE_METRICS_COLLECTOR(EnableStorage);
    MAKE_SERVICE_METRICS_COLLECTOR(DisableStorage);
    MAKE_SERVICE_METRICS_COLLECTOR(RemoveStorage);
    MAKE_SERVICE_METRICS_COLLECTOR(UpdateStorage);
    MAKE_SERVICE_METRICS_COLLECTOR(ListStorage);

    // for instance group APIs
    MAKE_SERVICE_METRICS_COLLECTOR(CreateInstanceGroup);
    MAKE_SERVICE_METRICS_COLLECTOR(UpdateInstanceGroup);
    MAKE_SERVICE_METRICS_COLLECTOR(RemoveInstanceGroup);
    MAKE_SERVICE_METRICS_COLLECTOR(GetInstanceGroup);
    MAKE_SERVICE_METRICS_COLLECTOR(ListInstanceGroup);

    // for cache APIs
    MAKE_SERVICE_METRICS_COLLECTOR(GetCacheMeta);
    MAKE_SERVICE_METRICS_COLLECTOR(RemoveCache);
    MAKE_SERVICE_METRICS_COLLECTOR(MigrateCache);

    // for instance APIs
    MAKE_SERVICE_METRICS_COLLECTOR(RegisterInstance);
    MAKE_SERVICE_METRICS_COLLECTOR(RemoveInstance);
    MAKE_SERVICE_METRICS_COLLECTOR(GetInstanceInfo);
    MAKE_SERVICE_METRICS_COLLECTOR(ListInstanceInfo);

    // for account APIs
    MAKE_SERVICE_METRICS_COLLECTOR(AddAccount);
    MAKE_SERVICE_METRICS_COLLECTOR(DeleteAccount);
    MAKE_SERVICE_METRICS_COLLECTOR(ListAccount);

    // for config snapshot APIs
    MAKE_SERVICE_METRICS_COLLECTOR(GenConfigSnapshot);
    MAKE_SERVICE_METRICS_COLLECTOR(LoadConfigSnapshot);

    // for metrics APIs
    MAKE_SERVICE_METRICS_COLLECTOR(GetMetrics);

    // for high availability APIs
    MAKE_SERVICE_METRICS_COLLECTOR(CheckHealth);
    MAKE_SERVICE_METRICS_COLLECTOR(GetManagerClusterInfo);
    MAKE_SERVICE_METRICS_COLLECTOR(LeaderDemote);
    MAKE_SERVICE_METRICS_COLLECTOR(GetLeaderElectorConfig);
    MAKE_SERVICE_METRICS_COLLECTOR(UpdateLeaderElectorConfig);

    // for logging control APIs
    MAKE_SERVICE_METRICS_COLLECTOR(UpdateLogger);
}

void AdminServiceHttp::RegisterPartitionTargetHandler(std::function<ErrorCode(uint32_t, uint32_t)> assign) {
    RegisterPostHandler(
        "/api/setPartitionTarget",
        [assign = std::move(assign)](coro_http::coro_http_request &req,
                                     coro_http::coro_http_response &res) -> async_simple::coro::Lazy<void> {
            const auto body = req.get_body();
            rapidjson::Document target;
            target.Parse(body.data(), body.size());
            res.add_header("Content-Type", "application/json");
            if (target.HasParseError() || !target.IsObject() || target.MemberCount() != 2 ||
                !target.HasMember("part_id") || !target["part_id"].IsUint() || !target.HasMember("part_count") ||
                !target["part_count"].IsUint() || target["part_id"].GetUint() >= target["part_count"].GetUint()) {
                res.set_status_and_content(coro_http::status_type::bad_request,
                                           R"({"error":"invalid partition target"})");
                co_return;
            }
            const auto ec = assign(target["part_id"].GetUint(), target["part_count"].GetUint());
            if (ec == EC_OK) {
                res.set_status_and_content(coro_http::status_type::ok, "{}");
            } else if (ec == EC_MISMATCH) {
                res.set_status_and_content(coro_http::status_type::conflict,
                                           R"({"error":"partition target conflict"})");
            } else {
                res.set_status_and_content(coro_http::status_type::service_unavailable,
                                           R"({"error":"assignment unavailable"})");
            }
            co_return;
        });
}

void AdminServiceHttp::RegisterHandler() {
    // Storage APIs
    REGISTER_HTTP_HANDLER_FOR_ADMIN_SERVICE(Post, addStorage, AddStorage, Common, AddStorage);
    REGISTER_HTTP_HANDLER_FOR_ADMIN_SERVICE(Post, enableStorage, EnableStorage, Common, EnableStorage);
    REGISTER_HTTP_HANDLER_FOR_ADMIN_SERVICE(Post, disableStorage, DisableStorage, Common, DisableStorage);
    REGISTER_HTTP_HANDLER_FOR_ADMIN_SERVICE(Post, removeStorage, RemoveStorage, Common, RemoveStorage);
    REGISTER_HTTP_HANDLER_FOR_ADMIN_SERVICE(Post, updateStorage, UpdateStorage, Common, UpdateStorage);
    REGISTER_HTTP_HANDLER_FOR_ADMIN_SERVICE(Post, listStorage, ListStorage, ListStorage, ListStorage);

    // Instance Group APIs
    REGISTER_HTTP_HANDLER_FOR_ADMIN_SERVICE(
        Post, createInstanceGroup, CreateInstanceGroup, Common, CreateInstanceGroup);
    REGISTER_HTTP_HANDLER_FOR_ADMIN_SERVICE(
        Post, updateInstanceGroup, UpdateInstanceGroup, Common, UpdateInstanceGroup);
    REGISTER_HTTP_HANDLER_FOR_ADMIN_SERVICE(
        Post, removeInstanceGroup, RemoveInstanceGroup, Common, RemoveInstanceGroup);
    REGISTER_HTTP_HANDLER_FOR_ADMIN_SERVICE(
        Post, getInstanceGroup, GetInstanceGroup, GetInstanceGroup, GetInstanceGroup);
    REGISTER_HTTP_HANDLER_FOR_ADMIN_SERVICE(
        Post, listInstanceGroup, ListInstanceGroup, ListInstanceGroup, ListInstanceGroup);

    // Cache APIs
    REGISTER_HTTP_HANDLER_FOR_ADMIN_SERVICE(Post, getCacheMeta, GetCacheMeta, GetCacheMeta, GetCacheMeta);
    REGISTER_HTTP_HANDLER_FOR_ADMIN_SERVICE(Post, removeCache, RemoveCache, Common, RemoveCache);
    REGISTER_HTTP_HANDLER_FOR_ADMIN_SERVICE(Post, migrateCache, MigrateCache, MigrateCache, MigrateCache);

    REGISTER_HTTP_HANDLER_FOR_ADMIN_SERVICE(Post, registerInstance, RegisterInstance, Common, RegisterInstance);
    REGISTER_HTTP_HANDLER_FOR_ADMIN_SERVICE(Post, removeInstance, RemoveInstance, Common, RemoveInstance);
    REGISTER_HTTP_HANDLER_FOR_ADMIN_SERVICE(Post, getInstanceInfo, GetInstanceInfo, GetInstanceInfo, GetInstanceInfo);
    REGISTER_HTTP_HANDLER_FOR_ADMIN_SERVICE(
        Post, listInstanceInfo, ListInstanceInfo, ListInstanceInfo, ListInstanceInfo);

    // Account APIs
    REGISTER_HTTP_HANDLER_FOR_ADMIN_SERVICE(Post, addAccount, AddAccount, Common, AddAccount);
    REGISTER_HTTP_HANDLER_FOR_ADMIN_SERVICE(Post, deleteAccount, DeleteAccount, Common, DeleteAccount);
    REGISTER_HTTP_HANDLER_FOR_ADMIN_SERVICE(Post, listAccount, ListAccount, ListAccount, ListAccount);

    // Config Snapshot APIs
    REGISTER_HTTP_HANDLER_FOR_ADMIN_SERVICE(
        Post, genConfigSnapshot, GenConfigSnapshot, ConfigSnapShot, GenConfigSnapshot);
    REGISTER_HTTP_HANDLER_FOR_ADMIN_SERVICE(Post, loadConfigSnapshot, LoadConfigSnapshot, Common, LoadConfigSnapshot);

    // Metrics API
    REGISTER_HTTP_HANDLER_FOR_ADMIN_SERVICE(Post, getMetrics, GetMetrics, GetMetrics, GetMetrics);

    // Prometheus metrics endpoint (GET /metrics)
    if (enable_prometheus_ && metrics_registry_) {
        RegisterGetHandler("/metrics",
                           [this](coro_http::coro_http_request &req,
                                  coro_http::coro_http_response &res) -> async_simple::coro::Lazy<void> {
                               std::string body = PrometheusExporter::Expose(
                                   *metrics_registry_, prometheus_prefix_, prometheus_common_tags_);
                               res.add_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8");
                               res.set_status_and_content(coro_http::status_type::ok, std::move(body));
                               co_return;
                           });
    }

    // Health check endpoint (GET /api/healthy)
    // 内部生成临时 trace_id，复用 AdminServiceHttp::CheckHealth 的真实健康判定逻辑。
    // 健康时返回 200 + {"status":"OK"}，不健康时返回 503 + 完整 CheckHealthResponse JSON。
    RegisterGetHandler("/api/healthy",
                       [this](coro_http::coro_http_request &req,
                              coro_http::coro_http_response &res) -> async_simple::coro::Lazy<void> {
                           proto::admin::CheckHealthRequest request;
                           request.set_trace_id("kvcm-healthy-" + std::to_string(TimestampUtil::GetCurrentTimeMs()));
                           proto::admin::CheckHealthResponse response;

                           CachedJsonResponse cached_response = this->CheckHealth(req.get_conn(), &request, &response);

                           res.add_header("Content-Type", "application/json");

                           const bool healthy =
                               response.header().status().code() == proto::admin::OK && response.is_health();
                           if (healthy) {
                               res.set_status_and_content(coro_http::status_type::ok, R"({"status":"OK"})");
                               co_return;
                           }

                           std::string body;
                           if (cached_response.has_value()) {
                               body = std::move(*cached_response);
                           } else if (!ProtoMessageJsonUtil::ToJson(&response, body)) {
                               body = R"({"status":"FAIL"})";
                           }
                           res.set_status_and_content(coro_http::status_type::service_unavailable, std::move(body));
                           co_return;
                       });

    // High Availability APIs
    REGISTER_HTTP_HANDLER_FOR_ADMIN_SERVICE(Post, checkHealth, CheckHealth, CheckHealth, CheckHealth);
    REGISTER_HTTP_HANDLER_FOR_ADMIN_SERVICE(
        Post, getManagerClusterInfo, GetManagerClusterInfo, GetManagerClusterInfo, GetManagerClusterInfo);
    REGISTER_HTTP_HANDLER_FOR_ADMIN_SERVICE(Post, leaderDemote, LeaderDemote, Common, LeaderDemote);
    REGISTER_HTTP_HANDLER_FOR_ADMIN_SERVICE(
        Post, getLeaderElectorConfig, GetLeaderElectorConfig, GetLeaderElectorConfig, GetLeaderElectorConfig);
    REGISTER_HTTP_HANDLER_FOR_ADMIN_SERVICE(
        Post, updateLeaderElectorConfig, UpdateLeaderElectorConfig, Common, UpdateLeaderElectorConfig);

    // logging control APIs
    REGISTER_HTTP_HANDLER_FOR_ADMIN_SERVICE(Post, updateLogger, UpdateLogger, Common, UpdateLogger);
}

CoroHttpService::CachedJsonResponse AdminServiceHttp::AddStorage(coro_http::coro_http_connection *http_conn,
                                                                 proto::admin::AddStorageRequest *request,
                                                                 proto::admin::CommonResponse *response) {
    API_CONTEXT_INIT_HTTP(AddStorage)
    KVCM_LOG_INFO("[traceId: %s] AddStorage [%s] called.",
                  request->trace_id().c_str(),
                  request->storage().global_unique_name().c_str());
    admin_service_impl_->AddStorage(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse AdminServiceHttp::EnableStorage(coro_http::coro_http_connection *http_conn,
                                                                    proto::admin::EnableStorageRequest *request,
                                                                    proto::admin::CommonResponse *response) {
    API_CONTEXT_INIT_HTTP(EnableStorage)
    KVCM_LOG_INFO("[traceId: %s] EnableStorage [%s] called.",
                  request->trace_id().c_str(),
                  request->storage_unique_name().c_str());
    admin_service_impl_->EnableStorage(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse AdminServiceHttp::DisableStorage(coro_http::coro_http_connection *http_conn,
                                                                     proto::admin::DisableStorageRequest *request,
                                                                     proto::admin::CommonResponse *response) {
    API_CONTEXT_INIT_HTTP(DisableStorage)
    KVCM_LOG_INFO("[traceId: %s] DisableStorage [%s] called.",
                  request->trace_id().c_str(),
                  request->storage_unique_name().c_str());
    admin_service_impl_->DisableStorage(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse AdminServiceHttp::RemoveStorage(coro_http::coro_http_connection *http_conn,
                                                                    proto::admin::RemoveStorageRequest *request,
                                                                    proto::admin::CommonResponse *response) {
    API_CONTEXT_INIT_HTTP(RemoveStorage)
    KVCM_LOG_INFO("[traceId: %s] RemoveStorage [%s] called.",
                  request->trace_id().c_str(),
                  request->storage_unique_name().c_str());
    admin_service_impl_->RemoveStorage(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse AdminServiceHttp::UpdateStorage(coro_http::coro_http_connection *http_conn,
                                                                    proto::admin::UpdateStorageRequest *request,
                                                                    proto::admin::CommonResponse *response) {
    API_CONTEXT_INIT_HTTP(UpdateStorage)
    KVCM_LOG_INFO("[traceId: %s] UpdateStorage [%s] called.",
                  request->trace_id().c_str(),
                  request->storage().global_unique_name().c_str());
    admin_service_impl_->UpdateStorage(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse AdminServiceHttp::ListStorage(coro_http::coro_http_connection *http_conn,
                                                                  proto::admin::ListStorageRequest *request,
                                                                  proto::admin::ListStorageResponse *response) {
    API_CONTEXT_INIT_HTTP(ListStorage)
    KVCM_LOG_INFO("[traceId: %s] ListStorage called.", request->trace_id().c_str());
    admin_service_impl_->ListStorage(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse
AdminServiceHttp::CreateInstanceGroup(coro_http::coro_http_connection *http_conn,
                                      proto::admin::CreateInstanceGroupRequest *request,
                                      proto::admin::CommonResponse *response) {
    API_CONTEXT_INIT_HTTP(CreateInstanceGroup)
    KVCM_LOG_INFO("[traceId: %s] CreateInstanceGroup [%s] called.",
                  request->trace_id().c_str(),
                  request->instance_group().name().c_str());
    admin_service_impl_->CreateInstanceGroup(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse
AdminServiceHttp::UpdateInstanceGroup(coro_http::coro_http_connection *http_conn,
                                      proto::admin::UpdateInstanceGroupRequest *request,
                                      proto::admin::CommonResponse *response) {
    API_CONTEXT_INIT_HTTP(UpdateInstanceGroup)
    KVCM_LOG_INFO("[traceId: %s] UpdateInstanceGroup [%s] called.",
                  request->trace_id().c_str(),
                  request->instance_group().name().c_str());
    admin_service_impl_->UpdateInstanceGroup(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse
AdminServiceHttp::RemoveInstanceGroup(coro_http::coro_http_connection *http_conn,
                                      proto::admin::RemoveInstanceGroupRequest *request,
                                      proto::admin::CommonResponse *response) {
    API_CONTEXT_INIT_HTTP(RemoveInstanceGroup)
    KVCM_LOG_INFO(
        "[traceId: %s] RemoveInstanceGroup [%s] called.", request->trace_id().c_str(), request->name().c_str());
    admin_service_impl_->RemoveInstanceGroup(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse
AdminServiceHttp::GetInstanceGroup(coro_http::coro_http_connection *http_conn,
                                   proto::admin::GetInstanceGroupRequest *request,
                                   proto::admin::GetInstanceGroupResponse *response) {
    API_CONTEXT_INIT_HTTP(GetInstanceGroup)
    KVCM_LOG_INFO("[traceId: %s] GetInstanceGroup [%s] called.", request->trace_id().c_str(), request->name().c_str());
    admin_service_impl_->GetInstanceGroup(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse
AdminServiceHttp::ListInstanceGroup(coro_http::coro_http_connection *http_conn,
                                    proto::admin::ListInstanceGroupRequest *request,
                                    proto::admin::ListInstanceGroupResponse *response) {
    API_CONTEXT_INIT_HTTP(ListInstanceGroup)
    KVCM_LOG_INFO("[traceId: %s] ListInstanceGroup called.", request->trace_id().c_str());
    admin_service_impl_->ListInstanceGroup(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse AdminServiceHttp::GetCacheMeta(coro_http::coro_http_connection *http_conn,
                                                                   proto::admin::GetCacheMetaRequest *request,
                                                                   proto::admin::GetCacheMetaResponse *response) {
    API_CONTEXT_INIT_HTTP(GetCacheMeta)
    KVCM_LOG_INFO("[traceId: %s] GetCacheMeta for instance [%s] called.",
                  request->trace_id().c_str(),
                  request->instance_id().c_str());
    admin_service_impl_->GetCacheMeta(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse AdminServiceHttp::RemoveCache(coro_http::coro_http_connection *http_conn,
                                                                  proto::admin::RemoveCacheRequest *request,
                                                                  proto::admin::CommonResponse *response) {
    API_CONTEXT_INIT_HTTP(RemoveCache)
    KVCM_LOG_INFO("[traceId: %s] RemoveCache for instance [%s] called.",
                  request->trace_id().c_str(),
                  request->instance_id().c_str());

    admin_service_impl_->RemoveCache(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse AdminServiceHttp::MigrateCache(coro_http::coro_http_connection *http_conn,
                                                                   proto::admin::MigrateCacheRequest *request,
                                                                   proto::admin::MigrateCacheResponse *response) {
    API_CONTEXT_INIT_HTTP(MigrateCache)
    KVCM_LOG_INFO("[traceId: %s] MigrateCache for instance [%s] called.",
                  request->trace_id().c_str(),
                  request->instance_id().c_str());

    admin_service_impl_->MigrateCache(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse AdminServiceHttp::RegisterInstance(coro_http::coro_http_connection *http_conn,
                                                                       proto::admin::RegisterInstanceRequest *request,
                                                                       proto::admin::CommonResponse *response) {
    API_CONTEXT_INIT_HTTP(RegisterInstance)
    KVCM_LOG_INFO("[traceId: %s] RegisterInstance for instance [%s] called.",
                  request->trace_id().c_str(),
                  request->instance_id().c_str());
    admin_service_impl_->RegisterInstance(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse AdminServiceHttp::RemoveInstance(coro_http::coro_http_connection *http_conn,
                                                                     proto::admin::RemoveInstanceRequest *request,
                                                                     proto::admin::CommonResponse *response) {
    API_CONTEXT_INIT_HTTP(RemoveInstance)
    KVCM_LOG_INFO("[traceId: %s] RemoveInstance for instance [%s] called.",
                  request->trace_id().c_str(),
                  request->instance_id().c_str());
    admin_service_impl_->RemoveInstance(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse AdminServiceHttp::GetInstanceInfo(coro_http::coro_http_connection *http_conn,
                                                                      proto::admin::GetInstanceInfoRequest *request,
                                                                      proto::admin::GetInstanceInfoResponse *response) {
    API_CONTEXT_INIT_HTTP(GetInstanceInfo)
    KVCM_LOG_INFO("[traceId: %s] GetInstanceInfo for instance [%s] called.",
                  request->trace_id().c_str(),
                  request->instance_id().c_str());
    admin_service_impl_->GetInstanceInfo(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse
AdminServiceHttp::ListInstanceInfo(coro_http::coro_http_connection *http_conn,
                                   proto::admin::ListInstanceInfoRequest *request,
                                   proto::admin::ListInstanceInfoResponse *response) {
    API_CONTEXT_INIT_HTTP(ListInstanceInfo)
    KVCM_LOG_INFO("[traceId: %s] ListInstanceInfo for instance_group [%s] called.",
                  request->trace_id().c_str(),
                  request->instance_group_name().c_str());

    admin_service_impl_->ListInstanceInfo(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse AdminServiceHttp::AddAccount(coro_http::coro_http_connection *http_conn,
                                                                 proto::admin::AddAccountRequest *request,
                                                                 proto::admin::CommonResponse *response) {
    API_CONTEXT_INIT_HTTP(AddAccount)
    KVCM_LOG_INFO("[traceId: %s] AddAccount for user_name [%s] called.",
                  request->trace_id().c_str(),
                  request->user_name().c_str());
    admin_service_impl_->AddAccount(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse AdminServiceHttp::DeleteAccount(coro_http::coro_http_connection *http_conn,
                                                                    proto::admin::DeleteAccountRequest *request,
                                                                    proto::admin::CommonResponse *response) {
    API_CONTEXT_INIT_HTTP(DeleteAccount)
    KVCM_LOG_INFO("[traceId: %s] DeleteAccount for user_name [%s] called.",
                  request->trace_id().c_str(),
                  request->user_name().c_str());

    admin_service_impl_->DeleteAccount(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse AdminServiceHttp::ListAccount(coro_http::coro_http_connection *http_conn,
                                                                  proto::admin::ListAccountRequest *request,
                                                                  proto::admin::ListAccountResponse *response) {
    API_CONTEXT_INIT_HTTP(ListAccount)
    KVCM_LOG_INFO("[traceId: %s] ListAccount called.", request->trace_id().c_str());

    admin_service_impl_->ListAccount(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse
AdminServiceHttp::GenConfigSnapshot(coro_http::coro_http_connection *http_conn,
                                    proto::admin::GenConfigSnapshotRequest *request,
                                    proto::admin::ConfigSnapShotResponse *response) {
    API_CONTEXT_INIT_HTTP(GenConfigSnapshot)
    KVCM_LOG_INFO("[traceId: %s] GenConfigSnapshot called.", request->trace_id().c_str());

    admin_service_impl_->GenConfigSnapshot(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse
AdminServiceHttp::LoadConfigSnapshot(coro_http::coro_http_connection *http_conn,
                                     proto::admin::LoadConfigSnapshotRequest *request,
                                     proto::admin::CommonResponse *response) {
    API_CONTEXT_INIT_HTTP(LoadConfigSnapshot)
    KVCM_LOG_INFO("[traceId: %s] LoadConfigSnapshot called.", request->trace_id().c_str());
    admin_service_impl_->LoadConfigSnapshot(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse AdminServiceHttp::GetMetrics(coro_http::coro_http_connection *http_conn,
                                                                 proto::admin::GetMetricsRequest *request,
                                                                 proto::admin::GetMetricsResponse *response) {
    API_CONTEXT_INIT_HTTP(GetMetrics)
    KVCM_LOG_INFO("[traceId: %s] GetMetrics called.", request->trace_id().c_str());
    admin_service_impl_->GetMetrics(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse AdminServiceHttp::CheckHealth(coro_http::coro_http_connection *http_conn,
                                                                  proto::admin::CheckHealthRequest *request,
                                                                  proto::admin::CheckHealthResponse *response) {
    API_CONTEXT_INIT_HTTP(CheckHealth)
    KVCM_LOG_DEBUG("[traceId: %s] CheckHealth called.", request->trace_id().c_str());
    admin_service_impl_->CheckHealth(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse
AdminServiceHttp::GetManagerClusterInfo(coro_http::coro_http_connection *http_conn,
                                        proto::admin::GetManagerClusterInfoRequest *request,
                                        proto::admin::GetManagerClusterInfoResponse *response) {
    API_CONTEXT_INIT_HTTP(GetManagerClusterInfo)
    KVCM_LOG_INFO("[traceId: %s] GetManagerClusterInfo called.", request->trace_id().c_str());
    admin_service_impl_->GetManagerClusterInfo(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse AdminServiceHttp::LeaderDemote(coro_http::coro_http_connection *http_conn,
                                                                   proto::admin::LeaderDemoteRequest *request,
                                                                   proto::admin::CommonResponse *response) {
    API_CONTEXT_INIT_HTTP(LeaderDemote)
    KVCM_LOG_INFO("[traceId: %s] LeaderDemote called.", request->trace_id().c_str());
    admin_service_impl_->LeaderDemote(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse
AdminServiceHttp::GetLeaderElectorConfig(coro_http::coro_http_connection *http_conn,
                                         proto::admin::GetLeaderElectorConfigRequest *request,
                                         proto::admin::GetLeaderElectorConfigResponse *response) {
    API_CONTEXT_INIT_HTTP(GetLeaderElectorConfig)
    KVCM_LOG_INFO("[traceId: %s] GetLeaderElectorConfig called.", request->trace_id().c_str());
    admin_service_impl_->GetLeaderElectorConfig(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse
AdminServiceHttp::UpdateLeaderElectorConfig(coro_http::coro_http_connection *http_conn,
                                            proto::admin::UpdateLeaderElectorConfigRequest *request,
                                            proto::admin::CommonResponse *response) {
    API_CONTEXT_INIT_HTTP(UpdateLeaderElectorConfig)
    KVCM_LOG_INFO("[traceId: %s] UpdateLeaderElectorConfig called.", request->trace_id().c_str());
    admin_service_impl_->UpdateLeaderElectorConfig(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

CoroHttpService::CachedJsonResponse AdminServiceHttp::UpdateLogger(coro_http::coro_http_connection *http_conn,
                                                                   proto::admin::UpdateLoggerRequest *request,
                                                                   proto::admin::CommonResponse *response) {
    API_CONTEXT_INIT_HTTP(UpdateLogger)
    KVCM_LOG_INFO("[traceId: %s] UpdateLogger called.", request->trace_id().c_str());
    admin_service_impl_->UpdateLogger(request_context, request, response);
    return request_context->TakeReusableResponseJson();
}

} // namespace kv_cache_manager
