#include "src/master/service/meta_service_impl.h"

#include <algorithm>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "google/protobuf/message.h"
#include "rapidjson/stringbuffer.h"
#include "rapidjson/writer.h"
#include "src/master/common/error_code.h"
#include "src/master/common/logger.h"
#include "src/master/common/request_context.h"
#include "src/master/config/instance_info.h"
#include "src/master/config/leader_elector.h"
#include "src/master/config/node_endpoint_info.h"
#include "src/master/manager/cache_location_view.h"
#include "src/master/manager/cache_manager.h"
#include "src/master/manager/write_location_manager.h"
#include "src/master/protocol/protobuf/meta_service.pb.h"
#include "src/master/service/util/fault_injector.h"
#include "src/master/service/util/manager_message_proto_util.h"
#include "src/master/service/util/proto_message_json_util.h"
#include "src/master/service/util/service_call_guard.h"

// TODO(rui): move into common.h
#define API_CALL_GUARD_WITH_DEBUG(...) API_CALL_GUARD_IMPL(ServiceCallGuard service_call_guard, __VA_ARGS__)
#define API_CALL_GUARD_IMPL(guard,                                                                                     \
                            api_name,                                                                                  \
                            is_leader_only,                                                                            \
                            request_debug_expr,                                                                        \
                            response_debug_expr,                                                                       \
                            response_json_kind,                                                                        \
                            full_access_log_override)                                                                  \
    const bool force_full_access_log = (full_access_log_override);                                                     \
    const bool include_access_log_payload = access_log_options_.include_payload || force_full_access_log;              \
    request_context->set_api_name(api_name);                                                                           \
    response->mutable_header()->set_request_id(request_context->request_id());                                         \
    if (include_access_log_payload) {                                                                                  \
        request_context->set_request_debug_json(force_full_access_log ? BuildProtoMessageDebugJson(request)            \
                                                                      : (request_debug_expr));                         \
    }                                                                                                                  \
    Admission admission;                                                                                               \
    if (!AdmitRequest(is_leader_only, IsReplicaQuery(*request), admission)) {                                          \
        auto *header = response->mutable_header();                                                                     \
        auto *status = header->mutable_status();                                                                       \
        status->set_code(proto::meta::SERVER_NOT_LEADER);                                                              \
        status->set_message("Server is not leader"); /* TODO: return current leader info */                            \
        request_context->set_status_code(status->code());                                                              \
        KVCM_LOG_INFO("[traceId: %s] %s rejected: service not ready", request->trace_id().c_str(), api_name);          \
        SET_SPAN_TRACER_STR_IN_HEADER(request_context);                                                                \
        return;                                                                                                        \
    }                                                                                                                  \
    const RequestContext::ResponseJsonKind access_log_response_kind =                                                  \
        force_full_access_log ? RequestContext::ResponseJsonKind::kFullMessage : (response_json_kind);                 \
    if (include_access_log_payload || access_log_response_kind == RequestContext::ResponseJsonKind::kFullMessage) {    \
        request_context->set_response_debug_json_generator(                                                            \
            [response, full = force_full_access_log]() {                                                               \
                return full ? BuildProtoMessageDebugJson(response) : (response_debug_expr);                            \
            },                                                                                                         \
            access_log_response_kind);                                                                                 \
    }                                                                                                                  \
    guard(                                                                                                             \
        cache_manager_.get(),                                                                                          \
        request_context,                                                                                               \
        metrics_reporter_.get(),                                                                                       \
        include_access_log_payload,                                                                                    \
        [this, leader = is_leader_only && !admission.replica]() { DecrementRequestCount(leader); },                    \
        [this, response, request_context, admission]() {                                                               \
            if (is_leader_only && !AdmissionCurrent(admission)) {                                                      \
                response->Clear();                                                                                     \
                auto *header = response->mutable_header();                                                             \
                header->set_request_id(request_context->request_id());                                                 \
                header->mutable_status()->set_code(admission.replica ? proto::meta::SERVICE_NOT_READY                  \
                                                                     : proto::meta::SERVER_NOT_LEADER);                \
                header->mutable_status()->set_message(admission.replica                                                \
                                                          ? "Standby changed while processing the request"             \
                                                          : "Leadership changed while processing the request");        \
                request_context->set_status_code(header->status().code());                                             \
            }                                                                                                          \
        });                                                                                                            \
    /* Meta and Admin registrations are recorded together in CacheManager::RegisterInstance. */                        \
    if (is_leader_only && !admission.replica &&                                                                        \
        !std::is_same_v<decltype(request), const proto::meta::RegisterInstanceRequest *> && cache_manager_ &&          \
        !cache_manager_->RecordIdleInstanceAccess(request->instance_id())) {                                           \
        auto *header = response->mutable_header();                                                                     \
        auto *status = header->mutable_status();                                                                       \
        status->set_code(proto::meta::INSTANCE_NOT_EXIST);                                                             \
        status->set_message("instance removal in progress");                                                           \
        request_context->set_status_code(status->code());                                                              \
        SET_SPAN_TRACER_STR_IN_HEADER(request_context);                                                                \
        return;                                                                                                        \
    }

#define API_CALL_GUARD(api_name, is_leader_only)                                                                       \
    API_CALL_GUARD_WITH_DEBUG(api_name,                                                                                \
                              is_leader_only,                                                                          \
                              BuildProtoMessageDebugJson(request),                                                     \
                              BuildProtoMessageDebugJson(response),                                                    \
                              RequestContext::ResponseJsonKind::kFullMessage,                                          \
                              false)

#define SET_SPAN_TRACER_STR_IN_HEADER(request_context_pointer)                                                         \
    if (request_context_pointer->need_span_tracer()) {                                                                 \
        span_tracer.reset();                                                                                           \
        span_tracer_helper.reset();                                                                                    \
        std::string span_tracer_result = request_context_pointer->EndAndGetSpanTracerDebugStr();                       \
        KVCM_LOG_INFO("trace_id [%s], span_tracer_result [%s]]",                                                       \
                      request_context_pointer->trace_id().c_str(),                                                     \
                      span_tracer_result.c_str());                                                                     \
        header->set_tracer_result(span_tracer_result);                                                                 \
    }

// 这里的字段检测不包含任何基本数据类型，例如int32、int64、bool等
#define CHECK_REQUIRED_FIELDS_VALIDATION(api_name, manager_req, single_field)                                          \
    do {                                                                                                               \
        if ((single_field)) {                                                                                          \
            invalid_fields += "{" api_name ": {" manager_req "}}";                                                     \
        } else {                                                                                                       \
            /* invalid_fields 已在ValidateRequiredFields构造完成 */                                              \
        }                                                                                                              \
        status->set_code(proto::meta::INVALID_ARGUMENT);                                                               \
        status->set_message(invalid_fields);                                                                           \
        request_context->set_status_code(status->code());                                                              \
        KVCM_LOG_DEBUG("[traceId: %s] %s failed due to invalid %s fields: %s",                                         \
                       request->trace_id().c_str(),                                                                    \
                       api_name,                                                                                       \
                       manager_req,                                                                                    \
                       invalid_fields.c_str());                                                                        \
    } while (0)

#define CHECK_FAULT_INJECTION(api_name)                                                                                \
    do {                                                                                                               \
        auto fault_opt = kv_cache_manager::FaultInjector::GetInstance().GetFault(api_name, request->trace_id());       \
        if (fault_opt.has_value()) {                                                                                   \
            /* 当前method在当前trace_id下会触发故障 */                                                      \
            const auto &cfg = fault_opt.value();                                                                       \
            status->set_code(kv_cache_manager::proto::meta::INTERNAL_ERROR);                                           \
            status->set_message(api_name " fail due to fault injection");                                              \
            request_context->set_status_code(status->code());                                                          \
            KVCM_LOG_WARN("[traceId: %s] %s fail, fault trigger strategy: %s",                                         \
                          request_context->trace_id().c_str(),                                                         \
                          api_name,                                                                                    \
                          ToString(cfg.fault_trigger_strategy).c_str());                                               \
            SET_SPAN_TRACER_STR_IN_HEADER(request_context);                                                            \
            return;                                                                                                    \
        }                                                                                                              \
    } while (0)

namespace {
kv_cache_manager::proto::meta::ErrorCode ToMetaPbError(kv_cache_manager::ErrorCode ec, bool replica = false) {
    if (replica && ec == kv_cache_manager::EC_SERVICE_NOT_LEADER) {
        return kv_cache_manager::proto::meta::SERVICE_NOT_READY;
    }
    return kv_cache_manager::ToPbError<kv_cache_manager::proto::meta::ErrorCode>(ec);
}
} // anonymous namespace

namespace kv_cache_manager {

namespace {

RequestContext::JsonFragment BuildProtoMessageDebugJson(const google::protobuf::Message *message) {
    RequestContext::JsonFragment fragment;
    fragment.valid = ProtoMessageJsonUtil::ToJson(message, fragment.json);
    return fragment;
}

const char *FirstBlockKeyFromEvent(const proto::meta::EventItem &event) {
    if (event.has_block_add()) {
        return event.block_add().block_key().c_str();
    }
    if (event.has_block_delete()) {
        return event.block_delete().block_key().c_str();
    }
    if (event.has_block_snapshot() && event.block_snapshot().blocks_size() > 0) {
        return event.block_snapshot().blocks(0).block_key().c_str();
    }
    return "";
}

RequestContext::JsonFragment BuildReportEventRequestAccessLogSummary(const proto::meta::ReportEventRequest *request) {
    int node_register_count = 0;
    int heartbeat_count = 0;
    int host_down_count = 0;
    int block_add_count = 0;
    int block_delete_count = 0;
    int block_snapshot_count = 0;
    int unknown_count = 0;
    std::string first_event_type = "N/A";
    std::string first_block_key = "N/A";

    for (int i = 0; i < request->events_size(); ++i) {
        const auto &event = request->events(i);
        if (i == 0) {
            first_event_type = proto::meta::ReportEventType_Name(event.event_type());
            const char *block_key = FirstBlockKeyFromEvent(event);
            if (block_key[0] != '\0') {
                first_block_key = block_key;
            }
        }

        switch (event.event_type()) {
        case proto::meta::EVENT_NODE_REGISTER:
            ++node_register_count;
            break;
        case proto::meta::EVENT_HEARTBEAT:
            ++heartbeat_count;
            break;
        case proto::meta::EVENT_HOST_DOWN:
            ++host_down_count;
            break;
        case proto::meta::EVENT_BLOCK_ADD:
            ++block_add_count;
            break;
        case proto::meta::EVENT_BLOCK_DELETE:
            ++block_delete_count;
            break;
        case proto::meta::EVENT_BLOCK_SNAPSHOT:
            ++block_snapshot_count;
            break;
        default:
            ++unknown_count;
            break;
        }
    }

    rapidjson::StringBuffer sb;
    rapidjson::Writer<rapidjson::StringBuffer> writer(sb);
    writer.StartObject();
    writer.Key("trace_id");
    writer.String(request->trace_id().c_str());
    writer.Key("instance_id");
    writer.String(request->instance_id().c_str());
    writer.Key("host_ip_port");
    writer.String(request->host_ip_port().c_str());
    writer.Key("storage_type");
    writer.String(proto::meta::StorageType_Name(request->storage_type()).c_str());
    writer.Key("event_count");
    writer.Int(request->events_size());
    writer.Key("node_register_count");
    writer.Int(node_register_count);
    writer.Key("heartbeat_count");
    writer.Int(heartbeat_count);
    writer.Key("host_down_count");
    writer.Int(host_down_count);
    writer.Key("block_add_count");
    writer.Int(block_add_count);
    writer.Key("block_delete_count");
    writer.Int(block_delete_count);
    writer.Key("block_snapshot_count");
    writer.Int(block_snapshot_count);
    writer.Key("unknown_count");
    writer.Int(unknown_count);
    writer.Key("first_event_type");
    writer.String(first_event_type.c_str());
    writer.Key("first_block_key");
    writer.String(first_block_key.c_str());
    writer.EndObject();
    return {std::string(sb.GetString(), sb.GetSize()), true};
}

RequestContext::JsonFragment
BuildReportEventResponseAccessLogSummary(const proto::meta::ReportEventResponse *response) {
    int failed_item_count = 0;
    for (const auto item_result : response->item_results()) {
        if (item_result != proto::meta::OK) {
            ++failed_item_count;
        }
    }

    const auto &status = response->header().status();
    rapidjson::StringBuffer sb;
    rapidjson::Writer<rapidjson::StringBuffer> writer(sb);
    writer.StartObject();
    writer.Key("status_code");
    writer.String(proto::meta::ErrorCode_Name(status.code()).c_str());
    writer.Key("status_message");
    writer.String(status.message().c_str());
    writer.Key("item_results_count");
    writer.Int(response->item_results_size());
    writer.Key("failed_item_count");
    writer.Int(failed_item_count);
    writer.Key("extra_info_size");
    writer.Uint64(response->extra_info().size());
    writer.EndObject();
    return {std::string(sb.GetString(), sb.GetSize()), true};
}

RequestContext::JsonFragment
BuildGetHostCacheStateRequestAccessLogSummary(const proto::meta::GetHostCacheStateRequest *request) {
    rapidjson::StringBuffer sb;
    rapidjson::Writer<rapidjson::StringBuffer> writer(sb);
    writer.StartObject();
    writer.Key("trace_id");
    writer.String(request->trace_id().c_str());
    writer.Key("instance_id");
    writer.String(request->instance_id().c_str());
    writer.Key("query_type");
    writer.String(proto::meta::QueryType_Name(request->query_type()).c_str());
    writer.Key("key_count");
    writer.Int(request->block_cache_keys_size());
    if (request->block_cache_keys_size() > 0) {
        writer.Key("first_key");
        writer.Int64(request->block_cache_keys(0));
        writer.Key("last_key");
        writer.Int64(request->block_cache_keys(request->block_cache_keys_size() - 1));
    }
    writer.Key("medium_count");
    writer.Int(request->medium_size());
    writer.Key("top_k_host_count");
    writer.Int(request->top_k_host_count());
    writer.Key("backend_types");
    writer.StartArray();
    for (const auto type : request->backend_types()) {
        writer.String(proto::meta::StorageType_Name(static_cast<proto::meta::StorageType>(type)).c_str());
    }
    writer.EndArray();
    writer.EndObject();
    return {std::string(sb.GetString(), sb.GetSize()), true};
}

RequestContext::JsonFragment
BuildGetHostCacheStateResponseAccessLogSummary(const proto::meta::GetHostCacheStateResponse *response) {
    int64_t max_prefix_match_blocks = 0;
    for (const auto &host : response->hosts()) {
        max_prefix_match_blocks = std::max(max_prefix_match_blocks, host.local());
    }
    const auto &status = response->header().status();
    rapidjson::StringBuffer sb;
    rapidjson::Writer<rapidjson::StringBuffer> writer(sb);
    writer.StartObject();
    writer.Key("status_code");
    writer.String(proto::meta::ErrorCode_Name(status.code()).c_str());
    writer.Key("status_message");
    writer.String(status.message().c_str());
    writer.Key("returned_host_count");
    writer.Int(response->hosts_size());
    writer.Key("max_prefix_match_blocks");
    writer.Int64(max_prefix_match_blocks);
    writer.EndObject();
    return {std::string(sb.GetString(), sb.GetSize()), true};
}

} // namespace

MetaServiceImpl::MetaServiceImpl(std::shared_ptr<CacheManager> cache_manager,
                                 std::shared_ptr<MetricsReporter> metrics_reporter,
                                 std::shared_ptr<LeaderElector> leader_elector,
                                 AccessLogOptions access_log_options)
    : ServiceImplBase()
    , cache_manager_(std::move(cache_manager))
    , metrics_reporter_(std::move(metrics_reporter))
    , leader_elector_(std::move(leader_elector))
    , access_log_options_(access_log_options) {}

uint64_t MetaServiceImpl::ReplicaReadEpoch() const noexcept {
    if (!replica_store_ || !replica_read_epoch_ || CurrentLeaderRequestEpoch() != 0) {
        return 0;
    }
    try {
        return replica_read_epoch_();
    } catch (...) {
        return 0;
    }
}

bool MetaServiceImpl::AdmitRequest(bool leader_only, bool replica_query, Admission &admission) {
    if (CheckAndIncrementRequestCount(leader_only, &admission.epoch)) {
        return true;
    }
    admission.epoch = replica_query ? ReplicaReadEpoch() : 0;
    if (admission.epoch == 0) {
        return false;
    }
    // A standby read never joins the primary's handoff drain or accesses its sessions.
    admission.replica = replica_store_.get();
    return CheckAndIncrementRequestCount(false);
}

bool MetaServiceImpl::AdmissionCurrent(const Admission &admission) const noexcept {
    return admission.replica ? ReplicaReadEpoch() == admission.epoch : IsLeaderRequestEpochCurrent(admission.epoch);
}

void MetaServiceImpl::RegisterInstance(RequestContext *request_context,
                                       const proto::meta::RegisterInstanceRequest *request,
                                       proto::meta::RegisterInstanceResponse *response) {
    SPAN_TRACER(request_context);
    API_CALL_GUARD("RegisterInstance", true);
    auto *header = response->mutable_header();
    auto *status = header->mutable_status();
    CHECK_FAULT_INJECTION("RegisterInstance");

    // 参数验证
    std::string invalid_fields = "missing or invalid fields: ";
    if (request->instance_group().empty()) {
        CHECK_REQUIRED_FIELDS_VALIDATION("RegisterInstance", "instance_group", true);
        SET_SPAN_TRACER_STR_IN_HEADER(request_context);
        return;
    }
    if (request->instance_id().empty()) {
        CHECK_REQUIRED_FIELDS_VALIDATION("RegisterInstance", "instance_id", true);
        SET_SPAN_TRACER_STR_IN_HEADER(request_context);
        return;
    }
    if (request->block_size() <= 0) {
        CHECK_REQUIRED_FIELDS_VALIDATION("RegisterInstance", "block_size (must be > 0)", true);
        SET_SPAN_TRACER_STR_IN_HEADER(request_context);
        return;
    }
    if (!request->has_model_deployment()) {
        CHECK_REQUIRED_FIELDS_VALIDATION("RegisterInstance", "model_deployment", true);
        SET_SPAN_TRACER_STR_IN_HEADER(request_context);
        return;
    }
    // 调用Manager层获取注册实例的结果
    ModelDeployment model_deployment_req;
    ProtoConvert::ModelDeploymentFromProto(&request->model_deployment(), model_deployment_req);
    if (!model_deployment_req.ValidateRequiredFields(invalid_fields)) {
        CHECK_REQUIRED_FIELDS_VALIDATION("RegisterInstance", "ModelDeployment", false);
        SET_SPAN_TRACER_STR_IN_HEADER(request_context);
        return;
    }

    if (request->location_spec_infos().empty()) {
        CHECK_REQUIRED_FIELDS_VALIDATION("RegisterInstance", "location_spec_infos", true);
        SET_SPAN_TRACER_STR_IN_HEADER(request_context);
        return;
    }
    std::vector<LocationSpecInfo> location_spec_infos;
    ProtoConvert::LocationSpecInfosFromProto(request->location_spec_infos(), location_spec_infos);
    {
        const std::string original_invalid_fields = invalid_fields;
        for (size_t i = 0; i < location_spec_infos.size(); ++i) {
            std::string local_invalid_fields = "index " + std::to_string(i) + ": ";
            if (!location_spec_infos[i].ValidateRequiredFields(local_invalid_fields)) {
                invalid_fields += local_invalid_fields;
            }
        }
        if (invalid_fields != original_invalid_fields) {
            CHECK_REQUIRED_FIELDS_VALIDATION("RegisterInstance", "LocationSpecInfo", false);
            SET_SPAN_TRACER_STR_IN_HEADER(request_context);
            return;
        }
    }
    std::vector<LocationSpecGroup> location_spec_groups;
    ProtoConvert::LocationSpecGroupsFromProto(request->location_spec_groups(), location_spec_groups);
    auto [ec_info, storage_configs] =
        cache_manager_->RegisterInstance(request_context,
                                         request->instance_group(),
                                         request->instance_id(),
                                         request->block_size(),
                                         location_spec_infos,
                                         model_deployment_req,
                                         location_spec_groups,
                                         static_cast<CacheManager::QueryType>(request->default_query_type()));

    if (ec_info != EC_OK) {
        status->set_code(ToMetaPbError(ec_info));
        request_context->set_status_code(status->code());
        status->set_message("Failed to register instance, instance_group: " + request->instance_group() +
                            ", instance_id: " + request->instance_id() +
                            ", error: " + request_context->error_tracer()->ToJsonString());
        KVCM_LOG_ERROR("[traceId: %s] RegisterInstance failed, instance_group: %s, instance_id: %s, ec: %d",
                       request->trace_id().c_str(),
                       request->instance_group().c_str(),
                       request->instance_id().c_str(),
                       ec_info);
    } else {
        status->set_code(proto::meta::OK);
        request_context->set_status_code(status->code());
        status->set_message("Instance registered successfully");
        response->set_storage_configs(storage_configs);
        response->set_extra_info(cache_manager_->GetExtraInfo(request_context, request->instance_id()));
        KVCM_LOG_INFO("[traceId: %s] RegisterInstance succeeded, extra_info=%s",
                      request->trace_id().c_str(),
                      response->extra_info().c_str());
    }
    SET_SPAN_TRACER_STR_IN_HEADER(request_context);
}

void MetaServiceImpl::GetInstanceInfo(RequestContext *request_context,
                                      const proto::meta::GetInstanceInfoRequest *request,
                                      proto::meta::GetInstanceInfoResponse *response) {
    SPAN_TRACER(request_context);
    API_CALL_GUARD("GetInstanceInfo", true);
    auto *header = response->mutable_header();
    auto *status = header->mutable_status();
    std::string invalid_fields = "missing or invalid fields: ";
    if (request->instance_id().empty()) {
        CHECK_REQUIRED_FIELDS_VALIDATION("GetInstanceInfo", "instance_id", true);
        SET_SPAN_TRACER_STR_IN_HEADER(request_context);
        return;
    }
    // 调用Manager层获取实例信息的结果
    std::pair<ErrorCode, std::shared_ptr<const InstanceInfo>> get_instance_info =
        cache_manager_->GetInstanceInfo(request_context, request->instance_id());
    ErrorCode ec_info = get_instance_info.first;
    std::shared_ptr<const InstanceInfo> instance_info_ptr = get_instance_info.second;

    if (ec_info == ErrorCode::EC_INSTANCE_NOT_EXIST) {
        status->set_code(ToMetaPbError(ec_info));
        status->set_message(request_context->error_tracer()->ToJsonString());
        request_context->set_status_code(status->code());
        KVCM_LOG_INFO(
            "[traceId: %s] GetInstanceInfo %s not found", request->trace_id().c_str(), request->instance_id().c_str());
        SET_SPAN_TRACER_STR_IN_HEADER(request_context);
        return;
    }
    if (ec_info != ErrorCode::EC_OK) {
        status->set_code(ToMetaPbError(ec_info));
        status->set_message(request_context->error_tracer()->ToJsonString());
        request_context->set_status_code(status->code());
        KVCM_LOG_ERROR("[traceId: %s] GetInstanceInfo failed", request->trace_id().c_str());
        SET_SPAN_TRACER_STR_IN_HEADER(request_context);
        return;
    }

    status->set_code(proto::meta::OK);
    request_context->set_status_code(status->code());
    response->set_instance_group(instance_info_ptr->instance_group_name());
    ProtoConvert::InstanceInfoToProto(*instance_info_ptr, response->mutable_instance_info());
    KVCM_LOG_INFO("[traceId: %s] GetInstanceInfo succeeded", request->trace_id().c_str());
    SET_SPAN_TRACER_STR_IN_HEADER(request_context);
}

void MetaServiceImpl::GetCacheLocation(RequestContext *request_context,
                                       const proto::meta::GetCacheLocationRequest *request,
                                       proto::meta::GetCacheLocationResponse *response) {
    SPAN_TRACER(request_context);
    API_CALL_GUARD("GetCacheLocation", true);
    auto *header = response->mutable_header();
    auto *status = header->mutable_status();
    CHECK_FAULT_INJECTION("GetCacheLocation");
    std::string invalid_fields = "missing or invalid fields: ";
    if (request->instance_id().empty()) {
        CHECK_REQUIRED_FIELDS_VALIDATION("GetCacheLocation", "instance_id", true);
        SET_SPAN_TRACER_STR_IN_HEADER(request_context);
        return;
    }
    if (request->block_keys().empty() && request->token_ids().empty()) {
        CHECK_REQUIRED_FIELDS_VALIDATION("GetCacheLocation", "block_keys and token_ids", true);
        SET_SPAN_TRACER_STR_IN_HEADER(request_context);
        return;
    }
    BlockMask block_mask_req;
    ProtoConvert::BlockMaskFromProto(&request->block_mask(), block_mask_req);
    std::vector<std::string> location_spec_names;
    location_spec_names.reserve(request->location_spec_names_size());
    for (const auto &name : request->location_spec_names()) {
        location_spec_names.push_back(name);
    }

    std::pair<ErrorCode, CacheLocationViewVecWrapper> get_cache_meta = cache_manager_->GetCacheLocation(
        request_context,
        request->instance_id(),
        static_cast<CacheManager::QueryType>(request->query_type()),
        std::vector<int64_t>(request->block_keys().begin(), request->block_keys().end()),
        std::vector<int64_t>(request->token_ids().begin(), request->token_ids().end()),
        block_mask_req,
        request->sw_size(),
        location_spec_names,
        admission.replica);
    ErrorCode ec_info = get_cache_meta.first;
    const CacheLocationViewVec &cache_locations_res = get_cache_meta.second.cache_locations_view();
    if (ec_info != EC_OK) {
        status->set_code(ToMetaPbError(ec_info, admission.replica != nullptr));
        request_context->set_status_code(status->code());
        status->set_message("Failed to get cache locations : " + request_context->error_tracer()->ToJsonString());
        KVCM_LOG_ERROR("[traceId: %s] GetCacheLocation failed, ec: %d", request->trace_id().c_str(), ec_info);
    } else {
        response->mutable_locations()->Reserve(
            static_cast<int>(response->locations_size() + cache_locations_res.size()));
        for (const CacheLocationView &cache_location : cache_locations_res) {
            ProtoConvert::CacheLocationViewToProto(
                cache_location, response->add_locations(), request->include_checksums());
        }
        status->set_code(proto::meta::OK);
        request_context->set_status_code(status->code());
        status->set_message("Cache locations retrieved successfully");
        KVCM_LOG_INFO("[traceId: %s] GetCacheLocation succeeded, returned %d locations",
                      request->trace_id().c_str(),
                      response->locations_size());
    }
    SET_SPAN_TRACER_STR_IN_HEADER(request_context);
}

void MetaServiceImpl::GetCacheLocationsByBackend(RequestContext *request_context,
                                                 const proto::meta::GetCacheLocationsByBackendRequest *request,
                                                 proto::meta::GetCacheLocationsByBackendResponse *response) {
    SPAN_TRACER(request_context);
    API_CALL_GUARD("GetCacheLocationsByBackend", true);
    auto *header = response->mutable_header();
    auto *status = header->mutable_status();
    std::string invalid_fields = "missing or invalid fields: ";
    if (request->instance_id().empty()) {
        CHECK_REQUIRED_FIELDS_VALIDATION("GetCacheLocationsByBackend", "instance_id", true);
        SET_SPAN_TRACER_STR_IN_HEADER(request_context);
        return;
    }
    if (request->block_keys().empty() && request->token_ids().empty()) {
        CHECK_REQUIRED_FIELDS_VALIDATION("GetCacheLocationsByBackend", "block_keys and token_ids", true);
        SET_SPAN_TRACER_STR_IN_HEADER(request_context);
        return;
    }
    BlockMask block_mask_req;
    ProtoConvert::BlockMaskFromProto(&request->block_mask(), block_mask_req);
    std::vector<std::string> location_spec_names;
    location_spec_names.reserve(request->location_spec_names_size());
    for (const auto &name : request->location_spec_names()) {
        location_spec_names.push_back(name);
    }
    std::vector<BackendSelector> backend_selectors;
    backend_selectors.reserve(request->backend_selectors_size());
    for (const auto &sel : request->backend_selectors()) {
        DataStorageType backend_type = DataStorageType::DATA_STORAGE_TYPE_UNKNOWN;
        // StorageType is an open protobuf enum while DataStorageType uses an
        // uint8_t underlying type. Explicit conversion prevents an unknown
        // wire value such as 263 from truncating to L1P5 (7).
        ProtoConvert::DataStorageTypeFromProto(sel.backend_type(), backend_type);
        backend_selectors.push_back({
            backend_type,
            static_cast<LocationSelectStrategy>(sel.strategy()),
        });
    }

    auto [ec_info, batch_result] = cache_manager_->GetCacheLocationsByBackend(
        request_context,
        request->instance_id(),
        static_cast<CacheManager::QueryType>(request->query_type()),
        std::vector<int64_t>(request->block_keys().begin(), request->block_keys().end()),
        std::vector<int64_t>(request->token_ids().begin(), request->token_ids().end()),
        block_mask_req,
        request->sw_size(),
        location_spec_names,
        backend_selectors,
        admission.replica);
    if (ec_info != EC_OK) {
        status->set_code(ToMetaPbError(ec_info, admission.replica != nullptr));
        request_context->set_status_code(status->code());
        status->set_message("Failed to get batch cache locations : " + request_context->error_tracer()->ToJsonString());
        KVCM_LOG_ERROR("[traceId: %s] GetCacheLocationsByBackend failed, ec: %d", request->trace_id().c_str(), ec_info);
    } else {
        response->mutable_key_locations()->Reserve(
            static_cast<int>(response->key_locations_size() + batch_result.size()));
        for (const CacheLocationViewVecWrapper &wrapper : batch_result) {
            proto::meta::CacheLocationVector *key_locs_proto = response->add_key_locations();
            const CacheLocationViewVec &locations = wrapper.cache_locations_view();
            key_locs_proto->mutable_locations()->Reserve(static_cast<int>(locations.size()));
            for (const CacheLocationView &view : locations) {
                ProtoConvert::CacheLocationViewToProto(
                    view, key_locs_proto->add_locations(), request->include_checksums());
            }
        }
        status->set_code(proto::meta::OK);
        request_context->set_status_code(status->code());
        status->set_message("Batch cache locations retrieved successfully");
        KVCM_LOG_DEBUG("[traceId: %s] GetCacheLocationsByBackend succeeded, returned %zu keys",
                       request->trace_id().c_str(),
                       batch_result.size());
    }
    SET_SPAN_TRACER_STR_IN_HEADER(request_context);
}

void MetaServiceImpl::GetCacheLocationLen(RequestContext *request_context,
                                          const proto::meta::GetCacheLocationLenRequest *request,
                                          proto::meta::GetCacheLocationLenResponse *response) {
    SPAN_TRACER(request_context);
    API_CALL_GUARD("GetCacheLocationLen", true);
    auto *header = response->mutable_header();
    auto *status = header->mutable_status();
    CHECK_FAULT_INJECTION("GetCacheLocationLen");
    std::string invalid_fields = "missing or invalid fields: ";
    if (request->instance_id().empty()) {
        CHECK_REQUIRED_FIELDS_VALIDATION("GetCacheLocationLen", "instance_id", true);
        SET_SPAN_TRACER_STR_IN_HEADER(request_context);
        return;
    }
    if (request->block_keys().empty() && request->token_ids().empty()) {
        CHECK_REQUIRED_FIELDS_VALIDATION("GetCacheLocationLen", "block_keys and token_ids", true);
        SET_SPAN_TRACER_STR_IN_HEADER(request_context);
        return;
    }
    std::pair<ErrorCode, int64_t> get_cache_location_len_result = cache_manager_->GetCacheLocationLen(
        request_context,
        request->instance_id(),
        static_cast<CacheManager::QueryType>(request->query_type()),
        std::vector<int64_t>(request->block_keys().begin(), request->block_keys().end()),
        std::vector<int64_t>(request->token_ids().begin(), request->token_ids().end()),
        request->sw_size(),
        admission.replica);
    ErrorCode ec_info = get_cache_location_len_result.first;
    int64_t cache_location_len = get_cache_location_len_result.second;
    if (ec_info != EC_OK) {
        status->set_code(ToMetaPbError(ec_info, admission.replica != nullptr));
        request_context->set_status_code(status->code());
        status->set_message("Failed to get cache location length : " + request_context->error_tracer()->ToJsonString());
        KVCM_LOG_ERROR("[traceId: %s] GetCacheLocationLen failed, ec: %d", request->trace_id().c_str(), ec_info);
    } else {
        response->set_cache_location_len(cache_location_len);
        status->set_code(proto::meta::OK);
        request_context->set_status_code(status->code());
        status->set_message("Cache location length retrieved successfully");
        KVCM_LOG_INFO("[traceId: %s] GetCacheLocationLen succeeded, returned length %ld",
                      request->trace_id().c_str(),
                      cache_location_len);
    }
    SET_SPAN_TRACER_STR_IN_HEADER(request_context);
}

void MetaServiceImpl::GetCacheMeta(RequestContext *request_context,
                                   const proto::meta::GetCacheMetaRequest *request,
                                   proto::meta::GetCacheMetaResponse *response) {
    SPAN_TRACER(request_context);
    API_CALL_GUARD("GetCacheMeta", true);
    auto *header = response->mutable_header();
    auto *status = header->mutable_status();
    std::string invalid_fields = "missing or invalid fields: ";
    if (request->instance_id().empty()) {
        CHECK_REQUIRED_FIELDS_VALIDATION("GetCacheMeta", "instance_id", true);
        SET_SPAN_TRACER_STR_IN_HEADER(request_context);
        return;
    }
    if (request->block_keys().empty() && request->token_ids().empty()) {
        CHECK_REQUIRED_FIELDS_VALIDATION("GetCacheMeta", "block_keys and token_ids", true);
        SET_SPAN_TRACER_STR_IN_HEADER(request_context);
        return;
    }
    // 调用Manager层获取缓存元数据
    BlockMask block_mask_req;
    ProtoConvert::BlockMaskFromProto(&request->block_mask(), block_mask_req);
    std::pair<ErrorCode, CacheMetaVecWrapper> get_cache_meta =
        cache_manager_->GetCacheMeta(request_context,
                                     request->instance_id(),
                                     std::vector<int64_t>(request->block_keys().begin(), request->block_keys().end()),
                                     std::vector<int64_t>(request->token_ids().begin(), request->token_ids().end()),
                                     block_mask_req,
                                     request->detail_level(),
                                     admission.replica);
    ErrorCode ec_info = get_cache_meta.first;
    const CacheLocationViewVec &cache_locations_res = get_cache_meta.second.cache_locations_view();
    const std::vector<std::string> &metas_res = get_cache_meta.second.metas();

    if (ec_info != EC_OK) {
        status->set_code(ToMetaPbError(ec_info, admission.replica != nullptr));
        request_context->set_status_code(status->code());
        status->set_message("Failed to get cache metadata : " + request_context->error_tracer()->ToJsonString());
        KVCM_LOG_ERROR("[traceId: %s] GetCacheMeta failed", request->trace_id().c_str());
    } else {
        response->mutable_locations()->Reserve(
            static_cast<int>(response->locations_size() + cache_locations_res.size()));
        response->mutable_metas()->Reserve(static_cast<int>(response->metas_size() + metas_res.size()));
        for (const CacheLocationView &cache_location : cache_locations_res) {
            ProtoConvert::CacheLocationViewToProto(
                cache_location, response->add_locations(), request->include_checksums());
        }
        for (const std::string &meta : metas_res) {
            response->add_metas(meta);
        }
        status->set_code(proto::meta::OK);
        request_context->set_status_code(status->code());
        status->set_message("Cache metadata retrieved successfully");
        KVCM_LOG_INFO("[traceId: %s] GetCacheMeta succeeded, returned %d locations and %d metas",
                      request->trace_id().c_str(),
                      response->locations_size(),
                      response->metas_size());
    }
    SET_SPAN_TRACER_STR_IN_HEADER(request_context);
}

void MetaServiceImpl::StartWriteCache(RequestContext *request_context,
                                      const proto::meta::StartWriteCacheRequest *request,
                                      proto::meta::StartWriteCacheResponse *response) {
    SPAN_TRACER(request_context);
    API_CALL_GUARD("StartWriteCache", true);
    auto *header = response->mutable_header();
    auto *status = header->mutable_status();
    CHECK_FAULT_INJECTION("StartWriteCache");
    std::string invalid_fields = "missing or invalid fields: ";
    if (request->instance_id().empty()) {
        CHECK_REQUIRED_FIELDS_VALIDATION("StartWriteCache", "instance_id", true);
        SET_SPAN_TRACER_STR_IN_HEADER(request_context);
        return;
    }
    if (request->block_keys().empty() && request->token_ids().empty()) {
        CHECK_REQUIRED_FIELDS_VALIDATION("StartWriteCache", "block_keys and token_ids", true);
        SET_SPAN_TRACER_STR_IN_HEADER(request_context);
        return;
    }
    // 调用Manager层开始写入缓存
    // 处理location_spec_group_names参数
    std::vector<std::string> location_spec_group_names;
    location_spec_group_names.reserve(request->location_spec_group_names_size());
    for (const auto &name : request->location_spec_group_names()) {
        location_spec_group_names.push_back(name);
    }

    std::optional<CacheManager::StorageReplicaRequirement> storage_replica_requirement;
    if (request->has_storage_replica_requirement()) {
        storage_replica_requirement.emplace(CacheManager::StorageReplicaRequirement{});
        const auto &requirement = request->storage_replica_requirement();
        ProtoConvert::DataStorageTypeFromProto(requirement.storage_type(), storage_replica_requirement->storage_type);
        // Preserve invalid explicit enum numbers so they cannot become a valid exclusion-only request.
        if (!proto::meta::StorageType_IsValid(requirement.storage_type())) {
            storage_replica_requirement->storage_type = DataStorageType::COUNT;
        }
        storage_replica_requirement->min_location_count = requirement.min_location_count();
        for (const auto proto_type : requirement.excluded_storage_types()) {
            DataStorageType type = DataStorageType::DATA_STORAGE_TYPE_UNKNOWN;
            ProtoConvert::DataStorageTypeFromProto(static_cast<proto::meta::StorageType>(proto_type), type);
            storage_replica_requirement->excluded_storage_types.push_back(type);
        }
    }

    const auto &refresh_target =
        request->existing_key_meta_refresh_case() == proto::meta::StartWriteCacheRequest::kRefreshSkippedKeyMeta
            ? request->refresh_skipped_key_meta()
            : request->refresh_existing_key_meta();
    std::pair<ErrorCode, StartWriteCacheInfo> start_write_cache = cache_manager_->StartWriteCache(
        request_context,
        request->instance_id(),
        std::vector<int64_t>(request->block_keys().begin(), request->block_keys().end()),
        std::vector<int64_t>(request->token_ids().begin(), request->token_ids().end()),
        location_spec_group_names,
        request->write_timeout_seconds(),
        request->min_replica_count(),
        storage_replica_requirement,
        {request->cache_key_metas().begin(), request->cache_key_metas().end()},
        refresh_target);
    ErrorCode ec_info = start_write_cache.first;
    std::string write_session_id_res = start_write_cache.second.write_session_id();
    BlockMask block_mask_res = start_write_cache.second.block_mask();
    CacheLocationViewVecWrapper cache_locations_res(std::move(start_write_cache.second.locations_mut()));

    if (ec_info != EC_OK) {
        status->set_code(ToMetaPbError(ec_info));
        request_context->set_status_code(status->code());
        status->set_message("Failed to start write cache : " + request_context->error_tracer()->ToJsonString());
        KVCM_LOG_ERROR("[traceId: %s] StartWriteCache failed", request->trace_id().c_str());
    } else {
        response->set_write_session_id(write_session_id_res);
        auto *block_mask_meta = response->mutable_block_mask();
        ProtoConvert::BlockMaskToProto(block_mask_res, block_mask_meta);
        for (const auto &cache_location : cache_locations_res.cache_locations_view()) {
            auto *location_meta = response->add_locations();
            // StartWrite returns allocation URIs, not persisted integrity
            // metadata. Keep this legacy response checksum-free.
            ProtoConvert::CacheLocationViewToProto(cache_location, location_meta, false);
        }
        status->set_code(proto::meta::OK);
        request_context->set_status_code(status->code());
        status->set_message("Write cache session started successfully");
        KVCM_LOG_INFO("[traceId: %s] StartWriteCache succeeded, writeSessionId: %s, returned %d locations",
                      request->trace_id().c_str(),
                      write_session_id_res.c_str(),
                      response->locations_size());
    }
    SET_SPAN_TRACER_STR_IN_HEADER(request_context);
}

void MetaServiceImpl::FinishWriteCache(RequestContext *request_context,
                                       const proto::meta::FinishWriteCacheRequest *request,
                                       proto::meta::CommonResponse *response) {
    SPAN_TRACER(request_context);
    API_CALL_GUARD("FinishWriteCache", true);
    // 设置响应头
    auto *header = response->mutable_header();
    auto *status = header->mutable_status();
    CHECK_FAULT_INJECTION("FinishWriteCache");
    std::string invalid_fields = "missing or invalid fields: ";
    if (request->instance_id().empty()) {
        CHECK_REQUIRED_FIELDS_VALIDATION("FinishWriteCache", "instance_id", true);
        SET_SPAN_TRACER_STR_IN_HEADER(request_context);
        return;
    }
    if (request->write_session_id().empty()) {
        CHECK_REQUIRED_FIELDS_VALIDATION("FinishWriteCache", "write_session_id", true);
        SET_SPAN_TRACER_STR_IN_HEADER(request_context);
        return;
    }
    if (!request->has_success_blocks()) {
        CHECK_REQUIRED_FIELDS_VALIDATION("FinishWriteCache", "success_blocks", true);
        SET_SPAN_TRACER_STR_IN_HEADER(request_context);
        return;
    }
    BlockMask success_blocks_req;
    ProtoConvert::BlockMaskFromProto(&request->success_blocks(), success_blocks_req);
    std::vector<CacheManager::FinishWriteCacheOptions::ChecksumBatch> checksum_batches;
    checksum_batches.reserve(request->checksum_batches_size());
    for (const auto &proto_batch : request->checksum_batches()) {
        CacheManager::FinishWriteCacheOptions::ChecksumBatch batch;
        batch.location_spec_name = proto_batch.location_spec_name();
        batch.checksums.assign(proto_batch.checksums().begin(), proto_batch.checksums().end());
        checksum_batches.push_back(std::move(batch));
    }
    ErrorCode ec_info = cache_manager_->FinishWriteCache(
        request_context,
        request->instance_id(),
        request->write_session_id(),
        success_blocks_req,
        CacheManager::FinishWriteCacheOptions::WithChecksumBatches(std::move(checksum_batches)));

    if (ec_info != EC_OK) {
        status->set_code(ToMetaPbError(ec_info));
        request_context->set_status_code(status->code());
        status->set_message("Failed to finish write cache : " + request_context->error_tracer()->ToJsonString());
        KVCM_LOG_ERROR("[traceId: %s] FinishWriteCache failed", request->trace_id().c_str());
    } else {
        status->set_code(proto::meta::OK);
        request_context->set_status_code(status->code());
        status->set_message("Write cache session finished successfully");
        KVCM_LOG_INFO("[traceId: %s] FinishWriteCache succeeded, writeSessionId: %s",
                      request->trace_id().c_str(),
                      request->write_session_id().c_str());
    }
    SET_SPAN_TRACER_STR_IN_HEADER(request_context);
}

void MetaServiceImpl::RemoveCache(RequestContext *request_context,
                                  const proto::meta::RemoveCacheRequest *request,
                                  proto::meta::CommonResponse *response) {
    RemoveCacheAsync(request_context, request, response, {});
}

void MetaServiceImpl::RemoveCacheAsync(RequestContext *request_context,
                                       const proto::meta::RemoveCacheRequest *request,
                                       proto::meta::CommonResponse *response,
                                       std::function<void()> done) {
    // Keep the original leader epoch, metrics and span alive through admission.
    // Explicitly finalize them before either transport reads the response.
    struct Call {
        std::optional<ServiceCallGuard> guard;
        std::unique_ptr<SpanTracer> span;
        std::unique_ptr<SpanTracerHelper> helper;
    };
    auto call = std::make_shared<Call>();
    SPAN_TRACER(request_context);
    bool valid = false;
    const auto prepare = [&] {
        API_CALL_GUARD_IMPL(call->guard.emplace,
                            "RemoveCache",
                            true,
                            BuildProtoMessageDebugJson(request),
                            BuildProtoMessageDebugJson(response),
                            RequestContext::ResponseJsonKind::kFullMessage,
                            false);
        auto *header = response->mutable_header();
        auto *status = header->mutable_status();
        std::string invalid_fields = "missing or invalid fields: ";
        if (request->instance_id().empty()) {
            CHECK_REQUIRED_FIELDS_VALIDATION("RemoveCache", "instance_id", true);
        } else if (request->block_keys().empty() && request->token_ids().empty()) {
            CHECK_REQUIRED_FIELDS_VALIDATION("RemoveCache", "block_keys and token_ids", true);
        } else {
            valid = true;
            return;
        }
        SET_SPAN_TRACER_STR_IN_HEADER(request_context);
    };
    prepare();
    if (!valid) {
        call->guard.reset();
        if (done) {
            done();
        }
        return;
    }
    call->span = std::move(span_tracer);
    call->helper = std::move(span_tracer_helper);
    const bool async = static_cast<bool>(done);
    auto finish = [call, request_context, request, response, done = std::move(done)](ErrorCode ec) {
        auto *header = response->mutable_header();
        auto *status = header->mutable_status();
        auto span_tracer = std::move(call->span);
        auto span_tracer_helper = std::move(call->helper);
        try {
            if (ec == EC_OK) {
                status->set_code(proto::meta::OK);
                status->set_message("Cache removed successfully");
            } else if (ec == EC_OUT_OF_LIMIT) {
                status->set_code(proto::meta::SERVICE_BUSY);
                status->set_message("Too many pending cache removals");
            } else {
                status->set_code(ToMetaPbError(ec));
                status->set_message("Failed to remove cache : " + request_context->error_tracer()->ToJsonString());
                KVCM_LOG_ERROR("[traceId: %s] RemoveCache failed, ec=%d", request->trace_id().c_str(), ec);
            }
            SET_SPAN_TRACER_STR_IN_HEADER(request_context);
        } catch (...) {
            span_tracer.reset();
            span_tracer_helper.reset();
            status->set_code(proto::meta::INTERNAL_ERROR);
            status->clear_message();
        }
        request_context->set_status_code(status->code());
        call->guard.reset();
        if (done) {
            done();
        }
    };
    CacheManager::KeyVector keys(request->block_keys().begin(), request->block_keys().end());
    CacheManager::TokenIdsVector tokens(request->token_ids().begin(), request->token_ids().end());
    if (async) {
        return cache_manager_->RemoveCacheAsync(
            request_context, request->instance_id(), keys, tokens, std::move(finish));
    }
    BlockMask block_mask_req;
    ProtoConvert::BlockMaskFromProto(&request->block_mask(), block_mask_req);
    finish(cache_manager_->RemoveCache(request_context, request->instance_id(), keys, tokens, block_mask_req));
}

void MetaServiceImpl::TrimCache(RequestContext *request_context,
                                const proto::meta::TrimCacheRequest *request,
                                proto::meta::CommonResponse *response) {
    SPAN_TRACER(request_context);
    API_CALL_GUARD("TrimCache", true);
    auto *header = response->mutable_header();
    auto *status = header->mutable_status();
    std::string invalid_fields = "missing or invalid fields: ";
    if (request->instance_id().empty()) {
        CHECK_REQUIRED_FIELDS_VALIDATION("TrimCache", "instance_id", true);
        SET_SPAN_TRACER_STR_IN_HEADER(request_context);
        return;
    }
    // 对于TS_TIMESTAMP策略，需要验证时间戳参数
    if (request->strategy() == proto::meta::TS_UNSPECIFIED) {
        CHECK_REQUIRED_FIELDS_VALIDATION("TrimCache", "strategy", true);
        SET_SPAN_TRACER_STR_IN_HEADER(request_context);
        return;
    }
    // 调用Manager层
    ErrorCode ec_info = cache_manager_->TrimCache(request_context,
                                                  request->instance_id(),
                                                  request->strategy(),
                                                  request->begin_timestamp(),
                                                  request->end_timestamp());
    if (ec_info != EC_OK) {
        status->set_code(ToMetaPbError(ec_info));
        request_context->set_status_code(status->code());
        status->set_message("Failed to trim cache : " + request_context->error_tracer()->ToJsonString());
        KVCM_LOG_ERROR("[traceId: %s] TrimCache failed", request->trace_id().c_str());
    } else {
        status->set_code(proto::meta::OK);
        request_context->set_status_code(status->code());
        status->set_message("Cache trimmed successfully");
        KVCM_LOG_INFO("[traceId: %s] TrimCache succeeded", request->trace_id().c_str());
    }
    SET_SPAN_TRACER_STR_IN_HEADER(request_context);
}

void MetaServiceImpl::GetClusterInfo(RequestContext *request_context,
                                     const proto::meta::GetClusterInfoRequest *request,
                                     proto::meta::GetClusterInfoResponse *response) {
    SPAN_TRACER(request_context);
    API_CALL_GUARD("GetClusterInfo", false);
    auto *header = response->mutable_header();
    auto *status = header->mutable_status();

    if (!leader_elector_) {
        status->set_code(proto::meta::SERVICE_NOT_READY);
        status->set_message("Leader elector not initialized");
        request_context->set_status_code(status->code());
        return;
    }

    // Discovery on followers does not renew an instance. Before allowing
    // follower reads, account for their activity and in-flight work at removal.
    if (cache_manager_ && leader_elector_->IsLeader()) {
        cache_manager_->RecordIdleInstanceAccess(request->instance_id(), /*allow_closing=*/true);
    }
    std::string self_node_id = leader_elector_->GetSelfNodeID();
    std::string leader_node_id;
    NodeEndpointInfo node_info;
    ErrorCode endpoint_ec = EC_NOENT;
    if (ready_leader_provider_) {
        endpoint_ec = ready_leader_provider_(node_info);
        if (endpoint_ec != EC_OK) {
            response->set_self_node_id(self_node_id);
            status->set_code(proto::meta::SERVICE_NOT_READY);
            status->set_message("No Ready metadata leader is available");
            request_context->set_status_code(status->code());
            return;
        }
        leader_node_id = node_info.node_id();
    } else {
        leader_node_id = leader_elector_->GetLeaderNodeID();
        if (!leader_node_id.empty()) {
            endpoint_ec = leader_elector_->GetLeaderNodeInfo(node_info);
        }
    }
    response->set_self_node_id(self_node_id);
    response->set_leader_node_id(leader_node_id);
    if (endpoint_ec == EC_OK) {
        auto *endpoint = response->mutable_leader_endpoint();
        endpoint->set_node_id(node_info.node_id());
        endpoint->set_host(node_info.host());
        endpoint->set_meta_rpc_port(node_info.meta_rpc_port());
        endpoint->set_meta_http_port(node_info.meta_http_port());
        endpoint->set_custom_info(node_info.custom_info());
    }

    status->set_code(proto::meta::OK);
    request_context->set_status_code(status->code());
    KVCM_LOG_INFO("[traceId: %s] GetClusterInfo succeeded, self=%s, leader=%s",
                  request->trace_id().c_str(),
                  self_node_id.c_str(),
                  leader_node_id.c_str());
    SET_SPAN_TRACER_STR_IN_HEADER(request_context);
}

void MetaServiceImpl::ReportEvent(RequestContext *request_context,
                                  const proto::meta::ReportEventRequest *request,
                                  proto::meta::ReportEventResponse *response) {
    SPAN_TRACER(request_context);
    API_CALL_GUARD_WITH_DEBUG("ReportEvent",
                              true,
                              BuildReportEventRequestAccessLogSummary(request),
                              BuildReportEventResponseAccessLogSummary(response),
                              RequestContext::ResponseJsonKind::kAccessLogSummary,
                              access_log_options_.full_report_event);
    auto *header = response->mutable_header();

    KVCM_LOG_DEBUG("[traceId: %s] ReportEvent called, instance_id: %s, host_ip_port: %s, event_count: %d",
                   request->trace_id().c_str(),
                   request->instance_id().c_str(),
                   request->host_ip_port().c_str(),
                   request->events_size());

    auto ec = cache_manager_->ReportEvent(request_context, request, response);
    // Partial failures are logged once with bounded per-type/error counts by
    // CacheManager::ReportEvent. Keep this generic log for top-level failures.
    if (ec != EC_OK && ec != EC_PARTIAL_OK) {
        KVCM_LOG_WARN("[traceId: %s] ReportEvent failed, ec=%d", request->trace_id().c_str(), ec);
    }
    if (!request->instance_id().empty()) {
        response->set_extra_info(cache_manager_->GetExtraInfo(request_context, request->instance_id()));
    }
    request_context->set_status_code(header->status().code());
    SET_SPAN_TRACER_STR_IN_HEADER(request_context);
}

void MetaServiceImpl::GetHostCacheState(RequestContext *request_context,
                                        const proto::meta::GetHostCacheStateRequest *request,
                                        proto::meta::GetHostCacheStateResponse *response) {
    SPAN_TRACER(request_context);
    // TODO: Enable follower reads only after adding follower state recovery/synchronization
    // and query lifetime protection during demotion. Followers have no recovered registry
    // or searchers, and demotion clears them. Keep this request leader-only so
    // OnNoLongerLeader() drains in-flight queries before cleanup.
    API_CALL_GUARD_WITH_DEBUG("GetHostCacheState",
                              true,
                              BuildGetHostCacheStateRequestAccessLogSummary(request),
                              BuildGetHostCacheStateResponseAccessLogSummary(response),
                              RequestContext::ResponseJsonKind::kAccessLogSummary,
                              access_log_options_.full_get_host_cache_state);
    auto *header = response->mutable_header();
    auto *status = header->mutable_status();
    std::string invalid_fields = "missing or invalid fields: ";
    if (request->instance_id().empty()) {
        CHECK_REQUIRED_FIELDS_VALIDATION("GetHostCacheState", "instance_id", true);
        SET_SPAN_TRACER_STR_IN_HEADER(request_context);
        return;
    }
    if (request->block_cache_keys().empty()) {
        CHECK_REQUIRED_FIELDS_VALIDATION("GetHostCacheState", "block_cache_keys", true);
        SET_SPAN_TRACER_STR_IN_HEADER(request_context);
        return;
    }
    if (request->top_k_host_count() < 0) {
        CHECK_REQUIRED_FIELDS_VALIDATION("GetHostCacheState", "top_k_host_count (must be >= 0)", true);
        SET_SPAN_TRACER_STR_IN_HEADER(request_context);
        return;
    }

    std::vector<DataStorageType> backend_types;
    backend_types.reserve(request->backend_types_size());
    for (const auto type : request->backend_types()) {
        DataStorageType backend_type;
        ProtoConvert::DataStorageTypeFromProto(static_cast<proto::meta::StorageType>(type), backend_type);
        backend_types.push_back(backend_type);
    }

    CacheManager::KeyVector keys(request->block_cache_keys().begin(), request->block_cache_keys().end());
    std::vector<std::string> mediums(request->medium().begin(), request->medium().end());

    KVCM_LOG_DEBUG("[traceId: %s] GetHostCacheState called, instance_id: %s, block_cache_keys_count: %d",
                   request->trace_id().c_str(),
                   request->instance_id().c_str(),
                   request->block_cache_keys_size());

    auto [ec, host_matches] =
        cache_manager_->GetHostCacheState(request_context,
                                          request->instance_id(),
                                          static_cast<CacheManager::QueryType>(request->query_type()),
                                          keys,
                                          mediums,
                                          static_cast<size_t>(request->top_k_host_count()),
                                          backend_types);
    if (ec != EC_OK) {
        status->set_code(ToMetaPbError(ec));
        request_context->set_status_code(status->code());
        status->set_message("Failed to get host cache state: " + request_context->error_tracer()->ToJsonString());
        KVCM_LOG_ERROR("[traceId: %s] GetHostCacheState failed, ec: %d", request->trace_id().c_str(), ec);
    } else {
        response->mutable_hosts()->Reserve(static_cast<int>(response->hosts_size() + host_matches.size()));
        for (const CacheManager::HostCacheMatch &match : host_matches) {
            proto::meta::HostCacheMatch *host_match = response->add_hosts();
            host_match->set_host_ip_port(match.host_ip_port);
            host_match->set_local(match.local);
            host_match->set_global(match.global);
        }
        status->set_code(proto::meta::OK);
        request_context->set_status_code(status->code());
        status->set_message("Host cache state retrieved successfully");
        KVCM_LOG_DEBUG("[traceId: %s] GetHostCacheState succeeded, returned %d hosts",
                       request->trace_id().c_str(),
                       response->hosts_size());
    }
    SET_SPAN_TRACER_STR_IN_HEADER(request_context);
}

} // namespace kv_cache_manager
