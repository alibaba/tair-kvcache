#include "kv_cache_manager/client/src/internal/stub/grpc_stub.h"

#include <algorithm>
#include <chrono>
#include <grpcpp/grpcpp.h>
#include <iomanip>
#include <locale>
#include <mutex>
#include <sstream>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "kv_cache_manager/client/src/internal/util/debug_string_util.h"
#include "kv_cache_manager/common/logger.h"
#include "kv_cache_manager/config/instance_info.h"
#include "kv_cache_manager/service/util/manager_message_proto_util.h"

#define CAT(a, b) CAT_IMPL(a, b)
#define CAT_IMPL(a, b) a##b

#define BASE_NARGS(...) BASE_NARGS_IMPL(__VA_ARGS__, 1, 0)
#define BASE_NARGS_IMPL(_1, N, ...) N

#define BASE_RETURN_0(ec, ...) ec
#define BASE_RETURN_1(ec, v1)                                                                                          \
    { ec, v1 }
#define BASE_RETURN(ec, ...) CAT(BASE_RETURN_, BASE_NARGS(__VA_ARGS__))(ec, __VA_ARGS__)

#define PREFIX_LOG(LEVEL, format, args...)                                                                             \
    KVCM_LOG_##LEVEL("trace_id [%s] instance [%s] | " format, trace_id.c_str(), instance_id.c_str(), ##args);

#define CHECK_GRPC_STATUS_BASE(grpc_status, ...)                                                                       \
    if (!grpc_status.ok()) {                                                                                           \
        PREFIX_LOG(WARN, "grpc error [%s], code [%d]", grpc_status.error_message().c_str(), grpc_status.error_code()); \
        return BASE_RETURN(ER_INVALID_GRPCSTATUS, __VA_ARGS__);                                                        \
    }
#define CHECK_GRPC_STATUS(grpc_status) CHECK_GRPC_STATUS_BASE(grpc_status)
#define CHECK_GRPC_STATUS_WITH_TYPE(grpc_status) CHECK_GRPC_STATUS_BASE(grpc_status, {})

#define CHECK_COMMON_HEADER_BASE(response, ...)                                                                        \
    if (!response.has_header() || !response.header().has_status()) {                                                   \
        PREFIX_LOG(WARN, "common response invalid");                                                                   \
        return BASE_RETURN(ER_SERVICE_NO_STATUS, __VA_ARGS__);                                                         \
    }                                                                                                                  \
    if (response.header().status().code() != proto::meta::ErrorCode::OK) {                                             \
        const auto &status = response.header().status();                                                               \
        ClientErrorCode client_ec = ToClientError(status.code());                                                      \
        PREFIX_LOG(WARN,                                                                                               \
                   "request_id [%s], service_err[%d], msg[%s], client_err [%d]",                                       \
                   response.header().request_id().c_str(),                                                             \
                   status.code(),                                                                                      \
                   status.message().c_str(),                                                                           \
                   client_ec);                                                                                         \
        return BASE_RETURN(client_ec, __VA_ARGS__);                                                                    \
    }
#define CHECK_COMMON_HEADER(response) CHECK_COMMON_HEADER_BASE(response)
#define CHECK_COMMON_HEADER_WITH_TYPE(response) CHECK_COMMON_HEADER_BASE(response, {})

#define GET_AND_CHECK_STUB_BASE(getter, ...)                                                                           \
    getter();                                                                                                          \
    if (stub == nullptr) {                                                                                             \
        PREFIX_LOG(ERROR, "no valid stub");                                                                            \
        return BASE_RETURN(ER_INVALID_STUB, __VA_ARGS__);                                                              \
    }
#define GET_AND_CHECK_STUB() GET_AND_CHECK_STUB_BASE(GetStub)
#define GET_AND_CHECK_STUB_WITH_TYPE() GET_AND_CHECK_STUB_BASE(GetStub, {})
#define GET_AND_CHECK_MATCH_STUB_WITH_TYPE() GET_AND_CHECK_STUB_BASE(GetMatchStub, {})

namespace {

kv_cache_manager::ClientErrorCode ToClientError(kv_cache_manager::proto::meta::ErrorCode service_error);

kv_cache_manager::Locations GenLocations(
    const google::protobuf::RepeatedPtrField<::kv_cache_manager::proto::meta::CacheLocation> &proto_locations,
    std::vector<std::string> *cache_key_metas = nullptr) {
    kv_cache_manager::Locations locations;
    locations.reserve(proto_locations.size());
    if (cache_key_metas) {
        cache_key_metas->reserve(proto_locations.size());
    }
    for (const auto &proto_location : proto_locations) {
        if (cache_key_metas) {
            cache_key_metas->push_back(proto_location.cache_key_meta());
        }
        const auto &location_specs = proto_location.location_specs();
        locations.push_back({});
        locations.back().reserve(location_specs.size());
        for (const auto &location_spec : location_specs) {
            locations.back().push_back({location_spec.name(), location_spec.uri()});
        }
    }
    return locations;
}

kv_cache_manager::ClientErrorCode
GenCacheLocation(const kv_cache_manager::Locations &locations,
                 google::protobuf::RepeatedPtrField<::kv_cache_manager::proto::meta::CacheLocation> *proto_locations) {
    if (locations.empty()) {
        return kv_cache_manager::ClientErrorCode::ER_OK;
    }
    for (const auto &location : locations) {
        auto *cache_location = proto_locations->Add();
        cache_location->set_type(::kv_cache_manager::proto::meta::StorageType::ST_UNSPECIFIED);
        cache_location->set_spec_size(-1);
        for (const auto &location_spec : location) {
            auto *spec = cache_location->add_location_specs();
            spec->set_name(location_spec.spec_name);
            spec->set_uri(location_spec.uri);
        }
    }
    return kv_cache_manager::ClientErrorCode::ER_OK;
}

template <typename ProtoMessage>
inline std::enable_if_t<std::is_base_of_v<google::protobuf::Message, ProtoMessage>>
SetCommonInfo(ProtoMessage &proto_message, const std::string &trace_id, const std::string &instance_id) {
    proto_message.set_trace_id(trace_id);
    proto_message.set_instance_id(instance_id);
}

template <typename ProtoMessage>
inline std::enable_if_t<std::is_base_of_v<google::protobuf::Message, ProtoMessage>>
SetKeysAndTokens(ProtoMessage &proto_message,
                 const std::string &trace_id,
                 const std::string &instance_id,
                 const kv_cache_manager::Stub::KeyVector &keys,
                 const kv_cache_manager::Stub::TokenIdsVector &tokens) {
    SetCommonInfo(proto_message, trace_id, instance_id);
    std::for_each(keys.begin(), keys.end(), [&proto_message](kv_cache_manager::Stub::KeyType key) {
        proto_message.add_block_keys(key);
    });
    std::for_each(tokens.begin(), tokens.end(), [&proto_message](kv_cache_manager::Stub::KeyType token) {
        proto_message.add_token_ids(token);
    });
}

kv_cache_manager::ClientErrorCode ToClientError(kv_cache_manager::proto::meta::ErrorCode service_error) {
    using namespace kv_cache_manager;
    static const std::unordered_map<kv_cache_manager::proto::meta::ErrorCode, kv_cache_manager::ClientErrorCode>
        error_map{{proto::meta::UNSUPPORTED, ER_SERVICE_UNSUPPORTED},
                  {proto::meta::INVALID_ARGUMENT, ER_SERVICE_INVALID_ARGUMENT},
                  {proto::meta::DUPLICATE_ENTITY, ER_SERVICE_DUPLICATE_ENTITY},
                  {proto::meta::INSTANCE_NOT_EXIST, ER_SERVICE_INSTANCE_NOT_EXIST},
                  {proto::meta::SERVER_NOT_LEADER, ER_SERVICE_NOT_LEADER},
                  {proto::meta::SERVICE_BUSY, ER_SERVICE_BUSY}};
    if (auto iter = error_map.find(service_error); iter != error_map.end()) {
        return iter->second;
    }
    return ER_SERVICE_INTERNAL_ERROR;
}

constexpr char kMatchMethods[] = R"([
    {"service":"kv_cache_manager.proto.meta.MetaService","method":"GetCacheLocation"},
    {"service":"kv_cache_manager.proto.meta.MetaService","method":"GetCacheLocationLen"},
    {"service":"kv_cache_manager.proto.meta.MetaService","method":"GetCacheLocationsByBackend"},
    {"service":"kv_cache_manager.proto.meta.MetaService","method":"GetHostCacheState"}
])";
constexpr char kAllMethods[] = R"([{"service":"kv_cache_manager.proto.meta.MetaService"}])";

} // namespace

namespace kv_cache_manager {

GrpcStub::GrpcStub(uint32_t retry_time, uint32_t call_timeout) : GrpcStub(retry_time, call_timeout, call_timeout) {}

GrpcStub::GrpcStub(uint32_t retry_time, uint32_t match_call_timeout, uint32_t default_call_timeout)
    : retry_time_(std::max(retry_time, static_cast<uint32_t>(1)))
    , match_call_timeout_(match_call_timeout > 0 ? match_call_timeout : kDefaultCallTimeoutMs)
    , default_call_timeout_(default_call_timeout > 0 ? default_call_timeout : kDefaultCallTimeoutMs) {}

grpc::ChannelArguments GrpcStub::BuildChannelArguments(bool use_local_subchannel_pool) const {
    grpc::ChannelArguments args;
    args.SetInt(GRPC_ARG_MAX_SEND_MESSAGE_LENGTH, -1);
    args.SetInt(GRPC_ARG_MAX_RECEIVE_MESSAGE_LENGTH, -1);
    args.SetInt(GRPC_ARG_MAX_CONCURRENT_STREAMS, 10000);
    args.SetInt(GRPC_ARG_KEEPALIVE_TIME_MS, 10000);
    args.SetInt(GRPC_ARG_KEEPALIVE_TIMEOUT_MS, 10000);
    args.SetInt(GRPC_ARG_KEEPALIVE_PERMIT_WITHOUT_CALLS, 1);
    if (use_local_subchannel_pool) {
        args.SetInt(GRPC_ARG_USE_LOCAL_SUBCHANNEL_POOL, 1);
    }

    // Keep retries and waitForReady on the channel. A service-config timeout can
    // shorten the explicit deadline: gRPC 1.19 reads the "030" in 0.030s as octal.
    std::ostringstream policy;
    policy.imbue(std::locale::classic());
    policy << std::fixed << std::setprecision(3) << R"({"methodConfig":[)";
    auto append_method_config = [&](const char *names, uint32_t timeout_ms) {
        policy << R"({"name":)" << names << R"(,"waitForReady":true)";
        if (retry_time_ > 1) {
            const float timeout = timeout_ms / 1000.0f;
            const float initial_backoff = std::max(timeout / (retry_time_ + 1.0f), 0.001f);
            const float max_backoff = initial_backoff * 2;
            policy << R"(,"retryPolicy":{"maxAttempts":)" << retry_time_ << R"(,"initialBackoff":")" << initial_backoff
                   << R"(s","maxBackoff":")" << max_backoff
                   << R"(s","backoffMultiplier":1.2,"retryableStatusCodes":["UNAVAILABLE"]})";
        }
        policy << "}";
    };
    if (match_call_timeout_ != default_call_timeout_) {
        append_method_config(kMatchMethods, match_call_timeout_);
        policy << ",";
    }
    append_method_config(kAllMethods, default_call_timeout_);
    policy << "]}";
    const auto policy_str = policy.str();
    KVCM_LOG_INFO("grpc channel policy [%s]", policy_str.c_str());
    args.SetServiceConfigJSON(policy_str);
    return args;
}

void GrpcStub::SetCallDeadline(grpc::ClientContext &context, uint32_t timeout_ms) {
    context.set_deadline(gpr_time_add(gpr_now(GPR_CLOCK_MONOTONIC), gpr_time_from_millis(timeout_ms, GPR_TIMESPAN)));
}

ClientErrorCode GrpcStub::AddConnection(const std::string &address, uint32_t connection_timeout) {
    auto args = BuildChannelArguments(/*use_local_subchannel_pool=*/false);
    uint32_t one_cnt_timeout = std::max(static_cast<uint32_t>(10), connection_timeout / retry_time_);
    uint32_t next_cnt_time = one_cnt_timeout;
    std::shared_ptr<grpc::Channel> channel;
    for (int i = 0; i < retry_time_; ++i) {
        channel = grpc::CreateCustomChannel(address, grpc::InsecureChannelCredentials(), args);
        if (channel->WaitForConnected(
                gpr_time_add(gpr_now(GPR_CLOCK_MONOTONIC), gpr_time_from_millis(next_cnt_time, GPR_TIMESPAN)))) {
            break;
        }
        next_cnt_time += one_cnt_timeout;
        KVCM_LOG_ERROR(
            "try [%d] connection to [%s] timeout, next timeout [%u ms]", i + 1, address.c_str(), next_cnt_time);
    }
    if (channel && channel->GetState(false) == GRPC_CHANNEL_READY) {
        KVCM_LOG_INFO("create connection to [%s] success", address.c_str());
        auto stub = std::make_shared<proto::meta::MetaService::Stub>(channel);
        {
            std::scoped_lock write_guard(stubs_mutex_);
            default_pool_.entries.push_back({channel, stub});
        }
        return ER_OK;
    }
    return ER_CONNECT_FAIL;
}

void GrpcStub::ExpandConnections(const std::string &address,
                                 uint32_t connection_timeout,
                                 uint32_t match_connection_num,
                                 uint32_t extra_default_connection_num) {
    if (match_connection_num == 0 && extra_default_connection_num == 0) {
        return;
    }
    auto args = BuildChannelArguments(/*use_local_subchannel_pool=*/true);
    auto start_connections = [&](uint32_t count) {
        std::vector<StubEntry> entries;
        entries.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            auto channel = grpc::CreateCustomChannel(address, grpc::InsecureChannelCredentials(), args);
            if (!channel) {
                KVCM_LOG_WARN("failed to create extra channel to [%s]", address.c_str());
                continue;
            }
            channel->GetState(true);
            entries.push_back({channel, std::make_shared<proto::meta::MetaService::Stub>(channel)});
        }
        return entries;
    };
    auto match_entries = start_connections(match_connection_num);
    auto extra_default_entries = start_connections(extra_default_connection_num);

    // Start all handshakes before waiting, with one deadline for both pools.
    const uint32_t wait_ms = std::max(connection_timeout, static_cast<uint32_t>(10));
    const gpr_timespec deadline =
        gpr_time_add(gpr_now(GPR_CLOCK_MONOTONIC), gpr_time_from_millis(wait_ms, GPR_TIMESPAN));
    auto wait_for_connections = [&](const std::vector<StubEntry> &entries) {
        size_t ready = 0;
        for (const auto &entry : entries) {
            if (entry.channel->WaitForConnected(deadline)) {
                ++ready;
            } else {
                KVCM_LOG_WARN("extra channel to [%s] not ready, keeping it for reconnect", address.c_str());
            }
        }
        return ready;
    };
    const size_t match_ready = wait_for_connections(match_entries);
    const size_t default_ready = wait_for_connections(extra_default_entries);
    {
        std::scoped_lock write_guard(stubs_mutex_);
        for (auto &entry : match_entries) {
            match_pool_.entries.push_back(std::move(entry));
        }
        for (auto &entry : extra_default_entries) {
            default_pool_.entries.push_back(std::move(entry));
        }
    }
    KVCM_LOG_INFO("expanded connections to [%s], match added [%zu] ready [%zu], default added [%zu] ready [%zu]",
                  address.c_str(),
                  match_entries.size(),
                  match_ready,
                  extra_default_entries.size(),
                  default_ready);
}

void GrpcStub::RemoveAllConnections() {
    std::scoped_lock write_guard(stubs_mutex_);
    default_pool_.entries.clear();
    match_pool_.entries.clear();
    default_pool_.next_index.store(0, std::memory_order_relaxed);
    match_pool_.next_index.store(0, std::memory_order_relaxed);
}

std::pair<ClientErrorCode, std::string> GrpcStub::RegisterInstance(const std::string &trace_id,
                                                                   const std::string instance_group,
                                                                   const std::string &instance_id,
                                                                   int32_t block_size,
                                                                   const LocationSpecInfoMap &location_spec_infos,
                                                                   const ModelDeployment &model_deployment,
                                                                   const LocationSpecGroups &location_spec_groups,
                                                                   QueryType default_query_type) {
    auto stub = GET_AND_CHECK_STUB_WITH_TYPE();
    proto::meta::RegisterInstanceRequest request;
    SetCommonInfo(request, trace_id, instance_id);
    request.set_instance_group(instance_group);
    request.set_block_size(block_size);
    request.set_default_query_type(static_cast<proto::meta::QueryType>(default_query_type));
    std::vector<LocationSpecInfo> info_vec;
    info_vec.reserve(location_spec_infos.size());
    std::for_each(location_spec_infos.begin(), location_spec_infos.end(), [&info_vec](const auto &info_pair) {
        info_vec.emplace_back(info_pair.first, info_pair.second);
    });
    ProtoConvert::LocationSpecInfosToProto(info_vec, request.mutable_location_spec_infos());
    ProtoConvert::ModelDeploymentToProto(model_deployment, request.mutable_model_deployment());
    std::vector<kv_cache_manager::LocationSpecGroup> kvcm_group_vec;
    kvcm_group_vec.reserve(location_spec_groups.size());
    std::for_each(location_spec_groups.begin(), location_spec_groups.end(), [&kvcm_group_vec](const auto &group_pair) {
        kvcm_group_vec.emplace_back(group_pair.first, group_pair.second);
    });
    ProtoConvert::LocationSpecGroupsToProto(kvcm_group_vec, request.mutable_location_spec_groups());
    grpc::ClientContext context;
    SetCallDeadline(context, default_call_timeout_);
    proto::meta::RegisterInstanceResponse response;
    auto grpc_status = stub->RegisterInstance(&context, request, &response);
    CHECK_GRPC_STATUS_WITH_TYPE(grpc_status);
    CHECK_COMMON_HEADER_WITH_TYPE(response);
    KVCM_LOG_DEBUG("register instance success, storage_config: %s", response.storage_configs().c_str());
    return {ER_OK, response.storage_configs()};
}

std::pair<ClientErrorCode, InstanceInfo> GrpcStub::GetInstanceInfo(const std::string &trace_id,
                                                                   const std::string &instance_id) {
    auto stub = GET_AND_CHECK_STUB_WITH_TYPE();
    proto::meta::GetInstanceInfoRequest request;
    SetCommonInfo(request, trace_id, instance_id);
    grpc::ClientContext context;
    SetCallDeadline(context, default_call_timeout_);
    proto::meta::GetInstanceInfoResponse response;
    auto grpc_status = stub->GetInstanceInfo(&context, request, &response);
    CHECK_GRPC_STATUS_WITH_TYPE(grpc_status);
    CHECK_COMMON_HEADER_WITH_TYPE(response);
    InstanceInfo instance_info;
    ProtoConvert::InstanceInfoFromProto(&response.instance_info(), instance_info);
    KVCM_LOG_DEBUG("get instance info success, instance_info: %s", instance_info.ToString().c_str());
    return {ER_OK, instance_info};
}

std::pair<ClientErrorCode, Metas> GrpcStub::GetCacheMeta(const std::string &trace_id,
                                                         const std::string &instance_id,
                                                         const KeyVector &keys,
                                                         const TokenIdsVector &tokens,
                                                         const BlockMask &block_mask,
                                                         int32_t detail_level) {
    auto stub = GET_AND_CHECK_STUB_WITH_TYPE();
    proto::meta::GetCacheMetaRequest request;
    SetKeysAndTokens(request, trace_id, instance_id, keys, tokens);
    ProtoConvert::BlockMaskToProto(block_mask, request.mutable_block_mask());
    request.set_detail_level(detail_level);
    grpc::ClientContext context;
    SetCallDeadline(context, default_call_timeout_);
    proto::meta::GetCacheMetaResponse response;
    auto grpc_status = stub->GetCacheMeta(&context, request, &response);
    CHECK_GRPC_STATUS_WITH_TYPE(grpc_status);
    CHECK_COMMON_HEADER_WITH_TYPE(response);
    auto locations = GenLocations(response.locations());
    std::vector<std::string> metas;
    std::for_each(
        response.metas().begin(), response.metas().end(), [&metas](const std::string &meta) { metas.push_back(meta); });
    KVCM_LOG_DEBUG("get cache meta success, locations: %s, metas: %s",
                   DebugStringUtil::ToString(locations).c_str(),
                   DebugStringUtil::ToString(metas).c_str());
    return {ER_OK, {locations, metas}};
}

std::pair<ClientErrorCode, Locations> GrpcStub::GetCacheLocation(const std::string &trace_id,
                                                                 const std::string &instance_id,
                                                                 QueryType query_type,
                                                                 const KeyVector &keys,
                                                                 const TokenIdsVector &tokens,
                                                                 const BlockMask &block_mask,
                                                                 int32_t sw_size,
                                                                 const std::vector<std::string> &location_spec_names,
                                                                 std::vector<std::string> *cache_key_metas) {
    if (cache_key_metas) {
        cache_key_metas->clear();
    }
    auto stub = GET_AND_CHECK_MATCH_STUB_WITH_TYPE();
    proto::meta::GetCacheLocationRequest request;
    request.set_query_type(static_cast<proto::meta::QueryType>(query_type));
    request.set_sw_size(sw_size);
    SetKeysAndTokens(request, trace_id, instance_id, keys, tokens);
    // 添加location_spec_names参数
    for (const auto &name : location_spec_names) {
        request.add_location_spec_names(name);
    }

    ProtoConvert::BlockMaskToProto(block_mask, request.mutable_block_mask());
    grpc::ClientContext context;
    SetCallDeadline(context, match_call_timeout_);
    proto::meta::GetCacheLocationResponse response;
    auto grpc_status = stub->GetCacheLocation(&context, request, &response);
    CHECK_GRPC_STATUS_WITH_TYPE(grpc_status);
    CHECK_COMMON_HEADER_WITH_TYPE(response);
    auto locations = GenLocations(response.locations(), cache_key_metas);
    KVCM_LOG_DEBUG("get cache location success, locations: %s", DebugStringUtil::ToString(locations).c_str());
    return {ER_OK, std::move(locations)};
}

std::pair<ClientErrorCode, int64_t> GrpcStub::GetCacheLocationLen(const std::string &trace_id,
                                                                  const std::string &instance_id,
                                                                  QueryType query_type,
                                                                  const KeyVector &keys,
                                                                  const TokenIdsVector &tokens,
                                                                  int32_t sw_size) {
    auto stub = GET_AND_CHECK_MATCH_STUB_WITH_TYPE();
    proto::meta::GetCacheLocationLenRequest request;
    request.set_query_type(static_cast<proto::meta::QueryType>(query_type));
    request.set_sw_size(sw_size);
    SetKeysAndTokens(request, trace_id, instance_id, keys, tokens);
    grpc::ClientContext context;
    SetCallDeadline(context, match_call_timeout_);
    proto::meta::GetCacheLocationLenResponse response;
    auto grpc_status = stub->GetCacheLocationLen(&context, request, &response);
    CHECK_GRPC_STATUS_WITH_TYPE(grpc_status);
    CHECK_COMMON_HEADER_WITH_TYPE(response);
    int64_t cache_location_len = response.cache_location_len();
    KVCM_LOG_DEBUG("get cache location length success, length: %ld", cache_location_len);
    return {ER_OK, cache_location_len};
}

std::pair<ClientErrorCode, WriteLocation>
GrpcStub::StartWriteCache(const std::string &trace_id,
                          const std::string &instance_id,
                          const KeyVector &keys,
                          const TokenIdsVector &tokens,
                          const std::vector<std::string> &location_spec_group_names,
                          int64_t write_timeout_seconds,
                          int32_t min_replica_count,
                          std::optional<StorageReplicaRequirement> storage_replica_requirement,
                          const std::vector<std::string> &cache_key_metas,
                          const std::string &refresh_existing_key_meta,
                          const std::string &session_id) {
    if (min_replica_count < 0 || (!cache_key_metas.empty() && !keys.empty() && cache_key_metas.size() != keys.size())) {
        return {ER_INVALID_PARAMS, {}};
    }
    if (storage_replica_requirement) {
        const auto &requirement = *storage_replica_requirement;
        const auto type = static_cast<proto::meta::StorageType>(requirement.storage_type);
        const bool has_type = type != proto::meta::ST_UNSPECIFIED;
        if (min_replica_count != 0 || requirement.min_location_count <= 0 ||
            has_type == !requirement.excluded_storage_types.empty() || !proto::meta::StorageType_IsValid(type) ||
            type == proto::meta::ST_EVENT_REPORT_L1P5 || type == proto::meta::ST_EVENT_REPORT_L2 ||
            std::any_of(requirement.excluded_storage_types.begin(),
                        requirement.excluded_storage_types.end(),
                        [](StorageType excluded) {
                            const auto value = static_cast<proto::meta::StorageType>(excluded);
                            return value == proto::meta::ST_UNSPECIFIED || !proto::meta::StorageType_IsValid(value);
                        })) {
            return {ER_INVALID_PARAMS, {}};
        }
    }
    auto stub = GET_AND_CHECK_STUB_WITH_TYPE();
    proto::meta::StartWriteCacheRequest request;
    if (!session_id.empty()) {
        request.set_session_id(session_id);
    }
    SetKeysAndTokens(request, trace_id, instance_id, keys, tokens);
    // 添加location_spec_group_names参数
    for (const auto &name : location_spec_group_names) {
        request.add_location_spec_group_names(name);
    }
    request.set_write_timeout_seconds(write_timeout_seconds);
    if (!refresh_existing_key_meta.empty()) {
        request.set_refresh_existing_key_meta(refresh_existing_key_meta);
    }
    request.set_min_replica_count(min_replica_count);
    if (storage_replica_requirement) {
        auto *requirement = request.mutable_storage_replica_requirement();
        requirement->set_storage_type(static_cast<proto::meta::StorageType>(storage_replica_requirement->storage_type));
        requirement->set_min_location_count(storage_replica_requirement->min_location_count);
        for (const auto type : storage_replica_requirement->excluded_storage_types) {
            requirement->add_excluded_storage_types(static_cast<proto::meta::StorageType>(type));
        }
    }
    for (const auto &meta : cache_key_metas) {
        request.add_cache_key_metas(meta);
    }
    grpc::ClientContext context;
    SetCallDeadline(context, default_call_timeout_);
    proto::meta::StartWriteCacheResponse response;
    auto grpc_status = stub->StartWriteCache(&context, request, &response);
    CHECK_GRPC_STATUS_WITH_TYPE(grpc_status);
    CHECK_COMMON_HEADER_WITH_TYPE(response);
    std::string write_session_id = response.write_session_id();
    BlockMask block_mask;
    ProtoConvert::BlockMaskFromProto(&response.block_mask(), block_mask);
    auto locations = GenLocations(response.locations());
    KVCM_LOG_DEBUG("start write cache success, write_session_id: %s, block_mask: %s, locations: %s",
                   write_session_id.c_str(),
                   DebugStringUtil::ToString(block_mask).c_str(),
                   DebugStringUtil::ToString(locations).c_str());
    return {ER_OK, {write_session_id, block_mask, locations}};
}

ClientErrorCode GrpcStub::FinishWriteCache(const std::string &trace_id,
                                           const std::string &instance_id,
                                           const std::string write_session_id,
                                           const BlockMask &success_block,
                                           const Locations &locations) {
    auto stub = GET_AND_CHECK_STUB();
    proto::meta::FinishWriteCacheRequest request;
    SetCommonInfo(request, trace_id, instance_id);
    request.set_write_session_id(write_session_id);
    auto proto_locations = request.mutable_locations();
    auto ec = GenCacheLocation(locations, proto_locations);
    if (ec != ER_OK) {
        KVCM_LOG_DEBUG("finish write cache failed, write_session_id: %s, block_mask: %s, locations: %s",
                       write_session_id.c_str(),
                       DebugStringUtil::ToString(success_block).c_str(),
                       DebugStringUtil::ToString(locations).c_str());
        return ec;
    }
    ProtoConvert::BlockMaskToProto(success_block, request.mutable_success_blocks());
    grpc::ClientContext context;
    SetCallDeadline(context, default_call_timeout_);
    proto::meta::CommonResponse response;
    auto grpc_status = stub->FinishWriteCache(&context, request, &response);
    CHECK_GRPC_STATUS(grpc_status);
    CHECK_COMMON_HEADER(response);
    KVCM_LOG_DEBUG("finish write cache success, write_session_id: %s, success_block: %s, locations: %s",
                   write_session_id.c_str(),
                   DebugStringUtil::ToString(success_block).c_str(),
                   DebugStringUtil::ToString(locations).c_str());
    return ER_OK;
}

ClientErrorCode GrpcStub::RemoveCache(const std::string &trace_id,
                                      const std::string &instance_id,
                                      const KeyVector &keys,
                                      const TokenIdsVector &tokens,
                                      const BlockMask &block_mask) {
    auto stub = GET_AND_CHECK_STUB();
    proto::meta::RemoveCacheRequest request;
    SetKeysAndTokens(request, trace_id, instance_id, keys, tokens);
    ProtoConvert::BlockMaskToProto(block_mask, request.mutable_block_mask());
    grpc::ClientContext context;
    SetCallDeadline(context, default_call_timeout_);
    proto::meta::CommonResponse response;
    auto grpc_status = stub->RemoveCache(&context, request, &response);
    CHECK_GRPC_STATUS(grpc_status);
    CHECK_COMMON_HEADER(response);
    KVCM_LOG_DEBUG("remove cache success");
    return ER_OK;
}

std::pair<ClientErrorCode, BackendLocations>
GrpcStub::GetCacheLocationsByBackend(const std::string &trace_id,
                                     const std::string &instance_id,
                                     const KeyVector &keys,
                                     const TokenIdsVector &tokens,
                                     const BlockMask &block_mask,
                                     const std::vector<std::string> &location_spec_names,
                                     StorageType backend_type,
                                     BackendSelectStrategy strategy,
                                     std::vector<std::vector<std::string>> *cache_key_metas) {
    if (cache_key_metas) {
        cache_key_metas->clear();
    }
    auto stub = GET_AND_CHECK_MATCH_STUB_WITH_TYPE();
    proto::meta::GetCacheLocationsByBackendRequest request;
    SetKeysAndTokens(request, trace_id, instance_id, keys, tokens);
    request.set_query_type(proto::meta::QT_BATCH_GET);
    ProtoConvert::BlockMaskToProto(block_mask, request.mutable_block_mask());
    for (const auto &name : location_spec_names) {
        request.add_location_spec_names(name);
    }
    auto *selector = request.add_backend_selectors();
    selector->set_backend_type(static_cast<proto::meta::StorageType>(backend_type));
    selector->set_strategy(static_cast<proto::meta::LocationSelectStrategy>(strategy));
    grpc::ClientContext context;
    SetCallDeadline(context, match_call_timeout_);
    proto::meta::GetCacheLocationsByBackendResponse response;
    auto grpc_status = stub->GetCacheLocationsByBackend(&context, request, &response);
    CHECK_GRPC_STATUS_WITH_TYPE(grpc_status);
    CHECK_COMMON_HEADER_WITH_TYPE(response);
    if (!keys.empty() && static_cast<size_t>(response.key_locations_size()) != keys.size()) {
        return {ER_SERVICE_NO_STATUS, {}};
    }
    BackendLocations result;
    std::vector<std::vector<std::string>> parsed_metas;
    if (cache_key_metas) {
        parsed_metas.reserve(response.key_locations_size());
    }
    result.reserve(response.key_locations_size());
    for (const auto &key_locations : response.key_locations()) {
        result.emplace_back();
        if (cache_key_metas) {
            parsed_metas.emplace_back().reserve(key_locations.locations_size());
        }
        for (const auto &location : key_locations.locations()) {
            if (static_cast<StorageType>(location.type()) != backend_type) {
                return {ER_SERVICE_NO_STATUS, {}};
            }
            BackendLocation parsed;
            parsed.type = static_cast<StorageType>(location.type());
            parsed.spec_size = location.spec_size();
            for (const auto &spec : location.location_specs()) {
                parsed.location_specs.push_back({spec.name(), spec.uri()});
            }
            result.back().push_back(std::move(parsed));
            if (cache_key_metas) {
                parsed_metas.back().push_back(location.cache_key_meta());
            }
        }
    }
    if (cache_key_metas) {
        *cache_key_metas = std::move(parsed_metas);
    }
    return {ER_OK, std::move(result)};
}

std::pair<ClientErrorCode, HostCacheState>
GrpcStub::GetHostCacheState(const std::string &trace_id,
                            const std::string &instance_id,
                            QueryType query_type,
                            const KeyVector &keys,
                            const std::vector<std::string> &medium,
                            int32_t top_k_host_count,
                            const std::vector<StorageType> &backend_types) {
    if (top_k_host_count < 0) {
        return {ER_INVALID_PARAMS, {}};
    }
    auto stub = GET_AND_CHECK_MATCH_STUB_WITH_TYPE();
    proto::meta::GetHostCacheStateRequest request;
    SetCommonInfo(request, trace_id, instance_id);
    request.set_query_type(static_cast<proto::meta::QueryType>(query_type));
    for (auto key : keys) {
        request.add_block_cache_keys(key);
    }
    for (const auto &name : medium) {
        request.add_medium(name);
    }
    request.set_top_k_host_count(top_k_host_count);
    for (const auto type : backend_types) {
        request.add_backend_types(static_cast<proto::meta::StorageType>(type));
    }
    grpc::ClientContext context;
    SetCallDeadline(context, match_call_timeout_);
    proto::meta::GetHostCacheStateResponse response;
    auto grpc_status = stub->GetHostCacheState(&context, request, &response);
    CHECK_GRPC_STATUS_WITH_TYPE(grpc_status);
    CHECK_COMMON_HEADER_WITH_TYPE(response);
    HostCacheState result;
    result.reserve(response.hosts_size());
    for (const auto &host : response.hosts()) {
        result.push_back({host.host_ip_port(), host.local(), host.global()});
    }
    return {ER_OK, std::move(result)};
}

bool GrpcStub::TrimCache() {
    // TODO
    return false;
}

std::pair<ClientErrorCode, ClusterInfo> GrpcStub::GetClusterInfo(const std::string &trace_id,
                                                                 const std::string &instance_id) {
    auto stub = GET_AND_CHECK_STUB_WITH_TYPE();
    proto::meta::GetClusterInfoRequest request;
    SetCommonInfo(request, trace_id, instance_id);
    grpc::ClientContext context;
    SetCallDeadline(context, default_call_timeout_);
    proto::meta::GetClusterInfoResponse response;
    auto grpc_status = stub->GetClusterInfo(&context, request, &response);
    CHECK_GRPC_STATUS_WITH_TYPE(grpc_status);
    CHECK_COMMON_HEADER_WITH_TYPE(response);
    ClusterInfo info;
    info.self_node_id = response.self_node_id();
    info.leader_node_id = response.leader_node_id();
    if (response.has_leader_endpoint()) {
        const auto &ep = response.leader_endpoint();
        info.leader_endpoint.node_id = ep.node_id();
        info.leader_endpoint.host = ep.host();
        info.leader_endpoint.meta_rpc_port = ep.meta_rpc_port();
        info.leader_endpoint.meta_http_port = ep.meta_http_port();
        info.leader_endpoint.custom_info = ep.custom_info();
    }
    KVCM_LOG_DEBUG(
        "get cluster info success, self=%s, leader=%s", info.self_node_id.c_str(), info.leader_node_id.c_str());
    return {ER_OK, info};
}

std::shared_ptr<proto::meta::MetaService::Stub> GrpcStub::FindReadyInPoolLocked(const StubPool &pool,
                                                                                size_t &start_out) const {
    const size_t n = pool.entries.size();
    if (n == 0) {
        return nullptr;
    }
    start_out = pool.next_index.fetch_add(1, std::memory_order_relaxed) % n;
    for (size_t i = 0; i < n; ++i) {
        const auto &entry = pool.entries[(start_out + i) % n];
        const auto state = entry.channel->GetState(false);
        if (state == GRPC_CHANNEL_READY) {
            return entry.stub;
        }
        if (state == GRPC_CHANNEL_IDLE) {
            entry.channel->GetState(true);
        }
    }
    return nullptr;
}

std::shared_ptr<proto::meta::MetaService::Stub> GrpcStub::GetStub() const {
    std::shared_lock read_guard(stubs_mutex_);
    const size_t n = default_pool_.entries.size();
    if (n == 0) {
        return nullptr;
    }
    if (n == 1) {
        return default_pool_.entries[0].stub;
    }
    size_t start = 0;
    if (auto stub = FindReadyInPoolLocked(default_pool_, start)) {
        return stub;
    }
    return default_pool_.entries[start].stub;
}

std::shared_ptr<proto::meta::MetaService::Stub> GrpcStub::GetMatchStub() const {
    std::shared_lock read_guard(stubs_mutex_);
    size_t match_start = 0;
    if (auto stub = FindReadyInPoolLocked(match_pool_, match_start)) {
        return stub;
    }
    size_t default_start = 0;
    if (auto stub = FindReadyInPoolLocked(default_pool_, default_start)) {
        return stub;
    }
    if (!match_pool_.entries.empty()) {
        return match_pool_.entries[match_start].stub;
    }
    return default_pool_.entries.empty() ? nullptr : default_pool_.entries[default_start].stub;
}

} // namespace kv_cache_manager
