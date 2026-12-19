#include "kv_cache_manager/client/src/kv_meta_client_impl.h"

#include <algorithm>
#include <chrono>
#include <grpcpp/grpcpp.h>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>

#include "src/master/common/logger.h"
#include "src/master/data_storage/kv_meta_uri.h"

namespace kv_cache_manager {
namespace {

ClientErrorCode ToClientError(proto::kv_meta::ErrorCode error) {
    switch (error) {
    case proto::kv_meta::OK:
        return ER_OK;
    case proto::kv_meta::UNSUPPORTED:
        return ER_SERVICE_UNSUPPORTED;
    case proto::kv_meta::INTERNAL_ERROR:
        return ER_SERVICE_INTERNAL_ERROR;
    case proto::kv_meta::SERVICE_NOT_READY:
        return ER_SERVICE_NOT_READY;
    case proto::kv_meta::INVALID_ARGUMENT:
        return ER_SERVICE_INVALID_ARGUMENT;
    case proto::kv_meta::DUPLICATE_ENTITY:
        return ER_SERVICE_DUPLICATE_ENTITY;
    case proto::kv_meta::REACH_MAX_ENTITY_CAPACITY:
        return ER_SERVICE_REACH_MAX_ENTITY_CAPACITY;
    case proto::kv_meta::INSTANCE_NOT_EXIST:
        return ER_SERVICE_INSTANCE_NOT_EXIST;
    case proto::kv_meta::SERVER_NOT_LEADER:
        return ER_SERVICE_NOT_LEADER;
    case proto::kv_meta::SERVICE_BUSY:
        return ER_SERVICE_BUSY;
    case proto::kv_meta::RESOURCE_EXHAUSTED:
        return ER_SERVICE_RESOURCE_EXHAUSTED;
    case proto::kv_meta::NOT_FOUND:
        return ER_SERVICE_NOT_FOUND;
    case proto::kv_meta::WRITE_IN_PROGRESS:
        return ER_SERVICE_WRITE_IN_PROGRESS;
    case proto::kv_meta::SESSION_NOT_FOUND:
        return ER_SERVICE_SESSION_NOT_FOUND;
    case proto::kv_meta::SIZE_MISMATCH:
        return ER_SERVICE_SIZE_MISMATCH;
    case proto::kv_meta::IO_ERROR:
        return ER_SERVICE_IO_ERROR;
    case proto::kv_meta::UNSPECIFIED:
    case proto::kv_meta::UNKNOWN_ERROR:
    case proto::kv_meta::ERROR_MAX:
    default:
        return ER_SERVICE_INTERNAL_ERROR;
    }
}

bool IsRetryable(ClientErrorCode error) { return error == ER_SERVICE_NOT_LEADER || error == ER_SERVICE_NOT_READY; }

std::string SafeEndpointForLog(const std::string &address) {
    // Endpoint maps are useful for an index-based RPC warning. Do not log
    // userinfo, query strings, control characters, or arbitrary gRPC targets.
    constexpr const char *allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-:[]";
    return address.size() <= 255 && address.find_first_not_of(allowed) == std::string::npos ? address : "<redacted>";
}

bool ToPublicStorageType(proto::kv_meta::StorageType source, KvMetaStorageType &target) {
    switch (source) {
    case proto::kv_meta::ST_TAIRMEMPOOL:
        target = KvMetaStorageType::TAIR_MEMPOOL;
        return true;
    case proto::kv_meta::ST_TAIRMEMPOOL_SSD:
        target = KvMetaStorageType::TAIR_MEMPOOL_SSD;
        return true;
    case proto::kv_meta::ST_UNSPECIFIED:
    default:
        return false;
    }
}

bool ToPublicLocation(const proto::kv_meta::ValueLocation &source, KvMetaValueLocation &target) {
    target = {};
    if (source.value_size() == 0 || source.value_size() > kKvMetaMaxValueBytes || source.spec_size() != 1 ||
        source.location_specs_size() != 1 || !ToPublicStorageType(source.type(), target.type)) {
        return false;
    }
    const auto &source_spec = source.location_specs(0);
    std::uint64_t uri_size = 0;
    if (source_spec.name() != kKvMetaValueSpecName || !IsValidKvMetaLocation(source_spec.uri(), uri_size) ||
        uri_size != source.value_size()) {
        target = {};
        return false;
    }
    target.value_size = source.value_size();
    target.location_specs.clear();
    target.location_specs.push_back({source_spec.name(), source_spec.uri()});
    if (source.has_user_data()) {
        const auto &value = source.user_data();
        if (value.userdata1_field_case() == proto::kv_meta::ObjectUserData::kUserdata1) {
            target.user_data.userdata1 = value.userdata1();
        }
        if (value.userdata2_field_case() == proto::kv_meta::ObjectUserData::kUserdata2 &&
            value.userdata2().size() <= kKvMetaMaxObjectUserData2Bytes) {
            target.user_data.userdata2 = value.userdata2();
        }
    }
    return true;
}

bool ValidateKeys(const std::vector<std::string> &keys) {
    if (keys.empty() || keys.size() > kKvMetaMaxBatchItems) {
        return false;
    }
    std::unordered_set<std::string> unique;
    unique.reserve(keys.size());
    for (const auto &key : keys) {
        if (key.empty() || key.size() > kKvMetaMaxKeyBytes || !unique.insert(key).second) {
            return false;
        }
    }
    return true;
}

template <typename Request>
void SetCommonRequestFields(Request &request, const std::string &trace_id, const std::string &instance_id) {
    request.set_trace_id(trace_id);
    request.set_instance_id(instance_id);
}

} // namespace

ClientErrorCode KvMetaClientImpl::Init(const KvMetaClientConfig &config) {
    if (config.instance_id.empty() || config.instance_id.size() > kKvMetaMaxInstanceIdBytes ||
        config.call_timeout_ms == 0 || config.call_timeout_ms > 600000 || config.addresses.empty() ||
        config.addresses.size() > 64) {
        return ER_INVALID_CLIENT_CONFIG;
    }

    config_ = config;
    return UpdateAddresses(config.addresses);
}

ClientErrorCode KvMetaClientImpl::UpdateAddresses(const std::vector<std::string> &addresses) {
    if (addresses.empty() || addresses.size() > 64) {
        return ER_INVALID_CLIENT_CONFIG;
    }
    auto replacement = std::make_shared<EndpointSnapshot>();
    std::unordered_set<std::string> unique_addresses;
    for (const auto &address : addresses) {
        if (address.empty() || address.size() > 1024) {
            return ER_INVALID_ADDRESS;
        }
        if (!unique_addresses.insert(address).second) {
            continue;
        }
        replacement->addresses.push_back(address);
    }
    const auto previous = std::atomic_load_explicit(&endpoints_, std::memory_order_acquire);
    if (previous && previous->addresses == replacement->addresses) {
        return ER_OK;
    }
    try {
        for (const auto &address : replacement->addresses) {
            replacement->safe_addresses.push_back(SafeEndpointForLog(address));
            grpc::ChannelArguments arguments;
            constexpr int kMaxKvMetaMessageBytes = 16 * 1024 * 1024;
            arguments.SetInt(GRPC_ARG_MAX_SEND_MESSAGE_LENGTH, kMaxKvMetaMessageBytes);
            arguments.SetInt(GRPC_ARG_MAX_RECEIVE_MESSAGE_LENGTH, kMaxKvMetaMessageBytes);
            arguments.SetInt(GRPC_ARG_KEEPALIVE_TIME_MS, 10000);
            arguments.SetInt(GRPC_ARG_KEEPALIVE_TIMEOUT_MS, 10000);
            arguments.SetInt(GRPC_ARG_KEEPALIVE_PERMIT_WITHOUT_CALLS, 1);
            auto channel = grpc::CreateCustomChannel(address, grpc::InsecureChannelCredentials(), arguments);
            if (!channel) {
                return ER_CONNECT_FAIL;
            }
            auto stub = proto::kv_meta::MetaService::NewStub(std::move(channel));
            if (!stub) {
                return ER_INVALID_STUB;
            }
            replacement->stubs.push_back(std::move(stub));
        }
    } catch (...) {
        KVCM_LOG_WARN("KVMeta failed to build metadata endpoints; retaining previous snapshot");
        return ER_CONNECT_FAIL;
    }
    std::ostringstream endpoint_map;
    for (std::size_t i = 0; i < replacement->addresses.size(); ++i) {
        if (i != 0) {
            endpoint_map << ',';
        }
        endpoint_map << i << '=' << replacement->safe_addresses[i];
    }
    const std::string endpoint_log = endpoint_map.str();
    std::atomic_store_explicit(&endpoints_, replacement, std::memory_order_release);
    KVCM_LOG_INFO("KVMeta metadata endpoints updated count[%zu] endpoints[%s]",
                  replacement->addresses.size(),
                  endpoint_log.c_str());
    return ER_OK;
}

template <typename Response, typename Rpc>
ClientErrorCode KvMetaClientImpl::Call(const std::string &trace_id,
                                       Response *response,
                                       TransportRetryPolicy transport_retry_policy,
                                       Rpc &&rpc,
                                       std::optional<std::chrono::steady_clock::time_point> caller_deadline) {
    const auto endpoints = std::atomic_load_explicit(&endpoints_, std::memory_order_acquire);
    if (!response || !endpoints || endpoints->stubs.empty()) {
        return ER_INVALID_STUB;
    }
    const auto &stubs = endpoints->stubs;
    const std::size_t start = endpoints->preferred.load(std::memory_order_relaxed) % stubs.size();
    ClientErrorCode last_error = ER_INVALID_GRPCSTATUS;
    const auto deadline =
        caller_deadline.value_or(std::chrono::steady_clock::now() + std::chrono::milliseconds(config_.call_timeout_ms));
    for (std::size_t attempt = 0; attempt < stubs.size(); ++attempt) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            // Reaching the overall budget between attempts is a local
            // pre-dispatch timeout. Unsafe mutations only reach this branch
            // after explicit not-leader/not-ready responses; an ambiguous
            // transport result returns immediately below.
            return ER_SDK_TIMEOUT;
        }
        const std::size_t index = (start + attempt) % stubs.size();
        response->Clear();
        grpc::ClientContext context;
        auto attempt_budget = deadline - now;
        if (transport_retry_policy == TransportRetryPolicy::kSafe && attempt + 1 < stubs.size()) {
            // Divide the remaining overall budget among the endpoints still
            // eligible for safe transport failover. A black-holed preferred
            // address can no longer consume the healthy secondary's entire
            // deadline. Fast explicit failures leave their unused share for
            // subsequent attempts.
            const auto attempts_left = static_cast<std::int64_t>(stubs.size() - attempt);
            attempt_budget /= attempts_left;
        }
        context.set_deadline(std::chrono::system_clock::now() + attempt_budget);
        const grpc::Status grpc_status = rpc(*stubs[index], &context, response);
        if (!grpc_status.ok()) {
            last_error = caller_deadline && grpc_status.error_code() == grpc::StatusCode::DEADLINE_EXCEEDED
                             ? ER_SDK_TIMEOUT
                             : ER_INVALID_GRPCSTATUS;
            KVCM_LOG_WARN("KVMeta RPC trace_id[%s] endpoint[%zu] address[%s] failed with gRPC code[%d]",
                          trace_id.c_str(),
                          index,
                          endpoints->safe_addresses[index].c_str(),
                          static_cast<int>(grpc_status.error_code()));
            // A transport failure does not tell us whether the server applied
            // the request before the response was lost. Retrying PutStart can
            // leak the first allocation/session and retrying PutFinish can
            // turn a successful commit into SESSION_NOT_FOUND. Replaying a
            // Remove can also delete a new generation created after the
            // first attempt. Only reads and idempotent registration fail over.
            if (transport_retry_policy == TransportRetryPolicy::kUnsafe) {
                return last_error;
            }
            continue;
        }
        if (!response->has_header() || !response->header().has_status()) {
            return ER_SERVICE_NO_STATUS;
        }
        const ClientErrorCode service_error = ToClientError(response->header().status().code());
        if (service_error == ER_OK) {
            endpoints->preferred.store(index, std::memory_order_relaxed);
            return ER_OK;
        }
        last_error = service_error;
        if (!IsRetryable(service_error)) {
            return service_error;
        }
    }
    return last_error;
}

std::pair<ClientErrorCode, std::string> KvMetaClientImpl::RegisterInstance(const std::string &trace_id,
                                                                           const std::string &instance_group,
                                                                           const std::string &user_data) {
    if (instance_group.empty() || instance_group.size() > kKvMetaMaxInstanceGroupBytes ||
        user_data.size() > kKvMetaMaxUserDataBytes) {
        return {ER_INVALID_PARAMS, {}};
    }
    proto::kv_meta::RegisterInstanceRequest request;
    request.set_trace_id(trace_id);
    request.set_instance_group(instance_group);
    request.set_instance_id(config_.instance_id);
    request.set_user_data(user_data);
    proto::kv_meta::RegisterInstanceResponse response;
    const ClientErrorCode ec =
        Call(trace_id, &response, TransportRetryPolicy::kSafe, [&request](auto &stub, auto *context, auto *output) {
            return stub.RegisterInstance(context, request, output);
        });
    if (ec != ER_OK) {
        return {ec, {}};
    }
    if (response.storage_configs().empty()) {
        return {ER_SERVICE_INTERNAL_ERROR, {}};
    }
    return {ER_OK, response.storage_configs()};
}

std::pair<ClientErrorCode, KvMetaInstanceInfo> KvMetaClientImpl::GetInstanceInfo(const std::string &trace_id) {
    proto::kv_meta::GetInstanceInfoRequest request;
    SetCommonRequestFields(request, trace_id, config_.instance_id);
    proto::kv_meta::GetInstanceInfoResponse response;
    const ClientErrorCode ec =
        Call(trace_id, &response, TransportRetryPolicy::kSafe, [&request](auto &stub, auto *context, auto *output) {
            return stub.GetInstanceInfo(context, request, output);
        });
    if (ec != ER_OK) {
        return {ec, {}};
    }
    const auto &source = response.instance_info();
    if (!response.has_instance_info() || source.instance_id() != config_.instance_id ||
        source.instance_group_name().empty() || response.instance_group() != source.instance_group_name()) {
        return {ER_SERVICE_INTERNAL_ERROR, {}};
    }
    return {ER_OK, {source.quota_group_name(), source.instance_group_name(), source.instance_id()}};
}

std::pair<ClientErrorCode, KvMetaGetResult> KvMetaClientImpl::Get(const std::string &trace_id,
                                                                  const std::vector<std::string> &keys) {
    return GetImpl(trace_id, keys, std::nullopt);
}

std::pair<ClientErrorCode, KvMetaGetResult> KvMetaClientImpl::GetWithDeadline(
    const std::string &trace_id, const std::vector<std::string> &keys, std::chrono::steady_clock::time_point deadline) {
    return GetImpl(trace_id, keys, deadline);
}

std::pair<ClientErrorCode, KvMetaGetResult>
KvMetaClientImpl::GetImpl(const std::string &trace_id,
                          const std::vector<std::string> &keys,
                          std::optional<std::chrono::steady_clock::time_point> caller_deadline) {
    if (!ValidateKeys(keys)) {
        return {ER_INVALID_PARAMS, {}};
    }
    proto::kv_meta::GetRequest request;
    SetCommonRequestFields(request, trace_id, config_.instance_id);
    request.set_query_type(proto::kv_meta::QT_BATCH_GET);
    for (const auto &key : keys) {
        request.add_keys(key);
    }
    proto::kv_meta::GetResponse response;
    const ClientErrorCode ec = Call(
        trace_id,
        &response,
        TransportRetryPolicy::kSafe,
        [&request](auto &stub, auto *context, auto *output) { return stub.Get(context, request, output); },
        caller_deadline);
    if (ec != ER_OK) {
        return {ec, {}};
    }
    if (!response.has_hit_mask() || response.hit_mask().values_size() != static_cast<int>(keys.size()) ||
        response.locations_size() != static_cast<int>(keys.size())) {
        return {ER_SERVICE_INTERNAL_ERROR, {}};
    }

    KvMetaGetResult result;
    result.hit_mask.reserve(keys.size());
    result.locations.resize(keys.size());
    for (std::size_t i = 0; i < keys.size(); ++i) {
        const bool hit = response.hit_mask().values(static_cast<int>(i));
        result.hit_mask.push_back(hit);
        if (hit && !ToPublicLocation(response.locations(static_cast<int>(i)), result.locations[i])) {
            return {ER_SERVICE_INTERNAL_ERROR, {}};
        }
        if (!hit) {
            const auto &miss = response.locations(static_cast<int>(i));
            if (miss.type() != proto::kv_meta::ST_UNSPECIFIED || miss.spec_size() != 0 || miss.value_size() != 0 ||
                miss.location_specs_size() != 0) {
                return {ER_SERVICE_INTERNAL_ERROR, {}};
            }
        }
    }
    return {ER_OK, std::move(result)};
}

std::pair<ClientErrorCode, KvMetaStartWriteResult>
KvMetaClientImpl::StartWrite(const std::string &trace_id,
                             const std::vector<std::string> &keys,
                             const std::vector<std::uint64_t> &value_sizes,
                             std::int32_t write_timeout_seconds) {
    return StartWriteWithUserData(trace_id, keys, value_sizes, write_timeout_seconds, {});
}

std::pair<ClientErrorCode, KvMetaStartWriteResult>
KvMetaClientImpl::StartWriteWithUserData(const std::string &trace_id,
                                         const std::vector<std::string> &keys,
                                         const std::vector<std::uint64_t> &value_sizes,
                                         std::int32_t write_timeout_seconds,
                                         const std::vector<KvMetaObjectUserData> &user_data) {
    if (!ValidateKeys(keys) || value_sizes.size() != keys.size() || write_timeout_seconds <= 0 ||
        write_timeout_seconds > kKvMetaMaxWriteTimeoutSeconds ||
        (!user_data.empty() && user_data.size() != keys.size()) ||
        std::any_of(user_data.begin(), user_data.end(), [](const auto &value) { return !value.bounded(); })) {
        return {ER_INVALID_PARAMS, {}};
    }
    std::uint64_t batch_bytes = 0;
    for (const std::uint64_t size : value_sizes) {
        if (size == 0 || size > kKvMetaMaxValueBytes || size > kKvMetaMaxBatchBytes ||
            batch_bytes > kKvMetaMaxBatchBytes - size) {
            return {ER_INVALID_PARAMS, {}};
        }
        batch_bytes += size;
    }

    proto::kv_meta::PutStartRequest request;
    SetCommonRequestFields(request, trace_id, config_.instance_id);
    request.set_write_timeout_seconds(write_timeout_seconds);
    for (std::size_t i = 0; i < keys.size(); ++i) {
        request.add_keys(keys[i]);
        request.add_value_sizes(value_sizes[i]);
        if (!user_data.empty()) {
            const auto &value = user_data[i];
            auto *target = request.add_user_data();
            if (value.userdata1) {
                target->set_userdata1(*value.userdata1);
            }
            if (value.userdata2) {
                target->set_userdata2(*value.userdata2);
            }
        }
    }
    proto::kv_meta::PutStartResponse response;
    const ClientErrorCode ec =
        Call(trace_id, &response, TransportRetryPolicy::kUnsafe, [&request](auto &stub, auto *context, auto *output) {
            return stub.PutStart(context, request, output);
        });
    if (ec != ER_OK) {
        return {ec, {}};
    }

    if (response.write_session_id().size() > kKvMetaMaxWriteSessionIdBytes || !response.has_key_mask() ||
        response.key_mask().values_size() != static_cast<int>(keys.size())) {
        return {ER_SERVICE_INTERNAL_ERROR, {}};
    }
    std::size_t expected_locations = 0;
    for (const bool masked : response.key_mask().values()) {
        expected_locations += masked ? 0 : 1;
    }
    if (response.locations_size() != static_cast<int>(expected_locations) ||
        (expected_locations == 0) != response.write_session_id().empty()) {
        return {ER_SERVICE_INTERNAL_ERROR, {}};
    }

    KvMetaStartWriteResult result;
    result.write_session_id = response.write_session_id();
    result.key_mask.reserve(keys.size());
    result.locations.reserve(expected_locations);
    std::size_t location_index = 0;
    for (std::size_t i = 0; i < keys.size(); ++i) {
        const bool masked = response.key_mask().values(static_cast<int>(i));
        result.key_mask.push_back(masked);
        if (masked) {
            continue;
        }
        KvMetaValueLocation location;
        if (!ToPublicLocation(response.locations(static_cast<int>(location_index)), location)) {
            return {ER_SERVICE_INTERNAL_ERROR, {}};
        }
        if (location.value_size != value_sizes[i]) {
            return {ER_SERVICE_SIZE_MISMATCH, {}};
        }
        result.locations.push_back(std::move(location));
        ++location_index;
    }
    return {ER_OK, std::move(result)};
}

ClientErrorCode KvMetaClientImpl::FinishWrite(const std::string &trace_id,
                                              const std::string &write_session_id,
                                              const std::vector<bool> &success_keys) {
    return FinishWriteImpl(trace_id, write_session_id, success_keys, std::nullopt);
}

ClientErrorCode KvMetaClientImpl::FinishWriteWithDeadline(const std::string &trace_id,
                                                          const std::string &write_session_id,
                                                          const std::vector<bool> &success_keys,
                                                          std::chrono::steady_clock::time_point deadline) {
    const auto rpc_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(config_.call_timeout_ms);
    return FinishWriteImpl(trace_id, write_session_id, success_keys, std::min(deadline, rpc_deadline));
}

ClientErrorCode KvMetaClientImpl::FinishWriteImpl(const std::string &trace_id,
                                                  const std::string &write_session_id,
                                                  const std::vector<bool> &success_keys,
                                                  std::optional<std::chrono::steady_clock::time_point> deadline) {
    if (write_session_id.empty() || write_session_id.size() > kKvMetaMaxWriteSessionIdBytes || success_keys.empty() ||
        success_keys.size() > kKvMetaMaxBatchItems) {
        return ER_INVALID_PARAMS;
    }
    proto::kv_meta::PutFinishRequest request;
    SetCommonRequestFields(request, trace_id, config_.instance_id);
    request.set_write_session_id(write_session_id);
    for (const bool success : success_keys) {
        request.mutable_success_keys()->add_values(success);
    }
    proto::kv_meta::CommonResponse response;
    return Call(
        trace_id, &response, TransportRetryPolicy::kUnsafe, [&request](auto &stub, auto *context, auto *output) {
            return stub.PutFinish(context, request, output);
        },
        deadline);
}

ClientErrorCode KvMetaClientImpl::Remove(const std::string &trace_id, const std::vector<std::string> &keys) {
    if (!ValidateKeys(keys)) {
        return ER_INVALID_PARAMS;
    }
    proto::kv_meta::RemoveRequest request;
    SetCommonRequestFields(request, trace_id, config_.instance_id);
    for (const auto &key : keys) {
        request.add_keys(key);
    }
    proto::kv_meta::CommonResponse response;
    return Call(trace_id,
                &response,
                TransportRetryPolicy::kUnsafe,
                [&request](auto &stub, auto *context, auto *output) { return stub.Remove(context, request, output); });
}

std::unique_ptr<KvMetaClient> KvMetaClient::Create(const KvMetaClientConfig &config) {
    LoggerBroker::InitLoggerForClientOnce();
    auto client = std::make_unique<KvMetaClientImpl>();
    const ClientErrorCode ec = client->Init(config);
    if (ec != ER_OK) {
        KVCM_LOG_ERROR("create KVMeta client failed, ec[%d]", static_cast<int>(ec));
        return nullptr;
    }
    return client;
}

} // namespace kv_cache_manager
