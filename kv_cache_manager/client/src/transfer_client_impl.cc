#include "kv_cache_manager/client/src/transfer_client_impl.h"

#include <sstream>
#if defined(USING_CUDA) || defined(USING_MUSA)
#include <algorithm>
#include <limits>

#include "kv_cache_manager/client/src/internal/sdk/sdk_buffer_check_util.h"
#include "kv_cache_manager/common/env_util.h"
#endif
#include "kv_cache_manager/client/src/internal/config/client_config.h"
#include "kv_cache_manager/client/src/internal/sdk/sdk_wrapper.h"
#include "kv_cache_manager/client/src/internal/util/debug_string_util.h"
#include "kv_cache_manager/common/logger.h"

#define DEFER(...) __VA_ARGS__
#define CHECK_SDK_BASE(return_value)                                                                                   \
    if (sdk_wrapper_ == nullptr) {                                                                                     \
        KVCM_LOG_ERROR("sdk wrapper is null");                                                                         \
        return return_value;                                                                                           \
    }

#define CHECK_SDK() CHECK_SDK_BASE(ER_SDK_ERROR_BUFFER_SAFE)
#define CHECK_SDK_WITH_TYPE() CHECK_SDK_BASE(DEFER({ER_SDK_ERROR_BUFFER_SAFE, {}}))

namespace kv_cache_manager {

TransferClientImpl::TransferClientImpl() {}

TransferClientImpl::~TransferClientImpl() {}

ClientErrorCode TransferClientImpl::Init(const std::string &client_config, const InitParams &init_params) {
    return InitInternal(client_config, init_params, {}, {});
}

ClientErrorCode TransferClientImpl::InitInternal(const std::string &client_config,
                                                 const InitParams &init_params,
                                                 const std::vector<SharedMemoryRegistration> &host_registrations,
                                                 const std::vector<GpuMemorySpan> &gpu_registrations) {
    {
        std::shared_lock read_guard(config_mutex_);
        if (client_config_ != nullptr) {
            KVCM_LOG_INFO("transfer client has been inited by others");
            return ER_OK;
        }
    }
    {
        std::scoped_lock write_guard(config_mutex_);
        // double checkout
        if (client_config_ != nullptr) {
            KVCM_LOG_INFO("transfer client has been inited by others");
            return ER_OK;
        }
        if (!(init_params.role_type & RoleType::WORKER)) {
            KVCM_LOG_INFO("not support role type [%s] on transfer client, skip init",
                          RoleTypeToString(init_params.role_type).c_str());
            return ER_SKIPINIT;
        }
        if (init_params.self_location_spec_name.empty()) {
            KVCM_LOG_ERROR("init transfer client failed, self location spec name is empty");
            return ER_INVALID_PARAMS;
        }
        init_params_ = init_params;
        client_config_ = std::make_unique<ClientConfig>();
        if (!client_config_->FromJsonString(client_config)) {
            KVCM_LOG_ERROR("config error! [%s]", client_config.c_str());
            client_config_.reset();
            return ER_INVALID_CLIENT_CONFIG;
        }
        auto ec = IsValid(client_config_);
        if (ec != ER_OK) {
            KVCM_LOG_ERROR("check client config [%s] on scheduler failed", client_config.c_str());
            client_config_.reset();
            return ec;
        }
        sdk_wrapper_ = std::make_unique<SdkWrapper>();
        KVCM_LOG_INFO("transfer client init params: role_type[%d], regist_span[%p], self_location_spec_name[%s], "
                      "storage_configs[%s]",
                      static_cast<int>(init_params_.role_type),
                      init_params_.regist_span,
                      init_params_.self_location_spec_name.c_str(),
                      init_params_.storage_configs.c_str());
        ec = sdk_wrapper_->Init(client_config_, init_params_, host_registrations, gpu_registrations);
        if (ec != ER_OK) {
            KVCM_LOG_ERROR("init sdk wrapper failed");
            client_config_.reset();
            sdk_wrapper_.reset();
            return ec;
        }
#if defined(USING_CUDA) || defined(USING_MUSA)
        is_check_buffer_ = EnvUtil::GetEnv("KVCM_SDK_CHECK", false);
        if (is_check_buffer_) {
            size_t sdk_check_cell_num = EnvUtil::GetEnv("KVCM_SDK_CHECK_CELL_NUM", 4);
            max_check_iov_num_ = EnvUtil::GetEnv("KVCM_SDK_MAX_CHECK_IOV_NUM", 500 * 1000);
            sdk_buffer_check_pool_ = std::make_shared<SdkBufferCheckPool>(sdk_check_cell_num);
            if (!sdk_buffer_check_pool_->Init(max_check_iov_num_)) {
                KVCM_LOG_ERROR("sdk_buffer_check_pool init faild, sdk_check_cell_num[%lu], max_check_iov_num[%lu]",
                               sdk_check_cell_num,
                               max_check_iov_num_);
                return ER_INIT_CHECK_BUFFER_ERROR;
            }
        }
#endif
        KVCM_LOG_INFO("transfer client init success");
        return ER_OK;
    }
}

#if defined(USING_CUDA) || defined(USING_MUSA)
ClientErrorCode TransferClientImpl::PrintBlockHashAndUri(const std::string &prefix,
                                                         const UriStrVec &uri_str_vec,
                                                         const BlockBuffers &block_buffers,
                                                         const std::shared_ptr<TransferTraceInfo> &trace_info) const {
    if (!is_check_buffer_ || block_buffers.empty() || uri_str_vec.size() != block_buffers.size()) {
        return ER_OK;
    }
    std::vector<int64_t> block_hashs;
    if (!trace_info || trace_info->need_print) {
        const size_t width = block_buffers.front().iovs.size();
        if (width == 0 || width > max_check_iov_num_) {
            return ER_OK;
        }
        const size_t sample = SdkBufferCheckUtil::CrcSampleBytes(block_buffers.front().iovs.front().size);
        // The device kernel hashes the same number of head/tail bytes in each IOV.
        // The diagnostic must never read ignored, host-only or out-of-bounds memory.
        for (const auto &block : block_buffers) {
            if (sample == 0 || block.iovs.size() != width ||
                std::any_of(block.iovs.begin(), block.iovs.end(), [sample](const Iov &iov) {
                    return iov.ignore || iov.type != MemoryType::GPU || !iov.base || iov.size < sample ||
                           iov.size > std::numeric_limits<int>::max();
                })) {
                return ER_OK;
            }
        }
        auto handle = sdk_buffer_check_pool_->GetCell();
        bool caller_read_pending = false;
        block_hashs = SdkBufferCheckUtil::GetBlocksHash(block_buffers,
                                                        handle->d_iovs,
                                                        handle->d_crcs,
                                                        handle->h_iovs,
                                                        max_check_iov_num_,
                                                        handle->gpu_stream,
                                                        &caller_read_pending);
        if (caller_read_pending) {
#if defined(USING_CUDA)
            CHECK_CUDA_ERROR_RETURN(cudaStreamSynchronize(handle->gpu_stream),
                                    ER_CUDA_STREAM_SYNCHRONIZE_ERROR,
                                    "waiting for the SDK buffer check failed");
#else
            CHECK_MUSA_ERROR_RETURN(musaStreamSynchronize(handle->gpu_stream),
                                    ER_CUDA_STREAM_SYNCHRONIZE_ERROR,
                                    "waiting for the SDK buffer check failed");
#endif
        }
    }
    std::stringstream ss;
    ss << prefix << "; self_location_spec_name : " << init_params_.self_location_spec_name
       << "; uri size : " << uri_str_vec.size() << "; real size : " << block_hashs.size();
    ss << "{";
    bool invalid = (trace_info != nullptr) && (trace_info->block_ids.size() >= block_hashs.size());
    for (size_t i = 0; i < block_hashs.size(); ++i) {
        ss << "\"" << prefix;
        if (invalid) {
            ss << "_" << trace_info->block_ids[i] << "_";
        }
        ss << uri_str_vec[i] << "\":" << block_hashs[i];
        if (i != (block_hashs.size() - 1)) {
            ss << ',';
        }
    }
    ss << "}";
    KVCM_LOG_INFO("%s", ss.str().c_str());
    return ER_OK;
}
#endif

ClientErrorCode TransferClientImpl::LoadKvCaches(const UriStrVec &uri_str_vec,
                                                 const BlockBuffers &block_buffers,
                                                 std::shared_ptr<TransferTraceInfo> trace_info) {
    return LoadKvCachesWithDeadline(uri_str_vec, block_buffers, 0, std::move(trace_info));
}

ClientErrorCode TransferClientImpl::LoadKvCachesWithDeadline(const UriStrVec &uri_str_vec,
                                                             const BlockBuffers &block_buffers,
                                                             int64_t deadline_ms,
                                                             std::shared_ptr<TransferTraceInfo> trace_info) {
    CHECK_SDK();
    const int64_t entry_deadline = sdk_wrapper_->GetDeadline(deadline_ms);
    KVCM_LOG_DEBUG("load kv caches with uri_str_vec %s, block_buffers %s",
                   DebugStringUtil::ToString(uri_str_vec).c_str(),
                   DebugStringUtil::ToString(block_buffers).c_str());
    auto remote_uris = ParseLocations(uri_str_vec);
    auto ec = sdk_wrapper_->Get(remote_uris, block_buffers, deadline_ms, trace_info.get(), entry_deadline);
    if (ec != ER_OK) {
        return ec;
    }
    if (trace_info && trace_info->read_recovery_cancelled && trace_info->read_recovery_cancelled->load()) {
        return ER_SDK_TIMEOUT_BUFFER_SAFE;
    }
#if defined(USING_CUDA) || defined(USING_MUSA)
    return PrintBlockHashAndUri("get_", uri_str_vec, block_buffers, trace_info);
#else
    return ER_OK;
#endif
}

bool TransferClientImpl::QueryReadBufferSafety(const std::string &read_execution_id, int64_t deadline_ms) {
    return sdk_wrapper_ && sdk_wrapper_->QueryReadBufferSafety(read_execution_id, deadline_ms);
}

void TransferClientImpl::DiscardReadRecovery(const std::string &read_execution_id) {
    if (sdk_wrapper_)
        sdk_wrapper_->DiscardReadRecovery(read_execution_id);
}

std::pair<ClientErrorCode, UriStrVec> TransferClientImpl::SaveKvCaches(const UriStrVec &uri_str_vec,
                                                                       const BlockBuffers &block_buffers,
                                                                       std::shared_ptr<TransferTraceInfo> trace_info) {
    return SaveKvCachesWithDeadline(uri_str_vec, block_buffers, 0, std::move(trace_info));
}

std::pair<ClientErrorCode, UriStrVec>
TransferClientImpl::SaveKvCachesWithDeadline(const UriStrVec &uri_str_vec,
                                             const BlockBuffers &block_buffers,
                                             int64_t deadline_ms,
                                             std::shared_ptr<TransferTraceInfo> trace_info) {
    CHECK_SDK_WITH_TYPE();
    const int64_t entry_deadline = sdk_wrapper_->PutDeadline(deadline_ms);
    KVCM_LOG_DEBUG("save kv caches with uri_str_vec %s, block_buffers %s",
                   DebugStringUtil::ToString(uri_str_vec).c_str(),
                   DebugStringUtil::ToString(block_buffers).c_str());
#if defined(USING_CUDA) || defined(USING_MUSA)
    auto check_ec = PrintBlockHashAndUri("put_", uri_str_vec, block_buffers, trace_info);
    if (check_ec != ER_OK) {
        return {check_ec, {}};
    }
#endif
    auto remote_uris = ParseLocations(uri_str_vec);
    auto actual_remote_uris = std::make_shared<std::vector<DataStorageUri>>();
    auto ec = sdk_wrapper_->Put(remote_uris, block_buffers, actual_remote_uris, deadline_ms, entry_deadline);
    if (ec != ER_OK) {
        KVCM_LOG_ERROR("save kv cache failed");
        return {ec, {}};
    }
    return {ER_OK, ConstructLocations(*actual_remote_uris)};
}

ClientErrorCode TransferClientImpl::IsValid(const std::unique_ptr<ClientConfig> &client_config) const {
    if (client_config == nullptr) {
        KVCM_LOG_ERROR("client config is null");
        return ER_INVALID_CLIENT_CONFIG;
    }
    if (client_config->sdk_wrapper_config() == nullptr) {
        KVCM_LOG_ERROR("sdk config is null");
        return ER_INVALID_SDKWRAPPER_CONFIG;
    }
    if (!client_config->sdk_wrapper_config()->Validate()) {
        KVCM_LOG_ERROR("sdk config is invalid");
        return ER_INVALID_SDKWRAPPER_CONFIG;
    }
    return ER_OK;
}

std::vector<DataStorageUri> TransferClientImpl::ParseLocations(const UriStrVec &uri_str_vec) {
    std::vector<DataStorageUri> remote_uris;
    for (const auto &uri_str : uri_str_vec) {
        remote_uris.push_back(DataStorageUri(uri_str));
    }
    return remote_uris;
}

UriStrVec TransferClientImpl::ConstructLocations(const std::vector<DataStorageUri> &uris) {
    UriStrVec uri_str_vec;
    for (const auto &uri : uris) {
        uri_str_vec.push_back(uri.ToUriString());
    }
    return uri_str_vec;
}

std::unique_ptr<TransferClient> TransferClient::Create(const std::string &client_config,
                                                       const InitParams &init_params) {
    LoggerBroker::InitLoggerForClientOnce();
    auto client = std::make_unique<TransferClientImpl>();
    auto ec = client->Init(client_config, init_params);
    if (ec == ER_OK) {
        return client;
    }
    KVCM_LOG_ERROR("create transfer client failed with errocode: %d", ec);
    return nullptr;
}

std::unique_ptr<TransferClient> TransferClient::Create(const std::string &client_config,
                                                       const InitParams &init_params,
                                                       const SharedMemoryRegistration &shared_memory_registration) {
    LoggerBroker::InitLoggerForClientOnce();
    auto client = std::make_unique<TransferClientImpl>();
    // A default-constructed registration is the "register nothing" sentinel and
    // is filtered out during preparation; a partially filled one is rejected there.
    auto ec = client->InitInternal(client_config, init_params, {shared_memory_registration}, {});
    if (ec == ER_OK) {
        return client;
    }
    KVCM_LOG_ERROR("create transfer client with shared memory failed with errocode: %d", ec);
    return nullptr;
}

std::unique_ptr<TransferClient> TransferClient::Create(const std::string &client_config,
                                                       const InitParams &init_params,
                                                       const ClientMemoryRegistrations &memory_registrations) {
    LoggerBroker::InitLoggerForClientOnce();
    auto client = std::make_unique<TransferClientImpl>();
    auto ec = client->InitInternal(client_config, init_params, {memory_registrations.host}, memory_registrations.gpu);
    if (ec == ER_OK) {
        return client;
    }
    KVCM_LOG_ERROR("create transfer client with memory registrations failed with errocode: %d", ec);
    return nullptr;
}

std::unique_ptr<TransferClient> TransferClient::Create(const std::string &client_config,
                                                       const InitParams &init_params,
                                                       const std::vector<SharedMemoryRegistration> &host_registrations,
                                                       const std::vector<GpuMemorySpan> &gpu_registrations) {
    LoggerBroker::InitLoggerForClientOnce();
    auto client = std::make_unique<TransferClientImpl>();
    auto ec = client->InitInternal(client_config, init_params, host_registrations, gpu_registrations);
    if (ec == ER_OK) {
        return client;
    }
    KVCM_LOG_ERROR("create transfer client with host registration list failed with errocode: %d", ec);
    return nullptr;
}

} // namespace kv_cache_manager

#undef DEFER
#undef CHECK_SDK_BASE
#undef CHECK_SDK
#undef CHECK_SDK_WITH_TYPE
