#include "kv_cache_manager/client/src/kv_meta_transfer_client_impl.h"

#include <limits>
#include "kv_cache_manager/client/include/transfer_client.h"
#include <sys/stat.h>
#include <thread>
#include <utility>

#include "kv_cache_manager/client/src/internal/config/client_config.h"
#include "kv_cache_manager/client/src/internal/config/sdk_config.h"
#include "kv_cache_manager/client/src/internal/sdk/sdk_wrapper.h"
#include "src/master/common/logger.h"
#include "src/master/data_storage/data_storage_uri.h"
#include "src/master/data_storage/kv_meta_uri.h"

namespace kv_cache_manager {
namespace {
bool AddressRangeIsRepresentable(const void *base, std::size_t size) {
    if (base == nullptr) {
        return size == 0;
    }
    const auto address = reinterpret_cast<std::uintptr_t>(base);
    return size <= std::numeric_limits<std::uintptr_t>::max() - address;
}

} // namespace

ClientErrorCode ValidateKvMetaBuffer(const BlockBuffer &buffer, std::uint64_t size, MemoryType type) {
    if (buffer.iovs.empty()) {
        return ER_INVALID_PARAMS;
    }
    for (const auto &iov : buffer.iovs) {
        if (iov.ignore || !iov.base || !iov.size || iov.size > size || iov.type != type ||
            (type != MemoryType::CPU && type != MemoryType::GPU) || !AddressRangeIsRepresentable(iov.base, iov.size)) {
            return ER_INVALID_LOCAL_BUFFERS;
        }
        size -= iov.size;
    }
    return size == 0 ? ER_OK : ER_INVALID_LOCAL_BUFFERS;
}

KvMetaTransferClientImpl::KvMetaTransferClientImpl(std::shared_ptr<RangeTransfer> worker, std::uint64_t limit)
    : shared_worker_(std::move(worker)), max_object_bytes_(limit) {}

KvMetaTransferClientImpl::~KvMetaTransferClientImpl() {
    if (!sdk_wrapper_ || !sdk_wrapper_->CompletionUnconfirmed()) {
        return;
    }
    // The executor, SDK handles and duplicated fds must outlive stuck I/O.
    // Join off the closing thread. If a worker never returns, the SDK stays
    // quarantined for the rest of the process.
    auto *retired = sdk_wrapper_.release();
    try {
        std::thread([retired]() { delete retired; }).detach();
    } catch (...) {
        KVCM_LOG_ERROR("Cannot start KVMeta SDK retirement thread; retaining SDK until process exit");
    }
}

ClientErrorCode ValidateKvMetaMemoryRegistrations(const InitParams &init_params,
                                                  const KvMetaMemoryRegistrations *memory_registrations) {
    if (init_params.regist_span != nullptr) {
        const auto &span = *init_params.regist_span;
        if ((span.base == nullptr) != (span.size == 0) || !AddressRangeIsRepresentable(span.base, span.size)) {
            KVCM_LOG_WARN("KVMeta registered span is incomplete or its address range overflows");
            return ER_INVALID_PARAMS;
        }
    }
    if (memory_registrations == nullptr) {
        return ER_OK;
    }
    if (!memory_registrations->gpu.empty() &&
        (GpuMemoryReleaseState::RegistrationBlocked().load(std::memory_order_acquire) ||
         !memory_registrations->gpu_release_state)) {
        KVCM_LOG_ERROR("GPU registration unavailable after unsafe cleanup; restart process");
        return ER_INVALID_PARAMS;
    }
    if (memory_registrations->gpu.size() > 64) {
        return ER_INVALID_PARAMS;
    }
    const auto &gpu = memory_registrations->gpu;
    for (std::size_t i = 0; i < gpu.size(); ++i) {
        const auto &span = gpu[i];
        if (span.base == nullptr || span.size == 0 || span.device_id < 0 ||
            !AddressRangeIsRepresentable(span.base, span.size)) {
            return ER_INVALID_PARAMS;
        }
        const auto begin = reinterpret_cast<std::uintptr_t>(span.base);
        for (std::size_t j = 0; j < i; ++j) {
            const auto other = reinterpret_cast<std::uintptr_t>(gpu[j].base);
            if (begin < other + gpu[j].size && other < begin + span.size) {
                return ER_INVALID_PARAMS;
            }
        }
    }
    const auto *shared_memory_registration = &memory_registrations->host;
    const auto &registration = *shared_memory_registration;
    const bool disabled = registration.fd == -1 && registration.base == nullptr && registration.size == 0;
    if (disabled) {
        return ER_OK;
    }
    if (registration.fd < 0 || registration.base == nullptr || registration.size == 0 ||
        !AddressRangeIsRepresentable(registration.base, registration.size)) {
        KVCM_LOG_WARN("KVMeta shared-memory registration is incomplete or its address range overflows");
        return ER_INVALID_PARAMS;
    }
    struct stat file_stat {};
    if (fstat(registration.fd, &file_stat) != 0 || file_stat.st_size < 0 ||
        static_cast<std::uintmax_t>(file_stat.st_size) < registration.size) {
        KVCM_LOG_WARN("KVMeta shared-memory fd is invalid or smaller than the registered range");
        return ER_INVALID_PARAMS;
    }
    return ER_OK;
}

ClientErrorCode ValidateKvMetaTransferClientConfig(const std::string &client_config,
                                                   const InitParams &init_params,
                                                   const std::string *expected_instance_group,
                                                   const std::string *expected_instance_id) {
    if (client_config.empty() || init_params.self_location_spec_name != kKvMetaValueSpecName) {
        return ER_INVALID_PARAMS;
    }

    // Check explicit backends before registration. The parsed SDK map also
    // contains defaults for backends that this caller did not request.
    rapidjson::Document doc;
    doc.Parse(client_config.c_str());
    if (doc.HasParseError() || !doc.IsObject()) {
        return ER_INVALID_CLIENT_CONFIG;
    }
    if (doc.HasMember("sdk_config") && doc["sdk_config"].IsObject() &&
        doc["sdk_config"].HasMember("sdk_backend_configs")) {
        const auto &backends = doc["sdk_config"]["sdk_backend_configs"];
        if (!backends.IsArray()) {
            return ER_INVALID_CLIENT_CONFIG;
        }
        for (const auto &backend : backends.GetArray()) {
            if (!backend.IsObject() || !backend.HasMember("type") || !backend["type"].IsString()) {
                return ER_INVALID_CLIENT_CONFIG;
            }
            if (!IsTairMempoolStorageType(ToDataStorageType(backend["type"].GetString()))) {
                return ER_SERVICE_UNSUPPORTED;
            }
        }
    }
    ClientConfig parsed_config;
    if (!parsed_config.FromRapidValue(doc)) {
        return ER_INVALID_CLIENT_CONFIG;
    }
    const auto &location_specs = parsed_config.location_spec_infos();
    const auto value_spec = location_specs.find(kKvMetaValueSpecName);
    if (parsed_config.block_size() != 1 || location_specs.size() != 1 || value_spec == location_specs.end() ||
        value_spec->second != 1 || !parsed_config.location_spec_groups().empty()) {
        KVCM_LOG_WARN("KVMeta transfer config must use only the fixed schema marker value=1");
        return ER_INVALID_CLIENT_CONFIG;
    }
    if ((expected_instance_group != nullptr && parsed_config.instance_group() != *expected_instance_group) ||
        (expected_instance_id != nullptr && parsed_config.instance_id() != *expected_instance_id)) {
        KVCM_LOG_WARN("KVMeta metadata and transfer client identities do not match");
        return ER_INVALID_CLIENT_CONFIG;
    }
    const auto wrapper_config = parsed_config.sdk_wrapper_config();
    if (!wrapper_config || wrapper_config->thread_num() == 0 || wrapper_config->queue_size() == 0 ||
        !wrapper_config->Validate()) {
        KVCM_LOG_WARN("KVMeta sdk wrapper config is invalid");
        return ER_INVALID_SDKWRAPPER_CONFIG;
    }
    return ER_OK;
}

ClientErrorCode KvMetaTransferClientImpl::Init(const std::string &client_config,
                                               const InitParams &init_params,
                                               std::uint64_t max_object_bytes,
                                               const KvMetaMemoryRegistrations *memory_registrations) {
    if (!(init_params.role_type & RoleType::WORKER) || init_params.self_location_spec_name.empty() ||
        init_params.storage_configs.empty() || max_object_bytes == 0 || max_object_bytes > kKvMetaMaxValueBytes) {
        return ER_INVALID_PARAMS;
    }
    const auto registration_ec = ValidateKvMetaMemoryRegistrations(init_params, memory_registrations);
    if (registration_ec != ER_OK) {
        return registration_ec;
    }
    const auto validation_ec = ValidateKvMetaTransferClientConfig(client_config, init_params);
    if (validation_ec != ER_OK) {
        return validation_ec;
    }
    std::vector<std::shared_ptr<StorageConfig>> stores;
    if (!Jsonizable::FromJsonString(init_params.storage_configs, stores) || stores.empty()) {
        return ER_INVALID_STORAGE_CONFIG;
    }
    for (const auto &store : stores) {
        if (!store || !IsTairMempoolStorageType(store->type())) {
            return ER_SERVICE_UNSUPPORTED;
        }
    }
    client_config_ = std::make_unique<ClientConfig>();
    if (!client_config_->FromJsonString(client_config)) {
        client_config_.reset();
        return ER_INVALID_CLIENT_CONFIG;
    }
    sdk_wrapper_ = std::make_unique<SdkWrapper>();
    const auto ec = sdk_wrapper_->Init(client_config_,
                                       init_params,
                                       memory_registrations,
                                       /*wait_for_completion=*/true);
    if (ec != ER_OK) {
        sdk_wrapper_.reset();
        client_config_.reset();
        return ec;
    }
    max_object_bytes_ = max_object_bytes;
    return ER_OK;
}

bool KvMetaTransferClientImpl::SupportsTransferRanges() const {
    if (shared_worker_) return shared_worker_->SupportsTransferRanges();
    return sdk_wrapper_ && sdk_wrapper_->SupportsTransferRanges();
}

ClientErrorCode KvMetaTransferClientImpl::LoadObjects(const UriStrVec &uri_str_vec,
                                                      const std::vector<std::uint64_t> &value_sizes,
                                                      const BlockBuffers &object_buffers) {
    std::vector<DataStorageUri> locations;
    if (const auto ec = ParseAndValidateObjects(uri_str_vec, value_sizes, object_buffers, locations); ec != ER_OK) {
        return ec;
    }
    const auto ec = Transfer(TransferDirection::Read, uri_str_vec, locations, object_buffers);
    // Only validation above can reject an unsupported URI before I/O. A backend
    // rejection may mask another group's unconfirmed access to the destination.
    return ec == ER_SERVICE_UNSUPPORTED ? ER_SDKREAD_ERROR : ec;
}

ClientErrorCode KvMetaTransferClientImpl::Transfer(TransferDirection direction, const UriStrVec &uris,
                                                    const std::vector<DataStorageUri> &locations,
                                                    const BlockBuffers &buffers, WriteDrainProbe *late_drain) {
    const std::vector<uint64_t> offsets(locations.size(), 0);
    if (shared_worker_) {
        return shared_worker_->TransferRanges(direction, uris, buffers, offsets, 0, late_drain);
    }
    if (!sdk_wrapper_ || !sdk_wrapper_->WaitsForCompletion()) {
        return ER_INVALID_SDKWRAPPER_CONFIG;
    }
    return sdk_wrapper_->TransferRanges(direction, locations, buffers, offsets, 0, late_drain);
}

std::pair<ClientErrorCode, UriStrVec> KvMetaTransferClientImpl::SaveObjects(
    const UriStrVec &uri_str_vec, const std::vector<std::uint64_t> &value_sizes, const BlockBuffers &object_buffers) {
    WriteDrainProbe unused;
    return SaveWithDrain(uri_str_vec, value_sizes, object_buffers, unused);
}

std::pair<ClientErrorCode, UriStrVec> KvMetaTransferClientImpl::SaveWithDrain(
    const UriStrVec &uri_str_vec, const std::vector<std::uint64_t> &value_sizes,
    const BlockBuffers &object_buffers, WriteDrainProbe &late_drain) {
    late_drain = {};
    std::vector<DataStorageUri> locations;
    if (const auto ec = ParseAndValidateObjects(uri_str_vec, value_sizes, object_buffers, locations); ec != ER_OK) {
        return {ec, {}};
    }
    if (!shared_worker_ && (!sdk_wrapper_ || !sdk_wrapper_->WaitsForCompletion())) {
        return {ER_INVALID_SDKWRAPPER_CONFIG, {}};
    }
    const auto ec = Transfer(TransferDirection::Write, uri_str_vec, locations, object_buffers, &late_drain);
    if (ec != ER_OK) {
        // Reserve these codes for this client's pre-I/O validation above.
        // A backend can report the same code after submitting work; do not
        // let that authorize an object-client abort and address reuse.
        if (ec == ER_INVALID_PARAMS || ec == ER_INVALID_LOCAL_BUFFERS || ec == ER_INVALID_SDKWRAPPER_CONFIG ||
            ec == ER_SERVICE_UNSUPPORTED) {
            return {ER_SDKWRITE_ERROR, {}};
        }
        return {ec, {}};
    }
    return {ER_OK, uri_str_vec};
}

ClientErrorCode KvMetaTransferClientImpl::ParseAndValidateObjects(const UriStrVec &uri_str_vec,
                                                                  const std::vector<std::uint64_t> &value_sizes,
                                                                  const BlockBuffers &object_buffers,
                                                                  std::vector<DataStorageUri> &locations) const {
    if (max_object_bytes_ == 0 || uri_str_vec.empty() || uri_str_vec.size() > kKvMetaMaxBatchItems ||
        uri_str_vec.size() != value_sizes.size() || uri_str_vec.size() != object_buffers.size()) {
        return ER_INVALID_PARAMS;
    }
    locations.reserve(uri_str_vec.size());
    std::uint64_t batch_bytes = 0;
    for (std::size_t i = 0; i < uri_str_vec.size(); ++i) {
        auto &location = locations.emplace_back();
        const std::uint64_t expected_size = value_sizes[i];
        std::uint64_t uri_size = 0;
        if (expected_size == 0 || expected_size > max_object_bytes_ || expected_size > kKvMetaMaxBatchBytes ||
            batch_bytes > kKvMetaMaxBatchBytes - expected_size ||
            !ParseKvMetaLocation(uri_str_vec[i], location, uri_size) || uri_size != expected_size ||
            object_buffers[i].iovs.empty()) {
            return ER_INVALID_PARAMS;
        }
        // A saved position can outlive both its allocation and its provider.
        // Refill legacy entries under a fresh key namespace, or drain old
        // users and invalidate them before refilling. Never guess a generation
        // or delete by key on a read failure (a newer write may already exist).
        std::uint64_t generation = 0;
        if (location.GetParam("alloc_instance").empty() ||
            !ParseKvMetaUriNumber(location, "alloc_generation", generation) || !generation) {
            return ER_SERVICE_UNSUPPORTED;
        }
        batch_bytes += expected_size;

        const auto ec = ValidateKvMetaBuffer(object_buffers[i], expected_size, object_buffers.front().iovs.front().type);
        if (ec != ER_OK) {
            return ec;
        }
    }
    return ER_OK;
}


std::unique_ptr<KvMetaTransferClient> KvMetaTransferClient::Create(const std::string &client_config,
                                                                   const InitParams &init_params,
                                                                   std::uint64_t max_object_bytes) {
    LoggerBroker::InitLoggerForClientOnce();
    auto client = std::make_unique<KvMetaTransferClientImpl>();
    if (client->Init(client_config, init_params, max_object_bytes, nullptr) != ER_OK) {
        return nullptr;
    }
    return client;
}

std::unique_ptr<KvMetaTransferClient>
KvMetaTransferClient::Create(const std::string &client_config,
                             const InitParams &init_params,
                             std::uint64_t max_object_bytes,
                             const SharedMemoryRegistration &shared_memory_registration) {
    LoggerBroker::InitLoggerForClientOnce();
    auto client = std::make_unique<KvMetaTransferClientImpl>();
    KvMetaMemoryRegistrations registrations;
    registrations.host = shared_memory_registration;
    if (client->Init(client_config, init_params, max_object_bytes, &registrations) != ER_OK) {
        return nullptr;
    }
    return client;
}

std::unique_ptr<KvMetaTransferClient>
KvMetaTransferClient::CreateWithMemoryRegistrations(const std::string &client_config,
                                                    const InitParams &init_params,
                                                    std::uint64_t max_object_bytes,
                                                    const KvMetaMemoryRegistrations &registrations) {
    LoggerBroker::InitLoggerForClientOnce();
    auto client = std::make_unique<KvMetaTransferClientImpl>();
    if (client->Init(client_config, init_params, max_object_bytes, &registrations) != ER_OK) {
        return nullptr;
    }
    return client;
}

} // namespace kv_cache_manager
