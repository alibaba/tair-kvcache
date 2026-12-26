#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <pybind11/gil.h>
#include <pybind11/native_enum.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <string_view>

#include "kv_cache_manager/client/include/kv_meta_object_client.h"
#include "kv_cache_manager/client/include/transfer_client.h"
#include "kv_cache_manager/client/pybind/kv_meta_object_native_api.h"
#include "kv_cache_manager/client/pybind/python_client_owner.h"
#include "kv_cache_manager/client/src/kv_meta_object_client_impl.h"
#include "kv_cache_manager/common/logger.h"

namespace py = pybind11;
namespace kvcm = kv_cache_manager;

namespace {
using SteadyClock = std::chrono::steady_clock;

bool TraceFlag(const char *name) {
    const char *value = std::getenv(name);
    return value != nullptr && value[0] == '1' && value[1] == '\0';
}

bool TraceSlowNativeGetEnabled() {
    static const bool enabled = TraceFlag("KVCM_TRACE_SLOW_NATIVE_GET");
    return enabled;
}

bool MidTailTraceHostSelected() {
    const char *configured = std::getenv("KVCM_TRACE_NATIVE_GET_MID_TAIL_HOSTS");
    if (configured == nullptr) {
        return true;
    }
    char hostname[256] = {};
    if (gethostname(hostname, sizeof(hostname) - 1) != 0) {
        return false;
    }
    std::string_view hosts(configured);
    while (!hosts.empty()) {
        const auto separator = hosts.find(',');
        const auto host = hosts.substr(0, separator);
        const auto start = host.find_first_not_of(" \t\r\n");
        const auto end = host.find_last_not_of(" \t\r\n");
        if (start != std::string_view::npos && host.substr(start, end - start + 1) == hostname) {
            return true;
        }
        if (separator == std::string_view::npos) {
            break;
        }
        hosts.remove_prefix(separator + 1);
    }
    return false;
}

bool TraceNativeGetMidTailEnabled() {
    static const bool enabled = TraceFlag("KVCM_TRACE_NATIVE_GET_MID_TAIL") && MidTailTraceHostSelected();
    return enabled;
}

bool TakeTraceSample(std::atomic<int64_t> &next_sample_ms, int64_t now_ms) {
    auto next_ms = next_sample_ms.load(std::memory_order_relaxed);
    return now_ms >= next_ms
           && next_sample_ms.compare_exchange_strong(next_ms, now_ms + 1000, std::memory_order_relaxed);
}

void TraceNativeGet(const std::string &trace_id,
                    SteadyClock::time_point started,
                    SteadyClock::time_point returned,
                    SteadyClock::time_point resumed,
                    kvcm::ClientErrorCode code) {
    using namespace std::chrono;
    const auto wall = resumed - started;
    const bool slow = wall >= milliseconds(100) && TraceSlowNativeGetEnabled();
    const bool mid_tail = wall >= milliseconds(10) && wall < milliseconds(100) && TraceNativeGetMidTailEnabled();
    const bool p99_tail = mid_tail && wall >= milliseconds(30);
    if ((!slow && !mid_tail) || trace_id.size() != 32 || trace_id[12] != '4' ||
        std::string_view("89ab").find(trace_id[16]) == std::string_view::npos ||
        !std::all_of(trace_id.begin(), trace_id.end(), [](char ch) {
            return ('0' <= ch && ch <= '9') || ('a' <= ch && ch <= 'f');
        })) {
        return;
    }
    // Keep separate log budgets so spikes in one band cannot hide the others.
    static std::atomic<int64_t> next_slow_sample_ms{std::numeric_limits<int64_t>::min()};
    static std::atomic<int64_t> next_mid_tail_sample_ms{std::numeric_limits<int64_t>::min()};
    static std::atomic<int64_t> next_p99_tail_sample_ms{std::numeric_limits<int64_t>::min()};
    auto &budget = slow ? next_slow_sample_ms : (p99_tail ? next_p99_tail_sample_ms : next_mid_tail_sample_ms);
    const char *band = slow ? "ge_100ms" : (p99_tail ? "30_to_lt_100ms" : "10_to_lt_30ms");
    if (!TakeTraceSample(budget, duration_cast<milliseconds>(resumed.time_since_epoch()).count())) {
        return;
    }
    py::gil_scoped_release release;
    KVCM_LOG_WARN("KVMeta native Get phases trace_id[%s] native_us[%lld] python_resume_us[%lld] code[%d] band[%s]",
                  trace_id.c_str(),
                  static_cast<long long>(duration_cast<microseconds>(returned - started).count()),
                  static_cast<long long>(duration_cast<microseconds>(resumed - returned).count()),
                  static_cast<int>(code),
                  band);
}

struct ObjectNativeApiOwner {
    std::shared_ptr<kvcm::KvMetaObjectClient> client;
    KvcmObjectNativeApiV2 api;
};

// Preserve the existing C table and callback layout. Only pending copies
// export an opaque owner. Neither transport internals nor Python are needed.
int PollNativeFence(uint64_t, uint64_t cookie, int32_t, int abandon) noexcept {
    std::unique_ptr<kvcm::ObjectTransferContext::Fence> fence(reinterpret_cast<kvcm::ObjectTransferContext::Fence *>(cookie));
    if (abandon || !fence) return -1;
    const int result = fence->Query();
    if (!result) fence.release(); // The same ticket still owns the pending notification.
    return result;
}

struct NativeFenceOutput {
    KvcmObjectNativeDrain *out;
    kvcm::ObjectTransfer transfer;
    explicit NativeFenceOutput(KvcmObjectNativeDrain *drain)
        : out(drain), transfer(drain ? std::make_shared<kvcm::ObjectTransferContext>() : nullptr) {}
    ~NativeFenceOutput() {
        if (transfer && transfer->fence) {
            *out = {0, reinterpret_cast<uintptr_t>(transfer->fence.release()), -1, PollNativeFence};
        }
    }
};

extern "C" KvcmObjectNativeResultV2 SaveNativeObjectTracked(
    void *context, const KvcmObjectNativeSaveRequestV2 *request, KvcmObjectNativeDrain *drain) noexcept {
    // A live output belongs to the previous operation. Never overwrite it.
    if (drain && drain->poll) return {kvcm::ER_INVALID_PARAMS, true};
    if (context == nullptr || request == nullptr || request->key == nullptr || request->key_size == 0 ||
        request->key_size > 512 || request->trace_id == nullptr || request->trace_id_size == 0 ||
        request->buffer == nullptr || request->buffer_size == 0 ||
        request->buffer_size > std::numeric_limits<size_t>::max() || request->memory_type > 1 ||
        request->has_userdata1 > 1 || request->has_userdata2 > 1 ||
        (request->has_userdata2 && (request->userdata2 == nullptr ||
                                    request->userdata2_size > kvcm::kKvMetaMaxObjectUserData2Bytes))) {
        return {kvcm::ER_INVALID_PARAMS, false};
    }
    auto &client = *static_cast<kvcm::KvMetaObjectClient *>(context);
    try {
        NativeFenceOutput output(drain);
        const std::string trace_id(request->trace_id, request->trace_id_size);
        const std::vector<std::string> keys{std::string(request->key, request->key_size)};
        const std::vector<uint64_t> sizes{request->buffer_size};
        const kvcm::MemoryType memory = request->memory_type == 0 ? kvcm::MemoryType::CPU : kvcm::MemoryType::GPU;
        const kvcm::BlockBuffers buffers{
            {{{memory, request->buffer, static_cast<size_t>(request->buffer_size), false}}}};
        std::vector<kvcm::KvMetaObjectUserData> user_data;
        if (request->has_userdata1 || request->has_userdata2) {
            auto &value = user_data.emplace_back();
            if (request->has_userdata1) {
                value.userdata1 = request->userdata1;
            }
            if (request->has_userdata2) {
                value.userdata2.emplace(request->userdata2, request->userdata2_size);
            }
        }
        try {
            auto *impl = drain ? dynamic_cast<kvcm::KvMetaObjectClientImpl *>(&client) : nullptr;
            const auto result = impl ? impl->SaveObject(trace_id, keys, sizes, buffers, user_data, output.transfer)
                                     : client.SaveObjectsWithUserData(trace_id, keys, sizes, buffers, user_data);
            return {result.ec, result.data_transfer_may_be_inflight};
        } catch (...) { return {kvcm::ER_SDKWRITE_ERROR, true}; }
    } catch (...) { return {kvcm::ER_SDKWRITE_ERROR, false}; }
}

extern "C" KvcmObjectNativeResultV2 SaveNativeObject(void *context,
                                                     const KvcmObjectNativeSaveRequestV2 *request) noexcept {
    return SaveNativeObjectTracked(context, request, nullptr);
}

template <typename Owner>
py::capsule ExportObjectCapability(std::unique_ptr<Owner> owner, const char *name) {
    py::capsule capsule(&owner->api, name, static_cast<PyCapsule_Destructor>(nullptr));
    if (PyCapsule_SetContext(capsule.ptr(), owner.get()) != 0 ||
        PyCapsule_SetDestructor(capsule.ptr(), [](PyObject *object) {
            delete static_cast<Owner *>(PyCapsule_GetContext(object));
        }) != 0) {
        throw py::error_already_set();
    }
    owner.release();
    return capsule;
}

py::capsule ExportObjectNativeApi(std::shared_ptr<kvcm::KvMetaObjectClient> client) {
    auto owner = std::make_unique<ObjectNativeApiOwner>();
    owner->client = std::move(client);
    owner->api = {
        KVCM_OBJECT_NATIVE_API_VERSION_2, sizeof(KvcmObjectNativeApiV2), owner->client.get(), SaveNativeObject, SaveNativeObjectTracked};
    return ExportObjectCapability(std::move(owner), KVCM_OBJECT_NATIVE_API_CAPSULE_V2);
}

struct ObjectNativeLoadOwner {
    std::shared_ptr<kvcm::KvMetaObjectClient> client;
    std::shared_ptr<const kvcm::ObjectMeta> meta;
    KvcmObjectNativeLoadApiV1 api;
};

extern "C" KvcmObjectNativeResultV2 LoadNativeObjectTracked(
    void *context, const KvcmObjectNativeLoadRequestV1 *request, KvcmObjectNativeDrain *drain) noexcept {
    // A live output belongs to the previous operation. Never overwrite it.
    if (drain && drain->poll) return {kvcm::ER_INVALID_PARAMS, true};
    if (context == nullptr || request == nullptr || request->trace_id == nullptr ||
        request->trace_id_size == 0 || request->buffer == nullptr || request->buffer_size == 0 ||
        request->buffer_size > std::numeric_limits<size_t>::max() || request->memory_type > 1) {
        return {kvcm::ER_INVALID_PARAMS, false};
    }
    const auto &owner = *static_cast<ObjectNativeLoadOwner *>(context);
    if (request->buffer_size != owner.meta->SizeBytes()) {
        return {kvcm::ER_INVALID_LOCAL_BUFFERS, false};
    }
    try {
        NativeFenceOutput output(drain);
        const std::string trace(request->trace_id, request->trace_id_size);
        const auto memory = request->memory_type == 0 ? kvcm::MemoryType::CPU : kvcm::MemoryType::GPU;
        const kvcm::BlockBuffer buffer{{{memory, request->buffer, static_cast<size_t>(request->buffer_size), false}}};
        try {
            auto *impl = drain ? dynamic_cast<kvcm::KvMetaObjectClientImpl *>(owner.client.get()) : nullptr;
            const auto result = impl ? impl->LoadObject(*owner.meta, buffer, trace, output.transfer)
                                     : owner.client->LoadFromMeta(*owner.meta, buffer, trace);
            return {result.ec, result.data_transfer_may_be_inflight};
        } catch (...) { return {kvcm::ER_SDKREAD_ERROR, true}; }
    } catch (...) { return {kvcm::ER_SDKREAD_ERROR, false}; }
}

extern "C" KvcmObjectNativeResultV2 LoadNativeObject(void *context,
                                                     const KvcmObjectNativeLoadRequestV1 *request) noexcept {
    return LoadNativeObjectTracked(context, request, nullptr);
}

std::unique_ptr<ObjectNativeLoadOwner> MakeNativeLoadOwner(std::shared_ptr<kvcm::KvMetaObjectClient> client,
                                                           std::shared_ptr<const kvcm::ObjectMeta> meta) {
    auto owner = std::make_unique<ObjectNativeLoadOwner>();
    owner->client = std::move(client);
    owner->meta = std::move(meta);
    const auto hint = owner->meta->UserData().userdata1;
    owner->api = {KVCM_OBJECT_NATIVE_LOAD_VERSION_1,
                  sizeof(KvcmObjectNativeLoadApiV1),
                  owner.get(),
                  owner->client.get(),
                  LoadNativeObject,
                  owner->meta->SizeBytes(),
                  static_cast<uint8_t>(hint.has_value()),
                  hint.value_or(0),
                  LoadNativeObjectTracked};
    return owner;
}

py::capsule ExportObjectNativeLoad(std::shared_ptr<kvcm::KvMetaObjectClient> client,
                                  std::shared_ptr<const kvcm::ObjectMeta> meta) {
    return ExportObjectCapability(MakeNativeLoadOwner(std::move(client), std::move(meta)),
                                KVCM_OBJECT_NATIVE_LOAD_CAPSULE_V1);
}

struct ObjectNativeGetOwner {
    std::shared_ptr<kvcm::KvMetaObjectClient> client;
    KvcmObjectNativeGetApiV1 api;
};

// Native callers pass UTF-8 byte spans instead of Python strings. Reject
// truncated, overlong, surrogate and out-of-range sequences before the RPC.
bool IsNativeGetText(const char *data, size_t size) noexcept {
    if (!data || size == 0 || size > std::string().max_size()) {
        return false;
    }
    const auto *bytes = reinterpret_cast<const unsigned char *>(data);
    for (size_t i = 0; i < size;) {
        const auto lead = bytes[i++];
        if (lead < 0x80) {
            continue;
        }
        if (lead < 0xc2 || lead > 0xf4) {
            return false;
        }
        const size_t tail = lead < 0xe0 ? 1 : (lead < 0xf0 ? 2 : 3);
        if (size - i < tail || (lead == 0xe0 && bytes[i] < 0xa0) || (lead == 0xed && bytes[i] >= 0xa0) ||
            (lead == 0xf0 && bytes[i] < 0x90) || (lead == 0xf4 && bytes[i] >= 0x90)) {
            return false;
        }
        for (size_t j = 0; j < tail; ++j) {
            if ((bytes[i++] & 0xc0) != 0x80) {
                return false;
            }
        }
    }
    return true;
}

extern "C" void ReleaseNativeObjectLoad(const KvcmObjectNativeLoadApiV1 *load) noexcept {
    if (load != nullptr) {
        delete static_cast<ObjectNativeLoadOwner *>(load->context);
    }
}

extern "C" KvcmObjectNativeGetResultV1 GetNativeObject(void *context,
                                                       const KvcmObjectNativeGetRequestV1 *request) noexcept {
    using namespace std::chrono;
    if (!context || !request || request->key_size > kvcm::kKvMetaMaxKeyBytes ||
        !IsNativeGetText(request->key, request->key_size) ||
        !IsNativeGetText(request->trace_id, request->trace_id_size)) {
        return {kvcm::ER_INVALID_PARAMS, false, nullptr, 0};
    }
    const auto &client = static_cast<ObjectNativeGetOwner *>(context)->client;
    const auto deadline = nanoseconds(request->deadline_ns);
    auto expired = [&] { return SteadyClock::now().time_since_epoch() >= deadline; };
    int64_t native_ns = 0;
    try {
        const std::string key(request->key, request->key_size);
        const std::string trace_id(request->trace_id, request->trace_id_size);
        const auto started = SteadyClock::now();
        const auto now = started.time_since_epoch();
        if (deadline <= now || deadline - now < milliseconds(1)) {
            return {kvcm::ER_SDK_TIMEOUT, true, nullptr, 0};
        }
        const auto timeout_ms = duration_cast<milliseconds>(deadline - now).count();
        if (timeout_ms > 600000) {
            return {kvcm::ER_INVALID_PARAMS, false, nullptr, 0};
        }
        auto result = client->GetObjectMeta(key, static_cast<uint32_t>(timeout_ms), trace_id);
        const auto returned = SteadyClock::now();
        native_ns = duration_cast<nanoseconds>(returned - started).count();
        if (result.first != kvcm::ER_OK) {
            return {result.first, result.first == kvcm::ER_SDK_TIMEOUT || expired(), nullptr, native_ns};
        }
        std::unique_ptr<ObjectNativeLoadOwner> load;
        if (result.second && !expired()) {
            load = MakeNativeLoadOwner(client, std::make_shared<kvcm::ObjectMeta>(std::move(*result.second)));
        }
        if (expired()) {
            return {kvcm::ER_SDK_TIMEOUT, true, nullptr, native_ns};
        }
        return {kvcm::ER_OK, false, load ? &load.release()->api : nullptr, native_ns};
    } catch (...) { return {kvcm::ER_SDKREAD_ERROR, expired(), nullptr, native_ns}; }
}

py::capsule ExportObjectNativeGet(std::shared_ptr<kvcm::KvMetaObjectClient> client) {
    auto owner = std::make_unique<ObjectNativeGetOwner>();
    owner->client = std::move(client);
    owner->api = {KVCM_OBJECT_NATIVE_GET_VERSION_1,
                  sizeof(KvcmObjectNativeGetApiV1),
                  owner.get(),
                  owner->client.get(),
                  GetNativeObject,
                  ReleaseNativeObjectLoad};
    return ExportObjectCapability(std::move(owner), KVCM_OBJECT_NATIVE_GET_CAPSULE_V1);
}

struct OSException {
    int errcode;
};

struct PyRegistSpan {
    kvcm::RegistSpan span;
    int fd{-1};
    py::object owner{py::none()};

    void set_base_as_uint64(uint64_t base_ptr) { span.set_base_as_uint64(base_ptr); }
    uint64_t base_as_uint64() const { return span.base_as_uint64(); }
    void set_size(size_t size) { span.size = size; }
    size_t size() const { return span.size; }
};

// Unsafe registrations retain owners until process exit, including during
// interpreter shutdown. Native admission is permanently closed after failure,
// so retries cannot accumulate new registered allocations.
void QuarantineGpuOwners(const std::shared_ptr<kvcm::GpuMemoryReleaseState> &state,
                         py::object &gpu_owner,
                         py::object &host_owner,
                         std::shared_ptr<PyRegistSpan> &span) {
    if (state && !state->release_safe.load(std::memory_order_acquire)) {
        (void)gpu_owner.release();
        (void)host_owner.release();
        if (span) {
            (void)new std::shared_ptr<PyRegistSpan>(std::move(span));
        }
    }
}

struct PyInitParams {
    kvcm::RoleType role_type{kvcm::RoleType::UNKNOWN};
    std::shared_ptr<PyRegistSpan> regist_span;
    std::string self_location_spec_name;
    std::string storage_configs;

    kvcm::InitParams ToCpp() const {
        kvcm::InitParams params;
        params.role_type = role_type;
        params.regist_span = regist_span == nullptr ? nullptr : &regist_span->span;
        params.self_location_spec_name = self_location_spec_name;
        params.storage_configs = storage_configs;
        return params;
    }
};

struct PyKvMetaObjectClientConfig {
    kvcm::KvMetaClientConfig metadata;
    std::string instance_group;
    std::string user_data;
    std::string transfer_client_config;
    PyInitParams transfer_init_params;
    std::uint64_t max_object_bytes{1024ULL * 1024ULL * 1024ULL};
    std::int32_t write_timeout_seconds{30};
    std::vector<std::tuple<std::uint64_t, std::size_t, int>> gpu_memory_spans;
    py::object gpu_memory_owner = py::none();

    kvcm::KvMetaObjectClientConfig ToCpp() const {
        kvcm::KvMetaObjectClientConfig config;
        config.metadata = metadata;
        config.instance_group = instance_group;
        config.user_data = user_data;
        config.transfer_client_config = transfer_client_config;
        config.transfer_init_params = transfer_init_params.ToCpp();
        config.max_object_bytes = max_object_bytes;
        config.write_timeout_seconds = write_timeout_seconds;
        return config;
    }
};
} // namespace

PYBIND11_MODULE(kvcm_py_client, module) {
    pybind11::register_local_exception_translator([](std::exception_ptr p) {
        try {
            if (p)
                std::rethrow_exception(p);
        } catch (const OSException &e) {
            errno = e.errcode;
            PyErr_SetFromErrno(PyExc_OSError);
        }
    });

    module.doc() = "kvcm_py_client pybind11 extension";
    module.attr("KV_META_GPU_REGISTRATION") = true;
    module.attr("KV_META_OBJECT_API_VERSION") = kvcm::GetKvMetaObjectClientApiVersion();
    module.attr("KV_META_OBJECT_TRANSFER_STATE_VERSION") = kvcm::GetKvMetaObjectTransferStateVersion();
    module.attr("KV_META_OBJECT_ADDRESS_UPDATE_VERSION") = kvcm::GetKvMetaObjectAddressUpdateVersion();
    module.attr("KV_META_OBJECT_METADATA_VERSION") = kvcm::GetKvMetaObjectMetadataVersion();
    module.attr("KV_META_OBJECT_NATIVE_LOAD_VERSION") = KVCM_OBJECT_NATIVE_LOAD_VERSION_1;
    module.attr("KV_META_OBJECT_NATIVE_GET_VERSION") = KVCM_OBJECT_NATIVE_GET_VERSION_1;

    // 绑定枚举
    py::native_enum<kvcm::ClientErrorCode>(module, "ClientErrorCode", "enum.Enum")
        .value("ER_OK", kvcm::ClientErrorCode::ER_OK)
        .value("ER_INVALID_STUB", kvcm::ClientErrorCode::ER_INVALID_STUB)
        .value("ER_INVALID_GRPCSTATUS", kvcm::ClientErrorCode::ER_INVALID_GRPCSTATUS)
        .value("ER_INVALID_PARAMS", kvcm::ClientErrorCode::ER_INVALID_PARAMS)
        .value("ER_INVALID_ROLETYPE", kvcm::ClientErrorCode::ER_INVALID_ROLETYPE)
        .value("ER_INVALID_CLIENT_CONFIG", kvcm::ClientErrorCode::ER_INVALID_CLIENT_CONFIG)
        .value("ER_INVALID_STORAGE_CONFIG", kvcm::ClientErrorCode::ER_INVALID_STORAGE_CONFIG)
        .value("ER_INVALID_SDKWRAPPER_CONFIG", kvcm::ClientErrorCode::ER_INVALID_SDKWRAPPER_CONFIG)
        .value("ER_INVALID_SDKBACKEND_CONFIG", kvcm::ClientErrorCode::ER_INVALID_SDKBACKEND_CONFIG)
        .value("ER_CONNECT_FAIL", kvcm::ClientErrorCode::ER_CONNECT_FAIL)
        .value("ER_THREADPOOL_ERROR", kvcm::ClientErrorCode::ER_THREADPOOL_ERROR)
        .value("ER_SKIPINIT", kvcm::ClientErrorCode::ER_SKIPINIT)
        .value("ER_METACLIENT_INIT_ERROR", kvcm::ClientErrorCode::ER_METACLIENT_INIT_ERROR)
        .value("ER_TRANSFERCLIENT_INIT_ERROR", kvcm::ClientErrorCode::ER_TRANSFERCLIENT_INIT_ERROR)
        .value("ER_MANAGERCLIENT_INIT_ERROR", kvcm::ClientErrorCode::ER_MANAGERCLIENT_INIT_ERROR)
        .value("ER_CLIENT_NOT_EXISTS", kvcm::ClientErrorCode::ER_CLIENT_NOT_EXISTS)
        .value("ER_SERVICE_NO_STATUS", kvcm::ClientErrorCode::ER_SERVICE_NO_STATUS)
        .value("ER_SERVICE_INTERNAL_ERROR", kvcm::ClientErrorCode::ER_SERVICE_INTERNAL_ERROR)
        .value("ER_SERVICE_UNSUPPORTED", kvcm::ClientErrorCode::ER_SERVICE_UNSUPPORTED)
        .value("ER_SERVICE_INVALID_ARGUMENT", kvcm::ClientErrorCode::ER_SERVICE_INVALID_ARGUMENT)
        .value("ER_SERVICE_DUPLICATE_ENTITY", kvcm::ClientErrorCode::ER_SERVICE_DUPLICATE_ENTITY)
        .value("ER_SERVICE_INSTANCE_NOT_EXIST", kvcm::ClientErrorCode::ER_SERVICE_INSTANCE_NOT_EXIST)
        .value("ER_SERVICE_NOT_LEADER", kvcm::ClientErrorCode::ER_SERVICE_NOT_LEADER)
        .value("ER_SERVICE_NOT_READY", kvcm::ClientErrorCode::ER_SERVICE_NOT_READY)
        .value("ER_SERVICE_REACH_MAX_ENTITY_CAPACITY", kvcm::ClientErrorCode::ER_SERVICE_REACH_MAX_ENTITY_CAPACITY)
        .value("ER_SERVICE_RESOURCE_EXHAUSTED", kvcm::ClientErrorCode::ER_SERVICE_RESOURCE_EXHAUSTED)
        .value("ER_SERVICE_NOT_FOUND", kvcm::ClientErrorCode::ER_SERVICE_NOT_FOUND)
        .value("ER_SERVICE_WRITE_IN_PROGRESS", kvcm::ClientErrorCode::ER_SERVICE_WRITE_IN_PROGRESS)
        .value("ER_SERVICE_SESSION_NOT_FOUND", kvcm::ClientErrorCode::ER_SERVICE_SESSION_NOT_FOUND)
        .value("ER_SERVICE_SIZE_MISMATCH", kvcm::ClientErrorCode::ER_SERVICE_SIZE_MISMATCH)
        .value("ER_SERVICE_IO_ERROR", kvcm::ClientErrorCode::ER_SERVICE_IO_ERROR)
        .value("ER_SDK_TIMEOUT", kvcm::ClientErrorCode::ER_SDK_TIMEOUT)
        .value("ER_GETSDK_ERROR", kvcm::ClientErrorCode::ER_GETSDK_ERROR)
        .value("ER_CREATESDK_ERROR", kvcm::ClientErrorCode::ER_CREATESDK_ERROR)
        .value("ER_SDKINIT_ERROR", kvcm::ClientErrorCode::ER_SDKINIT_ERROR)
        .value("ER_SDKREAD_ERROR", kvcm::ClientErrorCode::ER_SDKREAD_ERROR)
        .value("ER_SDKWRITE_ERROR", kvcm::ClientErrorCode::ER_SDKWRITE_ERROR)
        .value("ER_SDKALLOC_ERROR", kvcm::ClientErrorCode::ER_SDKALLOC_ERROR)
        .value("ER_INVALID_ADDRESS", kvcm::ClientErrorCode::ER_INVALID_ADDRESS)
        .value("ER_INVALID_LOCAL_BUFFERS", kvcm::ClientErrorCode::ER_INVALID_LOCAL_BUFFERS)
        .value("ER_UNSUPPORTED_MEMORY_TYPE", kvcm::ClientErrorCode::ER_UNSUPPORTED_MEMORY_TYPE)
        .value("ER_UNCONSISTENT_MEMORY_TYPE", kvcm::ClientErrorCode::ER_UNCONSISTENT_MEMORY_TYPE)
        .value("ER_FILE_IO_ERROR", kvcm::ClientErrorCode::ER_FILE_IO_ERROR)
        .value("ER_CUDAMEMCPY_ERROR", kvcm::ClientErrorCode::ER_CUDAMEMCPY_ERROR)
        .value("ER_EXTRACT_SLICES_ERROR", kvcm::ClientErrorCode::ER_EXTRACT_SLICES_ERROR)
        .value("ER_CUDA_STREAM_CREATE_ERROR", kvcm::ClientErrorCode::ER_CUDA_STREAM_CREATE_ERROR)
        .value("ER_CUDA_STREAM_SYNCHRONIZE_ERROR", kvcm::ClientErrorCode::ER_CUDA_STREAM_SYNCHRONIZE_ERROR)
        .value("ER_CUDA_STREAM_DESTROY_ERROR", kvcm::ClientErrorCode::ER_CUDA_STREAM_DESTROY_ERROR)
        .value("ER_CUDA_HOST_REGISTER_ERROR", kvcm::ClientErrorCode::ER_CUDA_HOST_REGISTER_ERROR)
        .value("ER_TASK_CANCELLED", kvcm::ClientErrorCode::ER_TASK_CANCELLED)
        .value("ER_SDK_TIMEOUT_BUFFER_SAFE", kvcm::ClientErrorCode::ER_SDK_TIMEOUT_BUFFER_SAFE)
        .value("ER_SDK_ERROR_BUFFER_SAFE", kvcm::ClientErrorCode::ER_SDK_ERROR_BUFFER_SAFE)
        .finalize();

    py::native_enum<kvcm::MemoryType>(module, "MemoryType", "enum.Enum")
        .value("CPU", kvcm::MemoryType::CPU)
        .value("GPU", kvcm::MemoryType::GPU)
        .finalize();

    py::native_enum<kvcm::RoleType>(module, "RoleType", "enum.Enum")
        .value("UNKNOWN", kvcm::RoleType::UNKNOWN)
        .value("WORKER", kvcm::RoleType::WORKER)
        .value("SCHEDULER", kvcm::RoleType::SCHEDULER)
        .value("HYBRID", kvcm::RoleType::HYBRID)
        .finalize();

    // 绑定结构体
    py::class_<kvcm::Iov, py::smart_holder>(module, "Iov")
        .def(py::init<>())
        .def_readwrite("type", &kvcm::Iov::type)
        .def_property("base", &kvcm::Iov::base_as_uint64, &kvcm::Iov::set_base_as_uint64)
        .def_readwrite("size", &kvcm::Iov::size)
        .def_readwrite("ignore", &kvcm::Iov::ignore);

    py::class_<kvcm::BlockBuffer, py::smart_holder>(module, "BlockBuffer")
        .def(py::init<>())
        .def_readwrite("iovs", &kvcm::BlockBuffer::iovs);

    py::class_<PyRegistSpan, py::smart_holder>(module, "RegistSpan")
        .def(py::init<>())
        .def_property("base", &PyRegistSpan::base_as_uint64, &PyRegistSpan::set_base_as_uint64)
        .def_property("size", &PyRegistSpan::size, &PyRegistSpan::set_size)
        .def_readwrite("fd", &PyRegistSpan::fd)
        .def_readwrite("owner", &PyRegistSpan::owner);

    py::class_<PyInitParams, py::smart_holder>(module, "InitParams")
        .def(py::init<>())
        .def_readwrite("role_type", &PyInitParams::role_type)
        .def_readwrite("regist_span", &PyInitParams::regist_span)
        .def_readwrite("self_location_spec_name", &PyInitParams::self_location_spec_name)
        .def_readwrite("storage_configs", &PyInitParams::storage_configs);

    py::class_<kvcm::KvMetaClientConfig, py::smart_holder>(module, "KvMetaClientConfig")
        .def(py::init<>())
        .def_readwrite("addresses", &kvcm::KvMetaClientConfig::addresses)
        .def_readwrite("instance_id", &kvcm::KvMetaClientConfig::instance_id)
        .def_readwrite("call_timeout_ms", &kvcm::KvMetaClientConfig::call_timeout_ms);

    py::class_<PyKvMetaObjectClientConfig, py::smart_holder>(module, "KvMetaObjectClientConfig")
        .def(py::init<>())
        .def_readwrite("metadata", &PyKvMetaObjectClientConfig::metadata)
        .def_readwrite("instance_group", &PyKvMetaObjectClientConfig::instance_group)
        .def_readwrite("user_data", &PyKvMetaObjectClientConfig::user_data)
        .def_readwrite("transfer_client_config", &PyKvMetaObjectClientConfig::transfer_client_config)
        .def_readwrite("transfer_init_params", &PyKvMetaObjectClientConfig::transfer_init_params)
        .def_readwrite("max_object_bytes", &PyKvMetaObjectClientConfig::max_object_bytes)
        .def_readwrite("write_timeout_seconds", &PyKvMetaObjectClientConfig::write_timeout_seconds)
        .def_readwrite("gpu_memory_spans", &PyKvMetaObjectClientConfig::gpu_memory_spans)
        .def_readwrite("gpu_memory_owner", &PyKvMetaObjectClientConfig::gpu_memory_owner);

    py::class_<kvcm::ForwardContext, py::smart_holder>(module, "ForwardContext")
        .def(py::init<>())
        .def_readwrite("metas", &kvcm::ForwardContext::metas)
        .def_readwrite("sw_size", &kvcm::ForwardContext::sw_size);

    py::class_<kvcm::TransferTraceInfo, py::smart_holder>(module, "TransferTraceInfo")
        .def(py::init<>())
        .def_readwrite("need_print", &kvcm::TransferTraceInfo::need_print)
        .def_readwrite("block_ids", &kvcm::TransferTraceInfo::block_ids);

    // 由于pybind11会自动处理std::vector和std::map到Python list/dict的转换，
    // 我们不需要显式绑定这些标准容器类型，直接使用Python的list和dict即可
    // 保留这些类型定义以支持C++接口，但使用Python原生类型进行交互

    // 绑定TransferClient类
    py::class_<kvcm::TransferClient, py::smart_holder>(module, "TransferClient", py::dynamic_attr())
        .def_static(
            "Create",
            [](const std::string &client_config, const PyInitParams &py_init_params) -> py::object {
                auto init_params = py_init_params.ToCpp();
                auto captured_span = py_init_params.regist_span;
                py::object captured_owner = captured_span == nullptr ? py::none() : captured_span->owner;
                std::unique_ptr<kvcm::TransferClient> client;
                {
                    py::gil_scoped_release release;
                    if (captured_span != nullptr && captured_span->fd != -1) {
                        kvcm::SharedMemoryRegistration registration;
                        registration.base = captured_span->span.base;
                        registration.size = captured_span->span.size;
                        registration.fd = captured_span->fd;
                        client = kvcm::TransferClient::Create(client_config, init_params, registration);
                    } else {
                        client = kvcm::TransferClient::Create(client_config, init_params);
                    }
                }
                if (client == nullptr) {
                    return py::none();
                }
                auto py_client = py::cast(std::move(client));
                py_client.attr("_regist_span") = py::cast(captured_span);
                py_client.attr("_regist_span_owner") = captured_owner;
                return py_client;
            },
            py::arg("client_config"),
            py::arg("init_params"))
        .def("LoadKvCaches",
             &kvcm::TransferClient::LoadKvCaches,
             py::arg("uri_str_vec"),
             py::arg("block_buffers"),
             py::arg("trace_info") = nullptr,
             py::call_guard<py::gil_scoped_release>())
        .def("SaveKvCaches",
             &kvcm::TransferClient::SaveKvCaches,
             py::arg("uri_str_vec"),
             py::arg("block_buffers"),
             py::arg("trace_info") = nullptr,
             py::call_guard<py::gil_scoped_release>());

    py::class_<kvcm::ObjectMeta, std::shared_ptr<kvcm::ObjectMeta>>(module, "ObjectMeta")
        .def_property_readonly("size_bytes", &kvcm::ObjectMeta::SizeBytes)
        .def_property_readonly("userdata1", [](const kvcm::ObjectMeta &meta) { return meta.UserData().userdata1; })
        .def_property_readonly("userdata2", [](const kvcm::ObjectMeta &meta) { return meta.UserData().userdata2; });
    py::class_<kvcm::KvMetaObjectUserData>(module, "KvMetaObjectUserData")
        .def(py::init<>())
        .def_readwrite("userdata1", &kvcm::KvMetaObjectUserData::userdata1)
        .def_readwrite("userdata2", &kvcm::KvMetaObjectUserData::userdata2);
    py::class_<kvcm::KvMetaObjectClient, py::smart_holder>(module, "KvMetaObjectClient", py::dynamic_attr())
        .def_static(
            "Create",
            [](const std::string &trace_id, const PyKvMetaObjectClientConfig &py_config) -> py::tuple {
                auto config = py_config.ToCpp();
                auto captured_span = py_config.transfer_init_params.regist_span;
                py::object captured_owner = captured_span == nullptr ? py::none() : captured_span->owner;
                auto gpu_owner = py_config.gpu_memory_owner;
                kvcm::ClientMemoryRegistrations registrations;
                for (const auto &[base, size, device] : py_config.gpu_memory_spans) {
                    registrations.gpu.push_back({reinterpret_cast<void *>(base), size, device});
                }
                if (captured_span != nullptr && captured_span->fd != -1) {
                    registrations.host = {captured_span->span.base, captured_span->span.size, captured_span->fd};
                }
                std::pair<kvcm::ClientErrorCode, std::unique_ptr<kvcm::KvMetaObjectClient>> result;
                try {
                    py::gil_scoped_release release;
                    if (!registrations.gpu.empty()) {
                        result =
                            kvcm::KvMetaObjectClient::CreateWithMemoryRegistrations(trace_id, config, registrations);
                    } else if (captured_span != nullptr && captured_span->fd != -1) {
                        kvcm::SharedMemoryRegistration registration;
                        registration.base = captured_span->span.base;
                        registration.size = captured_span->span.size;
                        registration.fd = captured_span->fd;
                        result = kvcm::KvMetaObjectClient::Create(trace_id, config, registration);
                    } else {
                        result = kvcm::KvMetaObjectClient::Create(trace_id, config);
                    }
                } catch (...) {
                    QuarantineGpuOwners(registrations.gpu_release_state, gpu_owner, captured_owner, captured_span);
                    throw;
                }
                if (result.second == nullptr) {
                    QuarantineGpuOwners(registrations.gpu_release_state, gpu_owner, captured_owner, captured_span);
                    return py::make_tuple(result.first, py::none());
                }
                // Both host-only and GPU registrations need native ownership;
                // dynamic attributes alone do not survive cyclic GC teardown.
                auto owned_client = kvcm::MakePythonOwnedClient(std::move(result.second),
                                                                [owner = gpu_owner,
                                                                 host_owner = captured_owner,
                                                                 span = captured_span,
                                                                 state = registrations.gpu_release_state]() mutable {
                                                                    QuarantineGpuOwners(state, owner, host_owner, span);
                                                                    owner = py::object();
                                                                    host_owner = py::object();
                                                                    span.reset();
                                                                });
                py::object py_client = py::cast(std::move(owned_client));
                py_client.attr("_regist_span") = py::cast(captured_span);
                py_client.attr("_regist_span_owner") = captured_owner;
                py_client.attr("_gpu_memory_owner") = gpu_owner;
                return py::make_tuple(result.first, py_client);
            },
            py::arg("trace_id"),
            py::arg("config"))
        .def("native_object_api", &ExportObjectNativeApi)
        .def("native_object_get_api", &ExportObjectNativeGet)
        .def("get_object_meta",
             &kvcm::KvMetaObjectClient::GetObjectMeta,
             py::arg("key"),
             py::arg("timeout_ms"),
             py::kw_only(),
             py::arg("trace_id") = "",
             py::call_guard<py::gil_scoped_release>())
        .def(
            "get_object_meta_with_native_load",
            [](std::shared_ptr<kvcm::KvMetaObjectClient> client,
               const std::string &key,
               uint32_t timeout_ms,
               const std::string &trace_id) {
                std::pair<kvcm::ClientErrorCode, std::optional<kvcm::ObjectMeta>> result;
                const bool trace_get = TraceSlowNativeGetEnabled() || TraceNativeGetMidTailEnabled();
                SteadyClock::time_point started, returned;
                {
                    py::gil_scoped_release release;
                    if (trace_get) {
                        started = SteadyClock::now();
                    }
                    result = client->GetObjectMeta(key, timeout_ms, trace_id);
                    if (trace_get) {
                        returned = SteadyClock::now();
                    }
                }
                if (trace_get) {
                    TraceNativeGet(trace_id, started, returned, SteadyClock::now(), result.first);
                }
                if (!result.second) {
                    return py::make_tuple(result.first, py::object(py::none()), py::object(py::none()));
                }
                auto meta = std::make_shared<kvcm::ObjectMeta>(std::move(*result.second));
                auto capsule = ExportObjectNativeLoad(std::move(client), meta);
                return py::make_tuple(result.first, py::cast(std::move(meta)), py::object(std::move(capsule)));
            },
            py::arg("key"),
            py::arg("timeout_ms"),
            py::kw_only(),
            py::arg("trace_id") = "")
        .def(
            "load_from_meta",
            [](kvcm::KvMetaObjectClient &client,
               const kvcm::ObjectMeta &meta,
               const kvcm::BlockBuffer &buffer,
               const std::string &trace_id) {
                const auto result = client.LoadFromMeta(meta, buffer, trace_id);
                return std::make_pair(result.ec, result.data_transfer_may_be_inflight);
            },
            py::arg("meta"),
            py::arg("buffer"),
            py::kw_only(),
            py::arg("trace_id") = "",
            py::call_guard<py::gil_scoped_release>())
        .def("UpdateMetadataAddresses",
             &kvcm::KvMetaObjectClient::UpdateMetadataAddresses,
             py::arg("addresses"),
             py::call_guard<py::gil_scoped_release>())
        .def("LoadObjects",
             &kvcm::KvMetaObjectClient::LoadObjects,
             py::arg("trace_id"),
             py::arg("keys"),
             py::arg("expected_value_sizes"),
             py::arg("object_buffers"),
             py::call_guard<py::gil_scoped_release>())
        .def("SaveObjects",
             &kvcm::KvMetaObjectClient::SaveObjects,
             py::arg("trace_id"),
             py::arg("keys"),
             py::arg("value_sizes"),
             py::arg("object_buffers"),
             py::call_guard<py::gil_scoped_release>())
        .def(
            "SaveObjectsWithTransferState",
            [](kvcm::KvMetaObjectClient &client,
               const std::string &trace_id,
               const std::vector<std::string> &keys,
               const std::vector<std::uint64_t> &sizes,
               const kvcm::BlockBuffers &buffers) {
                const auto result = client.SaveObjectsWithTransferState(trace_id, keys, sizes, buffers);
                return std::make_pair(result.ec, result.data_transfer_may_be_inflight);
            },
            py::arg("trace_id"),
            py::arg("keys"),
            py::arg("value_sizes"),
            py::arg("object_buffers"),
            py::call_guard<py::gil_scoped_release>())
        .def(
            "SaveObjectsWithUserData",
            [](kvcm::KvMetaObjectClient &client,
               const std::string &trace_id,
               const std::vector<std::string> &keys,
               const std::vector<std::uint64_t> &sizes,
               const kvcm::BlockBuffers &buffers,
               const std::vector<kvcm::KvMetaObjectUserData> &user_data) {
                const auto result = client.SaveObjectsWithUserData(trace_id, keys, sizes, buffers, user_data);
                return std::make_pair(result.ec, result.data_transfer_may_be_inflight);
            },
            py::arg("trace_id"),
            py::arg("keys"),
            py::arg("value_sizes"),
            py::arg("object_buffers"),
            py::arg("user_data"),
            py::call_guard<py::gil_scoped_release>())
        .def(
            "LoadObjectsWithTransferState",
            [](kvcm::KvMetaObjectClient &client,
               const std::string &trace_id,
               const std::vector<std::string> &keys,
               const std::vector<std::uint64_t> &sizes,
               const kvcm::BlockBuffers &buffers) {
                const auto result = client.LoadObjectsWithTransferState(trace_id, keys, sizes, buffers);
                return std::make_pair(result.ec, result.data_transfer_may_be_inflight);
            },
            py::arg("trace_id"),
            py::arg("keys"),
            py::arg("expected_value_sizes"),
            py::arg("object_buffers"),
            py::call_guard<py::gil_scoped_release>())
        .def("Remove",
             &kvcm::KvMetaObjectClient::Remove,
             py::arg("trace_id"),
             py::arg("keys"),
             py::call_guard<py::gil_scoped_release>())
        .def("Close", [](kvcm::KvMetaObjectClient &client) {
            {
                py::gil_scoped_release release;
                client.Close();
            }
            // Close synchronously destroys the transfer client and attempts
            // deregistration. Only now is its cleanup result known. Propagate
            // failure so callers retain allocator pools as well as tensors.
            // The process-wide check is deliberately conservative: no client
            // may claim safe GPU cleanup after an unconfirmed deregistration.
            if (kvcm::GpuMemoryReleaseState::RegistrationBlocked().load(std::memory_order_acquire)) {
                throw std::runtime_error("GPU deregistration did not complete; retain registered buffers and "
                                         "allocation pools until process exit; restart required");
            }
        });

} // namespace kv_cache_manager
