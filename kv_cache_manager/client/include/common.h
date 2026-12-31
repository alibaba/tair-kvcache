#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace kv_cache_manager {

enum [[nodiscard]] ClientErrorCode : int32_t{
    // client & sdkwrapper
    ER_OK = 0,
    ER_INVALID_STUB = 1,
    ER_INVALID_GRPCSTATUS = 2,
    ER_INVALID_PARAMS = 3,
    ER_INVALID_ROLETYPE = 4,
    ER_INVALID_CLIENT_CONFIG = 5,
    ER_INVALID_STORAGE_CONFIG = 6,
    ER_INVALID_SDKWRAPPER_CONFIG = 7,
    ER_INVALID_SDKBACKEND_CONFIG = 8,

    ER_CONNECT_FAIL = 9,
    ER_THREADPOOL_ERROR = 10,
    ER_SKIPINIT = 11,

    ER_METACLIENT_INIT_ERROR = 12,
    ER_TRANSFERCLIENT_INIT_ERROR = 13,
    ER_MANAGERCLIENT_INIT_ERROR = 14,
    ER_CLIENT_NOT_EXISTS = 15,
    ER_INIT_CHECK_BUFFER_ERROR = 16,

    // service status code
    ER_SERVICE_NO_STATUS = 50,
    ER_SERVICE_INTERNAL_ERROR = 51,
    ER_SERVICE_UNSUPPORTED = 52,
    ER_SERVICE_INVALID_ARGUMENT = 53,
    ER_SERVICE_DUPLICATE_ENTITY = 54,
    ER_SERVICE_INSTANCE_NOT_EXIST = 55,
    ER_SERVICE_NOT_LEADER = 56,
    ER_SERVICE_BUSY = 57,
    ER_SERVICE_NOT_READY = 65,
    ER_SERVICE_REACH_MAX_ENTITY_CAPACITY = 58,
    ER_SERVICE_RESOURCE_EXHAUSTED = 59,
    ER_SERVICE_NOT_FOUND = 60,
    ER_SERVICE_WRITE_IN_PROGRESS = 61,
    ER_SERVICE_SESSION_NOT_FOUND = 62,
    ER_SERVICE_SIZE_MISMATCH = 63,
    ER_SERVICE_IO_ERROR = 64,

    // sdk
    ER_SDK_TIMEOUT = 100,
    ER_GETSDK_ERROR = 101,
    ER_CREATESDK_ERROR = 102,

    ER_SDKINIT_ERROR = 103,
    ER_SDKREAD_ERROR = 104,
    ER_SDKWRITE_ERROR = 105,
    ER_SDKALLOC_ERROR = 106,

    ER_INVALID_ADDRESS = 107,
    ER_INVALID_LOCAL_BUFFERS = 108,
    ER_UNSUPPORTED_MEMORY_TYPE = 109,
    ER_UNCONSISTENT_MEMORY_TYPE = 110,
    ER_FILE_IO_ERROR = 111,
    ER_CUDAMEMCPY_ERROR = 112,
    ER_EXTRACT_SLICES_ERROR = 113,
    ER_CUDA_STREAM_CREATE_ERROR = 114,
    ER_CUDA_STREAM_SYNCHRONIZE_ERROR = 115,
    ER_CUDA_STREAM_DESTROY_ERROR = 116,
    ER_CUDA_HOST_REGISTER_ERROR = 117,
    // Internal parallel task was stopped before it started backend I/O.
    // SdkWrapper consumes this state; client APIs must never return it.
    ER_TASK_CANCELLED = 118,
    // Failed transfer, caller may reuse the buffer. For transparent TairMempool
    // host PUT, late reads are possible: keep the fixed pool mapped and registered.
    ER_SDK_TIMEOUT_BUFFER_SAFE = 119,
    ER_SDK_ERROR_BUFFER_SAFE = 120,
    // Range write failed before submission or after all local and remote
    // accesses stopped. Only this stronger proof permits allocation rollback.
    ER_SDK_WRITE_DRAINED = 121,
    ER_SDK_WRITE_TIMEOUT_DRAINED = 122,
};

enum class QueryType : int {
    QT_UNSPECIFIED = 0,
    QT_BATCH_GET = 1,
    QT_PREFIX_MATCH = 2,
    QT_REVERSE_ROLL_SW_MATCH = 3,
    QT_PREFIX_MATCH_WITH_MAMBA = 4,
    QT_PREFIX_MATCH_WITH_SWA = 5,
    QT_PREFIX_MATCH_WITH_MAMBA_CROSS_NODE_TP = 6,
};

struct LocationSpecUnit {
    bool operator==(const LocationSpecUnit &other) const { return spec_name == other.spec_name && uri == other.uri; }
    std::string spec_name;
    std::string uri;
};
using Location = std::vector<LocationSpecUnit>; // one block key may have multiple location_specs
using Locations = std::vector<Location>;
using UriStrVec = std::vector<std::string>;

// Values match MetaService's wire enums. Keep storage identity when querying
// by backend; an event-report URI is not a TransferClient payload address.
enum class StorageType : int32_t {
    ST_UNSPECIFIED = 0,
    ST_3FS = 1,
    ST_MOONCAKE = 2,
    ST_TAIRMEMPOOL = 3,
    ST_NFS = 4,
    ST_VCNS_3FS = 5,
    ST_DUMMY = 6,
    ST_EVENT_REPORT_L1P5 = 7,
    ST_EVENT_REPORT_L2 = 8,
    ST_TAIRMEMPOOL_SSD = 9,
};

enum class BackendSelectStrategy : int32_t {
    LSS_UNSPECIFIED = 0,
    LSS_V6D_PREFIX = 1,
    LSS_V6D_COVERAGE = 2,
    LSS_WEIGHTED_RANDOM = 3,
};

struct StorageReplicaRequirement {
    StorageType storage_type{StorageType::ST_UNSPECIFIED};
    int32_t min_location_count{0};
    std::vector<StorageType> excluded_storage_types{};
};

struct BackendLocation {
    StorageType type{StorageType::ST_UNSPECIFIED};
    int32_t spec_size{0};
    Location location_specs;
};
// Positional by input key, including masked keys and misses.
using BackendLocations = std::vector<std::vector<BackendLocation>>;

struct HostCacheMatch {
    std::string host_ip_port;
    int64_t local{0};
    int64_t global{0};
};
using HostCacheState = std::vector<HostCacheMatch>;
struct Metas {
    Locations locations;
    std::vector<std::string> metas;
};

using BlockMaskVector = std::vector<bool>;
using BlockMaskOffset = size_t;
using BlockMask = std::variant<BlockMaskVector, BlockMaskOffset>;
struct WriteLocation {
    std::string write_session_id;
    BlockMask block_mask;
    Locations locations;
};

struct ClusterInfo {
    std::string self_node_id;
    std::string leader_node_id;
    struct NodeEndpoint {
        std::string node_id;
        std::string host;
        int32_t meta_rpc_port{0};
        int32_t meta_http_port{0};
        std::string custom_info;
    };
    NodeEndpoint leader_endpoint;
};

enum class MemoryType : uint8_t {
    CPU = 0,
    GPU = 1,
};

enum class TransferDirection { Read, Write };

// Optional failure-only proof. True means no further remote writes are
// possible. The probe must be nonblocking and must not borrow caller memory.
using WriteDrainProbe = std::function<bool()>;

// 一块连续的内存，存放一层的 K 或 V 数据
struct Iov {
    MemoryType type{MemoryType::GPU};
    void *base{nullptr};
    size_t size{0};
    bool ignore{false};

    void set_base_as_uint64(uint64_t base_ptr) { base = reinterpret_cast<void *>(base_ptr); }
    [[nodiscard]] uint64_t base_as_uint64() const { return reinterpret_cast<uint64_t>(base); }
};

/*
 * 一个block buffer内部存放一个block的数据，包含layer_num*(k_len + v_len)个Iov
 * 按层存放，后续要考虑支持按层读取
 */
struct BlockBuffer {
    std::vector<Iov> iovs;
};

using BlockBuffers = std::vector<BlockBuffer>;

enum class RoleType : uint8_t {
    UNKNOWN = 0b00000000,
    WORKER = 0b00000001,
    SCHEDULER = 0b00000010,
    HYBRID = 0b00000011,
};

inline bool operator&(RoleType lhs, RoleType rhs) { return static_cast<uint8_t>(lhs) & static_cast<uint8_t>(rhs); }

inline RoleType RoleTypeFromString(const std::string &role_type_str) {
    if (role_type_str == "worker") {
        return RoleType::WORKER;
    } else if (role_type_str == "scheduler") {
        return RoleType::SCHEDULER;
    } else if (role_type_str == "hybrid") {
        return RoleType::HYBRID;
    } else {
        return RoleType::UNKNOWN;
    }
}

inline std::string RoleTypeToString(RoleType role_type) {
    switch (role_type) {
    case RoleType::WORKER:
        return "worker";
    case RoleType::SCHEDULER:
        return "scheduler";
    case RoleType::HYBRID:
        return "hybrid";
    default:
        return "unknown";
    }
}

struct RegistSpan {
    void *base{nullptr};
    size_t size{0};
    void set_base_as_uint64(uint64_t base_ptr) { base = reinterpret_cast<void *>(base_ptr); }
    [[nodiscard]] uint64_t base_as_uint64() const { return reinterpret_cast<uint64_t>(base); }
};

// Keep shared-memory metadata separate from RegistSpan so existing callers
// retain the original ABI.
struct SharedMemoryRegistration {
    void *base{nullptr};
    size_t size{0};
    int fd{-1};
};

struct GpuMemorySpan {
    // Non-owning CUDA device address. The caller must keep the allocation alive
    // until the TransferClient using this registration is destroyed.
    void *base{nullptr};
    size_t size{0};
    // CUDA device that owns base. The wrapper forwards this value without
    // validating the address-to-device mapping.
    int device_id{-1};
};

// Failed deregistration is not proof that remote DMA stopped. Callers must
// retain allocations if release_safe is false, even after client destruction.
// No new GPU registrations are admitted after a failure: quarantine is bounded
// by registrations already admitted, and recovery requires a process restart.
struct GpuMemoryReleaseState {
    std::atomic<bool> release_safe{true};
    static std::atomic<bool> &RegistrationBlocked() {
        static std::atomic<bool> blocked{false};
        return blocked;
    }
    void MarkUnsafe() noexcept {
        release_safe.store(false, std::memory_order_release);
        RegistrationBlocked().store(true, std::memory_order_release);
    }
};

struct ClientMemoryRegistrations {
    // Single host segment, kept so callers compiled against older headers keep
    // working: this struct is part of the published include/ ABI. Multiple host
    // segments go through TransferClient::Create's
    // std::vector<SharedMemoryRegistration> overload.
    // A default-constructed host registration means no host memory is registered.
    SharedMemoryRegistration host;
    std::vector<GpuMemorySpan> gpu;
};

struct KvMetaMemoryRegistrations : ClientMemoryRegistrations {
    std::shared_ptr<GpuMemoryReleaseState> gpu_release_state{std::make_shared<GpuMemoryReleaseState>()};
};

struct InitParams {
    RoleType role_type{RoleType::UNKNOWN};
    RegistSpan *regist_span{nullptr};    // used by worker
    std::string self_location_spec_name; // used by worker
    std::string storage_configs;         // used by worker
};

struct ForwardContext {
    std::map<std::string, std::string> metas;
    int32_t sw_size{-1};
};

struct TransferTraceInfo {
    bool need_print = false;
    std::vector<std::string> block_ids; // block_ids.size() must be equal to block_buffer.size()
    std::string read_execution_id; // Unique to one LoadKvCaches invocation on this client.
    // Set by the caller before discarding recovery for a released READ.
    std::shared_ptr<const std::atomic<bool>> read_recovery_cancelled;
};

} // namespace kv_cache_manager
