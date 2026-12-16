#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "common.h"
#include "kv_meta_client.h"

namespace kv_cache_manager {

// Increment when the Python-visible object API changes incompatibly.  The
// packaged Python wrapper checks this value before constructing native state so
// a stale extension cannot silently reinterpret exact-size object requests.
inline constexpr std::uint32_t kKvMetaObjectClientApiVersion = 3;

// Returns the capability version compiled into kv_cache_manager_client.so.
// Consumers should compare this with kKvMetaObjectClientApiVersion before
// constructing native state, so a newer header cannot be paired silently with
// an incompatible shared library.
std::uint32_t GetKvMetaObjectClientApiVersion() noexcept;

// An independently versioned extension; binding against an older library must
// fail at load time rather than claiming that unknown DMA is safe to reuse.
std::uint32_t GetKvMetaObjectTransferStateVersion() noexcept;

// Separate capability symbol prevents a new binding from calling an older
// shared library's object-client vtable when address updates are unavailable.
std::uint32_t GetKvMetaObjectAddressUpdateVersion() noexcept;
std::uint32_t GetKvMetaObjectMetadataVersion() noexcept;

class RangeTransfer;

class ObjectMeta {
public:
    [[nodiscard]] std::uint64_t SizeBytes() const noexcept { return location_.value_size; }
    [[nodiscard]] const KvMetaObjectUserData &UserData() const noexcept { return location_.user_data; }

private:
    friend class KvMetaObjectClientImpl;
    struct Owner {};
    ObjectMeta(std::weak_ptr<const Owner> owner, KvMetaValueLocation location)
        : owner_(std::move(owner)), location_(std::move(location)) {}

    std::weak_ptr<const Owner> owner_;
    KvMetaValueLocation location_;
};

struct KvMetaObjectResult {
    ClientErrorCode ec;
    bool data_transfer_may_be_inflight{true};
};

// Configuration for the isolated exact-key object path. The regular
// ManagerClient/TransferClient path does not read or enable this policy.
struct KvMetaObjectClientConfig {
    KvMetaClientConfig metadata;
    std::string instance_group;
    std::string user_data;
    std::string transfer_client_config;
    // storage_configs is replaced with the authoritative value returned by
    // RegisterInstance. The transfer config must use block_size=1, the sole
    // location spec marker {"value": 1}, and the same instance/group identity.
    InitParams transfer_init_params;
    std::uint64_t max_object_bytes{1024ULL * 1024ULL * 1024ULL};
    // Server-side lease for one PutStart/data-write/PutFinish transaction.
    std::int32_t write_timeout_seconds{30};
};

// Composes the KVMeta metadata transaction with its dedicated variable-size
// data plane. Each key is one opaque value and every buffer must cover the
// complete value; ignored or zero-length IOVs are rejected before StartWrite.
// GPU callers must make producer work visible before SaveObjects; this API
// accepts raw pointers and does not inherit framework-specific stream order.
// Calls on one object client may run concurrently. Close rejects new calls and
// safely waits for already-admitted synchronous operations.
class KvMetaObjectClient {
public:
    virtual ~KvMetaObjectClient() = default;

    static std::pair<ClientErrorCode, std::unique_ptr<KvMetaObjectClient>>
    Create(const std::string &trace_id, const KvMetaObjectClientConfig &config);
    static std::pair<ClientErrorCode, std::unique_ptr<KvMetaObjectClient>>
    Create(const std::string &trace_id,
           const KvMetaObjectClientConfig &config,
           const SharedMemoryRegistration &shared_memory_registration);

    // A composite client may reuse an existing worker. The resolver checks the
    // authoritative storage configuration returned by RegisterInstance. Returning
    // null rejects incompatible storage without opening a second worker.
    using ResolveTransfer = std::function<std::shared_ptr<RangeTransfer>(const std::string &)>;
    static std::pair<ClientErrorCode, std::unique_ptr<KvMetaObjectClient>>
    CreateWithSharedTransfer(const std::string &trace_id, const KvMetaObjectClientConfig &config,
                             const ResolveTransfer &resolve);

    // Committed keys of the same size are treated as cache hits and are not
    // overwritten. An active writer returns ER_SERVICE_WRITE_IN_PROGRESS
    // instead of being reported as a hit.
    // Missing keys use one all-or-nothing-failure write session; callers must
    // not assume that all keys become visible simultaneously.
    virtual ClientErrorCode SaveObjects(const std::string &trace_id,
                                        const std::vector<std::string> &keys,
                                        const std::vector<std::uint64_t> &value_sizes,
                                        const BlockBuffers &object_buffers) = 0;

    // Register immutable GPU arenas before PACE initialization. Retain every
    // allocation through Close and, if registrations.gpu_release_state is
    // unsafe afterward, until process exit. Registration alone does not prove
    // that the selected transport performed GPUDirect RDMA.
    static std::pair<ClientErrorCode, std::unique_ptr<KvMetaObjectClient>>
    CreateWithMemoryRegistrations(const std::string &trace_id,
                                  const KvMetaObjectClientConfig &config,
                                  const KvMetaMemoryRegistrations &registrations);

    // All keys must exist and match expected_value_sizes before any data I/O.
    virtual ClientErrorCode LoadObjects(const std::string &trace_id,
                                        const std::vector<std::string> &keys,
                                        const std::vector<std::uint64_t> &expected_value_sizes,
                                        const BlockBuffers &object_buffers) = 0;

    virtual ClientErrorCode Remove(const std::string &trace_id, const std::vector<std::string> &keys) = 0;

    // Drains admitted operations. A transport past its completion deadline
    // keeps the SDK and registrations alive during retirement. Retain buffers
    // flagged as in flight and consult the registration release state before
    // freeing registered memory. Close is idempotent.
    virtual void Close() noexcept = 0;

    // False proves that this call no longer uses the caller's buffers. It does
    // not prove that a remote allocation can be reused after a failed write;
    // buffer-safe failures may still leave remote I/O outstanding. Append these
    // slots to retain the existing interface layout.
    virtual KvMetaObjectResult SaveObjectsWithTransferState(const std::string &trace_id,
                                                            const std::vector<std::string> &keys,
                                                            const std::vector<std::uint64_t> &value_sizes,
                                                            const BlockBuffers &object_buffers) {
        const auto ec = SaveObjects(trace_id, keys, value_sizes, object_buffers);
        return {ec, ec != ER_OK};
    }
    virtual KvMetaObjectResult LoadObjectsWithTransferState(const std::string &trace_id,
                                                            const std::vector<std::string> &keys,
                                                            const std::vector<std::uint64_t> &expected_value_sizes,
                                                            const BlockBuffers &object_buffers) {
        const auto ec = LoadObjects(trace_id, keys, expected_value_sizes, object_buffers);
        return {ec, ec != ER_OK};
    }

    // Changes only metadata channels, retaining transfer workers and memory
    // registrations. Close rejects new updates and drains admitted ones.
    virtual ClientErrorCode UpdateMetadataAddresses(const std::vector<std::string> &) { return ER_SERVICE_UNSUPPORTED; }

    // Metadata only. ER_OK with no ObjectMeta means miss. The returned size
    // does not pin the object's location for a subsequent read.
    virtual std::pair<ClientErrorCode, std::optional<ObjectMeta>>
    GetObjectMeta(const std::string &, std::uint32_t, const std::string & = "") {
        return {ER_SERVICE_UNSUPPORTED, std::nullopt};
    }

    // Reuse a location from this client for the current read. A stale location
    // can fail; callers must still validate their object payload as usual.
    virtual KvMetaObjectResult LoadFromMeta(const ObjectMeta &, const BlockBuffer &, const std::string & = "") {
        return {ER_SERVICE_UNSUPPORTED, false};
    }

    virtual KvMetaObjectResult SaveObjectsWithUserData(const std::string &trace_id,
                                                        const std::vector<std::string> &keys,
                                                        const std::vector<std::uint64_t> &sizes,
                                                        const BlockBuffers &buffers,
                                                        const std::vector<KvMetaObjectUserData> &user_data) {
        if (!user_data.empty()) {
            return {ER_SERVICE_UNSUPPORTED, false};
        }
        return SaveObjectsWithTransferState(trace_id, keys, sizes, buffers);
    }

protected:
    KvMetaObjectClient() = default;
};

} // namespace kv_cache_manager
