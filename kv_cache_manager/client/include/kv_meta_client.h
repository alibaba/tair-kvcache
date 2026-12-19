#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "common.h"
#include "src/master/common/kv_meta_constants.h"

namespace kv_cache_manager {

// These values intentionally mirror kv_meta_service.proto while keeping the
// public client API independent from generated protobuf headers.
enum class KvMetaStorageType : std::int32_t {
    UNSPECIFIED = 0,
    TAIR_MEMPOOL = 3,
    TAIR_MEMPOOL_SSD = 9,
};

struct KvMetaValueLocation {
    KvMetaStorageType type{KvMetaStorageType::UNSPECIFIED};
    // Exact logical byte count requested for this value. A dedicated dynamic
    // object I/O adapter must use this length; the existing fixed-block
    // TransferClient is not compatible. Values in one batch may differ.
    std::uint64_t value_size{0};
    Location location_specs;
    KvMetaObjectUserData user_data{};
};

struct KvMetaGetResult {
    // Both vectors are request-aligned. A miss has hit_mask[i] == false and a
    // default-constructed locations[i].
    std::vector<bool> hit_mask;
    std::vector<KvMetaValueLocation> locations;
};

struct KvMetaStartWriteResult {
    std::string write_session_id;
    // Request-aligned. true means a committed object of the same size already
    // exists and therefore has no entry in locations. An active writer makes
    // the complete StartWrite call fail with ER_SERVICE_WRITE_IN_PROGRESS.
    std::vector<bool> key_mask;
    // Contains only key_mask=false entries, in request-relative order.
    std::vector<KvMetaValueLocation> locations;
};

struct KvMetaInstanceInfo {
    std::string quota_group_name;
    std::string instance_group_name;
    std::string instance_id;
};

struct KvMetaClientConfig {
    // Addresses point to the primary KVCM gRPC endpoint shared with the
    // fixed-block MetaService. Calls try the preferred endpoint first.
    // Reads and idempotent registration fail over on transport errors; all
    // calls fail over when a server explicitly responds not-leader or
    // not-ready. Data mutations never retry an ambiguous transport result.
    std::vector<std::string> addresses;
    std::string instance_id;
    std::uint32_t call_timeout_ms{3000};
};

class KvMetaClient {
public:
    virtual ~KvMetaClient() = default;

    // Creation validates configuration and creates lazy gRPC channels. It
    // does not require the server to be reachable at construction time.
    static std::unique_ptr<KvMetaClient> Create(const KvMetaClientConfig &config);

    virtual std::pair<ClientErrorCode, std::string>
    RegisterInstance(const std::string &trace_id, const std::string &instance_group, const std::string &user_data) = 0;

    virtual std::pair<ClientErrorCode, KvMetaInstanceInfo> GetInstanceInfo(const std::string &trace_id) = 0;

    virtual std::pair<ClientErrorCode, KvMetaGetResult> Get(const std::string &trace_id,
                                                            const std::vector<std::string> &keys) = 0;

    // ER_INVALID_GRPCSTATUS means the server may already have reserved a
    // session. Expiry removes its metadata but retains its allocation because
    // the server cannot prove that data-plane writes have stopped.
    virtual std::pair<ClientErrorCode, KvMetaStartWriteResult> StartWrite(const std::string &trace_id,
                                                                          const std::vector<std::string> &keys,
                                                                          const std::vector<std::uint64_t> &value_sizes,
                                                                          std::int32_t write_timeout_seconds) = 0;

    // success_keys is aligned with StartWriteResult.locations, not with the
    // original request. A single false value aborts the complete session.
    // All data-plane writes must have stopped before calling, including after
    // an I/O timeout: FinishWrite may release the session's allocations.
    // After a transport error, callers may use Get to resolve the cache state.
    virtual ClientErrorCode FinishWrite(const std::string &trace_id,
                                        const std::string &write_session_id,
                                        const std::vector<bool> &success_keys) = 0;

    // Remove does not retry transport failures automatically.
    virtual ClientErrorCode Remove(const std::string &trace_id, const std::vector<std::string> &keys) = 0;

    // Atomically replaces metadata endpoints for subsequent calls. In-flight
    // calls retain their original endpoint set and mutation retry policy.
    // Invalid/empty input leaves the previous working configuration intact.
    virtual ClientErrorCode UpdateAddresses(const std::vector<std::string> &) { return ER_SERVICE_UNSUPPORTED; }

    // Uses one monotonic deadline across all endpoints.
    virtual std::pair<ClientErrorCode, KvMetaGetResult>
    GetWithDeadline(const std::string &, const std::vector<std::string> &, std::chrono::steady_clock::time_point) {
        return {ER_SERVICE_UNSUPPORTED, {}};
    }

    virtual std::pair<ClientErrorCode, KvMetaStartWriteResult>
    StartWriteWithUserData(const std::string &trace_id,
                           const std::vector<std::string> &keys,
                           const std::vector<std::uint64_t> &value_sizes,
                           std::int32_t timeout,
                           const std::vector<KvMetaObjectUserData> &user_data) {
        if (!user_data.empty()) {
            return {ER_SERVICE_UNSUPPORTED, {}};
        }
        return StartWrite(trace_id, keys, value_sizes, timeout);
    }

    // Fail closed if a metadata implementation cannot bound an in-flight rollback.
    virtual ClientErrorCode FinishWriteWithDeadline(const std::string &, const std::string &,
                                                   const std::vector<bool> &, std::chrono::steady_clock::time_point) {
        return ER_SERVICE_UNSUPPORTED;
    }
};

} // namespace kv_cache_manager
