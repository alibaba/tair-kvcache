#pragma once

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "common.h"

namespace kv_cache_manager {

// A shared runtime exposes only resolved I/O. Borrowers cannot retain the
// underlying SDK client past its retirement or bypass its admission gate.
class RangeTransfer {
public:
    virtual ~RangeTransfer() = default;
    virtual ClientErrorCode TransferRanges(TransferDirection, const UriStrVec &, const BlockBuffers &,
                                           const std::vector<uint64_t> &, int64_t deadline_ms, WriteDrainProbe *late_drain = nullptr) = 0;
    virtual bool SupportsTransferRanges() const { return false; }
};

class TransferClient {
public:
    virtual ~TransferClient() = default;
    static std::unique_ptr<TransferClient> Create(const std::string &client_config, const InitParams &init_params);
    static std::unique_ptr<TransferClient>
    Create(const std::string &client_config,
           const InitParams &init_params,
           const SharedMemoryRegistration &shared_memory_registration);
    // Callers that use braced initialization must name the registration type
    // explicitly. Bare `{}` or `{base, size, fd}` arguments are ambiguous with
    // the SharedMemoryRegistration overload above.
    static std::unique_ptr<TransferClient>
    Create(const std::string &client_config,
           const InitParams &init_params,
           const ClientMemoryRegistrations &memory_registrations);
    // Every host segment is registered, in the given order; empty registers none.
    // A separate overload (not a new field in ClientMemoryRegistrations) keeps the
    // published struct layout unchanged for binaries built against older headers.
    static std::unique_ptr<TransferClient>
    Create(const std::string &client_config,
           const InitParams &init_params,
           const std::vector<SharedMemoryRegistration> &host_registrations,
           const std::vector<GpuMemorySpan> &gpu_registrations = {});

    virtual ClientErrorCode LoadKvCaches(const UriStrVec &uri_str_vec,
                                         const BlockBuffers &block_buffers,
                                         std::shared_ptr<TransferTraceInfo> trace_info = nullptr) = 0;
    virtual std::pair<ClientErrorCode, UriStrVec>
    SaveKvCaches(const UriStrVec &uri_str_vec,
                 const BlockBuffers &block_buffers,
                 std::shared_ptr<TransferTraceInfo> trace_info = nullptr) = 0;

    // Absolute steady_clock milliseconds, in this process; <=0 uses the configured
    // SDK budget. Wrapping clients override these methods to forward the deadline.
    virtual ClientErrorCode LoadKvCachesWithDeadline(const UriStrVec &uri_str_vec,
                                                     const BlockBuffers &block_buffers,
                                                     int64_t /*deadline_ms*/,
                                                     std::shared_ptr<TransferTraceInfo> trace_info = nullptr) {
        return LoadKvCaches(uri_str_vec, block_buffers, std::move(trace_info));
    }
    virtual std::pair<ClientErrorCode, UriStrVec>
    SaveKvCachesWithDeadline(const UriStrVec &uri_str_vec,
                             const BlockBuffers &block_buffers,
                             int64_t /*deadline_ms*/,
                             std::shared_ptr<TransferTraceInfo> trace_info = nullptr) {
        return SaveKvCaches(uri_str_vec, block_buffers, std::move(trace_info));
    }

protected:
    TransferClient() = default;
    virtual ClientErrorCode Init(const std::string &client_config, const InitParams &init_params) = 0;

public:
    virtual bool QueryReadBufferSafety(const std::string & /*read_execution_id*/, int64_t /*deadline_ms*/) {
        return false;
    }
    // The caller has finished tracking this READ's late safety result.
    virtual void DiscardReadRecovery(const std::string & /*read_execution_id*/) {}
    // One offset per allocated URI. Gather buffers in caller order; never allocate
    // or return a replacement URI. Deadline uses absolute steady-clock milliseconds.
    virtual ClientErrorCode TransferRanges(TransferDirection, const UriStrVec &, const BlockBuffers &,
                                           const std::vector<uint64_t> &, int64_t, WriteDrainProbe *late_drain = nullptr) {
        return ER_SERVICE_UNSUPPORTED;
    }
    virtual bool SupportsTransferRanges() const { return false; }
};
} // namespace kv_cache_manager
