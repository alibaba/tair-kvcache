#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "common.h"

namespace kv_cache_manager {

// Dedicated data plane for exact-size KVMeta objects. Unlike TransferClient,
// it validates each URI and buffer against the request's value_sizes and does
// not require every value size to be registered as a fixed location spec. Its
// client config instead carries the sole schema marker {"value": 1}; actual
// object sizes are supplied separately to LoadObjects/SaveObjects.
class KvMetaTransferClient {
public:
    virtual ~KvMetaTransferClient() = default;

    static std::unique_ptr<KvMetaTransferClient>
    Create(const std::string &client_config, const InitParams &init_params, std::uint64_t max_object_bytes);
    static std::unique_ptr<KvMetaTransferClient> Create(const std::string &client_config,
                                                        const InitParams &init_params,
                                                        std::uint64_t max_object_bytes,
                                                        const SharedMemoryRegistration &shared_memory_registration);

    static std::unique_ptr<KvMetaTransferClient>
    CreateWithMemoryRegistrations(const std::string &client_config,
                                  const InitParams &init_params,
                                  std::uint64_t max_object_bytes,
                                  const KvMetaMemoryRegistrations &registrations);

    virtual ClientErrorCode LoadObjects(const UriStrVec &uri_str_vec,
                                        const std::vector<std::uint64_t> &value_sizes,
                                        const BlockBuffers &object_buffers) = 0;
    // ER_INVALID_PARAMS, ER_INVALID_LOCAL_BUFFERS and
    // ER_INVALID_SDKWRAPPER_CONFIG are pre-I/O rejections. Other failures may
    // leave writes in flight and must not authorize allocation reclamation.
    virtual std::pair<ClientErrorCode, UriStrVec> SaveObjects(const UriStrVec &uri_str_vec,
                                                              const std::vector<std::uint64_t> &value_sizes,
                                                              const BlockBuffers &object_buffers) = 0;

    virtual std::pair<ClientErrorCode, UriStrVec> SaveWithDrain(
        const UriStrVec &uris, const std::vector<std::uint64_t> &sizes,
        const BlockBuffers &buffers, WriteDrainProbe &late_drain) {
        late_drain = {};
        return SaveObjects(uris, sizes, buffers);
    }

    // Explicit opt-in. Never infer pre-I/O rejection from a backend error.
    virtual bool SupportsTransferRanges() const { return false; }

protected:
    KvMetaTransferClient() = default;
};

} // namespace kv_cache_manager
