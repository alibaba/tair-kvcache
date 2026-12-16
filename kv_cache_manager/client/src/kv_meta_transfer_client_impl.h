#pragma once

#include <memory>

#include "kv_cache_manager/client/include/kv_meta_transfer_client.h"
#include "src/master/data_storage/data_storage_uri.h"
namespace kv_cache_manager {

class ClientConfig;
class RangeTransfer;
class SdkWrapper;

ClientErrorCode ValidateKvMetaBuffer(const BlockBuffer &buffer, std::uint64_t size, MemoryType type);

// Performs the KVMeta-only static checks that do not depend on the storage
// configs returned by RegisterInstance.  KvMetaObjectClient uses this before
// the registration RPC so a malformed data-plane config cannot leave behind a
// remotely registered instance.
ClientErrorCode ValidateKvMetaTransferClientConfig(const std::string &client_config,
                                                   const InitParams &init_params,
                                                   const std::string *expected_instance_group = nullptr,
                                                   const std::string *expected_instance_id = nullptr);

ClientErrorCode ValidateKvMetaMemoryRegistrations(const InitParams &init_params,
                                                  const KvMetaMemoryRegistrations *registrations);

class KvMetaTransferClientImpl final : public KvMetaTransferClient {
public:
    KvMetaTransferClientImpl() = default;
    KvMetaTransferClientImpl(std::shared_ptr<RangeTransfer> worker, std::uint64_t limit);
    ~KvMetaTransferClientImpl() override;

    bool SupportsTransferRanges() const override;
    ClientErrorCode LoadObjects(const UriStrVec &uri_str_vec,
                                const std::vector<std::uint64_t> &value_sizes,
                                const BlockBuffers &object_buffers) override;
    std::pair<ClientErrorCode, UriStrVec> SaveObjects(const UriStrVec &uri_str_vec,
                                                      const std::vector<std::uint64_t> &value_sizes,
                                                      const BlockBuffers &object_buffers) override;

    std::pair<ClientErrorCode, UriStrVec> SaveWithDrain(
        const UriStrVec &, const std::vector<std::uint64_t> &, const BlockBuffers &, WriteDrainProbe &) override;

private:
    friend class KvMetaTransferClient;

    ClientErrorCode Init(const std::string &client_config,
                         const InitParams &init_params,
                         std::uint64_t max_object_bytes,
                         const KvMetaMemoryRegistrations *memory_registrations);
    ClientErrorCode ParseAndValidateObjects(const UriStrVec &uri_str_vec,
                                            const std::vector<std::uint64_t> &value_sizes,
                                            const BlockBuffers &object_buffers,
                                            std::vector<DataStorageUri> &locations) const;

    ClientErrorCode Transfer(TransferDirection, const UriStrVec &, const std::vector<DataStorageUri> &,
                             const BlockBuffers &, WriteDrainProbe *late_drain = nullptr);

    std::shared_ptr<RangeTransfer> shared_worker_;
    std::unique_ptr<ClientConfig> client_config_;
    std::unique_ptr<SdkWrapper> sdk_wrapper_;
    std::uint64_t max_object_bytes_{0};
    // Immutable after Init; KvMetaObjectClient's operation guard keeps the
    // wrapper alive until all admitted calls (and metadata commits) finish.
};

} // namespace kv_cache_manager
