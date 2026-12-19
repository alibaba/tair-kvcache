#pragma once

#if defined(USING_CUDA)
#include <cuda_runtime.h>
#elif defined(USING_MUSA)
#include <musa_runtime.h>
#endif
#include "kv_cache_manager/client/src/internal/sdk/sdk_interface.h"

namespace kv_cache_manager {
class LocalFileSdk : public SdkInterface {
public:
    ~LocalFileSdk() override;
    ClientErrorCode Init(const std::shared_ptr<SdkBackendConfig> &sdk_backend_config,
                         const std::shared_ptr<StorageConfig> &storage_config) override;
    SdkType Type() override;
    ClientErrorCode Get(const std::vector<DataStorageUri> &remote_uris,
                        const BlockBuffers &local_buffers) override;
    ClientErrorCode Put(const std::vector<DataStorageUri> &remote_uris,
                        const BlockBuffers &local_buffers,
                        std::shared_ptr<std::vector<DataStorageUri>> actual_remote_uris) override;
    ClientErrorCode GetWithDeadline(const std::vector<DataStorageUri> &remote_uris,
                                    const BlockBuffers &local_buffers,
                                    int64_t deadline_ms) override;
    ClientErrorCode PutWithDeadline(const std::vector<DataStorageUri> &remote_uris,
                                    const BlockBuffers &local_buffers,
                                    std::shared_ptr<std::vector<DataStorageUri>> actual_remote_uris,
                                    int64_t deadline_ms) override;

private:
    // Use the same monotonic clock for deadline creation and all admission checks.
    virtual int64_t NowMs() const;
    ClientErrorCode Alloc(const std::vector<DataStorageUri> &remote_uris,
                          std::vector<DataStorageUri> &alloc_uris) override;
    ClientErrorCode
    DoGet(const std::vector<DataStorageUri> &remote_uris, const BlockBuffers &local_buffers, int64_t deadline_ms);
    ClientErrorCode
    DoPut(const std::vector<DataStorageUri> &remote_uris, const BlockBuffers &local_buffers, int64_t deadline_ms);

private:
    std::map<std::string, int64_t> spec_byte_sizes_per_block_;
    SdkTimeoutConfig timeout_config_; // Init 时由 wrapper 注入的静态超时预算
#if defined(USING_CUDA)
    cudaStream_t cuda_stream_ = nullptr;
#elif defined(USING_MUSA)
    musaStream_t musa_stream_ = nullptr;
#endif
    bool support_register_readonly_ = true;
    bool support_pageable_memory_access_ = false; // If true, no need to call cudaHostRegister for mmap'd memory
};
} // namespace kv_cache_manager
