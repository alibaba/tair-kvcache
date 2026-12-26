#pragma once

#include <memory>

#include "kv_cache_manager/client/src/internal/sdk/sdk_interface.h"

namespace kv_cache_manager {

// One explicitly tracked KVMeta object. The worker owns a reference through
// completion. Only the submitting call takes the fence, after the worker drains.
struct ObjectTransferContext {
    struct Fence {
        virtual ~Fence() = default;
        // 0 pending, 1 safe to reuse, negative indeterminate.
        virtual int Query() noexcept = 0;
    };
    std::unique_ptr<Fence> fence;
};
using ObjectTransfer = std::shared_ptr<ObjectTransferContext>;

// Private capability for exact single-buffer transfers. Ordinary SDKs keep
// their existing dispatch and ABI.
class ObjectTransferBackend : public SdkInterface {
public:
    virtual ClientErrorCode GetObject(const std::vector<DataStorageUri> &uris, const BlockBuffers &buffers,
                                      ObjectTransferContext *transfer) = 0;
    virtual ClientErrorCode PutObject(const std::vector<DataStorageUri> &uris, const BlockBuffers &buffers,
                                      std::shared_ptr<std::vector<DataStorageUri>> actual,
                                      ObjectTransferContext *transfer) = 0;
};

} // namespace kv_cache_manager
