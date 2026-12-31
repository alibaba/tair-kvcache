#pragma once

#include <functional>
#include <memory>

#include "kv_cache_manager/client/src/internal/sdk/sdk_interface.h"
#include "kv_cache_manager/common/logger.h"

namespace kv_cache_manager {

// One explicitly tracked KVMeta object. The worker owns a reference through
// completion. Only the submitting call takes the fence, after the worker drains.
struct ObjectTransferContext {
    struct Fence {
        virtual ~Fence() = default;
        // 0 pending, 1 safe to reuse, negative indeterminate.
        virtual int Query() noexcept = 0;

        // A remote proof is consumed once. Retry only the handoff on saturation.
        int Poll() noexcept {
            if (!remote_write_safe) {
                const int result = Query();
                if (result != 1 || !remote_write_safe) {
                    remote_write_safe = false;
                    return result;
                }
            }
            if (!rollback || !post) return 1;
            try {
                if (!post(rollback)) return 0;
            } catch (...) {
                KVCM_LOG_WARN("Late rollback handoff failed; retaining completion for retry");
                return 0;
            }
            rollback = {};
            return 1;
        }
        bool remote_write_safe{false};
        std::function<void()> rollback;
        std::function<bool(const std::function<void()> &)> post;
    };
    std::unique_ptr<Fence> fence;
    // A positive proof for this exact write, independent of local buffer safety.
    bool remote_write_safe{false};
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
