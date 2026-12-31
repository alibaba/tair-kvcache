#pragma once

#include <memory>
#include <type_traits>
#include <utility>

#include "kv_cache_manager/service/service_request_executor.h"

namespace kv_cache_manager {
namespace proto::meta {
class GetCacheLocationRequest;
class GetCacheLocationLenRequest;
class GetCacheMetaRequest;
} // namespace proto::meta

// The Server and both transports share a single worker budget and lifetime.
struct ServiceRequestPools {
    // Keep HTTP preflight, final admission and gRPC dispatch on the same FIFO.
    struct Queue {
        ServiceRequestExecutor &owner;
        RequestPath path;
        auto RejectIfUnavailable(bool over_protocol_limit = false) const {
            return owner.RejectIfUnavailable(over_protocol_limit, path);
        }
        auto TrySubmit(ServiceRequestExecutor::Request task) const { return owner.TrySubmit(std::move(task), path); }
    };

    template <typename Request>
    static constexpr RequestPath PathFor() {
        if constexpr (std::is_same_v<Request, proto::meta::GetCacheLocationRequest> ||
                      std::is_same_v<Request, proto::meta::GetCacheLocationLenRequest> ||
                      std::is_same_v<Request, proto::meta::GetCacheMetaRequest>) {
            return RequestPath::kFast;
        }
        return RequestPath::kNormal;
    }

    template <typename Request>
    Queue Get() const {
        return Get(PathFor<Request>());
    }

    Queue Get(RequestPath path) const { return {*executor, executor->HasFastQueue() ? path : RequestPath::kNormal}; }

    bool HasFastQueue() const { return executor && executor->HasFastQueue(); }

    std::shared_ptr<ServiceRequestExecutor> executor;
};

} // namespace kv_cache_manager
