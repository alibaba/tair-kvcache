#pragma once

#include <memory>
#include <utility>

#include "src/master/protocol/protobuf/debug_service.pb.h"

namespace kv_cache_manager {

class CacheManager;
class ServiceImplBase;

class DebugServiceImpl {
public:
    explicit DebugServiceImpl(std::shared_ptr<CacheManager> cache_manager) : cache_manager_(std::move(cache_manager)) {}
    ~DebugServiceImpl() = default;
    void SetMetadataRequestGate(std::shared_ptr<ServiceImplBase> gate) { request_gate_ = std::move(gate); }

    void GetCacheMetaDetail(const proto::debug::GetCacheMetaDetailRequest *request,
                            proto::debug::GetCacheMetaDetailResponse *response);

    void InjectFault(const proto::debug::InjectFaultRequest *request, proto::debug::CommonResponse *response);

    void RemoveFault(const proto::debug::RemoveFaultRequest *request, proto::debug::CommonResponse *response);

    void ClearFaults(const proto::debug::ClearFaultsRequest *request, proto::debug::CommonResponse *response);

private:
    std::shared_ptr<CacheManager> cache_manager_;
    std::shared_ptr<ServiceImplBase> request_gate_;
};

} // namespace kv_cache_manager
