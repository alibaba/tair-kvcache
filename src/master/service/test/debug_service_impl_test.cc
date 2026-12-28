#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "src/master/common/request_context.h"
#include "src/master/common/unittest.h"
#include "src/master/config/registry_manager.h"
#include "src/master/manager/cache_location_view.h"
#include "src/master/manager/cache_manager.h"
#include "src/master/metrics/metrics_registry.h"
#include "src/master/service/debug_service_impl.h"
#include "src/master/service/service_impl_base.h"
#include "stub.h"

namespace kv_cache_manager {
namespace {

std::pair<ErrorCode, CacheMetaDetailVec>
GetCacheMetaDetailAllFailedStub(void * /*obj*/,
                                RequestContext * /*request_context*/,
                                const std::string & /*instance_id*/,
                                const CacheManager::KeyVector & /*keys*/,
                                const CacheManager::TokenIdsVector & /*tokens*/,
                                const BlockMask & /*block_mask*/,
                                int32_t /*detail_level*/) {
    CacheKeyMetaDetail item;
    item.error_code = EC_TIMEOUT;
    item.request_index = 0;
    item.block_key = 22;
    return {EC_TIMEOUT, {std::move(item)}};
}

} // namespace

TEST(DebugServiceImplTest, MetadataLookupRespectsRevocationAndHandoffPause) {
    auto gate = std::make_shared<ServiceImplBase>();
    DebugServiceImpl service(nullptr);
    service.SetMetadataRequestGate(gate);
    proto::debug::GetCacheMetaDetailRequest request;
    request.set_instance_id("test_instance");
    request.add_block_keys(22);
    gate->SetLeaderRequestEpochProvider([] { return uint64_t{0}; });
    proto::debug::GetCacheMetaDetailResponse revoked;
    service.GetCacheMetaDetail(&request, &revoked);
    EXPECT_EQ(proto::debug::SERVER_NOT_LEADER, revoked.header().status().code());
    gate->SetLeaderRequestEpochProvider([] { return uint64_t{7}; });
    gate->PauseLeaderOnlyAdmission(true);
    proto::debug::GetCacheMetaDetailResponse paused;
    service.GetCacheMetaDetail(&request, &paused);
    EXPECT_EQ(proto::debug::SERVER_NOT_LEADER, paused.header().status().code());
}

TEST(DebugServiceImplTest, PreservesPerKeyDetailsWhenEveryLookupFails) {
    auto metrics_registry = std::make_shared<MetricsRegistry>();
    auto registry_manager = std::make_shared<RegistryManager>("", metrics_registry);
    auto cache_manager = std::make_shared<CacheManager>(metrics_registry, registry_manager);
    DebugServiceImpl service(cache_manager);

    Stub stub;
    stub.set(ADDR(CacheManager, GetCacheMetaDetail), GetCacheMetaDetailAllFailedStub);

    proto::debug::GetCacheMetaDetailRequest request;
    request.set_trace_id("all_failed");
    request.set_instance_id("test_instance");
    request.add_block_keys(22);
    proto::debug::GetCacheMetaDetailResponse response;

    service.GetCacheMetaDetail(&request, &response);

    EXPECT_EQ(proto::debug::INTERNAL_ERROR, response.header().status().code());
    EXPECT_FALSE(response.header().request_id().empty());
    ASSERT_EQ(1, response.items_size());
    EXPECT_EQ(0, response.items(0).request_index());
    EXPECT_EQ(22, response.items(0).block_key());
    EXPECT_EQ(proto::debug::INTERNAL_ERROR, response.items(0).status().code());
}

} // namespace kv_cache_manager
