#include <atomic>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "src/master/common/request_context.h"
#include "src/master/common/unittest.h"
#include "src/master/config/leader_elector.h"
#include "src/master/config/node_endpoint_info.h"
#include "src/master/config/registry_manager.h"
#include "src/master/data_storage/storage_config.h"
#include "src/master/manager/cache_manager.h"
#include "src/master/metrics/local_metrics_reporter.h"
#include "src/master/metrics/metrics_registry.h"
#include "src/master/service/admin_service_impl.h"
#include "src/master/service/meta_service_impl.h"
#include "stub.h"

namespace kv_cache_manager {
namespace {
constexpr const char *kOldPayload = "previous-response-payload";
thread_local std::atomic<uint64_t> *request_epoch = nullptr;

void UpdateRequestEpoch(const RequestContext &context) {
    if (context.trace_id() == "expire") {
        request_epoch->store(0);
    } else if (context.trace_id() == "replace") {
        request_epoch->store(8);
    }
}

ErrorCode ReportEventWithEpochChange(CacheManager *,
                                     RequestContext *context,
                                     const proto::meta::ReportEventRequest *,
                                     proto::meta::ReportEventResponse *response) {
    response->mutable_header()->mutable_status()->set_code(proto::meta::OK);
    response->set_committed_snapshot_version(kOldPayload);
    response->set_retry_after_ms(37);
    UpdateRequestEpoch(*context);
    return EC_OK;
}

std::pair<ErrorCode, std::vector<StorageConfig>> ListStorageWithEpochChange(RegistryManager *,
                                                                            RequestContext *context) {
    auto spec = std::make_shared<DummyStorageSpec>();
    spec->set_root_path("/tmp/epoch-test");
    std::vector<StorageConfig> storage;
    storage.emplace_back(DataStorageType::DATA_STORAGE_TYPE_DUMMY, kOldPayload, std::move(spec));
    UpdateRequestEpoch(*context);
    return {EC_OK, std::move(storage)};
}
} // namespace

class MetadataResponseEpochTest : public TESTBASE {
protected:
    void SetUp() override {
        request_epoch = &epoch_;
        registry_ = std::make_shared<MetricsRegistry>();
        registry_manager_ = std::make_shared<RegistryManager>("", registry_);
        manager_ = std::make_shared<CacheManager>(registry_, registry_manager_);
        reporter_ = std::make_shared<LocalMetricsReporter>();
        ASSERT_TRUE(reporter_->Init(manager_, registry_, ""));
    }

    void TearDown() override { request_epoch = nullptr; }

    std::shared_ptr<ServiceMetricsCollector> Collector(const std::string &api) {
        auto collector = std::make_shared<ServiceMetricsCollector>(registry_, MetricsTags{{"api_name", api}});
        EXPECT_TRUE(collector->Init());
        return collector;
    }

    void CheckCounters(const ServiceMetricsCollector &collector, bool failed) {
        EXPECT_EQ(1, collector.get_service_query_counter_metrics());
        EXPECT_EQ(failed ? 1 : 0, collector.get_service_error_counter_metrics());
        EXPECT_DOUBLE_EQ(failed ? 1.0 : 0.0, collector.get_service_error_code_metrics());
    }

    std::atomic<uint64_t> epoch_{7};
    std::shared_ptr<MetricsRegistry> registry_;
    std::shared_ptr<RegistryManager> registry_manager_;
    std::shared_ptr<CacheManager> manager_;
    std::shared_ptr<LocalMetricsReporter> reporter_;
};

TEST_F(MetadataResponseEpochTest, MetaClearsSuccessPayloadBeforeCachingRevokedResponse) {
    Stub stub;
    stub.set(ADDR(CacheManager, ReportEvent), ReportEventWithEpochChange);
    for (const auto *trace : {"expire", "replace"}) {
        epoch_.store(7);
        MetaServiceImpl service(manager_, reporter_, nullptr, MetaServiceImpl::AccessLogOptions{false, true, false});
        service.SetLeaderRequestEpochProvider([this] { return epoch_.load(); });
        auto collector = Collector(trace);
        RequestContext context(trace, collector);
        proto::meta::ReportEventRequest request;
        request.set_trace_id(trace);
        proto::meta::ReportEventResponse response;
        service.ReportEvent(&context, &request, &response);

        EXPECT_EQ(proto::meta::SERVER_NOT_LEADER, response.header().status().code());
        EXPECT_EQ(context.request_id(), response.header().request_id());
        EXPECT_TRUE(response.committed_snapshot_version().empty());
        EXPECT_EQ(0, response.retry_after_ms());
        const auto cached = context.TakeReusableResponseJson();
        ASSERT_TRUE(cached);
        EXPECT_NE(std::string::npos, cached->find("SERVER_NOT_LEADER"));
        EXPECT_EQ(std::string::npos, cached->find(kOldPayload));
        EXPECT_EQ(0, service.active_leader_only_request_count_.load());
        EXPECT_EQ(0, service.active_request_count_.load());
        CheckCounters(*collector, true);
    }
}

TEST_F(MetadataResponseEpochTest, MetaStableAndDefaultModesRetainSuccessAndPayload) {
    Stub stub;
    stub.set(ADDR(CacheManager, ReportEvent), ReportEventWithEpochChange);
    for (const bool configure_epoch : {false, true}) {
        epoch_.store(7);
        MetaServiceImpl service(manager_, reporter_, nullptr, MetaServiceImpl::AccessLogOptions{false, true, false});
        if (configure_epoch) {
            service.SetLeaderRequestEpochProvider([this] { return epoch_.load(); });
        }
        const std::string trace = configure_epoch ? "stable" : "expire";
        auto collector = Collector(trace);
        RequestContext context(trace, collector);
        proto::meta::ReportEventRequest request;
        request.set_trace_id(trace);
        proto::meta::ReportEventResponse response;
        service.ReportEvent(&context, &request, &response);

        EXPECT_EQ(proto::meta::OK, response.header().status().code());
        EXPECT_EQ(kOldPayload, response.committed_snapshot_version());
        const auto cached = context.TakeReusableResponseJson();
        ASSERT_TRUE(cached);
        EXPECT_NE(std::string::npos, cached->find(kOldPayload));
        EXPECT_EQ(std::string::npos, cached->find("SERVER_NOT_LEADER"));
        EXPECT_EQ(0, service.active_leader_only_request_count_.load());
        CheckCounters(*collector, false);
    }
}

TEST_F(MetadataResponseEpochTest, AdminAdvertisesOnlyReadyLeadersEvenWhenTheLocalLockIsHeld) {
    auto elector = std::make_shared<LeaderElector>(nullptr, "test-lock", "self");
    elector->lock_acquired_ = true;
    AdminServiceImpl service(manager_, reporter_, registry_, registry_manager_, elector, false);
    service.SetLeaderRequestEpochProvider([this] { return epoch_.load(); });
    service.SetReadyLeaderProvider([](NodeEndpointInfo &) { return EC_NOENT; });
    epoch_.store(0);
    RequestContext health_context("health", Collector("CheckHealth"));
    proto::admin::CheckHealthRequest health_request;
    proto::admin::CheckHealthResponse health;
    service.CheckHealth(&health_context, &health_request, &health);
    EXPECT_EQ(proto::admin::OK, health.header().status().code());
    EXPECT_FALSE(health.is_leader());

    proto::admin::GetManagerClusterInfoRequest request;
    proto::admin::GetManagerClusterInfoResponse response;
    RequestContext unavailable("no-ready", Collector("GetManagerClusterInfo"));
    service.GetManagerClusterInfo(&unavailable, &request, &response);
    EXPECT_EQ(proto::admin::SERVICE_NOT_READY, response.header().status().code());
    EXPECT_TRUE(response.leader_node_id().empty());
    EXPECT_FALSE(response.has_leader_endpoint());

    service.SetReadyLeaderProvider([](NodeEndpointInfo &info) {
        info = NodeEndpointInfo("ready", "127.0.0.1", 123, 124, 125, 126);
        return EC_OK;
    });
    RequestContext available("ready", Collector("GetManagerClusterInfo"));
    service.GetManagerClusterInfo(&available, &request, &response);
    EXPECT_EQ(proto::admin::OK, response.header().status().code());
    EXPECT_EQ("ready", response.leader_node_id());
    EXPECT_EQ(125, response.leader_endpoint().admin_rpc_port());
}

TEST_F(MetadataResponseEpochTest, AdminClearsSuccessPayloadBeforeCachingRevokedResponse) {
    Stub stub;
    stub.set(ADDR(RegistryManager, ListStorage), ListStorageWithEpochChange);
    AdminServiceImpl service(manager_, reporter_, registry_, registry_manager_, nullptr, true);
    service.SetLeaderRequestEpochProvider([this] { return epoch_.load(); });
    auto collector = Collector("ListStorage");
    RequestContext context("replace", collector);
    proto::admin::ListStorageRequest request;
    request.set_trace_id(context.trace_id());
    proto::admin::ListStorageResponse response;
    service.ListStorage(&context, &request, &response);

    EXPECT_EQ(proto::admin::SERVER_NOT_LEADER, response.header().status().code());
    EXPECT_EQ(context.request_id(), response.header().request_id());
    EXPECT_EQ(0, response.storage_size());
    const auto cached = context.TakeReusableResponseJson();
    ASSERT_TRUE(cached);
    EXPECT_NE(std::string::npos, cached->find("SERVER_NOT_LEADER"));
    EXPECT_EQ(std::string::npos, cached->find(kOldPayload));
    EXPECT_EQ(0, service.active_leader_only_request_count_.load());
    EXPECT_EQ(0, service.active_request_count_.load());
    CheckCounters(*collector, true);
}

TEST_F(MetadataResponseEpochTest, AdminDefaultModeRetainsSuccessAndCountsItOnce) {
    Stub stub;
    stub.set(ADDR(RegistryManager, ListStorage), ListStorageWithEpochChange);
    AdminServiceImpl service(manager_, reporter_, registry_, registry_manager_, nullptr, true);
    auto collector = Collector("ListStorage");
    RequestContext context("expire", collector);
    proto::admin::ListStorageRequest request;
    request.set_trace_id(context.trace_id());
    proto::admin::ListStorageResponse response;
    service.ListStorage(&context, &request, &response);

    EXPECT_EQ(proto::admin::OK, response.header().status().code());
    EXPECT_EQ(1, response.storage_size());
    const auto cached = context.TakeReusableResponseJson();
    ASSERT_TRUE(cached);
    EXPECT_NE(std::string::npos, cached->find(kOldPayload));
    EXPECT_EQ(0, service.active_leader_only_request_count_.load());
    CheckCounters(*collector, false);
}

} // namespace kv_cache_manager
