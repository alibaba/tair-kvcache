#include <atomic>
#include <chrono>
#include <cstdint>
#include <future>
#include <map>
#include <memory>
#include <thread>
#include <vector>

#include "src/master/common/request_context.h"
#include "src/master/common/unittest.h"
#include "src/master/config/instance_group.h"
#include "src/master/config/meta_cache_sizing.h"
#include "src/master/config/meta_indexer_config.h"
#include "src/master/config/registry_local_backend.h"
#include "src/master/config/registry_manager.h"
#include "src/master/data_storage/data_storage_manager.h"
#include "src/master/data_storage/nfs_backend.h"
#include "src/master/manager/cache_manager.h"
#include "src/master/manager/cache_manager_metrics_recorder.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/meta_indexer_manager.h"
#include "src/master/metrics/local_metrics_reporter.h"
#include "src/master/metrics/metrics_collector.h"
#include "src/master/metrics/metrics_registry.h"
#include "src/master/metrics/node_status_metrics.h"
#include "src/master/metrics/prometheus_exporter.h"
#include "src/master/service/util/service_call_guard.h"
#include "stub.h"

using namespace kv_cache_manager;

std::size_t MetaIndexer_GetMemUsage_stub() noexcept { return 16; }

class LocalMetricsReporterTest : public TESTBASE {
public:
    void SetUp() override {
        stub_.set(ADDR(MetaIndexer, GetMemUsage), MetaIndexer_GetMemUsage_stub);

        metrics_registry_ = std::make_shared<MetricsRegistry>();
        registry_manager_ = std::make_shared<RegistryManager>("", metrics_registry_);
        cache_manager_ = std::make_shared<CacheManager>(metrics_registry_, registry_manager_);
        reporter_ = std::make_unique<LocalMetricsReporter>();
        reporter_->Init(cache_manager_, metrics_registry_, "");
    }

    void TearDown() override { stub_.reset(ADDR(MetaIndexer, GetMemUsage)); }

    Stub stub_;
    std::shared_ptr<MetricsRegistry> metrics_registry_;
    std::shared_ptr<RegistryManager> registry_manager_;
    std::shared_ptr<CacheManager> cache_manager_;
    std::unique_ptr<LocalMetricsReporter> reporter_;
};

TEST_F(LocalMetricsReporterTest, TestConstructor) { EXPECT_NE(reporter_, nullptr); }

TEST_F(LocalMetricsReporterTest, GrpcResponseCountsAreSeparateFromBusinessMetrics) {
    ServiceMetricsCollector business(metrics_registry_);
    ASSERT_TRUE(business.Init());
    const std::string method = "MetaService/GetClusterInfo";
    GrpcMetricsCollector rejected(metrics_registry_,
                                  {{"server", "meta"}, {"method", method}, {"grpc_code", "RESOURCE_EXHAUSTED"}});
    GrpcMetricsCollector accepted(metrics_registry_,
                                  {{"server", "admin"}, {"method", "AdminService/CheckHealth"}, {"grpc_code", "OK"}});
    ASSERT_TRUE(rejected.Init());
    ASSERT_TRUE(accepted.Init());

    reporter_->ReportPerQuery(&rejected);
    reporter_->ReportPerQuery(&rejected);
    reporter_->ReportPerQuery(&accepted);
    EXPECT_EQ(2u, rejected.get_grpc_response_counter_metrics());
    EXPECT_EQ(1u, accepted.get_grpc_response_counter_metrics());
    EXPECT_EQ(0u, business.get_service_query_counter_metrics());
    EXPECT_EQ(0u, business.get_service_error_counter_metrics());

    const auto output = PrometheusExporter::Expose(*metrics_registry_);
    EXPECT_NE(output.find("kvcm_grpc_response_counter{grpc_code=\"RESOURCE_EXHAUSTED\",method=\"" + method +
                          "\",server=\"meta\"} 2\n"),
              std::string::npos)
        << output;
}

TEST_F(LocalMetricsReporterTest, TestInitWithNull) {
    EXPECT_FALSE(reporter_->Init(nullptr, nullptr, ""));

    EXPECT_FALSE(reporter_->Init(nullptr, metrics_registry_, ""));

    EXPECT_FALSE(reporter_->Init(cache_manager_, nullptr, ""));

    EXPECT_TRUE(reporter_->Init(cache_manager_, metrics_registry_, ""));
}

TEST_F(LocalMetricsReporterTest, TestReportPerQuery00) {
    EXPECT_EQ(4, metrics_registry_->GetSize());
    EXPECT_NO_THROW(reporter_->ReportPerQuery(nullptr));
    EXPECT_EQ(4, metrics_registry_->GetSize());

    {
        DummyMetricsCollector collector;
        collector.Init();
        EXPECT_NO_FATAL_FAILURE(reporter_->ReportPerQuery(&collector));
        EXPECT_EQ(4, metrics_registry_->GetSize());
    }

    {
        // simulate the uninitialised case 1
        reporter_->cache_manager_ = nullptr;
        reporter_->metrics_registry_ = std::make_shared<MetricsRegistry>();

        ServiceMetricsCollector collector{metrics_registry_};
        collector.Init();
        EXPECT_NO_FATAL_FAILURE(reporter_->ReportPerQuery(&collector));

        DataStorageMetricsCollector collector2{metrics_registry_};
        collector2.Init();
        EXPECT_NO_FATAL_FAILURE(reporter_->ReportPerQuery(&collector));
    }

    {
        // simulate the uninitialised case 2
        reporter_->cache_manager_ = std::make_shared<CacheManager>(metrics_registry_, registry_manager_);
        reporter_->metrics_registry_ = nullptr;

        ServiceMetricsCollector collector{metrics_registry_};
        collector.Init();
        EXPECT_NO_FATAL_FAILURE(reporter_->ReportPerQuery(&collector));

        DataStorageMetricsCollector collector2{metrics_registry_};
        collector2.Init();
        EXPECT_NO_FATAL_FAILURE(reporter_->ReportPerQuery(&collector));
    }

    {
        // simulate the uninitialised case 3
        reporter_->cache_manager_ = nullptr;
        reporter_->metrics_registry_ = nullptr;

        ServiceMetricsCollector collector{metrics_registry_};
        collector.Init();
        EXPECT_NO_FATAL_FAILURE(reporter_->ReportPerQuery(&collector));

        DataStorageMetricsCollector collector2{metrics_registry_};
        collector2.Init();
        EXPECT_NO_FATAL_FAILURE(reporter_->ReportPerQuery(&collector));
    }
}

TEST_F(LocalMetricsReporterTest, TestReportPerQuery01) {
    constexpr int kDataStorageMetricsCount = 11;
    EXPECT_EQ(4, metrics_registry_->GetSize());

    DataStorageMetricsCollector collector(metrics_registry_);
    collector.Init();

    EXPECT_EQ(kDataStorageMetricsCount, metrics_registry_->GetSize());

    {
        reporter_->ReportPerQuery(&collector);
        EXPECT_EQ(kDataStorageMetricsCount, metrics_registry_->GetSize());

        std::uint64_t v;
        GET_METRICS_(&collector, data_storage, create_counter, v);
        EXPECT_EQ(1, v);

        GET_METRICS_(&collector, data_storage, create_keys_counter, v);
        EXPECT_EQ(0, v);
    }

    {
        Gauge g;
        COPY_METRICS_(&collector, data_storage, create_keys_qps, g);
        g = 6.0;

        reporter_->ReportPerQuery(&collector);
        EXPECT_EQ(kDataStorageMetricsCount, metrics_registry_->GetSize());

        std::uint64_t v;
        GET_METRICS_(&collector, data_storage, create_counter, v);
        EXPECT_EQ(2, v);

        GET_METRICS_(&collector, data_storage, create_keys_counter, v);
        EXPECT_EQ(6, v);
    }

    {
        Gauge g;
        COPY_METRICS_(&collector, data_storage, create_keys_qps, g);
        g = 2.0;

        reporter_->ReportPerQuery(&collector);
        EXPECT_EQ(kDataStorageMetricsCount, metrics_registry_->GetSize());

        std::uint64_t v;
        GET_METRICS_(&collector, data_storage, create_counter, v);
        EXPECT_EQ(3, v);

        GET_METRICS_(&collector, data_storage, create_keys_counter, v);
        EXPECT_EQ(8, v);
    }
}

TEST_F(LocalMetricsReporterTest, TestReportPerQuery02) {
    constexpr int kServiceMetricsCount = 4 + 5 + 14 + 10 + 19;
    EXPECT_EQ(4, metrics_registry_->GetSize());

    ServiceMetricsCollector collector(metrics_registry_);
    collector.Init();

    EXPECT_EQ(kServiceMetricsCount, metrics_registry_->GetSize());

    {
        reporter_->ReportPerQuery(&collector);

        EXPECT_EQ(kServiceMetricsCount, metrics_registry_->GetSize());

        std::uint64_t v;
        GET_METRICS_(&collector, service, query_counter, v);
        EXPECT_EQ(1, v);

        GET_METRICS_(&collector, service, error_counter, v);
        EXPECT_EQ(0, v);
    }

    {
        Gauge ec;
        COPY_METRICS_(&collector, service, error_code, ec);
        ec = 1.0;

        reporter_->ReportPerQuery(&collector);

        EXPECT_EQ(kServiceMetricsCount, metrics_registry_->GetSize());

        std::uint64_t v;
        GET_METRICS_(&collector, service, query_counter, v);
        EXPECT_EQ(2, v);

        GET_METRICS_(&collector, service, error_counter, v);
        EXPECT_EQ(1, v);
    }
}

TEST_F(LocalMetricsReporterTest, ExplicitRequestOutcomeOverridesSharedGauge) {
    ServiceMetricsCollector collector(metrics_registry_);
    ASSERT_TRUE(collector.Init());

    SET_METRICS_(&collector, service, error_code, 1.);
    reporter_->ReportPerQuery(&collector, false);
    EXPECT_EQ(0u, collector.get_service_error_counter_metrics());

    SET_METRICS_(&collector, service, error_code, 0.);
    reporter_->ReportPerQuery(&collector, true);
    EXPECT_EQ(2u, collector.get_service_query_counter_metrics());
    EXPECT_EQ(1u, collector.get_service_error_counter_metrics());
}

TEST_F(LocalMetricsReporterTest, ServiceCallGuardReportsSuccessFailureAndRecovery) {
    auto collector = std::make_shared<ServiceMetricsCollector>(metrics_registry_);
    ASSERT_TRUE(collector->Init());
    EXPECT_EQ(std::string::npos, PrometheusExporter::Expose(*metrics_registry_).find("kvcm_service_error_counter"));

    for (int status : {RequestContext::kOkStatusCode, 10, RequestContext::kOkStatusCode}) {
        RequestContext context("request-outcome", collector);
        context.set_status_code(status);
        { ServiceCallGuard guard(cache_manager_.get(), &context, reporter_.get(), false, {}); }
        EXPECT_DOUBLE_EQ(status == RequestContext::kOkStatusCode ? 0. : 1.,
                         collector->get_service_error_code_metrics());
    }

    EXPECT_EQ(3u, collector->get_service_query_counter_metrics());
    EXPECT_EQ(1u, collector->get_service_error_counter_metrics());
    EXPECT_NE(std::string::npos, PrometheusExporter::Expose(*metrics_registry_).find("kvcm_service_error_counter 1\n"));
}

TEST_F(LocalMetricsReporterTest, ConcurrentServiceCallsCountTheirOwnFailures) {
    auto collector = std::make_shared<ServiceMetricsCollector>(metrics_registry_);
    ASSERT_TRUE(collector->Init());
    std::atomic<int> ready{0};
    std::vector<std::thread> workers;
    constexpr int kWorkers = 4;
    constexpr int kRequests = 100;
    for (int i = 0; i < kWorkers; ++i) {
        workers.emplace_back([&, i]() {
            ++ready;
            while (ready.load() != kWorkers) {
                std::this_thread::yield();
            }
            for (int j = 0; j < kRequests; ++j) {
                RequestContext context("concurrent-outcome", collector);
                context.set_status_code(i % 2 == 0 ? RequestContext::kOkStatusCode : 10);
                ServiceCallGuard guard(cache_manager_.get(), &context, reporter_.get(), false, {});
            }
        });
    }
    for (auto &worker : workers) {
        worker.join();
    }
    EXPECT_EQ(kWorkers * kRequests, collector->get_service_query_counter_metrics());
    EXPECT_EQ(kWorkers * kRequests / 2, collector->get_service_error_counter_metrics());
}

TEST_F(LocalMetricsReporterTest, TestReportPerQueryEventReport) {
    EventReportMetricsCollector collector(metrics_registry_, {{"event_type", "block_snapshot"}});
    ASSERT_TRUE(collector.Init());

    reporter_->ReportPerQuery(&collector);
    std::uint64_t value = 0;
    GET_METRICS_(&collector, service, query_counter, value);
    EXPECT_EQ(1, value);
    GET_METRICS_(&collector, service, error_counter, value);
    EXPECT_EQ(0, value);

    SET_METRICS_(&collector, service, error_code, 10.);
    reporter_->ReportPerQuery(&collector);
    GET_METRICS_(&collector, service, query_counter, value);
    EXPECT_EQ(2, value);
    GET_METRICS_(&collector, service, error_counter, value);
    EXPECT_EQ(1, value);
}

TEST_F(LocalMetricsReporterTest, LifetimeSamplesReachPrometheusAtRequestCompletion) {
    const MetricsTags tags{{"api_name", "ReportEvent"},
                           {"instance_group", "group_a"},
                           {"instance_id", "instance_a"},
                           {"type", "event_report_l2"},
                           {"event_type", "block_delete"}};
    auto service_collector = std::make_shared<ServiceMetricsCollector>(metrics_registry_);
    ASSERT_TRUE(service_collector->Init());
    EventReportMetricsCollector cached(metrics_registry_, tags);
    ASSERT_TRUE(cached.Init());
    auto request_collector = std::make_shared<EventReportMetricsCollector>(cached);
    request_collector->SetLocationLifetimeSample({0, 0, 0});
    EXPECT_EQ(std::string::npos,
              PrometheusExporter::Expose(*metrics_registry_).find("event_report_location_lifetime_"));
    RequestContext context("lifetime_sample", service_collector);
    context.set_status_code(RequestContext::kOkStatusCode);
    context.GetMetricsCollectorsVehicle().AddMetricsCollector(request_collector);
    { ServiceCallGuard guard(cache_manager_.get(), &context, reporter_.get(), false, {}); }

    const auto output = PrometheusExporter::Expose(*metrics_registry_);
    for (const auto *suffix : {"min", "max", "avg"}) {
        const auto series = std::string("kvcm_cache_manager_instance_event_report_location_lifetime_") + suffix +
                            "_us{instance_group=\"group_a\",instance_id=\"instance_a\"} 0\n";
        EXPECT_NE(std::string::npos, output.find(series));
    }
}

TEST_F(LocalMetricsReporterTest, ConcurrentEventCollectorsDoNotShareErrorSamples) {
    const MetricsTags tags{{"event_type", "block_snapshot"}};
    EventReportMetricsCollector success(metrics_registry_, tags);
    EventReportMetricsCollector failure(metrics_registry_, tags);
    ASSERT_TRUE(success.Init());
    ASSERT_TRUE(failure.Init());

    success.SetRequestSample(10.0, 0.0);
    failure.SetRequestSample(20.0, 1.0);
    // Both objects point at the same tagged registry gauge. Deliberately leave
    // that shared gauge in the failed state before reporting the success.
    SET_METRICS_(&success, service, error_code, 0.0);
    SET_METRICS_(&failure, service, error_code, 1.0);

    reporter_->ReportPerQuery(&success);
    reporter_->ReportPerQuery(&failure);

    EXPECT_EQ(2u, success.get_service_query_counter_metrics());
    EXPECT_EQ(1u, success.get_service_error_counter_metrics());
}

TEST_F(LocalMetricsReporterTest, ServiceCallGuardCopiesRequestOutcomeToEventReportMetrics) {
    auto service_collector = std::make_shared<ServiceMetricsCollector>(metrics_registry_);
    auto snapshot_collector =
        std::make_shared<EventReportMetricsCollector>(metrics_registry_, MetricsTags{{"event_type", "block_snapshot"}});
    ASSERT_TRUE(service_collector->Init());
    ASSERT_TRUE(snapshot_collector->Init());
    SET_METRICS_(service_collector, service, error_code, 10.);

    RequestContext request_context("event-report-metrics", service_collector);
    request_context.set_status_code(10);
    request_context.GetMetricsCollectorsVehicle().AddMetricsCollector(snapshot_collector);
    {
        ServiceCallGuard guard(cache_manager_.get(), &request_context, reporter_.get(), false, {});
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    EXPECT_GT(snapshot_collector->get_service_query_rt_us_metrics(), 0.);
    EXPECT_DOUBLE_EQ(1., snapshot_collector->get_service_error_code_metrics());
    EXPECT_EQ(1, snapshot_collector->get_service_query_counter_metrics());
    EXPECT_EQ(1, snapshot_collector->get_service_error_counter_metrics());
}

TEST_F(LocalMetricsReporterTest, EventReportMetricsUseRequestLocalStatusInsteadOfSharedServiceGauge) {
    auto service_collector = std::make_shared<ServiceMetricsCollector>(metrics_registry_);
    auto heartbeat_collector =
        std::make_shared<EventReportMetricsCollector>(metrics_registry_, MetricsTags{{"event_type", "heartbeat"}});
    ASSERT_TRUE(service_collector->Init());
    ASSERT_TRUE(heartbeat_collector->Init());
    // Model another concurrent request leaving a failure sample in the
    // instance-scoped master collector.
    SET_METRICS_(service_collector, service, error_code, 1.);

    RequestContext request_context("event-report-success", service_collector);
    request_context.set_status_code(RequestContext::kOkStatusCode);
    request_context.GetMetricsCollectorsVehicle().AddMetricsCollector(heartbeat_collector);
    { ServiceCallGuard guard(cache_manager_.get(), &request_context, reporter_.get(), false, {}); }

    EXPECT_DOUBLE_EQ(0., heartbeat_collector->get_service_error_code_metrics());
    EXPECT_EQ(1, heartbeat_collector->get_service_query_counter_metrics());
    EXPECT_EQ(0, heartbeat_collector->get_service_error_counter_metrics());
}

TEST_F(LocalMetricsReporterTest, TestReportInterval00) {
    {
        // simulate the uninitialised case 1
        reporter_->cache_manager_ = nullptr;
        reporter_->metrics_registry_ = std::make_shared<MetricsRegistry>();
        EXPECT_NO_FATAL_FAILURE(reporter_->ReportInterval());
    }

    {
        // simulate the uninitialised case 2
        reporter_->cache_manager_ = std::make_shared<CacheManager>(metrics_registry_, registry_manager_);
        reporter_->metrics_registry_ = nullptr;
        EXPECT_NO_FATAL_FAILURE(reporter_->ReportInterval());
    }

    {
        // simulate the uninitialised case 3
        reporter_->cache_manager_ = nullptr;
        reporter_->metrics_registry_ = nullptr;
        EXPECT_NO_FATAL_FAILURE(reporter_->ReportInterval());
    }
}

TEST_F(LocalMetricsReporterTest, TestReportInterval01) {
    {
        registry_manager_->data_storage_manager_ = nullptr;
        EXPECT_NO_FATAL_FAILURE(reporter_->ReportInterval());
    }

    {
        auto be = std::make_shared<NfsBackend>(metrics_registry_);
        be->SetOpen(true);
        be->SetAvailable(true);
        registry_manager_->data_storage_manager_ = std::make_shared<DataStorageManager>(metrics_registry_);
        registry_manager_->data_storage_manager_->storage_map_.emplace("abc", be);
        reporter_->ReportInterval();

        const auto mc_vec = reporter_->data_storage_interval_metrics_collectors_.GetMetricsCollectors();
        EXPECT_EQ(1, mc_vec.size());
        auto p = std::dynamic_pointer_cast<DataStorageIntervalMetricsCollector>(mc_vec.front());
        EXPECT_TRUE(p);
        double v;
        GET_METRICS_(p, data_storage, healthy_status, v);
        EXPECT_DOUBLE_EQ(1., v);
        GET_METRICS_(p, data_storage, writable_status, v);
        EXPECT_DOUBLE_EQ(1., v);
        GET_METRICS_(p, data_storage, storage_usage_ratio, v);
        EXPECT_DOUBLE_EQ(0., v);
    }

    {
        auto be = std::make_shared<NfsBackend>(metrics_registry_);
        be->SetOpen(true);
        be->SetAvailable(false);
        registry_manager_->data_storage_manager_ = std::make_shared<DataStorageManager>(metrics_registry_);
        registry_manager_->data_storage_manager_->storage_map_.emplace("abc", be);
        reporter_->ReportInterval();

        const auto mc_vec = reporter_->data_storage_interval_metrics_collectors_.GetMetricsCollectors();
        EXPECT_EQ(1, mc_vec.size());
        auto p = std::dynamic_pointer_cast<DataStorageIntervalMetricsCollector>(mc_vec.front());
        EXPECT_TRUE(p);
        double v;
        GET_METRICS_(p, data_storage, healthy_status, v);
        EXPECT_DOUBLE_EQ(0., v);
        GET_METRICS_(p, data_storage, writable_status, v);
        EXPECT_DOUBLE_EQ(0., v);
        GET_METRICS_(p, data_storage, storage_usage_ratio, v);
        EXPECT_DOUBLE_EQ(0., v);
    }
}

namespace {
// NfsBackend with a controllable usage ratio, used to verify how
// ReportInterval handles valid readings, default zero and negative values.
class FakeRatioNfsBackend : public NfsBackend {
public:
    explicit FakeRatioNfsBackend(std::shared_ptr<MetricsRegistry> registry) : NfsBackend(std::move(registry)) {}
    double GetStorageUsageRatio(const std::string & /*trace_id*/) const override {
        ++usage_queries_;
        return ratio_;
    }
    mutable int usage_queries_ = 0;
    StorageCapacitySnapshot GetStorageCapacity() const override {
        ++capacity_queries_;
        return capacity;
    }
    StorageCapacitySnapshot capacity;
    mutable int capacity_queries_ = 0;
    void SetUsageRatio(double ratio) { ratio_ = ratio; }
    bool Writable() override { return Available() && writable_; }
    void SetWritable(bool writable) { writable_ = writable; }

private:
    double ratio_ = -1.0;
    bool writable_ = true;
};
} // namespace

TEST_F(LocalMetricsReporterTest, StorageTotalCapacityPublishesCachedBytesAndDistinguishesUnknownFromZero) {
    auto backend = std::make_shared<FakeRatioNfsBackend>(metrics_registry_);
    backend->SetOpen(true);
    backend->SetAvailable(true);
    backend->SetUsageRatio(0.25);
    auto manager = std::make_shared<DataStorageManager>(metrics_registry_);
    registry_manager_->data_storage_manager_ = manager;
    manager->storage_map_["capacity_store"] = backend;
    const MetricsTags tags{{"type", "file"}, {"unique_name", "capacity_store"}};
    const auto report = [&](double expected) {
        reporter_->ReportInterval();
        EXPECT_DOUBLE_EQ(expected, metrics_registry_->GetGauge("data_storage.total_capacity_bytes", tags).Get());
        EXPECT_DOUBLE_EQ(0.25, metrics_registry_->GetGauge("data_storage.storage_usage_ratio", tags).Get());
    };
    report(-1); // No successful observation yet.
    backend->capacity.refresh_code = EC_UNIMPLEMENTED;
    report(-1);
    backend->capacity = {1000, 1000, EC_OK};
    report(1000);
    const auto output = PrometheusExporter::Expose(*metrics_registry_);
    EXPECT_NE(
        std::string::npos,
        output.find("kvcm_data_storage_total_capacity_bytes{type=\"file\",unique_name=\"capacity_store\"} 1000\n"));
    backend->capacity.capacity = 2000;
    report(2000); // Expansion.
    backend->capacity.capacity = 600;
    report(600); // Shrinkage.
    backend->capacity.refresh_code = EC_ERROR;
    report(600); // Failed/stale refresh keeps the last successful observation visible.
    backend->capacity = {0, 1001, EC_OK};
    report(0); // Authoritative empty capacity.
    backend->capacity = {};
    backend->capacity.capacity = 0;
    report(-1); // An error with no successful timestamp is not an authoritative zero.
    ASSERT_EQ(EC_OK, manager->UnRegisterStorage("capacity_store"));
    const auto removed = metrics_registry_->GetMetricsData("data_storage.total_capacity_bytes");
    EXPECT_TRUE(!removed || removed->GetMetricsValues().empty());
    manager->storage_map_["capacity_store"] = std::make_shared<FakeRatioNfsBackend>(metrics_registry_);
    reporter_->ReportInterval();
    EXPECT_DOUBLE_EQ(-1, metrics_registry_->GetGauge("data_storage.total_capacity_bytes", tags).Get());
}

TEST_F(LocalMetricsReporterTest, StorageUsageRatioPreservesZeroAndSkipsNegativeValues) {
    auto be = std::make_shared<FakeRatioNfsBackend>(metrics_registry_);
    be->SetOpen(true);
    be->SetAvailable(true);
    registry_manager_->data_storage_manager_ = std::make_shared<DataStorageManager>(metrics_registry_);
    registry_manager_->data_storage_manager_->storage_map_.emplace("ratio_store", be);

    auto published_ratio = [this]() {
        const auto mc_vec = reporter_->data_storage_interval_metrics_collectors_.GetMetricsCollectors();
        EXPECT_GE(mc_vec.size(), 1u);
        auto p = std::dynamic_pointer_cast<DataStorageIntervalMetricsCollector>(mc_vec.front());
        EXPECT_TRUE(p);
        double v = -12345.0;
        GET_METRICS_(p, data_storage, storage_usage_ratio, v);
        return v;
    };

    // A valid ratio gets published.
    be->SetUsageRatio(0.75);
    reporter_->ReportInterval();
    EXPECT_DOUBLE_EQ(0.75, published_ratio());

    // Negative values are not valid readings and must not be exported.
    // Backends are not required to return a negative value on query failure.
    be->SetUsageRatio(-1.0);
    reporter_->ReportInterval();
    EXPECT_DOUBLE_EQ(0.75, published_ratio());

    // Preserve the existing default-zero behavior, including after an error:
    // zero replaces a previous reading while health still reflects failure.
    be->SetUsageRatio(0.0);
    be->SetAvailable(false);
    reporter_->ReportInterval();
    EXPECT_DOUBLE_EQ(0.0, published_ratio());
    EXPECT_DOUBLE_EQ(
        0.0,
        metrics_registry_
            ->GetGauge("data_storage.healthy_status", MetricsTags{{"type", "file"}, {"unique_name", "ratio_store"}})
            .Get());
    be->SetUsageRatio(0.75);
    be->SetAvailable(true);
    reporter_->ReportInterval();
    EXPECT_DOUBLE_EQ(0.75, published_ratio());

    // A backend that never had a valid ratio leaves its gauge at the
    // registry default, and the exported text never shows a bogus full
    // reading (or the raw sentinel) for it.
    auto never_ok = std::make_shared<FakeRatioNfsBackend>(metrics_registry_);
    never_ok->SetOpen(true);
    never_ok->SetAvailable(false);
    registry_manager_->data_storage_manager_->storage_map_.emplace("never_ok_store", never_ok);
    reporter_->ReportInterval();
    const auto mc_vec = reporter_->data_storage_interval_metrics_collectors_.GetMetricsCollectors();
    ASSERT_EQ(2u, mc_vec.size());
    for (const auto &mc : mc_vec) {
        auto p = std::dynamic_pointer_cast<DataStorageIntervalMetricsCollector>(mc);
        ASSERT_TRUE(p);
        double v = -12345.0;
        GET_METRICS_(p, data_storage, storage_usage_ratio, v);
        EXPECT_TRUE(v == 0.75 || v == 0.0) << "unexpected published usage ratio: " << v;
    }
    const std::string exported_text = PrometheusExporter::Expose(*metrics_registry_);
    const std::string never_ok_ratio =
        "kvcm_data_storage_storage_usage_ratio{type=\"file\",unique_name=\"never_ok_store\"} ";
    EXPECT_EQ(std::string::npos, exported_text.find(never_ok_ratio + "1"));
    EXPECT_EQ(std::string::npos, exported_text.find(never_ok_ratio + "-"));

    // Filtering a negative ratio must not suppress the backend health signal.
    // An unavailable backend still exports healthy_status 0; a healthy one
    // continues to export healthy_status 1.
    auto exported_value = [&exported_text](const std::string &metric, const std::string &unique_name) {
        const std::string tag = "unique_name=\"" + unique_name + "\"} ";
        size_t pos = 0;
        while ((pos = exported_text.find(metric + "{", pos)) != std::string::npos) {
            auto line_end = exported_text.find('\n', pos);
            if (line_end == std::string::npos) {
                line_end = exported_text.size();
            }
            const auto tag_pos = exported_text.find(tag, pos);
            if (tag_pos != std::string::npos && tag_pos < line_end) {
                const auto value_begin = tag_pos + tag.size();
                return exported_text.substr(value_begin, line_end - value_begin);
            }
            pos = line_end + 1;
        }
        return std::string{};
    };
    EXPECT_EQ("0", exported_value("kvcm_data_storage_healthy_status", "never_ok_store"));
    EXPECT_EQ("1", exported_value("kvcm_data_storage_healthy_status", "ratio_store"));
}

TEST_F(LocalMetricsReporterTest, FollowerUsageIsAbsentAcrossRolesAndStorageStates) {
    auto backend = std::make_shared<FakeRatioNfsBackend>(metrics_registry_);
    backend->SetOpen(true);
    registry_manager_->data_storage_manager_ = std::make_shared<DataStorageManager>(metrics_registry_);
    registry_manager_->data_storage_manager_->storage_map_.emplace("role_store", backend);

    bool leader = false;
    int role_samples = 0;
    reporter_->SetStorageUsageProvider([&]() {
        ++role_samples;
        return leader;
    });
    const MetricsTags tags{{"type", "file"}, {"unique_name", "role_store"}};
    const auto verify = [&](double expected_ratio) {
        const int previous_queries = backend->usage_queries_;
        const int previous_capacity_queries = backend->capacity_queries_;
        role_samples = 0;
        reporter_->ReportInterval();
        EXPECT_EQ(1, role_samples);
        EXPECT_EQ(previous_queries + (leader ? 1 : 0), backend->usage_queries_);
        EXPECT_EQ(previous_capacity_queries + (leader ? 1 : 0), backend->capacity_queries_);
        if (leader) {
            EXPECT_DOUBLE_EQ(expected_ratio,
                             metrics_registry_->GetGauge("data_storage.storage_usage_ratio", tags).Get());
            EXPECT_DOUBLE_EQ(-1, metrics_registry_->GetGauge("data_storage.total_capacity_bytes", tags).Get());
        } else {
            const auto ratios = metrics_registry_->GetMetricsData("data_storage.storage_usage_ratio");
            EXPECT_TRUE(!ratios || ratios->GetMetricsValues().empty());
            const auto totals = metrics_registry_->GetMetricsData("data_storage.total_capacity_bytes");
            EXPECT_TRUE(!totals || totals->GetMetricsValues().empty());
        }
        EXPECT_DOUBLE_EQ(backend->Available() ? 1.0 : 0.0,
                         metrics_registry_->GetGauge("data_storage.healthy_status", tags).Get());
        EXPECT_DOUBLE_EQ(backend->Writable() ? 1.0 : 0.0,
                         metrics_registry_->GetGauge("data_storage.writable_status", tags).Get());

        // Check the text exposed by /metrics, including connectivity signals.
        const auto output = PrometheusExporter::Expose(*metrics_registry_);
        const std::string labels = "{type=\"file\",unique_name=\"role_store\"} ";
        const auto expect_export = [&](const std::string &metric, const std::string &value) {
            EXPECT_NE(std::string::npos, output.find("kvcm_data_storage_" + metric + labels + value + "\n"));
        };
        if (!leader) {
            EXPECT_EQ(std::string::npos, output.find("kvcm_data_storage_storage_usage_ratio"));
            EXPECT_EQ(std::string::npos, output.find("kvcm_data_storage_total_capacity_bytes"));
        }
        expect_export("healthy_status", backend->Available() ? "1" : "0");
        expect_export("writable_status", backend->Writable() ? "1" : "0");
    };

    // Cold follower, including a failed capacity query and failed health check.
    verify(0.0);
    for (bool available : {false, true}) {
        for (bool writable : {false, true}) {
            backend->SetAvailable(available);
            backend->SetWritable(writable);
            for (double ratio : {-1.0, 0.0, 0.75, 1.0}) {
                SCOPED_TRACE(::testing::Message()
                             << "available=" << available << " writable=" << writable << " ratio=" << ratio);
                // A real full reading must remain visible on the leader.
                leader = true;
                backend->SetUsageRatio(1.0);
                verify(1.0);
                backend->SetUsageRatio(ratio);
                verify(ratio < 0.0 ? 1.0 : ratio);

                // Demotion clears even a retained 100% reading. Repeated
                // follower reports omit capacity independently of backend state.
                leader = false;
                verify(0.0);
                verify(0.0);

                // Promotion resumes normal sampling; unknown usage retains
                // the last published value until a valid reading arrives.
                leader = true;
                verify(ratio < 0.0 ? 0.0 : ratio);
                backend->SetUsageRatio(0.75);
                verify(0.75);
            }
        }
    }
}

TEST_F(LocalMetricsReporterTest, DemotionCleanupRemovesPreviouslyPublishedCapacity) {
    auto backend = std::make_shared<FakeRatioNfsBackend>(metrics_registry_);
    backend->SetOpen(true);
    backend->SetAvailable(true);
    backend->SetUsageRatio(1.0);
    auto manager = std::make_shared<DataStorageManager>(metrics_registry_);
    registry_manager_->data_storage_manager_ = manager;
    manager->storage_map_.emplace("demoted_store", backend);
    bool leader = true;
    reporter_->SetStorageUsageProvider([&]() { return leader; });
    reporter_->ReportInterval();

    const MetricsTags tags{{"type", "file"}, {"unique_name", "demoted_store"}};
    EXPECT_DOUBLE_EQ(1.0, metrics_registry_->GetGauge("data_storage.storage_usage_ratio", tags).Get());
    EXPECT_DOUBLE_EQ(1.0, metrics_registry_->GetGauge("data_storage.healthy_status", tags).Get());
    EXPECT_DOUBLE_EQ(1.0, metrics_registry_->GetGauge("data_storage.writable_status", tags).Get());

    // Server::OnNoLongerLeader closes and removes storage before the next
    // metrics tick. Exercise that real cleanup path, not just a role toggle.
    ASSERT_EQ(EC_OK, manager->DoCleanup());
    ASSERT_TRUE(manager->GetAllStorageNames().empty());
    // A report that still sees leader=true after cleanup must not recreate
    // metrics for the unloaded backend.
    reporter_->ReportInterval();
    leader = false;
    for (int i = 0; i < 2; ++i) {
        reporter_->ReportInterval();
        const auto output = PrometheusExporter::Expose(*metrics_registry_);
        EXPECT_EQ(std::string::npos, output.find("kvcm_data_storage_storage_usage_ratio"));
    }

    // Recovering the same storage on promotion resumes real measurements.
    backend->SetOpen(true);
    backend->SetAvailable(true);
    backend->SetUsageRatio(0.25);
    manager->storage_map_.emplace("demoted_store", backend);
    leader = true;
    reporter_->ReportInterval();
    EXPECT_DOUBLE_EQ(0.25, metrics_registry_->GetGauge("data_storage.storage_usage_ratio", tags).Get());
    EXPECT_DOUBLE_EQ(1.0, metrics_registry_->GetGauge("data_storage.healthy_status", tags).Get());
    EXPECT_DOUBLE_EQ(1.0, metrics_registry_->GetGauge("data_storage.writable_status", tags).Get());
}

TEST_F(LocalMetricsReporterTest, TestReportInterval02) {
    {
        cache_manager_->meta_indexer_manager_ = nullptr;
        EXPECT_NO_FATAL_FAILURE(reporter_->ReportInterval());
    }

    {
        cache_manager_->meta_indexer_manager_ = std::make_shared<MetaIndexerManager>();

        auto midx = std::make_shared<MetaIndexer>();
        midx->key_count_.store(8);
        cache_manager_->meta_indexer_manager_->meta_indexers_.emplace("abc", midx);
        cache_manager_->meta_indexer_manager_->meta_indexers_.emplace("abc2", nullptr);
        EXPECT_NO_FATAL_FAILURE(reporter_->ReportInterval());

        auto p = std::dynamic_pointer_cast<MetaIndexerAccumulativeMetricsCollector>(
            reporter_->metrics_collector_for_MetaIndexerAccumulative_);
        EXPECT_TRUE(p);

        double v;
        GET_METRICS_(p, meta_indexer, total_key_count, v);
        EXPECT_DOUBLE_EQ(8., v);

        GET_METRICS_(p, meta_indexer, total_cache_usage, v);
        EXPECT_DOUBLE_EQ(16., v);
    }
}

TEST_F(LocalMetricsReporterTest, TestReportIntervalCacheManagerMetrics) {
    cache_manager_->meta_indexer_manager_ = std::make_shared<MetaIndexerManager>();
    cache_manager_->write_location_manager_ = std::make_shared<WriteLocationManager>();
    cache_manager_->metrics_recorder_ =
        std::make_shared<CacheManagerMetricsRecorder>(cache_manager_->meta_indexer_manager_,
                                                      cache_manager_->write_location_manager_,
                                                      registry_manager_,
                                                      cache_manager_->metrics_lifecycle());

    RequestContext request_context("test_trace");
    InstanceGroup instance_group;
    instance_group.name_ = "test_group";
    instance_group.set_cache_config(std::make_shared<CacheConfig>());
    instance_group.quota_.capacity_ = 10240;

    registry_manager_->storage_ = std::make_unique<RegistryLocalBackend>();
    ASSERT_EQ(ErrorCode::EC_OK, registry_manager_->storage_->Init({}));
    ASSERT_EQ(ErrorCode::EC_OK, registry_manager_->CreateInstanceGroup(&request_context, instance_group));

    ASSERT_EQ(ErrorCode::EC_OK,
              registry_manager_->RegisterInstance(
                  &request_context, "test_group", "test_instance_id", 8, {LocationSpecInfo("tp0", 1024)}, {}, {}, 0));

    auto meta_indexer_config = std::make_shared<MetaIndexerConfig>();
    ASSERT_EQ(
        ErrorCode::EC_OK,
        cache_manager_->meta_indexer_manager_->CreateMetaIndexer("test_instance_id", meta_indexer_config, {}, nullptr));
    std::shared_ptr<MetaIndexer> meta_indexer =
        cache_manager_->meta_indexer_manager_->GetMetaIndexer("test_instance_id");
    meta_indexer->key_count_.store(5);
    meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 1024 * 5);
    cache_manager_->metrics_recorder_->Start();
    std::this_thread::sleep_for(std::chrono::seconds(6));
    EXPECT_NO_FATAL_FAILURE(reporter_->ReportInterval());
    {
        const auto &vec = reporter_->cache_manager_group_interval_metrics_collectors_.GetMetricsCollectors();
        ASSERT_EQ(1, vec.size());
        auto p = std::dynamic_pointer_cast<CacheManagerGroupMetricsCollector>(vec.at(0));
        EXPECT_TRUE(p);
        double usage_ratio_v;
        GET_METRICS_(p, cache_manager_group, usage_ratio, usage_ratio_v);
        EXPECT_DOUBLE_EQ(0.5, usage_ratio_v);
    }
    {
        const auto &vec = reporter_->cache_manager_instance_interval_metrics_collectors_.GetMetricsCollectors();
        ASSERT_EQ(1, vec.size());
        auto p = std::dynamic_pointer_cast<CacheManagerInstanceMetricsCollector>(vec.at(0));
        EXPECT_TRUE(p);
        double key_count_v, byte_size_v;
        GET_METRICS_(p, cache_manager_instance, key_count, key_count_v);
        GET_METRICS_(p, cache_manager_instance, byte_size, byte_size_v);
        EXPECT_DOUBLE_EQ(5, key_count_v);
        EXPECT_DOUBLE_EQ(5 * 1024, byte_size_v);

        // async_queue metrics should be zero since the default meta backend has no async queues
        double async_max_v, async_avg_v;
        GET_METRICS_(p, cache_manager_instance, async_queue_max_size, async_max_v);
        GET_METRICS_(p, cache_manager_instance, async_queue_avg_size, async_avg_v);
        EXPECT_DOUBLE_EQ(0., async_max_v);
        EXPECT_DOUBLE_EQ(0., async_avg_v);

        // async write stats metrics should be zero since the default meta backend has no async write path
        double flush_key_v, flush_time_v, pipeline_err_v;
        GET_METRICS_(p, cache_manager_instance, async_flush_key_count, flush_key_v);
        GET_METRICS_(p, cache_manager_instance, async_batch_flush_time_us, flush_time_v);
        GET_METRICS_(p, cache_manager_instance, async_pipeline_error_count, pipeline_err_v);
        EXPECT_DOUBLE_EQ(0., flush_key_v);
        EXPECT_DOUBLE_EQ(0., flush_time_v);
        EXPECT_DOUBLE_EQ(0., pipeline_err_v);
    }
}

TEST_F(LocalMetricsReporterTest, DroppedBackupMetricsExposePerInstanceSamplesAndReturnToZero) {
    cache_manager_->meta_indexer_manager_ = std::make_shared<MetaIndexerManager>();
    cache_manager_->write_location_manager_ = std::make_shared<WriteLocationManager>();
    auto recorder = std::make_shared<CacheManagerMetricsRecorder>(cache_manager_->meta_indexer_manager_,
                                                                  cache_manager_->write_location_manager_,
                                                                  registry_manager_,
                                                                  cache_manager_->metrics_lifecycle());
    cache_manager_->metrics_recorder_ = recorder;
    auto &sample = recorder->group_instance_id_metric_map_["drop_group"]["drop_instance"];
    const MetricsTags tags{{"instance_group", "drop_group"}, {"instance_id", "drop_instance"}};

    for (const int64_t dropped_keys : {7, 0}) {
        sample.async_dropped_key_count = dropped_keys;
        reporter_->ReportInterval();
        EXPECT_DOUBLE_EQ(dropped_keys,
                         metrics_registry_->GetGauge("cache_manager_instance.async_dropped_key_count", tags).Get());
        const auto output = PrometheusExporter::Expose(*metrics_registry_);
        const auto series = "kvcm_cache_manager_instance_async_dropped_key_count{instance_group=\"drop_group\","
                            "instance_id=\"drop_instance\"} " +
                            std::to_string(dropped_keys) + "\n";
        EXPECT_NE(output.find(series), std::string::npos) << output;
    }
}

TEST_F(LocalMetricsReporterTest, AsyncFlushMetricsAreIsolatedResetAndRemovedByInstance) {
    cache_manager_->meta_indexer_manager_ = std::make_shared<MetaIndexerManager>();
    cache_manager_->write_location_manager_ = std::make_shared<WriteLocationManager>();
    auto recorder = std::make_shared<CacheManagerMetricsRecorder>(cache_manager_->meta_indexer_manager_,
                                                                  cache_manager_->write_location_manager_,
                                                                  registry_manager_,
                                                                  cache_manager_->metrics_lifecycle());
    cache_manager_->metrics_recorder_ = recorder;
    auto &samples = recorder->group_instance_id_metric_map_["group"];
    samples["a"].async_flush_batch_count = 4;
    samples["a"].async_flush_batch_bytes = 8192;
    samples["a"].async_db_write_time_us = 42;
    samples["b"].async_flush_batch_count = 1;
    samples["b"].async_flush_batch_bytes = 1024;
    samples["b"].async_db_write_time_us = 9;

    const auto expect_sample = [&](const std::string &id, int64_t batches, int64_t bytes, int64_t micros) {
        const auto output = PrometheusExporter::Expose(*metrics_registry_);
        const auto tags = "{instance_group=\"group\",instance_id=\"" + id + "\"} ";
        const auto expect_gauge = [&](const std::string &metric, int64_t value) {
            const auto series = "kvcm_cache_manager_instance_async_" + metric + tags + std::to_string(value) + "\n";
            EXPECT_NE(std::string::npos, output.find(series)) << series;
        };
        expect_gauge("flush_batch_count", batches);
        expect_gauge("flush_batch_bytes", bytes);
        expect_gauge("db_write_time_us", micros);
    };

    reporter_->ReportInterval();
    expect_sample("a", 4, 8192, 42);
    expect_sample("b", 1, 1024, 9);
    samples["a"] = {};
    reporter_->ReportInterval();
    expect_sample("a", 0, 0, 0);
    expect_sample("b", 1, 1024, 9);

    cache_manager_->InvalidateInstanceMetrics("a");
    reporter_->ReportInterval();
    for (const auto *name : {"cache_manager_instance.async_flush_batch_count",
                             "cache_manager_instance.async_flush_batch_bytes",
                             "cache_manager_instance.async_db_write_time_us"}) {
        const auto data = metrics_registry_->GetMetricsData(name);
        ASSERT_NE(nullptr, data);
        EXPECT_EQ(1u, data->GetSize());
    }
    expect_sample("b", 1, 1024, 9);
}

TEST_F(LocalMetricsReporterTest, GroupIndexMetricsReportTheLogicalBudgetAndWriteGate) {
    auto recorder = std::make_shared<CacheManagerMetricsRecorder>(cache_manager_->meta_indexer_manager_,
                                                                  cache_manager_->write_location_manager_,
                                                                  registry_manager_,
                                                                  cache_manager_->metrics_lifecycle());
    cache_manager_->metrics_recorder_ = recorder;
    auto &sample = recorder->group_quota_metric_map_["example"];
    const MetricsTags tags{{"instance_group", "example"}};
    sample.index_capacity_bytes = 1000;
    sample.index_usage_bytes = 910;
    sample.index_write_stopped = true;
    reporter_->ReportInterval();
    EXPECT_DOUBLE_EQ(1000, metrics_registry_->GetGauge("cache_manager_group.index_capacity_bytes", tags).Get());
    EXPECT_DOUBLE_EQ(910, metrics_registry_->GetGauge("cache_manager_group.index_usage_bytes", tags).Get());
    EXPECT_DOUBLE_EQ(1, metrics_registry_->GetGauge("cache_manager_group.index_write_stopped", tags).Get());
    sample.index_write_stopped = false;
    reporter_->ReportInterval();
    EXPECT_DOUBLE_EQ(0, metrics_registry_->GetGauge("cache_manager_group.index_write_stopped", tags).Get());
}

TEST_F(LocalMetricsReporterTest, UnlimitedQuotaMetricsUseReferenceAndExposeUnknownCapacity) {
    cache_manager_->meta_indexer_manager_ = std::make_shared<MetaIndexerManager>();
    cache_manager_->write_location_manager_ = std::make_shared<WriteLocationManager>();
    registry_manager_->storage_ = std::make_unique<RegistryLocalBackend>();
    ASSERT_EQ(EC_OK, registry_manager_->storage_->Init({}));
    RequestContext context("quota_metrics");
    InstanceGroup group;
    group.set_name("quota_group");
    group.set_cache_config(std::make_shared<CacheConfig>());
    const auto dram = DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL;
    const auto ssd = DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD;
    group.set_quota(InstanceGroupQuota(-1, {QuotaConfig(50, dram), QuotaConfig(160, ssd)}));
    ASSERT_EQ(EC_OK, registry_manager_->CreateInstanceGroup(&context, group));
    ASSERT_EQ(EC_OK,
              registry_manager_->RegisterInstance(
                  &context, group.name(), "quota_instance", 8, {LocationSpecInfo("tp0", 1024)}, {}, {}, 0));
    ASSERT_EQ(EC_OK,
              cache_manager_->meta_indexer_manager_->CreateMetaIndexer(
                  "quota_instance", std::make_shared<MetaIndexerConfig>(), {}, nullptr));
    const auto indexer = cache_manager_->meta_indexer_manager_->GetMetaIndexer("quota_instance");
    indexer->SetStorageUsageByType(dram, 20);
    indexer->SetStorageUsageByType(ssd, 80);
    const auto sample = [&]() {
        auto recorder = std::make_shared<CacheManagerMetricsRecorder>(cache_manager_->meta_indexer_manager_,
                                                                      cache_manager_->write_location_manager_,
                                                                      registry_manager_,
                                                                      cache_manager_->metrics_lifecycle());
        cache_manager_->metrics_recorder_ = recorder;
        recorder->Start();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (recorder->group_quota_metric_map().empty() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }
        recorder->Stop();
        reporter_->ReportInterval();
        return !recorder->group_quota_metric_map().empty();
    };
    ASSERT_TRUE(sample());
    const MetricsTags tags{{"instance_group", group.name()}};
    const MetricsTags dram_tags{{"instance_group", group.name()}, {"storage_type", "pace"}};
    const MetricsTags ssd_tags{{"instance_group", group.name()}, {"storage_type", "pace_ssd"}};
    EXPECT_DOUBLE_EQ(210, metrics_registry_->GetGauge("cache_manager_group.reference_capacity", tags).Get());
    EXPECT_NEAR(100.0 / 210, metrics_registry_->GetGauge("cache_manager_group.usage_ratio", tags).Get(), 1e-10);
    EXPECT_DOUBLE_EQ(0, metrics_registry_->GetGauge("cache_manager_group.total_bytes_limit_enabled", tags).Get());
    EXPECT_DOUBLE_EQ(20, metrics_registry_->GetGauge("cache_manager_group_storage.usage_bytes", dram_tags).Get());
    EXPECT_DOUBLE_EQ(0.4, metrics_registry_->GetGauge("cache_manager_group_storage.usage_ratio", dram_tags).Get());
    EXPECT_DOUBLE_EQ(0.5, metrics_registry_->GetGauge("cache_manager_group_storage.usage_ratio", ssd_tags).Get());
    QuotaConfig unknown(0, ssd);
    unknown.set_mode("auto");
    unknown.set_ratio(1.0);
    registry_manager_->instance_group_configs_[group.name()]->set_quota(
        InstanceGroupQuota(-1, {QuotaConfig(50, dram), unknown}));
    ASSERT_TRUE(sample());
    EXPECT_DOUBLE_EQ(-1, metrics_registry_->GetGauge("cache_manager_group.reference_capacity", tags).Get());
    EXPECT_DOUBLE_EQ(0, metrics_registry_->GetGauge("cache_manager_group.usage_ratio", tags).Get());
    EXPECT_DOUBLE_EQ(0, metrics_registry_->GetGauge("cache_manager_group_storage.usage_ratio", ssd_tags).Get());
    EXPECT_DOUBLE_EQ(0.4, metrics_registry_->GetGauge("cache_manager_group_storage.usage_ratio", dram_tags).Get());
    EXPECT_DOUBLE_EQ(-1, metrics_registry_->GetGauge("cache_manager_group_storage.effective_quota", ssd_tags).Get());
    registry_manager_->instance_group_configs_[group.name()]->set_quota(InstanceGroupQuota(-1, {QuotaConfig(0, ssd)}));
    ASSERT_TRUE(sample());
    EXPECT_DOUBLE_EQ(0, metrics_registry_->GetGauge("cache_manager_group.reference_capacity", tags).Get());
    EXPECT_DOUBLE_EQ(0, metrics_registry_->GetGauge("cache_manager_group.usage_ratio", tags).Get());
    EXPECT_DOUBLE_EQ(0, metrics_registry_->GetGauge("cache_manager_group_storage.effective_quota", ssd_tags).Get());
    EXPECT_DOUBLE_EQ(80, metrics_registry_->GetGauge("cache_manager_group_storage.usage_bytes", ssd_tags).Get());
    EXPECT_DOUBLE_EQ(0, metrics_registry_->GetGauge("cache_manager_group_storage.usage_ratio", ssd_tags).Get());
    const std::string reclaimer_counter = "cache_reclaimer.pending_limit_reject_count";
    metrics_registry_->GetCounter(reclaimer_counter, ssd_tags) += 7;
    registry_manager_->instance_group_configs_[group.name()]->set_quota(
        InstanceGroupQuota(-1, {QuotaConfig(50, dram)}));
    ASSERT_TRUE(sample());
    EXPECT_DOUBLE_EQ(2.0, metrics_registry_->GetGauge("cache_manager_group.usage_ratio", tags).Get());
    EXPECT_DOUBLE_EQ(0.4, metrics_registry_->GetGauge("cache_manager_group_storage.usage_ratio", dram_tags).Get());
    const auto metrics = metrics_registry_->GetMetricsData("cache_manager_group_storage.effective_quota");
    ASSERT_NE(nullptr, metrics);
    const auto values = metrics->GetMetricsValues();
    ASSERT_EQ(1u, values.size());
    EXPECT_EQ(dram_tags, values.front().first);
    EXPECT_EQ(7u, metrics_registry_->GetCounter(reclaimer_counter, ssd_tags).Get());
}

TEST_F(LocalMetricsReporterTest, InstanceLocalMetadataMetricsTrackEntriesAndLifecycle) {
    // Exercise real local accounting, including the recorder and Prometheus export.
    stub_.reset(ADDR(MetaIndexer, GetMemUsage));
    cache_manager_->meta_indexer_manager_ = std::make_shared<MetaIndexerManager>();
    cache_manager_->write_location_manager_ = std::make_shared<WriteLocationManager>();
    registry_manager_->storage_ = std::make_unique<RegistryLocalBackend>();
    ASSERT_EQ(EC_OK, registry_manager_->storage_->Init({}));
    RequestContext context("instance_meta_cache_usage");
    for (const auto *group_name : {"group_a", "group_b"}) {
        InstanceGroup group;
        group.name_ = group_name;
        auto cache_config = std::make_shared<CacheConfig>();
        if (group.name_ == "group_a") {
            auto config = std::make_shared<MetaIndexerConfig>();
            config->GetMetaStorageBackendConfig()->SetStorageUri("local://?capacity=16&num_shard_bits=2");
            cache_config->set_meta_indexer_config(config);
        }
        group.set_cache_config(cache_config);
        ASSERT_EQ(EC_OK, registry_manager_->CreateInstanceGroup(&context, group));
    }
    const auto group_a = registry_manager_->GetInstanceGroupConfig("group_a");
    ASSERT_TRUE(group_a);
    const auto budget = group_a->cache_budget();
    ASSERT_TRUE(budget);
    const std::map<std::string, std::string> instance_groups{
        {"small", "group_a"}, {"large", "group_b"}, {"empty", "group_a"}};
    for (const auto &[instance_id, group] : instance_groups) {
        ASSERT_EQ(EC_OK,
                  registry_manager_->RegisterInstance(
                      &context, group, instance_id, 8, {LocationSpecInfo("tp0", 1024)}, {}, {}, 0));
        const auto info = registry_manager_->GetInstanceInfo(&context, instance_id);
        ASSERT_TRUE(info);
        // Keep group_b unbound to exercise live accounting alongside a sampled group.
        const bool sampled = group == "group_a";
        const auto config =
            sampled ? group_a->cache_config()->meta_indexer_config() : std::make_shared<MetaIndexerConfig>();
        ASSERT_TRUE(config);
        ASSERT_EQ(EC_OK, cache_manager_->meta_indexer_manager_->CreateMetaIndexer(
                             instance_id, config, {}, sampled ? info : nullptr));
    }
    std::shared_ptr<MetaIndexer> small = cache_manager_->meta_indexer_manager_->GetMetaIndexer("small");
    std::shared_ptr<MetaIndexer> large = cache_manager_->meta_indexer_manager_->GetMetaIndexer("large");
    const size_t small_bucket_usage = small->GetMemUsage();
    const size_t empty_usage = cache_manager_->meta_indexer_manager_->GetMetaIndexer("empty")->GetMemUsage();
    CacheLocationMapVector locations(1);
    std::shared_ptr<CacheLocation> first_location = std::make_shared<CacheLocation>();
    first_location->set_id("location_a");
    first_location->set_type(DataStorageType::DATA_STORAGE_TYPE_NFS);
    first_location->push_location_spec(LocationSpec("tp0", "uri_a"));
    locations[0].emplace("location_a", first_location);
    PropertyMapVector small_properties{{{"payload", std::string(128, 'a')}}};
    PropertyMapVector large_properties(1, {{"payload", std::string(4096, 'b')}});
    ASSERT_EQ(EC_OK, small->Put(&context, {7}, locations, small_properties).ec);
    std::shared_ptr<CacheLocation> second_location = std::make_shared<CacheLocation>(*first_location);
    second_location->set_id("location_b");
    locations[0].emplace("location_a", first_location);
    locations[0].emplace("location_b", second_location);
    ASSERT_EQ(EC_OK, large->Put(&context, {7}, locations, large_properties).ec);
    EXPECT_EQ(0u, small->GetMemUsage());
    budget->Refresh();
    const auto small_usage = small->GetMemUsage();
    const auto large_usage = large->GetMemUsage();
    ASSERT_GT(small_usage, 0u);
    EXPECT_EQ(small_usage + empty_usage, budget->UsageBytes());
    ASSERT_GT(large_usage, small_usage);

    const auto sample = [&] {
        auto recorder = std::make_shared<CacheManagerMetricsRecorder>(cache_manager_->meta_indexer_manager_,
                                                                      cache_manager_->write_location_manager_,
                                                                      registry_manager_,
                                                                      cache_manager_->metrics_lifecycle());
        cache_manager_->metrics_recorder_ = recorder;
        recorder->Start();
        bool ready = false;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < deadline) {
            const auto snapshot = recorder->group_instance_id_metric_map();
            if (snapshot.count("group_a") && snapshot.at("group_a").size() == 2 && snapshot.count("group_b") &&
                snapshot.at("group_b").size() == 1) {
                ready = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        recorder->Stop();
        reporter_->ReportInterval();
        return ready;
    };
    const auto expect_usage = [&](const std::string &id, size_t expected) {
        const auto output = PrometheusExporter::Expose(*metrics_registry_);
        const auto series = "kvcm_cache_manager_instance_meta_cache_usage{instance_group=\"" + instance_groups.at(id) +
                            "\",instance_id=\"" + id + "\"} " + std::to_string(expected) + "\n";
        EXPECT_NE(output.find(series), std::string::npos) << output;
    };

    ASSERT_TRUE(sample());
    EXPECT_EQ(1u, small->GetLocationCount());
    EXPECT_EQ(2u, large->GetLocationCount());
    EXPECT_DOUBLE_EQ(3, metrics_registry_->GetGauge("meta_indexer.total_location_count").Get());
    EXPECT_DOUBLE_EQ(1,
                     metrics_registry_
                         ->GetGauge("cache_manager_instance.location_count",
                                    {{"instance_group", "group_a"}, {"instance_id", "small"}})
                         .Get());
    EXPECT_DOUBLE_EQ(2,
                     metrics_registry_
                         ->GetGauge("cache_manager_instance.location_count",
                                    {{"instance_group", "group_b"}, {"instance_id", "large"}})
                         .Get());
    expect_usage("small", small_usage);
    expect_usage("large", large_usage);
    expect_usage("empty", empty_usage);
    EXPECT_DOUBLE_EQ(small_usage + large_usage + empty_usage,
                     metrics_registry_->GetGauge("meta_indexer.total_cache_usage").Get());
    // Metadata-only entries consume local memory without consuming data-storage quota.
    EXPECT_DOUBLE_EQ(
        0,
        metrics_registry_
            ->GetGauge("cache_manager_instance.byte_size", {{"instance_group", "group_a"}, {"instance_id", "small"}})
            .Get());

    ASSERT_EQ(EC_OK, small->Delete(&context, {7}).ec);
    // Neither reporter should rescan the shards between group refreshes.
    ASSERT_TRUE(sample());
    expect_usage("small", small_usage);
    const MetricsTags group_tags{{"instance_group", "group_a"}};
    EXPECT_DOUBLE_EQ(small_usage + empty_usage,
                     metrics_registry_->GetGauge("cache_manager_group.index_usage_bytes", group_tags).Get());
    EXPECT_DOUBLE_EQ(small_usage + large_usage + empty_usage,
                     metrics_registry_->GetGauge("meta_indexer.total_cache_usage").Get());
    budget->Refresh();
    ASSERT_TRUE(sample());
    EXPECT_DOUBLE_EQ(small_bucket_usage + empty_usage,
                     metrics_registry_->GetGauge("cache_manager_group.index_usage_bytes", group_tags).Get());
    EXPECT_DOUBLE_EQ(small_bucket_usage + large_usage + empty_usage,
                     metrics_registry_->GetGauge("meta_indexer.total_cache_usage").Get());
    EXPECT_DOUBLE_EQ(2, metrics_registry_->GetGauge("meta_indexer.total_location_count").Get());
    EXPECT_DOUBLE_EQ(0,
                     metrics_registry_
                         ->GetGauge("cache_manager_instance.location_count",
                                    {{"instance_group", "group_a"}, {"instance_id", "small"}})
                         .Get());
    expect_usage("small", small_bucket_usage);
    expect_usage("large", large_usage);
    expect_usage("empty", empty_usage);

    cache_manager_->InvalidateInstanceMetrics("small");
    reporter_->ReportInterval();
    const auto data = metrics_registry_->GetMetricsData("cache_manager_instance.meta_cache_usage");
    ASSERT_NE(nullptr, data);
    EXPECT_EQ(2u, data->GetSize());
    for (const auto &[tags, value] : data->GetMetricsValues()) {
        EXPECT_NE("small", tags.at("instance_id"));
    }
    expect_usage("large", large_usage);
    expect_usage("empty", empty_usage);
    const std::string location_series =
        "kvcm_cache_manager_instance_location_count{instance_group=\"group_b\",instance_id=\"large\"} 2\n";
    EXPECT_NE(PrometheusExporter::Expose(*metrics_registry_).find(location_series), std::string::npos);
    ASSERT_NE(nullptr, metrics_registry_->GetMetricsData("cache_manager_instance.location_count"));
    EXPECT_EQ(2u, metrics_registry_->GetMetricsData("cache_manager_instance.location_count")->GetSize());
}

TEST_F(LocalMetricsReporterTest, TestStorageHealthFailureRecoveryAndClose) {
    auto backend = std::make_shared<NfsBackend>(metrics_registry_);
    backend->SetOpen(true);
    registry_manager_->data_storage_manager_ = std::make_shared<DataStorageManager>(metrics_registry_);
    registry_manager_->data_storage_manager_->storage_map_.emplace("health_transition", backend);
    const auto expect_health = [&](double expected) {
        reporter_->ReportInterval();
        const auto collectors = reporter_->data_storage_interval_metrics_collectors_.GetMetricsCollectors();
        ASSERT_EQ(1u, collectors.size());
        auto collector = std::dynamic_pointer_cast<DataStorageIntervalMetricsCollector>(collectors.front());
        ASSERT_NE(nullptr, collector);
        double value;
        GET_METRICS_(collector, data_storage, healthy_status, value);
        EXPECT_DOUBLE_EQ(expected, value);
    };
    backend->SetAvailable(true);
    expect_health(1.0);
    backend->SetAvailable(false);
    expect_health(0.0);
    backend->SetAvailable(true);
    expect_health(1.0);
    backend->SetOpen(false);
    expect_health(0.0);
}

TEST_F(LocalMetricsReporterTest, TestReportIntervalNodeStatus) {
    auto backend = std::make_shared<NfsBackend>(metrics_registry_);
    backend->SetOpen(true);
    backend->SetAvailable(true);
    registry_manager_->data_storage_manager_ = std::make_shared<DataStorageManager>(metrics_registry_);
    registry_manager_->data_storage_manager_->storage_map_.emplace("node_status", backend);

    const auto is_leader_gauge = [&]() { return metrics_registry_->GetGauge(NodeStatusMetrics::kIsLeaderName).Get(); };
    // no provider installed: the node-level gauges stay unregistered
    reporter_->ReportInterval();
    EXPECT_EQ(nullptr, metrics_registry_->GetMetricsData(NodeStatusMetrics::kIsLeaderName));
    EXPECT_EQ(nullptr, metrics_registry_->GetMetricsData("access_mode"));

    bool leader = false;
    reporter_->SetLeaderStateProvider([&leader]() { return leader; });

    // a follower serves no data plane request even with a healthy backend
    reporter_->ReportInterval();
    EXPECT_DOUBLE_EQ(0.0, is_leader_gauge());
    EXPECT_EQ(nullptr, metrics_registry_->GetMetricsData("access_mode"));

    leader = true;
    reporter_->ReportInterval();
    EXPECT_DOUBLE_EQ(1.0, is_leader_gauge());
    EXPECT_EQ(nullptr, metrics_registry_->GetMetricsData("access_mode"));

    backend->SetAvailable(false);
    reporter_->ReportInterval();
    EXPECT_DOUBLE_EQ(1.0, is_leader_gauge());
    EXPECT_EQ(nullptr, metrics_registry_->GetMetricsData("access_mode"));

    leader = false;
    backend->SetAvailable(true);
    reporter_->ReportInterval();
    EXPECT_DOUBLE_EQ(0.0, is_leader_gauge());
    EXPECT_EQ(nullptr, metrics_registry_->GetMetricsData("access_mode"));

    const auto output = PrometheusExporter::Expose(*metrics_registry_);
    EXPECT_NE(std::string::npos, output.find("kvcm_is_leader 0"));
    EXPECT_EQ(std::string::npos, output.find("kvcm_access_mode"));
}

TEST_F(LocalMetricsReporterTest, DemotionCleanupClearsRemovedBackendHealth) {
    auto backend = std::make_shared<NfsBackend>(metrics_registry_);
    backend->SetOpen(true);
    backend->SetAvailable(true);
    auto manager = std::make_shared<DataStorageManager>(metrics_registry_);
    registry_manager_->data_storage_manager_ = manager;
    manager->storage_map_.emplace("demoted_store", backend);
    bool leader = true;
    reporter_->SetStorageUsageProvider([&]() { return leader; });
    reporter_->ReportInterval();

    const MetricsTags tags{{"type", "file"}, {"unique_name", "demoted_store"}};
    EXPECT_DOUBLE_EQ(1.0, metrics_registry_->GetGauge("data_storage.healthy_status", tags).Get());
    EXPECT_DOUBLE_EQ(1.0, metrics_registry_->GetGauge("data_storage.writable_status", tags).Get());

    // Server::OnNoLongerLeader closes and removes storage before the next
    // metrics tick. Exercise that real cleanup path, not just a role toggle.
    ASSERT_EQ(EC_OK, manager->DoCleanup());
    ASSERT_TRUE(manager->GetAllStorageNames().empty());
    // A report that still sees leader=true after cleanup must not recreate
    // metrics for the unloaded backend.
    reporter_->ReportInterval();
    leader = false;
    for (int i = 0; i < 2; ++i) {
        reporter_->ReportInterval();
        const auto output = PrometheusExporter::Expose(*metrics_registry_);
        for (const auto &name : {"healthy_status", "writable_status"}) {
            EXPECT_EQ(std::string::npos, output.find(std::string("kvcm_data_storage_") + name));
        }
    }

    // Recovering the same storage on promotion resumes real measurements.
    backend->SetOpen(true);
    backend->SetAvailable(true);
    manager->storage_map_.emplace("demoted_store", backend);
    leader = true;
    reporter_->ReportInterval();
    EXPECT_DOUBLE_EQ(1.0, metrics_registry_->GetGauge("data_storage.healthy_status", tags).Get());
    EXPECT_DOUBLE_EQ(1.0, metrics_registry_->GetGauge("data_storage.writable_status", tags).Get());
}

namespace {
class BlockingUsageBackend : public NfsBackend {
public:
    explicit BlockingUsageBackend(std::shared_ptr<MetricsRegistry> registry)
        : NfsBackend(std::move(registry)), release_(released.get_future().share()) {}
    double GetStorageUsageRatio(const std::string &) const override {
        entered.set_value();
        release_.wait();
        return 1.0;
    }
    mutable std::promise<void> entered;
    std::promise<void> released;
    std::shared_future<void> release_;
};
} // namespace

TEST_F(LocalMetricsReporterTest, CleanupDuringCapacitySamplingCannotRecreateUnloadedSeries) {
    auto manager = std::make_shared<DataStorageManager>(metrics_registry_);
    registry_manager_->data_storage_manager_ = manager;
    auto old_backend = std::make_shared<BlockingUsageBackend>(metrics_registry_);
    old_backend->SetOpen(true);
    old_backend->SetAvailable(true);
    manager->storage_map_.emplace("reused_store", old_backend);
    reporter_->SetStorageUsageProvider([] { return true; });
    const MetricsTags tags{{"type", "file"}, {"unique_name", "reused_store"}};
    metrics_registry_->GetGauge("data_storage.storage_usage_ratio", tags) = 1.0;
    auto sampling = std::async(std::launch::async, [&] { reporter_->ReportInterval(); });
    const auto started = old_backend->entered.get_future().wait_for(std::chrono::seconds(2));
    if (started != std::future_status::ready) {
        old_backend->released.set_value();
        FAIL() << "capacity sampling did not start";
    }
    auto cleanup = std::async(std::launch::async, [&] { return registry_manager_->DoCleanup(); });
    const bool cleanup_ready = cleanup.wait_for(std::chrono::seconds(2)) == std::future_status::ready;
    EXPECT_TRUE(cleanup_ready) << "cleanup must not wait for backend capacity I/O";
    if (!cleanup_ready) {
        old_backend->released.set_value();
        cleanup.wait();
        sampling.wait();
        return;
    }
    EXPECT_EQ(EC_OK, cleanup.get());
    EXPECT_EQ(std::string::npos, PrometheusExporter::Expose(*metrics_registry_).find("unique_name=\"reused_store\""));
    auto replacement = std::make_shared<FakeRatioNfsBackend>(metrics_registry_);
    replacement->SetOpen(true);
    replacement->SetAvailable(true);
    replacement->SetUsageRatio(0.25);
    manager->storage_map_.emplace("reused_store", replacement);
    old_backend->released.set_value();
    sampling.get();
    // The old 100% result must not be published for the new backend of the same name.
    EXPECT_EQ(std::string::npos, PrometheusExporter::Expose(*metrics_registry_).find("unique_name=\"reused_store\""));
    reporter_->ReportInterval();
    EXPECT_DOUBLE_EQ(0.25, metrics_registry_->GetGauge("data_storage.storage_usage_ratio", tags).Get());
}

TEST_F(LocalMetricsReporterTest, HeartbeatPublishesZeroAfterSnapshotWithoutChangingItsSample) {
    auto shared =
        std::make_shared<ServiceMetricsCollector>(metrics_registry_, MetricsTags{{"api_name", "ReportEvent"}});
    ASSERT_TRUE(shared->Init());
    std::shared_ptr<ServiceMetricsCollector> snapshot = shared->MakeRequestCollector();
    std::shared_ptr<ServiceMetricsCollector> heartbeat = shared->MakeRequestCollector();
    RequestContext snapshot_context("snapshot-key-count", snapshot);
    snapshot_context.set_status_code(RequestContext::kOkStatusCode);
    RequestContext heartbeat_context("heartbeat-key-count", heartbeat);
    heartbeat_context.set_status_code(RequestContext::kOkStatusCode);
    SET_METRICS_(snapshot, meta_indexer, query_key_count, 3600000.);
    { ServiceCallGuard guard(cache_manager_.get(), &snapshot_context, reporter_.get(), false, {}); }
    EXPECT_DOUBLE_EQ(3600000., shared->get_meta_indexer_query_key_count_metrics());
    { ServiceCallGuard guard(cache_manager_.get(), &heartbeat_context, reporter_.get(), false, {}); }
    EXPECT_DOUBLE_EQ(0., shared->get_meta_indexer_query_key_count_metrics());
    EXPECT_DOUBLE_EQ(3600000., snapshot->get_meta_indexer_query_key_count_metrics());
    EXPECT_EQ(2u, shared->get_service_query_counter_metrics());
}
