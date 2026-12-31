#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "src/master/common/unittest.h"
#include "src/master/config/leader_elector.h"
#include "src/master/config/node_endpoint_info.h"
#include "src/master/metrics/metrics_reporter.h"
#include "src/master/metrics/prometheus_exporter.h"
#include "src/master/service/server.h"
#include "src/master/service/service_request_executor.h"
#include "src/master/service/util/report_event_body_budget.h"

namespace kv_cache_manager {
namespace {

using namespace std::chrono_literals;
using Executor = ServiceRequestExecutor;
using Token = Executor::CompletionToken;
using Result = Executor::SubmitResult;

struct ReportedState {
    double queued;
    double running;
    uint64_t rejected;
    uint64_t discarded;
};

class RecordingReporter final : public MetricsReporter {
public:
    explicit RecordingReporter(std::shared_ptr<MetricsRegistry> registry) : registry_(std::move(registry)) {}

    bool Init(std::shared_ptr<CacheManager>,
              std::shared_ptr<MetricsRegistry>,
              const std::string &,
              const MetricsTags &) override {
        return true;
    }
    void ReportPerQuery(MetricsCollector *, std::optional<bool>) override {}
    std::shared_ptr<MetricsRegistry> GetMetricsRegistry() override { return registry_; }

    void ReportInterval() override {
        std::lock_guard<std::mutex> lock(mutex_);
        reports_.push_back({registry_->GetGauge("service.request_queue_length").Get(),
                            registry_->GetGauge("service.request_running").Get(),
                            registry_->GetCounter("service.request_rejected").Get(),
                            registry_->GetCounter("service.request_discarded").Get()});
        changed_.notify_all();
    }

    bool WaitForReport() {
        std::unique_lock<std::mutex> lock(mutex_);
        return changed_.wait_for(lock, 3s, [&] { return !reports_.empty(); });
    }

    std::vector<ReportedState> Reports() {
        std::lock_guard<std::mutex> lock(mutex_);
        return reports_;
    }

private:
    std::shared_ptr<MetricsRegistry> registry_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::vector<ReportedState> reports_;
};

class WorkerGate {
public:
    void Enter() {
        std::unique_lock<std::mutex> lock(mutex_);
        entered_ = true;
        changed_.notify_all();
        changed_.wait(lock, [&] { return open_; });
    }

    bool WaitForEntry() {
        std::unique_lock<std::mutex> lock(mutex_);
        return changed_.wait_for(lock, 3s, [&] { return entered_; });
    }

    void Open() {
        std::lock_guard<std::mutex> lock(mutex_);
        open_ = true;
        changed_.notify_all();
    }

private:
    std::mutex mutex_;
    std::condition_variable changed_;
    bool entered_ = false;
    bool open_ = false;
};

Executor::Request UnexpectedTask() {
    return {[](Token) { ADD_FAILURE() << "rejected task ran"; },
            [](Token) { ADD_FAILURE() << "rejected task was discarded"; }};
}

class ServerMetricsTest : public TESTBASE {
public:
    void SetUp() override {
        server_.metrics_registry_ = std::make_shared<MetricsRegistry>();
        server_.request_pools_.executor = std::make_shared<Executor>();
        ASSERT_TRUE(server_.request_pools_.executor->Init(1, 1));
        reporter_ = std::make_shared<RecordingReporter>(server_.metrics_registry_);
        server_.metrics_reporter_ = reporter_;
        server_.config_.metrics_report_interval_ms_ = 60000;
        // This fixture exercises executor reporting without a CacheManager.
        server_.config_.redis_health_probe_enabled_ = false;
    }

    void TearDown() override {
        // Always release a blocked worker, including after a fatal assertion.
        gate_.Open();
        server_.Stop();
    }

    void BlockWorker() {
        ASSERT_EQ(Result::kAccepted,
                  server_.request_pools_.executor->TrySubmit(
                      {[this](Token) { gate_.Enter(); }, [](Token) { ADD_FAILURE() << "blocker was discarded"; }}));
        ASSERT_TRUE(gate_.WaitForEntry());
    }

    Server server_;
    WorkerGate gate_;
    std::shared_ptr<RecordingReporter> reporter_;
};

TEST_F(ServerMetricsTest, SplitPoolsReportIndependentDeltasAndStopTogether) {
    auto executor = std::make_shared<Executor>();
    server_.config_.service_worker_queue_capacity_ = 2;
    server_.config_.fast_path_worker_queue_capacity_ = 1;
    ASSERT_TRUE(executor->Init({1, 1, 0}, 2, 1));
    server_.request_pools_ = {executor};
    server_.metrics_reporter_.reset();
    ASSERT_EQ(Result::kAccepted, executor->TrySubmit({[](Token) {}, [](Token) { ADD_FAILURE(); }}, RequestPath::kFast));
    executor->Drain();
    ASSERT_NO_FATAL_FAILURE(BlockWorker());
    EXPECT_TRUE(executor->RejectIfUnavailable(true, RequestPath::kFast).has_value());
    server_.ReportMetrics();
    server_.ReportMetrics();
    auto &registry = *server_.metrics_registry_;
    const MetricsTags normal_tags{{"path", "normal"}};
    const MetricsTags fast_tags{{"path", "fast"}};
    EXPECT_EQ(2, registry.GetGauge("service.request_queue_capacity", normal_tags).Get());
    EXPECT_EQ(1, registry.GetGauge("service.request_queue_capacity", fast_tags).Get());
    EXPECT_EQ(1, registry.GetGauge("service.request_running", normal_tags).Get());
    EXPECT_EQ(0, registry.GetGauge("service.request_running", fast_tags).Get());
    EXPECT_EQ(0u, registry.GetCounter("service.request_rejected", normal_tags).Get());
    EXPECT_EQ(1u, registry.GetCounter("service.request_rejected", fast_tags).Get());
    EXPECT_EQ(1u, registry.GetCounter("service.request_queue_wait_seconds_count", fast_tags).Get());
    EXPECT_EQ(1u, registry.GetCounter("service.request_completed", fast_tags).Get());
    const auto output = PrometheusExporter::Expose(registry, "kvcm", {});
    EXPECT_NE(std::string::npos, output.find("# TYPE kvcm_service_request_queue_wait_seconds histogram\n"));
    EXPECT_NE(std::string::npos, output.find("kvcm_service_request_queue_wait_seconds_count{path=\"fast\"} 1\n"));
    EXPECT_NE(std::string::npos, output.find("kvcm_service_request_queue_wait_seconds_count{path=\"normal\"} 1\n"));
    gate_.Open();
    server_.Stop();
    for (const auto path : {RequestPath::kNormal, RequestPath::kFast}) {
        EXPECT_EQ(0u, executor->GetSnapshot(path).completion_tokens);
        EXPECT_EQ(Result::kClosed, executor->TrySubmit(UnexpectedTask(), path));
    }
}

TEST_F(ServerMetricsTest, StopReportsDiscardsBeforeNextIntervalAndIsIdempotent) {
    ASSERT_NO_FATAL_FAILURE(BlockWorker());
    ASSERT_EQ(Result::kAccepted,
              server_.request_pools_.executor->TrySubmit(
                  {[](Token) { ADD_FAILURE() << "pending task ran during shutdown"; },
                   [this](Token) {
                       // A rejection after the periodic sample must also appear in the final report.
                       EXPECT_EQ(Result::kClosed, server_.request_pools_.executor->TrySubmit(UnexpectedTask()));
                       gate_.Open();
                   }}));
    EXPECT_EQ(Result::kFull, server_.request_pools_.executor->TrySubmit(UnexpectedTask()));
    ASSERT_TRUE(server_.StartMetricsReportThread());
    ASSERT_TRUE(reporter_->WaitForReport());

    // Closing admission discards the queued task and opens the worker gate.
    // Stop must sample again without waiting for the next 60-second interval.
    server_.Stop();
    const auto reports = reporter_->Reports();
    ASSERT_EQ(2u, reports.size());
    EXPECT_EQ(1, reports.front().queued);
    EXPECT_EQ(1, reports.front().running);
    EXPECT_EQ(1u, reports.front().rejected);
    EXPECT_EQ(0u, reports.front().discarded);
    EXPECT_EQ(0, reports.back().queued);
    EXPECT_EQ(0, reports.back().running);
    EXPECT_EQ(2u, reports.back().rejected);
    EXPECT_EQ(1u, reports.back().discarded);
    EXPECT_EQ(1u, server_.metrics_registry_->GetCounter("service.request_discarded").Get());
    const auto wait = server_.request_pools_.executor->GetSnapshot().queue_wait;
    EXPECT_EQ(1u, wait.count); // Rejection and pending discard do not add wait samples.
    EXPECT_EQ(wait.count, server_.metrics_registry_->GetCounter("service.request_queue_wait_seconds_count").Get());
    EXPECT_EQ(wait.sum_us, server_.metrics_registry_->GetCounter("service.request_queue_wait_seconds_sum").Get());

    server_.Stop();
    EXPECT_EQ(2u, reporter_->Reports().size());
}

TEST_F(ServerMetricsTest, QueueWaitHistogramExportsSecondsAndDoesNotCountRepeatedSnapshots) {
    server_.ReportMetrics();
    EXPECT_EQ(0u, server_.metrics_registry_->GetCounter("service.request_queue_wait_seconds_count").Get());
    ASSERT_NO_FATAL_FAILURE(BlockWorker());
    const auto wait = server_.request_pools_.executor->GetSnapshot().queue_wait;
    server_.ReportMetrics();
    server_.ReportMetrics();
    const auto output = PrometheusExporter::Expose(*server_.metrics_registry_, "kvcm", {});
    EXPECT_NE(std::string::npos, output.find("# TYPE kvcm_service_request_queue_wait_seconds histogram\n"));
    EXPECT_NE(std::string::npos, output.find("kvcm_service_request_queue_wait_seconds_count 1\n"));
    EXPECT_NE(std::string::npos, output.find("kvcm_service_request_queue_wait_seconds_bucket{le=\"+Inf\"} 1\n"));
    const std::string prefix = "kvcm_service_request_queue_wait_seconds_sum ";
    const auto offset = output.find(prefix);
    ASSERT_NE(std::string::npos, offset);
    const auto expected_seconds = static_cast<double>(wait.sum_us) / 1e6;
    EXPECT_NEAR(expected_seconds, std::stod(output.substr(offset + prefix.size())), expected_seconds * 1e-5 + 1e-12);
    EXPECT_EQ(wait.sum_us, server_.metrics_registry_->GetCounter("service.request_queue_wait_seconds_sum").Get());
    gate_.Open();
    server_.Stop();
    EXPECT_EQ(1u, server_.metrics_registry_->GetCounter("service.request_queue_wait_seconds_count").Get());
}

TEST_F(ServerMetricsTest, WindowMetricsArePublishedBeforeReporterAndResetWhileIdle) {
    ASSERT_NO_FATAL_FAILURE(BlockWorker());
    server_.ReportMetrics();
    ASSERT_EQ(Result::kAccepted,
              server_.request_pools_.executor->TrySubmit({[](Token) {}, [](Token) { ADD_FAILURE(); }}));
    std::this_thread::sleep_for(20ms);
    server_.ReportMetrics();
    auto registry = server_.metrics_registry_;
    EXPECT_EQ(1, registry->GetGauge("service.request_queue_length").Get());
    EXPECT_EQ(1, registry->GetGauge("service.request_queue_length_max").Get());
    EXPECT_GT(registry->GetGauge("service.request_queue_length_avg").Get(), 0.0);
    EXPECT_EQ(2048, registry->GetGauge("service.request_queue_capacity").Get());
    gate_.Open();
    server_.request_pools_.executor->CloseAdmission(Executor::ShutdownMode::kDrain);
    server_.request_pools_.executor->Drain();
    server_.ReportMetrics();
    EXPECT_EQ(2u, registry->GetCounter("service.request_completed").Get());
    EXPECT_GE(registry->GetGauge("service.request_wait_time_us_max").Get(), 20000);
    EXPECT_GE(registry->GetGauge("service.request_execution_time_us_max").Get(), 20000);
    EXPECT_GE(registry->GetGauge("service.request_execution_time_us_avg").Get(), 10000);
    server_.ReportMetrics();
    EXPECT_EQ(2u, registry->GetCounter("service.request_completed").Get());
    EXPECT_EQ(0, registry->GetGauge("service.request_wait_time_us_max").Get());
    EXPECT_EQ(0, registry->GetGauge("service.request_wait_time_us_avg").Get());
    EXPECT_EQ(0, registry->GetGauge("service.request_execution_time_us_max").Get());
    EXPECT_EQ(0, registry->GetGauge("service.request_execution_time_us_avg").Get());
}

TEST_F(ServerMetricsTest, BodyBudgetRejectionQpsResetsWhileIdle) {
    server_.report_event_body_budget_ = std::make_shared<ReportEventBodyBudget>(8);
    const std::string metric_name = "service.report_event_body_budget_rejected";
    const Gauge qps = server_.metrics_registry_->GetGauge(metric_name);
    const std::string zero_sample = "kvcm_service_report_event_body_budget_rejected 0\n";

    server_.ReportMetrics();
    EXPECT_NE(std::string::npos, PrometheusExporter::Expose(*server_.metrics_registry_, "kvcm", {}).find(zero_sample));

    EXPECT_FALSE(server_.report_event_body_budget_->TryReserve(9));
    EXPECT_FALSE(server_.report_event_body_budget_->TryReserve(9));
    const std::chrono::steady_clock::time_point window_start = std::chrono::steady_clock::now() - 2s;
    server_.last_body_budget_report_ = window_start;
    server_.ReportMetrics();
    const double elapsed = std::chrono::duration<double>(server_.last_body_budget_report_ - window_start).count();
    EXPECT_DOUBLE_EQ(2.0 / elapsed, qps.Get());

    server_.ReportMetrics();
    EXPECT_NE(std::string::npos, PrometheusExporter::Expose(*server_.metrics_registry_, "kvcm", {}).find(zero_sample));
}

TEST_F(ServerMetricsTest, RepeatedSamplesAccumulateOnlyNewCounts) {
    ASSERT_NO_FATAL_FAILURE(BlockWorker());
    ASSERT_EQ(
        Result::kAccepted,
        server_.request_pools_.executor->TrySubmit(
            {[](Token) { ADD_FAILURE() << "pending task ran during shutdown"; }, [this](Token) { gate_.Open(); }}));
    EXPECT_EQ(Result::kFull, server_.request_pools_.executor->TrySubmit(UnexpectedTask()));
    server_.ReportMetrics();
    server_.ReportMetrics();
    EXPECT_EQ(1u, server_.metrics_registry_->GetCounter("service.request_rejected").Get());

    server_.request_pools_.executor->CloseAdmission();
    EXPECT_EQ(Result::kClosed, server_.request_pools_.executor->TrySubmit(UnexpectedTask()));
    server_.request_pools_.executor->Drain();
    server_.ReportMetrics();
    server_.ReportMetrics();
    server_.Stop();
    const auto reports = reporter_->Reports();
    ASSERT_EQ(5u, reports.size());
    for (size_t i = 2; i < reports.size(); ++i) {
        EXPECT_EQ(0, reports[i].queued);
        EXPECT_EQ(0, reports[i].running);
        EXPECT_EQ(2u, reports[i].rejected);
        EXPECT_EQ(1u, reports[i].discarded);
    }
    EXPECT_EQ(2u, server_.metrics_registry_->GetCounter("service.request_rejected").Get());
    EXPECT_EQ(1u, server_.metrics_registry_->GetCounter("service.request_discarded").Get());
}

TEST(ServerMetricsPartialStartupTest, StopWithoutReporterOrExecutorIsSafe) {
    Server empty_server;
    empty_server.Stop();
    empty_server.Stop();

    Server executor_only_server;
    executor_only_server.request_pools_.executor = std::make_shared<Executor>();
    ASSERT_TRUE(executor_only_server.request_pools_.executor->Init(1));
    executor_only_server.Stop();
    executor_only_server.Stop();

    Server reporter_only_server;
    reporter_only_server.metrics_registry_ = std::make_shared<MetricsRegistry>();
    auto reporter = std::make_shared<RecordingReporter>(reporter_only_server.metrics_registry_);
    reporter_only_server.metrics_reporter_ = reporter;
    reporter_only_server.Stop();
    reporter_only_server.Stop();
    EXPECT_EQ(1u, reporter->Reports().size());
}

TEST(ServerLeaderElectorTest, ProcessOwnerIsUniqueAndMatchesDiscovery) {
    std::string previous;
    for (const std::string prefix : {"shared", "shared", ""}) {
        Server server;
        ASSERT_TRUE(server.config_.Parse("", {{"kvcm.coordination.uri", "memory://"},
                                              {"kvcm.service.advertised_host", "127.0.0.1"},
                                              {"kvcm.leader_elector.node_id", prefix}}));
        ASSERT_TRUE(server.config_.Check());
        ASSERT_TRUE(server.CreateLeaderElector());
        EXPECT_EQ(prefix, server.config_.GetLeaderElectorNodeId());
        const auto id = server.leader_elector_->GetSelfNodeID();
        const auto base = prefix.empty() ? "127.0.0.1:" + std::to_string(server.config_.GetServiceAdminHttpPort()) : prefix;
        EXPECT_EQ(0u, id.find(base + "_"));
        EXPECT_EQ(base.size() + 17, id.size());
        EXPECT_NE(previous, id);
        previous = id;
        server.config_.SetServicePorts(12345, 0, 12346, 0);
        ASSERT_TRUE(server.PublishNodeInfo());
        NodeEndpointInfo info;
        ASSERT_EQ(EC_OK, server.leader_elector_->GetNodeInfo(id, info));
        EXPECT_EQ(id, info.node_id());
        EXPECT_EQ("127.0.0.1", info.host());
        EXPECT_EQ(server.config_.GetServiceAdminHttpPort(), info.admin_http_port());
    }
}

TEST(ServerMetricsPartialStartupTest, CreateMetricsReporterPropagatesUnifiedPrefix) {
    Server server;
    ASSERT_TRUE(server.config_.Parse("", {{"kvcm.metrics.prefix", "kvs_master"}}));
    server.metrics_registry_ = std::make_shared<MetricsRegistry>();
    server.CreateMetricsReporter();
    ASSERT_NE(nullptr, server.metrics_reporter_);
    EXPECT_EQ("kvs_master", server.metrics_reporter_->GetMetricsPrefix());
}

} // namespace
} // namespace kv_cache_manager
