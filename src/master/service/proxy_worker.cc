#include "src/master/service/proxy_worker.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <unistd.h>

#include "src/master/common/logger.h"
#include "src/master/common/loop_thread.h"
#include "src/master/common/net_util.h"
#include "src/master/metrics/metrics_registry.h"
#include "src/master/metrics/metrics_reporter_factory.h"
#include "src/master/protocol/protobuf/proxy_control_service.grpc.pb.h"
#include "src/master/routing/routing_table.h"
#include "src/master/service/grpc_service/grpc_server_options.h"
#include "src/master/service/grpc_service/meta_service_grpc.h"
#include "src/master/service/http_service/meta_service_http.h"
#include "src/master/service/proxy/meta_forwarder.h"
#include "src/master/service/server_config.h"
#include "src/master/service/service_request_executor.h"
#include "src/master/service/util/report_event_body_budget.h"

namespace kv_cache_manager {
namespace {
constexpr auto kReplicaLease = std::chrono::seconds(10);

class ProxyMetaServiceHttp final : public MetaServiceHttp {
public:
    using MetaServiceHttp::MetaServiceHttp;

    void RegisterHealthHandler(const std::atomic<bool> &healthy) {
        RegisterGetHandler("/api/healthy",
                           [state = &healthy](coro_http::coro_http_request &, coro_http::coro_http_response &response)
                               -> async_simple::coro::Lazy<void> {
                               response.add_header("Content-Type", "application/json");
                               if (state->load()) {
                                   response.set_status_and_content(coro_http::status_type::ok, R"({"status":"OK"})");
                               } else {
                                   response.set_status_and_content(coro_http::status_type::service_unavailable,
                                                                   R"({"status":"NOT_READY"})");
                               }
                               co_return;
                           });
    }
};

class ProxyControl final : public proto::proxy::ProxyControlService::Service {
public:
    explicit ProxyControl(RoutingTable &routes) : routes_(routes) {}

    grpc::Status ReportReplica(grpc::ServerContext *context,
                               const proto::proxy::ReplicaReport *report,
                               proto::proxy::ReportAck *) override {
        const auto &target = report->target();
        if (context->IsCancelled() || context->deadline() <= std::chrono::system_clock::now()) {
            return {grpc::StatusCode::DEADLINE_EXCEEDED, "registration expired"};
        }
        if (report->process_id().empty() || report->grpc_endpoint().empty() || !report->sequence() ||
            target.role_case() != proto::proxy::PartitionTarget::kPartition ||
            target.partition() >= report->partition_count()) {
            return {grpc::StatusCode::INVALID_ARGUMENT, "invalid replica registration"};
        }
        const auto now = RoutingTable::Clock::now();
        routes_.Expire(now, kReplicaLease);
        if (!routes_.Report({target.partition(),
                             report->process_id(),
                             report->partition_count(),
                             report->sequence(),
                             report->grpc_endpoint(),
                             report->serving_leader(),
                             report->leader_epoch()},
                            now)) {
            return {grpc::StatusCode::FAILED_PRECONDITION, "obsolete replica report"};
        }
        if (routes_.HasCountConflict(now, kReplicaLease)) {
            KVCM_INTERVAL_LOG_WARN(10, "conflicting partition counts reported to proxy");
        }
        return grpc::Status::OK;
    }

private:
    RoutingTable &routes_;
};

// Runs only on the snapshot thread. Filenames sort by sampling time.
class SnapshotRecorder {
public:
    SnapshotRecorder(RoutingTable &routes, int port)
        : routes_(routes), directory_(std::filesystem::path("logs") / ("proxy-routes-" + std::to_string(port))) {}

    void Sample() {
        namespace fs = std::filesystem;
        const auto snapshot = routes_.Snapshot(RoutingTable::Clock::now(), kReplicaLease);
        if (snapshot == previous_) {
            return;
        }
        const auto staging = directory_ / ".snapshot.tmp";
        try {
            fs::create_directories(directory_);
            const auto micros = std::chrono::duration_cast<std::chrono::microseconds>(
                                    std::chrono::system_clock::now().time_since_epoch())
                                    .count();
            const auto name = std::to_string(micros) + "-" + std::to_string(getpid());
            std::ofstream file(staging);
            file.exceptions(std::ios::failbit | std::ios::badbit);
            file << snapshot << '\n';
            file.close();
            fs::rename(staging, directory_ / (name + ".json"));
            previous_ = snapshot;
            std::vector<fs::path> files;
            for (const auto &entry : fs::directory_iterator(directory_)) {
                if (entry.path().extension() == ".json") {
                    files.push_back(entry.path());
                }
            }
            std::sort(files.begin(), files.end());
            constexpr size_t retention = 5;
            for (size_t i = retention; i < files.size(); ++i) {
                fs::remove(files[i - retention]);
            }
        } catch (const std::exception &error) {
            std::error_code ignored;
            fs::remove(staging, ignored);
            KVCM_LOG_WARN("cannot record proxy route snapshot: %s", error.what());
        }
    }

private:
    RoutingTable &routes_;
    std::filesystem::path directory_;
    std::string previous_;
};
} // namespace

struct ProxyWorker::Runtime {
    ServerConfig config;
    RoutingTable routes{std::make_shared<HashBucketPolicy>()};
    std::shared_ptr<MetricsRegistry> metrics = std::make_shared<MetricsRegistry>();
    std::shared_ptr<MetricsReporter> reporter;
    std::shared_ptr<ServiceRequestExecutor> executor = std::make_shared<ServiceRequestExecutor>();
    std::shared_ptr<MetaForwarder> forwarder;
    std::unique_ptr<ProxyControl> control;
    std::unique_ptr<MetaServiceGRpc> grpc_meta;
    std::atomic<bool> healthy{false};
    std::unique_ptr<ProxyMetaServiceHttp> http_meta;
    std::shared_ptr<LoopThread> body_budget_sampler;
    std::unique_ptr<grpc::Server> public_server;
    std::shared_ptr<LoopThread> snapshot_thread;
    bool http_started = false;
};

ProxyWorker::ProxyWorker() : runtime_(std::make_unique<Runtime>()) {}
ProxyWorker::~ProxyWorker() = default;

bool ProxyWorker::Init(const ServerConfig &config) {
    auto &r = *runtime_;
    r.config = config;
    if (!r.config.Check() || config.GetServiceRpcPort() <= 0 || config.GetServiceRpcPort() > 65535 ||
        config.GetServiceHttpPort() <= 0 || config.GetServiceHttpPort() > 65535 ||
        config.GetServiceRpcPort() == config.GetServiceHttpPort()) {
        KVCM_LOG_ERROR("proxy requires distinct public RPC/HTTP ports");
        return false;
    }
    proto::meta::MetaNodeEndpoint self;
    MetricsReporterFactory factory;
    factory.Init(nullptr, r.metrics);
    r.reporter = factory.Create(
        r.config.metrics_reporter_type(), r.config.metrics_reporter_config(), r.config.metrics_common_tags());
    if (!r.reporter) {
        return false;
    }
    self.set_host(config.GetAdvertisedHost().empty() ? NetUtil::GetLocalIp() : config.GetAdvertisedHost());
    self.set_meta_rpc_port(config.GetServiceRpcPort());
    self.set_meta_http_port(config.GetServiceHttpPort());
    self.set_node_id(self.host() + ":" + std::to_string(self.meta_rpc_port()));
    r.forwarder =
        std::make_shared<MetaForwarder>(r.routes, self, kReplicaLease, config.GetServiceWorkerQueueCapacity());
    r.control = std::make_unique<ProxyControl>(r.routes);
    r.grpc_meta = std::make_unique<MetaServiceGRpc>(r.metrics, nullptr, nullptr, r.executor);
    r.grpc_meta->SetForwarder(r.forwarder);
    const auto configured_budget = config.GetHttpReportEventBodyBudgetBytes();
    auto body_budget = std::make_shared<ReportEventBodyBudget>(configured_budget);
    if (configured_budget == 0) {
        r.body_budget_sampler = LoopThread::CreateLoopThread(
            [body_budget] { body_budget->Refresh(); }, ReportEventBodyBudget::kSampleIntervalUs, "proxy-body-budget");
        if (!r.body_budget_sampler) {
            return false;
        }
    }
    r.http_meta =
        std::make_unique<ProxyMetaServiceHttp>(r.metrics, nullptr, nullptr, r.executor, nullptr, body_budget, nullptr);
    r.http_meta->SetForwarder(r.forwarder);
    r.http_meta->RegisterHandler();
    r.http_meta->RegisterHealthHandler(r.healthy);
    return true;
}

bool ProxyWorker::Start() {
    auto &r = *runtime_;
    if (!r.executor->Init(r.config.ResolveServiceWorkerThreadNum(std::thread::hardware_concurrency()),
                          r.config.GetServiceWorkerQueueCapacity())) {
        return false;
    }
    grpc::ServerBuilder builder;
    builder.SetMaxReceiveMessageSize(kMetaGrpcMaxReceiveMessageBytes);
    builder.AddChannelArgument(GRPC_ARG_ALLOW_REUSEPORT, 0);
    ConfigureGrpcServer(builder,
                        r.config.GetServiceGrpcMaxThreads(),
                        r.config.GetServiceGrpcMemoryQuotaBytes(),
                        "proxy",
                        r.metrics,
                        r.reporter);
    builder.AddListeningPort("0.0.0.0:" + std::to_string(r.config.GetServiceRpcPort()),
                             grpc::InsecureServerCredentials());
    builder.RegisterService(r.control.get());
    builder.RegisterService(r.grpc_meta.get());
    const auto grpc_cq_thread_num = r.config.ResolveServiceGrpcCqThreadNum(std::thread::hardware_concurrency());
    KVCM_LOG_INFO("Proxy gRPC server grpc_cq_thread_num=%u (configured=%u)",
                  grpc_cq_thread_num,
                  r.config.GetServiceGrpcCqThreadNum());
    if (!r.grpc_meta->PrepareCompletionQueue(builder, grpc_cq_thread_num)) {
        return false;
    }
    r.public_server = builder.BuildAndStart();
    if (!r.public_server) {
        return false;
    }
    r.grpc_meta->StartAccepting();
    const auto io_thread_num = r.config.ResolveServiceIoThreadNum(std::thread::hardware_concurrency());
    KVCM_LOG_INFO("Proxy HTTP server io_thread_num=%u (configured=%d)", io_thread_num, r.config.GetServiceIoThreadNum());
    r.http_started = r.http_meta->StartListening(r.config.GetServiceHttpPort(), io_thread_num);
    if (!r.http_started) {
        return false;
    }
    auto recorder = std::make_shared<SnapshotRecorder>(r.routes, r.config.GetServiceRpcPort());
    r.snapshot_thread = LoopThread::CreateLoopThread([recorder] { recorder->Sample(); }, 2000000, "proxy-snapshot");
    r.healthy.store(r.snapshot_thread != nullptr);
    return r.snapshot_thread != nullptr;
}

void ProxyWorker::Stop() {
    auto &r = *runtime_;
    r.healthy.store(false);
    if (r.body_budget_sampler) {
        r.body_budget_sampler->Stop();
    }
    if (r.snapshot_thread) {
        r.snapshot_thread->Stop();
    }
    if (r.grpc_meta) {
        r.grpc_meta->StopAccepting();
    }
    r.executor->CloseAdmission(ServiceRequestExecutor::ShutdownMode::kDiscardPending);
    if (r.forwarder) {
        r.forwarder->Close();
    }
    if (r.public_server) {
        r.public_server->Shutdown(std::chrono::system_clock::now());
    }
    r.executor->Drain();
    if (r.http_started) {
        r.http_meta->Stop();
    }
    if (r.grpc_meta) {
        r.grpc_meta->WaitForCalls();
        r.grpc_meta->ShutdownCompletionQueueAndJoin();
    }
    r.executor->Join();
}

bool ProxyWorker::Wait() { return !runtime_->http_started || runtime_->http_meta->WaitForExit(); }
} // namespace kv_cache_manager
