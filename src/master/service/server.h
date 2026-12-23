#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "src/master/common/error_code.h"
#include "src/master/common/logger.h"
#include "src/master/service/server_config.h"
#include "src/master/service/service_extension.h"
#include "src/master/service/service_request_executor.h"
#include "src/master/service/worker.h"

namespace grpc {
class Server;
}

namespace kv_cache_manager {
class AsyncGrpcDispatcher;
class DebugServiceImpl;
class KvMetaServiceImpl;
class AdminServiceImpl;
class MetaServiceImpl;
class CoordinationBackend;
class LeaderElector;
class RegistryManager;
class CacheManager;
class EventManager;

class KvMetaManager;

class MetaServiceGRpc;
class AdminServiceGRpc;
class DebugServiceGRpc;
class OptimizerEventServiceGRpc;

class KvMetaServiceGRpc;
class MetaServiceHttp;
class AdminServiceHttp;
class DebugServiceHttp;
class MetricsRegistry;
class MetricsReporter;
class MetricsReporterFactory;
class RedisHealthMetrics;
class CoordinationRedisHealthMetrics;
struct MetricsLifecycle;
class LoopThread;
class ReportEventBodyBudget;

// The existing KVCM worker owns the metadata and storage services.
class Server : public Worker {
public:
    ~Server() override;
    bool Init(const ServerConfig &config) override;
    bool Start() override;
    bool Wait() override;
    void Stop() override;

    void AddServiceExtension(std::unique_ptr<ServiceExtension> extension);
    int GetRpcListeningPort() const { return rpc_listening_port_; }
    uint16_t GetHttpListeningPort() const;

    // Shared metrics registry (valid after Init); for post-hoc injection into
    // process-scoped host services.
    std::shared_ptr<MetricsRegistry> GetMetricsRegistry() const { return metrics_registry_; }

private:
    bool StartRpcServer();
    bool StartSeparateAdminRpcServer();
    bool StartHttpServer();
    void CreateMetricsReporter();
    bool StartMetricsReportThread();
    void ReportMetrics(bool final_snapshot = false);
    void CreateAndRegisterEventPublisher();
    void RegisterEventPublishers(const std::shared_ptr<EventManager> &event_manager);
    bool CreateLeaderElector();

    void OnNoLongerLeader();

protected:
    virtual std::shared_ptr<CoordinationBackend>
    CreateCoordination(const ServerConfig &, const std::string &host, std::string &node_id);
    virtual void ConfigurePromotion();
    virtual bool StartElection();
    virtual void StopElection();
    virtual void ConfigureIngress(MetaServiceGRpc &) {}
    virtual void ConfigureIngress(MetaServiceHttp &, AdminServiceHttp &) {}
    bool OnBecomeLeader();
    bool Stopping() const { return stop_.load(); }
    const std::string kLeaderLockKey = "_TAIR_KVCM_LEADER_KEY";

    std::shared_ptr<CoordinationBackend> coordination_backend_;
    std::shared_ptr<LeaderElector> leader_elector_;

private:
    std::atomic<bool> stop_{false};
    ServerConfig config_;
    std::shared_ptr<ServiceRequestExecutor> request_executor_;
    // Declared before rpc_server_ and HTTP services so transport objects are
    // destroyed before extension-owned gRPC/HTTP adapters.
    std::vector<std::unique_ptr<ServiceExtension>> service_extensions_;
    std::shared_ptr<ReportEventBodyBudget> report_event_body_budget_;
    std::shared_ptr<LoopThread> report_event_body_budget_thread_;
    std::shared_ptr<MetaServiceImpl> meta_impl_;
    std::shared_ptr<AdminServiceImpl> admin_impl_;
    std::shared_ptr<DebugServiceImpl> debug_impl_;
    std::shared_ptr<KvMetaServiceImpl> kv_meta_impl_;
    std::shared_ptr<MetaServiceGRpc> meta_service_;
    std::shared_ptr<AdminServiceGRpc> admin_service_;
    std::shared_ptr<DebugServiceGRpc> debug_service_;
    std::shared_ptr<OptimizerEventServiceGRpc> optimizer_event_service_;

    std::shared_ptr<KvMetaServiceGRpc> kv_meta_service_;
    std::shared_ptr<AsyncGrpcDispatcher> grpc_dispatcher_;
    std::shared_ptr<grpc::Server> rpc_server_;
    int rpc_listening_port_ = 0;
    std::shared_ptr<grpc::Server> admin_rpc_server_;
    std::shared_ptr<MetaServiceHttp> meta_http_service_;
    std::shared_ptr<AdminServiceHttp> admin_http_service_;
    std::shared_ptr<DebugServiceHttp> debug_http_service_;

    std::shared_ptr<RegistryManager> registry_manager_;
    std::shared_ptr<CacheManager> cache_manager_;
    std::shared_ptr<KvMetaManager> kv_meta_manager_;

    std::shared_ptr<MetricsRegistry> metrics_registry_;
    std::shared_ptr<MetricsLifecycle> metrics_lifecycle_;
    std::shared_ptr<LoopThread> role_state_metrics_thread_;
    std::shared_ptr<MetricsReporterFactory> metrics_reporter_factory_;
    std::shared_ptr<MetricsReporter> metrics_reporter_;
    std::shared_ptr<LoopThread> metrics_report_thread_;
    std::shared_ptr<RedisHealthMetrics> redis_health_metrics_;
    std::shared_ptr<LoopThread> redis_health_thread_;
    std::shared_ptr<CoordinationRedisHealthMetrics> coordination_redis_health_metrics_;
    std::shared_ptr<LoopThread> coordination_redis_health_thread_;
    // Accessed by the report thread, then by Stop after that thread is joined.
    std::chrono::steady_clock::time_point last_body_budget_report_;
    uint64_t last_request_rejected_ = 0;
    uint64_t last_request_discarded_ = 0;
    ServiceRequestExecutor::QueueWaitStats last_queue_wait_;
};
} // namespace kv_cache_manager
