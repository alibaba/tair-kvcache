#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "src/master/common/error_code.h"
#include "src/master/common/logger.h"
#include "src/master/config/coordination_backend.h"
#include "src/master/service/restart_lease_file.h"
#include "src/master/service/server_config.h"
#include "src/master/service/service_extension.h"
#include "src/master/service/service_request_executor.h"
#include "src/master/service/worker.h"

namespace grpc {
class Server;
class ServerBuilder;
}

namespace kv_cache_manager {
class AsyncGrpcDispatcher;
class DebugServiceImpl;
class KvMetaServiceImpl;
class AdminServiceImpl;
class MetaServiceImpl;
class CoordinationBackend;
class LeaderElector;
class NodeEndpointInfo;
class RegistryManager;
class InstanceInfo;
class StartupConfig;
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

class MetadataReplicaStore;
class MetadataReplicationBuffer;
class MetadataReplicationController;
enum class MetadataRecoveryFailure;
struct MetadataReplicationOrigin;

// The existing KVCM worker owns the metadata and storage services.
class Server : public Worker {
public:
    ~Server() override;
    bool Init(const ServerConfig &config) override;
    bool Start() override;
    bool Wait() override;
    void Stop() override;

    // Optional host integration. By default Start() owns the gRPC and HTTP listeners.
    // Registering on a host builder leaves gRPC startup and shutdown to the host.
    // Omit admin_builder to serve Admin and Debug on the primary listener.
    // If registration fails or throws, discard the builders and stop this Server.
    bool RegisterGrpcServices(grpc::ServerBuilder &builder, grpc::ServerBuilder *admin_builder = nullptr);
    // Optional server-wide quotas and metrics interceptors. Registration leaves host policy intact.
    void ApplyGrpcOptions(grpc::ServerBuilder &builder, grpc::ServerBuilder *admin_builder = nullptr) const;
    // After binding, supply the selected ports if they differ from the configuration (e.g. :0).
    bool SetBoundGrpcPorts(int rpc_port, int admin_port = 0);
    // Optional for hosts, at most once after Init() and before Start(). Serialize all startup calls.
    bool StartHttpServer();
    // Withdraw leadership before the host shuts down its listeners, then call Stop() to drain.
    void BeginShutdown();

    // Register non-null extensions before Init(), serialized with other startup calls.
    bool AddServiceExtension(std::unique_ptr<ServiceExtension> extension);
    int GetRpcListeningPort() const { return rpc_listening_port_; }
    uint16_t GetHttpListeningPort() const;

    // Shared metrics registry (valid after Init); for post-hoc injection into
    // process-scoped host services.
    std::shared_ptr<MetricsRegistry> GetMetricsRegistry() const { return metrics_registry_; }
    // For discovery adapters. This grants no leadership or write access.
    bool ReadReady() const noexcept;

private:
    bool CanStart() const { return startup_phase_ != StartupPhase::kInactive && !stop_; }
    bool InitRequestExecutor();
    bool StartRpcServer();
    bool StartHttpListeners();
    void CreateMetricsReporter();
    bool StartMetricsReportThread();
    void ReportMetrics(bool final_snapshot = false);
    void ReportMetadataRole();
    void ReportMetadataMetrics();
    void CreateAndRegisterEventPublisher();
    void RegisterEventPublishers(const std::shared_ptr<EventManager> &event_manager);
    bool CreateLeaderElector();
    bool PublishNodeInfo();
    void ReleaseRestartedMetadataLease(const std::string &key);
    bool InitMetadataReplication();
    bool StartMetadataReplication();
    bool PromoteMetadataPrimary();
    ErrorCode HandoffMetadataPrimary(std::string &message);
    bool StartMetadataRoleMonitor();
    uint64_t StandbyReadGeneration() const noexcept;
    void RefreshMetadataRole();
    bool GetAppliedCount(const std::vector<MetadataReplicationOrigin> &origins, uint64_t &applied) const;
    bool PreferMetadataCandidate() const;
    void CheckStalledPrimary(uint64_t epoch, const CoordinationBackend::ReplicaReady &roster);
    bool CheckMetadataBootstrap(StartupConfig &startup, bool &resume);
    bool ValidateReplicationStream(const MetadataReplicationOrigin &origin) const;
    bool ValidateMetadataHandoff(const MetadataReplicationOrigin &origin);
    bool IsHotActivationHistoryCompatible(const MetadataReplicationOrigin &origin,
                                          const std::string &owner,
                                          uint64_t previous_epoch,
                                          const std::string &payload,
                                          uint64_t current_epoch) const;
    ErrorCode GetReadyMetadataNode(NodeEndpointInfo &node_info);
    bool ValidateReplicationSource(const MetadataReplicationOrigin &origin);
    bool ValidateRecoverySource(const MetadataReplicationOrigin &origin);
    void ConfigureMetadataRecovery();
    void RefreshMetadataRecovery();
    void TryRecoverMetadata();
    bool PauseMetadataCampaignForRecovery();
    bool RefreshRecoveryRegistry();
    MetadataRecoveryFailure RecoverLocalMetadata(const std::string &owner,
                                                 uint64_t epoch,
                                                 const std::string &payload,
                                                 const std::string &standby);
    bool IsSelectedCopy(const MetadataReplicationOrigin &origin, const std::string &standby, bool local) const;
    std::string ReplicaMemoryBarrier(const std::vector<MetadataReplicationOrigin> &origins) const;
    // AdoptHotReplica transfers the store to the cache manager. Save its frozen
    // positions with the identity so a failed publication can retry without rereading the store.
    struct AdoptedReplica {
        std::vector<MetadataReplicationOrigin> origins;
        CoordinationBackend::ReplicaActivation activation;
    };
    // In the interval between rebinding the receiver and a successful roster update,
    // only the previous roster identity is electable. Never compare different histories.
    struct InheritedReplica {
        CoordinationBackend::ReplicaFallback::Origin source;
        CoordinationBackend::ReplicaMember member;
        uint64_t applied = 0;
    };
    std::shared_ptr<const InheritedReplica> inherited_replica_;
    bool CanRetainMetadataReplica(const std::vector<MetadataReplicationOrigin> &origins) const;
    bool ResolveParkedReplica(bool complete);
    bool RebindMetadataReplica(const std::vector<MetadataReplicationOrigin> &copies,
                               const CoordinationBackend::ReplicaReady &ready,
                               const std::vector<std::string> &retired = {},
                               const std::map<std::string, std::shared_ptr<const InstanceInfo>> &deleting = {});
    bool MatchesReplicaFallback(const std::vector<MetadataReplicationOrigin> &origins,
                                const CoordinationBackend::ReplicaReady &ready,
                                const AdoptedReplica *adopted = nullptr) const;
    ErrorCode ReadMetadataReady(bool live,
                                std::string &owner,
                                uint64_t &epoch,
                                std::string &payload,
                                int64_t *ttl = nullptr,
                                std::string *standby = nullptr,
                                CoordinationBackend::ReplicaReady *replica = nullptr,
                                bool local_recovery = false);
    void RefreshReplicaRoster(uint64_t epoch, const CoordinationBackend::ReplicaReady &ready);
    ErrorCode AuthorizeReplicationBootstrap(const std::string &source_id, uint64_t epoch);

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
    std::atomic<bool> stopped_{false};
    enum class StartupPhase {
        kInactive,
        kInitialized,
        kHttpReady
    };
    StartupPhase startup_phase_ = StartupPhase::kInactive;
    bool separate_admin_ = false;
    std::string advertised_host_;
    ServerConfig config_;
    std::shared_ptr<ServiceRequestExecutor> request_executor_;
    // Declared before rpc_server_ and HTTP services so transport objects are
    // destroyed before extension-owned gRPC/HTTP adapters.
    std::vector<std::unique_ptr<ServiceExtension>> service_extensions_;
    size_t initialized_extension_count_ = 0;
    size_t started_extension_count_ = 0;
    std::shared_ptr<std::atomic<bool>> extensions_ready_ = std::make_shared<std::atomic<bool>>(false);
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

    RestartLeaseFile restart_lease_file_;
    std::atomic<int64_t> restart_campaign_after_us_{0};
    std::shared_ptr<RegistryManager> registry_manager_;
    std::shared_ptr<CacheManager> cache_manager_;
    std::shared_ptr<KvMetaManager> kv_meta_manager_;
    std::shared_ptr<MetadataReplicaStore> metadata_replica_store_;
    std::shared_ptr<MetadataReplicationBuffer> metadata_replication_buffer_;
    std::shared_ptr<MetadataReplicationController> metadata_replication_;
    std::string replication_lock_key_;
    enum class MetadataRole {
        kPreparing,
        kHotStandby,
        kPromoting,
        kServing,
        kNeedsRecovery
    };
    struct MetadataAuthority {
        std::string source_id;
        std::string history_id;
        std::string standby_id;
        uint64_t epoch = 0;
        int64_t deadline_us = 0;
    };
    std::atomic<MetadataRole> metadata_role_{MetadataRole::kPreparing};
    struct MetadataMetricSeries;
    std::shared_ptr<MetadataMetricSeries> metadata_metric_series_;
    struct LeadershipMetrics;
    std::shared_ptr<LeadershipMetrics> leadership_metrics_;
    void ObserveMetadataEpoch(uint64_t epoch, bool ready) noexcept;
    std::atomic<bool> metadata_bound_source_{false};
    std::atomic<bool> metadata_campaign_eligible_{false};
    std::atomic<uint64_t> metadata_read_generation_{0};
    std::atomic<int64_t> metadata_read_deadline_us_{0};
    // Only the role monitor accesses the identity behind the last standby read grant.
    std::shared_ptr<const MetadataAuthority> metadata_read_authority_;
    std::atomic<bool> metadata_ever_served_{false};
    std::atomic<bool> metadata_retry_adopted_{false};
    std::shared_ptr<const AdoptedReplica> metadata_adopted_replica_;
    std::shared_ptr<const MetadataAuthority> metadata_authority_;
    std::shared_ptr<LoopThread> metadata_role_thread_;
    std::shared_ptr<LoopThread> metadata_recovery_thread_;
    std::mutex metadata_recovery_mutex_;
    bool metadata_capacity_blocked_ = false; // Protected by metadata_recovery_mutex_.
    std::atomic<bool> metadata_role_refresh_pending_{false};
    std::atomic<bool> metadata_recovery_loading_{false};
    std::atomic<bool> metadata_local_recovered_{false};
    // A restored fallback can only campaign against its original roster. It has no live receiver.
    std::atomic<bool> metadata_frozen_fallback_{false};
    std::atomic<bool> metadata_recovery_attempt_active_{false};
    std::atomic<uint64_t> metadata_recovery_source_epoch_{0};
    std::atomic<bool> metadata_cleanup_required_{false};
    std::chrono::steady_clock::time_point metadata_next_recovery_;
    std::chrono::steady_clock::time_point metadata_no_ready_since_;
    std::mutex metadata_background_mutex_;
    uint64_t metadata_background_epoch_ = 0;
    std::mutex metadata_handoff_mutex_;
    std::shared_ptr<std::atomic<bool>> metadata_background_paused_ = std::make_shared<std::atomic<bool>>(false);
    std::string metadata_history_id_;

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
