#include "src/master/service/server.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <grpcpp/grpcpp.h>
#include <system_error>
#include <thread>
#include <vector>

#include "src/master/common/build_version.h"
#include "src/master/common/loop_thread.h"
#include "src/master/common/net_util.h"
#include "src/master/common/string_util.h"
#include "src/master/common/timestamp_util.h"
#include "src/master/config/coordination_backend.h"
#include "src/master/config/coordination_backend_factory.h"
#include "src/master/config/coordination_memory_backend.h"
#include "src/master/config/coordination_redis_backend.h"
#include "src/master/config/leader_elector.h"
#include "src/master/config/node_endpoint_info.h"
#include "src/master/config/registry_manager.h"
#include "src/master/event/event_manager.h"
#include "src/master/event/event_publishers_config.h"
#include "src/master/event/log_event_publisher.h"
#include "src/master/event/optimizer_event_publisher.h"
#include "src/master/event/optimizer_stream/subscription_event_sink.h"
#include "src/master/manager/cache_manager.h"
#include "src/master/manager/kv_meta_manager.h"
#include "src/master/meta/common.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/meta_indexer_manager.h"
#include "src/master/meta/metadata_replica_store.h"
#include "src/master/meta/metadata_replication.h"
#include "src/master/metrics/metrics_lifecycle.h"
#include "src/master/metrics/metrics_registry.h"
#include "src/master/metrics/metrics_reporter.h"
#include "src/master/metrics/metrics_reporter_factory.h"
#include "src/master/metrics/node_status_metrics.h"
#include "src/master/metrics/redis_health_metrics.h"
#include "src/master/service/admin_service_impl.h"
#include "src/master/service/command_line.h"
#include "src/master/service/debug_service_impl.h"
#include "src/master/service/grpc_service/admin_service_grpc.h"
#include "src/master/service/grpc_service/async_grpc_dispatcher.h"
#include "src/master/service/grpc_service/debug_service_grpc.h"
#include "src/master/service/grpc_service/grpc_server_options.h"
#include "src/master/service/grpc_service/kv_meta_service_grpc.h"
#include "src/master/service/grpc_service/meta_service_grpc.h"
#include "src/master/service/grpc_service/optimizer_event_service_grpc.h"
#include "src/master/service/http_service/admin_service_http.h"
#include "src/master/service/http_service/debug_service_http.h"
#include "src/master/service/http_service/meta_service_http.h"
#include "src/master/service/kv_meta_service_impl.h"
#include "src/master/service/meta_service_impl.h"
#include "src/master/service/replication/metadata_replication.h"
#include "src/master/service/service_request_executor.h"
#include "src/master/service/util/report_event_body_budget.h"

namespace kv_cache_manager {
namespace {

class ExtensionHttpRoutes final : public CoroHttpService {
public:
    void Init() override {}
    void RegisterHandler() override {}
};

} // namespace

Server::~Server() {
    Stop();
    Wait();
    // Election callbacks capture this and use service/manager members. Join
    // them while all those members are still alive, including on startup error.
    if (leader_elector_) {
        leader_elector_->Stop();
    }
}

bool Server::AddServiceExtension(std::unique_ptr<ServiceExtension> extension) {
    if (!extension) {
        KVCM_LOG_ERROR("Cannot add a null service extension");
        return false;
    }
    if (metrics_registry_ || stop_) {
        KVCM_LOG_ERROR("Cannot add a service extension after server initialization or shutdown");
        return false;
    }
    service_extensions_.push_back(std::move(extension));
    return true;
}

uint16_t Server::GetHttpListeningPort() const { return meta_http_service_ ? meta_http_service_->ListeningPort() : 0; }

bool Server::Init(const ServerConfig &config) {
    if (metrics_registry_ || stop_) {
        KVCM_LOG_ERROR("Server has already been initialized or stopped");
        return false;
    }
    KVCM_LOG_INFO("begin server init...\n");

    metrics_registry_ = std::make_shared<MetricsRegistry>();
    // single shared lifecycle handle: producers hold it as a reader
    // around metric registration; CacheManager::RemoveInstance and
    // AdminServiceImpl group/storage removals hold it as a writer
    metrics_lifecycle_ = std::make_shared<MetricsLifecycle>();

    config_ = config;

    if (!config_.Check()) {
        KVCM_LOG_ERROR("server config check failed");
        return false;
    }

    if (!CreateLeaderElector()) {
        return false;
    }

    auto registry_storage_uri = config_.GetRegistryStorageUri();
    registry_manager_.reset(new RegistryManager(registry_storage_uri, metrics_registry_));
    registry_manager_->SetMaxTotalIndexCapacityRatio(config_.GetMaxTotalIndexCapacityRatio());
    if (!registry_manager_->Init()) {
        KVCM_LOG_ERROR("registry manager init failed");
        return false;
    }

    cache_manager_.reset(new CacheManager(metrics_registry_, registry_manager_, metrics_lifecycle_));
    // Hot replicas require a stable instance catalog until catalog changes are replicated.
    if (!config_.MetaReplicationEnabled() &&
        dynamic_cast<CoordinationRedisBackend *>(coordination_backend_.get()) != nullptr &&
        registry_manager_->HasRedisRegistry()) {
        // Use the same local renewal margin as LeaderElector::CheckLeaseLocked.
        const int64_t margin_us = config_.GetLeaderElectorLoopIntervalMs() * 1000;
        cache_manager_->EnableIdleInstanceReclaim([elector = leader_elector_, margin_us] {
            return elector->IsLeader() && elector->GetRoleState() == RoleState::LEADER &&
                   TimestampUtil::GetCurrentTimeUs() <= elector->GetLeaseExpirationTime() - margin_us;
        });
    } else if (!config_.MetaReplicationEnabled() &&
               dynamic_cast<CoordinationMemoryBackend *>(coordination_backend_.get()) != nullptr) {
        cache_manager_->EnableIdleInstanceReclaim();
    }
    CacheReclaimerAsyncDeleteConfig async_delete_config;
    async_delete_config.inflight_delete_timeout_ms = config_.GetCacheReclaimerInflightDeleteTimeoutMs();
    async_delete_config.pending_location_limit_per_group_type =
        config_.GetCacheReclaimerPendingLocationLimitPerGroupType();
    async_delete_config.free_busy_initial_backoff_ms = config_.GetFreeBusyInitialBackoffMs();
    async_delete_config.free_busy_retry_memory_limit_bytes = config_.GetFreeBusyRetryMemoryLimitBytes();
    async_delete_config.pending_bytes_limit_per_group_type = config_.GetCacheReclaimerPendingBytesLimitPerGroupType();
    async_delete_config.pending_delete_handler_limit = config_.GetCacheReclaimerPendingDeleteHandlerLimit();
    async_delete_config.pending_bytes_limit = config_.GetCacheReclaimerPendingBytesLimit();
    CacheReclaimerGroupLruConfig group_lru_config;
    group_lru_config.min_sampling_ratio = config_.GetCacheReclaimerGroupLruMinSamplingRatio();
    group_lru_config.recover_sampling_ratio_pct = config_.GetCacheReclaimerGroupLruRecoverSamplingRatioPct();
    group_lru_config.recover_sampling_size_per_task = config_.GetCacheReclaimerRecoverKeySamplingSizePerTask();
    group_lru_config.max_sampling_size = config_.GetCacheReclaimerGroupLruMaxSamplingSize();
    group_lru_config.max_delete_requests_per_round = config_.GetCacheReclaimerGroupLruMaxDeleteRequestsPerRound();
    CacheGarbageCollector::Config cache_gc_config;
    cache_gc_config.enabled = config_.IsCacheGcEnabled();
    cache_gc_config.scan_interval_ms = config_.GetCacheGcScanIntervalMs();
    cache_gc_config.round_pause_ms = config_.GetCacheGcRoundPauseMs();
    cache_gc_config.scan_batch_size = static_cast<size_t>(config_.GetCacheGcScanBatchSize());
    cache_gc_config.orphan_writing_grace_period_ms = config_.GetCacheGcOrphanWritingGracePeriodMs();
    cache_gc_config.max_inflight_delete_requests = static_cast<size_t>(config_.GetCacheGcMaxInflightDeleteRequests());
    cache_gc_config.event_report_cleanup_enabled = config_.IsCacheGcEventReportCleanupEnabled();
    cache_gc_config.event_report_cleanup_during_recover_enabled =
        config_.IsCacheGcEventReportCleanupDuringRecoverEnabled();
    cache_gc_config.event_report_action_batch_size =
        static_cast<size_t>(config_.GetCacheGcEventReportActionBatchSize());
    WriteLocationManager::Config write_location_manager_config;
    write_location_manager_config.session_shard_count = config_.GetWriteLocationManagerSessionShardCount();
    write_location_manager_config.location_shard_count = config_.GetWriteLocationManagerLocationShardCount();
    if (!cache_manager_->Init(config_.GetSchedulePlanExecutorThreadCount(),
                              config_.GetCacheReclaimerKeySamplingSizeTotal(),
                              config_.GetCacheReclaimerKeySamplingSizePerTask(),
                              config_.GetCacheReclaimerDelBatchSize(),
                              config_.GetCacheReclaimerIdleIntervalMs(),
                              config_.GetCacheReclaimerWorkerSize(),
                              async_delete_config,
                              config_.GetSchedulePlanMigrationWorkerBudget(),
                              config_.GetMetaQueryWorkerCount(),
                              config_.GetMetaQueryParallelThreshold(),
                              config_.GetMetaQueryChunkSize(),
                              cache_gc_config,
                              group_lru_config,
                              write_location_manager_config,
                              config_.GetDeleteLimits())) {
        KVCM_LOG_ERROR("cache manager init failed");
        return false;
    }
    cache_manager_->PauseReclaimer(); // Resume after DoRecover

    // Set revisit interval histogram configuration
    auto boundaries = ServerConfig::ParseRevisitIntervalBuckets(config_.GetRevisitIntervalBuckets());
    if (boundaries.empty()) {
        boundaries = ServerConfig::GetDefaultRevisitIntervalBuckets();
    }
    cache_manager_->SetRevisitHistogramConfig(boundaries);

    CreateMetricsReporter();
    CreateAndRegisterEventPublisher();

    const bool include_access_log_payload = config_.IncludeAccessLogPayload();
    const MetaServiceImpl::AccessLogOptions access_log_options{
        include_access_log_payload,
        config_.IsReportEventFullAccessLogEnabled(),
        config_.IsGetHostCacheStateFullAccessLogEnabled(),
    };
    meta_impl_ =
        std::make_shared<MetaServiceImpl>(cache_manager_, metrics_reporter_, leader_elector_, access_log_options);
    admin_impl_ = std::make_shared<AdminServiceImpl>(cache_manager_,
                                                     metrics_reporter_,
                                                     metrics_registry_,
                                                     registry_manager_,
                                                     leader_elector_,
                                                     include_access_log_payload);
    debug_impl_ = std::make_shared<DebugServiceImpl>(cache_manager_);

    if (config_.IsKvMetaEnabled()) {
        kv_meta_manager_ = std::make_shared<KvMetaManager>(cache_manager_, registry_manager_);
        if (!kv_meta_manager_->Init()) {
            KVCM_LOG_ERROR("KVMeta manager init failed");
            return false;
        }
        kv_meta_impl_ = std::make_shared<KvMetaServiceImpl>(cache_manager_, kv_meta_manager_, metrics_reporter_, include_access_log_payload);
        kv_meta_impl_->DisableLeaderOnlyRequests();
        KVCM_LOG_INFO("KVMeta service enabled on the primary RPC port %d", config_.GetServiceRpcPort());
    }

    meta_impl_->DisableLeaderOnlyRequests();
    admin_impl_->DisableLeaderOnlyRequests();

    if (config_.MetaReplicationEnabled() && !InitMetadataReplication()) {
        return false;
    }

    const ServiceExtensionContext extension_context{config_, metrics_registry_, metrics_reporter_, metrics_lifecycle_};
    for (size_t i = 0; i < service_extensions_.size(); ++i) {
        if (!service_extensions_[i]->Init(extension_context)) {
            KVCM_LOG_ERROR("service extension init failed");
            return false;
        }
        initialized_extension_count_ = i + 1;
    }

    startup_phase_ = StartupPhase::kInitialized;
    KVCM_LOG_INFO("server init success.");
    return true;
}

bool Server::OnBecomeLeader() {
    if (metadata_replication_) {
        return PromoteMetadataPrimary();
    }
    KVCM_LOG_INFO("Server promoted to leader, starting recover...");
    const auto term = leader_elector_->CurrentTerm();
    ErrorCode ec = registry_manager_->DoRecover(term, config_.startup_config());
    if (ec != EC_OK) {
        KVCM_LOG_ERROR("registry_manager recover failed node=[%s] ec=%d", leader_elector_->GetSelfNodeID().c_str(), ec);
        return false;
    }

    ec = cache_manager_->DoRecover();
    if (ec != EC_OK) {
        KVCM_LOG_ERROR("cache_manager recover failed node=[%s] ec=%d", leader_elector_->GetSelfNodeID().c_str(), ec);
        return false;
    }
    ec = cache_manager_->StartCacheGarbageCollector();
    if (ec != EC_OK) {
        KVCM_LOG_ERROR("cache garbage collector start failed, ec[%d]", static_cast<int>(ec));
        return false;
    }
    cache_manager_->StartMigrationManager();
    // 副本复制通过 MigrationManager 提交，必须在它之后启动。
    cache_manager_->StartReplicationTrigger();
    cache_manager_->StartIdleInstanceReclaim();

    // Starting workers can join previous threads, so keep it outside the
    // elector's fast transition callback. Admission opens only for this epoch.
    const bool kv_meta_ready = !kv_meta_manager_ || kv_meta_manager_->ResumeMaintenance();
    if (!kv_meta_ready) {
        KVCM_LOG_ERROR("KVMeta maintenance start failed; service remains disabled");
    }
    if (leader_elector_->RunIfCurrentPromotionValid([this, kv_meta_ready, &term]() {
            cache_manager_->ResumeReclaimer();
            cache_manager_->AllowIdleInstanceReclaim();
            meta_impl_->EnableLeaderOnlyRequests(term);
            if (kv_meta_manager_ && kv_meta_ready) {
                kv_meta_impl_->EnableLeaderOnlyRequests(term);
            }
            admin_impl_->EnableLeaderOnlyRequests(term);
            if (optimizer_event_service_) {
                optimizer_event_service_->EnableSubscriptions();
            }
        })) {
        KVCM_LOG_INFO("recover end");
        return true;
    } else {
        if (kv_meta_manager_) {
            kv_meta_manager_->CancelMaintenance();
        }
        KVCM_LOG_INFO("recover finished after leadership was revoked, cleanup required");
    }
    return false;
}

void Server::OnNoLongerLeader() {
    KVCM_LOG_INFO("Server demoted to standby, starting cleanup...");
    std::unique_lock<std::mutex> background_lock(metadata_background_mutex_, std::defer_lock);
    if (metadata_replication_) {
        background_lock.lock();
        metadata_background_epoch_ = 0;
    }

    if (optimizer_event_service_) {
        optimizer_event_service_->DisableSubscriptions();
    }
    cache_manager_->RequestStopCacheGarbageCollector();
    cache_manager_->RequestStopIdleInstanceReclaim();
    cache_manager_->PauseReclaimer();

    meta_impl_->DisableLeaderOnlyRequests();
    admin_impl_->DisableLeaderOnlyRequests();
    if (kv_meta_manager_) {
        kv_meta_impl_->DisableLeaderOnlyRequests();
        kv_meta_manager_->CancelMaintenance();
    }

    meta_impl_->WaitForAllLeaderOnlyRequestsToComplete();
    admin_impl_->WaitForAllLeaderOnlyRequestsToComplete();

    cache_manager_->JoinCacheGarbageCollector();
    // 先停打标（不再产生新的复制提交），再停它依赖的 MigrationManager。
    cache_manager_->StopReplicationTrigger();
    cache_manager_->JoinIdleInstanceReclaim();
    // Stop migration after leader-only requests drain and after GC has stopped consulting
    // active Copy reservations.
    cache_manager_->StopMigrationManager();

    if (kv_meta_manager_) {
        kv_meta_impl_->WaitForAllLeaderOnlyRequestsToComplete();
        kv_meta_manager_->DoCleanup();
    }
    if (metadata_replication_) {
        metadata_replication_->StopSource();
        cache_manager_->StopPrimaryCallbacks();
        std::atomic_load(&metadata_replication_buffer_)->Stop();
        if (stop_.load()) {
            return;
        }
        if (!metadata_ever_served_.load() && !metadata_cleanup_required_.load()) {
            const auto adopted = std::atomic_load(&metadata_adopted_replica_);
            if (adopted && metadata_retry_adopted_.load()) {
                metadata_role_.store(MetadataRole::kHotStandby);
                return;
            }
            // A failed Nacos read or registry claim can precede adoption. Preserve the frozen
            // copy for a new campaign, but never reuse a partly transferred set of instances.
            if (!adopted && metadata_bound_source_.load() &&
                config_.GetRegistryStorageUri().rfind("nacos://", 0) == 0) {
                std::vector<MetadataReplicationOrigin> origins;
                if (metadata_replica_store_->GetHotOrigins(origins) == EC_OK &&
                    (metadata_local_recovered_.load() || metadata_replication_->HasHealthyReceiverStreams(origins) ||
                     CanRetainMetadataReplica(origins))) {
                    metadata_role_.store(MetadataRole::kHotStandby);
                    return;
                }
            }
        }
        metadata_cleanup_required_.store(true);
        metadata_role_.store(MetadataRole::kNeedsRecovery);
        return;
    }

    ErrorCode ec = cache_manager_->DoCleanup();
    if (ec != EC_OK) {
        KVCM_LOG_ERROR("cache_manager DoCleanup failed ec=%d", ec);
    }
    ec = registry_manager_->DoCleanup();
    if (ec != EC_OK) {
        KVCM_LOG_ERROR("registry_manager DoCleanup failed ec=%d", ec);
    }
    KVCM_LOG_INFO("Server cleanup completed");
}

bool Server::InitRequestExecutor() {
    if (request_executor_) {
        return true;
    }
    const size_t worker_count = config_.ResolveServiceWorkerThreadNum(std::thread::hardware_concurrency());
    auto executor = std::make_shared<ServiceRequestExecutor>();
    if (!executor->Init(worker_count, config_.GetServiceWorkerQueueCapacity())) {
        KVCM_LOG_ERROR("init Meta request executor failed");
        return false;
    }
    request_executor_ = std::move(executor);
    KVCM_LOG_INFO("Meta request workers=%zu, queue_capacity=%u, shutdown_mode=%s",
                  worker_count,
                  config_.GetServiceWorkerQueueCapacity(),
                  config_.GetServiceWorkerShutdownMode().c_str());
    return true;
}

bool Server::SetBoundGrpcPorts(int rpc_port, int admin_port) {
    if (!CanStart() || !meta_service_) {
        return false;
    }
    if (!admin_port) {
        admin_port = config_.GetServiceAdminRpcPort();
    }
    rpc_listening_port_ = rpc_port;
    config_.SetServicePorts(rpc_port, config_.GetServiceHttpPort(), admin_port, config_.GetServiceAdminHttpPort());
    return true;
}

bool Server::StartHttpServer() {
    if (startup_phase_ != StartupPhase::kInitialized || stop_ || !InitRequestExecutor()) {
        return false;
    }
    startup_phase_ = StartupPhase::kInactive;
    const size_t configured_body_budget = config_.GetHttpReportEventBodyBudgetBytes();
    report_event_body_budget_ = std::make_shared<ReportEventBodyBudget>(configured_body_budget);
    last_body_budget_report_ = std::chrono::steady_clock::now();
    KVCM_LOG_INFO("HTTP ReportEvent body budget mode=%s, initial_bytes=%zu",
                  configured_body_budget == 0 ? "auto" : "fixed",
                  report_event_body_budget_->Limit());
    const bool report_extension_qps = MetricsReporterFactory::IsExtensionType(config_.metrics_reporter_type());
    if (configured_body_budget == 0 || report_extension_qps) {
        report_event_body_budget_thread_ = LoopThread::CreateLoopThread(
            [budget = report_event_body_budget_, reporter = report_extension_qps ? metrics_reporter_ : nullptr]() {
                budget->Refresh();
                // A zero update keeps the QPS series visible while there are no rejections.
                if (reporter) {
                    reporter->ReportEventBodyBudgetRejections(0);
                }
            },
            ReportEventBodyBudget::kSampleIntervalUs,
            "report-event-body-budget",
            true);
        if (!report_event_body_budget_thread_) {
            KVCM_LOG_ERROR("init HTTP ReportEvent body budget sampler failed");
            return false;
        }
    }
    if (!StartHttpListeners()) {
        return false;
    }
    startup_phase_ = StartupPhase::kHttpReady;
    return true;
}

bool Server::Start() {
    KVCM_LOG_INFO("server starting...");
    if (!CanStart()) {
        return false;
    }
    if (!meta_service_) {
        if (!StartRpcServer()) {
            startup_phase_ = StartupPhase::kInactive;
            KVCM_LOG_ERROR("init rpc server failed");
            return false;
        }
        if (startup_phase_ != StartupPhase::kHttpReady && !StartHttpServer()) {
            KVCM_LOG_ERROR("init http server failed");
            return false;
        }
    }
    startup_phase_ = StartupPhase::kInactive;
    if (!PublishNodeInfo()) {
        return false;
    }
    if (!StartMetricsReportThread()) {
        KVCM_LOG_ERROR("init metrics reporter failed");
        return false;
    }
    for (size_t i = 0; i < initialized_extension_count_; ++i) {
        if (!service_extensions_[i]->Start()) {
            KVCM_LOG_ERROR("service extension start failed");
            return false;
        }
        started_extension_count_ = i + 1;
    }
    extensions_ready_->store(true, std::memory_order_release);
    if (grpc_dispatcher_) {
        grpc_dispatcher_->StartAccepting();
    }

    // Install invalidation for every registered transport before promotion.
    std::weak_ptr<MetaServiceGRpc> grpc_weak = meta_service_;
    std::weak_ptr<MetaServiceHttp> http_weak = meta_http_service_;
    cache_manager_->SetOnInstanceRemoved(
        [grpc_weak = std::move(grpc_weak), http_weak = std::move(http_weak)](const std::string &instance_id) {
            if (const auto grpc = grpc_weak.lock()) {
                grpc->InvalidateCollectorCache(instance_id);
            }
            if (const auto http = http_weak.lock()) {
                http->InvalidateCollectorCache(instance_id);
            }
        });

    if (metadata_replication_ && !StartMetadataRoleMonitor()) {
        return false;
    }
    if (!StartElection()) {
        KVCM_LOG_ERROR("leader_elector start failed");
        return false;
    }
    KVCM_LOG_INFO("\n%s\nkvcm server start OK!\nversion: %s\ncommit: %s\nbuild time: %s",
                  kKvcmArt,
                  kKvcmFullVersion,
                  kKvcmGitCommit,
                  kKvcmBuildTime);
    return true;
}

bool Server::Wait() {
    if (rpc_server_) {
        rpc_server_->Wait();
    }
    if (admin_rpc_server_) {
        admin_rpc_server_->Wait();
    }
    if (meta_http_service_) {
        meta_http_service_->WaitForExit();
    }
    if (admin_http_service_) {
        admin_http_service_->WaitForExit();
    }
    if (debug_http_service_) {
        debug_http_service_->WaitForExit();
    }
    return true;
}

bool Server::StartRpcServer() {
    int rpc_port = config_.GetServiceRpcPort();
    int admin_port = config_.GetServiceAdminRpcPort();
    grpc::ServerBuilder builder;
    grpc::ServerBuilder admin;
    auto *admin_builder = admin_port != 0 && admin_port != rpc_port ? &admin : nullptr;
    ApplyGrpcOptions(builder, admin_builder);
    if (!RegisterGrpcServices(builder, admin_builder)) {
        return false;
    }

    auto listen = [](grpc::ServerBuilder &builder, int &port, bool is_admin) {
        const auto address = "0.0.0.0:" + std::to_string(port);
        builder.AddListeningPort(address, grpc::InsecureServerCredentials(), &port);
        auto server = builder.BuildAndStart();
        if (server) {
            KVCM_LOG_INFO("%sServer listening on 0.0.0.0:%d success", is_admin ? "Admin " : "", port);
        } else {
            KVCM_LOG_ERROR("Failed to start %srpc server on %s", is_admin ? "admin " : "", address.c_str());
        }
        return server;
    };
    rpc_server_ = listen(builder, rpc_port, false);
    if (!rpc_server_) {
        return false;
    }
    if (admin_builder) {
        admin_rpc_server_ = listen(admin, admin_port, true);
        if (!admin_rpc_server_) {
            return false;
        }
    }
    return SetBoundGrpcPorts(rpc_port, admin_port);
}

bool Server::RegisterGrpcServices(grpc::ServerBuilder &builder, grpc::ServerBuilder *admin_builder) {
    if (!CanStart() || meta_service_ || !InitRequestExecutor()) {
        return false;
    }
    // Builder registrations cannot be undone. Keep startup disabled on failure or exception.
    const auto previous_phase = startup_phase_;
    startup_phase_ = StartupPhase::kInactive;
    meta_service_ = std::make_shared<MetaServiceGRpc>(
        metrics_registry_, meta_impl_, registry_manager_, request_executor_, metrics_lifecycle_);
    meta_service_->SetLeaderGuardBeforeRegistryBinding(config_.MetaReplicationEnabled());
    ConfigureIngress(*meta_service_);
    admin_service_.reset(new AdminServiceGRpc(metrics_registry_, admin_impl_));
    debug_service_.reset(new DebugServiceGRpc(metrics_registry_, debug_impl_));
    if (config_.IsKvMetaEnabled()) {
        if (!kv_meta_impl_ || !kv_meta_manager_) {
            KVCM_LOG_ERROR("KVMeta is enabled but its manager is unavailable");
            return false;
        }
        kv_meta_service_ = std::make_shared<KvMetaServiceGRpc>(metrics_registry_, kv_meta_impl_);
    }

    meta_service_->Init();
    admin_service_->Init();
    debug_service_->Init();
    if (kv_meta_service_) {
        kv_meta_service_->Init();
    }

    if (metadata_replication_) {
        builder.RegisterService(metadata_replication_->grpc_service());
    }
    if (optimizer_event_service_) {
        builder.RegisterService(optimizer_event_service_.get());
    }
    auto &admin = admin_builder ? *admin_builder : builder;
    separate_admin_ = &admin != &builder;
    admin.RegisterService(admin_service_.get());
    if (config_.IsEnableDebugService()) {
        admin.RegisterService(debug_service_.get());
    }
    const uint32_t grpc_cq_thread_num = config_.ResolveServiceGrpcCqThreadNum(std::thread::hardware_concurrency());
    grpc_dispatcher_ = std::make_shared<AsyncGrpcDispatcher>(request_executor_, metrics_registry_);
    if (!grpc_dispatcher_->Prepare(builder, grpc_cq_thread_num)) {
        KVCM_LOG_ERROR("Failed to prepare asynchronous gRPC completion queues");
        return false;
    }
    if (!meta_service_->RegisterMethods(builder, *grpc_dispatcher_)) {
        KVCM_LOG_ERROR("Failed to register asynchronous Meta RPC service");
        return false;
    }
    if (kv_meta_service_ && !kv_meta_service_->RegisterMethods(builder, *grpc_dispatcher_)) {
        KVCM_LOG_ERROR("Failed to register asynchronous KVMeta RPC service");
        return false;
    }
    for (size_t i = 0; i < initialized_extension_count_; ++i) {
        if (!service_extensions_[i]->RegisterGrpcServices(builder, *grpc_dispatcher_, request_executor_)) {
            KVCM_LOG_ERROR("Failed to register service extension gRPC services");
            return false;
        }
    }
    if (!grpc_dispatcher_->StartPollers()) {
        KVCM_LOG_ERROR("Failed to start asynchronous gRPC CQ pollers");
        return false;
    }
    KVCM_LOG_INFO("Registered gRPC services, grpc_cq_thread_num=%u (configured=%u)",
                  grpc_cq_thread_num,
                  config_.GetServiceGrpcCqThreadNum());
    startup_phase_ = previous_phase;
    return true;
}

void Server::ApplyGrpcOptions(grpc::ServerBuilder &builder, grpc::ServerBuilder *admin_builder) const {
    builder.SetMaxReceiveMessageSize(config_.GetServiceGrpcMaxReceiveMessageBytes());
    const int max_threads =
        ConfigureGrpcServer(builder,
                            config_.GetServiceGrpcMaxThreads(),
                            config_.GetServiceGrpcMemoryQuotaBytes(),
                            "meta",
                            metrics_registry_,
                            metrics_reporter_,
                            optimizer_event_service_ ? optimizer_event_service_->MaxSubscribers() : 0);
    if (admin_builder) {
        ConfigureGrpcServer(*admin_builder,
                            config_.GetServiceGrpcMaxThreads(),
                            config_.GetServiceGrpcMemoryQuotaBytes(),
                            "admin",
                            metrics_registry_,
                            metrics_reporter_);
    }
    KVCM_LOG_INFO("gRPC max_threads=%d (configured=%d), memory_quota_bytes=%" PRIu64,
                  max_threads,
                  config_.GetServiceGrpcMaxThreads(),
                  config_.GetServiceGrpcMemoryQuotaBytes());
}

bool Server::StartHttpListeners() {
    int32_t http_port = config_.GetServiceHttpPort();
    int32_t admin_http_port = config_.GetServiceAdminHttpPort();

    const auto io_thread_num = config_.ResolveServiceIoThreadNum(std::thread::hardware_concurrency());
    KVCM_LOG_INFO("HTTP server io_thread_num=%u (configured=%d)", io_thread_num, config_.GetServiceIoThreadNum());

    meta_http_service_ = std::make_shared<MetaServiceHttp>(
        metrics_registry_,
        meta_impl_,
        registry_manager_,
        request_executor_,
        metrics_lifecycle_,
        report_event_body_budget_,
        [reporter = metrics_reporter_]() { reporter->ReportEventBodyBudgetRejections(1); });
    meta_http_service_->SetLeaderGuardBeforeRegistryBinding(config_.MetaReplicationEnabled());
    admin_http_service_ = std::make_shared<AdminServiceHttp>(metrics_registry_,
                                                             admin_impl_,
                                                             config_.enable_prometheus(),
                                                             config_.prometheus_prefix(),
                                                             config_.prometheus_common_tags());
    debug_http_service_ = std::make_shared<DebugServiceHttp>(metrics_registry_, debug_impl_);

    ConfigureIngress(*meta_http_service_, *admin_http_service_);
    meta_http_service_->Init();
    admin_http_service_->Init();
    debug_http_service_->Init();

    // 注册HTTP处理器
    meta_http_service_->RegisterHandler();
    admin_http_service_->RegisterHandler();

    if (config_.IsEnableDebugService()) {
        debug_http_service_->RegisterHandler();
    }

    if (initialized_extension_count_ > 0) {
        auto gate_wrapper =
            [ready = extensions_ready_](CoroHttpService::HandlerType inner) -> CoroHttpService::HandlerType {
            return [ready = std::move(ready),
                    inner = std::move(inner)](coro_http::coro_http_request &req,
                                              coro_http::coro_http_response &res) -> async_simple::coro::Lazy<void> {
                if (!ready->load(std::memory_order_acquire)) {
                    res.add_header("Content-Type", "application/json");
                    res.set_status_and_content(coro_http::status_type::service_unavailable,
                                               R"({"error":"service extension not ready"})");
                    co_return;
                }
                co_await inner(req, res);
            };
        };
        for (size_t i = 0; i < initialized_extension_count_; ++i) {
            ExtensionHttpRoutes ext_meta_routes;
            ExtensionHttpRoutes ext_admin_routes;
            if (!service_extensions_[i]->RegisterHttpHandlers(ext_meta_routes, ext_admin_routes, request_executor_)) {
                KVCM_LOG_ERROR("service extension register HTTP handlers failed");
                return false;
            }
            if (!meta_http_service_->MergeFrom(ext_meta_routes, gate_wrapper) ||
                !admin_http_service_->MergeFrom(ext_admin_routes, gate_wrapper)) {
                KVCM_LOG_ERROR("service extension HTTP route merge failed");
                return false;
            }
        }
    }

    // StartListening starts the I/O pool asynchronously. Publish the listeners
    // before returning so an immediate Stop cannot miss a late startup.
    auto listen = [io_thread_num](CoroHttpService &service, const char *role, int32_t port) {
        if (service.StartListening(port, io_thread_num)) {
            KVCM_LOG_INFO("%s HTTP server listening on port %d", role, port);
            return true;
        }
        KVCM_LOG_ERROR("Failed to start %s HTTP server on port %d", role, port);
        return false;
    };
    if (!listen(*meta_http_service_, "Meta", http_port)) {
        return false;
    }
    if (!listen(*admin_http_service_, "Admin", admin_http_port)) {
        return false;
    }
    if (config_.IsEnableDebugService() && !listen(*debug_http_service_, "Debug", http_port + 3000)) {
        return false;
    }
    return true;
}

void Server::CreateMetricsReporter() {
    metrics_reporter_factory_.reset(new MetricsReporterFactory);
    metrics_reporter_factory_->Init(cache_manager_, metrics_registry_);
    auto reporter_type = config_.metrics_reporter_type();
    auto reporter_config = config_.metrics_reporter_config();
    metrics_reporter_ = metrics_reporter_factory_->Create(
        reporter_type, reporter_config, config_.metrics_common_tags(), config_.metrics_prefix());
    if (metrics_reporter_ && leader_elector_) {
        // Hold the elector weakly: the metrics loop thread can still run one
        // last ReportInterval() while the server tears its members down.
        std::weak_ptr<LeaderElector> weak_leader_elector = leader_elector_;
        metrics_reporter_->SetLeaderStateProvider([weak_leader_elector]() {
            auto leader_elector = weak_leader_elector.lock();
            return leader_elector != nullptr && leader_elector->IsLeader();
        });
    }
    KVCM_LOG_INFO("create metrics reporter OK");
}

void Server::CreateAndRegisterEventPublisher() {
    auto event_manager = cache_manager_->event_manager();
    if (!event_manager) {
        KVCM_LOG_WARN("do not have event manager, skip create and register event publisher.");
        return;
    }
    RegisterEventPublishers(event_manager);
}

void Server::RegisterEventPublishers(const std::shared_ptr<EventManager> &event_manager) {
    const auto &event_publishers_configs = config_.event_publishers_configs();
    EventPublishersConfig publishers_config;
    if (!event_publishers_configs.empty() && !publishers_config.FromJsonString(event_publishers_configs)) {
        KVCM_LOG_ERROR("parse event publisher config failed; event publishers disabled");
        return;
    }

    if (publishers_config.enable_log_event_publisher()) {
        auto log_publisher = std::make_shared<LogEventPublisher>(publishers_config.log_event_publisher_config());
        if (!log_publisher->Init("")) {
            KVCM_LOG_ERROR("init log event publisher failed; log publisher disabled");
        } else if (!event_manager->RegisterPublisher("log_event_publisher", log_publisher)) {
            KVCM_LOG_ERROR("add log event publisher failed; log publisher disabled");
            log_publisher->Stop();
        } else {
            KVCM_LOG_INFO("create and register log event publisher OK");
        }
    }

    const auto &config = publishers_config.optimizer_event_publisher_config();
    if (!config.enable()) {
        KVCM_LOG_INFO("optimizer event publisher disabled by configuration");
        return;
    }
    auto sink = std::make_shared<SubscriptionEventSink>(config);
    auto optimizer_publisher = std::make_shared<OptimizerEventPublisher>(sink, config);
    if (!optimizer_publisher->Init("")) {
        KVCM_LOG_ERROR("init optimizer event publisher failed; publisher disabled");
        return;
    }
    if (!event_manager->RegisterPublisher("optimizer_event_publisher", optimizer_publisher)) {
        KVCM_LOG_ERROR("add optimizer event publisher failed; publisher disabled");
        optimizer_publisher->Stop();
        return;
    }
    optimizer_event_service_ =
        std::make_shared<OptimizerEventServiceGRpc>(sink, registry_manager_, leader_elector_, cache_manager_);
    KVCM_LOG_INFO("create and register optimizer gRPC event publisher OK, rpc_port=%d", config_.GetServiceRpcPort());
}

bool Server::CreateLeaderElector() {
    std::string node_id = config_.GetLeaderElectorNodeId();
    advertised_host_ = config_.GetAdvertisedHost().empty() ? NetUtil::GetLocalIp() : config_.GetAdvertisedHost();
    if (node_id.empty()) {
        const int port = config_.GetServiceAdminHttpPort();
        node_id = advertised_host_ + ":" + std::to_string(port ? port : config_.GetServiceRpcPort());
    }
    // A configured prefix may be shared across replicas and restarts, a lease owner must not be.
    node_id += "_" + StringUtil::GenerateRandomString(16);
    coordination_backend_ = CreateCoordination(config_, advertised_host_, node_id);
    if (!coordination_backend_) {
        KVCM_LOG_ERROR("coordination_backend[%s] init failed", config_.GetCoordinationUri().c_str());
        return false;
    }

    replication_lock_key_ =
        config_.MetaReplicationEnabled() ? kLeaderLockKey + "/" + config_.MetaReplicationGroupId() : kLeaderLockKey;
    leader_elector_ = std::make_shared<LeaderElector>(coordination_backend_,
                                                      replication_lock_key_,
                                                      node_id,
                                                      config_.GetLeaderElectorLeaseMs(),
                                                      config_.GetLeaderElectorLoopIntervalMs());
    if (config_.MetaReplicationEnabled()) {
        leader_elector_->EnableBootTimeLeaseClock();
        leader_elector_->SetCampaignEnabled(false);
        if (config_.MetaReplicationMulti()) {
            leader_elector_->SetCampaignPreference([this] { return PreferMetadataCandidate(); });
        }
        leader_elector_->SetCampaignEligibility([this] {
            const auto role = metadata_role_.load();
            const auto campaign_after = restart_campaign_after_us_.load();
            return !stop_.load() && metadata_campaign_eligible_.load() &&
                   (role == MetadataRole::kPreparing || role == MetadataRole::kHotStandby) &&
                   (campaign_after == 0 || leader_elector_->GetLeaseClockTimeUs() >= campaign_after);
        });
        const auto &restart_file = config_.MetaRestartLeaseFile();
        if (!restart_file.empty()) {
            if (restart_lease_file_.Open(restart_file)) {
                ReleaseRestartedMetadataLease(replication_lock_key_);
            } else {
                KVCM_LOG_WARN("metadata restart lease file unavailable, waiting for lease expiration");
            }
        }
    }
    ConfigurePromotion();
    leader_elector_->SetNoLongerLeaderHandler([this]() { OnNoLongerLeader(); });
    leader_elector_->SetLeadershipLostHandler([this]() {
        meta_impl_->DisableLeaderOnlyRequests();
        admin_impl_->DisableLeaderOnlyRequests();
        if (kv_meta_impl_) {
            kv_meta_impl_->DisableLeaderOnlyRequests();
        }
        if (cache_manager_) {
            cache_manager_->RequestStopIdleInstanceReclaim();
            cache_manager_->PauseReclaimer();
        }
        if (metadata_replication_) {
            metadata_campaign_eligible_.store(false);
            metadata_role_.store(MetadataRole::kNeedsRecovery);
            metadata_recovery_attempt_active_.store(false);
            metadata_replication_->RevokeReceiver();
            metadata_replication_->ClearPrimary();
        }
    });

    return true;
}

bool Server::PublishNodeInfo() {
    const int rpc_port = config_.GetServiceRpcPort();
    const int admin_port = separate_admin_ ? config_.GetServiceAdminRpcPort() : rpc_port;
    if (rpc_port <= 0 || admin_port <= 0) {
        KVCM_LOG_ERROR("Set the bound gRPC ports before starting the server");
        return false;
    }
    const auto node_id = leader_elector_->GetSelfNodeID();
    NodeEndpointInfo node_info(node_id,
                               advertised_host_,
                               rpc_port,
                               meta_http_service_ ? config_.GetServiceHttpPort() : 0,
                               admin_port,
                               admin_http_service_ ? config_.GetServiceAdminHttpPort() : 0,
                               config_.GetCustomInfo());
    const auto ec = leader_elector_->SetSelfNodeInfo(node_info);
    if (ec != EC_OK) {
        KVCM_LOG_ERROR("failed to write node info for node_id[%s], ec=%d", node_id.c_str(), ec);
        return false;
    }
    rpc_listening_port_ = rpc_port;
    KVCM_LOG_INFO("node info written for node_id[%s]", node_id.c_str());
    return true;
}

std::shared_ptr<CoordinationBackend>
Server::CreateCoordination(const ServerConfig &config, const std::string &, std::string &) {
    return CoordinationBackendFactory::CreateAndInitCoordinationBackend(config.GetCoordinationUri());
}

void Server::ConfigurePromotion() {
    auto promote = [this] { return OnBecomeLeader(); };
    if (!config_.MetaReplicationEnabled()) {
        leader_elector_->ConfigurePromotion(promote);
        return;
    }
    leader_elector_->ConfigurePromotion(promote, [this](uint64_t epoch, bool ready) {
        if (ready) {
            metadata_ever_served_.store(true);
        }
        ObserveMetadataEpoch(epoch, ready);
    });
}

bool Server::StartElection() { return leader_elector_->Start(); }
void Server::StopElection() {
    if (leader_elector_)
        leader_elector_->Stop();
}

bool Server::StartMetricsReportThread() {
    if (!metrics_reporter_) {
        KVCM_LOG_ERROR("do not have metrics reporter, start report thread failed.");
        return false;
    }
    std::weak_ptr<LeaderElector> weak_role_elector = leader_elector_;
    // Keep role and request admission observable even when capacity probes or cleanup are waiting.
    role_state_metrics_thread_ = LoopThread::CreateLoopThread(
        [this, registry = metrics_registry_, weak_role_elector]() {
            if (const auto elector = weak_role_elector.lock()) {
                NodeStatusMetrics::PublishRoleState(registry, elector->GetRoleState());
                if (metadata_replication_) {
                    ReportMetadataRole();
                }
            }
        },
        (metadata_replication_ ? std::min<int64_t>(config_.metrics_report_interval_ms(), 1000)
                               : config_.metrics_report_interval_ms()) *
            1000,
        "role_state",
        true);
    if (leader_elector_) {
        std::weak_ptr<LeaderElector> weak_storage_elector = leader_elector_;
        metrics_reporter_->SetStorageUsageProvider([weak_storage_elector]() {
            const auto elector = weak_storage_elector.lock();
            return elector && elector->IsLeader();
        });
    }
    metrics_report_thread_ =
        LoopThread::CreateLoopThread([this]() { ReportMetrics(); }, config_.metrics_report_interval_ms() * 1000);
    if (config_.redis_health_probe_enabled()) {
        std::weak_ptr<LeaderElector> weak_elector = leader_elector_;
        redis_health_metrics_ = std::make_shared<RedisHealthMetrics>(metrics_registry_,
                                                                     metrics_lifecycle_,
                                                                     registry_manager_,
                                                                     cache_manager_->meta_indexer_manager(),
                                                                     [weak_elector]() {
                                                                         const auto elector = weak_elector.lock();
                                                                         return elector && elector->IsLeader();
                                                                     });
        redis_health_thread_ = LoopThread::CreateLoopThread([metrics = redis_health_metrics_]() { metrics->Report(); },
                                                            config_.metrics_report_interval_ms() * 1000,
                                                            "redis_health",
                                                            true);
        coordination_redis_health_metrics_ =
            std::make_shared<CoordinationRedisHealthMetrics>(metrics_registry_, config_.GetCoordinationUri());
        if (coordination_redis_health_metrics_->IsEnabled()) {
            // Neither slow metadata probes nor loss of leadership may suppress this
            // observation. A minimum interval also bounds load for fast metrics configurations.
            try {
                coordination_redis_health_thread_ = LoopThread::CreateLoopThread(
                    [metrics = coordination_redis_health_metrics_]() { metrics->Report(); },
                    std::max<int64_t>(config_.metrics_report_interval_ms(), 1000) * 1000,
                    "coord_redis_health",
                    true);
            } catch (const std::system_error &error) {
                // Observability must not prevent the existing service from starting.
                KVCM_LOG_WARN("cannot start coordination Redis health probe thread: %s", error.what());
            }
        }
    }
    KVCM_LOG_INFO("start metrics reporter success.");
    return true;
}

void Server::ReportMetrics(bool final_snapshot) {
    // Shutdown has already closed the replica store and the scrape endpoint.
    if (!final_snapshot && metadata_replication_ && metrics_registry_ && metrics_lifecycle_) {
        ReportMetadataMetrics();
    }
    if (metrics_registry_ && report_event_body_budget_) {
        metrics_registry_->GetGauge("service.report_event_body_budget_bytes") = report_event_body_budget_->Limit();
        metrics_registry_->GetGauge("service.report_event_body_in_flight_bytes") = report_event_body_budget_->InUse();
        const uint64_t rejected = report_event_body_budget_->TakeRejected();
        const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
        const std::chrono::steady_clock::duration elapsed =
            std::max(now - last_body_budget_report_, std::chrono::steady_clock::duration{1});
        last_body_budget_report_ = now;
        metrics_registry_->GetGauge("service.report_event_body_budget_rejected") =
            static_cast<double>(rejected) / std::chrono::duration<double>(elapsed).count();
    }
    if (request_executor_) {
        const auto state = request_executor_->TakeMetricsSnapshot();
        // Aggregate at most once per reporting interval, outside admission's
        // hot-path lock. Stop also retains an unconditional final summary.
        if (!final_snapshot && state.rejected != last_request_rejected_) {
            KVCM_LOG_WARN("service request submissions rejected: total=%zu, queued=%zu, running=%zu",
                          state.rejected,
                          state.queued,
                          state.running);
        }
        if (metrics_registry_) {
            metrics_registry_->GetGauge("service.request_queue_length") = state.queued;
            metrics_registry_->GetGauge("service.request_queue_length_max") = state.queue_length_max;
            metrics_registry_->GetGauge("service.request_queue_length_avg") = state.queue_length_avg;
            metrics_registry_->GetGauge("service.request_queue_capacity") = config_.GetServiceWorkerQueueCapacity();
            metrics_registry_->GetGauge("service.request_wait_time_us_max") = state.wait_time.max_us;
            metrics_registry_->GetGauge("service.request_wait_time_us_avg") = state.wait_time.AvgUs();
            metrics_registry_->GetGauge("service.request_execution_time_us_max") = state.execution_time.max_us;
            metrics_registry_->GetGauge("service.request_execution_time_us_avg") = state.execution_time.AvgUs();
            metrics_registry_->GetCounter("service.request_completed") += state.execution_time.count;
            metrics_registry_->GetGauge("service.request_running") = state.running;
            metrics_registry_->GetCounter("service.request_rejected") += state.rejected - last_request_rejected_;
            metrics_registry_->GetCounter("service.request_discarded") += state.discarded - last_request_discarded_;
            last_request_rejected_ = state.rejected;
            last_request_discarded_ = state.discarded;

            // Publish cumulative histogram buckets from one consistent snapshot.
            // The existing exporter stores sums in microseconds and emits seconds.
            const std::string family = "service.request_queue_wait_seconds";
            metrics_registry_->RegisterHistogramFamily(family);
            for (const auto *suffix : {"_bucket", "_sum", "_count"}) {
                metrics_registry_->MapMetricToFamily(family + suffix, family);
            }
            uint64_t cumulative_delta = 0;
            for (std::size_t i = 0; i < state.queue_wait.buckets.size(); ++i) {
                cumulative_delta += state.queue_wait.buckets[i] - last_queue_wait_.buckets[i];
                const auto &bounds = ServiceRequestExecutor::kQueueWaitBoundsUs;
                const auto le = i < bounds.size() ? std::to_string(static_cast<double>(bounds[i]) / 1e6) : "+Inf";
                metrics_registry_->GetCounter(family + "_bucket", {{"le", le}}) += cumulative_delta;
            }
            metrics_registry_->GetCounter(family + "_sum") += state.queue_wait.sum_us - last_queue_wait_.sum_us;
            metrics_registry_->GetCounter(family + "_count") += state.queue_wait.count - last_queue_wait_.count;
            last_queue_wait_ = state.queue_wait;
        }
        if (final_snapshot) {
            KVCM_LOG_INFO("service request executor stopped: queued=%zu, running=%zu, rejected=%zu, discarded=%zu",
                          state.queued,
                          state.running,
                          state.rejected,
                          state.discarded);
        }
    }
    if (metrics_reporter_) {
        metrics_reporter_->ReportInterval();
    }
}

void Server::BeginShutdown() {
    if (stop_.exchange(true)) {
        return;
    }
    if (metadata_replication_) {
        meta_impl_->DisableLeaderOnlyRequests();
        admin_impl_->DisableLeaderOnlyRequests();
        if (kv_meta_impl_) {
            kv_meta_impl_->DisableLeaderOnlyRequests();
            kv_meta_manager_->CancelMaintenance();
        }
        metadata_replication_->RevokeReceiver();
        metadata_replication_->ClearPrimary();
        metadata_replication_->CancelRecovery();
        if (metadata_role_thread_) {
            metadata_role_thread_->Stop();
        }
        if (metadata_recovery_thread_) {
            metadata_recovery_thread_->Stop();
        }
    }
    KVCM_LOG_INFO("server stopping...");
    if (redis_health_thread_) {
        redis_health_metrics_->RequestStop();
    }
    if (coordination_redis_health_metrics_) {
        coordination_redis_health_metrics_->RequestStop();
    }
    // Revoke Leader readiness before closing the business queue. During the
    // potentially slow cleanup, requests must still reach the original
    // SERVER_NOT_LEADER gate and GetClusterInfo must remain callable.
    StopElection();
    if (metadata_replication_) {
        metadata_replication_->Stop();
    }
    if (request_executor_) {
        request_executor_->CloseAdmission(config_.GetServiceWorkerShutdownMode() == "drain"
                                              ? ServiceRequestExecutor::ShutdownMode::kDrain
                                              : ServiceRequestExecutor::ShutdownMode::kDiscardPending);
    }
    if (report_event_body_budget_thread_) {
        report_event_body_budget_thread_->Stop();
    }
    extensions_ready_->store(false, std::memory_order_release);
    for (size_t i = started_extension_count_; i > 0; --i) {
        try {
            service_extensions_[i - 1]->StopAccepting();
        } catch (const std::exception &error) {
            KVCM_LOG_ERROR("service extension StopAccepting failed: %s", error.what());
        } catch (...) {
            KVCM_LOG_ERROR("service extension StopAccepting failed");
        }
    }
    if (grpc_dispatcher_) {
        grpc_dispatcher_->StopAccepting();
    } else if (meta_service_) {
        // Tests can inject MetaServiceGRpc directly without registering the shared dispatcher.
        meta_service_->StopAccepting();
    }
    if (optimizer_event_service_) {
        optimizer_event_service_->DisableSubscriptions();
    }
    if (kv_meta_manager_) {
        kv_meta_impl_->DisableLeaderOnlyRequests();
        kv_meta_manager_->CancelMaintenance();
    }
}

void Server::Stop() {
    if (stopped_.exchange(true)) {
        return;
    }
    BeginShutdown();
    // Keep the shared Meta completion queue alive until both services finish.
    if (rpc_server_) {
        rpc_server_->Shutdown();
    }
    if (admin_rpc_server_) {
        admin_rpc_server_->Shutdown();
    }
    KVCM_LOG_INFO("rpc server stopped.");
    // Workers and both network executors must stay alive until accepted requests
    // have finished handing their results back to the transport.
    if (request_executor_) {
        request_executor_->Drain();
    }
    if (metadata_replica_store_) {
        metadata_replica_store_->Stop();
    }
    if (grpc_dispatcher_) {
        grpc_dispatcher_->WaitForCalls();
        grpc_dispatcher_->ShutdownCompletionQueueAndJoin();
    } else if (meta_service_) {
        // A directly injected test service owns its dispatcher and completion queues.
        meta_service_->WaitForCalls();
        meta_service_->ShutdownCompletionQueueAndJoin();
    }
    if (meta_http_service_) {
        meta_http_service_->Stop();
        KVCM_LOG_INFO("meta http server stopped.");
    }
    if (admin_http_service_) {
        admin_http_service_->Stop();
        KVCM_LOG_INFO("admin http server stopped.");
    }
    if (debug_http_service_) {
        debug_http_service_->Stop();
        KVCM_LOG_INFO("debug http server stopped.");
    }
    if (role_state_metrics_thread_) {
        role_state_metrics_thread_->Stop();
    }
    if (request_executor_) {
        request_executor_->Join();
    }
    for (size_t i = initialized_extension_count_; i > 0; --i) {
        service_extensions_[i - 1]->Stop();
    }
    if (metrics_report_thread_) {
        metrics_report_thread_->Stop();
        KVCM_LOG_INFO("metrics reporter stopped.");
    }
    if (redis_health_thread_) {
        redis_health_thread_->Stop();
    }
    if (coordination_redis_health_thread_) {
        coordination_redis_health_thread_->Stop();
    }
    // Discard/rejection counts can change after the last periodic sample.
    // Join the report thread before sampling once more to avoid double counting.
    ReportMetrics(true);
    KVCM_LOG_INFO("admin http server stopped.");

    if (kv_meta_manager_) {
        kv_meta_impl_->WaitForAllLeaderOnlyRequestsToComplete();
        kv_meta_manager_->DoCleanup();
    }
    KVCM_LOG_INFO("kvcm server stopped, goodbye!");
}

} // namespace kv_cache_manager
