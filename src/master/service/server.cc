#include "src/master/service/server.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <grpcpp/grpcpp.h>
#include <system_error>

#include "src/master/common/build_version.h"
#include "src/master/common/loop_thread.h"
#include "src/master/common/net_util.h"
#include "src/master/common/string_util.h"
#include "src/master/config/coordination_backend.h"
#include "src/master/config/coordination_backend_factory.h"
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
#include "src/master/manager/startup_config_loader.h"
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

Server::~Server() {
    Stop();
    Wait();
    // Election callbacks capture this and use service/manager members. Join
    // them while all those members are still alive, including on startup error.
    if (leader_elector_) {
        leader_elector_->Stop();
    }
}

bool Server::Init(const ServerConfig &config) {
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
    if (!registry_manager_->Init()) {
        KVCM_LOG_ERROR("registry manager init failed");
        return false;
    }

    cache_manager_.reset(new CacheManager(metrics_registry_, registry_manager_, metrics_lifecycle_));
    CacheReclaimerAsyncDeleteConfig async_delete_config;
    async_delete_config.inflight_delete_timeout_ms = config_.GetCacheReclaimerInflightDeleteTimeoutMs();
    async_delete_config.pending_location_limit_per_group_type =
        config_.GetCacheReclaimerPendingLocationLimitPerGroupType();
    async_delete_config.free_busy_enabled = config_.GetFreeBusyEnabled();
    async_delete_config.free_busy_initial_backoff_ms = config_.GetFreeBusyInitialBackoffMs();
    async_delete_config.free_busy_retry_memory_limit_bytes = config_.GetFreeBusyRetryMemoryLimitBytes();
    async_delete_config.pending_bytes_limit_per_group_type = config_.GetCacheReclaimerPendingBytesLimitPerGroupType();
    async_delete_config.pending_delete_handler_limit = config_.GetCacheReclaimerPendingDeleteHandlerLimit();
    async_delete_config.pending_bytes_limit = config_.GetCacheReclaimerPendingBytesLimit();
    CacheReclaimerGroupLruConfig group_lru_config;
    group_lru_config.min_sampling_ratio = config_.GetCacheReclaimerGroupLruMinSamplingRatio();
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

    KVCM_LOG_INFO("server init success.");
    return true;
}

bool Server::OnBecomeLeader() {
    if (metadata_replication_) {
        return PromoteMetadataPrimary();
    }
    KVCM_LOG_INFO("Server promoted to leader, starting recover...");
    ErrorCode ec = registry_manager_->DoRecover();
    if (ec != EC_OK) {
        KVCM_LOG_ERROR("registry_manager recover failed");
        return false;
    }

    if (!is_startup_loaded_) {
        is_startup_loaded_ = true;
        StartupConfigLoader loader;
        loader.Init(registry_manager_);
        if (!loader.Load(config_.startup_config())) {
            KVCM_LOG_ERROR("Startup loader failed");
        }
    }

    ec = cache_manager_->DoRecover();
    if (ec != EC_OK) {
        KVCM_LOG_ERROR("cache_manager recover failed");
        return false;
    }
    ec = cache_manager_->StartCacheGarbageCollector();
    if (ec != EC_OK) {
        KVCM_LOG_ERROR("cache garbage collector start failed, ec[%d]", static_cast<int>(ec));
        return false;
    }
    cache_manager_->ResumeReclaimer();
    cache_manager_->StartMigrationManager();

    // Starting workers can join previous threads, so keep it outside the
    // elector's fast transition callback. Admission opens only for this epoch.
    const bool kv_meta_ready = !kv_meta_manager_ || kv_meta_manager_->ResumeMaintenance();
    if (!kv_meta_ready) {
        KVCM_LOG_ERROR("KVMeta maintenance start failed; service remains disabled");
    }
    bool activated = false;
    if (leader_elector_->RunIfCurrentPromotionValid([this, kv_meta_ready, &activated]() {
            meta_impl_->EnableLeaderOnlyRequests();
            if (kv_meta_manager_ && kv_meta_ready) {
                kv_meta_impl_->EnableLeaderOnlyRequests();
            }
            admin_impl_->EnableLeaderOnlyRequests();
            if (optimizer_event_service_) {
                optimizer_event_service_->EnableSubscriptions();
            }
            activated = true;
        }) &&
        activated) {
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
        if (!stop_.load() && !metadata_ever_served_.load() && metadata_retry_adopted_.load() &&
            std::atomic_load(&metadata_adopted_origins_)) {
            metadata_role_.store(MetadataRole::kHotStandby);
        } else if (!stop_.load()) {
            metadata_cleanup_required_.store(true);
            metadata_role_.store(MetadataRole::kNeedsRecovery);
        }
        return;
    }

    ErrorCode ec = cache_manager_->DoCleanup();
    if (ec != EC_OK) {
        KVCM_LOG_ERROR("cache_manager DoCleanup failed");
    }
    ec = registry_manager_->DoCleanup();
    if (ec != EC_OK) {
        KVCM_LOG_ERROR("registry_manager DoCleanup failed");
    }
    KVCM_LOG_INFO("Server cleanup completed");
}

bool Server::Start() {
    KVCM_LOG_INFO("server starting...");
    const size_t worker_count = config_.ResolveServiceWorkerThreadNum(std::thread::hardware_concurrency());
    request_executor_ = std::make_shared<ServiceRequestExecutor>();
    if (!request_executor_->Init(worker_count, config_.GetServiceWorkerQueueCapacity())) {
        KVCM_LOG_ERROR("init Meta request executor failed");
        return false;
    }
    KVCM_LOG_INFO("Meta request workers=%zu, queue_capacity=%u, shutdown_mode=%s",
                  worker_count,
                  config_.GetServiceWorkerQueueCapacity(),
                  config_.GetServiceWorkerShutdownMode().c_str());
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
    if (!StartMetricsReportThread()) {
        KVCM_LOG_ERROR("init metrics reporter failed");
        return false;
    }
    if (!StartRpcServer()) {
        KVCM_LOG_ERROR("init rpc server failed");
        return false;
    }
    if (!StartHttpServer()) {
        KVCM_LOG_ERROR("init http server failed");
        return false;
    }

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
    if (meta_http_thread_.joinable()) {
        meta_http_thread_.join();
    }
    if (admin_http_thread_.joinable()) {
        admin_http_thread_.join();
    }
    if (debug_http_thread_.joinable()) {
        debug_http_thread_.join();
    }
    return true;
}

bool Server::StartRpcServer() {
    int32_t rpc_port = config_.GetServiceRpcPort();
    int32_t admin_rpc_port = config_.GetServiceAdminRpcPort();
    bool use_separate_admin_server = admin_rpc_port != 0 && rpc_port != admin_rpc_port;
    std::string server_address = "0.0.0.0:" + std::to_string(rpc_port);
    // grpc::EnableDefaultHealthCheckService(true);
    // grpc::reflection::InitProtoReflectionServerBuilderPlugin();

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

    grpc::ServerBuilder builder;
    builder.SetMaxReceiveMessageSize(config_.GetServiceGrpcMaxReceiveMessageBytes());
    const int max_threads =
        ConfigureGrpcServer(builder,
                            config_.GetServiceGrpcMaxThreads(),
                            config_.GetServiceGrpcMemoryQuotaBytes(),
                            "meta",
                            metrics_registry_,
                            metrics_reporter_,
                            optimizer_event_service_ ? optimizer_event_service_->MaxSubscribers() : 0);
    builder.AddListeningPort(server_address, grpc::InsecureServerCredentials());
    if (metadata_replication_) {
        builder.RegisterService(metadata_replication_->grpc_service());
    }
    if (optimizer_event_service_) {
        builder.RegisterService(optimizer_event_service_.get());
    }
    if (!use_separate_admin_server) {
        builder.RegisterService(admin_service_.get());
    }
    if (!use_separate_admin_server && config_.IsEnableDebugService()) {
        builder.RegisterService(debug_service_.get());
    }
    const uint32_t grpc_cq_thread_num = config_.ResolveServiceGrpcCqThreadNum(std::thread::hardware_concurrency());
    if (!meta_service_->RegisterAsyncServices(builder, grpc_cq_thread_num, kv_meta_service_.get())) {
        KVCM_LOG_ERROR("Failed to register asynchronous Meta RPC services");
        return false;
    }
    auto server = builder.BuildAndStart();
    if (!server) {
        KVCM_LOG_ERROR("Failed to start rpc server");
        return false;
    }
    rpc_server_.reset(server.release());
    meta_service_->StartAccepting();
    const std::string thread_limit = max_threads == -1 ? "framework_default" : std::to_string(max_threads);
    KVCM_LOG_INFO("Server listening on %s success, grpc_max_threads=%s (configured=%d), "
                  "grpc_cq_thread_num=%u (configured=%u), grpc_memory_quota_bytes=%" PRIu64,
                  server_address.c_str(),
                  thread_limit.c_str(),
                  config_.GetServiceGrpcMaxThreads(),
                  grpc_cq_thread_num,
                  config_.GetServiceGrpcCqThreadNum(),
                  config_.GetServiceGrpcMemoryQuotaBytes());
    if (use_separate_admin_server) {
        return StartSeparateAdminRpcServer();
    }
    return true;
}

bool Server::StartSeparateAdminRpcServer() {
    int32_t rpc_port = config_.GetServiceAdminRpcPort();
    std::string server_address = "0.0.0.0:" + std::to_string(rpc_port);
    grpc::ServerBuilder builder;
    const int max_threads = ConfigureGrpcServer(builder,
                                                config_.GetServiceGrpcMaxThreads(),
                                                config_.GetServiceGrpcMemoryQuotaBytes(),
                                                "admin",
                                                metrics_registry_,
                                                metrics_reporter_);
    builder.AddListeningPort(server_address, grpc::InsecureServerCredentials());
    builder.RegisterService(admin_service_.get());
    if (config_.IsEnableDebugService()) {
        builder.RegisterService(debug_service_.get());
    }
    auto server = builder.BuildAndStart();
    if (!server) {
        KVCM_LOG_ERROR("Failed to start admin rpc server");
        return false;
    }
    admin_rpc_server_.reset(server.release());
    const std::string thread_limit = max_threads == -1 ? "framework_default" : std::to_string(max_threads);
    KVCM_LOG_INFO(
        "Admin Server listening on %s success, grpc_max_threads=%s (configured=%d), grpc_memory_quota_bytes=%" PRIu64,
        server_address.c_str(),
        thread_limit.c_str(),
        config_.GetServiceGrpcMaxThreads(),
        config_.GetServiceGrpcMemoryQuotaBytes());
    return true;
}

bool Server::StartHttpServer() {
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

    // wire up instance-removal callback: invalidate per-instance
    // collector caches on both gRPC and HTTP meta services
    // registered before leader election so no RemoveInstance can arrive
    // before the callback is in place (API_CALL_GUARD rejects requests
    // when not leader)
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

    // 在单独的线程中启动HTTP服务
    meta_http_thread_ = std::thread([this, http_port, io_thread_num]() {
        KVCM_LOG_INFO("Meta http server starting on port %d", http_port);
        bool meta_started = meta_http_service_->Start(http_port, io_thread_num);

        if (!meta_started) {
            KVCM_LOG_ERROR("Failed to start meta http server on port %d", http_port);
        } else {
            KVCM_LOG_INFO("Meta HTTP server exited on port %d", http_port);
        }
    });
    admin_http_thread_ = std::thread([this, admin_http_port, io_thread_num]() {
        KVCM_LOG_INFO("Admin http server starting on port %d", admin_http_port);
        bool admin_started = admin_http_service_->Start(admin_http_port, io_thread_num); // 使用不同端口启动admin服务
        if (!admin_started) {
            KVCM_LOG_ERROR("Failed to start admin http server on port %d", admin_http_port);
        } else {
            KVCM_LOG_INFO("Admin HTTP server exited on port %d", admin_http_port);
        }
    });
    // TODO HTTP框架允许各个API共用一个端口
    // 可以考虑把三个HTTP服务合并到一个端口上，重复的API只注册一次
    // 如果有同名的不同API，可以通过特殊字段区分
    if (config_.IsEnableDebugService()) {
        debug_http_thread_ = std::thread([this, http_port, io_thread_num]() {
            int32_t debug_http_port = http_port + 3000;
            KVCM_LOG_INFO("Debug http server starting on port %d", debug_http_port);
            bool debug_started = debug_http_service_->Start(debug_http_port, io_thread_num);
            if (!debug_started) {
                KVCM_LOG_ERROR("Failed to start debug http server on port %d", debug_http_port);
            } else {
                KVCM_LOG_INFO("Debug HTTP server exited on port %d", debug_http_port);
            }
        });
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
    auto coordination_uri = config_.GetCoordinationUri();
    std::string node_id = config_.GetLeaderElectorNodeId();
    const auto host = config_.GetAdvertisedHost().empty() ? NetUtil::GetLocalIp() : config_.GetAdvertisedHost();
    if (node_id.empty()) {
        node_id =
            host + ":" + std::to_string(config_.GetServiceAdminHttpPort()) + "_" + StringUtil::GenerateRandomString(16);
    }
    coordination_backend_ = CreateCoordination(config_, host, node_id);
    if (!coordination_backend_) {
        KVCM_LOG_ERROR("coordination_backend[%s] init failed", coordination_uri.c_str());
        return false;
    }

    if (config_.MetaReplicationEnabled()) {
        node_id += "/" + StringUtil::GenerateRandomString(32);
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
                KVCM_LOG_WARN("metadata restart lease file unavailable, using Redis lease expiration");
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
        if (metadata_replication_) {
            metadata_campaign_eligible_.store(false);
            metadata_role_.store(MetadataRole::kNeedsRecovery);
            metadata_recovery_attempt_active_.store(false);
            metadata_replication_->RevokeReceiver();
            metadata_replication_->ClearPrimary();
        }
    });

    // 写入本节点的连接信息到协调后端
    {
        NodeEndpointInfo node_info(node_id,
                                   host,
                                   config_.GetServiceRpcPort(),
                                   config_.GetServiceHttpPort(),
                                   config_.GetServiceAdminRpcPort(),
                                   config_.GetServiceAdminHttpPort(),
                                   config_.GetCustomInfo());

        ErrorCode ec = leader_elector_->SetSelfNodeInfo(node_info);
        if (ec != EC_OK) {
            KVCM_LOG_ERROR("failed to write node info for node_id[%s], ec=%d", node_id.c_str(), ec);
            return false;
        }
        KVCM_LOG_INFO("node info written for node_id[%s]", node_id.c_str());
    }

    return true;
}

std::shared_ptr<CoordinationBackend>
Server::CreateCoordination(const ServerConfig &config, const std::string &, std::string &) {
    return CoordinationBackendFactory::CreateAndInitCoordinationBackend(config.GetCoordinationUri());
}

void Server::ConfigurePromotion() {
    if (config_.MetaReplicationEnabled()) {
        leader_elector_->ConfigureFencedElection([this] { return OnBecomeLeader(); },
                                                 [this](uint64_t, bool ready) {
                                                     if (ready) {
                                                         metadata_ever_served_.store(true);
                                                     }
                                                 });
        return;
    }
    leader_elector_->SetBecomeLeaderHandler([this] { OnBecomeLeader(); });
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
    // Phase reporting must remain live while recovery, cleanup or capacity
    // collection is waiting. GetRoleState only loads an existing atomic.
    role_state_metrics_thread_ = LoopThread::CreateLoopThread(
        [registry = metrics_registry_, weak_role_elector]() {
            if (const auto elector = weak_role_elector.lock()) {
                NodeStatusMetrics::PublishRoleState(registry, elector->GetRoleState());
            }
        },
        config_.metrics_report_interval_ms() * 1000,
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
    if (metadata_replication_ && metrics_registry_) {
        const MetricsTags node_tags{{"replication_group", config_.MetaReplicationGroupId()}};
        metrics_registry_->GetGauge("meta_replication.node_phase", node_tags) = static_cast<int>(metadata_role_.load());
        metrics_registry_->GetGauge("meta_replication.campaign_eligible", node_tags) =
            metadata_campaign_eligible_.load();
        metrics_registry_->GetGauge("meta_replication.recovery_state", node_tags) =
            static_cast<int>(metadata_replication_->GetRecoverySnapshot().state);
        metrics_registry_->GetGauge("meta_replication.local_recovered", node_tags) = metadata_local_recovered_.load();
        metrics_registry_->GetGauge("meta_replication.serving_epoch", node_tags) = leader_elector_->ServingEpoch();
        for (const auto &stream : metadata_replication_->GetSnapshot()) {
            const MetricsTags tags{{"replication_group", config_.MetaReplicationGroupId()},
                                   {"instance_id", stream.instance_id}};
            double published = 0;
            double memory = 0;
            double durable = 0;
            double memory_lag = 0;
            double durable_lag = 0;
            for (size_t i = 0; i < stream.published.size(); ++i) {
                const auto p = stream.published[i];
                const auto m = i < stream.memory.size() ? stream.memory[i] : 0;
                const auto d = i < stream.durable.size() ? stream.durable[i] : 0;
                published += p;
                memory += m;
                durable += d;
                memory_lag += p > m ? p - m : 0;
                durable_lag += p > d ? p - d : 0;
            }
            metrics_registry_->GetGauge("meta_replication.state", tags) = static_cast<int>(stream.state);
            metrics_registry_->GetGauge("meta_replication.published_records", tags) = published;
            metrics_registry_->GetGauge("meta_replication.replica_memory_records", tags) = memory;
            metrics_registry_->GetGauge("meta_replication.replica_durable_records", tags) = durable;
            metrics_registry_->GetGauge("meta_replication.memory_lag_records", tags) = memory_lag;
            metrics_registry_->GetGauge("meta_replication.durable_lag_records", tags) = durable_lag;
            metrics_registry_->GetGauge("meta_replication.backup_quality", tags) =
                static_cast<int>(stream.backup.quality);
            metrics_registry_->GetGauge("meta_replication.backup_dropped_batches", tags) =
                stream.backup.dropped_batches;
            metrics_registry_->GetGauge("meta_replication.backup_failed_batches", tags) = stream.backup.failed_batches;
            if (const auto buffer = std::atomic_load(&metadata_replication_buffer_)) {
                const auto window = buffer->Stats(stream.instance_id);
                metrics_registry_->GetGauge("meta_replication.buffered_records", tags) = window.buffered_records;
                metrics_registry_->GetGauge("meta_replication.buffered_bytes", tags) = window.buffered_bytes;
            }
        }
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

void Server::Stop() {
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
    if (meta_service_) {
        meta_service_->StopAccepting();
    }
    if (optimizer_event_service_) {
        optimizer_event_service_->DisableSubscriptions();
    }
    if (kv_meta_manager_) {
        kv_meta_impl_->DisableLeaderOnlyRequests();
        kv_meta_manager_->CancelMaintenance();
    }

    // Keep the shared Meta completion queue alive until both services finish.
    if (rpc_server_) {
        rpc_server_->Shutdown();
    }
    if (admin_rpc_server_) {
        admin_rpc_server_->Shutdown();
    }
    if (metadata_replica_store_) {
        metadata_replica_store_->Stop();
    }
    KVCM_LOG_INFO("rpc server stopped.");
    // Workers and both network executors must stay alive until accepted requests
    // have finished handing their results back to the transport.
    if (request_executor_) {
        request_executor_->Drain();
    }
    if (meta_service_) {
        meta_service_->WaitForCalls();
        meta_service_->ShutdownCompletionQueueAndJoin();
    }
    if (meta_http_service_) {
        meta_http_service_->Stop();
    }
    KVCM_LOG_INFO("meta http server stopped.");
    if (admin_http_service_) {
        admin_http_service_->Stop();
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
