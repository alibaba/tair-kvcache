#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/master/config/meta_cache_sizing.h"
#include "src/master/manager/delete_limits.h"
#include "src/master/metrics/metrics_registry.h"

namespace kv_cache_manager {

class ServerConfig;

class ServerConfig {
private:
    using EnvironMap = std::unordered_map<std::string, std::string>;

public:
    ServerConfig() = default;
    ServerConfig(int rpc_port, int http_port) : default_service_ports_(rpc_port, http_port) {}
    bool Parse(const std::string &config_file, const EnvironMap &environ);
    bool Check();
    DeleteLimits GetDeleteLimits() const;
    void AddWorkerSetting(const std::string &key) { worker_settings_.emplace(key, ""); }
    const std::string &WorkerSetting(const std::string &key) const { return worker_settings_.at(key); }
    bool MetaReplicationEnabled() const { return meta_replication_enabled_; }
    const std::string &MetaReplicationPeerEndpoint() const { return meta_replication_peer_endpoint_; }
    const std::vector<std::string> &MetaReplicationMembers() const { return meta_replication_members_; }
    std::optional<uint32_t> MetaReplicationLocalSlot() const { return meta_replication_local_slot_; }
    const std::string &MetaReplicationTopologyId() const { return meta_replication_topology_id_; }
    bool MetaReplicationMulti() const { return !meta_replication_members_.empty(); }
    const std::string &MetaReplicationGroupId() const { return meta_replication_group_id_; }
    const std::string &MetaReplicationBaselineId() const { return meta_replication_baseline_id_; }
    const std::string &MetaReplicationStorageUri() const { return meta_replication_storage_uri_; }
    std::string MetaReplicationStorageDirectory() const;
    uint32_t MetaReplicationBufferRecords() const { return meta_replication_buffer_records_; }
    uint64_t MetaReplicationBufferBytes() const { return meta_replication_buffer_bytes_; }
    uint32_t MetaReplicationMaxBatchBytes() const { return meta_replication_max_batch_bytes_; }
    uint32_t MetaReplicationMaxBatchRecords() const { return meta_replication_max_batch_records_; }
    uint32_t MetaReplicationRpcTimeoutMs() const { return meta_replication_rpc_timeout_ms_; }
    uint32_t MetaHandoffTimeoutMs() const { return meta_handoff_timeout_ms_; }
    const std::string &MetaRestartLeaseFile() const { return meta_restart_lease_file_; }
    uint32_t MetaReplicationRetryIntervalMs() const { return meta_replication_retry_interval_ms_; }
    uint32_t MetaReplicationWorkerCount() const { return meta_replication_worker_count_; }
    bool MetaRecoveryEnabled() const { return meta_recovery_enabled_; }
    bool NacosSingleStandby() const {
        return MetaRecoveryEnabled() && !MetaReplicationMulti() && coordination_uri_.rfind("nacos://", 0) == 0;
    }
    const std::string &MetaRecoveryWorkDirectory() const { return meta_recovery_work_directory_; }
    uint64_t MetaRecoverySpillBytes() const { return meta_recovery_spill_bytes_; }
    uint64_t MetaRecoveryInboxBytes() const { return meta_recovery_inbox_bytes_; }
    uint32_t MetaRecoveryTimeoutMs() const { return meta_recovery_timeout_ms_; }
    uint32_t MetaRecoveryRetryIntervalMs() const { return meta_recovery_retry_interval_ms_; }
    uint64_t MetaRecoveryMaxSnapshotBytes() const { return meta_recovery_max_snapshot_bytes_; }
    uint64_t MetaRecoveryMinFreeBytes() const { return meta_recovery_min_free_bytes_; }
    uint32_t MetaRecoveryChunkBytes() const { return meta_recovery_chunk_bytes_; }
    uint64_t MetaRecoveryBytesPerSecond() const { return meta_recovery_bytes_per_second_; }
    uint32_t MetaRecoveryScanBatchSize() const { return meta_recovery_scan_batch_size_; }
    uint32_t MetaRecoveryScanWorkers() const { return meta_recovery_scan_workers_; }
    uint32_t MetaRecoveryReplayWorkers() const { return meta_recovery_replay_workers_; }

public:
    const std::string &GetRegistryStorageUri() const { return registry_storage_uri_; }
    const std::string &GetCoordinationUri() const { return coordination_uri_; }
    const std::string &GetLeaderElectorNodeId() const { return leader_elector_node_id_; }
    int64_t GetLeaderElectorLeaseMs() const {
        return leader_elector_lease_ms_.value_or(coordination_uri_.rfind("nacos://", 0) == 0 ? 10000 : 30000);
    }
    int64_t GetLeaderElectorLoopIntervalMs() const { return leader_elector_loop_interval_ms_; }
    int32_t GetServiceIoThreadNum() const { return service_io_thread_num_; }
    uint32_t ResolveServiceIoThreadNum(unsigned int hardware_threads) const;
    int32_t GetServiceGrpcMaxThreads() const { return service_grpc_max_threads_; }
    int32_t GetServiceGrpcMaxReceiveMessageBytes() const { return service_grpc_max_receive_message_bytes_; }
    uint64_t GetServiceGrpcMemoryQuotaBytes() const { return service_grpc_memory_quota_bytes_; }
    uint32_t GetHttpReportEventBodyBudgetBytes() const { return http_report_event_body_budget_bytes_; }
    uint32_t GetServiceGrpcCqThreadNum() const { return service_grpc_cq_thread_num_; }
    uint32_t ResolveServiceGrpcCqThreadNum(unsigned int hardware_threads) const;
    uint32_t GetServiceWorkerThreadNum() const { return service_worker_thread_num_; }
    uint32_t ResolveServiceWorkerThreadNum(double effective_cpus) const;
    uint32_t GetServiceWorkerQueueCapacity() const { return service_worker_queue_capacity_; }
    uint32_t ResolveFastPathWorkerThreadNum(uint32_t total) const;
    uint32_t GetFastPathWorkerQueueCapacity() const { return fast_path_worker_queue_capacity_; }
    const std::string &GetServiceWorkerShutdownMode() const { return service_worker_shutdown_mode_; }
    void SetServicePorts(int32_t rpc, int32_t http, int32_t admin_rpc, int32_t admin_http) {
        service_rpc_port_ = rpc;
        service_http_port_ = http;
        service_admin_rpc_port_ = admin_rpc;
        service_admin_http_port_ = admin_http;
    }
    int32_t GetServiceRpcPort() const { return service_rpc_port_; }
    int32_t GetServiceHttpPort() const { return service_http_port_; }
    int32_t GetServiceAdminRpcPort() const { return service_admin_rpc_port_; }
    int32_t GetServiceAdminHttpPort() const { return service_admin_http_port_; }
    bool IsKvMetaEnabled() const { return kv_meta_enabled_; }
    bool IsEnableDebugService() const { return enable_debug_service_; }
    uint32_t GetLogLevel() const { return log_level_; }
    bool IncludeAccessLogPayload() const { return include_access_log_payload_; }
    bool IsReportEventFullAccessLogEnabled() const { return report_event_full_access_log_; }
    bool IsGetHostCacheStateFullAccessLogEnabled() const { return get_host_cache_state_full_access_log_; }
    const std::string &startup_config() const { return startup_config_; }
    int32_t GetSchedulePlanExecutorThreadCount() { return schedule_plan_executor_thread_count_; }
    uint32_t GetSchedulePlanMigrationWorkerBudget() const { return schedule_plan_migration_worker_budget_; }
    double GetMaxTotalIndexCapacityRatio() const { return max_total_index_capacity_ratio_; }
    uint32_t GetMetaQueryWorkerCount() const { return meta_query_worker_count_; }
    uint32_t GetMetaQueryParallelThreshold() const { return meta_query_parallel_threshold_; }
    uint32_t GetMetaQueryChunkSize() const { return meta_query_chunk_size_; }
    uint32_t GetWriteLocationManagerSessionShardCount() const { return write_location_manager_session_shard_count_; }
    uint32_t GetWriteLocationManagerLocationShardCount() const { return write_location_manager_location_shard_count_; }
    uint64_t GetCacheReclaimerKeySamplingSizeTotal() { return cache_reclaimer_key_sampling_size_total_; }
    uint64_t GetCacheReclaimerKeySamplingSizePerTask() { return cache_reclaimer_key_sampling_size_per_task_; }
    uint64_t GetCacheReclaimerDelBatchSize() { return cache_reclaimer_del_batch_size_; }
    uint32_t GetCacheReclaimerIdleIntervalMs() { return cache_reclaimer_idle_interval_ms_; }
    uint32_t GetCacheReclaimerWorkerSize() { return cache_reclaimer_worker_size_; }
    uint64_t GetCacheReclaimerInflightDeleteTimeoutMs() const { return cache_reclaimer_inflight_delete_timeout_ms_; }
    uint64_t GetCacheReclaimerPendingLocationLimitPerGroupType() const {
        return cache_reclaimer_pending_location_limit_per_group_type_;
    }
    uint64_t GetFreeBusyInitialBackoffMs() const { return free_busy_initial_backoff_ms_; }
    uint64_t GetFreeBusyRetryMemoryLimitBytes() const { return free_busy_retry_memory_limit_bytes_; }
    uint64_t GetCacheReclaimerPendingBytesLimitPerGroupType() const {
        return cache_reclaimer_pending_bytes_limit_per_group_type_;
    }
    uint64_t GetCacheReclaimerPendingDeleteHandlerLimit() const {
        return cache_reclaimer_pending_delete_handler_limit_;
    }
    uint64_t GetCacheReclaimerPendingBytesLimit() const { return cache_reclaimer_pending_bytes_limit_; }
    uint64_t GetCacheReclaimerGroupLruMaxSamplingSize() const { return cache_reclaimer_group_lru_max_sampling_size_; }
    uint64_t GetCacheReclaimerGroupLruMinSamplingRatio() const { return cache_reclaimer_group_lru_min_sampling_ratio_; }
    uint64_t GetCacheReclaimerGroupLruRecoverSamplingRatioPct() const {
        return cache_reclaimer_group_lru_recover_sampling_ratio_pct_;
    }
    uint64_t GetCacheReclaimerRecoverKeySamplingSizePerTask() const {
        return cache_reclaimer_recover_key_sampling_size_per_task_;
    }
    uint64_t GetCacheReclaimerGroupLruMaxDeleteRequestsPerRound() const {
        return cache_reclaimer_group_lru_max_delete_requests_per_round_;
    }
    bool IsCacheGcEnabled() const { return cache_gc_enabled_; }
    int64_t GetCacheGcScanIntervalMs() const { return cache_gc_scan_interval_ms_; }
    int64_t GetCacheGcRoundPauseMs() const { return cache_gc_round_pause_ms_; }
    uint64_t GetCacheGcScanBatchSize() const { return cache_gc_scan_batch_size_; }
    int64_t GetCacheGcOrphanWritingGracePeriodMs() const { return cache_gc_orphan_writing_grace_period_ms_; }
    uint64_t GetCacheGcMaxInflightDeleteRequests() const { return cache_gc_max_inflight_delete_requests_; }
    bool IsCacheGcEventReportCleanupEnabled() const { return cache_gc_event_report_cleanup_enabled_; }
    bool IsCacheGcEventReportCleanupDuringRecoverEnabled() const {
        return cache_gc_event_report_cleanup_during_recover_enabled_;
    }
    uint64_t GetCacheGcEventReportActionBatchSize() const { return cache_gc_event_report_action_batch_size_; }
    const std::string &metrics_reporter_type() { return metrics_reporter_type_; }
    const std::string &metrics_reporter_config() { return metrics_reporter_config_; }
    const std::string &metrics_prefix() const { return metrics_prefix_; }
    const MetricsTags &metrics_common_tags() const { return metrics_common_tags_; }
    const MetricsTags &prometheus_common_tags() const { return prometheus_common_tags_; }
    int64_t metrics_report_interval_ms() { return metrics_report_interval_ms_; }
    bool redis_health_probe_enabled() const { return redis_health_probe_enabled_; }
    bool enable_prometheus() const { return enable_prometheus_; }
    const std::string &prometheus_prefix() const { return prometheus_prefix_; }
    const std::string &event_publishers_configs() { return event_publishers_configs_; }
    const std::string &GetAdvertisedHost() const { return advertised_host_; }
    const std::string &GetCustomInfo() const { return custom_info_; }
    const std::string &GetRevisitIntervalBuckets() const { return revisit_interval_buckets_; }

    // Parse revisit_interval_buckets config string into sorted vector of doubles.
    // Returns empty vector if config is empty or invalid. Caller is responsible
    // for applying default boundaries when the result is empty.
    static std::vector<double> ParseRevisitIntervalBuckets(const std::string &buckets_str);

    // Default bucket boundaries (seconds) for revisit interval histogram.
    // 13 boundaries → 14 buckets including +Inf.
    static const std::vector<double> &GetDefaultRevisitIntervalBuckets();

private:
    void UpdateDefaultConfig();
    bool ApplySetting(const std::string &key, const std::string &value, int line = 0);
    bool ParseFromFile(const std::string &config_file);
    bool ParseFromEnviron(const EnvironMap &environ);
    void UpdateEnviron(EnvironMap &environ);
    bool ResolveMetricsEnvTags();
    void ResolveMetricsPrefix();

private:
    // At 10k four-block Match requests/s, a 6 ms burst is 60 arrivals. Round up to 64
    // waiting slots, separate from running workers, to limit backlog for a 30 ms budget.
    // This is a burst allowance, not a latency bound. Tune for the actual workload.
    static constexpr double kDefaultFastPathRatio = 0.2;
    static constexpr uint32_t kDefaultFastQueueCapacity = 64;
    static constexpr int32_t kDefaultGrpcMaxReceiveMessageBytes = 64 * 1024 * 1024;

    std::string registry_storage_uri_;
    std::pair<int, int> default_service_ports_{0, 0};
    EnvironMap worker_settings_;
    bool meta_replication_enabled_ = false;
    std::string meta_replication_peer_endpoint_;
    std::vector<std::string> meta_replication_members_;
    std::optional<uint32_t> meta_replication_local_slot_;
    std::string meta_replication_topology_id_;
    std::string meta_replication_group_id_;
    std::string meta_replication_baseline_id_;
    std::string meta_replication_storage_uri_;
    uint32_t meta_replication_buffer_records_ = 102400;
    uint64_t meta_replication_buffer_bytes_ = 64ULL * 1024 * 1024;
    uint32_t meta_replication_max_batch_bytes_ = 4 * 1024 * 1024;
    uint32_t meta_replication_max_batch_records_ = 4096;
    uint32_t meta_replication_rpc_timeout_ms_ = 1000;
    uint32_t meta_handoff_timeout_ms_ = 2000;
    std::string meta_restart_lease_file_;
    uint32_t meta_replication_retry_interval_ms_ = 100;
    uint32_t meta_replication_worker_count_ = 2;
    bool meta_recovery_enabled_ = true;
    std::string meta_recovery_work_directory_;
    uint64_t meta_recovery_spill_bytes_ = 0;
    uint64_t meta_recovery_inbox_bytes_ = 256ULL * 1024 * 1024;
    uint32_t meta_recovery_timeout_ms_ = 300000;
    uint32_t meta_recovery_retry_interval_ms_ = 1000;
    uint64_t meta_recovery_max_snapshot_bytes_ = 1ULL << 40;
    uint64_t meta_recovery_min_free_bytes_ = 0;
    uint32_t meta_recovery_chunk_bytes_ = 1u << 20;
    uint64_t meta_recovery_bytes_per_second_ = 64ULL * 1024 * 1024;
    uint32_t meta_recovery_scan_batch_size_ = 1000;
    uint32_t meta_recovery_scan_workers_ = 4;
    uint32_t meta_recovery_replay_workers_ = 1;
    std::string coordination_uri_;
    std::string leader_elector_node_id_;
    std::optional<int64_t> leader_elector_lease_ms_;
    int64_t leader_elector_loop_interval_ms_ = 0;
    int32_t service_io_thread_num_ = 0;
    int32_t service_grpc_max_threads_ = 0;
    int32_t service_grpc_max_receive_message_bytes_ = kDefaultGrpcMaxReceiveMessageBytes;
    uint64_t service_grpc_memory_quota_bytes_ = 0;
    uint32_t http_report_event_body_budget_bytes_ = 0;
    uint32_t service_grpc_cq_thread_num_ = 0;
    uint32_t service_worker_thread_num_ = 0;
    uint32_t service_worker_queue_capacity_ = 2048;
    double fast_path_ratio_ = kDefaultFastPathRatio;
    uint32_t fast_path_worker_queue_capacity_ = kDefaultFastQueueCapacity;
    std::string service_worker_shutdown_mode_ = "discard_pending";
    int32_t service_rpc_port_ = 0;
    int32_t service_http_port_ = 0;
    int32_t service_admin_rpc_port_ = 0;
    int32_t service_admin_http_port_ = 0;
    // Disabled by default. When enabled, KVMeta is registered on the primary
    // gRPC listener without changing the fixed-block MetaService protocol.
    bool kv_meta_enabled_ = false;
    bool enable_debug_service_ = false;
    uint32_t log_level_ = 0;
    bool include_access_log_payload_ = false;
    bool report_event_full_access_log_ = false;
    bool get_host_cache_state_full_access_log_ = false;
    std::string startup_config_;
    int32_t schedule_plan_executor_thread_count_ = 0;
    uint32_t schedule_plan_migration_worker_budget_ = 0;
    // Master startup limit on the share of effective memory reserved for local indexes across all groups.
    double max_total_index_capacity_ratio_ = kDefaultMaxTotalIndexCapacityRatio;
    uint32_t meta_query_worker_count_ = 0;
    uint32_t meta_query_parallel_threshold_ = 0;
    uint32_t meta_query_chunk_size_ = 0;
    uint32_t write_location_manager_session_shard_count_ = 0;
    uint32_t write_location_manager_location_shard_count_ = 0;
    uint64_t cache_reclaimer_key_sampling_size_total_ = 0;
    uint64_t cache_reclaimer_key_sampling_size_per_task_ = 0;
    uint64_t cache_reclaimer_del_batch_size_ = 0;
    uint32_t cache_reclaimer_idle_interval_ms_ = 0;
    uint32_t cache_reclaimer_worker_size_ = 0;
    uint64_t cache_reclaimer_inflight_delete_timeout_ms_ = 0;
    uint64_t cache_reclaimer_pending_location_limit_per_group_type_ = 0;
    uint32_t free_busy_initial_backoff_ms_{50};
    uint32_t free_busy_max_backoff_ms_{DeleteLimits::kDefaultMaxBackoffMs};
    uint64_t free_busy_retry_memory_limit_bytes_{DeleteLimits::kDefaultRetryMemoryLimitBytes};
    uint64_t cache_reclaimer_pending_bytes_limit_per_group_type_ = 0;
    uint64_t cache_reclaimer_pending_delete_handler_limit_ = 0;
    uint64_t cache_reclaimer_pending_bytes_limit_ = 0;
    uint64_t cache_reclaimer_group_lru_max_sampling_size_ = 0;
    uint64_t cache_reclaimer_group_lru_min_sampling_ratio_ = 0;
    uint64_t cache_reclaimer_group_lru_recover_sampling_ratio_pct_ = 0;
    uint64_t cache_reclaimer_recover_key_sampling_size_per_task_ = 0;
    uint64_t cache_reclaimer_group_lru_max_delete_requests_per_round_ = 0;
    bool cache_gc_enabled_ = true;
    int64_t cache_gc_scan_interval_ms_ = 0;
    int64_t cache_gc_round_pause_ms_ = 0;
    uint64_t cache_gc_scan_batch_size_ = 0;
    int64_t cache_gc_orphan_writing_grace_period_ms_ = 0;
    uint64_t cache_gc_max_inflight_delete_requests_ = 0;
    bool cache_gc_event_report_cleanup_enabled_ = true;
    bool cache_gc_event_report_cleanup_during_recover_enabled_ = true;
    uint64_t cache_gc_event_report_action_batch_size_ = 0;
    std::string metrics_reporter_type_ = "local";
    std::string metrics_reporter_config_;
    std::string metrics_prefix_;
    std::string metrics_env_tag_mappings_;
    MetricsTags metrics_common_tags_;
    MetricsTags prometheus_common_tags_;
    int64_t metrics_report_interval_ms_ = 0;
    bool redis_health_probe_enabled_ = true;
    bool enable_prometheus_ = true;
    std::string prometheus_prefix_override_;
    std::string prometheus_prefix_ = "kvcm";
    std::string event_publishers_configs_;
    std::string advertised_host_;
    std::string custom_info_;
    std::string revisit_interval_buckets_;

private:
    using SettingFunction = std::function<bool(const std::string &, ServerConfig *config)>;
    static SettingFunction DeleteLimitSetting(const char *name);
    std::unordered_map<std::string, uint64_t> delete_limit_overrides_;
    static std::unordered_map<std::string, SettingFunction> kSettingsMap;
};

} // namespace kv_cache_manager
