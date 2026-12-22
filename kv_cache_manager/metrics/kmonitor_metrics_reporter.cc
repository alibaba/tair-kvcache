#include "kv_cache_manager/metrics/kmonitor_metrics_reporter.h"

#include <atomic>
#include <limits>
#include <shared_mutex>
#include <unordered_map>

#include "kmonitor/client/KMonitorFactory.h"
#include "kmonitor/client/MetricsReporter.h"
#include "kv_cache_manager/common/common_util.h"
#include "kv_cache_manager/common/env_util.h"
#include "kv_cache_manager/common/logger.h"
#include "kv_cache_manager/common/string_util.h"
#include "kv_cache_manager/config/registry_manager.h"
#include "kv_cache_manager/data_storage/data_storage_manager.h"
#include "kv_cache_manager/manager/cache_manager.h"
#include "kv_cache_manager/manager/cache_reclaimer.h"
#include "kv_cache_manager/manager/schedule_plan_executor.h"
#include "kv_cache_manager/metrics/kmon_param.h"
#include "kv_cache_manager/metrics/metrics_collector.h"
#include "kv_cache_manager/metrics/metrics_registry.h"

namespace kv_cache_manager {

namespace {

// void stopKmonitorFactory() { kmonitor::KMonitorFactory::Shutdown(); }

void setHippoTags(kmonitor::MetricsConfig &config) {
    if (std::getenv("HIPPO_ROLE")) {
        auto host_ip = EnvUtil::GetEnv("HIPPO_SLAVE_IP", "");
        config.AddGlobalTag("host_ip", host_ip);
        config.AddGlobalTag("container_ip", EnvUtil::GetEnv("RequestedIP", host_ip));
        config.AddGlobalTag("hippo_role", EnvUtil::GetEnv("HIPPO_ROLE", ""));
        config.AddGlobalTag("hippo_app", EnvUtil::GetEnv("HIPPO_APP", ""));
        config.AddGlobalTag("hippo_group", EnvUtil::GetEnv("HIPPO_SERVICE_NAME", ""));
    }
}

} // namespace

#define DECLARE_METRICS(group, name) std::unique_ptr<kmonitor::MutableMetric> group##_##name##_metrics;

struct KmonitorMetricsReporter::Context {
    kmonitor::KMonitor *kmonitor = nullptr;

    /* ===================== per query metrics ====================== */

    DECLARE_METRICS(grpc, response_qps);

    // service metrics
    DECLARE_METRICS(service, qps);
    DECLARE_METRICS(service, query_rt_us);
    DECLARE_METRICS(service, error_qps);
    DECLARE_METRICS(service, request_queue_size);

    // manager metrics metrics
    DECLARE_METRICS(manager, request_key_count);
    DECLARE_METRICS(manager, prefix_match_len);
    DECLARE_METRICS(manager, get_cache_location_query_block_counter);
    DECLARE_METRICS(manager, get_cache_location_hit_block_counter);
    DECLARE_METRICS(manager, prefix_match_time_us);
    DECLARE_METRICS(manager, batch_get_time_us);
    DECLARE_METRICS(manager, lock_write_location_retry_times);
    DECLARE_METRICS(manager, write_cache_io_cost_us);
    DECLARE_METRICS(manager, filter_write_cache_time_us);
    DECLARE_METRICS(manager, gen_write_location_us);
    DECLARE_METRICS(manager, put_write_location_manager_us);
    DECLARE_METRICS(manager, batch_get_location_time_us);
    DECLARE_METRICS(manager, batch_add_location_time_us);
    DECLARE_METRICS(manager, batch_update_location_time_us);

    // meta searcher metrics
    DECLARE_METRICS(meta_searcher, indexer_get_time_us);
    DECLARE_METRICS(meta_searcher, candidate_check_time_us);
    DECLARE_METRICS(meta_searcher, select_merge_time_us);
    DECLARE_METRICS(meta_searcher, host_projection_time_us);
    DECLARE_METRICS(meta_searcher, host_prefix_reduce_time_us);
    DECLARE_METRICS(meta_searcher, indexer_read_modify_write_block_time_us);
    DECLARE_METRICS(meta_searcher, indexer_read_modify_write_location_time_us);
    DECLARE_METRICS(meta_searcher, index_serialize_time_us);
    DECLARE_METRICS(meta_searcher, index_deserialize_time_us);
    DECLARE_METRICS(meta_searcher, indexer_query_times);

    // meta indexer metrics
    DECLARE_METRICS(meta_indexer, query_key_count);
    DECLARE_METRICS(meta_indexer, query_batch_num);
    DECLARE_METRICS(meta_indexer, put_io_time_us);
    DECLARE_METRICS(meta_indexer, upsert_io_time_us);
    DECLARE_METRICS(meta_indexer, lock_wait_time_us);
    DECLARE_METRICS(meta_indexer, lock_hold_time_us);
    DECLARE_METRICS(meta_indexer, delete_io_time_us);
    DECLARE_METRICS(meta_indexer, get_io_time_us);
    DECLARE_METRICS(meta_indexer, rand_io_time_us);
    DECLARE_METRICS(meta_indexer, rmw_get_io_time_us);
    DECLARE_METRICS(meta_indexer, read_modify_write_put_key_count);
    DECLARE_METRICS(meta_indexer, read_modify_write_update_key_count);
    DECLARE_METRICS(meta_indexer, read_modify_write_skip_key_count);
    DECLARE_METRICS(meta_indexer, read_modify_write_delete_key_count);
    DECLARE_METRICS(meta_indexer, async_enqueue_timeout_key_count);
    DECLARE_METRICS(meta_indexer, async_enqueue_time_us);
    DECLARE_METRICS(meta_indexer, cache_backend_put_time_us);
    DECLARE_METRICS(meta_indexer, cache_backend_upsert_time_us);
    DECLARE_METRICS(meta_indexer, cache_backend_delete_time_us);

    // data storage metrics
    DECLARE_METRICS(data_storage, create_qps);
    DECLARE_METRICS(data_storage, create_keys_qps);
    DECLARE_METRICS(data_storage, create_time_us);

    /* ==================== intervallic metrics ===================== */

    // Meta request executor metrics
    DECLARE_METRICS(service, report_event_body_budget_bytes);
    DECLARE_METRICS(service, report_event_body_in_flight_bytes);
    DECLARE_METRICS(service, report_event_body_budget_rejected);
    DECLARE_METRICS(service, request_queue_length);
    DECLARE_METRICS(service, request_queue_length_max);
    DECLARE_METRICS(service, request_queue_length_avg);
    DECLARE_METRICS(service, request_queue_capacity);
    DECLARE_METRICS(service, request_wait_time_us_max);
    DECLARE_METRICS(service, request_wait_time_us_avg);
    DECLARE_METRICS(service, request_execution_time_us_max);
    DECLARE_METRICS(service, request_execution_time_us_avg);
    DECLARE_METRICS(service, request_completed);
    DECLARE_METRICS(service, request_running);
    DECLARE_METRICS(service, request_rejected);
    DECLARE_METRICS(service, request_discarded);
    DECLARE_METRICS(service, request_queue_wait_seconds_bucket);
    DECLARE_METRICS(service, request_queue_wait_seconds_sum);
    DECLARE_METRICS(service, request_queue_wait_seconds_count);

    // meta indexer metrics
    DECLARE_METRICS(meta_indexer, total_key_count);
    DECLARE_METRICS(meta_indexer, total_location_count);
    DECLARE_METRICS(meta_indexer, total_cache_usage);

    // data storage metrics
    DECLARE_METRICS(data_storage, healthy_status);
    DECLARE_METRICS(data_storage, writable_status);
    DECLARE_METRICS(data_storage, storage_usage_ratio);
    DECLARE_METRICS(data_storage, total_capacity_bytes);
    DECLARE_METRICS(data_storage, write_bytes_dispatched_total);

    // schedule plan executor metrics
    DECLARE_METRICS(scheduler_plan_executor, waiting_task_count);
    DECLARE_METRICS(scheduler_plan_executor, executing_task_count);

    // cache reclaimer metrics
    DECLARE_METRICS(cache_reclaimer, reclaim_cron_count);
    DECLARE_METRICS(cache_reclaimer, reclaim_job_count);
    DECLARE_METRICS(cache_reclaimer, block_submit_count);
    DECLARE_METRICS(cache_reclaimer, sub_block_cascade_reclaim_count);
    DECLARE_METRICS(cache_reclaimer, location_submit_count);
    DECLARE_METRICS(cache_reclaimer, block_del_count);
    DECLARE_METRICS(cache_reclaimer, location_del_count);
    DECLARE_METRICS(cache_reclaimer, credit_timeout_count);
    DECLARE_METRICS(cache_reclaimer, pending_limit_reject_count);
    DECLARE_METRICS(cache_reclaimer, duplicate_pending_location_filtered_count);
    DECLARE_METRICS(cache_reclaimer, reclaim_no_progress_backoff_count);
    DECLARE_METRICS(cache_reclaimer, delete_submit_count);
    DECLARE_METRICS(cache_reclaimer, delete_complete_count);
    DECLARE_METRICS(cache_reclaimer, delete_fail_count);
    DECLARE_METRICS(cache_reclaimer, fair_plan_count);
    DECLARE_METRICS(cache_reclaimer, fair_planned_batch_count);
    DECLARE_METRICS(cache_reclaimer, fair_planned_sample_count);
    DECLARE_METRICS(cache_reclaimer, fair_zero_weight_skip_count);
    DECLARE_METRICS(cache_reclaimer, fair_plan_truncated_count);
    DECLARE_METRICS(cache_reclaimer, fair_plan_truncated_instance_count);
    DECLARE_METRICS(cache_reclaimer, fair_item_capped_count);
    DECLARE_METRICS(cache_reclaimer, fair_sampling_size_normalized_count);
    DECLARE_METRICS(cache_reclaimer, fair_rotation_resume_count);
    DECLARE_METRICS(cache_reclaimer, fair_rotation_advance_count);
    DECLARE_METRICS(cache_reclaimer, group_lru_plan_count);
    DECLARE_METRICS(cache_reclaimer, group_lru_partial_plan_count);
    DECLARE_METRICS(cache_reclaimer, group_lru_plan_failure_count);
    DECLARE_METRICS(cache_reclaimer, group_lru_eligible_instance_count);
    DECLARE_METRICS(cache_reclaimer, group_lru_started_instance_count);
    DECLARE_METRICS(cache_reclaimer, group_lru_collected_instance_count);
    DECLARE_METRICS(cache_reclaimer, group_lru_skipped_instance_count);
    DECLARE_METRICS(cache_reclaimer, group_lru_failed_instance_count);
    DECLARE_METRICS(cache_reclaimer, group_lru_sampled_key_count);
    DECLARE_METRICS(cache_reclaimer, group_lru_candidate_count);
    DECLARE_METRICS(cache_reclaimer, group_lru_selected_block_count);
    DECLARE_METRICS(cache_reclaimer, group_lru_submitted_block_count);
    DECLARE_METRICS(cache_reclaimer, group_lru_invalid_time_count);
    DECLARE_METRICS(cache_reclaimer, group_lru_delete_request_count);
    DECLARE_METRICS(cache_reclaimer, group_lru_request_limit_count);
    DECLARE_METRICS(cache_reclaimer, group_lru_watermark_stop_count);
    DECLARE_METRICS(cache_reclaimer, group_lru_scope_change_stop_count);
    DECLARE_METRICS(cache_reclaimer, group_lru_backpressure_stop_count);
    DECLARE_METRICS(cache_reclaimer, group_lru_deadline_count);
    DECLARE_METRICS(cache_reclaimer, group_lru_collect_duration_us);
    DECLARE_METRICS(cache_reclaimer, group_lru_sort_duration_us);
    DECLARE_METRICS(cache_reclaimer, group_lru_submit_duration_us);

    DECLARE_METRICS(cache_reclaimer, reclaim_cron_duration_us);
    DECLARE_METRICS(cache_reclaimer, reclaim_quota_duration_us);
    DECLARE_METRICS(cache_reclaimer, reclaim_job_duration_us);
    DECLARE_METRICS(cache_reclaimer, reclaim_res_duration_us);
    DECLARE_METRICS(cache_reclaimer, reclaim_lru_sample_duration_us);
    DECLARE_METRICS(cache_reclaimer, reclaim_lru_batch_duration_us);
    DECLARE_METRICS(cache_reclaimer, reclaim_lru_filter_duration_us);
    DECLARE_METRICS(cache_reclaimer, reclaim_lru_submit_duration_us);
    DECLARE_METRICS(cache_reclaimer, pending_delete_handler_count);
    DECLARE_METRICS(cache_reclaimer, pending_location_count);
    DECLARE_METRICS(cache_reclaimer, pending_delete_bytes);
    DECLARE_METRICS(cache_reclaimer, credited_delete_bytes);
    DECLARE_METRICS(cache_reclaimer, predicted_deleted_key_count);
    DECLARE_METRICS(cache_reclaimer, oldest_pending_request_age_ms);
    DECLARE_METRICS(cache_reclaimer, fair_effective_instance_count);
    DECLARE_METRICS(cache_reclaimer, fair_planned_instance_count);
    DECLARE_METRICS(cache_reclaimer, fair_sampled_instance_count);
    DECLARE_METRICS(cache_reclaimer, fair_submitted_instance_count);

    DECLARE_METRICS(cache_reclaimer, reclaim_batch_lru_age_min_us);
    DECLARE_METRICS(cache_reclaimer, reclaim_batch_lru_age_max_us);
    DECLARE_METRICS(cache_reclaimer, reclaim_batch_lru_age_avg_us);
    DECLARE_METRICS(cache_reclaimer, reclaim_batch_create_age_min_us);
    DECLARE_METRICS(cache_reclaimer, reclaim_batch_create_age_max_us);
    DECLARE_METRICS(cache_reclaimer, reclaim_batch_create_age_avg_us);

    // cache garbage collector metrics
    DECLARE_METRICS(cache_gc, scan_round_count);
    DECLARE_METRICS(cache_gc, scan_key_count);
    DECLARE_METRICS(cache_gc, candidate_count);
    DECLARE_METRICS(cache_gc, candidate_dropped_count);
    DECLARE_METRICS(cache_gc, delete_target_count);
    DECLARE_METRICS(cache_gc, delete_result_count);
    DECLARE_METRICS(cache_gc, operation_error_count);
    DECLARE_METRICS(cache_gc, inflight_delete_count);
    DECLARE_METRICS(cache_gc, inflight_delete_age_ms);
    DECLARE_METRICS(cache_gc, round_duration_ms);
    DECLARE_METRICS(cache_gc, event_report_probe_count);
    DECLARE_METRICS(cache_gc, event_report_probe_unknown_count);
    DECLARE_METRICS(cache_gc, event_report_delete_location_count);

    // cache manager
    DECLARE_METRICS(cache_manager, write_location_expire_size);
    DECLARE_METRICS(cache_manager, sub_block_bind_ok_count);
    DECLARE_METRICS(cache_manager, sub_block_bind_dup_count);
    DECLARE_METRICS(cache_manager, sub_block_bind_skip_count);
    DECLARE_METRICS(cache_manager, sub_block_fifo_evict_count);
    DECLARE_METRICS(cache_manager, sub_block_fifo_reclaim_count);
    DECLARE_METRICS(cache_manager, sub_block_query_hit_count);
    DECLARE_METRICS(cache_manager, sub_block_query_miss_count);
    DECLARE_METRICS(cache_manager, write_commit_full_prefill_blocks);
    DECLARE_METRICS(cache_manager, write_commit_full_prefill_bytes);
    DECLARE_METRICS(cache_manager, write_commit_full_decode_blocks);
    DECLARE_METRICS(cache_manager, write_commit_full_decode_bytes);
    DECLARE_METRICS(cache_manager, write_commit_full_other_blocks);
    DECLARE_METRICS(cache_manager, write_commit_full_other_bytes);
    DECLARE_METRICS(cache_manager, write_commit_sub_prefill_blocks);
    DECLARE_METRICS(cache_manager, write_commit_sub_prefill_bytes);
    DECLARE_METRICS(cache_manager, write_commit_sub_decode_blocks);
    DECLARE_METRICS(cache_manager, write_commit_sub_decode_bytes);
    DECLARE_METRICS(cache_manager, write_commit_sub_other_blocks);
    DECLARE_METRICS(cache_manager, write_commit_sub_other_bytes);
    DECLARE_METRICS(cache_manager_group, usage_ratio);
    DECLARE_METRICS(cache_manager_group, reference_capacity);
    DECLARE_METRICS(cache_manager_group, total_bytes_limit_enabled);
    DECLARE_METRICS(cache_manager_group_storage, usage_bytes);
    DECLARE_METRICS(cache_manager_group_storage, effective_quota);
    DECLARE_METRICS(cache_manager_group_storage, usage_ratio);
    DECLARE_METRICS(cache_manager_group_storage, refresh_success);
    DECLARE_METRICS(cache_manager_group_storage, last_success_time_s);
    DECLARE_METRICS(cache_manager_instance, key_count);
    DECLARE_METRICS(cache_manager_instance, location_count);
    DECLARE_METRICS(cache_manager_instance, byte_size);
    DECLARE_METRICS(cache_manager_instance, meta_cache_usage);
    DECLARE_METRICS(cache_manager_instance, async_queue_max_size);
    DECLARE_METRICS(cache_manager_instance, async_queue_avg_size);
    DECLARE_METRICS(cache_manager_instance, async_flush_key_count);
    DECLARE_METRICS(cache_manager_instance, async_batch_flush_time_us);
    DECLARE_METRICS(cache_manager_instance, async_pipeline_error_count);
    DECLARE_METRICS(cache_manager_instance, async_dropped_key_count);
    DECLARE_METRICS(cache_manager_instance, async_dropped_metadata_count);
    DECLARE_METRICS(cache_manager_instance, max_lru_age_us);
    DECLARE_METRICS(cache_manager_instance, event_report_location_lifetime_min_us);
    DECLARE_METRICS(cache_manager_instance, event_report_location_lifetime_max_us);
    DECLARE_METRICS(cache_manager_instance, event_report_location_lifetime_avg_us);

    struct MapHashFunc {
        size_t operator()(const std::map<std::string, std::string> &m) const noexcept {
            size_t hash = 0;
            for (const auto &pair : m) {
                hash ^= (std::hash<std::string>()(pair.first) ^ (std::hash<std::string>()(pair.second) << 1));
            }
            return hash;
        }
    };

    mutable std::shared_mutex mutex_;
    std::unordered_map<MetricsTags, kmonitor::MetricsTags, MapHashFunc> tag_cache_;

    kmonitor::MetricsTags GetKmonitorTags(const MetricsTags &base_tags) {
        {
            std::shared_lock read_guard(mutex_);
            auto iter = tag_cache_.find(base_tags);
            if (LIKELY(iter != tag_cache_.end())) {
                return iter->second;
            }
        }
        {
            std::unique_lock write_guard(mutex_);
            // double check
            auto iter = tag_cache_.find(base_tags);
            if (LIKELY(iter != tag_cache_.end())) {
                return iter->second;
            }
            kmonitor::MetricsTags tags(base_tags);
            tag_cache_[base_tags] = tags;
            return tags;
        }
    }
};

#undef DECLARE_METRICS

KmonitorMetricsReporter::KmonitorMetricsReporter() : ctx_(new Context{}) {}

KmonitorMetricsReporter::~KmonitorMetricsReporter() {}

bool KmonitorMetricsReporter::Init(std::shared_ptr<CacheManager> cache_manager,
                                   std::shared_ptr<MetricsRegistry> metrics_registry,
                                   const std::string &config,
                                   const MetricsTags &common_tags) {
    if (!LocalMetricsReporter::Init(std::move(cache_manager), std::move(metrics_registry), config, common_tags)) {
        return false;
    }

    KmonParam param;
    param.Init();

    if (!param.kmonitor_metrics_reporter_cache_limit.empty()) {
        size_t limit = std::atoll(param.kmonitor_metrics_reporter_cache_limit.c_str());
        if (limit > 0) {
            kmonitor::MetricsReporter::setMetricsReporterCacheLimit(limit);
            KVCM_LOG_INFO("set metrics reporter cache limit [%lu].", limit);
        }
    }

    if (param.kmonitor_normal_sample_period > 0) {
        KVCM_LOG_INFO("set kmonitor normal sample period [%d] seconds.", param.kmonitor_normal_sample_period);

        kmonitor::MetricLevelConfig config;
        config.period[kmonitor::FATAL] = static_cast<unsigned int>(param.kmonitor_normal_sample_period);
        kmonitor::MetricLevelManager::SetGlobalLevelConfig(config);
    }

    kmonitor::MetricsConfig metrics_config;
    metrics_config.set_tenant_name(param.kmonitor_tenant);
    metrics_config.set_service_name(param.kmonitor_service_name);

    const auto sink_address = param.ResolveSinkAddress();
    metrics_config.set_sink_address(sink_address.c_str());

    metrics_config.set_enable_log_file_sink(param.kmonitor_enable_log_file_sink);
    // metrics_config.set_enable_prometheus_sink(param.kmonitor_enable_prometheus_sink);
    metrics_config.set_manually_mode(param.kmonitor_manually_mode);
    metrics_config.set_inited(true);

    metrics_config.AddGlobalTag("hippo_slave_ip", param.hippo_slave_ip);

    for (const auto &pair : param.kmonitor_tags) {
        metrics_config.AddGlobalTag(pair.first, pair.second);
    }

    setHippoTags(metrics_config);

    if (!kmonitor::KMonitorFactory::Init(metrics_config)) {
        KVCM_LOG_ERROR("Init kmonitor factory failed");
        return false;
    }

    kmonitor::KMonitorFactory::registerBuildInMetrics(nullptr, param.kmonitor_metrics_prefix);
    KVCM_LOG_INFO("KMonitorFactory::registerBuildInMetrics() finished");

    kmonitor::KMonitorFactory::Start();
    KVCM_LOG_INFO("KMonitorFactory::Start() finished");

    return InitMetrics();
}

#define REGISTER_QPS_METRIC(group, name)                                                                               \
    do {                                                                                                               \
        std::string metric_name = #group "." #name;                                                                    \
        ctx_->group##_##name##_metrics.reset(reporter->RegisterMetric(metric_name, kmonitor::QPS, kmonitor::FATAL));   \
        if (nullptr == ctx_->group##_##name##_metrics) {                                                               \
            KVCM_LOG_ERROR("failed to register metric:[%s]", metric_name.c_str());                                     \
            return false;                                                                                              \
        }                                                                                                              \
    } while (0)

#define REGISTER_GAUGE_METRIC(group, name)                                                                             \
    do {                                                                                                               \
        std::string metric_name = #group "." #name;                                                                    \
        ctx_->group##_##name##_metrics.reset(reporter->RegisterMetric(metric_name, kmonitor::GAUGE, kmonitor::FATAL)); \
        if (nullptr == ctx_->group##_##name##_metrics) {                                                               \
            KVCM_LOG_ERROR("failed to register metric:[%s]", metric_name.c_str());                                     \
            return false;                                                                                              \
        }                                                                                                              \
    } while (0)

bool KmonitorMetricsReporter::InitMetrics() {
    ctx_->kmonitor = kmonitor::KMonitorFactory::GetKMonitor("kvcm_default");
    auto reporter = ctx_->kmonitor;

    /* ===================== per query metrics ====================== */

    // service metrics
    REGISTER_QPS_METRIC(service, qps);
    REGISTER_QPS_METRIC(grpc, response_qps);
    REGISTER_GAUGE_METRIC(service, query_rt_us);
    REGISTER_QPS_METRIC(service, error_qps);
    REGISTER_GAUGE_METRIC(service, request_queue_size);

    // manager metrics
    REGISTER_GAUGE_METRIC(manager, request_key_count);
    REGISTER_GAUGE_METRIC(manager, prefix_match_len);
    // Workaround: KMonitor only supports QPS and GAUGE metric types (no COUNTER).
    // These are semantically cumulative counters; registered as GAUGE to match
    // existing codebase convention (e.g. cache_reclaimer counters).
    REGISTER_GAUGE_METRIC(manager, get_cache_location_query_block_counter);
    REGISTER_GAUGE_METRIC(manager, get_cache_location_hit_block_counter);
    REGISTER_GAUGE_METRIC(manager, prefix_match_time_us);
    REGISTER_GAUGE_METRIC(manager, batch_get_time_us);
    REGISTER_GAUGE_METRIC(manager, lock_write_location_retry_times);
    REGISTER_GAUGE_METRIC(manager, write_cache_io_cost_us);
    REGISTER_GAUGE_METRIC(manager, filter_write_cache_time_us);
    REGISTER_GAUGE_METRIC(manager, gen_write_location_us);
    REGISTER_GAUGE_METRIC(manager, put_write_location_manager_us);
    REGISTER_GAUGE_METRIC(manager, batch_get_location_time_us);
    REGISTER_GAUGE_METRIC(manager, batch_add_location_time_us);
    REGISTER_GAUGE_METRIC(manager, batch_update_location_time_us);

    // meta searcher metrics
    REGISTER_GAUGE_METRIC(meta_searcher, indexer_get_time_us);
    REGISTER_GAUGE_METRIC(meta_searcher, candidate_check_time_us);
    REGISTER_GAUGE_METRIC(meta_searcher, select_merge_time_us);
    REGISTER_GAUGE_METRIC(meta_searcher, host_projection_time_us);
    REGISTER_GAUGE_METRIC(meta_searcher, host_prefix_reduce_time_us);
    REGISTER_GAUGE_METRIC(meta_searcher, indexer_read_modify_write_block_time_us);
    REGISTER_GAUGE_METRIC(meta_searcher, indexer_read_modify_write_location_time_us);
    REGISTER_GAUGE_METRIC(meta_searcher, index_serialize_time_us);
    REGISTER_GAUGE_METRIC(meta_searcher, index_deserialize_time_us);
    REGISTER_GAUGE_METRIC(meta_searcher, indexer_query_times);

    // meta indexer metrics
    REGISTER_GAUGE_METRIC(meta_indexer, query_key_count);
    REGISTER_GAUGE_METRIC(meta_indexer, query_batch_num);
    REGISTER_GAUGE_METRIC(meta_indexer, put_io_time_us);
    REGISTER_GAUGE_METRIC(meta_indexer, upsert_io_time_us);
    REGISTER_GAUGE_METRIC(meta_indexer, lock_wait_time_us);
    REGISTER_GAUGE_METRIC(meta_indexer, lock_hold_time_us);
    REGISTER_GAUGE_METRIC(meta_indexer, delete_io_time_us);
    REGISTER_GAUGE_METRIC(meta_indexer, get_io_time_us);
    REGISTER_GAUGE_METRIC(meta_indexer, rand_io_time_us);
    REGISTER_GAUGE_METRIC(meta_indexer, rmw_get_io_time_us);
    REGISTER_GAUGE_METRIC(meta_indexer, read_modify_write_put_key_count);
    REGISTER_GAUGE_METRIC(meta_indexer, read_modify_write_update_key_count);
    REGISTER_GAUGE_METRIC(meta_indexer, read_modify_write_skip_key_count);
    REGISTER_GAUGE_METRIC(meta_indexer, read_modify_write_delete_key_count);
    REGISTER_GAUGE_METRIC(meta_indexer, async_enqueue_timeout_key_count);
    REGISTER_GAUGE_METRIC(meta_indexer, async_enqueue_time_us);
    REGISTER_GAUGE_METRIC(meta_indexer, cache_backend_put_time_us);
    REGISTER_GAUGE_METRIC(meta_indexer, cache_backend_upsert_time_us);
    REGISTER_GAUGE_METRIC(meta_indexer, cache_backend_delete_time_us);

    // data storage metrics
    REGISTER_QPS_METRIC(data_storage, create_qps);
    REGISTER_QPS_METRIC(data_storage, create_keys_qps);
    REGISTER_GAUGE_METRIC(data_storage, create_time_us);

    /* ==================== intervallic metrics ===================== */

    REGISTER_QPS_METRIC(service, report_event_body_budget_rejected);
    // KMonitor represents cumulative counters as GAUGE, not QPS increments.
    REGISTER_GAUGE_METRIC(service, report_event_body_budget_bytes);
    REGISTER_GAUGE_METRIC(service, report_event_body_in_flight_bytes);
    REGISTER_GAUGE_METRIC(service, request_queue_length);
    REGISTER_GAUGE_METRIC(service, request_queue_length_max);
    REGISTER_GAUGE_METRIC(service, request_queue_length_avg);
    REGISTER_GAUGE_METRIC(service, request_queue_capacity);
    REGISTER_GAUGE_METRIC(service, request_wait_time_us_max);
    REGISTER_GAUGE_METRIC(service, request_wait_time_us_avg);
    REGISTER_GAUGE_METRIC(service, request_execution_time_us_max);
    REGISTER_GAUGE_METRIC(service, request_execution_time_us_avg);
    REGISTER_GAUGE_METRIC(service, request_completed);
    REGISTER_GAUGE_METRIC(service, request_running);
    REGISTER_GAUGE_METRIC(service, request_rejected);
    REGISTER_GAUGE_METRIC(service, request_discarded);
    REGISTER_GAUGE_METRIC(service, request_queue_wait_seconds_bucket);
    REGISTER_GAUGE_METRIC(service, request_queue_wait_seconds_sum);
    REGISTER_GAUGE_METRIC(service, request_queue_wait_seconds_count);

    // meta indexer metrics
    REGISTER_GAUGE_METRIC(meta_indexer, total_key_count);
    REGISTER_GAUGE_METRIC(meta_indexer, total_location_count);
    REGISTER_GAUGE_METRIC(meta_indexer, total_cache_usage);

    // data storage metrics
    REGISTER_GAUGE_METRIC(data_storage, healthy_status);
    REGISTER_GAUGE_METRIC(data_storage, writable_status);
    REGISTER_GAUGE_METRIC(data_storage, storage_usage_ratio);
    REGISTER_GAUGE_METRIC(data_storage, total_capacity_bytes);
    REGISTER_GAUGE_METRIC(data_storage, write_bytes_dispatched_total);

    // schedule plan executor metrics
    REGISTER_GAUGE_METRIC(scheduler_plan_executor, waiting_task_count);
    REGISTER_GAUGE_METRIC(scheduler_plan_executor, executing_task_count);

    // cache reclaimer metrics
    REGISTER_GAUGE_METRIC(cache_reclaimer, reclaim_cron_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, reclaim_job_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, block_submit_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, sub_block_cascade_reclaim_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, location_submit_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, block_del_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, location_del_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, credit_timeout_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, pending_limit_reject_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, duplicate_pending_location_filtered_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, reclaim_no_progress_backoff_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, delete_submit_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, delete_complete_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, delete_fail_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, fair_plan_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, fair_planned_batch_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, fair_planned_sample_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, fair_zero_weight_skip_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, fair_plan_truncated_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, fair_plan_truncated_instance_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, fair_item_capped_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, fair_sampling_size_normalized_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, fair_rotation_resume_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, fair_rotation_advance_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, group_lru_plan_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, group_lru_partial_plan_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, group_lru_plan_failure_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, group_lru_eligible_instance_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, group_lru_started_instance_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, group_lru_collected_instance_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, group_lru_skipped_instance_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, group_lru_failed_instance_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, group_lru_sampled_key_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, group_lru_candidate_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, group_lru_selected_block_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, group_lru_submitted_block_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, group_lru_invalid_time_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, group_lru_delete_request_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, group_lru_request_limit_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, group_lru_watermark_stop_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, group_lru_scope_change_stop_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, group_lru_backpressure_stop_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, group_lru_deadline_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, group_lru_collect_duration_us);
    REGISTER_GAUGE_METRIC(cache_reclaimer, group_lru_sort_duration_us);
    REGISTER_GAUGE_METRIC(cache_reclaimer, group_lru_submit_duration_us);

    REGISTER_GAUGE_METRIC(cache_reclaimer, reclaim_cron_duration_us);
    REGISTER_GAUGE_METRIC(cache_reclaimer, reclaim_quota_duration_us);
    REGISTER_GAUGE_METRIC(cache_reclaimer, reclaim_job_duration_us);
    REGISTER_GAUGE_METRIC(cache_reclaimer, reclaim_res_duration_us);
    REGISTER_GAUGE_METRIC(cache_reclaimer, reclaim_lru_sample_duration_us);
    REGISTER_GAUGE_METRIC(cache_reclaimer, reclaim_lru_batch_duration_us);
    REGISTER_GAUGE_METRIC(cache_reclaimer, reclaim_lru_filter_duration_us);
    REGISTER_GAUGE_METRIC(cache_reclaimer, reclaim_lru_submit_duration_us);
    REGISTER_GAUGE_METRIC(cache_reclaimer, pending_delete_handler_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, pending_location_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, pending_delete_bytes);
    REGISTER_GAUGE_METRIC(cache_reclaimer, credited_delete_bytes);
    REGISTER_GAUGE_METRIC(cache_reclaimer, predicted_deleted_key_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, oldest_pending_request_age_ms);
    REGISTER_GAUGE_METRIC(cache_reclaimer, fair_effective_instance_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, fair_planned_instance_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, fair_sampled_instance_count);
    REGISTER_GAUGE_METRIC(cache_reclaimer, fair_submitted_instance_count);

    REGISTER_GAUGE_METRIC(cache_reclaimer, reclaim_batch_lru_age_min_us);
    REGISTER_GAUGE_METRIC(cache_reclaimer, reclaim_batch_lru_age_max_us);
    REGISTER_GAUGE_METRIC(cache_reclaimer, reclaim_batch_lru_age_avg_us);
    REGISTER_GAUGE_METRIC(cache_reclaimer, reclaim_batch_create_age_min_us);
    REGISTER_GAUGE_METRIC(cache_reclaimer, reclaim_batch_create_age_max_us);
    REGISTER_GAUGE_METRIC(cache_reclaimer, reclaim_batch_create_age_avg_us);

    // Cache GC counters are registered as gauges, matching the existing
    // cumulative counter convention used for CacheReclaimer. Tagged series
    // share one KMonitor metric and are distinguished at report time.
    REGISTER_GAUGE_METRIC(cache_gc, scan_round_count);
    REGISTER_GAUGE_METRIC(cache_gc, scan_key_count);
    REGISTER_GAUGE_METRIC(cache_gc, candidate_count);
    REGISTER_GAUGE_METRIC(cache_gc, candidate_dropped_count);
    REGISTER_GAUGE_METRIC(cache_gc, delete_target_count);
    REGISTER_GAUGE_METRIC(cache_gc, delete_result_count);
    REGISTER_GAUGE_METRIC(cache_gc, operation_error_count);
    REGISTER_GAUGE_METRIC(cache_gc, inflight_delete_count);
    REGISTER_GAUGE_METRIC(cache_gc, inflight_delete_age_ms);
    REGISTER_GAUGE_METRIC(cache_gc, round_duration_ms);
    REGISTER_GAUGE_METRIC(cache_gc, event_report_probe_count);
    REGISTER_GAUGE_METRIC(cache_gc, event_report_probe_unknown_count);
    REGISTER_GAUGE_METRIC(cache_gc, event_report_delete_location_count);

    // cache manager
    REGISTER_GAUGE_METRIC(cache_manager, write_location_expire_size);
    REGISTER_GAUGE_METRIC(cache_manager, sub_block_bind_ok_count);
    REGISTER_GAUGE_METRIC(cache_manager, sub_block_bind_dup_count);
    REGISTER_GAUGE_METRIC(cache_manager, sub_block_bind_skip_count);
    REGISTER_GAUGE_METRIC(cache_manager, sub_block_fifo_evict_count);
    REGISTER_GAUGE_METRIC(cache_manager, sub_block_fifo_reclaim_count);
    REGISTER_GAUGE_METRIC(cache_manager, sub_block_query_hit_count);
    REGISTER_GAUGE_METRIC(cache_manager, sub_block_query_miss_count);
    REGISTER_GAUGE_METRIC(cache_manager, write_commit_full_prefill_blocks);
    REGISTER_GAUGE_METRIC(cache_manager, write_commit_full_prefill_bytes);
    REGISTER_GAUGE_METRIC(cache_manager, write_commit_full_decode_blocks);
    REGISTER_GAUGE_METRIC(cache_manager, write_commit_full_decode_bytes);
    REGISTER_GAUGE_METRIC(cache_manager, write_commit_full_other_blocks);
    REGISTER_GAUGE_METRIC(cache_manager, write_commit_full_other_bytes);
    REGISTER_GAUGE_METRIC(cache_manager, write_commit_sub_prefill_blocks);
    REGISTER_GAUGE_METRIC(cache_manager, write_commit_sub_prefill_bytes);
    REGISTER_GAUGE_METRIC(cache_manager, write_commit_sub_decode_blocks);
    REGISTER_GAUGE_METRIC(cache_manager, write_commit_sub_decode_bytes);
    REGISTER_GAUGE_METRIC(cache_manager, write_commit_sub_other_blocks);
    REGISTER_GAUGE_METRIC(cache_manager, write_commit_sub_other_bytes);
    REGISTER_GAUGE_METRIC(cache_manager_group, usage_ratio);
    REGISTER_GAUGE_METRIC(cache_manager_group, reference_capacity);
    REGISTER_GAUGE_METRIC(cache_manager_group, total_bytes_limit_enabled);
    REGISTER_GAUGE_METRIC(cache_manager_group_storage, usage_bytes);
    REGISTER_GAUGE_METRIC(cache_manager_group_storage, effective_quota);
    REGISTER_GAUGE_METRIC(cache_manager_group_storage, usage_ratio);
    REGISTER_GAUGE_METRIC(cache_manager_group_storage, refresh_success);
    REGISTER_GAUGE_METRIC(cache_manager_group_storage, last_success_time_s);
    REGISTER_GAUGE_METRIC(cache_manager_instance, key_count);
    REGISTER_GAUGE_METRIC(cache_manager_instance, location_count);
    REGISTER_GAUGE_METRIC(cache_manager_instance, byte_size);
    REGISTER_GAUGE_METRIC(cache_manager_instance, meta_cache_usage);
    REGISTER_GAUGE_METRIC(cache_manager_instance, async_queue_max_size);
    REGISTER_GAUGE_METRIC(cache_manager_instance, async_queue_avg_size);
    REGISTER_GAUGE_METRIC(cache_manager_instance, async_flush_key_count);
    REGISTER_GAUGE_METRIC(cache_manager_instance, async_batch_flush_time_us);
    REGISTER_GAUGE_METRIC(cache_manager_instance, async_pipeline_error_count);
    REGISTER_GAUGE_METRIC(cache_manager_instance, async_dropped_key_count);
    REGISTER_GAUGE_METRIC(cache_manager_instance, async_dropped_metadata_count);
    REGISTER_GAUGE_METRIC(cache_manager_instance, max_lru_age_us);
    REGISTER_GAUGE_METRIC(cache_manager_instance, event_report_location_lifetime_min_us);
    REGISTER_GAUGE_METRIC(cache_manager_instance, event_report_location_lifetime_max_us);
    REGISTER_GAUGE_METRIC(cache_manager_instance, event_report_location_lifetime_avg_us);

    return true;
}

#undef REGISTER_QPS_METRIC
#undef REGISTER_GAUGE_METRIC

#define REPORT_METRICS(group, name, value)                                                                             \
    do {                                                                                                               \
        ctx_->group##_##name##_metrics->Report(&tags, value);                                                          \
    } while (0)

#define REPORT_METRICS_WHEN(group, name, value, pred)                                                                  \
    do {                                                                                                               \
        if (pred) {                                                                                                    \
            REPORT_METRICS(group, name, value);                                                                        \
        }                                                                                                              \
    } while (0)

#define REPORT_COLLECTED_METRICS(group, name)                                                                          \
    do {                                                                                                               \
        double v;                                                                                                      \
        GET_METRICS_(p, group, name, v);                                                                               \
        REPORT_METRICS(group, name, v);                                                                                \
    } while (0)

#define REPORT_STEAL_METRICS(group, name)                                                                              \
    do {                                                                                                               \
        Gauge gauge;                                                                                                   \
        COPY_METRICS_(p, group, name, gauge);                                                                          \
        const auto raw_metrics_value = gauge.GetRaw();                                                                 \
        if (raw_metrics_value == nullptr || !raw_metrics_value->touched.load(std::memory_order_relaxed)) {             \
            break;                                                                                                     \
        }                                                                                                              \
        double v;                                                                                                      \
        STEAL_METRICS_(p, group, name, v);                                                                             \
        if (!(std::isnan(v))) {                                                                                        \
            REPORT_METRICS(group, name, v);                                                                            \
        }                                                                                                              \
    } while (0)

void KmonitorMetricsReporter::ReportPerQuery(MetricsCollector *collector, std::optional<bool> request_failed) {
    LocalMetricsReporter::ReportPerQuery(collector, request_failed);

    if (!ctx_->kmonitor) {
        KVCM_LOG_WARN("kmonitor is null, ReportPerQuery ignored.");
        return;
    }

    if (auto *p = dynamic_cast<GrpcMetricsCollector *>(collector)) {
        const kmonitor::MetricsTags tags = ctx_->GetKmonitorTags(p->GetMetricsTags());
        REPORT_METRICS(grpc, response_qps, 1.0);
    } else if (dynamic_cast<ServiceMetricsCollector *>(collector)) {
        auto *p = dynamic_cast<ServiceMetricsCollector *>(collector);

        // TODO 所有Query维度指标使用相同大tag，kmon扛得住吗？
        const kmonitor::MetricsTags tags = ctx_->GetKmonitorTags(p->GetMetricsTags());

        // service metrics
        REPORT_METRICS(service, qps, 1.0);
        REPORT_COLLECTED_METRICS(service, query_rt_us);
        REPORT_COLLECTED_METRICS(service, request_queue_size);

        do {
            const bool failed = request_failed.value_or(!CommonUtil::IsZeroDouble(p->get_service_error_code_metrics()));
            REPORT_METRICS_WHEN(service, error_qps, 1.0, failed);
        } while (false);

        // manager metrics
        REPORT_COLLECTED_METRICS(manager, request_key_count);
        REPORT_COLLECTED_METRICS(manager, prefix_match_len);
        REPORT_COLLECTED_METRICS(manager, get_cache_location_query_block_counter);
        REPORT_COLLECTED_METRICS(manager, get_cache_location_hit_block_counter);
        REPORT_COLLECTED_METRICS(manager, prefix_match_time_us);
        REPORT_COLLECTED_METRICS(manager, batch_get_time_us);
        REPORT_COLLECTED_METRICS(manager, lock_write_location_retry_times);
        REPORT_COLLECTED_METRICS(manager, write_cache_io_cost_us);
        REPORT_COLLECTED_METRICS(manager, filter_write_cache_time_us);
        REPORT_COLLECTED_METRICS(manager, gen_write_location_us);
        REPORT_COLLECTED_METRICS(manager, put_write_location_manager_us);
        REPORT_COLLECTED_METRICS(manager, batch_get_location_time_us);
        REPORT_STEAL_METRICS(manager, batch_add_location_time_us);
        REPORT_COLLECTED_METRICS(manager, batch_update_location_time_us);

        // meta searcher metrics
        REPORT_COLLECTED_METRICS(meta_searcher, indexer_get_time_us);
        REPORT_COLLECTED_METRICS(meta_searcher, candidate_check_time_us);
        REPORT_COLLECTED_METRICS(meta_searcher, select_merge_time_us);
        REPORT_COLLECTED_METRICS(meta_searcher, host_projection_time_us);
        REPORT_COLLECTED_METRICS(meta_searcher, host_prefix_reduce_time_us);
        REPORT_STEAL_METRICS(meta_searcher, indexer_read_modify_write_block_time_us);
        REPORT_STEAL_METRICS(meta_searcher, indexer_read_modify_write_location_time_us);
        REPORT_STEAL_METRICS(meta_searcher, index_serialize_time_us);
        REPORT_COLLECTED_METRICS(meta_searcher, index_deserialize_time_us);
        REPORT_COLLECTED_METRICS(meta_searcher, indexer_query_times);

        // meta indexer metrics
        REPORT_COLLECTED_METRICS(meta_indexer, query_key_count);
        REPORT_STEAL_METRICS(meta_indexer, query_batch_num);
        REPORT_STEAL_METRICS(meta_indexer, put_io_time_us);
        REPORT_STEAL_METRICS(meta_indexer, upsert_io_time_us);
        REPORT_STEAL_METRICS(meta_indexer, lock_wait_time_us);
        REPORT_STEAL_METRICS(meta_indexer, lock_hold_time_us);
        REPORT_STEAL_METRICS(meta_indexer, delete_io_time_us);
        REPORT_STEAL_METRICS(meta_indexer, get_io_time_us);
        REPORT_STEAL_METRICS(meta_indexer, rand_io_time_us);
        REPORT_STEAL_METRICS(meta_indexer, rmw_get_io_time_us);
        REPORT_STEAL_METRICS(meta_indexer, read_modify_write_put_key_count);
        REPORT_STEAL_METRICS(meta_indexer, read_modify_write_update_key_count);
        REPORT_STEAL_METRICS(meta_indexer, read_modify_write_skip_key_count);
        REPORT_STEAL_METRICS(meta_indexer, read_modify_write_delete_key_count);
        REPORT_STEAL_METRICS(meta_indexer, async_enqueue_timeout_key_count);
        REPORT_STEAL_METRICS(meta_indexer, async_enqueue_time_us);
        REPORT_STEAL_METRICS(meta_indexer, cache_backend_put_time_us);
        REPORT_STEAL_METRICS(meta_indexer, cache_backend_upsert_time_us);
        REPORT_STEAL_METRICS(meta_indexer, cache_backend_delete_time_us);
    } else if (dynamic_cast<EventReportMetricsCollector *>(collector)) {
        auto *p = dynamic_cast<EventReportMetricsCollector *>(collector);
        const kmonitor::MetricsTags tags = ctx_->GetKmonitorTags(p->GetMetricsTags());
        REPORT_METRICS(service, qps, 1.0);
        REPORT_METRICS(service, query_rt_us, p->GetRequestRtUsSample());

        const double error_code = p->GetErrorCodeSample();
        REPORT_METRICS_WHEN(service, error_qps, 1.0, !CommonUtil::IsZeroDouble(error_code));
        if (p->HasRequestKeyCountSample()) {
            REPORT_METRICS(manager, request_key_count, p->GetRequestKeyCountSample());
        }
        if (const auto &lifetime = p->GetLocationLifetimeSample()) {
            const auto lifetime_tags = ctx_->GetKmonitorTags(p->GetLocationLifetimeMetricsTags());
            ctx_->cache_manager_instance_event_report_location_lifetime_min_us_metrics->Report(
                &lifetime_tags, static_cast<double>(lifetime->min_us));
            ctx_->cache_manager_instance_event_report_location_lifetime_max_us_metrics->Report(
                &lifetime_tags, static_cast<double>(lifetime->max_us));
            ctx_->cache_manager_instance_event_report_location_lifetime_avg_us_metrics->Report(
                &lifetime_tags, static_cast<double>(lifetime->avg_us));
        }
    } else if (dynamic_cast<DataStorageMetricsCollector *>(collector)) {
        const auto *p = dynamic_cast<DataStorageMetricsCollector *>(collector);
        const kmonitor::MetricsTags tags = ctx_->GetKmonitorTags(p->GetMetricsTags());
        REPORT_METRICS(data_storage, create_qps, 1.0);
        REPORT_COLLECTED_METRICS(data_storage, create_keys_qps);
        REPORT_COLLECTED_METRICS(data_storage, create_time_us);
    }
}

void KmonitorMetricsReporter::ReportEventBodyBudgetRejections(uint64_t rejected) {
    if (ctx_->service_report_event_body_budget_rejected_metrics) {
        ctx_->service_report_event_body_budget_rejected_metrics->Report(nullptr, static_cast<double>(rejected));
    }
}

void KmonitorMetricsReporter::ReportInterval() {
    LocalMetricsReporter::ReportInterval();

    if (!cache_manager_) {
        return;
    }

    if (!ctx_->kmonitor) {
        KVCM_LOG_WARN("kmonitor is null, ReportInterval ignored.");
        return;
    }

    do {
        // for meta indexer accumulative metrics
        // these metrics are already updated by local metrics reporter
        // so report them directly to kmonitor
        const auto p = KVCM_META_INDEXER_ACC_METRICS_COLLECTOR_PTR(MetaIndexerAccumulative);
        if (!p) {
            break;
        }

        double total_key_count_v;
        double total_location_count_v;
        double total_cache_usage_v;
        GET_METRICS_(p, meta_indexer, total_key_count, total_key_count_v);
        GET_METRICS_(p, meta_indexer, total_location_count, total_location_count_v);
        GET_METRICS_(p, meta_indexer, total_cache_usage, total_cache_usage_v);

        const kmonitor::MetricsTags tags;
        REPORT_METRICS(meta_indexer, total_key_count, total_key_count_v);
        REPORT_METRICS(meta_indexer, total_location_count, total_location_count_v);
        REPORT_METRICS(meta_indexer, total_cache_usage, total_cache_usage_v);
    } while (false);

    do {
        // Report the Local snapshot without taking storage lifecycle locks.
        // Known limitation: unload/replacement after sampling can leave one
        // round of old samples to push. The next Local interval refreshes it.
        const auto &vec = data_storage_interval_metrics_collectors_.GetMetricsCollectors();
        for (const auto &mc : vec) {
            if (const auto p = std::dynamic_pointer_cast<DataStorageIntervalMetricsCollector>(mc); p != nullptr) {
                const kmonitor::MetricsTags tags = ctx_->GetKmonitorTags(p->GetMetricsTags());
                double healthy_status_v;
                double writable_status_v;
                GET_METRICS_(p, data_storage, healthy_status, healthy_status_v);
                REPORT_METRICS(data_storage, healthy_status, healthy_status_v);
                GET_METRICS_(p, data_storage, writable_status, writable_status_v);
                REPORT_METRICS(data_storage, writable_status, writable_status_v);
                if (report_storage_usage_) {
                    double storage_usage_ratio_v;
                    GET_METRICS_(p, data_storage, storage_usage_ratio, storage_usage_ratio_v);
                    REPORT_METRICS(data_storage, storage_usage_ratio, storage_usage_ratio_v);
                    double total_capacity_bytes_v;
                    GET_METRICS_(p, data_storage, total_capacity_bytes, total_capacity_bytes_v);
                    REPORT_METRICS(data_storage, total_capacity_bytes, total_capacity_bytes_v);
                }
            }
        }
    } while (false);

    do {
        // for per-storage accumulative dispatched write bytes
        // the counter is updated in real-time on each backend's DataStorageMetricsCollector
        // (via DataStorageManager::RecordWriteBytes, covering both normal writes and migration
        // copies at their dispatch points), so read the current cumulative values and report
        // them to kmonitor periodically
        const auto registry_manager = cache_manager_->GetRegistryManager();
        if (!registry_manager) {
            break;
        }
        const auto data_storage_manager = registry_manager->data_storage_manager();
        if (!data_storage_manager) {
            break;
        }

        const auto storage_names = data_storage_manager->GetAllStorageNames();
        for (const auto &unique_name : storage_names) {
            const auto storage_backend = data_storage_manager->GetDataStorageBackend(unique_name);
            if (storage_backend == nullptr) {
                continue;
            }
            const auto collector = storage_backend->GetMetricsCollector();
            if (collector == nullptr) {
                continue;
            }
            std::uint64_t write_bytes_v;
            GET_METRICS_(collector, data_storage, write_bytes_dispatched_total, write_bytes_v);
            const kmonitor::MetricsTags tags = ctx_->GetKmonitorTags(collector->GetMetricsTags());
            REPORT_METRICS(data_storage, write_bytes_dispatched_total, static_cast<double>(write_bytes_v));
        }
    } while (false);

    do {
        // schedule plan executor
        // note these metrics are reported to the local metrics registry
        // in real-time, but for kmonitor they are reported with time interval
        const auto spe = cache_manager_->schedule_plan_executor();
        if (!spe) {
            break;
        }

        double w_task_count_v;
        double e_task_count_v;

        GET_METRICS_(spe, schedule_plan_executor, waiting_task_count, w_task_count_v);
        GET_METRICS_(spe, schedule_plan_executor, executing_task_count, e_task_count_v);

        const kmonitor::MetricsTags tags;
        REPORT_METRICS(scheduler_plan_executor, waiting_task_count, w_task_count_v);
        REPORT_METRICS(scheduler_plan_executor, executing_task_count, e_task_count_v);
    } while (false);

    do {
        // cache reclaimer
        // note these metrics are reported to the local metrics registry
        // in real-time, but for kmonitor they are reported with time interval
        const auto cr = cache_manager_->cache_reclaimer();
        if (!cr || cr->IsPaused() || !cr->IsRunning()) {
            break;
        }

        std::uint64_t reclaim_cron_count_v;
        std::uint64_t reclaim_job_count_v;
        std::uint64_t blk_submit_count_v;
        std::uint64_t sub_block_cascade_reclaim_count_v;
        std::uint64_t loc_submit_count_v;
        std::uint64_t blk_del_count_v;
        std::uint64_t loc_del_count_v;
        std::uint64_t credit_timeout_count_v;
        std::uint64_t pending_limit_reject_count_v;
        std::uint64_t duplicate_pending_location_filtered_count_v;
        std::uint64_t reclaim_no_progress_backoff_count_v;
        std::uint64_t delete_submit_count_v;
        std::uint64_t delete_complete_count_v;
        std::uint64_t delete_fail_count_v;
        std::uint64_t fair_plan_count_v;
        std::uint64_t fair_planned_batch_count_v;
        std::uint64_t fair_planned_sample_count_v;
        std::uint64_t fair_zero_weight_skip_count_v;
        std::uint64_t fair_plan_truncated_count_v;
        std::uint64_t fair_plan_truncated_instance_count_v;
        std::uint64_t fair_item_capped_count_v;
        std::uint64_t fair_sampling_size_normalized_count_v;
        std::uint64_t fair_rotation_resume_count_v;
        std::uint64_t fair_rotation_advance_count_v;
        std::uint64_t group_lru_plan_count_v;
        std::uint64_t group_lru_partial_plan_count_v;
        std::uint64_t group_lru_plan_failure_count_v;
        std::uint64_t group_lru_eligible_instance_count_v;
        std::uint64_t group_lru_started_instance_count_v;
        std::uint64_t group_lru_collected_instance_count_v;
        std::uint64_t group_lru_skipped_instance_count_v;
        std::uint64_t group_lru_failed_instance_count_v;
        std::uint64_t group_lru_sampled_key_count_v;
        std::uint64_t group_lru_candidate_count_v;
        std::uint64_t group_lru_selected_block_count_v;
        std::uint64_t group_lru_submitted_block_count_v;
        std::uint64_t group_lru_invalid_time_count_v;
        std::uint64_t group_lru_delete_request_count_v;
        std::uint64_t group_lru_request_limit_count_v;
        std::uint64_t group_lru_watermark_stop_count_v;
        std::uint64_t group_lru_scope_change_stop_count_v;
        std::uint64_t group_lru_backpressure_stop_count_v;
        std::uint64_t group_lru_deadline_count_v;
        double group_lru_collect_duration_us_v;
        double group_lru_sort_duration_us_v;
        double group_lru_submit_duration_us_v;

        double reclaim_cron_duration_us_v;
        double reclaim_quota_duration_us_v;
        double reclaim_job_duration_us_v;
        double reclaim_res_duration_us_v;
        double reclaim_lru_sample_duration_us_v;
        double reclaim_lru_batch_duration_us_v;
        double reclaim_lru_filter_duration_us_v;
        double reclaim_lru_submit_duration_us_v;
        double pending_delete_handler_count_v;
        double pending_location_count_v;
        double pending_delete_bytes_v;
        double credited_delete_bytes_v;
        double predicted_deleted_key_count_v;
        double oldest_pending_request_age_ms_v;
        double fair_effective_instance_count_v;
        double fair_planned_instance_count_v;
        double fair_sampled_instance_count_v;
        double fair_submitted_instance_count_v;

        double reclaim_batch_lru_age_min_us_v;
        double reclaim_batch_lru_age_max_us_v;
        double reclaim_batch_lru_age_avg_us_v;
        double reclaim_batch_create_age_min_us_v;
        double reclaim_batch_create_age_max_us_v;
        double reclaim_batch_create_age_avg_us_v;

        GET_METRICS_(cr, cache_reclaimer, reclaim_cron_count, reclaim_cron_count_v);
        GET_METRICS_(cr, cache_reclaimer, reclaim_job_count, reclaim_job_count_v);
        GET_METRICS_(cr, cache_reclaimer, block_submit_count, blk_submit_count_v);
        GET_METRICS_(cr, cache_reclaimer, sub_block_cascade_reclaim_count, sub_block_cascade_reclaim_count_v);
        GET_METRICS_(cr, cache_reclaimer, location_submit_count, loc_submit_count_v);
        GET_METRICS_(cr, cache_reclaimer, block_del_count, blk_del_count_v);
        GET_METRICS_(cr, cache_reclaimer, location_del_count, loc_del_count_v);
        GET_METRICS_(cr, cache_reclaimer, credit_timeout_count, credit_timeout_count_v);
        GET_METRICS_(cr, cache_reclaimer, pending_limit_reject_count, pending_limit_reject_count_v);
        GET_METRICS_(cr,
                     cache_reclaimer,
                     duplicate_pending_location_filtered_count,
                     duplicate_pending_location_filtered_count_v);
        GET_METRICS_(cr, cache_reclaimer, reclaim_no_progress_backoff_count, reclaim_no_progress_backoff_count_v);
        GET_METRICS_(cr, cache_reclaimer, delete_submit_count, delete_submit_count_v);
        GET_METRICS_(cr, cache_reclaimer, delete_complete_count, delete_complete_count_v);
        GET_METRICS_(cr, cache_reclaimer, delete_fail_count, delete_fail_count_v);
        GET_METRICS_(cr, cache_reclaimer, fair_plan_count, fair_plan_count_v);
        GET_METRICS_(cr, cache_reclaimer, fair_planned_batch_count, fair_planned_batch_count_v);
        GET_METRICS_(cr, cache_reclaimer, fair_planned_sample_count, fair_planned_sample_count_v);
        GET_METRICS_(cr, cache_reclaimer, fair_zero_weight_skip_count, fair_zero_weight_skip_count_v);
        GET_METRICS_(cr, cache_reclaimer, fair_plan_truncated_count, fair_plan_truncated_count_v);
        GET_METRICS_(cr, cache_reclaimer, fair_plan_truncated_instance_count, fair_plan_truncated_instance_count_v);
        GET_METRICS_(cr, cache_reclaimer, fair_item_capped_count, fair_item_capped_count_v);
        GET_METRICS_(cr, cache_reclaimer, fair_sampling_size_normalized_count, fair_sampling_size_normalized_count_v);
        GET_METRICS_(cr, cache_reclaimer, fair_rotation_resume_count, fair_rotation_resume_count_v);
        GET_METRICS_(cr, cache_reclaimer, fair_rotation_advance_count, fair_rotation_advance_count_v);
        GET_METRICS_(cr, cache_reclaimer, group_lru_plan_count, group_lru_plan_count_v);
        GET_METRICS_(cr, cache_reclaimer, group_lru_partial_plan_count, group_lru_partial_plan_count_v);
        GET_METRICS_(cr, cache_reclaimer, group_lru_plan_failure_count, group_lru_plan_failure_count_v);
        GET_METRICS_(cr, cache_reclaimer, group_lru_eligible_instance_count, group_lru_eligible_instance_count_v);
        GET_METRICS_(cr, cache_reclaimer, group_lru_started_instance_count, group_lru_started_instance_count_v);
        GET_METRICS_(cr, cache_reclaimer, group_lru_collected_instance_count, group_lru_collected_instance_count_v);
        GET_METRICS_(cr, cache_reclaimer, group_lru_skipped_instance_count, group_lru_skipped_instance_count_v);
        GET_METRICS_(cr, cache_reclaimer, group_lru_failed_instance_count, group_lru_failed_instance_count_v);
        GET_METRICS_(cr, cache_reclaimer, group_lru_sampled_key_count, group_lru_sampled_key_count_v);
        GET_METRICS_(cr, cache_reclaimer, group_lru_candidate_count, group_lru_candidate_count_v);
        GET_METRICS_(cr, cache_reclaimer, group_lru_selected_block_count, group_lru_selected_block_count_v);
        GET_METRICS_(cr, cache_reclaimer, group_lru_submitted_block_count, group_lru_submitted_block_count_v);
        GET_METRICS_(cr, cache_reclaimer, group_lru_invalid_time_count, group_lru_invalid_time_count_v);
        GET_METRICS_(cr, cache_reclaimer, group_lru_delete_request_count, group_lru_delete_request_count_v);
        GET_METRICS_(cr, cache_reclaimer, group_lru_request_limit_count, group_lru_request_limit_count_v);
        GET_METRICS_(cr, cache_reclaimer, group_lru_watermark_stop_count, group_lru_watermark_stop_count_v);
        GET_METRICS_(cr, cache_reclaimer, group_lru_scope_change_stop_count, group_lru_scope_change_stop_count_v);
        GET_METRICS_(cr, cache_reclaimer, group_lru_backpressure_stop_count, group_lru_backpressure_stop_count_v);
        GET_METRICS_(cr, cache_reclaimer, group_lru_deadline_count, group_lru_deadline_count_v);
        GET_METRICS_(cr, cache_reclaimer, group_lru_collect_duration_us, group_lru_collect_duration_us_v);
        GET_METRICS_(cr, cache_reclaimer, group_lru_sort_duration_us, group_lru_sort_duration_us_v);
        GET_METRICS_(cr, cache_reclaimer, group_lru_submit_duration_us, group_lru_submit_duration_us_v);

        GET_METRICS_(cr, cache_reclaimer, reclaim_cron_duration_us, reclaim_cron_duration_us_v);
        GET_METRICS_(cr, cache_reclaimer, reclaim_quota_duration_us, reclaim_quota_duration_us_v);
        GET_METRICS_(cr, cache_reclaimer, reclaim_job_duration_us, reclaim_job_duration_us_v);
        GET_METRICS_(cr, cache_reclaimer, reclaim_res_duration_us, reclaim_res_duration_us_v);
        GET_METRICS_(cr, cache_reclaimer, reclaim_lru_sample_duration_us, reclaim_lru_sample_duration_us_v);
        GET_METRICS_(cr, cache_reclaimer, reclaim_lru_batch_duration_us, reclaim_lru_batch_duration_us_v);
        GET_METRICS_(cr, cache_reclaimer, reclaim_lru_filter_duration_us, reclaim_lru_filter_duration_us_v);
        GET_METRICS_(cr, cache_reclaimer, reclaim_lru_submit_duration_us, reclaim_lru_submit_duration_us_v);
        GET_METRICS_(cr, cache_reclaimer, pending_delete_handler_count, pending_delete_handler_count_v);
        GET_METRICS_(cr, cache_reclaimer, pending_location_count, pending_location_count_v);
        GET_METRICS_(cr, cache_reclaimer, pending_delete_bytes, pending_delete_bytes_v);
        GET_METRICS_(cr, cache_reclaimer, credited_delete_bytes, credited_delete_bytes_v);
        GET_METRICS_(cr, cache_reclaimer, predicted_deleted_key_count, predicted_deleted_key_count_v);
        GET_METRICS_(cr, cache_reclaimer, oldest_pending_request_age_ms, oldest_pending_request_age_ms_v);
        GET_METRICS_(cr, cache_reclaimer, fair_effective_instance_count, fair_effective_instance_count_v);
        GET_METRICS_(cr, cache_reclaimer, fair_planned_instance_count, fair_planned_instance_count_v);
        GET_METRICS_(cr, cache_reclaimer, fair_sampled_instance_count, fair_sampled_instance_count_v);
        GET_METRICS_(cr, cache_reclaimer, fair_submitted_instance_count, fair_submitted_instance_count_v);

        GET_METRICS_(cr, cache_reclaimer, reclaim_batch_lru_age_min_us, reclaim_batch_lru_age_min_us_v);
        GET_METRICS_(cr, cache_reclaimer, reclaim_batch_lru_age_max_us, reclaim_batch_lru_age_max_us_v);
        GET_METRICS_(cr, cache_reclaimer, reclaim_batch_lru_age_avg_us, reclaim_batch_lru_age_avg_us_v);
        GET_METRICS_(cr, cache_reclaimer, reclaim_batch_create_age_min_us, reclaim_batch_create_age_min_us_v);
        GET_METRICS_(cr, cache_reclaimer, reclaim_batch_create_age_max_us, reclaim_batch_create_age_max_us_v);
        GET_METRICS_(cr, cache_reclaimer, reclaim_batch_create_age_avg_us, reclaim_batch_create_age_avg_us_v);

        const kmonitor::MetricsTags tags;
        REPORT_METRICS(cache_reclaimer, reclaim_cron_count, static_cast<double>(reclaim_cron_count_v));
        REPORT_METRICS(cache_reclaimer, reclaim_job_count, static_cast<double>(reclaim_job_count_v));
        REPORT_METRICS(cache_reclaimer, block_submit_count, static_cast<double>(blk_submit_count_v));
        REPORT_METRICS(
            cache_reclaimer, sub_block_cascade_reclaim_count, static_cast<double>(sub_block_cascade_reclaim_count_v));
        REPORT_METRICS(cache_reclaimer, location_submit_count, static_cast<double>(loc_submit_count_v));
        REPORT_METRICS(cache_reclaimer, block_del_count, static_cast<double>(blk_del_count_v));
        REPORT_METRICS(cache_reclaimer, location_del_count, static_cast<double>(loc_del_count_v));
        REPORT_METRICS(cache_reclaimer, credit_timeout_count, static_cast<double>(credit_timeout_count_v));
        REPORT_METRICS(cache_reclaimer, pending_limit_reject_count, static_cast<double>(pending_limit_reject_count_v));
        REPORT_METRICS(cache_reclaimer,
                       duplicate_pending_location_filtered_count,
                       static_cast<double>(duplicate_pending_location_filtered_count_v));
        REPORT_METRICS(cache_reclaimer,
                       reclaim_no_progress_backoff_count,
                       static_cast<double>(reclaim_no_progress_backoff_count_v));
        REPORT_METRICS(cache_reclaimer, delete_submit_count, static_cast<double>(delete_submit_count_v));
        REPORT_METRICS(cache_reclaimer, delete_complete_count, static_cast<double>(delete_complete_count_v));
        REPORT_METRICS(cache_reclaimer, delete_fail_count, static_cast<double>(delete_fail_count_v));
        REPORT_METRICS(cache_reclaimer, fair_plan_count, static_cast<double>(fair_plan_count_v));
        REPORT_METRICS(cache_reclaimer, fair_planned_batch_count, static_cast<double>(fair_planned_batch_count_v));
        REPORT_METRICS(cache_reclaimer, fair_planned_sample_count, static_cast<double>(fair_planned_sample_count_v));
        REPORT_METRICS(
            cache_reclaimer, fair_zero_weight_skip_count, static_cast<double>(fair_zero_weight_skip_count_v));
        REPORT_METRICS(cache_reclaimer, fair_plan_truncated_count, static_cast<double>(fair_plan_truncated_count_v));
        REPORT_METRICS(cache_reclaimer,
                       fair_plan_truncated_instance_count,
                       static_cast<double>(fair_plan_truncated_instance_count_v));
        REPORT_METRICS(cache_reclaimer, fair_item_capped_count, static_cast<double>(fair_item_capped_count_v));
        REPORT_METRICS(cache_reclaimer,
                       fair_sampling_size_normalized_count,
                       static_cast<double>(fair_sampling_size_normalized_count_v));
        REPORT_METRICS(cache_reclaimer, fair_rotation_resume_count, static_cast<double>(fair_rotation_resume_count_v));
        REPORT_METRICS(
            cache_reclaimer, fair_rotation_advance_count, static_cast<double>(fair_rotation_advance_count_v));
        REPORT_METRICS(cache_reclaimer, group_lru_plan_count, static_cast<double>(group_lru_plan_count_v));
        REPORT_METRICS(
            cache_reclaimer, group_lru_partial_plan_count, static_cast<double>(group_lru_partial_plan_count_v));
        REPORT_METRICS(
            cache_reclaimer, group_lru_plan_failure_count, static_cast<double>(group_lru_plan_failure_count_v));
        REPORT_METRICS(cache_reclaimer,
                       group_lru_eligible_instance_count,
                       static_cast<double>(group_lru_eligible_instance_count_v));
        REPORT_METRICS(
            cache_reclaimer, group_lru_started_instance_count, static_cast<double>(group_lru_started_instance_count_v));
        REPORT_METRICS(cache_reclaimer,
                       group_lru_collected_instance_count,
                       static_cast<double>(group_lru_collected_instance_count_v));
        REPORT_METRICS(
            cache_reclaimer, group_lru_skipped_instance_count, static_cast<double>(group_lru_skipped_instance_count_v));
        REPORT_METRICS(
            cache_reclaimer, group_lru_failed_instance_count, static_cast<double>(group_lru_failed_instance_count_v));
        REPORT_METRICS(
            cache_reclaimer, group_lru_sampled_key_count, static_cast<double>(group_lru_sampled_key_count_v));
        REPORT_METRICS(cache_reclaimer, group_lru_candidate_count, static_cast<double>(group_lru_candidate_count_v));
        REPORT_METRICS(
            cache_reclaimer, group_lru_selected_block_count, static_cast<double>(group_lru_selected_block_count_v));
        REPORT_METRICS(
            cache_reclaimer, group_lru_submitted_block_count, static_cast<double>(group_lru_submitted_block_count_v));
        REPORT_METRICS(
            cache_reclaimer, group_lru_invalid_time_count, static_cast<double>(group_lru_invalid_time_count_v));
        REPORT_METRICS(
            cache_reclaimer, group_lru_delete_request_count, static_cast<double>(group_lru_delete_request_count_v));
        REPORT_METRICS(
            cache_reclaimer, group_lru_request_limit_count, static_cast<double>(group_lru_request_limit_count_v));
        REPORT_METRICS(
            cache_reclaimer, group_lru_watermark_stop_count, static_cast<double>(group_lru_watermark_stop_count_v));
        REPORT_METRICS(cache_reclaimer,
                       group_lru_scope_change_stop_count,
                       static_cast<double>(group_lru_scope_change_stop_count_v));
        REPORT_METRICS(cache_reclaimer,
                       group_lru_backpressure_stop_count,
                       static_cast<double>(group_lru_backpressure_stop_count_v));
        REPORT_METRICS(cache_reclaimer, group_lru_deadline_count, static_cast<double>(group_lru_deadline_count_v));
        REPORT_METRICS(
            cache_reclaimer, group_lru_collect_duration_us, static_cast<double>(group_lru_collect_duration_us_v));
        REPORT_METRICS(cache_reclaimer, group_lru_sort_duration_us, static_cast<double>(group_lru_sort_duration_us_v));
        REPORT_METRICS(
            cache_reclaimer, group_lru_submit_duration_us, static_cast<double>(group_lru_submit_duration_us_v));

        REPORT_METRICS(cache_reclaimer, reclaim_cron_duration_us, reclaim_cron_duration_us_v);
        REPORT_METRICS(cache_reclaimer, reclaim_quota_duration_us, reclaim_quota_duration_us_v);
        REPORT_METRICS(cache_reclaimer, reclaim_job_duration_us, reclaim_job_duration_us_v);
        REPORT_METRICS(cache_reclaimer, reclaim_res_duration_us, reclaim_res_duration_us_v);
        REPORT_METRICS(cache_reclaimer, reclaim_lru_sample_duration_us, reclaim_lru_sample_duration_us_v);
        REPORT_METRICS(cache_reclaimer, reclaim_lru_batch_duration_us, reclaim_lru_batch_duration_us_v);
        REPORT_METRICS(cache_reclaimer, reclaim_lru_filter_duration_us, reclaim_lru_filter_duration_us_v);
        REPORT_METRICS(cache_reclaimer, reclaim_lru_submit_duration_us, reclaim_lru_submit_duration_us_v);
        REPORT_METRICS(cache_reclaimer, pending_delete_handler_count, pending_delete_handler_count_v);
        REPORT_METRICS(cache_reclaimer, pending_location_count, pending_location_count_v);
        REPORT_METRICS(cache_reclaimer, pending_delete_bytes, pending_delete_bytes_v);
        REPORT_METRICS(cache_reclaimer, credited_delete_bytes, credited_delete_bytes_v);
        REPORT_METRICS(cache_reclaimer, predicted_deleted_key_count, predicted_deleted_key_count_v);
        REPORT_METRICS(cache_reclaimer, oldest_pending_request_age_ms, oldest_pending_request_age_ms_v);
        REPORT_METRICS(cache_reclaimer, fair_effective_instance_count, fair_effective_instance_count_v);
        REPORT_METRICS(cache_reclaimer, fair_planned_instance_count, fair_planned_instance_count_v);
        REPORT_METRICS(cache_reclaimer, fair_sampled_instance_count, fair_sampled_instance_count_v);
        REPORT_METRICS(cache_reclaimer, fair_submitted_instance_count, fair_submitted_instance_count_v);

        REPORT_METRICS(cache_reclaimer, reclaim_batch_lru_age_min_us, reclaim_batch_lru_age_min_us_v);
        REPORT_METRICS(cache_reclaimer, reclaim_batch_lru_age_max_us, reclaim_batch_lru_age_max_us_v);
        REPORT_METRICS(cache_reclaimer, reclaim_batch_lru_age_avg_us, reclaim_batch_lru_age_avg_us_v);
        REPORT_METRICS(cache_reclaimer, reclaim_batch_create_age_min_us, reclaim_batch_create_age_min_us_v);
        REPORT_METRICS(cache_reclaimer, reclaim_batch_create_age_max_us, reclaim_batch_create_age_max_us_v);
        REPORT_METRICS(cache_reclaimer, reclaim_batch_create_age_avg_us, reclaim_batch_create_age_avg_us_v);
    } while (false);

    do {
        // Read current gauges and cumulative counters from the registry.
        // Preserve native tags, matching Prometheus/local reporting.
        if (!metrics_registry_) {
            break;
        }
        const auto report_registry_metric = [this](kmonitor::MutableMetric *metric,
                                                   const std::string &name,
                                                   double scale = 1.0) {
            const auto data = metrics_registry_->GetMetricsData(name);
            if (!metric || !data) {
                return;
            }
            for (const auto &[base_tags, value] : data->GetMetricsValues()) {
                if (!value || !value->touched.load(std::memory_order_relaxed)) {
                    continue;
                }
                double sample = 0.0;
                if (std::holds_alternative<CounterValue>(value->value)) {
                    sample = static_cast<double>(std::get<CounterValue>(value->value).load(std::memory_order_relaxed));
                } else {
                    sample = std::get<GaugeValue>(value->value).load(std::memory_order_relaxed);
                }
                const kmonitor::MetricsTags tags = ctx_->GetKmonitorTags(base_tags);
                metric->Report(&tags, sample * scale);
            }
        };

        report_registry_metric(ctx_->service_report_event_body_budget_bytes_metrics.get(),
                               "service.report_event_body_budget_bytes");
        report_registry_metric(ctx_->service_report_event_body_in_flight_bytes_metrics.get(),
                               "service.report_event_body_in_flight_bytes");
        report_registry_metric(ctx_->service_request_queue_length_metrics.get(), "service.request_queue_length");
        report_registry_metric(ctx_->service_request_queue_length_max_metrics.get(),
                               "service.request_queue_length_max");
        report_registry_metric(ctx_->service_request_queue_length_avg_metrics.get(),
                               "service.request_queue_length_avg");
        report_registry_metric(ctx_->service_request_queue_capacity_metrics.get(), "service.request_queue_capacity");
        report_registry_metric(ctx_->service_request_wait_time_us_max_metrics.get(),
                               "service.request_wait_time_us_max");
        report_registry_metric(ctx_->service_request_wait_time_us_avg_metrics.get(),
                               "service.request_wait_time_us_avg");
        report_registry_metric(ctx_->service_request_execution_time_us_max_metrics.get(),
                               "service.request_execution_time_us_max");
        report_registry_metric(ctx_->service_request_execution_time_us_avg_metrics.get(),
                               "service.request_execution_time_us_avg");
        report_registry_metric(ctx_->service_request_completed_metrics.get(), "service.request_completed");
        report_registry_metric(ctx_->service_request_running_metrics.get(), "service.request_running");
        report_registry_metric(ctx_->service_request_rejected_metrics.get(), "service.request_rejected");
        report_registry_metric(ctx_->service_request_discarded_metrics.get(), "service.request_discarded");
        report_registry_metric(ctx_->service_request_queue_wait_seconds_bucket_metrics.get(),
                               "service.request_queue_wait_seconds_bucket");
        // Match Prometheus: the registry's integer sum is in microseconds.
        report_registry_metric(
            ctx_->service_request_queue_wait_seconds_sum_metrics.get(), "service.request_queue_wait_seconds_sum", 1e-6);
        report_registry_metric(ctx_->service_request_queue_wait_seconds_count_metrics.get(),
                               "service.request_queue_wait_seconds_count");

        report_registry_metric(ctx_->cache_gc_scan_round_count_metrics.get(), "cache_gc.scan_round_count");
        report_registry_metric(ctx_->cache_manager_group_reference_capacity_metrics.get(),
                               "cache_manager_group.reference_capacity");
        report_registry_metric(ctx_->cache_manager_group_total_bytes_limit_enabled_metrics.get(),
                               "cache_manager_group.total_bytes_limit_enabled");
        report_registry_metric(ctx_->cache_manager_group_storage_usage_bytes_metrics.get(),
                               "cache_manager_group_storage.usage_bytes");
        report_registry_metric(ctx_->cache_manager_group_storage_effective_quota_metrics.get(),
                               "cache_manager_group_storage.effective_quota");
        report_registry_metric(ctx_->cache_manager_group_storage_usage_ratio_metrics.get(),
                               "cache_manager_group_storage.usage_ratio");
        report_registry_metric(ctx_->cache_manager_group_storage_refresh_success_metrics.get(),
                               "cache_manager_group_storage.refresh_success");
        report_registry_metric(ctx_->cache_manager_group_storage_last_success_time_s_metrics.get(),
                               "cache_manager_group_storage.last_success_time_s");
        report_registry_metric(ctx_->cache_gc_scan_key_count_metrics.get(), "cache_gc.scan_key_count");
        report_registry_metric(ctx_->cache_gc_candidate_count_metrics.get(), "cache_gc.candidate_count");
        report_registry_metric(ctx_->cache_gc_candidate_dropped_count_metrics.get(),
                               "cache_gc.candidate_dropped_count");
        report_registry_metric(ctx_->cache_gc_delete_target_count_metrics.get(), "cache_gc.delete_target_count");
        report_registry_metric(ctx_->cache_gc_delete_result_count_metrics.get(), "cache_gc.delete_result_count");
        report_registry_metric(ctx_->cache_gc_operation_error_count_metrics.get(), "cache_gc.operation_error_count");
        report_registry_metric(ctx_->cache_gc_inflight_delete_count_metrics.get(), "cache_gc.inflight_delete_count");
        report_registry_metric(ctx_->cache_gc_inflight_delete_age_ms_metrics.get(), "cache_gc.inflight_delete_age_ms");
        report_registry_metric(ctx_->cache_gc_round_duration_ms_metrics.get(), "cache_gc.round_duration_ms");
        report_registry_metric(ctx_->cache_gc_event_report_probe_count_metrics.get(),
                               "cache_gc.event_report_probe_count");
        report_registry_metric(ctx_->cache_gc_event_report_probe_unknown_count_metrics.get(),
                               "cache_gc.event_report_probe_unknown_count");
        report_registry_metric(ctx_->cache_gc_event_report_delete_location_count_metrics.get(),
                               "cache_gc.event_report_delete_location_count");
        report_registry_metric(ctx_->cache_manager_sub_block_bind_ok_count_metrics.get(),
                               "cache_manager.sub_block_bind_ok_count");
        report_registry_metric(ctx_->cache_manager_sub_block_bind_dup_count_metrics.get(),
                               "cache_manager.sub_block_bind_dup_count");
        report_registry_metric(ctx_->cache_manager_sub_block_bind_skip_count_metrics.get(),
                               "cache_manager.sub_block_bind_skip_count");
        report_registry_metric(ctx_->cache_manager_sub_block_fifo_evict_count_metrics.get(),
                               "cache_manager.sub_block_fifo_evict_count");
        report_registry_metric(ctx_->cache_manager_sub_block_fifo_reclaim_count_metrics.get(),
                               "cache_manager.sub_block_fifo_reclaim_count");
        report_registry_metric(ctx_->cache_manager_sub_block_query_hit_count_metrics.get(),
                               "cache_manager.sub_block_query_hit_count");
        report_registry_metric(ctx_->cache_manager_sub_block_query_miss_count_metrics.get(),
                               "cache_manager.sub_block_query_miss_count");
        report_registry_metric(ctx_->cache_manager_write_commit_full_prefill_blocks_metrics.get(),
                               "cache_manager.write_commit_full_prefill_blocks");
        report_registry_metric(ctx_->cache_manager_write_commit_full_prefill_bytes_metrics.get(),
                               "cache_manager.write_commit_full_prefill_bytes");
        report_registry_metric(ctx_->cache_manager_write_commit_full_decode_blocks_metrics.get(),
                               "cache_manager.write_commit_full_decode_blocks");
        report_registry_metric(ctx_->cache_manager_write_commit_full_decode_bytes_metrics.get(),
                               "cache_manager.write_commit_full_decode_bytes");
        report_registry_metric(ctx_->cache_manager_write_commit_full_other_blocks_metrics.get(),
                               "cache_manager.write_commit_full_other_blocks");
        report_registry_metric(ctx_->cache_manager_write_commit_full_other_bytes_metrics.get(),
                               "cache_manager.write_commit_full_other_bytes");
        report_registry_metric(ctx_->cache_manager_write_commit_sub_prefill_blocks_metrics.get(),
                               "cache_manager.write_commit_sub_prefill_blocks");
        report_registry_metric(ctx_->cache_manager_write_commit_sub_prefill_bytes_metrics.get(),
                               "cache_manager.write_commit_sub_prefill_bytes");
        report_registry_metric(ctx_->cache_manager_write_commit_sub_decode_blocks_metrics.get(),
                               "cache_manager.write_commit_sub_decode_blocks");
        report_registry_metric(ctx_->cache_manager_write_commit_sub_decode_bytes_metrics.get(),
                               "cache_manager.write_commit_sub_decode_bytes");
        report_registry_metric(ctx_->cache_manager_write_commit_sub_other_blocks_metrics.get(),
                               "cache_manager.write_commit_sub_other_blocks");
        report_registry_metric(ctx_->cache_manager_write_commit_sub_other_bytes_metrics.get(),
                               "cache_manager.write_commit_sub_other_bytes");
    } while (false);

    do {
        {
            const auto p = KVCM_CACHE_MANAGER_METRICS_COLLECTOR_PTR(CacheManager);
            if (!p) {
                break;
            }

            double write_location_expire_size_v;
            GET_METRICS_(p, cache_manager, write_location_expire_size, write_location_expire_size_v);
            const kmonitor::MetricsTags tags;
            REPORT_METRICS(cache_manager, write_location_expire_size, write_location_expire_size_v);
        }

        {
            const auto &vec = cache_manager_group_interval_metrics_collectors_.GetMetricsCollectors();
            for (const auto &mc : vec) {
                if (const auto p = std::dynamic_pointer_cast<CacheManagerGroupMetricsCollector>(mc); p != nullptr) {
                    const kmonitor::MetricsTags tags = ctx_->GetKmonitorTags(p->GetMetricsTags());
                    double usage_ratio_v;
                    GET_METRICS_(p, cache_manager_group, usage_ratio, usage_ratio_v);
                    REPORT_METRICS(cache_manager_group, usage_ratio, usage_ratio_v);
                }
            }
        }

        {
            const auto &vec = cache_manager_instance_interval_metrics_collectors_.GetMetricsCollectors();
            for (const auto &mc : vec) {
                if (const auto p = std::dynamic_pointer_cast<CacheManagerInstanceMetricsCollector>(mc); p != nullptr) {
                    const kmonitor::MetricsTags tags = ctx_->GetKmonitorTags(p->GetMetricsTags());
                    double key_count_v, byte_size_v, max_lru_age_us_v;
                    GET_METRICS_(p, cache_manager_instance, key_count, key_count_v);
                    REPORT_METRICS(cache_manager_instance, key_count, key_count_v);
                    double location_count_v;
                    GET_METRICS_(p, cache_manager_instance, location_count, location_count_v);
                    REPORT_METRICS(cache_manager_instance, location_count, location_count_v);
                    GET_METRICS_(p, cache_manager_instance, byte_size, byte_size_v);
                    REPORT_METRICS(cache_manager_instance, byte_size, byte_size_v);
                    double meta_cache_usage_v;
                    GET_METRICS_(p, cache_manager_instance, meta_cache_usage, meta_cache_usage_v);
                    REPORT_METRICS(cache_manager_instance, meta_cache_usage, meta_cache_usage_v);
                    double async_queue_max_size_v, async_queue_avg_size_v;
                    GET_METRICS_(p, cache_manager_instance, async_queue_max_size, async_queue_max_size_v);
                    REPORT_METRICS(cache_manager_instance, async_queue_max_size, async_queue_max_size_v);
                    GET_METRICS_(p, cache_manager_instance, async_queue_avg_size, async_queue_avg_size_v);
                    REPORT_METRICS(cache_manager_instance, async_queue_avg_size, async_queue_avg_size_v);
                    double async_flush_key_count_v;
                    double async_batch_flush_time_us_v, async_pipeline_error_count_v;
                    GET_METRICS_(p, cache_manager_instance, async_flush_key_count, async_flush_key_count_v);
                    REPORT_METRICS(cache_manager_instance, async_flush_key_count, async_flush_key_count_v);
                    GET_METRICS_(p, cache_manager_instance, async_batch_flush_time_us, async_batch_flush_time_us_v);
                    REPORT_METRICS(cache_manager_instance, async_batch_flush_time_us, async_batch_flush_time_us_v);
                    GET_METRICS_(p, cache_manager_instance, async_pipeline_error_count, async_pipeline_error_count_v);
                    REPORT_METRICS(cache_manager_instance, async_pipeline_error_count, async_pipeline_error_count_v);
                    double async_dropped_key_count_v;
                    GET_METRICS_(p, cache_manager_instance, async_dropped_key_count, async_dropped_key_count_v);
                    REPORT_METRICS(cache_manager_instance, async_dropped_key_count, async_dropped_key_count_v);
                    double async_dropped_metadata_count_v;
                    GET_METRICS_(
                        p, cache_manager_instance, async_dropped_metadata_count, async_dropped_metadata_count_v);
                    REPORT_METRICS(
                        cache_manager_instance, async_dropped_metadata_count, async_dropped_metadata_count_v);
                    GET_METRICS_(p, cache_manager_instance, max_lru_age_us, max_lru_age_us_v);
                    REPORT_METRICS(cache_manager_instance, max_lru_age_us, max_lru_age_us_v);
                }
            }
        }
    } while (false);
}

} // namespace kv_cache_manager
