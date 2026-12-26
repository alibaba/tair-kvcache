#include "src/master/service/server_config.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdio.h>
#include <utility>

#include "src/master/common/env_util.h"
#include "src/master/common/string_util.h"
#include "src/master/config/nacos_config.h"
#include "src/master/manager/cache_garbage_collector.h"
#include "src/master/manager/write_location_manager.h"
#include "src/master/metrics/metrics_reporter_factory.h"
#include "src/master/metrics/prometheus_exporter.h"
#include "src/master/service/util/report_event_body_budget.h"

namespace kv_cache_manager {

namespace {

bool ParseUint32Setting(const std::string &value, uint32_t &out) {
    try {
        std::size_t parsed_length = 0;
        const auto parsed = std::stoull(value, &parsed_length);
        if (parsed_length != value.size() || parsed > std::numeric_limits<uint32_t>::max()) {
            return false;
        }
        out = static_cast<uint32_t>(parsed);
        return true;
    } catch (...) { return false; }
}

bool ParseBackoffMs(const std::string &value, uint32_t &out) {
    return value.find_first_not_of("0123456789") == std::string::npos && ParseUint32Setting(value, out) && out > 0;
}

std::string EscapeSingleLine(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (char ch : text) {
        if (ch == '\n') {
            out.append("\\n");
        } else if (ch == '\r') {
            out.append("\\r");
        } else {
            out.push_back(ch);
        }
    }
    return out;
}

} // namespace

uint32_t ServerConfig::ResolveServiceIoThreadNum(unsigned int hardware_threads) const {
    if (service_io_thread_num_ > 0) {
        return static_cast<uint32_t>(service_io_thread_num_);
    }
    return std::max(1u, hardware_threads);
}

uint32_t ServerConfig::ResolveServiceGrpcCqThreadNum(unsigned int hardware_threads) const {
    if (service_grpc_cq_thread_num_ > 0) {
        return service_grpc_cq_thread_num_;
    }
    return std::clamp(hardware_threads / 4, 2u, 32u);
}

uint32_t ServerConfig::ResolveServiceWorkerThreadNum(unsigned int hardware_threads) const {
    if (service_worker_thread_num_ > 0) {
        return service_worker_thread_num_;
    }
    if (service_grpc_max_threads_ > 0) {
        return service_grpc_max_threads_;
    }
    return std::max(2u, hardware_threads);
}

std::vector<double> ServerConfig::ParseRevisitIntervalBuckets(const std::string &buckets_str) {
    auto boundaries = StringUtil::ParseBucketBoundaries(buckets_str);
    if (!buckets_str.empty() && boundaries.empty()) {
        fprintf(stderr, "Invalid revisit_interval_buckets: must be positive numbers in strictly ascending order\n");
    }
    return boundaries;
}

const std::vector<double> &ServerConfig::GetDefaultRevisitIntervalBuckets() {
    static const std::vector<double> kDefaults = {1, 5, 30, 60, 120, 180, 300, 600, 900, 1800, 3600, 21600, 86400};
    return kDefaults;
}

ServerConfig::SettingFunction ServerConfig::DeleteLimitSetting(const char *name) {
    return [name](const std::string &value, ServerConfig *config) {
        if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
            return false;
        }
        config->delete_limit_overrides_[name] = std::stoull(value);
        return true;
    };
}

DeleteLimits ServerConfig::GetDeleteLimits() const {
    DeleteLimits limits;
    auto override_value = [&](const std::string &name, uint64_t fallback) {
        const auto it = delete_limit_overrides_.find(name);
        return it == delete_limit_overrides_.end() ? fallback : it->second;
    };
    limits.reclaimer_per_group_type = {cache_reclaimer_pending_location_limit_per_group_type_,
                                       cache_reclaimer_pending_bytes_limit_per_group_type_};
    limits.initial_backoff_ms = free_busy_initial_backoff_ms_;
    limits.max_backoff_ms = free_busy_max_backoff_ms_;
    limits.retry_memory_bytes = free_busy_retry_memory_limit_bytes_;
    limits.sources[0].requests = cache_reclaimer_pending_delete_handler_limit_;
    limits.sources[0].size.bytes = cache_reclaimer_pending_bytes_limit_;
    limits.sources[1].requests = cache_gc_max_inflight_delete_requests_;
    limits.compatibility_sources = limits.sources;
    const std::array<std::string, 3> sources{"reclaimer", "gc", "trim"};
    for (size_t i = 0; i < sources.size(); ++i) {
        auto &limit = limits.sources[i];
        limit.requests = override_value(sources[i] + "_requests", limit.requests);
        limit.size.locations = override_value(sources[i] + "_locations", limit.size.locations);
        limit.size.bytes = override_value(sources[i] + "_bytes", limit.size.bytes);
    }
    return limits;
}

// clang-format off
std::unordered_map<std::string, ServerConfig::SettingFunction> ServerConfig::kSettingsMap = {
    {"registry_storage.uri",
     [](const std::string &value, ServerConfig *config) {
         config->registry_storage_uri_ = value;
         return true;
     }},
    {"coordination.uri",
     [](const std::string &value, ServerConfig *config) {
         config->coordination_uri_ = value;
         return true;
     }},
    {"distributed_lock.uri",
     [](const std::string &value, ServerConfig *config) {
         // Backward compatibility: only set if not already set by coordination.uri
         if (config->coordination_uri_.empty()) {
             config->coordination_uri_ = value;
         }
         return true;
     }},
    {"leader_elector.node_id",
     [](const std::string &value, ServerConfig *config) {
         config->leader_elector_node_id_ = value;
         return true;
     }},
    {"leader_elector.lease_ms",
     [](const std::string &value, ServerConfig *config) {
         size_t end = 0;
         config->leader_elector_lease_ms_ = std::stol(value, &end);
         return end == value.size();
     }},
    {"leader_elector.loop_interval_ms",
     [](const std::string &value, ServerConfig *config) {
         config->leader_elector_loop_interval_ms_ = std::stol(value);
         return true;
     }},
    {"service.io_thread_num",
     [](const std::string &value, ServerConfig *config) {
         config->service_io_thread_num_ = std::stoi(value);
         return true;
     }},
    {"service.grpc_max_threads",
     [](const std::string &value, ServerConfig *config) {
         std::size_t parsed_length = 0;
         const auto parsed = std::stoll(value, &parsed_length);
         if (parsed_length != value.size() || parsed < -1 || parsed > std::numeric_limits<int32_t>::max()) {
             return false;
         }
         config->service_grpc_max_threads_ = static_cast<int32_t>(parsed);
         return true;
     }},
    {"service.grpc_max_receive_message_bytes",
     [](const std::string &value, ServerConfig *config) {
         std::size_t parsed_length = 0;
         config->service_grpc_max_receive_message_bytes_ = std::stoi(value, &parsed_length);
         return parsed_length == value.size() && config->service_grpc_max_receive_message_bytes_ > 0;
     }},
    {"service.grpc_memory_quota_bytes",
     [](const std::string &value, ServerConfig *config) {
         if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
             return false;
         }
         const auto parsed = std::stoull(value);
         // gRPC accepts size_t but stores the quota size as int64_t internally.
         if (parsed > std::numeric_limits<int64_t>::max() || parsed > std::numeric_limits<std::size_t>::max()) {
             return false;
         }
         config->service_grpc_memory_quota_bytes_ = parsed;
         return true;
     }},
    {"service.http_report_event_body_budget_bytes",
     [](const std::string &value, ServerConfig *config) {
         uint32_t bytes = 0;
         if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos ||
             !ParseUint32Setting(value, bytes) || bytes > ReportEventBodyBudget::kMaxBytes) {
             return false;
         }
         config->http_report_event_body_budget_bytes_ = bytes;
         return true;
     }},
    {"service.grpc_cq_thread_num",
     [](const std::string &value, ServerConfig *config) {
         return !value.empty() && value.front() != '-' &&
                ParseUint32Setting(value, config->service_grpc_cq_thread_num_);
     }},
    {"service.worker_thread_num",
     [](const std::string &value, ServerConfig *config) {
         return !value.empty() && value.front() != '-' &&
                ParseUint32Setting(value, config->service_worker_thread_num_);
     }},
    {"service.worker_queue_capacity",
     [](const std::string &value, ServerConfig *config) {
         return !value.empty() && value.front() != '-' &&
                ParseUint32Setting(value, config->service_worker_queue_capacity_);
     }},
    {"service.worker_shutdown_mode",
     [](const std::string &value, ServerConfig *config) {
         config->service_worker_shutdown_mode_ = value;
         return value == "discard_pending" || value == "drain";
     }},
    {"service.rpc_port",
     [](const std::string &value, ServerConfig *config) {
         config->service_rpc_port_ = std::stoi(value);
         return true;
     }},
    {"service.http_port",
     [](const std::string &value, ServerConfig *config) {
         config->service_http_port_ = std::stoi(value);
         return true;
     }},
    {"service.admin_rpc_port",
     [](const std::string &value, ServerConfig *config) {
         config->service_admin_rpc_port_ = std::stoi(value);
         return true;
     }},
    {"service.admin_http_port",
     [](const std::string &value, ServerConfig *config) {
         config->service_admin_http_port_ = std::stoi(value);
         return true;
     }},
    {"kv_meta.enabled",
     [](const std::string &value, ServerConfig *config) {
         config->kv_meta_enabled_ = value == "true";
         return value == "true" || value == "false";
     }},
    {"service.enable_debug_service",
     [](const std::string &value, ServerConfig *config) {
         config->enable_debug_service_ = value == "true";
         return true;
     }},
    {"logger.log_level",
     [](const std::string &value, ServerConfig *config) {
         // 0: auto, 1: fatal, 2: error, 3: warn, 4: info, 5: debug
         config->log_level_ = std::stoi(value);
         return true;
     }},
    {"logger.access_log_payload_mode",
     [](const std::string &value, ServerConfig *config) {
         if (value != "metadata" && value != "full") {
             return false;
         }
         config->include_access_log_payload_ = value == "full";
         return true;
     }},
    {"startup_config",
     [](const std::string &value, ServerConfig *config) {
         config->startup_config_ = value;
         return true;
     }},
    {"schedule_plan_executor_thread_count",
     [](const std::string &value, ServerConfig *config) {
         config->schedule_plan_executor_thread_count_ = std::stoi(value);
         return true;
     }},
    {"schedule_plan_migration_worker_budget",
     [](const std::string &value, ServerConfig *config) {
         try {
             std::size_t parsed_length = 0;
             const auto parsed = std::stoull(value, &parsed_length);
             if (parsed_length != value.size() || parsed > std::numeric_limits<uint32_t>::max()) {
                 return false;
             }
             config->schedule_plan_migration_worker_budget_ = static_cast<uint32_t>(parsed);
             return true;
         } catch (...) {
             return false;
         }
     }},
    {"meta_query.worker_count",
     [](const std::string &value, ServerConfig *config) {
         return ParseUint32Setting(value, config->meta_query_worker_count_);
     }},
    {"meta_query.parallel_threshold",
     [](const std::string &value, ServerConfig *config) {
         return ParseUint32Setting(value, config->meta_query_parallel_threshold_);
     }},
    {"meta_query.chunk_size",
     [](const std::string &value, ServerConfig *config) {
         return ParseUint32Setting(value, config->meta_query_chunk_size_);
     }},
    {"write_location_manager.session_shard_count",
     [](const std::string &value, ServerConfig *config) {
         uint32_t parsed = 0;
         if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos ||
             !ParseUint32Setting(value, parsed) || parsed < 1 || parsed > WriteLocationManager::kMaxShardCount) {
             return false;
         }
         config->write_location_manager_session_shard_count_ = parsed;
         return true;
     }},
    {"write_location_manager.location_shard_count",
     [](const std::string &value, ServerConfig *config) {
         uint32_t parsed = 0;
         if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos ||
             !ParseUint32Setting(value, parsed) || parsed < 1 || parsed > WriteLocationManager::kMaxShardCount) {
             return false;
         }
         config->write_location_manager_location_shard_count_ = parsed;
         return true;
     }},
    {"delete_admission.reclaimer_requests", DeleteLimitSetting("reclaimer_requests")},
    {"delete_admission.reclaimer_locations", DeleteLimitSetting("reclaimer_locations")},
    {"delete_admission.reclaimer_bytes", DeleteLimitSetting("reclaimer_bytes")},
    {"delete_admission.gc_requests", DeleteLimitSetting("gc_requests")},
    {"delete_admission.gc_locations", DeleteLimitSetting("gc_locations")},
    {"delete_admission.gc_bytes", DeleteLimitSetting("gc_bytes")},
    {"delete_admission.trim_requests", DeleteLimitSetting("trim_requests")},
    {"delete_admission.trim_locations", DeleteLimitSetting("trim_locations")},
    {"delete_admission.trim_bytes", DeleteLimitSetting("trim_bytes")},
    {"cache_reclaimer.key_sampling_size_total",
     [](const std::string &value, ServerConfig *config) {
         config->cache_reclaimer_key_sampling_size_total_ = std::stoull(value);
         return true;
     }},
    {"cache_reclaimer.key_sampling_size_per_task",
     [](const std::string &value, ServerConfig *config) {
         config->cache_reclaimer_key_sampling_size_per_task_ = std::stoull(value);
         return true;
     }},
    {"cache_reclaimer.del_batch_size",
     [](const std::string &value, ServerConfig *config) {
         config->cache_reclaimer_del_batch_size_ = std::stoull(value);
         return true;
     }},
    {"cache_reclaimer.idle_interval_ms",
     [](const std::string &value, ServerConfig *config) {
         config->cache_reclaimer_idle_interval_ms_ = std::stol(value);
         return true;
     }},
    {"cache_reclaimer.worker_size",
     [](const std::string &value, ServerConfig *config) {
         config->cache_reclaimer_worker_size_ = std::stol(value);
         return true;
     }},
    {"cache_reclaimer.inflight_delete_timeout_ms",
     [](const std::string &value, ServerConfig *config) {
         config->cache_reclaimer_inflight_delete_timeout_ms_ = std::stoull(value);
         return true;
     }},
    {"cache_reclaimer.pending_location_limit_per_group_type",
     [](const std::string &value, ServerConfig *config) {
         config->cache_reclaimer_pending_location_limit_per_group_type_ = std::stoull(value);
         return true;
     }},
    {"cache_reclaimer.free_busy_initial_backoff_ms",
     [](const std::string &value, ServerConfig *config) {
         return ParseBackoffMs(value, config->free_busy_initial_backoff_ms_);
     }},
    {"cache_reclaimer.free_busy_max_backoff_ms",
     [](const std::string &value, ServerConfig *config) {
         return ParseBackoffMs(value, config->free_busy_max_backoff_ms_);
     }},
    {"cache_reclaimer.free_busy_retry_memory_limit_bytes",
     [](const std::string &value, ServerConfig *config) {
         if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
             return false;
         }
         config->free_busy_retry_memory_limit_bytes_ = std::stoull(value);
         return config->free_busy_retry_memory_limit_bytes_ > 0;
     }},
    {"cache_reclaimer.pending_bytes_limit_per_group_type",
     [](const std::string &value, ServerConfig *config) {
         config->cache_reclaimer_pending_bytes_limit_per_group_type_ = std::stoull(value);
         return true;
     }},
    {"cache_reclaimer.pending_delete_handler_limit",
     [](const std::string &value, ServerConfig *config) {
         config->cache_reclaimer_pending_delete_handler_limit_ = std::stoull(value);
         return true;
     }},
    {"cache_reclaimer.pending_bytes_limit",
     [](const std::string &value, ServerConfig *config) {
         config->cache_reclaimer_pending_bytes_limit_ = std::stoull(value);
         return true;
     }},
    {"cache_reclaimer.group_lru_min_sampling_ratio",
     [](const std::string &value, ServerConfig *config) {
         if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
             return false;
         }
         config->cache_reclaimer_group_lru_min_sampling_ratio_ = std::stoull(value);
         return config->cache_reclaimer_group_lru_min_sampling_ratio_ > 0;
     }},
    {"cache_reclaimer.group_lru_recover_sampling_ratio_pct",
     [](const std::string &value, ServerConfig *config) {
         if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
             return false;
         }
         config->cache_reclaimer_group_lru_recover_sampling_ratio_pct_ = std::stoull(value);
         return config->cache_reclaimer_group_lru_recover_sampling_ratio_pct_ == 0 ||
                config->cache_reclaimer_group_lru_recover_sampling_ratio_pct_ >= 100;
     }},
    {"cache_reclaimer.recover_key_sampling_size_per_task",
     [](const std::string &value, ServerConfig *config) {
         if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
             return false;
         }
         config->cache_reclaimer_recover_key_sampling_size_per_task_ = std::stoull(value);
         return true;
     }},
    {"cache_reclaimer.group_lru_max_sampling_size",
     [](const std::string &value, ServerConfig *config) {
         if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
             return false;
         }
         config->cache_reclaimer_group_lru_max_sampling_size_ = std::stoull(value);
         return config->cache_reclaimer_group_lru_max_sampling_size_ > 0;
     }},
    {"cache_reclaimer.group_lru_max_delete_requests_per_round",
     [](const std::string &value, ServerConfig *config) {
         if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
             return false;
         }
         config->cache_reclaimer_group_lru_max_delete_requests_per_round_ = std::stoull(value);
         return config->cache_reclaimer_group_lru_max_delete_requests_per_round_ > 0;
     }},
    {"cache_gc.enabled",
     [](const std::string &value, ServerConfig *config) {
         config->cache_gc_enabled_ = value == "true";
         return value == "true" || value == "false";
     }},
    {"cache_gc.scan_interval_ms",
     [](const std::string &value, ServerConfig *config) {
         config->cache_gc_scan_interval_ms_ = std::stoll(value);
         return true;
     }},
    {"cache_gc.round_pause_ms",
     [](const std::string &value, ServerConfig *config) {
         config->cache_gc_round_pause_ms_ = std::stoll(value);
         return true;
     }},
    {"cache_gc.scan_batch_size",
     [](const std::string &value, ServerConfig *config) {
         config->cache_gc_scan_batch_size_ = std::stoull(value);
         return true;
     }},
    {"cache_gc.orphan_writing_grace_period_ms",
     [](const std::string &value, ServerConfig *config) {
         config->cache_gc_orphan_writing_grace_period_ms_ = std::stoll(value);
         return true;
     }},
    {"cache_gc.max_inflight_delete_requests",
     [](const std::string &value, ServerConfig *config) {
         config->cache_gc_max_inflight_delete_requests_ = std::stoull(value);
         return true;
     }},
    {"cache_gc.event_report_cleanup_enabled",
     [](const std::string &value, ServerConfig *config) {
         config->cache_gc_event_report_cleanup_enabled_ = value == "true";
         return value == "true" || value == "false";
     }},
    {"cache_gc.event_report_action_batch_size",
     [](const std::string &value, ServerConfig *config) {
         config->cache_gc_event_report_action_batch_size_ = std::stoull(value);
         return true;
     }},
    {"cache_gc.event_report_cleanup_during_recover_enabled",
     [](const std::string &value, ServerConfig *config) {
         config->cache_gc_event_report_cleanup_during_recover_enabled_ = value == "true";
         return value == "true" || value == "false";
     }},
    {"metrics.reporter_type",
     [](const std::string &value, ServerConfig *config) {
         config->metrics_reporter_type_ = value;
         return true;
     }},
    {"metrics.reporter_config",
     [](const std::string &value, ServerConfig *config) {
         config->metrics_reporter_config_ = value;
         return true;
     }},
    {"metrics.prefix",
     [](const std::string &value, ServerConfig *config) {
         config->metrics_prefix_ = value;
         return true;
     }},
    {"metrics.env_tag_mappings",
     [](const std::string &value, ServerConfig *config) {
         config->metrics_env_tag_mappings_ = value;
         return true;
     }},
    {"metrics.redis_health_probe_enabled",
     [](const std::string &value, ServerConfig *config) {
         config->redis_health_probe_enabled_ = value == "true";
         return value == "true" || value == "false";
     }},
    {"metrics.report_interval_ms",
     [](const std::string &value, ServerConfig *config) {
         config->metrics_report_interval_ms_ = std::stol(value);
         return true;
     }},
    {"event.event_publishers_configs", [](const std::string &value, ServerConfig *config) {
         config->event_publishers_configs_ = value;
         return true;
     }},
    {"service.advertised_host",
     [](const std::string &value, ServerConfig *config) {
         config->advertised_host_ = value;
         return true;
     }},
    {"service.custom_info",
     [](const std::string &value, ServerConfig *config) {
         config->custom_info_ = value;
         return true;
     }},
    {"metrics.enable_prometheus",
     [](const std::string &value, ServerConfig *config) {
         config->enable_prometheus_ = value == "true";
         return true;
     }},
    {"metrics.prometheus_prefix",
     [](const std::string &value, ServerConfig *config) {
         config->prometheus_prefix_override_ = value;
         return true;
     }},
    {"metrics.revisit_interval_buckets",
     [](const std::string &value, ServerConfig *config) {
         config->revisit_interval_buckets_ = value;
         return true;
     }}};
// clang-format on

bool ServerConfig::Parse(const std::string &config_file, const EnvironMap &environ, bool quiet_empty_file) {
    // 1. 默认配置
    // 2. 以文件的配置作为基础配置
    // 3. 使用环境变量覆盖基础配置
    UpdateDefaultConfig();
    if (!ParseFromFile(config_file, quiet_empty_file)) {
        fprintf(stderr, "Parse config file [%s] failed\n", config_file.c_str());
        return false;
    }
    if (!ParseFromEnviron(environ)) {
        fprintf(stderr, "Parse config from environ failed\n");
        return false;
    }
    if (free_busy_initial_backoff_ms_ > free_busy_max_backoff_ms_) {
        fprintf(stderr, "free_busy_initial_backoff_ms must not exceed free_busy_max_backoff_ms\n");
        return false;
    }
    ResolveMetricsPrefix();
    return ResolveMetricsEnvTags();
}

void ServerConfig::ResolveMetricsPrefix() {
    if (!prometheus_prefix_override_.empty()) {
        prometheus_prefix_ = prometheus_prefix_override_;
    } else if (!metrics_prefix_.empty()) {
        prometheus_prefix_ = metrics_prefix_;
    } else {
        prometheus_prefix_ = std::string(distribution_profile_->default_metrics_prefix);
    }
}

bool ServerConfig::ResolveMetricsEnvTags() {
    if (metrics_env_tag_mappings_.empty()) {
        return true;
    }

    // Validate the entire mapping before resolving values. Tag names are
    // backend-independent here; each backend applies its own naming rules.
    MetricsTags mappings;
    size_t start = 0;
    while (true) {
        const auto end = metrics_env_tag_mappings_.find(',', start);
        const auto entry = metrics_env_tag_mappings_.substr(start, end - start);
        const auto equal = entry.find('=');
        if (equal == std::string::npos || entry.find('=', equal + 1) != std::string::npos) {
            const auto key_name =
                distribution::FormatDisplayConfigKey("metrics.env_tag_mappings", *distribution_profile_);
            fprintf(stderr, "Invalid %s entry [%s]: expected tag=ENV_NAME\n", key_name.c_str(), entry.c_str());
            return false;
        }
        auto tag = entry.substr(0, equal);
        auto env_name = entry.substr(equal + 1);
        StringUtil::Trim(tag);
        StringUtil::Trim(env_name);
        if (tag.empty() || env_name.empty() || !mappings.emplace(tag, env_name).second) {
            const auto key_name =
                distribution::FormatDisplayConfigKey("metrics.env_tag_mappings", *distribution_profile_);
            fprintf(stderr, "Invalid %s entry [%s]: empty name or duplicate tag\n", key_name.c_str(), entry.c_str());
            return false;
        }
        if (end == std::string::npos) {
            break;
        }
        start = end + 1;
    }

    for (const auto &[tag, env_name] : mappings) {
        // Mapping names are configuration syntax, but environment values are
        // label data shared with every backend. Preserve their exact contents,
        // including whitespace; only missing or zero-length values are skipped.
        auto value = EnvUtil::GetEnv(env_name, "");
        if (!value.empty()) {
            metrics_common_tags_.emplace(tag, std::move(value));
        }
    }
    if (enable_prometheus_) {
        prometheus_common_tags_ = PrometheusExporter::PrepareCommonTags(metrics_common_tags_);
    }
    return true;
}

void ServerConfig::UpdateDefaultConfig() {
    effective_settings_.clear();
    service_rpc_port_ = default_service_ports_.first;
    service_http_port_ = default_service_ports_.second;
    for (auto &entry : worker_settings_)
        entry.second.clear();
    advertised_host_.clear();
    delete_limit_overrides_.clear();
    service_grpc_max_threads_ = 0;
    service_grpc_max_receive_message_bytes_ = kDefaultGrpcMaxReceiveMessageBytes;
    service_grpc_memory_quota_bytes_ = 0;
    http_report_event_body_budget_bytes_ = 0;
    service_grpc_cq_thread_num_ = 0;
    service_worker_thread_num_ = 0;
    service_worker_queue_capacity_ = 2048;
    service_worker_shutdown_mode_ = "discard_pending";
    include_access_log_payload_ = false;
    report_event_full_access_log_ = false;
    get_host_cache_state_full_access_log_ = false;
    kv_meta_enabled_ = false;
    metrics_reporter_type_ = "local";
    metrics_prefix_.clear();
    metrics_env_tag_mappings_.clear();
    metrics_common_tags_.clear();
    prometheus_common_tags_.clear();
    enable_prometheus_ = true;
    prometheus_prefix_override_.clear();
    prometheus_prefix_ = std::string(distribution_profile_->default_metrics_prefix);
    metrics_report_interval_ms_ = 20000;
    redis_health_probe_enabled_ = true;
    coordination_uri_.clear();
    registry_storage_uri_.clear();
    startup_config_.clear();
    leader_elector_node_id_.clear();
    leader_elector_lease_ms_ = 30000;
    leader_elector_loop_interval_ms_ = 100;
    schedule_plan_executor_thread_count_ = 64;
    // 高吞吐默认：排空副本复制与常规迁移共享该预算，取 16 以支撑大节点排空窗口内的热块复制，
    // 同时远小于线程池 64，留足水位回收/系统任务 worker。需与 kvcm.replication.max_concurrency 联动。
    schedule_plan_migration_worker_budget_ = 16;
    meta_query_worker_count_ = 4;
    meta_query_parallel_threshold_ = 256;
    meta_query_chunk_size_ = 128;
    write_location_manager_session_shard_count_ =
        static_cast<uint32_t>(WriteLocationManager::kDefaultSessionShardCount);
    write_location_manager_location_shard_count_ =
        static_cast<uint32_t>(WriteLocationManager::kDefaultLocationShardCount);
    cache_reclaimer_key_sampling_size_total_ = 100;
    cache_reclaimer_key_sampling_size_per_task_ = 1000;
    cache_reclaimer_del_batch_size_ = 1000;
    cache_reclaimer_idle_interval_ms_ = 100;
    cache_reclaimer_worker_size_ = 16;
    free_busy_initial_backoff_ms_ = 50;
    free_busy_max_backoff_ms_ = DeleteLimits::kDefaultMaxBackoffMs;
    free_busy_retry_memory_limit_bytes_ = DeleteLimits::kDefaultRetryMemoryLimitBytes;
    cache_reclaimer_inflight_delete_timeout_ms_ = 60000;
    cache_reclaimer_pending_location_limit_per_group_type_ = DeleteLimits::kDefaultPendingLocationLimitPerGroupType;
    cache_reclaimer_pending_bytes_limit_per_group_type_ = DeleteLimits::kDefaultPendingBytesLimitPerGroupType;
    cache_reclaimer_pending_delete_handler_limit_ = 1024;
    cache_reclaimer_pending_bytes_limit_ = 4ULL * 1024 * 1024 * 1024 * 1024;
    cache_reclaimer_group_lru_max_sampling_size_ = 65536;
    cache_reclaimer_group_lru_min_sampling_ratio_ = 4;
    cache_reclaimer_group_lru_recover_sampling_ratio_pct_ = 125;
    cache_reclaimer_recover_key_sampling_size_per_task_ = 250;
    cache_reclaimer_group_lru_max_delete_requests_per_round_ = 128;
    cache_gc_enabled_ = true;
    cache_gc_scan_interval_ms_ = 100;
    cache_gc_round_pause_ms_ = 5LL * 60 * 1000;
    cache_gc_scan_batch_size_ = 256;
    cache_gc_orphan_writing_grace_period_ms_ = 24LL * 60 * 60 * 1000;
    cache_gc_max_inflight_delete_requests_ = 32;
    cache_gc_event_report_cleanup_enabled_ = true;
    cache_gc_event_report_cleanup_during_recover_enabled_ = true;
    cache_gc_event_report_action_batch_size_ = 256;
}

bool ServerConfig::ApplySetting(
    const std::string &key, const std::string &value, bool is_prefixed_key, int line, const std::string &display_key) {
    const std::string &reported_key = display_key.empty() ? key : display_key;
    if (is_prefixed_key) {
        auto setting = kSettingsMap.find(key);
        if (setting != kSettingsMap.end()) {
            try {
                if (setting->second(value, this)) {
                    effective_settings_[key] = value;
                    return true;
                }
            } catch (const std::exception &) {}
            if (line)
                fprintf(stderr, "Parse value failed at line %d: %s = %s\n", line, reported_key.c_str(), value.c_str());
            else
                fprintf(stderr, "Invalid value for config: %s = %s\n", reported_key.c_str(), value.c_str());
            return false;
        }
    }

    auto extra = worker_settings_.find(reported_key);
    if (extra == worker_settings_.end()) {
        if (line)
            fprintf(stderr, "Unknown config key at line %d: %s\n", line, reported_key.c_str());
        else
            fprintf(stderr, "Unknown config key %s\n", reported_key.c_str());
        return true;
    }
    if (!value.empty()) {
        extra->second = value;
        effective_settings_[reported_key] = value;
        return true;
    }
    if (line)
        fprintf(stderr, "Parse value failed at line %d: %s = %s\n", line, reported_key.c_str(), value.c_str());
    else
        fprintf(stderr, "Invalid value for config: %s = %s\n", reported_key.c_str(), value.c_str());
    return false;
}

bool ServerConfig::ParseFromFile(const std::string &config_file, bool quiet_empty_file) {
    if (config_file.empty()) {
        if (!quiet_empty_file) {
            fprintf(stdout, "Config file is empty, ignored.\n");
        }
        return true;
    }
    std::ifstream in(config_file);
    if (!in.is_open()) {
        fprintf(stderr, "Open config file %s failed.\n", config_file.c_str());
        return false;
    }
    struct FileEntry {
        std::string key;
        std::string raw_key;
        std::string value;
        int32_t line_no = 0;
        std::size_t precedence = 0;
        bool matched_prefix = false;
        bool active = true;
    };
    std::vector<FileEntry> entries;
    std::unordered_map<std::string, std::size_t> best_entry_index;
    bool success = true;
    std::string line;
    int32_t line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        // 去掉行内注释
        auto pos_hash = line.find('#');
        if (pos_hash != std::string::npos) {
            line.erase(pos_hash);
        };
        StringUtil::Trim(line);
        if (line.empty()) {
            continue;
        };
        auto eq_pos = line.find('=');
        if (eq_pos == std::string::npos) {
            fprintf(stderr, "Invalid config line (no '=') at line %d: %s\n", line_no, line.c_str());
            success = false;
            continue;
        }
        std::string raw_key = line.substr(0, eq_pos);
        std::string val = line.substr(eq_pos + 1);
        StringUtil::Trim(raw_key);
        StringUtil::Trim(val);

        const auto stripped = distribution::StripConfigPrefix(raw_key, *distribution_profile_);
        if (!stripped.matched) {
            std::string unmatched_key = raw_key;
            entries.push_back({std::move(unmatched_key),
                               std::move(raw_key),
                               std::move(val),
                               line_no,
                               stripped.precedence,
                               false,
                               true});
            continue;
        }

        std::string rel_key(stripped.key);
        auto it = best_entry_index.find(rel_key);
        if (it == best_entry_index.end()) {
            best_entry_index[rel_key] = entries.size();
            entries.push_back({std::move(rel_key),
                               std::move(raw_key),
                               std::move(val),
                               line_no,
                               stripped.precedence,
                               true,
                               true});
        } else {
            const FileEntry &best = entries[it->second];
            if (stripped.precedence < best.precedence) {
                if (val != best.value) {
                    fprintf(stderr,
                            "Config key conflict in %s: %s (line %d) overrides %s (line %d)\n",
                            config_file.c_str(),
                            raw_key.c_str(),
                            line_no,
                            best.raw_key.c_str(),
                            best.line_no);
                }
                for (auto &entry : entries) {
                    if (entry.active && entry.matched_prefix && entry.key == rel_key &&
                        entry.precedence > stripped.precedence) {
                        entry.active = false;
                    }
                }
                it->second = entries.size();
                entries.push_back({std::move(rel_key),
                                   std::move(raw_key),
                                   std::move(val),
                                   line_no,
                                   stripped.precedence,
                                   true,
                                   true});
            } else if (stripped.precedence > best.precedence) {
                if (val != best.value) {
                    fprintf(stderr,
                            "Config key conflict in %s: %s (line %d) overrides %s (line %d)\n",
                            config_file.c_str(),
                            best.raw_key.c_str(),
                            best.line_no,
                            raw_key.c_str(),
                            line_no);
                }
            } else {
                it->second = entries.size();
                entries.push_back({std::move(rel_key),
                                   std::move(raw_key),
                                   std::move(val),
                                   line_no,
                                   stripped.precedence,
                                   true,
                                   true});
            }
        }
    }
    for (const auto &entry : entries) {
        if (!entry.active) {
            continue;
        }
        if (!ApplySetting(entry.key, entry.value, entry.matched_prefix, entry.line_no, entry.raw_key)) {
            success = false;
        }
    }
    return success;
}

bool ServerConfig::ParseFromEnviron(const EnvironMap &environ) {
    EnvironMap prefixed_environ;
    EnvironMap unprefixed_environ;
    EnvironMap display_keys;
    std::unordered_map<std::string, std::size_t> key_precedence;

    // Sort incoming keys so conflict precedence and diagnostics are deterministic.
    std::vector<std::pair<std::string, std::string>> sorted_environ(environ.begin(), environ.end());
    std::sort(sorted_environ.begin(), sorted_environ.end());
    for (const auto &[k, v] : sorted_environ) {
        std::string raw_key = k;
        std::string val = v;
        StringUtil::Trim(raw_key);
        StringUtil::Trim(val);
        const auto stripped = distribution::StripConfigPrefix(raw_key, *distribution_profile_);
        if (!stripped.matched) {
            unprefixed_environ[raw_key] = std::move(val);
            continue;
        }

        std::string rel_key(stripped.key);
        auto it = key_precedence.find(rel_key);
        if (it == key_precedence.end()) {
            key_precedence[rel_key] = stripped.precedence;
            display_keys[rel_key] = raw_key;
            prefixed_environ[std::move(rel_key)] = std::move(val);
        } else if (stripped.precedence < it->second) {
            if (val != prefixed_environ[rel_key]) {
                fprintf(stderr,
                        "Config key conflict: %s overrides %s\n",
                        raw_key.c_str(),
                        display_keys[rel_key].c_str());
            }
            it->second = stripped.precedence;
            display_keys[rel_key] = raw_key;
            prefixed_environ[rel_key] = std::move(val);
        } else if (stripped.precedence > it->second) {
            if (val != prefixed_environ[rel_key]) {
                fprintf(stderr,
                        "Config key conflict: %s overrides %s\n",
                        display_keys[rel_key].c_str(),
                        raw_key.c_str());
            }
        } else {
            display_keys[rel_key] = raw_key;
            prefixed_environ[rel_key] = std::move(val);
        }
    }

    UpdateEnviron(prefixed_environ, unprefixed_environ, &display_keys);
    report_event_full_access_log_ = EnvUtil::GetEnv("KVCM_REPORT_EVENT_FULL_ACCESS_LOG", false);
    get_host_cache_state_full_access_log_ = EnvUtil::GetEnv("KVCM_GET_HOST_CACHE_STATE_FULL_ACCESS_LOG", false);

    bool success = true;
    for (const auto &[key, raw_val] : prefixed_environ) {
        std::string val = raw_val;
        StringUtil::Trim(val);
        const auto display_it = display_keys.find(key);
        const std::string &display_key = display_it != display_keys.end() ? display_it->second : key;
        if (!ApplySetting(key, val, true, 0, display_key))
            success = false;
    }
    for (const auto &[key, raw_val] : unprefixed_environ) {
        std::string val = raw_val;
        StringUtil::Trim(val);
        if (!ApplySetting(key, val, false, 0, key))
            success = false;
    }
    return success;
}

void ServerConfig::UpdateEnviron(EnvironMap &prefixed_environ,
                                 EnvironMap &unprefixed_environ,
                                 EnvironMap *display_keys) {
    // 系统环境变量具有最高优先级，覆盖传入的 environ 中的同名配置项。
    for (const auto &entry : kSettingsMap) {
        const auto candidates = distribution::BuildConfigEnvCandidates(entry.first, *distribution_profile_);
        for (const auto &candidate : candidates) {
            const auto lookup = EnvUtil::LookupRawWithSource(candidate.c_str());
            if (lookup.value != nullptr) {
                if (*lookup.value != '\0') {
                    prefixed_environ[entry.first] = lookup.value;
                    if (display_keys != nullptr) {
                        (*display_keys)[entry.first] =
                            distribution::FormatDisplayConfigKey(entry.first, *distribution_profile_);
                    }
                    break;
                }
                if (lookup.from_hook) {
                    // Explicit empty hook overrides suppress lower-priority environment aliases.
                    break;
                }
            }
        }
    }
    for (const auto &entry : worker_settings_) {
        const std::string &key = entry.first;
        const char *value = EnvUtil::GetEnvRawWithProfile(key.c_str(), *distribution_profile_);
        if (!value) {
            std::string underscore_key = key;
            std::replace(underscore_key.begin(), underscore_key.end(), '.', '_');
            if (underscore_key != key) {
                value = EnvUtil::GetEnvRawWithProfile(underscore_key.c_str(), *distribution_profile_);
            }
        }
        if (value) {
            unprefixed_environ[key] = value;
        }
    }
}

std::string ServerConfig::DumpEffectiveConfig() const {
    std::string out;
    for (const auto &[key, raw_value] : effective_settings_) {
        out.append(key);
        out.push_back('=');
        out.append(EscapeSingleLine(raw_value));
        out.push_back('\n');
    }
    return out;
}

bool ServerConfig::Check() {
    const bool nacos = coordination_uri_.rfind("nacos://", 0) == 0;
    if (nacos != (registry_storage_uri_.rfind("nacos://", 0) == 0)) {
        const auto coord_key = distribution::FormatDisplayConfigKey("coordination.uri", *distribution_profile_);
        const auto reg_key = distribution::FormatDisplayConfigKey("registry_storage.uri", *distribution_profile_);
        fprintf(stderr, "Nacos requires both %s and %s to use nacos://\n", coord_key.c_str(), reg_key.c_str());
        return false;
    }
    if (nacos && !CheckMasterNacosConfig(coordination_uri_,
                                         registry_storage_uri_,
                                         GetLeaderElectorLeaseMs(),
                                         leader_elector_loop_interval_ms_,
                                         distribution_profile_->display_config_prefix)) {
        return false;
    }
    // registry_storage_uri is optional: when empty, RegistryStorageBackendFactory
    // falls back to local backend. No validation needed for empty value.

    // A synchronous server needs a polling thread in addition to a handler.
    // Zero derives the quota from hardware concurrency; -1 keeps the framework default.
    if (service_grpc_max_threads_ < -1 || service_grpc_max_threads_ == 1) {
        const auto grpc_key = distribution::FormatDisplayConfigKey("service.grpc_max_threads", *distribution_profile_);
        fprintf(stderr, "%s must be -1 (framework default), 0 (auto), or at least 2\n", grpc_key.c_str());
        return false;
    }

    if (!MetricsReporterFactory::IsSupportedType(metrics_reporter_type_)) {
        const auto reporter_key = distribution::FormatDisplayConfigKey("metrics.reporter_type", *distribution_profile_);
        fprintf(stderr,
                "Unsupported %s [%s], supported types: %s\n",
                reporter_key.c_str(),
                metrics_reporter_type_.c_str(),
                MetricsReporterFactory::SupportedTypes());
        return false;
    }

    // Validate revisit_interval_buckets if set
    if (!revisit_interval_buckets_.empty()) {
        auto boundaries = ParseRevisitIntervalBuckets(revisit_interval_buckets_);
        if (boundaries.empty()) {
            return false; // ParseRevisitIntervalBuckets already printed the error
        }
    }

    if (cache_reclaimer_inflight_delete_timeout_ms_ == 0 ||
        cache_reclaimer_pending_location_limit_per_group_type_ == 0 ||
        cache_reclaimer_pending_bytes_limit_per_group_type_ == 0 ||
        cache_reclaimer_pending_delete_handler_limit_ == 0 || cache_reclaimer_pending_bytes_limit_ == 0) {
        fprintf(stderr, "CacheReclaimer async delete limits and timeout must be greater than zero\n");
        return false;
    }

    if (cache_reclaimer_group_lru_max_sampling_size_ == 0 || cache_reclaimer_group_lru_min_sampling_ratio_ == 0 ||
        cache_reclaimer_group_lru_min_sampling_ratio_ > std::numeric_limits<std::size_t>::max() ||
        (cache_reclaimer_group_lru_recover_sampling_ratio_pct_ != 0 &&
         cache_reclaimer_group_lru_recover_sampling_ratio_pct_ < 100) ||
        cache_reclaimer_group_lru_recover_sampling_ratio_pct_ > std::numeric_limits<std::size_t>::max() ||
        cache_reclaimer_recover_key_sampling_size_per_task_ > std::numeric_limits<std::size_t>::max() ||
        cache_reclaimer_group_lru_max_delete_requests_per_round_ == 0 ||
        cache_reclaimer_group_lru_max_sampling_size_ > std::numeric_limits<std::size_t>::max() ||
        cache_reclaimer_group_lru_max_delete_requests_per_round_ > std::numeric_limits<std::size_t>::max()) {
        fprintf(stderr, "CacheReclaimer Group LRU limits are invalid or exceed size_t\n");
        return false;
    }

    if (schedule_plan_executor_thread_count_ <= 1 || schedule_plan_migration_worker_budget_ == 0 ||
        schedule_plan_migration_worker_budget_ >= static_cast<uint32_t>(schedule_plan_executor_thread_count_)) {
        fprintf(stderr,
                "SchedulePlanExecutor requires thread_count > 1 and 0 < migration_worker_budget < thread_count\n");
        return false;
    }

    if (meta_query_worker_count_ == 0 || meta_query_worker_count_ > 64 || meta_query_parallel_threshold_ == 0 ||
        meta_query_chunk_size_ == 0 || meta_query_chunk_size_ > meta_query_parallel_threshold_) {
        fprintf(stderr,
                "Meta query executor requires 1 <= worker_count <= 64 and 0 < chunk_size <= parallel_threshold\n");
        return false;
    }

    if (write_location_manager_session_shard_count_ == 0 ||
        write_location_manager_session_shard_count_ > WriteLocationManager::kMaxShardCount ||
        write_location_manager_location_shard_count_ == 0 ||
        write_location_manager_location_shard_count_ > WriteLocationManager::kMaxShardCount) {
        fprintf(stderr,
                "WriteLocationManager requires 1 <= session_shard_count, location_shard_count <= %zu\n",
                WriteLocationManager::kMaxShardCount);
        return false;
    }

    if (cache_gc_enabled_ &&
        (cache_gc_scan_interval_ms_ <= 0 || cache_gc_round_pause_ms_ < 0 || cache_gc_scan_batch_size_ == 0 ||
         cache_gc_scan_batch_size_ > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
         cache_gc_max_inflight_delete_requests_ == 0 ||
         cache_gc_max_inflight_delete_requests_ > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
         cache_gc_orphan_writing_grace_period_ms_ < kMinCacheGcOrphanWritingGracePeriodMs ||
         (cache_gc_event_report_cleanup_enabled_ && cache_gc_event_report_action_batch_size_ == 0))) {
        fprintf(stderr,
                "Cache GC scan interval, batch size and max in-flight requests must be greater than zero; round "
                "pause must be non-negative; orphan WRITING grace must be at least %ldms; EventReport action "
                "batch size must be greater than zero when enabled\n",
                kMinCacheGcOrphanWritingGracePeriodMs);
        return false;
    }
    return true;
}

} // namespace kv_cache_manager
