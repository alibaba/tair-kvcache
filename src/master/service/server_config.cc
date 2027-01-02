#include "src/master/service/server_config.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <locale>
#include <sstream>
#include <stdio.h>
#include <unordered_set>
#include <utility>

#include "src/master/common/env_util.h"
#include "src/master/common/standard_uri.h"
#include "src/master/common/string_util.h"
#include "src/master/config/nacos_config.h"
#include "src/master/manager/cache_garbage_collector.h"
#include "src/master/manager/write_location_manager.h"
#include "src/master/metrics/metrics_reporter_factory.h"
#include "src/master/metrics/prometheus_exporter.h"
#include "src/master/service/util/report_event_body_budget.h"

namespace kv_cache_manager {

namespace {

constexpr size_t kMaxReplicationMembers = 6;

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

bool ParseUint64Setting(const std::string &value, uint64_t &out) {
    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
        return false;
    }
    try {
        out = std::stoull(value);
        return true;
    } catch (...) {
        return false;
    }
}

bool ValidReplicationMemberEndpoint(const std::string &value) {
    const auto delimiter = value.find(':');
    uint32_t port = 0;
    return value.size() <= 128 && delimiter != std::string::npos && delimiter > 0 &&
           value.substr(0, delimiter).find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789.-") == std::string::npos &&
           ParseBackoffMs(value.substr(delimiter + 1), port) && port <= 65535 &&
           value.substr(delimiter + 1) == std::to_string(port);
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

uint32_t ServerConfig::ResolveServiceWorkerThreadNum(double effective_cpus) const {
    if (service_worker_thread_num_ > 0) {
        return service_worker_thread_num_;
    }
    return std::max(2u, static_cast<uint32_t>(std::ceil(effective_cpus * 1.5)));
}

uint32_t ServerConfig::ResolveFastPathWorkerThreadNum(uint32_t total) const {
    if (total <= 1 || fast_path_ratio_ == 0) {
        return 0;
    }
    // Compare shares to avoid rounding 50 * 0.14 up from 7.000000000000001 to 8.
    const auto base = static_cast<uint32_t>(total * fast_path_ratio_);
    return std::min(total - 1, base + (static_cast<double>(base) / total < fast_path_ratio_));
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
    {"kvcm.meta_replication.enabled", [](const std::string &value, ServerConfig *config) {
         if (value != "true" && value != "false") {
             return false;
         }
         config->meta_replication_enabled_ = value == "true";
         return true;
     }},
    {"kvcm.meta_replication.peer_endpoint", [](const std::string &value, ServerConfig *config) {
         config->meta_replication_peer_endpoint_ = value;
         return true;
     }},
    {"kvcm.meta_replication.members", [](const std::string &value, ServerConfig *config) {
         std::vector<std::string> members;
         std::unordered_set<std::string> endpoints;
         for (size_t start = 0; start < value.size();) {
             const auto end = value.find(',', start);
             auto endpoint = value.substr(start, end == std::string::npos ? end : end - start);
             if (members.size() == kMaxReplicationMembers || !ValidReplicationMemberEndpoint(endpoint) ||
                 !endpoints.insert(endpoint).second || end == value.size() - 1) return false;
             members.push_back(std::move(endpoint));
             if (end == std::string::npos) break;
             start = end + 1;
         }
         config->meta_replication_members_ = std::move(members);
         config->meta_replication_topology_id_ = value;
         return true;
     }},
    {"kvcm.meta_replication.local_slot", [](const std::string &value, ServerConfig *config) {
         uint64_t slot = 0;
         if (!ParseUint64Setting(value, slot) || slot >= kMaxReplicationMembers) return false;
         config->meta_replication_local_slot_ = static_cast<uint32_t>(slot);
         return true;
     }},
    {"kvcm.meta_replication.group_id", [](const std::string &value, ServerConfig *config) {
         config->meta_replication_group_id_ = value;
         return true;
     }},
    {"kvcm.meta_replication.baseline_id", [](const std::string &value, ServerConfig *config) {
         config->meta_replication_baseline_id_ = value;
         return true;
     }},
    {"kvcm.meta_replication.replica_storage_uri", [](const std::string &value, ServerConfig *config) {
         config->meta_replication_storage_uri_ = value;
         return true;
     }},
    {"kvcm.meta_replication.buffer_records", [](const std::string &value, ServerConfig *config) {
         return !value.empty() && value.find_first_not_of("0123456789") == std::string::npos &&
                ParseUint32Setting(value, config->meta_replication_buffer_records_);
     }},
    {"kvcm.meta_replication.buffer_bytes", [](const std::string &value, ServerConfig *config) {
         return ParseUint64Setting(value, config->meta_replication_buffer_bytes_);
     }},
    {"kvcm.meta_replication.max_batch_bytes", [](const std::string &value, ServerConfig *config) {
         return !value.empty() && value.find_first_not_of("0123456789") == std::string::npos &&
                ParseUint32Setting(value, config->meta_replication_max_batch_bytes_);
     }},
    {"kvcm.meta_replication.max_batch_records", [](const std::string &value, ServerConfig *config) {
         return !value.empty() && value.find_first_not_of("0123456789") == std::string::npos &&
                ParseUint32Setting(value, config->meta_replication_max_batch_records_);
     }},
    {"kvcm.meta_replication.rpc_timeout_ms", [](const std::string &value, ServerConfig *config) {
         return !value.empty() && value.find_first_not_of("0123456789") == std::string::npos &&
                ParseUint32Setting(value, config->meta_replication_rpc_timeout_ms_);
     }},
    {"kvcm.meta_replication.retry_interval_ms", [](const std::string &value, ServerConfig *config) {
         return !value.empty() && value.find_first_not_of("0123456789") == std::string::npos &&
                ParseUint32Setting(value, config->meta_replication_retry_interval_ms_);
     }},
    {"kvcm.meta_replication.handoff_timeout_ms", [](const std::string &value, ServerConfig *config) {
         return ParseUint32Setting(value, config->meta_handoff_timeout_ms_);
     }},
    {"kvcm.meta_replication.restart_lease_file", [](const std::string &value, ServerConfig *config) {
         config->meta_restart_lease_file_ = value;
         return value.empty() || value.front() == '/';
     }},
    {"kvcm.meta_replication.worker_count", [](const std::string &value, ServerConfig *config) {
         return !value.empty() && value.find_first_not_of("0123456789") == std::string::npos &&
                ParseUint32Setting(value, config->meta_replication_worker_count_);
     }},
    {"kvcm.meta_recovery.enabled", [](const std::string &value, ServerConfig *config) {
         if (value != "true" && value != "false") return false;
         config->meta_recovery_enabled_ = value == "true";
         return true;
     }},
    {"kvcm.meta_recovery.work_directory", [](const std::string &value, ServerConfig *config) {
         if ((!value.empty() && value.front() != '/') || value.find('\0') != std::string::npos) return false;
         config->meta_recovery_work_directory_ = value;
         return true;
     }},
    {"kvcm.meta_recovery.spill_bytes", [](const std::string &value, ServerConfig *config) {
         return ParseUint64Setting(value, config->meta_recovery_spill_bytes_);
     }},
    {"kvcm.meta_recovery.inbox_bytes", [](const std::string &value, ServerConfig *config) {
         return ParseUint64Setting(value, config->meta_recovery_inbox_bytes_);
     }},
    {"kvcm.meta_recovery.timeout_ms", [](const std::string &value, ServerConfig *config) {
         return ParseUint32Setting(value, config->meta_recovery_timeout_ms_);
     }},
    {"kvcm.meta_recovery.retry_interval_ms", [](const std::string &value, ServerConfig *config) {
         return ParseUint32Setting(value, config->meta_recovery_retry_interval_ms_);
     }},
    {"kvcm.meta_recovery.max_snapshot_bytes", [](const std::string &value, ServerConfig *config) {
         return ParseUint64Setting(value, config->meta_recovery_max_snapshot_bytes_);
     }},
    {"kvcm.meta_recovery.min_free_bytes", [](const std::string &value, ServerConfig *config) {
         return ParseUint64Setting(value, config->meta_recovery_min_free_bytes_);
     }},
    {"kvcm.meta_recovery.chunk_bytes", [](const std::string &value, ServerConfig *config) {
         return ParseUint32Setting(value, config->meta_recovery_chunk_bytes_);
     }},
    {"kvcm.meta_recovery.bytes_per_second", [](const std::string &value, ServerConfig *config) {
         return ParseUint64Setting(value, config->meta_recovery_bytes_per_second_);
     }},
    {"kvcm.meta_recovery.scan_batch_size", [](const std::string &value, ServerConfig *config) {
         return ParseUint32Setting(value, config->meta_recovery_scan_batch_size_);
     }},
    {"kvcm.meta_recovery.scan_workers", [](const std::string &value, ServerConfig *config) {
         return ParseUint32Setting(value, config->meta_recovery_scan_workers_);
     }},
    {"kvcm.meta_recovery.replay_workers", [](const std::string &value, ServerConfig *config) {
         return ParseUint32Setting(value, config->meta_recovery_replay_workers_);
     }},
    {"kvcm.registry_storage.uri",
     [](const std::string &value, ServerConfig *config) {
         config->registry_storage_uri_ = value;
         return true;
     }},
    {"kvcm.coordination.uri",
     [](const std::string &value, ServerConfig *config) {
         config->coordination_uri_ = value;
         return true;
     }},
    {"kvcm.distributed_lock.uri",
     [](const std::string &value, ServerConfig *config) {
         // Backward compatibility: only set if not already set by kvcm.coordination.uri
         if (config->coordination_uri_.empty()) {
             config->coordination_uri_ = value;
         }
         return true;
     }},
    {"kvcm.leader_elector.node_id",
     [](const std::string &value, ServerConfig *config) {
         config->leader_elector_node_id_ = value;
         return true;
     }},
    {"kvcm.leader_elector.lease_ms",
     [](const std::string &value, ServerConfig *config) {
         size_t end = 0;
         config->leader_elector_lease_ms_ = std::stol(value, &end);
         return end == value.size();
     }},
    {"kvcm.leader_elector.loop_interval_ms",
     [](const std::string &value, ServerConfig *config) {
         config->leader_elector_loop_interval_ms_ = std::stol(value);
         return true;
     }},
    {"kvcm.service.io_thread_num",
     [](const std::string &value, ServerConfig *config) {
         config->service_io_thread_num_ = std::stoi(value);
         return true;
     }},
    {"kvcm.service.grpc_max_threads",
     [](const std::string &value, ServerConfig *config) {
         std::size_t parsed_length = 0;
         const auto parsed = std::stoll(value, &parsed_length);
         if (parsed_length != value.size() || parsed < -1 || parsed > std::numeric_limits<int32_t>::max()) {
             return false;
         }
         config->service_grpc_max_threads_ = static_cast<int32_t>(parsed);
         return true;
     }},
    {"kvcm.service.grpc_max_receive_message_bytes",
     [](const std::string &value, ServerConfig *config) {
         std::size_t parsed_length = 0;
         config->service_grpc_max_receive_message_bytes_ = std::stoi(value, &parsed_length);
         return parsed_length == value.size() && config->service_grpc_max_receive_message_bytes_ > 0;
     }},
    {"kvcm.service.grpc_memory_quota_bytes",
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
    {"kvcm.service.http_report_event_body_budget_bytes",
     [](const std::string &value, ServerConfig *config) {
         uint32_t bytes = 0;
         if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos ||
             !ParseUint32Setting(value, bytes) || bytes > ReportEventBodyBudget::kMaxBytes) {
             return false;
         }
         config->http_report_event_body_budget_bytes_ = bytes;
         return true;
     }},
    {"kvcm.service.grpc_cq_thread_num",
     [](const std::string &value, ServerConfig *config) {
         return !value.empty() && value.front() != '-' &&
                ParseUint32Setting(value, config->service_grpc_cq_thread_num_);
     }},
    {"kvcm.service.worker_thread_num",
     [](const std::string &value, ServerConfig *config) {
         return !value.empty() && value.front() != '-' &&
                ParseUint32Setting(value, config->service_worker_thread_num_);
     }},
    {"kvcm.service.worker_queue_capacity",
     [](const std::string &value, ServerConfig *config) {
         return !value.empty() && value.front() != '-' &&
                ParseUint32Setting(value, config->service_worker_queue_capacity_);
     }},
    {"kvcm.service.fast_path_ratio",
     [](const std::string &value, ServerConfig *config) {
         double ratio = 0;
         std::istringstream input(value);
         input.imbue(std::locale::classic());
         if (!(input >> std::noskipws >> ratio) || !input.eof() || !std::isfinite(ratio) || ratio < 0 || ratio >= 1) {
             return false;
         }
         config->fast_path_ratio_ = ratio;
         return true;
     }},
    {"kvcm.service.fast_path_worker_thread_num",
     [](const std::string &, ServerConfig *) {
         fprintf(stderr, "Replace experimental fast_path_worker_thread_num with kvcm.service.fast_path_ratio\n");
         return false;
     }},
    {"kvcm.service.fast_path_worker_queue_capacity",
     [](const std::string &value, ServerConfig *config) {
         return !value.empty() && value.front() != '-' &&
                ParseUint32Setting(value, config->fast_path_worker_queue_capacity_);
     }},
    {"kvcm.service.worker_shutdown_mode",
     [](const std::string &value, ServerConfig *config) {
         config->service_worker_shutdown_mode_ = value;
         return value == "discard_pending" || value == "drain";
     }},
    {"kvcm.service.rpc_port",
     [](const std::string &value, ServerConfig *config) {
         config->service_rpc_port_ = std::stoi(value);
         return true;
     }},
    {"kvcm.service.http_port",
     [](const std::string &value, ServerConfig *config) {
         config->service_http_port_ = std::stoi(value);
         return true;
     }},
    {"kvcm.service.admin_rpc_port",
     [](const std::string &value, ServerConfig *config) {
         config->service_admin_rpc_port_ = std::stoi(value);
         return true;
     }},
    {"kvcm.service.admin_http_port",
     [](const std::string &value, ServerConfig *config) {
         config->service_admin_http_port_ = std::stoi(value);
         return true;
     }},
    {"kvcm.kv_meta.enabled",
     [](const std::string &value, ServerConfig *config) {
         config->kv_meta_enabled_ = value == "true";
         return value == "true" || value == "false";
     }},
    {"kvcm.service.enable_debug_service",
     [](const std::string &value, ServerConfig *config) {
         config->enable_debug_service_ = value == "true";
         return true;
     }},
    {"kvcm.logger.log_level",
     [](const std::string &value, ServerConfig *config) {
         // 0: auto, 1: fatal, 2: error, 3: warn, 4: info, 5: debug
         config->log_level_ = std::stoi(value);
         return true;
     }},
    {"kvcm.logger.access_log_payload_mode",
     [](const std::string &value, ServerConfig *config) {
         if (value != "metadata" && value != "full") {
             return false;
         }
         config->include_access_log_payload_ = value == "full";
         return true;
     }},
    {"kvcm.startup_config",
     [](const std::string &value, ServerConfig *config) {
         config->startup_config_ = value;
         return true;
     }},
    {"kvcm.schedule_plan_executor_thread_count",
     [](const std::string &value, ServerConfig *config) {
         config->schedule_plan_executor_thread_count_ = std::stoi(value);
         return true;
     }},
    {"kvcm.schedule_plan_migration_worker_budget",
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
    {"kvcm.max_total_index_capacity_ratio",
     [](const std::string &value, ServerConfig *config) {
         return ParseCapacityRatio(value, config->max_total_index_capacity_ratio_);
     }},
    {"kvcm.meta_query.worker_count",
     [](const std::string &value, ServerConfig *config) {
         return ParseUint32Setting(value, config->meta_query_worker_count_);
     }},
    {"kvcm.meta_query.parallel_threshold",
     [](const std::string &value, ServerConfig *config) {
         return ParseUint32Setting(value, config->meta_query_parallel_threshold_);
     }},
    {"kvcm.meta_query.chunk_size",
     [](const std::string &value, ServerConfig *config) {
         return ParseUint32Setting(value, config->meta_query_chunk_size_);
     }},
    {"kvcm.write_location_manager.session_shard_count",
     [](const std::string &value, ServerConfig *config) {
         uint32_t parsed = 0;
         if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos ||
             !ParseUint32Setting(value, parsed) || parsed < 1 || parsed > WriteLocationManager::kMaxShardCount) {
             return false;
         }
         config->write_location_manager_session_shard_count_ = parsed;
         return true;
     }},
    {"kvcm.write_location_manager.location_shard_count",
     [](const std::string &value, ServerConfig *config) {
         uint32_t parsed = 0;
         if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos ||
             !ParseUint32Setting(value, parsed) || parsed < 1 || parsed > WriteLocationManager::kMaxShardCount) {
             return false;
         }
         config->write_location_manager_location_shard_count_ = parsed;
         return true;
     }},
    {"kvcm.delete_admission.reclaimer_requests", DeleteLimitSetting("reclaimer_requests")},
    {"kvcm.delete_admission.reclaimer_locations", DeleteLimitSetting("reclaimer_locations")},
    {"kvcm.delete_admission.reclaimer_bytes", DeleteLimitSetting("reclaimer_bytes")},
    {"kvcm.delete_admission.gc_requests", DeleteLimitSetting("gc_requests")},
    {"kvcm.delete_admission.gc_locations", DeleteLimitSetting("gc_locations")},
    {"kvcm.delete_admission.gc_bytes", DeleteLimitSetting("gc_bytes")},
    {"kvcm.delete_admission.trim_requests", DeleteLimitSetting("trim_requests")},
    {"kvcm.delete_admission.trim_locations", DeleteLimitSetting("trim_locations")},
    {"kvcm.delete_admission.trim_bytes", DeleteLimitSetting("trim_bytes")},
    {"kvcm.cache_reclaimer.key_sampling_size_total",
     [](const std::string &value, ServerConfig *config) {
         config->cache_reclaimer_key_sampling_size_total_ = std::stoull(value);
         return true;
     }},
    {"kvcm.cache_reclaimer.key_sampling_size_per_task",
     [](const std::string &value, ServerConfig *config) {
         config->cache_reclaimer_key_sampling_size_per_task_ = std::stoull(value);
         return true;
     }},
    {"kvcm.cache_reclaimer.del_batch_size",
     [](const std::string &value, ServerConfig *config) {
         config->cache_reclaimer_del_batch_size_ = std::stoull(value);
         return true;
     }},
    {"kvcm.cache_reclaimer.idle_interval_ms",
     [](const std::string &value, ServerConfig *config) {
         config->cache_reclaimer_idle_interval_ms_ = std::stol(value);
         return true;
     }},
    {"kvcm.cache_reclaimer.cron_thread_count",
     [](const std::string &value, ServerConfig *config) {
         auto &count = config->cache_reclaimer_cron_thread_count_;
         return value.find_first_not_of("0123456789") == std::string::npos &&
                ParseUint32Setting(value, count) && count > 0 && count <= 32;
     }},
    {"kvcm.cache_reclaimer.worker_size",
     [](const std::string &value, ServerConfig *config) {
         config->cache_reclaimer_worker_size_ = std::stol(value);
         return true;
     }},
    {"kvcm.cache_reclaimer.inflight_delete_timeout_ms",
     [](const std::string &value, ServerConfig *config) {
         config->cache_reclaimer_inflight_delete_timeout_ms_ = std::stoull(value);
         return true;
     }},
    {"kvcm.cache_reclaimer.pending_location_limit_per_group_type",
     [](const std::string &value, ServerConfig *config) {
         config->cache_reclaimer_pending_location_limit_per_group_type_ = std::stoull(value);
         return true;
     }},
    {"kvcm.cache_reclaimer.free_busy_initial_backoff_ms",
     [](const std::string &value, ServerConfig *config) {
         return ParseBackoffMs(value, config->free_busy_initial_backoff_ms_);
     }},
    {"kvcm.cache_reclaimer.free_busy_max_backoff_ms",
     [](const std::string &value, ServerConfig *config) {
         return ParseBackoffMs(value, config->free_busy_max_backoff_ms_);
     }},
    {"kvcm.cache_reclaimer.free_busy_retry_memory_limit_bytes",
     [](const std::string &value, ServerConfig *config) {
         if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
             return false;
         }
         config->free_busy_retry_memory_limit_bytes_ = std::stoull(value);
         return config->free_busy_retry_memory_limit_bytes_ > 0;
     }},
    {"kvcm.cache_reclaimer.pending_bytes_limit_per_group_type",
     [](const std::string &value, ServerConfig *config) {
         config->cache_reclaimer_pending_bytes_limit_per_group_type_ = std::stoull(value);
         return true;
     }},
    {"kvcm.cache_reclaimer.pending_delete_handler_limit",
     [](const std::string &value, ServerConfig *config) {
         config->cache_reclaimer_pending_delete_handler_limit_ = std::stoull(value);
         return true;
     }},
    {"kvcm.cache_reclaimer.pending_bytes_limit",
     [](const std::string &value, ServerConfig *config) {
         config->cache_reclaimer_pending_bytes_limit_ = std::stoull(value);
         return true;
     }},
    {"kvcm.cache_reclaimer.group_lru_min_sampling_ratio",
     [](const std::string &value, ServerConfig *config) {
         if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
             return false;
         }
         config->cache_reclaimer_group_lru_min_sampling_ratio_ = std::stoull(value);
         return config->cache_reclaimer_group_lru_min_sampling_ratio_ > 0;
     }},
    {"kvcm.cache_reclaimer.group_lru_recover_sampling_ratio_pct",
     [](const std::string &value, ServerConfig *config) {
         if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
             return false;
         }
         config->cache_reclaimer_group_lru_recover_sampling_ratio_pct_ = std::stoull(value);
         return config->cache_reclaimer_group_lru_recover_sampling_ratio_pct_ == 0 ||
                config->cache_reclaimer_group_lru_recover_sampling_ratio_pct_ >= 100;
     }},
    {"kvcm.cache_reclaimer.recover_key_sampling_size_per_task",
     [](const std::string &value, ServerConfig *config) {
         if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
             return false;
         }
         config->cache_reclaimer_recover_key_sampling_size_per_task_ = std::stoull(value);
         return true;
     }},
    {"kvcm.cache_reclaimer.group_lru_max_sampling_size",
     [](const std::string &value, ServerConfig *config) {
         if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
             return false;
         }
         config->cache_reclaimer_group_lru_max_sampling_size_ = std::stoull(value);
         return config->cache_reclaimer_group_lru_max_sampling_size_ > 0;
     }},
    {"kvcm.cache_reclaimer.group_lru_max_delete_requests_per_round",
     [](const std::string &value, ServerConfig *config) {
         if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
             return false;
         }
         config->cache_reclaimer_group_lru_max_delete_requests_per_round_ = std::stoull(value);
         return config->cache_reclaimer_group_lru_max_delete_requests_per_round_ > 0;
     }},
    {"kvcm.cache_gc.enabled",
     [](const std::string &value, ServerConfig *config) {
         config->cache_gc_enabled_ = value == "true";
         return value == "true" || value == "false";
     }},
    {"kvcm.cache_gc.scan_interval_ms",
     [](const std::string &value, ServerConfig *config) {
         config->cache_gc_scan_interval_ms_ = std::stoll(value);
         return true;
     }},
    {"kvcm.cache_gc.round_pause_ms",
     [](const std::string &value, ServerConfig *config) {
         config->cache_gc_round_pause_ms_ = std::stoll(value);
         return true;
     }},
    {"kvcm.cache_gc.scan_batch_size",
     [](const std::string &value, ServerConfig *config) {
         config->cache_gc_scan_batch_size_ = std::stoull(value);
         return true;
     }},
    {"kvcm.cache_gc.orphan_writing_grace_period_ms",
     [](const std::string &value, ServerConfig *config) {
         config->cache_gc_orphan_writing_grace_period_ms_ = std::stoll(value);
         return true;
     }},
    {"kvcm.cache_gc.max_inflight_delete_requests",
     [](const std::string &value, ServerConfig *config) {
         config->cache_gc_max_inflight_delete_requests_ = std::stoull(value);
         return true;
     }},
    {"kvcm.cache_gc.event_report_cleanup_enabled",
     [](const std::string &value, ServerConfig *config) {
         config->cache_gc_event_report_cleanup_enabled_ = value == "true";
         return value == "true" || value == "false";
     }},
    {"kvcm.cache_gc.event_report_action_batch_size",
     [](const std::string &value, ServerConfig *config) {
         config->cache_gc_event_report_action_batch_size_ = std::stoull(value);
         return true;
     }},
    {"kvcm.cache_gc.event_report_cleanup_during_recover_enabled",
     [](const std::string &value, ServerConfig *config) {
         config->cache_gc_event_report_cleanup_during_recover_enabled_ = value == "true";
         return value == "true" || value == "false";
     }},
    {"kvcm.metrics.reporter_type",
     [](const std::string &value, ServerConfig *config) {
         config->metrics_reporter_type_ = value;
         return true;
     }},
    {"kvcm.metrics.reporter_config",
     [](const std::string &value, ServerConfig *config) {
         config->metrics_reporter_config_ = value;
         return true;
     }},
    {"kvcm.metrics.prefix",
     [](const std::string &value, ServerConfig *config) {
         config->metrics_prefix_ = value;
         return true;
     }},
    {"kvcm.metrics.env_tag_mappings",
     [](const std::string &value, ServerConfig *config) {
         config->metrics_env_tag_mappings_ = value;
         return true;
     }},
    {"kvcm.metrics.redis_health_probe_enabled",
     [](const std::string &value, ServerConfig *config) {
         config->redis_health_probe_enabled_ = value == "true";
         return value == "true" || value == "false";
     }},
    {"kvcm.metrics.report_interval_ms",
     [](const std::string &value, ServerConfig *config) {
         config->metrics_report_interval_ms_ = std::stol(value);
         return true;
     }},
    {"kvcm.event.event_publishers_configs", [](const std::string &value, ServerConfig *config) {
         config->event_publishers_configs_ = value;
         return true;
     }},
    {"kvcm.service.advertised_host",
     [](const std::string &value, ServerConfig *config) {
         config->advertised_host_ = value;
         return true;
     }},
    {"kvcm.service.custom_info",
     [](const std::string &value, ServerConfig *config) {
         config->custom_info_ = value;
         return true;
     }},
    {"kvcm.metrics.enable_prometheus",
     [](const std::string &value, ServerConfig *config) {
         config->enable_prometheus_ = value == "true";
         return true;
     }},
    {"kvcm.metrics.prometheus_prefix",
     [](const std::string &value, ServerConfig *config) {
         config->prometheus_prefix_override_ = value;
         return true;
     }},
    {"kvcm.metrics.revisit_interval_buckets",
     [](const std::string &value, ServerConfig *config) {
         config->revisit_interval_buckets_ = value;
         return true;
     }}};
// clang-format on

bool ServerConfig::Parse(const std::string &config_file, const EnvironMap &environ) {
    // 1. 默认配置
    // 2. 以文件的配置作为基础配置
    // 3. 使用环境变量覆盖基础配置
    UpdateDefaultConfig();
    if (!ParseFromFile(config_file)) {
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
        prometheus_prefix_ = "kvcm";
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
            fprintf(stderr, "Invalid kvcm.metrics.env_tag_mappings entry [%s]: expected tag=ENV_NAME\n", entry.c_str());
            return false;
        }
        auto tag = entry.substr(0, equal);
        auto env_name = entry.substr(equal + 1);
        StringUtil::Trim(tag);
        StringUtil::Trim(env_name);
        if (tag.empty() || env_name.empty() || !mappings.emplace(tag, env_name).second) {
            fprintf(stderr,
                    "Invalid kvcm.metrics.env_tag_mappings entry [%s]: empty name or duplicate tag\n",
                    entry.c_str());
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
    service_rpc_port_ = default_service_ports_.first;
    service_http_port_ = default_service_ports_.second;
    for (auto &entry : worker_settings_)
        entry.second.clear();
    meta_replication_enabled_ = false;
    meta_replication_peer_endpoint_.clear();
    meta_replication_members_.clear();
    meta_replication_local_slot_.reset();
    meta_replication_topology_id_.clear();
    meta_replication_group_id_.clear();
    meta_replication_baseline_id_.clear();
    meta_replication_storage_uri_.clear();
    meta_replication_buffer_records_ = 102400;
    meta_replication_buffer_bytes_ = 64ULL * 1024 * 1024;
    meta_replication_max_batch_bytes_ = 4 * 1024 * 1024;
    meta_replication_max_batch_records_ = 4096;
    meta_replication_rpc_timeout_ms_ = 1000;
    meta_handoff_timeout_ms_ = 2000;
    meta_restart_lease_file_.clear();
    meta_replication_retry_interval_ms_ = 100;
    meta_replication_worker_count_ = 2;
    meta_recovery_enabled_ = true;
    meta_recovery_work_directory_.clear();
    meta_recovery_spill_bytes_ = 0;
    meta_recovery_inbox_bytes_ = 256ULL * 1024 * 1024;
    meta_recovery_timeout_ms_ = 300000;
    meta_recovery_retry_interval_ms_ = 1000;
    meta_recovery_max_snapshot_bytes_ = 1ULL << 40;
    meta_recovery_min_free_bytes_ = 0;
    meta_recovery_chunk_bytes_ = 1u << 20;
    meta_recovery_bytes_per_second_ = 64ULL * 1024 * 1024;
    meta_recovery_scan_batch_size_ = 1000;
    meta_recovery_scan_workers_ = 4;
    meta_recovery_replay_workers_ = 1;
    advertised_host_.clear();
    delete_limit_overrides_.clear();
    service_grpc_max_threads_ = 0;
    service_grpc_max_receive_message_bytes_ = kDefaultGrpcMaxReceiveMessageBytes;
    service_grpc_memory_quota_bytes_ = 0;
    http_report_event_body_budget_bytes_ = 0;
    service_grpc_cq_thread_num_ = 0;
    service_worker_thread_num_ = 0;
    service_worker_queue_capacity_ = 2048;
    fast_path_ratio_ = kDefaultFastPathRatio;
    fast_path_worker_queue_capacity_ = kDefaultFastQueueCapacity;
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
    prometheus_prefix_ = "kvcm";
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
    max_total_index_capacity_ratio_ = kDefaultMaxTotalIndexCapacityRatio;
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
    // One group can use all 32 workers, or four active groups can share up to eight lanes each.
    cache_reclaimer_worker_size_ = 32;
    cache_reclaimer_cron_thread_count_ = 4;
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
    cache_gc_orphan_writing_grace_period_ms_ = kMinCacheGcOrphanWritingGracePeriodMs;
    cache_gc_max_inflight_delete_requests_ = 32;
    cache_gc_event_report_cleanup_enabled_ = true;
    cache_gc_event_report_cleanup_during_recover_enabled_ = true;
    cache_gc_event_report_action_batch_size_ = 256;
}

bool ServerConfig::ApplySetting(const std::string &key, const std::string &value, int line) {
    auto setting = kSettingsMap.find(key);
    if (setting != kSettingsMap.end()) {
        try {
            if (setting->second(value, this))
                return true;
        } catch (const std::exception &) {}
    } else {
        auto extra = worker_settings_.find(key);
        if (extra == worker_settings_.end()) {
            if (line)
                fprintf(stderr, "Unknown config key at line %d: %s\n", line, key.c_str());
            else
                fprintf(stderr, "Unknown config key %s\n", key.c_str());
            return true;
        }
        if (!value.empty()) {
            extra->second = value;
            return true;
        }
    }
    if (line)
        fprintf(stderr, "Parse value failed at line %d: %s = %s\n", line, key.c_str(), value.c_str());
    else
        fprintf(stderr, "Invalid value for config: %s = %s\n", key.c_str(), value.c_str());
    return false;
}

bool ServerConfig::ParseFromFile(const std::string &config_file) {
    if (config_file.empty()) {
        fprintf(stdout, "Config file is empty, ignored.\n");
        return true;
    }
    std::ifstream in(config_file);
    if (!in.is_open()) {
        fprintf(stderr, "Open config file %s failed.\n", config_file.c_str());
        return false;
    }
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
        std::string key = line.substr(0, eq_pos);
        std::string val = line.substr(eq_pos + 1);
        StringUtil::Trim(key);
        StringUtil::Trim(val);
        if (!ApplySetting(key, val, line_no))
            success = false;
    }
    return success;
}

bool ServerConfig::ParseFromEnviron(const EnvironMap &environ) {
    EnvironMap copy_environ = environ;
    UpdateEnviron(copy_environ);
    report_event_full_access_log_ = EnvUtil::GetEnv("KVCM_REPORT_EVENT_FULL_ACCESS_LOG", false);
    get_host_cache_state_full_access_log_ = EnvUtil::GetEnv("KVCM_GET_HOST_CACHE_STATE_FULL_ACCESS_LOG", false);

    bool success = true;
    for (const auto &[k, v] : copy_environ) {
        std::string key = k, val = v;
        StringUtil::Trim(key);
        StringUtil::Trim(val);
        if (!ApplySetting(key, val))
            success = false;
    }
    return success;
}

void ServerConfig::UpdateEnviron(EnvironMap &environ) {
    // TODO 环境变量和原始ENV的覆盖关系
    // 系统环境变量具有最高优先级，覆盖了传入的environ中的同名配置项
    // 优先查带 `.` 的 key（如 kvcm.registry_storage.uri），查不到再尝试将 `.`
    // 替换为 `_` 后查（如 kvcm_registry_storage_uri），兼容 bash 等不支持
    // 变量名包含 `.` 的场景。
    auto collect = [&](const std::string &key, bool keep_empty) {
        const char *value = EnvUtil::GetEnvRaw(key.c_str());
        if (!value || (!*value && !keep_empty)) {
            std::string underscore_key = key;
            std::replace(underscore_key.begin(), underscore_key.end(), '.', '_');
            if (underscore_key != key) {
                value = EnvUtil::GetEnvRaw(underscore_key.c_str());
            }
        }
        if (value && (*value || keep_empty)) {
            environ[key] = value;
        }
    };
    for (const auto &entry : kSettingsMap)
        collect(entry.first, false);
    for (const auto &entry : worker_settings_)
        collect(entry.first, true);
}

std::string ServerConfig::MetaReplicationStorageDirectory() const {
    const auto root = StandardUri::FromUri(meta_replication_storage_uri_).GetPath();
    return std::filesystem::path(root).lexically_normal().string();
}

bool ServerConfig::Check() {
    if (MetaReplicationMulti() || meta_replication_local_slot_) {
        const auto count = meta_replication_members_.size();
        if (!meta_replication_enabled_ || count < 2 || count > kMaxReplicationMembers ||
            !meta_replication_local_slot_ || *meta_replication_local_slot_ >= count ||
            !meta_replication_peer_endpoint_.empty() || !meta_recovery_enabled_ ||
            meta_replication_worker_count_ < count - 1 || advertised_host_.empty() ||
            meta_replication_members_[*meta_replication_local_slot_] !=
                advertised_host_ + ":" + std::to_string(GetServiceRpcPort())) {
            fprintf(stderr,
                    "Invalid metadata replication topology: expected 2 to %zu members, matching local slot, "
                    "recovery enabled, at least one worker per peer, and no single-peer endpoint\n",
                    kMaxReplicationMembers);
            return false;
        }
    }
    if (meta_recovery_enabled_ && meta_replication_enabled_ &&
        (meta_recovery_inbox_bytes_ == 0 || meta_recovery_inbox_bytes_ > std::numeric_limits<size_t>::max() ||
         (meta_recovery_spill_bytes_ != 0 && (meta_recovery_work_directory_.empty() ||
          meta_recovery_spill_bytes_ > std::numeric_limits<size_t>::max() - meta_recovery_inbox_bytes_ ||
          meta_recovery_inbox_bytes_ < (64u << 20))) ||
         meta_recovery_timeout_ms_ == 0 || meta_recovery_retry_interval_ms_ == 0 ||
         meta_recovery_max_snapshot_bytes_ == 0 || meta_recovery_chunk_bytes_ == 0 ||
         meta_recovery_chunk_bytes_ > (4u << 20) || meta_recovery_bytes_per_second_ == 0 ||
         meta_recovery_scan_batch_size_ == 0 || meta_recovery_scan_batch_size_ > 65536 ||
         meta_recovery_scan_workers_ == 0 || meta_recovery_scan_workers_ > 8 ||
         meta_recovery_replay_workers_ == 0 || meta_recovery_replay_workers_ > 8)) {
        fprintf(stderr, "Invalid metadata recovery resource limits\n");
        return false;
    }
    const bool nacos = coordination_uri_.rfind("nacos://", 0) == 0;
    if (nacos != (registry_storage_uri_.rfind("nacos://", 0) == 0)) {
        fprintf(stderr, "Nacos requires both kvcm.coordination.uri and kvcm.registry_storage.uri to use nacos://\n");
        return false;
    }
    if (nacos &&
        !CheckMasterNacosConfig(
            coordination_uri_, registry_storage_uri_, GetLeaderElectorLeaseMs(), leader_elector_loop_interval_ms_)) {
        return false;
    }
    // registry_storage_uri is optional: when empty, RegistryStorageBackendFactory
    // falls back to local backend. No validation needed for empty value.

    if (meta_replication_enabled_) {
        if (meta_handoff_timeout_ms_ == 0 || meta_handoff_timeout_ms_ > 30000) {
            fprintf(stderr, "Metadata handoff timeout must be within 1-30000 ms\n");
            return false;
        }
        if (IsKvMetaEnabled()) {
            fprintf(stderr, "KVMeta does not support metadata replication's memory-primary storage mode\n");
            return false;
        }
        const StandardUri coordination_uri(coordination_uri_);
        const StandardUri replica_uri(meta_replication_storage_uri_);
        if ((!nacos && coordination_uri.GetProtocol() != "redis") ||
            (!MetaReplicationMulti() && meta_replication_peer_endpoint_.empty()) ||
            meta_replication_group_id_.empty() || meta_replication_baseline_id_.empty() ||
            replica_uri.GetProtocol() != "rocksdb" || replica_uri.GetParam("persistent_type") != "rocksdb") {
            fprintf(stderr,
                    "Metadata replication requires Redis or Nacos coordination, peer, group, "
                    "explicit baseline and a local cached RocksDB replica URI\n");
            return false;
        }
        if (meta_replication_buffer_records_ == 0 || meta_replication_buffer_bytes_ == 0 ||
            meta_replication_buffer_bytes_ > std::numeric_limits<size_t>::max() ||
            meta_replication_max_batch_bytes_ == 0 || meta_replication_max_batch_bytes_ > (8u << 20) ||
            meta_replication_max_batch_bytes_ > static_cast<uint32_t>(service_grpc_max_receive_message_bytes_) ||
            meta_replication_max_batch_bytes_ > meta_replication_buffer_bytes_ ||
            meta_replication_max_batch_records_ == 0 || meta_replication_max_batch_records_ > 65536 ||
            meta_replication_rpc_timeout_ms_ == 0 || meta_replication_retry_interval_ms_ == 0 ||
            meta_replication_worker_count_ == 0 || meta_replication_worker_count_ > 64) {
            fprintf(stderr,
                    "Metadata replication budgets, batch limits and timeouts must be positive; "
                    "batch bytes must fit the buffer and gRPC receive limit; worker_count must be at most 64\n");
            return false;
        }
    }

    // A synchronous server needs a polling thread in addition to a handler.
    // Zero derives the quota from hardware concurrency; -1 keeps the framework default.
    if (service_grpc_max_threads_ < -1 || service_grpc_max_threads_ == 1) {
        fprintf(stderr, "kvcm.service.grpc_max_threads must be -1 (framework default), 0 (auto), or at least 2\n");
        return false;
    }

    if (fast_path_ratio_ > 0 && service_worker_thread_num_ != 1 && fast_path_worker_queue_capacity_ == 0) {
        fprintf(stderr, "Fast path requires a positive queue capacity\n");
        return false;
    }

    if (!MetricsReporterFactory::IsSupportedType(metrics_reporter_type_)) {
        fprintf(stderr,
                "Unsupported kvcm.metrics.reporter_type [%s], supported types: %s\n",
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
