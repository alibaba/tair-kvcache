#include <filesystem>
#include <map>
#include <shared_mutex>
#include <utility>

#include "src/master/config/leader_elector.h"
#include "src/master/manager/cache_manager.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/meta_indexer_manager.h"
#include "src/master/meta/meta_rocks_backend.h"
#include "src/master/meta/metadata_replica_store.h"
#include "src/master/meta/metadata_replication.h"
#include "src/master/metrics/metrics_lifecycle.h"
#include "src/master/metrics/metrics_registry.h"
#include "src/master/service/meta_service_impl.h"
#include "src/master/service/replication/metadata_replication.h"
#include "src/master/service/replication/metadata_volume.h"
#include "src/master/service/server.h"

namespace kv_cache_manager {

// Only the regular metrics thread updates these series. Retire samples when
// a stream leaves this node or a database is closed, including after handoff.
struct Server::MetadataMetricSeries {
    double &Gauge(const std::string &name, const MetricsTags &tags) { return current[{name, tags}]; }

    void Publish(MetricsRegistry &registry, const MetricsLifecycle &lifecycle) {
        // No filesystem, engine or replication calls under the metrics lifecycle lock.
        std::shared_lock lock(lifecycle.mut_, std::try_to_lock);
        if (lock.owns_lock()) {
            for (const auto &[key, value] : current) {
                registry.GetGauge(key.first, key.second) = value;
            }
            for (const auto &[key, value] : previous) {
                if (!current.contains(key)) {
                    registry.Remove(key.first, key.second);
                }
            }
            previous.swap(current);
        }
        current.clear();
    }

    void Disk(const MetricsTags &tags, const std::filesystem::path &directory) {
        MetadataVolume volume;
        const bool ok = volume.Read(directory);
        Gauge("meta_replication.disk_probe_ok", tags) = ok;
        if (ok) {
            Gauge("meta_replication.disk_total_bytes", tags) = volume.capacity;
            Gauge("meta_replication.disk_available_bytes", tags) = volume.available;
            Gauge("meta_replication.disk_usage_ratio", tags) =
                1.0 - static_cast<double>(volume.available) / volume.capacity;
        }
    }

    void Rocks(const MetricsTags &tags, const MetaRocksBackend::StorageStats &stats) {
        Gauge("meta_rocksdb.stats_available", tags) = stats.available;
        Gauge("meta_rocksdb.persistent_failure", tags) = stats.persistent_failure;
        if (!stats.available) {
            return;
        }
        Gauge("meta_rocksdb.total_sst_bytes", tags) = stats.total_sst_bytes;
        Gauge("meta_rocksdb.live_sst_bytes", tags) = stats.live_sst_bytes;
        Gauge("meta_rocksdb.estimate_live_data_bytes", tags) = stats.estimate_live_data_bytes;
        Gauge("meta_rocksdb.pending_compaction_bytes", tags) = stats.pending_compaction_bytes;
        Gauge("meta_rocksdb.level0_files", tags) = stats.level0_files;
        Gauge("meta_rocksdb.max_background_jobs", tags) = stats.max_background_jobs;
        Gauge("meta_rocksdb.max_subcompactions", tags) = stats.max_subcompactions;
        Gauge("meta_rocksdb.running_compactions", tags) = stats.running_compactions;
        Gauge("meta_rocksdb.compaction_pending", tags) = stats.compaction_pending;
        Gauge("meta_rocksdb.write_stopped", tags) = stats.write_stopped;
        Gauge("meta_rocksdb.delayed_write_rate", tags) = stats.delayed_write_rate;
        Gauge("meta_rocksdb.background_errors", tags) = stats.background_errors;
    }

    using Key = std::pair<std::string, MetricsTags>;
    std::map<Key, double> previous, current;
};

void Server::ReportMetadataRole() {
    const MetricsTags tags{{"replication_group", config_.MetaReplicationGroupId()}};
    metrics_registry_->GetGauge("meta_replication.node_phase", tags) = static_cast<int>(metadata_role_.load());
    metrics_registry_->GetGauge("meta_replication.campaign_eligible", tags) = metadata_campaign_eligible_.load();
    metrics_registry_->GetGauge("meta_replication.serving_epoch", tags) = leader_elector_->ServingEpoch();
    metrics_registry_->GetGauge("meta_replication.accepting_requests", tags) = meta_impl_->AcceptingLeaderRequests();
    metrics_registry_->GetGauge("meta_replication.read_ready", tags) = ReadReady();
}

void Server::ReportMetadataMetrics() {
    const auto &group = config_.MetaReplicationGroupId();
    const MetricsTags node_tags{{"replication_group", group}};
    const auto recovery = metadata_replication_->GetRecoverySnapshot();
    auto publish_total = [&](const char *name, uint64_t total) {
        auto counter = metrics_registry_->GetCounter(name, node_tags);
        const auto previous = counter.Get();
        if (total >= previous) {
            counter += total - previous;
        }
    };
    publish_total("meta_replication.recovery_attempts_total", recovery.attempts);
    publish_total("meta_replication.recovery_failures_total", recovery.failures);
    metrics_registry_->GetGauge("meta_replication.local_recovered", node_tags) = metadata_local_recovered_.load();
    metrics_registry_->GetGauge("meta_replication.recovery_state", node_tags) = static_cast<int>(recovery.state);
    metrics_registry_->GetGauge("meta_replication.recovery_last_failure", node_tags) =
        static_cast<int>(recovery.last_failure);
    metrics_registry_->GetGauge("meta_replication.recovery_consecutive_failures", node_tags) =
        recovery.consecutive_failures;
    metrics_registry_->GetGauge("meta_replication.recovery_duration_seconds", node_tags) = recovery.duration_seconds;
    metrics_registry_->GetGauge("meta_replication.recovery_last_success_timestamp_seconds", node_tags) =
        recovery.last_success_timestamp_seconds;
    metrics_registry_->GetGauge("meta_replication.recovery_downloaded_bytes", node_tags) = recovery.downloaded_bytes;
    metrics_registry_->GetGauge("meta_replication.recovery_total_bytes", node_tags) = recovery.total_bytes;
    metrics_registry_->GetGauge("meta_replication.recovery_finishing", node_tags) = recovery.finishing;
    metrics_registry_->GetGauge("meta_replication.recovery_finish_unconfirmed", node_tags) =
        recovery.finish_unconfirmed;

    if (!metadata_metric_series_) {
        metadata_metric_series_ = std::make_shared<MetadataMetricSeries>();
    }
    auto &series = *metadata_metric_series_;
    series.Disk({{"replication_group", group}, {"area", "replica"}}, config_.MetaReplicationStorageDirectory());
    if (config_.MetaRecoveryEnabled()) {
        std::error_code error;
        const auto work = config_.MetaRecoveryWorkDirectory().empty()
                              ? std::filesystem::temp_directory_path(error)
                              : std::filesystem::path(config_.MetaRecoveryWorkDirectory());
        series.Disk({{"replication_group", group}, {"area", "recovery"}}, work);
    }

    // Sample the actual database after hot adoption. Its path can differ from
    // the primary URI in the registry. Never hold a shard lock across a probe.
    auto databases = metadata_replica_store_->GetRocksStorageStats();
    if (const auto indexers = cache_manager_->meta_indexer_manager()) {
        for (const auto &[id, weak] : indexers->TryGetWeakIndexers()) {
            const auto indexer = weak.lock();
            MetaRocksBackend::StorageStats stats;
            if (indexer && indexer->GetRocksStorageStats(stats)) {
                databases.insert_or_assign(id, std::move(stats));
            }
        }
    }
    for (const auto &[id, stats] : databases) {
        series.Rocks({{"replication_group", group}, {"instance_id", id}}, stats);
        if (!stats.directory.empty()) {
            series.Disk({{"replication_group", group}, {"area", "database"}, {"instance_id", id}}, stats.directory);
        }
    }
    for (const auto &stream : metadata_replication_->GetSnapshot()) {
        MetricsTags tags{{"replication_group", group}, {"instance_id", stream.instance_id}};
        if (stream.peer_slot) {
            tags.emplace("peer_slot", std::to_string(*stream.peer_slot));
        }
        series.Gauge("meta_replication.state", tags) = static_cast<int>(stream.state);
        if (stream.state == MetadataReplicationState::kStopped) {
            continue;
        }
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
        series.Gauge("meta_replication.published_records", tags) = published;
        series.Gauge("meta_replication.replica_memory_records", tags) = memory;
        series.Gauge("meta_replication.replica_durable_records", tags) = durable;
        series.Gauge("meta_replication.memory_lag_records", tags) = memory_lag;
        series.Gauge("meta_replication.durable_lag_records", tags) = durable_lag;
        series.Gauge("meta_replication.backup_quality", tags) = static_cast<int>(stream.backup.quality);
        series.Gauge("meta_replication.backup_dropped_batches", tags) = stream.backup.dropped_batches;
        series.Gauge("meta_replication.backup_failed_batches", tags) = stream.backup.failed_batches;
        if (const auto buffer = std::atomic_load(&metadata_replication_buffer_)) {
            const auto window = buffer->Stats(stream.instance_id);
            series.Gauge("meta_replication.buffered_records", tags) = window.buffered_records;
            series.Gauge("meta_replication.buffered_bytes", tags) = window.buffered_bytes;
        }
    }
    series.Publish(*metrics_registry_, *metrics_lifecycle_);
}

} // namespace kv_cache_manager
