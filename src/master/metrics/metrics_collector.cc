#include "src/master/metrics/metrics_collector.h"

#include <memory>
#include <type_traits>
#include <utility>

#include "src/master/metrics/metrics_registry.h"

namespace kv_cache_manager {

MetricsCollector::MetricsCollector(std::shared_ptr<MetricsRegistry> metrics_registry) noexcept
    : metrics_registry_(std::move(metrics_registry)) {}

MetricsCollector::MetricsCollector(std::shared_ptr<MetricsRegistry> metrics_registry, MetricsTags metrics_tags) noexcept
    : metrics_registry_(std::move(metrics_registry)), metrics_tags_(std::move(metrics_tags)) {}

const MetricsTags &MetricsCollector::GetMetricsTags() const noexcept { return metrics_tags_; }

void MetricsCollectors::Reset() noexcept { metrics_collectors_ = std::make_unique<mc_vec_t>(); }

void MetricsCollectors::Init() noexcept { this->Reset(); }

void MetricsCollectors::AddMetricsCollector(std::shared_ptr<MetricsCollector> metrics_collector) const noexcept {
    // it is the caller's responsibility to properly init the metrics
    // collector before it is added
    if (metrics_collectors_ != nullptr) {
        metrics_collectors_->emplace_back(std::move(metrics_collector));
    }
}

MetricsCollectors::mc_vec_t MetricsCollectors::GetMetricsCollectors() const noexcept {
    if (metrics_collectors_ == nullptr) {
        return mc_vec_t{};
    }
    return *metrics_collectors_;
}

DEFINE_METRICS_NAME_(GrpcMetricsCollector, grpc, response_counter);

GrpcMetricsCollector::GrpcMetricsCollector(std::shared_ptr<MetricsRegistry> metrics_registry,
                                           MetricsTags metrics_tags) noexcept
    : MetricsCollector(std::move(metrics_registry), std::move(metrics_tags)) {}

bool GrpcMetricsCollector::Init() {
    if (!metrics_registry_) {
        return false;
    }
    REGISTER_METRICS_W_TAGS_COUNTER_(metrics_registry_, grpc, response_counter, metrics_tags_);
    return true;
}

/* ------------------- ServiceMetricsCollector ---------------------- */

// service metrics
#define DEFINE_METRICS_NAME_FOR_SERVICE(name) DEFINE_METRICS_NAME_(ServiceMetricsCollector, service, name)
#define REGISTER_COUNTER_METRICS_FOR_SERVICE(name)                                                                     \
    REGISTER_METRICS_W_TAGS_COUNTER_(metrics_registry_, service, name, metrics_tags_)
#define REGISTER_GAUGE_METRICS_FOR_SERVICE(name)                                                                       \
    REGISTER_METRICS_W_TAGS_GAUGE_(metrics_registry_, service, name, metrics_tags_)

DEFINE_METRICS_NAME_FOR_SERVICE(query_counter);
DEFINE_METRICS_NAME_FOR_SERVICE(query_rt_us);
DEFINE_METRICS_NAME_FOR_SERVICE(error_code);
DEFINE_METRICS_NAME_FOR_SERVICE(error_counter);
DEFINE_METRICS_NAME_FOR_SERVICE(request_queue_size);

// manager metrics
#define DEFINE_METRICS_NAME_FOR_MANAGER(name) DEFINE_METRICS_NAME_(ServiceMetricsCollector, manager, name)
#define REGISTER_COUNTER_METRICS_FOR_MANAGER(name)                                                                     \
    REGISTER_METRICS_W_TAGS_COUNTER_(metrics_registry_, manager, name, metrics_tags_)
#define REGISTER_GAUGE_METRICS_FOR_MANAGER(name)                                                                       \
    REGISTER_METRICS_W_TAGS_GAUGE_(metrics_registry_, manager, name, metrics_tags_)

DEFINE_METRICS_NAME_FOR_MANAGER(request_key_count);
DEFINE_METRICS_NAME_FOR_MANAGER(prefix_match_len);
DEFINE_METRICS_NAME_FOR_MANAGER(get_cache_location_query_block_counter);
DEFINE_METRICS_NAME_FOR_MANAGER(get_cache_location_hit_block_counter);
DEFINE_METRICS_NAME_FOR_MANAGER(prefix_match_time_us);
DEFINE_METRICS_NAME_FOR_MANAGER(batch_get_time_us);
DEFINE_METRICS_NAME_FOR_MANAGER(lock_write_location_retry_times);
DEFINE_METRICS_NAME_FOR_MANAGER(write_cache_io_cost_us);
DEFINE_METRICS_NAME_FOR_MANAGER(filter_write_cache_time_us);
DEFINE_METRICS_NAME_FOR_MANAGER(gen_write_location_us);
DEFINE_METRICS_NAME_FOR_MANAGER(put_write_location_manager_us);
DEFINE_METRICS_NAME_FOR_MANAGER(batch_get_location_time_us);
DEFINE_METRICS_NAME_FOR_MANAGER(batch_add_location_time_us);
DEFINE_METRICS_NAME_FOR_MANAGER(batch_update_location_time_us);

// meta searcher metrics
#define DEFINE_METRICS_NAME_FOR_META_SEARCHER(name) DEFINE_METRICS_NAME_(ServiceMetricsCollector, meta_searcher, name)
#define REGISTER_GAUGE_METRICS_FOR_META_SEARCHER(name)                                                                 \
    REGISTER_METRICS_W_TAGS_GAUGE_(metrics_registry_, meta_searcher, name, metrics_tags_)

DEFINE_METRICS_NAME_FOR_META_SEARCHER(indexer_get_time_us);
DEFINE_METRICS_NAME_FOR_META_SEARCHER(candidate_check_time_us);
DEFINE_METRICS_NAME_FOR_META_SEARCHER(select_merge_time_us);
DEFINE_METRICS_NAME_FOR_META_SEARCHER(host_projection_time_us);
DEFINE_METRICS_NAME_FOR_META_SEARCHER(host_prefix_reduce_time_us);
DEFINE_METRICS_NAME_FOR_META_SEARCHER(indexer_read_modify_write_block_time_us);
DEFINE_METRICS_NAME_FOR_META_SEARCHER(indexer_read_modify_write_location_time_us);
DEFINE_METRICS_NAME_FOR_META_SEARCHER(index_serialize_time_us);
DEFINE_METRICS_NAME_FOR_META_SEARCHER(index_deserialize_time_us);
DEFINE_METRICS_NAME_FOR_META_SEARCHER(indexer_query_times);

// meta indexer metrics
#define DEFINE_METRICS_NAME_FOR_META_INDEXER(name) DEFINE_METRICS_NAME_(ServiceMetricsCollector, meta_indexer, name)
#define REGISTER_GAUGE_METRICS_FOR_META_INDEXER(name)                                                                  \
    REGISTER_METRICS_W_TAGS_GAUGE_(metrics_registry_, meta_indexer, name, metrics_tags_)

DEFINE_METRICS_NAME_FOR_META_INDEXER(query_key_count);
DEFINE_METRICS_NAME_FOR_META_INDEXER(query_batch_num);
DEFINE_METRICS_NAME_FOR_META_INDEXER(put_io_time_us);
DEFINE_METRICS_NAME_FOR_META_INDEXER(upsert_io_time_us);
DEFINE_METRICS_NAME_FOR_META_INDEXER(lock_wait_time_us);
DEFINE_METRICS_NAME_FOR_META_INDEXER(lock_hold_time_us);
DEFINE_METRICS_NAME_FOR_META_INDEXER(delete_io_time_us);
DEFINE_METRICS_NAME_FOR_META_INDEXER(get_io_time_us);
DEFINE_METRICS_NAME_FOR_META_INDEXER(rand_io_time_us);
DEFINE_METRICS_NAME_FOR_META_INDEXER(rmw_get_io_time_us);
DEFINE_METRICS_NAME_FOR_META_INDEXER(read_modify_write_put_key_count);
DEFINE_METRICS_NAME_FOR_META_INDEXER(read_modify_write_update_key_count);
DEFINE_METRICS_NAME_FOR_META_INDEXER(read_modify_write_skip_key_count);
DEFINE_METRICS_NAME_FOR_META_INDEXER(read_modify_write_delete_key_count);
DEFINE_METRICS_NAME_FOR_META_INDEXER(async_enqueue_timeout_key_count);
DEFINE_METRICS_NAME_FOR_META_INDEXER(async_enqueue_time_us);
DEFINE_METRICS_NAME_FOR_META_INDEXER(cache_backend_put_time_us);
DEFINE_METRICS_NAME_FOR_META_INDEXER(cache_backend_upsert_time_us);
DEFINE_METRICS_NAME_FOR_META_INDEXER(cache_backend_delete_time_us);

ServiceMetricsCollector::ServiceMetricsCollector(std::shared_ptr<MetricsRegistry> metrics_registry) noexcept
    : MetricsCollector(std::move(metrics_registry)) {}

ServiceMetricsCollector::ServiceMetricsCollector(std::shared_ptr<MetricsRegistry> metrics_registry,
                                                 MetricsTags metrics_tags) noexcept
    : MetricsCollector(std::move(metrics_registry), std::move(metrics_tags)) {}

std::shared_ptr<ServiceMetricsCollector> ServiceMetricsCollector::MakeRequestCollector() const {
    auto collector = std::make_shared<ServiceMetricsCollector>(*this);
    collector->registry_query_key_count_metrics_ = registry_query_key_count_metrics_.GetRaw()
                                                       ? registry_query_key_count_metrics_
                                                       : METRICS_(meta_indexer, query_key_count);
    // Keep the registry handles shared while this request owns its key-count sample.
    collector->METRICS_(meta_indexer, query_key_count) =
        Gauge(std::make_shared<MetricsValue>(std::in_place_type<GaugeValue>, 0.0));
    return collector;
}

void ServiceMetricsCollector::PublishQueryKeyCountSample() {
    if (registry_query_key_count_metrics_.GetRaw()) {
        registry_query_key_count_metrics_ = METRICS_(meta_indexer, query_key_count).Get();
    }
}

bool ServiceMetricsCollector::Init() {
    if (metrics_registry_ == nullptr) {
        return false;
    }

    // service metrics
    REGISTER_COUNTER_METRICS_FOR_SERVICE(query_counter);
    REGISTER_GAUGE_METRICS_FOR_SERVICE(query_rt_us);
    REGISTER_GAUGE_METRICS_FOR_SERVICE(error_code);
    REGISTER_COUNTER_METRICS_FOR_SERVICE(error_counter);
    REGISTER_GAUGE_METRICS_FOR_SERVICE(request_queue_size);

    // manager metrics
    REGISTER_GAUGE_METRICS_FOR_MANAGER(request_key_count);
    REGISTER_GAUGE_METRICS_FOR_MANAGER(prefix_match_len);
    REGISTER_COUNTER_METRICS_FOR_MANAGER(get_cache_location_query_block_counter);
    REGISTER_COUNTER_METRICS_FOR_MANAGER(get_cache_location_hit_block_counter);
    REGISTER_GAUGE_METRICS_FOR_MANAGER(prefix_match_time_us);
    REGISTER_GAUGE_METRICS_FOR_MANAGER(batch_get_time_us);
    REGISTER_GAUGE_METRICS_FOR_MANAGER(lock_write_location_retry_times);
    REGISTER_GAUGE_METRICS_FOR_MANAGER(write_cache_io_cost_us);
    REGISTER_GAUGE_METRICS_FOR_MANAGER(filter_write_cache_time_us);
    REGISTER_GAUGE_METRICS_FOR_MANAGER(gen_write_location_us);
    REGISTER_GAUGE_METRICS_FOR_MANAGER(put_write_location_manager_us);
    REGISTER_GAUGE_METRICS_FOR_MANAGER(batch_get_location_time_us);
    REGISTER_GAUGE_METRICS_FOR_MANAGER(batch_add_location_time_us);
    REGISTER_GAUGE_METRICS_FOR_MANAGER(batch_update_location_time_us);

    // meta searcher metrics
    REGISTER_GAUGE_METRICS_FOR_META_SEARCHER(indexer_get_time_us);
    REGISTER_GAUGE_METRICS_FOR_META_SEARCHER(candidate_check_time_us);
    REGISTER_GAUGE_METRICS_FOR_META_SEARCHER(select_merge_time_us);
    REGISTER_GAUGE_METRICS_FOR_META_SEARCHER(host_projection_time_us);
    REGISTER_GAUGE_METRICS_FOR_META_SEARCHER(host_prefix_reduce_time_us);
    REGISTER_GAUGE_METRICS_FOR_META_SEARCHER(indexer_read_modify_write_block_time_us);
    REGISTER_GAUGE_METRICS_FOR_META_SEARCHER(indexer_read_modify_write_location_time_us);
    REGISTER_GAUGE_METRICS_FOR_META_SEARCHER(index_serialize_time_us);
    REGISTER_GAUGE_METRICS_FOR_META_SEARCHER(index_deserialize_time_us);
    REGISTER_GAUGE_METRICS_FOR_META_SEARCHER(indexer_query_times);

    // meta indexer metrics
    REGISTER_GAUGE_METRICS_FOR_META_INDEXER(query_key_count);
    REGISTER_GAUGE_METRICS_FOR_META_INDEXER(query_batch_num);
    REGISTER_GAUGE_METRICS_FOR_META_INDEXER(put_io_time_us);
    REGISTER_GAUGE_METRICS_FOR_META_INDEXER(upsert_io_time_us);
    REGISTER_GAUGE_METRICS_FOR_META_INDEXER(lock_wait_time_us);
    REGISTER_GAUGE_METRICS_FOR_META_INDEXER(lock_hold_time_us);
    REGISTER_GAUGE_METRICS_FOR_META_INDEXER(delete_io_time_us);
    REGISTER_GAUGE_METRICS_FOR_META_INDEXER(get_io_time_us);
    REGISTER_GAUGE_METRICS_FOR_META_INDEXER(rand_io_time_us);
    REGISTER_GAUGE_METRICS_FOR_META_INDEXER(rmw_get_io_time_us);
    REGISTER_GAUGE_METRICS_FOR_META_INDEXER(read_modify_write_put_key_count);
    REGISTER_GAUGE_METRICS_FOR_META_INDEXER(read_modify_write_update_key_count);
    REGISTER_GAUGE_METRICS_FOR_META_INDEXER(read_modify_write_skip_key_count);
    REGISTER_GAUGE_METRICS_FOR_META_INDEXER(read_modify_write_delete_key_count);
    REGISTER_GAUGE_METRICS_FOR_META_INDEXER(async_enqueue_timeout_key_count);
    REGISTER_GAUGE_METRICS_FOR_META_INDEXER(async_enqueue_time_us);
    REGISTER_GAUGE_METRICS_FOR_META_INDEXER(cache_backend_put_time_us);
    REGISTER_GAUGE_METRICS_FOR_META_INDEXER(cache_backend_upsert_time_us);
    REGISTER_GAUGE_METRICS_FOR_META_INDEXER(cache_backend_delete_time_us);

    return true;
}

/* ---------------- EventReportMetricsCollector -------------------- */

#define DEFINE_METRICS_NAME_FOR_EVENT_REPORT_SERVICE(name)                                                             \
    DEFINE_METRICS_NAME_(EventReportMetricsCollector, service, name)
#define REGISTER_COUNTER_METRICS_FOR_EVENT_REPORT_SERVICE(name)                                                        \
    REGISTER_METRICS_W_TAGS_COUNTER_(metrics_registry_, service, name, metrics_tags_)
#define REGISTER_GAUGE_METRICS_FOR_EVENT_REPORT_SERVICE(name)                                                          \
    REGISTER_METRICS_W_TAGS_GAUGE_(metrics_registry_, service, name, metrics_tags_)
#define DEFINE_METRICS_NAME_FOR_EVENT_REPORT_MANAGER(name)                                                             \
    DEFINE_METRICS_NAME_(EventReportMetricsCollector, manager, name)
#define REGISTER_GAUGE_METRICS_FOR_EVENT_REPORT_MANAGER(name)                                                          \
    REGISTER_METRICS_W_TAGS_GAUGE_(metrics_registry_, manager, name, metrics_tags_)

DEFINE_METRICS_NAME_FOR_EVENT_REPORT_SERVICE(query_counter);
DEFINE_METRICS_NAME_FOR_EVENT_REPORT_SERVICE(query_rt_us);
DEFINE_METRICS_NAME_FOR_EVENT_REPORT_SERVICE(error_code);
DEFINE_METRICS_NAME_FOR_EVENT_REPORT_SERVICE(error_counter);
DEFINE_METRICS_NAME_FOR_EVENT_REPORT_MANAGER(request_key_count);

EventReportMetricsCollector::EventReportMetricsCollector(std::shared_ptr<MetricsRegistry> metrics_registry,
                                                         MetricsTags metrics_tags) noexcept
    : MetricsCollector(std::move(metrics_registry), std::move(metrics_tags)) {}

EventReportMetricsCollector::EventReportMetricsCollector(const EventReportMetricsCollector &shared_collector) noexcept
    : MetricsCollector(shared_collector.metrics_registry_, shared_collector.metrics_tags_) {
    service_query_counter_metrics_ = shared_collector.service_query_counter_metrics_;
    service_query_rt_us_metrics_ = shared_collector.service_query_rt_us_metrics_;
    service_error_code_metrics_ = shared_collector.service_error_code_metrics_;
    service_error_counter_metrics_ = shared_collector.service_error_counter_metrics_;
    manager_request_key_count_metrics_ = shared_collector.manager_request_key_count_metrics_;
    location_lifetime_metrics_tags_ = shared_collector.location_lifetime_metrics_tags_;
    location_lifetime_min_us_metrics_ = shared_collector.location_lifetime_min_us_metrics_;
    location_lifetime_max_us_metrics_ = shared_collector.location_lifetime_max_us_metrics_;
    location_lifetime_avg_us_metrics_ = shared_collector.location_lifetime_avg_us_metrics_;
}

bool EventReportMetricsCollector::Init() {
    if (metrics_registry_ == nullptr) {
        return false;
    }
    REGISTER_COUNTER_METRICS_FOR_EVENT_REPORT_SERVICE(query_counter);
    REGISTER_GAUGE_METRICS_FOR_EVENT_REPORT_SERVICE(query_rt_us);
    REGISTER_GAUGE_METRICS_FOR_EVENT_REPORT_SERVICE(error_code);
    REGISTER_COUNTER_METRICS_FOR_EVENT_REPORT_SERVICE(error_counter);
    REGISTER_GAUGE_METRICS_FOR_EVENT_REPORT_MANAGER(request_key_count);
    const auto event_type = metrics_tags_.find("event_type");
    const auto instance_group = metrics_tags_.find("instance_group");
    const auto instance_id = metrics_tags_.find("instance_id");
    if (event_type != metrics_tags_.end() && event_type->second == "block_delete" &&
        instance_group != metrics_tags_.end() && !instance_group->second.empty() &&
        instance_id != metrics_tags_.end() && !instance_id->second.empty()) {
        location_lifetime_metrics_tags_ = {{"instance_group", instance_group->second},
                                           {"instance_id", instance_id->second}};
        location_lifetime_min_us_metrics_ = metrics_registry_->GetGauge(
            SCOPED_METRICS_NAME_(
                CacheManagerInstanceMetricsCollector, cache_manager_instance, event_report_location_lifetime_min_us),
            location_lifetime_metrics_tags_);
        location_lifetime_max_us_metrics_ = metrics_registry_->GetGauge(
            SCOPED_METRICS_NAME_(
                CacheManagerInstanceMetricsCollector, cache_manager_instance, event_report_location_lifetime_max_us),
            location_lifetime_metrics_tags_);
        location_lifetime_avg_us_metrics_ = metrics_registry_->GetGauge(
            SCOPED_METRICS_NAME_(
                CacheManagerInstanceMetricsCollector, cache_manager_instance, event_report_location_lifetime_avg_us),
            location_lifetime_metrics_tags_);
    }
    return true;
}

void EventReportMetricsCollector::UpdateLocationLifetimeMetrics() {
    if (location_lifetime_sample_) {
        location_lifetime_min_us_metrics_ = static_cast<double>(location_lifetime_sample_->min_us);
        location_lifetime_max_us_metrics_ = static_cast<double>(location_lifetime_sample_->max_us);
        location_lifetime_avg_us_metrics_ = static_cast<double>(location_lifetime_sample_->avg_us);
    }
}

/* ------------------ DataStorageMetricsCollector ------------------- */

#define DEFINE_METRICS_NAME_FOR_DATA_STORAGE(name) DEFINE_METRICS_NAME_(DataStorageMetricsCollector, data_storage, name)
#define REGISTER_COUNTER_METRICS_FOR_DATA_STORAGE(name)                                                                \
    REGISTER_METRICS_W_TAGS_COUNTER_(metrics_registry_, data_storage, name, metrics_tags_)
#define REGISTER_GAUGE_METRICS_FOR_DATA_STORAGE(name)                                                                  \
    REGISTER_METRICS_W_TAGS_GAUGE_(metrics_registry_, data_storage, name, metrics_tags_)

DEFINE_METRICS_NAME_FOR_DATA_STORAGE(create_counter);
DEFINE_METRICS_NAME_FOR_DATA_STORAGE(create_keys_qps);
DEFINE_METRICS_NAME_FOR_DATA_STORAGE(create_keys_counter);
DEFINE_METRICS_NAME_FOR_DATA_STORAGE(create_time_us);
DEFINE_METRICS_NAME_FOR_DATA_STORAGE(copy_keys_qps);
DEFINE_METRICS_NAME_FOR_DATA_STORAGE(copy_time_us);
DEFINE_METRICS_NAME_FOR_DATA_STORAGE(write_bytes_dispatched_total);

DataStorageMetricsCollector::DataStorageMetricsCollector(std::shared_ptr<MetricsRegistry> metrics_registry) noexcept
    : MetricsCollector(std::move(metrics_registry)) {}

DataStorageMetricsCollector::DataStorageMetricsCollector(std::shared_ptr<MetricsRegistry> metrics_registry,
                                                         MetricsTags metrics_tags) noexcept
    : MetricsCollector(std::move(metrics_registry), std::move(metrics_tags)) {}

bool DataStorageMetricsCollector::Init() {
    if (metrics_registry_ == nullptr) {
        return false;
    }

    REGISTER_COUNTER_METRICS_FOR_DATA_STORAGE(create_counter);
    REGISTER_GAUGE_METRICS_FOR_DATA_STORAGE(create_keys_qps);
    REGISTER_COUNTER_METRICS_FOR_DATA_STORAGE(create_keys_counter);
    REGISTER_GAUGE_METRICS_FOR_DATA_STORAGE(create_time_us);
    REGISTER_GAUGE_METRICS_FOR_DATA_STORAGE(copy_keys_qps);
    REGISTER_GAUGE_METRICS_FOR_DATA_STORAGE(copy_time_us);
    REGISTER_COUNTER_METRICS_FOR_DATA_STORAGE(write_bytes_dispatched_total);

    return true;
}

/* --------------- DataStorageIntervalMetricsCollector ---------------- */

#define DEFINE_METRICS_NAME_FOR_DATA_STORAGE_INTERVAL(name)                                                            \
    DEFINE_METRICS_NAME_(DataStorageIntervalMetricsCollector, data_storage, name)

DEFINE_METRICS_NAME_FOR_DATA_STORAGE_INTERVAL(healthy_status);
DEFINE_METRICS_NAME_FOR_DATA_STORAGE_INTERVAL(writable_status);
DEFINE_METRICS_NAME_FOR_DATA_STORAGE_INTERVAL(storage_usage_ratio);
DEFINE_METRICS_NAME_FOR_DATA_STORAGE_INTERVAL(total_capacity_bytes);

DataStorageIntervalMetricsCollector::DataStorageIntervalMetricsCollector(
    std::shared_ptr<MetricsRegistry> metrics_registry) noexcept
    : MetricsCollector(std::move(metrics_registry)) {}

DataStorageIntervalMetricsCollector::DataStorageIntervalMetricsCollector(
    std::shared_ptr<MetricsRegistry> metrics_registry, MetricsTags metrics_tags) noexcept
    : MetricsCollector(std::move(metrics_registry), std::move(metrics_tags)) {}

bool DataStorageIntervalMetricsCollector::Init() { return Init(true); }

bool DataStorageIntervalMetricsCollector::Init(bool report_storage_usage) {
    if (metrics_registry_ == nullptr) {
        return false;
    }

    REGISTER_GAUGE_METRICS_FOR_DATA_STORAGE(healthy_status);
    REGISTER_GAUGE_METRICS_FOR_DATA_STORAGE(writable_status);
    if (report_storage_usage) {
        REGISTER_GAUGE_METRICS_FOR_DATA_STORAGE(storage_usage_ratio);
        REGISTER_GAUGE_METRICS_FOR_DATA_STORAGE(total_capacity_bytes);
    }

    return true;
}

/* ------------ MetaIndexerAccumulativeMetricsCollector ------------- */

#define DEFINE_METRICS_NAME_FOR_META_INDEXER_ACC(name)                                                                 \
    DEFINE_METRICS_NAME_(MetaIndexerAccumulativeMetricsCollector, meta_indexer, name)
#define REGISTER_GAUGE_METRICS_FOR_META_INDEXER_ACC(name)                                                              \
    REGISTER_METRICS_W_TAGS_GAUGE_(metrics_registry_, meta_indexer, name, metrics_tags_)

DEFINE_METRICS_NAME_FOR_META_INDEXER_ACC(total_key_count);
DEFINE_METRICS_NAME_FOR_META_INDEXER_ACC(total_location_count);
DEFINE_METRICS_NAME_FOR_META_INDEXER_ACC(total_cache_usage);

MetaIndexerAccumulativeMetricsCollector::MetaIndexerAccumulativeMetricsCollector(
    std::shared_ptr<MetricsRegistry> metrics_registry) noexcept
    : MetricsCollector(std::move(metrics_registry)) {}

MetaIndexerAccumulativeMetricsCollector::MetaIndexerAccumulativeMetricsCollector(
    std::shared_ptr<MetricsRegistry> metrics_registry, MetricsTags metrics_tags) noexcept
    : MetricsCollector(std::move(metrics_registry), std::move(metrics_tags)) {}

bool MetaIndexerAccumulativeMetricsCollector::Init() {
    if (metrics_registry_ == nullptr) {
        return false;
    }

    REGISTER_GAUGE_METRICS_FOR_META_INDEXER_ACC(total_key_count);
    REGISTER_GAUGE_METRICS_FOR_META_INDEXER_ACC(total_location_count);
    REGISTER_GAUGE_METRICS_FOR_META_INDEXER_ACC(total_cache_usage);

    return true;
}

/* ------------------ CacheManagerMetricsCollector ------------------- */

#define DEFINE_METRICS_NAME_FOR_CACHE_MANAGER(class, group, name) DEFINE_METRICS_NAME_(class, group, name)
#define REGISTER_GAUGE_METRICS_FOR_CACHE_MANAGER(group, name)                                                          \
    REGISTER_METRICS_W_TAGS_GAUGE_(metrics_registry_, group, name, metrics_tags_)

DEFINE_METRICS_NAME_FOR_CACHE_MANAGER(CacheManagerMetricsCollector, cache_manager, write_location_expire_size);

CacheManagerMetricsCollector::CacheManagerMetricsCollector(std::shared_ptr<MetricsRegistry> metrics_registry) noexcept
    : MetricsCollector(std::move(metrics_registry)) {}

CacheManagerMetricsCollector::CacheManagerMetricsCollector(std::shared_ptr<MetricsRegistry> metrics_registry,
                                                           MetricsTags metrics_tags) noexcept
    : MetricsCollector(std::move(metrics_registry), std::move(metrics_tags)) {}

bool CacheManagerMetricsCollector::Init() {
    if (metrics_registry_ == nullptr) {
        return false;
    }

    REGISTER_GAUGE_METRICS_FOR_CACHE_MANAGER(cache_manager, write_location_expire_size);

    return true;
}

DEFINE_METRICS_NAME_FOR_CACHE_MANAGER(CacheManagerGroupMetricsCollector, cache_manager_group, usage_ratio);

CacheManagerGroupMetricsCollector::CacheManagerGroupMetricsCollector(
    std::shared_ptr<MetricsRegistry> metrics_registry) noexcept
    : MetricsCollector(std::move(metrics_registry)) {}

CacheManagerGroupMetricsCollector::CacheManagerGroupMetricsCollector(std::shared_ptr<MetricsRegistry> metrics_registry,
                                                                     MetricsTags metrics_tags) noexcept
    : MetricsCollector(std::move(metrics_registry), std::move(metrics_tags)) {}

bool CacheManagerGroupMetricsCollector::Init() {
    if (metrics_registry_ == nullptr) {
        return false;
    }

    REGISTER_GAUGE_METRICS_FOR_CACHE_MANAGER(cache_manager_group, usage_ratio);

    return true;
}

DEFINE_METRICS_NAME_FOR_CACHE_MANAGER(CacheManagerInstanceMetricsCollector, cache_manager_instance, key_count);
DEFINE_METRICS_NAME_FOR_CACHE_MANAGER(CacheManagerInstanceMetricsCollector,
                                      cache_manager_instance,
                                      location_count);
DEFINE_METRICS_NAME_FOR_CACHE_MANAGER(CacheManagerInstanceMetricsCollector, cache_manager_instance, byte_size);
DEFINE_METRICS_NAME_FOR_CACHE_MANAGER(CacheManagerInstanceMetricsCollector, cache_manager_instance, meta_cache_usage);
DEFINE_METRICS_NAME_FOR_CACHE_MANAGER(CacheManagerInstanceMetricsCollector,
                                      cache_manager_instance,
                                      async_queue_max_size);
DEFINE_METRICS_NAME_FOR_CACHE_MANAGER(CacheManagerInstanceMetricsCollector,
                                      cache_manager_instance,
                                      async_queue_avg_size);
DEFINE_METRICS_NAME_FOR_CACHE_MANAGER(CacheManagerInstanceMetricsCollector,
                                      cache_manager_instance,
                                      async_flush_key_count);
DEFINE_METRICS_NAME_FOR_CACHE_MANAGER(CacheManagerInstanceMetricsCollector,
                                      cache_manager_instance,
                                      async_flush_batch_count);
DEFINE_METRICS_NAME_FOR_CACHE_MANAGER(CacheManagerInstanceMetricsCollector,
                                      cache_manager_instance,
                                      async_flush_batch_bytes);
DEFINE_METRICS_NAME_FOR_CACHE_MANAGER(CacheManagerInstanceMetricsCollector,
                                      cache_manager_instance,
                                      async_db_write_time_us);
DEFINE_METRICS_NAME_FOR_CACHE_MANAGER(CacheManagerInstanceMetricsCollector,
                                      cache_manager_instance,
                                      async_batch_flush_time_us);
DEFINE_METRICS_NAME_FOR_CACHE_MANAGER(CacheManagerInstanceMetricsCollector,
                                      cache_manager_instance,
                                      async_pipeline_error_count);
DEFINE_METRICS_NAME_FOR_CACHE_MANAGER(CacheManagerInstanceMetricsCollector,
                                      cache_manager_instance,
                                      async_dropped_key_count);
DEFINE_METRICS_NAME_FOR_CACHE_MANAGER(CacheManagerInstanceMetricsCollector,
                                      cache_manager_instance,
                                      async_dropped_metadata_count);
DEFINE_METRICS_NAME_FOR_CACHE_MANAGER(CacheManagerInstanceMetricsCollector, cache_manager_instance, max_lru_age_us);
DEFINE_METRICS_NAME_FOR_CACHE_MANAGER(CacheManagerInstanceMetricsCollector,
                                      cache_manager_instance,
                                      event_report_location_lifetime_min_us);
DEFINE_METRICS_NAME_FOR_CACHE_MANAGER(CacheManagerInstanceMetricsCollector,
                                      cache_manager_instance,
                                      event_report_location_lifetime_max_us);
DEFINE_METRICS_NAME_FOR_CACHE_MANAGER(CacheManagerInstanceMetricsCollector,
                                      cache_manager_instance,
                                      event_report_location_lifetime_avg_us);

CacheManagerInstanceMetricsCollector::CacheManagerInstanceMetricsCollector(
    std::shared_ptr<MetricsRegistry> metrics_registry) noexcept
    : MetricsCollector(std::move(metrics_registry)) {}

CacheManagerInstanceMetricsCollector::CacheManagerInstanceMetricsCollector(
    std::shared_ptr<MetricsRegistry> metrics_registry, MetricsTags metrics_tags) noexcept
    : MetricsCollector(std::move(metrics_registry), std::move(metrics_tags)) {}

bool CacheManagerInstanceMetricsCollector::Init() {
    if (metrics_registry_ == nullptr) {
        return false;
    }

    REGISTER_GAUGE_METRICS_FOR_CACHE_MANAGER(cache_manager_instance, key_count);
    REGISTER_GAUGE_METRICS_FOR_CACHE_MANAGER(cache_manager_instance, location_count);
    REGISTER_GAUGE_METRICS_FOR_CACHE_MANAGER(cache_manager_instance, byte_size);
    REGISTER_GAUGE_METRICS_FOR_CACHE_MANAGER(cache_manager_instance, meta_cache_usage);
    REGISTER_GAUGE_METRICS_FOR_CACHE_MANAGER(cache_manager_instance, max_lru_age_us);
    REGISTER_GAUGE_METRICS_FOR_CACHE_MANAGER(cache_manager_instance, async_queue_max_size);
    REGISTER_GAUGE_METRICS_FOR_CACHE_MANAGER(cache_manager_instance, async_queue_avg_size);
    REGISTER_GAUGE_METRICS_FOR_CACHE_MANAGER(cache_manager_instance, async_flush_key_count);
    REGISTER_GAUGE_METRICS_FOR_CACHE_MANAGER(cache_manager_instance, async_flush_batch_count);
    REGISTER_GAUGE_METRICS_FOR_CACHE_MANAGER(cache_manager_instance, async_flush_batch_bytes);
    REGISTER_GAUGE_METRICS_FOR_CACHE_MANAGER(cache_manager_instance, async_db_write_time_us);
    REGISTER_GAUGE_METRICS_FOR_CACHE_MANAGER(cache_manager_instance, async_batch_flush_time_us);
    REGISTER_GAUGE_METRICS_FOR_CACHE_MANAGER(cache_manager_instance, async_pipeline_error_count);
    REGISTER_GAUGE_METRICS_FOR_CACHE_MANAGER(cache_manager_instance, async_dropped_key_count);
    REGISTER_GAUGE_METRICS_FOR_CACHE_MANAGER(cache_manager_instance, async_dropped_metadata_count);
    REGISTER_GAUGE_METRICS_FOR_CACHE_MANAGER(cache_manager_instance, event_report_location_lifetime_min_us);
    REGISTER_GAUGE_METRICS_FOR_CACHE_MANAGER(cache_manager_instance, event_report_location_lifetime_max_us);
    REGISTER_GAUGE_METRICS_FOR_CACHE_MANAGER(cache_manager_instance, event_report_location_lifetime_avg_us);

    return true;
}

} // namespace kv_cache_manager
