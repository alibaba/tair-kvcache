#include <atomic>
#include <memory>
#include <thread>
#include <unistd.h>
#include <vector>

#include "src/master/common/unittest.h"
#include "src/master/metrics/metrics_collector.h"
#include "src/master/metrics/metrics_registry.h"

using namespace kv_cache_manager;

class MetricsCollectorTest : public TESTBASE {
protected:
    void SetUp() override { metrics_registry_ = std::make_shared<MetricsRegistry>(); }

    void TearDown() override {}

    std::shared_ptr<MetricsRegistry> metrics_registry_;
    std::shared_ptr<MetricsCollector> metrics_collector_;
};

#define GET(ptr, group, name) (ptr)->get_##group##_##name##_metrics()

TEST_F(MetricsCollectorTest, EventReportMetricsTest) {
    MetricsTags tags = {{"event_type", "block_snapshot"}};
    auto collector = std::make_shared<EventReportMetricsCollector>(metrics_registry_, tags);
    ASSERT_TRUE(collector->Init());
    EXPECT_EQ(tags, collector->GetMetricsTags());
    EXPECT_EQ(5, metrics_registry_->GetSize());

    EXPECT_EQ(0, GET(collector, service, query_counter));
    EXPECT_DOUBLE_EQ(0., GET(collector, service, query_rt_us));
    EXPECT_DOUBLE_EQ(0., GET(collector, service, error_code));
    EXPECT_EQ(0, GET(collector, service, error_counter));
    EXPECT_DOUBLE_EQ(0., GET(collector, manager, request_key_count));

    SET_METRICS_(collector, service, query_rt_us, 123.);
    SET_METRICS_(collector, service, error_code, 10.);
    EXPECT_DOUBLE_EQ(123., GET(collector, service, query_rt_us));
    EXPECT_DOUBLE_EQ(10., GET(collector, service, error_code));
}

TEST_F(MetricsCollectorTest, EventReportLifetimeRequiresDeleteEventAndInstanceTags) {
    for (const MetricsTags &tags :
         {MetricsTags{{"event_type", "block_delete"}},
          MetricsTags{{"instance_group", "group_a"}, {"instance_id", "instance_a"}, {"event_type", "block_add"}}}) {
        EventReportMetricsCollector collector(metrics_registry_, tags);
        ASSERT_TRUE(collector.Init());
        collector.SetLocationLifetimeSample({10, 30, 20});
        EXPECT_FALSE(collector.GetLocationLifetimeSample());
        EXPECT_TRUE(collector.GetLocationLifetimeMetricsTags().empty());
        EXPECT_NO_THROW(collector.UpdateLocationLifetimeMetrics());
    }
    EXPECT_EQ(nullptr,
              metrics_registry_->GetMetricsData("cache_manager_instance.event_report_location_lifetime_avg_us"));
}

// Test MetaIndexer metrics functionality
TEST_F(MetricsCollectorTest, MetaIndexerMetricsTest) {
    metrics_collector_ = std::make_shared<ServiceMetricsCollector>(metrics_registry_);
    metrics_collector_->Init();

    auto p = std::dynamic_pointer_cast<ServiceMetricsCollector>(metrics_collector_);
    ASSERT_NE(nullptr, p);

    // Test initial state
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, query_key_count), 0.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, query_batch_num), 0.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, put_io_time_us), 0.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, upsert_io_time_us), 0.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, lock_wait_time_us), 0.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, lock_hold_time_us), 0.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, delete_io_time_us), 0.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, get_io_time_us), 0.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, rmw_get_io_time_us), 0.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, read_modify_write_put_key_count), 0.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, read_modify_write_update_key_count), 0.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, read_modify_write_skip_key_count), 0.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, read_modify_write_delete_key_count), 0.);

    // Test value setting
    SET_METRICS_(p, meta_indexer, query_key_count, 100.);
    SET_METRICS_(p, meta_indexer, query_batch_num, 10.);
    SET_METRICS_(p, meta_indexer, put_io_time_us, 1000.);
    SET_METRICS_(p, meta_indexer, upsert_io_time_us, 1000.);
    SET_METRICS_(p, meta_indexer, lock_wait_time_us, 200.);
    SET_METRICS_(p, meta_indexer, lock_hold_time_us, 300.);
    SET_METRICS_(p, meta_indexer, delete_io_time_us, 500.);
    SET_METRICS_(p, meta_indexer, get_io_time_us, 100.);
    SET_METRICS_(p, meta_indexer, rmw_get_io_time_us, 1000.);
    SET_METRICS_(p, meta_indexer, read_modify_write_put_key_count, 100.);
    SET_METRICS_(p, meta_indexer, read_modify_write_update_key_count, 200.);
    SET_METRICS_(p, meta_indexer, read_modify_write_skip_key_count, 10.);
    SET_METRICS_(p, meta_indexer, read_modify_write_delete_key_count, 10.);

    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, query_key_count), 100.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, query_batch_num), 10.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, put_io_time_us), 1000.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, upsert_io_time_us), 1000.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, lock_wait_time_us), 200.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, lock_hold_time_us), 300.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, delete_io_time_us), 500.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, get_io_time_us), 100.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, rmw_get_io_time_us), 1000.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, read_modify_write_put_key_count), 100.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, read_modify_write_update_key_count), 200.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, read_modify_write_skip_key_count), 10.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, read_modify_write_delete_key_count), 10.);

    // async enqueue per-query metrics
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, async_enqueue_timeout_key_count), 0.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, async_enqueue_time_us), 0.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, cache_backend_put_time_us), 0.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, cache_backend_upsert_time_us), 0.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, cache_backend_delete_time_us), 0.);
    SET_METRICS_(p, meta_indexer, async_enqueue_timeout_key_count, 5.);
    SET_METRICS_(p, meta_indexer, async_enqueue_time_us, 800.);
    SET_METRICS_(p, meta_indexer, cache_backend_put_time_us, 400.);
    SET_METRICS_(p, meta_indexer, cache_backend_upsert_time_us, 500.);
    SET_METRICS_(p, meta_indexer, cache_backend_delete_time_us, 300.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, async_enqueue_timeout_key_count), 5.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, async_enqueue_time_us), 800.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, cache_backend_put_time_us), 400.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, cache_backend_upsert_time_us), 500.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, cache_backend_delete_time_us), 300.);
}

// Test MetaSearcher metrics functionality
TEST_F(MetricsCollectorTest, MetaSearcherMetricsTest) {
    metrics_collector_ = std::make_shared<ServiceMetricsCollector>(metrics_registry_);
    metrics_collector_->Init();

    auto p = std::dynamic_pointer_cast<ServiceMetricsCollector>(metrics_collector_);
    ASSERT_NE(nullptr, p);

    EXPECT_DOUBLE_EQ(GET(p, meta_searcher, indexer_get_time_us), 0.);
    EXPECT_DOUBLE_EQ(GET(p, meta_searcher, host_projection_time_us), 0.);
    EXPECT_DOUBLE_EQ(GET(p, meta_searcher, host_prefix_reduce_time_us), 0.);
    EXPECT_DOUBLE_EQ(GET(p, meta_searcher, indexer_read_modify_write_block_time_us), 0.);
    EXPECT_DOUBLE_EQ(GET(p, meta_searcher, indexer_read_modify_write_location_time_us), 0.);
    EXPECT_DOUBLE_EQ(GET(p, meta_searcher, index_serialize_time_us), 0.);
    EXPECT_DOUBLE_EQ(GET(p, meta_searcher, index_deserialize_time_us), 0.);
    EXPECT_DOUBLE_EQ(GET(p, meta_searcher, indexer_query_times), 0.);

    SET_METRICS_(p, meta_searcher, index_serialize_time_us, 101.);
    SET_METRICS_(p, meta_searcher, index_deserialize_time_us, 102.);
    SET_METRICS_(p, meta_searcher, indexer_query_times, 103.);
    EXPECT_DOUBLE_EQ(GET(p, meta_searcher, index_serialize_time_us), 101.);
    EXPECT_DOUBLE_EQ(GET(p, meta_searcher, index_deserialize_time_us), 102.);
    EXPECT_DOUBLE_EQ(GET(p, meta_searcher, indexer_query_times), 103.);

    // Test time measurement for indexer get
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(p, MetaSearcherIndexerGet);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(p, MetaSearcherHostProjection);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(p, MetaSearcherHostPrefixReduce);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(p, MetaSearcherIndexerReadModifyWriteBlock);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(p, MetaSearcherIndexerReadModifyWriteLocation);
    usleep(1000); // 1ms
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(p, MetaSearcherIndexerGet);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(p, MetaSearcherHostProjection);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(p, MetaSearcherHostPrefixReduce);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(p, MetaSearcherIndexerReadModifyWriteBlock);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(p, MetaSearcherIndexerReadModifyWriteLocation);
    EXPECT_GE(GET(p, meta_searcher, indexer_get_time_us), 1000.0);
    EXPECT_GE(GET(p, meta_searcher, host_projection_time_us), 1000.0);
    EXPECT_GE(GET(p, meta_searcher, host_prefix_reduce_time_us), 1000.0);
    EXPECT_GE(GET(p, meta_searcher, indexer_read_modify_write_block_time_us), 1000.0);
    EXPECT_GE(GET(p, meta_searcher, indexer_read_modify_write_location_time_us), 1000.0);
}

// Test Manager metrics functionality
TEST_F(MetricsCollectorTest, ManagerMetricsTest) {
    metrics_collector_ = std::make_shared<ServiceMetricsCollector>(metrics_registry_);
    metrics_collector_->Init();

    auto p = std::dynamic_pointer_cast<ServiceMetricsCollector>(metrics_collector_);
    ASSERT_NE(nullptr, p);

    EXPECT_DOUBLE_EQ(GET(p, manager, request_key_count), 0.);
    EXPECT_DOUBLE_EQ(GET(p, manager, prefix_match_len), 0.);
    EXPECT_EQ(GET(p, manager, get_cache_location_query_block_counter), 0u);
    EXPECT_EQ(GET(p, manager, get_cache_location_hit_block_counter), 0u);
    EXPECT_DOUBLE_EQ(GET(p, manager, prefix_match_time_us), 0.);
    EXPECT_DOUBLE_EQ(GET(p, manager, lock_write_location_retry_times), 0.);
    EXPECT_DOUBLE_EQ(GET(p, manager, write_cache_io_cost_us), 0.);
    EXPECT_DOUBLE_EQ(GET(p, manager, filter_write_cache_time_us), 0.);
    EXPECT_DOUBLE_EQ(GET(p, manager, batch_get_location_time_us), 0.);
    EXPECT_DOUBLE_EQ(GET(p, manager, batch_add_location_time_us), 0.);
    EXPECT_DOUBLE_EQ(GET(p, manager, batch_update_location_time_us), 0.);

    SET_METRICS_(p, manager, request_key_count, 10.);
    SET_METRICS_(p, manager, prefix_match_len, 10.);
    SET_METRICS_(p, manager, lock_write_location_retry_times, 5.);
    SET_METRICS_(p, manager, write_cache_io_cost_us, 2000.);
    EXPECT_DOUBLE_EQ(GET(p, manager, request_key_count), 10.);
    EXPECT_DOUBLE_EQ(GET(p, manager, prefix_match_len), 10.);
    EXPECT_DOUBLE_EQ(GET(p, manager, lock_write_location_retry_times), 5.);
    EXPECT_DOUBLE_EQ(GET(p, manager, write_cache_io_cost_us), 2000.);

    // Test counter accumulation (counter members are public, direct += works)
    p->manager_get_cache_location_query_block_counter_metrics_ += 100;
    p->manager_get_cache_location_hit_block_counter_metrics_ += 60;
    EXPECT_EQ(GET(p, manager, get_cache_location_query_block_counter), 100u);
    EXPECT_EQ(GET(p, manager, get_cache_location_hit_block_counter), 60u);
    p->manager_get_cache_location_query_block_counter_metrics_ += 50;
    p->manager_get_cache_location_hit_block_counter_metrics_ += 30;
    EXPECT_EQ(GET(p, manager, get_cache_location_query_block_counter), 150u);
    EXPECT_EQ(GET(p, manager, get_cache_location_hit_block_counter), 90u);

    // Test time measurement
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(p, ManagerPrefixMatch);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(p, ManagerFilterWriteCache);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(p, ManagerBatchGetLocation);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(p, ManagerBatchAddLocation);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(p, ManagerBatchUpdateLocation);
    usleep(1000); // 1ms
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(p, ManagerPrefixMatch);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(p, ManagerFilterWriteCache);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(p, ManagerBatchGetLocation);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(p, ManagerBatchAddLocation);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(p, ManagerBatchUpdateLocation);
    EXPECT_GT(GET(p, manager, prefix_match_time_us), 1000.0);
    EXPECT_GT(GET(p, manager, filter_write_cache_time_us), 1000.0);
    EXPECT_GT(GET(p, manager, batch_get_location_time_us), 1000.0);
    EXPECT_GT(GET(p, manager, batch_add_location_time_us), 1000.0);
    EXPECT_GT(GET(p, manager, batch_update_location_time_us), 1000.0);
}

// Test Service metrics functionality
TEST_F(MetricsCollectorTest, ServiceMetricsTest) {
    metrics_collector_ = std::make_shared<ServiceMetricsCollector>(metrics_registry_);
    metrics_collector_->Init();

    auto p = std::dynamic_pointer_cast<ServiceMetricsCollector>(metrics_collector_);
    ASSERT_NE(nullptr, p);

    EXPECT_EQ(GET(p, service, query_counter), 0);
    EXPECT_DOUBLE_EQ(GET(p, service, query_rt_us), 0.);
    EXPECT_DOUBLE_EQ(GET(p, service, error_code), 0.);
    EXPECT_EQ(GET(p, service, error_counter), 0);
    EXPECT_DOUBLE_EQ(GET(p, service, request_queue_size), 0.);

    Counter query_counter;
    Counter error_counter;
    COPY_METRICS_(p, service, query_counter, query_counter);
    COPY_METRICS_(p, service, error_counter, error_counter);
    ++query_counter;
    ++error_counter;
    EXPECT_EQ(GET(p, service, query_counter), 1);
    EXPECT_EQ(GET(p, service, error_counter), 1);

    SET_METRICS_(p, service, error_code, 404.);
    SET_METRICS_(p, service, request_queue_size, 10.);
    EXPECT_DOUBLE_EQ(GET(p, service, error_code), 404.);
    EXPECT_DOUBLE_EQ(GET(p, service, request_queue_size), 10.);

    // Test time measurement
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(p, ServiceQuery);
    usleep(1000); // 1ms
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(p, ServiceQuery);
    EXPECT_GT(GET(p, service, query_rt_us), 1000.);
}

TEST_F(MetricsCollectorTest, DataStorageMetricsCollectorTest) {
    metrics_collector_ = std::make_shared<DataStorageMetricsCollector>(metrics_registry_);
    metrics_collector_->Init();

    auto p = std::dynamic_pointer_cast<DataStorageMetricsCollector>(metrics_collector_);
    ASSERT_NE(nullptr, p);

    EXPECT_EQ(GET(p, data_storage, create_counter), 0);
    EXPECT_DOUBLE_EQ(GET(p, data_storage, create_keys_qps), 0.);
    EXPECT_EQ(GET(p, data_storage, create_keys_counter), 0);
    EXPECT_DOUBLE_EQ(GET(p, data_storage, create_time_us), 0.);

    Counter create_counter;
    Counter create_keys_counter;
    COPY_METRICS_(p, data_storage, create_counter, create_counter);
    COPY_METRICS_(p, data_storage, create_keys_counter, create_keys_counter);
    ++create_counter;
    ++create_keys_counter;
    EXPECT_EQ(GET(p, data_storage, create_counter), 1);
    EXPECT_EQ(GET(p, data_storage, create_keys_counter), 1);

    SET_METRICS_(p, data_storage, create_keys_qps, 123.);
    EXPECT_DOUBLE_EQ(GET(p, data_storage, create_keys_qps), 123.);

    // Test time measurement
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(p, DataStorageCreate);
    usleep(1000); // 1ms
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(p, DataStorageCreate);
    EXPECT_GT(GET(p, data_storage, create_time_us), 1000.);

    // Test write_bytes_dispatched counter.
    EXPECT_EQ(GET(p, data_storage, write_bytes_dispatched_total), 0);
    p->AddWriteBytes(1024);
    p->AddWriteBytes(1024);
    EXPECT_EQ(GET(p, data_storage, write_bytes_dispatched_total), 2048);
    EXPECT_EQ(metrics_registry_->GetCounter("data_storage.write_bytes_dispatched_total").Get(), 2048);
}

TEST_F(MetricsCollectorTest, DataStorageHealthMetricsCollectorTest) {
    metrics_collector_ = std::make_shared<DataStorageIntervalMetricsCollector>(metrics_registry_);
    metrics_collector_->Init();

    auto p = std::dynamic_pointer_cast<DataStorageIntervalMetricsCollector>(metrics_collector_);
    ASSERT_NE(nullptr, p);

    EXPECT_DOUBLE_EQ(GET(p, data_storage, healthy_status), 0.);
    SET_METRICS_(p, data_storage, healthy_status, 1.);
    EXPECT_DOUBLE_EQ(GET(p, data_storage, healthy_status), 1.);
    EXPECT_DOUBLE_EQ(GET(p, data_storage, writable_status), 0.);
    SET_METRICS_(p, data_storage, writable_status, 1.);
    EXPECT_DOUBLE_EQ(GET(p, data_storage, writable_status), 1.);
}

TEST_F(MetricsCollectorTest, HealthOnlyCollectorDoesNotRegisterCapacity) {
    DataStorageIntervalMetricsCollector collector(metrics_registry_, {{"unique_name", "follower_store"}});
    ASSERT_TRUE(collector.Init(false));
    EXPECT_EQ(nullptr, metrics_registry_->GetMetricsData("data_storage.storage_usage_ratio"));
    EXPECT_EQ(nullptr, metrics_registry_->GetMetricsData("data_storage.total_capacity_bytes"));
    EXPECT_NE(nullptr, metrics_registry_->GetMetricsData("data_storage.healthy_status"));
    EXPECT_NE(nullptr, metrics_registry_->GetMetricsData("data_storage.writable_status"));
}

TEST_F(MetricsCollectorTest, MetaIndexerAccumulativeMetricsCollectorTest) {
    metrics_collector_ = std::make_shared<MetaIndexerAccumulativeMetricsCollector>(metrics_registry_);
    metrics_collector_->Init();

    auto p = std::dynamic_pointer_cast<MetaIndexerAccumulativeMetricsCollector>(metrics_collector_);
    ASSERT_NE(nullptr, p);

    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, total_key_count), 0.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, total_cache_usage), 0.);
    SET_METRICS_(p, meta_indexer, total_key_count, 123.);
    SET_METRICS_(p, meta_indexer, total_cache_usage, 456.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, total_key_count), 123.);
    EXPECT_DOUBLE_EQ(GET(p, meta_indexer, total_cache_usage), 456.);
}

TEST_F(MetricsCollectorTest, CacheManagerInstanceMetricsCollectorTest) {
    metrics_collector_ = std::make_shared<CacheManagerInstanceMetricsCollector>(metrics_registry_);
    metrics_collector_->Init();

    auto p = std::dynamic_pointer_cast<CacheManagerInstanceMetricsCollector>(metrics_collector_);
    ASSERT_NE(nullptr, p);

    // Test GAUGE metrics
    EXPECT_DOUBLE_EQ(GET(p, cache_manager_instance, key_count), 0.);
    EXPECT_DOUBLE_EQ(GET(p, cache_manager_instance, byte_size), 0.);
    SET_METRICS_(p, cache_manager_instance, key_count, 100.);
    SET_METRICS_(p, cache_manager_instance, byte_size, 2048.);
    EXPECT_DOUBLE_EQ(GET(p, cache_manager_instance, key_count), 100.);
    EXPECT_DOUBLE_EQ(GET(p, cache_manager_instance, byte_size), 2048.);

    // Test async_queue gauge metrics
    EXPECT_DOUBLE_EQ(GET(p, cache_manager_instance, async_queue_max_size), 0.);
    EXPECT_DOUBLE_EQ(GET(p, cache_manager_instance, async_queue_avg_size), 0.);
    SET_METRICS_(p, cache_manager_instance, async_queue_max_size, 30.);
    SET_METRICS_(p, cache_manager_instance, async_queue_avg_size, 13.);
    EXPECT_DOUBLE_EQ(GET(p, cache_manager_instance, async_queue_max_size), 30.);
    EXPECT_DOUBLE_EQ(GET(p, cache_manager_instance, async_queue_avg_size), 13.);

    // Test async write stats gauge metrics
    EXPECT_DOUBLE_EQ(GET(p, cache_manager_instance, async_flush_key_count), 0.);
    EXPECT_DOUBLE_EQ(GET(p, cache_manager_instance, async_flush_batch_count), 0.);
    EXPECT_DOUBLE_EQ(GET(p, cache_manager_instance, async_flush_batch_bytes), 0.);
    EXPECT_DOUBLE_EQ(GET(p, cache_manager_instance, async_db_write_time_us), 0.);
    EXPECT_DOUBLE_EQ(GET(p, cache_manager_instance, async_batch_flush_time_us), 0.);
    EXPECT_DOUBLE_EQ(GET(p, cache_manager_instance, async_pipeline_error_count), 0.);
    SET_METRICS_(p, cache_manager_instance, async_flush_key_count, 1000.);
    SET_METRICS_(p, cache_manager_instance, async_flush_batch_count, 5.);
    SET_METRICS_(p, cache_manager_instance, async_flush_batch_bytes, 8192.);
    SET_METRICS_(p, cache_manager_instance, async_db_write_time_us, 42.);
    SET_METRICS_(p, cache_manager_instance, async_batch_flush_time_us, 500.);
    SET_METRICS_(p, cache_manager_instance, async_pipeline_error_count, 2.);
    EXPECT_DOUBLE_EQ(GET(p, cache_manager_instance, async_flush_key_count), 1000.);
    EXPECT_DOUBLE_EQ(GET(p, cache_manager_instance, async_flush_batch_count), 5.);
    EXPECT_DOUBLE_EQ(GET(p, cache_manager_instance, async_flush_batch_bytes), 8192.);
    EXPECT_DOUBLE_EQ(GET(p, cache_manager_instance, async_db_write_time_us), 42.);
    EXPECT_DOUBLE_EQ(GET(p, cache_manager_instance, async_batch_flush_time_us), 500.);
    EXPECT_DOUBLE_EQ(GET(p, cache_manager_instance, async_pipeline_error_count), 2.);
}

TEST_F(MetricsCollectorTest, ChronoScopeConcurrentTest) {
    metrics_collector_ = std::make_shared<ServiceMetricsCollector>(metrics_registry_);
    metrics_collector_->Init();

    auto p = std::dynamic_pointer_cast<ServiceMetricsCollector>(metrics_collector_);
    ASSERT_NE(nullptr, p);

    constexpr int kThreadCount = 8;
    constexpr int kIterations = 50;
    constexpr int kSleepUs = 1000; // 1ms

    for (int iter = 0; iter < kIterations; ++iter) {
        std::vector<std::thread> threads;
        threads.reserve(kThreadCount);
        for (int t = 0; t < kThreadCount; ++t) {
            threads.emplace_back([&p]() {
                auto scope = KVCM_METRICS_COLLECTOR_CHRONO_SCOPE(p, MetaSearcherIndexerGet);
                usleep(kSleepUs);
            });
        }
        for (auto &th : threads) {
            th.join();
        }
        EXPECT_GE(GET(p, meta_searcher, indexer_get_time_us), static_cast<double>(kSleepUs));
    }
}

TEST_F(MetricsCollectorTest, MarkBeginWithoutMarkEndDoesNotRecord) {
    metrics_collector_ = std::make_shared<ServiceMetricsCollector>(metrics_registry_);
    metrics_collector_->Init();

    auto p = std::dynamic_pointer_cast<ServiceMetricsCollector>(metrics_collector_);
    ASSERT_NE(nullptr, p);

    EXPECT_DOUBLE_EQ(GET(p, manager, batch_get_location_time_us), 0.);

    // MARK_BEGIN without MARK_END: guard destructor should NOT write
    {
        KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(p, ManagerBatchGetLocation);
        usleep(1000);
    }
    EXPECT_DOUBLE_EQ(GET(p, manager, batch_get_location_time_us), 0.);

    // MARK_BEGIN + MARK_END: should record normally
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(p, ManagerBatchGetLocation);
    usleep(1000);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(p, ManagerBatchGetLocation);
    EXPECT_GT(GET(p, manager, batch_get_location_time_us), 1000.0);
}

TEST_F(MetricsCollectorTest, ChronoScopeAutoFinishOnDestruct) {
    metrics_collector_ = std::make_shared<ServiceMetricsCollector>(metrics_registry_);
    metrics_collector_->Init();

    auto p = std::dynamic_pointer_cast<ServiceMetricsCollector>(metrics_collector_);
    ASSERT_NE(nullptr, p);

    EXPECT_DOUBLE_EQ(GET(p, meta_searcher, indexer_get_time_us), 0.);

    // CHRONO_SCOPE without explicit end: guard destructor SHOULD write
    {
        auto scope = KVCM_METRICS_COLLECTOR_CHRONO_SCOPE(p, MetaSearcherIndexerGet);
        usleep(1000);
    }
    EXPECT_GT(GET(p, meta_searcher, indexer_get_time_us), 1000.0);
}

// Verify per-scope isolation with a shared collector, asymmetric sleep,
// and staggered start.  With the old shared-begin_ member, thread B's
// MarkBegin() would overwrite thread A's begin_, causing A to compute
// ~3 ms instead of ~5 ms.  Per-scope begin_us_ on the stack keeps each
// measurement independent.
//
// Uses an atomic flag so that thread A's scope destruction (gauge write)
// is guaranteed to happen AFTER thread B's, removing the scheduler-
// dependent race on which thread writes last.
TEST_F(MetricsCollectorTest, ChronoScopeAsymmetricConcurrentTest) {
    constexpr int kIterations = 20;
    constexpr int kLongSleepUs = 5000;  // 5 ms – thread A
    constexpr int kShortSleepUs = 1000; // 1 ms – thread B
    constexpr int kStaggerUs = 2000;    // 2 ms delay before starting thread B

    for (int iter = 0; iter < kIterations; ++iter) {
        metrics_collector_ = std::make_shared<ServiceMetricsCollector>(metrics_registry_);
        metrics_collector_->Init();
        auto p = std::dynamic_pointer_cast<ServiceMetricsCollector>(metrics_collector_);
        ASSERT_NE(nullptr, p);

        std::atomic<bool> short_done{false};

        // Thread A: starts immediately, sleeps 5 ms, then waits for B's scope
        // to be destroyed before letting its own scope destruct.
        std::thread t_long([&p, &short_done]() {
            auto scope = KVCM_METRICS_COLLECTOR_CHRONO_SCOPE(p, MetaSearcherIndexerGet);
            usleep(kLongSleepUs);
            while (!short_done.load(std::memory_order_acquire)) {
                usleep(50);
            }
        });

        // Stagger: wait 2 ms so thread B's MarkBegin timestamp differs from A's
        usleep(kStaggerUs);

        // Thread B: starts 2 ms later, sleeps 1 ms, scope destructs, then signals.
        std::thread t_short([&p, &short_done]() {
            {
                auto scope = KVCM_METRICS_COLLECTOR_CHRONO_SCOPE(p, MetaSearcherIndexerGet);
                usleep(kShortSleepUs);
            }
            short_done.store(true, std::memory_order_release);
        });

        t_short.join();
        t_long.join();

        // Thread A's scope destructs last → Gauge reflects A's measurement.
        // Correct per-scope: Gauge ≈ 5 ms (A's own begin_us_)
        // Broken shared begin_: Gauge ≈ 3 ms (A would use B's begin_)
        double val = GET(p, meta_searcher, indexer_get_time_us);
        EXPECT_GE(val, static_cast<double>(kLongSleepUs - 500));
    }
}

TEST_F(MetricsCollectorTest, RequestQueryKeyCountsRemainPrivateDuringConcurrentPublication) {
    ServiceMetricsCollector shared(metrics_registry_);
    ASSERT_TRUE(shared.Init());
    SET_METRICS_(&shared, meta_indexer, query_key_count, 3600000.);
    const size_t metric_count = metrics_registry_->GetSize();
    constexpr int kWorkers = 4;
    constexpr int kRequests = 100;
    std::atomic<int> ready{0};
    std::atomic<int> mismatches{0};
    std::vector<std::thread> workers;
    for (int i = 0; i < kWorkers; ++i) {
        workers.emplace_back([&, i]() {
            std::shared_ptr<ServiceMetricsCollector> request = shared.MakeRequestCollector();
            if (request->get_meta_indexer_query_key_count_metrics() != 0.) {
                ++mismatches;
            }
            ++ready;
            while (ready.load() != kWorkers) {
                std::this_thread::yield();
            }
            const double expected = i == 0 ? 0. : static_cast<double>(i * 100);
            for (int j = 0; j < kRequests; ++j) {
                SET_METRICS_(request, meta_indexer, query_key_count, expected);
                request->PublishQueryKeyCountSample();
                if (request->get_meta_indexer_query_key_count_metrics() != expected) {
                    ++mismatches;
                }
            }
        });
    }
    for (std::thread &worker : workers) {
        worker.join();
    }
    EXPECT_EQ(0, mismatches.load());
    EXPECT_EQ(metric_count, metrics_registry_->GetSize());
}
