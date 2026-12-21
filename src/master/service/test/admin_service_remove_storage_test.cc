#include <atomic>
#include <chrono>
#include <future>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "src/master/common/request_context.h"
#include "src/master/common/unittest.h"
#include "src/master/config/registry_manager.h"
#include "src/master/data_storage/storage_config.h"
#include "src/master/manager/cache_manager.h"
#include "src/master/metrics/local_metrics_reporter.h"
#include "src/master/metrics/metrics_lifecycle.h"
#include "src/master/metrics/metrics_registry.h"
#include "src/master/service/admin_service_impl.h"
#include "stub.h"

using namespace kv_cache_manager;

class AdminServiceRemoveStorageTest : public TESTBASE {
public:
    void SetUp() override {
        metrics_registry_ = std::make_shared<MetricsRegistry>();
        registry_manager_ = std::make_shared<RegistryManager>("local://", metrics_registry_);
        registry_manager_->Init();

        cache_manager_ = std::make_shared<CacheManager>(metrics_registry_, registry_manager_);

        admin_service_ = std::make_unique<AdminServiceImpl>(cache_manager_,
                                                            nullptr,
                                                            metrics_registry_,
                                                            registry_manager_,
                                                            nullptr,
                                                            /*include_access_log_payload=*/false);
        admin_service_->EnableLeaderOnlyRequests();
    }

    void SeedStorage(const std::string &unique_name) {
        auto spec = std::make_shared<DummyStorageSpec>();
        spec->set_root_path("/tmp/test_" + unique_name);
        StorageConfig config(DataStorageType::DATA_STORAGE_TYPE_DUMMY, unique_name, spec);

        RequestContext rc("seed-" + unique_name);
        auto ec = registry_manager_->AddStorage(&rc, config);
        ASSERT_EQ(EC_OK, ec);
    }

    // Compare identities, including all tags. Process-wide counters are independent of storage lifetime.
    using MetricKeys = std::set<std::pair<std::string, MetricsTags>>;
    MetricKeys MetricKeysExceptStorage(const std::string &excluded = {}) const {
        std::vector<MetricsRegistry::metrics_tuple_t> all;
        metrics_registry_->GetAllMetrics(all);
        MetricKeys keys;
        for (const auto &[name, tags, value] : all) {
            const auto it = tags.find("unique_name");
            if (!excluded.empty() && it != tags.end() && it->second == excluded) {
                continue;
            }
            keys.emplace(name, tags);
        }
        return keys;
    }

    std::shared_ptr<MetricsRegistry> metrics_registry_;
    std::shared_ptr<RegistryManager> registry_manager_;
    std::shared_ptr<CacheManager> cache_manager_;
    std::unique_ptr<AdminServiceImpl> admin_service_;
};

TEST_F(AdminServiceRemoveStorageTest, PurgesUniqueNameTaggedMetrics) {
    SeedStorage("store1");

    // seed metrics: storage-tagged and unrelated
    metrics_registry_->GetGauge("data_storage.healthy_status", {{"unique_name", "store1"}, {"type", "DUMMY"}});
    metrics_registry_->GetGauge("data_storage.storage_usage_ratio", {{"unique_name", "store1"}, {"type", "DUMMY"}});
    metrics_registry_->GetCounter("m1", {{"instance_id", "other"}});
    const auto expected = MetricKeysExceptStorage("store1");
    ASSERT_LT(expected.size(), metrics_registry_->GetSize());
    ASSERT_EQ(1u, expected.count({"m1", {{"instance_id", "other"}}}));

    RequestContext rc("test-trace");
    proto::admin::RemoveStorageRequest request;
    request.set_storage_unique_name("store1");
    proto::admin::CommonResponse response;
    admin_service_->RemoveStorage(&rc, &request, &response);

    ASSERT_EQ(proto::admin::OK, response.header().status().code());

    EXPECT_EQ(expected, MetricKeysExceptStorage());
}

TEST_F(AdminServiceRemoveStorageTest, RemoveNonexistentStorageReturnsError) {
    // no storage seeded — removal should fail
    RequestContext rc("test-trace");
    proto::admin::RemoveStorageRequest request;
    request.set_storage_unique_name("nonexistent");
    proto::admin::CommonResponse response;
    admin_service_->RemoveStorage(&rc, &request, &response);

    ASSERT_EQ(proto::admin::INTERNAL_ERROR, response.header().status().code());
}

TEST_F(AdminServiceRemoveStorageTest, WaitsForInstanceRemovalBeforeClosingStorage) {
    SeedStorage("store1");
    std::unique_lock<std::shared_mutex> removal_guard(cache_manager_->metrics_lifecycle()->removal_mut_);
    std::atomic<bool> started{false};
    auto remove_future = std::async(std::launch::async, [&] {
        RequestContext context("remove_storage_during_instance_removal");
        proto::admin::RemoveStorageRequest request;
        request.set_storage_unique_name("store1");
        proto::admin::CommonResponse response;
        started.store(true, std::memory_order_release);
        admin_service_->RemoveStorage(&context, &request, &response);
        return response.header().status().code();
    });
    while (!started.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    const auto status = remove_future.wait_for(std::chrono::milliseconds(50));
    removal_guard.unlock();
    EXPECT_EQ(std::future_status::timeout, status);
    EXPECT_EQ(proto::admin::OK, remove_future.get());
}

TEST_F(AdminServiceRemoveStorageTest, UpdateStorageWaitsForInstanceRemoval) {
    SeedStorage("store1");
    std::unique_lock<std::shared_mutex> removal_guard(cache_manager_->metrics_lifecycle()->removal_mut_);
    std::atomic<bool> started{false};
    auto update_future = std::async(std::launch::async, [&] {
        RequestContext context("update_storage_during_instance_removal");
        proto::admin::UpdateStorageRequest request;
        auto *storage = request.mutable_storage();
        storage->set_global_unique_name("store1");
        storage->mutable_dummy()->set_root_path("/tmp/test_store1");
        storage->mutable_dummy()->set_key_count_per_file(1);
        proto::admin::CommonResponse response;
        started.store(true, std::memory_order_release);
        admin_service_->UpdateStorage(&context, &request, &response);
        return response.header().status().code();
    });
    while (!started.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    const auto status = update_future.wait_for(std::chrono::milliseconds(50));
    removal_guard.unlock();
    EXPECT_EQ(std::future_status::timeout, status);
    EXPECT_EQ(proto::admin::OK, update_future.get());
}

TEST_F(AdminServiceRemoveStorageTest, PurgesOnlyTargetedStorageMetrics) {
    SeedStorage("store1");
    SeedStorage("store2");

    // seed metrics tagged with different storage names
    metrics_registry_->GetGauge("data_storage.healthy_status", {{"unique_name", "store1"}, {"type", "DUMMY"}});
    metrics_registry_->GetGauge("data_storage.storage_usage_ratio", {{"unique_name", "store1"}, {"type", "DUMMY"}});
    metrics_registry_->GetGauge("data_storage.healthy_status", {{"unique_name", "store2"}, {"type", "DUMMY"}});
    const auto expected = MetricKeysExceptStorage("store1");
    ASSERT_LT(expected.size(), metrics_registry_->GetSize());
    ASSERT_EQ(1u, expected.count({"data_storage.healthy_status", {{"unique_name", "store2"}, {"type", "DUMMY"}}}));

    RequestContext rc("test-trace");
    proto::admin::RemoveStorageRequest request;
    request.set_storage_unique_name("store1");
    proto::admin::CommonResponse response;
    admin_service_->RemoveStorage(&rc, &request, &response);

    ASSERT_EQ(proto::admin::OK, response.header().status().code());

    EXPECT_EQ(expected, MetricKeysExceptStorage());
}

// race ReportInterval (reader: shared lifecycle lock) against
// RemoveStorage (writer: unique lifecycle lock) to validate the
// lifecycle lock under contention; mirrors the pattern used for
// instance/group removal concurrency tests
TEST_F(AdminServiceRemoveStorageTest, ConcurrentReportIntervalAndRemoveStorageIsSafe) {
    constexpr int kStorageCount = 20;
    std::vector<std::string> storage_names;
    storage_names.reserve(kStorageCount);
    for (int i = 0; i < kStorageCount; ++i) {
        const auto name = "store_race_" + std::to_string(i);
        SeedStorage(name);
        storage_names.emplace_back(name);
    }
    // a sentinel that must survive the race
    SeedStorage("store_keeper");

    auto reporter = std::make_unique<LocalMetricsReporter>();
    ASSERT_TRUE(reporter->Init(cache_manager_, metrics_registry_, ""));

    std::atomic_bool reporter_stop{false};

    // reader: continuously publish metrics through the reporter; this
    // exercises the shared lifecycle lock around the data storage
    // section that creates DataStorageIntervalMetricsCollector entries
    std::thread reader([&]() {
        while (!reporter_stop.load(std::memory_order_relaxed)) {
            reporter->ReportInterval();
        }
    });

    // writer: remove every targeted storage; each removal acquires the
    // unique lifecycle lock and runs RemoveByTagFilter
    std::thread writer([&]() {
        for (const auto &name : storage_names) {
            RequestContext rc("race-" + name);
            proto::admin::RemoveStorageRequest request;
            request.set_storage_unique_name(name);
            proto::admin::CommonResponse response;
            admin_service_->RemoveStorage(&rc, &request, &response);
            ASSERT_EQ(proto::admin::OK, response.header().status().code());
        }
    });

    writer.join();
    reporter_stop.store(true, std::memory_order_relaxed);
    reader.join();

    // one final report to flush any pending interval metrics
    reporter->ReportInterval();

    // none of the removed storages should have any tagged metrics left
    for (const auto &name : storage_names) {
        std::vector<MetricsRegistry::metrics_tuple_t> all;
        metrics_registry_->GetAllMetrics(all);
        for (const auto &[metric_name, tags, _] : all) {
            auto it = tags.find("unique_name");
            ASSERT_TRUE(it == tags.end() || it->second != name)
                << "leaked metric for removed storage: " << name << " in metric: " << metric_name;
        }
    }

    // the sentinel storage's interval metrics should still be present
    std::vector<MetricsRegistry::metrics_tuple_t> all;
    metrics_registry_->GetAllMetrics(all);
    bool keeper_seen = false;
    for (const auto &[metric_name, tags, _] : all) {
        auto it = tags.find("unique_name");
        if (it != tags.end() && it->second == "store_keeper") {
            keeper_seen = true;
            break;
        }
    }
    ASSERT_TRUE(keeper_seen);
}

TEST_F(AdminServiceRemoveStorageTest, DoesNotPurgeReplacementMetricsAfterStorageRemovalReturns) {
    SeedStorage("reused_store");
    const MetricsTags tags{{"unique_name", "reused_store"}, {"type", "dummy"}};
    metrics_registry_->GetGauge("data_storage.storage_usage_ratio", tags) = 1.0;
    const auto previous = registry_manager_->data_storage_manager()->GetDataStorageBackend("reused_store");

    // Model a concurrent AddStorage completing after the storage lock is
    // released but before the Admin success path resumes. Use real unload
    // and registration so the old lifetime is actually removed.
    Stub stub;
    auto remove_and_replace = +[](RegistryManager *manager, RequestContext *context, const std::string &name) {
        const auto config = manager->data_storage_manager()->GetDataStorageBackend(name)->GetStorageConfig();
        auto ec = manager->data_storage_manager()->UnRegisterStorage(name);
        if (ec != EC_OK) {
            return ec;
        }
        ec = manager->AddStorage(context, config);
        if (ec == EC_OK) {
            manager->metrics_registry_->GetGauge("data_storage.storage_usage_ratio",
                                                {{"unique_name", name}, {"type", "dummy"}}) = 0.25;
        }
        return ec;
    };
    stub.set(&RegistryManager::RemoveStorage, remove_and_replace);
    RequestContext context("remove-and-recreate");
    proto::admin::RemoveStorageRequest request;
    request.set_storage_unique_name("reused_store");
    proto::admin::CommonResponse response;
    admin_service_->RemoveStorage(&context, &request, &response);

    ASSERT_EQ(proto::admin::OK, response.header().status().code());
    EXPECT_NE(previous, registry_manager_->data_storage_manager()->GetDataStorageBackend("reused_store"));
    EXPECT_DOUBLE_EQ(0.25, metrics_registry_->GetGauge("data_storage.storage_usage_ratio", tags).Get());
}
