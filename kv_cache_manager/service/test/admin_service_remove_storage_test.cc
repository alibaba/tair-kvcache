#include <atomic>
#include <chrono>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "kv_cache_manager/common/request_context.h"
#include "kv_cache_manager/common/unittest.h"
#include "kv_cache_manager/config/registry_manager.h"
#include "kv_cache_manager/data_storage/dummy_backend.h"
#include "kv_cache_manager/data_storage/storage_config.h"
#include "kv_cache_manager/manager/cache_manager.h"
#include "kv_cache_manager/metrics/local_metrics_reporter.h"
#include "kv_cache_manager/metrics/metrics_lifecycle.h"
#include "kv_cache_manager/metrics/metrics_registry.h"
#include "kv_cache_manager/service/admin_service_impl.h"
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
    ASSERT_GT(metrics_registry_->GetSize(), 1u);

    RequestContext rc("test-trace");
    proto::admin::RemoveStorageRequest request;
    request.set_storage_unique_name("store1");
    proto::admin::CommonResponse response;
    admin_service_->RemoveStorage(&rc, &request, &response);

    ASSERT_EQ(proto::admin::OK, response.header().status().code());

    // storage-tagged metrics should be purged; only "other" remains
    ASSERT_EQ(1, metrics_registry_->GetSize());
    std::vector<MetricsRegistry::metrics_tuple_t> all;
    metrics_registry_->GetAllMetrics(all);
    ASSERT_EQ(1, all.size());
    auto &[name, tags, _] = all[0];
    ASSERT_EQ("other", tags.at("instance_id"));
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
    // The shared production registry also contains the backend's own metrics.
    std::vector<MetricsRegistry::metrics_tuple_t> before;
    metrics_registry_->GetAllMetrics(before);
    size_t keeper_count = 0;
    for (const auto &[name, tags, value] : before) {
        const auto storage = tags.find("unique_name");
        if (storage != tags.end() && storage->second == "store2") {
            ++keeper_count;
        }
    }
    ASSERT_GT(keeper_count, 0u);

    RequestContext rc("test-trace");
    proto::admin::RemoveStorageRequest request;
    request.set_storage_unique_name("store1");
    proto::admin::CommonResponse response;
    admin_service_->RemoveStorage(&rc, &request, &response);

    ASSERT_EQ(proto::admin::OK, response.header().status().code());

    // only store2 metrics remain
    ASSERT_EQ(keeper_count, metrics_registry_->GetSize());
    std::vector<MetricsRegistry::metrics_tuple_t> all;
    metrics_registry_->GetAllMetrics(all);
    ASSERT_EQ(keeper_count, all.size());
    for (const auto &[name, tags, value] : all) {
        ASSERT_EQ("store2", tags.at("unique_name"));
    }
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
    auto remove_and_replace =
        +[](RegistryManager *manager, RequestContext *context, const std::string &name, RetiredStorages *retired) {
            const auto config = manager->data_storage_manager()->GetDataStorageBackend(name)->GetStorageConfig();
            auto ec = manager->data_storage_manager()->UnRegisterStorage(name, retired);
            if (ec != EC_OK) {
                return ec;
            }
            ec = manager->AddStorage(context, config, retired);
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

namespace {

// Models a third-party teardown that never returns. The gate lets the test observe
// that the destructor was entered and release it afterwards, so a regression fails
// the test instead of hanging the suite.
struct DestroyGate {
    DestroyGate() { release = release_prom.get_future().share(); }
    void Release() {
        if (!released.exchange(true)) {
            release_prom.set_value();
        }
    }

    // Declare as the last local in a test. It releases the gate before any async future
    // is destroyed, so an assertion failure or a throw cannot leave a task waiting on an
    // unreleased promise while std::async's future destructor joins it.
    struct Guard {
        std::shared_ptr<DestroyGate> gate;
        ~Guard() { gate->Release(); }
    };

    std::promise<void> entered;
    std::shared_future<void> release;
    std::atomic<int> destroyed{0};

private:
    std::promise<void> release_prom;
    std::atomic<bool> released{false};
};

class BlockingDestroyBackend : public DummyBackend {
public:
    BlockingDestroyBackend(const std::shared_ptr<MetricsRegistry> &metrics, std::shared_ptr<DestroyGate> gate)
        : DummyBackend(metrics), gate_(std::move(gate)) {}
    ~BlockingDestroyBackend() override {
        gate_->entered.set_value();
        gate_->release.wait();
        gate_->destroyed.fetch_add(1);
    }

private:
    std::shared_ptr<DestroyGate> gate_;
};

} // namespace

TEST_F(AdminServiceRemoveStorageTest, RemoveStorageReleasesLifecycleGuardsBeforeBackendDestruction) {
    SeedStorage("wedged_store");
    auto gate = std::make_shared<DestroyGate>();
    registry_manager_->data_storage_manager()->storage_map_["wedged_store"] =
        std::make_shared<BlockingDestroyBackend>(metrics_registry_, gate);

    auto entered = gate->entered.get_future();
    auto removal = std::async(std::launch::async, [&] {
        RequestContext context("remove-wedged");
        proto::admin::RemoveStorageRequest request;
        request.set_storage_unique_name("wedged_store");
        proto::admin::CommonResponse response;
        admin_service_->RemoveStorage(&context, &request, &response);
        return response.header().status().code();
    });
    if (entered.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
        gate->Release();
        removal.wait();
        FAIL() << "backend destructor was never entered";
    }

    // Both lifecycle guards must already be released and the leader-only request count
    // already decremented, so demotion can drain while teardown is wedged.
    auto probe = std::async(std::launch::async, [&] {
        const auto lifecycle = cache_manager_->metrics_lifecycle();
        std::unique_lock<std::shared_mutex> removal_guard(lifecycle->removal_mut_);
        std::unique_lock<std::shared_mutex> lifecycle_guard(lifecycle->mut_);
        return admin_service_->active_leader_only_request_count_.load();
    });
    DestroyGate::Guard guard{gate};
    if (probe.wait_for(std::chrono::seconds(2)) != std::future_status::ready) {
        FAIL() << "storage lifecycle guards held while a backend destructor was wedged";
    }
    EXPECT_EQ(0, probe.get());
    EXPECT_EQ(0, gate->destroyed.load());

    gate->Release();
    EXPECT_EQ(proto::admin::OK, removal.get());
    EXPECT_EQ(1, gate->destroyed.load());
    EXPECT_EQ(nullptr, registry_manager_->data_storage_manager()->GetDataStorageBackend("wedged_store"));
}
