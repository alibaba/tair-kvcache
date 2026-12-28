#include <atomic>
#include <chrono>
#include <condition_variable>
#include <future>
#include <memory>
#include <mutex>

#include "src/master/common/request_context.h"
#include "src/master/common/unittest.h"
#include "src/master/config/meta_indexer_config.h"
#include "src/master/data_storage/data_storage_manager.h"
#include "src/master/manager/migration_manager.h"
#include "src/master/manager/primary_epoch_guard.h"
#include "src/master/manager/schedule_plan_executor.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/meta_indexer_manager.h"
#include "src/master/metrics/metrics_registry.h"

namespace kv_cache_manager {
namespace {
using namespace std::chrono_literals;

class PrimaryEpochFencingTest : public testing::Test {
protected:
    void SetUp() override {
        metrics = std::make_shared<MetricsRegistry>();
        indexers = std::make_shared<MetaIndexerManager>();
        storage = std::make_shared<DataStorageManager>(metrics);
        executor = std::make_shared<SchedulePlanExecutor>(2, indexers, storage, metrics, 1);
        executor->SetPrimaryEpochProvider([this] { return epoch.load(); });
    }
    void TearDown() override { executor.reset(); }
    std::atomic<uint64_t> epoch{1};
    std::shared_ptr<MetricsRegistry> metrics;
    std::shared_ptr<MetaIndexerManager> indexers;
    std::shared_ptr<DataStorageManager> storage;
    std::shared_ptr<SchedulePlanExecutor> executor;
};

TEST_F(PrimaryEpochFencingTest, DelayedOldTaskIsCancelledWhenTheEpochChanges) {
    std::atomic<size_t> executed{0};
    auto cancellation = std::make_shared<std::promise<void>>();
    auto cancelled = cancellation->get_future();
    ASSERT_TRUE(executor->SubmitTask(
        ScheduleTaskClass::kSystem, [&] { ++executed; }, 50ms, [cancellation] { cancellation->set_value(); }));
    epoch.store(2);
    ASSERT_EQ(std::future_status::ready, cancelled.wait_for(2s));
    EXPECT_EQ(0, executed.load());
    auto fresh = std::make_shared<std::promise<void>>();
    auto completed = fresh->get_future();
    ASSERT_TRUE(executor->SubmitTask([fresh] { fresh->set_value(); }));
    EXPECT_EQ(std::future_status::ready, completed.wait_for(2s));
}

TEST_F(PrimaryEpochFencingTest, HandoffKeepsPendingTasksUntilRollbackOrDemotion) {
    for (const uint64_t next_epoch : {1, 2}) {
        executor->SetWorkersPaused(true);
        auto promise = std::make_shared<std::promise<bool>>();
        auto done = promise->get_future();
        ASSERT_TRUE(executor->SubmitTask(
            ScheduleTaskClass::kSystem,
            [promise] { promise->set_value(true); },
            1ms,
            [promise] { promise->set_value(false); }));
        epoch.store(0);
        EXPECT_EQ(std::future_status::timeout, done.wait_for(30ms));
        epoch.store(next_epoch);
        executor->SetWorkersPaused(false);
        ASSERT_EQ(std::future_status::ready, done.wait_for(2s));
        EXPECT_EQ(next_epoch == 1, done.get());
    }
}

TEST_F(PrimaryEpochFencingTest, NestedContinuationCannotBorrowANewerEpoch) {
    struct Gate {
        std::mutex mutex;
        std::condition_variable changed;
        bool entered = false;
        bool released = false;
    };
    auto gate = std::make_shared<Gate>();
    auto promise = std::make_shared<std::promise<bool>>();
    auto result = promise->get_future();
    ASSERT_TRUE(executor->SubmitTask([this, gate, promise] {
        {
            std::unique_lock lock(gate->mutex);
            gate->entered = true;
            gate->changed.notify_all();
            gate->changed.wait(lock, [&] { return gate->released; });
        }
        promise->set_value(executor->SubmitTask([] {}));
    }));
    {
        std::unique_lock lock(gate->mutex);
        const bool entered = gate->changed.wait_for(lock, 2s, [&] { return gate->entered; });
        epoch.store(2);
        gate->released = true;
        gate->changed.notify_all();
        ASSERT_TRUE(entered);
    }
    ASSERT_EQ(std::future_status::ready, result.wait_for(2s));
    EXPECT_FALSE(result.get());
}

TEST_F(PrimaryEpochFencingTest, RevokedAuthorityRejectsDeleteAdmissionBeforeChangingMemory) {
    auto config = std::make_shared<MetaIndexerConfig>();
    config->SetPersistMetaDataIntervalTimeMs(0);
    ASSERT_EQ(EC_OK, indexers->CreateMetaIndexer("instance", config, {}, nullptr));
    auto indexer = indexers->GetMetaIndexer("instance");
    auto location = std::make_shared<CacheLocation>();
    location->set_id("location");
    location->set_status(CLS_SERVING);
    CacheLocationMapVector locations{{{"location", location}}};
    PropertyMapVector properties(1);
    RequestContext context("epoch-test");
    ASSERT_EQ(EC_OK, indexer->Put(&context, {7}, locations, properties).ec);
    epoch.store(0);
    const auto result = executor->Submit(CacheMetaDelRequest{"instance", {7}}).get();
    EXPECT_NE(EC_OK, result.status);
    CacheLocationMapVector found;
    ASSERT_EQ(EC_OK, indexer->GetLocations(&context, {7}, found).ec);
    ASSERT_EQ(1, found.size());
    EXPECT_EQ(CLS_SERVING, found[0].at("location")->status());
}

TEST_F(PrimaryEpochFencingTest, LateMigrationSuccessCannotPromoteOldWritingLocation) {
    auto config = std::make_shared<MetaIndexerConfig>();
    config->SetPersistMetaDataIntervalTimeMs(0);
    ASSERT_EQ(EC_OK, indexers->CreateMetaIndexer("instance", config, {}, nullptr));
    auto indexer = indexers->GetMetaIndexer("instance");
    auto location = std::make_shared<CacheLocation>();
    location->set_id("target");
    location->set_status(CLS_WRITING);
    CacheLocationMapVector locations{{{"target", location}}};
    PropertyMapVector properties(1);
    RequestContext context("late-migration");
    ASSERT_EQ(EC_OK, indexer->Put(&context, {7}, locations, properties).ec);
    auto migrations = std::make_shared<MigrationManager>(executor, indexers, storage);
    migrations->SetPrimaryEpochProvider([this] { return epoch.load(); });
    MigrationManager::CopyTaskContext old;
    old.primary_epoch = 1;
    old.instance_id = "instance";
    old.block_key = 7;
    old.dst_location_id = "target";
    old.submit_time = std::chrono::steady_clock::now();
    epoch.store(2);
    migrations->CompleteCopyTaskAsSucceeded(old);
    CacheLocationMapVector found;
    ASSERT_EQ(EC_OK, indexer->GetLocations(&context, {7}, found).ec);
    ASSERT_EQ(1, found.size());
    EXPECT_EQ(CLS_WRITING, found[0].at("target")->status());
}
} // namespace
} // namespace kv_cache_manager
