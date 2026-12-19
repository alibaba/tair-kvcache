#include <atomic>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <future>
#include <mutex>
#include <rocksdb/env.h>
#include <rocksdb/perf_context.h>
#include <thread>
#include <unistd.h>

#include "src/master/common/request_context.h"
#include "src/master/common/unittest.h"
#include "src/master/config/meta_indexer_config.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/meta_indexer_manager.h"
#include "src/master/meta/metadata_encoding_pipeline.h"
#include "src/master/meta/utils.h"

namespace kv_cache_manager {
namespace {
class MetadataReplicationSourceTest : public testing::Test {
protected:
    static void SetUpTestSuite() {
        (void)rocksdb::get_perf_context();
        (void)rocksdb::Env::Default();
    }
    void SetUp() override {
        static std::atomic<size_t> next{0};
        const char *tmp = std::getenv("TEST_TMPDIR");
        root = std::string(tmp ? tmp : "/tmp") + "/metadata-source-" + std::to_string(getpid()) + "-" +
               std::to_string(next++);
        auto backend = std::make_shared<MetaStorageBackendConfig>("cached");
        backend->SetStorageUri("rocksdb://" + root +
                               "?persistent_type=rocksdb&cache_type=local&capacity=16&"
                               "num_shard_bits=0&num_item_mutex_shard_bits=2&async_queue_count=2");
        backend->SetMemoryPrimary(true);
        config = std::make_shared<MetaIndexerConfig>(1000, 4, 100, backend);
        ASSERT_EQ(EC_OK, manager.CreateMetaIndexer("instance", config, {}, nullptr));
        indexer = manager.GetMetaIndexer("instance");
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (indexer->IsRecovering() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ASSERT_FALSE(indexer->IsRecovering());
        origin.group_id = "column";
        origin.baseline_id = "baseline";
        origin.source_id = "source";
        origin.history_id = "history";
        origin.leader_epoch = 1;
    }
    void TearDown() override {
        indexer.reset();
        manager.DoCleanup();
        std::error_code ignored;
        std::filesystem::remove_all(root, ignored);
    }
    std::string root;
    MetaIndexerManager manager;
    std::shared_ptr<MetaIndexerConfig> config;
    std::shared_ptr<MetaIndexer> indexer;
    MetadataReplicationOrigin origin;
    RequestContext context{"replication-source-test"};
};

TEST_F(MetadataReplicationSourceTest, RegistersRealLaneLayoutAndPublishesAfterEncoding) {
    auto buffer = std::make_shared<MetadataReplicationBuffer>();
    std::vector<MetadataReplicationOrigin> origins;
    ASSERT_EQ(EC_OK, manager.PrepareReplicationSource(origin, buffer, origins));
    ASSERT_EQ(1, origins.size());
    EXPECT_EQ(2, origins[0].lane_count);
    CacheLocationMapVector locations(1);
    PropertyMapVector properties{{{"BP#value", "captured"}}};
    const auto result = indexer->Put(&context, {7}, locations, properties);
    ASSERT_EQ(EC_OK, result.ec);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), result.error_codes);
    ASSERT_TRUE(indexer->SyncAll());
    const auto batch = buffer->ReadAfter("instance", HashKey(7) % 2, 0, 10, 65536);
    ASSERT_EQ(MetadataReplicationReadStatus::kBatch, batch.status);
    ASSERT_EQ(1, batch.records.size());
    EXPECT_EQ("captured", batch.records[0]->mutation.Fields().at("BP#value"));
}

TEST_F(MetadataReplicationSourceTest, RequestsReleaseTheShardWhileEncodingIsBlocked) {
    auto buffer = std::make_shared<MetadataReplicationBuffer>();
    std::vector<MetadataReplicationOrigin> origins;
    ASSERT_EQ(EC_OK, manager.PrepareReplicationSource(origin, buffer, origins));
    struct Gate {
        std::mutex mutex;
        std::condition_variable changed;
        bool entered = false;
        bool released = false;
        void Release() {
            std::lock_guard lock(mutex);
            released = true;
            changed.notify_all();
        }
    };
    auto gate = std::make_shared<Gate>();
    std::future<void> request;
    struct ReleaseOnExit {
        std::shared_ptr<Gate> gate;
        ~ReleaseOnExit() { gate->Release(); }
    } release{gate};
    indexer->backend_manager_->encoding_pipeline_->SetBeforeEncodeHookForTesting([gate] {
        std::unique_lock lock(gate->mutex);
        gate->entered = true;
        gate->changed.notify_all();
        gate->changed.wait(lock, [&] { return gate->released; });
    });
    CacheLocationMapVector locations(1);
    PropertyMapVector properties{{{"BP#value", "first"}}};
    ASSERT_EQ(EC_OK, indexer->Put(&context, {7}, locations, properties).ec);
    {
        std::unique_lock lock(gate->mutex);
        ASSERT_TRUE(gate->changed.wait_for(lock, std::chrono::seconds(5), [&] { return gate->entered; }));
    }
    EXPECT_EQ(MetadataReplicationReadStatus::kWait, buffer->ReadAfter("instance", HashKey(7) % 2, 0, 10, 65536).status);
    request = std::async(std::launch::async, [&] {
        RequestContext read_context("read-during-encoding");
        CacheLocationMapVector read_locations;
        PropertyMapVector read_properties;
        const auto result = indexer->Get(&read_context, {7}, read_locations, read_properties);
        EXPECT_EQ(EC_OK, result.ec);
        ASSERT_EQ(1, read_properties.size());
        EXPECT_EQ("first", read_properties[0].at("BP#value"));
    });
    ASSERT_EQ(std::future_status::ready, request.wait_for(std::chrono::seconds(1)));
    request.get();
    gate->Release();
    ASSERT_TRUE(indexer->SyncAll());
    indexer->backend_manager_->encoding_pipeline_->SetBeforeEncodeHookForTesting({});
}

TEST_F(MetadataReplicationSourceTest, RejectsNonemptySourceRatherThanClaimingCommonBaseline) {
    CacheLocationMapVector locations(1);
    PropertyMapVector properties{{{"BP#value", "existing"}}};
    ASSERT_EQ(EC_OK, indexer->Put(&context, {7}, locations, properties).ec);
    auto buffer = std::make_shared<MetadataReplicationBuffer>();
    std::vector<MetadataReplicationOrigin> origins;
    EXPECT_EQ(EC_MISMATCH, manager.PrepareReplicationSource(origin, buffer, origins));
}

TEST_F(MetadataReplicationSourceTest, CatalogChangeInvalidatesPreviousHistory) {
    auto buffer = std::make_shared<MetadataReplicationBuffer>();
    std::vector<MetadataReplicationOrigin> origins;
    ASSERT_EQ(EC_OK, manager.PrepareReplicationSource(origin, buffer, origins));
    auto backend = std::make_shared<MetaStorageBackendConfig>("local");
    auto other = std::make_shared<MetaIndexerConfig>(1000, 4, 100, backend);
    ASSERT_EQ(EC_OK, manager.CreateMetaIndexer("another-instance", other, {}, nullptr));
    EXPECT_TRUE(buffer->Stats("instance").capture_failed);
}
} // namespace
} // namespace kv_cache_manager
