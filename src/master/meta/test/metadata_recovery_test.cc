#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <thread>
#include <unistd.h>

#include "src/master/common/unittest.h"
#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/meta/metadata_checkpoint.h"
#include "src/master/meta/metadata_recovery.h"
#include "src/master/meta/metadata_replica_store.h"
#include "src/master/meta/utils.h"

namespace kv_cache_manager {
namespace {
MetadataMutation Upsert(KeyType key, std::string value) {
    return {MetadataMutationKind::kUpsert, key, {{"BP#value", std::move(value)}}};
}

TEST(MetadataRecoveryInboxTest, ReceivesOverlapOnceWithoutClaimingApplication) {
    MetadataRecoveryInbox inbox({100}, {16, 16384});
    ASSERT_EQ(EC_OK, inbox.Push(0, 101, {Upsert(1, "first"), Upsert(1, "second")}));
    ASSERT_EQ(EC_OK, inbox.Push(0, 102, {Upsert(1, "duplicate"), Upsert(1, "third")}));
    EXPECT_EQ((std::vector<uint64_t>{103}), inbox.Received());
    EXPECT_FALSE(inbox.IsComplete());
    MetadataRecoveryInbox::Batch batch;
    ASSERT_EQ(EC_OK, inbox.Pop(batch));
    EXPECT_EQ(101, batch.first_sequence);
    ASSERT_EQ(2, batch.mutations.size());
    EXPECT_EQ("second", batch.mutations.back().Fields().at("BP#value"));
    EXPECT_EQ(EC_EXIST, inbox.Complete({102}, {102}));
    inbox.FinishBatch(batch);
    ASSERT_EQ(EC_OK, inbox.Pop(batch));
    EXPECT_EQ(103, batch.first_sequence);
    ASSERT_EQ(1, batch.mutations.size());
    EXPECT_EQ("third", batch.mutations.front().Fields().at("BP#value"));
    inbox.FinishBatch(batch);
    EXPECT_EQ(EC_TIMEOUT, inbox.Complete({103}, {104}));
    EXPECT_EQ(EC_OK, inbox.Complete({103}, {103}));
    EXPECT_EQ(EC_EXIST, inbox.Push(0, 104, {Upsert(1, "live")}));
}

TEST(MetadataRecoveryInboxTest, OverflowAndGapInvalidateRecoveryWithoutAdvancingReceived) {
    MetadataRecoveryInbox inbox({5}, {1, 16384});
    ASSERT_EQ(EC_OK, inbox.Push(0, 6, {Upsert(1, "six")}));
    EXPECT_EQ(EC_OUT_OF_LIMIT, inbox.Push(0, 7, {Upsert(1, "seven")}));
    EXPECT_EQ((std::vector<uint64_t>{6}), inbox.Received());
    EXPECT_TRUE(inbox.IsFailed());
    EXPECT_EQ(EC_MISMATCH, inbox.Complete({6}, {6}));
    MetadataRecoveryInbox gap({5}, {16, 16384});
    EXPECT_EQ(EC_MISMATCH, gap.Push(0, 7, {Upsert(1, "gap")}));
    EXPECT_EQ((std::vector<uint64_t>{5}), gap.Received());
    EXPECT_TRUE(gap.IsFailed());
}

TEST(MetadataRecoveryInboxTest, ChecksLaneAndByteLimitsBeforeTakingOwnership) {
    MetadataRecoveryInbox inbox({0, 0}, {16, 256});
    const auto wrong_lane = static_cast<uint32_t>((HashKey(1) % 2 + 1) % 2);
    EXPECT_EQ(EC_BADARGS, inbox.Push(wrong_lane, 1, {Upsert(1, "wrong-lane")}));
    EXPECT_EQ((std::vector<uint64_t>{0, 0}), inbox.Received());
    MetadataRecoveryInbox bytes({0}, {16, 256});
    EXPECT_EQ(EC_OUT_OF_LIMIT, bytes.Push(0, 1, {Upsert(1, std::string(1024, 'x'))}));
    EXPECT_EQ((std::vector<uint64_t>{0}), bytes.Received());
}

TEST(MetadataRecoveryInboxTest, HoldsBudgetUntilAnApplyingBatchIsReleased) {
    MetadataRecoveryInbox inbox({0}, {1, 16384});
    ASSERT_EQ(EC_OK, inbox.Push(0, 1, {Upsert(1, "first")}));
    MetadataRecoveryInbox::Batch batch;
    ASSERT_EQ(EC_OK, inbox.Pop(batch));
    EXPECT_EQ(EC_OUT_OF_LIMIT, inbox.Push(0, 2, {Upsert(1, "cannot-exceed-inflight-budget")}));
    inbox.Cancel();
    inbox.FinishBatch(batch);
    inbox.FinishBatch(batch);
    EXPECT_TRUE(inbox.IsFailed());
    MetadataRecoveryInbox reusable({0}, {1, 16384});
    ASSERT_EQ(EC_OK, reusable.Push(0, 1, {Upsert(1, "first")}));
    ASSERT_EQ(EC_OK, reusable.Pop(batch));
    reusable.FinishBatch(batch);
    EXPECT_EQ(EC_OK, reusable.Push(0, 2, {Upsert(1, "next")}));
}

TEST(MetadataRecoveryInboxTest, UsesConfiguredBatchLimitsIndependentlyOfRetainedMemory) {
    MetadataRecoveryInbox::Options options;
    options.max_batch_records = 8192;
    options.max_batch_bytes = 8u << 20;
    MetadataRecoveryInbox inbox({0}, options);
    std::vector<MetadataMutation> batch(4097, Upsert(1, std::string(1024, 'a')));
    EXPECT_EQ(EC_OK, inbox.Push(0, 1, batch));
    EXPECT_EQ((std::vector<uint64_t>{4097}), inbox.Received());

    options.max_batch_records = 1;
    options.max_batch_bytes = 64;
    MetadataRecoveryInbox limited({0}, options);
    EXPECT_EQ(EC_BADARGS, limited.Push(0, 1, {Upsert(1, "a"), Upsert(1, "b")}));
    EXPECT_EQ(EC_OK, limited.Push(0, 1, {Upsert(1, "a")}));
    EXPECT_EQ(EC_OUT_OF_LIMIT, limited.Push(0, 2, {Upsert(1, std::string(65, 'b'))}));
    EXPECT_EQ((std::vector<uint64_t>{1}), limited.Received());
}

class MetadataRecoveryTest : public testing::Test {
protected:
    void SetUp() override {
        static std::atomic<size_t> sequence{0};
        const auto *temporary = std::getenv("TEST_TMPDIR");
        root_ = std::string(temporary ? temporary : "/tmp") + "/metadata-recovery-" + std::to_string(getpid()) + "-" +
                std::to_string(sequence++);
        origin_ = {"column", "source", "history", "instance", "registration", "baseline", 1, 1, 1, "fingerprint"};
    }
    void TearDown() override {
        std::error_code ignored;
        std::filesystem::remove_all(root_, ignored);
    }
    MetadataReplicaStore::Options Options(const std::string &suffix = "") const {
        return {"rocksdb://" + root_ + suffix +
                    "?capacity=128&num_shard_bits=0&num_item_mutex_shard_bits=2&rocksdb_async=true",
                8};
    }
    std::shared_ptr<MetaStorageBackendConfig> Config(const std::string &suffix = "") const {
        auto config = std::make_shared<MetaStorageBackendConfig>("rocksdb");
        config->SetStorageUri(Options(suffix).storage_uri + "&async_queue_count=" + std::to_string(origin_.lane_count));
        config->SetMemoryPrimary(true);
        return config;
    }
    void
    Seed(const std::string &suffix = "", MetadataCheckpoint *checkpoint = nullptr, const KeyVector &keys = {1, 2}) {
        MetaRocksBackend rocks;
        ASSERT_EQ(EC_OK, rocks.Init("instance", Config(suffix)));
        ASSERT_EQ(EC_OK, rocks.Open());
        ASSERT_EQ(EC_OK, rocks.InitializeReplication(origin_.history_id));
        ASSERT_EQ(EC_OK, rocks.SubmitRecoveryOrigin(origin_));
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
                  rocks.Put(nullptr, keys, {{}, {}}, {{{"BP#value", "baseline"}}, {{"BP#value", "second"}}}));
        ASSERT_TRUE(rocks.SyncAll());
        if (checkpoint) {
            ASSERT_EQ(EC_OK, rocks.CreateCheckpoint(root_ + "/checkpoint" + suffix, *checkpoint));
        }
    }
    std::string Property(MetadataReplicaStore &store, KeyType key) {
        CacheLocationMapVector locations;
        PropertyMapVector properties;
        const auto ec = store.Get("instance", {key}, locations, properties);
        EXPECT_EQ(EC_OK, ec);
        return ec == EC_OK ? properties[0].at("BP#value") : "";
    }
    std::string root_;
    MetadataReplicationOrigin origin_;
};

TEST_F(MetadataRecoveryTest, LocalBaselineThenQueuedChangesAndLiveUpdatesUseTheSameRuntime) {
    Seed();
    MetadataReplicaStore store(Options());
    MetadataReplicationOrigin stored;
    ASSERT_EQ(EC_OK, store.ReadLocalOrigin("instance", stored));
    EXPECT_EQ(origin_.history_id, stored.history_id);
    ASSERT_EQ(EC_OK, store.BeginRecovery(origin_, {100}, "token"));
    ASSERT_EQ(
        EC_OK,
        store.ReceiveRecoveryBatch("instance", "token", 0, 101, {Upsert(1, "intermediate"), Upsert(1, "latest")}));
    auto progress = store.GetRecoveryProgress("instance", "token");
    EXPECT_EQ((std::vector<uint64_t>{102}), progress.received);
    EXPECT_EQ((std::vector<uint64_t>{0}), progress.memory);
    EXPECT_FALSE(progress.baseline_loaded);
    std::vector<MetadataReplicationOrigin> origins;
    EXPECT_EQ(EC_MISMATCH, store.GetHotOrigins(origins));
    MetadataStoreRuntime denied;
    EXPECT_EQ(EC_MISMATCH, store.TakeHotRuntime("instance", denied));
    ASSERT_EQ(EC_OK, store.LoadRecoveryBaseline("instance", "token"));
    EXPECT_EQ((std::vector<uint64_t>{100}), store.GetRecoveryProgress("instance", "token").memory);
    ASSERT_EQ(EC_OK, store.CompleteRecovery("instance", "token", {102}));
    EXPECT_EQ("latest", Property(store, 1));
    EXPECT_EQ("second", Property(store, 2));
    ASSERT_EQ(EC_OK, store.ReceiveRecoveryBatch("instance", "token", 0, 103, {Upsert(1, "live")}));
    EXPECT_EQ("live", Property(store, 1));
    progress = store.GetRecoveryProgress("instance", "token");
    EXPECT_TRUE(progress.complete);
    EXPECT_EQ((std::vector<uint64_t>{103}), progress.memory);
    EXPECT_EQ(progress.memory, progress.received);
    ASSERT_EQ(EC_OK, store.GetHotOrigins(origins));
    MetadataStoreRuntime runtime;
    ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
    EXPECT_EQ(2, runtime.key_count);
    EXPECT_EQ(0, runtime.location_count);
    EXPECT_EQ((std::vector<uint64_t>{103}), runtime.memory_progress);
    EXPECT_EQ((std::vector<uint64_t>{0}), runtime.durable_progress);
}

TEST_F(MetadataRecoveryTest, DifferentLocalHistoryCanFallBackToAuthenticatedRemoteCheckpoint) {
    auto previous = origin_;
    origin_.history_id = "old-history";
    Seed();
    origin_ = previous;
    MetadataCheckpoint checkpoint;
    Seed("/source", &checkpoint);
    MetadataReplicaStore store(Options());
    ASSERT_EQ(EC_OK, store.BeginRecovery(origin_, {5}, "token"));
    ASSERT_EQ(EC_OK, store.ReceiveRecoveryBatch("instance", "token", 0, 6, {Upsert(1, "after-snapshot")}));
    EXPECT_EQ(EC_MISMATCH, store.LoadRecoveryBaseline("instance", "token"));
    EXPECT_FALSE(store.GetRecoveryProgress("instance", "token").failed);
    ASSERT_EQ(EC_OK, store.LoadRecoveryBaseline("instance", "token", &checkpoint));
    ASSERT_EQ(EC_OK, store.CompleteRecovery("instance", "token", {6}));
    EXPECT_EQ("after-snapshot", Property(store, 1));
}

TEST_F(MetadataRecoveryTest, ResumeChecksPreviousCopyBeforeRebindingLocalDisk) {
    origin_.local_copy_id = "previous";
    Seed();
    origin_.local_copy_id = "new";
    MetadataReplicaStore store(Options());
    ASSERT_EQ(EC_OK, store.BeginRecovery(origin_, {5}, "token"));
    const std::string stale = "stale";
    EXPECT_EQ(EC_MISMATCH, store.LoadRecoveryBaseline("instance", "token", nullptr, &stale));
    EXPECT_FALSE(store.GetRecoveryProgress("instance", "token").baseline_loaded);
    const std::string previous = "previous";
    ASSERT_EQ(EC_OK, store.LoadRecoveryBaseline("instance", "token", nullptr, &previous));
    ASSERT_EQ(EC_OK, store.CompleteRecovery("instance", "token", {5}));
    EXPECT_EQ("baseline", Property(store, 1));
}

TEST_F(MetadataRecoveryTest, EmptyDirectoryIsNotALocalRecoveryBaseline) {
    MetadataReplicaStore store(Options());
    MetadataReplicationOrigin origin;
    EXPECT_EQ(EC_NOENT, store.ReadLocalOrigin("instance", origin));
    EXPECT_FALSE(std::filesystem::exists(root_));
    ASSERT_EQ(EC_OK, store.BeginRecovery(origin_, {0}, "token"));
    EXPECT_EQ(EC_NOENT, store.LoadRecoveryBaseline("instance", "token"));
    EXPECT_FALSE(store.GetRecoveryProgress("instance", "token").baseline_loaded);
    std::vector<MetadataReplicationOrigin> origins;
    EXPECT_EQ(EC_MISMATCH, store.GetHotOrigins(origins));
}

TEST_F(MetadataRecoveryTest, ExplicitValidEmptyDiskBaselineCanRecover) {
    {
        MetaRocksBackend rocks;
        ASSERT_EQ(EC_OK, rocks.Init("instance", Config()));
        ASSERT_EQ(EC_OK, rocks.Open());
        ASSERT_EQ(EC_OK, rocks.InitializeReplication(origin_.history_id));
        ASSERT_EQ(EC_OK, rocks.SubmitRecoveryOrigin(origin_));
        ASSERT_TRUE(rocks.SyncAll());
    }
    MetadataReplicaStore store(Options());
    ASSERT_EQ(EC_OK, store.BeginRecovery(origin_, {0}, "token"));
    ASSERT_EQ(EC_OK, store.LoadRecoveryBaseline("instance", "token"));
    ASSERT_EQ(EC_OK, store.CompleteRecovery("instance", "token", {0}));
    MetadataStoreRuntime runtime;
    ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
    EXPECT_NE(nullptr, runtime.local);
    EXPECT_EQ(0, runtime.key_count);
}

TEST_F(MetadataRecoveryTest, CannotCompleteBeforeTargetAndDoesNotApplyDuplicateChangesTwice) {
    Seed();
    MetadataReplicaStore store(Options());
    ASSERT_EQ(EC_OK, store.BeginRecovery(origin_, {10}, "token"));
    ASSERT_EQ(EC_OK, store.LoadRecoveryBaseline("instance", "token"));
    EXPECT_EQ(EC_TIMEOUT, store.CompleteRecovery("instance", "token", {12}));
    ASSERT_EQ(EC_OK,
              store.ReceiveRecoveryBatch(
                  "instance", "token", 0, 11, {{MetadataMutationKind::kDelete, 2}, Upsert(3, "created")}));
    ASSERT_EQ(EC_OK,
              store.ReceiveRecoveryBatch(
                  "instance", "token", 0, 11, {{MetadataMutationKind::kDelete, 2}, Upsert(3, "duplicate")}));
    ASSERT_EQ(EC_OK, store.CompleteRecovery("instance", "token", {12}));
    EXPECT_EQ("created", Property(store, 3));
    MetadataStoreRuntime runtime;
    ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
    EXPECT_EQ(2, runtime.key_count);
}

TEST_F(MetadataRecoveryTest, RebuildsCountsAndMaintainsIndependentLaneStartPositions) {
    origin_.lane_count = 2;
    KeyType lane_zero = 0;
    while (HashKey(lane_zero) % 2 != 0) {
        ++lane_zero;
    }
    KeyType lane_one = 0;
    while (HashKey(lane_one) % 2 != 1) {
        ++lane_one;
    }
    Seed("", nullptr, {lane_zero, lane_one});
    MetadataReplicaStore store(Options());
    ASSERT_EQ(EC_OK, store.BeginRecovery(origin_, {20, 10}, "token"));
    ASSERT_EQ(EC_OK, store.ReceiveRecoveryBatch("instance", "token", 0, 21, {Upsert(lane_zero, "even")}));
    ASSERT_EQ(EC_OK, store.ReceiveRecoveryBatch("instance", "token", 1, 11, {Upsert(lane_one, "odd")}));
    ASSERT_EQ(EC_OK, store.LoadRecoveryBaseline("instance", "token"));
    EXPECT_EQ(EC_TIMEOUT, store.CompleteRecovery("instance", "token", {22, 11}));
    ASSERT_EQ(EC_OK,
              store.ReceiveRecoveryBatch("instance", "token", 0, 22, {{MetadataMutationKind::kDelete, lane_zero}}));
    ASSERT_EQ(EC_OK, store.CompleteRecovery("instance", "token", {22, 11}));
    EXPECT_EQ("odd", Property(store, lane_one));
    MetadataStoreRuntime runtime;
    ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
    EXPECT_EQ(1, runtime.key_count);
    EXPECT_EQ((std::vector<uint64_t>{22, 11}), runtime.memory_progress);
}

TEST_F(MetadataRecoveryTest, OldTokensAndCancelledRecoveryCannotPublishAHotRuntime) {
    Seed();
    MetadataReplicaStore store(Options());
    ASSERT_EQ(EC_OK, store.BeginRecovery(origin_, {10}, "old"));
    store.CancelRecovery("instance", "wrong-token");
    EXPECT_FALSE(store.GetRecoveryProgress("instance", "old").failed);
    store.CancelRecovery("instance", "old");
    EXPECT_EQ(EC_MISMATCH, store.ReceiveRecoveryBatch("instance", "old", 0, 11, {Upsert(1, "old")}));
    ASSERT_EQ(EC_OK, store.BeginRecovery(origin_, {20}, "new"));
    EXPECT_EQ(EC_MISMATCH, store.LoadRecoveryBaseline("instance", "old"));
    ASSERT_EQ(EC_OK, store.LoadRecoveryBaseline("instance", "new"));
    ASSERT_EQ(EC_OK, store.CompleteRecovery("instance", "new", {20}));
    EXPECT_EQ(EC_MISMATCH, store.ReceiveRecoveryBatch("instance", "old", 0, 21, {Upsert(1, "old")}));
    EXPECT_EQ("baseline", Property(store, 1));
}

TEST_F(MetadataRecoveryTest, ResetAfterTransferAllowsAnotherRecoveryWithoutStoppingTheStore) {
    Seed();
    MetadataReplicaStore store(Options());
    ASSERT_EQ(EC_OK, store.BeginRecovery(origin_, {0}, "first"));
    ASSERT_EQ(EC_OK, store.LoadRecoveryBaseline("instance", "first"));
    ASSERT_EQ(EC_OK, store.CompleteRecovery("instance", "first", {0}));
    {
        MetadataStoreRuntime runtime;
        ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
    }
    store.ResetForRecovery();
    ASSERT_EQ(EC_OK, store.BeginRecovery(origin_, {0}, "second"));
    ASSERT_EQ(EC_OK, store.LoadRecoveryBaseline("instance", "second"));
    ASSERT_EQ(EC_OK, store.CompleteRecovery("instance", "second", {0}));
    EXPECT_EQ("baseline", Property(store, 1));
}

TEST_F(MetadataRecoveryTest, RecalculatesLocationUsageFromTheBaselineAndReplay) {
    const auto location = [](const std::string &id, uint64_t size) -> CacheLocationConstPtr {
        auto value = std::make_shared<CacheLocation>();
        value->set_id(id);
        value->set_type(DataStorageType::DATA_STORAGE_TYPE_DUMMY);
        value->set_status(CLS_SERVING);
        value->set_spec_size(1);
        value->push_location_spec(LocationSpec("spec", "dummy://file?size=" + std::to_string(size)));
        return value;
    };
    {
        MetaRocksBackend rocks;
        ASSERT_EQ(EC_OK, rocks.Init("instance", Config()));
        ASSERT_EQ(EC_OK, rocks.Open());
        ASSERT_EQ(EC_OK, rocks.InitializeReplication(origin_.history_id));
        ASSERT_EQ(EC_OK, rocks.SubmitRecoveryOrigin(origin_));
        ASSERT_EQ(
            (std::vector<ErrorCode>{EC_OK, EC_OK}),
            rocks.Put(
                nullptr, {1, 2}, {{{"first", location("first", 30)}}, {{"second", location("second", 20)}}}, {{}, {}}));
        ASSERT_TRUE(rocks.SyncAll());
    }
    MetadataReplicaStore store(Options());
    ASSERT_EQ(EC_OK, store.BeginRecovery(origin_, {10}, "token"));
    RedisLocationCodec codec;
    const std::vector<MetadataMutation> mutations{
        {MetadataMutationKind::kDeleteLocations, 1, {}, {"L#first"}},
        {MetadataMutationKind::kUpsert, 2, codec.SerializeToFieldMap({{"second", location("second", 40)}}, {})},
        {MetadataMutationKind::kUpsert, 3, codec.SerializeToFieldMap({{"third", location("third", 50)}}, {})},
        {MetadataMutationKind::kDelete, 1}};
    ASSERT_EQ(EC_OK, store.ReceiveRecoveryBatch("instance", "token", 0, 11, mutations));
    ASSERT_EQ(EC_OK, store.LoadRecoveryBaseline("instance", "token"));
    ASSERT_EQ(EC_OK, store.CompleteRecovery("instance", "token", {14}));
    MetadataStoreRuntime runtime;
    ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
    EXPECT_EQ(2, runtime.key_count);
    EXPECT_EQ(2, runtime.location_count);
    EXPECT_EQ(90, runtime.storage_usage_by_type[ToIndex(DataStorageType::DATA_STORAGE_TYPE_DUMMY)]);
}

TEST_F(MetadataRecoveryTest, ConcurrentEmptyOpenAndRecoveryReplacementDoNotInvertLifecycleLocks) {
    MetadataReplicaStore store(Options());
    ASSERT_EQ(EC_OK, store.BeginRecovery(origin_, {0}, "0"));
    std::atomic<bool> finished{false};
    std::atomic<size_t> unexpected{0};
    std::thread opener([&] {
        while (!finished.load()) {
            const auto ec = store.OpenInstance(origin_);
            if (ec != EC_MISMATCH) {
                ++unexpected;
            }
        }
    });
    for (size_t i = 1; i <= 1000; ++i) {
        store.CancelRecovery("instance", std::to_string(i - 1));
        const auto ec = store.BeginRecovery(origin_, {0}, std::to_string(i));
        if (ec != EC_OK) {
            ++unexpected;
            break;
        }
    }
    finished.store(true);
    opener.join();
    EXPECT_EQ(0, unexpected.load());
    std::vector<MetadataReplicationOrigin> origins;
    EXPECT_EQ(EC_MISMATCH, store.GetHotOrigins(origins));
}

TEST_F(MetadataRecoveryTest, ReceivingDuringHandoffEndsWithActualMemoryProgress) {
    Seed();
    MetadataReplicaStore store(Options());
    ASSERT_EQ(EC_OK, store.BeginRecovery(origin_, {0}, "token"));
    ASSERT_EQ(EC_OK, store.LoadRecoveryBaseline("instance", "token"));
    std::atomic<bool> success{true};
    std::thread receiver([&] {
        for (uint64_t sequence = 1; sequence <= 500; ++sequence) {
            if (store.ReceiveRecoveryBatch("instance", "token", 0, sequence, {Upsert(1, std::to_string(sequence))}) !=
                EC_OK) {
                success.store(false);
                break;
            }
        }
    });
    ErrorCode ec = EC_TIMEOUT;
    for (size_t attempt = 0; attempt < 10000 && ec == EC_TIMEOUT; ++attempt) {
        ec = store.CompleteRecovery("instance", "token", {20});
        if (ec == EC_TIMEOUT) {
            std::this_thread::yield();
        }
    }
    receiver.join();
    ASSERT_TRUE(success.load());
    if (ec == EC_TIMEOUT) {
        ec = store.CompleteRecovery("instance", "token", {20});
    }
    ASSERT_EQ(EC_OK, ec);
    const auto progress = store.GetRecoveryProgress("instance", "token");
    EXPECT_TRUE(progress.complete);
    EXPECT_EQ((std::vector<uint64_t>{500}), progress.memory);
    EXPECT_EQ(progress.memory, progress.received);
    EXPECT_EQ("500", Property(store, 1));
}

} // namespace
} // namespace kv_cache_manager
