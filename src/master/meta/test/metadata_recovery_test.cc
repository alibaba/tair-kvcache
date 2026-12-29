#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <thread>
#include <unistd.h>
#include <utility>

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

TEST(MetadataRecoveryInboxTest, SpillBlocksPreserveLaneOrderAndDoNotMakeQDurable) {
    auto options = MetadataRecoveryInbox::Options::ForByteBudget(64u << 20);
    options.spill_bytes = 8u << 20;
    options.spill_directory = std::filesystem::temp_directory_path().string();
    MetadataRecoveryInbox inbox({5}, options);
    const std::string data(16000, '\0');
    for (int i = 0; i < 160; ++i) {
        auto put = Upsert(i, data + std::to_string(i));
        put.erase_fields = {"a", std::string("x\0y", 3)};
        ASSERT_EQ(EC_OK, inbox.Push(0, 6 + i, {put}));
        ASSERT_EQ(EC_OK, inbox.Push(0, 6 + i, {Upsert(i, "overlap")}));
    }
    ASSERT_GT(inbox.GetStats().written, 0u);
    EXPECT_EQ(EC_EXIST, inbox.Complete({165}, {165}));
    for (int i = 0; i < 160;) {
        MetadataRecoveryInbox::ReplayGroup group;
        ASSERT_EQ(EC_OK, inbox.PopGroup(group, 13));
        ASSERT_FALSE(group.batches.empty());
        for (auto &batch : group.batches) {
            ASSERT_EQ(6 + i, batch.first_sequence);
            ASSERT_EQ(1u, batch.mutations.size());
            const auto &item = batch.mutations.front();
            EXPECT_EQ(i, item.key);
            EXPECT_EQ(data + std::to_string(i), item.Fields().at("BP#value"));
            EXPECT_EQ(std::string("x\0y", 3), item.EraseFields().at(1));
            ++i;
        }
        inbox.FinishGroup(group);
    }
    ASSERT_EQ(0u, inbox.GetStats().records);
    EXPECT_EQ(EC_TIMEOUT, inbox.Complete({164}, {165}));
    EXPECT_EQ(EC_OK, inbox.Complete({165}, {165}));
}
TEST(MetadataRecoveryInboxTest, FailedSpillNeverAcknowledgesOrLeasesMissingData) {
    auto options = MetadataRecoveryInbox::Options::ForByteBudget(64u << 20);
    options.spill_bytes = 1;
    options.spill_directory = std::filesystem::temp_directory_path().string();
    MetadataRecoveryInbox inbox({1}, options);
    EXPECT_EQ(EC_OUT_OF_LIMIT, inbox.Push(0, 2, {Upsert(42, std::string(1u << 20, 'x'))}));
    EXPECT_EQ(1u, inbox.Received()[0]);
    MetadataRecoveryInbox::Batch batch;
    EXPECT_EQ(EC_MISMATCH, inbox.Pop(batch));
    EXPECT_EQ(EC_MISMATCH, inbox.Complete({1}, {1}));
}

TEST(MetadataRecoveryInboxTest, ScalesRecordGuardOnlyForExtraConfiguredMemory) {
    using Options = MetadataRecoveryInbox::Options;
    const Options defaults;
    EXPECT_EQ(1024000u, Options::ForByteBudget(256u << 20).max_records);
    EXPECT_EQ(1024000u, Options::ForByteBudget(defaults.max_bytes + 1023).max_records);
    EXPECT_EQ(1024001u, Options::ForByteBudget(defaults.max_bytes + 1024).max_records);
    if constexpr (sizeof(size_t) >= 8) {
        const auto large = Options::ForByteBudget(12ull << 30);
        EXPECT_EQ(12ull << 30, large.max_bytes);
        EXPECT_EQ(13344768u, large.max_records);
        EXPECT_EQ(defaults.max_batch_bytes, large.max_batch_bytes);
        EXPECT_EQ(defaults.max_batch_records, large.max_batch_records);
    }
    const auto largest = Options::ForByteBudget(std::numeric_limits<size_t>::max());
    EXPECT_GT(largest.max_records, defaults.max_records);
    EXPECT_LT(largest.max_records, largest.max_bytes / 512);
}

TEST(MetadataRecoveryInboxTest, ByteBudgetAndExplicitRecordLimitStillIncludeInFlightChanges) {
    auto options = MetadataRecoveryInbox::Options::ForByteBudget(2048);
    EXPECT_EQ(1024000u, options.max_records);
    MetadataRecoveryInbox small({0}, options);
    ASSERT_EQ(EC_OK, small.Push(0, 1, {Upsert(1, std::string(1024, 'a'))}));
    MetadataRecoveryInbox::Batch active;
    ASSERT_EQ(EC_OK, small.Pop(active));
    EXPECT_EQ(EC_OUT_OF_LIMIT, small.Push(0, 2, {Upsert(2, std::string(1024, 'b'))}));
    EXPECT_EQ((std::vector<uint64_t>{1}), small.Received());
    EXPECT_TRUE(small.IsFailed());
    small.FinishBatch(active);

    options = MetadataRecoveryInbox::Options::ForByteBudget(512u << 20);
    options.max_records = 1;
    MetadataRecoveryInbox capped({0}, options);
    ASSERT_EQ(EC_OK, capped.Push(0, 1, {Upsert(1, "first")}));
    ASSERT_EQ(EC_OK, capped.Pop(active));
    EXPECT_EQ(EC_OUT_OF_LIMIT, capped.Push(0, 2, {Upsert(2, "second")}));
    EXPECT_EQ((std::vector<uint64_t>{1}), capped.Received());
    EXPECT_TRUE(capped.IsFailed());
    capped.FinishBatch(active);
}

TEST(MetadataRecoveryInboxTest, ReplayGroupsKeepLaneOrderAndWholeBatches) {
    MetadataRecoveryInbox inbox({0, 0}, {});
    MetadataRecoveryInbox::ReplayGroup group;
    EXPECT_EQ(EC_BADARGS, inbox.PopGroup(group, 0));
    EXPECT_EQ(EC_NOENT, inbox.PopGroup(group, 1));
    inbox.FinishGroup(group);
    KeyType a = 1, b = 2;
    while (HashKey(a) % 2 == HashKey(b) % 2) {
        ++b;
    }
    const uint32_t first = HashKey(a) % 2, second = 1 - first;
    ASSERT_EQ(EC_OK, inbox.Push(first, 1, {Upsert(a, "one")}));
    ASSERT_EQ(EC_OK, inbox.Push(second, 1, {Upsert(b, "two")}));
    ASSERT_EQ(EC_OK, inbox.Push(first, 2, {Upsert(a, "three"), Upsert(a, "four")}));
    group.batches.emplace_back();
    EXPECT_EQ(EC_EXIST, inbox.PopGroup(group, 3));
    group.batches.clear();
    ASSERT_EQ(EC_OK, inbox.PopGroup(group, 3));
    ASSERT_EQ(2u, group.batches.size());
    EXPECT_NE(0u, group.lease);
    EXPECT_EQ(first, group.batches[0].lane_id);
    EXPECT_EQ(second, group.batches[1].lane_id);
    EXPECT_EQ(0u, group.batches[0].lease);
    MetadataRecoveryInbox::Batch batch;
    EXPECT_EQ(EC_EXIST, inbox.Pop(batch));
    inbox.FinishGroup(group);
    EXPECT_TRUE(group.batches.empty());
    EXPECT_EQ(0u, group.lease);
    ASSERT_EQ(EC_OK, inbox.PopGroup(group, 1));
    ASSERT_EQ(1u, group.batches.size());
    EXPECT_EQ(2u, group.batches[0].first_sequence);
    EXPECT_EQ(2u, group.batches[0].mutations.size());
    EXPECT_EQ(EC_EXIST, inbox.Complete(inbox.Received(), {0, 0}));
    inbox.FinishGroup(group);
    EXPECT_EQ(EC_OK, inbox.Complete(inbox.Received(), {0, 0}));
}

TEST(MetadataRecoveryInboxTest, CapsReplayGroupsByBatchCountAndChargedBytes) {
    MetadataRecoveryInbox inbox({0}, {});
    for (size_t i = 1; i <= 129; ++i) {
        ASSERT_EQ(EC_OK, inbox.Push(0, i, {Upsert(1, "tiny")}));
    }
    MetadataRecoveryInbox::ReplayGroup group;
    ASSERT_EQ(EC_OK, inbox.PopGroup(group, 256));
    ASSERT_EQ(128u, group.batches.size());
    for (size_t i = 0; i < group.batches.size(); ++i) {
        EXPECT_EQ(i + 1, group.batches[i].first_sequence);
    }
    inbox.FinishGroup(group);
    // Small wire payloads retain large buffers. The second 8 MiB field plus overhead
    // cannot fit in the first group. The 16 MiB field must make progress by itself.
    for (size_t i = 130; i <= 132; ++i) {
        std::vector<MetadataMutation> mutations{Upsert(1, "small")};
        mutations.front().fields.at("BP#value").reserve((i == 132 ? 16u : 8u) << 20);
        ASSERT_EQ(EC_OK, inbox.Push(0, i, std::move(mutations)));
    }
    ASSERT_EQ(EC_OK, inbox.Push(0, 133, {Upsert(1, "tail")}));
    ASSERT_EQ(EC_OK, inbox.PopGroup(group, 256));
    ASSERT_EQ(2u, group.batches.size());
    EXPECT_EQ(129u, group.batches.front().first_sequence);
    EXPECT_EQ(130u, group.batches.back().first_sequence);
    inbox.FinishGroup(group);
    for (size_t i = 131; i <= 133; ++i) {
        ASSERT_EQ(EC_OK, inbox.PopGroup(group, 256));
        ASSERT_EQ(1u, group.batches.size());
        EXPECT_EQ(i, group.batches.front().first_sequence);
        inbox.FinishGroup(group);
    }
    EXPECT_EQ(EC_NOENT, inbox.PopGroup(group, 256));
}

TEST(MetadataRecoveryInboxTest, ActiveReplayGroupRemainsChargedThroughMovesAndCancellation) {
    for (const bool byte_limit : {false, true}) {
        MetadataRecoveryInbox inbox({0}, {byte_limit ? 8u : 2u, byte_limit ? 4096u : 16384u});
        ASSERT_EQ(EC_OK, inbox.Push(0, 1, {Upsert(1, std::string(1024, 'a'))}));
        ASSERT_EQ(EC_OK, inbox.Push(0, 2, {Upsert(2, std::string(1024, 'b'))}));
        MetadataRecoveryInbox::ReplayGroup group;
        ASSERT_EQ(EC_OK, inbox.PopGroup(group, 2));
        ASSERT_EQ(2u, group.batches.size());
        group.batches.clear();
        EXPECT_EQ(EC_OUT_OF_LIMIT, inbox.Push(0, 3, {Upsert(3, std::string(2048, 'c'))}));
        EXPECT_EQ((std::vector<uint64_t>{2}), inbox.Received());
        inbox.Cancel();
        inbox.FinishGroup(group);
        inbox.FinishGroup(group);
        EXPECT_EQ(EC_MISMATCH, inbox.PopGroup(group, 1));
        EXPECT_EQ(EC_MISMATCH, inbox.Complete({2}, {2}));
    }
}

TEST(MetadataRecoveryInboxTest, ConcurrentGroupAndSinglePopShareOneLease) {
    MetadataRecoveryInbox inbox({0}, {2, 16384});
    ASSERT_EQ(EC_OK, inbox.Push(0, 1, {Upsert(1, "first")}));
    ASSERT_EQ(EC_OK, inbox.Push(0, 2, {Upsert(2, "second")}));
    MetadataRecoveryInbox::ReplayGroup group;
    MetadataRecoveryInbox::Batch batch;
    ErrorCode single = EC_ERROR;
    std::thread other([&] { single = inbox.Pop(batch); });
    const auto grouped = inbox.PopGroup(group, 1);
    other.join();
    ASSERT_TRUE((single == EC_OK && grouped == EC_EXIST) || (single == EC_EXIST && grouped == EC_OK));
    inbox.FinishGroup(group);
    inbox.FinishBatch(batch);
    ASSERT_EQ(EC_OK, inbox.Push(0, 3, {Upsert(3, "third")}));
    ASSERT_EQ(EC_OK, inbox.PopGroup(group, 2));
    ASSERT_EQ(2u, group.batches.size());
    EXPECT_EQ(2u, group.batches.front().first_sequence);
    EXPECT_EQ(3u, group.batches.back().first_sequence);
    std::thread cancel([&] { inbox.Cancel(); });
    inbox.FinishGroup(group);
    cancel.join();
    EXPECT_TRUE(inbox.IsFailed());
    EXPECT_EQ(EC_MISMATCH, inbox.Pop(batch));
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

TEST(MetadataRecoveryInboxTest, TransfersDecodedFieldsAndPreservesLiveBatchAfterHandoff) {
    MetadataRecoveryInbox inbox({0}, {2, 16384});
    std::vector<MetadataMutation> mutations{Upsert(1, std::string(512, 'a'))};
    const auto *value = &mutations.front().Fields().at("BP#value");
    ASSERT_EQ(EC_OK, inbox.Push(0, 1, std::move(mutations)));
    MetadataRecoveryInbox::Batch batch;
    ASSERT_EQ(EC_OK, inbox.Pop(batch));
    ASSERT_EQ(1u, batch.mutations.size());
    EXPECT_EQ(value, &batch.mutations.front().Fields().at("BP#value"));
    inbox.FinishBatch(batch);
    ASSERT_EQ(EC_OK, inbox.Complete({1}, {1}));

    std::vector<MetadataMutation> live{Upsert(1, "live")};
    ASSERT_EQ(EC_EXIST, inbox.Push(0, 2, std::move(live)));
    ASSERT_EQ(1u, live.size());
    EXPECT_EQ("live", live.front().Fields().at("BP#value"));
}

TEST(MetadataRecoveryInboxTest, ChargesTransferredFieldCapacityButNotSkippedRecords) {
    MetadataRecoveryInbox inbox({1}, {1, 1024});
    std::vector<MetadataMutation> overlap{Upsert(1, std::string(4096, 'a')), Upsert(2, "new")};
    ASSERT_EQ(EC_OK, inbox.Push(0, 1, std::move(overlap)));
    MetadataRecoveryInbox::Batch batch;
    ASSERT_EQ(EC_OK, inbox.Pop(batch));
    ASSERT_EQ(1u, batch.mutations.size());
    EXPECT_EQ(2u, batch.first_sequence);
    EXPECT_EQ("new", batch.mutations.front().Fields().at("BP#value"));
    inbox.FinishBatch(batch);

    std::vector<MetadataMutation> reserved{Upsert(3, "small")};
    reserved.front().fields.at("BP#value").reserve(4096);
    EXPECT_EQ(EC_OUT_OF_LIMIT, inbox.Push(0, 3, std::move(reserved)));
    EXPECT_EQ((std::vector<uint64_t>{2}), inbox.Received());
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
    EXPECT_EQ(EC_OK, inbox.Push(0, 1, std::move(batch)));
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
    progress = store.GetRecoveryProgress("instance", "token");
    EXPECT_EQ((std::vector<uint64_t>{100}), progress.memory);
    EXPECT_EQ(2u, progress.scanned_keys);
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

TEST_F(MetadataRecoveryTest, PersistsOnlyNewRecordsAcrossQueuedAndLiveRecoveryBatches) {
    Seed();
    MetadataReplicaStore store(Options());
    ASSERT_EQ(EC_OK, store.BeginRecovery(origin_, {0}, "token"));
    ASSERT_EQ(EC_OK, store.ReceiveRecoveryBatch("instance", "token", 0, 1, {Upsert(1, "queued")}));
    ASSERT_EQ(EC_OK, store.LoadRecoveryBaseline("instance", "token"));
    ASSERT_EQ(EC_OK, store.CompleteRecovery("instance", "token", {1}));
    std::vector<MetadataMutation> overlap{Upsert(1, "duplicate"), Upsert(2, "live")};
    ASSERT_EQ(EC_OK, store.ReceiveRecoveryBatch("instance", "token", 0, 1, std::move(overlap)));
    EXPECT_EQ("queued", Property(store, 1));
    EXPECT_EQ("live", Property(store, 2));

    MetadataStoreRuntime runtime;
    ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
    ASSERT_NE(nullptr, runtime.rocks);
    ASSERT_TRUE(runtime.rocks->SyncAll());
    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
              runtime.rocks->GetProperties(nullptr, {1, 2}, {"BP#value"}, properties));
    EXPECT_EQ("queued", properties[0].at("BP#value"));
    EXPECT_EQ("live", properties[1].at("BP#value"));
    std::string history;
    uint64_t durable = 0;
    ASSERT_EQ(EC_OK, runtime.rocks->GetReplicationProgress(0, history, durable));
    EXPECT_EQ(2u, durable);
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
