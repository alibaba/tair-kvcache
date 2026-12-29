#include <atomic>
#include <filesystem>
#include <fstream>
#include <future>
#include <rocksdb/env.h>
#include <rocksdb/perf_context.h>
#include <thread>
#include <unistd.h>

#include "src/master/common/unittest.h"
#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/meta/meta_rocks_backend.h"
#include "src/master/meta/metadata_replica_store.h"
#include "src/master/meta/utils.h"

namespace kv_cache_manager {
namespace {
class MetadataReplicaStoreTest : public testing::Test {
protected:
    static void SetUpTestSuite() {
        (void)rocksdb::get_perf_context();
        (void)rocksdb::Env::Default();
    }
    void SetUp() override {
        static std::atomic<size_t> next{0};
        const auto *tmp = std::getenv("TEST_TMPDIR");
        root = std::string(tmp ? tmp : "/tmp") + "/metadata-replica-" + std::to_string(getpid()) + "-" +
               std::to_string(next++);
        origin.group_id = "column";
        origin.source_id = "source-process";
        origin.history_id = "history";
        origin.instance_id = "instance";
        origin.instance_generation = "registration";
        origin.baseline_id = "empty-baseline";
        origin.leader_epoch = 1;
    }
    void TearDown() override {
        std::error_code ignored;
        std::filesystem::remove_all(root, ignored);
    }
    MetadataReplicaStore::Options Options() const {
        return {"rocksdb://" + root + "?capacity=16&num_shard_bits=0&num_item_mutex_shard_bits=2", 8};
    }
    std::shared_ptr<MetaStorageBackendConfig> Config() const {
        auto config = std::make_shared<MetaStorageBackendConfig>("rocksdb");
        config->SetStorageUri(Options().storage_uri + "&async_queue_count=" + std::to_string(origin.lane_count));
        return config;
    }
    static bool WaitDurable(MetadataReplicaStore &store, const std::vector<uint64_t> &expected) {
        for (size_t i = 0; i < 5000; ++i) {
            if (store.GetProgress("instance").second == expected) {
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return false;
    }
    static MetadataMutation Upsert(KeyType key, std::string value) {
        return {MetadataMutationKind::kUpsert, key, {{"BP#value", std::move(value)}}, {}};
    }
    KeyType KeyForLane(uint32_t lane) const {
        KeyType key = 0;
        while (HashKey(key) % origin.lane_count != lane) {
            ++key;
        }
        return key;
    }
    std::string root;
    MetadataReplicationOrigin origin;
};

TEST_F(MetadataReplicaStoreTest, StandbyReadsRejectUnloadedRecoveryAndRetiredStores) {
    MetadataReplicaStore store(Options());
    CompactLocationsPerKey locations;
    std::vector<ErrorCode> errors;
    origin.registration_fingerprint = "registered";
    ASSERT_EQ(EC_OK, store.BeginRecovery(origin, {0}, "token"));
    ASSERT_EQ(EC_OK, store.ReceiveRecoveryBatch("instance", "token", 0, 1, {Upsert(7, "queued")}));
    EXPECT_EQ(EC_SERVICE_NOT_LEADER, store.ReadLocations("instance", {7}, locations, errors));
    store.ResetForRecovery();
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 1, {Upsert(7, "live")}));
    ASSERT_EQ(EC_OK, store.ReadLocations("instance", {7, 8, 7}, locations, errors));
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT, EC_OK}), errors);
    EXPECT_TRUE(locations.IsValid(3));
    store.ResetForRecovery();
    EXPECT_EQ(EC_SERVICE_NOT_LEADER, store.ReadLocations("instance", {7}, locations, errors));
}

TEST_F(MetadataReplicaStoreTest, DiscardRetiredPreservesTheOtherHotRuntimeAndItsProgress) {
    MetadataReplicaStore store(Options());
    auto removed = origin;
    removed.instance_id = "old";
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    ASSERT_EQ(EC_OK, store.OpenInstance(removed));
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 1, {Upsert(7, "live")}));
    ASSERT_EQ(EC_OK, store.ApplyBatch("old", 0, 1, {Upsert(8, "retired")}));
    store.DiscardRetired({"old", "absent"});
    std::vector<MetadataReplicationOrigin> hot;
    ASSERT_EQ(EC_OK, store.GetHotOrigins(hot));
    ASSERT_EQ(1u, hot.size());
    EXPECT_EQ("instance", hot.front().instance_id);
    MetadataStoreRuntime runtime;
    EXPECT_EQ(EC_NOENT, store.TakeHotRuntime("old", runtime));
    ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
    EXPECT_EQ((std::vector<uint64_t>{1}), runtime.memory_progress);
    EXPECT_EQ(1u, runtime.key_count);
}

TEST_F(MetadataReplicaStoreTest, DiscardRetiredDoesNotWaitForBlockedWriterDuringHotTakeover) {
    auto removed = origin;
    removed.instance_id = "old";
    removed.registration_fingerprint = "schema";
    std::promise<void> entered;
    MetadataReplicaStore store(Options());
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    ASSERT_EQ(EC_OK, store.OpenInstance(removed));
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 1, {Upsert(7, "live")}));
    std::promise<void> release;
    store.SetBeforeWriteHookForTesting("old", 0, [&entered, released = release.get_future().share()] {
        entered.set_value();
        released.wait();
        return EC_OK;
    });
    ASSERT_EQ(EC_OK, store.ApplyBatch("old", 0, 1, {Upsert(8, "retired")}));
    ASSERT_EQ(std::future_status::ready, entered.get_future().wait_for(std::chrono::seconds(5)));

    MetadataStoreRuntime runtime;
    auto takeover = std::async(std::launch::async, [&] {
        store.DiscardRetired({"old"});
        EXPECT_TRUE(store.IsRetiring("old"));
        EXPECT_EQ(EC_MISMATCH, store.OpenInstance(removed));
        EXPECT_EQ(EC_MISMATCH, store.BeginRecovery(removed, {0}, "retry"));
        EXPECT_EQ(EC_BADARGS, store.ApplyBatch("old", 0, 2, {Upsert(8, "late")}));
        EXPECT_EQ(EC_NOENT, store.TakeHotRuntime("old", runtime));
        ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
    });
    const auto status = takeover.wait_for(std::chrono::seconds(5));
    release.set_value();
    takeover.get();
    store.Stop();
    ASSERT_EQ(std::future_status::ready, status);
    EXPECT_FALSE(store.IsRetiring("old"));
    EXPECT_EQ((std::vector<uint64_t>{1}), runtime.memory_progress);
    EXPECT_EQ(1u, runtime.key_count);
    // Stop drains the cleanup worker and releases the database lock.
    MetaRocksBackend reopened;
    ASSERT_EQ(EC_OK, reopened.Init("old", Config()));
    ASSERT_EQ(EC_OK, reopened.Open());
    PropertyMapVector properties;
    EXPECT_EQ((std::vector<ErrorCode>{EC_NOENT}), reopened.GetProperties(nullptr, {8}, {"BP#value"}, properties));
    EXPECT_EQ(EC_OK, reopened.InitializeReplication("next"));
}

TEST_F(MetadataReplicaStoreTest, ColdRetirementClearsDiskKeysOriginAndLanePositions) {
    origin.registration_fingerprint = "schema";
    origin.local_copy_id = "copy";
    {
        MetadataReplicaStore previous(Options());
        ASSERT_EQ(EC_OK, previous.OpenInstance(origin));
        previous.ConfirmInitialOrigin(origin);
        ASSERT_EQ(EC_OK, previous.ApplyBatch("instance", 0, 1, {Upsert(7, "old")}));
        ASSERT_TRUE(WaitDurable(previous, {1}));
    }
    MetadataReplicaStore store(Options());
    MetadataReplicationOrigin disk;
    ASSERT_EQ(EC_OK, store.ReadLocalOrigin("instance", disk));
    store.DiscardRetired({"instance"});
    store.Stop();
    EXPECT_EQ(EC_NOENT, store.ReadLocalOrigin("instance", disk));
    MetaRocksBackend reopened;
    ASSERT_EQ(EC_OK, reopened.Init("instance", Config()));
    ASSERT_EQ(EC_OK, reopened.Open());
    ASSERT_EQ(EC_OK, reopened.InitializeReplication("next"));
    std::string history;
    uint64_t sequence = 1;
    ASSERT_EQ(EC_OK, reopened.GetReplicationProgress(0, history, sequence));
    EXPECT_EQ("next", history);
    EXPECT_EQ(0u, sequence);
}

TEST_F(MetadataReplicaStoreTest, AppliesHotMemoryAndDurablyPersistsSourcePosition) {
    {
        MetadataReplicaStore store(Options());
        ASSERT_EQ(EC_OK, store.OpenInstance(origin));
        ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 1, {Upsert(7, "first"), Upsert(7, "second")}));
        CacheLocationMapVector locations;
        PropertyMapVector properties;
        ASSERT_EQ(EC_OK, store.Get("instance", {7}, locations, properties));
        ASSERT_EQ(1, properties.size());
        EXPECT_EQ("second", properties[0].at("BP#value"));
        EXPECT_EQ((std::vector<uint64_t>{2}), store.GetProgress("instance").first);
        ASSERT_TRUE(WaitDurable(store, {2}));
    }
    MetaRocksBackend rocks;
    ASSERT_EQ(EC_OK, rocks.Init("instance", Config()));
    ASSERT_EQ(EC_OK, rocks.Open());
    std::string history;
    uint64_t sequence = 0;
    ASSERT_EQ(EC_OK, rocks.GetReplicationProgress(0, history, sequence));
    EXPECT_EQ(origin.history_id, history);
    EXPECT_EQ(2, sequence);
    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), rocks.GetProperties(nullptr, {7}, {"BP#value"}, properties));
    EXPECT_EQ("second", properties[0].at("BP#value"));
}

TEST_F(MetadataReplicaStoreTest, RebindKeepsTheHotIndexButResetsMemoryAndDiskSequences) {
    MetadataReplicaStore store(Options());
    origin.registration_fingerprint = "schema";
    origin.local_copy_id = "copy";
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 1, {Upsert(1, "kept"), Upsert(2, "old")}));
    auto next = origin;
    next.source_id = "new-source";
    next.history_id = "next";
    next.instance_generation = "next:instance";
    next.leader_epoch = 3;
    ASSERT_EQ(EC_OK, store.RebindHotReplica({next}));
    EXPECT_EQ(EC_MISMATCH, store.OpenInstance(origin));
    EXPECT_EQ(EC_OK, store.OpenInstance(next));
    EXPECT_EQ((std::vector<uint64_t>{0}), store.GetProgress("instance").first);
    EXPECT_EQ((std::vector<uint64_t>{0}), store.GetProgress("instance").second);
    EXPECT_EQ(MetadataBackupQuality::kGap, store.GetBackupStatus("instance").quality);
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 1, {Upsert(2, "new")}));
    ASSERT_TRUE(WaitDurable(store, {1}));
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ(EC_OK, store.Get("instance", {1, 2}, locations, properties));
    EXPECT_EQ("kept", properties[0].at("BP#value"));
    EXPECT_EQ("new", properties[1].at("BP#value"));
    MetadataStoreRuntime runtime;
    ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
    EXPECT_EQ(2, runtime.key_count);
    ASSERT_TRUE(runtime.rocks);
    std::string history;
    uint64_t sequence = 0;
    ASSERT_EQ(EC_OK, runtime.rocks->GetReplicationProgress(0, history, sequence));
    EXPECT_EQ("next", history);
    EXPECT_EQ(1, sequence);
    PropertyMapVector persisted;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
              runtime.rocks->GetProperties(nullptr, {1, 2}, {"BP#value"}, persisted));
    EXPECT_EQ("kept", persisted[0].at("BP#value"));
    EXPECT_EQ("new", persisted[1].at("BP#value"));
}

TEST_F(MetadataReplicaStoreTest, RebindAndHotTransferDoNotWaitForAnOldWriterOnAnotherLane) {
    origin.lane_count = 2;
    origin.registration_fingerprint = "schema";
    origin.local_copy_id = "copy";
    auto next = origin;
    next.source_id = "new-source";
    next.history_id = "next";
    next.instance_generation = "next:instance";
    ++next.leader_epoch;
    const KeyVector keys{KeyForLane(0), KeyForLane(1)};

    std::promise<void> entered;
    std::atomic<bool> first{true};
    MetadataReplicaStore store(Options());
    MetadataStoreRuntime runtime;
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 1, {Upsert(keys[0], "first")}));
    ASSERT_TRUE(WaitDurable(store, {1, 0}));
    std::promise<void> release;
    store.SetBeforeWriteHookForTesting("instance", 1, [&, released = release.get_future().share()] {
        if (first.exchange(false)) {
            entered.set_value();
            released.wait();
        }
        return EC_OK;
    });
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 1, 1, {Upsert(keys[1], "second"), Upsert(keys[1], "old")}));
    ASSERT_EQ(std::future_status::ready, entered.get_future().wait_for(std::chrono::seconds(5)));

    // Lane 0 is free, but the old history must remain on disk until lane 1 drains.
    auto transfer = std::async(std::launch::async, [&] {
        ASSERT_EQ(EC_OK, store.RebindHotReplica({next}));
        for (uint32_t lane = 0; lane < next.lane_count; ++lane) {
            ASSERT_EQ(EC_OK, store.ApplyBatch("instance", lane, 1, {Upsert(keys[lane], "new")}));
        }
        ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
        ASSERT_TRUE(runtime.rocks);
        std::string history;
        uint64_t sequence = 0;
        ASSERT_EQ(EC_OK, runtime.rocks->GetReplicationProgress(0, history, sequence));
        EXPECT_EQ(origin.history_id, history);
        EXPECT_EQ(1, sequence);
    });
    const auto transferred = transfer.wait_for(std::chrono::seconds(5));
    release.set_value();
    transfer.get();
    ASSERT_EQ(std::future_status::ready, transferred);
    ASSERT_TRUE(runtime.local);
    ASSERT_TRUE(runtime.rocks);
    EXPECT_EQ(next.history_id, runtime.origin.history_id);
    EXPECT_EQ((std::vector<uint64_t>{1, 1}), runtime.memory_progress);
    EXPECT_EQ((std::vector<uint64_t>{0, 0}), runtime.durable_progress);
    ASSERT_TRUE(runtime.rocks->SyncAll());
    for (uint32_t lane = 0; lane < next.lane_count; ++lane) {
        std::string history;
        uint64_t sequence = 0;
        ASSERT_EQ(EC_OK, runtime.rocks->GetReplicationProgress(lane, history, sequence));
        EXPECT_EQ(next.history_id, history);
        EXPECT_EQ(1, sequence);
    }
    PropertyMapVector local, persisted;
    const std::vector<ErrorCode> ok{EC_OK, EC_OK};
    ASSERT_EQ(ok, runtime.local->GetProperties(nullptr, keys, {"BP#value"}, local));
    ASSERT_EQ(ok, runtime.rocks->GetProperties(nullptr, keys, {"BP#value"}, persisted));
    EXPECT_EQ("new", local[0].at("BP#value"));
    EXPECT_EQ("new", local[1].at("BP#value"));
    EXPECT_EQ(local, persisted);
}

TEST_F(MetadataReplicaStoreTest, OldWriterFailureReleasesBothRebindsAndPreservesTheLatestHotCopy) {
    origin.lane_count = 2;
    origin.registration_fingerprint = "schema";
    origin.local_copy_id = "copy";
    const auto blocked = KeyForLane(1);
    const auto active = KeyForLane(0);
    std::promise<void> entered;
    MetadataReplicaStore store(Options());
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    std::promise<void> release;
    store.SetBeforeWriteHookForTesting("instance", 1, [&, released = release.get_future().share()] {
        entered.set_value();
        released.wait();
        return EC_IO_ERROR;
    });
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 1, 1, {Upsert(blocked, "original")}));
    ASSERT_EQ(std::future_status::ready, entered.get_future().wait_for(std::chrono::seconds(5)));

    auto rebind = std::async(std::launch::async, [&] {
        auto next = origin;
        for (const std::string history : {"second", "third"}) {
            next.source_id = history + "-source";
            next.history_id = history;
            next.instance_generation = history + ":instance";
            ++next.leader_epoch;
            ASSERT_EQ(EC_OK, store.RebindHotReplica({next}));
            ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 1, {Upsert(active, history)}));
        }
    });
    const auto rebound = rebind.wait_for(std::chrono::seconds(5));
    release.set_value();
    rebind.get();
    ASSERT_EQ(std::future_status::ready, rebound);
    // A failure on lane 1 must also complete the queued work on lane 0.
    for (size_t i = 0; i < 5000 && store.GetBackupStatus("instance").quality != MetadataBackupQuality::kIoError; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(MetadataBackupQuality::kIoError, store.GetBackupStatus("instance").quality);
    MetadataStoreRuntime runtime;
    ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
    EXPECT_EQ("third", runtime.origin.history_id);
    EXPECT_EQ((std::vector<uint64_t>{1, 0}), runtime.memory_progress);
    EXPECT_EQ((std::vector<uint64_t>{0, 0}), runtime.durable_progress);
    ASSERT_TRUE(runtime.rocks);
    EXPECT_EQ(EC_IO_ERROR, runtime.rocks->Close());
    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
              runtime.local->GetProperties(nullptr, {blocked, active}, {"BP#value"}, properties));
    EXPECT_EQ("original", properties[0].at("BP#value"));
    EXPECT_EQ("third", properties[1].at("BP#value"));
}

TEST_F(MetadataReplicaStoreTest, RebindRejectsPartialOrIncompatibleCatalogWithoutChangingThePreviousCopy) {
    MetadataReplicaStore store(Options());
    origin.registration_fingerprint = "schema";
    origin.local_copy_id = "copy";
    auto second = origin;
    second.instance_id = "second";
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    ASSERT_EQ(EC_OK, store.OpenInstance(second));
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 1, {Upsert(1, "kept")}));
    auto first = origin;
    first.source_id = "new-source";
    first.leader_epoch = 2;
    first.history_id = "new";
    first.instance_generation = "new:instance";
    EXPECT_EQ(EC_MISMATCH, store.RebindHotReplica({first}));
    auto another = first;
    another.instance_id = second.instance_id;
    another.instance_generation = "new:second";
    another.registration_fingerprint = "incompatible";
    EXPECT_EQ(EC_MISMATCH, store.RebindHotReplica({first, another}));
    EXPECT_EQ(EC_OK, store.OpenInstance(origin));
    EXPECT_EQ(EC_OK, store.OpenInstance(second));
    EXPECT_EQ((std::vector<uint64_t>{1}), store.GetProgress("instance").first);
    another.registration_fingerprint = "schema";
    ASSERT_EQ(EC_OK, store.RebindHotReplica({first, another}));
    EXPECT_EQ(EC_MISMATCH, store.RebindHotReplica({first, another}));
}

TEST_F(MetadataReplicaStoreTest, DeduplicatesLostRepliesAndRejectsGapsWithoutChangingMemory) {
    MetadataReplicaStore store(Options());
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 1, {Upsert(1, "kept")}));
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 1, {Upsert(1, "duplicate")}));
    EXPECT_EQ(EC_MISMATCH, store.ApplyBatch("instance", 0, 3, {Upsert(1, "gap")}));
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ(EC_OK, store.Get("instance", {1}, locations, properties));
    EXPECT_EQ("kept", properties[0].at("BP#value"));
    ASSERT_TRUE(WaitDurable(store, {1}));
}

TEST_F(MetadataReplicaStoreTest, ValidatesEntireBatchBeforeApplyingAnyLocalRecord) {
    MetadataReplicaStore store(Options());
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    const MetadataMutation malformed{MetadataMutationKind::kUpsert, 2, {{"L#invalid", "bad-location"}}, {}};
    EXPECT_EQ(EC_BADARGS, store.ApplyBatch("instance", 0, 1, {Upsert(1, "no-partial-apply"), malformed}));
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    EXPECT_EQ(EC_NOENT, store.Get("instance", {1}, locations, properties));
    EXPECT_EQ((std::vector<uint64_t>{0}), store.GetProgress("instance").first);
}

TEST_F(MetadataReplicaStoreTest, DeleteDoesNotReviveOldPropertiesOnSubsequentMerge) {
    MetadataReplicaStore store(Options());
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    const MetadataMutation erase{MetadataMutationKind::kDelete, 1, {}, {}};
    ASSERT_EQ(
        EC_OK,
        store.ApplyBatch(
            "instance", 0, 1, {Upsert(1, "old"), erase, {MetadataMutationKind::kUpsert, 1, {{"BP#new", "new"}}, {}}}));
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ(EC_OK, store.Get("instance", {1}, locations, properties));
    EXPECT_EQ("new", properties[0].at("BP#new"));
    EXPECT_EQ(0, properties[0].count("BP#value"));
}

TEST_F(MetadataReplicaStoreTest, PreservesLegacyPropertiesWithoutBlockPrefix) {
    MetadataReplicaStore store(Options());
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    const MetadataMutation mutation{MetadataMutationKind::kUpsert, 1, {{"p0", std::string("a\0b", 3)}}, {}};
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 1, {mutation}));
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ(EC_OK, store.Get("instance", {1}, locations, properties));
    EXPECT_EQ(std::string("a\0b", 3), properties[0].at("p0"));
}

TEST_F(MetadataReplicaStoreTest, SlowOrFailedDiskDoesNotStopMemoryReplication) {
    MetadataReplicaStore store(Options());
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    std::promise<void> entered, release;
    auto released = release.get_future().share();
    auto waiting = entered.get_future();
    store.SetBeforeWriteHookForTesting("instance", 0, [&] {
        entered.set_value();
        released.wait();
        return EC_IO_ERROR;
    });
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 1, {Upsert(1, "first")}));
    const auto ready = waiting.wait_for(std::chrono::seconds(5));
    if (ready != std::future_status::ready) {
        release.set_value();
        ASSERT_EQ(std::future_status::ready, ready);
    }
    EXPECT_EQ(EC_OK, store.ApplyBatch("instance", 0, 2, {Upsert(1, "second")}));
    EXPECT_EQ(EC_OK, store.ApplyBatch("instance", 0, 3, {Upsert(2, "third")}));
    EXPECT_EQ((std::vector<uint64_t>{3}), store.GetProgress("instance").first);
    EXPECT_EQ((std::vector<uint64_t>{0}), store.GetProgress("instance").second);
    EXPECT_EQ(MetadataBackupQuality::kLagging, store.GetBackupStatus("instance").quality);
    release.set_value();
    for (size_t i = 0; i < 5000 && store.GetBackupStatus("instance").failed_batches == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(MetadataBackupQuality::kIoError, store.GetBackupStatus("instance").quality);
    EXPECT_EQ(EC_OK, store.ApplyBatch("instance", 0, 4, {Upsert(1, "memory-kept")}));
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ(EC_OK, store.Get("instance", {1}, locations, properties));
    EXPECT_EQ("memory-kept", properties[0].at("BP#value"));
    EXPECT_EQ((std::vector<uint64_t>{4}), store.GetProgress("instance").first);
    EXPECT_EQ((std::vector<uint64_t>{0}), store.GetProgress("instance").second);
}

TEST_F(MetadataReplicaStoreTest, DeduplicatesOverlappingMemoryPrefixWhileDiskIsBlocked) {
    MetadataReplicaStore store(Options());
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    std::promise<void> entered, release;
    auto released = release.get_future().share();
    auto waiting = entered.get_future();
    std::atomic<bool> first{true};
    store.SetBeforeWriteHookForTesting("instance", 0, [&] {
        if (first.exchange(false)) {
            entered.set_value();
            released.wait();
        }
        return EC_OK;
    });
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 1, {Upsert(1, "kept"), Upsert(2, "kept")}));
    const auto ready = waiting.wait_for(std::chrono::seconds(5));
    if (ready != std::future_status::ready) {
        release.set_value();
        ASSERT_EQ(std::future_status::ready, ready);
    }
    const auto result = store.ApplyBatch("instance", 0, 2, {Upsert(1, "must-skip"), Upsert(3, "new")});
    EXPECT_EQ(EC_OK, result);
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    EXPECT_EQ(EC_OK, store.Get("instance", {1}, locations, properties));
    if (properties.size() == 1) {
        EXPECT_EQ("kept", properties[0].at("BP#value"));
    } else {
        ADD_FAILURE() << "memory record disappeared";
    }
    MetadataStoreRuntime runtime;
    auto transfer = std::async(std::launch::async, [&] { return store.TakeHotRuntime("instance", runtime); });
    const auto transferred = transfer.wait_for(std::chrono::seconds(5));
    if (transferred != std::future_status::ready) {
        release.set_value();
        EXPECT_EQ(std::future_status::ready, transferred);
        EXPECT_EQ(EC_OK, transfer.get());
        return;
    }
    EXPECT_EQ(EC_OK, transfer.get());
    EXPECT_EQ(3, runtime.key_count);
    EXPECT_EQ(0, runtime.location_count);
    EXPECT_EQ((std::vector<uint64_t>{3}), runtime.memory_progress);
    EXPECT_EQ((std::vector<uint64_t>{0}), runtime.durable_progress);
    EXPECT_EQ(EC_MISMATCH, store.OpenInstance(origin));
    EXPECT_EQ(EC_MISMATCH, store.ApplyBatch("instance", 0, 4, {Upsert(4, "old-role")}));
    release.set_value();
}

TEST_F(MetadataReplicaStoreTest, QueueLossDoesNotRaiseContinuousDurableProgress) {
    auto options = Options();
    options.storage_uri += "&async_max_size=1";
    MetadataReplicaStore store(options);
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    std::promise<void> entered, release;
    auto released = release.get_future().share();
    auto waiting = entered.get_future();
    std::atomic<bool> first{true};
    store.SetBeforeWriteHookForTesting("instance", 0, [&] {
        if (first.exchange(false)) {
            entered.set_value();
            released.wait();
        }
        return EC_OK;
    });
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 1, {Upsert(1, "first")}));
    const auto ready = waiting.wait_for(std::chrono::seconds(5));
    if (ready != std::future_status::ready) {
        release.set_value();
        ASSERT_EQ(std::future_status::ready, ready);
    }
    EXPECT_EQ(EC_OK, store.ApplyBatch("instance", 0, 2, {Upsert(1, "dropped-backup")}));
    EXPECT_EQ(1, store.GetBackupStatus("instance").dropped_batches);
    EXPECT_EQ(MetadataBackupQuality::kGap, store.GetBackupStatus("instance").quality);
    release.set_value();
    ASSERT_TRUE(WaitDurable(store, {1}));
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 3, {Upsert(1, "later")}));
    MetadataStoreRuntime runtime;
    ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
    ASSERT_TRUE(runtime.rocks->SyncAll());
    std::string history;
    uint64_t durable = 0;
    ASSERT_EQ(EC_OK, runtime.rocks->GetReplicationProgress(0, history, durable));
    EXPECT_EQ(1, durable);
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), runtime.rocks->Get(nullptr, {1}, locations, properties));
    EXPECT_EQ("later", properties[0].at("BP#value"));
}

TEST_F(MetadataReplicaStoreTest, DiskOpenFailureStillPermitsMemoryAndHotTransfer) {
    {
        std::ofstream file(root);
        file << "not-a-directory";
    }
    MetadataStoreRuntime runtime;
    {
        MetadataReplicaStore store(Options());
        ASSERT_EQ(EC_OK, store.OpenInstance(origin));
        EXPECT_EQ(MetadataBackupQuality::kUnavailable, store.GetBackupStatus("instance").quality);
        ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 1, {Upsert(1, "live")}));
        CompactLocationsPerKey values;
        std::vector<ErrorCode> errors;
        ASSERT_EQ(EC_OK, store.ReadLocations("instance", {1}, values, errors));
        EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), errors);
        ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
        EXPECT_EQ(nullptr, runtime.rocks);
        EXPECT_EQ(1, runtime.key_count);
        MetadataStoreRuntime again;
        EXPECT_EQ(EC_MISMATCH, store.TakeHotRuntime("instance", again));
    }
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), runtime.local->Get(nullptr, {1}, locations, properties));
    EXPECT_EQ("live", properties[0].at("BP#value"));
}

TEST_F(MetadataReplicaStoreTest, HotCountersFollowReplacementsMergesAndIdempotentDeletes) {
    MetadataReplicaStore store(Options());
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    const auto mutation = [](MetadataMutationKind kind, KeyType key, const std::string &id, uint64_t bytes) {
        auto location = std::make_shared<CacheLocation>();
        location->set_id(id);
        location->set_type(DataStorageType::DATA_STORAGE_TYPE_DUMMY);
        location->set_status(CLS_SERVING);
        location->set_spec_size(1);
        location->push_location_spec(LocationSpec("spec", "dummy://file?size=" + std::to_string(bytes)));
        auto fields = RedisLocationCodec().SerializeToFieldMap({{id, location}}, {});
        return MetadataMutation(kind, key, std::move(fields));
    };
    ASSERT_EQ(EC_OK,
              store.ApplyBatch("instance",
                               0,
                               1,
                               {mutation(MetadataMutationKind::kPut, 1, "a", 10),
                                mutation(MetadataMutationKind::kUpsert, 1, "b", 20),
                                mutation(MetadataMutationKind::kPut, 1, "c", 30),
                                mutation(MetadataMutationKind::kUpsert, 2, "d", 40),
                                {MetadataMutationKind::kDeleteLocations, 1, {}, {"L#missing"}},
                                {MetadataMutationKind::kDelete, 2, {}, {}},
                                {MetadataMutationKind::kDelete, 2, {}, {}}}));
    MetadataStoreRuntime runtime;
    ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
    EXPECT_EQ(1, runtime.key_count);
    EXPECT_EQ(1, runtime.location_count);
    EXPECT_EQ(30, runtime.storage_usage_by_type[ToIndex(DataStorageType::DATA_STORAGE_TYPE_DUMMY)]);
}

TEST_F(MetadataReplicaStoreTest, HotTransferPreservesSharedSpecsChecksumsAndUsage) {
    MetadataStoreRuntime runtime;
    const auto type = DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2;
    const std::string checksum("tag\0bytes", 9);
    {
        MetadataReplicaStore store(Options());
        ASSERT_EQ(EC_OK, store.OpenInstance(origin));
        auto location = std::make_shared<CacheLocation>();
        location->set_id("reporter#mem");
        location->set_type(type);
        location->set_status(CLS_SERVING);
        location->set_spec_size(2);
        location->set_location_specs(
            {{"tp0", "event_report://host/a?size=10"}, {"tp1", "event_report://host/b?size=20"}});
        ASSERT_TRUE(location->set_location_spec_checksum("tp1", checksum));
        auto fields = RedisLocationCodec().SerializeToFieldMap({{location->id(), location}}, {});
        ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 1, {{MetadataMutationKind::kPut, 1, std::move(fields)}}));
        ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
    }
    EXPECT_EQ(30u, runtime.storage_usage_by_type[ToIndex(type)]);
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, runtime.local->Get(nullptr, {1}, locations, properties));
    const auto &location = locations.at(0).at("reporter#mem");
    ASSERT_EQ(2u, location->SpecCount());
    EXPECT_EQ("tp1", location->SpecName(1));
    EXPECT_EQ("event_report://host/b?size=20", location->SpecUriString(1));
    EXPECT_EQ(checksum, location->SpecChecksum(1));
}

TEST_F(MetadataReplicaStoreTest, MemoryApplyFailureStillInvalidatesTheStream) {
    auto options = Options();
    options.storage_uri += "&capacity=1";
    MetadataReplicaStore store(options);
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    EXPECT_EQ(EC_NOSPC, store.ApplyBatch("instance", 0, 1, {Upsert(1, std::string(2u << 20, 'x'))}));
    EXPECT_TRUE(store.GetProgress("instance").first.empty());
    CompactLocationsPerKey values;
    std::vector<ErrorCode> errors;
    EXPECT_EQ(EC_SERVICE_NOT_LEADER, store.ReadLocations("instance", {1}, values, errors));
    MetadataStoreRuntime runtime;
    EXPECT_EQ(EC_MISMATCH, store.TakeHotRuntime("instance", runtime));
}

TEST_F(MetadataReplicaStoreTest, TransferWaitsForAdmittedMemoryAndRejectsLaterBatches) {
    MetadataReplicaStore store(Options());
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    std::promise<void> first_applied;
    auto started = first_applied.get_future();
    std::atomic<uint64_t> applied{0};
    std::atomic<ErrorCode> unexpected{EC_OK};
    std::thread receiver([&] {
        for (uint64_t sequence = 1; sequence <= 1000; ++sequence) {
            const auto result = store.ApplyBatch("instance", 0, sequence, {Upsert(sequence, "live")});
            if (result == EC_MISMATCH) {
                break;
            }
            if (result != EC_OK) {
                unexpected.store(result);
                if (sequence == 1) {
                    first_applied.set_value();
                }
                break;
            }
            applied.store(sequence);
            if (sequence == 1) {
                first_applied.set_value();
            }
        }
    });
    started.wait();
    MetadataStoreRuntime runtime;
    const auto result = store.TakeHotRuntime("instance", runtime);
    receiver.join();
    ASSERT_EQ(EC_OK, unexpected.load());
    ASSERT_EQ(EC_OK, result);
    ASSERT_EQ(1, runtime.memory_progress.size());
    EXPECT_EQ(applied.load(), runtime.memory_progress.front());
    EXPECT_EQ(applied.load(), runtime.key_count);
    store.Stop();
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), runtime.local->Get(nullptr, {1}, locations, properties));
    EXPECT_EQ(EC_BADARGS, store.ApplyBatch("instance", 0, applied.load() + 1, {Upsert(1001, "retired")}));
}

TEST_F(MetadataReplicaStoreTest, RejectsHistoryChangesAndRestartWithoutBootstrap) {
    {
        MetadataReplicaStore store(Options());
        ASSERT_EQ(EC_OK, store.OpenInstance(origin));
        ASSERT_EQ(EC_OK, store.OpenInstance(origin));
        auto changed = origin;
        changed.source_id = "replacement-process";
        EXPECT_EQ(EC_MISMATCH, store.OpenInstance(changed));
    }
    MetadataReplicaStore restarted(Options());
    EXPECT_EQ(EC_MISMATCH, restarted.OpenInstance(origin));
}

TEST_F(MetadataReplicaStoreTest, RejectsNonemptyPreexistingDatabase) {
    {
        MetaRocksBackend rocks;
        ASSERT_EQ(EC_OK, rocks.Init("instance", Config()));
        ASSERT_EQ(EC_OK, rocks.Open());
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), rocks.Upsert(nullptr, {1}, {{}}, {{{"BP#value", "existing"}}}));
        ASSERT_TRUE(rocks.SyncAll());
    }
    MetadataReplicaStore store(Options());
    EXPECT_EQ(EC_MISMATCH, store.OpenInstance(origin));
}

TEST_F(MetadataReplicaStoreTest, IndependentLanesApplyConcurrently) {
    origin.lane_count = 4;
    MetadataReplicaStore store(Options());
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    std::vector<std::thread> threads;
    std::atomic<size_t> succeeded{0};
    for (uint32_t lane = 0; lane < origin.lane_count; ++lane) {
        threads.emplace_back([&, lane] {
            const auto key = KeyForLane(lane);
            if (store.ApplyBatch("instance", lane, 1, {Upsert(key, std::to_string(lane))}) == EC_OK) {
                ++succeeded;
            }
        });
    }
    for (auto &thread : threads) {
        thread.join();
    }
    EXPECT_EQ(4, succeeded.load());
    ASSERT_TRUE(WaitDurable(store, {1, 1, 1, 1}));
}
} // namespace
} // namespace kv_cache_manager
