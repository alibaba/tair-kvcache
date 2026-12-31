#include <atomic>
#include <chrono>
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
    static KeyType ReplayKey(uint32_t lane) {
        KeyType key = 1;
        while (HashKey(key) % 2 != lane) {
            ++key;
        }
        return key;
    }
    static bool WaitMemory(MetadataReplicaStore &store, const std::vector<uint64_t> &expected) {
        for (size_t i = 0; i < 5000; ++i) {
            if (store.GetProgress("instance").first == expected) {
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return false;
    }
    static void BlockWriter(MetadataReplicaStore &store, std::promise<void> &release) {
        store.SetBeforeWriteHookForTesting("instance", 0, [gate = release.get_future().share()] {
            gate.wait();
            return EC_OK;
        });
    }
    void LoadReplayBaseline(MetadataReplicaStore &store, uint64_t first_lane_start = 0) {
        origin.registration_fingerprint = "registered";
        origin.lane_count = 2;
        {
            auto config = Config();
            config->SetMemoryPrimary(true);
            MetaRocksBackend rocks;
            ASSERT_EQ(EC_OK, rocks.Init("instance", config));
            ASSERT_EQ(EC_OK, rocks.Open());
            ASSERT_EQ(EC_OK, rocks.InitializeReplication(origin.history_id));
            ASSERT_EQ(EC_OK, rocks.SubmitRecoveryOrigin(origin));
            ASSERT_TRUE(rocks.SyncAll());
        }
        ASSERT_EQ(EC_OK, store.BeginRecovery(origin, {first_lane_start, 0}, "token"));
        ASSERT_EQ(EC_OK, store.LoadRecoveryBaseline("instance", "token"));
    }
    static void ExpectFailedReplay(MetadataReplicaStore &store) {
        const auto state = store.GetRecoveryProgress("instance", "token");
        EXPECT_TRUE(state.failed);
        EXPECT_FALSE(state.complete);
        EXPECT_FALSE(state.baseline_loaded);
        EXPECT_EQ((std::vector<uint64_t>{0, 0}), state.memory);
        EXPECT_EQ(EC_MISMATCH, store.CompleteRecovery("instance", "token", {0, 0}));
        EXPECT_EQ(EC_MISMATCH, store.ReceiveRecoveryBatch("instance", "token", 0, 3, {Upsert(ReplayKey(0), "late")}));
        MetadataStoreRuntime denied;
        EXPECT_EQ(EC_MISMATCH, store.TakeHotRuntime("instance", denied));
        EXPECT_FALSE(denied.local);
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

TEST_F(MetadataReplicaStoreTest, ParkAndAbortDuringDownloadRetainsBothLocalAndTheOriginalWriter) {
    MetadataReplicaStore store(Options());
    origin.registration_fingerprint = "schema";
    origin.local_copy_id = "old-copy";
    ASSERT_FALSE(store.ParkForRecovery());
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    std::promise<void> release;
    BlockWriter(store, release);
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 1, {Upsert(1, "kept")}));
    auto rollback = std::async(std::launch::async, [&] {
        ASSERT_TRUE(store.ParkForRecovery());
        EXPECT_TRUE(store.HasParkedReplica());
        EXPECT_FALSE(store.ParkForRecovery());
        std::vector<MetadataReplicationOrigin> hot;
        EXPECT_EQ(EC_NOENT, store.GetHotOrigins(hot));
        EXPECT_EQ(EC_MISMATCH, store.OpenInstance(origin));
        ASSERT_EQ(EC_OK, store.BeginRecovery(origin, {5}, "attempt"));
        ASSERT_EQ(EC_OK, store.ReceiveRecoveryBatch("instance", "attempt", 0, 6, {Upsert(1, "queued")}));
        store.ResetForRecovery();
        ASSERT_TRUE(store.HasParkedReplica());
        ASSERT_TRUE(store.RestoreParkedReplica());
        EXPECT_FALSE(store.HasParkedReplica());
        EXPECT_FALSE(store.RestoreParkedReplica());
        ASSERT_EQ(EC_OK, store.GetHotOrigins(hot));
        ASSERT_EQ(1u, hot.size());
        EXPECT_EQ("old-copy", hot.front().local_copy_id);
        EXPECT_EQ((std::vector<uint64_t>{1}), store.GetProgress("instance").first);
        EXPECT_EQ((std::vector<uint64_t>{0}), store.GetProgress("instance").second);
    });
    const auto status = rollback.wait_for(std::chrono::seconds(5));
    release.set_value();
    rollback.get();
    ASSERT_EQ(std::future_status::ready, status);
    ASSERT_TRUE(WaitDurable(store, {1}));
    EXPECT_EQ(MetadataBackupQuality::kHealthy, store.GetBackupStatus("instance").quality);
    EXPECT_EQ(EC_MISMATCH, store.ReceiveRecoveryBatch("instance", "attempt", 0, 7, {Upsert(1, "late")}));
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 2, {Upsert(2, "after")}));
    ASSERT_TRUE(WaitDurable(store, {2}));
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ(EC_OK, store.Get("instance", {1, 2}, locations, properties));
    EXPECT_EQ("kept", properties[0].at("BP#value"));
    EXPECT_EQ("after", properties[1].at("BP#value"));
}

TEST_F(MetadataReplicaStoreTest, CancelledBaselineRestoresMemoryWhilePreviousWriterIsBlocked) {
    origin.registration_fingerprint = "schema";
    origin.local_copy_id = "old-copy";
    std::promise<void> entered;
    MetadataReplicaStore store(Options());
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    std::promise<void> release;
    store.SetBeforeWriteHookForTesting("instance", 0, [&entered, released = release.get_future().share()] {
        entered.set_value();
        released.wait();
        return EC_IO_ERROR;
    });
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 1, {Upsert(7, "kept")}));
    ASSERT_EQ(std::future_status::ready, entered.get_future().wait_for(std::chrono::seconds(5)));
    ASSERT_TRUE(store.ParkForRecovery());
    auto replacement = origin;
    replacement.history_id = "other";
    replacement.leader_epoch = 2;
    replacement.local_copy_id = "new-copy";
    ASSERT_EQ(EC_OK, store.BeginRecovery(replacement, {42}, "attempt"));
    auto loading = std::async(std::launch::async, [&] { return store.LoadRecoveryBaseline("instance", "attempt"); });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!store.IsRetiring("instance") && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_TRUE(store.IsRetiring("instance"));
    EXPECT_EQ(std::future_status::timeout, loading.wait_for(std::chrono::milliseconds(0)));

    MetadataStoreRuntime runtime;
    auto takeover = std::async(std::launch::async, [&] {
        store.CancelRecovery("instance", "attempt");
        EXPECT_EQ(EC_MISMATCH, loading.get());
        ASSERT_TRUE(store.RestoreParkedReplica());
        EXPECT_TRUE(store.IsRetiring("instance"));
        EXPECT_EQ(EC_MISMATCH, store.BeginRecovery(replacement, {42}, "retry"));
        MetadataReplicationOrigin probed;
        EXPECT_EQ(EC_MISMATCH, store.ReadLocalOrigin("instance", probed));
        ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 2, {Upsert(8, "new")}));
        ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
    });
    const auto status = takeover.wait_for(std::chrono::seconds(5));
    release.set_value();
    takeover.get();
    const auto closed = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (store.IsRetiring("instance") && std::chrono::steady_clock::now() < closed) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_FALSE(store.IsRetiring("instance"));
    const auto backup = store.GetBackupStatus("instance");
    EXPECT_EQ(MetadataBackupQuality::kUnavailable, backup.quality);
    EXPECT_EQ(0u, backup.failed_batches);
    store.Stop();
    ASSERT_EQ(std::future_status::ready, status);
    ASSERT_TRUE(runtime.local);
    EXPECT_FALSE(runtime.rocks);
    EXPECT_EQ("old-copy", runtime.origin.local_copy_id);
    EXPECT_EQ((std::vector<uint64_t>{2}), runtime.memory_progress);
    EXPECT_EQ((std::vector<uint64_t>{0}), runtime.durable_progress);
    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
              runtime.local->GetProperties(nullptr, {7, 8}, {"BP#value"}, properties));
    EXPECT_EQ("kept", properties[0].at("BP#value"));
    EXPECT_EQ("new", properties[1].at("BP#value"));
}

TEST_F(MetadataReplicaStoreTest, RollbackAfterInstallingCheckpointDoesNotAttachTheReplacementDisk) {
    origin.registration_fingerprint = "schema";
    origin.local_copy_id = "old-copy";
    MetadataReplicaStore store(Options());
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 1, {Upsert(1, "old")}));
    ASSERT_TRUE(WaitDurable(store, {1}));
    ASSERT_TRUE(store.ParkForRecovery());

    auto config = Config();
    config->SetStorageUri("rocksdb://" + root + "/source?async_queue_count=1");
    MetaRocksBackend source;
    ASSERT_EQ(EC_OK, source.Init("instance", config));
    ASSERT_EQ(EC_OK, source.Open());
    ASSERT_EQ(EC_OK, source.Put(nullptr, {1}, {{}}, {{{"BP#value", "replacement"}}}).front());
    ASSERT_TRUE(source.SyncAll());
    MetadataCheckpoint checkpoint;
    ASSERT_EQ(EC_OK, source.CreateCheckpoint(root + "/checkpoint", checkpoint));
    auto replacement = origin;
    replacement.history_id = "other";
    replacement.leader_epoch = 2;
    replacement.local_copy_id = "new-copy";
    ASSERT_EQ(EC_OK, store.BeginRecovery(replacement, {42}, "attempt"));
    ASSERT_EQ(EC_OK, store.LoadRecoveryBaseline("instance", "attempt", &checkpoint));
    ASSERT_EQ(EC_OK, store.ReceiveRecoveryBatch("instance", "attempt", 0, 43, {Upsert(1, "queued")}));
    store.CancelRecovery("instance", "attempt");
    ASSERT_TRUE(store.RestoreParkedReplica());
    store.CancelRecovery("instance", "attempt");
    EXPECT_EQ(EC_MISMATCH, store.ReceiveRecoveryBatch("instance", "attempt", 0, 44, {Upsert(1, "late")}));
    EXPECT_EQ(MetadataBackupQuality::kUnavailable, store.GetBackupStatus("instance").quality);
    MetadataStoreRuntime runtime;
    ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
    ASSERT_TRUE(runtime.local);
    EXPECT_FALSE(runtime.rocks);
    EXPECT_EQ("old-copy", runtime.origin.local_copy_id);
    EXPECT_EQ((std::vector<uint64_t>{1}), runtime.memory_progress);
    EXPECT_EQ((std::vector<uint64_t>{0}), runtime.durable_progress);
    EXPECT_EQ(1u, runtime.key_count);
    PropertyMapVector properties;
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, runtime.local->GetProperties(nullptr, {1}, {"BP#value"}, properties));
    EXPECT_EQ("old", properties[0].at("BP#value"));

    MetaRocksBackend disk;
    ASSERT_EQ(EC_OK, disk.Init("instance", Config()));
    ASSERT_EQ(EC_OK, disk.Open());
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, disk.GetProperties(nullptr, {1}, {"BP#value"}, properties));
    EXPECT_EQ("replacement", properties[0].at("BP#value"));
}

TEST_F(MetadataReplicaStoreTest, DiscardCommitsOnlyTheReplacementAndInvalidatesOldRecoveryTokens) {
    MetadataReplicaStore store(Options());
    ASSERT_NO_FATAL_FAILURE(LoadReplayBaseline(store));
    ASSERT_EQ(EC_OK, store.CompleteRecovery("instance", "token", {0, 0}));
    ASSERT_TRUE(store.ParkForRecovery());
    ASSERT_TRUE(store.RestoreParkedReplica());
    store.CancelRecovery("instance", "token");
    EXPECT_EQ(EC_MISMATCH, store.ReceiveRecoveryBatch("instance", "token", 0, 1, {Upsert(ReplayKey(0), "late")}));
    ASSERT_TRUE(store.ParkForRecovery());
    ASSERT_EQ(EC_OK, store.BeginRecovery(origin, {1, 0}, "retry"));
    ASSERT_EQ(EC_OK, store.LoadRecoveryBaseline("instance", "retry"));
    ASSERT_EQ(EC_OK, store.ReceiveRecoveryBatch("instance", "retry", 0, 2, {Upsert(ReplayKey(0), "new")}));
    ASSERT_EQ(EC_OK, store.CompleteRecovery("instance", "retry", {2, 0}));
    MetadataStoreRuntime runtime;
    EXPECT_EQ(EC_MISMATCH, store.TakeHotRuntime("instance", runtime));
    store.DiscardParkedReplica();
    EXPECT_FALSE(store.RestoreParkedReplica());
    ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
    EXPECT_EQ((std::vector<uint64_t>{2, 0}), runtime.memory_progress);
    EXPECT_TRUE(runtime.rocks);
    PropertyMapVector properties;
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
              runtime.local->GetProperties(nullptr, {ReplayKey(0)}, {"BP#value"}, properties));
    EXPECT_EQ("new", properties[0].at("BP#value"));
}

TEST_F(MetadataReplicaStoreTest, IncompleteReplicaCannotPartiallyParkAndStopDiscardsBothImages) {
    MetadataReplicaStore store(Options());
    origin.registration_fingerprint = "schema";
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    auto other = origin;
    other.instance_id = "second";
    ASSERT_EQ(EC_OK, store.BeginRecovery(other, {0}, "unfinished"));
    EXPECT_FALSE(store.ParkForRecovery());
    EXPECT_FALSE(store.HasParkedReplica());
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 1, {Upsert(1, "kept")}));
    store.ResetForRecovery();
    ASSERT_EQ(EC_OK, store.OpenInstance(other));
    ASSERT_TRUE(store.ParkForRecovery());
    ASSERT_EQ(EC_OK, store.BeginRecovery(other, {0}, "new"));
    store.Stop();
    EXPECT_FALSE(store.HasParkedReplica());
    EXPECT_FALSE(store.RestoreParkedReplica());
    EXPECT_FALSE(store.ParkForRecovery());
    MetaRocksBackend disk;
    ASSERT_EQ(EC_OK, disk.Init("second", Config()));
    EXPECT_EQ(EC_OK, disk.Open());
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

TEST_F(MetadataReplicaStoreTest, ParallelBaselineDiscardsCancelledImageAndMergesCountsBeforeReplay) {
    origin.registration_fingerprint = "registered";
    origin.lane_count = 3;
    auto options = Options();
    options.storage_uri = "rocksdb://" + root + "?capacity=16&num_shard_bits=3&num_item_mutex_shard_bits=2";
    options.recovery_scan_workers = 4;
    options.recovery_scan_batch_size = 13;
    size_t checks = 0;
    options.recovery_cancelled = [&] { return ++checks == 3; };
    KeyVector keys;
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    uint64_t bytes = 0;
    for (KeyType key = 1; key <= 41; ++key) {
        auto location = std::make_shared<CacheLocation>();
        location->set_id("loc");
        location->set_type(DataStorageType::DATA_STORAGE_TYPE_DUMMY);
        location->set_status(CLS_SERVING);
        location->set_spec_size(1);
        location->push_location_spec(LocationSpec("spec", "dummy://file?size=" + std::to_string(key)));
        keys.push_back(key);
        locations.push_back({{"loc", location}});
        properties.push_back({{"BP#value", std::to_string(key)}});
        bytes += key;
    }
    {
        auto config = Config();
        config->SetStorageUri(options.storage_uri + "&async_queue_count=3&rocksdb_async=true");
        config->SetMemoryPrimary(true);
        MetaRocksBackend rocks;
        ASSERT_EQ(EC_OK, rocks.Init("instance", config));
        ASSERT_EQ(EC_OK, rocks.Open());
        ASSERT_EQ(EC_OK, rocks.InitializeReplication(origin.history_id));
        ASSERT_EQ(EC_OK, rocks.SubmitRecoveryOrigin(origin));
        ASSERT_EQ(std::vector<ErrorCode>(keys.size(), EC_OK), rocks.Put(nullptr, keys, locations, properties));
        ASSERT_TRUE(rocks.SyncAll());
    }
    MetadataReplicaStore store(options);
    const std::vector<uint64_t> start{3, 7, 12};
    ASSERT_EQ(EC_OK, store.BeginRecovery(origin, start, "token"));
    const auto lane = HashKey(1) % start.size();
    auto target = start;
    ASSERT_EQ(EC_OK, store.ReceiveRecoveryBatch(
                         "instance", "token", lane, ++target[lane], {{MetadataMutationKind::kDelete, 1}}));
    EXPECT_EQ(EC_MISMATCH, store.LoadRecoveryBaseline("instance", "token"));
    const auto cancelled = store.GetRecoveryProgress("instance", "token");
    EXPECT_FALSE(cancelled.baseline_loaded);
    EXPECT_EQ(std::vector<uint64_t>(3, 0), cancelled.memory);
    EXPECT_EQ(target, cancelled.received);
    MetadataStoreRuntime runtime;
    EXPECT_EQ(EC_MISMATCH, store.TakeHotRuntime("instance", runtime));
    ASSERT_EQ(EC_OK, store.LoadRecoveryBaseline("instance", "token"));
    ASSERT_EQ(EC_OK, store.CompleteRecovery("instance", "token", target));
    ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
    EXPECT_EQ(MetadataBackupQuality::kGap, runtime.backup_status.quality);
    EXPECT_EQ(target, runtime.memory_progress);
    EXPECT_EQ(keys.size() - 1, runtime.key_count);
    EXPECT_EQ(keys.size() - 1, runtime.location_count);
    EXPECT_EQ(bytes - 1, runtime.storage_usage_by_type[ToIndex(DataStorageType::DATA_STORAGE_TYPE_DUMMY)]);
    CacheLocationMapVector recovered;
    PropertyMapVector values;
    auto expected = std::vector<ErrorCode>(keys.size(), EC_OK);
    expected.front() = EC_NOENT;
    ASSERT_EQ(expected, runtime.local->Get(nullptr, keys, recovered, values));
    for (size_t i = 1; i < keys.size(); ++i) {
        EXPECT_EQ(std::to_string(keys[i]), values.at(i).at("BP#value"));
        EXPECT_EQ(1u, recovered.at(i).count("loc"));
    }
}

TEST_F(MetadataReplicaStoreTest, RejectsOutOfRangeRecoveryWorkerCounts) {
    origin.registration_fingerprint = "registered";
    for (auto workers : {size_t{0}, MetaRocksBackend::kMaxRecoveryScanWorkers + 1}) {
        auto options = Options();
        options.recovery_scan_workers = workers;
        MetadataReplicaStore store(options);
        EXPECT_EQ(EC_BADARGS, store.BeginRecovery(origin, {0}, "token"));
        options = Options();
        options.recovery_replay_workers = workers;
        MetadataReplicaStore replay(options);
        EXPECT_EQ(EC_BADARGS, replay.BeginRecovery(origin, {0}, "token"));
    }
}

TEST_F(MetadataReplicaStoreTest, ParallelReplayOverlapsLanesAndPreservesOrderCountersAndConcurrentReceives) {
    auto options = Options();
    options.recovery_replay_workers = 2;
    MetadataReplicaStore store(options);
    ASSERT_NO_FATAL_FAILURE(LoadReplayBaseline(store));
    const auto first = ReplayKey(0), second = ReplayKey(1);
    const auto update = [](KeyType key, uint64_t bytes) {
        auto value = std::make_shared<CacheLocation>();
        value->set_id("loc");
        value->set_status(CLS_SERVING);
        value->set_type(DataStorageType::DATA_STORAGE_TYPE_DUMMY);
        value->set_spec_size(1);
        value->push_location_spec(LocationSpec("spec", "dummy://file?size=" + std::to_string(bytes)));
        return MetadataMutation(MetadataMutationKind::kUpsert, key,
                                RedisLocationCodec().SerializeToFieldMap({{"loc", value}}, {}));
    };
    ASSERT_EQ(EC_OK, store.ReceiveRecoveryBatch("instance", "token", 0, 1, {update(first, 10)}));
    ASSERT_EQ(EC_OK, store.ReceiveRecoveryBatch("instance", "token", 1, 1, {update(second, 20)}));
    ASSERT_EQ(EC_OK, store.ReceiveRecoveryBatch("instance", "token", 0, 1, {update(first, 99), update(first, 12)}));
    ASSERT_EQ(EC_OK, store.ReceiveRecoveryBatch("instance", "token", 1, 2, {{MetadataMutationKind::kDelete, second}}));
    ASSERT_EQ(EC_OK, store.ReceiveRecoveryBatch("instance", "token", 1, 3, {update(second, 30)}));
    std::promise<void> entered[2], release;
    auto zero = entered[0].get_future(), one = entered[1].get_future();
    auto released = release.get_future().share();
    std::atomic<size_t> calls[2]{{0}, {0}};
    store.SetBeforeReplayBatchHookForTesting("instance", [&](uint32_t lane) {
        if (calls[lane].fetch_add(1) == 0) {
            entered[lane].set_value();
            released.wait();
        }
    });
    auto result = std::async(std::launch::async, [&] { return store.CompleteRecovery("instance", "token", {2, 3}); });
    const auto zero_ready = zero.wait_for(std::chrono::seconds(5));
    const auto one_ready = one.wait_for(std::chrono::seconds(5));
    const auto during = store.GetRecoveryProgress("instance", "token");
    MetadataStoreRuntime runtime;
    const auto early = store.TakeHotRuntime("instance", runtime);
    const auto received = store.ReceiveRecoveryBatch("instance", "token", 0, 3, {Upsert(first, "late")});
    release.set_value();
    ASSERT_EQ(EC_OK, result.get());
    EXPECT_EQ(std::future_status::ready, zero_ready);
    EXPECT_EQ(std::future_status::ready, one_ready);
    EXPECT_FALSE(during.complete);
    EXPECT_EQ((std::vector<uint64_t>{0, 0}), during.memory);
    EXPECT_EQ((std::vector<uint64_t>{2, 3}), during.received);
    EXPECT_EQ(EC_MISMATCH, early);
    EXPECT_EQ(EC_OK, received);
    EXPECT_EQ(3u, calls[0].load());
    EXPECT_EQ(3u, calls[1].load());
    ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
    EXPECT_EQ((std::vector<uint64_t>{3, 3}), runtime.memory_progress);
    EXPECT_EQ(MetadataBackupQuality::kGap, runtime.backup_status.quality);
    EXPECT_EQ(2u, runtime.key_count);
    EXPECT_EQ(2u, runtime.location_count);
    EXPECT_EQ(42u, runtime.storage_usage_by_type[ToIndex(DataStorageType::DATA_STORAGE_TYPE_DUMMY)]);
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), runtime.local->Get(nullptr, {first, second}, locations, properties));
    EXPECT_EQ("late", properties.at(0).at("BP#value"));
}

TEST_F(MetadataReplicaStoreTest, ParallelReplayDiscardsPartiallyAppliedImageOnMalformedBatch) {
    auto options = Options();
    options.recovery_replay_workers = 4;
    MetadataReplicaStore store(options);
    ASSERT_NO_FATAL_FAILURE(LoadReplayBaseline(store));
    const auto first = ReplayKey(0), second = ReplayKey(1);
    ASSERT_EQ(EC_OK, store.ReceiveRecoveryBatch("instance", "token", 0, 1, {Upsert(first, "first")}));
    ASSERT_EQ(EC_OK, store.ReceiveRecoveryBatch("instance", "token", 1, 1, {Upsert(second, "other")}));
    const MetadataMutation invalid{MetadataMutationKind::kUpsert, first, {{"L#broken", "bad-location"}}};
    ASSERT_EQ(EC_OK, store.ReceiveRecoveryBatch("instance", "token", 0, 2, {invalid}));
    EXPECT_EQ(EC_BADARGS, store.CompleteRecovery("instance", "token", {2, 1}));
    ExpectFailedReplay(store);
}

TEST_F(MetadataReplicaStoreTest, ParallelReplayDrainsThrowingWorkerAndRejectsHandoff) {
    auto options = Options();
    options.recovery_replay_workers = 2;
    MetadataReplicaStore store(options);
    ASSERT_NO_FATAL_FAILURE(LoadReplayBaseline(store));
    for (uint32_t lane = 0; lane < 2; ++lane) {
        ASSERT_EQ(EC_OK, store.ReceiveRecoveryBatch("instance", "token", lane, 1, {Upsert(ReplayKey(lane), "value")}));
    }
    store.SetBeforeReplayBatchHookForTesting("instance", [](uint32_t lane) {
        if (lane == 1) {
            throw EC_ERROR;
        }
    });
    EXPECT_EQ(EC_ERROR, store.CompleteRecovery("instance", "token", {1, 1}));
    ExpectFailedReplay(store);
}

TEST_F(MetadataReplicaStoreTest, ParallelReplayCancelsWhileAGroupIsInFlight) {
    auto options = Options();
    options.recovery_replay_workers = 2;
    MetadataReplicaStore store(options);
    ASSERT_NO_FATAL_FAILURE(LoadReplayBaseline(store));
    for (uint32_t lane = 0; lane < 2; ++lane) {
        ASSERT_EQ(EC_OK, store.ReceiveRecoveryBatch("instance", "token", lane, 1, {Upsert(ReplayKey(lane), "value")}));
    }
    store.SetBeforeReplayBatchHookForTesting("instance", [&](uint32_t) { store.CancelRecovery("instance", "token"); });
    EXPECT_EQ(EC_MISMATCH, store.CompleteRecovery("instance", "token", {1, 1}));
    ExpectFailedReplay(store);
}

TEST_F(MetadataReplicaStoreTest, ParallelReplayYieldsAtRecordBudgetThenResumesTheRemainingGroup) {
    auto options = Options();
    options.recovery_replay_workers = 2;
    MetadataReplicaStore store(options);
    ASSERT_NO_FATAL_FAILURE(LoadReplayBaseline(store));
    constexpr size_t batch_size = 4096;
    for (size_t i = 0; i < 8; ++i) {
        for (uint32_t lane = 0; lane < 2; ++lane) {
            const MetadataMutation erase{MetadataMutationKind::kDelete, ReplayKey(lane)};
            ASSERT_EQ(EC_OK, store.ReceiveRecoveryBatch("instance", "token", lane, i * batch_size + 1,
                                                       std::vector<MetadataMutation>(batch_size, erase)));
        }
    }
    ASSERT_EQ(EC_OK, store.ReceiveRecoveryBatch("instance", "token", 0, 32769, {Upsert(ReplayKey(0), "tail")}));
    const std::vector<uint64_t> target{32769, 32768};
    EXPECT_EQ(EC_TIMEOUT, store.CompleteRecovery("instance", "token", target));
    const auto pending = store.GetRecoveryProgress("instance", "token");
    EXPECT_FALSE(pending.complete);
    EXPECT_FALSE(pending.failed);
    EXPECT_EQ((std::vector<uint64_t>{32768, 32768}), pending.memory);
    EXPECT_EQ(target, pending.received);
    MetadataStoreRuntime runtime;
    EXPECT_EQ(EC_MISMATCH, store.TakeHotRuntime("instance", runtime));
    ASSERT_EQ(EC_OK, store.CompleteRecovery("instance", "token", target));
    ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
    EXPECT_EQ(target, runtime.memory_progress);
    EXPECT_EQ(1u, runtime.key_count);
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

TEST_F(MetadataReplicaStoreTest, RebindQuarantinesPendingRemovalUntilTheNextTakeover) {
    auto options = Options();
    options.max_instances = 2;
    MetadataReplicaStore store(options);
    origin.registration_fingerprint = "schema";
    origin.local_copy_id = "copy";
    auto old = origin;
    old.instance_id = "old";
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    ASSERT_EQ(EC_OK, store.OpenInstance(old));
    ASSERT_EQ(EC_OK, store.ApplyBatch("old", 0, 1, {Upsert(7, "evidence")}));
    auto next = origin;
    next.source_id = "B";
    next.leader_epoch = 2;
    next.history_id = "new";
    next.instance_generation = "new:instance";
    EXPECT_EQ(EC_MISMATCH, store.RebindHotReplica({next}, {}, {"old"}));
    store.DisableRetiredReads({"old"});
    CompactLocationsPerKey locations;
    std::vector<ErrorCode> errors;
    EXPECT_EQ(EC_INSTANCE_NOT_EXIST, store.ReadLocations("old", {7}, locations, errors));
    MetadataStoreRuntime evidence;
    EXPECT_EQ(EC_MISMATCH, store.TakeHotRuntime("old", evidence));
    EXPECT_EQ(EC_MISMATCH, store.RebindHotReplica({next}, {"old"}, {"old"}));
    EXPECT_EQ(EC_BADARGS, store.RebindHotReplica({next}, {}, {"old", "old"}));
    EXPECT_EQ(EC_MISMATCH, store.RebindHotReplica({next}, {"instance"}, {"old"}));
    ASSERT_EQ(EC_OK, store.RebindHotReplica({next}, {}, {"old"}));
    EXPECT_EQ(EC_SERVICE_NOT_LEADER, store.ReadLocations("old", {7}, locations, errors));
    EXPECT_TRUE(store.IsRetiring("old"));
    EXPECT_EQ(EC_MISMATCH, store.OpenInstance(old));
    EXPECT_EQ(EC_MISMATCH, store.BeginRecovery(old, {0}, "attempt"));
    auto extra = origin;
    extra.instance_id = "extra";
    EXPECT_EQ(EC_OUT_OF_LIMIT, store.OpenInstance(extra));
    EXPECT_EQ(EC_OUT_OF_LIMIT, store.BeginRecovery(extra, {0}, "attempt"));
    EXPECT_TRUE(store.GetProgress("old").first.empty());
    EXPECT_NE(EC_OK, store.ApplyBatch("old", 0, 2, {Upsert(7, "late")}));
    std::vector<MetadataReplicationOrigin> hot;
    ASSERT_EQ(EC_OK, store.GetHotOrigins(hot));
    ASSERT_EQ(1u, hot.size());
    EXPECT_EQ("instance", hot.front().instance_id);
    ASSERT_TRUE(store.ParkForRecovery());
    ASSERT_TRUE(store.RestoreParkedReplica());
    ASSERT_EQ(EC_OK, store.GetHotOrigins(hot, true));
    EXPECT_EQ(2u, hot.size());
    EXPECT_EQ(EC_NOENT, store.TakeHotRuntime("old", evidence));
    ASSERT_EQ(EC_OK, store.TakeHotRuntime("old", evidence, true));
    EXPECT_EQ(1u, evidence.key_count);
    EXPECT_EQ((std::vector<uint64_t>{1}), evidence.memory_progress);
    EXPECT_EQ(old.history_id, evidence.origin.history_id);
    EXPECT_FALSE(store.IsRetiring("old"));
    MetadataStoreRuntime live;
    ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", live));
    EXPECT_EQ(next.history_id, live.origin.history_id);
}

TEST_F(MetadataReplicaStoreTest, OnlyConfirmedRetirementClearsQuarantinedCopyFromDisk) {
    origin.registration_fingerprint = "schema";
    origin.local_copy_id = "copy";
    auto live = origin;
    live.instance_id = "live";
    MetadataReplicaStore store(Options());
    auto missed = origin;
    missed.instance_id = "missed";
    ASSERT_EQ(EC_OK, store.OpenInstance(missed));
    store.ConfirmInitialOrigin(missed);
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    ASSERT_EQ(EC_OK, store.OpenInstance(live));
    store.ConfirmInitialOrigin(origin);
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 1, {Upsert(7, "evidence")}));
    ASSERT_TRUE(WaitDurable(store, {1}));
    live.source_id = "B";
    live.leader_epoch = 2;
    live.history_id = "new";
    live.instance_generation = "new:live";
    store.DisableRetiredReads({"instance", "missed"});
    ASSERT_EQ(EC_OK, store.RebindHotReplica({live}, {}, {"instance", "missed"}));
    store.ReleaseMissingDeletes({"missed", "live"});
    std::vector<MetadataReplicationOrigin> copies;
    ASSERT_EQ(EC_OK, store.GetHotOrigins(copies, true));
    EXPECT_EQ(2u, copies.size());
    ASSERT_EQ(EC_OK, store.GetHotOrigins(copies));
    ASSERT_EQ(1u, copies.size());
    EXPECT_EQ("live", copies.front().instance_id);
    store.DiscardRetired({"instance"});
    MetadataStoreRuntime denied;
    EXPECT_EQ(EC_NOENT, store.TakeHotRuntime("instance", denied, true));
    store.Stop();
    MetadataReplicationOrigin disk;
    EXPECT_EQ(EC_NOENT, store.ReadLocalOrigin("instance", disk));
    ASSERT_EQ(EC_OK, store.ReadLocalOrigin("missed", disk));
    EXPECT_EQ(missed.history_id, disk.history_id);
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

TEST_F(MetadataReplicaStoreTest, ReplicaStorageUriBoundsQueueWaitForBothAdmissionPaths) {
    origin.registration_fingerprint = "registered";
    for (const auto *value : {"", "-1", "100ms", "5001", "4294967296"}) {
        auto options = Options();
        options.storage_uri += std::string("&replica_queue_wait_ms=") + value;
        MetadataReplicaStore store(options);
        EXPECT_EQ(EC_BADARGS, store.OpenInstance(origin));
        EXPECT_EQ(EC_BADARGS, store.BeginRecovery(origin, {0}, "token"));
    }
    auto options = Options();
    options.storage_uri += "&replica_queue_wait_ms=0";
    MetadataReplicaStore store(options);
    EXPECT_EQ(EC_OK, store.OpenInstance(origin));
}

TEST_F(MetadataReplicaStoreTest, SyncRecoveryRequiresCompletedWritesThroughTheReplayCut) {
    auto options = Options();
    options.storage_uri += "&replica_sync_recovery=true&rocksdb_wal_zstd=true&rocksdb_write_buffer_mib=32";
    MetadataReplicaStore store(options);
    ASSERT_NO_FATAL_FAILURE(LoadReplayBaseline(store, 50));
    std::promise<void> release;
    BlockWriter(store, release);
    ASSERT_EQ(EC_OK, store.ReceiveRecoveryBatch("instance", "token", 0, 51, {Upsert(ReplayKey(0), "x")}));
    auto replay = std::async(std::launch::async, [&] { return store.CompleteRecovery("instance", "token", {51, 0}); });
    const bool applied = WaitMemory(store, {51, 0});
    const auto pending = replay.wait_for(std::chrono::milliseconds(40));
    const bool premature = store.GetRecoveryProgress("instance", "token").complete;
    release.set_value();
    EXPECT_EQ(EC_OK, replay.get());
    EXPECT_TRUE(applied);
    EXPECT_FALSE(premature);
    EXPECT_EQ(std::future_status::timeout, pending);
    EXPECT_TRUE(store.GetRecoveryProgress("instance", "token").complete);
    EXPECT_EQ(0u, store.GetProgress("instance").second.at(0));
    EXPECT_EQ(0u, store.GetBackupStatus("instance").dropped_batches);
}

TEST_F(MetadataReplicaStoreTest, SyncRecoveryRejectsDiskGapAndInvalidSettings) {
    auto invalid = Options();
    invalid.storage_uri += "&replica_sync_recovery=maybe";
    MetadataReplicaStore bad(invalid);
    EXPECT_EQ(EC_BADARGS, bad.OpenInstance(origin));
    auto options = Options();
    options.storage_uri += "&replica_sync_recovery=true&async_max_size=1";
    MetadataReplicaStore store(options);
    ASSERT_NO_FATAL_FAILURE(LoadReplayBaseline(store));
    const auto key = ReplayKey(0);
    ASSERT_EQ(EC_OK, store.ReceiveRecoveryBatch("instance", "token", 0, 1, {Upsert(key, "a"), Upsert(key, "b")}));
    EXPECT_NE(EC_OK, store.CompleteRecovery("instance", "token", {2, 0}));
    EXPECT_TRUE(store.GetRecoveryProgress("instance", "token").failed);
    EXPECT_FALSE(store.GetRecoveryProgress("instance", "token").complete);
    MetadataStoreRuntime runtime;
    EXPECT_NE(EC_OK, store.TakeHotRuntime("instance", runtime));
}

TEST_F(MetadataReplicaStoreTest, TemporaryPressureRetriesOnlyTheUnappliedSuffixOnDisk) {
    auto options = Options();
    options.storage_uri += "&async_max_size=1&replica_queue_wait_ms=5000";
    origin.lane_count = 2;
    MetadataReplicaStore store(options);
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    std::promise<void> release;
    BlockWriter(store, release);
    const auto key = ReplayKey(0), other = ReplayKey(1);
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 1, {Upsert(key, "first")}));
    auto applying = std::async(std::launch::async, [&] {
        return store.ApplyBatch("instance", 0, 1, {Upsert(key, "duplicate"), Upsert(key, "second")});
    });
    const bool applied = WaitMemory(store, {2, 0});
    const auto pending = applying.wait_for(std::chrono::milliseconds(0));
    const auto independent = store.ApplyBatch("instance", 1, 1, {Upsert(other, "independent")});
    release.set_value();
    ASSERT_EQ(EC_OK, applying.get());
    EXPECT_TRUE(applied);
    EXPECT_EQ(std::future_status::timeout, pending);
    EXPECT_EQ(EC_OK, independent);
    EXPECT_TRUE(WaitDurable(store, {2, 1}));
    EXPECT_EQ(0u, store.GetBackupStatus("instance").dropped_batches);
    MetadataStoreRuntime runtime;
    ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
    ASSERT_NE(nullptr, runtime.rocks);
    EXPECT_EQ(2u, runtime.key_count);
    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), runtime.rocks->GetProperties(nullptr, {key}, {"BP#value"}, properties));
    EXPECT_EQ("second", properties.at(0).at("BP#value"));
}

TEST_F(MetadataReplicaStoreTest, ParallelReplayDrainsTemporaryPressureWithoutInventingDurableBaseline) {
    auto options = Options();
    options.storage_uri += "&async_max_size=1&replica_queue_wait_ms=5000";
    options.recovery_replay_workers = 2;
    MetadataReplicaStore store(options);
    ASSERT_NO_FATAL_FAILURE(LoadReplayBaseline(store, 100));
    std::promise<void> release;
    BlockWriter(store, release);
    const auto key = ReplayKey(0);
    ASSERT_EQ(EC_OK, store.ReceiveRecoveryBatch("instance", "token", 0, 101, {Upsert(key, "first")}));
    ASSERT_EQ(EC_OK, store.ReceiveRecoveryBatch("instance", "token", 1, 1, {Upsert(ReplayKey(1), "other")}));
    ASSERT_EQ(EC_OK, store.ReceiveRecoveryBatch("instance", "token", 0, 102, {Upsert(key, "second")}));
    auto replay = std::async(std::launch::async, [&] { return store.CompleteRecovery("instance", "token", {102, 1}); });
    const bool applied = WaitMemory(store, {102, 1});
    const auto pending = replay.wait_for(std::chrono::milliseconds(0));
    release.set_value();
    ASSERT_EQ(EC_OK, replay.get());
    EXPECT_TRUE(applied);
    EXPECT_EQ(std::future_status::timeout, pending);
    MetadataStoreRuntime runtime;
    ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
    ASSERT_NE(nullptr, runtime.rocks);
    ASSERT_TRUE(runtime.rocks->SyncAll());
    EXPECT_EQ(0u, runtime.backup_status.dropped_batches);
    EXPECT_EQ(MetadataBackupQuality::kGap, runtime.backup_status.quality);
    std::string history;
    uint64_t durable = 1;
    ASSERT_EQ(EC_OK, runtime.rocks->GetReplicationProgress(0, history, durable));
    EXPECT_EQ(0u, durable);
    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), runtime.rocks->GetProperties(nullptr, {key}, {"BP#value"}, properties));
    EXPECT_EQ("second", properties.at(0).at("BP#value"));
}

TEST_F(MetadataReplicaStoreTest, PromotionInterruptsFullQueueWaitWithoutWaitingForDisk) {
    auto options = Options();
    options.storage_uri += "&async_max_size=1&replica_queue_wait_ms=5000";
    MetadataReplicaStore store(options);
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    std::promise<void> release;
    BlockWriter(store, release);
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 1, {Upsert(1, "first")}));
    auto applying = std::async(std::launch::async, [&] {
        return store.ApplyBatch("instance", 0, 2, {Upsert(2, "second")});
    });
    const bool applied = WaitMemory(store, {2});
    MetadataStoreRuntime runtime;
    auto transfer = std::async(std::launch::async, [&] { return store.TakeHotRuntime("instance", runtime); });
    const auto interrupted = transfer.wait_for(std::chrono::seconds(2));
    release.set_value();
    EXPECT_EQ(EC_OK, applying.get());
    ASSERT_EQ(EC_OK, transfer.get());
    EXPECT_TRUE(applied);
    EXPECT_EQ(std::future_status::ready, interrupted);
    EXPECT_EQ((std::vector<uint64_t>{2}), runtime.memory_progress);
    EXPECT_EQ(1u, runtime.backup_status.dropped_batches);
    EXPECT_EQ(MetadataBackupQuality::kGap, runtime.backup_status.quality);
}

TEST_F(MetadataReplicaStoreTest, ExpiredWaitAndOversizedBatchLeaveMemoryAvailableAndGapVisible) {
    auto options = Options();
    options.storage_uri += "&async_max_size=1&replica_queue_wait_ms=1";
    MetadataReplicaStore store(options);
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    std::promise<void> release;
    BlockWriter(store, release);
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 1, {Upsert(1, "first")}));
    EXPECT_EQ(EC_OK, store.ApplyBatch("instance", 0, 2, {Upsert(2, "timed-out")}));
    EXPECT_EQ(EC_OK, store.ApplyBatch("instance", 0, 3, {Upsert(3, "still-full")}));
    release.set_value();
    ASSERT_TRUE(WaitDurable(store, {1}));
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 4, {Upsert(4, "a"), Upsert(5, "b")}));
    EXPECT_EQ(3u, store.GetBackupStatus("instance").dropped_batches);
    EXPECT_EQ(MetadataBackupQuality::kGap, store.GetBackupStatus("instance").quality);
    EXPECT_EQ((std::vector<uint64_t>{5}), store.GetProgress("instance").first);
    EXPECT_EQ((std::vector<uint64_t>{1}), store.GetProgress("instance").second);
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

TEST_F(MetadataReplicaStoreTest, HotCountersTrackOnlyAffectedLocationsAcrossOverlappingBatches) {
    MetadataReplicaStore store(Options());
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    constexpr auto dummy = DataStorageType::DATA_STORAGE_TYPE_DUMMY;
    constexpr auto nfs = DataStorageType::DATA_STORAGE_TYPE_NFS;
    const auto update = [](KeyType key, const std::string &id, DataStorageType type, size_t bytes) {
        auto location = std::make_shared<CacheLocation>();
        location->set_id(id);
        location->set_type(type);
        location->set_status(CLS_SERVING);
        location->set_spec_size(1);
        const auto scheme = type == DataStorageType::DATA_STORAGE_TYPE_NFS ? "nfs" : "dummy";
        location->push_location_spec(
            LocationSpec("spec", std::string(scheme) + "://file?size=" + std::to_string(bytes)));
        return MetadataMutation(
            MetadataMutationKind::kUpsert, key, RedisLocationCodec().SerializeToFieldMap({{id, location}}, {}));
    };
    ASSERT_EQ(EC_OK,
              store.ApplyBatch(
                  "instance", 0, 1, {update(1, "a", dummy, 10), update(1, "b", dummy, 20), update(1, "c", dummy, 30)}));
    ASSERT_EQ(EC_OK,
              store.ApplyBatch("instance",
                               0,
                               3,
                               {update(1, "ignored", dummy, 100),
                                update(1, "a", nfs, 11),
                                Upsert(1, "property"),
                                {MetadataMutationKind::kDeleteLocations, 1, {}, {"L#b", "L#b", "L#missing"}},
                                update(2, "only", dummy, 40),
                                {MetadataMutationKind::kDeleteLocations, 2, {}, {"L#only", "L#only"}},
                                {MetadataMutationKind::kDeleteLocations, 3, {}, {"L#missing"}}}));
    MetadataStoreRuntime runtime;
    ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
    EXPECT_EQ(2u, runtime.key_count);
    EXPECT_EQ(2u, runtime.location_count);
    EXPECT_EQ(30u, runtime.storage_usage_by_type[ToIndex(dummy)]);
    EXPECT_EQ(11u, runtime.storage_usage_by_type[ToIndex(nfs)]);
    EXPECT_EQ(std::vector<uint64_t>{9}, runtime.memory_progress);
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), runtime.local->Get(nullptr, {1, 2}, locations, properties));
    EXPECT_EQ("property", properties[0].at("BP#value"));
    ASSERT_EQ(2u, locations[0].size());
    EXPECT_EQ(nfs, locations[0].at("a")->type());
    EXPECT_EQ(dummy, locations[0].at("c")->type());
    EXPECT_TRUE(locations[1].empty());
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
