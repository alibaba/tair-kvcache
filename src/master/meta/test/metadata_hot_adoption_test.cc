#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <unistd.h>

#include "src/master/common/env_util.h"
#include "src/master/common/request_context.h"
#include "src/master/common/unittest.h"
#include "src/master/config/meta_indexer_config.h"
#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/meta/common.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/meta_indexer_manager.h"
#include "src/master/meta/meta_local_backend.h"
#include "src/master/meta/meta_rocks_backend.h"
#include "src/master/meta/metadata_replica_store.h"
#include "src/master/meta/utils.h"

namespace kv_cache_manager {
namespace {
using namespace std::chrono_literals;

class WriteGate {
public:
    ErrorCode Wait() {
        std::unique_lock lock(mutex_);
        entered_ = true;
        changed_.notify_all();
        changed_.wait(lock, [this] { return released_; });
        return EC_OK;
    }
    bool Entered() {
        std::unique_lock lock(mutex_);
        return changed_.wait_for(lock, 5s, [this] { return entered_; });
    }
    void Release() {
        std::lock_guard lock(mutex_);
        released_ = true;
        changed_.notify_all();
    }

private:
    std::mutex mutex_;
    std::condition_variable changed_;
    bool entered_ = false;
    bool released_ = false;
};

struct ReleaseOnExit {
    std::shared_ptr<WriteGate> gate;
    ~ReleaseOnExit() { gate->Release(); }
};

class NoRecoveryLocal : public MetaLocalBackend {
public:
    ErrorCode Open() noexcept override {
        ++opens;
        return MetaLocalBackend::Open();
    }
    ErrorCode ListKeys(RequestContext *, const std::string &, int64_t, std::string &, KeyVector &) noexcept override {
        ++scans;
        return EC_ERROR;
    }
    ErrorCode ScanLocationsForMaintenance(RequestContext *,
                                          const std::string &,
                                          int64_t,
                                          MaintenanceScanBatch &) noexcept override {
        ++scans;
        return EC_ERROR;
    }
    size_t opens = 0;
    size_t scans = 0;
};

class MetadataHotAdoptionTest : public testing::Test {
protected:
    void SetUp() override {
        static std::atomic<unsigned> sequence{0};
        const auto *temporary = std::getenv("TEST_TMPDIR");
        root_ = std::string(temporary ? temporary : "/tmp") + "/metadata-hot-adoption-" + std::to_string(getpid()) +
                "-" + std::to_string(sequence++);
        origin_ = {"column", "source", "history", "instance", "registration", "empty", 1, 1, 1};
    }
    void TearDown() override {
        std::error_code ignored;
        std::filesystem::remove_all(root_, ignored);
    }
    MetadataReplicaStore::Options Options() const {
        return {"rocksdb://" + root_ + "?capacity=32&num_shard_bits=0&num_item_mutex_shard_bits=2", 8};
    }
    std::shared_ptr<MetaIndexerConfig> Config() const {
        auto storage = std::make_shared<MetaStorageBackendConfig>(META_CACHED_BACKEND_TYPE_STR);
        storage->SetStorageUri(Options().storage_uri + "&persistent_type=rocksdb&cache_type=local");
        storage->SetMemoryPrimary(true);
        auto config = std::make_shared<MetaIndexerConfig>(1000, 4, 16, storage);
        config->SetPersistMetaDataIntervalTimeMs(0);
        return config;
    }
    static CacheLocationConstPtr Location(const std::string &id, uint64_t bytes = 0) {
        auto location = std::make_shared<CacheLocation>();
        location->set_id(id);
        location->set_type(DataStorageType::DATA_STORAGE_TYPE_DUMMY);
        location->set_status(CLS_SERVING);
        location->set_spec_size(1);
        location->push_location_spec(LocationSpec("spec", "dummy://file?size=" + std::to_string(bytes)));
        return location;
    }
    static MetadataMutation Mutation(KeyType key, std::string value, const std::string &id = "first") {
        return {MetadataMutationKind::kPut,
                key,
                RedisLocationCodec().SerializeToFieldMap({{id, Location(id, 30)}}, {{"BP#value", std::move(value)}})};
    }
    static MetaCacheBaseBackend *ServingLocal(MetaIndexer &indexer) {
        auto &backend = *indexer.backend_manager_;
        return backend.cache_backend_ ? backend.cache_backend_.get()
                                      : dynamic_cast<MetaCacheBaseBackend *>(backend.persistent_backend_.get());
    }
    static bool ExerciseServingIndexer(MetaIndexer &indexer) {
        RequestContext context("hot-adoption");
        CacheLocationMapVector locations;
        PropertyMapVector properties;
        if (indexer.IsRecovering() || indexer.Get(&context, {1}, locations, properties).ec != EC_OK ||
            locations.size() != 1 || locations[0].count("first") != 1 || properties[0].at("BP#value") != "replicated") {
            return false;
        }
        CacheLocationMapVector added{{{"second", Location("second")}}};
        PropertyMapVector added_properties{{{"BP#value", "new-role"}}};
        if (indexer.Put(&context, {2}, added, added_properties).ec != EC_OK) {
            return false;
        }
        const auto result = indexer.ReadModifyWriteBlock(
            &context,
            {1},
            [](const LocationIdVector &, ErrorCode error, size_t, PropertyMap &fields, CacheLocationMap &updates) {
                if (error != EC_OK) {
                    return ModifierResult{MA_FAIL, error};
                }
                updates.emplace("updated", Location("updated"));
                fields["BP#value"] = "new-role";
                return ModifierResult{MA_OK, EC_OK};
            });
        return result.ec == EC_OK && indexer.GetKeyCount() == 2 && indexer.GetLocationCount() == 3;
    }

    std::string root_;
    MetadataReplicationOrigin origin_;
};

TEST_F(MetadataHotAdoptionTest, StorageStatsFollowTheDatabaseAcrossHotTakeover) {
    MetadataReplicaStore store(Options());
    ASSERT_EQ(EC_OK, store.OpenInstance(origin_));
    auto neighbor = origin_;
    neighbor.instance_id = "neighbor";
    ASSERT_EQ(EC_OK, store.OpenInstance(neighbor));
    const auto snapshot = store.GetRocksStorageStats();
    ASSERT_EQ(2u, snapshot.size());
    const auto &standby = snapshot.at("instance");
    EXPECT_TRUE(standby.available);
    EXPECT_FALSE(standby.persistent_failure);
    EXPECT_NE(snapshot.at("neighbor").directory, standby.directory);

    MetadataStoreRuntime runtime;
    ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
    ASSERT_NE(nullptr, runtime.rocks);
    EXPECT_EQ(runtime.rocks->GetDatabasePath(), standby.directory);
    const auto remaining = store.GetRocksStorageStats();
    ASSERT_EQ(1u, remaining.size());
    EXPECT_EQ(1u, remaining.count("neighbor"));
    MetaIndexer indexer;
    MetaRocksBackend::StorageStats stats;
    EXPECT_FALSE(indexer.GetRocksStorageStats(stats));
    ASSERT_EQ(EC_OK, indexer.InitFromHotRuntime(Config(), runtime));
    ASSERT_TRUE(indexer.GetRocksStorageStats(stats));
    EXPECT_TRUE(stats.available);
    EXPECT_FALSE(stats.persistent_failure);
    EXPECT_EQ(standby.directory, stats.directory);
}

TEST_F(MetadataHotAdoptionTest, BlockedDiskDoesNotDelayTransferAdoptionOrNativeRequests) {
    auto store = std::make_unique<MetadataReplicaStore>(Options());
    ASSERT_EQ(EC_OK, store->OpenInstance(origin_));
    MetaIndexer indexer;
    auto gate = std::make_shared<WriteGate>();
    ReleaseOnExit release{gate};
    store->SetBeforeWriteHookForTesting("instance", 0, [gate] { return gate->Wait(); });
    ASSERT_EQ(EC_OK, store->ApplyBatch("instance", 0, 1, {Mutation(1, "replicated")}));
    ASSERT_TRUE(gate->Entered());
    auto transfer = std::async(std::launch::async, [&] {
        MetadataStoreRuntime runtime;
        if (store->TakeHotRuntime("instance", runtime) != EC_OK) {
            return false;
        }
        auto *local = runtime.local.get();
        auto *rocks = runtime.rocks.get();
        const auto adopted = indexer.InitFromHotRuntime(Config(), runtime);
        store.reset();
        return adopted == EC_OK && !runtime.local && !runtime.rocks && ServingLocal(indexer) == local &&
               indexer.GetKeyCount() == 1 && indexer.GetLocationCount() == 1 &&
               indexer.GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_DUMMY) == 30 &&
               indexer.backend_manager_->persistent_backend_.get() == rocks && ExerciseServingIndexer(indexer);
    });
    const auto completed = transfer.wait_for(1s);
    gate->Release();
    EXPECT_EQ(std::future_status::ready, completed);
    ASSERT_TRUE(transfer.get());
    ASSERT_TRUE(indexer.SyncAll());
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              indexer.backend_manager_->persistent_backend_->Get(nullptr, {1}, locations, properties));
    EXPECT_EQ("new-role", properties[0].at("BP#value"));
    EXPECT_EQ(2, locations[0].size());
}

TEST_F(MetadataHotAdoptionTest, BlockedDiskLaneDoesNotDelayOtherLanesOrHotTransfer) {
    origin_.lane_count = 2;
    MetadataReplicaStore store(Options());
    ASSERT_EQ(EC_OK, store.OpenInstance(origin_));
    MetadataStoreRuntime runtime;
    auto gate = std::make_shared<WriteGate>();
    std::future<bool> transferred;
    ReleaseOnExit release{gate};
    store.SetBeforeWriteHookForTesting("instance", 0, [gate] { return gate->Wait(); });
    KeyType blocked_key = 0;
    while (HashKey(blocked_key) % origin_.lane_count != 0) {
        ++blocked_key;
    }
    KeyType independent_key = 0;
    while (HashKey(independent_key) % origin_.lane_count != 1) {
        ++independent_key;
    }
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 1, {Mutation(blocked_key, "first")}));
    ASSERT_TRUE(gate->Entered());
    transferred = std::async(std::launch::async, [&] {
        if (store.ApplyBatch("instance", 1, 1, {Mutation(independent_key, "independent")}) != EC_OK) {
            return false;
        }
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        while (store.GetProgress("instance").second != std::vector<uint64_t>{0, 1}) {
            if (std::chrono::steady_clock::now() >= deadline) {
                return false;
            }
            std::this_thread::sleep_for(1ms);
        }
        return store.ApplyBatch("instance", 0, 2, {Mutation(blocked_key, "latest")}) == EC_OK &&
               store.TakeHotRuntime("instance", runtime) == EC_OK;
    });
    const auto completed = transferred.wait_for(7s);
    if (completed != std::future_status::ready) {
        gate->Release();
    }
    ASSERT_EQ(std::future_status::ready, completed);
    ASSERT_TRUE(transferred.get());
    EXPECT_EQ((std::vector<uint64_t>{2, 1}), runtime.memory_progress);
    EXPECT_EQ((std::vector<uint64_t>{0, 1}), runtime.durable_progress);
    EXPECT_EQ(2, runtime.key_count);
    EXPECT_EQ(2, runtime.location_count);
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
              runtime.local->Get(nullptr, {blocked_key, independent_key}, locations, properties));
    EXPECT_EQ("latest", properties[0].at("BP#value"));
    EXPECT_EQ("independent", properties[1].at("BP#value"));
}

TEST_F(MetadataHotAdoptionTest, FullBlockedBackupQueueDoesNotRejectNativeRequestsAfterTakeover) {
    auto options = Options();
    options.storage_uri += "&async_max_size=1";
    MetadataReplicaStore store(options);
    ASSERT_EQ(EC_OK, store.OpenInstance(origin_));
    auto window = std::make_shared<MetadataReplicationBuffer>();
    auto serving_origin = origin_;
    serving_origin.source_id = "new-primary";
    serving_origin.history_id = "new-history";
    serving_origin.leader_epoch = 2;
    ASSERT_EQ(EC_OK, window->RegisterInstance("instance", serving_origin));
    MetaIndexer indexer;
    auto gate = std::make_shared<WriteGate>();
    std::future<bool> served;
    ReleaseOnExit release{gate};
    store.SetBeforeWriteHookForTesting("instance", 0, [gate] { return gate->Wait(); });
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 1, {Mutation(1, "replicated")}));
    ASSERT_TRUE(gate->Entered());
    served = std::async(std::launch::async, [&] {
        MetadataStoreRuntime runtime;
        return store.TakeHotRuntime("instance", runtime) == EC_OK &&
               indexer.InitFromHotRuntime(Config(), runtime) == EC_OK &&
               indexer.backend_manager_->SetMutationObserver(window) == EC_OK && ExerciseServingIndexer(indexer);
    });
    const auto completed = served.wait_for(5s);
    if (completed != std::future_status::ready) {
        gate->Release();
    }
    ASSERT_EQ(std::future_status::ready, completed);
    ASSERT_TRUE(served.get());
    int64_t dropped = 0;
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (dropped == 0 && std::chrono::steady_clock::now() < deadline) {
        dropped += indexer.backend_manager_->GetAsyncWriteStats().dropped_key_count;
        if (dropped == 0) {
            std::this_thread::sleep_for(1ms);
        }
    }
    EXPECT_GT(dropped, 0);
    RequestContext context("full-backup-queue");
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ(EC_OK, indexer.Get(&context, {1, 2}, locations, properties).ec);
    EXPECT_EQ("new-role", properties[0].at("BP#value"));
    EXPECT_EQ("new-role", properties[1].at("BP#value"));
}

TEST_F(MetadataHotAdoptionTest, HotDeletingAndOrphanCleanupSurviveBackupQueueLimit) {
    auto options = Options();
    options.storage_uri += "&async_max_size=1";
    MetadataReplicaStore store(options);
    ASSERT_EQ(EC_OK, store.OpenInstance(origin_));
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 1, {Mutation(1, "serving")}));
    MetadataStoreRuntime runtime;
    ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
    MetaStorageBackendManager backend;
    ASSERT_EQ(EC_OK, backend.AdoptHotRuntime(runtime));
    auto window = std::make_shared<MetadataReplicationBuffer>();
    ASSERT_EQ(EC_OK, window->RegisterInstance("instance", origin_));
    ASSERT_EQ(EC_OK, backend.SetMutationObserver(window));

    // Each two-key job exceeds the ordinary one-key RocksDB queue limit.
    auto deleting = std::make_shared<CacheLocation>(*Location("first"));
    deleting->set_status(CLS_DELETING);
    BatchMetaData batch;
    batch.batch_keys = {1, 2};
    batch.batch_locations = {{{"first", deleting}}, {{"first", deleting}}};
    batch.batch_secondary_admission_indices = {0, 1};
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), backend.Upsert(nullptr, batch));
    ASSERT_TRUE(backend.CanSyncBeforeRelease());
    ASSERT_TRUE(backend.Sync(batch.batch_keys));
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
              backend.persistent_backend_->Get(nullptr, batch.batch_keys, locations, properties));
    for (const auto &record : locations) {
        ASSERT_EQ(1, record.count("first"));
        EXPECT_EQ(CLS_DELETING, record.at("first")->status());
    }

    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), backend.cache_backend_->Delete(nullptr, batch.batch_keys));
    KeyVector trimmed;
    ASSERT_EQ(EC_OK, backend.TrimPersistentOrphans(nullptr, batch.batch_keys, trimmed));
    EXPECT_EQ(batch.batch_keys, trimmed);
    ASSERT_TRUE(backend.Sync(trimmed));
    EXPECT_EQ((std::vector<ErrorCode>{EC_NOENT, EC_NOENT}),
              backend.persistent_backend_->Get(nullptr, batch.batch_keys, locations, properties));
    EXPECT_TRUE(backend.ReplicationEncodingDrained());
    EXPECT_FALSE(window->Stats("instance").capture_failed);
}

TEST_F(MetadataHotAdoptionTest, HotActivationRespectsLocalBatchLimit) {
    ScopedEnv batch_limit("KVCM_META_LOCAL_BATCH_KEY_SIZE", "3");
    MetadataReplicaStore store(Options());
    ASSERT_EQ(EC_OK, store.OpenInstance(origin_));
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 1, {Mutation(1, "replicated")}));
    MetadataStoreRuntime runtime;
    ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
    MetaIndexer indexer;
    ASSERT_EQ(EC_OK, indexer.InitFromHotRuntime(Config(), runtime));
    EXPECT_EQ(3u, indexer.GetEffectiveBatchKeySize(/*is_write=*/false));
    EXPECT_EQ(3u, indexer.GetEffectiveBatchKeySize(/*is_write=*/true));
}

TEST_F(MetadataHotAdoptionTest, HandoffDrainsEarlierMutationAndRejectsNewMutation) {
    MetadataReplicaStore store(Options());
    ASSERT_EQ(EC_OK, store.OpenInstance(origin_));
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 1, {Mutation(1, "replicated")}));
    MetadataStoreRuntime runtime;
    ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
    MetaIndexer indexer;
    ASSERT_EQ(EC_OK, indexer.InitFromHotRuntime(Config(), runtime));
    indexer.track_mutations_.store(true);

    auto gate = std::make_shared<WriteGate>();
    auto pending = std::async(std::launch::async, [&] {
        RequestContext context("handoff-in-flight");
        return indexer
            .ReadModifyWriteBlock(&context,
                                  {1},
                                  [&](const auto &, ErrorCode ec, size_t, auto &properties, auto &) {
                                      if (ec != EC_OK) {
                                          return ModifierResult{MA_FAIL, ec};
                                      }
                                      gate->Wait();
                                      properties["BP#value"] = "completed-before-handoff";
                                      return ModifierResult{MA_OK, EC_OK};
                                  })
            .ec;
    });
    ReleaseOnExit release{gate};
    ASSERT_TRUE(gate->Entered());
    indexer.SetMutationsPaused(true);
    EXPECT_FALSE(indexer.MutationsDrained());
    RequestContext context("handoff-paused");
    KeyType independent = 2;
    while (indexer.GetMutexShardIndex(independent) == indexer.GetMutexShardIndex(1)) {
        ++independent;
    }
    EXPECT_EQ(EC_SERVICE_NOT_LEADER, indexer.Delete(&context, {independent}).ec);
    EXPECT_EQ(EC_SERVICE_NOT_LEADER, indexer.RetireLocationTombstone(&context, independent, *Location("first"), 0));
    const auto rewrite = [](const auto &, const auto &, size_t, auto &, auto &) {
        return LocationModifierResult{MA_OK, {EC_OK}};
    };
    EXPECT_EQ(EC_SERVICE_NOT_LEADER, indexer.RewriteExistingLocations(&context, {independent}, {{"first"}}, rewrite).ec);
    gate->Release();
    ASSERT_EQ(EC_OK, pending.get());
    EXPECT_TRUE(indexer.MutationsDrained());
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ(EC_OK, indexer.Get(&context, {1}, locations, properties).ec);
    EXPECT_EQ("completed-before-handoff", properties[0].at("BP#value"));
    indexer.SetMutationsPaused(false);
    EXPECT_EQ(EC_OK, indexer.Delete(&context, {1}).ec);
}

TEST_F(MetadataHotAdoptionTest, FailedDiskDoesNotDisqualifyHealthyHotMemory) {
    auto store = std::make_unique<MetadataReplicaStore>(Options());
    ASSERT_EQ(EC_OK, store->OpenInstance(origin_));
    store->SetBeforeWriteHookForTesting("instance", 0, [] { return EC_IO_ERROR; });
    ASSERT_EQ(EC_OK, store->ApplyBatch("instance", 0, 1, {Mutation(1, "replicated")}));
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (store->GetBackupStatus("instance").quality != MetadataBackupQuality::kIoError &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(1ms);
    }
    ASSERT_EQ(MetadataBackupQuality::kIoError, store->GetBackupStatus("instance").quality);
    MetadataStoreRuntime runtime;
    ASSERT_EQ(EC_OK, store->TakeHotRuntime("instance", runtime));
    auto *local = runtime.local.get();
    MetaIndexer indexer;
    ASSERT_EQ(EC_OK, indexer.InitFromHotRuntime(Config(), runtime));
    store.reset();
    MetaRocksBackend::StorageStats stats;
    ASSERT_TRUE(indexer.GetRocksStorageStats(stats));
    EXPECT_TRUE(stats.available);
    EXPECT_TRUE(stats.persistent_failure);
    EXPECT_EQ(local, ServingLocal(indexer));
    EXPECT_TRUE(ExerciseServingIndexer(indexer));
}

TEST_F(MetadataHotAdoptionTest, FailedDiskDoesNotRejectHotDeletingUpdates) {
    MetadataReplicaStore store(Options());
    ASSERT_EQ(EC_OK, store.OpenInstance(origin_));
    store.SetBeforeWriteHookForTesting("instance", 0, [] { return EC_IO_ERROR; });
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 1, {Mutation(1, "replicated")}));
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (store.GetBackupStatus("instance").quality != MetadataBackupQuality::kIoError &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(1ms);
    }
    ASSERT_EQ(MetadataBackupQuality::kIoError, store.GetBackupStatus("instance").quality);
    MetadataStoreRuntime runtime;
    ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
    MetaStorageBackendManager backend;
    ASSERT_EQ(EC_OK, backend.AdoptHotRuntime(runtime));
    auto deleting = std::make_shared<CacheLocation>(*Location("first", 30));
    deleting->set_status(CLS_DELETING);
    BatchMetaData batch;
    batch.batch_keys = {1};
    batch.batch_locations = {{{"first", deleting}}};
    batch.batch_properties = {{{"BP#value", "deleting"}}};
    batch.batch_secondary_admission_indices = {0};
    RequestContext context("hot-deleting");
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Upsert(&context, batch));
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Get(&context, {1}, locations, properties));
    ASSERT_EQ(1, locations.size());
    ASSERT_EQ(1, locations[0].count("first"));
    EXPECT_EQ(CLS_DELETING, locations[0].at("first")->status());
    EXPECT_EQ("deleting", properties[0].at("BP#value"));
    EXPECT_FALSE(backend.CanSyncBeforeRelease());
}

TEST_F(MetadataHotAdoptionTest, MissingDiskSupportsManagerRegistrationAndNativeRequests) {
    {
        std::ofstream file(root_);
        file << "not-a-directory";
    }
    auto store = std::make_unique<MetadataReplicaStore>(Options());
    ASSERT_EQ(EC_OK, store->OpenInstance(origin_));
    const auto snapshot = store->GetRocksStorageStats();
    ASSERT_EQ(1u, snapshot.count("instance"));
    EXPECT_FALSE(snapshot.at("instance").available);
    EXPECT_TRUE(snapshot.at("instance").persistent_failure);
    ASSERT_EQ(EC_OK, store->ApplyBatch("instance", 0, 1, {Mutation(1, "replicated")}));
    MetadataStoreRuntime runtime;
    ASSERT_EQ(EC_OK, store->TakeHotRuntime("instance", runtime));
    ASSERT_EQ(nullptr, runtime.rocks);
    auto *local = runtime.local.get();
    MetaIndexerManager manager;
    ASSERT_EQ(EC_OK, manager.AdoptHotMetaIndexer(Config(), {}, nullptr, runtime));
    store.reset();
    const auto indexer = manager.GetMetaIndexer("instance");
    ASSERT_NE(nullptr, indexer);
    MetaRocksBackend::StorageStats stats;
    ASSERT_TRUE(indexer->GetRocksStorageStats(stats));
    EXPECT_FALSE(stats.available);
    EXPECT_TRUE(stats.persistent_failure);
    EXPECT_TRUE(stats.directory.empty());
    EXPECT_EQ(local, ServingLocal(*indexer));
    EXPECT_EQ(1, manager.GetIndexerSize());
    EXPECT_TRUE(ExerciseServingIndexer(*indexer));
    EXPECT_TRUE(indexer->Sync({1}));
    EXPECT_TRUE(indexer->SyncAll());
    EXPECT_FALSE(indexer->CanSyncBeforeRelease());
}

TEST_F(MetadataHotAdoptionTest, AdoptionDoesNotReopenOrScanLocal) {
    auto local = std::make_unique<NoRecoveryLocal>();
    auto storage = std::make_shared<MetaStorageBackendConfig>(META_LOCAL_BACKEND_TYPE_STR);
    storage->SetStorageUri(Options().storage_uri);
    ASSERT_EQ(EC_OK, local->Init("instance", storage));
    ASSERT_EQ(EC_OK, local->Open());
    auto location = std::make_shared<CacheLocation>(*Location("first", 37));
    location->set_type(DataStorageType::DATA_STORAGE_TYPE_HF3FS);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              local->Put(nullptr, {1}, {{{"first", location}}}, {{{"BP#value", "replicated"}}}));
    auto *original = local.get();
    MetadataStoreRuntime runtime;
    runtime.origin = origin_;
    runtime.config = storage;
    runtime.local = std::move(local);
    runtime.key_count = 1;
    runtime.location_count = 1;
    runtime.storage_usage_by_type[ToIndex(DataStorageType::DATA_STORAGE_TYPE_HF3FS)] = 37;
    runtime.memory_progress = {1};
    runtime.durable_progress = {0};
    MetaIndexer indexer;
    ASSERT_EQ(EC_OK, indexer.InitFromHotRuntime(Config(), runtime));
    EXPECT_EQ(original, ServingLocal(indexer));
    EXPECT_EQ(1, original->opens);
    EXPECT_EQ(0, original->scans);
    EXPECT_EQ(37, indexer.GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS));
    EXPECT_TRUE(ExerciseServingIndexer(indexer));
    EXPECT_EQ(0, original->scans);
}

TEST_F(MetadataHotAdoptionTest, ExistingRegistrationRejectsAdoptionWithoutConsumingRuntime) {
    MetadataReplicaStore store(Options());
    ASSERT_EQ(EC_OK, store.OpenInstance(origin_));
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", 0, 1, {Mutation(1, "replicated")}));
    MetadataStoreRuntime runtime;
    ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
    auto *local = runtime.local.get();
    auto config = std::make_shared<MetaIndexerConfig>();
    config->SetPersistMetaDataIntervalTimeMs(0);
    MetaIndexerManager manager;
    ASSERT_EQ(EC_OK, manager.CreateMetaIndexer("instance", config, {}, nullptr));
    EXPECT_EQ(EC_EXIST, manager.AdoptHotMetaIndexer(Config(), {}, nullptr, runtime));
    EXPECT_EQ(local, runtime.local.get());
    EXPECT_EQ(1, manager.GetIndexerSize());
    EXPECT_NE(local, ServingLocal(*manager.GetMetaIndexer("instance")));
}

TEST_F(MetadataHotAdoptionTest, InvalidDiskModePreservesRuntimeAndAllowsRetry) {
    auto local = std::make_unique<MetaLocalBackend>();
    auto storage = std::make_shared<MetaStorageBackendConfig>(META_LOCAL_BACKEND_TYPE_STR);
    storage->SetStorageUri(Options().storage_uri);
    ASSERT_EQ(EC_OK, local->Init("instance", storage));
    ASSERT_EQ(EC_OK, local->Open());
    auto rocks = std::make_unique<MetaRocksBackend>();
    auto disk_config = std::make_shared<MetaStorageBackendConfig>(META_ROCKS_BACKEND_TYPE_STR);
    disk_config->SetStorageUri(Options().storage_uri + "&rocksdb_async=false");
    ASSERT_EQ(EC_OK, rocks->Init("instance", disk_config));
    auto *original_local = local.get();
    auto *original_rocks = rocks.get();
    MetadataStoreRuntime runtime;
    runtime.origin = origin_;
    runtime.config = storage;
    runtime.local = std::move(local);
    runtime.rocks = std::move(rocks);
    MetaIndexer indexer;
    EXPECT_EQ(EC_BADARGS, indexer.InitFromHotRuntime(Config(), runtime));
    EXPECT_EQ(original_local, runtime.local.get());
    EXPECT_EQ(original_rocks, runtime.rocks.get());
    EXPECT_EQ(nullptr, indexer.backend_manager_);
    runtime.rocks.reset();
    ASSERT_EQ(EC_OK, indexer.InitFromHotRuntime(Config(), runtime));
    EXPECT_EQ(original_local, ServingLocal(indexer));
    EXPECT_EQ(nullptr, runtime.local);
}

} // namespace
} // namespace kv_cache_manager
