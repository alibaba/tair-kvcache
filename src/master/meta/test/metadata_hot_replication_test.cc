#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <mutex>
#include <thread>
#include <unistd.h>

#include "src/master/common/request_context.h"
#include "src/master/common/unittest.h"
#include "src/master/config/instance_info.h"
#include "src/master/config/meta_indexer_config.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/meta_indexer_manager.h"
#include "src/master/meta/metadata_encoding_pipeline.h"
#include "src/master/meta/metadata_replica_store.h"
#include "src/master/meta/utils.h"

namespace kv_cache_manager {
namespace {
using namespace std::chrono_literals;

class MetadataHotReplicationTest : public testing::Test {
protected:
    void SetUp() override {
        static std::atomic<unsigned> next{0};
        const auto *tmp = std::getenv("TEST_TMPDIR");
        root = std::string(tmp ? tmp : "/tmp") + "/metadata-hot-source-" + std::to_string(getpid()) + "-" +
               std::to_string(next++);
        instance = std::make_shared<InstanceInfo>();
        instance->set_instance_id("instance");
        instance->set_block_size(128);
        instance->set_location_spec_infos({LocationSpecInfo("tp0", 128)});
        auto storage = std::make_shared<MetaStorageBackendConfig>("cached");
        storage->SetMemoryPrimary(true);
        storage->SetStorageUri(Uri() + "&persistent_type=rocksdb&cache_type=local");
        config = std::make_shared<MetaIndexerConfig>(1000, 4, 16, storage);
        config->SetPersistMetaDataIntervalTimeMs(0);
        origin = {"column", "source-A", "history-A", "instance", "generation", "baseline-A", 1, 2, 1};
        origin.registration_fingerprint = MetaIndexerManager::RegistrationFingerprint(*instance, *config);
        base = origin;
        base.source_id = "source-B";
        base.history_id = "history-B";
        base.baseline_id = "baseline-B";
        base.leader_epoch = 2;
    }
    void TearDown() override {
        std::error_code ignored;
        std::filesystem::remove_all(root, ignored);
    }
    std::string Uri() const {
        return "rocksdb://" + root + "?capacity=32&num_shard_bits=0&num_item_mutex_shard_bits=2&async_queue_count=2";
    }
    static MetadataMutation Mutation(KeyType key, const std::string &value) {
        return {MetadataMutationKind::kUpsert, key, {{"BP#value", value}}};
    }
    bool Adopt(MetadataReplicaStore &store, MetaIndexerManager &manager) {
        if (store.OpenInstance(origin) != EC_OK ||
            store.ApplyBatch("instance", HashKey(7) % 2, 1, {Mutation(7, "old-source")}) != EC_OK) {
            return false;
        }
        MetadataStoreRuntime runtime;
        return store.TakeHotRuntime("instance", runtime) == EC_OK &&
               manager.AdoptHotMetaIndexer(config, {}, instance, runtime) == EC_OK;
    }
    static MetadataReplicationReadResult
    WaitRecord(MetadataReplicationBuffer &buffer, KeyType key, uint64_t after = 0) {
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        MetadataReplicationReadResult result;
        do {
            result = buffer.ReadAfter("instance", HashKey(key) % 2, after, 16, 65536);
            if (result.status == MetadataReplicationReadStatus::kBatch) {
                return result;
            }
            std::this_thread::sleep_for(1ms);
        } while (std::chrono::steady_clock::now() < deadline);
        return result;
    }
    std::string root;
    std::shared_ptr<InstanceInfo> instance;
    std::shared_ptr<MetaIndexerConfig> config;
    MetadataReplicationOrigin origin;
    MetadataReplicationOrigin base;
};

TEST_F(MetadataHotReplicationTest, NewRegistrationCapturesFirstWriteAndPreservesOriginalStream) {
    MetadataReplicaStore store({Uri(), 8});
    MetaIndexerManager manager;
    ASSERT_TRUE(Adopt(store, manager));
    auto buffer = std::make_shared<MetadataReplicationBuffer>();
    std::vector<MetadataReplicationOrigin> origins;
    MetadataReplicationOrigin added;
    ASSERT_EQ(EC_OK, manager.PrepareHotReplicationSource(base, buffer, origins, [&](const auto &stream) {
        added = stream;
        return true;
    }));
    auto next = std::make_shared<InstanceInfo>(*instance);
    next->set_instance_id("added");
    ASSERT_EQ(EC_OK, manager.CreateMetaIndexer("added", config, {}, next));
    ASSERT_EQ("added", added.instance_id);
    EXPECT_EQ(base.history_id, added.history_id);
    EXPECT_EQ(MetaIndexerManager::RegistrationFingerprint(*next, *config), added.registration_fingerprint);
    CacheLocationMapVector locations(1);
    PropertyMapVector properties{{{"BP#value", "first"}}};
    RequestContext context("added");
    ASSERT_EQ(EC_OK, manager.GetMetaIndexer("added")->Put(&context, {9}, locations, properties).ec);
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (buffer->ReadAfter("added", HashKey(9) % 2, 0, 8, 65536).status != MetadataReplicationReadStatus::kBatch) {
        ASSERT_LT(std::chrono::steady_clock::now(), deadline);
        std::this_thread::sleep_for(1ms);
    }
    EXPECT_EQ(MetadataReplicationReadStatus::kWait, buffer->ReadAfter("instance", 0, 0, 8, 65536).status);
    ASSERT_TRUE(manager.ExtractMetaIndexer("instance"));
    next = std::make_shared<InstanceInfo>(*instance);
    next->set_instance_id("another");
    ASSERT_EQ(EC_OK, manager.CreateMetaIndexer("another", config, {}, next));
    EXPECT_EQ("another", added.instance_id);
    EXPECT_EQ(base.history_id, added.history_id);
}

TEST_F(MetadataHotReplicationTest, RejectedStreamPreservesRegistrationAndInvalidatesIncompleteHistory) {
    MetadataReplicaStore store({Uri(), 8});
    MetaIndexerManager manager;
    ASSERT_TRUE(Adopt(store, manager));
    auto buffer = std::make_shared<MetadataReplicationBuffer>();
    std::vector<MetadataReplicationOrigin> origins;
    ASSERT_EQ(EC_OK, manager.PrepareHotReplicationSource(base, buffer, origins, [](const auto &) { return false; }));
    auto next = std::make_shared<InstanceInfo>(*instance);
    next->set_instance_id("added");
    EXPECT_EQ(EC_OK, manager.CreateMetaIndexer("added", config, {}, next));
    EXPECT_TRUE(manager.GetMetaIndexer("added"));
    MetadataReplicationOrigin found;
    EXPECT_FALSE(buffer->GetOrigin("added", found));
    EXPECT_FALSE(buffer->GetOrigin("instance", found));
}

TEST_F(MetadataHotReplicationTest, StartsNewHistoryFromNonemptyMemoryWithoutDisk) {
    std::ofstream(root) << "not a directory";
    MetadataReplicaStore store({Uri(), 8});
    MetaIndexerManager manager;
    ASSERT_TRUE(Adopt(store, manager));
    auto indexer = manager.GetMetaIndexer("instance");
    ASSERT_EQ(1, indexer->GetKeyCount());
    ASSERT_FALSE(indexer->backend_manager_->SupportsSingleLocationRmw());
    auto buffer = std::make_shared<MetadataReplicationBuffer>();
    std::vector<MetadataReplicationOrigin> origins;
    ASSERT_EQ(EC_OK, manager.PrepareHotReplicationSource(base, buffer, origins));
    ASSERT_EQ(1, origins.size());
    EXPECT_EQ("history-B", origins[0].history_id);
    EXPECT_EQ(origin.registration_fingerprint, origins[0].registration_fingerprint);
    EXPECT_EQ(MetadataReplicationReadStatus::kWait, buffer->ReadAfter("instance", HashKey(7) % 2, 0, 8, 65536).status);
    CacheLocationMapVector locations(1);
    PropertyMapVector properties{{{"BP#value", "new-source"}}};
    RequestContext context("hot-source");
    ASSERT_EQ(EC_OK, indexer->Put(&context, {9}, locations, properties).ec);
    const auto batch = WaitRecord(*buffer, 9);
    ASSERT_EQ(MetadataReplicationReadStatus::kBatch, batch.status);
    ASSERT_EQ(1, batch.records.size());
    EXPECT_EQ(1, batch.records[0]->sequence);
    EXPECT_EQ("new-source", batch.records[0]->mutation.Fields().at("BP#value"));
}

TEST_F(MetadataHotReplicationTest, RegistryFencedExtractionAndRetryKeepHistoryButOrdinaryExtractionInvalidatesIt) {
    MetadataReplicaStore store({Uri(), 8});
    MetaIndexerManager manager;
    ASSERT_TRUE(Adopt(store, manager));
    auto buffer = std::make_shared<MetadataReplicationBuffer>();
    std::vector<MetadataReplicationOrigin> origins;
    ASSERT_EQ(EC_OK, manager.PrepareHotReplicationSource(base, buffer, origins));
    auto indexer = manager.ExtractMetaIndexer("instance", /*retain_history=*/true);
    ASSERT_TRUE(indexer);
    EXPECT_FALSE(buffer->Stats("instance").capture_failed);
    ASSERT_TRUE(manager.RestoreMetaIndexer("instance", indexer, /*retain_history=*/true));
    EXPECT_FALSE(buffer->Stats("instance").capture_failed);
    EXPECT_EQ(indexer, manager.ExtractMetaIndexer("instance"));
    EXPECT_TRUE(buffer->Stats("instance").capture_failed);
}

TEST_F(MetadataHotReplicationTest, BrokenDiskDoesNotPreventNewHistoryOrCapture) {
    MetadataReplicaStore store({Uri(), 8});
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    store.SetBeforeWriteHookForTesting("instance", HashKey(7) % 2, [] { return EC_IO_ERROR; });
    ASSERT_EQ(EC_OK, store.ApplyBatch("instance", HashKey(7) % 2, 1, {Mutation(7, "replicated")}));
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (store.GetBackupStatus("instance").quality != MetadataBackupQuality::kIoError &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(1ms);
    }
    ASSERT_EQ(MetadataBackupQuality::kIoError, store.GetBackupStatus("instance").quality);
    std::vector<MetadataReplicationOrigin> hot;
    ASSERT_EQ(EC_OK, store.GetHotOrigins(hot));
    ASSERT_EQ(1, hot.size());
    MetadataStoreRuntime runtime;
    ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
    MetaIndexerManager manager;
    ASSERT_EQ(EC_OK, manager.AdoptHotMetaIndexer(config, {}, instance, runtime));
    auto buffer = std::make_shared<MetadataReplicationBuffer>();
    ASSERT_EQ(EC_OK, manager.PrepareHotReplicationSource(base, buffer, hot));
    RequestContext context("broken-disk-source");
    ASSERT_EQ(EC_OK, manager.GetMetaIndexer("instance")->Delete(&context, {7}).ec);
    const auto batch = WaitRecord(*buffer, 7);
    ASSERT_EQ(MetadataReplicationReadStatus::kBatch, batch.status);
    ASSERT_EQ(1, batch.records.size());
    EXPECT_EQ(MetadataMutationKind::kDelete, batch.records[0]->mutation.kind);
    BatchMetaData deleting;
    deleting.batch_keys = {7};
    deleting.batch_locations.resize(1);
    deleting.batch_properties = {{{"BP#value", "deleting-update"}}};
    deleting.batch_secondary_admission_indices = {0};
    auto &backend = *manager.GetMetaIndexer("instance")->backend_manager_;
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Upsert(&context, deleting));
    ASSERT_TRUE(backend.encoding_pipeline_->Drain());
    const auto updated = WaitRecord(*buffer, 7, 1);
    ASSERT_EQ(MetadataReplicationReadStatus::kBatch, updated.status);
    EXPECT_FALSE(buffer->Stats("instance").capture_failed);
    EXPECT_EQ(EC_MISMATCH, store.GetHotOrigins(hot));
}

TEST_F(MetadataHotReplicationTest, ReplacingSourceRetiresTheOldWindowAndStartsAtOne) {
    std::ofstream(root) << "not a directory";
    MetadataReplicaStore store({Uri(), 8});
    MetaIndexerManager manager;
    ASSERT_TRUE(Adopt(store, manager));
    auto first = std::make_shared<MetadataReplicationBuffer>();
    std::vector<MetadataReplicationOrigin> origins;
    ASSERT_EQ(EC_OK, manager.PrepareHotReplicationSource(base, first, origins));
    RequestContext context("replace-source");
    ASSERT_EQ(EC_OK, manager.GetMetaIndexer("instance")->Delete(&context, {7}).ec);
    ASSERT_EQ(MetadataReplicationReadStatus::kBatch, WaitRecord(*first, 7).status);
    auto second = std::make_shared<MetadataReplicationBuffer>();
    base.history_id = "history-C";
    base.leader_epoch = 3;
    ASSERT_EQ(EC_OK, manager.PrepareHotReplicationSource(base, second, origins));
    EXPECT_FALSE(first->Stats().active);
    CacheLocationMapVector locations(1);
    PropertyMapVector properties{{{"BP#value", "third-source"}}};
    ASSERT_EQ(EC_OK, manager.GetMetaIndexer("instance")->Put(&context, {7}, locations, properties).ec);
    const auto batch = WaitRecord(*second, 7);
    ASSERT_EQ(MetadataReplicationReadStatus::kBatch, batch.status);
    ASSERT_EQ(1, batch.records.size());
    EXPECT_EQ(1, batch.records[0]->sequence);
    EXPECT_EQ("third-source", batch.records[0]->mutation.Fields().at("BP#value"));
}

TEST_F(MetadataHotReplicationTest, PromotedSourceKeepsLegacyFingerprintForSurvivingPeersInTheSameBaseline) {
    const auto normalized = origin.registration_fingerprint;
    origin.registration_fingerprint = MetaIndexerManager::LegacyRegistrationFingerprint(*instance, *config);
    ASSERT_NE(normalized, origin.registration_fingerprint);
    ASSERT_TRUE(MetaIndexerManager::MatchesRegistration(*instance, *config, origin.registration_fingerprint));
    origin.local_copy_id = "copy-B";
    MetadataReplicaStore promoted({Uri(), 8});
    MetaIndexerManager manager;
    ASSERT_TRUE(Adopt(promoted, manager));

    auto old = origin;
    old.local_copy_id = "copy-C";
    const auto peer_uri = "rocksdb://" + root + "/peer?capacity=32&num_shard_bits=0&num_item_mutex_shard_bits=2";
    MetadataReplicaStore standby({peer_uri, 8});
    ASSERT_EQ(EC_OK, standby.OpenInstance(old));
    ASSERT_EQ(EC_OK, standby.ApplyBatch("instance", HashKey(7) % 2, 1, {Mutation(7, "from-A")}));

    base.registration_fingerprint.clear();
    base.baseline_id = origin.baseline_id;
    auto buffer = std::make_shared<MetadataReplicationBuffer>();
    std::vector<MetadataReplicationOrigin> origins;
    ASSERT_EQ(EC_OK, manager.PrepareHotReplicationSource(base, buffer, origins));
    ASSERT_EQ(1u, origins.size());
    EXPECT_EQ(origin.registration_fingerprint, origins.front().registration_fingerprint);
    origins.front().local_copy_id = old.local_copy_id;
    ASSERT_EQ(EC_OK, standby.RebindHotReplica(origins));
    ASSERT_EQ(EC_OK, standby.OpenInstance(origins.front()));
    ASSERT_EQ(EC_OK, standby.ApplyBatch("instance", HashKey(9) % 2, 1, {Mutation(9, "from-B")}));
    MetadataStoreRuntime runtime;
    ASSERT_EQ(EC_OK, standby.TakeHotRuntime("instance", runtime));
    EXPECT_EQ(2u, runtime.key_count);

    base.baseline_id = "fresh-baseline";
    base.history_id = "fresh-history";
    ASSERT_EQ(EC_OK, manager.PrepareHotReplicationSource(base, std::make_shared<MetadataReplicationBuffer>(), origins));
    ASSERT_EQ(1u, origins.size());
    EXPECT_EQ(normalized, origins.front().registration_fingerprint);
}

TEST_F(MetadataHotReplicationTest, UnknownOrStaleLegacyRegistrationCannotConsumeHotRuntime) {
    origin.registration_fingerprint = MetaIndexerManager::LegacyRegistrationFingerprint(*instance, *config);
    MetadataReplicaStore store({Uri(), 8});
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    MetadataStoreRuntime runtime;
    ASSERT_EQ(EC_OK, store.TakeHotRuntime("instance", runtime));
    const auto *local = runtime.local.get();
    MetaIndexerManager manager;
    auto storage = config->GetMetaStorageBackendConfig();
    const auto original = storage->GetStorageUri();
    auto resized = original;
    const std::string capacity = "capacity=32";
    resized.replace(resized.find(capacity), capacity.size(), "capacity=64");
    storage->SetStorageUri(resized);
    EXPECT_EQ(EC_MISMATCH, manager.AdoptHotMetaIndexer(config, {}, instance, runtime));
    storage->SetStorageUri(original);
    runtime.origin.registration_fingerprint = "unknown";
    EXPECT_EQ(EC_MISMATCH, manager.AdoptHotMetaIndexer(config, {}, instance, runtime));
    EXPECT_EQ(local, runtime.local.get());
    EXPECT_EQ(0u, manager.GetIndexerSize());
}

TEST_F(MetadataHotReplicationTest, FingerprintChangesWithRegistrationAndIndexerConfiguration) {
    const auto original = MetaIndexerManager::RegistrationFingerprint(*instance, *config);
    auto changed = *instance;
    changed.set_block_size(256);
    EXPECT_NE(original, MetaIndexerManager::RegistrationFingerprint(changed, *config));
    config->SetMaxKeyCount(2000);
    EXPECT_NE(original, MetaIndexerManager::RegistrationFingerprint(*instance, *config));
}

TEST_F(MetadataHotReplicationTest, DifferentRegistrationFingerprintCannotReopenTheSameReplica) {
    MetadataReplicaStore store({Uri(), 8});
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    auto changed = origin;
    changed.registration_fingerprint = "different-registration";
    EXPECT_EQ(EC_MISMATCH, store.OpenInstance(changed));
    std::vector<MetadataReplicationOrigin> hot;
    ASSERT_EQ(EC_OK, store.GetHotOrigins(hot));
    ASSERT_EQ(1, hot.size());
    EXPECT_EQ(origin.registration_fingerprint, hot[0].registration_fingerprint);
}
} // namespace
} // namespace kv_cache_manager
