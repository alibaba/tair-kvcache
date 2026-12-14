#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <thread>
#include <unistd.h>

#include "src/master/common/request_context.h"
#include "src/master/common/unittest.h"
#include "src/master/config/cache_config.h"
#include "src/master/config/instance_group.h"
#include "src/master/config/instance_info.h"
#include "src/master/config/kv_meta_instance.h"
#include "src/master/config/registry_manager.h"
#include "src/master/manager/cache_manager.h"
#include "src/master/manager/meta_searcher_manager.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/meta_indexer_manager.h"
#include "src/master/meta/metadata_replica_store.h"
#include "src/master/metrics/metrics_registry.h"

namespace kv_cache_manager {
namespace {
class DelayedCatalogFailure : public RegistryStorageBackend {
public:
    DelayedCatalogFailure(std::unique_ptr<RegistryStorageBackend> delegate, std::function<bool()> fail)
        : delegate_(std::move(delegate)), fail_(std::move(fail)) {}
    ErrorCode Init(const StandardUri &uri) noexcept override { return delegate_->Init(uri); }
    ErrorCode Load(const std::string &key, std::map<std::string, std::string> &out) noexcept override {
        return fail_() ? EC_TIMEOUT : delegate_->Load(key, out);
    }
    ErrorCode Save(const std::string &key, const std::map<std::string, std::string> &value) noexcept override {
        return delegate_->Save(key, value);
    }
    ErrorCode Delete(const std::string &key) noexcept override { return delegate_->Delete(key); }
    ErrorCode
    UpsertField(const std::string &key, const std::string &field, const std::string &value) noexcept override {
        return delegate_->UpsertField(key, field, value);
    }
    ErrorCode DeleteField(const std::string &key, const std::string &field) noexcept override {
        return delegate_->DeleteField(key, field);
    }

private:
    std::unique_ptr<RegistryStorageBackend> delegate_;
    std::function<bool()> fail_;
};

class CacheManagerHotReplicaTest : public testing::Test {
protected:
    void SetUp() override {
        static std::atomic<unsigned> next{0};
        const char *tmp = std::getenv("TEST_TMPDIR");
        root = std::string(tmp ? tmp : "/tmp") + "/manager-hot-replica-" + std::to_string(getpid()) + "-" +
               std::to_string(next++);
        metrics = std::make_shared<MetricsRegistry>();
        registry = std::make_shared<RegistryManager>("", metrics);
        ASSERT_TRUE(registry->Init());
        instance = std::make_shared<InstanceInfo>();
        instance->set_instance_id("hot-instance");
        instance->set_instance_group_name("group");
        instance->set_block_size(128);
        instance->set_location_spec_infos({LocationSpecInfo("tp0", 128)});
        auto storage = std::make_shared<MetaStorageBackendConfig>("cached");
        storage->SetMemoryPrimary(true);
        storage->SetStorageUri(Uri() + "&persistent_type=rocksdb&cache_type=local");
        config = std::make_shared<MetaIndexerConfig>(1000, 4, 16, storage);
        config->SetPersistMetaDataIntervalTimeMs(0);
        group = std::make_shared<InstanceGroup>();
        group->name_ = "group";
        group->cache_config_ = std::make_shared<CacheConfig>();
        group->cache_config_->meta_indexer_config_ = config;
        group->cache_config_->cache_prefer_strategy_ = CachePreferStrategy::CPS_PREFER_3FS;
        group->cache_config_->reclaim_strategy_ = std::make_shared<CacheReclaimStrategy>();
        registry->instance_group_configs_["group"] = group;
        registry->instance_infos_["hot-instance"] = instance;
        registry->recover_complete_.store(true);
        ASSERT_EQ(EC_OK, registry->storage_->UpsertField("instance_group", "group", group->ToJsonString()));
        ASSERT_EQ(EC_OK, registry->storage_->UpsertField("instance", "hot-instance", "hot-instance"));
        ASSERT_EQ(EC_OK, registry->storage_->UpsertField("hot-instance", "hot-instance", instance->ToJsonString()));
        manager = std::make_unique<CacheManager>(metrics, registry);
        origin = {"column", "source", "history", "hot-instance", "generation", "baseline", 1, 1, 1};
        origin.registration_fingerprint = MetaIndexerManager::RegistrationFingerprint(*instance, *config);
    }
    void TearDown() override {
        manager.reset();
        registry.reset();
        std::error_code ignored;
        std::filesystem::remove_all(root, ignored);
    }
    std::string Uri() const {
        return "rocksdb://" + root + "?capacity=16&num_shard_bits=0&num_item_mutex_shard_bits=2";
    }
    std::string root;
    std::shared_ptr<MetricsRegistry> metrics;
    std::shared_ptr<RegistryManager> registry;
    std::shared_ptr<InstanceInfo> instance;
    std::shared_ptr<MetaIndexerConfig> config;
    std::shared_ptr<InstanceGroup> group;
    std::unique_ptr<CacheManager> manager;
    MetadataReplicationOrigin origin;
};

TEST_F(CacheManagerHotReplicaTest, RequiresTheCompleteCompatibleRegistry) {
    EXPECT_EQ(EC_OK, manager->ValidateHotReplica({origin}));
    EXPECT_EQ(EC_MISMATCH, manager->ValidateHotReplica({}));
    EXPECT_EQ(EC_MISMATCH, manager->ValidateHotReplica({origin, origin}));
    auto incompatible = origin;
    incompatible.registration_fingerprint = "other-config";
    EXPECT_EQ(EC_MISMATCH, manager->ValidateHotReplica({incompatible}));
    config->SetMaxKeyCount(2000);
    EXPECT_EQ(EC_MISMATCH, manager->ValidateHotReplica({origin}));
    config->SetMaxKeyCount(1000);
    auto another = std::make_shared<InstanceInfo>(*instance);
    another->set_instance_id("another");
    registry->instance_infos_["another"] = another;
    EXPECT_EQ(EC_MISMATCH, manager->ValidateHotReplica({origin}));
}

TEST_F(CacheManagerHotReplicaTest, KvMetaExactSizeInstancesCannotUseFixedBlockHotAdoption) {
    registry->instance_infos_.clear();
    instance->set_instance_id("__kv_meta_v1__61");
    instance->set_block_size(1);
    instance->set_default_query_type(1);
    instance->set_location_spec_infos({LocationSpecInfo(std::string(kKvMetaValueSpecName), 1)});
    ModelDeployment deployment;
    deployment.set_model_name(std::string(kKvMetaModelName));
    deployment.set_dtype(std::string(kKvMetaDtype));
    deployment.set_tp_size(1);
    deployment.set_dp_size(1);
    deployment.set_pp_size(1);
    deployment.set_extra(std::string(kKvMetaDeploymentExtra));
    instance->set_model_deployment(deployment);
    ASSERT_TRUE(IsKvMetaInstance(*instance));
    registry->instance_infos_[instance->instance_id()] = instance;
    origin.instance_id = instance->instance_id();
    origin.registration_fingerprint = MetaIndexerManager::RegistrationFingerprint(*instance, *config);
    EXPECT_EQ(EC_CONFIG_ERROR, manager->ValidateHotReplica({origin}));
}

TEST_F(CacheManagerHotReplicaTest, NoDiskAdoptionAssemblesSearcherWithoutReopeningAnIndexer) {
    std::ofstream(root) << "not a directory";
    MetadataReplicaStore store({Uri(), 8});
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    ASSERT_EQ(
        EC_OK,
        store.ApplyBatch("hot-instance", 0, 1, {{MetadataMutationKind::kUpsert, 7, {{"BP#value", "hot-memory"}}}}));
    ASSERT_EQ(EC_OK, manager->AdoptHotReplica(store, {origin}));
    auto indexer = manager->meta_indexer_manager()->GetMetaIndexer("hot-instance");
    ASSERT_NE(nullptr, indexer);
    ASSERT_NE(nullptr, manager->meta_searcher_manager_->GetMetaSearcher("hot-instance"));
    EXPECT_FALSE(indexer->IsRecovering());
    EXPECT_EQ(1, indexer->GetKeyCount());
    std::vector<MetadataReplicationOrigin> old;
    EXPECT_EQ(EC_MISMATCH, store.GetHotOrigins(old));
    RequestContext context("query-hot-indexer");
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ(EC_OK, indexer->Get(&context, {7}, locations, properties).ec);
    ASSERT_EQ(1, properties.size());
    EXPECT_EQ("hot-memory", properties[0].at("BP#value"));
}

TEST_F(CacheManagerHotReplicaTest, ConfigurationFailureLeavesReplicaOwnershipUntouched) {
    std::ofstream(root) << "not a directory";
    MetadataReplicaStore store({Uri(), 8});
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    auto incompatible = origin;
    incompatible.registration_fingerprint = "other-config";
    EXPECT_EQ(EC_MISMATCH, manager->AdoptHotReplica(store, {incompatible}));
    std::vector<MetadataReplicationOrigin> hot;
    EXPECT_EQ(EC_OK, store.GetHotOrigins(hot));
    EXPECT_EQ(0, manager->meta_indexer_manager()->GetIndexerSize());
}

TEST_F(CacheManagerHotReplicaTest, FinalCatalogTimeoutReportsThatTheHotMemoryWasFullyInstalled) {
    std::ofstream(root) << "not a directory";
    MetadataReplicaStore store({Uri(), 8});
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    ASSERT_EQ(EC_OK,
              store.ApplyBatch("hot-instance", 0, 1, {{MetadataMutationKind::kUpsert, 7, {{"BP#value", "retained"}}}}));
    auto fail_after_install = std::make_shared<std::atomic<bool>>(true);
    registry->storage_ =
        std::make_unique<DelayedCatalogFailure>(std::move(registry->storage_), [this, fail_after_install] {
            return fail_after_install->load() && manager && manager->meta_indexer_manager()->GetIndexerSize() != 0;
        });
    bool fully_adopted = false;
    EXPECT_EQ(EC_TIMEOUT, manager->AdoptHotReplica(store, {origin}, &fully_adopted));
    EXPECT_TRUE(fully_adopted);
    const auto indexer = manager->meta_indexer_manager()->GetMetaIndexer("hot-instance");
    ASSERT_NE(nullptr, indexer);
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    RequestContext context("catalog-timeout");
    ASSERT_EQ(EC_OK, indexer->Get(&context, {7}, locations, properties).ec);
    EXPECT_EQ("retained", properties[0].at("BP#value"));
    fail_after_install->store(false);
    EXPECT_EQ(EC_OK, manager->ValidateHotReplica({origin}, true));
}

TEST_F(CacheManagerHotReplicaTest, RestartDropsObsoleteSessionsWithoutCallingTheirCallbacks) {
    std::atomic<size_t> callbacks{0};
    auto writes = manager->write_location_manager_;
    writes->Start();
    writes->Start();
    writes->Put(
        "obsolete", {7}, {"location"}, 60, [&callbacks](std::unique_ptr<WriteLocationManager::WriteLocationInfo>) {
            ++callbacks;
        });
    ASSERT_EQ(1, writes->ExpireSize());
    manager->StopPrimaryCallbacks();
    ASSERT_EQ(EC_OK, manager->ResumePrimaryCallbacks());
    EXPECT_EQ(0, writes->ExpireSize());
    EXPECT_FALSE(writes->HasLocationId("location"));
    EXPECT_EQ(0, callbacks.load());
    writes->Put(
        "new", {8}, {"new-location"}, 60, [&callbacks](std::unique_ptr<WriteLocationManager::WriteLocationInfo>) {
            ++callbacks;
        });
    WriteLocationManager::WriteLocationInfo info;
    EXPECT_TRUE(writes->GetAndDelete("new", info));
    writes->Stop();
}
TEST_F(CacheManagerHotReplicaTest, ExpirationRunsAfterAStopAndRestart) {
    WriteLocationManager writes;
    writes.Start();
    writes.Stop();
    std::atomic<size_t> callbacks{0};
    writes.Put(
        "new-role", {8}, {"location"}, 0, [&callbacks](std::unique_ptr<WriteLocationManager::WriteLocationInfo>) {
            ++callbacks;
        });
    writes.next_sleep_time_us_.store(1000);
    writes.Start();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (callbacks.load() == 0 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    writes.Stop();
    EXPECT_EQ(1, callbacks.load());
}

TEST_F(CacheManagerHotReplicaTest, PersistentRemovalRejectsAdoptionWithoutConsumingMemory) {
    std::ofstream(root) << "not a directory";
    MetadataReplicaStore store({Uri(), 8});
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    ASSERT_EQ(EC_OK, registry->storage_->DeleteField("instance", "hot-instance"));
    EXPECT_EQ(EC_OK, manager->ValidateHotReplica({origin}));
    EXPECT_EQ(EC_MISMATCH, manager->ValidateHotReplica({origin}, true));
    EXPECT_EQ(EC_MISMATCH, manager->AdoptHotReplica(store, {origin}));
    std::vector<MetadataReplicationOrigin> hot;
    EXPECT_EQ(EC_OK, store.GetHotOrigins(hot));
    EXPECT_EQ(0, manager->meta_indexer_manager()->GetIndexerSize());
}

TEST_F(CacheManagerHotReplicaTest, PersistentGroupPlacementChangeRejectsTheOldSnapshot) {
    std::ofstream(root) << "not a directory";
    MetadataReplicaStore store({Uri(), 8});
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    auto changed = *group;
    changed.set_storage_candidates({"different-storage"});
    ASSERT_EQ(EC_OK, registry->storage_->UpsertField("instance_group", "group", changed.ToJsonString()));
    EXPECT_EQ(EC_OK, manager->ValidateHotReplica({origin}));
    EXPECT_EQ(EC_MISMATCH, manager->AdoptHotReplica(store, {origin}));
    std::vector<MetadataReplicationOrigin> hot;
    EXPECT_EQ(EC_OK, store.GetHotOrigins(hot));
}

TEST_F(CacheManagerHotReplicaTest, PersistentInstanceChangeRejectsTheOldRegistration) {
    auto changed = *instance;
    changed.set_block_size(256);
    ASSERT_EQ(EC_OK, registry->storage_->UpsertField("hot-instance", "hot-instance", changed.ToJsonString()));
    EXPECT_EQ(EC_OK, manager->ValidateHotReplica({origin}));
    EXPECT_EQ(EC_MISMATCH, manager->ValidateHotReplica({origin}, true));
}

TEST_F(CacheManagerHotReplicaTest, PersistentCatalogObservationDoesNotCleanRetiredEntries) {
    ASSERT_EQ(EC_OK, registry->storage_->UpsertField("instance", "hot-instance", "hot-instance:retired"));
    RegistryManager::InstanceCatalog instances;
    RegistryManager::GroupCatalog groups;
    EXPECT_EQ(EC_MISMATCH, registry->ReadPersistentInstanceCatalog(instances, groups));
    std::map<std::string, std::string> still_present;
    ASSERT_EQ(EC_OK, registry->storage_->Load("instance", still_present));
    EXPECT_EQ("hot-instance:retired", still_present.at("hot-instance"));
    ASSERT_EQ(EC_OK, registry->storage_->Load("hot-instance", still_present));
    EXPECT_EQ(instance->ToJsonString(), still_present.at("hot-instance"));
}

TEST_F(CacheManagerHotReplicaTest, PersistentStorageChangeIsDetectedWithoutOpeningIt) {
    StorageConfig storage;
    ASSERT_TRUE(storage.FromJsonString(
        R"({"type":"file","global_unique_name":"new-storage","storage_spec":{"root_path":"/unopened-hot-replica-test/","key_count_per_file":1}})"));
    ASSERT_EQ(EC_OK, registry->storage_->UpsertField("storage", "new-storage", storage.ToJsonString()));
    EXPECT_EQ(EC_MISMATCH, manager->ValidateHotReplica({origin}, true));
    EXPECT_EQ(nullptr, registry->data_storage_manager()->GetDataStorageBackend("new-storage"));
}

} // namespace
} // namespace kv_cache_manager
