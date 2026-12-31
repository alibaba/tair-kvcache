#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <thread>
#include <unistd.h>

#include "src/master/common/request_context.h"
#include "src/master/common/unittest.h"
#include "src/master/config/cache_config.h"
#include "src/master/config/instance_group.h"
#include "src/master/config/instance_info.h"
#include "src/master/config/kv_meta_instance.h"
#include "src/master/config/meta_cache_sizing.h"
#include "src/master/config/registry_manager.h"
#include "src/master/manager/cache_manager.h"
#include "src/master/manager/hash_util.h"
#include "src/master/manager/meta_searcher_manager.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/meta_indexer_manager.h"
#include "src/master/meta/metadata_replica_store.h"
#include "src/master/meta/utils.h"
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
        group->set_cache_budget(std::make_shared<GroupCacheBudget>(MetaCacheSizing{16, 0}));
        instance->set_cache_budget(std::make_shared<MetaCacheBudget>(group->cache_budget()));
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

TEST_F(CacheManagerHotReplicaTest, StandbyQueriesUseOnlyReplicatedLocationsAndTheRegisteredInstance) {
    using Query = CacheManager::QueryType;
    RequestContext context("standby-query");
    MetadataReplicaStore store({Uri(), 8});
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    const auto &id = origin.instance_id;
    const auto put = [](KeyType key, CacheLocationStatus status, DataStorageType type) {
        auto location = std::make_shared<CacheLocation>();
        location->set_id("first");
        location->set_type(type);
        location->set_status(status);
        location->set_spec_size(1);
        location->set_location_specs({{"tp0", "nfs://test/block"}});
        location->set_cache_key_meta("key-meta");
        EXPECT_TRUE(location->set_location_spec_checksum("tp0", "checksum"));
        auto fields = RedisLocationCodec().SerializeToFieldMap({{location->id(), location}}, {});
        return MetadataMutation(MetadataMutationKind::kPut, key, std::move(fields));
    };
    const auto nfs = DataStorageType::DATA_STORAGE_TYPE_NFS;
    const CacheManager::TokenIdsVector tokens(128, 1);
    ASSERT_EQ(EC_OK,
              store.ApplyBatch(id,
                               0,
                               1,
                               {put(7, CLS_SERVING, nfs),
                                put(9, CLS_WRITING, nfs),
                                put(10, CLS_SERVING, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2),
                                put(hashInt64Vector(0, tokens), CLS_SERVING, nfs)}));
    auto [ec, batch] = manager->GetCacheLocation(
        &context, id, Query::QT_BATCH_GET, {7, 8, 9, 10, 7}, {}, BlockMaskOffset{0}, 0, {}, &store);
    ASSERT_EQ(EC_OK, ec);
    const auto &locations = batch.cache_locations_view();
    ASSERT_EQ(5u, locations.size());
    ASSERT_EQ(1u, locations.front().SpecCount());
    EXPECT_EQ("nfs://test/block", locations.front().SpecUriString(0));
    EXPECT_EQ("key-meta", locations.front().cache_key_meta());
    EXPECT_EQ("checksum", locations.front().SpecChecksum(0));
    for (size_t i = 1; i <= 3; ++i) {
        EXPECT_EQ(0u, locations[i].SpecCount()) << "BatchGet index " << i;
    }
    EXPECT_EQ("key-meta", locations.back().cache_key_meta());
    auto [prefix_ec, prefix] =
        manager->GetCacheLocationLen(&context, id, Query::QT_PREFIX_MATCH, {7, 8, 7}, {}, 0, &store);
    EXPECT_EQ(EC_OK, prefix_ec);
    EXPECT_EQ(1, prefix);
    auto [token_ec, token_hits] =
        manager->GetCacheLocationLen(&context, id, Query::QT_BATCH_GET, {}, tokens, 0, &store);
    EXPECT_EQ(EC_OK, token_ec);
    EXPECT_EQ(1, token_hits);
    auto [generated_ec, generated] =
        manager->GetCacheLocation(&context, id, Query::QT_PREFIX_MATCH, {}, tokens, BlockMask{}, 0, {}, &store);
    ASSERT_EQ(EC_OK, generated_ec);
    ASSERT_EQ(1u, generated.cache_locations_view().size());
    EXPECT_EQ("nfs://test/block", generated.cache_locations_view().front().SpecUriString(0));
    auto [explicit_ec, explicit_hits] =
        manager->GetCacheLocationLen(&context, id, Query::QT_PREFIX_MATCH, {7, 7, 8}, tokens, 0, &store);
    EXPECT_EQ(EC_OK, explicit_ec);
    EXPECT_EQ(2, explicit_hits);
    auto [window_ec, window] =
        manager->GetCacheLocationLen(&context, id, Query::QT_REVERSE_ROLL_SW_MATCH, {8, 7, 7}, {}, 2, &store);
    EXPECT_EQ(EC_OK, window_ec);
    EXPECT_EQ(2, window);
    EXPECT_EQ(EC_BADARGS,
              manager->GetCacheLocationLen(&context, id, Query::QT_REVERSE_ROLL_SW_MATCH, {7}, {}, 0, &store).first);

    auto [meta_ec, meta] = manager->GetCacheMeta(&context, id, {7, 8}, {}, BlockMaskOffset{0}, 0, &store);
    ASSERT_EQ(EC_OK, meta_ec);
    ASSERT_EQ(2u, meta.metas().size());
    EXPECT_NE(std::string::npos, meta.metas()[0].find("first"));
    EXPECT_NE(std::string::npos, meta.metas()[1].find("CLS_NOT_FOUND"));
    EXPECT_EQ(std::string::npos, meta.metas()[1].find("first"));
    const std::vector<BackendSelector> selectors = {{nfs, LocationSelectStrategy::LSS_WEIGHTED_RANDOM}};
    auto [backend_ec, backend] = manager->GetCacheLocationsByBackend(&context,
                                                                     id,
                                                                     Query::QT_BATCH_GET,
                                                                     {7, 7},
                                                                     {},
                                                                     BlockMaskVector{false, true},
                                                                     0,
                                                                     {"tp0", "tp0"},
                                                                     selectors,
                                                                     &store);
    ASSERT_EQ(EC_OK, backend_ec);
    ASSERT_EQ(2u, backend.size());
    ASSERT_EQ(1u, backend[0].cache_locations_view().size());
    EXPECT_TRUE(backend[1].cache_locations_view().empty());
    const std::vector<BackendSelector> reporter = {
        {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_PREFIX}};
    EXPECT_EQ(EC_UNIMPLEMENTED,
              manager
                  ->GetCacheLocationsByBackend(
                      &context, id, Query::QT_BATCH_GET, {10}, {}, BlockMaskOffset{0}, 0, {}, reporter, &store)
                  .first);
    EXPECT_EQ(EC_INSTANCE_NOT_EXIST,
              manager->GetCacheLocationLen(&context, "missing", Query::QT_BATCH_GET, {7}, {}, 0, &store).first);

    ASSERT_EQ(EC_OK, store.ApplyBatch(id, 0, 5, {{MetadataMutationKind::kDelete, 7}}));
    EXPECT_EQ(0, manager->GetCacheLocationLen(&context, id, Query::QT_BATCH_GET, {7}, {}, 0, &store).second);
    EXPECT_EQ("nfs://test/block", locations.front().SpecUriString(0));
    MetadataStoreRuntime runtime;
    ASSERT_EQ(EC_OK, store.TakeHotRuntime(id, runtime));
    EXPECT_EQ(EC_SERVICE_NOT_LEADER,
              manager->GetCacheLocationLen(&context, id, Query::QT_PREFIX_MATCH, {7}, {}, 0, &store).first);
}

TEST_F(CacheManagerHotReplicaTest, StandbyMatchesOnlyCompleteServingAddresses) {
    using Query = CacheManager::QueryType;
    RequestContext context("standby-visibility");
    MetadataReplicaStore store({Uri(), 8});
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    const auto &id = origin.instance_id;
    const auto put =
        [](KeyType key, CacheLocationStatus status, DataStorageType type, std::vector<LocationSpec> specs) {
            auto location = std::make_shared<CacheLocation>("loc", status, type, specs.size(), specs);
            auto fields = RedisLocationCodec().SerializeToFieldMap({{"loc", location}}, {});
            return MetadataMutation(MetadataMutationKind::kPut, key, std::move(fields));
        };
    const auto nfs = DataStorageType::DATA_STORAGE_TYPE_NFS;
    const std::vector<LocationSpec> valid = {{"tp0", "nfs://test/block"}};
    ASSERT_EQ(EC_OK,
              store.ApplyBatch(id,
                               0,
                               1,
                               {put(1, CLS_SERVING, nfs, valid),
                                put(2, CLS_WRITING, nfs, valid),
                                put(3, CLS_SERVING, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, valid),
                                put(4, CLS_SERVING, nfs, {}),
                                put(5, CLS_SERVING, nfs, {{"tp0", ""}}),
                                put(6, CLS_SERVING, nfs, {{"tp0", "nfs://test/block"}, {"tp1", ""}})}));
    for (KeyType key : {2, 3, 4, 5, 6}) {
        SCOPED_TRACE(key);
        auto [prefix_ec, prefix] =
            manager->GetCacheLocationLen(&context, id, Query::QT_PREFIX_MATCH, {1, key, 1}, {}, 0, &store);
        ASSERT_EQ(EC_OK, prefix_ec);
        EXPECT_EQ(1, prefix);
        auto [window_ec, window] =
            manager->GetCacheLocationLen(&context, id, Query::QT_REVERSE_ROLL_SW_MATCH, {1, key, 1}, {}, 2, &store);
        ASSERT_EQ(EC_OK, window_ec);
        EXPECT_EQ(0, window);
    }
    auto [masked_ec, masked] = manager->GetCacheLocation(&context,
                                                         id,
                                                         Query::QT_PREFIX_MATCH,
                                                         {1, 2, 1, 6, 1},
                                                         {},
                                                         BlockMaskVector{false, true, false, false, false},
                                                         0,
                                                         {},
                                                         &store);
    ASSERT_EQ(EC_OK, masked_ec);
    ASSERT_EQ(2u, masked.cache_locations_view().size());
    for (const auto &location : masked.cache_locations_view()) {
        EXPECT_EQ("nfs://test/block", location.SpecUriString(0));
    }
    auto [ec, meta] = manager->GetCacheMeta(&context, id, {2, 3, 4, 5}, {}, BlockMaskOffset{0}, 0, &store);
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(4u, meta.metas().size());
    EXPECT_NE(std::string::npos, meta.metas()[0].find("CLS_WRITING"));
    for (size_t i = 1; i < meta.metas().size(); ++i) {
        EXPECT_NE(std::string::npos, meta.metas()[i].find("CLS_NOT_FOUND"));
        EXPECT_FALSE(meta.cache_locations_view()[i].HasSpecs());
    }
}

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
    const auto sizing = instance->cache_budget()->LiveSizing();
    ASSERT_TRUE(sizing);
    EXPECT_EQ(16u, sizing->capacity_mib);
    EXPECT_EQ(0, sizing->shard_bits);
    EXPECT_GT(group->cache_budget()->UsageBytes(), 0u);
    EXPECT_TRUE(instance->cache_budget()->HasIndexUsage());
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

TEST_F(CacheManagerHotReplicaTest, AdoptionWithDiskAppliesIndexWatermarksBeforeServing) {
    auto sizing = group->cache_budget()->Sizing();
    sizing.enable_index_watermarks = true;
    sizing.index_reclaim_ratio = 0.000001;
    sizing.index_resume_write_ratio = 0.000001;
    sizing.index_stop_write_ratio = 0.000002;
    group->cache_budget()->Update(sizing);
    ASSERT_FALSE(instance->cache_budget()->WriteStopped());

    MetadataReplicaStore store({Uri(), 8});
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    ASSERT_TRUE(store.GetRocksStorageStats().at("hot-instance").available);
    ASSERT_EQ(EC_OK,
              store.ApplyBatch("hot-instance", 0, 1, {{MetadataMutationKind::kUpsert, 7, {{"BP#value", "retained"}}}}));
    ASSERT_EQ(EC_OK, manager->AdoptHotReplica(store, {origin}));
    EXPECT_TRUE(group->cache_budget()->ShouldReclaim());
    EXPECT_TRUE(instance->cache_budget()->WriteStopped());

    sizing.capacity_mib = 8;
    sizing.index_stop_write_ratio = 0.90;
    sizing.index_resume_write_ratio = 0.80;
    group->cache_budget()->Update(sizing);
    EXPECT_FALSE(instance->cache_budget()->WriteStopped());
    const auto live = instance->cache_budget()->LiveSizing();
    ASSERT_TRUE(live);
    EXPECT_EQ(8u, live->capacity_mib);
    EXPECT_TRUE(instance->cache_budget()->HasIndexUsage());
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

TEST_F(CacheManagerHotReplicaTest, PendingDeletionIsHeldForRetryOutsideTheServingIndex) {
    auto store = std::make_shared<MetadataReplicaStore>(MetadataReplicaStore::Options{Uri(), 8});
    manager->SetReplicaStore(store, true);
    auto old = origin;
    old.instance_id = "old";
    auto extra = std::make_shared<InstanceInfo>(*instance);
    extra->set_instance_id(old.instance_id);
    old.registration_fingerprint = MetaIndexerManager::RegistrationFingerprint(*extra, *config);
    extra->set_state(InstanceInfo::State::kDeleting);
    registry->removing_instance_infos_[old.instance_id] = {extra};
    ASSERT_EQ(EC_OK, store->OpenInstance(origin));
    ASSERT_EQ(EC_OK, store->OpenInstance(old));
    ASSERT_EQ(EC_OK, manager->AdoptHotReplica(*store, {origin}));
    EXPECT_TRUE(manager->meta_indexer_manager()->GetMetaIndexer(origin.instance_id));
    EXPECT_FALSE(manager->meta_indexer_manager()->GetMetaIndexer(old.instance_id));
    EXPECT_TRUE(registry->GetRemovingInstanceInfo(old.instance_id));
    EXPECT_TRUE(manager->deleting_replicas_.count(old.instance_id));
}

TEST_F(CacheManagerHotReplicaTest, RetirementRequiresMatchingDurableProofBeforeTransferringAnyRuntime) {
    MetadataReplicaStore store({Uri(), 8});
    auto old = origin;
    old.instance_id = "old";
    auto extra = std::make_shared<InstanceInfo>(*instance);
    extra->set_instance_id(old.instance_id);
    registry->instance_infos_[old.instance_id] = extra;
    ASSERT_EQ(EC_OK, store.OpenInstance(origin));
    ASSERT_EQ(EC_OK, store.OpenInstance(old));
    auto fail = std::make_shared<std::atomic<bool>>(true);
    registry->storage_ =
        std::make_unique<DelayedCatalogFailure>(std::move(registry->storage_), [fail] { return fail->load(); });
    bool adopted = false;
    EXPECT_EQ(EC_TIMEOUT, manager->AdoptHotReplica(store, {origin}, &adopted, {"old"}));
    EXPECT_FALSE(adopted);
    fail->store(false);
    // Absence alone is not a terminal marker.
    EXPECT_EQ(EC_MISMATCH, manager->AdoptHotReplica(store, {origin}, &adopted, {"old"}));
    EXPECT_FALSE(adopted);
    EXPECT_EQ(0, manager->meta_indexer_manager()->GetIndexerSize());
    EXPECT_EQ(2u, registry->instance_infos_.size());
    std::vector<MetadataReplicationOrigin> hot;
    ASSERT_EQ(EC_OK, store.GetHotOrigins(hot));
    EXPECT_EQ(2u, hot.size());
}

TEST_F(CacheManagerHotReplicaTest, RetiringWriterBlocksOnlySameNameRegistrationBeforeCatalogChanges) {
    auto store = std::make_shared<MetadataReplicaStore>(MetadataReplicaStore::Options{Uri(), 8});
    manager->SetReplicaStore(store);
    auto old = origin;
    old.instance_id = "old";
    ASSERT_EQ(EC_OK, store->OpenInstance(origin));
    ASSERT_EQ(EC_OK, store->OpenInstance(old));
    auto entered = std::make_shared<std::promise<void>>();
    std::promise<void> release;
    store->SetBeforeWriteHookForTesting("old", 0, [entered, released = release.get_future().share()] {
        entered->set_value();
        released.wait();
        return EC_OK;
    });
    ASSERT_EQ(EC_OK, store->ApplyBatch("old", 0, 1, {{MetadataMutationKind::kUpsert, 7, {{"BP#value", "old"}}}}));
    ASSERT_EQ(std::future_status::ready, entered->get_future().wait_for(std::chrono::seconds(5)));

    auto takeover = std::async(std::launch::async, [&] {
        store->DiscardRetired({"old"});
        ASSERT_TRUE(store->IsRetiring("old"));
        RequestContext context("register-during-retirement");
        const auto query = CacheManager::QueryType::QT_BATCH_GET;
        const auto result =
            manager->RegisterInstance(&context, "group", "old", 128, instance->location_spec_infos(), {}, {}, query);
        EXPECT_EQ(EC_MISMATCH, result.first);
        EXPECT_EQ(nullptr, registry->GetInstanceInfo(&context, "old"));
        std::map<std::string, std::string> fields;
        ASSERT_EQ(EC_OK, registry->storage_->Load("instance", fields));
        EXPECT_EQ(0u, fields.count("old"));
        EXPECT_EQ(EC_NOENT, registry->storage_->Load("old", fields));
        EXPECT_EQ(EC_OK, manager->AdoptHotReplica(*store, {origin}));
    });
    const auto status = takeover.wait_for(std::chrono::seconds(5));
    release.set_value();
    takeover.get();
    ASSERT_EQ(std::future_status::ready, status);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (store->IsRetiring("old") && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_FALSE(store->IsRetiring("old"));
}

TEST_F(CacheManagerHotReplicaTest, RegisterAfterRetirementDoesNotRestoreOldReplicaLocations) {
    auto store = std::make_shared<MetadataReplicaStore>(MetadataReplicaStore::Options{Uri(), 8});
    manager->SetReplicaStore(store, /*nacos_registry=*/true);
    auto old = origin;
    old.instance_id = "old";
    ASSERT_EQ(EC_OK, store->OpenInstance(origin));
    ASSERT_EQ(EC_OK, store->OpenInstance(old));
    auto location = std::make_shared<CacheLocation>("loc",
                                                    CLS_SERVING,
                                                    DataStorageType::DATA_STORAGE_TYPE_NFS,
                                                    1,
                                                    std::vector<LocationSpec>{{"tp0", "nfs://test/retired"}});
    auto fields = RedisLocationCodec().SerializeToFieldMap({{"loc", location}}, {});
    ASSERT_EQ(EC_OK, store->ApplyBatch("old", 0, 1, {{MetadataMutationKind::kPut, 7, std::move(fields)}}));
    const auto wait_until = [](auto done) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!done() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return done();
    };
    // The old primary retired this instance before its deletion reached the standby disk.
    ASSERT_TRUE(wait_until([&] { return store->GetProgress("old").second == std::vector<uint64_t>{1}; }));
    store->DiscardRetired({"old"});
    ASSERT_EQ(EC_OK, manager->AdoptHotReplica(*store, {origin}));
    ASSERT_TRUE(wait_until([&] { return !store->IsRetiring("old"); }));

    RequestContext context("register-after-retirement");
    const auto query = CacheManager::QueryType::QT_BATCH_GET;
    const auto result =
        manager->RegisterInstance(&context, "group", "old", 128, instance->location_spec_infos(), {}, {}, query);
    ASSERT_EQ(EC_OK, result.first);
    const auto fresh = manager->meta_indexer_manager()->GetMetaIndexer("old");
    ASSERT_NE(nullptr, fresh);
    ASSERT_TRUE(wait_until([&] { return !fresh->IsRecovering(); }));
    CacheLocationMapVector locations;
    EXPECT_EQ(std::vector<ErrorCode>{EC_NOENT}, fresh->GetLocations(&context, {7}, locations).error_codes);
    ASSERT_EQ(1u, locations.size());
    EXPECT_TRUE(locations.front().empty());
}

TEST_F(CacheManagerHotReplicaTest, RestartWithoutRetirementListChecksDiskBeforePublishing) {
    auto store = std::make_shared<MetadataReplicaStore>(MetadataReplicaStore::Options{Uri(), 8});
    manager->SetReplicaStore(store, /*nacos_registry=*/true);
    RequestContext context("retry-after-restart");
    auto register_old = [&] {
        return manager
            ->RegisterInstance(&context,
                               "group",
                               "old",
                               128,
                               instance->location_spec_infos(),
                               {},
                               {},
                               CacheManager::QueryType::QT_BATCH_GET)
            .first;
    };
    {
        MetadataReplicaStore previous({Uri(), 8});
        auto old = origin;
        old.instance_id = "old";
        ASSERT_EQ(EC_OK, previous.OpenInstance(old));
        ASSERT_EQ(EC_OK, previous.ApplyBatch("old", 0, 1, {{MetadataMutationKind::kUpsert, 7, {{"BP#value", "old"}}}}));
        // An unavailable database must not publish a registration that a retry could reuse.
        EXPECT_NE(EC_OK, register_old());
        EXPECT_EQ(nullptr, registry->GetInstanceInfo(&context, "old"));
    }
    ASSERT_EQ(EC_OK, register_old());
    EXPECT_EQ(EC_OK, register_old());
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
