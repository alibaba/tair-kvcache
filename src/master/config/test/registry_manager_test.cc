#include "src/master/common/unittest.h"
#include "src/master/config/effective_quota.h"
#include "src/master/config/registry_manager.h"
#include "src/master/common/request_context.h"
#include "src/master/data_storage/data_storage_manager.h"
#include "src/master/data_storage/dummy_backend.h"
#include "src/master/data_storage/nfs_backend.h"

using namespace kv_cache_manager;

class RegistryManagerTest : public TESTBASE {
public:
    void SetUp() override {}

    void TearDown() override {}
};

TEST_F(RegistryManagerTest, CellSettingsAreValidatedAndUpdatedAsOneSnapshot) {
    RegistryManager registry("local://?cluster_name=test", std::make_shared<MetricsRegistry>());
    ASSERT_TRUE(registry.Init());
    RequestContext context("cell");
    InstanceGroup group{};
    group.set_name("test");
    auto config = std::make_shared<CacheConfig>();
    config->set_cache_prefer_strategy(CachePreferStrategy::CPS_PREFER_3FS);
    config->set_reclaim_strategy(std::make_shared<CacheReclaimStrategy>());
    config->set_meta_indexer_config(std::make_shared<MetaIndexerConfig>());
    config->reclaim_strategy()->set_storage_unique_name("storage");
    config->meta_indexer_config()->GetMetaStorageBackendConfig()->SetStorageType("local");
    group.set_cache_config(config);
    ASSERT_EQ(EC_OK, registry.CreateInstanceGroup(&context, group));
    for (uint32_t size : {4, 8, 64, 1, 0}) {
        const auto previous = registry.GetInstanceGroupConfig("test");
        const auto old_size = previous->cache_config()->cell_size();
        config = std::make_shared<CacheConfig>(*previous->cache_config());
        config->set_cell_size(size);
        config->set_cell_prefer_policy(size == 4 ? "strict" : "best_effort");
        group.set_cache_config(config);
        group.set_version(previous->version() + 1);
        ASSERT_EQ(EC_OK, registry.UpdateInstanceGroup(&context, group, previous->version()));
        EXPECT_EQ(old_size, previous->cache_config()->cell_size());
        CacheConfig parsed;
        ASSERT_TRUE(parsed.FromJsonString(registry.GetInstanceGroupConfig("test")->cache_config()->ToJsonString()));
        EXPECT_EQ(size, parsed.cell_size());
        EXPECT_EQ(config->cell_prefer_policy(), parsed.cell_prefer_policy());
        std::string invalid;
        EXPECT_TRUE(parsed.ValidateRequiredFields(invalid)) << invalid;
        ASSERT_TRUE(parsed.FromJsonString("{}"));
        EXPECT_EQ(0u, parsed.cell_size());
        EXPECT_TRUE(parsed.cell_prefer_policy().empty());
    }
    CacheConfig invalid_config(*config);
    invalid_config.set_cell_size(65);
    invalid_config.set_cell_prefer_policy("invalid");
    std::string invalid;
    EXPECT_FALSE(invalid_config.ValidateRequiredFields(invalid));
    EXPECT_NE(std::string::npos, invalid.find("cell_size"));
    EXPECT_NE(std::string::npos, invalid.find("cell_prefer_policy"));
}

TEST_F(RegistryManagerTest, TestSimple) {
    // RegistryManager requires a valid storage backend; basic construction test only.
    RegistryManager registry_manager("fake_uri", nullptr);
}

namespace {
class CapacityDummyBackend : public DummyBackend {
public:
    using DummyBackend::DummyBackend;
    bool SupportsStorageCapacity() const override { return true; }
    StorageCapacitySnapshot GetStorageCapacity() const override {
        ++capacity_reads;
        return snapshot;
    }
    StorageCapacitySnapshot snapshot;
    mutable int capacity_reads = 0;
};
}

class RegistryManagerQuotaTest : public TESTBASE {
public:
    void SetUp() override {
        metrics = std::make_shared<MetricsRegistry>();
        registry = std::make_shared<RegistryManager>("", metrics);
        ASSERT_TRUE(registry->Init());
        capacity_backend = std::make_shared<CapacityDummyBackend>(metrics);
        auto manager = registry->data_storage_manager();
        manager->storage_map_["supported"] = capacity_backend;
        manager->storage_map_["unsupported"] = std::make_shared<DummyBackend>(metrics);
        manager->storage_map_["nfs"] = std::make_shared<NfsBackend>(metrics);
    }

    InstanceGroup Group(bool automatic = true) {
        InstanceGroup group;
        group.set_name("quota_test");
        group.set_version(1);
        group.set_storage_candidates({"unsupported"});
        group.set_cache_config(std::make_shared<CacheConfig>());
        QuotaConfig quota(100, DataStorageType::DATA_STORAGE_TYPE_DUMMY);
        if (automatic) {
            quota.set_mode("auto");
            quota.set_ratio(1.0);
        }
        group.set_quota(InstanceGroupQuota(-1, {quota}));
        return group;
    }

    std::shared_ptr<MetricsRegistry> metrics;
    std::shared_ptr<RegistryManager> registry;
    std::shared_ptr<CapacityDummyBackend> capacity_backend;
    RequestContext context{"quota_validation"};
};

TEST_F(RegistryManagerQuotaTest, RejectsUnsupportedAutoBeforePersistingButAllowsFixed) {
    auto group = Group();
    std::string error;
    EXPECT_EQ(EC_BADARGS, registry->CreateInstanceGroup(&context, group, &error));
    EXPECT_NE(std::string::npos, error.find("unsupported"));
    EXPECT_NE(std::string::npos, error.find("fixed"));
    EXPECT_EQ(EC_NOENT, registry->GetInstanceGroup(&context, group.name()).first);
    group = Group(false);
    EXPECT_EQ(EC_OK, registry->CreateInstanceGroup(&context, group));
    auto updated = Group();
    updated.set_version(2);
    EXPECT_EQ(EC_BADARGS, registry->UpdateInstanceGroup(&context, updated, 1));
    const auto stored = registry->GetInstanceGroup(&context, group.name()).second;
    ASSERT_NE(nullptr, stored);
    EXPECT_EQ(1, stored->version());
    EXPECT_FALSE(stored->quota().quota_config().front().automatic());
}

TEST_F(RegistryManagerQuotaTest, UnlimitedTotalRequiresNoCapacitySupport) {
    auto group = Group();
    group.set_quota(InstanceGroupQuota(-1, {}));
    EXPECT_EQ(EC_OK, registry->CreateInstanceGroup(&context, group));
    EXPECT_TRUE(ResolveEffectiveQuota(group, registry->data_storage_manager().get()).types.empty());
    group.set_version(2);
    group.set_storage_candidates({"supported", "nfs"});
    group.set_quota(InstanceGroupQuota(-1, {QuotaConfig(100, DataStorageType::DATA_STORAGE_TYPE_NFS)}));
    EXPECT_EQ(EC_OK, registry->UpdateInstanceGroup(&context, group, 1));
}

TEST_F(RegistryManagerQuotaTest, CapacityFailuresDoNotChangeSupportOrBlockConfiguration) {
    auto group = Group();
    group.set_storage_candidates({"supported"});
    EXPECT_EQ(EC_OK, registry->CreateInstanceGroup(&context, group));
    EXPECT_EQ(-1, ResolveEffectiveQuota(group, registry->data_storage_manager().get()).types.begin()->second.capacity);
    EXPECT_TRUE(ResolveEffectiveQuota(group, registry->data_storage_manager().get()).ForReclaim().quota_config().empty());
    capacity_backend->snapshot = {100, 1, EC_ERROR};
    group.set_version(2);
    EXPECT_EQ(EC_OK, registry->UpdateInstanceGroup(&context, group, 1));
    const auto quota = ResolveEffectiveQuota(group, registry->data_storage_manager().get());
    EXPECT_EQ(100, quota.ForAdmission().quota_config().front().capacity());
    EXPECT_EQ(100, quota.ForReclaim().quota_config().front().capacity());
}

TEST_F(RegistryManagerQuotaTest, ResolvesAutoFromScopedBackendsAndSkipsCapacityForFixedGroups) {
    const auto manager = registry->data_storage_manager();
    auto unrelated = std::make_shared<CapacityDummyBackend>(metrics);
    manager->storage_map_["another_group"] = unrelated;
    auto group = Group(false);
    group.set_storage_candidates({"supported"});
    EXPECT_EQ(100, ResolveEffectiveQuota(group, manager.get()).reference_capacity);
    EXPECT_EQ(0, capacity_backend->capacity_reads);

    auto quota = group.quota().quota_config().front();
    quota.set_mode("auto");
    quota.set_ratio(1.0);
    group.set_quota(InstanceGroupQuota(-1, {quota}));
    EXPECT_EQ(-1, ResolveEffectiveQuota(group, manager.get()).reference_capacity);
    EXPECT_EQ(1, capacity_backend->capacity_reads);
    EXPECT_EQ(0, unrelated->capacity_reads);
}

TEST_F(RegistryManagerQuotaTest, ValidatesMigrationScopeButExcludesEventReport) {
    auto group = Group();
    group.set_storage_candidates({"supported"});
    group.set_event_report_storage_candidates({"unsupported"});
    std::string error;
    EXPECT_EQ(EC_OK, registry->CreateInstanceGroup(&context, group));
    group.set_version(2);
    auto migration = std::make_shared<MigrationStrategy>();
    migration->set_source_storage_name("supported");
    migration->set_target_storage_name("unsupported");
    auto cache = std::make_shared<CacheConfig>();
    cache->set_migration_strategies({migration});
    group.set_cache_config(cache);
    EXPECT_EQ(EC_BADARGS, registry->UpdateInstanceGroup(&context, group, 1, &error));
}
