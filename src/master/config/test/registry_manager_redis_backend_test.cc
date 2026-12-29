#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>

#include "src/master/common/request_context.h"
#include "src/master/common/test/redis_test_environment.h"
#include "src/master/common/unittest.h"
#include "src/master/config/account.h"
#include "src/master/config/cache_config.h"
#include "src/master/config/instance_group.h"
#include "src/master/config/instance_info.h"
#include "src/master/config/registry_manager.h"
#include "src/master/config/registry_storage_backend_factory.h"
#include "src/master/config/startup_config.h"
#include "src/master/data_storage/data_storage_manager.h"
#include "src/master/data_storage/storage_config.h"
#include "src/master/data_storage/test/storage_recovery.h"
#include "src/master/metrics/metrics_registry.h"

namespace kv_cache_manager {

class RegistryManagerRedisBackendTest : public TESTBASE {
public:
    void SetUp() override;
    void TearDown() override {}

public:
    bool InitRegistryManager();
    void AddStorage(const std::string &global_unique_name);
    void CreateInstanceGroup(const std::string &name);
    void RegisterInstance(const std::string &instance_group, const std::string &instance_id);
    std::shared_ptr<ThreeFSStorageSpec> GetDefault3fsStorageSpec();

private:
    std::shared_ptr<RequestContext> request_context_;
    std::shared_ptr<RegistryManager> registry_manager_;
    std::shared_ptr<MetricsRegistry> metrics_registry_;
};

void RegistryManagerRedisBackendTest::SetUp() {
    metrics_registry_ = std::make_shared<MetricsRegistry>();
    request_context_ = std::make_shared<RequestContext>("test");
    registry_manager_ = std::make_shared<RegistryManager>("test", metrics_registry_);
}

bool RegistryManagerRedisBackendTest::InitRegistryManager() {
    std::string uri = redis_test::Uri("test_redis_user:test_redis_password",
                                      redis_test::kRegistryManagerDb,
                                      "timeout_ms=1000&retry_count=3&cluster_name=test");
    registry_manager_ = std::make_shared<RegistryManager>(uri, metrics_registry_);
    return registry_manager_->Init();
}

void RegistryManagerRedisBackendTest::AddStorage(const std::string &global_unique_name) {
    std::shared_ptr<NfsStorageSpec> spec(new NfsStorageSpec);
    spec->set_key_count_per_file(1);
    spec->set_root_path("/data/");
    StorageConfig storage_config(DataStorageType::DATA_STORAGE_TYPE_NFS, global_unique_name, spec);
    auto ec = registry_manager_->AddStorage(request_context_.get(), storage_config);
    ASSERT_EQ(EC_OK, ec);
}

void RegistryManagerRedisBackendTest::CreateInstanceGroup(const std::string &name) {
    std::shared_ptr<InstanceGroup> instance_group = std::make_shared<InstanceGroup>();
    auto meta_indexer_config = std::make_shared<MetaIndexerConfig>();
    meta_indexer_config->GetMetaStorageBackendConfig()->SetStorageUri("local://?capacity=64");
    auto cache_config = std::make_shared<CacheConfig>();
    cache_config->meta_indexer_config_ = meta_indexer_config;
    cache_config->cache_prefer_strategy_ = CachePreferStrategy::CPS_PREFER_3FS;
    auto cache_reclaim_stratrgy = std::make_shared<CacheReclaimStrategy>();
    cache_config->set_reclaim_strategy(cache_reclaim_stratrgy);
    instance_group->set_cache_config(cache_config);
    instance_group->set_name(name);
    instance_group->set_version(0);
    instance_group->set_user_data("test");
    auto ec = registry_manager_->CreateInstanceGroup(request_context_.get(), *instance_group);
    ASSERT_EQ(EC_OK, ec);
}

void RegistryManagerRedisBackendTest::RegisterInstance(const std::string &instance_group,
                                                       const std::string &instance_id) {
    LocationSpecInfo info;
    ModelDeployment model_deployment;
    auto ec = registry_manager_->RegisterInstance(
        request_context_.get(), instance_group, instance_id, 1024, {info}, model_deployment, {}, 0);
    ASSERT_EQ(EC_OK, ec);
}

static std::string NewRegistryUri() {
    const auto id = std::chrono::steady_clock::now().time_since_epoch().count();
    return redis_test::Uri("test_redis_user:test_redis_password",
                           redis_test::kRegistryManagerDb,
                           "cluster_name=seed_" + std::to_string(id));
}

TEST_F(RegistryManagerRedisBackendTest, BootstrapSurvivesRemovalAndMissingFile) {
    const auto uri = NewRegistryUri();
    {
        RegistryManager manager(uri, metrics_registry_);
        ASSERT_TRUE(manager.Init());
        ASSERT_EQ(EC_OK, manager.DoRecover({}, "package/etc/default_startup_config.json"));
        ASSERT_TRUE(manager.GetInstanceGroupConfig("default"));
        ASSERT_EQ(EC_OK, manager.RemoveInstanceGroup(request_context_.get(), "default"));
        ASSERT_EQ(EC_OK, manager.RemoveStorage(request_context_.get(), "nfs_01"));
    }
    for (const auto *file : {"missing-on-standby.json", ""}) {
        RegistryManager manager(uri, metrics_registry_);
        ASSERT_TRUE(manager.Init());
        EXPECT_EQ(EC_OK, manager.DoRecover({}, file));
        EXPECT_FALSE(manager.GetInstanceGroupConfig("default"));
        EXPECT_TRUE(manager.ListStorage(request_context_.get()).second.empty());
    }
}

TEST_F(RegistryManagerRedisBackendTest, StorageCandidatesCanBeProvisionedAfterRecovery) {
    ASSERT_TRUE(InitRegistryManager());
    auto *ctx = request_context_.get();
    CreateInstanceGroup("legacy");
    auto group = *registry_manager_->GetInstanceGroupConfig("legacy");
    group.set_storage_candidates({"later"});
    group.set_version(1);
    ASSERT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(ctx, group, 0));
    RegisterInstance("legacy", "live");
    ASSERT_EQ(EC_OK, registry_manager_->DoCleanup());
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    EXPECT_TRUE(registry_manager_->GetInstanceInfo(ctx, "live"));
    EXPECT_NE(EC_OK, registry_manager_->RemoveInstanceGroup(ctx, "legacy"));
    AddStorage("later");
    ASSERT_EQ(EC_OK, registry_manager_->RemoveStorage(ctx, "later"));
    ASSERT_EQ(EC_OK, registry_manager_->RemoveInstance(ctx, "legacy", "live"));
    ASSERT_EQ(EC_OK, registry_manager_->RemoveInstanceGroup(ctx, "legacy"));
}

TEST_F(RegistryManagerRedisBackendTest, RejectsIncompleteRegistryAndRetriesStartupAfterRepair) {
    const auto uri = NewRegistryUri();
    RegistryManager manager(uri, metrics_registry_);
    ASSERT_TRUE(manager.Init());
    ASSERT_EQ(EC_OK, manager.storage_->UpsertField("storage", "broken", "{"));
    EXPECT_NE(EC_OK, manager.DoRecover({}, ""));
    EXPECT_FALSE(manager.IsRecoverComplete());
    EXPECT_FALSE(manager.GetInstanceGroupConfig("default"));
    ASSERT_EQ(EC_OK, manager.storage_->DeleteField("storage", "broken"));
    EXPECT_NE(EC_OK, manager.DoRecover({}, "/missing/startup.json"));
    EXPECT_FALSE(manager.IsRecoverComplete());
    ASSERT_EQ(EC_OK, manager.DoRecover({}, "package/etc/default_startup_config.json"));
    EXPECT_TRUE(manager.IsRecoverComplete());
    EXPECT_TRUE(manager.GetInstanceGroupConfig("default"));
    ASSERT_EQ(EC_OK, manager.DoCleanup());
    ASSERT_EQ(EC_OK, manager.DoRecover({}, "/missing/startup.json"));
    EXPECT_TRUE(manager.GetInstanceGroupConfig("default"));
}

TEST_F(RegistryManagerRedisBackendTest, LegacyDataIsAuthoritativeEvenIfOnlyOneRecordRemains) {
    for (bool partial : {false, true}) {
        const auto uri = NewRegistryUri();
        registry_manager_ = std::make_shared<RegistryManager>(uri, metrics_registry_);
        ASSERT_TRUE(registry_manager_->Init());
        AddStorage("nfs_01");
        if (!partial) {
            CreateInstanceGroup("default");
        }
        registry_manager_.reset();
        RegistryManager next(uri, metrics_registry_);
        ASSERT_TRUE(next.Init());
        ASSERT_EQ(EC_OK, next.DoRecover({}, "no-local-seed.json"));
        const auto config = next.data_storage_manager()->GetStorageConfig("nfs_01");
        ASSERT_TRUE(config);
        EXPECT_EQ("/data/", std::static_pointer_cast<NfsStorageSpec>(config->storage_spec())->root_path());
        auto group = next.GetInstanceGroupConfig("default");
        ASSERT_EQ(!partial, bool(group));
        if (group) {
            EXPECT_EQ("test", group->user_data());
            ASSERT_EQ(EC_OK, next.RemoveInstanceGroup(request_context_.get(), "default"));
        }
        ASSERT_EQ(EC_OK, next.RemoveStorage(request_context_.get(), "nfs_01"));
        ASSERT_EQ(EC_OK, next.DoCleanup());
        ASSERT_EQ(EC_OK, next.DoRecover({}, ""));
        EXPECT_TRUE(next.ListStorage(request_context_.get()).second.empty());
        EXPECT_FALSE(next.GetInstanceGroupConfig("default"));
    }
}

TEST_F(RegistryManagerRedisBackendTest, InvalidSeedThenCustomBootstrapAndChangedFile) {
    const auto uri = NewRegistryUri();
    RegistryManager manager(uri, metrics_registry_);
    ASSERT_TRUE(manager.Init());
    const auto path = GetTestTempRootPath() + "/redis-seed.json";
    std::ofstream(path) << "{";
    EXPECT_EQ(EC_CONFIG_ERROR, manager.DoRecover({}, path));
    RegistryStorageBackend::Snapshot snapshot;
    ASSERT_EQ(EC_OK, manager.storage_->LoadAll({}, snapshot));
    EXPECT_EQ(RegistryStorageBackend::Startup::Empty, snapshot.startup.state);
    EXPECT_TRUE(snapshot.storages.empty());
    StartupConfig seed;
    ASSERT_TRUE(seed.Load(""));
    auto group = seed.instance_group();
    group.set_name("custom");
    seed.set_instance_group(group);
    std::ofstream(path) << seed.ToJsonString();
    ASSERT_EQ(EC_OK, manager.DoRecover({}, path));
    ASSERT_TRUE(manager.GetInstanceGroupConfig("custom"));
    ASSERT_EQ(EC_OK, manager.DoCleanup());
    ASSERT_TRUE(seed.Load(""));
    std::ofstream(path) << seed.ToJsonString();
    ASSERT_EQ(EC_OK, manager.DoRecover({}, path));
    EXPECT_TRUE(manager.GetInstanceGroupConfig("custom"));
    EXPECT_FALSE(manager.GetInstanceGroupConfig("default"));
}

TEST_F(RegistryManagerRedisBackendTest, PendingSeedRejectsConflictBeforeFillingAbsentRecords) {
    using Startup = RegistryStorageBackend::Startup;
    const auto uri = NewRegistryUri();
    registry_manager_ = std::make_shared<RegistryManager>(uri, metrics_registry_);
    ASSERT_TRUE(registry_manager_->Init());
    CreateInstanceGroup("default");
    StartupConfig seed;
    ASSERT_TRUE(seed.Load(""));
    auto &manager = *registry_manager_;
    ASSERT_EQ(EC_OK, manager.storage_->SaveStartup({Startup::Pending, seed.ToJsonString()}));
    EXPECT_EQ(EC_MISMATCH, manager.DoRecover({}, ""));
    RegistryStorageBackend::Snapshot snapshot;
    ASSERT_EQ(EC_OK, manager.storage_->LoadAll({}, snapshot));
    EXPECT_TRUE(snapshot.storages.empty());
    EXPECT_EQ(Startup::Pending, snapshot.startup.state);
    EXPECT_EQ(seed.ToJsonString(), snapshot.startup.seed);
    ASSERT_EQ(EC_OK, manager.storage_->DeleteField("instance_group", "default"));
    ASSERT_EQ(EC_OK, manager.DoRecover({}, "missing.json"));
    EXPECT_TRUE(manager.GetInstanceGroupConfig("default"));
}

TEST_F(RegistryManagerRedisBackendTest, ConcurrentSeedsAndDelayedWritesCannotRecreateDeletedRecords) {
    const auto uri = NewRegistryUri();
    auto a = RegistryStorageBackendFactory::CreateAndInitStorageBackend(uri);
    auto b = RegistryStorageBackendFactory::CreateAndInitStorageBackend(uri);
    using Startup = RegistryStorageBackend::Startup;
    RegistryStorageBackend::Snapshot snapshot;
    ASSERT_EQ(EC_OK, a->LoadAll({}, snapshot));
    ASSERT_EQ(EC_OK, b->LoadAll({}, snapshot));
    ASSERT_EQ(EC_OK, a->SaveStartup({Startup::Pending, "original"}));
    EXPECT_EQ(EC_MISMATCH, b->SaveStartup({Startup::Pending, "different"}));
    EXPECT_EQ(EC_MISMATCH, b->SaveStartup({Startup::Complete, {}}));
    ASSERT_EQ(EC_OK, b->LoadAll({}, snapshot));
    ASSERT_EQ("original", snapshot.startup.seed);
    EXPECT_EQ(EC_MISMATCH, b->SaveStartup({Startup::Pending, "replacement"}));
    for (const auto *key : {"storage", "instance_group"}) {
        ASSERT_EQ(EC_OK, b->UpsertField(key, "entry", "seed"));
    }
    ASSERT_EQ(EC_OK, b->SaveStartup({Startup::Complete, {}}));
    for (const auto *key : {"storage", "instance_group"}) {
        ASSERT_EQ(EC_OK, b->UpsertField(key, "entry", "admin"));
        EXPECT_EQ(EC_MISMATCH, a->UpsertField(key, "entry", "seed"));
        RegistryStorageBackend::Fields fields;
        ASSERT_EQ(EC_OK, b->Load(key, fields));
        EXPECT_EQ("admin", fields.at("entry"));
        ASSERT_EQ(EC_OK, b->DeleteField(key, "entry"));
        EXPECT_EQ(EC_MISMATCH, a->UpsertField(key, "entry", "seed"));
        EXPECT_EQ(EC_NOENT, b->Load(key, fields));
    }
    EXPECT_EQ(EC_MISMATCH, a->SaveStartup({Startup::Complete, {}}));
}

TEST_F(RegistryManagerRedisBackendTest, TestInit) {
    // test success
    ASSERT_TRUE(InitRegistryManager());

    // fail back to local
    std::string uri = "";
    registry_manager_ = std::make_shared<RegistryManager>(uri, metrics_registry_);
    ASSERT_TRUE(registry_manager_->Init());

    // invalid storage type
    uri = "test://";
    registry_manager_ = std::make_shared<RegistryManager>(uri, metrics_registry_);
    ASSERT_FALSE(registry_manager_->Init());

    // no cluster name
    uri = redis_test::Uri(
        "test_redis_user:test_redis_password", redis_test::kRegistryManagerDb, "timeout_ms=1000&retry_count=3");
    registry_manager_ = std::make_shared<RegistryManager>(uri, metrics_registry_);
    ASSERT_FALSE(registry_manager_->Init());
}

TEST_F(RegistryManagerRedisBackendTest, TestRedisDbIsolation) {
    const std::string cluster_name = "registry_db_isolation_test";
    const std::string key = "same_key";

    auto backend_db0 = RegistryStorageBackendFactory::CreateAndInitStorageBackend(
        redis_test::Uri("test_redis_user:test_redis_password",
                        redis_test::kRegistryManagerDb,
                        "timeout_ms=1000&retry_count=3&cluster_name=" + cluster_name));
    auto backend_db1 = RegistryStorageBackendFactory::CreateAndInitStorageBackend(
        redis_test::Uri("test_redis_user:test_redis_password",
                        redis_test::kRegistryManagerAlternateDb,
                        "timeout_ms=1000&retry_count=3&cluster_name=" + cluster_name));
    ASSERT_NE(nullptr, backend_db0);
    ASSERT_NE(nullptr, backend_db1);

    // Use the same cluster name and key so Redis DB is the only isolation boundary.
    backend_db0->Delete(key);
    backend_db1->Delete(key);
    const std::map<std::string, std::string> expected{{"field", "db1"}};
    ASSERT_EQ(EC_OK, backend_db1->Save(key, expected));

    std::map<std::string, std::string> actual;
    EXPECT_EQ(EC_NOENT, backend_db0->Load(key, actual));
    ASSERT_EQ(EC_OK, backend_db1->Load(key, actual));
    EXPECT_EQ(expected, actual);

    ASSERT_EQ(EC_OK, backend_db1->UpsertField(key, "other", "preserved"));
    ASSERT_EQ(EC_OK, backend_db1->DeleteField(key, "field"));
    ASSERT_EQ(EC_OK, backend_db1->Load(key, actual));
    EXPECT_EQ((std::map<std::string, std::string>{{"other", "preserved"}}), actual);

    EXPECT_EQ(EC_OK, backend_db1->Delete(key));
}

TEST_F(RegistryManagerRedisBackendTest, IdleTimeoutTracksGroupChangesAndSurvivesRecovery) {
    registry_manager_ = std::make_shared<RegistryManager>(NewRegistryUri(), metrics_registry_);
    ASSERT_TRUE(registry_manager_->Init());
    auto *ctx = request_context_.get();
    CreateInstanceGroup("off");
    auto group = *registry_manager_->GetInstanceGroupConfig("off");
    EXPECT_EQ(0, group.empty_instance_idle_timeout_seconds());
    auto omitted = group;
    group.set_version(1);
    group.set_empty_instance_idle_timeout_seconds(60);
    ASSERT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(ctx, group, 0));
    omitted.set_version(2);
    ASSERT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(ctx, omitted, 1));
    EXPECT_EQ(60, registry_manager_->GetInstanceGroupConfig("off")->empty_instance_idle_timeout_seconds());
    group.set_version(3);
    group.set_empty_instance_idle_timeout_seconds(0);
    ASSERT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(ctx, group, 2));
    EXPECT_EQ(0, registry_manager_->GetInstanceGroupConfig("off")->empty_instance_idle_timeout_seconds());
    group.set_name("on");
    group.set_version(0);
    group.set_empty_instance_idle_timeout_seconds(60);
    ASSERT_EQ(EC_OK, registry_manager_->CreateInstanceGroup(ctx, group));
    ASSERT_EQ(EC_OK, registry_manager_->DoCleanup());
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    EXPECT_EQ(0, registry_manager_->GetInstanceGroupConfig("off")->empty_instance_idle_timeout_seconds());
    EXPECT_EQ(60, registry_manager_->GetInstanceGroupConfig("on")->empty_instance_idle_timeout_seconds());
    ASSERT_EQ(EC_OK, registry_manager_->RemoveInstanceGroup(ctx, "on"));
    ASSERT_EQ(EC_OK, registry_manager_->RemoveInstanceGroup(ctx, "off"));
}

TEST_F(RegistryManagerRedisBackendTest, IdleRemovalResumesWithOriginalDirectoryFormat) {
    registry_manager_ = std::make_shared<RegistryManager>(NewRegistryUri(), metrics_registry_);
    ASSERT_TRUE(registry_manager_->Init());
    auto *ctx = request_context_.get();
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    CreateInstanceGroup("idle");
    auto group = *registry_manager_->GetInstanceGroupConfig("idle");
    group.set_empty_instance_idle_timeout_seconds(2);
    group.set_version(1);
    ASSERT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(ctx, group, 0));
    const std::string id = "silent";
    RegisterInstance("idle", id);
    auto instance = registry_manager_->GetInstanceInfo(ctx, id);
    ASSERT_NE(nullptr, instance);
    const auto enabled = registry_manager_->GetInstanceGroupConfig("idle");
    ASSERT_EQ(EC_OK, registry_manager_->BeginIdleInstanceRemoval(instance, enabled, "pending"));
    std::map<std::string, std::string> fields;
    ASSERT_EQ(EC_OK, registry_manager_->storage_->Load("instance", fields));
    EXPECT_EQ(id, fields.at(id));

    ASSERT_EQ(EC_OK, registry_manager_->DoCleanup());
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    auto pending = registry_manager_->GetRemovingInstanceInfo(id);
    ASSERT_NE(nullptr, pending);
    EXPECT_EQ("pending", pending->idle_removal_id());
    ASSERT_EQ(EC_OK, registry_manager_->BeginRemoveInstance(ctx, id));
    ASSERT_EQ(EC_OK, registry_manager_->CompleteRemoveInstance(id));
    RegisterInstance("idle", id);
    const auto fresh = registry_manager_->GetInstanceInfo(ctx, id);
    ASSERT_NE(nullptr, fresh);
    EXPECT_TRUE(fresh->idle_removal_id().empty());
    ASSERT_EQ(EC_OK, registry_manager_->BeginRemoveInstance(ctx, id));
    ASSERT_EQ(EC_OK, registry_manager_->CompleteRemoveInstance(id));
    ASSERT_EQ(EC_OK, registry_manager_->RemoveInstanceGroup(ctx, "idle"));
}

TEST_F(RegistryManagerRedisBackendTest, IncompleteSnapshotKeepsIdleReclaimDisabledUntilRecovery) {
    registry_manager_ = std::make_shared<RegistryManager>(NewRegistryUri(), metrics_registry_);
    ASSERT_TRUE(registry_manager_->Init());
    auto *ctx = request_context_.get();
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    CreateInstanceGroup("partial");
    auto group = *registry_manager_->GetInstanceGroupConfig("partial");
    group.set_empty_instance_idle_timeout_seconds(60);
    group.set_version(1);
    ASSERT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(ctx, group, 0));
    RegisterInstance("partial", "known");
    auto &storage = registry_manager_->storage_;
    ASSERT_EQ(EC_OK, storage->UpsertField("instance", "unloaded", "unloaded"));
    ASSERT_EQ(EC_OK, registry_manager_->DoCleanup());
    ASSERT_NE(EC_OK, registry_manager_->DoRecover());
    EXPECT_FALSE(registry_manager_->IsRecoverComplete());
    EXPECT_TRUE(registry_manager_->ListIdleReclaimCandidates().empty());
    EXPECT_EQ(nullptr, registry_manager_->GetInstanceGroupConfig("partial"));
    ASSERT_EQ(EC_OK, storage->DeleteField("instance", "unloaded"));
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    const auto restored_group = registry_manager_->GetInstanceGroupConfig("partial");
    ASSERT_NE(nullptr, restored_group);
    EXPECT_EQ(60, restored_group->empty_instance_idle_timeout_seconds());
    ASSERT_NE(nullptr, registry_manager_->GetInstanceInfo(ctx, "known"));
    ASSERT_EQ(EC_OK, registry_manager_->BeginRemoveInstance(ctx, "known"));
    ASSERT_EQ(EC_OK, registry_manager_->CompleteRemoveInstance("known"));
    ASSERT_EQ(EC_OK, registry_manager_->RemoveInstanceGroup(ctx, "partial"));
}

TEST_F(RegistryManagerRedisBackendTest, TestRemovingInstanceKeepsIndexValueSmall) {
    ASSERT_TRUE(InitRegistryManager());
    CreateInstanceGroup("removal_group");
    RegisterInstance("removal_group", "removal_instance");

    std::map<std::string, std::string> fields;
    ASSERT_EQ(EC_OK, registry_manager_->storage_->Load("instance", fields));
    EXPECT_EQ("removal_instance", fields.at("removal_instance"));

    ASSERT_EQ(EC_OK, registry_manager_->BeginRemoveInstance(request_context_.get(), "removal_instance"));
    ASSERT_EQ(EC_OK, registry_manager_->storage_->Load("instance", fields));
    EXPECT_EQ("removal_instance", fields.at("removal_instance"));
    ASSERT_EQ(EC_OK, registry_manager_->storage_->Load("removal_instance", fields));
    InstanceInfo deleting;
    ASSERT_TRUE(deleting.FromJsonString(fields.at("removal_instance")));
    EXPECT_EQ(InstanceInfo::State::kDeleting, deleting.state());

    ASSERT_EQ(EC_OK, registry_manager_->CompleteRemoveInstance("removal_instance"));
    EXPECT_EQ(EC_NOENT, registry_manager_->storage_->Load("removal_instance", fields));
    fields.clear();
    const auto index_ec = registry_manager_->storage_->Load("instance", fields);
    EXPECT_TRUE(index_ec == EC_OK || index_ec == EC_NOENT);
    EXPECT_EQ(0, fields.count("removal_instance"));
    ASSERT_EQ(EC_OK, registry_manager_->RemoveInstanceGroup(request_context_.get(), "removal_group"));
}

TEST_F(RegistryManagerRedisBackendTest, TestRecover) {
    // do init
    ASSERT_TRUE(InitRegistryManager());
    AddStorage("storage1");
    AddStorage("storage2");
    AddStorage("storage3");
    ASSERT_EQ(EC_OK, registry_manager_->DisableStorage(request_context_.get(), "storage2"));
    ASSERT_EQ(EC_OK, registry_manager_->DisableStorage(request_context_.get(), "storage3"));
    CreateInstanceGroup("group1");
    CreateInstanceGroup("group2");
    RegisterInstance("group1", "instance1");
    RegisterInstance("group1", "instance2");
    ASSERT_EQ(EC_OK, registry_manager_->AddAccount(request_context_.get(), "user1", "pwd1", AccountRole::ROLE_USER));
    ASSERT_EQ(EC_OK, registry_manager_->AddAccount(request_context_.get(), "user2", "pwd2", AccountRole::ROLE_USER));

    // do recover
    ASSERT_TRUE(InitRegistryManager());
    {
        ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
        ASSERT_TRUE(
            WaitForStorageOpens(*registry_manager_->data_storage_manager(), {"storage1", "storage2", "storage3"}));
        auto storage1 = registry_manager_->data_storage_manager()->GetDataStorageBackend("storage1");
        ASSERT_TRUE(storage1);
        ASSERT_TRUE(storage1->Available());
        const auto storage_config1 = storage1->GetStorageConfig();
        ASSERT_EQ("storage1", storage_config1.global_unique_name());
        ASSERT_TRUE(storage_config1.is_available());
        ASSERT_EQ(DataStorageType::DATA_STORAGE_TYPE_NFS, storage_config1.type());
        auto storage2 = registry_manager_->data_storage_manager()->GetDataStorageBackend("storage2");
        ASSERT_TRUE(storage2);
        ASSERT_FALSE(storage2->Available());
        const auto storage_config2 = storage2->GetStorageConfig();
        ASSERT_EQ("storage2", storage_config2.global_unique_name());
        ASSERT_FALSE(storage_config2.is_available());
        ASSERT_EQ(DataStorageType::DATA_STORAGE_TYPE_NFS, storage_config2.type());
        auto storage3 = registry_manager_->data_storage_manager()->GetDataStorageBackend("storage3");
        ASSERT_TRUE(storage3);
        ASSERT_FALSE(storage3->Available());
        const auto storage_config3 = storage3->GetStorageConfig();
        ASSERT_EQ("storage3", storage_config3.global_unique_name());
        ASSERT_FALSE(storage_config3.is_available());
        ASSERT_EQ(DataStorageType::DATA_STORAGE_TYPE_NFS, storage_config3.type());

        auto [ec1, instance_group1] = registry_manager_->GetInstanceGroup(request_context_.get(), "group1");
        ASSERT_EQ(EC_OK, ec1);
        ASSERT_TRUE(instance_group1);
        ASSERT_EQ("group1", instance_group1->name());
        ASSERT_EQ(0, instance_group1->version());
        ASSERT_EQ("test", instance_group1->user_data());
        auto [ec2, instance_group2] = registry_manager_->GetInstanceGroup(request_context_.get(), "group2");
        ASSERT_EQ(EC_OK, ec2);
        ASSERT_TRUE(instance_group2);
        ASSERT_EQ("group2", instance_group2->name());
        ASSERT_EQ(0, instance_group2->version());
        ASSERT_EQ("test", instance_group2->user_data());

        auto instance_info1 = registry_manager_->GetInstanceInfo(request_context_.get(), "instance1");
        ASSERT_TRUE(instance_info1);
        ASSERT_EQ("instance1", instance_info1->instance_id());
        ASSERT_EQ("group1", instance_info1->instance_group_name());
        auto instance_info2 = registry_manager_->GetInstanceInfo(request_context_.get(), "instance2");
        ASSERT_TRUE(instance_info2);
        ASSERT_EQ("instance2", instance_info2->instance_id());
        ASSERT_EQ("group1", instance_info2->instance_group_name());

        auto account_iter1 = registry_manager_->accounts_.find("user1");
        ASSERT_NE(registry_manager_->accounts_.end(), account_iter1);
        ASSERT_EQ("user1", account_iter1->second->user_name());
        ASSERT_EQ(AccountRole::ROLE_USER, account_iter1->second->role());
        auto account_iter2 = registry_manager_->accounts_.find("user2");
        ASSERT_NE(registry_manager_->accounts_.end(), account_iter2);
        ASSERT_EQ("user2", account_iter2->second->user_name());
        ASSERT_EQ(AccountRole::ROLE_USER, account_iter2->second->role());
    }

    // do some update
    ASSERT_EQ(EC_OK, registry_manager_->DisableStorage(request_context_.get(), "storage1"));
    ASSERT_EQ(EC_OK, registry_manager_->EnableStorage(request_context_.get(), "storage2"));
    ASSERT_EQ(EC_OK, registry_manager_->RemoveStorage(request_context_.get(), "storage3"));
    ASSERT_EQ(EC_OK, registry_manager_->RemoveInstanceGroup(request_context_.get(), "group2"));
    ASSERT_EQ(EC_OK, registry_manager_->RemoveInstance(request_context_.get(), "group1", "instance2"));
    ASSERT_EQ(EC_OK, registry_manager_->DeleteAccount(request_context_.get(), "user2"));

    // do recover again
    ASSERT_EQ(EC_OK, registry_manager_->DoCleanup());
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    {
        ASSERT_TRUE(WaitForStorageOpens(*registry_manager_->data_storage_manager(), {"storage1", "storage2"}));
        auto storage1 = registry_manager_->data_storage_manager()->GetDataStorageBackend("storage1");
        ASSERT_TRUE(storage1);
        ASSERT_FALSE(storage1->Available());
        const auto storage_config1 = storage1->GetStorageConfig();
        ASSERT_EQ("storage1", storage_config1.global_unique_name());
        ASSERT_FALSE(storage_config1.is_available());
        ASSERT_EQ(DataStorageType::DATA_STORAGE_TYPE_NFS, storage_config1.type());
        auto storage2 = registry_manager_->data_storage_manager()->GetDataStorageBackend("storage2");
        ASSERT_TRUE(storage2);
        ASSERT_TRUE(storage2->Available());
        const auto storage_config2 = storage2->GetStorageConfig();
        ASSERT_EQ("storage2", storage_config2.global_unique_name());
        ASSERT_TRUE(storage_config2.is_available());
        ASSERT_EQ(DataStorageType::DATA_STORAGE_TYPE_NFS, storage_config2.type());
        ASSERT_FALSE(registry_manager_->data_storage_manager()->GetStorageConfig("storage3"));

        auto [ec1, instance_group1] = registry_manager_->GetInstanceGroup(request_context_.get(), "group1");
        ASSERT_EQ(EC_OK, ec1);
        ASSERT_TRUE(instance_group1);
        ASSERT_EQ("group1", instance_group1->name());
        ASSERT_EQ(0, instance_group1->version());
        ASSERT_EQ("test", instance_group1->user_data());
        auto [ec2, instance_group2] = registry_manager_->GetInstanceGroup(request_context_.get(), "group2");
        ASSERT_EQ(EC_NOENT, ec2);
        ASSERT_FALSE(instance_group2);

        auto instance_info1 = registry_manager_->GetInstanceInfo(request_context_.get(), "instance1");
        ASSERT_TRUE(instance_info1);
        ASSERT_EQ("instance1", instance_info1->instance_id());
        ASSERT_EQ("group1", instance_info1->instance_group_name());
        auto instance_info2 = registry_manager_->GetInstanceInfo(request_context_.get(), "instance2");
        ASSERT_FALSE(instance_info2);

        auto account_iter1 = registry_manager_->accounts_.find("user1");
        ASSERT_NE(registry_manager_->accounts_.end(), account_iter1);
        ASSERT_EQ("user1", account_iter1->second->user_name());
        ASSERT_EQ(AccountRole::ROLE_USER, account_iter1->second->role());
        auto account_iter2 = registry_manager_->accounts_.find("user2");
        ASSERT_EQ(registry_manager_->accounts_.end(), account_iter2);
    }

    // remove all and recover
    ASSERT_EQ(EC_OK, registry_manager_->RemoveStorage(request_context_.get(), "storage1"));
    ASSERT_EQ(EC_OK, registry_manager_->RemoveStorage(request_context_.get(), "storage2"));
    ASSERT_EQ(EC_OK, registry_manager_->RemoveInstance(request_context_.get(), "group1", "instance1"));
    ASSERT_EQ(EC_OK, registry_manager_->RemoveInstanceGroup(request_context_.get(), "group1"));
    ASSERT_EQ(EC_OK, registry_manager_->DeleteAccount(request_context_.get(), "user1"));
    ASSERT_TRUE(InitRegistryManager());
    {
        auto storage1 = registry_manager_->data_storage_manager()->GetDataStorageBackend("storage1");
        ASSERT_FALSE(storage1);
        auto storage2 = registry_manager_->data_storage_manager()->GetDataStorageBackend("storage2");
        ASSERT_FALSE(storage2);

        auto [ec1, instance_group1] = registry_manager_->GetInstanceGroup(request_context_.get(), "group1");
        ASSERT_EQ(EC_NOENT, ec1);
        ASSERT_FALSE(instance_group1);

        auto instance_info1 = registry_manager_->GetInstanceInfo(request_context_.get(), "instance1");
        ASSERT_FALSE(instance_info1);

        auto account_iter1 = registry_manager_->accounts_.find("user1");
        ASSERT_EQ(registry_manager_->accounts_.end(), account_iter1);
    }
}

std::shared_ptr<ThreeFSStorageSpec> RegistryManagerRedisBackendTest::GetDefault3fsStorageSpec() {
    auto root_path = GetPrivateTestRuntimeDataPath();
    std::filesystem::path p(root_path);
    auto parent = p.parent_path().parent_path();
    std::string root_dir = p.lexically_relative(parent);
    std::string mountpoint = parent.string();

    std::shared_ptr<ThreeFSStorageSpec> spec(new ThreeFSStorageSpec);
    spec->set_cluster_name("test");
    spec->set_mountpoint(mountpoint);
    spec->set_root_dir(root_dir);
    return spec;
}

TEST_F(RegistryManagerRedisBackendTest, TestUpdate) {
    // do init
    ASSERT_TRUE(InitRegistryManager());
    AddStorage("storage");
    CreateInstanceGroup("group3");
    RegisterInstance("group3", "instance3");
    ASSERT_EQ(EC_OK, registry_manager_->AddAccount(request_context_.get(), "user3", "pwd3", AccountRole::ROLE_USER));

    // do recover
    ASSERT_TRUE(InitRegistryManager());
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    {
        ASSERT_TRUE(WaitForStorageOpens(*registry_manager_->data_storage_manager(), {"storage"}));
        auto storage = registry_manager_->data_storage_manager()->GetDataStorageBackend("storage");
        ASSERT_TRUE(storage);
        ASSERT_TRUE(storage->Available());
        const auto storage_config = storage->GetStorageConfig();
        ASSERT_EQ("storage", storage_config.global_unique_name());
        ASSERT_TRUE(storage_config.is_available());
        ASSERT_EQ(DataStorageType::DATA_STORAGE_TYPE_NFS, storage_config.type());

        auto [ec, instance_group] = registry_manager_->GetInstanceGroup(request_context_.get(), "group3");
        ASSERT_EQ(EC_OK, ec);
        ASSERT_TRUE(instance_group);
        ASSERT_EQ("group3", instance_group->name());
        ASSERT_EQ(0, instance_group->version());
        ASSERT_EQ("test", instance_group->user_data());

        auto instance_info = registry_manager_->GetInstanceInfo(request_context_.get(), "instance3");
        ASSERT_TRUE(instance_info);
        ASSERT_EQ("instance3", instance_info->instance_id());
        ASSERT_EQ("group3", instance_info->instance_group_name());

        auto account_iter = registry_manager_->accounts_.find("user3");
        ASSERT_NE(registry_manager_->accounts_.end(), account_iter);
        ASSERT_EQ("user3", account_iter->second->user_name());
        ASSERT_EQ(AccountRole::ROLE_USER, account_iter->second->role());
    }

    // do update
    StorageConfig new_storage_config(DataStorageType::DATA_STORAGE_TYPE_HF3FS, "storage", GetDefault3fsStorageSpec());
    ASSERT_EQ(EC_OK, registry_manager_->UpdateStorage(request_context_.get(), new_storage_config, true));
    auto [ec, instance_group] = registry_manager_->GetInstanceGroup(request_context_.get(), "group3");
    ASSERT_EQ(EC_OK, ec);
    ASSERT_TRUE(instance_group);
    auto new_instance_group = *(instance_group);
    new_instance_group.set_user_data("new_test");
    new_instance_group.set_version(2);
    ASSERT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(request_context_.get(), new_instance_group, 0));

    // do recover again
    ASSERT_TRUE(InitRegistryManager());
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    {
        ASSERT_TRUE(WaitForStorageOpens(*registry_manager_->data_storage_manager(), {"storage"}));
        auto storage = registry_manager_->data_storage_manager()->GetDataStorageBackend("storage");
        ASSERT_TRUE(storage);
        ASSERT_TRUE(storage->Available());
        const auto storage_config = storage->GetStorageConfig();
        ASSERT_EQ("storage", storage_config.global_unique_name());
        ASSERT_TRUE(storage_config.is_available());
        ASSERT_EQ(DataStorageType::DATA_STORAGE_TYPE_HF3FS, storage_config.type());

        auto [ec, instance_group] = registry_manager_->GetInstanceGroup(request_context_.get(), "group3");
        ASSERT_EQ(EC_OK, ec);
        ASSERT_TRUE(instance_group);
        ASSERT_EQ("group3", instance_group->name());
        ASSERT_EQ(2, instance_group->version());
        ASSERT_EQ("new_test", instance_group->user_data());

        auto instance_info = registry_manager_->GetInstanceInfo(request_context_.get(), "instance3");
        ASSERT_TRUE(instance_info);
        ASSERT_EQ("instance3", instance_info->instance_id());
        ASSERT_EQ("group3", instance_info->instance_group_name());

        auto account_iter = registry_manager_->accounts_.find("user3");
        ASSERT_NE(registry_manager_->accounts_.end(), account_iter);
        ASSERT_EQ("user3", account_iter->second->user_name());
        ASSERT_EQ(AccountRole::ROLE_USER, account_iter->second->role());
    }
}

} // namespace kv_cache_manager
