#include <filesystem>
#include <fstream>
#include <future>
#include <optional>
#include <utility>

#include "src/master/common/cache/advanced_cache.h"
#include "src/master/common/env_util.h"
#include "src/master/common/request_context.h"
#include "src/master/common/unittest.h"
#include "src/master/config/account.h"
#include "src/master/config/cache_config.h"
#include "src/master/config/instance_group.h"
#include "src/master/config/instance_info.h"
#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/config/registry_local_backend.h"
#include "src/master/config/registry_manager.h"
#include "src/master/config/startup_config.h"
#include "src/master/data_storage/data_storage_manager.h"
#include "src/master/data_storage/storage_config.h"
#include "src/master/data_storage/test/storage_recovery.h"
#include "src/master/metrics/metrics_registry.h"

namespace kv_cache_manager {

class FaultInjectRegistryLocalBackend : public RegistryLocalBackend {
public:
    explicit FaultInjectRegistryLocalBackend(std::string instance_id) : instance_id_(std::move(instance_id)) {}

    ErrorCode
    UpsertField(const std::string &key, const std::string &field, const std::string &value) noexcept override {
        if (fail_next_group_upsert && key == "instance_group") {
            fail_next_group_upsert = false;
            return EC_ERROR;
        }
        if (fail_next_marker_upsert && key == "instance" && field == instance_id_ &&
            value == instance_id_ + ":retired") {
            fail_next_marker_upsert = false;
            return EC_ERROR;
        }
        if (fail_next_info_upsert && key == instance_id_ && field == instance_id_) {
            fail_next_info_upsert = false;
            return EC_ERROR;
        }
        return RegistryLocalBackend::UpsertField(key, field, value);
    }

    ErrorCode DeleteField(const std::string &key, const std::string &field) noexcept override {
        const ErrorCode ec = RegistryLocalBackend::DeleteField(key, field);
        if (lose_index_delete_reply && ec == EC_OK && key == "instance" && field == instance_id_) {
            lose_index_delete_reply = false;
            return EC_ERROR;
        }
        return ec;
    }

    ErrorCode Load(const std::string &key, std::map<std::string, std::string> &out) noexcept override {
        if (fail_next_instance_load && key == "instance") {
            fail_next_instance_load = false;
            return EC_ERROR;
        }
        return RegistryLocalBackend::Load(key, out);
    }

    bool fail_next_group_upsert = false;
    bool fail_next_instance_load = false;
    bool fail_next_info_upsert = false;
    bool fail_next_marker_upsert = false;
    bool lose_index_delete_reply = false;

private:
    std::string instance_id_;
};

class RegistryManagerLocalBackendTest : public TESTBASE {
public:
    void SetUp() override;
    void TearDown() override {}

public:
    bool InitRegistryManager(const std::string &uri);
    void AddNfsStorage(const std::string &global_unique_name, int key_count_per_file);
    ErrorCode TryCreateGroup(const std::string &name, const std::string &uri);
    void CreateInstanceGroup(const std::string &name, const std::string &uri = "local://?capacity=64");
    void RegisterInstance(const std::string &instance_group, const std::string &instance_id);
    ErrorCode TryUpdateSizing(const std::string &group, const std::string &args);
    void UpdateSizing(const std::string &group, const std::string &args);
    ErrorCode TryRegister(const std::string &group, const std::string &id);
    std::shared_ptr<NfsStorageSpec> GetDefaultNfsStorageSpec();

private:
    std::shared_ptr<RequestContext> request_context_;
    std::shared_ptr<RegistryManager> registry_manager_;
    std::shared_ptr<MetricsRegistry> metrics_registry_;
};

TEST_F(RegistryManagerLocalBackendTest, BootstrapOnlyOnceAcrossEmptyColdRestart) {
    const auto uri = "local://" + GetPrivateTestRuntimeDataPath() + "/seed.json";
    RequestContext ctx("seed");
    {
        RegistryManager manager(uri, std::make_shared<MetricsRegistry>());
        manager.memory_limit_probe_ = []() -> std::optional<uint64_t> { return 1000 * kCacheMiB; };
        ASSERT_TRUE(manager.Init());
        ASSERT_EQ(EC_OK, manager.DoRecover({}, "package/etc/default_startup_config.json"));
        ASSERT_EQ(EC_OK, manager.RemoveInstanceGroup(&ctx, "default"));
        ASSERT_EQ(EC_OK, manager.RemoveStorage(&ctx, "nfs_01"));
    }
    RegistryManager next(uri, std::make_shared<MetricsRegistry>());
    ASSERT_TRUE(next.Init());
    ASSERT_EQ(EC_OK, next.DoRecover({}, "missing-on-standby.json"));
    EXPECT_TRUE(next.ListStorage(&ctx).second.empty());
    EXPECT_FALSE(next.GetInstanceGroupConfig("default"));
}

TEST_F(RegistryManagerLocalBackendTest, StandbyNeverFinishesBootstrapOrRemovesRetiredInstances) {
    using Startup = RegistryStorageBackend::Startup;
    ASSERT_TRUE(InitRegistryManager("local://"));
    auto &registry = *registry_manager_;
    auto &storage = *registry.storage_;
    ASSERT_EQ(EC_OK, storage.SaveStartup({Startup::Pending, "uncommitted"}));
    EXPECT_EQ(EC_MISMATCH, registry.LoadStandbyRegistry());
    EXPECT_FALSE(registry.IsRecoverComplete());
    RegistryStorageBackend::Snapshot snapshot;
    ASSERT_EQ(EC_OK, storage.LoadAll({}, snapshot));
    EXPECT_EQ(Startup::Pending, snapshot.startup.state);
    EXPECT_EQ("uncommitted", snapshot.startup.seed);
    ASSERT_EQ(EC_OK, storage.SaveStartup({Startup::Complete, {}}));
    ASSERT_EQ(EC_OK, storage.UpsertField("instance", "old", "old:retired"));
    EXPECT_EQ(EC_MISMATCH, registry.LoadStandbyRegistry());
    ASSERT_EQ(EC_OK, storage.LoadAll({}, snapshot));
    EXPECT_EQ(std::vector<std::string>{"old"}, snapshot.retired);
}

TEST_F(RegistryManagerLocalBackendTest, ReplicaActivationChecksTermAndPreservesOpenedStorage) {
    ASSERT_TRUE(InitRegistryManager("local://"));
    auto &registry = *registry_manager_;
    registry.memory_limit_probe_ = []() -> std::optional<uint64_t> { return 1000 * kCacheMiB; };
    ASSERT_EQ(EC_OK, registry.LoadStandbyRegistry());
    StartupConfig seed;
    ASSERT_TRUE(seed.Load(""));
    const auto lease = std::make_shared<Lease>([] { return int64_t{1}; });
    lease->Grant(1, 100);
    const LeaseTerm old(lease);
    lease->Grant(2, 100);
    EXPECT_EQ(EC_MISMATCH, registry.ActivateReplica(old, &seed));
    EXPECT_TRUE(registry.ListStorage(request_context_.get()).second.empty());
    ASSERT_EQ(EC_OK, registry.ActivateReplica(LeaseTerm(lease), &seed));
    RegisterInstance("default", "live");
    const auto storage = registry.data_storage_manager()->GetDataStorageBackend("nfs_01");
    ASSERT_TRUE(storage);
    EXPECT_EQ(EC_EXIST, registry.LoadStandbyRegistry());
    EXPECT_EQ(EC_MISMATCH, registry.ActivateReplica(old));
    ASSERT_EQ(EC_OK, registry.ActivateReplica(LeaseTerm(lease)));
    EXPECT_EQ(storage, registry.data_storage_manager()->GetDataStorageBackend("nfs_01"));
    EXPECT_EQ(EC_MISMATCH, registry.ActivateReplica(LeaseTerm(lease), &seed));
}

TEST_F(RegistryManagerLocalBackendTest, InvalidBootstrapBudgetDoesNotPersistPendingSeed) {
    ASSERT_TRUE(InitRegistryManager("local://"));
    registry_manager_->memory_limit_probe_ = []() -> std::optional<uint64_t> { return 80 * kCacheMiB; };
    registry_manager_->SetMaxTotalIndexCapacityRatio(0.70);
    ASSERT_EQ(EC_CONFIG_ERROR, registry_manager_->DoRecover({}, "package/etc/default_startup_config.json"));
    EXPECT_FALSE(registry_manager_->IsRecoverComplete());
    RegistryStorageBackend::Snapshot snapshot;
    ASSERT_EQ(EC_OK, registry_manager_->storage_->LoadAll({}, snapshot));
    EXPECT_EQ(RegistryStorageBackend::Startup::Empty, snapshot.startup.state);
    EXPECT_TRUE(snapshot.storages.empty());
    EXPECT_TRUE(snapshot.groups.empty());

    registry_manager_->SetMaxTotalIndexCapacityRatio(0.80);
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover({}, "package/etc/default_startup_config.json"));
    const auto seed = registry_manager_->GetInstanceGroupConfig("default");
    ASSERT_TRUE(seed && seed->cache_budget());
    EXPECT_EQ(64 * kCacheMiB, seed->cache_budget()->CapacityBytes());
}

TEST_F(RegistryManagerLocalBackendTest, FailedPublishKeepsPendingSeed) {
    const auto path = GetPrivateTestRuntimeDataPath() + "/publish.json";
    const StandardUri uri("local://" + path);
    using Startup = RegistryStorageBackend::Startup;
    RegistryLocalBackend backend;
    ASSERT_EQ(EC_OK, backend.Init(uri));
    ASSERT_EQ(EC_OK, backend.SaveStartup({Startup::Pending, "original"}));
    std::filesystem::rename(path, path + ".old");
    std::filesystem::create_directory(path);
    EXPECT_EQ(EC_IO_ERROR, backend.SaveStartup({Startup::Complete, {}}));
    std::filesystem::remove(path);
    std::filesystem::rename(path + ".old", path);
    RegistryLocalBackend cold;
    ASSERT_EQ(EC_OK, cold.Init(uri));
    for (auto *reader : {&backend, &cold}) {
        RegistryStorageBackend::Snapshot snapshot;
        ASSERT_EQ(EC_OK, reader->LoadAll({}, snapshot));
        EXPECT_EQ(Startup::Pending, snapshot.startup.state);
        EXPECT_EQ("original", snapshot.startup.seed);
    }
    EXPECT_EQ(EC_OK, cold.SaveStartup({Startup::Complete, {}}));
}

void RegistryManagerLocalBackendTest::SetUp() {
    metrics_registry_ = std::make_shared<MetricsRegistry>();
    request_context_ = std::make_shared<RequestContext>("test");
}

bool RegistryManagerLocalBackendTest::InitRegistryManager(const std::string &uri) {
    registry_manager_ = std::make_shared<RegistryManager>(uri, metrics_registry_);
    // Keep simulated container limits independent of the test runner's MemTotal.
    registry_manager_->system_memory_probe_ = []() -> uint64_t { return 8 * 1024 * kCacheMiB; };
    return registry_manager_->Init();
}

void RegistryManagerLocalBackendTest::AddNfsStorage(const std::string &global_unique_name, int key_count_per_file) {
    std::shared_ptr<NfsStorageSpec> spec = GetDefaultNfsStorageSpec();
    spec->set_key_count_per_file(key_count_per_file);
    StorageConfig storage_config(DataStorageType::DATA_STORAGE_TYPE_NFS, global_unique_name, spec);
    auto ec = registry_manager_->AddStorage(request_context_.get(), storage_config);
    ASSERT_EQ(EC_OK, ec);
}

void RegistryManagerLocalBackendTest::CreateInstanceGroup(const std::string &name, const std::string &uri) {
    ASSERT_EQ(EC_OK, TryCreateGroup(name, uri));
}

ErrorCode RegistryManagerLocalBackendTest::TryCreateGroup(const std::string &name, const std::string &uri) {
    std::shared_ptr<InstanceGroup> instance_group = std::make_shared<InstanceGroup>();
    auto meta_indexer_config = std::make_shared<MetaIndexerConfig>();
    meta_indexer_config->GetMetaStorageBackendConfig()->SetStorageUri(uri);
    auto cache_config = std::make_shared<CacheConfig>();
    cache_config->meta_indexer_config_ = meta_indexer_config;
    cache_config->cache_prefer_strategy_ = CachePreferStrategy::CPS_PREFER_3FS;
    auto cache_reclaim_stratrgy = std::make_shared<CacheReclaimStrategy>();
    cache_config->set_reclaim_strategy(cache_reclaim_stratrgy);
    instance_group->set_cache_config(cache_config);
    instance_group->set_name(name);
    instance_group->set_version(0);
    instance_group->set_user_data("test test\ttest"); // support space, \t, etc.
    RequestContext context(name);
    return registry_manager_->CreateInstanceGroup(&context, *instance_group);
}

void RegistryManagerLocalBackendTest::RegisterInstance(const std::string &instance_group,
                                                       const std::string &instance_id) {
    LocationSpecInfo info;
    ModelDeployment model_deployment;
    auto ec = registry_manager_->RegisterInstance(
        request_context_.get(), instance_group, instance_id, 1024, {info}, model_deployment, {}, 0);
    ASSERT_EQ(EC_OK, ec);
}

std::shared_ptr<NfsStorageSpec> RegistryManagerLocalBackendTest::GetDefaultNfsStorageSpec() {
    std::shared_ptr<NfsStorageSpec> spec(new NfsStorageSpec);
    spec->set_key_count_per_file(1);
    spec->set_root_path(GetPrivateTestRuntimeDataPath() + "/nfs_root/");
    return spec;
}

TEST_F(RegistryManagerLocalBackendTest, TestInit) {
    // test success without local path
    ASSERT_TRUE(InitRegistryManager(/*uri*/ "local://?cluster_name=test"));

    // test success with local path
    std::string local_path = GetPrivateTestRuntimeDataPath() + "_registry_local_backend_file1";
    std::string uri = "local://" + local_path + "?cluster_name=test";
    ASSERT_TRUE(InitRegistryManager(uri));
}

TEST_F(RegistryManagerLocalBackendTest, TestRemovingInstanceIntentSurvivesRecover) {
    const std::string path = GetPrivateTestRuntimeDataPath() + "_removing_instance_registry";
    ASSERT_TRUE(InitRegistryManager("local://" + path + "?cluster_name=test"));
    CreateInstanceGroup("group1");
    RegisterInstance("group1", "__kvcm_internal_removing_instance_registry__");
    ASSERT_EQ(EC_OK,
              registry_manager_->RemoveInstance(
                  request_context_.get(), "group1", "__kvcm_internal_removing_instance_registry__"));
    RegisterInstance("group1", "instance1");
    std::map<std::string, std::string> fields;
    ASSERT_EQ(EC_OK, registry_manager_->storage_->Load("instance", fields));
    EXPECT_EQ("instance1", fields.at("instance1"));

    ASSERT_EQ(EC_OK, registry_manager_->BeginRemoveInstance(request_context_.get(), "instance1"));
    EXPECT_EQ(EC_NOENT, registry_manager_->storage_->Load("__kvcm_internal_removing_instance_registry__", fields));
    ASSERT_EQ(EC_OK, registry_manager_->storage_->Load("instance1", fields));
    InstanceInfo deleting;
    ASSERT_TRUE(deleting.FromJsonString(fields.at("instance1")));
    EXPECT_EQ(InstanceInfo::State::kDeleting, deleting.state());
    ASSERT_EQ(EC_OK, registry_manager_->storage_->Load("instance", fields));
    EXPECT_EQ("instance1", fields.at("instance1"));
    EXPECT_EQ(nullptr, registry_manager_->GetInstanceInfo(request_context_.get(), "instance1"));
    ASSERT_NE(nullptr, registry_manager_->GetRemovingInstanceInfo("instance1"));
    EXPECT_NE(EC_OK, registry_manager_->RemoveInstanceGroup(request_context_.get(), "group1"));
    auto [group_ec, group] = registry_manager_->GetInstanceGroup(request_context_.get(), "group1");
    ASSERT_EQ(EC_OK, group_ec);
    auto updated_group = *group;
    updated_group.set_version(group->version() + 1);
    EXPECT_NE(EC_OK, registry_manager_->UpdateInstanceGroup(request_context_.get(), updated_group, group->version()));
    EXPECT_NE(EC_OK,
              registry_manager_->RegisterInstance(
                  request_context_.get(), "group1", "instance1", 1024, {LocationSpecInfo{}}, ModelDeployment{}, {}, 0));

    ASSERT_EQ(EC_OK, registry_manager_->DoCleanup());
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    ASSERT_NE(nullptr, registry_manager_->GetRemovingInstanceInfo("instance1"));
    EXPECT_EQ(nullptr, registry_manager_->GetInstanceInfo(request_context_.get(), "instance1"));
    ASSERT_EQ(EC_OK, registry_manager_->BeginRemoveInstance(request_context_.get(), "instance1"));
    ASSERT_EQ(EC_OK, registry_manager_->CompleteRemoveInstance("instance1"));
    EXPECT_EQ(nullptr, registry_manager_->GetRemovingInstanceInfo("instance1"));
    EXPECT_EQ(EC_NOENT, registry_manager_->storage_->Load("instance1", fields));
    EXPECT_EQ(EC_NOENT, registry_manager_->storage_->Load("instance", fields));
    RegisterInstance("group1", "instance1");
}

TEST_F(RegistryManagerLocalBackendTest, TestRetiredInstanceRecordRecovery) {
    const std::string path = GetPrivateTestRuntimeDataPath() + "_retired_instance_registry";
    ASSERT_TRUE(InitRegistryManager("local://" + path + "?cluster_name=test"));
    CreateInstanceGroup("group1");
    RegisterInstance("group1", "retired_with_info");
    RegisterInstance("group1", "retired_without_info");
    RegisterInstance("group1", "serving_instance");

    ASSERT_EQ(EC_OK, registry_manager_->BeginRemoveInstance(request_context_.get(), "retired_with_info"));
    ASSERT_EQ(EC_OK, registry_manager_->BeginRemoveInstance(request_context_.get(), "retired_without_info"));
    ASSERT_EQ(EC_OK,
              registry_manager_->storage_->UpsertField("instance", "retired_with_info", "retired_with_info:retired"));
    ASSERT_EQ(
        EC_OK,
        registry_manager_->storage_->UpsertField("instance", "retired_without_info", "retired_without_info:retired"));
    ASSERT_EQ(EC_OK, registry_manager_->storage_->DeleteField("retired_without_info", "retired_without_info"));

    ASSERT_EQ(EC_OK, registry_manager_->DoCleanup());
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    std::map<std::string, std::string> fields;
    EXPECT_EQ(EC_NOENT, registry_manager_->storage_->Load("retired_with_info", fields));
    EXPECT_EQ(EC_NOENT, registry_manager_->storage_->Load("retired_without_info", fields));
    ASSERT_EQ(EC_OK, registry_manager_->storage_->Load("instance", fields));
    EXPECT_EQ(0, fields.count("retired_with_info"));
    EXPECT_EQ(0, fields.count("retired_without_info"));
    EXPECT_EQ(1, fields.count("serving_instance"));
    EXPECT_EQ(nullptr, registry_manager_->GetRemovingInstanceInfo("retired_with_info"));
    EXPECT_EQ(nullptr, registry_manager_->GetRemovingInstanceInfo("retired_without_info"));
}

TEST_F(RegistryManagerLocalBackendTest, TestAmbiguousFinalIndexDeleteDoesNotRecreateInstanceInfo) {
    const std::string path = GetPrivateTestRuntimeDataPath() + "_ambiguous_final_index_delete";
    const std::string uri = "local://" + path + "?cluster_name=test";
    const std::string instance_id = "instance1";
    ASSERT_TRUE(InitRegistryManager(uri));
    CreateInstanceGroup("group1");
    RegisterInstance("group1", instance_id);

    auto backend = std::make_unique<FaultInjectRegistryLocalBackend>(instance_id);
    ASSERT_EQ(EC_OK, backend->Init(StandardUri::FromUri(uri)));
    auto *fault_backend = backend.get();
    backend->fail_next_info_upsert = true;
    backend->lose_index_delete_reply = true;
    registry_manager_->storage_ = std::move(backend);

    EXPECT_EQ(EC_ERROR, registry_manager_->BeginRemoveInstance(request_context_.get(), instance_id));
    EXPECT_EQ(nullptr, registry_manager_->GetInstanceInfo(request_context_.get(), instance_id));
    ASSERT_EQ(EC_OK, registry_manager_->BeginRemoveInstance(request_context_.get(), instance_id));
    std::map<std::string, std::string> fields;
    ASSERT_EQ(EC_OK, registry_manager_->storage_->Load(instance_id, fields));
    InstanceInfo deleting;
    ASSERT_TRUE(deleting.FromJsonString(fields.at(instance_id)));
    EXPECT_EQ(InstanceInfo::State::kDeleting, deleting.state());
    fault_backend->fail_next_info_upsert = true;
    EXPECT_EQ(EC_ERROR, registry_manager_->BeginRemoveInstance(request_context_.get(), instance_id));
    EXPECT_EQ(EC_OK, registry_manager_->BeginRemoveInstance(request_context_.get(), instance_id));
    EXPECT_EQ(EC_ERROR, registry_manager_->CompleteRemoveInstance(instance_id));

    EXPECT_EQ(EC_NOENT, registry_manager_->storage_->Load(instance_id, fields));
    EXPECT_EQ(EC_NOENT, registry_manager_->storage_->Load("instance", fields));
    ASSERT_EQ(EC_OK, registry_manager_->BeginRemoveInstance(request_context_.get(), instance_id));
    EXPECT_EQ(EC_NOENT, registry_manager_->storage_->Load(instance_id, fields));

    ASSERT_TRUE(InitRegistryManager(uri)); // Simulate a restart before the next CompleteRemoveInstance.
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    EXPECT_EQ(nullptr, registry_manager_->GetRemovingInstanceInfo(instance_id));
    EXPECT_EQ(EC_NOENT, registry_manager_->storage_->Load(instance_id, fields));
    RegisterInstance("group1", instance_id);
}

TEST_F(RegistryManagerLocalBackendTest, RetiredRemovalRetriesFailedMarker) {
    const std::string path = GetPrivateTestRuntimeDataPath() + "_retired_removal_phase";
    const std::string uri = "local://" + path + "?cluster_name=test";
    const std::string instance_id = "instance1";
    ASSERT_TRUE(InitRegistryManager(uri));
    CreateInstanceGroup("group1");
    RegisterInstance("group1", instance_id);
    ASSERT_EQ(EC_OK, registry_manager_->BeginRemoveInstance(request_context_.get(), instance_id));

    auto backend = std::make_unique<FaultInjectRegistryLocalBackend>(instance_id);
    ASSERT_EQ(EC_OK, backend->Init(StandardUri::FromUri(uri)));
    backend->fail_next_marker_upsert = true;
    registry_manager_->storage_ = std::move(backend);
    EXPECT_EQ(EC_ERROR, registry_manager_->CompleteRemoveInstance(instance_id));
    EXPECT_TRUE(registry_manager_->IsInstanceRemovalRetired(instance_id));

    EXPECT_TRUE(registry_manager_->IsInstanceRemovalRetired(instance_id));
    EXPECT_EQ(EC_OK, registry_manager_->CompleteRemoveInstance(instance_id));
    EXPECT_EQ(nullptr, registry_manager_->GetRemovingInstanceInfo(instance_id));
}

TEST_F(RegistryManagerLocalBackendTest, MalformedRecordPreventsPartialPublication) {
    const std::string path = GetPrivateTestRuntimeDataPath() + "_malformed_deleting_registry";
    ASSERT_TRUE(InitRegistryManager("local://" + path + "?cluster_name=test"));
    CreateInstanceGroup("group1");
    RegisterInstance("group1", "healthy_instance");
    ASSERT_EQ(EC_OK, registry_manager_->storage_->UpsertField("instance", "broken_instance", "broken_instance"));
    ASSERT_EQ(EC_OK, registry_manager_->storage_->UpsertField("broken_instance", "broken_instance", "invalid_json"));

    ASSERT_EQ(EC_OK, registry_manager_->DoCleanup());
    EXPECT_NE(EC_OK, registry_manager_->DoRecover());
    EXPECT_EQ(nullptr, registry_manager_->GetInstanceInfo(request_context_.get(), "healthy_instance"));
}

TEST_F(RegistryManagerLocalBackendTest, TestStorageManagement) {
    std::string local_path = GetPrivateTestRuntimeDataPath() + "_registry_local_backend_storage_test";
    std::string uri = "local://" + local_path + "?cluster_name=test";
    ASSERT_TRUE(InitRegistryManager(uri));

    // Test AddStorage
    AddNfsStorage("storage1", 1);
    AddNfsStorage("storage2", 2); // Different key count per file

    // Verify storage was added
    auto storage1 = registry_manager_->data_storage_manager()->GetDataStorageBackend("storage1");
    ASSERT_TRUE(storage1);
    ASSERT_TRUE(storage1->Available());
    ASSERT_EQ(DataStorageType::DATA_STORAGE_TYPE_NFS, storage1->GetStorageConfig().type());

    auto storage2 = registry_manager_->data_storage_manager()->GetDataStorageBackend("storage2");
    ASSERT_TRUE(storage2);
    ASSERT_TRUE(storage2->Available());
    ASSERT_EQ(DataStorageType::DATA_STORAGE_TYPE_NFS, storage2->GetStorageConfig().type());

    // Test ListStorage
    auto [ec_list, storage_configs] = registry_manager_->ListStorage(request_context_.get());
    ASSERT_EQ(EC_OK, ec_list);
    ASSERT_EQ(2, storage_configs.size());

    // Test DisableStorage
    auto ec_disable = registry_manager_->DisableStorage(request_context_.get(), "storage1");
    ASSERT_EQ(EC_OK, ec_disable);

    storage1 = registry_manager_->data_storage_manager()->GetDataStorageBackend("storage1");
    ASSERT_TRUE(storage1);
    ASSERT_FALSE(storage1->Available());

    // Test EnableStorage
    auto ec_enable = registry_manager_->EnableStorage(request_context_.get(), "storage1");
    ASSERT_EQ(EC_OK, ec_enable);

    storage1 = registry_manager_->data_storage_manager()->GetDataStorageBackend("storage1");
    ASSERT_TRUE(storage1);
    ASSERT_TRUE(storage1->Available());

    // Test UpdateStorage
    std::shared_ptr<NfsStorageSpec> new_spec = GetDefaultNfsStorageSpec();
    new_spec->set_root_path(GetPrivateTestRuntimeDataPath() + "/new_nfs_root/");
    StorageConfig new_storage_config(DataStorageType::DATA_STORAGE_TYPE_NFS, "storage1", new_spec);
    auto ec_update = registry_manager_->UpdateStorage(request_context_.get(), new_storage_config, true);
    ASSERT_EQ(EC_OK, ec_update);

    // Check that the new root path is updated
    auto updated_storage1 = registry_manager_->data_storage_manager()->GetDataStorageBackend("storage1");
    ASSERT_TRUE(updated_storage1);
    ASSERT_EQ(
        GetPrivateTestRuntimeDataPath() + "/new_nfs_root/",
        std::dynamic_pointer_cast<NfsStorageSpec>(updated_storage1->GetStorageConfig().storage_spec())->root_path());

    // TairMempool type is persisted in CacheLocation and usage accounting; reject conversion in place.
    StorageConfig changed_type_config(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD, "storage1", nullptr);
    ASSERT_EQ(EC_BADARGS, registry_manager_->UpdateStorage(request_context_.get(), changed_type_config, true));
    updated_storage1 = registry_manager_->data_storage_manager()->GetDataStorageBackend("storage1");
    ASSERT_TRUE(updated_storage1);
    ASSERT_EQ(DataStorageType::DATA_STORAGE_TYPE_NFS, updated_storage1->GetStorageConfig().type());

    // Test RemoveStorage
    auto ec_remove = registry_manager_->RemoveStorage(request_context_.get(), "storage2");
    ASSERT_EQ(EC_OK, ec_remove);

    storage2 = registry_manager_->data_storage_manager()->GetDataStorageBackend("storage2");
    ASSERT_FALSE(storage2);
}

TEST_F(RegistryManagerLocalBackendTest, TestTairMempoolMediaTypeIsImmutable) {
    const std::string local_path = GetPrivateTestRuntimeDataPath() + "_registry_local_backend_tair_media_test";
    ASSERT_TRUE(InitRegistryManager("local://" + local_path + "?cluster_name=test"));

    auto verify_media_type_change_rejected = [this](const std::string &storage_name,
                                                    uint16_t current_media_type,
                                                    uint16_t requested_media_type) {
        AddNfsStorage(storage_name, 1);
        const auto backend = registry_manager_->data_storage_manager()->GetDataStorageBackend(storage_name);
        ASSERT_TRUE(backend);

        auto current_spec = std::make_shared<TairMemPoolStorageSpec>();
        current_spec->set_domain("pace.meta");
        current_spec->set_timeout(5000);
        current_spec->set_media_type(current_media_type);
        // This open-source test uses an NFS backend as a configured-backend holder because the
        // open-source TairMempool backend is intentionally non-functional.
        backend->config_ = StorageConfig(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, storage_name, current_spec);

        auto requested_spec = std::make_shared<TairMemPoolStorageSpec>(*current_spec);
        requested_spec->set_media_type(requested_media_type);
        StorageConfig requested_config(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, storage_name, requested_spec);
        ASSERT_EQ(EC_BADARGS, registry_manager_->UpdateStorage(request_context_.get(), requested_config, true));

        const auto unchanged_backend = registry_manager_->data_storage_manager()->GetDataStorageBackend(storage_name);
        ASSERT_EQ(backend, unchanged_backend);
        const auto unchanged_spec =
            std::dynamic_pointer_cast<TairMemPoolStorageSpec>(unchanged_backend->GetStorageConfig().storage_spec());
        ASSERT_TRUE(unchanged_spec);
        ASSERT_EQ(current_media_type, unchanged_spec->media_type());
    };

    verify_media_type_change_rejected("pace_dram", kTairMemPoolMediaTypeDram, kTairMemPoolMediaTypeSsd);
    verify_media_type_change_rejected("pace_legacy_ssd", kTairMemPoolMediaTypeSsd, kTairMemPoolMediaTypeDram);
}

TEST_F(RegistryManagerLocalBackendTest, TestInstanceGroupManagement) {
    std::string local_path = GetPrivateTestRuntimeDataPath() + "_registry_local_backend_group_test";
    std::string uri = "local://" + local_path + "?cluster_name=test";
    ASSERT_TRUE(InitRegistryManager(uri));

    // Test CreateInstanceGroup
    CreateInstanceGroup("group1");
    CreateInstanceGroup("group2");

    // Test GetInstanceGroup
    auto [ec_get, instance_group] = registry_manager_->GetInstanceGroup(request_context_.get(), "group1");
    ASSERT_EQ(EC_OK, ec_get);
    ASSERT_TRUE(instance_group);
    ASSERT_EQ("group1", instance_group->name());
    ASSERT_EQ(0, instance_group->version());
    ASSERT_EQ("test test\ttest", instance_group->user_data());

    // Test ListInstanceGroup
    auto [ec_list, instance_groups] = registry_manager_->ListInstanceGroup(request_context_.get());
    ASSERT_EQ(EC_OK, ec_list);
    ASSERT_EQ(2, instance_groups.size());

    // Test UpdateInstanceGroup
    auto new_instance_group = *(instance_group);
    new_instance_group.set_user_data("updated_test");
    new_instance_group.set_version(1);
    auto ec_update = registry_manager_->UpdateInstanceGroup(request_context_.get(), new_instance_group, 0);
    ASSERT_EQ(EC_OK, ec_update);

    auto [ec_get_updated, updated_instance_group] =
        registry_manager_->GetInstanceGroup(request_context_.get(), "group1");
    ASSERT_EQ(EC_OK, ec_get_updated);
    ASSERT_TRUE(updated_instance_group);
    ASSERT_EQ("group1", updated_instance_group->name());
    ASSERT_EQ(1, updated_instance_group->version());
    ASSERT_EQ("updated_test", updated_instance_group->user_data());

    // Test RemoveInstanceGroup
    auto ec_remove = registry_manager_->RemoveInstanceGroup(request_context_.get(), "group2");
    ASSERT_EQ(EC_OK, ec_remove);

    auto [ec_get_removed, removed_instance_group] =
        registry_manager_->GetInstanceGroup(request_context_.get(), "group2");
    ASSERT_EQ(EC_NOENT, ec_get_removed);
    ASSERT_FALSE(removed_instance_group);

    auto [ec_list_after_remove, instance_groups_after_remove] =
        registry_manager_->ListInstanceGroup(request_context_.get());
    ASSERT_EQ(EC_OK, ec_list_after_remove);
    ASSERT_EQ(1, instance_groups_after_remove.size());
}

void RegistryManagerLocalBackendTest::UpdateSizing(const std::string &group, const std::string &args) {
    ASSERT_EQ(EC_OK, TryUpdateSizing(group, args));
}

ErrorCode RegistryManagerLocalBackendTest::TryUpdateSizing(const std::string &group, const std::string &args) {
    const auto current = registry_manager_->GetInstanceGroupConfig(group);
    InstanceGroup updated;
    if (!current || !updated.FromJsonString(current->ToJsonString())) {
        return EC_CONFIG_ERROR;
    }
    updated.set_version(current->version() + 1);
    updated.cache_config()->meta_indexer_config()->GetMetaStorageBackendConfig()->SetStorageUri(
        "local://?num_shard_bits=auto&" + args);
    return registry_manager_->UpdateInstanceGroup(request_context_.get(), updated, current->version());
}

ErrorCode RegistryManagerLocalBackendTest::TryRegister(const std::string &group, const std::string &id) {
    RequestContext context(id);
    return registry_manager_->RegisterInstance(&context, group, id, 1024, {LocationSpecInfo{}}, {}, {}, 0);
}

TEST_F(RegistryManagerLocalBackendTest, FailedRegistrationLeavesGroupBudgetAvailable) {
    const auto uri = "local://" + GetPrivateTestRuntimeDataPath() + "_failed_registration";
    ASSERT_TRUE(InitRegistryManager(uri));
    registry_manager_->memory_limit_probe_ = []() -> std::optional<uint64_t> { return 1000 * kCacheMiB; };
    CreateInstanceGroup("g");
    UpdateSizing("g", "capacity=auto");
    auto backend = std::make_unique<FaultInjectRegistryLocalBackend>("a");
    ASSERT_EQ(EC_OK, backend->Init(StandardUri::FromUri(uri)));
    backend->fail_next_info_upsert = true;
    registry_manager_->storage_ = std::move(backend);
    EXPECT_EQ(EC_ERROR, TryRegister("g", "a"));
    EXPECT_EQ(nullptr, registry_manager_->GetInstanceInfo(request_context_.get(), "a"));
    EXPECT_EQ(EC_OK, TryRegister("g", "a"));
    EXPECT_EQ(EC_OK, TryRegister("g", "b"));
}

TEST_F(RegistryManagerLocalBackendTest, RetiredRemovalKeepsGroupBudgetUntilLastCacheIsReleased) {
    const auto uri = "local://" + GetPrivateTestRuntimeDataPath() + "_retired_budget";
    ASSERT_TRUE(InitRegistryManager(uri));
    registry_manager_->memory_limit_probe_ = []() -> std::optional<uint64_t> { return 1000 * kCacheMiB; };
    CreateInstanceGroup("g");
    UpdateSizing("g", "capacity=auto");
    ASSERT_EQ(EC_OK, TryRegister("g", "a"));
    ASSERT_EQ(EC_OK, registry_manager_->BeginRemoveInstance(request_context_.get(), "a"));
    const auto pending = registry_manager_->GetRemovingInstanceInfo("a");
    ASSERT_TRUE(pending);
    const auto &budget = pending->cache_budget();
    ASSERT_TRUE(budget);
    auto cache = NewLRUCache(750 * kCacheMiB, 1);
    ASSERT_TRUE(cache);
    budget->Bind(cache);

    auto backend = std::make_unique<FaultInjectRegistryLocalBackend>("a");
    ASSERT_EQ(EC_OK, backend->Init(StandardUri::FromUri(uri)));
    backend->fail_next_marker_upsert = true;
    registry_manager_->storage_ = std::move(backend);
    ASSERT_EQ(EC_ERROR, registry_manager_->CompleteRemoveInstance("a"));
    ASSERT_TRUE(registry_manager_->IsInstanceRemovalRetired("a"));
    EXPECT_EQ(EC_OK, TryRegister("g", "b"));
    EXPECT_EQ(EC_ERROR, registry_manager_->RemoveInstanceGroup(request_context_.get(), "g"));
    EXPECT_EQ(EC_OK, registry_manager_->CompleteRemoveInstance("a"));
    EXPECT_EQ(EC_OK, registry_manager_->RemoveInstance(request_context_.get(), "g", "b"));
    EXPECT_EQ(EC_ERROR, registry_manager_->RemoveInstanceGroup(request_context_.get(), "g"));
    EXPECT_EQ(EC_BADARGS, TryCreateGroup("other", "local://?capacity=51"));
    cache.reset();
    EXPECT_EQ(EC_OK, registry_manager_->RemoveInstanceGroup(request_context_.get(), "g"));
    EXPECT_EQ(EC_OK, TryCreateGroup("other", "local://?capacity=800"));
}

TEST_F(RegistryManagerLocalBackendTest, GroupShrinkUsesCombinedLiveUsageAndNeverEvictsLocally) {
    ASSERT_TRUE(InitRegistryManager("local://?cluster_name=live_capacity"));
    registry_manager_->memory_limit_probe_ = []() -> std::optional<uint64_t> { return 1000 * kCacheMiB; };
    CreateInstanceGroup("one", "local://?group_index_capacity_ratio=0.7");
    const auto group = registry_manager_->GetInstanceGroupConfig("one");
    ASSERT_TRUE(group->cache_budget());
    const auto shared = group->cache_budget();
    InstanceGroup reloaded(*group);
    ASSERT_TRUE(reloaded.FromJsonString(group->ToJsonString()));
    EXPECT_FALSE(reloaded.cache_budget());
    Cache::CacheItemHelper helper;
    std::vector<std::shared_ptr<Cache>> caches;
    // At 650 MiB the hot shard on "a" exceeds its equal share of 325 MiB.
    for (const auto &[id, charge_mib] : {std::pair{"a", 330}, std::pair{"b", 280}}) {
        ASSERT_EQ(EC_OK, TryRegister("one", id));
        const auto info = registry_manager_->GetInstanceInfo(request_context_.get(), id);
        const auto &budget = info->cache_budget();
        ASSERT_TRUE(budget);
        EXPECT_EQ(700u, budget->sizing().capacity_mib);
        auto cache = NewLRUCache(700 * kCacheMiB,
                                 /*num_shard_bits=*/1,
                                 /*strict_capacity_limit=*/true,
                                 /*no_evict_on_insert=*/true);
        ASSERT_TRUE(cache);
        budget->Bind(cache);
        ASSERT_EQ(EC_OK, cache->Insert("k", nullptr, &helper, charge_mib * kCacheMiB));
        caches.push_back(cache);
        const auto live = registry_manager_->GetInstanceCacheSizing(*info);
        ASSERT_TRUE(live);
        EXPECT_EQ(1, live->shard_bits);
        EXPECT_EQ(700u, live->capacity_mib);
    }
    const auto used = shared->MeasureUsage();
    ASSERT_GE(used, 610 * kCacheMiB);
    EXPECT_EQ(EC_BADARGS, TryUpdateSizing("one", "capacity=500"));
    EXPECT_EQ(group, registry_manager_->GetInstanceGroupConfig("one"));
    EXPECT_EQ(700 * kCacheMiB, shared->CapacityBytes());
    for (const auto &cache : caches) {
        EXPECT_EQ(700 * kCacheMiB, cache->GetCapacity());
    }
    UpdateSizing("one", "capacity=650");
    // The combined usage exceeds 90%. Existing groups still track usage and enforce sizing without opting in.
    EXPECT_EQ(used, shared->UsageBytes());
    EXPECT_FALSE(shared->WriteStopped());
    EXPECT_FALSE(shared->ShouldReclaim());
    UpdateSizing("one", "capacity=650&enable_index_watermarks=true");
    EXPECT_TRUE(shared->ShouldReclaim());
    EXPECT_EQ(shared, registry_manager_->GetInstanceGroupConfig("one")->cache_budget());
    EXPECT_EQ(650 * kCacheMiB, shared->CapacityBytes());
    const auto original = registry_manager_->GetGroupCacheSizing(*group);
    ASSERT_TRUE(original && original->capacity_auto);
    EXPECT_DOUBLE_EQ(0.7, original->group_index_capacity_ratio);
    EXPECT_EQ(used, shared->UsageBytes());
    for (const auto &cache : caches) {
        EXPECT_EQ(650 * kCacheMiB, cache->GetCapacity());
        const auto free_bytes = cache->GetCapacity() - cache->GetUsage();
        EXPECT_GE(cache->GetAvailableCapacity("k"), free_bytes / 2);
        EXPECT_LE(cache->GetAvailableCapacity("k"), (free_bytes + 1) / 2);
        auto *handle = cache->Lookup("k");
        ASSERT_NE(nullptr, handle);
        cache->Release(handle);
    }
    for (const auto *id : {"a", "b"}) {
        const auto info = registry_manager_->GetInstanceInfo(request_context_.get(), id);
        const auto live = registry_manager_->GetInstanceCacheSizing(*info);
        ASSERT_TRUE(live);
        EXPECT_FALSE(live->capacity_auto);
        EXPECT_EQ(650u, live->capacity_mib);
        EXPECT_EQ(1, live->shard_bits);
        EXPECT_TRUE(RegistryManager::IndexWriteStopped(*info));
        EXPECT_TRUE(RegistryManager::HasIndexUsage(*info));
    }
    ASSERT_TRUE(caches.back()->Erase("k"));
    shared->Refresh();
    EXPECT_FALSE(shared->WriteStopped());
    UpdateSizing("one", "capacity=800");
    for (const auto &cache : caches) {
        EXPECT_EQ(800 * kCacheMiB, cache->GetCapacity());
        const auto free_bytes = cache->GetCapacity() - cache->GetUsage();
        EXPECT_GE(cache->GetAvailableCapacity("k"), free_bytes / 2);
        EXPECT_LE(cache->GetAvailableCapacity("k"), (free_bytes + 1) / 2);
    }
    ASSERT_TRUE(caches.front()->Erase("k"));
    caches.clear();
    const auto released = registry_manager_->GetInstanceInfo(request_context_.get(), "a");
    EXPECT_FALSE(registry_manager_->GetInstanceCacheSizing(*released));
}

TEST_F(RegistryManagerLocalBackendTest, HostMemoryBoundsAutomaticCapacityAndTotalBudget) {
    constexpr uint64_t kGiB = 1024 * kCacheMiB;
    ASSERT_TRUE(InitRegistryManager("local://?cluster_name=host_budget"));
    registry_manager_->memory_limit_probe_ = []() -> std::optional<uint64_t> { return 64 * kGiB; };
    registry_manager_->system_memory_probe_ = []() -> uint64_t { return 20 * kGiB; };
    CreateInstanceGroup("default", "");
    const auto group = registry_manager_->GetInstanceGroupConfig("default");
    ASSERT_TRUE(group);
    const auto policy = registry_manager_->GetGroupCacheSizing(*group);
    ASSERT_TRUE(policy);
    EXPECT_TRUE(policy->capacity_auto);
    EXPECT_TRUE(policy->num_shard_bits_auto);
    EXPECT_DOUBLE_EQ(0.75, policy->group_index_capacity_ratio);
    ASSERT_EQ(EC_OK, TryRegister("default", "a"));
    const auto instance = registry_manager_->GetInstanceInfo(request_context_.get(), "a");
    ASSERT_TRUE(instance);
    const auto &budget = instance->cache_budget();
    ASSERT_TRUE(budget);
    EXPECT_EQ(15 * kGiB, budget->sizing().EffectiveCapacityBytes());
    EXPECT_EQ(12, budget->sizing().shard_bits);
    EXPECT_EQ(EC_OK, TryRegister("default", "b"));

    // The remaining 5% of host memory fits exactly, including after registry recovery.
    CreateInstanceGroup("small", "local://?group_index_capacity_ratio=0.05");
    ASSERT_EQ(EC_OK, TryRegister("small", "c"));
    ASSERT_EQ(EC_OK, registry_manager_->DoCleanup());
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    EXPECT_TRUE(registry_manager_->GetInstanceInfo(request_context_.get(), "a"));
    EXPECT_TRUE(registry_manager_->GetInstanceInfo(request_context_.get(), "c"));
    EXPECT_EQ(EC_OK, TryRegister("small", "d"));
    EXPECT_EQ(EC_BADARGS, TryCreateGroup("extra", "local://?capacity=1"));
}

TEST_F(RegistryManagerLocalBackendTest, MissingMemoryLimitsUseDefaultsUntilHostMemoryIsKnown) {
    ScopedEnv bare_metal("KUBERNETES_SERVICE_HOST", nullptr);
    ASSERT_TRUE(InitRegistryManager("local://?cluster_name=missing_limits"));
    registry_manager_->memory_limit_probe_ = []() -> std::optional<uint64_t> { return std::nullopt; };
    registry_manager_->system_memory_probe_ = []() -> uint64_t { return 0; };
    CreateInstanceGroup("fixed", "local://?capacity=50");
    CreateInstanceGroup("auto", "local://?num_shard_bits=3");
    ASSERT_EQ(EC_OK, TryRegister("fixed", "a"));
    ASSERT_EQ(EC_OK, TryRegister("auto", "b"));
    const auto fixed = registry_manager_->GetInstanceGroupConfig("fixed");
    const auto automatic = registry_manager_->GetInstanceGroupConfig("auto");
    ASSERT_TRUE(fixed && fixed->cache_budget() && automatic && automatic->cache_budget());
    EXPECT_EQ(50 * kCacheMiB, fixed->cache_budget()->CapacityBytes());
    EXPECT_EQ(65536 * kCacheMiB, automatic->cache_budget()->CapacityBytes());

    registry_manager_->system_memory_probe_ = []() -> uint64_t { return 1000 * kCacheMiB; };
    ASSERT_EQ(EC_OK, registry_manager_->DoCleanup());
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    const auto instance = registry_manager_->GetInstanceInfo(request_context_.get(), "b");
    ASSERT_TRUE(instance);
    const auto &budget = instance->cache_budget();
    ASSERT_TRUE(budget);
    EXPECT_TRUE(budget->sizing().capacity_auto);
    EXPECT_EQ(750u, budget->sizing().capacity_mib);
    EXPECT_FALSE(budget->sizing().num_shard_bits_auto);
    EXPECT_EQ(3, budget->sizing().shard_bits);
    EXPECT_EQ(EC_OK, TryRegister("fixed", "c"));
}

TEST_F(RegistryManagerLocalBackendTest, KubernetesRechecksAutomaticCapacityOnCreateUpdateAndRecovery) {
    ScopedEnv kubernetes("KUBERNETES_SERVICE_HOST", "kubernetes.default.svc");
    ASSERT_TRUE(InitRegistryManager("local://?cluster_name=automatic_limit"));
    constexpr uint64_t kGiB = 1024 * kCacheMiB;
    registry_manager_->memory_limit_probe_ = []() -> std::optional<uint64_t> { return std::nullopt; };
    registry_manager_->system_memory_probe_ = []() -> uint64_t { return 124 * kGiB; };
    const auto check_budget = [&](uint64_t expected) {
        const auto group = registry_manager_->GetInstanceGroupConfig("g");
        ASSERT_TRUE(group && group->cache_budget());
        EXPECT_EQ(expected, group->cache_budget()->CapacityBytes());
    };
    CreateInstanceGroup("g", "local://?num_shard_bits=3");
    check_budget(64 * kGiB);
    UpdateSizing("g", "capacity=49152");
    check_budget(48 * kGiB);
    UpdateSizing("g", "capacity=auto");
    check_budget(64 * kGiB);
    ASSERT_EQ(EC_OK, registry_manager_->DoCleanup());
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    check_budget(64 * kGiB);

    registry_manager_->memory_limit_probe_ = []() -> std::optional<uint64_t> { return 124 * kGiB; };
    ASSERT_EQ(EC_OK, registry_manager_->DoCleanup());
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    check_budget(93 * kGiB);
}

TEST_F(RegistryManagerLocalBackendTest, PendingLegacyDefaultUsesFixedBudgetWithoutRewritingGroup) {
    constexpr uint64_t kGiB = 1024 * kCacheMiB;
    ScopedEnv kubernetes("KUBERNETES_SERVICE_HOST", "kubernetes.default.svc");
    ScopedEnv no_group("KVCM_INSTANCE_GROUP", nullptr);
    ASSERT_TRUE(InitRegistryManager("local://?cluster_name=legacy_default"));
    auto &registry = *registry_manager_;
    registry.memory_limit_probe_ = []() -> std::optional<uint64_t> { return std::nullopt; };
    registry.system_memory_probe_ = []() -> uint64_t { return 124 * kGiB; };
    StartupConfig legacy;
    ASSERT_TRUE(legacy.Load(""));
    legacy.instance_group().cache_config()->meta_indexer_config()->GetMetaStorageBackendConfig()->SetStorageUri("");
    const auto original_seed = legacy.instance_group().ToJsonString();
    ASSERT_EQ(EC_OK, registry.storage_->SaveStartup({RegistryStorageBackend::Startup::Pending, legacy.ToJsonString()}));
    ASSERT_EQ(EC_OK, registry.DoRecover());
    auto business = legacy.instance_group();
    business.set_name("app");
    const auto backend = business.cache_config()->meta_indexer_config()->GetMetaStorageBackendConfig();
    backend->SetStorageType("cached");
    backend->SetStorageUri("redis://localhost?capacity=49152");
    ASSERT_EQ(EC_OK, registry.CreateInstanceGroup(request_context_.get(), business));
    std::map<std::string, std::string> original;
    ASSERT_EQ(EC_OK, registry.storage_->Load("instance_group", original));
    ASSERT_EQ(2u, original.size());
    EXPECT_EQ(original_seed, original.at("default"));

    for (int i = 0; i < 2; ++i) {
        ASSERT_EQ(EC_OK, registry.DoCleanup());
        ASSERT_EQ(EC_OK, registry.DoRecover());
        const auto seed = registry.GetInstanceGroupConfig("default");
        const auto app = registry.GetInstanceGroupConfig("app");
        ASSERT_TRUE(seed && seed->cache_budget() && app && app->cache_budget());
        const auto policy = registry.GetGroupCacheSizing(*seed);
        ASSERT_TRUE(policy);
        EXPECT_FALSE(policy->capacity_auto);
        EXPECT_EQ(64u, policy->capacity_mib);
        EXPECT_EQ(64 * kCacheMiB, seed->cache_budget()->CapacityBytes());
        EXPECT_EQ(48 * kGiB, app->cache_budget()->CapacityBytes());
        std::map<std::string, std::string> restored;
        ASSERT_EQ(EC_OK, registry.storage_->Load("instance_group", restored));
        EXPECT_EQ(original, restored);
    }

    registry.memory_limit_probe_ = []() -> std::optional<uint64_t> { return 124 * kGiB; };
    ASSERT_EQ(EC_OK, registry.DoCleanup());
    ASSERT_EQ(EC_OK, registry.DoRecover());
    ASSERT_EQ(EC_OK, TryRegister("default", "a"));
    EXPECT_EQ(64 * kCacheMiB, registry.GetInstanceGroupConfig("default")->cache_budget()->CapacityBytes());
}

TEST_F(RegistryManagerLocalBackendTest, LegacyDefaultKeepsOneFixedBudgetAcrossRegistrationAndRemoval) {
    const auto uri = "local://" + GetPrivateTestRuntimeDataPath() + "/legacy.json";
    ASSERT_TRUE(InitRegistryManager(uri));
    auto &registry = *registry_manager_;
    registry.memory_limit_probe_ = []() -> std::optional<uint64_t> { return 1000 * kCacheMiB; };
    auto backend = std::make_unique<FaultInjectRegistryLocalBackend>("a");
    ASSERT_EQ(EC_OK, backend->Init(StandardUri::FromUri(uri)));
    backend->fail_next_info_upsert = true;
    registry.storage_ = std::move(backend);
    StartupConfig legacy;
    ASSERT_TRUE(legacy.Load(""));
    legacy.instance_group().cache_config()->meta_indexer_config()->GetMetaStorageBackendConfig()->SetStorageUri("");
    const auto seed = legacy.instance_group().ToJsonString();
    ASSERT_EQ(EC_OK, registry.storage_->UpsertField("instance_group", "default", seed));
    ASSERT_EQ(EC_OK, registry.DoRecover());
    const auto idle = registry.GetInstanceGroupConfig("default");
    ASSERT_TRUE(idle && idle->cache_budget());
    EXPECT_EQ(64 * kCacheMiB, idle->cache_budget()->CapacityBytes());
    ASSERT_EQ(EC_OK, TryCreateGroup("app", "local://?capacity=736"));
    EXPECT_EQ(EC_ERROR, TryRegister("default", "a"));
    EXPECT_EQ(idle->cache_budget(), registry.GetInstanceGroupConfig("default")->cache_budget());

    ASSERT_EQ(EC_OK, TryRegister("default", "a"));
    ASSERT_EQ(EC_OK, TryRegister("default", "b"));
    ASSERT_EQ(EC_OK, registry.DoCleanup());
    ASSERT_EQ(EC_OK, registry.DoRecover());
    const auto active = registry.GetInstanceGroupConfig("default");
    ASSERT_TRUE(active && active->cache_budget());
    EXPECT_EQ(64 * kCacheMiB, active->cache_budget()->CapacityBytes());
    EXPECT_EQ(EC_BADARGS, TryCreateGroup("extra", "local://?capacity=1"));

    ASSERT_EQ(EC_OK, registry.BeginRemoveInstance(request_context_.get(), "a"));
    ASSERT_EQ(EC_OK, registry.BeginRemoveInstance(request_context_.get(), "b"));
    ASSERT_EQ(EC_OK, registry.DoCleanup());
    ASSERT_EQ(EC_OK, registry.DoRecover());
    EXPECT_EQ(EC_BADARGS, TryCreateGroup("extra", "local://?capacity=1"));
}

TEST_F(RegistryManagerLocalBackendTest, CustomDefaultWithEmptyUriStillUsesAutomaticCapacity) {
    ASSERT_TRUE(InitRegistryManager("local://?cluster_name=custom_auto"));
    registry_manager_->memory_limit_probe_ = []() -> std::optional<uint64_t> { return 1000 * kCacheMiB; };
    CreateInstanceGroup("default", "");
    ASSERT_EQ(EC_OK, registry_manager_->DoCleanup());
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    const auto group = registry_manager_->GetInstanceGroupConfig("default");
    ASSERT_TRUE(group && group->cache_budget());
    EXPECT_EQ(750 * kCacheMiB, group->cache_budget()->CapacityBytes());
}

TEST_F(RegistryManagerLocalBackendTest, EmptyCustomDefaultRetainsBudgetOnRecovery) {
    ASSERT_TRUE(InitRegistryManager("local://?cluster_name=custom_default"));
    registry_manager_->memory_limit_probe_ = []() -> std::optional<uint64_t> { return 1000 * kCacheMiB; };
    CreateInstanceGroup("default", "local://?capacity=800");
    ASSERT_EQ(EC_OK, registry_manager_->DoCleanup());
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    EXPECT_EQ(EC_BADARGS, TryCreateGroup("extra", "local://?capacity=1"));
}

TEST_F(RegistryManagerLocalBackendTest, FixedCapacitiesRespectGroupBudgetOnCreationAndRecovery) {
    ASSERT_TRUE(InitRegistryManager("local://?cluster_name=fixed_budget"));
    registry_manager_->memory_limit_probe_ = []() -> std::optional<uint64_t> { return 1000 * kCacheMiB; };
    CreateInstanceGroup("one", "local://?capacity=400");
    EXPECT_EQ(EC_BADARGS, TryCreateGroup("two", "local://?capacity=401"));
    std::map<std::string, std::string> fields;
    ASSERT_EQ(EC_OK, registry_manager_->storage_->Load("instance_group", fields));
    EXPECT_EQ(0u, fields.count("two"));
    ASSERT_EQ(EC_OK, TryRegister("one", "a"));
    CreateInstanceGroup("two", "local://?capacity=400");
    ASSERT_EQ(EC_OK, TryRegister("two", "b"));
    ASSERT_EQ(EC_OK, registry_manager_->DoCleanup());
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());

    // Shrinking the budget must not silently shrink either fixed reservation.
    ASSERT_EQ(EC_OK, registry_manager_->DoCleanup());
    registry_manager_->memory_limit_probe_ = []() -> std::optional<uint64_t> { return 999 * kCacheMiB; };
    ASSERT_EQ(EC_CONFIG_ERROR, registry_manager_->DoRecover());
    EXPECT_FALSE(registry_manager_->IsRecoverComplete());
    EXPECT_FALSE(registry_manager_->GetInstanceInfo(request_context_.get(), "a"));
    EXPECT_FALSE(registry_manager_->GetInstanceInfo(request_context_.get(), "b"));
    EXPECT_TRUE(registry_manager_->ListInstanceGroup(request_context_.get()).second.empty());

    registry_manager_->memory_limit_probe_ = []() -> std::optional<uint64_t> { return 1000 * kCacheMiB; };
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    EXPECT_TRUE(registry_manager_->GetInstanceInfo(request_context_.get(), "a"));
    EXPECT_TRUE(registry_manager_->GetInstanceInfo(request_context_.get(), "b"));
    for (const auto *name : {"one", "two"}) {
        const auto restored = registry_manager_->GetInstanceGroupConfig(name);
        ASSERT_TRUE(restored && restored->cache_budget());
        EXPECT_EQ(400 * kCacheMiB, restored->cache_budget()->CapacityBytes());
    }
}

TEST_F(RegistryManagerLocalBackendTest, MixedReservationsRecoverInEitherOrderWithoutClamping) {
    constexpr uint64_t kGiB = 1024 * kCacheMiB;
    for (bool fixed_first : {true, false}) {
        SCOPED_TRACE(fixed_first);
        const auto uri = "local://" + GetPrivateTestRuntimeDataPath() + (fixed_first ? "_fixed_first" : "_auto_first");
        const auto init = [&]() {
            ASSERT_TRUE(InitRegistryManager(uri));
            registry_manager_->SetMaxTotalIndexCapacityRatio(1.0);
            registry_manager_->memory_limit_probe_ = []() -> std::optional<uint64_t> { return 20 * kGiB; };
            registry_manager_->system_memory_probe_ = []() -> uint64_t { return 20 * kGiB; };
        };
        ASSERT_NO_FATAL_FAILURE(init());
        // Group names determine recovery order independently of instance IDs.
        const std::string fixed = fixed_first ? "a" : "b";
        const std::string automatic = fixed_first ? "b" : "a";
        CreateInstanceGroup(fixed, "local://?capacity=18432");
        CreateInstanceGroup(automatic, "local://?capacity=auto&group_index_capacity_ratio=0.1");
        ASSERT_EQ(EC_OK, TryRegister(fixed, "fixed"));
        ASSERT_EQ(EC_OK, TryRegister(automatic, "automatic"));

        ASSERT_NO_FATAL_FAILURE(init());
        ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
        const auto instance = registry_manager_->GetInstanceInfo(request_context_.get(), "fixed");
        ASSERT_TRUE(instance);
        const auto &budget = instance->cache_budget();
        ASSERT_TRUE(budget);
        EXPECT_EQ(18 * kGiB, budget->sizing().EffectiveCapacityBytes());
        EXPECT_TRUE(budget->sizing().num_shard_bits_auto);
        EXPECT_EQ(13, budget->sizing().shard_bits);
        EXPECT_EQ(EC_OK, TryRegister(automatic, "c"));
        EXPECT_EQ(EC_BADARGS, TryCreateGroup("extra", "local://?capacity=1"));
    }
}

TEST_F(RegistryManagerLocalBackendTest, ConcurrentGroupsReserveOnceAndMembersShareTheReservation) {
    ASSERT_TRUE(InitRegistryManager("local://?cluster_name=concurrent"));
    registry_manager_->memory_limit_probe_ = []() -> std::optional<uint64_t> { return 1000 * kCacheMiB; };
    std::vector<std::future<ErrorCode>> attempts;
    for (int i = 0; i < 4; ++i) {
        attempts.push_back(std::async(std::launch::async, [this, i] {
            return TryCreateGroup(std::to_string(i), "local://?group_index_capacity_ratio=0.4");
        }));
    }
    size_t accepted = 0;
    for (auto &attempt : attempts) {
        const auto ec = attempt.get();
        EXPECT_TRUE(ec == EC_OK || ec == EC_BADARGS);
        accepted += ec == EC_OK;
    }
    EXPECT_EQ(2u, accepted);
    std::map<std::string, std::string> groups;
    ASSERT_EQ(EC_OK, registry_manager_->storage_->Load("instance_group", groups));
    ASSERT_EQ(2u, groups.size());

    attempts.clear();
    for (int i = 0; i < 4; ++i) {
        attempts.push_back(std::async(
            std::launch::async, [this, &groups, i] { return TryRegister(groups.begin()->first, std::to_string(i)); }));
    }
    for (auto &attempt : attempts) {
        EXPECT_EQ(EC_OK, attempt.get());
    }
    const auto [ec, instances] = registry_manager_->ListInstanceInfo(request_context_.get(), groups.begin()->first);
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(4u, instances.size());
    for (const auto &instance : instances) {
        const auto &budget = instance->cache_budget();
        ASSERT_TRUE(budget);
        EXPECT_EQ(400u, budget->sizing().capacity_mib);
    }
}

TEST_F(RegistryManagerLocalBackendTest, FailedResizeIsNotPersistedByNextRegistration) {
    const auto path = GetPrivateTestRuntimeDataPath() + "registry";
    const auto uri = "local://" + path;
    ASSERT_TRUE(InitRegistryManager(uri));
    CreateInstanceGroup("g", "local://?capacity=64");
    RegisterInstance("g", "a");

    // Make the destination unwritable even when the test runs as root.
    std::filesystem::rename(path, path + ".saved");
    ASSERT_TRUE(std::filesystem::create_directory(path));
    EXPECT_EQ(EC_IO_ERROR, TryUpdateSizing("g", "capacity=32"));
    ASSERT_TRUE(std::filesystem::remove(path));
    std::filesystem::rename(path + ".saved", path);

    RegisterInstance("g", "b");
    ASSERT_TRUE(InitRegistryManager(uri));
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    const auto group = registry_manager_->GetInstanceGroupConfig("g");
    ASSERT_TRUE(group);
    EXPECT_EQ(0, group->version());
    ASSERT_TRUE(group->cache_budget());
    EXPECT_EQ(64 * kCacheMiB, group->cache_budget()->CapacityBytes());
    EXPECT_NE(nullptr, registry_manager_->GetInstanceInfo(request_context_.get(), "b"));
}

TEST_F(RegistryManagerLocalBackendTest, FailedLocalWritesLeaveCommittedFieldsUnchanged) {
    const auto path = GetPrivateTestRuntimeDataPath() + "registry";
    const auto uri = StandardUri::FromUri("local://" + path);
    RegistryLocalBackend backend;
    ASSERT_EQ(EC_OK, backend.Init(uri));
    const std::map<std::string, std::string> original{{"a", "one"}, {"b", "two"}};
    ASSERT_EQ(EC_OK, backend.Save("group", original));
    ASSERT_EQ(EC_OK, backend.Save("single", {{"last", "value"}}));
    std::filesystem::rename(path, path + ".saved");
    ASSERT_TRUE(std::filesystem::create_directory(path));

    EXPECT_EQ(EC_IO_ERROR, backend.Save("new", {{"a", "new"}}));
    EXPECT_EQ(EC_IO_ERROR, backend.UpsertField("group", "a", "changed"));
    EXPECT_EQ(EC_IO_ERROR, backend.DeleteField("group", "b"));
    EXPECT_EQ(EC_IO_ERROR, backend.DeleteField("single", "last"));
    EXPECT_EQ(EC_IO_ERROR, backend.Delete("group"));
    auto check = [&](RegistryLocalBackend &reader) {
        std::map<std::string, std::string> fields;
        EXPECT_EQ(EC_NOENT, reader.Load("new", fields));
        EXPECT_EQ(EC_OK, reader.Load("group", fields));
        EXPECT_EQ(original, fields);
        ASSERT_EQ(EC_OK, reader.Load("single", fields));
        EXPECT_EQ("value", fields.at("last"));
    };
    check(backend);
    ASSERT_TRUE(std::filesystem::remove(path));
    std::filesystem::rename(path + ".saved", path);
    ASSERT_EQ(EC_OK, backend.UpsertField("other", "field", "value"));
    RegistryLocalBackend recovered;
    ASSERT_EQ(EC_OK, recovered.Init(uri));
    check(recovered);
}

TEST_F(RegistryManagerLocalBackendTest, GroupResizeReallocatesBudgetAfterSuccessfulPersistenceOnly) {
    const auto uri = "local://" + GetPrivateTestRuntimeDataPath() + "_group_resize";
    ASSERT_TRUE(InitRegistryManager(uri));
    registry_manager_->memory_limit_probe_ = []() -> std::optional<uint64_t> { return 1000 * kCacheMiB; };
    CreateInstanceGroup("g", "local://?group_index_capacity_ratio=0.7");
    EXPECT_EQ(EC_BADARGS, TryCreateGroup("other", "local://?group_index_capacity_ratio=0.2"));
    ASSERT_EQ(EC_OK, TryRegister("g", "a"));
    ASSERT_EQ(EC_OK, TryRegister("g", "b"));
    const auto previous = registry_manager_->GetInstanceGroupConfig("g");
    ASSERT_TRUE(previous->cache_budget());
    auto cache = NewLRUCache(700 * kCacheMiB, 1, true, true);
    ASSERT_TRUE(cache);
    previous->cache_budget()->Bind(cache);
    auto backend = std::make_unique<FaultInjectRegistryLocalBackend>("a");
    ASSERT_EQ(EC_OK, backend->Init(StandardUri::FromUri(uri)));
    backend->fail_next_group_upsert = true;
    registry_manager_->storage_ = std::move(backend);
    EXPECT_EQ(EC_ERROR, TryUpdateSizing("g", "capacity=600"));
    EXPECT_EQ(previous, registry_manager_->GetInstanceGroupConfig("g"));
    EXPECT_EQ(700 * kCacheMiB, previous->cache_budget()->CapacityBytes());
    EXPECT_EQ(700 * kCacheMiB, cache->GetCapacity());
    EXPECT_EQ(EC_BADARGS, TryCreateGroup("other", "local://?group_index_capacity_ratio=0.2"));

    UpdateSizing("g", "capacity=600");
    EXPECT_EQ(previous->cache_budget(), registry_manager_->GetInstanceGroupConfig("g")->cache_budget());
    EXPECT_EQ(600 * kCacheMiB, previous->cache_budget()->CapacityBytes());
    EXPECT_EQ(600 * kCacheMiB, cache->GetCapacity());
    cache.reset();
    ASSERT_EQ(EC_OK, TryCreateGroup("other", "local://?group_index_capacity_ratio=0.2"));
    EXPECT_EQ(EC_BADARGS, TryUpdateSizing("g", "capacity=601"));
    ASSERT_EQ(EC_OK, TryRegister("g", "c"));
    const auto current = registry_manager_->GetInstanceInfo(request_context_.get(), "c");
    const auto &budget = current->cache_budget();
    ASSERT_TRUE(budget);
    EXPECT_EQ(600u, budget->sizing().capacity_mib);
    EXPECT_FALSE(budget->sizing().capacity_auto);
    ASSERT_EQ(EC_OK, registry_manager_->DoCleanup());
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    EXPECT_EQ(600 * kCacheMiB, registry_manager_->GetInstanceGroupConfig("g")->cache_budget()->CapacityBytes());
    EXPECT_EQ(EC_BADARGS, TryCreateGroup("extra", "local://?capacity=1"));
}

TEST_F(RegistryManagerLocalBackendTest, ReplicaResizesUseTheCompleteCatalogBudget) {
    ASSERT_TRUE(InitRegistryManager("local://" + GetPrivateTestRuntimeDataPath() + "_replica_resize"));
    registry_manager_->memory_limit_probe_ = []() -> std::optional<uint64_t> { return 1000 * kCacheMiB; };
    registry_manager_->SetMaxTotalIndexCapacityRatio(0.8);
    CreateInstanceGroup("a", "local://?capacity=300");
    CreateInstanceGroup("b", "local://?capacity=300");
    CreateInstanceGroup("c", "local://?capacity=100");
    const auto a = registry_manager_->GetInstanceGroupConfig("a");
    const auto b = registry_manager_->GetInstanceGroupConfig("b");
    const auto c = registry_manager_->GetInstanceGroupConfig("c");
    ASSERT_TRUE(a && a->cache_budget() && b && b->cache_budget() && c);
    auto resize = [&](const std::string &name, int capacity) {
        const auto current = registry_manager_->GetInstanceGroupConfig(name);
        auto next = std::make_shared<InstanceGroup>();
        EXPECT_TRUE(next->FromJsonString(current->ToJsonString()));
        next->set_version(current->version() + 1);
        next->cache_config()->meta_indexer_config()->GetMetaStorageBackendConfig()->SetStorageUri(
            "local://?capacity=" + std::to_string(capacity));
        return next;
    };

    // The primary shrank b before growing a. The standby observes both changes in the opposite order.
    RegistryManager::GroupCatalog groups{{"a", resize("a", 600)}, {"b", resize("b", 100)}, {"c", c}};
    ASSERT_EQ(EC_OK, registry_manager_->RefreshReplicaGroupCapacities(groups));
    const auto updated_a = registry_manager_->GetInstanceGroupConfig("a");
    const auto updated_b = registry_manager_->GetInstanceGroupConfig("b");
    EXPECT_EQ(a->cache_budget(), updated_a->cache_budget());
    EXPECT_EQ(b->cache_budget(), updated_b->cache_budget());
    EXPECT_EQ(600 * kCacheMiB, a->cache_budget()->CapacityBytes());
    EXPECT_EQ(100 * kCacheMiB, b->cache_budget()->CapacityBytes());
    EXPECT_EQ(c, registry_manager_->GetInstanceGroupConfig("c"));
    EXPECT_EQ(EC_OK, registry_manager_->RefreshReplicaGroupCapacities(groups));

    // The unchanged group still counts. A rejected expansion must not publish the earlier shrink.
    groups["a"] = resize("a", 100);
    groups["b"] = resize("b", 601);
    EXPECT_EQ(EC_BADARGS, registry_manager_->RefreshReplicaGroupCapacities(groups));
    EXPECT_EQ(updated_a, registry_manager_->GetInstanceGroupConfig("a"));
    EXPECT_EQ(updated_b, registry_manager_->GetInstanceGroupConfig("b"));
    EXPECT_EQ(600 * kCacheMiB, a->cache_budget()->CapacityBytes());
    EXPECT_EQ(100 * kCacheMiB, b->cache_budget()->CapacityBytes());
}

TEST_F(RegistryManagerLocalBackendTest, RecoveryWaitsForGroupBeforeReservingCapacity) {
    const auto uri = "local://" + GetPrivateTestRuntimeDataPath() + "_missing_group";
    ASSERT_TRUE(InitRegistryManager(uri));
    registry_manager_->memory_limit_probe_ = []() -> std::optional<uint64_t> { return 1000 * kCacheMiB; };
    CreateInstanceGroup("g");
    UpdateSizing("g", "capacity=auto");
    RegisterInstance("g", "a");
    const auto json = registry_manager_->GetInstanceGroupConfig("g")->ToJsonString();
    ASSERT_EQ(EC_OK, registry_manager_->storage_->DeleteField("instance_group", "g"));
    ASSERT_TRUE(InitRegistryManager(uri));
    registry_manager_->memory_limit_probe_ = []() -> std::optional<uint64_t> { return 1000 * kCacheMiB; };
    EXPECT_EQ(EC_CONFIG_ERROR, registry_manager_->DoRecover());
    EXPECT_FALSE(registry_manager_->IsRecoverComplete());
    EXPECT_EQ(nullptr, registry_manager_->GetInstanceInfo(request_context_.get(), "a"));
    ASSERT_EQ(EC_OK, registry_manager_->storage_->UpsertField("instance_group", "g", json));
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    ASSERT_NE(nullptr, registry_manager_->GetInstanceInfo(request_context_.get(), "a"));
    EXPECT_EQ(EC_OK, TryRegister("g", "b"));
}

TEST_F(RegistryManagerLocalBackendTest, FailedInstanceListBlocksNewIdsOnlyUntilNextSuccessfulLoad) {
    const auto uri = "local://" + GetPrivateTestRuntimeDataPath() + "_failed_list";
    ASSERT_TRUE(InitRegistryManager(uri));
    CreateInstanceGroup("original");
    CreateInstanceGroup("other");
    ASSERT_EQ(EC_OK, TryRegister("original", "a"));
    ASSERT_TRUE(InitRegistryManager(uri));
    auto backend = std::make_unique<FaultInjectRegistryLocalBackend>("a");
    ASSERT_EQ(EC_OK, backend->Init(StandardUri::FromUri(uri)));
    backend->fail_next_instance_load = true;
    registry_manager_->storage_ = std::move(backend);
    ASSERT_EQ(EC_ERROR, registry_manager_->DoRecover());
    EXPECT_FALSE(registry_manager_->IsRecoverComplete());
    EXPECT_TRUE(registry_manager_->ListInstanceGroup(request_context_.get()).second.empty());
    EXPECT_NE(EC_OK, TryRegister("other", "a"));
    EXPECT_NE(EC_OK, TryRegister("other", "b"));
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    auto instance = registry_manager_->GetInstanceInfo(request_context_.get(), "a");
    ASSERT_TRUE(instance);
    EXPECT_EQ("original", instance->instance_group_name());
    EXPECT_EQ(EC_OK, TryRegister("other", "b"));
}

TEST_F(RegistryManagerLocalBackendTest, FailedBudgetRecoveryPreservesServingAndDeletingRecords) {
    const auto limit = []() -> std::optional<uint64_t> { return 1000 * kCacheMiB; };
    for (bool deleting : {false, true}) {
        SCOPED_TRACE(deleting);
        const auto uri = "local://" + GetPrivateTestRuntimeDataPath() + (deleting ? "_deleting_id" : "_serving_id");
        ASSERT_TRUE(InitRegistryManager(uri));
        registry_manager_->memory_limit_probe_ = limit;
        CreateInstanceGroup("original");
        UpdateSizing("original", "capacity=auto");
        CreateInstanceGroup("other", "local://?capacity=50");
        ASSERT_EQ(EC_OK, TryRegister("original", "a"));
        if (deleting) {
            ASSERT_EQ(EC_OK, registry_manager_->BeginRemoveInstance(request_context_.get(), "a"));
        }
        std::map<std::string, std::string> original;
        ASSERT_EQ(EC_OK, registry_manager_->storage_->Load("a", original));

        ASSERT_TRUE(InitRegistryManager(uri));
        registry_manager_->memory_limit_probe_ = limit;
        registry_manager_->SetMaxTotalIndexCapacityRatio(0.70);
        ASSERT_EQ(EC_CONFIG_ERROR, registry_manager_->DoRecover());
        EXPECT_FALSE(registry_manager_->IsRecoverComplete());
        EXPECT_TRUE(registry_manager_->ListInstanceGroup(request_context_.get()).second.empty());
        EXPECT_FALSE(registry_manager_->GetRemovingInstanceInfo("a"));
        EXPECT_FALSE(registry_manager_->GetInstanceInfo(request_context_.get(), "a"));
        EXPECT_NE(EC_OK, TryRegister("other", "a"));
        EXPECT_NE(EC_OK, TryRegister("other", "b"));
        std::map<std::string, std::string> current;
        ASSERT_EQ(EC_OK, registry_manager_->storage_->Load("a", current));
        EXPECT_EQ(original, current);

        // Retry the complete snapshot with sufficient budget. No ID can change groups during recovery.
        registry_manager_->SetMaxTotalIndexCapacityRatio(0.80);
        ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
        EXPECT_TRUE(registry_manager_->IsRecoverComplete());
        EXPECT_NE(EC_OK, TryRegister("other", "a"));
        EXPECT_EQ(EC_OK, TryRegister("other", "b"));
        const auto serving = registry_manager_->GetInstanceInfo(request_context_.get(), "a");
        const auto removing = registry_manager_->GetRemovingInstanceInfo("a");
        EXPECT_EQ(nullptr, deleting ? serving : removing);
        const auto recovered = deleting ? removing : serving;
        ASSERT_TRUE(recovered);
        EXPECT_EQ(original.at("a"), recovered->ToJsonString());
    }
}

TEST_F(RegistryManagerLocalBackendTest, DeletionWaitsForOriginalGroupBeforeAllowingCapacityRepair) {
    for (const std::string uri : {"", "local://?num_shard_bits=2147483648"}) {
        SCOPED_TRACE(uri);
        ASSERT_TRUE(InitRegistryManager("local://?cluster_name=missing_cleanup_group"));
        registry_manager_->memory_limit_probe_ = []() -> std::optional<uint64_t> { return 1000 * kCacheMiB; };
        CreateInstanceGroup("g");
        RegisterInstance("g", "a");
        ASSERT_EQ(EC_OK, registry_manager_->BeginRemoveInstance(request_context_.get(), "a"));
        InstanceGroup group;
        ASSERT_TRUE(group.FromJsonString(registry_manager_->GetInstanceGroupConfig("g")->ToJsonString()));
        auto backend = group.cache_config()->meta_indexer_config()->GetMetaStorageBackendConfig();
        backend->SetStorageUri(uri);
        const auto original = group.ToJsonString();
        ASSERT_EQ(EC_OK, registry_manager_->storage_->DeleteField("instance_group", "g"));
        ASSERT_EQ(EC_OK, registry_manager_->DoCleanup());
        EXPECT_EQ(EC_CONFIG_ERROR, registry_manager_->DoRecover());
        EXPECT_FALSE(registry_manager_->IsRecoverComplete());
        EXPECT_FALSE(registry_manager_->GetRemovingInstanceInfo("a"));
        EXPECT_FALSE(registry_manager_->GetInstanceGroupConfig("g"));
        ASSERT_EQ(EC_OK, registry_manager_->storage_->UpsertField("instance_group", "g", original));
        ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
        ASSERT_TRUE(registry_manager_->IsRecoverComplete());

        ASSERT_TRUE(registry_manager_->GetRemovingInstanceInfo("a"));
        group.set_version(1);
        const auto prefix = uri.empty() ? "local://?" : uri + "&";
        backend->SetStorageUri(prefix + "capacity=oops");
        EXPECT_EQ(EC_BADARGS, registry_manager_->UpdateInstanceGroup(request_context_.get(), group, 0));
        backend->SetStorageUri(prefix + "capacity=1&capacity=10");
        EXPECT_EQ(EC_BADARGS, registry_manager_->UpdateInstanceGroup(request_context_.get(), group, 0));
        backend->SetStorageUri(prefix + "capacity=10");
        ASSERT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(request_context_.get(), group, 0));
        InstanceInfoConstPtr instance;
        std::shared_ptr<const InstanceGroup> restored;
        ASSERT_EQ(EC_OK,
                  registry_manager_->PrepareIndexCreation(request_context_.get(), "a", instance, restored, true));
        ASSERT_TRUE(instance);
        const auto budget = instance->cache_budget();
        ASSERT_TRUE(budget);
        EXPECT_EQ(10u, budget->sizing().capacity_mib);
        EXPECT_EQ(uri.empty(), budget->sizing().num_shard_bits_auto);
        EXPECT_EQ(uri.empty() ? 2 : META_LOCAL_BACKEND_DEFAULT_NUM_SHARD_BITS, budget->sizing().shard_bits);
    }
}

TEST_F(RegistryManagerLocalBackendTest, PendingCleanupAcceptsOnlyCapacityRepairBeforeBinding) {
    ASSERT_TRUE(InitRegistryManager("local://?cluster_name=cleanup_repair"));
    registry_manager_->memory_limit_probe_ = []() -> std::optional<uint64_t> { return 1000 * kCacheMiB; };
    CreateInstanceGroup("g");
    const auto update = [&](const std::string &uri, const std::string &type = "cached", bool change_group = false) {
        const auto current = registry_manager_->GetInstanceGroupConfig("g");
        InstanceGroup updated;
        if (!updated.FromJsonString(current->ToJsonString())) {
            return EC_CONFIG_ERROR;
        }
        updated.set_version(current->version() + 1);
        const auto backend = updated.cache_config()->meta_indexer_config()->GetMetaStorageBackendConfig();
        backend->SetStorageType(type);
        backend->SetStorageUri(uri);
        if (change_group) {
            updated.set_storage_candidates({"changed"});
        }
        return registry_manager_->UpdateInstanceGroup(request_context_.get(), updated, current->version());
    };
    ASSERT_EQ(EC_OK, update("redis://host:6379?db=1&capacity=auto&num_shard_bits=auto"));
    ASSERT_EQ(EC_OK, TryRegister("g", "a"));
    ASSERT_EQ(EC_OK, registry_manager_->BeginRemoveInstance(request_context_.get(), "a"));
    ASSERT_EQ(EC_OK, registry_manager_->DoCleanup());
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    ASSERT_TRUE(registry_manager_->GetRemovingInstanceInfo("a"));
    const std::string repair = "redis://host:6379?db=1&capacity=500&num_shard_bits=auto";
    EXPECT_EQ(EC_ERROR, update(repair, "local"));
    EXPECT_EQ(EC_ERROR, update(repair, "cached", true));
    EXPECT_EQ(EC_ERROR, update("redis://other:6379?db=1&capacity=500&num_shard_bits=auto"));
    EXPECT_EQ(EC_ERROR, update("redis://host:6379?db=2&capacity=500&num_shard_bits=auto"));
    EXPECT_EQ(EC_ERROR, update("redis://host:6379?db=1&capacity=500&num_shard_bits=5"));
    ASSERT_EQ(EC_OK, update(repair));
    InstanceInfoConstPtr instance;
    std::shared_ptr<const InstanceGroup> group;
    ASSERT_EQ(EC_OK, registry_manager_->PrepareIndexCreation(request_context_.get(), "a", instance, group, true));
    ASSERT_TRUE(instance);
    ASSERT_TRUE(instance->cache_budget());
    ASSERT_TRUE(group);
    const auto config = group->cache_config()->meta_indexer_config();
    ASSERT_TRUE(config);
    EXPECT_EQ(repair, config->GetMetaStorageBackendConfig()->GetStorageUri());
    EXPECT_EQ(EC_ERROR, update("redis://host:6379?db=1&capacity=400&num_shard_bits=auto"));
    const auto removing = registry_manager_->GetRemovingInstanceInfo("a");
    ASSERT_TRUE(removing);
    EXPECT_EQ(instance->cache_budget(), removing->cache_budget());
}

TEST_F(RegistryManagerLocalBackendTest, RecoveryPreservesLegacySizingWithoutRewritingGroup) {
    for (bool automatic : {false, true}) {
        SCOPED_TRACE(automatic);
        ASSERT_TRUE(InitRegistryManager("local://?cluster_name=legacy_sizing"));
        // The legacy 64 GiB fallback must fit the process budget.
        registry_manager_->memory_limit_probe_ = []() -> std::optional<uint64_t> { return 200 * 1024 * kCacheMiB; };
        registry_manager_->system_memory_probe_ = []() -> uint64_t { return 200 * 1024 * kCacheMiB; };
        CreateInstanceGroup("g");
        RegisterInstance("g", "a");
        // Emulate previously persisted URIs that new create/update requests cannot write.
        InstanceGroup legacy;
        ASSERT_TRUE(legacy.FromJsonString(registry_manager_->GetInstanceGroupConfig("g")->ToJsonString()));
        const auto backend = legacy.cache_config()->meta_indexer_config()->GetMetaStorageBackendConfig();
        backend->SetStorageUri(automatic ? "local://?capacity=24&capacity=auto&num_shard_bits=3&num_shard_bits=auto"
                                         : "local://?capacity=&num_shard_bits=");
        const auto json = legacy.ToJsonString();
        ASSERT_EQ(EC_OK, registry_manager_->storage_->UpsertField("instance_group", "g", json));
        ASSERT_EQ(EC_OK, registry_manager_->DoCleanup());
        ASSERT_EQ(EC_OK, registry_manager_->DoRecover());

        const auto instance = registry_manager_->GetInstanceInfo(request_context_.get(), "a");
        ASSERT_TRUE(instance);
        const auto &budget = instance->cache_budget();
        ASSERT_TRUE(budget);
        const auto &sizing = budget->sizing();
        EXPECT_EQ(automatic, sizing.capacity_auto);
        EXPECT_EQ(automatic, sizing.num_shard_bits_auto);
        EXPECT_EQ(automatic ? 150u * 1024 : META_LOCAL_BACKEND_DEFAULT_CAPACITY, sizing.capacity_mib);
        EXPECT_EQ(automatic ? 16 : META_LOCAL_BACKEND_DEFAULT_NUM_SHARD_BITS, sizing.shard_bits);
        std::map<std::string, std::string> fields;
        ASSERT_EQ(EC_OK, registry_manager_->storage_->Load("instance_group", fields));
        EXPECT_EQ(json, fields.at("g"));

        // An unrelated update retains the exact legacy URI, but changing the backend or URI is a new policy.
        legacy.set_user_data("updated");
        legacy.set_version(1);
        const auto raw = backend->GetStorageUri();
        ASSERT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(request_context_.get(), legacy, 0));
        const auto stored = registry_manager_->GetInstanceGroupConfig("g");
        ASSERT_TRUE(stored);
        EXPECT_EQ(raw, stored->cache_config()->meta_indexer_config()->GetMetaStorageBackendConfig()->GetStorageUri());
        InstanceGroup changed;
        ASSERT_TRUE(changed.FromJsonString(stored->ToJsonString()));
        changed.set_version(2);
        const auto new_backend = changed.cache_config()->meta_indexer_config()->GetMetaStorageBackendConfig();
        new_backend->SetStorageType("cached");
        EXPECT_EQ(EC_BADARGS, registry_manager_->UpdateInstanceGroup(request_context_.get(), changed, 1));
        new_backend->SetStorageType("local");
        new_backend->SetStorageUri(raw + "&sample_times=128");
        EXPECT_EQ(EC_BADARGS, registry_manager_->UpdateInstanceGroup(request_context_.get(), changed, 1));
        EXPECT_EQ(stored, registry_manager_->GetInstanceGroupConfig("g"));
    }
}

TEST_F(RegistryManagerLocalBackendTest, RestoreOldGroupRatioAndRenameItInPlace) {
    ASSERT_TRUE(InitRegistryManager("local://?cluster_name=ratio_rename"));
    registry_manager_->memory_limit_probe_ = []() -> std::optional<uint64_t> { return 1000 * kCacheMiB; };
    const std::string old_uri = "local://?index_capacity_ratio=0.05";
    EXPECT_EQ(EC_BADARGS, TryCreateGroup("old", old_uri));
    CreateInstanceGroup("g");
    RegisterInstance("g", "a");
    InstanceGroup legacy;
    ASSERT_TRUE(legacy.FromJsonString(registry_manager_->GetInstanceGroupConfig("g")->ToJsonString()));
    legacy.cache_config()->meta_indexer_config()->GetMetaStorageBackendConfig()->SetStorageUri(old_uri);
    ASSERT_EQ(EC_OK, registry_manager_->storage_->UpsertField("instance_group", "g", legacy.ToJsonString()));
    ASSERT_EQ(EC_OK, registry_manager_->DoCleanup());
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());

    const auto instance = registry_manager_->GetInstanceInfo(request_context_.get(), "a");
    ASSERT_TRUE(instance && instance->cache_budget());
    const auto budget = instance->cache_budget();
    EXPECT_EQ(50u, budget->sizing().capacity_mib);
    EXPECT_DOUBLE_EQ(0.05, budget->sizing().group_index_capacity_ratio);
    EXPECT_EQ(EC_BADARGS, TryUpdateSizing("g", "index_capacity_ratio=0.2"));
    EXPECT_EQ(50u, budget->sizing().capacity_mib);
    UpdateSizing("g", "group_index_capacity_ratio=0.2");
    EXPECT_EQ(200u, budget->sizing().capacity_mib);
}

TEST_F(RegistryManagerLocalBackendTest, RecoverUsesCurrentLimitAndDoesNotDoubleReserve) {
    const auto uri = "local://" + GetPrivateTestRuntimeDataPath() + "_sizing_registry";
    ASSERT_TRUE(InitRegistryManager(uri));
    registry_manager_->memory_limit_probe_ = []() -> std::optional<uint64_t> { return 1000 * kCacheMiB; };
    CreateInstanceGroup("g");
    UpdateSizing("g", "capacity=auto&group_index_capacity_ratio=0.4");
    RegisterInstance("g", "a");
    RegisterInstance("g", "b");
    const auto original = registry_manager_->GetInstanceInfo(request_context_.get(), "a");
    ASSERT_TRUE(original);
    const auto &initial = original->cache_budget();
    ASSERT_TRUE(initial);
    EXPECT_EQ(400u, initial->sizing().capacity_mib);
    std::map<std::string, std::string> fields;
    ASSERT_EQ(EC_OK, registry_manager_->storage_->Load("a", fields));
    const auto &json = fields.at("a");
    EXPECT_EQ(original->ToJsonString(), json);
    EXPECT_EQ(std::string::npos, json.find("cache_budget"));
    EXPECT_EQ(std::string::npos, json.find("group_index_capacity_ratio"));
    InstanceInfo reloaded(*original);
    ASSERT_TRUE(reloaded.cache_budget());
    ASSERT_TRUE(reloaded.FromJsonString(json));
    EXPECT_FALSE(reloaded.cache_budget());

    ASSERT_TRUE(InitRegistryManager(uri));
    registry_manager_->memory_limit_probe_ = []() -> std::optional<uint64_t> { return 500 * kCacheMiB; };
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    ASSERT_EQ(EC_EXIST, registry_manager_->DoRecover());
    const auto [ec, instances] = registry_manager_->ListInstanceInfo(request_context_.get(), "g");
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(2u, instances.size());
    for (const auto &instance : instances) {
        const auto &budget = instance->cache_budget();
        ASSERT_TRUE(budget);
        EXPECT_EQ(200u, budget->sizing().capacity_mib);
    }
    EXPECT_EQ(EC_OK, TryRegister("g", "c"));
    ASSERT_EQ(EC_OK, registry_manager_->BeginRemoveInstance(request_context_.get(), "b"));
    ASSERT_EQ(EC_OK, registry_manager_->DoCleanup());
    EXPECT_TRUE(registry_manager_->ListInstanceInfo(request_context_.get(), "g").second.empty());
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    const auto pending = registry_manager_->GetRemovingInstanceInfo("b");
    ASSERT_TRUE(pending);
    EXPECT_FALSE(pending->cache_budget());
    // Cleanup shares the recovered group budget even if another group has claimed the remainder.
    CreateInstanceGroup("other", "local://?capacity=200");
    InstanceInfoConstPtr cleanup;
    std::shared_ptr<const InstanceGroup> group;
    ASSERT_EQ(EC_OK, registry_manager_->PrepareIndexCreation(request_context_.get(), "b", cleanup, group, true));
    ASSERT_TRUE(cleanup->cache_budget());
    EXPECT_EQ(EC_OK, TryRegister("g", "d"));
    ASSERT_EQ(EC_OK, registry_manager_->CompleteRemoveInstance("b"));
    EXPECT_EQ(EC_BADARGS, TryCreateGroup("extra", "local://?capacity=1"));
}

TEST_F(RegistryManagerLocalBackendTest, ValidateCacheSizingBeforePersistence) {
    ASSERT_TRUE(InitRegistryManager("local://?cluster_name=sizing"));
    CreateInstanceGroup("group");
    RegisterInstance("group", "first");
    RegisterInstance("group", "second");
    const auto current = registry_manager_->GetInstanceGroupConfig("group");
    ASSERT_NE(nullptr, current);
    const auto original = current->ToJsonString();
    InstanceGroup updated;
    ASSERT_TRUE(updated.FromJsonString(original));
    updated.set_version(1);
    const auto backend = updated.cache_config()->meta_indexer_config()->GetMetaStorageBackendConfig();
    backend->SetStorageType("cached");
    registry_manager_->memory_limit_probe_ = []() -> std::optional<uint64_t> { return 1000 * kCacheMiB; };
    for (const auto *args : {"group_index_capacity_ratio=0",
                             "group_index_capacity_ratio=1.1",
                             "group_index_capacity_ratio=0.4&group_index_capacity_ratio=0.5",
                             "max_total_index_capacity_ratio=0.8",
                             "group_index_capacity_ratio=1e-1",
                             "group_index_capacity%5fratio=0.4",
                             "max%5Ftotal_index_capacity_ratio=0.8"}) {
        backend->SetStorageUri(std::string("redis://host:6379?capacity=auto&") + args);
        std::string error;
        EXPECT_EQ(EC_BADARGS, registry_manager_->UpdateInstanceGroup(request_context_.get(), updated, 0, &error));
        const auto *field = std::string(args).find("max") == 0 ? "max_total_index_capacity_ratio"
                                                               : "group_index_capacity_ratio";
        EXPECT_NE(std::string::npos, error.find(field)) << args;
    }
    EXPECT_EQ(original, registry_manager_->GetInstanceGroupConfig("group")->ToJsonString());
    for (const auto *args : {"capacity=24&capacity=auto", "num_shard_bits=3&num_shard_bits=auto"}) {
        SCOPED_TRACE(args);
        backend->SetStorageUri(std::string("redis://host:6379?") + args);
        EXPECT_EQ(EC_BADARGS, registry_manager_->UpdateInstanceGroup(request_context_.get(), updated, 0));
        auto created = updated;
        created.set_name("duplicate");
        created.set_version(0);
        EXPECT_EQ(EC_BADARGS, registry_manager_->CreateInstanceGroup(request_context_.get(), created));
    }
    backend->SetStorageUri("redis://host:6379?capacity=24&num_shard_bits=");
    EXPECT_EQ(EC_BADARGS, registry_manager_->UpdateInstanceGroup(request_context_.get(), updated, 0));
    std::map<std::string, std::string> fields;
    ASSERT_EQ(EC_OK, registry_manager_->storage_->Load("instance_group", fields));
    EXPECT_EQ(original, fields.at("group"));
    EXPECT_EQ(0u, fields.count("duplicate"));
    backend->SetStorageUri("redis://host:6379?capacity=24&num_shard_bits=auto");
    EXPECT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(request_context_.get(), updated, 0));
}

TEST_F(RegistryManagerLocalBackendTest, CannotDropLocalBudgetWhileGroupHasMembers) {
    ASSERT_TRUE(InitRegistryManager("local://?cluster_name=budget"));
    registry_manager_->memory_limit_probe_ = []() -> std::optional<uint64_t> { return 1000 * kCacheMiB; };
    CreateInstanceGroup("group", "local://?capacity=800");
    RegisterInstance("group", "first");
    const auto group = registry_manager_->GetInstanceGroupConfig("group");
    InstanceGroup remote;
    ASSERT_TRUE(remote.FromJsonString(group->ToJsonString()));
    remote.set_version(1);
    const auto backend = remote.cache_config()->meta_indexer_config()->GetMetaStorageBackendConfig();
    backend->SetStorageType("redis");
    backend->SetStorageUri("redis://host:6379");
    EXPECT_EQ(EC_BADARGS, registry_manager_->UpdateInstanceGroup(request_context_.get(), remote, 0));
    EXPECT_EQ(EC_BADARGS, registry_manager_->RemoveInstanceGroup(request_context_.get(), "group"));
    EXPECT_EQ(group, registry_manager_->GetInstanceGroupConfig("group"));
    const auto first = registry_manager_->GetInstanceInfo(request_context_.get(), "first");
    ASSERT_EQ(EC_OK, registry_manager_->BeginRemoveInstance(request_context_.get(), "first"));
    const auto deleting = registry_manager_->GetRemovingInstanceInfo("first");
    ASSERT_TRUE(deleting);
    ASSERT_TRUE(first);
    ASSERT_TRUE(first->cache_budget());
    EXPECT_EQ(first->cache_budget(), deleting->cache_budget());
    EXPECT_EQ(EC_ERROR, registry_manager_->UpdateInstanceGroup(request_context_.get(), remote, 0));
    ASSERT_EQ(EC_OK, registry_manager_->CompleteRemoveInstance("first"));
    EXPECT_EQ(EC_BADARGS, TryCreateGroup("other", "local://?capacity=1"));
    ASSERT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(request_context_.get(), remote, 0));
    EXPECT_FALSE(registry_manager_->GetInstanceGroupConfig("group")->cache_budget());
    RegisterInstance("group", "remote");
    InstanceGroup local;
    ASSERT_TRUE(local.FromJsonString(group->ToJsonString()));
    local.set_version(2);
    EXPECT_EQ(EC_BADARGS, registry_manager_->UpdateInstanceGroup(request_context_.get(), local, 1));
    EXPECT_EQ(EC_OK, TryCreateGroup("other", "local://?capacity=800"));
}

TEST_F(RegistryManagerLocalBackendTest, TestInstanceRegistration) {
    std::string local_path = GetPrivateTestRuntimeDataPath() + "_registry_local_backend_instance_test";
    std::string uri = "local://" + local_path + "?cluster_name=test";
    ASSERT_TRUE(InitRegistryManager(uri));

    // Setup prerequisite
    AddNfsStorage("storage1", 1);
    CreateInstanceGroup("group1");

    // Test RegisterInstance
    RegisterInstance("group1", "instance1");
    RegisterInstance("group1", "instance2");

    // Test GetInstanceInfo
    auto instance_info1 = registry_manager_->GetInstanceInfo(request_context_.get(), "instance1");
    ASSERT_TRUE(instance_info1);
    ASSERT_EQ("instance1", instance_info1->instance_id());
    ASSERT_EQ("group1", instance_info1->instance_group_name());

    auto instance_info2 = registry_manager_->GetInstanceInfo(request_context_.get(), "instance2");
    ASSERT_TRUE(instance_info2);
    ASSERT_EQ("instance2", instance_info2->instance_id());
    ASSERT_EQ("group1", instance_info2->instance_group_name());

    // Test ListInstanceInfo
    auto [ec_list, instance_infos] = registry_manager_->ListInstanceInfo(request_context_.get(), "group1");
    ASSERT_EQ(EC_OK, ec_list);
    ASSERT_EQ(2, instance_infos.size());

    // Test RemoveInstance
    auto ec_remove = registry_manager_->RemoveInstance(request_context_.get(), "group1", "instance2");
    ASSERT_EQ(EC_OK, ec_remove);

    auto instance_info_removed = registry_manager_->GetInstanceInfo(request_context_.get(), "instance2");
    ASSERT_FALSE(instance_info_removed);

    auto [ec_list_after_remove, instance_infos_after_remove] =
        registry_manager_->ListInstanceInfo(request_context_.get(), "group1");
    ASSERT_EQ(EC_OK, ec_list_after_remove);
    ASSERT_EQ(1, instance_infos_after_remove.size());
}

TEST_F(RegistryManagerLocalBackendTest, DuplicateInstanceCannotMoveToAnotherGroup) {
    std::string local_path = GetPrivateTestRuntimeDataPath() + "_registry_local_backend_group_mismatch";
    ASSERT_TRUE(InitRegistryManager("local://" + local_path + "?cluster_name=test"));
    AddNfsStorage("storage1", 1);
    CreateInstanceGroup("group1");
    CreateInstanceGroup("group2");
    RegisterInstance("group1", "shared_instance");

    LocationSpecInfo info;
    ModelDeployment model_deployment;
    EXPECT_EQ(EC_DUPLICATE_ENTITY,
              registry_manager_->RegisterInstance(
                  request_context_.get(), "group2", "shared_instance", 1024, {info}, model_deployment, {}, 0));
    const auto existing = registry_manager_->GetInstanceInfo(request_context_.get(), "shared_instance");
    ASSERT_NE(nullptr, existing);
    EXPECT_EQ("group1", existing->instance_group_name());
    EXPECT_NE(std::string::npos, request_context_->error_tracer()->ToJsonString().find("instance_group_name"));
}

TEST_F(RegistryManagerLocalBackendTest, TestAccountManagement) {
    std::string local_path = GetPrivateTestRuntimeDataPath() + "_registry_local_backend_account_test";
    std::string uri = "local://" + local_path + "?cluster_name=test";
    ASSERT_TRUE(InitRegistryManager(uri));

    // Test AddAccount
    auto ec_add1 = registry_manager_->AddAccount(request_context_.get(), "user1", "pwd1", AccountRole::ROLE_USER);
    ASSERT_EQ(EC_OK, ec_add1);

    auto ec_add2 = registry_manager_->AddAccount(request_context_.get(), "admin1", "pwd2", AccountRole::ROLE_ADMIN);
    ASSERT_EQ(EC_OK, ec_add2);

    // Test ListAccount
    auto [ec_list, accounts] = registry_manager_->ListAccount(request_context_.get());
    ASSERT_EQ(EC_OK, ec_list);
    ASSERT_EQ(2, accounts.size());

    // Verify account details
    bool found_user1 = false;
    bool found_admin1 = false;
    for (const auto &account : accounts) {
        if (account->user_name() == "user1") {
            ASSERT_EQ(AccountRole::ROLE_USER, account->role());
            found_user1 = true;
        } else if (account->user_name() == "admin1") {
            ASSERT_EQ(AccountRole::ROLE_ADMIN, account->role());
            found_admin1 = true;
        }
    }
    ASSERT_TRUE(found_user1);
    ASSERT_TRUE(found_admin1);

    // Test DeleteAccount
    auto ec_delete = registry_manager_->DeleteAccount(request_context_.get(), "user1");
    ASSERT_EQ(EC_OK, ec_delete);

    auto [ec_list_after_delete, accounts_after_delete] = registry_manager_->ListAccount(request_context_.get());
    ASSERT_EQ(EC_OK, ec_list_after_delete);
    ASSERT_EQ(1, accounts_after_delete.size());
    ASSERT_EQ("admin1", accounts_after_delete[0]->user_name());
}

TEST_F(RegistryManagerLocalBackendTest, TestRecover) {
    std::string local_path = GetPrivateTestRuntimeDataPath() + "_registry_local_backend_recover_test";
    std::string uri = "local://" + local_path + "?cluster_name=test";

    // Setup initial data
    {
        ASSERT_TRUE(InitRegistryManager(uri));
        AddNfsStorage("storage1", 1);
        AddNfsStorage("storage2", 2);
        ASSERT_EQ(EC_OK, registry_manager_->DisableStorage(request_context_.get(), "storage2"));
        CreateInstanceGroup("group1");
        CreateInstanceGroup("group2");
        RegisterInstance("group1", "instance1");
        RegisterInstance("group1", "instance2");
        ASSERT_EQ(EC_OK,
                  registry_manager_->AddAccount(request_context_.get(), "user1", "pwd1", AccountRole::ROLE_USER));
        ASSERT_EQ(EC_OK,
                  registry_manager_->AddAccount(request_context_.get(), "user2", "pwd2", AccountRole::ROLE_USER));
    }

    // Test recover
    {
        ASSERT_TRUE(InitRegistryManager(uri));
        ASSERT_EQ(EC_OK, registry_manager_->DoRecover());

        // Verify storage recovery
        ASSERT_TRUE(WaitForStorageOpens(*registry_manager_->data_storage_manager(), {"storage1", "storage2"}));
        auto storage1 = registry_manager_->data_storage_manager()->GetDataStorageBackend("storage1");
        ASSERT_TRUE(storage1);
        ASSERT_TRUE(storage1->Available());
        ASSERT_EQ(DataStorageType::DATA_STORAGE_TYPE_NFS, storage1->GetStorageConfig().type());

        auto storage2 = registry_manager_->data_storage_manager()->GetDataStorageBackend("storage2");
        ASSERT_TRUE(storage2);
        ASSERT_FALSE(storage2->Available());
        ASSERT_EQ(DataStorageType::DATA_STORAGE_TYPE_NFS, storage2->GetStorageConfig().type());

        // Verify instance group recovery
        auto [ec_group1, instance_group1] = registry_manager_->GetInstanceGroup(request_context_.get(), "group1");
        ASSERT_EQ(EC_OK, ec_group1);
        ASSERT_TRUE(instance_group1);
        ASSERT_EQ("group1", instance_group1->name());

        auto [ec_group2, instance_group2] = registry_manager_->GetInstanceGroup(request_context_.get(), "group2");
        ASSERT_EQ(EC_OK, ec_group2);
        ASSERT_TRUE(instance_group2);
        ASSERT_EQ("group2", instance_group2->name());

        // Verify instance info recovery
        auto instance_info1 = registry_manager_->GetInstanceInfo(request_context_.get(), "instance1");
        ASSERT_TRUE(instance_info1);
        ASSERT_EQ("instance1", instance_info1->instance_id());
        ASSERT_EQ("group1", instance_info1->instance_group_name());

        auto instance_info2 = registry_manager_->GetInstanceInfo(request_context_.get(), "instance2");
        ASSERT_TRUE(instance_info2);
        ASSERT_EQ("instance2", instance_info2->instance_id());
        ASSERT_EQ("group1", instance_info2->instance_group_name());

        // Verify account recovery
        auto [ec_accounts, accounts] = registry_manager_->ListAccount(request_context_.get());
        ASSERT_EQ(EC_OK, ec_accounts);
        ASSERT_EQ(2, accounts.size());

        // Test DoCleanup then DoRecover scenario
        // 1. Cleanup memory state
        auto ec_cleanup = registry_manager_->DoCleanup();
        ASSERT_EQ(EC_OK, ec_cleanup);

        // 2. Verify memory state is empty after cleanup
        auto [ec_groups_after_cleanup, groups_after_cleanup] =
            registry_manager_->ListInstanceGroup(request_context_.get());
        ASSERT_EQ(EC_OK, ec_groups_after_cleanup);
        ASSERT_TRUE(groups_after_cleanup.empty()) << "instance_group_configs_ should be empty after cleanup";

        auto [ec_accounts_after_cleanup, accounts_after_cleanup] =
            registry_manager_->ListAccount(request_context_.get());
        ASSERT_EQ(EC_OK, ec_accounts_after_cleanup);
        ASSERT_TRUE(accounts_after_cleanup.empty()) << "accounts_ should be empty after cleanup";

        // 3. Recover again from persistent storage
        auto ec_recover_again = registry_manager_->DoRecover();
        ASSERT_EQ(EC_OK, ec_recover_again);

        // 4. Verify data can be recovered again
        auto [ec_groups_recover_again, groups_recover_again] =
            registry_manager_->ListInstanceGroup(request_context_.get());
        ASSERT_EQ(EC_OK, ec_groups_recover_again);
        ASSERT_EQ(2, groups_recover_again.size()) << "Should recover 2 instance groups again";

        auto [ec_accounts_recover_again, accounts_recover_again] =
            registry_manager_->ListAccount(request_context_.get());
        ASSERT_EQ(EC_OK, ec_accounts_recover_again);
        ASSERT_EQ(2, accounts_recover_again.size()) << "Should recover 2 accounts again";

        // Verify storage recovery again
        ASSERT_TRUE(WaitForStorageOpens(*registry_manager_->data_storage_manager(), {"storage1", "storage2"}));
        auto storage1_again = registry_manager_->data_storage_manager()->GetDataStorageBackend("storage1");
        ASSERT_TRUE(storage1_again);
        ASSERT_TRUE(storage1_again->Available());

        auto storage2_again = registry_manager_->data_storage_manager()->GetDataStorageBackend("storage2");
        ASSERT_TRUE(storage2_again);
        ASSERT_FALSE(storage2_again->Available());

        // Verify instance info recovery again
        auto instance_info1_again = registry_manager_->GetInstanceInfo(request_context_.get(), "instance1");
        ASSERT_TRUE(instance_info1_again);
        ASSERT_EQ("instance1", instance_info1_again->instance_id());

        auto instance_info2_again = registry_manager_->GetInstanceInfo(request_context_.get(), "instance2");
        ASSERT_TRUE(instance_info2_again);
        ASSERT_EQ("instance2", instance_info2_again->instance_id());
    }
}

TEST_F(RegistryManagerLocalBackendTest, TestConfigSnapshot) {
    std::string local_path = GetPrivateTestRuntimeDataPath() + "_registry_local_backend_snapshot_test";
    std::string uri = "local://" + local_path + "?cluster_name=test";
    ASSERT_TRUE(InitRegistryManager(uri));
    // TODO add test after snapshot is implemented
    auto [ec_gen, snapshot] = registry_manager_->GenConfigSnapshot(request_context_.get());
    ASSERT_EQ(EC_UNIMPLEMENTED, ec_gen);
    auto ec_load = registry_manager_->LoadConfigSnapshot(request_context_.get(), snapshot);
    ASSERT_EQ(EC_UNIMPLEMENTED, ec_load);

    // // Setup test data
    // AddNfsStorage("storage1", 1);
    // CreateInstanceGroup("group1");
    // RegisterInstance("group1", "instance1");
    // ASSERT_EQ(EC_OK, registry_manager_->AddAccount(request_context_.get(), "user1", "pwd1", AccountRole::ROLE_USER));

    // // Test GenConfigSnapshot
    // auto [ec_gen, snapshot] = registry_manager_->GenConfigSnapshot(request_context_.get());
    // ASSERT_EQ(EC_OK, ec_gen);
    // // Snapshot should not be empty
    // ASSERT_FALSE(snapshot.empty());

    // // Test LoadConfigSnapshot
    // auto ec_load = registry_manager_->LoadConfigSnapshot(request_context_.get(), snapshot);
    // ASSERT_EQ(EC_OK, ec_load);
}

TEST_F(RegistryManagerLocalBackendTest, TestDoCleanupCompleteness) {
    std::string local_path = GetPrivateTestRuntimeDataPath() + "_registry_local_backend_cleanup_test";
    std::string uri = "local://" + local_path + "?cluster_name=test";

    // 1. Initialize and populate various data
    ASSERT_TRUE(InitRegistryManager(uri));

    // Add storage
    AddNfsStorage("storage1", 1);
    AddNfsStorage("storage2", 2);
    ASSERT_EQ(EC_OK, registry_manager_->DisableStorage(request_context_.get(), "storage2"));

    // Create instance groups
    CreateInstanceGroup("group1");
    CreateInstanceGroup("group2");

    // Register instances
    RegisterInstance("group1", "instance1");
    RegisterInstance("group1", "instance2");
    RegisterInstance("group2", "instance3");

    // Add accounts
    ASSERT_EQ(EC_OK, registry_manager_->AddAccount(request_context_.get(), "user1", "pwd1", AccountRole::ROLE_USER));
    ASSERT_EQ(EC_OK, registry_manager_->AddAccount(request_context_.get(), "admin1", "pwd2", AccountRole::ROLE_ADMIN));

    // 2. Verify data has been successfully added
    auto [ec_storage, storage_configs] = registry_manager_->ListStorage(request_context_.get());
    ASSERT_EQ(EC_OK, ec_storage);
    ASSERT_EQ(2, storage_configs.size());

    auto [ec_groups, groups] = registry_manager_->ListInstanceGroup(request_context_.get());
    ASSERT_EQ(EC_OK, ec_groups);
    ASSERT_EQ(2, groups.size());

    auto [ec_instances, instances] = registry_manager_->ListInstanceInfo(request_context_.get(), "group1");
    ASSERT_EQ(EC_OK, ec_instances);
    ASSERT_EQ(2, instances.size());

    auto [ec_accounts, accounts] = registry_manager_->ListAccount(request_context_.get());
    ASSERT_EQ(EC_OK, ec_accounts);
    ASSERT_EQ(2, accounts.size());

    // 3. Perform cleanup
    auto ec_cleanup = registry_manager_->DoCleanup();
    ASSERT_EQ(EC_OK, ec_cleanup);

    // 4. Verify all containers are empty
    // Verify instance group list is empty
    auto [ec_groups_after, groups_after] = registry_manager_->ListInstanceGroup(request_context_.get());
    ASSERT_EQ(EC_OK, ec_groups_after);
    ASSERT_TRUE(groups_after.empty()) << "instance_group_configs_ should be empty after cleanup";

    // Verify instance list is empty
    auto [ec_instances_after, instances_after] = registry_manager_->ListInstanceInfo(request_context_.get(), "group1");
    ASSERT_EQ(EC_OK, ec_instances_after);
    ASSERT_TRUE(instances_after.empty()) << "instance_infos_ should be empty after cleanup";

    // Verify account list is empty
    auto [ec_accounts_after, accounts_after] = registry_manager_->ListAccount(request_context_.get());
    ASSERT_EQ(EC_OK, ec_accounts_after);
    ASSERT_TRUE(accounts_after.empty()) << "accounts_ should be empty after cleanup";

    // 5. Verify storage has been cleaned up (via ListStorage check)
    // Note: DoCleanup() calls UnRegisterStorage, but storage_map may not be directly accessible
    // Check if storage has been removed via ListStorage
    auto [ec_storage_after, storage_configs_after] = registry_manager_->ListStorage(request_context_.get());
    ASSERT_EQ(EC_OK, ec_storage_after);
    // Expect storage list to be empty as UnRegisterStorage should have cleaned up all storages
    ASSERT_TRUE(storage_configs_after.empty()) << "data_storage_manager_ should have no storages after cleanup";
}

TEST_F(RegistryManagerLocalBackendTest, LiveInstancesRequireTheirGroupButStorageCandidatesMayArriveLater) {
    ASSERT_TRUE(InitRegistryManager("local://?cluster_name=test"));
    auto *ctx = request_context_.get();
    CreateInstanceGroup("g");
    auto group = *registry_manager_->GetInstanceGroupConfig("g");
    group.set_version(1);
    group.set_storage_candidates({"store"});
    ASSERT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(ctx, group, 0));
    AddNfsStorage("store", 1);
    RegisterInstance("g", "live");
    EXPECT_EQ(EC_BADARGS, registry_manager_->RemoveInstanceGroup(ctx, "g"));
    ASSERT_EQ(EC_OK, registry_manager_->RemoveStorage(ctx, "store"));
    ASSERT_EQ(EC_OK, registry_manager_->DoCleanup());
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    EXPECT_TRUE(registry_manager_->GetInstanceInfo(ctx, "live"));
    ASSERT_EQ(EC_OK, registry_manager_->RemoveInstance(ctx, "g", "live"));
    ASSERT_EQ(EC_OK, registry_manager_->RemoveInstanceGroup(ctx, "g"));
    ASSERT_EQ(EC_OK, registry_manager_->DoCleanup());
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    EXPECT_FALSE(registry_manager_->GetInstanceGroupConfig("g"));
}

TEST_F(RegistryManagerLocalBackendTest, ConcurrentRegistrationAndGroupRemovalPreserveRequiredReferences) {
    ASSERT_TRUE(InitRegistryManager("local://?cluster_name=test"));
    CreateInstanceGroup("g");
    std::promise<void> start;
    auto registration = std::async(std::launch::async, [&] {
        RequestContext writer("register");
        start.get_future().wait();
        return registry_manager_->RegisterInstance(&writer, "g", "live", 1024, {LocationSpecInfo()}, {}, {}, 0);
    });
    start.set_value();
    auto *ctx = request_context_.get();
    const bool removed = registry_manager_->RemoveInstanceGroup(ctx, "g") == EC_OK;
    EXPECT_NE(removed, registration.get() == EC_OK);
    ASSERT_EQ(EC_OK, registry_manager_->DoCleanup());
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    EXPECT_EQ(!removed, bool(registry_manager_->GetInstanceGroupConfig("g")));
    EXPECT_EQ(!removed, bool(registry_manager_->GetInstanceInfo(ctx, "live")));
}

TEST_F(RegistryManagerLocalBackendTest, IncompleteRegistryRequiresFreshRecovery) {
    ASSERT_TRUE(InitRegistryManager("local://?cluster_name=test"));
    AddNfsStorage("s", 1);
    CreateInstanceGroup("g");
    RegisterInstance("g", "i");
    auto &store = registry_manager_->storage_;
    std::map<std::string, std::string> detail, groups;
    ASSERT_EQ(EC_OK, store->Load("i", detail));
    ASSERT_EQ(EC_OK, store->Load("instance_group", groups));
    ASSERT_EQ(EC_OK, registry_manager_->DoCleanup());
    auto reject = [&] {
        EXPECT_NE(EC_OK, registry_manager_->DoRecover());
        EXPECT_FALSE(registry_manager_->IsRecoverComplete());
        EXPECT_FALSE(registry_manager_->GetInstanceGroupConfig("g"));
        EXPECT_FALSE(registry_manager_->data_storage_manager()->GetStorageConfig("s"));
        EXPECT_FALSE(registry_manager_->GetInstanceInfo(request_context_.get(), "i"));
    };
    ASSERT_EQ(EC_OK, store->DeleteField("i", "i"));
    reject();
    ASSERT_EQ(EC_OK, store->UpsertField("i", "i", detail.at("i")));
    ASSERT_EQ(EC_OK, store->DeleteField("instance_group", "g"));
    reject();
    ASSERT_EQ(EC_OK, store->UpsertField("instance_group", "other", groups.at("g")));
    reject();
    ASSERT_EQ(EC_OK, store->DeleteField("instance_group", "other"));
    ASSERT_EQ(EC_OK, store->UpsertField("instance_group", "g", groups.at("g")));
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    EXPECT_TRUE(registry_manager_->IsRecoverComplete());
    EXPECT_TRUE(registry_manager_->GetInstanceInfo(request_context_.get(), "i"));
}

TEST_F(RegistryManagerLocalBackendTest, FailedRemovalIntentBlocksRegistrationUntilRetry) {
    const std::string path = GetPrivateTestRuntimeDataPath() + "_recover_pending_identity";
    const std::string uri = "local://" + path + "?cluster_name=test";
    ASSERT_TRUE(InitRegistryManager(uri));
    CreateInstanceGroup("group1");
    RegisterInstance("group1", "instance1");

    auto backend = std::make_unique<FaultInjectRegistryLocalBackend>("instance1");
    ASSERT_EQ(EC_OK, backend->Init(StandardUri::FromUri(uri)));
    backend->fail_next_info_upsert = true;
    registry_manager_->storage_ = std::move(backend);
    EXPECT_EQ(EC_ERROR, registry_manager_->BeginRemoveInstance(request_context_.get(), "instance1"));
    const auto pending = registry_manager_->GetRemovingInstanceInfo("instance1");
    ASSERT_NE(nullptr, pending);
    EXPECT_EQ(InstanceInfo::State::kDeleting, pending->state());
    // The durable record is still serving because persisting the intent failed.
    std::map<std::string, std::string> fields;
    ASSERT_EQ(EC_OK, registry_manager_->storage_->Load("instance1", fields));
    InstanceInfo durable;
    ASSERT_TRUE(durable.FromJsonString(fields.at("instance1")));
    ASSERT_EQ(InstanceInfo::State::kServing, durable.state());

    EXPECT_EQ(pending, registry_manager_->GetRemovingInstanceInfo("instance1"));
    EXPECT_EQ(nullptr, registry_manager_->GetInstanceInfo(request_context_.get(), "instance1"));
    EXPECT_EQ(EC_ERROR,
              registry_manager_->RegisterInstance(
                  request_context_.get(), "group1", "instance1", 1024, {LocationSpecInfo{}}, ModelDeployment{}, {}, 0));
    ASSERT_EQ(EC_OK, registry_manager_->BeginRemoveInstance(request_context_.get(), "instance1"));
    ASSERT_EQ(EC_OK, registry_manager_->CompleteRemoveInstance("instance1"));
    EXPECT_EQ(nullptr, registry_manager_->GetRemovingInstanceInfo("instance1"));
}

TEST_F(RegistryManagerLocalBackendTest, CleanupAndReregistrationCreateNewRegistrationIdentities) {
    const std::string path = GetPrivateTestRuntimeDataPath() + "_recover_new_registration_identity";
    ASSERT_TRUE(InitRegistryManager("local://" + path + "?cluster_name=test"));
    CreateInstanceGroup("group1");
    RegisterInstance("group1", "instance1");
    const auto original = registry_manager_->GetInstanceInfo(request_context_.get(), "instance1");
    ASSERT_NE(nullptr, original);
    ASSERT_EQ(EC_OK, registry_manager_->DoCleanup());
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    const auto reloaded = registry_manager_->GetInstanceInfo(request_context_.get(), "instance1");
    ASSERT_NE(nullptr, reloaded);
    EXPECT_NE(original, reloaded);
    EXPECT_EQ(reloaded, registry_manager_->GetInstanceInfo(request_context_.get(), "instance1"));

    ASSERT_EQ(EC_OK, registry_manager_->BeginRemoveInstance(request_context_.get(), "instance1"));
    ASSERT_EQ(EC_OK, registry_manager_->CompleteRemoveInstance("instance1"));
    RegisterInstance("group1", "instance1");
    const auto reregistered = registry_manager_->GetInstanceInfo(request_context_.get(), "instance1");
    ASSERT_NE(nullptr, reregistered);
    EXPECT_NE(reloaded, reregistered);
    EXPECT_EQ(reregistered, registry_manager_->GetInstanceInfo(request_context_.get(), "instance1"));
}

TEST_F(RegistryManagerLocalBackendTest, UnavailableStorageDoesNotBlockRecoveryOrChangeDesiredState) {
    ASSERT_TRUE(InitRegistryManager("local://?cluster_name=test"));
    auto *ctx = request_context_.get();
    AddNfsStorage("healthy", 1);
    const auto path = GetPrivateTestRuntimeDataPath() + "_offline_root";
    auto spec = std::make_shared<DummyStorageSpec>();
    spec->set_root_path(path);
    StorageConfig config(DataStorageType::DATA_STORAGE_TYPE_DUMMY, "offline", spec);
    ASSERT_EQ(EC_OK, registry_manager_->AddStorage(ctx, config));
    ASSERT_EQ(EC_OK, registry_manager_->DoCleanup());
    ASSERT_TRUE(std::filesystem::remove(path));
    ASSERT_TRUE(std::ofstream(path).good());
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    auto manager = registry_manager_->data_storage_manager();
    ASSERT_TRUE(registry_manager_->IsRecoverComplete());
    ASSERT_TRUE(WaitForStorageOpens(*manager, {"healthy", "offline"}));
    ASSERT_TRUE(manager->GetDataStorageBackend("healthy"));
    EXPECT_FALSE(manager->GetDataStorageBackend("offline"));
    EXPECT_FALSE(manager->ShouldSkipConfirmedMissingDelete("offline"));
    EXPECT_EQ(2u, manager->ListStorageConfig().size());
    EXPECT_EQ(EC_EXIST, registry_manager_->AddStorage(ctx, config));
    std::map<std::string, std::string> stored;
    ASSERT_EQ(EC_OK, registry_manager_->storage_->Load("storage", stored));
    EXPECT_EQ(config.ToJsonString(), stored.at("offline"));
    ASSERT_EQ(EC_OK, registry_manager_->DisableStorage(ctx, "offline"));
    ASSERT_TRUE(std::filesystem::remove(path));
    {
        std::unique_lock lock(manager->rw_lock_);
        manager->pending_.at("offline").retry_at = {};
        manager->RetryPending(std::chrono::steady_clock::now() + std::chrono::seconds(1));
    }
    auto backend = manager->GetDataStorageBackend("offline");
    ASSERT_TRUE(backend);
    EXPECT_FALSE(backend->Available());
    ASSERT_EQ(EC_OK, registry_manager_->EnableStorage(ctx, "offline"));
    EXPECT_TRUE(backend->Available());
    ASSERT_EQ(EC_OK, registry_manager_->DoCleanup());
    ASSERT_TRUE(std::filesystem::remove(path));
}

} // namespace kv_cache_manager
