#include <atomic>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <future>
#include <httplib.h>
#include <mutex>
#include <thread>
#include <vector>

#include "src/master/common/jsonizable.h"
#include "src/master/common/nacos_config_client.h"
#include "src/master/common/request_context.h"
#include "src/master/common/unittest.h"
#include "src/master/config/account.h"
#include "src/master/config/coordination_backend.h"
#include "src/master/config/coordination_backend_factory.h"
#include "src/master/config/coordination_nacos_backend.h"
#include "src/master/config/instance_group.h"
#include "src/master/config/instance_info.h"
#include "src/master/config/kv_meta_instance.h"
#include "src/master/config/leader_elector.h"
#include "src/master/config/registry_manager.h"
#include "src/master/config/registry_nacos_backend.h"
#include "src/master/config/registry_storage_backend.h"
#include "src/master/config/registry_storage_backend_factory.h"
#include "src/master/config/startup_config.h"
#include "src/master/data_storage/data_storage_manager.h"
#include "src/master/data_storage/test/storage_recovery.h"
#include "src/master/metrics/metrics_registry.h"

// Simulate Linux suspend without pausing the machine or advancing the
// process's monotonic clock. Only the test binary wraps clock_gettime.
static std::atomic<int> suspend_seconds{0};
extern "C" int __real_clock_gettime(clockid_t, timespec *);
extern "C" int __wrap_clock_gettime(clockid_t id, timespec *ts) {
    int rc = __real_clock_gettime(id, ts);
    if (id == CLOCK_BOOTTIME && rc == 0) {
        const int elapsed = suspend_seconds.load();
        if (elapsed < 0) {
            return -1;
        }
        ts->tv_sec += elapsed;
    }
    return rc;
}

namespace kv_cache_manager {
namespace {
using Action = CoordinationBackend::LeaseAction;
using Fields = std::map<std::string, std::string>;

class NacosBackendTest : public TESTBASE {
public:
    void SetUp() override {
        server.new_task_queue = [] { return new httplib::ThreadPool(3); };
        server.Get("/nacos/v1/cs/configs", [this](const httplib::Request &req, httplib::Response &res) {
            ++reads;
            EXPECT_EQ("all", req.get_param_value("show"));
            EXPECT_EQ("ns", req.get_param_value("tenant"));
            auto id = req.get_param_value("dataId");
            std::lock_guard guard(mutex);
            if (fail_read.exchange(false) || (unavailable && lose_readback)) {
                res.status = read_status;
                return;
            }
            if (!read_detail.empty()) {
                res.set_content(read_detail, "application/json");
                return;
            }
            auto it = rows.find(id);
            res.set_content(it == rows.end() ? "" : Jsonizable::ToJsonString(it->second), "application/json");
        });
        server.Post("/nacos/v2/cs/config", [this](const httplib::Request &req, httplib::Response &res) {
            ++posts;
            EXPECT_EQ("ns", req.get_param_value("namespaceId"));
            EXPECT_EQ("test", req.get_param_value("group"));
            auto id = req.get_param_value("dataId");
            auto expected = req.get_header_value("casMd5");
            EXPECT_EQ(32u, expected.size());
            const bool delayed = hold_request.exchange(false);
            if (delayed) {
                pending.set_value();
                resume.get_future().wait_for(std::chrono::seconds(8));
            }
            std::lock_guard guard(mutex);
            if (unavailable) {
                res.status = post_error.load();
                return;
            }
            if (reject_write || (enforce_cas && rows.count(id) && rows.at(id).at("md5") != expected)) {
                if (delayed) {
                    delayed_rejected.set_value(true);
                }
                res.status = 500;
                res.set_content(R"({"code":20005})", "application/json");
                return;
            }
            if (fail_at > 0 && --fail_at == 0) {
                res.status = 503;
                return;
            }
            auto token = std::to_string(++revision);
            rows[id] = {{"dataId", id},
                        {"group", "test"},
                        {"content", req.get_param_value("content")},
                        {"md5", std::string(32 - token.size(), '0') + token}};
            if (delayed) {
                delayed_rejected.set_value(false);
            }
            now += response_delay.load();
            if (lose_response.exchange(false) || (lose_at > 0 && --lose_at == 0)) {
                res.status = post_error.load(); // Committed, but the proxy lost the acknowledgement.
                unavailable = lose_readback.load();
                return;
            }
            if (hold_response.exchange(false)) {
                committed.set_value();
                resume.get_future().wait_for(std::chrono::seconds(2));
            }
            res.set_content(R"({"code":0,"data":true})", "application/json");
        });
        int port = server.bind_to_any_port("127.0.0.1");
        ASSERT_GT(port, 0);
        uri = "nacos://127.0.0.1:" + std::to_string(port) + "?namespace_id=ns&group=test&cluster_name=ha";
        worker = std::thread([this] { server.listen_after_bind(); });
        server.wait_until_ready();
    }

    void TearDown() override {
        server.stop();
        if (worker.joinable()) {
            worker.join();
        }
    }

    httplib::Server server;
    std::thread worker;
    std::string uri;
    std::mutex mutex;
    std::shared_ptr<CoordinationNacosBackend> MakeBackend() {
        auto backend = std::make_shared<CoordinationNacosBackend>([this] { return now.load(); });
        EXPECT_EQ(EC_OK, backend->Init(StandardUri(uri)));
        return backend;
    }
    void ReleaseDelayedWrite() {
        auto rejected = delayed_rejected.get_future();
        resume.set_value();
        ASSERT_EQ(std::future_status::ready, rejected.wait_for(std::chrono::seconds(2)));
        EXPECT_TRUE(rejected.get());
    }
    std::unique_ptr<RegistryNacosBackend> MakeRegistry() {
        auto backend = std::make_unique<RegistryNacosBackend>();
        EXPECT_EQ(EC_OK, backend->Init(StandardUri(uri)));
        return backend;
    }
    RegistryStorageBackend::Snapshot snapshot;
    std::atomic<int64_t> now{10000};
    std::atomic<int64_t> response_delay{0};
    std::atomic<bool> hold_request{false};
    std::promise<void> pending;
    std::promise<bool> delayed_rejected;
    std::atomic<bool> hold_response{false};
    std::promise<void> committed;
    std::promise<void> resume;
    std::atomic<bool> lose_response{false};
    std::atomic<int> post_error{503};
    std::atomic<bool> lose_readback{false};
    std::atomic<int> fail_at{0};
    std::atomic<int> lose_at{0};
    std::atomic<bool> unavailable{false};
    std::atomic<bool> reject_write{false};
    std::atomic<int> revision{0};
    std::atomic<int> reads{0};
    std::atomic<int> posts{0};
    std::atomic<bool> fail_read{false};
    int read_status = 503;
    bool enforce_cas = true;
    std::string read_detail;
    std::map<std::string, Fields> rows;
};

TEST_F(NacosBackendTest, SuspendExpiresLeaseBeforeNextElectionTick) {
    auto backend = std::make_shared<CoordinationNacosBackend>();
    ASSERT_EQ(EC_OK, backend->Init(StandardUri(uri)));
    LeaderElector elector(backend, "key", "owner", 30000, 100);
    elector.ConfigurePromotion([] { return true; });
    elector.WorkLoop();
    elector.ReconcileState();
    ASSERT_TRUE(elector.IsLeader());
    const auto before = TimestampUtil::GetSteadyTimeMs();
    suspend_seconds = 7;
    hold_response = true;
    auto renewal = std::async(std::launch::async, [&] { return backend->RenewLock("key", "owner", 30000); });
    EXPECT_EQ(std::future_status::ready, committed.get_future().wait_for(std::chrono::seconds(2)));
    suspend_seconds = 31;
    EXPECT_FALSE(elector.IsLeader());
    EXPECT_EQ(0u, elector.ReadyEpoch());
    resume.set_value();
    EXPECT_EQ(EC_NOENT, renewal.get());
    suspend_seconds = 0;
    EXPECT_FALSE(elector.IsLeader());
    EXPECT_LT(TimestampUtil::GetSteadyTimeMs() - before, 30000);

    ASSERT_EQ(EC_OK, backend->TryLock("other", "owner", 30000));
    suspend_seconds = -1;
    EXPECT_FALSE(backend->BindLease("other")->IsValid());
    EXPECT_NE(EC_OK, backend->TryLock("third", "owner", 30000));
    suspend_seconds = 0;
    EXPECT_FALSE(backend->BindLease("other")->IsValid());
}

static StorageConfig FileConfig(const std::string &path) {
    auto spec = std::make_shared<NfsStorageSpec>();
    spec->set_root_path(path);
    spec->set_key_count_per_file(8);
    return {DataStorageType::DATA_STORAGE_TYPE_NFS, "files", spec};
}

TEST_F(NacosBackendTest, StandbyObservesWithoutClaimingThenFencesTheFormerRegistryWriter) {
    RegistryManager primary(uri, std::make_shared<MetricsRegistry>());
    RegistryManager standby(uri, std::make_shared<MetricsRegistry>());
    ASSERT_TRUE(primary.Init());
    ASSERT_TRUE(standby.Init());
    const auto initial = posts.load();
    ASSERT_EQ(EC_OK, standby.LoadStandbyRegistry());
    EXPECT_EQ(initial, posts.load());

    RequestContext context("standby");
    ASSERT_EQ(EC_OK, primary.DoRecover());
    ASSERT_EQ(EC_OK, primary.AddStorage(&context, FileConfig("primary")));
    const auto before = posts.load();
    ASSERT_EQ(EC_OK, standby.LoadStandbyRegistry());
    RegistryManager::InstanceCatalog instances;
    RegistryManager::GroupCatalog groups;
    std::map<std::string, StorageConfig> storages;
    ASSERT_EQ(EC_OK, standby.ReadPersistentInstanceCatalog(instances, groups, &storages));
    ASSERT_EQ(1u, storages.count("files"));
    ASSERT_TRUE(WaitForStorageOpens(*standby.data_storage_manager(), {"files"}));
    auto storage = standby.data_storage_manager()->GetDataStorageBackend("files");
    ASSERT_TRUE(storage);
    EXPECT_EQ(EC_MISMATCH, standby.AddAccount(&context, "standby", "", AccountRole::ROLE_USER));
    EXPECT_EQ(EC_MISMATCH, standby.ActivateReplica({}));
    auto lease = std::make_shared<Lease>([this] { return now.load(); });
    EXPECT_EQ(EC_MISMATCH, standby.ActivateReplica(LeaseTerm(lease)));
    EXPECT_EQ(before, posts.load());

    ASSERT_EQ(EC_OK, primary.AddAccount(&context, "original", "", AccountRole::ROLE_USER));
    lease->Grant(2, now + 1000);
    ASSERT_EQ(EC_OK, standby.ActivateReplica(LeaseTerm(lease)));
    EXPECT_EQ(storage, standby.data_storage_manager()->GetDataStorageBackend("files"));
    auto accounts = standby.ListAccount(&context);
    ASSERT_EQ(EC_OK, accounts.first);
    ASSERT_EQ(1u, accounts.second.size());
    EXPECT_EQ("original", accounts.second.front()->user_name());
    EXPECT_EQ(EC_MISMATCH, primary.AddAccount(&context, "old", "", AccountRole::ROLE_USER));
    ASSERT_EQ(EC_OK, standby.AddAccount(&context, "new", "", AccountRole::ROLE_USER));
    lease->Revoke();
    EXPECT_EQ(EC_MISMATCH, standby.DeleteAccount(&context, "new"));
    const auto after = posts.load();
    EXPECT_EQ(EC_OK, standby.ReadPersistentInstanceCatalog(instances, groups, &storages));
    EXPECT_EQ(after, posts.load());
}

TEST_F(NacosBackendTest, HotPromotionCannotInitializeMissingRegistry) {
    auto primary = MakeRegistry();
    RegistryManager standby(uri, std::make_shared<MetricsRegistry>());
    ASSERT_TRUE(standby.Init());
    ASSERT_EQ(EC_OK, primary->LoadAll({}, snapshot));
    ASSERT_EQ(EC_OK, standby.LoadStandbyRegistry());
    const auto before = posts.load();
    {
        std::lock_guard guard(mutex);
        ASSERT_EQ(1u, rows.erase("kvcm-2-ha-registry-layout"));
    }
    auto lease = std::make_shared<Lease>([this] { return now.load(); });
    lease->Grant(2, now + 1000);
    EXPECT_EQ(EC_MISMATCH, standby.ActivateReplica(LeaseTerm(lease)));
    EXPECT_EQ(before, posts.load());
}

TEST_F(NacosBackendTest, StandbyNeverRepairsPartialLayoutOrRetiredEntries) {
    auto primary = MakeRegistry();
    RegistryManager standby(uri, std::make_shared<MetricsRegistry>());
    ASSERT_TRUE(standby.Init());
    ASSERT_EQ(EC_OK, primary->LoadAll({}, snapshot));
    ASSERT_EQ(EC_OK, primary->RegisterInstance("instance", "old", "retiring"));
    ASSERT_EQ(EC_OK, primary->UpsertField("instance", "old", "old:retired"));
    const auto before = posts.load();
    EXPECT_EQ(EC_MISMATCH, standby.LoadStandbyRegistry());
    EXPECT_FALSE(standby.IsRecoverComplete());
    Fields records;
    ASSERT_EQ(EC_OK, primary->Load("instance", records));
    EXPECT_EQ("old:retired", records.at("old"));
    {
        std::lock_guard guard(mutex);
        ASSERT_EQ(1u, rows.erase("kvcm-2-ha-registry-v1-0"));
    }
    EXPECT_NE(EC_OK, standby.LoadStandbyRegistry());
    {
        std::lock_guard guard(mutex);
        ASSERT_EQ(1u, rows.erase("kvcm-2-ha-registry-layout"));
    }
    EXPECT_NE(EC_OK, standby.LoadStandbyRegistry());
    EXPECT_EQ(before, posts.load());
}

TEST_F(NacosBackendTest, DeleteAlreadyAbsentFieldFencesDelayedCreation) {
    auto registry = MakeRegistry();
    ASSERT_EQ(EC_OK, registry->LoadAll({}, snapshot));
    hold_request = true;
    ASSERT_EQ(EC_IO_ERROR, registry->UpsertField("account", "user", "value"));
    ASSERT_EQ(EC_OK, registry->DeleteField("account", "user"));
    ReleaseDelayedWrite();
    ASSERT_EQ(EC_OK, registry->LoadAll({}, snapshot));
    EXPECT_TRUE(snapshot.accounts.empty());
}

TEST_F(NacosBackendTest, LateStorageToggleCannotUndoAcknowledgedState) {
    for (bool enabled : {false, true}) {
        SCOPED_TRACE(enabled);
        RegistryManager manager(uri + (enabled ? "on" : "off"), std::make_shared<MetricsRegistry>());
        ASSERT_TRUE(manager.Init());
        ASSERT_EQ(EC_OK, manager.DoRecover());
        RequestContext ctx("toggle");
        ASSERT_EQ(EC_OK, manager.AddStorage(&ctx, FileConfig("original")));
        auto toggle = [&](bool on) {
            return on ? manager.EnableStorage(&ctx, "files") : manager.DisableStorage(&ctx, "files");
        };
        ASSERT_EQ(EC_OK, toggle(enabled));
        hold_request = true;
        ASSERT_EQ(EC_IO_ERROR, toggle(!enabled));
        ASSERT_EQ(std::future_status::ready, pending.get_future().wait_for(std::chrono::seconds(0)));
        fail_read = true;
        EXPECT_EQ(EC_IO_ERROR, toggle(enabled));
        EXPECT_EQ(EC_OK, toggle(enabled));
        const auto count = posts.load();
        EXPECT_EQ(EC_OK, toggle(enabled));
        EXPECT_EQ(count, posts);
        ReleaseDelayedWrite();
        Fields fields;
        ASSERT_EQ(EC_OK, manager.storage_->Load("storage", fields));
        StorageConfig config;
        ASSERT_TRUE(config.FromJsonString(fields.at("files")));
        EXPECT_EQ(enabled, config.is_available());
        EXPECT_EQ(enabled, manager.data_storage_manager()->GetStorageConfig("files")->is_available());
        ASSERT_EQ(EC_OK, manager.DoCleanup());
        ASSERT_EQ(EC_OK, manager.DoRecover());
        EXPECT_EQ(enabled, manager.data_storage_manager()->GetStorageConfig("files")->is_available());
        std::lock_guard guard(mutex);
        pending = {};
        resume = {};
        delayed_rejected = {};
    }
}

TEST_F(NacosBackendTest, FailedStorageChangesDoNotPoisonRecovery) {
    RegistryManager manager(uri, std::make_shared<MetricsRegistry>());
    ASSERT_TRUE(manager.Init());
    ASSERT_EQ(EC_OK, manager.DoRecover());
    RequestContext ctx("test");
    auto invalid = FileConfig("invalid");
    invalid.set_storage_spec(std::make_shared<DummyStorageSpec>()); // NfsBackend::DoOpen rejects this.
    EXPECT_NE(EC_OK, manager.AddStorage(&ctx, invalid));
    Fields fields;
    EXPECT_EQ(EC_NOENT, manager.storage_->Load("storage", fields));
    auto original = FileConfig("original");
    ASSERT_EQ(EC_OK, manager.AddStorage(&ctx, original));
    auto old = manager.data_storage_manager()->GetDataStorageBackend("files");
    ASSERT_TRUE(old);
    EXPECT_EQ(EC_EXIST, manager.AddStorage(&ctx, FileConfig("duplicate")));
    ASSERT_EQ(EC_OK, manager.storage_->Load("storage", fields));
    EXPECT_EQ(original.ToJsonString(), fields.at("files"));
    EXPECT_NE(EC_OK, manager.UpdateStorage(&ctx, invalid, true));
    EXPECT_EQ(old, manager.data_storage_manager()->GetDataStorageBackend("files"));
    EXPECT_TRUE(old->Available());
    ASSERT_EQ(EC_OK, manager.storage_->Load("storage", fields));
    EXPECT_EQ(original.ToJsonString(), fields.at("files"));
    ASSERT_EQ(EC_OK, manager.DoCleanup());
    ASSERT_EQ(EC_OK, manager.DoRecover());
    ASSERT_TRUE(WaitForStorageOpens(*manager.data_storage_manager(), {"files"}));
    auto recovered = manager.data_storage_manager()->GetDataStorageBackend("files");
    ASSERT_TRUE(recovered);
    EXPECT_EQ(original.ToJsonString(), recovered->GetStorageConfig().ToJsonString());
}

TEST_F(NacosBackendTest, ConcurrentAddAndUnconfirmedReplacement) {
    RegistryManager manager(uri, std::make_shared<MetricsRegistry>());
    ASSERT_TRUE(manager.Init());
    ASSERT_EQ(EC_OK, manager.DoRecover());
    auto add = [&](const char *path) {
        RequestContext ctx("add");
        return manager.AddStorage(&ctx, FileConfig(path));
    };
    auto first = std::async(std::launch::async, add, "a");
    auto second = add("b");
    EXPECT_EQ(second == EC_OK ? EC_EXIST : EC_OK, first.get());
    ASSERT_TRUE(second == EC_OK || second == EC_EXIST);
    auto old = manager.data_storage_manager()->GetDataStorageBackend("files");
    ASSERT_TRUE(old);
    Fields fields;
    ASSERT_EQ(EC_OK, manager.storage_->Load("storage", fields));
    EXPECT_EQ(old->GetStorageConfig().ToJsonString(), fields.at("files"));
    RequestContext ctx("update");
    const auto next = FileConfig("next");
    lose_response = lose_readback = true;
    ASSERT_EQ(EC_IO_ERROR, manager.UpdateStorage(&ctx, next, true));
    unavailable = lose_readback = false;
    EXPECT_NE(EC_OK, manager.UpdateStorage(&ctx, FileConfig("other"), true));
    EXPECT_NE(EC_OK, manager.RemoveStorage(&ctx, "files"));
    EXPECT_EQ(old, manager.data_storage_manager()->GetDataStorageBackend("files"));
    EXPECT_TRUE(old->Available());
    ASSERT_EQ(EC_OK, manager.storage_->Load("storage", fields));
    EXPECT_EQ(next.ToJsonString(), fields.at("files"));
    ASSERT_EQ(EC_OK, manager.UpdateStorage(&ctx, next, true));
    EXPECT_FALSE(old->IsOpen());
    ASSERT_EQ(EC_OK, manager.DoCleanup());
    ASSERT_EQ(EC_OK, manager.DoRecover());
    ASSERT_TRUE(WaitForStorageOpens(*manager.data_storage_manager(), {"files"}));
    auto recovered = manager.data_storage_manager()->GetDataStorageBackend("files");
    ASSERT_TRUE(recovered);
    EXPECT_EQ(next.ToJsonString(), recovered->GetStorageConfig().ToJsonString());
}

static InstanceGroup Group(int version, const std::string &data = "same") {
    InstanceGroup group;
    group.set_name("group");
    group.set_version(version);
    group.set_user_data(data);
    group.set_storage_candidates({"files"});
    auto cache = std::make_shared<CacheConfig>();
    EXPECT_TRUE(cache->FromJsonString(R"({
        "reclaim_strategy":{"reclaim_policy":1,"trigger_strategy":{"used_percentage":0.8},"delay_before_delete_ms":1000},
        "cache_prefer_strategy":2,
        "meta_indexer_config":{"max_key_count":1000,"mutex_shard_num":16,"batch_key_size":16,
                               "meta_storage_backend_config":{"storage_type":"local","storage_uri":"local://?capacity=32"}}
    })"));
    group.set_cache_config(cache);
    group.set_max_instance_count(100);
    return group;
}

TEST_F(NacosBackendTest, ReplicaBootstrapRequiresExplicitSeedAndCurrentTerm) {
    RegistryManager registry(uri, std::make_shared<MetricsRegistry>());
    ASSERT_TRUE(registry.Init());
    ASSERT_EQ(EC_OK, registry.LoadStandbyRegistry());
    StartupConfig seed;
    seed.set_storage_config(FileConfig("seed"));
    seed.set_instance_group(Group(1));
    auto lease = std::make_shared<Lease>([this] { return now.load(); });
    lease->Grant(1, now + 1000);
    const LeaseTerm old(lease);
    lease->Grant(2, now + 1000);
    const auto initial = posts.load();
    EXPECT_EQ(EC_MISMATCH, registry.ActivateReplica({}, &seed));
    EXPECT_EQ(EC_MISMATCH, registry.ActivateReplica(old, &seed));
    EXPECT_EQ(EC_MISMATCH, registry.ActivateReplica(LeaseTerm(lease)));
    EXPECT_EQ(initial, posts.load());
    ASSERT_EQ(EC_OK, registry.ActivateReplica(LeaseTerm(lease), &seed));
    EXPECT_TRUE(registry.GetInstanceGroupConfig("group"));
    ASSERT_EQ(EC_OK, MakeRegistry()->ReadSnapshot(snapshot));
    EXPECT_EQ(RegistryStorageBackend::Startup::Complete, snapshot.startup.state);
    EXPECT_EQ(1u, snapshot.groups.count("group"));
    EXPECT_EQ(EC_MISMATCH, registry.ActivateReplica(LeaseTerm(lease), &seed));
}

TEST_F(NacosBackendTest, InterruptedReplicaSeedResumesOnlyFromAnUnpublishedCompatibleCatalog) {
    StartupConfig seed;
    seed.set_storage_config(FileConfig("seed"));
    seed.set_instance_group(Group(1));
    auto lease = std::make_shared<Lease>([this] { return now.load(); });
    for (const auto step : {1, 5, 17, 18, 19, 20, 21}) {
        SCOPED_TRACE(step);
        const auto cluster = uri + std::to_string(step);
        RegistryManager first(cluster, std::make_shared<MetricsRegistry>());
        RegistryManager next(cluster, std::make_shared<MetricsRegistry>());
        ASSERT_TRUE(first.Init());
        ASSERT_TRUE(next.Init());
        lease->Grant(1, now + 1000);
        ASSERT_EQ(EC_OK, first.LoadStandbyRegistry());
        fail_at = step;
        ASSERT_NE(EC_OK, first.ActivateReplica(LeaseTerm(lease), &seed));
        lease->Grant(2, now + 1000);
        const auto before = posts.load();
        EXPECT_TRUE(next.CanResumeReplicaSeed(seed));
        if (step > 18) {
            auto different = seed;
            different.set_storage_config(FileConfig("different"));
            EXPECT_FALSE(next.CanResumeReplicaSeed(different));
        }
        EXPECT_EQ(before, posts.load());
        ASSERT_EQ(EC_OK, next.ActivateReplica(LeaseTerm(lease), &seed, nullptr, true));
        ASSERT_TRUE(next.IsRecoverComplete());
        ASSERT_TRUE(next.GetInstanceGroupConfig("group"));
        RequestContext context("bootstrap");
        ASSERT_EQ(EC_OK, next.RegisterInstance(&context, "group", "existing", 16, {}, {}, {}, 0));
        EXPECT_FALSE(next.CanResumeReplicaSeed(seed));
        EXPECT_EQ(EC_MISMATCH, next.ActivateReplica(LeaseTerm(lease), &seed, nullptr, true));
        EXPECT_TRUE(next.GetInstanceInfo(&context, "existing"));
    }
}

TEST_F(NacosBackendTest, CatalogReadFailureBeforeAdoptionPreservesFrozenRegistrationsForRetry) {
    RegistryManager primary(uri, std::make_shared<MetricsRegistry>());
    RegistryManager standby(uri, std::make_shared<MetricsRegistry>());
    ASSERT_TRUE(primary.Init());
    ASSERT_TRUE(standby.Init());
    ASSERT_EQ(EC_OK, primary.DoRecover());
    RequestContext context("promotion-retry");
    ASSERT_EQ(EC_OK, primary.CreateInstanceGroup(&context, Group(1)));
    for (const auto *id : {"quarantined", "pending", "live"}) {
        ASSERT_EQ(EC_OK, primary.RegisterInstance(&context, "group", id, 16, {}, {}, {}, 0));
    }
    ASSERT_EQ(EC_OK, standby.LoadStandbyRegistry());
    const auto original = standby.GetInstanceInfo(&context, "pending");
    ASSERT_TRUE(original);
    RegistryManager::InstanceCatalog instances, deleting;
    RegistryManager::GroupCatalog groups;
    std::vector<std::string> retired;
    ASSERT_EQ(EC_OK, primary.BeginRemoveInstance(&context, "quarantined"));
    ASSERT_EQ(EC_OK, standby.ReadPersistentInstanceCatalog(instances, groups, nullptr, &retired, &deleting));
    standby.TrackReplicaDeletes(deleting);
    ASSERT_EQ(EC_OK, primary.BeginRemoveInstance(&context, "pending"));
    auto lease = std::make_shared<Lease>([this] { return now.load(); });
    lease->Grant(2, now + 1000);
    {
        RegistryManager::ReplicaActivation attempt;
        ASSERT_EQ(EC_OK, standby.ActivateReplica(LeaseTerm(lease), nullptr, &retired, false, &attempt));
        EXPECT_FALSE(standby.GetInstanceInfo(&context, "pending"));
        fail_read = true;
        EXPECT_NE(EC_OK, standby.ReadPersistentInstanceCatalog(instances, groups, nullptr, &retired));
    }
    EXPECT_EQ(original, standby.GetInstanceInfo(&context, "pending"));
    EXPECT_FALSE(standby.GetRemovingInstanceInfo("pending"));
    EXPECT_TRUE(standby.GetRemovingInstanceInfo("quarantined"));
    ASSERT_EQ(EC_OK, standby.ReadPersistentInstanceCatalog(instances, groups, nullptr, &retired, &deleting));
    EXPECT_EQ(2u, deleting.size());
    lease->Grant(3, now + 1000);
    {
        RegistryManager::ReplicaActivation retry;
        ASSERT_EQ(EC_OK, standby.ActivateReplica(LeaseTerm(lease), nullptr, &retired, false, &retry));
        ASSERT_EQ(EC_OK, standby.ReadPersistentInstanceCatalog(instances, groups, nullptr, &retired));
        retry.Commit();
    }
    EXPECT_TRUE(standby.GetRemovingInstanceInfo("pending"));
    EXPECT_TRUE(standby.GetRemovingInstanceInfo("quarantined"));
    EXPECT_TRUE(standby.GetInstanceInfo(&context, "live"));
}

TEST_F(NacosBackendTest, PromotionQuarantinesPendingDeleteAndPreservesRetirementForNextFallback) {
    RegistryManager primary(uri, std::make_shared<MetricsRegistry>());
    RegistryManager standby(uri, std::make_shared<MetricsRegistry>());
    RegistryManager survivor(uri, std::make_shared<MetricsRegistry>());
    ASSERT_TRUE(primary.Init());
    ASSERT_TRUE(standby.Init());
    ASSERT_TRUE(survivor.Init());
    ASSERT_EQ(EC_OK, primary.DoRecover());
    RequestContext context("retirement");
    ASSERT_EQ(EC_OK, primary.CreateInstanceGroup(&context, Group(1)));
    for (const auto *id : {"old", "live"}) {
        ASSERT_EQ(EC_OK, primary.RegisterInstance(&context, "group", id, 16, {}, {}, {}, 0));
    }
    ASSERT_EQ(EC_OK, standby.LoadStandbyRegistry());
    ASSERT_EQ(EC_OK, survivor.LoadStandbyRegistry());
    standby.TrackReplicaRetirements();
    survivor.TrackReplicaRetirements();
    ASSERT_EQ(EC_OK, primary.BeginRemoveInstance(&context, "old"));
    EXPECT_FALSE(primary.CanRetainReplicaHistoryOnRemoval("old"));
    auto lease = std::make_shared<Lease>([this] { return now.load(); });
    lease->Grant(2, now + 1000);
    const LeaseTerm term(lease);
    RegistryManager::InstanceCatalog instances;
    RegistryManager::GroupCatalog groups;
    std::vector<std::string> retired;
    EXPECT_EQ(EC_MISMATCH, standby.ReadPersistentInstanceCatalog(instances, groups, nullptr, &retired));
    RegistryManager::InstanceCatalog deleting;
    ASSERT_EQ(EC_OK, survivor.ReadPersistentInstanceCatalog(instances, groups, nullptr, &retired, &deleting));
    ASSERT_EQ(1u, deleting.size());
    ASSERT_TRUE(deleting.count("old"));
    EXPECT_FALSE(instances.count("old"));
    EXPECT_TRUE(instances.count("live"));
    EXPECT_TRUE(survivor.GetInstanceInfo(&context, "old"));
    survivor.TrackReplicaDeletes(deleting);
    EXPECT_FALSE(survivor.GetInstanceInfo(&context, "old"));
    EXPECT_TRUE(survivor.GetRemovingInstanceInfo("old"));
    ASSERT_EQ(EC_OK, survivor.ReadPersistentInstanceCatalog(instances, groups, nullptr, &retired));
    ASSERT_EQ(EC_OK, standby.ActivateReplica(term, nullptr, &retired));
    EXPECT_TRUE(retired.empty());
    EXPECT_FALSE(standby.GetInstanceInfo(&context, "old"));
    ASSERT_TRUE(standby.GetRemovingInstanceInfo("old"));
    EXPECT_TRUE(standby.CanRetainReplicaHistoryOnRemoval("old"));
    EXPECT_FALSE(standby.CanRetainReplicaHistoryOnRemoval("live"));
    ASSERT_EQ(EC_OK, standby.ReadPersistentInstanceCatalog(instances, groups, nullptr, &retired));
    EXPECT_EQ(1u, instances.size());
    EXPECT_TRUE(instances.count("live"));
    EXPECT_NE(EC_OK, standby.RegisterInstance(&context, "group", "old", 16, {}, {}, {}, 0));
    ASSERT_EQ(EC_OK, standby.CompleteRemoveInstance("old"));
    const auto no_stream = [](const auto &) { return false; };
    const auto has_old = [](const auto &id) { return id == "old"; };
    standby.DrainReplicaRetirement(term, has_old);
    standby.DrainReplicaRetirement(term, has_old);
    ASSERT_EQ((std::vector<std::string>{"old"}), standby.ReplicaRetirements());
    ASSERT_EQ(EC_OK, MakeRegistry()->ReadSnapshot(snapshot));
    ASSERT_EQ((std::vector<std::string>{"old"}), snapshot.retired);

    lease->Grant(3, now + 1000);
    const LeaseTerm next(lease);
    ASSERT_EQ(EC_OK, survivor.ActivateReplica(next, nullptr, &retired));
    ASSERT_EQ((std::vector<std::string>{"old"}), retired);
    survivor.DiscardRetired(retired);
    standby.DrainReplicaRetirement(term, no_stream);
    ASSERT_EQ(EC_OK, MakeRegistry()->ReadSnapshot(snapshot));
    EXPECT_EQ(retired, snapshot.retired);
    survivor.DrainReplicaRetirement(next, no_stream);
    ASSERT_EQ(EC_OK, MakeRegistry()->ReadSnapshot(snapshot));
    EXPECT_TRUE(snapshot.retired.empty());
    ASSERT_EQ(EC_OK, survivor.BeginRemoveInstance(&context, "live"));
    EXPECT_FALSE(survivor.CanRetainReplicaHistoryOnRemoval("live"));
    ASSERT_EQ(EC_OK, survivor.RegisterInstance(&context, "group", "old", 16, {}, {}, {}, 0));
    ASSERT_EQ(EC_OK, survivor.CompleteRemoveInstance("live"));
    const auto both = [](const auto &) { return true; };
    survivor.DrainReplicaRetirement(next, both);
    ASSERT_EQ(EC_OK, survivor.BeginRemoveInstance(&context, "old"));
    ASSERT_EQ(EC_OK, survivor.CompleteRemoveInstance("old"));
    survivor.DrainReplicaRetirement(next, both);
    survivor.DrainReplicaRetirement(next, both);
    EXPECT_TRUE(survivor.ReplicaRetirements().empty());
    ASSERT_EQ(EC_OK, MakeRegistry()->ReadSnapshot(snapshot));
    EXPECT_TRUE(snapshot.retired.empty());
}

TEST_F(NacosBackendTest, OnlyMissingPendingDeletesCanBeReleasedOnPromotion) {
    RegistryManager primary(uri, std::make_shared<MetricsRegistry>());
    RegistryManager survivor(uri, std::make_shared<MetricsRegistry>());
    ASSERT_TRUE(primary.Init());
    ASSERT_TRUE(survivor.Init());
    ASSERT_EQ(EC_OK, primary.DoRecover());
    RequestContext context("missed-retirement");
    ASSERT_EQ(EC_OK, primary.CreateInstanceGroup(&context, Group(1)));
    for (const auto *id : {"old", "live"}) {
        ASSERT_EQ(EC_OK, primary.RegisterInstance(&context, "group", id, 16, {}, {}, {}, 0));
    }
    ASSERT_EQ(EC_OK, primary.BeginRemoveInstance(&context, "old"));
    ASSERT_EQ(EC_OK, survivor.LoadStandbyRegistry());
    ASSERT_TRUE(survivor.GetRemovingInstanceInfo("old"));
    ASSERT_EQ(EC_OK, primary.CompleteRemoveInstance("old"));
    auto lease = std::make_shared<Lease>([this] { return now.load(); });
    lease->Grant(2, now + 1000);
    std::vector<std::string> retired;
    RegistryManager::ReplicaActivation activation;
    ASSERT_EQ(EC_OK, survivor.ActivateReplica(LeaseTerm(lease), nullptr, &retired, false, &activation));
    activation.Commit();
    EXPECT_TRUE(retired.empty());
    EXPECT_EQ((std::vector<std::string>{"old"}), activation.MissingDeletes());
    EXPECT_FALSE(survivor.GetRemovingInstanceInfo("old"));
    EXPECT_FALSE(survivor.GetInstanceInfo(&context, "old"));
    EXPECT_TRUE(survivor.GetInstanceInfo(&context, "live"));
}

TEST_F(NacosBackendTest, ReplicaRetirementWaitsForFencedPromotionAndNeverDeletesAReplacement) {
    RegistryManager primary(uri, std::make_shared<MetricsRegistry>());
    RegistryManager standby(uri, std::make_shared<MetricsRegistry>());
    RegistryManager cold(uri, std::make_shared<MetricsRegistry>());
    ASSERT_TRUE(primary.Init());
    ASSERT_TRUE(standby.Init());
    ASSERT_TRUE(cold.Init());
    ASSERT_EQ(EC_OK, primary.DoRecover());
    RequestContext context("retirement");
    ASSERT_EQ(EC_OK, primary.CreateInstanceGroup(&context, Group(1)));
    for (const auto *id : {"old", "live"}) {
        ASSERT_EQ(EC_OK, primary.RegisterInstance(&context, "group", id, 16, {}, {}, {}, 0));
    }
    ASSERT_EQ(EC_OK, standby.LoadStandbyRegistry());
    const auto live = standby.GetInstanceInfo(&context, "live");
    ASSERT_TRUE(live);
    RegistryManager::InstanceCatalog instances;
    RegistryManager::GroupCatalog groups;
    std::vector<std::string> retired;
    ASSERT_EQ(EC_OK, primary.BeginRemoveInstance(&context, "old"));
    EXPECT_EQ(EC_MISMATCH, standby.ReadPersistentInstanceCatalog(instances, groups, nullptr, &retired));
    fail_at = 2; // Physical cleanup is complete, but the final index deletion failed.
    ASSERT_NE(EC_OK, primary.CompleteRemoveInstance("old"));
    const auto before = posts.load();
    ASSERT_EQ(EC_OK, standby.ReadPersistentInstanceCatalog(instances, groups, nullptr, &retired));
    EXPECT_EQ((std::vector<std::string>{"old"}), retired);
    ASSERT_EQ(1u, instances.size());
    EXPECT_EQ(1u, instances.count("live"));
    ASSERT_EQ(EC_OK, cold.LoadStandbyRegistry());
    EXPECT_FALSE(cold.GetInstanceInfo(&context, "old"));
    EXPECT_TRUE(cold.GetInstanceInfo(&context, "live"));
    EXPECT_EQ(EC_MISMATCH, standby.FinishReplicaRetirements({}, retired));
    EXPECT_TRUE(standby.GetInstanceInfo(&context, "old"));
    EXPECT_EQ(before, posts.load());

    auto lease = std::make_shared<Lease>([this] { return now.load(); });
    lease->Grant(2, now + 1000);
    const LeaseTerm term(lease);
    ASSERT_EQ(EC_OK, standby.ActivateReplica(term, nullptr, &retired));
    EXPECT_TRUE(standby.GetInstanceInfo(&context, "old"));
    standby.DiscardRetired(retired);
    EXPECT_FALSE(standby.GetInstanceInfo(&context, "old"));
    EXPECT_EQ(live, standby.GetInstanceInfo(&context, "live"));
    ASSERT_EQ(EC_OK, MakeRegistry()->ReadSnapshot(snapshot));
    ASSERT_EQ((std::vector<std::string>{"old"}), snapshot.retired);
    ASSERT_EQ(snapshot.retired, retired);
    fail_at = 1;
    EXPECT_NE(EC_OK, standby.FinishReplicaRetirements(term, retired));
    lease->Revoke();
    EXPECT_EQ(EC_MISMATCH, standby.FinishReplicaRetirements(term, retired));
    ASSERT_EQ(EC_OK, MakeRegistry()->ReadSnapshot(snapshot));
    EXPECT_EQ(retired, snapshot.retired);

    lease->Grant(3, now + 1000);
    const LeaseTerm next(lease);
    ASSERT_EQ(EC_OK, cold.ActivateReplica(next, nullptr, &retired));
    ASSERT_EQ(EC_OK, cold.FinishReplicaRetirements(next, retired));
    EXPECT_EQ(EC_OK, cold.FinishReplicaRetirements(next, retired));
    ASSERT_EQ(EC_OK, cold.RegisterInstance(&context, "group", "old", 16, {}, {}, {}, 0));
    EXPECT_EQ(EC_MISMATCH, cold.FinishReplicaRetirements(next, retired));
    ASSERT_EQ(EC_OK, MakeRegistry()->ReadSnapshot(snapshot));
    EXPECT_TRUE(snapshot.retired.empty());
    EXPECT_EQ(2u, snapshot.instances.size());
}

TEST_F(NacosBackendTest, RegistryKeysSurviveEmbeddedNullAndColdStart) {
    RegistryManager manager(uri, std::make_shared<MetricsRegistry>());
    ASSERT_TRUE(manager.Init());
    ASSERT_EQ(EC_OK, manager.DoRecover());
    RequestContext ctx("binary-keys");
    const std::vector<std::string> names{"prefix", std::string("prefix\0a", 8), std::string("prefix\0b", 8)};
    for (const auto &name : names) {
        auto group = Group(1);
        group.set_name(name);
        ASSERT_EQ(EC_OK, manager.CreateInstanceGroup(&ctx, group));
        ASSERT_EQ(EC_OK, manager.RegisterInstance(&ctx, name, name, 16, {}, {}, {}, 0));
    }
    ASSERT_EQ(EC_OK, manager.DoCleanup());
    ASSERT_EQ(EC_OK, manager.DoRecover());
    for (const auto &name : names) {
        ASSERT_TRUE(manager.GetInstanceGroupConfig(name));
        auto instance = manager.GetInstanceInfo(&ctx, name);
        ASSERT_TRUE(instance);
        EXPECT_EQ(name, instance->instance_group_name());
        EXPECT_EQ(name, instance->instance_id());
    }
}

TEST_F(NacosBackendTest, FailedPreflightReadsDoNotBlockOtherWrites) {
    RegistryManager manager(uri, std::make_shared<MetricsRegistry>());
    ASSERT_TRUE(manager.Init());
    ASSERT_EQ(EC_OK, manager.DoRecover());
    RequestContext ctx("preflight");
    auto other = Group(1);
    other.set_name("other");
    ASSERT_EQ(EC_OK, manager.CreateInstanceGroup(&ctx, other));
    int before = posts;
    fail_read = true;
    EXPECT_EQ(EC_IO_ERROR, manager.CreateInstanceGroup(&ctx, Group(1)));
    EXPECT_EQ(before, posts);
    EXPECT_EQ(EC_OK, manager.RegisterInstance(&ctx, "other", "live", 16, {}, {}, {}, 0));
    ASSERT_EQ(EC_OK, manager.CreateInstanceGroup(&ctx, Group(1)));
    before = posts;
    fail_read = true;
    EXPECT_EQ(EC_IO_ERROR, manager.RegisterInstance(&ctx, "other", "absent", 16, {}, {}, {}, 0));
    EXPECT_EQ(before, posts);
    EXPECT_EQ(EC_OK, manager.RemoveInstanceGroup(&ctx, "group"));
}

TEST_F(NacosBackendTest, LateRegistrationCannotFollowGroupRemoval) {
    RegistryManager manager(uri, std::make_shared<MetricsRegistry>());
    ASSERT_TRUE(manager.Init());
    ASSERT_EQ(EC_OK, manager.DoRecover());
    RequestContext ctx("delayed");
    ASSERT_EQ(EC_OK, manager.CreateInstanceGroup(&ctx, Group(1)));
    hold_request = true;
    ASSERT_EQ(EC_IO_ERROR, manager.RegisterInstance(&ctx, "group", "late", 16, {}, {}, {}, 0));
    ASSERT_EQ(std::future_status::ready, pending.get_future().wait_for(std::chrono::seconds(0)));
    fail_read = true;
    EXPECT_EQ(EC_IO_ERROR, manager.RemoveInstanceGroup(&ctx, "group"));
    EXPECT_EQ(EC_OK, manager.RemoveInstanceGroup(&ctx, "group"));
    ReleaseDelayedWrite();
    ASSERT_EQ(EC_OK, manager.DoCleanup());
    ASSERT_EQ(EC_OK, manager.DoRecover());
    EXPECT_FALSE(manager.GetInstanceGroupConfig("group"));
    EXPECT_FALSE(manager.GetInstanceInfo(&ctx, "late"));
}

TEST_F(NacosBackendTest, UnconfirmedGroupDeleteOnlyFencesItsOwnRegistrations) {
    RegistryManager manager(uri, std::make_shared<MetricsRegistry>());
    ASSERT_TRUE(manager.Init());
    ASSERT_EQ(EC_OK, manager.DoRecover());
    RequestContext ctx("delete");
    auto other = Group(1);
    other.set_name("other");
    ASSERT_EQ(EC_OK, manager.CreateInstanceGroup(&ctx, Group(1)));
    ASSERT_EQ(EC_OK, manager.CreateInstanceGroup(&ctx, other));
    lose_response = lose_readback = true;
    ASSERT_EQ(EC_IO_ERROR, manager.RemoveInstanceGroup(&ctx, "group"));
    unavailable = lose_readback = false;
    fail_read = true;
    EXPECT_EQ(EC_IO_ERROR, manager.RemoveInstanceGroup(&ctx, "group"));
    // An unrelated ambiguous POST that never committed can be fenced and retried.
    fail_at = 1;
    ASSERT_EQ(EC_IO_ERROR, manager.RemoveInstanceGroup(&ctx, "other"));
    EXPECT_EQ(EC_OK, manager.RegisterInstance(&ctx, "other", "live", 16, {}, {}, {}, 0));
    EXPECT_EQ(EC_MISMATCH, manager.RegisterInstance(&ctx, "group", "missing", 16, {}, {}, {}, 0));
    EXPECT_EQ(EC_OK, manager.RemoveInstanceGroup(&ctx, "group"));
    ASSERT_EQ(EC_OK, manager.DoCleanup());
    ASSERT_EQ(EC_OK, manager.DoRecover());
    EXPECT_FALSE(manager.GetInstanceGroupConfig("group"));
    EXPECT_TRUE(manager.GetInstanceInfo(&ctx, "live"));
}

TEST_F(NacosBackendTest, UnconfirmedRegistrationPreservesGroupKind) {
    for (bool meta_first : {false, true}) {
        SCOPED_TRACE(meta_first);
        RegistryManager manager(uri + (meta_first ? "meta" : "ordinary"), std::make_shared<MetricsRegistry>());
        ASSERT_TRUE(manager.Init());
        ASSERT_EQ(EC_OK, manager.DoRecover());
        RequestContext ctx("kind");
        auto group = Group(1);
        group.set_quota(InstanceGroupQuota(1000, {QuotaConfig(1000, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL)}));
        group.set_storage_candidates({"pool"});
        ASSERT_EQ(EC_OK, manager.CreateInstanceGroup(&ctx, group));
        group.set_name("other");
        ASSERT_EQ(EC_OK, manager.CreateInstanceGroup(&ctx, group));
        auto add = [&](bool meta, const std::string &name, const std::string &suffix) {
            ModelDeployment model;
            model.set_model_name(meta ? std::string(kKvMetaModelName) : "model");
            model.set_dtype(meta ? std::string(kKvMetaDtype) : "fp16");
            model.set_tp_size(1);
            model.set_dp_size(1);
            model.set_pp_size(1);
            if (meta) {
                model.set_extra(std::string(kKvMetaDeploymentExtra));
            }
            const auto id = meta ? std::string(kKvMetaInternalInstancePrefix) + suffix : suffix;
            const LocationSpecInfo spec(meta ? std::string(kKvMetaValueSpecName) : "block", meta ? 1 : 16);
            return manager.RegisterInstance(&ctx, name, id, meta ? 1 : 16, {spec}, model, {}, meta ? 1 : 0);
        };
        lose_response = lose_readback = true;
        ASSERT_EQ(EC_IO_ERROR, add(meta_first, "group", "61"));
        unavailable = lose_readback = false;
        fail_read = true;
        EXPECT_EQ(EC_IO_ERROR, add(meta_first, "group", "61"));
        EXPECT_EQ(EC_DUPLICATE_ENTITY, add(meta_first, "other", "61"));
        EXPECT_EQ(EC_OK, add(!meta_first, "other", "62"));
        EXPECT_EQ(EC_CONFIG_ERROR, add(!meta_first, "group", "63"));
        EXPECT_NE(EC_OK, manager.RemoveInstanceGroup(&ctx, "group"));
        EXPECT_EQ(EC_OK, add(meta_first, "group", "64"));
        int before = posts;
        EXPECT_EQ(EC_OK, add(meta_first, "group", "61"));
        EXPECT_EQ(before, posts);
        ASSERT_EQ(EC_OK, manager.DoCleanup());
        ASSERT_EQ(EC_OK, manager.DoRecover());
        const auto [ec, instances] = manager.ListInstanceInfo(&ctx, "group");
        ASSERT_EQ(EC_OK, ec);
        EXPECT_EQ(2u, instances.size());
        for (const auto &info : instances) {
            EXPECT_EQ(meta_first, IsKvMetaInstance(*info));
        }
        EXPECT_EQ(EC_CONFIG_ERROR, add(!meta_first, "group", "65"));
    }
}

TEST_F(NacosBackendTest, RejectedSeedCanBeCorrectedBeforeColdStart) {
    const auto path = GetTestTempRootPath() + "/large-seed.json";
    StartupConfig seed;
    seed.set_storage_config(FileConfig("original"));
    auto group = Group(1);
    group.set_name(std::string(55 * 1024, 'g'));
    seed.set_instance_group(group);
    std::ofstream(path) << seed.ToJsonString();
    RegistryManager manager(uri, std::make_shared<MetricsRegistry>());
    ASSERT_TRUE(manager.Init());
    EXPECT_EQ(EC_BADARGS, manager.DoRecover({}, path));
    Fields fields;
    EXPECT_EQ(EC_NOENT, manager.storage_->Load("", fields));
    EXPECT_EQ(EC_NOENT, manager.storage_->Load("storage", fields));
    ASSERT_EQ(EC_OK, manager.DoCleanup());
    seed.set_instance_group(Group(1));
    std::ofstream(path) << seed.ToJsonString();
    RegistryManager next(uri, std::make_shared<MetricsRegistry>());
    ASSERT_TRUE(next.Init());
    EXPECT_EQ(EC_OK, next.DoRecover({}, path));
    EXPECT_TRUE(next.GetInstanceGroupConfig("group"));
}

TEST_F(NacosBackendTest, ReplicaSeedChecksPendingEscapingBeforeWriting) {
    RegistryManager registry(uri, std::make_shared<MetricsRegistry>());
    ASSERT_TRUE(registry.Init());
    StartupConfig seed;
    // The two records fit in their own buckets, but their escaped JSON shares the pending bucket.
    const std::string quoted(13 * 1024, '"');
    seed.set_storage_config(FileConfig(quoted));
    seed.set_instance_group(Group(1, quoted));
    ASSERT_LT(seed.ToJsonString().size(), NacosConfigClient::kMaxContentBytes);
    const int before = posts;
    EXPECT_FALSE(registry.ValidateReplicaSeed(seed));
    EXPECT_EQ(before, posts);
}

TEST_F(NacosBackendTest, ReplicaSeedSizesInstanceIndexAndDetailWithExistingRecords) {
    RegistryManager registry(uri, std::make_shared<MetricsRegistry>());
    ASSERT_TRUE(registry.Init());
    StartupConfig seed;
    seed.set_storage_config(FileConfig("original"));
    seed.set_instance_group(Group(1, std::string(70 * 1024, 'x')));
    auto check = [&](char suffix) {
        InstanceInfo instance("quota", "group", std::string(8 * 1024, 'x') + suffix, 16, {}, {});
        auto json = seed.ToJsonString();
        json.pop_back();
        json += R"(,"bootstrap_instance":)" + instance.ToJsonString() + "}";
        StartupConfig startup;
        EXPECT_TRUE(startup.FromJsonString(json));
        return registry.ValidateReplicaSeed(startup);
    };
    // Same lengths and pending size. Only the final instance bucket differs.
    const int before = posts;
    EXPECT_TRUE(check('f'));  // v1 bucket 9 is empty.
    EXPECT_TRUE(check('b'));  // Bucket 5 has replaced the pending seed with a completion marker.
    EXPECT_FALSE(check('o')); // Bucket 14 already contains the group.
    EXPECT_EQ(before, posts);
}

TEST_F(NacosBackendTest, SeedChecksFinalSerializedGroupAtExactLimit) {
    auto registry = MakeRegistry();
    ASSERT_EQ(EC_OK, registry->LoadAll({}, snapshot));
    StartupConfig seed;
    seed.set_storage_config(FileConfig("original"));
    auto group = Group(1, "");
    ASSERT_EQ(EC_OK, registry->UpsertField("instance_group", group.name(), group.ToJsonString()));
    auto bytes = [&] {
        std::lock_guard guard(mutex);
        for (const auto &[id, row] : rows) {
            const auto &content = row.at("content");
            if (content.find("\"instance_group\"") != std::string::npos) {
                return content.size();
            }
        }
        return size_t{0};
    };
    const size_t room = 102400 - bytes();
    ASSERT_LT(room, 102400u);
    ASSERT_EQ(EC_OK, registry->DeleteField("instance_group", group.name()));
    group.set_name(group.name() + std::string(room / 2, 'g'));
    group.set_user_data(std::string(room % 2 + 1, 'x'));
    seed.set_instance_group(group);
    const int before = posts;
    EXPECT_EQ(EC_BADARGS, registry->SaveStartup({RegistryStorageBackend::Startup::Pending, seed.ToJsonString()}));
    EXPECT_EQ(before, posts);
    group.set_user_data(std::string(room % 2, 'x'));
    seed.set_instance_group(group);
    ASSERT_EQ(EC_OK, registry->SaveStartup({RegistryStorageBackend::Startup::Pending, seed.ToJsonString()}));
    ASSERT_EQ(EC_OK, registry->UpsertField("instance_group", group.name(), group.ToJsonString()));
    EXPECT_EQ(102400u, bytes());
}

TEST_F(NacosBackendTest, InvalidBootstrapLeavesNoSeed) {
    auto manager = std::make_shared<RegistryManager>(uri, std::make_shared<MetricsRegistry>());
    ASSERT_TRUE(manager->Init());
    StartupConfig seed;
    seed.set_storage_config(FileConfig("original"));
    auto group = Group(1);
    QuotaConfig quota(100, DataStorageType::DATA_STORAGE_TYPE_NFS);
    quota.set_mode("auto");
    quota.set_ratio(1.0);
    group.set_quota(InstanceGroupQuota(-1, {quota}));
    seed.set_instance_group(group);
    const auto before = posts.load();
    EXPECT_NE(EC_OK, manager->PreflightReplicaStorage(seed));
    EXPECT_EQ(before, posts.load());
    const auto path = GetTestTempRootPath() + "/startup.json";
    std::ofstream(path) << seed.ToJsonString();
    EXPECT_NE(EC_OK, manager->DoRecover({}, path));
    EXPECT_FALSE(manager->IsRecoverComplete());
    Fields state;
    EXPECT_EQ(EC_NOENT, manager->storage_->Load("", state));
    EXPECT_FALSE(manager->data_storage_manager()->GetDataStorageBackend("files"));
    Fields fields;
    EXPECT_EQ(EC_NOENT, manager->storage_->Load("storage", fields));
    ASSERT_EQ(EC_OK, manager->DoCleanup());
    seed.set_instance_group(Group(1));
    std::ofstream(path) << seed.ToJsonString();
    ASSERT_EQ(EC_OK, manager->DoRecover({}, path));
    EXPECT_TRUE(manager->GetInstanceGroupConfig("group"));
    ASSERT_EQ(EC_OK, manager->storage_->Load("", fields));
    EXPECT_EQ("1", fields.at("complete"));
}

std::string StartupSeed() {
    // This test also runs with this repository as a Bazel external dependency.
    const auto *root = std::getenv("TEST_SRCDIR");
    return (root ? std::string(root) + "/kv_cache_manager/" : "") + "package/etc/default_startup_config.json";
}

TEST_F(NacosBackendTest, ResumeBootstrapAtEachWriteWithoutReapplyingSeed) {
    const std::string seed = StartupSeed();
    for (int step = 1; step <= 4; ++step) {
        SCOPED_TRACE(step);
        auto manager =
            std::make_shared<RegistryManager>(uri + std::to_string(step), std::make_shared<MetricsRegistry>());
        ASSERT_TRUE(manager->Init());
        fail_at = 17 + step; // pending seed, storage, group, completion marker
        ASSERT_NE(EC_OK, manager->DoRecover({}, seed));
        EXPECT_FALSE(manager->data_storage_manager()->GetDataStorageBackend("nfs_01"));
        EXPECT_FALSE(manager->IsRecoverComplete());
        Fields state;
        EXPECT_EQ(step == 1 ? EC_NOENT : EC_OK, manager->storage_->Load("", state));
        ASSERT_EQ(EC_OK, manager->DoCleanup());
        const auto before = revision.load();
        ASSERT_EQ(EC_OK, manager->DoRecover({}, step == 1 ? seed : "absent-on-standby.json"));
        EXPECT_EQ(16 + 5 - step, revision.load() - before);
        ASSERT_TRUE(manager->GetInstanceGroupConfig("default"));
        ASSERT_EQ(EC_OK, manager->storage_->DeleteField("instance_group", "default"));
        ASSERT_EQ(EC_OK, manager->DoCleanup());
        ASSERT_EQ(EC_OK, manager->DoRecover({}, ""));
        EXPECT_FALSE(manager->GetInstanceGroupConfig("default"));
    }
}

TEST_F(NacosBackendTest, BootstrapAfterLostCommitAndReadback) {
    const std::string seed = StartupSeed();
    for (int step = 1; step <= 4; ++step) {
        SCOPED_TRACE(step);
        const auto name = uri + std::to_string(step);
        {
            RegistryManager leader(name, std::make_shared<MetricsRegistry>());
            ASSERT_TRUE(leader.Init());
            lose_at = 17 + step;
            lose_readback = true;
            EXPECT_EQ(EC_IO_ERROR, leader.DoRecover({}, seed));
            EXPECT_FALSE(leader.IsRecoverComplete());
            ASSERT_TRUE(unavailable);
        }
        unavailable = lose_readback = false;
        RegistryManager next(name, std::make_shared<MetricsRegistry>());
        ASSERT_TRUE(next.Init());
        const auto before = revision.load();
        ASSERT_EQ(EC_OK, next.DoRecover({}, "absent-on-standby.json"));
        EXPECT_EQ(16 + 4 - step, revision.load() - before);
        EXPECT_TRUE(next.GetInstanceGroupConfig("default"));
        Fields state;
        ASSERT_EQ(EC_OK, next.storage_->Load("", state));
        EXPECT_EQ("1", state.at("complete"));
    }
}

TEST_F(NacosBackendTest, GroupUpdateChecksDurableVersionAfterLostAcknowledgement) {
    RegistryManager manager(uri, std::make_shared<MetricsRegistry>());
    ASSERT_TRUE(manager.Init());
    ASSERT_EQ(EC_OK, manager.DoRecover());
    RequestContext ctx("test");
    ASSERT_EQ(EC_OK, manager.AddStorage(&ctx, FileConfig("original")));
    ASSERT_EQ(EC_OK, manager.CreateInstanceGroup(&ctx, Group(1)));
    lose_response = lose_readback = true;
    ASSERT_EQ(EC_IO_ERROR, manager.UpdateInstanceGroup(&ctx, Group(3), 1));
    unavailable = lose_readback = false;
    Fields fields;
    ASSERT_EQ(EC_OK, manager.storage_->Load("instance_group", fields));
    ASSERT_EQ(Group(3).ToJsonString(), fields.at("group"));
    ASSERT_EQ(1, manager.GetInstanceGroupConfig("group")->version());
    EXPECT_NE(EC_OK, manager.UpdateInstanceGroup(&ctx, Group(2), 1));
    EXPECT_NE(EC_OK, manager.UpdateInstanceGroup(&ctx, Group(4), 1));
    EXPECT_NE(EC_OK, manager.UpdateInstanceGroup(&ctx, Group(3, "different"), 1));
    EXPECT_EQ(EC_OK, manager.UpdateInstanceGroup(&ctx, Group(3), 1));
    EXPECT_EQ(3, manager.GetInstanceGroupConfig("group")->version());
    ASSERT_EQ(EC_OK, manager.DoCleanup());
    ASSERT_EQ(EC_OK, manager.DoRecover());
    auto recovered = manager.GetInstanceGroupConfig("group");
    ASSERT_TRUE(recovered);
    EXPECT_EQ(Group(3).ToJsonString(), recovered->ToJsonString());
    ASSERT_EQ(EC_OK, manager.UpdateInstanceGroup(&ctx, Group(4), 3));
}

TEST_F(NacosBackendTest, UnconfirmedChildCannotLoseItsParent) {
    RegistryManager manager(uri, std::make_shared<MetricsRegistry>());
    ASSERT_TRUE(manager.Init());
    ASSERT_EQ(EC_OK, manager.DoRecover());
    RequestContext ctx("reference");
    ASSERT_EQ(EC_OK, manager.AddStorage(&ctx, FileConfig("original")));
    lose_response = lose_readback = true;
    EXPECT_EQ(EC_IO_ERROR, manager.CreateInstanceGroup(&ctx, Group(1)));
    unavailable = lose_readback = false;
    // Candidates may be removed independently, even while group publication is unconfirmed.
    EXPECT_EQ(EC_OK, manager.RemoveStorage(&ctx, "files"));
    ASSERT_EQ(EC_OK, manager.CreateInstanceGroup(&ctx, Group(1)));
    lose_response = lose_readback = true;
    EXPECT_EQ(EC_IO_ERROR, manager.RegisterInstance(&ctx, "group", "live", 16, {}, {}, {}, 0));
    unavailable = lose_readback = false;
    EXPECT_NE(EC_OK, manager.RemoveInstanceGroup(&ctx, "group"));
    ASSERT_EQ(EC_OK, manager.DoCleanup());
    ASSERT_EQ(EC_OK, manager.DoRecover());
    EXPECT_TRUE(manager.GetInstanceInfo(&ctx, "live"));
}

TEST_F(NacosBackendTest, UnconfirmedStorageDoesNotBlockGroupWrites) {
    RegistryManager manager(uri, std::make_shared<MetricsRegistry>());
    ASSERT_TRUE(manager.Init());
    ASSERT_EQ(EC_OK, manager.DoRecover());
    RequestContext ctx("independent");
    lose_response = lose_readback = true;
    EXPECT_EQ(EC_IO_ERROR, manager.AddStorage(&ctx, FileConfig("original")));
    unavailable = lose_readback = false;
    EXPECT_EQ(EC_OK, manager.CreateInstanceGroup(&ctx, Group(1)));
    EXPECT_EQ(EC_OK, manager.AddStorage(&ctx, FileConfig("original")));
    ASSERT_EQ(EC_OK, manager.DoCleanup());
    ASSERT_EQ(EC_OK, manager.DoRecover());
    EXPECT_TRUE(manager.GetInstanceGroupConfig("group"));
    ASSERT_TRUE(WaitForStorageOpens(*manager.data_storage_manager(), {"files"}));
    EXPECT_TRUE(manager.data_storage_manager()->GetDataStorageBackend("files"));
}

TEST_F(NacosBackendTest, ConcentratedMetadataCanRecoverAndShrinkAtLimit) {
    RegistryManager manager(uri, std::make_shared<MetricsRegistry>());
    ASSERT_TRUE(manager.Init());
    ASSERT_EQ(EC_OK, manager.DoRecover());
    RequestContext ctx("metadata");
    ASSERT_EQ(EC_OK, manager.AddStorage(&ctx, FileConfig("original")));
    ASSERT_EQ(EC_OK, manager.CreateInstanceGroup(&ctx, Group(1, "")));
    auto bytes = [&] {
        std::lock_guard guard(mutex);
        for (const auto &[name, row] : rows) {
            const auto &value = row.at("content");
            if (value.find("\"instance_group\"") != std::string::npos) {
                return value.size();
            }
        }
        return size_t{0};
    };
    ASSERT_GT(bytes(), 0u);
    std::string payload(102400 - bytes(), 'x');
    ASSERT_EQ(EC_OK, manager.UpdateInstanceGroup(&ctx, Group(2, payload), 1));
    ASSERT_EQ(102400u, bytes());
    const auto before = revision.load();
    EXPECT_EQ(EC_BADARGS, manager.UpdateInstanceGroup(&ctx, Group(3, payload + "x"), 2));
    EXPECT_EQ(before, revision.load());
    ASSERT_EQ(EC_OK, manager.DoCleanup());
    ASSERT_EQ(EC_OK, manager.DoRecover());
    ASSERT_TRUE(manager.GetInstanceGroupConfig("group"));
    EXPECT_EQ(payload, manager.GetInstanceGroupConfig("group")->user_data());
    ASSERT_EQ(EC_OK, manager.RemoveInstanceGroup(&ctx, "group"));
    EXPECT_EQ(0u, bytes());
    EXPECT_EQ(EC_OK, manager.CreateInstanceGroup(&ctx, Group(1)));
}

TEST_F(NacosBackendTest, FullBucketCanRetireMultipleInstancesAcrossRecovery) {
    auto check = [&](size_t limit) {
        SCOPED_TRACE(limit);
        RegistryManager manager(uri + std::to_string(limit), std::make_shared<MetricsRegistry>());
        ASSERT_TRUE(manager.Init());
        ASSERT_EQ(EC_OK, manager.DoRecover());
        RequestContext ctx("full");
        ASSERT_EQ(EC_OK, manager.AddStorage(&ctx, FileConfig("original")));
        ASSERT_EQ(EC_OK, manager.CreateInstanceGroup(&ctx, Group(1)));
        const auto key = "kvcm-8-ha" + std::to_string(limit) + "-registry-v1-4";
        auto size = [&] {
            std::lock_guard guard(mutex);
            return rows.at(key).at("content").size();
        };
        // i, y and I share a bucket. Pad the first detail to the exact serialized size.
        for (auto id : {"i", "y"}) {
            InstanceInfo info("quota", "group", id, 16, {}, {});
            ASSERT_EQ(EC_OK, manager.storage_->RegisterInstance("instance", id, info.ToJsonString()));
        }
        InstanceInfo padded("quota", "group", "i", 16, {}, {});
        padded.set_quota_group_name(std::string(5 + limit - size(), 'p'));
        ASSERT_EQ(EC_OK, manager.storage_->UpsertField("i", "i", padded.ToJsonString()));
        ASSERT_EQ(limit, size());
        ASSERT_EQ(EC_OK, manager.DoCleanup());
        ASSERT_EQ(EC_OK, manager.DoRecover());
        ASSERT_EQ(EC_OK, manager.BeginRemoveInstance(nullptr, "i"));
        if (limit == 102399) {
            ASSERT_EQ(EC_OK, manager.CompleteRemoveInstance("i"));
            ASSERT_EQ(EC_OK, manager.DoCleanup());
            ASSERT_EQ(EC_OK, manager.DoRecover());
            EXPECT_FALSE(manager.GetRemovingInstanceInfo("i"));
            return;
        }
        EXPECT_LE(size(), limit);
        ASSERT_EQ(EC_OK, manager.BeginRemoveInstance(nullptr, "y"));
        ASSERT_EQ(EC_OK, manager.DoCleanup());
        ASSERT_EQ(EC_OK, manager.DoRecover());
        ASSERT_EQ(2u, manager.ListRemovingInstanceInfos().size());
        fail_at = 1; // Failed retirement must leave the deletion intent durable.
        EXPECT_NE(EC_OK, manager.CompleteRemoveInstance("i"));
        ASSERT_EQ(EC_OK, manager.DoCleanup());
        ASSERT_EQ(EC_OK, manager.DoRecover());
        ASSERT_EQ(2u, manager.ListRemovingInstanceInfos().size());
        fail_at = 2; // Retired, but final marker deletion failed.
        EXPECT_NE(EC_OK, manager.CompleteRemoveInstance("i"));
        ASSERT_EQ(EC_OK, manager.DoCleanup());
        ASSERT_EQ(EC_OK, manager.DoRecover());
        EXPECT_FALSE(manager.GetRemovingInstanceInfo("i"));
        ASSERT_EQ(1u, manager.ListRemovingInstanceInfos().size());
        ASSERT_EQ(EC_OK, manager.CompleteRemoveInstance("y"));
        ASSERT_EQ(EC_OK, manager.DoCleanup());
        ASSERT_EQ(EC_OK, manager.DoRecover());
        EXPECT_TRUE(manager.ListRemovingInstanceInfos().empty());
        Fields fields;
        EXPECT_EQ(EC_NOENT, manager.storage_->Load("instance", fields));
        ASSERT_EQ(EC_OK, manager.storage_->RegisterInstance("instance", "I", "new"));
    };
    check(102400);
    check(102399);
}

TEST_F(NacosBackendTest, RejectsUnconditionalServer) {
    {
        std::lock_guard guard(mutex);
        enforce_cas = false;
    }
    EXPECT_FALSE(CoordinationBackendFactory::CreateAndInitCoordinationBackend(uri));
    NacosConfigClient client;
    EXPECT_EQ(EC_CONFIG_ERROR, client.Init(StandardUri(uri.substr(0, uri.find("&cluster_name="))), "other"));
}

TEST_F(NacosBackendTest, ReadOnlyClientSkipsProbeAndRejectsWrites) {
    const StandardUri endpoint(uri);
    NacosConfigClient reader(NacosConfigClient::Mode::ReadOnly);
    ASSERT_EQ(EC_OK, reader.Init(endpoint, "shared"));
    EXPECT_EQ(0, reads);
    EXPECT_EQ("shared-id.2fx", reader.DataId("id/x"));
    NacosConfigClient::Record row;
    EXPECT_EQ(EC_NOENT, reader.Read("id/x", row));
    EXPECT_EQ(EC_CONFIG_ERROR, reader.CompareExchange("id/x", "", "value"));
    EXPECT_EQ(0, posts);

    NacosConfigClient writer;
    ASSERT_EQ(EC_OK, writer.Init(endpoint, "shared"));
    ASSERT_EQ(EC_OK, writer.CompareExchange("id/x", "", "value"));
    ASSERT_EQ(EC_OK, reader.Read("id/x", row));
    EXPECT_EQ("value", row.content);
    EXPECT_FALSE(row.version.empty());
}

TEST_F(NacosBackendTest, ReadReturnsOptionalModifyTime) {
    NacosConfigClient reader(NacosConfigClient::Mode::ReadOnly);
    ASSERT_EQ(EC_OK, reader.Init(StandardUri(uri), "shared"));
    NacosConfigClient::Record row;
    auto check = [&](const std::string &extra, int64_t expected) {
        {
            std::lock_guard guard(mutex);
            read_detail = R"({"dataId":"shared-key","group":"test","content":"value",)"
                          R"("md5":"0123456789abcdef0123456789abcdef")" +
                          extra + "}";
        }
        ASSERT_EQ(EC_OK, reader.Read("key", row));
        EXPECT_EQ("value", row.content);
        EXPECT_EQ("0123456789abcdef0123456789abcdef", row.version);
        EXPECT_EQ(expected, row.modify_time_ms);
    };
    check(R"(,"modifyTime":1700000000123)", 1700000000123LL);
    check("", 0);
    check(R"(,"modifyTime":-1)", 0);
    check(R"(,"modifyTime":1.5)", 0);
    check(R"(,"modifyTime":"123")", 0);
}

TEST_F(NacosBackendTest, VersionsAndIsolation) {
    NacosConfigClient client;
    const StandardUri endpoint(uri.substr(0, uri.find("&cluster_name=")));
    EXPECT_EQ(EC_BADARGS, client.Init(StandardUri("nacos://localhost:8848"), "first"));
    EXPECT_EQ(EC_BADARGS, client.Init(endpoint, ""));
    ASSERT_EQ(EC_OK, client.Init(endpoint, "first"));
    NacosConfigClient::Record row;
    ASSERT_EQ(EC_NOENT, client.Read("id/x", row));
    ASSERT_EQ(EC_OK, client.CompareExchange("id/x", "", "a + b & %"));
    ASSERT_EQ(EC_OK, client.Read("id/x", row));
    EXPECT_EQ("a + b & %", row.content);
    EXPECT_EQ(EC_MISMATCH, client.CompareExchange("id/x", "", "duplicate"));
    const auto before = reads.load();
    EXPECT_EQ(EC_MISMATCH,
              client.CompareExchange("id/x", "", row.content, NacosConfigClient::Confirmation::ExactContent));
    EXPECT_EQ(before, reads.load()); // An explicit CAS conflict never needs confirmation.
    post_error = 500;
    unavailable = true;
    EXPECT_EQ(EC_MISMATCH, client.CompareExchange("id/x", "", row.content));
    unavailable = false;
    const auto first_version = row.version;
    ASSERT_FALSE(first_version.empty());
    EXPECT_EQ(EC_OK, client.CompareExchange("id/x", row.version, "second"));
    EXPECT_EQ(EC_MISMATCH, client.CompareExchange("id/x", row.version, "stale"));
    ASSERT_EQ(EC_OK, client.Read("id/x", row));
    EXPECT_EQ("second", row.content);
    EXPECT_NE(first_version, row.version);
    EXPECT_EQ(EC_NOENT, client.Read("id.2fx", row));
    EXPECT_EQ(EC_BADARGS, client.CompareExchange("id", "", std::string(102401, 'x')));
    EXPECT_TRUE(row.version.empty());
    {
        std::lock_guard guard(mutex);
        EXPECT_EQ(1u, rows.count("first-id.2fx"));
        EXPECT_EQ(1u, rows.count("first-cas-probe"));
    }
    ASSERT_EQ(EC_OK, client.Init(endpoint, "second"));
    EXPECT_EQ(EC_NOENT, client.Read("id/x", row));
}

TEST_F(NacosBackendTest, MasterPreservesEncodedDataIds) {
    EXPECT_FALSE(CoordinationBackendFactory::CreateAndInitCoordinationBackend(uri + "&unsupported=1"));
    auto backend = CoordinationBackendFactory::CreateAndInitCoordinationBackend(uri + "./");
    ASSERT_TRUE(backend);
    ASSERT_EQ(EC_OK, backend->CreateValue("id/x", "value"));
    auto other = CoordinationBackendFactory::CreateAndInitCoordinationBackend(uri + ".2e.2f");
    ASSERT_TRUE(other);
    std::string value;
    EXPECT_EQ(EC_NOENT, other->GetValue("id/x", value));
    std::lock_guard guard(mutex);
    EXPECT_EQ(1u, rows.count("kvcm-4-ha.2e.2f-cas-probe"));
    EXPECT_EQ(1u, rows.count("kvcm-4-ha.2e.2f-kv-id.2fx"));
}

class NacosAcquisitionTest : public NacosBackendTest, public testing::WithParamInterface<int> {
public:
    void SetUp() override {
        post_error = GetParam();
        NacosBackendTest::SetUp();
    }
};

INSTANTIATE_TEST_SUITE_P(LostReply, NacosAcquisitionTest, testing::Values(500, 503));

TEST_P(NacosAcquisitionTest, LostAcquisitionReplyConfirmsOneWriteWithinOriginalDeadline) {
    auto backend = MakeBackend();
    auto standby = MakeBackend();
    const auto initial_reads = reads.load();
    const auto initial_posts = posts.load();
    const auto start = now.load();
    response_delay = 400;
    lose_response = true;
    uint64_t epoch = 0;
    ASSERT_EQ(EC_OK, backend->UpdateEpochLease("key", "A", Action::Acquire, 30000, epoch));
    EXPECT_EQ(1u, epoch);
    EXPECT_EQ(initial_posts + 1, posts.load());
    EXPECT_EQ(initial_reads + 2, reads.load()); // Observe, then confirm once.
    auto lease = backend->BindLease("key");
    EXPECT_EQ(start + 30000, lease->Deadline());
    EXPECT_TRUE(lease->IsValid());
    uint64_t other = 0;
    EXPECT_EQ(EC_EXIST, standby->UpdateEpochLease("key", "B", Action::Acquire, 30000, other));
    now = start + 30000;
    EXPECT_FALSE(lease->IsValid());
}

TEST_P(NacosAcquisitionTest, UnconfirmedOrLateAcquisitionCannotGrantOwnership) {
    auto backend = MakeBackend();
    uint64_t epoch = 0;
    const auto initial_reads = reads.load();
    lose_response = lose_readback = true;
    EXPECT_EQ(EC_IO_ERROR, backend->UpdateEpochLease("unknown", "A", Action::Acquire, 30000, epoch));
    EXPECT_EQ(initial_reads + 2, reads.load());
    EXPECT_FALSE(backend->BindLease("unknown")->IsValid());
    unavailable = lose_readback = false;
    EXPECT_EQ(EC_EXIST, backend->UpdateEpochLease("unknown", "A", Action::Acquire, 30000, epoch));
    lose_response = true;
    response_delay = 30000;
    EXPECT_EQ(EC_NOENT, backend->UpdateEpochLease("late", "A", Action::Acquire, 30000, epoch));
    EXPECT_FALSE(backend->BindLease("late")->IsValid());
    EXPECT_EQ(0u, epoch);
}

TEST_P(NacosAcquisitionTest, ReadbackCannotConfirmAnotherAcquisitionWithSameOwnerAndEpoch) {
    auto a = MakeBackend();
    auto b = MakeBackend();
    hold_request = true;
    auto delayed = std::async(std::launch::async, [&] { return a->TryLock("key", "A", 30000); });
    ASSERT_EQ(std::future_status::ready, pending.get_future().wait_for(std::chrono::seconds(2)));
    ASSERT_EQ(EC_OK, b->TryLock("key", "A", 30000));
    unavailable = true; // The delayed POST fails before reaching CAS. Reads still see the winner.
    resume.set_value();
    EXPECT_EQ(GetParam() == 500 ? EC_EXIST : EC_IO_ERROR, delayed.get());
    EXPECT_FALSE(a->BindLease("key")->IsValid());
    EXPECT_TRUE(b->BindLease("key")->IsValid());
}

TEST_F(NacosBackendTest, SkippedPollAndFailedPublishCannotExtendLease) {
    auto backend = MakeBackend();
    LeaderElector elector(backend, "key", "owner", 30000, 100);
    elector.ConfigurePromotion([] { return true; });
    const auto wall = TimestampUtil::GetCurrentTimeUs();
    elector.DoWorkLoop(wall);
    elector.ReconcileState();
    ASSERT_GT(elector.ReadyEpoch(), 0u);
    const auto deadline = elector.GetLeaseExpirationTime();
    const auto writes = revision.load();

    now += 5999;
    elector.DoWorkLoop(wall + 5999000);
    EXPECT_EQ(writes, revision.load());
    EXPECT_EQ(deadline, elector.GetLeaseExpirationTime());
    now += 1;
    unavailable = true;
    elector.DoWorkLoop(wall + 6000000);
    EXPECT_TRUE(elector.IsLeader());
    EXPECT_EQ(deadline, elector.GetLeaseExpirationTime());
    unavailable = false;
    now += 999;
    elector.DoWorkLoop(wall + 6999000);
    EXPECT_EQ(writes, revision.load());
    EXPECT_EQ(deadline, elector.GetLeaseExpirationTime());
    now += 1;
    elector.DoWorkLoop(wall + 7000000);
    EXPECT_EQ(writes + 1, revision.load());
    EXPECT_EQ(deadline + 7000000, elector.GetLeaseExpirationTime());

    // Advance only the monotonic clock. No loop tick or wall-clock expiry.
    now += 30000;
    EXPECT_FALSE(elector.IsLeader());
    EXPECT_EQ(0u, elector.ReadyEpoch());
    EXPECT_FALSE(elector.DoCheckLeaseTimeout(wall));
    EXPECT_EQ(-1, elector.GetLeaseExpirationTime());
}

TEST_F(NacosBackendTest, LateSuccessCannotReviveExpiredLease) {
    for (int ttl : {6000, 10000, 30000}) {
        SCOPED_TRACE(ttl);
        auto backend = MakeBackend();
        const auto key = "key-" + std::to_string(ttl);
        uint64_t epoch = 0;
        response_delay = 0;
        ASSERT_EQ(EC_OK, backend->UpdateEpochLease(key, "owner", Action::Acquire, ttl, epoch));
        now += ttl / 5;
        response_delay = ttl - ttl / 5;
        const auto writes = revision.load();
        EXPECT_EQ(EC_NOENT, backend->RenewLock(key, "owner", ttl));
        EXPECT_EQ(writes + 1, revision.load());
        EXPECT_FALSE(backend->BindLease(key)->IsValid());
        EXPECT_EQ(EC_NOENT, backend->RenewLock(key, "owner", ttl));
    }
}

TEST_F(NacosBackendTest, ReaderRechecksDeadlineAfterConcurrentRenewal) {
    std::atomic<bool> pause{false};
    std::promise<void> sampled;
    std::promise<void> resume_reader;
    CoordinationNacosBackend backend([&] {
        if (pause.exchange(false)) {
            sampled.set_value();
            resume_reader.get_future().wait_for(std::chrono::seconds(5));
        }
        return now.load();
    });
    ASSERT_EQ(EC_OK, backend.Init(StandardUri(uri)));
    ASSERT_EQ(EC_OK, backend.TryLock("key", "owner", 30000));
    now += 29000;
    pause = true;
    auto reader = std::async(std::launch::async, [&] { return backend.BindLease("key")->IsValid(); });
    ASSERT_EQ(std::future_status::ready, sampled.get_future().wait_for(std::chrono::seconds(2)));
    ASSERT_EQ(EC_OK, backend.RenewLock("key", "owner", 30000));
    now += 1000; // Only the deadline sampled by the reader has expired.
    resume_reader.set_value();
    EXPECT_TRUE(reader.get());
    now += 29000;
    EXPECT_FALSE(backend.BindLease("key")->IsValid());
}

TEST_F(NacosBackendTest, ReadersRejectExpiryWhileRenewalIsInFlight) {
    auto backend = MakeBackend();
    ASSERT_EQ(EC_OK, backend->TryLock("a", "owner", 30000));
    ASSERT_EQ(EC_OK, backend->TryLock("b", "owner", 60000));
    auto a = backend->BindLease("a");
    auto b = backend->BindLease("b");
    auto missing = backend->BindLease("missing");
    now += 29000;
    hold_response = true;
    auto renewal = std::async(std::launch::async, [&] { return backend->RenewLock("a", "owner", 30000); });
    ASSERT_EQ(std::future_status::ready, committed.get_future().wait_for(std::chrono::seconds(2)));
    now += 1000;
    auto readers = std::async(std::launch::async, [&] { return !a->IsValid() && b->IsValid() && !missing->IsValid(); });
    EXPECT_EQ(std::future_status::ready, readers.wait_for(std::chrono::seconds(1)));
    resume.set_value();
    EXPECT_TRUE(readers.get());
    EXPECT_EQ(EC_NOENT, renewal.get());
    EXPECT_FALSE(a->IsValid());
    EXPECT_TRUE(b->IsValid());
}

TEST_F(NacosBackendTest, ConcurrentReadersAndIndependentEpochs) {
    auto backend = MakeBackend();
    uint64_t first = 0, second = 0;
    ASSERT_EQ(EC_OK, backend->UpdateEpochLease("a", "owner", Action::Acquire, 30000, first));
    auto a = backend->BindLease("a");
    auto b = backend->BindLease("b");
    auto missing = backend->BindLease("missing");
    std::atomic<bool> done{false};
    std::atomic<int> ready{0};
    std::atomic<int> errors{0};
    std::vector<std::thread> readers;
    for (int i = 0; i < 4; ++i) {
        readers.emplace_back([&] {
            ++ready;
            while (!done.load()) {
                if (!a->IsValid() || missing->IsValid()) {
                    ++errors;
                }
                std::this_thread::yield();
            }
        });
    }
    while (ready.load() != 4) {
        std::this_thread::yield();
    }
    EXPECT_EQ(EC_OK, backend->TryLock("b", "owner", 20000));
    for (int i = 0; i < 8; ++i) {
        now += 6000;
        EXPECT_EQ(EC_OK, backend->RenewLock("a", "owner", 30000));
    }
    done = true;
    for (auto &reader : readers) {
        reader.join();
    }
    EXPECT_EQ(0, errors.load());
    EXPECT_FALSE(b->IsValid());
    EXPECT_TRUE(a->IsValid());
    const LeaseTerm previous(a);
    ASSERT_TRUE(previous.IsValid());
    ASSERT_EQ(EC_OK, backend->Unlock("a", "owner"));
    EXPECT_FALSE(a->IsValid());
    ASSERT_EQ(EC_OK, backend->UpdateEpochLease("a", "owner", Action::Acquire, 30000, second));
    ASSERT_GT(second, first);
    EXPECT_FALSE(previous.IsValid());
    EXPECT_TRUE(LeaseTerm(a).IsValid());
    EXPECT_EQ(EC_MISMATCH, backend->UpdateEpochLease("a", "owner", Action::Renew, 30000, first));
    EXPECT_EQ(EC_MISMATCH, backend->UpdateEpochLease("a", "owner", Action::Release, 0, first));
    EXPECT_TRUE(a->IsValid());
    EXPECT_FALSE(b->IsValid());
}

TEST_F(NacosBackendTest, RejectedCasRevokesLeadership) {
    auto backend = MakeBackend();
    LeaderElector elector(backend, "key", "owner", 30000, 100);
    elector.ConfigurePromotion([] { return true; });
    elector.WorkLoop();
    elector.ReconcileState();
    ASSERT_TRUE(elector.IsLeader());
    reject_write = true;
    now += 6000;
    elector.WorkLoop();
    EXPECT_FALSE(backend->BindLease("key")->IsValid());
    EXPECT_FALSE(elector.IsLeader());
    EXPECT_EQ(0u, elector.ReadyEpoch());
    EXPECT_EQ(-1, elector.GetLeaseExpirationTime());
}

TEST_F(NacosBackendTest, FailoverAndRelease) {
    auto a = MakeBackend();
    auto b = MakeBackend();
    EXPECT_EQ(EC_OK, a->CreateValue("columns", "2"));
    EXPECT_EQ(EC_EXIST, b->CreateValue("columns", "3"));
    std::string value;
    ASSERT_EQ(EC_OK, b->GetValue("columns", value));
    EXPECT_EQ("2", value);
    uint64_t first = 0, second = 0;
    ASSERT_EQ(EC_OK, a->SetValue("_TAIR_KVCM_NODE_INFO_a", "endpoint"));
    ASSERT_EQ(EC_OK, a->UpdateEpochLease("key", "a", Action::Acquire, 5000, first));
    int64_t expiration = 0;
    ASSERT_EQ(EC_OK, b->GetLockHolder("key", value, expiration));
    EXPECT_EQ("a", value);
    ASSERT_EQ(EC_OK, b->GetValue("_TAIR_KVCM_NODE_INFO_a", value));
    EXPECT_EQ("endpoint", value);
    ASSERT_EQ(EC_EXIST, b->UpdateEpochLease("key", "b", Action::Acquire, 5000, second));
    EXPECT_EQ(EC_PARTIAL_OK, b->GetLockHolder("key", value, expiration));
    now += 1000;
    ASSERT_EQ(EC_OK, a->UpdateEpochLease("key", "a", Action::Renew, 50, first));
    ASSERT_EQ(EC_OK, b->GetLockHolder("key", value, expiration));
    now += 80;
    EXPECT_EQ(EC_NOENT, a->RenewLock("key", "a", 5000));
    ASSERT_EQ(EC_OK, b->UpdateEpochLease("key", "b", Action::Acquire, 5000, second));
    EXPECT_GT(second, first);
    EXPECT_EQ(EC_MISMATCH, a->UpdateEpochLease("key", "a", Action::Release, 0, first));
    EXPECT_EQ(EC_MISMATCH, b->UpdateEpochLease("key", "b", Action::Renew, 5000, first));
    ASSERT_EQ(EC_OK, b->Unlock("key", "b"));
    ASSERT_EQ(EC_OK, a->UpdateEpochLease("key", "a", Action::Acquire, 5000, first));
    EXPECT_GT(first, second);
}

TEST_F(NacosBackendTest, LostAcknowledgementCannotOverwriteRegistration) {
    auto a = MakeRegistry();
    ASSERT_TRUE(a);
    ASSERT_EQ(EC_OK, a->LoadAll({}, snapshot));
    lose_response = true;
    EXPECT_EQ(EC_OK, a->RegisterInstance("instance", "one", "original"));

    // The second commit cannot be confirmed until a later client retry.
    lose_readback = true;
    lose_response = true;
    EXPECT_EQ(EC_IO_ERROR, a->RegisterInstance("instance", "two", "original"));
    unavailable = false;
    auto before = revision.load();
    for (const auto *id : {"one", "two"}) {
        EXPECT_EQ(EC_DUPLICATE_ENTITY, a->RegisterInstance("instance", id, "different"));
        EXPECT_EQ(EC_OK, a->RegisterInstance("instance", id, "original"));
    }
    EXPECT_EQ(before, revision.load());
    auto b = MakeRegistry();
    ASSERT_TRUE(b);
    ASSERT_EQ(EC_OK, b->LoadAll({}, snapshot));
    Fields out;
    ASSERT_EQ(EC_OK, b->Load("instance", out));
    EXPECT_EQ((Fields{{"one", "one"}, {"two", "two"}}), out);
    for (const auto *id : {"one", "two"}) {
        ASSERT_EQ(EC_OK, b->Load(id, out));
        EXPECT_EQ("original", out.at(id));
    }
    EXPECT_EQ(EC_MISMATCH, a->RegisterInstance("instance", "two", "original"));
}

TEST_F(NacosBackendTest, InFlightRegistrationCannotOverwriteNewWriter) {
    auto old = MakeRegistry();
    auto next = MakeRegistry();
    ASSERT_TRUE(old && next);
    ASSERT_EQ(EC_OK, old->LoadAll({}, snapshot));
    hold_request = true;
    auto delayed = std::async(std::launch::async, [&] { return old->RegisterInstance("instance", "abc", "old"); });
    ASSERT_EQ(std::future_status::ready, pending.get_future().wait_for(std::chrono::seconds(2)));
    ASSERT_EQ(EC_OK, next->LoadAll({}, snapshot));
    ASSERT_EQ(EC_OK, next->RegisterInstance("instance", "abc", "new"));
    resume.set_value();
    EXPECT_EQ(EC_MISMATCH, delayed.get());
    Fields out;
    ASSERT_EQ(EC_OK, next->Load("abc", out));
    EXPECT_EQ("new", out.at("abc"));
}

TEST_F(NacosBackendTest, RecoversIndexAndDetailsInOnePass) {
    auto backend = MakeRegistry();
    ASSERT_TRUE(backend);
    ASSERT_EQ(EC_OK, backend->LoadAll({}, snapshot));
    Fields expected;
    for (int i = 0; i < 40; ++i) {
        auto id = "test-" + std::to_string(i);
        expected[id] = "detail-" + id;
        ASSERT_EQ(EC_OK, backend->RegisterInstance("instance", id, expected[id]));
    }
    reads = 0;
    ASSERT_EQ(EC_OK, backend->LoadAll({}, snapshot));
    EXPECT_EQ(17, reads.load()); // One layout read plus sixteen claims, including all details.
    EXPECT_EQ(expected, snapshot.instances);
    ASSERT_EQ(EC_OK, backend->DeleteField("test-0", "test-0"));
    EXPECT_EQ(EC_CONFIG_ERROR, backend->LoadAll({}, snapshot));
    ASSERT_EQ(EC_OK, backend->UpsertField("instance", "test-0", "test-0:retired"));
    EXPECT_EQ(EC_OK, backend->LoadAll({}, snapshot));
    EXPECT_EQ(39u, snapshot.instances.size());
    EXPECT_EQ(std::vector<std::string>{"test-0"}, snapshot.retired);
}

TEST_F(NacosBackendTest, RecoveryFencesPreviousWriterAndRejectsPartialState) {
    auto a = MakeRegistry();
    auto b = MakeRegistry();
    ASSERT_TRUE(a && b);
    ASSERT_EQ(EC_OK, a->LoadAll({}, snapshot));
    const Fields storage{{"nfs", "path + /?x=1&y=2"}};
    ASSERT_EQ(EC_OK, a->Save("storage", storage));
    ASSERT_EQ(EC_BADARGS, a->RegisterInstance("instance", "storage", "details"));
    ASSERT_EQ(EC_BADARGS, a->RegisterInstance("instance", "too-big", std::string(102400, 'x')));
    ASSERT_EQ(EC_OK, a->RegisterInstance("instance", "abc", "details"));
    auto lease = std::make_shared<Lease>([this] { return now.load(); });
    lease->Grant(1, now + 1000);
    ASSERT_EQ(EC_OK, b->LoadAll(LeaseTerm(lease), snapshot));
    EXPECT_EQ(EC_MISMATCH, a->Delete("storage"));
    Fields out;
    ASSERT_EQ(EC_OK, b->Load("storage", out));
    EXPECT_EQ(storage, out);
    ASSERT_EQ(EC_OK, b->Load("instance", out));
    EXPECT_EQ(1u, out.size());
    EXPECT_EQ("abc", out.at("abc"));
    EXPECT_EQ(EC_NOENT, b->Load("too-big", out));
    ASSERT_EQ(EC_OK, b->Load("abc", out));
    EXPECT_EQ("details", out.at("abc"));
    ASSERT_EQ(EC_OK, b->DeleteField("instance", "abc"));
    EXPECT_EQ(EC_NOENT, b->Load("instance", out));
    lease->Revoke();
    EXPECT_EQ(EC_MISMATCH, b->Delete("storage"));
    lease->Grant(2, now + 1000);
    EXPECT_EQ(EC_MISMATCH, b->Delete("storage"));
    EXPECT_EQ(EC_MISMATCH, b->Load("storage", out));
    {
        std::lock_guard guard(mutex);
        ASSERT_EQ(1u, rows.erase("kvcm-2-ha-registry-v1-0"));
    }
    EXPECT_NE(EC_OK, a->LoadAll({}, snapshot));
}

TEST_F(NacosBackendTest, UnpublishedBootstrapCanResumeInANewLeaseButNeverAfterReady) {
    auto a = MakeBackend();
    auto b = MakeBackend();
    uint64_t term = 0;
    ASSERT_EQ(EC_OK, a->UpdateEpochLease("column", "A", Action::Acquire, 10000, term));
    ASSERT_EQ(EC_OK, a->ClaimEpochBootstrap("column", "A", term, "base"));
    ASSERT_EQ(EC_OK, a->Unlock("column", "A"));
    ASSERT_EQ(EC_OK, b->UpdateEpochLease("column", "B", Action::Acquire, 10000, term));
    EXPECT_EQ(EC_MISMATCH, b->ClaimEpochBootstrap("column", "B", term, "other"));
    ASSERT_EQ(EC_OK, b->ClaimEpochBootstrap("column", "B", term, "base"));
    ASSERT_EQ(EC_OK, b->PublishEpochReady("column", "B", term, "b\nbase"));
    ASSERT_EQ(EC_OK, b->Unlock("column", "B"));
    ASSERT_EQ(EC_OK, a->UpdateEpochLease("column", "A", Action::Acquire, 10000, term));
    EXPECT_EQ(EC_MISMATCH, a->ClaimEpochBootstrap("column", "A", term, "base"));
}

TEST_F(NacosBackendTest, OnlyTemporaryUnavailabilityOfLiveReadyIsReportedAsTimeout) {
    auto backend = MakeBackend();
    std::string owner, payload;
    uint64_t epoch = 0;
    EXPECT_EQ(EC_NOENT, backend->GetEpochReady("column", owner, epoch, payload));
    for (int status : {408, 429, 500, 502, 503, 504}) {
        read_status = status;
        fail_read = true;
        EXPECT_EQ(EC_TIMEOUT, backend->GetEpochReady("column", owner, epoch, payload)) << status;
        fail_read = true;
        EXPECT_EQ(EC_IO_ERROR, backend->GetLastEpochReady("column", owner, epoch, payload)) << status;
    }
    for (int status : {400, 401, 403, 404, 409, 501}) {
        read_status = status;
        fail_read = true;
        EXPECT_EQ(EC_IO_ERROR, backend->GetEpochReady("column", owner, epoch, payload)) << status;
    }
    {
        std::lock_guard guard(mutex);
        read_detail = "invalid";
    }
    EXPECT_EQ(EC_IO_ERROR, backend->GetEpochReady("column", owner, epoch, payload));
    server.stop();
    worker.join();
    EXPECT_EQ(EC_TIMEOUT, backend->GetEpochReady("column", owner, epoch, payload));
    EXPECT_EQ(EC_IO_ERROR, backend->GetLastEpochReady("column", owner, epoch, payload));
}

TEST_F(NacosBackendTest, OnlyRenewalExtendsObservationAndHistorySurvivesRelease) {
    auto a = MakeBackend();
    auto b = MakeBackend();
    uint64_t term = 0;
    ASSERT_EQ(EC_OK, a->UpdateEpochLease("column", "A", Action::Acquire, 10000, term));
    ASSERT_EQ(EC_OK, a->ClaimEpochBootstrap("column", "A", term, "base"));
    EXPECT_EQ(EC_MISMATCH, a->ClaimEpochBootstrap("column", "A", term, "another"));
    ASSERT_EQ(EC_OK, b->ValidateEpochLease("column", "A", term));
    std::string owner, payload, standby;
    uint64_t observed = 0;
    int64_t ttl = 0;
    ASSERT_EQ(EC_NOENT, b->GetEpochReady("column", owner, observed, payload));
    now += 2000;
    lose_response = true;
    ASSERT_EQ(EC_OK, a->PublishEpochReady("column", "A", term, "a\nbase"));
    ASSERT_EQ(EC_OK, a->SelectEpochStandby("column", "A", term, "copy-B"));
    ASSERT_EQ(EC_OK, b->GetEpochReady("column", owner, observed, payload, &ttl, &standby));
    EXPECT_EQ(9000, ttl);
    EXPECT_EQ("copy-B", standby);
    ASSERT_EQ(EC_OK, a->UpdateEpochLease("column", "A", Action::Renew, 10000, term));
    ASSERT_EQ(EC_OK, b->GetEpochReady("column", owner, observed, payload, &ttl, &standby));
    EXPECT_EQ(11000, ttl);
    EXPECT_EQ("copy-B", standby);
    EXPECT_EQ(EC_MISMATCH, a->PublishEpochReady("column", "A", term, "changed"));
    ASSERT_EQ(EC_OK, a->Unlock("column", "A"));
    EXPECT_EQ(EC_NOENT, b->GetEpochReady("column", owner, observed, payload));
    ASSERT_EQ(EC_OK, b->GetLastEpochReady("column", owner, observed, payload, &standby));
    EXPECT_EQ("A", owner);
    EXPECT_EQ(term, observed);
    EXPECT_EQ("a\nbase", payload);
    EXPECT_EQ("copy-B", standby);
    ASSERT_EQ(EC_OK, b->UpdateEpochLease("column", "B", Action::Acquire, 10000, term));
    EXPECT_EQ(EC_MISMATCH, b->ClaimEpochBootstrap("column", "B", term, "base"));
    ASSERT_EQ(EC_OK, b->PublishEpochReady("column", "B", term, "b\nbase"));
    ASSERT_EQ(EC_OK, b->GetEpochReady("column", owner, observed, payload, &ttl, &standby));
    EXPECT_TRUE(standby.empty());
}

TEST_F(NacosBackendTest, RestartReleaseRequiresThePreviousOwnerAndEpochButNoLocalLease) {
    auto a = MakeBackend();
    auto restarted = MakeBackend();
    auto b = MakeBackend();
    uint64_t first = 0, next = 0;
    ASSERT_EQ(EC_OK, a->UpdateEpochLease("key", "A", Action::Acquire, 30000, first));
    ASSERT_EQ(EC_EXIST, b->UpdateEpochLease("key", "B", Action::Acquire, 30000, next));
    EXPECT_EQ(EC_MISMATCH, restarted->UpdateEpochLease("key", "A", Action::Release, 0, first));
    EXPECT_EQ(EC_MISMATCH, restarted->ReleaseRestartedEpochLease("key", "other", first));
    EXPECT_EQ(EC_MISMATCH, restarted->ReleaseRestartedEpochLease("key", "A", first + 1));
    EXPECT_EQ(EC_MISMATCH, a->ReleaseRestartedEpochLease("key", "A", first));
    ASSERT_EQ(EC_OK, restarted->ReleaseRestartedEpochLease("key", "A", first));
    EXPECT_FALSE(restarted->BindLease("key")->IsValid());
    ASSERT_EQ(EC_OK, b->UpdateEpochLease("key", "B", Action::Acquire, 30000, next));
    EXPECT_GT(next, first);
    EXPECT_EQ(EC_MISMATCH, restarted->ReleaseRestartedEpochLease("key", "A", first));
    EXPECT_EQ(EC_OK, b->ValidateEpochLease("key", "B", next));
}

TEST_F(NacosBackendTest, DelayedRestartReleaseCannotEraseNextTerm) {
    auto a = MakeBackend();
    auto restarted = MakeBackend();
    auto b = MakeBackend();
    uint64_t first = 0, next = 0;
    ASSERT_EQ(EC_OK, a->UpdateEpochLease("key", "A", Action::Acquire, 1000, first));
    ASSERT_EQ(EC_OK, b->ValidateEpochLease("key", "A", first));
    hold_request = true;
    auto late = std::async(std::launch::async, [&] { return restarted->ReleaseRestartedEpochLease("key", "A", first); });
    EXPECT_EQ(std::future_status::ready, pending.get_future().wait_for(std::chrono::seconds(2)));
    now += 1101;
    EXPECT_EQ(EC_OK, b->UpdateEpochLease("key", "B", Action::Acquire, 1000, next));
    ReleaseDelayedWrite();
    EXPECT_EQ(EC_MISMATCH, late.get());
    EXPECT_EQ(EC_OK, restarted->ValidateEpochLease("key", "B", next));
}

TEST_F(NacosBackendTest, RestartedObserverWaitsAFullWindowAndRejectsRegressions) {
    auto a = MakeBackend();
    uint64_t epoch = 0;
    ASSERT_EQ(EC_OK, a->UpdateEpochLease("key", "A", Action::Acquire, 10000, epoch));
    now += 9999;
    auto restarted = MakeBackend();
    uint64_t next = 0;
    EXPECT_EQ(EC_EXIST, restarted->UpdateEpochLease("key", "B", Action::Acquire, 10000, next));
    now += 10999;
    EXPECT_EQ(EC_EXIST, restarted->UpdateEpochLease("key", "B", Action::Acquire, 10000, next));
    ++now;
    ASSERT_EQ(EC_OK, restarted->UpdateEpochLease("key", "B", Action::Acquire, 10000, next));
    EXPECT_GT(next, epoch);
    {
        std::lock_guard guard(mutex);
        rows.at("kvcm-2-ha-lease-key")["content"] =
            R"({"owner":"A","endpoint":"","epoch":1,"sequence":1,"ttl_ms":10000})";
    }
    EXPECT_EQ(EC_IO_ERROR, restarted->ValidateEpochLease("key", "A", epoch));
    {
        std::lock_guard guard(mutex);
        rows.erase("kvcm-2-ha-lease-key");
    }
    EXPECT_EQ(EC_IO_ERROR, restarted->UpdateEpochLease("key", "B", Action::Acquire, 10000, next));
}

TEST_F(NacosBackendTest, LateReadyWithoutCompetitorDoesNotRenewExpiredAuthority) {
    auto a = MakeBackend();
    auto b = MakeBackend();
    uint64_t epoch = 0;
    ASSERT_EQ(EC_OK, a->UpdateEpochLease("key", "A", Action::Acquire, 1000, epoch));
    ASSERT_EQ(EC_OK, b->ValidateEpochLease("key", "A", epoch));
    response_delay = 1101;
    EXPECT_EQ(EC_NOENT, a->PublishEpochReady("key", "A", epoch, "history"));
    response_delay = 0;
    EXPECT_FALSE(a->BindLease("key")->IsValid());
    std::string owner, payload;
    uint64_t seen = 0;
    EXPECT_EQ(EC_NOENT, b->GetEpochReady("key", owner, seen, payload));
    EXPECT_EQ(EC_OK, b->UpdateEpochLease("key", "B", Action::Acquire, 1000, seen));
    EXPECT_GT(seen, epoch);
}

TEST_F(NacosBackendTest, LateReadyCannotOverwriteNewTerm) {
    auto a = MakeBackend();
    auto b = MakeBackend();
    uint64_t first = 0, second = 0;
    ASSERT_EQ(EC_OK, a->UpdateEpochLease("key", "A", Action::Acquire, 1000, first));
    ASSERT_EQ(EC_OK, b->ValidateEpochLease("key", "A", first));
    hold_request = true;
    auto late = std::async(std::launch::async, [&] { return a->PublishEpochReady("key", "A", first, "old"); });
    ASSERT_EQ(std::future_status::ready, pending.get_future().wait_for(std::chrono::seconds(2)));
    now += 1101;
    ASSERT_EQ(EC_OK, b->UpdateEpochLease("key", "B", Action::Acquire, 1000, second));
    ASSERT_EQ(EC_OK, b->PublishEpochReady("key", "B", second, "new"));
    ReleaseDelayedWrite();
    EXPECT_NE(EC_OK, late.get());
    std::string owner, payload;
    uint64_t epoch = 0;
    ASSERT_EQ(EC_OK, a->GetEpochReady("key", owner, epoch, payload));
    EXPECT_EQ("B", owner);
    EXPECT_EQ(second, epoch);
    EXPECT_EQ("new", payload);
    EXPECT_EQ(EC_MISMATCH, a->ValidateEpochLease("key", "A", first));
}

TEST_F(NacosBackendTest, MultiStandbyPollsAtExpiryAndBoundsTheWaitForMissingVotes) {
    auto a = MakeBackend();
    auto b = MakeBackend();
    const CoordinationBackend::ReplicaMember member_b{"B", "copy-b", "rev-b"};
    const CoordinationBackend::ReplicaMember member_c{"C", "copy-c", "rev-c"};
    uint64_t term = 0;
    ASSERT_EQ(EC_OK, a->UpdateEpochLease("key", "A", Action::Acquire, 1000, term));
    ASSERT_EQ(EC_OK, a->ClaimEpochBootstrap("key", "A", term, "base"));
    ASSERT_EQ(EC_OK, a->PublishReplicaReady("key", "A", term, "a\nbase", "base", "group", {}));
    ASSERT_EQ(EC_OK, a->UpdateReplicaMember("key", "A", term, "group", 1, "", member_b));
    ASSERT_EQ(EC_OK, a->UpdateReplicaMember("key", "A", term, "group", 2, "", member_c));
    std::string owner;
    int64_t expiration = 0;
    ASSERT_EQ(EC_OK, b->GetLockHolder("key", owner, expiration));
    now += 1099;
    ASSERT_EQ(EC_OK, b->GetLockHolder("key", owner, expiration));
    ++now;
    ASSERT_EQ(EC_NOENT, b->GetLockHolder("key", owner, expiration));
    now += 100;
    ASSERT_EQ(EC_NOENT, b->GetLockHolder("key", owner, expiration));
    bool preferred = true;
    ASSERT_EQ(EC_OK, b->PreferReplicaCandidate("key", term, 1, member_b, 97, 200, preferred));
    EXPECT_FALSE(preferred);
    now += 200;
    ASSERT_EQ(EC_OK, b->PreferReplicaCandidate("key", term, 1, member_b, 97, 200, preferred));
    EXPECT_FALSE(preferred);
    now += 200;
    ASSERT_EQ(EC_OK, b->PreferReplicaCandidate("key", term, 1, member_b, 97, 200, preferred));
    EXPECT_TRUE(preferred);
}

TEST_F(NacosBackendTest, CandidateScoresAreAdvisoryAndFallbackSurvivesSuccessiveTerms) {
    using Backend = CoordinationBackend;
    auto a = MakeBackend();
    auto b = MakeBackend();
    auto c = MakeBackend();
    auto d = MakeBackend();
    const Backend::ReplicaMember member_b{"B", "copy-b", "rev-b"};
    const Backend::ReplicaMember member_c{"C", "copy-c", "rev-c"};
    const Backend::ReplicaMember member_d{"D", "copy-d", "rev-d"};
    uint64_t term = 0;
    ASSERT_EQ(EC_OK, a->UpdateEpochLease("key", "A", Action::Acquire, 10000, term));
    ASSERT_EQ(EC_OK, a->ClaimEpochBootstrap("key", "A", term, "base"));
    ASSERT_EQ(EC_OK, a->PublishReplicaReady("key", "A", term, "a\nbase", "base", "group", {}));
    ASSERT_EQ(EC_OK, a->UpdateReplicaMember("key", "A", term, "group", 1, "", member_b));
    ASSERT_EQ(EC_OK, a->UpdateReplicaMember("key", "A", term, "group", 2, "", member_c));
    ASSERT_EQ(EC_OK, a->UpdateReplicaMember("key", "A", term, "group", 3, "", member_d));
    ASSERT_EQ(EC_OK, a->Unlock("key", "A"));
    bool preferred = true;
    ASSERT_EQ(EC_OK, d->PreferReplicaCandidate("key", term, 3, member_d, 97, 200, preferred));
    EXPECT_FALSE(preferred);
    ASSERT_EQ(EC_OK, c->PreferReplicaCandidate("key", term, 2, member_c, 99, 200, preferred));
    EXPECT_FALSE(preferred);
    ASSERT_EQ(EC_OK, b->PreferReplicaCandidate("key", term, 1, member_b, 100, 200, preferred));
    EXPECT_TRUE(preferred);
    ASSERT_EQ(EC_OK, c->PreferReplicaCandidate("key", term, 2, member_c, 99, 200, preferred));
    EXPECT_FALSE(preferred);
    now += 601;
    ASSERT_EQ(EC_OK, c->PreferReplicaCandidate("key", term, 2, member_c, 99, 200, preferred));
    EXPECT_TRUE(preferred);
    ASSERT_EQ(EC_OK, b->UpdateEpochLease("key", "B", Action::Acquire, 10000, term));
    ASSERT_EQ(
        EC_OK,
        b->PublishReplicaReady("key", "B", term, "b\nbase", "base", "group", {1, 1, "copy-b", "rev-b", "", "", "100"}));
    Backend::ReplicaReady observed;
    ASSERT_EQ(EC_OK, c->GetReplicaReady("key", true, observed));
    ASSERT_TRUE(observed.fallback);
    EXPECT_EQ("copy-c", observed.fallback->members[2].copy_id);
    EXPECT_EQ("a", observed.fallback->origins[2].history);
    ASSERT_EQ(EC_OK, b->Unlock("key", "B"));
    // Both remaining candidates still hold A's copies. Rank their current progress, not B's barrier.
    ASSERT_EQ(EC_OK, d->PreferReplicaCandidate("key", term, 3, member_d, 97, 200, preferred));
    EXPECT_FALSE(preferred);
    EXPECT_EQ(EC_MISMATCH, c->PreferReplicaCandidate("key", term, 2, {"C", "copy-c", "stale"}, 100, 200, preferred));
    ASSERT_EQ(EC_OK, c->PreferReplicaCandidate("key", term, 2, member_c, 99, 200, preferred));
    EXPECT_TRUE(preferred);
    ASSERT_EQ(EC_OK, d->PreferReplicaCandidate("key", term, 3, member_d, 97, 200, preferred));
    EXPECT_FALSE(preferred);
    ASSERT_EQ(EC_OK, c->UpdateEpochLease("key", "C", Action::Acquire, 10000, term));
    ASSERT_EQ(EC_OK,
              c->PublishReplicaReady(
                  "key", "C", term, "c\nbase", "base", "group", {2, 2, "copy-c", "rev-c", "", "", "99", true}));
    ASSERT_EQ(EC_OK, a->GetReplicaReady("key", true, observed));
    EXPECT_EQ("C", observed.owner);
    ASSERT_TRUE(observed.fallback);
    EXPECT_EQ("copy-d", observed.fallback->members[3].copy_id);
    EXPECT_EQ("a", observed.fallback->origins[3].history);
    EXPECT_EQ(3u, observed.epoch);
    EXPECT_GT(observed.remaining_ttl_ms, 0);
    EXPECT_NE(EC_OK, a->UpdateReplicaMember("key", "A", 1, "group", 1, "rev-b", {"", "", "r2"}));
}

TEST_F(NacosBackendTest, ExpiredHandoffIsClearedOnlyDuringVacancy) {
    auto a = MakeBackend();
    auto observer = MakeBackend();
    const CoordinationBackend::ReplicaMember b{"B", "copy-b", "rev-b"};
    uint64_t term = 0;
    ASSERT_EQ(EC_OK, a->UpdateEpochLease("key", "A", Action::Acquire, 10000, term));
    ASSERT_EQ(EC_OK, a->ClaimEpochBootstrap("key", "A", term, "base"));
    ASSERT_EQ(EC_OK, a->PublishReplicaReady("key", "A", term, "a\nbase", "base", "group", {}));
    ASSERT_EQ(EC_OK, a->UpdateReplicaMember("key", "A", term, "group", 1, "", b));
    const std::string too_large(98 * 1024, 'x');
    EXPECT_EQ(EC_BADARGS, a->PinReplicaHandoff("key", "A", term, "group", 0, {1, "big", too_large, 500}, b));
    ASSERT_EQ(EC_OK, a->PinReplicaHandoff("key", "A", term, "group", 0, {1, "pin", "pos", 500}, b));
    CoordinationBackend::ReplicaReady ready;
    ASSERT_EQ(EC_OK, observer->GetReplicaReady("key", true, ready));
    ASSERT_TRUE(ready.handoff);
    now += 1000;
    ASSERT_EQ(EC_OK, observer->GetReplicaReady("key", true, ready));
    ASSERT_TRUE(ready.handoff);
    ASSERT_EQ(EC_OK, a->Unlock("key", "A"));
    ASSERT_EQ(EC_OK, observer->GetReplicaReady("key", false, ready));
    EXPECT_EQ(0, ready.remaining_ttl_ms);
    ASSERT_TRUE(ready.handoff);
    now += 501;
    ASSERT_EQ(EC_OK, observer->GetReplicaReady("key", false, ready));
    EXPECT_FALSE(ready.handoff);
    EXPECT_EQ(2u, ready.handoff_version);
    EXPECT_EQ(EC_NOENT, observer->GetReplicaReady("key", true, ready));
}

} // namespace
} // namespace kv_cache_manager
