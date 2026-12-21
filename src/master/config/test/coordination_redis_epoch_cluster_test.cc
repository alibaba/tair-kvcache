#include <chrono>
#include <cstdlib>
#include <thread>

#include "src/master/common/redis_client_ext.h"
#include "src/master/common/unittest.h"
#include "src/master/config/coordination_redis_backend.h"
#include "src/master/config/registry_redis_backend.h"

namespace kv_cache_manager {

class CoordinationRedisEpochClusterTest : public TESTBASE {
protected:
    void SetUp() override {
        const char *uri = std::getenv("KVCM_EPOCH_CLUSTER_URI");
        ASSERT_NE(nullptr, uri);
        uri_ = uri;
    }
    std::string uri_;
};

TEST_F(CoordinationRedisEpochClusterTest, EpochLeaseUsesOneSlotAndFencesPreviousOwners) {
    using Action = CoordinationBackend::LeaseAction;
    // Cover braces in both the cluster prefix and the logical lock name.
    for (const auto &cluster : {"demo", "{demo}", "{}demo", "demo}", "{demo"}) {
        for (const auto &key : {"_TAIR_KVCM_LEADER_KEY/demo/0", "part{tag}", "part{}", "part}", "part{"}) {
            SCOPED_TRACE(std::string(cluster) + "/" + key);
            const auto uri = StandardUri::FromUri(uri_ + "&cluster_name=" + cluster);
            CoordinationRedisBackend backend;
            ASSERT_EQ(EC_OK, backend.Init(uri));
            RedisClientExt client(uri);
            ASSERT_TRUE(client.Open());
            uint64_t first = 0, retry = 0, next = 0;
            ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "A", Action::Acquire, 5000, first));
            ASSERT_GT(first, 0u);
            // Retry after a lost response must retain the same generation.
            ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "A", Action::Acquire, 5000, retry));
            EXPECT_EQ(first, retry);
            EXPECT_EQ(EC_EXIST, backend.UpdateEpochLease(key, "B", Action::Acquire, 5000, next));
            ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "A", Action::Renew, 5000, first));
            std::string holder;
            int64_t expiry = 0;
            ASSERT_EQ(EC_OK, backend.GetLockHolder(key, holder, expiry));
            EXPECT_EQ("A", holder);
            ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "A", Action::Release, 0, first));
            ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "B", Action::Acquire, 5000, next));
            EXPECT_GT(next, first);
            EXPECT_EQ(EC_MISMATCH, backend.UpdateEpochLease(key, "A", Action::Renew, 5000, first));
            EXPECT_EQ(EC_MISMATCH, backend.UpdateEpochLease(key, "A", Action::Release, 0, first));
            ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "B", Action::Release, 0, next));
            int64_t ttl = 0;
            ASSERT_EQ(EC_OK, client.Pttl(backend.GetRedisEpochKey(key), ttl));
            EXPECT_EQ(-1, ttl);
        }
    }
}

TEST_F(CoordinationRedisEpochClusterTest, RegistrySeedReceiptsShareEachDataSlot) {
    using Startup = RegistryStorageBackend::Startup;
    for (const auto &cluster : {"demo", "{demo}", "{}demo", "demo}", "{demo"}) {
        const auto uri = StandardUri::FromUri(uri_ + "&cluster_name=" + cluster);
        RegistryRedisBackend first, next;
        ASSERT_EQ(EC_OK, first.Init(uri));
        ASSERT_EQ(EC_OK, next.Init(uri));
        ASSERT_EQ(EC_OK, first.SaveStartup({Startup::Pending, "seed"}));
        RegistryStorageBackend::Snapshot snapshot;
        ASSERT_EQ(EC_OK, next.LoadAll({}, snapshot));
        ASSERT_EQ(Startup::Pending, snapshot.startup.state);
        for (auto key : {"storage", "instance_group"}) {
            ASSERT_EQ(EC_OK, next.UpsertField(key, "a", "original"));
        }
        ASSERT_EQ(EC_OK, next.SaveStartup({Startup::Complete, {}}));
        for (auto key : {"storage", "instance_group"}) {
            ASSERT_EQ(EC_OK, next.DeleteField(key, "a"));
            EXPECT_EQ(EC_MISMATCH, first.UpsertField(key, "a", "original"));
        }
        ASSERT_EQ(EC_OK, first.LoadAll({}, snapshot));
        EXPECT_EQ(Startup::Complete, snapshot.startup.state);
        EXPECT_TRUE(snapshot.storages.empty() && snapshot.groups.empty());
    }
}

TEST_F(CoordinationRedisEpochClusterTest, CounterSurvivesExpiryAndBackendRecreation) {
    using Action = CoordinationBackend::LeaseAction;
    const auto uri = StandardUri::FromUri(uri_ + "&cluster_name=expiry");
    uint64_t first = 0;
    {
        CoordinationRedisBackend backend;
        ASSERT_EQ(EC_OK, backend.Init(uri));
        ASSERT_EQ(EC_OK, backend.UpdateEpochLease("leader", "A", Action::Acquire, 80, first));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    CoordinationRedisBackend backend;
    ASSERT_EQ(EC_OK, backend.Init(uri));
    uint64_t next = 0;
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease("leader", "A", Action::Acquire, 5000, next));
    EXPECT_GT(next, first);
    EXPECT_EQ(EC_MISMATCH, backend.UpdateEpochLease("leader", "A", Action::Release, 0, first));
    EXPECT_EQ(EC_OK, backend.UpdateEpochLease("leader", "A", Action::Release, 0, next));
}

TEST_F(CoordinationRedisEpochClusterTest, UpgradeContinuesLegacyCounter) {
    using Action = CoordinationBackend::LeaseAction;
    const auto uri = StandardUri::FromUri(uri_ + "&cluster_name=upgrade");
    CoordinationRedisBackend backend;
    ASSERT_EQ(EC_OK, backend.Init(uri));
    ASSERT_EQ(EC_OK, backend.SetValue("leader.epoch", "41"));
    // An existing lease must finish before a new-version replica can take over.
    ASSERT_EQ(EC_OK, backend.TryLock("leader", "old-process", 5000));
    uint64_t epoch = 0;
    EXPECT_EQ(EC_EXIST, backend.UpdateEpochLease("leader", "new-process", Action::Acquire, 5000, epoch));
    ASSERT_EQ(EC_OK, backend.Unlock("leader", "old-process"));
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease("leader", "new-process", Action::Acquire, 5000, epoch));
    EXPECT_EQ(42u, epoch);
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease("leader", "new-process", Action::Release, 0, epoch));
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease("leader", "new-process", Action::Acquire, 5000, epoch));
    EXPECT_EQ(43u, epoch);
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease("leader", "new-process", Action::Release, 0, epoch));
    ASSERT_EQ(EC_OK, backend.SetValue("invalid.epoch", "not-a-number"));
    EXPECT_EQ(EC_ERROR, backend.UpdateEpochLease("invalid", "new-process", Action::Acquire, 5000, epoch));
}

} // namespace kv_cache_manager
