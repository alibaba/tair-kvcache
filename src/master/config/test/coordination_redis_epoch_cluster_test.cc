#include <chrono>
#include <cstdlib>
#include <thread>

#include "src/master/common/redis_client_ext.h"
#include "src/master/common/unittest.h"
#include "src/master/config/coordination_redis_backend.h"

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
            int64_t ttl_before = 0;
            ASSERT_EQ(EC_OK, client.Pttl(backend.GetRedisLockKey(key), ttl_before));
            EXPECT_EQ(EC_OK, backend.ValidateEpochLease(key, "A", first));
            EXPECT_EQ(EC_MISMATCH, backend.ValidateEpochLease(key, "B", first));
            EXPECT_EQ(EC_MISMATCH, backend.ValidateEpochLease(key, "A", first + 1));
            int64_t ttl_after = 0;
            ASSERT_EQ(EC_OK, client.Pttl(backend.GetRedisLockKey(key), ttl_after));
            EXPECT_LE(ttl_after, ttl_before);
            ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "A", Action::Release, 0, first));
            EXPECT_EQ(EC_NOENT, backend.ValidateEpochLease(key, "A", first));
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
    EXPECT_EQ(EC_MISMATCH, backend.ValidateEpochLease("leader", "A", first));
    EXPECT_EQ(EC_OK, backend.ValidateEpochLease("leader", "A", next));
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

TEST_F(CoordinationRedisEpochClusterTest, ReadyPublicationIsConditionalIdempotentAndExpiresWithLease) {
    using Action = CoordinationBackend::LeaseAction;
    for (const auto &cluster : {"ready", "{ready}", "{}ready", "ready}", "{ready"}) {
        SCOPED_TRACE(cluster);
        CoordinationRedisBackend backend;
        ASSERT_EQ(EC_OK, backend.Init(StandardUri::FromUri(uri_ + "&cluster_name=" + cluster)));
        const std::string key = "leader{column}";
        const std::string first_owner = "A\nprocess";
        const std::string payload("history\0endpoint", 16);
        uint64_t first = 0, second = 0, read_epoch = 99;
        std::string owner = "stale", read_payload = "stale";
        EXPECT_EQ(EC_NOENT, backend.GetEpochReady(key, owner, read_epoch, read_payload));
        EXPECT_TRUE(owner.empty());
        EXPECT_EQ(0u, read_epoch);
        EXPECT_TRUE(read_payload.empty());
        ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, first_owner, Action::Acquire, 5000, first));
        ASSERT_EQ(EC_OK, backend.PublishEpochReady(key, first_owner, first, payload));
        EXPECT_EQ(EC_OK, backend.PublishEpochReady(key, first_owner, first, payload));
        EXPECT_EQ(EC_MISMATCH, backend.PublishEpochReady(key, first_owner, first, "other-history"));
        EXPECT_EQ(EC_MISMATCH, backend.PublishEpochReady(key, "B", first, payload));
        EXPECT_EQ(EC_MISMATCH, backend.PublishEpochReady(key, first_owner, first + 1, payload));
        ASSERT_EQ(EC_OK, backend.GetEpochReady(key, owner, read_epoch, read_payload));
        EXPECT_EQ(first_owner, owner);
        EXPECT_EQ(first, read_epoch);
        EXPECT_EQ(payload, read_payload);
        ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, first_owner, Action::Release, 0, first));
        EXPECT_EQ(EC_NOENT, backend.GetEpochReady(key, owner, read_epoch, read_payload));
        ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "B", Action::Acquire, 5000, second));
        EXPECT_EQ(EC_NOENT, backend.GetEpochReady(key, owner, read_epoch, read_payload));
        EXPECT_EQ(EC_MISMATCH, backend.PublishEpochReady(key, first_owner, first, payload));
        ASSERT_EQ(EC_OK, backend.PublishEpochReady(key, "B", second, "new-history"));
        ASSERT_EQ(EC_OK, backend.GetEpochReady(key, owner, read_epoch, read_payload));
        EXPECT_EQ("B", owner);
        EXPECT_EQ(second, read_epoch);
        EXPECT_EQ("new-history", read_payload);
        ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "B", Action::Release, 0, second));
    }
}

TEST_F(CoordinationRedisEpochClusterTest, BootstrapMarkerRequiresLeaseAndSurvivesOwnerChange) {
    using Action = CoordinationBackend::LeaseAction;
    CoordinationRedisBackend backend;
    ASSERT_EQ(EC_OK, backend.Init(StandardUri::FromUri(uri_ + "&cluster_name=bootstrap")));
    uint64_t first = 0, second = 0, recorded = 0;
    std::string owner;
    EXPECT_EQ(EC_NOENT, backend.GetEpochBootstrap("leader}", "baseline", owner, recorded));
    EXPECT_EQ(EC_NOENT, backend.ClaimEpochBootstrap("leader}", "A", 1, "baseline"));
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease("leader}", "A", Action::Acquire, 5000, first));
    EXPECT_EQ(EC_MISMATCH, backend.ClaimEpochBootstrap("leader}", "B", first, "baseline"));
    EXPECT_EQ(EC_MISMATCH, backend.ClaimEpochBootstrap("leader}", "A", first + 1, "baseline"));
    ASSERT_EQ(EC_OK, backend.ClaimEpochBootstrap("leader}", "A", first, "baseline"));
    EXPECT_EQ(EC_OK, backend.ClaimEpochBootstrap("leader}", "A", first, "baseline"));
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease("leader}", "A", Action::Release, 0, first));
    ASSERT_EQ(EC_OK, backend.GetEpochBootstrap("leader}", "baseline", owner, recorded));
    EXPECT_EQ("A", owner);
    EXPECT_EQ(first, recorded);
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease("leader}", "B", Action::Acquire, 5000, second));
    EXPECT_EQ(EC_MISMATCH, backend.ClaimEpochBootstrap("leader}", "B", second, "baseline"));
    EXPECT_EQ(EC_MISMATCH, backend.ClaimEpochBootstrap("leader}", "A", first, "baseline"));
    EXPECT_EQ(EC_MISMATCH, backend.GetEpochBootstrap("leader}", "new-baseline", owner, recorded));
    EXPECT_EQ(EC_MISMATCH, backend.ClaimEpochBootstrap("leader}", "B", second, "new-baseline"));
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease("leader}", "B", Action::Release, 0, second));
}

TEST_F(CoordinationRedisEpochClusterTest, StandbySelectionIsBoundToTheLastReadyHistory) {
    using Action = CoordinationBackend::LeaseAction;
    CoordinationRedisBackend backend;
    ASSERT_EQ(EC_OK, backend.Init(StandardUri::FromUri(uri_ + "&cluster_name=standby")));
    uint64_t first = 0, second = 0, epoch = 0;
    std::string owner, payload, generation;
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease("column", "A", Action::Acquire, 5000, first));
    EXPECT_EQ(EC_MISMATCH, backend.SelectEpochStandby("column", "A", first, "C"));
    ASSERT_EQ(EC_OK, backend.PublishEpochReady("column", "A", first, "history\nbaseline"));
    EXPECT_EQ(EC_MISMATCH, backend.ClaimEpochBootstrap("column", "A", first, "new-baseline"));
    EXPECT_EQ(EC_MISMATCH, backend.GetEpochBootstrap("column", "new-baseline", owner, epoch));
    ASSERT_EQ(EC_OK, backend.SelectEpochStandby("column", "A", first, "B"));
    ASSERT_EQ(EC_OK, backend.SelectEpochStandby("column", "A", first, "C"));
    EXPECT_EQ(EC_MISMATCH, backend.SelectEpochStandby("column", "B", first, "B"));
    ASSERT_EQ(EC_OK, backend.PublishEpochReady("column", "A", first, "history\nbaseline"));
    ASSERT_EQ(EC_OK, backend.GetEpochReady("column", owner, epoch, payload, nullptr, &generation));
    EXPECT_EQ("C", generation);
    EXPECT_EQ("history\nbaseline", payload);
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease("column", "A", Action::Release, 0, first));
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease("column", "C", Action::Acquire, 5000, second));
    EXPECT_EQ(EC_MISMATCH, backend.SelectEpochStandby("column", "A", first, "B"));
    ASSERT_EQ(EC_OK, backend.GetLastEpochReady("column", owner, epoch, payload, &generation));
    EXPECT_EQ("C", generation);
    ASSERT_EQ(EC_OK, backend.PublishEpochReady("column", "C", second, "next"));
    ASSERT_EQ(EC_OK, backend.GetLastEpochReady("column", owner, epoch, payload, &generation));
    EXPECT_TRUE(generation.empty());
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease("column", "C", Action::Release, 0, second));
}

TEST_F(CoordinationRedisEpochClusterTest, ReadyReportsMatchingLeaseTtlWithoutRenewingIt) {
    using Action = CoordinationBackend::LeaseAction;
    const auto uri = StandardUri::FromUri(uri_ + "&cluster_name=ready-ttl");
    CoordinationRedisBackend backend;
    ASSERT_EQ(EC_OK, backend.Init(uri));
    RedisClientExt client(uri);
    ASSERT_TRUE(client.Open());
    uint64_t epoch = 0, observed_epoch = 0;
    std::string owner, payload;
    int64_t ttl = -99;
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease("leader", "A", Action::Acquire, 5000, epoch));
    ASSERT_EQ(EC_OK, backend.PublishEpochReady("leader", "A", epoch, "history"));
    int64_t before = 0, after = 0;
    ASSERT_EQ(EC_OK, client.Pttl(backend.GetRedisLockKey("leader"), before));
    ASSERT_EQ(EC_OK, backend.GetEpochReady("leader", owner, observed_epoch, payload, &ttl));
    ASSERT_EQ(EC_OK, client.Pttl(backend.GetRedisLockKey("leader"), after));
    EXPECT_EQ("A", owner);
    EXPECT_EQ(epoch, observed_epoch);
    EXPECT_EQ("history", payload);
    EXPECT_GT(ttl, 0);
    EXPECT_LE(ttl, before);
    EXPECT_GE(ttl, after);

    // A persistent lock has no finite authorization deadline and must not be
    // cached by receivers, even if its owner/epoch and Ready hash still match.
    std::string result;
    ASSERT_EQ(EC_OK,
              client.Eval("return redis.call('PERSIST', KEYS[1])", {backend.GetRedisLockKey("leader")}, {}, result));
    EXPECT_EQ("1", result);
    EXPECT_EQ(EC_NOENT, backend.GetEpochReady("leader", owner, observed_epoch, payload, &ttl));
    EXPECT_EQ(0, ttl);
    EXPECT_TRUE(owner.empty());
    EXPECT_EQ(0u, observed_epoch);
    EXPECT_TRUE(payload.empty());
    EXPECT_EQ(EC_MISMATCH, backend.UpdateEpochLease("leader", "A", Action::Renew, 5000, epoch));
    EXPECT_EQ(EC_MISMATCH, backend.UpdateEpochLease("leader", "A", Action::Acquire, 5000, epoch));
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease("leader", "A", Action::Release, 0, epoch));
}

TEST_F(CoordinationRedisEpochClusterTest, ActivationHistorySurvivesLeaseButCannotAuthorizeItsOwner) {
    using Action = CoordinationBackend::LeaseAction;
    CoordinationRedisBackend backend;
    ASSERT_EQ(EC_OK, backend.Init(StandardUri::FromUri(uri_ + "&cluster_name=activation-history")));
    uint64_t first = 0, second = 0, third = 0, observed = 99;
    std::string owner = "old", payload = "old";
    EXPECT_EQ(EC_NOENT, backend.GetLastEpochReady("leader", owner, observed, payload));
    EXPECT_TRUE(owner.empty());
    EXPECT_EQ(0u, observed);
    EXPECT_TRUE(payload.empty());
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease("leader", "A", Action::Acquire, 5000, first));
    ASSERT_EQ(EC_OK, backend.PublishEpochReady("leader", "A", first, "A-history"));
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease("leader", "A", Action::Release, 0, first));
    EXPECT_EQ(EC_NOENT, backend.GetEpochReady("leader", owner, observed, payload));
    ASSERT_EQ(EC_OK, backend.GetLastEpochReady("leader", owner, observed, payload));
    EXPECT_EQ("A", owner);
    EXPECT_EQ(first, observed);
    EXPECT_EQ("A-history", payload);
    EXPECT_EQ(EC_NOENT, backend.ValidateEpochLease("leader", owner, observed));

    ASSERT_EQ(EC_OK, backend.UpdateEpochLease("leader", "B", Action::Acquire, 5000, second));
    // A failed/unpublished acquisition does not destroy the last activation.
    ASSERT_EQ(EC_OK, backend.GetLastEpochReady("leader", owner, observed, payload));
    EXPECT_EQ("A-history", payload);
    EXPECT_EQ(EC_MISMATCH, backend.PublishEpochReady("leader", "A", first, "stale-history"));
    ASSERT_EQ(EC_OK, backend.PublishEpochReady("leader", "B", second, "B-history"));
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease("leader", "B", Action::Release, 0, second));
    EXPECT_EQ(EC_NOENT, backend.GetEpochReady("leader", owner, observed, payload));

    // A later candidate still detects B's activation even if it never saw B
    // live; only B's exact persisted history is returned, not A's old branch.
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease("leader", "C", Action::Acquire, 5000, third));
    ASSERT_EQ(EC_OK, backend.GetLastEpochReady("leader", owner, observed, payload));
    EXPECT_EQ("B", owner);
    EXPECT_EQ(second, observed);
    EXPECT_EQ("B-history", payload);
    EXPECT_EQ(EC_MISMATCH, backend.ValidateEpochLease("leader", owner, observed));
    EXPECT_EQ(EC_NOENT, backend.GetEpochReady("leader", owner, observed, payload));
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease("leader", "C", Action::Release, 0, third));
}

} // namespace kv_cache_manager
