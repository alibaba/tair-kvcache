#include <chrono>
#include <cstdlib>
#include <limits>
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

TEST_F(CoordinationRedisEpochClusterTest, ReplicaRosterRequiresBootstrapAndFencesSlotReplacements) {
    using Action = CoordinationBackend::LeaseAction;
    using Member = CoordinationBackend::ReplicaMember;
    using Activation = CoordinationBackend::ReplicaActivation;
    CoordinationRedisBackend backend;
    ASSERT_EQ(EC_OK, backend.Init(StandardUri::FromUri(uri_ + "&cluster_name=multi-roster}")));
    const std::string key = "leader{}";
    uint64_t epoch = 0;
    const Member standby{"B-process", "copy-B", "rev-1"};
    const Member replacement{"B-restarted", "copy-next", "rev-3"};
    CoordinationBackend::ReplicaReady ready;
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "A", Action::Acquire, 5000, epoch));
    EXPECT_EQ(EC_NOENT, backend.GetReplicaReady(key, true, ready));
    EXPECT_EQ(EC_MISMATCH, backend.PublishReplicaReady(key, "A", epoch, "history\nbase", "base", "topology", {}));
    ASSERT_EQ(EC_OK, backend.ClaimEpochBootstrap(key, "A", epoch, "base"));
    ASSERT_EQ(EC_OK, backend.PublishReplicaReady(key, "A", epoch, "history\nbase", "base", "topology", {}));
    EXPECT_EQ(EC_MISMATCH, backend.UpdateReplicaMember(key, "A", epoch, "other", 3, "", standby));
    EXPECT_EQ(EC_MISMATCH, backend.UpdateReplicaMember(key, "B", epoch, "topology", 3, "", standby));
    ASSERT_EQ(EC_OK, backend.UpdateReplicaMember(key, "A", epoch, "topology", 3, "", standby));
    EXPECT_EQ(EC_OK, backend.UpdateReplicaMember(key, "A", epoch, "topology", 3, "", standby));
    EXPECT_EQ(EC_MISMATCH, backend.UpdateReplicaMember(key, "A", epoch, "topology", 4, "", standby));
    EXPECT_EQ(EC_MISMATCH, backend.SelectEpochStandby(key, "A", epoch, "legacy"));
    EXPECT_EQ(EC_MISMATCH, backend.PublishEpochReady(key, "A", epoch, "legacy"));

    ASSERT_EQ(EC_OK, backend.UpdateReplicaMember(key, "A", epoch, "topology", 3, "rev-1", Member{"", "", "rev-2"}));
    EXPECT_EQ(EC_MISMATCH, backend.UpdateReplicaMember(key, "A", epoch, "topology", 3, "", standby));
    ASSERT_EQ(EC_OK, backend.GetReplicaReady(key, true, ready));
    EXPECT_TRUE(ready.members[3].owner.empty());
    EXPECT_EQ("rev-2", ready.members[3].revision);
    ASSERT_EQ(EC_OK, backend.UpdateReplicaMember(key, "A", epoch, "topology", 3, "rev-2", replacement));
    EXPECT_EQ(EC_MISMATCH,
              backend.UpdateReplicaMember(key, "A", epoch, "topology", 3, "rev-1",
                                          Member{"B-process", "copy-B", "rev-late"}));
    ASSERT_EQ(EC_OK, backend.PublishReplicaReady(key, "A", epoch, "history\nbase", "base", "topology", {}));
    ASSERT_EQ(EC_OK, backend.GetReplicaReady(key, true, ready));
    EXPECT_EQ("copy-next", ready.members[3].copy_id);
    EXPECT_GT(ready.remaining_ttl_ms, 0);
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "A", Action::Release, 0, epoch));
    EXPECT_EQ(EC_NOENT, backend.GetReplicaReady(key, true, ready));
    EXPECT_TRUE(ready.owner.empty());
    ASSERT_EQ(EC_OK, backend.GetReplicaReady(key, false, ready));
    EXPECT_EQ("B-restarted", ready.members[3].owner);
    EXPECT_EQ(0, ready.remaining_ttl_ms);
    uint64_t next = 0;
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "B-restarted", Action::Acquire, 5000, next));
    EXPECT_EQ(EC_MISMATCH,
              backend.PublishReplicaReady(key, "B-restarted", next, "next\nbase", "base", "topology",
                                          Activation{epoch, 3, "copy-B", "rev-1", ""}));
    ASSERT_EQ(EC_OK,
              backend.PublishReplicaReady(key, "B-restarted", next, "next\nbase", "base", "topology",
                                          Activation{epoch, 3, "copy-next", "rev-3", ""}));
    ASSERT_EQ(EC_OK, backend.GetReplicaReady(key, true, ready));
    EXPECT_TRUE(ready.members[3].revision.empty());
}

TEST_F(CoordinationRedisEpochClusterTest, CandidatePreferenceUsesExactProgressAndNeverGrantsTheLease) {
    using Action = CoordinationBackend::LeaseAction;
    using Member = CoordinationBackend::ReplicaMember;
    CoordinationRedisBackend backend;
    ASSERT_EQ(EC_OK, backend.Init(StandardUri::FromUri(uri_ + "&cluster_name=multi-prefer")));
    const std::string key = "leader{group}";
    const Member b{"B", "b", "v1"}, c{"C", "c", "v2"};
    uint64_t epoch = 0;
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "A", Action::Acquire, 5000, epoch));
    ASSERT_EQ(EC_OK, backend.ClaimEpochBootstrap(key, "A", epoch, "base"));
    ASSERT_EQ(EC_OK, backend.PublishReplicaReady(key, "A", epoch, "history\nbase", "base", "topology", {}));
    ASSERT_EQ(EC_OK, backend.UpdateReplicaMember(key, "A", epoch, "topology", 1, "", b));
    ASSERT_EQ(EC_OK, backend.UpdateReplicaMember(key, "A", epoch, "topology", 5, "", c));
    constexpr auto high = std::numeric_limits<uint64_t>::max();
    bool preferred = true;
    ASSERT_EQ(EC_OK, backend.PreferReplicaCandidate(key, epoch, 1, b, high, 1000, preferred));
    EXPECT_FALSE(preferred);
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "A", Action::Release, 0, epoch));
    EXPECT_EQ(EC_BADARGS, backend.PreferReplicaCandidate(key, epoch, 6, b, high, 1000, preferred));
    EXPECT_EQ(EC_MISMATCH, backend.PreferReplicaCandidate(key, epoch + 1, 1, b, high, 1000, preferred));
    EXPECT_EQ(EC_MISMATCH, backend.PreferReplicaCandidate(key, epoch, 1, {"B", "b", "old"}, high, 1000, preferred));
    EXPECT_EQ(EC_MISMATCH, backend.PreferReplicaCandidate(key, epoch, 1, {"new-B", "b", "v1"}, high, 1000, preferred));
    EXPECT_EQ(EC_MISMATCH, backend.PreferReplicaCandidate(key, epoch, 1, c, high, 1000, preferred));
    EXPECT_FALSE(preferred);
    ASSERT_EQ(EC_OK, backend.PreferReplicaCandidate(key, epoch, 1, b, high - 1, 1000, preferred));
    EXPECT_FALSE(preferred);
    ASSERT_EQ(EC_OK, backend.PreferReplicaCandidate(key, epoch, 5, c, high, 1000, preferred));
    EXPECT_TRUE(preferred);
    ASSERT_EQ(EC_OK, backend.PreferReplicaCandidate(key, epoch, 1, b, high - 1, 1000, preferred));
    EXPECT_FALSE(preferred);
    ASSERT_EQ(EC_OK, backend.PreferReplicaCandidate(key, epoch, 1, b, high, 1000, preferred));
    EXPECT_TRUE(preferred);
    std::string holder;
    int64_t expiry = 0;
    EXPECT_EQ(EC_NOENT, backend.GetLockHolder(key, holder, expiry));
    uint64_t next = 0;
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "C", Action::Acquire, 5000, next));
    ASSERT_EQ(EC_OK, backend.PreferReplicaCandidate(key, epoch, 1, b, high, 1000, preferred));
    EXPECT_FALSE(preferred);
    ASSERT_EQ(EC_OK, backend.PublishReplicaReady(key, "C", next, "next\nbase", "base", "topology",
                                               {epoch, 5, "c", "v2", ""}));
    ASSERT_EQ(EC_OK, backend.UpdateReplicaMember(key, "C", next, "topology", 1, "", b));
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "C", Action::Release, 0, next));
    EXPECT_EQ(EC_MISMATCH, backend.PreferReplicaCandidate(key, epoch, 1, b, high, 1000, preferred));
    ASSERT_EQ(EC_OK, backend.PreferReplicaCandidate(key, next, 1, b, 0, 1000, preferred));
    EXPECT_TRUE(preferred);
}

TEST_F(CoordinationRedisEpochClusterTest, MissingCandidateAndLostWinnerCannotRestartTheCollectionWindow) {
    using Action = CoordinationBackend::LeaseAction;
    using Member = CoordinationBackend::ReplicaMember;
    CoordinationRedisBackend backend;
    ASSERT_EQ(EC_OK, backend.Init(StandardUri::FromUri(uri_ + "&cluster_name=multi-prefer-timeout")));
    const std::string key = "preference";
    const Member b{"B", "b", "v1"}, c{"C", "c", "v2"};
    uint64_t epoch = 0;
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "A", Action::Acquire, 5000, epoch));
    ASSERT_EQ(EC_OK, backend.ClaimEpochBootstrap(key, "A", epoch, "base"));
    ASSERT_EQ(EC_OK, backend.PublishReplicaReady(key, "A", epoch, "history\nbase", "base", "topology", {}));
    ASSERT_EQ(EC_OK, backend.UpdateReplicaMember(key, "A", epoch, "topology", 1, "", b));
    ASSERT_EQ(EC_OK, backend.UpdateReplicaMember(key, "A", epoch, "topology", 2, "", c));
    ASSERT_EQ(EC_OK, backend.UpdateReplicaMember(key, "A", epoch, "topology", 3, "", {"D", "d", "v3"}));
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "A", Action::Release, 0, epoch));
    bool preferred = false;
    ASSERT_EQ(EC_OK, backend.PreferReplicaCandidate(key, epoch, 1, b, 9, 200, preferred));
    EXPECT_FALSE(preferred);
    ASSERT_EQ(EC_OK, backend.PreferReplicaCandidate(key, epoch, 2, c, 10, 200, preferred));
    EXPECT_FALSE(preferred);
    // D never reports. A later poll must not replace the first candidate's deadline.
    std::this_thread::sleep_for(std::chrono::milliseconds(240));
    ASSERT_EQ(EC_OK, backend.PreferReplicaCandidate(key, epoch, 1, b, 9, 2000, preferred));
    EXPECT_FALSE(preferred);
    ASSERT_EQ(EC_OK, backend.PreferReplicaCandidate(key, epoch, 2, c, 10, 200, preferred));
    EXPECT_TRUE(preferred);
    // C dies before acquiring the lease. Once expired, preference stays disabled for this epoch.
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    for (int i = 0; i < 2; ++i) {
        ASSERT_EQ(EC_OK, backend.PreferReplicaCandidate(key, epoch, 1, b, 9, 200, preferred));
        EXPECT_TRUE(preferred);
    }
}

TEST_F(CoordinationRedisEpochClusterTest, HotFallbackRanksSurvivorsAndChecksFrozenRosterOnPublication) {
    using Action = CoordinationBackend::LeaseAction;
    using Activation = CoordinationBackend::ReplicaActivation;
    CoordinationRedisBackend backend;
    ASSERT_EQ(EC_OK, backend.Init(StandardUri::FromUri(uri_ + "&cluster_name=multi-fallback")));
    const std::string key = "hot", positions = "61:8,9,;62:3,1,;";
    uint64_t first = 0, next = 0, other = 0, last = 0;
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "A", Action::Acquire, 5000, first));
    ASSERT_EQ(EC_OK, backend.ClaimEpochBootstrap(key, "A", first, "base"));
    ASSERT_EQ(EC_OK, backend.PublishReplicaReady(key, "A", first, "history\nbase", "base", "topology", {}));
    ASSERT_EQ(EC_OK, backend.UpdateReplicaMember(key, "A", first, "topology", 1, "", {"B", "b", "v1"}));
    ASSERT_EQ(EC_OK, backend.UpdateReplicaMember(key, "A", first, "topology", 2, "", {"C", "c", "v2"}));
    ASSERT_EQ(EC_OK, backend.UpdateReplicaMember(key, "A", first, "topology", 3, "", {"D", "d", "v3"}));
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "A", Action::Release, 0, first));
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "B", Action::Acquire, 5000, next));
    const Activation promote{first, 1, "b", "v1", "", "", positions};
    ASSERT_EQ(EC_OK, backend.PublishReplicaReady(key, "B", next, "next\nbase", "base", "topology", promote));
    EXPECT_EQ(EC_OK, backend.PublishReplicaReady(key, "B", next, "next\nbase", "base", "topology", promote));
    CoordinationBackend::ReplicaReady ready;
    ASSERT_EQ(EC_OK, backend.GetReplicaReady(key, true, ready));
    ASSERT_TRUE(ready.fallback);
    EXPECT_EQ(first, ready.fallback->epoch);
    EXPECT_EQ("A", ready.fallback->owner);
    EXPECT_EQ("history", ready.fallback->history);
    EXPECT_EQ(positions, ready.fallback->barrier);
    EXPECT_TRUE(ready.fallback->members[1].owner.empty());
    EXPECT_TRUE(ready.members[2].owner.empty());
    EXPECT_EQ("C", ready.fallback->members[2].owner);
    EXPECT_EQ("v3", ready.fallback->members[3].revision);
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "B", Action::Release, 0, next));
    ASSERT_EQ(EC_OK, backend.GetReplicaReady(key, false, ready));
    ASSERT_TRUE(ready.fallback);
    bool preferred = false;
    ASSERT_EQ(EC_OK, backend.PreferReplicaCandidate(key, next, 3, {"D", "d", "v3"}, 97, 1000, preferred));
    EXPECT_FALSE(preferred);
    EXPECT_EQ(EC_MISMATCH, backend.PreferReplicaCandidate(key, next, 2, {"C", "c", "stale"}, 100, 1000, preferred));
    ASSERT_EQ(EC_OK, backend.PreferReplicaCandidate(key, next, 2, {"C", "c", "v2"}, 98, 1000, preferred));
    EXPECT_TRUE(preferred);
    ASSERT_EQ(EC_OK, backend.PreferReplicaCandidate(key, next, 3, {"D", "d", "v3"}, 97, 1000, preferred));
    EXPECT_FALSE(preferred);
    // Publication compares the frozen roster, not the score reported by C.
    const Activation fallback{next, 2, "c", "v2", "", "", positions, true};
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "new-C", Action::Acquire, 5000, other));
    EXPECT_EQ(EC_MISMATCH,
              backend.PublishReplicaReady(key, "new-C", other, "last\nbase", "base", "topology", fallback));
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "new-C", Action::Release, 0, other));
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "C", Action::Acquire, 5000, last));
    auto publish = [&](const Activation &activation) {
        return backend.PublishReplicaReady(key, "C", last, "last\nbase", "base", "topology", activation);
    };
    EXPECT_EQ(EC_MISMATCH, publish({next, 2, "c", "v2", ""}));
    EXPECT_EQ(EC_MISMATCH, publish({first, 2, "c", "v2", "", "", positions, true}));
    EXPECT_EQ(EC_MISMATCH, publish({next, 2, "c", "v1", "", "", positions, true}));
    EXPECT_EQ(EC_MISMATCH, publish({next, 2, "wrong", "v2", "", "", positions, true}));
    EXPECT_EQ(EC_MISMATCH, publish({next, 2, "c", "v2", "", "", "61:8,9,;62:3,0,;", true}));
    EXPECT_EQ(EC_BADARGS, publish({next, 2, "c", "v2", "", "", "", true}));
    EXPECT_EQ(EC_BADARGS, publish({next, 2, "c", "v2", "pin", "", positions, true}));
    EXPECT_EQ(EC_BADARGS, publish({next, 2, "c", "v2", "", "C", positions, true}));
    ASSERT_EQ(EC_OK, publish(fallback));
    ASSERT_EQ(EC_OK, backend.GetReplicaReady(key, true, ready));
    EXPECT_FALSE(ready.fallback);
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "C", Action::Release, 0, last));
    uint64_t fourth = 0;
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "D", Action::Acquire, 5000, fourth));
    EXPECT_EQ(EC_MISMATCH, backend.PublishReplicaReady(key, "D", fourth, "fourth\nbase", "base", "topology",
                                                      {last, 3, "d", "v3", "", "", positions, true}));
}

TEST_F(CoordinationRedisEpochClusterTest, FirstNewMemberPermanentlyInvalidatesTheFallbackRoster) {
    using Action = CoordinationBackend::LeaseAction;
    CoordinationRedisBackend backend;
    ASSERT_EQ(EC_OK, backend.Init(StandardUri::FromUri(uri_ + "&cluster_name=multi-fallback-clear")));
    const std::string key = "clear";
    uint64_t first = 0, next = 0, last = 0;
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "A", Action::Acquire, 5000, first));
    ASSERT_EQ(EC_OK, backend.ClaimEpochBootstrap(key, "A", first, "base"));
    ASSERT_EQ(EC_OK, backend.PublishReplicaReady(key, "A", first, "history\nbase", "base", "topology", {}));
    ASSERT_EQ(EC_OK, backend.UpdateReplicaMember(key, "A", first, "topology", 1, "", {"B", "b", "v1"}));
    ASSERT_EQ(EC_OK, backend.UpdateReplicaMember(key, "A", first, "topology", 2, "", {"C", "c", "v2"}));
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "A", Action::Release, 0, first));
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "B", Action::Acquire, 5000, next));
    ASSERT_EQ(EC_OK, backend.PublishReplicaReady(key, "B", next, "next\nbase", "base", "topology",
                                               {first, 1, "b", "v1", "", "", "61:1,;"}));
    CoordinationBackend::ReplicaReady ready;
    EXPECT_EQ(EC_MISMATCH, backend.UpdateReplicaMember(key, "B", next, "topology", 3, "stale", {"D", "d", "v3"}));
    ASSERT_EQ(EC_OK, backend.GetReplicaReady(key, true, ready));
    ASSERT_TRUE(ready.fallback);
    ASSERT_EQ(EC_OK, backend.UpdateReplicaMember(key, "B", next, "topology", 3, "", {"D", "d", "v3"}));
    ASSERT_EQ(EC_OK, backend.GetReplicaReady(key, true, ready));
    EXPECT_FALSE(ready.fallback);
    ASSERT_EQ(EC_OK, backend.UpdateReplicaMember(key, "B", next, "topology", 3, "v3", {"", "", "v4"}));
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "B", Action::Release, 0, next));
    ASSERT_EQ(EC_OK, backend.GetReplicaReady(key, false, ready));
    EXPECT_FALSE(ready.fallback);
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "C", Action::Acquire, 5000, last));
    EXPECT_EQ(EC_MISMATCH, backend.PublishReplicaReady(key, "C", last, "last\nbase", "base", "topology",
                                                      {next, 2, "c", "v2", "", "", "61:1,;", true}));
}

TEST_F(CoordinationRedisEpochClusterTest, ColdRestartRequiresLastSlotAndCopyIdentity) {
    using Action = CoordinationBackend::LeaseAction;
    using Activation = CoordinationBackend::ReplicaActivation;
    CoordinationRedisBackend backend;
    ASSERT_EQ(EC_OK, backend.Init(StandardUri::FromUri(uri_ + "&cluster_name=multi-cold")));
    const std::string key = "cold";
    uint64_t first = 0, next = 0, last = 0;
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "A", Action::Acquire, 5000, first));
    ASSERT_EQ(EC_OK, backend.ClaimEpochBootstrap(key, "A", first, "base"));
    Activation initial;
    initial.slot = 2;
    ASSERT_EQ(EC_OK, backend.PublishReplicaReady(key, "A", first, "history\nbase", "base", "topology", initial));
    EXPECT_EQ(EC_MISMATCH, backend.PublishReplicaReady(key, "A", first, "history\nbase", "base", "topology", {}));
    ASSERT_EQ(EC_OK, backend.UpdateReplicaMember(key, "A", first, "topology", 0, "", {"B", "copy", "rev"}));
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "A", Action::Release, 0, first));
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "new-B", Action::Acquire, 5000, next));
    auto activate = [&](const Activation &activation) {
        return backend.PublishReplicaReady(key, "new-B", next, "next\nbase", "base", "topology", activation);
    };
    EXPECT_EQ(EC_MISMATCH, activate({first, 0, "copy", "rev", ""}));
    EXPECT_EQ(EC_MISMATCH, activate({first, 0, "other", "rev", "", "B"}));
    EXPECT_EQ(EC_MISMATCH, activate({first, 1, "A", "", "", "A"}));
    ASSERT_EQ(EC_OK, activate({first, 0, "copy", "rev", "", "B"}));
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "new-B", Action::Release, 0, next));
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "restart", Action::Acquire, 5000, last));
    ASSERT_EQ(EC_OK, backend.PublishReplicaReady(key, "restart", last, "last\nbase", "base", "topology",
                                               Activation{next, 0, "new-B", "", "", "new-B"}));
}

TEST_F(CoordinationRedisEpochClusterTest, PlannedHandoffSurvivesReleaseAndOnlyItsTargetCanPublishReady) {
    using Action = CoordinationBackend::LeaseAction;
    using Member = CoordinationBackend::ReplicaMember;
    using Handoff = CoordinationBackend::ReplicaHandoff;
    using Activation = CoordinationBackend::ReplicaActivation;
    CoordinationRedisBackend backend;
    ASSERT_EQ(EC_OK, backend.Init(StandardUri::FromUri(uri_ + "&cluster_name=multi-handoff")));
    const std::string key = "leader{group}";
    uint64_t first = 0, other = 0, next = 0;
    const Member b{"B", "copy-B", "rev-B"}, c{"C", "copy-C", "rev-C"};
    const Handoff abandoned{1, "first-pin", "[4,5]"}, planned{1, "next-pin", "[6,7]"};
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "A", Action::Acquire, 5000, first));
    ASSERT_EQ(EC_OK, backend.ClaimEpochBootstrap(key, "A", first, "base"));
    ASSERT_EQ(EC_OK, backend.PublishReplicaReady(key, "A", first, "history\nbase", "base", "topology", {}));
    ASSERT_EQ(EC_OK, backend.UpdateReplicaMember(key, "A", first, "topology", 1, "", b));
    ASSERT_EQ(EC_OK, backend.UpdateReplicaMember(key, "A", first, "topology", 2, "", c));
    EXPECT_EQ(EC_MISMATCH, backend.PinReplicaHandoff(key, "A", first, "topology", 0, abandoned, c));
    ASSERT_EQ(EC_OK, backend.PinReplicaHandoff(key, "A", first, "topology", 0, abandoned, b));
    EXPECT_EQ(EC_MISMATCH, backend.CancelReplicaHandoff(key, "A", first, "topology", "wrong-pin"));
    ASSERT_EQ(EC_OK, backend.CancelReplicaHandoff(key, "A", first, "topology", abandoned.id));
    EXPECT_EQ(EC_MISMATCH, backend.PinReplicaHandoff(key, "A", first, "topology", 0, abandoned, b));
    CoordinationBackend::ReplicaReady ready;
    ASSERT_EQ(EC_OK, backend.GetReplicaReady(key, true, ready));
    ASSERT_EQ(2, ready.handoff_version);
    ASSERT_EQ(EC_OK, backend.PinReplicaHandoff(key, "A", first, "topology", ready.handoff_version, planned, b));
    EXPECT_EQ(EC_OK, backend.PinReplicaHandoff(key, "A", first, "topology", ready.handoff_version, planned, b));
    EXPECT_EQ(EC_MISMATCH, backend.UpdateReplicaMember(key, "A", first, "topology", 1, "rev-B", {"", "", "gone"}));
    ASSERT_EQ(EC_OK, backend.UpdateReplicaMember(key, "A", first, "topology", 2, "rev-C", {"C", "copy-C", "new-C"}));
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "A", Action::Release, 0, first));
    EXPECT_EQ(EC_NOENT, backend.GetReplicaReady(key, true, ready));
    ASSERT_EQ(EC_OK, backend.GetReplicaReady(key, false, ready));
    ASSERT_TRUE(ready.handoff);
    EXPECT_EQ(planned.id, ready.handoff->id);
    EXPECT_EQ(planned.barrier, ready.handoff->barrier);
    bool preferred = false;
    ASSERT_EQ(EC_OK, backend.PreferReplicaCandidate(key, first, 1, b, 1, 500, preferred));
    EXPECT_TRUE(preferred);
    ASSERT_EQ(EC_OK, backend.PreferReplicaCandidate(key, first, 2, {"C", "copy-C", "new-C"}, 99, 500, preferred));
    EXPECT_FALSE(preferred);
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "C", Action::Acquire, 5000, other));
    EXPECT_EQ(EC_MISMATCH,
              backend.PublishReplicaReady(key, "C", other, "next\nbase", "base", "topology",
                                          Activation{first, 2, "copy-C", "new-C", planned.id}));
    EXPECT_EQ(EC_MISMATCH, backend.CancelReplicaHandoff(key, "A", first, "topology", planned.id));
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "C", Action::Release, 0, other));
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "B", Action::Acquire, 5000, next));
    EXPECT_EQ(EC_MISMATCH,
              backend.PublishReplicaReady(key, "B", next, "next\nbase", "base", "topology",
                                          Activation{first, 1, "copy-B", "rev-B", ""}));
    EXPECT_EQ(EC_MISMATCH, backend.PublishReplicaReady(key, "B", next, "next\nbase", "base", "topology",
                                                      {first, 1, "copy-B", "rev-B", planned.id, "", "[6,6]"}));
    const Activation activation{first, 1, "copy-B", "rev-B", planned.id, "", planned.barrier};
    ASSERT_EQ(EC_OK, backend.PublishReplicaReady(key, "B", next, "next\nbase", "base", "topology", activation));
    EXPECT_EQ(EC_OK, backend.PublishReplicaReady(key, "B", next, "next\nbase", "base", "topology", activation));
    ASSERT_EQ(EC_OK, backend.GetReplicaReady(key, true, ready));
    EXPECT_FALSE(ready.handoff);
    EXPECT_EQ("B", ready.owner);
    EXPECT_EQ(next, ready.epoch);
    EXPECT_TRUE(ready.members[1].revision.empty());
    ASSERT_TRUE(ready.fallback);
    EXPECT_EQ(planned.barrier, ready.fallback->barrier);
    EXPECT_EQ("new-C", ready.fallback->members[2].revision);
    EXPECT_TRUE(ready.fallback->members[1].revision.empty());
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "B", Action::Release, 0, next));
    uint64_t last = 0;
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "C", Action::Acquire, 5000, last));
    const auto publish = [&](const Activation &candidate) {
        return backend.PublishReplicaReady(key, "C", last, "last\nbase", "base", "topology", candidate);
    };
    EXPECT_EQ(EC_BADARGS, publish({next, 2, "copy-C", "new-C", planned.id, "", planned.barrier, true}));
    EXPECT_EQ(EC_MISMATCH, publish({next, 2, "copy-C", "new-C", "", "", "[6,6]", true}));
    ASSERT_EQ(EC_OK, publish({next, 2, "copy-C", "new-C", "", "", planned.barrier, true}));
    ASSERT_EQ(EC_OK, backend.GetReplicaReady(key, true, ready));
    EXPECT_EQ("C", ready.owner);
    EXPECT_FALSE(ready.handoff);
    EXPECT_FALSE(ready.fallback);
}

TEST_F(CoordinationRedisEpochClusterTest, AbandonedHandoffExpiresOnlyWithoutAnActiveLease) {
    using Action = CoordinationBackend::LeaseAction;
    using Member = CoordinationBackend::ReplicaMember;
    using Activation = CoordinationBackend::ReplicaActivation;
    CoordinationRedisBackend backend;
    ASSERT_EQ(EC_OK, backend.Init(StandardUri::FromUri(uri_ + "&cluster_name=multi-handoff-timeout")));
    const std::string key = "leader{group}";
    const Member b{"B", "copy-B", "rev-B"}, c{"C", "copy-C", "rev-C"};
    const CoordinationBackend::ReplicaHandoff pin{1, "pin-B", "[6,7]", 80};
    CoordinationBackend::ReplicaReady ready;
    uint64_t first = 0, target = 0, next = 0;
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "A", Action::Acquire, 5000, first));
    ASSERT_EQ(EC_OK, backend.ClaimEpochBootstrap(key, "A", first, "base"));
    ASSERT_EQ(EC_OK, backend.PublishReplicaReady(key, "A", first, "history\nbase", "base", "topology", {}));
    ASSERT_EQ(EC_OK, backend.UpdateReplicaMember(key, "A", first, "topology", 1, "", b));
    ASSERT_EQ(EC_OK, backend.UpdateReplicaMember(key, "A", first, "topology", 2, "", c));
    ASSERT_EQ(EC_OK, backend.PinReplicaHandoff(key, "A", first, "topology", 0, pin, b));
    ASSERT_EQ(EC_OK, backend.GetReplicaReady(key, true, ready));
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    ASSERT_EQ(EC_OK, backend.GetReplicaReady(key, false, ready));
    ASSERT_TRUE(ready.handoff);
    EXPECT_EQ(pin.timeout_ms, ready.handoff->timeout_ms);

    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "A", Action::Release, 0, first));
    ASSERT_EQ(EC_OK, backend.GetReplicaReady(key, false, ready));
    ASSERT_TRUE(ready.handoff);
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "B", Action::Acquire, 5000, target));
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    ASSERT_EQ(EC_OK, backend.GetReplicaReady(key, false, ready));
    ASSERT_TRUE(ready.handoff);
    EXPECT_EQ(pin.id, ready.handoff->id);

    // B failed before it could publish Ready. The next poll releases only the
    // expired pin, not the roster checks for the next election.
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "B", Action::Release, 0, target));
    EXPECT_EQ(EC_NOENT, backend.GetReplicaReady(key, true, ready));
    ASSERT_EQ(EC_OK, backend.GetReplicaReady(key, false, ready));
    EXPECT_FALSE(ready.handoff);
    EXPECT_EQ(2u, ready.handoff_version);
    ASSERT_EQ(EC_OK, backend.UpdateEpochLease(key, "C", Action::Acquire, 5000, next));
    EXPECT_EQ(EC_MISMATCH,
              backend.PublishReplicaReady(key, "C", next, "next\nbase", "base", "topology",
                                          Activation{first, 2, "copy-C", "stale", ""}));
    EXPECT_EQ(EC_OK,
              backend.PublishReplicaReady(key, "C", next, "next\nbase", "base", "topology",
                                          Activation{first, 2, "copy-C", "rev-C", ""}));
    EXPECT_EQ(EC_MISMATCH, backend.ValidateEpochLease(key, "B", target));
    ASSERT_EQ(EC_OK, backend.GetReplicaReady(key, true, ready));
    EXPECT_EQ("C", ready.owner);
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
