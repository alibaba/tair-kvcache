#include "src/master/common/unittest.h"
#include "src/master/config/nacos_replica_state.h"

namespace kv_cache_manager {
namespace {

using State = NacosReplicaState;
using Member = CoordinationBackend::ReplicaMember;
using Handoff = CoordinationBackend::ReplicaHandoff;
using Activation = CoordinationBackend::ReplicaActivation;

class NacosReplicaStateTest : public testing::Test {
protected:
    void SetUp() override {
        ASSERT_EQ(EC_OK, State::PublishReplicaReady(ready, "A", 1, "ha\nbase", "base", "group", {}));
        ASSERT_EQ(EC_OK, State::UpdateReplicaMember(ready, "A", 1, "group", 1, "", b));
        ASSERT_EQ(EC_OK, State::UpdateReplicaMember(ready, "A", 1, "group", 2, "", c));
        ASSERT_EQ(EC_OK, State::UpdateReplicaMember(ready, "A", 1, "group", 3, "", d));
        ASSERT_TRUE(State::Valid(ready));
    }

    CoordinationBackend::ReplicaReady ready;
    const Member b{"B", "copy-B", "rev-B"};
    const Member c{"C", "copy-C", "rev-C"};
    const Member d{"D", "copy-D", "rev-D"};
    const Activation promote_b{1, 1, "copy-B", "rev-B", "", "", "100"};
};

TEST_F(NacosReplicaStateTest, FencesStaleChangesAndRestoresNoRevokedSlot) {
    EXPECT_EQ(EC_MISMATCH, State::UpdateReplicaMember(ready, "A", 1, "other", 1, "rev-B", {"", "", "r2"}));
    EXPECT_EQ(EC_MISMATCH, State::UpdateReplicaMember(ready, "A", 2, "group", 1, "rev-B", {"", "", "r2"}));
    EXPECT_EQ(EC_MISMATCH, State::UpdateReplicaMember(ready, "A", 1, "group", 0, "", {"E", "E", "r"}));
    EXPECT_EQ(EC_MISMATCH, State::UpdateReplicaMember(ready, "A", 1, "group", 4, "", b));
    ASSERT_EQ(EC_OK, State::UpdateReplicaMember(ready, "A", 1, "group", 2, "rev-C", {"", "", "r2"}));
    EXPECT_EQ(EC_MISMATCH, State::UpdateReplicaMember(ready, "A", 1, "group", 2, "", c));
    EXPECT_FALSE(State::Eligible(ready, 2, c));
    EXPECT_EQ(EC_OK, State::PublishReplicaReady(ready, "A", 1, "ha\nbase", "base", "group", {}));
    EXPECT_TRUE(State::Eligible(ready, 1, b));
    EXPECT_EQ(EC_MISMATCH, State::PublishReplicaReady(ready, "A", 1, "new\nbase", "base", "group", {}));
    EXPECT_EQ(EC_MISMATCH, State::PublishReplicaReady(ready, "B", 2, "hb\nbase", "base", "group", {}));
    ASSERT_EQ(EC_OK, State::PublishReplicaReady(ready, "B", 2, "hb\nbase", "base", "group", promote_b));
    ASSERT_TRUE(ready.fallback);
    EXPECT_TRUE(ready.fallback->members[2].owner.empty());
    EXPECT_FALSE(State::Eligible(ready, 2, c));
    EXPECT_TRUE(State::Eligible(ready, 3, d));
}

TEST_F(NacosReplicaStateTest, ConsecutivePromotionsCarrySurvivorsWithoutRequiringEqualPositions) {
    ASSERT_EQ(EC_OK, State::PublishReplicaReady(ready, "B", 2, "hb\nbase", "base", "group", promote_b));
    ASSERT_TRUE(ready.fallback);
    EXPECT_FALSE(State::Eligible(ready, 1, b));
    EXPECT_TRUE(State::Eligible(ready, 2, c));
    EXPECT_EQ(1u, ready.fallback->origins[3].epoch);
    const Activation promote_c{2, 2, "copy-C", "rev-C", "", "", "99", true};
    EXPECT_EQ(EC_MISMATCH, State::PublishReplicaReady(ready, "C-restarted", 3, "hc\nbase", "base", "group", promote_c));
    EXPECT_EQ(EC_MISMATCH,
              State::PublishReplicaReady(
                  ready, "C", 3, "hc\nbase", "base", "group", {2, 2, "copy-C", "stale", "", "", "99", true}));
    EXPECT_EQ(EC_MISMATCH,
              State::PublishReplicaReady(ready, "C", 3, "hc\nbase", "base", "group", {2, 2, "copy-C", "rev-C", ""}));
    ASSERT_EQ(EC_OK, State::PublishReplicaReady(ready, "C", 3, "hc\nbase", "base", "group", promote_c));
    ASSERT_TRUE(ready.fallback);
    EXPECT_TRUE(State::Eligible(ready, 3, d));
    EXPECT_EQ("A", ready.fallback->origins[3].owner);
    EXPECT_EQ("ha", ready.fallback->origins[3].history);
    EXPECT_EQ(1u, ready.fallback->origins[3].epoch);
    ASSERT_EQ(EC_OK,
              State::PublishReplicaReady(
                  ready, "D", 4, "hd\nbase", "base", "group", {3, 3, "copy-D", "rev-D", "", "", "98", true}));
    EXPECT_FALSE(ready.fallback);
    EXPECT_TRUE(State::Valid(ready));
}

TEST_F(NacosReplicaStateTest, RebindingPreservesOtherSlotsAndRecordsTheirIndividualSources) {
    ASSERT_EQ(EC_OK, State::PublishReplicaReady(ready, "B", 2, "hb\nbase", "base", "group", promote_b));
    EXPECT_EQ(EC_MISMATCH, State::UpdateReplicaMember(ready, "B", 2, "group", 2, "", {"C", "copy-C", "r2"}));
    const Member rebound{"C", "copy-C", "r2", true};
    ASSERT_EQ(EC_OK, State::UpdateReplicaMember(ready, "B", 2, "group", 2, "", rebound));
    ASSERT_EQ(EC_OK, State::UpdateReplicaMember(ready, "B", 2, "group", 2, "", rebound));
    EXPECT_FALSE(State::Eligible(ready, 2, c));
    EXPECT_TRUE(State::Eligible(ready, 2, rebound));
    EXPECT_TRUE(State::Eligible(ready, 3, d));
    EXPECT_EQ(EC_MISMATCH, State::UpdateReplicaMember(ready, "B", 2, "group", 2, "r2", {"C", "copy-C", "r3"}));
    auto transfer = ready;
    ASSERT_EQ(EC_OK, State::PinReplicaHandoff(transfer, "B", 2, "group", 0, {2, "pin", "42"}, rebound));
    EXPECT_TRUE(State::Valid(transfer));
    EXPECT_EQ(EC_MISMATCH,
              State::PublishReplicaReady(
                  transfer, "C", 3, "hc\nbase", "base", "group", {2, 2, "copy-C", "r2", "pin", "", "41"}));
    EXPECT_EQ(EC_OK,
              State::PublishReplicaReady(
                  transfer, "C", 3, "hc\nbase", "base", "group", {2, 2, "copy-C", "r2", "pin", "", "42"}));
    EXPECT_EQ(EC_MISMATCH, State::UpdateReplicaMember(ready, "B", 2, "group", 4, "", d));
    ASSERT_EQ(EC_OK, State::UpdateReplicaMember(ready, "B", 2, "group", 4, "", {"E", "e", "ve"}));
    ASSERT_EQ(EC_OK, State::PublishReplicaReady(ready, "B", 2, "hb\nbase", "base", "group", promote_b));
    ASSERT_EQ(EC_OK, State::PublishReplicaReady(ready, "E", 3, "he\nbase", "base", "group", {2, 4, "e", "ve", ""}));
    ASSERT_TRUE(ready.fallback);
    EXPECT_EQ("hb", ready.fallback->origins[2].history);
    EXPECT_EQ("ha", ready.fallback->origins[3].history);
    EXPECT_TRUE(State::Eligible(ready, 2, rebound));
    EXPECT_TRUE(State::Eligible(ready, 3, d));
    ASSERT_EQ(EC_OK, State::UpdateReplicaMember(ready, "E", 3, "group", 3, "", {"", "", "gone"}));
    EXPECT_FALSE(State::Eligible(ready, 3, d));
    ASSERT_EQ(EC_OK, State::UpdateReplicaMember(ready, "E", 3, "group", 2, "", {"C", "fresh-C", "r3"}));
    EXPECT_FALSE(ready.fallback);
}

TEST_F(NacosReplicaStateTest, PlannedTransferStillRequiresThePinnedCopyAndExactBarrier) {
    const Handoff abandoned{1, "first", "99"};
    ASSERT_EQ(EC_OK, State::PinReplicaHandoff(ready, "A", 1, "group", 0, abandoned, b));
    EXPECT_EQ(EC_MISMATCH, State::CancelReplicaHandoff(ready, "A", 1, "group", "wrong"));
    ASSERT_EQ(EC_OK, State::CancelReplicaHandoff(ready, "A", 1, "group", "first"));
    EXPECT_EQ(EC_MISMATCH, State::PinReplicaHandoff(ready, "A", 1, "group", 0, abandoned, b));
    const Handoff planned{1, "second", "100"};
    ASSERT_EQ(EC_OK, State::PinReplicaHandoff(ready, "A", 1, "group", 2, planned, b));
    ASSERT_EQ(EC_OK, State::PinReplicaHandoff(ready, "A", 1, "group", 2, planned, b));
    EXPECT_EQ(3u, ready.handoff_version);
    EXPECT_EQ(EC_MISMATCH, State::UpdateReplicaMember(ready, "A", 1, "group", 1, "rev-B", {"", "", "r2"}));
    EXPECT_EQ(EC_MISMATCH, State::PublishReplicaReady(ready, "B", 2, "hb\nbase", "base", "group", promote_b));
    EXPECT_EQ(EC_MISMATCH,
              State::PublishReplicaReady(
                  ready, "C", 2, "hc\nbase", "base", "group", {1, 2, "copy-C", "rev-C", "second", "", "100"}));
    EXPECT_EQ(EC_MISMATCH,
              State::PublishReplicaReady(
                  ready, "B", 2, "hb\nbase", "base", "group", {1, 1, "copy-B", "rev-B", "second", "", "99"}));
    ASSERT_EQ(EC_OK,
              State::PublishReplicaReady(
                  ready, "B", 2, "hb\nbase", "base", "group", {1, 1, "copy-B", "rev-B", "second", "", "100"}));
    EXPECT_FALSE(ready.handoff);
    EXPECT_TRUE(State::Eligible(ready, 2, c));
}

TEST_F(NacosReplicaStateTest, ColdRestartStillRequiresTheRegisteredDiskOwnerAndCopy) {
    EXPECT_EQ(EC_MISMATCH, State::PublishReplicaReady(ready, "new-B", 2, "hb\nbase", "base", "group", promote_b));
    EXPECT_EQ(
        EC_MISMATCH,
        State::PublishReplicaReady(ready, "new-B", 2, "hb\nbase", "base", "group", {1, 1, "copy-C", "rev-B", "", "B"}));
    ASSERT_EQ(
        EC_OK,
        State::PublishReplicaReady(ready, "new-B", 2, "hb\nbase", "base", "group", {1, 1, "copy-B", "rev-B", "", "B"}));
    EXPECT_EQ(EC_MISMATCH,
              State::PublishReplicaReady(ready, "restart", 3, "hc\nbase", "base", "group", {2, 1, "B", "", "", "B"}));
    ASSERT_EQ(
        EC_OK,
        State::PublishReplicaReady(ready, "restart", 3, "hc\nbase", "base", "group", {2, 1, "new-B", "", "", "new-B"}));
}

TEST_F(NacosReplicaStateTest, RejectsInvalidAndContradictoryRosterData) {
    EXPECT_EQ(EC_BADARGS, State::UpdateReplicaMember(ready, "A", 1, "group", 6, "", b));
    EXPECT_EQ(EC_BADARGS, State::UpdateReplicaMember(ready, "A", 1, "group", 4, "", {"", "", ""}));
    EXPECT_EQ(EC_BADARGS, State::UpdateReplicaMember(ready, "A", 1, "group", 4, "", {"x", "y", "a\nb"}));
    EXPECT_EQ(EC_BADARGS, State::UpdateReplicaMember(ready, "A", 1, "group", 4, "", {"x", "y", std::string(1, '\0')}));
    EXPECT_FALSE(State::Eligible(ready, 6, b));
    EXPECT_FALSE(State::Eligible(ready, 4, {}));
    ASSERT_EQ(EC_OK, State::PublishReplicaReady(ready, "B", 2, "hb\nbase", "base", "group", promote_b));
    ASSERT_TRUE(ready.fallback);
    ready.members[3] = {"Z", "z", "r"};
    EXPECT_FALSE(State::Valid(ready));
    ready.members[3] = {};
    ready.members[4] = {"Z", "copy-D", "r"};
    EXPECT_FALSE(State::Valid(ready));
    ready.members[4] = {};
    ready.fallback->epoch = 2;
    EXPECT_FALSE(State::Valid(ready));
    ready.fallback->epoch = 1;
    ready.fallback->origins[2].history = "different";
    EXPECT_FALSE(State::Valid(ready));
    ready.fallback->origins[2].history = "ha";
    ready.fallback->origins[2].epoch = 2;
    EXPECT_FALSE(State::Valid(ready));
}

} // namespace
} // namespace kv_cache_manager
