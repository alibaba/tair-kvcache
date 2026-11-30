#include "kv_cache_manager/common/unittest.h"
#include "kv_cache_manager/routing/routing_table.h"

namespace kv_cache_manager {
class RoutingTableTest : public TESTBASE {
public:
    RoutingTable table{std::make_shared<HashBucketPolicy>()};
    RoutingTable::Clock::time_point now{};
    const std::chrono::seconds ttl{10};
};

TEST_F(RoutingTableTest, ReportedCountAndPartitionIsolation) {
    ASSERT_TRUE(table.Resolve({Placement::Hash, "a"}, now, ttl).empty());
    ASSERT_FALSE(table.Report({2, "a", 1, 1, "unused", true, 1}, now));
    for (PartitionId p : {0u, 1u}) {
        ASSERT_TRUE(table.Report({p, "replica" + std::to_string(p), 2, 1, std::to_string(p), true, 1}, now));
    }
    ASSERT_EQ(2u, table.Resolve({Placement::All, {}}, now, ttl).size());
    ASSERT_EQ(0u, table.Resolve({Placement::RoleZero, {}}, now, ttl).at(0).partition);
    ASSERT_TRUE(table.Report({1, "replica1", 2, 2, "1", false}, now));
    ASSERT_TRUE(table.Resolve({Placement::All, {}}, now, ttl).empty());
    ASSERT_EQ(0u, table.Resolve(RouteKey::PaceAllocate(), now, ttl).at(0).partition);
    ASSERT_TRUE(table.Report({1, "replica1", 2, 3, "1", true, 1}, now));
    const auto start = table.Resolve(RouteKey::Session("conversation"), now, ttl);
    ASSERT_EQ(1u, start.size());
    const auto finish = table.Resolve(RouteKey::Session("conversation"), now, ttl);
    ASSERT_EQ(1u, finish.size());
    EXPECT_EQ(start.front().endpoint, finish.front().endpoint);
    EXPECT_EQ(start.front().partition, table.Resolve(RouteKey::Embedding("conversation"), now, ttl).at(0).partition);
    ASSERT_TRUE(table.Resolve({Placement::Hash, ""}, now, ttl).empty());
    EXPECT_EQ(kRouteProtocolVersion, start.front().version);
}

TEST_F(RoutingTableTest, ConflictingLeadersAndOutOfOrderHeartbeats) {
    ASSERT_TRUE(table.Report({0, "first", 1, 1, "A", true, 1}, now));
    ASSERT_TRUE(table.Report({0, "second", 1, 1, "B", false, 2}, now));
    EXPECT_TRUE(table.Resolve({Placement::Hash, "key"}, now, ttl).empty());
    ASSERT_TRUE(table.Report({0, "second", 1, 3, "B", true, 2}, now));
    ASSERT_TRUE(table.Report({0, "first", 1, 2, "A", true, 1}, now));
    EXPECT_FALSE(table.Report({0, "second", 1, 2, "B", false, 2}, now));
    const auto active = table.Resolve({Placement::Hash, "key"}, now, ttl);
    ASSERT_EQ(1u, active.size());
    EXPECT_EQ("B", active.front().endpoint);
    EXPECT_TRUE(table.Resolve({Placement::Hash, "key"}, now + ttl, ttl).empty());
    table.Expire(now + ttl, ttl);
    EXPECT_TRUE(table.Resolve({Placement::Hash, "key"}, now + ttl, ttl).empty());
    EXPECT_FALSE(table.Report({0, "second", 1, 2, "B", true, 2}, now + ttl));
    ASSERT_TRUE(table.Report({0, "first", 1, 20, "A", true, 1}, now + ttl));
    EXPECT_TRUE(table.Resolve({Placement::Hash, "key"}, now + ttl, ttl).empty());
    ASSERT_TRUE(table.Report({0, "second", 1, 4, "B", true, 2}, now + ttl));
    ASSERT_TRUE(table.Report({0, "duplicate", 1, 1, "C", false, 2}, now + ttl));
    EXPECT_TRUE(table.Resolve({Placement::Hash, "key"}, now + ttl, ttl).empty());
    EXPECT_NE(table.Snapshot(now + ttl, ttl).find("conflicting_leaders"), std::string::npos);
    ASSERT_TRUE(table.Report({0, "second", 1, 5, "B", true, 3}, now + ttl));
    EXPECT_EQ(table.Resolve({Placement::Hash, "key"}, now + ttl, ttl).at(0).leader_epoch, 3u);
}
TEST_F(RoutingTableTest, StandbyCountConflictExpiresOrIsCorrected) {
    ASSERT_TRUE(table.Report({0, "A", 2, 1, "a", true, 1}, now));
    ASSERT_TRUE(table.Report({1, "B", 2, 1, "b", true, 1}, now));
    const auto initial = table.Snapshot(now, ttl);
    ASSERT_TRUE(table.Report({0, "A", 2, 2, "a", true, 1}, now));
    EXPECT_EQ(initial, table.Snapshot(now, ttl));
    ASSERT_TRUE(table.Report({0, "standby", 3, 1, "c", false}, now));
    EXPECT_TRUE(table.Resolve(RouteKey::Session("key"), now, ttl).empty());
    EXPECT_TRUE(table.Resolve({Placement::All, {}}, now, ttl).empty());
    EXPECT_TRUE(table.HasCountConflict(now, ttl));
    EXPECT_EQ(1u, table.Resolve(RouteKey::PaceAllocate(), now, ttl).size());
    ASSERT_TRUE(table.Report({0, "standby", 2, 2, "c", false}, now));
    EXPECT_EQ(2u, table.Resolve({Placement::All, {}}, now, ttl).size());
    auto later = now + ttl;
    ASSERT_TRUE(table.Report({0, "standby", 3, 3, "c", false}, later));
    EXPECT_TRUE(table.HasCountConflict(later, ttl)); // only the mismatching report is live
    ASSERT_TRUE(table.Report({0, "A", 2, 3, "a", true, 1}, later + ttl / 2));
    EXPECT_FALSE(table.HasCountConflict(later + ttl, ttl));
    EXPECT_EQ(1u, table.Resolve({Placement::RoleZero, {}}, later + ttl, ttl).size());
    EXPECT_TRUE(table.Resolve({Placement::All, {}}, later + ttl, ttl).empty());
}

} // namespace kv_cache_manager
