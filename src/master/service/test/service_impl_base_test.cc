#include <chrono>
#include <future>
#include <gtest/gtest.h>
#include <stdexcept>

#include "src/master/common/standard_uri.h"
#include "src/master/common/timestamp_util.h"
#include "src/master/common/unittest.h"
#include "src/master/config/coordination_memory_backend.h"
#include "src/master/config/leader_elector.h"
#include "src/master/service/service_impl_base.h"

using namespace kv_cache_manager;

class RequestGateForTest : public ServiceImplBase {
public:
    bool Begin(bool leader_only = true, uint64_t *epoch = nullptr) {
        return CheckAndIncrementRequestCount(leader_only, epoch);
    }
    void Finish(bool leader_only = true) { DecrementRequestCount(leader_only); }
};

class ServiceImplBaseTest : public TESTBASE {};

TEST_F(ServiceImplBaseTest, LocalLeaseEpochGuardsAdmissionAndInvalidatesOlderResponses) {
    RequestGateForTest service;
    std::atomic<uint64_t> current{7};
    service.SetLeaderRequestEpochProvider([&] { return current.load(); });
    uint64_t accepted_epoch = 0;
    ASSERT_TRUE(service.Begin(true, &accepted_epoch));
    EXPECT_EQ(7, accepted_epoch);
    EXPECT_TRUE(service.IsLeaderRequestEpochCurrent(accepted_epoch));

    current.store(0);
    EXPECT_FALSE(service.AcceptingLeaderRequests());
    EXPECT_FALSE(service.Begin());
    EXPECT_FALSE(service.IsLeaderRequestEpochCurrent(accepted_epoch));
    EXPECT_TRUE(service.Begin(false));
    service.Finish(false);

    current.store(8);
    EXPECT_FALSE(service.IsLeaderRequestEpochCurrent(accepted_epoch));
    uint64_t next_epoch = 0;
    EXPECT_TRUE(service.Begin(true, &next_epoch));
    EXPECT_EQ(8, next_epoch);
    service.DisableLeaderOnlyRequests();
    EXPECT_FALSE(service.IsLeaderRequestEpochCurrent(next_epoch));
    service.Finish();
    service.Finish();
    service.WaitForAllLeaderOnlyRequestsToComplete();
}

TEST_F(ServiceImplBaseTest, FailedLocalLeaseCheckRejectsOnlyLeaderRequests) {
    RequestGateForTest service;
    service.SetLeaderRequestEpochProvider([]() -> uint64_t { throw std::runtime_error("lease unavailable"); });
    EXPECT_FALSE(service.Begin());
    EXPECT_FALSE(service.AcceptingLeaderRequests());
    EXPECT_TRUE(service.Begin(false));
    service.Finish(false);
    service.WaitForAllLeaderOnlyRequestsToComplete();
}

TEST_F(ServiceImplBaseTest, RequestGateChecksTheAdmittedTermBeforeAnElectionTick) {
    RequestGateForTest service;
    int64_t now = 1;
    auto lease = std::make_shared<Lease>([&] { return now; });
    lease->Grant(1, 10);
    service.EnableLeaderOnlyRequests(LeaseTerm(lease));
    ASSERT_TRUE(service.Begin());
    service.Finish();
    now = 10;
    EXPECT_FALSE(service.AcceptingLeaderRequests());
    EXPECT_FALSE(service.Begin());
    lease->Grant(2, 20);
    EXPECT_FALSE(service.AcceptingLeaderRequests());
    EXPECT_FALSE(service.Begin()); // The previous promotion is still installed.
    service.EnableLeaderOnlyRequests(LeaseTerm(lease));
    EXPECT_TRUE(service.AcceptingLeaderRequests());
    ASSERT_TRUE(service.Begin());
    service.Finish();
    lease->Revoke();
    EXPECT_FALSE(service.Begin());
    ASSERT_TRUE(service.Begin(false));
    service.Finish(false);
}

TEST_F(ServiceImplBaseTest, ClosingGateRejectsNewRequestsAndDrainsAcceptedRequests) {
    RequestGateForTest service;
    ASSERT_TRUE(service.Begin());
    service.DisableLeaderOnlyRequests();
    EXPECT_FALSE(service.Begin());
    EXPECT_TRUE(service.Begin(false));
    service.Finish(false);
    auto drain = std::async(std::launch::async, [&] { service.WaitForAllLeaderOnlyRequestsToComplete(); });
    EXPECT_EQ(std::future_status::timeout, drain.wait_for(std::chrono::milliseconds(50)));
    service.Finish();
    auto status = drain.wait_for(std::chrono::seconds(5));
    if (status != std::future_status::ready) {
        service.leader_only_request_done_cv_.notify_all();
    }
    drain.get();
    EXPECT_EQ(std::future_status::ready, status);
}

TEST_F(ServiceImplBaseTest, PlannedHandoffPausesAdmissionWithoutInvalidatingInFlightResponse) {
    using Clock = std::chrono::steady_clock;
    RequestGateForTest service;
    service.SetLeaderRequestEpochProvider([] { return uint64_t{7}; });
    uint64_t epoch = 0;
    ASSERT_TRUE(service.Begin(true, &epoch));
    service.PauseLeaderOnlyAdmission(true);
    EXPECT_FALSE(service.AcceptingLeaderRequests());
    EXPECT_FALSE(service.Begin());
    EXPECT_TRUE(service.IsLeaderRequestEpochCurrent(epoch));
    EXPECT_FALSE(service.DrainLeaderOnlyRequestsUntil(Clock::now()));
    service.Finish();
    EXPECT_TRUE(service.DrainLeaderOnlyRequestsUntil(Clock::now()));
    service.PauseLeaderOnlyAdmission(false);
    EXPECT_TRUE(service.AcceptingLeaderRequests());
    ASSERT_TRUE(service.Begin());
    service.Finish();
}

TEST_F(ServiceImplBaseTest, ConcurrentFinalRequestCompletionDoesNotLoseDrainNotification) {
    RequestGateForTest service;
    for (int round = 0; round < 3000; ++round) {
        service.EnableLeaderOnlyRequests();
        ASSERT_TRUE(service.Begin());
        service.DisableLeaderOnlyRequests();
        std::promise<void> start;
        auto released = start.get_future().share();
        auto drain = std::async(std::launch::async, [&] {
            released.wait();
            service.WaitForAllLeaderOnlyRequestsToComplete();
        });
        auto finish = std::async(std::launch::async, [&] {
            released.wait();
            service.Finish();
        });
        start.set_value();
        finish.get();
        auto status = drain.wait_for(std::chrono::milliseconds(500));
        if (status != std::future_status::ready) {
            EXPECT_EQ(0, service.active_leader_only_request_count_.load());
            service.leader_only_request_done_cv_.notify_all();
        }
        drain.get();
        ASSERT_EQ(std::future_status::ready, status) << "drain stranded after last request completed, round=" << round;
    }
}

TEST_F(ServiceImplBaseTest, LeadershipLossDrainsBothServicesBeforeCampaignResumes) {
    auto backend = std::make_shared<CoordinationMemoryBackend>();
    ASSERT_EQ(EC_OK, backend->Init(StandardUri("memory://")));
    LeaderElector elector(backend, "lock", "self", 60000, 10);
    RequestGateForTest meta;
    RequestGateForTest admin;
    meta.DisableLeaderOnlyRequests();
    admin.DisableLeaderOnlyRequests();
    int recoveries = 0;
    int cleanups = 0;
    std::promise<void> cleanup_started;
    std::promise<void> meta_drained;
    elector.SetLeadershipLostHandler([&] {
        meta.DisableLeaderOnlyRequests();
        admin.DisableLeaderOnlyRequests();
    });
    elector.SetBecomeLeaderHandler([&] {
        ++recoveries;
        EXPECT_TRUE(elector.RunIfCurrentPromotionValid([&] {
            meta.EnableLeaderOnlyRequests();
            admin.EnableLeaderOnlyRequests();
        }));
    });
    elector.SetNoLongerLeaderHandler([&] {
        cleanup_started.set_value();
        meta.WaitForAllLeaderOnlyRequestsToComplete();
        meta_drained.set_value();
        admin.WaitForAllLeaderOnlyRequestsToComplete();
        ++cleanups;
    });
    elector.WorkLoop();
    elector.ProcessStateTransitionsForTest();
    ASSERT_TRUE(meta.Begin());
    ASSERT_TRUE(admin.Begin());

    ASSERT_EQ(EC_OK, backend->Unlock("lock", "self"));
    elector.HoldLeader(TimestampUtil::GetCurrentTimeUs());
    // Both business gates close before the cleanup worker starts. Discovery
    // requests remain available, and previously accepted requests still drain.
    EXPECT_FALSE(meta.Begin());
    EXPECT_FALSE(admin.Begin());
    EXPECT_TRUE(meta.Begin(false));
    meta.Finish(false);
    auto cleanup = std::async(std::launch::async, [&] { elector.ProcessStateTransitionsForTest(); });
    EXPECT_EQ(std::future_status::ready, cleanup_started.get_future().wait_for(std::chrono::seconds(5)));
    for (int round = 0; round < 100; ++round) {
        elector.WorkLoop();
    }
    EXPECT_FALSE(elector.IsLeader());
    EXPECT_EQ(RoleState::DEMOTING, elector.GetRoleState());
    EXPECT_EQ(std::future_status::timeout, cleanup.wait_for(std::chrono::milliseconds(50)));

    meta.Finish();
    EXPECT_EQ(std::future_status::ready, meta_drained.get_future().wait_for(std::chrono::seconds(5)));
    EXPECT_EQ(std::future_status::timeout, cleanup.wait_for(std::chrono::milliseconds(50)));
    admin.Finish();
    auto status = cleanup.wait_for(std::chrono::seconds(5));
    if (status != std::future_status::ready) {
        meta.leader_only_request_done_cv_.notify_all();
        admin.leader_only_request_done_cv_.notify_all();
    }
    cleanup.get();
    EXPECT_EQ(std::future_status::ready, status);
    EXPECT_EQ(1, cleanups);
    EXPECT_EQ(RoleState::FOLLOWER, elector.GetRoleState());

    elector.WorkLoop();
    elector.ProcessStateTransitionsForTest();
    EXPECT_EQ(2, recoveries);
    EXPECT_TRUE(meta.Begin());
    EXPECT_TRUE(admin.Begin());
    meta.Finish();
    admin.Finish();
}
