#include <chrono>
#include <future>
#include <shared_mutex>
#include <string>
#include <thread>

#include "src/master/common/timestamp_util.h"
#include "src/master/common/unittest.h"
#include "src/master/config/leader_elector.h"
#include "src/master/config/registry_manager.h"
#include "src/master/manager/cache_manager.h"
#include "src/master/manager/reclaimer_task_supervisor.h"
#include "src/master/manager/schedule_plan_executor.h"
#include "src/master/service/admin_service_impl.h"
#include "src/master/service/kv_meta_service_impl.h"
#include "src/master/service/meta_service_impl.h"
#include "src/master/service/server.h"
#include "src/master/service/service_request_executor.h"

using namespace kv_cache_manager;
using namespace std::chrono_literals;

class ServerLifecycleTest : public TESTBASE {
protected:
    void TearDown() override {
        if (server_initialized_) {
            server_.Stop();
        }
    }

    bool StartRpcServer(bool enable_kv_meta) {
        ServerConfig config;
        if (!config.Parse("",
                          {{"kvcm.service.rpc_port", "0"},
                           {"kvcm.service.admin_rpc_port", "0"},
                           {"kvcm.kv_meta.enabled", enable_kv_meta ? "true" : "false"}}) ||
            !server_.Init(config)) {
            return false;
        }
        server_initialized_ = true;
        // Exercise the listener without starting background leader election.
        // The production Start() initializes its request executor first.
        server_.request_executor_ = std::make_shared<ServiceRequestExecutor>();
        return server_.request_executor_->Init(1, 8) && server_.StartRpcServer();
    }

    void GrantLeaseWithPendingWrite() {
        server_.leader_elector_->role_state_.store(RoleState::LEADER);
        server_.leader_elector_->lock_acquired_.store(true);
        server_.leader_elector_->lease_expiration_time_us_.store(TimestampUtil::GetCurrentTimeUs() + 60000000);
        server_.meta_impl_->EnableLeaderOnlyRequests();
        server_.admin_impl_->EnableLeaderOnlyRequests();
        server_.cache_manager_->write_location_manager_->Put("pending", {1}, {"location"}, 60, [](auto) {});
    }

    bool WaitForWriteDrain() const {
        const auto deadline = std::chrono::steady_clock::now() + 2s;
        while (!server_.meta_impl_->draining_writes_.load()) {
            if (std::chrono::steady_clock::now() >= deadline) {
                return false;
            }
            std::this_thread::sleep_for(1ms);
        }
        return true;
    }

    Server server_;
    bool server_initialized_ = false;
};

TEST_F(ServerLifecycleTest, KvMetaAndFixedBlockMetaSharePrimaryRpcListener) {
    ASSERT_TRUE(StartRpcServer(true));

    EXPECT_NE(nullptr, server_.rpc_server_);
    EXPECT_NE(nullptr, server_.meta_service_);
    EXPECT_NE(nullptr, server_.kv_meta_service_);
    EXPECT_EQ(nullptr, server_.admin_rpc_server_);
}

TEST_F(ServerLifecycleTest, DisabledKvMetaDoesNotAlterPrimaryMetaListener) {
    ASSERT_TRUE(StartRpcServer(false));

    EXPECT_NE(nullptr, server_.rpc_server_);
    EXPECT_NE(nullptr, server_.meta_service_);
    EXPECT_EQ(nullptr, server_.kv_meta_service_);
    EXPECT_EQ(nullptr, server_.kv_meta_manager_);
}

TEST_F(ServerLifecycleTest, LeadershipLossImmediatelyClosesKvMetaAdmission) {
    ASSERT_TRUE(StartRpcServer(true));
    server_.kv_meta_impl_->EnableLeaderOnlyRequests();
    ASSERT_TRUE(server_.kv_meta_impl_->is_accepting_leader_only_requests_.load());

    ASSERT_TRUE(server_.leader_elector_->leadership_lost_handler_);
    server_.leader_elector_->leadership_lost_handler_();

    EXPECT_FALSE(server_.kv_meta_impl_->is_accepting_leader_only_requests_.load());
    EXPECT_FALSE(server_.meta_impl_->draining_writes_.load());
}

TEST_F(ServerLifecycleTest, PromotionPropagatesBackendLeaseToWritePublication) {
    ASSERT_TRUE(StartRpcServer(false));
    auto &elector = *server_.leader_elector_;
    // The coordination backend supplies the term, as with a Nacos lease.
    auto lease = std::make_shared<Lease>([] { return 1; });
    lease->Grant(1, 100);
    elector.lease_ = lease;
    elector.role_state_.store(RoleState::PROMOTING);
    elector.lock_acquired_.store(true);
    elector.lease_expiration_time_us_.store(TimestampUtil::GetCurrentTimeUs() + 60000000);
    ASSERT_TRUE(server_.OnBecomeLeader());
    ASSERT_TRUE(server_.cache_manager_->IsWriteTermCurrent());

    lease->Revoke();
    lease->Grant(2, 200);
    EXPECT_TRUE(elector.CurrentTerm().IsValid());
    EXPECT_FALSE(server_.cache_manager_->IsWriteTermCurrent());
    elector.lock_acquired_.store(false);
    server_.OnNoLongerLeader();
}

TEST_F(ServerLifecycleTest, StopBeforePromotionPermanentlyClosesStartAdmission) {
    ASSERT_TRUE(StartRpcServer(false));
    auto &elector = *server_.leader_elector_;
    elector.role_state_.store(RoleState::FOLLOWER);
    elector.lock_acquired_.store(true);
    elector.lease_expiration_time_us_.store(TimestampUtil::GetCurrentTimeUs() + 60000000);
    server_.DrainWriteSessions(10ms);
    // A promotion callback can finish after the shutdown thread checked the role.
    server_.meta_impl_->EnableLeaderOnlyRequests(elector.CurrentTerm());
    EXPECT_TRUE(server_.meta_impl_->draining_writes_.load());
    elector.lock_acquired_.store(false);
}

TEST_F(ServerLifecycleTest, StopWithdrawsAdminReadinessWhileWaitingForPendingWrite) {
    ASSERT_TRUE(StartRpcServer(false));
    GrantLeaseWithPendingWrite();
    auto stopped = std::async(std::launch::async, [this] { server_.Stop(); });
    ASSERT_TRUE(WaitForWriteDrain());
    EXPECT_FALSE(server_.admin_impl_->is_accepting_leader_only_requests_.load());
    EXPECT_TRUE(server_.meta_impl_->is_accepting_leader_only_requests_.load());
    EXPECT_EQ(std::future_status::timeout, stopped.wait_for(0ms));
    WriteLocationManager::WriteLocationInfo info;
    EXPECT_TRUE(server_.cache_manager_->write_location_manager_->GetAndDelete("pending", info));
    stopped.get();
}

TEST_F(ServerLifecycleTest, StopKeepsTheClosedQueueReachableForLateRequests) {
    ASSERT_TRUE(StartRpcServer(false));
    GrantLeaseWithPendingWrite();
    auto executor = server_.request_executor_;
    auto complete = [](ServiceRequestExecutor::CompletionToken) {};
    ASSERT_EQ(ServiceRequestExecutor::SubmitResult::kAccepted, executor->TrySubmit({complete, complete}));
    executor->Drain();
    auto stopped = std::async(std::launch::async, [this] { server_.Stop(); });
    ASSERT_TRUE(WaitForWriteDrain());
    WriteLocationManager::WriteLocationInfo info;
    ASSERT_TRUE(server_.cache_manager_->write_location_manager_->GetAndDelete("pending", info));
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (!executor->RejectIfUnavailable() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(1ms);
    }
    ASSERT_GT(executor->GetSnapshot().rejected, 0u);
    // Late calls hit the closed admission gate while gRPC can still reply.
    EXPECT_EQ(std::future_status::timeout, stopped.wait_for(30ms));
    EXPECT_EQ(ServiceRequestExecutor::SubmitResult::kClosed, *executor->RejectIfUnavailable());
    EXPECT_EQ(std::future_status::ready, stopped.wait_for(2s));
    stopped.get();
}

TEST_F(ServerLifecycleTest, StopDrainsWritesAdmittedBeforePromotionIsPublished) {
    ASSERT_TRUE(StartRpcServer(false));
    GrantLeaseWithPendingWrite();
    server_.leader_elector_->role_state_.store(RoleState::PROMOTING);
    auto drain = std::async(std::launch::async, [this] { server_.DrainWriteSessions(3s); });
    ASSERT_TRUE(WaitForWriteDrain());
    EXPECT_EQ(std::future_status::timeout, drain.wait_for(0ms));
    server_.leader_elector_->role_state_.store(RoleState::LEADER);
    WriteLocationManager::WriteLocationInfo info;
    EXPECT_TRUE(server_.cache_manager_->write_location_manager_->GetAndDelete("pending", info));
    EXPECT_EQ(std::future_status::ready, drain.wait_for(1s));
    drain.get();
    server_.leader_elector_->lock_acquired_.store(false);
}

TEST_F(ServerLifecycleTest, LostLeaseInterruptsWriteDrainWithoutWaitingForTimeout) {
    ASSERT_TRUE(StartRpcServer(false));
    GrantLeaseWithPendingWrite();
    auto drain = std::async(std::launch::async, [this] { server_.DrainWriteSessions(5s); });
    ASSERT_TRUE(WaitForWriteDrain());
    server_.leader_elector_->lock_acquired_.store(false);
    server_.leader_elector_->leadership_lost_handler_();
    EXPECT_FALSE(server_.meta_impl_->is_accepting_leader_only_requests_.load());
    EXPECT_EQ(std::future_status::ready, drain.wait_for(1s));
    drain.get();
    EXPECT_TRUE(server_.cache_manager_->HasPendingWriteSessions());
}

TEST_F(ServerLifecycleTest, WriteDrainRequiresValidLeaseAndIsBoundedForAbandonedSessions) {
    ASSERT_TRUE(StartRpcServer(false));
    GrantLeaseWithPendingWrite();
    auto &expiration = server_.leader_elector_->lease_expiration_time_us_;
    const auto valid_until = expiration.exchange(TimestampUtil::GetCurrentTimeUs());
    server_.DrainWriteSessions(10ms);
    EXPECT_TRUE(server_.meta_impl_->draining_writes_.load());
    EXPECT_TRUE(server_.cache_manager_->HasPendingWriteSessions());

    expiration.store(valid_until);
    const auto begin = std::chrono::steady_clock::now();
    server_.DrainWriteSessions(20ms);
    const auto elapsed = std::chrono::steady_clock::now() - begin;
    EXPECT_GE(elapsed, 20ms);
    EXPECT_LT(elapsed, 1s);
    EXPECT_TRUE(server_.meta_impl_->draining_writes_.load());
    EXPECT_TRUE(server_.cache_manager_->HasPendingWriteSessions());
    server_.leader_elector_->lock_acquired_.store(false);
}

TEST_F(ServerLifecycleTest, DemotionWaitsOnlyForItsBudgetButKeepsRegistryUntilDeleteCompletes) {
    ASSERT_TRUE(StartRpcServer(false));
    auto elector = server_.leader_elector_;
    elector->role_state_.store(RoleState::LEADER);
    server_.registry_manager_->recover_complete_.store(true);
    auto cell = std::make_shared<ReclaimerTaskSupervisor::ReclaimerTaskSupervisorCell>();
    std::promise<PlanExecuteResult> deletion;
    cell->result = deletion.get_future();
    server_.cache_manager_->reclaimer_task_supervisor_->cell_queue_.Push(cell);

    // An outstanding delete must not pin the election thread or allow another
    // term on this process. Always release the promise before joining.
    auto demote = std::async(std::launch::async, [elector] { return elector->ReconcileState(); });
    EXPECT_EQ(std::future_status::ready, demote.wait_for(3s));
    EXPECT_TRUE(server_.registry_manager_->recover_complete_.load());
    EXPECT_FALSE(elector->IsStableState());
    {
        std::lock_guard lock(elector->transition_mutex_);
        EXPECT_FALSE(elector->CanCampaignLocked(TimestampUtil::GetCurrentTimeUs()));
    }
    deletion.set_value({EC_OK, ""});
    EXPECT_TRUE(demote.get());
    EXPECT_TRUE(elector->WaitForStableState(3000));
    EXPECT_FALSE(server_.registry_manager_->recover_complete_.load());
    std::lock_guard lock(elector->transition_mutex_);
    EXPECT_TRUE(elector->CanCampaignLocked(TimestampUtil::GetCurrentTimeUs()));
}

TEST_F(ServerLifecycleTest, StopCanCloseRpcWhileADeferredPruneStillHoldsItsLease) {
    ASSERT_TRUE(StartRpcServer(false));
    auto elector = server_.leader_elector_;
    elector->role_state_.store(RoleState::LEADER);
    server_.registry_manager_->recover_complete_.store(true);
    auto executor = server_.cache_manager_->schedule_plan_executor();
    std::shared_lock prune(executor->deferred_prune_lifecycle_mutex_);
    auto demote = std::async(std::launch::async, [elector] { return elector->ReconcileState(); });
    const auto status = demote.wait_for(3s);
    EXPECT_EQ(std::future_status::ready, status);
    std::future<void> stopped;
    if (status == std::future_status::ready) {
        stopped = std::async(std::launch::async, [this] { server_.Stop(); });
        EXPECT_EQ(std::future_status::ready, stopped.wait_for(3s));
    }
    EXPECT_TRUE(server_.registry_manager_->recover_complete_.load());
    EXPECT_FALSE(elector->IsStableState());
    prune.unlock();
    EXPECT_TRUE(demote.get());
    if (stopped.valid()) {
        stopped.get();
    }
    EXPECT_TRUE(elector->WaitForStableState(3000));
    EXPECT_FALSE(server_.registry_manager_->recover_complete_.load());
}

TEST_F(ServerLifecycleTest, ServerInitPropagatesWriteLocationManagerShardConfig) {
    ServerConfig config;
    ASSERT_TRUE(config.Parse("",
                             {{"kvcm.service.rpc_port", "0"},
                              {"kvcm.service.admin_rpc_port", "0"},
                              {"kvcm.write_location_manager.session_shard_count", "37"},
                              {"kvcm.write_location_manager.location_shard_count", "100"}}));
    ASSERT_TRUE(server_.Init(config));
    server_initialized_ = true;
    ASSERT_NE(nullptr, server_.cache_manager_);
    ASSERT_NE(nullptr, server_.cache_manager_->write_location_manager_);
    EXPECT_EQ(64u, server_.cache_manager_->write_location_manager_->session_shard_count());
    EXPECT_EQ(128u, server_.cache_manager_->write_location_manager_->location_shard_count());

    // CacheManager::Init rejects out-of-range WriteLocationManager::Config directly.
    auto metrics = std::make_shared<MetricsRegistry>();
    auto registry = std::make_shared<RegistryManager>("", metrics);
    ASSERT_TRUE(registry->Init());
    CacheManager invalid_cm(metrics, registry);
    EXPECT_FALSE(
        invalid_cm.Init(8, 100, 1000, 1000, 100, 16, {}, 3, 4, 256, 128, {}, {}, WriteLocationManager::Config{0, 128}));
}
