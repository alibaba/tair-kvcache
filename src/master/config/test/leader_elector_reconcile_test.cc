#include <atomic>
#include <chrono>
#include <condition_variable>
#include <future>
#include <gtest/gtest.h>
#include <memory>
#include <mutex>
#include <stdexcept>

#include "src/master/common/standard_uri.h"
#include "src/master/common/unittest.h"
#include "src/master/config/coordination_memory_backend.h"
#include "src/master/config/leader_elector.h"
#include "src/master/config/node_endpoint_info.h"

using namespace kv_cache_manager;

namespace {

// Control callback/RPC completion without relying on scheduling sleeps.
class BlockingPoint {
public:
    void Block() {
        std::unique_lock lock(mutex_);
        entered_ = true;
        cv_.notify_all();
        EXPECT_TRUE(cv_.wait_for(lock, std::chrono::seconds(10), [this] { return released_; }));
    }
    bool WaitEntered() {
        std::unique_lock lock(mutex_);
        return cv_.wait_for(lock, std::chrono::seconds(5), [this] { return entered_; });
    }
    void Release() {
        std::lock_guard lock(mutex_);
        released_ = true;
        cv_.notify_all();
    }

private:
    std::mutex mutex_;
    std::condition_variable cv_;
    bool entered_ = false;
    bool released_ = false;
};

class ControlledCoordinationBackend : public CoordinationMemoryBackend {
public:
    ErrorCode TryLock(const std::string &key, const std::string &value, int64_t ttl) override {
        ++campaigns;
        if (before_try) {
            before_try();
        }
        return CoordinationMemoryBackend::TryLock(key, value, ttl);
    }
    ErrorCode RenewLock(const std::string &key, const std::string &value, int64_t ttl) override {
        ++renewals;
        if (renew_error != EC_OK) {
            return renew_error;
        }
        ErrorCode ec = CoordinationMemoryBackend::RenewLock(key, value, ttl);
        if (after_renew) {
            after_renew();
        }
        return ec;
    }
    ErrorCode GetLockHolder(const std::string &key, std::string &value, int64_t &expiration) override {
        if (before_get) {
            before_get();
        }
        ErrorCode ec = CoordinationMemoryBackend::GetLockHolder(key, value, expiration);
        if (after_get) {
            after_get();
        }
        return ec;
    }
    ErrorCode Unlock(const std::string &key, const std::string &value) override {
        if (before_unlock) {
            before_unlock();
        }
        if (unlock_error != EC_OK) {
            return unlock_error;
        }
        return CoordinationMemoryBackend::Unlock(key, value);
    }
    ErrorCode UpdateEpochLease(
        const std::string &key, const std::string &owner, LeaseAction action, int64_t ttl, uint64_t &epoch) override {
        if (action == LeaseAction::Release) {
            ++epoch_releases;
            if (before_epoch_release) {
                before_epoch_release();
            }
            if (epoch_release_error != EC_OK) {
                return epoch_release_error;
            }
        }
        const auto result = CoordinationMemoryBackend::UpdateEpochLease(key, owner, action, ttl, epoch);
        if (action == LeaseAction::Renew && after_epoch_renew) {
            after_epoch_renew();
        }
        return result;
    }
    std::atomic<int> campaigns{0};
    std::atomic<int> renewals{0};
    std::atomic<int> epoch_releases{0};
    ErrorCode renew_error = EC_OK;
    ErrorCode unlock_error = EC_OK;
    ErrorCode epoch_release_error = EC_OK;
    std::function<void()> before_try;
    std::function<void()> after_renew;
    std::function<void()> before_get;
    std::function<void()> after_get;
    std::function<void()> before_unlock;
    std::function<void()> before_epoch_release;
    std::function<void()> after_epoch_renew;
};

} // namespace

class LeaderReconcileTest : public TESTBASE {
protected:
    void SetUp() override {
        backend = std::make_shared<ControlledCoordinationBackend>();
        ASSERT_EQ(EC_OK, backend->Init(StandardUri("memory://")));
        elector = std::make_shared<LeaderElector>(backend, "lock", "self", 60000, 10);
        elector->SetLeadershipLostHandler([this] { ready = false; });
        elector->SetBecomeLeaderHandler([this] {
            ++recoveries;
            elector->RunIfCurrentPromotionValid([this] { ready = true; });
        });
        elector->SetNoLongerLeaderHandler([this] { ++cleanups; });
    }
    void TearDown() override { elector->Stop(); }
    void Acquire() { elector->WorkLoop(); }
    void Reconcile() { elector->ProcessStateTransitionsForTest(); }
    void LoseLock() {
        EXPECT_EQ(EC_OK, backend->Unlock("lock", "self"));
        elector->HoldLeader(TimestampUtil::GetCurrentTimeUs());
        EXPECT_FALSE(elector->IsLeader());
        EXPECT_FALSE(ready);
    }
    void ExpectBackendUnlocked() {
        std::string holder;
        int64_t expiration;
        EXPECT_EQ(EC_NOENT, backend->GetLockHolder("lock", holder, expiration));
    }
    std::shared_ptr<ControlledCoordinationBackend> backend;
    std::shared_ptr<LeaderElector> elector;
    std::atomic<bool> ready{false};
    std::atomic<int> recoveries{0};
    std::atomic<int> cleanups{0};
};

TEST_F(LeaderReconcileTest, LockChurnBeforeRecoveryCoalescesWithoutStaleCallbacks) {
    for (int i = 0; i < 200; ++i) {
        Acquire();
        EXPECT_FALSE(elector->IsStableState());
        LoseLock();
    }
    Reconcile();
    EXPECT_EQ(0, recoveries);
    EXPECT_EQ(0, cleanups);
    EXPECT_TRUE(elector->IsStableState());
    Acquire();
    Reconcile();
    EXPECT_TRUE(ready);
    EXPECT_EQ(RoleState::LEADER, elector->GetRoleState());
    EXPECT_EQ(1, recoveries);
}

TEST_F(LeaderReconcileTest, DisabledCampaignStillDiscoversCurrentLeader) {
    elector->SetCampaignEnabled(false);
    EXPECT_EQ(EC_OK, backend->TryLock("lock", "other", 60000));
    const auto campaigns = backend->campaigns.load();
    Acquire();
    EXPECT_EQ(campaigns, backend->campaigns.load());
    EXPECT_EQ("other", elector->GetLeaderNodeID());
    EXPECT_FALSE(elector->IsLeader());
}

TEST_F(LeaderReconcileTest, DisablingCampaignRejectsAnInflightAcquisition) {
    backend->before_try = [this] { elector->SetCampaignEnabled(false); };
    Acquire();
    EXPECT_FALSE(elector->IsLeader());
    ExpectBackendUnlocked();
    Reconcile();
    EXPECT_EQ(0, recoveries.load());
}

TEST_F(LeaderReconcileTest, DisablingCampaignKeepsCurrentLeaseButPreventsReacquisition) {
    Acquire();
    Reconcile();
    ASSERT_TRUE(ready);
    elector->SetCampaignEnabled(false);
    const auto renewals = backend->renewals.load();
    elector->HoldLeader(TimestampUtil::GetCurrentTimeUs());
    EXPECT_GT(backend->renewals.load(), renewals);
    EXPECT_TRUE(elector->IsLeader());
    LoseLock();
    Reconcile();
    const auto campaigns = backend->campaigns.load();
    Acquire();
    EXPECT_EQ(campaigns, backend->campaigns.load());
    EXPECT_FALSE(elector->IsLeader());
}

TEST_F(LeaderReconcileTest, CurrentLeaseEpochIsAvailableBeforeReady) {
    elector->ConfigurePromotion(
        [this] {
            EXPECT_EQ(73u, elector->CurrentLeaseEpoch());
            EXPECT_EQ(0u, elector->ReadyEpoch());
            return true;
        },
        [](uint64_t, bool) {});
    const auto now = TimestampUtil::GetCurrentTimeUs();
    ASSERT_TRUE(elector->AcceptLease(now, now + 60000000, 0, 73));
    EXPECT_EQ(73u, elector->CurrentLeaseEpoch());
    EXPECT_EQ(0u, elector->ReadyEpoch());
    Reconcile();
    EXPECT_EQ(73u, elector->ReadyEpoch());
    elector->DoDemote(now);
    EXPECT_EQ(0u, elector->CurrentLeaseEpoch());
}

TEST_F(LeaderReconcileTest, LossDuringRecoveryBlocksCampaignThroughCleanupAndRecoversAgain) {
    BlockingPoint recovery;
    BlockingPoint cleanup;
    elector->SetBecomeLeaderHandler([&] {
        ++recoveries;
        recovery.Block();
        EXPECT_FALSE(elector->RunIfCurrentPromotionValid([&] { ready = true; }));
    });
    elector->SetNoLongerLeaderHandler([&] {
        ++cleanups;
        cleanup.Block();
    });
    Acquire();
    auto worker = std::async(std::launch::async, [&] { Reconcile(); });
    EXPECT_TRUE(recovery.WaitEntered());
    EXPECT_EQ(RoleState::PROMOTING, elector->GetRoleState());
    LoseLock();
    // Another node can acquire and be discovered before the old recovery returns.
    EXPECT_EQ(EC_OK, backend->TryLock("lock", "other", 60000));
    int campaigns = backend->campaigns;
    for (int i = 0; i < 100; ++i) {
        Acquire();
    }
    EXPECT_EQ(campaigns, backend->campaigns);
    EXPECT_EQ("other", elector->GetLeaderNodeID());
    recovery.Release();
    EXPECT_TRUE(cleanup.WaitEntered());
    EXPECT_EQ(RoleState::DEMOTING, elector->GetRoleState());
    for (int i = 0; i < 100; ++i) {
        Acquire();
    }
    EXPECT_EQ(campaigns, backend->campaigns);
    EXPECT_EQ("other", elector->GetLeaderNodeID());
    cleanup.Release();
    worker.get();
    EXPECT_EQ(1, recoveries);
    EXPECT_EQ(1, cleanups);
    EXPECT_EQ(RoleState::FOLLOWER, elector->GetRoleState());
    EXPECT_EQ(EC_OK, backend->Unlock("lock", "other"));
    elector->SetBecomeLeaderHandler([&] {
        ++recoveries;
        EXPECT_TRUE(elector->RunIfCurrentPromotionValid([&] { ready = true; }));
    });
    Acquire();
    Reconcile();
    EXPECT_TRUE(ready);
    EXPECT_EQ(2, recoveries);
}

TEST_F(LeaderReconcileTest, ServingLossClosesGateBeforeCleanupAndDoesNotCampaignWhileCleaning) {
    Acquire();
    Reconcile();
    ASSERT_TRUE(ready);
    LoseLock();
    EXPECT_FALSE(elector->WaitForStableState(0));
    EXPECT_EQ(EC_OK, backend->TryLock("lock", "other", 60000));
    int campaigns = backend->campaigns;
    Acquire();
    EXPECT_EQ(RoleState::LEADER, elector->GetRoleState()); // Cleanup has not started yet.
    EXPECT_EQ("other", elector->GetLeaderNodeID());
    EXPECT_EQ(campaigns, backend->campaigns);
    BlockingPoint cleanup;
    elector->SetNoLongerLeaderHandler([&] {
        ++cleanups;
        cleanup.Block();
    });
    auto worker = std::async(std::launch::async, [&] { Reconcile(); });
    EXPECT_TRUE(cleanup.WaitEntered());
    EXPECT_EQ(EC_OK, backend->Unlock("lock", "other"));
    Acquire();
    EXPECT_TRUE(elector->GetLeaderNodeID().empty());
    EXPECT_EQ(campaigns, backend->campaigns);
    EXPECT_EQ(EC_OK, backend->TryLock("lock", "other", 60000));
    campaigns = backend->campaigns;
    for (int i = 0; i < 100; ++i) {
        Acquire();
    }
    EXPECT_EQ(campaigns, backend->campaigns);
    EXPECT_EQ("other", elector->GetLeaderNodeID());
    cleanup.Release();
    worker.get();
    EXPECT_EQ(EC_OK, backend->Unlock("lock", "other"));
    Acquire();
    Reconcile();
    EXPECT_TRUE(ready);
    EXPECT_EQ(2, recoveries);
    EXPECT_EQ(1, cleanups);
}

TEST_F(LeaderReconcileTest, DelayedAcquisitionAfterDemoteIsReleasedWithoutRecovery) {
    BlockingPoint acquisition;
    backend->before_try = [&] { acquisition.Block(); };
    auto rpc = std::async(std::launch::async, [&] { Acquire(); });
    EXPECT_TRUE(acquisition.WaitEntered());
    elector->Demote();
    acquisition.Release();
    rpc.get();
    Reconcile();
    EXPECT_FALSE(elector->IsLeader());
    EXPECT_EQ(0, recoveries);
    ExpectBackendUnlocked();
    backend->before_try = {};
    Acquire();
    Reconcile();
    EXPECT_TRUE(ready);
}

TEST_F(LeaderReconcileTest, SuccessfulLateRenewalCannotResurrectExpiredRound) {
    Acquire();
    Reconcile();
    int64_t expiration = elector->GetLeaseExpirationTime();
    BlockingPoint renewal;
    backend->after_renew = [&] { renewal.Block(); };
    auto rpc = std::async(std::launch::async, [&] { elector->HoldLeader(TimestampUtil::GetCurrentTimeUs()); });
    EXPECT_TRUE(renewal.WaitEntered());
    EXPECT_FALSE(elector->DoCheckLeaseTimeout(expiration + 1));
    EXPECT_FALSE(ready);
    Reconcile();
    renewal.Release();
    rpc.get();
    EXPECT_FALSE(elector->IsLeader());
    EXPECT_EQ(-1, elector->GetLeaseExpirationTime());
    ExpectBackendUnlocked();
    backend->after_renew = {};
    Acquire();
    Reconcile();
    EXPECT_TRUE(ready);
    EXPECT_EQ(2, recoveries);
}

TEST_F(LeaderReconcileTest, PublicationChecksExpiryWithoutWaitingForLeaseCheckThread) {
    elector->SetBecomeLeaderHandler([&] {
        ++recoveries;
        // Simulate expiry immediately before opening the request gate.
        elector->lease_expiration_time_us_.store(TimestampUtil::GetCurrentTimeUs() - 1);
        EXPECT_FALSE(elector->RunIfCurrentPromotionValid([&] { ready = true; }));
    });
    Acquire();
    Reconcile();
    EXPECT_FALSE(ready);
    EXPECT_FALSE(elector->IsLeader());
    EXPECT_EQ(RoleState::FOLLOWER, elector->GetRoleState());
    EXPECT_EQ(1, cleanups);
}

TEST_F(LeaderReconcileTest, GatePublicationAndLossAreSerialized) {
    BlockingPoint publication;
    elector->SetBecomeLeaderHandler([&] {
        elector->RunIfCurrentPromotionValid([&] {
            publication.Block();
            ready = true;
        });
    });
    Acquire();
    int64_t expiration = elector->GetLeaseExpirationTime();
    auto worker = std::async(std::launch::async, [&] { Reconcile(); });
    EXPECT_TRUE(publication.WaitEntered());
    // Loss must close the gate after the publication's critical section.
    std::promise<void> checking;
    auto lease_check = std::async(std::launch::async, [&] {
        checking.set_value();
        elector->DoCheckLeaseTimeout(expiration + 1);
    });
    EXPECT_EQ(std::future_status::ready, checking.get_future().wait_for(std::chrono::seconds(5)));
    EXPECT_EQ(std::future_status::timeout, lease_check.wait_for(std::chrono::milliseconds(50)));
    publication.Release();
    lease_check.get();
    worker.get();
    EXPECT_FALSE(ready);
    EXPECT_FALSE(elector->RunIfCurrentPromotionValid([&] { ready = true; }));
    Reconcile();
    EXPECT_EQ(RoleState::FOLLOWER, elector->GetRoleState());
    EXPECT_EQ(1, cleanups);
}

TEST_F(LeaderReconcileTest, StopWaitsForRecoveryCleanupAndNeverPublishesOldReadiness) {
    BlockingPoint recovery;
    std::promise<void> revoked;
    elector->SetLeadershipLostHandler([&] {
        ready = false;
        revoked.set_value();
    });
    elector->SetBecomeLeaderHandler([&] {
        ++recoveries;
        recovery.Block();
        EXPECT_FALSE(elector->RunIfCurrentPromotionValid([&] { ready = true; }));
    });
    ASSERT_TRUE(elector->Start());
    EXPECT_TRUE(recovery.WaitEntered());
    auto stopped = std::async(std::launch::async, [&] { elector->Stop(); });
    EXPECT_EQ(std::future_status::ready, revoked.get_future().wait_for(std::chrono::seconds(5)));
    recovery.Release();
    stopped.get();
    EXPECT_FALSE(ready);
    EXPECT_EQ(1, cleanups);
    EXPECT_EQ(RoleState::FOLLOWER, elector->GetRoleState());
    ExpectBackendUnlocked();
}

TEST_F(LeaderReconcileTest, StopRejectsAcquisitionStillInFlight) {
    BlockingPoint acquisition;
    backend->before_try = [&] { acquisition.Block(); };
    ASSERT_TRUE(elector->Start());
    EXPECT_TRUE(acquisition.WaitEntered());
    auto stopped = std::async(std::launch::async, [&] { elector->Stop(); });
    {
        std::unique_lock lock(elector->transition_mutex_);
        EXPECT_TRUE(elector->transition_cv_.wait_for(
            lock, std::chrono::seconds(5), [&] { return elector->stop_flag_.load(); }));
    }
    acquisition.Release();
    stopped.get();
    EXPECT_EQ(0, recoveries);
    EXPECT_EQ(0, cleanups);
    EXPECT_FALSE(elector->IsLeader());
    ExpectBackendUnlocked();
}

TEST_F(LeaderReconcileTest, FencedPromotionExceptionReleasesEpochAndBacksOff) {
    std::vector<std::pair<uint64_t, bool>> reports;
    elector->ConfigurePromotion([]() -> bool { throw std::runtime_error("recover failed"); },
                                [&](uint64_t epoch, bool serving) { reports.emplace_back(epoch, serving); });
    Acquire();
    Reconcile();
    ASSERT_EQ(2u, reports.size());
    EXPECT_GT(reports.front().first, 0u);
    EXPECT_FALSE(reports.front().second);
    EXPECT_EQ(0u, reports.back().first);
    EXPECT_FALSE(reports.back().second);
    EXPECT_EQ(0u, elector->ReadyEpoch());
    EXPECT_EQ(RoleState::FOLLOWER, elector->GetRoleState());
    EXPECT_EQ(1, cleanups);
    Acquire();
    EXPECT_FALSE(elector->IsLeader());
    uint64_t next = 0;
    EXPECT_EQ(EC_OK,
              backend->UpdateEpochLease("lock", "backup", CoordinationBackend::LeaseAction::Acquire, 60000, next));
    EXPECT_GT(next, reports.front().first);
}

TEST_F(LeaderReconcileTest, StalledPromotionReleasesLeaseBeforeCallbackReturns) {
    BlockingPoint recovery;
    std::atomic<bool> published{false};
    elector->ConfigurePromotion(
        [&] {
            const auto epoch = elector->CurrentLeaseEpoch();
            EXPECT_TRUE(elector->AdvancePromotion(epoch));
            recovery.Block();
            EXPECT_FALSE(elector->AdvancePromotion(epoch));
            EXPECT_FALSE(elector->RunIfCurrentPromotionValid([&] { ready = true; }));
            return true;
        },
        [&](uint64_t, bool serving) { published = published || serving; });
    Acquire();
    const auto first = elector->CurrentLeaseEpoch();
    auto worker = std::async(std::launch::async, [&] { Reconcile(); });
    EXPECT_TRUE(recovery.WaitEntered());
    // No deadline extension from renewals alone, even when each one succeeds.
    elector->HoldLeader(elector->LeaseNowUs());
    {
        std::lock_guard guard(elector->transition_mutex_);
        elector->promotion_progress_us_ -= 2 * elector->lease_timeout_us_;
    }
    backend->after_epoch_renew = [] { ADD_FAILURE() << "renewed a stalled promotion"; };
    elector->HoldLeader(elector->LeaseNowUs());
    backend->after_epoch_renew = {};
    EXPECT_FALSE(elector->DoCheckLeaseTimeout(elector->LeaseNowUs()));
    EXPECT_FALSE(elector->IsLeader());
    EXPECT_EQ(1, backend->epoch_releases);
    uint64_t next = 0;
    EXPECT_EQ(EC_OK,
              backend->UpdateEpochLease("lock", "backup", CoordinationBackend::LeaseAction::Acquire, 60000, next));
    EXPECT_GT(next, first);
    recovery.Release();
    worker.get();
    EXPECT_FALSE(published);
    EXPECT_FALSE(ready);
    EXPECT_EQ(0u, elector->ServingEpoch());
    EXPECT_EQ(1, cleanups);
    EXPECT_EQ(RoleState::FOLLOWER, elector->GetRoleState());
    EXPECT_EQ(EC_OK, backend->UpdateEpochLease("lock", "backup", CoordinationBackend::LeaseAction::Renew, 60000, next));
}

TEST_F(LeaderReconcileTest, OnlyCurrentTermProgressExtendsThePromotionBudget) {
    elector->ConfigurePromotion(
        [&] {
            const auto epoch = elector->CurrentLeaseEpoch();
            for (int step = 0; step < 3; ++step) {
                elector->promotion_progress_us_ -= elector->lease_timeout_us_;
                const auto previous = elector->promotion_progress_us_;
                EXPECT_FALSE(elector->AdvancePromotion(epoch + 1));
                EXPECT_EQ(previous, elector->promotion_progress_us_);
                EXPECT_TRUE(elector->AdvancePromotion(epoch));
                EXPECT_GT(elector->promotion_progress_us_, previous);
            }
            return true;
        },
        [](uint64_t, bool) {});
    Acquire();
    Reconcile();
    EXPECT_NE(0u, elector->ServingEpoch());
    EXPECT_FALSE(elector->AdvancePromotion(elector->ServingEpoch()));
    EXPECT_EQ(-1, elector->promotion_progress_us_);
}

TEST_F(LeaderReconcileTest, LatePromotionCannotPublishBetweenLeaseChecks) {
    elector->ConfigurePromotion(
        [&] {
            const auto epoch = elector->CurrentLeaseEpoch();
            elector->promotion_progress_us_ -= 2 * elector->lease_timeout_us_;
            EXPECT_EQ(0u, elector->CurrentLeaseEpoch());
            EXPECT_FALSE(elector->AdvancePromotion(epoch));
            EXPECT_FALSE(elector->RunIfCurrentPromotionValid([&] { ready = true; }));
            return true;
        },
        [](uint64_t, bool serving) { EXPECT_FALSE(serving); });
    Acquire();
    Reconcile();
    EXPECT_FALSE(ready);
    EXPECT_EQ(1, backend->epoch_releases);
    EXPECT_EQ(1, cleanups);
    ExpectBackendUnlocked();
}

TEST_F(LeaderReconcileTest, FailedOrdinaryPromotionReleasesLockAndRecampaignsAfterCleanup) {
    elector->ConfigurePromotion([&] { return ++recoveries == 2; });
    Acquire();
    Reconcile();
    ExpectBackendUnlocked();
    EXPECT_EQ(1, cleanups);
    EXPECT_EQ(RoleState::FOLLOWER, elector->GetRoleState());
    Acquire();
    EXPECT_FALSE(elector->IsLeader());
    elector->next_can_campaign_time_us_.store(0);
    Acquire();
    Reconcile();
    EXPECT_EQ(RoleState::LEADER, elector->GetRoleState());
}

TEST_F(LeaderReconcileTest, CallbackExceptionsStillReleaseLockAndFinishCleanup) {
    elector->SetBecomeLeaderHandler([] { throw std::runtime_error("recover failed"); });
    elector->SetNoLongerLeaderHandler([] { throw std::runtime_error("cleanup failed"); });
    Acquire();
    Reconcile();
    ExpectBackendUnlocked();
    EXPECT_FALSE(ready);
    EXPECT_EQ(RoleState::FOLLOWER, elector->GetRoleState());
}

TEST_F(LeaderReconcileTest, TransientRenewErrorWithinLeaseDoesNotInvalidateRecovery) {
    Acquire();
    backend->renew_error = EC_ERROR;
    elector->HoldLeader(TimestampUtil::GetCurrentTimeUs());
    Reconcile();
    EXPECT_TRUE(ready);
    EXPECT_TRUE(elector->IsLeader());
    EXPECT_EQ(0, cleanups);
}

TEST_F(LeaderReconcileTest, RenewalWaitingForStateMutexCannotCommitExpiredLease) {
    elector->lease_timeout_us_ = 200000;
    Acquire();
    Reconcile();
    ASSERT_TRUE(ready);
    BlockingPoint renewal;
    backend->after_renew = [&] { renewal.Block(); };
    auto rpc = std::async(std::launch::async, [&] { elector->HoldLeader(TimestampUtil::GetCurrentTimeUs()); });
    EXPECT_TRUE(renewal.WaitEntered());
    {
        std::unique_lock lock(elector->transition_mutex_);
        renewal.Release();
        // The RPC has succeeded, but committing waits for the state mutex.
        // Keep it blocked across the actual local deadline; no LeaseCheck
        // thread is running to revoke the lease on the RPC's behalf.
        EXPECT_EQ(std::future_status::timeout, rpc.wait_for(std::chrono::milliseconds(300)));
    }
    rpc.get();
    EXPECT_FALSE(elector->IsLeader());
    EXPECT_FALSE(ready);
    Reconcile();
    EXPECT_EQ(1, cleanups);
    ExpectBackendUnlocked();
}

TEST_F(LeaderReconcileTest, CleanupCompletionDoesNotPermitCampaignBeforeUnlockReturns) {
    Acquire();
    Reconcile();
    BlockingPoint unlock;
    backend->before_unlock = [&] { unlock.Block(); };
    auto demote = std::async(std::launch::async, [&] { elector->Demote(); });
    EXPECT_TRUE(unlock.WaitEntered());
    EXPECT_FALSE(ready);
    Reconcile();
    EXPECT_EQ(RoleState::FOLLOWER, elector->GetRoleState());
    int campaigns = backend->campaigns;
    for (int i = 0; i < 100; ++i) {
        Acquire();
    }
    EXPECT_FALSE(elector->IsLeader());
    EXPECT_EQ(campaigns, backend->campaigns);
    EXPECT_EQ("self", elector->GetLeaderNodeID());
    unlock.Release();
    demote.get();
    backend->before_unlock = {};
    EXPECT_TRUE(elector->GetLeaderNodeID().empty());
    Acquire();
    Reconcile();
    EXPECT_TRUE(ready);
    EXPECT_EQ(2, recoveries);
    EXPECT_EQ(1, cleanups);
}

TEST_F(LeaderReconcileTest, FailedUnlockStillAllowsFreshRecoveryOfSelfHeldKey) {
    Acquire();
    Reconcile();
    backend->unlock_error = EC_ERROR;
    elector->Demote();
    Reconcile();
    EXPECT_FALSE(ready);
    EXPECT_EQ(RoleState::FOLLOWER, elector->GetRoleState());
    backend->unlock_error = EC_OK;
    int campaigns = backend->campaigns;
    Acquire();
    Reconcile();
    EXPECT_EQ(campaigns, backend->campaigns); // GetLockHolder found our existing key.
    EXPECT_TRUE(ready);
    EXPECT_EQ(2, recoveries);
    EXPECT_EQ(1, cleanups);
}

TEST_F(LeaderReconcileTest, DiscoveryRefreshContinuesDuringCooldownWithoutCampaigning) {
    Acquire();
    Reconcile();
    elector->SetForbidCampaignLeaderTimeMs(60000);
    elector->Demote();
    Reconcile();
    ASSERT_EQ(RoleState::FOLLOWER, elector->GetRoleState());

    ASSERT_EQ(EC_OK, backend->TryLock("lock", "other", 60000));
    int campaigns = backend->campaigns;
    Acquire();
    EXPECT_EQ("other", elector->GetLeaderNodeID());
    EXPECT_FALSE(elector->IsLeader());
    EXPECT_FALSE(ready);
    EXPECT_EQ(campaigns, backend->campaigns);

    ASSERT_EQ(EC_OK, backend->Unlock("lock", "other"));
    Acquire();
    EXPECT_TRUE(elector->GetLeaderNodeID().empty());
    EXPECT_EQ(campaigns, backend->campaigns);
    EXPECT_EQ(1, recoveries);
}

TEST_F(LeaderReconcileTest, SelfHeldKeyDuringCooldownIsDiscoveryOnly) {
    Acquire();
    Reconcile();
    elector->SetForbidCampaignLeaderTimeMs(60000);
    backend->unlock_error = EC_ERROR;
    elector->Demote();
    Reconcile();
    int campaigns = backend->campaigns;
    int renewals = backend->renewals;

    Acquire();
    EXPECT_EQ("self", elector->GetLeaderNodeID());
    EXPECT_EQ(RoleState::FOLLOWER, elector->GetRoleState());
    EXPECT_FALSE(elector->IsLeader());
    EXPECT_FALSE(ready);
    EXPECT_EQ(campaigns, backend->campaigns);
    EXPECT_EQ(renewals, backend->renewals);
    EXPECT_EQ(1, recoveries);
    backend->unlock_error = EC_OK;
}

TEST_F(LeaderReconcileTest, DiscoveryReadDuringReleaseCannotAdoptReleasedLease) {
    NodeEndpointInfo endpoint("self", "127.0.0.1", 12345, 12346, 12345, 12347);
    ASSERT_EQ(EC_OK, elector->SetSelfNodeInfo(endpoint));
    Acquire();
    Reconcile();
    BlockingPoint unlock;
    backend->before_unlock = [&] { unlock.Block(); };
    auto demote = std::async(std::launch::async, [&] { elector->Demote(); });
    EXPECT_TRUE(unlock.WaitEntered());
    Reconcile();
    EXPECT_EQ(RoleState::FOLLOWER, elector->GetRoleState());

    // Read the old self-held key while Unlock is blocked, then return that
    // snapshot only after Unlock and cleanup have both finished.
    BlockingPoint query;
    backend->after_get = [&] { query.Block(); };
    int campaigns = backend->campaigns;
    int renewals = backend->renewals;
    auto rpc = std::async(std::launch::async, [&] { Acquire(); });
    EXPECT_TRUE(query.WaitEntered());
    unlock.Release();
    demote.get();
    backend->before_unlock = {};
    EXPECT_TRUE(elector->GetLeaderNodeID().empty());
    query.Release();
    rpc.get();
    backend->after_get = {};

    EXPECT_FALSE(elector->IsLeader());
    EXPECT_FALSE(ready);
    EXPECT_EQ(campaigns, backend->campaigns);
    EXPECT_EQ(renewals, backend->renewals); // The snapshot was never adopted as a lease.
    EXPECT_EQ(1, recoveries);
    ExpectBackendUnlocked();
    // Discovery must not send clients back to our closed business gates.
    EXPECT_TRUE(elector->GetLeaderNodeID().empty());
    NodeEndpointInfo discovered;
    EXPECT_EQ(EC_NOENT, elector->GetLeaderNodeInfo(discovered));
    Acquire();
    Reconcile();
    EXPECT_TRUE(ready);
    EXPECT_EQ(2, recoveries);
}

TEST_F(LeaderReconcileTest, ReleaseCompletionPreservesDiscoveredOtherLeader) {
    Acquire();
    Reconcile();
    BlockingPoint unlock;
    backend->before_unlock = [&] { unlock.Block(); };
    auto demote = std::async(std::launch::async, [&] { elector->Demote(); });
    EXPECT_TRUE(unlock.WaitEntered());
    Reconcile();

    // Replace the old key through an independent backend operation while the
    // original release is blocked. Discovery can already observe the new owner.
    EXPECT_EQ(EC_OK, backend->CoordinationMemoryBackend::Unlock("lock", "self"));
    EXPECT_EQ(EC_OK, backend->TryLock("lock", "other", 60000));
    int campaigns = backend->campaigns;
    Acquire();
    EXPECT_EQ("other", elector->GetLeaderNodeID());
    EXPECT_EQ(campaigns, backend->campaigns);

    unlock.Release();
    demote.get();
    backend->before_unlock = {};
    EXPECT_EQ("other", elector->GetLeaderNodeID());
    EXPECT_FALSE(elector->IsLeader());
    EXPECT_FALSE(ready);
    EXPECT_EQ(RoleState::FOLLOWER, elector->GetRoleState());
    std::string holder;
    int64_t expiration;
    EXPECT_EQ(EC_OK, backend->GetLockHolder("lock", holder, expiration));
    EXPECT_EQ("other", holder);
}

TEST_F(LeaderReconcileTest, DemoteWhileCheckingHolderCancelsAcquisitionBeforeTryLock) {
    BlockingPoint query;
    backend->before_get = [&] { query.Block(); };
    auto rpc = std::async(std::launch::async, [&] { Acquire(); });
    EXPECT_TRUE(query.WaitEntered());
    elector->Demote();
    query.Release();
    rpc.get();
    Reconcile();
    EXPECT_FALSE(elector->IsLeader());
    EXPECT_EQ(0, recoveries);
    EXPECT_EQ(0, backend->campaigns);
    ExpectBackendUnlocked();
}

TEST_F(LeaderReconcileTest, LateRenewalReleaseDoesNotDeleteAnotherNodesLock) {
    Acquire();
    Reconcile();
    BlockingPoint renewal;
    backend->after_renew = [&] { renewal.Block(); };
    auto rpc = std::async(std::launch::async, [&] { elector->HoldLeader(TimestampUtil::GetCurrentTimeUs()); });
    EXPECT_TRUE(renewal.WaitEntered());
    EXPECT_EQ(EC_OK, backend->Unlock("lock", "self"));
    EXPECT_EQ(EC_OK, backend->TryLock("lock", "other", 60000));
    elector->DoCheckLeaseTimeout(elector->GetLeaseExpirationTime() + 1);
    Reconcile();
    renewal.Release();
    rpc.get();
    std::string holder;
    int64_t expiration;
    EXPECT_EQ(EC_OK, backend->GetLockHolder("lock", holder, expiration));
    EXPECT_EQ("other", holder);
    backend->after_renew = {};
    Acquire();
    Reconcile();
    EXPECT_EQ("other", elector->GetLeaderNodeID());
    EXPECT_FALSE(ready);
    EXPECT_EQ(1, recoveries);
}

TEST_F(LeaderReconcileTest, ExpiredAcquisitionResponseNeverStartsRecovery) {
    // Model a request whose successful response took longer than its lease.
    elector->CampaignLeader(TimestampUtil::GetCurrentTimeUs() - elector->lease_timeout_us_);
    Reconcile();
    EXPECT_FALSE(elector->IsLeader());
    EXPECT_FALSE(ready);
    EXPECT_EQ(0, recoveries);
    ExpectBackendUnlocked();
}

TEST_F(LeaderReconcileTest, ExpiryBeforeRecoveryStartsRequiresNoCleanup) {
    Acquire();
    elector->lease_expiration_time_us_.store(TimestampUtil::GetCurrentTimeUs() - 1);
    Reconcile();
    EXPECT_FALSE(elector->IsLeader());
    EXPECT_EQ(0, recoveries);
    EXPECT_EQ(0, cleanups);
    EXPECT_TRUE(elector->IsStableState());
}

TEST_F(LeaderReconcileTest, RecoveryCompletionChecksExpiryEvenWithoutPublicationAttempt) {
    elector->SetBecomeLeaderHandler([&] {
        ++recoveries;
        elector->lease_expiration_time_us_.store(TimestampUtil::GetCurrentTimeUs() - 1);
    });
    Acquire();
    Reconcile();
    EXPECT_FALSE(elector->IsLeader());
    EXPECT_FALSE(ready);
    EXPECT_EQ(1, recoveries);
    EXPECT_EQ(1, cleanups);
    EXPECT_EQ(RoleState::FOLLOWER, elector->GetRoleState());
}

TEST_F(LeaderReconcileTest, CooldownElapsedDoesNotPermitCampaignDuringCleanup) {
    Acquire();
    Reconcile();
    elector->SetForbidCampaignLeaderTimeMs(500);
    int64_t base_time = TimestampUtil::GetCurrentTimeUs();
    elector->DoDemote(base_time);
    int campaigns = backend->campaigns;
    elector->SetNoLongerLeaderHandler([&] {
        ++cleanups;
        elector->DoWorkLoop(base_time + 600000);
        EXPECT_EQ(campaigns, backend->campaigns);
    });
    Reconcile();
    elector->DoWorkLoop(base_time + 499000);
    EXPECT_FALSE(elector->IsLeader());
    elector->DoWorkLoop(base_time + 600000);
    Reconcile();
    EXPECT_TRUE(ready);
    EXPECT_EQ(2, recoveries);
}

TEST_F(LeaderReconcileTest, StopDuringCleanupWaitsForAlreadyRunningCleanup) {
    BlockingPoint cleanup;
    elector->SetNoLongerLeaderHandler([&] {
        ++cleanups;
        cleanup.Block();
    });
    ASSERT_TRUE(elector->Start());
    {
        std::unique_lock lock(elector->transition_mutex_);
        EXPECT_TRUE(elector->transition_cv_.wait_for(
            lock, std::chrono::seconds(5), [&] { return elector->GetRoleState() == RoleState::LEADER && ready; }));
    }
    elector->Demote();
    EXPECT_TRUE(cleanup.WaitEntered());
    auto stopped = std::async(std::launch::async, [&] { elector->Stop(); });
    EXPECT_EQ(std::future_status::timeout, stopped.wait_for(std::chrono::milliseconds(50)));
    cleanup.Release();
    stopped.get();
    EXPECT_FALSE(ready);
    EXPECT_EQ(RoleState::FOLLOWER, elector->GetRoleState());
    EXPECT_EQ(1, cleanups);
    ExpectBackendUnlocked();
}

TEST_F(LeaderReconcileTest, BootTimeLeaseReportsWallClockTimestampsToAdmin) {
    elector->EnableBootTimeLeaseClock();
    elector->ConfigurePromotion([] { return true; }, [](uint64_t, bool) {});
    EXPECT_EQ(-1, elector->GetLastLoopTimeUs());
    EXPECT_EQ(-1, elector->GetLeaseExpirationTime());
    const auto before = TimestampUtil::GetCurrentTimeUs();
    Acquire();
    const auto loop = elector->GetLastLoopTimeUs();
    EXPECT_GE(loop, before - 1000);
    EXPECT_LE(loop, TimestampUtil::GetCurrentTimeUs());
    EXPECT_GT(elector->GetLeaseExpirationTime(), loop);
}

TEST_F(LeaderReconcileTest, ServingEpochRequiresReadyAndChecksBootTimeDeadlineWithoutWorker) {
    elector->EnableBootTimeLeaseClock();
    elector->ConfigurePromotion([] { return true; }, [](uint64_t, bool) {});
    const auto now = elector->LeaseNowUs();
    ASSERT_GT(now, 0);
    ASSERT_TRUE(elector->AcceptLease(now, now + 60000000, 0, 101));
    EXPECT_EQ(0u, elector->ServingEpoch());
    EXPECT_FALSE(elector->IsServingEpoch(101));
    Reconcile();
    EXPECT_EQ(101u, elector->ServingEpoch());
    EXPECT_TRUE(elector->IsServingEpoch(101));
    EXPECT_FALSE(elector->IsServingEpoch(100));
    EXPECT_FALSE(elector->IsServingEpoch(0));
    EXPECT_GT(elector->GetLeaseExpirationTime(), TimestampUtil::GetCurrentTimeUs());

    // No lease-check thread is needed to reject requests after a process pause.
    elector->lease_expiration_time_us_.store(elector->LeaseNowUs() - 1);
    EXPECT_TRUE(elector->IsLeader());
    EXPECT_EQ(0u, elector->ServingEpoch());
    EXPECT_FALSE(elector->IsServingEpoch(101));
    EXPECT_FALSE(elector->RunIfServingEpoch(101, [] { ADD_FAILURE() << "expired lease reopened admission"; }));
    elector->DoCheckLeaseTimeout(elector->LeaseNowUs());
    EXPECT_FALSE(elector->IsLeader());
    EXPECT_EQ(0u, elector->serving_epoch_.load());
}

TEST_F(LeaderReconcileTest, HandoffOnlyReleasesCurrentServingEpoch) {
    elector->ConfigurePromotion([] { return true; }, [](uint64_t, bool) {});
    Acquire();
    const auto epoch = elector->CurrentLeaseEpoch();
    ASSERT_NE(0u, epoch);
    EXPECT_EQ(EC_SERVICE_NOT_LEADER, elector->HandoffRelease(epoch));
    Reconcile();
    ASSERT_TRUE(elector->IsServingEpoch(epoch));
    EXPECT_EQ(EC_SERVICE_NOT_LEADER, elector->HandoffRelease(epoch + 1));
    EXPECT_EQ(0, backend->epoch_releases);
    std::string holder;
    int64_t expiration;
    EXPECT_EQ(EC_OK, backend->GetLockHolder("lock", holder, expiration));
    EXPECT_EQ("self", holder);

    EXPECT_EQ(EC_OK, elector->HandoffRelease(epoch));
    EXPECT_EQ(1, backend->epoch_releases);
    EXPECT_EQ(0u, elector->ServingEpoch());
    ExpectBackendUnlocked();
    Reconcile();
    Acquire();
    EXPECT_EQ(1, cleanups);
    EXPECT_EQ(0u, elector->CurrentLeaseEpoch());
    ExpectBackendUnlocked();
}

TEST_F(LeaderReconcileTest, HandoffReleaseFailureDoesNotReopenAdmissionOrCampaign) {
    elector->ConfigurePromotion([] { return true; }, [](uint64_t, bool) {});
    Acquire();
    Reconcile();
    const auto epoch = elector->ServingEpoch();
    ASSERT_NE(0u, epoch);

    int restored = 0;
    const auto reopen = [&] { ++restored; };
    EXPECT_FALSE(elector->RunIfServingEpoch(epoch + 1, reopen));
    EXPECT_TRUE(elector->RunIfServingEpoch(epoch, reopen));
    backend->epoch_release_error = EC_TIMEOUT;
    EXPECT_EQ(EC_TIMEOUT, elector->HandoffRelease(epoch));
    EXPECT_FALSE(elector->RunIfServingEpoch(epoch, reopen));
    EXPECT_EQ(1, restored);
    std::string holder;
    int64_t expiration;
    EXPECT_EQ(EC_OK, backend->GetLockHolder("lock", holder, expiration));
    EXPECT_EQ("self", holder);

    Reconcile();
    Acquire();
    EXPECT_EQ(0u, elector->CurrentLeaseEpoch());
    EXPECT_EQ(1, backend->epoch_releases);
}

TEST_F(LeaderReconcileTest, CampaignNeverRenewsARevokedEpochAfterFailedRelease) {
    elector->EnableBootTimeLeaseClock();
    elector->ConfigurePromotion([] { return true; }, [](uint64_t, bool) {});
    Acquire();
    Reconcile();
    const auto epoch = elector->ServingEpoch();
    ASSERT_NE(0u, epoch);
    backend->epoch_release_error = EC_TIMEOUT;
    ASSERT_EQ(EC_TIMEOUT, elector->HandoffRelease(epoch));
    Reconcile();
    elector->SetCampaignEnabled(true);
    elector->next_can_campaign_time_us_.store(0);
    backend->epoch_release_error = EC_OK;
    backend->after_epoch_renew = [] { ADD_FAILURE() << "renewed a revoked epoch"; };
    Acquire();
    EXPECT_EQ(0u, elector->CurrentLeaseEpoch());
    ExpectBackendUnlocked();
}

TEST_F(LeaderReconcileTest, HandoffDoesNotReleaseReplacementAuthority) {
    elector->ConfigurePromotion([] { return true; }, [](uint64_t, bool) {});
    Acquire();
    Reconcile();
    const auto epoch = elector->ServingEpoch();
    ASSERT_NE(0u, epoch);

    auto released = epoch;
    using Action = CoordinationBackend::LeaseAction;
    ASSERT_EQ(EC_OK, backend->UpdateEpochLease("lock", "self", Action::Release, 0, released));
    uint64_t replacement = 0;
    ASSERT_EQ(EC_OK, backend->UpdateEpochLease("lock", "backup", Action::Acquire, 60000, replacement));
    ASSERT_GT(replacement, epoch);
    EXPECT_EQ(EC_MISMATCH, elector->HandoffRelease(epoch));
    EXPECT_EQ(0u, elector->ServingEpoch());
    EXPECT_EQ(EC_OK, backend->UpdateEpochLease("lock", "backup", Action::Renew, 60000, replacement));
}

TEST_F(LeaderReconcileTest, LateRenewalCannotCompeteWithHandoffRelease) {
    elector->ConfigurePromotion([] { return true; }, [](uint64_t, bool) {});
    Acquire();
    Reconcile();
    const auto epoch = elector->ServingEpoch();
    ASSERT_NE(0u, epoch);

    BlockingPoint renew_reply;
    BlockingPoint release_request;
    backend->after_epoch_renew = [&] { renew_reply.Block(); };
    backend->before_epoch_release = [&] { release_request.Block(); };
    auto renewal = std::async(std::launch::async, [&] { elector->HoldLeader(elector->GetLeaseClockTimeUs()); });
    EXPECT_TRUE(renew_reply.WaitEntered());
    auto handoff = std::async(std::launch::async, [&] { return elector->HandoffRelease(epoch); });
    EXPECT_TRUE(release_request.WaitEntered());
    EXPECT_EQ(0u, elector->ServingEpoch());
    EXPECT_EQ(EC_SERVICE_NOT_LEADER, elector->HandoffRelease(epoch));
    EXPECT_EQ(EC_EXIST, elector->DoDemote(elector->GetLeaseClockTimeUs()));

    renew_reply.Release();
    EXPECT_EQ(std::future_status::ready, renewal.wait_for(std::chrono::seconds(5)));
    EXPECT_EQ(1, backend->epoch_releases);
    release_request.Release();
    renewal.get();
    EXPECT_EQ(EC_OK, handoff.get());
    ExpectBackendUnlocked();
}

TEST_F(LeaderReconcileTest, FailedPromotionNeverPublishesServingEpoch) {
    elector->EnableBootTimeLeaseClock();
    elector->ConfigurePromotion(
        [&] {
            EXPECT_EQ(0u, elector->ServingEpoch());
            elector->DoCheckLeaseTimeout(elector->lease_expiration_time_us_.load() + 1);
            EXPECT_FALSE(elector->RunIfCurrentPromotionValid([] {}));
            return true;
        },
        [](uint64_t, bool) {});
    const auto now = elector->LeaseNowUs();
    ASSERT_TRUE(elector->AcceptLease(now, now + 60000000, 0, 102));
    Reconcile();
    EXPECT_EQ(RoleState::FOLLOWER, elector->GetRoleState());
    EXPECT_EQ(0u, elector->ServingEpoch());
    EXPECT_EQ(0u, elector->CurrentLeaseEpoch());
}

TEST_F(LeaderReconcileTest, CampaignEligibilityIsRecheckedBeforeCommittingAnAcquisition) {
    std::atomic<bool> eligible{true};
    elector->SetCampaignEligibility([&] { return eligible.load(); });
    backend->before_try = [&] { eligible.store(false); };
    Acquire();
    EXPECT_FALSE(elector->IsLeader());
    EXPECT_EQ(0, recoveries);
    ExpectBackendUnlocked();
    const auto campaigns = backend->campaigns.load();
    Acquire();
    EXPECT_EQ(campaigns, backend->campaigns.load());

    backend->before_try = {};
    eligible.store(true);
    Acquire();
    Reconcile();
    EXPECT_TRUE(elector->IsLeader());
    EXPECT_TRUE(ready);
    eligible.store(false);
    const auto renewals = backend->renewals.load();
    Acquire();
    EXPECT_TRUE(elector->IsLeader());
    EXPECT_GT(backend->renewals.load(), renewals);
}

TEST_F(LeaderReconcileTest, RenewalExtendsDeadlineWithoutInvalidatingServingSnapshot) {
    elector->EnableBootTimeLeaseClock();
    elector->ConfigurePromotion([] { return true; }, [](uint64_t, bool) {});
    Acquire();
    Reconcile();
    const auto epoch = elector->ServingEpoch();
    ASSERT_NE(0u, epoch);
    const auto version = elector->lease_snapshot_version_.load();
    const auto deadline = elector->lease_expiration_time_us_.load();

    elector->HoldLeader(elector->GetLeaseClockTimeUs() + elector->loop_interval_us_);

    EXPECT_GT(elector->lease_expiration_time_us_.load(), deadline);
    EXPECT_EQ(version, elector->lease_snapshot_version_.load());
    EXPECT_EQ(epoch, elector->ServingEpoch());
}

TEST_F(LeaderReconcileTest, ServingSnapshotRejectsMixedEpochsAndInProgressUpdates) {
    elector->EnableBootTimeLeaseClock();
    elector->ConfigurePromotion([] { return true; }, [](uint64_t, bool) {});
    const auto now = elector->GetLeaseClockTimeUs();
    ASSERT_TRUE(elector->AcceptLease(now, now + 60000000, 0, 103));
    Reconcile();
    ASSERT_EQ(103u, elector->ServingEpoch());
    elector->lease_epoch_snapshot_.store(104);
    EXPECT_EQ(0u, elector->ServingEpoch());
    elector->lease_epoch_snapshot_.store(103);
    elector->lease_snapshot_version_.fetch_add(1);
    EXPECT_EQ(0u, elector->ServingEpoch());
    elector->lease_snapshot_version_.fetch_add(1);
    EXPECT_EQ(103u, elector->ServingEpoch());
}

TEST_F(LeaderReconcileTest, StopWaitsForCleanupBeforeReleasingLock) {
    BlockingPoint cleanup;
    elector->SetGracefulReleaseWaitMs(3000);
    elector->SetNoLongerLeaderHandler([&] {
        ++cleanups;
        cleanup.Block();
    });
    ASSERT_TRUE(elector->Start());
    {
        std::unique_lock lock(elector->transition_mutex_);
        ASSERT_TRUE(elector->transition_cv_.wait_for(
            lock, std::chrono::seconds(5), [&] { return elector->GetRoleState() == RoleState::LEADER && ready; }));
    }

    auto stopped = std::async(std::launch::async, [&] { elector->Stop(); });
    ASSERT_TRUE(cleanup.WaitEntered());

    std::string holder;
    int64_t expiration = 0;
    EXPECT_EQ(EC_OK, backend->GetLockHolder("lock", holder, expiration));
    EXPECT_EQ("self", holder);
    EXPECT_EQ(std::future_status::timeout, stopped.wait_for(std::chrono::milliseconds(50)));

    cleanup.Release();
    stopped.get();
    EXPECT_EQ(1, cleanups);
    EXPECT_EQ(RoleState::FOLLOWER, elector->GetRoleState());
    ExpectBackendUnlocked();
}

TEST_F(LeaderReconcileTest, DemoteWaitsForCleanupBeforeReleasingLock) {
    BlockingPoint cleanup;
    elector->SetGracefulReleaseWaitMs(3000);
    elector->SetForbidCampaignLeaderTimeMs(60000);
    elector->SetNoLongerLeaderHandler([&] {
        ++cleanups;
        cleanup.Block();
    });
    ASSERT_TRUE(elector->Start());
    {
        std::unique_lock lock(elector->transition_mutex_);
        ASSERT_TRUE(elector->transition_cv_.wait_for(
            lock, std::chrono::seconds(5), [&] { return elector->GetRoleState() == RoleState::LEADER && ready; }));
    }

    auto demote = std::async(std::launch::async, [&] { elector->Demote(); });
    ASSERT_TRUE(cleanup.WaitEntered());

    std::string holder;
    int64_t expiration = 0;
    EXPECT_EQ(EC_OK, backend->GetLockHolder("lock", holder, expiration));
    EXPECT_EQ("self", holder);
    EXPECT_EQ(std::future_status::timeout, demote.wait_for(std::chrono::milliseconds(50)));

    cleanup.Release();
    demote.get();
    EXPECT_EQ(1, cleanups);
    EXPECT_EQ(RoleState::FOLLOWER, elector->GetRoleState());
    ExpectBackendUnlocked();
}

TEST_F(LeaderReconcileTest, ConcurrentDemoteThenStopDoesNotReleaseLockEarly) {
    BlockingPoint cleanup;
    elector->SetGracefulReleaseWaitMs(3000);
    elector->SetForbidCampaignLeaderTimeMs(60000);
    elector->SetNoLongerLeaderHandler([&] {
        ++cleanups;
        cleanup.Block();
    });
    ASSERT_TRUE(elector->Start());
    {
        std::unique_lock lock(elector->transition_mutex_);
        ASSERT_TRUE(elector->transition_cv_.wait_for(
            lock, std::chrono::seconds(5), [&] { return elector->GetRoleState() == RoleState::LEADER && ready; }));
    }

    auto demote = std::async(std::launch::async, [&] { elector->Demote(); });
    ASSERT_TRUE(cleanup.WaitEntered());

    auto stopped = std::async(std::launch::async, [&] { elector->Stop(); });
    std::this_thread::sleep_for(std::chrono::milliseconds(80));

    // Concurrent Stop() must not bypass Demote()'s cleanup wait and unlock early.
    std::string holder;
    int64_t expiration = 0;
    EXPECT_EQ(EC_OK, backend->GetLockHolder("lock", holder, expiration));
    EXPECT_EQ("self", holder);
    EXPECT_EQ(std::future_status::timeout, demote.wait_for(std::chrono::milliseconds(0)));
    EXPECT_EQ(std::future_status::timeout, stopped.wait_for(std::chrono::milliseconds(0)));

    cleanup.Release();
    demote.get();
    stopped.get();
    EXPECT_EQ(1, cleanups);
    EXPECT_EQ(RoleState::FOLLOWER, elector->GetRoleState());
    ExpectBackendUnlocked();
}

TEST_F(LeaderReconcileTest, ConcurrentStopThenDemoteDoesNotReleaseLockEarly) {
    BlockingPoint cleanup;
    elector->SetGracefulReleaseWaitMs(3000);
    elector->SetForbidCampaignLeaderTimeMs(60000);
    elector->SetNoLongerLeaderHandler([&] {
        ++cleanups;
        cleanup.Block();
    });
    ASSERT_TRUE(elector->Start());
    {
        std::unique_lock lock(elector->transition_mutex_);
        ASSERT_TRUE(elector->transition_cv_.wait_for(
            lock, std::chrono::seconds(5), [&] { return elector->GetRoleState() == RoleState::LEADER && ready; }));
    }

    auto stopped = std::async(std::launch::async, [&] { elector->Stop(); });
    ASSERT_TRUE(cleanup.WaitEntered());

    // Concurrent Demote() while Stop() owns graceful release must return without unlocking.
    elector->Demote();
    std::this_thread::sleep_for(std::chrono::milliseconds(80));

    std::string holder;
    int64_t expiration = 0;
    EXPECT_EQ(EC_OK, backend->GetLockHolder("lock", holder, expiration));
    EXPECT_EQ("self", holder);
    EXPECT_EQ(std::future_status::timeout, stopped.wait_for(std::chrono::milliseconds(0)));

    cleanup.Release();
    stopped.get();
    EXPECT_EQ(1, cleanups);
    EXPECT_EQ(RoleState::FOLLOWER, elector->GetRoleState());
    ExpectBackendUnlocked();
}

TEST_F(LeaderReconcileTest, StalledCleanupReleasesLockAfterGracefulWaitBudget) {
    BlockingPoint cleanup;
    elector->SetGracefulReleaseWaitMs(100);
    elector->SetForbidCampaignLeaderTimeMs(60000);
    elector->SetNoLongerLeaderHandler([&] {
        ++cleanups;
        cleanup.Block();
    });
    ASSERT_TRUE(elector->Start());
    {
        std::unique_lock lock(elector->transition_mutex_);
        ASSERT_TRUE(elector->transition_cv_.wait_for(
            lock, std::chrono::seconds(5), [&] { return elector->GetRoleState() == RoleState::LEADER && ready; }));
    }

    auto demote = std::async(std::launch::async, [&] { elector->Demote(); });
    ASSERT_TRUE(cleanup.WaitEntered());
    EXPECT_EQ(std::future_status::ready, demote.wait_for(std::chrono::seconds(2)));
    demote.get();

    // Even though cleanup is still stalled, the lock was released after the bounded budget.
    ExpectBackendUnlocked();
    cleanup.Release();
    EXPECT_TRUE(elector->WaitForStableState(5000));
    EXPECT_EQ(1, cleanups);
}

TEST_F(LeaderReconcileTest, LateRenewalDuringGracefulDemoteDoesNotUnlockBeforeCleanup) {
    BlockingPoint renewal;
    BlockingPoint cleanup;
    std::atomic<bool> trap_next_renew{false};
    backend->after_renew = [&] {
        if (trap_next_renew.exchange(false)) {
            renewal.Block();
        }
    };
    elector->SetGracefulReleaseWaitMs(3000);
    elector->SetForbidCampaignLeaderTimeMs(60000);
    elector->SetNoLongerLeaderHandler([&] {
        ++cleanups;
        cleanup.Block();
    });
    ASSERT_TRUE(elector->Start());
    {
        std::unique_lock lock(elector->transition_mutex_);
        ASSERT_TRUE(elector->transition_cv_.wait_for(
            lock, std::chrono::seconds(5), [&] { return elector->GetRoleState() == RoleState::LEADER && ready; }));
    }

    trap_next_renew.store(true);
    ASSERT_TRUE(renewal.WaitEntered());

    auto demote = std::async(std::launch::async, [&] { elector->Demote(); });
    ASSERT_TRUE(cleanup.WaitEntered());

    // Release the late renewal while Demote() is waiting for cleanup; it must not unlock early.
    renewal.Release();
    std::this_thread::sleep_for(std::chrono::milliseconds(80));

    std::string holder;
    int64_t expiration = 0;
    EXPECT_EQ(EC_OK, backend->GetLockHolder("lock", holder, expiration));
    EXPECT_EQ("self", holder);

    cleanup.Release();
    demote.get();
    ExpectBackendUnlocked();
}

TEST_F(LeaderReconcileTest, FailedPromotionReleasesLockImmediatelyEvenWhenCleanupStalls) {
    BlockingPoint cleanup;
    elector->SetGracefulReleaseWaitMs(3000);
    elector->ConfigurePromotion([] { return false; });
    elector->SetNoLongerLeaderHandler([&] {
        ++cleanups;
        cleanup.Block();
    });
    ASSERT_TRUE(elector->Start());
    ASSERT_TRUE(cleanup.WaitEntered());

    // Failed promotion releases the lock before running cleanup so a stalled cleanup
    // does not delay failover for the full lease duration.
    ExpectBackendUnlocked();
    cleanup.Release();
    elector->Stop();
    EXPECT_EQ(1, cleanups);
}
