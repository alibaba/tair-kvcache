#include "src/master/config/leader_elector.h"

#include <algorithm>
#include <time.h>

#include "src/master/common/error_code.h"
#include "src/master/common/logger.h"
#include "src/master/common/loop_thread.h"
#include "src/master/common/timestamp_util.h"
#include "src/master/config/coordination_backend.h"
#include "src/master/config/node_endpoint_info.h"

namespace kv_cache_manager {

LeaderElector::LeaderElector(const std::shared_ptr<CoordinationBackend> &coordination_backend,
                             const std::string &lock_key,
                             const std::string &lock_value,
                             int64_t lease_ms,
                             int64_t loop_interval_ms)
    : coordination_backend_(coordination_backend)
    , lease_(coordination_backend ? coordination_backend->BindLease(lock_key) : nullptr)
    , lock_key_(lock_key)
    , lock_value_(lock_value)
    , lease_timeout_us_(lease_ms * 1000)
    , loop_interval_us_(loop_interval_ms * 1000) {
    if (lease_timeout_us_ <= loop_interval_us_ * 10) {
        KVCM_LOG_WARN("It is recommended that loop_interval_us_ < lease_timeout_us_ / 10");
    }
}

LeaderElector::~LeaderElector() { Stop(); }

void LeaderElector::ConfigurePromotion(std::function<bool()> promote, std::function<void(uint64_t, bool)> publish) {
    promote_ = std::move(promote);
    publish_epoch_ = std::move(publish);
}

void LeaderElector::EnableBootTimeLeaseClock() noexcept { boot_time_lease_clock_.store(true); }

int64_t LeaderElector::LeaseNowUs() const noexcept {
    if (!boot_time_lease_clock_.load(std::memory_order_relaxed)) {
        return TimestampUtil::GetCurrentTimeUs();
    }
    struct timespec now {};
#ifdef CLOCK_BOOTTIME
    constexpr auto clock_id = CLOCK_BOOTTIME;
#else
    constexpr auto clock_id = CLOCK_MONOTONIC;
#endif
    if (clock_gettime(clock_id, &now) != 0) {
        return -1;
    }
    return now.tv_sec * 1000000 + now.tv_nsec / 1000;
}

uint64_t LeaderElector::ServingEpoch() const noexcept {
    const auto version = lease_snapshot_version_.load(std::memory_order_acquire);
    if (version & 1) {
        return 0;
    }
    const auto epoch = serving_epoch_.load(std::memory_order_acquire);
    if (epoch == 0 || lease_epoch_snapshot_.load(std::memory_order_acquire) != epoch ||
        !IsLeader() || role_state_.load(std::memory_order_acquire) != RoleState::LEADER) {
        return 0;
    }
    const auto now = LeaseNowUs();
    if (now < 0 || now > lease_expiration_time_us_.load(std::memory_order_acquire) - loop_interval_us_) {
        return 0;
    }
    return lease_snapshot_version_.load(std::memory_order_acquire) == version ? epoch : 0;
}

bool LeaderElector::IsServingEpoch(uint64_t epoch) const noexcept { return epoch != 0 && ServingEpoch() == epoch; }

uint64_t LeaderElector::ReadyEpoch() const {
    std::lock_guard lock(transition_mutex_);
    const auto now = LeaseNowUs();
    return now >= 0 && IsLeader() && role_state_.load() == RoleState::LEADER &&
                   now <= lease_expiration_time_us_.load() - loop_interval_us_
               ? granted_epoch_
               : 0;
}

uint64_t LeaderElector::CurrentLeaseEpoch() const {
    std::lock_guard lock(transition_mutex_);
    const auto now = LeaseNowUs();
    return now >= 0 && !PromotionStalledLocked(now) && IsLeader() &&
                   now <= lease_expiration_time_us_.load() - loop_interval_us_
               ? granted_epoch_
               : 0;
}

bool LeaderElector::PromotionStalledLocked(int64_t now) const {
    // Check the time since the last completed step, not total recovery time.
    constexpr int64_t kMinStepUs = 5000000;
    return promotion_progress_us_ >= 0 &&
           now - promotion_progress_us_ >= std::max(kMinStepUs, 2 * lease_timeout_us_);
}

bool LeaderElector::AdvancePromotion(uint64_t epoch) {
    std::lock_guard lock(transition_mutex_);
    const auto now = LeaseNowUs();
    if (!epoch || epoch != granted_epoch_ || promotion_epoch_ != lock_epoch_ || stop_flag_ ||
        role_state_.load() != RoleState::PROMOTING || PromotionStalledLocked(now) || !CheckLeaseLocked(now)) {
        return false;
    }
    promotion_progress_us_ = now;
    return true;
}

void LeaderElector::SetCampaignEnabled(bool enabled) {
    std::lock_guard lock(transition_mutex_);
    campaign_enabled_.store(enabled);
}

void LeaderElector::SetCampaignEligibility(std::function<bool()> predicate) {
    campaign_eligibility_ = std::move(predicate);
}

bool LeaderElector::Start(const std::string &assigned_lock_key) {
    lock_key_ = assigned_lock_key;
    lease_ = coordination_backend_->BindLease(lock_key_);
    return Start();
}

bool LeaderElector::Start() {
    KVCM_LOG_INFO("start LeaderElector lock_key=[%s], lease_ms=[%ld], loop_interval_ms=[%ld]",
                  lock_key_.c_str(),
                  lease_timeout_us_ / 1000,
                  loop_interval_us_ / 1000);

    if (!promote_ || !no_longer_leader_handler_) {
        KVCM_LOG_ERROR("you should set become_leader_handler and no_longer_leader_handler.");
        return false;
    }

    stop_flag_ = false;

    // 启动状态转换线程
    state_transition_thread_ = std::make_unique<std::thread>(&LeaderElector::StateTransitionWorker, this);

    // 启动选主和续约线程
    leader_lock_thread_ptr_ =
        LoopThread::CreateLoopThread([this] { return WorkLoop(); }, loop_interval_us_, "LeaderLock");

    // 启动租约检查线程
    lease_check_thread_ptr_ =
        LoopThread::CreateLoopThread([this] { CheckLeaseTimeout(); }, loop_interval_us_, "LeaseCheck");

    if (!leader_lock_thread_ptr_ || !lease_check_thread_ptr_) {
        KVCM_LOG_ERROR("create leader check thread fail");
        return false;
    }

    KVCM_LOG_INFO("LeaderElector started successfully");
    return true;
}

void LeaderElector::Stop() {
    if (!leader_lock_thread_ptr_ && !lease_check_thread_ptr_ && !state_transition_thread_) {
        return;
    }

    KVCM_LOG_INFO("stopping LeaderElector...");

    uint64_t granted_epoch = 0;
    bool owns_release = false;
    auto release_deadline = std::chrono::steady_clock::time_point{};
    // Revoke readiness before waiting for an outstanding coordination request.
    {
        std::lock_guard guard(transition_mutex_);
        stop_flag_ = true;
        const int64_t now = LeaseNowUs();
        if (!release_in_progress_) {
            owns_release = true;
            release_in_progress_ = true;
            granted_epoch = granted_epoch_;
            const int64_t wait_us = ComputeGracefulReleaseWaitUsLocked(now);
            if (wait_us > 0) {
                release_deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(wait_us);
            }
        }
        LoseLeaseLocked(now);
    }

    // 停止选主线程
    if (leader_lock_thread_ptr_) {
        leader_lock_thread_ptr_->Stop();
        leader_lock_thread_ptr_.reset();
    }

    if (lease_check_thread_ptr_) {
        lease_check_thread_ptr_->Stop();
        lease_check_thread_ptr_.reset();
    }

    if (owns_release) {
        if (release_deadline != std::chrono::steady_clock::time_point{}) {
            std::unique_lock<std::mutex> lock(transition_mutex_);
            const bool cleaned = transition_cv_.wait_until(
                lock, release_deadline, [this] { return role_state_.load() == RoleState::FOLLOWER; });
            if (!cleaned) {
                KVCM_LOG_WARN("LeaderElector::Stop timed out waiting for cleanup before releasing lock, role=%s",
                              RoleStateToString(role_state_.load()));
            }
        }
        // 释放锁
        try {
            ReleaseLock(granted_epoch);
        } catch (const std::exception &error) {
            KVCM_LOG_ERROR("release lock failed during Stop: %s", error.what());
        } catch (...) {
            KVCM_LOG_ERROR("release lock failed during Stop");
        }
        {
            std::lock_guard guard(transition_mutex_);
            release_in_progress_ = false;
            transition_cv_.notify_all();
        }
    }

    // 停止状态转换线程
    // The worker exits only after any started recovery and its cleanup return.
    transition_cv_.notify_all();
    if (state_transition_thread_ && state_transition_thread_->joinable()) {
        state_transition_thread_->join();
    }
    state_transition_thread_.reset();

    if (!owns_release) {
        std::unique_lock<std::mutex> lock(transition_mutex_);
        transition_cv_.wait(lock, [this] { return !release_in_progress_; });
    }

    KVCM_LOG_INFO("LeaderElector stopped");
}

// ==================== 选主逻辑 ====================

bool LeaderElector::WorkLoop() {
    int64_t current_time = LeaseNowUs();
    if (current_time < 0) {
        std::lock_guard guard(transition_mutex_);
        LoseLeaseLocked(0);
        return false;
    }
    DoWorkLoop(current_time);
    return lock_acquired_.load();
}

void LeaderElector::DoWorkLoop(int64_t current_time) {
    int64_t begin_time = LeaseNowUs();
    int64_t last_loop_time = last_loop_time_.load();
    if (begin_time - last_loop_time < 0 || (begin_time - last_loop_time > loop_interval_us_ * 2)) {
        KVCM_LOG_WARN("LeaderElector workloop begin timeout, current[%ld] last[%ld]", begin_time, last_loop_time);
    }
    last_loop_time_ = begin_time;

    if (!lock_acquired_.load()) {
        CampaignLeader(current_time);
    }

    if (lock_acquired_.load()) {
        HoldLeader(current_time);
    }

    int64_t end_time = LeaseNowUs();
    if (end_time - begin_time > lease_timeout_us_ / 2) {
        KVCM_LOG_WARN("workloop run timeout, begin[%ld], end[%ld]", begin_time, end_time);
    }
}

void LeaderElector::CampaignLeader(int64_t current_time) {
    uint64_t request_epoch;
    bool campaign_allowed;
    {
        std::lock_guard guard(transition_mutex_);
        if (stop_flag_ || lock_acquired_.load()) {
            return;
        }
        request_epoch = lock_epoch_;
        campaign_allowed = CanCampaignLocked(current_time);
    }

    // Keep discovery current while recovery, cleanup, release or cooldown
    // prevents this node from campaigning.
    std::string current_value;
    int64_t expire_time_ms = -1;
    ErrorCode ec = coordination_backend_->GetLockHolder(lock_key_, current_value, expire_time_ms);
    if (ec == EC_PARTIAL_OK) {
        return; // No new observation. Keep the last discovery result.
    }
    if (ec != EC_OK && ec != EC_NOENT) {
        KVCM_INTERVAL_LOG_WARN(30,
                               "check lock status failed, error_code=%d, key=[%s] node=[%s]",
                               ec,
                               lock_key_.c_str(),
                               lock_value_.c_str());
        return;
    }

    if (ec == EC_NOENT) {
        current_value.clear();
    }

    {
        std::lock_guard transition_guard(transition_mutex_);
        if (request_epoch != lock_epoch_ || stop_flag_ || lock_acquired_.load()) {
            return;
        }
        {
            std::unique_lock guard(current_lock_holder_mutex_);
            current_lock_holder_ = current_value;
        }
        // A discovery-only read cannot become an acquisition if cleanup or
        // release completed while the query was in flight.
        if (!campaign_allowed || !CanCampaignLocked(current_time)) {
            return;
        }
    }

    if (Fenced()) {
        if (!current_value.empty() && current_value != lock_value_)
            return;
        if (current_value.empty() && campaign_preference_) {
            try {
                if (!campaign_preference_())
                    return;
            } catch (...) {
                KVCM_LOG_WARN("failed to evaluate campaign preference");
                return;
            }
        }
        uint64_t granted_epoch = 0;
        ec = coordination_backend_->UpdateEpochLease(
            lock_key_, lock_value_, CoordinationBackend::LeaseAction::Acquire, lease_timeout_us_ / 1000, granted_epoch);
        if (ec == EC_OK) {
            // A retry of an acquisition whose response was lost retains its original expiry.
            auto deadline = current_value.empty() ? current_time + lease_timeout_us_ : expire_time_ms * 1000;
            if (boot_time_lease_clock_.load() && !current_value.empty()) {
                bool revoked;
                {
                    std::lock_guard guard(transition_mutex_);
                    revoked = granted_epoch <= granted_epoch_;
                }
                if (revoked) {
                    ReleaseLock(granted_epoch);
                    return;
                }
                // The discovery timestamp is in wall time. Renew the same epoch
                // instead of translating it across clocks after a lost reply.
                const auto renew_begin = LeaseNowUs();
                if (renew_begin < 0 || coordination_backend_->UpdateEpochLease(lock_key_,
                                                                               lock_value_,
                                                                               CoordinationBackend::LeaseAction::Renew,
                                                                               lease_timeout_us_ / 1000,
                                                                               granted_epoch) != EC_OK) {
                    return;
                }
                deadline = renew_begin + lease_timeout_us_;
            }
            AcceptLease(current_time, deadline, request_epoch, granted_epoch);
        }
        return;
    }
    if (!current_value.empty()) {
        if (current_value != lock_value_) {
            KVCM_LOG_DEBUG("lock held by other instance[%s], expiration[%ld]", current_value.c_str(), expire_time_ms);
            return;
        } else {
            KVCM_LOG_INFO("lock already held by self, update status");
            AcceptLease(current_time, expire_time_ms * 1000, request_epoch);
            return;
        }
    }

    // 尝试获取锁
    ec = coordination_backend_->TryLock(lock_key_, lock_value_, lease_timeout_us_ / 1000);
    if (ec == EC_OK) {
        if (AcceptLease(current_time, current_time + lease_timeout_us_, request_epoch)) {
            KVCM_LOG_INFO("campaign leader success!");
        }
    } else if (ec == EC_EXIST) {
        KVCM_LOG_DEBUG("lock already held by other instance");
    } else {
        KVCM_INTERVAL_LOG_WARN(
            30, "try lock failed, error_code=%d, key=[%s] node=[%s]", ec, lock_key_.c_str(), lock_value_.c_str());
    }
}

void LeaderElector::HoldLeader(int64_t current_time) {
    uint64_t request_epoch, granted_epoch;
    {
        std::lock_guard guard(transition_mutex_);
        if (PromotionStalledLocked(current_time) || !CheckLeaseLocked(current_time)) {
            return;
        }
        request_epoch = lock_epoch_;
        granted_epoch = granted_epoch_;
    }

    ErrorCode ec = Fenced() ? coordination_backend_->UpdateEpochLease(lock_key_,
                                                                      lock_value_,
                                                                      CoordinationBackend::LeaseAction::Renew,
                                                                      lease_timeout_us_ / 1000,
                                                                      granted_epoch)
                            : coordination_backend_->RenewLock(lock_key_, lock_value_, lease_timeout_us_ / 1000);
    std::unique_lock<std::mutex> lock(transition_mutex_);
    int64_t now = std::max(current_time, LeaseNowUs());
    if (request_epoch == lock_epoch_ && PromotionStalledLocked(now)) {
        AbortPromotionLocked(lock, now);
        return;
    }
    if (request_epoch != lock_epoch_ || !CheckLeaseLocked(now)) {
        // A successful late renewal must not resurrect a revoked lease or race
        // with an active graceful/handoff release.
        const bool releasing_epoch = release_in_progress_ && (!Fenced() || granted_epoch_ == granted_epoch);
        lock.unlock();
        if (ec == EC_OK && !releasing_epoch) {
            ReleaseLock(granted_epoch);
        }
        return;
    }

    if (ec == EC_OK) {
        // A same-epoch renewal only changes the atomic deadline. Invalidating
        // the serving snapshot here would reject concurrent requests.
        lease_expiration_time_us_.store(current_time + lease_timeout_us_);
        if (!CheckLeaseLocked(now)) {
            lock.unlock();
            ReleaseLock(granted_epoch);
        }
        return;
    }

    if (ec == EC_NOENT || ec == EC_MISMATCH) {
        KVCM_LOG_WARN("renew lock failed, lock not held by self, key=[%s] node=[%s] epoch=%lu error_code=%d",
                      lock_key_.c_str(),
                      lock_value_.c_str(),
                      granted_epoch,
                      ec);
        LoseLeaseLocked(now);
        return;
    }

    if (ec != EC_PARTIAL_OK) {
        KVCM_INTERVAL_LOG_WARN(30,
                               "renew lock failed, key=[%s] node=[%s] epoch=%lu error_code=%d",
                               lock_key_.c_str(),
                               lock_value_.c_str(),
                               granted_epoch,
                               ec);
    }
}

void LeaderElector::CheckLeaseTimeout() {
    int64_t current_time = LeaseNowUs();
    DoCheckLeaseTimeout(current_time);
}

bool LeaderElector::DoCheckLeaseTimeout(int64_t current_time) {
    std::unique_lock guard(transition_mutex_);
    if (PromotionStalledLocked(current_time)) {
        AbortPromotionLocked(guard, current_time);
        return false;
    }
    return CheckLeaseLocked(current_time);
}

bool LeaderElector::CheckLeaseLocked(int64_t current_time) {
    if (!lock_acquired_.load()) {
        return false;
    }

    int64_t lease_expiration_time_us = lease_expiration_time_us_.load();
    if (current_time < 0 || current_time > lease_expiration_time_us - loop_interval_us_ || !IsLeader()) {
        KVCM_LOG_WARN("lease timeout, current[%ld] expiration[%ld]", current_time, lease_expiration_time_us);
        LoseLeaseLocked(current_time);
        return false;
    }
    return true;
}

int64_t LeaderElector::ComputeGracefulReleaseWaitUsLocked(int64_t current_time) const {
    const int64_t configured_wait_us = graceful_release_wait_us_.load(std::memory_order_relaxed);
    if (configured_wait_us <= 0 || !state_transition_thread_ || !lock_acquired_.load()) {
        return 0;
    }
    if (role_state_.load() == RoleState::FOLLOWER) {
        return 0;
    }
    const int64_t lease_expiration_us = lease_expiration_time_us_.load();
    if (current_time < 0 || lease_expiration_us < 0) {
        return 0;
    }
    const int64_t safe_deadline_us = lease_expiration_us - loop_interval_us_;
    if (current_time >= safe_deadline_us) {
        return 0;
    }
    const int64_t remaining_safe_lease_us = safe_deadline_us - current_time;
    return std::min({configured_wait_us, lease_timeout_us_ / 2, remaining_safe_lease_us});
}

void LeaderElector::Demote() {
    int64_t current_time = LeaseNowUs();
    DoDemote(current_time);
}

ErrorCode LeaderElector::HandoffRelease(uint64_t epoch) {
    if (epoch == 0) {
        return EC_SERVICE_NOT_LEADER;
    }
    return DoDemote(LeaseNowUs(), epoch);
}

ErrorCode LeaderElector::DoDemote(int64_t current_time, uint64_t expected_serving_epoch) {
    uint64_t granted_epoch = 0;
    int64_t wait_us = 0;
    {
        std::unique_lock<std::mutex> lock(transition_mutex_);
        if (release_in_progress_) {
            return expected_serving_epoch == 0 ? EC_EXIST : EC_SERVICE_NOT_LEADER;
        }
        if (stop_flag_) {
            return EC_SERVICE_NOT_LEADER;
        }
        if (expected_serving_epoch != 0) {
            if (!IsServingEpoch(expected_serving_epoch)) {
                return EC_SERVICE_NOT_LEADER;
            }
            campaign_enabled_.store(false);
        }
        release_in_progress_ = true;
        granted_epoch = granted_epoch_;
        if (expected_serving_epoch == 0) {
            wait_us = ComputeGracefulReleaseWaitUsLocked(current_time);
        }
        // Invalidate even an acquisition which has not returned yet.
        LoseLeaseLocked(current_time);
        if (wait_us > 0) {
            const bool cleaned = transition_cv_.wait_for(
                lock, std::chrono::microseconds(wait_us), [this] { return role_state_.load() == RoleState::FOLLOWER; });
            if (!cleaned) {
                KVCM_LOG_WARN("LeaderElector::DoDemote timed out waiting %ld us for cleanup before releasing lock, "
                              "role=%s",
                              wait_us,
                              RoleStateToString(role_state_.load()));
            }
        }
    }

    auto result = EC_ERROR;
    try {
        result = ReleaseLock(granted_epoch);
    } catch (const std::exception &error) {
        KVCM_LOG_ERROR("release lock failed: %s", error.what());
    } catch (...) {
        KVCM_LOG_ERROR("release lock failed");
    }

    {
        std::lock_guard guard(transition_mutex_);
        release_in_progress_ = false;
        transition_cv_.notify_all();
    }
    return result;
}

// ==================== 状态机逻辑 ====================

void LeaderElector::StateTransitionWorker() {
    KVCM_LOG_INFO("state transition worker thread started");

    while (true) {
        {
            std::unique_lock<std::mutex> lock(transition_mutex_);
            transition_cv_.wait(lock, [this] { return stop_flag_ || HasPendingTransitionLocked(); });

            if (stop_flag_ && !HasPendingTransitionLocked()) {
                break;
            }
        }

        ReconcileState();
    }

    KVCM_LOG_INFO("state transition worker thread exited");
}

void LeaderElector::ProcessStateTransitionsForTest() {
    // 收敛至当前目标状态，仅用于未启动后台线程的单元测试。
    while (ReconcileState()) {}
}

bool LeaderElector::TransitionToState(RoleState target_state) {
    RoleState current = role_state_.load();

    // 验证状态转换的合法性
    bool valid_transition = false;
    switch (current) {
    case RoleState::FOLLOWER:
        valid_transition = (target_state == RoleState::PROMOTING);
        break;
    case RoleState::PROMOTING:
        valid_transition = (target_state == RoleState::LEADER || target_state == RoleState::FOLLOWER ||
                            target_state == RoleState::DEMOTING);
        break;
    case RoleState::LEADER:
        valid_transition = (target_state == RoleState::DEMOTING);
        break;
    case RoleState::DEMOTING:
        valid_transition = (target_state == RoleState::FOLLOWER);
        break;
    }

    if (!valid_transition) {
        KVCM_LOG_ERROR(
            "invalid state transition: %s -> %s", RoleStateToString(current), RoleStateToString(target_state));
        return false;
    }

    role_state_.store(target_state);
    KVCM_LOG_INFO("state transitioned: %s -> %s", RoleStateToString(current), RoleStateToString(target_state));
    return true;
}

// ==================== 当前状态收敛 ====================

void LeaderElector::AbortPromotionLocked(std::unique_lock<std::mutex> &lock, int64_t now) {
    if (PromotionStalledLocked(now)) {
        KVCM_LOG_WARN("promotion stalled, epoch=%lu idle_ms=%ld", granted_epoch_, (now - promotion_progress_us_) / 1000);
    }
    const auto failed_epoch = granted_epoch_;
    release_in_progress_ = true;
    LoseLeaseLocked(now);
    next_can_campaign_time_us_.store(std::max(next_can_campaign_time_us_.load(), now + lease_timeout_us_));
    lock.unlock();
    try {
        ReleaseLock(failed_epoch);
    } catch (...) {
        KVCM_LOG_WARN("failed to release promotion lease, epoch=%lu", failed_epoch);
    }
    lock.lock();
    release_in_progress_ = false;
    transition_cv_.notify_all();
}

bool LeaderElector::ReconcileState() {
    uint64_t epoch = 0;
    bool recover = false;
    {
        std::lock_guard guard(transition_mutex_);
        if (!HasPendingTransitionLocked()) {
            return false;
        }
        recover = role_state_.load() == RoleState::FOLLOWER;
        if (recover) {
            if (stop_flag_ || !CheckLeaseLocked(LeaseNowUs())) {
                return false;
            }
            promotion_epoch_ = epoch = lock_epoch_;
            // Only replication promotions publish epochs and report activation progress.
            promotion_progress_us_ = publish_epoch_ ? LeaseNowUs() : -1;
            TransitionToState(RoleState::PROMOTING);
        } else {
            TransitionToState(RoleState::DEMOTING);
        }
    }
    if (recover) {
        KVCM_LOG_INFO("begin recover, epoch=%lu", epoch);
        bool promoted = false;
        try {
            promoted = promote_();
        } catch (const std::exception &e) {
            KVCM_LOG_ERROR("promotion failed: %s", e.what());
        } catch (...) {
            KVCM_LOG_ERROR("unknown promotion failure");
        }
        std::unique_lock guard(transition_mutex_);
        const auto now = LeaseNowUs();
        if (epoch == lock_epoch_ && lock_acquired_ && (!promoted || PromotionStalledLocked(now))) {
            AbortPromotionLocked(guard, now);
        }
        if (epoch == lock_epoch_ && !stop_flag_ && CheckLeaseLocked(now)) {
            promotion_progress_us_ = -1;
            TransitionToState(RoleState::LEADER);
            lease_snapshot_version_.fetch_add(1, std::memory_order_acq_rel);
            serving_epoch_.store(granted_epoch_, std::memory_order_release);
            lease_snapshot_version_.fetch_add(1, std::memory_order_release);
            if (publish_epoch_) {
                publish_epoch_(granted_epoch_, true);
            }
            KVCM_LOG_INFO("recovery callback completed, role=LEADER, epoch=%lu", epoch);
            transition_cv_.notify_all();
            return true;
        }
        // Recovery has started and may have side effects; cleanup is mandatory
        // even if the lock was lost before readiness could be published.
        TransitionToState(RoleState::DEMOTING);
        KVCM_LOG_INFO("discard recovery result, epoch=%lu, current_epoch=%lu", epoch, lock_epoch_);
    }
    KVCM_LOG_INFO("begin cleanup");
    InvokeHandler(no_longer_leader_handler_);
    {
        std::lock_guard guard(transition_mutex_);
        TransitionToState(RoleState::FOLLOWER);
        KVCM_LOG_INFO("cleanup callback completed, role=FOLLOWER, epoch=%lu", lock_epoch_);
        transition_cv_.notify_all();
    }
    return true;
}

bool LeaderElector::HasPendingTransitionLocked() const {
    return (role_state_.load() == RoleState::FOLLOWER && lock_acquired_.load()) ||
           (role_state_.load() == RoleState::LEADER && !lock_acquired_.load());
}

void LeaderElector::InvokeHandler(const HandlerFuncType &handler) {
    // Preserve the existing callback failure behavior: log exceptions and
    // continue the lifecycle; do not introduce retries or propagate errors.
    try {
        if (handler) {
            handler();
        }
    } catch (const std::exception &e) {
        KVCM_LOG_ERROR("exception during state transition: %s", e.what());
    } catch (...) { KVCM_LOG_ERROR("unknown exception during state transition"); }
}

// ==================== 租约状态更新 ====================

bool LeaderElector::CanCampaignLocked(int64_t current_time) const {
    // A started recovery must be cleaned up before this node can campaign again.
    if (!campaign_enabled_.load() || stop_flag_ || release_in_progress_ || lock_acquired_.load() ||
        role_state_.load() != RoleState::FOLLOWER || current_time < next_can_campaign_time_us_.load()) {
        return false;
    }
    try {
        return !campaign_eligibility_ || campaign_eligibility_();
    } catch (...) {
        return false;
    }
}

bool LeaderElector::AcceptLease(int64_t current_time,
                                int64_t expiration,
                                uint64_t request_epoch,
                                uint64_t granted_epoch) {
    {
        std::lock_guard guard(transition_mutex_);
        int64_t now = std::max(current_time, LeaseNowUs());
        if (request_epoch == lock_epoch_ && CanCampaignLocked(now) && (!Fenced() || granted_epoch > granted_epoch_) &&
            now <= expiration - loop_interval_us_) {
            ++lock_epoch_;
            granted_epoch_ = granted_epoch;
            if (publish_epoch_) {
                publish_epoch_(granted_epoch_, false);
            }
            lease_snapshot_version_.fetch_add(1, std::memory_order_acq_rel);
            lease_epoch_snapshot_.store(granted_epoch, std::memory_order_release);
            lock_acquired_.store(true);
            lease_expiration_time_us_.store(expiration);
            lease_snapshot_version_.fetch_add(1, std::memory_order_release);
            {
                std::unique_lock holder_guard(current_lock_holder_mutex_);
                current_lock_holder_ = lock_value_;
            }
            transition_cv_.notify_all();
            return true;
        }
        KVCM_LOG_INFO("discard acquisition result, epoch=%lu, current_epoch=%lu", request_epoch, lock_epoch_);
    }
    // This lock-loop thread cannot start another acquisition before releasing
    // the rejected result; Unlock checks the holder before deleting the key.
    ReleaseLock(granted_epoch);
    return false;
}

void LeaderElector::LoseLeaseLocked(int64_t current_time) {
    promotion_progress_us_ = -1;
    lease_snapshot_version_.fetch_add(1, std::memory_order_acq_rel);
    serving_epoch_.store(0, std::memory_order_release);
    lease_epoch_snapshot_.store(0, std::memory_order_release);
    ++lock_epoch_;
    bool was_acquired = lock_acquired_.exchange(false);
    lease_expiration_time_us_.store(-1);
    lease_snapshot_version_.fetch_add(1, std::memory_order_release);
    if (was_acquired) {
        if (lease_) {
            lease_->Revoke();
        }
        int64_t forbid_time = forbid_campaign_time_ms_.load();
        if (forbid_time > 0) {
            int64_t next_campaign_time = current_time + forbid_time * 1000;
            next_can_campaign_time_us_.store(next_campaign_time);
            KVCM_LOG_INFO("set next campaign time to %ld (delay %ld ms)", next_campaign_time, forbid_time);
        }
        {
            std::lock_guard holder_guard(current_lock_holder_mutex_);
            if (current_lock_holder_ == lock_value_) {
                current_lock_holder_.clear();
            }
        }
        // Only the request gate runs here. Draining requests and cleanup remain
        // on the worker, so lease checks never wait for a slow lifecycle callback.
        InvokeHandler(leadership_lost_handler_);
        if (publish_epoch_) {
            publish_epoch_(0, false);
        }
        KVCM_LOG_INFO("leadership revoked, role=%s, epoch=%lu", RoleStateToString(role_state_.load()), lock_epoch_);
    }
    transition_cv_.notify_all();
}

ErrorCode LeaderElector::ReleaseLock(uint64_t granted_epoch) {
    if (Fenced() && !granted_epoch)
        return EC_NOENT;
    ErrorCode ec = Fenced() ? coordination_backend_->UpdateEpochLease(
                                  lock_key_, lock_value_, CoordinationBackend::LeaseAction::Release, 0, granted_epoch)
                            : coordination_backend_->Unlock(lock_key_, lock_value_);
    if (ec == EC_OK) {
        KVCM_LOG_INFO("release lock success");
    } else if (ec != EC_NOENT && ec != EC_MISMATCH) {
        KVCM_LOG_WARN("release lock failed, key=[%s] node=[%s] epoch=%lu error_code=%d",
                      lock_key_.c_str(),
                      lock_value_.c_str(),
                      granted_epoch,
                      ec);
    }

    // Serialize release completion with discovery publication. A query which
    // read the old self-held key must not publish it after this cleanup.
    std::lock_guard transition_guard(transition_mutex_);
    if (!lock_acquired_.load()) {
        ++lock_epoch_;
        std::unique_lock holder_guard(current_lock_holder_mutex_);
        if (current_lock_holder_ == lock_value_) {
            current_lock_holder_.clear();
        }
    }
    return ec;
}

// ==================== 查询接口 ====================

bool LeaderElector::IsLeader() const { return lock_acquired_.load() && (!lease_ || lease_->IsValid()); }

RoleState LeaderElector::GetRoleState() const { return role_state_.load(); }

const char *LeaderElector::RoleStateToString(const RoleState state) {
    switch (state) {
    case RoleState::FOLLOWER:
        return "FOLLOWER";
    case RoleState::PROMOTING:
        return "PROMOTING";
    case RoleState::LEADER:
        return "LEADER";
    case RoleState::DEMOTING:
        return "DEMOTING";
    default:
        return "UNKNOWN";
    }
}

bool LeaderElector::IsStableState() const {
    std::lock_guard guard(transition_mutex_);
    return IsStableStateLocked();
}

bool LeaderElector::IsStableStateLocked() const {
    RoleState state = role_state_.load();
    return (state == RoleState::LEADER || state == RoleState::FOLLOWER) && !HasPendingTransitionLocked() &&
           !release_in_progress_;
}

bool LeaderElector::WaitForStableState(int64_t timeout_ms) {
    if (IsStableState()) {
        return true;
    }

    std::unique_lock<std::mutex> lock(transition_mutex_);

    if (timeout_ms < 0) {
        transition_cv_.wait(lock, [this] { return IsStableStateLocked(); });
        return true;
    } else {
        return transition_cv_.wait_for(
            lock, std::chrono::milliseconds(timeout_ms), [this] { return IsStableStateLocked(); });
    }
}

int64_t LeaderElector::ToWallTimeUs(int64_t lease_time_us) const noexcept {
    if (lease_time_us < 0 || !boot_time_lease_clock_.load()) {
        return lease_time_us;
    }
    const auto now = LeaseNowUs();
    return now < 0 ? -1 : TimestampUtil::GetCurrentTimeUs() + (lease_time_us - now);
}

int64_t LeaderElector::GetLeaseExpirationTime() const { return ToWallTimeUs(lease_expiration_time_us_.load()); }

// ==================== 配置接口 ====================

void LeaderElector::SetNoLongerLeaderHandler(const HandlerFuncType &handler) { no_longer_leader_handler_ = handler; }

void LeaderElector::SetBecomeLeaderHandler(const HandlerFuncType &handler) {
    if (!handler) {
        promote_ = {};
        return;
    }
    promote_ = [handler] {
        handler();
        return true;
    };
}

void LeaderElector::SetLeadershipLostHandler(const HandlerFuncType &handler) { leadership_lost_handler_ = handler; }

bool LeaderElector::RunIfCurrentPromotionValid(const HandlerFuncType &handler) {
    std::lock_guard guard(transition_mutex_);
    const auto now = LeaseNowUs();
    if (role_state_.load() != RoleState::PROMOTING || promotion_epoch_ != lock_epoch_ || stop_flag_ ||
        PromotionStalledLocked(now) || !CheckLeaseLocked(now)) {
        return false;
    }
    handler();
    return true;
}

bool LeaderElector::RunIfServingEpoch(uint64_t epoch, const HandlerFuncType &handler) {
    std::lock_guard guard(transition_mutex_);
    if (stop_flag_ || !IsServingEpoch(epoch)) {
        return false;
    }
    handler();
    return true;
}

void LeaderElector::SetForbidCampaignLeaderTimeMs(int64_t forbid_time) { forbid_campaign_time_ms_ = forbid_time; }

int64_t LeaderElector::GetForbidCampaignLeaderTimeMs() const { return forbid_campaign_time_ms_; }

void LeaderElector::SetGracefulReleaseWaitMs(int64_t wait_ms) {
    graceful_release_wait_us_.store(std::max<int64_t>(0, wait_ms) * 1000, std::memory_order_relaxed);
}

int64_t LeaderElector::GetGracefulReleaseWaitMs() const {
    return graceful_release_wait_us_.load(std::memory_order_relaxed) / 1000;
}

int64_t LeaderElector::GetLastLoopTimeUs() const { return ToWallTimeUs(last_loop_time_.load()); }

std::string LeaderElector::GetLeaderNodeID() const {
    std::unique_lock guard(current_lock_holder_mutex_);
    return current_lock_holder_;
}

std::string LeaderElector::GetSelfNodeID() const { return lock_value_; }

ErrorCode LeaderElector::SetNodeInfo(const std::string &node_id, const NodeEndpointInfo &node_info) {
    std::string key = "_TAIR_KVCM_NODE_INFO_" + node_id;
    return coordination_backend_->SetValue(key, node_info.ToJsonString());
}

ErrorCode LeaderElector::SetSelfNodeInfo(const NodeEndpointInfo &node_info) {
    ErrorCode ec = SetNodeInfo(GetSelfNodeID(), node_info);
    if (ec == EC_OK) {
        std::lock_guard<std::mutex> guard(self_node_info_mutex_);
        self_node_info_cache_ = std::make_unique<NodeEndpointInfo>(node_info);
    }
    return ec;
}

ErrorCode LeaderElector::GetSelfNodeInfo(NodeEndpointInfo &out_node_info) const {
    std::lock_guard<std::mutex> guard(self_node_info_mutex_);
    if (!self_node_info_cache_) {
        return EC_NOENT;
    }
    out_node_info = *self_node_info_cache_;
    return EC_OK;
}

ErrorCode LeaderElector::GetNodeInfo(const std::string &node_id, NodeEndpointInfo &out_node_info) {
    std::string key = "_TAIR_KVCM_NODE_INFO_" + node_id;
    std::string json_str;
    ErrorCode ec = coordination_backend_->GetValue(key, json_str);
    if (ec != EC_OK) {
        return ec;
    }
    if (!out_node_info.FromJsonString(json_str)) {
        KVCM_LOG_ERROR("Failed to parse node info JSON for node_id[%s]", node_id.c_str());
        return EC_ERROR;
    }
    return EC_OK;
}

ErrorCode LeaderElector::GetLeaderNodeInfo(NodeEndpointInfo &out_node_info) {
    std::string leader_node_id = GetLeaderNodeID();
    if (leader_node_id.empty()) {
        return EC_NOENT;
    }
    // 自身是 leader 时直接使用本地缓存，避免 coordination backend 的远程调用
    if (leader_node_id == GetSelfNodeID()) {
        return GetSelfNodeInfo(out_node_info);
    }
    return GetNodeInfo(leader_node_id, out_node_info);
}

} // namespace kv_cache_manager
