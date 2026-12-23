#include "src/master/service/service_impl_base.h"

#include <utility>

#include "src/master/common/logger.h"

namespace kv_cache_manager {

void ServiceImplBase::SetLeaderRequestEpochProvider(std::function<uint64_t()> provider) {
    leader_request_epoch_provider_ = std::move(provider);
}

uint64_t ServiceImplBase::CurrentLeaderRequestEpoch() const noexcept {
    if (!is_accepting_leader_only_requests_.load(std::memory_order_acquire)) {
        return 0;
    }
    try {
        return leader_request_epoch_provider_ ? leader_request_epoch_provider_() : 1;
    } catch (...) {
        return 0;
    }
}

bool ServiceImplBase::AcceptingLeaderRequests() const {
    if (leader_admission_paused_.load()) {
        return false;
    }
    // Replication checks the serving epoch on the request path. Other backends may bind a local lease.
    if (leader_request_epoch_provider_) {
        return CurrentLeaderRequestEpoch() != 0;
    }
    std::shared_lock lock(state_mutex_);
    return is_accepting_leader_only_requests_.load(std::memory_order_acquire) && lease_.IsValid();
}

bool ServiceImplBase::IsLeaderRequestEpochCurrent(uint64_t epoch) const noexcept {
    // Without epoch fencing, demotion closes admission but lets accepted calls finish normally.
    return epoch != 0 && (!leader_request_epoch_provider_ || CurrentLeaderRequestEpoch() == epoch);
}

void ServiceImplBase::DisableLeaderOnlyRequests() {
    is_accepting_leader_only_requests_.store(false, std::memory_order_release);
    KVCM_LOG_INFO("Service stopped accepting new leader-only requests");
}

void ServiceImplBase::EnableLeaderOnlyRequests(LeaseTerm lease) {
    std::unique_lock lock(state_mutex_);
    lease_ = std::move(lease);
    is_accepting_leader_only_requests_.store(true, std::memory_order_release);
    KVCM_LOG_INFO("Service started accepting new leader-only requests");
}

void ServiceImplBase::WaitForAllLeaderOnlyRequestsToComplete() {
    std::unique_lock<std::shared_mutex> lock(state_mutex_);
    leader_only_request_done_cv_.wait(
        lock, [this]() { return active_leader_only_request_count_.load(std::memory_order_acquire) == 0; });
    KVCM_LOG_INFO("Service all leader-only requests completed");
}

bool ServiceImplBase::DrainLeaderOnlyRequestsUntil(std::chrono::steady_clock::time_point deadline) {
    std::unique_lock lock(state_mutex_);
    return leader_only_request_done_cv_.wait_until(
        lock, deadline, [this] { return active_leader_only_request_count_.load(std::memory_order_acquire) == 0; });
}

bool ServiceImplBase::CheckAndIncrementRequestCount(bool is_leader_only, uint64_t *out_epoch) {
    std::shared_lock<std::shared_mutex> lock(state_mutex_);
    if (out_epoch) {
        *out_epoch = 0;
    }
    if (is_leader_only) {
        const auto epoch = CurrentLeaderRequestEpoch();
        if (epoch == 0 || leader_admission_paused_.load() || !lease_.IsValid()) {
            return false;
        }
        if (out_epoch) {
            *out_epoch = epoch;
        }
        active_leader_only_request_count_.fetch_add(1, std::memory_order_relaxed);
    }
    active_request_count_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void ServiceImplBase::DecrementRequestCount(bool is_leader_only) {
    active_request_count_.fetch_sub(1, std::memory_order_relaxed);
    if (is_leader_only) {
        // Serialize the final decrement with the drain predicate and its wait
        // registration, so the completion notification cannot be lost.
        std::shared_lock<std::shared_mutex> lock(state_mutex_);
        int prev_count = active_leader_only_request_count_.fetch_sub(1, std::memory_order_relaxed);
        if (prev_count == 1) {
            leader_only_request_done_cv_.notify_all();
        }
    }
}

} // namespace kv_cache_manager
