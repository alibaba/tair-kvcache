#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <shared_mutex>

namespace kv_cache_manager {

class ServiceImplBase {
public:
    ServiceImplBase() = default;
    virtual ~ServiceImplBase() = default;

    // 禁止拷贝
    ServiceImplBase(const ServiceImplBase &) = delete;
    ServiceImplBase &operator=(const ServiceImplBase &) = delete;

    // 优雅降级方法：停止接受新请求并等待当前请求完成
    void DisableLeaderOnlyRequests();
    void EnableLeaderOnlyRequests();
    void WaitForAllLeaderOnlyRequestsToComplete();
    // Planned handoff pauses admission while existing requests retain their epoch.
    void PauseLeaderOnlyAdmission(bool paused) { leader_admission_paused_.store(paused); }
    bool DrainLeaderOnlyRequestsUntil(std::chrono::steady_clock::time_point deadline);
    // Configure before admitting traffic; the provider only reads local lease state.
    void SetLeaderRequestEpochProvider(std::function<uint64_t()> provider);
    uint64_t CurrentLeaderRequestEpoch() const noexcept;
    bool IsLeaderRequestEpochCurrent(uint64_t epoch) const noexcept;
    bool AcceptingLeaderRequests() const {
        return !leader_admission_paused_.load() && CurrentLeaderRequestEpoch() != 0;
    }

    // Auxiliary RPCs share Meta's admission and drain when replication is enabled.
    class LeaderRequest {
    public:
        explicit LeaderRequest(const std::shared_ptr<ServiceImplBase> &gate) : gate_(gate) {
            if (gate_) {
                gate_->CheckAndIncrementRequestCount(true, &epoch_);
            }
        }
        ~LeaderRequest() {
            if (gate_ && epoch_ != 0) {
                gate_->DecrementRequestCount(true);
            }
        }
        LeaderRequest(const LeaderRequest &) = delete;
        LeaderRequest &operator=(const LeaderRequest &) = delete;
        bool Current() const { return !gate_ || gate_->IsLeaderRequestEpochCurrent(epoch_); }

    private:
        std::shared_ptr<ServiceImplBase> gate_;
        uint64_t epoch_ = 0;
    };

protected:
    bool CheckAndIncrementRequestCount(bool is_leader_only, uint64_t *out_epoch = nullptr);
    void DecrementRequestCount(bool is_leader_only);

private:
    // 请求控制机制
    std::atomic<bool> is_accepting_leader_only_requests_{true};
    std::atomic<bool> leader_admission_paused_{false};
    std::atomic<int> active_request_count_{0};
    std::atomic<int> active_leader_only_request_count_{0};
    std::condition_variable_any leader_only_request_done_cv_;
    std::shared_mutex state_mutex_;
    std::function<uint64_t()> leader_request_epoch_provider_;
};

} // namespace kv_cache_manager
