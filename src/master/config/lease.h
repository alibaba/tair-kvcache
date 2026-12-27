#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <utility>

namespace kv_cache_manager {

// One local deadline per election key. Only the serialized acquisition path
// may grant a new term. A reader can revoke an expired term during a slow CAS.
class Lease {
public:
    explicit Lease(std::function<int64_t()> clock, std::function<uint64_t()> eligibility = {})
        : now_ms_(std::move(clock)), eligibility_(std::move(eligibility)) {}

    int64_t NowMs() const { return now_ms_(); }
    uint64_t Eligibility() const noexcept {
        try {
            return eligibility_ ? eligibility_() : 1;
        } catch (...) {
            return 0;
        }
    }

    bool IsValid() const {
        auto deadline = Deadline();
        while (deadline) {
            // Sample the clock after consulting the dependency. A process
            // pause in that callback must consume the remaining budget.
            const auto eligible = Eligibility();
            const auto now = now_ms_();
            if (now >= 0 && now < deadline && eligible && eligible == eligibility_epoch_.load()) {
                return now < Deadline();
            }
            if (deadline_ms_.compare_exchange_strong(deadline, 0)) {
                return false;
            }
        }
        return false;
    }

    int64_t Deadline() const { return deadline_ms_.load(std::memory_order_acquire); }
    uint64_t Epoch() const { return epoch_.load(std::memory_order_acquire); }
    void Grant(uint64_t epoch, int64_t deadline, uint64_t eligibility_epoch = 1) {
        eligibility_epoch_.store(eligibility_epoch, std::memory_order_release);
        epoch_.store(epoch, std::memory_order_release);
        deadline_ms_.store(deadline, std::memory_order_release);
    }
    void Revoke() { deadline_ms_.store(0, std::memory_order_release); }
    bool Renew(int64_t now, int64_t next) {
        auto deadline = Deadline();
        return now >= 0 && now < deadline && now < next && deadline_ms_.compare_exchange_strong(deadline, next);
    }

private:
    const std::function<int64_t()> now_ms_;
    const std::function<uint64_t()> eligibility_;
    std::atomic<uint64_t> eligibility_epoch_{1};
    std::atomic<uint64_t> epoch_{0};
    mutable std::atomic<int64_t> deadline_ms_{0};
};

// Capture the grant once at promotion. Re-acquiring the same key never
// authorizes work that was admitted during an earlier term.
class LeaseTerm {
public:
    LeaseTerm() = default;
    explicit LeaseTerm(std::shared_ptr<const Lease> lease)
        : lease_(std::move(lease)), epoch_(lease_ ? lease_->Epoch() : 0) {}
    bool IsValid() const { return !lease_ || (lease_->IsValid() && lease_->Epoch() == epoch_); }

private:
    std::shared_ptr<const Lease> lease_;
    uint64_t epoch_ = 0;
};

} // namespace kv_cache_manager
