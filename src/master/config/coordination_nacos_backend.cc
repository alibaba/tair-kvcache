#include "src/master/config/coordination_nacos_backend.h"

#include <ctime>
#include <limits>

#include "src/master/common/jsonizable.h"
#include "src/master/common/timestamp_util.h"

namespace kv_cache_manager {

struct CoordinationNacosBackend::Lease : Jsonizable {
    std::string owner;
    std::string endpoint;
    uint64_t epoch = 0;
    uint64_t sequence = 0;
    int64_t ttl_ms = 0;

    bool FromRapidValue(const rapidjson::Value &v) override {
        return v.IsObject() && v.HasMember("owner") && Get(v, "owner", owner) && Get(v, "epoch", epoch) && epoch &&
               v.HasMember("sequence") && Get(v, "sequence", sequence) && v.HasMember("ttl_ms") &&
               Get(v, "ttl_ms", ttl_ms) && Get(v, "endpoint", endpoint) &&
               (owner.empty() ? ttl_ms == 0 : ttl_ms > 0 && ttl_ms <= 86400000);
    }
    void ToRapidWriter(rapidjson::Writer<rapidjson::StringBuffer> &writer) const noexcept override {
        Put(writer, "owner", owner);
        Put(writer, "endpoint", endpoint);
        Put(writer, "epoch", epoch);
        Put(writer, "sequence", sequence);
        Put(writer, "ttl_ms", ttl_ms);
    }
};

namespace {
constexpr std::string_view kNodePrefix = "_TAIR_KVCM_NODE_INFO_";
}

int64_t CoordinationNacosBackend::LeaseTimeMs() {
#ifdef __linux__
    // A suspended machine can miss the entire term while a peer takes over.
    timespec ts{};
    if (clock_gettime(CLOCK_BOOTTIME, &ts) != 0) {
        return -1;
    }
    return ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
#else
    return TimestampUtil::GetSteadyTimeMs();
#endif
}

CoordinationNacosBackend::Observation &CoordinationNacosBackend::ObserveLocked(const std::string &key) {
    auto [it, inserted] = observations_.try_emplace(key, key, head_.load(std::memory_order_relaxed));
    if (inserted) {
        head_.store(&it->second, std::memory_order_release);
    }
    return it->second;
}

bool CoordinationNacosBackend::IsLeaseValid(const std::string &key) const {
    for (auto *seen = head_.load(std::memory_order_acquire); seen; seen = seen->next) {
        if (seen->key == key) {
            auto deadline = seen->local_deadline_ms.load(std::memory_order_acquire);
            while (deadline) {
                const auto now = now_ms_();
                if (now >= 0 && now < deadline) {
                    return true;
                }
                // Revoke only the expired deadline. If renewal won the race,
                // compare_exchange reloads the deadline for the next check.
                if (seen->local_deadline_ms.compare_exchange_strong(deadline, 0)) {
                    return false;
                }
            }
            return false;
        }
    }
    return false;
}

ErrorCode CoordinationNacosBackend::ReadLease(const std::string &key, Lease &lease, Observation &seen) {
    if (key.empty()) {
        return EC_BADARGS;
    }
    NacosConfigClient::Record row;
    auto ec = client_.Read("lease-" + key, row);
    if (ec == EC_NOENT) {
        // Lease rows survive release. Do not reset a previously observed epoch.
        return seen.epoch ? EC_IO_ERROR : EC_NOENT;
    }
    if (ec != EC_OK) {
        return ec;
    }
    if (!lease.FromJsonString(row.content) || lease.epoch < seen.epoch) {
        return EC_IO_ERROR;
    }
    // A contender must observe the SAME revision for a full TTL. The
    // publication is conditional on that revision, so delayed reads can
    // postpone takeover but cannot grant a second lease. No shared clock.
    if (seen.version != row.version) {
        if (seen.local_epoch && (lease.epoch != seen.local_epoch || lease.owner != seen.owner)) {
            seen.local_deadline_ms.store(0, std::memory_order_release);
        }
        const auto observed = now_ms_();
        if (observed < 0) {
            return EC_IO_ERROR;
        }
        seen.version = row.version;
        seen.epoch = lease.epoch;
        seen.owner = lease.owner;
        seen.endpoint = lease.endpoint;
        seen.deadline_ms = observed + lease.ttl_ms + lease.ttl_ms / 10;
    }
    return EC_OK;
}

ErrorCode CoordinationNacosBackend::GetLockHolder(const std::string &key, std::string &owner, int64_t &expiration_ms) {
    std::lock_guard guard(mutex_);
    auto &seen = ObserveLocked(key);
    const auto now = now_ms_();
    if (now < 0) {
        return EC_IO_ERROR;
    }
    if (now < seen.next_poll_ms) {
        return EC_PARTIAL_OK;
    }
    seen.next_poll_ms = now + 1000;
    Lease lease;
    auto ec = ReadLease(key, lease, seen);
    if (ec != EC_OK) {
        return ec;
    }
    auto deadline = seen.deadline_ms;
    if (seen.local_epoch == lease.epoch) {
        deadline = seen.local_deadline_ms.load(std::memory_order_relaxed);
    }
    const auto after = now_ms_();
    if (after < 0) {
        return EC_IO_ERROR;
    }
    const auto remaining = deadline - after;
    if (lease.owner.empty() || remaining <= 0) {
        return EC_NOENT;
    }
    owner = lease.owner;
    expiration_ms = TimestampUtil::GetCurrentTimeMs() + remaining;
    return EC_OK;
}

ErrorCode CoordinationNacosBackend::UpdateEpochLease(
    const std::string &key, const std::string &owner, LeaseAction action, int64_t ttl_ms, uint64_t &epoch) {
    if (key.empty() || owner.empty() || (action != LeaseAction::Release && (ttl_ms <= 0 || ttl_ms > 86400000))) {
        return EC_BADARGS;
    }
    std::lock_guard guard(mutex_);
    auto &seen = ObserveLocked(key);
    const auto start = now_ms_();
    if (start < 0) {
        seen.local_deadline_ms.store(0, std::memory_order_release);
        return EC_IO_ERROR;
    }
    if (action == LeaseAction::Renew) {
        if (!epoch || epoch != seen.local_epoch || owner != seen.owner) {
            return EC_MISMATCH;
        }
        if (!IsLeaseValid(key)) {
            return EC_NOENT;
        }
        if (start < seen.next_renew_ms) {
            return EC_PARTIAL_OK;
        }
        seen.next_renew_ms = start + 1000; // Bound retries after an I/O failure.
    }
    Lease lease;
    auto ec = ReadLease(key, lease, seen);
    if (ec != EC_OK && ec != EC_NOENT) {
        return ec;
    }
    if (action == LeaseAction::Acquire) {
        if (!lease.owner.empty() && now_ms_() < seen.deadline_ms) {
            return EC_EXIST;
        }
        if (lease.epoch == std::numeric_limits<uint64_t>::max()) {
            return EC_ERROR;
        }
        ++lease.epoch;
        lease.sequence = 0;
        lease.owner = owner;
        lease.endpoint = owner == self_id_ ? self_info_ : "";
        lease.ttl_ms = ttl_ms;
    } else {
        if (lease.owner.empty()) {
            return EC_NOENT;
        }
        if (lease.owner != owner || lease.epoch != epoch || epoch != seen.local_epoch) {
            return EC_MISMATCH;
        }
        if (action == LeaseAction::Renew && !IsLeaseValid(key)) {
            return EC_NOENT;
        }
        if (action == LeaseAction::Release) {
            lease.owner.clear();
            lease.endpoint.clear();
            lease.ttl_ms = 0;
        } else {
            lease.ttl_ms = ttl_ms;
        }
        ++lease.sequence;
    }
    ec = client_.CompareExchange("lease-" + key, seen.version, lease.ToJsonString());
    if (ec != EC_OK) {
        if (ec == EC_MISMATCH && action == LeaseAction::Renew) {
            seen.local_deadline_ms.store(0, std::memory_order_release);
        }
        return ec == EC_MISMATCH && action == LeaseAction::Acquire ? EC_EXIST : ec;
    }

    // Charge all request latency to the new lease. A late acknowledgement
    // cannot restore an expired term, even if the server committed the write.
    const auto next = start + lease.ttl_ms;
    const auto now = now_ms_();
    if (now < 0) {
        seen.local_deadline_ms.store(0, std::memory_order_release);
        return EC_IO_ERROR;
    }
    if (action == LeaseAction::Renew) {
        auto deadline = seen.local_deadline_ms.load(std::memory_order_relaxed);
        if (now >= deadline || now >= next || !seen.local_deadline_ms.compare_exchange_strong(deadline, next)) {
            return EC_NOENT;
        }
    } else if (action == LeaseAction::Acquire && now >= next) {
        return EC_NOENT;
    }
    seen.epoch = epoch = lease.epoch;
    seen.owner = lease.owner;
    seen.endpoint = lease.endpoint;
    seen.local_epoch = lease.owner.empty() ? 0 : epoch;
    seen.next_renew_ms = start + lease.ttl_ms / 5;
    seen.next_poll_ms = 0;
    if (action != LeaseAction::Renew) {
        seen.local_deadline_ms.store(lease.owner.empty() ? 0 : next, std::memory_order_release);
    }
    return EC_OK;
}

ErrorCode CoordinationNacosBackend::TryLock(const std::string &key, const std::string &owner, int64_t ttl_ms) {
    uint64_t epoch = 0;
    return UpdateEpochLease(key, owner, LeaseAction::Acquire, ttl_ms, epoch);
}

ErrorCode CoordinationNacosBackend::RenewLock(const std::string &key, const std::string &owner, int64_t ttl_ms) {
    uint64_t epoch;
    {
        std::lock_guard guard(mutex_);
        epoch = ObserveLocked(key).local_epoch;
    }
    return UpdateEpochLease(key, owner, LeaseAction::Renew, ttl_ms, epoch);
}

ErrorCode CoordinationNacosBackend::Unlock(const std::string &key, const std::string &owner) {
    uint64_t epoch;
    {
        std::lock_guard guard(mutex_);
        epoch = ObserveLocked(key).local_epoch;
    }
    return UpdateEpochLease(key, owner, LeaseAction::Release, 0, epoch);
}

ErrorCode CoordinationNacosBackend::SetValue(const std::string &key, const std::string &value) {
    if (key.empty()) {
        return EC_BADARGS;
    }
    // Publish discovery data with the lease instead of accumulating a
    // permanent configuration for every incarnation of a node.
    if (key.compare(0, kNodePrefix.size(), kNodePrefix) == 0) {
        std::lock_guard guard(mutex_);
        self_id_ = key.substr(kNodePrefix.size());
        self_info_ = value;
        return EC_OK;
    }
    NacosConfigClient::Record row;
    auto ec = client_.Read("kv-" + key, row);
    if (ec != EC_OK && ec != EC_NOENT) {
        return ec;
    }
    return client_.CompareExchange("kv-" + key, row.version, value);
}

ErrorCode CoordinationNacosBackend::CreateValue(const std::string &key, const std::string &value) {
    if (key.empty()) {
        return EC_BADARGS;
    }
    auto ec = client_.CompareExchange("kv-" + key, "", value);
    return ec == EC_MISMATCH ? EC_EXIST : ec;
}

ErrorCode CoordinationNacosBackend::GetValue(const std::string &key, std::string &value) {
    if (key.empty()) {
        return EC_BADARGS;
    }
    if (key.compare(0, kNodePrefix.size(), kNodePrefix) == 0) {
        std::lock_guard guard(mutex_);
        const auto id = key.substr(kNodePrefix.size());
        if (!id.empty() && id == self_id_) {
            value = self_info_;
            return EC_OK;
        }
        const auto now = now_ms_();
        for (const auto &[name, seen] : observations_) {
            if (seen.owner == id && !seen.endpoint.empty() && now >= 0 && now < seen.deadline_ms) {
                value = seen.endpoint;
                return EC_OK;
            }
        }
        return EC_NOENT;
    }
    NacosConfigClient::Record row;
    auto ec = client_.Read("kv-" + key, row);
    if (ec == EC_OK) {
        value = std::move(row.content);
    }
    return ec;
}
} // namespace kv_cache_manager
