#include "src/master/config/coordination_nacos_backend.h"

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

// Publish the endpoint together with ownership. A process restart must not
// leave a new permanent config behind for each incarnation of a replica.
ErrorCode CoordinationNacosBackend::SetNodeInfo(const std::string &id, const std::string &info) {
    std::lock_guard guard(mutex_);
    self_id_ = id;
    self_info_ = info;
    return EC_OK;
}

ErrorCode CoordinationNacosBackend::GetNodeInfo(const std::string &id, std::string &info) {
    std::lock_guard guard(mutex_);
    if (!id.empty() && id == self_id_) {
        info = self_info_;
        return EC_OK;
    }
    for (const auto &[key, seen] : observations_) {
        if (seen.owner == id && !seen.endpoint.empty() && TimestampUtil::GetSteadyTimeMs() < seen.deadline_ms) {
            info = seen.endpoint;
            return EC_OK;
        }
    }
    return EC_NOENT;
}

bool CoordinationNacosBackend::ShouldPollLease(const std::string &key, bool holding) {
    std::lock_guard guard(mutex_);
    auto &seen = observations_[key];
    auto &next = holding ? seen.next_renew_ms : seen.next_poll_ms;
    const auto now = TimestampUtil::GetSteadyTimeMs();
    if (now < next) {
        return false;
    }
    // Poll as a standby or retry a failed renewal at most once per second.
    // Successful publications schedule the next renewal separately.
    next = now + 1000;
    return true;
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
        seen.version = row.version;
        seen.epoch = lease.epoch;
        seen.owner = lease.owner;
        seen.endpoint = lease.endpoint;
        seen.deadline_ms = TimestampUtil::GetSteadyTimeMs() + lease.ttl_ms + lease.ttl_ms / 10;
    }
    return EC_OK;
}

ErrorCode CoordinationNacosBackend::GetLockHolder(const std::string &key, std::string &owner, int64_t &expiration_ms) {
    std::lock_guard guard(mutex_);
    auto &seen = observations_[key];
    Lease lease;
    auto ec = ReadLease(key, lease, seen);
    if (ec != EC_OK) {
        return ec;
    }
    const auto deadline = seen.local_epoch == lease.epoch ? seen.local_deadline_ms : seen.deadline_ms;
    if (lease.owner.empty() || deadline <= TimestampUtil::GetSteadyTimeMs()) {
        return EC_NOENT;
    }
    owner = lease.owner;
    expiration_ms = deadline;
    return EC_OK;
}

ErrorCode CoordinationNacosBackend::UpdateEpochLease(
    const std::string &key, const std::string &owner, LeaseAction action, int64_t ttl_ms, uint64_t &epoch) {
    if (key.empty() || owner.empty() || (action != LeaseAction::Release && (ttl_ms <= 0 || ttl_ms > 86400000))) {
        return EC_BADARGS;
    }
    std::lock_guard guard(mutex_);
    auto &seen = observations_[key];
    Lease lease;
    auto ec = ReadLease(key, lease, seen);
    if (ec != EC_OK && ec != EC_NOENT) {
        return ec;
    }
    const auto now = TimestampUtil::GetSteadyTimeMs();
    if (action == LeaseAction::Acquire) {
        if (!lease.owner.empty() && TimestampUtil::GetSteadyTimeMs() < seen.deadline_ms) {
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
        if (action == LeaseAction::Renew && now >= seen.local_deadline_ms) {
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
    if (ec == EC_OK) {
        seen.epoch = epoch = lease.epoch;
        seen.local_epoch = lease.owner.empty() ? 0 : epoch;
        seen.local_deadline_ms = now + lease.ttl_ms;
        seen.next_renew_ms = now + lease.ttl_ms / 5;
    }
    return ec == EC_MISMATCH && action == LeaseAction::Acquire ? EC_EXIST : ec;
}

ErrorCode CoordinationNacosBackend::TryLock(const std::string &key, const std::string &owner, int64_t ttl_ms) {
    uint64_t epoch = 0;
    return UpdateEpochLease(key, owner, LeaseAction::Acquire, ttl_ms, epoch);
}

ErrorCode CoordinationNacosBackend::RenewLock(const std::string &key, const std::string &owner, int64_t ttl_ms) {
    uint64_t epoch;
    {
        std::lock_guard guard(mutex_);
        epoch = observations_[key].local_epoch;
    }
    return UpdateEpochLease(key, owner, LeaseAction::Renew, ttl_ms, epoch);
}

ErrorCode CoordinationNacosBackend::Unlock(const std::string &key, const std::string &owner) {
    uint64_t epoch;
    {
        std::lock_guard guard(mutex_);
        epoch = observations_[key].local_epoch;
    }
    return UpdateEpochLease(key, owner, LeaseAction::Release, 0, epoch);
}

ErrorCode CoordinationNacosBackend::SetValue(const std::string &key, const std::string &value) {
    if (key.empty()) {
        return EC_BADARGS;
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
    NacosConfigClient::Record row;
    auto ec = client_.Read("kv-" + key, row);
    if (ec == EC_OK) {
        value = std::move(row.content);
    }
    return ec;
}
} // namespace kv_cache_manager
