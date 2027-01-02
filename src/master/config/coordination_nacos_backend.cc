#include "src/master/config/coordination_nacos_backend.h"

#include <algorithm>
#include <ctime>
#include <limits>
#include <tuple>

#include "src/master/common/logger.h"
#include "src/master/common/string_util.h"
#include "src/master/common/timestamp_util.h"
#include "src/master/config/nacos_lease_record.h"
#include "src/master/config/nacos_replica_state.h"

namespace kv_cache_manager {

namespace {
constexpr std::string_view kNodePrefix = "_TAIR_KVCM_NODE_INFO_";
constexpr int64_t kDiscoveryIntervalMs = 1000;
constexpr int64_t kElectionPollMs = 100;
using Confirmation = NacosConfigClient::Confirmation;
} // namespace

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
    return observations_.try_emplace(key, now_ms_).first->second;
}

std::shared_ptr<Lease> CoordinationNacosBackend::BindLease(const std::string &key) {
    std::lock_guard guard(mutex_);
    return ObserveLocked(key).lease;
}

ErrorCode
CoordinationNacosBackend::ReadLease(const std::string &key, LeaseRecord &lease, Observation &seen, bool live_ready) {
    if (key.empty()) {
        return EC_BADARGS;
    }
    NacosConfigClient::Record row;
    auto ec = client_.Read("lease-" + key, row);
    if (live_ready && row.temporarily_unavailable) {
        return EC_TIMEOUT;
    }
    if (ec == EC_NOENT) {
        // Lease rows survive release. Do not reset a previously observed epoch.
        if (seen.epoch) {
            KVCM_INTERVAL_LOG_WARN(30, "Missing Nacos lease key=[%s] last_epoch=%lu", key.c_str(), seen.epoch);
            return EC_IO_ERROR;
        }
        return EC_NOENT;
    }
    if (ec != EC_OK) {
        return ec;
    }
    if (!lease.FromJsonString(row.content) || lease.epoch < seen.epoch ||
        (lease.epoch == seen.epoch &&
         (lease.sequence < seen.sequence || (lease.sequence == seen.sequence && lease.owner != seen.owner)))) {
        KVCM_INTERVAL_LOG_WARN(
            30, "Invalid Nacos lease key=[%s] epoch=%lu last_epoch=%lu", key.c_str(), lease.epoch, seen.epoch);
        return EC_IO_ERROR;
    }
    // Roster and Ready edits also change the CAS token. They do not renew the
    // lease. A new observer waits a full interval on its own monotonic clock.
    seen.version = row.version;
    if (seen.epoch != lease.epoch || seen.sequence != lease.sequence) {
        if (seen.local_epoch && (lease.epoch != seen.local_epoch || lease.owner != seen.owner)) {
            seen.lease->Revoke();
        }
        const auto observed = now_ms_();
        if (observed < 0) {
            return EC_IO_ERROR;
        }
        seen.sequence = lease.sequence;
        seen.epoch = lease.epoch;
        seen.owner = lease.owner;
        seen.endpoint = lease.endpoint;
        seen.deadline_ms = observed + lease.ttl_ms + lease.ttl_ms / 10;
        seen.voting_epoch = 0;
        if (!lease.ready.topology.empty()) {
            seen.next_poll_ms = std::min(seen.next_poll_ms, seen.deadline_ms);
        }
        seen.waiting_handoff.clear();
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
    seen.next_poll_ms = now + kDiscoveryIntervalMs;
    LeaseRecord lease;
    auto ec = ReadLease(key, lease, seen);
    if (ec != EC_OK) {
        return ec;
    }
    auto deadline = seen.deadline_ms;
    if (seen.local_epoch == lease.epoch) {
        deadline = seen.lease->Deadline();
    }
    const auto after = now_ms_();
    if (after < 0) {
        return EC_IO_ERROR;
    }
    const auto remaining = deadline - after;
    if (!lease.ready.topology.empty()) {
        // The role monitor may grant campaign eligibility one tick after expiry.
        // Do not sleep through a peer's entire candidate collection window.
        if (remaining > 0) {
            seen.next_poll_ms = std::min(seen.next_poll_ms, deadline);
        } else if (after - deadline < kDiscoveryIntervalMs) {
            seen.next_poll_ms = after + kElectionPollMs;
        }
    }
    if (lease.owner.empty() || remaining <= 0) {
        return EC_NOENT;
    }
    owner = lease.owner;
    expiration_ms = TimestampUtil::GetCurrentTimeMs() + remaining;
    return EC_OK;
}

ErrorCode CoordinationNacosBackend::UpdateEpochLease(
    const std::string &key, const std::string &owner, LeaseAction action, int64_t ttl_ms, uint64_t &epoch) {
    return UpdateLease(key, owner, action, ttl_ms, epoch, false);
}

ErrorCode CoordinationNacosBackend::ReleaseRestartedEpochLease(const std::string &key,
                                                              const std::string &owner,
                                                              uint64_t epoch) {
    return UpdateLease(key, owner, LeaseAction::Release, 0, epoch, true);
}

ErrorCode CoordinationNacosBackend::UpdateLease(const std::string &key,
                                               const std::string &owner,
                                               LeaseAction action,
                                               int64_t ttl_ms,
                                               uint64_t &epoch,
                                               bool restart_release) {
    if (key.empty() || owner.empty() || (action != LeaseAction::Release && (ttl_ms <= 0 || ttl_ms > 86400000))) {
        return EC_BADARGS;
    }
    std::lock_guard guard(mutex_);
    auto &seen = ObserveLocked(key);
    const auto start = now_ms_();
    if (start < 0) {
        seen.lease->Revoke();
        return EC_IO_ERROR;
    }
    if (action == LeaseAction::Renew) {
        if (!epoch || epoch != seen.local_epoch || owner != seen.owner) {
            return EC_MISMATCH;
        }
        if (!seen.lease->IsValid()) {
            return EC_NOENT;
        }
        if (start < seen.next_renew_ms) {
            return EC_PARTIAL_OK;
        }
        seen.next_renew_ms = start + 1000; // Bound retries after an I/O failure.
    }
    LeaseRecord lease;
    auto ec = ReadLease(key, lease, seen);
    if (ec != EC_OK && ec != EC_NOENT) {
        return ec;
    }
    if (action == LeaseAction::Acquire) {
        const auto now = now_ms_();
        if (now < 0) {
            return EC_IO_ERROR;
        }
        if (!lease.owner.empty() && now < seen.deadline_ms) {
            return EC_EXIST;
        }
        if (lease.epoch == std::numeric_limits<uint64_t>::max()) {
            return EC_ERROR;
        }
        ++lease.epoch;
        lease.sequence = 0;
        // Two attempts can propose the same owner and epoch but start at different times.
        lease.acquisition_id = StringUtil::GenerateRandomString(32);
        lease.owner = owner;
        lease.endpoint = owner == self_id_ ? self_info_ : "";
        lease.ttl_ms = ttl_ms;
    } else {
        if (lease.owner.empty()) {
            return EC_NOENT;
        }
        // A fresh process cannot have the previous process's local Lease. Keep
        // the same owner/epoch comparison and versioned CAS for both releases.
        const bool local_match = restart_release ? seen.local_epoch == 0 : epoch == seen.local_epoch;
        if (!epoch || lease.owner != owner || lease.epoch != epoch || !local_match) {
            return EC_MISMATCH;
        }
        if (action == LeaseAction::Renew && !seen.lease->IsValid()) {
            return EC_NOENT;
        }
        if (action == LeaseAction::Release) {
            lease.owner.clear();
            lease.endpoint.clear();
            lease.ttl_ms = 0;
        } else {
            lease.ttl_ms = ttl_ms;
        }
        if (lease.sequence == std::numeric_limits<uint64_t>::max()) {
            return EC_ERROR;
        }
        ++lease.sequence;
    }
    const auto confirm = action == LeaseAction::Acquire ? Confirmation::ExactContent : Confirmation::None;
    ec = client_.CompareExchange("lease-" + key, seen.version, lease.ToJsonString(), confirm);
    if (ec != EC_OK) {
        if (ec == EC_MISMATCH && action == LeaseAction::Renew) {
            seen.lease->Revoke();
        }
        return ec == EC_MISMATCH && action == LeaseAction::Acquire ? EC_EXIST : ec;
    }

    // Charge all request latency to the new lease. A late acknowledgement
    // cannot restore an expired term, even if the server committed the write.
    const auto next = start + lease.ttl_ms;
    const auto now = now_ms_();
    if (now < 0) {
        seen.lease->Revoke();
        return EC_IO_ERROR;
    }
    if (action == LeaseAction::Renew) {
        if (!seen.lease->Renew(now, next)) {
            return EC_NOENT;
        }
    } else if (action == LeaseAction::Acquire && now >= next) {
        KVCM_INTERVAL_LOG_WARN(30,
                               "Nacos acquisition expired before acknowledgement key=[%s] node=[%s] "
                               "epoch=%lu elapsed_ms=%ld ttl_ms=%ld",
                               key.c_str(),
                               owner.c_str(),
                               lease.epoch,
                               now - start,
                               ttl_ms);
        return EC_NOENT;
    }
    seen.epoch = epoch = lease.epoch;
    seen.sequence = lease.sequence;
    seen.deadline_ms = now + lease.ttl_ms + lease.ttl_ms / 10;
    seen.voting_epoch = 0;
    seen.waiting_handoff.clear();
    seen.owner = lease.owner;
    seen.endpoint = lease.endpoint;
    seen.local_epoch = lease.owner.empty() ? 0 : epoch;
    seen.next_renew_ms = start + lease.ttl_ms / 5;
    seen.next_poll_ms = 0;
    if (action != LeaseAction::Renew) {
        seen.lease->Grant(epoch, lease.owner.empty() ? 0 : next);
    }
    return EC_OK;
}

int64_t CoordinationNacosBackend::Remaining(const LeaseRecord &row, const Observation &seen) const {
    const auto now = now_ms_();
    if (now < 0) {
        return -1;
    }
    if (row.owner.empty()) {
        return 0;
    }
    const auto deadline = seen.local_epoch == row.epoch ? seen.lease->Deadline() : seen.deadline_ms;
    return std::max<int64_t>(0, deadline - now);
}

ErrorCode
CoordinationNacosBackend::ValidateEpochLease(const std::string &key, const std::string &owner, uint64_t epoch) {
    if (owner.empty() || !epoch) {
        return EC_BADARGS;
    }
    std::lock_guard guard(mutex_);
    auto &seen = ObserveLocked(key);
    LeaseRecord row;
    auto ec = ReadLease(key, row, seen);
    if (ec != EC_OK) {
        return ec;
    }
    const auto remaining = Remaining(row, seen);
    if (remaining <= 0) {
        return remaining < 0 ? EC_IO_ERROR : EC_NOENT;
    }
    return row.owner == owner && row.epoch == epoch ? EC_OK : EC_MISMATCH;
}

ErrorCode CoordinationNacosBackend::Mutate(const std::string &key,
                                           const std::string &owner,
                                           uint64_t epoch,
                                           const std::function<ErrorCode(LeaseRecord &)> &transition) {
    if (key.empty() || owner.empty() || !epoch) {
        return EC_BADARGS;
    }
    std::lock_guard guard(mutex_);
    auto &seen = ObserveLocked(key);
    if (seen.local_epoch != epoch || seen.owner != owner) {
        return EC_MISMATCH;
    }
    LeaseRecord row;
    auto ec = ReadLease(key, row, seen);
    if (ec != EC_OK) {
        return ec;
    }
    if (row.owner != owner || row.epoch != epoch) {
        return EC_MISMATCH;
    }
    if (!seen.lease->IsValid()) {
        return EC_NOENT;
    }
    const auto before = row.ToJsonString();
    ec = transition(row);
    if (ec != EC_OK) {
        return ec;
    }
    const auto content = row.ToJsonString();
    if (!seen.lease->IsValid()) {
        return EC_NOENT;
    }
    // Leave room for larger sequence numbers and the next owner's endpoint.
    // A large handoff barrier must never make subsequent renewals impossible.
    constexpr size_t kLeaseHeadroom = 2048;
    if (content.size() > NacosConfigClient::kMaxContentBytes - kLeaseHeadroom) {
        return EC_BADARGS;
    }
    if (before != content) {
        ec = client_.CompareExchange("lease-" + key, seen.version, content, Confirmation::ExactContent);
    }
    return seen.lease->IsValid() ? ec : EC_NOENT;
}

ErrorCode CoordinationNacosBackend::ClaimEpochBootstrap(const std::string &key,
                                                        const std::string &owner,
                                                        uint64_t epoch,
                                                        const std::string &baseline) {
    if (baseline.empty()) {
        return EC_BADARGS;
    }
    return Mutate(key, owner, epoch, [&](LeaseRecord &row) {
        if (row.bootstrap_epoch == epoch && row.bootstrap_owner == owner && row.baseline == baseline) {
            return EC_OK;
        }
        // The lease CAS fences the first publisher. Once any Ready was published, never reseed this group.
        if (row.ready.epoch || (row.bootstrap_epoch && (row.baseline != baseline || row.bootstrap_epoch >= epoch))) {
            return EC_MISMATCH;
        }
        row.baseline = baseline;
        row.bootstrap_epoch = epoch;
        row.bootstrap_owner = owner;
        return EC_OK;
    });
}

ErrorCode CoordinationNacosBackend::GetEpochBootstrap(const std::string &key,
                                                      const std::string &baseline,
                                                      std::string &owner,
                                                      uint64_t &epoch) {
    owner.clear();
    epoch = 0;
    if (baseline.empty()) {
        return EC_BADARGS;
    }
    std::lock_guard guard(mutex_);
    LeaseRecord row;
    auto ec = ReadLease(key, row, ObserveLocked(key));
    if (ec != EC_OK) {
        return ec;
    }
    if (!row.bootstrap_epoch) {
        return row.ready.epoch ? EC_MISMATCH : EC_NOENT;
    }
    if (row.baseline != baseline) {
        return EC_MISMATCH;
    }
    owner = row.bootstrap_owner;
    epoch = row.bootstrap_epoch;
    return EC_OK;
}

ErrorCode CoordinationNacosBackend::PublishEpochReady(const std::string &key,
                                                      const std::string &owner,
                                                      uint64_t epoch,
                                                      const std::string &payload) {
    if (payload.empty()) {
        return EC_BADARGS;
    }
    return Mutate(key, owner, epoch, [&](LeaseRecord &row) {
        const auto separator = payload.find('\n');
        if (!row.ready.topology.empty() || (row.bootstrap_epoch && (separator == std::string::npos || separator == 0 ||
                                                                    payload.substr(separator + 1) != row.baseline))) {
            return EC_MISMATCH;
        }
        if (row.ready.epoch == epoch) {
            return row.ready.owner == owner && row.ready.payload == payload ? EC_OK : EC_MISMATCH;
        }
        row.ready.owner = owner;
        row.ready.epoch = epoch;
        row.ready.payload = payload;
        row.standby.clear();
        return EC_OK;
    });
}

ErrorCode CoordinationNacosBackend::SelectEpochStandby(const std::string &key,
                                                       const std::string &owner,
                                                       uint64_t epoch,
                                                       const std::string &generation) {
    if (generation.empty() || generation.size() > 128 || generation.find('\n') != std::string::npos) {
        return EC_BADARGS;
    }
    return Mutate(key, owner, epoch, [&](LeaseRecord &row) {
        if (!row.ready.topology.empty() || row.ready.owner != owner || row.ready.epoch != epoch) {
            return EC_MISMATCH;
        }
        row.standby = generation;
        return EC_OK;
    });
}

ErrorCode CoordinationNacosBackend::ReadReady(
    const std::string &key, bool live, bool multi, ReplicaReady &ready, std::string *standby) {
    ready = {};
    if (standby) {
        standby->clear();
    }
    std::lock_guard guard(mutex_);
    auto &seen = ObserveLocked(key);
    LeaseRecord row;
    auto ec = ReadLease(key, row, seen, live);
    if (ec != EC_OK) {
        return ec;
    }
    if (!row.ready.epoch) {
        return EC_NOENT;
    }
    if (multi == row.ready.topology.empty()) {
        return EC_MISMATCH;
    }
    const auto remaining = Remaining(row, seen);
    if (remaining < 0) {
        return EC_IO_ERROR;
    }
    const bool current = remaining && row.ready.epoch == row.epoch && row.ready.owner == row.owner;
    // An orderly handoff initially reserves the election for the target. If
    // nobody holds the lease through the grace period, clear the pin by CAS.
    // A candidate that already won changes this same version and wins the race.
    if (!remaining && row.ready.handoff) {
        const auto &pin = *row.ready.handoff;
        const auto now = now_ms_();
        if (now < 0) {
            return EC_IO_ERROR;
        }
        if (seen.waiting_handoff != pin.id) {
            seen.waiting_handoff = pin.id;
            seen.handoff_deadline_ms = now + pin.timeout_ms;
        } else if (now >= seen.handoff_deadline_ms) {
            row.ready.handoff.reset();
            ++row.ready.handoff_version;
            ec = client_.CompareExchange("lease-" + key, seen.version, row.ToJsonString());
            if (ec != EC_OK) {
                return ec;
            }
        }
    }
    if (live && !current) {
        return EC_NOENT;
    }
    if (standby) {
        *standby = std::move(row.standby);
    }
    ready = std::move(row.ready);
    ready.remaining_ttl_ms = current ? remaining : 0;
    return EC_OK;
}

ErrorCode CoordinationNacosBackend::GetEpochReady(const std::string &key,
                                                  std::string &owner,
                                                  uint64_t &epoch,
                                                  std::string &payload,
                                                  int64_t *remaining_ttl_ms,
                                                  std::string *standby) {
    ReplicaReady ready;
    const auto ec = ReadReady(key, true, false, ready, standby);
    owner = std::move(ready.owner);
    epoch = ready.epoch;
    payload = std::move(ready.payload);
    if (remaining_ttl_ms) {
        *remaining_ttl_ms = ready.remaining_ttl_ms;
    }
    return ec;
}

ErrorCode CoordinationNacosBackend::GetLastEpochReady(
    const std::string &key, std::string &owner, uint64_t &epoch, std::string &payload, std::string *standby) {
    ReplicaReady ready;
    const auto ec = ReadReady(key, false, false, ready, standby);
    owner = std::move(ready.owner);
    epoch = ready.epoch;
    payload = std::move(ready.payload);
    return ec;
}

ErrorCode CoordinationNacosBackend::GetReplicaReady(const std::string &key, bool live, ReplicaReady &ready) {
    return ReadReady(key, live, true, ready, nullptr);
}

ErrorCode CoordinationNacosBackend::PublishReplicaReady(const std::string &key,
                                                        const std::string &owner,
                                                        uint64_t epoch,
                                                        const std::string &payload,
                                                        const std::string &baseline,
                                                        const std::string &topology,
                                                        const ReplicaActivation &activation) {
    return Mutate(key, owner, epoch, [&](LeaseRecord &row) {
        if (row.baseline != baseline || !row.bootstrap_epoch ||
            (!activation.previous_epoch && (row.bootstrap_epoch != epoch || row.bootstrap_owner != owner))) {
            return EC_MISMATCH;
        }
        return NacosReplicaState::PublishReplicaReady(row.ready, owner, epoch, payload, baseline, topology, activation);
    });
}

ErrorCode CoordinationNacosBackend::UpdateReplicaMember(const std::string &key,
                                                        const std::string &owner,
                                                        uint64_t epoch,
                                                        const std::string &topology,
                                                        uint32_t slot,
                                                        const std::string &expected_revision,
                                                        const ReplicaMember &member) {
    return Mutate(key, owner, epoch, [&](LeaseRecord &row) {
        return NacosReplicaState::UpdateReplicaMember(
            row.ready, owner, epoch, topology, slot, expected_revision, member);
    });
}

ErrorCode CoordinationNacosBackend::PinReplicaHandoff(const std::string &key,
                                                      const std::string &owner,
                                                      uint64_t epoch,
                                                      const std::string &topology,
                                                      uint32_t expected_version,
                                                      const ReplicaHandoff &handoff,
                                                      const ReplicaMember &member) {
    return Mutate(key, owner, epoch, [&](LeaseRecord &row) {
        return NacosReplicaState::PinReplicaHandoff(
            row.ready, owner, epoch, topology, expected_version, handoff, member);
    });
}

ErrorCode CoordinationNacosBackend::CancelReplicaHandoff(const std::string &key,
                                                         const std::string &owner,
                                                         uint64_t epoch,
                                                         const std::string &topology,
                                                         const std::string &id) {
    return Mutate(key, owner, epoch, [&](LeaseRecord &row) {
        return NacosReplicaState::CancelReplicaHandoff(row.ready, owner, epoch, topology, id);
    });
}

namespace {
// Only a vacant lease triggers voting. One bounded record per slot avoids
// contenders overwriting each other's scores or conflicting with the lease CAS.
struct CandidateScore final : Jsonizable {
    uint64_t term = 0;
    uint64_t sequence = 0;
    std::string revision;
    uint64_t applied = 0;

    bool FromRapidValue(const rapidjson::Value &v) override {
        return v.IsObject() && Get(v, "term", term) && term && v.HasMember("sequence") &&
               Get(v, "sequence", sequence) && Get(v, "revision", revision) && !revision.empty() &&
               v.HasMember("applied") && Get(v, "applied", applied);
    }
    void ToRapidWriter(rapidjson::Writer<rapidjson::StringBuffer> &w) const noexcept override {
        Put(w, "term", term);
        Put(w, "sequence", sequence);
        Put(w, "revision", revision);
        Put(w, "applied", applied);
    }
};
} // namespace

ErrorCode CoordinationNacosBackend::PreferReplicaCandidate(const std::string &key,
                                                           uint64_t previous_epoch,
                                                           uint32_t slot,
                                                           const ReplicaMember &member,
                                                           uint64_t applied,
                                                           uint32_t wait_ms,
                                                           bool &preferred) {
    preferred = false;
    if (!previous_epoch || slot >= kReplicaSlotCount || member.owner.empty()) {
        return EC_BADARGS;
    }
    std::lock_guard guard(mutex_);
    auto &seen = ObserveLocked(key);
    LeaseRecord row;
    const auto ec = ReadLease(key, row, seen);
    if (ec != EC_OK) {
        return ec;
    }
    const auto &ready = row.ready;
    if (ready.epoch != previous_epoch || !NacosReplicaState::Eligible(ready, slot, member)) {
        return EC_MISMATCH;
    }
    const auto remaining = Remaining(row, seen);
    if (remaining != 0) {
        return remaining < 0 ? EC_IO_ERROR : EC_OK;
    }
    if (ready.handoff) {
        preferred = ready.handoff->slot == slot;
        return EC_OK;
    }
    const auto now = now_ms_();
    if (now < 0) {
        return EC_IO_ERROR;
    }
    if (seen.voting_epoch != row.epoch) {
        seen.voting_epoch = row.epoch;
        seen.voting_start_ms = now;
    }
    // A missing candidate or a lost reply cannot indefinitely prevent takeover.
    const auto elapsed = now - seen.voting_start_ms;
    if (elapsed >= 3LL * wait_ms) {
        preferred = true;
        return EC_OK;
    }
    const auto score_key = [&](uint32_t i) { return "candidate-" + std::to_string(i) + "-" + key; };
    const auto rank = [&](uint32_t i, uint64_t position) {
        const auto &current = ready.members[i];
        const bool inherited = current.owner.empty();
        const auto origin = inherited ? ready.fallback->origins[i].epoch : ready.epoch;
        return std::make_tuple(inherited ? 0 : (current.degraded ? 1 : 2), origin, position);
    };
    CandidateScore local;
    local.term = row.epoch;
    local.sequence = row.sequence;
    local.revision = member.revision;
    local.applied = applied;
    const auto content = local.ToJsonString();
    NacosConfigClient::Record record;
    const auto read = client_.Read(score_key(slot), record);
    if (read != EC_OK && read != EC_NOENT) {
        return read;
    }
    if (record.content != content) {
        const auto published = client_.CompareExchange(score_key(slot), record.version, content);
        if (published != EC_OK) {
            return published;
        }
    }
    // The ordinary discovery poll is once per second, longer than the vote window.
    seen.next_poll_ms = now + wait_ms;
    bool waiting = false;
    for (uint32_t i = 0; i < kReplicaSlotCount; ++i) {
        if (i == slot) {
            continue;
        }
        const auto *peer = &ready.members[i];
        if (peer->owner.empty() && ready.fallback) {
            peer = &ready.fallback->members[i];
        }
        if (peer->owner.empty()) {
            continue;
        }
        CandidateScore score;
        if (client_.Read(score_key(i), record) != EC_OK || !score.FromJsonString(record.content) ||
            score.term != row.epoch || score.sequence != row.sequence || score.revision != peer->revision) {
            waiting = true;
            continue;
        }
        if (rank(i, score.applied) > rank(slot, applied)) {
            return EC_OK;
        }
    }
    // Allow a late observer to publish its score before treating it as unavailable.
    preferred = !waiting || elapsed >= 2LL * wait_ms;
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
