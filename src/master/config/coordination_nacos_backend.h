#pragma once

#include <atomic>
#include <functional>
#include <map>
#include <mutex>
#include <utility>

#include "src/master/common/timestamp_util.h"
#include "src/master/config/coordination_backend.h"
#include "src/master/config/nacos_config.h"

namespace kv_cache_manager {

struct NacosLeaseRecord;

class CoordinationNacosBackend final : public CoordinationBackend {
public:
    explicit CoordinationNacosBackend(std::function<int64_t()> clock = LeaseTimeMs) : now_ms_(std::move(clock)) {}
    ErrorCode Init(const StandardUri &uri) noexcept override { return InitMasterNacosClient(client_, uri); }
    std::shared_ptr<Lease> BindLease(const std::string &key) override;
    ErrorCode UpdateEpochLease(
        const std::string &key, const std::string &owner, LeaseAction action, int64_t ttl_ms, uint64_t &epoch) override;
    ErrorCode ReleaseRestartedEpochLease(const std::string &key, const std::string &owner, uint64_t epoch) override;
    bool SupportsDegradedTakeover() const override { return true; }
    ErrorCode ValidateEpochLease(const std::string &key, const std::string &owner, uint64_t epoch) override;
    ErrorCode PublishEpochReady(const std::string &key,
                                const std::string &owner,
                                uint64_t epoch,
                                const std::string &payload) override;
    ErrorCode GetEpochReady(const std::string &key,
                            std::string &owner,
                            uint64_t &epoch,
                            std::string &payload,
                            int64_t *remaining_ttl_ms = nullptr,
                            std::string *standby_generation = nullptr) override;
    ErrorCode GetLastEpochReady(const std::string &key,
                                std::string &owner,
                                uint64_t &epoch,
                                std::string &payload,
                                std::string *standby_generation = nullptr) override;
    ErrorCode SelectEpochStandby(const std::string &key,
                                 const std::string &owner,
                                 uint64_t epoch,
                                 const std::string &generation) override;
    ErrorCode PublishReplicaReady(const std::string &key,
                                  const std::string &owner,
                                  uint64_t epoch,
                                  const std::string &payload,
                                  const std::string &baseline,
                                  const std::string &topology,
                                  const ReplicaActivation &activation) override;
    ErrorCode GetReplicaReady(const std::string &key, bool live_only, ReplicaReady &ready) override;
    ErrorCode PreferReplicaCandidate(const std::string &key,
                                     uint64_t previous_epoch,
                                     uint32_t slot,
                                     const ReplicaMember &member,
                                     uint64_t applied,
                                     uint32_t wait_ms,
                                     bool &preferred) override;
    ErrorCode UpdateReplicaMember(const std::string &key,
                                  const std::string &owner,
                                  uint64_t epoch,
                                  const std::string &topology,
                                  uint32_t slot,
                                  const std::string &expected_revision,
                                  const ReplicaMember &member) override;
    ErrorCode PinReplicaHandoff(const std::string &key,
                                const std::string &owner,
                                uint64_t epoch,
                                const std::string &topology,
                                uint32_t expected_handoff_version,
                                const ReplicaHandoff &handoff,
                                const ReplicaMember &expected_member) override;
    ErrorCode CancelReplicaHandoff(const std::string &key,
                                   const std::string &owner,
                                   uint64_t epoch,
                                   const std::string &topology,
                                   const std::string &handoff_id) override;
    ErrorCode ClaimEpochBootstrap(const std::string &key,
                                  const std::string &owner,
                                  uint64_t epoch,
                                  const std::string &baseline) override;
    ErrorCode GetEpochBootstrap(const std::string &key,
                                const std::string &baseline,
                                std::string &owner,
                                uint64_t &epoch) override;
    ErrorCode TryLock(const std::string &key, const std::string &owner, int64_t ttl_ms) override;
    ErrorCode RenewLock(const std::string &key, const std::string &owner, int64_t ttl_ms) override;
    ErrorCode Unlock(const std::string &key, const std::string &owner) override;
    ErrorCode GetLockHolder(const std::string &key, std::string &owner, int64_t &expiration_ms) override;
    ErrorCode SetValue(const std::string &key, const std::string &value) override;
    ErrorCode CreateValue(const std::string &key, const std::string &value) override;
    ErrorCode GetValue(const std::string &key, std::string &value) override;

private:
    ErrorCode UpdateLease(const std::string &key,
                          const std::string &owner,
                          LeaseAction action,
                          int64_t ttl_ms,
                          uint64_t &epoch,
                          bool restart_release);
    static int64_t LeaseTimeMs();
    struct Observation {
        explicit Observation(const std::function<int64_t()> &clock) : lease(std::make_shared<Lease>(clock)) {}
        std::shared_ptr<Lease> lease;
        std::string version;
        int64_t deadline_ms = 0;
        int64_t next_poll_ms = 0;
        int64_t next_renew_ms = 0;
        uint64_t epoch = 0;
        uint64_t sequence = 0;
        uint64_t local_epoch = 0;
        std::string waiting_handoff;
        int64_t handoff_deadline_ms = 0;
        uint64_t voting_epoch = 0;
        int64_t voting_start_ms = 0;
        std::string owner;
        std::string endpoint;
    };
    using LeaseRecord = NacosLeaseRecord;
    Observation &ObserveLocked(const std::string &key);
    ErrorCode ReadLease(const std::string &key, LeaseRecord &lease, Observation &seen, bool live_ready = false);
    ErrorCode Mutate(const std::string &key,
                     const std::string &owner,
                     uint64_t epoch,
                     const std::function<ErrorCode(LeaseRecord &)> &transition);
    ErrorCode ReadReady(const std::string &key, bool live, bool multi, ReplicaReady &ready, std::string *standby);
    int64_t Remaining(const LeaseRecord &lease, const Observation &seen) const;
    const std::function<int64_t()> now_ms_;
    NacosConfigClient client_;
    std::mutex mutex_;
    std::string self_id_;
    std::string self_info_;
    std::map<std::string, Observation> observations_;
};

} // namespace kv_cache_manager
