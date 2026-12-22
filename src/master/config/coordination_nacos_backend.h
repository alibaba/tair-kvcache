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

class CoordinationNacosBackend final : public CoordinationBackend {
public:
    explicit CoordinationNacosBackend(std::function<int64_t()> clock = LeaseTimeMs) : now_ms_(std::move(clock)) {}
    ErrorCode Init(const StandardUri &uri) noexcept override { return InitMasterNacosClient(client_, uri); }
    std::shared_ptr<Lease> BindLease(const std::string &key) override;
    ErrorCode UpdateEpochLease(
        const std::string &key, const std::string &owner, LeaseAction action, int64_t ttl_ms, uint64_t &epoch) override;
    ErrorCode TryLock(const std::string &key, const std::string &owner, int64_t ttl_ms) override;
    ErrorCode RenewLock(const std::string &key, const std::string &owner, int64_t ttl_ms) override;
    ErrorCode Unlock(const std::string &key, const std::string &owner) override;
    ErrorCode GetLockHolder(const std::string &key, std::string &owner, int64_t &expiration_ms) override;
    ErrorCode SetValue(const std::string &key, const std::string &value) override;
    ErrorCode CreateValue(const std::string &key, const std::string &value) override;
    ErrorCode GetValue(const std::string &key, std::string &value) override;

private:
    static int64_t LeaseTimeMs();
    struct Observation {
        explicit Observation(const std::function<int64_t()> &clock) : lease(std::make_shared<Lease>(clock)) {}
        std::shared_ptr<Lease> lease;
        std::string version;
        int64_t deadline_ms = 0;
        int64_t next_poll_ms = 0;
        int64_t next_renew_ms = 0;
        uint64_t epoch = 0;
        uint64_t local_epoch = 0;
        std::string owner;
        std::string endpoint;
    };
    struct LeaseRecord;
    Observation &ObserveLocked(const std::string &key);
    ErrorCode ReadLease(const std::string &key, LeaseRecord &lease, Observation &seen);
    const std::function<int64_t()> now_ms_;
    NacosConfigClient client_;
    std::mutex mutex_;
    std::string self_id_;
    std::string self_info_;
    std::map<std::string, Observation> observations_;
};

} // namespace kv_cache_manager
