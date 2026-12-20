#pragma once

#include <functional>
#include <map>
#include <mutex>
#include <utility>

#include "src/master/common/timestamp_util.h"
#include "src/master/config/coordination_backend.h"
#include "src/master/config/nacos_config_client.h"

namespace kv_cache_manager {

class CoordinationNacosBackend final : public CoordinationBackend {
public:
    explicit CoordinationNacosBackend(std::function<int64_t()> clock = TimestampUtil::GetSteadyTimeMs)
        : now_ms_(std::move(clock)) {}
    ErrorCode Init(const StandardUri &uri) noexcept override { return client_.Init(uri); }
    bool IsLeaseValid(const std::string &key) const override;
    ErrorCode SetNodeInfo(const std::string &id, const std::string &info) override;
    ErrorCode GetNodeInfo(const std::string &id, std::string &info) override;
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
    struct Observation {
        std::string version;
        int64_t deadline_ms = 0;
        int64_t next_poll_ms = 0;
        int64_t next_renew_ms = 0;
        uint64_t epoch = 0;
        uint64_t local_epoch = 0;
        std::string owner;
        std::string endpoint;
    };
    struct Lease;
    ErrorCode ReadLease(const std::string &key, Lease &lease, Observation &seen);
    // This mutex never spans I/O. Readers can reject an expired lease even
    // while the renewal thread is blocked waiting for a CAS response.
    const std::function<int64_t()> now_ms_;
    mutable std::mutex deadline_mutex_;
    std::map<std::string, int64_t> deadlines_;
    NacosConfigClient client_;
    std::mutex mutex_;
    std::string self_id_;
    std::string self_info_;
    std::map<std::string, Observation> observations_;
};

} // namespace kv_cache_manager
