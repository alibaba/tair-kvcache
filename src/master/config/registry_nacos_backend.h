#pragma once

#include <functional>
#include <mutex>
#include <set>

#include "src/master/config/nacos_config.h"
#include "src/master/config/registry_storage_backend.h"

namespace kv_cache_manager {

class InstanceInfo;

class RegistryNacosBackend final : public RegistryStorageBackend {
public:
    ErrorCode Init(const StandardUri &uri) noexcept override { return InitMasterNacosClient(client_, uri); }
    ErrorCode LoadAll(LeaseTerm lease, Snapshot &out) override;
    // Hot promotion must never create a missing registry.
    ErrorCode ClaimExisting(LeaseTerm lease, Snapshot &out);
    // Size the writes of a fresh registry without claiming its buckets.
    static ErrorCode CheckSeed(const std::string &seed, const InstanceInfo *instance = nullptr);
    ErrorCode ClearRetired(const std::string &id);
    // Standby observation does not claim the writer or repair missing buckets.
    ErrorCode ReadSnapshot(Snapshot &out);
    // After a first-boot interruption only empty, partially created buckets may lack a layout.
    ErrorCode ReadBootstrapSnapshot(Snapshot &out);
    ErrorCode Load(const std::string &key, Fields &out) noexcept override;
    ErrorCode Save(const std::string &key, const Fields &value) noexcept override;
    ErrorCode Delete(const std::string &key) noexcept override;
    ErrorCode UpsertField(const std::string &key, const std::string &field, const std::string &value) noexcept override;
    ErrorCode DeleteField(const std::string &key, const std::string &field) noexcept override;
    ErrorCode
    RegisterInstance(const std::string &index, const std::string &id, const std::string &detail) noexcept override;

private:
    struct Bucket;
    enum class Access {
        Observe,
        ObserveBootstrap,
        Recover,
        TakeOver
    };
    ErrorCode LoadSnapshot(Access access, LeaseTerm lease, Snapshot &out);
    using Table = std::map<std::string, Fields>;
    // Only acknowledged metadata is a valid precondition for the next write.
    Table confirmed_;
    // Base version of a POST which might still arrive, by bucket.
    std::map<size_t, std::string> pending_versions_;
    // A lost reply can leave the in-memory reference graph one commit behind.
    struct Registration {
        std::string group;
        bool meta;
    };
    std::map<std::string, Registration> uncertain_instances_;
    std::set<std::string> uncertain_groups_;
    ErrorCode CheckRegistrations(const std::string &group, const InstanceInfo *incoming);
    ErrorCode Read(size_t slot, Bucket &bucket, std::string &version);
    ErrorCode Update(size_t slot,
                     const std::function<ErrorCode(Table &)> &change,
                     Table *claim = nullptr,
                     bool *unconfirmed = nullptr);
    NacosConfigClient client_;
    std::mutex mutex_;
    std::string writer_;
    LeaseTerm lease_;
};

} // namespace kv_cache_manager
