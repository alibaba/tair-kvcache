#pragma once

#include <functional>
#include <mutex>
#include <set>

#include "src/master/config/nacos_config_client.h"
#include "src/master/config/registry_storage_backend.h"

namespace kv_cache_manager {

class RegistryNacosBackend final : public RegistryStorageBackend {
public:
    ErrorCode Init(const StandardUri &uri) noexcept override { return client_.Init(uri); }
    ErrorCode LoadAll(LeaseTerm lease, Snapshot &out) override;
    ErrorCode SaveStartup(const Startup &startup) override;
    ErrorCode Load(const std::string &key, Fields &out) noexcept override;
    ErrorCode Save(const std::string &key, const Fields &value) noexcept override;
    ErrorCode Delete(const std::string &key) noexcept override;
    ErrorCode UpsertField(const std::string &key, const std::string &field, const std::string &value) noexcept override;
    ErrorCode DeleteField(const std::string &key, const std::string &field) noexcept override;
    ErrorCode
    RegisterInstance(const std::string &index, const std::string &id, const std::string &detail) noexcept override;

private:
    struct Bucket;
    using Table = std::map<std::string, Fields>;
    // Only acknowledged metadata is a valid precondition for the next write.
    Table confirmed_;
    // A lost reply can leave the in-memory reference graph one commit behind.
    std::set<std::string> uncertain_instances_, uncertain_groups_, uncertain_storages_;
    ErrorCode Read(size_t slot, Bucket &bucket, std::string &version);
    ErrorCode Update(size_t slot, const std::function<ErrorCode(Table &)> &change, Table *claim = nullptr);
    NacosConfigClient client_;
    std::mutex mutex_;
    std::string writer_;
    LeaseTerm lease_;
};

} // namespace kv_cache_manager
