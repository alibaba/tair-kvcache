#pragma once

#include <functional>
#include <mutex>

#include "src/master/config/nacos_config_client.h"
#include "src/master/config/registry_storage_backend.h"

namespace kv_cache_manager {

class RegistryNacosBackend final : public RegistryStorageBackend {
public:
    using Fields = std::map<std::string, std::string>;
    ErrorCode Init(const StandardUri &uri) noexcept override { return client_.Init(uri); }
    ErrorCode BeginRecovery(const std::function<bool()> &active) override;
    bool RequiresFullRecovery() const override { return true; }
    ErrorCode Load(const std::string &key, Fields &out) noexcept override;
    ErrorCode LoadInstanceIndex(const std::string &key, Fields &index, Fields &details) noexcept override;
    ErrorCode Save(const std::string &key, const Fields &value) noexcept override;
    ErrorCode Delete(const std::string &key) noexcept override;
    ErrorCode UpsertField(const std::string &key, const std::string &field, const std::string &value) noexcept override;
    ErrorCode DeleteField(const std::string &key, const std::string &field) noexcept override;
    ErrorCode
    RegisterInstance(const std::string &index, const std::string &id, const std::string &detail) noexcept override;

private:
    struct Bucket;
    using Table = std::map<std::string, Fields>;
    ErrorCode LoadFields(const std::string &key, Fields &out, Fields *details);
    ErrorCode Read(size_t slot, Bucket &bucket, std::string &version);
    ErrorCode Update(size_t slot, const std::function<ErrorCode(Table &)> &change, bool claim = false);
    NacosConfigClient client_;
    std::mutex mutex_;
    std::string writer_;
    std::function<bool()> active_;
};

} // namespace kv_cache_manager
