#pragma once

#include <mutex>
#include <string>

#include "src/master/common/redis_client_ext.h"
#include "src/master/config/registry_storage_backend.h"

namespace kv_cache_manager {

class RegistryRedisBackend : public RegistryStorageBackend {
public:
    RegistryRedisBackend() = default;
    ~RegistryRedisBackend() override;

private:
    ErrorCode Init(const StandardUri &standard_uri) noexcept override;
    ErrorCode Load(const std::string &key, std::map<std::string, std::string> &out_value) noexcept override;
    ErrorCode Save(const std::string &key, const std::map<std::string, std::string> &value) noexcept override;
    ErrorCode Delete(const std::string &key) noexcept override;
    ErrorCode UpsertField(const std::string &key, const std::string &field, const std::string &value) noexcept override;
    ErrorCode DeleteField(const std::string &key, const std::string &field) noexcept override;

private:
    std::mutex client_mutex_;
    std::unique_ptr<RedisClientExt> client_;
    std::string startup_key_;
    std::string pending_;
    std::string config_key_prefix_;
};

} // namespace kv_cache_manager
