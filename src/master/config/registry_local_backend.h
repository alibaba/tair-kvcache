#pragma once

#include "src/master/common/concurrent_hash_map.h"
#include "src/master/common/error_code.h"
#include "src/master/config/registry_storage_backend.h"

namespace kv_cache_manager {

class RegistryLocalBackend : public RegistryStorageBackend {
public:
    RegistryLocalBackend() = default;
    ~RegistryLocalBackend() override;

public:
    ErrorCode Init(const StandardUri &standard_uri) noexcept override;
    ErrorCode Load(const std::string &key, std::map<std::string, std::string> &out_value) noexcept override;
    ErrorCode Save(const std::string &key, const std::map<std::string, std::string> &value) noexcept override;
    ErrorCode Delete(const std::string &key) noexcept override;
    ErrorCode UpsertField(const std::string &key, const std::string &field, const std::string &value) noexcept override;
    ErrorCode DeleteField(const std::string &key, const std::string &field) noexcept override;

private:
    ErrorCode Commit(const std::string &key, const Fields *value);
    ErrorCode Recover();

private:
    std::mutex mutex_;
    std::string path_;
    ConcurrentHashMap<std::string, std::map<std::string, std::string>> table_;
    bool enable_persistence_ = false;
};

} // namespace kv_cache_manager
