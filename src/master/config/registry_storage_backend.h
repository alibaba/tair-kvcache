#pragma once

#include <functional>
#include <map>
#include <string>

#include "src/master/common/error_code.h"
#include "src/master/common/standard_uri.h"

namespace kv_cache_manager {

class RegistryStorageBackend {
public:
    virtual ~RegistryStorageBackend() {}

    virtual ErrorCode Init(const StandardUri &standard_uri) noexcept = 0;
    // A backend may fence earlier writers before a promotion can recover.
    virtual ErrorCode BeginRecovery(const std::function<bool()> &active) { return EC_OK; }
    virtual bool RequiresFullRecovery() const { return false; }
    virtual ErrorCode Load(const std::string &key, std::map<std::string, std::string> &out_value) noexcept = 0;
    virtual ErrorCode Save(const std::string &key, const std::map<std::string, std::string> &value) noexcept = 0;
    virtual ErrorCode Delete(const std::string &key) noexcept = 0;
    virtual ErrorCode
    UpsertField(const std::string &key, const std::string &field, const std::string &value) noexcept = 0;
    virtual ErrorCode DeleteField(const std::string &key, const std::string &field) noexcept = 0;

    // Backends may return details from the same snapshot as the index.
    virtual ErrorCode LoadInstanceIndex(const std::string &key,
                                        std::map<std::string, std::string> &index,
                                        std::map<std::string, std::string> &details) noexcept {
        details.clear();
        return Load(key, index);
    }

    // Backends that co-locate the detail and index can publish both in one write.
    virtual ErrorCode
    RegisterInstance(const std::string &index, const std::string &id, const std::string &detail) noexcept {
        const auto ec = UpsertField(id, id, detail);
        return ec == EC_OK ? UpsertField(index, id, id) : ec;
    }
};

} // namespace kv_cache_manager
