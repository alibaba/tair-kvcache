#pragma once

#include <map>
#include <string>

#include "src/master/common/error_code.h"
#include "src/master/common/standard_uri.h"
#include "src/master/config/lease.h"

namespace kv_cache_manager {

class RegistryStorageBackend {
public:
    virtual ~RegistryStorageBackend() {}

    // Write-through preserves the original register-after-save ordering.
    // Conditional updates must keep the old resource until CAS succeeds.
    enum class WriteMode { WriteThrough, Conditional };
    explicit RegistryStorageBackend(WriteMode mode = WriteMode::WriteThrough) : write_mode(mode) {}
    const WriteMode write_mode;

    struct Startup {
        enum State { Local, Empty, Pending, Complete } state = Local;
        std::string seed;
    };
    // Local registries recover incrementally. A durable bootstrap belongs to
    // the exclusive writer that claimed the registry before loading any rows.
    virtual ErrorCode BeginRecovery(LeaseTerm, Startup &startup) {
        startup = {};
        return EC_OK;
    }
    virtual ErrorCode SaveStartup(const Startup &) { return EC_UNIMPLEMENTED; }

    virtual ErrorCode Init(const StandardUri &standard_uri) noexcept = 0;
    virtual ErrorCode Load(const std::string &key, std::map<std::string, std::string> &out_value) noexcept = 0;
    virtual ErrorCode Save(const std::string &key, const std::map<std::string, std::string> &value) noexcept = 0;
    virtual ErrorCode Delete(const std::string &key) noexcept = 0;
    virtual ErrorCode
    UpsertField(const std::string &key, const std::string &field, const std::string &value) noexcept = 0;
    virtual ErrorCode DeleteField(const std::string &key, const std::string &field) noexcept = 0;

    // Backends that co-locate the detail and index can publish both in one write.
    virtual ErrorCode
    RegisterInstance(const std::string &index, const std::string &id, const std::string &detail) noexcept {
        const auto ec = UpsertField(id, id, detail);
        return ec == EC_OK ? UpsertField(index, id, id) : ec;
    }
};

} // namespace kv_cache_manager
