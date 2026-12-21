#include "src/master/config/registry_storage_backend.h"

#include <utility>

#include "src/master/common/logger.h"

namespace kv_cache_manager {

ErrorCode RegistryStorageBackend::Startup::Decode(const Fields &fields) {
    if (fields.size() == 1) {
        const auto &[key, value] = *fields.begin();
        if (key == "complete" && value == "1") {
            *this = {Complete, {}};
            return EC_OK;
        }
        if (key == "pending" && !value.empty()) {
            *this = {Pending, value};
            return EC_OK;
        }
    }
    KVCM_LOG_ERROR("Invalid registry startup marker, fields=%zu", fields.size());
    return EC_CONFIG_ERROR;
}

ErrorCode RegistryStorageBackend::SaveStartup(const Startup &startup) {
    // Empty identifiers are reserved and never valid instance keys.
    if (startup.state == Startup::Complete) {
        return Save("", {{"complete", "1"}});
    }
    if (startup.state != Startup::Pending || startup.seed.empty()) {
        return EC_BADARGS;
    }
    return Save("", {{"pending", startup.seed}});
}

ErrorCode RegistryStorageBackend::LoadAll(LeaseTerm, Snapshot &out) {
    out = {};
    Fields marker;
    const auto loaded = Load("", marker);
    if (loaded == EC_OK) {
        if (out.startup.Decode(marker) != EC_OK) {
            return EC_CONFIG_ERROR;
        }
    } else if (loaded != EC_NOENT) {
        KVCM_LOG_ERROR("Cannot load registry startup marker, ec=%d", loaded);
        return loaded;
    }
    Fields index;
    for (const auto &[key, fields] : {std::pair{"storage", &out.storages},
                                      {"account", &out.accounts},
                                      {"instance_group", &out.groups},
                                      {"instance", &index}}) {
        const auto ec = Load(key, *fields);
        if (ec != EC_OK && ec != EC_NOENT) {
            KVCM_LOG_ERROR("Cannot load registry [%s], ec=%d", key, ec);
            return ec;
        }
    }
    for (const auto &[id, value] : index) {
        if (id.empty() || id == "storage" || id == "instance_group" || id == "account" || id == "instance") {
            KVCM_LOG_ERROR("Invalid registry index id=[%s]", id.c_str());
            return EC_CONFIG_ERROR;
        }
        if (value == id + ":retired") {
            out.retired.push_back(id);
            continue;
        }
        Fields detail;
        const auto ec = value == id ? Load(id, detail) : EC_CONFIG_ERROR;
        if (ec != EC_OK || detail.size() != 1 || !detail.count(id)) {
            KVCM_LOG_ERROR("Invalid registry detail id=[%s] fields=%zu ec=%d", id.c_str(), detail.size(), ec);
            return EC_CONFIG_ERROR;
        }
        out.instances.merge(detail);
    }
    return EC_OK;
}

} // namespace kv_cache_manager
