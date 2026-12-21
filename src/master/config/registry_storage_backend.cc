#include "src/master/config/registry_storage_backend.h"

#include <utility>

#include "src/master/common/logger.h"

namespace kv_cache_manager {

ErrorCode RegistryStorageBackend::LoadAll(LeaseTerm, Snapshot &out) {
    out = {};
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
            return EC_CONFIG_ERROR;
        }
        if (value == id + ":retired") {
            out.retired.push_back(id);
            continue;
        }
        Fields detail;
        if (value != id || Load(id, detail) != EC_OK || detail.size() != 1 || !detail.count(id)) {
            KVCM_LOG_ERROR("Invalid registry detail [%s]", id.c_str());
            return EC_CONFIG_ERROR;
        }
        out.instances.merge(detail);
    }
    return EC_OK;
}

} // namespace kv_cache_manager
