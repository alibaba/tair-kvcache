#include "src/master/config/coordination_backend_factory.h"

#include "src/master/common/logger.h"
#include "src/master/common/standard_uri.h"
#include "src/master/common/string_util.h"
#include "src/master/config/coordination_file_backend.h"
#include "src/master/config/coordination_memory_backend.h"
#include "src/master/config/coordination_nacos_backend.h"
#include "src/master/config/coordination_redis_backend.h"

namespace kv_cache_manager {
static const std::string COORDINATION_REDIS_BACKEND_TYPE_STR = "redis";
static const std::string COORDINATION_FILE_BACKEND_TYPE_STR = "file";
static const std::string COORDINATION_MEMORY_BACKEND_TYPE_STR = "memory";

std::unique_ptr<CoordinationBackend>
CoordinationBackendFactory::CreateAndInitCoordinationBackend(const std::string &coordination_backend_uri,
                                                             std::string *node_id) {
    auto standard_uri = StandardUri::FromUri(coordination_backend_uri);
    std::unique_ptr<CoordinationBackend> backend;
    if (standard_uri.GetProtocol() == COORDINATION_REDIS_BACKEND_TYPE_STR) {
        backend = std::make_unique<CoordinationRedisBackend>();
    } else if (standard_uri.GetProtocol() == "nacos") {
        backend = std::make_unique<CoordinationNacosBackend>();
        // A configured name can be reused across processes, a lease owner cannot.
        if (node_id) {
            *node_id += "_" + StringUtil::GenerateRandomString(16);
        }
    } else if (standard_uri.GetProtocol() == COORDINATION_FILE_BACKEND_TYPE_STR) {
        backend = std::make_unique<CoordinationFileBackend>();
    } else if (standard_uri.GetProtocol() == COORDINATION_MEMORY_BACKEND_TYPE_STR) {
        backend = std::make_unique<CoordinationMemoryBackend>();
    } else if (coordination_backend_uri.empty()) {
        KVCM_LOG_WARN("coordination backend uri not configured, use coordination memory backend");
        backend = std::make_unique<CoordinationMemoryBackend>();
        standard_uri = StandardUri::FromUri("memory://");
    } else {
        KVCM_LOG_ERROR("create coordination backend failed, unknown backend type[%s]",
                       standard_uri.GetProtocol().c_str());
        return nullptr;
    }
    const auto ec = backend->Init(standard_uri);
    if (ec != EC_OK) {
        KVCM_LOG_ERROR("coordination backend init failed type=%s endpoint=%s:%ld cluster=[%s] "
                       "namespace=[%s] group=[%s] node=[%s] ec=%d",
                       standard_uri.GetProtocol().c_str(),
                       standard_uri.GetHostName().c_str(),
                       standard_uri.GetPort(),
                       standard_uri.GetParam("cluster_name").c_str(),
                       standard_uri.GetParam("namespace_id").c_str(),
                       standard_uri.GetParam("group").c_str(),
                       node_id ? node_id->c_str() : "",
                       ec);
        return nullptr;
    }
    KVCM_LOG_INFO("coordination backend create and init success, type[%s]", standard_uri.GetProtocol().c_str());
    return backend;
}
} // namespace kv_cache_manager
