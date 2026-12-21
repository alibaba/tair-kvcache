#include "src/master/config/registry_storage_backend_factory.h"

#include "src/master/common/logger.h"
#include "src/master/common/standard_uri.h"
#include "src/master/config/registry_local_backend.h"
#include "src/master/config/registry_nacos_backend.h"
#include "src/master/config/registry_redis_backend.h"

namespace kv_cache_manager {
static const std::string REGISTRY_REDIS_BACKEND_TYPE_STR = "redis";
static const std::string REGISTRY_LOCAL_BACKEND_TYPE_STR = "local";

std::unique_ptr<RegistryStorageBackend>
RegistryStorageBackendFactory::CreateAndInitStorageBackend(const std::string &registry_storage_uri) {
    auto standard_uri = StandardUri::FromUri(registry_storage_uri);
    std::unique_ptr<RegistryStorageBackend> storage_backend;
    if (standard_uri.GetProtocol() == REGISTRY_REDIS_BACKEND_TYPE_STR) {
        storage_backend = std::make_unique<RegistryRedisBackend>();
    } else if (standard_uri.GetProtocol() == "nacos") {
        storage_backend = std::make_unique<RegistryNacosBackend>();
    } else if (standard_uri.GetProtocol() == REGISTRY_LOCAL_BACKEND_TYPE_STR) {
        storage_backend = std::make_unique<RegistryLocalBackend>();
    } else if (registry_storage_uri.empty()) {
        KVCM_LOG_WARN("registry storage uri not configured, use registry local backend");
        storage_backend = std::make_unique<RegistryLocalBackend>();
        standard_uri = StandardUri::FromUri("local://");
    } else {
        KVCM_LOG_ERROR("create registry storage backend failed, unknown registry storage type[%s]",
                       standard_uri.GetProtocol().c_str());
        return nullptr;
    }
    const auto ec = storage_backend->Init(standard_uri);
    if (ec != EC_OK) {
        KVCM_LOG_ERROR("registry storage backend init failed type=%s endpoint=%s:%ld cluster=[%s] "
                       "namespace=[%s] group=[%s] ec=%d",
                       standard_uri.GetProtocol().c_str(),
                       standard_uri.GetHostName().c_str(),
                       standard_uri.GetPort(),
                       standard_uri.GetParam("cluster_name").c_str(),
                       standard_uri.GetParam("namespace_id").c_str(),
                       standard_uri.GetParam("group").c_str(),
                       ec);
        return nullptr;
    }
    KVCM_LOG_INFO("registry storage backend create and init success, type[%s]", standard_uri.GetProtocol().c_str());
    return storage_backend;
}
} // namespace kv_cache_manager
