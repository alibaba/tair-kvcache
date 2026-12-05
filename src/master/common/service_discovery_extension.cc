#include "src/master/common/service_discovery_extension.h"

#include "src/master/common/logger.h"
#include "src/master/common/service_discovery.h"
#include "src/master/common/service_discovery_url.h"

namespace kv_cache_manager {

std::unique_ptr<ServiceDiscovery> CreateServiceDiscoveryExtension(const ServiceDiscoveryUrl &url) {
    KVCM_LOG_WARN("unsupported service discovery scheme=[%s]; configure a discovery extension to enable it",
                  url.scheme.c_str());
    return nullptr;
}

} // namespace kv_cache_manager
