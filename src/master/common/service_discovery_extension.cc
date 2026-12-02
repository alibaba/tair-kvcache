#include "src/master/common/service_discovery_extension.h"

#include "src/master/common/service_discovery.h"

namespace kv_cache_manager {

std::unique_ptr<ServiceDiscovery> CreateServiceDiscoveryExtension(const ServiceDiscoveryUrl &url) { return nullptr; }

} // namespace kv_cache_manager
