#pragma once

#include <memory>

namespace kv_cache_manager {

class ServiceDiscovery;
struct ServiceDiscoveryUrl;

// Return an initialized discovery implementation, or nullptr for unsupported
// schemes and initialization failures. URL parsing belongs to the shared factory.
std::unique_ptr<ServiceDiscovery> CreateServiceDiscoveryExtension(const ServiceDiscoveryUrl &url);

} // namespace kv_cache_manager
