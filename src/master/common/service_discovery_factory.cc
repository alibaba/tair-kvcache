#include "src/master/common/service_discovery_factory.h"

#include "src/master/common/logger.h"
#include "src/master/common/service_discovery_extension.h"
#include "src/master/common/service_discovery_url.h"
#include "src/master/common/static_service_discovery.h"

namespace kv_cache_manager {

namespace {

constexpr const char *kSchemeStatic = "static";

std::unique_ptr<ServiceDiscovery> CreateStatic(const ServiceDiscoveryUrl &url_info) {
    auto discovery = std::make_unique<StaticServiceDiscovery>();
    if (!discovery->Init(url_info.body)) {
        KVCM_LOG_WARN("static service discovery init fail, host_list=[%s]", url_info.body.c_str());
        return nullptr;
    }
    return discovery;
}

} // namespace

std::unique_ptr<ServiceDiscovery> ServiceDiscoveryFactory::CreateServiceDiscovery(const std::string &url) {
    if (url.empty()) {
        return nullptr;
    }
    ServiceDiscoveryUrl url_info;
    if (!ServiceDiscoveryUrl::Parse(url, url_info)) {
        return nullptr;
    }
    if (url_info.scheme == kSchemeStatic) {
        return CreateStatic(url_info);
    }
    return CreateServiceDiscoveryExtension(url_info);
}

} // namespace kv_cache_manager
