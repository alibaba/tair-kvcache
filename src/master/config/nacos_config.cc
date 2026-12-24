#include "src/master/config/nacos_config.h"

#include <cstdio>
#include <sstream>

namespace kv_cache_manager {
namespace {

bool ValidUri(const StandardUri &parsed, const std::string &uri) {
    const auto query = uri.find('?');
    if (query == std::string::npos || uri.find('@') != std::string::npos) {
        return false;
    }
    std::istringstream params(uri.substr(query + 1));
    std::string param;
    while (std::getline(params, param, '&')) {
        const auto key = param.substr(0, param.find('='));
        if (key != "group" && key != "cluster_name" && key != "namespace_id") {
            return false;
        }
    }
    return NacosConfigClient::ValidEndpoint(parsed) && !parsed.GetParam("cluster_name").empty();
}

} // namespace

ErrorCode InitMasterNacosClient(NacosConfigClient &client, const StandardUri &uri) {
    if (!ValidUri(uri, uri.ToUriString())) {
        return EC_BADARGS;
    }
    const auto cluster = uri.GetParam("cluster_name");
    // Keep the original byte length and delimiters for existing leases and registry buckets.
    return client.Init(uri, "kvcm-" + std::to_string(cluster.size()) + "-" + cluster);
}

bool CheckMasterNacosConfig(const std::string &coordination,
                            const std::string &registry,
                            int64_t ttl_ms,
                            int64_t loop_ms,
                            std::string_view display_prefix) {
    const auto check = [](const std::string &uri, const std::string &key) {
        if (ValidUri(StandardUri(uri), uri)) {
            return true;
        }
        fprintf(stderr,
                "Invalid Nacos URI for %s, expected nacos://host:port?group=...&cluster_name=... "
                "with optional namespace_id\n",
                key.c_str());
        return false;
    };
    const std::string prefix(display_prefix);
    if (!check(coordination, prefix + ".coordination.uri") || !check(registry, prefix + ".registry_storage.uri")) {
        return false;
    }
    constexpr int64_t min_lease_ms = 30000;
    if (ttl_ms < min_lease_ms || ttl_ms > 86400000 || loop_ms <= 0 || loop_ms > ttl_ms / 10) {
        fprintf(stderr,
                "Invalid Nacos lease_ms=%ld loop_interval_ms=%ld, require %ld <= lease_ms <= 86400000 "
                "and 0 < loop_interval_ms <= lease_ms/10\n",
                ttl_ms,
                loop_ms,
                min_lease_ms);
        return false;
    }
    return true;
}

} // namespace kv_cache_manager
