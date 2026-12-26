#pragma once

#include <string_view>

#include "src/master/common/nacos_config_client.h"

namespace kv_cache_manager {

bool CheckMasterNacosConfig(const std::string &coordination,
                            const std::string &registry,
                            int64_t ttl_ms,
                            int64_t loop_ms,
                            std::string_view display_prefix = "kvcm");
ErrorCode InitMasterNacosClient(NacosConfigClient &client, const StandardUri &uri);

} // namespace kv_cache_manager
