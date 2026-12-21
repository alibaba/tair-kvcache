#pragma once

#include "src/master/config/startup_config.h"

namespace kv_cache_manager {

class RegistryManager;

class StartupConfigLoader {
public:
    bool Init(std::shared_ptr<RegistryManager> registry_manager);
    bool Load(const std::string &startup_config_file);

private:
    std::shared_ptr<RegistryManager> registry_manager_;
};

} // namespace kv_cache_manager