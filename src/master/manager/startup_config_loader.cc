#include "src/master/manager/startup_config_loader.h"

#include "src/master/config/registry_manager.h"

namespace kv_cache_manager {

bool StartupConfigLoader::Init(std::shared_ptr<RegistryManager> registry_manager) {
    registry_manager_ = std::move(registry_manager);
    return true;
}

bool StartupConfigLoader::Load(const std::string &startup_config_file) {
    return StartupConfig::LoadLocal(startup_config_file, *registry_manager_);
}

} // namespace kv_cache_manager
