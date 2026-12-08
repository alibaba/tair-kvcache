#pragma once
#include <memory>

#include "src/master/service/worker.h"

namespace kv_cache_manager {
void RegisterWorkerSettings(ServerConfig &config);
std::shared_ptr<Worker> CreateWorker(const ServerConfig &config);
} // namespace kv_cache_manager
