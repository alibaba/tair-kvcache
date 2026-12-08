#include "src/master/service/worker_factory.h"

#include "src/master/service/server.h"

namespace kv_cache_manager {
void RegisterWorkerSettings(ServerConfig &) {}
std::shared_ptr<Worker> CreateWorker(const ServerConfig &) { return std::make_shared<Server>(); }
} // namespace kv_cache_manager
