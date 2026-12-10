#pragma once
#include <memory>

namespace kv_cache_manager {
class Server;
class ServerConfig;

void RegisterWorkerSettings(ServerConfig &config);
std::shared_ptr<Server> CreateServer(const ServerConfig &config);
} // namespace kv_cache_manager
