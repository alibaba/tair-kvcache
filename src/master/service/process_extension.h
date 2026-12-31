#pragma once

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "src/master/service/service_extension.h"

namespace kv_cache_manager {

class MetricsRegistry;
class ServerConfig;

struct ProcessExtensionContext {
    std::string config_file;
    std::unordered_map<std::string, std::string> overrides;
};

// Process-scoped services, independent of storage and shard leadership.
// CommandLine::Run creates the extension and calls RegisterConfigSettings
// before RunWorker parses arguments (including -h/-v exits) and configuration,
// optionally forks via daemon(1, 1), and calls InitLogger. Construction and
// registration must be lightweight, fork-safe and free of logging or other
// side effects beyond registering settings.
// The host calls Start after daemonization/logger setup and before Server::Init.
// Stop is called even when Start fails or throws, after the Server is destroyed
// and before logger teardown. It must drain work, be idempotent and not throw.
// Lifecycle calls are serialized. Implementations must not install signal
// handlers or take over the host's process lifecycle.
class ProcessExtension {
public:
    virtual ~ProcessExtension() = default;
    virtual bool Start(const ProcessExtensionContext &context) = 0;
    virtual void Stop() noexcept = 0;

    // CommandLine::Run calls this before RunWorker, even for -h/-v. Only
    // declare settings here. Defer logging, threads and resource setup to Start.
    virtual void RegisterConfigSettings(ServerConfig & /*config*/) {}

    // Optional per-Server service extensions created after Start succeeds and
    // before Server::Init runs. Each returned extension is owned by Server and
    // shares its gRPC/HTTP listeners and ServiceRequestExecutor. Default empty.
    virtual std::vector<std::unique_ptr<ServiceExtension>> CreateServiceExtensions() { return {}; }

    // Post-hoc registry injection: the host calls this after Server::Init has
    // built the shared metrics_registry, so process-scoped services can write
    // into it. Start runs before the Server exists, hence the registry arrives
    // through this hook, not Start. Default no-op.
    virtual void OnServerReady(std::shared_ptr<MetricsRegistry> /*metrics_registry*/) {}
    // Called after Server::Stop/Wait and before the Server is destroyed, so
    // extensions can release registry references and stop writing. Default
    // no-op.
    virtual void OnServerShutdown() {}
};

// CommandLine::Run calls this before RunWorker and its optional fork.
// Like the constructor, keep the factory lightweight, side-effect-free,
// fork-safe and independent of logging. The default extension is a no-op.
std::unique_ptr<ProcessExtension> CreateProcessExtension();

} // namespace kv_cache_manager
