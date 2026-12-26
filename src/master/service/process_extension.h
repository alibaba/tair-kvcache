#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>

namespace kv_cache_manager {

class MetricsRegistry;

struct ProcessExtensionContext {
    std::string config_file;
    std::unordered_map<std::string, std::string> overrides;
};

// Process-scoped services, independent of storage and shard leadership.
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

    // Optional dependency of the ordinary Redis election. A non-blocking,
    // thread-safe observation returns zero while ineligible, otherwise the
    // same positive value for one uninterrupted term. Never reuse a term.
    // An empty callback means no dependency. It may outlive the server.
    virtual std::function<uint64_t()> LeaderEligibility() const { return {}; }

    // Post-hoc registry injection: the host calls this after Server::Init has
    // built the shared metrics_registry, so process-scoped services (e.g. the
    // MempoolMeta metrics bridge) can write into it. Start runs before the
    // Server exists, hence the registry arrives through this hook, not Start.
    // Default no-op; the open-source extension does not consume it.
    virtual void OnServerReady(std::shared_ptr<MetricsRegistry> /*metrics_registry*/) {}
    // Called after Server::Stop/Wait and before the Server is destroyed, so
    // extensions can release registry references and stop writing. Default
    // no-op.
    virtual void OnServerShutdown() {}
};

// Selected by the existing extension repository boundary. The open-source
// implementation is a no-op and has no deployment-specific dependencies.
std::unique_ptr<ProcessExtension> CreateProcessExtension();

} // namespace kv_cache_manager
