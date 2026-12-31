#pragma once

#include <memory>

namespace grpc {
class ServerBuilder;
}

namespace kv_cache_manager {

class AsyncGrpcDispatcher;
class CoroHttpService;
class MetricsRegistry;
class MetricsReporter;
class ServerConfig;
class ServiceRequestExecutor;
struct MetricsLifecycle;

struct ServiceExtensionContext {
    const ServerConfig &config;
    std::shared_ptr<MetricsRegistry> metrics_registry;
    std::shared_ptr<MetricsReporter> metrics_reporter;
    std::shared_ptr<MetricsLifecycle> metrics_lifecycle;
};

// Per-Server extension that attaches additional gRPC/HTTP services sharing
// the Master's network listeners, AsyncGrpcDispatcher CQ pollers, and
// ServiceRequestExecutor without modifying the built-in MetaService protocol.
// Owned by Server and declared before rpc_server_ and HTTP services so those
// transport objects are always destroyed before the extension's adapters.
class ServiceExtension {
public:
    virtual ~ServiceExtension() = default;

    // Called during Server::Init after config validation and metrics setup.
    virtual bool Init(const ServiceExtensionContext & /*context*/) { return true; }

    // Called during Server::RegisterGrpcServices after AsyncGrpcDispatcher::Prepare
    // and before AsyncGrpcDispatcher::StartPollers / ServerBuilder::BuildAndStart.
    // Use a generated AsyncService with AsyncGrpcDispatcher to accept calls
    // only after all Start() hooks succeed and drain them during shutdown.
    // Native synchronous or callback services registered directly on builder
    // can receive calls as soon as BuildAndStart() runs, before Start(). They
    // must gate readiness and drain their own in-flight work on shutdown.
    virtual bool RegisterGrpcServices(grpc::ServerBuilder & /*builder*/,
                                      AsyncGrpcDispatcher & /*dispatcher*/,
                                      std::shared_ptr<ServiceRequestExecutor> /*executor*/) {
        return true;
    }

    // Called during Server::StartHttpServer with isolated per-extension route
    // registries for the Meta and Admin HTTP listeners. Server validates and
    // merges these routes atomically against built-in and earlier extensions'
    // routes, and gates them with 503 until all ServiceExtension::Start() hooks
    // succeed.
    virtual bool RegisterHttpHandlers(CoroHttpService & /*meta_http*/,
                                      CoroHttpService & /*admin_http*/,
                                      std::shared_ptr<ServiceRequestExecutor> /*executor*/) {
        return true;
    }

    // Called during Server::Start after listeners are bound and before
    // the dispatcher and extension HTTP routes begin accepting requests.
    // Keep this fast and bounded. The shared AsyncGrpcDispatcher::StartAccepting()
    // waits for every hook. Do heavy initialization in ProcessExtension::Start().
    virtual bool Start() { return true; }

    // Called during Server::BeginShutdown in reverse order for extensions whose
    // Start() succeeded, after executor admission closes and before transport
    // shutdown. Exceptions are caught and logged per extension so teardown continues.
    virtual void StopAccepting() {}

    // Called during Server::Stop in reverse order for extensions whose Init()
    // succeeded, after executor Drain/Join and HTTP Stop. Must be idempotent
    // and must not throw.
    virtual void Stop() noexcept {}
};

} // namespace kv_cache_manager
