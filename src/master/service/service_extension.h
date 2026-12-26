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

    // Called during Server::StartRpcServer after AsyncGrpcDispatcher::Prepare
    // and before AsyncGrpcDispatcher::StartPollers / ServerBuilder::BuildAndStart.
    virtual bool RegisterGrpcServices(grpc::ServerBuilder & /*builder*/,
                                      AsyncGrpcDispatcher & /*dispatcher*/,
                                      std::shared_ptr<ServiceRequestExecutor> /*executor*/) {
        return true;
    }

    // Called during Server::StartHttpServer after built-in handlers are registered
    // and before the HTTP listeners start serving.
    virtual bool RegisterHttpHandlers(CoroHttpService & /*meta_http*/,
                                      CoroHttpService & /*admin_http*/,
                                      std::shared_ptr<ServiceRequestExecutor> /*executor*/) {
        return true;
    }

    // Called during Server::Start after both RPC and HTTP servers have started.
    virtual bool Start() { return true; }

    // Called during Server::Stop after executor admission closes and before
    // rpc_server_->Shutdown().
    virtual void StopAccepting() {}

    // Called during Server::Stop after executor Drain/Join and HTTP Stop.
    // Must be idempotent and must not throw.
    virtual void Stop() noexcept {}
};

} // namespace kv_cache_manager
