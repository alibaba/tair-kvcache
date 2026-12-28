#include "src/master/service/command_line.h"

#include <exception>
#include <grpcpp/grpcpp.h>
#include <utility>
#include <vector>

#include "src/master/common/logger.h"
#include "src/master/service/process_extension.h"
#include "src/master/service/server.h"
#include "src/master/service/worker_factory.h"

namespace kv_cache_manager {
namespace {
// The extension outlives the server and its metrics registry.
class MasterWorker final : public Worker {
public:
    MasterWorker(std::unique_ptr<ProcessExtension> extension, const CommandArgs &args)
        : extension_(std::move(extension)), args_(args) {}

    bool Init(const ServerConfig &config) override {
        if (!extension_ || !extension_->Start({args_.GetConfigFile(), args_.GetEnviron()})) {
            KVCM_LOG_ERROR("process extension start failed");
            return false;
        }
        rpc_port_ = config.GetServiceRpcPort();
        admin_port_ = config.GetServiceAdminRpcPort();
        server_ = CreateServer(config);
        if (!server_->Init(config)) {
            return false;
        }
        extension_->OnServerReady(server_->GetMetricsRegistry());
        return true;
    }

    bool Start() override {
        grpc::ServerBuilder builder;
        grpc::ServerBuilder admin;
        auto *admin_builder = admin_port_ != 0 && admin_port_ != rpc_port_ ? &admin : nullptr;
        server_->ApplyGrpcOptions(builder, admin_builder);
        if (!server_->RegisterGrpcServices(builder, admin_builder)) {
            return false;
        }
        if (!Listen(builder, rpc_port_, false) || (admin_builder && !Listen(admin, admin_port_, true))) {
            return false;
        }
        return server_->SetBoundGrpcPorts(rpc_port_, admin_port_) && server_->StartHttpServer() && server_->Start();
    }

    void Stop() override {
        if (!server_) {
            return;
        }
        server_->BeginShutdown();
        for (auto &listener : listeners_) {
            listener->Shutdown();
        }
        server_->Stop();
    }

    bool Wait() override {
        for (auto &listener : listeners_) {
            listener->Wait();
        }
        listeners_.clear();
        return !server_ || server_->Wait();
    }

    ~MasterWorker() override {
        if (server_) {
            try {
                extension_->OnServerShutdown();
            } catch (const std::exception &error) {
                KVCM_LOG_ERROR("extension OnServerShutdown failed: %s", error.what());
            } catch (...) {
                KVCM_LOG_ERROR("extension OnServerShutdown failed");
            }
            server_.reset();
        }
        if (extension_) {
            extension_->Stop();
        }
    }

private:
    bool Listen(grpc::ServerBuilder &builder, int &port, bool admin) {
        const auto address = "0.0.0.0:" + std::to_string(port);
        builder.AddListeningPort(address, grpc::InsecureServerCredentials(), &port);
        auto server = builder.BuildAndStart();
        if (!server) {
            KVCM_LOG_ERROR("Failed to start %srpc server on %s", admin ? "admin " : "", address.c_str());
            return false;
        }
        KVCM_LOG_INFO("%sServer listening on 0.0.0.0:%d success", admin ? "Admin " : "", port);
        listeners_.push_back(std::move(server));
        return true;
    }

    std::unique_ptr<ProcessExtension> extension_;
    const CommandArgs &args_;
    std::shared_ptr<Server> server_;
    int rpc_port_ = 0;
    int admin_port_ = 0;
    std::vector<std::unique_ptr<grpc::Server>> listeners_;
};
} // namespace

CommandLine::CommandLine() = default;
CommandLine::CommandLine(std::unique_ptr<ProcessExtension> extension) : extension_(std::move(extension)) {}
CommandLine::~CommandLine() = default;

int CommandLine::Run(int argc, const char *argv[]) {
    ServerConfig config;
    RegisterWorkerSettings(config);
    return RunWorker(argc, argv, config, [this](const CommandArgs &args) {
        return std::make_unique<MasterWorker>(extension_ ? std::move(extension_) : CreateProcessExtension(), args);
    });
}
} // namespace kv_cache_manager
