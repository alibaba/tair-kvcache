#include "src/master/service/command_line.h"

#include <cstdio>
#include <exception>
#include <utility>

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
        server_ = CreateServer(config);
        for (auto &service_extension : extension_->CreateServiceExtensions()) {
            if (service_extension) {
                server_->AddServiceExtension(std::move(service_extension));
            }
        }
        if (!server_->Init(config)) {
            return false;
        }
        extension_->OnServerReady(server_->GetMetricsRegistry());
        return true;
    }
    bool Start() override { return server_->Start(); }
    void Stop() override {
        if (server_) {
            server_->Stop();
        }
    }
    bool Wait() override { return !server_ || server_->Wait(); }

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
    std::unique_ptr<ProcessExtension> extension_;
    const CommandArgs &args_;
    std::shared_ptr<Server> server_;
};
} // namespace

CommandLine::CommandLine() = default;
CommandLine::CommandLine(std::unique_ptr<ProcessExtension> extension) : extension_(std::move(extension)) {}
CommandLine::~CommandLine() = default;

int CommandLine::Run(int argc, const char *argv[]) {
    ServerConfig config;
    RegisterWorkerSettings(config);
    std::unique_ptr<ProcessExtension> extension;
    try {
        extension = extension_ ? std::move(extension_) : CreateProcessExtension();
        if (extension) {
            extension->RegisterConfigSettings(config);
        }
    } catch (const std::exception &error) {
        fprintf(stderr, "Process extension setup failed: %s\n", error.what());
        return -1;
    } catch (...) {
        fprintf(stderr, "Process extension setup failed.\n");
        return -1;
    }
    auto pending = std::make_shared<std::unique_ptr<ProcessExtension>>(std::move(extension));
    return RunWorker(argc, argv, config, [pending](const CommandArgs &args) {
        return std::make_unique<MasterWorker>(std::move(*pending), args);
    });
}
} // namespace kv_cache_manager
