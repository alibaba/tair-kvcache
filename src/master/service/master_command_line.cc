#include "src/master/service/command_line.h"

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
            if (!server_->AddServiceExtension(std::move(service_extension))) {
                return false;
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
    return RunWorker(argc, argv, config, [this](const CommandArgs &args) {
        return std::make_unique<MasterWorker>(extension_ ? std::move(extension_) : CreateProcessExtension(), args);
    });
}
} // namespace kv_cache_manager
