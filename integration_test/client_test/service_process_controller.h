#pragma once

#include <array>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <netinet/in.h>
#include <optional>
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <string>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

extern char **environ;

class ServiceProcessController {
    using PortsArray = std::array<int, 4>;

public:
    bool StartServiceInSubProcess(const std::filesystem::path &binary, const std::filesystem::path &logger) {
        if (service_pid_ > 0 || !GenFreePorts()) {
            return false;
        }
        const auto local_path = binary.parent_path().parent_path();
        std::vector<std::string> arguments = {
            binary.string(), "--log_config_file", logger.string(),
            "--env", "kvcm.service.rpc_port=" + std::to_string(rpc_port()),
            "--env", "kvcm.service.http_port=" + std::to_string(http_port()),
            "--env", "kvcm.service.admin_rpc_port=" + std::to_string(admin_rpc_port()),
            "--env", "kvcm.service.admin_http_port=" + std::to_string(admin_http_port()),
            "--env", "kvcm.service.enable_debug_service=true",
        };
        std::vector<std::string> environment;
        for (char **entry = environ; *entry != nullptr; ++entry) {
            if (std::strncmp(*entry, "LD_LIBRARY_PATH=", 16) != 0) {
                environment.emplace_back(*entry);
            }
        }
        const char *previous = std::getenv("LD_LIBRARY_PATH");
        environment.push_back("LD_LIBRARY_PATH=" + (local_path / "lib64").string() + ":" +
                              (local_path / "lib").string() + ":" + (previous ? previous : ""));
        std::vector<char *> argv;
        for (auto &argument : arguments) {
            argv.push_back(argument.data());
        }
        argv.push_back(nullptr);
        std::vector<char *> envp;
        for (auto &entry : environment) {
            envp.push_back(entry.data());
        }
        envp.push_back(nullptr);
        pid_t child = -1;
        const int error = posix_spawn(&child, binary.c_str(), nullptr, nullptr, argv.data(), envp.data());
        if (error != 0) {
            fprintf(stderr, "start service failed: %s\n", std::strerror(error));
            return false;
        }
        service_pid_ = child;
        std::this_thread::sleep_for(std::chrono::seconds(2));
        int status = 0;
        const auto result = WaitChild(&status, WNOHANG);
        if (result != 0) {
            fprintf(stderr, "service exited during startup: waitpid=%d status=%d\n", int(result), status);
            service_pid_ = -1;
            return false;
        }
        return true;
    }

    bool StopService() {
        // Only signal an unreaped child that this controller actually spawned.
        // In particular, kill(-1, SIGTERM) would broadcast to unrelated processes.
        if (service_pid_ <= 0) {
            return true;
        }
        int status = 0;
        auto result = WaitChild(&status, WNOHANG);
        if (result != 0) {
            service_pid_ = -1;
            return result > 0;
        }
        if (kill(service_pid_, SIGTERM) != 0 && errno != ESRCH) {
            return false;
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (std::chrono::steady_clock::now() < deadline) {
            result = WaitChild(&status, WNOHANG);
            if (result != 0) {
                service_pid_ = -1;
                return result > 0;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        kill(service_pid_, SIGKILL);
        WaitChild(&status, 0);
        service_pid_ = -1;
        return false;
    }

    inline int rpc_port() const { return service_ports_[0]; }
    inline int http_port() const { return service_ports_[1]; }
    inline int admin_rpc_port() const { return service_ports_[2]; }
    inline int admin_http_port() const { return service_ports_[3]; }

private:
    pid_t WaitChild(int *status, int options) {
        pid_t result;
        do {
            result = waitpid(service_pid_, status, options);
        } while (result == -1 && errno == EINTR);
        return result;
    }

    bool GenFreePorts() {
        for (int i = 0; i < service_ports_.size(); ++i) {
            auto port = GetFreePort();
            if (!port.has_value()) {
                return false;
            }
            service_ports_[i] = port.value();
        }
        return true;
    }

    std::optional<int> GetFreePort() {
        int sockfd = socket(AF_INET, SOCK_STREAM, 0);
        if (sockfd == -1) {
            fprintf(stderr, "create socket fail\n");
            return std::nullopt;
        }

        struct sockaddr_in addr;
        std::memset(&addr, 0, sizeof(addr));
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = 0;

        if (bind(sockfd, (struct sockaddr *)&addr, sizeof(addr)) == -1) {
            fprintf(stderr, "bind socket fail\n");
            close(sockfd);
            return std::nullopt;
        }

        socklen_t len = sizeof(addr);
        if (getsockname(sockfd, (struct sockaddr *)&addr, &len) == -1) {
            fprintf(stderr, "getsockname fail\n");
            close(sockfd);
            return std::nullopt;
        }

        int port = ntohs(addr.sin_port);

        close(sockfd);
        return port;
    }

    pid_t service_pid_ = -1;
    PortsArray service_ports_{};
};
