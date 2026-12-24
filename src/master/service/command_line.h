#pragma once

#include <atomic>
#include <csignal>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace kv_cache_manager {

static constexpr const char *kKvcmArt = R"D(
__/\\\________/\\\__/\\\________/\\\________/\\\\\\\\\__/\\\\____________/\\\\
 _\/\\\_____/\\\//__\/\\\_______\/\\\_____/\\\////////__\/\\\\\\________/\\\\\\
  _\/\\\__/\\\//_____\//\\\______/\\\____/\\\/___________\/\\\//\\\____/\\\//\\\
   _\/\\\\\\//\\\______\//\\\____/\\\____/\\\_____________\/\\\\///\\\/\\\/_\/\\\
    _\/\\\//_\//\\\______\//\\\__/\\\____\/\\\_____________\/\\\__\///\\\/___\/\\\
     _\/\\\____\//\\\______\//\\\/\\\_____\//\\\____________\/\\\____\///_____\/\\\
      _\/\\\_____\//\\\______\//\\\\\_______\///\\\__________\/\\\_____________\/\\\
       _\/\\\______\//\\\______\//\\\__________\////\\\\\\\\\_\/\\\_____________\/\\\
        _\///________\///________\///______________\/////////__\///______________\///_
)D";

class Worker;
class ProcessExtension;
class ServerConfig;

class CommandArgs {
public:
    void ParseCmdLine(int argc, char *const argv[]);

    const std::string &GetConfigFile() const { return config_file_; }

    const std::string &GetLogConfigFile() { return log_config_file_; }

    bool IsDaemon() { return daemon_; }

    bool ShouldDumpConfig() const { return dump_config_; }

    const std::unordered_map<std::string, std::string> &GetEnviron() const { return environ_; }

private:
    void PrintUsage(char *prog_name);

private:
    bool daemon_ = false;
    bool dump_config_ = false;
    std::string log_config_file_;
    std::string config_file_;
    std::unordered_map<std::string, std::string> environ_;
};

class CommandLine {
public:
    CommandLine();
    explicit CommandLine(std::unique_ptr<ProcessExtension> extension);
    ~CommandLine();
    int Run(int argc, const char *argv[]);
    static int RunWorker(int argc,
                         const char *argv[],
                         ServerConfig &config,
                         const std::function<std::unique_ptr<Worker>(const CommandArgs &)> &create_worker);

private:
    static void InitLogger(const std::string &log_config_file);
    static void UpdateLogLevel(uint32_t log_level);
    static void RegisterSignal();
    static void WaitForTerminationSignal();
    static bool StartDaemon();

private:
    std::unique_ptr<ProcessExtension> extension_;
};

} // namespace kv_cache_manager
