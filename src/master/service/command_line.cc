#include "src/master/service/command_line.h"

#include <atomic>
#include <chrono>
#include <csignal>
#include <exception>
#include <fcntl.h>
#include <getopt.h>
#include <stdio.h>
#include <thread>
#include <unistd.h>

#include "src/master/common/build_version.h"
#include "src/master/common/crash_handler.h"
#include "src/master/common/distribution_profile_generated.h"
#include "src/master/common/logger.h"
#include "src/master/service/server_config.h"
#include "src/master/service/worker.h"

namespace kv_cache_manager {

// A termination signal may arrive on a business worker or a network thread.
// Only notify here; the Run thread owns blocking shutdown and joins.
static std::atomic<int> G_STOP_SIGNAL{0};
static_assert(std::atomic<int>::is_always_lock_free);

void CommandArgs::ParseCmdLine(int argc, char *const argv[]) {
    constexpr int kOptDumpConfig = 1000;
    optind = 1;
    int opt;
    const char *opt_string = "hvdl:c:e:";
    struct option long_opts[] = {{"help", 0, NULL, 'h'},
                                 {"version", 0, NULL, 'v'},
                                 {"daemon", 0, NULL, 'd'},
                                 {"log_config_file", 1, NULL, 'l'},
                                 {"config_file", 1, NULL, 'c'},
                                 {"env", 1, NULL, 'e'},
                                 {"dump-config", 0, NULL, kOptDumpConfig},
                                 {0, 0, 0, 0}};
    while ((opt = getopt_long(argc, argv, opt_string, long_opts, NULL)) != -1) {
        switch (opt) {
        case kOptDumpConfig:
            dump_config_ = true;
            break;
        case 'h':
            PrintUsage(argv[0]);
            exit(1);
        case 'v':
            fprintf(stderr, "BUILD_TIME: %s\nGIT: %s\n", kKvcmBuildTime, kKvcmGitCommit);
            fprintf(stderr, "RPM VERSION: %s\n", kKvcmFullVersion);
            exit(1);
        case 'd':
            daemon_ = true;
            break;
        case 'l':
            if (optarg == nullptr) {
                fprintf(stderr, "ERROR: -l option requires an argument\n");
                exit(1);
            }
            log_config_file_ = std::string(optarg);
            break;
        case 'c':
            if (optarg == nullptr) {
                fprintf(stderr, "ERROR: -c option requires an argument\n");
                exit(1);
            }
            config_file_ = std::string(optarg);
            break;
        case 'e': {
            if (optarg == nullptr) {
                fprintf(stderr, "ERROR: -e option requires an argument\n");
                exit(1);
            }
            auto env_kv_pair = std::string(optarg);
            auto env_p = env_kv_pair.find('=');
            if (env_p == std::string::npos) {
                fprintf(stderr, "invalid env: %s\n", env_kv_pair.c_str());
                exit(1);
            }
            std::string env_key = env_kv_pair.substr(0, env_p);
            std::string env_value = env_kv_pair.substr(env_p + 1);
            environ_.insert({env_key, env_value});
            break;
        }
        default:
            fprintf(stderr, "invalid option: %c\n", opt);
        }
    }
}

void CommandArgs::PrintUsage(char *prog_name) {
    fprintf(stderr,
            "%s\n"
            "    -c, --config_file      config file path\n"
            "    -l, --log_config_file  config file path for logger\n"
            "    -e, --env              set env for %s, e.g., -e a=1 -e b=2\n"
            "    -d, --daemon           run worker as daemon\n"
            "    --dump-config          print effective config as key=value and exit\n"
            "    -h, --help             display this help and exit\n"
            "    -v, --version          version and build time\n"
            "\n",
            prog_name,
            distribution::kProductName);
}

int CommandLine::RunWorker(int argc,
                           const char *argv[],
                           ServerConfig &config,
                           const std::function<std::unique_ptr<Worker>(const CommandArgs &)> &create_worker) {
    CommandArgs args;
    args.ParseCmdLine(argc, const_cast<char **>(argv));

    bool ret = config.Parse(args.GetConfigFile(), args.GetEnviron(), args.ShouldDumpConfig());
    if (!ret) {
        fprintf(stderr, "Parse config failed.\n");
        return -1;
    }

    if (args.ShouldDumpConfig()) {
        const std::string dumped = config.DumpEffectiveConfig();
        fwrite(dumped.data(), 1, dumped.size(), stdout);
        fflush(stdout);
        return 0;
    }

    if (args.IsDaemon() && !StartDaemon()) {
        fprintf(stderr, "Daemon failed.\n");
        return -1;
    }

    InitLogger(args.GetLogConfigFile());
    UpdateLogLevel(config.GetLogLevel());
    LoggerBroker::InitLogLevelFromEnv();

    RegisterSignal();

    int result = -1;
    std::unique_ptr<Worker> worker;
    try {
        worker = create_worker(args);
        if (!worker->Init(config)) {
            fprintf(stderr, "Worker init failed.\n");
        } else if (!worker->Start()) {
            fprintf(stderr, "Worker start failed.\n");
        } else {
            WaitForTerminationSignal();
            KVCM_LOG_INFO("received signal %d, stopping worker", G_STOP_SIGNAL.load(std::memory_order_relaxed));
            result = 0;
        }
    } catch (const std::exception &error) {
        KVCM_LOG_ERROR("worker startup or execution failed: %s", error.what());
    } catch (...) {
        KVCM_LOG_ERROR("worker startup or execution failed");
    }
    if (worker) {
        worker->Stop();
        worker->Wait();
        worker.reset();
    }
    LoggerBroker::DestroyLogger();
    return result;
}

bool CommandLine::StartDaemon() {
    if (daemon(1, 1) == -1) {
        return false;
    }
    // 禁用标准输入
    int fd = open("/dev/null", 0);
    if (fd != -1) {
        dup2(fd, 0);
        close(fd);
    }
    return true;
}

void __sign_handler__(int sig) {
    switch (sig) {
    case SIGUSR1:
    case SIGUSR2:
    case SIGTERM:
    case SIGINT: {
        G_STOP_SIGNAL.store(sig, std::memory_order_relaxed);
        break;
    }
    }
}

void CommandLine::WaitForTerminationSignal() {
    while (G_STOP_SIGNAL.load(std::memory_order_relaxed) == 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

void CommandLine::InitLogger(const std::string &log_config_file) { LoggerBroker::InitLogger(log_config_file, false); }

void CommandLine::UpdateLogLevel(uint32_t log_level) {
    if (log_level == 0) {
        log_level = Logger::LEVEL_INFO;
    }
    LoggerBroker::SetLogLevel(log_level);
}

void CommandLine::RegisterSignal() {
    G_STOP_SIGNAL.store(0, std::memory_order_relaxed);
    CrashHandler::Install();
    signal(SIGPIPE, SIG_IGN);
    signal(SIGUSR1, __sign_handler__);
    signal(SIGUSR2, __sign_handler__);
    signal(SIGTERM, __sign_handler__);
    signal(SIGINT, __sign_handler__);
}

} // namespace kv_cache_manager
