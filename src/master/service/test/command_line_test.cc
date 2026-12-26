#include <thread>

#include "src/master/common/unittest.h"
#include "src/master/service/command_line.h"
#include "src/master/service/server_config.h"
#include "src/master/service/worker.h"

using namespace kv_cache_manager;

class CommandLineTest : public TESTBASE {
public:
    void SetUp() override {}

    void TearDown() override {}

public:
    static std::vector<char *> BuildArgv(const std::vector<std::string> &arg_vec) {
        std::vector<char *> argv;
        for (const auto &s : arg_vec) {
            argv.push_back(strdup(s.c_str()));
        }
        return argv;
    }

    static void FreeArgv(std::vector<char *> &argv) {
        std::for_each(argv.begin(), argv.end(), [](char *p) { free(p); });
    }
};

TEST_F(CommandLineTest, TestParseCmdLine) {
    CommandArgs command_args;
    std::vector<std::string> arg_vec = {"kv_cache_manager",
                                        "-d",
                                        "-c",
                                        "etc/kv_cache_manager.conf",
                                        "-l",
                                        "etc/alog.conf",
                                        "-e",
                                        "key_a=value1",
                                        "-e",
                                        "key_b=value2",
                                        "-e",
                                        "kvcm.service.rpc_port=6381",
                                        "-e",
                                        "kvcm.service.http_port=6382"};
    auto argv = BuildArgv(arg_vec);
    command_args.ParseCmdLine(argv.size(), argv.data());
    FreeArgv(argv);
    ASSERT_TRUE(command_args.IsDaemon());
    ASSERT_EQ("etc/kv_cache_manager.conf", command_args.GetConfigFile());
    ASSERT_EQ("etc/alog.conf", command_args.GetLogConfigFile());
    auto environ = command_args.GetEnviron();
    ASSERT_EQ(4, environ.size());
    ASSERT_EQ("value1", environ["key_a"]);
    ASSERT_EQ("value2", environ["key_b"]);
    ASSERT_EQ("6381", environ["kvcm.service.rpc_port"]);
    ASSERT_EQ("6382", environ["kvcm.service.http_port"]);
    ASSERT_FALSE(command_args.ShouldDumpConfig());
}

TEST_F(CommandLineTest, DumpConfigExitsWithoutCreatingWorker) {
    ServerConfig config;
    std::vector<std::string> arg_vec = {
        "kv_cache_manager",
        "--dump-config",
        "-e",
        "kvcm.service.admin_http_port=7492",
        "-e",
        "kvcm.service.rpc_port=7381",
    };
    auto argv = BuildArgv(arg_vec);
    bool worker_created = false;
    testing::internal::CaptureStdout();
    const int rc = CommandLine::RunWorker(static_cast<int>(argv.size()),
                                          const_cast<const char **>(argv.data()),
                                          config,
                                          [&](const CommandArgs &) -> std::unique_ptr<Worker> {
                                              worker_created = true;
                                              return nullptr;
                                          });
    const std::string output = testing::internal::GetCapturedStdout();
    FreeArgv(argv);

    EXPECT_EQ(0, rc);
    EXPECT_FALSE(worker_created);
    EXPECT_EQ("service.admin_http_port=7492\nservice.rpc_port=7381\n", output);
}

TEST_F(CommandLineTest, TerminationSignalOnWorkerOnlyNotifiesMainThread) {
    // RegisterSignal also installs crash handlers and alternate signal-stack
    // state. Keep all of those process-wide side effects in the child.
    ASSERT_EXIT(
        {
            CommandLine command;
            command.RegisterSignal();
            // No Server is installed: stopping inside the handler would fail.
            std::thread worker([] { std::raise(SIGTERM); });
            command.WaitForTerminationSignal();
            worker.join();
            _exit(0);
        },
        ::testing::ExitedWithCode(0),
        "");
}
