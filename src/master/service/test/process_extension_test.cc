#include <cstdlib>
#include <fstream>
#include <getopt.h>
#include <gtest/gtest.h>
#include <netinet/in.h>
#include <stdexcept>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

#include "alog/Appender.h"
#include "alog/Logger.h"
#include "src/master/service/command_line.h"
#include "src/master/service/process_extension.h"

namespace kv_cache_manager {
namespace {
constexpr char kExtensionLogger[] = "process-extension-test";
constexpr char kExitLog[] = "process extension stopped";

enum class Failure {
    START,
    EXCEPTION,
    SERVER_INIT,
    SERVER_START,
    TERMINATE_DURING_START,
    SHUTDOWN_EXCEPTION,
    ON_READY_EXCEPTION
};

class RecordingExtension final : public ProcessExtension {
public:
    RecordingExtension(std::vector<std::string> &events, Failure failure, const std::string &log_file)
        : events_(events), failure_(failure), log_file_(log_file) {}
    ~RecordingExtension() override { events_.push_back("destroy"); }
    bool Start(const ProcessExtensionContext &context) override {
        logger_ = alog::Logger::getLogger(kExtensionLogger, false);
        logger_->setLevel(alog::LOG_LEVEL_WARN);
        auto *appender = static_cast<alog::FileAppender *>(alog::FileAppender::getAppender(log_file_.c_str()));
        // The record stays buffered until the runner explicitly flushes it.
        appender->setAsyncFlush(true);
        logger_->setAppender(appender);
        events_.push_back("start");
        if (!context.config_file.empty() || context.overrides.at("test.option") != "test-value") {
            throw std::runtime_error("context lost");
        }
        events_.push_back("context");
        if (failure_ == Failure::TERMINATE_DURING_START) {
            raise(SIGTERM);
        }
        if (failure_ == Failure::EXCEPTION) {
            throw std::runtime_error("partial initialization");
        }
        return failure_ != Failure::START;
    }
    void Stop() noexcept override {
        events_.push_back("stop");
        logger_->log(alog::LOG_LEVEL_WARN, "%s", kExitLog);
    }
    void OnServerReady(std::shared_ptr<MetricsRegistry> metrics_registry) override {
        events_.push_back(metrics_registry ? "server_ready" : "server_ready_null");
        if (failure_ == Failure::ON_READY_EXCEPTION) {
            throw std::runtime_error("ready hook failure");
        }
    }
    void OnServerShutdown() override {
        events_.push_back("server_shutdown");
        if (failure_ == Failure::SHUTDOWN_EXCEPTION) {
            throw std::runtime_error("shutdown hook failure");
        }
    }

private:
    std::vector<std::string> &events_;
    Failure failure_;
    const std::string &log_file_;
    alog::Logger *logger_ = nullptr;
};

void RunFailure(Failure failure) {
    const char *test_tmpdir = std::getenv("TEST_TMPDIR");
    std::string log_file = std::string(test_tmpdir ? test_tmpdir : ".") + "/process-extension-exit-XXXXXX";
    const int log_fd = mkstemp(log_file.data());
    if (log_fd < 0) {
        _exit(2);
    }
    close(log_fd);
    std::vector<std::string> events;
    int result = 0;
    {
        CommandLine command(std::make_unique<RecordingExtension>(events, failure, log_file));
        // Invalid URI forces Server::Init failure, after extension startup.
        const char *uri = (failure == Failure::SERVER_INIT || failure == Failure::SHUTDOWN_EXCEPTION)
                              ? "kvcm.coordination.uri=unsupported://"
                              : "kvcm.coordination.uri=memory://";
        int reservation = -1;
        sockaddr_in address{};
        if (failure == Failure::SERVER_START) {
            reservation = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
            address.sin_family = AF_INET;
            address.sin_addr.s_addr = htonl(INADDR_ANY);
            if (reservation < 0 || bind(reservation, reinterpret_cast<sockaddr *>(&address), sizeof(address)) ||
                listen(reservation, 1)) {
                _exit(2);
            }
            socklen_t size = sizeof(address);
            if (getsockname(reservation, reinterpret_cast<sockaddr *>(&address), &size)) {
                _exit(2);
            }
        }
        const std::string port = "kvcm.service.rpc_port=" + std::to_string(ntohs(address.sin_port));
        const char *argv[] = {"test",
                              "-e",
                              "test.option=test-value",
                              "-e",
                              uri,
                              "-e",
                              "kvcm.service.io_thread_num=1",
                              "-e",
                              port.c_str()};
        optind = 0;
        result = command.Run(9, argv);
        if (reservation >= 0) {
            close(reservation);
        }
    }
    // Hook ordering per failure mode: OnServerReady follows a successful
    // Server::Init; OnServerShutdown runs whenever a Server object exists,
    // before extension Stop. Start failures never create the Server.
    std::vector<std::string> expected{"start", "context"};
    if (failure == Failure::SERVER_START || failure == Failure::TERMINATE_DURING_START ||
        failure == Failure::ON_READY_EXCEPTION) {
        expected.push_back("server_ready");
    }
    if (failure != Failure::START && failure != Failure::EXCEPTION) {
        expected.push_back("server_shutdown");
    }
    expected.push_back("stop");
    expected.push_back("destroy");
    const int expected_result = failure == Failure::TERMINATE_DURING_START ? 0 : -1;
    const bool logger_retained = alog::Logger::getLogger(kExtensionLogger, false)->getLevel() == alog::LOG_LEVEL_WARN;
    std::ifstream input(log_file);
    std::string line;
    const bool exit_log_flushed = std::getline(input, line) && line.find(kExitLog) != std::string::npos;
    unlink(log_file.c_str());
    _exit(result == expected_result && events == expected && logger_retained && exit_log_flushed ? 0 : 1);
}

TEST(ProcessExtensionTest, FailedStartReleasesPartialResources) {
    EXPECT_EXIT(RunFailure(Failure::START), testing::ExitedWithCode(0), "");
}

TEST(ProcessExtensionTest, DefaultFactorySupportsAnUnconfiguredProcess) {
    auto extension = CreateProcessExtension();
    ASSERT_NE(extension, nullptr);
    ASSERT_TRUE(extension->Start({}));
    extension->Stop();
    extension->Stop();
}

TEST(ProcessExtensionTest, ThrowingStartReleasesPartialResources) {
    EXPECT_EXIT(RunFailure(Failure::EXCEPTION), testing::ExitedWithCode(0), "");
}

TEST(ProcessExtensionTest, ServerInitFailureStopsExtension) {
    EXPECT_EXIT(RunFailure(Failure::SERVER_INIT), testing::ExitedWithCode(0), "");
}

TEST(ProcessExtensionTest, ServerStartFailureStopsExtension) {
    EXPECT_EXIT(RunFailure(Failure::SERVER_START), testing::ExitedWithCode(0), "");
}

TEST(ProcessExtensionTest, TerminationDuringExtensionStartDrainsServerBeforeReturning) {
    // A missed listener shutdown must fail the child instead of hanging the test binary.
    EXPECT_EXIT(
        {
            alarm(20);
            RunFailure(Failure::TERMINATE_DURING_START);
        },
        testing::ExitedWithCode(0),
        "");
}

TEST(ProcessExtensionTest, ThrowingServerShutdownStillCompletesTeardown) {
    // A throwing OnServerShutdown must be contained: extension Stop/destroy
    // and logger teardown still run, and Run returns the startup-failure code.
    EXPECT_EXIT(RunFailure(Failure::SHUTDOWN_EXCEPTION), testing::ExitedWithCode(0), "");
}

TEST(ProcessExtensionTest, ThrowingServerReadyFollowsStartupFailureCleanup) {
    // Server Init succeeds, OnServerReady throws: the outer catch treats it as
    // startup failure; teardown still stops/joins the Server, calls
    // OnServerShutdown, then stops/destroys the extension; Run returns -1.
    EXPECT_EXIT(RunFailure(Failure::ON_READY_EXCEPTION), testing::ExitedWithCode(0), "");
}
} // namespace
} // namespace kv_cache_manager

int main(int argc, char **argv) {
    // CommandLine owns logging in each child. The shared unittest main starts
    // logger threads before fork, which cannot be joined by the child at exit.
    // An explicit main also avoids selecting a dependency's test entry point.
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
