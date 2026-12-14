#include <getopt.h>
#include <gtest/gtest.h>
#include <netinet/in.h>
#include <stdexcept>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

#include "src/master/service/command_line.h"
#include "src/master/service/process_extension.h"

namespace kv_cache_manager {
namespace {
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
    RecordingExtension(std::vector<std::string> &events, Failure failure) : events_(events), failure_(failure) {}
    ~RecordingExtension() override { events_.push_back("destroy"); }
    bool Start(const ProcessExtensionContext &context) override {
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
    void Stop() noexcept override { events_.push_back("stop"); }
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
};

void RunFailure(Failure failure) {
    std::vector<std::string> events;
    int result = 0;
    {
        CommandLine command(std::make_unique<RecordingExtension>(events, failure));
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
    _exit(result == expected_result && events == expected ? 0 : 1);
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

void RunProxyInitFailure() {
    std::vector<std::string> events;
    CommandLine command(std::make_unique<RecordingExtension>(events, Failure::START));
    const char *argv[] = {"test", "-e", "kvcm.service.worker_type=proxy",
                          "-e", "kvcm.service.rpc_port=5001", "-e", "kvcm.service.http_port=5001"};
    optind = 0;
    const int result = command.Run(sizeof(argv) / sizeof(*argv), argv);
    _exit(result == -1 && events == std::vector<std::string>{"destroy"} ? 0 : 1);
}

TEST(ProcessExtensionTest, ProxyInitFailureSkipsExtensionAndCleansUp) {
    EXPECT_EXIT(RunProxyInitFailure(), testing::ExitedWithCode(0), "");
}

TEST(ProcessExtensionTest, ServerStartFailureStopsExtension) {
    EXPECT_EXIT(RunFailure(Failure::SERVER_START), testing::ExitedWithCode(0), "");
}

TEST(ProcessExtensionTest, TerminationDuringExtensionStartDrainsServerBeforeReturning) {
    EXPECT_EXIT(RunFailure(Failure::TERMINATE_DURING_START), testing::ExitedWithCode(0), "");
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
