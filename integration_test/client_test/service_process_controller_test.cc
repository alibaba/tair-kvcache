#include "service_process_controller.h"

#include <gtest/gtest.h>

namespace {

class SleepingChild {
public:
    SleepingChild() : pid(fork()) {
        if (pid == 0) {
            while (true) {
                pause();
            }
        }
    }
    ~SleepingChild() {
        if (pid > 0) {
            int status = 0;
            if (waitpid(pid, &status, WNOHANG) == 0) {
                kill(pid, SIGKILL);
                while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
                }
            }
        }
    }
    pid_t pid;
};

TEST(ServiceProcessControllerTest, CleanupBeforeStartupDoesNotSignalOtherProcesses) {
    SleepingChild sentinel;
    ASSERT_GT(sentinel.pid, 0);
    ServiceProcessController controller;
    EXPECT_TRUE(controller.StopService());
    int status = 0;
    EXPECT_EQ(waitpid(sentinel.pid, &status, WNOHANG), 0);
}

TEST(ServiceProcessControllerTest, FailedSpawnCanBeCleanedUpWithoutBroadcasting) {
    SleepingChild sentinel;
    ASSERT_GT(sentinel.pid, 0);
    ServiceProcessController controller;
    EXPECT_FALSE(controller.StartServiceInSubProcess("/nonexistent/kvcm-test-binary", "/nonexistent/logger.conf"));
    EXPECT_TRUE(controller.StopService());
    int status = 0;
    EXPECT_EQ(waitpid(sentinel.pid, &status, WNOHANG), 0);
}

TEST(ServiceProcessControllerTest, StopsAndReapsOnlyItsOwnedChild) {
    SleepingChild owned;
    SleepingChild sentinel;
    ASSERT_GT(owned.pid, 0);
    ASSERT_GT(sentinel.pid, 0);
    ServiceProcessController controller;
    controller.service_pid_ = owned.pid;
    EXPECT_TRUE(controller.StopService());
    int status = 0;
    EXPECT_EQ(waitpid(owned.pid, &status, WNOHANG), -1);
    EXPECT_EQ(errno, ECHILD);
    EXPECT_EQ(waitpid(sentinel.pid, &status, WNOHANG), 0);
    EXPECT_TRUE(controller.StopService());
}

} // namespace
