#include <atomic>
#include <chrono>
#include <future>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <memory>
#include <thread>

#include "src/master/common/loop_thread.h"
#include "src/master/common/unittest.h"

using namespace kv_cache_manager;

class LoopThreadTest : public TESTBASE {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

TEST_F(LoopThreadTest, TestCreateWithNegativeInterval) {
    // 测试使用负数间隔创建LoopThread，应该返回nullptr
    auto loop_thread = LoopThread::CreateLoopThread([]() {}, -1);
    EXPECT_EQ(loop_thread, nullptr);
}

TEST_F(LoopThreadTest, TestCreateAndStop) {
    // 测试创建LoopThread并停止
    std::atomic<int> count(0);
    auto loop_thread = LoopThread::CreateLoopThread([&count]() { count++; }, 1000); // 1ms间隔
    EXPECT_NE(loop_thread, nullptr);

    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (count.load() == 0 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    int count_before_stop = count.load();
    EXPECT_GT(count_before_stop, 0);

    loop_thread->Stop();

    // A callback may already have been admitted between the observation above
    // and Stop() acquiring the loop mutex. Stop() joins that callback before
    // returning; only the value observed after Stop() is guaranteed to remain
    // stable.
    int count_after_stop = count.load();
    EXPECT_GE(count_after_stop, count_before_stop);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT_EQ(count_after_stop, count.load());
}

TEST_F(LoopThreadTest, TestRunOnce) {
    // 测试RunOnce功能
    std::atomic<int> count(0);
    auto loop_thread = LoopThread::CreateLoopThread([&count]() { count++; }, 10000000); // 10s间隔，确保不会自动执行
    EXPECT_NE(loop_thread, nullptr);

    // 等待LoopThread第一次执行（计数变成1），设置超时时间为500ms
    auto start_time = std::chrono::steady_clock::now();
    auto timeout = std::chrono::milliseconds(500);

    while (count.load() < 1) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        auto current_time = std::chrono::steady_clock::now();
        if (current_time - start_time > timeout) {
            FAIL() << "Timeout waiting for initial loop execution";
        }
    }

    // 此时计数应该为1
    EXPECT_EQ(count.load(), 1);

    // 调用RunOnce
    loop_thread->RunOnce();

    // 等待RunOnce执行（计数变成2），设置超时时间为500ms
    start_time = std::chrono::steady_clock::now();
    while (count.load() < 2) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        auto current_time = std::chrono::steady_clock::now();
        if (current_time - start_time > timeout) {
            FAIL() << "Timeout waiting for RunOnce execution";
        }
    }

    // 此时计数应该为2
    EXPECT_EQ(count.load(), 2);

    loop_thread->Stop();
}

TEST_F(LoopThreadTest, TestStrictMode) {
    // 测试严格模式
    std::atomic<int> count(0);
    auto loop_thread = LoopThread::CreateLoopThread(
        [&count]() {
            count++;
            // 模拟耗时操作
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        },
        1000,
        "test",
        true); // 严格模式
    EXPECT_NE(loop_thread, nullptr);

    auto start_time = std::chrono::steady_clock::now();
    const auto timeout = std::chrono::seconds(1);
    while (count.load() == 0) {
        if (std::chrono::steady_clock::now() - start_time > timeout) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_GT(count.load(), 0);

    loop_thread->Stop();
}

TEST_F(LoopThreadTest, TestRepeatedStop) {
    // 测试重复调用Stop
    auto loop_thread = LoopThread::CreateLoopThread([]() {}, 1000);
    EXPECT_NE(loop_thread, nullptr);

    // 多次调用Stop不应该出错
    loop_thread->Stop();
    loop_thread->Stop();
    loop_thread->Stop();
}

TEST_F(LoopThreadTest, CreateWhileExitsBeforeOwnerStopsIt) {
    using namespace std::chrono_literals;
    EXPECT_EQ(nullptr, LoopThread::CreateWhile([] { return true; }, -1));
    for (int limit : {1, 3}) {
        std::promise<void> exited;
        int calls = 0;
        auto loop = LoopThread::CreateWhile(
            [&] {
                if (++calls < limit) {
                    return true;
                }
                exited.set_value_at_thread_exit();
                return false;
            },
            1000);
        ASSERT_EQ(std::future_status::ready, exited.get_future().wait_for(2s));
        loop->RunOnce();
        loop->Stop();
        loop->Stop();
        EXPECT_EQ(limit, calls);
    }
}

TEST_F(LoopThreadTest, OriginalFactoryIgnoresFalseResult) {
    using namespace std::chrono_literals;
    std::promise<void> called_twice;
    int calls = 0;
    auto loop = LoopThread::CreateLoopThread(
        [&] {
            if (++calls == 2) {
                called_twice.set_value();
            }
            return false;
        },
        1000);
    EXPECT_EQ(std::future_status::ready, called_twice.get_future().wait_for(2s));
}

TEST_F(LoopThreadTest, StopJoinsFinishingCallback) {
    using namespace std::chrono_literals;
    std::promise<void> entered;
    std::promise<void> release;
    auto ready = release.get_future();
    auto loop = LoopThread::CreateWhile(
        [&] {
            entered.set_value();
            ready.wait();
            return false;
        },
        0);
    auto started = entered.get_future().wait_for(2s);
    auto stop = std::async(std::launch::async, [&] { loop->Stop(); });
    EXPECT_EQ(std::future_status::ready, started);
    EXPECT_EQ(std::future_status::timeout, stop.wait_for(20ms));
    release.set_value();
    stop.get();
}
