#include <atomic>
#include <gtest/gtest.h>
#include <memory>
#include <stdexcept>
#include <vector>

#include "src/master/common/lite_thread_pool.h"

namespace kv_cache_manager {
namespace {
using namespace std::chrono_literals;

TEST(LiteThreadPoolTest, RejectsInvalidLimits) {
    EXPECT_THROW(LiteThreadPool(0), std::invalid_argument);
    EXPECT_THROW(LiteThreadPool(2, 0), std::invalid_argument);
    EXPECT_THROW(LiteThreadPool(1, 1, 0ms), std::invalid_argument);
}

TEST(LiteThreadPoolTest, ValuesVoidMoveOnlyAndExceptions) {
    LiteThreadPool pool(1);
    auto value = pool.Submit([p = std::make_unique<int>(42)] { return std::make_unique<int>(*p); });
    ASSERT_TRUE(value);
    EXPECT_EQ(42, *value->get());
    auto error = pool.Submit([] { throw std::runtime_error("test"); });
    ASSERT_TRUE(error);
    EXPECT_THROW(error->get(), std::runtime_error);
    int calls = 0;
    auto done = pool.Submit([&] { ++calls; });
    ASSERT_TRUE(done);
    done->get();
    EXPECT_EQ(1, calls);
}

TEST(LiteThreadPoolTest, ReusesWorkerAndReleasesAllThreadsBeforeRestart) {
    // A thread-local destructor observes actual thread exit, not just an empty queue.
    struct Exit {
        std::promise<void> exited;
        ~Exit() { exited.set_value(); }
    };
    LiteThreadPool pool(1, 4, 50ms);
    for (int i = 0; i < 5; ++i) {
        auto worker = pool.Submit([] {
            thread_local Exit exit;
            return std::make_pair(std::this_thread::get_id(), exit.exited.get_future());
        });
        ASSERT_TRUE(worker);
        auto [id, exited] = worker->get();
        auto again = pool.Submit([] { return std::this_thread::get_id(); });
        ASSERT_TRUE(again);
        EXPECT_EQ(id, again->get());
        ASSERT_EQ(std::future_status::ready, exited.wait_for(3s));
    }
}

TEST(LiteThreadPoolTest, BoundedConcurrencyRejectionAndDrain) {
    std::promise<void> release;
    auto gate = release.get_future().share();
    std::promise<void> started[2];
    LiteThreadPool pool(2, 1);
    std::future<std::thread::id> running[2];
    for (int i = 0; i < 2; ++i) {
        auto work = pool.Submit([&, i] {
            started[i].set_value();
            gate.wait_for(5s);
            return std::this_thread::get_id();
        });
        ASSERT_TRUE(work);
        running[i] = std::move(*work);
        ASSERT_EQ(std::future_status::ready, started[i].get_future().wait_for(2s));
    }
    auto queued = pool.Submit([] { return 7; });
    ASSERT_TRUE(queued);
    EXPECT_FALSE(pool.Submit([] { ADD_FAILURE(); }));
    EXPECT_EQ(std::future_status::timeout, queued->wait_for(0s));
    auto stop = std::async(std::launch::async, [&] { pool.Stop(); });
    EXPECT_EQ(std::future_status::timeout, stop.wait_for(20ms));
    release.set_value();
    stop.get();
    EXPECT_NE(running[0].get(), running[1].get());
    EXPECT_EQ(7, queued->get());
    pool.Stop();
    EXPECT_FALSE(pool.Submit([] {}));
}

TEST(LiteThreadPoolTest, DestructorFinishesAcceptedTasks) {
    std::vector<std::future<int>> results;
    {
        LiteThreadPool pool(3);
        for (int i = 0; i < 100; ++i) {
            auto result = pool.Submit([i] { return i; });
            ASSERT_TRUE(result);
            results.push_back(std::move(*result));
        }
    }
    for (int i = 0; i < 100; ++i) {
        EXPECT_EQ(i, results[i].get());
    }
}

TEST(LiteThreadPoolTest, RacingSubmissionsIdleRetirementAndConcurrentStop) {
    constexpr int kProducers = 6;
    constexpr int kCalls = 800;
    LiteThreadPool pool(4, 16, 1ms);
    std::vector<std::atomic<int>> calls(kProducers * kCalls);
    for (auto &count : calls) {
        count = 0;
    }
    std::atomic<int> halfway{0};
    std::vector<std::thread> producers;
    for (int i = 0; i < kProducers; ++i) {
        producers.emplace_back([&, i] {
            std::vector<std::optional<std::future<int>>> results;
            for (int j = 0; j < kCalls; ++j) {
                int key = i * kCalls + j;
                results.emplace_back(pool.Submit([&, key] {
                    ++calls[key];
                    return key;
                }));
                if (j == kCalls / 2) {
                    ++halfway;
                }
                if (j % 40 == 0) {
                    std::this_thread::sleep_for(1ms);
                }
            }
            for (int j = 0; j < kCalls; ++j) {
                if (results[j]) {
                    EXPECT_EQ(i * kCalls + j, results[j]->get());
                }
                EXPECT_EQ(results[j] ? 1 : 0, calls[i * kCalls + j]);
            }
        });
    }
    while (halfway < kProducers) {
        std::this_thread::yield();
    }
    std::thread other([&] { pool.Stop(); });
    pool.Stop();
    other.join();
    for (auto &producer : producers) {
        producer.join();
    }
    EXPECT_FALSE(pool.Submit([] {}));
}

} // namespace
} // namespace kv_cache_manager
