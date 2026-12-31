#include <atomic>
#include <chrono>
#include <condition_variable>
#include <future>
#include <mutex>
#include <numeric>
#include <system_error>
#include <thread>
#include <vector>

#include "src/master/common/unittest.h"
#include "src/master/service/service_request_executor.h"
#include "src/master/service/service_request_pools.h"

namespace kv_cache_manager {
namespace {

using namespace std::chrono_literals;
using Executor = ServiceRequestExecutor;
using Token = Executor::CompletionToken;
using Result = Executor::SubmitResult;
using Mode = Executor::ShutdownMode;

class Gate {
public:
    void Enter() {
        std::unique_lock<std::mutex> lock(mutex_);
        ++arrivals_;
        changed_.notify_all();
        EXPECT_TRUE(changed_.wait_for(lock, 5s, [&] { return open_; }));
    }

    bool WaitForArrivals(std::size_t count) {
        std::unique_lock<std::mutex> lock(mutex_);
        return changed_.wait_for(lock, 2s, [&] { return arrivals_ >= count; });
    }

    void Open() {
        std::lock_guard<std::mutex> lock(mutex_);
        open_ = true;
        changed_.notify_all();
    }

private:
    std::mutex mutex_;
    std::condition_variable changed_;
    std::size_t arrivals_ = 0;
    bool open_ = false;
};

Executor::Request MakeTask(std::function<void(Token)> run) {
    return {std::move(run), [](Token) { ADD_FAILURE() << "unexpected task discard"; }};
}

TEST(ServiceRequestExecutorTest, FastPathAllowlistAndSinglePoolFallback) {
    auto executor = std::make_shared<Executor>();
    ServiceRequestPools pools{executor};
    EXPECT_EQ(RequestPath::kNormal, pools.Get<proto::meta::GetCacheLocationRequest>().path);
    ASSERT_TRUE(executor->Init({1, 1, 1}, 8, 4));
    EXPECT_EQ(RequestPath::kFast, pools.Get<proto::meta::GetCacheLocationRequest>().path);
    EXPECT_EQ(RequestPath::kFast, pools.Get<proto::meta::GetCacheLocationLenRequest>().path);
    EXPECT_EQ(RequestPath::kFast, pools.Get<proto::meta::GetCacheMetaRequest>().path);
    struct NewRequest {};
    EXPECT_EQ(RequestPath::kNormal, pools.Get<NewRequest>().path);
}

TEST(ServiceRequestExecutorTest, SplitRequiresAReserveForEachEnabledQueue) {
    Executor executor;
    EXPECT_FALSE(executor.Init({0, 1, 1}, 1, 1));
    EXPECT_FALSE(executor.Init({1, 0, 1}, 1, 0));
    EXPECT_FALSE(executor.Init({1, 0, 0}, 1, 1));
    EXPECT_FALSE(executor.Init({1, 1, 1}, 1, 0));
    ASSERT_TRUE(executor.Init(1, 0));
    EXPECT_FALSE(executor.HasFastQueue());
    ASSERT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([](Token) {}), RequestPath::kFast));
    executor.Drain();
    EXPECT_EQ(1u, executor.GetSnapshot().queue_wait.count);
}

TEST(ServiceRequestExecutorTest, SharedWorkerRechecksFastBeforeEveryClaimAndKeepsFifo) {
    Gate normal, shared, fast;
    std::mutex order_mutex;
    std::vector<int> order;
    std::promise<void> done;
    Executor executor;
    ASSERT_TRUE(executor.Init({1, 1, 1}, 2, 2));
    ASSERT_TRUE(executor.HasFastQueue());
    const auto normal_id = executor.workers_[0].get_id();
    const auto fast_id = executor.workers_[1].get_id();
    const auto shared_id = executor.workers_[2].get_id();
    for (int i = 0; i < 2; ++i) {
        ASSERT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([&](Token) {
            const auto id = std::this_thread::get_id();
            EXPECT_NE(fast_id, id);
            (id == normal_id ? normal : shared).Enter();
        })));
    }
    ASSERT_TRUE(normal.WaitForArrivals(1));
    ASSERT_TRUE(shared.WaitForArrivals(1));
    ASSERT_EQ(Result::kAccepted,
              executor.TrySubmit(MakeTask([&](Token) {
                                     EXPECT_EQ(fast_id, std::this_thread::get_id());
                                     fast.Enter();
                                 }),
                                 RequestPath::kFast));
    ASSERT_TRUE(fast.WaitForArrivals(1));

    auto enqueue = [&](RequestPath path, int id) {
        return executor.TrySubmit(MakeTask([&, id](Token) {
                                      EXPECT_EQ(shared_id, std::this_thread::get_id());
                                      std::lock_guard<std::mutex> lock(order_mutex);
                                      order.push_back(id);
                                      if (order.size() == 4) {
                                          done.set_value();
                                      }
                                  }),
                                  path);
    };
    ASSERT_EQ(Result::kAccepted, enqueue(RequestPath::kNormal, 1));
    ASSERT_EQ(Result::kAccepted, enqueue(RequestPath::kNormal, 2));
    EXPECT_EQ(Result::kFull, executor.RejectIfUnavailable());
    EXPECT_FALSE(executor.RejectIfUnavailable(false, RequestPath::kFast));
    ASSERT_EQ(Result::kAccepted, enqueue(RequestPath::kFast, 3));
    ASSERT_EQ(Result::kAccepted, enqueue(RequestPath::kFast, 4));
    EXPECT_EQ(Result::kFull, enqueue(RequestPath::kFast, 5));
    EXPECT_EQ(2u, executor.GetSnapshot().running);
    EXPECT_EQ(1u, executor.GetSnapshot(RequestPath::kFast).running);

    executor.CloseAdmission(Mode::kDrain);
    shared.Open();
    EXPECT_EQ(std::future_status::ready, done.get_future().wait_for(2s));
    fast.Open();
    normal.Open();
    executor.Drain();
    executor.Join();
    EXPECT_EQ((std::vector<int>{3, 4, 1, 2}), order);
    const auto a = executor.TakeMetricsSnapshot();
    const auto b = executor.TakeMetricsSnapshot(RequestPath::kFast);
    EXPECT_EQ(4u, a.queue_wait.count);
    EXPECT_EQ(3u, b.queue_wait.count);
    EXPECT_EQ(1u, a.rejected);
    EXPECT_EQ(1u, b.rejected);
    EXPECT_EQ(2u, a.queue_length_max);
    EXPECT_EQ(2u, b.queue_length_max);
    EXPECT_EQ(0u, executor.TakeMetricsSnapshot(RequestPath::kFast).execution_time.count);
}

TEST(ServiceRequestExecutorTest, SharedWorkerOnlyClaimsDemandBeyondWaitingOwners) {
    for (auto path : {RequestPath::kFast, RequestPath::kNormal}) {
        const bool fast = path == RequestPath::kFast;
        const auto other = fast ? RequestPath::kNormal : RequestPath::kFast;
        Gate parked;
        Executor executor;
        ASSERT_TRUE(executor.Init({1, 1, 1}, 4, 4));
        const auto owner = executor.workers_[fast ? 1 : 0].get_id();
        const auto helper = executor.workers_[2].get_id();
        auto waiting = [&](RequestPath lane) {
            const auto until = std::chrono::steady_clock::now() + 2s;
            while (std::chrono::steady_clock::now() < until) {
                if (executor.GetSnapshot(lane).dedicated_waiters == 1) {
                    return true;
                }
                std::this_thread::yield();
            }
            return false;
        };

        // Park the other owner so that its next task runs on the shared worker.
        ASSERT_TRUE(waiting(other));
        ASSERT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([&](Token) { parked.Enter(); }), other));
        ASSERT_TRUE(parked.WaitForArrivals(1));
        for (int round = 0; round < 16; ++round) {
            ASSERT_TRUE(waiting(path));
            auto first = std::make_shared<Gate>();
            // Submit from the helper itself. It immediately reselects a queue
            // while the notified owner may still be waking up.
            auto submit = [&executor, first, helper, owner, path](Token) {
                EXPECT_EQ(helper, std::this_thread::get_id());
                auto task = MakeTask([first, owner](Token) {
                    EXPECT_EQ(owner, std::this_thread::get_id());
                    first->Enter();
                });
                EXPECT_EQ(Result::kAccepted, executor.TrySubmit(std::move(task), path));
            };
            ASSERT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask(submit), other));
            ASSERT_TRUE(first->WaitForArrivals(1));
            auto second = std::make_shared<std::promise<std::thread::id>>();
            auto claimed = second->get_future();
            ASSERT_EQ(
                Result::kAccepted,
                executor.TrySubmit(MakeTask([second](Token) { second->set_value(std::this_thread::get_id()); }), path));
            ASSERT_EQ(std::future_status::ready, claimed.wait_for(1s));
            EXPECT_EQ(helper, claimed.get());
            first->Open();
        }
        ASSERT_TRUE(waiting(path));
        parked.Open();
        executor.Drain();
    }
}

TEST(ServiceRequestExecutorTest, SharedSleeperHandlesAlternatingIsolatedSubmissions) {
    Gate dedicated, shared;
    Executor executor;
    ASSERT_TRUE(executor.Init({1, 1, 1}, 4, 4));
    const auto shared_id = executor.workers_[2].get_id();
    auto block = [&](Token) { (std::this_thread::get_id() == shared_id ? shared : dedicated).Enter(); };
    ASSERT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask(block)));
    ASSERT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask(block)));
    ASSERT_TRUE(shared.WaitForArrivals(1));
    ASSERT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask(block), RequestPath::kFast));
    ASSERT_TRUE(dedicated.WaitForArrivals(2));
    shared.Open();

    // A single notification must suffice even when the last shared worker is
    // transitioning from an empty FIFO to sleep on behalf of both queues.
    for (int i = 0; i != 512; ++i) {
        const auto path = i % 2 ? RequestPath::kFast : RequestPath::kNormal;
        auto done = std::make_shared<std::promise<std::thread::id>>();
        auto finished = done->get_future();
        ASSERT_EQ(Result::kAccepted,
                  executor.TrySubmit(MakeTask([done](Token) { done->set_value(std::this_thread::get_id()); }), path));
        ASSERT_EQ(std::future_status::ready, finished.wait_for(1s));
        EXPECT_EQ(shared_id, finished.get());
    }
    dedicated.Open();
    executor.Drain();
    EXPECT_EQ(258u, executor.GetSnapshot().queue_wait.count);
    EXPECT_EQ(257u, executor.GetSnapshot(RequestPath::kFast).queue_wait.count);
}

TEST(ServiceRequestExecutorTest, DualQueueCloseRacesWithSubmitAndConcurrentDrainers) {
    constexpr int kTasks = 512;
    for (auto mode : {Mode::kDrain, Mode::kDiscardPending}) {
        std::atomic<int> accepted{0}, executed{0}, discarded{0};
        Gate gate;
        Executor executor;
        ASSERT_TRUE(executor.Init({1, 1, 4}, kTasks, kTasks));
        ASSERT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([&](Token) { gate.Enter(); })));
        ASSERT_TRUE(gate.WaitForArrivals(1));
        std::vector<std::future<void>> drains;
        for (int i = 0; i < 3; ++i) {
            drains.push_back(std::async(std::launch::async, [&] { executor.Drain(); }));
        }
        std::promise<void> started;
        std::thread producers[2];
        for (int i = 0; i < 2; ++i) {
            producers[i] = std::thread([&, i] {
                const auto path = i ? RequestPath::kFast : RequestPath::kNormal;
                for (int j = 0; j < kTasks; ++j) {
                    auto result = executor.TrySubmit({[&](Token) { ++executed; }, [&](Token) { ++discarded; }}, path);
                    if (result == Result::kClosed) {
                        return;
                    }
                    EXPECT_EQ(Result::kAccepted, result);
                    if (++accepted == 16) {
                        started.set_value();
                    }
                }
            });
        }
        EXPECT_EQ(std::future_status::ready, started.get_future().wait_for(2s));
        executor.CloseAdmission(mode);
        gate.Open();
        for (auto &producer : producers) {
            producer.join();
        }
        for (auto &drain : drains) {
            EXPECT_EQ(std::future_status::ready, drain.wait_for(2s));
        }
        executor.Join();
        EXPECT_EQ(accepted.load(), executed + discarded);
        if (mode == Mode::kDrain) {
            EXPECT_EQ(0, discarded.load());
        }
        for (auto path : {RequestPath::kFast, RequestPath::kNormal}) {
            const auto state = executor.GetSnapshot(path);
            EXPECT_EQ(0u, state.queued + state.running + state.discarding + state.completion_tokens);
        }
    }
}

TEST(ServiceRequestExecutorTest, SlowFastTasksCannotOccupyTheNormalReserve) {
    Gate reads;
    std::promise<void> write;
    Executor executor;
    ASSERT_TRUE(executor.Init({1, 1, 2}, 2, 4));
    for (int i = 0; i < 4; ++i) {
        ASSERT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([&](Token) { reads.Enter(); }), RequestPath::kFast));
    }
    ASSERT_TRUE(reads.WaitForArrivals(3));
    ASSERT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([&](Token) { write.set_value(); })));
    EXPECT_EQ(std::future_status::ready, write.get_future().wait_for(2s));
    EXPECT_EQ(1u, executor.GetSnapshot(RequestPath::kFast).queued);
    reads.Open();
    executor.Drain();
}

TEST(ServiceRequestExecutorTest, DiscardClosesBothQueuesAtomicallyAndDrainIncludesBothLeases) {
    Gate blocked;
    Token normal_token, fast_token;
    Executor executor;
    ASSERT_TRUE(executor.Init({1, 1, 1}, 4, 4));
    for (auto path : {RequestPath::kNormal, RequestPath::kNormal, RequestPath::kFast}) {
        if (path == RequestPath::kFast) {
            ASSERT_TRUE(blocked.WaitForArrivals(2));
        }
        ASSERT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([&](Token) { blocked.Enter(); }), path));
    }
    ASSERT_TRUE(blocked.WaitForArrivals(3));
    for (auto path : {RequestPath::kNormal, RequestPath::kFast}) {
        ASSERT_EQ(Result::kAccepted,
                  executor.TrySubmit({[](Token) { ADD_FAILURE(); },
                                      [&, path](Token t) {
                                          EXPECT_EQ(Result::kClosed,
                                                    executor.RejectIfUnavailable(false, RequestPath::kFast));
                                          EXPECT_EQ(Result::kClosed, executor.RejectIfUnavailable());
                                          (path == RequestPath::kNormal ? normal_token : fast_token) = std::move(t);
                                      }},
                                     path));
    }
    executor.CloseAdmission();
    blocked.Open();
    executor.Join();
    for (auto path : {RequestPath::kNormal, RequestPath::kFast}) {
        const auto state = executor.GetSnapshot(path);
        EXPECT_EQ(1u, state.completion_tokens);
        EXPECT_EQ(0u, state.running);
        EXPECT_EQ(1u, state.discarded);
        EXPECT_EQ(2u, state.rejected);
    }
    auto draining = std::async(std::launch::async, [&] { executor.Drain(); });
    EXPECT_EQ(std::future_status::timeout, draining.wait_for(10ms));
    normal_token = {};
    EXPECT_EQ(std::future_status::timeout, draining.wait_for(10ms));
    fast_token = {};
    EXPECT_EQ(std::future_status::ready, draining.wait_for(2s));
}

TEST(ServiceRequestExecutorTest, FastStallAloneDoesNotForcePrimaryHandoff) {
    for (bool block_fast : {false, true}) {
        Gate gate;
        auto executor = std::make_shared<Executor>();
        ASSERT_TRUE(executor->Init({1, 1, 0}, 1, 1));
        ServiceRequestPools pools{executor};
        auto blocked = pools.Get(block_fast ? RequestPath::kFast : RequestPath::kNormal);
        auto other = pools.Get(block_fast ? RequestPath::kNormal : RequestPath::kFast);
        ASSERT_EQ(Result::kAccepted, blocked.TrySubmit(MakeTask([&](Token) { gate.Enter(); })));
        ASSERT_TRUE(gate.WaitForArrivals(1));
        EXPECT_FALSE(pools.PrimaryStalled(1ms));
        EXPECT_EQ(Result::kAccepted, blocked.TrySubmit(MakeTask([](Token) {})));
        for (int i = 0; i < 5; ++i) {
            auto done = std::make_shared<std::promise<void>>();
            ASSERT_EQ(Result::kAccepted, other.TrySubmit(MakeTask([done](Token) { done->set_value(); })));
            ASSERT_EQ(std::future_status::ready, done->get_future().wait_for(2s));
            std::this_thread::sleep_for(2ms);
        }
        EXPECT_EQ(5u, executor->GetSnapshot(other.path).queue_wait.count);
        EXPECT_TRUE(executor->IsStalled(1ms, blocked.path));
        EXPECT_EQ(!block_fast, pools.PrimaryStalled(1ms));
        gate.Open();
        executor->Drain();
        EXPECT_FALSE(pools.PrimaryStalled(1ms));
    }
}

TEST(ServiceRequestExecutorTest, SharedWorkersDoNotReduceFinalizerReserveOrHideNormalStall) {
    Gate gate;
    auto executor = std::make_shared<Executor>();
    ServiceRequestPools pools{executor};
    ASSERT_TRUE(executor->Init({1, 1, 2}, 1, 1));
    auto normal = pools.Get(RequestPath::kNormal);
    auto fast = pools.Get(RequestPath::kFast);
    for (int i = 1; i <= 3; ++i) {
        ASSERT_EQ(Result::kAccepted, normal.TrySubmit(MakeTask([&](Token) { gate.Enter(); })));
        ASSERT_TRUE(gate.WaitForArrivals(i));
    }
    ASSERT_EQ(Result::kAccepted, fast.TrySubmit(MakeTask([&](Token) { gate.Enter(); })));
    ASSERT_TRUE(gate.WaitForArrivals(4));
    const auto task = MakeTask([](Token) {});
    constexpr auto finish = Executor::Admission::kFinalizer;
    ASSERT_EQ(Result::kAccepted, fast.TrySubmit(task));
    EXPECT_EQ(Result::kFull, fast.TrySubmit(task, finish));
    ASSERT_EQ(Result::kAccepted, normal.TrySubmit(task));
    EXPECT_EQ(Result::kFull, normal.TrySubmit(task));
    for (int i = 0; i < 3; ++i) {
        EXPECT_FALSE(normal.RejectIfUnavailable(false, finish));
        EXPECT_EQ(Result::kAccepted, normal.TrySubmit(task, finish));
    }
    EXPECT_EQ(Result::kFull, normal.TrySubmit(task, finish));
    std::this_thread::sleep_for(5ms);
    EXPECT_TRUE(pools.PrimaryStalled(1ms));
    EXPECT_TRUE(executor->IsStalled(1ms, RequestPath::kFast));
    gate.Open();
    executor->Drain();
    EXPECT_FALSE(pools.PrimaryStalled(1ms));
    EXPECT_FALSE(executor->IsStalled(1ms, RequestPath::kFast));
}

TEST(ServiceRequestExecutorTest, StallRequiresBlockedWorkersAndPendingDemand) {
    Gate gate;
    Executor executor;
    EXPECT_FALSE(executor.IsStalled(1ms));
    ASSERT_TRUE(executor.Init(2, 1));
    EXPECT_FALSE(executor.IsStalled(1ms));
    for (std::size_t i = 0; i < 2; ++i) {
        ASSERT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([&](Token) { gate.Enter(); })));
        ASSERT_TRUE(gate.WaitForArrivals(i + 1));
    }
    std::this_thread::sleep_for(10ms);
    EXPECT_FALSE(executor.IsStalled(1ms));
    ASSERT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([](Token) {})));
    EXPECT_FALSE(executor.IsStalled(1h));
    std::this_thread::sleep_for(10ms);
    executor.TakeMetricsSnapshot();
    EXPECT_TRUE(executor.IsStalled(1ms));
    EXPECT_FALSE(executor.IsStalled(0ms));
    executor.CloseAdmission(Mode::kDrain);
    EXPECT_FALSE(executor.IsStalled(1ms));
    gate.Open();
    executor.Drain();
}

TEST(ServiceRequestExecutorTest, DequeueProgressRestartsStallTimeoutEvenWithOldBacklog) {
    Gate first;
    Executor executor;
    ASSERT_TRUE(executor.Init(1, 0));
    ASSERT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([&](Token) { first.Enter(); })));
    ASSERT_TRUE(first.WaitForArrivals(1));
    ASSERT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([&](Token) { EXPECT_FALSE(executor.IsStalled(100ms)); })));
    ASSERT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([](Token) {})));
    std::this_thread::sleep_for(110ms);
    EXPECT_TRUE(executor.IsStalled(100ms));
    first.Open();
    executor.Drain();
    EXPECT_FALSE(executor.IsStalled(1ms));
}

TEST(ServiceRequestExecutorTest, EarlyRejectionCountsOnceAndDoesNotReserveQueueSlots) {
    Gate gate;
    Executor executor;
    ASSERT_TRUE(executor.Init(1, 1));
    EXPECT_FALSE(executor.RejectIfUnavailable());
    EXPECT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([&](Token) { gate.Enter(); })));
    EXPECT_TRUE(gate.WaitForArrivals(1));
    EXPECT_FALSE(executor.RejectIfUnavailable());
    EXPECT_FALSE(executor.RejectIfUnavailable());
    EXPECT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([](Token) {})));
    EXPECT_EQ(Result::kFull, executor.RejectIfUnavailable());
    EXPECT_EQ(1u, executor.GetSnapshot().rejected);
    executor.CloseAdmission(Mode::kDrain);
    EXPECT_EQ(Result::kClosed, executor.RejectIfUnavailable());
    EXPECT_EQ(2u, executor.GetSnapshot().rejected);
    gate.Open();
    executor.Drain();
}

TEST(ServiceRequestExecutorTest, FinalizerReserveIsBoundedEvenAfterSuccessfulPreflight) {
    Gate gate;
    Executor executor;
    ASSERT_TRUE(executor.Init(2, 1));
    for (int i = 1; i <= 2; ++i) {
        ASSERT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([&](Token) { gate.Enter(); })));
        ASSERT_TRUE(gate.WaitForArrivals(i));
    }
    const auto task = MakeTask([](Token) {});
    constexpr auto finalizer = Executor::Admission::kFinalizer;
    EXPECT_EQ(Result::kAccepted, executor.TrySubmit(task));
    EXPECT_EQ(Result::kFull, executor.TrySubmit(task));
    EXPECT_FALSE(executor.RejectIfUnavailable(false, RequestPath::kNormal, finalizer));
    EXPECT_EQ(Result::kAccepted, executor.TrySubmit(task, RequestPath::kNormal, finalizer));
    EXPECT_EQ(Result::kAccepted, executor.TrySubmit(task, RequestPath::kNormal, finalizer));
    EXPECT_EQ(Result::kFull, executor.TrySubmit(task, RequestPath::kNormal, finalizer));
    EXPECT_EQ(3u, executor.GetSnapshot().queued);
    executor.CloseAdmission(Mode::kDrain);
    EXPECT_EQ(Result::kClosed, executor.TrySubmit(task, RequestPath::kNormal, finalizer));
    gate.Open();
    executor.Drain();
}

TEST(ServiceRequestExecutorTest, QueueWaitEndsWhenWorkerClaimsTask) {
    Gate gate;
    Executor executor;
    ASSERT_TRUE(executor.Init(1));
    EXPECT_EQ(0u, executor.GetSnapshot().queue_wait.count);
    EXPECT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([&](Token) { gate.Enter(); })));
    EXPECT_TRUE(gate.WaitForArrivals(1));
    const auto first = executor.GetSnapshot().queue_wait;
    EXPECT_EQ(1u, first.count);
    for (int i = 0; i < 2; ++i) {
        EXPECT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([](Token) {})));
    }
    std::this_thread::sleep_for(20ms);
    const auto blocked = executor.GetSnapshot().queue_wait;
    // The running task's business time and tasks not yet claimed add no samples.
    EXPECT_EQ(first.count, blocked.count);
    EXPECT_EQ(first.sum_us, blocked.sum_us);
    EXPECT_EQ(first.buckets, blocked.buckets);
    executor.CloseAdmission(Mode::kDrain);
    gate.Open();
    executor.Drain();
    const auto done = executor.GetSnapshot().queue_wait;
    EXPECT_EQ(3u, done.count);
    EXPECT_GE(done.sum_us - first.sum_us, 40000u);
    EXPECT_EQ(done.count, std::accumulate(done.buckets.begin(), done.buckets.end(), uint64_t{0}));
    for (std::size_t i = 0; i < Executor::kQueueWaitBoundsUs.size(); ++i) {
        if (Executor::kQueueWaitBoundsUs[i] <= 10000) {
            EXPECT_EQ(first.buckets[i], done.buckets[i]);
        }
    }
}

TEST(ServiceRequestExecutorTest, ReportingWindowsMeasureWaitExecutionAndQueueDepth) {
    Gate gate;
    Executor executor;
    ASSERT_TRUE(executor.Init(1, 1));
    EXPECT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([&](Token) { gate.Enter(); })));
    EXPECT_TRUE(gate.WaitForArrivals(1));
    executor.TakeMetricsSnapshot(); // A running task completes in the next window.
    EXPECT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([](Token) {})));
    EXPECT_EQ(Result::kFull, executor.TrySubmit(MakeTask([](Token) {})));
    std::this_thread::sleep_for(20ms);
    const auto busy = executor.TakeMetricsSnapshot();
    EXPECT_EQ(1u, busy.queue_length_max);
    EXPECT_GT(busy.queue_length_avg, 0.0);
    EXPECT_LE(busy.queue_length_avg, 1.0);
    EXPECT_EQ(0u, busy.wait_time.count);
    EXPECT_EQ(0u, busy.execution_time.count);
    gate.Open();
    executor.CloseAdmission(Mode::kDrain);
    executor.Drain();
    const auto done = executor.TakeMetricsSnapshot();
    EXPECT_EQ(1u, done.wait_time.count);
    EXPECT_GE(done.wait_time.max_us, 20000u);
    EXPECT_DOUBLE_EQ(done.wait_time.max_us, done.wait_time.AvgUs());
    EXPECT_EQ(2u, done.execution_time.count);
    EXPECT_GE(done.execution_time.max_us, 20000u);
    EXPECT_GE(done.execution_time.max_us, done.execution_time.AvgUs());
    EXPECT_DOUBLE_EQ(static_cast<double>(done.execution_time.sum_us) / 2, done.execution_time.AvgUs());
    EXPECT_EQ(1u, done.rejected);
    EXPECT_EQ(2u, done.queue_wait.count);
    const auto idle = executor.TakeMetricsSnapshot();
    EXPECT_EQ(0u, idle.wait_time.count);
    EXPECT_EQ(0u, idle.execution_time.count);
    EXPECT_EQ(0u, idle.wait_time.max_us);
    EXPECT_DOUBLE_EQ(0, idle.wait_time.AvgUs());
    EXPECT_EQ(0u, idle.queue_length_max);
    EXPECT_DOUBLE_EQ(0, idle.queue_length_avg);
    EXPECT_EQ(done.queue_wait.count, idle.queue_wait.count);
    EXPECT_EQ(done.queue_wait.sum_us, idle.queue_wait.sum_us);
}

TEST(ServiceRequestExecutorTest, ExplicitZeroCapacityAcceptsMoreThanDefault) {
    Gate gate;
    Executor executor;
    ASSERT_TRUE(executor.Init(1, 0));
    EXPECT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([&](Token) { gate.Enter(); })));
    EXPECT_TRUE(gate.WaitForArrivals(1));
    for (size_t i = 0; i < 2049; ++i) {
        EXPECT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([](Token) {})));
    }
    EXPECT_EQ(2049u, executor.GetSnapshot().queued);
    executor.CloseAdmission(Mode::kDrain);
    gate.Open();
    executor.Drain();
}

TEST(ServiceRequestExecutorTest, InvalidRequestsAndWorkerCountsFailBeforeAdmission) {
    Executor executor;
    ASSERT_TRUE(executor.Init(1));
    EXPECT_EQ(Result::kInvalid, executor.TrySubmit({}));
    EXPECT_EQ(Result::kInvalid, executor.TrySubmit({[](Token) {}, {}}));
    EXPECT_EQ(0u, executor.GetSnapshot().queued);
    EXPECT_EQ(0u, executor.GetSnapshot().completion_tokens);
}

TEST(ServiceRequestExecutorTest, WorkersShareQueueAndBoundBusinessConcurrency) {
    Gate gate;
    Executor executor;
    ASSERT_TRUE(executor.Init(2));
    const auto caller = std::this_thread::get_id();
    std::atomic<std::size_t> active{0};
    std::atomic<std::size_t> maximum_active{0};
    std::atomic<std::size_t> completed{0};
    auto run = [&](bool block) {
        EXPECT_NE(caller, std::this_thread::get_id());
        const auto current = ++active;
        auto maximum = maximum_active.load();
        while (maximum < current && !maximum_active.compare_exchange_weak(maximum, current)) {}
        if (block) {
            gate.Enter();
        }
        --active;
        ++completed;
    };

    for (std::size_t i = 0; i < 2; ++i) {
        EXPECT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([&](Token) { run(true); })));
    }
    EXPECT_TRUE(gate.WaitForArrivals(2));
    for (std::size_t i = 0; i < 32; ++i) {
        EXPECT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([&](Token) { run(false); })));
    }
    EXPECT_EQ(2u, executor.GetSnapshot().running);
    EXPECT_EQ(32u, executor.GetSnapshot().queued);
    executor.CloseAdmission(Mode::kDrain);
    gate.Open();
    executor.Drain();
    executor.Join();
    EXPECT_EQ(34u, completed.load());
    EXPECT_EQ(2u, maximum_active.load());
}

TEST(ServiceRequestExecutorTest, IdleWorkerDrainsAllWaitingTasksWhileAnotherIsBlocked) {
    Gate gate;
    Executor executor;
    ASSERT_TRUE(executor.Init(2));
    EXPECT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([&](Token) { gate.Enter(); })));
    EXPECT_TRUE(gate.WaitForArrivals(1));
    constexpr std::size_t kPending = 32;
    std::atomic<std::size_t> completed{0};
    std::promise<void> pending_done;
    for (std::size_t i = 0; i < kPending; ++i) {
        EXPECT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([&](Token) {
            if (++completed == kPending) {
                pending_done.set_value();
            }
        })));
    }
    // A fixed per-worker assignment would leave work behind the blocked worker.
    EXPECT_EQ(std::future_status::ready, pending_done.get_future().wait_for(2s));
    executor.CloseAdmission(Mode::kDrain);
    gate.Open();
    executor.Drain();
    executor.Join();
    EXPECT_EQ(kPending, completed.load());
}

TEST(ServiceRequestExecutorTest, DefaultCapacityIs2048AndDrainPreservesFifo) {
    Gate gate;
    Executor executor;
    ASSERT_TRUE(executor.Init(1));
    std::vector<std::size_t> order;
    EXPECT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([&](Token) { gate.Enter(); })));
    EXPECT_TRUE(gate.WaitForArrivals(1));

    constexpr std::size_t kPending = 2048;
    for (std::size_t i = 0; i < kPending; ++i) {
        EXPECT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([&, i](Token) { order.push_back(i); })));
    }
    EXPECT_EQ(kPending, executor.GetSnapshot().queued);
    EXPECT_EQ(0u, executor.GetSnapshot().rejected);
    EXPECT_EQ(Result::kFull, executor.TrySubmit(MakeTask([](Token) { ADD_FAILURE() << "overflow request ran"; })));
    executor.CloseAdmission(Mode::kDrain);
    // Repeating close must not change the already selected drain policy.
    executor.CloseAdmission();
    gate.Open();
    executor.Drain();
    executor.Join();
    ASSERT_EQ(kPending, order.size());
    for (std::size_t i = 0; i < kPending; ++i) {
        EXPECT_EQ(i, order[i]);
    }
    EXPECT_EQ(0u, executor.GetSnapshot().discarded);
}

TEST(ServiceRequestExecutorTest, PositiveCapacityCountsOnlyWaitingTasks) {
    Gate gate;
    Executor executor;
    ASSERT_TRUE(executor.Init(1, 2));
    std::atomic<std::size_t> completed{0};
    EXPECT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([&](Token) { gate.Enter(); })));
    EXPECT_TRUE(gate.WaitForArrivals(1));
    for (std::size_t i = 0; i < 2; ++i) {
        EXPECT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([&](Token) { ++completed; })));
    }
    const Executor::Request rejected = {[](Token) { ADD_FAILURE() << "rejected task ran"; },
                                        [](Token) { ADD_FAILURE() << "rejected task was discarded"; }};
    EXPECT_EQ(Result::kFull, executor.TrySubmit(rejected));
    EXPECT_EQ(2u, executor.GetSnapshot().queued);
    EXPECT_EQ(1u, executor.GetSnapshot().running);
    executor.CloseAdmission(Mode::kDrain);
    EXPECT_EQ(Result::kClosed, executor.TrySubmit(rejected));
    gate.Open();
    executor.Drain();
    executor.Join();
    EXPECT_EQ(2u, completed.load());
    EXPECT_EQ(2u, executor.GetSnapshot().rejected);
    EXPECT_EQ(3u, executor.GetSnapshot().queue_wait.count);
}

TEST(ServiceRequestExecutorTest, DefaultCloseDiscardsPendingOutsideQueueMutex) {
    Gate gate;
    Executor executor;
    ASSERT_TRUE(executor.Init(1));
    std::atomic<std::size_t> running_completed{0};
    std::size_t discarded = 0;
    const auto coordinator = std::this_thread::get_id();
    EXPECT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([&](Token) {
        gate.Enter();
        ++running_completed;
    })));
    EXPECT_TRUE(gate.WaitForArrivals(1));
    for (std::size_t i = 0; i < 8; ++i) {
        EXPECT_EQ(Result::kAccepted,
                  executor.TrySubmit({[](Token) { ADD_FAILURE() << "pending task ran after discard"; },
                                      [&](Token) {
                                          EXPECT_EQ(coordinator, std::this_thread::get_id());
                                          EXPECT_EQ(0u, executor.GetSnapshot().queued);
                                          // Reentrant read/submit/close must not hold the queue mutex.
                                          EXPECT_EQ(Result::kClosed, executor.TrySubmit(MakeTask([](Token) {})));
                                          executor.CloseAdmission(Mode::kDrain);
                                          ++discarded;
                                      }}));
    }
    executor.CloseAdmission();
    executor.CloseAdmission();
    EXPECT_EQ(8u, discarded);
    EXPECT_EQ(8u, executor.GetSnapshot().discarded);
    EXPECT_EQ(1u, executor.GetSnapshot().queue_wait.count);
    EXPECT_EQ(0u, executor.GetSnapshot().discarding);
    EXPECT_EQ(0u, running_completed.load());
    gate.Open();
    executor.Drain();
    executor.Join();
    executor.Join();
    EXPECT_EQ(1u, running_completed.load());
}

TEST(ServiceRequestExecutorTest, DrainWaitsForLastExternalCompletionToken) {
    Token retained;
    std::promise<void> callback_done;
    Executor executor;
    ASSERT_TRUE(executor.Init(1));
    EXPECT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([&](Token token) {
        retained = std::move(token);
        callback_done.set_value();
    })));
    EXPECT_EQ(std::future_status::ready, callback_done.get_future().wait_for(2s));
    executor.CloseAdmission(Mode::kDrain);
    executor.Join();
    EXPECT_EQ(0u, executor.GetSnapshot().running);
    EXPECT_EQ(1u, executor.GetSnapshot().completion_tokens);

    auto copy = retained;
    auto draining = std::async(std::launch::async, [&] { executor.Drain(); });
    EXPECT_EQ(std::future_status::timeout, draining.wait_for(20ms));
    retained = {};
    EXPECT_EQ(std::future_status::timeout, draining.wait_for(20ms));
    copy = {};
    EXPECT_EQ(std::future_status::ready, draining.wait_for(2s));
    EXPECT_EQ(0u, executor.GetSnapshot().completion_tokens);
}

TEST(ServiceRequestExecutorTest, DiscardedHttpCompletionCanOutliveDiscardCallback) {
    Gate gate;
    Token retained;
    Executor executor;
    ASSERT_TRUE(executor.Init(1));
    EXPECT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([&](Token) { gate.Enter(); })));
    EXPECT_TRUE(gate.WaitForArrivals(1));
    EXPECT_EQ(Result::kAccepted,
              executor.TrySubmit({[](Token) { ADD_FAILURE() << "discarded task ran"; },
                                  [&](Token token) { retained = std::move(token); }}));
    executor.CloseAdmission();
    gate.Open();
    executor.Join();
    EXPECT_EQ(0u, executor.GetSnapshot().discarding);
    EXPECT_EQ(1u, executor.GetSnapshot().completion_tokens);
    auto draining = std::async(std::launch::async, [&] { executor.Drain(); });
    EXPECT_EQ(std::future_status::timeout, draining.wait_for(20ms));
    retained = {};
    EXPECT_EQ(std::future_status::ready, draining.wait_for(2s));
}

TEST(ServiceRequestExecutorTest, ConcurrentCloseAndDequeueChooseExactlyOneCallback) {
    constexpr std::size_t kTasks = 64;
    for (std::size_t round = 0; round < 16; ++round) {
        Gate gate;
        std::vector<std::atomic<std::size_t>> visits(kTasks);
        for (auto &visit : visits) {
            visit.store(0);
        }
        Executor executor;
        ASSERT_TRUE(executor.Init(2));
        for (std::size_t i = 0; i < 2; ++i) {
            EXPECT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([&](Token) { gate.Enter(); })));
        }
        EXPECT_TRUE(gate.WaitForArrivals(2));
        for (std::size_t i = 0; i < kTasks; ++i) {
            EXPECT_EQ(Result::kAccepted,
                      executor.TrySubmit({[&, i](Token) { ++visits[i]; }, [&, i](Token) { ++visits[i]; }}));
        }
        std::promise<void> start;
        auto ready = start.get_future().share();
        std::thread closer([&] {
            ready.wait();
            executor.CloseAdmission();
        });
        std::thread opener([&] {
            ready.wait();
            gate.Open();
        });
        start.set_value();
        closer.join();
        opener.join();
        executor.Drain();
        executor.Join();
        const auto snapshot = executor.GetSnapshot();
        EXPECT_EQ(kTasks + 2, snapshot.queue_wait.count + snapshot.discarded);
        EXPECT_EQ(snapshot.queue_wait.count,
                  std::accumulate(snapshot.queue_wait.buckets.begin(), snapshot.queue_wait.buckets.end(), uint64_t{0}));
        for (const auto &visit : visits) {
            EXPECT_EQ(1u, visit.load()) << "round=" << round;
        }
    }
}

TEST(ServiceRequestExecutorTest, DrainIncludesInProgressDiscardCallback) {
    Gate running_gate;
    Gate discard_gate;
    Executor executor;
    ASSERT_TRUE(executor.Init(1));
    EXPECT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([&](Token) { running_gate.Enter(); })));
    EXPECT_TRUE(running_gate.WaitForArrivals(1));
    EXPECT_EQ(Result::kAccepted,
              executor.TrySubmit({[](Token) { ADD_FAILURE() << "discarded task ran"; },
                                  [&](Token token) {
                                      token = {};
                                      discard_gate.Enter();
                                  }}));
    std::thread closer([&] { executor.CloseAdmission(); });
    EXPECT_TRUE(discard_gate.WaitForArrivals(1));
    running_gate.Open();
    executor.Join();
    EXPECT_EQ(0u, executor.GetSnapshot().completion_tokens);
    EXPECT_EQ(1u, executor.GetSnapshot().discarding);
    auto draining = std::async(std::launch::async, [&] { executor.Drain(); });
    EXPECT_EQ(std::future_status::timeout, draining.wait_for(20ms));
    discard_gate.Open();
    closer.join();
    EXPECT_EQ(std::future_status::ready, draining.wait_for(2s));
}

TEST(ServiceRequestExecutorTest, ThreadCreationFailureReturnsFalseAndCanBeDestroyed) {
    std::size_t creation_attempts = 0;
    std::atomic<bool> first_worker_exited{false};
    Executor executor;
    // Hooking pthread_create with cpp_stub requires making its code pages writable at runtime.
    // That hook failed on ARM Linux, so inject the thread creation error through the factory.
    const auto start_worker = [&](std::function<void()> run) {
        if (++creation_attempts == 2) {
            throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again));
        }
        return std::thread([run = std::move(run), &first_worker_exited] {
            run();
            first_worker_exited = true;
        });
    };
    EXPECT_FALSE(executor.InitWithThreadFactory(2, 1, start_worker));
    EXPECT_EQ(2u, creation_attempts);
    EXPECT_TRUE(first_worker_exited.load());
    EXPECT_EQ(Result::kClosed, executor.RejectIfUnavailable());
    EXPECT_EQ(0u, executor.GetSnapshot().running);
    executor.Drain();
    executor.Join();
}

TEST(ServiceRequestExecutorTest, UninitializedAndInvalidInitializationUseReturnValues) {
    Executor executor;
    EXPECT_EQ(Result::kClosed, executor.RejectIfUnavailable());
    EXPECT_EQ(Result::kClosed, executor.TrySubmit(MakeTask([](Token) {})));
    EXPECT_FALSE(executor.Init(0));
    EXPECT_EQ(0u, executor.GetSnapshot().running);
    executor.CloseAdmission();
    executor.Drain();
    executor.Join();
    ASSERT_TRUE(executor.Init(1));
    EXPECT_FALSE(executor.Init(1));
    EXPECT_EQ(Result::kAccepted, executor.TrySubmit(MakeTask([](Token) {})));
    executor.CloseAdmission(Mode::kDrain);
    executor.Drain();
}

TEST(ServiceRequestExecutorTest, ConcurrentSubmitAndDrainWithDeferredTokensNeverMissesWakeup) {
    for (int round = 0; round < 20; ++round) {
        Executor executor;
        ASSERT_TRUE(executor.Init(4, 256));
        std::atomic<int> executed{0};
        std::mutex tokens_mutex;
        std::vector<Token> deferred_tokens;
        std::vector<std::thread> producers;
        for (int p = 0; p < 4; ++p) {
            producers.emplace_back([&] {
                for (int i = 0; i < 40; ++i) {
                    const bool defer = (i & 7) == 0;
                    const auto result = executor.TrySubmit(MakeTask([&, defer](Token token) {
                        executed.fetch_add(1, std::memory_order_relaxed);
                        if (defer) {
                            std::lock_guard<std::mutex> lock(tokens_mutex);
                            deferred_tokens.push_back(std::move(token));
                        }
                    }));
                    EXPECT_EQ(Result::kAccepted, result);
                }
            });
        }
        for (auto &producer : producers) {
            producer.join();
        }
        executor.CloseAdmission(Mode::kDrain);
        auto draining = std::async(std::launch::async, [&] { executor.Drain(); });
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        bool drained = false;
        while (std::chrono::steady_clock::now() < deadline) {
            {
                std::lock_guard<std::mutex> lock(tokens_mutex);
                deferred_tokens.clear();
            }
            if (draining.wait_for(2ms) == std::future_status::ready) {
                drained = true;
                break;
            }
        }
        ASSERT_TRUE(drained);
        draining.get();
        executor.Join();
        EXPECT_EQ(160, executed.load());
        EXPECT_EQ(0u, executor.GetSnapshot().completion_tokens);
        EXPECT_EQ(0u, executor.GetSnapshot().running);
    }
}

} // namespace
} // namespace kv_cache_manager
