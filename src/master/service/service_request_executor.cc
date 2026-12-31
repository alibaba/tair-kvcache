#include "src/master/service/service_request_executor.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <system_error>
#include <utility>

#include "src/master/common/logger.h"

namespace kv_cache_manager {

struct ServiceRequestExecutor::State {
    struct Entry {
        Request task;
        CompletionToken completion;
        std::chrono::steady_clock::time_point enqueued_at;
    };

    using Clock = std::chrono::steady_clock;

    struct Waiters {
        std::condition_variable ready;
        std::size_t count = 0;
    };

    struct Lane {
        Lane(std::size_t reserve, std::size_t capacity, std::size_t finalizers)
            : dedicated(reserve), queue_capacity(capacity), finalizer_slots(finalizers) {}

        std::optional<SubmitResult> RejectIfUnavailable(bool closed, bool over_protocol_limit, Admission admission) {
            if (closed) {
                ++rejected;
                return SubmitResult::kClosed;
            }
            const bool full = queue_capacity && queue.size() >= queue_capacity &&
                              (admission == Admission::kRegular || queue.size() - queue_capacity >= finalizer_slots);
            if (over_protocol_limit || full) {
                ++rejected;
                return SubmitResult::kFull;
            }
            return std::nullopt;
        }

        void AccumulateQueueDepth(Clock::time_point now) {
            queue_area_us += static_cast<long double>(queue.size()) *
                             std::chrono::duration<double, std::micro>(now - depth_updated_at).count();
            depth_updated_at = now;
        }

        Snapshot SnapshotLocked(Clock::time_point now) {
            AccumulateQueueDepth(now);
            Snapshot snapshot;
            snapshot.queued = queue.size();
            snapshot.running = running;
            snapshot.dedicated_waiters = waiters.count;
            snapshot.discarding = discarding;
            snapshot.completion_tokens = completion_tokens.load(std::memory_order_acquire);
            snapshot.rejected = rejected;
            snapshot.discarded = discarded;
            snapshot.queue_wait = queue_wait;
            snapshot.queue_length_max = queue_length_max;
            const auto elapsed_us = std::chrono::duration<double, std::micro>(now - window_started_at).count();
            snapshot.queue_length_avg = elapsed_us > 0 ? queue_area_us / elapsed_us : queue.size();
            snapshot.wait_time = wait_time;
            snapshot.execution_time = execution_time;
            return snapshot;
        }

        bool IsDrained() const {
            return queue.empty() && running == 0 && discarding == 0 && completion_tokens.load() == 0;
        }

        void Claim(Entry &entry, Clock::time_point started_at) {
            last_dequeue = started_at;
            AccumulateQueueDepth(started_at);
            entry = std::move(queue.front());
            queue.pop_front();
            if (queue.size() <= waiters.count && ready) {
                ready = false;
            }
            ++running;
            const auto wait_us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(started_at - entry.enqueued_at).count());
            const auto bucket = std::lower_bound(kQueueWaitBoundsUs.begin(), kQueueWaitBoundsUs.end(), wait_us) -
                                kQueueWaitBoundsUs.begin();
            // Reuse the dequeue lock for three integer updates. No metric
            // lookup, allocation or per-request reporting on this path.
            ++queue_wait.count;
            queue_wait.sum_us += wait_us;
            ++queue_wait.buckets[bucket];
            ++wait_time.count;
            wait_time.sum_us += wait_us;
            wait_time.max_us = std::max(wait_time.max_us, wait_us);
        }

        void ClosePending(std::deque<Entry> &pending) {
            AccumulateQueueDepth(Clock::now());
            pending.swap(queue);
            ready = false;
            discarding += pending.size();
            discarded += pending.size();
        }

        std::mutex mutex;
        // Each notified dedicated waiter covers one queued task. Publish only
        // excess demand, so busy shared workers do not race a waking owner.
        // Joining the wait set requires an empty queue. Leaving it and
        // dequeuing happen under the same lock.
        std::atomic<bool> ready{false};
        Waiters waiters;
        std::deque<Entry> queue;
        const std::size_t dedicated;
        const std::size_t queue_capacity;
        const std::size_t finalizer_slots;
        Clock::time_point last_dequeue{};
        std::size_t running = 0;
        std::size_t dedicated_running = 0;
        std::size_t discarding = 0;
        std::atomic<std::size_t> completion_tokens{0};
        std::size_t rejected = 0;
        std::size_t discarded = 0;
        QueueWaitStats queue_wait;
        Snapshot::TimingStats wait_time;
        Snapshot::TimingStats execution_time;
        std::size_t queue_length_max = 0;
        long double queue_area_us = 0;
        Clock::time_point window_started_at = Clock::now();
        Clock::time_point depth_updated_at = window_started_at;
    };

    State(Workers workers, std::size_t normal_capacity, std::size_t fast_capacity)
        : normal(workers.normal, normal_capacity, workers.normal + workers.shared)
        , fast(workers.fast, fast_capacity, 0) {}

    Lane &Get(RequestPath path) { return path == RequestPath::kFast && fast.queue_capacity ? fast : normal; }

    bool HasWork() const { return fast.ready || normal.ready; }

    void WakeShared(bool all = false) {
        if (shared_waiters == 0) {
            return;
        }
        // A waiter registers before testing ready; a producer publishes ready
        // before reading shared_waiters. Sequential consistency closes the
        // store/load race. Synchronize with a waiter entering wait() after
        // dropping the queue lock. Never hold this mutex when claiming work.
        std::lock_guard<std::mutex> lock(sleep_mutex);
        if (all) {
            shared_ready.notify_all();
        } else {
            shared_ready.notify_one();
        }
    }

    Lane *Take(Role role, Entry &entry, Clock::time_point &started_at) {
        const bool shared = role == Role::kShared;
        for (;;) {
            if (shared && !HasWork()) {
                std::unique_lock<std::mutex> sleep_lock(sleep_mutex);
                ++shared_waiters;
                shared_ready.wait(sleep_lock, [&] { return closed || HasWork(); });
                --shared_waiters;
                if (closed && !HasWork()) {
                    return nullptr;
                }
            }

            Lane &lane = role == Role::kFast || (shared && fast.ready) ? fast : normal;
            std::unique_lock<std::mutex> lock(lane.mutex);
            if (!shared) {
                if (!closed && lane.queue.empty()) {
                    ++lane.waiters.count;
                    lane.waiters.ready.wait(lock, [&] { return closed || !lane.queue.empty(); });
                    --lane.waiters.count;
                }
                if (lane.queue.empty()) {
                    return nullptr;
                }
            } else if (!lane.ready || (&lane == &normal && fast.ready)) {
                // Another worker won the race, or fast work arrived while
                // acquiring normal.mutex. This last check is the priority
                // decision point; never take both queue locks to claim.
                continue;
            }
            started_at = Clock::now();
            lane.Claim(entry, started_at);
            lane.dedicated_running += !shared;
            return &lane;
        }
    }

    void NotifyDrain() {
        if (drain_waiters != 0) {
            std::lock_guard<std::mutex> lock(drain_mutex);
            changed.notify_all();
        }
    }

    void Discard(Lane &lane, std::deque<Entry> &pending) {
        while (!pending.empty()) {
            {
                auto entry = std::move(pending.front());
                pending.pop_front();
                entry.task.on_discard(std::move(entry.completion));
            }
            {
                std::lock_guard<std::mutex> lock(lane.mutex);
                --lane.discarding;
            }
            NotifyDrain();
        }
    }

    Lane normal;
    Lane fast;
    std::mutex sleep_mutex;
    std::condition_variable shared_ready;
    std::atomic<std::size_t> shared_waiters{0};
    std::atomic<bool> closed{false};

    std::mutex drain_mutex;
    std::condition_variable changed;
    std::atomic<std::size_t> drain_waiters{0};
};

struct ServiceRequestExecutor::CompletionLease {
    CompletionLease(std::shared_ptr<State> state, State::Lane &lane) : state(std::move(state)), lane(lane) {}

    ~CompletionLease() {
        if (accepted && lane.completion_tokens.fetch_sub(1) == 1) {
            state->NotifyDrain();
        }
    }

    std::shared_ptr<State> state;
    State::Lane &lane;
    bool accepted = false;
};

bool ServiceRequestExecutor::Init(std::size_t worker_count, std::size_t queue_capacity) {
    return Init({worker_count, 0, 0}, queue_capacity, 0);
}

bool ServiceRequestExecutor::Init(Workers workers, std::size_t normal_capacity, std::size_t fast_capacity) {
    return Start(
        workers, normal_capacity, fast_capacity, [](std::function<void()> run) { return std::thread(std::move(run)); });
}

bool ServiceRequestExecutor::HasFastQueue() const { return state_ && state_->fast.queue_capacity != 0; }

bool ServiceRequestExecutor::InitWithThreadFactory(std::size_t worker_count,
                                                   std::size_t queue_capacity,
                                                   const ThreadFactory &start_worker) {
    return Start({worker_count, 0, 0}, queue_capacity, 0, start_worker);
}

bool ServiceRequestExecutor::Start(Workers workers,
                                   std::size_t normal_capacity,
                                   std::size_t fast_capacity,
                                   const ThreadFactory &factory) {
    if (state_ || !workers.normal || (workers.fast == 0) != (fast_capacity == 0) || (workers.shared && !workers.fast)) {
        return false;
    }
    state_ = std::make_shared<State>(workers, normal_capacity, fast_capacity);
    workers_.reserve(workers.normal + workers.fast + workers.shared);
    const auto launch = [&](std::size_t count, Role role) {
        for (std::size_t i = 0; i < count; ++i) {
            workers_.emplace_back(factory([state = state_, role] { WorkerLoop(state, role); }));
        }
    };
    try {
        launch(workers.normal, Role::kNormal);
        launch(workers.fast, Role::kFast);
        launch(workers.shared, Role::kShared);
    } catch (const std::system_error &error) {
        KVCM_LOG_ERROR("create service request worker failed: %s", error.what());
        CloseAdmission();
        Join();
        return false;
    }
    return true;
}

ServiceRequestExecutor::~ServiceRequestExecutor() {
    CloseAdmission();
    Drain();
    Join();
}

ServiceRequestExecutor::SubmitResult
ServiceRequestExecutor::TrySubmit(Request task, RequestPath path, Admission admission) {
    if (!task.run || !task.on_discard) {
        return SubmitResult::kInvalid;
    }
    if (!state_) {
        return SubmitResult::kClosed;
    }

    auto &lane = state_->Get(path);
    // A rejected request needs no lease. Keep ownership outside the lock in
    // case deque allocation fails and destroys the temporary entry.
    std::shared_ptr<CompletionLease> lease;
    bool notify_dedicated = false;
    bool notify_shared = false;
    {
        std::lock_guard<std::mutex> lock(lane.mutex);
        if (auto rejection = lane.RejectIfUnavailable(state_->closed, false, admission)) {
            return *rejection;
        }
        lease = std::make_shared<CompletionLease>(state_, lane);
        lane.AccumulateQueueDepth(State::Clock::now());
        lane.queue.push_back({std::move(task), CompletionToken(lease), {}});
        lane.queue_length_max = std::max(lane.queue_length_max, lane.queue.size());
        lane.completion_tokens.fetch_add(1, std::memory_order_relaxed);
        lease->accepted = true;
        lane.queue.back().enqueued_at = State::Clock::now();
        if (lane.queue.size() == lane.waiters.count + 1) {
            lane.ready = true;
        }
        // Prefer idle dedicated workers. Wake a shared worker as soon as
        // demand exceeds the number of dedicated waiters for this FIFO.
        notify_dedicated = lane.waiters.count > 0;
        notify_shared = lane.queue.size() > lane.waiters.count;
    }
    if (notify_dedicated) {
        lane.waiters.ready.notify_one();
    }
    if (notify_shared) {
        state_->WakeShared();
    }
    return SubmitResult::kAccepted;
}

std::optional<ServiceRequestExecutor::SubmitResult>
ServiceRequestExecutor::RejectIfUnavailable(bool over_protocol_limit, RequestPath path, Admission admission) {
    if (!state_) {
        return SubmitResult::kClosed;
    }
    auto &lane = state_->Get(path);
    std::lock_guard<std::mutex> lock(lane.mutex);
    return lane.RejectIfUnavailable(state_->closed, over_protocol_limit, admission);
}

bool ServiceRequestExecutor::IsStalled(std::chrono::milliseconds timeout, RequestPath path) const {
    if (!state_ || timeout.count() <= 0) {
        return false;
    }
    auto &lane = state_->Get(path);
    std::lock_guard lock(lane.mutex);
    // Shared workers may be busy in the other lane. The dedicated reserve
    // must still make progress whenever this queue has pending work.
    if (state_->closed || lane.dedicated_running != lane.dedicated || lane.queue.empty()) {
        return false;
    }
    return State::Clock::now() - std::max(lane.last_dequeue, lane.queue.front().enqueued_at) >= timeout;
}

void ServiceRequestExecutor::CloseAdmission(ShutdownMode mode) {
    if (!state_) {
        return;
    }
    std::deque<State::Entry> normal, fast;
    {
        std::scoped_lock lock(state_->normal.mutex, state_->fast.mutex);
        if (state_->closed) {
            return;
        }
        state_->closed = true;
        if (mode == ShutdownMode::kDiscardPending) {
            state_->normal.ClosePending(normal);
            state_->fast.ClosePending(fast);
        }
    }
    state_->normal.waiters.ready.notify_all();
    state_->fast.waiters.ready.notify_all();
    state_->WakeShared(true);
    state_->NotifyDrain();
    state_->Discard(state_->normal, normal);
    state_->Discard(state_->fast, fast);
}

void ServiceRequestExecutor::Drain() {
    if (!state_) {
        return;
    }
    std::unique_lock<std::mutex> lock(state_->drain_mutex);
    ++state_->drain_waiters;
    state_->changed.wait(lock, [&] {
        std::scoped_lock queues(state_->normal.mutex, state_->fast.mutex);
        return state_->normal.IsDrained() && state_->fast.IsDrained();
    });
    --state_->drain_waiters;
}

void ServiceRequestExecutor::Join() {
    CloseAdmission();
    std::lock_guard<std::mutex> lock(join_mutex_);
    for (auto &worker : workers_) {
        if (worker.joinable()) {
            worker.join();
        }
    }
}

ServiceRequestExecutor::Snapshot ServiceRequestExecutor::GetSnapshot(RequestPath path) const {
    if (!state_) {
        return {};
    }
    auto &lane = state_->Get(path);
    std::lock_guard<std::mutex> lock(lane.mutex);
    return lane.SnapshotLocked(State::Clock::now());
}

ServiceRequestExecutor::Snapshot ServiceRequestExecutor::TakeMetricsSnapshot(RequestPath path) {
    if (!state_) {
        return {};
    }
    auto &lane = state_->Get(path);
    std::lock_guard<std::mutex> lock(lane.mutex);
    const auto now = State::Clock::now();
    auto snapshot = lane.SnapshotLocked(now);
    lane.wait_time = {};
    lane.execution_time = {};
    lane.queue_length_max = lane.queue.size();
    lane.queue_area_us = 0;
    lane.window_started_at = now;
    return snapshot;
}

void ServiceRequestExecutor::WorkerLoop(const std::shared_ptr<State> &state, Role role) {
    for (;;) {
        State::Clock::time_point started_at;
        State::Lane *lane;
        {
            State::Entry entry;
            lane = state->Take(role, entry, started_at);
            if (!lane) {
                return;
            }
            entry.task.run(std::move(entry.completion));
        }
        bool notify_drain = false;
        {
            std::lock_guard<std::mutex> lock(lane->mutex);
            --lane->running;
            lane->dedicated_running -= role != Role::kShared;
            const auto execution_us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(State::Clock::now() - started_at).count());
            ++lane->execution_time.count;
            lane->execution_time.sum_us += execution_us;
            lane->execution_time.max_us = std::max(lane->execution_time.max_us, execution_us);
            notify_drain = state->drain_waiters > 0 && lane->running == 0 && lane->queue.empty();
        }
        if (notify_drain) {
            state->NotifyDrain();
        }
    }
}

} // namespace kv_cache_manager
