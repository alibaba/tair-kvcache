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
    using Clock = std::chrono::steady_clock;
    struct Entry {
        Request task;
        CompletionToken completion;
        std::chrono::steady_clock::time_point enqueued_at;
    };

    State(std::size_t capacity, std::size_t worker_count)
        : queue_capacity(capacity)
        , finalizer_reserve(worker_count)
        , running_enqueued_at(worker_count, Clock::time_point::max()) {}

    std::optional<SubmitResult> RejectIfUnavailable(bool over_protocol_limit, Admission admission) {
        if (closed) {
            ++rejected;
            return SubmitResult::kClosed;
        }
        const bool full = queue_capacity != 0 && queue.size() >= queue_capacity &&
                          (admission == Admission::kRegular || queue.size() - queue_capacity >= finalizer_reserve);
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

    std::mutex mutex;
    std::condition_variable work_available;
    std::condition_variable changed;
    std::deque<Entry> queue;
    const std::size_t queue_capacity;
    const std::size_t finalizer_reserve;
    // One timestamp per worker, updated under the existing dequeue and completion locks.
    std::vector<Clock::time_point> running_enqueued_at;
    bool closed = false;
    std::size_t running = 0;
    std::size_t waiting_workers = 0;
    std::size_t drain_waiters = 0;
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

struct ServiceRequestExecutor::CompletionLease {
    explicit CompletionLease(std::shared_ptr<State> state) : state(std::move(state)) {}

    ~CompletionLease() {
        if (accepted && state->completion_tokens.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            // Use the same mutex as Drain to avoid losing the final wakeup.
            std::lock_guard<std::mutex> lock(state->mutex);
            if (state->drain_waiters > 0) {
                state->changed.notify_all();
            }
        }
    }

    std::shared_ptr<State> state;
    bool accepted = false;
};

bool ServiceRequestExecutor::Init(std::size_t worker_count, std::size_t queue_capacity) {
    return InitWithThreadFactory(
        worker_count, queue_capacity, [](std::function<void()> run) { return std::thread(std::move(run)); });
}

bool ServiceRequestExecutor::InitWithThreadFactory(std::size_t worker_count,
                                                   std::size_t queue_capacity,
                                                   const ThreadFactory &start_worker) {
    if (worker_count == 0 || state_) {
        return false;
    }
    state_ = std::make_shared<State>(queue_capacity, worker_count);
    workers_.reserve(worker_count);
    for (std::size_t i = 0; i < worker_count; ++i) {
        try {
            workers_.emplace_back(start_worker([state = state_, i] { WorkerLoop(state, i); }));
        } catch (const std::system_error &error) {
            KVCM_LOG_ERROR("create service request worker failed: %s", error.what());
            CloseAdmission();
            Join();
            return false;
        }
    }
    return true;
}

ServiceRequestExecutor::~ServiceRequestExecutor() {
    CloseAdmission();
    Drain();
    Join();
}

ServiceRequestExecutor::SubmitResult ServiceRequestExecutor::TrySubmit(Request task, Admission admission) {
    if (!task.run || !task.on_discard) {
        return SubmitResult::kInvalid;
    }

    if (!state_) {
        return SubmitResult::kClosed;
    }

    // Keep a local lease until after the lock is released. If queue allocation
    // throws, destroying a temporary Entry cannot acquire this mutex again.
    std::shared_ptr<CompletionLease> lease;
    bool should_notify = false;
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (auto rejection = state_->RejectIfUnavailable(false, admission)) {
            return *rejection;
        }
        lease = std::make_shared<CompletionLease>(state_);
        state_->AccumulateQueueDepth(State::Clock::now());
        state_->queue.push_back({std::move(task), CompletionToken(lease), {}});
        state_->queue_length_max = std::max(state_->queue_length_max, state_->queue.size());
        state_->completion_tokens.fetch_add(1, std::memory_order_relaxed);
        lease->accepted = true;
        // Timestamp only successful admission, after any deque allocation and
        // before a worker can claim the task. Wall-clock changes do not matter.
        state_->queue.back().enqueued_at = std::chrono::steady_clock::now();
        should_notify = state_->waiting_workers > 0;
    }
    if (should_notify) {
        state_->work_available.notify_one();
    }
    return SubmitResult::kAccepted;
}

std::optional<ServiceRequestExecutor::SubmitResult>
ServiceRequestExecutor::RejectIfUnavailable(bool over_protocol_limit, Admission admission) {
    if (!state_) {
        return SubmitResult::kClosed;
    }
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->RejectIfUnavailable(over_protocol_limit, admission);
}

void ServiceRequestExecutor::CloseAdmission(ShutdownMode mode) {
    if (!state_) {
        return;
    }
    std::deque<State::Entry> discarded;
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (state_->closed) {
            return;
        }
        state_->closed = true;
        if (mode == ShutdownMode::kDiscardPending) {
            state_->AccumulateQueueDepth(State::Clock::now());
            discarded.swap(state_->queue);
            state_->discarding += discarded.size();
            state_->discarded += discarded.size();
        }
    }
    state_->work_available.notify_all();
    state_->changed.notify_all();

    while (!discarded.empty()) {
        {
            // Destroy callback captures and the local token before announcing
            // this discard as complete. Adapters may retain their own token.
            auto entry = std::move(discarded.front());
            discarded.pop_front();
            entry.task.on_discard(std::move(entry.completion));
        }
        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            --state_->discarding;
        }
        state_->changed.notify_all();
    }
}

void ServiceRequestExecutor::Drain() {
    if (!state_) {
        return;
    }
    std::unique_lock<std::mutex> lock(state_->mutex);
    ++state_->drain_waiters;
    state_->changed.wait(lock, [&] {
        return state_->queue.empty() && state_->running == 0 && state_->discarding == 0 &&
               state_->completion_tokens.load(std::memory_order_acquire) == 0;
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

ServiceRequestExecutor::Snapshot ServiceRequestExecutor::GetSnapshot() const {
    if (!state_) {
        return {};
    }
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->SnapshotLocked(State::Clock::now());
}

ServiceRequestExecutor::Snapshot ServiceRequestExecutor::TakeMetricsSnapshot() {
    if (!state_) {
        return {};
    }
    std::lock_guard<std::mutex> lock(state_->mutex);
    const auto now = State::Clock::now();
    auto snapshot = state_->SnapshotLocked(now);
    state_->wait_time = {};
    state_->execution_time = {};
    state_->queue_length_max = state_->queue.size();
    state_->queue_area_us = 0;
    state_->window_started_at = now;
    return snapshot;
}

bool ServiceRequestExecutor::HasRequestsThrough(std::chrono::steady_clock::time_point cutoff) const {
    if (!state_) {
        return false;
    }
    std::lock_guard lock(state_->mutex);
    if (!state_->queue.empty() && state_->queue.front().enqueued_at <= cutoff) {
        return true;
    }
    return std::any_of(state_->running_enqueued_at.begin(), state_->running_enqueued_at.end(), [cutoff](auto t) {
        return t != State::Clock::time_point::max() && t <= cutoff;
    });
}

void ServiceRequestExecutor::WorkerLoop(const std::shared_ptr<State> &state, std::size_t worker) {
    for (;;) {
        State::Clock::time_point started_at;
        {
            State::Entry entry;
            {
                std::unique_lock<std::mutex> lock(state->mutex);
                if (!state->closed && state->queue.empty()) {
                    ++state->waiting_workers;
                    state->work_available.wait(lock, [&] { return state->closed || !state->queue.empty(); });
                    --state->waiting_workers;
                }
                if (state->queue.empty()) {
                    return;
                }
                started_at = State::Clock::now();
                state->AccumulateQueueDepth(started_at);
                entry = std::move(state->queue.front());
                state->queue.pop_front();
                state->running_enqueued_at[worker] = entry.enqueued_at;
                ++state->running;
                const auto wait_us = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(started_at - entry.enqueued_at).count());
                const auto bucket = std::lower_bound(kQueueWaitBoundsUs.begin(), kQueueWaitBoundsUs.end(), wait_us) -
                                    kQueueWaitBoundsUs.begin();
                // Reuse the dequeue lock for three integer updates. No metric
                // lookup, allocation or per-request reporting on this path.
                ++state->queue_wait.count;
                state->queue_wait.sum_us += wait_us;
                ++state->queue_wait.buckets[bucket];
                ++state->wait_time.count;
                state->wait_time.sum_us += wait_us;
                state->wait_time.max_us = std::max(state->wait_time.max_us, wait_us);
            }
            entry.task.run(std::move(entry.completion));
        }
        bool notify_drain = false;
        {
            std::lock_guard<std::mutex> lock(state->mutex);
            --state->running;
            state->running_enqueued_at[worker] = State::Clock::time_point::max();
            const auto execution_us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(State::Clock::now() - started_at).count());
            ++state->execution_time.count;
            state->execution_time.sum_us += execution_us;
            state->execution_time.max_us = std::max(state->execution_time.max_us, execution_us);
            notify_drain = state->drain_waiters > 0 && state->running == 0 && state->queue.empty();
        }
        if (notify_drain) {
            state->changed.notify_all();
        }
    }
}

} // namespace kv_cache_manager
