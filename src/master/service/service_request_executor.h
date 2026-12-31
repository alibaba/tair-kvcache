#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

namespace kv_cache_manager {

enum class RequestPath {
    kNormal,
    kFast
};

// One scheduler for Meta HTTP and gRPC business calls. No task runs on a
// submitting thread, and capacity limits waiting tasks only (zero is unbounded).
class ServiceRequestExecutor {
private:
    struct State;
    struct CompletionLease;

public:
    // An accepted task owns one completion lease. Adapters may retain copies
    // past the callback return, e.g. until the HTTP handler resumes on its IO
    // thread. Drain waits until the last copy has been released.
    class CompletionToken {
    public:
        CompletionToken() = default;
        explicit operator bool() const noexcept { return static_cast<bool>(lease_); }

    private:
        friend class ServiceRequestExecutor;
        explicit CompletionToken(std::shared_ptr<CompletionLease> lease) : lease_(std::move(lease)) {}
        std::shared_ptr<CompletionLease> lease_;
    };

    struct Request {
        // Both callbacks must complete their request and handle exceptions at
        // the protocol boundary; neither may throw out to the executor.
        // Exactly one is invoked for each accepted task.
        std::function<void(CompletionToken)> run;
        std::function<void(CompletionToken)> on_discard;
    };

    enum class SubmitResult {
        kAccepted,
        kFull,
        kClosed,
        kInvalid
    };
    // Finalizers can use one additional waiting slot per worker in a bounded
    // queue. All admitted requests retain FIFO ordering.
    enum class Admission {
        kRegular,
        kFinalizer
    };

    enum class ShutdownMode {
        kDiscardPending,
        kDrain
    };

    // Fixed upper bounds in microseconds. The last bucket holds larger waits.
    inline static constexpr std::array<uint64_t, 21> kQueueWaitBoundsUs{
        1,     5,     10,    25,     50,     100,    250,     500,     1000,     2500,    5000,
        10000, 25000, 50000, 100000, 250000, 500000, 1000000, 5000000, 10000000, 60000000};

    struct QueueWaitStats {
        uint64_t count = 0;
        uint64_t sum_us = 0;
        // Non-cumulative bins: each claimed task increments exactly one bin.
        std::array<uint64_t, kQueueWaitBoundsUs.size() + 1> buckets{};
    };

    struct Snapshot {
        std::size_t queued = 0;
        std::size_t running = 0;
        std::size_t dedicated_waiters = 0;
        std::size_t discarding = 0;
        std::size_t completion_tokens = 0;
        std::size_t rejected = 0;
        std::size_t discarded = 0;
        QueueWaitStats queue_wait;
        struct TimingStats {
            uint64_t count = 0;
            uint64_t sum_us = 0;
            uint64_t max_us = 0;
            double AvgUs() const { return count ? static_cast<double>(sum_us) / count : 0.0; }
        };
        // Reporting-window statistics. Queue depth is time-weighted; timings
        // include only tasks claimed/completed in this window, respectively.
        std::size_t queue_length_max = 0;
        double queue_length_avg = 0.0;
        TimingStats wait_time;
        TimingStats execution_time;
    };

    struct Workers {
        std::size_t normal;
        std::size_t fast;
        std::size_t shared;
    };

    ServiceRequestExecutor() = default;
    // Initialize once, before publishing to other threads. Returns false for
    // invalid/repeated initialization or failure to create a worker thread.
    bool Init(std::size_t worker_count, std::size_t queue_capacity = 2048);
    bool Init(Workers workers, std::size_t normal_capacity, std::size_t fast_capacity);
    bool HasFastQueue() const;
    ~ServiceRequestExecutor();

    ServiceRequestExecutor(const ServiceRequestExecutor &) = delete;
    ServiceRequestExecutor &operator=(const ServiceRequestExecutor &) = delete;

    // Never waits for space. A rejected task invokes neither callback.
    // Invalid callbacks return kInvalid; an uninitialized executor is closed.
    SubmitResult
    TrySubmit(Request request, RequestPath path = RequestPath::kNormal, Admission admission = Admission::kRegular);

    // Reject before expensive protocol parsing when already full/closed.
    // A successful check reserves nothing; TrySubmit still decides admission.
    std::optional<SubmitResult> RejectIfUnavailable(bool over_protocol_limit = false,
                                                    RequestPath path = RequestPath::kNormal,
                                                    Admission admission = Admission::kRegular);

    bool IsStalled(std::chrono::milliseconds timeout, RequestPath path = RequestPath::kNormal) const;

    // First close wins. Pending discard callbacks run on the calling shutdown
    // coordinator, outside the queue mutex; already-dequeued tasks keep running.
    void CloseAdmission(ShutdownMode mode = ShutdownMode::kDiscardPending);

    // Call these on the shutdown coordinator, never a worker, a discard
    // callback, or a thread whose progress is needed to release a token.
    // Drain does not close admission. Join closes it if necessary and joins
    // workers, but does not replace Drain's wait for external completion tokens.
    void Drain();
    void Join();

    Snapshot GetSnapshot(RequestPath path = RequestPath::kNormal) const;
    // Atomically samples and resets window statistics. Cumulative counters and
    // the wait histogram are never reset. Call from one metrics coordinator.
    Snapshot TakeMetricsSnapshot(RequestPath path = RequestPath::kNormal);

private:
    using ThreadFactory = std::function<std::thread(std::function<void()>)>;
    bool InitWithThreadFactory(std::size_t worker_count, std::size_t queue_capacity, const ThreadFactory &start_worker);
    enum class Role {
        kNormal,
        kFast,
        kShared
    };
    bool Start(Workers workers, std::size_t normal_capacity, std::size_t fast_capacity, const ThreadFactory &factory);
    static void WorkerLoop(const std::shared_ptr<State> &state, Role role);

    std::shared_ptr<State> state_;
    std::mutex join_mutex_;
    std::vector<std::thread> workers_;
};

} // namespace kv_cache_manager
