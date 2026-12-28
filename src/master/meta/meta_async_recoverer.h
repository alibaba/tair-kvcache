#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "src/master/common/error_code.h"
#include "src/master/meta/types.h"

namespace kv_cache_manager {

class MetaStorageBackend;
class ScopedJemallocArenaRotation;

// One recovery pass. The source and callback targets must outlive Stop().
class MetaAsyncRecoverer {
public:
    using Backfill = std::function<int64_t(const KeyTypeVec &,
                                           const CacheLocationMapVector &,
                                           const PropertyMapVector &,
                                           const std::vector<ErrorCode> &,
                                           int64_t &out_skipped_dirty_keys,
                                           bool &out_success)>;

    MetaAsyncRecoverer(const std::string &instance_id,
                       MetaStorageBackend &source,
                       int32_t pool_cap,
                       Backfill backfill,
                       std::function<void()> on_complete,
                       std::function<bool()> pause_backfill = {});
    ~MetaAsyncRecoverer();

    // Start reports thread creation success.
    bool Start() noexcept;
    void Stop() noexcept;

private:
    enum class State {
        kReady,
        kRunning,
        kCompleted,
        kAborted,
    };

    bool StartImpl(bool async) noexcept;
    void Wait() noexcept;
    void Abort(bool force) noexcept;
    bool IsRunning() const noexcept { return state_.load(std::memory_order_relaxed) == State::kRunning; }
    bool IsRoundActive() const noexcept { return IsRunning() && changed_shard_count_.load() < 0; }
    void Coordinate() noexcept;
    void StartWorkers();
    void JoinWorkers() noexcept;
    int32_t ProbeShardCount();
    bool Recover();
    bool CheckShardCount(bool required);
    void ScanShards(ScopedJemallocArenaRotation &rotation);
    bool Scan(int32_t shard_idx, ScopedJemallocArenaRotation &rotation);
    bool ScanPage(int32_t shard, const std::string &cursor, std::string &next, KeyTypeVec &keys);
    bool Enqueue(KeyTypeVec batch);
    bool Dequeue(KeyTypeVec &batch);
    void Worker() noexcept;
    bool FetchAndBackfill(const KeyTypeVec &batch, int64_t *shard_next_allowed_us);
    static int64_t EstimateBatchBytes(const KeyTypeVec &keys,
                                      const CacheLocationMapVector &locations,
                                      const PropertyMapVector &properties) noexcept;
    int64_t ReserveBatchTime(int64_t start_us, int64_t bytes, int64_t *shard_next_us) noexcept;
    void LogProgress(State state);
    static std::string FormatProgress(
        State state, int64_t scanned, int64_t estimated_total_keys, int32_t completed_shards, int32_t total_shards);

    const std::string instance_id_;
    MetaStorageBackend &source_;
    const int64_t scan_count_;
    const size_t worker_count_; // Includes the coordinator.
    const size_t fetch_batch_size_;
    const int64_t max_bytes_per_sec_;
    const bool arena_rotation_enabled_;
    const Backfill backfill_;
    const std::function<void()> on_complete_;
    const std::function<bool()> pause_backfill_;

    // Serialize Start/RunSync and joins. Cancellation never waits for a join while holding mutex_.
    std::mutex join_mutex_;
    std::thread coordinator_;
    std::vector<std::thread> workers_;

    // State transitions and queue predicates share this lock. The completion callback runs outside it.
    std::mutex mutex_;
    std::condition_variable not_empty_;
    std::condition_variable not_full_;
    std::deque<KeyTypeVec> batches_;
    std::atomic<State> state_{State::kReady};
    bool scan_eof_ = false;
    std::atomic<int64_t> scan_next_allowed_us_{0};

    // Published under mutex_ before the first scan. Only changed between rounds after JoinWorkers().
    int32_t shard_count_ = -1; // Pending probe, zero for SCAN, positive for ISCAN.
    std::atomic<int32_t> changed_shard_count_{-1};
    std::atomic<int64_t> next_shard_{0};
    std::atomic<int32_t> completed_shards_{0};

    int64_t start_us_ = 0;
    int64_t estimated_total_keys_ = 0;
    std::atomic<int64_t> last_log_us_{0};
    std::atomic<int64_t> scanned_keys_{0};
    std::atomic<int64_t> backfilled_keys_{0};
    std::atomic<int64_t> skipped_dirty_keys_{0};

public:
    // Test-only synchronous execution on the caller thread; reports recovery success.
    bool TEST_RunSync() noexcept;
};

} // namespace kv_cache_manager
