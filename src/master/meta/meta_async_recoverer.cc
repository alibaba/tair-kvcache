#include "src/master/meta/meta_async_recoverer.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <utility>

#include "src/master/common/env_util.h"
#include "src/master/common/logger.h"
#include "src/master/common/scoped_jemalloc_arena_rotation.h"
#include "src/master/common/string_util.h"
#include "src/master/common/timestamp_util.h"
#include "src/master/meta/common.h"
#include "src/master/meta/meta_storage_backend.h"

namespace kv_cache_manager {

constexpr int kRecoverAttempts = 10;
constexpr int kMaxTopologyRetries = 3;
constexpr int64_t kBytesPerMB = 1024LL * 1024;
constexpr int64_t kRecoverProgressLogIntervalUs = 30LL * 1000 * 1000;

static int32_t NormalizeShardCount(int32_t count) noexcept { return count > 1 ? count : 0; }

MetaAsyncRecoverer::MetaAsyncRecoverer(const std::string &instance_id,
                                       MetaStorageBackend &source,
                                       int32_t pool_cap,
                                       Backfill backfill,
                                       std::function<void()> on_complete,
                                       std::function<bool()> pause_backfill)
    : instance_id_(instance_id)
    , source_(source)
    , scan_count_(std::clamp<int64_t>(EnvUtil::GetEnv<int64_t>("KVCM_RECOVER_SCAN_COUNT", 4096), 1, 16384))
    , worker_count_(std::clamp<int64_t>(
          EnvUtil::GetEnv<int64_t>("KVCM_RECOVER_WORKER_COUNT", 16), 1, std::clamp(pool_cap, 1, 32)))
    , fetch_batch_size_(std::clamp<int64_t>(EnvUtil::GetEnv<int64_t>("KVCM_RECOVER_FETCH_BATCH_SIZE", 256), 1, 2048))
    , max_bytes_per_sec_(
          std::clamp<int64_t>(EnvUtil::GetEnv<int64_t>("KVCM_RECOVER_SHARD_MAX_MB_PER_SEC", 48), 0, 10240) *
          kBytesPerMB)
    , arena_rotation_enabled_(EnvUtil::GetEnv("KVCM_RECOVER_ARENA_ROTATION_ENABLED", true))
    , backfill_(std::move(backfill))
    , on_complete_(std::move(on_complete))
    , pause_backfill_(std::move(pause_backfill)) {}

MetaAsyncRecoverer::~MetaAsyncRecoverer() { Stop(); }

bool MetaAsyncRecoverer::Start() noexcept { return StartImpl(true); }

bool MetaAsyncRecoverer::StartImpl(bool async) noexcept {
    std::lock_guard<std::mutex> join_guard(join_mutex_);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (state_ != State::kReady || !backfill_ || !on_complete_) {
            return false;
        }
        state_ = State::kRunning;
    }
    KVCM_LOG_INFO("async recover started, instance[%s] scan_count[%ld] workers[%zu] fetch_batch_size[%zu] "
                  "shard_max_mb_per_sec[%ld]",
                  instance_id_.c_str(),
                  scan_count_,
                  worker_count_,
                  fetch_batch_size_,
                  max_bytes_per_sec_ / kBytesPerMB);
    try {
        StartWorkers();
        if (async) {
            coordinator_ = std::thread(&MetaAsyncRecoverer::Coordinate, this);
            return true;
        }
    } catch (...) {
        Abort(/*force=*/true);
        JoinWorkers();
        KVCM_LOG_ERROR("failed to start recovery threads, instance[%s]", instance_id_.c_str());
        return false;
    }
    Coordinate();
    return state_ == State::kCompleted;
}

void MetaAsyncRecoverer::Abort(bool force) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    if (force ? (IsRunning() || state_ == State::kReady) : IsRoundActive()) {
        state_ = State::kAborted;
        batches_.clear();
        not_full_.notify_all();
        not_empty_.notify_all();
    }
}

void MetaAsyncRecoverer::Stop() noexcept {
    Abort(/*force=*/true);
    Wait();
}

void MetaAsyncRecoverer::Wait() noexcept {
    std::lock_guard<std::mutex> join_guard(join_mutex_);
    if (coordinator_.joinable()) {
        coordinator_.join();
    }
}

void MetaAsyncRecoverer::StartWorkers() {
    workers_.reserve(worker_count_ - 1);
    for (size_t i = 1; i < worker_count_ && IsRunning(); ++i) {
        workers_.emplace_back(&MetaAsyncRecoverer::Worker, this);
    }
}

void MetaAsyncRecoverer::JoinWorkers() noexcept {
    for (std::thread &worker : workers_) {
        worker.join();
    }
    workers_.clear();
}

void MetaAsyncRecoverer::Coordinate() noexcept {
    start_us_ = TimestampUtil::GetSteadyTimeUs();
    last_log_us_ = start_us_;
    try {
        if (FieldMap metadata;
            IsRunning() && source_.GetMetaData(metadata) == EC_OK && metadata.count(METADATA_PROPERTY_KEY_COUNT)) {
            const std::string &value = metadata.at(METADATA_PROPERTY_KEY_COUNT);
            const char *end = value.data() + value.size();
            int64_t count = 0;
            const std::from_chars_result parsed = std::from_chars(value.data(), end, count);
            estimated_total_keys_ = parsed.ec == std::errc{} && parsed.ptr == end && count > 0 ? count : 0;
        }
        if (IsRunning() && Recover()) {
            std::unique_lock<std::mutex> lock(mutex_);
            if (IsRunning()) {
                state_ = State::kCompleted;
                lock.unlock();
                on_complete_();
            }
        }
    } catch (...) {
        KVCM_LOG_ERROR("recovery coordinator or callback raised an exception, instance[%s]", instance_id_.c_str());
        std::lock_guard<std::mutex> lock(mutex_);
        if (state_ == State::kCompleted) {
            state_ = State::kAborted;
        }
    }
    if (state_ != State::kCompleted) {
        Abort(/*force=*/true);
        JoinWorkers();
    }
    LogProgress(state_.load());
}

int32_t MetaAsyncRecoverer::ProbeShardCount() {
    int32_t count = 0;
    if (worker_count_ == 1 || !IsRunning() || source_.GetScanShardCount(count) != EC_OK ||
        NormalizeShardCount(count) == 0 || !IsRunning()) {
        return 0;
    }
    std::string cursor;
    KeyTypeVec keys;
    const ErrorCode ec = source_.ListKeysInShard(nullptr, 0, SCAN_BASE_CURSOR, 1, cursor, keys);
    if (ec == EC_OK) {
        return count;
    }
    KVCM_LOG_INFO("ISCAN probe failed, using SCAN, instance[%s] shards[%d] ec[%d]", instance_id_.c_str(), count, ec);
    return 0;
}

bool MetaAsyncRecoverer::Recover() {
    const char *instance = instance_id_.c_str();
    const int32_t initial_count = ProbeShardCount();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        shard_count_ = initial_count;
    }
    not_empty_.notify_all();

    for (int retry = 0; IsRunning(); ++retry) {
        if (retry > 0) {
            StartWorkers();
        }
        if (shard_count_ > 0) {
            KVCM_LOG_INFO("async recover instance[%s] mode[sharded_iscan] shards[%d]", instance, shard_count_);
            Worker();
        } else {
            ScopedJemallocArenaRotation rotation(worker_count_ == 1 && arena_rotation_enabled_);
            if (!Scan(-1, rotation)) {
                return false;
            }
            std::lock_guard<std::mutex> lock(mutex_);
            scan_eof_ = true;
            not_empty_.notify_all();
        }
        JoinWorkers();
        if (initial_count == 0 || CheckShardCount(/*required=*/true)) {
            return IsRunning() && (shard_count_ == 0 ? scan_eof_ : completed_shards_ == shard_count_);
        }
        if (!IsRunning()) {
            return false;
        }
        const int32_t current = changed_shard_count_.load();
        if (retry == kMaxTopologyRetries) {
            KVCM_LOG_ERROR("recover topology unstable, instance[%s] shards[%d -> %d]", instance, shard_count_, current);
            return false;
        }
        KVCM_LOG_WARN(
            "restart recovery, instance[%s] shards[%d -> %d] retry[%d]", instance, shard_count_, current, retry + 1);
        // Keep cache entries and tombstones. Only scan progress belongs to a single topology.
        shard_count_ = NormalizeShardCount(current);
        changed_shard_count_ = -1;
        next_shard_ = 0;
        completed_shards_ = 0;
        scanned_keys_ = 0;
        skipped_dirty_keys_ = 0;
        scan_eof_ = false;
        scan_next_allowed_us_ = 0;
    }
    return false;
}

bool MetaAsyncRecoverer::CheckShardCount(bool required) {
    for (int attempt = 1; attempt <= kRecoverAttempts && IsRoundActive(); ++attempt) {
        int32_t current = 0;
        const ErrorCode ec = source_.GetScanShardCount(current);
        if (ec == EC_OK && current >= 0) {
            if (NormalizeShardCount(current) == shard_count_) {
                return IsRoundActive();
            }
            std::lock_guard<std::mutex> lock(mutex_);
            if (IsRoundActive()) {
                changed_shard_count_ = current;
                not_empty_.notify_all();
            }
            return false;
        }
        // After a page error, an unavailable INFO must not consume the page's remaining retries.
        if (!required) {
            return IsRoundActive();
        }
        KVCM_LOG_WARN("recover shard count failed, instance[%s] ec[%d] attempt[%d]", instance_id_.c_str(), ec, attempt);
    }
    Abort(/*force=*/false);
    return false;
}

void MetaAsyncRecoverer::ScanShards(ScopedJemallocArenaRotation &rotation) {
    while (IsRoundActive()) {
        const int64_t shard_idx = next_shard_.fetch_add(1, std::memory_order_relaxed);
        if (shard_idx >= shard_count_ || !Scan(static_cast<int32_t>(shard_idx), rotation) ||
            !CheckShardCount(/*required=*/true)) {
            return;
        }
        ++completed_shards_;
        LogProgress(State::kRunning);
    }
}

bool MetaAsyncRecoverer::ScanPage(int32_t shard, const std::string &cursor, std::string &next, KeyTypeVec &keys) {
    for (int attempt = 1; attempt <= kRecoverAttempts && IsRoundActive(); ++attempt) {
        keys.clear();
        next.clear();
        const ErrorCode ec = shard < 0 ? source_.ListKeys(nullptr, cursor, scan_count_, next, keys)
                                       : source_.ListKeysInShard(nullptr, shard, cursor, scan_count_, next, keys);
        if (ec == EC_OK) {
            return IsRoundActive();
        }
        if (shard >= 0 && !CheckShardCount(/*required=*/false)) {
            return false;
        }
        KVCM_LOG_ERROR(
            "scan failed, instance[%s] shard[%d] cursor[%s] ec[%d]", instance_id_.c_str(), shard, cursor.c_str(), ec);
    }
    Abort(/*force=*/false);
    return false;
}

bool MetaAsyncRecoverer::Scan(int32_t shard_idx, ScopedJemallocArenaRotation &rotation) {
    const bool inline_mode = worker_count_ == 1 || shard_idx >= 0;
    int64_t shard_next_allowed_us = 0;
    int64_t *pacing = shard_idx >= 0 ? &shard_next_allowed_us : nullptr;
    std::string cursor = SCAN_BASE_CURSOR, next_cursor;
    KeyTypeVec keys;
    do {
        if (!ScanPage(shard_idx, cursor, next_cursor, keys)) {
            return false;
        }
        scanned_keys_.fetch_add(static_cast<int64_t>(keys.size()), std::memory_order_relaxed);
        if (inline_mode && !keys.empty()) {
            rotation.Rotate();
        }
        for (size_t begin = 0; begin < keys.size(); begin += fetch_batch_size_) {
            const size_t end = std::min(keys.size(), begin + fetch_batch_size_);
            KeyTypeVec batch(keys.begin() + begin, keys.begin() + end);
            const bool success = inline_mode ? FetchAndBackfill(batch, pacing) : Enqueue(std::move(batch));
            if (!success) {
                return false;
            }
        }
        cursor.swap(next_cursor);
        if (shard_idx < 0 || cursor != SCAN_BASE_CURSOR) {
            LogProgress(State::kRunning);
        }
    } while (cursor != SCAN_BASE_CURSOR);
    return true;
}

bool MetaAsyncRecoverer::Enqueue(KeyTypeVec batch) {
    std::unique_lock<std::mutex> lock(mutex_);
    not_full_.wait(lock, [this] { return !IsRunning() || batches_.size() < (worker_count_ - 1) * 2; });
    if (!IsRunning()) {
        return false;
    }
    batches_.push_back(std::move(batch));
    // A single notification could wake only a rate-limited reader.
    if (batches_.size() == 1) {
        lock.unlock();
        not_empty_.notify_all();
    }
    return true;
}

bool MetaAsyncRecoverer::Dequeue(KeyTypeVec &batch) {
    std::unique_lock<std::mutex> lock(mutex_);
    not_empty_.wait(lock, [this] { return !IsRunning() || scan_eof_ || !batches_.empty(); });
    if (!IsRunning() || batches_.empty()) {
        return false;
    }
    batch = std::move(batches_.front());
    batches_.pop_front();
    lock.unlock();
    not_full_.notify_one();
    return true;
}

void MetaAsyncRecoverer::Worker() noexcept {
    try {
        std::unique_lock<std::mutex> lock(mutex_);
        not_empty_.wait(lock, [this] { return !IsRunning() || shard_count_ >= 0; });
        lock.unlock();
        if (!IsRunning()) {
            return;
        }
        ScopedJemallocArenaRotation rotation(arena_rotation_enabled_);
        if (shard_count_ > 0) {
            ScanShards(rotation);
            return;
        }
        KeyTypeVec batch;
        while (Dequeue(batch)) {
            rotation.Rotate();
            if (!FetchAndBackfill(batch, nullptr)) {
                return;
            }
        }
    } catch (...) {
        Abort(/*force=*/false);
        KVCM_LOG_ERROR("recovery worker raised an exception, instance[%s]", instance_id_.c_str());
    }
}

int64_t MetaAsyncRecoverer::EstimateBatchBytes(const KeyTypeVec &keys,
                                               const CacheLocationMapVector &locations,
                                               const PropertyMapVector &properties) noexcept {
    // Approximate RESP framing and the fixed JSON overhead. Cache key metadata is Base64 encoded.
    constexpr int64_t kKey = 64, kField = 16, kLocation = 96, kSpec = 24;
    int64_t bytes = keys.size() * kKey;
    std::string scratch;
    for (const CacheLocationMap &map : locations) {
        for (const CacheLocationMap::value_type &entry : map) {
            bytes += kField + PROPERTY_LOCATION_PREFIX.size() + entry.first.size();
            if (const CacheLocationConstPtr &loc = entry.second) {
                bytes += kLocation + loc->id().size() + loc->allocation_session_id().size() +
                         4 * ((loc->cache_key_meta().size() + 2) / 3);
                const std::shared_ptr<const KvMetaObjectUserData> data = loc->object_user_data();
                bytes += data && data->userdata2 ? data->userdata2->size() : 0;
                for (size_t i = 0; i < loc->SpecCount(); ++i) {
                    size_t uri_size = 0;
                    if (!loc->TryGetSpecUriSize(i, uri_size)) {
                        uri_size = loc->SpecUriView(i, scratch).size();
                    }
                    bytes += kSpec + uri_size + loc->SpecChecksum(i).size() + loc->SpecName(i).size();
                }
            }
        }
    }
    for (const PropertyMap &map : properties) {
        for (const PropertyMap::value_type &field : map) {
            bytes += kField + field.first.size() + field.second.size();
        }
    }
    return bytes;
}

int64_t MetaAsyncRecoverer::ReserveBatchTime(int64_t start_us, int64_t bytes, int64_t *shard_next_us) noexcept {
    if (max_bytes_per_sec_ == 0) {
        return 0;
    }
    const int64_t cost_us =
        std::max<int64_t>(1, static_cast<int64_t>(static_cast<__int128>(bytes) * 1000000 / max_bytes_per_sec_));
    auto target = [start_us, cost_us](int64_t previous) {
        const int64_t start = std::max(previous, start_us);
        return start + std::min(cost_us, INT64_MAX - start);
    };
    if (shard_next_us) {
        *shard_next_us = target(*shard_next_us);
        return *shard_next_us;
    }

    // SCAN cannot identify shards, so all readers reserve time against one shared limit.
    int64_t previous = scan_next_allowed_us_.load(std::memory_order_relaxed);
    int64_t next;
    do {
        next = target(previous);
    } while (!scan_next_allowed_us_.compare_exchange_weak(previous, next, std::memory_order_relaxed));
    return next;
}

bool MetaAsyncRecoverer::FetchAndBackfill(const KeyTypeVec &batch, int64_t *shard_next_allowed_us) {
    // Redis SCAN is not a snapshot. Retry the exact keys on the same arena, with fresh outputs each time.
    int64_t skipped_dirty_keys = 0;
    bool success = false;
    for (int attempt = 1; attempt <= kRecoverAttempts && IsRoundActive(); ++attempt) {
        // Wait outside index locks and before fetching a batch. Pressure is not a
        // failed recovery attempt. Stop() and topology changes must still interrupt it.
        if (pause_backfill_ && pause_backfill_()) {
            std::unique_lock<std::mutex> lock(mutex_);
            while (IsRoundActive() && pause_backfill_()) {
                not_empty_.wait_for(lock, std::chrono::milliseconds(100), [this] { return !IsRoundActive(); });
            }
            if (!IsRoundActive()) {
                return false;
            }
        }
        const int64_t batch_start_us = max_bytes_per_sec_ > 0 ? TimestampUtil::GetSteadyTimeUs() : 0;
        int64_t target_us = 0;
        {
            CacheLocationMapVector locations;
            PropertyMapVector properties;
            const std::vector<ErrorCode> results = source_.Get(nullptr, batch, locations, properties);
            if (!IsRoundActive()) {
                break;
            }
            if (max_bytes_per_sec_ > 0 && (!locations.empty() || !properties.empty())) {
                target_us = ReserveBatchTime(
                    batch_start_us, EstimateBatchBytes(batch, locations, properties), shard_next_allowed_us);
            }
            skipped_dirty_keys = 0;
            const int64_t count = backfill_(batch, locations, properties, results, skipped_dirty_keys, success);
            backfilled_keys_.fetch_add(count, std::memory_order_relaxed);
        }
        if (!success) {
            KVCM_LOG_ERROR(
                "recover failed, instance[%s] key[%ld] attempt[%d]", instance_id_.c_str(), batch.front(), attempt);
            if (attempt == kRecoverAttempts) {
                Abort(/*force=*/false);
                break;
            }
        }
        const int64_t wait_us = target_us > 0 ? target_us - TimestampUtil::GetSteadyTimeUs() : 0;
        if (wait_us > 0) {
            std::unique_lock<std::mutex> lock(mutex_);
            if (not_empty_.wait_for(lock, std::chrono::microseconds(wait_us), [this] { return !IsRoundActive(); })) {
                break;
            }
        }
        if (success) {
            break;
        }
    }
    // Only the last attempt contributes skipped keys, even if a sibling key caused retries.
    skipped_dirty_keys_.fetch_add(skipped_dirty_keys, std::memory_order_relaxed);
    return success && IsRoundActive();
}

std::string MetaAsyncRecoverer::FormatProgress(
    State state, int64_t scanned, int64_t estimated_total_keys, int32_t completed_shards, int32_t total_shards) {
    if (state == State::kCompleted) {
        return "100.0%";
    }
    if (estimated_total_keys <= 0 && total_shards <= 0) {
        return "N/A";
    }
    const double percent =
        estimated_total_keys > 0 ? scanned * 100.0 / estimated_total_keys : completed_shards * 100.0 / total_shards;
    return StringUtil::FormatString("%.1f%%", std::min(99.9, percent));
}

void MetaAsyncRecoverer::LogProgress(State state) {
    const int64_t now = TimestampUtil::GetSteadyTimeUs();
    int64_t last = last_log_us_.load(std::memory_order_relaxed);
    if (state == State::kRunning &&
        (now - last < kRecoverProgressLogIntervalUs || !last_log_us_.compare_exchange_strong(last, now))) {
        return;
    }
    const int64_t scanned = scanned_keys_.load(std::memory_order_relaxed);
    const int32_t completed = completed_shards_.load();
    const std::string progress = FormatProgress(state, scanned, estimated_total_keys_, completed, shard_count_);
    std::string details = shard_count_ > 0 ? StringUtil::FormatString(" shards[%d/%d]", completed, shard_count_) : "";
    if (estimated_total_keys_ > 0) {
        details += StringUtil::FormatString(" est_total_keys[%ld]", estimated_total_keys_);
    }
    const char *status = state == State::kRunning ? "progress" : (state == State::kCompleted ? "completed" : "aborted");
    KVCM_LOG_INFO("async recover %s, instance[%s] scanned_keys[%ld] backfilled_keys[%ld] skipped_dirty_keys[%ld] "
                  "elapsed_ms[%ld] progress[%s]%s",
                  status,
                  instance_id_.c_str(),
                  scanned,
                  backfilled_keys_.load(std::memory_order_relaxed),
                  skipped_dirty_keys_.load(std::memory_order_relaxed),
                  (now - start_us_) / 1000,
                  progress.c_str(),
                  details.c_str());
}

bool MetaAsyncRecoverer::TEST_RunSync() noexcept { return StartImpl(false); }

} // namespace kv_cache_manager
