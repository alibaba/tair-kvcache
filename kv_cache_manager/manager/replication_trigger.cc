#include "kv_cache_manager/manager/replication_trigger.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <limits>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "kv_cache_manager/common/env_util.h"
#include "kv_cache_manager/common/logger.h"
#include "kv_cache_manager/common/loop_thread.h"
#include "kv_cache_manager/common/standard_uri.h"
#include "kv_cache_manager/common/timestamp_util.h"
#include "kv_cache_manager/config/migration_strategy.h"
#include "kv_cache_manager/data_storage/data_storage_manager.h"
#include "kv_cache_manager/manager/migration_audit.h"
#include "kv_cache_manager/manager/migration_manager.h"

namespace kv_cache_manager {

namespace {

// 排空快照刷新周期。1s 粒度对 540s 量级的宽限窗口足够，且每次刷新只是遍历已注册
// storage 并读后端的内存缓存态，不产生 I/O。
constexpr int64_t kSnapshotLoopIntervalUs = 1000 * 1000;
// worker 空转时的最长等待；Stop 会 notify_all 立即唤醒，因此这个值只影响空闲开销。
constexpr auto kWorkerIdleWait = std::chrono::milliseconds(200);
// Backpressure must not spin or require another application read to recover.
constexpr auto kAdmissionRetryDelay = std::chrono::milliseconds(100);

constexpr bool kDefaultEnabled = false;
constexpr int32_t kDefaultMaxConcurrency = 16;
constexpr int32_t kDefaultBatchSize = 32;
constexpr int64_t kDefaultMinRemainingMs = 10000;
constexpr int64_t kDefaultFallbackGraceMs = 480000;
constexpr int64_t kDefaultMarkDedupCapacity = 1000000;
constexpr int32_t kDefaultQueueCapacity = 100000;

// 沿用 cache_manager 的两段式 key 约定：先读点号形式，再回退到下划线形式。
// 越界值按「配置无效」处理：打 WARN 并落回默认值，而不是夹到边界上。
int32_t ReadBoundedInt32(
    const char *dotted_key, const char *fallback_key, int32_t default_value, int32_t lower, int32_t upper) {
    const int32_t value = EnvUtil::GetEnv<int32_t>(dotted_key, EnvUtil::GetEnv<int32_t>(fallback_key, default_value));
    if (value < lower || value > upper) {
        KVCM_LOG_WARN(
            "invalid %s[%d], valid range [%d, %d], using default[%d]", dotted_key, value, lower, upper, default_value);
        return default_value;
    }
    return value;
}

int64_t ReadPositiveInt64(const char *dotted_key, const char *fallback_key, int64_t default_value) {
    const int64_t value = EnvUtil::GetEnv<int64_t>(dotted_key, EnvUtil::GetEnv<int64_t>(fallback_key, default_value));
    if (value <= 0) {
        KVCM_LOG_WARN("invalid %s[%ld], must be positive, using default[%ld]",
                      dotted_key,
                      static_cast<long>(value),
                      static_cast<long>(default_value));
        return default_value;
    }
    return value;
}

bool ReadBoolEnv(const char *dotted_key, const char *fallback_key, bool default_value) {
    return EnvUtil::GetEnv<bool>(dotted_key, EnvUtil::GetEnv<bool>(fallback_key, default_value));
}

} // namespace

std::size_t ReplicationTrigger::DedupKeyHash::operator()(const DedupKey &key) const {
    const std::size_t instance_hash = std::hash<std::string>{}(key.instance_id);
    const std::size_t block_hash = std::hash<int64_t>{}(key.block_key);
    // 乘法打散后再异或，避免 (a, b) 与 (b, a) 之类的对称输入撞桶。
    return instance_hash ^ (block_hash * 0x9e3779b97f4a7c15ULL) ^
           (std::hash<std::string>{}(key.src_location_id) * 0x517cc1b727220a95ULL);
}

ReplicationTrigger::DedupKey ReplicationTrigger::TaskKey(const ReplicationTask &task) {
    return {task.instance_id, task.block_key, task.src_location_id};
}

ReplicationTrigger::ReplicationTrigger(std::shared_ptr<MigrationManager> migration_manager,
                                       std::shared_ptr<DataStorageManager> data_storage_manager,
                                       std::shared_ptr<MetricsRegistry> metrics_registry)
    : migration_manager_(std::move(migration_manager))
    , data_storage_manager_(std::move(data_storage_manager))
    , metrics_registry_(std::move(metrics_registry))
    , enabled_(ReadBoolEnv("kvcm.replication.enabled", "kvcm_replication_enabled", kDefaultEnabled))
    , max_concurrency_(ReadBoundedInt32(
          "kvcm.replication.max_concurrency", "kvcm_replication_max_concurrency", kDefaultMaxConcurrency, 1, 64))
    , batch_size_(
          ReadBoundedInt32("kvcm.replication.batch_size", "kvcm_replication_batch_size", kDefaultBatchSize, 1, 1024))
    , min_remaining_ms_(ReadPositiveInt64(
          "kvcm.replication.min_remaining_ms", "kvcm_replication_min_remaining_ms", kDefaultMinRemainingMs))
    , fallback_grace_ms_(ReadPositiveInt64(
          "kvcm.replication.fallback_grace_ms", "kvcm_replication_fallback_grace_ms", kDefaultFallbackGraceMs))
    , mark_dedup_capacity_(ReadPositiveInt64(
          "kvcm.replication.mark_dedup_capacity", "kvcm_replication_mark_dedup_capacity", kDefaultMarkDedupCapacity))
    , queue_capacity_(ReadBoundedInt32("kvcm.replication.queue_capacity",
                                       "kvcm_replication_queue_capacity",
                                       kDefaultQueueCapacity,
                                       1,
                                       std::numeric_limits<int32_t>::max()))
    , snapshot_(std::make_shared<DrainingSnapshot>()) {
    if (metrics_registry_ != nullptr) {
        metrics_enabled_ = true;
        m_marked_total_ = metrics_registry_->GetCounter("replication.marked_total");
        m_mark_dropped_total_ = metrics_registry_->GetCounter("replication.mark_dropped_total");
        m_queue_depth_ = metrics_registry_->GetGauge("replication.queue_depth");
        m_window_expired_total_ = metrics_registry_->GetCounter("replication.window_expired_total");
        m_retry_total_ = metrics_registry_->GetCounter("replication.retry_total");
    }
    KVCM_LOG_INFO("ReplicationTrigger constructed: enabled=%d max_concurrency=%d batch_size=%d min_remaining_ms=%ld "
                  "fallback_grace_ms=%ld mark_dedup_capacity=%ld queue_capacity=%d audit_enabled=%d",
                  enabled_ ? 1 : 0,
                  max_concurrency_,
                  batch_size_,
                  static_cast<long>(min_remaining_ms_),
                  static_cast<long>(fallback_grace_ms_),
                  static_cast<long>(mark_dedup_capacity_),
                  queue_capacity_,
                  MigrationAuditEnabled() ? 1 : 0);
}

ReplicationTrigger::~ReplicationTrigger() { Stop(); }

void ReplicationTrigger::Start() {
    if (!enabled_) {
        KVCM_LOG_INFO("ReplicationTrigger not started: kvcm.replication.enabled is false");
        return;
    }
    bool expected = false;
    if (!running_.compare_exchange_strong(expected, true)) {
        return; // already running
    }
    RegisterReplicaTerminalCallback();
    // 先刷新一次再进周期循环，避免启动后第一秒读路径看到的还是空快照。
    RefreshDrainingSnapshot();
    snapshot_loop_ = LoopThread::CreateLoopThread(
        [this]() { RefreshDrainingSnapshot(); }, kSnapshotLoopIntervalUs, "kvcm_replication_snapshot", false);
    worker_thread_ = std::thread([this]() { WorkerLoop(); });
    KVCM_LOG_INFO("ReplicationTrigger started: draining_storage_count=%zu max_concurrency=%d batch_size=%d",
                  GetSnapshot()->first_seen_ms.size(),
                  max_concurrency_,
                  batch_size_);
}

void ReplicationTrigger::Stop() {
    bool expected = true;
    if (!running_.compare_exchange_strong(expected, false)) {
        return; // not running
    }
    if (migration_manager_ != nullptr) {
        migration_manager_->SetReplicaTerminalFailureCallback(nullptr);
    }
    if (snapshot_loop_ != nullptr) {
        snapshot_loop_->Stop();
        snapshot_loop_.reset();
    }
    queue_cv_.notify_all();
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }
    // 内存态不跨 leader 恢复：切主后由新 leader 重新观察排空状态并重新打标。
    PublishSnapshot(std::make_shared<DrainingSnapshot>());
    ClearMarksAndQueue();
    KVCM_LOG_INFO("ReplicationTrigger stopped");
}

void ReplicationTrigger::RegisterReplicaTerminalCallback() {
    if (migration_manager_ == nullptr) {
        return;
    }
    std::weak_ptr<ReplicationTrigger> weak_self = weak_from_this();
    migration_manager_->SetReplicaTerminalFailureCallback(
        [weak_self](const std::string &instance_id, int64_t block_key, const std::string &src_location_id) {
            if (auto self = weak_self.lock()) {
                self->EraseDedup(instance_id, block_key, src_location_id);
            }
        });
}

std::shared_ptr<const ReplicationTrigger::DrainingSnapshot> ReplicationTrigger::GetSnapshot() const {
    std::shared_lock<std::shared_mutex> lock(snapshot_mutex_);
    return snapshot_;
}

void ReplicationTrigger::PublishSnapshot(std::shared_ptr<const DrainingSnapshot> next) {
    std::shared_ptr<const DrainingSnapshot> retired;
    {
        std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
        retired = std::move(snapshot_);
        snapshot_ = std::move(next);
    }
    // 旧快照可能在这里才真正析构，放到锁外避免读侧被释放开销阻塞。
    retired.reset();
}

void ReplicationTrigger::RefreshDrainingSnapshot() {
    if (data_storage_manager_ == nullptr) {
        return;
    }
    const int64_t now_ms = TimestampUtil::GetCurrentTimeMs();
    const std::shared_ptr<const DrainingSnapshot> previous = GetSnapshot();
    auto next = std::make_shared<DrainingSnapshot>();
    for (const auto &storage_name : data_storage_manager_->GetAllStorageNames()) {
        // HasDrainingNodes 只读后端的内存缓存态，未注册的 storage 直接返回 false。
        if (!data_storage_manager_->HasDrainingNodes(storage_name)) {
            continue;
        }
        // 仍在排空的 storage 继承首次观察时刻，新出现的打当前时间。
        int64_t first_seen_ms = now_ms;
        if (previous != nullptr) {
            const auto iter = previous->first_seen_ms.find(storage_name);
            if (iter != previous->first_seen_ms.end()) {
                first_seen_ms = iter->second;
            }
        }
        next->first_seen_ms.emplace(storage_name, first_seen_ms);
    }

    if (previous != nullptr && previous->first_seen_ms == next->first_seen_ms) {
        return; // 集合与首次观察时刻都未变化，读侧继续复用旧快照
    }
    const bool became_empty = next->first_seen_ms.empty();
    const std::size_t draining_count = next->first_seen_ms.size();
    PublishSnapshot(std::move(next));
    if (became_empty) {
        // 排空窗口结束：去重键与排队任务都失去意义，一起清掉。
        ClearMarksAndQueue();
        KVCM_LOG_INFO("ReplicationTrigger draining snapshot became empty, cleared marks and queued tasks");
    } else {
        KVCM_LOG_INFO("ReplicationTrigger draining snapshot published, draining_storage_count=%zu", draining_count);
    }
}

void ReplicationTrigger::ClearMarksAndQueue() {
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        mark_dedup_.clear();
        pending_tasks_.clear();
        queue_.clear();
        ++generation_;
    }
    if (metrics_enabled_) {
        m_queue_depth_ = 0.0;
    }
}

ReplicationTrigger::EnqueueResult ReplicationTrigger::EnqueueTask(ReplicationTask task) {
    EnqueueResult result = EnqueueResult::kDropped;
    std::size_t depth = 0;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        depth = queue_.size();
        if (!running_.load(std::memory_order_relaxed)) {
            return EnqueueResult::kDropped;
        }
        DedupKey key = TaskKey(task);
        if (mark_dedup_.count(key) > 0) {
            // 已经标记过。成功态是粘性的：否则热块每次被读都会重新入队并白白消耗一次提交准入。
            result = EnqueueResult::kDuplicate;
        } else if (pending_tasks_.size() >= static_cast<std::size_t>(queue_capacity_)) {
            result = EnqueueResult::kDropped;
        } else if (static_cast<int64_t>(mark_dedup_.size()) >= mark_dedup_capacity_) {
            // 去重表满时丢弃新标记，不淘汰既有键：淘汰会让已复制的热块重新入队。
            result = EnqueueResult::kDropped;
        } else {
            mark_dedup_.insert(key);
            pending_tasks_.insert(std::move(key));
            task.generation = generation_;
            queue_.push_back(std::move(task));
            depth = queue_.size();
            result = EnqueueResult::kAccepted;
        }
    }
    // 解锁后再 notify，避免被唤醒线程立刻撞在还没释放的锁上。
    if (result == EnqueueResult::kAccepted) {
        queue_cv_.notify_one();
    }
    if (metrics_enabled_) {
        if (result == EnqueueResult::kAccepted) {
            ++m_marked_total_;
        } else if (result == EnqueueResult::kDropped) {
            ++m_mark_dropped_total_;
        }
        m_queue_depth_ = static_cast<double>(depth);
    }
    return result;
}

void ReplicationTrigger::FinishTask(const ReplicationTask &task, bool keep_mark) {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    if (task.generation != generation_) {
        return;
    }
    const auto key = TaskKey(task);
    pending_tasks_.erase(key);
    if (!keep_mark) {
        mark_dedup_.erase(key);
    }
}

void ReplicationTrigger::EraseDedup(const std::string &instance_id,
                                    int64_t block_key,
                                    const std::string &src_location_id) {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    mark_dedup_.erase(DedupKey{instance_id, block_key, src_location_id});
}

bool ReplicationTrigger::RetryTask(ReplicationTask task, const char *reason) {
    const bool first_retry = task.retry_count++ == 0;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (!running_.load(std::memory_order_relaxed) || task.generation != generation_ ||
            pending_tasks_.count(TaskKey(task)) == 0) {
            return false;
        }
        // The original admission owns a pending slot even if new reads arrived
        // while SubmitReplicaBatch was executing. Never drop an admitted retry.
        queue_.push_back(task);
        if (metrics_enabled_) {
            m_queue_depth_ = static_cast<double>(queue_.size());
        }
    }
    if (metrics_enabled_) {
        ++m_retry_total_;
    }
    if (first_retry) {
        LogMigrationAudit(
            "replica_deferred", task.instance_id, task.block_key, task.trace_id, [&](MigrationAuditWriter &writer) {
                AuditString(writer, "src_location_id", task.src_location_id);
                AuditString(writer, "reason", reason);
                AuditSpecs(writer, "source_specs", task.src_specs);
            });
    }
    return true;
}

void ReplicationTrigger::OnBackendCacheLocationsServed(const std::string &instance_id,
                                                       const KeyVector &query_keys,
                                                       const LocationsPerKey &locations_per_key,
                                                       const std::string &trace_id) {
    if (!running_.load(std::memory_order_relaxed)) {
        return;
    }
    const auto snapshot = GetSnapshot();
    if (snapshot == nullptr || snapshot->first_seen_ms.empty()) {
        return; // Avoid flattening ordinary reads when no storage is draining.
    }
    KeyVector flattened_keys;
    CacheLocationVector flattened_locations;
    flattened_keys.reserve(query_keys.size());
    flattened_locations.reserve(query_keys.size());
    const std::size_t count = std::min(query_keys.size(), locations_per_key.size());
    for (std::size_t i = 0; i < count; ++i) {
        for (const auto &location : locations_per_key[i]) {
            flattened_keys.push_back(query_keys[i]);
            flattened_locations.push_back(location);
        }
    }
    OnCacheLocationsServed(instance_id, flattened_keys, flattened_locations, trace_id);
}

void ReplicationTrigger::OnCacheLocationsServed(const std::string &instance_id,
                                                const KeyVector &query_keys,
                                                const CacheLocationVector &cache_locations,
                                                const std::string &trace_id) {
    if (!running_.load(std::memory_order_relaxed)) {
        return;
    }
    const std::shared_ptr<const DrainingSnapshot> snapshot = GetSnapshot();
    if (snapshot == nullptr || snapshot->first_seen_ms.empty()) {
        return; // 常态：没有正在排空的 storage，读路径到此结束
    }
    if (data_storage_manager_ == nullptr) {
        return;
    }
    const std::size_t count = std::min(query_keys.size(), cache_locations.size());

    struct Candidate {
        int64_t block_key = 0;
        const CacheLocation *location = nullptr;
        int64_t first_seen_ms = 0;
    };
    // 按 storage 归集，使得每个排空中的 storage 只发一次批量 deadline 查询。
    std::unordered_map<std::string, std::vector<std::size_t>> by_storage;
    std::vector<Candidate> candidates;
    for (std::size_t i = 0; i < count; ++i) {
        const auto &location = cache_locations[i];
        if (!location || location->id().empty() || location->status() != CLS_SERVING ||
            location->location_specs().empty()) {
            continue;
        }
        // 一个 location 的所有 spec 必然落在同一个 backend hostname 上，取第一个即可。
        std::string_view host;
        if (!StandardUri::ExtractHostName(std::string_view(location->location_specs().front().uri()), host)) {
            continue;
        }
        const auto iter = snapshot->first_seen_ms.find(std::string(host));
        if (iter == snapshot->first_seen_ms.end()) {
            continue; // 顺带过滤掉非 PACE storage
        }
        by_storage[iter->first].push_back(candidates.size());
        candidates.push_back({query_keys[i], location.get(), iter->second});
    }
    if (candidates.empty()) {
        return;
    }

    for (const auto &[storage_name, indexes] : by_storage) {
        // 展平所有 spec URI 做一次批量查询；view 指向 CacheLocation 内部字符串，
        // 仅在本次同步调用期间有效（与 MightExist 同一契约）。
        std::vector<std::string_view> uris;
        std::vector<std::pair<std::size_t, std::size_t>> ranges;
        ranges.reserve(indexes.size());
        for (const std::size_t candidate_index : indexes) {
            const auto &specs = candidates[candidate_index].location->location_specs();
            const std::size_t begin = uris.size();
            for (const auto &spec : specs) {
                uris.push_back(std::string_view(spec.uri()));
            }
            ranges.emplace_back(begin, uris.size());
        }
        const auto deadlines = data_storage_manager_->GetDrainingDeadlineMs(storage_name, uris);
        if (deadlines.size() != uris.size()) {
            continue; // 后端答不上来：保守方向是「不要动手」
        }
        for (std::size_t r = 0; r < indexes.size(); ++r) {
            const auto &candidate = candidates[indexes[r]];
            int64_t deadline_ms = 0;
            for (std::size_t u = ranges[r].first; u < ranges[r].second; ++u) {
                if (deadlines[u] == 0) {
                    continue; // 该 spec 所在节点未排空
                }
                // -1 表示正在排空但截止时间未知（Meta 版本过旧），用本地首次观察时刻兜底。
                const int64_t resolved = deadlines[u] > 0 ? deadlines[u] : candidate.first_seen_ms + fallback_grace_ms_;
                deadline_ms = deadline_ms == 0 ? resolved : std::min(deadline_ms, resolved);
            }
            if (deadline_ms <= 0) {
                continue; // 没有任何 spec 落在排空节点上
            }
            ReplicationTask task;
            task.instance_id = instance_id;
            task.block_key = candidate.block_key;
            task.src_location_id = candidate.location->id();
            task.storage_name = storage_name;
            task.deadline_ms = deadline_ms;
            task.enqueue_time_ms = TimestampUtil::GetCurrentTimeMs();
            task.trace_id = trace_id;
            task.src_specs = candidate.location->location_specs();
            task.src_create_time = candidate.location->create_time();
            const auto enqueue_result = EnqueueTask(std::move(task));
            if (enqueue_result != EnqueueResult::kDuplicate) {
                LogMigrationAudit(
                    "replica_candidate", instance_id, candidate.block_key, trace_id, [&](MigrationAuditWriter &writer) {
                        AuditString(writer, "src_location_id", candidate.location->id());
                        AuditString(writer,
                                    "result",
                                    enqueue_result == EnqueueResult::kAccepted ? "enqueued"
                                                                               : "queue_or_dedup_capacity");
                        writer.Key("deadline_ms");
                        writer.Int64(deadline_ms);
                        AuditSpecs(writer, "source_specs", candidate.location->location_specs());
                    });
            }
        }
    }
}

void ReplicationTrigger::WorkerLoop() {
    while (running_.load(std::memory_order_acquire)) {
        std::vector<ReplicationTask> batch;
        std::size_t remaining_depth = 0;
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            queue_cv_.wait_for(
                lock, kWorkerIdleWait, [this] { return !queue_.empty() || !running_.load(std::memory_order_relaxed); });
            if (!running_.load(std::memory_order_acquire)) {
                break;
            }
            if (queue_.empty()) {
                continue;
            }
            const std::size_t take =
                std::min<std::size_t>(static_cast<std::size_t>(std::min(batch_size_, max_concurrency_)), queue_.size());
            batch.reserve(take);
            for (std::size_t i = 0; i < take; ++i) {
                batch.push_back(std::move(queue_.front()));
                queue_.pop_front();
            }
            remaining_depth = queue_.size();
        }
        if (metrics_enabled_) {
            m_queue_depth_ = static_cast<double>(remaining_depth);
        }
        if (SubmitBatch(std::move(batch))) {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            queue_cv_.wait_for(
                lock, kAdmissionRetryDelay, [this] { return !running_.load(std::memory_order_acquire); });
        }
    }
}

bool ReplicationTrigger::SubmitBatch(std::vector<ReplicationTask> batch) {
    if (batch.empty() || migration_manager_ == nullptr) {
        for (const auto &task : batch) {
            FinishTask(task, false);
        }
        return false;
    }
    const int64_t now_ms = TimestampUtil::GetCurrentTimeMs();
    std::vector<MigrationManager::MigrationRequest> requests;
    // 与 requests 逐项对齐，用于把逐项 ErrorCode 映射回对应的去重键。
    std::vector<ReplicationTask> submitted_tasks;
    requests.reserve(batch.size());
    submitted_tasks.reserve(batch.size());
    std::size_t window_expired = 0;
    std::string trace_id;
    for (auto &task : batch) {
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            if (task.generation != generation_) {
                continue;
            }
        }
        // 窗口截断必须在任何分配之前完成：否则 SIGKILL 边界上会留下已分配却从未拷贝的目标 GA。
        if (task.deadline_ms <= now_ms || task.deadline_ms - now_ms < min_remaining_ms_) {
            LogMigrationAudit(
                "replica_skipped", task.instance_id, task.block_key, task.trace_id, [&](MigrationAuditWriter &writer) {
                    AuditString(writer, "src_location_id", task.src_location_id);
                    AuditString(writer, "reason", "draining_window_too_short");
                    writer.Key("remaining_ms");
                    writer.Int64(task.deadline_ms - now_ms);
                    writer.Key("min_remaining_ms");
                    writer.Int64(min_remaining_ms_);
                    AuditSpecs(writer, "source_specs", task.src_specs);
                });
            ++window_expired;
            FinishTask(task, false);
            continue;
        }
        MigrationManager::MigrationRequest request;
        request.instance_id = task.instance_id;
        request.block_key = task.block_key;
        request.src_location_id = task.src_location_id;
        // 源与目标是同一个 storage：副本落在同一 PACE 集群内的另一个 Provider 节点上。
        request.src_storage_name = task.storage_name;
        request.dst_storage_name = task.storage_name;
        request.retention = MigrationRetention::MIGRATION_RETENTION_KEEP_BOTH;
        request.copy_execution_mode = MigrationCopyExecutionMode::SYNC;
        request.is_replica_request = true;
        request.src_specs = task.src_specs; // Retain the source snapshot for admission retries.
        request.src_create_time = task.src_create_time;
        if (trace_id.empty() && !task.trace_id.empty()) {
            trace_id = "replica_request/" + task.trace_id;
        }
        submitted_tasks.push_back(std::move(task));
        requests.push_back(std::move(request));
    }
    if (window_expired > 0) {
        if (metrics_enabled_) {
            m_window_expired_total_ += window_expired;
        }
        KVCM_LOG_INFO("ReplicationTrigger dropped %zu task(s) whose draining window is shorter than %ld ms",
                      window_expired,
                      static_cast<long>(min_remaining_ms_));
    }
    if (requests.empty()) {
        return false;
    }

    if (trace_id.empty()) {
        trace_id = "replica_request";
    }
    const auto results = migration_manager_->SubmitReplicaBatch(
        trace_id,
        std::move(requests),
        MigrationManager::CopyConcurrencyLimit("", static_cast<std::size_t>(max_concurrency_)));
    bool retry_pending = false;
    for (std::size_t i = 0; i < submitted_tasks.size(); ++i) {
        const ErrorCode ec = i < results.size() ? results[i] : EC_ERROR;
        auto &task = submitted_tasks[i];
        if (ec == EC_OK) {
            FinishTask(task, true); // Accepted: retain this source location's mark until terminal failure.
            continue;
        }
        if (ec == EC_EXIST || ec == EC_OUT_OF_LIMIT) {
            // MigrationManager serializes by block. An active copy may belong
            // to ANOTHER source; busy/full never proves this source was copied.
            retry_pending =
                RetryTask(std::move(task), ec == EC_EXIST ? "block_busy" : "concurrency_limit") || retry_pending;
            continue;
        }
        LogMigrationAudit("replica_submit_rejected",
                          task.instance_id,
                          task.block_key,
                          task.trace_id,
                          [&](MigrationAuditWriter &writer) {
                              AuditString(writer, "src_location_id", task.src_location_id);
                              writer.Key("error_code");
                              writer.Int(static_cast<int>(ec));
                          });
        FinishTask(task, false);
    }
    return retry_pending;
}

} // namespace kv_cache_manager
