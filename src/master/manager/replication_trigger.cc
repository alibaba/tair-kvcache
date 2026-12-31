#include "src/master/manager/replication_trigger.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <deque>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/master/common/env_util.h"
#include "src/master/common/logger.h"
#include "src/master/common/loop_thread.h"
#include "src/master/common/standard_uri.h"
#include "src/master/common/timestamp_util.h"
#include "src/master/config/migration_strategy.h"
#include "src/master/data_storage/data_storage_manager.h"
#include "src/master/manager/migration_manager.h"
#include "src/master/manager/replication_audit.h"
#include "src/master/meta/cache_location.h"

namespace kv_cache_manager {

namespace {

// 排空快照刷新周期。1s 粒度对分钟量级的宽限窗口足够，且每次刷新只是遍历已注册
// storage 并读后端的内存缓存态，不产生 I/O。
constexpr int64_t kSnapshotLoopIntervalUs = 1000 * 1000;
constexpr auto kInitialConflictBackoff = std::chrono::milliseconds(100);
constexpr auto kMaxConflictBackoff = std::chrono::milliseconds(1000);
constexpr uint32_t kMaxConflictRetries = 5;

constexpr bool kDefaultEnabled = false;
// 高吞吐默认：大节点排空窗口内复制热块需较高并发；须与 kvcm.schedule_plan_migration_worker_budget
// 联动（副本同步 Copy 共享该预算），后者默认亦为 16。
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
    if (key.hash != 0) {
        return key.hash; // 热路径在锁外算好，锁内不再做字符串哈希
    }
    const std::size_t instance_hash = std::hash<std::string>{}(key.instance_id);
    const std::size_t block_hash = std::hash<int64_t>{}(key.block_key);
    const std::size_t location_hash = std::hash<std::string>{}(key.src_location_id);
    // 乘法打散后再异或，避免 (a, b) 与 (b, a) 之类的对称输入撞桶。
    return instance_hash ^ (block_hash * 0x9e3779b97f4a7c15ULL) ^ (location_hash * 0xc2b2ae3d27d4eb4fULL);
}

ReplicationTrigger::DedupKey ReplicationTrigger::MakeDedupKey(const std::string &instance_id,
                                                              int64_t block_key,
                                                              const std::string &src_location_id) {
    DedupKey key{instance_id, block_key, src_location_id, 0};
    key.hash = DedupKeyHash{}(key);
    return key;
}

std::size_t ReplicationTrigger::ShardedKeySet::count(const DedupKey &key) const {
    std::lock_guard<std::mutex> lock(mutexes_[ShardIndex(key)]);
    return sets_[ShardIndex(key)].count(key);
}

bool ReplicationTrigger::ShardedKeySet::insert(const DedupKey &key) {
    std::lock_guard<std::mutex> lock(mutexes_[ShardIndex(key)]);
    if (!sets_[ShardIndex(key)].insert(key).second) {
        return false;
    }
    total_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

std::size_t ReplicationTrigger::ShardedKeySet::erase(const DedupKey &key) {
    std::lock_guard<std::mutex> lock(mutexes_[ShardIndex(key)]);
    return EraseLocked(key);
}

std::size_t ReplicationTrigger::ShardedKeySet::EraseLocked(const DedupKey &key) {
    const std::size_t removed = sets_[ShardIndex(key)].erase(key);
    Release(removed);
    return removed;
}

std::size_t ReplicationTrigger::ShardedKeySet::Reserve(std::size_t want, std::size_t capacity) {
    std::size_t used = total_.load(std::memory_order_relaxed);
    while (want != 0 && used < capacity) {
        const std::size_t granted = std::min(want, capacity - used);
        if (total_.compare_exchange_weak(used, used + granted, std::memory_order_relaxed)) {
            return granted;
        }
    }
    return 0;
}

void ReplicationTrigger::ShardedKeySet::Release(std::size_t count) {
    if (count > 0) {
        [[maybe_unused]] const auto before = total_.fetch_sub(count, std::memory_order_relaxed);
        assert(before >= count);
    }
}

ReplicationTrigger::ReplicationTrigger(std::shared_ptr<MigrationManager> migration_manager,
                                       std::shared_ptr<DataStorageManager> data_storage_manager,
                                       std::shared_ptr<MetricsRegistry> metrics_registry)
    : migration_manager_(std::move(migration_manager))
    , data_storage_manager_(std::move(data_storage_manager))
    , metrics_registry_(std::move(metrics_registry))
    , enabled_(ReadBoolEnv("kvcm.replication.enabled", "kvcm_replication_enabled", kDefaultEnabled))
    , max_concurrency_(ReadBoundedInt32(
          "kvcm.replication.max_concurrency", "kvcm_replication_max_concurrency", kDefaultMaxConcurrency, 1, 256))
    , batch_size_(
          ReadBoundedInt32("kvcm.replication.batch_size", "kvcm_replication_batch_size", kDefaultBatchSize, 1, 1024))
    , prepare_workers_(
          ReadBoundedInt32("kvcm.replication.prepare_workers", "kvcm_replication_prepare_workers", 1, 1, 16))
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
    , snapshot_(std::make_shared<DrainingSnapshot>(std::make_shared<AdmissionGeneration>())) {
    if (metrics_registry_ != nullptr) {
        metrics_enabled_ = true;
        m_marked_total_ = metrics_registry_->GetCounter("replication.marked_total");
        m_mark_dropped_total_ = metrics_registry_->GetCounter("replication.mark_dropped_total");
        m_queue_depth_ = metrics_registry_->GetGauge("replication.queue_depth");
        m_window_expired_total_ = metrics_registry_->GetCounter("replication.window_expired_total");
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
                  ReplicationAuditEnabled() ? 1 : 0);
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
    RegisterReplicaMarkReleaseCallback();
    // 先刷新一次再进周期循环，避免启动后第一秒读路径看到的还是空快照。
    RefreshDrainingSnapshot();
    snapshot_loop_ = LoopThread::CreateLoopThread(
        [this]() { RefreshDrainingSnapshot(); }, kSnapshotLoopIntervalUs, "kvcm_replication_snapshot", false);
    // Preparation can wait for allocation RPCs. All workers share the existing
    // MigrationManager admission, so parallel preparation does not enlarge the
    // active-location limit or reserve capacity outside that admission.
    worker_threads_.reserve(prepare_workers_);
    for (int32_t i = 0; i < prepare_workers_; ++i) {
        worker_threads_.emplace_back([this]() { WorkerLoop(); });
    }
    KVCM_LOG_INFO("ReplicationTrigger started: draining_storage_count=%zu max_concurrency=%d batch_size=%d",
                  GetSnapshot()->first_seen_ms.size(),
                  max_concurrency_,
                  batch_size_);
    // 副本走同步 Copy，与常规迁移共享 SchedulePlanExecutor 的 migration worker 预算。
    // 只调大 max_concurrency 而不同步调大 kvcm.schedule_plan_migration_worker_budget，
    // 多出的副本会占着目标 GA / CLS_WRITING 元数据在底层排队，并阻塞常规冷热迁移。
    KVCM_LOG_INFO("ReplicationTrigger: max_concurrency must be tuned together with "
                  "kvcm.schedule_plan_migration_worker_budget (shared sync-copy executor budget); "
                  "raising it alone queues replicas and blocks regular migration");
}

void ReplicationTrigger::Stop() {
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (!running_.exchange(false, std::memory_order_acq_rel)) {
            return;
        }
    }
    queue_cv_.notify_all();
    if (migration_manager_ != nullptr) {
        migration_manager_->WakeReplicaCapacityWaiters();
        migration_manager_->SetReplicaMarkReleaseCallback(nullptr);
    }
    if (snapshot_loop_ != nullptr) {
        snapshot_loop_->Stop();
        snapshot_loop_.reset();
    }
    for (auto &worker : worker_threads_) {
        if (worker.joinable())
            worker.join();
    }
    worker_threads_.clear();
    ResetDrainingState();
    retired_admissions_.clear();
    KVCM_LOG_INFO("ReplicationTrigger stopped");
}

void ReplicationTrigger::RegisterReplicaMarkReleaseCallback() {
    if (migration_manager_ == nullptr) {
        return;
    }
    std::weak_ptr<ReplicationTrigger> weak_self = weak_from_this();
    migration_manager_->SetReplicaMarkReleaseCallback([weak_self](const std::string &instance_id,
                                                                  int64_t block_key,
                                                                  const std::string &src_location_id,
                                                                  uint64_t generation) {
        if (auto self = weak_self.lock()) {
            self->EraseDedup(instance_id, block_key, src_location_id, generation);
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
        retired = std::exchange(snapshot_, std::move(next));
        has_draining_.store(!snapshot_->first_seen_ms.empty(), std::memory_order_relaxed);
    }
}

void ReplicationTrigger::RefreshDrainingSnapshot() {
    retired_admissions_.erase(std::remove_if(retired_admissions_.begin(),
                                             retired_admissions_.end(),
                                             [](const auto &admission) { return admission.use_count() == 1; }),
                              retired_admissions_.end());
    if (data_storage_manager_ == nullptr) {
        return;
    }
    const int64_t now_ms = TimestampUtil::GetCurrentTimeMs();
    const auto previous = GetSnapshot();
    auto next = std::make_shared<DrainingSnapshot>(previous->admission);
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

    if (previous->first_seen_ms == next->first_seen_ms) {
        return;
    }
    const std::size_t draining_count = next->first_seen_ms.size();
    if (draining_count == 0) {
        ResetDrainingState();
        KVCM_LOG_INFO("ReplicationTrigger draining snapshot became empty, cleared marks and queued tasks");
    } else {
        PublishSnapshot(std::move(next));
        KVCM_LOG_INFO("ReplicationTrigger draining snapshot published, draining_storage_count=%zu", draining_count);
    }
}

void ReplicationTrigger::ResetDrainingState() {
    auto next = std::make_shared<DrainingSnapshot>(std::make_shared<AdmissionGeneration>());
    std::shared_ptr<const DrainingSnapshot> retired;
    std::deque<ReplicationTask> retired_queue;
    decltype(delayed_retries_) retired_retries;
    {
        std::lock_guard<std::mutex> queue_lock(queue_mutex_);
        std::unique_lock<std::shared_mutex> snapshot_lock(snapshot_mutex_);
        next->admission->id = generation_.load(std::memory_order_relaxed) + 1;
        retired = std::exchange(snapshot_, std::move(next));
        queue_.swap(retired_queue);
        delayed_retries_.swap(retired_retries);
        generation_.store(snapshot_->admission->id, std::memory_order_release);
        has_draining_.store(false, std::memory_order_relaxed);
        if (metrics_enabled_) {
            m_queue_depth_ = 0.0;
        }
    }
    retired_admissions_.push_back(retired->admission);
}

ReplicationTrigger::DedupKey ReplicationTrigger::TaskKey(const ReplicationTask &task) {
    return MakeDedupKey(task.instance_id, task.block_key, task.src_location_id);
}

void ReplicationTrigger::FinishTask(AdmissionGeneration &admission, const ReplicationTask &task, bool keep_mark) {
    if (task.generation != admission.id) {
        return;
    }
    const auto key = TaskKey(task);
    std::lock_guard<std::mutex> lock(admission.mutexes[ShardedKeySet::ShardIndex(key)]);
    admission.pending.EraseLocked(key);
    if (!keep_mark) {
        admission.marks.EraseLocked(key);
    }
}

bool ReplicationTrigger::RetryTask(const AdmissionGeneration &admission, const ReplicationTask &task) {
    if (task.retry_count >= kMaxConflictRetries || task.generation != admission.id ||
        admission.pending.count(TaskKey(task)) == 0) {
        return false;
    }
    const auto delay = std::min(kInitialConflictBackoff * (1 << task.retry_count), kMaxConflictBackoff);
    auto retry = task;
    ++retry.retry_count;
    bool earlier;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (!running_.load(std::memory_order_relaxed) ||
            task.generation != generation_.load(std::memory_order_relaxed)) {
            return false;
        }
        const auto due = std::chrono::steady_clock::now() + delay;
        earlier = delayed_retries_.empty() || due < delayed_retries_.begin()->first;
        delayed_retries_.emplace(due, std::move(retry));
        if (metrics_enabled_) {
            m_queue_depth_ = static_cast<double>(queue_.size() + delayed_retries_.size());
        }
    }
    if (earlier) {
        queue_cv_.notify_all();
    }
    if (task.retry_count == 0) {
        LogReplicationAudit(
            "replica_deferred", task.instance_id, task.block_key, task.trace_id, [&](ReplicationAuditWriter &writer) {
                AuditString(writer, "src_location_id", task.src_location_id);
                AuditString(writer, "reason", "block_busy");
                AuditSpecs(writer, "source_specs", task.src_specs);
            });
    }
    return true;
}

void ReplicationTrigger::PromoteReadyRetriesLocked(std::chrono::steady_clock::time_point now) {
    size_t moved = 0;
    while (moved < static_cast<size_t>(batch_size_) && !delayed_retries_.empty() &&
           delayed_retries_.begin()->first <= now) {
        auto retry = delayed_retries_.extract(delayed_retries_.begin());
        queue_.push_back(std::move(retry.mapped()));
        ++moved;
    }
}

void ReplicationTrigger::EraseDedup(const std::string &instance_id,
                                    int64_t block_key,
                                    const std::string &src_location_id,
                                    uint64_t generation) {
    const auto snapshot = GetSnapshot();
    if (snapshot->admission->id == generation) {
        snapshot->admission->marks.erase(MakeDedupKey(instance_id, block_key, src_location_id));
    }
}

void ReplicationTrigger::MarkServedLocations(const std::string &instance_id,
                                             const DrainingSnapshot &snapshot,
                                             const std::vector<std::pair<int64_t, const CacheLocation *>> &served,
                                             const std::string &trace_id) {
    auto &state = *snapshot.admission;
    if (data_storage_manager_ == nullptr || state.id != generation_.load(std::memory_order_acquire)) {
        return;
    }
    const int64_t now_ms = TimestampUtil::GetCurrentTimeMs();

    struct Candidate {
        int64_t block_key = 0;
        const CacheLocation *location = nullptr;
        int64_t first_seen_ms = 0;
    };
    // 按 storage 归集，使得每个排空中的 storage 只发一次批量 deadline 查询。
    std::unordered_map<std::string, std::vector<std::size_t>> by_storage;
    std::vector<Candidate> candidates;
    for (const auto &[block_key, location] : served) {
        if (!location || location->id().empty() || location->status() != CLS_SERVING || !location->HasSpecs()) {
            continue;
        }
        // 一个 location 的所有 spec 必然落在同一个 backend hostname 上，取第一个即可。
        // 先走 storage 的零拷贝快路径，不支持时再退回重组 URI 解析。uri_scratch 必须活到
        // 本次迭代结束，因为 host 有可能借它。
        std::string uri_scratch;
        std::string_view host;
        if (!location->TryGetSpecHostName(0, host) &&
            !StandardUri::ExtractHostName(location->SpecUriView(0, uri_scratch), host)) {
            continue;
        }
        const auto iter = snapshot.first_seen_ms.find(std::string(host));
        if (iter == snapshot.first_seen_ms.end()) {
            continue; // 顺带过滤掉不支持排空语义的 storage
        }
        by_storage[iter->first].push_back(candidates.size());
        candidates.push_back({block_key, location, iter->second});
    }
    if (candidates.empty()) {
        return;
    }

    // 一次读请求只做两次「查重 + 准入」临界区，而不是每个候选两次。phase 1 在锁外解析截止时间
    // 并做窗口预检，phase 2 批量预筛去重，phase 3 只为新候选深拷贝源快照，phase 4 批量复核并
    // 入队。预筛只是优化：phase 2 与 phase 4 之间锁被放开过，权威判定始终在 phase 4。
    struct Admission {
        std::size_t candidate_index = 0;
        std::string_view storage_name;
        int64_t deadline_ms = 0;
        bool wants_task = false;
        DedupKey key; // 锁外构造并算好哈希，临界区内不再分配、不再做字符串哈希
        // 落在排空节点上的 spec 下标。只有这些 spec 需要搬迁，其余 spec 留在源 location。
        std::vector<std::uint32_t> moved_spec_indexes;
        ReplicationTask task;
        EnqueueResult result = EnqueueResult::kDuplicate;
    };
    std::vector<Admission> admissions;
    admissions.reserve(candidates.size());
    // 逐候选复用的暂存缓冲：capacity 跨候选、跨 storage 保留，未通过窗口检查的候选
    // 不产生任何分配。通过者才拷入 Admission，而那批候选本来就要深拷贝源快照。
    std::vector<std::uint32_t> draining_indexes;

    for (const auto &[storage_name, indexes] : by_storage) {
        // 每个候选一段 [begin, end) 的 spec 区间；两条查询路径共用后面的「解析 -1 + 取最小」逻辑。
        std::vector<std::pair<std::size_t, std::size_t>> ranges;
        ranges.reserve(indexes.size());
        std::vector<int64_t> deadlines;
        bool resolved_by_specs = false;
        // 零拷贝快路径：后端能直接吃 spec storage 时就不重组 URI。排空期间绝大多数读仍落在
        // 健康节点上，为它们逐 spec 重组 URI（紧凑存储要拼串）是纯开销。
        if (data_storage_manager_->SupportsGetDrainingDeadlineMsSpecs(storage_name)) {
            std::vector<const LocationSpecStorage *> storages;
            storages.reserve(indexes.size());
            std::size_t total_specs = 0;
            bool all_borrowed = true;
            for (const std::size_t candidate_index : indexes) {
                const CacheLocation *location = candidates[candidate_index].location;
                const LocationSpecStorage *spec_storage = location->spec_storage();
                if (spec_storage == nullptr) {
                    all_borrowed = false; // 有候选借不出 spec storage：整批退回 URI 路径
                    break;
                }
                storages.push_back(spec_storage);
                const std::size_t spec_count = location->SpecCount();
                ranges.emplace_back(total_specs, total_specs + spec_count);
                total_specs += spec_count;
            }
            if (all_borrowed) {
                deadlines = data_storage_manager_->GetDrainingDeadlineMsSpecs(storage_name, storages);
                // 长度必须等于展平后的 spec 总数，否则下标对不上，宁可退回 URI 路径。
                resolved_by_specs = deadlines.size() == total_specs;
            }
            if (!resolved_by_specs) {
                ranges.clear();
                deadlines.clear();
            }
        }
        if (!resolved_by_specs) {
            // URI 路径：展平所有 spec URI 做一次批量查询。SpecUriView 返回的 view 要么借自
            // spec storage，要么借 scratch，两者都要活到批量查询返回，因此 scratch 用 deque：
            // push_back 不会让已有元素的引用失效（与 MightExist 同一契约）。
            std::vector<std::string_view> uris;
            std::deque<std::string> uri_scratch;
            for (const std::size_t candidate_index : indexes) {
                const CacheLocation *location = candidates[candidate_index].location;
                const std::size_t begin = uris.size();
                const std::size_t spec_count = location->SpecCount();
                for (std::size_t i = 0; i < spec_count; ++i) {
                    uri_scratch.emplace_back();
                    uris.push_back(location->SpecUriView(i, uri_scratch.back()));
                }
                ranges.emplace_back(begin, uris.size());
            }
            deadlines = data_storage_manager_->GetDrainingDeadlineMs(storage_name, uris);
            if (deadlines.size() != uris.size()) {
                continue; // 后端答不上来：保守方向是「不要动手」
            }
        }
        for (std::size_t r = 0; r < indexes.size(); ++r) {
            const auto &candidate = candidates[indexes[r]];
            int64_t deadline_ms = 0;
            draining_indexes.clear();
            for (std::size_t u = ranges[r].first; u < ranges[r].second; ++u) {
                if (deadlines[u] == 0) {
                    continue; // 该 spec 所在节点未排空
                }
                draining_indexes.push_back(static_cast<std::uint32_t>(u - ranges[r].first));
                // -1 表示正在排空但后端无法给出截止时间，用本地首次观察时刻兜底。
                const int64_t resolved = deadlines[u] > 0 ? deadlines[u] : candidate.first_seen_ms + fallback_grace_ms_;
                // 取最小非零截止时间：本次复制要读全部被搬迁的 spec，最早排空的节点先退出，
                // 窗口由它约束；取 max 会放行「最早源已来不及读完」的复制。
                deadline_ms = deadline_ms == 0 ? resolved : std::min(deadline_ms, resolved);
            }
            if (deadline_ms <= 0) {
                continue; // 没有任何 spec 落在排空节点上
            }
            // 窗口前置拦截：剩余窗口不足就不入队。否则排空末段每次读都会「深拷贝→入队→
            // 丢弃→清键」自旋，刷 CPU/锁与日志。此处不建任务、不清键（键若已存在由提交侧收尾）。
            if (now_ms + min_remaining_ms_ > deadline_ms) {
                continue;
            }
            Admission admission;
            admission.candidate_index = indexes[r];
            admission.storage_name = std::string_view(storage_name);
            admission.deadline_ms = deadline_ms;
            admission.moved_spec_indexes = draining_indexes;
            admission.key = MakeDedupKey(instance_id, candidate.block_key, candidate.location->id());
            admissions.push_back(std::move(admission));
        }
    }
    if (admissions.empty()) {
        return;
    }

    // phase 2：批量预筛，只锁各键所属分片，无全局锁。已标记的热块在此被挡掉，
    // phase 3 就不会为它们深拷贝 spec。预筛只是优化，权威判定在 phase 4。
    if (!running_.load(std::memory_order_relaxed)) {
        return;
    }
    // 按分片归集后每片只取一次锁：否则每候选两次 count 会把「按请求批量」退化回
    // 「按候选取锁」，只是把竞争摊到 16 把锁上，请求尾延迟反而变差。
    std::array<std::vector<std::size_t>, kDedupShardCount> by_shard;
    for (std::size_t i = 0; i < admissions.size(); ++i) {
        by_shard[ShardedKeySet::ShardIndex(admissions[i].key)].push_back(i);
    }
    std::size_t wanted = 0;
    for (std::size_t shard = 0; shard < kDedupShardCount; ++shard) {
        if (by_shard[shard].empty()) {
            continue;
        }
        std::lock_guard<std::mutex> lock(state.mutexes[shard]);
        for (const std::size_t index : by_shard[shard]) {
            Admission &admission = admissions[index];
            if (state.marks.CountLocked(admission.key) == 0 && state.pending.CountLocked(admission.key) == 0) {
                admission.wants_task = true;
                ++wanted;
            }
        }
    }
    if (wanted == 0) {
        return;
    }

    // phase 3：锁外深拷贝，只针对预筛通过的新候选。
    const int64_t enqueue_ms = TimestampUtil::GetCurrentTimeMs();
    for (auto &admission : admissions) {
        if (!admission.wants_task) {
            continue;
        }
        const auto &candidate = candidates[admission.candidate_index];
        ReplicationTask &task = admission.task;
        task.instance_id = instance_id;
        task.block_key = candidate.block_key;
        task.src_location_id = candidate.location->id();
        task.storage_name = std::string(admission.storage_name);
        task.deadline_ms = admission.deadline_ms;
        task.enqueue_time_ms = enqueue_ms;
        task.trace_id = trace_id;
        // 只搬迁排空节点上的 spec。复制完成后 MigrationManager 在一次 targeted RMW 里把这些
        // spec 的新 GA 地址换入源 location，源因此始终单独覆盖整个 block，分片个数不变。
        task.src_specs.reserve(admission.moved_spec_indexes.size());
        for (const std::uint32_t index : admission.moved_spec_indexes) {
            task.src_specs.push_back(candidate.location->CopyLocationSpec(index));
        }
        task.src_create_time = candidate.location->create_time();
        task.src_cache_key_meta = candidate.location->cache_key_meta();
        task.allocation_session_id = candidate.location->allocation_session_id();
    }

    // phase 4：认领。容量按批预留（每请求常数次原子操作，全局上限精确）；每个键的
    // 「复核两个集合 + 同时登记」在其所属片锁内原子完成——两个集合共用片锁，故无需回滚。
    // 入队是随后一次独立的短队列锁，只做 deque push。安全性由「认领已独占该键」保证：
    // 并发批次看到 pending 里已有该键即跳过，不会重复入队。
    if (!running_.load(std::memory_order_relaxed)) {
        return;
    }
    const std::size_t pending_granted = state.pending.Reserve(wanted, static_cast<std::size_t>(queue_capacity_));
    const std::size_t mark_granted = state.marks.Reserve(wanted, static_cast<std::size_t>(mark_dedup_capacity_));
    const std::size_t allowed = std::min(pending_granted, mark_granted);

    std::size_t accepted = 0;
    std::size_t dropped = 0;
    // 同样每片只取一次锁。额度不足时按分片顺序认领，被丢弃的具体项可能与逐候选实现不同，
    // 但受理/丢弃的条数一致；入队仍按 admissions 原序，故队列 FIFO 不变。
    for (std::size_t shard = 0; shard < kDedupShardCount; ++shard) {
        if (by_shard[shard].empty()) {
            continue;
        }
        std::lock_guard<std::mutex> lock(state.mutexes[shard]);
        for (const std::size_t index : by_shard[shard]) {
            Admission &admission = admissions[index];
            if (!admission.wants_task) {
                continue;
            }
            if (state.marks.CountLocked(admission.key) > 0 || state.pending.CountLocked(admission.key) > 0) {
                admission.result = EnqueueResult::kDuplicate; // 判重不占容量，与逐候选实现一致
                continue;
            }
            if (accepted >= allowed) {
                admission.result = EnqueueResult::kDropped;
                ++dropped;
                continue;
            }
            state.marks.InsertLocked(admission.key);
            state.pending.InsertLocked(admission.key);
            admission.task.generation = state.id;
            admission.result = EnqueueResult::kAccepted;
            ++accepted;
        }
    }
    state.pending.Release(pending_granted - accepted);
    state.marks.Release(mark_granted - accepted);

    if (accepted > 0) {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (!running_.load(std::memory_order_relaxed) || state.id != generation_.load(std::memory_order_relaxed)) {
            return;
        }
        for (auto &admission : admissions) {
            if (admission.result == EnqueueResult::kAccepted) {
                queue_.push_back(std::move(admission.task));
            }
        }
        if (metrics_enabled_) {
            m_queue_depth_ = static_cast<double>(queue_.size() + delayed_retries_.size());
        }
    }
    if (accepted > 1 && prepare_workers_ > 1) {
        queue_cv_.notify_all();
    } else if (accepted > 0) {
        queue_cv_.notify_one();
    }
    // 指标本地累加后一次写入：避免逐候选写共享 atomic。
    if (metrics_enabled_) {
        if (accepted > 0) {
            m_marked_total_ += accepted;
        }
        if (dropped > 0) {
            m_mark_dropped_total_ += dropped;
        }
    }
    for (const auto &admission : admissions) {
        if (!admission.wants_task || admission.result == EnqueueResult::kDuplicate) {
            continue;
        }
        const auto &candidate = candidates[admission.candidate_index];
        LogReplicationAudit(
            "replica_candidate", instance_id, candidate.block_key, trace_id, [&](ReplicationAuditWriter &writer) {
                AuditString(writer, "src_location_id", candidate.location->id());
                AuditString(writer,
                            "result",
                            admission.result == EnqueueResult::kAccepted ? "enqueued" : "queue_or_dedup_capacity");
                writer.Key("deadline_ms");
                writer.Int64(admission.deadline_ms);
                // admission.task 已被 move 进队列，读它的 src_specs 只会得到空 vector。
                // 用下标与仍持有的源快照重建实搬子集。两个集合都记，二者之比即放大倍数，
                // 现场据此核对收窄是否生效。
                std::vector<LocationSpec> moved;
                moved.reserve(admission.moved_spec_indexes.size());
                for (const std::uint32_t idx : admission.moved_spec_indexes) {
                    moved.push_back(candidate.location->CopyLocationSpec(idx));
                }
                AuditSpecs(writer, "source_specs", *candidate.location);
                AuditSpecs(writer, "moved_specs", moved);
            });
    }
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
    // 到此才允许分配：query_keys[i] 与 cache_locations[i] 一一对应。
    const std::size_t count = std::min(query_keys.size(), cache_locations.size());
    std::vector<std::pair<int64_t, const CacheLocation *>> served;
    served.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto &location = cache_locations[i];
        if (!location) {
            continue;
        }
        served.emplace_back(query_keys[i], location.get());
    }
    MarkServedLocations(instance_id, *snapshot, served, trace_id);
}

void ReplicationTrigger::OnCacheLocationBatchServed(const std::string &instance_id,
                                                    const KeyVector &query_keys,
                                                    const LocationsPerKey &locations_per_key,
                                                    const std::string &trace_id) {
    if (!running_.load(std::memory_order_relaxed)) {
        return;
    }
    const std::shared_ptr<const DrainingSnapshot> snapshot = GetSnapshot();
    if (snapshot == nullptr || snapshot->first_seen_ms.empty()) {
        return; // 常态：没有正在排空的 storage，读路径到此结束
    }
    // 到此才允许分配：每个 key 的每个候选 location 都展平进 served，因此同一个
    // block key 会出现多次。下游按 (instance_id, block_key, src_location_id) 去重：
    // 同一 block 的不同源 location 各持不相交 spec，须各自入队，不能只留第一个。
    const std::size_t count = std::min(query_keys.size(), locations_per_key.size());
    std::vector<std::pair<int64_t, const CacheLocation *>> served;
    for (std::size_t i = 0; i < count; ++i) {
        for (const auto &location : locations_per_key[i]) {
            if (!location) {
                continue;
            }
            served.emplace_back(query_keys[i], location.get());
        }
    }
    MarkServedLocations(instance_id, *snapshot, served, trace_id);
}

void ReplicationTrigger::WorkerLoop() {
    if (migration_manager_ == nullptr) {
        return;
    }
    for (;;) {
        size_t want;
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            for (;;) {
                if (!running_.load(std::memory_order_relaxed)) {
                    return;
                }
                PromoteReadyRetriesLocked(std::chrono::steady_clock::now());
                if (!queue_.empty()) {
                    want = std::min(static_cast<size_t>(batch_size_), queue_.size());
                    break;
                }
                if (delayed_retries_.empty()) {
                    queue_cv_.wait(lock);
                } else {
                    const auto deadline = delayed_retries_.begin()->first;
                    queue_cv_.wait_until(lock, deadline);
                }
            }
        }
        auto slots = migration_manager_->AcquireReplicaSlots(max_concurrency_, want, running_);
        if (slots.size() == 0) {
            return;
        }
        std::vector<ReplicationTask> batch;
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            if (!running_.load(std::memory_order_relaxed)) {
                return;
            }
            const auto take = std::min(slots.size(), queue_.size());
            batch.reserve(take);
            for (size_t i = 0; i < take; ++i) {
                batch.push_back(std::move(queue_.front()));
                queue_.pop_front();
            }
            if (metrics_enabled_) {
                m_queue_depth_ = static_cast<double>(queue_.size() + delayed_retries_.size());
            }
        }
        SubmitBatch(std::move(batch), &slots);
    }
}

bool ReplicationTrigger::SubmitBatch(std::vector<ReplicationTask> batch, ReplicaSlots *slots) {
    const auto snapshot = GetSnapshot();
    auto &admission = *snapshot->admission;
    if (batch.empty() || migration_manager_ == nullptr) {
        for (const auto &task : batch) {
            FinishTask(admission, task, false);
        }
        return false;
    }
    const int64_t now_ms = TimestampUtil::GetCurrentTimeMs();
    std::vector<MigrationManager::MigrationRequest> requests;
    // 与 requests 逐项对齐，用于把逐项 ErrorCode 映射回对应的任务（含源 location 与重试状态）。
    std::vector<ReplicationTask> submitted_tasks;
    requests.reserve(batch.size());
    submitted_tasks.reserve(batch.size());
    std::size_t window_expired = 0;
    std::string trace_id;
    for (auto &task : batch) {
        if (task.generation != admission.id) {
            continue;
        }
        // 窗口截断必须在任何分配之前完成：否则节点终止的边界上会留下已分配却从未拷贝的目标地址。
        if (task.deadline_ms <= now_ms || task.deadline_ms - now_ms < min_remaining_ms_) {
            LogReplicationAudit("replica_skipped",
                                task.instance_id,
                                task.block_key,
                                task.trace_id,
                                [&](ReplicationAuditWriter &writer) {
                                    AuditString(writer, "src_location_id", task.src_location_id);
                                    AuditString(writer, "reason", "draining_window_too_short");
                                    writer.Key("remaining_ms");
                                    writer.Int64(task.deadline_ms - now_ms);
                                    writer.Key("min_remaining_ms");
                                    writer.Int64(min_remaining_ms_);
                                    AuditSpecs(writer, "source_specs", task.src_specs);
                                });
            ++window_expired;
            // 保留去重键（粘性）：窗口只会更短，清键会让后续读反复重入队再丢弃。
            FinishTask(admission, task, true);
            continue;
        }
        MigrationManager::MigrationRequest request;
        request.instance_id = task.instance_id;
        request.block_key = task.block_key;
        request.src_location_id = task.src_location_id;
        // 源与目标是同一个 storage：副本落在其中的另一个后端节点上。
        request.src_storage_name = task.storage_name;
        request.dst_storage_name = task.storage_name;
        request.retention = MigrationRetention::MIGRATION_RETENTION_KEEP_BOTH;
        request.copy_execution_mode = MigrationCopyExecutionMode::SYNC;
        request.is_replica_request = true;
        request.replica_generation = task.generation;
        // Retain the source snapshot for admission retries.
        request.src_specs = task.src_specs;
        request.src_create_time = task.src_create_time;
        request.src_cache_key_meta = task.src_cache_key_meta;
        request.allocation_session_id = task.allocation_session_id;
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
    if (requests.empty() || !running_.load(std::memory_order_acquire) ||
        admission.id != generation_.load(std::memory_order_acquire)) {
        return false;
    }

    if (trace_id.empty()) {
        trace_id = "replica_request";
    }
    const auto results = migration_manager_->SubmitReplicaBatch(
        trace_id,
        std::move(requests),
        MigrationManager::CopyConcurrencyLimit("", static_cast<std::size_t>(max_concurrency_)),
        slots);
    bool retry_pending = false;
    for (std::size_t i = 0; i < submitted_tasks.size(); ++i) {
        const ErrorCode ec = i < results.size() ? results[i] : EC_ERROR;
        auto &task = submitted_tasks[i];
        if (ec == EC_OK) {
            // Accepted: retain this source's mark unless an async failure cleared it.
            FinishTask(admission, task, true);
            continue;
        }
        if (ec == EC_EXIST && RetryTask(admission, task)) {
            retry_pending = true;
            continue;
        }
        LogReplicationAudit("replica_submit_rejected",
                            task.instance_id,
                            task.block_key,
                            task.trace_id,
                            [&](ReplicationAuditWriter &writer) {
                                AuditString(writer, "src_location_id", task.src_location_id);
                                writer.Key("error_code");
                                writer.Int(static_cast<int>(ec));
                            });
        FinishTask(admission, task, false);
    }
    return retry_pending;
}

} // namespace kv_cache_manager
