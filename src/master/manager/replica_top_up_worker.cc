#include "src/master/manager/replica_top_up_worker.h"

#include <algorithm>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "src/master/common/logger.h"
#include "src/master/common/request_context.h"
#include "src/master/common/string_util.h"
#include "src/master/common/timestamp_util.h"
#include "src/master/data_storage/data_storage_backend.h"
#include "src/master/data_storage/data_storage_manager.h"
#include "src/master/manager/meta_searcher.h"
#include "src/master/meta/cache_location.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/meta_indexer_manager.h"
#include "src/master/meta/types.h"

namespace kv_cache_manager {

namespace {

uint64_t NowMs() { return static_cast<uint64_t>(TimestampUtil::GetCurrentTimeMs()); }

// 每个 URI 都已释放（EC_OK）或确认不存在（EC_NOENT）才允许移除元数据引用；形状不符按
// 「未释放」处理，与 ReleaseUris 的保守语义一致。
bool AllUrisReleased(const std::vector<ErrorCode> &results, size_t expected_count) {
    if (results.size() != expected_count) {
        return false;
    }
    for (const auto ec : results) {
        if (ec != EC_OK && ec != EC_NOENT) {
            return false;
        }
    }
    return true;
}

// 轻量 scope guard：析构时执行一次清理。保证在途目标登记在 ProcessGroup 的任意 return
// 路径都被注销，杜绝提前 return 跳过注销或登记泄漏。
class ScopeExit {
public:
    explicit ScopeExit(std::function<void()> fn) : fn_(std::move(fn)) {}
    ~ScopeExit() {
        if (fn_) {
            fn_();
        }
    }
    ScopeExit(const ScopeExit &) = delete;
    ScopeExit &operator=(const ScopeExit &) = delete;

private:
    std::function<void()> fn_;
};

// 读路径命中多副本时拿到的是聚合视图，其 id 形如 "<winner id>_merged"，元数据里没有
// 这个实体。location id 由 [a-z0-9] 随机串生成、不含下划线，因此后缀可以无歧义地剥离，
// 还原出真正的源 location id。
const std::string kMergedLocationSuffix = "_merged";

std::string ResolveSourceLocationId(const std::string &src_location_id) {
    if (src_location_id.size() > kMergedLocationSuffix.size() &&
        src_location_id.compare(src_location_id.size() - kMergedLocationSuffix.size(),
                                kMergedLocationSuffix.size(),
                                kMergedLocationSuffix) == 0) {
        return src_location_id.substr(0, src_location_id.size() - kMergedLocationSuffix.size());
    }
    return src_location_id;
}

} // namespace

ReplicaTopUpWorker::ReplicaTopUpWorker(Config config,
                                       std::shared_ptr<MetaIndexerManager> meta_indexer_manager,
                                       std::shared_ptr<DataStorageManager> data_storage_manager,
                                       std::shared_ptr<MetricsRegistry> metrics_registry)
    : config_(config)
    , meta_indexer_manager_(std::move(meta_indexer_manager))
    , data_storage_manager_(std::move(data_storage_manager))
    , metrics_registry_(std::move(metrics_registry)) {
    // 配置项来自 ServerConfig，已在校验阶段拒绝零值；这里再兜一次，避免线程数为 0
    // 导致 Start 之后队列永远无人消费。
    config_.max_concurrency = std::max(1u, config_.max_concurrency);
    config_.batch_size = std::max(1u, config_.batch_size);
    config_.queue_capacity = std::max(1u, config_.queue_capacity);
    if (metrics_registry_ != nullptr) {
        metrics_enabled_ = true;
        m_marked_total_ = metrics_registry_->GetCounter("topup.marked_total");
        m_mark_dropped_total_ = metrics_registry_->GetCounter("topup.mark_dropped_total");
        m_queue_depth_ = metrics_registry_->GetGauge("topup.queue_depth");
        m_completed_total_ = metrics_registry_->GetCounter("topup.completed_total");
        m_failed_create_ =
            metrics_registry_->GetCounter("topup.tasks_completed_total", {{"status", "failed"}, {"stage", "create"}});
        m_failed_addloc_ = metrics_registry_->GetCounter(
            "topup.tasks_completed_total", {{"status", "failed"}, {"stage", "addloc"}});
        m_failed_copy_ =
            metrics_registry_->GetCounter("topup.tasks_completed_total", {{"status", "failed"}, {"stage", "copy"}});
        m_failed_cas_ =
            metrics_registry_->GetCounter("topup.tasks_completed_total", {{"status", "failed"}, {"stage", "cas"}});
        m_failed_source_lost_ = metrics_registry_->GetCounter(
            "topup.tasks_completed_total", {{"status", "failed"}, {"stage", "source_lost"}});
        m_bytes_total_ = metrics_registry_->GetCounter("topup.bytes_total");
        m_window_expired_total_ = metrics_registry_->GetCounter("topup.window_expired_total");
        m_duration_ms_ = metrics_registry_->GetGauge("topup.duration_ms");
    }
}

ReplicaTopUpWorker::~ReplicaTopUpWorker() { Stop(); }

void ReplicaTopUpWorker::SetTerminalCallback(TerminalCallback callback) {
    terminal_callback_ = std::move(callback);
}

void ReplicaTopUpWorker::Start() {
    if (!config_.enabled) {
        KVCM_LOG_INFO("ReplicaTopUpWorker disabled by config, not started");
        return;
    }
    bool expected = false;
    if (!running_.compare_exchange_strong(expected, true)) {
        return; // already running
    }
    accepting_submissions_.store(false, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        queue_.clear();
        earliest_deadline_ms_ = 0;
        UpdateQueueDepthLocked();
    }
    for (uint32_t i = 0; i < config_.max_concurrency; ++i) {
        workers_.emplace_back([this]() { WorkerLoop(); });
    }
    accepting_submissions_.store(true, std::memory_order_release);
    KVCM_LOG_INFO("ReplicaTopUpWorker started, concurrency[%u] batch_size[%u] queue_capacity[%u]",
                  config_.max_concurrency,
                  config_.batch_size,
                  config_.queue_capacity);
}

void ReplicaTopUpWorker::Stop() {
    // 先关闸门，后来的 Submit 立即失败；再翻转 running_ 唤醒 worker。
    accepting_submissions_.store(false, std::memory_order_release);
    bool expected = true;
    if (!running_.compare_exchange_strong(expected, false)) {
        return; // not running
    }
    queue_cv_.notify_all();
    for (auto &worker : workers_) {
        if (worker.joinable()) {
            worker.join();
        }
    }
    workers_.clear();
    size_t dropped = 0;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        dropped = queue_.size();
        // 队列里的任务只属于本 Leader。它们的去重标记由 CacheManager::DoCleanup 统一清空，
        // 因此这里不逐个回报终结。
        queue_.clear();
        earliest_deadline_ms_ = 0;
        UpdateQueueDepthLocked();
    }
    // 与 MigrationManager::Stop 同一契约：不做 Copy 元数据恢复，残留的 CLS_WRITING
    // 目标由既有的孤儿清理回收。
    KVCM_LOG_INFO("ReplicaTopUpWorker stopped, abandoned %zu queued tasks", dropped);
}

bool ReplicaTopUpWorker::Submit(TopUpTask task) {
    if (!accepting_submissions_.load(std::memory_order_acquire)) {
        return false;
    }
    if (task.instance_id.empty() || task.storage_name.empty() || task.src_location_id.empty() || task.specs.empty()) {
        return false;
    }
    const uint64_t now_ms = NowMs();
    std::unique_lock<std::mutex> lock(queue_mutex_);
    // 已过期的观察值不再约束后续提交，否则一次已结束的 draining 会永久挡住入队。
    if (earliest_deadline_ms_ != 0 && now_ms >= earliest_deadline_ms_) {
        earliest_deadline_ms_ = 0;
    }
    const uint64_t deadline = ResolveDeadline(task, now_ms);
    // 停止接单：窗口不足以跑完「分配 + 建 location + copy + CAS」时不再堆积任务。
    if (deadline != 0 && now_ms + config_.min_remaining_ms > deadline) {
        stat_window_expired_total_.fetch_add(1, std::memory_order_relaxed);
        if (metrics_enabled_) {
            ++m_window_expired_total_;
        }
        return false;
    }
    if (earliest_deadline_ms_ != 0 && now_ms + config_.min_remaining_ms > earliest_deadline_ms_) {
        stat_window_expired_total_.fetch_add(1, std::memory_order_relaxed);
        if (metrics_enabled_) {
            ++m_window_expired_total_;
        }
        return false;
    }
    if (queue_.size() >= config_.queue_capacity) {
        stat_dropped_total_.fetch_add(1, std::memory_order_relaxed);
        if (metrics_enabled_) {
            ++m_mark_dropped_total_;
        }
        KVCM_INTERVAL_LOG_WARN(10,
                               "ReplicaTopUpWorker queue full, drop task, instance[%s] block_key[%ld]",
                               task.instance_id.c_str(),
                               task.block_key);
        return false;
    }
    task.draining_deadline_ms = deadline;
    task.enqueue_time_ms = static_cast<int64_t>(now_ms);
    queue_.push_back(std::move(task));
    if (deadline != 0 && (earliest_deadline_ms_ == 0 || deadline < earliest_deadline_ms_)) {
        earliest_deadline_ms_ = deadline;
    }
    UpdateQueueDepthLocked();
    if (metrics_enabled_) {
        ++m_marked_total_;
    }
    lock.unlock();
    queue_cv_.notify_one();
    return true;
}

void ReplicaTopUpWorker::RecordMarkDropped() {
    stat_dropped_total_.fetch_add(1, std::memory_order_relaxed);
    if (metrics_enabled_) {
        ++m_mark_dropped_total_;
    }
}

size_t ReplicaTopUpWorker::QueueDepth() const {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    return queue_.size();
}

void ReplicaTopUpWorker::UpdateQueueDepthLocked() {
    if (metrics_enabled_) {
        m_queue_depth_ = static_cast<double>(queue_.size());
    }
}

bool ReplicaTopUpWorker::HasActiveTopUpDestination(const std::string &instance_id,
                                                   int64_t block_key,
                                                   const std::string &location_id) const {
    if (location_id.empty()) {
        return false;
    }
    // 作用域限定为 (instance_id, block_key)：一次补齐的目标 location 属于同一 block，
    // 直接 O(1) 定位，避免全表扫描与跨 instance/block 的 id 碰撞误判。
    std::lock_guard<std::mutex> lock(destinations_mutex_);
    const auto instance_iter = active_destinations_.find(instance_id);
    if (instance_iter == active_destinations_.end()) {
        return false;
    }
    const auto dest_iter = instance_iter->second.find(block_key);
    if (dest_iter == instance_iter->second.end()) {
        return false;
    }
    const auto &reservation = dest_iter->second;
    // 还有预留没回填 id（BatchAddLocation 进行中）：临时保护该 block 下所有 CLS_WRITING，
    // 与 MigrationManager 的 preparing 语义一致；全部回填后恢复精确匹配。
    if (reservation.preparing > 0) {
        return true;
    }
    return reservation.bound.count(location_id) > 0;
}

void ReplicaTopUpWorker::RegisterPreparingDestination(const std::string &instance_id, int64_t block_key) {
    std::lock_guard<std::mutex> lock(destinations_mutex_);
    // 计数而不是覆盖：同一 block 上的多份在途预留各自独立记账，后来者不能抹掉先来者。
    ++active_destinations_[instance_id][block_key].preparing;
}

void ReplicaTopUpWorker::BindDestinationLocation(const std::string &instance_id,
                                                 int64_t block_key,
                                                 const std::string &location_id) {
    if (location_id.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lock(destinations_mutex_);
    const auto instance_iter = active_destinations_.find(instance_id);
    if (instance_iter == active_destinations_.end()) {
        return;
    }
    const auto dest_iter = instance_iter->second.find(block_key);
    if (dest_iter == instance_iter->second.end()) {
        return;
    }
    auto &reservation = dest_iter->second;
    // 把一份 preparing 收敛成精确 id。计数以 0 为下界：Bind 与 Register 万一不成对，
    // 宁可不减，也不能抵掉别的在途目标的 preparing。
    if (reservation.preparing > 0) {
        --reservation.preparing;
    }
    reservation.bound.insert(location_id);
}

void ReplicaTopUpWorker::UnregisterDestination(const std::string &instance_id, const ReservedDestination &reserved) {
    std::lock_guard<std::mutex> lock(destinations_mutex_);
    const auto instance_iter = active_destinations_.find(instance_id);
    if (instance_iter == active_destinations_.end()) {
        return;
    }
    const auto dest_iter = instance_iter->second.find(reserved.block_key);
    if (dest_iter == instance_iter->second.end()) {
        return;
    }
    auto &reservation = dest_iter->second;
    // 只释放调用方自己登记的那一份，同 block 的其他在途目标继续受保护。
    if (reserved.bound) {
        reservation.bound.erase(reserved.location_id);
    } else if (reservation.preparing > 0) {
        --reservation.preparing;
    }
    // 表项归零才回收，避免登记表随 block 数量无界增长。
    if (reservation.preparing == 0 && reservation.bound.empty()) {
        instance_iter->second.erase(dest_iter);
    }
    if (instance_iter->second.empty()) {
        active_destinations_.erase(instance_iter);
    }
}

uint64_t ReplicaTopUpWorker::ResolveDeadline(const TopUpTask &task, uint64_t now_ms) const {
    if (task.draining_deadline_ms != 0) {
        return task.draining_deadline_ms;
    }
    // Meta 未上报截止时间（旧版本或字段缺失）：退回「本地首次观察到该任务的时间 +
    // fallback_grace_ms」。提交方通常已经填好，这里只兜住直接投递的任务。
    return config_.fallback_grace_ms == 0 ? 0 : now_ms + config_.fallback_grace_ms;
}

bool ReplicaTopUpWorker::WindowStillUsable(const TopUpTask &task, uint64_t now_ms) const {
    const uint64_t deadline = ResolveDeadline(task, now_ms);
    return deadline == 0 || now_ms + config_.min_remaining_ms <= deadline;
}

void ReplicaTopUpWorker::WorkerLoop() {
    while (running_.load(std::memory_order_relaxed)) {
        std::vector<TopUpTask> batch;
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            queue_cv_.wait(
                lock, [this] { return !queue_.empty() || !running_.load(std::memory_order_relaxed); });
            if (!running_.load(std::memory_order_relaxed)) {
                return;
            }
            const size_t limit = std::min<size_t>(config_.batch_size, queue_.size());
            batch.reserve(limit);
            for (size_t i = 0; i < limit; ++i) {
                batch.push_back(std::move(queue_.front()));
                queue_.pop_front();
            }
            UpdateQueueDepthLocked();
        }
        if (batch.empty()) {
            continue;
        }
        // 一整批处理完才重新检查 running_：Stop 因此最多等待一批，与
        // MigrationManager::Stop 等待 monitor 线程排空在途 future 的契约一致。
        ProcessBatch(std::move(batch));
    }
}

void ReplicaTopUpWorker::ProcessBatch(std::vector<TopUpTask> tasks) {
    // BatchAddLocation / BatchCASLocationStatus 都以单个 MetaIndexer 为作用域，
    // 因此必须按 (instance, storage) 分组；block_key 重复的项顺延到下一轮。
    std::map<std::pair<std::string, std::string>, std::vector<size_t>> groups;
    for (size_t i = 0; i < tasks.size(); ++i) {
        // Submit 已经拦下形状不合法的任务；这里兜住直接投递的调用，并且必须回报终结，
        // 否则读路径的去重标记永不释放。
        if (tasks[i].instance_id.empty() || tasks[i].storage_name.empty() || tasks[i].specs.empty()) {
            FinishTask(tasks[i], false, FailureStage::kCreate);
            continue;
        }
        groups[{tasks[i].instance_id, tasks[i].storage_name}].push_back(i);
    }
    for (auto &[group_key, indices] : groups) {
        std::vector<std::vector<size_t>> rounds;
        std::vector<std::unordered_set<int64_t>> seen;
        for (const size_t index : indices) {
            size_t round = 0;
            while (round < seen.size() && seen[round].count(tasks[index].block_key) > 0) {
                ++round;
            }
            if (round == seen.size()) {
                seen.emplace_back();
                rounds.emplace_back();
            }
            seen[round].insert(tasks[index].block_key);
            rounds[round].push_back(index);
        }
        for (const auto &round_indices : rounds) {
            std::vector<TopUpTask> group;
            group.reserve(round_indices.size());
            for (const size_t index : round_indices) {
                group.push_back(std::move(tasks[index]));
            }
            ProcessGroup(group_key.first, group_key.second, std::move(group));
        }
    }
}

void ReplicaTopUpWorker::ProcessGroup(const std::string &instance_id,
                                      const std::string &storage_name,
                                      std::vector<TopUpTask> tasks) {
    if (tasks.empty()) {
        return;
    }
    const std::string trace_id = "replica_top_up_" + instance_id;
    RequestContext request_context(trace_id);

    auto backend = data_storage_manager_ ? data_storage_manager_->GetDataStorageBackend(storage_name) : nullptr;
    if (!backend) {
        KVCM_LOG_WARN("[%s] top-up storage %s not found, drop %zu task(s)",
                      trace_id.c_str(),
                      storage_name.c_str(),
                      tasks.size());
        for (const auto &task : tasks) {
            FinishTask(task, false, FailureStage::kCreate);
        }
        return;
    }
    auto indexer = meta_indexer_manager_ ? meta_indexer_manager_->GetMetaIndexer(instance_id) : nullptr;
    if (!indexer || !indexer->SupportsWriteSession()) {
        KVCM_LOG_WARN("[%s] MetaIndexer unavailable for instance %s, drop %zu task(s)",
                      trace_id.c_str(),
                      instance_id.c_str(),
                      tasks.size());
        for (const auto &task : tasks) {
            FinishTask(task, false, FailureStage::kAddLocation);
        }
        return;
    }
    const DataStorageType dst_type = backend->GetType();
    MetaSearcher meta_searcher(indexer);

    // 1. 窗口检查置于最前，避免产生「dst GA 已分配但 copy 未完成」的悬挂状态。
    // 2. 逐任务分配 dst GA。失败项直接丢弃：此时还没有任何元数据。
    std::vector<PreparedTask> prepared;
    prepared.reserve(tasks.size());
    const uint64_t now_ms = NowMs();
    for (const auto &task : tasks) {
        if (!WindowStillUsable(task, now_ms)) {
            stat_window_expired_total_.fetch_add(1, std::memory_order_relaxed);
            if (metrics_enabled_) {
                ++m_window_expired_total_;
            }
            KVCM_LOG_INFO("[%s] top-up window expired, drop task block_key[%ld] location[%s] deadline[%llu]",
                          trace_id.c_str(),
                          task.block_key,
                          task.src_location_id.c_str(),
                          static_cast<unsigned long long>(task.draining_deadline_ms));
            FinishTask(task, false, FailureStage::kNone);
            continue;
        }
        PreparedTask item;
        item.task = &task;
        item.src_uris.reserve(task.specs.size());
        for (const auto &spec : task.specs) {
            item.src_uris.push_back(spec.src_uri);
            item.bytes += spec.size;
        }
        if (!AllocateDestinations(&request_context, trace_id, storage_name, task, item.dst_uris)) {
            FinishTask(task, false, FailureStage::kCreate);
            continue;
        }
        prepared.push_back(std::move(item));
    }
    if (prepared.empty()) {
        return;
    }

    // 3. 一次 BatchAddLocation 建全部 dst location（总是写 CLS_WRITING 并生成随机 id）。
    //    checksum 逐 spec 继承：数据逐字节相同，外层 CacheLocation 上没有 checksum。
    KeyVector keys;
    CacheLocationVector locations;
    keys.reserve(prepared.size());
    locations.reserve(prepared.size());
    for (auto &item : prepared) {
        std::vector<LocationSpec> dst_specs;
        dst_specs.reserve(item.task->specs.size());
        for (size_t i = 0; i < item.task->specs.size(); ++i) {
            const auto &spec = item.task->specs[i];
            LocationSpec dst_spec(spec.name, item.dst_uris[i].ToUriString());
            if (!spec.checksum.empty()) {
                dst_spec.set_checksum(spec.checksum);
            }
            dst_specs.push_back(std::move(dst_spec));
        }
        auto dst_location = std::make_shared<CacheLocation>();
        dst_location->set_type(dst_type);
        dst_location->set_status(CLS_WRITING);
        dst_location->set_spec_size(dst_specs.size());
        dst_location->set_location_specs(std::move(dst_specs));
        keys.push_back(item.task->block_key);
        locations.push_back(std::move(dst_location));
    }

    // 登记在途目标：BatchAddLocation 会把目标发布为 CLS_WRITING，登记必须先于发布，否则
    // reclaimer / GC 会在 copy 在途时把它判为孤儿并回收。ScopeExit 保证无论走到哪条 return
    // （形状不符、live 为空、CAS 失败……）都在组处理结束时注销，既不提前注销也不泄漏登记。
    // 每个目标各持一份预留，注销按份释放：同一 (instance, block) 上可能有另一个补齐在途
    // （读路径去重键含源 location id，加权选路可能选出不同的源），整块注销会让它失去保护。
    std::vector<ReservedDestination> reserved;
    reserved.reserve(prepared.size());
    ScopeExit reservation_guard([this, &instance_id, &reserved]() {
        for (const auto &item : reserved) {
            UnregisterDestination(instance_id, item);
        }
    });
    for (const auto &item : prepared) {
        // 先记归属再登记：登记若抛出，归属记录已经存在，注销时按「未回填」退回一份
        // preparing（计数以 0 为下界），不会留下永不清理的表项。
        reserved.push_back(ReservedDestination{item.task->block_key, false, std::string()});
        RegisterPreparingDestination(instance_id, item.task->block_key);
    }

    std::vector<MetaSearcher::AddLocationResult> add_results;
    const ErrorCode add_ec = meta_searcher.BatchAddLocation(&request_context, keys, locations, add_results);
    if (add_results.size() != prepared.size()) {
        // 结果形状不符意味着无法确认任何一项的元数据状态。按回滚契约保留全部 URI，
        // 交给孤儿清理收敛，宁漏勿错。
        KVCM_LOG_ERROR("[%s] BatchAddLocation result shape mismatch, expected %zu got %zu; retaining allocated URIs",
                       trace_id.c_str(),
                       prepared.size(),
                       add_results.size());
        for (const auto &item : prepared) {
            FinishTask(*item.task, false, FailureStage::kAddLocation);
        }
        return;
    }
    std::vector<size_t> failed_indices;
    for (size_t i = 0; i < prepared.size(); ++i) {
        prepared[i].add_ec = add_results[i].ec;
        prepared[i].dst_location_id = add_results[i].location_id;
        prepared[i].added = add_ec == EC_OK && add_results[i].ec == EC_OK && !add_results[i].location_id.empty();
        // id 回填后把这一份 preparing 登记收敛为精确匹配；失败项 id 为空，保持 preparing
        // 至组结束。归属记录随之更新，注销时才知道该删 bound 里的哪个 id。
        BindDestinationLocation(instance_id, prepared[i].task->block_key, prepared[i].dst_location_id);
        if (!prepared[i].dst_location_id.empty()) {
            reserved[i].bound = true;
            reserved[i].location_id = prepared[i].dst_location_id;
        }
        if (!prepared[i].added) {
            failed_indices.push_back(i);
        }
    }
    if (!failed_indices.empty()) {
        KVCM_LOG_WARN("[%s] BatchAddLocation partially failed, aggregate_ec %d, failed %zu/%zu",
                      trace_id.c_str(),
                      add_ec,
                      failed_indices.size(),
                      prepared.size());
        RollbackFailedAdds(
            &request_context, trace_id, instance_id, storage_name, meta_searcher, prepared, failed_indices);
        for (const size_t index : failed_indices) {
            FinishTask(*prepared[index].task, false, FailureStage::kAddLocation);
        }
    }

    std::vector<size_t> live;
    live.reserve(prepared.size());
    for (size_t i = 0; i < prepared.size(); ++i) {
        if (prepared[i].added) {
            live.push_back(i);
        }
    }
    if (live.empty()) {
        return;
    }

    // 4. 一次 Copy 搬完整批字节。PACE 侧按 (src_node, dst_node) 分组，同一组只建链一次。
    std::vector<DataStorageUri> all_src;
    std::vector<DataStorageUri> all_dst;
    std::vector<std::pair<size_t, size_t>> owner;
    for (const size_t index : live) {
        for (size_t s = 0; s < prepared[index].src_uris.size(); ++s) {
            all_src.push_back(prepared[index].src_uris[s]);
            all_dst.push_back(prepared[index].dst_uris[s]);
            owner.emplace_back(index, s);
        }
    }
    const auto copy_results = data_storage_manager_->Copy(&request_context, storage_name, all_src, all_dst);
    std::vector<bool> task_copy_ok(prepared.size(), true);
    if (copy_results.size() != all_src.size()) {
        // 短返回按整体失败处理：无法把结果对齐到具体 spec。
        KVCM_LOG_ERROR("[%s] Copy result size mismatch, expected %zu got %zu",
                       trace_id.c_str(),
                       all_src.size(),
                       copy_results.size());
        for (const size_t index : live) {
            task_copy_ok[index] = false;
        }
    } else {
        for (size_t i = 0; i < owner.size(); ++i) {
            if (copy_results[i] != EC_OK) {
                task_copy_ok[owner[i].first] = false;
            }
        }
    }

    // 5. 提交：copy 成功项先复核源，通过才 CAS(WRITING -> SERVING)；copy 失败项与源已丢失项
    //    走同一条回收路径。
    std::vector<size_t> promotable;
    promotable.reserve(live.size());
    for (const size_t index : live) {
        if (task_copy_ok[index]) {
            promotable.push_back(index);
            continue;
        }
        ReleaseDestination(&request_context,
                           trace_id,
                           instance_id,
                           storage_name,
                           prepared[index].task->block_key,
                           prepared[index].dst_location_id,
                           prepared[index].dst_uris);
        FinishTask(*prepared[index].task, false, FailureStage::kCopy);
    }
    // 提升前复核源。读路径命中 draining 副本之后、目标发布之前，RemoveCache / TrimCache
    // 可能已经准入删除：删除只选中当时存在的 location 并置为 CLS_DELETING，物理删除另起
    // 一步，所以补齐此时照样能拷成功。不复核就会发布一份删除请求从未选中的 SERVING 副本，
    // 把用户已经删掉的缓存条目复活。
    const std::vector<bool> source_serving =
        RevalidateSources(&request_context, meta_searcher, prepared, promotable);
    KeyVector cas_keys;
    std::vector<std::vector<MetaSearcher::LocationCASTask>> cas_tasks;
    std::vector<size_t> cas_owner;
    for (size_t j = 0; j < promotable.size(); ++j) {
        const size_t index = promotable[j];
        if (j >= source_serving.size() || !source_serving[j]) {
            // 源已不是当初读到的那一个：字节虽然搬成功了，目标也不能提升。与 MigrationManager
            // 的 source_lost 同一口径，单独记一个 stage，便于与 copy 失败区分。
            KVCM_LOG_WARN("[%s] top-up source lost, block_key[%ld] src_location[%s] dst_location[%s], discard dst",
                          trace_id.c_str(),
                          prepared[index].task->block_key,
                          prepared[index].task->src_location_id.c_str(),
                          prepared[index].dst_location_id.c_str());
            ReleaseDestination(&request_context,
                               trace_id,
                               instance_id,
                               storage_name,
                               prepared[index].task->block_key,
                               prepared[index].dst_location_id,
                               prepared[index].dst_uris);
            FinishTask(*prepared[index].task, false, FailureStage::kSourceLost);
            continue;
        }
        cas_keys.push_back(prepared[index].task->block_key);
        // 提升 CAS 只比较状态（不带 expected_location_value），与 MigrationManager 的提升一致。
        // MetaIndexer::UpdateCacheKeyMeta 会把 block 元数据同样写入 CLS_WRITING 目标，因此一次
        // 合法的纯元数据更新就会让预拷贝快照失配，导致提升与回滚 CAS 双双失败、把已分配的
        // 目标困在 CLS_WRITING。曾经担心的「清理扫描 -> 状态 CAS」窗口，已由在途目标登记从
        // 结构上关闭：reclaimer 与 GC 选中孤儿前都会先查登记，不会命中在途目标。
        cas_tasks.push_back({{prepared[index].dst_location_id, CLS_WRITING, CLS_SERVING}});
        cas_owner.push_back(index);
    }
    if (cas_keys.empty()) {
        return;
    }
    std::vector<std::vector<ErrorCode>> cas_results;
    const ErrorCode cas_ec =
        meta_searcher.BatchCASLocationStatus(&request_context, cas_keys, cas_tasks, cas_results);
    for (size_t j = 0; j < cas_keys.size(); ++j) {
        const size_t index = cas_owner[j];
        const bool ok = cas_results.size() == cas_keys.size() && j < cas_results.size() &&
                        cas_results[j].size() == 1 && cas_results[j].front() == EC_OK;
        if (ok) {
            stat_completed_total_.fetch_add(1, std::memory_order_relaxed);
            stat_bytes_total_.fetch_add(prepared[index].bytes, std::memory_order_relaxed);
            if (metrics_enabled_) {
                ++m_completed_total_;
                m_bytes_total_ += prepared[index].bytes;
            }
            KVCM_LOG_INFO("[%s] top-up completed, block_key[%ld] src_location[%s] dst_location[%s] bytes[%llu]",
                          trace_id.c_str(),
                          prepared[index].task->block_key,
                          prepared[index].task->src_location_id.c_str(),
                          prepared[index].dst_location_id.c_str(),
                          static_cast<unsigned long long>(prepared[index].bytes));
            // 6. 回报终结，允许同一 block 之后重新被标记。
            FinishTask(*prepared[index].task, true, FailureStage::kNone);
            continue;
        }
        // CAS 由 WRITING 推进至 SERVING 失败时不重试：失败意味着有并发者已改动状态，
        // 重试会与之竞争。直接转 DELETING 回收。
        KVCM_LOG_WARN("[%s] top-up CAS to SERVING failed, block_key[%ld] dst_location[%s] aggregate_ec %d",
                      trace_id.c_str(),
                      prepared[index].task->block_key,
                      prepared[index].dst_location_id.c_str(),
                      cas_ec);
        ReleaseDestination(&request_context,
                           trace_id,
                           instance_id,
                           storage_name,
                           prepared[index].task->block_key,
                           prepared[index].dst_location_id,
                           prepared[index].dst_uris);
        FinishTask(*prepared[index].task, false, FailureStage::kCas);
    }
}

std::vector<bool> ReplicaTopUpWorker::RevalidateSources(RequestContext *request_context,
                                                        MetaSearcher &meta_searcher,
                                                        const std::vector<PreparedTask> &prepared,
                                                        const std::vector<size_t> &promotable) const {
    std::vector<bool> source_serving(promotable.size(), false);
    if (promotable.empty()) {
        return source_serving;
    }
    // 同组内 block_key 互不相同（ProcessBatch 已按轮次拆分），一次查询即可覆盖全部待提升项。
    KeyVector keys;
    keys.reserve(promotable.size());
    for (const size_t index : promotable) {
        keys.push_back(prepared[index].task->block_key);
    }
    std::vector<CacheLocationMap> location_maps;
    BlockMask empty_mask;
    meta_searcher.BatchGetLocation(request_context, keys, empty_mask, location_maps);
    if (location_maps.size() != promotable.size()) {
        // 对不齐就无法把判定归属到具体任务，一律按「源已丢失」处理：不提升只浪费一份已经
        // 拷好的副本，提升错了则会把用户删掉的条目复活。
        KVCM_LOG_ERROR("[%s] top-up source revalidation shape mismatch, expected %zu got %zu; discarding destinations",
                       request_context->trace_id().c_str(),
                       promotable.size(),
                       location_maps.size());
        return source_serving;
    }
    for (size_t j = 0; j < promotable.size(); ++j) {
        const auto &task = *prepared[promotable[j]].task;
        const auto iter = location_maps[j].find(ResolveSourceLocationId(task.src_location_id));
        if (iter == location_maps[j].end() || iter->second == nullptr) {
            continue;
        }
        if (iter->second->status() != CLS_SERVING) {
            continue;
        }
        // id + 状态 + create_time 三者同时匹配，防止 id 复用把新 location 误判为原始源。
        // 提交方拿不到 create_time（值为 0）时无从比较，此时只按 id + 状态判定。
        source_serving[j] = task.src_create_time == 0 || iter->second->create_time() == task.src_create_time;
    }
    return source_serving;
}

bool ReplicaTopUpWorker::AllocateDestinations(RequestContext *request_context,
                                             const std::string &trace_id,
                                             const std::string &storage_name,
                                             const TopUpTask &task,
                                             std::vector<DataStorageUri> &out_dst_uris) {
    out_dst_uris.clear();
    out_dst_uris.reserve(task.specs.size());
    // dst_key 沿用既有迁移路径的构造惯例，只为日志可追溯：PACE 侧只使用 keys.size()，
    // 落点由 Meta 的分配门禁保证（draining 节点已不再接受新 GA）。
    std::vector<std::string> dst_keys;
    dst_keys.reserve(task.specs.size());
    for (const auto &spec : task.specs) {
        dst_keys.push_back(task.instance_id + "/" + spec.name + "/" + StringUtil::Uint64ToHex(task.block_key));
    }

    std::vector<DataStorageUri> allocated;
    if (task.specs.size() == 1) {
        const auto results = data_storage_manager_->Create(
            request_context, storage_name, {dst_keys.front()}, static_cast<size_t>(task.specs.front().size), nullptr);
        if (results.size() != 1 || results.front().first != EC_OK) {
            KVCM_LOG_WARN("[%s] allocate dst space failed on %s for block_key %ld",
                          trace_id.c_str(),
                          storage_name.c_str(),
                          task.block_key);
            return false;
        }
        out_dst_uris.push_back(results.front().second);
        return true;
    }

    std::vector<DataStorageCreateRequest> requests;
    requests.reserve(task.specs.size());
    for (size_t i = 0; i < task.specs.size(); ++i) {
        requests.push_back(DataStorageCreateRequest{{dst_keys[i]}, static_cast<size_t>(task.specs[i].size)});
    }
    const auto batch_results = data_storage_manager_->CreateBatch(request_context, storage_name, requests, nullptr);
    if (batch_results.size() != requests.size()) {
        // 形状不符即无法确认哪些分配已经落地，保留它们（宁漏勿错），由孤儿清理收敛。
        KVCM_LOG_ERROR("[%s] CreateBatch result shape mismatch, expected %zu got %zu; retaining allocations",
                       trace_id.c_str(),
                       requests.size(),
                       batch_results.size());
        return false;
    }
    // 先扫完整个响应、收齐所有成功分配，再判定成败，与 CacheManager::CreateBySpec 同一口径。
    // 逐项提前返回会漏掉失败点之后的成功分配（以及某项多返回的 URI）：它们此刻还没有任何
    // 元数据引用，按元数据扫描的 GC 永远发现不了，即永久泄漏，而且每次重试都再泄漏一份。
    bool failed = false;
    for (size_t i = 0; i < requests.size(); ++i) {
        const auto &per_key = batch_results[i];
        for (const auto &result : per_key) {
            if (result.first == EC_OK) {
                allocated.push_back(result.second);
            }
        }
        if (per_key.size() != 1 || per_key.front().first != EC_OK) {
            failed = true;
            KVCM_LOG_WARN("[%s] allocate dst space failed on %s for block_key %ld spec %s, result_count %zu",
                          trace_id.c_str(),
                          storage_name.c_str(),
                          task.block_key,
                          task.specs[i].name.c_str(),
                          per_key.size());
            continue;
        }
        out_dst_uris.push_back(per_key.front().second);
    }
    if (failed) {
        const auto release_results = ReleaseUris(request_context, trace_id, storage_name, allocated);
        if (!AllUrisReleased(release_results, allocated.size())) {
            // 此处没有任何元数据引用可保留，后端删除失败即意味着这些 GA 失去全部发现路径。
            // 没有可重试的抓手，只显式记账，便于按日志定位泄漏。
            KVCM_LOG_ERROR("[%s] top-up create rollback leaked uris, storage %s block_key %ld uri_count %zu",
                           trace_id.c_str(),
                           storage_name.c_str(),
                           task.block_key,
                           allocated.size());
        }
        out_dst_uris.clear();
        return false;
    }
    return true;
}

void ReplicaTopUpWorker::RollbackFailedAdds(RequestContext *request_context,
                                            const std::string &trace_id,
                                            const std::string &instance_id,
                                            const std::string &storage_name,
                                            MetaSearcher &meta_searcher,
                                            const std::vector<PreparedTask> &prepared,
                                            const std::vector<size_t> &failed_indices) {
    KeyVector keys;
    std::vector<MetaSearcher::AddLocationResult> add_results;
    // block_key 在同一分组内互不相同（ProcessBatch 已按轮次拆分），可安全反查。
    std::unordered_map<int64_t, size_t> key_to_prepared;
    keys.reserve(failed_indices.size());
    add_results.reserve(failed_indices.size());
    for (const size_t sub : failed_indices) {
        keys.push_back(prepared[sub].task->block_key);
        add_results.push_back({prepared[sub].add_ec, prepared[sub].dst_location_id});
        key_to_prepared[prepared[sub].task->block_key] = sub;
    }

    MetaSearcher::AddLocationRollbackPlan plan;
    if (meta_searcher.ReconcileAddLocationRollback(request_context, keys, add_results, plan) != EC_OK) {
        // reconcile 失败即所有项都不确定：保留 URI，只回报终结。
        KVCM_LOG_WARN("[%s] top-up rollback reconcile failed, instance %s, key_count %zu; retaining URIs",
                      trace_id.c_str(),
                      instance_id.c_str(),
                      keys.size());
        return;
    }

    const size_t pipeline_count = std::min(plan.pipeline_keys.size(), plan.pipeline_location_ids.size());
    for (size_t i = 0; i < pipeline_count; ++i) {
        const auto it = key_to_prepared.find(plan.pipeline_keys[i]);
        if (it == key_to_prepared.end()) {
            continue;
        }
        ReleaseDestination(request_context,
                           trace_id,
                           instance_id,
                           storage_name,
                           plan.pipeline_keys[i],
                           plan.pipeline_location_ids[i],
                           prepared[it->second].dst_uris);
    }

    std::vector<DataStorageUri> direct_delete_uris;
    for (const size_t sub : plan.direct_delete_indices) {
        if (sub >= keys.size()) {
            continue;
        }
        const auto it = key_to_prepared.find(keys[sub]);
        if (it == key_to_prepared.end()) {
            continue;
        }
        const auto &uris = prepared[it->second].dst_uris;
        direct_delete_uris.insert(direct_delete_uris.end(), uris.begin(), uris.end());
    }
    const auto direct_results = ReleaseUris(request_context, trace_id, storage_name, direct_delete_uris);
    if (!direct_delete_uris.empty() && !AllUrisReleased(direct_results, direct_delete_uris.size())) {
        // direct_delete 项本就没有元数据引用，后端删除失败即意味着这些 GA 永久失去发现路径，
        // 无法像有元数据的项那样保留给 GC 重试。这里显式记账，便于按日志定位泄漏。
        KVCM_LOG_ERROR(
            "[%s] top-up rollback direct-delete uris leaked, backend delete failed, storage %s, uri_count %zu",
            trace_id.c_str(),
            storage_name.c_str(),
            direct_delete_uris.size());
    }
    // 未出现在 pipeline 与 direct_delete 中的项，其元数据状态无法确认，按契约保留 URI。
}

void ReplicaTopUpWorker::ReleaseDestination(RequestContext *request_context,
                                            const std::string &trace_id,
                                            const std::string &instance_id,
                                            const std::string &storage_name,
                                            int64_t block_key,
                                            const std::string &dst_location_id,
                                            const std::vector<DataStorageUri> &dst_uris) {
    if (dst_location_id.empty()) {
        // 没有元数据引用，直接释放 GA；后端删除失败也无元数据可保留，结局仅记于日志。
        ReleaseUris(request_context, trace_id, storage_name, dst_uris);
        return;
    }
    auto indexer = meta_indexer_manager_ ? meta_indexer_manager_->GetMetaIndexer(instance_id) : nullptr;
    if (!indexer) {
        KVCM_LOG_WARN("[%s] release dst without MetaIndexer, retain %zu uri(s), instance %s block_key %ld",
                      trace_id.c_str(),
                      dst_uris.size(),
                      instance_id.c_str(),
                      block_key);
        return;
    }
    MetaSearcher meta_searcher(indexer);
    std::vector<std::vector<ErrorCode>> cas_results;
    // 回滚 CAS 同样只比较状态：理由与提升 CAS 一致（见 ProcessGroup 构建 cas_tasks 处的注释）。
    const ErrorCode cas_ec = meta_searcher.BatchCASLocationStatus(
        request_context,
        {block_key},
        {{MetaSearcher::LocationCASTask{dst_location_id, CLS_WRITING, CLS_DELETING}}},
        cas_results);
    const bool cas_ok = cas_results.size() == 1 && cas_results.front().size() == 1 &&
                        cas_results.front().front() == EC_OK;
    if (!cas_ok) {
        // 状态没推进就不能删 URI：并发者可能已经接管或删除了该 location，
        // 而删除流水线会连带回收 URI。
        KVCM_LOG_WARN(
            "[%s] top-up dst CAS to DELETING failed, instance %s block_key %ld location %s ec %d, retain uris",
            trace_id.c_str(),
            instance_id.c_str(),
            block_key,
            dst_location_id.c_str(),
            cas_ec);
        return;
    }
    const auto release_results = ReleaseUris(request_context, trace_id, storage_name, dst_uris);
    if (!AllUrisReleased(release_results, dst_uris.size())) {
        // 后端删除未全部成功：保留 CLS_DELETING 元数据，让按元数据扫描的 GC 重新发现并重试。
        // 若此时删掉元数据，GA 将永久失去引用、任何清理路径都无法再发现它（永久泄漏）。
        KVCM_LOG_WARN("[%s] top-up dst uri delete incomplete, retain CLS_DELETING metadata for gc retry, "
                      "instance %s block_key %ld location %s",
                      trace_id.c_str(),
                      instance_id.c_str(),
                      block_key,
                      dst_location_id.c_str());
        return;
    }
    std::vector<std::vector<ErrorCode>> delete_results;
    // 沿用 #481 去掉默认参数之前的口径。走到这里时 CAS 到 CLS_DELETING 已成功、URI 也已全部
    // 删除，元数据条目必然存在，故不需要 force_delete_on_noent（且它与 adjust_storage_usage
    // 互斥）；目标 GA 占用的用量与回收计数都要随本次删除归还。
    const ErrorCode delete_ec = meta_searcher.BatchDeleteLocations(request_context,
                                                                  {block_key},
                                                                  {{dst_location_id}},
                                                                  delete_results,
                                                                  /*expected_location_values=*/{},
                                                                  /*adjust_storage_usage=*/true,
                                                                  /*adjust_reclaimed_key_count=*/true,
                                                                  /*maintenance_no_touch=*/false,
                                                                  /*force_delete_on_noent=*/false);
    if (delete_ec != EC_OK) {
        KVCM_LOG_WARN("[%s] top-up dst metadata delete failed, instance %s block_key %ld location %s ec %d",
                      trace_id.c_str(),
                      instance_id.c_str(),
                      block_key,
                      dst_location_id.c_str(),
                      delete_ec);
    }
}

std::vector<ErrorCode> ReplicaTopUpWorker::ReleaseUris(RequestContext *request_context,
                                                       const std::string &trace_id,
                                                       const std::string &storage_name,
                                                       const std::vector<DataStorageUri> &uris) {
    if (uris.empty()) {
        return {};
    }
    if (!data_storage_manager_) {
        // 无法删除即视为全部失败，调用方据此保留元数据引用。
        return std::vector<ErrorCode>(uris.size(), EC_ERROR);
    }
    const auto results = data_storage_manager_->Delete(request_context, storage_name, uris, nullptr);
    if (results.size() != uris.size()) {
        KVCM_LOG_WARN("[%s] top-up uri delete result count mismatch, storage %s, expected %zu got %zu",
                      trace_id.c_str(),
                      storage_name.c_str(),
                      uris.size(),
                      results.size());
        // 形状不符即无法逐项确认，保守视为全部未释放。
        return std::vector<ErrorCode>(uris.size(), EC_ERROR);
    }
    for (size_t i = 0; i < results.size(); ++i) {
        if (results[i] != EC_OK && results[i] != EC_NOENT) {
            KVCM_LOG_WARN("[%s] top-up uri delete failed, storage %s, uri %s, ec %d",
                          trace_id.c_str(),
                          storage_name.c_str(),
                          uris[i].ToUriString().c_str(),
                          results[i]);
        }
    }
    return results;
}

void ReplicaTopUpWorker::FinishTask(const TopUpTask &task, bool success, FailureStage stage) {
    if (!success && metrics_enabled_) {
        switch (stage) {
        case FailureStage::kCreate:
            ++m_failed_create_;
            break;
        case FailureStage::kAddLocation:
            ++m_failed_addloc_;
            break;
        case FailureStage::kCopy:
            ++m_failed_copy_;
            break;
        case FailureStage::kCas:
            ++m_failed_cas_;
            break;
        case FailureStage::kSourceLost:
            ++m_failed_source_lost_;
            break;
        case FailureStage::kNone:
            break;
        }
    }
    if (metrics_enabled_ && task.enqueue_time_ms > 0) {
        const int64_t elapsed = static_cast<int64_t>(NowMs()) - task.enqueue_time_ms;
        m_duration_ms_ = static_cast<double>(elapsed > 0 ? elapsed : 0);
    }
    // 终结即回报，并把结局一并交给调用方：成功时补齐已产出健康副本，保留去重标记即可，
    // 若此时释放，同一热点 block 会被反复重新标记、反复分配新副本（写放大）；失败时必须
    // 释放标记，否则该 block 在本 Leader 任内再也无法重试补齐。释放与否由调用方按
    // succeeded 决定，本 worker 只负责如实回报结局。
    if (terminal_callback_ && !task.dedup_key.empty()) {
        terminal_callback_(task.dedup_key, success);
    }
}

} // namespace kv_cache_manager
