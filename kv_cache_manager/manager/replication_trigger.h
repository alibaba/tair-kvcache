#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "kv_cache_manager/meta/cache_location.h"
#include "kv_cache_manager/meta/types.h"
#include "kv_cache_manager/metrics/metrics_registry.h"

namespace kv_cache_manager {

class DataStorageManager;
class LoopThread;
class MigrationManager;

/**
 * ReplicationTrigger —— PACE Provider 排空窗口内的热块副本复制触发器（leader 本地）。
 *
 * 场景：一台 Provider 收到 SIGTERM 后进入排空，约 10 分钟后被 SIGKILL；排空期间它仍
 * 继续服务 RDMA 读（默认 540s 宽限）。Meta Service 已停止向它分配新地址。本组件利用
 * 这个窗口，为「窗口内被再次读到」的 KV cache block 在同一 PACE 集群的健康节点上补一
 * 份副本。只补热块：冷块按设计允许随排空节点一起丢失（KV cache 可重算）。
 *
 * 源与目标是同一个已注册 storage（同一 unique_name，副本落在集群内不同 Provider 节点），
 * 且必须保留源端 —— 这是加副本，不是迁移。所有 Copy / CAS / 回滚都交给 MigrationManager，
 * 本组件只做三件事：
 *   1. 每秒刷新「哪些 storage 正在排空」的不可变快照（copy-on-write，读侧零 I/O）；
 *   2. 读热路径打标：非阻塞地把落在排空 storage 上的 SERVING 副本挑出来入队；
 *   3. 单 worker 线程做窗口截断，再批量提交给 MigrationManager::SubmitReplicaBatch。
 *
 * 绝不打 tiered-write 标：目标与源同 storage 时，打标会让写路径误判「目标副本已存在」
 * 而静默压掉真实写入。
 *
 * 线程模型：打标在读请求线程上执行，只做内存查表 + 满了就丢的入队；快照刷新与提交各自
 * 独占一个线程。切主时随 leader 生命周期 Start/Stop，内存态不跨 leader 恢复。
 */
class ReplicationTrigger : public std::enable_shared_from_this<ReplicationTrigger> {
public:
    ReplicationTrigger(std::shared_ptr<MigrationManager> migration_manager,
                       std::shared_ptr<DataStorageManager> data_storage_manager,
                       std::shared_ptr<MetricsRegistry> metrics_registry = nullptr);
    ~ReplicationTrigger();

    ReplicationTrigger(const ReplicationTrigger &) = delete;
    ReplicationTrigger &operator=(const ReplicationTrigger &) = delete;

    // 幂等：未开启（kvcm.replication.enabled=false）时 Start 直接返回，running_ 保持 false，
    // 读热路径钩子因此只付一次 relaxed load 的代价。
    void Start();
    void Stop();
    [[nodiscard]] bool IsRunning() const { return running_.load(std::memory_order_acquire); }

    // 读热路径钩子，由 CacheManager::GetCacheLocation 调用。
    // 严格非阻塞：不做网络 / Redis / 元数据调用，不等待任何可能跨 I/O 持有的锁，
    // 只有内存查表加一次「满则丢弃」的入队。GetCacheLocation 的延迟不得因此产生可测量变化。
    // 必须在 FilterLocationSpecByName 之前调用，排空判定需要看到完整的 spec 集合。
    void OnCacheLocationsServed(const std::string &instance_id,
                                const KeyVector &query_keys,
                                const CacheLocationVector &cache_locations,
                                const std::string &trace_id);

    // Only collect real merge contributors while replication is running and a storage is draining.
    bool WantSourceCandidates() const {
        return running_.load(std::memory_order_acquire) && !GetSnapshot()->first_seen_ms.empty();
    }

    // Keep the original key association for zero or more real source locations per key.
    void OnBackendCacheLocationsServed(const std::string &instance_id,
                                       const KeyVector &query_keys,
                                       const LocationsPerKey &locations_per_key,
                                       const std::string &trace_id);

private:
    // 一条待复制的副本请求。deadline_ms 为已解析的绝对截止时间（epoch ms），
    // src_specs/src_create_time 在打标时从 CacheLocation 就地拷出：BatchSubmit 要求
    // 每项带非空源快照，且 OnTaskSuccess 用 create_time 防 location id 复用。
    struct ReplicationTask {
        std::string instance_id;
        int64_t block_key = 0;
        std::string src_location_id;
        std::string storage_name;
        int64_t deadline_ms = 0;
        int64_t enqueue_time_ms = 0;
        std::string trace_id;
        std::vector<LocationSpec> src_specs;
        int64_t src_create_time = 0;
        uint64_t generation = 0;
        uint32_t retry_count = 0;
    };

    struct DedupKey {
        std::string instance_id;
        int64_t block_key = 0;
        std::string src_location_id;

        bool operator==(const DedupKey &other) const {
            return block_key == other.block_key && instance_id == other.instance_id &&
                   src_location_id == other.src_location_id;
        }
    };
    struct DedupKeyHash {
        std::size_t operator()(const DedupKey &key) const;
    };

    // storage unique_name -> 本地墙钟 ms，表示该 storage 首次被「连续观察到」排空的时刻。
    // 仅用于 PACE 报 -1（截止时间未知，Meta 版本过旧）时推算兜底截止时间。
    struct DrainingSnapshot {
        std::unordered_map<std::string, int64_t> first_seen_ms;
    };

    [[nodiscard]] std::shared_ptr<const DrainingSnapshot> GetSnapshot() const;
    // 旧快照可能在替换时被释放，因此先在锁内换指针、锁外析构旧对象。
    void PublishSnapshot(std::shared_ptr<const DrainingSnapshot> next);

    void RefreshDrainingSnapshot();
    void WorkerLoop();
    // Returns true when admission backpressure left work queued for retry.
    bool SubmitBatch(std::vector<ReplicationTask> batch);
    enum class EnqueueResult {
        kAccepted,
        kDuplicate, // 已标记过（成功态是粘性的），不计入丢弃
        kDropped,   // 队列或去重表已满：丢弃且绝不阻塞
    };
    EnqueueResult EnqueueTask(ReplicationTask task);
    void RegisterReplicaTerminalCallback();
    void EraseDedup(const std::string &instance_id, int64_t block_key, const std::string &src_location_id);
    static DedupKey TaskKey(const ReplicationTask &task);
    // Admission keeps the source-specific mark; terminal rejection/expiry releases it.
    void FinishTask(const ReplicationTask &task, bool keep_mark);
    bool RetryTask(ReplicationTask task, const char *reason);
    void ClearMarksAndQueue();

    std::shared_ptr<MigrationManager> migration_manager_;
    std::shared_ptr<DataStorageManager> data_storage_manager_;
    std::shared_ptr<MetricsRegistry> metrics_registry_;
    bool metrics_enabled_ = false;

    // 配置：构造时一次性读入，运行期不再变化。
    const bool enabled_;
    const int32_t max_concurrency_;
    const int32_t batch_size_;
    const int64_t min_remaining_ms_;
    const int64_t fallback_grace_ms_;
    const int64_t mark_dedup_capacity_;
    const int32_t queue_capacity_;

    // 只保护指针本身；已发布的快照不可变。
    mutable std::shared_mutex snapshot_mutex_;
    std::shared_ptr<const DrainingSnapshot> snapshot_;

    // 同一把锁保护去重表与队列，保证「查重 + 入队 + 登记」是一个原子动作。
    mutable std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::unordered_set<DedupKey, DedupKeyHash> mark_dedup_;
    // Includes queued AND submitting tasks, reserving space for retries while
    // new reads arrive. Accepted copies no longer occupy this queue budget.
    std::unordered_set<DedupKey, DedupKeyHash> pending_tasks_;
    std::deque<ReplicationTask> queue_;
    uint64_t generation_ = 0; // Clear invalidates results of an in-flight batch.

    std::shared_ptr<LoopThread> snapshot_loop_;
    std::thread worker_thread_;
    std::atomic<bool> running_{false};

    Counter m_marked_total_;
    Counter m_mark_dropped_total_;
    Gauge m_queue_depth_;
    Counter m_window_expired_total_;
    Counter m_retry_total_;
};

} // namespace kv_cache_manager
