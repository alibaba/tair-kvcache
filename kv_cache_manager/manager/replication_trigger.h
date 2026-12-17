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
#include <utility>
#include <vector>

#include "kv_cache_manager/meta/cache_location.h"
#include "kv_cache_manager/meta/types.h"
#include "kv_cache_manager/metrics/metrics_registry.h"

namespace kv_cache_manager {

class DataStorageManager;
class LoopThread;
class MigrationManager;

/**
 * ReplicationTrigger —— 后端节点排空窗口内的热块副本复制触发器（leader 本地）。
 *
 * 场景：一个后端节点收到下线信号后进入排空，宽限窗口（分钟量级）结束时节点终止；排空
 * 期间它仍继续服务读请求，后端则不再向它放置新数据。本组件利用这个窗口，为「窗口内被
 * 再次读到」的 KV cache block 在同一 storage 内的健康节点上补一份副本。只补热块：冷块
 * 按设计允许随排空节点一起丢失（KV cache 可重算）。
 *
 * 源与目标是同一个已注册 storage（同一 unique_name，副本落在该 storage 内的另一个节点），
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
class ReplicationTrigger {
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

    // 读热路径钩子，由 CacheManager::GetCacheLocationsByBackend 调用。该入口自带一套
    // 校验 / 选点策略 / 查询实现，完全不经过 GetCacheLocation，因此必须独立打标，
    // 否则经它读到的热块会随排空节点终止一起丢失。
    // locations_per_key 与 query_keys 逐项对齐，每项是该 key 的一组候选 location；
    // 同一个 block key 可以合法地出现多次。约束同上：非阻塞，且必须在逐 key 的
    // FilterLocationSpecByName 与交出所有权之前调用。
    void OnCacheLocationBatchServed(const std::string &instance_id,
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
    };

    struct DedupKey {
        std::string instance_id;
        int64_t block_key = 0;

        bool operator==(const DedupKey &other) const {
            return block_key == other.block_key && instance_id == other.instance_id;
        }
    };
    struct DedupKeyHash {
        std::size_t operator()(const DedupKey &key) const;
    };

    // storage unique_name -> 本地墙钟 ms，表示该 storage 首次被「连续观察到」排空的时刻。
    // 仅用于后端报 -1（排空但无法给出截止时间）时推算兜底截止时间。
    struct DrainingSnapshot {
        std::unordered_map<std::string, int64_t> first_seen_ms;
    };

    [[nodiscard]] std::shared_ptr<const DrainingSnapshot> GetSnapshot() const;
    // 旧快照可能在替换时被释放，因此先在锁内换指针、锁外析构旧对象。
    void PublishSnapshot(std::shared_ptr<const DrainingSnapshot> next);

    // 两个读入口共用的核心：挑出落在排空 storage 上的 SERVING 副本，按 storage 归集后
    // 批量解析截止时间，再逐项入队。served 为 (block_key, location) 对，location 指针
    // 仅在本次同步调用期间有效。调用方必须已完成 running_ 与快照非空的判定 —— 廉价
    // 早退留在公有入口，常态（无 storage 排空）才不会为构造 served 付出一次堆分配。
    void MarkServedLocations(const std::string &instance_id,
                             const DrainingSnapshot &snapshot,
                             const std::vector<std::pair<int64_t, const CacheLocation *>> &served,
                             const std::string &trace_id);

    void RefreshDrainingSnapshot();
    void WorkerLoop();
    void SubmitBatch(std::vector<ReplicationTask> batch);
    enum class EnqueueResult {
        kAccepted,
        kDuplicate, // 已标记过（成功态是粘性的），不计入丢弃
        kDropped,   // 队列或去重表已满：丢弃且绝不阻塞
    };
    EnqueueResult EnqueueTask(ReplicationTask task);
    // 终态失败与窗口过期都要清掉去重键，让后续读能重新触发；成功态保留（粘性），
    // 否则热块的每次读都会重新入队并白白消耗一次提交准入。
    void EraseDedup(const std::string &instance_id, int64_t block_key);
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
    std::deque<ReplicationTask> queue_;

    std::shared_ptr<LoopThread> snapshot_loop_;
    std::thread worker_thread_;
    std::atomic<bool> running_{false};

    Counter m_marked_total_;
    Counter m_mark_dropped_total_;
    Gauge m_queue_depth_;
    Counter m_window_expired_total_;
};

} // namespace kv_cache_manager
