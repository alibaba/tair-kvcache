#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "src/master/meta/cache_location.h"
#include "src/master/meta/types.h"
#include "src/master/metrics/metrics_registry.h"

namespace kv_cache_manager {

class DataStorageManager;
class LoopThread;
class MigrationManager;
class ReplicaSlots;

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
 *   3. 有界准备线程做窗口截断，再批量提交给 MigrationManager::SubmitReplicaBatch；
 *      默认 1 个，所有准备线程共享同一迁移准入和 location 并发预算。
 *
 * 绝不打 tiered-write 标：目标与源同 storage 时，打标会让写路径误判「目标副本已存在」
 * 而静默压掉真实写入。
 *
 * 线程模型：打标在读请求线程上执行，只做内存查表 + 满了就丢的入队；快照刷新独占一个线程，
 * 提交使用有界准备线程。切主时随 leader 生命周期 Start/Stop，内存态不跨 leader 恢复。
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

    // 读热路径收集开关：仅当触发器运行中且确有 storage 排空时才值得收集真实候选。
    // 两次 relaxed load，常态（未开启 / 无排空）返回 false，查询链路据此完全跳过
    // vector 构造与逐候选 shared_ptr 拷贝，兑现零开销契约。
    [[nodiscard]] bool WantSourceCandidates() const {
        return running_.load(std::memory_order_relaxed) && has_draining_.load(std::memory_order_relaxed);
    }

    // 遗留 / 仅测试用的扁平钩子：生产读路径已改走 OnCacheLocationBatchServed（GetCacheLocation
    // 与 GetCacheLocationsByBackend 都用它），本入口不再有生产调用方，保留供单测直接驱动。
    // 严格非阻塞：不做网络 / Redis / 元数据调用，不等待任何可能跨 I/O 持有的锁，
    // 只有内存查表加一次「满则丢弃」的入队。GetCacheLocation 的延迟不得因此产生可测量变化。
    // 必须在 FilterLocationSpecByName 之前调用，排空判定需要看到完整的 spec 集合。
    void OnCacheLocationsServed(const std::string &instance_id,
                                const KeyVector &query_keys,
                                const CacheLocationVector &cache_locations,
                                const std::string &trace_id);

    // 读热路径钩子，由 CacheManager::GetCacheLocation 与 GetCacheLocationsByBackend 调用。
    // 后者自带一套校验 / 选点策略 / 查询实现，完全不经过 GetCacheLocation，因此必须独立打标，
    // 否则经它读到的热块会随排空节点终止一起丢失。
    // locations_per_key 与 query_keys 逐项对齐，每项是该 key 真正参与合并/被服务的真实候选；
    // 同一个 block key 可以合法地出现多次（不同源 location 各持不相交 spec）。约束同上：
    // 非阻塞，且必须在逐 key 的 FilterLocationSpecByName 与交出所有权之前调用。
    void OnCacheLocationBatchServed(const std::string &instance_id,
                                    const KeyVector &query_keys,
                                    const LocationsPerKey &locations_per_key,
                                    const std::string &trace_id);

private:
    // 一条待复制的副本请求。deadline_ms 为已解析的绝对截止时间（epoch ms），
    // src_specs/src_create_time 在打标时从 CacheLocation 就地拷出：BatchSubmit 要求
    // 每项带非空源快照，且 OnTaskSuccess 用 create_time 防 location id 复用。
    // src_specs 只含落在排空节点上的 spec，不是整个 location。复制成功后这些 spec 的新 GA
    // 地址会在一次 targeted RMW 里换入源 location，源始终单独覆盖整个 block，分片个数不变。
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
        std::string src_cache_key_meta;
        uint64_t generation = 0;
        uint32_t retry_count = 0;
        std::string allocation_session_id = {};
    };

    // 去重粒度到源 location：同一排空节点上同一 block 可能有多行持久化 location，
    // 各持不相交的 spec（"_merged" 场景）。只按 (instance, block) 去重会丢掉其余行的 spec。
    struct DedupKey {
        std::string instance_id;
        int64_t block_key = 0;
        std::string src_location_id;
        // 预计算的哈希，供热路径在锁外算好。0 表示未预计算，DedupKeyHash 会现算，
        // 因此聚合初始化构造的键依然正确（否则会落到错误桶，count 静默返回 0）。
        std::size_t hash = 0;

        bool operator==(const DedupKey &other) const {
            return block_key == other.block_key && instance_id == other.instance_id &&
                   src_location_id == other.src_location_id;
        }
    };
    struct DedupKeyHash {
        std::size_t operator()(const DedupKey &key) const;
    };
    static DedupKey MakeDedupKey(const std::string &instance_id, int64_t block_key, const std::string &src_location_id);

    static constexpr std::size_t kDedupShardCount = 16; // 2 的幂，用位与取模
    using DedupShardMutexes = std::array<std::mutex, kDedupShardCount>;

    class ShardedKeySet {
    public:
        explicit ShardedKeySet(DedupShardMutexes &mutexes) : mutexes_(mutexes) {}

        std::size_t size() const { return total_.load(std::memory_order_relaxed); }
        bool empty() const { return size() == 0; }
        std::size_t count(const DedupKey &key) const;
        bool insert(const DedupKey &key);
        std::size_t erase(const DedupKey &key);
        std::size_t Reserve(std::size_t want, std::size_t capacity);
        void Release(std::size_t count);

        // The shard lock covers both sets; insertion consumes a reserved slot.
        std::size_t CountLocked(const DedupKey &key) const { return sets_[ShardIndex(key)].count(key); }
        void InsertLocked(const DedupKey &key) { sets_[ShardIndex(key)].insert(key); }
        std::size_t EraseLocked(const DedupKey &key);

        static std::size_t ShardIndex(const DedupKey &key) { return DedupKeyHash{}(key) & (kDedupShardCount - 1); }

    private:
        DedupShardMutexes &mutexes_;
        std::array<std::unordered_set<DedupKey, DedupKeyHash>, kDedupShardCount> sets_;
        std::atomic<std::size_t> total_{0};
    };

    // Outstanding reservations must settle against the sets they charged.
    struct AdmissionGeneration {
        uint64_t id = 0;
        DedupShardMutexes mutexes;
        ShardedKeySet marks{mutexes};
        ShardedKeySet pending{mutexes};
    };

    // storage unique_name -> 本地墙钟 ms，表示该 storage 首次被「连续观察到」排空的时刻。
    // 仅用于后端报 -1（排空但无法给出截止时间）时推算兜底截止时间。
    struct DrainingSnapshot {
        explicit DrainingSnapshot(std::shared_ptr<AdmissionGeneration> generation) : admission(std::move(generation)) {}

        std::unordered_map<std::string, int64_t> first_seen_ms;
        const std::shared_ptr<AdmissionGeneration> admission;
    };

    [[nodiscard]] std::shared_ptr<const DrainingSnapshot> GetSnapshot() const;
    // 旧快照可能在替换时被释放，因此先在锁内换指针、锁外析构旧对象。
    void PublishSnapshot(std::shared_ptr<const DrainingSnapshot> next);

    // 两个读入口共用的核心：挑出落在排空 storage 上的 SERVING 副本，按 storage 归集后
    // 批量解析截止时间，再逐项入队。served 为 (block_key, location) 对，location 指针
    // 仅在本次同步调用期间有效。调用方必须已完成 running_ 与快照非空的判定 —— 廉价
    // 早退留在公有入口，常态（无 storage 排空）才不会为构造 served 付出一次堆分配。
    // 截止时间优先走 spec 零拷贝查询，后端不支持或结果长度不符才退回重组 URI：
    // 排空期间的读大多仍落在健康节点上，不该为它们付出 URI 重组的代价。
    void MarkServedLocations(const std::string &instance_id,
                             const DrainingSnapshot &snapshot,
                             const std::vector<std::pair<int64_t, const CacheLocation *>> &served,
                             const std::string &trace_id);

    void RefreshDrainingSnapshot();
    void WorkerLoop();
    bool SubmitBatch(std::vector<ReplicationTask> batch, ReplicaSlots *slots = nullptr);
    void PromoteReadyRetriesLocked(std::chrono::steady_clock::time_point now);
    enum class EnqueueResult {
        kAccepted,
        kDuplicate, // 已标记过（成功态是粘性的），不计入丢弃
        kDropped,   // 队列或去重表已满：丢弃且绝不阻塞
    };
    // 终态失败/提交被拒清掉去重键让后续读重新触发；成功态与窗口过期保留（粘性），
    // 否则热块每次被读都会重新入队白白消耗提交准入。按源 location 精确清除。
    void EraseDedup(const std::string &instance_id,
                    int64_t block_key,
                    const std::string &src_location_id,
                    uint64_t generation);
    static DedupKey TaskKey(const ReplicationTask &task);
    static void FinishTask(AdmissionGeneration &admission, const ReplicationTask &task, bool keep_mark);
    bool RetryTask(const AdmissionGeneration &admission, const ReplicationTask &task);
    void ResetDrainingState();

    // 向 MigrationManager 注册去重键释放回调：终态失败、取消，以及副本完成时新地址已换入源。
    // 捕获 weak_ptr，避免 trigger↔manager 循环引用，也避免收尾线程回调已析构的 trigger。
    void RegisterReplicaMarkReleaseCallback();

    std::shared_ptr<MigrationManager> migration_manager_;
    std::shared_ptr<DataStorageManager> data_storage_manager_;
    std::shared_ptr<MetricsRegistry> metrics_registry_;
    bool metrics_enabled_ = false;

    // 配置：构造时一次性读入，运行期不再变化。
    const bool enabled_;
    const int32_t max_concurrency_;
    const int32_t batch_size_;
    const int32_t prepare_workers_;
    const int64_t min_remaining_ms_;
    const int64_t fallback_grace_ms_;
    const int64_t mark_dedup_capacity_;
    const int32_t queue_capacity_;

    // Lock order on rotation: queue_mutex_ before snapshot_mutex_.
    mutable std::shared_mutex snapshot_mutex_;
    std::shared_ptr<const DrainingSnapshot> snapshot_;
    // Retain old tables so refresh, not the last reader, frees them.
    std::vector<std::shared_ptr<AdmissionGeneration>> retired_admissions_;

    mutable std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::deque<ReplicationTask> queue_;
    std::multimap<std::chrono::steady_clock::time_point, ReplicationTask> delayed_retries_;
    std::atomic<uint64_t> generation_{0};

    std::shared_ptr<LoopThread> snapshot_loop_;
    std::vector<std::thread> worker_threads_;
    std::atomic<bool> running_{false};
    // 快照非空的廉价镜像，供读热路径 WantSourceCandidates 判定；随 RefreshDrainingSnapshot
    // 与 Stop 更新，避免读侧为判断「是否有排空」去拿快照锁。
    std::atomic<bool> has_draining_{false};

    Counter m_marked_total_;
    Counter m_mark_dropped_total_;
    Gauge m_queue_depth_;
    Counter m_window_expired_total_;
};

} // namespace kv_cache_manager
