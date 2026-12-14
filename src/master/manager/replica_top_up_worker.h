#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "src/master/common/error_code.h"
#include "src/master/data_storage/data_storage_uri.h"
#include "src/master/metrics/metrics_registry.h"

namespace kv_cache_manager {

class DataStorageManager;
class MetaIndexer;
class MetaIndexerManager;
class MetaSearcher;
class RequestContext;

/**
 * ReplicaTopUpWorker —— Provider 优雅下线窗口内的副本补齐执行器。
 *
 * 读路径命中 draining 节点上的 SERVING location 时，CacheManager 只做「去重 + 入队」，
 * 真正的补齐由本 worker 在后台完成：
 *   分配 dst GA -> BatchAddLocation(CLS_WRITING) -> Copy 搬字节 ->
 *   复核源仍在 -> CAS(CLS_WRITING -> CLS_SERVING)；任一步失败则 CAS 至 CLS_DELETING 并释放
 *   dst GA。提升前的复核不可省：删除请求只选中它当时看到的 location，补齐随后发布的新
 *   副本不在其中，不复核就会把用户已经删掉的条目复活。
 *
 * 与 MigrationManager 的区别：MigrationManager 服务于跨层（热->冷）迁移，其准入按
 * storage hostname 匹配源与目标，同一 PACE storage 内的补齐会被 serving_covered
 * 平凡覆盖而直接判为 kTargetServingExists。这里是同 storage 内的节点级补齐，
 * 因此只复用其模式（生命周期、回滚契约、CAS 语义），不复用其实例。
 *
 * 任务只保留在当前 Leader 内存。切主或崩溃后队列丢失，遗留的 CLS_WRITING 目标
 * 由既有的孤儿清理回收，与 MigrationManager 的契约一致。
 */
class ReplicaTopUpWorker {
public:
    struct Config {
        bool enabled = false;
        // worker 线程数即最大在途 copy 批数：backend->Copy 是同步的，不再另设字节限流。
        uint32_t max_concurrency = 1;
        // 单次出队上限。同一批内共享一次 BatchAddLocation 与一次 Copy。
        uint32_t batch_size = 32;
        // 剩余窗口不足此值则丢弃任务并停止接单，避免产生「dst 已分配但 copy 未完成」的悬挂态。
        uint64_t min_remaining_ms = 90000;
        // Meta 未上报 deadline 时的本地兜底窗口。
        uint64_t fallback_grace_ms = 480000;
        // 读路径去重集合的容量上限，由 CacheManager 持有并读取。
        uint64_t mark_dedup_capacity = 1000000;
        uint32_t queue_capacity = 100000;
    };

    // 一个 location 的全部 spec 一起补齐：保持 spec 集合完整，也避免破坏
    // 选路策略「只看 location_specs().front().uri() 的 host」这一既有假设。
    // 不携带 instance group：本 worker 没有 group 级字节额度（并发闸门就是线程数），
    // 而补齐它需要在读路径上多查一次注册表。
    struct TopUpTask {
        std::string instance_id;
        int64_t block_key = 0;
        std::string src_location_id;
        // 源的 create_time，与 src_location_id 一起构成提升前复核源身份的判据：
        // 只比 id 无法识别「原 location 已删除、随机 id 被新 location 复用」。0 表示提交方
        // 没有携带（例如直接投递的任务），此时只按 id + 状态复核。
        int64_t src_create_time = 0;
        // 执行 Create/Copy/Delete 的 backend unique name，同时也是 dst 落点。
        std::string storage_name;
        struct Spec {
            std::string name;
            DataStorageUri src_uri;
            // LocationSpec 没有独立的 size 字段，字节数取自 URI 的 size 参数。
            uint64_t size = 0;
            // checksum 是 per-spec 的，数据逐字节相同，故逐个继承。
            std::string checksum;
        };
        std::vector<Spec> specs;
        // 读路径去重键。任务终结后回报给 CacheManager，允许该 block 重新被标记。
        std::string dedup_key;
        // 绝对 epoch 毫秒。0 表示 Meta 未上报，由提交方或本 worker 退回兜底窗口。
        uint64_t draining_deadline_ms = 0;
        // 入队时刻（epoch 毫秒），仅用于 duration 指标。
        int64_t enqueue_time_ms = 0;
    };

    // succeeded 携带任务结局，由调用方决定去重标记的去留：成功时补齐已产出健康副本，
    // 应保留标记，否则同一热点 block 会被反复重新标记、反复分配新副本（写放大）；失败时
    // 应释放标记，让后续读能重试。本 worker 只负责如实回报结局。
    using TerminalCallback = std::function<void(const std::string &dedup_key, bool succeeded)>;

    ReplicaTopUpWorker(Config config,
                       std::shared_ptr<MetaIndexerManager> meta_indexer_manager,
                       std::shared_ptr<DataStorageManager> data_storage_manager,
                       std::shared_ptr<MetricsRegistry> metrics_registry = nullptr);
    ~ReplicaTopUpWorker();

    ReplicaTopUpWorker(const ReplicaTopUpWorker &) = delete;
    ReplicaTopUpWorker &operator=(const ReplicaTopUpWorker &) = delete;

    // 必须在 Start 之前设置：worker 线程只持有回调副本，不持有 CacheManager 引用。
    void SetTerminalCallback(TerminalCallback callback);

    void Start();
    void Stop();

    // 有界入队。返回 false 表示未接单（未运行或队列已满），调用方须自行撤销去重标记。
    bool Submit(TopUpTask task);
    // 去重集合已满导致标记被丢弃时的计数入口，与队列满共用同一个 drop 指标。
    void RecordMarkDropped();

    // Reclaimer / GC 孤儿判定使用：在途补齐目标已发布为 CLS_WRITING，但 copy 尚未结束，
    // 运行期不能回收。与 MigrationManager::HasActiveCopyTargetLocation 同构，按
    // (instance_id, block_key) 作用域查找，避免全表扫描与跨 block 的 id 碰撞误判。
    bool HasActiveTopUpDestination(const std::string &instance_id,
                                   int64_t block_key,
                                   const std::string &location_id) const;

    bool enabled() const { return config_.enabled; }
    const Config &config() const { return config_; }
    size_t QueueDepth() const;
    uint64_t CompletedTotal() const { return stat_completed_total_.load(std::memory_order_relaxed); }
    uint64_t WindowExpiredTotal() const { return stat_window_expired_total_.load(std::memory_order_relaxed); }
    uint64_t DroppedTotal() const { return stat_dropped_total_.load(std::memory_order_relaxed); }
    uint64_t CopiedBytesTotal() const { return stat_bytes_total_.load(std::memory_order_relaxed); }

private:
    // 失败阶段，用于 topup.tasks_completed_total{stage=...} 的标签选择。
    // kSourceLost 与 kCopy 分开记：前者是源在补齐途中被删除，字节其实搬成功了。
    enum class FailureStage { kNone, kCreate, kAddLocation, kCopy, kCas, kSourceLost };

    // 一次出队的任务集合。同批任务必须同 instance、同 storage，且 block_key 互不相同，
    // 才能共享一次 BatchAddLocation / Copy / CAS。
    struct PreparedTask {
        const TopUpTask *task = nullptr;
        std::vector<DataStorageUri> src_uris;
        std::vector<DataStorageUri> dst_uris;
        // BatchAddLocation 成功后是可用的 location id；失败时若非空，仅作为回滚定位符。
        std::string dst_location_id;
        bool added = false;
        ErrorCode add_ec = EC_UNKNOWN;
        uint64_t bytes = 0;
    };

    void WorkerLoop();
    void ProcessBatch(std::vector<TopUpTask> tasks);
    void ProcessGroup(const std::string &instance_id, const std::string &storage_name, std::vector<TopUpTask> tasks);
    // 窗口检查置于最前：宁可丢弃，也不产生跨 SIGKILL 边界的悬挂分配。
    bool WindowStillUsable(const TopUpTask &task, uint64_t now_ms) const;
    uint64_t ResolveDeadline(const TopUpTask &task, uint64_t now_ms) const;
    bool AllocateDestinations(RequestContext *request_context,
                              const std::string &trace_id,
                              const std::string &storage_name,
                              const TopUpTask &task,
                              std::vector<DataStorageUri> &out_dst_uris);
    // BatchAddLocation 部分失败后的补偿，规则收口在 MetaSearcher::ReconcileAddLocationRollback：
    // confirmed-success 项走 CAS->DELETING + 删 URI + 删元数据；direct_delete 项直接释放 URI；
    // 元数据状态无法确认的项按接口契约保留 URI（宁漏勿错），由孤儿清理收敛。
    void RollbackFailedAdds(RequestContext *request_context,
                            const std::string &trace_id,
                            const std::string &instance_id,
                            const std::string &storage_name,
                            MetaSearcher &meta_searcher,
                            const std::vector<PreparedTask> &prepared,
                            const std::vector<size_t> &failed_indices);
    // CAS 至 CLS_DELETING -> 释放 dst GA -> 删除元数据。与删除流水线同序，只是内联执行：
    // worker 本身已是后台线程，再排一次队只会把回收推迟到迁移预算之后。仅当每个 URI 都已
    // 释放或确认不存在时才删除元数据，否则保留 CLS_DELETING 让按元数据扫描的 GC 重试。
    void ReleaseDestination(RequestContext *request_context,
                            const std::string &trace_id,
                            const std::string &instance_id,
                            const std::string &storage_name,
                            int64_t block_key,
                            const std::string &dst_location_id,
                            const std::vector<DataStorageUri> &dst_uris);
    // 返回每个 URI 的删除结局，供调用方判断是否可以移除元数据引用。
    std::vector<ErrorCode> ReleaseUris(RequestContext *request_context,
                                       const std::string &trace_id,
                                       const std::string &storage_name,
                                       const std::vector<DataStorageUri> &uris);
    // 提升前复核源仍是读路径命中的那一个，返回与 promotable 同序的判定结果。
    // 与 MigrationManager::IsSourceLocationServing 同构，但按批查询：同组内 block_key
    // 互不相同，一次 BatchGetLocation 就能覆盖全部待提升项。
    std::vector<bool> RevalidateSources(RequestContext *request_context,
                                        MetaSearcher &meta_searcher,
                                        const std::vector<PreparedTask> &prepared,
                                        const std::vector<size_t> &promotable) const;
    void FinishTask(const TopUpTask &task, bool success, FailureStage stage);
    void UpdateQueueDepthLocked();

    // ---- 在途补齐目标登记（保护 CLS_WRITING 目标不被 reclaimer / GC 误判为孤儿）----
    // 各自加锁，调用方不得持有 destinations_mutex_。
    //
    // 一个 block 上可以同时有多份在途预留：读路径的去重键含源 location id，加权选路
    // 可能为同一 block 选出不同的源，max_concurrency > 1 时两个补齐任务并发执行，各自
    // 分配自己的目标。所以登记必须按「份」记账，注销只释放调用方自己登记的那一份 ——
    // 整块注销会让另一个仍在拷贝的目标失去保护，被 reclaimer / GC 当作孤儿物理删除。
    struct DestinationReservation {
        // 已登记但 BatchAddLocation 尚未回填 id 的份数。
        size_t preparing = 0;
        // 已回填 id 的目标集合。
        std::unordered_set<std::string> bound;
    };
    // 一份预留的归属记录，由登记方（ProcessGroup 的 scope guard）持有。
    struct ReservedDestination {
        int64_t block_key = 0;
        // 是否已回填 id：决定注销时是删 bound 里的 id，还是退回一份 preparing。
        bool bound = false;
        std::string location_id;
    };
    void RegisterPreparingDestination(const std::string &instance_id, int64_t block_key);
    void BindDestinationLocation(const std::string &instance_id, int64_t block_key, const std::string &location_id);
    void UnregisterDestination(const std::string &instance_id, const ReservedDestination &reserved);

    Config config_;
    std::shared_ptr<MetaIndexerManager> meta_indexer_manager_;
    std::shared_ptr<DataStorageManager> data_storage_manager_;
    std::shared_ptr<MetricsRegistry> metrics_registry_;
    bool metrics_enabled_ = false;

    TerminalCallback terminal_callback_;

    mutable std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::deque<TopUpTask> queue_;
    // 已观察到的最早 draining 截止时间，用于「停止接单」。过期的值会被清零，
    // 因此一次已经结束的 draining 不会永久挡住后续提交。
    uint64_t earliest_deadline_ms_ = 0;

    std::vector<std::thread> workers_;
    std::atomic<bool> running_{false};
    std::atomic<bool> accepting_submissions_{false};

    std::atomic<uint64_t> stat_completed_total_{0};
    std::atomic<uint64_t> stat_window_expired_total_{0};
    std::atomic<uint64_t> stat_dropped_total_{0};
    std::atomic<uint64_t> stat_bytes_total_{0};

    // 在途补齐目标登记表。键为 (instance_id, block_key)，值为该 block 上全部在途预留：
    // preparing 计数是已登记但 BatchAddLocation 尚未回填 id 的份数（此时保护该 block 下
    // 所有 CLS_WRITING），bound 是已回填的精确 id 集合。
    // 与 MigrationManager::active_tasks_by_instance_ 同构，供 reclaimer / GC 的孤儿判定查询。
    mutable std::mutex destinations_mutex_;
    std::unordered_map<std::string, std::unordered_map<int64_t, DestinationReservation>> active_destinations_;

    Counter m_marked_total_;
    Counter m_mark_dropped_total_;
    Gauge m_queue_depth_;
    Counter m_completed_total_;
    Counter m_failed_create_;
    Counter m_failed_addloc_;
    Counter m_failed_copy_;
    Counter m_failed_cas_;
    Counter m_failed_source_lost_;
    Counter m_bytes_total_;
    Counter m_window_expired_total_;
    Gauge m_duration_ms_;
};

} // namespace kv_cache_manager
