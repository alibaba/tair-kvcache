#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "src/master/common/error_code.h"
#include "src/master/config/migration_strategy.h"
#include "src/master/data_storage/storage_config.h"
#include "src/master/manager/primary_epoch_guard.h"
#include "src/master/manager/schedule_plan_executor.h"
#include "src/master/meta/cache_location.h"
#include "src/master/metrics/metrics_registry.h"

namespace kv_cache_manager {

class MetaIndexerManager;
class DataStorageManager;
class DataStorageSelector;
class EventManager;
class RegistryManager;
class RequestContext;
class MigrationManager;
struct StorageTargetAdmissionResult;

class ReplicaSlots {
public:
    ~ReplicaSlots();
    ReplicaSlots(const ReplicaSlots &) = delete;
    ReplicaSlots &operator=(const ReplicaSlots &) = delete;
    std::size_t size() const { return remaining_; }

private:
    friend class MigrationManager;
    ReplicaSlots(MigrationManager &owner, std::size_t count) : owner_(owner), remaining_(count) {}
    MigrationManager &owner_;
    std::size_t remaining_;
};

/**
 * MigrationManager —— 多层存储迁移统一控制面。
 *
 * 不区分触发来源（水位 / API），按配置的执行方式分发：
 *   - Copy 路径：建目标 location(CLS_WRITING) -> 提交 CacheLocationCopyRequest 给
 *     SchedulePlanExecutor 异步搬字节 -> copy 完成后确认源端仍 SERVING ->
 *     CAS 目标 WRITING->SERVING -> 按 retention 处理源端 -> 清标 -> 移除活跃任务；
 *     失败则 CAS 目标 WRITING->DELETING。
 *   - Mark 路径：通过 MetaIndexer 在 block 级 property 上打标并持久化（Redis + local cache），
 *     供写路径批量查询并由 StartWriteCache 消费。打标天然随元数据持久化，
 *     crash 后自动可见（继续按持久化的 Mark 迁移）。
 *
 * Copy 任务只保留在当前 Leader 内存；切主后不恢复任务，遗留 WRITING 走普通清理。
 * PACE 必须保证 Copy 与 Delete 并发安全，busy 时保留 GA。
 * MigrationManager 维护一个活跃任务集合（instance_id + block_key）用于防重复迁移与并发预算统计。
 *
 * 线程模型：Reclaimer 的 Prepare 与所有 Copy/迁移 cleanup 在共享 SchedulePlanExecutor 中执行，
 * Admin Prepare 保持调用线程同步语义；MigrationManager 监控线程处理已就绪的 Copy 和到期的 Mark。
 */
class MigrationManager : public std::enable_shared_from_this<MigrationManager> {
public:
    // 一条 Copy 迁移请求：把 instance/block 下 src_location 的数据复制到 dst_storage。
    struct MigrationRequest {
        std::string instance_group_name; // ASYNC_REQUIRED 必填（字节额度作用域）；SYNC 内部直调可空
        std::string instance_id;
        int64_t block_key = 0;
        std::string src_location_id;
        std::string src_storage_name; // 执行 Copy 的 backend（一期 = 源 storage 的 unique name）
        std::string dst_storage_name; // 目标 storage（冷层）
        MigrationRetention retention = MigrationRetention::MIGRATION_RETENTION_DELETE_SOURCE;
        MigrationCopyExecutionMode copy_execution_mode = MigrationCopyExecutionMode::SYNC;
        uint64_t copy_max_inflight_bytes = 0; // ASYNC_REQUIRED 必须显式提供非零额度
        AsyncCopyOptions async_copy_options;
        std::string async_operation_id;
        // admission 已定位的源 location 信息，避免批量提交时冗余 BatchGetLocation。
        // DispatchMigrationBatch 和 ASYNC_REQUIRED Submit 必须非空；只有 SYNC Submit
        // 可留空，由 PrepareCopyTask 兼容性地重读 meta。
        std::vector<LocationSpec> src_specs;
        int64_t src_create_time = 0;
        // Admission snapshot only. Destination admission rereads metadata
        // under the shard lock; this value must never overwrite that result.
        std::string src_cache_key_meta;
        // 副本复制（后端节点排空窗口内为热 block 加一份副本）：源与目标是同一个 storage，
        // 保留源端、绝不打标。与热层→冷层迁移共用同一套 Copy 流水线，只靠本标记区分额度与指标。
        bool is_replica_request = false;
        uint64_t replica_generation = 0;
        std::string allocation_session_id = {};
    };

    // Copy 提交的 group 级硬上限。BatchSubmit 在短准入锁 + task_mutex_ 内统计 active 并 reserve，
    // 保证 Admin / Reclaimer 并发提交时不会同时看到同一个空闲 slot。
    struct CopyConcurrencyLimit {
        std::string instance_group_name;
        std::size_t max_concurrency;

        CopyConcurrencyLimit(std::string group_name = "", std::size_t concurrency = SIZE_MAX)
            : instance_group_name(group_name), max_concurrency(concurrency) {}

        bool enabled() const { return !instance_group_name.empty() && max_concurrency != SIZE_MAX; }
    };

    struct MigrationStats {
        uint64_t copy_submitted = 0;
        uint64_t copy_completed = 0;
        uint64_t copy_failed = 0;
        uint64_t copy_cancelled = 0;
        uint64_t async_copy_unknown = 0;
        uint64_t async_copy_inflight_operations = 0;
        uint64_t async_copy_inflight_bytes = 0;
        uint64_t marks_added = 0;
        uint64_t marks_cleared = 0;
        size_t active_copy_tasks = 0;
        size_t active_marks = 0;
    };

    MigrationManager(std::shared_ptr<SchedulePlanExecutor> schedule_plan_executor,
                     std::shared_ptr<MetaIndexerManager> meta_indexer_manager,
                     std::shared_ptr<DataStorageManager> data_storage_manager,
                     std::shared_ptr<MetricsRegistry> metrics_registry = nullptr,
                     std::shared_ptr<EventManager> event_manager = nullptr,
                     std::shared_ptr<RegistryManager> registry_manager = nullptr,
                     std::shared_ptr<DataStorageSelector> data_storage_selector = nullptr);
    ~MigrationManager();
    void SetPrimaryEpochProvider(PrimaryEpochGuard::Provider provider) {
        primary_epoch_guard_.SetProvider(std::move(provider));
    }

    MigrationManager(const MigrationManager &) = delete;
    MigrationManager &operator=(const MigrationManager &) = delete;

    void Start();
    void Stop();

    // ---- Copy 路径 ----
    // 同步完成"建目标 location + 提交 copy 任务"，copy 字节复制异步执行；
    // 返回 EC_OK 表示已成功登记任务（不代表复制完成）。
    // 低层单条接口，当前仅单元测试直接调用；它不接受 group CopyConcurrencyLimit。生产 Admin/Reclaimer
    // 必须通过 DispatchMigrationBatch -> BatchSubmit 进入统一的 group 级原子限流，勿新增生产直调。
    ErrorCode Submit(const std::string &trace_id, MigrationRequest request);

    // 副本复制入口：源与目标是同一个 storage（副本落在其中的不同后端节点），
    // 保留源端、绝不打标。与热层→冷层迁移共用 BatchSubmit 的原子准入、去重、批量
    // Create/AddLocation 与回滚，但走独立的并发额度，避免与真实迁移互相蚕食。
    // 强制 retention=KEEP_BOTH、is_replica_request=true、copy_execution_mode=SYNC；
    // src_storage_name != dst_storage_name 的项按 EC_BADARGS 逐项拒绝。
    // copy_limit 只用 max_concurrency：复制任务的 instance_group_name 恒为空，
    // 额度按全部复制任务统计，已占用但尚未提交的名额也纳入并发上限。
    // 返回值与 requests 逐项对齐。
    std::vector<ErrorCode> SubmitReplicaBatch(const std::string &trace_id,
                                              std::vector<MigrationRequest> requests,
                                              const CopyConcurrencyLimit &copy_limit,
                                              ReplicaSlots *slots = nullptr);

    using ReplicaMarkReleaseCallback = std::function<void(const std::string &, int64_t, const std::string &, uint64_t)>;
    // 通知 ReplicationTrigger 释放某个源 location 的去重键，参数为
    // (instance_id, block_key, src_location_id, generation)。三种情形触发：受理后终态失败、
    // 取消，以及副本完成时新地址已换入源——此后源不再引用排空节点，粘性保留会抑制
    // 同一排空窗口内第二个 provider 的搬迁。交换是全量或部分的都一样释放，因为源在两种
    // 情形下都不再持有被搬走的旧地址。
    // generation 为原始准入代次，旧代次的工作不得清掉新代次的标记。
    // 回调在收尾线程执行，调用方须自行保证线程安全；传 nullptr 注销。
    void SetReplicaMarkReleaseCallback(ReplicaMarkReleaseCallback callback);

    // 放弃某 instance 全部未解决的副本交换围栏，供 RemoveInstance 在 BatchCancel 之前调用。
    // 实例自身的元数据删除会移除源与 tombstone 两行，围栏随之失去保护对象。按粘性标记
    // 选取而非按 state 枚举，以免被并发的 Cancel 状态迁移漏掉。每条发一次审计。
    void AbandonUnresolvedReplicaSwaps(const std::string &instance_id);

    // ---- copy 任务完成回调（监控线程驱动，亦可供测试直接调用） ----
    void OnTaskSuccess(const std::string &instance_id, int64_t block_key);
    void OnTaskFailed(const std::string &instance_id, int64_t block_key, ErrorCode reason);
    void OnTaskUnknown(const std::string &instance_id,
                       int64_t block_key,
                       const std::string &reason,
                       bool record_completion = true);

    // ---- Mark 路径（MetaIndexer 持久化：block 级 property，随元数据落 Redis + local cache） ----
    // 打标/清标走 ReadModifyWriteBlock 只写 property（不动 location）；查标走 GetProperties。
    ErrorCode MarkForTieredWrite(const std::string &instance_id,
                                 const std::vector<int64_t> &block_keys,
                                 const std::string &dst_storage_name,
                                 int64_t timeout_ms = MigrationMarkMethod::kDefaultTimeoutMs);
    bool IsMarkedForTieredWrite(const std::string &instance_id, int64_t block_key);
    std::string GetTieredWriteTarget(const std::string &instance_id, int64_t block_key);
    // 按 expected target+deadline 条件清除 mark（不匹配则不清，防止清掉同 block 新 mark）。
    // FinishWriteCache / OnTaskSuccess 使用此接口替代旧的无条件 ClearTieredWriteMark。
    bool ClearTieredWriteMarkIfMatch(const std::string &instance_id,
                                     int64_t block_key,
                                     const std::string &expected_target,
                                     int64_t expected_deadline_ms);

    // mark 查询结果严格与输入 key 对齐；读取失败不能伪装成 no-mark。
    enum class MarkQueryState {
        kNoMark,
        kValid,
        kExpired,
        kBlockNotFound,
        kReadError,
    };
    struct MarkQueryResult {
        MarkQueryState state = MarkQueryState::kNoMark;
        ErrorCode ec = EC_OK;
        // target/deadline 在 kValid/kExpired 时保存查询快照，供 match-clear 使用。
        std::string target;
        int64_t deadline_ms = 0;

        bool HasValidMark() const { return state == MarkQueryState::kValid; }
        bool IsReadError() const { return state == MarkQueryState::kReadError; }
    };

    // 批量查询（写路径优化，避免逐 block 元数据往返）；out 与 block_keys 严格同序、同长度。
    // EC_NOENT 映射为 kBlockNotFound，不算读取故障；其他逐 key 错误返回 EC_PARTIAL_OK/EC_ERROR。
    // 非 const：发现 kExpired mark 时会触发条件清理。
    ErrorCode BatchGetTieredWriteTargets(const std::string &instance_id,
                                         const std::vector<int64_t> &block_keys,
                                         std::vector<MarkQueryResult> &out);

    // Mark 持久化属性名（block 级 property）。
    static const std::string PROPERTY_TIERED_WRITE_TARGET; // 值=目标冷 storage；空串=未打标/已清
    static const std::string PROPERTY_TIERED_WRITE_DEADLINE_MS; // 值=正数过期时间戳(ms)；非法值按 malformed 清理

    // ---- 任务控制 ----
    ErrorCode Cancel(const std::string &instance_id, int64_t block_key);
    std::vector<ErrorCode> BatchCancel(const std::string &instance_id, const std::vector<int64_t> &block_keys);

    // ---- 查询（防重复迁移 + 并发预算） ----
    bool HasMigrationTask(const std::string &instance_id, int64_t block_key) const;
    // Reclaimer 孤儿检测使用：运行期不能回收活跃 Copy 任务正在写入的目标 location。
    // 按 (instance_id, block_key) 作用域查找：location_id 不保证跨 instance/block 全局唯一，
    // 且作用域查找为 O(1)（避免全表扫描）。
    bool HasActiveCopyTargetLocation(const std::string &instance_id,
                                     int64_t block_key,
                                     const std::string &location_id) const;
    // 删除准入使用：副本复制会就地改写源 location 的分片地址，因此源行的内容在任务活跃期间
    // 可变。任何按热视图快照授权的删除都可能把陈旧地址以 DELETING 写回，覆盖已采纳的源。
    // 任务活跃期间（含未解决收敛态）源行一律拒绝删除准入。与目标围栏同样是 O(1) 作用域查找。
    bool HasActiveCopySourceLocation(const std::string &instance_id,
                                     int64_t block_key,
                                     const std::string &location_id) const;
    // A snapshot can filter candidates but cannot authorize deletion.
    CopyLocationFenceSnapshot SnapshotCopyLocationFences(const std::string &instance_id, const KeyVector &keys) const;
    size_t ActiveTaskCount() const;
    // 按任务提交时记录的 instance group 统计活跃 Copy，用于统一的 group 级硬限流。
    size_t ActiveTaskCountForGroup(const std::string &instance_group_name) const;
    // 副本复制的独立计数：只统计 is_replica_request 的活跃任务，不参与上面的 group 预算。
    size_t ActiveReplicaCount() const;
    ReplicaSlots AcquireReplicaSlots(size_t limit, size_t want, const std::atomic<bool> &trigger_running);
    void WakeReplicaCapacityWaiters();
    // 仅供诊断/测试；生产 group 并发预算统一使用 ActiveTaskCountForGroup。
    size_t ActiveTaskCountForInstances(const std::vector<std::string> &instance_ids) const;
    // 取指定 instance 的活跃 copy task block_key 列表（用于 drain 前 BatchCancel）。
    std::vector<int64_t> GetActiveBlockKeysForInstance(const std::string &instance_id) const;
    // drain 等待只关心在途拷贝。未解决交换的围栏不是可取消的在途工作，取消对它返回 busy，
    // 等它收敛会把 RemoveInstance 拖到超时；围栏改在 indexer 摘除之后放弃。
    bool HasDrainableCopyTask(const std::string &instance_id) const;

    // instance 级 draining：RemoveInstance 期间阻止该 instance 的所有新迁移提交。
    // Submit/BatchSubmit 在短准入锁下检查此集合，并在释放锁前登记 preparing reservation；
    // BeginDrainingInstance 拿同一把锁 insert 后，早于它准入的任务已对 drain 快照可见，晚于它的
    // 提交则直接拒绝。覆盖 reclaimer + admin 两条提交路径，且不等待其他 instance 的慢 I/O。
    void BeginDrainingInstance(const std::string &instance_id);
    void EndDrainingInstance(const std::string &instance_id);

    // ---- Copy 准入策略（CacheReclaimer / AdminServiceImpl 共用） ----
    enum class CopyAdmissionStatus {
        kAccept,
        kAlreadyMigrating,      // 该 block_key 已有活跃 Copy 任务
        kTargetServingExists,   // 目标 storage 上已存在 SERVING 副本
        kTargetWritingExists,   // 目标 storage 上存在 WRITING 副本（可能为其他迁移半成品）
        kSourceServingNotFound, // 源 storage 上没有 SERVING 副本，无可复制源
    };

    struct CopyAdmission {
        CopyAdmissionStatus status = CopyAdmissionStatus::kAccept;
        const CacheLocation *src_location = nullptr; // 仅 kAccept 时有效
    };

    // 在某个候选 block 上做迁移准入判断（不修改元数据）。
    // - instance_id/block_key：候选 block 的实例作用域与 block id；
    // - loc_map：该 block 当前所有 CacheLocation（来自 MetaSearcher::BatchGetLocation）；
    // - src_storage_name / dst_storage_name：迁移源/目标 storage 的 unique name；
    // - relax_target_coverage：true 时跳过目标覆盖计算，源 SERVING 存在即 kAccept。
    //   副本复制的源与目标是同一个 storage，覆盖判断必然命中 kTargetServingExists，
    //   因此该路径不能复用默认准入。（BatchSubmit 不做准入，本参数只服务 Dispatch 路径。）
    CopyAdmission CheckCopyAdmission(const std::string &instance_id,
                                     int64_t block_key,
                                     const CacheLocationMap &loc_map,
                                     const std::string &src_storage_name,
                                     const std::string &dst_storage_name,
                                     bool relax_target_coverage = false) const;

    // ---- 编排入口（API 触发，供 CacheManager::MigrateCache 薄 facade 调用）----
    // 承载迁移编排本身：候选选择 + location 批查(MetaSearcher) + 逐 block 准入(CheckCopyAdmission)
    // + Copy(BatchSubmit)/Mark(MarkForTieredWrite) 分发与 copy 失败回落 + accepted/rejected 统计。
    // 前置条件（instance 存在、meta_indexer 非空、target 已注册、group 有 strategy）由 facade
    // 完成后再调本方法；meta_indexer 由调用方传入（facade 已按 instance 取得并做非空校验）。
    struct MigrateResult {
        ErrorCode ec = EC_OK;
        int64_t accepted = 0;
        int64_t rejected = 0;
        std::string message;
    };
    MigrateResult MigrateCache(RequestContext *request_context,
                               const std::string &trace_id,
                               const std::string &instance_group_name,
                               const std::string &instance_id,
                               const std::shared_ptr<MetaIndexer> &meta_indexer,
                               const std::string &src_name,
                               const std::string &dst_name,
                               bool do_copy,
                               bool do_mark,
                               const std::vector<int64_t> &explicit_block_keys,
                               int64_t sample_count,
                               std::size_t copy_max_concurrency,
                               int64_t mark_timeout_ms);

    // ---- 共享迁移分发（Admin MigrateCache 与 CacheReclaimer 两路共用）----
    // 对已准备好的 (batch, loc_maps) 执行：逐 block 准入(CheckCopyAdmission) + copy/mark 分类
    // + BatchSubmit + copy 失败回落 mark + MarkForTieredWrite。
    // 两路差异通过 params 参数化（copy slot 限制 / retention / mark timeout / mark 去重）。
    struct DispatchBatchParams {
        bool do_copy = false;
        bool do_mark = false;
        // 有 group 硬限制时，max_copy_slots 仅用于零空闲 slot 的快速剪枝，不能按候选数
        // 截断：候选可能因字节不足被拒，仍需尝试后续较小项。没有 group 硬限制的内部
        // 调用继续使用本批次软上限；实际 group 并发/字节准入由 BatchSubmit 原子执行。
        std::size_t max_copy_slots = SIZE_MAX;
        CopyConcurrencyLimit copy_limit;
        MigrationRetention retention = MigrationRetention::MIGRATION_RETENTION_DELETE_SOURCE;
        MigrationCopyExecutionMode copy_execution_mode = MigrationCopyExecutionMode::SYNC;
        uint64_t copy_max_inflight_bytes = 0;
        AsyncCopyOptions async_copy_options;
        int64_t mark_timeout_ms = MigrationMarkMethod::kDefaultTimeoutMs;
        bool dedup_marks = false; // true=跳过已打标的 block（reclaimer 用；Admin 显式指定 block 不需要）
        bool relax_target_coverage = false; // 透传给 CheckCopyAdmission；副本复制用（同 storage 源=目标）
    };
    struct DispatchBatchResult {
        int64_t copy_submitted = 0;
        int64_t copy_failed = 0;
        int64_t mark_submitted = 0;
    };

    // Reclaimer 只在其单线程中选择候选并生成 pending-delete 快照；Job 跨异步边界后完全
    // own 输入。worker 会重新读取当前 instance/config/strategy/location，再进入统一分发。
    struct AsyncMigrationPrepareJob {
        std::string trace_id;
        std::string instance_group_name;
        std::string instance_id;
        std::string source_storage_name;
        std::string target_storage_name;
        std::vector<int64_t> block_keys;
        std::vector<std::vector<std::string>> pending_location_ids_by_block;
        std::function<void(const DispatchBatchResult &)> on_dispatched;
    };

    // 同一路由最多保留一个 queued/running Prepare。返回 true 仅表示 Job 已入队；实际
    // Copy/Mark 准入结果通过 on_dispatched 和 MigrationManager 指标观察。
    bool SubmitAsyncMigrationPrepare(AsyncMigrationPrepareJob job);
    // 用于 Reclaimer 的轻量 backpressure；包含 queued 与正在执行的 Prepare，不替代 Copy 硬准入。
    std::size_t PendingAsyncMigrationPrepareCountForGroup(const std::string &instance_group_name) const;

    DispatchBatchResult DispatchMigrationBatch(const std::string &trace_id,
                                              const std::string &instance_id,
                                              const std::string &src_name,
                                              const std::string &dst_name,
                                              const std::vector<int64_t> &batch,
                                              const std::vector<CacheLocationMap> &loc_maps,
                                              const DispatchBatchParams &params);

    // ---- 统计 ----
    MigrationStats GetStats() const;

private:
    friend class ReplicaSlots;
    void ReleaseReplicaSlots(size_t count);
    PrimaryEpochGuard primary_epoch_guard_;
    // 仅供 DispatchMigrationBatch 使用的 prepared-request API，返回结果与 requests 逐项对齐。
    // 前置条件：同批 request 属于同一 instance、目标 storage 相同、block_key 已去重，且每项已经
    // 完成 admission 并填充非空 src_location_id/src_storage_name/src_specs。实现仍在入口做轻量
    // shape 校验，违反 contract 时整批返回 EC_BADARGS，不进入 reservation/backend/meta I/O。
    std::vector<ErrorCode> BatchSubmit(const std::string &trace_id,
                                       std::vector<MigrationRequest> requests,
                                       CopyConcurrencyLimit copy_limit = CopyConcurrencyLimit(),
                                       bool lifecycle_lock_held = false,
                                       bool replica_limit = false,
                                       ReplicaSlots *replica_slots = nullptr);

    // ---- 仅供测试/诊断（BUILD 通过 -fno-access-control 访问）----
    std::string GetActiveTaskDstLocation(const std::string &instance_id, int64_t block_key) const;
    void DebugInsertActiveCopyTask(const std::string &instance_id, int64_t block_key, const std::string &dst_location_id);
    void DebugEnableCopySubmissionsForTest();
    std::size_t PendingAsyncMigrationPrepareCountForTest() const;

    // 活跃 Copy 任务的收尾状态机。用于让外部 Cancel 线程与单一 monitor 完成线程在
    // task_mutex_ 内原子认领"谁负责收尾"，避免 cancel 与 promote 并发误删刚提升的目标。
    //   kPreparing  —— 已通过准入并占位，目标 location 可能尚未发布/尚未绑定 id；
    //   kPrepareCancelling —— prepare 阶段收到取消，提交线程负责停止提交并清理 reservation/目标；
    //   kRunning    —— copy 已进入提交阶段、future 未完成，正常态；
    //   kCompleting —— monitor 已认领完成（promote/失败清理进行中），此后 Cancel 太晚；
    //   kCancelling —— 外部已请求取消，收尾推迟到 future 完成时由 monitor 执行（删 WRITING 目标、不 promote）；
    //   kUnresolvedReplica —— 副本交换已受理但视图未收敛/未获持久证明。保留本条目即保留
    //     HasActiveCopyTargetLocation 围栏，使 reclaim 与 GC 都不会把目标当作 orphan WRITING
    //     而物理释放持久源正在引用的地址。由后台收敛工作推进，收敛后移除。
    enum class CopyTaskState {
        kPreparing,
        kPrepareCancelling,
        kRunning,
        kCompleting,
        kCancelling,
        kUnresolvedReplica
    };

    // 单个活跃 Copy 任务的上下文。
    struct CopyTaskContext {
        uint64_t primary_epoch = 1;
        std::uint64_t copy_task_id = 0;
        std::string instance_group_name;
        std::string instance_id;
        int64_t block_key = 0;
        std::string src_location_id;
        int64_t src_create_time = 0; // 提交时源 location 的 create_time，OnTaskSuccess 比对以防 id 复用
        std::string src_storage_name;
        std::string dst_storage_name;
        std::string dst_location_id;
        MigrationRetention retention = MigrationRetention::MIGRATION_RETENTION_DELETE_SOURCE;
        MigrationCopyExecutionMode copy_execution_mode = MigrationCopyExecutionMode::SYNC;
        std::string async_operation_id;
        bool async_credit_active = false;
        std::chrono::steady_clock::time_point submit_time;
        uint64_t total_bytes = 0;        // 源端各 spec 字节数之和（取自 uri size 参数）
        std::string mark_target;         // 提交时 mark 的 target（空=无 mark，用于 match-clear）
        int64_t mark_deadline_ms = 0;    // 提交时 mark 的 deadline（用于 match-clear）
        bool is_replica_request = false; // 副本复制任务：独立并发额度 + 独立指标维度
        uint64_t replica_generation = 0;
        // 副本复制实际搬迁的 spec（name_id + uri 即身份，uri 是源当前持有的旧地址）。
        // 完成时据此把这些 spec 的新 GA 地址换入源 location，源的分片个数与顺序不变。
        // 非副本任务为空。
        std::vector<LocationSpec> moved_specs;
        // 交换证据：首次 modifier 接受时产出的新地址集合与 tombstone 字节。视图分歧的
        // 收敛写入按此重建交换后的一对行，不依赖可能已分歧的当前行内容。
        MetaSearcher::AdoptReplicaResult replica_evidence;
        // 粘性标记：本条目是否处于「交换未解决」状态。收敛/放弃都按此标记选取，
        // 而非仅按 state 枚举，以免任何状态迁移静默丢掉围栏。
        bool replica_swap_unresolved = false;
        bool replica_retirement_pending = false;
        uint32_t replica_resolve_attempts = 0;
        // 单飞标记：同一 (instance, block) 的收敛在同一时刻只允许一个后台 pass 推进。
        // 两个 pass 并发退休同一个 tombstone 会重复扣减其字节。
        bool replica_resolve_in_flight = false;
        std::chrono::steady_clock::time_point next_resolve_attempt;
        CopyTaskState state = CopyTaskState::kRunning; // 收尾认领状态

        bool HasUnboundTarget() const {
            return dst_location_id.empty() &&
                   (state == CopyTaskState::kPreparing || state == CopyTaskState::kPrepareCancelling);
        }
    };

    struct PendingCopy {
        std::string instance_id;
        int64_t block_key = 0;
        uint64_t copy_task_id = 0;
        std::future<PlanExecuteResult> future;
    };

    struct CopyReady {
        bool ready = false; // guarded by MonitorState::mutex
    };

    struct ExpiringMark {
        int64_t deadline_ms = 0;
        std::string instance_id;
        int64_t block_key = 0;
        std::string target_storage;
        uint64_t primary_epoch = 1;
    };

    struct ExpiringMarkGreater {
        bool operator()(const ExpiringMark &lhs, const ExpiringMark &rhs) const {
            return lhs.deadline_ms > rhs.deadline_ms;
        }
    };

    // 解析源 location -> 在目标 storage 预分配 dst_uris -> 建目标 location(CLS_WRITING)。
    // 成功时填充 out_ctx、out_src_uris、out_dst_uris。
    ErrorCode PrepareCopyTask(const std::string &trace_id,
                              MigrationRequest &request,
                              CopyTaskContext &out_ctx,
                              std::vector<DataStorageUri> &out_src_uris,
                              std::vector<DataStorageUri> &out_dst_uris);

    // 按目标 Location ID 非阻塞提交删除任务（失败 / 取消时清理半成品）。返回不代表删除已完成。
    void SubmitTargetLocationDelete(const CopyTaskContext &ctx);
    // 提交源 location 的删除任务（delete_source retention）。
    void SubmitSourceLocationDelete(const CopyTaskContext &ctx);
    // Copy 成功回调收尾前，确认源 location 仍可作为有效源副本。
    bool IsSourceLocationServing(const CopyTaskContext &ctx) const;
    void RecordCopySubmission(const CopyTaskContext &ctx, const std::string &trace_id);
    // Pre-submit rollback owns the same cleanup, but is not a submitted task's terminal event.
    // notify_replica_failure=false 用于「副本已存在」的收尾（如 promotion_sync_unconfirmed）：
    // 目标已 SERVING、两份副本都保留，不应释放触发器去重键，否则会反复重复复制。
    void CompleteCopyTaskAsFailed(const CopyTaskContext &ctx,
                                  const std::string &fail_reason,
                                  bool record_completion = true,
                                  bool notify_replica_failure = true);
    void OnTaskFailedInternal(const std::string &instance_id,
                              int64_t block_key,
                              const std::string &fail_reason,
                              bool record_completion = true);
    void CompleteCopyTaskAsSucceeded(const CopyTaskContext &ctx);
    void CompleteCopyTaskAsUnknown(const CopyTaskContext &ctx,
                                   const std::string &fail_reason,
                                   bool record_completion = true);
    // Release task ownership and record failure without touching either Location.
    void FinishCopyTaskAsFailed(const CopyTaskContext &ctx,
                                const std::string &fail_reason,
                                bool record_completion = true,
                                bool notify_replica_failure = true);
    bool ReserveAsyncCopyCredit(const MigrationRequest &request, uint64_t total_bytes);
    void ReleaseAsyncCopyCredit(const CopyTaskContext &ctx);

    std::shared_ptr<CopyReady> AttachCopyReadiness(CacheLocationCopyRequest &request);
    void RegisterCopyCompletion(const std::shared_ptr<CopyReady> &ready,
                                const CopyTaskContext &ctx,
                                std::future<PlanExecuteResult> future);
    void MonitorLoop();
    void ProcessReadyCopy(PendingCopy copy);
    void CompleteCopyTaskAfterSourceCheck(const CopyTaskContext &ctx);

    // 取指定 instance 的 MetaIndexer（可能为 nullptr）。
    std::shared_ptr<MetaIndexer> GetIndexer(const std::string &instance_id) const;
    // MigrateCache 候选选取：显式 block_keys 优先；否则按 sample_count 采样（<=0 用默认 100）。
    std::pair<ErrorCode, std::vector<std::int64_t>>
    SelectMigrationCandidateKeys(RequestContext *request_context,
                                 const std::string &trace_id,
                                 const std::vector<int64_t> &explicit_block_keys,
                                 int64_t sample_count,
                                 const std::shared_ptr<MetaIndexer> &meta_indexer) const;
    bool ClearTieredWriteMarkIfMatchInternal(const std::string &instance_id,
                                             int64_t block_key,
                                             const std::string &expected_target,
                                             int64_t expected_deadline_ms,
                                             bool is_expiry = false,
                                             std::optional<uint64_t> expected_epoch = std::nullopt);
    void EnqueueMarkExpiry(ExpiringMark mark);
    size_t ActiveTaskCountUnsafe() const; // 调用方持有 task_mutex_
    size_t ActiveTaskCountForGroupUnsafe(const std::string &instance_group_name) const; // 调用方持有 task_mutex_
    // 副本复制专用计数：只统计 is_replica_request 的活跃任务，且要求 group 名相等。
    // 复制请求的 instance_group_name 恒为空，因此与真实迁移（group 名非空）天然不重叠，
    // 两条路径各自独立核算额度，互不蚕食。调用方持有 task_mutex_。

    // ---- 活跃任务表操作收口（均要求调用方持有 task_mutex_）----
    // 统一处理"内层 map 空则 erase 外层 + 更新 active gauge"，避免各业务路径重复手写、遗漏。
    // 业务语义的 stats/event 仍由各调用方按转换语义各自发出。
    // 插入成功返回 true；若该 (instance, block) 已存在活跃任务则不插入并返回 false（调用方据此回滚）。
    bool InsertActiveTaskLocked(CopyTaskContext ctx);
    // 原子完成 (instance, block) 存在性检查与 preparing 占位；占位会立即参与去重、并发预算和
    // Reclaimer active-target 判断。调用方不得把 check/insert 拆成两个临界区。
    std::uint64_t ReservePreparingTaskLocked(const MigrationRequest &request);
    // 将 PrepareCopyTask 产出的完整上下文（尤其 dst_location_id）绑定到既有 preparing 占位；
    // 不改变状态。仅当对应 entry 仍为 kPreparing 时成功。
    bool UpdatePreparingTaskLocked(CopyTaskContext &ctx);
    // kPreparing -> kRunning；其他状态一律失败，避免覆盖并发状态转换。
    bool MarkTaskRunningLocked(const std::string &instance_id, int64_t block_key);
    // 仅移除仍由提交线程持有的 kPreparing/kPrepareCancelling entry，避免失败清理误删已进入
    // 运行/收尾阶段的任务。
    bool RemovePreparingTaskLocked(const std::string &instance_id, int64_t block_key, std::uint64_t copy_task_id);
    // 移除 (instance, block) 的活跃任务；不存在返回 false。
    bool RemoveActiveTaskLocked(const std::string &instance_id, int64_t block_key);
    // 仅判断 (instance, block) 是否已有活跃任务（存在性查询，不拷贝 ctx）。
    bool HasActiveTaskLocked(const std::string &instance_id, int64_t block_key) const;

    // ---- 收尾认领（均要求调用方持有 task_mutex_）----
    enum class ClaimResult {
        kClaimedRunning,
        kWasCancelling,
        kBusyPreparing,
        kBusyCompleting,
        kNotFound,
    };
    // monitor 完成路径认领：kRunning→置 kCompleting 并拷 ctx（kClaimedRunning）；
    // kCancelling→置 kCompleting 返回 kWasCancelling。
    ClaimResult ClaimForCompletionLocked(const std::string &instance_id,
                                         int64_t block_key,
                                         CopyTaskContext &out_ctx,
                                         uint64_t copy_task_id = 0);
    enum class CancelResult { kMarked, kMarkedPreparing, kAlreadyCancelling, kBusyCompleting, kNotFound };
    // 外部 Cancel 认领：kPreparing→kPrepareCancelling（由提交线程清理）；
    // kRunning→kCancelling（future 完成后清理）；两个 cancelling 状态均幂等；kCompleting→太晚。
    CancelResult MarkCancellingLocked(const std::string &instance_id, int64_t block_key);
    // 取消任务的延迟收尾（monitor 线程，入口不持锁）：删 WRITING 目标（源不动）+ 移除活跃任务
    // + cancelled 终态 metric/event/log。仅由 OnTaskSuccess/OnTaskFailed 在认领到 kWasCancelling 时调用。
    void CompleteCancelledTask(const CopyTaskContext &ctx, bool record_completion = true);

    // 通知 ReplicationTrigger 释放该源 location 的去重键（若已注册回调）。锁内拷贝、锁外调用，
    // 避免回调反向拿锁造成死锁。携带原始准入代次。触发情形见 SetReplicaMarkReleaseCallback。
    void NotifyReplicaMarkRelease(const CopyTaskContext &ctx);

    // Retire metadata only: the storage backend may have reused the abandoned addresses.
    bool RetireReplicaTombstone(const std::shared_ptr<MetaIndexer> &indexer,
                                RequestContext *request_context,
                                const CopyTaskContext &ctx,
                                const CacheLocationConstPtr &tombstone,
                                const MetaSearcher::AdoptReplicaResult &evidence);

    // 权威视图证明：Sync 后读回 {src,dst} 两行，要求源持新地址、tombstone 为 DELETING
    // 且持被放弃的旧地址。GetLocationsFromPrimary 即权威视图——默认路由读持久后端，
    // memory_primary 路由读缓存（该模式下缓存本就是权威，备份是文档化的有损尽力而为）。
    // 两行必须一次读回：持久写入单元是覆盖这两个 field 的一次 HSET，分两次读可能看到撕裂对。
    // tombstone_present reports presence in the authoritative view only.
    bool ReplicaSwapProven(const std::shared_ptr<MetaIndexer> &indexer,
                           RequestContext *request_context,
                           const CopyTaskContext &ctx,
                           const MetaSearcher::AdoptReplicaResult &evidence,
                           bool &tombstone_present);
    bool HotReplicaSwapConverged(const std::shared_ptr<MetaIndexer> &indexer,
                                 RequestContext *request_context,
                                 const CopyTaskContext &ctx,
                                 const MetaSearcher::AdoptReplicaResult &evidence,
                                 CacheLocationConstPtr *out_tombstone = nullptr);
    enum class ReplicaSwapResolution {
        kUnresolved,
        kRetirementPending,
        kResolved
    };
    ReplicaSwapResolution ResolveReplicaSwap(MetaSearcher &meta_searcher,
                                             const std::shared_ptr<MetaIndexer> &indexer,
                                             RequestContext *request_context,
                                             const CopyTaskContext &ctx,
                                             const MetaSearcher::AdoptReplicaResult &evidence);
    void RetainUnresolvedReplicaLocked(const CopyTaskContext &ctx);
    void ScheduleUnresolvedReplicaResolution(std::uint64_t generation);
    void ProcessUnresolvedReplicaSwaps(std::uint64_t generation);

    struct AsyncMigrationPrepareKey {
        std::uint64_t generation = 0;
        std::string instance_group_name;
        std::string instance_id;
        std::string source_storage_name;
        std::string target_storage_name;

        bool operator==(const AsyncMigrationPrepareKey &other) const {
            return generation == other.generation && instance_group_name == other.instance_group_name &&
                   instance_id == other.instance_id && source_storage_name == other.source_storage_name &&
                   target_storage_name == other.target_storage_name;
        }
    };
    struct AsyncMigrationPrepareKeyHash {
        std::size_t operator()(const AsyncMigrationPrepareKey &key) const;
    };

    void RunAsyncMigrationPrepare(AsyncMigrationPrepareJob job, std::uint64_t generation);
    void FinishAsyncMigrationPrepare(const AsyncMigrationPrepareKey &key);
    DispatchBatchResult DispatchMigrationBatchWithLifecycleLockHeld(const std::string &trace_id,
                                                                    const std::string &instance_id,
                                                                    const std::string &src_name,
                                                                    const std::string &dst_name,
                                                                    const std::vector<int64_t> &batch,
                                                                    const std::vector<CacheLocationMap> &loc_maps,
                                                                    const DispatchBatchParams &params);
    ErrorCode CheckTargetStorageAdmission(const std::string &trace_id,
                                          const std::string &instance_group_name,
                                          const std::string &instance_id,
                                          const std::string &target_storage_name,
                                          StorageTargetAdmissionResult *out_admission = nullptr) const;

    struct PreparedTargetQuotaUsage {
        std::uint64_t total_bytes = 0;
        std::array<std::uint64_t, ToIndex(DataStorageType::COUNT)> bytes_by_type{};
    };
    struct PreparedTargetQuotaShard {
        std::mutex mutex;
        std::unordered_map<std::string, PreparedTargetQuotaUsage> usage_by_group;
    };
    // Entries exist only while a batch has unaccounted target bytes. Shard locks cover a local
    // quota snapshot and reservation, never allocation or metadata I/O.
    std::array<PreparedTargetQuotaShard, 32> prepared_target_quota_;

    std::shared_ptr<SchedulePlanExecutor> schedule_plan_executor_;
    std::shared_ptr<MetaIndexerManager> meta_indexer_manager_;
    std::shared_ptr<DataStorageManager> data_storage_manager_;
    std::shared_ptr<MetricsRegistry> metrics_registry_;
    std::shared_ptr<EventManager> event_manager_;
    std::shared_ptr<RegistryManager> registry_manager_;
    std::shared_ptr<DataStorageSelector> data_storage_selector_;
    const size_t copy_batch_max_uris_;
    const uint64_t copy_batch_max_bytes_;
    bool metrics_enabled_ = false;

    // 活跃 Copy 任务表。
    mutable std::mutex task_mutex_;
    std::condition_variable replica_capacity_cv_;
    size_t active_replica_count_ = 0;
    size_t reserved_replica_slots_ = 0;
    std::uint64_t next_copy_task_id_ = 0;
    std::optional<std::uint64_t> scheduled_replica_resolution_generation_;
    std::unordered_map<std::string, std::unordered_map<int64_t, CopyTaskContext>> active_tasks_by_instance_;

    struct AsyncCopyGroupUsage {
        uint64_t inflight_operations = 0;
        uint64_t inflight_bytes = 0;
    };
    mutable std::mutex async_copy_usage_mutex_;
    // Exact operation-id ledger makes inflight -> released credit a
    // one-way, exactly-once transition even if an error path is retried.
    std::unordered_set<std::string> async_copy_inflight_operation_ids_;
    std::unordered_map<std::string, AsyncCopyGroupUsage> async_copy_usage_by_group_;

    struct MonitorState {
        std::mutex mutex;
        std::condition_variable cv;
        bool running = false;
        // Each submission has a distinct token. Stop drops both queues; a late
        // callback cannot find an entry for its token in a subsequent run.
        std::unordered_map<std::shared_ptr<CopyReady>, PendingCopy> pending_copies;
        std::deque<PendingCopy> ready_copies;
        std::priority_queue<ExpiringMark, std::vector<ExpiringMark>, ExpiringMarkGreater> marks;
    };
    const std::shared_ptr<MonitorState> monitor_ = std::make_shared<MonitorState>();

    // 线程与生命周期。
    std::thread monitor_thread_;
    std::atomic<bool> accepting_copy_submissions_{false};
    // Lock order: lifecycle, prepared target quota shard, copy submission, active tasks.
    std::shared_mutex copy_submission_lifecycle_mutex_;
    // 短准入锁：仅保护 accepting/draining 检查与 preparing reservation，不覆盖 backend/meta I/O。
    std::mutex copy_submission_mutex_;
    // draining 中的 instance（copy_submission_mutex_ 保护）。非空即拒绝该 instance 的新提交。
    std::unordered_set<std::string> draining_instances_;

    // 异步 Prepare 仅记录轻量 route key；不持有 Reclaimer 指针。Stop 递增 generation 使
    // 已排队的旧 leader Job 自动失效，避免切主后执行陈旧策略。
    static constexpr std::size_t kMaxPendingAsyncMigrationPrepareJobs = 1024;
    mutable std::mutex async_prepare_mutex_;
    std::unordered_set<AsyncMigrationPrepareKey, AsyncMigrationPrepareKeyHash> pending_async_prepare_jobs_;
    std::atomic<std::uint64_t> copy_submission_generation_{0};

    // 统计计数（原子，GetStats 汇总）。
    std::atomic<uint64_t> stat_copy_submitted_{0};
    std::atomic<uint64_t> stat_copy_completed_{0};
    std::atomic<uint64_t> stat_copy_failed_{0};
    std::atomic<uint64_t> stat_copy_cancelled_{0};
    std::atomic<uint64_t> stat_async_copy_unknown_{0};
    std::atomic<uint64_t> stat_marks_added_{0};
    std::atomic<uint64_t> stat_marks_cleared_{0};

    // 可观测指标（仅 metrics_enabled_ 时使用）
    Counter m_tasks_submitted_total_;
    Counter m_tasks_completed_success_;
    Counter m_tasks_completed_failed_;
    Counter m_tasks_completed_cancelled_; // cancelled 终态，与 success/failed 对称
    Gauge m_tasks_active_;
    Counter m_copy_bytes_total_;
    Gauge m_copy_duration_ms_;
    Gauge m_marks_active_;
    Counter m_marks_consumed_total_;
    Counter m_marks_expired_total_; // 超时过期清除的 mark（与 consumed 区分：浪费 vs 有效消费）
    Counter m_mark_query_errors_total_;

    // 副本复制（kind="replication"）维度：与上面无 tag 的迁移序列互斥累加，
    // 因此按 name 求和仍是总量，不会重复计数。复制绝不打标，故没有 marks_* 序列。
    Counter m_replication_tasks_submitted_total_;
    Counter m_replication_tasks_completed_success_;
    Counter m_replication_tasks_completed_failed_;
    Counter m_replication_tasks_completed_cancelled_;
    Counter m_replication_copy_bytes_total_;

    // 去重键释放回调（ReplicationTrigger 注册）。触发情形见 SetReplicaMarkReleaseCallback。
    std::mutex replica_mark_cb_mutex_;
    ReplicaMarkReleaseCallback replica_mark_release_cb_;

    void UpdateActiveTasksGauge(); // 调用方持有 task_mutex_
    void UpdateMarksActiveGauge(); // best-effort：基于 added-cleared 原子计数
};

} // namespace kv_cache_manager
