#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/master/common/error_code.h"
#include "src/master/data_storage/data_storage_backend.h"
#include "src/master/data_storage/data_storage_uri.h"
#include "src/master/data_storage/event_report_backend.h"
#include "src/master/manager/active_delete_tracker.h"
#include "src/master/manager/delete_admission.h"
#include "src/master/manager/meta_searcher.h"
#include "src/master/manager/primary_epoch_guard.h"
#include "src/master/metrics/metrics_registry.h"

namespace kv_cache_manager {

#ifndef KVCM_GAUGE_METRICS_FOR_SCHEDULE_PLAN_EXECUTOR
#define KVCM_GAUGE_METRICS_FOR_SCHEDULE_PLAN_EXECUTOR(name)                                                            \
public:                                                                                                                \
    DECLARE_METRICS_NAME_(schedule_plan_executor, name);                                                               \
    DEFINE_GET_METRICS_GAUGE_(schedule_plan_executor, name)                                                            \
                                                                                                                       \
private:                                                                                                               \
    DECLARE_METRICS_GAUGE_(schedule_plan_executor, name);
#endif

class MetaIndexerManager;
struct FreeBusyTask;
class MetaIndexer;
class DataStorageManager;

using ReclaimDeleteLocations = std::vector<std::pair<int64_t, CacheLocationConstPtr>>;

struct CopyLocationFence {
    std::string source_id;
    std::string target_id;
    bool target_unbound = false;
    std::uint64_t copy_task_id = 0;
    bool replica_swap_unresolved = false;

    bool ProtectsSource(const std::string &id) const { return !id.empty() && id == source_id; }
    bool ProtectsTarget(const std::string &id) const { return !id.empty() && (target_unbound || id == target_id); }
    bool FencesDelete(const std::string &id, std::uint64_t cleanup_task_id) const {
        if (cleanup_task_id != 0 && cleanup_task_id == copy_task_id && !replica_swap_unresolved) {
            return false;
        }
        return ProtectsSource(id) || ProtectsTarget(id);
    }
};
using CopyLocationFenceSnapshot = std::unordered_map<KeyType, CopyLocationFence>;

struct CacheMetaDelRequest {
    std::string instance_id;
    std::vector<int64_t> block_keys;
    std::chrono::microseconds delay{std::chrono::seconds(0)};
};

struct PlanExecuteResult {
    ErrorCode status;
    std::string error_message;
    // True only when every failure in this result has already been logged.
    // Callers can retain result metrics without repeating the diagnostics.
    bool error_logged{false};
    // Sync operations use the safe defaults below.  Native async Copy overrides
    // them from the backend result.  ErrorCode never authorizes target reuse.
    bool terminal{true};
    bool safe_to_reuse_dst{true};
    // Actual successful deletion results, not the submitted/predicted batch size.
    std::uint64_t reclaimed_locations{0};
    std::uint64_t reclaimed_bytes{0};
    std::uint64_t reclaimed_unknown_size_locations{0};
    std::uint64_t physical_deleted_locations{0};
    std::uint64_t physical_deleted_bytes{0};
};

struct AsyncDeleteSubmitResult {
    bool accepted{false};
    std::future<PlanExecuteResult> future;
    // Lock-free readiness signal set after promise_->set_value(...) (or after
    // PromiseCompletion drops the promise). Allows non-blocking polling without
    // hitting libstdc++ (GCC <= 10) futex_wait_until + timer_slack stalls on
    // std::future::wait_for(0).
    std::shared_ptr<std::atomic<bool>> ready;
};

inline std::future_status PollAsyncDeleteStatus(const std::future<PlanExecuteResult> &future,
                                                const std::shared_ptr<std::atomic<bool>> &ready) {
    if (ready != nullptr) {
        return ready->load(std::memory_order_acquire) ? std::future_status::ready : std::future_status::timeout;
    }
    return future.wait_for(std::chrono::seconds::zero());
}

struct CacheLocationDelRequest {
    std::string instance_id;
    std::vector<int64_t> block_keys;
    std::vector<std::vector<std::string>> location_ids;
    std::chrono::microseconds delay{std::chrono::seconds(0)};
    // Optional exact snapshots parallel to location_ids. Only the Reclaimer
    // may use an empty entry for status-only checks outside cluster quotas.
    std::vector<std::vector<std::string>> expected_location_values;
    std::vector<std::vector<CacheLocationConstPtr>> expected_locations;
    // A demoted KVMeta leader must not run a delayed physical delete.
    std::shared_ptr<std::atomic<bool>> cancel_before_physical;
    // Event-report metadata describes externally owned cache. Its reconciliation
    // cleanup must remove only KVCM metadata and never call the URI backend.
    bool metadata_only{false};
    // GC prefilters candidates against the configured primary outside the
    // shard lock. Cached CAS then validates hot, filling only missing
    // Recover keys; it never overwrites an existing hot key.
    bool authoritative_read{false};
    // URIs that the submitter has already confirmed absent. Each Backend's
    // ShouldSkipConfirmedMissingBackendDelete policy determines whether to
    // omit Delete for these URIs; remaining specs are deleted normally.
    std::set<std::string> confirmed_missing_uris;
    std::shared_ptr<FreeBusyTask> free_busy;
    DeleteDemand demand;
    std::shared_ptr<DeleteReservation> reservation;
    // Nonzero owners authorize one explicit location at the corresponding block index.
    std::vector<std::uint64_t> migration_cleanup_task_ids;
    std::optional<std::uint64_t> deferred_prune_generation;
    // GC keeps replays in a separate request with the full reader grace period.
    bool replay_deleting{false};
    // Managed location deletes and online RemoveCache carry their admission generation.
    std::optional<uint64_t> generation;
};

struct EventReportMetadataDeleteTarget {
    std::string location_id;
    std::string expected_location_value;
    std::string backend_unique_name;
    DataStorageType storage_type{DataStorageType::DATA_STORAGE_TYPE_UNKNOWN};
    std::weak_ptr<EventReportBackend> expected_backend;
    EventReportBackend::MaintenanceCleanupToken cleanup_token;
};

// Metadata-only reconciliation for externally owned EventReport cache. The
// Executor revalidates the backend incarnation and cleanup token immediately
// before an expected-value, no-touch RMW. It never changes Location status or
// calls the data-storage physical DELETE path.
struct EventReportMetadataDelRequest {
    std::string instance_id;
    std::vector<int64_t> block_keys;
    std::vector<std::vector<EventReportMetadataDeleteTarget>> targets;
    DeleteDemand demand;
    std::shared_ptr<DeleteReservation> reservation;
};

// 单个 block 的跨存储复制请求。URI 由上层（MigrationManager）解析与预分配后传入；
// SchedulePlanExecutor 只负责异步调用 backend.Copy 搬字节并回报结果，不创建 location/不做 CAS
// （目标 location 的创建与 CLS_WRITING->SERVING 的状态流转由 MigrationManager 负责）。
struct CacheLocationCopyRequest {
    std::string instance_id;
    int64_t block_key;
    std::string exec_storage_name;        // 执行 Copy 的 backend（一期 = 源 storage 的 unique name）
    std::vector<DataStorageUri> src_uris; // 源端各 spec 的 uri
    std::vector<DataStorageUri> dst_uris; // 目标端各 spec 预分配的 uri（与 src_uris 一一对应）
    std::chrono::microseconds delay{std::chrono::seconds(0)};
    uint64_t total_bytes{0}; // prepared migration size; zero uses the single-task path
    // Called once after this member's future becomes ready, including on failure or promise drop.
    // May run before Submit returns. The callback must not wait for submission to finish.
    std::function<void()> on_ready{};
};

struct AsyncCopyExecuteSubmitResult {
    AsyncCopySubmitResult submit_result;
    std::future<PlanExecuteResult> future;
};

// 任务类别同时定义 ready task 的调度优先级。Migration continuation 已经持有活跃
// reservation/WRITING 目标，必须先于新的 Prepare 收敛；所有 migration 类别共同受
// 进程级 worker budget 约束。
enum class ScheduleTaskClass : std::uint8_t {
    kReclaim = 0,
    kSystem = 1,
    kMigrationContinuation = 2,
    kMigrationPrepare = 3,
    kCount = 4,
};

struct ScheduledTask {
    std::function<void()> task;
    std::function<void()> cancel_task;
    std::chrono::steady_clock::time_point execute_time;
    uint64_t sequence_id;
    uint64_t primary_epoch = 1;
    std::optional<uint64_t> generation;

    bool operator<(const ScheduledTask &other) const {
        if (execute_time != other.execute_time) {
            return execute_time < other.execute_time;
        }
        // ensure strict weak ordering when execute_time is same
        return sequence_id < other.sequence_id;
    }
};

class SchedulePlanExecutor {
public:
    explicit SchedulePlanExecutor(unsigned int thread_count,
                                  const std::shared_ptr<MetaIndexerManager> &meta_manager,
                                  const std::shared_ptr<DataStorageManager> &storage_manager,
                                  const std::shared_ptr<MetricsRegistry> &metrics_registry,
                                  unsigned int migration_worker_budget = std::numeric_limits<unsigned int>::max(),
                                  DeleteLimits delete_limits = {});
    ~SchedulePlanExecutor();
    void Stop();
    bool DrainDeferredPrunes(std::chrono::milliseconds timeout = std::chrono::milliseconds(-1));
    // Pause delete admission, evict queued tasks from stale delete generations,
    // and wait boundedly for running generation-scoped worker tasks to finish.
    bool CancelPendingDeletesAndDrain(std::chrono::milliseconds drain_timeout = std::chrono::milliseconds(-1));
    DeleteAdmission &Deletes() const { return *delete_admission_; }
    using CopyFenceSnapshotReader = std::function<CopyLocationFenceSnapshot(const std::string &, const KeyVector &)>;
    // Configure before submitting work.
    void SetCopyFenceSnapshotReader(CopyFenceSnapshotReader reader) { copy_fence_snapshot_reader_ = std::move(reader); }
    bool IsLocationDeleteActive(const std::string &instance, int64_t key, const std::string &id) {
        return active_deletes_.Active(instance, key, id);
    }
    bool HasActiveDeletes(const std::string &instance) { return active_deletes_.HasActiveDeletes(instance); }
    using DeleteBackendCache = std::unordered_map<std::string, std::shared_ptr<DataStorageBackend>>;
    bool CanReplayDelete(const CacheLocation &location,
                         DeleteBackendCache &backends,
                         const DeleteReservation *reservation = nullptr) const;
    ErrorCode SubmitTrimPage(RequestContext *context,
                             const CacheMetaDelRequest &page,
                             const std::shared_ptr<MetaIndexer> &indexer,
                             uint64_t generation,
                             const std::function<bool(std::future<PlanExecuteResult>)> &on_submit,
                             ReclaimScale scale = {},
                             bool adaptive = true);
    void SetPrimaryEpochProvider(PrimaryEpochGuard::Provider provider) {
        primary_epoch_guard_->SetProvider(std::move(provider));
    }

    std::future<PlanExecuteResult> Submit(const CacheMetaDelRequest &task, ErrorCode *admission_ec = nullptr);
    // Complete admission exactly once, possibly inline on rejection. The future
    // tracks physical cleanup separately and is invalid if admission never ran.
    using RemoveCacheCallback = std::function<void(ErrorCode, std::future<PlanExecuteResult>)>;
    void SubmitRemoveCache(CacheMetaDelRequest task, RemoveCacheCallback done);
    // RemoveInstance supplies the indexer after extracting it from MetaIndexerManager.
    std::future<PlanExecuteResult> Submit(const CacheMetaDelRequest &task, std::shared_ptr<MetaIndexer> indexer);
    std::future<PlanExecuteResult> Submit(const CacheLocationDelRequest &task);
    // Hide failed writes before returning to the caller. Sync and all physical
    // cleanup share one worker task and the originating primary epoch.
    bool SubmitWriteRollback(uint64_t primary_epoch,
                             const std::shared_ptr<MetaIndexer> &indexer,
                             const CacheLocationDelRequest &request,
                             std::function<void()> cleanup);
    std::future<PlanExecuteResult> Submit(const CacheLocationCopyRequest &task);
    static constexpr size_t kMaxCopyBatchUris = 64;
    static constexpr uint64_t kDefaultCopyBatchMaxBytes = 4ULL * 1024 * 1024 * 1024;
    // Coalesce already prepared locations before acquiring executor workers.
    // Each future still belongs to exactly one original location.
    std::vector<std::future<PlanExecuteResult>> SubmitCopyBatch(const std::vector<CacheLocationCopyRequest> &tasks,
                                                                size_t max_uris = kMaxCopyBatchUris,
                                                                uint64_t max_bytes = kDefaultCopyBatchMaxBytes);
    AsyncCopyExecuteSubmitResult SubmitAsyncCopy(const CacheLocationCopyRequest &task,
                                                 const std::string &operation_id,
                                                 const AsyncCopyOptions &options);
    ErrorCode RequestCancelAsyncCopy(const std::string &storage_name, const std::string &operation_id);
    AsyncDeleteSubmitResult SubmitAsync(const CacheMetaDelRequest &task);
    AsyncDeleteSubmitResult SubmitAsync(const CacheLocationDelRequest &task,
                                        ScheduleTaskClass admission_class = ScheduleTaskClass::kReclaim);
    AsyncDeleteSubmitResult SubmitAsync(const EventReportMetadataDelRequest &task);

    bool SubmitNonBlocking(const CacheMetaDelRequest &req, ScheduleTaskClass task_class = ScheduleTaskClass::kSystem);
    bool SubmitNonBlocking(const CacheLocationDelRequest &req,
                           ScheduleTaskClass task_class = ScheduleTaskClass::kSystem);

    bool SubmitTask(std::function<void()> task, std::chrono::microseconds delay = std::chrono::microseconds(0));
    bool SubmitTask(ScheduleTaskClass task_class,
                    std::function<void()> task,
                    std::chrono::microseconds delay = std::chrono::microseconds(0),
                    std::function<void()> cancel_task = {});
    bool SubmitGenerationScopedTask(ScheduleTaskClass task_class,
                                    uint64_t generation,
                                    std::function<void()> task,
                                    std::chrono::microseconds delay = std::chrono::microseconds(0),
                                    std::function<void()> cancel_task = {});

    std::size_t GetWorkerCount() const noexcept { return workers_.size(); }
    bool TaskEpochIsCurrent() const noexcept;
    // Keep queued work in place and report whether previously dequeued work has finished.
    bool SetWorkersPaused(bool paused);

private:
    struct PromiseCompletion;
    class EpochScope;
    uint64_t CaptureTaskEpoch() const noexcept;
    static thread_local const SchedulePlanExecutor *current_executor_;
    static thread_local uint64_t current_primary_epoch_;
    std::shared_ptr<PrimaryEpochGuard> primary_epoch_guard_ = std::make_shared<PrimaryEpochGuard>();
    struct LocationDelAdmissionResult {
        PlanExecuteResult result{ErrorCode::EC_OK, ""};
        CacheLocationDelRequest actual_task;
        std::shared_ptr<MetaIndexer> indexer;
        bool needs_physical_delete{false};
        std::unique_ptr<ActiveDeleteTracker::Lease> lease;
        bool skipped{false};
    };

    bool AcquireDeferredPruneLease(const CacheLocationDelRequest &task,
                                   std::shared_lock<std::shared_timed_mutex> &lease);

    ActiveDeleteTracker active_deletes_;
    const std::shared_ptr<DeleteAdmission> delete_admission_;
    std::shared_timed_mutex deferred_prune_lifecycle_mutex_;
    std::shared_ptr<MetaIndexerManager> meta_manager_;
    std::shared_ptr<DataStorageManager> data_storage_manager_;
    CopyFenceSnapshotReader copy_fence_snapshot_reader_;
    std::shared_ptr<MetricsRegistry> metrics_registry_;
    // Scheduler contexts do not carry the RPC collector. Pre-bind the small
    // set of counters and publish key totals once per admission, outside RMW.
    struct RemoveCacheMetrics {
        explicit RemoveCacheMetrics(MetricsRegistry &registry);
        Counter *RecordKeys(const DeleteAdmissionFailures &failures, size_t key_count);
        Counter &RequestFailure(ErrorCode ec);

        struct ValidationCounters {
            Counter keys;
            Counter requests;
        };
        ValidationCounters key_conflict, target_mismatch, pre_sync, primary_read;
        Counter busy, owner_changed, missing_instance, conflict, partial, final_sync, other;
    } remove_cache_metrics_;
    std::vector<std::thread> workers_;
    std::atomic<std::size_t> pending_remove_cache_{0};
    std::atomic<bool> stop_;

    static constexpr std::size_t kTaskClassCount = static_cast<std::size_t>(ScheduleTaskClass::kCount);
    std::array<std::multiset<ScheduledTask>, kTaskClassCount> task_queues_;
    std::size_t migration_worker_budget_{0};
    std::size_t running_migration_tasks_{0};
    std::size_t running_generation_tasks_{0};
    std::atomic<std::size_t> running_tasks_{0};
    bool workers_paused_ = false;
    std::mutex queue_mutex_;
    std::condition_variable condition_;
    std::condition_variable drain_cv_;
    std::atomic<uint64_t> sequence_counter_{0};

    void WorkerRoutine();

    bool SubmitRaw(std::function<void()> task,
                   std::chrono::microseconds delay,
                   std::function<void()> cancel_task = {},
                   ScheduleTaskClass task_class = ScheduleTaskClass::kSystem,
                   std::optional<uint64_t> generation = std::nullopt);
    static bool IsMigrationTaskClass(ScheduleTaskClass task_class);
    static std::size_t TaskClassIndex(ScheduleTaskClass task_class);
    std::size_t WaitingTaskCountLocked() const;
    std::pair<std::size_t, KeyType>
    FilterCopyFencedDeletes(const std::string &instance_id,
                            KeyVector &keys,
                            std::vector<std::vector<MetaSearcher::LocationCASTask>> &tasks,
                            const std::vector<std::uint64_t> &cleanup_task_ids = {},
                            std::vector<const CacheLocationMap *> *snapshots = nullptr);
    static bool FillActualTask(const std::vector<int64_t> &batch_cas_block_keys,
                               const std::vector<std::vector<MetaSearcher::LocationCASTask>> &batch_cas_tasks,
                               const std::vector<std::vector<ErrorCode>> &batch_results,
                               CacheLocationDelRequest &actual_task,
                               std::string &error_message,
                               const std::vector<const CacheLocationMap *> &batch_snapshots = {},
                               bool carry_expected_locations = false);
    // Decide before marking a location deleting. Memoize one verdict per storage and batch.
    bool ShouldDeferDelete(const CacheLocation &location,
                           std::unordered_map<std::string, bool> &deferred_by_storage,
                           bool trim,
                           const DeleteReservation *reservation = nullptr) const;
    // Trim already read these Locations to size the batch. Use the same values
    // for exact CAS after waiting for capacity on the caller thread.
    struct TrimBatch {
        std::shared_ptr<MetaIndexer> indexer;
        CacheLocationMapVector locations;
    };
    LocationDelAdmissionResult PrepareDeleteTask(const CacheMetaDelRequest &task, uint64_t generation);
    LocationDelAdmissionResult PrepareDeleteTask(const CacheLocationDelRequest &task,
                                                 const TrimBatch *trim_batch = nullptr);
    LocationDelAdmissionResult
    PrepareDeleteTaskImpl(const std::string &instance_id,
                          const std::vector<int64_t> &block_keys,
                          const std::vector<std::vector<std::string>> *target_location_ids,
                          const std::vector<std::vector<std::string>> *expected_location_values,
                          std::chrono::microseconds delay,
                          std::optional<uint64_t> generation,
                          const MetaIndexer *deferred_rollback_indexer,
                          bool replay_deleting = false,
                          bool authoritative_read = false,
                          bool metadata_only = false,
                          const FreeBusyTask *free_busy = nullptr,
                          const DeleteReservation *reservation = nullptr,
                          const TrimBatch *trim_batch = nullptr,
                          const std::vector<std::vector<CacheLocationConstPtr>> *expected_locations = nullptr,
                          const std::vector<std::uint64_t> &migration_cleanup_task_ids = {});
    void RunDeleteAdmission(const std::shared_ptr<PromiseCompletion> &completion,
                            std::chrono::microseconds delay,
                            const std::function<LocationDelAdmissionResult()> &prepare,
                            ScheduleTaskClass task_class);
    AsyncDeleteSubmitResult SubmitDeleteTaskAsync(std::chrono::microseconds delay,
                                                  std::function<LocationDelAdmissionResult()> prepare,
                                                  std::shared_ptr<DeleteReservation> reservation = {},
                                                  ScheduleTaskClass admission_class = ScheduleTaskClass::kReclaim,
                                                  std::optional<uint64_t> generation = std::nullopt);
    std::future<PlanExecuteResult> SubmitMetaDelete(const CacheMetaDelRequest &task,
                                                    ScheduleTaskClass task_class,
                                                    std::shared_ptr<MetaIndexer> indexer,
                                                    std::optional<uint64_t> generation,
                                                    bool reject_fenced,
                                                    ErrorCode *admission_ec = nullptr);
    std::future<PlanExecuteResult> SubmitLocationDelete(const CacheLocationDelRequest &task,
                                                        ScheduleTaskClass task_class,
                                                        const TrimBatch *trim_batch = nullptr);
    PlanExecuteResult DoLocationDelTask(const CacheLocationDelRequest &task,
                                        const std::shared_ptr<MetaIndexer> &indexer,
                                        ReclaimDeleteLocations *adaptive_locations = nullptr);
    void RunReclaimDeleteTask(const CacheLocationDelRequest &task,
                              const std::shared_ptr<MetaIndexer> &indexer,
                              std::function<void(PlanExecuteResult)> complete);
    PlanExecuteResult DoEventReportMetadataDelTask(const EventReportMetadataDelRequest &task);
    PlanExecuteResult DoCopyTask(const CacheLocationCopyRequest &task);

    KVCM_GAUGE_METRICS_FOR_SCHEDULE_PLAN_EXECUTOR(waiting_task_count)
    KVCM_GAUGE_METRICS_FOR_SCHEDULE_PLAN_EXECUTOR(executing_task_count)
    KVCM_GAUGE_METRICS_FOR_SCHEDULE_PLAN_EXECUTOR(waiting_migration_task_count)
    KVCM_GAUGE_METRICS_FOR_SCHEDULE_PLAN_EXECUTOR(executing_migration_task_count)
};

#undef KVCM_GAUGE_METRICS_FOR_SCHEDULE_PLAN_EXECUTOR

} // namespace kv_cache_manager
