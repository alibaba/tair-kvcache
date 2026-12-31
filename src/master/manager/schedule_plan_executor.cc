#include "src/master/manager/schedule_plan_executor.h"

#include <algorithm>
#include <cassert>
#include <exception>
#include <map>
#include <memory>
#include <set>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

#include "src/master/common/logger.h"
#include "src/master/common/request_context.h"
#include "src/master/common/string_util.h"
#include "src/master/config/kv_meta_instance.h"
#include "src/master/data_storage/data_storage_manager.h"
#include "src/master/data_storage/data_storage_uri.h"
#include "src/master/data_storage/kv_meta_uri.h"
#include "src/master/manager/free_busy.h"
#include "src/master/manager/meta_searcher.h"
#include "src/master/meta/cache_location.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/meta_indexer_manager.h"
#include "src/master/metrics/metrics_registry.h"

namespace kv_cache_manager {

thread_local const SchedulePlanExecutor *SchedulePlanExecutor::current_executor_ = nullptr;
thread_local uint64_t SchedulePlanExecutor::current_primary_epoch_ = 0;

class SchedulePlanExecutor::EpochScope {
public:
    explicit EpochScope(const SchedulePlanExecutor &executor) : EpochScope(executor, executor.CaptureTaskEpoch()) {}
    EpochScope(const SchedulePlanExecutor &executor, uint64_t epoch)
        : previous_(current_executor_), previous_epoch_(current_primary_epoch_) {
        current_executor_ = &executor;
        current_primary_epoch_ = epoch;
    }
    ~EpochScope() {
        current_executor_ = previous_;
        current_primary_epoch_ = previous_epoch_;
    }

private:
    const SchedulePlanExecutor *previous_;
    uint64_t previous_epoch_;
};

uint64_t SchedulePlanExecutor::CaptureTaskEpoch() const noexcept {
    return current_executor_ == this ? current_primary_epoch_ : primary_epoch_guard_->Capture();
}

bool SchedulePlanExecutor::TaskEpochIsCurrent() const noexcept {
    return primary_epoch_guard_->IsCurrent(CaptureTaskEpoch());
}

#define DEFINE_METRICS_NAME_FOR_SCHEDULE_PLAN_EXECUTOR(name)                                                           \
    DEFINE_METRICS_NAME_(SchedulePlanExecutor, schedule_plan_executor, name)

#define REGISTER_METRICS_FOR_SCHEDULE_PLAN_EXECUTOR(name)                                                              \
    REGISTER_METRICS_GAUGE_(metrics_registry_, schedule_plan_executor, name)

namespace {
PlanExecuteResult MakeErrorResult(ErrorCode error_code, std::string error_message) {
    return PlanExecuteResult{
        .status = error_code,
        .error_message = std::move(error_message),
    };
}

bool MatchesDeleteExpectation(const DeleteReservation *reservation,
                              const CacheLocation &location,
                              const std::string &expected) {
    if (expected.empty()) {
        return reservation && reservation->source == DeleteSource::Reclaimer &&
               !reservation->UsesAdaptiveBackend(location);
    }
    return location.ToJsonString() == expected;
}

bool MatchesDeleteExpectation(const DeleteReservation *reservation,
                              const CacheLocation &location,
                              const CacheLocationConstPtr &expected,
                              bool ignore_status) {
    if (!expected) {
        return reservation && reservation->source == DeleteSource::Reclaimer &&
               !reservation->UsesAdaptiveBackend(location);
    }
    return location.Equals(*expected, ignore_status);
}

const char *EventReportCleanupReasonName(EventReportBackend::MaintenanceCleanupReason reason) {
    switch (reason) {
    case EventReportBackend::MaintenanceCleanupReason::kStaleSnapshot:
        return "stale_snapshot";
    case EventReportBackend::MaintenanceCleanupReason::kDownHost:
        return "down_host";
    case EventReportBackend::MaintenanceCleanupReason::kRecoveryAbsentHost:
        return "recovery_absent_host";
    }
    return "unknown";
}
} // namespace

struct SchedulePlanExecutor::PromiseCompletion {
    explicit PromiseCompletion(std::shared_ptr<std::promise<PlanExecuteResult>> promise,
                               std::shared_ptr<std::atomic<bool>> ready = nullptr,
                               std::shared_ptr<DeleteReservation> reservation = {},
                               std::function<void()> on_ready = {})
        : promise_(std::move(promise))
        , ready_(std::move(ready))
        , reservation_(std::move(reservation))
        , on_ready_(std::move(on_ready)) {}

    PromiseCompletion(std::shared_ptr<std::promise<PlanExecuteResult>> promise, std::function<void()> on_ready)
        : PromiseCompletion(std::move(promise), nullptr, {}, std::move(on_ready)) {}

    PromiseCompletion(const PromiseCompletion &) = delete;
    PromiseCompletion &operator=(const PromiseCompletion &) = delete;
    PromiseCompletion(PromiseCompletion &&) = delete;
    PromiseCompletion &operator=(PromiseCompletion &&) = delete;

    ~PromiseCompletion() {
        if (!completed_.load(std::memory_order_acquire)) {
            SignalReady();
        }
    }

    void Complete(PlanExecuteResult result) noexcept {
        if (completed_.exchange(true, std::memory_order_acq_rel)) {
            KVCM_LOG_ERROR("schedule plan executor promise completed more than once");
            return;
        }
        lease.reset();
        if (skipped && result.status == EC_OK) {
            result.status = EC_PARTIAL_OK;
            result.error_message = "Location delete skipped active targets";
            result.error_logged = true;
        }
        if (reservation_) {
            reservation_->Finish();
        }
        try {
            promise_->set_value(std::move(result));
        } catch (const std::exception &e) {
            KVCM_LOG_ERROR("complete schedule plan executor promise failed: %s", e.what());
        } catch (...) {
            KVCM_LOG_ERROR("complete schedule plan executor promise failed with unknown exception");
        }
        SignalReady();
    }

    void Complete(ErrorCode error_code, const std::string &error_message) noexcept {
        Complete(MakeErrorResult(error_code, error_message));
    }

    std::unique_ptr<ActiveDeleteTracker::Lease> lease;
    bool skipped = false;

private:
    void SignalReady() noexcept {
        // Copy hands over the sole promise owner. If no result was set, destroy
        // the promise before notifying so get() observes broken_promise.
        promise_.reset();
        if (ready_) {
            ready_->store(true, std::memory_order_release);
        }
        if (auto callback = std::move(on_ready_)) {
            try {
                callback();
            } catch (const std::exception &e) {
                KVCM_LOG_ERROR("schedule plan executor readiness callback failed: %s", e.what());
            } catch (...) {
                KVCM_LOG_ERROR("schedule plan executor readiness callback failed with unknown exception");
            }
        }
    }

    std::shared_ptr<std::promise<PlanExecuteResult>> promise_;
    std::shared_ptr<std::atomic<bool>> ready_;
    std::shared_ptr<DeleteReservation> reservation_;
    std::function<void()> on_ready_;
    std::atomic<bool> completed_{false};
};

DEFINE_METRICS_NAME_FOR_SCHEDULE_PLAN_EXECUTOR(waiting_task_count);
DEFINE_METRICS_NAME_FOR_SCHEDULE_PLAN_EXECUTOR(executing_task_count);
DEFINE_METRICS_NAME_FOR_SCHEDULE_PLAN_EXECUTOR(waiting_migration_task_count);
DEFINE_METRICS_NAME_FOR_SCHEDULE_PLAN_EXECUTOR(executing_migration_task_count);

SchedulePlanExecutor::RemoveCacheMetrics::RemoveCacheMetrics(MetricsRegistry &registry) {
    const auto requests = [&](const char *reason) {
        return registry.GetCounter("delete_admission.failed_requests", {{"reason", reason}});
    };
    const auto validation = [&](const char *reason) {
        return ValidationCounters{registry.GetCounter("delete_admission.failed_keys", {{"reason", reason}}),
                                  requests(reason)};
    };
    key_conflict = validation("key_conflict");
    target_mismatch = validation("target_mismatch");
    pre_sync = validation("pre_sync");
    primary_read = validation("primary_read");
    busy = requests("busy");
    owner_changed = requests("owner_changed");
    missing_instance = requests("missing_instance");
    conflict = requests("conflict");
    partial = requests("partial");
    final_sync = requests("final_sync");
    other = requests("other");
}

Counter *SchedulePlanExecutor::RemoveCacheMetrics::RecordKeys(const DeleteAdmissionFailures &failures,
                                                              size_t key_count) {
    // Attribute a whole request to a validation failure only when every
    // selected key failed for that reason. Partial batches keep their status.
    Counter *whole_batch = nullptr;
    const auto record = [&](ValidationCounters &counters, size_t count) {
        if (count) {
            counters.keys += count;
            if (count == key_count) {
                whole_batch = &counters.requests;
            }
        }
    };
    record(key_conflict, failures.key_conflict);
    record(target_mismatch, failures.target_mismatch);
    record(pre_sync, failures.pre_sync);
    record(primary_read, failures.primary_read);
    return whole_batch;
}

Counter &SchedulePlanExecutor::RemoveCacheMetrics::RequestFailure(ErrorCode ec) {
    switch (ec) {
    case EC_OUT_OF_LIMIT:
        return busy;
    case EC_SERVICE_NOT_LEADER:
        return owner_changed;
    case EC_NOENT:
    case EC_INSTANCE_NOT_EXIST:
        return missing_instance;
    case EC_EXIST:
        return conflict;
    case EC_PARTIAL_OK:
        return partial;
    default:
        return other;
    }
}

SchedulePlanExecutor::SchedulePlanExecutor(unsigned int thread_count,
                                           const std::shared_ptr<MetaIndexerManager> &meta_manager,
                                           const std::shared_ptr<DataStorageManager> &storage_manager,
                                           const std::shared_ptr<MetricsRegistry> &metrics_registry,
                                           unsigned int migration_worker_budget,
                                           DeleteLimits delete_limits)
    : delete_admission_(std::make_shared<DeleteAdmission>(std::move(delete_limits), storage_manager, metrics_registry))
    , meta_manager_(meta_manager)
    , data_storage_manager_(storage_manager)
    , metrics_registry_(metrics_registry)
    , remove_cache_metrics_(*metrics_registry)
    , stop_(false) {
    REGISTER_METRICS_FOR_SCHEDULE_PLAN_EXECUTOR(waiting_task_count);
    REGISTER_METRICS_FOR_SCHEDULE_PLAN_EXECUTOR(executing_task_count);
    REGISTER_METRICS_FOR_SCHEDULE_PLAN_EXECUTOR(waiting_migration_task_count);
    REGISTER_METRICS_FOR_SCHEDULE_PLAN_EXECUTOR(executing_migration_task_count);

    if (thread_count == 0)
        thread_count = 1;
    const std::size_t requested_migration_budget =
        migration_worker_budget == std::numeric_limits<unsigned int>::max() ? thread_count : migration_worker_budget;
    // CacheManager/ServerConfig enforce the production invariant budget < worker count. Keep the
    // standalone executor total here so an invalid direct caller cannot permanently strand migration tasks.
    migration_worker_budget_ =
        std::max<std::size_t>(1, std::min<std::size_t>(requested_migration_budget, thread_count));

    for (unsigned int i = 0; i < thread_count; ++i) {
        workers_.emplace_back([this]() { WorkerRoutine(); });
    }
    KVCM_LOG_INFO("SchedulePlanExecutor initialized with %u worker threads, migration worker budget %zu",
                  thread_count,
                  migration_worker_budget_);
}
void SchedulePlanExecutor::Stop() {
    delete_admission_->SetPaused(true);
    KVCM_LOG_DEBUG("Stopping SchedulePlanExecutor...");
    std::vector<std::function<void()>> cancel_tasks;
    {
        // The stop predicate and both condition-variable waits are synchronized by
        // queue_mutex_. This prevents a worker from observing stop_ == false and
        // going to sleep after the shutdown notification has already been sent.
        std::lock_guard<std::mutex> lock(queue_mutex_);
        stop_ = true;
        const auto waiting_task_count = WaitingTaskCountLocked();
        std::size_t waiting_migration_task_count = 0;
        cancel_tasks.reserve(waiting_task_count);
        for (std::size_t class_idx = 0; class_idx < task_queues_.size(); ++class_idx) {
            auto &queue = task_queues_[class_idx];
            if (IsMigrationTaskClass(static_cast<ScheduleTaskClass>(class_idx))) {
                waiting_migration_task_count += queue.size();
            }
            for (const auto &scheduled_task : queue) {
                if (scheduled_task.cancel_task) {
                    cancel_tasks.emplace_back(scheduled_task.cancel_task);
                }
            }
            queue.clear();
        }
        if (waiting_task_count > 0) {
            METRICS_(schedule_plan_executor, waiting_task_count) -= waiting_task_count;
        }
        if (waiting_migration_task_count > 0) {
            METRICS_(schedule_plan_executor, waiting_migration_task_count) -= waiting_migration_task_count;
        }
    }
    condition_.notify_all();

    for (auto &cancel_task : cancel_tasks) {
        try {
            cancel_task();
        } catch (const std::exception &e) {
            KVCM_LOG_ERROR("cancel schedule plan executor task failed: %s", e.what());
        } catch (...) {
            KVCM_LOG_ERROR("cancel schedule plan executor task failed with unknown exception");
        }
    }

    for (auto &worker : workers_) {
        if (worker.joinable()) {
            worker.join();
        }
    }
    KVCM_LOG_DEBUG("SchedulePlanExecutor stopped");
}

SchedulePlanExecutor::~SchedulePlanExecutor() { Stop(); }

bool SchedulePlanExecutor::DrainDeferredPrunes(std::chrono::milliseconds timeout) {
    delete_admission_->SetPaused(true);
    if (timeout.count() < 0) {
        std::unique_lock lock(deferred_prune_lifecycle_mutex_);
        return true;
    }
    std::unique_lock lock(deferred_prune_lifecycle_mutex_, std::defer_lock);
    return lock.try_lock_for(timeout);
}

bool SchedulePlanExecutor::CancelPendingDeletesAndDrain(std::chrono::milliseconds drain_timeout) {
    delete_admission_->SetPaused(true);
    std::vector<std::function<void()>> cancel_tasks;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        std::size_t removed_total = 0;
        std::size_t removed_migration = 0;
        for (std::size_t class_idx = 0; class_idx < task_queues_.size(); ++class_idx) {
            auto &queue = task_queues_[class_idx];
            const bool is_migration = IsMigrationTaskClass(static_cast<ScheduleTaskClass>(class_idx));
            for (auto it = queue.begin(); it != queue.end();) {
                if (it->generation && !delete_admission_->Accepting(*it->generation)) {
                    if (it->cancel_task) {
                        cancel_tasks.emplace_back(it->cancel_task);
                    }
                    it = queue.erase(it);
                    ++removed_total;
                    if (is_migration) {
                        ++removed_migration;
                    }
                } else {
                    ++it;
                }
            }
        }
        if (removed_total > 0) {
            METRICS_(schedule_plan_executor, waiting_task_count) -= removed_total;
        }
        if (removed_migration > 0) {
            METRICS_(schedule_plan_executor, waiting_migration_task_count) -= removed_migration;
        }
    }

    for (auto &cancel_task : cancel_tasks) {
        try {
            cancel_task();
        } catch (const std::exception &e) {
            KVCM_LOG_ERROR("cancel schedule plan executor delete task failed: %s", e.what());
        } catch (...) {
            KVCM_LOG_ERROR("cancel schedule plan executor delete task failed with unknown exception");
        }
    }

    std::unique_lock<std::mutex> lock(queue_mutex_);
    if (drain_timeout.count() < 0) {
        drain_cv_.wait(lock, [this] { return running_generation_tasks_ == 0; });
        return true;
    }
    return drain_cv_.wait_for(lock, drain_timeout, [this] { return running_generation_tasks_ == 0; });
}

bool SchedulePlanExecutor::AcquireDeferredPruneLease(const CacheLocationDelRequest &task,
                                                     std::shared_lock<std::shared_timed_mutex> &lease) {
    if (!task.deferred_prune_generation) {
        return true;
    }
    const auto generation = *task.deferred_prune_generation;
    if (!delete_admission_->Accepting(generation)) {
        return false;
    }
    lease = std::shared_lock(deferred_prune_lifecycle_mutex_);
    return delete_admission_->Accepting(generation);
}

bool SchedulePlanExecutor::IsMigrationTaskClass(ScheduleTaskClass task_class) {
    return task_class == ScheduleTaskClass::kMigrationPrepare ||
           task_class == ScheduleTaskClass::kMigrationContinuation;
}

std::size_t SchedulePlanExecutor::TaskClassIndex(ScheduleTaskClass task_class) {
    return static_cast<std::size_t>(task_class);
}

std::size_t SchedulePlanExecutor::WaitingTaskCountLocked() const {
    std::size_t total = 0;
    for (const auto &queue : task_queues_) {
        total += queue.size();
    }
    return total;
}

bool SchedulePlanExecutor::SetWorkersPaused(bool paused) {
    std::lock_guard lock(queue_mutex_);
    workers_paused_ = paused;
    if (!paused) {
        condition_.notify_all();
    }
    return running_tasks_.load() == 0;
}

void SchedulePlanExecutor::WorkerRoutine() {
    while (true) {
        std::function<void()> task;
        std::function<void()> cancel_task;
        uint64_t primary_epoch = 0;
        std::optional<uint64_t> task_generation;
        bool is_migration_task = false;

        {
            auto wait_until_time = std::chrono::steady_clock::time_point::max();
            std::unique_lock<std::mutex> lock(queue_mutex_);
            condition_.wait(lock, [this] { return stop_ || !workers_paused_; });
            if (stop_) {
                return;
            }

            const auto now = std::chrono::steady_clock::now();
            // task_queues_ 的下标同时是优先级。每类只检查队首，避免 migration budget 满时
            // 在线性队列中扫描 ready reclaim task，把 queue_mutex_ 变成热点。
            for (std::size_t class_idx = 0; class_idx < task_queues_.size(); ++class_idx) {
                auto &queue = task_queues_[class_idx];
                if (queue.empty()) {
                    continue;
                }
                const auto task_class = static_cast<ScheduleTaskClass>(class_idx);
                const bool migration_class = IsMigrationTaskClass(task_class);
                if (migration_class && running_migration_tasks_ >= migration_worker_budget_) {
                    continue;
                }
                auto earliest_task = queue.begin();
                if (earliest_task->execute_time > now) {
                    wait_until_time = std::min(wait_until_time, earliest_task->execute_time);
                    continue;
                }
                task = earliest_task->task;
                cancel_task = earliest_task->cancel_task;
                primary_epoch = earliest_task->primary_epoch;
                task_generation = earliest_task->generation;
                is_migration_task = migration_class;
                queue.erase(earliest_task);
                if (is_migration_task) {
                    ++running_migration_tasks_;
                }
                if (task_generation.has_value()) {
                    ++running_generation_tasks_;
                }
                break;
            }

            if (!task) {
                if (wait_until_time != std::chrono::steady_clock::time_point::max()) {
                    condition_.wait_until(lock, wait_until_time);
                } else {
                    // 队列为空，或只剩 budget 已满的 ready migration。migration 完成、
                    // 新 reclaim 入队和 Stop 都会通知这里重新选择。
                    condition_.wait(lock);
                }
                continue;
            }
            ++running_tasks_;
        }

        if (task) {
            METRICS_(schedule_plan_executor, waiting_task_count) -= 1;
            METRICS_(schedule_plan_executor, executing_task_count) += 1;
            if (is_migration_task) {
                METRICS_(schedule_plan_executor, waiting_migration_task_count) -= 1;
                METRICS_(schedule_plan_executor, executing_migration_task_count) += 1;
            }
            try {
                EpochScope scope(*this, primary_epoch);
                const bool generation_valid = !task_generation || delete_admission_->Accepting(*task_generation);
                if (TaskEpochIsCurrent() && generation_valid) {
                    task();
                } else if (cancel_task) {
                    cancel_task();
                }
            } catch (const std::exception &e) {
                KVCM_LOG_ERROR("schedule plan executor task threw exception: %s", e.what());
            } catch (...) {
                KVCM_LOG_ERROR("schedule plan executor task threw unknown exception");
            }
            --running_tasks_;
            METRICS_(schedule_plan_executor, executing_task_count) -= 1;
            if (is_migration_task) {
                METRICS_(schedule_plan_executor, executing_migration_task_count) -= 1;
            }
            if (is_migration_task || task_generation.has_value()) {
                bool notify_drain = false;
                {
                    std::lock_guard<std::mutex> lock(queue_mutex_);
                    if (is_migration_task) {
                        assert(running_migration_tasks_ > 0);
                        --running_migration_tasks_;
                    }
                    if (task_generation.has_value()) {
                        assert(running_generation_tasks_ > 0);
                        notify_drain = (--running_generation_tasks_ == 0);
                    }
                }
                if (is_migration_task) {
                    condition_.notify_one();
                }
                if (notify_drain) {
                    drain_cv_.notify_all();
                }
            }
        }
    }
}

PlanExecuteResult SchedulePlanExecutor::DoLocationDelTask(const CacheLocationDelRequest &task,
                                                          const std::shared_ptr<MetaIndexer> &indexer,
                                                          ReclaimDeleteLocations *adaptive_locations) {
    std::shared_lock<std::shared_timed_mutex> prune_lease;
    if (!AcquireDeferredPruneLease(task, prune_lease)) {
        return MakeErrorResult(EC_SERVICE_NOT_LEADER, "Deferred prune cancelled after leader change");
    }
    if (task.cancel_before_physical && task.cancel_before_physical->load(std::memory_order_acquire)) {
        return MakeErrorResult(EC_SERVICE_NOT_LEADER, "KVMeta delete cancelled after leader change");
    }
    const auto current = [&] {
        return TaskEpochIsCurrent() &&
               (!task.generation ||
                (Deletes().Accepting(*task.generation) && meta_manager_->GetMetaIndexer(task.instance_id) == indexer));
    };
    if (!current()) {
        return MakeErrorResult(EC_SERVICE_NOT_LEADER, "Delete owner changed before execution");
    }
    PlanExecuteResult result;
    result.status = ErrorCode::EC_OK;

    if (task.block_keys.size() != task.location_ids.size()) {
        return MakeErrorResult(ErrorCode::EC_BADARGS,
                               StringUtil::FormatString("block_keys size %zu != location_ids size %zu",
                                                        task.block_keys.size(),
                                                        task.location_ids.size()));
    }

    MetaSearcher meta_searcher(indexer);
    std::vector<CacheLocationMap> location_maps;
    BlockMask empty_mask;
    auto ctx = std::make_shared<RequestContext>("schedule_plan_executor_call");
    ErrorCode get_locations_ec = EC_OK;
    if (task.authoritative_read) {
        const auto get_result = indexer->GetLocationsFromPrimary(ctx.get(), task.block_keys, location_maps);
        if (get_result.error_codes.size() != task.block_keys.size() ||
            std::any_of(get_result.error_codes.begin(), get_result.error_codes.end(), [](ErrorCode ec) {
                return ec != EC_OK && ec != EC_NOENT;
            })) {
            get_locations_ec = EC_ERROR;
        }
    } else {
        get_locations_ec = meta_searcher.BatchGetLocation(ctx.get(), task.block_keys, empty_mask, location_maps);
    }
    if (get_locations_ec != ErrorCode::EC_OK) {
        return MakeErrorResult(ErrorCode::EC_ERROR,
                               StringUtil::FormatString("Failed to get block locations, ec: %d", get_locations_ec));
    }
    if (location_maps.size() != task.block_keys.size()) {
        return MakeErrorResult(ErrorCode::EC_ERROR,
                               StringUtil::FormatString("block location result size %zu != block_keys size %zu",
                                                        location_maps.size(),
                                                        task.block_keys.size()));
    }

    struct PendingCadCandidate {
        size_t block_index{0};
        CacheLocationConstPtr location;
        std::uint64_t size{0};
        bool skip_physical{false};
    };
    struct PendingStorageUri {
        size_t candidate_index{0};
        std::string raw_uri;
        DataStorageUri uri;
    };

    const bool is_reclaim_task = static_cast<bool>(task.reservation) || adaptive_locations != nullptr;
    std::vector<PendingCadCandidate> cad_candidates;
    std::map<std::string, std::vector<PendingStorageUri>> delete_entries_by_unique_name;
    std::string cached_storage_name;
    std::vector<PendingStorageUri> *cached_storage_vec = nullptr;
    std::map<std::string, std::shared_ptr<DataStorageBackend>, std::less<>> checked_backends;
    const auto get_checked_backend = [&](std::string_view host) -> const std::shared_ptr<DataStorageBackend> & {
        auto it = checked_backends.find(host);
        if (it == checked_backends.end()) {
            std::string key(host);
            auto backend = data_storage_manager_->GetDataStorageBackend(key);
            it = checked_backends.emplace(std::move(key), std::move(backend)).first;
        }
        return it->second;
    };
    size_t invalid_locations = 0;
    std::vector<std::pair<std::string, DataStorageUri>> parsed_reclaim_specs;
    for (size_t i = 0; i < task.block_keys.size(); i++) {
        auto &block_key = task.block_keys[i];
        auto &location_map = location_maps[i];
        auto &need_delete_location_ids = task.location_ids[i];

        std::string scratch;

        for (size_t location_idx = 0; location_idx < need_delete_location_ids.size(); ++location_idx) {
            const auto &location_id = need_delete_location_ids[location_idx];
            auto iter = location_map.find(location_id);
            if (iter == location_map.end() || !iter->second) {
                continue;
            }
            if (iter->second->status() != CacheLocationStatus::CLS_DELETING) {
                continue;
            }
            if (!task.expected_location_values.empty()) {
                if (location_idx >= task.expected_location_values[i].size() ||
                    !MatchesDeleteExpectation(
                        task.reservation.get(), *iter->second, task.expected_location_values[i][location_idx])) {
                    continue;
                }
            }
            if (!task.expected_locations.empty()) {
                if (location_idx >= task.expected_locations[i].size() ||
                    !MatchesDeleteExpectation(task.reservation.get(),
                                              *iter->second,
                                              task.expected_locations[i][location_idx],
                                              /*ignore_status=*/true)) {
                    continue;
                }
            }
            const size_t spec_count = iter->second->SpecCount();
            parsed_reclaim_specs.clear();
            if (!task.metadata_only && !IsEventReportStorageType(iter->second->type()) && is_reclaim_task) {
                const auto any_spec_requires_adaptive = [&]() {
                    if (spec_count == 0) {
                        return true;
                    }
                    for (size_t j = 0; j < spec_count; ++j) {
                        std::string_view host;
                        if (!iter->second->TryGetSpecHostName(j, host)) {
                            const DataStorageUri parsed(iter->second->SpecUriView(j, scratch));
                            if (!parsed.Valid() || parsed.GetHostName().empty()) {
                                return true;
                            }
                            const auto &backend = get_checked_backend(parsed.GetHostName());
                            if (!backend || backend->SupportsAdaptiveReclaim()) {
                                return true;
                            }
                            continue;
                        }
                        if (host.empty()) {
                            return true;
                        }
                        const auto &backend = get_checked_backend(host);
                        if (!backend || backend->SupportsAdaptiveReclaim()) {
                            return true;
                        }
                    }
                    return false;
                };
                const bool use_adaptive =
                    task.reservation ? task.reservation->UsesAdaptiveBackend(*iter->second) : any_spec_requires_adaptive();
                if (adaptive_locations && use_adaptive) {
                    adaptive_locations->emplace_back(block_key, iter->second);
                    continue; // This storage batch owns its physical Delete and CAD.
                }
                bool invalid_spec = spec_count == 0;
                bool missing_backend = false;
                bool unsupported_ordinary_delete = false;
                bool any_adaptive_backend = false;
                std::string single_host;
                bool multiple_hosts = false;
                parsed_reclaim_specs.reserve(spec_count);
                for (size_t j = 0; j < spec_count; ++j) {
                    std::string raw_uri = iter->second->SpecUriString(j);
                    DataStorageUri parsed(raw_uri);
                    if (!parsed.Valid() || parsed.GetHostName().empty()) {
                        invalid_spec = true;
                        break;
                    }
                    const std::string &host = parsed.GetHostName();
                    if (single_host.empty()) {
                        single_host = host;
                    } else if (single_host != host) {
                        multiple_hosts = true;
                    }
                    const auto &backend = get_checked_backend(host);
                    if (!backend) {
                        missing_backend = true;
                        break;
                    }
                    if (backend->SupportsAdaptiveReclaim()) {
                        any_adaptive_backend = true;
                    }
                    if (!backend->SupportsOrdinaryDelete(raw_uri) ||
                        (task.replay_deleting &&
                         (!backend->SupportsIdempotentDelete(raw_uri) || backend->GetType() != iter->second->type()))) {
                        unsupported_ordinary_delete = true;
                    }
                    parsed_reclaim_specs.emplace_back(std::move(raw_uri), std::move(parsed));
                }
                if (invalid_spec || (any_adaptive_backend && multiple_hosts) || missing_backend ||
                    unsupported_ordinary_delete) {
                    // Never fall back to an unsafe Free. The already admitted Location still needs CAD.
                    const char *reason = "invalid reclaim Location";
                    if (missing_backend) {
                        reason = "storage backend unavailable";
                    } else if (unsupported_ordinary_delete) {
                        reason = "Reclaim delete requires allocation identity support";
                    }
                    result = {EC_PARTIAL_OK, reason, true};
                    if (task.replay_deleting) {
                        ++invalid_locations;
                    } else {
                        KVCM_LOG_WARN("%s, instance[%s] key[%ld] location[%s]",
                                      reason,
                                      task.instance_id.c_str(),
                                      block_key,
                                      location_id.c_str());
                    }
                    cad_candidates.push_back({i, iter->second});
                    continue;
                }
            }
            std::uint64_t size = 0;
            if (IsTairMempoolStorageType(iter->second->type()) && spec_count == 1) {
                if (!IsValidKvMetaLocation(iter->second->SpecUriView(0, scratch), size)) {
                    size = 0;
                }
            }
            const size_t candidate_index = cad_candidates.size();
            cad_candidates.push_back({i, iter->second, size, false});
            if (!task.metadata_only && !IsEventReportStorageType(iter->second->type())) {
                const auto append_entry = [&](std::string &&raw_uri, DataStorageUri &&uri) {
                    const std::string &storage_unique_name = uri.GetHostName();
                    if (cached_storage_vec == nullptr || storage_unique_name != cached_storage_name) {
                        cached_storage_name = storage_unique_name;
                        cached_storage_vec = &delete_entries_by_unique_name[cached_storage_name];
                        if (cached_storage_vec->empty()) {
                            cached_storage_vec->reserve(task.block_keys.size() * spec_count);
                        }
                    }
                    cached_storage_vec->push_back({candidate_index, std::move(raw_uri), std::move(uri)});
                };
                if (!parsed_reclaim_specs.empty()) {
                    for (auto &parsed_spec : parsed_reclaim_specs) {
                        append_entry(std::move(parsed_spec.first), std::move(parsed_spec.second));
                    }
                } else {
                    for (size_t j = 0; j < spec_count; ++j) {
                        std::string raw_uri = iter->second->SpecUriString(j);
                        DataStorageUri uri(raw_uri);
                        if (uri.Valid()) {
                            append_entry(std::move(raw_uri), std::move(uri));
                        }
                    }
                }
            }
        }
    }

    KVCM_LOG_DEBUG("Found %zu meta location(s) to delete", cad_candidates.size());

    if (invalid_locations) {
        KVCM_LOG_WARN("Skipping physical delete, instance[%s] invalid[%zu] reason[%s]",
                      task.instance_id.c_str(),
                      invalid_locations,
                      result.error_message.c_str());
    }
    if (task.cancel_before_physical && task.cancel_before_physical->load(std::memory_order_acquire)) {
        return MakeErrorResult(EC_SERVICE_NOT_LEADER, "KVMeta delete cancelled after leader change");
    }
    auto request_context = std::make_shared<RequestContext>("location_del_task_trace");
    for (auto &storage_entries_pair : delete_entries_by_unique_name) {
        const std::string &storage_unique_name = storage_entries_pair.first;
        auto &entries = storage_entries_pair.second;
        std::vector<DataStorageUri> storage_uris;
        std::vector<ErrorCode> delete_results;
        if (is_reclaim_task) {
            size_t unsupported = 0;
            const auto dispatch_ec =
                data_storage_manager_->WithRegisteredBackend(storage_unique_name, [&](const auto &backend) {
                    if (!backend) {
                        for (const auto &entry : entries) {
                            cad_candidates[entry.candidate_index].skip_physical = true;
                        }
                        return EC_NOENT;
                    }
                    if (checked_backends.at(storage_unique_name) != backend) {
                        for (const auto &entry : entries) {
                            auto &candidate = cad_candidates[entry.candidate_index];
                            if (!backend->SupportsOrdinaryDelete(entry.raw_uri) ||
                                (task.replay_deleting && (!backend->SupportsIdempotentDelete(entry.raw_uri) ||
                                                          backend->GetType() != candidate.location->type()))) {
                                candidate.skip_physical = true;
                                ++unsupported;
                            }
                        }
                    }
                    const bool skip_missing =
                        !task.confirmed_missing_uris.empty() && backend->ShouldSkipConfirmedMissingBackendDelete();
                    storage_uris.reserve(entries.size());
                    for (auto &entry : entries) {
                        if (cad_candidates[entry.candidate_index].skip_physical ||
                            (skip_missing && task.confirmed_missing_uris.count(entry.uri.ToUriString()))) {
                            continue;
                        }
                        storage_uris.push_back(std::move(entry.uri));
                    }
                    if (storage_uris.empty()) {
                        return EC_OK;
                    }
                    if (!current()) {
                        return EC_SERVICE_NOT_LEADER;
                    }
                    KVCM_LOG_DEBUG(
                        "Deleting %zu entries from storage: %s", storage_uris.size(), storage_unique_name.c_str());
                    delete_results = backend->Delete(storage_uris, request_context->trace_id(), nullptr);
                    return EC_OK;
                });
            if (dispatch_ec == EC_SERVICE_NOT_LEADER) {
                return MakeErrorResult(EC_SERVICE_NOT_LEADER, "Delete owner changed before dispatch");
            }
            if (dispatch_ec == EC_NOENT) {
                result.status = EC_PARTIAL_OK;
                result.error_message = "storage backend unavailable";
                KVCM_LOG_WARN("Delete backend unavailable, instance[%s] storage[%s] specs[%zu]",
                              task.instance_id.c_str(),
                              storage_unique_name.c_str(),
                              entries.size());
                continue;
            }
            if (unsupported) {
                result.status = EC_PARTIAL_OK;
                result.error_message = "Reclaim delete requires allocation identity support";
                KVCM_LOG_WARN("%s, instance[%s] storage[%s] specs[%zu]",
                              result.error_message.c_str(),
                              task.instance_id.c_str(),
                              storage_unique_name.c_str(),
                              unsupported);
            }
            if (storage_uris.empty()) {
                continue;
            }
        } else {
            const bool skip_missing = !task.confirmed_missing_uris.empty() &&
                                      data_storage_manager_->ShouldSkipConfirmedMissingDelete(storage_unique_name);
            storage_uris.reserve(entries.size());
            for (const auto &entry : entries) {
                if (skip_missing && task.confirmed_missing_uris.count(entry.uri.ToUriString()) != 0) {
                    continue;
                }
                storage_uris.push_back(entry.uri);
            }
            if (storage_uris.empty()) {
                continue;
            }
            if (!current()) {
                return MakeErrorResult(EC_SERVICE_NOT_LEADER, "Delete owner changed before dispatch");
            }
            KVCM_LOG_DEBUG("Deleting %zu entries from storage: %s", storage_uris.size(), storage_unique_name.c_str());
            delete_results =
                data_storage_manager_->Delete(request_context.get(), storage_unique_name, storage_uris, nullptr);
        }
        if (delete_results.size() != storage_uris.size()) {
            result.status = ErrorCode::EC_PARTIAL_OK;
            result.error_message =
                StringUtil::FormatString("storage delete result size %zu != request size %zu, instance[%s] storage[%s]",
                                         delete_results.size(),
                                         storage_uris.size(),
                                         task.instance_id.c_str(),
                                         storage_unique_name.c_str());
            KVCM_LOG_WARN("%s", result.error_message.c_str());
        }
        const auto result_count = std::min(delete_results.size(), storage_uris.size());
        size_t failed_count = 0;
        size_t first_failed_index = 0;
        for (size_t i = 0; i < result_count; ++i) {
            if (delete_results[i] == EC_OK) {
                std::uint64_t size = 0;
                if (GetKvMetaObjectSize(storage_uris[i], size)) {
                    ++result.physical_deleted_locations;
                    result.physical_deleted_bytes += size;
                }
            }
            if (delete_results[i] != ErrorCode::EC_OK && delete_results[i] != ErrorCode::EC_NOENT) {
                if (failed_count == 0) {
                    first_failed_index = i;
                }
                ++failed_count;
                if (!task.replay_deleting) {
                    KVCM_LOG_WARN("storage delete failed, instance[%s] storage[%s] uri[%s] ec[%d]",
                                  task.instance_id.c_str(),
                                  storage_unique_name.c_str(),
                                  storage_uris[i].ToUriString().c_str(),
                                  static_cast<int>(delete_results[i]));
                }
            }
        }
        if (failed_count > 0) {
            result.status = ErrorCode::EC_PARTIAL_OK;
            const std::string failure_message = StringUtil::FormatString(
                "storage delete failed, instance[%s] storage[%s] failed[%zu] total[%zu] first_uri[%s] first_ec[%d]",
                task.instance_id.c_str(),
                storage_unique_name.c_str(),
                failed_count,
                storage_uris.size(),
                storage_uris[first_failed_index].ToUriString().c_str(),
                static_cast<int>(delete_results[first_failed_index]));
            if (task.replay_deleting) {
                KVCM_LOG_WARN("%s", failure_message.c_str());
                if (metrics_registry_) {
                    metrics_registry_->GetCounter("cache_reclaimer.delete_failed_specs",
                                                  {{"reason", "storage_delete"}}) += failed_count;
                }
            }
            if (result.error_message.empty()) {
                result.error_message = failure_message;
            }
        }
    }

    // delete locations
    std::vector<int64_t> block_keys_to_delete;
    LocationIdsPerKey batch_cad_tasks;
    LocationsPerKey expected_deleting;
    std::vector<std::vector<std::uint64_t>> batch_location_sizes;
    for (size_t idx = 0; idx < cad_candidates.size();) {
        const size_t block_idx = cad_candidates[idx].block_index;
        LocationIdVector cad_tasks;
        auto &expected = expected_deleting.emplace_back();
        std::vector<std::uint64_t> location_sizes;
        for (; idx < cad_candidates.size() && cad_candidates[idx].block_index == block_idx; ++idx) {
            location_sizes.push_back(cad_candidates[idx].size);
            cad_tasks.push_back(cad_candidates[idx].location->id());
            expected.push_back(std::move(cad_candidates[idx].location));
        }
        if (!cad_tasks.empty()) {
            block_keys_to_delete.push_back(task.block_keys[block_idx]);
            batch_cad_tasks.emplace_back(std::move(cad_tasks));
            batch_location_sizes.emplace_back(std::move(location_sizes));
        }
    }
    if (!batch_cad_tasks.empty()) {
        std::vector<std::vector<ErrorCode>> delete_meta_results;
        if (!current()) {
            return MakeErrorResult(EC_SERVICE_NOT_LEADER, "Delete owner changed before CAD");
        }
        ErrorCode delete_meta_ec = meta_searcher.BatchDeleteLocations(ctx.get(),
                                                                      block_keys_to_delete,
                                                                      batch_cad_tasks,
                                                                      delete_meta_results,
                                                                      {},
                                                                      /*adjust_storage_usage=*/true,
                                                                      /*adjust_reclaimed_key_count=*/true,
                                                                      /*maintenance_no_touch=*/false,
                                                                      /*force_delete_on_noent=*/false,
                                                                      &expected_deleting);
        if (delete_meta_ec != ErrorCode::EC_OK || delete_meta_results.size() != batch_cad_tasks.size()) {
            result.status = ErrorCode::EC_PARTIAL_OK;
            result.error_message =
                StringUtil::FormatString("location CAD failed, instance[%s] ec: %d, result size %zu != task size %zu",
                                         task.instance_id.c_str(),
                                         static_cast<int>(delete_meta_ec),
                                         delete_meta_results.size(),
                                         batch_cad_tasks.size());
            KVCM_LOG_WARN("%s", result.error_message.c_str());
        }
        size_t failed = 0;
        ErrorCode first_failure = EC_OK;
        const auto block_result_count = std::min(delete_meta_results.size(), batch_cad_tasks.size());
        for (size_t block_key_idx = 0; block_key_idx < block_result_count; ++block_key_idx) {
            auto &results = delete_meta_results[block_key_idx];
            if (results.size() != batch_cad_tasks[block_key_idx].size()) {
                result.status = ErrorCode::EC_PARTIAL_OK;
                KVCM_LOG_WARN("location CAD result size %zu != task size %zu, instance[%s] block key %ld",
                              results.size(),
                              batch_cad_tasks[block_key_idx].size(),
                              task.instance_id.c_str(),
                              block_keys_to_delete[block_key_idx]);
            }
            const auto location_result_count = std::min(results.size(), batch_cad_tasks[block_key_idx].size());
            for (size_t location_idx = 0; location_idx < location_result_count; location_idx++) {
                if (results[location_idx] == EC_OK) {
                    ++result.reclaimed_locations;
                    const auto size = batch_location_sizes[block_key_idx][location_idx];
                    const auto &id = batch_cad_tasks[block_key_idx][location_idx];
                    result.reclaimed_bytes += size;
                    if (size == 0 &&
                        std::string_view(id).compare(0, kKvMetaLocationIdPrefix.size(), kKvMetaLocationIdPrefix) == 0) {
                        ++result.reclaimed_unknown_size_locations;
                    }
                } else {
                    result.status = ErrorCode::EC_PARTIAL_OK;
                    if (!task.replay_deleting) {
                        KVCM_LOG_WARN("Failed to CAD meta, instance[%s] key %ld, location: %s, error_code: %d",
                                      task.instance_id.c_str(),
                                      block_keys_to_delete[block_key_idx],
                                      batch_cad_tasks[block_key_idx][location_idx].c_str(),
                                      static_cast<int>(results[location_idx]));
                    } else if (++failed == 1) {
                        first_failure = results[location_idx];
                    }
                }
            }
        }
        if (failed) {
            KVCM_LOG_WARN("Failed to CAD meta, instance[%s] failures[%zu/%zu] first_ec[%d]",
                          task.instance_id.c_str(),
                          failed,
                          cad_candidates.size(),
                          first_failure);
        }
    }
    if (result.reclaimed_unknown_size_locations != 0) {
        KVCM_LOG_WARN("KVMeta reclaim removed %lu metadata locations with unknown size, instance[%s]",
                      result.reclaimed_unknown_size_locations,
                      task.instance_id.c_str());
    }
    // All storage/CAD failures above have detailed diagnostics. Early returns
    // and worker exceptions keep the default false so callers still log them.
    result.error_logged = result.status != ErrorCode::EC_OK;
    return result;
}

bool SchedulePlanExecutor::SubmitRaw(std::function<void()> task,
                                     std::chrono::microseconds delay,
                                     std::function<void()> cancel_task,
                                     ScheduleTaskClass task_class,
                                     std::optional<uint64_t> generation) {
    const auto primary_epoch = CaptureTaskEpoch();
    if (!primary_epoch_guard_->IsCurrent(primary_epoch)) {
        return false;
    }
    const auto task_class_index = TaskClassIndex(task_class);
    if (task_class_index >= task_queues_.size()) {
        return false;
    }
    try {
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            if (stop_) {
                return false;
            }
            // Recheck generation under queue_mutex_ so CancelPendingDeletesAndDrain
            // cannot miss a task whose admission ran concurrently with the queue scan.
            if (generation && !delete_admission_->Accepting(*generation)) {
                return false;
            }

            auto execute_time = std::chrono::steady_clock::now() + delay;
            uint64_t sequence_id = sequence_counter_.fetch_add(1, std::memory_order_relaxed);
            task_queues_[task_class_index].emplace(ScheduledTask{
                std::move(task), std::move(cancel_task), execute_time, sequence_id, primary_epoch, generation});
            METRICS_(schedule_plan_executor, waiting_task_count) += 1;
            if (IsMigrationTaskClass(task_class)) {
                METRICS_(schedule_plan_executor, waiting_migration_task_count) += 1;
            }
        }
    } catch (const std::exception &e) {
        KVCM_LOG_ERROR("enqueue schedule plan executor task failed: %s", e.what());
        return false;
    } catch (...) {
        KVCM_LOG_ERROR("enqueue schedule plan executor task failed with unknown exception");
        return false;
    }
    condition_.notify_one();
    return true;
}

void SchedulePlanExecutor::SubmitRemoveCache(CacheMetaDelRequest task, RemoveCacheCallback done) {
    // Count one terminal admission failure, including rejections that never
    // reach SubmitMetaDelete. Neither physical completion nor retries are RPCs.
    const auto reject = [&](ErrorCode ec) {
        ++remove_cache_metrics_.RequestFailure(ec);
        done(ec, {});
    };
    // Pin the original owner before handing the request to a worker. A queued
    // request must never acquire an indexer from a replacement instance.
    EpochScope epoch(*this);
    const auto generation = Deletes().Generation();
    std::shared_ptr<MetaIndexer> indexer;
    try {
        indexer = meta_manager_->GetMetaIndexer(task.instance_id);
    } catch (...) {
        KVCM_LOG_ERROR("RemoveCache indexer lookup threw, instance[%s]", task.instance_id.c_str());
        return reject(EC_ERROR);
    }
    if (!TaskEpochIsCurrent() || !Deletes().Accepting(generation)) {
        return reject(EC_SERVICE_NOT_LEADER);
    }
    if (!indexer) {
        return reject(EC_NOENT);
    }
    auto finish = [this, done = std::move(done)](ErrorCode ec, std::future<PlanExecuteResult> result) {
        // A valid future means SubmitMetaDelete has already reported admission.
        if (!result.valid()) {
            ++remove_cache_metrics_.RequestFailure(ec);
        }
        pending_remove_cache_.fetch_sub(1, std::memory_order_relaxed);
        done(ec, std::move(result));
    };
    // SubmitRaw either rejects, runs or cancels the job, never more than one.
    // Share the request so dequeue does not copy a batch under queue_mutex_.
    auto request = std::make_shared<CacheMetaDelRequest>(std::move(task));
    std::function<void()> run = [this, request, indexer, generation, finish] {
        ErrorCode ec = EC_ERROR;
        std::future<PlanExecuteResult> result;
        try {
            result = SubmitMetaDelete(*request,
                                      ScheduleTaskClass::kSystem,
                                      indexer,
                                      generation,
                                      /*reject_fenced=*/true,
                                      &ec);
        } catch (...) {
            KVCM_LOG_ERROR("RemoveCache admission threw, instance[%s]", request->instance_id.c_str());
            ec = EC_ERROR;
        }
        finish(ec, std::move(result));
    };
    std::function<void()> cancel = [this, finish] { finish(stop_ ? EC_ERROR : EC_SERVICE_NOT_LEADER, {}); };
    // Bound queued + running barriers before CAS. Leave workers available for
    // physical deletes and other work even if backend progress stalls.
    const auto limit = std::max<std::size_t>(1, GetWorkerCount() / 2);
    if (pending_remove_cache_.fetch_add(1, std::memory_order_relaxed) >= limit) {
        return finish(EC_OUT_OF_LIMIT, {});
    }
    if (!SubmitRaw(std::move(run),
                   std::chrono::microseconds::zero(),
                   std::move(cancel),
                   ScheduleTaskClass::kSystem,
                   generation)) {
        finish(!TaskEpochIsCurrent() || !Deletes().Accepting(generation) ? EC_SERVICE_NOT_LEADER : EC_ERROR, {});
    }
}

std::future<PlanExecuteResult> SchedulePlanExecutor::Submit(const CacheMetaDelRequest &task, ErrorCode *admission_ec) {
    const auto generation = Deletes().Generation();
    return SubmitMetaDelete(task,
                            ScheduleTaskClass::kSystem,
                            meta_manager_->GetMetaIndexer(task.instance_id),
                            generation,
                            /*reject_fenced=*/true,
                            admission_ec);
}

std::future<PlanExecuteResult> SchedulePlanExecutor::Submit(const CacheMetaDelRequest &task,
                                                            std::shared_ptr<MetaIndexer> indexer) {
    return SubmitMetaDelete(
        task, ScheduleTaskClass::kSystem, std::move(indexer), std::nullopt, /*reject_fenced=*/false);
}

std::pair<std::size_t, KeyType>
SchedulePlanExecutor::FilterCopyFencedDeletes(const std::string &instance_id,
                                              KeyVector &keys,
                                              std::vector<std::vector<MetaSearcher::LocationCASTask>> &tasks,
                                              const std::vector<std::uint64_t> &cleanup_task_ids,
                                              std::vector<const CacheLocationMap *> *snapshots) {
    if (!copy_fence_snapshot_reader_ || keys.empty()) {
        return {};
    }
    const auto fences = copy_fence_snapshot_reader_(instance_id, keys);
    if (fences.empty()) {
        return {};
    }
    const bool carry_snapshots = snapshots && !snapshots->empty();
    size_t kept = 0;
    size_t fenced_locations = 0;
    KeyType first_fenced_key = 0;
    for (size_t i = 0; i < keys.size(); ++i) {
        const auto it = fences.find(keys[i]);
        if (it != fences.end()) {
            const auto cleanup_task_id = cleanup_task_ids.empty() ? 0 : cleanup_task_ids[i];
            auto &key_tasks = tasks[i];
            const auto original_size = key_tasks.size();
            const auto end = std::remove_if(key_tasks.begin(), key_tasks.end(), [&](const auto &task) {
                return it->second.FencesDelete(task.location_id, cleanup_task_id);
            });
            key_tasks.erase(end, key_tasks.end());
            const auto removed = original_size - key_tasks.size();
            if (removed > 0 && fenced_locations == 0) {
                first_fenced_key = keys[i];
            }
            fenced_locations += removed;
        }
        if (tasks[i].empty()) {
            continue;
        }
        if (kept != i) {
            keys[kept] = keys[i];
            tasks[kept] = std::move(tasks[i]);
            if (carry_snapshots) {
                (*snapshots)[kept] = (*snapshots)[i];
            }
        }
        ++kept;
    }
    keys.resize(kept);
    tasks.resize(kept);
    if (carry_snapshots) {
        snapshots->resize(kept);
    }
    return {fenced_locations, first_fenced_key};
}

std::future<PlanExecuteResult> SchedulePlanExecutor::SubmitMetaDelete(const CacheMetaDelRequest &task,
                                                                      ScheduleTaskClass task_class,
                                                                      std::shared_ptr<MetaIndexer> indexer,
                                                                      std::optional<uint64_t> generation,
                                                                      bool reject_fenced,
                                                                      ErrorCode *admission_ec) {
    KVCM_LOG_DEBUG("Submitting meta delete task for instance_id: %s, block_keys count: %zu",
                   task.instance_id.c_str(),
                   task.block_keys.size());

    auto promise = std::make_shared<std::promise<PlanExecuteResult>>();
    std::future<PlanExecuteResult> future = promise->get_future();
    EpochScope lease(*this);
    if (admission_ec) {
        *admission_ec = EC_OK;
    }
    auto completion = std::make_shared<PromiseCompletion>(promise);
    Counter *specific_failure = nullptr;
    const auto fail_admission = [&](ErrorCode ec, const char *format, auto &&...args) {
        if (admission_ec) {
            *admission_ec = ec;
            ++(specific_failure ? *specific_failure : remove_cache_metrics_.RequestFailure(ec));
        }
        completion->Complete(ec, StringUtil::FormatString(format, std::forward<decltype(args)>(args)...));
        return std::move(future);
    };

    if (stop_) {
        return fail_admission(EC_ERROR, "SchedulePlanExecutor stopped.");
    }
    const auto owner_current = [&] {
        return TaskEpochIsCurrent() && (!generation || (Deletes().Accepting(*generation) &&
                                                        meta_manager_->GetMetaIndexer(task.instance_id) == indexer));
    };
    if (!owner_current()) {
        return fail_admission(EC_SERVICE_NOT_LEADER, "Delete admission paused or leader changed");
    }
    if (!indexer) {
        return fail_admission(EC_NOENT, "MetaIndexer %s not found", task.instance_id.c_str());
    }

    KeyVector block_keys;
    block_keys.reserve(task.block_keys.size());
    std::unordered_set<KeyType> seen_keys;
    seen_keys.reserve(task.block_keys.size());
    for (const KeyType key : task.block_keys) {
        if (seen_keys.insert(key).second) {
            block_keys.push_back(key);
        }
    }
    MetaSearcher meta_searcher(indexer);

    CacheLocationMapVector location_maps;
    auto request_context = std::make_shared<RequestContext>("schedule_plan_executor_call");
    if (reject_fenced) {
        const auto read = indexer->GetLocations(request_context.get(), block_keys, location_maps);
        if (read.error_codes.size() != block_keys.size() || location_maps.size() != block_keys.size() ||
            std::any_of(read.error_codes.begin(), read.error_codes.end(), [](ErrorCode ec) {
                return ec != EC_OK && ec != EC_NOENT;
            })) {
            return fail_admission(EC_ERROR, "Failed to get block locations");
        }
    } else if (meta_searcher.BatchGetLocation(request_context.get(), block_keys, {}, location_maps) != EC_OK) {
        return fail_admission(EC_ERROR, "Failed to get block locations");
    }

    std::vector<int64_t> batch_cas_block_keys;
    std::vector<std::vector<MetaSearcher::LocationCASTask>> batch_cas_tasks;
    std::unordered_map<std::string, bool> deferred_by_storage;
    bool storage_not_ready = false;
    for (size_t block_key_idx = 0; block_key_idx < block_keys.size(); ++block_key_idx) {
        std::vector<MetaSearcher::LocationCASTask> cas_tasks;
        for (const CacheLocationMap::value_type &loc_kv : location_maps[block_key_idx]) {
            if (!loc_kv.second) {
                continue;
            }
            if (!indexer->CanSyncBeforeRelease() && !IsEventReportStorageType(loc_kv.second->type())) {
                return fail_admission(EC_ERROR, "Cannot persist deletion before physical release");
            }
            storage_not_ready = storage_not_ready || ShouldDeferDelete(*loc_kv.second, deferred_by_storage, true);
            // A stable ID and status can refer to a replacement URI by the
            // time CAS runs. Keep the original immutable target through release.
            cas_tasks.push_back(
                {loc_kv.first, loc_kv.second->status(), CLS_DELETING, {}, reject_fenced ? loc_kv.second : nullptr});
        }
        if (cas_tasks.empty()) {
            continue;
        }
        batch_cas_block_keys.emplace_back(block_keys[block_key_idx]);
        batch_cas_tasks.emplace_back(std::move(cas_tasks));
    }
    const auto [fenced_locations, fenced_key] =
        FilterCopyFencedDeletes(task.instance_id, batch_cas_block_keys, batch_cas_tasks);
    if (reject_fenced && fenced_locations > 0) {
        return fail_admission(EC_EXIST,
                              "Retry cache removal after the active copy finishes, instance[%s] key[%ld]",
                              task.instance_id.c_str(),
                              fenced_key);
    }
    if (storage_not_ready) {
        return fail_admission(EC_ERROR, "Storage still opening during cache deletion");
    }
    if (fenced_locations > 0) {
        KVCM_INTERVAL_LOG_WARN(10,
                               "meta delete fenced by active copy, instance[%s] fenced_locations[%zu]",
                               task.instance_id.c_str(),
                               fenced_locations);
    }

    completion->lease = std::make_unique<ActiveDeleteTracker::Lease>(active_deletes_, task.instance_id);
    const auto conflicts = completion->lease->Acquire(batch_cas_block_keys, batch_cas_tasks);
    if (conflicts) {
        if (reject_fenced && admission_ec) {
            // The other caller may still fail its durability barrier.
            return fail_admission(EC_EXIST, "Retry cache removal after the active delete finishes");
        }
        completion->skipped = true;
        Deletes().resources->RecordRetained("delete_in_progress", conflicts);
        KVCM_INTERVAL_LOG_WARN(10,
                               "Skipped active deletes, instance[%s] keys[%zu] conflicts[%zu]",
                               task.instance_id.c_str(),
                               block_keys.size(),
                               conflicts);
    }
    if (!owner_current()) {
        return fail_admission(EC_SERVICE_NOT_LEADER, "Delete owner changed before CAS");
    }
    if (batch_cas_block_keys.empty()) {
        completion->Complete(EC_OK, "");
        return future;
    }
    std::vector<std::vector<ErrorCode>> cas_results;
    const auto delete_check = reject_fenced ? LocationDeleteCheck::kAdmission : LocationDeleteCheck::kNone;
    DeleteAdmissionFailures failures;
    ErrorCode update_ec = meta_searcher.BatchCASLocationStatus(
        request_context.get(), batch_cas_block_keys, batch_cas_tasks, cas_results, false, delete_check, &failures);
    Counter *validation_failure = nullptr;
    if (admission_ec && update_ec != EC_OK) {
        validation_failure = remove_cache_metrics_.RecordKeys(failures, batch_cas_block_keys.size());
    }
    // A concurrent delete can win after both callers read SERVING. A skipped
    // CAS may leave the batch status OK even though the winner has not synced.
    // Still sync and schedule the slots we did win in a mixed batch.
    if (reject_fenced && admission_ec && update_ec == EC_OK &&
        std::any_of(cas_results.begin(), cas_results.end(), [](const auto &row) {
            return std::find(row.begin(), row.end(), EC_MISMATCH) != row.end();
        })) {
        update_ec = EC_EXIST;
    }
    if (update_ec != ErrorCode::EC_OK) {
        KVCM_LOG_DEBUG("Location status BatchCASLocationStatus not ok, ec: %d", update_ec);
    }

    std::string error_message;
    CacheLocationDelRequest actual_task{task.instance_id, {}, {}, task.delay};
    if (!FillActualTask(batch_cas_block_keys,
                        batch_cas_tasks,
                        cas_results,
                        actual_task,
                        error_message,
                        {},
                        /*carry_expected_locations=*/reject_fenced)) {
        return fail_admission(EC_ERROR, "FillActualTask error: %s", error_message.c_str());
    }
    actual_task.generation = generation;
    completion->lease->RetainSuccessful(cas_results);
    if (!owner_current()) {
        return fail_admission(EC_SERVICE_NOT_LEADER, "Delete owner changed before Sync");
    }
    if (actual_task.block_keys.empty()) {
        if (update_ec != EC_OK) {
            specific_failure = validation_failure;
            return fail_admission(
                update_ec, "Failed to admit location delete metadata update, instance[%s]", task.instance_id.c_str());
        }
        completion->Complete(EC_OK, "");
        return future;
    }

    // Keep the successful CAS leases through the barrier and ownership check.
    // The online RPC runs this entire admission on a scheduler worker.
    if (!indexer->Sync(actual_task.block_keys)) {
        specific_failure = &remove_cache_metrics_.final_sync;
        return fail_admission(
            EC_ERROR, "Sync failed or timed out for location delete, instance[%s]", task.instance_id.c_str());
    }
    if (!owner_current()) {
        return fail_admission(EC_SERVICE_NOT_LEADER, "Delete owner changed during Sync");
    }

    KVCM_LOG_DEBUG("Location statuses updated, submitting task to worker pool with delay: %lld microseconds",
                   static_cast<long long>(task.delay.count()));

    auto execute_task = [this, completion, actual_task = std::move(actual_task), indexer = std::move(indexer)] {
        try {
            completion->Complete(DoLocationDelTask(actual_task, indexer));
        } catch (const std::exception &e) {
            completion->Complete(EC_ERROR,
                                 StringUtil::FormatString("location delete task threw exception: %s", e.what()));
        } catch (...) { completion->Complete(EC_ERROR, "location delete task threw unknown exception"); }
    };
    auto cancel_task = [this, completion, generation] {
        const bool leader_changed = !stop_ && generation && !delete_admission_->Accepting(*generation);
        completion->Complete(leader_changed ? EC_SERVICE_NOT_LEADER : EC_ERROR,
                             leader_changed ? "Delete task cancelled after leader change."
                                            : "SchedulePlanExecutor stopped before task execution.");
    };
    if (!SubmitRaw(std::move(execute_task), task.delay, std::move(cancel_task), task_class, generation)) {
        const bool leader_changed = !stop_ && generation && !delete_admission_->Accepting(*generation);
        return fail_admission(leader_changed ? EC_SERVICE_NOT_LEADER : EC_ERROR,
                              leader_changed ? "Delete owner changed before submit" : "submit task failed");
    }
    if (admission_ec) {
        *admission_ec = update_ec;
        if (update_ec != EC_OK) {
            ++remove_cache_metrics_.RequestFailure(update_ec);
        }
    }
    return future;
}

bool SchedulePlanExecutor::FillActualTask(
    const std::vector<int64_t> &batch_cas_block_keys,
    const std::vector<std::vector<MetaSearcher::LocationCASTask>> &batch_cas_tasks,
    const std::vector<std::vector<ErrorCode>> &batch_results,
    CacheLocationDelRequest &actual_task,
    std::string &error_message,
    const std::vector<const CacheLocationMap *> &batch_snapshots,
    bool carry_expected_locations) {

    assert(batch_snapshots.empty() || batch_snapshots.size() == batch_cas_tasks.size());
    if (batch_results.size() != batch_cas_block_keys.size() || batch_results.size() != batch_cas_tasks.size()) {
        error_message = StringUtil::FormatString(
            "Size mismatch between batch_results(%zu), batch_cas_block_keys(%zu) and batch_cas_tasks(%zu).",
            batch_results.size(),
            batch_cas_block_keys.size(),
            batch_cas_tasks.size());
        KVCM_LOG_ERROR("%s", error_message.c_str());
        return false;
    }

    for (size_t key_idx = 0; key_idx < batch_results.size(); key_idx++) {
        const std::vector<ErrorCode> &results = batch_results[key_idx];
        if (results.size() != batch_cas_tasks[key_idx].size()) {
            error_message = StringUtil::FormatString(
                "Location CAS result size mismatch for block key %ld: results(%zu), tasks(%zu).",
                batch_cas_block_keys[key_idx],
                results.size(),
                batch_cas_tasks[key_idx].size());
            KVCM_LOG_ERROR("%s", error_message.c_str());
            return false;
        }
        std::vector<std::string> location_ids;
        std::vector<std::string> expected_values;
        std::vector<CacheLocationConstPtr> expected_locs;
        for (size_t location_idx = 0; location_idx < results.size(); location_idx++) {
            if (results[location_idx] != EC_OK) {
                if (!actual_task.replay_deleting) {
                    KVCM_LOG_INFO("Location status CAS failed, block key: %ld, location_id: %s",
                                  batch_cas_block_keys[key_idx],
                                  batch_cas_tasks[key_idx][location_idx].location_id.c_str());
                }
                continue;
            }
            const auto &cas = batch_cas_tasks[key_idx][location_idx];
            location_ids.push_back(cas.location_id);
            if (!batch_snapshots.empty()) {
                // Keep the CAS check mode for each admitted location, including mixed batches.
                if (cas.expected_location_value.empty()) {
                    expected_values.emplace_back();
                } else {
                    auto snapshot = *batch_snapshots[key_idx]->at(cas.location_id);
                    snapshot.set_status(cas.new_status);
                    expected_values.push_back(snapshot.ToJsonString());
                }
            }
            if (carry_expected_locations) {
                expected_locs.push_back(cas.expected_location);
            }
        }
        if (location_ids.empty()) {
            continue;
        }
        actual_task.block_keys.push_back(batch_cas_block_keys[key_idx]);
        actual_task.location_ids.emplace_back(std::move(location_ids));
        if (!batch_snapshots.empty()) {
            actual_task.expected_location_values.emplace_back(std::move(expected_values));
        }
        if (carry_expected_locations) {
            actual_task.expected_locations.emplace_back(std::move(expected_locs));
        }
    }
    return true;
}

bool SchedulePlanExecutor::CanReplayDelete(const CacheLocation &location,
                                           DeleteBackendCache &backends,
                                           const DeleteReservation *reservation) const {
    if (!location.SpecCount() || location.type() == DataStorageType::DATA_STORAGE_TYPE_UNKNOWN ||
        IsEventReportStorageType(location.type())) {
        return false;
    }
    std::string scratch, storage;
    DataStorageBackend *backend = nullptr;
    for (size_t j = 0; j < location.SpecCount(); ++j) {
        const auto uri = location.SpecUriView(j, scratch);
        std::string_view host;
        if ((!location.TryGetSpecHostName(j, host) && !StandardUri::ExtractHostName(uri, host)) || host.empty()) {
            return false;
        }
        if (j == 0) {
            storage.assign(host);
            auto [it, inserted] = backends.try_emplace(storage);
            if (inserted) {
                it->second = data_storage_manager_->GetDataStorageBackend(storage);
            }
            backend = it->second.get();
            if (!backend || backend->GetType() != location.type() || backend->InReadOnlyMode() ||
                (reservation && backend->SupportsAdaptiveReclaim() &&
                 reservation->ExpectedBackend(storage).lock() != it->second)) {
                return false;
            }
        } else if (host != storage) {
            return false;
        }
        if (!backend->SupportsIdempotentDelete(uri) ||
            (!backend->SupportsAdaptiveReclaim() && !backend->SupportsOrdinaryDelete(std::string(uri)))) {
            return false;
        }
    }
    return true;
}

bool SchedulePlanExecutor::ShouldDeferDelete(const CacheLocation &location,
                                             std::unordered_map<std::string, bool> &deferred_by_storage,
                                             bool trim,
                                             const DeleteReservation *reservation) const {
    if (!data_storage_manager_ || IsEventReportStorageType(location.type())) {
        return false;
    }
    std::string scratch;
    for (size_t i = 0; i < location.SpecCount(); ++i) {
        std::string_view hostname;
        if (!location.TryGetSpecHostName(i, hostname) &&
            !StandardUri::ExtractHostName(location.SpecUriView(i, scratch), hostname)) {
            continue;
        }
        std::string storage_unique_name(hostname);
        const auto memo = deferred_by_storage.find(storage_unique_name);
        if (memo != deferred_by_storage.end()) {
            if (memo->second) {
                return true;
            }
            continue;
        }
        const auto backend = data_storage_manager_->GetDataStorageBackend(storage_unique_name);
        // A configured backend missing from the open set may still own physical data.
        // If Open completed since selection, an adaptive backend needs a fresh reservation.
        bool defer;
        if (!backend) {
            defer = data_storage_manager_->GetStorageConfig(storage_unique_name).has_value();
        } else {
            defer = (!trim && backend->InReadOnlyMode()) ||
                    (reservation && backend->SupportsAdaptiveReclaim() &&
                     reservation->ExpectedBackend(storage_unique_name).expired());
        }
        deferred_by_storage.emplace(std::move(storage_unique_name), defer);
        if (defer) {
            return true;
        }
    }
    return false;
}

SchedulePlanExecutor::LocationDelAdmissionResult
SchedulePlanExecutor::PrepareDeleteTask(const CacheMetaDelRequest &task, uint64_t generation) {
    return PrepareDeleteTaskImpl(task.instance_id, task.block_keys, nullptr, nullptr, task.delay, generation, nullptr);
}

SchedulePlanExecutor::LocationDelAdmissionResult
SchedulePlanExecutor::PrepareDeleteTask(const CacheLocationDelRequest &task, const TrimBatch *trim_batch) {
    std::shared_lock<std::shared_timed_mutex> prune_lease;
    if (!AcquireDeferredPruneLease(task, prune_lease)) {
        LocationDelAdmissionResult admission_result;
        admission_result.result =
            MakeErrorResult(EC_SERVICE_NOT_LEADER, "Deferred prune cancelled after leader change");
        return admission_result;
    }
    if ((!task.expected_location_values.empty() && !task.expected_locations.empty()) ||
        task.block_keys.size() != task.location_ids.size() ||
        (!task.migration_cleanup_task_ids.empty() &&
         task.block_keys.size() != task.migration_cleanup_task_ids.size()) ||
        (!task.expected_location_values.empty() && task.block_keys.size() != task.expected_location_values.size()) ||
        (!task.expected_locations.empty() && task.block_keys.size() != task.expected_locations.size())) {
        LocationDelAdmissionResult admission_result;
        admission_result.result = MakeErrorResult(
            ErrorCode::EC_BADARGS, "block_keys, location_ids and expected_location_values sizes do not match");
        return admission_result;
    }
    if (!task.expected_location_values.empty()) {
        for (size_t i = 0; i < task.location_ids.size(); ++i) {
            if (task.location_ids[i].size() != task.expected_location_values[i].size()) {
                LocationDelAdmissionResult admission_result;
                admission_result.result = MakeErrorResult(
                    ErrorCode::EC_BADARGS,
                    StringUtil::FormatString(
                        "location_ids and expected_location_values sizes do not match at index %zu", i));
                return admission_result;
            }
        }
    }
    if (!task.expected_locations.empty()) {
        for (size_t i = 0; i < task.location_ids.size(); ++i) {
            if (task.location_ids[i].size() != task.expected_locations[i].size()) {
                LocationDelAdmissionResult admission_result;
                admission_result.result = MakeErrorResult(
                    ErrorCode::EC_BADARGS,
                    StringUtil::FormatString("location_ids and expected_locations sizes do not match at index %zu", i));
                return admission_result;
            }
        }
    }
    for (size_t i = 0; i < task.migration_cleanup_task_ids.size(); ++i) {
        if (task.migration_cleanup_task_ids[i] != 0 &&
            (task.location_ids[i].size() != 1 || task.location_ids[i][0].empty())) {
            LocationDelAdmissionResult admission_result;
            admission_result.result = MakeErrorResult(EC_BADARGS, "Migration cleanup requires one exact location");
            return admission_result;
        }
    }
    const auto *expected_location_values =
        task.expected_location_values.empty() ? nullptr : &task.expected_location_values;
    const auto *expected_locations = task.expected_locations.empty() ? nullptr : &task.expected_locations;
    const auto generation = task.reservation ? std::optional(task.reservation->generation) : task.generation;
    auto result = PrepareDeleteTaskImpl(task.instance_id,
                                        task.block_keys,
                                        &task.location_ids,
                                        expected_location_values,
                                        task.delay,
                                        generation,
                                        nullptr,
                                        task.replay_deleting,
                                        task.authoritative_read,
                                        task.metadata_only,
                                        task.free_busy.get(),
                                        task.reservation.get(),
                                        trim_batch,
                                        expected_locations,
                                        task.migration_cleanup_task_ids);
    result.actual_task.reservation = task.reservation;
    result.actual_task.free_busy = task.free_busy;
    result.actual_task.metadata_only = task.metadata_only;
    result.actual_task.confirmed_missing_uris = task.confirmed_missing_uris;
    result.actual_task.cancel_before_physical = task.cancel_before_physical;
    result.actual_task.authoritative_read = task.authoritative_read;
    result.actual_task.deferred_prune_generation = task.deferred_prune_generation;
    return result;
}

SchedulePlanExecutor::LocationDelAdmissionResult
SchedulePlanExecutor::PrepareDeleteTaskImpl(const std::string &instance_id,
                                            const std::vector<int64_t> &block_keys,
                                            const std::vector<std::vector<std::string>> *target_location_ids,
                                            const std::vector<std::vector<std::string>> *expected_location_values,
                                            std::chrono::microseconds delay,
                                            std::optional<uint64_t> generation,
                                            const MetaIndexer *deferred_rollback_indexer,
                                            bool replay_deleting,
                                            bool authoritative_read,
                                            bool metadata_only,
                                            const FreeBusyTask *free_busy,
                                            const DeleteReservation *reservation,
                                            const TrimBatch *trim_batch,
                                            const std::vector<std::vector<CacheLocationConstPtr>> *expected_locations,
                                            const std::vector<std::uint64_t> &migration_cleanup_task_ids) {
    LocationDelAdmissionResult admission_result;
    admission_result.actual_task = CacheLocationDelRequest{instance_id, {}, {}, delay};
    admission_result.actual_task.generation = generation;
    admission_result.actual_task.replay_deleting = replay_deleting;
    if (generation && !Deletes().Accepting(*generation)) {
        admission_result.result = MakeErrorResult(EC_SERVICE_NOT_LEADER, "Delete admission paused or leader changed");
        return admission_result;
    }
    if (replay_deleting &&
        (!reservation || reservation->source != DeleteSource::GC || !expected_location_values || !authoritative_read)) {
        admission_result.result = MakeErrorResult(EC_BADARGS, "GC replay requires an authoritative snapshot");
        return admission_result;
    }

    if (stop_) {
        admission_result.result = MakeErrorResult(ErrorCode::EC_ERROR, "SchedulePlanExecutor stopped.");
        return admission_result;
    }
    std::shared_ptr<MetaIndexer> indexer = meta_manager_->GetMetaIndexer(instance_id);
    if (!indexer || (trim_batch && trim_batch->indexer != indexer) ||
        (deferred_rollback_indexer && deferred_rollback_indexer != indexer.get())) {
        admission_result.result = MakeErrorResult(
            ErrorCode::EC_NOENT, StringUtil::FormatString("MetaIndexer %s not found", instance_id.c_str()));
        return admission_result;
    }
    MetaSearcher meta_searcher(indexer);
    CacheLocationMapVector loaded;
    const auto &location_maps = trim_batch ? trim_batch->locations : loaded;
    BlockMask empty_mask;
    auto request_context = std::make_shared<RequestContext>("schedule_plan_executor_call");
    ErrorCode get_locations_ec = ErrorCode::EC_OK;
    if (!trim_batch && authoritative_read) {
        const MetaIndexer::Result get_result =
            indexer->GetLocationsFromPrimary(request_context.get(), block_keys, loaded);
        if (get_result.error_codes.size() != block_keys.size()) {
            get_locations_ec = ErrorCode::EC_ERROR;
        } else {
            for (const ErrorCode ec : get_result.error_codes) {
                if (ec != ErrorCode::EC_OK && ec != ErrorCode::EC_NOENT) {
                    get_locations_ec = ErrorCode::EC_ERROR;
                    break;
                }
            }
        }
    } else if (!trim_batch) {
        get_locations_ec = meta_searcher.BatchGetLocation(request_context.get(), block_keys, empty_mask, loaded);
    }
    if (get_locations_ec != ErrorCode::EC_OK) {
        admission_result.result = MakeErrorResult(
            ErrorCode::EC_ERROR, StringUtil::FormatString("Failed to get block locations, ec: %d", get_locations_ec));
        return admission_result;
    }
    if (location_maps.size() != block_keys.size()) {
        admission_result.result = MakeErrorResult(
            ErrorCode::EC_ERROR,
            StringUtil::FormatString(
                "block location result size %zu != block_keys size %zu", location_maps.size(), block_keys.size()));
        return admission_result;
    }

    std::vector<int64_t> batch_cas_block_keys;
    std::vector<std::vector<MetaSearcher::LocationCASTask>> batch_cas_tasks;
    std::vector<const CacheLocationMap *> batch_snapshots;
    std::vector<std::uint64_t> cleanup_task_ids;
    size_t deferred_locations = 0;
    std::unordered_map<std::string, bool> deferred_by_storage;
    DeleteBackendCache replay_backends;
    const bool trim = reservation && reservation->source == DeleteSource::Trim;
    // A null target list represents CacheMetaDelRequest and selects every non-deleting location.
    for (size_t block_key_idx = 0; block_key_idx < block_keys.size(); ++block_key_idx) {
        std::unordered_set<std::string> target_ids;
        if (target_location_ids != nullptr) {
            target_ids.insert((*target_location_ids)[block_key_idx].begin(),
                              (*target_location_ids)[block_key_idx].end());
        }
        std::unordered_map<std::string, std::string> expected_values_by_location;
        if (expected_location_values != nullptr) {
            for (size_t i = 0; i < (*target_location_ids)[block_key_idx].size(); ++i) {
                const std::pair<std::unordered_map<std::string, std::string>::iterator, bool> inserted =
                    expected_values_by_location.emplace((*target_location_ids)[block_key_idx][i],
                                                        (*expected_location_values)[block_key_idx][i]);
                if (!inserted.second) {
                    continue;
                }
            }
        }
        std::unordered_map<std::string_view, const CacheLocationConstPtr *> expected_locations_by_id;
        if (expected_locations != nullptr) {
            expected_locations_by_id.reserve((*target_location_ids)[block_key_idx].size());
            for (size_t i = 0; i < (*target_location_ids)[block_key_idx].size(); ++i) {
                expected_locations_by_id.emplace((*target_location_ids)[block_key_idx][i],
                                                 &(*expected_locations)[block_key_idx][i]);
            }
        }
        const KeyType block_key = block_keys[block_key_idx];
        const CacheLocationMap &location_map = location_maps[block_key_idx];
        std::vector<MetaSearcher::LocationCASTask> location_cas_tasks;
        for (const CacheLocationMap::value_type &loc_kv : location_map) {
            if (!loc_kv.second) {
                continue;
            }
            const CacheLocation &location = *loc_kv.second;
            if (!trim && (location.status() == CLS_DELETING) != replay_deleting) {
                continue;
            }
            if (target_location_ids != nullptr && target_ids.find(location.id()) == target_ids.end()) {
                continue;
            }
            if (replay_deleting ? !CanReplayDelete(location, replay_backends, reservation)
                                : ShouldDeferDelete(location, deferred_by_storage, trim, reservation)) {
                if (trim) {
                    admission_result.result = MakeErrorResult(EC_ERROR, "Storage not ready for trim");
                    return admission_result;
                }
                // Reclaim/GC can retry without hiding readable data.
                ++deferred_locations;
                continue;
            }
            std::string expected_location_value;
            CacheLocationConstPtr expected_location;
            if (trim_batch) {
                expected_location = loc_kv.second;
            } else if (expected_locations != nullptr) {
                const auto expected = expected_locations_by_id.find(location.id());
                if (expected == expected_locations_by_id.end() ||
                    !MatchesDeleteExpectation(reservation, location, *expected->second, /*ignore_status=*/false)) {
                    continue; // stable location was refreshed after the cleanup scan
                }
                expected_location = *expected->second;
            } else if (expected_location_values != nullptr) {
                const std::unordered_map<std::string, std::string>::const_iterator expected =
                    expected_values_by_location.find(location.id());
                if (expected == expected_values_by_location.end() ||
                    !MatchesDeleteExpectation(reservation, location, expected->second)) {
                    continue; // stable location was refreshed after the cleanup scan
                }
                expected_location_value = expected->second;
            }
            if (!metadata_only && !indexer->CanSyncBeforeRelease() && !IsEventReportStorageType(location.type())) {
                admission_result.result = MakeErrorResult(EC_ERROR, "Cannot persist deletion before physical release");
                return admission_result;
            }
            location_cas_tasks.push_back({location.id(),
                                          location.status(),
                                          CacheLocationStatus::CLS_DELETING,
                                          std::move(expected_location_value),
                                          std::move(expected_location)});
        }
        if (location_cas_tasks.empty()) {
            continue;
        }
        batch_cas_block_keys.push_back(block_key);
        batch_cas_tasks.emplace_back(std::move(location_cas_tasks));
        if (!migration_cleanup_task_ids.empty()) {
            cleanup_task_ids.push_back(migration_cleanup_task_ids[block_key_idx]);
        }
        if (expected_location_values) {
            batch_snapshots.push_back(&location_map);
        }
    }
    size_t fenced_locations = 0;
    if (!trim) {
        fenced_locations = FilterCopyFencedDeletes(
                               instance_id, batch_cas_block_keys, batch_cas_tasks, cleanup_task_ids, &batch_snapshots)
                               .first;
    }
    if (deferred_locations > 0) {
        if (replay_deleting) {
            Deletes().resources->RecordRetained("replay_backend_unavailable", deferred_locations);
        }
        KVCM_INTERVAL_LOG_WARN(10,
                               "location delete deferred by storage, instance[%s] deferred_locations[%zu] "
                               "admitted_blocks[%zu]",
                               instance_id.c_str(),
                               deferred_locations,
                               batch_cas_tasks.size());
    }
    if (fenced_locations > 0) {
        KVCM_INTERVAL_LOG_WARN(10,
                               "location delete fenced by active copy, instance[%s] fenced_locations[%zu] "
                               "admitted_blocks[%zu]",
                               instance_id.c_str(),
                               fenced_locations,
                               batch_cas_tasks.size());
    }
    if (batch_cas_block_keys.empty()) {
        return admission_result;
    }
    auto &lease = admission_result.lease;
    lease = std::make_unique<ActiveDeleteTracker::Lease>(active_deletes_, instance_id);
    const auto conflicts =
        lease->Acquire(batch_cas_block_keys, batch_cas_tasks, batch_snapshots.empty() ? nullptr : &batch_snapshots);
    if (conflicts) {
        Deletes().resources->RecordRetained("delete_in_progress", conflicts);
        if (trim) {
            admission_result.skipped = true;
            KVCM_INTERVAL_LOG_WARN(10,
                                   "Trim skipped active deletes, instance[%s] keys[%zu] conflicts[%zu]",
                                   instance_id.c_str(),
                                   block_keys.size(),
                                   conflicts);
        }
        if (batch_cas_block_keys.empty()) {
            return admission_result;
        }
    }
    if (!TaskEpochIsCurrent() ||
        (generation && (!Deletes().Accepting(*generation) || meta_manager_->GetMetaIndexer(instance_id) != indexer))) {
        admission_result.result = MakeErrorResult(EC_SERVICE_NOT_LEADER, "Delete owner changed before CAS");
        return admission_result;
    }
    if (free_busy && !free_busy->Active()) {
        admission_result.result = MakeErrorResult(EC_ERROR, "Delete cancelled before metadata admission.");
        return admission_result;
    }

    std::vector<std::vector<ErrorCode>> batch_results;
    ErrorCode update_ec =
        meta_searcher.BatchCASLocationStatus(request_context.get(),
                                             batch_cas_block_keys,
                                             batch_cas_tasks,
                                             batch_results,
                                             authoritative_read,
                                             trim_batch ? LocationDeleteCheck::kTrim : LocationDeleteCheck::kAdmission);
    if (update_ec != ErrorCode::EC_OK) {
        KVCM_LOG_DEBUG("Location status BatchCASLocationStatus not ok, ec: %d", update_ec);
    }

    std::string error_message;
    if (!FillActualTask(batch_cas_block_keys,
                        batch_cas_tasks,
                        batch_results,
                        admission_result.actual_task,
                        error_message,
                        batch_snapshots,
                        trim_batch != nullptr || expected_locations != nullptr)) {
        admission_result.result = MakeErrorResult(
            ErrorCode::EC_ERROR, StringUtil::FormatString("FillActualTask error: %s", error_message.c_str()));
        return admission_result;
    }
    lease->RetainSuccessful(batch_results);
    if (admission_result.actual_task.block_keys.empty()) {
        if (update_ec != ErrorCode::EC_OK) {
            admission_result.result = MakeErrorResult(
                update_ec,
                StringUtil::FormatString("Failed to admit location delete metadata update, instance[%s]",
                                         instance_id.c_str()));
        }
        return admission_result;
    }

    const auto &actual = admission_result.actual_task;
    if (!deferred_rollback_indexer && !indexer->Sync(actual.block_keys)) {
        if (replay_deleting) {
            size_t affected = 0;
            for (const auto &ids : actual.location_ids) {
                affected += ids.size();
            }
            Deletes().resources->RecordRetained("replay_sync_failed", affected);
        }
        admission_result.result =
            MakeErrorResult(ErrorCode::EC_ERROR,
                            StringUtil::FormatString("Sync failed or timed out for location delete, instance[%s]",
                                                     instance_id.c_str()));
        return admission_result;
    }

    if (trim_batch && update_ec != EC_OK) {
        admission_result.result = MakeErrorResult(update_ec, "Trim could not confirm all location status updates");
    }
    admission_result.indexer = std::move(indexer);
    admission_result.needs_physical_delete = true;
    return admission_result;
}

void SchedulePlanExecutor::RunDeleteAdmission(const std::shared_ptr<PromiseCompletion> &completion,
                                              std::chrono::microseconds delay,
                                              const std::function<LocationDelAdmissionResult()> &prepare,
                                              ScheduleTaskClass task_class) {
    EpochScope lease(*this);
    if (!TaskEpochIsCurrent()) {
        completion->Complete(EC_ERROR, "primary authority revoked before delete admission");
        return;
    }

    try {
        auto admission_result = prepare();
        completion->lease = std::move(admission_result.lease);
        completion->skipped = admission_result.skipped;
        if (!admission_result.needs_physical_delete) {
            completion->Complete(std::move(admission_result.result));
            return;
        }

        KVCM_LOG_DEBUG("Location statuses updated, submitting task to worker pool with delay: %lld microseconds",
                       static_cast<long long>(delay.count()));
        auto actual_task = std::move(admission_result.actual_task);
        auto indexer = std::move(admission_result.indexer);
        auto finish = [completion, admission = std::move(admission_result.result)](PlanExecuteResult done) {
            if (done.status == EC_OK && admission.status != EC_OK) {
                done.status = admission.status;
                done.error_message = admission.error_message;
                done.error_logged = admission.error_logged;
            }
            completion->Complete(std::move(done));
        };
        const auto task_generation = actual_task.generation;
        auto execute_task = [this,
                             completion,
                             actual_task = std::move(actual_task),
                             indexer = std::move(indexer),
                             finish = std::move(finish)]() {
            try {
                if (actual_task.free_busy) {
                    RunReclaimDeleteTask(actual_task, indexer, finish);
                } else {
                    finish(DoLocationDelTask(actual_task, indexer));
                }
            } catch (const std::exception &e) {
                completion->Complete(ErrorCode::EC_ERROR,
                                     StringUtil::FormatString("location delete task threw exception: %s", e.what()));
            } catch (...) {
                completion->Complete(ErrorCode::EC_ERROR, "location delete task threw unknown exception");
            }
        };
        auto cancel_task = [this, completion, task_generation]() {
            const bool leader_changed = !stop_ && task_generation && !delete_admission_->Accepting(*task_generation);
            completion->Complete(leader_changed ? EC_SERVICE_NOT_LEADER : ErrorCode::EC_ERROR,
                                 leader_changed ? "Delete task cancelled after leader change."
                                                : "SchedulePlanExecutor stopped before physical delete.");
        };
        if (!SubmitRaw(execute_task, delay, cancel_task, task_class, task_generation)) {
            const bool leader_changed = !stop_ && task_generation && !delete_admission_->Accepting(*task_generation);
            completion->Complete(leader_changed ? EC_SERVICE_NOT_LEADER : ErrorCode::EC_ERROR,
                                 leader_changed ? "Delete owner changed before submit."
                                                : "submit physical delete task failed");
        }
    } catch (const std::exception &e) {
        completion->Complete(ErrorCode::EC_ERROR,
                             StringUtil::FormatString("location delete admission threw exception: %s", e.what()));
    } catch (...) {
        completion->Complete(ErrorCode::EC_ERROR, "location delete admission threw unknown exception");
    }
}

bool SchedulePlanExecutor::SubmitWriteRollback(uint64_t primary_epoch,
                                               const std::shared_ptr<MetaIndexer> &indexer,
                                               const CacheLocationDelRequest &request,
                                               std::function<void()> cleanup) {
    EpochScope scope(*this, primary_epoch);
    const auto generation = Deletes().Generation();
    if (!TaskEpochIsCurrent() || !Deletes().Accepting(generation) || !indexer ||
        request.block_keys.size() != request.location_ids.size()) {
        return false;
    }
    auto admission = std::make_shared<LocationDelAdmissionResult>();
    if (!request.block_keys.empty()) {
        *admission = PrepareDeleteTaskImpl(
            request.instance_id, request.block_keys, &request.location_ids, nullptr, {}, generation, indexer.get());
        if (admission->result.status != EC_OK) {
            KVCM_LOG_WARN("write rollback admission failed: %s", admission->result.error_message.c_str());
        }
    }
    return SubmitRaw(
        [this, admission, indexer, generation, instance_id = request.instance_id, cleanup = std::move(cleanup)] {
            const auto still_current = [&] {
                return TaskEpochIsCurrent() && Deletes().Accepting(generation) &&
                       meta_manager_->GetMetaIndexer(instance_id) == indexer;
            };
            if (!still_current()) {
                return;
            }
            if (admission->needs_physical_delete) {
                const auto &task = admission->actual_task;
                if (!indexer->CanSyncBeforeRelease() || !indexer->Sync(task.block_keys)) {
                    KVCM_LOG_WARN("write rollback sync failed, retaining URIs, instance[%s]", task.instance_id.c_str());
                } else if (still_current()) {
                    const auto result = DoLocationDelTask(task, indexer);
                    if (result.status != EC_OK && !result.error_logged) {
                        KVCM_LOG_WARN("write rollback failed, instance[%s]: %s",
                                      task.instance_id.c_str(),
                                      result.error_message.c_str());
                    }
                }
            }
            if (still_current()) {
                cleanup();
            }
        },
        std::chrono::microseconds::zero(),
        {},
        ScheduleTaskClass::kSystem,
        generation);
}

std::future<PlanExecuteResult> SchedulePlanExecutor::Submit(const CacheLocationDelRequest &task) {
    return SubmitLocationDelete(task, ScheduleTaskClass::kSystem);
}

std::future<PlanExecuteResult> SchedulePlanExecutor::SubmitLocationDelete(const CacheLocationDelRequest &task,
                                                                          ScheduleTaskClass task_class,
                                                                          const TrimBatch *trim_batch) {
    KVCM_LOG_DEBUG("Submitting location delete task for instance_id: %s, block_keys count: %zu",
                   task.instance_id.c_str(),
                   task.block_keys.size());

    auto promise = std::make_shared<std::promise<PlanExecuteResult>>();
    auto future = promise->get_future();
    auto completion = std::make_shared<PromiseCompletion>(promise, nullptr, task.reservation);
    RunDeleteAdmission(
        completion,
        task.delay,
        [this, &task, trim_batch]() { return PrepareDeleteTask(task, trim_batch); },
        task_class);
    return future;
}

ErrorCode SchedulePlanExecutor::SubmitTrimPage(RequestContext *ctx,
                                               const CacheMetaDelRequest &page,
                                               const std::shared_ptr<MetaIndexer> &indexer,
                                               uint64_t generation,
                                               const std::function<bool(std::future<PlanExecuteResult>)> &on_submit,
                                               ReclaimScale scale,
                                               bool adaptive) {
    EpochScope lease(*this);
    if (!TaskEpochIsCurrent() || !Deletes().Accepting(generation)) {
        return EC_SERVICE_NOT_LEADER;
    }
    MetaSearcher searcher(indexer);
    CacheLocationMapVector maps;
    auto ec = searcher.BatchGetLocation(ctx, page.block_keys, {}, maps);
    if (ec != EC_OK || maps.size() != page.block_keys.size()) {
        return ec == EC_OK ? EC_ERROR : ec;
    }

    ReclaimDeleteLocations targets;
    std::vector<DeleteTargetCost> costs;
    DeleteDemand page_cost;
    page_cost.adaptive = adaptive;
    for (size_t i = 0; i < maps.size(); ++i) {
        for (const auto &[id, loc] : maps[i]) {
            if (loc) {
                auto cost = Deletes().Describe(*loc, page.instance_id.size(), DeleteSource::Trim, {}, page_cost);
                page_cost.Add(cost);
                costs.push_back(std::move(cost));
                targets.emplace_back(page.block_keys[i], loc);
            }
        }
    }
    maps.clear();

    for (size_t begin = 0; begin < targets.size();) {
        CacheLocationDelRequest batch{page.instance_id, {}, {}, page.delay};
        size_t end = begin;
        auto status = Deletes().ReserveTrim(costs, begin, generation, end, batch.reservation, scale, adaptive);
        if (status != DeleteAdmission::TrimResult::Accepted) {
            KVCM_LOG_WARN("Trim admission stopped instance[%s] key[%ld] location[%s] reason[%s]",
                          page.instance_id.c_str(),
                          targets[begin].first,
                          targets[begin].second->id().c_str(),
                          status == DeleteAdmission::TrimResult::TooLarge ? "location exceeds limit" : "cancelled");
            return EC_ERROR;
        }
        batch.free_busy = batch.reservation->protocol;
        TrimBatch snapshot{indexer, {}};
        for (; begin < end; ++begin) {
            auto &[key, loc] = targets[begin];
            if (batch.block_keys.empty() || batch.block_keys.back() != key) {
                batch.block_keys.push_back(key);
                batch.location_ids.emplace_back();
                snapshot.locations.emplace_back();
            }
            batch.location_ids.back().push_back(loc->id());
            snapshot.locations.back().emplace(batch.location_ids.back().back(), std::move(loc));
        }
        if (!on_submit(SubmitLocationDelete(batch, ScheduleTaskClass::kSystem, &snapshot))) {
            return EC_ERROR;
        }
    }
    return EC_OK;
}

AsyncDeleteSubmitResult SchedulePlanExecutor::SubmitAsync(const CacheMetaDelRequest &task) {
    KVCM_LOG_DEBUG("Submitting async meta delete task for instance_id: %s, block_keys count: %zu",
                   task.instance_id.c_str(),
                   task.block_keys.size());
    const auto generation = Deletes().Generation();
    if (!Deletes().Accepting(generation)) {
        return {};
    }
    return SubmitDeleteTaskAsync(
        task.delay,
        [this, task, generation]() { return PrepareDeleteTask(task, generation); },
        {},
        ScheduleTaskClass::kReclaim,
        generation);
}

AsyncDeleteSubmitResult SchedulePlanExecutor::SubmitAsync(const CacheLocationDelRequest &task,
                                                          ScheduleTaskClass admission_class) {
    KVCM_LOG_DEBUG("Submitting async location delete task for instance_id: %s, block_keys count: %zu",
                   task.instance_id.c_str(),
                   task.block_keys.size());

    const auto generation = task.reservation ? std::optional(task.reservation->generation) : task.generation;
    return SubmitDeleteTaskAsync(
        task.delay, [this, task]() { return PrepareDeleteTask(task); }, task.reservation, admission_class, generation);
}

AsyncDeleteSubmitResult SchedulePlanExecutor::SubmitAsync(const EventReportMetadataDelRequest &task) {
    if (task.instance_id.empty() || task.block_keys.empty() || task.block_keys.size() != task.targets.size()) {
        return {};
    }
    std::set<int64_t> unique_block_keys;
    if (!std::all_of(task.block_keys.begin(), task.block_keys.end(), [&](int64_t block_key) {
            return unique_block_keys.insert(block_key).second;
        })) {
        return {};
    }
    for (const auto &targets : task.targets) {
        if (targets.empty()) {
            return {};
        }
        std::set<std::string> unique_location_ids;
        for (const auto &target : targets) {
            if (target.location_id.empty() || target.expected_location_value.empty() ||
                target.backend_unique_name.empty() || target.expected_backend.expired() ||
                !IsEventReportStorageType(target.storage_type) ||
                target.cleanup_token.reporter_key.instance_id != task.instance_id ||
                target.cleanup_token.reporter_key.host_ip_port.empty() ||
                !unique_location_ids.insert(target.location_id).second) {
                return {};
            }
        }
    }

    auto promise = std::make_shared<std::promise<PlanExecuteResult>>();
    auto future = promise->get_future();
    auto ready = std::make_shared<std::atomic<bool>>(false);
    auto completion = std::make_shared<PromiseCompletion>(promise, ready, task.reservation);
    auto execute_task = [this, completion, task]() {
        try {
            if (task.reservation && !task.reservation->Active()) {
                completion->Complete(EC_ERROR, "GC metadata delete cancelled before admission.");
                return;
            }
            completion->Complete(DoEventReportMetadataDelTask(task));
        } catch (const std::exception &e) {
            completion->Complete(EC_ERROR,
                                 StringUtil::FormatString("EventReport metadata delete threw exception: %s", e.what()));
        } catch (...) {
            completion->Complete(EC_ERROR, "EventReport metadata delete threw unknown exception");
        }
    };
    auto cancel_task = [completion]() {
        completion->Complete(EC_ERROR, "SchedulePlanExecutor stopped before EventReport metadata delete.");
    };
    const auto generation = task.reservation ? std::optional(task.reservation->generation) : std::nullopt;
    if (!SubmitRaw(
            execute_task, std::chrono::microseconds::zero(), cancel_task, ScheduleTaskClass::kReclaim, generation)) {
        return {};
    }
    return AsyncDeleteSubmitResult{true, std::move(future), std::move(ready)};
}

PlanExecuteResult SchedulePlanExecutor::DoEventReportMetadataDelTask(const EventReportMetadataDelRequest &task) {
    auto indexer = meta_manager_ ? meta_manager_->GetMetaIndexer(task.instance_id) : nullptr;
    if (!indexer) {
        return MakeErrorResult(EC_NOENT,
                               StringUtil::FormatString("MetaIndexer %s not found", task.instance_id.c_str()));
    }
    MetaSearcher meta_searcher(indexer);
    size_t completed_targets = 0;
    size_t hard_error_targets = 0;
    const auto record_delete_result = [this](EventReportBackend::MaintenanceCleanupReason reason,
                                             const char *status) noexcept {
        if (!metrics_registry_) {
            return;
        }
        try {
            metrics_registry_->GetCounter(
                "cache_gc.event_report_delete_location_count",
                MetricsTags{{"reason", EventReportCleanupReasonName(reason)}, {"status", status}}) += 1;
        } catch (const std::exception &e) {
            KVCM_LOG_ERROR("record EventReport metadata delete metric failed: %s", e.what());
        } catch (...) {
            KVCM_LOG_ERROR("record EventReport metadata delete metric failed with unknown exception");
        }
    };

    for (size_t key_index = 0; key_index < task.block_keys.size(); ++key_index) {
        const auto &targets = task.targets[key_index];
        using LeaseKey = std::tuple<std::string, std::string, uint64_t, int, std::string, uint64_t>;
        std::map<std::string, std::shared_ptr<EventReportBackend>> cleanup_backends;
        std::map<LeaseKey, std::pair<std::shared_ptr<EventReportBackend>, EventReportBackend::MaintenanceCleanupToken>>
            cleanup_tokens;
        bool key_stale = false;
        bool key_busy = false;
        for (const auto &target : targets) {
            if (!IsEventReportStorageType(target.storage_type) ||
                target.cleanup_token.reporter_key.instance_id != task.instance_id) {
                key_stale = true;
                break;
            }
            auto expected_backend = target.expected_backend.lock();
            auto current_backend = data_storage_manager_
                                       ? std::dynamic_pointer_cast<EventReportBackend>(
                                             data_storage_manager_->GetDataStorageBackend(target.backend_unique_name))
                                       : nullptr;
            if (!expected_backend || !current_backend || current_backend.get() != expected_backend.get() ||
                current_backend->GetStorageConfig().global_unique_name() != target.backend_unique_name ||
                current_backend->GetStorageType() != target.storage_type) {
                key_stale = true;
                break;
            }
            if (!current_backend->Available()) {
                key_busy = true;
                break;
            }
            const auto [backend_it, backend_inserted] =
                cleanup_backends.emplace(target.backend_unique_name, current_backend);
            if (!backend_inserted && backend_it->second.get() != current_backend.get()) {
                key_stale = true;
                break;
            }
            const auto &token = target.cleanup_token;
            CacheLocation expected_location;
            std::string reporter_medium;
            std::string reporter_host;
            if (!expected_location.FromJsonString(target.expected_location_value) ||
                expected_location.id() != target.location_id || expected_location.type() != target.storage_type ||
                expected_location.status() != CLS_SERVING ||
                !current_backend->ParseLocationId(target.location_id, reporter_medium, reporter_host) ||
                reporter_host != token.reporter_key.host_ip_port) {
                key_stale = true;
                break;
            }
            cleanup_tokens.emplace(LeaseKey{target.backend_unique_name,
                                            token.reporter_key.host_ip_port,
                                            token.lifecycle_generation,
                                            static_cast<int>(token.reason),
                                            token.committed_version,
                                            token.snapshot_attempt_epoch},
                                   std::make_pair(std::move(current_backend), token));
        }

        std::vector<EventReportBackend::MaintenanceBackendLease> backend_leases;
        if (!key_stale && !key_busy) {
            backend_leases.reserve(cleanup_backends.size());
            for (const auto &[_, backend] : cleanup_backends) {
                EventReportBackend::MaintenanceBackendLease lease;
                if (backend->AcquireMaintenanceBackendLease(lease) !=
                    EventReportBackend::CleanupLeaseAcquireResult::kAcquired) {
                    key_busy = true;
                    break;
                }
                backend_leases.push_back(std::move(lease));
            }
        }

        std::vector<EventReportBackend::LifecycleMutationLease> leases;
        if (!key_stale && !key_busy) {
            leases.reserve(cleanup_tokens.size());
            for (const auto &[_, backend_and_token] : cleanup_tokens) {
                EventReportBackend::LifecycleMutationLease lease;
                const auto lease_result =
                    backend_and_token.first->AcquireMaintenanceCleanupLease(backend_and_token.second, lease);
                if (lease_result == EventReportBackend::CleanupLeaseAcquireResult::kBusy) {
                    key_busy = true;
                    break;
                }
                if (lease_result == EventReportBackend::CleanupLeaseAcquireResult::kStale) {
                    key_stale = true;
                    break;
                }
                leases.push_back(std::move(lease));
            }
        }

        if (key_stale || key_busy) {
            const char *status = key_stale ? "mismatch" : "error";
            for (const auto &target : targets) {
                record_delete_result(target.cleanup_token.reason, status);
            }
            if (key_stale) {
                completed_targets += targets.size();
            } else {
                hard_error_targets += targets.size();
            }
            continue;
        }

        LocationIdsPerKey location_ids(1);
        std::vector<std::vector<std::string>> expected_values(1);
        location_ids.front().reserve(targets.size());
        expected_values.front().reserve(targets.size());
        for (const auto &target : targets) {
            location_ids.front().push_back(target.location_id);
            expected_values.front().push_back(target.expected_location_value);
        }
        std::vector<std::vector<ErrorCode>> per_location_ec;
        RequestContext context("event_report_metadata_delete");
        if (!TaskEpochIsCurrent()) {
            return MakeErrorResult(EC_ERROR, "primary authority revoked before metadata deletion");
        }
        const ErrorCode ec = meta_searcher.BatchDeleteLocations(&context,
                                                                {task.block_keys[key_index]},
                                                                location_ids,
                                                                per_location_ec,
                                                                expected_values,
                                                                /*adjust_storage_usage=*/true,
                                                                /*adjust_reclaimed_key_count=*/true,
                                                                /*maintenance_no_touch=*/true,
                                                                /*force_delete_on_noent=*/false);
        if (per_location_ec.size() != 1 || per_location_ec.front().size() != targets.size()) {
            hard_error_targets += targets.size();
            for (const auto &target : targets) {
                record_delete_result(target.cleanup_token.reason, "error");
            }
            continue;
        }
        for (size_t target_index = 0; target_index < targets.size(); ++target_index) {
            const ErrorCode target_ec = per_location_ec.front()[target_index];
            const bool hard_error = target_ec != EC_OK && target_ec != EC_NOENT && target_ec != EC_MISMATCH;
            hard_error_targets += static_cast<size_t>(hard_error);
            completed_targets += static_cast<size_t>(!hard_error);
            const char *status = target_ec == EC_OK         ? "deleted"
                                 : target_ec == EC_NOENT    ? "noent"
                                 : target_ec == EC_MISMATCH ? "mismatch"
                                                            : "error";
            record_delete_result(targets[target_index].cleanup_token.reason, status);
        }
        if (ec != EC_OK && ec != EC_PARTIAL_OK &&
            std::none_of(per_location_ec.front().begin(), per_location_ec.front().end(), [](ErrorCode target_ec) {
                return target_ec != EC_OK && target_ec != EC_NOENT && target_ec != EC_MISMATCH;
            })) {
            // A malformed aggregate result must not be hidden by otherwise
            // successful per-target values.
            ++hard_error_targets;
        }
    }

    if (hard_error_targets == 0) {
        return PlanExecuteResult{EC_OK, ""};
    }
    return MakeErrorResult(
        completed_targets == 0 ? EC_ERROR : EC_PARTIAL_OK,
        StringUtil::FormatString("EventReport metadata delete hard failures: %zu", hard_error_targets));
}

AsyncDeleteSubmitResult SchedulePlanExecutor::SubmitDeleteTaskAsync(std::chrono::microseconds delay,
                                                                    std::function<LocationDelAdmissionResult()> prepare,
                                                                    std::shared_ptr<DeleteReservation> reservation,
                                                                    ScheduleTaskClass admission_class,
                                                                    std::optional<uint64_t> generation) {
    auto promise = std::make_shared<std::promise<PlanExecuteResult>>();
    auto future = promise->get_future();
    auto ready = std::make_shared<std::atomic<bool>>(false);
    auto completion = std::make_shared<PromiseCompletion>(promise, ready, reservation);
    // 队列下标即优先级，kReclaim 高于 kSystem。准入若与回收同队会被回收压住，
    // 因此调用方可指定准入类别；trim 仍固定 kSystem。
    const auto task_class =
        reservation && reservation->source == DeleteSource::Trim ? ScheduleTaskClass::kSystem : admission_class;
    auto admission_task = [this, completion, delay, task_class, prepare = std::move(prepare)]() {
        RunDeleteAdmission(completion, delay, prepare, task_class);
    };
    auto cancel_task = [this, completion, generation]() {
        const bool leader_changed = !stop_ && generation && !delete_admission_->Accepting(*generation);
        completion->Complete(leader_changed ? EC_SERVICE_NOT_LEADER : ErrorCode::EC_ERROR,
                             leader_changed ? "Delete admission cancelled after leader change."
                                            : "SchedulePlanExecutor stopped before delete admission.");
    };
    if (!SubmitRaw(admission_task, std::chrono::microseconds::zero(), cancel_task, task_class, generation)) {
        return AsyncDeleteSubmitResult{};
    }
    return AsyncDeleteSubmitResult{true, std::move(future), std::move(ready)};
}

bool SchedulePlanExecutor::SubmitNonBlocking(const CacheMetaDelRequest &req, ScheduleTaskClass task_class) {
    const auto generation = Deletes().Generation();
    return Deletes().Accepting(generation) &&
           SubmitRaw(
               [this, req, task_class, generation]() {
                   SubmitMetaDelete(
                       req, task_class, meta_manager_->GetMetaIndexer(req.instance_id), generation, /*reject_fenced=*/false);
               },
               std::chrono::microseconds{0},
               {},
               task_class,
               generation);
}

bool SchedulePlanExecutor::SubmitNonBlocking(const CacheLocationDelRequest &req, ScheduleTaskClass task_class) {
    const auto generation = req.reservation ? std::optional(req.reservation->generation) : req.generation;
    return SubmitRaw([this, req, task_class]() { SubmitLocationDelete(req, task_class); },
                     std::chrono::microseconds{0},
                     {},
                     task_class,
                     generation);
}

bool SchedulePlanExecutor::SubmitTask(std::function<void()> task, std::chrono::microseconds delay) {
    return SubmitTask(ScheduleTaskClass::kSystem, std::move(task), delay);
}

bool SchedulePlanExecutor::SubmitTask(ScheduleTaskClass task_class,
                                      std::function<void()> task,
                                      std::chrono::microseconds delay,
                                      std::function<void()> cancel_task) {
    if (!task) {
        return false;
    }
    return SubmitRaw(std::move(task), delay, std::move(cancel_task), task_class);
}

bool SchedulePlanExecutor::SubmitGenerationScopedTask(ScheduleTaskClass task_class,
                                                      uint64_t generation,
                                                      std::function<void()> task,
                                                      std::chrono::microseconds delay,
                                                      std::function<void()> cancel_task) {
    if (!task) {
        return false;
    }
    return SubmitRaw(std::move(task), delay, std::move(cancel_task), task_class, generation);
}

PlanExecuteResult SchedulePlanExecutor::DoCopyTask(const CacheLocationCopyRequest &task) {
    if (!TaskEpochIsCurrent()) {
        return MakeErrorResult(EC_ERROR, "primary authority revoked before copy");
    }
    PlanExecuteResult result{EC_OK, ""};

    if (task.src_uris.size() != task.dst_uris.size()) {
        return MakeErrorResult(EC_BADARGS,
                               StringUtil::FormatString("src_uris size %zu != dst_uris size %zu",
                                                        task.src_uris.size(),
                                                        task.dst_uris.size()));
    }
    if (task.src_uris.empty()) {
        return result;
    }

    auto request_context = std::make_shared<RequestContext>("location_copy_task_trace");
    std::vector<ErrorCode> copy_results =
        data_storage_manager_->Copy(request_context.get(), task.exec_storage_name, task.src_uris, task.dst_uris);

    // 后端必须为每个输入 URI 返回一个结果（接口 postcondition）。短返回意味着部分 spec 的
    // 复制状态不可知——整体判为失败,防止 MigrationManager promote 不完整的目标 location。
    if (copy_results.size() != task.src_uris.size()) {
        return PlanExecuteResult{.status = EC_ERROR,
                                 .error_message = "Copy returned an invalid result count",
                                 .terminal = false,
                                 .safe_to_reuse_dst = false};
    }

    for (size_t i = 0; i < copy_results.size(); ++i) {
        if (copy_results[i] != ErrorCode::EC_OK) {
            result.status = ErrorCode::EC_PARTIAL_OK;
            if (result.error_message.empty()) {
                result.error_message = StringUtil::FormatString("copy_failed:%d", copy_results[i]);
            }
            // ErrorCode alone is not a proof that a remote writer drained.
            result.terminal = false;
            result.safe_to_reuse_dst = false;
            KVCM_LOG_WARN("Failed to copy kvcache via storage %s, block_key: %ld, src: %s, dst: %s, ec: %d",
                          task.exec_storage_name.c_str(),
                          task.block_key,
                          i < task.src_uris.size() ? task.src_uris[i].ToUriString().c_str() : "",
                          i < task.dst_uris.size() ? task.dst_uris[i].ToUriString().c_str() : "",
                          copy_results[i]);
        }
    }
    KVCM_LOG_DEBUG("DoCopyTask completed for instance_id: %s, block_key: %ld, status: %d",
                   task.instance_id.c_str(),
                   task.block_key,
                   result.status);
    return result;
}

std::future<PlanExecuteResult> SchedulePlanExecutor::Submit(const CacheLocationCopyRequest &task) {
    KVCM_LOG_DEBUG("Submitting copy task for instance_id: %s, block_key: %ld, uris: %zu",
                   task.instance_id.c_str(),
                   task.block_key,
                   task.src_uris.size());

    auto promise = std::make_shared<std::promise<PlanExecuteResult>>();
    auto future = promise->get_future();
    auto completion = std::make_shared<PromiseCompletion>(std::move(promise), task.on_ready);

    if (stop_) {
        completion->Complete(EC_ERROR, "SchedulePlanExecutor stopped.");
        return future;
    }

    // copy 任务是 URI 级（URI 已由 MigrationManager 解析/预分配），无需 meta 解析，直接异步执行。
    auto copy_task = task;
    copy_task.on_ready = {};
    auto execute_task = [this, completion, task = std::move(copy_task)]() {
        completion->Complete(DoCopyTask(task));
    };
    auto cancel_task = [completion]() {
        completion->Complete(EC_ERROR, "SchedulePlanExecutor stopped before copy task execution.");
    };
    if (!SubmitRaw(std::move(execute_task), task.delay, std::move(cancel_task), ScheduleTaskClass::kMigrationContinuation)) {
        completion->Complete(EC_ERROR, "submit copy task failed");
    }
    return future;
}

std::vector<std::future<PlanExecuteResult>> SchedulePlanExecutor::SubmitCopyBatch(
    const std::vector<CacheLocationCopyRequest> &tasks, size_t max_uris, uint64_t max_bytes) {
    std::vector<std::future<PlanExecuteResult>> futures(tasks.size());
    if (tasks.size() <= 1 || max_uris == 0 || max_bytes == 0) {
        for (size_t i = 0; i < tasks.size(); ++i)
            futures[i] = Submit(tasks[i]);
        return futures;
    }
    struct Member {
        size_t begin;
        size_t count;
        int64_t block_key;
        std::shared_ptr<PromiseCompletion> completion;
    };
    for (size_t i = 0; i < tasks.size();) {
        const auto &first = tasks[i];
        if (first.src_uris.empty() || first.src_uris.size() != first.dst_uris.size() ||
            first.src_uris.size() > max_uris || first.total_bytes == 0 || first.total_bytes > max_bytes) {
            futures[i] = Submit(first);
            ++i;
            continue;
        }
        CacheLocationCopyRequest batch = first;
        std::vector<Member> members;
        uint64_t bytes = 0;
        batch.src_uris.clear();
        batch.dst_uris.clear();
        batch.on_ready = {};
        for (; i < tasks.size(); ++i) {
            const auto &task = tasks[i];
            if (task.instance_id != first.instance_id || task.exec_storage_name != first.exec_storage_name ||
                task.delay != first.delay || task.src_uris.empty() || task.total_bytes == 0 ||
                task.src_uris.size() != task.dst_uris.size() ||
                task.src_uris.size() > max_uris - batch.src_uris.size() || task.total_bytes > max_bytes - bytes)
                break;
            auto promise = std::make_shared<std::promise<PlanExecuteResult>>();
            futures[i] = promise->get_future();
            auto completion = std::make_shared<PromiseCompletion>(std::move(promise), task.on_ready);
            members.push_back({batch.src_uris.size(), task.src_uris.size(), task.block_key, std::move(completion)});
            batch.src_uris.insert(batch.src_uris.end(), task.src_uris.begin(), task.src_uris.end());
            batch.dst_uris.insert(batch.dst_uris.end(), task.dst_uris.begin(), task.dst_uris.end());
            bytes += task.total_bytes;
        }
        auto cancel = [members]() {
            for (const auto &member : members) {
                member.completion->Complete(EC_ERROR, "Copy batch stopped before execution");
            }
        };
        auto execute = [this, batch, members, bytes]() {
            // Preserve unconfirmed outcomes rather than manufacturing drain
            // evidence. Cleanup still uses the backend allocation-lifetime guard.
            // A failed neighbour must not erase a successful member's result.
            std::vector<ErrorCode> results;
            try {
                RequestContext context("location_copy_batch");
                results =
                    data_storage_manager_->Copy(&context, batch.exec_storage_name, batch.src_uris, batch.dst_uris);
            } catch (...) {
                results.clear();
            }
            const bool cardinality_ok = results.size() == batch.src_uris.size();
            for (const auto &member : members) {
                PlanExecuteResult result{EC_OK, ""};
                if (!cardinality_ok) {
                    result.status = EC_ERROR;
                    result.error_message = "Copy batch result cardinality mismatch";
                } else {
                    for (size_t j = member.begin; j < member.begin + member.count; ++j) {
                        if (results[j] != EC_OK) {
                            result.status = EC_PARTIAL_OK;
                            if (result.error_message.empty()) {
                                result.error_message = StringUtil::FormatString("copy_failed:%d", results[j]);
                            }
                            KVCM_LOG_WARN(
                                "Copy batch item failed: instance %s storage %s block_key %ld URI index %zu "
                                "src %s dst %s ec %d",
                                batch.instance_id.c_str(),
                                batch.exec_storage_name.c_str(),
                                member.block_key,
                                j,
                                batch.src_uris[j].ToUriString().c_str(),
                                batch.dst_uris[j].ToUriString().c_str(),
                                results[j]);
                        }
                    }
                }
                if (result.status != EC_OK) {
                    result.terminal = false;
                    result.safe_to_reuse_dst = false;
                    if (result.error_message.empty())
                        result.error_message = "Copy batch member outcome unconfirmed";
                }
                member.completion->Complete(std::move(result));
            }
            KVCM_LOG_DEBUG("Copy batch completed: locations %zu, URI pairs %zu, bytes %lu",
                           members.size(),
                           batch.src_uris.size(),
                           bytes);
        };
        if (stop_ || !SubmitRaw(std::move(execute), first.delay, cancel, ScheduleTaskClass::kMigrationContinuation)) {
            cancel();
        }
    }
    return futures;
}

AsyncCopyExecuteSubmitResult SchedulePlanExecutor::SubmitAsyncCopy(const CacheLocationCopyRequest &task,
                                                                   const std::string &operation_id,
                                                                   const AsyncCopyOptions &options) {
    AsyncCopyExecuteSubmitResult result;
    auto promise = std::make_shared<std::promise<PlanExecuteResult>>();
    result.future = promise->get_future();
    auto completion = std::make_shared<PromiseCompletion>(std::move(promise), task.on_ready);
    EpochScope lease(*this);
    const auto primary_epoch = CaptureTaskEpoch();
    const auto authority = primary_epoch_guard_;
    if (!authority->IsCurrent(primary_epoch)) {
        result.submit_result.status = EC_ERROR;
        result.submit_result.operation_id = operation_id;
        result.submit_result.detail = "primary authority revoked before asynchronous copy";
        completion->Complete(EC_ERROR, result.submit_result.detail);
        return result;
    }
    if (stop_) {
        result.submit_result.status = EC_ERROR;
        result.submit_result.operation_id = operation_id;
        result.submit_result.detail = "SchedulePlanExecutor stopped";
        completion->Complete(EC_ERROR, result.submit_result.detail);
        return result;
    }
    if (task.src_uris.empty() || task.src_uris.size() != task.dst_uris.size() || operation_id.empty()) {
        result.submit_result.status = EC_BADARGS;
        result.submit_result.operation_id = operation_id;
        result.submit_result.detail = "invalid asynchronous copy request";
        completion->Complete(EC_BADARGS, result.submit_result.detail);
        return result;
    }

    auto finish = [completion, authority, primary_epoch, expected_items = task.src_uris.size()](
                      AsyncCopyBatchResult batch_result) {
        try {
            PlanExecuteResult plan_result;
            plan_result.status = batch_result.status;
            plan_result.error_message = std::move(batch_result.detail);
            plan_result.terminal = batch_result.items.size() == expected_items &&
                                   std::all_of(batch_result.items.begin(), batch_result.items.end(), [](const auto &x) {
                                       return x.terminal;
                                   });
            plan_result.safe_to_reuse_dst = batch_result.items.size() == expected_items &&
                                            std::all_of(batch_result.items.begin(),
                                                        batch_result.items.end(),
                                                        [](const auto &x) { return x.safe_to_reuse_dst; });
            if (batch_result.items.size() != expected_items) {
                plan_result.status = EC_MISMATCH;
                plan_result.terminal = false;
                plan_result.safe_to_reuse_dst = false;
                plan_result.error_message = StringUtil::FormatString(
                    "async Copy returned %zu items, expected %zu", batch_result.items.size(), expected_items);
            } else if (batch_result.status != EC_OK) {
                // Item-level success cannot override an aggregate backend
                // failure, including an unknown overall completion result.
                plan_result.status = batch_result.status;
            } else if (batch_result.AllSucceeded()) {
                plan_result.status = EC_OK;
            } else if (plan_result.terminal && plan_result.safe_to_reuse_dst) {
                plan_result.status = EC_PARTIAL_OK;
            } else {
                plan_result.status = EC_ERROR;
            }
            if (!authority->IsCurrent(primary_epoch)) {
                plan_result.status = EC_ERROR;
                plan_result.safe_to_reuse_dst = false;
                plan_result.error_message = "primary authority revoked before asynchronous copy completion";
            }
            completion->Complete(std::move(plan_result));
        } catch (...) {
            completion->Complete(PlanExecuteResult{
                .status = EC_ERROR, .error_message = {}, .terminal = false, .safe_to_reuse_dst = false});
        }
    };
    try {
        RequestContext request_context("location_async_copy_submit");
        result.submit_result = data_storage_manager_->CopyAsync(
            &request_context, task.exec_storage_name, task.src_uris, task.dst_uris,
            operation_id, options, std::move(finish));
    } catch (const std::exception &e) {
        result.submit_result = {EC_ERROR, false, true, operation_id, e.what()};
    } catch (...) {
        result.submit_result = {EC_ERROR, false, true, operation_id, "async Copy submission exception"};
    }

    if (!result.submit_result.accepted) {
        PlanExecuteResult rejected;
        rejected.status = result.submit_result.status;
        rejected.error_message = result.submit_result.detail;
        rejected.terminal = !result.submit_result.acceptance_unknown;
        rejected.safe_to_reuse_dst = !result.submit_result.acceptance_unknown;
        completion->Complete(std::move(rejected));
    }
    return result;
}

ErrorCode SchedulePlanExecutor::RequestCancelAsyncCopy(const std::string &storage_name,
                                                       const std::string &operation_id) {
    if (stop_ || !data_storage_manager_) {
        return EC_ERROR;
    }
    return data_storage_manager_->RequestCancelAsyncCopy(storage_name, operation_id);
}

} // namespace kv_cache_manager
