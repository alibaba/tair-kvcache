#include "src/master/manager/migration_manager.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <limits>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "src/master/common/env_util.h"
#include "src/master/common/logger.h"
#include "src/master/common/request_context.h"
#include "src/master/common/string_util.h"
#include "src/master/common/timestamp_util.h"
#include "src/master/config/cache_config.h"
#include "src/master/config/instance_group.h"
#include "src/master/config/instance_info.h"
#include "src/master/config/registry_manager.h"
#include "src/master/data_storage/data_storage_manager.h"
#include "src/master/data_storage/data_storage_uri.h"
#include "src/master/event/event_manager.h"
#include "src/master/event/spec_events/migration_event.h"
#include "src/master/manager/data_storage_selector.h"
#include "src/master/manager/meta_searcher.h"
#include "src/master/manager/replication_audit.h"
#include "src/master/meta/cache_location.h"
#include "src/master/meta/common.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/meta_indexer_manager.h"

namespace kv_cache_manager {

static_assert(MigrationConfig::kMinCopyHttpTimeoutWindowsPerDeadline ==
                  AsyncCopyOptions::kMinHttpTimeoutWindowsPerDeadline,
              "async Copy HTTP timeout ratio defaults must remain aligned");

namespace {
uint64_t ReadCopyBatchLimit(const char *key, const char *fallback, uint64_t default_value, uint64_t max_value) {
    const char *raw = EnvUtil::GetEnvRaw(key);
    if (raw == nullptr) {
        key = fallback;
        raw = EnvUtil::GetEnvRaw(key);
    }
    if (raw == nullptr) {
        return default_value;
    }
    const auto *end = raw + std::char_traits<char>::length(raw);
    uint64_t value = 0;
    const auto parsed = std::from_chars(raw, end, value);
    if (parsed.ec != std::errc() || parsed.ptr != end || value == 0 || value > max_value) {
        KVCM_LOG_WARN("invalid %s, using default %lu", key, static_cast<unsigned long>(default_value));
        return default_value;
    }
    return value;
}

struct AddLocationRollbackItem {
    int64_t block_key = 0;
    std::string storage_name;
    std::vector<DataStorageUri> uris;
    ErrorCode ec = EC_UNKNOWN;
    std::string location_id;
    std::uint64_t copy_task_id = 0;
};

// BatchAddLocation 失败后的补偿规则与返回契约一致，统一收敛在
// MetaSearcher::ReconcileAddLocationRollback：
// - 已知成功项走标准 Location 删除流水线，由流水线回收 usage；
// - 失败但已生成 ID 的项先幂等删除元数据并 Sync，确认无引用后才删 URI；
// - 未生成 ID 的项可直接删 URI。
// 任一元数据状态无法确认时保留 URI，避免制造悬空引用。
void RollbackAddedLocations(RequestContext *request_context,
                            const std::string &trace_id,
                            const std::string &instance_id,
                            const std::shared_ptr<MetaIndexer> &indexer,
                            const std::shared_ptr<DataStorageManager> &data_storage_manager,
                            const std::shared_ptr<SchedulePlanExecutor> &schedule_plan_executor,
                            const PrimaryEpochGuard &epoch_guard,
                            uint64_t primary_epoch,
                            const std::vector<AddLocationRollbackItem> &items) {
    MetaSearcher::AddLocationRollbackPlan plan;
    KeyVector keys;
    std::vector<MetaSearcher::AddLocationResult> add_results;
    keys.reserve(items.size());
    add_results.reserve(items.size());
    for (const auto &item : items) {
        keys.push_back(item.block_key);
        add_results.push_back({item.ec, item.location_id});
    }
    if (!epoch_guard.IsCurrent(primary_epoch)) {
        return;
    }
    if (!indexer) {
        // 无元数据访问时无法 reconcile uncertain 项，只能保留其 URI；但
        // confirmed-success 与无 ID 项的清理不依赖元数据，照常执行。
        const size_t uncertain_count = MetaSearcher::ClassifyAddLocationRollback(keys, add_results, plan);
        KVCM_LOG_WARN("[%s] rollback migration locations without meta indexer: uncertain URIs retained, instance %s, "
                      "uncertain_count %zu, key_count %zu",
                      trace_id.c_str(),
                      instance_id.c_str(),
                      uncertain_count,
                      items.size());
    } else {
        MetaSearcher meta_searcher(indexer);
        if (meta_searcher.ReconcileAddLocationRollback(request_context, keys, add_results, plan) != EC_OK) {
            KVCM_LOG_WARN("[%s] rollback migration locations reconcile failed, instance %s, key_count %zu",
                          trace_id.c_str(),
                          instance_id.c_str(),
                          items.size());
            return;
        }
    }

    if (!plan.pipeline_keys.empty()) {
        CacheLocationDelRequest known_success_request;
        known_success_request.instance_id = instance_id;
        known_success_request.block_keys = plan.pipeline_keys;
        known_success_request.location_ids.reserve(plan.pipeline_location_ids.size());
        for (const auto &location_id : plan.pipeline_location_ids) {
            known_success_request.location_ids.push_back({location_id});
        }
        // The rollback plan preserves input order for confirmed-success rows.
        known_success_request.migration_cleanup_task_ids.reserve(plan.pipeline_keys.size());
        for (const auto &item : items) {
            if (item.ec == EC_OK && !item.location_id.empty()) {
                known_success_request.migration_cleanup_task_ids.push_back(item.copy_task_id);
            }
        }
        if (!epoch_guard.IsCurrent(primary_epoch)) {
            return;
        }
        if (schedule_plan_executor) {
            known_success_request.generation = schedule_plan_executor->Deletes().Generation();
        }
        if (!schedule_plan_executor || !schedule_plan_executor->SubmitNonBlocking(
                                           known_success_request, ScheduleTaskClass::kMigrationContinuation)) {
            KVCM_LOG_WARN("[%s] rollback known successful migration locations failed to submit delete, instance %s, "
                          "key_count %zu",
                          trace_id.c_str(),
                          instance_id.c_str(),
                          known_success_request.block_keys.size());
        }
    }

    std::unordered_map<std::string, std::vector<DataStorageUri>> direct_delete_uris;
    for (const size_t index : plan.direct_delete_indices) {
        const auto &item = items[index];
        if (item.uris.empty()) {
            continue;
        }
        auto &uris = direct_delete_uris[item.storage_name];
        uris.insert(uris.end(), item.uris.begin(), item.uris.end());
    }
    if (direct_delete_uris.empty()) {
        return;
    }
    if (!data_storage_manager) {
        KVCM_LOG_WARN("[%s] rollback migration URIs failed: data storage manager missing, instance %s",
                      trace_id.c_str(),
                      instance_id.c_str());
        return;
    }
    for (const auto &[storage_name, uris] : direct_delete_uris) {
        if (!epoch_guard.IsCurrent(primary_epoch)) {
            return;
        }
        const auto delete_results = data_storage_manager->Delete(request_context, storage_name, uris, nullptr);
        if (delete_results.size() != uris.size()) {
            KVCM_LOG_WARN("[%s] rollback migration URI result count mismatch, instance %s, storage %s, expected %zu, "
                          "got %zu",
                          trace_id.c_str(),
                          instance_id.c_str(),
                          storage_name.c_str(),
                          uris.size(),
                          delete_results.size());
        }
        const std::size_t result_count = std::min(delete_results.size(), uris.size());
        for (std::size_t i = 0; i < result_count; ++i) {
            if (delete_results[i] != EC_OK && delete_results[i] != EC_NOENT) {
                KVCM_LOG_WARN("[%s] rollback migration URI failed, instance %s, storage %s, uri %s, ec %d",
                              trace_id.c_str(),
                              instance_id.c_str(),
                              storage_name.c_str(),
                              uris[i].ToUriString().c_str(),
                              delete_results[i]);
            }
        }
    }
}

std::optional<int64_t> ParsePositiveInt64(const std::string &value) {
    if (value.empty()) {
        return std::nullopt;
    }
    int64_t parsed = 0;
    const char *begin = value.data();
    const char *end = begin + value.size();
    const auto [ptr, ec] = std::from_chars(begin, end, parsed);
    if (ec != std::errc{} || ptr != end || parsed <= 0) {
        return std::nullopt;
    }
    return parsed;
}

std::optional<uint64_t> ParsePositiveUriSize(const DataStorageUri &uri) {
    if (!uri.Valid() || !uri.HasParam("size")) {
        return std::nullopt;
    }
    const std::string value = uri.GetParam("size");
    uint64_t parsed = 0;
    const char *begin = value.data();
    const char *end = begin + value.size();
    const auto [ptr, ec] = std::from_chars(begin, end, parsed);
    if (ec != std::errc{} || ptr != end || parsed == 0) {
        return std::nullopt;
    }
    return parsed;
}

std::optional<uint64_t> SumSourceUriSizes(const std::vector<LocationSpec> &specs) {
    if (specs.empty()) {
        return std::nullopt;
    }
    uint64_t total = 0;
    for (const auto &spec : specs) {
        const auto size = ParsePositiveUriSize(DataStorageUri(spec.uri()));
        if (!size.has_value() || total > std::numeric_limits<uint64_t>::max() - *size) {
            return std::nullopt;
        }
        total += *size;
    }
    return total;
}

// mark property 解析结果。target 为空表示无标记或已清；target 非空时 deadline
// 必须是合法正整数，malformed 表示缺失、非数字、越界或非正值；expired 表示已过期待清理。
struct MarkInfo {
    std::string target;
    int64_t deadline_ms = 0;
    bool malformed = false;
    bool expired = false;
};

static MarkInfo ParseMarkFromProperties(const PropertyMap &props, int64_t now_ms) {
    MarkInfo info;
    auto tit = props.find(MigrationManager::PROPERTY_TIERED_WRITE_TARGET);
    if (tit == props.end() || tit->second.empty()) {
        return info;
    }
    info.target = tit->second;
    auto dit = props.find(MigrationManager::PROPERTY_TIERED_WRITE_DEADLINE_MS);
    const auto deadline = dit == props.end() ? std::nullopt : ParsePositiveInt64(dit->second);
    if (!deadline.has_value()) {
        info.malformed = true;
        return info;
    }
    info.deadline_ms = *deadline;
    if (info.deadline_ms <= now_ms) {
        info.expired = true;
    }
    return info;
}

// 收集目标 storage 上指定 status 的 location 联合覆盖的 spec name 集合。
// 一次 O(L·S) 扫描替代旧的 per-location 全覆盖判断（O(L²·S²)）。
std::unordered_set<std::string> CollectCoveredSpecNames(const CacheLocationMap &loc_map,
                                                        const std::string &storage_name,
                                                        std::initializer_list<CacheLocationStatus> statuses) {
    std::string scratch;
    std::unordered_set<std::string> covered;
    for (const auto &[_, loc_ptr] : loc_map) {
        if (!loc_ptr || std::find(statuses.begin(), statuses.end(), loc_ptr->status()) == statuses.end()) {
            continue;
        }
        for (size_t i = 0; i < loc_ptr->SpecCount(); ++i) {
            std::string_view host;
            if ((loc_ptr->TryGetSpecHostName(i, host) ||
                 StandardUri::ExtractHostName(loc_ptr->SpecUriView(i, scratch), host)) &&
                host == storage_name) {
                covered.insert(loc_ptr->SpecName(i));
            }
        }
    }
    return covered;
}

std::vector<LocationSpec> CopySourceSpecs(const CacheLocation &location) {
    std::vector<LocationSpec> specs;
    specs.reserve(location.SpecCount());
    for (size_t i = 0; i < location.SpecCount(); ++i) {
        specs.push_back(location.CopyLocationSpec(i));
    }
    return specs;
}

std::vector<const CacheLocation *> FindLocationsOnStorage(const CacheLocationMap &loc_map,
                                                          const std::string &storage_name,
                                                          std::initializer_list<CacheLocationStatus> statuses) {
    std::string scratch;
    std::vector<const CacheLocation *> locations;
    for (const auto &[_, loc_ptr] : loc_map) {
        if (!loc_ptr || std::find(statuses.begin(), statuses.end(), loc_ptr->status()) == statuses.end()) {
            continue;
        }
        for (size_t i = 0; i < loc_ptr->SpecCount(); ++i) {
            std::string_view host;
            if ((loc_ptr->TryGetSpecHostName(i, host) ||
                 StandardUri::ExtractHostName(loc_ptr->SpecUriView(i, scratch), host)) &&
                host == storage_name) {
                locations.push_back(loc_ptr.get());
                break;
            }
        }
    }
    return locations;
}

} // namespace

// Mark 持久化属性名（block 级 property）。带 inner 前缀避免与业务属性冲突。
const std::string MigrationManager::PROPERTY_TIERED_WRITE_TARGET = "__mig_tier_target__";
const std::string MigrationManager::PROPERTY_TIERED_WRITE_DEADLINE_MS = "__mig_tier_deadline_ms__";

MigrationManager::MigrationManager(std::shared_ptr<SchedulePlanExecutor> schedule_plan_executor,
                                   std::shared_ptr<MetaIndexerManager> meta_indexer_manager,
                                   std::shared_ptr<DataStorageManager> data_storage_manager,
                                   std::shared_ptr<MetricsRegistry> metrics_registry,
                                   std::shared_ptr<EventManager> event_manager,
                                   std::shared_ptr<RegistryManager> registry_manager,
                                   std::shared_ptr<DataStorageSelector> data_storage_selector)
    : schedule_plan_executor_(std::move(schedule_plan_executor))
    , meta_indexer_manager_(std::move(meta_indexer_manager))
    , data_storage_manager_(std::move(data_storage_manager))
    , metrics_registry_(std::move(metrics_registry))
    , event_manager_(std::move(event_manager))
    , registry_manager_(std::move(registry_manager))
    , data_storage_selector_(std::move(data_storage_selector))
    , copy_batch_max_uris_(ReadCopyBatchLimit("kvcm.migration.copy_batch_max_uris",
                                             "KVCM_MIGRATION_COPY_BATCH_MAX_URIS",
                                             SchedulePlanExecutor::kMaxCopyBatchUris,
                                             SchedulePlanExecutor::kMaxCopyBatchUris))
    , copy_batch_max_bytes_(ReadCopyBatchLimit("kvcm.migration.copy_batch_max_bytes",
                                              "KVCM_MIGRATION_COPY_BATCH_MAX_BYTES",
                                              SchedulePlanExecutor::kDefaultCopyBatchMaxBytes,
                                              std::numeric_limits<int64_t>::max())) {
    if (metrics_registry_ != nullptr) {
        metrics_enabled_ = true;
        m_tasks_submitted_total_ = metrics_registry_->GetCounter("migration.tasks_submitted_total");
        m_tasks_completed_success_ =
            metrics_registry_->GetCounter("migration.tasks_completed_total", {{"status", "success"}});
        m_tasks_completed_failed_ =
            metrics_registry_->GetCounter("migration.tasks_completed_total", {{"status", "failed"}});
        m_tasks_completed_cancelled_ =
            metrics_registry_->GetCounter("migration.tasks_completed_total", {{"status", "cancelled"}});
        m_tasks_active_ = metrics_registry_->GetGauge("migration.tasks_active");
        m_copy_bytes_total_ = metrics_registry_->GetCounter("migration.copy_bytes_total");
        m_copy_duration_ms_ = metrics_registry_->GetGauge("migration.copy_duration_ms");
        m_marks_active_ = metrics_registry_->GetGauge("migration.marks_active");
        m_marks_consumed_total_ = metrics_registry_->GetCounter("migration.marks_consumed_total");
        m_marks_expired_total_ = metrics_registry_->GetCounter("migration.marks_expired_total");
        m_mark_query_errors_total_ = metrics_registry_->GetCounter("migration.mark_query_errors_total");
        const MetricsTags replication_kind{{"kind", "replication"}};
        m_replication_tasks_submitted_total_ =
            metrics_registry_->GetCounter("migration.tasks_submitted_total", replication_kind);
        m_replication_tasks_completed_success_ = metrics_registry_->GetCounter(
            "migration.tasks_completed_total", MetricsTags{{"status", "success"}, {"kind", "replication"}});
        m_replication_tasks_completed_failed_ = metrics_registry_->GetCounter(
            "migration.tasks_completed_total", MetricsTags{{"status", "failed"}, {"kind", "replication"}});
        m_replication_tasks_completed_cancelled_ = metrics_registry_->GetCounter(
            "migration.tasks_completed_total", MetricsTags{{"status", "cancelled"}, {"kind", "replication"}});
        m_replication_copy_bytes_total_ = metrics_registry_->GetCounter("migration.copy_bytes_total", replication_kind);
    }
}

void MigrationManager::UpdateActiveTasksGauge() {
    if (metrics_enabled_) {
        m_tasks_active_ = static_cast<double>(ActiveTaskCountUnsafe());
    }
}

void MigrationManager::UpdateMarksActiveGauge() {
    if (metrics_enabled_) {
        // best-effort：持久化方案下无内存表，近似为 added - cleared（不计随 block 回收）。
        const int64_t added = static_cast<int64_t>(stat_marks_added_.load(std::memory_order_relaxed));
        const int64_t cleared = static_cast<int64_t>(stat_marks_cleared_.load(std::memory_order_relaxed));
        m_marks_active_ = static_cast<double>(added > cleared ? added - cleared : 0);
    }
}

MigrationManager::~MigrationManager() { Stop(); }

ErrorCode MigrationManager::CheckTargetStorageAdmission(const std::string &trace_id,
                                                        const std::string &instance_group_name,
                                                        const std::string &instance_id,
                                                        const std::string &target_storage_name,
                                                        StorageTargetAdmissionResult *out_admission) const {
    if (data_storage_manager_ == nullptr || target_storage_name.empty()) {
        return EC_BADARGS;
    }
    std::string group_name = instance_group_name;
    if (group_name.empty() && registry_manager_ != nullptr) {
        auto request_context =
            std::make_shared<RequestContext>(trace_id.empty() ? "migration_target_admission" : trace_id);
        const auto instance_info = registry_manager_->GetInstanceInfo(request_context.get(), instance_id);
        if (instance_info == nullptr) {
            return EC_INSTANCE_NOT_EXIST;
        }
        group_name = instance_info->instance_group_name();
    }
    if (data_storage_selector_ != nullptr && !group_name.empty()) {
        auto request_context =
            std::make_shared<RequestContext>(trace_id.empty() ? "migration_target_admission" : trace_id);
        const auto admissions =
            data_storage_selector_->CheckExplicitWriteTargets(request_context.get(), group_name, {target_storage_name});
        if (admissions.size() != 1 || !admissions[0].Allowed()) {
            const auto ec = admissions.size() == 1 ? admissions[0].ec : EC_ERROR;
            KVCM_LOG_WARN("[%s] reject migration target storage %s for instance %s, admission status %d, ec %d",
                          trace_id.c_str(),
                          target_storage_name.c_str(),
                          instance_id.c_str(),
                          admissions.size() == 1 ? static_cast<int>(admissions[0].status)
                                                 : static_cast<int>(StorageTargetAdmissionStatus::kReadError),
                          ec);
            return ec;
        }
        if (out_admission != nullptr) {
            *out_admission = admissions.front();
        }
        return EC_OK;
    }

    // Test-only/legacy construction may not provide RegistryManager. Availability is still a
    // mandatory target invariant; quota evaluation requires the instance-group context.
    const auto backend = data_storage_manager_->GetDataStorageBackend(target_storage_name);
    if (backend == nullptr || !backend->Writable()) {
        return EC_NOENT;
    }
    return EC_OK;
}

bool MigrationManager::ReserveAsyncCopyCredit(const MigrationRequest &request, uint64_t total_bytes) {
    if (request.copy_execution_mode != MigrationCopyExecutionMode::ASYNC_REQUIRED) {
        return true;
    }
    if (request.instance_group_name.empty() || request.async_operation_id.empty() || total_bytes == 0 ||
        request.copy_max_inflight_bytes == 0) {
        return false;
    }

    std::lock_guard<std::mutex> lock(async_copy_usage_mutex_);
    if (async_copy_inflight_operation_ids_.count(request.async_operation_id) > 0) {
        return false;
    }
    auto &usage = async_copy_usage_by_group_[request.instance_group_name];
    if (total_bytes > request.copy_max_inflight_bytes ||
        usage.inflight_bytes > request.copy_max_inflight_bytes - total_bytes) {
        return false;
    }
    async_copy_inflight_operation_ids_.insert(request.async_operation_id);
    ++usage.inflight_operations;
    usage.inflight_bytes += total_bytes;
    return true;
}

void MigrationManager::ReleaseAsyncCopyCredit(const CopyTaskContext &ctx) {
    if (!ctx.async_credit_active || ctx.instance_group_name.empty() || ctx.async_operation_id.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lock(async_copy_usage_mutex_);
    if (async_copy_inflight_operation_ids_.erase(ctx.async_operation_id) == 0) {
        return;
    }
    const auto iter = async_copy_usage_by_group_.find(ctx.instance_group_name);
    if (iter == async_copy_usage_by_group_.end()) {
        return;
    }
    auto &usage = iter->second;
    usage.inflight_operations = usage.inflight_operations > 0 ? usage.inflight_operations - 1 : 0;
    usage.inflight_bytes = usage.inflight_bytes >= ctx.total_bytes ? usage.inflight_bytes - ctx.total_bytes : 0;
    if (usage.inflight_operations == 0 && usage.inflight_bytes == 0) {
        async_copy_usage_by_group_.erase(iter);
    }
}

void MigrationManager::Start() {
    std::unique_lock<std::shared_mutex> lifecycle_lock(copy_submission_lifecycle_mutex_);
    {
        std::lock_guard lock(monitor_->mutex);
        if (monitor_->running) {
            return;
        }
        monitor_->running = true;
    }
    copy_submission_generation_.fetch_add(1, std::memory_order_acq_rel);
    accepting_copy_submissions_.store(false, std::memory_order_release);
    monitor_thread_ = std::thread([this]() { MonitorLoop(); });
    accepting_copy_submissions_.store(true, std::memory_order_release);
    KVCM_LOG_INFO("MigrationManager started");
}

void MigrationManager::Stop() {
    // Drain admitted preparation and reconciliation without waiting for data-copy futures.
    accepting_copy_submissions_.store(false, std::memory_order_release);
    WakeReplicaCapacityWaiters();
    copy_submission_generation_.fetch_add(1, std::memory_order_acq_rel);
    {
        std::lock_guard<std::mutex> lock(async_prepare_mutex_);
        pending_async_prepare_jobs_.clear();
    }
    std::unique_lock<std::shared_mutex> lifecycle_lock(copy_submission_lifecycle_mutex_);

    {
        std::lock_guard lock(monitor_->mutex);
        if (!monitor_->running) {
            return;
        }
        monitor_->running = false;
        // Completion channels belong to this Leader only. Keep mark deadlines
        // across Stop; expiry still checks the epoch that wrote each mark.
        monitor_->pending_copies.clear();
        monitor_->ready_copies.clear();
    }
    monitor_->cv.notify_one();
    if (monitor_thread_.joinable()) {
        monitor_thread_.join();
    }
    std::vector<CopyTaskContext> dropped;
    {
        std::lock_guard<std::mutex> lock(task_mutex_);
        for (const auto &[_, tasks] : active_tasks_by_instance_) {
            for (const auto &[__, ctx] : tasks) {
                dropped.push_back(ctx);
            }
        }
        active_tasks_by_instance_.clear();
        active_replica_count_ = 0;
        scheduled_replica_resolution_generation_.reset();
        UpdateActiveTasksGauge();
    }
    for (const auto &ctx : dropped) {
        ReleaseAsyncCopyCredit(ctx);
    }
    // No Copy metadata recovery: residual WRITING destinations use ordinary orphan cleanup.
    // PACE Delete must refuse reuse while a Copy still owns its allocation.
    KVCM_LOG_INFO("MigrationManager stopped, abandoned %zu process-local Copy tasks", dropped.size());
}

ErrorCode MigrationManager::PrepareCopyTask(const std::string &trace_id,
                                            MigrationRequest &request,
                                            CopyTaskContext &out_ctx,
                                            std::vector<DataStorageUri> &out_src_uris,
                                            std::vector<DataStorageUri> &out_dst_uris) {
    const auto primary_epoch = primary_epoch_guard_.Capture();
    if (!primary_epoch_guard_.IsCurrent(primary_epoch)) {
        return EC_ERROR;
    }
    if (request.instance_id.empty() || request.src_location_id.empty() || request.src_storage_name.empty() ||
        request.dst_storage_name.empty()) {
        KVCM_LOG_WARN("[%s] migration bad args: instance_id/src_location_id/src_storage/dst_storage required",
                      trace_id.c_str());
        return EC_BADARGS;
    }
    if (!data_storage_manager_) {
        return EC_ERROR;
    }
    auto indexer = meta_indexer_manager_ ? meta_indexer_manager_->GetMetaIndexer(request.instance_id) : nullptr;
    if (!indexer) {
        KVCM_LOG_WARN("[%s] MetaIndexer not found for instance %s", trace_id.c_str(), request.instance_id.c_str());
        return EC_INSTANCE_NOT_EXIST;
    }

    // 1. 读取源 location specs + create_time。
    // 如果调用方已在 admission 阶段取得 src_specs，直接使用并跳过冗余 BatchGetLocation；
    // public 单条 Submit 仍允许不带快照，此时在这里重读源 location。private BatchSubmit 不走本函数。
    const std::vector<LocationSpec> *src_specs_ptr = nullptr;
    int64_t src_create_time = 0;
    if (!request.src_specs.empty()) {
        src_specs_ptr = &request.src_specs;
        src_create_time = request.src_create_time;
    } else {
        MetaSearcher meta_searcher_for_src(indexer);
        auto ctx_for_src = std::make_shared<RequestContext>(trace_id.empty() ? "migration_prepare" : trace_id);
        std::vector<CacheLocationMap> location_maps;
        BlockMask empty_mask;
        ErrorCode ec =
            meta_searcher_for_src.BatchGetLocation(ctx_for_src.get(), {request.block_key}, empty_mask, location_maps);
        if (ec != EC_OK || location_maps.empty()) {
            KVCM_LOG_WARN(
                "[%s] BatchGetLocation failed for block_key %ld, ec %d", trace_id.c_str(), request.block_key, ec);
            return EC_NOENT;
        }
        auto src_iter = location_maps[0].find(request.src_location_id);
        if (src_iter == location_maps[0].end()) {
            KVCM_LOG_WARN("[%s] source location %s not found for block_key %ld",
                          trace_id.c_str(),
                          request.src_location_id.c_str(),
                          request.block_key);
            return EC_NOENT;
        }
        if (src_iter->second == nullptr) {
            return EC_ERROR;
        }
        const CacheLocation &src_location = *src_iter->second;
        if (src_location.status() != CLS_SERVING) {
            KVCM_LOG_WARN("[%s] source location %s not SERVING (status %d), skip migration",
                          trace_id.c_str(),
                          request.src_location_id.c_str(),
                          src_location.status());
            return EC_MISMATCH;
        }
        if (!src_location.HasSpecs()) {
            KVCM_LOG_WARN("[%s] source location %s has no specs", trace_id.c_str(), request.src_location_id.c_str());
            return EC_ERROR;
        }
        request.src_specs = CopySourceSpecs(src_location);
        request.src_cache_key_meta = src_location.cache_key_meta();
        request.allocation_session_id = src_location.allocation_session_id();
        request.src_create_time = src_location.create_time();
        src_specs_ptr = &request.src_specs;
        src_create_time = request.src_create_time;
    }

    const auto &src_specs = *src_specs_ptr;
    const auto total_bytes_result = SumSourceUriSizes(src_specs);
    if (!total_bytes_result.has_value()) {
        KVCM_LOG_WARN("[%s] source location %s has a missing, zero, invalid, or overflowing URI size",
                      trace_id.c_str(),
                      request.src_location_id.c_str());
        return EC_BADARGS;
    }

    // 2. 目标 storage 类型。
    auto dst_backend = data_storage_manager_->GetDataStorageBackend(request.dst_storage_name);
    if (!dst_backend) {
        KVCM_LOG_WARN("[%s] target storage %s not found", trace_id.c_str(), request.dst_storage_name.c_str());
        return EC_NOENT;
    }
    const DataStorageType dst_type = dst_backend->GetType();

    // 3. 逐 spec 在目标 storage 预分配空间，构建目标 location specs + src/dst uri 对。
    MetaSearcher meta_searcher(indexer);
    auto ctx = std::make_shared<RequestContext>(trace_id.empty() ? "migration_prepare" : trace_id);
    ctx->set_allocation_session_id(request.allocation_session_id);
    std::vector<LocationSpec> dst_specs;
    dst_specs.reserve(src_specs.size());
    out_src_uris.clear();
    out_dst_uris.clear();
    std::vector<DataStorageUri> allocated_for_rollback;
    const std::uint64_t total_bytes = *total_bytes_result;

    auto rollback = [&]() {
        if (!allocated_for_rollback.empty() && primary_epoch_guard_.IsCurrent(primary_epoch)) {
            data_storage_manager_->Delete(ctx.get(), request.dst_storage_name, allocated_for_rollback, nullptr);
        }
    };

    // 任务级唯一标识，理由同 BatchSubmit 的 dst_key：避免重放请求到同一个后端 key。
    const std::string task_nonce = StringUtil::GenerateRandomString(8);
    for (const auto &src_spec : src_specs) {
        DataStorageUri src_uri(src_spec.uri());
        if (!src_uri.Valid()) {
            KVCM_LOG_WARN("[%s] invalid source uri for spec %s", trace_id.c_str(), src_spec.name().c_str());
            rollback();
            return EC_ERROR;
        }
        const auto spec_size_result = ParsePositiveUriSize(src_uri);
        if (!spec_size_result.has_value()) {
            rollback();
            return EC_BADARGS;
        }
        const std::uint64_t spec_size = *spec_size_result;

        std::string dst_key = request.instance_id + "/" + src_spec.name() + "/" +
                              StringUtil::Uint64ToHex(request.block_key) + "_" + task_nonce;
        auto create_results = data_storage_manager_->Create(
            ctx.get(), request.dst_storage_name, {dst_key}, static_cast<size_t>(spec_size), nullptr);
        if (create_results.size() != 1 || create_results[0].first != EC_OK) {
            KVCM_LOG_WARN("[%s] allocate dst space failed on %s for spec %s",
                          trace_id.c_str(),
                          request.dst_storage_name.c_str(),
                          src_spec.name().c_str());
            rollback();
            return EC_ERROR;
        }
        DataStorageUri dst_uri = create_results[0].second;
        allocated_for_rollback.push_back(dst_uri);
        out_src_uris.push_back(src_uri);
        out_dst_uris.push_back(dst_uri);
        LocationSpec dst_spec(src_spec.name_id(), dst_uri.ToUriString());
        dst_spec.set_checksum(src_spec.checksum());
        dst_specs.push_back(std::move(dst_spec));
    }

    // 4. 建目标 location（BatchAddLocation 总是写 CLS_WRITING 并生成随机 location_id）。
    auto dst_location = std::make_shared<CacheLocation>();
    dst_location->set_type(dst_type);
    dst_location->set_spec_size(dst_specs.size());
    dst_location->set_location_specs(std::move(dst_specs));
    std::vector<MetaSearcher::AddLocationResult> add_results;
    if (!primary_epoch_guard_.IsCurrent(primary_epoch)) {
        return EC_ERROR;
    }
    ErrorCode ec = meta_searcher.BatchAddLocation(
        ctx.get(), {request.block_key}, {dst_location}, add_results, {request.src_location_id});
    if (!primary_epoch_guard_.IsCurrent(primary_epoch)) {
        return EC_ERROR;
    }
    if (add_results.size() != 1) {
        KVCM_LOG_WARN("[%s] BatchAddLocation returned unexpected result count for block_key %ld: expected 1, got %zu; "
                      "retaining allocated URIs",
                      trace_id.c_str(),
                      request.block_key,
                      add_results.size());
        return EC_ERROR;
    }
    const auto &add_result = add_results.front();
    if (ec != EC_OK || add_result.ec != EC_OK || add_result.location_id.empty()) {
        KVCM_LOG_WARN("[%s] BatchAddLocation failed for block_key %ld, aggregate ec %d, item ec %d",
                      trace_id.c_str(),
                      request.block_key,
                      ec,
                      add_result.ec);
        RollbackAddedLocations(ctx.get(),
                               trace_id,
                               request.instance_id,
                               indexer,
                               data_storage_manager_,
                               schedule_plan_executor_,
                               primary_epoch_guard_,
                               primary_epoch,
                               {{request.block_key,
                                 request.dst_storage_name,
                                 allocated_for_rollback,
                                 add_result.ec,
                                 add_result.location_id,
                                 out_ctx.copy_task_id}});
        return EC_ERROR;
    }
    out_ctx.primary_epoch = primary_epoch;
    out_ctx.instance_group_name = request.instance_group_name;
    out_ctx.instance_id = request.instance_id;
    out_ctx.block_key = request.block_key;
    out_ctx.src_location_id = request.src_location_id;
    out_ctx.src_create_time = src_create_time; // 记录源 location 的创建时间
    out_ctx.src_storage_name = request.src_storage_name;
    out_ctx.dst_storage_name = request.dst_storage_name;
    out_ctx.dst_location_id = add_result.location_id;
    out_ctx.retention = request.retention;
    out_ctx.copy_execution_mode = request.copy_execution_mode;
    out_ctx.async_operation_id = request.async_operation_id;
    out_ctx.total_bytes = total_bytes;
    out_ctx.is_replica_request = request.is_replica_request;
    out_ctx.replica_generation = request.replica_generation;
    if (request.is_replica_request) {
        out_ctx.moved_specs = request.src_specs;
    }
    return EC_OK;
}

ErrorCode MigrationManager::Submit(const std::string &trace_id, MigrationRequest request) {
    auto reject_not_accepting = [&]() {
        KVCM_LOG_WARN("[%s] reject migration copy submit for instance %s block_key %ld: "
                      "manager is not accepting submissions",
                      trace_id.c_str(),
                      request.instance_id.c_str(),
                      request.block_key);
        return EC_ERROR;
    };
    // Stop 先把 accepting 置 false，再等待 lifecycle unique lock。快检避免 shutdown 期间的新请求
    // 排在 unique lock 后面；shared lock 则保证一旦进入，Stop 必须等本函数完整收口。
    if (!accepting_copy_submissions_.load(std::memory_order_acquire)) {
        return reject_not_accepting();
    }
    std::shared_lock<std::shared_mutex> lifecycle_lock(copy_submission_lifecycle_mutex_);
    if (request.instance_id.empty() || request.src_location_id.empty() || request.src_storage_name.empty() ||
        request.dst_storage_name.empty()) {
        return EC_BADARGS;
    }
    if (request.copy_execution_mode == MigrationCopyExecutionMode::ASYNC_REQUIRED &&
        (request.src_specs.empty() || request.instance_group_name.empty() || request.copy_max_inflight_bytes == 0)) {
        return EC_BADARGS;
    }
    if (GetIndexer(request.instance_id) == nullptr) {
        return EC_INSTANCE_NOT_EXIST;
    }
    if (const auto target_ec = CheckTargetStorageAdmission(
            trace_id, request.instance_group_name, request.instance_id, request.dst_storage_name);
        target_ec != EC_OK) {
        return target_ec;
    }
    if (request.copy_execution_mode == MigrationCopyExecutionMode::ASYNC_REQUIRED) {
        const auto results = BatchSubmit(trace_id, {std::move(request)}, CopyConcurrencyLimit(), true);
        return results.empty() ? EC_ERROR : results.front();
    }
    CopyTaskContext ctx;
    {
        std::lock_guard<std::mutex> submission_lock(copy_submission_mutex_);
        // shared lock 可能排在一次 Stop 后才拿到，必须在真正准入点复查。
        if (!accepting_copy_submissions_.load(std::memory_order_acquire)) {
            return reject_not_accepting();
        }
        // instance 正在 drain（RemoveInstance 中）时拒绝新提交，避免 trim-vs-write 竞态。
        if (draining_instances_.count(request.instance_id) > 0) {
            KVCM_LOG_WARN("[%s] reject migration copy submit for draining instance %s block_key %ld",
                          trace_id.c_str(),
                          request.instance_id.c_str(),
                          request.block_key);
            return EC_ERROR;
        }

        // 在释放短准入锁、执行任何目标 I/O 前原子登记 preparing 占位。它同时用于
        // 防重复、copy 并发预算、Reclaimer 保护和 drain 快照，不能拆成 check-then-insert。
        std::lock_guard<std::mutex> lock(task_mutex_);
        ctx.copy_task_id = ReservePreparingTaskLocked(request);
        if (ctx.copy_task_id == 0) {
            KVCM_LOG_INFO("[%s] instance %s block_key %ld already has an active migration task, skip",
                          trace_id.c_str(),
                          request.instance_id.c_str(),
                          request.block_key);
            return EC_EXIST;
        }
    }
    auto release_preparing = [&]() {
        std::lock_guard<std::mutex> lock(task_mutex_);
        RemovePreparingTaskLocked(request.instance_id, request.block_key, ctx.copy_task_id);
    };
    std::vector<DataStorageUri> src_uris;
    std::vector<DataStorageUri> dst_uris;
    ErrorCode prepare_ec = PrepareCopyTask(trace_id, request, ctx, src_uris, dst_uris);
    if (prepare_ec != EC_OK) {
        // PrepareCopyTask 已按逐 key AddLocation 结果回滚目标元数据和 URI；补偿状态无法确认时
        // 会保守保留 URI，由残留 WRITING 元数据的孤儿清理路径继续收敛。
        release_preparing();
        return prepare_ec;
    }

    // BatchAddLocation 可能在返回前已经对 Reclaimer 可见；此前空 id 的 preparing 按 block 临时保护。
    // 返回后立即绑定真实 id，缩短对同 block 其他 WRITING location 的宽泛保护时间。
    bool target_bound = false;
    {
        std::lock_guard<std::mutex> lock(task_mutex_);
        target_bound = UpdatePreparingTaskLocked(ctx);
    }
    if (!target_bound) {
        // Cancel 可能已把 reservation 转成 kPrepareCancelling。先在 reservation 保护下提交精确的
        // 异步目标删除，再释放未提交任务；这里保证提交顺序，不等待实际删除完成。
        SubmitTargetLocationDelete(ctx);
        release_preparing();
        return EC_ERROR;
    }
    ctx.submit_time = std::chrono::steady_clock::now();
    // 只有指向本次 Copy 目标的 mark 才能绑定到 ctx，供 OnTaskSuccess 做 match-clear。
    // 其他目标的 mark 表示独立的迁移意图，不能由本次 Copy 消费。
    {
        std::vector<MarkQueryResult> mark_snap;
        const auto mark_ec = BatchGetTieredWriteTargets(request.instance_id, {request.block_key}, mark_snap);
        if (mark_ec == EC_OK && !mark_snap.empty() && mark_snap[0].HasValidMark() &&
            mark_snap[0].target == ctx.dst_storage_name) {
            ctx.mark_target = mark_snap[0].target;
            ctx.mark_deadline_ms = mark_snap[0].deadline_ms;
        }
    }

    // future 对 monitor 可见前，先把任务上下文写回并进入可认领的 kRunning。
    // Cancel 若在 executor Submit 前命中 kRunning，采用 deferred-cancel 语义：copy 完成后丢弃目标。
    bool task_running = false;
    {
        std::lock_guard<std::mutex> lock(task_mutex_);
        task_running = UpdatePreparingTaskLocked(ctx) && MarkTaskRunningLocked(ctx.instance_id, ctx.block_key);
    }
    if (!task_running) {
        SubmitTargetLocationDelete(ctx);
        release_preparing();
        return EC_ERROR;
    }

    // 单条路径按请求序构建 URI 对，故名称也取请求序。
    std::vector<std::string> mapping_spec_names;
    mapping_spec_names.reserve(request.src_specs.size());
    for (const auto &spec : request.src_specs) {
        mapping_spec_names.push_back(spec.name());
    }
    LogReplicationAudit("copy_mapping", ctx.instance_id, ctx.block_key, trace_id, [&](ReplicationAuditWriter &writer) {
        AuditCopyMapping(writer, ctx.src_location_id, ctx.dst_location_id, src_uris, dst_uris, mapping_spec_names);
    });
    // 提交 copy 任务。
    CacheLocationCopyRequest copy_req;
    copy_req.instance_id = ctx.instance_id;
    copy_req.block_key = ctx.block_key;
    copy_req.exec_storage_name = ctx.src_storage_name; // 一期 = 源 storage
    copy_req.src_uris = std::move(src_uris);
    copy_req.dst_uris = std::move(dst_uris);

    const auto ready = AttachCopyReadiness(copy_req);
    auto future = schedule_plan_executor_->Submit(copy_req);
    if (!future.valid()) {
        KVCM_LOG_WARN("[%s] submit copy task failed for block_key %ld", trace_id.c_str(), ctx.block_key);
        SubmitTargetLocationDelete(ctx);
        {
            std::lock_guard<std::mutex> lock(task_mutex_);
            RemoveActiveTaskLocked(ctx.instance_id, ctx.block_key);
        }
        return EC_ERROR;
    }

    RecordCopySubmission(ctx, trace_id);
    RegisterCopyCompletion(ready, ctx, std::move(future));

    KVCM_LOG_INFO("[%s] migration copy submitted: instance %s block_key %ld src_loc %s -> dst_storage %s (dst_loc %s)",
                  trace_id.c_str(),
                  ctx.instance_id.c_str(),
                  ctx.block_key,
                  ctx.src_location_id.c_str(),
                  ctx.dst_storage_name.c_str(),
                  ctx.dst_location_id.c_str());
    return EC_OK;
}

std::vector<ErrorCode> MigrationManager::SubmitReplicaBatch(const std::string &trace_id,
                                                            std::vector<MigrationRequest> requests,
                                                            const CopyConcurrencyLimit &copy_limit,
                                                            ReplicaSlots *slots) {
    if (requests.empty()) {
        return {};
    }
    std::vector<ErrorCode> results(requests.size(), EC_BADARGS);

    // BatchSubmit 要求整批同 instance、同 target storage、且每项带非空 src_specs；任一项违规
    // 会整批拒绝。因此先按 (instance, storage) 分组并摘掉不合格项，再逐组提交。
    struct ReplicationGroup {
        std::vector<std::size_t> slots; // 对应 results 下标
        std::vector<MigrationRequest> batch;
    };
    std::vector<ReplicationGroup> groups;
    std::unordered_map<std::string, std::size_t> group_index;
    for (std::size_t i = 0; i < requests.size(); ++i) {
        auto &request = requests[i];
        // 本入口只服务同一 storage 内的副本复制（源与目标落在其中的不同后端节点）；
        // 跨 storage 迁移仍走 DispatchMigrationBatch，config 侧的同名校验保持不变。
        if (request.instance_id.empty() || request.src_location_id.empty() || request.src_storage_name.empty() ||
            request.src_specs.empty() || request.src_storage_name != request.dst_storage_name) {
            continue; // results[i] 保持 EC_BADARGS
        }
        // 复制语义固定：保留源端（KEEP_BOTH 让 CompleteCopyTaskAsSucceeded 跳过 SubmitSourceLocationDelete）、
        // 同步 Copy、不参与异步 Copy 字节额度、也从不打 tiered-write 标（打标会让写路径误判已有目标副本）。
        request.retention = MigrationRetention::MIGRATION_RETENTION_KEEP_BOTH;
        request.copy_execution_mode = MigrationCopyExecutionMode::SYNC;
        request.is_replica_request = true;
        // 额度按「全部复制任务」统计，因此 group 名恒为空；CheckTargetStorageAdmission 会按
        // instance 自行解析真实 group 完成配额准入，不依赖这里。
        request.instance_group_name.clear();
        request.copy_max_inflight_bytes = 0;
        request.async_operation_id.clear();

        const std::string key = request.instance_id + '\n' + request.src_storage_name;
        const auto [iter, inserted] = group_index.emplace(std::move(key), groups.size());
        if (inserted) {
            groups.emplace_back();
        }
        auto &group = groups[iter->second];
        group.slots.push_back(i);
        group.batch.push_back(std::move(request));
    }

    // The replica budget is checked and reserved atomically inside BatchSubmit.
    // Preparation may run concurrently; a snapshot of free slots is insufficient.
    const CopyConcurrencyLimit replica_copy_limit("", copy_limit.max_concurrency);
    for (auto &group : groups) {
        const std::size_t submit_count = group.batch.size();
        std::vector<MigrationRequest> batch;
        batch.reserve(submit_count);
        for (std::size_t i = 0; i < submit_count; ++i) {
            batch.push_back(std::move(group.batch[i]));
        }
        const auto submitted = BatchSubmit(trace_id, std::move(batch), replica_copy_limit, false, true, slots);
        for (std::size_t i = 0; i < submit_count && i < submitted.size(); ++i) {
            results[group.slots[i]] = submitted[i];
        }
    }
    return results;
}

std::vector<ErrorCode> MigrationManager::BatchSubmit(const std::string &trace_id,
                                                     std::vector<MigrationRequest> requests,
                                                     CopyConcurrencyLimit copy_limit,
                                                     bool lifecycle_lock_held,
                                                     bool replica_limit,
                                                     ReplicaSlots *replica_slots) {
    const auto primary_epoch = primary_epoch_guard_.Capture();
    if (!primary_epoch_guard_.IsCurrent(primary_epoch)) {
        return std::vector<ErrorCode>(requests.size(), EC_ERROR);
    }
    if (requests.empty()) {
        return {};
    }

    // Keep all long-lived per-request state together. The temporary vectors passed to batch APIs
    // remain below, but their compact result indexes are mapped back to these stable items immediately.
    struct BatchCopyItem {
        explicit BatchCopyItem(MigrationRequest input_request) : request(std::move(input_request)) {}

        void MarkFailed(ErrorCode ec) {
            result = ec;
            eligible = false;
        }

        MigrationRequest request;
        ErrorCode result = EC_ERROR;
        bool eligible = true;
        bool reservation_active = false;
        bool async_credit_active = false;
        bool target_quota_reserved = false;
        std::vector<DataStorageUri> src_uris;
        std::vector<DataStorageUri> dst_uris;
        // Size-group order can differ from spec order. Keep the names aligned with the URI pairs for audit.
        std::vector<std::string> spec_names;
        std::vector<LocationSpec> dst_specs;
        std::uint64_t total_bytes = 0;
        CopyTaskContext context;
        bool target_bound = false;
    };

    std::vector<BatchCopyItem> items;
    items.reserve(requests.size());
    for (auto &request : requests) {
        items.emplace_back(std::move(request));
    }
    auto collect_results = [&items]() {
        std::vector<ErrorCode> results;
        results.reserve(items.size());
        for (const auto &item : items) {
            results.push_back(item.result);
        }
        return results;
    };

    // BatchSubmit 是 DispatchMigrationBatch 的内部 prepared-request API，不再
    // 兼容空 src_specs 后回读 meta 的第二套提交流程。整批共享的 indexer/target 均取 first_req，
    // 因此任何 item 违反同 instance/target 或缺少源快照时，都必须在 reservation/I/O 前拒绝整批。
    const auto &first_req = items.front().request;
    const bool prepared_batch = !first_req.instance_id.empty() && !first_req.dst_storage_name.empty() &&
                                std::all_of(items.begin(), items.end(), [&first_req](const BatchCopyItem &item) {
                                    const auto &request = item.request;
                                    return request.instance_id == first_req.instance_id &&
                                           request.dst_storage_name == first_req.dst_storage_name &&
                                           !request.src_location_id.empty() && !request.src_storage_name.empty() &&
                                           !request.src_specs.empty();
                                });
    if (!prepared_batch) {
        KVCM_LOG_WARN(
            "[%s] reject invalid prepared migration batch: requests must share a non-empty instance/target and "
            "carry non-empty source location/specs",
            trace_id.c_str());
        for (auto &item : items) {
            item.MarkFailed(EC_BADARGS);
        }
        return collect_results();
    }

    const auto batch_mode = first_req.copy_execution_mode;
    if (batch_mode != MigrationCopyExecutionMode::SYNC && batch_mode != MigrationCopyExecutionMode::ASYNC_REQUIRED) {
        for (auto &item : items) {
            item.MarkFailed(EC_BADARGS);
        }
        return collect_results();
    }
    for (auto &item : items) {
        if (item.request.copy_execution_mode != batch_mode) {
            item.MarkFailed(EC_BADARGS);
            continue;
        }
        if (batch_mode == MigrationCopyExecutionMode::ASYNC_REQUIRED &&
            (item.request.instance_group_name.empty() || item.request.copy_max_inflight_bytes == 0)) {
            item.MarkFailed(EC_BADARGS);
            continue;
        }
        const auto total_bytes = SumSourceUriSizes(item.request.src_specs);
        if (!total_bytes.has_value()) {
            KVCM_LOG_WARN("[%s] reject migration block %lld: source URI size is missing, zero, invalid, or overflowed",
                          trace_id.c_str(),
                          static_cast<long long>(item.request.block_key));
            item.MarkFailed(EC_BADARGS);
            continue;
        }
        item.total_bytes = *total_bytes;
        if (batch_mode == MigrationCopyExecutionMode::ASYNC_REQUIRED && item.request.async_operation_id.empty()) {
            item.request.async_operation_id = StringUtil::GenerateRandomString(32);
        }
    }
    if (std::none_of(items.begin(), items.end(), [](const auto &item) { return item.eligible; })) {
        return collect_results();
    }

    // Stop 的 lifecycle barrier 与 Submit 相同：快检拒绝 shutdown 后的新调用；shared lock 覆盖本函数
    // 余下生命周期，但不串行其他 Submit/BatchSubmit。
    if (!accepting_copy_submissions_.load(std::memory_order_acquire)) {
        return collect_results();
    }
    std::shared_lock<std::shared_mutex> lifecycle_lock;
    if (!lifecycle_lock_held) {
        lifecycle_lock = std::shared_lock<std::shared_mutex>(copy_submission_lifecycle_mutex_);
        if (!accepting_copy_submissions_.load(std::memory_order_acquire)) {
            return collect_results();
        }
    }
    auto reject_target = [&](ErrorCode ec) {
        for (auto &item : items) {
            item.MarkFailed(ec);
        }
        return collect_results();
    };
    // Target quota belongs to the registered instance group, independent of the copy
    // concurrency and async credits. Replica requests in particular carry no group hint.
    std::string quota_group = first_req.instance_group_name;
    if (data_storage_selector_ != nullptr && registry_manager_ != nullptr) {
        quota_group = registry_manager_->GetInstanceGroupName(first_req.instance_id);
        if (quota_group.empty()) {
            return reject_target(EC_INSTANCE_NOT_EXIST);
        }
    }

    PreparedTargetQuotaShard *quota_shard = nullptr;
    std::unique_lock<std::mutex> quota_lock;
    if (data_storage_selector_ != nullptr && !quota_group.empty()) {
        quota_shard = &prepared_target_quota_[std::hash<std::string>{}(quota_group) % prepared_target_quota_.size()];
        // Serialize usage snapshots with reservation and release. Otherwise a snapshot
        // could miss a location just before accounting and miss its reservation just after release.
        quota_lock = std::unique_lock<std::mutex>(quota_shard->mutex);
    }
    StorageTargetAdmissionResult target_admission;
    if (const auto target_ec = CheckTargetStorageAdmission(
            trace_id, quota_group, first_req.instance_id, first_req.dst_storage_name, &target_admission);
        target_ec != EC_OK) {
        return reject_target(target_ec);
    }
    const auto quota_type_idx = ToIndex(ToBaseType(target_admission.type));
    std::uint64_t remaining_target_bytes = 0;
    if (quota_shard != nullptr) {
        const auto iter = quota_shard->usage_by_group.find(quota_group);
        const auto available = [](std::uint64_t headroom, std::uint64_t reserved) {
            return reserved < headroom ? headroom - reserved : 0;
        };
        const PreparedTargetQuotaUsage empty_usage;
        const auto &pending = iter == quota_shard->usage_by_group.end() ? empty_usage : iter->second;
        remaining_target_bytes = std::min(available(target_admission.group_headroom_bytes, pending.total_bytes),
                                          available(target_admission.type_headroom_bytes,
                                                    pending.bytes_by_type[quota_type_idx]));
    }
    if (batch_mode == MigrationCopyExecutionMode::ASYNC_REQUIRED) {
        std::unordered_set<std::string> checked_source_storages;
        for (const auto &item : items) {
            if (!item.eligible || !checked_source_storages.insert(item.request.src_storage_name).second) {
                continue;
            }
            if (!data_storage_manager_ || !data_storage_manager_->SupportsAsyncCopy(item.request.src_storage_name)) {
                KVCM_LOG_WARN(
                    "[%s] reject ASYNC_REQUIRED migration: source storage %s has no native async Copy capability",
                    trace_id.c_str(),
                    item.request.src_storage_name.c_str());
                for (auto &candidate : items) {
                    if (candidate.eligible) {
                        candidate.MarkFailed(EC_UNIMPLEMENTED);
                    }
                }
                return collect_results();
            }
        }
    }

    struct BatchTargetQuotaReservation {
        PreparedTargetQuotaShard *shard;
        const std::string &group;
        std::size_t type_idx;
        std::uint64_t bytes = 0;

        ~BatchTargetQuotaReservation() { Release(bytes); }

        void Release(std::uint64_t released) {
            if (released == 0) {
                return;
            }
            std::lock_guard<std::mutex> lock(shard->mutex);
            const auto iter = shard->usage_by_group.find(group);
            auto &pending = iter->second;
            pending.total_bytes -= released;
            pending.bytes_by_type[type_idx] -= released;
            if (pending.total_bytes == 0) {
                shard->usage_by_group.erase(iter);
            }
            bytes -= released;
        }
    } target_quota_reservation{quota_shard, quota_group, quota_type_idx};
    std::uint64_t target_bytes_to_release = 0;
    auto retire_target_quota = [&](BatchCopyItem &item) {
        if (std::exchange(item.target_quota_reserved, false)) {
            target_bytes_to_release += item.total_bytes;
        }
    };
    auto flush_target_quota_releases = [&]() {
        target_quota_reservation.Release(std::exchange(target_bytes_to_release, 0));
    };

    // ---- phase 0: group 级 Copy 硬限流 + per-block dedup + draining gate + preparing reservation ----
    // 所有 eligible item 必须在释放短准入锁、执行任何 batch Create/AddLocation 前进入
    // active 表。copy_submission_mutex_ 只串行本 phase 的 gate；后续 backend/meta I/O 可跨 instance 并行。
    // MarkFailed 只收拢 result/eligible。reservation 必须等 URI/Location rollback 完成后再释放，
    // 避免失败 item 尚在清理目标资源时，同 block 的新 Submit 已经进入并与旧清理相互覆盖。
    auto release_async_credit = [&](BatchCopyItem &item) {
        if (!item.async_credit_active) {
            return;
        }
        CopyTaskContext credit;
        credit.instance_group_name = item.request.instance_group_name;
        credit.async_operation_id = item.request.async_operation_id;
        credit.total_bytes = item.total_bytes;
        credit.async_credit_active = true;
        ReleaseAsyncCopyCredit(credit);
        item.async_credit_active = false;
    };
    auto release_preparing = [&](BatchCopyItem &item) {
        if (item.reservation_active) {
            std::lock_guard<std::mutex> lock(task_mutex_);
            RemovePreparingTaskLocked(item.request.instance_id, item.request.block_key, item.context.copy_task_id);
            item.reservation_active = false;
        }
        release_async_credit(item);
        retire_target_quota(item);
    };
    auto release_all_preparing = [&]() {
        {
            std::lock_guard<std::mutex> lock(task_mutex_);
            for (auto &item : items) {
                if (item.reservation_active) {
                    RemovePreparingTaskLocked(
                        item.request.instance_id, item.request.block_key, item.context.copy_task_id);
                    item.reservation_active = false;
                }
            }
        }
        for (auto &item : items) {
            release_async_credit(item);
            retire_target_quota(item);
        }
        flush_target_quota_releases();
    };
    std::uint64_t batch_target_bytes = 0;
    {
        // Lock order within lifecycle: target quota shard, submission gate, active tasks.
        std::lock_guard<std::mutex> submission_lock(copy_submission_mutex_);
        if (!accepting_copy_submissions_.load(std::memory_order_acquire)) {
            return collect_results();
        }
        std::lock_guard<std::mutex> lock(task_mutex_);
        std::size_t available_group_slots = SIZE_MAX;
        if (replica_slots != nullptr) {
            available_group_slots = replica_slots->remaining_;
        } else if (copy_limit.enabled() || (replica_limit && copy_limit.max_concurrency != SIZE_MAX)) {
            const auto active = replica_limit ? active_replica_count_ + reserved_replica_slots_
                                             : ActiveTaskCountForGroupUnsafe(copy_limit.instance_group_name);
            available_group_slots = copy_limit.max_concurrency > active ? copy_limit.max_concurrency - active : 0;
        }
        for (auto &item : items) {
            if (!item.eligible) {
                continue;
            }
            auto &request = item.request;
            // instance 正在 drain 时拒绝（覆盖 reclaimer + admin 两路，与 Submit 一致）。
            if (draining_instances_.count(request.instance_id) > 0) {
                item.MarkFailed(EC_ERROR);
                continue;
            }
            if (replica_limit && !request.is_replica_request) {
                item.MarkFailed(EC_BADARGS);
                continue;
            }
            if (copy_limit.enabled() && request.instance_group_name != copy_limit.instance_group_name) {
                item.MarkFailed(EC_BADARGS);
                continue;
            }
            // 原子 reserve 同时挡住并发重复和同一输入 batch 内的重复 block；逐项失败不影响其他 item。
            item.context.copy_task_id = ReservePreparingTaskLocked(request);
            if (item.context.copy_task_id == 0) {
                item.MarkFailed(EC_EXIST);
                continue;
            }
            // 在同一个 task_mutex_ 临界区内先 reserve 再检查剩余 slot：这样即使 slot 已满，
            // 同 block 重复项仍稳定返回 EC_EXIST；非重复项则立即回滚临时 reservation。
            if ((copy_limit.enabled() || replica_limit) && available_group_slots == 0) {
                RemovePreparingTaskLocked(request.instance_id, request.block_key, item.context.copy_task_id);
                item.MarkFailed(EC_OUT_OF_LIMIT);
                continue;
            }
            if (quota_shard != nullptr && item.total_bytes > remaining_target_bytes) {
                RemovePreparingTaskLocked(request.instance_id, request.block_key, item.context.copy_task_id);
                item.MarkFailed(EC_NOSPC);
                continue;
            }
            item.reservation_active = true;
            if (request.copy_execution_mode == MigrationCopyExecutionMode::ASYNC_REQUIRED) {
                if (!ReserveAsyncCopyCredit(request, item.total_bytes)) {
                    RemovePreparingTaskLocked(request.instance_id, request.block_key, item.context.copy_task_id);
                    item.reservation_active = false;
                    item.MarkFailed(EC_OUT_OF_LIMIT);
                    continue;
                }
                item.async_credit_active = true;
            }
            if (quota_shard != nullptr) {
                remaining_target_bytes -= item.total_bytes;
                batch_target_bytes += item.total_bytes;
                item.target_quota_reserved = true;
            }
            // 只有并发和字节两项准入都成功才占用本批次 slot；较大的请求因字节不足
            // 被拒绝时，后续较小请求仍可使用这个 slot。
            if (replica_slots != nullptr) {
                --replica_slots->remaining_;
                --reserved_replica_slots_;
            }
            if (available_group_slots != SIZE_MAX) {
                --available_group_slots;
            }
        }
    }
    if (batch_target_bytes != 0) {
        // Track both dimensions even if one has no quota today. A later snapshot
        // may observe a newly configured group or type limit while Create is in flight.
        auto &pending = quota_shard->usage_by_group[quota_group];
        pending.total_bytes += batch_target_bytes;
        pending.bytes_by_type[quota_type_idx] += batch_target_bytes;
        target_quota_reservation.bytes = batch_target_bytes;
    }
    if (quota_lock.owns_lock()) {
        quota_lock.unlock();
    }

    // ---- phase 1: allocate destination specs in size groups ----
    auto indexer = meta_indexer_manager_ ? meta_indexer_manager_->GetMetaIndexer(first_req.instance_id) : nullptr;
    if (!indexer) {
        release_all_preparing();
        return collect_results();
    }
    auto dst_backend =
        data_storage_manager_ ? data_storage_manager_->GetDataStorageBackend(first_req.dst_storage_name) : nullptr;
    if (!dst_backend) {
        release_all_preparing();
        return collect_results();
    }
    const DataStorageType dst_type = dst_backend->GetType();
    if (quota_shard != nullptr && ToIndex(ToBaseType(dst_type)) != quota_type_idx) {
        KVCM_LOG_WARN("[%s] migration target %s changed quota type during admission",
                      trace_id.c_str(),
                      first_req.dst_storage_name.c_str());
        release_all_preparing();
        return collect_results();
    }

    struct CreateEntry {
        std::size_t item_idx;
        std::size_t spec_idx;
        DataStorageUri src_uri;
    };
    // File backends pack equal-sized keys together regardless of their original writer.
    const bool group_by_session = IsTairMempoolStorageType(dst_type);
    const std::string no_session;
    std::unordered_map<std::string, std::unordered_map<std::uint64_t, std::size_t>> create_group_indices;
    // Dispatch groups in first-seen order. Each request key and its entry share the same indexes.
    std::vector<DataStorageCreateRequest> create_requests;
    std::vector<std::vector<CreateEntry>> create_entries;

    for (std::size_t i = 0; i < items.size(); ++i) {
        auto &item = items[i];
        if (!item.eligible) {
            continue;
        }
        auto &req = item.request;
        // dst_key 必须携带任务级唯一标识。否则同一 (instance, block, spec) 的第二次复制会
        // 向后端请求同一个 key，而按 key 派生地址的后端会返回同一个 GA；单 location 模型下
        // 源已采纳该地址，重放就会把活数据当成目标去删除。滚动排空（接收副本的节点随后排空）
        // 正是这个重放场景。用 "_" 而非 "/" 连接：按路径派生地址的后端会把 "/" 当成目录层，
        // 既与写路径分配的同名文件冲突，又在 Delete 后留下无法回收的空目录。
        const std::string task_nonce = StringUtil::GenerateRandomString(8);
        const auto &session = group_by_session ? req.allocation_session_id : no_session;
        item.dst_specs.reserve(req.src_specs.size());
        for (std::size_t s = 0; s < req.src_specs.size(); ++s) {
            DataStorageUri src_uri(req.src_specs[s].uri());
            if (!src_uri.Valid()) {
                item.MarkFailed(EC_ERROR);
                break;
            }
            const auto spec_size_result = ParsePositiveUriSize(src_uri);
            if (!spec_size_result.has_value()) {
                item.MarkFailed(EC_BADARGS);
                break;
            }
            const auto [group_it, inserted] =
                create_group_indices[session].try_emplace(*spec_size_result, create_requests.size());
            if (inserted) {
                create_requests.push_back({{}, static_cast<std::size_t>(*spec_size_result), session});
                create_entries.emplace_back();
            }
            const auto group_idx = group_it->second;
            create_requests[group_idx].keys.push_back(req.instance_id + "/" + req.src_specs[s].name() + "/" +
                                                       StringUtil::Uint64ToHex(req.block_key) + "_" + task_nonce);
            create_entries[group_idx].push_back({i, s, std::move(src_uri)});
        }
    }

    auto batch_ctx = std::make_shared<RequestContext>(trace_id.empty() ? "migration_batch_prepare" : trace_id);
    std::vector<DataStorageUri> unowned_created_uris;
    const auto collect_unowned_uris = [&](const DataStorageCreateResult &results) {
        for (const auto &[ec, uri] : results) {
            if (ec == EC_OK) {
                unowned_created_uris.push_back(uri);
            }
        }
    };
    const auto apply_create_group = [&](std::size_t group_idx, const DataStorageCreateResult &create_results) {
        const auto &entries = create_entries[group_idx];
        if (create_results.size() != entries.size()) {
            KVCM_LOG_WARN("[%s] batch Create returned unexpected result count on storage %s for size %zu: expected "
                          "%zu, got %zu; rolling back the entire group",
                          trace_id.c_str(),
                          first_req.dst_storage_name.c_str(),
                          create_requests[group_idx].size_per_key,
                          entries.size(),
                          create_results.size());
            // An empty result also covers groups skipped after a backend failure. Neither skipped groups nor a
            // partial prefix of a malformed group can complete a destination location.
            collect_unowned_uris(create_results);
            for (const auto &entry : entries) {
                items[entry.item_idx].MarkFailed(EC_ERROR);
            }
            return;
        }
        for (std::size_t j = 0; j < entries.size(); ++j) {
            const auto &e = entries[j];
            auto &item = items[e.item_idx];
            if (!item.eligible) {
                // 该 block 已被其他 spec 的失败标记 ineligible；本 spec 若已成功分配，
                // 需补删（否则永不进 dst_uris，rollback 漏删）。
                if (create_results[j].first == EC_OK) {
                    unowned_created_uris.push_back(create_results[j].second);
                }
                continue;
            }
            if (create_results[j].first == EC_OK) {
                item.src_uris.push_back(e.src_uri);
                item.dst_uris.push_back(create_results[j].second);
                const auto &src_spec = item.request.src_specs[e.spec_idx];
                item.spec_names.push_back(src_spec.name());
                LocationSpec dst_spec(src_spec.name_id(), create_results[j].second.ToUriString());
                dst_spec.set_checksum(src_spec.checksum());
                item.dst_specs.push_back(std::move(dst_spec));
            } else {
                item.MarkFailed(EC_ERROR);
            }
        }
    };
    if (create_requests.size() == 1) {
        const auto &request = create_requests.front();
        batch_ctx->set_allocation_session_id(request.allocation_session_id);
        const auto results = data_storage_manager_->Create(
            batch_ctx.get(), first_req.dst_storage_name, request.keys, request.size_per_key, nullptr);
        apply_create_group(0, results);
    } else if (!create_requests.empty()) {
        const auto results =
            data_storage_manager_->CreateBatch(batch_ctx.get(), first_req.dst_storage_name, create_requests, nullptr);
        if (results.size() != create_requests.size()) {
            KVCM_LOG_WARN("[%s] CreateBatch returned unexpected group count on storage %s: expected %zu, got %zu; "
                          "rolling back the entire batch",
                          trace_id.c_str(),
                          first_req.dst_storage_name.c_str(),
                          create_requests.size(),
                          results.size());
            // No group can be trusted to line up with its request, including an apparently valid prefix.
            for (const auto &group : results) {
                collect_unowned_uris(group);
            }
            for (auto &item : items) {
                if (item.eligible) {
                    item.MarkFailed(EC_ERROR);
                }
            }
        } else {
            for (std::size_t group_idx = 0; group_idx < results.size(); ++group_idx) {
                apply_create_group(group_idx, results[group_idx]);
            }
        }
    }
    if (!unowned_created_uris.empty() && primary_epoch_guard_.IsCurrent(primary_epoch)) {
        data_storage_manager_->Delete(batch_ctx.get(), first_req.dst_storage_name, unowned_created_uris, nullptr);
    }

    // 回滚 Create 部分失败的 block 的已分配 URI
    for (auto &item : items) {
        if (item.eligible) {
            continue;
        }
        if (!item.dst_uris.empty() && primary_epoch_guard_.IsCurrent(primary_epoch)) {
            data_storage_manager_->Delete(batch_ctx.get(), item.request.dst_storage_name, item.dst_uris, nullptr);
            item.dst_uris.clear();
            item.src_uris.clear();
            item.dst_specs.clear();
        }
        release_preparing(item);
    }

    // 收集成功 Create 的 block → batch AddLocation
    // add_items[k] 显式对应 add_block_keys[k]/add_locations[k]，并用于接回 add_results[k]。
    std::vector<BatchCopyItem *> add_items;
    std::vector<int64_t> add_block_keys;
    CacheLocationVector add_locations;
    LocationIdVector metadata_source_ids;
    for (auto &item : items) {
        if (!item.eligible) {
            continue;
        }
        if (item.dst_specs.size() != item.request.src_specs.size()) {
            // spec 数不对（Create 返回的结果数和请求数不匹配）
            if (!item.dst_uris.empty() && primary_epoch_guard_.IsCurrent(primary_epoch)) {
                data_storage_manager_->Delete(batch_ctx.get(), item.request.dst_storage_name, item.dst_uris, nullptr);
            }
            item.MarkFailed(EC_ERROR);
            release_preparing(item);
            continue;
        }
        auto dst_loc = std::make_shared<CacheLocation>();
        dst_loc->set_type(dst_type);
        dst_loc->set_spec_size(item.dst_specs.size());
        dst_loc->set_location_specs(std::move(item.dst_specs));
        add_items.push_back(&item);
        add_block_keys.push_back(item.request.block_key);
        metadata_source_ids.push_back(item.request.src_location_id);
        add_locations.push_back(std::move(dst_loc));
    }

    flush_target_quota_releases();

    // ---- phase 2+3: batch AddLocation + bind preparing reservations + executor Submit ----
    if (!add_block_keys.empty()) {
        MetaSearcher meta_searcher(indexer);
        std::vector<MetaSearcher::AddLocationResult> add_results;
        if (!primary_epoch_guard_.IsCurrent(primary_epoch)) {
            release_all_preparing();
            return std::vector<ErrorCode>(items.size(), EC_ERROR);
        }
        ErrorCode add_ec = meta_searcher.BatchAddLocation(
            batch_ctx.get(), add_block_keys, add_locations, add_results, metadata_source_ids);
        if (!primary_epoch_guard_.IsCurrent(primary_epoch)) {
            release_all_preparing();
            return std::vector<ErrorCode>(items.size(), EC_ERROR);
        }
        if (add_results.size() != add_items.size()) {
            KVCM_LOG_WARN("[%s] BatchAddLocation returned unexpected result count for migration batch: expected %zu, "
                          "got %zu, aggregate ec %d; retaining allocated URIs",
                          trace_id.c_str(),
                          add_items.size(),
                          add_results.size(),
                          add_ec);
            for (auto *item : add_items) {
                item->MarkFailed(EC_MISMATCH);
            }
            release_all_preparing();
            return collect_results();
        }
        if (add_ec != EC_OK) {
            KVCM_LOG_WARN("[%s] BatchAddLocation partially failed for migration batch, aggregate ec %d",
                          trace_id.c_str(),
                          add_ec);
        }

        // ---- phase 3a: 先为整个批次绑定 location_id，再做任何逐项 mark 查询/submit ----
        // BatchAddLocation 一次公开全部 WRITING；若仍在逐项循环里绑定，后半批会继续暴露宽泛窗口。
        std::vector<BatchCopyItem *> bind_items;
        bind_items.reserve(add_items.size());
        std::vector<AddLocationRollbackItem> rollback_items;
        std::vector<BatchCopyItem *> rollback_add_items;
        for (std::size_t k = 0; k < add_items.size(); ++k) {
            auto &item = *add_items[k];
            const auto &add_result = add_results[k];
            if (!item.eligible || add_result.ec != EC_OK || add_result.location_id.empty()) {
                const ErrorCode item_ec = add_result.ec == EC_OK ? EC_MISMATCH : add_result.ec;
                rollback_items.push_back({item.request.block_key,
                                          item.request.dst_storage_name,
                                          item.dst_uris,
                                          item_ec,
                                          add_result.location_id,
                                          item.context.copy_task_id});
                item.dst_uris.clear();
                item.MarkFailed(item_ec);
                rollback_add_items.push_back(&item);
                continue;
            }
            // BatchAddLocation has published these bytes to the usage counters.
            retire_target_quota(item);
            auto &req = item.request;
            CopyTaskContext &ctx = item.context;
            ctx.primary_epoch = primary_epoch;
            ctx.instance_group_name = req.instance_group_name;
            ctx.instance_id = req.instance_id;
            ctx.block_key = req.block_key;
            ctx.src_location_id = req.src_location_id;
            ctx.src_create_time = req.src_create_time;
            ctx.src_storage_name = req.src_storage_name;
            ctx.dst_storage_name = req.dst_storage_name;
            ctx.dst_location_id = add_result.location_id;
            ctx.retention = req.retention;
            ctx.copy_execution_mode = req.copy_execution_mode;
            ctx.async_operation_id = req.async_operation_id;
            ctx.async_credit_active = item.async_credit_active;
            ctx.total_bytes = item.total_bytes;
            ctx.is_replica_request = req.is_replica_request;
            ctx.replica_generation = req.replica_generation;
            if (req.is_replica_request) {
                ctx.moved_specs = req.src_specs;
            }
            bind_items.push_back(&item);
        }
        flush_target_quota_releases();
        if (!rollback_items.empty()) {
            RollbackAddedLocations(batch_ctx.get(),
                                   trace_id,
                                   first_req.instance_id,
                                   indexer,
                                   data_storage_manager_,
                                   schedule_plan_executor_,
                                   primary_epoch_guard_,
                                   primary_epoch,
                                   rollback_items);
            for (auto *item : rollback_add_items) {
                release_preparing(*item);
            }
            flush_target_quota_releases();
        }
        {
            std::lock_guard<std::mutex> lock(task_mutex_);
            for (auto *item : bind_items) {
                // UpdatePreparingTaskLocked copies from const&, so item.context stays available for executor
                // submission, target cleanup and event fields after the active reservation is updated.
                item->target_bound = UpdatePreparingTaskLocked(item->context);
            }
        }
        // 与单条 Submit 保持相同边界：phase-3 失败只保证先提交基于精确 location id 的异步删除，
        // 再释放 reservation；逐项 ownership 收拢不把该既有异步清理改成同步等待。
        for (auto *item : bind_items) {
            if (item->target_bound) {
                continue;
            }
            SubmitTargetLocationDelete(item->context);
            item->MarkFailed(EC_ERROR);
            release_preparing(*item);
        }

        std::vector<CacheLocationCopyRequest> sync_requests;
        std::vector<std::pair<BatchCopyItem *, std::shared_ptr<CopyReady>>> sync_items;
        // ---- phase 3b: 逐项补齐提交快照、转 kRunning、提交 executor ----
        for (auto *item : bind_items) {
            if (!item->eligible || !item->target_bound) {
                continue;
            }
            auto &req = item->request;
            CopyTaskContext &ctx = item->context;
            ctx.submit_time = std::chrono::steady_clock::now();
            // 仅绑定与本次 Copy 目标一致的 mark；其他目标的 mark 必须保留。
            {
                std::vector<MarkQueryResult> mark_snap;
                const auto mark_ec = BatchGetTieredWriteTargets(req.instance_id, {req.block_key}, mark_snap);
                if (mark_ec == EC_OK && !mark_snap.empty() && mark_snap[0].HasValidMark() &&
                    mark_snap[0].target == ctx.dst_storage_name) {
                    ctx.mark_target = mark_snap[0].target;
                    ctx.mark_deadline_ms = mark_snap[0].deadline_ms;
                }
            }

            bool task_running = false;
            {
                std::lock_guard<std::mutex> lock(task_mutex_);
                task_running = UpdatePreparingTaskLocked(ctx) && MarkTaskRunningLocked(ctx.instance_id, ctx.block_key);
                if (task_running) {
                    item->reservation_active = false; // 已成为正式 active task，不能再由 preparing guard 清理
                    item->async_credit_active = false; // credit ownership moved into the active task context
                }
            }
            if (!task_running) {
                if (ctx.copy_execution_mode == MigrationCopyExecutionMode::ASYNC_REQUIRED) {
                    item->reservation_active = false;
                    item->async_credit_active = false;
                    CompleteCopyTaskAsFailed(ctx, "task_activation_failed_before_submit", false);
                } else {
                    SubmitTargetLocationDelete(ctx);
                    item->MarkFailed(EC_ERROR);
                    release_preparing(*item);
                }
                item->MarkFailed(EC_ERROR);
                continue;
            }

            LogReplicationAudit(
                "copy_mapping", ctx.instance_id, ctx.block_key, trace_id, [&](ReplicationAuditWriter &writer) {
                    AuditCopyMapping(writer,
                                     ctx.src_location_id,
                                     ctx.dst_location_id,
                                     item->src_uris,
                                     item->dst_uris,
                                     item->spec_names);
                });
            CacheLocationCopyRequest copy_req;
            copy_req.instance_id = ctx.instance_id;
            copy_req.block_key = ctx.block_key;
            copy_req.exec_storage_name = ctx.src_storage_name;
            copy_req.src_uris = std::move(item->src_uris);
            copy_req.dst_uris = std::move(item->dst_uris);
            auto ready = AttachCopyReadiness(copy_req);

            if (ctx.copy_execution_mode != MigrationCopyExecutionMode::ASYNC_REQUIRED) {
                copy_req.total_bytes = ctx.total_bytes;
                sync_requests.push_back(std::move(copy_req));
                sync_items.emplace_back(item, std::move(ready));
                continue;
            }
            auto async_submit =
                schedule_plan_executor_->SubmitAsyncCopy(copy_req, ctx.async_operation_id, req.async_copy_options);
            auto future = std::move(async_submit.future);
            if (!async_submit.submit_result.accepted) {
                if (async_submit.submit_result.acceptance_unknown) {
                    OnTaskUnknown(ctx.instance_id,
                                  ctx.block_key,
                                  async_submit.submit_result.detail.empty() ? "copy_submit_acceptance_unknown"
                                                                            : async_submit.submit_result.detail,
                                  false);
                } else {
                    OnTaskFailedInternal(ctx.instance_id,
                                         ctx.block_key,
                                         async_submit.submit_result.detail.empty() ? "copy_submit_rejected"
                                                                                   : async_submit.submit_result.detail,
                                         false);
                }
                item->MarkFailed(async_submit.submit_result.status);
                continue;
            }
            RecordCopySubmission(ctx, trace_id);
            if (!future.valid()) {
                // Acceptance does not prove that the remote writer drained.
                OnTaskUnknown(ctx.instance_id, ctx.block_key, "copy_submit_invalid_future_after_acceptance");
                item->MarkFailed(EC_ERROR);
                continue;
            }
            RegisterCopyCompletion(ready, ctx, std::move(future));

            item->result = EC_OK;
        }
        auto sync_futures =
            schedule_plan_executor_->SubmitCopyBatch(sync_requests, copy_batch_max_uris_, copy_batch_max_bytes_);
        for (size_t i = 0; i < sync_items.size(); ++i) {
            auto &[item_ptr, ready] = sync_items[i];
            auto &item = *item_ptr;
            auto &ctx = item.context;
            if (!sync_futures[i].valid()) {
                CompleteCopyTaskAsFailed(ctx, "copy_batch_invalid_future", false);
                item.MarkFailed(EC_ERROR);
                continue;
            }
            RecordCopySubmission(ctx, trace_id);
            RegisterCopyCompletion(ready, ctx, std::move(sync_futures[i]));
            item.result = EC_OK;
        }
    } // if (!add_block_keys.empty())

    // 防御性收口：正常路径此时只剩已转 kRunning 的 task（reservation_active=false）。任何遗漏的
    // preparing item 都不应泄漏到函数返回之后。
    release_all_preparing();
    return collect_results();
}

bool MigrationManager::IsSourceLocationServing(const CopyTaskContext &ctx) const {
    auto indexer = meta_indexer_manager_ ? meta_indexer_manager_->GetMetaIndexer(ctx.instance_id) : nullptr;
    if (!indexer) {
        return false;
    }

    MetaSearcher meta_searcher(indexer);
    auto rc = std::make_shared<RequestContext>("migration_check_source");
    std::vector<CacheLocationMap> location_maps;
    BlockMask empty_mask;
    ErrorCode ec = meta_searcher.BatchGetLocation(rc.get(), {ctx.block_key}, empty_mask, location_maps);
    if (ec != EC_OK || location_maps.empty()) {
        return false;
    }
    auto iter = location_maps[0].find(ctx.src_location_id);
    if (iter == location_maps[0].end() || iter->second == nullptr) {
        return false;
    }
    // id + status + create_time 三者同时匹配，防止 id 复用导致误判新 location 为原始源。
    return iter->second->status() == CLS_SERVING && iter->second->create_time() == ctx.src_create_time;
}

void MigrationManager::RecordCopySubmission(const CopyTaskContext &ctx, const std::string &trace_id) {
    LogReplicationAudit(
        "copy_submitted", ctx.instance_id, ctx.block_key, trace_id, [&](ReplicationAuditWriter &writer) {
            AuditString(writer, "src_location_id", ctx.src_location_id);
            AuditString(writer, "dst_location_id", ctx.dst_location_id);
            AuditString(writer, "bytes", std::to_string(ctx.total_bytes));
        });
    // Record acceptance before exposing the future to the completion consumer.
    stat_copy_submitted_.fetch_add(1, std::memory_order_relaxed);
    if (metrics_enabled_) {
        if (ctx.is_replica_request) {
            ++m_replication_tasks_submitted_total_;
        } else {
            ++m_tasks_submitted_total_;
        }
        data_storage_manager_->RecordWriteBytes(ctx.dst_storage_name, ctx.total_bytes);
    }
    if (event_manager_ != nullptr) {
        auto ev = std::make_shared<MigrationSubmittedEvent>(ctx.instance_id);
        ev->SetEventTriggerTime();
        ev->SetAdditionalArgs(ctx.block_key, ctx.src_storage_name, ctx.dst_storage_name, trace_id);
        event_manager_->Publish(ev);
    }
}

void MigrationManager::CompleteCopyTaskAsUnknown(const CopyTaskContext &ctx,
                                                 const std::string &fail_reason,
                                                 bool record_completion) {
    if (ctx.copy_execution_mode == MigrationCopyExecutionMode::ASYNC_REQUIRED) {
        stat_async_copy_unknown_.fetch_add(1, std::memory_order_relaxed);
    }
    // UNKNOWN is not proof of drain. Submit one ordinary deletion attempt;
    // PACE must protect any allocation still used by I/O. Released Copy credit
    // does not imply that the target allocation has been freed.
    return CompleteCopyTaskAsFailed(ctx, fail_reason, record_completion);
}

void MigrationManager::CompleteCopyTaskAsFailed(const CopyTaskContext &ctx,
                                                const std::string &fail_reason,
                                                bool record_completion,
                                                bool notify_replica_failure) {
    SubmitTargetLocationDelete(ctx);
    FinishCopyTaskAsFailed(ctx, fail_reason, record_completion, notify_replica_failure);
}

void MigrationManager::SetReplicaMarkReleaseCallback(ReplicaMarkReleaseCallback callback) {
    std::lock_guard<std::mutex> lock(replica_mark_cb_mutex_);
    replica_mark_release_cb_ = std::move(callback);
}

void MigrationManager::NotifyReplicaMarkRelease(const CopyTaskContext &ctx) {
    ReplicaMarkReleaseCallback callback;
    {
        std::lock_guard<std::mutex> lock(replica_mark_cb_mutex_);
        callback = replica_mark_release_cb_;
    }
    if (callback) {
        callback(ctx.instance_id, ctx.block_key, ctx.src_location_id, ctx.replica_generation);
    }
}

void MigrationManager::FinishCopyTaskAsFailed(const CopyTaskContext &ctx,
                                              const std::string &fail_reason,
                                              bool record_completion,
                                              bool notify_replica_failure) {
    LogReplicationAudit(record_completion ? "copy_failed" : "copy_rejected",
                        ctx.instance_id,
                        ctx.block_key,
                        "",
                        [&](ReplicationAuditWriter &writer) {
                            AuditString(writer, "src_location_id", ctx.src_location_id);
                            AuditString(writer, "dst_location_id", ctx.dst_location_id);
                            AuditString(writer, "reason", fail_reason);
                        });
    ReleaseAsyncCopyCredit(ctx);
    {
        std::lock_guard<std::mutex> lock(task_mutex_);
        RemoveActiveTaskLocked(ctx.instance_id, ctx.block_key);
    }
    if (!record_completion) {
        KVCM_LOG_WARN("migration rejected before acceptance: instance %s block_key %lld reason %s",
                      ctx.instance_id.c_str(),
                      static_cast<long long>(ctx.block_key),
                      fail_reason.c_str());
        return;
    }
    stat_copy_failed_.fetch_add(1, std::memory_order_relaxed);
    // 失败路径也填真实 duration（提交到失败的耗时），而非硬编码 0，
    // 便于区分"快速失败"与"跑很久才失败"。
    const int64_t duration_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - ctx.submit_time)
            .count();
    if (metrics_enabled_) {
        if (ctx.is_replica_request) {
            ++m_replication_tasks_completed_failed_;
        } else {
            ++m_tasks_completed_failed_;
        }
    }
    if (ctx.is_replica_request && notify_replica_failure) {
        // 受理后失败：通知触发器释放去重键，让后续读能重新触发复制（受理≠复制成功）。
        // notify_replica_failure=false 的路径（promotion_sync_unconfirmed）副本已存在，不通知。
        NotifyReplicaMarkRelease(ctx);
    }
    if (event_manager_ != nullptr) {
        auto ev = std::make_shared<MigrationCompletedEvent>(ctx.instance_id);
        ev->SetEventTriggerTime();
        ev->SetAdditionalArgs(ctx.block_key,
                              ctx.src_storage_name,
                              ctx.dst_storage_name,
                              duration_ms,
                              ctx.total_bytes,
                              false,
                              fail_reason);
        event_manager_->Publish(ev);
    }
    KVCM_LOG_WARN("migration failed: instance %s block_key %lld dst_loc %s reason %s",
                  ctx.instance_id.c_str(),
                  static_cast<long long>(ctx.block_key),
                  ctx.dst_location_id.c_str(),
                  fail_reason.c_str());
}

bool MigrationManager::RetireReplicaTombstone(const std::shared_ptr<MetaIndexer> &indexer,
                                              RequestContext *request_context,
                                              const CopyTaskContext &ctx,
                                              const CacheLocationConstPtr &tombstone,
                                              const MetaSearcher::AdoptReplicaResult &evidence) {
    constexpr int kMaxAttempts = 3;
    ErrorCode last_ec = EC_UNKNOWN;
    for (int attempt = 0; attempt < kMaxAttempts; ++attempt) {
        if (!primary_epoch_guard_.IsCurrent(ctx.primary_epoch)) {
            return false;
        }
        last_ec =
            indexer->RetireLocationTombstone(request_context, ctx.block_key, *tombstone, evidence.tombstone_bytes);
        if (last_ec == EC_OK) {
            return true;
        }
        if (last_ec != EC_TIMEOUT && last_ec != EC_ERROR && last_ec != EC_IO_ERROR) {
            break;
        }
    }
    LogReplicationAudit(
        "replica_target_retire_pending", ctx.instance_id, ctx.block_key, "", [&](ReplicationAuditWriter &writer) {
            AuditString(writer, "src_location_id", ctx.src_location_id);
            AuditString(writer, "tombstone_location_id", ctx.dst_location_id);
            writer.Key("tombstone_bytes");
            writer.Uint64(evidence.tombstone_bytes);
            writer.Key("error_code");
            writer.Int(static_cast<int>(last_ec));
        });
    KVCM_LOG_WARN("replica tombstone retire pending, instance %s block_key %lld tombstone %s ec %d bytes %llu",
                  ctx.instance_id.c_str(),
                  static_cast<long long>(ctx.block_key),
                  ctx.dst_location_id.c_str(),
                  static_cast<int>(last_ec),
                  static_cast<unsigned long long>(evidence.tombstone_bytes));
    return false;
}

namespace {
bool SourceMatchesReplicaSpecs(const CacheLocation &source,
                               const std::vector<LocationSpec> &present,
                               const std::vector<LocationSpec> &absent) {
    for (const auto &spec : present) {
        bool found = false;
        for (size_t i = 0; i < source.SpecCount(); ++i) {
            if (source.SpecNameId(i) == spec.name_id() && source.SpecUriString(i) == spec.uri()) {
                found = true;
                break;
            }
        }
        if (!found) {
            return false;
        }
    }
    for (const auto &other : absent) {
        for (size_t i = 0; i < source.SpecCount(); ++i) {
            if (source.SpecNameId(i) == other.name_id() && source.SpecUriString(i) == other.uri()) {
                return false;
            }
        }
    }
    return true;
}

bool TombstoneHoldsAbandonedSpecs(const CacheLocation &tombstone, const std::vector<LocationSpec> &abandoned) {
    if (tombstone.status() != CLS_DELETING || tombstone.SpecCount() != abandoned.size()) {
        return false;
    }
    for (const auto &old : abandoned) {
        bool found = false;
        for (size_t i = 0; i < tombstone.SpecCount(); ++i) {
            if (tombstone.SpecNameId(i) == old.name_id() && tombstone.SpecUriString(i) == old.uri()) {
                found = true;
                break;
            }
        }
        if (!found) {
            return false;
        }
    }
    return true;
}
} // namespace

bool MigrationManager::ReplicaSwapProven(const std::shared_ptr<MetaIndexer> &indexer,
                                         RequestContext *request_context,
                                         const CopyTaskContext &ctx,
                                         const MetaSearcher::AdoptReplicaResult &evidence,
                                         bool &tombstone_present) {
    tombstone_present = false;
    // 证据必须与被搬名字一一对应。偏短的证据会让下面的逐项比对空过缺失的名字，
    // 从而为一个不覆盖整个 block 的源出具证明。证明不依赖产出方的完整性。
    if (evidence.adopted_specs.empty() || evidence.adopted_specs.size() != ctx.moved_specs.size()) {
        return false;
    }
    // Sync 只等待已入队的写；它不能证明入队，但能确保已入队的写落地，随后的权威读回
    // 才是正面证明。两行一次读回，避免看到撕裂对。
    if (!indexer->Sync({ctx.block_key})) {
        return false;
    }
    CacheLocationMapVector maps;
    const auto read = indexer->GetLocationsFromPrimary(request_context, {ctx.block_key}, maps);
    if (read.ec != EC_OK || maps.empty()) {
        return false;
    }
    const auto &map = maps[0];
    const auto src_it = map.find(ctx.src_location_id);
    if (src_it == map.end() || !src_it->second || src_it->second->status() != CLS_SERVING ||
        src_it->second->create_time() != ctx.src_create_time) {
        return false;
    }
    if (!SourceMatchesReplicaSpecs(*src_it->second, evidence.adopted_specs, ctx.moved_specs)) {
        return false;
    }
    const auto dst_it = map.find(ctx.dst_location_id);
    if (dst_it == map.end() || !dst_it->second) {
        return true; // tombstone 已退休
    }
    tombstone_present = true;
    return TombstoneHoldsAbandonedSpecs(*dst_it->second, ctx.moved_specs);
}

bool MigrationManager::HotReplicaSwapConverged(const std::shared_ptr<MetaIndexer> &indexer,
                                               RequestContext *request_context,
                                               const CopyTaskContext &ctx,
                                               const MetaSearcher::AdoptReplicaResult &evidence,
                                               CacheLocationConstPtr *out_tombstone) {
    if (evidence.adopted_specs.empty() || evidence.adopted_specs.size() != ctx.moved_specs.size()) {
        return false;
    }
    CacheLocationMapVector maps;
    const auto read = indexer->GetLocationMapsForMaintenance(request_context, {ctx.block_key}, maps);
    if (read.ec != EC_OK || maps.empty()) {
        return false;
    }
    const auto &map = maps[0];
    const auto src_it = map.find(ctx.src_location_id);
    if (src_it == map.end() || !src_it->second || src_it->second->status() != CLS_SERVING ||
        src_it->second->create_time() != ctx.src_create_time) {
        return false;
    }
    if (!SourceMatchesReplicaSpecs(*src_it->second, evidence.adopted_specs, ctx.moved_specs)) {
        return false;
    }
    const auto dst_it = map.find(ctx.dst_location_id);
    const auto tombstone = dst_it == map.end() ? nullptr : dst_it->second;
    if (tombstone && !TombstoneHoldsAbandonedSpecs(*tombstone, ctx.moved_specs)) {
        return false;
    }
    if (out_tombstone != nullptr) {
        *out_tombstone = tombstone;
    }
    return true;
}

MigrationManager::ReplicaSwapResolution
MigrationManager::ResolveReplicaSwap(MetaSearcher &meta_searcher,
                                     const std::shared_ptr<MetaIndexer> &indexer,
                                     RequestContext *request_context,
                                     const CopyTaskContext &ctx,
                                     const MetaSearcher::AdoptReplicaResult &evidence) {
    if (evidence.adopted_specs.empty() || evidence.adopted_specs.size() != ctx.moved_specs.size()) {
        return ReplicaSwapResolution::kUnresolved;
    }
    constexpr int kMaxConvergeAttempts = 3;
    for (int attempt = 0; attempt <= kMaxConvergeAttempts; ++attempt) {
        bool tombstone_present = false;
        const bool proven = ReplicaSwapProven(indexer, request_context, ctx, evidence, tombstone_present);
        CacheLocationConstPtr hot_tombstone;
        const bool hot_converged = HotReplicaSwapConverged(indexer, request_context, ctx, evidence, &hot_tombstone);
        if (proven && hot_converged) {
            // An absent hot row cannot authorize deletion of a row that remains in the primary.
            const bool retired = hot_tombstone
                                     ? RetireReplicaTombstone(indexer, request_context, ctx, hot_tombstone, evidence)
                                     : !tombstone_present;
            return retired ? ReplicaSwapResolution::kResolved : ReplicaSwapResolution::kRetirementPending;
        }
        if (attempt == kMaxConvergeAttempts || !primary_epoch_guard_.IsCurrent(ctx.primary_epoch)) {
            break;
        }
        // Replay requires both original rows to remain valid at the persistent write.
        MetaSearcher::AdoptReplicaTask force;
        force.src_location_id = ctx.src_location_id;
        force.dst_location_id = ctx.dst_location_id;
        force.src_create_time = ctx.src_create_time;
        force.moved_specs = ctx.moved_specs;
        force.force_swap = true;
        force.replacement_specs = evidence.adopted_specs;
        std::vector<MetaSearcher::AdoptReplicaResult> results;
        meta_searcher.BatchAdoptReplicaSpecs(request_context, {ctx.block_key}, {force}, results);
        // 写结果不确定时不中断：下一轮重新读回判别，可能已落地。
    }
    return ReplicaSwapResolution::kUnresolved;
}

void MigrationManager::RetainUnresolvedReplicaLocked(const CopyTaskContext &ctx) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
    auto inst_it = active_tasks_by_instance_.find(ctx.instance_id);
    if (inst_it != active_tasks_by_instance_.end()) {
        auto task_it = inst_it->second.find(ctx.block_key);
        if (task_it != inst_it->second.end()) {
            task_it->second.state = CopyTaskState::kUnresolvedReplica;
            task_it->second.replica_swap_unresolved = true;
            task_it->second.replica_evidence = ctx.replica_evidence;
            task_it->second.replica_retirement_pending = ctx.replica_retirement_pending;
            task_it->second.next_resolve_attempt = deadline;
            // 重新标记未解决即开启一轮新的收敛生命周期。
            task_it->second.replica_resolve_in_flight = false;
            task_it->second.replica_resolve_attempts = 0;
            return;
        }
    }
    CopyTaskContext retained = ctx;
    retained.state = CopyTaskState::kUnresolvedReplica;
    retained.replica_swap_unresolved = true;
    retained.next_resolve_attempt = deadline;
    InsertActiveTaskLocked(std::move(retained));
}

void MigrationManager::ScheduleUnresolvedReplicaResolution(std::uint64_t generation) {
    if (!schedule_plan_executor_) {
        return;
    }
    {
        std::lock_guard lock(task_mutex_);
        if (!accepting_copy_submissions_.load(std::memory_order_acquire) ||
            copy_submission_generation_.load(std::memory_order_acquire) != generation ||
            scheduled_replica_resolution_generation_ == generation) {
            return;
        }
        scheduled_replica_resolution_generation_ = generation;
    }
    if (!schedule_plan_executor_->SubmitTask(
            ScheduleTaskClass::kSystem,
            [owner = weak_from_this(), generation]() {
                if (auto self = owner.lock()) {
                    try {
                        self->ProcessUnresolvedReplicaSwaps(generation);
                    } catch (...) {
                        std::lock_guard lock(self->task_mutex_);
                        if (self->scheduled_replica_resolution_generation_ == generation) {
                            self->scheduled_replica_resolution_generation_.reset();
                        }
                        throw;
                    }
                }
            },
            std::chrono::milliseconds(200))) {
        std::lock_guard lock(task_mutex_);
        if (scheduled_replica_resolution_generation_ == generation) {
            scheduled_replica_resolution_generation_.reset();
        }
    }
}

void MigrationManager::ProcessUnresolvedReplicaSwaps(std::uint64_t generation) {
    const auto is_current = [&]() {
        return accepting_copy_submissions_.load(std::memory_order_acquire) &&
               copy_submission_generation_.load(std::memory_order_acquire) == generation;
    };
    if (!is_current()) {
        return;
    }
    // Stop takes the exclusive lock before it detaches the leader's state.
    std::shared_lock lifecycle_lock(copy_submission_lifecycle_mutex_);
    if (!is_current()) {
        return;
    }
    std::vector<CopyTaskContext> due;
    {
        std::lock_guard<std::mutex> lock(task_mutex_);
        const auto now = std::chrono::steady_clock::now();
        for (auto &instance_pair : active_tasks_by_instance_) {
            for (auto &task_pair : instance_pair.second) {
                CopyTaskContext &task = task_pair.second;
                if (!task.replica_swap_unresolved || task.replica_resolve_in_flight ||
                    task.next_resolve_attempt > now) {
                    continue;
                }
                if (task.replica_resolve_attempts >= 5) {
                    task.next_resolve_attempt = now + std::chrono::seconds(5);
                } else {
                    task.next_resolve_attempt = now + std::chrono::milliseconds(200);
                }
                ++task.replica_resolve_attempts;
                task.replica_resolve_in_flight = true;
                due.push_back(task);
            }
        }
    }
    bool any_left = false;
    std::vector<CopyTaskContext> release_mark_tasks;
    for (const auto &ctx : due) {
        if (!is_current()) {
            return;
        }
        auto indexer = GetIndexer(ctx.instance_id);
        if (!indexer) {
            // instance 已消失：围栏无对象可保护，直接收回。
            std::lock_guard<std::mutex> lock(task_mutex_);
            auto inst_it = active_tasks_by_instance_.find(ctx.instance_id);
            if (inst_it != active_tasks_by_instance_.end()) {
                auto task_it = inst_it->second.find(ctx.block_key);
                if (task_it != inst_it->second.end() && task_it->second.replica_swap_unresolved &&
                    task_it->second.copy_task_id == ctx.copy_task_id &&
                    task_it->second.src_location_id == ctx.src_location_id &&
                    task_it->second.dst_location_id == ctx.dst_location_id) {
                    RemoveActiveTaskLocked(ctx.instance_id, ctx.block_key);
                }
            }
            continue;
        }
        MetaSearcher meta_searcher(indexer);
        auto rc = std::make_shared<RequestContext>("replica_swap_resolve");
        const auto resolution = ResolveReplicaSwap(meta_searcher, indexer, rc.get(), ctx, ctx.replica_evidence);
        const bool resolved = resolution == ReplicaSwapResolution::kResolved;
        const bool retirement_pending =
            ctx.replica_retirement_pending || resolution == ReplicaSwapResolution::kRetirementPending;
        const bool hot_converged = !resolved && HotReplicaSwapConverged(indexer, rc.get(), ctx, ctx.replica_evidence);
        const LocationIdVector original_ids{ctx.src_location_id, ctx.dst_location_id};
        const bool rows_absent =
            !resolved && !hot_converged && indexer->ConfirmLocationsAbsent(rc.get(), ctx.block_key, original_ids);
        const bool swap_aborted =
            !resolved && !hot_converged && !retirement_pending && !rows_absent && !ctx.moved_specs.empty() &&
            ctx.moved_specs.size() == ctx.replica_evidence.adopted_specs.size() &&
            indexer->ConfirmLocations(rc.get(), ctx.block_key, original_ids, [&](const auto &rows) {
                const auto &source = rows[0];
                return !rows[1] && source && source->status() == CLS_SERVING &&
                       source->create_time() == ctx.src_create_time &&
                       SourceMatchesReplicaSpecs(*source, ctx.moved_specs, ctx.replica_evidence.adopted_specs);
            });
        std::lock_guard<std::mutex> lock(task_mutex_);
        auto inst_it = active_tasks_by_instance_.find(ctx.instance_id);
        if (inst_it == active_tasks_by_instance_.end()) {
            continue;
        }
        auto task_it = inst_it->second.find(ctx.block_key);
        if (task_it == inst_it->second.end() || !task_it->second.replica_swap_unresolved) {
            continue;
        }
        // 同一 (instance, block) 可能已被放弃并重新准入了另一次复制。身份不符即不动它。
        if (task_it->second.copy_task_id != ctx.copy_task_id ||
            task_it->second.src_location_id != ctx.src_location_id ||
            task_it->second.dst_location_id != ctx.dst_location_id) {
            continue;
        }
        if (resolved || (hot_converged && !retirement_pending) || rows_absent || swap_aborted) {
            // A removed pair releases its slot, not its dedup mark.
            RemoveActiveTaskLocked(ctx.instance_id, ctx.block_key);
            if (resolved || swap_aborted) {
                release_mark_tasks.push_back(ctx);
            }
        } else {
            task_it->second.replica_retirement_pending = retirement_pending;
            task_it->second.replica_resolve_in_flight = false;
        }
    }
    for (const auto &ctx : release_mark_tasks) {
        NotifyReplicaMarkRelease(ctx);
    }
    {
        std::lock_guard<std::mutex> lock(task_mutex_);
        // Check pending work and release the slot together so a racing submission cannot be lost.
        if (scheduled_replica_resolution_generation_ == generation) {
            scheduled_replica_resolution_generation_.reset();
        }
        for (const auto &instance_pair : active_tasks_by_instance_) {
            for (const auto &task_pair : instance_pair.second) {
                if (task_pair.second.replica_swap_unresolved) {
                    any_left = true;
                }
            }
        }
    }
    if (any_left) {
        ScheduleUnresolvedReplicaResolution(generation);
    }
}

void MigrationManager::AbandonUnresolvedReplicaSwaps(const std::string &instance_id) {
    std::vector<CopyTaskContext> abandoned;
    {
        std::lock_guard<std::mutex> lock(task_mutex_);
        auto inst_it = active_tasks_by_instance_.find(instance_id);
        if (inst_it == active_tasks_by_instance_.end()) {
            return;
        }
        for (const auto &task_pair : inst_it->second) {
            if (task_pair.second.replica_swap_unresolved) {
                abandoned.push_back(task_pair.second);
            }
        }
        for (const auto &ctx : abandoned) {
            RemoveActiveTaskLocked(instance_id, ctx.block_key);
        }
    }
    for (const auto &ctx : abandoned) {
        LogReplicationAudit(
            "replica_swap_abandoned", ctx.instance_id, ctx.block_key, "", [&](ReplicationAuditWriter &writer) {
                AuditString(writer, "src_location_id", ctx.src_location_id);
                AuditString(writer, "tombstone_location_id", ctx.dst_location_id);
                writer.Key("tombstone_bytes");
                writer.Uint64(ctx.replica_evidence.tombstone_bytes);
            });
    }
}

void MigrationManager::CompleteCopyTaskAsSucceeded(const CopyTaskContext &ctx) {
    if (!primary_epoch_guard_.IsCurrent(ctx.primary_epoch)) {
        return FinishCopyTaskAsFailed(ctx, "primary_authority_revoked", false);
    }
    bool promoted = false;
    bool publication_unconfirmed = false;
    bool replica_adopted = false;
    bool replica_retired = false;
    bool replica_resolved = false;
    bool replica_retirement_pending = false;
    bool replica_hot_converged = false;
    bool replica_fence_retained = false;
    MetaSearcher::AdoptReplicaResult replica_evidence;
    auto indexer = GetIndexer(ctx.instance_id);
    if (indexer) {
        MetaSearcher meta_searcher(indexer);
        auto rc = std::make_shared<RequestContext>("migration_on_success");
        if (ctx.is_replica_request && !ctx.moved_specs.empty()) {
            // 单 location 模型：一次 targeted RMW 把源与目标两行的 spec 集合交换。
            // 源换入新 GA 地址后单独覆盖整个 block，目标成为持有被放弃旧地址的 tombstone。
            // 必须原子：任何持久态都不能出现「两行引用同一 GA」或「新 GA 无人引用」。
            MetaSearcher::AdoptReplicaTask adopt_task;
            adopt_task.src_location_id = ctx.src_location_id;
            adopt_task.dst_location_id = ctx.dst_location_id;
            adopt_task.src_create_time = ctx.src_create_time;
            adopt_task.moved_specs = ctx.moved_specs;
            std::vector<MetaSearcher::AdoptReplicaResult> results;
            meta_searcher.BatchAdoptReplicaSpecs(rc.get(), {ctx.block_key}, {adopt_task}, results);
            if (results.size() == 1) {
                const auto adopt = results[0];
                replica_evidence = adopt;
                // Once the modifier builds a payload, an error code alone cannot authorize physical cleanup.
                if (adopt.ec == EC_OK || adopt.modifier_applied) {
                    replica_adopted = true;
                    // 退休前必须取得权威读回证明，且热视图已收敛。两者缺一即保留 tombstone、
                    // 保留活跃围栏与粘性去重标记，交由后台收敛工作继续推进。
                    const auto resolution = ResolveReplicaSwap(meta_searcher, indexer, rc.get(), ctx, adopt);
                    replica_resolved = resolution == ReplicaSwapResolution::kResolved;
                    replica_retirement_pending = resolution == ReplicaSwapResolution::kRetirementPending;
                    replica_hot_converged = HotReplicaSwapConverged(indexer, rc.get(), ctx, adopt);
                    replica_retired = replica_resolved;
                    publication_unconfirmed = !replica_resolved;
                    if (!replica_resolved) {
                        LogReplicationAudit(
                            "replica_target_retire_pending",
                            ctx.instance_id,
                            ctx.block_key,
                            "",
                            [&](ReplicationAuditWriter &writer) {
                                AuditString(writer, "src_location_id", ctx.src_location_id);
                                AuditString(writer, "tombstone_location_id", ctx.dst_location_id);
                                writer.Key("tombstone_bytes");
                                writer.Uint64(adopt.tombstone_bytes);
                                AuditString(writer, "reason", "replica_swap_unresolved");
                                writer.Key("hot_converged");
                                writer.Bool(replica_hot_converged);
                            });
                    }
                    LogReplicationAudit("replica_specs_adopted",
                                        ctx.instance_id,
                                        ctx.block_key,
                                        "",
                                        [&](ReplicationAuditWriter &writer) {
                                            AuditString(writer, "src_location_id", ctx.src_location_id);
                                            AuditString(writer, "tombstone_location_id", ctx.dst_location_id);
                                            writer.Key("rewritten_spec_count");
                                            writer.Uint64(adopt.rewritten_spec_count);
                                            writer.Key("source_spec_count");
                                            writer.Uint64(adopt.source_spec_count);
                                            writer.Key("already_adopted");
                                            writer.Bool(adopt.already_adopted);
                                            writer.Key("tombstone_bytes");
                                            writer.Uint64(adopt.tombstone_bytes);
                                            writer.Key("retired");
                                            writer.Bool(replica_retired);
                                            // adopted 是源现在真实引用的新地址；abandoned 是被放弃的旧地址。
                                            AuditSpecs(writer, "adopted_specs", adopt.adopted_specs);
                                            AuditSpecs(writer, "abandoned_specs", ctx.moved_specs);
                                        });
                }
            }
        } else {
            MetaSearcher::LocationCASTask task;
            task.location_id = ctx.dst_location_id;
            task.old_status = CLS_WRITING;
            task.new_status = CLS_SERVING;
            std::vector<std::vector<ErrorCode>> results;
            const auto ec = meta_searcher.BatchCASLocationStatus(rc.get(), {ctx.block_key}, {{task}}, results);
            promoted = ec == EC_OK && results.size() == 1 && results[0].size() == 1 && results[0][0] == EC_OK;
        }
    }
    const bool continue_completion = promoted || replica_adopted;
    if (replica_adopted && replica_resolved) {
        // 源已换入新地址、不再引用排空节点，且权威视图已证明、tombstone 已退休：释放去重键，
        // 让同一窗口内第二批排空能产生任务。门控在「完全解决」上而非仅「写被受理」：Sync 成功
        // 与权威读回证明缺一即保持粘性，抑制重入队，直到后台收敛完成或切主重新加载持久视图。
        NotifyReplicaMarkRelease(ctx);
    }
    // 副本路径已在退休前 Sync 过，这里只补普通迁移路径的发布确认。
    if (!replica_adopted && (continue_completion || publication_unconfirmed) && !indexer->Sync({ctx.block_key})) {
        publication_unconfirmed = true;
    }
    if (publication_unconfirmed && !replica_adopted) {
        // 未确认且未证明已生效：保留目标，释放操作，只报一次发布未确认。
        // 绝不清理可能已生效的目标，也不把这种元数据失败当作后端 UNKNOWN。
        return FinishCopyTaskAsFailed(ctx,
                                      "promotion_sync_unconfirmed",
                                      /*record_completion=*/true,
                                      /*notify_replica_failure=*/false);
    }
    if (publication_unconfirmed) {
        // Record the successful data copy separately from its unconfirmed publication.
        LogReplicationAudit(
            "replica_publication_unconfirmed", ctx.instance_id, ctx.block_key, "", [&](ReplicationAuditWriter &writer) {
                AuditString(writer, "src_location_id", ctx.src_location_id);
                AuditString(writer, "tombstone_location_id", ctx.dst_location_id);
                writer.Key("tombstone_retired");
                writer.Bool(replica_retired);
            });
    }

    if (!continue_completion) {
        KVCM_LOG_WARN("migration promote dst location failed, block_key %ld dst_loc %s, treat as failed",
                      ctx.block_key,
                      ctx.dst_location_id.c_str());
        return CompleteCopyTaskAsFailed(ctx, ctx.is_replica_request ? "replica_adopt_failed" : "promote_failed");
    }

    if (!ctx.is_replica_request && ctx.retention == MigrationRetention::MIGRATION_RETENTION_DELETE_SOURCE) {
        SubmitSourceLocationDelete(ctx);
    }
    if (!ctx.mark_target.empty()) {
        ClearTieredWriteMarkIfMatchInternal(
            ctx.instance_id, ctx.block_key, ctx.mark_target, ctx.mark_deadline_ms, false, ctx.primary_epoch);
    }

    ReleaseAsyncCopyCredit(ctx);

    {
        std::lock_guard<std::mutex> lock(task_mutex_);
        if (replica_adopted && (!replica_hot_converged || replica_retirement_pending)) {
            CopyTaskContext retained = ctx;
            retained.replica_evidence = replica_evidence;
            retained.replica_retirement_pending = replica_retirement_pending;
            RetainUnresolvedReplicaLocked(retained);
            replica_fence_retained = true;
        } else {
            RemoveActiveTaskLocked(ctx.instance_id, ctx.block_key);
        }
    }
    if (replica_fence_retained) {
        ScheduleUnresolvedReplicaResolution(copy_submission_generation_.load(std::memory_order_acquire));
    }
    stat_copy_completed_.fetch_add(1, std::memory_order_relaxed);
    const int64_t duration_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - ctx.submit_time)
            .count();
    if (metrics_enabled_) {
        if (ctx.is_replica_request) {
            ++m_replication_tasks_completed_success_;
            m_replication_copy_bytes_total_ += ctx.total_bytes;
        } else {
            ++m_tasks_completed_success_;
            m_copy_bytes_total_ += ctx.total_bytes;
        }
        m_copy_duration_ms_ = static_cast<double>(duration_ms);
    }
    if (event_manager_ != nullptr) {
        auto ev = std::make_shared<MigrationCompletedEvent>(ctx.instance_id);
        ev->SetEventTriggerTime();
        ev->SetAdditionalArgs(
            ctx.block_key, ctx.src_storage_name, ctx.dst_storage_name, duration_ms, ctx.total_bytes, true, "");
        event_manager_->Publish(ev);
    }
    // 终态元数据写已被受理后才记成功。普通迁移是目标提升为 SERVING；副本复制是新地址
    // 采纳进源、目标 tombstone 被退休。发布未确认时本记录仍可能发出，需与
    // replica_publication_unconfirmed 按同一 block 关联判断。
    LogReplicationAudit("copy_completed", ctx.instance_id, ctx.block_key, "", [&](ReplicationAuditWriter &writer) {
        AuditString(writer, "src_location_id", ctx.src_location_id);
        AuditString(writer, "dst_location_id", ctx.dst_location_id);
        AuditString(writer, "bytes", std::to_string(ctx.total_bytes));
        writer.Key("duration_ms");
        writer.Int64(duration_ms);
    });
    KVCM_LOG_INFO("migration completed: instance %s block_key %ld dst_loc %s retention %d",
                  ctx.instance_id.c_str(),
                  ctx.block_key,
                  ctx.dst_location_id.c_str(),
                  static_cast<int>(ctx.retention));
}

void MigrationManager::OnTaskSuccess(const std::string &instance_id, int64_t block_key) {
    CopyTaskContext ctx;
    ClaimResult claim;
    {
        std::lock_guard<std::mutex> lock(task_mutex_);
        claim = ClaimForCompletionLocked(instance_id, block_key, ctx);
    }
    if (claim == ClaimResult::kNotFound || claim == ClaimResult::kBusyCompleting) {
        return; // 已处理过 / 完成认领中
    }
    if (claim == ClaimResult::kBusyPreparing) {
        KVCM_LOG_WARN("ignore premature migration success callback for preparing task: instance %s block_key %ld",
                      instance_id.c_str(),
                      block_key);
        return;
    }
    if (claim == ClaimResult::kWasCancelling) {
        // 用户已取消。copy 虽成功也丢弃：不 promote、不删源，删掉仍为 WRITING 的目标半成品。
        return CompleteCancelledTask(ctx);
    }
    // kClaimedRunning：状态已在锁内置 kCompleting，并发 Cancel 会走 busy 分支。
    CompleteCopyTaskAfterSourceCheck(ctx);
}

void MigrationManager::CompleteCopyTaskAfterSourceCheck(const CopyTaskContext &ctx) {
    if (!IsSourceLocationServing(ctx)) {
        KVCM_LOG_WARN("migration source lost, block_key %ld src_loc %s, discard dst_loc %s",
                      ctx.block_key,
                      ctx.src_location_id.c_str(),
                      ctx.dst_location_id.c_str());
        return CompleteCopyTaskAsFailed(ctx, "source_lost");
    }
    return CompleteCopyTaskAsSucceeded(ctx);
}

void MigrationManager::OnTaskFailed(const std::string &instance_id, int64_t block_key, ErrorCode reason) {
    return OnTaskFailedInternal(instance_id, block_key, "copy_failed:" + std::to_string(static_cast<int>(reason)));
}

void MigrationManager::OnTaskFailedInternal(const std::string &instance_id,
                                            int64_t block_key,
                                            const std::string &fail_reason,
                                            bool record_completion) {
    CopyTaskContext ctx;
    ClaimResult claim;
    {
        std::lock_guard<std::mutex> lock(task_mutex_);
        claim = ClaimForCompletionLocked(instance_id, block_key, ctx);
    }
    if (claim == ClaimResult::kNotFound || claim == ClaimResult::kBusyCompleting) {
        return;
    }
    if (claim == ClaimResult::kBusyPreparing) {
        KVCM_LOG_WARN("ignore premature migration failure callback for preparing task: instance %s block_key %ld",
                      instance_id.c_str(),
                      block_key);
        return;
    }
    if (claim == ClaimResult::kWasCancelling) {
        // 已取消，无论 copy 结果如何一律按取消收尾（清 WRITING 目标，记 cancelled 终态）。
        return CompleteCancelledTask(ctx, record_completion);
    }

    // 失败：CAS 目标 WRITING -> DELETING 并删除目标半成品，源端不动。
    return CompleteCopyTaskAsFailed(ctx, fail_reason, record_completion);
}

void MigrationManager::OnTaskUnknown(const std::string &instance_id,
                                     int64_t block_key,
                                     const std::string &reason,
                                     bool record_completion) {
    CopyTaskContext ctx;
    ClaimResult claim;
    {
        std::lock_guard<std::mutex> lock(task_mutex_);
        claim = ClaimForCompletionLocked(instance_id, block_key, ctx);
    }
    if (claim == ClaimResult::kNotFound || claim == ClaimResult::kBusyCompleting) {
        return;
    }
    if (claim == ClaimResult::kBusyPreparing) {
        KVCM_LOG_WARN("ignore premature unknown Copy callback for preparing task: instance %s block_key %lld",
                      instance_id.c_str(),
                      static_cast<long long>(block_key));
        return;
    }
    if (claim == ClaimResult::kWasCancelling) {
        return CompleteCancelledTask(ctx, record_completion);
    }
    return CompleteCopyTaskAsUnknown(ctx, reason.empty() ? "copy_completion_unknown" : reason, record_completion);
}

void MigrationManager::SubmitTargetLocationDelete(const CopyTaskContext &ctx) {
    if (!primary_epoch_guard_.IsCurrent(ctx.primary_epoch) || !schedule_plan_executor_ || ctx.dst_location_id.empty()) {
        return;
    }
    // SubmitNonBlocking 只把任务放入 executor 队列；随后才会按精确 location id CAS 到 DELETING，
    // 再删存储和元数据。调用方不能把本函数返回理解为目标已经删除完成。
    CacheLocationDelRequest del_req;
    del_req.instance_id = ctx.instance_id;
    del_req.block_keys = {ctx.block_key};
    del_req.location_ids = {{ctx.dst_location_id}};
    del_req.migration_cleanup_task_ids = {ctx.copy_task_id};
    del_req.generation = schedule_plan_executor_->Deletes().Generation();
    // 这里刻意不设 authoritative_read：目标行是本进程刚创建的，默认 async-Redis 配置下
    // 持久视图可能尚未可见，权威读取会让清理变成静默 no-op 而泄漏分配。走到本函数的前提
    // 是交换未落地（modifier 未接受，或权威判别为 kNotLanded），此时热视图与持久视图
    // 都是交换前的一致状态，按热视图清理是安全的。交换已落地的歧义情形不会到达这里。
    if (!schedule_plan_executor_->SubmitNonBlocking(del_req, ScheduleTaskClass::kMigrationContinuation)) {
        KVCM_LOG_WARN("migration target cleanup enqueue failed: instance %s block_key %ld location %s",
                      ctx.instance_id.c_str(),
                      ctx.block_key,
                      ctx.dst_location_id.c_str());
    }
}

void MigrationManager::SubmitSourceLocationDelete(const CopyTaskContext &ctx) {
    if (!primary_epoch_guard_.IsCurrent(ctx.primary_epoch) || !schedule_plan_executor_ || ctx.src_location_id.empty()) {
        return;
    }
    CacheLocationDelRequest del_req;
    del_req.instance_id = ctx.instance_id;
    del_req.block_keys = {ctx.block_key};
    del_req.location_ids = {{ctx.src_location_id}};
    del_req.migration_cleanup_task_ids = {ctx.copy_task_id};
    del_req.generation = schedule_plan_executor_->Deletes().Generation();
    if (!schedule_plan_executor_->SubmitNonBlocking(del_req, ScheduleTaskClass::kMigrationContinuation)) {
        KVCM_LOG_WARN("migration source cleanup enqueue failed: instance %s block_key %ld location %s",
                      ctx.instance_id.c_str(),
                      ctx.block_key,
                      ctx.src_location_id.c_str());
    }
}

std::shared_ptr<MigrationManager::CopyReady> MigrationManager::AttachCopyReadiness(CacheLocationCopyRequest &request) {
    auto ready = std::make_shared<CopyReady>();
    request.on_ready = [state = std::weak_ptr<MonitorState>(monitor_), ready]() {
        auto monitor = state.lock();
        if (!monitor) {
            return;
        }
        {
            std::lock_guard lock(monitor->mutex);
            ready->ready = true;
            auto it = monitor->pending_copies.find(ready);
            if (it == monitor->pending_copies.end()) {
                // Submission has not been registered, was rejected, or was stopped.
                return;
            }
            monitor->ready_copies.push_back(std::move(it->second));
            monitor->pending_copies.erase(it);
        }
        monitor->cv.notify_one();
    };
    return ready;
}

void MigrationManager::RegisterCopyCompletion(const std::shared_ptr<CopyReady> &ready,
                                              const CopyTaskContext &ctx,
                                              std::future<PlanExecuteResult> future) {
    // The submitter still holds the lifecycle lock. Register only after it has
    // accepted the copy and recorded submission, even if the callback ran inline.
    {
        std::lock_guard lock(monitor_->mutex);
        if (!monitor_->running) {
            return;
        }
        PendingCopy copy{ctx.instance_id, ctx.block_key, ctx.copy_task_id, std::move(future)};
        if (!ready->ready) {
            monitor_->pending_copies.emplace(ready, std::move(copy));
            return;
        }
        monitor_->ready_copies.push_back(std::move(copy));
    }
    monitor_->cv.notify_one();
}

void MigrationManager::MonitorLoop() {
    using Clock = std::chrono::system_clock;
    using Milliseconds = std::chrono::milliseconds;
    constexpr auto max_deadline_ms = std::chrono::duration_cast<Milliseconds>(Clock::duration::max()).count();
    auto &monitor = *monitor_;
    std::unique_lock lock(monitor.mutex);
    while (monitor.running) {
        std::vector<ExpiringMark> expired;
        if (!monitor.marks.empty()) {
            const auto now_ms = TimestampUtil::GetCurrentTimeMs();
            while (!monitor.marks.empty() && monitor.marks.top().deadline_ms <= now_ms) {
                expired.push_back(monitor.marks.top());
                monitor.marks.pop();
            }
        }

        PendingCopy copy;
        if (!monitor.ready_copies.empty()) {
            copy = std::move(monitor.ready_copies.front());
            monitor.ready_copies.pop_front();
        } else if (expired.empty()) {
            if (monitor.marks.empty() || monitor.marks.top().deadline_ms > max_deadline_ms) {
                monitor.cv.wait(lock);
            } else {
                const auto deadline = Clock::time_point(Milliseconds(monitor.marks.top().deadline_ms));
                monitor.cv.wait_until(lock, deadline);
            }
            continue; // Recheck after Stop, Copy completion, or a change in the earliest deadline.
        }

        lock.unlock();
        for (const auto &mark : expired) {
            ClearTieredWriteMarkIfMatchInternal(
                mark.instance_id, mark.block_key, mark.target_storage, mark.deadline_ms, true, mark.primary_epoch);
        }
        if (copy.future.valid()) {
            ProcessReadyCopy(std::move(copy));
        }
        lock.lock();
    }
}

void MigrationManager::ProcessReadyCopy(PendingCopy copy) {
    CopyTaskContext ctx;
    ClaimResult claim;
    {
        std::lock_guard lock(task_mutex_);
        claim = ClaimForCompletionLocked(copy.instance_id, copy.block_key, ctx, copy.copy_task_id);
    }
    if (claim != ClaimResult::kClaimedRunning && claim != ClaimResult::kWasCancelling) {
        return;
    }
    if (!primary_epoch_guard_.IsCurrent(ctx.primary_epoch)) {
        return FinishCopyTaskAsFailed(ctx, "primary_authority_revoked", false);
    }
    if (claim == ClaimResult::kWasCancelling) {
        return CompleteCancelledTask(ctx);
    }

    PlanExecuteResult result;
    try {
        // Readiness is published only after set_value or destruction of the promise.
        result = copy.future.get();
    } catch (const std::exception &e) {
        return CompleteCopyTaskAsUnknown(ctx, e.what());
    } catch (...) {
        return CompleteCopyTaskAsUnknown(ctx, "Copy completion exception");
    }
    if (!result.terminal || !result.safe_to_reuse_dst) {
        CompleteCopyTaskAsUnknown(ctx, result.error_message.empty() ? "copy_completion_unknown" : result.error_message);
    } else if (result.status == EC_OK) {
        CompleteCopyTaskAfterSourceCheck(ctx);
    } else {
        CompleteCopyTaskAsFailed(ctx, "copy_failed:" + std::to_string(static_cast<int>(result.status)));
    }
}

std::shared_ptr<MetaIndexer> MigrationManager::GetIndexer(const std::string &instance_id) const {
    return meta_indexer_manager_ ? meta_indexer_manager_->GetMetaIndexer(instance_id) : nullptr;
}

ErrorCode MigrationManager::MarkForTieredWrite(const std::string &instance_id,
                                               const std::vector<int64_t> &block_keys,
                                               const std::string &dst_storage_name,
                                               int64_t timeout_ms) {
    const auto primary_epoch = primary_epoch_guard_.Capture();
    if (!primary_epoch_guard_.IsCurrent(primary_epoch)) {
        return EC_ERROR;
    }
    if (dst_storage_name.empty() || block_keys.empty()) {
        return EC_OK;
    }
    // 新 Mark 只写入当前可分配的 target；已存在 Mark 遇到 quota 满或 unavailable 时由消费
    // 路径暂时忽略并保留，待容量/可用性恢复后自愈。
    const auto target_ec = CheckTargetStorageAdmission("mark_for_tiered_write", "", instance_id, dst_storage_name);
    if (target_ec != EC_OK) {
        KVCM_LOG_WARN("MarkForTieredWrite: target storage [%s] is not writable, skip marking (instance %s, ec %d)",
                      dst_storage_name.c_str(),
                      instance_id.c_str(),
                      target_ec);
        return target_ec;
    }
    if (timeout_ms <= 0) {
        timeout_ms = MigrationMarkMethod::kDefaultTimeoutMs;
    }
    auto indexer = GetIndexer(instance_id);
    if (indexer == nullptr) {
        KVCM_LOG_WARN("MarkForTieredWrite: meta indexer not found for instance %s", instance_id.c_str());
        return EC_INSTANCE_NOT_EXIST;
    }
    const int64_t now_ms = TimestampUtil::GetCurrentTimeMs();
    if (timeout_ms > std::numeric_limits<int64_t>::max() - now_ms) {
        KVCM_LOG_WARN(
            "MarkForTieredWrite: timeout %ld overflows deadline for instance %s", timeout_ms, instance_id.c_str());
        return EC_BADARGS;
    }
    const int64_t deadline_ms = now_ms + timeout_ms;
    // 记录实际成功打标的 key index，供 stat/expiry/event 仅按 actual 口径更新。
    // modifier 在 RMW 批次内按 global_idx 回调，顺序对齐 block_keys。
    std::vector<bool> mark_succeeded(block_keys.size(), false);
    // RMW：只写 property（out_new_locations 留空，不动 location）。不存在的 block 跳过（不给空 block 打标）。
    auto modifier = [this, primary_epoch, &dst_storage_name, deadline_ms, &mark_succeeded](
                        const LocationIdVector & /*existing*/,
                        ErrorCode get_ec,
                        size_t idx,
                        PropertyMap &upsert_property_map,
                        CacheLocationMap & /*out_new*/) -> ModifierResult {
        if (!primary_epoch_guard_.IsCurrent(primary_epoch)) {
            return {MA_FAIL, EC_ERROR};
        }
        if (get_ec == EC_NOENT) {
            return {MA_SKIP, EC_OK};
        }
        if (get_ec != EC_OK) {
            return {MA_FAIL, get_ec};
        }
        upsert_property_map[PROPERTY_TIERED_WRITE_TARGET] = dst_storage_name;
        upsert_property_map[PROPERTY_TIERED_WRITE_DEADLINE_MS] = std::to_string(deadline_ms);
        if (idx < mark_succeeded.size()) {
            mark_succeeded[idx] = true;
        }
        return {MA_OK, EC_OK};
    };
    RequestContext rc("migration_mark");
    KeyVector keys(block_keys.begin(), block_keys.end());
    auto result = indexer->ReadModifyWriteBlock(&rc, keys, modifier);
    // stat/expiry/event 按实际成功数更新（actual 口径），不再用 block_keys.size()（request 口径）。
    const size_t actual_marked = static_cast<size_t>(std::count(mark_succeeded.begin(), mark_succeeded.end(), true));
    if (actual_marked > 0) {
        stat_marks_added_.fetch_add(actual_marked, std::memory_order_relaxed);
    }
    UpdateMarksActiveGauge();
    for (size_t i = 0; i < block_keys.size(); ++i) {
        if (!mark_succeeded[i]) {
            continue;
        }
        EnqueueMarkExpiry({deadline_ms, instance_id, block_keys[i], dst_storage_name, primary_epoch});
        if (event_manager_ != nullptr) {
            auto ev = std::make_shared<MigrationMarkAddEvent>(instance_id);
            ev->SetEventTriggerTime();
            ev->SetAdditionalArgs(block_keys[i], dst_storage_name);
            event_manager_->Publish(ev);
        }
    }
    return result.ec;
}

bool MigrationManager::ClearTieredWriteMarkIfMatch(const std::string &instance_id,
                                                   int64_t block_key,
                                                   const std::string &expected_target,
                                                   int64_t expected_deadline_ms) {
    if (expected_target.empty() || expected_deadline_ms <= 0) {
        return false;
    }
    return ClearTieredWriteMarkIfMatchInternal(instance_id, block_key, expected_target, expected_deadline_ms);
}

bool MigrationManager::IsMarkedForTieredWrite(const std::string &instance_id, int64_t block_key) {
    std::vector<MarkQueryResult> results;
    const auto ec = BatchGetTieredWriteTargets(instance_id, {block_key}, results);
    return ec == EC_OK && !results.empty() && results[0].HasValidMark();
}

std::string MigrationManager::GetTieredWriteTarget(const std::string &instance_id, int64_t block_key) {
    std::vector<MarkQueryResult> results;
    const auto ec = BatchGetTieredWriteTargets(instance_id, {block_key}, results);
    return (ec == EC_OK && !results.empty() && results[0].HasValidMark()) ? results[0].target : std::string();
}

// match 检查在 RMW modifier 闭包内执行（shard lock 保原子），不需要外部 mark_mutex_。
// modifier 内通过捕获的 indexer 读 GetProperties（GetProperties 不走 shard lock，不死锁），
// 读-比较-写三步在同一个 shard lock 内完成，与 BatchCASLocationStatus 同模式。
bool MigrationManager::ClearTieredWriteMarkIfMatchInternal(const std::string &instance_id,
                                                           int64_t block_key,
                                                           const std::string &expected_target,
                                                           int64_t expected_deadline_ms,
                                                           bool is_expiry,
                                                           std::optional<uint64_t> expected_epoch) {
    const auto primary_epoch = expected_epoch ? *expected_epoch : primary_epoch_guard_.Capture();
    if (!primary_epoch_guard_.IsCurrent(primary_epoch)) {
        return false;
    }
    if (expected_target.empty()) {
        return false;
    }
    // private 调用以非正 deadline 表示“仅匹配当前仍 malformed 的同 target Mark”。
    // public ClearTieredWriteMarkIfMatch 仍拒绝非正 deadline，避免改变其精确快照语义。
    const bool expect_malformed = expected_deadline_ms <= 0;
    auto indexer = GetIndexer(instance_id);
    if (indexer == nullptr) {
        return false;
    }

    bool cleared = false;
    auto modifier =
        [this, primary_epoch, &indexer, block_key, &expected_target, expected_deadline_ms, expect_malformed, &cleared](
            const LocationIdVector & /*existing*/,
            ErrorCode get_ec,
            size_t /*idx*/,
            PropertyMap &upsert_property_map,
            CacheLocationMap & /*out_new*/) -> ModifierResult {
        if (!primary_epoch_guard_.IsCurrent(primary_epoch)) {
            return {MA_SKIP, EC_OK};
        }
        if (get_ec != EC_OK) {
            return {MA_SKIP, EC_OK};
        }
        RequestContext check_rc("migration_match_clear_check");
        PropertyMapVector check_props;
        const auto check_result = indexer->GetProperties(
            &check_rc, {block_key}, {PROPERTY_TIERED_WRITE_TARGET, PROPERTY_TIERED_WRITE_DEADLINE_MS}, check_props);
        if (check_result.ec != EC_OK || check_result.error_codes.size() != 1 || check_result.error_codes[0] != EC_OK ||
            check_props.size() != 1) {
            return {MA_SKIP, EC_OK};
        }
        auto mark = ParseMarkFromProperties(check_props[0], 0);
        if (mark.target != expected_target ||
            (expect_malformed ? !mark.malformed : mark.deadline_ms != expected_deadline_ms)) {
            return {MA_SKIP, EC_OK};
        }
        upsert_property_map[PROPERTY_TIERED_WRITE_TARGET] = "";
        upsert_property_map[PROPERTY_TIERED_WRITE_DEADLINE_MS] = "";
        cleared = true;
        return {MA_OK, EC_OK};
    };
    RequestContext rc("migration_conditional_clear_mark");
    indexer->ReadModifyWriteBlock(&rc, {block_key}, modifier);
    if (cleared && !expect_malformed) {
        stat_marks_cleared_.fetch_add(1, std::memory_order_relaxed);
        UpdateMarksActiveGauge();
        if (metrics_enabled_) {
            if (is_expiry) {
                ++m_marks_expired_total_;
            } else {
                ++m_marks_consumed_total_;
            }
        }
        if (event_manager_ != nullptr) {
            if (is_expiry) {
                auto ev = std::make_shared<MigrationMarkExpiredEvent>(instance_id);
                ev->SetEventTriggerTime();
                ev->SetAdditionalArgs(block_key, expected_target);
                event_manager_->Publish(ev);
            } else {
                auto ev = std::make_shared<MigrationMarkConsumedEvent>(instance_id);
                ev->SetEventTriggerTime();
                ev->SetAdditionalArgs(block_key, expected_target);
                event_manager_->Publish(ev);
            }
        }
    }
    return cleared;
}

ErrorCode MigrationManager::BatchGetTieredWriteTargets(const std::string &instance_id,
                                                       const std::vector<int64_t> &block_keys,
                                                       std::vector<MarkQueryResult> &out) {
    out.assign(block_keys.size(), MarkQueryResult{});
    if (block_keys.empty()) {
        return EC_OK;
    }
    auto fail_all = [&](ErrorCode ec, const char *reason) {
        for (auto &result : out) {
            result.state = MarkQueryState::kReadError;
            result.ec = ec;
        }
        if (metrics_enabled_) {
            m_mark_query_errors_total_ += block_keys.size();
        }
        KVCM_LOG_WARN("mark query failed for instance %s, keys %zu, ec %d: %s",
                      instance_id.c_str(),
                      block_keys.size(),
                      ec,
                      reason);
        return ec;
    };

    auto indexer = GetIndexer(instance_id);
    if (indexer == nullptr) {
        return fail_all(EC_INSTANCE_NOT_EXIST, "meta indexer not found");
    }
    RequestContext rc("migration_query_mark_batch");
    KeyVector keys(block_keys.begin(), block_keys.end());
    PropertyMapVector props;
    const auto query_result =
        indexer->GetProperties(&rc, keys, {PROPERTY_TIERED_WRITE_TARGET, PROPERTY_TIERED_WRITE_DEADLINE_MS}, props);
    if (query_result.error_codes.size() != block_keys.size() || props.size() != block_keys.size()) {
        KVCM_LOG_WARN("mark query result shape mismatch for instance %s: keys %zu, per_key_ec %zu, props %zu, "
                      "aggregate ec %d",
                      instance_id.c_str(),
                      block_keys.size(),
                      query_result.error_codes.size(),
                      props.size(),
                      query_result.ec);
        return fail_all(EC_ERROR, "result shape mismatch");
    }

    const auto backend_error_count = static_cast<std::size_t>(std::count_if(
        query_result.error_codes.begin(), query_result.error_codes.end(), [](ErrorCode ec) { return ec != EC_OK; }));
    const ErrorCode expected_aggregate_ec =
        backend_error_count == 0 ? EC_OK : (backend_error_count == block_keys.size() ? EC_ERROR : EC_PARTIAL_OK);
    if (query_result.ec != expected_aggregate_ec) {
        return fail_all(EC_ERROR, "aggregate and per-key errors are inconsistent");
    }

    std::vector<ExpiringMark> expired_marks;
    std::vector<std::pair<int64_t, std::string>> malformed_marks;
    const int64_t now_ms = TimestampUtil::GetCurrentTimeMs();
    std::size_t read_error_count = 0;
    for (size_t i = 0; i < block_keys.size(); ++i) {
        out[i].ec = query_result.error_codes[i];
        if (out[i].ec == EC_NOENT) {
            out[i].state = MarkQueryState::kBlockNotFound;
            continue;
        }
        if (out[i].ec != EC_OK) {
            out[i].state = MarkQueryState::kReadError;
            ++read_error_count;
            continue;
        }
        auto mark = ParseMarkFromProperties(props[i], now_ms);
        if (mark.malformed) {
            KVCM_LOG_WARN("malformed tiered write mark for instance %s, block %ld, target %s; "
                          "treating as no-mark and clearing conditionally",
                          instance_id.c_str(),
                          block_keys[i],
                          mark.target.c_str());
            malformed_marks.emplace_back(block_keys[i], std::move(mark.target));
            out[i].state = MarkQueryState::kNoMark;
            continue;
        }
        if (mark.target.empty()) {
            out[i].state = MarkQueryState::kNoMark;
            continue;
        }
        out[i].target = std::move(mark.target);
        out[i].deadline_ms = mark.deadline_ms;
        if (mark.expired) {
            out[i].state = MarkQueryState::kExpired;
            expired_marks.push_back(ExpiringMark{out[i].deadline_ms, instance_id, block_keys[i], out[i].target});
            continue;
        }
        out[i].state = MarkQueryState::kValid;
    }
    for (const auto &em : expired_marks) {
        ClearTieredWriteMarkIfMatchInternal(em.instance_id, em.block_key, em.target_storage, em.deadline_ms, true);
    }
    for (const auto &[block_key, target] : malformed_marks) {
        ClearTieredWriteMarkIfMatchInternal(instance_id, block_key, target, 0);
    }
    if (read_error_count == 0) {
        return EC_OK;
    }
    if (metrics_enabled_) {
        m_mark_query_errors_total_ += read_error_count;
    }
    KVCM_LOG_WARN("mark query partially failed for instance %s: keys %zu, read errors %zu",
                  instance_id.c_str(),
                  block_keys.size(),
                  read_error_count);
    return read_error_count == block_keys.size() ? EC_ERROR : EC_PARTIAL_OK;
}

void MigrationManager::EnqueueMarkExpiry(ExpiringMark mark) {
    bool earlier_deadline;
    {
        std::lock_guard lock(monitor_->mutex);
        earlier_deadline = monitor_->marks.empty() || mark.deadline_ms < monitor_->marks.top().deadline_ms;
        monitor_->marks.push(std::move(mark));
    }
    if (earlier_deadline) {
        monitor_->cv.notify_one();
    }
}

void MigrationManager::CompleteCancelledTask(const CopyTaskContext &ctx, bool record_completion) {
    // 取消任务的延迟收尾（monitor 线程，认领到 kWasCancelling 时调用）。
    // 目标此时仍为 WRITING（cancelling 任务从未被 promote）；CAS WRITING->DELETING 删半成品，源端不动。
    SubmitTargetLocationDelete(ctx);
    ReleaseAsyncCopyCredit(ctx);
    {
        std::lock_guard<std::mutex> lock(task_mutex_);
        RemoveActiveTaskLocked(ctx.instance_id, ctx.block_key);
    }
    if (!record_completion) {
        return;
    }
    stat_copy_cancelled_.fetch_add(1, std::memory_order_relaxed);
    // cancelled 是与 success/failed 对称的终态：在实际清理时计数，保持 submitted==success+failed+cancelled。
    // 被取消任务无论底层 copy 成/败一律记 cancelled（用户意图优先）。
    const int64_t duration_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - ctx.submit_time)
            .count();
    if (metrics_enabled_) {
        if (ctx.is_replica_request) {
            ++m_replication_tasks_completed_cancelled_;
        } else {
            ++m_tasks_completed_cancelled_;
        }
    }
    if (ctx.is_replica_request) {
        // 受理后被取消：同样释放去重键，允许后续读重新触发复制。
        NotifyReplicaMarkRelease(ctx);
    }
    if (event_manager_ != nullptr) {
        auto ev = std::make_shared<MigrationCompletedEvent>(ctx.instance_id);
        ev->SetEventTriggerTime();
        ev->SetAdditionalArgs(ctx.block_key,
                              ctx.src_storage_name,
                              ctx.dst_storage_name,
                              duration_ms,
                              ctx.total_bytes,
                              /*success=*/false,
                              /*fail_reason=*/"cancelled");
        event_manager_->Publish(ev);
    }
    KVCM_LOG_INFO("migration cancelled (deferred cleanup): instance %s block_key %ld dst_loc %s",
                  ctx.instance_id.c_str(),
                  ctx.block_key,
                  ctx.dst_location_id.c_str());
}

ErrorCode MigrationManager::Cancel(const std::string &instance_id, int64_t block_key) {
    // preparing 取消只标记 kPrepareCancelling，由仍在同步 I/O 中的提交线程在下一安全
    // 边界停止进入 copy、清目标并释放 reservation；running 取消仍等待 future 完成后由 monitor 收尾。
    // 两种 cancelling 期间任务都保留在活跃表，继续挡重复 Submit 并保护 WRITING 目标。
    CancelResult result;
    CopyTaskContext cancelling_ctx;
    bool cancel_async = false;
    {
        std::lock_guard<std::mutex> lock(task_mutex_);
        result = MarkCancellingLocked(instance_id, block_key);
        if (result == CancelResult::kMarked) {
            const auto instance_iter = active_tasks_by_instance_.find(instance_id);
            if (instance_iter != active_tasks_by_instance_.end()) {
                const auto task_iter = instance_iter->second.find(block_key);
                if (task_iter != instance_iter->second.end() &&
                    task_iter->second.copy_execution_mode == MigrationCopyExecutionMode::ASYNC_REQUIRED) {
                    cancelling_ctx = task_iter->second;
                    cancel_async = true;
                }
            }
        }
    }
    if (cancel_async && schedule_plan_executor_) {
        const auto cancel_ec = schedule_plan_executor_->RequestCancelAsyncCopy(cancelling_ctx.src_storage_name,
                                                                               cancelling_ctx.async_operation_id);
        if (cancel_ec != EC_OK) {
            // Cancellation is process-local intent, not drain proof. Completion
            // still discards this target and attempts cleanup once under backend protection.
            KVCM_LOG_WARN("[cancel] async coordinator did not accept cancellation immediately: "
                          "instance %s block_key %lld operation_id %s ec %d",
                          instance_id.c_str(),
                          static_cast<long long>(block_key),
                          cancelling_ctx.async_operation_id.c_str(),
                          static_cast<int>(cancel_ec));
        }
    }
    switch (result) {
    case CancelResult::kNotFound:
        return EC_NOENT;
    case CancelResult::kMarkedPreparing:
        KVCM_LOG_INFO("[cancel] instance %s block_key %ld cancelled while preparing; submitter will clean up",
                      instance_id.c_str(),
                      block_key);
        return EC_OK;
    case CancelResult::kBusyCompleting:
        KVCM_LOG_INFO(
            "[cancel] instance %s block_key %ld already completing, cancel too late", instance_id.c_str(), block_key);
        return EC_EXIST; // 完成中，取消太晚；迁移将照常完成
    case CancelResult::kMarked:
        KVCM_LOG_INFO("[cancel] instance %s block_key %ld marked cancelling; cleanup deferred to copy completion",
                      instance_id.c_str(),
                      block_key);
        return EC_OK;
    case CancelResult::kAlreadyCancelling:
        return EC_OK; // 幂等
    }
    return EC_OK; // 不可达
}

std::vector<ErrorCode> MigrationManager::BatchCancel(const std::string &instance_id,
                                                     const std::vector<int64_t> &block_keys) {
    std::vector<ErrorCode> results;
    results.reserve(block_keys.size());
    for (int64_t block_key : block_keys) {
        results.push_back(Cancel(instance_id, block_key));
    }
    return results;
}

bool MigrationManager::InsertActiveTaskLocked(CopyTaskContext ctx) {
    const std::string instance_id = ctx.instance_id;
    const int64_t block_key = ctx.block_key;
    auto &instance_tasks = active_tasks_by_instance_[instance_id];
    if (instance_tasks.count(block_key) > 0) {
        return false; // 已存在：调用方决定如何处理（回滚等）
    }
    const bool replica = ctx.is_replica_request;
    instance_tasks[block_key] = std::move(ctx);
    active_replica_count_ += replica;
    UpdateActiveTasksGauge();
    return true;
}

std::uint64_t MigrationManager::ReservePreparingTaskLocked(const MigrationRequest &request) {
    const auto copy_task_id = ++next_copy_task_id_;
    CopyTaskContext ctx;
    ctx.primary_epoch = primary_epoch_guard_.Capture();
    ctx.copy_task_id = copy_task_id;
    ctx.instance_group_name = request.instance_group_name;
    ctx.instance_id = request.instance_id;
    ctx.block_key = request.block_key;
    ctx.src_location_id = request.src_location_id;
    ctx.src_create_time = request.src_create_time;
    ctx.src_storage_name = request.src_storage_name;
    ctx.dst_storage_name = request.dst_storage_name;
    ctx.retention = request.retention;
    ctx.copy_execution_mode = request.copy_execution_mode;
    ctx.async_operation_id = request.async_operation_id;
    ctx.is_replica_request = request.is_replica_request;
    ctx.replica_generation = request.replica_generation;
    ctx.state = CopyTaskState::kPreparing;
    // InsertActiveTaskLocked 在同一个 task_mutex_ 临界区内完成存在性检查与插入，避免 check-then-insert 窗口。
    return InsertActiveTaskLocked(std::move(ctx)) ? copy_task_id : 0;
}

bool MigrationManager::UpdatePreparingTaskLocked(CopyTaskContext &ctx) {
    auto instance_iter = active_tasks_by_instance_.find(ctx.instance_id);
    if (instance_iter == active_tasks_by_instance_.end()) {
        return false;
    }
    auto task_iter = instance_iter->second.find(ctx.block_key);
    if (task_iter == instance_iter->second.end() || task_iter->second.state != CopyTaskState::kPreparing ||
        task_iter->second.copy_task_id != ctx.copy_task_id) {
        return false;
    }
    task_iter->second = ctx;
    task_iter->second.state = CopyTaskState::kPreparing;
    return true;
}

bool MigrationManager::MarkTaskRunningLocked(const std::string &instance_id, int64_t block_key) {
    auto instance_iter = active_tasks_by_instance_.find(instance_id);
    if (instance_iter == active_tasks_by_instance_.end()) {
        return false;
    }
    auto task_iter = instance_iter->second.find(block_key);
    if (task_iter == instance_iter->second.end() || task_iter->second.state != CopyTaskState::kPreparing) {
        return false;
    }
    task_iter->second.state = CopyTaskState::kRunning;
    return true;
}

bool MigrationManager::RemovePreparingTaskLocked(const std::string &instance_id,
                                                 int64_t block_key,
                                                 std::uint64_t copy_task_id) {
    auto instance_iter = active_tasks_by_instance_.find(instance_id);
    if (instance_iter == active_tasks_by_instance_.end()) {
        return false;
    }
    auto task_iter = instance_iter->second.find(block_key);
    if (task_iter == instance_iter->second.end() || task_iter->second.copy_task_id != copy_task_id ||
        (task_iter->second.state != CopyTaskState::kPreparing &&
         task_iter->second.state != CopyTaskState::kPrepareCancelling)) {
        return false;
    }
    return RemoveActiveTaskLocked(instance_id, block_key);
}

bool MigrationManager::RemoveActiveTaskLocked(const std::string &instance_id, int64_t block_key) {
    auto instance_iter = active_tasks_by_instance_.find(instance_id);
    if (instance_iter == active_tasks_by_instance_.end()) {
        return false;
    }
    const auto task = instance_iter->second.find(block_key);
    if (task == instance_iter->second.end()) {
        return false;
    }
    const bool replica = task->second.is_replica_request;
    instance_iter->second.erase(task);
    if (instance_iter->second.empty()) {
        active_tasks_by_instance_.erase(instance_iter);
    }
    if (replica) {
        --active_replica_count_;
        replica_capacity_cv_.notify_one();
    }
    UpdateActiveTasksGauge();
    return true;
}

bool MigrationManager::HasActiveTaskLocked(const std::string &instance_id, int64_t block_key) const {
    auto instance_iter = active_tasks_by_instance_.find(instance_id);
    return instance_iter != active_tasks_by_instance_.end() && instance_iter->second.count(block_key) > 0;
}

MigrationManager::ClaimResult MigrationManager::ClaimForCompletionLocked(const std::string &instance_id,
                                                                         int64_t block_key,
                                                                         CopyTaskContext &out_ctx,
                                                                         uint64_t copy_task_id) {
    auto instance_iter = active_tasks_by_instance_.find(instance_id);
    if (instance_iter == active_tasks_by_instance_.end()) {
        return ClaimResult::kNotFound;
    }
    auto task_iter = instance_iter->second.find(block_key);
    if (task_iter == instance_iter->second.end() || (copy_task_id != 0 && task_iter->second.copy_task_id != copy_task_id)) {
        return ClaimResult::kNotFound;
    }
    CopyTaskContext &task = task_iter->second;
    if (task.state == CopyTaskState::kPreparing || task.state == CopyTaskState::kPrepareCancelling) {
        return ClaimResult::kBusyPreparing;
    }
    if (task.state == CopyTaskState::kCancelling) {
        task.state = CopyTaskState::kCompleting;
        out_ctx = task; // 交由 CompleteCancelledTask 收尾（删 WRITING 目标、不 promote）
        return ClaimResult::kWasCancelling;
    }
    if (task.state == CopyTaskState::kCompleting || task.state == CopyTaskState::kUnresolvedReplica) {
        // kCompleting：完成路径仅单一 monitor 线程，正常不会重入。
        // kUnresolvedReplica：本条目已是收敛围栏而非在途拷贝，重入会重复结算指标；
        // 收敛只由 ProcessUnresolvedReplicaSwaps 推进。
        return ClaimResult::kBusyCompleting;
    }
    task.state = CopyTaskState::kCompleting; // 认领：此后并发 Cancel 走 busy 分支
    out_ctx = task;
    return ClaimResult::kClaimedRunning;
}

MigrationManager::CancelResult MigrationManager::MarkCancellingLocked(const std::string &instance_id,
                                                                      int64_t block_key) {
    auto instance_iter = active_tasks_by_instance_.find(instance_id);
    if (instance_iter == active_tasks_by_instance_.end()) {
        return CancelResult::kNotFound;
    }
    auto task_iter = instance_iter->second.find(block_key);
    if (task_iter == instance_iter->second.end()) {
        return CancelResult::kNotFound;
    }
    CopyTaskContext &task = task_iter->second;
    if (task.state == CopyTaskState::kPreparing) {
        task.state = CopyTaskState::kPrepareCancelling;
        return CancelResult::kMarkedPreparing;
    }
    if (task.state == CopyTaskState::kCompleting) {
        return CancelResult::kBusyCompleting; // 完成中，取消太晚
    }
    if (task.state == CopyTaskState::kUnresolvedReplica) {
        // 交换尚未在两个视图收敛：此 entry 是保护 tombstone 不被 orphan-WRITING 淘汰的
        // 活跃围栏，不是可取消的在途拷贝。落到下面的默认分支会把它标成 kCancelling，
        // 随后由取消收尾物理删除目标，释放持久源仍引用的旧地址。
        return CancelResult::kBusyCompleting;
    }
    if (task.state == CopyTaskState::kPrepareCancelling || task.state == CopyTaskState::kCancelling) {
        return CancelResult::kAlreadyCancelling; // 幂等
    }
    task.state = CopyTaskState::kCancelling; // 标记；收尾推迟到 future 完成时由 monitor 执行
    return CancelResult::kMarked;
}

bool MigrationManager::HasMigrationTask(const std::string &instance_id, int64_t block_key) const {
    std::lock_guard<std::mutex> lock(task_mutex_);
    return HasActiveTaskLocked(instance_id, block_key);
}

bool MigrationManager::HasActiveCopyTargetLocation(const std::string &instance_id,
                                                   int64_t block_key,
                                                   const std::string &location_id) const {
    if (location_id.empty()) {
        return false;
    }
    // 作用域限定为 (instance_id, block_key)：一次 copy 任务的目标 location 属于同一 block；
    // 直接 O(1) 定位，避免全表扫描，也避免跨 instance/block 的 id 碰撞误判。
    std::lock_guard<std::mutex> lock(task_mutex_);
    auto instance_iter = active_tasks_by_instance_.find(instance_id);
    if (instance_iter == active_tasks_by_instance_.end()) {
        return false;
    }
    auto task_iter = instance_iter->second.find(block_key);
    if (task_iter == instance_iter->second.end()) {
        return false;
    }
    const CopyTaskContext &task = task_iter->second;
    // BatchAddLocation 可能已经提交、但 location_id 尚未返回给提交线程。
    // 此时按 (instance, block) 临时保护所有 WRITING location；id 一旦绑定即恢复精确匹配。
    return task.HasUnboundTarget() || task.dst_location_id == location_id;
}

bool MigrationManager::HasActiveCopySourceLocation(const std::string &instance_id,
                                                   int64_t block_key,
                                                   const std::string &location_id) const {
    if (location_id.empty()) {
        return false;
    }
    std::lock_guard<std::mutex> lock(task_mutex_);
    auto instance_iter = active_tasks_by_instance_.find(instance_id);
    if (instance_iter == active_tasks_by_instance_.end()) {
        return false;
    }
    auto task_iter = instance_iter->second.find(block_key);
    if (task_iter == instance_iter->second.end()) {
        return false;
    }
    // 不按状态过滤：表内条目一律处于活跃态（含 kUnresolvedReplica 收敛围栏）。
    return task_iter->second.src_location_id == location_id;
}

CopyLocationFenceSnapshot MigrationManager::SnapshotCopyLocationFences(const std::string &instance_id,
                                                                       const KeyVector &keys) const {
    CopyLocationFenceSnapshot snapshot;
    std::lock_guard lock(task_mutex_);
    const auto instance = active_tasks_by_instance_.find(instance_id);
    if (instance == active_tasks_by_instance_.end()) {
        return snapshot;
    }
    for (const auto key : keys) {
        const auto entry = instance->second.find(key);
        if (entry != instance->second.end()) {
            const auto &task = entry->second;
            snapshot.try_emplace(key,
                                 CopyLocationFence{task.src_location_id,
                                                   task.dst_location_id,
                                                   task.HasUnboundTarget(),
                                                   task.copy_task_id,
                                                   task.replica_swap_unresolved});
        }
    }
    return snapshot;
}

size_t MigrationManager::ActiveTaskCountUnsafe() const {
    size_t total = 0;
    for (const auto &instance_entry : active_tasks_by_instance_) {
        total += instance_entry.second.size();
    }
    return total;
}

size_t MigrationManager::ActiveTaskCount() const {
    std::lock_guard<std::mutex> lock(task_mutex_);
    return ActiveTaskCountUnsafe();
}

size_t MigrationManager::ActiveTaskCountForGroupUnsafe(const std::string &instance_group_name) const {
    size_t total = 0;
    for (const auto &instance_entry : active_tasks_by_instance_) {
        for (const auto &task_entry : instance_entry.second) {
            if (task_entry.second.instance_group_name == instance_group_name) {
                ++total;
            }
        }
    }
    return total;
}

size_t MigrationManager::ActiveTaskCountForGroup(const std::string &instance_group_name) const {
    std::lock_guard<std::mutex> lock(task_mutex_);
    return ActiveTaskCountForGroupUnsafe(instance_group_name);
}

ReplicaSlots::~ReplicaSlots() {
    if (remaining_ != 0) {
        owner_.ReleaseReplicaSlots(remaining_);
    }
}

ReplicaSlots MigrationManager::AcquireReplicaSlots(size_t limit, size_t want, const std::atomic<bool> &trigger_running) {
    std::unique_lock<std::mutex> lock(task_mutex_);
    const auto stopped = [&] {
        return !trigger_running.load(std::memory_order_acquire) ||
               !accepting_copy_submissions_.load(std::memory_order_acquire);
    };
    replica_capacity_cv_.wait(lock, [&] {
        return stopped() || active_replica_count_ + reserved_replica_slots_ < limit;
    });
    if (stopped()) {
        return ReplicaSlots(*this, 0);
    }
    const auto count = std::min(want, limit - active_replica_count_ - reserved_replica_slots_);
    reserved_replica_slots_ += count;
    return ReplicaSlots(*this, count);
}

void MigrationManager::ReleaseReplicaSlots(size_t count) {
    {
        std::lock_guard<std::mutex> lock(task_mutex_);
        reserved_replica_slots_ -= count;
    }
    if (count == 1) {
        replica_capacity_cv_.notify_one();
    } else {
        replica_capacity_cv_.notify_all();
    }
}

void MigrationManager::WakeReplicaCapacityWaiters() {
    // Synchronize with waiters between their stop check and sleeping.
    { std::lock_guard<std::mutex> lock(task_mutex_); }
    replica_capacity_cv_.notify_all();
}

size_t MigrationManager::ActiveReplicaCount() const {
    std::lock_guard<std::mutex> lock(task_mutex_);
    return active_replica_count_;
}

size_t MigrationManager::ActiveTaskCountForInstances(const std::vector<std::string> &instance_ids) const {
    std::lock_guard<std::mutex> lock(task_mutex_);
    size_t total = 0;
    for (const auto &id : instance_ids) {
        auto it = active_tasks_by_instance_.find(id);
        if (it != active_tasks_by_instance_.end()) {
            total += it->second.size();
        }
    }
    return total;
}

std::vector<int64_t> MigrationManager::GetActiveBlockKeysForInstance(const std::string &instance_id) const {
    std::lock_guard<std::mutex> lock(task_mutex_);
    auto instance_iter = active_tasks_by_instance_.find(instance_id);
    if (instance_iter == active_tasks_by_instance_.end()) {
        return {};
    }
    std::vector<int64_t> keys;
    keys.reserve(instance_iter->second.size());
    for (const auto &entry : instance_iter->second) {
        keys.push_back(entry.first);
    }
    return keys;
}

bool MigrationManager::HasDrainableCopyTask(const std::string &instance_id) const {
    std::lock_guard<std::mutex> lock(task_mutex_);
    auto instance_iter = active_tasks_by_instance_.find(instance_id);
    if (instance_iter == active_tasks_by_instance_.end()) {
        return false;
    }
    for (const auto &entry : instance_iter->second) {
        if (!entry.second.replica_swap_unresolved) {
            return true;
        }
    }
    return false;
}

void MigrationManager::BeginDrainingInstance(const std::string &instance_id) {
    std::lock_guard<std::mutex> lock(copy_submission_mutex_);
    draining_instances_.insert(instance_id);
}

void MigrationManager::EndDrainingInstance(const std::string &instance_id) {
    std::lock_guard<std::mutex> lock(copy_submission_mutex_);
    draining_instances_.erase(instance_id);
}

std::string MigrationManager::GetActiveTaskDstLocation(const std::string &instance_id, int64_t block_key) const {
    std::lock_guard<std::mutex> lock(task_mutex_);
    auto instance_iter = active_tasks_by_instance_.find(instance_id);
    if (instance_iter == active_tasks_by_instance_.end()) {
        return std::string();
    }
    auto iter = instance_iter->second.find(block_key);
    if (iter == instance_iter->second.end()) {
        return std::string();
    }
    return iter->second.dst_location_id;
}

void MigrationManager::DebugInsertActiveCopyTask(const std::string &instance_id,
                                                 int64_t block_key,
                                                 const std::string &dst_location_id) {
    std::lock_guard<std::mutex> lock(task_mutex_);
    CopyTaskContext ctx;
    ctx.instance_id = instance_id;
    ctx.block_key = block_key;
    ctx.dst_location_id = dst_location_id;
    InsertActiveTaskLocked(std::move(ctx));
}

void MigrationManager::DebugEnableCopySubmissionsForTest() {
    accepting_copy_submissions_.store(true, std::memory_order_release);
}

MigrationManager::CopyAdmission MigrationManager::CheckCopyAdmission(const std::string &instance_id,
                                                                     int64_t block_key,
                                                                     const CacheLocationMap &loc_map,
                                                                     const std::string &src_storage_name,
                                                                     const std::string &dst_storage_name,
                                                                     bool relax_target_coverage) const {
    if (HasMigrationTask(instance_id, block_key)) {
        return {CopyAdmissionStatus::kAlreadyMigrating, nullptr};
    }
    const auto src_locations = FindLocationsOnStorage(loc_map, src_storage_name, {CacheLocationStatus::CLS_SERVING});
    if (src_locations.empty()) {
        return {CopyAdmissionStatus::kSourceServingNotFound, nullptr};
    }
    if (relax_target_coverage) {
        // 副本复制的源与目标同 storage，覆盖计算必然判成 kTargetServingExists；
        // 这里只要求源端仍 SERVING，加副本由 BatchSubmit 的 per-block 去重兜底。
        return {CopyAdmissionStatus::kAccept, src_locations.front()};
    }

    // 按目标 storage 上多个 location 的联合覆盖判断，替代旧的 per-location 全覆盖。
    // 建索引一次 O(L·S),之后 per-source O(S) set lookup。
    const auto serving_covered = CollectCoveredSpecNames(loc_map, dst_storage_name, {CacheLocationStatus::CLS_SERVING});
    const auto all_covered = CollectCoveredSpecNames(
        loc_map, dst_storage_name, {CacheLocationStatus::CLS_SERVING, CacheLocationStatus::CLS_WRITING});

    auto specs_covered_by = [](const CacheLocation &src, const std::unordered_set<std::string> &covered) {
        for (size_t i = 0; i < src.SpecCount(); ++i) {
            if (covered.count(src.SpecName(i)) == 0) {
                return false;
            }
        }
        return true;
    };

    bool all_sources_covered_by_serving = true;
    for (const auto *src_loc : src_locations) {
        if (specs_covered_by(*src_loc, serving_covered)) {
            continue;
        }
        all_sources_covered_by_serving = false;
        if (specs_covered_by(*src_loc, all_covered)) {
            continue;
        }
        // 该 source 既未被 SERVING 也未被 SERVING∪WRITING 联合覆盖 → 需要 copy。
        return {CopyAdmissionStatus::kAccept, src_loc};
    }

    // 循环走完未 return kAccept：每个 source 都被 serving∪writing 覆盖。
    if (all_sources_covered_by_serving) {
        return {CopyAdmissionStatus::kTargetServingExists, nullptr};
    }
    // 上面已排除"全部 SERVING 覆盖"，故此处必为有 WRITING 参与的联合覆盖。
    return {CopyAdmissionStatus::kTargetWritingExists, nullptr};
}

std::pair<ErrorCode, std::vector<std::int64_t>>
MigrationManager::SelectMigrationCandidateKeys(RequestContext *request_context,
                                               const std::string &trace_id,
                                               const std::vector<int64_t> &explicit_block_keys,
                                               int64_t sample_count,
                                               const std::shared_ptr<MetaIndexer> &meta_indexer) const {
    std::vector<std::int64_t> candidate_keys;
    if (!explicit_block_keys.empty()) {
        candidate_keys.reserve(explicit_block_keys.size());
        std::unordered_set<int64_t> seen;
        seen.reserve(explicit_block_keys.size());
        for (const auto block_key : explicit_block_keys) {
            if (seen.insert(block_key).second) {
                candidate_keys.push_back(block_key);
            }
        }
        return {EC_OK, std::move(candidate_keys)};
    }

    constexpr int64_t kDefaultMigrateSampleCount = 100;
    const int64_t count = sample_count > 0 ? sample_count : kDefaultMigrateSampleCount;
    if (const auto ec = meta_indexer->SampleReclaimKeys(request_context, count, candidate_keys); ec != EC_OK) {
        KVCM_LOG_WARN("[%s] MigrateCache sample keys failed, ec %d", trace_id.c_str(), ec);
        return {ec, {}};
    }
    return {EC_OK, std::move(candidate_keys)};
}

std::size_t MigrationManager::AsyncMigrationPrepareKeyHash::operator()(const AsyncMigrationPrepareKey &key) const {
    std::size_t seed = std::hash<std::uint64_t>{}(key.generation);
    const auto combine = [&seed](std::size_t value) { seed ^= value + 0x9e3779b9 + (seed << 6) + (seed >> 2); };
    combine(std::hash<std::string>{}(key.instance_group_name));
    combine(std::hash<std::string>{}(key.instance_id));
    combine(std::hash<std::string>{}(key.source_storage_name));
    combine(std::hash<std::string>{}(key.target_storage_name));
    return seed;
}

std::size_t MigrationManager::PendingAsyncMigrationPrepareCountForTest() const {
    std::lock_guard<std::mutex> lock(async_prepare_mutex_);
    return pending_async_prepare_jobs_.size();
}

std::size_t MigrationManager::PendingAsyncMigrationPrepareCountForGroup(const std::string &instance_group_name) const {
    std::lock_guard<std::mutex> lock(async_prepare_mutex_);
    return static_cast<std::size_t>(std::count_if(pending_async_prepare_jobs_.begin(),
                                                  pending_async_prepare_jobs_.end(),
                                                  [&instance_group_name](const AsyncMigrationPrepareKey &key) {
                                                      return key.instance_group_name == instance_group_name;
                                                  }));
}

void MigrationManager::FinishAsyncMigrationPrepare(const AsyncMigrationPrepareKey &key) {
    std::lock_guard<std::mutex> lock(async_prepare_mutex_);
    pending_async_prepare_jobs_.erase(key);
}

bool MigrationManager::SubmitAsyncMigrationPrepare(AsyncMigrationPrepareJob job) {
    if (!schedule_plan_executor_ || !accepting_copy_submissions_.load(std::memory_order_acquire) ||
        job.instance_group_name.empty() || job.instance_id.empty() || job.source_storage_name.empty() ||
        job.target_storage_name.empty() || job.block_keys.empty() ||
        job.pending_location_ids_by_block.size() != job.block_keys.size()) {
        return false;
    }

    const auto generation = copy_submission_generation_.load(std::memory_order_acquire);
    AsyncMigrationPrepareKey key{
        generation, job.instance_group_name, job.instance_id, job.source_storage_name, job.target_storage_name};
    {
        std::lock_guard<std::mutex> lock(async_prepare_mutex_);
        if (!accepting_copy_submissions_.load(std::memory_order_acquire) ||
            copy_submission_generation_.load(std::memory_order_acquire) != generation ||
            pending_async_prepare_jobs_.size() >= kMaxPendingAsyncMigrationPrepareJobs ||
            !pending_async_prepare_jobs_.insert(key).second) {
            return false;
        }
    }

    auto weak_self = weak_from_this();
    if (weak_self.expired()) {
        FinishAsyncMigrationPrepare(key);
        return false;
    }
    auto execute_task = [weak_self, key, job = std::move(job)]() mutable {
        auto self = weak_self.lock();
        if (!self) {
            return;
        }
        try {
            self->RunAsyncMigrationPrepare(std::move(job), key.generation);
        } catch (const std::exception &e) {
            KVCM_LOG_ERROR("async migration prepare threw exception: %s", e.what());
        } catch (...) {
            KVCM_LOG_ERROR("async migration prepare threw unknown exception");
        }
        self->FinishAsyncMigrationPrepare(key);
    };
    auto cancel_task = [weak_self, key]() {
        if (auto self = weak_self.lock()) {
            self->FinishAsyncMigrationPrepare(key);
        }
    };
    if (!schedule_plan_executor_->SubmitTask(ScheduleTaskClass::kMigrationPrepare,
                                             std::move(execute_task),
                                             std::chrono::microseconds::zero(),
                                             std::move(cancel_task))) {
        FinishAsyncMigrationPrepare(key);
        return false;
    }
    return true;
}

void MigrationManager::RunAsyncMigrationPrepare(AsyncMigrationPrepareJob job, std::uint64_t generation) {
    const auto prepare_and_dispatch = [&]() -> DispatchBatchResult {
        if (!accepting_copy_submissions_.load(std::memory_order_acquire) ||
            copy_submission_generation_.load(std::memory_order_acquire) != generation || !registry_manager_ ||
            !meta_indexer_manager_ || !data_storage_manager_) {
            return {};
        }

        // Prepare 会读取 Registry/Meta/DataStorage，必须与 leader cleanup 使用同一个 lifecycle
        // barrier。Stop 先关闭 gate，再取 unique lock：已运行 Job 收口后才能清理依赖；排队 Job
        // 随后取得 shared lock 时会因 generation/gate 变化直接退出，不再访问已清理资源。
        std::shared_lock<std::shared_mutex> lifecycle_lock(copy_submission_lifecycle_mutex_);
        if (!accepting_copy_submissions_.load(std::memory_order_acquire) ||
            copy_submission_generation_.load(std::memory_order_acquire) != generation) {
            return {};
        }

        auto request_context = std::make_shared<RequestContext>(job.trace_id);
        const auto instance_info = registry_manager_->GetInstanceInfo(request_context.get(), job.instance_id);
        if (!instance_info || instance_info->instance_group_name() != job.instance_group_name) {
            return {};
        }
        const auto cache_config = registry_manager_->GetCacheConfig(job.instance_group_name);
        if (!cache_config) {
            return {};
        }

        std::shared_ptr<MigrationStrategy> current_strategy;
        for (const auto &strategy : cache_config->migration_strategies()) {
            if (strategy && strategy->source_storage_name() == job.source_storage_name &&
                strategy->target_storage_name() == job.target_storage_name) {
                if (current_strategy) {
                    // Config validation rejects duplicate routes. Fail closed here as well because recovered
                    // legacy data or direct in-process mutation may bypass the normal validation entrypoint.
                    KVCM_LOG_ERROR("duplicate migration route in instance group [%s]: [%s] -> [%s]",
                                   job.instance_group_name.c_str(),
                                   job.source_storage_name.c_str(),
                                   job.target_storage_name.c_str());
                    return {};
                }
                current_strategy = strategy;
            }
        }
        if (!current_strategy) {
            return {};
        }
        const bool copy_enabled = current_strategy->methods().copy().enabled();
        const bool mark_enabled = current_strategy->methods().mark().enabled();
        if ((!copy_enabled && !mark_enabled) ||
            data_storage_manager_->GetDataStorageBackend(job.source_storage_name) == nullptr ||
            data_storage_manager_->GetDataStorageBackend(job.target_storage_name) == nullptr) {
            return {};
        }

        const auto indexer = meta_indexer_manager_->GetMetaIndexer(job.instance_id);
        if (!indexer) {
            return {};
        }
        MetaSearcher meta_searcher(indexer);
        std::vector<CacheLocationMap> loc_maps;
        BlockMask empty_mask;
        if (meta_searcher.BatchGetLocation(request_context.get(), job.block_keys, empty_mask, loc_maps) != EC_OK ||
            loc_maps.size() != job.block_keys.size()) {
            return {};
        }

        for (std::size_t block_idx = 0; block_idx < loc_maps.size(); ++block_idx) {
            if (job.pending_location_ids_by_block[block_idx].empty()) {
                continue;
            }
            const std::unordered_set<std::string> pending_ids(job.pending_location_ids_by_block[block_idx].begin(),
                                                              job.pending_location_ids_by_block[block_idx].end());
            auto &loc_map = loc_maps[block_idx];
            for (auto it = loc_map.begin(); it != loc_map.end();) {
                if (pending_ids.count(it->first) > 0) {
                    it = loc_map.erase(it);
                } else {
                    ++it;
                }
            }
        }

        const auto configured_copy_concurrency = cache_config->effective_migration_copy_max_concurrency();
        const std::size_t max_concurrent_copy =
            configured_copy_concurrency > 0 ? static_cast<std::size_t>(configured_copy_concurrency) : 0;
        DispatchBatchParams params;
        params.do_copy = copy_enabled;
        params.do_mark = mark_enabled;
        params.copy_limit = CopyConcurrencyLimit{job.instance_group_name, max_concurrent_copy};
        const auto active_copy_count = ActiveTaskCountForGroup(job.instance_group_name);
        params.max_copy_slots = max_concurrent_copy > active_copy_count ? max_concurrent_copy - active_copy_count : 0;
        params.retention = current_strategy->retention();
        params.copy_execution_mode = cache_config->migration_copy_execution_mode();
        params.copy_max_inflight_bytes = cache_config->migration_copy_max_inflight_bytes();
        params.async_copy_options.operation_deadline_ms = cache_config->migration_copy_operation_deadline_ms();
        params.async_copy_options.initial_poll_interval_ms = cache_config->migration_copy_poll_initial_interval_ms();
        params.async_copy_options.max_poll_interval_ms = cache_config->migration_copy_poll_max_interval_ms();
        params.async_copy_options.connect_timeout_ms = cache_config->migration_copy_connect_timeout_ms();
        params.async_copy_options.submit_timeout_ms = cache_config->migration_copy_submit_timeout_ms();
        params.async_copy_options.query_timeout_ms = cache_config->migration_copy_query_timeout_ms();
        params.mark_timeout_ms = current_strategy->methods().mark().timeout_ms();
        params.dedup_marks = true;
        return DispatchMigrationBatchWithLifecycleLockHeld(job.trace_id,
                                                           job.instance_id,
                                                           job.source_storage_name,
                                                           job.target_storage_name,
                                                           job.block_keys,
                                                           loc_maps,
                                                           params);
    };

    const auto dispatch = prepare_and_dispatch();
    // Callback is deliberately outside the lifecycle shared lock; it must not extend Stop latency
    // or create a shared-to-exclusive lock upgrade path.
    if (!job.on_dispatched) {
        return;
    }
    try {
        job.on_dispatched(dispatch);
    } catch (const std::exception &e) {
        KVCM_LOG_ERROR("async migration dispatch callback threw exception: %s", e.what());
    } catch (...) {
        KVCM_LOG_ERROR("async migration dispatch callback threw unknown exception");
    }
}

MigrationManager::MigrateResult MigrationManager::MigrateCache(RequestContext *request_context,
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
                                                               int64_t mark_timeout_ms) {
    MigrateResult result;

    // meta_indexer 由 facade 保证非空（instance 存在性已前置校验）；防御性再查一次。
    if (meta_indexer == nullptr) {
        result.ec = EC_INSTANCE_NOT_EXIST;
        result.message = "instance not found: " + instance_id;
        return result;
    }

    // 1. 选候选 block_keys：显式 block_keys 优先；否则按 rule 采样 + 过滤。
    auto [select_ec, candidate_keys] =
        SelectMigrationCandidateKeys(request_context, trace_id, explicit_block_keys, sample_count, meta_indexer);
    if (select_ec != EC_OK) {
        result.ec = select_ec;
        result.message = "select migration candidate keys failed";
        return result;
    }

    const int64_t total = static_cast<int64_t>(candidate_keys.size());
    if (candidate_keys.empty()) {
        result.ec = EC_OK;
        result.accepted = 0;
        result.rejected = 0;
        result.message = "no candidate to migrate";
        return result;
    }

    // 2. 取各 block 的 location，准入过滤（在源 storage 上、SERVING、未在迁移中、目标无副本）。
    MetaSearcher meta_searcher(meta_indexer);
    std::vector<CacheLocationMap> loc_maps;
    BlockMask empty_mask;
    if (const auto ec = meta_searcher.BatchGetLocation(request_context, candidate_keys, empty_mask, loc_maps);
        ec != EC_OK || loc_maps.size() != candidate_keys.size()) {
        result.ec = EC_ERROR;
        result.message = "get cache location failed";
        return result;
    }

    // 准入、分发和 fallback 委派共享 DispatchMigrationBatch。
    DispatchBatchParams params;
    params.do_copy = do_copy;
    params.do_mark = do_mark;
    params.copy_limit = CopyConcurrencyLimit{instance_group_name, copy_max_concurrency};
    params.mark_timeout_ms = mark_timeout_ms;
    if (registry_manager_) {
        if (const auto cache_config = registry_manager_->GetCacheConfig(instance_group_name); cache_config) {
            // Read the mode and its limit from the same configuration snapshot.
            const auto concurrency = cache_config->effective_migration_copy_max_concurrency();
            params.copy_limit.max_concurrency = concurrency > 0 ? static_cast<std::size_t>(concurrency) : 0;
            params.copy_execution_mode = cache_config->migration_copy_execution_mode();
            params.copy_max_inflight_bytes = cache_config->migration_copy_max_inflight_bytes();
            params.async_copy_options.operation_deadline_ms = cache_config->migration_copy_operation_deadline_ms();
            params.async_copy_options.initial_poll_interval_ms =
                cache_config->migration_copy_poll_initial_interval_ms();
            params.async_copy_options.max_poll_interval_ms = cache_config->migration_copy_poll_max_interval_ms();
            params.async_copy_options.connect_timeout_ms = cache_config->migration_copy_connect_timeout_ms();
            params.async_copy_options.submit_timeout_ms = cache_config->migration_copy_submit_timeout_ms();
            params.async_copy_options.query_timeout_ms = cache_config->migration_copy_query_timeout_ms();
        }
    }
    const auto dispatch =
        DispatchMigrationBatch(trace_id, instance_id, src_name, dst_name, candidate_keys, loc_maps, params);

    result.ec = EC_OK;
    result.accepted = dispatch.copy_submitted + dispatch.mark_submitted;
    result.rejected = total - result.accepted;
    result.message = "migrate cache dispatched";
    return result;
}

MigrationManager::DispatchBatchResult
MigrationManager::DispatchMigrationBatch(const std::string &trace_id,
                                         const std::string &instance_id,
                                         const std::string &src_name,
                                         const std::string &dst_name,
                                         const std::vector<int64_t> &batch,
                                         const std::vector<CacheLocationMap> &loc_maps,
                                         const DispatchBatchParams &params) {
    DispatchBatchResult result;
    if (batch.empty() || loc_maps.size() != batch.size()) {
        return result;
    }
    if (!accepting_copy_submissions_.load(std::memory_order_acquire)) {
        return result;
    }
    // Copy 与 Mark 必须位于同一个 leader-lifecycle barrier 内。否则 Stop 可能在异步 Job
    // 完成 fresh read 后关闭 Copy gate，但 Job 仍继续写入 Mark。
    std::shared_lock<std::shared_mutex> lifecycle_lock(copy_submission_lifecycle_mutex_);
    if (!accepting_copy_submissions_.load(std::memory_order_acquire)) {
        return result;
    }
    return DispatchMigrationBatchWithLifecycleLockHeld(
        trace_id, instance_id, src_name, dst_name, batch, loc_maps, params);
}

MigrationManager::DispatchBatchResult
MigrationManager::DispatchMigrationBatchWithLifecycleLockHeld(const std::string &trace_id,
                                                              const std::string &instance_id,
                                                              const std::string &src_name,
                                                              const std::string &dst_name,
                                                              const std::vector<int64_t> &batch,
                                                              const std::vector<CacheLocationMap> &loc_maps,
                                                              const DispatchBatchParams &params) {
    DispatchBatchResult result;
    if (batch.empty() || loc_maps.size() != batch.size()) {
        return result;
    }

    // 10a: mark 去重用 batch 查询替代逐 block IsMarkedForTieredWrite（N 次 meta 往返 → 1 次）。
    std::unordered_set<int64_t> already_marked;
    std::unordered_set<int64_t> mark_query_failed;
    if (params.do_mark && params.dedup_marks) {
        std::vector<MarkQueryResult> mark_results;
        const auto mark_query_ec = BatchGetTieredWriteTargets(instance_id, batch, mark_results);
        if (mark_query_ec != EC_OK) {
            KVCM_LOG_WARN("[%s] mark dedup query partially failed for instance %s, ec %d; failed keys will retry",
                          trace_id.c_str(),
                          instance_id.c_str(),
                          mark_query_ec);
        }
        for (std::size_t i = 0; i < batch.size() && i < mark_results.size(); ++i) {
            if (mark_results[i].HasValidMark()) {
                already_marked.insert(batch[i]);
            } else if (mark_results[i].IsReadError()) {
                // 无法确认已有 mark 时不覆盖未知状态，留待下一轮 reclaimer 重试。
                mark_query_failed.insert(batch[i]);
            }
        }
    }

    // 准入过滤 + 收集 copy / mark 候选
    std::vector<MigrationRequest> copy_reqs;
    std::vector<int64_t> copy_block_keys;
    std::vector<int64_t> mark_keys;
    std::unordered_set<int64_t> seen_block_keys;
    const auto queue_mark = [&](int64_t block_key) {
        if (params.do_mark && already_marked.count(block_key) == 0 && mark_query_failed.count(block_key) == 0) {
            mark_keys.push_back(block_key);
        }
    };
    for (std::size_t i = 0; i < batch.size(); ++i) {
        const int64_t block_key = batch[i];
        if (!seen_block_keys.insert(block_key).second) {
            // A duplicate rejected by BatchSubmit must not fall back to MARK
            // after this same block has already been admitted for COPY.
            continue;
        }
        // A candidate does not consume a group slot until both concurrency and
        // byte admission succeed. Let BatchSubmit inspect the remaining batch
        // after an oversized candidate, while retaining the soft cap for legacy
        // internal callers that do not provide a group hard limit.
        const bool try_copy =
            params.do_copy &&
            (params.copy_limit.enabled() ? params.max_copy_slots != 0 : copy_reqs.size() < params.max_copy_slots);
        const auto admission =
            CheckCopyAdmission(instance_id, block_key, loc_maps[i], src_name, dst_name, params.relax_target_coverage);
        if (admission.status != CopyAdmissionStatus::kAccept || admission.src_location == nullptr) {
            continue;
        }
        if (try_copy) {
            MigrationRequest req;
            req.instance_group_name = params.copy_limit.instance_group_name;
            req.instance_id = instance_id;
            req.block_key = block_key;
            req.src_location_id = admission.src_location->id();
            req.src_storage_name = src_name;
            req.dst_storage_name = dst_name;
            req.retention = params.retention;
            req.copy_execution_mode = params.copy_execution_mode;
            req.copy_max_inflight_bytes = params.copy_max_inflight_bytes;
            req.async_copy_options = params.async_copy_options;
            req.src_specs = CopySourceSpecs(*admission.src_location);
            req.src_cache_key_meta = admission.src_location->cache_key_meta();
            req.allocation_session_id = admission.src_location->allocation_session_id();
            req.src_create_time = admission.src_location->create_time();
            copy_block_keys.push_back(block_key);
            copy_reqs.push_back(std::move(req));
            continue; // Copy 优先：已进入 copy 的 block 不再重复 mark。
        }
        queue_mark(block_key);
    }

    // 分发
    if (!copy_reqs.empty()) {
        const auto results = BatchSubmit(trace_id, std::move(copy_reqs), params.copy_limit, true);
        for (std::size_t i = 0; i < results.size(); ++i) {
            if (results[i] == EC_OK) {
                ++result.copy_submitted;
            } else {
                ++result.copy_failed;
                if (i < copy_block_keys.size()) {
                    queue_mark(copy_block_keys[i]); // copy 失败时 fallback 到 mark，仍遵循 mark 去重规则
                }
            }
        }
    }
    if (params.do_mark && !mark_keys.empty()) {
        const auto mark_ec = MarkForTieredWrite(instance_id, mark_keys, dst_name, params.mark_timeout_ms);
        if (mark_ec == EC_OK) {
            result.mark_submitted = static_cast<int64_t>(mark_keys.size());
        }
    }
    return result;
}

MigrationManager::MigrationStats MigrationManager::GetStats() const {
    MigrationStats stats;
    stats.copy_submitted = stat_copy_submitted_.load(std::memory_order_relaxed);
    stats.copy_completed = stat_copy_completed_.load(std::memory_order_relaxed);
    stats.copy_failed = stat_copy_failed_.load(std::memory_order_relaxed);
    stats.copy_cancelled = stat_copy_cancelled_.load(std::memory_order_relaxed);
    stats.async_copy_unknown = stat_async_copy_unknown_.load(std::memory_order_relaxed);
    stats.marks_added = stat_marks_added_.load(std::memory_order_relaxed);
    stats.marks_cleared = stat_marks_cleared_.load(std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(task_mutex_);
        stats.active_copy_tasks = ActiveTaskCountUnsafe();
    }
    {
        std::lock_guard<std::mutex> lock(async_copy_usage_mutex_);
        for (const auto &[_, usage] : async_copy_usage_by_group_) {
            stats.async_copy_inflight_operations += usage.inflight_operations;
            stats.async_copy_inflight_bytes += usage.inflight_bytes;
        }
    }
    // 持久化方案下无内存表，active_marks 为 best-effort 近似（added - cleared）。
    const uint64_t added = stats.marks_added;
    const uint64_t cleared = stats.marks_cleared;
    stats.active_marks = added > cleared ? static_cast<size_t>(added - cleared) : 0;
    return stats;
}

} // namespace kv_cache_manager
