#include <algorithm>
#include <chrono>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>

#include "src/master/common/logger.h"
#include "src/master/common/loop_thread.h"
#include "src/master/common/request_context.h"
#include "src/master/common/string_util.h"
#include "src/master/config/instance_group.h"
#include "src/master/config/instance_info.h"
#include "src/master/config/registry_manager.h"
#include "src/master/manager/cache_manager.h"
#include "src/master/manager/meta_searcher_manager.h"
#include "src/master/manager/migration_manager.h"
#include "src/master/meta/common.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/meta_indexer_manager.h"
#include "src/master/metrics/metrics_lifecycle.h"
#include "src/master/metrics/metrics_registry.h"

namespace kv_cache_manager {

namespace {
constexpr int kIdleReclaimLogPeriodSeconds = 10;
constexpr auto kPendingProbeBackoff = std::chrono::seconds(30);
constexpr auto kPendingCommitBackoff = std::chrono::seconds(10);

void RecordIdleReclaimResult(MetricsRegistry *registry, const char *result) noexcept {
    try {
        if (registry) {
            ++registry->GetCounter("idle_instance_reclaim.result_count", {{"result", result}});
        }
    } catch (...) {
        KVCM_PERIOD_LOG_WARN(kIdleReclaimLogPeriodSeconds, "failed to record idle instance reclaim result");
    }
}
} // namespace

void CacheManager::RememberIdleInstance(const InstanceInfoConstPtr &instance) {
    if (!idle_reclaim_supported_ || !instance) {
        return;
    }
    const auto &id = instance->instance_id();
    std::shared_ptr<IdleInstanceActivity> current;
    if (idle_activities_.Get(id, current) && current->instance == instance) {
        return;
    }
    auto activity = std::make_shared<IdleInstanceActivity>();
    activity->instance = instance;
    activity->last_access = std::chrono::steady_clock::now();
    if (current) {
        idle_activities_.Upsert(id, activity);
    } else {
        idle_activities_.TryEmplace(id, std::move(activity));
    }
}

std::shared_ptr<void>
CacheManager::TrackIdleInstanceRequest(const std::string &instance_id, bool *closing, bool record_activity) {
    // Only asynchronous work (write sessions, EventReport cleanup) can outlive
    // its worker. Keep those leases across a later enable, even with all groups off.
    if (!idle_reclaim_supported_ || (record_activity && !registry_manager_->HasIdleReclaimGroups()) ||
        instance_id.empty()) {
        return {};
    }
    std::shared_ptr<IdleInstanceActivity> activity;
    if (!idle_activities_.Get(instance_id, activity)) {
        return {};
    }
    // While any group is enabled, retain requests even before their first scan.
    if (!activity->observing.load()) {
        return activity;
    }
    std::unique_lock lock(activity->mutex);
    // A replaced group no longer needs activity updates. If still enabled,
    // its next scan will start a new observation window.
    if (!activity->closing && activity->group.expired()) {
        activity->observing.store(false);
        return activity;
    }
    if (closing) {
        *closing = activity->closing;
        if (*closing) {
            lock.unlock();
            if (record_activity) {
                RecordIdleReclaimResult(metrics_registry_.get(), "closing_rejected");
            }
            return {};
        }
    }
    if (record_activity) {
        activity->last_access = std::chrono::steady_clock::now();
        ++activity->revision;
    }
    return activity;
}

void CacheManager::StartIdleInstanceReclaim(std::function<bool(std::chrono::steady_clock::time_point)> has_older_work) {
    if (!idle_reclaim_supported_ || idle_reclaim_worker_) {
        return;
    }
    idle_has_older_work_ = std::move(has_older_work);
    try {
        idle_reclaim_worker_ =
            LoopThread::CreateLoopThread([this] { RunIdleInstanceReclaim(); }, 1000000, "IdleInstanceGC", true);
    } catch (const std::exception &e) {
        KVCM_LOG_WARN("failed to start idle instance reclaim worker: %s", e.what());
    }
}

void CacheManager::JoinIdleInstanceReclaim() {
    RequestStopIdleInstanceReclaim();
    if (idle_reclaim_worker_) {
        idle_reclaim_worker_->Stop();
        idle_reclaim_worker_.reset();
    }
    idle_activities_.Clear();
    idle_pending_retry_after_.clear();
    ResetIdleInstanceProbe();
    idle_scan_after_.clear();
    idle_has_older_work_ = {};
    idle_drained_through_ = {};
}

void CacheManager::ResetIdleInstanceProbe() {
    if (idle_probe_ && idle_probe_->started) {
        if (auto indexer = idle_probe_->indexer.lock()) {
            indexer->InvalidateIdleReclaimProbe();
        }
    }
    idle_probe_.reset();
}

std::optional<CacheManager::IdleInstanceProbe>
CacheManager::StartIdleInstanceProbe(RequestContext *request_context,
                                     const InstanceInfoConstPtr &instance,
                                     const std::shared_ptr<const InstanceGroup> &group) {
    const auto &id = instance->instance_id();
    uint64_t activity_revision = 0;
    if (group) {
        std::shared_ptr<IdleInstanceActivity> activity;
        if (!idle_activities_.Get(id, activity) || activity->instance != instance) {
            // A recovered instance becomes eligible when its searcher is registered.
            return std::nullopt;
        }
        std::lock_guard lock(activity->mutex);
        const auto now = std::chrono::steady_clock::now();
        if (activity->group.lock() != group) {
            activity->group = group;
            activity->last_access = now;
            activity->next_probe_after = {};
            activity->observing.store(true);
            return std::nullopt;
        }
        const auto idle_seconds = std::chrono::duration_cast<std::chrono::seconds>(now - activity->last_access);
        // The table and this check account for two references. Admitted requests retain
        // the activity until completion or discard. Keep it out of candidates and probes
        // so their lifetime does not delay removal.
        if (activity->closing || activity.use_count() != 2 || now < activity->next_probe_after ||
            idle_seconds.count() < group->empty_instance_idle_timeout_seconds()) {
            return std::nullopt;
        }
        activity_revision = activity->revision;
    } else if (registry_manager_->IsInstanceRemovalRetired(id)) {
        CommitIdleInstanceRemoval(request_context, IdleInstanceProbe{instance, {}, {}}, {});
        return std::nullopt;
    }

    auto indexer = meta_indexer_manager_->GetMetaIndexer(id);
    if (!indexer && !group) {
        // A persisted auto-removal may be recovered before an indexer was opened.
        InstanceRemovalGuard removal_guard(*metrics_lifecycle_, id);
        if (!removal_guard.acquired() || registry_manager_->GetRemovingInstanceInfo(id) != instance) {
            return std::nullopt;
        }
        // The pending entry fences same-ID registration and the guard excludes same-ID
        // metric cleanup. MetricsRegistry protects concurrent access while the indexer
        // opens its storage backend outside the metrics lifecycle lock.
        const auto config = registry_manager_->GetInstanceGroupConfig(instance->instance_group_name());
        if (config && config->cache_config()) {
            const auto ec = meta_indexer_manager_->CreateMetaIndexer(
                id, config->cache_config()->meta_indexer_config(), config->revisit_interval_buckets(), instance);
            if (ec != EC_OK && ec != EC_EXIST) {
                RecordIdleReclaimResult(metrics_registry_.get(), "open_indexer_failed");
            }
        }
        return std::nullopt;
    }
    if (!indexer || indexer->IsRecovering()) {
        return std::nullopt;
    }
    return IdleInstanceProbe{instance, group, indexer, activity_revision};
}

bool CacheManager::AdvanceIdleInstanceProbe(RequestContext *request_context) {
    auto &probe = *idle_probe_;
    const auto &id = probe.instance->instance_id();
    auto indexer = probe.indexer.lock();
    if (!indexer || indexer->IsRecovering()) {
        return false;
    }
    std::shared_ptr<IdleInstanceActivity> activity;
    if (probe.group) {
        if (registry_manager_->GetInstanceGroupConfig(probe.instance->instance_group_name()) != probe.group) {
            return false;
        }
        if (!idle_activities_.Get(id, activity) || activity->instance != probe.instance) {
            return false;
        }
        std::lock_guard lock(activity->mutex);
        if (activity->revision != probe.activity_revision || activity.use_count() != 2) {
            return false;
        }
    }
    const auto defer = [&] {
        if (activity) {
            const auto seconds = std::min<int64_t>(probe.group->empty_instance_idle_timeout_seconds(), 300);
            std::lock_guard lock(activity->mutex);
            activity->next_probe_after = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
        } else {
            idle_pending_retry_after_[probe.instance->idle_removal_id()] =
                std::chrono::steady_clock::now() + kPendingProbeBackoff;
        }
    };
    if (!probe.started) {
        indexer->BeginIdleReclaimProbe();
        probe.started = true;
        if (!indexer->SyncAll()) {
            defer();
            RecordIdleReclaimResult(metrics_registry_.get(), "sync_failed");
            KVCM_PERIOD_LOG_WARN(kIdleReclaimLogPeriodSeconds,
                                 "idle instance reclaim failed, instance[%s] stage[sync] ec[%d]",
                                 id.c_str(),
                                 EC_ERROR);
            return false;
        }
    }

    constexpr int kPagesPerTick = 8;
    for (int i = 0; i < kPagesPerTick && idle_reclaim_running_.load(); ++i) {
        if (!indexer->IsIdleReclaimProbeValid()) {
            return false;
        }
        bool has_keys = false;
        std::string next_cursor;
        const auto ec = indexer->ProbeIdleReclaimKeys(request_context, probe.cursor, next_cursor, has_keys);
        if (ec != EC_OK || has_keys || next_cursor.empty()) {
            defer();
        }
        if (ec == EC_UNIMPLEMENTED && probe.group) {
            // An unsupported backend is a skip. Pending removals still need a visible failure.
            return false;
        }
        if (ec != EC_OK || (!has_keys && next_cursor.empty())) {
            RecordIdleReclaimResult(metrics_registry_.get(), "scan_failed");
            KVCM_PERIOD_LOG_WARN(kIdleReclaimLogPeriodSeconds,
                                 "idle instance reclaim failed, instance[%s] stage[scan] ec[%d]",
                                 id.c_str(),
                                 ec == EC_OK ? EC_ERROR : ec);
            return false;
        }
        if (has_keys) {
            RecordIdleReclaimResult(metrics_registry_.get(), probe.group ? "not_empty" : "pending_has_keys");
            if (!probe.group) {
                KVCM_PERIOD_LOG_WARN(kIdleReclaimLogPeriodSeconds,
                                     "idle instance removal pending with remaining keys, instance[%s] stage[scan]",
                                     id.c_str());
            }
            return false;
        }
        if (next_cursor == SCAN_BASE_CURSOR) {
            activity.reset();
            CommitIdleInstanceRemoval(request_context, probe, std::move(indexer));
            return false;
        }
        probe.cursor = std::move(next_cursor);
    }
    return true;
}

void CacheManager::RunIdleInstanceReclaim() {
    if (!idle_reclaim_running_.load() || !registry_manager_->IsRecoverComplete()) {
        return;
    }
    RequestContext request_context("idle_instance_gc");
    if (!idle_probe_) {
        std::chrono::steady_clock::time_point enabled_at;
        auto candidates = registry_manager_->ListIdleReclaimCandidates(enabled_at);
        // Requests queued while all groups were off have no activity lease. Only
        // wait for that backlog, never for later traffic or pending removals.
        if (!candidates.empty() && idle_drained_through_ < enabled_at) {
            if (idle_has_older_work_ && idle_has_older_work_(enabled_at)) {
                candidates.clear();
            } else {
                idle_drained_through_ = enabled_at;
            }
        }
        // A manual removal can finish during backoff. Expire its entry even if it is no longer listed.
        const auto now = std::chrono::steady_clock::now();
        for (auto it = idle_pending_retry_after_.begin(); it != idle_pending_retry_after_.end();) {
            if (it->second <= now) {
                it = idle_pending_retry_after_.erase(it);
            } else {
                ++it;
            }
        }
        for (const auto &pending : registry_manager_->ListRemovingInstanceInfos()) {
            const auto &removal_id = pending->idle_removal_id();
            if (removal_id.empty()) {
                continue;
            }
            // Retired instances only need registry cleanup, which does not probe metadata.
            if (idle_pending_retry_after_.count(removal_id) &&
                !registry_manager_->IsInstanceRemovalRetired(pending->instance_id())) {
                continue;
            }
            candidates.emplace_back(pending, nullptr);
        }
        const auto id = [](const auto &candidate) -> const std::string & { return candidate.first->instance_id(); };
        std::sort(
            candidates.begin(), candidates.end(), [&](const auto &lhs, const auto &rhs) { return id(lhs) < id(rhs); });
        auto after = std::upper_bound(candidates.begin(),
                                      candidates.end(),
                                      idle_scan_after_,
                                      [&](const auto &key, const auto &candidate) { return key < id(candidate); });
        std::rotate(candidates.begin(), after, candidates.end());
        for (const auto &[instance, group] : candidates) {
            if (!idle_reclaim_running_.load()) {
                return;
            }
            idle_scan_after_ = instance->instance_id();
            idle_probe_ = StartIdleInstanceProbe(&request_context, instance, group);
            if (idle_probe_ || !group) {
                break;
            }
        }
    }
    if (idle_probe_ && !AdvanceIdleInstanceProbe(&request_context)) {
        ResetIdleInstanceProbe();
    }
}

void CacheManager::CommitIdleInstanceRemoval(RequestContext *request_context,
                                             const IdleInstanceProbe &probe,
                                             std::shared_ptr<MetaIndexer> expected_indexer) {
    // Recheck local leadership between stages, including retries. This cannot
    // cancel a Redis write already in flight when the lease expires.
    const auto can_continue = [this] {
        return idle_reclaim_running_.load() && (!idle_leader_ready_ || idle_leader_ready_());
    };
    const auto &id = probe.instance->instance_id();
    InstanceRemovalGuard removal_guard(*metrics_lifecycle_, id);
    if (!removal_guard.acquired() || !can_continue()) {
        return;
    }
    const auto complete = [&] {
        if (!can_continue()) {
            return;
        }
        // Registration stays fenced by the closed activity or the pending
        // registry entry. The registry I/O needs no metrics lifecycle lock.
        std::shared_ptr<IdleInstanceActivity> closing_activity;
        idle_activities_.Get(id, closing_activity);
        const auto ec = registry_manager_->CompleteRemoveInstance(id);
        if (ec != EC_OK) {
            RecordIdleReclaimResult(metrics_registry_.get(), "complete_failed");
            KVCM_PERIOD_LOG_WARN(kIdleReclaimLogPeriodSeconds,
                                 "idle instance reclaim failed, instance[%s] stage[complete] ec[%d]",
                                 id.c_str(),
                                 ec);
            return;
        }
        if (closing_activity) {
            idle_activities_.Erase(id);
        }
        RecordIdleReclaimResult(metrics_registry_.get(), "removed");
        KVCM_LOG_INFO("removed idle empty instance[%s]", id.c_str());
    };
    if (!probe.group) {
        if (registry_manager_->GetRemovingInstanceInfo(id) != probe.instance) {
            return;
        }
        if (registry_manager_->IsInstanceRemovalRetired(id)) {
            complete();
            return;
        }
    }

    struct ReopenOnExit {
        std::shared_ptr<IdleInstanceActivity> activity;
        bool reopen = false;
        ~ReopenOnExit() {
            if (reopen) {
                std::lock_guard lock(activity->mutex);
                activity->closing = false;
            }
        }
    } gate;

    const auto end_drain = [&id](MigrationManager *manager) { manager->EndDrainingInstance(id); };
    std::unique_ptr<MigrationManager, decltype(end_drain)> drain(migration_manager_.get(), end_drain);
    if (drain) {
        drain->BeginDrainingInstance(id);
        if (!drain->GetActiveBlockKeysForInstance(id).empty()) {
            return;
        }
    }

    std::shared_ptr<MetaSearcher> searcher;
    std::shared_ptr<MetaIndexer> indexer;
    const auto restore = [&](bool active) {
        if (indexer && !meta_indexer_manager_->RestoreMetaIndexer(id, indexer)) {
            KVCM_PERIOD_LOG_WARN(kIdleReclaimLogPeriodSeconds,
                                 "idle instance reclaim could not restore indexer, instance[%s]",
                                 id.c_str());
        }
        if (searcher && active) {
            meta_searcher_manager_->RestoreMetaSearcher(id, searcher);
        } else if (searcher) {
            meta_searcher_manager_->RestoreRetiringMetaSearcher(id, searcher);
        }
    };
    {
        std::unique_lock lock(metrics_lifecycle_->mut_, std::try_to_lock);
        if (!lock.owns_lock()) {
            return;
        }
        if (probe.group) {
            if (!idle_activities_.Get(id, gate.activity) || gate.activity->instance != probe.instance) {
                return;
            }
            std::lock_guard activity_lock(gate.activity->mutex);
            if (gate.activity->closing || gate.activity.use_count() != 2 ||
                gate.activity->revision != probe.activity_revision) {
                return;
            }
            gate.activity->closing = true;
            gate.reopen = true;
        }
        searcher = meta_searcher_manager_->ExtractMetaSearcher(id);
        indexer = meta_indexer_manager_->ExtractMetaIndexer(id);
        const bool matches = indexer && indexer == expected_indexer;
        expected_indexer.reset();
        // The detached searcher holds the only other legitimate indexer reference.
        if (!matches || (probe.group && !searcher) || (searcher && searcher.use_count() != 1) ||
            indexer.use_count() != (searcher ? 2 : 1) || !indexer->IsIdleReclaimProbeValid() || !can_continue()) {
            restore(static_cast<bool>(probe.group));
            return;
        }
    }

    // The first probe still holds the serving record, which has no removal ID.
    const auto removal_id = probe.group ? StringUtil::GenerateRandomString(24) : probe.instance->idle_removal_id();
    const auto defer_rescan = [&] {
        idle_pending_retry_after_[removal_id] = std::chrono::steady_clock::now() + kPendingCommitBackoff;
    };
    const auto ec = probe.group ? registry_manager_->BeginIdleInstanceRemoval(probe.instance, probe.group, removal_id)
                                : registry_manager_->BeginRemoveInstance(request_context, id);
    const bool pending = ec == EC_OK || registry_manager_->GetRemovingInstanceInfo(id);
    gate.reopen = probe.group && !pending;
    if (ec != EC_OK) {
        if (pending) {
            defer_rescan();
            RecordIdleReclaimResult(metrics_registry_.get(), "mark_failed");
            KVCM_PERIOD_LOG_WARN(kIdleReclaimLogPeriodSeconds,
                                 "idle instance reclaim failed, instance[%s] stage[mark] ec[%d]",
                                 id.c_str(),
                                 ec);
        }
        std::unique_lock lock(metrics_lifecycle_->mut_);
        restore(!pending);
        return;
    }
    searcher.reset();
    // Pending blocks registration and the removal guard excludes another delete.
    // Only the indexer can be restored here, under MetaIndexerManager's own locks.
    if (!can_continue()) {
        restore(false);
        return;
    }
    const auto retire_ec = indexer->Retire();
    if (retire_ec != EC_OK) {
        defer_rescan();
        const bool restored = meta_indexer_manager_->RestoreMetaIndexer(id, indexer);
        RecordIdleReclaimResult(metrics_registry_.get(), "retire_failed");
        KVCM_PERIOD_LOG_WARN(kIdleReclaimLogPeriodSeconds,
                             "idle instance reclaim failed, instance[%s] stage[retire] ec[%d] indexer_restored[%d]",
                             id.c_str(),
                             retire_ec,
                             restored);
        return;
    }
    indexer.reset();
    {
        std::unique_lock lock(metrics_lifecycle_->mut_);
        InvalidateInstanceMetrics(id);
    }
    complete();
}

} // namespace kv_cache_manager
