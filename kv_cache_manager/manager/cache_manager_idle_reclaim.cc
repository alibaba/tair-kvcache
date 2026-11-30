#include "kv_cache_manager/manager/cache_manager.h"

#include <algorithm>
#include <chrono>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "kv_cache_manager/common/logger.h"
#include "kv_cache_manager/common/loop_thread.h"
#include "kv_cache_manager/common/request_context.h"
#include "kv_cache_manager/common/scoped_io_deadline.h"
#include "kv_cache_manager/common/standard_uri.h"
#include "kv_cache_manager/common/string_util.h"
#include "kv_cache_manager/config/instance_group.h"
#include "kv_cache_manager/config/instance_info.h"
#include "kv_cache_manager/config/registry_manager.h"
#include "kv_cache_manager/manager/meta_searcher_manager.h"
#include "kv_cache_manager/manager/migration_manager.h"
#include "kv_cache_manager/meta/common.h"
#include "kv_cache_manager/meta/meta_indexer.h"
#include "kv_cache_manager/meta/meta_indexer_manager.h"
#include "kv_cache_manager/meta/meta_storage_backend.h"
#include "kv_cache_manager/meta/meta_storage_backend_factory.h"
#include "kv_cache_manager/metrics/metrics_lifecycle.h"

namespace kv_cache_manager {

namespace {
constexpr std::chrono::milliseconds kIdleReclaimIoBudget{500};

std::shared_ptr<MetaStorageBackend> OpenIdleRecoveryBackend(const std::string &id, const InstanceGroup &group) {
    const auto &cache = group.cache_config();
    const auto indexer = cache ? cache->meta_indexer_config() : nullptr;
    const auto storage = indexer ? indexer->GetMetaStorageBackendConfig() : nullptr;
    if (!storage) {
        return {};
    }
    auto type = storage->GetStorageType();
    if (type == META_CACHED_BACKEND_TYPE_STR) {
        type = StandardUri::FromUri(storage->GetStorageUri()).GetParam("persistent_type");
        if (type.empty()) {
            type = META_REDIS_BACKEND_TYPE_STR;
        }
    }
    // A recovered tombstone has no hot metadata or queued writes. Both Redis
    // backends use the same key space, so a synchronous backend can check it
    // without starting cache backfill or asynchronous writers.
    if (type == META_ASYNC_REDIS_BACKEND_TYPE_STR) {
        type = META_REDIS_BACKEND_TYPE_STR;
    }
    auto config = std::make_shared<MetaStorageBackendConfig>(type);
    config->SetStorageUri(storage->GetStorageUri());
    auto backend = MetaStorageBackendFactory::CreateAndInitStorageBackend(id, config);
    if (!backend || backend->Open() != EC_OK) {
        return {};
    }
    return backend;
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

std::shared_ptr<void> CacheManager::TrackIdleInstanceRequest(const std::string &instance_id,
                                                            bool *closing,
                                                            bool record_activity) {
    if (!idle_reclaim_supported_ || instance_id.empty()) {
        return {};
    }
    std::shared_ptr<IdleInstanceActivity> activity;
    if (!idle_activities_.Get(instance_id, activity)) {
        return {};
    }
    // Retain the admitted request even before the group is enabled. An older
    // queued request must still keep the instance alive once observation starts.
    if (!activity->observing.load()) {
        return activity;
    }
    std::lock_guard lock(activity->mutex);
    if (closing) {
        *closing = activity->closing;
        if (*closing) {
            return {};
        }
    }
    if (record_activity) {
        activity->last_access = std::chrono::steady_clock::now();
        ++activity->revision;
    }
    return activity;
}

void CacheManager::StartIdleInstanceReclaim() {
    if (idle_reclaim_supported_) {
        idle_reclaim_worker_ =
            LoopThread::CreateLoopThread([this] { RunIdleInstanceReclaim(); }, 1000000, "IdleInstanceGC", true);
    }
}

void CacheManager::JoinIdleInstanceReclaim() {
    RequestStopIdleInstanceReclaim();
    if (idle_reclaim_worker_) {
        idle_reclaim_worker_->Stop();
        idle_reclaim_worker_.reset();
    }
    idle_activities_.Clear();
    idle_probe_.reset();
    idle_scan_after_.clear();
}

std::optional<CacheManager::IdleInstanceProbe>
CacheManager::StartIdleInstanceProbe(const InstanceInfoConstPtr &instance,
                                     const std::shared_ptr<const InstanceGroup> &group,
                                     bool retired) {
    const auto &id = instance->instance_id();
    const bool pending = !instance->idle_removal_id().empty();
    if (retired) {
        InstanceRemovalGuard removal_guard(*metrics_lifecycle_, id);
        if (removal_guard.acquired()) {
            CompleteIdleInstanceRemoval(id, instance->idle_removal_id());
        }
        return std::nullopt;
    }
    uint64_t activity_revision = 0;
    if (!pending) {
        std::shared_ptr<IdleInstanceActivity> activity;
        if (!idle_activities_.Get(id, activity) || activity->instance != instance) {
            // A recovered instance becomes eligible when its searcher is registered.
            return std::nullopt;
        }
        std::lock_guard lock(activity->mutex);
        const auto now = std::chrono::steady_clock::now();
        if (activity->group != group) {
            activity->group = group;
            activity->last_access = now;
            activity->observing.store(true);
            return std::nullopt;
        }
        const auto idle_seconds = std::chrono::duration_cast<std::chrono::seconds>(now - activity->last_access);
        if (activity->closing || activity.use_count() != 2 ||
            idle_seconds.count() < group->empty_instance_idle_timeout_seconds()) {
            return std::nullopt;
        }
        activity_revision = activity->revision;
    }

    auto indexer = meta_indexer_manager_->GetMetaIndexer(id);
    if (!indexer && pending && group && !ScopedIoDeadline::Expired()) {
        auto backend = OpenIdleRecoveryBackend(id, *group);
        if (backend) {
            IdleInstanceProbe probe{instance, group, {}};
            probe.recovery_backend = std::move(backend);
            return probe;
        }
        return std::nullopt;
    }
    if (!indexer || indexer->IsRecovering()) {
        return std::nullopt;
    }
    return IdleInstanceProbe{instance, pending ? nullptr : group, indexer, activity_revision};
}

bool CacheManager::AdvanceIdleInstanceProbe(RequestContext *request_context) {
    auto &probe = *idle_probe_;
    const auto &id = probe.instance->instance_id();
    const bool pending = !probe.instance->idle_removal_id().empty();
    auto indexer = probe.indexer.lock();
    if (ScopedIoDeadline::Expired() || (!probe.recovery_backend && (!indexer || indexer->IsRecovering()))) {
        return false;
    }
    if (!pending) {
        std::shared_ptr<IdleInstanceActivity> activity;
        if (!idle_activities_.Get(id, activity) || activity->instance != probe.instance) {
            return false;
        }
        std::lock_guard lock(activity->mutex);
        if (activity->revision != probe.activity_revision || activity.use_count() != 2) {
            return false;
        }
    }
    if (indexer && probe.metadata_revision == 0) {
        probe.metadata_revision = indexer->BeginIdleReclaimProbe();
        if (!indexer->SyncAll()) {
            return false;
        }
    }

    constexpr int kPagesPerTick = 8;
    for (int i = 0; i < kPagesPerTick && !ScopedIoDeadline::Expired(); ++i) {
        if (indexer && indexer->IdleReclaimRevision() != probe.metadata_revision) {
            return false;
        }
        bool has_keys = false;
        std::string next_cursor;
        const auto ec = probe.recovery_backend
                            ? probe.recovery_backend->ProbeIdleReclaimKeys(request_context, probe.cursor, next_cursor, has_keys)
                            : indexer->ProbeIdleReclaimKeys(request_context, probe.cursor, next_cursor, has_keys);
        if (ec != EC_OK || has_keys || next_cursor.empty()) {
            if (pending) {
                KVCM_INTERVAL_LOG_WARN(10, "idle instance removal pending, cannot prove empty, instance[%s] ec[%d]",
                                       id.c_str(), ec);
            }
            return false;
        }
        if (next_cursor == SCAN_BASE_CURSOR) {
            CommitIdleInstanceRemoval(probe, std::move(indexer));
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
    const ScopedIoDeadline deadline(kIdleReclaimIoBudget, idle_reclaim_running_);
    RequestContext request_context("idle_instance_gc");
    if (!idle_probe_) {
        auto candidates = registry_manager_->TryListIdleReclaimCandidates();
        const auto id = [](const auto &candidate) -> const std::string & { return candidate.instance->instance_id(); };
        std::sort(candidates.begin(), candidates.end(),
                  [&](const auto &lhs, const auto &rhs) { return id(lhs) < id(rhs); });
        auto after = std::upper_bound(candidates.begin(), candidates.end(), idle_scan_after_,
                                      [&](const auto &key, const auto &candidate) { return key < id(candidate); });
        std::rotate(candidates.begin(), after, candidates.end());
        for (const auto &[instance, group, retired] : candidates) {
            if (ScopedIoDeadline::Expired()) {
                return;
            }
            idle_scan_after_ = instance->instance_id();
            idle_probe_ = StartIdleInstanceProbe(instance, group, retired);
            if (idle_probe_ || !instance->idle_removal_id().empty()) {
                break;
            }
        }
    }
    if (idle_probe_ && !AdvanceIdleInstanceProbe(&request_context)) {
        idle_probe_.reset();
    }
}

void CacheManager::CommitIdleInstanceRemoval(const IdleInstanceProbe &probe,
                                             std::shared_ptr<MetaIndexer> expected_indexer) {
    const auto &id = probe.instance->instance_id();
    InstanceRemovalGuard removal_guard(*metrics_lifecycle_, id);
    if (!removal_guard.acquired() || ScopedIoDeadline::Expired()) {
        return;
    }
    bool pending = !probe.instance->idle_removal_id().empty();
    const auto removal_id = pending ? probe.instance->idle_removal_id() : StringUtil::GenerateRandomString(24);
    if (pending && !registry_manager_->TryMatchIdleInstanceRemoval(id, removal_id)) {
        return;
    }
    if (probe.recovery_backend) {
        // A manual retry may have opened an indexer while we were scanning.
        if (!meta_indexer_manager_->GetMetaIndexer(id) &&
            registry_manager_->BeginIdleInstanceRemoval(probe.instance, probe.group, removal_id, pending) == EC_OK &&
            !ScopedIoDeadline::Expired() && probe.recovery_backend->DeleteMetaData() == EC_OK) {
            CompleteIdleInstanceRemoval(id, removal_id);
        }
        return;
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
    if (!pending) {
        if (!idle_activities_.Get(id, gate.activity) || gate.activity->instance != probe.instance) {
            return;
        }
        std::lock_guard lock(gate.activity->mutex);
        if (gate.activity->closing || gate.activity.use_count() != 2 ||
            gate.activity->revision != probe.activity_revision) {
            return;
        }
        gate.activity->closing = true;
        gate.reopen = true;
    }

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
        if (indexer) {
            meta_indexer_manager_->RestoreMetaIndexer(id, indexer);
        }
        if (searcher && active) {
            meta_searcher_manager_->RestoreMetaSearcher(id, searcher);
        } else if (searcher) {
            meta_searcher_manager_->RestoreRetiringMetaSearcher(id, searcher);
        }
    };
    {
        std::unique_lock lock(metrics_lifecycle_->mut_, std::try_to_lock);
        if (!lock.owns_lock() || ScopedIoDeadline::Expired()) {
            return;
        }
        searcher = meta_searcher_manager_->ExtractMetaSearcher(id);
        indexer = meta_indexer_manager_->ExtractMetaIndexer(id);
        const bool matches = indexer && indexer == expected_indexer;
        expected_indexer.reset();
        // The detached searcher holds the only other legitimate indexer reference.
        if (!matches || (searcher && searcher.use_count() != 1) || indexer.use_count() != (searcher ? 2 : 1) ||
            indexer->IdleReclaimRevision() != probe.metadata_revision) {
            restore(!pending);
            return;
        }
    }

    const auto ec = registry_manager_->BeginIdleInstanceRemoval(probe.instance, probe.group, removal_id, pending);
    gate.reopen = gate.reopen && !pending;
    if (ec != EC_OK || ScopedIoDeadline::Expired()) {
        // The activity gate or pending registry entry still fences this ID.
        restore(!pending);
        return;
    }
    searcher.reset();
    if (indexer->Retire() != EC_OK) {
        meta_indexer_manager_->RestoreMetaIndexer(id, indexer);
        KVCM_LOG_WARN("idle instance retirement failed, instance[%s]", id.c_str());
        return;
    }
    indexer.reset();
    CompleteIdleInstanceRemoval(id, removal_id);
}

void CacheManager::CompleteIdleInstanceRemoval(const std::string &id, const std::string &removal_id) {
    if (ScopedIoDeadline::Expired() || !registry_manager_->TryMatchIdleInstanceRemoval(id, removal_id)) {
        return;
    }
    {
        std::unique_lock lock(metrics_lifecycle_->mut_, std::try_to_lock);
        if (!lock.owns_lock()) {
            return;
        }
        InvalidateInstanceMetrics(id);
    }
    // Keep registration fenced by the activity gate or registry entry while
    // completing the registry tail outside the metrics lifecycle lock.
    std::shared_ptr<IdleInstanceActivity> closing_activity;
    idle_activities_.Get(id, closing_activity);
    if (registry_manager_->CompleteRemoveInstance(id, removal_id) == EC_OK) {
        if (closing_activity) {
            idle_activities_.Erase(id);
        }
        KVCM_LOG_INFO("removed idle empty instance[%s]", id.c_str());
    }
}

} // namespace kv_cache_manager
