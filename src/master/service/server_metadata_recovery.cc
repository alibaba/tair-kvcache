#include <algorithm>
#include <filesystem>
#include <stdexcept>
#include <utility>

#include "src/master/common/loop_thread.h"
#include "src/master/common/net_util.h"
#include "src/master/common/request_context.h"
#include "src/master/common/string_util.h"
#include "src/master/config/coordination_backend.h"
#include "src/master/config/instance_group.h"
#include "src/master/config/instance_info.h"
#include "src/master/config/leader_elector.h"
#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/config/node_endpoint_info.h"
#include "src/master/config/registry_manager.h"
#include "src/master/manager/cache_manager.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/meta_indexer_manager.h"
#include "src/master/meta/meta_rocks_backend.h"
#include "src/master/meta/metadata_replica_store.h"
#include "src/master/service/replication/metadata_replication.h"
#include "src/master/service/server.h"

namespace kv_cache_manager {
namespace {
using Failure = MetadataRecoveryFailure;

bool MatchesActivation(const MetadataReplicationOrigin &origin,
                       const std::string &owner,
                       uint64_t epoch,
                       const std::string &payload) {
    return origin.source_id == owner && origin.leader_epoch == epoch &&
           payload == origin.history_id + "\n" + origin.baseline_id;
}
} // namespace

bool Server::ValidateRecoverySource(const MetadataReplicationOrigin &origin) {
    if (stop_.load() || leader_elector_->IsLeader() || origin.group_id != config_.MetaReplicationGroupId() ||
        origin.baseline_id != config_.MetaReplicationBaselineId() ||
        origin.source_id == leader_elector_->GetSelfNodeID() || !registry_manager_->IsRecoverComplete()) {
        return false;
    }
    RequestContext context("metadata-recovery-source");
    const auto instance = registry_manager_->GetInstanceInfo(&context, origin.instance_id);
    const auto group = instance ? registry_manager_->GetInstanceGroupConfig(instance->instance_group_name()) : nullptr;
    const auto cache = group ? group->cache_config() : nullptr;
    const auto indexer_config = cache ? cache->meta_indexer_config() : nullptr;
    if (!instance || !indexer_config || origin.registration_fingerprint.empty() ||
        !MetaIndexerManager::MatchesRegistration(*instance, *indexer_config, origin.registration_fingerprint)) {
        return false;
    }
    if (ValidateReplicationStream(origin)) {
        return true;
    }
    const auto &key = replication_lock_key_;
    std::string owner, payload;
    uint64_t epoch = 0;
    int64_t ttl_ms = 0;
    const auto begin = leader_elector_->GetLeaseClockTimeUs();
    if (key.empty() || begin < 0 ||
        ReadMetadataReady(true, owner, epoch, payload, &ttl_ms) != EC_OK ||
        !MatchesActivation(origin, owner, epoch, payload)) {
        return false;
    }
    auto authority = std::make_shared<MetadataAuthority>();
    authority->source_id = owner;
    authority->history_id = origin.history_id;
    authority->epoch = epoch;
    authority->deadline_us = begin + ttl_ms * 1000 - config_.GetLeaderElectorLoopIntervalMs() * 1000;
    std::atomic_store(&metadata_authority_, std::shared_ptr<const MetadataAuthority>(std::move(authority)));
    return ValidateReplicationStream(origin);
}

void Server::ConfigureMetadataRecovery() {
    if (!config_.MetaRecoveryEnabled()) {
        return;
    }
    MetadataReplicationController::RecoveryCallbacks callbacks;
    callbacks.validate_primary = [this](const auto &origin) {
        return !stop_.load() && metadata_role_.load() == MetadataRole::kServing &&
               leader_elector_->IsServingEpoch(origin.leader_epoch) &&
               origin.source_id == leader_elector_->GetSelfNodeID() &&
               origin.group_id == config_.MetaReplicationGroupId() &&
               origin.baseline_id == config_.MetaReplicationBaselineId();
    };
    callbacks.validate_recovery_source = [this](const auto &origin) { return ValidateRecoverySource(origin); };
    if (config_.MetaReplicationMulti() || config_.NacosSingleStandby()) {
        callbacks.retired_instances = [this] { return registry_manager_->ReplicaRetirements(); };
    }
    if (config_.MetaReplicationMulti()) {
        callbacks.can_retry_prepare = [this] {
            // Prepare has no origin to validate yet. Reuse the role monitor's lease observation.
            const auto authority = std::atomic_load(&metadata_authority_);
            const auto now = leader_elector_->GetLeaseClockTimeUs();
            return !stop_.load() && authority && !authority->stream_only &&
                   authority->epoch == metadata_recovery_source_epoch_.load() && now >= 0 &&
                   now < authority->deadline_us;
        };
    }
    callbacks.validate_target = [this](const std::string &endpoint, const std::string &process_id) {
        const auto host = config_.GetAdvertisedHost().empty() ? NetUtil::GetLocalIp() : config_.GetAdvertisedHost();
        return !process_id.empty() && endpoint != host + ":" + std::to_string(config_.GetServiceRpcPort()) &&
               leader_elector_->ServingEpoch() != 0;
    };
    callbacks.select_standby = [this](const auto &origin, const auto &generation) {
        const auto &key = replication_lock_key_;
        return !stop_.load() && leader_elector_->IsServingEpoch(origin.leader_epoch) &&
               coordination_backend_->SelectEpochStandby(key, origin.source_id, origin.leader_epoch, generation) ==
                   EC_OK;
    };
    callbacks.create_checkpoint = [this](const auto &origin, const auto &directory, auto &out) {
        const auto indexer = cache_manager_->meta_indexer_manager()->GetMetaIndexer(origin.instance_id);
        return indexer ? indexer->CreateCheckpoint(directory, out) : EC_NOENT;
    };
    const auto store = metadata_replica_store_;
    callbacks.begin = [store](const auto &origin, const auto &start, const auto &token) {
        return store->BeginRecovery(origin, start, token);
    };
    callbacks.receive = [store](const auto &id, const auto &token, uint32_t lane, uint64_t first, auto changes) {
        return store->ReceiveRecoveryBatch(id, token, lane, first, std::move(changes));
    };
    callbacks.progress = [store](const auto &id, const auto &token) { return store->GetRecoveryProgress(id, token); };
    callbacks.load_baseline = [store](const auto &id, const auto &token, const auto *checkpoint, const auto *copy_id) {
        return store->LoadRecoveryBaseline(id, token, checkpoint, copy_id);
    };
    callbacks.complete = [store](const auto &id, const auto &token, const auto &target) {
        return store->CompleteRecovery(id, token, target);
    };
    callbacks.cancel = [store](const auto &id, const auto &token) { store->CancelRecovery(id, token); };
    callbacks.finished = [this](bool success, const std::string &error) {
        if (!success && !stop_.load()) {
            KVCM_LOG_WARN("metadata recovery attempt failed: %s", error.c_str());
        }
    };
    metadata_replication_->SetRecoveryCallbacks(std::move(callbacks));
}

bool Server::PauseMetadataCampaignForRecovery() {
    // SetCampaignEnabled serializes with accepting a lease. A promotion may have
    // started while we were reading the registry or the current Ready record.
    metadata_campaign_eligible_.store(false);
    leader_elector_->SetCampaignEnabled(false);
    return !stop_.load() && !leader_elector_->IsLeader() && leader_elector_->GetRoleState() == RoleState::FOLLOWER;
}

bool Server::RefreshRecoveryRegistry() {
    RegistryManager::InstanceCatalog persisted, deleting;
    RegistryManager::GroupCatalog groups;
    std::map<std::string, StorageConfig> storages;
    std::vector<std::string> retired;
    if (registry_manager_->ReadPersistentInstanceCatalog(persisted, groups, &storages, &retired, &deleting) != EC_OK) {
        return false;
    }
    auto excluded = retired;
    for (const auto &[id, intent] : deleting) {
        excluded.push_back(id);
    }
    if (!excluded.empty()) {
        metadata_replica_store_->DisableRetiredReads(excluded);
    }
    RequestContext context("metadata-recovery-catalog");
    const auto [group_ec, local_groups] = registry_manager_->ListInstanceGroup(&context);
    const auto [storage_ec, local_storages] = registry_manager_->ListStorage(&context);
    if (group_ec != EC_OK || storage_ec != EC_OK) {
        return false;
    }
    const bool group_changed = local_groups.size() != groups.size() ||
                               std::any_of(local_groups.begin(), local_groups.end(), [&](const auto &group) {
                                   const auto found = groups.find(group->name());
                                   return found == groups.end() || found->second->ToJsonString() != group->ToJsonString();
                               });
    const auto capacity = group_changed ? registry_manager_->RefreshReplicaGroupCapacities(groups) : EC_OK;
    metadata_capacity_blocked_ = capacity == EC_BADARGS;
    if (metadata_capacity_blocked_) {
        // Retain the current indexes, but never volunteer for a handoff we cannot accept.
        PauseMetadataCampaignForRecovery();
        return false;
    }
    bool changed = capacity != EC_OK || local_storages.size() != storages.size();
    std::vector<std::string> completed, missing;
    for (const auto &info : registry_manager_->ListRemovingInstanceInfos()) {
        const auto &id = info->instance_id();
        if (std::find(retired.begin(), retired.end(), id) != retired.end()) {
            completed.push_back(id);
        } else if (!deleting.count(id) && !persisted.count(id)) {
            missing.push_back(id);
        }
    }
    if (!completed.empty()) {
        metadata_replica_store_->DiscardRetired(completed);
        registry_manager_->DiscardRetired(completed);
    }
    if (!missing.empty()) {
        metadata_replica_store_->ReleaseMissingDeletes(missing);
        registry_manager_->DiscardRetired(missing);
    }
    bool has_removed_copy = false;
    size_t instance_count = 0;
    for (const auto &group : local_groups) {
        const auto [ec, instances] = registry_manager_->ListInstanceInfo(&context, group->name());
        if (ec != EC_OK) {
            return false;
        }
        for (const auto &instance : instances) {
            if (std::find(excluded.begin(), excluded.end(), instance->instance_id()) != excluded.end()) {
                has_removed_copy = true;
                continue;
            }
            ++instance_count;
            const auto entry = persisted.find(instance->instance_id());
            changed = changed || entry == persisted.end() || entry->second->ToJsonString() != instance->ToJsonString();
        }
    }
    for (const auto &storage : local_storages) {
        const auto found = storages.find(storage.global_unique_name());
        changed = changed || found == storages.end() || found->second.ToJsonString() != storage.ToJsonString();
    }
    if (!changed && instance_count && instance_count < persisted.size() && config_.NacosSingleStandby() &&
        !metadata_local_recovered_.load() && metadata_replication_->HasRecentReceiverContact()) {
        // Let the sender attach new streams before considering a full recovery.
        // The next pass still requires the complete catalog and confirmed sessions.
        if (registry_manager_->AppendStandbyInstances(persisted) == EC_OK) {
            return false;
        }
    }
    changed = changed || instance_count != persisted.size();
    if (!changed && has_removed_copy) {
        // Keep the current source's streams intact until the next source drops the removed instances.
        std::vector<MetadataReplicationOrigin> hot;
        if (metadata_replica_store_->GetHotOrigins(hot) == EC_OK) {
            if (std::none_of(hot.begin(), hot.end(), [&](const auto &copy) {
                    return std::find(excluded.begin(), excluded.end(), copy.instance_id) != excluded.end();
                })) {
                registry_manager_->TrackReplicaDeletes(deleting);
                registry_manager_->DiscardRetired(retired);
                return true;
            }
            CoordinationBackend::ReplicaReady ready;
            std::string owner, payload;
            uint64_t epoch = 0;
            const bool healthy = !metadata_local_recovered_.load() && !metadata_frozen_fallback_.load() &&
                                 metadata_replication_->HasHealthyReceiverStreams(hot);
            if (healthy || metadata_local_recovered_.load() || CanRetainMetadataReplica(hot)) {
                if (ReadMetadataReady(true, owner, epoch, payload, nullptr, nullptr, &ready) != EC_OK ||
                    ready.handoff || owner == leader_elector_->GetSelfNodeID()) {
                    return false;
                }
                if (healthy && MatchesActivation(hot.front(), owner, epoch, payload)) {
                    // Apply the normal membership and recent-contact checks below.
                    return true;
                }
                if (coordination_backend_->SupportsDegradedTakeover() && MatchesReplicaFallback(hot, ready)) {
                    if (!healthy) {
                        // Let TryRecoverMetadata park this copy until its replacement is registered.
                        return true;
                    }
                    RebindMetadataReplica(hot, ready, retired, deleting);
                    return false;
                }
                // A gap may still allow a takeover without a primary. With a live source,
                // rebuild the surviving instances instead of waiting for a retired stream.
            }
        }
    }
    if (changed || has_removed_copy) {
        if (!PauseMetadataCampaignForRecovery()) {
            return false;
        }
        metadata_replication_->FreezeReceiver();
        metadata_frozen_fallback_.store(false);
        metadata_replica_store_->ResetForRecovery();
        metadata_local_recovered_.store(false);
        registry_manager_->DoCleanup();
        return registry_manager_->LoadStandbyRegistry() == EC_OK && registry_manager_->IsRecoverComplete();
    }
    return true;
}

void Server::RefreshMetadataRecovery() {
    TryRecoverMetadata();
    if (metadata_role_refresh_pending_.exchange(false) && !stop_.load() && metadata_role_thread_) {
        metadata_role_thread_->RunOnce();
    }
}

bool Server::RebindMetadataReplica(const std::vector<MetadataReplicationOrigin> &copies,
                                   const CoordinationBackend::ReplicaReady &ready,
                                   const std::vector<std::string> &retired,
                                   const RegistryManager::InstanceCatalog &deleting) {
    const auto separator = ready.payload.find('\n');
    if (separator == std::string::npos || separator == 0 ||
        ready.payload.substr(separator + 1) != config_.MetaReplicationBaselineId() ||
        ready.epoch <= copies.front().leader_epoch || ready.owner == leader_elector_->GetSelfNodeID() ||
        !PauseMetadataCampaignForRecovery()) {
        return false;
    }
    auto replacement = copies;
    std::vector<std::string> pending;
    const auto removed = [&](const auto &origin) {
        if (deleting.count(origin.instance_id)) {
            pending.push_back(origin.instance_id);
            return true;
        }
        return std::find(retired.begin(), retired.end(), origin.instance_id) != retired.end();
    };
    replacement.erase(std::remove_if(replacement.begin(), replacement.end(), removed), replacement.end());
    if (replacement.empty()) {
        return false;
    }
    const auto history = ready.payload.substr(0, separator);
    for (auto &origin : replacement) {
        origin.source_id = ready.owner;
        origin.leader_epoch = ready.epoch;
        origin.history_id = history;
        origin.instance_generation = history + ":" + origin.instance_id;
        if (!ValidateRecoverySource(origin)) {
            return false;
        }
    }
    const auto slot = *config_.MetaReplicationLocalSlot();
    const auto &source = ready.fallback->origins[slot];
    const auto &member = ready.fallback->members[slot];
    metadata_read_generation_.store(0);
    return metadata_replication_->RebindReceiver(replacement, [&] {
        if (!metadata_replication_->HasHealthyReceiverStreams(copies) ||
            !ValidateReplicationStream(replacement.front())) {
            return false;
        }
        if (copies.front().leader_epoch == source.epoch) {
            uint64_t applied = 0;
            if (!GetAppliedCount(copies, applied)) {
                return false;
            }
            // The new primary can fail before admitting this slot into its own roster.
            // Preserve the frozen source position and revision for that election.
            std::atomic_store(&inherited_replica_,
                              std::make_shared<const InheritedReplica>(InheritedReplica{source, member, applied}));
        }
        if (metadata_replica_store_->RebindHotReplica(replacement, retired, pending) != EC_OK) {
            return false;
        }
        registry_manager_->TrackReplicaDeletes(deleting);
        registry_manager_->DiscardRetired(retired);
        return true;
    });
}

bool Server::CanRetainMetadataReplica(const std::vector<MetadataReplicationOrigin> &origins) const {
    return config_.MetaReplicationMulti() &&
           (metadata_frozen_fallback_.load() || metadata_replication_->CanRetainReceiver(origins));
}

// Finishing the download does not register the replacement. Keep the previous graph until
// the source has published this exact copy, or restore it if the source disappears first.
bool Server::ResolveParkedReplica(bool complete) {
    if (complete) {
        std::string owner, payload, standby;
        uint64_t epoch = 0;
        CoordinationBackend::ReplicaReady roster;
        if (ReadMetadataReady(false, owner, epoch, payload, nullptr, &standby, &roster) != EC_OK) {
            return false;
        }
        std::vector<MetadataReplicationOrigin> hot;
        if (metadata_replica_store_->GetHotOrigins(hot) == EC_OK && !hot.empty() &&
            metadata_replication_->HasHealthyReceiverStreams(hot) &&
            ((MatchesActivation(hot.front(), owner, epoch, payload) &&
              std::all_of(hot.begin(), hot.end(), [&](const auto &copy) { return IsSelectedCopy(copy, standby, false); })) ||
             MatchesReplicaFallback(hot, roster))) {
            metadata_replica_store_->DiscardParkedReplica();
            metadata_frozen_fallback_.store(false);
            return true;
        }
        // A live source can still register this copy after our roster read and clear the old fallback.
        if (epoch == metadata_recovery_source_epoch_.load() && roster.remaining_ttl_ms > 0) {
            return false;
        }
    }
    metadata_replication_->FreezeReceiver();
    if (!metadata_replica_store_->RestoreParkedReplica()) {
        return false;
    }
    metadata_frozen_fallback_.store(true);
    metadata_bound_source_.store(true);
    metadata_role_refresh_pending_.store(true);
    return true;
}

void Server::TryRecoverMetadata() {
    std::unique_lock recovery_lock(metadata_recovery_mutex_, std::try_to_lock);
    if (!recovery_lock.owns_lock() || stop_.load() || !config_.MetaRecoveryEnabled() || !metadata_replication_ ||
        metadata_role_.load() == MetadataRole::kServing || metadata_role_.load() == MetadataRole::kPromoting ||
        leader_elector_->IsLeader()) {
        return;
    }
    if (metadata_role_.load() == MetadataRole::kNeedsRecovery && !metadata_cleanup_required_.load()) {
        return;
    }
    try {
        const auto recovery = metadata_replication_->GetRecoverySnapshot();
        if (metadata_replica_store_->HasParkedReplica()) {
            if (recovery.state == MetadataReplicationController::RecoveryState::kRunning || recovery.finishing ||
                !ResolveParkedReplica(recovery.state == MetadataReplicationController::RecoveryState::kComplete)) {
                return;
            }
        }
        if (metadata_recovery_attempt_active_.load()) {
            if (recovery.state == MetadataReplicationController::RecoveryState::kComplete &&
                metadata_role_.load() == MetadataRole::kPreparing && !metadata_cleanup_required_.load()) {
                metadata_ever_served_.store(false);
                metadata_local_recovered_.store(false);
                metadata_bound_source_.store(true);
                metadata_recovery_attempt_active_.store(false);
            } else if (recovery.state == MetadataReplicationController::RecoveryState::kFailed) {
                metadata_recovery_attempt_active_.store(false);
            }
        }
        if (metadata_retry_adopted_.load()) {
            const auto adopted = std::atomic_load(&metadata_adopted_replica_);
            if (adopted && !adopted->origins.empty()) {
                std::string owner, payload, standby;
                uint64_t epoch = 0;
                CoordinationBackend::ReplicaReady roster;
                const auto ready = ReadMetadataReady(true, owner, epoch, payload, nullptr, &standby, &roster);
                if (ready == EC_NOENT) {
                    if (ReadMetadataReady(false, owner, epoch, payload, nullptr, &standby, &roster,
                                          metadata_local_recovered_.load()) != EC_OK) {
                        return;
                    }
                } else if (ready != EC_OK) {
                    return;
                }
                if (config_.MetaReplicationMulti() && roster.handoff &&
                    roster.handoff->slot != config_.MetaReplicationLocalSlot()) {
                    return;
                }
                const auto &origins = adopted->origins;
                const bool compatible =
                    (MatchesActivation(origins.front(), owner, epoch, payload) &&
                     std::all_of(origins.begin(), origins.end(), [&](const auto &copy) {
                         return IsSelectedCopy(copy, standby, metadata_local_recovered_.load());
                     })) ||
                    (ready == EC_NOENT && MatchesReplicaFallback(origins, roster, adopted.get())) ||
                    (owner == leader_elector_->GetSelfNodeID() && !metadata_ever_served_.load() &&
                     payload.find('\n') != std::string::npos &&
                     payload.substr(payload.find('\n') + 1) == config_.MetaReplicationBaselineId());
                if (compatible) {
                    return;
                }
                if (!PauseMetadataCampaignForRecovery()) {
                    return;
                }
                metadata_retry_adopted_.store(false);
                metadata_cleanup_required_.store(true);
                metadata_role_.store(MetadataRole::kNeedsRecovery);
            }
        }
        // Memory can be complete before the source finishes registering this copy.
        // Do not reset that memory or cancel the registration while it is in flight.
        if (recovery.state == MetadataReplicationController::RecoveryState::kRunning || recovery.finishing ||
            metadata_replication_->AwaitingSourceConfirmation() ||
            std::chrono::steady_clock::now() < metadata_next_recovery_) {
            return;
        }
        metadata_next_recovery_ =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(config_.MetaRecoveryRetryIntervalMs());
        if (metadata_cleanup_required_.load()) {
            if (!PauseMetadataCampaignForRecovery()) {
                return;
            }
            metadata_replication_->FreezeReceiver();
            std::lock_guard background_lock(metadata_background_mutex_);
            if (stop_.load() || leader_elector_->IsLeader()) {
                return;
            }
            cache_manager_->DoCleanup();
            registry_manager_->DoCleanup();
            metadata_frozen_fallback_.store(false);
            metadata_replica_store_->ResetForRecovery();
            std::atomic_store(&metadata_adopted_replica_, std::shared_ptr<const AdoptedReplica>{});
            metadata_retry_adopted_.store(false);
            metadata_local_recovered_.store(false);
            metadata_bound_source_.store(false);
            metadata_no_ready_since_ = {};
            metadata_cleanup_required_.store(false);
            metadata_role_.store(MetadataRole::kPreparing);
        }
        if (!registry_manager_->IsRecoverComplete() || !RefreshRecoveryRegistry()) {
            return;
        }
        const auto &key = replication_lock_key_;
        if (key.empty()) {
            return;
        }
        std::string owner, payload, standby;
        uint64_t epoch = 0;
        CoordinationBackend::ReplicaReady roster;
        const auto ready = ReadMetadataReady(true, owner, epoch, payload, nullptr, &standby, &roster);
        if (ready != EC_NOENT) {
            metadata_no_ready_since_ = {};
        }
        std::vector<MetadataReplicationOrigin> hot;
        // Redis may have selected this copy before the source resumed streaming.
        // If the source is gone, keep the completed copy available for takeover.
        const bool require_connection = ready == EC_OK && recovery.finish_unconfirmed;
        if (ready == EC_OK && config_.MetaReplicationMulti() && roster.handoff &&
            roster.handoff->slot != config_.MetaReplicationLocalSlot()) {
            return;
        }
        const bool compatible = metadata_replica_store_->GetHotOrigins(hot) == EC_OK && !hot.empty() &&
                                cache_manager_->ValidateHotReplica(hot) == EC_OK;
        const bool healthy = compatible && !metadata_frozen_fallback_.load() &&
                             metadata_replication_->HasHealthyReceiverStreams(hot, require_connection);
        if (ready == EC_NOENT && compatible && !healthy && CanRetainMetadataReplica(hot) &&
            ReadMetadataReady(false, owner, epoch, payload, nullptr, &standby, &roster) == EC_OK &&
            (roster.handoff || MatchesReplicaFallback(hot, roster))) {
            return;
        }
        if (healthy && (ready == EC_NOENT ||
                        (ready == EC_OK && MatchesActivation(hot.front(), owner, epoch, payload) &&
                         (std::all_of(hot.begin(), hot.end(), [&](const auto &copy) {
                              return IsSelectedCopy(copy, standby, false);
                          }) ||
                          (config_.MetaReplicationMulti() && standby.empty() &&
                           metadata_replication_->HasRecentReceiverContact()))))) {
            return;
        }
        if (ready == EC_OK) {
            if (healthy && coordination_backend_->SupportsDegradedTakeover() && MatchesReplicaFallback(hot, roster)) {
                // Never reset this copy just because the new primary is slow to open or register the stream.
                if (!MatchesActivation(hot.front(), owner, epoch, payload) && RebindMetadataReplica(hot, roster)) {
                    KVCM_LOG_INFO("rebound degraded metadata replica to epoch=%llu",
                                  static_cast<unsigned long long>(epoch));
                }
                return;
            }
            if (owner == leader_elector_->GetSelfNodeID() || !PauseMetadataCampaignForRecovery()) {
                return;
            }
            NodeEndpointInfo info;
            if (leader_elector_->GetNodeInfo(owner, info) != EC_OK || info.host().empty() ||
                info.meta_rpc_port() <= 0) {
                return;
            }
            const auto host = config_.GetAdvertisedHost().empty() ? NetUtil::GetLocalIp() : config_.GetAdvertisedHost();
            const auto source_endpoint = info.host() + ":" + std::to_string(info.meta_rpc_port());
            const auto receiver_endpoint = host + ":" + std::to_string(config_.GetServiceRpcPort());
            // A restarted process can inherit its predecessor's endpoint while the old Ready lease is still valid.
            if (source_endpoint == receiver_endpoint) {
                return;
            }
            std::function<void()> before_begin;
            metadata_replication_->FreezeReceiver();
            if (compatible && CanRetainMetadataReplica(hot) && MatchesReplicaFallback(hot, roster)) {
                before_begin = [store = metadata_replica_store_] {
                    if (!store->ParkForRecovery()) {
                        throw std::runtime_error("cannot retain the previous metadata replica");
                    }
                };
            } else {
                metadata_frozen_fallback_.store(false);
                metadata_replica_store_->ResetForRecovery();
            }
            metadata_local_recovered_.store(false);
            metadata_recovery_source_epoch_.store(epoch);
            if (metadata_replication_->StartRecovery(source_endpoint, receiver_endpoint, std::move(before_begin))) {
                metadata_recovery_attempt_active_.store(true);
                KVCM_LOG_INFO("metadata recovery started from %s", source_endpoint.c_str());
            }
        } else if (ready == EC_NOENT && !metadata_local_recovered_.load()) {
            if (config_.MetaReplicationMulti()) {
                // Give live hot copies a full lease to take over before considering older disk images.
                const auto now = std::chrono::steady_clock::now();
                if (metadata_no_ready_since_ == std::chrono::steady_clock::time_point{}) {
                    metadata_no_ready_since_ = now;
                }
                if (now - metadata_no_ready_since_ < std::chrono::milliseconds(config_.GetLeaderElectorLeaseMs())) {
                    return;
                }
            }
            if (ReadMetadataReady(false, owner, epoch, payload, nullptr, &standby, nullptr, true) != EC_OK ||
                (config_.MetaReplicationMulti() && standby.empty()) || !PauseMetadataCampaignForRecovery()) {
                return;
            }
            metadata_recovery_loading_.store(true);
            const auto recovered = metadata_replication_->RunLocalRecovery(
                [&] { return RecoverLocalMetadata(owner, epoch, payload, standby); });
            metadata_recovery_loading_.store(false);
            if (recovered) {
                metadata_no_ready_since_ = {};
                metadata_ever_served_.store(false);
                metadata_bound_source_.store(true);
                metadata_local_recovered_.store(true);
                metadata_role_.store(MetadataRole::kPreparing);
                KVCM_LOG_INFO("metadata local baseline recovered; awaiting a new lease");
            }
        }
    } catch (const std::exception &error) {
        metadata_recovery_loading_.store(false);
        KVCM_LOG_WARN("metadata recovery monitor failed: %s", error.what());
    }
}

MetadataRecoveryFailure Server::RecoverLocalMetadata(const std::string &owner,
                                                     uint64_t epoch,
                                                     const std::string &payload,
                                                     const std::string &standby) {
    const auto separator = payload.find('\n');
    if (separator == std::string::npos || separator == 0 ||
        payload.substr(separator + 1) != config_.MetaReplicationBaselineId()) {
        return Failure::kNoBaseline;
    }
    RegistryManager::InstanceCatalog instances;
    RegistryManager::GroupCatalog groups;
    if (registry_manager_->ReadPersistentInstanceCatalog(instances, groups) != EC_OK || instances.empty()) {
        return Failure::kNoBaseline;
    }
    std::vector<MetadataReplicationOrigin> origins;
    std::vector<std::string> uris;
    for (const auto &[id, instance] : instances) {
        const auto group = groups.find(instance->instance_group_name());
        const auto cache = group == groups.end() ? nullptr : group->second->cache_config();
        const auto config = cache ? cache->meta_indexer_config() : nullptr;
        const auto storage = config ? config->GetMetaStorageBackendConfig() : nullptr;
        if (!storage) {
            return Failure::kNoBaseline;
        }
        bool found = false;
        bool invalid_disk = false;
        for (const auto &uri : {config_.MetaReplicationStorageUri(), storage->GetStorageUri()}) {
            auto disk_config = std::make_shared<MetaStorageBackendConfig>("rocksdb");
            disk_config->SetStorageUri(uri);
            disk_config->SetMemoryPrimary(true);
            MetadataReplicationOrigin origin;
            const auto ec = MetaRocksBackend::ProbeRecoveryOrigin(id, disk_config, origin);
            invalid_disk = invalid_disk || ec == EC_IO_ERROR || ec == EC_CORRUPTION;
            if (ec == EC_OK && origin.group_id == config_.MetaReplicationGroupId() &&
                MatchesActivation(origin, owner, epoch, payload) && IsSelectedCopy(origin, standby, true)) {
                origins.push_back(std::move(origin));
                uris.push_back(uri);
                found = true;
                break;
            }
        }
        if (!found) {
            return invalid_disk ? Failure::kLoad : Failure::kNoBaseline;
        }
    }
    if (cache_manager_->ValidateHotReplica(origins, true) != EC_OK || stop_.load()) {
        return stop_.load() ? Failure::kCancelled : Failure::kNoBaseline;
    }
    metadata_replication_->FreezeReceiver();
    metadata_frozen_fallback_.store(false);
    metadata_replica_store_->ResetForRecovery();
    const auto token = StringUtil::GenerateRandomString(32);
    const auto &work = config_.MetaRecoveryWorkDirectory();
    const auto directory = (work.empty() ? std::filesystem::temp_directory_path() : std::filesystem::path(work)) /
                           ("kvcm-local-recovery-" + token);
    struct Cleanup {
        std::filesystem::path directory;
        ~Cleanup() {
            std::error_code error;
            std::filesystem::remove_all(directory, error);
        }
    } cleanup{directory};
    auto failed = [&](Failure reason) {
        for (const auto &origin : origins) {
            metadata_replica_store_->CancelRecovery(origin.instance_id, token);
        }
        return stop_.load() ? Failure::kCancelled : reason;
    };
    for (size_t i = 0; i < origins.size(); ++i) {
        const auto &origin = origins[i];
        const std::vector<uint64_t> start(origin.lane_count, 0);
        if (stop_.load() || metadata_replica_store_->BeginRecovery(origin, start, token) != EC_OK) {
            return failed(Failure::kInbox);
        }
        MetadataCheckpoint checkpoint;
        const MetadataCheckpoint *image = nullptr;
        if (uris[i] != config_.MetaReplicationStorageUri()) {
            auto disk_config = std::make_shared<MetaStorageBackendConfig>("rocksdb");
            disk_config->SetStorageUri(uris[i]);
            disk_config->SetMemoryPrimary(true);
            MetaRocksBackend source;
            if (source.Init(origin.instance_id, disk_config) != EC_OK || source.Open() != EC_OK ||
                source.CreateCheckpoint((directory / std::to_string(i)).string(), checkpoint) != EC_OK) {
                return failed(Failure::kCheckpoint);
            }
            if (!metadata_replication_->CanInstallCheckpoint(checkpoint)) {
                return failed(Failure::kDiskSpace);
            }
            image = &checkpoint;
        }
        if (metadata_replica_store_->LoadRecoveryBaseline(origin.instance_id, token, image, &origin.local_copy_id) != EC_OK) {
            return failed(Failure::kLoad);
        }
        if (stop_.load() || metadata_replica_store_->CompleteRecovery(origin.instance_id, token, start) != EC_OK) {
            return failed(Failure::kReplay);
        }
        if (image) {
            std::error_code ignored;
            std::filesystem::remove_all(checkpoint.directory, ignored);
        }
    }
    std::string last_owner, last_payload, last_standby, ready_owner, ready_payload;
    uint64_t last_epoch = 0, ready_epoch = 0;
    if (stop_.load() ||
        ReadMetadataReady(false, last_owner, last_epoch, last_payload, nullptr, &last_standby, nullptr, true) != EC_OK ||
        last_owner != owner || last_epoch != epoch || last_payload != payload || last_standby != standby ||
        ReadMetadataReady(true, ready_owner, ready_epoch, ready_payload) != EC_NOENT ||
        cache_manager_->ValidateHotReplica(origins, true) != EC_OK) {
        return failed(Failure::kSource);
    }
    return Failure::kNone;
}

} // namespace kv_cache_manager
