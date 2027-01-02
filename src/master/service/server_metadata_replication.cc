#include <algorithm>
#include <charconv>
#include <chrono>
#include <cinttypes>
#include <filesystem>
#include <limits>
#include <map>
#include <string_view>
#include <utility>
#include <vector>

#include "src/master/common/loop_thread.h"
#include "src/master/common/request_context.h"
#include "src/master/common/standard_uri.h"
#include "src/master/common/string_util.h"
#include "src/master/config/coordination_backend.h"
#include "src/master/config/kv_meta_instance.h"
#include "src/master/config/leader_elector.h"
#include "src/master/config/node_endpoint_info.h"
#include "src/master/config/registry_manager.h"
#include "src/master/config/startup_config.h"
#include "src/master/manager/cache_manager.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/meta_indexer_manager.h"
#include "src/master/meta/meta_rocks_backend.h"
#include "src/master/meta/metadata_replica_store.h"
#include "src/master/meta/metadata_replication.h"
#include "src/master/metrics/metrics_registry.h"
#include "src/master/service/admin_service_impl.h"
#include "src/master/service/debug_service_impl.h"
#include "src/master/service/grpc_service/optimizer_event_service_grpc.h"
#include "src/master/service/meta_service_impl.h"
#include "src/master/service/replication/metadata_replication.h"
#include "src/master/service/server.h"

namespace kv_cache_manager {
namespace {

// A rebound copy can miss older writes, but must prove the same current-epoch barrier as any other target.
std::vector<uint32_t> HandoffCandidates(const CoordinationBackend::ReplicaReady &roster, size_t count) {
    std::vector<uint32_t> slots;
    for (bool degraded : {false, true}) {
        for (uint32_t slot = 0; slot < count; ++slot) {
            const auto &member = roster.members[slot];
            if (!member.owner.empty() && member.degraded == degraded) {
                slots.push_back(slot);
            }
        }
    }
    return slots;
}

std::string EncodeHandoffPositions(std::vector<std::pair<std::string, std::vector<uint64_t>>> positions) {
    std::sort(positions.begin(), positions.end());
    std::string result;
    for (const auto &[instance, lanes] : positions) {
        for (unsigned char c : instance) {
            constexpr char hex[] = "0123456789abcdef";
            result += hex[c >> 4];
            result += hex[c & 15];
        }
        result += ':';
        for (const auto sequence : lanes) {
            result += std::to_string(sequence) + ',';
        }
        result += ';';
    }
    return result;
}

// A fallback may lose a suffix of each lane, but must not resurrect writes the failed primary never inherited.
bool IsReplicaPrefix(std::string_view applied, std::string_view inherited) {
    if (applied.empty()) {
        return false;
    }
    auto read_sequence = [](std::string_view &input, uint64_t &value) {
        const auto end = input.data() + input.size();
        const auto [ptr, ec] = std::from_chars(input.data(), end, value);
        if (ec != std::errc{} || ptr == end || *ptr != ',') {
            return false;
        }
        input.remove_prefix(ptr - input.data() + 1);
        return true;
    };
    while (!applied.empty()) {
        const auto colon = applied.find(':');
        if (colon == std::string_view::npos || applied.substr(0, colon + 1) != inherited.substr(0, colon + 1)) {
            return false;
        }
        applied.remove_prefix(colon + 1);
        inherited.remove_prefix(colon + 1);
        while (!applied.empty() && applied.front() != ';') {
            uint64_t local, limit;
            if (!read_sequence(applied, local) || !read_sequence(inherited, limit) || local > limit) {
                return false;
            }
        }
        if (applied.empty() || inherited.empty() || inherited.front() != ';') {
            return false;
        }
        applied.remove_prefix(1);
        inherited.remove_prefix(1);
    }
    return inherited.empty();
}

} // namespace

struct Server::LeadershipMetrics {
    using Clock = std::chrono::steady_clock;

    LeadershipMetrics(MetricsRegistry &registry, const std::string &group) {
        const MetricsTags tags{{"replication_group", group}};
        auto counter = [&](const char *name, const char *reason = nullptr) {
            auto labels = tags;
            if (reason) {
                labels.emplace("reason", reason);
            }
            auto value = registry.GetCounter(name, labels);
            value += 0;
            return value;
        };
        activations = counter("meta_replication.leader_activations_total");
        activation_failures = counter("meta_replication.leader_activation_failures_total");
        manual = counter("meta_replication.leader_demotions_total", "manual");
        stalled = counter("meta_replication.leader_demotions_total", "worker_stall");
        shutdown = counter("meta_replication.leader_demotions_total", "shutdown");
        lost = counter("meta_replication.leader_demotions_total", "lease_lost");
        attempts = counter("meta_replication.handoff_attempts_total");
        busy = counter("meta_replication.handoff_failures_total", "busy");
        not_leader = counter("meta_replication.handoff_failures_total", "not_leader");
        not_ready = counter("meta_replication.handoff_failures_total", "not_ready");
        unconfirmed = counter("meta_replication.handoff_failures_total", "release_unconfirmed");
        internal = counter("meta_replication.handoff_failures_total", "internal");
        promotion_ms = registry.GetGauge("meta_replication.last_promotion_duration_ms", tags);
        handoff_ms = registry.GetGauge("meta_replication.last_handoff_duration_ms", tags);
        promotion_ms = 0;
        handoff_ms = 0;
    }

    // HandoffRelease revokes authority synchronously on the calling thread. A lease
    // lost concurrently on the renewal thread must still be counted as unplanned.
    struct ReleaseScope {
        explicit ReleaseScope(Counter &reason) : previous(std::exchange(release_reason, &reason)) {}
        ~ReleaseScope() { release_reason = previous; }
        Counter *previous;
    };
    inline static thread_local Counter *release_reason = nullptr;

    struct Handoff {
        explicit Handoff(LeadershipMetrics &metrics) : metrics(metrics) { ++metrics.attempts; }
        ~Handoff() {
            metrics.handoff_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            switch (result) {
            case EC_OK:
                break;
            case EC_EXIST:
                ++metrics.busy;
                break;
            case EC_SERVICE_NOT_LEADER:
                ++metrics.not_leader;
                break;
            case EC_TIMEOUT:
            case EC_MISMATCH:
                ++metrics.not_ready;
                break;
            case EC_IO_ERROR:
                ++metrics.unconfirmed;
                break;
            default:
                ++metrics.internal;
            }
        }
        LeadershipMetrics &metrics;
        Clock::time_point start = Clock::now();
        ErrorCode result = EC_ERROR;
    };

    Counter activations, activation_failures;
    Counter manual, stalled, shutdown, lost;
    Counter attempts, busy, not_leader, not_ready, unconfirmed, internal;
    Gauge promotion_ms, handoff_ms;
    Clock::time_point acquired;
    bool serving = false;
};

void Server::ObserveMetadataEpoch(uint64_t epoch, bool ready) noexcept {
    // All three notifications run under the elector's transition lock. Use
    // pre-bound handles only, without taking the metrics registry lock here.
    auto &metrics = *leadership_metrics_;
    if (epoch && !ready) {
        metrics.acquired = LeadershipMetrics::Clock::now();
        return;
    }
    if (!metrics.serving) {
        metrics.promotion_ms =
            std::chrono::duration<double, std::milli>(LeadershipMetrics::Clock::now() - metrics.acquired).count();
        ++(ready ? metrics.activations : metrics.activation_failures);
    } else {
        auto *reason = LeadershipMetrics::release_reason;
        if (reason == &metrics.manual || reason == &metrics.stalled) {
            ++*reason;
        } else {
            ++(stop_.load() ? metrics.shutdown : metrics.lost);
        }
    }
    metrics.serving = ready;
}

bool Server::InitMetadataReplication() {
    leadership_metrics_ = std::make_shared<LeadershipMetrics>(*metrics_registry_, config_.MetaReplicationGroupId());
    MetadataReplicaStore::Options store_options;
    store_options.storage_uri = config_.MetaReplicationStorageUri();
    store_options.recovery_inbox =
        MetadataRecoveryInbox::Options::ForByteBudget(static_cast<size_t>(config_.MetaRecoveryInboxBytes()));
    if (config_.MetaRecoverySpillBytes()) {
        auto &inbox = store_options.recovery_inbox;
        inbox.spill_directory = config_.MetaRecoveryWorkDirectory();
        inbox.spill_bytes = config_.MetaRecoverySpillBytes();
        inbox.min_free_bytes = config_.MetaRecoveryMinFreeBytes();
        inbox.max_records += inbox.spill_bytes / 1024;
    }
    store_options.recovery_inbox.max_batch_records = config_.MetaReplicationMaxBatchRecords();
    store_options.recovery_inbox.max_batch_bytes = config_.MetaReplicationMaxBatchBytes();
    store_options.recovery_scan_batch_size = config_.MetaRecoveryScanBatchSize();
    store_options.recovery_scan_workers = config_.MetaRecoveryScanWorkers();
    store_options.recovery_replay_workers = config_.MetaRecoveryReplayWorkers();
    store_options.recovery_cancelled = [this] { return stop_.load(); };
    metadata_replica_store_ = std::make_shared<MetadataReplicaStore>(std::move(store_options));
    const bool nacos_registry = StandardUri::FromUri(config_.GetRegistryStorageUri()).GetProtocol() == "nacos";
    cache_manager_->SetReplicaStore(metadata_replica_store_, nacos_registry);
    if (nacos_registry && (config_.MetaReplicationMulti() || config_.NacosSingleStandby())) {
        registry_manager_->TrackReplicaRetirements();
    }
    MetadataReplicationController::Options options;
    options.peer_endpoint = config_.MetaReplicationPeerEndpoint();
    if (config_.MetaReplicationMulti()) {
        options.local_slot = config_.MetaReplicationLocalSlot();
        options.local_owner = leader_elector_->GetSelfNodeID();
        options.topology_id = config_.MetaReplicationTopologyId();
        const auto &members = config_.MetaReplicationMembers();
        for (uint32_t slot = 0; slot < members.size(); ++slot) {
            if (slot != options.local_slot) {
                options.source_peers.push_back({slot, members[slot]});
            }
        }
    }
    options.group_id = config_.MetaReplicationGroupId();
    options.baseline_id = config_.MetaReplicationBaselineId();
    options.worker_count = config_.MetaReplicationWorkerCount();
    options.max_batch_records = config_.MetaReplicationMaxBatchRecords();
    options.max_batch_bytes = config_.MetaReplicationMaxBatchBytes();
    options.rpc_timeout_ms = config_.MetaReplicationRpcTimeoutMs();
    options.retry_interval_ms = config_.MetaReplicationRetryIntervalMs();
    options.recovery_timeout_ms = config_.MetaRecoveryTimeoutMs();
    options.recovery_work_directory = config_.MetaRecoveryWorkDirectory();
    options.recovery_max_snapshot_bytes = config_.MetaRecoveryMaxSnapshotBytes();
    options.recovery_min_free_bytes = config_.MetaRecoveryMinFreeBytes();
    options.recovery_target_directory = config_.MetaReplicationStorageDirectory();
    options.recovery_chunk_bytes = config_.MetaRecoveryChunkBytes();
    options.recovery_bytes_per_second = config_.MetaRecoveryBytesPerSecond();
    MetadataReplicationController::Callbacks callbacks;
    callbacks.validate_source = [this](const auto &origin) { return ValidateReplicationSource(origin); };
    callbacks.open_instance = [store = metadata_replica_store_](const auto &origin, const auto &admitted) {
        return store->OpenInstance(origin, admitted);
    };
    callbacks.apply_batch =
        [store = metadata_replica_store_](const auto &instance_id, uint32_t lane, uint64_t first, auto mutations) {
            return store->ApplyBatch(instance_id, lane, first, std::move(mutations));
        };
    callbacks.get_progress = [store = metadata_replica_store_](const auto &instance_id) {
        return store->GetProgress(instance_id);
    };
    callbacks.get_backup_status = [store = metadata_replica_store_](const auto &instance_id) {
        return store->GetBackupStatus(instance_id);
    };
    callbacks.source_accepted = [this](const auto &origin) {
        metadata_replica_store_->ConfirmInitialOrigin(origin);
        metadata_bound_source_.store(true);
        metadata_campaign_eligible_.store(false);
        leader_elector_->SetCampaignEnabled(false);
    };
    callbacks.validate_stream = [this](const auto &origin, bool confirmed) {
        return ValidateReplicationStream(origin, confirmed);
    };
    callbacks.validate_handoff = [this](const auto &origin) { return ValidateMetadataHandoff(origin); };
    metadata_replication_ = std::make_shared<MetadataReplicationController>(std::move(options), std::move(callbacks));
    ConfigureMetadataRecovery();
    const auto provider = [elector = leader_elector_] { return elector->ServingEpoch(); };
    meta_impl_->SetLeaderRequestEpochProvider(provider);
    meta_impl_->SetReplicaReadProvider(metadata_replica_store_, [this] { return StandbyReadGeneration(); });
    admin_impl_->SetLeaderRequestEpochProvider(provider);
    admin_impl_->SetReadReadyProvider([this] { return ReadReady(); });
    cache_manager_->SetPrimaryEpochProvider([provider, paused = metadata_background_paused_] {
        return paused->load(std::memory_order_acquire) ? 0 : provider();
    });
    admin_impl_->SetLeaderHandoff([this](std::string &message) {
        LeadershipMetrics::Handoff handoff(*leadership_metrics_);
        const auto ec = HandoffMetadataPrimary(message);
        handoff.result = ec;
        if (ec == EC_OK) {
            return proto::admin::OK;
        }
        if (ec == EC_TIMEOUT || ec == EC_EXIST || ec == EC_MISMATCH) {
            return proto::admin::SERVICE_NOT_READY;
        }
        return ToPbError<proto::admin::ErrorCode>(ec);
    });
    const auto ready = [this](NodeEndpointInfo &info) { return GetReadyMetadataNode(info); };
    meta_impl_->SetReadyLeaderProvider(ready);
    admin_impl_->SetReadyLeaderProvider(ready);
    if (debug_impl_) {
        debug_impl_->SetMetadataRequestGate(meta_impl_);
    }
    if (optimizer_event_service_) {
        optimizer_event_service_->SetMetadataRequestGate(meta_impl_);
    }
    return true;
}

bool Server::ReadReady() const noexcept {
    return !stop_.load() && meta_impl_ && (meta_impl_->AcceptingLeaderRequests() || StandbyReadGeneration() != 0);
}

uint64_t Server::StandbyReadGeneration() const noexcept {
    const auto generation = metadata_read_generation_.load();
    if (!generation || stop_.load() || metadata_role_.load() != MetadataRole::kHotStandby ||
        !metadata_campaign_eligible_.load() || leader_elector_->IsLeader() ||
        leader_elector_->GetRoleState() != RoleState::FOLLOWER ||
        metadata_replication_->ReceiverReadGeneration() != generation) {
        return 0;
    }
    const auto now = leader_elector_->GetLeaseClockTimeUs();
    return now >= 0 && now < metadata_read_deadline_us_.load() ? generation : 0;
}

bool Server::ValidateReplicationSource(const MetadataReplicationOrigin &origin) {
    if (stop_.load() || origin.group_id != config_.MetaReplicationGroupId() ||
        origin.baseline_id != config_.MetaReplicationBaselineId() ||
        origin.source_id == leader_elector_->GetSelfNodeID() || leader_elector_->IsLeader()) {
        return false;
    }
    const auto &lock_key = replication_lock_key_;
    if (lock_key.empty() ||
        coordination_backend_->ValidateEpochLease(lock_key, origin.source_id, origin.leader_epoch) != EC_OK) {
        return false;
    }
    std::string owner, payload;
    uint64_t epoch = 0;
    int64_t ttl_ms = 0;
    const auto begin = leader_elector_->GetLeaseClockTimeUs();
    if (begin < 0 || ReadMetadataReady(true, owner, epoch, payload, &ttl_ms) != EC_OK ||
        owner != origin.source_id || epoch != origin.leader_epoch ||
        payload != origin.history_id + "\n" + origin.baseline_id) {
        return false;
    }
    std::string bootstrap_owner;
    uint64_t bootstrap_epoch = 0;
    const bool empty_baseline = coordination_backend_->GetEpochBootstrap(
                                    lock_key, origin.baseline_id, bootstrap_owner, bootstrap_epoch) == EC_OK &&
                                bootstrap_owner == origin.source_id && bootstrap_epoch == origin.leader_epoch;
    if (!empty_baseline) {
        std::vector<MetadataReplicationOrigin> recovered;
        if (!config_.MetaRecoveryEnabled() || metadata_replica_store_->GetHotOrigins(recovered) != EC_OK) {
            return false;
        }
        // A recovered peer can extend the same live history with a registered
        // empty instance. Never replace an existing instance's identity.
        const auto existing = std::find_if(recovered.begin(), recovered.end(), [&](const auto &copy) {
            return copy.instance_id == origin.instance_id;
        });
        if (existing == recovered.end()) {
            if (!config_.NacosSingleStandby() || !SameHistory(recovered.front(), origin) ||
                origin.instance_generation != origin.history_id + ":" + origin.instance_id ||
                !ValidateRecoverySource(origin)) {
                return false;
            }
        } else if (!SameOrigin(*existing, origin) || cache_manager_->ValidateHotReplica(recovered) != EC_OK) {
            return false;
        }
    }
    auto authority = std::make_shared<MetadataAuthority>();
    authority->source_id = owner;
    authority->history_id = origin.history_id;
    authority->epoch = epoch;
    authority->deadline_us = begin + ttl_ms * 1000 - config_.GetLeaderElectorLoopIntervalMs() * 1000;
    std::atomic_store(&metadata_authority_, std::shared_ptr<const MetadataAuthority>(std::move(authority)));
    return ValidateReplicationStream(origin);
}

bool Server::StartMetadataReplication() {
    const auto epoch = leader_elector_->CurrentLeaseEpoch();
    if (epoch == 0) {
        return false;
    }
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(config_.MetaReplicationRpcTimeoutMs());
    auto indexers = cache_manager_->meta_indexer_manager();
    while (true) {
        bool ready = registry_manager_->IsRecoverComplete();
        for (const auto &[id, indexer] : indexers->GetIndexers()) {
            ready = ready && indexer && !indexer->IsRecovering();
        }
        if (ready) {
            break;
        }
        if (std::chrono::steady_clock::now() >= deadline || leader_elector_->CurrentLeaseEpoch() != epoch) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    MetadataReplicationBuffer::Options buffer_options;
    buffer_options.max_records = config_.MetaReplicationBufferRecords();
    buffer_options.max_bytes = static_cast<size_t>(config_.MetaReplicationBufferBytes());
    buffer_options.max_batch_bytes = config_.MetaReplicationMaxBatchBytes();
    if (config_.MetaReplicationMulti()) {
        buffer_options.consumer_slots = config_.MetaReplicationMembers().size() - 1;
    }
    const auto buffer = std::make_shared<MetadataReplicationBuffer>(buffer_options);
    std::atomic_store(&metadata_replication_buffer_, buffer);
    MetadataReplicationOrigin base;
    base.group_id = config_.MetaReplicationGroupId();
    base.baseline_id = config_.MetaReplicationBaselineId();
    base.source_id = leader_elector_->GetSelfNodeID();
    base.local_copy_id = base.source_id;
    base.history_id = StringUtil::GenerateRandomString(32);
    metadata_history_id_ = base.history_id;
    base.leader_epoch = epoch;
    std::vector<MetadataReplicationOrigin> origins;
    MetaIndexerManager::AddStream add_stream;
    if (config_.NacosSingleStandby()) {
        add_stream = [controller = std::weak_ptr(metadata_replication_), buffer](const auto &origin) {
            const auto active = controller.lock();
            return active && active->AddSourceStream({origin, buffer});
        };
    }
    const auto prepared = indexers->PrepareHotReplicationSource(base, buffer, origins, std::move(add_stream));
    if (prepared != EC_OK) {
        KVCM_LOG_ERROR("metadata replication source preparation failed, ec=%d", prepared);
        return false;
    }
    if (leader_elector_->CurrentLeaseEpoch() != epoch) {
        buffer->Stop();
        return false;
    }
    std::vector<MetadataReplicationStreamSpec> streams;
    streams.reserve(origins.size());
    for (auto &origin : origins) {
        streams.push_back({std::move(origin), buffer});
    }
    return metadata_replication_->StartSource({base.source_id, epoch}, streams);
}

ErrorCode Server::AuthorizeReplicationBootstrap(const std::string &source_id, uint64_t epoch) {
    const auto &lock_key = replication_lock_key_;
    if (lock_key.empty() || source_id.empty() || epoch == 0 || config_.MetaReplicationBaselineId().empty()) {
        return EC_BADARGS;
    }
    std::string legacy;
    const auto legacy_ec = coordination_backend_->GetValue(
        lock_key + ".replication-bootstrap/" + config_.MetaReplicationBaselineId(), legacy);
    if (legacy_ec != EC_NOENT) {
        return legacy_ec == EC_OK ? EC_MISMATCH : legacy_ec;
    }
    auto ec =
        coordination_backend_->ClaimEpochBootstrap(lock_key, source_id, epoch, config_.MetaReplicationBaselineId());
    if (ec == EC_TIMEOUT || ec == EC_IO_ERROR) {
        std::string owner;
        uint64_t observed = 0;
        if (coordination_backend_->GetEpochBootstrap(lock_key, config_.MetaReplicationBaselineId(), owner, observed) ==
                EC_OK &&
            owner == source_id && observed == epoch) {
            ec = EC_OK;
        }
    }
    return ec;
}

namespace {
bool HasFreshMetadataDirectory(const InstanceGroup &group) {
    const auto cache = group.cache_config();
    const auto indexer = cache ? cache->meta_indexer_config() : nullptr;
    const auto storage = indexer ? indexer->GetMetaStorageBackendConfig() : nullptr;
    if (!storage || !storage->GetMemoryPrimary() || storage->GetStorageType() != META_CACHED_BACKEND_TYPE_STR) {
        return false;
    }
    const auto uri = StandardUri::FromUri(storage->GetStorageUri());
    if (!uri.Valid() || uri.GetProtocol() != META_ROCKS_BACKEND_TYPE_STR ||
        uri.GetParam("persistent_type") != META_ROCKS_BACKEND_TYPE_STR ||
        (!uri.GetParam("cache_type").empty() && uri.GetParam("cache_type") != META_LOCAL_BACKEND_TYPE_STR) ||
        !std::filesystem::path(uri.GetPath()).is_absolute()) {
        return false;
    }
    std::error_code error;
    const bool exists = std::filesystem::exists(uri.GetPath(), error);
    return !error && (!exists || (std::filesystem::is_directory(uri.GetPath(), error) &&
                                  std::filesystem::is_empty(uri.GetPath(), error) && !error));
}
} // namespace

bool Server::CheckMetadataBootstrap(StartupConfig &startup, bool &resume) {
    const auto &key = replication_lock_key_;
    const auto &baseline = config_.MetaReplicationBaselineId();
    std::string owner, payload;
    uint64_t epoch = 0;
    const auto claim = coordination_backend_->GetEpochBootstrap(key, baseline, owner, epoch);
    resume = claim == EC_OK;
    if ((claim != EC_NOENT && !resume) ||
        (resume && (StandardUri::FromUri(config_.GetCoordinationUri()).GetProtocol() != "nacos" ||
                    StandardUri::FromUri(config_.GetRegistryStorageUri()).GetProtocol() != "nacos" ||
                    ReadMetadataReady(false, owner, epoch, payload) != EC_NOENT)) ||
        coordination_backend_->GetValue(key + ".replication-bootstrap/" + baseline, payload) != EC_NOENT) {
        return false;
    }
    RegistryManager::InstanceCatalog instances;
    RegistryManager::GroupCatalog groups;
    std::map<std::string, StorageConfig> storages;
    std::vector<std::string> retired;
    const auto catalog = registry_manager_->ReadPersistentInstanceCatalog(instances, groups, &storages, &retired);
    if ((catalog != EC_OK && (!resume || catalog != EC_MISMATCH)) || !retired.empty()) {
        return false;
    }
    if (!groups.empty() && !instances.empty()) {
        // A fully pre-provisioned catalog uses the normal adoption path, without replaying a seed.
        resume = false;
        return registry_manager_->IsRecoverComplete() && std::all_of(groups.begin(), groups.end(), [](const auto &entry) {
            return HasFreshMetadataDirectory(*entry.second);
        });
    }

    // No registered instance can be created through the client APIs until a leader is Ready.
    // Read the explicit seed without writing to the shared registry or opening a database.
    std::error_code error;
    const auto registry = StandardUri::FromUri(config_.GetRegistryStorageUri()).GetProtocol();
    if ((!resume && (!groups.empty() || !storages.empty())) || (registry != "redis" && registry != "nacos") ||
        !std::filesystem::is_regular_file(config_.startup_config(), error) || !startup.Load(config_.startup_config())) {
        KVCM_INTERVAL_LOG_WARN(100, "empty metadata registry requires shared storage and explicit startup config");
        return false;
    }
    const auto &group = startup.instance_group();
    const auto &storage = startup.storage_config();
    const auto *instance = startup.bootstrap_instance();
    std::string invalid;
    if (!instance || !storage.ValidateRequiredFields(invalid) || !group.ValidateRequiredFields(invalid) ||
        group.storage_candidates() != std::vector<std::string>{storage.global_unique_name()} ||
        instance->instance_group_name() != group.name() ||
        instance->quota_group_name() != group.global_quota_group_name() ||
        instance->state() != InstanceInfo::State::kServing || instance->instance_id().empty() ||
        IsKvMetaInstance(*instance) || instance->block_size() <= 0 ||
        !instance->model_deployment().ValidateRequiredFields(invalid) || instance->location_spec_infos().empty() ||
        !std::all_of(instance->location_spec_infos().begin(),
                     instance->location_spec_infos().end(),
                     [&](const auto &spec) { return spec.ValidateRequiredFields(invalid) && spec.size() > 0; }) ||
        !HasFreshMetadataDirectory(group)) {
        KVCM_INTERVAL_LOG_WARN(100, "invalid metadata bootstrap configuration or nonempty RocksDB directory");
        return false;
    }
    // An invalid seed must not consume the one-time bootstrap authorization.
    // InstallSeed checks the budget again before persisting the group.
    if (!registry_manager_->ValidateStartupGroupBudget(group, invalid)) {
        KVCM_INTERVAL_LOG_WARN(
            100, "Invalid startup group budget=[%s] error=[%s]", group.name().c_str(), invalid.c_str());
        return false;
    }
    if (!registry_manager_->ValidateReplicaSeed(startup) || (resume && !registry_manager_->CanResumeReplicaSeed(startup))) {
        return false;
    }
    MetaRocksBackend probe;
    const auto &backend = group.cache_config()->meta_indexer_config()->GetMetaStorageBackendConfig();
    return probe.Init(instance->instance_id(), backend) == EC_OK && probe.IsMemoryPrimaryBackup();
}

bool Server::StartMetadataRoleMonitor() {
    RefreshMetadataRole();
    const auto interval_us = std::clamp<int64_t>(config_.GetLeaderElectorLeaseMs() * 250, 1000, 100000);
    metadata_role_thread_ =
        LoopThread::CreateLoopThread([this] { RefreshMetadataRole(); }, interval_us, "metadata-role");
    if (metadata_role_thread_ && config_.MetaRecoveryEnabled()) {
        metadata_next_recovery_ =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(config_.MetaRecoveryRetryIntervalMs() * 2ULL);
        metadata_recovery_thread_ =
            LoopThread::CreateLoopThread([this] { RefreshMetadataRecovery(); },
                                         static_cast<int64_t>(config_.MetaRecoveryRetryIntervalMs()) * 1000,
                                         "metadata-recover");
        return metadata_recovery_thread_ != nullptr;
    }
    return metadata_role_thread_ != nullptr;
}

void Server::CheckStalledPrimary(uint64_t epoch, const CoordinationBackend::ReplicaReady &roster) {
    using Clock = std::chrono::steady_clock;
    const auto timeout = std::chrono::milliseconds(config_.GetLeaderElectorLeaseMs());
    if (!request_pools_.PrimaryStalled(timeout)) {
        if (request_pools_.HasFastQueue() && request_pools_.executor->IsStalled(timeout, RequestPath::kFast)) {
            KVCM_PERIOD_LOG_WARN(30, "Match worker pool stalled for a full lease, retaining the current primary");
        }
        return;
    }
    // A normal handoff drains the very requests which are stuck. Probe the live
    // standby directly, and keep the incumbent if the peer cannot take over.
    std::unique_lock handoff_lock(metadata_handoff_mutex_, std::try_to_lock);
    if (!handoff_lock.owns_lock()) {
        return;
    }
    const bool multi = config_.MetaReplicationMulti();
    if (multi && (roster.epoch != epoch || roster.owner != leader_elector_->GetSelfNodeID() || roster.handoff)) {
        return;
    }
    const auto slots = multi ? HandoffCandidates(roster, config_.MetaReplicationMembers().size())
                             : std::vector<uint32_t>{0};
    const auto deadline = Clock::now() + std::min(timeout, std::chrono::milliseconds(500));
    for (size_t i = 0; i < slots.size(); ++i) {
        if (stop_.load() || !leader_elector_->IsServingEpoch(epoch) || !request_pools_.PrimaryStalled(timeout)) {
            return;
        }
        const auto slot = slots[i];
        MetadataReplicationController::HandoffTarget target;
        if (metadata_replication_->CaptureHandoffTarget(epoch, target, multi ? std::optional{slot} : std::nullopt) !=
            EC_OK) {
            continue;
        }
        struct CancelProbe {
            MetadataReplicationController &controller;
            MetadataReplicationController::HandoffTarget &target;
            ~CancelProbe() { controller.CancelHandoffTarget(target); }
        } cancel{*metadata_replication_, target};
        const auto &member = roster.members[slot];
        if (multi && (target.PeerOwner() != member.owner || target.ReplicaCopyId() != member.copy_id)) {
            continue;
        }
        // A slow first peer must not consume the entire monitor tick.
        const auto now = Clock::now();
        const auto until = now + (deadline - now) / static_cast<int>(slots.size() - i);
        while (!stop_.load() && leader_elector_->IsServingEpoch(epoch) && Clock::now() < until) {
            const auto result = metadata_replication_->CheckHandoffTarget(target);
            if (result == EC_OK && request_pools_.PrimaryStalled(timeout)) {
                KVCM_LOG_WARN("normal request pool stalled for a full lease, yielding metadata epoch=%" PRIu64, epoch);
                LeadershipMetrics::ReleaseScope release(leadership_metrics_->stalled);
                leader_elector_->HandoffRelease(epoch);
                return;
            }
            if (result != EC_NOENT) {
                break;
            }
            std::this_thread::sleep_until(std::min(until, Clock::now() + std::chrono::milliseconds(10)));
        }
    }
}

bool Server::IsSelectedCopy(const MetadataReplicationOrigin &origin, const std::string &standby, bool local) const {
    if (config_.MetaReplicationMulti()) {
        return !standby.empty() && origin.local_copy_id == standby;
    }
    if (origin.local_copy_id.empty())
        return false;
    return (local && origin.local_copy_id == origin.source_id) ||
           origin.local_copy_id == (standby.empty() ? origin.InitialStandbyId() : standby);
}

std::string Server::ReplicaMemoryBarrier(const std::vector<MetadataReplicationOrigin> &origins) const {
    std::vector<std::pair<std::string, std::vector<uint64_t>>> applied;
    for (const auto &origin : origins) {
        auto progress = metadata_replica_store_->GetProgress(origin.instance_id);
        if (origin.lane_count == 0 || progress.first.size() != origin.lane_count) {
            return {};
        }
        applied.emplace_back(origin.instance_id, std::move(progress.first));
    }
    auto barrier = EncodeHandoffPositions(std::move(applied));
    if (barrier.size() > CoordinationBackend::kMaxReplicaBarrierBytes) {
        return {};
    }
    return barrier;
}

bool Server::MatchesReplicaFallback(const std::vector<MetadataReplicationOrigin> &origins,
                                    const CoordinationBackend::ReplicaReady &ready,
                                    const AdoptedReplica *adopted) const {
    if (!config_.MetaReplicationMulti() || !ready.fallback || ready.handoff || origins.empty() ||
        metadata_ever_served_.load() || metadata_local_recovered_.load()) {
        return false;
    }
    const auto &previous = *ready.fallback;
    const auto slot = *config_.MetaReplicationLocalSlot();
    const auto &member = previous.members[slot];
    if (member.owner != leader_elector_->GetSelfNodeID() || member.copy_id.empty() || member.revision.empty()) {
        return false;
    }
    if (adopted) {
        const auto &saved = adopted->activation;
        if (!metadata_retry_adopted_.load() || !saved.use_fallback || saved.previous_epoch != ready.epoch ||
            saved.member_revision != member.revision || saved.copy_id != member.copy_id) {
            return false;
        }
    }
    if (coordination_backend_->SupportsDegradedTakeover()) {
        const auto &source = previous.origins[slot];
        if (source.epoch == 0 || source.epoch >= ready.epoch || source.owner.empty() || source.history.empty() ||
            ready.topology != config_.MetaReplicationTopologyId() || !ready.members[slot].owner.empty() ||
            !std::all_of(origins.begin(), origins.end(), [&](const auto &copy) {
                return copy.local_copy_id == member.copy_id && copy.group_id == config_.MetaReplicationGroupId() &&
                       copy.baseline_id == config_.MetaReplicationBaselineId();
            })) {
            return false;
        }
        const auto &copy = origins.front();
        if (source.epoch == copy.leader_epoch && source.owner == copy.source_id && source.history == copy.history_id) {
            return true;
        }
        const auto inherited = std::atomic_load(&inherited_replica_);
        return inherited && inherited->member.copy_id == member.copy_id &&
               inherited->member.revision == member.revision && inherited->source.epoch == source.epoch &&
               inherited->source.owner == source.owner && inherited->source.history == source.history &&
               source.epoch < copy.leader_epoch && copy.leader_epoch <= ready.epoch;
    }
    if (previous.epoch >= ready.epoch || previous.barrier.empty()) {
        return false;
    }
    return std::all_of(origins.begin(), origins.end(), [&](const auto &copy) {
               return copy.source_id == previous.owner && copy.leader_epoch == previous.epoch &&
                      copy.history_id == previous.history && copy.baseline_id == config_.MetaReplicationBaselineId() &&
                      copy.local_copy_id == member.copy_id;
           }) &&
           (adopted ? adopted->activation.barrier == previous.barrier
                    : IsReplicaPrefix(ReplicaMemoryBarrier(origins), previous.barrier));
}

ErrorCode Server::ReadMetadataReady(bool live,
                                    std::string &owner,
                                    uint64_t &epoch,
                                    std::string &payload,
                                    int64_t *ttl,
                                    std::string *standby,
                                    CoordinationBackend::ReplicaReady *replica,
                                    bool local_recovery) {
    if (!config_.MetaReplicationMulti()) {
        return live ? coordination_backend_->GetEpochReady(replication_lock_key_, owner, epoch, payload, ttl, standby)
                    : coordination_backend_->GetLastEpochReady(replication_lock_key_, owner, epoch, payload, standby);
    }
    CoordinationBackend::ReplicaReady ready;
    const auto ec = coordination_backend_->GetReplicaReady(replication_lock_key_, live, ready);
    if (ec != EC_OK) {
        return ec;
    }
    if (ready.topology != config_.MetaReplicationTopologyId() ||
        ready.primary_slot >= config_.MetaReplicationMembers().size()) {
        return EC_MISMATCH;
    }
    owner = ready.owner;
    epoch = ready.epoch;
    payload = ready.payload;
    if (ttl) {
        *ttl = ready.remaining_ttl_ms;
    }
    if (standby) {
        const auto slot = *config_.MetaReplicationLocalSlot();
        const auto &member = ready.members[slot];
        if (!live && local_recovery) {
            // A restarted process must prove ownership of the last registered disk copy.
            *standby = ready.handoff ? std::string{} : (slot == ready.primary_slot ? ready.owner : member.copy_id);
        } else {
            *standby = member.owner == leader_elector_->GetSelfNodeID() ? member.copy_id : std::string{};
        }
    }
    if (replica) {
        *replica = std::move(ready);
    }
    return EC_OK;
}

void Server::RefreshReplicaRoster(uint64_t epoch, const CoordinationBackend::ReplicaReady &ready) {
    const auto owner = leader_elector_->GetSelfNodeID();
    if (config_.MetaReplicationMulti() && (ready.owner != owner || ready.epoch != epoch)) {
        return;
    }
    if (!leader_elector_->IsServingEpoch(epoch)) {
        return;
    }
    const auto term = leader_elector_->CurrentTerm();
    const auto snapshot = metadata_replication_->GetSnapshot();
    if (!ready.fallback && leader_elector_->IsServingEpoch(epoch)) {
        registry_manager_->DrainReplicaRetirement(term, [&](const auto &id) {
            return std::any_of(snapshot.begin(), snapshot.end(), [&](const auto &s) { return s.instance_id == id; });
        });
    }
    for (uint32_t slot = 0; slot < config_.MetaReplicationMembers().size(); ++slot) {
        if (slot == config_.MetaReplicationLocalSlot()) {
            continue;
        }
        const auto &previous = ready.members[slot];
        const std::string *candidate = nullptr, *copy = nullptr;
        bool incompatible = false, pending = false;
        for (const auto &stream : snapshot) {
            if (stream.peer_slot != slot) {
                continue;
            }
            incompatible |= stream.state == MetadataReplicationState::kNeedsBootstrap ||
                            stream.state == MetadataReplicationState::kRecovering ||
                            stream.peer_endpoint != config_.MetaReplicationMembers()[slot];
            if (stream.state != MetadataReplicationState::kStreaming || !stream.confirmed ||
                stream.peer_owner.empty() || stream.copy_id.empty()) {
                pending = true;
                continue;
            }
            if (candidate && (*candidate != stream.peer_owner || *copy != stream.copy_id)) {
                incompatible = true;
            }
            candidate = &stream.peer_owner;
            copy = &stream.copy_id;
        }
        CoordinationBackend::ReplicaMember member;
        if (!incompatible && candidate && !pending) {
            if (previous.owner == *candidate && previous.copy_id == *copy) {
                continue;
            }
            // Nacos publishes only the leader endpoint. The static endpoint, topology and target slot
            // were verified by OpenSession; require a confirmed stream for every instance above.
            if (!coordination_backend_->SupportsDegradedTakeover()) {
                NodeEndpointInfo node;
                if (leader_elector_->GetNodeInfo(*candidate, node) != EC_OK ||
                    node.host() + ":" + std::to_string(node.meta_rpc_port()) !=
                        config_.MetaReplicationMembers()[slot]) {
                    continue;
                }
            } else if (ready.fallback) {
                const auto &inherited = ready.fallback->members[slot];
                member.degraded = inherited.owner == *candidate && inherited.copy_id == *copy;
            }
            member.owner = *candidate;
            member.copy_id = *copy;
        } else if (!incompatible || previous.owner.empty()) {
            continue;
        }
        member.revision = StringUtil::GenerateRandomString(32);
        coordination_backend_->UpdateReplicaMember(replication_lock_key_, owner, epoch, ready.topology, slot,
                                                   previous.revision, member);
    }
}

bool Server::GetAppliedCount(const std::vector<MetadataReplicationOrigin> &origins, uint64_t &applied) const {
    applied = 0;
    for (const auto &origin : origins) {
        const auto progress = metadata_replica_store_->GetProgress(origin.instance_id);
        if (progress.first.size() != origin.lane_count) {
            return false;
        }
        for (const auto sequence : progress.first) {
            applied += std::min(sequence, std::numeric_limits<uint64_t>::max() - applied);
        }
    }
    return true;
}

bool Server::PreferMetadataCandidate() const {
    if (metadata_role_.load() != MetadataRole::kHotStandby || metadata_local_recovered_.load() ||
        std::atomic_load(&metadata_adopted_replica_)) {
        return true;
    }
    CoordinationBackend::ReplicaReady ready;
    if (coordination_backend_->GetReplicaReady(replication_lock_key_, false, ready) != EC_OK ||
        ready.topology != config_.MetaReplicationTopologyId() || ready.remaining_ttl_ms > 0) {
        return false;
    }
    const auto slot = *config_.MetaReplicationLocalSlot();
    if (ready.handoff) {
        return ready.handoff->slot == slot;
    }
    std::vector<MetadataReplicationOrigin> origins;
    if (metadata_replica_store_->GetHotOrigins(origins) != EC_OK) {
        return false;
    }
    const bool fallback = ready.members[slot].owner != leader_elector_->GetSelfNodeID();
    if (fallback && !MatchesReplicaFallback(origins, ready)) {
        return false;
    }
    const auto &member = fallback ? ready.fallback->members[slot] : ready.members[slot];
    // Compare only positions from the same history. This is a preference, never a Ready grant.
    if (!fallback && std::any_of(origins.begin(), origins.end(), [&](const auto &origin) {
            return origin.leader_epoch != ready.epoch || origin.source_id != ready.owner ||
                   origin.local_copy_id != member.copy_id ||
                   ready.payload != origin.history_id + "\n" + origin.baseline_id;
        })) {
        return false;
    }
    uint64_t applied = 0;
    if (fallback && coordination_backend_->SupportsDegradedTakeover() &&
        ready.fallback->origins[slot].epoch != origins.front().leader_epoch) {
        const auto inherited = std::atomic_load(&inherited_replica_);
        if (!inherited || inherited->member.revision != member.revision) {
            return false;
        }
        applied = inherited->applied;
    } else if (!GetAppliedCount(origins, applied)) {
        return false;
    }
    const auto wait_ms = std::clamp<int64_t>(config_.GetLeaderElectorLoopIntervalMs(), 50, 250) * 2;
    bool preferred = false;
    return coordination_backend_->PreferReplicaCandidate(
               replication_lock_key_, ready.epoch, slot, member, applied, wait_ms, preferred) == EC_OK &&
           preferred;
}

void Server::RefreshMetadataRole() {
    try {
        if (stop_.load()) {
            return;
        }
        const auto &key = replication_lock_key_;
        if (key.empty()) {
            return;
        }
        std::string owner, payload;
        uint64_t epoch = 0;
        int64_t ttl_ms = 0;
        const auto begin = leader_elector_->GetLeaseClockTimeUs();
        std::string standby;
        CoordinationBackend::ReplicaReady roster;
        const auto ready = ReadMetadataReady(true, owner, epoch, payload, &ttl_ms, &standby, &roster);
        const auto separator = payload.find('\n');
        std::shared_ptr<const MetadataAuthority> authority;
        if (begin >= 0 && ready == EC_OK && separator != std::string::npos &&
            payload.substr(separator + 1) == config_.MetaReplicationBaselineId()) {
            auto value = std::make_shared<MetadataAuthority>();
            value->source_id = owner;
            value->history_id = payload.substr(0, separator);
            value->standby_id = standby;
            value->epoch = epoch;
            value->deadline_us = begin + ttl_ms * 1000 - config_.GetLeaderElectorLoopIntervalMs() * 1000;
            authority = std::move(value);
        }
        if (ready == EC_TIMEOUT && begin >= 0 && config_.GetCoordinationUri().rfind("nacos://", 0) == 0) {
            // Preserve only the remaining validation window of an established stream.
            // Never extend its deadline or restore an authority superseded during the read.
            auto previous = std::atomic_load(&metadata_authority_);
            if (previous && !previous->stream_only) {
                auto stream = std::make_shared<MetadataAuthority>(*previous);
                stream->stream_only = true;
                std::atomic_compare_exchange_strong(
                    &metadata_authority_, &previous, std::shared_ptr<const MetadataAuthority>(std::move(stream)));
            }
        } else {
            std::atomic_store(&metadata_authority_, authority);
        }
        // Recovery may hold the mutex below. Revoke a superseded grant before trying it.
        const auto &granted = metadata_read_authority_;
        if (!authority || !granted || granted->epoch != epoch || granted->source_id != owner ||
            granted->history_id != authority->history_id || granted->standby_id != standby) {
            metadata_read_generation_.store(0);
        }
        const auto role = metadata_role_.load();
        if (role == MetadataRole::kServing) {
            const auto serving_epoch = leader_elector_->ServingEpoch();
            if (serving_epoch != 0) {
                if ((config_.MetaReplicationMulti() && ready == EC_OK) ||
                    (config_.NacosSingleStandby() && !registry_manager_->ReplicaRetirements().empty())) {
                    RefreshReplicaRoster(serving_epoch, roster);
                }
                CheckStalledPrimary(serving_epoch, roster);
                std::lock_guard lock(metadata_background_mutex_);
                if (!stop_.load() && leader_elector_->IsServingEpoch(serving_epoch) &&
                    metadata_background_epoch_ != serving_epoch) {
                    if (cache_manager_->StartCacheGarbageCollector() == EC_OK) {
                        cache_manager_->ResumeReclaimer();
                        cache_manager_->StartMigrationManager();
                        cache_manager_->StartReplicationTrigger();
                        cache_manager_->SuspendEventCleanupCallbacks(false);
                        metadata_background_epoch_ = serving_epoch;
                    }
                }
            }
            return;
        }
        if (role == MetadataRole::kPromoting || role == MetadataRole::kNeedsRecovery) {
            return;
        }
        // Equal polling intervals can otherwise keep the role monitor losing every race to recovery.
        metadata_role_refresh_pending_.store(true);
        std::unique_lock recovery_lock(metadata_recovery_mutex_, std::try_to_lock);
        if (!recovery_lock.owns_lock()) {
            return;
        }
        metadata_role_refresh_pending_.store(false);
        if (metadata_role_.load() != role) {
            return;
        }
        const bool recovering = metadata_replication_->RecoveryRunning();
        if (metadata_capacity_blocked_ || metadata_recovery_loading_.load() || recovering ||
            metadata_replica_store_->HasParkedReplica()) {
            if (recovering && config_.MetaReplicationMulti() && metadata_recovery_attempt_active_.load() &&
                (ready == EC_NOENT || (ready == EC_OK && epoch != metadata_recovery_source_epoch_.load()))) {
                metadata_replication_->CancelRecovery();
            }
            metadata_campaign_eligible_.store(false);
            leader_elector_->SetCampaignEnabled(false);
            return;
        }
        if (!registry_manager_->IsRecoverComplete() &&
            (registry_manager_->LoadStandbyRegistry() != EC_OK || !registry_manager_->IsRecoverComplete())) {
            // A pending seed cannot be loaded as a serving catalog. Only a fenced bootstrap may complete it.
            StartupConfig startup;
            bool resume = false;
            const bool eligible = role == MetadataRole::kPreparing && !metadata_ever_served_.load() &&
                                  !metadata_bound_source_.load() && ready == EC_NOENT &&
                                  CheckMetadataBootstrap(startup, resume) && resume;
            metadata_campaign_eligible_.store(eligible);
            leader_elector_->SetCampaignEnabled(eligible);
            return;
        }
        if (metadata_ever_served_.load()) {
            metadata_campaign_eligible_.store(false);
            leader_elector_->SetCampaignEnabled(false);
            return;
        }
        const auto generation = metadata_replication_->ReceiverReadGeneration();
        std::vector<MetadataReplicationOrigin> origins;
        const auto adopted = std::atomic_load(&metadata_adopted_replica_);
        bool hot = false;
        bool fallback_only = false;
        if (adopted && !metadata_ever_served_.load()) {
            hot = cache_manager_->ValidateHotReplica(adopted->origins) == EC_OK;
        } else {
            hot = metadata_replica_store_->GetHotOrigins(origins) == EC_OK && !origins.empty();
            if (hot && !metadata_local_recovered_.load() &&
                (metadata_frozen_fallback_.load() || !metadata_replication_->HasHealthyReceiverStreams(origins))) {
                fallback_only = true;
                hot = ready == EC_NOENT && CanRetainMetadataReplica(origins);
            }
            if (hot && !origins.empty() && role == MetadataRole::kPreparing) {
                // Both processes may have read the empty registry before the winner registered the first instance.
                RequestContext context("metadata-bootstrap-standby");
                if (!registry_manager_->GetInstanceInfo(&context, origins.front().instance_id)) {
                    hot = registry_manager_->LoadStandbyRegistry() == EC_OK;
                }
            }
            hot = hot && cache_manager_->ValidateHotReplica(origins) == EC_OK;
        }
        if (hot) {
            const auto &copies = adopted ? adopted->origins : origins;
            const bool local = metadata_local_recovered_.load();
            const bool have_history =
                ready == EC_OK || (ready == EC_NOENT &&
                                   ReadMetadataReady(false, owner, epoch, payload, nullptr, &standby, &roster, local) == EC_OK);
            const bool own_retry = adopted && owner == leader_elector_->GetSelfNodeID();
            const bool selected = !copies.empty() && owner == copies.front().source_id &&
                                  epoch == copies.front().leader_epoch &&
                                  payload == copies.front().history_id + "\n" + copies.front().baseline_id &&
                                  std::all_of(copies.begin(), copies.end(), [&](const auto &copy) {
                                      return IsSelectedCopy(copy, standby, local);
                                  });
            hot = have_history && (!local || ready == EC_NOENT) &&
                  ((!fallback_only && (own_retry || selected)) ||
                   (ready == EC_NOENT && MatchesReplicaFallback(copies, roster, adopted.get())));
        }
        if (config_.MetaReplicationMulti() && roster.handoff && roster.handoff->slot != config_.MetaReplicationLocalSlot()) {
            hot = false;
        }
        auto expected_role = role;
        if (hot) {
            if (metadata_role_.compare_exchange_strong(expected_role, MetadataRole::kHotStandby)) {
                // A local or adopted copy can campaign but cannot serve standby reads.
                // Reuse the role monitor's verified source, copy selection and lease deadline.
                const bool readable = authority && !adopted && !metadata_local_recovered_.load() &&
                                      generation && metadata_replication_->HasRecentReceiverContact();
                metadata_read_authority_ = readable ? authority : nullptr;
                metadata_read_deadline_us_.store(readable ? authority->deadline_us : 0);
                metadata_read_generation_.store(readable ? generation : 0);
                metadata_campaign_eligible_.store(true);
                leader_elector_->SetCampaignEnabled(true);
            }
            return;
        }
        metadata_read_generation_.store(0);
        // Do not revoke an in-flight first election on every monitor tick. The
        // bootstrap marker is checked again under the acquired lease.
        if (role == MetadataRole::kPreparing && !metadata_bound_source_.load() && ready == EC_NOENT) {
            StartupConfig startup;
            bool resume = false;
            if (CheckMetadataBootstrap(startup, resume) && metadata_role_.load() == MetadataRole::kPreparing &&
                !metadata_bound_source_.load()) {
                metadata_campaign_eligible_.store(true);
                leader_elector_->SetCampaignEnabled(true);
                return;
            }
        }
        metadata_campaign_eligible_.store(false);
        if (role == MetadataRole::kHotStandby) {
            metadata_role_.compare_exchange_strong(expected_role, MetadataRole::kPreparing);
        }
        leader_elector_->SetCampaignEnabled(false);
    } catch (const std::exception &error) {
        metadata_read_generation_.store(0);
        KVCM_LOG_WARN("metadata role refresh failed: %s", error.what());
    } catch (...) {
        metadata_read_generation_.store(0);
        KVCM_LOG_WARN("metadata role refresh failed");
    }
}

bool Server::ValidateReplicationStream(const MetadataReplicationOrigin &origin, bool existing_stream) const {
    const auto authority = std::atomic_load(&metadata_authority_);
    const auto role = metadata_role_.load();
    const auto now = leader_elector_->GetLeaseClockTimeUs();
    return now >= 0 && !stop_.load() && role != MetadataRole::kPromoting && role != MetadataRole::kServing &&
           role != MetadataRole::kNeedsRecovery && authority && authority->source_id == origin.source_id &&
           authority->history_id == origin.history_id && authority->epoch == origin.leader_epoch &&
           (existing_stream || !authority->stream_only) && now < authority->deadline_us;
}

bool Server::ValidateMetadataHandoff(const MetadataReplicationOrigin &origin) {
    if (metadata_role_.load() != MetadataRole::kHotStandby || !metadata_campaign_eligible_.load() ||
        !ValidateReplicationStream(origin)) {
        return false;
    }
    const auto &key = replication_lock_key_;
    std::string owner, payload, standby;
    uint64_t epoch = 0;
    return !key.empty() && ReadMetadataReady(true, owner, epoch, payload, nullptr, &standby) == EC_OK &&
           IsSelectedCopy(origin, standby, false) && owner == origin.source_id && epoch == origin.leader_epoch &&
           payload == origin.history_id + "\n" + origin.baseline_id &&
           metadata_role_.load() == MetadataRole::kHotStandby && metadata_campaign_eligible_.load() &&
           ValidateReplicationStream(origin);
}

bool Server::IsHotActivationHistoryCompatible(const MetadataReplicationOrigin &origin,
                                              const std::string &owner,
                                              uint64_t previous_epoch,
                                              const std::string &payload,
                                              uint64_t current_epoch) const {
    if (metadata_ever_served_.load() || previous_epoch == 0 || previous_epoch >= current_epoch) {
        return false;
    }
    if (owner == origin.source_id && previous_epoch == origin.leader_epoch &&
        payload == origin.history_id + "\n" + origin.baseline_id) {
        return true;
    }
    const auto separator = payload.find('\n');
    return !metadata_ever_served_.load() && owner == leader_elector_->GetSelfNodeID() &&
           separator != std::string::npos && separator > 0 &&
           payload.substr(separator + 1) == config_.MetaReplicationBaselineId();
}

ErrorCode Server::GetReadyMetadataNode(NodeEndpointInfo &node_info) {
    std::string owner, payload;
    uint64_t epoch = 0;
    auto ec = ReadMetadataReady(true, owner, epoch, payload);
    if (ec != EC_OK) {
        return ec;
    }
    ec = leader_elector_->GetNodeInfo(owner, node_info);
    return ec;
}

bool Server::PromoteMetadataPrimary() {
    const auto term = leader_elector_->CurrentTerm();
    const auto epoch = leader_elector_->CurrentLeaseEpoch();
    const auto previous_role = metadata_role_.exchange(MetadataRole::kPromoting);
    metadata_recovery_attempt_active_.store(false);
    const bool hot = metadata_bound_source_.load() || previous_role == MetadataRole::kHotStandby;
    leader_elector_->SetCampaignEnabled(false);
    cache_manager_->SuspendEventCleanupCallbacks(true);
    auto fail = [this] {
        metadata_role_.store(MetadataRole::kNeedsRecovery);
        return false;
    };
    if (epoch == 0 || stop_.load()) {
        return fail();
    }
    metadata_replication_->FreezeReceiver();
    CoordinationBackend::ReplicaActivation activation;
    activation.slot = config_.MetaReplicationLocalSlot().value_or(0);
    std::vector<std::string> retired;
    if (hot) {
        const auto adopted = std::atomic_load(&metadata_adopted_replica_);
        std::vector<MetadataReplicationOrigin> origins;
        if (adopted) {
            if (metadata_ever_served_.load()) {
                return fail();
            }
            origins = adopted->origins;
        } else if (metadata_replica_store_->GetHotOrigins(origins) != EC_OK) {
            return fail();
        }
        std::string last_owner, last_payload, standby;
        uint64_t last_epoch = 0;
        CoordinationBackend::ReplicaReady roster;
        if (origins.empty() ||
            ReadMetadataReady(false, last_owner, last_epoch, last_payload, nullptr, &standby, &roster,
                              metadata_local_recovered_.load()) != EC_OK ||
            !leader_elector_->AdvancePromotion(epoch)) {
            return fail();
        }
        // A replacement may have completed after the last campaign check.
        const bool fallback = last_epoch < epoch && MatchesReplicaFallback(origins, roster, adopted.get());
        if (!adopted && !metadata_local_recovered_.load() &&
            (metadata_frozen_fallback_.load() || !metadata_replication_->HasHealthyReceiverStreams(origins)) &&
            !(fallback && CanRetainMetadataReplica(origins))) {
            return fail();
        }
        if (!fallback &&
            (!IsHotActivationHistoryCompatible(origins.front(), last_owner, last_epoch, last_payload, epoch) ||
             (last_owner != leader_elector_->GetSelfNodeID() &&
              !std::all_of(origins.begin(), origins.end(), [&](const auto &copy) {
                  return IsSelectedCopy(copy, standby, metadata_local_recovered_.load());
              })))) {
            metadata_retry_adopted_.store(false);
            return fail();
        }
        if (config_.MetaReplicationMulti()) {
            const auto &member = roster.members[activation.slot];
            activation.previous_epoch = last_epoch;
            if (fallback) {
                const auto &previous = roster.fallback->members[activation.slot];
                activation.copy_id = previous.copy_id;
                activation.member_revision = previous.revision;
                // Redis compares the frozen roster. Nacos carries the progress of the promoted copy.
                activation.barrier = coordination_backend_->SupportsDegradedTakeover()
                                         ? (adopted ? adopted->activation.barrier : ReplicaMemoryBarrier(origins))
                                         : roster.fallback->barrier;
                activation.use_fallback = true;
            } else if (adopted && last_owner == leader_elector_->GetSelfNodeID() &&
                       activation.slot == roster.primary_slot && !roster.handoff) {
                // Ready may have committed before its reply was lost. The roster is already empty.
                activation.copy_id = last_owner;
                activation.recovered_owner = last_owner;
            } else {
                if (standby.empty() || standby != origins.front().local_copy_id ||
                    (roster.handoff && roster.handoff->slot != activation.slot)) {
                    return fail();
                }
                activation.copy_id = standby;
                activation.member_revision = member.revision;
                if (metadata_local_recovered_.load()) {
                    activation.recovered_owner = activation.slot == roster.primary_slot ? roster.owner : member.owner;
                } else {
                    activation.barrier = adopted ? adopted->activation.barrier : ReplicaMemoryBarrier(origins);
                }
            }
            if (roster.handoff) {
                if (activation.barrier.empty() || activation.barrier != roster.handoff->barrier) {
                    return fail();
                }
                activation.handoff_id = roster.handoff->id;
            }
        }
        RegistryManager::ReplicaActivation catalog;
        const auto activated = registry_manager_->ActivateReplica(term, nullptr, &retired, false, &catalog);
        metadata_replica_store_->ReleaseMissingDeletes(catalog.MissingDeletes());
        if (adopted) {
            catalog.Commit();
        } else {
            // A failed promotion can restore the stream registration, never its read permission.
            auto excluded = retired;
            origins.erase(std::remove_if(origins.begin(), origins.end(), [&](const auto &origin) {
                              if (registry_manager_->GetRemovingInstanceInfo(origin.instance_id)) {
                                  excluded.push_back(origin.instance_id);
                                  return true;
                              }
                              return std::find(retired.begin(), retired.end(), origin.instance_id) != retired.end();
                          }),
                          origins.end());
            if (!excluded.empty()) {
                metadata_replica_store_->DisableRetiredReads(excluded);
            }
        }
        if (activated != EC_OK || !leader_elector_->AdvancePromotion(epoch)) {
            return fail();
        }
        if (adopted) {
            const auto validation = cache_manager_->ValidateHotReplica(origins, true);
            if (validation != EC_OK) {
                if (validation == EC_MISMATCH || validation == EC_CONFIG_ERROR) {
                    metadata_retry_adopted_.store(false);
                }
                return fail();
            }
        } else {
            auto identity = std::make_shared<const AdoptedReplica>(AdoptedReplica{origins, activation});
            bool fully_adopted = false;
            const auto adoption =
                cache_manager_->AdoptHotReplica(*metadata_replica_store_, origins, &fully_adopted, retired);
            if (fully_adopted) {
                catalog.Commit();
                std::atomic_store(&metadata_adopted_replica_, std::move(identity));
                metadata_retry_adopted_.store(adoption != EC_MISMATCH && adoption != EC_CONFIG_ERROR);
            }
            if (adoption != EC_OK) {
                return fail();
            }
        }
    } else {
        // Only the first explicit empty baseline may initialize a cold process.
        StartupConfig startup;
        bool resume = false;
        if (!CheckMetadataBootstrap(startup, resume) ||
            (startup.bootstrap_instance() && registry_manager_->PreflightReplicaStorage(startup) != EC_OK) ||
            AuthorizeReplicationBootstrap(leader_elector_->GetSelfNodeID(), epoch) != EC_OK) {
            return fail();
        }
        const auto *instance = startup.bootstrap_instance();
        if (!leader_elector_->AdvancePromotion(epoch) ||
            registry_manager_->ActivateReplica(term, instance ? &startup : nullptr, nullptr, resume) != EC_OK ||
            !leader_elector_->AdvancePromotion(epoch)) {
            return fail();
        }
        if (instance) {
            RequestContext context("metadata-bootstrap");
            if (registry_manager_->RegisterInstance(&context,
                                                    instance->instance_group_name(),
                                                    instance->instance_id(),
                                                    instance->block_size(),
                                                    instance->location_spec_infos(),
                                                    instance->model_deployment(),
                                                    instance->location_spec_groups(),
                                                    instance->default_query_type()) != EC_OK) {
                return fail();
            }
        }
        if (!leader_elector_->AdvancePromotion(epoch) || cache_manager_->DoRecoverOnce() != EC_OK) {
            return fail();
        }
    }
    if (!leader_elector_->AdvancePromotion(epoch) || !StartMetadataReplication() ||
        !leader_elector_->AdvancePromotion(epoch) || cache_manager_->ResumePrimaryCallbacks() != EC_OK) {
        return fail();
    }
    const auto &key = replication_lock_key_;
    const auto owner = leader_elector_->GetSelfNodeID();
    const auto payload = metadata_history_id_ + "\n" + config_.MetaReplicationBaselineId();
    if (restart_lease_file_.IsOpen() && !restart_lease_file_.Write(key, owner, epoch)) {
        KVCM_LOG_WARN("could not record metadata lease for crash restart");
    }
    if (!leader_elector_->AdvancePromotion(epoch)) {
        return fail();
    }
    auto published = config_.MetaReplicationMulti()
                         ? coordination_backend_->PublishReplicaReady(key, owner, epoch, payload,
                                                                      config_.MetaReplicationBaselineId(),
                                                                      config_.MetaReplicationTopologyId(), activation)
                         : coordination_backend_->PublishEpochReady(key, owner, epoch, payload);
    if (published == EC_TIMEOUT || published == EC_IO_ERROR) {
        std::string observed_owner, observed_payload;
        uint64_t observed_epoch = 0;
        if (ReadMetadataReady(true, observed_owner, observed_epoch, observed_payload) == EC_OK &&
            observed_owner == owner && observed_epoch == epoch && observed_payload == payload) {
            published = EC_OK;
        }
    }
    if (published == EC_OK) {
        if (!leader_elector_->AdvancePromotion(epoch)) {
            return fail();
        }
        cache_manager_->meta_indexer_manager()->RecordReplicationRecoveryOrigins();
        // In multi-standby mode the roster monitor waits for all inherited copies to be replaced.
        if (!config_.MetaReplicationMulti() && !retired.empty() &&
            registry_manager_->FinishReplicaRetirements(term, retired) != EC_OK) {
            return fail();
        }
    }
    if (published != EC_OK || !leader_elector_->RunIfCurrentPromotionValid([this, &term] {
            metadata_background_paused_->store(false, std::memory_order_release);
            meta_impl_->PauseLeaderOnlyAdmission(false);
            admin_impl_->PauseLeaderOnlyAdmission(false);
            meta_impl_->EnableLeaderOnlyRequests(term);
            admin_impl_->EnableLeaderOnlyRequests(term);
            if (optimizer_event_service_) {
                optimizer_event_service_->EnableSubscriptions();
            }
            metadata_role_.store(MetadataRole::kServing);
        })) {
        return fail();
    }
    return true;
}

ErrorCode Server::HandoffMetadataPrimary(std::string &message) {
    using Clock = std::chrono::steady_clock;
    std::unique_lock handoff_lock(metadata_handoff_mutex_, std::try_to_lock);
    if (!handoff_lock.owns_lock()) {
        message = "Metadata handoff already in progress";
        return EC_EXIST;
    }
    const auto epoch = leader_elector_->ReadyEpoch();
    if (stop_.load() || epoch == 0) {
        message = "Server is not the ready metadata leader";
        return EC_SERVICE_NOT_LEADER;
    }

    const auto deadline = Clock::now() + std::chrono::milliseconds(config_.MetaHandoffTimeoutMs());
    auto still_leader = [&] { return !stop_.load() && leader_elector_->ReadyEpoch() == epoch; };
    auto wait_until = [&](const auto &ready) {
        while (Clock::now() < deadline && still_leader()) {
            if (ready()) {
                return true;
            }
            std::this_thread::sleep_until(std::min(deadline, Clock::now() + std::chrono::milliseconds(10)));
        }
        return false;
    };

    const auto indexer_manager = cache_manager_->meta_indexer_manager();
    std::unique_lock background_lock(metadata_background_mutex_, std::defer_lock);
    // Release the snapshot before allowing the recovery thread to retire its indexers.
    decltype(indexer_manager->GetIndexers()) indexers;
    MetadataReplicationController::HandoffTarget target;
    bool target_captured = false;
    bool release_started = false;
    bool may_reopen = true;
    const bool multi = config_.MetaReplicationMulti();
    const auto owner = leader_elector_->GetSelfNodeID();
    CoordinationBackend::ReplicaReady roster;
    if (multi) {
        const auto ec = coordination_backend_->GetReplicaReady(replication_lock_key_, true, roster);
        if (ec != EC_OK || roster.owner != owner || roster.epoch != epoch || roster.handoff ||
            roster.topology != config_.MetaReplicationTopologyId()) {
            message = "No matching multi-replica Ready record or a handoff is already pinned";
            return EC_MISMATCH;
        }
    }
    const auto candidates = HandoffCandidates(roster, config_.MetaReplicationMembers().size());
    if (multi && candidates.empty()) {
        message = "No registered metadata standby";
        return EC_NOENT;
    }
    meta_impl_->PauseLeaderOnlyAdmission(true);
    admin_impl_->PauseLeaderOnlyAdmission(true);
    const char *pending = "active leader requests";
    ErrorCode result = EC_TIMEOUT;
    try {
        // Let callbacks that already took a session or task finish under the current epoch.
        if (meta_impl_->DrainLeaderOnlyRequestsUntil(deadline) && admin_impl_->DrainLeaderOnlyRequestsUntil(deadline) &&
            wait_until([&] { return background_lock.try_lock(); }) && wait_until([&] {
                pending = "active background tasks";
                return cache_manager_->SetPrimaryTasksPaused(true);
            }) &&
            still_leader() && Clock::now() < deadline) {
            metadata_background_paused_->store(true, std::memory_order_release);
            indexers = indexer_manager->GetIndexers();
            for (const auto &[_, indexer] : indexers) {
                indexer->SetMutationsPaused(true);
            }
            pending = "metadata mutations and encoding";
            const bool drained = !indexers.empty() && wait_until([&] {
                return std::all_of(indexers.begin(), indexers.end(), [](const auto &entry) {
                    return entry.second->MutationsDrained() && entry.second->ReplicationEncodingDrained();
                });
            });
            if (drained) {
                pending = "standby memory progress";
                ErrorCode capture = EC_NOENT;
                if (wait_until([&] {
                        if (!multi) {
                            capture = metadata_replication_->CaptureHandoffTarget(epoch, target);
                            return capture != EC_NOENT;
                        }
                        const auto snapshot = metadata_replication_->GetSnapshot();
                        for (const auto slot : candidates) {
                            const auto &member = roster.members[slot];
                            const auto ready_streams =
                                std::count_if(snapshot.begin(), snapshot.end(), [&](const auto &stream) {
                                    return stream.peer_slot == slot && indexers.count(stream.instance_id) &&
                                           stream.peer_owner == member.owner && stream.copy_id == member.copy_id &&
                                           stream.confirmed && stream.state == MetadataReplicationState::kStreaming &&
                                           stream.memory == stream.published;
                                });
                            if (static_cast<size_t>(ready_streams) != indexers.size()) {
                                continue;
                            }
                            capture = metadata_replication_->CaptureHandoffTarget(epoch, target, slot);
                            if (capture == EC_OK && target.PeerOwner() == member.owner &&
                                target.ReplicaCopyId() == member.copy_id) {
                                return true;
                            }
                            if (capture == EC_OK) {
                                metadata_replication_->CancelHandoffTarget(target);
                            }
                        }
                        return false;
                    }) &&
                    capture == EC_OK) {
                    target_captured = true;
                    ErrorCode applied = EC_NOENT;
                    if (wait_until([&] {
                            applied = metadata_replication_->CheckHandoffTarget(target);
                            return applied != EC_NOENT;
                        }) &&
                        applied == EC_OK && Clock::now() < deadline) {
                        bool approved = true;
                        if (multi) {
                            const auto slot = *target.PeerSlot();
                            CoordinationBackend::ReplicaHandoff pin{
                                slot, StringUtil::GenerateRandomString(32),
                                EncodeHandoffPositions(target.PublishedPositions()), config_.MetaHandoffTimeoutMs()};
                            // 未确认 Redis 写入时，不允许恢复写入口：迟到的 pin 可能仍然生效。
                            may_reopen = false;
                            result = coordination_backend_->PinReplicaHandoff(replication_lock_key_, owner, epoch,
                                                                                roster.topology, roster.handoff_version,
                                                                                pin, roster.members[slot]);
                            approved = result == EC_OK && still_leader() && Clock::now() < deadline &&
                                       metadata_replication_->CheckHandoffTarget(target) == EC_OK;
                            if (!approved && result == EC_OK && still_leader()) {
                                may_reopen = coordination_backend_->CancelReplicaHandoff(
                                                 replication_lock_key_, owner, epoch, roster.topology, pin.id) == EC_OK;
                                result = EC_MISMATCH;
                            } else if (!approved && (result == EC_BADARGS || result == EC_MISMATCH)) {
                                // 明确拒绝且未发现已生效的 pin，才允许恢复原主。
                                CoordinationBackend::ReplicaReady latest;
                                may_reopen = coordination_backend_->GetReplicaReady(replication_lock_key_, true, latest) == EC_OK &&
                                             latest.owner == owner && latest.epoch == epoch && !latest.handoff;
                            }
                        }
                        if (approved) {
                            release_started = true;
                            LeadershipMetrics::ReleaseScope release(leadership_metrics_->manual);
                            result = leader_elector_->HandoffRelease(epoch);
                        }
                    }
                }
            }
        }
    } catch (const std::exception &error) {
        KVCM_LOG_ERROR("metadata handoff failed: %s", error.what());
        result = EC_ERROR;
    }
    if (target_captured) {
        metadata_replication_->CancelHandoffTarget(target);
    }
    if (!release_started && !may_reopen && still_leader()) {
        // An ambiguous pin cannot be retried as a normal write. Stop renewing so peers can take over.
        release_started = true;
        LeadershipMetrics::ReleaseScope release(leadership_metrics_->manual);
        leader_elector_->HandoffRelease(epoch);
        result = EC_IO_ERROR;
    }

    const bool reopened = !release_started && may_reopen && leader_elector_->RunIfServingEpoch(epoch, [&] {
        if (stop_.load()) {
            return;
        }
        for (const auto &[_, indexer] : indexers) {
            indexer->SetMutationsPaused(false);
        }
        metadata_background_paused_->store(false, std::memory_order_release);
        meta_impl_->PauseLeaderOnlyAdmission(false);
        admin_impl_->PauseLeaderOnlyAdmission(false);
    });
    if (background_lock.owns_lock() && (release_started || reopened || !still_leader())) {
        // On rollback the original epoch is valid again. After demotion queued
        // tasks still carry the old epoch and must go through cancellation.
        cache_manager_->SetPrimaryTasksPaused(false);
    }
    if (release_started) {
        message = result == EC_OK ? "Metadata leadership released after standby caught up"
                                  : "Metadata leadership release was not confirmed; check the current Ready leader";
        if (result == EC_OK) {
            return EC_OK;
        }
        return result == EC_SERVICE_NOT_LEADER || result == EC_NOENT || result == EC_MISMATCH ? EC_SERVICE_NOT_LEADER
                                                                                              : EC_IO_ERROR;
    }
    if (!reopened || stop_.load()) {
        message = may_reopen ? "Metadata leadership changed during handoff"
                             : "Metadata handoff state is unconfirmed; writes remain paused";
        return EC_SERVICE_NOT_LEADER;
    }
    message = result == EC_TIMEOUT ? std::string("Metadata handoff did not complete while waiting for ") + pending
                                   : "Metadata handoff failed before releasing leadership";
    return result;
}

void Server::ReleaseRestartedMetadataLease(const std::string &lock_key) {
    std::string key, owner;
    uint64_t epoch = 0;
    if (!restart_lease_file_.Read(key, owner, epoch) || owner == leader_elector_->GetSelfNodeID()) {
        return;
    }
    if (key != lock_key) {
        return;
    }
    const auto released = coordination_backend_->ReleaseRestartedEpochLease(key, owner, epoch);
    if (released == EC_OK) {
        const auto now = leader_elector_->GetLeaseClockTimeUs();
        if (now >= 0) {
            // Give the hot standby a few election cycles before a recovered local baseline can compete.
            const auto poll_ms = std::clamp<int64_t>(config_.GetLeaderElectorLoopIntervalMs(), 1, 1000);
            restart_campaign_after_us_.store(now + 3 * poll_ms * 1000);
        }
        KVCM_LOG_INFO("released previous metadata lease after local process restart, epoch=%" PRIu64, epoch);
    } else if (released != EC_NOENT && released != EC_MISMATCH) {
        KVCM_LOG_WARN("could not release previous metadata lease after local process restart, ec=%d", released);
    }
}

} // namespace kv_cache_manager
