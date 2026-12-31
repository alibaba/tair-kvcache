#include "src/master/meta/metadata_replica_store.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <shared_mutex>
#include <thread>

#include "src/master/common/logger.h"
#include "src/master/common/standard_uri.h"
#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/meta/common.h"
#include "src/master/meta/meta_local_backend.h"
#include "src/master/meta/query_executor.h"
#include "src/master/meta/utils.h"

namespace kv_cache_manager {
namespace {
constexpr size_t kMaxReplayWorkers = 8;
constexpr size_t kReplayRecordsPerCall = 65536;

// One consumer owns an inbox lease. Schedule only its distinct lanes, retaining
// the exact arrival order of every lane, even for interleaved or overlapping RPCs.
class RecoveryLaneReplay {
public:
    RecoveryLaneReplay(size_t lanes, size_t workers) : by_lane_(lanes), workers_(workers) {}

    template <typename Apply>
    ErrorCode Run(MetadataRecoveryInbox::ReplayGroup &group, size_t &processed, const Apply &apply) {
        for (const auto lane : active_) {
            by_lane_[lane].clear();
        }
        active_.clear();
        for (size_t i = 0; i < group.batches.size(); ++i) {
            const auto &batch = group.batches[i];
            if (batch.lane_id >= by_lane_.size() || batch.mutations.empty()) {
                return EC_CORRUPTION;
            }
            auto &indices = by_lane_[batch.lane_id];
            if (indices.empty()) {
                active_.push_back(batch.lane_id);
            }
            indices.push_back(i);
            processed += batch.mutations.size();
        }
        if (active_.empty()) {
            return EC_CORRUPTION;
        }

        std::atomic<ErrorCode> failure{EC_OK};
        const auto replay = [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i) {
                for (const auto index : by_lane_[active_[i]]) {
                    if (failure.load() != EC_OK) {
                        return;
                    }
                    ErrorCode ec = EC_ERROR;
                    try {
                        ec = apply(group.batches[index]);
                    } catch (...) {
                        ec = EC_ERROR;
                    }
                    if (ec != EC_OK) {
                        auto expected = EC_OK;
                        failure.compare_exchange_strong(expected, ec);
                        return;
                    }
                }
            }
        };
        if (active_.size() == 1) {
            replay(0, 1);
        } else {
            // Lazily create one pool per CompleteRecovery, never one per batch.
            if (!executor_) {
                executor_ = std::make_unique<QueryExecutor>(workers_, 2, 1, workers_);
            }
            if (!executor_->ParallelFor(active_.size(), replay)) {
                return EC_ERROR;
            }
        }
        return failure.load();
    }

private:
    std::vector<std::vector<size_t>> by_lane_;
    std::vector<uint32_t> active_;
    const size_t workers_;
    std::unique_ptr<QueryExecutor> executor_;
};

bool SameOrigin(const MetadataReplicationOrigin &a, const MetadataReplicationOrigin &b) {
    return a.group_id == b.group_id && a.source_id == b.source_id && a.history_id == b.history_id &&
           a.instance_id == b.instance_id && a.instance_generation == b.instance_generation &&
           a.baseline_id == b.baseline_id && a.leader_epoch == b.leader_epoch && a.lane_count == b.lane_count &&
           a.hash_version == b.hash_version && a.registration_fingerprint == b.registration_fingerprint;
}

using Usage = std::array<uint64_t, static_cast<size_t>(DataStorageType::COUNT)>;
void AdjustLocationUsage(const CacheLocationConstPtr &location, Usage &usage, bool remove) {
    if (!location) {
        return;
    }
    const auto index = ToIndex(ToBaseType(location->type()));
    if (index >= usage.size()) {
        return;
    }
    uint64_t bytes = 0;
    if (!location->GetValidatedTotalSize(bytes)) {
        std::string scratch;
        for (size_t i = 0; i < location->SpecCount(); ++i) {
            uint64_t size = 0;
            if (!location->TryGetSpecSize(i, size)) {
                size = 0;
                StandardUri::ExtractValidParamAs<uint64_t>(location->SpecUriView(i, scratch), "size", size);
            }
            bytes += size;
        }
    }
    if (remove) {
        usage[index] -= bytes;
    } else {
        usage[index] += bytes;
    }
}
} // namespace

struct MetadataReplicaStore::Impl {
    struct Lane {
        std::mutex mutex;
        // After a stalled writer exhausts the wait, skip further waits until a
        // successful admission shows this lane is draining again.
        bool queue_wait_timed_out = false;
        std::atomic<uint64_t> memory{0};
        std::atomic<uint64_t> durable{0};
        uint64_t key_count = 0;
        uint64_t location_count = 0;
        Usage usage{};

        std::shared_ptr<Lane> CopyCounts() const {
            auto copy = std::make_shared<Lane>();
            copy->key_count = key_count;
            copy->location_count = location_count;
            copy->usage = usage;
            return copy;
        }
    };
    struct Backup {
        std::atomic<MetadataBackupQuality> quality{MetadataBackupQuality::kHealthy};
        std::atomic<uint64_t> dropped{0};
        std::atomic<uint64_t> failed{0};

        void Drop() {
            ++dropped;
            auto expected = MetadataBackupQuality::kHealthy;
            quality.compare_exchange_strong(expected, MetadataBackupQuality::kGap);
        }
    };
    struct Instance {
        MetadataReplicationOrigin origin;
        std::shared_ptr<MetaStorageBackendConfig> config;
        std::unique_ptr<MetaLocalBackend> local;
        std::unique_ptr<MetaRocksBackend> rocks;
        std::vector<std::shared_ptr<Lane>> lanes;
        std::shared_ptr<Backup> backup = std::make_shared<Backup>();
        mutable std::shared_mutex lifecycle;
        std::atomic<bool> failed{false};
        std::atomic<bool> admission_closed{false};
        std::atomic<bool> reads_retired{false};
        bool preserve_disk = false;
        bool taken = false;
        std::string recovery_token;
        std::vector<uint64_t> recovery_start;
        std::shared_ptr<MetadataRecoveryInbox> inbox;
        std::mutex recovery_operation;
        std::function<void(uint32_t)> before_replay_batch_for_testing;
        std::atomic<bool> recovering{false};
        std::atomic<bool> baseline_loaded{false};
        std::atomic<uint64_t> scanned_keys{0};
    };

    using Instances = std::map<std::string, std::shared_ptr<Instance>>;

    explicit Impl(Options value) : options(std::move(value)) {
        replica_config->SetStorageUri(options.storage_uri);
        replica_config->SetMemoryPrimary(true);
        const auto uri = StandardUri::FromUri(options.storage_uri);
        if (uri.HasParam("replica_sync_recovery")) {
            const auto value = uri.GetParam("replica_sync_recovery");
            sync_recovery = value == "true" || value == "1";
            invalid_sync_option = !sync_recovery && value != "false" && value != "0";
        }
        if (uri.HasParam("replica_queue_wait_ms")) {
            // GetParamAs leaves its output unchanged on malformed or overflowing input.
            replica_queue_wait_ms = std::numeric_limits<uint32_t>::max();
            uri.GetParamAs("replica_queue_wait_ms", replica_queue_wait_ms);
        }
    }
    std::shared_ptr<Instance> Find(const std::string &id, bool for_removal = false) const {
        std::lock_guard lock(mutex);
        const auto &copies = for_removal && deleting.count(id) ? deleting : instances;
        const auto it = copies.find(id);
        return stopped || it == copies.end() ? nullptr : it->second;
    }
    std::optional<ErrorCode> CheckOpen(const MetadataReplicationOrigin &origin) const {
        std::shared_ptr<Instance> instance;
        {
            std::lock_guard lock(mutex);
            if (stopped) {
                return EC_ERROR;
            }
            if (retiring.count(origin.instance_id) || deleting.count(origin.instance_id)) {
                return EC_MISMATCH;
            }
            const auto found = instances.find(origin.instance_id);
            if (found == instances.end()) {
                if (!parked.empty() || closing_writers.count(origin.instance_id)) {
                    return EC_MISMATCH;
                }
                return instances.size() + deleting.size() >= options.max_instances
                           ? std::optional<ErrorCode>(EC_OUT_OF_LIMIT)
                           : std::nullopt;
            }
            instance = found->second;
        }
        std::shared_lock lifecycle(instance->lifecycle);
        std::lock_guard lock(mutex);
        const auto found = instances.find(origin.instance_id);
        if (stopped) {
            return EC_ERROR;
        }
        if (found == instances.end() || found->second != instance) {
            return EC_MISMATCH;
        }
        return !instance->recovering.load() && !instance->failed.load() && !instance->admission_closed.load() &&
                       !instance->taken && SameOrigin(instance->origin, origin)
                   ? EC_OK
                   : EC_MISMATCH;
    }
    static void ReleaseRetired(Instance &instance) {
        // A stats reader may still hold a reference. Take ownership explicitly
        // and destroy both backends after releasing the locks.
        std::unique_ptr<MetaRocksBackend> rocks;
        std::unique_ptr<MetaLocalBackend> local;
        {
            std::lock_guard operation(instance.recovery_operation);
            std::unique_lock lifecycle(instance.lifecycle);
            rocks = std::move(instance.rocks);
            local = std::move(instance.local);
        }
    }

    // Called with mutex held. An earlier rebind may already have isolated this copy.
    bool RetireCopy(Instances &active, const std::string &id) {
        auto &copies = deleting.count(id) ? deleting : active;
        auto entry = copies.find(id);
        if (entry == copies.end()) {
            return false;
        }
        entry->second->admission_closed.store(true);
        retiring.insert(copies.extract(entry));
        return true;
    }
    // Called with open_mutex held. Fence new work before joining any ongoing baseline load.
    void ResetInstances() {
        Instances retired;
        {
            std::lock_guard lock(mutex);
            retired.swap(instances);
            if (parked.empty()) {
                retired.merge(deleting);
            }
        }
        for (const auto &[id, instance] : retired) {
            instance->admission_closed.store(true);
            instance->failed.store(true);
            if (instance->inbox) {
                instance->inbox->Cancel();
            }
        }
        for (const auto &[id, instance] : retired) {
            ReleaseRetired(*instance);
        }
    }

    // Hold the path until Close has joined all writers. A cancelled load can return
    // the parked Local to service while the cleanup worker still owns the old DB.
    bool DetachParkedWriter(const std::string &id, const std::function<bool()> &cancelled) {
        std::unique_lock lock(mutex);
        const auto it = parked.find(id);
        if (it != parked.end() && it->second->rocks && !stopped) {
            auto &old = *it->second;
            // Outstanding jobs retain their original progress and backup callbacks.
            // They must not publish durable positions into the memory-only copy.
            auto backup = std::make_shared<Backup>();
            backup->quality.store(MetadataBackupQuality::kUnavailable);
            backup->dropped.store(old.backup->dropped.load());
            backup->failed.store(old.backup->failed.load());
            std::vector<std::shared_ptr<Lane>> lanes;
            lanes.reserve(old.lanes.size());
            for (const auto &lane : old.lanes) {
                auto copy = lane->CopyCounts();
                copy->memory.store(lane->memory.load());
                lanes.push_back(std::move(copy));
            }
            if (!cleanup.joinable()) {
                cleanup = std::thread(&Impl::DrainRetired, this);
            }
            if (!closing_writers.try_emplace(id, std::move(old.rocks)).second) {
                return false;
            }
            old.backup.swap(backup);
            old.lanes.swap(lanes);
            cleanup_ready.notify_one();
        }
        while (!stopped && closing_writers.count(id)) {
            lock.unlock();
            if (cancelled()) {
                return false;
            }
            lock.lock();
            // The external cancellation callback has no condition variable.
            writer_closed.wait_for(lock, std::chrono::milliseconds(20), [&] {
                return stopped || !closing_writers.count(id);
            });
        }
        return !stopped;
    }

    // Only this worker waits for retired RocksDB writers. Keep the name reserved
    // until the database has released its directory, even across role changes.
    void DrainRetired() {
        std::unique_lock lock(mutex);
        for (;;) {
            cleanup_ready.wait(lock, [&] { return stopped || !retiring.empty() || !closing_writers.empty(); });
            if (!closing_writers.empty()) {
                auto entry = closing_writers.begin();
                auto writer = std::move(entry->second);
                lock.unlock();
                writer.reset();
                lock.lock();
                closing_writers.erase(entry);
                writer_closed.notify_all();
                continue;
            }
            if (retiring.empty()) {
                return;
            }
            auto entry = retiring.begin();
            auto instance = std::move(entry->second);
            const bool clear_disk = !instance || !instance->preserve_disk;
            lock.unlock();
            if (instance) {
                ReleaseRetired(*instance);
                instance.reset();
            }
            // A cold takeover may only have a disk copy. New registrations
            // recheck their own target even if this cleanup failed or crashed.
            const auto ec = clear_disk ? MetaRocksBackend::ClearRetiredInstance(entry->first, replica_config) : EC_OK;
            if (ec != EC_OK) {
                KVCM_LOG_WARN("failed to clear retired replica [%s], ec[%d]", entry->first.c_str(), ec);
            }
            lock.lock();
            retiring.erase(entry);
        }
    }

    Options options;
    const std::shared_ptr<MetaStorageBackendConfig> replica_config =
        std::make_shared<MetaStorageBackendConfig>("rocksdb");
    bool sync_recovery = false;
    bool invalid_sync_option = false;
    uint32_t replica_queue_wait_ms = 0;
    mutable std::mutex mutex;
    std::mutex open_mutex;
    bool stopped = false;
    Instances instances;
    Instances parked;
    // Unlike retiring, these stores still contain the evidence needed to finish RemoveInstance.
    Instances deleting;
    Instances retiring;
    std::map<std::string, std::unique_ptr<MetaRocksBackend>> closing_writers;
    std::condition_variable writer_closed;
    std::condition_variable cleanup_ready;
    std::thread cleanup;
};

MetadataReplicaStore::MetadataReplicaStore(Options options) : impl_(std::make_unique<Impl>(std::move(options))) {}
MetadataReplicaStore::~MetadataReplicaStore() { Stop(); }

ErrorCode MetadataReplicaStore::OpenInstance(const MetadataReplicationOrigin &origin,
                                             const std::function<bool()> &admitted) noexcept {
    try {
        if (origin.instance_id.empty() || origin.instance_generation.empty() || origin.group_id.empty() ||
            origin.baseline_id.empty() || origin.source_id.empty() || origin.history_id.empty() ||
            origin.leader_epoch == 0 || origin.lane_count == 0 || origin.lane_count > 2048 ||
            origin.hash_version != 1 || impl_->invalid_sync_option || impl_->replica_queue_wait_ms > MetaRocksBackend::kMaxReplicaQueueWaitMs) {
            return EC_BADARGS;
        }
        if (const auto existing = impl_->CheckOpen(origin)) {
            return *existing;
        }
        std::lock_guard opening(impl_->open_mutex);
        if (admitted && !admitted()) {
            return EC_MISMATCH;
        }
        if (const auto existing = impl_->CheckOpen(origin)) {
            return *existing;
        }
        auto uri = StandardUri::FromUri(impl_->options.storage_uri);
        if (!uri.Valid() || uri.GetProtocol() != "rocksdb") {
            return EC_BADARGS;
        }
        uri.SetParam("async_queue_count", std::to_string(origin.lane_count));
        uri.SetParam("rocksdb_async", "true");
        auto config = std::make_shared<MetaStorageBackendConfig>("rocksdb");
        config->SetStorageUri(uri.ToUriString());
        config->SetMemoryPrimary(true);
        auto instance = std::make_shared<Impl::Instance>();
        instance->origin = origin;
        instance->config = config;
        for (size_t i = 0; i < origin.lane_count; ++i) {
            instance->lanes.push_back(std::make_shared<Impl::Lane>());
        }
        instance->local = std::make_unique<MetaLocalBackend>();
        auto ec = instance->local->Init(origin.instance_id, config);
        if (ec == EC_OK) {
            ec = instance->local->Open();
        }
        if (ec != EC_OK) {
            return ec;
        }
        instance->rocks = std::make_unique<MetaRocksBackend>();
        ec = instance->rocks->Init(origin.instance_id, config);
        if (ec == EC_OK) {
            ec = instance->rocks->Open();
        }
        if (ec == EC_OK) {
            ec = instance->rocks->InitializeReplication(origin.history_id);
            // A previous disk history is not a valid empty Local baseline.
            if (ec == EC_MISMATCH) {
                return ec;
            }
        }
        if (ec != EC_OK) {
            instance->backup->quality.store(MetadataBackupQuality::kUnavailable);
            instance->rocks.reset();
        }
        {
            std::lock_guard lock(impl_->mutex);
            if (impl_->stopped || (admitted && !admitted())) {
                return EC_ERROR;
            }
            impl_->instances.emplace(origin.instance_id, std::move(instance));
        }
        return EC_OK;
    } catch (...) {
        return EC_ERROR;
    }
}

void MetadataReplicaStore::ConfirmInitialOrigin(const MetadataReplicationOrigin &origin) noexcept {
    const auto instance = impl_->Find(origin.instance_id);
    if (!instance || origin.registration_fingerprint.empty()) {
        return;
    }
    std::shared_lock lifecycle(instance->lifecycle);
    // Recovery establishes its own identity. A fresh OpenSession alone is not a recoverable copy.
    if (instance->rocks && instance->recovery_token.empty() && !instance->admission_closed.load() &&
        !instance->failed.load() && SameOrigin(instance->origin, origin) &&
        instance->rocks->SubmitRecoveryOrigin(instance->origin) != EC_OK) {
        instance->backup->Drop();
    }
}

ErrorCode MetadataReplicaStore::ReadLocalOrigin(const std::string &instance_id,
                                                MetadataReplicationOrigin &out) noexcept {
    try {
        if (instance_id.empty()) {
            return EC_BADARGS;
        }
        {
            std::lock_guard lock(impl_->mutex);
            if (impl_->closing_writers.count(instance_id)) {
                return EC_MISMATCH;
            }
        }
        return MetaRocksBackend::ProbeRecoveryOrigin(instance_id, impl_->replica_config, out);
    } catch (...) {
        return EC_ERROR;
    }
}

ErrorCode MetadataReplicaStore::RebindHotReplica(const std::vector<MetadataReplicationOrigin> &origins,
                                                 const std::vector<std::string> &retired,
                                                 const std::vector<std::string> &deleting) noexcept {
    try {
        const std::set<std::string> pending(deleting.begin(), deleting.end());
        const std::set<std::string> removed(retired.begin(), retired.end());
        if (origins.empty() || pending.size() != deleting.size() || removed.size() != retired.size()) {
            return EC_BADARGS;
        }
        std::lock_guard opening(impl_->open_mutex);
        if (HasParkedReplica()) {
            return EC_MISMATCH;
        }
        // Fresh lane objects isolate delayed disk completions and old recovery tokens.
        std::map<std::string, std::shared_ptr<Impl::Instance>> replacements;
        std::vector<std::shared_ptr<Impl::Instance>> current;
        std::vector<std::unique_lock<std::shared_mutex>> locks;
        for (const auto &origin : origins) {
            const auto &base = origins.front();
            if (origin.source_id.empty() || origin.history_id.empty() || origin.registration_fingerprint.empty() ||
                origin.instance_generation != origin.history_id + ":" + origin.instance_id ||
                origin.local_copy_id.empty() || origin.local_copy_id != base.local_copy_id ||
                origin.history_id != base.history_id || origin.source_id != base.source_id ||
                origin.leader_epoch != base.leader_epoch || origin.group_id != base.group_id ||
                origin.baseline_id != base.baseline_id || !origin.lane_count || origin.lane_count > 2048) {
                return EC_BADARGS;
            }
            auto next = std::make_shared<Impl::Instance>();
            next->origin = origin;
            next->recovery_start.resize(origin.lane_count, 0);
            if (!replacements.emplace(origin.instance_id, next).second) {
                return EC_BADARGS;
            }
            const auto old = impl_->Find(origin.instance_id);
            if (!old) {
                return EC_MISMATCH;
            }
            current.push_back(old);
            locks.emplace_back(old->lifecycle);
            const auto &a = old->origin;
            if (!old->local || old->failed.load() || old->recovering.load() || old->admission_closed.load() ||
                old->taken || old->reads_retired.load() || origin.leader_epoch <= a.leader_epoch ||
                origin.history_id == a.history_id || a.local_copy_id != origin.local_copy_id ||
                a.group_id != origin.group_id ||
                a.baseline_id != origin.baseline_id || a.lane_count != origin.lane_count ||
                a.hash_version != origin.hash_version ||
                a.registration_fingerprint != origin.registration_fingerprint) {
                return EC_MISMATCH;
            }
            next->config = old->config;
            for (const auto &lane : old->lanes) {
                next->lanes.push_back(lane->CopyCounts());
            }
        }
        {
            std::lock_guard lock(impl_->mutex);
            if (impl_->stopped) {
                return EC_MISMATCH;
            }
            for (const auto &id : pending) {
                const auto old = impl_->instances.find(id);
                if (old == impl_->instances.end() || !old->second->reads_retired.load()) {
                    return EC_MISMATCH;
                }
            }
            for (const auto &[id, instance] : impl_->instances) {
                if (replacements.count(id) + removed.count(id) + pending.count(id) != 1) {
                    return EC_MISMATCH;
                }
            }
            if (!retired.empty() && !impl_->cleanup.joinable()) {
                impl_->cleanup = std::thread(&Impl::DrainRetired, impl_.get());
            }
        }
        for (const auto &old : current) {
            const auto &next = replacements.at(old->origin.instance_id);
            // Keep even a failed writer alive: its destructor joins outstanding disk I/O.
            next->rocks = std::move(old->rocks);
            const bool backed = next->rocks && next->rocks->SubmitReplicationRebase(next->origin) == EC_OK;
            next->backup->quality.store(backed ? MetadataBackupQuality::kGap : MetadataBackupQuality::kUnavailable);
        }
        std::lock_guard lock(impl_->mutex);
        if (impl_->stopped) {
            return EC_ERROR;
        }
        for (const auto &old : current) {
            old->admission_closed.store(true);
            replacements.at(old->origin.instance_id)->local = std::move(old->local);
        }
        impl_->instances.swap(replacements);
        for (const auto &id : pending) {
            impl_->deleting.insert(replacements.extract(id));
        }
        for (const auto &id : retired) {
            if (impl_->RetireCopy(replacements, id)) {
                impl_->cleanup_ready.notify_one();
            }
        }
        return EC_OK;
    } catch (...) {
        return EC_ERROR;
    }
}

void MetadataReplicaStore::DiscardRetired(const std::vector<std::string> &ids) {
    {
        std::lock_guard opening(impl_->open_mutex);
        std::lock_guard lock(impl_->mutex);
        for (const auto &id : ids) {
            if (!impl_->cleanup.joinable()) {
                impl_->cleanup = std::thread(&Impl::DrainRetired, impl_.get());
            }
            if (!impl_->RetireCopy(impl_->instances, id)) {
                impl_->retiring.try_emplace(id, nullptr);
            }
        }
    }
    impl_->cleanup_ready.notify_one();
}

void MetadataReplicaStore::ReleaseMissingDeletes(const std::vector<std::string> &ids) {
    if (ids.empty()) {
        return;
    }
    std::lock_guard opening(impl_->open_mutex);
    std::lock_guard lock(impl_->mutex);
    for (const auto &id : ids) {
        const auto entry = impl_->deleting.find(id);
        if (entry == impl_->deleting.end()) {
            continue;
        }
        if (!impl_->cleanup.joinable()) {
            impl_->cleanup = std::thread(&Impl::DrainRetired, impl_.get());
        }
        entry->second->preserve_disk = true;
        impl_->RetireCopy(impl_->deleting, id);
    }
    impl_->cleanup_ready.notify_one();
}

bool MetadataReplicaStore::IsRetiring(const std::string &id) const {
    std::lock_guard lock(impl_->mutex);
    return impl_->retiring.count(id) || impl_->deleting.count(id) || impl_->closing_writers.count(id);
}

bool MetadataReplicaStore::ParkForRecovery() noexcept {
    try {
        std::lock_guard opening(impl_->open_mutex);
        Impl::Instances current;
        {
            std::lock_guard lock(impl_->mutex);
            if (impl_->stopped || impl_->instances.empty() || !impl_->parked.empty()) {
                return false;
            }
            current = impl_->instances;
        }
        // Prepare every instance before moving any index. Fresh wrappers leave old recovery
        // tokens, inboxes and outstanding references on the permanently closed side.
        Impl::Instances parked;
        std::vector<std::unique_lock<std::shared_mutex>> locks;
        locks.reserve(current.size());
        for (const auto &[id, old] : current) {
            locks.emplace_back(old->lifecycle);
            if (!old->local || old->taken || old->recovering.load() || old->failed.load() ||
                old->admission_closed.load()) {
                return false;
            }
            auto copy = std::make_shared<Impl::Instance>();
            copy->origin = old->origin;
            copy->reads_retired.store(old->reads_retired.load());
            copy->config = old->config;
            copy->lanes = old->lanes;
            copy->backup = old->backup;
            parked.emplace(id, std::move(copy));
        }
        std::lock_guard lock(impl_->mutex);
        if (impl_->stopped) {
            return false;
        }
        for (const auto &[id, old] : current) {
            old->admission_closed.store(true);
            const auto &copy = parked.at(id);
            copy->local = std::move(old->local);
            copy->rocks = std::move(old->rocks);
        }
        impl_->instances.clear();
        impl_->parked.swap(parked);
        return true;
    } catch (...) {
        return false;
    }
}

bool MetadataReplicaStore::RestoreParkedReplica() noexcept {
    try {
        std::lock_guard opening(impl_->open_mutex);
        if (!HasParkedReplica()) {
            return false;
        }
        impl_->ResetInstances();
        std::lock_guard lock(impl_->mutex);
        if (impl_->stopped) {
            return false;
        }
        impl_->instances.swap(impl_->parked);
        return true;
    } catch (...) {
        return false;
    }
}

void MetadataReplicaStore::DiscardParkedReplica() noexcept {
    std::lock_guard opening(impl_->open_mutex);
    Impl::Instances retired;
    {
        std::lock_guard lock(impl_->mutex);
        retired.swap(impl_->parked);
    }
}

bool MetadataReplicaStore::HasParkedReplica() const noexcept {
    std::lock_guard lock(impl_->mutex);
    return !impl_->stopped && !impl_->parked.empty();
}

void MetadataReplicaStore::ResetForRecovery() noexcept {
    try {
        std::lock_guard opening(impl_->open_mutex);
        impl_->ResetInstances();
    } catch (...) {}
}

ErrorCode MetadataReplicaStore::BeginRecovery(const MetadataReplicationOrigin &origin,
                                              const std::vector<uint64_t> &start,
                                              const std::string &token) noexcept {
    try {
        if (origin.instance_id.empty() || origin.instance_generation.empty() || origin.group_id.empty() ||
            origin.baseline_id.empty() || origin.source_id.empty() || origin.history_id.empty() ||
            origin.registration_fingerprint.empty() || origin.leader_epoch == 0 || origin.lane_count == 0 ||
            origin.lane_count > 2048 || origin.hash_version != 1 || start.size() != origin.lane_count ||
            token.empty() || token.size() > 256 || impl_->options.recovery_scan_batch_size == 0 ||
            impl_->options.recovery_scan_batch_size > 65536 || impl_->options.recovery_scan_workers == 0 ||
            impl_->options.recovery_scan_workers > MetaRocksBackend::kMaxRecoveryScanWorkers ||
            impl_->options.recovery_replay_workers == 0 || impl_->options.recovery_replay_workers > kMaxReplayWorkers ||
            impl_->invalid_sync_option || impl_->replica_queue_wait_ms > MetaRocksBackend::kMaxReplicaQueueWaitMs) {
            return EC_BADARGS;
        }
        std::lock_guard opening(impl_->open_mutex);
        if (IsRetiring(origin.instance_id)) {
            return EC_MISMATCH;
        }
        auto previous = impl_->Find(origin.instance_id);
        if (previous) {
            if (previous->recovery_token == token && SameOrigin(previous->origin, origin) && !previous->failed.load() &&
                !previous->admission_closed.load()) {
                return EC_OK;
            }
            if (!previous->failed.load() && !previous->admission_closed.load()) {
                return EC_EXIST;
            }
            {
                std::lock_guard operation(previous->recovery_operation);
                std::unique_lock lifecycle(previous->lifecycle);
                if (previous->taken) {
                    return EC_MISMATCH;
                }
                std::lock_guard lock(impl_->mutex);
                impl_->instances.erase(origin.instance_id);
            }
            previous.reset();
        }
        auto uri = StandardUri::FromUri(impl_->options.storage_uri);
        if (!uri.Valid() || uri.GetProtocol() != "rocksdb") {
            return EC_BADARGS;
        }
        uri.SetParam("async_queue_count", std::to_string(origin.lane_count));
        uri.SetParam("rocksdb_async", "true");
        auto instance = std::make_shared<Impl::Instance>();
        instance->origin = origin;
        instance->config = std::make_shared<MetaStorageBackendConfig>("rocksdb");
        instance->config->SetStorageUri(uri.ToUriString());
        instance->config->SetMemoryPrimary(true);
        instance->recovery_token = token;
        instance->recovery_start = start;
        instance->recovering.store(true);
        instance->inbox = std::make_shared<MetadataRecoveryInbox>(start, impl_->options.recovery_inbox);
        for (const auto sequence : start) {
            auto lane = std::make_shared<Impl::Lane>();
            lane->memory.store(sequence);
            instance->lanes.push_back(std::move(lane));
        }
        instance->backup->quality.store(MetadataBackupQuality::kGap);
        std::lock_guard lock(impl_->mutex);
        if (impl_->stopped) {
            return EC_ERROR;
        }
        if (impl_->instances.size() + impl_->deleting.size() >= impl_->options.max_instances) {
            return EC_OUT_OF_LIMIT;
        }
        return impl_->instances.emplace(origin.instance_id, std::move(instance)).second ? EC_OK : EC_EXIST;
    } catch (...) {
        return EC_ERROR;
    }
}

ErrorCode MetadataReplicaStore::ReceiveRecoveryBatch(const std::string &instance_id,
                                                     const std::string &token,
                                                     uint32_t lane_id,
                                                     uint64_t first_sequence,
                                                     std::vector<MetadataMutation> mutations) noexcept {
    const auto instance = impl_->Find(instance_id);
    if (!instance || token.empty() || instance->recovery_token != token || !instance->inbox ||
        instance->failed.load() || instance->admission_closed.load()) {
        return EC_MISMATCH;
    }
    try {
        const auto ec = instance->inbox->Push(lane_id, first_sequence, std::move(mutations));
        if (ec == EC_EXIST) {
            const auto applied = ApplyBatchInternal(instance_id, lane_id, first_sequence, std::move(mutations), &token);
            if (applied != EC_OK) {
                instance->inbox->Cancel();
                instance->failed.store(true);
            }
            return applied;
        }
        if (ec != EC_OK && instance->inbox->IsFailed()) {
            instance->failed.store(true);
        }
        return ec;
    } catch (...) {
        instance->inbox->Cancel();
        instance->failed.store(true);
        return EC_ERROR;
    }
}

MetadataReplicaStore::RecoveryProgress MetadataReplicaStore::GetRecoveryProgress(const std::string &instance_id,
                                                                                 const std::string &token) const {
    const auto instance = impl_->Find(instance_id);
    if (!instance || instance->recovery_token != token || !instance->inbox) {
        RecoveryProgress result;
        result.failed = true;
        return result;
    }
    RecoveryProgress result;
    result.baseline_loaded = instance->baseline_loaded.load();
    result.scanned_keys = instance->scanned_keys.load(std::memory_order_relaxed);
    result.complete = instance->inbox->IsComplete() && !instance->recovering.load();
    result.failed = instance->failed.load() || instance->admission_closed.load() || instance->inbox->IsFailed();
    result.received = instance->inbox->Received();
    for (const auto &lane : instance->lanes) {
        result.memory.push_back(result.baseline_loaded ? lane->memory.load() : 0);
    }
    if (instance->inbox->IsComplete()) {
        result.received = result.memory;
    } else {
        for (size_t i = 0; i < result.memory.size(); ++i) {
            result.received[i] = std::max(result.received[i], result.memory[i]);
        }
    }
    return result;
}

std::vector<uint64_t> MetadataReplicaStore::GetReceivedProgress(const std::string &instance_id,
                                                                const std::string &token) const {
    const auto progress = GetRecoveryProgress(instance_id, token);
    return progress.failed ? std::vector<uint64_t>{} : progress.received;
}

ErrorCode MetadataReplicaStore::LoadRecoveryBaseline(const std::string &instance_id,
                                                     const std::string &token,
                                                     const MetadataCheckpoint *checkpoint,
                                                     const std::string *expected_copy_id) noexcept {
    try {
        const auto instance = impl_->Find(instance_id);
        if (!instance || token.empty() || instance->recovery_token != token || !instance->inbox) {
            return EC_MISMATCH;
        }
        std::lock_guard operation(instance->recovery_operation);
        const auto cancelled = [&] {
            return instance->failed.load() || instance->admission_closed.load() || instance->inbox->IsFailed() ||
                   (impl_->options.recovery_cancelled && impl_->options.recovery_cancelled());
        };
        if (cancelled()) {
            return EC_MISMATCH;
        }
        if (instance->baseline_loaded.load()) {
            return EC_EXIST;
        }
        // Validate before installing a checkpoint or calling Local::Init,
        // which builds its shard mask with a signed left shift.
        int32_t shard_bits = META_LOCAL_BACKEND_DEFAULT_NUM_SHARD_BITS;
        StandardUri::FromUri(instance->config->GetStorageUri()).GetParamAs("num_shard_bits", shard_bits);
        if (shard_bits < 0 || shard_bits >= std::numeric_limits<int>::digits) {
            return EC_BADARGS;
        }
        auto rocks = std::make_unique<MetaRocksBackend>();
        auto ec = rocks->Init(instance_id, instance->config);
        if (ec != EC_OK) {
            return ec;
        }
        if (!impl_->DetachParkedWriter(instance_id, cancelled) || cancelled()) {
            return EC_MISMATCH;
        }
        if (checkpoint) {
            ec = rocks->RestoreCheckpoint(*checkpoint, /*clear_source_identity=*/true);
        } else {
            MetadataReplicationOrigin stored;
            ec = MetaRocksBackend::ProbeRecoveryOrigin(instance_id, instance->config, stored);
            if (ec == EC_OK && (!SameOrigin(stored, instance->origin) ||
                                (expected_copy_id && stored.local_copy_id != *expected_copy_id))) {
                ec = EC_MISMATCH;
            }
        }
        if (ec != EC_OK) {
            return ec;
        }
        ec = rocks->Open();
        if (ec != EC_OK) {
            return ec;
        }
        auto local = std::make_unique<MetaLocalBackend>();
        ec = local->Init(instance_id, instance->config);
        if (ec == EC_OK) {
            ec = local->Open();
        }
        if (ec != EC_OK) {
            return ec;
        }
        // The Local image is private until every partition succeeds. Route by
        // Local's real LRU hash, not the replication hash: capacity checks and
        // insertions for one physical shard must stay in iterator order.
        const auto shards = size_t{1} << shard_bits;
        uint32_t hash_seed = 0;
        if (!local->GetCacheHashSeed(hash_seed)) {
            return EC_ERROR;
        }
        MetaRocksBackend::RecoveryScanOptions scan;
        scan.workers = std::min(impl_->options.recovery_scan_workers, shards);
        scan.partition = [mask = shards - 1, hash_seed, workers = scan.workers](KeyType key) {
            return static_cast<size_t>(GetShardIndex(key, mask, hash_seed)) % workers;
        };
        scan.cancelled = cancelled;
        struct Counts {
            uint64_t keys = 0;
            uint64_t locations = 0;
            Usage usage{};
        };
        // A partition can contain keys from every replication lane. Its counts
        // are private to one callback at a time, without per-key shared atomics.
        std::vector<std::vector<Counts>> partial(scan.workers, std::vector<Counts>(instance->lanes.size()));
        ec = rocks->ScanRecoveryRecords(
            impl_->options.recovery_scan_batch_size,
            scan,
            [&](size_t partition,
                const KeyVector &keys,
                const CacheLocationMapVector &locations,
                const PropertyMapVector &properties) {
                if (keys.size() != locations.size() || keys.size() != properties.size()) {
                    return EC_CORRUPTION;
                }
                const auto results = local->Put(nullptr, keys, locations, properties);
                if (results.size() != keys.size()) {
                    return EC_ERROR;
                }
                for (size_t i = 0; i < keys.size(); ++i) {
                    if (results[i] != EC_OK) {
                        return results[i];
                    }
                    auto &lane = partial[partition][HashKey(keys[i]) % instance->lanes.size()];
                    ++lane.keys;
                    lane.locations += locations[i].size();
                    for (const auto &[id, location] : locations[i]) {
                        AdjustLocationUsage(location, lane.usage, /*remove=*/false);
                    }
                }
                instance->scanned_keys.fetch_add(keys.size(), std::memory_order_relaxed);
                return EC_OK;
            });
        if (ec != EC_OK) {
            return ec;
        }
        if (cancelled()) {
            return EC_MISMATCH;
        }
        auto &counts = partial.front();
        for (size_t partition = 1; partition < partial.size(); ++partition) {
            for (size_t i = 0; i < counts.size(); ++i) {
                const auto &other = partial[partition][i];
                counts[i].keys += other.keys;
                counts[i].locations += other.locations;
                for (size_t j = 0; j < other.usage.size(); ++j) {
                    counts[i].usage[j] += other.usage[j];
                }
            }
        }
        // The readable image establishes a new best-effort baseline, never D=P0.
        ec = rocks->RebaseReplication(instance->origin, instance->recovery_start);
        if (ec != EC_OK) {
            rocks.reset();
        }
        if (cancelled()) {
            return EC_MISMATCH;
        }
        std::unique_lock lifecycle(instance->lifecycle);
        if (instance->failed.load() || instance->admission_closed.load() || instance->inbox->IsFailed()) {
            return EC_MISMATCH;
        }
        instance->local = std::move(local);
        instance->rocks = std::move(rocks);
        instance->backup->quality.store(instance->rocks ? MetadataBackupQuality::kGap
                                                        : MetadataBackupQuality::kUnavailable);
        for (size_t i = 0; i < counts.size(); ++i) {
            instance->lanes[i]->key_count = counts[i].keys;
            instance->lanes[i]->location_count = counts[i].locations;
            instance->lanes[i]->usage = counts[i].usage;
        }
        instance->baseline_loaded.store(true);
        return EC_OK;
    } catch (...) {
        return EC_ERROR;
    }
}

ErrorCode MetadataReplicaStore::CompleteRecovery(const std::string &instance_id,
                                                 const std::string &token,
                                                 const std::vector<uint64_t> &target) noexcept {
    try {
        const auto instance = impl_->Find(instance_id);
        if (!instance || token.empty() || instance->recovery_token != token || !instance->inbox ||
            target.size() != instance->lanes.size()) {
            return EC_BADARGS;
        }
        std::lock_guard operation(instance->recovery_operation);
        if (!instance->baseline_loaded.load() || instance->failed.load() || instance->admission_closed.load()) {
            return EC_MISMATCH;
        }
        for (size_t i = 0; i < target.size(); ++i) {
            if (target[i] < instance->recovery_start[i]) {
                return EC_BADARGS;
            }
        }
        const size_t workers = std::min(impl_->options.recovery_replay_workers, instance->lanes.size());
        std::optional<RecoveryLaneReplay> replay;
        if (workers > 1) {
            replay.emplace(instance->lanes.size(), workers);
        }
        size_t processed = 0;
        while (!instance->inbox->IsComplete()) {
            if (impl_->options.recovery_cancelled && impl_->options.recovery_cancelled()) {
                return EC_MISMATCH;
            }
            MetadataRecoveryInbox::Batch batch;
            MetadataRecoveryInbox::ReplayGroup group;
            auto ec = replay ? instance->inbox->PopGroup(group, kReplayRecordsPerCall - processed)
                             : instance->inbox->Pop(batch);
            if (ec == EC_NOENT) {
                std::vector<uint64_t> memory;
                for (const auto &lane : instance->lanes) {
                    memory.push_back(lane->memory.load());
                }
                ec = instance->inbox->Complete(memory, target);
                if (ec == EC_EXIST) {
                    continue;
                }
                if (ec != EC_OK) {
                    return ec;
                }
            } else if (ec == EC_OK && replay) {
                // The lease covers all worker-owned payloads. ParallelFor drains
                // the callbacks before Run returns, including scheduler failure.
                struct ReleaseGroup {
                    MetadataRecoveryInbox &inbox;
                    MetadataRecoveryInbox::ReplayGroup &group;
                    ~ReleaseGroup() { inbox.FinishGroup(group); }
                } release{*instance->inbox, group};
                try {
                    ec = replay->Run(group, processed, [&](MetadataRecoveryInbox::Batch &entry) {
                        if (instance->failed.load() || instance->admission_closed.load()) {
                            return EC_MISMATCH;
                        }
                        if (instance->before_replay_batch_for_testing) {
                            instance->before_replay_batch_for_testing(entry.lane_id);
                        }
                        return ApplyBatchInternal(
                            instance_id, entry.lane_id, entry.first_sequence, std::move(entry.mutations), &token);
                    });
                } catch (...) {
                    // Allocation/thread creation may fail after taking the lease.
                    ec = EC_ERROR;
                }
                if (ec != EC_OK || instance->failed.load() || instance->admission_closed.load() ||
                    instance->inbox->IsFailed()) {
                    // Some lanes may have advanced. Never retry a consumed group
                    // against that image or allow it to be transferred as hot.
                    instance->failed.store(true);
                    instance->inbox->Cancel();
                    std::unique_lock lifecycle(instance->lifecycle);
                    instance->baseline_loaded.store(false);
                    auto partial = std::move(instance->local);
                    lifecycle.unlock();
                    return ec == EC_OK ? EC_MISMATCH : ec;
                }
                if (processed >= kReplayRecordsPerCall) {
                    return EC_TIMEOUT;
                }
            } else if (ec == EC_OK) {
                struct ReleaseBatch {
                    MetadataRecoveryInbox &inbox;
                    MetadataRecoveryInbox::Batch &batch;
                    ~ReleaseBatch() { inbox.FinishBatch(batch); }
                } release{*instance->inbox, batch};
                processed += batch.mutations.size();
                ec = ApplyBatchInternal(
                    instance_id, batch.lane_id, batch.first_sequence, std::move(batch.mutations), &token);
                if (ec != EC_OK) {
                    instance->failed.store(true);
                    instance->inbox->Cancel();
                    return ec;
                }
                if (processed >= kReplayRecordsPerCall) {
                    return EC_TIMEOUT;
                }
            } else {
                return ec;
            }
        }
        for (size_t i = 0; i < target.size(); ++i) {
            if (instance->lanes[i]->memory.load() < target[i]) {
                return EC_TIMEOUT;
            }
        }
        if (instance->failed.load() || instance->admission_closed.load() || instance->inbox->IsFailed() ||
            (impl_->options.recovery_cancelled && impl_->options.recovery_cancelled())) {
            return EC_MISMATCH;
        }
        if (impl_->sync_recovery && instance->recovering.load()) {
            // All queued replay jobs have been submitted in lane order. Capture
            // the submitted prefix in each RocksDB lane, not an ever-moving
            // target. Live reception can continue under the shared lifetime lock.
            // A successful sync says nothing about older gaps in the snapshot.
            std::shared_lock lifecycle(instance->lifecycle);
            const auto &backup = instance->backup;
            if (!instance->rocks || backup->dropped.load() || backup->failed.load() ||
                !instance->rocks->SyncAll() || backup->dropped.load() || backup->failed.load() ||
                instance->failed.load() || instance->admission_closed.load() || instance->inbox->IsFailed() ||
                (impl_->options.recovery_cancelled && impl_->options.recovery_cancelled())) {
                instance->failed.store(true);
                instance->inbox->Cancel();
                return EC_IO_ERROR;
            }
        }
        instance->recovering.store(false);
        return EC_OK;
    } catch (...) {
        return EC_ERROR;
    }
}

void MetadataReplicaStore::CancelRecovery(const std::string &instance_id, const std::string &token) noexcept {
    const auto instance = impl_->Find(instance_id);
    if (instance && !token.empty() && instance->recovery_token == token && instance->inbox) {
        instance->admission_closed.store(true);
        instance->failed.store(true);
        instance->inbox->Cancel();
    }
}

ErrorCode MetadataReplicaStore::ApplyBatch(const std::string &instance_id,
                                           uint32_t lane_id,
                                           uint64_t first_sequence,
                                           std::vector<MetadataMutation> mutations) noexcept {
    return ApplyBatchInternal(instance_id, lane_id, first_sequence, std::move(mutations), nullptr);
}

ErrorCode MetadataReplicaStore::ApplyBatchInternal(const std::string &instance_id,
                                                   uint32_t lane_id,
                                                   uint64_t first_sequence,
                                                   std::vector<MetadataMutation> mutations,
                                                   const std::string *recovery_token) noexcept {
    std::shared_ptr<Impl::Instance> instance;
    bool applying = false;
    bool applied_batch = false;
    try {
        instance = impl_->Find(instance_id);
        if (!instance || lane_id >= instance->lanes.size() || mutations.empty() || mutations.size() > 65536 ||
            first_sequence == 0 || mutations.size() - 1 > std::numeric_limits<uint64_t>::max() - first_sequence) {
            return EC_BADARGS;
        }
        if ((recovery_token && instance->recovery_token != *recovery_token) ||
            (instance->recovering.load() && !recovery_token)) {
            return EC_MISMATCH;
        }
        struct Decoded {
            CacheLocationMap locations;
            PropertyMap properties;
            LocationIdVector erases;
        };
        std::vector<Decoded> decoded(mutations.size());
        RedisLocationCodec codec;
        size_t bytes = 0;
        for (size_t i = 0; i < mutations.size(); ++i) {
            const auto &mutation = mutations[i];
            if (HashKey(mutation.key) % instance->lanes.size() != lane_id) {
                return EC_BADARGS;
            }
            for (const auto &[name, value] : mutation.Fields()) {
                bytes += name.size() + value.size();
            }
            for (const auto &field : mutation.EraseFields()) {
                bytes += field.size();
                if (field.rfind(PROPERTY_LOCATION_PREFIX, 0) != 0 || field.size() == PROPERTY_LOCATION_PREFIX.size()) {
                    return EC_BADARGS;
                }
                decoded[i].erases.push_back(field.substr(PROPERTY_LOCATION_PREFIX.size()));
            }
            if (bytes > (16u << 20)) {
                return EC_OUT_OF_LIMIT;
            }
            if (codec.DeserializeFieldMap(mutation.Fields(), decoded[i].locations, &decoded[i].properties) != EC_OK) {
                return EC_BADARGS;
            }
            switch (mutation.kind) {
            case MetadataMutationKind::kPut:
            case MetadataMutationKind::kUpsert:
                if (!mutation.EraseFields().empty()) {
                    return EC_BADARGS;
                }
                break;
            case MetadataMutationKind::kDelete:
                if (!mutation.Fields().empty() || !mutation.EraseFields().empty()) {
                    return EC_BADARGS;
                }
                break;
            case MetadataMutationKind::kDeleteLocations:
                if (!mutation.Fields().empty() || mutation.EraseFields().empty()) {
                    return EC_BADARGS;
                }
                break;
            default:
                return EC_BADARGS;
            }
        }
        std::shared_lock lifecycle(instance->lifecycle);
        if (instance->failed.load() || instance->admission_closed.load() || instance->taken || !instance->local) {
            return EC_MISMATCH;
        }
        const auto lane = instance->lanes[lane_id];
        std::lock_guard lock(lane->mutex);
        const auto last_sequence = first_sequence + mutations.size() - 1;
        const auto memory = lane->memory.load();
        if (last_sequence <= memory) {
            return EC_OK;
        }
        if (first_sequence > memory + 1) {
            return EC_MISMATCH;
        }
        const auto skip = static_cast<size_t>(memory >= first_sequence ? memory - first_sequence + 1 : 0);
        MetaLocalBackend::MutationDelta delta;
        applying = true;
        for (size_t i = skip; i < mutations.size(); ++i) {
            const auto &mutation = mutations[i];
            const auto &entry = decoded[i];
            const bool deleting = mutation.kind == MetadataMutationKind::kDelete ||
                                  mutation.kind == MetadataMutationKind::kDeleteLocations;
            ErrorCode ec;
            if (deleting) {
                const auto *ids = mutation.kind == MetadataMutationKind::kDeleteLocations ? &entry.erases : nullptr;
                ec = instance->local->DeleteWithDelta(mutation.key, ids, delta);
            } else {
                const bool replace = mutation.kind == MetadataMutationKind::kPut;
                ec = instance->local->WriteWithDelta(mutation.key, entry.locations, entry.properties, replace, delta);
            }
            if (ec != EC_OK && !(deleting && ec == EC_NOENT)) {
                instance->failed.store(true);
                return ec;
            }
            if (!deleting && !delta.existed) {
                ++lane->key_count;
            } else if (mutation.kind == MetadataMutationKind::kDelete && delta.existed) {
                --lane->key_count;
            }
            lane->location_count = lane->location_count - delta.retired.size() + entry.locations.size();
            for (const auto &location : delta.retired) {
                AdjustLocationUsage(location, lane->usage, /*remove=*/true);
            }
            for (const auto &[id, location] : entry.locations) {
                AdjustLocationUsage(location, lane->usage, /*remove=*/false);
            }
        }
        // Publish only a completed in-memory batch, before the independent disk submission.
        lane->memory.store(last_sequence, std::memory_order_release);
        applying = false;
        applied_batch = true;
        const auto backup = instance->backup;
        if (!instance->rocks) {
            backup->Drop();
            return EC_OK;
        }
        if (skip != 0) {
            mutations.erase(mutations.begin(), mutations.begin() + skip);
        }
        auto backup_batch = std::make_shared<const std::vector<MetadataMutation>>(std::move(mutations));
        const auto submit = [&] {
            return instance->rocks->SubmitReplicationBatch(
                instance->origin.history_id, lane_id, memory + 1, backup_batch,
                [lane, backup](ErrorCode result, uint64_t durable) {
                    if (result == EC_OK) {
                        lane->durable.store(durable);
                    } else {
                        ++backup->failed;
                        backup->quality.store(MetadataBackupQuality::kIoError);
                    }
                });
        };
        auto ec = submit();
        // Memory is already advanced. Retry only an unaccepted disk job, keeping
        // this lane ordered while its independent disk writer drains the queue.
        if (ec == EC_OUT_OF_LIMIT && impl_->replica_queue_wait_ms && !lane->queue_wait_timed_out) {
            const auto wait = instance->rocks->WaitForReplicationCapacity(
                lane_id, backup_batch->size(), impl_->replica_queue_wait_ms, instance->admission_closed);
            if (wait == EC_OK) {
                ec = submit();
            } else if (wait == EC_TIMEOUT) {
                lane->queue_wait_timed_out = true;
            }
        }
        if (ec != EC_OK) {
            backup->Drop();
            if (recovery_token && impl_->sync_recovery && instance->recovering.load()) {
                // The in-memory mutation cannot be retried. Reject this recovery
                // instead of acknowledging an incomplete replica.
                fprintf(stderr, "recovery_backup_rejected lane=%u keys=%zu code=%d wait_ms=%u timed_out=%d\n",
                        lane_id, backup_batch->size(), int(ec), impl_->replica_queue_wait_ms,
                        int(lane->queue_wait_timed_out));
                return EC_IO_ERROR;
            }
        } else {
            lane->queue_wait_timed_out = false;
        }
        return EC_OK;
    } catch (...) {
        if (instance && applied_batch) {
            instance->backup->Drop();
            return EC_OK;
        }
        if (instance && applying) {
            instance->failed.store(true);
        }
        return EC_ERROR;
    }
}

std::pair<std::vector<uint64_t>, std::vector<uint64_t>>
MetadataReplicaStore::GetProgress(const std::string &instance_id) const {
    const auto instance = impl_->Find(instance_id);
    if (!instance) {
        return {};
    }
    std::shared_lock lifecycle(instance->lifecycle);
    if (instance->failed.load() || instance->admission_closed.load() || instance->taken) {
        return {};
    }
    std::pair<std::vector<uint64_t>, std::vector<uint64_t>> progress;
    progress.first.reserve(instance->lanes.size());
    progress.second.reserve(instance->lanes.size());
    for (const auto &lane : instance->lanes) {
        const auto durable = lane->durable.load();
        progress.first.push_back(
            instance->recovering.load() && !instance->baseline_loaded.load() ? 0 : lane->memory.load());
        progress.second.push_back(durable);
    }
    return progress;
}

MetadataBackupStatus MetadataReplicaStore::GetBackupStatus(const std::string &instance_id) const {
    const auto instance = impl_->Find(instance_id);
    if (!instance) {
        return {};
    }
    std::shared_lock lifecycle(instance->lifecycle);
    MetadataBackupStatus status{
        instance->backup->quality.load(), instance->backup->dropped.load(), instance->backup->failed.load()};
    if (status.quality == MetadataBackupQuality::kHealthy) {
        for (const auto &lane : instance->lanes) {
            if (lane->durable.load() < lane->memory.load()) {
                status.quality = MetadataBackupQuality::kLagging;
                break;
            }
        }
    }
    return status;
}

std::map<std::string, MetaRocksBackend::StorageStats> MetadataReplicaStore::GetRocksStorageStats() const {
    std::vector<std::weak_ptr<Impl::Instance>> instances;
    {
        std::unique_lock lock(impl_->mutex, std::try_to_lock);
        if (!lock.owns_lock() || impl_->stopped) {
            return {};
        }
        instances.reserve(impl_->instances.size());
        for (const auto &[id, instance] : impl_->instances) {
            instances.emplace_back(instance);
        }
    }
    // Do not pin other databases while sampling one. Recovery may need to reopen the same directories.
    std::map<std::string, MetaRocksBackend::StorageStats> result;
    for (const auto &weak : instances) {
        auto instance = weak.lock();
        if (!instance || instance->admission_closed.load()) {
            continue;
        }
        std::shared_lock lifecycle(instance->lifecycle, std::try_to_lock);
        if (!lifecycle.owns_lock() || instance->taken || !instance->local) {
            continue;
        }
        auto &stats = result[instance->origin.instance_id];
        if (instance->rocks) {
            instance->rocks->GetStorageStats(stats);
        } else {
            stats.persistent_failure = true;
        }
    }
    return result;
}

ErrorCode MetadataReplicaStore::GetHotOrigins(std::vector<MetadataReplicationOrigin> &out,
                                              bool include_deleting) const {
    out.clear();
    std::vector<std::shared_ptr<Impl::Instance>> instances;
    {
        std::lock_guard lock(impl_->mutex);
        if (impl_->stopped) {
            return EC_ERROR;
        }
        for (const auto &[id, instance] : impl_->instances) {
            instances.push_back(instance);
        }
        if (include_deleting) {
            for (const auto &[id, instance] : impl_->deleting) {
                instances.push_back(instance);
            }
        }
    }
    for (const auto &instance : instances) {
        std::shared_lock lifecycle(instance->lifecycle);
        if (instance->recovering.load() || instance->failed.load() || instance->admission_closed.load() ||
            instance->taken || !instance->local) {
            out.clear();
            return EC_MISMATCH;
        }
        out.push_back(instance->origin);
    }
    return out.empty() ? EC_NOENT : EC_OK;
}

ErrorCode MetadataReplicaStore::TakeHotRuntime(const std::string &instance_id,
                                               MetadataStoreRuntime &out,
                                               bool for_removal) noexcept {
    try {
        if (out.local || out.rocks) {
            return EC_BADARGS;
        }
        const auto instance = impl_->Find(instance_id, for_removal);
        if (!instance) {
            return EC_NOENT;
        }
        if (HasParkedReplica() || instance->recovering.load() || (!for_removal && instance->reads_retired.load()) ||
            instance->admission_closed.exchange(true)) {
            return EC_MISMATCH;
        }
        std::unique_lock lifecycle(instance->lifecycle);
        if (instance->taken || instance->failed.load() || !instance->local) {
            return EC_MISMATCH;
        }
        MetadataStoreRuntime runtime;
        runtime.origin = instance->origin;
        runtime.config = instance->config;
        runtime.backup_status = {
            instance->backup->quality.load(), instance->backup->dropped.load(), instance->backup->failed.load()};
        for (const auto &lane : instance->lanes) {
            runtime.key_count += lane->key_count;
            runtime.location_count += lane->location_count;
            runtime.memory_progress.push_back(lane->memory.load());
            runtime.durable_progress.push_back(lane->durable.load());
            if (runtime.backup_status.quality == MetadataBackupQuality::kHealthy &&
                runtime.durable_progress.back() < runtime.memory_progress.back()) {
                runtime.backup_status.quality = MetadataBackupQuality::kLagging;
            }
            for (size_t type = 0; type < lane->usage.size(); ++type) {
                runtime.storage_usage_by_type[type] += lane->usage[type];
            }
        }
        if (instance->rocks && !instance->rocks->HasPersistentFailure()) {
            const auto ec = instance->rocks->SealReplication(instance->origin.history_id);
            if (ec != EC_OK) {
                return ec;
            }
        }
        runtime.local = std::move(instance->local);
        runtime.rocks = std::move(instance->rocks);
        instance->taken = true;
        if (for_removal) {
            std::lock_guard lock(impl_->mutex);
            impl_->deleting.erase(instance_id);
        }
        out = std::move(runtime);
        return EC_OK;
    } catch (...) {
        return EC_ERROR;
    }
}

void MetadataReplicaStore::DisableRetiredReads(const std::vector<std::string> &retired) {
    // Keep the stream and its progress until the source replaces this generation.
    std::lock_guard lock(impl_->mutex);
    for (const auto &id : retired) {
        auto it = impl_->instances.find(id);
        if (it != impl_->instances.end()) {
            it->second->reads_retired.store(true);
        }
    }
}

ErrorCode MetadataReplicaStore::ReadLocations(const std::string &instance_id,
                                              const KeyVector &keys,
                                              CompactLocationsPerKey &locations,
                                              std::vector<ErrorCode> &errors,
                                              const std::function<bool(const CacheLocation &)> &prefix_filter) const {
    const auto instance = impl_->Find(instance_id);
    if (!instance || instance->admission_closed.load() || instance->recovering.load()) {
        return EC_SERVICE_NOT_LEADER;
    }
    std::shared_lock lifecycle(instance->lifecycle);
    if (instance->recovering.load() || instance->failed.load() || instance->admission_closed.load() ||
        instance->taken || !instance->local) {
        return EC_SERVICE_NOT_LEADER;
    }
    if (instance->reads_retired.load()) {
        return EC_INSTANCE_NOT_EXIST;
    }
    errors = instance->local->PeekLocationValues(keys, locations, prefix_filter);
    if (instance->reads_retired.load()) {
        return EC_INSTANCE_NOT_EXIST;
    }
    if (instance->failed.load() || instance->admission_closed.load()) {
        return EC_SERVICE_NOT_LEADER;
    }
    for (const auto ec : errors) {
        if (ec != EC_OK && ec != EC_NOENT) {
            return ec;
        }
    }
    return EC_OK;
}

ErrorCode MetadataReplicaStore::Get(const std::string &instance_id,
                                    const KeyVector &keys,
                                    CacheLocationMapVector &locations,
                                    PropertyMapVector &properties) noexcept {
    const auto instance = impl_->Find(instance_id);
    if (!instance) {
        return EC_NOENT;
    }
    std::shared_lock lifecycle(instance->lifecycle);
    if (instance->recovering.load() || instance->failed.load() || instance->admission_closed.load() ||
        instance->taken || !instance->local) {
        return EC_MISMATCH;
    }
    const auto results = instance->local->Get(nullptr, keys, locations, properties);
    for (const auto ec : results) {
        if (ec != EC_OK) {
            return ec;
        }
    }
    return results.size() == keys.size() ? EC_OK : EC_ERROR;
}

void MetadataReplicaStore::Stop() noexcept {
    Impl::Instances retired, parked;
    std::thread cleanup;
    {
        std::lock_guard lock(impl_->mutex);
        impl_->stopped = true;
        retired.swap(impl_->instances);
        retired.merge(impl_->deleting);
        parked.swap(impl_->parked);
        cleanup = std::move(impl_->cleanup);
    }
    impl_->cleanup_ready.notify_one();
    impl_->writer_closed.notify_all();
    for (const auto &[id, instance] : retired) {
        instance->admission_closed.store(true);
        instance->failed.store(true);
        if (instance->inbox) {
            instance->inbox->Cancel();
        }
    }
    if (cleanup.joinable()) {
        cleanup.join();
    }
}

void MetadataReplicaStore::SetBeforeWriteHookForTesting(const std::string &instance_id,
                                                        uint32_t lane_id,
                                                        std::function<ErrorCode()> hook) {
    if (const auto instance = impl_->Find(instance_id)) {
        std::shared_lock lifecycle(instance->lifecycle);
        if (instance->rocks) {
            instance->rocks->SetBeforeWriteHookForTesting(lane_id, std::move(hook));
        }
    }
}

void MetadataReplicaStore::SetBeforeReplayBatchHookForTesting(const std::string &instance_id,
                                                              std::function<void(uint32_t)> hook) {
    if (const auto instance = impl_->Find(instance_id)) {
        std::lock_guard operation(instance->recovery_operation);
        instance->before_replay_batch_for_testing = std::move(hook);
    }
}
} // namespace kv_cache_manager
