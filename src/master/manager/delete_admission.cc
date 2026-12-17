#include "src/master/manager/delete_admission.h"

#include <algorithm>
#include <limits>
#include <string_view>

#include "src/master/common/standard_uri.h"
#include "src/master/config/instance_group.h"
#include "src/master/data_storage/data_storage_manager.h"
#include "src/master/data_storage/reclaim_storage.h"

namespace kv_cache_manager {
namespace {
using Clock = std::chrono::steady_clock;

constexpr auto kTopologyMaxAge = std::chrono::seconds(30);

uint64_t Sum(uint64_t a, uint64_t b) { return a + std::min(b, std::numeric_limits<uint64_t>::max() - a); }
DeleteSize MinSize(DeleteSize a, DeleteSize b) {
    return {std::min(a.locations, b.locations), std::min(a.bytes, b.bytes)};
}
uint64_t ProviderCount(ReclaimProviderCount providers, Clock::time_point now) {
    const bool fresh = providers.observed_at != Clock::time_point{} && now - providers.observed_at <= kTopologyMaxAge;
    return fresh ? providers.count : 1;
}
void AddSize(DeleteSize &a, DeleteSize b) { a = {Sum(a.locations, b.locations), Sum(a.bytes, b.bytes)}; }
void SubSize(DeleteSize &a, DeleteSize b) {
    a.locations -= b.locations;
    a.bytes -= b.bytes;
}
bool Fits(uint64_t used, uint64_t next, uint64_t limit) {
    return limit == 0 || (used <= limit && next <= limit - used);
}
bool Fits(DeleteSize used, DeleteSize next, DeleteSize limit) {
    return Fits(used.locations, next.locations, limit.locations) && Fits(used.bytes, next.bytes, limit.bytes);
}
size_t Index(DeleteSource s) { return static_cast<size_t>(s); }

} // namespace

DeleteSize ReclaimWindowPerProvider(const InstanceGroup *group) {
    auto size = DeleteLimits::kDefaultPerProvider;
    if (group) {
        if (auto locations = group->adaptive_reclaim_locations_per_provider()) {
            size.locations = locations;
        }
        if (auto bytes = group->adaptive_reclaim_bytes_per_provider()) {
            size.bytes = bytes;
        }
    }
    return size;
}

void DeleteDemand::Add(const DeleteTargetCost &target) {
    AddSize(size, target.size);
    retry_bytes = Sum(retry_bytes, target.retry_bytes);
    if (!target.bucket.empty()) {
        AddSize(buckets[target.bucket], target.size);
    }
    if (!target.storage.empty()) {
        auto &part = storages[target.storage];
        part.bucket = target.bucket;
        part.provider_source = target.provider_source;
        part.legacy_backend = target.legacy_backend;
        AddSize(part.size, target.size);
    }
}

DeleteAdmission::DeleteAdmission(DeleteLimits config,
                                 std::shared_ptr<DataStorageManager> storage,
                                 std::shared_ptr<MetricsRegistry> metrics)
    : limits(std::move(config))
    , resources(std::make_shared<FreeBusyResources>(limits.retry_memory_bytes, metrics))
    , storage_(std::move(storage)) {
    if (metrics) {
        const char *sources[] = {"reclaimer", "gc", "trim"};
        for (size_t i = 0; i < window_blocks_.size(); ++i) {
            const auto counter = [&](const char *reason) {
                return metrics->GetCounter("delete_admission.window_block_count",
                                           {{"source", sources[i]}, {"reason", reason}});
            };
            window_blocks_[i] = {counter("group"), counter("cooldown"), counter("recovery")};
        }
        trim_wait_count_ = metrics->GetCounter("delete_admission.trim_wait_count");
        trim_wait_us_ = metrics->GetCounter("delete_admission.trim_wait_us");
    }
}

DeleteTargetCost DeleteAdmission::Describe(const CacheLocation &loc,
                                           size_t instance_length,
                                           DeleteSource source,
                                           const std::string &group,
                                           const DeleteDemand &selected) const {
    DeleteTargetCost cost;
    cost.size.locations = 1;
    const auto type = ToBaseType(loc.type());
    const bool uses_cluster_quota = UsesReclaimClusterQuota(type);
    uint64_t validated_total = 0;
    const bool has_validated_total = loc.GetValidatedTotalSize(validated_total);
    if (has_validated_total) {
        cost.size.bytes = validated_total;
    }
    if (!has_validated_total || uses_cluster_quota) {
        std::string scratch;
        for (size_t i = 0; i < loc.SpecCount(); ++i) {
            const bool need_host = uses_cluster_quota && cost.storage.empty();
            if (has_validated_total && !need_host) {
                break;
            }
            uint64_t bytes = 0;
            std::string_view host;
            if ((has_validated_total || loc.TryGetSpecSize(i, bytes)) &&
                (!need_host || loc.TryGetSpecHostName(i, host))) {
                if (!has_validated_total) {
                    cost.size.bytes = Sum(cost.size.bytes, bytes);
                }
                if (need_host) {
                    cost.storage.assign(host.data(), host.size());
                }
                continue;
            }
            const std::string_view uri_view = loc.SpecUriView(i, scratch);
            if (!has_validated_total) {
                bytes = 0;
                StandardUri::ExtractValidParamAs<uint64_t>(uri_view, "size", bytes);
                cost.size.bytes = Sum(cost.size.bytes, bytes);
            }
            if (need_host && StandardUri::ExtractHostName(uri_view, host)) {
                cost.storage.assign(host.data(), host.size());
            }
        }
    }
    const bool adaptive = selected.adaptive.value_or(limits.protocol);
    if ((!uses_cluster_quota || !adaptive) && source == DeleteSource::Reclaimer) {
        cost.bucket = "group/" + std::to_string(static_cast<int>(type)) + "/" + group;
    }
    if (!uses_cluster_quota) {
        return cost;
    }
    const auto known = selected.storages.find(cost.storage);
    if (known != selected.storages.end()) {
        cost.bucket = known->second.bucket;
        cost.provider_source = known->second.provider_source;
        cost.legacy_backend = known->second.legacy_backend;
    } else {
        // Detect legacy backends even in compatibility mode to protect identified allocations.
        const auto backend = storage_ ? storage_->GetDataStorageBackend(cost.storage) : nullptr;
        cost.legacy_backend =
            backend && UsesReclaimClusterQuota(backend->GetType()) && !SupportsAdaptiveDelete(*backend);
        if (adaptive) {
            const auto endpoint = backend ? GetReclaimClusterEndpoint(backend->GetStorageConfig()) : std::string{};
            cost.bucket = endpoint.empty() ? "storage/" + cost.storage : "endpoint/" + endpoint;
            if (!cost.legacy_backend) {
                cost.provider_source = backend;
            }
        }
    }
    if (adaptive && !cost.legacy_backend) {
        cost.retry_bytes = FreeBusyTask::RecordBytes(loc, instance_length);
    }
    return cost;
}

DeleteSize DeleteAdmission::Hard(const std::string &key) const {
    return key.compare(0, 6, "group/") == 0 ? limits.reclaimer_per_group_type : limits.cluster;
}

DeleteSize DeleteAdmission::Baseline(const std::string &key,
                                     ReclaimProviderCount providers,
                                     DeleteSize per_provider,
                                     Clock::time_point now) const {
    const auto hard = Hard(key);
    if (key.compare(0, 6, "group/") == 0) {
        return hard;
    }
    // Cold start and stale topology use one provider. A confirmed empty cluster admits just one probe Location.
    const uint64_t count = ProviderCount(providers, now);
    if (count == 0) {
        return {1, std::min(hard.bytes, per_provider.bytes)};
    }
    const auto scaled = [count](uint64_t unit, uint64_t limit) { return unit > limit / count ? limit : count * unit; };
    return {scaled(per_provider.locations, hard.locations), scaled(per_provider.bytes, hard.bytes)};
}

const DeleteSourceLimit &DeleteAdmission::SourceLimit(DeleteSource source, std::optional<bool> adaptive) const {
    return (adaptive.value_or(limits.protocol) ? limits.sources : limits.compatibility_sources)[Index(source)];
}

uint64_t DeleteAdmission::RemainingRequests(DeleteSource source, std::optional<bool> adaptive) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto &limit = SourceLimit(source, adaptive);
    const auto &used = used_[Index(source)];
    if (paused_ || (limit.size.locations && used.size.locations >= limit.size.locations) ||
        (limit.size.bytes && used.size.bytes >= limit.size.bytes)) {
        return 0;
    }
    return limit.requests ? limit.requests - std::min(limit.requests, used.requests)
                          : std::numeric_limits<uint64_t>::max();
}

bool DeleteAdmission::FitsSourceLocked(DeleteSource source,
                                       std::optional<bool> adaptive,
                                       DeleteSize size,
                                       uint64_t retry_bytes,
                                       bool empty,
                                       DeleteBlockReason *reason) const {
    if (reason) {
        *reason = DeleteBlockReason::Limit;
    }
    const auto &limit = SourceLimit(source, adaptive);
    const auto used = empty ? DeleteSourceLimit{} : used_[Index(source)];
    if (!Fits(used.requests, 1, limit.requests) || !Fits(used.size, size, limit.size)) {
        return false;
    }
    if (retry_bytes && retry_bytes > resources->memory_limit - (empty ? 0 : resources->reserved.load())) {
        if (reason) {
            *reason = DeleteBlockReason::Memory;
        }
        return false;
    }
    return true;
}

DeleteAdmission::Bucket &DeleteAdmission::GetBucketLocked(const std::string &key, Clock::time_point now) {
    const auto existing = buckets_.find(key);
    if (existing != buckets_.end()) {
        return existing->second;
    }
    // Keep a fresh endpoint sample across idle gaps so a lagging DRAM/SSD alias cannot undo a resize.
    if (now >= next_idle_prune_) {
        for (auto it = buckets_.begin(); it != buckets_.end();) {
            const auto &b = it->second;
            if (!b.used.locations && b.interval.count() == 0 && now - b.providers.observed_at > kTopologyMaxAge) {
                it = buckets_.erase(it);
            } else {
                ++it;
            }
        }
        next_idle_prune_ = now + kTopologyMaxAge;
    }
    auto &bucket = buckets_[key];
    bucket.baseline = Hard(key);
    bucket.effective = bucket.baseline;
    if (resources->metrics && key.compare(0, 6, "group/") != 0) {
        const auto gauges = [this](const MetricsTags &tags) {
            return SizeGauges{resources->metrics->GetGauge("delete_admission.cluster_locations", tags),
                              resources->metrics->GetGauge("delete_admission.cluster_bytes", tags)};
        };
        bucket.used_gauges = gauges({{"cluster", key}, {"quota", "used"}});
        bucket.effective_gauges = gauges({{"cluster", key}, {"quota", "effective"}});
        bucket.effective_gauges.Set(bucket.effective);
    }
    return bucket;
}

void DeleteAdmission::ObserveProvidersLocked(const DeleteTargetCost &target, Clock::time_point now) {
    if (target.legacy_backend || target.bucket.empty() || target.bucket.compare(0, 6, "group/") == 0) {
        return;
    }
    auto &bucket = GetBucketLocked(target.bucket, now);
    bucket.adaptive = true;
    const auto sample = GetReclaimProviderCount(target.provider_source);
    if (sample.observed_at == Clock::time_point{} || now - sample.observed_at > kTopologyMaxAge) {
        return;
    }
    auto &latest = bucket.providers;
    if (sample.observed_at > latest.observed_at) {
        latest = sample;
    }
}

DeleteSize
DeleteAdmission::RefreshWindow(const std::string &key, Bucket &b, DeleteSize per_provider, Clock::time_point now) {
    if (!b.adaptive) {
        return Hard(key);
    }
    // Clamp at the point of use so the persisted setting survives a change in server limits.
    per_provider = MinSize(per_provider, limits.cluster);
    const auto group_limit = Baseline(key, b.providers, per_provider, now);
    if (b.interval.count() == 0) {
        // Display the current caller's cap without changing the shared window.
        b.effective_gauges.Set(group_limit);
        return group_limit;
    }

    // Groups checking the endpoint during recovery can raise its target, never reset its progress.
    auto &peak = b.recovery_per_provider;
    peak.locations = std::max(peak.locations, per_provider.locations);
    peak.bytes = std::max(peak.bytes, per_provider.bytes);
    b.baseline = Baseline(key, b.providers, peak, now);
    const auto &base = b.baseline;
    b.effective = MinSize(b.effective, base);
    if (b.success && now >= b.observe) {
        b.effective = {std::min(base.locations, Sum(b.effective.locations, b.effective.locations)),
                       std::min(base.bytes, Sum(b.effective.bytes, b.effective.bytes))};
        b.changed = now;
        b.success = false;
        if (b.effective.locations == base.locations && b.effective.bytes == base.bytes) {
            b.interval = std::chrono::milliseconds::zero();
            b.recovery_per_provider = {};
        }
        auto room = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::time_point::max() - now);
        b.observe = now + std::min(b.interval, room);
    }
    b.effective_gauges.Set(b.interval.count() == 0 ? group_limit : b.effective);
    return MinSize(b.effective, group_limit);
}

bool DeleteAdmission::FitsBucketLocked(DeleteSource source,
                                       const std::string &key,
                                       DeleteSize wanted,
                                       DeleteSize per_provider,
                                       bool empty,
                                       Clock::time_point now,
                                       DeleteBlockReason *reason) {
    const auto it = buckets_.find(key);
    if (it == buckets_.end()) {
        return Fits({}, wanted, Hard(key));
    }
    auto &bucket = it->second;
    const auto effective = RefreshWindow(key, bucket, per_provider, now);
    const auto used = empty ? DeleteSize{} : bucket.used;
    const bool cooling = !empty && now < bucket.cooldown;
    if (!Fits(used, wanted, Hard(key))) {
        return false;
    }
    // A single Location can exceed only the temporary byte ceiling, after drain.
    const bool single = used.locations == 0 && wanted.locations == 1;
    if (cooling || (!single && !Fits(used, wanted, effective))) {
        if (!empty) {
            auto &blocked = window_blocks_[Index(source)];
            if (cooling) {
                ++blocked.cooldown;
            } else if (bucket.interval.count() != 0 && !Fits(used, wanted, bucket.effective)) {
                ++blocked.recovery;
            } else {
                ++blocked.group;
            }
        }
        if (reason) {
            *reason = DeleteBlockReason::Busy;
        }
        return false;
    }
    return true;
}

// Picking a candidate touches only one cluster. Recheck every cluster atomically
// at submission, since another source can consume capacity during a scan.
bool DeleteAdmission::FitsNextLocked(DeleteSource source,
                                     const DeleteDemand &selected,
                                     const DeleteTargetCost &next,
                                     bool empty,
                                     Clock::time_point now,
                                     DeleteBlockReason *reason) {
    auto total = selected.size;
    AddSize(total, next.size);
    if (!FitsSourceLocked(
            source, selected.adaptive, total, Sum(selected.retry_bytes, next.retry_bytes), empty, reason)) {
        return false;
    }
    if (next.bucket.empty()) {
        return true;
    }
    auto wanted = next.size;
    auto it = selected.buckets.find(next.bucket);
    if (it != selected.buckets.end()) {
        AddSize(wanted, it->second);
    }
    if (!next.storage.empty() && !selected.storages.count(next.storage)) {
        ObserveProvidersLocked(next, now);
    }
    return FitsBucketLocked(source, next.bucket, wanted, selected.per_provider, empty, now, reason);
}

bool DeleteAdmission::TryAppend(DeleteSource source,
                                DeleteDemand &selected,
                                const DeleteTargetCost &cost,
                                DeleteBlockReason *reason,
                                bool *fits_alone) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (paused_ || !FitsNextLocked(source, selected, cost, false, Clock::now(), reason)) {
        if (fits_alone) {
            // A single Location may exceed the temporary byte ceiling once the bucket drains.
            *fits_alone = FitsSourceLocked(source, selected.adaptive, cost.size, cost.retry_bytes, true, nullptr) &&
                          (cost.bucket.empty() || Fits({}, cost.size, Hard(cost.bucket)));
        }
        return false;
    }
    selected.Add(cost);
    return true;
}

DeleteReservation::DeleteReservation(std::shared_ptr<DeleteAdmission> owner,
                                     DeleteSource src,
                                     DeleteDemand demand,
                                     std::shared_ptr<FreeBusyTask> task)
    : source(src)
    , adaptive(demand.adaptive.value_or(owner->limits.protocol))
    , generation(owner->Generation())
    , protocol(std::move(task))
    , owner_(std::move(owner))
    , demand_(std::move(demand))
    , submitted_at_(Clock::now()) {
    for (const auto &[name, part] : demand_.storages) {
        if (part.legacy_backend) {
            legacy_storages_.insert(name);
        }
    }
}

bool DeleteReservation::UsesLegacyBackend(const CacheLocation &location) const {
    if (legacy_storages_.empty() || !location.HasSpecs()) {
        return false;
    }
    std::string scratch;
    std::string_view host;
    if (!location.TryGetSpecHostName(0, host) &&
        !StandardUri::ExtractHostName(location.SpecUriView(0, scratch), host)) {
        return false;
    }
    return legacy_storages_.count(std::string(host)) != 0;
}

std::shared_ptr<DeleteReservation>
DeleteAdmission::TryReserveLocked(DeleteSource source, const DeleteDemand &demand, DeleteBlockReason *reason) {
    if (!FitsSourceLocked(source, demand.adaptive, demand.size, demand.retry_bytes, false, reason)) {
        return {};
    }
    const auto now = Clock::now();
    for (const auto &[name, part] : demand.storages) {
        ObserveProvidersLocked(part, now);
    }
    for (const auto &[key, size] : demand.buckets) {
        if (!FitsBucketLocked(source, key, size, demand.per_provider, false, now, reason)) {
            return {};
        }
    }
    auto task = demand.retry_bytes
                    ? std::make_shared<FreeBusyTask>(resources, limits.initial_backoff_ms, limits.max_backoff_ms)
                    : nullptr;
    auto lease = std::shared_ptr<DeleteReservation>(new DeleteReservation(shared_from_this(), source, demand, task));
    if (task) {
        task->on_feedback = [weak = std::weak_ptr<DeleteReservation>(lease)](const std::string &name,
                                                                             uint64_t busy_ms) {
            if (auto reservation = weak.lock()) {
                reservation->Feedback(name, busy_ms);
            }
        };
        if (!resources->Reserve(demand.retry_bytes)) {
            if (reason) {
                *reason = DeleteBlockReason::Memory;
            }
            return {};
        }
        task->unassigned = demand.retry_bytes;
    }
    auto &used = used_[Index(source)];
    ++used.requests;
    AddSize(used.size, demand.size);
    for (const auto &[key, size] : demand.buckets) {
        auto &bucket = GetBucketLocked(key, now);
        AddSize(bucket.used, size);
        bucket.used_gauges.Set(bucket.used);
    }
    lease->charged_ = true;
    return lease;
}

std::shared_ptr<DeleteReservation>
DeleteAdmission::TryReserve(DeleteSource source, const DeleteDemand &demand, DeleteBlockReason *reason) {
    std::lock_guard<std::mutex> lock(mutex_);
    return paused_ ? nullptr : TryReserveLocked(source, demand, reason);
}

DeleteAdmission::TrimResult DeleteAdmission::ReserveTrim(const std::vector<DeleteTargetCost> &targets,
                                                         size_t begin,
                                                         uint64_t generation,
                                                         size_t &end,
                                                         std::shared_ptr<DeleteReservation> &lease,
                                                         DeleteSize per_provider) {
    std::unique_lock<std::mutex> lock(mutex_);
    bool waited = false;
    while (!paused_ && Generation() == generation) {
        const auto now = Clock::now();
        DeleteDemand prefix;
        prefix.per_provider = per_provider;
        prefix.adaptive = true; // Only adaptive Trim uses this path.
        end = begin;
        for (; end < targets.size(); ++end) {
            if (!FitsNextLocked(DeleteSource::Trim, prefix, targets[end], true, now, nullptr)) {
                break;
            }
            prefix.Add(targets[end]);
        }
        if (end == begin) {
            return TrimResult::TooLarge;
        }
        if (auto accepted = TryReserveLocked(DeleteSource::Trim, prefix)) {
            lock.unlock();
            lease = std::move(accepted);
            return TrimResult::Accepted;
        }
        // Completions and lifecycle changes notify immediately. Also revisit cooldown
        // expiry and memory returned by a still-running multi-storage task.
        if (!waited) {
            ++trim_wait_count_;
            waited = true;
        }
        const auto wait_start = Clock::now();
        changed_.wait_for(lock, std::chrono::milliseconds(100));
        trim_wait_us_ += std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - wait_start).count();
    }
    return TrimResult::Cancelled;
}

bool DeleteAdmission::Accepting(uint64_t generation) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return !paused_ && generation == Generation();
}

void DeleteAdmission::SetPaused(bool value) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (value && !paused_) {
        ++resources->generation;
        for (auto it = buckets_.begin(); it != buckets_.end();) {
            auto &bucket = it->second;
            bucket.baseline = bucket.effective = Hard(it->first);
            bucket.effective_gauges.Set(bucket.effective);
            if (!bucket.used.locations) {
                it = buckets_.erase(it);
            } else {
                bucket.changed = bucket.cooldown = bucket.observe = {};
                bucket.interval = {};
                bucket.recovery_per_provider = {};
                bucket.success = false;
                ++it;
            }
        }
    }
    paused_ = value;
    changed_.notify_all();
}

bool DeleteReservation::Active() const { return generation == owner_->Generation(); }
DeleteReservation::~DeleteReservation() {
    if (charged_) {
        Finish();
    }
}

void DeleteAdmission::ReleaseLocked(DeleteReservation &lease, const DeleteSize &size, const std::string &key) {
    auto it = buckets_.find(key);
    if (it != buckets_.end()) {
        auto &b = it->second;
        SubSize(b.used, size);
        b.used_gauges.Set(b.used);
        if (!b.used.locations && b.interval.count() == 0 &&
            (b.providers.observed_at == Clock::time_point{} ||
             Clock::now() - b.providers.observed_at > kTopologyMaxAge)) {
            buckets_.erase(it);
        }
    }
    SubSize(used_[Index(lease.source)].size, size);
}

// Ordinary targets have already finished physical deletion and CAD. Keep only
// the adaptive storage batches that can still be outstanding after this worker exits.
void DeleteReservation::RetainStorageBatches(const std::set<std::string> &names) {
    std::lock_guard<std::mutex> lock(owner_->mutex_);
    if (!charged_) {
        return;
    }
    DeleteDemand remaining;
    for (const auto &name : names) {
        auto it = demand_.storages.find(name);
        if (it != demand_.storages.end()) {
            remaining.Add({name, it->second.bucket, it->second.size});
        }
    }
    DeleteSize released = demand_.size;
    SubSize(released, remaining.size);
    for (const auto &[key, total] : demand_.buckets) {
        auto amount = total;
        auto kept = remaining.buckets.find(key);
        if (kept != remaining.buckets.end()) {
            SubSize(amount, kept->second);
        }
        if (amount.locations) {
            owner_->ReleaseLocked(*this, amount, key);
            SubSize(released, amount);
        }
    }
    SubSize(owner_->used_[Index(source)].size, released);
    demand_ = std::move(remaining);
    owner_->changed_.notify_all();
}

void DeleteReservation::ReleaseStorage(const std::string &name) {
    std::lock_guard<std::mutex> lock(owner_->mutex_);
    auto it = demand_.storages.find(name);
    if (!charged_ || it == demand_.storages.end()) {
        return;
    }
    auto &part = it->second;
    owner_->ReleaseLocked(*this, part.size, part.bucket);
    SubSize(demand_.size, part.size);
    auto bucket = demand_.buckets.find(part.bucket);
    SubSize(bucket->second, part.size);
    if (!bucket->second.locations) {
        demand_.buckets.erase(bucket);
    }
    demand_.storages.erase(it);
    owner_->changed_.notify_all();
}

void DeleteReservation::Finish() {
    std::lock_guard<std::mutex> lock(owner_->mutex_);
    if (!charged_) {
        return;
    }
    if (protocol) {
        protocol->ReleaseUnused();
    }
    for (const auto &[key, size] : demand_.buckets) {
        owner_->ReleaseLocked(*this, size, key);
        SubSize(demand_.size, size);
    }
    auto &used = owner_->used_[Index(source)];
    SubSize(used.size, demand_.size);
    --used.requests;
    charged_ = false;
    owner_->changed_.notify_all();
}

void DeleteReservation::Feedback(const std::string &storage, uint64_t busy_ms) {
    std::lock_guard<std::mutex> lock(owner_->mutex_);
    auto part = demand_.storages.find(storage);
    if (!charged_ || !Active() || part == demand_.storages.end()) {
        return;
    }
    const auto &key = part->second.bucket;
    auto &bucket = owner_->buckets_.at(key);
    if (submitted_at_ <= bucket.changed) {
        return;
    }
    const auto now = Clock::now();
    if (busy_ms == 0) {
        if (now >= bucket.cooldown && bucket.interval.count() != 0) {
            bucket.success = true;
        }
    } else {
        // A late reply must not reinstall the submitting group's old limits.
        auto current = bucket.used;
        if (bucket.interval.count() == 0) {
            // Keep the pre-busy load as a floor for the recovery target, even if
            // a much smaller group is the first to check this endpoint again.
            const auto count = std::max<uint64_t>(1, ProviderCount(bucket.providers, now));
            const auto per_node = [count](uint64_t n) { return std::max<uint64_t>(1, n / count + (n % count != 0)); };
            bucket.recovery_per_provider = {per_node(current.locations), per_node(current.bytes)};
        } else {
            current = MinSize(bucket.effective, current);
        }
        bucket.effective = {std::max<uint64_t>(1, current.locations / 2), std::max<uint64_t>(1, current.bytes / 2)};
        bucket.effective_gauges.Set(bucket.effective);
        const auto room = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::time_point::max() - now).count();
        bucket.interval = std::chrono::milliseconds(std::min<uint64_t>(busy_ms, room / 2));
        bucket.changed = now;
        bucket.cooldown = now + bucket.interval;
        bucket.observe = bucket.cooldown + bucket.interval;
        bucket.success = false;
    }
    owner_->changed_.notify_all();
}

} // namespace kv_cache_manager
