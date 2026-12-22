#include "src/master/manager/delete_admission.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string_view>

#include "src/master/common/standard_uri.h"
#include "src/master/config/instance_group.h"
#include "src/master/data_storage/data_storage_manager.h"
#include "src/master/data_storage/storage_config.h"

namespace kv_cache_manager {
namespace {
using Clock = std::chrono::steady_clock;

constexpr auto kIdleBucketPruneInterval = std::chrono::seconds(30);

uint64_t Sum(uint64_t a, uint64_t b) { return a + std::min(b, std::numeric_limits<uint64_t>::max() - a); }
DeleteSize MinSize(DeleteSize a, DeleteSize b) {
    return {std::min(a.locations, b.locations), std::min(a.bytes, b.bytes)};
}
double NormalizeScale(double scale) { return (std::isfinite(scale) && scale > 0.0) ? scale : 1.0; }
double NormalizeDecayFactor(double decay) {
    if (!std::isfinite(decay) || decay <= 0.0) {
        return ReclaimScale::kDefaultDecayFactor;
    }
    return std::clamp(decay, ReclaimScale::kMinDecayFactor, ReclaimScale::kMaxDecayFactor);
}
uint64_t DecayDimension(uint64_t current, uint64_t base, double factor) {
    const uint64_t floor = std::max<uint64_t>(1, base / 2);
    if (current <= floor) {
        return std::max<uint64_t>(1, current);
    }
    const long double eps = std::min<long double>(1e-3L, static_cast<long double>(current) * 1e-13L);
    const long double scaled = static_cast<long double>(current) * static_cast<long double>(factor) + eps;
    const uint64_t decayed =
        scaled >= static_cast<long double>(current) ? current - 1 : static_cast<uint64_t>(std::floor(scaled));
    return std::max<uint64_t>(floor, decayed);
}
uint64_t RecoverDimension(uint64_t current, uint64_t base, double factor) {
    if (current >= base || factor <= 0.0 || factor >= 1.0) {
        return base;
    }
    const long double eps = std::min<long double>(1e-3L, static_cast<long double>(current) * 1e-13L);
    const long double grown = static_cast<long double>(current) / static_cast<long double>(factor) - eps;
    if (grown >= static_cast<long double>(base)) {
        return base;
    }
    const auto recovered = static_cast<uint64_t>(std::ceil(grown));
    return std::min<uint64_t>(base, std::max<uint64_t>(current + 1, recovered));
}
uint64_t ScaleDimension(uint64_t base, double scale, uint64_t hard) {
    if (hard == 0 || base == 0) {
        return 0;
    }
    const double factor = NormalizeScale(scale);
    const long double product = static_cast<long double>(base) * static_cast<long double>(factor);
    if (product >= static_cast<long double>(hard)) {
        return hard;
    }
    const auto rounded = static_cast<uint64_t>(product + 0.5L);
    return std::min(hard, std::max<uint64_t>(1, rounded));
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

ReclaimScale ReclaimWindowScale(const InstanceGroup *group) {
    ReclaimScale scale;
    if (group) {
        if (const double locations = group->adaptive_reclaim_locations_scale();
            std::isfinite(locations) && locations > 0.0) {
            scale.locations = locations;
        }
        if (const double bytes = group->adaptive_reclaim_bytes_scale(); std::isfinite(bytes) && bytes > 0.0) {
            scale.bytes = bytes;
        }
        if (const double decay = group->adaptive_reclaim_decay_factor();
            std::isfinite(decay) && decay >= ReclaimScale::kMinDecayFactor && decay <= ReclaimScale::kMaxDecayFactor) {
            scale.decay_factor = decay;
        }
    }
    return scale;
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
        part.capacity_source = target.capacity_source;
        part.adaptive_backend = target.adaptive_backend;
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
    if (IsEventReportStorageType(loc.type())) {
        if (source == DeleteSource::Reclaimer) {
            cost.bucket = "group/" + std::to_string(static_cast<int>(type)) + "/" + group;
        }
        return cost;
    }
    uint64_t validated_total = 0;
    const bool has_validated_total = loc.GetValidatedTotalSize(validated_total);
    if (has_validated_total) {
        cost.size.bytes = validated_total;
    }
    const bool adaptive = selected.adaptive;
    std::string scratch;
    std::string_view last_host;
    const size_t spec_count = loc.SpecCount();
    for (size_t i = 0; i < spec_count; ++i) {
        const bool need_host = !cost.adaptive_backend;
        if (has_validated_total && !need_host) {
            break;
        }
        uint64_t bytes = 0;
        std::string_view hostname;
        if ((!has_validated_total && !loc.TryGetSpecSize(i, bytes)) ||
            (need_host && !loc.TryGetSpecHostName(i, hostname))) {
            const std::string_view uri_view = loc.SpecUriView(i, scratch);
            if (!has_validated_total) {
                bytes = 0;
                StandardUri::ExtractValidParamAs<uint64_t>(uri_view, "size", bytes);
            }
            if (need_host && !StandardUri::ExtractHostName(uri_view, hostname)) {
                hostname = {};
            }
        }
        if (!has_validated_total) {
            cost.size.bytes = Sum(cost.size.bytes, bytes);
        }
        if (!need_host || hostname.empty() || hostname == last_host) {
            continue;
        }
        auto cached = selected.describe_cache.find(hostname);
        if (cached == selected.describe_cache.end()) {
            std::string host(hostname);
            const auto known = selected.storages.find(host);
            if (known != selected.storages.end()) {
                std::string bucket = known->second.adaptive_backend && known->second.bucket.empty()
                                         ? "storage/" + host
                                         : known->second.bucket;
                cached =
                    selected.describe_cache
                        .emplace(std::move(host),
                                 DeleteDemand::CachedStorage{
                                     std::move(bucket), known->second.capacity_source, known->second.adaptive_backend})
                        .first;
            } else {
                const auto backend = storage_ ? storage_->GetDataStorageBackend(host) : nullptr;
                const bool is_adaptive = backend && backend->SupportsAdaptiveReclaim();
                std::string bucket = is_adaptive ? "storage/" + host : std::string{};
                cached =
                    selected.describe_cache
                        .emplace(std::move(host),
                                 DeleteDemand::CachedStorage{std::move(bucket),
                                                             is_adaptive ? std::weak_ptr<DataStorageBackend>(backend)
                                                                         : std::weak_ptr<DataStorageBackend>{},
                                                             is_adaptive})
                        .first;
            }
        }
        // Borrow from the stable std::map key rather than scratch.
        last_host = cached->first;
        if (cached->second.adaptive_backend) {
            cost.storage = cached->first;
            cost.adaptive_backend = true;
            // Protocol identity and retry memory are independent of the pacing window.
            cost.capacity_source = cached->second.capacity_source;
            if (adaptive) {
                cost.bucket = cached->second.bucket;
            }
        }
    }
    if ((!adaptive || !cost.adaptive_backend) && source == DeleteSource::Reclaimer) {
        cost.bucket = "group/" + std::to_string(static_cast<int>(type)) + "/" + group;
    }
    if (cost.adaptive_backend) {
        cost.retry_bytes = FreeBusyTask::RecordBytes(loc, instance_length);
    }
    return cost;
}

DeleteSize DeleteAdmission::Hard(const std::string &) const { return limits.reclaimer_per_group_type; }

DeleteSize
DeleteAdmission::Baseline(const std::string &key, const StorageReclaimCapacity &capacity, ReclaimScale scale) const {
    const auto hard = Hard(key);
    if (key.compare(0, 6, "group/") == 0) {
        return hard;
    }
    if (!capacity.reported) {
        // When a backend does not report dynamic capacity, treat baseline as unlimited up to hard limits,
        // while still honoring an explicit scale-down factor (< 1.0) on the hard ceiling.
        return {ScaleDimension(hard.locations, std::min(1.0, NormalizeScale(scale.locations)), hard.locations),
                ScaleDimension(hard.bytes, std::min(1.0, NormalizeScale(scale.bytes)), hard.bytes)};
    }
    if (capacity.max_inflight_locations == 0 || capacity.max_inflight_bytes == 0) {
        // A confirmed zero-capacity report on either dimension admits only a single probe Location.
        const uint64_t probe_bytes =
            capacity.max_inflight_bytes > 0
                ? ScaleDimension(capacity.max_inflight_bytes, scale.bytes, hard.bytes)
                : ScaleDimension(hard.bytes, std::min(1.0, NormalizeScale(scale.bytes)), hard.bytes);
        return {1, probe_bytes};
    }
    return {ScaleDimension(capacity.max_inflight_locations, scale.locations, hard.locations),
            ScaleDimension(capacity.max_inflight_bytes, scale.bytes, hard.bytes)};
}

const DeleteSourceLimit &DeleteAdmission::SourceLimit(DeleteSource source, bool adaptive) const {
    return (adaptive ? limits.sources : limits.compatibility_sources)[Index(source)];
}

uint64_t DeleteAdmission::RemainingRequests(DeleteSource source, bool adaptive) const {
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
                                       bool adaptive,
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
    if (now >= next_idle_prune_) {
        for (auto it = buckets_.begin(); it != buckets_.end();) {
            const auto &b = it->second;
            if (!b.used.locations && b.interval.count() == 0 &&
                (b.capacity.observed_at == Clock::time_point{} ||
                 now - b.capacity.observed_at > kIdleBucketPruneInterval)) {
                it = buckets_.erase(it);
            } else {
                ++it;
            }
        }
        next_idle_prune_ = now + kIdleBucketPruneInterval;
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

void DeleteAdmission::ObserveCapacityLocked(const DeleteTargetCost &target, Clock::time_point now) {
    if (target.bucket.empty() || target.bucket.compare(0, 6, "group/") == 0) {
        return;
    }
    auto &bucket = GetBucketLocked(target.bucket, now);
    bucket.adaptive = true;
    if (const auto backend = target.capacity_source.lock()) {
        bucket.capacity = backend->GetReclaimCapacity();
    }
}

DeleteSize
DeleteAdmission::RefreshWindow(const std::string &key, Bucket &b, ReclaimScale scale, Clock::time_point now) {
    if (!b.adaptive) {
        return Hard(key);
    }
    scale = {NormalizeScale(scale.locations), NormalizeScale(scale.bytes), NormalizeDecayFactor(scale.decay_factor)};
    const auto group_limit = Baseline(key, b.capacity, scale);
    if (b.interval.count() == 0) {
        b.last_scale = scale;
        b.has_last_scale = true;
        // Display the current caller's cap without changing the shared window.
        b.effective_gauges.Set(group_limit);
        return group_limit;
    }

    // Groups checking the storage during recovery can raise its target, never reset its progress.
    auto &peak = b.recovery_scale;
    peak.locations = std::max(peak.locations, scale.locations);
    peak.bytes = std::max(peak.bytes, scale.bytes);
    b.baseline = Baseline(key, b.capacity, peak);
    const auto &base = b.baseline;
    b.effective = MinSize(b.effective, base);
    if (b.success && now >= b.observe) {
        const double factor =
            scale.decay_factor >= ReclaimScale::kMaxDecayFactor ? ReclaimScale::kMaxDecayFactor : b.decay_factor;
        b.effective = {RecoverDimension(b.effective.locations, base.locations, factor),
                       RecoverDimension(b.effective.bytes, base.bytes, factor)};
        b.changed = now;
        b.success = false;
        if (b.effective.locations == base.locations && b.effective.bytes == base.bytes) {
            b.interval = std::chrono::milliseconds::zero();
            b.recovery_scale = {0.0, 0.0};
            b.decay_factor = ReclaimScale::kDefaultDecayFactor;
            b.last_scale = scale;
            b.has_last_scale = true;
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
                                       ReclaimScale scale,
                                       bool empty,
                                       Clock::time_point now,
                                       DeleteBlockReason *reason) {
    const auto it = buckets_.find(key);
    if (it == buckets_.end()) {
        return Fits({}, wanted, Hard(key));
    }
    auto &bucket = it->second;
    const auto effective = RefreshWindow(key, bucket, scale, now);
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
                                     DeleteBlockReason *reason,
                                     bool observe_capacity) {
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
    if (observe_capacity && !next.storage.empty() && !selected.storages.count(next.storage)) {
        ObserveCapacityLocked(next, now);
    }
    return FitsBucketLocked(source, next.bucket, wanted, selected.scale, empty, now, reason);
}

DeleteAdmission::BatchAppender::BatchAppender(DeleteAdmission &admission, DeleteSource source, DeleteDemand &selected)
    : admission_(admission), source_(source), selected_(selected), lock_(admission.mutex_), now_(Clock::now()) {}

bool DeleteAdmission::BatchAppender::TryAppend(const DeleteTargetCost &cost,
                                               DeleteBlockReason *reason,
                                               bool *fits_alone) {
    const bool observe = !cost.storage.empty() && !selected_.storages.count(cost.storage) &&
                         observed_storages_.insert(cost.storage).second;
    if (admission_.paused_ || !admission_.FitsNextLocked(source_, selected_, cost, false, now_, reason, observe)) {
        if (fits_alone) {
            // A single Location may exceed the temporary byte ceiling once the bucket drains.
            *fits_alone =
                admission_.FitsSourceLocked(source_, selected_.adaptive, cost.size, cost.retry_bytes, true, nullptr) &&
                (cost.bucket.empty() || Fits({}, cost.size, admission_.Hard(cost.bucket)));
        }
        return false;
    }
    selected_.Add(cost);
    return true;
}

bool DeleteAdmission::TryAppend(DeleteSource source,
                                DeleteDemand &selected,
                                const DeleteTargetCost &cost,
                                DeleteBlockReason *reason,
                                bool *fits_alone) {
    BatchAppender appender(*this, source, selected);
    return appender.TryAppend(cost, reason, fits_alone);
}

DeleteReservation::DeleteReservation(std::shared_ptr<DeleteAdmission> owner,
                                     DeleteSource src,
                                     DeleteDemand demand,
                                     std::shared_ptr<FreeBusyTask> task)
    : source(src)
    , adaptive(demand.adaptive)
    , generation(owner->Generation())
    , protocol(std::move(task))
    , owner_(std::move(owner))
    , demand_(std::move(demand))
    , submitted_at_(Clock::now()) {
    // A partially confirmed GC replay must reuse the storage identities at admission.
    if (source != DeleteSource::GC) {
        demand_.describe_cache.clear();
    }
    for (const auto &[name, part] : demand_.storages) {
        if (part.adaptive_backend) {
            adaptive_storages_.emplace(name, part.capacity_source);
        }
    }
}

bool DeleteReservation::UsesAdaptiveBackend(const CacheLocation &location) const {
    if (adaptive_storages_.empty() || !location.HasSpecs()) {
        return false;
    }
    std::string scratch;
    std::string_view last_host;
    const size_t spec_count = location.SpecCount();
    for (size_t i = 0; i < spec_count; ++i) {
        std::string_view host;
        const bool fast_host = location.TryGetSpecHostName(i, host);
        if ((!fast_host && !StandardUri::ExtractHostName(location.SpecUriView(i, scratch), host)) || host.empty() ||
            host == last_host) {
            continue;
        }
        if (adaptive_storages_.find(host) != adaptive_storages_.end()) {
            return true;
        }
        if (fast_host) {
            last_host = host;
        }
    }
    return false;
}

std::weak_ptr<DataStorageBackend> DeleteReservation::ExpectedBackend(const std::string &storage) const {
    const auto it = adaptive_storages_.find(storage);
    return it != adaptive_storages_.end() ? it->second : std::weak_ptr<DataStorageBackend>{};
}

std::shared_ptr<DeleteReservation>
DeleteAdmission::TryReserveLocked(DeleteSource source, const DeleteDemand &demand, DeleteBlockReason *reason) {
    if (!FitsSourceLocked(source, demand.adaptive, demand.size, demand.retry_bytes, false, reason)) {
        return {};
    }
    const auto now = Clock::now();
    for (const auto &[name, part] : demand.storages) {
        ObserveCapacityLocked(part, now);
    }
    for (const auto &[key, size] : demand.buckets) {
        if (key.compare(0, 6, "group/") != 0) {
            GetBucketLocked(key, now).adaptive = true;
        }
        if (!FitsBucketLocked(source, key, size, demand.scale, false, now, reason)) {
            return {};
        }
    }
    auto task = demand.retry_bytes
                    ? std::make_shared<FreeBusyTask>(resources, limits.initial_backoff_ms, limits.max_backoff_ms)
                    : nullptr;
    auto lease = std::shared_ptr<DeleteReservation>(new DeleteReservation(shared_from_this(), source, demand, task));
    if (task) {
        if (demand.adaptive) {
            task->on_feedback = [weak = std::weak_ptr<DeleteReservation>(lease)](const std::string &name,
                                                                                 uint64_t busy_ms) {
                if (auto reservation = weak.lock()) {
                    reservation->Feedback(name, busy_ms);
                }
            };
        }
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
                                                         ReclaimScale scale,
                                                         bool adaptive) {
    std::unique_lock<std::mutex> lock(mutex_);
    bool waited = false;
    while (!paused_ && Generation() == generation) {
        const auto now = Clock::now();
        DeleteDemand prefix;
        prefix.scale = scale;
        prefix.adaptive = adaptive;
        // Fixed Trim can make progress while another source holds part of the retry budget.
        // Always try the first target so temporary pressure waits instead of returning TooLarge.
        const auto retry_budget = adaptive ? 0 : resources->memory_limit - resources->reserved.load();
        end = begin;
        for (; end < targets.size(); ++end) {
            if (!FitsNextLocked(DeleteSource::Trim, prefix, targets[end], true, now, nullptr) ||
                (!adaptive && end != begin && Sum(prefix.retry_bytes, targets[end].retry_bytes) > retry_budget)) {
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
    if (value != paused_) {
        ++resources->generation;
    }
    if (value && !paused_) {
        for (auto it = buckets_.begin(); it != buckets_.end();) {
            auto &bucket = it->second;
            bucket.baseline = bucket.effective = Hard(it->first);
            bucket.effective_gauges.Set(bucket.effective);
            if (!bucket.used.locations) {
                it = buckets_.erase(it);
            } else {
                bucket.changed = bucket.cooldown = bucket.observe = {};
                bucket.interval = {};
                bucket.last_scale = {};
                bucket.has_last_scale = false;
                bucket.recovery_scale = {0.0, 0.0};
                bucket.decay_factor = ReclaimScale::kDefaultDecayFactor;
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
            (b.capacity.observed_at == Clock::time_point{} ||
             Clock::now() - b.capacity.observed_at > kIdleBucketPruneInterval)) {
            buckets_.erase(it);
        }
    }
    SubSize(used_[Index(lease.source)].size, size);
}

void DeleteReservation::RetainReplayTargets(const std::vector<const CacheLocation *> &targets, size_t instance_length) {
    // Only the admission worker owns the reservation until it submits the delayed task.
    DeleteDemand remaining;
    remaining.adaptive = adaptive;
    remaining.scale = demand_.scale;
    for (const auto *loc : targets) {
        remaining.Add(owner_->Describe(*loc, instance_length, source, {}, demand_));
    }
    std::lock_guard<std::mutex> lock(owner_->mutex_);
    if (protocol) {
        protocol->resources->reserved.fetch_sub(protocol->unassigned - remaining.retry_bytes);
        protocol->unassigned = remaining.retry_bytes;
    }
    RetainLocked(std::move(remaining));
}

// Ordinary targets have already finished physical deletion and CAD. Keep only
// the adaptive storage batches that can still be outstanding after this worker exits.
void DeleteReservation::RetainStorageBatches(const std::set<std::string> &names) {
    std::lock_guard<std::mutex> lock(owner_->mutex_);
    if (!charged_) {
        return;
    }
    DeleteDemand remaining;
    remaining.adaptive = demand_.adaptive;
    remaining.scale = demand_.scale;
    for (const auto &name : names) {
        auto it = demand_.storages.find(name);
        if (it != demand_.storages.end()) {
            remaining.Add(
                {name, it->second.bucket, it->second.size, 0, it->second.capacity_source, it->second.adaptive_backend});
        }
    }
    RetainLocked(std::move(remaining));
}

void DeleteReservation::RetainLocked(DeleteDemand remaining) {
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
    if (auto bucket = demand_.buckets.find(part.bucket); bucket != demand_.buckets.end()) {
        SubSize(bucket->second, part.size);
        if (!bucket->second.locations) {
            demand_.buckets.erase(bucket);
        }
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
    if (!adaptive || !charged_ || !Active() || part == demand_.storages.end()) {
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
        const double factor = NormalizeDecayFactor(demand_.scale.decay_factor);
        if (factor >= ReclaimScale::kMaxDecayFactor) {
            return;
        }
        DeleteSize current{};
        if (bucket.interval.count() == 0) {
            // Anchor initial decay at the latest configured group window while keeping
            // pre-busy in-flight load as a floor when multiple groups share one storage.
            const auto hard = owner_->Hard(key);
            const uint64_t base_locs = bucket.capacity.reported && bucket.capacity.max_inflight_locations > 0
                                           ? bucket.capacity.max_inflight_locations
                                           : std::max<uint64_t>(1, hard.locations);
            const uint64_t base_bytes = bucket.capacity.reported && bucket.capacity.max_inflight_bytes > 0
                                            ? bucket.capacity.max_inflight_bytes
                                            : std::max<uint64_t>(1, hard.bytes);
            const double used_loc_scale =
                static_cast<double>(std::max<uint64_t>(1, bucket.used.locations)) / static_cast<double>(base_locs);
            const double used_byte_scale =
                static_cast<double>(std::max<uint64_t>(1, bucket.used.bytes)) / static_cast<double>(base_bytes);
            const ReclaimScale reference = bucket.has_last_scale ? bucket.last_scale
                                                                 : ReclaimScale{NormalizeScale(demand_.scale.locations),
                                                                                NormalizeScale(demand_.scale.bytes)};
            bucket.recovery_scale = {std::max(reference.locations, used_loc_scale),
                                     std::max(reference.bytes, used_byte_scale)};
            bucket.baseline = owner_->Baseline(key, bucket.capacity, bucket.recovery_scale);
            current = bucket.baseline;
        } else {
            bucket.baseline = owner_->Baseline(key, bucket.capacity, bucket.recovery_scale);
            current = MinSize(bucket.effective, bucket.baseline);
        }
        bucket.decay_factor = factor;
        bucket.effective = {DecayDimension(current.locations, bucket.baseline.locations, factor),
                            DecayDimension(current.bytes, bucket.baseline.bytes, factor)};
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
