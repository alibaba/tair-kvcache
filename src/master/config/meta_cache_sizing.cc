#include "src/master/config/meta_cache_sizing.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <limits>
#include <string_view>

#include "src/master/common/cache/sharded_cache.h"
#include "src/master/common/cgroup_memory.h"
#include "src/master/common/logger.h"
#include "src/master/common/memory_util.h"
#include "src/master/common/standard_uri.h"

namespace kv_cache_manager {
namespace {
constexpr int32_t kMaxShardBits = 19;
constexpr size_t kTargetShardMiB = 2;
constexpr uint64_t kScale = 1000000;
constexpr char kRenamedGroupRatio[] = "index_capacity_ratio was renamed to group_index_capacity_ratio";

template <typename T>
bool ParseNumber(const std::string &value, T &out, bool stored, const char *field) {
    T number{};
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, number);
    if (parsed.ec == std::errc{} && parsed.ptr == end && (stored || value.front() != '-')) {
        out = number;
        return true;
    }
    if (stored) {
        // Legacy GetParamAs kept the default on parse failure, including integer overflow.
        KVCM_LOG_WARN("using default for malformed stored index parameter %s", field);
        return true;
    }
    return false;
}

// StandardUri consumes raw keys. Detect escaped spellings without applying them to the index.
bool MatchesQueryKey(std::string_view key, std::string_view expected) {
    for (char ch : expected) {
        if (key.empty()) {
            return false;
        }
        if (key.front() == '%' && key.size() >= 3) {
            unsigned value = 0;
            const auto parsed = std::from_chars(key.data() + 1, key.data() + 3, value, 16);
            if (parsed.ptr != key.data() + 3 || value != static_cast<unsigned>(ch)) {
                return false;
            }
            key.remove_prefix(3);
        } else if (key.front() == ch) {
            key.remove_prefix(1);
        } else {
            return false;
        }
    }
    return key.empty();
}
} // namespace

GroupCacheBudget::GroupCacheBudget(const MetaCacheSizing &sizing) : sizing_(sizing) {}

MetaCacheSizing GroupCacheBudget::Sizing() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return sizing_;
}

MetaCacheSizing GroupCacheBudget::LiveSizing(const ShardedCacheBase &cache) const {
    // Read policy and LRU limits together so a concurrent resize cannot split this snapshot.
    std::lock_guard<std::mutex> lock(mutex_);
    auto live = sizing_;
    live.capacity_mib = cache.GetCapacity() / kCacheMiB;
    live.shard_bits = cache.GetNumShardBits();
    return live;
}

GroupCacheBudget::UsageSample GroupCacheBudget::Bind(const std::shared_ptr<Cache> &cache) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto expired = [](const auto &c) { return c.cache.expired(); };
    caches_.erase(std::remove_if(caches_.begin(), caches_.end(), expired), caches_.end());
    for (const auto &live : caches_) {
        if (live.cache.lock() == cache) {
            return live.usage_bytes;
        }
    }
    // The group may have been resized while this instance was being constructed.
    if (cache->GetCapacity() != sizing_.EffectiveCapacityBytes()) {
        cache->SetCapacityWithoutEviction(sizing_.EffectiveCapacityBytes());
    }
    caches_.push_back({cache, std::make_shared<std::atomic<size_t>>(0)});
    return caches_.back().usage_bytes;
}

bool GroupCacheBudget::HasLiveCaches() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return std::any_of(caches_.begin(), caches_.end(), [](const auto &c) { return !c.cache.expired(); });
}

size_t GroupCacheBudget::MeasureUsageLocked(bool sample) const {
    size_t total = 0;
    for (const auto &member : caches_) {
        if (auto cache = member.cache.lock()) {
            const auto usage = sample ? cache->SampleUsage() : cache->GetUsage();
            if (sample) {
                member.usage_bytes->store(usage, std::memory_order_relaxed);
            }
            total += std::min(usage, std::numeric_limits<size_t>::max() - total);
        }
    }
    return total;
}

size_t GroupCacheBudget::MeasureUsage() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return MeasureUsageLocked(/*sample=*/false);
}

void GroupCacheBudget::Update(const MetaCacheSizing &sizing) {
    std::lock_guard<std::mutex> lock(mutex_);
    sizing_ = sizing;
    // Each instance can use the entire allowance. The group watermarks govern their combined usage.
    const auto capacity = sizing.EffectiveCapacityBytes();
    for (const auto &member : caches_) {
        if (auto cache = member.cache.lock(); cache && cache->GetCapacity() != capacity) {
            cache->SetCapacityWithoutEviction(capacity);
        }
    }
    RefreshLocked();
}

size_t GroupCacheBudget::SnapshotGrowthLimit() const {
    std::lock_guard<std::mutex> lock(mutex_);
    const size_t capacity = sizing_.EffectiveCapacityBytes();
    const size_t used = MeasureUsageLocked(/*sample=*/false);
    // Keep half of the configured headroom for transient allocations and concurrent index activity.
    const size_t stop = kv_cache_manager::CapacityBytes(capacity, sizing_.index_stop_write_ratio);
    const size_t limit = capacity - (capacity - stop) / 2;
    return used < limit ? limit - used : 0;
}

void GroupCacheBudget::Refresh() {
    std::lock_guard<std::mutex> lock(mutex_);
    RefreshLocked();
}

void GroupCacheBudget::RefreshAfterPartialReclaim(uint64_t sample) {
    std::lock_guard<std::mutex> lock(mutex_);
    RefreshLocked(sample);
}

void GroupCacheBudget::RefreshLocked(uint64_t partial_sample) {
    const auto used = MeasureUsageLocked(/*sample=*/true);
    // A partial result may free nothing. Back off only for the original sample, never a newer scan or resize.
    const bool stalled = partial_sample != 0 && ReclaimSample() == partial_sample && used >= UsageBytes();
    usage_.store(used, std::memory_order_relaxed);
    if (!sizing_.enable_index_watermarks) {
        write_stopped_.store(false, std::memory_order_relaxed);
        reclaim_sample_.store(0, std::memory_order_release);
        return;
    }
    const auto capacity = sizing_.EffectiveCapacityBytes();
    const bool stopped = WriteStopped();
    const bool stop = stopped ? used > kv_cache_manager::CapacityBytes(capacity, sizing_.index_resume_write_ratio)
                              : used >= kv_cache_manager::CapacityBytes(capacity, sizing_.index_stop_write_ratio);
    const auto threshold = kv_cache_manager::CapacityBytes(capacity, sizing_.index_reclaim_ratio);
    if (stop != stopped) {
        write_stopped_.store(stop, std::memory_order_relaxed);
    }
    reclaim_sample_.store(!stalled && used >= threshold ? ++sample_id_ : 0, std::memory_order_release);
}

GroupCacheBudget::UsageSample MetaCacheBudget::Bind(const std::shared_ptr<Cache> &cache) {
    std::lock_guard<std::mutex> lock(mutex_);
    cache_ = cache;
    usage_bytes_ = cache ? group_->Bind(cache) : nullptr;
    return usage_bytes_;
}

bool MetaCacheBudget::HasIndexUsage() const {
    std::lock_guard<std::mutex> lock(mutex_);
    // Backfill can populate the LRU before the persisted key count is available.
    return !cache_.expired() && usage_bytes_ && usage_bytes_->load(std::memory_order_relaxed) != 0;
}

std::optional<MetaCacheSizing> MetaCacheBudget::LiveSizing() const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto cache = std::dynamic_pointer_cast<ShardedCacheBase>(cache_.lock());
    if (!cache) {
        return std::nullopt;
    }
    return group_->LiveSizing(*cache);
}

bool ParseCapacityRatio(const std::string &value, double &ratio) {
    if (value == "1") {
        ratio = 1;
        return true;
    }
    if (value.size() < 3 || value.size() > 8 || (value[0] != '0' && value[0] != '1') || value[1] != '.') {
        return false;
    }
    uint32_t units = value[0] == '1' ? kScale : 0;
    uint32_t weight = kScale / 10;
    for (size_t i = 2; i < value.size(); ++i) {
        if (value[i] < '0' || value[i] > '9') {
            return false;
        }
        units += (value[i] - '0') * weight;
        weight /= 10;
    }
    if (units == 0 || units > kScale) {
        return false;
    }
    ratio = static_cast<double>(units) / kScale;
    return true;
}

uint64_t CapacityBytes(uint64_t limit, double ratio) {
    // Split the product to keep exact decimal boundaries without overflowing uint64_t.
    const auto units = static_cast<uint64_t>(std::llround(ratio * kScale));
    return (limit / kScale) * units + (limit % kScale) * units / kScale;
}

bool ValidateCapacityQuery(const std::string &raw, std::string &error, bool stored) {
    // StandardUri retains only the last occurrence of a key.
    auto pos = raw.find('?');
    constexpr std::array<std::string_view, 7> keys{"capacity",
                                                   "num_shard_bits",
                                                   "group_index_capacity_ratio",
                                                   "index_reclaim_ratio",
                                                   "index_stop_write_ratio",
                                                   "index_resume_write_ratio",
                                                   "enable_index_watermarks"};
    std::array<bool, keys.size()> seen{};
    while (pos != std::string::npos) {
        const size_t begin = pos + 1;
        pos = raw.find('&', begin);
        const auto item = std::string_view(raw).substr(begin, pos - begin);
        const auto key = item.substr(0, item.find('='));
        if (!stored && MatchesQueryKey(key, "index_capacity_ratio")) {
            error = kRenamedGroupRatio;
            return false;
        }
        if (MatchesQueryKey(key, "max_total_index_capacity_ratio")) {
            if (stored && key != "max_total_index_capacity_ratio") {
                KVCM_LOG_WARN("ignoring escaped stored index parameter max_total_index_capacity_ratio");
                continue;
            }
            error = "max_total_index_capacity_ratio belongs in the Master startup configuration";
            return false;
        }
        for (size_t i = 0; i < keys.size(); ++i) {
            if (!MatchesQueryKey(key, keys[i])) {
                continue;
            }
            if (stored && key != keys[i]) {
                KVCM_LOG_WARN("ignoring escaped stored index parameter %s", keys[i].data());
                break;
            }
            if (!stored && (key != keys[i] || seen[i])) {
                error = std::string(keys[i]) + " must appear once as an unescaped key";
                return false;
            }
            if (seen[i]) {
                KVCM_LOG_WARN("using last value for duplicate stored index parameter %s", keys[i].data());
            }
            seen[i] = true;
            break;
        }
    }
    return true;
}

namespace {
std::optional<MetaCacheSizing> ParsePolicy(const StandardUri &uri, bool stored, std::string &error) {
    MetaCacheSizing sizing;
    if (uri.HasParam("enable_index_watermarks")) {
        const auto value = uri.GetParam("enable_index_watermarks");
        if (value != "true" && value != "false") {
            error = "enable_index_watermarks must be true or false";
            return std::nullopt;
        }
        sizing.enable_index_watermarks = value == "true";
    }
    for (const auto &[name, ratio] : {std::pair{"index_reclaim_ratio", &sizing.index_reclaim_ratio},
                                      std::pair{"index_stop_write_ratio", &sizing.index_stop_write_ratio},
                                      std::pair{"index_resume_write_ratio", &sizing.index_resume_write_ratio}}) {
        if (uri.HasParam(name) && !ParseCapacityRatio(uri.GetParam(name), *ratio)) {
            error = std::string(name) + " must be a decimal in (0, 1] with at most 6 decimal places";
            return std::nullopt;
        }
    }
    if (sizing.index_reclaim_ratio > sizing.index_resume_write_ratio ||
        sizing.index_resume_write_ratio >= sizing.index_stop_write_ratio) {
        error = "expected index_reclaim_ratio <= index_resume_write_ratio < index_stop_write_ratio";
        return std::nullopt;
    }
    const auto capacity = uri.GetParam("capacity");
    sizing.capacity_auto = !uri.HasParam("capacity") || capacity == "auto";
    // Read the old spelling only from existing registry entries. Never silently reset their budget to 75%.
    const bool legacy_ratio = uri.HasParam("index_capacity_ratio");
    if (legacy_ratio && (!stored || uri.HasParam("group_index_capacity_ratio"))) {
        error = kRenamedGroupRatio;
        return std::nullopt;
    }
    const char *ratio_key = legacy_ratio ? "index_capacity_ratio" : "group_index_capacity_ratio";
    if (uri.HasParam(ratio_key) && !ParseCapacityRatio(uri.GetParam(ratio_key), sizing.group_index_capacity_ratio)) {
        if (!stored || sizing.capacity_auto) {
            error = "group_index_capacity_ratio must be a decimal in (0, 1] with at most 6 decimal places";
            return std::nullopt;
        }
        KVCM_LOG_WARN("ignoring malformed stored group_index_capacity_ratio for fixed capacity");
    }
    if (!sizing.capacity_auto &&
        (!ParseNumber(capacity, sizing.capacity_mib, stored, "capacity") || !sizing.capacity_mib ||
         sizing.capacity_mib > std::numeric_limits<size_t>::max() / kCacheMiB)) {
        error = "invalid local cache capacity in MiB";
        return std::nullopt;
    }
    const auto bits = uri.GetParam("num_shard_bits");
    sizing.num_shard_bits_auto = !uri.HasParam("num_shard_bits") || bits == "auto";
    if (!sizing.num_shard_bits_auto &&
        (!ParseNumber(bits, sizing.shard_bits, stored, "num_shard_bits") || sizing.shard_bits < 0 ||
         sizing.shard_bits > kMaxShardBits)) {
        error = "invalid local cache num_shard_bits, expected 0..19 or auto";
        return std::nullopt;
    }
    return sizing;
}
} // namespace

std::optional<MetaCacheSizing> ParseSizingPolicy(const StandardUri &uri, std::string &error) {
    return ParsePolicy(uri, false, error);
}

std::optional<MetaCacheSizing> ParseStoredSizingPolicy(const StandardUri &uri, std::string &error) {
    return ParsePolicy(uri, true, error);
}

uint64_t ReadHostMemoryBytes() {
    uint64_t bytes = 0;
    if (!ReadSystemTotalMemoryBytes(kProcMemInfoPath, bytes)) {
        KVCM_LOG_WARN("failed to read system MemTotal from %s, skipping host memory limits", kProcMemInfoPath);
    }
    return bytes;
}

std::optional<uint64_t> CacheMemoryLimitBytes(std::optional<uint64_t> cgroup_bytes, uint64_t total_memory_bytes) {
    if (cgroup_bytes) {
        return total_memory_bytes ? std::min(*cgroup_bytes, total_memory_bytes) : *cgroup_bytes;
    }
    // Without a visible cgroup limit, MemTotal may describe the entire Kubernetes node.
    if (!total_memory_bytes || IsKubernetesEnvironment()) {
        return std::nullopt;
    }
    return total_memory_bytes;
}

std::optional<MetaCacheSizing>
CalculateSizing(MetaCacheSizing sizing, std::optional<uint64_t> memory_bytes, std::string &error) {
    if (sizing.capacity_auto) {
        const uint64_t budget = memory_bytes ? CapacityBytes(*memory_bytes, sizing.group_index_capacity_ratio) / kCacheMiB
                                             : META_LOCAL_BACKEND_DEFAULT_CAPACITY;
        if (budget == 0 || budget > std::numeric_limits<size_t>::max() / kCacheMiB) {
            error = "effective memory limit and group_index_capacity_ratio yield an invalid local cache capacity";
            return std::nullopt;
        }
        sizing.capacity_mib = static_cast<size_t>(budget);
    }
    if (!memory_bytes) {
        KVCM_LOG_WARN("No usable memory limit, using %s index capacity=%zu MiB and skipping total budget check",
                      sizing.capacity_auto ? "default" : "fixed",
                      sizing.capacity_mib);
    }
    if (sizing.num_shard_bits_auto) {
        sizing.shard_bits = 0;
        const auto target = sizing.capacity_mib / kTargetShardMiB;
        for (size_t count = target; count > 1 && sizing.shard_bits < kMaxShardBits; count >>= 1) {
            ++sizing.shard_bits;
        }
    }
    return sizing;
}

std::optional<MetaCacheSizing> ResolveMetaCacheSizing(const StandardUri &uri,
                                                      MemoryLimitProbe probe,
                                                      uint64_t total_memory_bytes) {
    std::string error;
    const auto policy = ParseSizingPolicy(uri, error);
    if (!policy) {
        KVCM_LOG_ERROR("%s", error.c_str());
        return std::nullopt;
    }
    const auto limit = probe ? probe() : DetectContainerMemoryLimit(total_memory_bytes);
    const auto memory = CacheMemoryLimitBytes(limit, total_memory_bytes);
    const auto sizing = CalculateSizing(*policy, memory, error);
    if (!sizing) {
        KVCM_LOG_ERROR("%s", error.c_str());
        return std::nullopt;
    }
    const auto allowed = memory ? CapacityBytes(*memory, kDefaultMaxTotalIndexCapacityRatio) : UINT64_MAX;
    if (sizing->EffectiveCapacityBytes() > allowed) {
        KVCM_LOG_ERROR("standalone LRU capacity budget exceeded: requested=%zu MiB, allowed=%lu MiB",
                       sizing->capacity_mib,
                       allowed / kCacheMiB);
        return std::nullopt;
    }
    return sizing;
}

} // namespace kv_cache_manager
