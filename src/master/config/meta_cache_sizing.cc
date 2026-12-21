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

void MetaCacheBudget::Bind(const std::shared_ptr<Cache> &cache) {
    std::lock_guard<std::mutex> lock(mutex_);
    cache_ = cache;
}

std::optional<size_t> MetaCacheBudget::LiveCapacityBytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (const auto cache = cache_.lock()) {
        return cache->GetCapacity();
    }
    return std::nullopt;
}

std::optional<MetaCacheSizing> MetaCacheBudget::LiveSizing() const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto cache = std::dynamic_pointer_cast<ShardedCacheBase>(cache_.lock());
    if (!cache) {
        return std::nullopt; // An admission reservation is not a running LRU.
    }
    auto live = sizing_;
    live.effective_capacity_bytes = cache->GetCapacity();
    live.capacity_mib = live.effective_capacity_bytes / kCacheMiB;
    live.shard_bits = cache->GetNumShardBits();
    return live;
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
    constexpr std::array<std::string_view, 3> keys{"capacity", "num_shard_bits", "capacity_ratio"};
    std::array<bool, keys.size()> seen{};
    while (pos != std::string::npos) {
        const size_t begin = pos + 1;
        pos = raw.find('&', begin);
        const auto item = std::string_view(raw).substr(begin, pos - begin);
        const auto key = item.substr(0, item.find('='));
        if (MatchesQueryKey(key, "max_total_capacity_ratio")) {
            if (stored && key != "max_total_capacity_ratio") {
                KVCM_LOG_WARN("ignoring escaped stored index parameter max_total_capacity_ratio");
                continue;
            }
            error = "max_total_capacity_ratio belongs in the Master startup configuration";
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
    const auto capacity = uri.GetParam("capacity");
    sizing.capacity_auto = capacity == "auto";
    if (uri.HasParam("capacity_ratio") && !ParseCapacityRatio(uri.GetParam("capacity_ratio"), sizing.capacity_ratio)) {
        if (!stored || sizing.capacity_auto) {
            error = "capacity_ratio must be a decimal in (0, 1] with at most 6 decimal places";
            return std::nullopt;
        }
        KVCM_LOG_WARN("ignoring malformed stored capacity_ratio for fixed capacity");
    }
    if (!sizing.capacity_auto && uri.HasParam("capacity") &&
        (!ParseNumber(capacity, sizing.capacity_mib, stored, "capacity") || !sizing.capacity_mib ||
         sizing.capacity_mib > std::numeric_limits<size_t>::max() / kCacheMiB)) {
        error = "invalid local cache capacity in MiB";
        return std::nullopt;
    }
    const auto bits = uri.GetParam("num_shard_bits");
    sizing.num_shard_bits_auto = bits == "auto";
    if (!sizing.num_shard_bits_auto && uri.HasParam("num_shard_bits") &&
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

uint64_t CacheMemoryLimitBytes(uint64_t cgroup_bytes, uint64_t total_memory_bytes) noexcept {
    return total_memory_bytes == 0 ? cgroup_bytes : std::min(cgroup_bytes, total_memory_bytes);
}

size_t ClampCacheCapacityBytes(size_t configured_bytes, uint64_t total_memory_bytes) noexcept {
    if (total_memory_bytes == 0) {
        return configured_bytes;
    }
    constexpr double kMaxHostMemoryRatio = 0.85;
    const auto max_bytes = std::max<uint64_t>(1, CapacityBytes(total_memory_bytes, kMaxHostMemoryRatio));
    return std::min<uint64_t>(configured_bytes, max_bytes);
}

std::optional<MetaCacheSizing> CalculateSizing(MetaCacheSizing sizing,
                                               std::optional<uint64_t> limit,
                                               std::string &error,
                                               uint64_t total_memory_bytes) {
    if (sizing.capacity_auto) {
        if (!limit) {
            error = "capacity=auto requires a finite cgroup memory limit, configure capacity in MiB";
            return std::nullopt;
        }
        const auto memory_bytes = CacheMemoryLimitBytes(*limit, total_memory_bytes);
        const uint64_t budget = CapacityBytes(memory_bytes, sizing.capacity_ratio) / kCacheMiB;
        if (budget == 0 || budget > std::numeric_limits<size_t>::max() / kCacheMiB) {
            error = "effective memory limit and capacity_ratio yield an invalid local cache capacity";
            return std::nullopt;
        }
        sizing.capacity_mib = static_cast<size_t>(budget);
    }
    sizing.effective_capacity_bytes = ClampCacheCapacityBytes(sizing.capacity_mib * kCacheMiB, total_memory_bytes);
    if (sizing.num_shard_bits_auto) {
        sizing.shard_bits = 0;
        const auto target = sizing.effective_capacity_bytes / (kTargetShardMiB * kCacheMiB);
        for (size_t count = target; count > 1 && sizing.shard_bits < kMaxShardBits; count >>= 1) {
            ++sizing.shard_bits;
        }
    }
    return sizing;
}

std::optional<MetaCacheSizing> ResolveMetaCacheSizing(const StandardUri &uri,
                                                      MemoryLimitProbe probe,
                                                      uint64_t total_memory_bytes) {
    std::optional<uint64_t> limit;
    if (uri.GetParam("capacity") == "auto") {
        limit = probe ? probe() : DetectCgroupMemoryLimit();
    }
    std::string error;
    const auto policy = ParseSizingPolicy(uri, error);
    auto sizing = policy ? CalculateSizing(*policy, limit, error, total_memory_bytes) : std::nullopt;
    if (!sizing) {
        KVCM_LOG_ERROR("%s", error.c_str());
    }
    return sizing;
}

} // namespace kv_cache_manager
