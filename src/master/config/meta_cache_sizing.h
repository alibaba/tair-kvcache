#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

namespace kv_cache_manager {

class Cache;
class StandardUri;

// Fallbacks only for malformed numeric fields in legacy registry entries.
inline constexpr size_t META_LOCAL_BACKEND_DEFAULT_CAPACITY = 64ULL * 1024;
inline constexpr int32_t META_LOCAL_BACKEND_DEFAULT_NUM_SHARD_BITS = 15;
inline constexpr double kDefaultMaxTotalCapacityRatio = 0.80;
inline constexpr uint64_t kCacheMiB = 1024 * 1024;

struct MetaCacheSizing {
    size_t capacity_mib = META_LOCAL_BACKEND_DEFAULT_CAPACITY;
    int32_t shard_bits = META_LOCAL_BACKEND_DEFAULT_NUM_SHARD_BITS;
    bool capacity_auto = false;
    bool num_shard_bits_auto = false;
    double capacity_ratio = 0.75; // Applies only when capacity_auto is true.

    size_t EffectiveCapacityBytes() const { return capacity_mib * kCacheMiB; }
};

// Runtime only. Keep the admitted size while the index is being created or retired.
// The weak reference lets registrations read the live LRU without extending its lifetime.
class MetaCacheBudget {
public:
    explicit MetaCacheBudget(const MetaCacheSizing &sizing) : sizing_(sizing) {}
    const MetaCacheSizing &sizing() const { return sizing_; }
    void Bind(const std::shared_ptr<Cache> &cache);
    std::optional<size_t> LiveCapacityBytes() const;
    std::optional<MetaCacheSizing> LiveSizing() const;

private:
    const MetaCacheSizing sizing_;
    mutable std::mutex mutex_;
    std::weak_ptr<Cache> cache_;
};

bool ParseCapacityRatio(const std::string &value, double &ratio);
uint64_t CapacityBytes(uint64_t limit, double ratio);
bool ValidateCapacityQuery(const std::string &raw, std::string &error, bool stored = false);
// Policy parsing does not probe the host. Ignore the numeric value of each
// automatic field until CalculateSizing has resolved it for an instance.
std::optional<MetaCacheSizing> ParseSizingPolicy(const StandardUri &uri, std::string &error);
// Only for existing registry entries. StandardUri has already kept the last value of each key.
std::optional<MetaCacheSizing> ParseStoredSizingPolicy(const StandardUri &uri, std::string &error);
uint64_t ReadHostMemoryBytes();
// Use the tighter available bound. A finite cgroup limit of zero is binding.
std::optional<uint64_t> CacheMemoryLimitBytes(std::optional<uint64_t> cgroup_bytes, uint64_t total_memory_bytes);
std::optional<MetaCacheSizing> CalculateSizing(MetaCacheSizing sizing, uint64_t memory_bytes, std::string &error);

using MemoryLimitProbe = std::optional<uint64_t> (*)();
// Standalone backends have no registry reservation. Check their single index against the default budget.
std::optional<MetaCacheSizing> ResolveMetaCacheSizing(const StandardUri &uri,
                                                      MemoryLimitProbe probe = nullptr,
                                                      uint64_t total_memory_bytes = 0);

} // namespace kv_cache_manager
