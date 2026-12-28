#pragma once

#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace kv_cache_manager {

class Cache;
class ShardedCacheBase;
class StandardUri;

// Fallbacks only for malformed numeric fields in legacy registry entries.
inline constexpr size_t META_LOCAL_BACKEND_DEFAULT_CAPACITY = 64ULL * 1024;
inline constexpr int32_t META_LOCAL_BACKEND_DEFAULT_NUM_SHARD_BITS = 15;

// kvcm.max_total_index_capacity_ratio caps the sum of fixed and automatic group capacities
// as a fraction of the Master's effective memory limit. Each group counts once, even when empty.
inline constexpr double kDefaultMaxTotalIndexCapacityRatio = 0.80;
inline constexpr uint64_t kCacheMiB = 1024 * 1024;

struct MetaCacheSizing {
    // All instances share this group budget. Each instance has its own LRU with 2^shard_bits shards.
    size_t capacity_mib = META_LOCAL_BACKEND_DEFAULT_CAPACITY;
    int32_t shard_bits = META_LOCAL_BACKEND_DEFAULT_NUM_SHARD_BITS;
    bool capacity_auto = false;       // Omitted or auto capacity in the group URI.
    bool num_shard_bits_auto = false; // Derive the shard count from capacity when creating the LRU.

    // Auto group capacity = effective memory limit * index_capacity_ratio, rounded down to whole MiB.
    // This uses the same base as max_total_index_capacity_ratio. Fixed capacities ignore index_capacity_ratio.
    double index_capacity_ratio = 0.75;

    // Compare the sum of all instance LRU usage in this group with each ratio times the group capacity.
    // The URI must satisfy index_reclaim_ratio <= index_resume_write_ratio < index_stop_write_ratio.
    double index_reclaim_ratio = 0.60;      // At or above this level, request index reclamation.
    double index_stop_write_ratio = 0.90;   // At or above this level, pause new allocations across the group.
    double index_resume_write_ratio = 0.80; // At or below this level, resume writes even if reclamation continues.

    // Enables all three index watermarks. Usage sampling, budget checks and storage quotas remain active when off.
    bool enable_index_watermarks = false;

    size_t EffectiveCapacityBytes() const { return capacity_mib * kCacheMiB; }
};

// One runtime budget per local-index group. Only configuration and background
// sampling take mutex_. Writers read one flag per batch, never count keys here.
class GroupCacheBudget {
public:
    // One byte count per live cache, shared by the watermarks, reclaimer and metrics.
    using UsageSample = std::shared_ptr<const std::atomic<size_t>>;
    explicit GroupCacheBudget(const MetaCacheSizing &sizing);
    UsageSample Bind(const std::shared_ptr<Cache> &cache);
    void Update(const MetaCacheSizing &sizing);
    MetaCacheSizing Sizing() const;
    MetaCacheSizing LiveSizing(const ShardedCacheBase &cache) const;
    size_t CapacityBytes() const { return Sizing().EffectiveCapacityBytes(); }
    bool HasLiveCaches() const;
    size_t MeasureUsage() const;
    void Refresh();
    void RefreshAfterPartialReclaim(uint64_t sample);
    // Only exceptional recovery snapshots contend here. Never hold mutex_ across metadata writes.
    std::unique_lock<std::mutex> TryLockSnapshotRecovery() {
        return std::unique_lock<std::mutex>(snapshot_recovery_mutex_, std::try_to_lock);
    }
    size_t SnapshotGrowthLimit() const;

    bool WriteStopped() const { return write_stopped_.load(std::memory_order_relaxed); }
    // A nonzero token identifies the sample that requested reclaim. An empty scan
    // may only consume that sample, never a newer monitor tick or resize.
    uint64_t ReclaimSample() const { return reclaim_sample_.load(std::memory_order_acquire); }
    bool ShouldReclaim() const { return ReclaimSample() != 0; }
    void DeferReclaim(uint64_t sample) {
        reclaim_sample_.compare_exchange_strong(sample, 0, std::memory_order_relaxed);
    }
    size_t UsageBytes() const { return usage_.load(std::memory_order_relaxed); }
    // KVMeta uses its own scheduler and waits for the next periodic sample.
    void OnReclaimSubmitted() { reclaim_sample_.store(0, std::memory_order_relaxed); }

private:
    size_t MeasureUsageLocked(bool sample) const;
    void RefreshLocked(uint64_t partial_sample = 0);

    mutable std::mutex mutex_;
    std::mutex snapshot_recovery_mutex_;
    MetaCacheSizing sizing_;
    struct Member {
        std::weak_ptr<Cache> cache;
        std::shared_ptr<std::atomic<size_t>> usage_bytes;
    };
    std::vector<Member> caches_;
    std::atomic<size_t> usage_{0};
    uint64_t sample_id_{0}; // protected by mutex_
    std::atomic<uint64_t> reclaim_sample_{0};
    std::atomic<bool> write_stopped_{false};
};

// Each instance links its live cache to the current group policy.
class MetaCacheBudget {
public:
    explicit MetaCacheBudget(std::shared_ptr<GroupCacheBudget> group) : group_(std::move(group)) { assert(group_); }
    bool WriteStopped() const { return group_->WriteStopped(); }
    MetaCacheSizing sizing() const { return group_->Sizing(); }
    GroupCacheBudget::UsageSample Bind(const std::shared_ptr<Cache> &cache);
    bool HasIndexUsage() const;
    GroupCacheBudget &Group() const { return *group_; }
    std::optional<MetaCacheSizing> LiveSizing() const;

private:
    const std::shared_ptr<GroupCacheBudget> group_;
    mutable std::mutex mutex_;
    std::weak_ptr<Cache> cache_;
    GroupCacheBudget::UsageSample usage_bytes_;
};

bool ParseCapacityRatio(const std::string &value, double &ratio);
uint64_t CapacityBytes(uint64_t limit, double ratio);
bool ValidateCapacityQuery(const std::string &raw, std::string &error, bool stored = false);
// Policy parsing does not probe the host. Ignore the numeric value of each
// automatic field until CalculateSizing has resolved it for the group or standalone backend.
std::optional<MetaCacheSizing> ParseSizingPolicy(const StandardUri &uri, std::string &error);
// Only for existing registry entries. StandardUri has already kept the last value of each key.
std::optional<MetaCacheSizing> ParseStoredSizingPolicy(const StandardUri &uri, std::string &error);
uint64_t ReadHostMemoryBytes();
// Use the tighter available bound. A finite cgroup limit of zero is binding.
std::optional<uint64_t> CacheMemoryLimitBytes(const MetaCacheSizing &policy,
                                              std::optional<uint64_t> cgroup_bytes,
                                              uint64_t total_memory_bytes,
                                              std::string &error);
std::optional<MetaCacheSizing> CalculateSizing(MetaCacheSizing sizing, uint64_t memory_bytes, std::string &error);

using MemoryLimitProbe = std::optional<uint64_t> (*)();
// Standalone backends have no registry reservation. Check their single index against the default budget.
std::optional<MetaCacheSizing> ResolveMetaCacheSizing(const StandardUri &uri,
                                                      MemoryLimitProbe probe = nullptr,
                                                      uint64_t total_memory_bytes = 0);

} // namespace kv_cache_manager
