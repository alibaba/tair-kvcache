#pragma once

#include <array>
#include <cstdint>

namespace kv_cache_manager {

enum class DeleteSource {
    Reclaimer,
    GC,
    Trim
};

struct DeleteSize {
    uint64_t locations{0};
    uint64_t bytes{0};
};

struct DeleteSourceLimit {
    uint64_t requests{0};
    DeleteSize size;
};

struct ReclaimScale {
    static constexpr double kDefaultDecayFactor = 0.95;
    static constexpr double kMinDecayFactor = 0.5;
    static constexpr double kMaxDecayFactor = 1.0;

    double locations{1.0};
    double bytes{1.0};
    double decay_factor{kDefaultDecayFactor};
};

// Zero disables that source ceiling. Shared storage and per-group/type ceilings are positive.
struct DeleteLimits {
    static constexpr uint64_t kDefaultPendingLocationLimitPerGroupType = 300000;
    static constexpr uint64_t kDefaultPendingBytesLimitPerGroupType = 2ULL << 40;
    static constexpr uint32_t kDefaultMaxBackoffMs = 5000;
    // Four typical 40k-Location windows at ~235 MiB each (20 specs, 90-byte URIs).
    static constexpr uint64_t kDefaultRetryMemoryLimitBytes = 1ULL << 30;
    DeleteSize reclaimer_per_group_type{kDefaultPendingLocationLimitPerGroupType,
                                        kDefaultPendingBytesLimitPerGroupType};
    std::array<DeleteSourceLimit, 3> sources{{{1024, {0, 4ULL << 40}}, {32, {}}, {32, {}}}};
    // Before kvcm.delete_admission.* overrides. Both modes share the same process counters.
    std::array<DeleteSourceLimit, 3> compatibility_sources = sources;
    uint64_t initial_backoff_ms{50};
    uint64_t retry_memory_bytes{kDefaultRetryMemoryLimitBytes};
    uint32_t max_backoff_ms{kDefaultMaxBackoffMs};
};

} // namespace kv_cache_manager
