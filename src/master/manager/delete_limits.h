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

// Zero disables that source ceiling. Cluster and per-group/type ceilings are positive.
struct DeleteLimits {
    static constexpr DeleteSize kDefaultPerProvider{1800, 50ULL << 30};
    static constexpr uint32_t kDefaultMaxBackoffMs = 5000;
    static constexpr uint64_t kDefaultRetryMemoryLimitBytes = 512ULL << 20;
    DeleteSize cluster{24576, 2ULL << 40};
    DeleteSize reclaimer_per_group_type{40000, 2ULL << 40};
    std::array<DeleteSourceLimit, 3> sources{{{1024, {0, 4ULL << 40}}, {32, {}}, {32, {}}}};
    // Before kvcm.delete_admission.* overrides. Both modes share the same process counters.
    std::array<DeleteSourceLimit, 3> compatibility_sources = sources;
    bool protocol{true}; // Default for groups without an explicit adaptive reclaim setting.
    uint64_t initial_backoff_ms{50};
    uint64_t retry_memory_bytes{kDefaultRetryMemoryLimitBytes};
    uint32_t max_backoff_ms{kDefaultMaxBackoffMs};
};

} // namespace kv_cache_manager
