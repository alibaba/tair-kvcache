#pragma once

#include <cstdint>

namespace kv_cache_manager {

inline constexpr const char *kProcMemInfoPath = "/proc/meminfo";

struct SystemMemoryInfo {
    uint64_t total_bytes = 0;
    uint64_t available_bytes = 0;
};

// Read MemTotal and MemAvailable from meminfo_path; updates out only on success.
bool ReadSystemMemoryInfo(const char *meminfo_path, SystemMemoryInfo &out);

// Read positive MemTotal in bytes from meminfo_path; updates out_total_bytes only on success.
bool ReadSystemTotalMemoryBytes(const char *meminfo_path, uint64_t &out_total_bytes);

// NUMA totals are only a cross-check. Never use them as a container memory budget.
bool IsMemTotalBelowNodeMemory(const char *node_dir, uint64_t total_bytes);

} // namespace kv_cache_manager
