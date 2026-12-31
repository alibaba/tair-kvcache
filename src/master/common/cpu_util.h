#pragma once

#include <filesystem>

namespace kv_cache_manager {

class CpuUtil {
public:
    // Snapshot affinity and visible quotas without rounding fractional CPUs.
    static double EffectiveCpuCount();

private:
    static double LimitByQuota(double cpus, const std::filesystem::path &root);
};

} // namespace kv_cache_manager
