#include "kv_cache_manager/common/cpu_util.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <thread>

#include "kv_cache_manager/common/cgroup_mount.h"

#ifdef __linux__
#include <sched.h>
#endif

namespace kv_cache_manager {
namespace {

void ApplyQuota(double &cpus, const std::filesystem::path &dir, bool unified) {
    int64_t quota = 0;
    int64_t period = 0;
    if (unified) {
        std::ifstream(dir / "cpu.max") >> quota >> period;
    } else {
        std::ifstream(dir / "cpu.cfs_quota_us") >> quota;
        std::ifstream(dir / "cpu.cfs_period_us") >> period;
    }
    if (quota > 0 && period > 0) {
        cpus = std::min(cpus, static_cast<double>(quota) / period);
    }
}

} // namespace

double CpuUtil::LimitByQuota(double cpus, const std::filesystem::path &root) {
    for (const auto &[mount, relative, unified] : CgroupMount::Find(root, "cpu")) {
        // The tightest quota may be on an ancestor, including the mount root.
        auto path = relative == "." ? mount : mount / relative;
        for (;;) {
            ApplyQuota(cpus, path, unified);
            if (path == mount || path == path.root_path()) {
                break;
            }
            path = path.parent_path();
        }
    }
    return cpus;
}

double CpuUtil::EffectiveCpuCount() {
    double cpus = std::thread::hardware_concurrency();
#ifdef __linux__
    cpu_set_t mask;
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
        const int allowed = CPU_COUNT(&mask);
        cpus = cpus > 0 ? std::min(cpus, static_cast<double>(allowed)) : allowed;
    }
    cpus = LimitByQuota(cpus, "/");
#endif
    return cpus;
}

} // namespace kv_cache_manager
