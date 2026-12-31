#include "src/master/common/cgroup_memory.h"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>

#include "src/master/common/cgroup_mount.h"
#include "src/master/common/memory_util.h"

namespace kv_cache_manager {
namespace {
namespace fs = std::filesystem;

// v1 uses LONG_MAX rounded down to the page size for an unlimited group.
constexpr uint64_t kV1Unlimited = uint64_t{1} << 62;

// A subtree mount can hide a stricter ancestor. The member's memory.stat
// reflects it even when the ancestor's own limit file is not accessible.
std::optional<uint64_t> ReadV1HierarchicalLimit(const fs::path &member) {
    std::ifstream stats(member / "memory.stat");
    std::string name, value;
    while (stats >> name >> value) {
        if (name != "hierarchical_memory_limit") {
            continue;
        }
        uint64_t bytes = 0;
        const auto end = value.data() + value.size();
        const auto parsed = std::from_chars(value.data(), end, bytes);
        if (parsed.ec == std::errc{} && parsed.ptr == end && bytes < kV1Unlimited) {
            return bytes;
        }
        break;
    }
    return std::nullopt;
}

std::optional<uint64_t> ReadHierarchy(const fs::path &mount, const fs::path &relative, bool unified) {
    auto current = relative == "." ? mount : mount / relative;
    auto limit = unified ? std::nullopt : ReadV1HierarchicalLimit(current);
    for (;;) {
        std::string token;
        const auto file = current / (unified ? "memory.max" : "memory.limit_in_bytes");
        std::ifstream input(file);
        if (!(input >> token)) {
            // The unified root has no memory.max. Controllers may also be disabled at a leaf.
            std::error_code error;
            if (!unified || fs::exists(file, error) || error || !fs::is_directory(current, error)) {
                return std::nullopt;
            }
        } else if (!(unified && token == "max")) {
            uint64_t bytes = 0;
            const auto end = token.data() + token.size();
            auto parsed = std::from_chars(token.data(), end, bytes);
            if (parsed.ec != std::errc{} || parsed.ptr != end) {
                return std::nullopt;
            }
            if (unified || bytes < kV1Unlimited) {
                limit = std::min(limit.value_or(bytes), bytes);
            }
        }
        if (current == mount || current == current.root_path()) {
            return limit;
        }
        current = current.parent_path();
    }
}

// A root-only sysctl advertises support, not whether the feature is active.
// Require a separate check against physical memory even when it reads "1".
bool MayHaveContainerView(const fs::path &control) {
    std::error_code error;
    if (!fs::is_regular_file(control, error)) {
        return false;
    }
    std::FILE *file = std::fopen(control.c_str(), "r");
    if (!file) {
        return errno == EACCES;
    }
    char value[3] = {};
    const bool enabled = std::fscanf(file, "%2s", value) == 1 && value[0] == '1' && !value[1];
    std::fclose(file);
    return enabled;
}
} // namespace

bool IsKubernetesEnvironment() {
    const auto *host = std::getenv("KUBERNETES_SERVICE_HOST");
    return host && *host;
}

std::optional<uint64_t> DetectCgroupMemoryLimit(const std::string &root) {
    return DetectContainerMemoryLimit(0, root);
}

std::optional<uint64_t> DetectContainerMemoryLimit(uint64_t mem_total_bytes, const std::string &root) {
    const fs::path base(root);
    bool hidden = false;
    std::optional<uint64_t> limit;
    for (const auto &[mount, relative, unified] : CgroupMount::Find(base, "memory", &hidden)) {
        if (auto bytes = ReadHierarchy(mount, relative, unified)) {
            limit = std::min(limit.value_or(*bytes), *bytes);
        }
    }
    if (!hidden || !mem_total_bytes) {
        return limit;
    }

    // A container-aware kernel can still scope MemTotal when the controller is hidden.
    if (IsKubernetesEnvironment() && MayHaveContainerView(base / "proc/sys/kernel/rich_container_enable") &&
        IsMemTotalBelowNodeMemory((base / "sys/devices/system/node").c_str(), mem_total_bytes)) {
        return mem_total_bytes;
    }
    return std::nullopt;
}
} // namespace kv_cache_manager
