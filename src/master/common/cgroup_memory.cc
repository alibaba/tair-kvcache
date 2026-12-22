#include "src/master/common/cgroup_memory.h"

#include <algorithm>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace kv_cache_manager {
namespace {
namespace fs = std::filesystem;

bool ContainsMemory(const std::string &controllers) {
    return ("," + controllers + ",").find(",memory,") != std::string::npos;
}

// /proc/self/mountinfo escapes whitespace and backslashes with octal codes.
std::string DecodePath(std::string path) {
    for (size_t i = 0; i + 3 < path.size(); ++i) {
        if (path[i] != '\\') {
            continue;
        }
        unsigned value = 0;
        const char *end = path.data() + i + 4;
        auto parsed = std::from_chars(path.data() + i + 1, end, value, 8);
        if (parsed.ec == std::errc{} && parsed.ptr == end && value <= 255) {
            path.replace(i, 4, 1, static_cast<char>(value));
        }
    }
    return path;
}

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
} // namespace

std::optional<uint64_t> DetectCgroupMemoryLimit(const std::string &root) {
    const fs::path base(root);
    std::ifstream membership(base / "proc/self/cgroup");
    std::string line, v1, v2;
    while (std::getline(membership, line)) {
        const auto first = line.find(':');
        if (first == std::string::npos) {
            continue;
        }
        const auto second = line.find(':', first + 1);
        if (second == std::string::npos) {
            continue;
        }
        if (ContainsMemory(line.substr(first + 1, second - first - 1))) {
            v1 = line.substr(second + 1);
        } else if (line.compare(0, 3, "0::") == 0) {
            v2 = line.substr(second + 1);
        }
    }
    // Hybrid hosts can expose both hierarchies, but memory belongs to only one.
    const bool unified = v1.empty();
    const fs::path group(unified ? v2 : v1);
    if (!group.is_absolute() || group.lexically_normal() != group) {
        return std::nullopt;
    }

    std::ifstream mounts(base / "proc/self/mountinfo");
    std::optional<uint64_t> limit;
    while (std::getline(mounts, line)) {
        const auto split = line.find(" - ");
        if (split == std::string::npos) {
            continue;
        }
        std::istringstream tail(line.substr(split + 3));
        std::string type, source, options;
        if (!(tail >> type >> source >> options) ||
            (unified ? type != "cgroup2" : type != "cgroup" || !ContainsMemory(options))) {
            continue;
        }
        std::istringstream head(line.substr(0, split));
        std::string id, parent, device, mount_root, path;
        if (!(head >> id >> parent >> device >> mount_root >> path)) {
            continue;
        }
        const auto relative = group.lexically_relative(DecodePath(mount_root));
        const fs::path mount(DecodePath(path));
        if (relative.empty() || *relative.begin() == ".." || !mount.is_absolute()) {
            continue;
        }
        if (auto bytes = ReadHierarchy(base / mount.relative_path(), relative, unified)) {
            limit = std::min(limit.value_or(*bytes), *bytes);
        }
    }
    return limit;
}
} // namespace kv_cache_manager
