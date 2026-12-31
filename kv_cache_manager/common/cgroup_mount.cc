#include "kv_cache_manager/common/cgroup_mount.h"

#include <charconv>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace kv_cache_manager {
namespace {
namespace fs = std::filesystem;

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

} // namespace

std::vector<CgroupMount> CgroupMount::Find(const fs::path &base, const std::string &controller, bool *hidden) {
    if (hidden) {
        *hidden = false;
    }
    const auto contains = [&](const std::string &controllers) {
        return ("," + controllers + ",").find("," + controller + ",") != std::string::npos;
    };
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
        if (contains(line.substr(first + 1, second - first - 1))) {
            v1 = line.substr(second + 1);
        } else if (line.compare(0, 3, "0::") == 0) {
            v2 = line.substr(second + 1);
        }
    }
    // Hybrid hosts can expose both hierarchies, but each controller belongs to only one.
    const bool unified = v1.empty();
    const fs::path group(unified ? v2 : v1);
    if (!group.is_absolute() || group.lexically_normal() != group) {
        return {};
    }

    std::ifstream mounts(base / "proc/self/mountinfo");
    bool parsed = false;
    bool mounted = false;
    std::vector<CgroupMount> result;
    while (std::getline(mounts, line)) {
        const auto split = line.find(" - ");
        if (split == std::string::npos) {
            continue;
        }
        std::istringstream tail(line.substr(split + 3));
        std::string type, source, options;
        if (!(tail >> type >> source >> options)) {
            continue;
        }
        parsed = true;
        if (unified ? type != "cgroup2" : type != "cgroup" || !contains(options)) {
            continue;
        }
        mounted = true;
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
        result.push_back({base / mount.relative_path(), relative, unified});
    }
    if (hidden) {
        *hidden = parsed && !mounted && mounts.eof() && !mounts.bad();
    }
    return result;
}

} // namespace kv_cache_manager
