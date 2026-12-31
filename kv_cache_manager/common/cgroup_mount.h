#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace kv_cache_manager {

struct CgroupMount {
    std::filesystem::path mount;
    std::filesystem::path relative;
    bool unified;

    // Resolve membership relative to each visible v1 or v2 mount of this controller.
    // Only mark it hidden after reading a complete mount table without it.
    static std::vector<CgroupMount>
    Find(const std::filesystem::path &base, const std::string &controller, bool *hidden = nullptr);
};

} // namespace kv_cache_manager
