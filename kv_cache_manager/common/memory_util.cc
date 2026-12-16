#include "kv_cache_manager/common/memory_util.h"

#include <charconv>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <system_error>

namespace kv_cache_manager {
namespace {

constexpr uint64_t kBytesPerKiB = 1024;
constexpr uint64_t kMaxKiB = std::numeric_limits<uint64_t>::max() / kBytesPerKiB;

bool ParseKiBValue(std::istringstream &fields, uint64_t &out_bytes) {
    std::string number;
    std::string unit;
    std::string extra;
    if (!(fields >> number >> unit) || unit != "kB" || (fields >> extra)) {
        return false;
    }
    uint64_t kib = 0;
    const char *begin = number.data();
    const char *end = begin + number.size();
    const std::from_chars_result parsed = std::from_chars(begin, end, kib);
    if (parsed.ec != std::errc{} || parsed.ptr != end || kib > kMaxKiB) {
        return false;
    }
    out_bytes = kib * kBytesPerKiB;
    return true;
}

bool ParseMemInfoFile(const char *meminfo_path,
                      bool require_available,
                      SystemMemoryInfo &out_info) {
    if (meminfo_path == nullptr) {
        return false;
    }
    std::ifstream input(meminfo_path);
    if (!input) {
        return false;
    }
    bool found_total = false;
    bool found_available = false;
    SystemMemoryInfo parsed;
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream fields(line);
        std::string name;
        if (!(fields >> name)) {
            continue;
        }
        const bool is_total = name == "MemTotal:";
        const bool is_available = require_available && name == "MemAvailable:";
        if (!is_total && !is_available) {
            continue;
        }
        uint64_t bytes = 0;
        if (!ParseKiBValue(fields, bytes)) {
            return false;
        }
        if (is_total) {
            parsed.total_bytes = bytes;
            found_total = true;
        } else {
            parsed.available_bytes = bytes;
            found_available = true;
        }
    }
    if (!found_total || parsed.total_bytes == 0) {
        return false;
    }
    if (require_available && (!found_available || parsed.available_bytes > parsed.total_bytes)) {
        return false;
    }
    out_info = parsed;
    return true;
}

} // namespace

bool ReadSystemMemoryInfo(const char *meminfo_path, SystemMemoryInfo &out) {
    return ParseMemInfoFile(meminfo_path, true, out);
}

bool ReadSystemTotalMemoryBytes(const char *meminfo_path, uint64_t &out_total_bytes) {
    SystemMemoryInfo info;
    if (!ParseMemInfoFile(meminfo_path, false, info)) {
        return false;
    }
    out_total_bytes = info.total_bytes;
    return true;
}

} // namespace kv_cache_manager
