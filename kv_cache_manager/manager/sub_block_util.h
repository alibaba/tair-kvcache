#pragma once

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace kv_cache_manager {

constexpr int32_t kMaxSubBlockLen = 1 << 20;

struct SubBlockEntry {
    int32_t len{0};
    int64_t sub_key{0};

    bool operator==(const SubBlockEntry &other) const { return len == other.len && sub_key == other.sub_key; }
};

inline std::vector<SubBlockEntry> ParseSubBlocks(std::string_view raw) {
    std::vector<SubBlockEntry> entries;
    while (!raw.empty()) {
        const auto comma = raw.find(',');
        const auto item = raw.substr(0, comma);
        const auto colon = item.find(':');
        if (colon != std::string_view::npos) {
            SubBlockEntry entry;
            const char *separator = item.data() + colon;
            const char *end = item.data() + item.size();
            const auto len = std::from_chars(item.data(), separator, entry.len);
            const auto key = std::from_chars(separator + 1, end, entry.sub_key);
            if (len.ec == std::errc{} && len.ptr == separator && entry.len > 0 && entry.len <= kMaxSubBlockLen &&
                key.ec == std::errc{} && key.ptr == end) {
                entries.push_back(entry);
            }
        }
        if (comma == std::string_view::npos) {
            break;
        }
        raw.remove_prefix(comma + 1);
    }
    return entries;
}

inline std::string SerializeSubBlocks(const std::vector<SubBlockEntry> &entries) {
    std::string raw;
    for (const auto &entry : entries) {
        if (!raw.empty()) {
            raw += ',';
        }
        raw += std::to_string(entry.len);
        raw += ':';
        raw += std::to_string(entry.sub_key);
    }
    return raw;
}

inline size_t UpsertSubBlockFifo(std::vector<SubBlockEntry> &entries,
                                 int32_t len,
                                 int64_t sub_key,
                                 size_t max_entries,
                                 std::vector<int64_t> *evicted_sub_keys = nullptr) {
    if (max_entries == 0) {
        return 0;
    }
    entries.erase(std::remove_if(entries.begin(), entries.end(),
                                 [sub_key](const auto &entry) { return entry.sub_key == sub_key; }),
                  entries.end());
    entries.push_back({len, sub_key});
    if (entries.size() <= max_entries) {
        return 0;
    }
    const size_t evicted = entries.size() - max_entries;
    if (evicted_sub_keys) {
        for (size_t index = 0; index < evicted; ++index) {
            evicted_sub_keys->push_back(entries[index].sub_key);
        }
    }
    entries.erase(entries.begin(), entries.begin() + evicted);
    return evicted;
}

} // namespace kv_cache_manager
