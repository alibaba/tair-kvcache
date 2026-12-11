#include "kv_cache_manager/common/timestamp_util.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <ctime>

namespace kv_cache_manager {

std::string TimestampUtil::FormatTimestampUs(int64_t timestamp_us) {
    // Cache formatted second prefix per thread to avoid contending on glibc's
    // global tzset_lock inside localtime_r() and locale locks in ostringstream.
    time_t seconds = static_cast<time_t>(timestamp_us / 1000000);
    int microseconds = static_cast<int>(timestamp_us % 1000000);
    if (microseconds < 0) {
        microseconds += 1000000;
        --seconds;
    }

    thread_local time_t cached_sec = -1;
    thread_local char cached_prefix[80] = {};
    thread_local size_t cached_prefix_len = 0;
    if (seconds != cached_sec) {
        struct tm time_buf;
        localtime_r(&seconds, &time_buf);
        const int prefix_n = std::snprintf(cached_prefix,
                                           sizeof(cached_prefix),
                                           "%04d.%02d.%02d,%02d:%02d:%02d.",
                                           time_buf.tm_year + 1900,
                                           time_buf.tm_mon + 1,
                                           time_buf.tm_mday,
                                           time_buf.tm_hour,
                                           time_buf.tm_min,
                                           time_buf.tm_sec);
        cached_prefix_len =
            prefix_n > 0 ? std::min(static_cast<size_t>(prefix_n), sizeof(cached_prefix) - 1) : 0;
        cached_sec = seconds;
    }

    char buf[96];
    std::memcpy(buf, cached_prefix, cached_prefix_len);
    const int n = std::snprintf(buf + cached_prefix_len, sizeof(buf) - cached_prefix_len, "%06d", microseconds);
    const size_t suffix_len =
        n > 0 ? std::min(static_cast<size_t>(n), sizeof(buf) - cached_prefix_len - 1) : 0;
    return std::string(buf, cached_prefix_len + suffix_len);
}

} // namespace kv_cache_manager