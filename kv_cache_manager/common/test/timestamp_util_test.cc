#include <ctime>
#include <iomanip>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "kv_cache_manager/common/timestamp_util.h"
#include "kv_cache_manager/common/unittest.h"

namespace kv_cache_manager {
namespace {

std::string ReferenceFormatTimestampUs(int64_t timestamp_us) {
    time_t seconds = static_cast<time_t>(timestamp_us / 1000000);
    int microseconds = static_cast<int>(timestamp_us % 1000000);
    if (microseconds < 0) {
        microseconds += 1000000;
        --seconds;
    }
    struct tm time_buf;
    struct tm *timeinfo = localtime_r(&seconds, &time_buf);
    std::ostringstream oss;
    oss << std::put_time(timeinfo, "%Y.%m.%d,%H:%M:%S") << "." << std::setfill('0') << std::setw(6) << microseconds;
    return oss.str();
}

TEST(TimestampUtilTest, FormatsSameSecondCrossSecondAndMicrosecondPadding) {
    const int64_t base_us = 1797220000LL * 1000000LL;
    const std::vector<int64_t> samples = {
        base_us,
        base_us + 5,
        base_us + 123456,
        base_us + 999999,
        base_us + 1000000,
        base_us + 1000042,
        base_us - 1,
        0,
        -1,
        -500000,
    };
    for (int64_t ts : samples) {
        EXPECT_EQ(ReferenceFormatTimestampUs(ts), TimestampUtil::FormatTimestampUs(ts)) << "ts=" << ts;
    }
}

TEST(TimestampUtilTest, ConcurrentFormattingMatchesReference) {
    constexpr int kThreads = 8;
    constexpr int kIters = 500;
    const int64_t base_us = 1797220123LL * 1000000LL;
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            for (int i = 0; i < kIters; ++i) {
                const int64_t ts = base_us + (t * 200000LL) + (i * 5000LL) + (i % 97);
                EXPECT_EQ(ReferenceFormatTimestampUs(ts), TimestampUtil::FormatTimestampUs(ts));
            }
        });
    }
    for (std::thread &thread : threads) {
        thread.join();
    }
}

} // namespace
} // namespace kv_cache_manager
