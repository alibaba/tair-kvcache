#include "kv_cache_manager/common/timestamp_util.h"

#include "absl/time/time.h"

namespace kv_cache_manager {

std::string TimestampUtil::FormatTimestampUs(int64_t timestamp_us) {
    // Snapshot the host timezone table once so formatting is lock-free across
    // threads (avoiding glibc localtime_r's global tzset_lock) while preserving
    // full timezone / DST rules.
    static const absl::TimeZone local_tz = absl::LocalTimeZone();
    return absl::FormatTime("%Y.%m.%d,%H:%M:%E6S", absl::FromUnixMicros(timestamp_us), local_tz);
}

} // namespace kv_cache_manager
