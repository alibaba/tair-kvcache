#include "kv_cache_manager/service/util/report_event_body_budget.h"

#include <algorithm>

#include "kv_cache_manager/common/memory_util.h"
#include "kv_cache_manager/common/timestamp_util.h"

namespace kv_cache_manager {
namespace {

constexpr size_t kMinAutoBytes = 64 * 1024 * 1024;
constexpr uint64_t kMinReserveBytes = 512 * 1024 * 1024;
constexpr int64_t kMaxSampleAgeMs = 1000;
constexpr uint64_t kBodyMemoryMultiplier = 8;

} // namespace

ReportEventBodyBudget::ReportEventBodyBudget(size_t configured_bytes)
    : automatic_(configured_bytes == 0), limit_(automatic_ ? kMinAutoBytes : std::min(configured_bytes, kMaxBytes)) {
    Refresh();
}

void ReportEventBodyBudget::Refresh() {
    if (automatic_) {
        RefreshFromMemInfo(kProcMemInfoPath);
    }
}

void ReportEventBodyBudget::RefreshFromMemInfo(const char *meminfo_path) {
    const int64_t now_ms = TimestampUtil::GetSteadyTimeMs();
    SystemMemoryInfo memory_info;
    size_t bytes = kMinAutoBytes;
    if (ReadSystemMemoryInfo(meminfo_path, memory_info)) {
        const uint64_t reserve = std::max(kMinReserveBytes, memory_info.total_bytes / 100);
        const uint64_t headroom = memory_info.available_bytes > reserve ? memory_info.available_bytes - reserve : 0;
        bytes = std::clamp<uint64_t>(headroom / kBodyMemoryMultiplier, kMinAutoBytes, kMaxBytes);
        sampled_at_ms_.store(now_ms, std::memory_order_relaxed);
    }
    limit_.store(bytes, std::memory_order_release);
}

size_t ReportEventBodyBudget::Limit() const {
    const size_t bytes = limit_.load(std::memory_order_acquire);
    if (automatic_ && bytes > kMinAutoBytes &&
        TimestampUtil::GetSteadyTimeMs() - sampled_at_ms_.load(std::memory_order_relaxed) > kMaxSampleAgeMs) {
        return kMinAutoBytes;
    }
    return bytes;
}

bool ReportEventBodyBudget::TryReserve(size_t bytes) {
    size_t in_use = in_use_.load(std::memory_order_relaxed);
    do {
        const size_t limit = Limit();
        if (bytes > limit || in_use > limit - bytes) {
            rejected_.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
    } while (!in_use_.compare_exchange_weak(in_use, in_use + bytes, std::memory_order_relaxed));
    return true;
}

void ReportEventBodyBudget::Release(size_t bytes) { in_use_.fetch_sub(bytes, std::memory_order_relaxed); }

} // namespace kv_cache_manager
