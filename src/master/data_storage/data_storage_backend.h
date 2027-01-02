#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "src/master/common/error_code.h"
#include "src/master/data_storage/common_define.h"
#include "src/master/metrics/metrics_collector.h"
#include "src/master/metrics/metrics_registry.h"

namespace kv_cache_manager {

class LocationSpecStorage;

struct StorageCapacitySnapshot {
    // -1 is unknown; a successful zero is authoritative.
    int64_t capacity = -1;
    int64_t last_success_time_s = 0;
    ErrorCode refresh_code = EC_ERROR;
    DataStorageType type = DataStorageType::DATA_STORAGE_TYPE_UNKNOWN;

    bool HasKnownCapacity() const { return capacity >= 0 && (refresh_code == EC_OK || last_success_time_s > 0); }
};

// Cached observation of the backend's baseline in-flight reclaim load capacity.
// Backends without dynamic reclaim load reporting keep `reported == false`,
// meaning no backend-reported baseline limit is imposed (KVCM static limits apply).
// When `reported == true`:
//   - A zero value on either dimension (`max_inflight_locations == 0` or
//     `max_inflight_bytes == 0`, e.g., zero healthy storage nodes) enters
//     single-Location probe mode (admitting at most 1 Location at a time).
//   - Use `UINT64_MAX` on a dimension when reporting the other dimension
//     without imposing a backend cap on that dimension (KVCM hard limits apply).
struct StorageReclaimCapacity {
    bool reported = false;
    uint64_t max_inflight_locations = 0;
    uint64_t max_inflight_bytes = 0;
    std::chrono::steady_clock::time_point observed_at{};
};

enum class DataStorageDeleteOutcome : uint8_t {
    // Deleted or terminal ordinary error; caller may proceed with metadata cleanup.
    kDeleted = 0,
    // Refused due to backend backpressure without side effects; caller should back off and retry.
    kBusy = 1,
    // Physical release stopped. Only an active reclaim task may conditionally clean up admitted metadata.
    kRetained = 2,
    // Terminal storage failure. Report it, then conditionally retire the original metadata.
    kFailed = 3,
    // Transient route failure, explicitly not dispatched. Retry without capacity feedback.
    kRouteUnavailable = 4,
};

struct DataStorageDeleteItemResult {
    DataStorageDeleteOutcome outcome = DataStorageDeleteOutcome::kDeleted;
    ErrorCode error = EC_OK;
    const char *retain_reason = nullptr; // Stable diagnostic label for retained and failed targets.
};

struct DataStorageDeleteResult {
    std::vector<DataStorageDeleteItemResult> items; // 1:1 with input storage_uris.
    size_t requests_sent = 0;
    size_t busy_count = 0;
    uint64_t retry_after_ms = 0;
    bool recovery_confirmed = false;
};

// Explicit 1-argument constructor prevents `{}` or `nullptr` from becoming ambiguous
// with the ordinary `Delete(uris, trace_id, std::function<void()> cb)` overload.
struct DataStorageDeleteOptions {
    explicit DataStorageDeleteOptions(std::function<bool()> can_send_cb) : can_send(std::move(can_send_cb)) {}
    std::function<bool()> can_send;
    // A backend that checks the dispatch gate per request can report an expired retry explicitly.
    std::chrono::steady_clock::time_point retry_deadline = std::chrono::steady_clock::time_point::max();
};

struct DataStorageCreateRequest {
    std::vector<std::string> keys;
    size_t size_per_key;
    // Overrides the batch hint when copying locations from different writers.
    std::string allocation_session_id = {};
};

using DataStorageCreateResult = std::vector<std::pair<ErrorCode, DataStorageUri>>;
using DataStorageBatchCreateResult = std::vector<DataStorageCreateResult>;

enum class AsyncCopyOutcome : int32_t {
    kSuccess = 0,
    kFailed = 1,
    kCancelled = 2,
    kUnknown = 3,
};

// `error` is diagnostic only. A successful Copy requires terminal + safe.
// Failure/unknown cleanup uses ordinary Delete; an async-capable backend must
// reject deletion while Copy still owns the allocation, without reusing it.
// A timeout never proves that the remote operation has drained.
struct AsyncCopyItemResult {
    AsyncCopyOutcome outcome = AsyncCopyOutcome::kUnknown;
    ErrorCode error = EC_UNKNOWN;
    bool terminal = false;
    bool safe_to_reuse_dst = false;
    std::string backend_task_id;
    std::string detail;
};

struct AsyncCopyBatchResult {
    ErrorCode status = EC_UNKNOWN;
    std::vector<AsyncCopyItemResult> items;
    std::string detail;

    bool AllSucceeded() const {
        return !items.empty() && std::all_of(items.begin(), items.end(), [](const auto &item) {
            return item.terminal && item.safe_to_reuse_dst && item.outcome == AsyncCopyOutcome::kSuccess;
        });
    }
    bool AllTerminalAndSafe() const {
        return !items.empty() && std::all_of(items.begin(), items.end(), [](const auto &item) {
            return item.terminal && item.safe_to_reuse_dst;
        });
    }
};

struct AsyncCopyOptions {
    static constexpr int64_t kMinHttpTimeoutWindowsPerDeadline = 16;

    int64_t operation_deadline_ms = 10 * 60 * 1000;
    int64_t initial_poll_interval_ms = 20;
    int64_t max_poll_interval_ms = 1000;
    // Per-request control-plane budgets.  They are deliberately independent
    // from the end-to-end operation deadline: an HTTP timeout never proves
    // that a remote Copy task is terminal or that its destination is safe.
    int64_t connect_timeout_ms = 1000;
    int64_t submit_timeout_ms = 3000;
    int64_t query_timeout_ms = 3000;
};

using AsyncCopyCompletion = std::function<void(AsyncCopyBatchResult)>;

struct AsyncCopySubmitResult {
    ErrorCode status = EC_UNIMPLEMENTED;
    // Acknowledges local coordinator handoff, not remote Copy completion.
    bool accepted = false;
    // Kept for backends that cannot make local handoff atomic.  Native PACE
    // asynchronous copy always returns false here because no POST happens
    // before the handoff result is returned.
    bool acceptance_unknown = false;
    std::string operation_id;
    std::string detail;
};

class DataStorageBackend {
public:
    DataStorageBackend() = delete;
    explicit DataStorageBackend(std::shared_ptr<MetricsRegistry> metrics_registry)
        : metrics_registry_(std::move(metrics_registry)) {}

    virtual ~DataStorageBackend() = default;
    virtual DataStorageType GetType() = 0;
    // Whether GC may omit Delete for URIs rejected by Exist/MightExist.
    // Default to deletion: a missing URI does not always imply reclaimed data.
    // This policy does not affect metadata-only cleanup.
    virtual bool ShouldSkipConfirmedMissingBackendDelete() const { return false; }
    virtual bool Available() = 0;
    virtual double GetStorageUsageRatio(const std::string &trace_id) const = 0;
    // Static backend capability, independent of startup, health, or refresh results.
    virtual bool SupportsStorageCapacity() const { return false; }
    // Read a cached observation of total bytes for GetType(), never free bytes.
    // Must perform no network/disk I/O and never wait for a background refresh.
    // Backends own refresh scheduling and retain the last successful capacity
    // and timestamps on errors. Before the first success return unknown, not zero.
    virtual StorageCapacitySnapshot GetStorageCapacity() const {
        StorageCapacitySnapshot snapshot;
        snapshot.refresh_code = EC_UNIMPLEMENTED;
        return snapshot;
    }
    // Whether this backend participates in adaptive reclaim admission and backpressure-aware Delete.
    virtual bool SupportsAdaptiveReclaim() const { return false; }
    // Read a cached observation of the backend's baseline in-flight reclaim load capacity.
    // Must perform no network/disk I/O.
    virtual StorageReclaimCapacity GetReclaimCapacity() const { return {}; }
    // True only when replaying this URI cannot free a different allocation at the same address.
    virtual bool SupportsIdempotentDelete(std::string_view /*raw_uri*/) const { return false; }
    // Opt in only when structured Delete fences late writes, protects in-flight
    // buffers and can be retried without affecting a replacement allocation.
    virtual bool SupportsExpiredWriteReclaim(const DataStorageUri & /*uri*/) const { return false; }
    // Whether ordinary Delete(uris, trace_id, cb) can safely release `raw_uri`.
    // Backends whose ordinary Delete drops allocation identity override this to reject identified URIs.
    virtual bool SupportsOrdinaryDelete(const std::string &raw_uri) const {
        (void)raw_uri;
        return true;
    }
    inline bool IsOpen() const { return is_open_.load(std::memory_order_relaxed); }
    inline void SetOpen(bool open) { is_open_.store(open, std::memory_order_relaxed); }
    // A successful probe must never lift an administrative write ban.
    virtual void SetEnabled(bool enabled) { enabled_.store(enabled, std::memory_order_release); }
    bool Enabled() const { return enabled_.load(std::memory_order_acquire); }
    virtual void SetAvailable(bool available) { is_available_.store(available, std::memory_order_release); }

    // Returns true if this backend can accept write operations (Create/Delete).
    // When meta-service is unavailable, TairMempoolBackend returns false to
    // indicate read-only mode, while still allowing read operations (Exist/MightExist).
    // Default implementation returns Available() for backward compatibility.
    virtual bool Writable() { return Available(); }

    // True while the backend still serves reads but can no longer reclaim
    // physical objects because its write path is down (read-only degradation).
    // Defer new eviction and GC candidates while existence verdicts are
    // untrustworthy. Degradation after admission stops further Free requests
    // but does not prevent conditional cleanup of the original metadata.
    virtual bool InReadOnlyMode() { return false; }

    std::shared_ptr<DataStorageMetricsCollector> GetMetricsCollector() { return metrics_collector_; }
    virtual const StorageConfig &GetStorageConfig() { return config_; }

public:
    virtual ErrorCode Open(const StorageConfig &config, const std::string &trace_id) {
        config_ = config;
        metrics_collector_ = std::make_shared<DataStorageMetricsCollector>(
            metrics_registry_,
            MetricsTags{{"type", ToString(config.type())}, {"unique_name", config.global_unique_name()}});
        if (!metrics_collector_->Init()) {
            metrics_collector_ = nullptr;
        }
        return DoOpen(config, trace_id);
    }
    virtual ErrorCode DoOpen(const StorageConfig &config, const std::string &trace_id) = 0;
    virtual ErrorCode Close() = 0;
    virtual std::vector<std::pair<ErrorCode, DataStorageUri>> Create(const std::vector<std::string> &keys,
                                                                     size_t size_per_key,
                                                                     const std::string &trace_id,
                                                                     std::function<void()> cb) = 0;
    // Backends without a placement policy retain their existing allocation behavior.
    virtual DataStorageCreateResult CreateWithSession(const std::vector<std::string> &keys,
                                                      size_t size_per_key,
                                                      const std::string &trace_id,
                                                      std::function<void()> cb,
                                                      const std::string & /*session_id*/) {
        return Create(keys, size_per_key, trace_id, std::move(cb));
    }
    virtual DataStorageBatchCreateResult CreateBatchWithSession(const std::vector<DataStorageCreateRequest> &requests,
                                                                const std::string &trace_id,
                                                                std::function<void()> cb,
                                                                const std::string &session_id) {
        // Keep optimized CreateBatch overrides in the dispatch path. Only materialize
        // a default when a non-empty group did not supply its own writer.
        const auto needs_session = [](const DataStorageCreateRequest &request) {
            return !request.keys.empty() && request.allocation_session_id.empty();
        };
        if (session_id.empty() || std::none_of(requests.begin(), requests.end(), needs_session)) {
            return CreateBatch(requests, trace_id, std::move(cb));
        }
        auto routed = requests;
        for (auto &request : routed) {
            if (needs_session(request)) {
                request.allocation_session_id = session_id;
            }
        }
        return CreateBatch(routed, trace_id, std::move(cb));
    }

    // Preserve request/key order and spec boundaries. Stop only the failed writer's
    // later groups. Untagged requests share one writer for legacy fail-fast behavior.
    // Keep returned allocations, including malformed responses, for caller rollback.
    // cb runs once on the calling thread after all backend work has completed.
    virtual DataStorageBatchCreateResult CreateBatch(const std::vector<DataStorageCreateRequest> &requests,
                                                     const std::string &trace_id,
                                                     std::function<void()> cb) {
        DataStorageBatchCreateResult results(requests.size());
        // Views refer to the immutable request vector for the duration of this call.
        std::unordered_set<std::string_view> failed_sessions;
        for (size_t i = 0; i < requests.size(); ++i) {
            const auto &request = requests[i];
            if (request.keys.empty() || failed_sessions.count(request.allocation_session_id)) {
                continue;
            }
            auto &result = results[i];
            result =
                CreateWithSession(request.keys, request.size_per_key, trace_id, nullptr, request.allocation_session_id);
            if (result.size() != request.keys.size() ||
                std::any_of(result.begin(), result.end(), [](const auto &item) { return item.first != EC_OK; })) {
                failed_sessions.insert(request.allocation_session_id);
            }
        }
        if (cb) {
            cb();
        }
        return results;
    }
    virtual std::vector<ErrorCode>
    Delete(const std::vector<DataStorageUri> &storage_uris, const std::string &trace_id, std::function<void()> cb) = 0;
    // Structured Delete overload supporting backpressure feedback and per-item outcomes.
    // The default implementation delegates to ordinary Delete() when `options.can_send` permits dispatch.
    virtual DataStorageDeleteResult Delete(const std::vector<DataStorageUri> &storage_uris,
                                           const std::string &trace_id,
                                           const DataStorageDeleteOptions &options) {
        DataStorageDeleteResult result;
        result.items.resize(storage_uris.size());
        if (storage_uris.empty()) {
            return result;
        }
        if (options.can_send && !options.can_send()) {
            for (auto &item : result.items) {
                item = {DataStorageDeleteOutcome::kRetained, EC_ERROR, nullptr};
            }
            return result;
        }
        std::vector<DataStorageUri> ordinary_uris;
        std::vector<size_t> ordinary_indices;
        ordinary_uris.reserve(storage_uris.size());
        ordinary_indices.reserve(storage_uris.size());
        for (size_t i = 0; i < storage_uris.size(); ++i) {
            if (!SupportsOrdinaryDelete(storage_uris[i].ToUriString())) {
                result.items[i] = {
                    DataStorageDeleteOutcome::kRetained, EC_UNIMPLEMENTED, "ordinary_delete_unsupported"};
                continue;
            }
            ordinary_uris.push_back(storage_uris[i]);
            ordinary_indices.push_back(i);
        }
        if (ordinary_uris.empty()) {
            return result;
        }
        result.requests_sent = 1;
        const auto codes = Delete(ordinary_uris, trace_id, nullptr);
        for (size_t j = 0; j < ordinary_indices.size(); ++j) {
            if (j >= codes.size()) {
                result.items[ordinary_indices[j]] = {
                    DataStorageDeleteOutcome::kRetained, EC_ERROR, "incomplete_result"};
                continue;
            }
            result.items[ordinary_indices[j]] = {DataStorageDeleteOutcome::kDeleted, codes[j], nullptr};
        }
        return result;
    }
    virtual std::vector<bool> Exist(const std::vector<DataStorageUri> &storage_uris) = 0;
    // A promoted standby may have replicated locations newer than its cached topology.
    virtual void OnHotStandbyPromotion() {}
    // A low-latency version of Exist(). Implementations must return ASAP, or conservatively
    // return false-positive results (e.g., all true) when low latency cannot be guaranteed.
    // Views in storage_uris are only valid for the duration of this synchronous call and must
    // not be retained after returning or captured by asynchronous callbacks.
    virtual std::vector<bool> MightExist(const std::vector<std::string_view> &storage_uris) {
        return std::vector<bool>(storage_uris.size(), true);
    }
    virtual bool SupportsMightExistSpecs() const noexcept { return false; }
    // Return one result per location in input order. The pointers are borrowed only for this call.
    virtual std::vector<bool> MightExistSpecs(const std::vector<const LocationSpecStorage *> &storages) {
        return std::vector<bool>(storages.size(), true);
    }

    // Whether any node of this storage is draining. Optional capability, default false: most
    // backends have no draining concept. Same latency contract as GetDrainingDeadlineMs.
    virtual bool HasDrainingNodes() const { return false; }

    // Per-URI draining deadline of the node holding it, indexed like storage_uris:
    //   0   the node is not draining, or the backend cannot tell;
    //   >0  draining, absolute deadline in epoch ms;
    //   -1  draining, but the backend does not report a deadline.
    // Same latency contract as MightExist: return cached in-memory state only, never do network
    // or disk I/O and never wait for a background refresh, because this runs on the read hot path.
    // Views in storage_uris are only valid for this synchronous call and must not be retained
    // after returning or captured by asynchronous callbacks.
    // The conservative direction is the opposite of MightExist: answer all 0 when unsure.
    // MightExist leans all-true when it cannot guarantee low latency; here a false positive
    // triggers a real replica copy, while a false negative only drops one layer of protection.
    virtual std::vector<int64_t> GetDrainingDeadlineMs(const std::vector<std::string_view> &storage_uris) {
        return std::vector<int64_t>(storage_uris.size(), 0);
    }

    // Whether deadlines can be queried per spec directly. A supporting backend reads the node
    // identity from the spec, so callers need not recompose a URI per spec (recomposition is pure
    // overhead for compact storage).
    virtual bool SupportsGetDrainingDeadlineMsSpecs() const noexcept { return false; }

    // One deadline per spec, flattened in storages order (each storage's specs by index). Values
    // and latency contract match GetDrainingDeadlineMs; pointers are borrowed only for this call.
    // The default returns empty rather than one 0 per spec: this header only forward-declares
    // LocationSpecStorage (as with MightExistSpecs, data_storage does not depend on meta), so
    // SpecCount() is unavailable here. Empty means "cannot tell"; callers fall back to the URI
    // path on a length mismatch, which keeps the conservative direction.
    virtual std::vector<int64_t> GetDrainingDeadlineMsSpecs(const std::vector<const LocationSpecStorage *> &storages) {
        (void)storages;
        return {};
    }
    virtual std::vector<ErrorCode> Lock(const std::vector<DataStorageUri> &storage_uris) = 0;
    virtual std::vector<ErrorCode> UnLock(const std::vector<DataStorageUri> &storage_uris) = 0;

    // 跨存储后端复制：把 src_uris[i] 的数据复制到 dst_uris[i]（多层存储迁移 Copy 路径用）。
    // 可选能力，默认不支持（返回逐项 EC_UNIMPLEMENTED）；支持复制的后端（如 TairMempool）按需 override。
    // 同步语义：返回时复制已完成（内部可异步提交+轮询）。
    // 前置：src_uris.size() == dst_uris.size()。
    // 后置：返回 vector.size() 必须等于 src_uris.size()，逐项对应每个 URI 的复制结果。
    //        调用方依赖此长度等式判断完整性；短返回会被视为整体失败。
    virtual std::vector<ErrorCode> Copy(const std::vector<DataStorageUri> &src_uris,
                                        const std::vector<DataStorageUri> &dst_uris,
                                        const std::string &trace_id) {
        return std::vector<ErrorCode>(src_uris.size(), EC_UNIMPLEMENTED);
    }

    // Opt-in also requires Copy/Delete allocation safety: Delete must return a
    // retryable failure while a Copy may still access that allocation, retaining
    // the allocation and preventing reuse. This applies after caller timeout,
    // cancellation and manager restart; Copy task persistence is not provided.
    virtual bool SupportsAsyncCopy() const { return false; }

    // Native asynchronous copy.  A successful return means the backend owns
    // the completion callback and will invoke it exactly once.  A rejected
    // request has no remote side effect unless acceptance_unknown is true.
    virtual AsyncCopySubmitResult CopyAsync(const std::vector<DataStorageUri> &src_uris,
                                            const std::vector<DataStorageUri> &dst_uris,
                                            const std::string &operation_id,
                                            const std::string &trace_id,
                                            const AsyncCopyOptions &options,
                                            AsyncCopyCompletion completion) {
        (void)dst_uris;
        (void)operation_id;
        (void)trace_id;
        (void)options;
        (void)completion;
        AsyncCopySubmitResult result;
        result.status = src_uris.empty() ? EC_BADARGS : EC_UNIMPLEMENTED;
        result.detail = "backend does not support asynchronous copy";
        return result;
    }

    // Best-effort request only.  EC_OK means the coordinator accepted the
    // cancellation intent, not that PACE proved the target drained.
    virtual ErrorCode RequestCancelAsyncCopy(const std::string &operation_id) {
        (void)operation_id;
        return EC_UNIMPLEMENTED;
    }

protected:
    inline bool IsAvailable() const { return Enabled() && is_available_.load(std::memory_order_acquire); }

protected:
    StorageConfig config_;
    std::shared_ptr<MetricsRegistry> metrics_registry_;
    std::shared_ptr<DataStorageMetricsCollector> metrics_collector_;

private:
    std::atomic_bool is_open_ = false;
    std::atomic_bool enabled_ = true;
    std::atomic_bool is_available_ = false;
};

} // namespace kv_cache_manager
