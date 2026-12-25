#pragma once

#include <chrono>
#include <condition_variable>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "src/master/data_storage/data_storage_backend.h"
#include "src/master/manager/delete_limits.h"
#include "src/master/manager/free_busy.h"
#include "src/master/metrics/metrics_registry.h"

namespace kv_cache_manager {

class DataStorageManager;
class DeleteAdmission;
class InstanceGroup;

ReclaimScale ReclaimWindowScale(const InstanceGroup *group);

struct DeleteTargetCost {
    std::string storage;
    std::string bucket;
    DeleteSize size;
    uint64_t retry_bytes{0};
    std::weak_ptr<DataStorageBackend> capacity_source{};
    bool adaptive_backend{false};
};

enum class DeleteBlockReason {
    Limit,
    Busy,
    Memory,
    Inactive
};

struct DeleteDemand {
    struct CachedStorage {
        std::string bucket;
        std::weak_ptr<DataStorageBackend> capacity_source{};
        bool adaptive_backend{false};
    };
    DeleteSize size;
    uint64_t retry_bytes{0};
    std::map<std::string, DeleteSize> buckets;
    std::map<std::string, DeleteTargetCost> storages;
    mutable std::map<std::string, CachedStorage, std::less<>> describe_cache;
    // Snapshot once per batch so a live group update cannot change its accounting at submission.
    bool adaptive{true};
    ReclaimScale scale{};
    void Add(const DeleteTargetCost &target);
};

class DeleteReservation {
public:
    ~DeleteReservation();
    void RetainStorageBatches(const std::set<std::string> &names);
    void ReleaseStorage(const std::string &name);
    void Finish();
    void Feedback(const std::string &storage, uint64_t busy_ms);
    bool UsesAdaptiveBackend(const CacheLocation &location) const;
    std::weak_ptr<DataStorageBackend> ExpectedBackend(const std::string &storage) const;
    bool Active() const;
    const DeleteSource source;
    const bool adaptive;
    const uint64_t generation;
    const std::shared_ptr<FreeBusyTask> protocol;

private:
    friend class DeleteAdmission;
    DeleteReservation(std::shared_ptr<DeleteAdmission> owner,
                      DeleteSource source,
                      DeleteDemand demand,
                      std::shared_ptr<FreeBusyTask> protocol);
    const std::shared_ptr<DeleteAdmission> owner_;
    DeleteDemand demand_;
    // Fixed at admission, even when adaptive pacing is off.
    std::map<std::string, std::weak_ptr<DataStorageBackend>, std::less<>> adaptive_storages_;
    std::chrono::steady_clock::time_point submitted_at_;
    bool charged_{false};
};

// The executor owns one controller. A reservation survives delayed callbacks and
// returns the source request slot exactly once, even on cancellation.
class DeleteAdmission : public std::enable_shared_from_this<DeleteAdmission> {
public:
    class BatchAppender {
    public:
        BatchAppender(DeleteAdmission &admission, DeleteSource source, DeleteDemand &selected);
        bool TryAppend(const DeleteTargetCost &target, DeleteBlockReason *reason = nullptr, bool *fits_alone = nullptr);

    private:
        DeleteAdmission &admission_;
        DeleteSource source_;
        DeleteDemand &selected_;
        std::lock_guard<std::mutex> lock_;
        std::chrono::steady_clock::time_point now_;
        std::set<std::string, std::less<>> observed_storages_;
    };

    DeleteAdmission(DeleteLimits limits,
                    std::shared_ptr<DataStorageManager> storage,
                    std::shared_ptr<MetricsRegistry> metrics);
    DeleteTargetCost Describe(const CacheLocation &location,
                              size_t instance_length,
                              DeleteSource source,
                              const std::string &group,
                              const DeleteDemand &selected) const;
    // On rejection, fits_alone tells the LRU selector if this Location can fit an empty window.
    bool TryAppend(DeleteSource source,
                   DeleteDemand &selected,
                   const DeleteTargetCost &target,
                   DeleteBlockReason *reason = nullptr,
                   bool *fits_alone = nullptr);
    uint64_t RemainingRequests(DeleteSource source, bool adaptive = true) const;
    std::shared_ptr<DeleteReservation> TryReserve(DeleteSource source,
                                                  const DeleteDemand &demand,
                                                  DeleteBlockReason *reason = nullptr,
                                                  std::optional<uint64_t> expected_generation = std::nullopt);
    // Select by the empty-window size, then wait for that entire prefix. A transient
    // shortage never fragments a page. Waiting takes place on the Trim caller.
    enum class TrimResult {
        Accepted,
        TooLarge,
        Cancelled
    };
    TrimResult ReserveTrim(const std::vector<DeleteTargetCost> &targets,
                           size_t begin,
                           uint64_t generation,
                           size_t &end,
                           std::shared_ptr<DeleteReservation> &reservation,
                           ReclaimScale scale = {},
                           bool adaptive = true);
    void SetPaused(bool value);
    bool Accepting(uint64_t generation) const;
    uint64_t Generation() const { return resources->generation.load(); }
    const DeleteLimits limits;
    const std::shared_ptr<FreeBusyResources> resources;

private:
    friend class BatchAppender;
    friend class DeleteReservation;
    using Clock = std::chrono::steady_clock;
    struct SizeGauges {
        Gauge locations, bytes;
        std::optional<DeleteSize> last{};
        void Set(DeleteSize size) {
            if (!last || last->locations != size.locations || last->bytes != size.bytes) {
                locations = static_cast<double>(size.locations);
                bytes = static_cast<double>(size.bytes);
                last = size;
            }
        }
    };
    struct WindowBlocks {
        Counter group, cooldown, recovery;
    };
    struct Bucket {
        DeleteSize used;
        StorageReclaimCapacity capacity;
        bool adaptive{false};
        ReclaimScale last_scale{};
        bool has_last_scale{false};
        // Only used to bound recovery. A reporting request never supplies its group settings.
        ReclaimScale recovery_scale{0.0, 0.0};
        double decay_factor{ReclaimScale::kDefaultDecayFactor};
        DeleteSize baseline;
        DeleteSize effective;
        Clock::time_point changed{}, cooldown{}, observe{};
        std::chrono::milliseconds interval{0};
        bool success{false};
        SizeGauges used_gauges, effective_gauges;
    };
    const DeleteSourceLimit &SourceLimit(DeleteSource source, bool adaptive) const;
    bool FitsSourceLocked(DeleteSource source,
                          bool adaptive,
                          DeleteSize size,
                          uint64_t retry_bytes,
                          bool empty,
                          DeleteBlockReason *reason) const;
    bool FitsBucketLocked(DeleteSource source,
                          const std::string &key,
                          DeleteSize size,
                          ReclaimScale scale,
                          bool empty,
                          Clock::time_point now,
                          DeleteBlockReason *reason);
    bool FitsNextLocked(DeleteSource source,
                        const DeleteDemand &selected,
                        const DeleteTargetCost &next,
                        bool empty,
                        Clock::time_point now,
                        DeleteBlockReason *reason,
                        bool observe_capacity = true);
    std::shared_ptr<DeleteReservation>
    TryReserveLocked(DeleteSource source, const DeleteDemand &demand, DeleteBlockReason *reason = nullptr);
    DeleteSize Hard(const std::string &bucket) const;
    DeleteSize Baseline(const std::string &bucket, const StorageReclaimCapacity &capacity, ReclaimScale scale) const;
    Bucket &GetBucketLocked(const std::string &key, Clock::time_point now);
    void ObserveCapacityLocked(const DeleteTargetCost &target, Clock::time_point now);
    DeleteSize RefreshWindow(const std::string &key, Bucket &bucket, ReclaimScale scale, Clock::time_point now);
    void ReleaseLocked(DeleteReservation &reservation, const DeleteSize &size, const std::string &bucket);
    std::shared_ptr<DataStorageManager> storage_;
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::array<DeleteSourceLimit, 3> used_{};
    std::map<std::string, Bucket> buckets_;
    Clock::time_point next_idle_prune_{};
    std::array<WindowBlocks, 3> window_blocks_;
    Counter trim_wait_count_, trim_wait_us_;
    bool paused_{false};
};

} // namespace kv_cache_manager
