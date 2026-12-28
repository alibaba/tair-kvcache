#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <forward_list>
#include <functional>
#include <future>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "src/master/common/error_code.h"
#include "src/master/data_storage/storage_config.h"
#include "src/master/manager/delete_admission.h"
#include "src/master/manager/delete_limits.h"
#include "src/master/manager/primary_epoch_guard.h"
#include "src/master/manager/schedule_plan_executor.h"
#include "src/master/meta/cache_location.h"
#include "src/master/meta/types.h"
#include "src/master/metrics/metrics_registry.h"

namespace kv_cache_manager {

#ifndef KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER
#define KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(name)                                                                 \
public:                                                                                                                \
    DECLARE_METRICS_NAME_(cache_reclaimer, name);                                                                      \
    DEFINE_GET_METRICS_COUNTER_(cache_reclaimer, name)                                                                 \
                                                                                                                       \
private:                                                                                                               \
    DECLARE_METRICS_COUNTER_(cache_reclaimer, name);
#endif

#ifndef KVCM_GAUGE_METRICS_FOR_CACHE_RECLAIMER
#define KVCM_GAUGE_METRICS_FOR_CACHE_RECLAIMER(name)                                                                   \
public:                                                                                                                \
    DECLARE_METRICS_NAME_(cache_reclaimer, name);                                                                      \
    DEFINE_GET_METRICS_GAUGE_(cache_reclaimer, name)                                                                   \
                                                                                                                       \
private:                                                                                                               \
    DECLARE_METRICS_GAUGE_(cache_reclaimer, name);
#endif

class CacheReclaimStrategy;
class CacheLocation;
class EventManager;
class GroupCacheBudget;
class InstanceGroup;
class InstanceGroupQuota;
class InstanceInfo;
class MetaIndexer;
class MetaIndexerManager;
class MetaSearcherManager;
class MigrationManager;
class MigrationStrategy;
class RegistryManager;
class RequestContext;
class SchedulePlanExecutor;
class WriteLocationManager;
struct CacheLocationDelRequest;
struct PlanExecuteResult;

struct CacheReclaimerAsyncDeleteConfig {
    std::uint64_t inflight_delete_timeout_ms{60000};
    std::uint64_t pending_location_limit_per_group_type{DeleteLimits::kDefaultPendingLocationLimitPerGroupType};
    std::uint64_t pending_bytes_limit_per_group_type{DeleteLimits::kDefaultPendingBytesLimitPerGroupType};
    std::uint64_t pending_delete_handler_limit{1024};
    std::uint64_t pending_bytes_limit{4ULL * 1024 * 1024 * 1024 * 1024};
    uint64_t free_busy_initial_backoff_ms{50};
    uint64_t free_busy_retry_memory_limit_bytes{DeleteLimits::kDefaultRetryMemoryLimitBytes};
    int64_t orphan_writing_grace_period_ms{60LL * 60 * 1000};
};

struct CacheReclaimerGroupLruConfig {
    std::size_t max_sampling_size{65536};
    std::size_t max_delete_requests_per_round{128};
    // Group LRU needs more candidates than victims, even when the shared
    // per-Instance sampling and deletion baselines are configured equally.
    std::size_t min_sampling_ratio{4};
    // While any eligible Instance is recovering from persistent metadata
    // (e.g. async Redis), cap the Group LRU sampling ratio to avoid high-RTT
    // persistent oversampling on stale/missing timestamps. Expressed in percent
    // (125 = 1.25x del_batch_size; 0 disables the recovery cap).
    std::size_t recover_sampling_ratio_pct{125};
    // Upper bound on per-task sampling count for recovering Instances so one
    // task aligns with a single Redis RANDOMKEY batch (0 disables the cap).
    std::size_t recover_sampling_size_per_task{250};
};

/**
 * @brief Manages cache reclamation operations to free up memory by
 * removing the least valuable entries
 *
 * The CacheReclaimer is responsible for periodically checking and
 * removing expired or less frequently used cache entries based on
 * configured policies.  It operates in its own dedicated thread and
 * uses various strategies like LRU, LFU, and TTL for determining which
 * entries to reclaim.
 *
 * The reclaimer works by:
 * 1. Running a periodic cron job in a separate thread
 * 2. Checking if reclamation is needed based on quota usage and time
 *    thresholds
 * 3. Sampling keys from instances and identifying the least valuable
 *    ones
 * 4. Submitting deletion requests for locations in CLS_SERVING status,
 *    or CLS_WRITING locations whose write session is no longer active
 *    (i.e. orphaned after a server restart)
 *
 * @note This class is not thread-safe and should only be accessed by
 * the cache-manager thread.
 */
class CacheReclaimer {
public:
    using BytesByStorageType = std::array<std::uint64_t, static_cast<std::size_t>(DataStorageType::COUNT)>;
    using CountsByStorageType = std::array<std::uint64_t, static_cast<std::size_t>(DataStorageType::COUNT)>;

    struct PendingLocationKey {
        std::string instance_id;
        std::int64_t block_key;
        std::string location_id;

        bool operator<(const PendingLocationKey &other) const noexcept {
            return std::tie(instance_id, block_key, location_id) <
                   std::tie(other.instance_id, other.block_key, other.location_id);
        }
        bool operator==(const PendingLocationKey &other) const noexcept {
            return instance_id == other.instance_id && block_key == other.block_key && location_id == other.location_id;
        }
    };

    struct AgeStats {
        int64_t min_us = INT64_MAX;
        int64_t max_us = 0;
        int64_t avg_us = 0;
        void Clear();
    };

    /**
     * @brief Delete default constructor
     */
    CacheReclaimer() = delete;

    /**
     * @brief Construct a new CacheReclaimer object
     *
     * @param sampling_size_total Total key sampling size per round
     * @param sampling_size_per_task The key sampling size per sub-task per round
     * @param batching_size The deleting request key size
     * @param sleep_interval_ms The idling time
     * @param worker_size The worker thread pool size
     * @param registry_manager Shared pointer to RegistryManager for
     * retrieving instance groups and instances
     * @param meta_indexer_manager Shared pointer to MetaIndexerManager
     * for getting keys of an instance
     * @param meta_searcher_manager Shared pointer to MetaSearcherManager
     * for cache location info query
     * @param sched_plan_executor Shared pointer to SchedulePlanExecutor
     * for submitting deletion tasks
     * @param metrics_registry Shared pointer to MetricsRegistry
     * for cache-reclaimer related metrics data management
     * @param event_manager Shared pointer to EventManager for event
     * publish
     * @param write_location_manager Shared pointer to WriteLocationManager
     * used to detect orphaned CLS_WRITING locations whose write session
     * is no longer active
     */
    CacheReclaimer(std::size_t sampling_size_total,
                   std::size_t sampling_size_per_task,
                   std::size_t batching_size,
                   std::uint32_t sleep_interval_ms,
                   std::uint32_t worker_size,
                   std::shared_ptr<RegistryManager> registry_manager,
                   std::shared_ptr<MetaIndexerManager> meta_indexer_manager,
                   std::shared_ptr<MetaSearcherManager> meta_searcher_manager,
                   std::shared_ptr<SchedulePlanExecutor> sched_plan_executor,
                   std::shared_ptr<MetricsRegistry> metrics_registry,
                   std::shared_ptr<EventManager> event_manager,
                   std::shared_ptr<WriteLocationManager> write_location_manager,
                   CacheReclaimerAsyncDeleteConfig async_delete_config = {},
                   std::shared_ptr<MigrationManager> migration_manager = nullptr,
                   CacheReclaimerGroupLruConfig group_lru_config = {});

    /**
     * @brief Delete copy constructor
     */
    CacheReclaimer(const CacheReclaimer &) = delete;

    /**
     * @brief Delete move constructor
     */
    CacheReclaimer(CacheReclaimer &&) = delete;

    /**
     * @brief Delete copy assignment operator
     */
    CacheReclaimer &operator=(const CacheReclaimer &) = delete;

    /**
     * @brief Delete move assignment operator
     */
    CacheReclaimer &operator=(CacheReclaimer &&) = delete;

    /**
     * @brief Destroy the CacheReclaimer object and clean up resources
     *
     * This will stop the reclaimer thread if it is running.
     */
    ~CacheReclaimer();
    void SetPrimaryEpochProvider(PrimaryEpochGuard::Provider provider) {
        primary_epoch_guard_.SetProvider(std::move(provider));
    }

    /**
     * @brief Start the execution of the working thread that performs
     *        the reclaiming cron job
     *
     * There can only be 0 or 1 job existing at any given time.
     *
     * @return ErrorCode indicating success or failure of the operation
     * - EC_OK: Job started successfully
     * - EC_EXIST: A job is already running
     * - EC_ERROR: Error occurred, e.g., required dependencies
     *   are null
     */
    ErrorCode Start() noexcept;

    /**
     * @brief Stop the reclaiming cron job and wait for its finishing
     *
     * This method will block until the reclaimer thread has finished
     * executing.
     */
    void Stop() noexcept;

    /**
     * @brief Check if the reclaiming job is running
     *
     * @return true if the reclaiming job is running
     * @return false if the reclaiming job is stopped
     */
    [[nodiscard]] bool IsRunning() noexcept;

    /**
     * @brief Pause or resume the reclaiming job
     *
     * When paused, the reclaiming cron job will be idling
     */
    void Pause() noexcept;
    void Resume() noexcept;

    /**
     * @brief Check if the reclaiming job is paused/resumed
     *
     * @return true if the reclaiming job is paused
     * @return false if the reclaiming job is resumed
     */
    [[nodiscard]] bool IsPaused() const noexcept;

    /**
     * @brief Get the current sampling size
     *
     * @param request_context The context of the request
     * @return std::size_t Number of keys sampled per instance in a
     * single reclaiming round
     */
    const CacheReclaimerAsyncDeleteConfig &async_delete_config() const noexcept { return async_delete_config_; }
    const CacheReclaimerGroupLruConfig &group_lru_config() const noexcept { return group_lru_config_; }

    [[nodiscard]] std::size_t GetSamplingSize(const RequestContext *request_context) const noexcept;

    /**
     * @brief Set the sampling size
     *
     * @param request_context The context of the request
     * @param sampling_size Number of keys to sample per instance in a
     * single reclaiming round.  Value must be in range [0, kSizeLimit)
     * @return ErrorCode indicating success or failure of the operation
     * - EC_OK: Value set successfully
     * - EC_OUT_OF_RANGE: Value is outside the valid range
     */
    [[nodiscard]] ErrorCode SetSamplingSize(const RequestContext *request_context, std::size_t sampling_size) noexcept;

    /**
     * @brief Get the current batching size
     *
     * @param request_context The context of the request
     * @return std::size_t Maximum allowed key size of one deletion
     * request submitted to the executor
     */
    [[nodiscard]] std::size_t GetBatchingSize(const RequestContext *request_context) const noexcept;

    /**
     * @brief Set the batching size
     *
     * @param request_context The context of the request
     * @param batching_size Maximum allowed key size of one deletion
     * request submitted to the executor.  Value must be in range
     * [0, kSizeLimit)
     * @return ErrorCode indicating success or failure of the operation
     * - EC_OK: Value set successfully
     * - EC_OUT_OF_RANGE: Value is outside the valid range
     */
    [[nodiscard]] ErrorCode SetBatchingSize(const RequestContext *request_context, std::size_t batching_size) noexcept;

    /**
     * @brief Get the sleep interval between cron jobs
     *
     * @param request_context The context of the request
     * @return std::uint32_t Current sleep interval of the working
     * thread between two cron jobs, in milliseconds
     */
    [[nodiscard]] std::uint32_t GetSleepIntervalMs(const RequestContext *request_context) const noexcept;

    /**
     * @brief Set the sleep interval between cron jobs
     *
     * @param request_context The context of the request
     * @param sleep_interval_ms Maximum sleep interval of the working
     * thread between two cron jobs, in milliseconds
     */
    void SetSleepIntervalMs(const RequestContext *request_context, std::uint32_t sleep_interval_ms) noexcept;

private:
    PrimaryEpochGuard primary_epoch_guard_;
    static constexpr double kEpsilon = 1e-9;
    static constexpr std::size_t kSizeLimit = 1 << 16;
    static constexpr std::size_t kIndexRoundKeys = 10000;
    static constexpr std::size_t kIndexRequestKeys = 1000;
    // timeout for key sampling worker futures to prevent indefinite blocking
    static constexpr std::uint32_t kFutureTimeoutMs = 60000;
    static const std::string kTraceIDPrefix;
    static std::string GenTraceID();

    // to retrieve the instance_group and instance list
    const std::shared_ptr<RegistryManager> registry_manager_;
    // to get the keys of an instance
    const std::shared_ptr<MetaIndexerManager> meta_indexer_manager_;
    // to query the location status
    const std::shared_ptr<MetaSearcherManager> meta_searcher_manager_;
    // for submitting the deleting tasks
    const std::shared_ptr<SchedulePlanExecutor> sched_plan_executor_;
    // for metrics
    const std::shared_ptr<MetricsRegistry> metrics_registry_;
    // for event publish
    const std::shared_ptr<EventManager> event_manager_;
    // to detect orphaned CLS_WRITING locations during reclaiming
    const std::shared_ptr<WriteLocationManager> write_location_manager_;
    // to query active migration tasks for source-side protection（可为空：未启用迁移时）
    const std::shared_ptr<MigrationManager> migration_manager_;
    // Startup-only configuration; no public mutation API.
    CacheReclaimerGroupLruConfig group_lru_config_;

    // represents the object of the associated working thread
    std::thread reclaimer_;

    // communicates the job status with the working thread
    std::mutex job_state_mutex_; // the mutex to protect the condition
    std::condition_variable cv_job_state_;
    bool job_state_flag_; // the condition, true: job running, false: job stopped

    // communicates the pause/resume status with the working thread
    std::atomic<bool> pause_flag_;

    // controls how many keys would be sampled per instance in a single
    // reclaiming round
    // range: [0, kSizeLimit)
    // default to 1000
    std::atomic<std::size_t> sampling_size_;
    // sampling_size_per_task_ == 0 || sampling_size_per_task_ >= sampling_size_ means single thread key sampling
    // else use multi thread key sampling
    std::atomic<std::size_t> sampling_size_per_task_;

    // controls the maximum allowed key size of one del request that
    // would be submitted to the executor
    // range: [0, kSizeLimit)
    // default to 100
    std::atomic<std::size_t> batching_size_;

    // controls the maximum sleep interval of the working thread between
    // two cron jobs, in milliseconds
    // default to 100
    std::atomic<std::uint32_t> sleep_interval_ms_;

    // controls the maximum wait time for key sampling worker futures
    // default to kFutureTimeoutMs
    std::atomic<std::uint32_t> future_timeout_ms_;

    const CacheReclaimerAsyncDeleteConfig async_delete_config_;
    const std::shared_ptr<FreeBusyResources> free_busy_resources_;

    std::mutex task_queue_mutex_;
    std::condition_variable cv_task_queue_;
    std::deque<std::function<void()>> task_queue_;
    std::atomic<bool> worker_stop_;
    std::vector<std::thread> workers_;
    void WorkerRoutine();
    void SubmitTask(const std::function<void()> &task);

    // tracks the number of sampling tasks currently executing on
    // workers; incremented on submit, decremented on task completion
    std::atomic<std::size_t> in_flight_sampling_tasks_{0};

    struct PendingBlockLocation {
        std::int64_t block_key{0};
        std::string location_id;
    };

    // Two-level hash index (instance_id -> block_key -> inline-1 location slot)
    // replacing a large std::set<PendingLocationKey> RB-tree on the single-threaded
    // ReclaimCron hot path. Most blocks have a single pending location (stored inline
    // without allocating a vector); multi-location blocks spill into `extra`.
    class PendingLocationIndex {
    public:
        struct BlockLocations {
            std::string first;
            std::vector<std::string> extra;
            bool has_first{false};

            bool Contains(std::string_view location_id) const noexcept {
                if (has_first && first == location_id) {
                    return true;
                }
                for (const auto &id : extra) {
                    if (id == location_id) {
                        return true;
                    }
                }
                return false;
            }

            bool Insert(std::string_view location_id) {
                if (!has_first) {
                    first.assign(location_id.data(), location_id.size());
                    has_first = true;
                    return true;
                }
                if (Contains(location_id)) {
                    return false;
                }
                extra.emplace_back(location_id.data(), location_id.size());
                return true;
            }

            bool Erase(std::string_view location_id) noexcept {
                if (has_first && first == location_id) {
                    if (extra.empty()) {
                        first.clear();
                        has_first = false;
                    } else {
                        first = std::move(extra.back());
                        extra.pop_back();
                    }
                    return true;
                }
                for (std::size_t i = 0; i < extra.size(); ++i) {
                    if (extra[i] == location_id) {
                        extra[i] = std::move(extra.back());
                        extra.pop_back();
                        return true;
                    }
                }
                return false;
            }

            bool Empty() const noexcept { return !has_first && extra.empty(); }
        };

        using BlockMap = std::unordered_map<std::int64_t, BlockLocations>;

        // Non-owning read-only view bound to one instance's block map.
        // Valid until the next mutation of PendingLocationIndex.
        class InstanceView {
        public:
            InstanceView() = default;
            explicit InstanceView(const BlockMap *map) noexcept : map_(map) {}

            explicit operator bool() const noexcept { return map_ != nullptr; }

            bool Contains(std::int64_t block_key, std::string_view location_id) const noexcept {
                if (!map_) {
                    return false;
                }
                const auto it = map_->find(block_key);
                return it != map_->end() && it->second.Contains(location_id);
            }

            void SnapshotBlock(std::int64_t block_key, std::vector<std::string> &out) const {
                out.clear();
                if (!map_) {
                    return;
                }
                const auto it = map_->find(block_key);
                if (it == map_->end() || !it->second.has_first) {
                    return;
                }
                const auto &slot = it->second;
                out.reserve(1 + slot.extra.size());
                out.push_back(slot.first);
                if (!slot.extra.empty()) {
                    out.insert(out.end(), slot.extra.begin(), slot.extra.end());
                    std::sort(out.begin(), out.end());
                }
            }

        private:
            const BlockMap *map_{nullptr};
        };

        InstanceView FindInstance(const std::string &instance_id) const noexcept {
            const auto it = by_instance_.find(instance_id);
            return it == by_instance_.end() ? InstanceView() : InstanceView(&it->second);
        }

        template <typename OnDuplicate>
        void InsertBatch(const std::string &instance_id,
                         const std::vector<PendingBlockLocation> &locations,
                         OnDuplicate &&on_duplicate) {
            if (locations.empty()) {
                return;
            }
            auto &block_map = by_instance_[instance_id];
            for (const auto &location : locations) {
                if (!InsertInBlockMap(block_map, location.block_key, location.location_id)) {
                    on_duplicate(location);
                }
            }
        }

        void EraseBatch(const std::string &instance_id,
                        const std::vector<PendingBlockLocation> &locations) noexcept {
            if (locations.empty()) {
                return;
            }
            const auto inst_it = by_instance_.find(instance_id);
            if (inst_it == by_instance_.end()) {
                return;
            }
            auto &block_map = inst_it->second;
            for (const auto &location : locations) {
                EraseInBlockMap(block_map, location.block_key, location.location_id);
            }
            if (block_map.empty()) {
                by_instance_.erase(inst_it);
            }
        }

        std::size_t size() const noexcept { return total_count_; }
        bool empty() const noexcept { return total_count_ == 0; }
        void clear() noexcept {
            by_instance_.clear();
            total_count_ = 0;
        }
        bool Contains(const std::string &instance_id,
                      std::int64_t block_key,
                      std::string_view location_id) const noexcept {
            return FindInstance(instance_id).Contains(block_key, location_id);
        }
        std::size_t count(const PendingLocationKey &key) const noexcept {
            return Contains(key.instance_id, key.block_key, key.location_id) ? 1 : 0;
        }
        std::pair<bool, bool> insert(const PendingLocationKey &key) {
            const bool inserted = InsertInBlockMap(by_instance_[key.instance_id], key.block_key, key.location_id);
            return {inserted, inserted};
        }
        std::size_t erase(const PendingLocationKey &key) {
            const auto inst_it = by_instance_.find(key.instance_id);
            if (inst_it == by_instance_.end()) {
                return 0;
            }
            const bool erased = EraseInBlockMap(inst_it->second, key.block_key, key.location_id);
            if (erased && inst_it->second.empty()) {
                by_instance_.erase(inst_it);
            }
            return erased ? 1 : 0;
        }

    private:
        bool InsertInBlockMap(BlockMap &block_map, std::int64_t block_key, std::string_view location_id) {
            if (!block_map[block_key].Insert(location_id)) {
                return false;
            }
            ++total_count_;
            return true;
        }

        bool EraseInBlockMap(BlockMap &block_map, std::int64_t block_key, std::string_view location_id) noexcept {
            const auto block_it = block_map.find(block_key);
            if (block_it == block_map.end() || !block_it->second.Erase(location_id)) {
                return false;
            }
            if (block_it->second.Empty()) {
                block_map.erase(block_it);
            }
            --total_count_;
            return true;
        }

        std::unordered_map<std::string, BlockMap> by_instance_;
        std::size_t total_count_{0};
    };

    // a singly-linked list to help inspect the deleting result in a
    // non-blocking way
    struct DeleteHandler {
        const std::shared_ptr<RequestContext> req_ctx_;
        const std::string ins_id_;
        const std::string ins_gr_;
        const std::uint64_t blk_count_;
        const std::uint64_t loc_count_;
        const std::vector<PendingBlockLocation> pending_locations_;
        const BytesByStorageType bytes_by_type_;
        const CountsByStorageType location_counts_by_type_;
        const std::uint64_t predicted_deleted_keys_;
        const std::chrono::steady_clock::time_point submitted_at_;
        const std::chrono::steady_clock::time_point credit_deadline_;
        bool credit_enabled_;
        bool outcome_unknown_reported_;
        std::future<PlanExecuteResult> fut_;
        std::shared_ptr<std::atomic<bool>> ready_;
        std::shared_ptr<DeleteReservation> reservation_;
        std::shared_ptr<GroupCacheBudget> index_budget_;

        DeleteHandler(std::shared_ptr<RequestContext> req_ctx,
                      std::string ins_id,
                      std::string ins_gr,
                      std::uint64_t blk_count,
                      std::uint64_t loc_count,
                      std::vector<PendingBlockLocation> pending_locations,
                      BytesByStorageType bytes_by_type,
                      CountsByStorageType location_counts_by_type,
                      std::uint64_t predicted_deleted_keys,
                      std::chrono::steady_clock::time_point submitted_at,
                      std::chrono::steady_clock::time_point credit_deadline,
                      std::future<PlanExecuteResult> fut,
                      std::shared_ptr<std::atomic<bool>> ready = nullptr);
    };
    std::forward_list<DeleteHandler> delete_handlers_;

    // Owned by the cron thread. Budget identity separates a recreated group
    // from outstanding deletes submitted under its previous name.
    struct IndexRound {
        std::uint64_t sample{0};
        std::size_t pending{0};
        bool succeeded{false};
        bool partial{false};
    };
    std::unordered_map<std::shared_ptr<GroupCacheBudget>, IndexRound> index_rounds_;
    void FinishIndexDelete(DeleteHandler &handler, ErrorCode status) noexcept;

    struct GroupStorageTypeKey {
        std::string instance_group;
        DataStorageType storage_type;

        bool operator<(const GroupStorageTypeKey &other) const noexcept {
            return std::tie(instance_group, storage_type) < std::tie(other.instance_group, other.storage_type);
        }
    };

    struct PendingQuota {
        std::uint64_t location_count{0};
        std::uint64_t bytes{0};
    };

    PendingLocationIndex pending_locations_;
    std::map<std::string, BytesByStorageType> credited_delete_bytes_by_group_;
    std::map<std::string, std::uint64_t> predicted_deleted_keys_by_group_;
    std::map<GroupStorageTypeKey, PendingQuota> pending_quota_by_group_type_;
    std::uint64_t pending_delete_handler_count_{0};
    std::uint64_t pending_delete_bytes_{0};
    std::set<GroupStorageTypeKey> reported_group_type_metric_keys_;
    std::set<std::string> reported_group_metric_keys_;

    // record instance group water level exceed flags
    class WaterLevelExceed {
    public:
        WaterLevelExceed();
        ~WaterLevelExceed() = default;

        bool index_water_level_exceed{false};
        std::size_t SamplingWeight(const InstanceInfo &instance, const MetaIndexer &indexer) const noexcept;

        [[nodiscard]] bool GetGeneralWaterLevelExceed() const noexcept;
        [[nodiscard]] bool GetGroupBytesWaterLevelExceed() const noexcept;
        [[nodiscard]] bool GetGroupKeysWaterLevelExceed() const noexcept;
        [[nodiscard]] bool GetWaterLevelExceedByType(const DataStorageType &type) const noexcept;
        void SetGroupBytesWaterLevelExceed(bool value) noexcept;
        void SetGroupKeysWaterLevelExceed(bool value) noexcept;
        void SetWaterLevelExceedByType(const DataStorageType &type, bool value) noexcept;

        [[nodiscard]] bool CheckGroupWaterLevelExceed() const noexcept;       // general or any storage type exceed
        [[nodiscard]] bool CheckStorageTypeWaterLevelExceed() const noexcept; // any single storage type exceed

    private:
        bool group_bytes_water_level_exceed_;
        bool group_keys_water_level_exceed_;

        using array_t_ = std::array<bool, static_cast<std::size_t>(DataStorageType::COUNT)>;
        using size_t_ = array_t_::size_type;

        // group water level exceed flag array by storage type
        // slot 0: DATA_STORAGE_TYPE_UNKNOWN **UNUSED**
        // slot 1: DATA_STORAGE_TYPE_HF3FS exceed flag
        // slot 2: DATA_STORAGE_TYPE_MOONCAKE exceed flag
        // slot 3: DATA_STORAGE_TYPE_TAIR_MEMPOOL exceed flag
        // slot 4: DATA_STORAGE_TYPE_NFS exceed flag
        // slot 5: DATA_STORAGE_TYPE_VCNS_HF3FS **UNUSED** (merged into HF3FS)
        // slot 6: DATA_STORAGE_TYPE_DUMMY exceed flag (testing only)
        // slot 7: DATA_STORAGE_TYPE_EVENT_REPORT_L1P5 exceed flag
        // slot 8: DATA_STORAGE_TYPE_EVENT_REPORT_L2 exceed flag
        // slot 9: DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD exceed flag
        array_t_ water_level_exceed_by_type_;
    };

    enum class FairWeightDimension {
        NONE,
        STORAGE_TYPE_BYTES,
        GROUP_BYTES,
        GROUP_KEYS,
    };

    struct FairReclaimPlanItem {
        std::shared_ptr<const InstanceInfo> instance_info;
        std::string instance_id;
        std::uint64_t weight{0};
        std::size_t raw_batch_size{0};
        std::size_t raw_sampling_size{0};
        std::size_t batch_size{0};
        std::size_t sampling_size{0};
        std::size_t original_index{0};
    };

    struct FairReclaimPlan {
        FairWeightDimension weight_dimension{FairWeightDimension::NONE};
        std::size_t configured_batch_size{0};
        std::size_t configured_sampling_size{0};
        std::size_t normalized_sampling_size{0};
        std::size_t group_batch_size{0};
        std::size_t group_sampling_size{0};
        std::size_t effective_instance_count{0};
        std::size_t zero_weight_instance_count{0};
        std::size_t capped_item_count{0};
        bool sampling_size_normalized{false};
        std::vector<FairReclaimPlanItem> items;
    };

    struct FairRotationState {
        // IDs only: budgets and InstanceInfo are always taken from the current plan.
        std::deque<std::string> instance_ids;
    };

    // Owned by the cron thread; Stop() may clear it after joining that thread.
    std::map<std::string, FairRotationState> fair_rotation_by_group_;

    struct GroupLruPlanItem {
        std::shared_ptr<const InstanceInfo> instance_info;
        std::size_t sampling_size{0};
    };

    struct GroupLruPlan {
        std::size_t eligible_instance_count{0};
        std::size_t normalized_sampling_size{0};
        std::size_t configured_batch_size{0};
        std::size_t theoretical_batch_size{0};
        std::size_t sampling_size{0};
        bool partial{false};
        std::vector<GroupLruPlanItem> items;
    };

    struct GroupLruCandidate {
        std::size_t instance_index;
        std::int64_t block_key;
        std::int64_t lru_time_us;
    };

    struct GroupLruSelectedCandidate {
        GroupLruCandidate candidate;
        CacheLocationMap locations;
    };

    struct SamplingResult {
        ErrorCode ec{ErrorCode::EC_ERROR};
        ReclaimCandidateVector candidates;
    };

    struct GroupLruInstanceState {
        std::size_t remaining{0};
        std::size_t outstanding{0};
        bool started{false};
        bool failed{false};
        bool collected{false};
        std::shared_ptr<std::atomic<bool>> cancelled{std::make_shared<std::atomic<bool>>(false)};
        std::map<std::int64_t, std::int64_t> times;

        std::size_t sampled{0};
        std::size_t checked{0};
        std::size_t eligible{0};
        // Unread positions for this Instance in the current global window.
        std::vector<std::size_t> positions;
    };

    struct GroupLruCollectionStats {
        std::size_t successful_sampling_size{0};
        std::size_t unique_sampled_keys{0};
        std::size_t eligibility_read_keys{0};
        std::size_t eligibility_read_batches{0};
        std::size_t target{0};
    };

    // Retain the current window so a quota deferral can resume the same cold scan.
    struct GroupLruCandidatePool {
        explicit GroupLruCandidatePool(std::size_t size);

        const std::size_t window_size;
        std::vector<GroupLruInstanceState> states;
        std::vector<GroupLruCandidate> samples;
        std::vector<GroupLruSelectedCandidate> selected;
        std::deque<GroupLruSelectedCandidate> overflow;
        std::chrono::steady_clock::time_point deadline;
        std::size_t usable_samples{0};
        std::size_t next{0};
        std::size_t window_end{0};
        std::vector<std::uint8_t> eligible;
        CacheLocationMapVector window_locations;
        GroupLruCollectionStats stats;
    };

    struct GroupLruRotationState {
        std::deque<std::string> instance_ids;
        // Prefer the first waiter when it is in the required cold prefix.
        bool prioritize_location_waiter{false};
        // Only consumed by the next sampling round, never by a saturated pool.
        std::optional<std::string> timed_out_instance;
    };

    std::map<std::string, GroupLruRotationState> group_lru_rotation_by_group_;
    // The cron thread shares one warning interval across all Groups.
    std::chrono::steady_clock::time_point next_group_lru_timeout_warning_{};

    InstanceGroupQuota GetReclaimQuota(const InstanceGroup &group) const;

    /**
     * @brief Calculate the group's WaterLevelExceed data
     *
     * @param request_context The context of the request
     * @param instance_group_name Name of the instance group to check
     * @param instance_group_quota Quota info for the instance group
     * @param reclaim_strategy Strategy to use for reclamation decisions
     * @param instance_infos Vector of instance information
     * @param index_budget Optional local index watermark for this group
     * @return shared pointer to the result WaterLevelExceed data
     */
    [[nodiscard]] std::shared_ptr<WaterLevelExceed>
    GetWaterLevelExceed(const RequestContext *request_context,
                        const std::string &instance_group_name,
                        const InstanceGroupQuota &instance_group_quota,
                        const std::shared_ptr<CacheReclaimStrategy> &reclaim_strategy,
                        const std::vector<std::shared_ptr<const InstanceInfo>> &instance_infos,
                        const std::shared_ptr<GroupCacheBudget> &index_budget = nullptr) noexcept;

    /**
     * @brief Determine if a reclamation should be triggered for an
     * instance group based on the passed-in WaterLevelExceed instance
     *
     * A reclamation is triggered based on multiple criteria:
     * 1. Group total used percentage exceeds quota threshold
     * 2. Group total used percentage of key count exceeds threshold
     * 3. A storage type used percentage exceeds its quota threshold
     * 4. Sampled group index usage reaches the memory reclaim watermark
     *
     * @param water_level_exceed shared pointer to WaterLevelExceed
     * @return true for trigger and verse visa
     */
    static bool IsTriggerReclaiming(const std::shared_ptr<WaterLevelExceed> &water_level_exceed);

    enum class ReclaimAttempt {
        Deferred,
        EmptyIndexSample,
        Submitted
    };

    /**
     * @brief Reclaim cache entries using LRU (Least Recently Used)
     * strategy
     *
     * This method samples keys from each instance, retrieves their LRU
     * timestamps, sorts them, and deletes the oldest keys up to the
     * batching size limit.
     *
     * @param request_context A shared_ptr that holds the context of the
     * request
     * @param instance_info Instance information to process
     * @param water_level_exceed the detailed trigger result
     * @param delay_before_delete_ms delay milliseconds for executor
     */
    ReclaimAttempt ReclaimByLRU(const std::shared_ptr<RequestContext> &request_context,
                                const std::shared_ptr<const InstanceInfo> &instance_info,
                                const WaterLevelExceed &water_level_exceed,
                                std::int32_t delay_before_delete_ms) noexcept;

    ReclaimAttempt SubmitLruBatch(const std::shared_ptr<RequestContext> &request_context,
                                  const std::shared_ptr<const InstanceInfo> &instance_info,
                                  const WaterLevelExceed &water_level_exceed,
                                  CacheLocationDelRequest &request) noexcept;

    ReclaimAttempt ReclaimByLRUWithBudget(const std::shared_ptr<RequestContext> &request_context,
                                          const std::shared_ptr<const InstanceInfo> &instance_info,
                                          const WaterLevelExceed &water_level_exceed,
                                          std::int32_t delay_before_delete_ms,
                                          std::size_t sampling_size,
                                          std::size_t batching_size) noexcept;

    ReclaimAttempt ReclaimByLRUImpl(const std::shared_ptr<RequestContext> &request_context,
                                    const std::shared_ptr<const InstanceInfo> &instance_info,
                                    const WaterLevelExceed &water_level_exceed,
                                    std::int32_t delay_before_delete_ms,
                                    bool use_fair_budget,
                                    std::size_t sampling_size,
                                    std::size_t batching_size) noexcept;

    /**
     * @brief Reclaim cache entries using LFU (Least Frequently Used)
     * strategy
     *
     * Currently not implemented and falls back to LRU strategy.
     *
     * @param request_context A shared_ptr that holds the context of the
     * request
     * @param instance_info Instance information to process
     * @param water_level_exceed the detailed trigger result
     * @param delay_before_delete_ms delay milliseconds for executor
     */
    ReclaimAttempt ReclaimByLFU(const std::shared_ptr<RequestContext> &request_context,
                                const std::shared_ptr<const InstanceInfo> &instance_info,
                                const WaterLevelExceed &water_level_exceed,
                                std::int32_t delay_before_delete_ms) noexcept;

    /**
     * @brief Reclaim cache entries using TTL (Time To Live) strategy
     *
     * Currently not implemented and falls back to LRU strategy.
     *
     * @param request_context A shared_ptr that holds the context of the
     * request
     * @param instance_info Instance information to process
     * @param water_level_exceed the detailed trigger result
     * @param delay_before_delete_ms delay milliseconds for executor
     */
    ReclaimAttempt ReclaimByTTL(const std::shared_ptr<RequestContext> &request_context,
                                const std::shared_ptr<const InstanceInfo> &instance_info,
                                const WaterLevelExceed &water_level_exceed,
                                std::int32_t delay_before_delete_ms) noexcept;

    struct ReclaimResult {
        bool water_level_exceeded{false};
        bool made_progress{false};
        bool empty_index_sample{false};
    };

    ReclaimResult TryReclaimOnGroup(const std::shared_ptr<RequestContext> &request_context,
                                    const std::shared_ptr<const InstanceGroup> &instance_group) noexcept;

    ReclaimResult
    TryReclaimOnGroupLegacy(const std::shared_ptr<RequestContext> &request_context,
                            const std::shared_ptr<const InstanceGroup> &instance_group,
                            const InstanceGroupQuota &quota,
                            const std::vector<std::shared_ptr<const InstanceInfo>> &instance_infos) noexcept;

    ReclaimResult TryReclaimOnGroupFair(const std::shared_ptr<RequestContext> &request_context,
                                        const std::shared_ptr<const InstanceGroup> &instance_group,
                                        const InstanceGroupQuota &quota,
                                        const std::vector<std::shared_ptr<const InstanceInfo>> &instance_infos,
                                        const std::shared_ptr<GroupCacheBudget> &index_budget) noexcept;

    [[nodiscard]] bool BuildFairReclaimPlan(const RequestContext *request_context,
                                            const WaterLevelExceed &water_level_exceed,
                                            const std::vector<std::shared_ptr<const InstanceInfo>> &instance_infos,
                                            std::size_t configured_sampling_size,
                                            std::size_t configured_batch_size,
                                            FairReclaimPlan &out_plan,
                                            bool equal_weights = false) const noexcept;

    [[nodiscard]] static bool AllocateFairBudget(std::size_t total_budget,
                                                 const std::vector<std::uint64_t> &weights,
                                                 const std::vector<std::string> &instance_ids,
                                                 std::vector<std::size_t> &out_allocations) noexcept;

    [[nodiscard]] static const char *FairWeightDimensionName(FairWeightDimension dimension) noexcept;

    [[nodiscard]] std::vector<std::size_t> PrepareFairExecutionOrder(const std::string &instance_group,
                                                                     const FairReclaimPlan &plan) noexcept;

    void PruneFairRotationStates(const std::vector<std::shared_ptr<const InstanceGroup>> &instance_groups) noexcept;

    ReclaimResult TryReclaimOnGroupLru(const std::shared_ptr<RequestContext> &request_context,
                                       const std::shared_ptr<const InstanceGroup> &instance_group,
                                       const InstanceGroupQuota &quota,
                                       const std::vector<std::shared_ptr<const InstanceInfo>> &instance_infos,
                                       const std::shared_ptr<GroupCacheBudget> &index_budget) noexcept;

    bool BuildGroupLruPlan(const RequestContext *request_context,
                           const std::string &instance_group,
                           const WaterLevelExceed &scope,
                           const std::vector<std::shared_ptr<const InstanceInfo>> &instance_infos,
                           std::size_t configured_sampling_size,
                           std::size_t configured_batch_size,
                           GroupLruPlan &out_plan) noexcept;
    static std::size_t GroupLruBatchSize(const GroupLruPlan &plan, std::size_t successful_sampling_size) noexcept;
    static bool SameReclaimScope(const WaterLevelExceed &initial, const WaterLevelExceed &current) noexcept;
    bool CollectGroupLruCandidates(const std::shared_ptr<RequestContext> &request_context,
                                   const WaterLevelExceed &scope,
                                   GroupLruPlan &plan,
                                   GroupLruCandidatePool &pool) noexcept;
    bool FilterGroupLruCandidates(const std::shared_ptr<RequestContext> &request_context,
                                  const WaterLevelExceed &scope,
                                  const GroupLruPlan &plan,
                                  GroupLruCandidatePool &pool,
                                  std::size_t refill = 0) noexcept;

    struct SamplingNotifier;

    // The sole task-submission primitive for bounded sampling. Each task owns
    // its results/cancellation token and keeps its in-flight slot until it exits.
    std::future<SamplingResult> SubmitSamplingTask(std::function<SamplingResult()> sample,
                                                   std::shared_ptr<std::atomic<bool>> ready = nullptr,
                                                   std::shared_ptr<SamplingNotifier> notifier = nullptr);

    void HandleDelRes() noexcept;

    /**
     * @brief Main cron job function that runs in the reclaimer thread
     *
     * This function periodically:
     * 1. Sleeps for the configured interval
     * 2. Lists all instance groups
     * 3. For each group, checks if reclamation should be triggered
     * 4. If triggered, runs the appropriate reclamation strategy
     */
    void ReclaimCron() noexcept;

    // below are helper routines for internal usage
    bool DoKeySampling(const std::shared_ptr<RequestContext> &request_context,
                       const std::shared_ptr<const InstanceInfo> &instance_info,
                       ReclaimCandidateVector &out_candidates) noexcept;

    bool DoKeySamplingWithSize(const std::shared_ptr<RequestContext> &request_context,
                               const std::shared_ptr<const InstanceInfo> &instance_info,
                               std::size_t total_sampling_size,
                               bool bounded_waves,
                               ReclaimCandidateVector &out_candidates,
                               bool index_only = false) noexcept;

    bool MakeBatchByLRU(const RequestContext *request_context,
                        const std::shared_ptr<const InstanceInfo> &instance_info,
                        const ReclaimCandidateVector &candidates,
                        std::vector<std::int64_t> &out_batch,
                        AgeStats &out_lru_age_stats) const noexcept;

    bool MakeBatchByLRUWithSize(const RequestContext *request_context,
                                const std::shared_ptr<const InstanceInfo> &instance_info,
                                const ReclaimCandidateVector &candidates,
                                std::size_t batching_size,
                                std::vector<std::int64_t> &out_batch,
                                AgeStats &out_lru_age_stats) const noexcept;

    bool BuildMigrationCandidateBatch(const std::shared_ptr<RequestContext> &request_context,
                                      const std::shared_ptr<const InstanceInfo> &instance_info,
                                      std::vector<std::int64_t> &out_batch) noexcept;

    std::vector<std::vector<std::string>> SnapshotPendingLocations(const std::string &instance_id,
                                                                   const std::vector<std::int64_t> &batch) const;

    bool SubmitMigrationPrepareJob(const std::shared_ptr<RequestContext> &request_context,
                                   const std::shared_ptr<const InstanceInfo> &instance_info,
                                   const MigrationStrategy &strategy,
                                   const std::vector<std::int64_t> &batch) noexcept;

    bool FilterLocID(RequestContext *request_context,
                     const std::shared_ptr<const InstanceInfo> &instance_info,
                     const std::vector<std::int64_t> &batch,
                     const WaterLevelExceed &water_level_exceed,
                     std::vector<std::vector<std::string>> &out_loc_ids,
                     BytesByStorageType &out_bytes_by_type,
                     CountsByStorageType &out_location_counts_by_type,
                     std::uint64_t &out_predicted_deleted_keys,
                     AgeStats &out_create_age_stats) noexcept;

    bool FilterLocIDImpl(RequestContext *request_context,
                         const std::shared_ptr<const InstanceInfo> &instance_info,
                         const std::vector<std::int64_t> &batch,
                         const WaterLevelExceed &water_level_exceed,
                         std::vector<std::vector<std::string>> &out_loc_ids,
                         BytesByStorageType &out_bytes_by_type,
                         CountsByStorageType &out_location_counts_by_type,
                         std::uint64_t &out_predicted_deleted_keys,
                         AgeStats &out_create_age_stats,
                         bool eligibility_only,
                         bool maintenance_read,
                         CacheLocationDelRequest *output = nullptr,
                         bool *out_no_candidates = nullptr,
                         std::size_t *out_quota_deferred_keys = nullptr,
                         CacheLocationMapVector *out_loc_maps = nullptr,
                         const CacheLocationMapVector *prefetched_loc_maps = nullptr) noexcept;

    /**
     * @brief 评估并执行一个 instance group 的多层存储迁移（水位触发）。
     */
    void TryMigrateOnGroup(const std::shared_ptr<RequestContext> &request_context,
                           const std::shared_ptr<const InstanceGroup> &instance_group,
                           const InstanceGroupQuota &quota,
                           const std::vector<std::shared_ptr<const InstanceInfo>> &instance_infos) noexcept;

    bool SubmitDelReq(const std::shared_ptr<RequestContext> &request_context,
                      const std::shared_ptr<const InstanceInfo> &instance_info,
                      const CacheLocationDelRequest &req,
                      const BytesByStorageType &bytes_by_type,
                      const CountsByStorageType &location_counts_by_type,
                      std::uint64_t predicted_deleted_keys,
                      std::optional<std::uint64_t> selection_epoch = std::nullopt) noexcept;

    static std::uint64_t SaturatingSub(std::uint64_t lhs, std::uint64_t rhs) noexcept;
    static std::uint64_t SaturatingAdd(std::uint64_t lhs, std::uint64_t rhs) noexcept;
    BytesByStorageType GetCreditedDeleteBytes(const std::string &instance_group) const noexcept;
    std::uint64_t GetPredictedDeletedKeys(const std::string &instance_group) const noexcept;
    void AddDeleteHandlerState(const DeleteHandler &handler) noexcept;
    void DisableCredit(DeleteHandler &handler, const char *reason) noexcept;
    void ReleaseDeleteHandlerState(DeleteHandler &handler) noexcept;
    void RecordPendingLimitReject(const std::string &instance_group, const std::string &storage_type_scope) noexcept;
    void UpdateAsyncDeleteMetrics() noexcept;

    struct GroupUsageData;

    [[nodiscard]] std::shared_ptr<GroupUsageData>
    GetGroupUsageData(const RequestContext *request_context,
                      const std::vector<std::shared_ptr<const InstanceInfo>> &instance_infos) const noexcept;

    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(reclaim_cron_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(reclaim_job_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(block_submit_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(location_submit_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(block_del_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(location_del_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(credit_timeout_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(pending_limit_reject_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(free_busy_retry_attempt_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(free_busy_reject_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(free_busy_budget_skip_location_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(duplicate_pending_location_filtered_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(maintenance_touch_key_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(reclaim_no_progress_backoff_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(delete_submit_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(delete_complete_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(delete_fail_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(migration_copy_submitted_total)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(migration_mark_submitted_total)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(fair_plan_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(fair_planned_batch_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(fair_planned_sample_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(fair_zero_weight_skip_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(fair_plan_truncated_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(fair_plan_truncated_instance_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(fair_item_capped_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(fair_sampling_size_normalized_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(fair_rotation_resume_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(fair_rotation_advance_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_plan_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_partial_plan_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_plan_failure_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_eligible_instance_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_started_instance_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_collected_instance_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_skipped_instance_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_failed_instance_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_sampled_key_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_unique_sampled_key_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_eligibility_read_key_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_eligibility_read_batch_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_candidate_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_selected_block_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_submitted_block_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_invalid_time_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_delete_request_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_request_limit_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_watermark_stop_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_scope_change_stop_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_backpressure_stop_count)
    KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER(group_lru_deadline_count)
    KVCM_GAUGE_METRICS_FOR_CACHE_RECLAIMER(group_lru_collect_duration_us)
    KVCM_GAUGE_METRICS_FOR_CACHE_RECLAIMER(group_lru_sort_duration_us)
    KVCM_GAUGE_METRICS_FOR_CACHE_RECLAIMER(group_lru_submit_duration_us)

    KVCM_GAUGE_METRICS_FOR_CACHE_RECLAIMER(reclaim_cron_duration_us)
    KVCM_GAUGE_METRICS_FOR_CACHE_RECLAIMER(reclaim_quota_duration_us)
    KVCM_GAUGE_METRICS_FOR_CACHE_RECLAIMER(reclaim_job_duration_us)
    KVCM_GAUGE_METRICS_FOR_CACHE_RECLAIMER(reclaim_res_duration_us)
    KVCM_GAUGE_METRICS_FOR_CACHE_RECLAIMER(reclaim_lru_sample_duration_us)
    KVCM_GAUGE_METRICS_FOR_CACHE_RECLAIMER(reclaim_lru_batch_duration_us)
    KVCM_GAUGE_METRICS_FOR_CACHE_RECLAIMER(reclaim_lru_filter_duration_us)
    KVCM_GAUGE_METRICS_FOR_CACHE_RECLAIMER(reclaim_lru_submit_duration_us)
    KVCM_GAUGE_METRICS_FOR_CACHE_RECLAIMER(pending_delete_handler_count)
    KVCM_GAUGE_METRICS_FOR_CACHE_RECLAIMER(pending_location_count)
    KVCM_GAUGE_METRICS_FOR_CACHE_RECLAIMER(pending_delete_bytes)
    KVCM_GAUGE_METRICS_FOR_CACHE_RECLAIMER(credited_delete_bytes)
    KVCM_GAUGE_METRICS_FOR_CACHE_RECLAIMER(predicted_deleted_key_count)
    KVCM_GAUGE_METRICS_FOR_CACHE_RECLAIMER(oldest_pending_request_age_ms)
    KVCM_GAUGE_METRICS_FOR_CACHE_RECLAIMER(free_busy_reserved_bytes)
    KVCM_GAUGE_METRICS_FOR_CACHE_RECLAIMER(fair_effective_instance_count)
    KVCM_GAUGE_METRICS_FOR_CACHE_RECLAIMER(fair_planned_instance_count)
    KVCM_GAUGE_METRICS_FOR_CACHE_RECLAIMER(fair_sampled_instance_count)
    KVCM_GAUGE_METRICS_FOR_CACHE_RECLAIMER(fair_submitted_instance_count)

    KVCM_GAUGE_METRICS_FOR_CACHE_RECLAIMER(reclaim_batch_lru_age_min_us)
    KVCM_GAUGE_METRICS_FOR_CACHE_RECLAIMER(reclaim_batch_lru_age_max_us)
    KVCM_GAUGE_METRICS_FOR_CACHE_RECLAIMER(reclaim_batch_lru_age_avg_us)
    KVCM_GAUGE_METRICS_FOR_CACHE_RECLAIMER(reclaim_batch_create_age_min_us)
    KVCM_GAUGE_METRICS_FOR_CACHE_RECLAIMER(reclaim_batch_create_age_max_us)
    KVCM_GAUGE_METRICS_FOR_CACHE_RECLAIMER(reclaim_batch_create_age_avg_us)
};

#undef KVCM_COUNTER_METRICS_FOR_CACHE_RECLAIMER
#undef KVCM_GAUGE_METRICS_FOR_CACHE_RECLAIMER

} // namespace kv_cache_manager
