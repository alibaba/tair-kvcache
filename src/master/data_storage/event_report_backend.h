#pragma once

#include <atomic>
#include <condition_variable>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include "src/master/data_storage/data_storage_backend.h"
#include "src/master/data_storage/snapshot_uri_utils.h"
#include "src/master/data_storage/storage_config.h"
#include "src/master/metrics/metrics_registry.h"

namespace kv_cache_manager {

// Unified backend for event-reporting storage types.
// Location_id prefix, metrics prefix, and protocol string are constants.
class EventReportBackend : public DataStorageBackend {
public:
    using CleanupCallback =
        std::function<void(const std::string &instance_id, const std::string &host_ip_port, uint64_t generation)>;
    struct QueryVisibilityState {
        bool strict = false;
        std::string committed_version;
        std::vector<std::string> mediums;
        EventReportClientTag client_tag;
    };
    struct ClientReportContext {
        static constexpr const char *kSupersededClientId = "superseded_client_id";

        EventReportClientTag tag;
        uint64_t generation = 0;
        bool replaced_identity = false;
        const char *skip_reason = nullptr;
    };
    // Transparent ordering lets GetHostCacheState probe the request snapshot
    // with a string_view borrowed from CacheLocation::id without allocating a
    // reporter-host string for every block.
    using QueryVisibilitySnapshot = std::map<std::string, QueryVisibilityState, std::less<>>;

    EventReportBackend() = delete;
    explicit EventReportBackend(std::shared_ptr<MetricsRegistry> metrics_registry);
    ~EventReportBackend() override;

    // --- DataStorageBackend interface ---
    DataStorageType GetType() override;
    bool Available() override;
    // Dynamic disable is also an admission cancellation event. Wake snapshot
    // and delta waiters so they fail immediately instead of waiting for the
    // configured drain timeout before observing the unavailable state.
    // Report admission and grace-window changes must be serialized with maintenance.
    void SetEnabled(bool enabled) override {
        DataStorageBackend::SetEnabled(enabled);
        SetAvailable(enabled);
    }
    void SetAvailable(bool available) override;
    double GetStorageUsageRatio(const std::string &trace_id) const override;
    ErrorCode Open(const StorageConfig &config, const std::string &trace_id) override;
    ErrorCode DoOpen(const StorageConfig &config, const std::string &trace_id) override;
    ErrorCode Close() override;

    std::vector<std::pair<ErrorCode, DataStorageUri>> Create(const std::vector<std::string> &keys,
                                                             size_t size_per_key,
                                                             const std::string &trace_id,
                                                             std::function<void()> cb) override;
    std::vector<ErrorCode> Delete(const std::vector<DataStorageUri> &storage_uris,
                                  const std::string &trace_id,
                                  std::function<void()> cb) override;
    std::vector<bool> Exist(const std::vector<DataStorageUri> &storage_uris) override;
    // Conservative context-free storage check. Public cache queries use
    // CacheManager's location-aware checker because this interface has no
    // instance id or stable location id with which to validate legacy and
    // mixed-generation metadata.
    std::vector<bool> MightExist(const std::vector<std::string_view> &storage_uris) override;
    std::vector<ErrorCode> Lock(const std::vector<DataStorageUri> &storage_uris) override;
    std::vector<ErrorCode> UnLock(const std::vector<DataStorageUri> &storage_uris) override;

    // --- Event reporting methods ---
    void SetCleanupCallback(CleanupCallback cb);
    bool IsCleanupCallbackSet() const { return cleanup_cb_set_.load(std::memory_order_acquire); }

    ErrorCode RegisterNode(const std::string &instance_id,
                           const std::string &host_ip_port,
                           const std::vector<std::string> &mediums,
                           ClientReportContext *client = nullptr);
    // Rebuilds a missing process-local reporter entry on the first valid
    // report from a fresh caller or after KVCM restart. Unlike an explicit
    // REGISTER, the fast path does not refresh liveness, revive an unavailable
    // reporter, or clear a same-process unregister tombstone.
    ErrorCode EnsureNodeRegistered(const std::string &instance_id,
                                   const std::string &host_ip_port,
                                   const std::vector<std::string> &mediums,
                                   ClientReportContext *client = nullptr);
    ErrorCode UnregisterNode(const std::string &instance_id, const std::string &host_ip_port);
    ErrorCode UnregisterNodeForHostDown(const std::string &instance_id,
                                        const std::string &host_ip_port,
                                        uint64_t &out_generation,
                                        ClientReportContext *client = nullptr);
    ErrorCode UnregisterNodeIfGeneration(const std::string &instance_id,
                                         const std::string &host_ip_port,
                                         uint64_t expected_generation);
    ErrorCode OnHeartbeat(const std::string &instance_id,
                          const std::string &host_ip_port,
                          const std::map<std::string, std::string> &system_status,
                          ClientReportContext *client = nullptr);
    ErrorCode CheckClientReport(const ReporterSnapshotKey &reporter_key, ClientReportContext *client) const;
    void SetNodeUnavailable(const std::string &instance_id, const std::string &host_ip_port);
    bool IsNodeRegistered(const std::string &instance_id, const std::string &host_ip_port) const;
    bool IsNodeAvailable(const std::string &instance_id, const std::string &host_ip_port) const;
    uint64_t GetNodeGeneration(const std::string &instance_id, const std::string &host_ip_port) const;

    std::string BuildLocationId(const std::string &medium, const std::string &host_ip_port) const;
    bool ParseLocationId(const std::string &location_id, std::string &out_medium, std::string &out_host_ip_port) const;
    bool ParseLocationIdView(std::string_view location_id,
                             std::string_view &out_medium,
                             std::string_view &out_host_ip_port) const noexcept;
    std::string HostSuffix(const std::string &host_ip_port) const;
    // A delta lease pins the committed token until every metadata mutation in
    // that ReportEvent request has completed. If this reporter is replacing
    // its full snapshot, new deltas wait up to the configured snapshot gate
    // timeout for commit/abort instead of racing it.
    ErrorCode BeginDeltaMutation(const ReporterSnapshotKey &reporter_key,
                                 std::string &out_committed_version,
                                 uint64_t *out_lifecycle_generation = nullptr,
                                 bool *out_created_generation = nullptr,
                                 ClientReportContext *client = nullptr);
    void EndDeltaMutation(const ReporterSnapshotKey &reporter_key,
                          uint64_t lifecycle_generation = 0,
                          const std::string &expected_snapshot_version = {});
    ErrorCode BeginSnapshot(const ReporterSnapshotKey &reporter_key,
                            std::string &out_candidate_version,
                            uint64_t &out_retry_after_ms,
                            uint64_t *out_lifecycle_generation = nullptr,
                            ClientReportContext *client = nullptr);
    using LifecycleMutationLease = std::shared_ptr<std::shared_lock<std::shared_mutex>>;
    using MaintenanceBackendLease = std::shared_ptr<std::shared_lock<std::shared_mutex>>;
    enum class CleanupLeaseAcquireResult {
        kAcquired,
        kBusy,
        kStale,
    };
    enum class MaintenanceCleanupDecision {
        kKeep,
        kDeleteMetadata,
        kUnknown,
    };
    enum class MaintenanceCleanupReason {
        kStaleSnapshot,
        kDownHost,
        kRecoveryAbsentHost,
        kStaleClientId,
    };
    enum class MaintenanceProbeUnknownReason {
        kNone,
        kBackendUnavailable,
        kReporterIdentityMalformed,
        kSnapshotState,
        kLocationMalformed,
        kRecoveryGrace,
    };
    struct MaintenanceLocationProbe {
        std::string instance_id;
        std::string location_id;
        std::vector<std::string> storage_uris;
    };
    struct MaintenanceCleanupToken {
        MaintenanceCleanupReason reason{MaintenanceCleanupReason::kStaleSnapshot};
        ReporterSnapshotKey reporter_key;
        uint64_t lifecycle_generation{0};
        std::string committed_version;
        uint64_t snapshot_attempt_epoch{0};
        EventReportClientTag client_tag;
    };
    struct MaintenanceLocationProbeResult {
        MaintenanceCleanupDecision decision{MaintenanceCleanupDecision::kUnknown};
        MaintenanceProbeUnknownReason unknown_reason{MaintenanceProbeUnknownReason::kNone};
        MaintenanceCleanupToken token;
    };
    ErrorCode AcquireLifecycleMutationLease(const ReporterSnapshotKey &reporter_key,
                                            uint64_t expected_generation,
                                            LifecycleMutationLease &out_lease) const;
    ErrorCode AcquireLifecycleCleanupLease(const ReporterSnapshotKey &reporter_key,
                                           uint64_t expected_generation,
                                           LifecycleMutationLease &out_lease) const;
    ErrorCode AcquireClientCleanupLease(const ReporterSnapshotKey &reporter_key,
                                        uint64_t expected_generation,
                                        const EventReportClientTag &expected_client_tag,
                                        LifecycleMutationLease &out_lease) const;
    // Atomically fences a stale-snapshot cleanup against both reporter
    // lifecycle changes and the start of a later snapshot attempt. The lease
    // must be retained through the metadata compare-and-delete.
    ErrorCode AcquireSnapshotCleanupLease(const ReporterSnapshotKey &reporter_key,
                                          uint64_t expected_generation,
                                          const std::string &expected_snapshot_version,
                                          uint64_t expected_attempt_epoch,
                                          LifecycleMutationLease &out_lease) const;
    // Retains a lifecycle read lease through candidate validation and commit,
    // so REGISTER/HOST_DOWN cannot cross the final publication boundary.
    ErrorCode CommitSnapshotVersionIfGeneration(const ReporterSnapshotKey &reporter_key,
                                                const std::string &version,
                                                uint64_t expected_generation);
    CleanupLeaseAcquireResult AcquireDownLifecycleCleanupLease(const ReporterSnapshotKey &reporter_key,
                                                               uint64_t expected_generation,
                                                               LifecycleMutationLease &out_lease) const;
    CleanupLeaseAcquireResult AcquireAbsentReporterCleanupLease(const ReporterSnapshotKey &reporter_key,
                                                                uint64_t &out_generation,
                                                                LifecycleMutationLease &out_lease);
    // Background maintenance uses one periodic metadata scan for every
    // storage type. EventReport keeps its liveness/snapshot policy here and
    // returns only conservative metadata-cleanup decisions to the scanner.
    std::vector<MaintenanceLocationProbeResult>
    ProbeLocationsForMaintenance(const std::vector<MaintenanceLocationProbe> &probes);
    void ResetMaintenanceRecoveryGrace() noexcept;
    int64_t GetMaintenanceRecoveryGraceRemainingMs() const noexcept;
    // Pins this exact Backend incarnation in the available state while a
    // maintenance action validates reporter tokens and mutates metadata.
    // Dynamic disable and Close wait for the retained read lease.
    CleanupLeaseAcquireResult AcquireMaintenanceBackendLease(MaintenanceBackendLease &out_lease) const;
    CleanupLeaseAcquireResult AcquireMaintenanceCleanupLease(const MaintenanceCleanupToken &token,
                                                             LifecycleMutationLease &out_lease);
    bool CommitSnapshotVersion(const ReporterSnapshotKey &reporter_key, const std::string &version);
    void AbortSnapshotVersion(const ReporterSnapshotKey &reporter_key, const std::string &version);
    std::string GetSnapshotVersion(const ReporterSnapshotKey &reporter_key,
                                   const EventReportClientTag *expected_client_tag = nullptr,
                                   bool *client_matches = nullptr) const;
    void GetSnapshotVersionTokens(const ReporterSnapshotKey &reporter_key,
                                  std::string &out_committed,
                                  std::string &out_in_flight) const;
    // Returns whether the reporter is currently queryable and exposes the
    // process-local committed visibility state under node-table and reporter-state locks.
    // Strict mode is entered only by a successful complete snapshot. Before
    // that, after restart, or after an admitted snapshot aborts, callers
    // accept all well-formed historical generations to avoid false negatives.
    bool GetQueryVisibilityState(const ReporterSnapshotKey &reporter_key,
                                 bool &out_strict,
                                 std::string &out_committed,
                                 EventReportClientTag *out_client_tag = nullptr) const;
    // Captures every currently queryable reporter for one instance under one
    // node-table read lock. GetHostCacheState uses this request-level snapshot
    // instead of repeating registry/backend lookups and nodes_mutex_ acquisition
    // for every (block, location).
    void GetQueryVisibilitySnapshot(const std::string &instance_id, QueryVisibilitySnapshot &out_snapshot) const;
    uint64_t GetSnapshotAttemptEpoch(const ReporterSnapshotKey &reporter_key) const;
    int64_t GetHeartbeatTimeoutMs() const noexcept { return heartbeat_timeout_ms_; }
    int64_t GetCleanupGraceMs() const noexcept { return cleanup_grace_ms_; }
    void SetSnapshotMinIntervalMsForTest(int64_t interval_ms);
    void SetSnapshotDeltaDrainTimeoutMsForTest(int64_t timeout_ms);
    DataStorageType GetStorageType() const;

private:
    // Unit-level state-machine tests also exercise a never-opened backend.
    // Treat that state as usable, while permanently fencing operations after
    // Close and respecting DataStorageManager disablement for opened storage.
    bool AcceptingReports() const { return !retired_.load(std::memory_order_acquire) && (!IsOpen() || IsAvailable()); }
    bool Retired() const { return retired_.load(std::memory_order_acquire); }

    struct SnapshotVersionState {
        // Process-local reporter state, not a distributed lock. KVCM restart
        // clears this state; the first valid delta or snapshot rebuilds it.
        std::string committed;
        std::string in_flight;
        // Monotonically advances for every admitted snapshot attempt,
        // including attempts that later abort. Async cleanup captures this
        // value so an older task cannot reclaim writes from a later attempt.
        uint64_t attempt_epoch = 0;
        uint64_t active_delta_mutations = 0;
        int64_t last_commit_ms = 0;
        // A successful complete snapshot proves that committed is an
        // authoritative query fence. An admitted snapshot failure switches
        // back to soft visibility because in-place candidate writes may have
        // replaced committed metadata. Process-local recovery also starts
        // soft until the next successful snapshot.
        bool strict_query_visibility = false;
    };

    struct LifecycleFence {
        // Writers of generation/registered hold both mutex exclusively and
        // state_mutex, so readers need either lock. Snapshot/delta state is
        // protected by state_mutex, independently of the node-table lock.
        mutable std::shared_mutex mutex;
        mutable std::mutex state_mutex;
        std::condition_variable snapshot_state_cv;
        uint64_t generation = 0;
        bool registered = false;
        SnapshotVersionState snapshot_state;
        // Writer changes are published under both nodes_mutex_ and state_mutex.
        bool client_identity_established = false;
        EventReportClientTag client_tag;
        std::vector<EventReportClientTag> retired_client_tags;
    };
    enum class ClientEvent {
        kRegister,
        kReport,
        kHostDown
    };
    static ErrorCode
    CheckClientReportLocked(const LifecycleFence *fence, ClientEvent event, ClientReportContext *client);
    std::shared_ptr<LifecycleFence> GetOrCreateLifecycleFence(const ReporterSnapshotKey &reporter_key);
    std::shared_ptr<LifecycleFence> FindLifecycleFence(const ReporterSnapshotKey &reporter_key) const;
    std::vector<std::shared_ptr<LifecycleFence>> GetLifecycleFences() const;
    std::string ReserveSnapshotVersionToken(const ReporterSnapshotKey &reporter_key);
    void ReleaseSnapshotVersionToken(const ReporterSnapshotKey &reporter_key, const std::string &token);
    ErrorCode UnregisterNodeLocked(const std::string &instance_id,
                                   const std::string &host_ip_port,
                                   LifecycleFence &lifecycle_fence);
    struct NodeInfo {
        std::string instance_id;
        // Published nodes always own a registered fence. nodes_mutex_ pins
        // both during queries, without a separate lifecycle-map lookup.
        std::shared_ptr<LifecycleFence> lifecycle_fence;
        std::atomic<int64_t> last_heartbeat_ms{0};
        std::atomic<bool> available{true};
        std::atomic<int64_t> unavailable_since_ms{0};

        std::vector<std::string> mediums;
        mutable std::mutex status_mutex;
        std::map<std::string, std::string> last_system_status;
        MetricsTags metrics_tags;
    };

    // Caller holds the reporter lifecycle lease and nodes_mutex_. Publishes
    // and returns true only when HEARTBEAT does not change lifecycle. Success
    // releases nodes_lock; failure leaves it held.
    bool TryPublishSteadyHeartbeatLocked(const ReporterSnapshotKey &reporter_key,
                                         const LifecycleFence &lifecycle_fence,
                                         const std::map<std::string, std::string> &system_status,
                                         std::unique_lock<std::shared_mutex> &nodes_lock);

    // Caller holds the reporter lifecycle lease and nodes_mutex_. This method
    // hands protection to status_mutex, releases the global node-table lock,
    // and publishes status and metrics while the lifecycle lease pins NodeInfo.
    void PublishHeartbeatStatus(NodeInfo &info,
                                const std::map<std::string, std::string> &system_status,
                                std::unique_lock<std::shared_mutex> &nodes_lock);

    void LivenessCheckerLoop();
    void ClearNodeGauges(const NodeInfo &info);
    static int64_t NowMillis() {
        using namespace std::chrono;
        return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
    }

    EventReportStorageSpec spec_;

    // Cleanup takes backend availability -> reporter lifecycle -> metadata.
    // SetAvailable(false)/Close take the matching writer before retiring the
    // backend, so a same-name replacement cannot cross an authorized action.
    mutable std::shared_mutex maintenance_backend_mutex_;
    mutable std::shared_mutex nodes_mutex_;
    // Final metadata writes may already hold a MetaIndexer lock, while host
    // cleanup deliberately holds a lifecycle lease before taking metadata
    // locks. Each stable per-reporter fence also owns snapshot/delta state, so
    // unrelated reporters never contend on the node-table lock for admission.
    mutable std::shared_mutex lifecycle_fences_mutex_;
    std::unordered_map<ReporterSnapshotKey, std::shared_ptr<LifecycleFence>, ReporterSnapshotKeyHash> lifecycle_fences_;
    // instance_id -> (host_ip_port -> NodeInfo)
    std::unordered_map<std::string, std::unordered_map<std::string, std::unique_ptr<NodeInfo>>> instance_nodes_;
    // Persists across unregister/register to fence stale cleanup. An entry
    // without a live instance_nodes_ entry is also the same-process
    // unregister tombstone. Close() clears both maps, so the first valid
    // report after process restart can lazily rebuild the node.
    // instance_id -> (host_ip_port -> generation)
    std::unordered_map<std::string, std::unordered_map<std::string, uint64_t>> node_generation_;
    // A new Leader cannot distinguish a reporter that is still recovering
    // from one that disappeared before failover. During this backend-wide
    // grace, EventReport probes return unknown while other shared-GC rules
    // continue to run.
    std::atomic<int64_t> maintenance_recovery_deadline_ms_{0};
    // Resolves every reserved (committed or in-flight) token back to its
    // reporter. MightExist additionally validates that the token is committed.
    mutable std::shared_mutex snapshot_token_owners_mutex_;
    std::unordered_map<std::string, ReporterSnapshotKey> snapshot_token_owners_;
    int64_t snapshot_min_interval_ms_ = EventReportStorageSpec::kDefaultSnapshotMinIntervalMs;
    int64_t snapshot_delta_drain_timeout_ms_ = EventReportStorageSpec::kDefaultSnapshotDeltaDrainTimeoutMs;

    std::thread liveness_checker_thread_;
    std::atomic<bool> liveness_checker_running_{false};
    std::atomic<bool> retired_{false};
    std::mutex liveness_wait_mutex_;
    std::condition_variable liveness_wait_cv_;

    int64_t heartbeat_timeout_ms_ = EventReportStorageSpec::kDefaultHeartbeatTimeoutMs;
    int64_t cleanup_grace_ms_ = EventReportStorageSpec::kDefaultCleanupGraceMs;
    int64_t liveness_check_interval_ms_ = EventReportStorageSpec::kDefaultLivenessCheckIntervalMs;

    mutable std::mutex cleanup_cb_mutex_;
    CleanupCallback cleanup_callback_;
    std::atomic<bool> cleanup_cb_set_{false};
};

} // namespace kv_cache_manager
