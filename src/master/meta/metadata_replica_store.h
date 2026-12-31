#pragma once

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "src/master/meta/meta_rocks_backend.h"
#include "src/master/meta/metadata_recovery.h"
#include "src/master/meta/metadata_replication.h"
#include "src/master/meta/metadata_store_runtime.h"

namespace kv_cache_manager {

struct MetadataCheckpoint;

// A standby owns the same Local/Rocks data representation without running
// CacheManager sessions, reclamation, registry recovery, or outbound replication.
class MetadataReplicaStore {
public:
    struct Options {
        // kvcm.meta_replication.replica_storage_uri may include replica_queue_wait_ms=0..5000.
        // A positive value bounds one retry of a full disk queue during both replay and streaming.
        std::string storage_uri;
        size_t max_instances = 1024;
        MetadataRecoveryInbox::Options recovery_inbox;
        size_t recovery_scan_batch_size = 1000;
        std::function<bool()> recovery_cancelled;
        // Includes the caller. One worker preserves the ordered, serial scan.
        size_t recovery_scan_workers = 4;
        // Includes the caller. One uses the original single-batch replay.
        size_t recovery_replay_workers = 1;
    };

    explicit MetadataReplicaStore(Options options);
    ~MetadataReplicaStore();
    MetadataReplicaStore(const MetadataReplicaStore &) = delete;
    MetadataReplicaStore &operator=(const MetadataReplicaStore &) = delete;

    ErrorCode OpenInstance(const MetadataReplicationOrigin &origin,
                           const std::function<bool()> &admitted = {}) noexcept;
    void ConfirmInitialOrigin(const MetadataReplicationOrigin &origin) noexcept;
    using RecoveryProgress = MetadataRecoveryProgress;
    ErrorCode ReadLocalOrigin(const std::string &instance_id, MetadataReplicationOrigin &out) noexcept;
    // Keep pending removals out of the new streams, with their original indexes intact for takeover.
    ErrorCode RebindHotReplica(const std::vector<MetadataReplicationOrigin> &origins,
                               const std::vector<std::string> &retired = {},
                               const std::vector<std::string> &deleting = {}) noexcept;
    // After freezing the receiver, remove retired instances now and close their stores off the promotion path.
    void DiscardRetired(const std::vector<std::string> &ids);
    // A complete catalog no longer lists these pending deletes. Without a marker, preserve the disk copies.
    void ReleaseMissingDeletes(const std::vector<std::string> &ids);
    // Includes a detached writer that still owns the path after Local has returned to service.
    bool IsRetiring(const std::string &id) const;
    // Called by the recovery worker with the receiver frozen. A reset clears the new attempt only.
    // Restore rolls it back. Discard commits to the new image and releases the parked one.
    bool ParkForRecovery() noexcept;
    bool RestoreParkedReplica() noexcept;
    void DiscardParkedReplica() noexcept;
    bool HasParkedReplica() const noexcept;
    void ResetForRecovery() noexcept;
    ErrorCode BeginRecovery(const MetadataReplicationOrigin &origin,
                            const std::vector<uint64_t> &start,
                            const std::string &token) noexcept;
    ErrorCode ReceiveRecoveryBatch(const std::string &instance_id,
                                   const std::string &token,
                                   uint32_t lane_id,
                                   uint64_t first_sequence,
                                   std::vector<MetadataMutation> mutations) noexcept;
    std::vector<uint64_t> GetReceivedProgress(const std::string &instance_id, const std::string &token) const;
    RecoveryProgress GetRecoveryProgress(const std::string &instance_id, const std::string &token) const;
    ErrorCode LoadRecoveryBaseline(const std::string &instance_id,
                                   const std::string &token,
                                   const MetadataCheckpoint *checkpoint = nullptr,
                                   const std::string *expected_copy_id = nullptr) noexcept;
    ErrorCode CompleteRecovery(const std::string &instance_id,
                               const std::string &token,
                               const std::vector<uint64_t> &target) noexcept;
    void CancelRecovery(const std::string &instance_id, const std::string &token) noexcept;

    ErrorCode ApplyBatch(const std::string &instance_id,
                         uint32_t lane_id,
                         uint64_t first_sequence,
                         std::vector<MetadataMutation> mutations) noexcept;
    std::pair<std::vector<uint64_t>, std::vector<uint64_t>> GetProgress(const std::string &instance_id) const;
    MetadataBackupStatus GetBackupStatus(const std::string &instance_id) const;
    std::map<std::string, MetaRocksBackend::StorageStats> GetRocksStorageStats() const;
    ErrorCode GetHotOrigins(std::vector<MetadataReplicationOrigin> &out, bool include_deleting = false) const;
    void DisableRetiredReads(const std::vector<std::string> &retired);
    ErrorCode TakeHotRuntime(const std::string &instance_id,
                             MetadataStoreRuntime &out,
                             bool for_removal = false) noexcept;
    // Missing keys keep their slots. With a prefix filter, the first key
    // without a match ends the lookup. Loss of the replica invalidates the query.
    ErrorCode ReadLocations(const std::string &instance_id,
                            const KeyVector &keys,
                            CompactLocationsPerKey &locations,
                            std::vector<ErrorCode> &errors,
                            const std::function<bool(const CacheLocation &)> &prefix_filter = {}) const;
    ErrorCode Get(const std::string &instance_id,
                  const KeyVector &keys,
                  CacheLocationMapVector &locations,
                  PropertyMapVector &properties) noexcept;
    void Stop() noexcept;
    void
    SetBeforeWriteHookForTesting(const std::string &instance_id, uint32_t lane_id, std::function<ErrorCode()> hook);
    void SetBeforeReplayBatchHookForTesting(const std::string &instance_id, std::function<void(uint32_t)> hook);

private:
    ErrorCode ApplyBatchInternal(const std::string &instance_id,
                                 uint32_t lane_id,
                                 uint64_t first_sequence,
                                 std::vector<MetadataMutation> mutations,
                                 const std::string *recovery_token) noexcept;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace kv_cache_manager
