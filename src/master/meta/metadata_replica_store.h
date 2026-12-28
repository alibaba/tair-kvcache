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
        std::string storage_uri;
        size_t max_instances = 1024;
        MetadataRecoveryInbox::Options recovery_inbox;
        size_t recovery_scan_batch_size = 1000;
        std::function<bool()> recovery_cancelled;
    };

    explicit MetadataReplicaStore(Options options);
    ~MetadataReplicaStore();
    MetadataReplicaStore(const MetadataReplicaStore &) = delete;
    MetadataReplicaStore &operator=(const MetadataReplicaStore &) = delete;

    ErrorCode OpenInstance(const MetadataReplicationOrigin &origin,
                           const std::function<bool()> &admitted = {}) noexcept;
    void ConfirmInitialOrigin(const MetadataReplicationOrigin &origin) noexcept;
    struct RecoveryProgress {
        std::vector<uint64_t> received;
        std::vector<uint64_t> memory;
        bool baseline_loaded = false;
        bool complete = false;
        bool failed = false;
    };
    ErrorCode ReadLocalOrigin(const std::string &instance_id, MetadataReplicationOrigin &out) noexcept;
    // Called after freezing incoming sessions. Keep all indexes and counters, but install new cursors.
    ErrorCode RebindHotReplica(const std::vector<MetadataReplicationOrigin> &origins) noexcept;
    // After freezing the receiver, remove retired instances now and close their stores off the promotion path.
    void DiscardRetired(const std::vector<std::string> &ids);
    bool IsRetiring(const std::string &id) const;
    void ResetForRecovery() noexcept;
    ErrorCode BeginRecovery(const MetadataReplicationOrigin &origin,
                            const std::vector<uint64_t> &start,
                            const std::string &token) noexcept;
    ErrorCode ReceiveRecoveryBatch(const std::string &instance_id,
                                   const std::string &token,
                                   uint32_t lane_id,
                                   uint64_t first_sequence,
                                   const std::vector<MetadataMutation> &mutations) noexcept;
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
                         const std::vector<MetadataMutation> &mutations) noexcept;
    std::pair<std::vector<uint64_t>, std::vector<uint64_t>> GetProgress(const std::string &instance_id) const;
    MetadataBackupStatus GetBackupStatus(const std::string &instance_id) const;
    std::map<std::string, MetaRocksBackend::StorageStats> GetRocksStorageStats() const;
    ErrorCode GetHotOrigins(std::vector<MetadataReplicationOrigin> &out) const;
    ErrorCode TakeHotRuntime(const std::string &instance_id, MetadataStoreRuntime &out) noexcept;
    // Missing keys keep their slots. Loss of the whole replica invalidates the query.
    ErrorCode ReadLocations(const std::string &instance_id,
                            const KeyVector &keys,
                            CompactLocationsPerKey &locations,
                            std::vector<ErrorCode> &errors) const;
    ErrorCode Get(const std::string &instance_id,
                  const KeyVector &keys,
                  CacheLocationMapVector &locations,
                  PropertyMapVector &properties) noexcept;
    void Stop() noexcept;
    void
    SetBeforeWriteHookForTesting(const std::string &instance_id, uint32_t lane_id, std::function<ErrorCode()> hook);

private:
    ErrorCode ApplyBatchInternal(const std::string &instance_id,
                                 uint32_t lane_id,
                                 uint64_t first_sequence,
                                 const std::vector<MetadataMutation> &mutations,
                                 const std::string *recovery_token) noexcept;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace kv_cache_manager
