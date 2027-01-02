#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "src/master/common/error_code.h"
#include "src/master/meta/metadata_checkpoint.h"
#include "src/master/meta/metadata_replication.h"
#include "src/master/meta/metadata_store_runtime.h"

namespace grpc {
class Service;
}

namespace kv_cache_manager {

namespace proto::replication {
class OpenSessionRequest;
class OpenSessionResponse;
class ApplyBatchRequest;
class ApplyBatchResponse;
class GetProgressRequest;
class GetProgressResponse;
class PrepareRecoveryRequest;
class PrepareRecoveryResponse;
class RecoveryManifestRequest;
class RecoveryManifestResponse;
class RecoveryFileRequest;
class RecoveryFileResponse;
class PullRecoveryRequest;
class PullRecoveryResponse;
class FinishRecoveryRequest;
class FinishRecoveryResponse;
} // namespace proto::replication

struct MetadataReplicationSourceIdentity {
    std::string source_id;
    uint64_t leader_epoch = 0;
};

struct MetadataReplicationStreamSpec {
    MetadataReplicationOrigin origin;
    std::shared_ptr<MetadataReplicationBuffer> buffer;
};

enum class MetadataReplicationState {
    kStopped,
    kConnecting,
    kStreaming,
    kNeedsBootstrap,
    kRecovering,
};

struct MetadataReplicationStreamProgress {
    std::string instance_id;
    MetadataReplicationState state = MetadataReplicationState::kStopped;
    std::vector<uint64_t> published;
    std::vector<uint64_t> memory;
    std::vector<uint64_t> durable;
    MetadataBackupStatus backup;
    std::string peer_endpoint;
    std::optional<uint32_t> peer_slot;
    std::string peer_owner;
    std::string copy_id;
    bool confirmed = false;
};

class MetadataReplicationServiceGRpc;

// Stable metric values. Never use RPC messages or file names as metric labels.
enum class MetadataRecoveryFailure {
    kNone = 0,
    kNoBaseline = 1,
    kSource = 2,
    kCheckpoint = 3,
    kDiskSpace = 4,
    kInvalidCheckpoint = 5,
    kLoad = 6,
    kReplay = 7,
    kTimeout = 8,
    kCancelled = 9,
    kInternal = 10,
    kInbox = 11,
};

class MetadataReplicationController {
public:
    struct SourcePeer {
        uint32_t slot;
        std::string endpoint;
    };
    struct Options {
        std::string peer_endpoint;
        std::string group_id;
        std::string baseline_id;
        size_t worker_count = 2;
        size_t max_batch_records = 4096;
        size_t max_batch_bytes = 4u << 20;
        int64_t rpc_timeout_ms = 1000;
        int64_t retry_interval_ms = 100;
        std::string recovery_work_directory;
        // Maximum interval without progress during remote bootstrap.
        int64_t recovery_timeout_ms = 300000;
        uint64_t recovery_max_snapshot_bytes = 1ULL << 40;
        uint32_t recovery_chunk_bytes = 1u << 20;
        uint64_t recovery_bytes_per_second = 64u << 20;
        std::string recovery_target_directory;
        uint64_t recovery_min_free_bytes = 0;
        // 固定成员模式下除本机外的所有节点，与 peer_endpoint 互斥。
        std::vector<SourcePeer> source_peers;
        std::optional<uint32_t> local_slot;
        std::string topology_id;
        std::string local_owner;
    };

    using Progress = std::pair<std::vector<uint64_t>, std::vector<uint64_t>>;

    struct Callbacks {
        std::function<bool(const MetadataReplicationOrigin &)> validate_source;
        // Only an already confirmed session may use cached authority during a coordination timeout.
        std::function<bool(const MetadataReplicationOrigin &, bool confirmed)> validate_stream;
        std::function<ErrorCode(const MetadataReplicationOrigin &, const std::function<bool()> &)> open_instance;
        std::function<ErrorCode(const std::string &, uint32_t, uint64_t, std::vector<MetadataMutation>)> apply_batch;
        std::function<Progress(const std::string &)> get_progress;
        std::function<MetadataBackupStatus(const std::string &)> get_backup_status;
        std::function<void(const MetadataReplicationOrigin &)> source_accepted;
        // Only planned handoff probes request a fresh authority and eligibility check.
        std::function<bool(const MetadataReplicationOrigin &)> validate_handoff;
    };

    struct RecoveryCallbacks {
        std::function<bool(const MetadataReplicationOrigin &)> validate_primary;
        std::function<bool(const MetadataReplicationOrigin &)> validate_recovery_source;
        std::function<bool(const std::string &, const std::string &)> validate_target;
        std::function<bool(const MetadataReplicationOrigin &, const std::string &)> select_standby;
        std::function<ErrorCode(const MetadataReplicationOrigin &, const std::string &, MetadataCheckpoint &)>
            create_checkpoint;
        std::function<ErrorCode(const MetadataReplicationOrigin &, const std::vector<uint64_t> &, const std::string &)>
            begin;
        std::function<ErrorCode(
            const std::string &, const std::string &, uint32_t, uint64_t, std::vector<MetadataMutation>)>
            receive;
        std::function<MetadataRecoveryProgress(const std::string &, const std::string &)> progress;
        std::function<ErrorCode(
            const std::string &, const std::string &, const MetadataCheckpoint *, const std::string *)>
            load_baseline;
        std::function<ErrorCode(const std::string &, const std::string &, const std::vector<uint64_t> &)> complete;
        std::function<void(const std::string &, const std::string &)> cancel;
        std::function<void(bool, const std::string &)> finished;
        std::function<bool()> can_retry_prepare;
        std::function<std::vector<std::string>()> retired_instances;
    };

    enum class RecoveryState {
        kIdle,
        kRunning,
        kComplete,
        kFailed
    };
    struct RecoverySnapshot {
        RecoveryState state = RecoveryState::kIdle;
        std::string error;
        bool finishing = false;
        bool finish_unconfirmed = false;
        uint64_t attempts = 0;
        uint64_t failures = 0;
        uint64_t consecutive_failures = 0;
        MetadataRecoveryFailure last_failure = MetadataRecoveryFailure::kNone;
        uint64_t last_success_timestamp_seconds = 0;
        double duration_seconds = 0;
        // Per attempt, across all instances. The total grows as new manifests arrive.
        uint64_t downloaded_bytes = 0;
        uint64_t total_bytes = 0;
    };

    class HandoffTarget {
    public:
        std::optional<uint32_t> PeerSlot() const noexcept { return peer_slot_; }
        const std::string &PeerProcessId() const noexcept { return peer_process_id_; }
        const std::string &PeerOwner() const noexcept { return peer_owner_; }
        const std::string &ReplicaCopyId() const noexcept { return copy_id_; }
        std::vector<std::pair<std::string, std::vector<uint64_t>>> PublishedPositions() const;

    private:
        friend class MetadataReplicationController;
        struct Stream {
            size_t index = 0;
            uint64_t session_generation = 0;
            std::string instance_id;
            std::string session_id;
            std::string peer_process_id;
            std::vector<uint64_t> published;
        };
        uint64_t id_ = 0;
        uint64_t source_generation_ = 0;
        uint64_t transport_generation_ = 0;
        std::optional<uint32_t> peer_slot_;
        std::string peer_process_id_;
        std::string peer_owner_;
        std::string copy_id_;
        std::vector<Stream> streams_;
    };

    MetadataReplicationController(Options options, Callbacks callbacks);
    ~MetadataReplicationController();
    MetadataReplicationController(const MetadataReplicationController &) = delete;
    MetadataReplicationController &operator=(const MetadataReplicationController &) = delete;

    void SetRecoveryCallbacks(RecoveryCallbacks callbacks);
    // With before_begin, keep the frozen hot copy until the source admits recovery.
    bool StartRecovery(const std::string &source_endpoint,
                       const std::string &receiver_endpoint,
                       std::function<void()> before_begin = {});
    bool RunLocalRecovery(const std::function<MetadataRecoveryFailure()> &recover);
    bool CanInstallCheckpoint(const MetadataCheckpoint &checkpoint) const;
    void CancelRecovery() noexcept;
    // The hook observes the point before/after the terminal success claim.
    void SetRecoveryCompletionHookForTesting(std::function<void(bool)> hook);
    bool RecoveryRunning() const noexcept;
    RecoverySnapshot GetRecoverySnapshot() const;

    bool StartSource(const MetadataReplicationSourceIdentity &identity,
                     const std::vector<MetadataReplicationStreamSpec> &streams);
    bool AddSourceStream(const MetadataReplicationStreamSpec &spec);
    // Revokes sending and cancels RPCs without joining workers or calling back into election.
    void StopSource() noexcept;
    void ClearPrimary() noexcept { StopSource(); }
    // Revocation is nonblocking; freezing waits only admitted memory callbacks.
    void RevokeReceiver() noexcept;
    void FreezeReceiver();
    // Fence old callbacks before rebinding a confirmed hot copy with fresh sessions.
    bool RebindReceiver(const std::vector<MetadataReplicationOrigin> &origins, const std::function<bool()> &rebind);
    // A local token for fencing in-flight lookups across replica replacement or failure.
    uint64_t ReceiverReadGeneration() const noexcept;
    bool HasRecentReceiverContact() const;
    bool HasHealthyReceiverStreams() const;
    bool HasHealthyReceiverStreams(const std::vector<MetadataReplicationOrigin> &expected,
                                   bool require_connection = false) const;
    // A missing source window stops streaming, but does not invalidate memory already applied.
    bool CanRetainReceiver(const std::vector<MetadataReplicationOrigin> &expected) const;
    bool AwaitingSourceConfirmation() const;
    void Stop() noexcept;
    grpc::Service *grpc_service() noexcept;
    std::vector<MetadataReplicationStreamProgress> GetSnapshot() const;
    // Capture after draining the memory mutation publishers. Check schedules live
    // peer probes and returns EC_NOENT until every lane is confirmed in memory.
    ErrorCode CaptureHandoffTarget(uint64_t epoch,
                                   HandoffTarget &target,
                                   std::optional<uint32_t> peer_slot = std::nullopt);
    ErrorCode CheckHandoffTarget(const HandoffTarget &target);
    void CancelHandoffTarget(const HandoffTarget &target) noexcept;

private:
    friend class MetadataReplicationServiceGRpc;
    bool InstallReceiver(const std::vector<MetadataReplicationOrigin> &origins,
                         uint64_t generation,
                         const std::function<bool()> &rebind);
    void PrepareRecovery(const proto::replication::PrepareRecoveryRequest &,
                         proto::replication::PrepareRecoveryResponse &);
    void GetRecoveryManifest(const proto::replication::RecoveryManifestRequest &,
                             proto::replication::RecoveryManifestResponse &);
    void ReadRecoveryFile(const proto::replication::RecoveryFileRequest &, proto::replication::RecoveryFileResponse &);
    void PullRecovery(const proto::replication::PullRecoveryRequest &, proto::replication::PullRecoveryResponse &);
    void FinishRecovery(const proto::replication::FinishRecoveryRequest &,
                        proto::replication::FinishRecoveryResponse &);
    void OpenSession(const proto::replication::OpenSessionRequest &request,
                     proto::replication::OpenSessionResponse &response);
    void ApplyBatch(const proto::replication::ApplyBatchRequest &request,
                    proto::replication::ApplyBatchResponse &response);
    void GetProgress(const proto::replication::GetProgressRequest &request,
                     proto::replication::GetProgressResponse &response);
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::unique_ptr<MetadataReplicationServiceGRpc> service_;
};

} // namespace kv_cache_manager
