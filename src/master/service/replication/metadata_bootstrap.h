#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "src/master/protocol/protobuf/metadata_replication.pb.h"
#include "src/master/service/replication/metadata_replication.h"

namespace kv_cache_manager {

class MetadataBootstrap {
public:
    struct RecoveryStream {
        MetadataReplicationStreamSpec spec;
        std::vector<uint64_t> memory;
        std::string previous_copy_id;
        std::optional<uint32_t> consumer_slot;
    };
    struct RecoveredProgress {
        std::string instance_id;
        std::vector<uint64_t> received;
        std::vector<uint64_t> offered;
        std::vector<uint64_t> required_memory;
    };
    struct Hooks {
        std::function<ErrorCode(const std::string &, uint64_t &, std::vector<RecoveryStream> &)> prepare_source;
        std::function<bool(const std::string &, uint64_t, const std::string &)> resume_source;
        std::function<void(uint64_t)> abandon_source;
        std::function<MetadataReplicationBuffer::ConsumerGeneration(
            uint64_t, const std::string &, uint32_t, uint64_t)> reserve_recovery_cursor;
        std::function<bool(uint64_t,
                           const std::string &,
                           const std::string &,
                           const std::vector<RecoveredProgress> &)> resume_peer;
        std::string receiver_process_id;
        std::function<bool(const std::vector<MetadataReplicationOrigin> &)> admit_receiver;
    };
    MetadataBootstrap(MetadataReplicationController::Options options,
                      MetadataReplicationController::RecoveryCallbacks callbacks,
                      Hooks hooks);
    ~MetadataBootstrap();
    bool Start(const std::string &source_endpoint,
               const std::string &receiver_endpoint,
               std::function<void()> before_begin = {});
    bool RunLocal(const std::function<MetadataRecoveryFailure()> &recover);
    bool CanInstallCheckpoint(const MetadataCheckpoint &checkpoint) const;
    void Cancel() noexcept;
    void SetCompletionHookForTesting(std::function<void(bool)> hook);
    void Stop() noexcept;
    bool Running() const noexcept;
    MetadataReplicationController::RecoverySnapshot Snapshot() const;
    bool Allows(const MetadataReplicationOrigin &) const;
    void RevokeSource() noexcept;

    void Prepare(const proto::replication::PrepareRecoveryRequest &, proto::replication::PrepareRecoveryResponse &);
    void Manifest(const proto::replication::RecoveryManifestRequest &, proto::replication::RecoveryManifestResponse &);
    void ReadFile(const proto::replication::RecoveryFileRequest &, proto::replication::RecoveryFileResponse &);
    void Pull(const proto::replication::PullRecoveryRequest &, proto::replication::PullRecoveryResponse &);
    void Finish(const proto::replication::FinishRecoveryRequest &, proto::replication::FinishRecoveryResponse &);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace kv_cache_manager
