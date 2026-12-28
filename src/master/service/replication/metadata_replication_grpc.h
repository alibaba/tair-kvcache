#pragma once

#include "src/master/protocol/protobuf/metadata_replication.grpc.pb.h"

namespace kv_cache_manager {

class MetadataReplicationController;

class MetadataReplicationServiceGRpc final : public proto::replication::MetadataReplicationService::Service {
public:
    explicit MetadataReplicationServiceGRpc(MetadataReplicationController &controller);

    grpc::Status PrepareRecoveryV2(grpc::ServerContext *,
                                   const proto::replication::PrepareRecoveryRequest *,
                                   proto::replication::PrepareRecoveryResponse *) override;
    grpc::Status GetRecoveryManifest(grpc::ServerContext *,
                                     const proto::replication::RecoveryManifestRequest *,
                                     proto::replication::RecoveryManifestResponse *) override;
    grpc::Status ReadRecoveryFile(grpc::ServerContext *,
                                  const proto::replication::RecoveryFileRequest *,
                                  proto::replication::RecoveryFileResponse *) override;
    grpc::Status PullRecovery(grpc::ServerContext *,
                              const proto::replication::PullRecoveryRequest *,
                              proto::replication::PullRecoveryResponse *) override;
    grpc::Status FinishRecovery(grpc::ServerContext *,
                                const proto::replication::FinishRecoveryRequest *,
                                proto::replication::FinishRecoveryResponse *) override;

    grpc::Status OpenSession(grpc::ServerContext *context,
                             const proto::replication::OpenSessionRequest *request,
                             proto::replication::OpenSessionResponse *response) override;
    grpc::Status ApplyBatch(grpc::ServerContext *context,
                            const proto::replication::ApplyBatchRequest *request,
                            proto::replication::ApplyBatchResponse *response) override;
    grpc::Status GetProgress(grpc::ServerContext *context,
                             const proto::replication::GetProgressRequest *request,
                             proto::replication::GetProgressResponse *response) override;

private:
    MetadataReplicationController &controller_;
};

} // namespace kv_cache_manager
