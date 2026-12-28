#include "src/master/service/replication/metadata_replication_grpc.h"

#include "src/master/service/replication/metadata_replication.h"

namespace kv_cache_manager {

MetadataReplicationServiceGRpc::MetadataReplicationServiceGRpc(MetadataReplicationController &controller)
    : controller_(controller) {}

grpc::Status
MetadataReplicationServiceGRpc::PrepareRecoveryV2(grpc::ServerContext *,
                                                  const proto::replication::PrepareRecoveryRequest *request,
                                                  proto::replication::PrepareRecoveryResponse *response) {
    try {
        controller_.PrepareRecovery(*request, *response);
        return grpc::Status::OK;
    } catch (...) {
        return grpc::Status(grpc::StatusCode::INTERNAL, "metadata recovery operation failed");
    }
}

grpc::Status
MetadataReplicationServiceGRpc::GetRecoveryManifest(grpc::ServerContext *,
                                                    const proto::replication::RecoveryManifestRequest *request,
                                                    proto::replication::RecoveryManifestResponse *response) {
    try {
        controller_.GetRecoveryManifest(*request, *response);
        return grpc::Status::OK;
    } catch (...) {
        return grpc::Status(grpc::StatusCode::INTERNAL, "metadata recovery operation failed");
    }
}

grpc::Status MetadataReplicationServiceGRpc::ReadRecoveryFile(grpc::ServerContext *,
                                                              const proto::replication::RecoveryFileRequest *request,
                                                              proto::replication::RecoveryFileResponse *response) {
    try {
        controller_.ReadRecoveryFile(*request, *response);
        return grpc::Status::OK;
    } catch (...) {
        return grpc::Status(grpc::StatusCode::INTERNAL, "metadata recovery operation failed");
    }
}

grpc::Status MetadataReplicationServiceGRpc::PullRecovery(grpc::ServerContext *,
                                                          const proto::replication::PullRecoveryRequest *request,
                                                          proto::replication::PullRecoveryResponse *response) {
    try {
        controller_.PullRecovery(*request, *response);
        return grpc::Status::OK;
    } catch (...) {
        return grpc::Status(grpc::StatusCode::INTERNAL, "metadata recovery operation failed");
    }
}

grpc::Status MetadataReplicationServiceGRpc::FinishRecovery(grpc::ServerContext *,
                                                            const proto::replication::FinishRecoveryRequest *request,
                                                            proto::replication::FinishRecoveryResponse *response) {
    try {
        controller_.FinishRecovery(*request, *response);
        return grpc::Status::OK;
    } catch (...) {
        return grpc::Status(grpc::StatusCode::INTERNAL, "metadata recovery operation failed");
    }
}

grpc::Status MetadataReplicationServiceGRpc::OpenSession(grpc::ServerContext *,
                                                         const proto::replication::OpenSessionRequest *request,
                                                         proto::replication::OpenSessionResponse *response) {
    try {
        controller_.OpenSession(*request, *response);
        return grpc::Status::OK;
    } catch (...) {
        return grpc::Status(grpc::StatusCode::INTERNAL, "replication session failed");
    }
}

grpc::Status MetadataReplicationServiceGRpc::ApplyBatch(grpc::ServerContext *,
                                                        const proto::replication::ApplyBatchRequest *request,
                                                        proto::replication::ApplyBatchResponse *response) {
    try {
        controller_.ApplyBatch(*request, *response);
        return grpc::Status::OK;
    } catch (...) {
        return grpc::Status(grpc::StatusCode::INTERNAL, "replication apply failed");
    }
}

grpc::Status MetadataReplicationServiceGRpc::GetProgress(grpc::ServerContext *,
                                                         const proto::replication::GetProgressRequest *request,
                                                         proto::replication::GetProgressResponse *response) {
    try {
        controller_.GetProgress(*request, *response);
        return grpc::Status::OK;
    } catch (...) {
        return grpc::Status(grpc::StatusCode::INTERNAL, "replication progress failed");
    }
}

} // namespace kv_cache_manager
