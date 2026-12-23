#pragma once

#include <cstddef>
#include <grpcpp/grpcpp.h>
#include <memory>
#include <utility>

#include "src/master/protocol/protobuf/optimizer_service.grpc.pb.h"

namespace kv_cache_manager {

class SubscriptionEventSink;
class RegistryManager;
class LeaderElector;
class CacheManager;
class ServiceImplBase;

// gRPC service for optimizer event subscriptions.
class OptimizerEventServiceGRpc final : public proto::optimizer::OptimizerEventStreamService::Service {
public:
    OptimizerEventServiceGRpc(std::shared_ptr<SubscriptionEventSink> sink,
                              std::shared_ptr<RegistryManager> registry_manager,
                              std::shared_ptr<LeaderElector> leader_elector,
                              std::shared_ptr<CacheManager> cache_manager);

    void EnableSubscriptions();
    void DisableSubscriptions();
    void SetMetadataRequestGate(std::shared_ptr<ServiceImplBase> gate) { request_gate_ = std::move(gate); }
    // Each accepted synchronous subscription holds a server worker thread.
    std::size_t MaxSubscribers() const;

    grpc::Status GetConfiguration(grpc::ServerContext *context,
                                  const proto::optimizer::KvcmConfigurationRequest *request,
                                  proto::optimizer::KvcmConfigurationResponse *response) override;

    grpc::Status ReportOptimizerEvent(grpc::ServerContext *context,
                                      const proto::optimizer::TraceQueryRequest *request,
                                      proto::optimizer::CommonResponse *response) override;

    grpc::Status SubscribeEvents(grpc::ServerContext *context,
                                 const proto::optimizer::OptimizerEventSubscriptionRequest *request,
                                 grpc::ServerWriter<proto::optimizer::TraceQueryRequest> *writer) override;

private:
    bool IsAvailable() const;

    std::shared_ptr<SubscriptionEventSink> sink_;
    std::shared_ptr<RegistryManager> registry_manager_;
    std::shared_ptr<LeaderElector> leader_elector_;
    std::shared_ptr<CacheManager> cache_manager_;
    std::shared_ptr<ServiceImplBase> request_gate_;
};

} // namespace kv_cache_manager
