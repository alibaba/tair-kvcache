#include "kv_cache_manager/service/proxy/partition_reporter.h"

#include <algorithm>
#include <chrono>
#include <grpcpp/grpcpp.h>
#include <unordered_map>

#include "kv_cache_manager/common/logger.h"
#include "kv_cache_manager/common/service_discovery_factory.h"
#include "kv_cache_manager/common/string_util.h"
#include "kv_cache_manager/routing/routing_table.h"

namespace kv_cache_manager {
bool PartitionReporter::Accepts(const RouteKey &route) const {
    const auto count = columns();
    if (!count) {
        return false;
    }
    if (route.placement == Placement::RoleZero) {
        return partition_ == 0;
    }
    if (route.placement != Placement::Hash) {
        return true;
    }
    auto bucket = HashBucketPolicy().GetBucket(route.key, count);
    return bucket && (*bucket == partition_ || (route.global_event && partition_ == 0));
}

bool PartitionReporter::Init(const std::string &discovery_uri) {
    process_id_ = StringUtil::GenerateRandomString(32);
    discovery_ = ServiceDiscoveryFactory::CreateServiceDiscovery(discovery_uri);
    return discovery_ != nullptr;
}

void PartitionReporter::Start(uint32_t partition, uint32_t columns, std::string endpoint) {
    partition_ = partition;
    columns_.store(columns, std::memory_order_release);
    thread_ = std::thread([this, partition, columns, endpoint = std::move(endpoint)] {
        using Stub = proto::proxy::ProxyControlService::Stub;
        std::unordered_map<std::string, std::shared_ptr<Stub>> stubs;
        proto::proxy::ReplicaReport report;
        report.mutable_target()->set_partition(partition);
        report.set_partition_count(columns);
        report.set_process_id(process_id_);
        report.set_grpc_endpoint(endpoint);
        for (;;) {
            bool final;
            {
                std::lock_guard lock(mutex_);
                report.set_leader_epoch(epoch_);
                report.set_serving_leader(ready_);
                dirty_ = false;
                final = stopping_;
            }
            std::vector<ServiceEndpoint> proxies;
            if (discovery_->GetAllEndpoints(proxies)) {
                report.set_sequence(report.sequence() + 1);
                // Parallel calls share one deadline. A slow proxy cannot delay registration on its peers.
                grpc::CompletionQueue queue;
                struct Call {
                    grpc::ClientContext context;
                    proto::proxy::ReportAck response;
                    grpc::Status status;
                    std::unique_ptr<grpc::ClientAsyncResponseReader<proto::proxy::ReportAck>> reader;
                };
                std::vector<std::unique_ptr<Call>> calls;
                std::unordered_map<std::string, std::shared_ptr<Stub>> current;
                const auto deadline = std::chrono::system_clock::now() + std::chrono::seconds(1);
                for (const auto &proxy : proxies) {
                    if (!current.emplace(proxy.host, stubs[proxy.host]).second) {
                        continue;
                    }
                    auto &stub = current.at(proxy.host);
                    if (!stub) {
                        stub = proto::proxy::ProxyControlService::NewStub(
                            grpc::CreateChannel(proxy.host, grpc::InsecureChannelCredentials()));
                    }
                    auto call = std::make_unique<Call>();
                    call->context.set_deadline(deadline);
                    call->reader = stub->AsyncReportReplica(&call->context, report, &queue);
                    call->reader->Finish(&call->response, &call->status, call.get());
                    calls.push_back(std::move(call));
                }
                stubs.swap(current);
                queue.Shutdown();
                void *tag;
                bool ok;
                while (queue.Next(&tag, &ok)) {
                    auto *call = static_cast<Call *>(tag);
                    if (!ok || !call->status.ok()) {
                        KVCM_LOG_WARN("proxy registration failed: %s", call->status.error_message().c_str());
                    }
                }
            }
            std::unique_lock lock(mutex_);
            if (final)
                return;
            wake_.wait_for(lock, std::chrono::seconds(2), [this] { return dirty_ || stopping_; });
        }
    });
}

void PartitionReporter::Publish(uint64_t epoch, bool ready) {
    std::lock_guard lock(mutex_);
    epoch_ = epoch;
    ready_ = ready;
    dirty_ = true;
    wake_.notify_one();
}

void PartitionReporter::Stop() {
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
        epoch_ = 0;
        ready_ = false;
    }
    wake_.notify_all();
    if (thread_.joinable()) {
        thread_.join();
    }
}
} // namespace kv_cache_manager
