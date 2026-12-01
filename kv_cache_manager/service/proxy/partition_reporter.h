#pragma once

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>

#include "kv_cache_manager/common/service_discovery.h"
#include "kv_cache_manager/protocol/protobuf/proxy_control_service.grpc.pb.h"
#include "kv_cache_manager/routing/routing_table.h"

namespace kv_cache_manager {
class PartitionReporter {
public:
    bool Init(const std::string &discovery_uri);
    void Start(uint32_t partition, uint32_t columns, std::string endpoint);
    void Publish(uint64_t epoch, bool ready);
    void Stop();
    ~PartitionReporter() { Stop(); }
    uint32_t columns() const { return columns_.load(std::memory_order_acquire); }
    uint32_t partition() const { return partition_; }
    bool Accepts(const RouteKey &route) const;
    const std::string &process_id() const { return process_id_; }

private:
    std::string process_id_;
    uint32_t partition_ = 0; // published once via columns_
    std::atomic<uint32_t> columns_{0};
    std::unique_ptr<ServiceDiscovery> discovery_;
    std::thread thread_;
    std::mutex mutex_;
    std::condition_variable wake_;
    uint64_t epoch_ = 0;
    bool ready_ = false;
    bool dirty_ = true;
    bool stopping_ = false;
};
} // namespace kv_cache_manager
