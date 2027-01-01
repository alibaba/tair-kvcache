#pragma once

#include "src/master/common/jsonizable.h"
#include "src/master/config/coordination_backend.h"

namespace kv_cache_manager {

// The CAS version covers this entire row. Only (epoch, sequence) advances the
// observation clock. A roster edit must never look like a renewal.
struct NacosLeaseRecord : Jsonizable {
    using Ready = CoordinationBackend::ReplicaReady;
    std::string owner;
    std::string endpoint;
    std::string acquisition_id;
    uint64_t epoch = 0;
    uint64_t sequence = 0;
    int64_t ttl_ms = 0;

    std::string baseline;
    std::string bootstrap_owner;
    uint64_t bootstrap_epoch = 0;
    Ready ready;
    std::string standby;

    bool FromRapidValue(const rapidjson::Value &v) override;
    void ToRapidWriter(rapidjson::Writer<rapidjson::StringBuffer> &writer) const noexcept override;
};

} // namespace kv_cache_manager
