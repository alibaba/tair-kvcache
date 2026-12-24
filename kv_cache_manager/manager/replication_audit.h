#pragma once

#include <cctype>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

#include "kv_cache_manager/common/env_util.h"
#include "kv_cache_manager/common/jsonizable.h"
#include "kv_cache_manager/common/logger.h"
#include "kv_cache_manager/common/standard_uri.h"
#include "kv_cache_manager/meta/cache_location.h"

namespace kv_cache_manager {

// Opt-in, process-lifetime switch. Enable before a replacement and retain logs
// through the subsequent reads; a missing audit record is not proof of no copy.
inline bool ReplicationAuditEnabled() {
    static const bool enabled = EnvUtil::GetEnv<bool>(
        "kvcm.replication_audit.enabled", EnvUtil::GetEnv<bool>("kvcm_replication_audit_enabled", false));
    return enabled;
}

// Optional instance filter; empty means every instance is audited. Narrowing the
// scope is the intended way to bound log volume. Sampling would be worse: this
// stream exists to be joined on (instance_id, block_key), and a sampled-out
// block is indistinguishable from a block that was never replicated.
inline const std::unordered_set<std::string> &ReplicationAuditInstances() {
    static const std::unordered_set<std::string> instances = [] {
        std::unordered_set<std::string> parsed;
        // 两个实参都必须是 std::string：写成 GetEnv<std::string> 会选中只对
        // int32_t/int64_t/bool 显式实例化的模板版本，链接期报未定义符号。
        const std::string raw = EnvUtil::GetEnv(std::string("kvcm.replication_audit.instances"),
                                                EnvUtil::GetEnv(std::string("kvcm_replication_audit_instances"),
                                                                std::string()));
        size_t begin = 0;
        while (begin <= raw.size()) {
            const size_t end = raw.find(',', begin);
            const size_t stop = end == std::string::npos ? raw.size() : end;
            size_t first = begin;
            size_t last = stop;
            while (first < last && isspace(static_cast<unsigned char>(raw[first])) != 0) {
                ++first;
            }
            while (last > first && isspace(static_cast<unsigned char>(raw[last - 1])) != 0) {
                --last;
            }
            if (last > first) {
                parsed.insert(raw.substr(first, last - first));
            }
            if (end == std::string::npos) {
                break;
            }
            begin = end + 1;
        }
        return parsed;
    }();
    return instances;
}

// The single gate every audit site consults. Ordered so the common cases stay
// cheap: the switch is a static bool, the level check avoids serializing a
// record the logger would discard, and the hash lookup is skipped entirely when
// no filter is configured.
inline bool ReplicationAuditWanted(const std::string &instance_id) {
    if (!ReplicationAuditEnabled()) {
        return false;
    }
    if (!LoggerBroker::IsLevelEnable(Logger::LEVEL_INFO)) {
        return false;
    }
    const std::unordered_set<std::string> &instances = ReplicationAuditInstances();
    return instances.empty() || instances.count(instance_id) != 0;
}

using ReplicationAuditWriter = rapidjson::Writer<rapidjson::StringBuffer>;

inline void AuditString(ReplicationAuditWriter &writer, const char *key, const std::string &value) {
    writer.Key(key);
    writer.String(value.data(), static_cast<rapidjson::SizeType>(value.size()));
}

inline void AuditUri(ReplicationAuditWriter &writer, const StandardUri &uri) {
    // Whitelist address fields. Never copy URI userinfo or arbitrary query
    // parameters (which may contain credentials) into the diagnostic stream.
    StandardUri address;
    address.SetProtocol(uri.GetProtocol());
    address.SetHostName(uri.GetHostName());
    address.SetPort(uri.GetPort());
    address.SetPath(uri.GetPath());
    for (const char *key : {"node_id", "media_type", "range_id", "size"}) {
        if (uri.HasParam(key)) {
            address.SetParam(key, uri.GetParam(key));
        }
    }
    AuditString(writer, "uri", address.ToUriString());
    // Identity fields are emitted for whichever backend actually carries them,
    // so no backend is named here. Kept as strings: JavaScript numbers cannot
    // represent all 64-bit values.
    if (!uri.GetPath().empty()) {
        AuditString(writer, "address", uri.GetPath().substr(1));
    }
    for (const char *key : {"node_id", "media_type", "range_id"}) {
        if (uri.HasParam(key)) {
            AuditString(writer, key, uri.GetParam(key));
        }
    }
}

template <typename Specs>
void AuditSpecs(ReplicationAuditWriter &writer, const char *key, const Specs &specs) {
    writer.Key(key);
    writer.StartArray();
    for (const auto &spec : specs) {
        writer.StartObject();
        AuditString(writer, "spec", spec.name());
        const std::string uri = spec.uri();
        AuditUri(writer, StandardUri(uri));
        writer.EndObject();
    }
    writer.EndArray();
}

// CacheLocation keeps its specs behind a storage that may recompose a URI on
// demand, so the string must outlive the StandardUri built from it.
inline void AuditSpecs(ReplicationAuditWriter &writer, const char *key, const CacheLocation &location) {
    writer.Key(key);
    writer.StartArray();
    for (size_t i = 0; i < location.SpecCount(); ++i) {
        writer.StartObject();
        AuditString(writer, "spec", location.SpecName(i));
        const std::string uri = location.SpecUriString(i);
        AuditUri(writer, StandardUri(uri));
        writer.EndObject();
    }
    writer.EndArray();
}

// spec_index 是本次复制集合内的位置，不是源 location 的 spec 下标：只搬排空节点上的分片后
// 两者不再相等。spec 名称才是跨记录 join 的稳定键。spec_names 必须与 sources/destinations
// 同序——批量路径的 URI 对按 create_groups（以 size 为键的 unordered_map）迭代序追加，
// 与请求序不同，传请求序的名称会把地址对记到错误的分片名下。
inline void AuditCopyMapping(ReplicationAuditWriter &writer,
                             const std::string &source_id,
                             const std::string &destination_id,
                             const std::vector<StandardUri> &sources,
                             const std::vector<StandardUri> &destinations,
                             const std::vector<std::string> &spec_names) {
    AuditString(writer, "src_location_id", source_id);
    AuditString(writer, "dst_location_id", destination_id);
    writer.Key("address_pairs");
    writer.StartArray();
    for (size_t i = 0; i < sources.size(); ++i) {
        writer.StartObject();
        writer.Key("spec_index");
        writer.Uint64(i);
        if (i < spec_names.size()) {
            AuditString(writer, "spec", spec_names[i]);
        }
        writer.Key("source");
        writer.StartObject();
        AuditUri(writer, sources[i]);
        writer.EndObject();
        if (i < destinations.size()) {
            writer.Key("destination");
            writer.StartObject();
            AuditUri(writer, destinations[i]);
            writer.EndObject();
        }
        writer.EndObject();
    }
    writer.EndArray();
}

template <typename Fill>
void LogReplicationAudit(
    const char *event, const std::string &instance_id, int64_t block_key, const std::string &trace_id, Fill &&fill) {
    if (!ReplicationAuditWanted(instance_id)) {
        return;
    }
    rapidjson::StringBuffer buffer;
    ReplicationAuditWriter writer(buffer);
    writer.StartObject();
    AuditString(writer, "event", event);
    AuditString(writer, "instance_id", instance_id);
    AuditString(writer, "block_key", std::to_string(block_key));
    AuditString(writer, "trace_id", trace_id);
    fill(writer);
    writer.EndObject();
    KVCM_LOG_INFO("replication_audit %s", buffer.GetString());
}

} // namespace kv_cache_manager
