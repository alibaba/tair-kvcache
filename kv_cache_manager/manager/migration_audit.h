#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "kv_cache_manager/common/env_util.h"
#include "kv_cache_manager/common/jsonizable.h"
#include "kv_cache_manager/common/logger.h"
#include "kv_cache_manager/common/standard_uri.h"

namespace kv_cache_manager {

// Opt-in, process-lifetime switch. Enable before a replacement and retain logs
// through the subsequent reads; a missing audit record is not proof of no copy.
inline bool MigrationAuditEnabled() {
    static const bool enabled = EnvUtil::GetEnv<bool>("kvcm_migration_audit_enabled", false);
    return enabled;
}

using MigrationAuditWriter = rapidjson::Writer<rapidjson::StringBuffer>;

inline void AuditString(MigrationAuditWriter &writer, const char *key, const std::string &value) {
    writer.Key(key);
    writer.String(value.data(), static_cast<rapidjson::SizeType>(value.size()));
}

inline void AuditUri(MigrationAuditWriter &writer, const StandardUri &uri) {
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
    if (uri.GetProtocol() == "tair_mempool") {
        // Keep GA as a string: JavaScript numbers cannot represent all uint64s.
        AuditString(writer, "ga", uri.GetPath().empty() ? "" : uri.GetPath().substr(1));
        AuditString(writer, "node_id", uri.GetParam("node_id"));
        AuditString(writer, "media_type", uri.GetParam("media_type"));
        AuditString(writer, "range_id", uri.GetParam("range_id"));
    }
}

template <typename Specs>
void AuditSpecs(MigrationAuditWriter &writer, const char *key, const Specs &specs) {
    writer.Key(key);
    writer.StartArray();
    for (const auto &spec : specs) {
        writer.StartObject();
        AuditString(writer, "spec", spec.name());
        AuditUri(writer, StandardUri(spec.uri()));
        writer.EndObject();
    }
    writer.EndArray();
}

inline void AuditCopyMapping(MigrationAuditWriter &writer,
                             const std::string &source_id,
                             const std::string &destination_id,
                             const std::vector<StandardUri> &sources,
                             const std::vector<StandardUri> &destinations) {
    AuditString(writer, "src_location_id", source_id);
    AuditString(writer, "dst_location_id", destination_id);
    writer.Key("ga_pairs");
    writer.StartArray();
    for (size_t i = 0; i < sources.size(); ++i) {
        writer.StartObject();
        writer.Key("spec_index");
        writer.Uint64(i);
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
void LogMigrationAudit(
    const char *event, const std::string &instance_id, int64_t block_key, const std::string &trace_id, Fill &&fill) {
    if (!MigrationAuditEnabled()) {
        return;
    }
    rapidjson::StringBuffer buffer;
    MigrationAuditWriter writer(buffer);
    writer.StartObject();
    AuditString(writer, "event", event);
    AuditString(writer, "instance_id", instance_id);
    AuditString(writer, "block_key", std::to_string(block_key));
    AuditString(writer, "trace_id", trace_id);
    fill(writer);
    writer.EndObject();
    KVCM_LOG_INFO("migration_audit %s", buffer.GetString());
}

} // namespace kv_cache_manager
