#pragma once

#include <grpcpp/grpcpp.h>

#include "src/master/meta/metadata_replication.h"
#include "src/master/protocol/protobuf/metadata_replication.pb.h"

namespace kv_cache_manager::metadata_replication_detail {
namespace wire = proto::replication;

inline constexpr uint32_t kReplicationProtocolVersion = 2;
inline constexpr size_t kRecoveryMessageBytes = 16u << 20;
inline std::shared_ptr<grpc::Channel> RecoveryChannel(const std::string &endpoint) {
    grpc::ChannelArguments arguments;
    // A role change can retire a recovery channel while replication reconnects to the same peer.
    arguments.SetInt(GRPC_ARG_USE_LOCAL_SUBCHANNEL_POOL, 1);
    arguments.SetMaxReceiveMessageSize(kRecoveryMessageBytes);
    arguments.SetMaxSendMessageSize(kRecoveryMessageBytes);
    return grpc::CreateCustomChannel(endpoint, grpc::InsecureChannelCredentials(), arguments);
}

inline bool SameOrigin(const MetadataReplicationOrigin &a, const MetadataReplicationOrigin &b) {
    return a.group_id == b.group_id && a.source_id == b.source_id && a.history_id == b.history_id &&
           a.instance_id == b.instance_id && a.instance_generation == b.instance_generation &&
           a.baseline_id == b.baseline_id && a.leader_epoch == b.leader_epoch && a.lane_count == b.lane_count &&
           a.hash_version == b.hash_version && a.registration_fingerprint == b.registration_fingerprint;
}

inline bool ValidOrigin(const MetadataReplicationOrigin &origin) {
    return !origin.group_id.empty() && !origin.source_id.empty() && !origin.history_id.empty() &&
           !origin.instance_id.empty() && !origin.instance_generation.empty() && !origin.baseline_id.empty() &&
           origin.leader_epoch != 0 && origin.lane_count != 0 && origin.lane_count <= 2048 && origin.hash_version == 1;
}

inline void EncodeOrigin(const MetadataReplicationOrigin &origin, wire::Origin &out) {
    out.set_protocol_version(kReplicationProtocolVersion);
    out.set_group_id(origin.group_id);
    out.set_source_id(origin.source_id);
    out.set_history_id(origin.history_id);
    out.set_instance_id(origin.instance_id);
    out.set_instance_generation(origin.instance_generation);
    out.set_baseline_id(origin.baseline_id);
    out.set_leader_epoch(origin.leader_epoch);
    out.set_lane_count(origin.lane_count);
    out.set_hash_version(origin.hash_version);
    out.set_registration_fingerprint(origin.registration_fingerprint);
}

inline MetadataReplicationOrigin DecodeOrigin(const wire::Origin &origin) {
    return {origin.group_id(),
            origin.source_id(),
            origin.history_id(),
            origin.instance_id(),
            origin.instance_generation(),
            origin.baseline_id(),
            origin.leader_epoch(),
            origin.lane_count(),
            origin.hash_version(),
            origin.registration_fingerprint()};
}

inline void EncodeMutation(const MetadataMutation &mutation, wire::Mutation &out) {
    switch (mutation.kind) {
    case MetadataMutationKind::kPut:
        out.set_kind(wire::Mutation::PUT);
        break;
    case MetadataMutationKind::kUpsert:
        out.set_kind(wire::Mutation::UPSERT);
        break;
    case MetadataMutationKind::kDelete:
        out.set_kind(wire::Mutation::DELETE);
        break;
    case MetadataMutationKind::kDeleteLocations:
        out.set_kind(wire::Mutation::DELETE_LOCATIONS);
        break;
    }
    out.set_key(mutation.key);
    for (const auto &[name, value] : mutation.Fields()) {
        auto *field = out.add_fields();
        field->set_name(name);
        field->set_value(value);
    }
    for (const auto &name : mutation.EraseFields()) {
        out.add_erase_fields(name);
    }
}

inline bool DecodeMutation(const wire::Mutation &input, MetadataMutation &out) {
    MetadataMutationKind kind;
    switch (input.kind()) {
    case wire::Mutation::PUT:
        kind = MetadataMutationKind::kPut;
        break;
    case wire::Mutation::UPSERT:
        kind = MetadataMutationKind::kUpsert;
        break;
    case wire::Mutation::DELETE:
        kind = MetadataMutationKind::kDelete;
        break;
    case wire::Mutation::DELETE_LOCATIONS:
        kind = MetadataMutationKind::kDeleteLocations;
        break;
    default:
        return false;
    }
    FieldMap fields;
    for (const auto &field : input.fields()) {
        if (!fields.emplace(field.name(), field.value()).second) {
            return false;
        }
    }
    std::vector<std::string> erases(input.erase_fields().begin(), input.erase_fields().end());
    if ((kind == MetadataMutationKind::kPut && !erases.empty()) ||
        (kind == MetadataMutationKind::kDelete && (!fields.empty() || !erases.empty())) ||
        (kind == MetadataMutationKind::kDeleteLocations && !fields.empty())) {
        return false;
    }
    out = MetadataMutation(kind, input.key(), std::move(fields), std::move(erases));
    return true;
}

} // namespace kv_cache_manager::metadata_replication_detail
