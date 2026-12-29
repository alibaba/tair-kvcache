#pragma once

#include "src/master/config/coordination_backend.h"

namespace kv_cache_manager {

// Pure transitions on the Ready portion of a lease record. The backend checks
// the lease and bootstrap marker, then commits the whole record with one CAS.
class NacosReplicaState {
public:
    static bool Valid(const CoordinationBackend::ReplicaReady &ready);
    static bool Eligible(const CoordinationBackend::ReplicaReady &ready,
                         uint32_t slot,
                         const CoordinationBackend::ReplicaMember &member);

    static ErrorCode PublishReplicaReady(CoordinationBackend::ReplicaReady &ready,
                                         const std::string &owner,
                                         uint64_t epoch,
                                         const std::string &payload,
                                         const std::string &baseline,
                                         const std::string &topology,
                                         const CoordinationBackend::ReplicaActivation &activation);
    static ErrorCode UpdateReplicaMember(CoordinationBackend::ReplicaReady &ready,
                                         const std::string &owner,
                                         uint64_t epoch,
                                         const std::string &topology,
                                         uint32_t slot,
                                         const std::string &expected_revision,
                                         const CoordinationBackend::ReplicaMember &member);
    static ErrorCode PinReplicaHandoff(CoordinationBackend::ReplicaReady &ready,
                                       const std::string &owner,
                                       uint64_t epoch,
                                       const std::string &topology,
                                       uint32_t expected_handoff_version,
                                       const CoordinationBackend::ReplicaHandoff &handoff,
                                       const CoordinationBackend::ReplicaMember &expected_member);
    static ErrorCode CancelReplicaHandoff(CoordinationBackend::ReplicaReady &ready,
                                          const std::string &owner,
                                          uint64_t epoch,
                                          const std::string &topology,
                                          const std::string &handoff_id);
};

} // namespace kv_cache_manager
