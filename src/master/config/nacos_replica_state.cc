#include "src/master/config/nacos_replica_state.h"

#include <algorithm>
#include <limits>
#include <string_view>
#include <utility>

namespace kv_cache_manager {
namespace {

using Ready = CoordinationBackend::ReplicaReady;
using Member = CoordinationBackend::ReplicaMember;
using Activation = CoordinationBackend::ReplicaActivation;
using Handoff = CoordinationBackend::ReplicaHandoff;
constexpr auto kSlots = CoordinationBackend::kReplicaSlotCount;
constexpr auto kBarrierLimit = CoordinationBackend::kMaxReplicaBarrierBytes;
constexpr auto kMaxVersion = std::numeric_limits<uint32_t>::max();

bool Field(std::string_view value, size_t limit = 512) {
    return !value.empty() && value.size() <= limit && value.find_first_of("\n\r\t\0", 0, 4) == std::string_view::npos;
}

bool ValidMember(const Member &member) {
    if (member.owner.empty()) {
        // Keep the last revision on deletion to reject late registrations.
        return member.copy_id.empty() && !member.degraded && (member.revision.empty() || Field(member.revision, 128));
    }
    return Field(member.owner) && Field(member.copy_id) && Field(member.revision, 128);
}

bool SameMember(const Member &a, const Member &b) {
    return a.owner == b.owner && a.copy_id == b.copy_id && a.revision == b.revision && a.degraded == b.degraded;
}

bool ValidHandoff(const Handoff &pin) {
    return pin.slot < kSlots && Field(pin.id, 128) && Field(pin.barrier, kBarrierLimit) && pin.timeout_ms != 0;
}

bool MatchesReady(const Ready &ready, const std::string &owner, uint64_t epoch, const std::string &topology) {
    return ready.epoch == epoch && ready.owner == owner && ready.topology == topology;
}

const Member &MemberAt(const Ready &ready, uint32_t slot) {
    if (ready.members[slot].owner.empty() && ready.fallback) {
        return ready.fallback->members[slot];
    }
    return ready.members[slot];
}

bool HasDuplicate(const Ready &ready, uint32_t slot, const Member &member) {
    for (uint32_t i = 0; i < kSlots; ++i) {
        const auto &peer = MemberAt(ready, i);
        if (i != slot && (peer.owner == member.owner || peer.copy_id == member.copy_id)) {
            return true;
        }
    }
    return false;
}

bool ValidActivation(const Activation &activation) {
    if (activation.slot >= kSlots || (!activation.handoff_id.empty() && !Field(activation.handoff_id, 128)) ||
        (!activation.barrier.empty() && !Field(activation.barrier, kBarrierLimit))) {
        return false;
    }
    if (!activation.previous_epoch) {
        return activation.copy_id.empty() && activation.member_revision.empty() && activation.handoff_id.empty() &&
               activation.recovered_owner.empty() && !activation.use_fallback;
    }
    if (activation.use_fallback && (!activation.handoff_id.empty() || !activation.recovered_owner.empty())) {
        return false;
    }
    if (!activation.recovered_owner.empty()) {
        if (!Field(activation.recovered_owner) || !activation.handoff_id.empty()) {
            return false;
        }
        if (activation.member_revision.empty()) {
            return activation.copy_id == activation.recovered_owner;
        }
    }
    return Field(activation.copy_id) && Field(activation.member_revision, 128);
}

bool CanPromote(const Ready &ready, const std::string &owner, const Activation &activation) {
    const auto slot = activation.slot;
    if (ready.handoff) {
        const auto &pin = *ready.handoff;
        if (pin.slot != slot || activation.handoff_id != pin.id || activation.barrier != pin.barrier) {
            return false;
        }
    } else if (!activation.handoff_id.empty()) {
        return false;
    }
    if (slot == ready.primary_slot) {
        return activation.recovered_owner == ready.owner && activation.member_revision.empty();
    }
    const bool fallback = ready.fallback && !ready.fallback->members[slot].owner.empty();
    if (activation.use_fallback != fallback) {
        return false;
    }
    const auto &member = MemberAt(ready, slot);
    const auto &process = activation.recovered_owner.empty() ? owner : activation.recovered_owner;
    return member.owner == process && member.copy_id == activation.copy_id &&
           member.revision == activation.member_revision;
}

void CarryForward(const Ready &previous, Ready &next) {
    // A different member can rebind in each term. Preserve the actual origin of
    // every surviving copy, including those that missed several promotions.
    auto &fallback = next.fallback.emplace();
    fallback.owner = previous.owner;
    fallback.epoch = previous.epoch;
    fallback.history = previous.payload.substr(0, previous.payload.find('\n'));
    bool any = false;
    for (uint32_t i = 0; i < kSlots; ++i) {
        const auto &member = MemberAt(previous, i);
        if (i == next.primary_slot || member.owner.empty()) {
            continue;
        }
        fallback.members[i] = member;
        if (previous.members[i].owner.empty()) {
            fallback.origins[i] = previous.fallback->origins[i];
        } else {
            fallback.origins[i] = {previous.owner, previous.epoch, fallback.history};
        }
        any = true;
    }
    if (!any) {
        next.fallback.reset();
    }
}

} // namespace

bool NacosReplicaState::Valid(const Ready &ready) {
    const std::string_view payload(ready.payload);
    const auto newline = payload.find('\n');
    if (!Field(ready.owner) || !ready.epoch || ready.primary_slot >= kSlots || !Field(ready.topology, 1024) ||
        newline == std::string_view::npos || !Field(payload.substr(0, newline)) ||
        !Field(payload.substr(newline + 1))) {
        return false;
    }
    if (ready.handoff) {
        const auto &pin = *ready.handoff;
        if (!ValidHandoff(pin) || ready.handoff_version == 0 || ready.handoff_version == kMaxVersion ||
            ready.members[pin.slot].owner.empty() || ready.members[pin.slot].degraded) {
            return false;
        }
    }
    if (ready.fallback) {
        const auto &previous = *ready.fallback;
        if (!Field(previous.owner) || !Field(previous.history) || previous.epoch == 0 ||
            previous.epoch >= ready.epoch) {
            return false;
        }
    }
    bool inherited = false;
    for (uint32_t i = 0; i < kSlots; ++i) {
        if (!ValidMember(ready.members[i])) {
            return false;
        }
        if (ready.fallback) {
            const auto &past = ready.fallback->members[i];
            const auto &source = ready.fallback->origins[i];
            if (past.owner.empty()) {
                if (!ValidMember(past) || !past.revision.empty() || source.epoch || !source.owner.empty() ||
                    !source.history.empty()) {
                    return false;
                }
            } else {
                if (!ready.members[i].revision.empty() || !ValidMember(past) || !Field(source.owner) ||
                    !Field(source.history) || source.epoch == 0 || source.epoch > ready.fallback->epoch ||
                    source.owner == past.owner ||
                    (source.epoch == ready.fallback->epoch &&
                     (source.owner != ready.fallback->owner || source.history != ready.fallback->history))) {
                    return false;
                }
                inherited = true;
            }
        }
        const auto &member = MemberAt(ready, i);
        if (!member.owner.empty() &&
            (i == ready.primary_slot || member.owner == ready.owner || HasDuplicate(ready, i, member))) {
            return false;
        }
    }
    return !ready.fallback || inherited;
}

bool NacosReplicaState::Eligible(const Ready &ready, uint32_t slot, const Member &member) {
    return slot < kSlots && slot != ready.primary_slot && !member.owner.empty() && ValidMember(member) &&
           SameMember(MemberAt(ready, slot), member);
}

ErrorCode NacosReplicaState::PublishReplicaReady(Ready &ready,
                                                 const std::string &owner,
                                                 uint64_t epoch,
                                                 const std::string &payload,
                                                 const std::string &baseline,
                                                 const std::string &topology,
                                                 const Activation &activation) {
    const auto newline = payload.find('\n');
    if (!Field(owner) || epoch <= activation.previous_epoch || !Field(baseline) || !Field(topology, 1024) ||
        newline == std::string::npos || !Field(std::string_view(payload).substr(0, newline)) ||
        payload.substr(newline + 1) != baseline || !ValidActivation(activation)) {
        return EC_BADARGS;
    }
    if (MatchesReady(ready, owner, epoch, topology)) {
        // A retry after a lost CAS reply must not erase subsequently registered replicas.
        return ready.payload == payload && ready.primary_slot == activation.slot ? EC_OK : EC_MISMATCH;
    }
    if (ready.epoch != activation.previous_epoch) {
        return EC_MISMATCH;
    }
    Ready next;
    next.owner = owner;
    next.epoch = epoch;
    next.payload = payload;
    next.topology = topology;
    next.primary_slot = activation.slot;
    if (ready.epoch) {
        if (ready.topology != topology || ready.payload.substr(ready.payload.find('\n') + 1) != baseline ||
            !CanPromote(ready, owner, activation)) {
            return EC_MISMATCH;
        }
        CarryForward(ready, next);
    }
    if (!Valid(next)) {
        return EC_MISMATCH;
    }
    ready = std::move(next);
    return EC_OK;
}

ErrorCode NacosReplicaState::UpdateReplicaMember(Ready &ready,
                                                 const std::string &owner,
                                                 uint64_t epoch,
                                                 const std::string &topology,
                                                 uint32_t slot,
                                                 const std::string &expected_revision,
                                                 const Member &member) {
    if (!Field(owner) || !epoch || !Field(topology, 1024) || slot >= kSlots ||
        (!expected_revision.empty() && !Field(expected_revision, 128)) || !ValidMember(member) ||
        member.owner == owner || member.revision.empty() || member.revision == expected_revision) {
        return EC_BADARGS;
    }
    if (!MatchesReady(ready, owner, epoch, topology) || slot == ready.primary_slot) {
        return EC_MISMATCH;
    }
    auto &current = ready.members[slot];
    if (SameMember(current, member)) {
        return EC_OK;
    }
    if (current.revision != expected_revision || (ready.handoff && ready.handoff->slot == slot) ||
        (!member.owner.empty() && HasDuplicate(ready, slot, member))) {
        return EC_MISMATCH;
    }
    // The same in-memory copy retains its gap even after catching up with all
    // entries of the new history. Only a fresh baseline can clear that status.
    const auto &previous = MemberAt(ready, slot);
    if (!member.owner.empty() && member.copy_id == previous.copy_id &&
        (member.owner != previous.owner || (!member.degraded && (previous.degraded || current.owner.empty())))) {
        return EC_MISMATCH;
    }
    current = member;
    if (ready.fallback) {
        auto &fallback = *ready.fallback;
        fallback.members[slot] = {};
        fallback.origins[slot] = {};
        if (std::none_of(
                fallback.members.begin(), fallback.members.end(), [](const auto &m) { return !m.owner.empty(); })) {
            ready.fallback.reset();
        }
    }
    return EC_OK;
}

ErrorCode NacosReplicaState::PinReplicaHandoff(Ready &ready,
                                               const std::string &owner,
                                               uint64_t epoch,
                                               const std::string &topology,
                                               uint32_t expected_handoff_version,
                                               const Handoff &pin,
                                               const Member &expected_member) {
    if (!Field(owner) || !epoch || !Field(topology, 1024) || !ValidHandoff(pin) || !ValidMember(expected_member) ||
        expected_member.owner.empty()) {
        return EC_BADARGS;
    }
    if (!MatchesReady(ready, owner, epoch, topology) || expected_member.degraded ||
        !SameMember(ready.members[pin.slot], expected_member)) {
        return EC_MISMATCH;
    }
    if (ready.handoff) {
        const auto &old = *ready.handoff;
        return old.id == pin.id && old.slot == pin.slot && old.barrier == pin.barrier &&
                       old.timeout_ms == pin.timeout_ms
                   ? EC_OK
                   : EC_MISMATCH;
    }
    if (ready.handoff_version != expected_handoff_version || expected_handoff_version >= kMaxVersion - 1) {
        return EC_MISMATCH;
    }
    ready.handoff = pin;
    ++ready.handoff_version;
    return EC_OK;
}

ErrorCode NacosReplicaState::CancelReplicaHandoff(Ready &ready,
                                                  const std::string &owner,
                                                  uint64_t epoch,
                                                  const std::string &topology,
                                                  const std::string &handoff_id) {
    if (!Field(owner) || !epoch || !Field(topology, 1024) || !Field(handoff_id, 128)) {
        return EC_BADARGS;
    }
    if (!MatchesReady(ready, owner, epoch, topology) || !ready.handoff || ready.handoff->id != handoff_id ||
        ready.handoff_version == kMaxVersion) {
        return EC_MISMATCH;
    }
    ready.handoff.reset();
    ++ready.handoff_version;
    return EC_OK;
}
} // namespace kv_cache_manager
