#include "src/master/config/nacos_lease_record.h"

#include "src/master/config/nacos_replica_state.h"

namespace kv_cache_manager {
namespace {
using Value = rapidjson::Value;
using Writer = rapidjson::Writer<rapidjson::StringBuffer>;
using Member = CoordinationBackend::ReplicaMember;
using Fallback = CoordinationBackend::ReplicaFallback;
using Members = std::array<Member, CoordinationBackend::kReplicaSlotCount>;

bool ReadString(const Value &v, const char *key, std::string &out) {
    if (!v.IsObject() || !v.HasMember(key) || !v[key].IsString()) {
        return false;
    }
    out.assign(v[key].GetString(), v[key].GetStringLength());
    return true;
}

bool ReadNumber(const Value &v, const char *key, uint32_t &out) {
    if (!v.IsObject() || !v.HasMember(key) || !v[key].IsUint()) {
        return false;
    }
    out = v[key].GetUint();
    return true;
}

bool ReadEpoch(const Value &v, const char *key, uint64_t &out) {
    if (!v.IsObject() || !v.HasMember(key) || !v[key].IsUint64()) {
        return false;
    }
    out = v[key].GetUint64();
    return true;
}

bool ReadMembers(const Value &v, Members &members, Fallback *fallback = nullptr) {
    if (!v.HasMember("members") || !v["members"].IsArray() || v["members"].Size() != members.size()) {
        return false;
    }
    for (uint32_t i = 0; i < members.size(); ++i) {
        auto &member = members[i];
        const auto &item = v["members"][i];
        if (!ReadString(item, "owner", member.owner) || !ReadString(item, "copy_id", member.copy_id) ||
            !ReadString(item, "revision", member.revision) || !item.HasMember("degraded") ||
            !item["degraded"].IsBool()) {
            return false;
        }
        member.degraded = item["degraded"].GetBool();
        if (fallback) {
            auto &source = fallback->origins[i];
            if (!ReadString(item, "source", source.owner) || !ReadEpoch(item, "epoch", source.epoch) ||
                !ReadString(item, "history", source.history)) {
                return false;
            }
        }
    }
    return true;
}

void WriteMembers(Writer &w, const Members &members, const Fallback *fallback = nullptr) {
    w.Key("members");
    w.StartArray();
    for (uint32_t i = 0; i < members.size(); ++i) {
        const auto &member = members[i];
        w.StartObject();
        w.Key("owner");
        w.String(member.owner);
        w.Key("copy_id");
        w.String(member.copy_id);
        w.Key("revision");
        w.String(member.revision);
        w.Key("degraded");
        w.Bool(member.degraded);
        if (fallback) {
            const auto &source = fallback->origins[i];
            w.Key("source");
            w.String(source.owner);
            w.Key("epoch");
            w.Uint64(source.epoch);
            w.Key("history");
            w.String(source.history);
        }
        w.EndObject();
    }
    w.EndArray();
}
} // namespace

bool NacosLeaseRecord::FromRapidValue(const Value &v) {
    if (!ReadString(v, "owner", owner) || !ReadEpoch(v, "epoch", epoch) || !epoch ||
        !ReadEpoch(v, "sequence", sequence) || !v.HasMember("ttl_ms") || !Get(v, "ttl_ms", ttl_ms) ||
        !Get(v, "endpoint", endpoint) || !Get(v, "acquisition_id", acquisition_id, std::string{}) ||
        (owner.empty() ? ttl_ms != 0 : ttl_ms <= 0 || ttl_ms > 86400000)) {
        return false;
    }
    if (v.HasMember("bootstrap")) {
        const auto &b = v["bootstrap"];
        if (!ReadString(b, "baseline", baseline) || baseline.empty() || !ReadString(b, "owner", bootstrap_owner) ||
            bootstrap_owner.empty() || !ReadEpoch(b, "epoch", bootstrap_epoch) || !bootstrap_epoch ||
            bootstrap_epoch > epoch) {
            return false;
        }
    }
    if (!v.HasMember("ready")) {
        return true;
    }
    const auto &r = v["ready"];
    if (!ReadString(r, "owner", ready.owner) || ready.owner.empty() || !ReadEpoch(r, "epoch", ready.epoch) ||
        !ready.epoch || ready.epoch > epoch || (ready.epoch == epoch && !owner.empty() && ready.owner != owner) ||
        !ReadString(r, "payload", ready.payload) || ready.payload.empty() ||
        !ReadString(r, "topology", ready.topology)) {
        return false;
    }
    if (ready.topology.empty()) {
        return ReadString(r, "standby", standby);
    }
    if (!bootstrap_epoch || ready.epoch < bootstrap_epoch || !ReadNumber(r, "primary_slot", ready.primary_slot) ||
        !ReadNumber(r, "handoff_version", ready.handoff_version) || !ReadMembers(r, ready.members)) {
        return false;
    }
    if (r.HasMember("handoff")) {
        const auto &h = r["handoff"];
        auto &pin = ready.handoff.emplace();
        if (!ReadNumber(h, "slot", pin.slot) || !ReadNumber(h, "timeout_ms", pin.timeout_ms) ||
            !ReadString(h, "id", pin.id) || !ReadString(h, "barrier", pin.barrier)) {
            return false;
        }
    }
    if (r.HasMember("fallback")) {
        const auto &f = r["fallback"];
        auto &previous = ready.fallback.emplace();
        if (!ReadString(f, "owner", previous.owner) || !ReadEpoch(f, "epoch", previous.epoch) ||
            !ReadString(f, "history", previous.history) || !ReadMembers(f, previous.members, &previous)) {
            return false;
        }
    }
    return NacosReplicaState::Valid(ready) && ready.payload.substr(ready.payload.find('\n') + 1) == baseline;
}

void NacosLeaseRecord::ToRapidWriter(Writer &w) const noexcept {
    Put(w, "owner", owner);
    Put(w, "endpoint", endpoint);
    Put(w, "epoch", epoch);
    Put(w, "sequence", sequence);
    Put(w, "ttl_ms", ttl_ms);
    if (!acquisition_id.empty()) {
        Put(w, "acquisition_id", acquisition_id);
    }
    if (bootstrap_epoch) {
        w.Key("bootstrap");
        w.StartObject();
        Put(w, "owner", bootstrap_owner);
        Put(w, "epoch", bootstrap_epoch);
        Put(w, "baseline", baseline);
        w.EndObject();
    }
    if (!ready.epoch) {
        return;
    }
    w.Key("ready");
    w.StartObject();
    Put(w, "owner", ready.owner);
    Put(w, "epoch", ready.epoch);
    Put(w, "payload", ready.payload);
    Put(w, "topology", ready.topology);
    if (ready.topology.empty()) {
        Put(w, "standby", standby);
    } else {
        Put(w, "primary_slot", ready.primary_slot);
        Put(w, "handoff_version", ready.handoff_version);
        WriteMembers(w, ready.members);
        if (ready.handoff) {
            const auto &pin = *ready.handoff;
            w.Key("handoff");
            w.StartObject();
            Put(w, "slot", pin.slot);
            Put(w, "id", pin.id);
            Put(w, "barrier", pin.barrier);
            Put(w, "timeout_ms", pin.timeout_ms);
            w.EndObject();
        }
        if (ready.fallback) {
            const auto &f = *ready.fallback;
            w.Key("fallback");
            w.StartObject();
            Put(w, "owner", f.owner);
            Put(w, "epoch", f.epoch);
            Put(w, "history", f.history);
            WriteMembers(w, f.members, &f);
            w.EndObject();
        }
    }
    w.EndObject();
}
} // namespace kv_cache_manager
