#include "src/master/config/registry_nacos_backend.h"

#include <array>

#include "src/master/common/jsonizable.h"
#include "src/master/common/logger.h"
#include "src/master/common/string_util.h"
#include "src/master/config/kv_meta_instance.h"

namespace kv_cache_manager {
namespace {
// Persistent layout. Keep the instance index entry and its detail in the
// same bucket, so registering independent instances does not publish one hot ID.
constexpr size_t kSlots = 16;
constexpr size_t kTokenBytes = 32;
constexpr char kIndex[] = "instance";
constexpr char kStartup[] = ""; // Reserved. Instance identifiers cannot be empty.
constexpr char kLayout[] = "registry-layout";
constexpr char kFormat[] = "v1-16";

size_t Slot(const std::string &key) {
    uint32_t hash = 2166136261u;
    for (unsigned char c : key) {
        hash = (hash ^ c) * 16777619u;
    }
    return hash % kSlots;
}

bool Metadata(const std::string &key) { return key == "storage" || key == "instance_group" || key == "account"; }

bool ValidId(const std::string &id) { return !id.empty() && id != kIndex && !Metadata(id); }

bool Deleting(const std::string &detail) {
    rapidjson::Document doc;
    doc.Parse(detail.data(), detail.size());
    return doc.IsObject() && doc.HasMember("state") && doc["state"] == "deleting";
}

ErrorCode TrackWrite(std::set<std::string> &uncertain, const std::string &id, ErrorCode ec, bool unconfirmed) {
    if (unconfirmed) {
        uncertain.insert(id);
    } else if (ec == EC_OK) {
        uncertain.erase(id);
    }
    return ec;
}

std::string BucketKey(size_t slot) { return "registry-v1-" + std::to_string(slot); }
} // namespace

struct RegistryNacosBackend::Bucket : Jsonizable {
    std::string writer;
    std::string revision;
    Table table;
    bool FromRapidValue(const rapidjson::Value &v) override {
        return v.IsObject() && v.HasMember("writer") && Get(v, "writer", writer) && Get(v, "revision", revision) &&
               !revision.empty() && v.HasMember("table") && Get(v, "table", table);
    }
    void ToRapidWriter(rapidjson::Writer<rapidjson::StringBuffer> &w) const noexcept override {
        Put(w, "writer", writer);
        Put(w, "revision", revision);
        Put(w, "table", table);
    }
};

ErrorCode RegistryNacosBackend::Read(size_t slot, Bucket &bucket, std::string &version) {
    NacosConfigClient::Record row;
    auto ec = client_.Read(BucketKey(slot), row);
    if (ec != EC_OK) {
        return ec;
    }
    rapidjson::Document doc;
    doc.Parse(row.content.data(), row.content.size());
    if (!bucket.FromRapidValue(doc)) {
        KVCM_LOG_ERROR("Invalid Nacos registry bucket=%zu bytes=%zu parse_error=%d",
                       slot,
                       row.content.size(),
                       doc.GetParseError());
        return EC_CONFIG_ERROR;
    }
    version = std::move(row.version);
    return EC_OK;
}

ErrorCode RegistryNacosBackend::LoadAll(LeaseTerm lease, Snapshot &out) {
    return LoadSnapshot(Access::Recover, std::move(lease), out);
}

ErrorCode RegistryNacosBackend::ClaimExisting(LeaseTerm lease, Snapshot &out) {
    if (!lease.IsBound() || !lease.IsValid()) {
        return EC_MISMATCH;
    }
    return LoadSnapshot(Access::TakeOver, std::move(lease), out);
}

ErrorCode RegistryNacosBackend::ReadSnapshot(Snapshot &out) { return LoadSnapshot(Access::Observe, {}, out); }

ErrorCode RegistryNacosBackend::ReadBootstrapSnapshot(Snapshot &out) {
    return LoadSnapshot(Access::ObserveBootstrap, {}, out);
}

ErrorCode RegistryNacosBackend::ClearRetired(const std::string &id) {
    std::lock_guard guard(mutex_);
    if (!lease_.IsBound() || !lease_.IsValid() || !ValidId(id)) {
        return EC_MISMATCH;
    }
    // Recheck the marker on each CAS attempt. Never erase a replacement registration.
    return Update(Slot(id), [&](Table &table) {
        auto index = table.find(kIndex);
        if (index == table.end() || !index->second.count(id)) {
            return EC_EXIST;
        }
        if (index->second.at(id) != id + ":retired") {
            return EC_MISMATCH;
        }
        table.erase(id);
        index->second.erase(id);
        if (index->second.empty()) {
            table.erase(index);
        }
        return EC_OK;
    });
}

ErrorCode RegistryNacosBackend::LoadSnapshot(Access access, LeaseTerm lease, Snapshot &out) {
    std::lock_guard guard(mutex_);
    const bool claim = access == Access::TakeOver || access == Access::Recover;
    if (claim) {
        lease_ = std::move(lease);
        confirmed_.clear();
        pending_versions_.clear();
        uncertain_instances_.clear();
        uncertain_groups_.clear();
        writer_ = StringUtil::GenerateRandomString(kTokenBytes);
    }
    out = {};
    Table metadata;
    NacosConfigClient::Record layout;
    auto ec = client_.Read(kLayout, layout);
    const bool bootstrap = ec == EC_NOENT;
    if (bootstrap && access == Access::TakeOver) {
        return EC_MISMATCH;
    }
    if (!bootstrap && ec != EC_OK) {
        return ec;
    }
    if (!bootstrap && layout.content != kFormat) {
        KVCM_LOG_ERROR("Unsupported Nacos registry layout expected=%s", kFormat);
        return EC_CONFIG_ERROR;
    }
    // A primary claims each bucket before using its data. A previous writer's
    // delayed CAS cannot overwrite the new owner's revision. Never physically
    // delete a bucket: Nacos can insert a missing row even with a stale MD5.
    for (size_t slot = 0; slot < kSlots; ++slot) {
        Table table;
        if (claim) {
            ec = Update(slot, {}, &table);
        } else {
            Bucket bucket;
            std::string version;
            ec = Read(slot, bucket, version);
            if (bootstrap) {
                // Normal readers must reject a partial layout. A previously claimed, unpublished
                // bootstrap may have crashed between creating empty buckets and publishing the layout.
                if (ec == EC_NOENT || (access == Access::ObserveBootstrap && ec == EC_OK && bucket.table.empty())) {
                    continue;
                }
                return ec == EC_OK ? EC_MISMATCH : ec;
            }
            table = std::move(bucket.table);
        }
        if (access == Access::Recover && ec == EC_NOENT && bootstrap && lease_.IsValid()) {
            Bucket empty;
            empty.writer = writer_;
            empty.revision = StringUtil::GenerateRandomString(kTokenBytes);
            ec = client_.CompareExchange(BucketKey(slot), "", empty.ToJsonString());
        }
        if (ec != EC_OK) {
            if (ec == EC_NOENT) {
                KVCM_LOG_ERROR("Missing Nacos registry bucket=%zu layout=%s", slot, kFormat);
            }
            return ec;
        }
        // Decode the index and details together, without per-instance network reads.
        if (auto index = table.extract(kIndex); index) {
            for (const auto &[id, entry] : index.mapped()) {
                if (!ValidId(id) || Slot(id) != slot) {
                    KVCM_LOG_ERROR("Registry misplaced index bucket=%zu instance=[%s]", slot, id.c_str());
                    return EC_CONFIG_ERROR;
                }
                auto record = table.extract(id);
                if (entry == id + ":retired") {
                    out.retired.push_back(id);
                    continue;
                }
                if (!record || record.mapped().size() != 1 || !record.mapped().count(id)) {
                    KVCM_LOG_ERROR("Registry missing or invalid detail bucket=%zu instance=[%s]", slot, id.c_str());
                    return EC_CONFIG_ERROR;
                }
                if (entry != id && !(entry.empty() && Deleting(record.mapped().at(id)))) {
                    KVCM_LOG_ERROR("Registry inconsistent deletion state bucket=%zu instance=[%s]", slot, id.c_str());
                    return EC_CONFIG_ERROR;
                }
                out.instances.merge(record.mapped());
            }
        }
        for (auto &[key, fields] : table) {
            if ((!Metadata(key) && key != kStartup) || Slot(key) != slot) {
                KVCM_LOG_ERROR("Unexpected registry record bucket=%zu key=[%s]", slot, key.c_str());
                return EC_CONFIG_ERROR;
            }
            metadata.emplace(key, std::move(fields));
        }
    }
    if (claim && !lease_.IsValid()) {
        return EC_MISMATCH;
    }
    if (access == Access::Recover && bootstrap) {
        ec = client_.CompareExchange(kLayout, "", kFormat);
        if (ec != EC_OK) {
            return ec;
        }
    }
    out.storages = metadata["storage"];
    out.accounts = metadata["account"];
    out.groups = metadata["instance_group"];
    if (auto marker = metadata.extract(kStartup); marker) {
        ec = out.startup.Decode(marker.mapped());
        if (ec != EC_OK) {
            return ec;
        }
    }
    if (claim) {
        confirmed_.swap(metadata);
    }
    return EC_OK;
}

ErrorCode RegistryNacosBackend::Update(size_t slot,
                                       const std::function<ErrorCode(Table &)> &change,
                                       Table *claim,
                                       bool *unconfirmed) {
    if (writer_.empty()) {
        return EC_MISMATCH;
    }
    for (int attempt = 0; attempt < 3; ++attempt) {
        Bucket bucket;
        std::string version;
        auto ec = Read(slot, bucket, version);
        if (ec != EC_OK) {
            return ec;
        }
        if (!lease_.IsValid() || (!claim && bucket.writer != writer_)) {
            KVCM_INTERVAL_LOG_WARN(30,
                                   "Nacos registry write fenced bucket=%zu claim=%d writer_changed=%d",
                                   slot,
                                   claim != nullptr,
                                   bucket.writer != writer_);
            return EC_MISMATCH;
        }
        if (change) {
            ec = change(bucket.table);
            if (ec == EC_EXIST) {
                // A no-op is safe only if no delayed CAS can still change this
                // version. Otherwise publish a fresh revision before returning.
                auto pending = pending_versions_.find(slot);
                if (pending == pending_versions_.end() || pending->second != version) {
                    return EC_OK;
                }
            } else if (ec != EC_OK) {
                return ec;
            }
        }
        bucket.writer = writer_;
        bucket.revision = StringUtil::GenerateRandomString(kTokenBytes);
        const auto content = bucket.ToJsonString();
        ec = client_.CompareExchange(BucketKey(slot), version, content);
        if (ec == EC_IO_ERROR) {
            // Only this exact publication (including its unique revision) can
            // confirm a lost acknowledgement. Never replay an ambiguous write.
            NacosConfigClient::Record committed;
            if (client_.Read(BucketKey(slot), committed) == EC_OK && committed.content == content && lease_.IsValid()) {
                ec = EC_OK;
            } else {
                pending_versions_[slot] = std::move(version);
                if (unconfirmed) {
                    *unconfirmed = true;
                }
            }
        }
        if (!lease_.IsValid()) {
            return EC_MISMATCH;
        }
        if (ec == EC_OK) {
            pending_versions_.erase(slot);
            if (claim) {
                *claim = std::move(bucket.table);
            }
        }
        if (ec != EC_MISMATCH) {
            return ec;
        }
    }
    return EC_MISMATCH;
}

ErrorCode RegistryNacosBackend::Load(const std::string &key, Fields &out) noexcept {
    std::lock_guard guard(mutex_);
    out.clear();
    if (!lease_.IsValid()) {
        return EC_MISMATCH;
    }
    const size_t first = key == kIndex ? 0 : Slot(key);
    const size_t end = key == kIndex ? kSlots : first + 1;
    bool found = false;
    for (size_t slot = first; slot < end; ++slot) {
        Bucket bucket;
        std::string version;
        auto ec = Read(slot, bucket, version);
        if (ec == EC_NOENT && writer_.empty()) {
            continue;
        }
        if (ec != EC_OK || (!writer_.empty() && writer_ != bucket.writer)) {
            out.clear();
            return EC_IO_ERROR;
        }
        if (auto row = bucket.table.extract(key); row) {
            found = true;
            out.merge(row.mapped());
        }
    }
    return found ? EC_OK : EC_NOENT;
}

ErrorCode RegistryNacosBackend::CheckSeed(const std::string &seed, const InstanceInfo *instance) {
    // Replay the writes in order. The instance can share a bucket with a previous
    // record, and its details and index are published in a single CAS.
    std::array<Bucket, kSlots> buckets;
    auto check = [&](const char *stage, size_t slot) {
        auto &bucket = buckets[slot];
        // The writer and revision are fixed-width alphanumeric strings.
        bucket.writer.assign(kTokenBytes, 'w');
        bucket.revision.assign(kTokenBytes, 'r');
        const size_t size = bucket.ToJsonString().size();
        if (size > NacosConfigClient::kMaxContentBytes) {
            KVCM_INTERVAL_LOG_ERROR(100,
                                    "Nacos startup %s exceeds capacity bucket=%zu bytes=%zu limit=%zu",
                                    stage,
                                    slot,
                                    size,
                                    NacosConfigClient::kMaxContentBytes);
            return EC_BADARGS;
        }
        return EC_OK;
    };
    auto &marker = buckets[Slot(kStartup)].table[kStartup];
    marker = {{"pending", seed}};
    auto ec = check("pending", Slot(kStartup));
    if (ec != EC_OK) {
        return ec;
    }
    rapidjson::Document doc;
    doc.Parse(seed.data(), seed.size());
    auto insert = [&](const char *section, const char *key, const char *field) {
        if (!doc.IsObject() || !doc.HasMember(section) || !doc[section].IsObject() || !doc[section].HasMember(field) ||
            !doc[section][field].IsString()) {
            return EC_CONFIG_ERROR;
        }
        const auto &name = doc[section][field];
        rapidjson::StringBuffer buffer;
        rapidjson::Writer<rapidjson::StringBuffer> writer(buffer);
        doc[section].Accept(writer);
        const auto slot = Slot(key);
        buckets[slot].table[key][std::string(name.GetString(), name.GetStringLength())] = buffer.GetString();
        return check(key, slot);
    };
    ec = insert("storage_config", "storage", "global_unique_name");
    if (ec != EC_OK) {
        return ec;
    }
    ec = insert("instance_group", "instance_group", "name");
    if (ec != EC_OK) {
        return ec;
    }
    marker = {{"complete", "1"}};
    ec = check("complete", Slot(kStartup));
    if (ec != EC_OK || !instance) {
        return ec;
    }
    const auto &id = instance->instance_id();
    if (!ValidId(id)) {
        return EC_BADARGS;
    }
    // RegisterInstance creates a fresh serving record without any previous deletion state.
    auto registered = *instance;
    registered.set_idle_removal_id({});
    const auto slot = Slot(id);
    buckets[slot].table[id][id] = registered.ToJsonString();
    buckets[slot].table[kIndex][id] = id;
    return check(kIndex, slot);
}

ErrorCode RegistryNacosBackend::Save(const std::string &key, const Fields &value) noexcept {
    std::lock_guard guard(mutex_);
    if (key == kStartup && value.count("pending")) {
        auto ec = CheckSeed(value.at("pending"));
        if (ec != EC_OK) {
            return ec;
        }
    }
    if (key != kIndex) {
        return Update(Slot(key), [&](Table &table) {
            table[key] = value;
            return EC_OK;
        });
    }
    for (size_t slot = 0; slot < kSlots; ++slot) {
        auto ec = Update(slot, [&](Table &table) {
            auto &index = table[key];
            index.clear();
            for (const auto &entry : value) {
                if (Slot(entry.first) == slot) {
                    index.insert(entry);
                }
            }
            return EC_OK;
        });
        if (ec != EC_OK) {
            return ec;
        }
    }
    return EC_OK;
}

ErrorCode RegistryNacosBackend::Delete(const std::string &key) noexcept {
    std::lock_guard guard(mutex_);
    const size_t first = key == kIndex ? 0 : Slot(key);
    const size_t end = key == kIndex ? kSlots : first + 1;
    for (size_t slot = first; slot < end; ++slot) {
        auto ec = Update(slot, [&](Table &table) {
            table.erase(key);
            return EC_OK;
        });
        if (ec != EC_OK) {
            return ec;
        }
    }
    return EC_OK;
}

// When an unacknowledged registration conflicts with a new registration or
// group removal, absence on GET is insufficient. Advance the bucket revision
// by CAS before allowing the operation, so a delayed POST cannot commit later.
ErrorCode RegistryNacosBackend::CheckRegistrations(const std::string &group, const InstanceInfo *incoming) {
    for (auto it = uncertain_instances_.begin(); it != uncertain_instances_.end();) {
        const auto &[id, registration] = *it;
        const bool conflict =
            registration.group == group && (!incoming || registration.meta != IsKvMetaInstance(*incoming));
        const bool moved = incoming && id == incoming->instance_id() && registration.group != group;
        if (!conflict && !moved) {
            ++it;
            continue;
        }
        auto ec = Update(Slot(id), [&](Table &table) {
            if (table.count(id) || (table.count(kIndex) && table.at(kIndex).count(id))) {
                if (!incoming) {
                    return EC_MISMATCH;
                }
                return id == incoming->instance_id() ? EC_DUPLICATE_ENTITY : EC_CONFIG_ERROR;
            }
            return EC_EXIST; // Already absent. Update fences any outstanding CAS.
        });
        if (ec != EC_OK) {
            return ec;
        }
        it = uncertain_instances_.erase(it);
    }
    return EC_OK;
}

ErrorCode RegistryNacosBackend::RegisterInstance(const std::string &index,
                                                 const std::string &id,
                                                 const std::string &detail) noexcept {
    if (index != kIndex || !ValidId(id)) {
        return EC_BADARGS;
    }
    std::lock_guard guard(mutex_);
    if (!uncertain_groups_.empty() || !uncertain_instances_.empty()) {
        InstanceInfo incoming;
        if (!incoming.FromJsonString(detail)) {
            return EC_CONFIG_ERROR;
        }
        const auto &group = incoming.instance_group_name();
        if (uncertain_groups_.count(group)) {
            // Fence a delayed group change only if the acknowledged parent is still intact.
            auto ec = Update(Slot("instance_group"), [&](Table &table) {
                const auto &known = confirmed_.at("instance_group");
                const auto &groups = table["instance_group"];
                const bool unchanged = known.count(group) && groups.count(group) && known.at(group) == groups.at(group);
                return unchanged ? EC_EXIST : EC_MISMATCH;
            });
            if (ec != EC_OK) {
                return ec;
            }
            uncertain_groups_.erase(group);
        }
        auto ec = CheckRegistrations(group, &incoming);
        if (ec != EC_OK) {
            return ec;
        }
    }
    // The manager's in-memory index may be missing a committed registration
    // after a lost response. Check the durable pair on every CAS attempt.
    auto change = [&](Table &table) {
        auto &entries = table[index];
        auto it = entries.find(id);
        auto record = table.find(id);
        if (it != entries.end() || record != table.end()) {
            if (it == entries.end() || it->second != id || record == table.end() || !record->second.count(id)) {
                return EC_MISMATCH;
            }
            return record->second.at(id) == detail ? EC_EXIST : EC_DUPLICATE_ENTITY;
        }
        table[id][id] = detail;
        entries[id] = id;
        return EC_OK;
    };
    bool unconfirmed = false;
    auto ec = Update(Slot(id), change, nullptr, &unconfirmed);
    if (unconfirmed) {
        InstanceInfo info;
        if (info.FromJsonString(detail)) {
            uncertain_instances_[id] = {info.instance_group_name(), IsKvMetaInstance(info)};
        }
    } else if (ec == EC_OK) {
        uncertain_instances_.erase(id);
    }
    return ec;
}

ErrorCode
RegistryNacosBackend::UpsertField(const std::string &key, const std::string &field, const std::string &value) noexcept {
    std::lock_guard guard(mutex_);
    if (key == kIndex && !ValidId(field)) {
        return EC_BADARGS;
    }
    const bool metadata = Metadata(key);
    auto change = [&](Table &table) {
        auto &fields = table[key];
        auto it = fields.find(field);
        if (metadata) {
            // A publication can succeed even if both the reply and the
            // verification read are lost. Match the entire confirmed value
            // (including the expected group version) on every CAS attempt.
            if (it != fields.end() && it->second == value) {
                return EC_EXIST;
            }
            const auto &known = confirmed_[key];
            auto previous = known.find(field);
            if (it == fields.end() ? previous != known.end()
                                   : previous == known.end() || previous->second != it->second) {
                return EC_MISMATCH;
            }
        } else if (key == kIndex && value == field + ":retired") {
            // Retire after resource cleanup. Drop the detail in the same CAS
            // so even an already full bucket has room for the marker.
            table.erase(field);
        } else if (key == field && Deleting(value)) {
            // "deleting" costs one byte more than "serving". The index key
            // already contains the ID, so omit its redundant non-empty copy.
            table[kIndex][field].clear();
        }
        fields[field] = value;
        return EC_OK;
    };
    bool unconfirmed = false;
    auto ec = Update(Slot(key == kIndex ? field : key), change, nullptr, &unconfirmed);
    if (ec == EC_OK && metadata) {
        confirmed_[key][field] = value;
    }
    return key == "instance_group" ? TrackWrite(uncertain_groups_, field, ec, unconfirmed) : ec;
}

ErrorCode RegistryNacosBackend::DeleteField(const std::string &key, const std::string &field) noexcept {
    std::lock_guard guard(mutex_);
    if (key == "instance_group") {
        auto ec = CheckRegistrations(field, nullptr);
        if (ec != EC_OK) {
            return ec;
        }
    }
    auto change = [&](Table &table) {
        auto it = table.find(key);
        if (it == table.end() || !it->second.count(field)) {
            return EC_EXIST; // Already absent, including a lost delete acknowledgement.
        }
        if (Metadata(key)) {
            const auto &known = confirmed_[key];
            auto old = known.find(field);
            if (old == known.end() || old->second != it->second.at(field)) {
                return EC_MISMATCH;
            }
        }
        if (key == kIndex) {
            table.erase(field);
        }
        it->second.erase(field);
        if (it->second.empty()) {
            table.erase(it);
        }
        return EC_OK;
    };
    bool unconfirmed = false;
    auto ec = Update(Slot(key == kIndex ? field : key), change, nullptr, &unconfirmed);
    if (ec == EC_OK && confirmed_.count(key)) {
        confirmed_.at(key).erase(field);
    }
    return key == "instance_group" ? TrackWrite(uncertain_groups_, field, ec, unconfirmed) : ec;
}

} // namespace kv_cache_manager
