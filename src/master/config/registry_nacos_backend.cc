#include "src/master/config/registry_nacos_backend.h"

#include "src/master/common/jsonizable.h"
#include "src/master/common/string_util.h"

namespace kv_cache_manager {
namespace {
// Persistent layout. Keep the instance index entry and its detail in the
// same bucket, so registering independent instances does not publish one hot ID.
constexpr size_t kSlots = 16;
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
        return EC_CONFIG_ERROR;
    }
    version = std::move(row.version);
    return EC_OK;
}

ErrorCode RegistryNacosBackend::BeginRecovery(LeaseTerm lease, Startup &startup) {
    std::lock_guard guard(mutex_);
    lease_ = std::move(lease);
    startup = {Startup::Empty, {}};
    claimed_.clear();
    confirmed_.clear();
    prefetched_.clear();
    writer_ = StringUtil::GenerateRandomString(32);
    NacosConfigClient::Record layout;
    auto ec = client_.Read(kLayout, layout);
    const bool bootstrap = ec == EC_NOENT;
    if (!bootstrap && (ec != EC_OK || layout.content != kFormat)) {
        return EC_CONFIG_ERROR;
    }
    // Fence every bucket before loading any of them. A previous writer's
    // delayed CAS cannot overwrite the new owner's revision. Never physically
    // delete a bucket: Nacos can insert a missing row even with a stale MD5.
    std::vector<Table> snapshot(kSlots);
    for (size_t slot = 0; slot < kSlots; ++slot) {
        ec = Update(slot, {}, &snapshot[slot]);
        if (ec == EC_NOENT && bootstrap && lease_.IsValid()) {
            Bucket empty;
            empty.writer = writer_;
            empty.revision = StringUtil::GenerateRandomString(32);
            ec = client_.CompareExchange(BucketKey(slot), "", empty.ToJsonString());
        }
        if (ec != EC_OK) {
            return ec;
        }
    }
    if (!lease_.IsValid()) {
        return EC_MISMATCH;
    }
    if (bootstrap) {
        ec = client_.CompareExchange(kLayout, "", kFormat);
        if (ec != EC_OK) {
            return ec;
        }
    }
    for (auto key : {"storage", "instance_group", "account", kStartup}) {
        auto &table = snapshot[Slot(key)];
        if (auto it = table.find(key); it != table.end()) {
            confirmed_[key] = it->second;
        }
    }
    if (auto marker = confirmed_.extract(kStartup); marker) {
        if (marker.mapped().size() != 1) {
            return EC_CONFIG_ERROR;
        }
        const auto &[key, value] = *marker.mapped().begin();
        if (key == "complete" && value == "1") {
            startup.state = Startup::Complete;
        } else if (key == "pending" && !value.empty()) {
            startup = {Startup::Pending, value};
        } else {
            return EC_CONFIG_ERROR;
        }
    }
    claimed_ = std::move(snapshot);
    return EC_OK;
}

ErrorCode RegistryNacosBackend::Update(size_t slot, const std::function<ErrorCode(Table &)> &change, Table *claim) {
    claimed_.clear();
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
            return EC_MISMATCH;
        }
        if (change) {
            ec = change(bucket.table);
            if (ec != EC_OK) {
                return ec;
            }
        }
        bucket.writer = writer_;
        bucket.revision = StringUtil::GenerateRandomString(32);
        const auto content = bucket.ToJsonString();
        ec = client_.CompareExchange(BucketKey(slot), version, content);
        if (ec == EC_IO_ERROR) {
            // Only this exact publication (including its unique revision) can
            // confirm a lost acknowledgement. Never replay an ambiguous write.
            NacosConfigClient::Record committed;
            if (client_.Read(BucketKey(slot), committed) == EC_OK && committed.content == content && lease_.IsValid()) {
                ec = EC_OK;
            }
        }
        if (ec == EC_OK && claim) {
            *claim = std::move(bucket.table);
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
    std::vector<Table> snapshot;
    if (!lease_.IsValid()) {
        return EC_MISMATCH;
    }
    if (key == kIndex) {
        snapshot.swap(claimed_);
        prefetched_.clear();
    } else if (!claimed_.empty() && Metadata(key)) {
        const auto it = confirmed_.find(key);
        if (it == confirmed_.end()) {
            return EC_NOENT;
        }
        out = it->second;
        return EC_OK;
    } else if (auto detail = prefetched_.extract(key); detail) {
        out.insert(std::move(detail));
        return EC_OK;
    }
    const size_t first = key == kIndex ? 0 : Slot(key);
    const size_t end = key == kIndex ? kSlots : first + 1;
    bool found = false;
    for (size_t slot = first; slot < end; ++slot) {
        Bucket bucket;
        if (!snapshot.empty()) {
            bucket.table = std::move(snapshot[slot]);
        } else {
            std::string version;
            auto ec = Read(slot, bucket, version);
            if (ec == EC_NOENT && writer_.empty()) {
                continue;
            }
            if (ec != EC_OK || (!writer_.empty() && writer_ != bucket.writer)) {
                out.clear();
                return EC_IO_ERROR;
            }
        }
        auto it = bucket.table.find(key);
        if (it != bucket.table.end()) {
            if (key == kIndex) {
                for (auto &[id, entry] : it->second) {
                    if (Slot(id) != slot || !ValidId(id)) {
                        return EC_CONFIG_ERROR;
                    }
                    if (entry == id + ":retired") {
                        continue; // Retired records can already have lost their detail.
                    }
                    auto record = bucket.table.find(id);
                    if (record == bucket.table.end() || record->second.size() != 1 || !record->second.count(id)) {
                        return EC_CONFIG_ERROR;
                    }
                    auto &detail = record->second.at(id);
                    if (entry.empty()) {
                        if (!Deleting(detail)) {
                            return EC_CONFIG_ERROR;
                        }
                        entry = id;
                    }
                    if (entry != id) {
                        return EC_CONFIG_ERROR;
                    }
                    prefetched_.emplace(id, std::move(detail));
                }
            }
            found = true;
            out.merge(it->second);
        }
    }
    return found ? EC_OK : EC_NOENT;
}

ErrorCode RegistryNacosBackend::SaveStartup(const Startup &startup) {
    if (startup.state == Startup::Complete) {
        return Save(kStartup, {{"complete", "1"}});
    }
    if (startup.state != Startup::Pending || startup.seed.empty()) {
        return EC_BADARGS;
    }
    return Save(kStartup, {{"pending", startup.seed}});
}

ErrorCode RegistryNacosBackend::Save(const std::string &key, const Fields &value) noexcept {
    std::lock_guard guard(mutex_);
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

ErrorCode RegistryNacosBackend::RegisterInstance(const std::string &index,
                                                 const std::string &id,
                                                 const std::string &detail) noexcept {
    if (index != kIndex || !ValidId(id)) {
        return EC_BADARGS;
    }
    std::lock_guard guard(mutex_);
    // The manager's in-memory index may be missing a committed registration
    // after a lost response. Check the durable pair on every CAS attempt.
    auto ec = Update(Slot(id), [&](Table &table) {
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
    });
    return ec == EC_EXIST ? EC_OK : ec;
}

ErrorCode
RegistryNacosBackend::UpsertField(const std::string &key, const std::string &field, const std::string &value) noexcept {
    std::lock_guard guard(mutex_);
    prefetched_.erase(key);
    if (key == kIndex && !ValidId(field)) {
        return EC_BADARGS;
    }
    const bool metadata = Metadata(key);
    auto ec = Update(Slot(key == kIndex ? field : key), [&](Table &table) {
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
            prefetched_.erase(field);
        } else if (key == field && Deleting(value)) {
            // "deleting" costs one byte more than "serving". The index key
            // already contains the ID, so omit its redundant non-empty copy.
            table[kIndex][field].clear();
        }
        fields[field] = value;
        return EC_OK;
    });
    if (ec == EC_EXIST) {
        ec = EC_OK;
    }
    if (ec == EC_OK && metadata) {
        confirmed_[key][field] = value;
    }
    return ec;
}

ErrorCode RegistryNacosBackend::DeleteField(const std::string &key, const std::string &field) noexcept {
    std::lock_guard guard(mutex_);
    prefetched_.erase(key);
    auto ec = Update(Slot(key == kIndex ? field : key), [&](Table &table) {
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
        it->second.erase(field);
        if (it->second.empty()) {
            table.erase(it);
        }
        return EC_OK;
    });
    if (ec == EC_EXIST) {
        ec = EC_OK;
    }
    if (ec == EC_OK && confirmed_.count(key)) {
        confirmed_.at(key).erase(field);
    }
    return ec;
}

} // namespace kv_cache_manager
