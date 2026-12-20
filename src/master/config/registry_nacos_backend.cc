#include "src/master/config/registry_nacos_backend.h"

#include "src/master/common/jsonizable.h"
#include "src/master/common/string_util.h"

namespace kv_cache_manager {
namespace {
// Persistent layout. Keep the instance index entry and its detail in the
// same bucket, so registering independent instances does not publish one hot ID.
constexpr size_t kSlots = 16;
constexpr char kIndex[] = "instance";
constexpr char kLayout[] = "registry-layout";
constexpr char kFormat[] = "v1-16";

size_t Slot(const std::string &key) {
    uint32_t hash = 2166136261u;
    for (unsigned char c : key) {
        hash = (hash ^ c) * 16777619u;
    }
    return hash % kSlots;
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

ErrorCode RegistryNacosBackend::BeginRecovery(const std::function<bool()> &active) {
    std::lock_guard guard(mutex_);
    active_ = active;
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
    for (size_t slot = 0; slot < kSlots; ++slot) {
        ec = Update(slot, {}, true);
        if (ec == EC_NOENT && bootstrap && (!active_ || active_())) {
            Bucket empty;
            empty.writer = writer_;
            empty.revision = StringUtil::GenerateRandomString(32);
            ec = client_.CompareExchange(BucketKey(slot), "", empty.ToJsonString());
        }
        if (ec != EC_OK) {
            return ec;
        }
    }
    if (active_ && !active_()) {
        return EC_MISMATCH;
    }
    return bootstrap ? client_.CompareExchange(kLayout, "", kFormat) : EC_OK;
}

ErrorCode RegistryNacosBackend::Update(size_t slot, const std::function<void(Table &)> &change, bool claim) {
    for (int attempt = 0; attempt < 3; ++attempt) {
        Bucket bucket;
        std::string version;
        auto ec = Read(slot, bucket, version);
        if (ec != EC_OK && !(ec == EC_NOENT && !claim && writer_.empty())) {
            return ec;
        }
        if ((active_ && !active_()) || (!claim && bucket.writer != writer_)) {
            return EC_MISMATCH;
        }
        if (change) {
            change(bucket.table);
        }
        bucket.writer = writer_;
        bucket.revision = StringUtil::GenerateRandomString(32);
        ec = client_.CompareExchange(BucketKey(slot), version, bucket.ToJsonString());
        if (ec != EC_MISMATCH) {
            return ec;
        }
    }
    return EC_MISMATCH;
}

ErrorCode RegistryNacosBackend::Load(const std::string &key, Fields &out) noexcept {
    std::lock_guard guard(mutex_);
    out.clear();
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
        auto it = bucket.table.find(key);
        if (it != bucket.table.end()) {
            found = true;
            out.merge(it->second);
        }
    }
    return found ? EC_OK : EC_NOENT;
}

ErrorCode RegistryNacosBackend::Save(const std::string &key, const Fields &value) noexcept {
    std::lock_guard guard(mutex_);
    if (key != kIndex) {
        return Update(Slot(key), [&](Table &table) { table[key] = value; });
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
        auto ec = Update(slot, [&](Table &table) { table.erase(key); });
        if (ec != EC_OK) {
            return ec;
        }
    }
    return EC_OK;
}

ErrorCode RegistryNacosBackend::RegisterInstance(const std::string &index,
                                                 const std::string &id,
                                                 const std::string &detail) noexcept {
    if (index != kIndex || id.empty() || id == index || id == "storage" || id == "instance_group" || id == "account") {
        return EC_BADARGS;
    }
    std::lock_guard guard(mutex_);
    return Update(Slot(id), [&](Table &table) {
        table[id][id] = detail;
        table[index][id] = id;
    });
}

ErrorCode
RegistryNacosBackend::UpsertField(const std::string &key, const std::string &field, const std::string &value) noexcept {
    std::lock_guard guard(mutex_);
    return Update(Slot(key == kIndex ? field : key), [&](Table &table) { table[key][field] = value; });
}

ErrorCode RegistryNacosBackend::DeleteField(const std::string &key, const std::string &field) noexcept {
    std::lock_guard guard(mutex_);
    return Update(Slot(key == kIndex ? field : key), [&](Table &table) {
        auto it = table.find(key);
        if (it != table.end()) {
            it->second.erase(field);
            if (it->second.empty()) {
                table.erase(it);
            }
        }
    });
}

} // namespace kv_cache_manager
