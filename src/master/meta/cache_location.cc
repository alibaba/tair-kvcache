#include "src/master/meta/cache_location.h"

#include <functional>
#include <google/protobuf/stubs/strutil.h>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "src/master/common/logger.h"

namespace kv_cache_manager {
namespace {

bool Parse(rapidjson::Document &doc, const std::string &str) {
    doc.Parse(str.c_str());
    if (doc.HasParseError()) {
        KVCM_LOG_WARN("invalid json error code [%d], str [%s]", static_cast<int>(doc.GetParseError()), str.c_str());
        return false;
    }
    return true;
}

void PutString(rapidjson::Writer<rapidjson::StringBuffer> &writer, const char *key, std::string_view value) {
    writer.Key(key);
    writer.String(value.data(), value.size());
}

template <typename T>
bool GetOrDefault(const rapidjson::Value &object, const char *key, T &out, T fallback) {
    const rapidjson::Value::ConstMemberIterator it = object.FindMember(key);
    if (it == object.MemberEnd()) {
        out = fallback;
        return true;
    }
    const rapidjson::Value &value = it->value;
    if constexpr (std::is_same_v<T, std::string> || std::is_same_v<T, std::string_view>) {
        if (!value.IsString()) {
            return false;
        }
        if constexpr (std::is_same_v<T, std::string>) {
            out.assign(value.GetString(), value.GetStringLength());
        } else {
            out = std::string_view(value.GetString(), value.GetStringLength());
        }
    } else if constexpr (std::is_enum_v<T>) {
        using Underlying = std::underlying_type_t<T>;
        if constexpr (std::is_unsigned_v<Underlying>) {
            if (!value.IsUint64() || value.GetUint64() > std::numeric_limits<Underlying>::max()) {
                return false;
            }
            out = static_cast<T>(value.GetUint64());
        } else {
            if (!value.IsInt64() || value.GetInt64() < std::numeric_limits<Underlying>::min() ||
                value.GetInt64() > std::numeric_limits<Underlying>::max()) {
                return false;
            }
            out = static_cast<T>(value.GetInt64());
        }
    } else if constexpr (std::is_unsigned_v<T>) {
        if (!value.IsUint64()) {
            return false;
        }
        out = static_cast<T>(value.GetUint64());
    } else {
        if (!value.IsInt64()) {
            return false;
        }
        out = value.GetInt64();
    }
    return true;
}

bool ParseLocationSpec(const rapidjson::Value &rapid_value, LocationSpecEntry &entry, std::string_view &checksum) {
    std::string_view name;
    if (!rapid_value.IsObject() || !GetOrDefault(rapid_value, "name", name, std::string_view{}) ||
        !GetOrDefault(rapid_value, "uri", entry.uri, std::string{}) ||
        !GetOrDefault(rapid_value, "checksum", checksum, std::string_view{})) {
        return false;
    }
    return SpecNameTable::Default().TryIntern(name, entry.name_id);
}

} // namespace

SpecNameTable &SpecNameTable::Default() {
    // Names must outlive even static objects holding LocationSpecs.
    static SpecNameTable *const table = new SpecNameTable;
    return *table;
}

bool SpecNameTable::TryFind(std::string_view name, uint32_t &out_id) const noexcept {
    if (name.empty()) {
        out_id = 0;
        return true;
    }
    std::shared_lock lock(mutex_);
    const std::unordered_map<std::string_view, uint32_t>::const_iterator it = ids_.find(name);
    if (it == ids_.end()) {
        return false;
    }
    out_id = it->second;
    return true;
}

bool SpecNameTable::TryIntern(std::string_view name, uint32_t &out_id) {
    if (TryFind(name, out_id)) {
        return true;
    }
    std::unique_lock lock(mutex_);
    const std::unordered_map<std::string_view, uint32_t>::const_iterator it = ids_.find(name);
    if (it != ids_.end()) {
        out_id = it->second;
        return true;
    }
    const uint32_t id = published_.load(std::memory_order_relaxed);
    if (id >= kMaxEntries) {
        return false;
    }
    std::unique_ptr<Chunk> &chunk = chunks_[id / kChunkSize];
    if (!chunk) {
        chunk = std::make_unique<Chunk>();
    }
    std::string &stored = (*chunk)[id % kChunkSize];
    stored.assign(name);
    ids_.emplace(stored, id);
    published_.store(id + 1, std::memory_order_release);
    out_id = id;
    return true;
}

uint32_t SpecNameTable::Intern(std::string_view name) {
    uint32_t id = 0;
    if (!TryIntern(name, id)) {
        throw std::length_error("spec name table capacity exceeded");
    }
    return id;
}

LocationSpec::LocationSpec(const LocationSpec &other) : name_id_(other.name_id_), uri_(other.uri_) {
    set_checksum(other.checksum());
}

LocationSpec &LocationSpec::operator=(const LocationSpec &other) {
    if (this != &other) {
        LocationSpec copy(other);
        *this = std::move(copy);
    }
    return *this;
}

LocationSpec::LocationSpec(LocationSpec &&other) noexcept
    : name_id_(std::exchange(other.name_id_, 0)), uri_(std::move(other.uri_)), checksum_(std::move(other.checksum_)) {}

LocationSpec &LocationSpec::operator=(LocationSpec &&other) noexcept {
    if (this != &other) {
        name_id_ = std::exchange(other.name_id_, 0);
        uri_ = std::move(other.uri_);
        checksum_ = std::move(other.checksum_);
    }
    return *this;
}

void LocationSpec::set_checksum(std::string_view checksum) {
    checksum_ = checksum.empty() ? nullptr : std::make_unique<std::string>(checksum);
}

bool IsIndexInMaskRange(const BlockMask &mask, size_t index) {
    if (std::holds_alternative<BlockMaskVector>(mask)) {
        const auto &mask_vector = std::get<BlockMaskVector>(mask);
        if (index < mask_vector.size()) {
            return mask_vector[index];
        }
        return false;
    } else if (std::holds_alternative<BlockMaskOffset>(mask)) {
        const auto &mask_offset = std::get<BlockMaskOffset>(mask);
        return index < mask_offset;
    }
    return false;
}
bool IsBlockMaskValid(const BlockMask &mask, size_t size) {
    if (std::holds_alternative<BlockMaskVector>(mask)) {
        const auto &mask_vector = std::get<BlockMaskVector>(mask);
        return mask_vector.size() == size;
    } else if (std::holds_alternative<BlockMaskOffset>(mask)) {
        const auto &mask_offset = std::get<BlockMaskOffset>(mask);
        return mask_offset <= size;
    }
    return false;
}

size_t CacheLocation::SpecCount() const noexcept { return spec_storage_ ? spec_storage_->SpecCount() : 0; }

uint32_t CacheLocation::SpecNameId(size_t index) const { return spec_storage_->SpecNameId(index); }

LocationSpec CacheLocation::CopyLocationSpec(size_t index) const {
    LocationSpec spec(SpecNameId(index), SpecUriString(index));
    spec.set_checksum(SpecChecksum(index));
    return spec;
}

std::string_view CacheLocation::SpecUriView(size_t index, std::string &scratch) const {
    return spec_storage_->SpecUriView(index, scratch);
}

void CacheLocation::AppendSpecUri(size_t index, std::string &out) const { spec_storage_->AppendSpecUri(index, out); }

std::string CacheLocation::SpecUriString(size_t index) const {
    std::string uri;
    AppendSpecUri(index, uri);
    return uri;
}

std::string_view CacheLocation::SpecChecksums::Get(size_t index) const noexcept {
    if (offsets.empty()) {
        return "";
    }
    return std::string_view(data).substr(offsets[index], offsets[index + 1] - offsets[index]);
}

void CacheLocation::SpecChecksums::Append(size_t index, size_t count, std::string_view checksum) {
    if (offsets.empty()) {
        if (checksum.empty()) {
            return;
        }
        offsets.reserve(count + 1);
        offsets.resize(index + 1, 0);
    }
    if (checksum.size() > std::numeric_limits<uint32_t>::max() - data.size()) {
        throw std::length_error("spec checksums exceed offset range");
    }
    data.append(checksum);
    offsets.push_back(static_cast<uint32_t>(data.size()));
}

size_t CacheLocation::SpecChecksums::EstimateMemUsage() const noexcept {
    return offsets.empty() ? 0 : offsets.capacity() * sizeof(uint32_t) + EstimateStringPayloadCharge(data);
}

size_t CacheLocation::ReservedPartChecksumCharge() {
    // Single-part writers publish a 64-character hex digest. Use the same
    // representation as Finish, including offsets and string capacity.
    static const size_t charge = [] {
        SpecChecksums checksums;
        checksums.Append(0, 1, std::string(64, '0'));
        return checksums.EstimateMemUsage();
    }();
    return charge;
}

void CacheLocation::SetSpecChecksums(SpecChecksums &&checksums) {
    if (!checksums.offsets.empty()) {
        extended_key_meta_.Ensure().spec_checksums = std::move(checksums);
    } else if (extended_key_meta_.value) {
        std::swap(extended_key_meta_.value->spec_checksums, checksums);
        extended_key_meta_.DropIfEmpty();
    }
}

void CacheLocation::set_location_spec_checksums(const std::vector<SpecChecksumUpdate> &updates) {
    if (updates.empty()) {
        return;
    }
    if (updates.size() == 1) {
        if (!updates.front().checksum.empty()) {
            set_location_spec_checksum(updates.front().location_spec_name, updates.front().checksum);
        }
        return;
    }
    using PendingChecksums = std::unordered_map<std::string_view, std::string_view>;
    PendingChecksums pending;
    pending.reserve(updates.size());
    for (const SpecChecksumUpdate &update : updates) {
        if (!update.checksum.empty()) {
            pending[update.location_spec_name] = update.checksum;
        }
    }
    const size_t count = SpecCount();
    SpecChecksums updated;
    bool changed = false;
    for (size_t i = 0; i < count; ++i) {
        std::string_view checksum = SpecChecksum(i);
        const PendingChecksums::iterator it = pending.find(SpecName(i));
        if (it != pending.end()) {
            if (!changed && checksum != it->second) {
                for (size_t j = 0; j < i; ++j) {
                    updated.Append(j, count, SpecChecksum(j));
                }
                changed = true;
            }
            checksum = it->second;
            pending.erase(it);
        }
        if (changed) {
            updated.Append(i, count, checksum);
        }
    }
    if (changed) {
        SetSpecChecksums(std::move(updated));
    }
}

bool CacheLocation::set_location_spec_checksum(std::string_view location_spec_name, std::string_view checksum) {
    const size_t count = SpecCount();
    size_t index = 0;
    while (index < count && SpecName(index) != location_spec_name) {
        ++index;
    }
    if (index == count) {
        return false;
    }
    if (SpecChecksum(index) != checksum) {
        SpecChecksums updated;
        for (size_t i = 0; i < count; ++i) {
            updated.Append(i, count, i == index ? checksum : SpecChecksum(i));
        }
        SetSpecChecksums(std::move(updated));
    }
    return true;
}

void CacheLocation::SetSpecs(LocationSpec *specs, size_t count) {
    SpecChecksums checksums;
    std::vector<LocationSpecEntry> entries;
    entries.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        checksums.Append(i, count, specs[i].checksum());
        entries.push_back({specs[i].name_id(), std::move(specs[i]).uri()});
    }
    std::shared_ptr<const LocationSpecStorage> storage = CreateLocationSpecStorage(std::move(entries));
    SetSpecChecksums(std::move(checksums));
    spec_storage_ = std::move(storage);
    ClearValidatedTotalSize();
}

void CacheLocation::set_location_specs(std::vector<LocationSpec> &&location_specs) {
    std::vector<LocationSpec> specs = std::move(location_specs);
    SetSpecs(specs.data(), specs.size());
}

void CacheLocation::set_spec_storage(std::shared_ptr<const LocationSpecStorage> storage) {
    ClearValidatedTotalSize();
    if (extended_key_meta_.value && !extended_key_meta_.value->spec_checksums.offsets.empty()) {
        SetSpecChecksums({});
    }
    spec_storage_ = std::move(storage);
}

void CacheLocation::push_location_spec(LocationSpec &&location_spec) {
    const size_t count = SpecCount();
    if (count == 0) {
        LocationSpec spec = std::move(location_spec);
        SetSpecs(&spec, 1);
        return;
    }
    std::vector<LocationSpec> specs;
    specs.reserve(count + 1);
    for (size_t i = 0; i < count; ++i) {
        specs.push_back(CopyLocationSpec(i));
    }
    specs.push_back(std::move(location_spec));
    set_location_specs(std::move(specs));
}

CacheLocation CacheLocation::CloneMetadataWithoutSpecs() const {
    CacheLocation copy;
    copy.id_ = id_;
    copy.create_time_ = create_time_;
    copy.packed_sizes_ = packed_sizes_;
    copy.ClearValidatedTotalSize();
    copy.set_cache_key_meta(cache_key_meta());
    copy.set_allocation_session_id(allocation_session_id());
    copy.set_object_user_data(object_user_data());
    copy.status_ = status_;
    copy.type_ = type_;
    copy.id_is_interned_ = id_is_interned_;
    copy.flags_.spec_size_overflow = flags_.spec_size_overflow;
    return copy;
}

void CacheLocation::set_cache_key_meta(std::string_view value) {
    const bool fits_inline = value.size() == 1 && value.front() != '\0';
    inline_key_meta_ = fits_inline ? value.front() : '\0';
    if (!value.empty() && !fits_inline) {
        extended_key_meta_.Ensure().key_meta.assign(value);
    } else if (extended_key_meta_.value) {
        extended_key_meta_.value->key_meta.clear();
        extended_key_meta_.DropIfEmpty();
    }
}

void CacheLocation::WriteCacheKeyMeta(rapidjson::Writer<rapidjson::StringBuffer> &writer) const {
    const std::string_view meta = cache_key_meta();
    if (!meta.empty()) {
        std::string encoded;
        google::protobuf::Base64Escape(google::protobuf::StringPiece(meta.data(), meta.size()), &encoded);
        PutString(writer, "cache_key_meta", encoded);
    }
}

bool CacheLocation::ParseCacheKeyMeta(const rapidjson::Value &value) {
    const rapidjson::Value::ConstMemberIterator member = value.FindMember("cache_key_meta");
    if (member == value.MemberEnd()) {
        set_cache_key_meta("");
        return true;
    }
    std::string decoded;
    if (!member->value.IsString() || member->value.GetStringLength() > 4 * ((kMaxCacheKeyMetaBytes + 2) / 3) ||
        !google::protobuf::Base64Unescape({member->value.GetString(), member->value.GetStringLength()}, &decoded) ||
        decoded.size() > kMaxCacheKeyMetaBytes) {
        return false;
    }
    set_cache_key_meta(decoded);
    return true;
}

void CacheLocation::ToRapidWriter(rapidjson::Writer<rapidjson::StringBuffer> &writer) const noexcept {
    PutString(writer, "id", id());
    writer.Key("status");
    writer.Int64(status_);
    writer.Key("type");
    writer.Uint64(static_cast<uint64_t>(type_));
    writer.Key("spec_size");
    writer.Uint64(spec_size());
    writer.Key("create_time");
    writer.Int64(create_time_);
    writer.Key("location_specs");
    writer.StartArray();
    std::string uri_buf;
    const size_t count = SpecCount();
    for (size_t i = 0; i < count; ++i) {
        writer.StartObject();
        PutString(writer, "name", SpecName(i));
        PutString(writer, "uri", SpecUriView(i, uri_buf));
        if (HasSpecChecksum(i)) {
            PutString(writer, "checksum", SpecChecksum(i));
        }
        writer.EndObject();
    }
    writer.EndArray();
    WriteCacheKeyMeta(writer);
    if (!allocation_session_id().empty()) {
        PutString(writer, "allocation_session_id", allocation_session_id());
    }
    const std::shared_ptr<const KvMetaObjectUserData> user_data = object_user_data();
    if (user_data && user_data->userdata1) {
        writer.Key("userdata1");
        writer.Int64(*user_data->userdata1);
    }
    if (user_data && user_data->userdata2) {
        PutString(writer, "userdata2", *user_data->userdata2);
    }
}

bool CacheLocation::Equals(const CacheLocation &other, bool ignore_status) const noexcept {
    if (this == &other) {
        return true;
    }
    if ((!ignore_status && status_ != other.status_) || type_ != other.type_ || create_time_ != other.create_time_ ||
        spec_size() != other.spec_size()) {
        return false;
    }
    if (id_ != other.id_ && id() != other.id()) {
        return false;
    }
    if (cache_key_meta() != other.cache_key_meta() || allocation_session_id() != other.allocation_session_id()) {
        return false;
    }
    const std::shared_ptr<const KvMetaObjectUserData> u1 = object_user_data();
    const std::shared_ptr<const KvMetaObjectUserData> u2 = other.object_user_data();
    if (u1.get() != u2.get()) {
        const auto d1 = u1 ? u1->userdata1 : std::nullopt;
        const auto d2 = u2 ? u2->userdata1 : std::nullopt;
        const bool has_s1 = u1 && u1->userdata2.has_value();
        const bool has_s2 = u2 && u2->userdata2.has_value();
        if (d1 != d2 || has_s1 != has_s2 || (has_s1 && *u1->userdata2 != *u2->userdata2)) {
            return false;
        }
    }
    const size_t count = SpecCount();
    if (count != other.SpecCount()) {
        return false;
    }
    const bool lhs_has_checksums =
        extended_key_meta_.value && !extended_key_meta_.value->spec_checksums.offsets.empty();
    const bool rhs_has_checksums =
        other.extended_key_meta_.value && !other.extended_key_meta_.value->spec_checksums.offsets.empty();
    if (spec_storage_.get() == other.spec_storage_.get()) {
        if (!lhs_has_checksums && !rhs_has_checksums) {
            return true;
        }
        for (size_t i = 0; i < count; ++i) {
            if (SpecChecksum(i) != other.SpecChecksum(i)) {
                return false;
            }
        }
        return true;
    }
    std::string lhs_uri;
    std::string rhs_uri;
    for (size_t i = 0; i < count; ++i) {
        if (SpecNameId(i) != other.SpecNameId(i) && SpecName(i) != other.SpecName(i)) {
            return false;
        }
        if ((lhs_has_checksums || rhs_has_checksums) && SpecChecksum(i) != other.SpecChecksum(i)) {
            return false;
        }
        if (SpecUriView(i, lhs_uri) != other.SpecUriView(i, rhs_uri)) {
            return false;
        }
    }
    return true;
}

bool CacheLocation::FromRapidValue(const rapidjson::Value &rapid_value) {
    std::string id;
    ClearValidatedTotalSize();
    if (!rapid_value.IsObject() || !GetOrDefault(rapid_value, "id", id, std::string{}) ||
        !GetOrDefault(rapid_value, "type", type_, DataStorageType::DATA_STORAGE_TYPE_UNKNOWN)) {
        return false;
    }
    if (IsEventReportStorageType(type_)) {
        id_ = LocationIdInterner::Default().Intern(id, &id_is_interned_);
    } else {
        set_id(std::move(id));
    }
    size_t spec_size = 0;
    if (!GetOrDefault(rapid_value, "status", status_, CacheLocationStatus::CLS_NOT_FOUND) ||
        !GetOrDefault(rapid_value, "spec_size", spec_size, size_t{0}) ||
        !GetOrDefault(rapid_value, "create_time", create_time_, int64_t{0})) {
        return false;
    }
    const rapidjson::Value::ConstMemberIterator specs = rapid_value.FindMember("location_specs");
    if (specs != rapid_value.MemberEnd() && !specs->value.IsArray()) {
        return false;
    }
    const rapidjson::SizeType count = specs == rapid_value.MemberEnd() ? 0 : specs->value.Size();
    if (spec_size > kMaxStoredSpecSize && spec_size != count) {
        return false;
    }
    std::vector<LocationSpecEntry> entries(count);
    SpecChecksums checksums;
    for (rapidjson::SizeType i = 0; i < count; ++i) {
        std::string_view checksum;
        if (!ParseLocationSpec(specs->value[i], entries[i], checksum)) {
            return false;
        }
        checksums.Append(i, count, checksum);
    }
    std::shared_ptr<const LocationSpecStorage> storage = CreateLocationSpecStorage(std::move(entries));
    SetSpecChecksums(std::move(checksums));
    spec_storage_ = std::move(storage);
    set_spec_size(spec_size);
    KvMetaObjectUserData user_data;
    const rapidjson::Value::ConstMemberIterator first = rapid_value.FindMember("userdata1");
    if (first != rapid_value.MemberEnd()) {
        if (!first->value.IsInt()) {
            return false;
        }
        user_data.userdata1 = first->value.GetInt();
    }
    const rapidjson::Value::ConstMemberIterator second = rapid_value.FindMember("userdata2");
    if (second != rapid_value.MemberEnd()) {
        if (!second->value.IsString() || second->value.GetStringLength() > kKvMetaMaxObjectUserData2Bytes) {
            return false;
        }
        user_data.userdata2.emplace(second->value.GetString(), second->value.GetStringLength());
    }
    set_object_user_data(user_data.empty() ? nullptr
                                           : std::make_shared<const KvMetaObjectUserData>(std::move(user_data)));
    const auto session = rapid_value.FindMember("allocation_session_id");
    if (session == rapid_value.MemberEnd()) {
        set_allocation_session_id({});
    } else if (!session->value.IsString() ||
               !set_allocation_session_id({session->value.GetString(), session->value.GetStringLength()})) {
        return false;
    }
    return ParseCacheKeyMeta(rapid_value);
}

std::string CacheLocation::ToJsonString() const noexcept {
    // Reuse the JSON scratch space across blocks, but release unusually large buffers.
    thread_local rapidjson::StringBuffer buffer;
    thread_local rapidjson::Writer<rapidjson::StringBuffer> writer(buffer);
    buffer.Clear();
    writer.Reset(buffer);
    writer.StartObject();
    ToRapidWriter(writer);
    writer.EndObject();
    std::string json(buffer.GetString(), buffer.GetSize());
    if (json.size() > 64 * 1024) {
        buffer.Clear();
        buffer.ShrinkToFit();
    }
    return json;
}

bool CacheLocation::FromJsonString(const std::string &str) {
    rapidjson::Document doc;
    return Parse(doc, str) && FromRapidValue(doc);
}

LocationIdInterner &LocationIdInterner::Default() {
    static LocationIdInterner *const interner = new LocationIdInterner;
    return *interner;
}

InternedLocationId LocationIdInterner::Intern(const std::string &id, bool *retained) {
    constexpr size_t kMaxIdsPerShard = 65536 / kShardCount;
    constexpr size_t kMaxInternedIdBytes = 512;
    constexpr size_t kSweepInterval = 64;
    if (retained) {
        *retained = false;
    }
    if (id.size() > kMaxInternedIdBytes) {
        return std::make_shared<const std::string>(id);
    }
    Shard &shard = shards_[std::hash<std::string>{}(id) & (kShardCount - 1)];
    Ids &ids = shard.ids;
    {
        std::shared_lock lock(shard.mutex);
        const Ids::const_iterator found = ids.find(id);
        if (found != ids.end()) {
            if (InternedLocationId live = found->second.lock()) {
                if (retained) {
                    *retained = true;
                }
                return live;
            }
        }
    }
    std::unique_lock lock(shard.mutex);
    const Ids::iterator found = ids.find(id);
    if (found != ids.end()) {
        if (InternedLocationId live = found->second.lock()) {
            if (retained) {
                *retained = true;
            }
            return live;
        }
        ids.erase(found);
    }
    if (ids.size() >= kMaxIdsPerShard && shard.full_misses == 0) {
        for (Ids::iterator it = ids.begin(); it != ids.end();) {
            if (it->second.expired()) {
                it = ids.erase(it);
            } else {
                ++it;
            }
        }
    }
    InternedLocationId shared = std::make_shared<const std::string>(id);
    if (ids.size() < kMaxIdsPerShard) {
        ids.emplace(id, shared);
        if (retained) {
            *retained = true;
        }
    } else if (++shard.full_misses == kSweepInterval) {
        shard.full_misses = 0;
    }
    return shared;
}

CacheLocation::CacheLocation(DataStorageType type, size_t spec_size, const std::vector<LocationSpec> &location_specs)
    : type_(type) {
    set_location_specs(std::vector<LocationSpec>(location_specs));
    set_spec_size(spec_size);
}

CacheLocation::CacheLocation(const std::string &id,
                             CacheLocationStatus status,
                             DataStorageType type,
                             size_t spec_size,
                             const std::vector<LocationSpec> &location_specs)
    : CacheLocation(type, spec_size, location_specs) {
    set_id(id);
    set_status(status);
}

} // namespace kv_cache_manager
