#include "kv_cache_manager/meta/cache_location.h"

#include <charconv>
#include <google/protobuf/stubs/strutil.h>
#include <stdexcept>
#include <type_traits>

#include "kv_cache_manager/common/logger.h"

namespace kv_cache_manager {
namespace {

constexpr std::string_view kPacePrefix = "pace://";
constexpr std::string_view kEventReportPrefix = "event_report://";

bool ConsumePrefix(std::string_view &input, std::string_view prefix) {
    if (input.substr(0, prefix.size()) != prefix) {
        return false;
    }
    input.remove_prefix(prefix.size());
    return true;
}

template <typename UInt>
bool ConsumeDecimal(std::string_view &input, UInt &value) {
    if (input.empty()) {
        return false;
    }
    const std::from_chars_result parsed = std::from_chars(input.data(), input.data() + input.size(), value);
    if (parsed.ec != std::errc{} || (input.front() == '0' && parsed.ptr != input.data() + 1)) {
        return false;
    }
    input.remove_prefix(parsed.ptr - input.data());
    return true;
}

void AppendDecimal(std::string &out, uint64_t value) {
    char buffer[std::numeric_limits<uint64_t>::digits10 + 1];
    const std::to_chars_result result = std::to_chars(buffer, buffer + sizeof(buffer), value);
    out.append(buffer, result.ptr);
}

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
            if (!value.IsUint64()) {
                return false;
            }
            out = static_cast<T>(value.GetUint64());
        } else {
            if (!value.IsInt64()) {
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

bool ParseLocationSpec(const rapidjson::Value &rapid_value, LocationSpec &spec) {
    std::string_view name;
    if (!rapid_value.IsObject() || !GetOrDefault(rapid_value, "name", name, std::string_view{})) {
        return false;
    }
    uint32_t name_id = 0;
    if (!SpecNameTable::Default().TryIntern(name, name_id)) {
        return false;
    }
    spec.set_name_id(name_id);
    std::string uri;
    if (!GetOrDefault(rapid_value, "uri", uri, std::string{})) {
        return false;
    }
    spec.set_uri(std::move(uri));
    std::string_view checksum;
    if (!GetOrDefault(rapid_value, "checksum", checksum, std::string_view{})) {
        spec.clear_checksum();
        return false;
    }
    spec.set_checksum(checksum);
    return true;
}

} // namespace

SpecNameTable &SpecNameTable::Default() {
    // Names must outlive even static objects holding LocationSpecs.
    static SpecNameTable *const table = new SpecNameTable;
    return *table;
}

StorageNameTable &StorageNameTable::Default() {
    static StorageNameTable *const table = new StorageNameTable;
    return *table;
}

template <typename Id, uint32_t MaxEntries>
bool BoundedNameTable<Id, MaxEntries>::TryIntern(std::string_view name, Id &out_id) {
    if (name.empty()) {
        out_id = 0;
        return true;
    }
    {
        std::shared_lock lock(mutex_);
        const typename std::unordered_map<std::string_view, Id>::const_iterator it = ids_.find(name);
        if (it != ids_.end()) {
            out_id = it->second;
            return true;
        }
    }
    std::unique_lock lock(mutex_);
    const typename std::unordered_map<std::string_view, Id>::const_iterator it = ids_.find(name);
    if (it != ids_.end()) {
        out_id = it->second;
        return true;
    }
    const uint32_t id = published_.load(std::memory_order_relaxed);
    if (id >= MaxEntries) {
        return false;
    }
    std::unique_ptr<Chunk> &chunk = chunks_[id / kChunkSize];
    if (!chunk) {
        chunk = std::make_unique<Chunk>();
    }
    std::string &stored = (*chunk)[id % kChunkSize];
    stored.assign(name);
    ids_.emplace(stored, static_cast<Id>(id));
    published_.store(id + 1, std::memory_order_release);
    out_id = static_cast<Id>(id);
    return true;
}

template class BoundedNameTable<uint32_t, 1 << 20>;
template class BoundedNameTable<uint16_t, 1 << 16>;

uint32_t SpecNameTable::Intern(std::string_view name) {
    uint32_t id = 0;
    if (!TryIntern(name, id)) {
        throw std::length_error("spec name table capacity exceeded");
    }
    return id;
}

EventReportUriInterner &EventReportUriInterner::Default() {
    static EventReportUriInterner interner;
    return interner;
}

std::shared_ptr<const EventReportSpecEntry> EventReportUriInterner::Intern(uint32_t name_id, std::string uri) {
    if (uri.size() > kMaxInternedUriBytes) {
        return std::make_shared<const EventReportSpecEntry>(EventReportSpecEntry{name_id, std::move(uri), false});
    }
    // A short URI may still carry an oversized caller buffer.
    Key key(name_id, uri.capacity() > kMaxInternedUriBytes ? std::string(uri) : std::move(uri));
    Shard &shard = shards_[KeyHash{}(key) & (kShardCount - 1)];
    std::lock_guard lock(shard.mutex);
    Entries &entries = shard.entries;
    const Entries::iterator found = entries.find(key);
    if (found != entries.end()) {
        if (std::shared_ptr<const EventReportSpecEntry> live = found->second.lock()) {
            return live;
        }
        entries.erase(found);
    }
    if (entries.size() >= kMaxEntriesPerShard && ++shard.full_misses == kSweepInterval) {
        shard.full_misses = 0;
        for (Entries::iterator it = entries.begin(); it != entries.end();) {
            if (it->second.expired()) {
                it = entries.erase(it);
            } else {
                ++it;
            }
        }
    }
    if (entries.size() >= kMaxEntriesPerShard) {
        return std::make_shared<const EventReportSpecEntry>(
            EventReportSpecEntry{name_id, std::move(key.second), false});
    }
    std::shared_ptr<const EventReportSpecEntry> entry =
        std::make_shared<const EventReportSpecEntry>(EventReportSpecEntry{name_id, key.second, true});
    entries.emplace(std::move(key), entry);
    return entry;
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

bool CacheLocation::PaceSpecEntry::Parse(std::string_view uri) {
    if (!ConsumePrefix(uri, kPacePrefix)) {
        return false;
    }
    const size_t slash = uri.find_first_of("/?@:");
    if (slash == 0 || slash == std::string_view::npos || uri[slash] != '/') {
        return false;
    }
    const std::string_view host = uri.substr(0, slash);
    uri.remove_prefix(slash + 1);
    if (!ConsumeDecimal(uri, offset) || !ConsumePrefix(uri, "?")) {
        return false;
    }
    media_type = 0;
    if (ConsumePrefix(uri, "media_type=") &&
        (!ConsumeDecimal(uri, media_type) || media_type == 0 || !ConsumePrefix(uri, "&"))) {
        return false;
    }
    if (!ConsumePrefix(uri, "node_id=") || !ConsumeDecimal(uri, node_id) || !ConsumePrefix(uri, "&")) {
        return false;
    }
    range_id = 0;
    if (ConsumePrefix(uri, "range_id=") &&
        (!ConsumeDecimal(uri, range_id) || range_id == 0 || !ConsumePrefix(uri, "&"))) {
        return false;
    }
    return ConsumePrefix(uri, "size=") && ConsumeDecimal(uri, size) && uri.empty() &&
           StorageNameTable::Default().TryIntern(host, storage_id);
}

void CacheLocation::PaceSpecBlock::AppendUri(size_t index, std::string &out) const {
    const PaceSpecEntry &entry = entries[index];
    const std::string &host = StorageNameTable::Default().Resolve(entry.storage_id);
    out.append(kPacePrefix);
    out.append(host);
    out.push_back('/');
    AppendDecimal(out, entry.offset);
    out.push_back('?');
    if (entry.media_type != 0) {
        out.append("media_type=");
        AppendDecimal(out, entry.media_type);
        out.push_back('&');
    }
    out.append("node_id=");
    AppendDecimal(out, entry.node_id);
    if (entry.range_id != 0) {
        out.append("&range_id=");
        AppendDecimal(out, entry.range_id);
    }
    out.append("&size=");
    AppendDecimal(out, entry.size);
}

CacheLocation::PaceSpecs CacheLocation::TryEncodePace(const LocationSpec *specs, size_t count) {
    if (count == 0 || count > std::numeric_limits<uint32_t>::max() ||
        specs[0].uri().compare(0, kPacePrefix.size(), kPacePrefix) != 0) {
        return nullptr;
    }
    auto entries = std::make_unique<PaceSpecEntry[]>(count);
    for (size_t i = 0; i < count; ++i) {
        if (!entries[i].Parse(specs[i].uri())) {
            return nullptr;
        }
        entries[i].name_id = specs[i].name_id();
    }
    return std::make_shared<const PaceSpecBlock>(PaceSpecBlock{static_cast<uint32_t>(count), std::move(entries)});
}

CacheLocation::EventReportSpec CacheLocation::TryEncodeEventReport(LocationSpec *specs, size_t count) {
    if (count != 1 || specs[0].uri().compare(0, kEventReportPrefix.size(), kEventReportPrefix) != 0) {
        return nullptr;
    }
    return EventReportUriInterner::Default().Intern(specs[0].name_id(), std::move(specs[0]).uri());
}

CacheLocation::SpecStorage CacheLocation::EncodeSpecs(LocationSpec *specs, size_t count) {
    if (count == 0) {
        return std::monostate{};
    }
    if (EventReportSpec event = TryEncodeEventReport(specs, count)) {
        return event;
    }
    if (PaceSpecs pace = TryEncodePace(specs, count)) {
        return pace;
    }
    auto block = std::make_shared<GenericSpecBlock>();
    block->entries.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        block->entries.push_back({specs[i].name_id(), std::move(specs[i]).uri()});
    }
    return block;
}

size_t CacheLocation::SpecCount() const noexcept {
    if (const PaceSpecs *pace = std::get_if<PaceSpecs>(&specs_)) {
        return *pace ? (*pace)->count : 0;
    }
    if (const EventReportSpec *event = std::get_if<EventReportSpec>(&specs_)) {
        return *event ? 1 : 0;
    }
    const GenericSpecs *generic = std::get_if<GenericSpecs>(&specs_);
    return generic && *generic ? (*generic)->entries.size() : 0;
}

uint32_t CacheLocation::SpecNameId(size_t index) const {
    if (const PaceSpecs *pace = std::get_if<PaceSpecs>(&specs_)) {
        return (*pace)->entries[index].name_id;
    }
    if (const EventReportSpec *event = std::get_if<EventReportSpec>(&specs_)) {
        return (*event)->name_id;
    }
    return std::get<GenericSpecs>(specs_)->entries[index].name_id;
}

LocationSpec CacheLocation::CopySpec(size_t index) const {
    LocationSpec spec(SpecNameId(index), SpecUriString(index));
    spec.set_checksum(SpecChecksum(index));
    return spec;
}

std::string_view CacheLocation::SpecUriView(size_t index, std::string &scratch) const {
    if (const EventReportSpec *event = std::get_if<EventReportSpec>(&specs_)) {
        return (*event)->uri;
    }
    if (const GenericSpecs *generic = std::get_if<GenericSpecs>(&specs_)) {
        return (*generic)->entries[index].uri;
    }
    scratch.clear();
    AppendSpecUri(index, scratch);
    return scratch;
}

void CacheLocation::AppendSpecUri(size_t index, std::string &out) const {
    if (const PaceSpecs *pace = std::get_if<PaceSpecs>(&specs_)) {
        (*pace)->AppendUri(index, out);
    } else if (const EventReportSpec *event = std::get_if<EventReportSpec>(&specs_)) {
        out.append((*event)->uri);
    } else {
        out.append(std::get<GenericSpecs>(specs_)->entries[index].uri);
    }
}

std::string CacheLocation::SpecUriString(size_t index) const {
    std::string uri;
    AppendSpecUri(index, uri);
    return uri;
}

size_t CacheLocation::EstimateSpecStorageUsage() const {
    constexpr size_t control_block = sizeof(void *) * 2;
    if (!HasSpecs()) {
        return 0;
    }
    if (const PaceSpecs *pace = std::get_if<PaceSpecs>(&specs_)) {
        return sizeof(PaceSpecBlock) + control_block + (*pace)->count * sizeof(PaceSpecEntry);
    }
    if (const EventReportSpec *event = std::get_if<EventReportSpec>(&specs_)) {
        return (*event)->interned
                   ? 0
                   : sizeof(EventReportSpecEntry) + control_block + EstimateStringPayloadCharge((*event)->uri);
    }
    const std::vector<GenericSpecEntry> &entries = std::get<GenericSpecs>(specs_)->entries;
    size_t usage = sizeof(GenericSpecBlock) + control_block + entries.capacity() * sizeof(GenericSpecEntry);
    for (const GenericSpecEntry &entry : entries) {
        usage += EstimateStringPayloadCharge(entry.uri);
    }
    return usage;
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
    for (size_t i = 0; i < count; ++i) {
        checksums.Append(i, count, specs[i].checksum());
    }
    SpecStorage encoded = EncodeSpecs(specs, count);
    SetSpecChecksums(std::move(checksums));
    specs_ = std::move(encoded);
    ClearValidatedTotalSize();
}

void CacheLocation::set_location_specs(std::vector<LocationSpec> &&location_specs) {
    std::vector<LocationSpec> specs = std::move(location_specs);
    SetSpecs(specs.data(), specs.size());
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
        specs.push_back(CopySpec(i));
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
    copy.status_ = status_;
    copy.type_ = type_;
    copy.id_is_interned_ = id_is_interned_;
    copy.spec_size_overflow_ = spec_size_overflow_;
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
    const auto meta = cache_key_meta();
    if (!meta.empty()) {
        std::string encoded;
        google::protobuf::Base64Escape(google::protobuf::StringPiece(meta.data(), meta.size()), &encoded);
        PutString(writer, "cache_key_meta", encoded);
    }
}

bool CacheLocation::ParseCacheKeyMeta(const rapidjson::Value &value) {
    const auto member = value.FindMember("cache_key_meta");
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
    std::vector<LocationSpec> parsed_specs;
    if (specs != rapid_value.MemberEnd()) {
        parsed_specs.reserve(specs->value.Size());
        for (const rapidjson::Value &value : specs->value.GetArray()) {
            if (!ParseLocationSpec(value, parsed_specs.emplace_back())) {
                return false;
            }
        }
    }
    if (spec_size > kMaxStoredSpecSize && spec_size != parsed_specs.size()) {
        return false;
    }
    set_location_specs(std::move(parsed_specs));
    set_spec_size(spec_size);
    return ParseCacheKeyMeta(rapid_value);
}

std::string CacheLocation::ToJsonString() const noexcept {
    rapidjson::StringBuffer buffer;
    rapidjson::Writer<rapidjson::StringBuffer> writer(buffer);
    writer.StartObject();
    ToRapidWriter(writer);
    writer.EndObject();
    return buffer.GetString();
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
    if (retained) {
        *retained = false;
    }
    if (id.size() > kMaxInternedIdBytes) {
        return std::make_shared<const std::string>(id);
    }
    Shard &shard = shards_[std::hash<std::string>{}(id) & (kShardCount - 1)];
    std::lock_guard lock(shard.mutex);
    Ids &ids = shard.ids;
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
    if (ids.size() >= kMaxIdsPerShard && ++shard.full_misses == kSweepInterval) {
        shard.full_misses = 0;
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
