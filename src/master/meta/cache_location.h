#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "src/master/common/error_code.h"
#include "src/master/common/jsonizable.h"
#include "src/master/common/kv_meta_constants.h"
#include "src/master/data_storage/common_define.h"

namespace kv_cache_manager {

// A request may report the same stable location id for tens of thousands of
// block keys. CacheLocation can borrow shared ownership of one canonical
// string so immutable location copies do not allocate/copy that id again.
using InternedLocationId = std::shared_ptr<const std::string>;
using SharedLocationSpecName = std::shared_ptr<const std::string>;

// A bounded per-backend dictionary for locations reconstructed from Redis.
// Live entries share their id; weak references and the entry limit avoid
// retaining every distinct id for the backend's lifetime.
class LocationIdInterner {
public:
    InternedLocationId Intern(const std::string &id, bool *retained = nullptr);

private:
    static constexpr size_t kShardCount = 16;
    static constexpr size_t kMaxIdsPerShard = 65536 / kShardCount;
    struct Shard {
        std::mutex mutex;
        std::unordered_map<std::string, std::weak_ptr<const std::string>> ids;
    };
    std::array<Shard, kShardCount> shards_;
};

class LocationSpecNameInterner {
public:
    SharedLocationSpecName Intern(const std::string &name);

private:
    static constexpr size_t kMaxEntries = 65536;
    std::shared_mutex mutex_;
    std::unordered_map<std::string, std::weak_ptr<const std::string>> names_;
};

class LocationSpec : public Jsonizable {
public:
    LocationSpec();

    LocationSpec(const std::string &name, const std::string &uri)
        : name_(std::make_shared<const std::string>(name)), uri_(uri) {}
    LocationSpec(SharedLocationSpecName name, std::string uri) : name_(std::move(name)), uri_(std::move(uri)) {}

    LocationSpec(const LocationSpec &other);
    LocationSpec &operator=(const LocationSpec &other);
    LocationSpec(LocationSpec &&other) noexcept;
    LocationSpec &operator=(LocationSpec &&other) noexcept;

    ~LocationSpec() override;

    void ToRapidWriter(rapidjson::Writer<rapidjson::StringBuffer> &writer) const noexcept override {
        Put(writer, "name", name());
        Put(writer, "uri", uri_);
        if (has_checksum()) {
            const auto value = checksum();
            writer.Key("checksum");
            writer.String(value.data(), value.size());
        }
    }

    bool FromRapidValue(const rapidjson::Value &rapid_value) override {
        std::string name;
        KVCM_JSON_GET_DEFAULT_MACRO(rapid_value, "name", name, std::string(""));
        set_name(std::move(name));
        KVCM_JSON_GET_DEFAULT_MACRO(rapid_value, "uri", uri_, std::string(""));
        return ParseChecksum(rapid_value);
    }

    bool FromRapidValueInterned(const rapidjson::Value &rapid_value, LocationSpecNameInterner &interner);

    void set_name(const std::string &name) { name_ = std::make_shared<const std::string>(name); }
    void set_name(std::string &&name) { name_ = std::make_shared<const std::string>(std::move(name)); }
    void set_name(SharedLocationSpecName name) noexcept { name_ = std::move(name); }
    void set_name_view(std::string_view name) { set_name(std::string(name)); }
    void set_uri(const std::string &uri) { uri_ = uri; }
    void set_uri(std::string &&uri) noexcept { uri_ = std::move(uri); }
    void set_checksum(std::string_view checksum);
    void clear_checksum() noexcept {
        checksum_.reset();
        checksum_size_ = 0;
    }

    inline const std::string &name() const { return *name_; }
    inline const SharedLocationSpecName &name_handle() const { return name_; }
    inline const std::string &uri() const { return uri_; }
    // The view remains valid until this spec is modified or destroyed.
    [[nodiscard]] std::string_view checksum() const noexcept {
        return checksum_ ? std::string_view(checksum_.get(), checksum_size_) : std::string_view("");
    }
    [[nodiscard]] bool has_checksum() const noexcept { return checksum_ != nullptr; }

private:
    bool ParseChecksum(const rapidjson::Value &rapid_value) {
        clear_checksum();
        const auto it = rapid_value.FindMember("checksum");
        if (it != rapid_value.MemberEnd()) {
            if (!it->value.IsString()) {
                return false;
            }
            set_checksum(std::string_view(it->value.GetString(), it->value.GetStringLength()));
        }
        return true;
    }

    SharedLocationSpecName name_; // 对应LocationSpecInfo中的name
    std::string uri_;  // URI
    // A spec is an independently stored TP/PP/attention payload, so its
    // checksum cannot be shared by the enclosing CacheLocation.
    // Empty input is normalized to absent and never allocates a buffer.
    // Keep the length so embedded NUL bytes survive copies and serialization.
    std::unique_ptr<char[]> checksum_;
    size_t checksum_size_ = 0;
};

enum CacheLocationStatus : int32_t {
    CLS_NOT_FOUND = 0,
    CLS_NEW = 1,
    CLS_WRITING = 2,
    CLS_SERVING = 3,
    CLS_DELETING = 4,
};

using BlockMaskVector = std::vector<bool>;
using BlockMaskOffset = size_t;

using BlockMask = std::variant<BlockMaskVector, BlockMaskOffset>;
bool IsIndexInMaskRange(const BlockMask &mask, size_t index);
bool IsBlockMaskValid(const BlockMask &mask, size_t size);
inline void
PutBlockMask(rapidjson::Writer<rapidjson::StringBuffer> &writer, const std::string &key, BlockMask block_mask) {
    if (std::holds_alternative<BlockMaskVector>(block_mask)) {
        const auto &mask_vector = std::get<BlockMaskVector>(block_mask);
        writer.Key(key.c_str(), key.size(), false);
        writer.StartArray();
        for (const auto &val : mask_vector) {
            writer.Bool(val);
        }
        writer.EndArray();
    } else if (std::holds_alternative<BlockMaskOffset>(block_mask)) {
        const auto &mask_offset = std::get<BlockMaskOffset>(block_mask);
        writer.Key(key.c_str(), key.size(), false);
        writer.Int64(mask_offset);
    }
}
class CacheLocation : public Jsonizable {
public:
    static constexpr size_t kMaxCacheKeyMetaBytes = 256;
    CacheLocation();
    CacheLocation(const CacheLocation &other) = default;
    CacheLocation &operator=(const CacheLocation &) = default;
    CacheLocation(CacheLocation &&) noexcept = default;
    CacheLocation &operator=(CacheLocation &&) noexcept = default;
    CacheLocation(DataStorageType type, size_t spec_size, const std::vector<LocationSpec> &location_specs);
    CacheLocation(const std::string &id,
                  CacheLocationStatus status,
                  DataStorageType type,
                  size_t spec_size,
                  const std::vector<LocationSpec> &location_specs);
    ~CacheLocation() override;

    static std::string CacheLocationStatusToString(CacheLocationStatus status) {
        switch (status) {
        case CLS_NOT_FOUND:
            return "CLS_NOT_FOUND";
        case CLS_NEW:
            return "CLS_NEW";
        case CLS_WRITING:
            return "CLS_WRITING";
        case CLS_SERVING:
            return "CLS_SERVING";
        case CLS_DELETING:
            return "CLS_DELETING";
        default:
            return "CLS_INVALID";
        }
    }

    void ToRapidWriter(rapidjson::Writer<rapidjson::StringBuffer> &writer) const noexcept override {
        Put(writer, "id", id());
        Put(writer, "status", status_);
        Put(writer, "type", type_);
        Put(writer, "spec_size", spec_size());
        Put(writer, "create_time", create_time_);
        Put(writer, "location_specs", location_specs_);
        WriteCacheKeyMeta(writer);
        const auto &user_data = object_user_data();
        if (user_data && user_data->userdata1) {
            Put(writer, "userdata1", *user_data->userdata1);
        }
        if (user_data && user_data->userdata2) {
            Put(writer, "userdata2", *user_data->userdata2);
        }
    }

    bool FromRapidValue(const rapidjson::Value &rapid_value) override {
        return FromRapidValueImpl(rapid_value, nullptr);
    }

    bool FromJsonStringInterned(const std::string &json,
                                LocationIdInterner &id_interner,
                                LocationSpecNameInterner *name_interner = nullptr);
    void set_status(CacheLocationStatus status) { status_ = status; }
    void set_type(DataStorageType type) { type_ = type; }
    void set_id(const std::string &id) {
        id_ = std::make_shared<const std::string>(id);
        id_is_interned_ = false;
    }
    void set_id(std::string &&id) {
        id_ = std::make_shared<const std::string>(std::move(id));
        id_is_interned_ = false;
    }
    void set_id(InternedLocationId id, bool is_interned = true) noexcept {
        id_ = std::move(id);
        id_is_interned_ = is_interned;
    }
    void set_spec_size(size_t spec_size) {
        spec_size_overflow_ = spec_size > kMaxStoredSpecSize;
        const uint64_t stored = std::min(spec_size, static_cast<size_t>(kMaxStoredSpecSize));
        packed_sizes_ = (packed_sizes_ & kValidatedTotalSizeMask) | (stored << kSpecSizeShift);
    }
    void set_create_time(int64_t create_time) { create_time_ = create_time; }
    void set_cache_key_meta(std::string_view value);
    [[nodiscard]] std::string_view cache_key_meta() const {
        if (inline_key_meta_ != '\0') {
            return {&inline_key_meta_, 1};
        }
        return extended_key_meta_.value ? std::string_view(extended_key_meta_.value->key_meta) : std::string_view("");
    }
    void push_location_spec(LocationSpec &&location_spec) {
        ClearValidatedTotalSize();
        location_specs_.push_back(std::move(location_spec));
    }
    void set_location_specs(std::vector<LocationSpec> &&location_specs) {
        ClearValidatedTotalSize();
        location_specs_ = std::move(location_specs);
    }
    void set_validated_total_size(std::uint64_t size) noexcept {
        // Large locations are still valid; they simply use the existing URI
        // parse path instead of a lossy cached 48-bit aggregate.
        packed_sizes_ = (packed_sizes_ & ~kValidatedTotalSizeMask) |
                        (size < kUnknownValidatedTotalSize ? size : kUnknownValidatedTotalSize);
    }
    [[nodiscard]] bool GetValidatedTotalSize(std::uint64_t &size) const noexcept {
        if ((packed_sizes_ & kValidatedTotalSizeMask) == kUnknownValidatedTotalSize) {
            return false;
        }
        size = packed_sizes_ & kValidatedTotalSizeMask;
        return true;
    }
    [[nodiscard]] bool HasValidatedLocationSpecs() const noexcept {
        return (packed_sizes_ & kValidatedTotalSizeMask) != kUnknownValidatedTotalSize;
    }
    bool set_location_spec_checksum(std::string_view location_spec_name, std::string_view checksum) {
        const auto it = std::find_if(location_specs_.begin(),
                                     location_specs_.end(),
                                     [location_spec_name](const auto &s) { return s.name() == location_spec_name; });
        if (it == location_specs_.end()) {
            return false;
        }
        it->set_checksum(checksum);
        return true;
    }

    void set_object_user_data(std::shared_ptr<const KvMetaObjectUserData> value) {
        if (value) {
            extended_key_meta_.Ensure().user_data = std::move(value);
        } else if (extended_key_meta_.value) {
            extended_key_meta_.value->user_data.reset();
            extended_key_meta_.DropIfEmpty();
        }
    }
    [[nodiscard]] std::shared_ptr<const KvMetaObjectUserData> object_user_data() const noexcept {
        return extended_key_meta_.value ? extended_key_meta_.value->user_data : nullptr;
    }
    [[nodiscard]] const std::vector<LocationSpec> &location_specs() const { return location_specs_; }
    [[nodiscard]] std::vector<LocationSpec> &mutable_location_specs() {
        ClearValidatedTotalSize();
        return location_specs_;
    }
    [[nodiscard]] const std::string &id() const {
        if (id_) {
            return *id_;
        }
        static const std::string empty;
        return empty;
    }
    [[nodiscard]] CacheLocationStatus status() const { return status_; }
    [[nodiscard]] DataStorageType type() const { return type_; }
    [[nodiscard]] size_t spec_size() const {
        return spec_size_overflow_ ? location_specs_.size() : packed_sizes_ >> kSpecSizeShift;
    }
    [[nodiscard]] int64_t create_time() const { return create_time_; }
    [[nodiscard]] size_t EstimateMemUsage() const {
        // Shared ID/name ownership can change after insertion; charge their
        // text per item so LRU accounting stays stable.
        size_t usage = sizeof(CacheLocation);
        if (extended_key_meta_.value) {
            usage += sizeof(ExtendedKeyMeta::Payload) + EstimateStringPayloadCharge(extended_key_meta_.value->key_meta);
        }
        if (id_) {
            usage += id_is_interned_ ? id_->size()
                                     : sizeof(std::string) + sizeof(void *) * 2 + EstimateStringPayloadCharge(*id_);
        }
        usage += location_specs_.capacity() * sizeof(LocationSpec);
        for (const auto &spec : location_specs_) {
            usage += spec.name().size() + EstimateStringPayloadCharge(spec.uri());
            if (spec.has_checksum()) {
                usage += spec.checksum().size() + 1;
            }
        }
        if (const auto &user_data = object_user_data()) {
            usage += sizeof(KvMetaObjectUserData) + 2 * sizeof(void *);
            if (user_data->userdata2) {
                usage += EstimateStringPayloadCharge(*user_data->userdata2);
            }
        }
        return usage;
    }

private:
    void WriteCacheKeyMeta(rapidjson::Writer<rapidjson::StringBuffer> &writer) const;
    bool ParseCacheKeyMeta(const rapidjson::Value &value);

    // One-byte nonzero producer tags fit in the existing tail padding. Other
    // opaque values have independent ownership when a location is copied.
    struct ExtendedKeyMeta {
        struct Payload {
            std::string key_meta;
            std::shared_ptr<const KvMetaObjectUserData> user_data;
        };
        std::unique_ptr<Payload> value;
        Payload &Ensure() {
            if (!value) {
                value = std::make_unique<Payload>();
            }
            return *value;
        }
        void DropIfEmpty() {
            if (value && value->key_meta.empty() && !value->user_data) {
                value.reset();
            }
        }
        ExtendedKeyMeta() = default;
        ExtendedKeyMeta(const ExtendedKeyMeta &other) {
            if (other.value) {
                value = std::make_unique<Payload>(*other.value);
            }
        }
        ExtendedKeyMeta &operator=(const ExtendedKeyMeta &other) {
            value = other.value ? std::make_unique<Payload>(*other.value) : nullptr;
            return *this;
        }
        ExtendedKeyMeta(ExtendedKeyMeta &&) noexcept = default;
        ExtendedKeyMeta &operator=(ExtendedKeyMeta &&) noexcept = default;
    };

    static size_t EstimateStringPayloadCharge(const std::string &value) noexcept {
        static const size_t inline_capacity = std::string().capacity();
        // Preserve the existing small-string charge; count allocated capacity for heap-backed strings.
        return value.capacity() > inline_capacity ? value.capacity() + 1 : value.size();
    }

    bool FromRapidValueImpl(const rapidjson::Value &rapid_value,
                            LocationIdInterner *interner,
                            LocationSpecNameInterner *name_interner = nullptr) {
        std::string id;
        ClearValidatedTotalSize();
        KVCM_JSON_GET_DEFAULT_MACRO(rapid_value, "id", id, std::string(""));
        KVCM_JSON_GET_DEFAULT_MACRO(rapid_value, "type", type_, DataStorageType::DATA_STORAGE_TYPE_UNKNOWN);
        id_is_interned_ = false;
        id_ = interner && IsEventReportStorageType(type_) ? interner->Intern(id, &id_is_interned_)
                                                         : std::make_shared<const std::string>(std::move(id));
        KVCM_JSON_GET_DEFAULT_MACRO(rapid_value, "status", status_, CacheLocationStatus::CLS_NOT_FOUND);
        size_t spec_size = 0;
        KVCM_JSON_GET_DEFAULT_MACRO(rapid_value, "spec_size", spec_size, size_t{0});
        KVCM_JSON_GET_DEFAULT_MACRO(rapid_value, "create_time", create_time_, int64_t{0});
        if (name_interner) {
            const auto specs = rapid_value.FindMember("location_specs");
            location_specs_.clear();
            if (specs != rapid_value.MemberEnd()) {
                if (!specs->value.IsArray()) {
                    return false;
                }
                location_specs_.reserve(specs->value.Size());
                for (const auto &value : specs->value.GetArray()) {
                    LocationSpec spec;
                    if (!spec.FromRapidValueInterned(value, *name_interner)) {
                        return false;
                    }
                    location_specs_.push_back(std::move(spec));
                }
            }
        } else {
            KVCM_JSON_GET_MACRO(rapid_value, "location_specs", location_specs_);
        }
        if (spec_size > kMaxStoredSpecSize && spec_size != location_specs_.size()) {
            return false;
        }
        set_spec_size(spec_size);
        KvMetaObjectUserData user_data;
        const auto first = rapid_value.FindMember("userdata1");
        if (first != rapid_value.MemberEnd()) {
            if (!first->value.IsInt()) {
                return false;
            }
            user_data.userdata1 = first->value.GetInt();
        }
        const auto second = rapid_value.FindMember("userdata2");
        if (second != rapid_value.MemberEnd()) {
            if (!second->value.IsString() || second->value.GetStringLength() > kKvMetaMaxObjectUserData2Bytes) {
                return false;
            }
            user_data.userdata2.emplace(second->value.GetString(), second->value.GetStringLength());
        }
        set_object_user_data(user_data.empty() ? nullptr : std::make_shared<const KvMetaObjectUserData>(std::move(user_data)));
        return ParseCacheKeyMeta(rapid_value);
    }

    static constexpr uint64_t kSpecSizeShift = 48;
    static constexpr uint64_t kValidatedTotalSizeMask = (uint64_t{1} << kSpecSizeShift) - 1;
    static constexpr uint64_t kUnknownValidatedTotalSize = kValidatedTotalSizeMask;
    static constexpr uint64_t kMaxStoredSpecSize = std::numeric_limits<uint16_t>::max();
    void ClearValidatedTotalSize() { packed_sizes_ |= kValidatedTotalSizeMask; }

    InternedLocationId id_;
    int64_t create_time_ = 0;
    std::vector<LocationSpec> location_specs_;
    // Pure-local ReportEvent has already validated every URI and summed its
    // sizes. Keep that proof and aggregate with the 16-bit spec count so the
    // writer and query paths can skip repeated structural URI parsing. Every
    // specs mutator clears it; merge/delete code may restore it only when all
    // retained specs are also proven valid. It is intentionally not
    // serialized, so recovered values fail closed and validate again.
    uint64_t packed_sizes_ = kUnknownValidatedTotalSize;
    ExtendedKeyMeta extended_key_meta_;
    CacheLocationStatus status_ = CacheLocationStatus::CLS_NEW;
    DataStorageType type_ = DataStorageType::DATA_STORAGE_TYPE_UNKNOWN;
    bool id_is_interned_ = false;
    bool spec_size_overflow_ = false;
    char inline_key_meta_ = '\0';
};

using CacheLocationConstPtr = std::shared_ptr<const CacheLocation>;
using CacheLocationVector = std::vector<CacheLocationConstPtr>;
using CacheLocationMap = std::unordered_map<std::string, CacheLocationConstPtr>;
using CacheLocationMapVector = std::vector<CacheLocationMap>;

// Query fields borrow strings from sources retained by the compact batch.
class CacheLocationReadView {
public:
    CacheLocationReadView(const CacheLocation &location) : source_(std::cref(location)) {}
    CacheLocationReadView(const CacheLocationConstPtr &location) {
        if (location) {
            source_ = std::cref(*location);
        }
    }
    CacheLocationReadView(const std::string &id,
                          const std::string &name,
                          const std::string &uri,
                          DataStorageType type,
                          int64_t create_time)
        : source_(SimpleFields{std::cref(id), std::cref(name), std::cref(uri), type, create_time}) {}

    explicit operator bool() const { return source_.index() != 0; }
    const CacheLocation &OriginalLocation() const { return std::get<1>(source_).get(); }
    const std::string &id() const { return IsSimple() ? std::get<2>(source_).id.get() : OriginalLocation().id(); }
    DataStorageType type() const { return IsSimple() ? std::get<2>(source_).type : OriginalLocation().type(); }
    CacheLocationStatus status() const { return IsSimple() ? CLS_SERVING : OriginalLocation().status(); }
    int64_t create_time() const {
        return IsSimple() ? std::get<2>(source_).create_time : OriginalLocation().create_time();
    }
    bool GetValidatedTotalSize(uint64_t &size) const {
        return !IsSimple() && OriginalLocation().GetValidatedTotalSize(size);
    }
    std::string_view cache_key_meta() const {
        return IsSimple() ? std::string_view{} : OriginalLocation().cache_key_meta();
    }
    size_t SpecSize() const { return IsSimple() ? 1 : OriginalLocation().spec_size(); }
    size_t SpecCount() const { return IsSimple() ? 1 : OriginalLocation().location_specs().size(); }
    bool HasSpecName(size_t index) const {
        return IsSimple() || static_cast<bool>(OriginalLocation().location_specs()[index].name_handle());
    }
    const std::string &SpecName(size_t index) const {
        return IsSimple() ? std::get<2>(source_).name.get() : OriginalLocation().location_specs()[index].name();
    }
    const std::string &SpecUri(size_t index) const {
        return IsSimple() ? std::get<2>(source_).uri.get() : OriginalLocation().location_specs()[index].uri();
    }
    std::string_view SpecChecksum(size_t index) const {
        return IsSimple() ? std::string_view{} : OriginalLocation().location_specs()[index].checksum();
    }
    bool HasValidatedLocationSpecs() const { return !IsSimple() && OriginalLocation().HasValidatedLocationSpecs(); }

private:
    struct SimpleFields {
        std::reference_wrapper<const std::string> id;
        std::reference_wrapper<const std::string> name;
        std::reference_wrapper<const std::string> uri;
        DataStorageType type;
        int64_t create_time;
    };
    bool IsSimple() const { return source_.index() == 2; }
    std::variant<std::monostate, std::reference_wrapper<const CacheLocation>, SimpleFields> source_;
};

// Compact positional representation for large all-location reads. Keeping one
// vector object per key is disproportionately expensive for GetHostCacheState:
// a million-key request otherwise constructs a million small vectors and, for
// the common one-location case, performs a million heap allocations. Offsets
// keep the same positional contract while all shared_ptr values live in one
// contiguous allocation per backend chunk.
class CacheLocationValueView {
public:
    using const_iterator = CacheLocationVector::const_iterator;

    CacheLocationValueView() = default;
    CacheLocationValueView(const_iterator begin, const_iterator end) : begin_(begin), end_(end) {}

    [[nodiscard]] const_iterator begin() const { return begin_; }
    [[nodiscard]] const_iterator end() const { return end_; }
    [[nodiscard]] bool empty() const { return begin_ == end_; }
    [[nodiscard]] size_t size() const { return static_cast<size_t>(end_ - begin_); }

private:
    const_iterator begin_{};
    const_iterator end_{};
};

struct CompactLocationsPerKey {
    CompactLocationsPerKey() = default;
    explicit CompactLocationsPerKey(bool read_views) : read_views_requested_(read_views) {}

    class ReadViewRange {
    public:
        class Iterator {
        public:
            Iterator(const CompactLocationsPerKey &batch, size_t index) : batch_(batch), index_(index) {}
            CacheLocationReadView operator*() const { return batch_.ReadViewAt(index_); }
            Iterator &operator++() {
                ++index_;
                return *this;
            }
            bool operator!=(const Iterator &other) const { return index_ != other.index_; }

        private:
            const CompactLocationsPerKey &batch_;
            size_t index_;
        };
        ReadViewRange(const CompactLocationsPerKey &batch, size_t begin, size_t end)
            : batch_(batch), begin_(begin), end_(end) {}
        Iterator begin() const { return Iterator(batch_, begin_); }
        Iterator end() const { return Iterator(batch_, end_); }
        bool empty() const { return begin_ == end_; }
        size_t size() const { return end_ - begin_; }

    private:
        const CompactLocationsPerKey &batch_;
        size_t begin_;
        size_t end_;
    };

    std::vector<size_t> offsets{0};
    CacheLocationVector values;

    void Clear(size_t key_capacity = 0, size_t location_capacity = 0) {
        offsets.clear();
        offsets.reserve(key_capacity + 1);
        offsets.push_back(0);
        values.clear();
        values.reserve(location_capacity);
        read_views_.clear();
        read_owners_.clear();
        if (read_views_requested_) {
            read_views_.reserve(location_capacity);
            read_owners_.reserve(key_capacity + 1);
        }
    }

    bool ReadViewsRequested() const { return read_views_requested_; }
    void HoldReadOwner(std::shared_ptr<const void> owner) { read_owners_.push_back(std::move(owner)); }
    void AppendReadView(CacheLocationReadView view) { read_views_.push_back(std::move(view)); }
    ReadViewRange ReadViews(size_t index) const { return ReadViewRange(*this, offsets[index], offsets[index + 1]); }

    [[nodiscard]] size_t size() const { return offsets.empty() ? 0 : offsets.size() - 1; }
    [[nodiscard]] bool empty() const { return size() == 0; }
    [[nodiscard]] bool IsValid(size_t expected_key_count) const {
        if (offsets.size() != expected_key_count + 1 || offsets.empty() || offsets.front() != 0 ||
            offsets.back() != ValueCount() || (!read_owners_.empty() && !values.empty())) {
            return false;
        }
        for (size_t i = 1; i < offsets.size(); ++i) {
            if (offsets[i] < offsets[i - 1]) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] CacheLocationValueView operator[](size_t index) const {
        return CacheLocationValueView(values.begin() + static_cast<ptrdiff_t>(offsets[index]),
                                      values.begin() + static_cast<ptrdiff_t>(offsets[index + 1]));
    }

    void FinishKey() { offsets.push_back(ValueCount()); }
    void AppendBatch(CompactLocationsPerKey &&batch) {
        const size_t base = ValueCount();
        values.insert(
            values.end(), std::make_move_iterator(batch.values.begin()), std::make_move_iterator(batch.values.end()));
        read_views_.insert(read_views_.end(),
                           std::make_move_iterator(batch.read_views_.begin()),
                           std::make_move_iterator(batch.read_views_.end()));
        read_owners_.insert(read_owners_.end(),
                            std::make_move_iterator(batch.read_owners_.begin()),
                            std::make_move_iterator(batch.read_owners_.end()));
        for (size_t i = 1; i < batch.offsets.size(); ++i) {
            offsets.push_back(base + batch.offsets[i]);
        }
    }

private:
    size_t ValueCount() const { return read_owners_.empty() ? values.size() : read_views_.size(); }
    CacheLocationReadView ReadViewAt(size_t index) const {
        return read_owners_.empty() ? CacheLocationReadView(values[index]) : read_views_[index];
    }
    bool read_views_requested_ = false;
    std::vector<CacheLocationReadView> read_views_;
    std::vector<std::shared_ptr<const void>> read_owners_;
};

} // namespace kv_cache_manager
