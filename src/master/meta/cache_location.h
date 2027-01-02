#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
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

#include "rapidjson/document.h"
#include "rapidjson/stringbuffer.h"
#include "rapidjson/writer.h"
#include "src/master/common/error_code.h"
#include "src/master/common/kv_meta_constants.h"
#include "src/master/data_storage/common_define.h"
#include "src/master/data_storage/location_spec_storage.h"

namespace kv_cache_manager {

// A request may report the same stable location id for tens of thousands of
// block keys. CacheLocation can borrow shared ownership of one canonical
// string so immutable location copies do not allocate/copy that id again.
using InternedLocationId = std::shared_ptr<const std::string>;

// Share live EventReport IDs across requests and metadata backends.
class LocationIdInterner {
public:
    static LocationIdInterner &Default();
    InternedLocationId Intern(const std::string &id, bool *retained);

private:
    LocationIdInterner() = default;

    static constexpr size_t kShardCount = 16;
    using Ids = std::unordered_map<std::string, std::weak_ptr<const std::string>>;
    struct Shard {
        std::shared_mutex mutex;
        Ids ids;
        size_t full_misses = 0;
    };
    std::array<Shard, kShardCount> shards_;
};

class SpecNameTable {
public:
    static constexpr size_t kMaxEventReportSpecNameBytes = 256;

    static SpecNameTable &Default();
    // ID 0 denotes the empty name. TryIntern returns false on exhaustion.
    bool TryFind(std::string_view name, uint32_t &out_id) const noexcept;
    bool TryIntern(std::string_view name, uint32_t &out_id);
    uint32_t Intern(std::string_view name);

    const std::string &Resolve(uint32_t id) const noexcept {
        // The published prefix is immutable, including the chunk pointers it uses.
        if (id >= published_.load(std::memory_order_acquire)) {
            id = 0;
        }
        return (*chunks_[id / kChunkSize])[id % kChunkSize];
    }

private:
    SpecNameTable() { chunks_[0] = std::make_unique<Chunk>(); }

    static constexpr uint32_t kChunkSize = 256;
    static constexpr uint32_t kMaxEntries = 1 << 20;
    using Chunk = std::array<std::string, kChunkSize>;
    static_assert(std::atomic<uint32_t>::is_always_lock_free);

    std::array<std::unique_ptr<Chunk>, kMaxEntries / kChunkSize> chunks_;
    std::atomic<uint32_t> published_{1};
    mutable std::shared_mutex mutex_;
    std::unordered_map<std::string_view, uint32_t> ids_;
};

class LocationSpec {
public:
    LocationSpec() = default;
    LocationSpec(std::string_view name, std::string uri)
        : name_id_(SpecNameTable::Default().Intern(name)), uri_(std::move(uri)) {}
    LocationSpec(uint32_t name_id, std::string uri) : name_id_(name_id), uri_(std::move(uri)) {}

    LocationSpec(const LocationSpec &other);
    LocationSpec &operator=(const LocationSpec &other);
    LocationSpec(LocationSpec &&other) noexcept;
    LocationSpec &operator=(LocationSpec &&other) noexcept;

    void set_name(std::string_view name) { name_id_ = SpecNameTable::Default().Intern(name); }
    void set_name_id(uint32_t name_id) noexcept { name_id_ = name_id; }
    void set_uri(std::string uri) noexcept { uri_ = std::move(uri); }
    void set_checksum(std::string_view checksum);
    void clear_checksum() noexcept { checksum_.reset(); }

    uint32_t name_id() const noexcept { return name_id_; }
    const std::string &name() const { return SpecNameTable::Default().Resolve(name_id_); }
    const std::string &uri() const & { return uri_; }
    std::string uri() && { return std::move(uri_); }
    // The view remains valid until this spec is modified or destroyed.
    [[nodiscard]] std::string_view checksum() const noexcept {
        return checksum_ ? std::string_view(*checksum_) : std::string_view("");
    }
    [[nodiscard]] bool has_checksum() const noexcept { return checksum_ != nullptr; }

private:
    uint32_t name_id_ = 0;
    std::string uri_;
    std::unique_ptr<std::string> checksum_;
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
class CacheLocation {
public:
    static constexpr size_t kMaxCacheKeyMetaBytes = 256;
    static constexpr size_t kMaxAllocationSessionBytes = 1024;
    CacheLocation() = default;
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

    std::string ToJsonString() const noexcept;
    bool FromJsonString(const std::string &str);
    [[nodiscard]] bool Equals(const CacheLocation &other, bool ignore_status = false) const noexcept;

    void set_status(CacheLocationStatus status) {
        status_ = status;
        if (status == CLS_SERVING && write_epoch()) {
            set_write_epoch(0);
        }
    }
    uint64_t write_epoch() const { return extended_key_meta_.value ? extended_key_meta_.value->write_epoch : 0; }
    void set_write_epoch(uint64_t epoch) {
        if (epoch) {
            extended_key_meta_.Ensure().write_epoch = epoch;
        } else if (extended_key_meta_.value) {
            extended_key_meta_.value->write_epoch = 0;
            extended_key_meta_.DropIfEmpty();
        }
    }
    void set_type(DataStorageType type) { type_ = type; }
    void set_id(std::string id) {
        id_ = std::make_shared<const std::string>(std::move(id));
        id_is_interned_ = false;
    }
    void set_id(InternedLocationId id, bool is_interned) noexcept {
        id_ = std::move(id);
        id_is_interned_ = is_interned;
    }
    void set_spec_size(size_t spec_size) {
        spec_size_overflow_ = spec_size > kMaxStoredSpecSize;
        const uint64_t stored = std::min(spec_size, static_cast<size_t>(kMaxStoredSpecSize));
        packed_sizes_ = (packed_sizes_ & kValidatedTotalSizeMask) | (stored << kSpecSizeShift);
    }
    void set_create_time(int64_t create_time) { create_time_ = create_time; }
    // Keep the original writer across replica creation without increasing the
    // fixed size of a location that carries no extended metadata.
    // Reject oversize hints without replacing a previously valid writer.
    bool set_allocation_session_id(std::string_view id) {
        if (id.size() > kMaxAllocationSessionBytes) {
            return false;
        }
        if (!id.empty()) {
            extended_key_meta_.Ensure().allocation_session_id.assign(id);
        } else if (extended_key_meta_.value) {
            extended_key_meta_.value->allocation_session_id.clear();
            extended_key_meta_.DropIfEmpty();
        }
        return true;
    }
    const std::string &allocation_session_id() const {
        static const std::string empty;
        return extended_key_meta_.value ? extended_key_meta_.value->allocation_session_id : empty;
    }
    void set_cache_key_meta(std::string_view value);
    [[nodiscard]] std::string_view cache_key_meta() const {
        if (inline_key_meta_ != '\0') {
            return {&inline_key_meta_, 1};
        }
        return extended_key_meta_.value ? std::string_view(extended_key_meta_.value->key_meta) : std::string_view("");
    }
    void push_location_spec(LocationSpec &&location_spec);
    void set_location_specs(std::vector<LocationSpec> &&location_specs);
    void set_spec_storage(std::shared_ptr<const LocationSpecStorage> storage);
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
    struct SpecChecksumUpdate {
        std::string location_spec_name;
        std::string checksum;
    };
    void set_location_spec_checksums(const std::vector<SpecChecksumUpdate> &updates);
    bool set_location_spec_checksum(std::string_view location_spec_name, std::string_view checksum);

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
    [[nodiscard]] size_t SpecCount() const noexcept;
    [[nodiscard]] bool HasSpecs() const noexcept { return SpecCount() != 0; }
    [[nodiscard]] const std::string &SpecName(size_t index) const {
        return SpecNameTable::Default().Resolve(SpecNameId(index));
    }
    [[nodiscard]] uint32_t SpecNameId(size_t index) const;
    [[nodiscard]] LocationSpec CopyLocationSpec(size_t index) const;
    [[nodiscard]] bool TryGetSpecHostName(size_t index, std::string_view &out_host) const noexcept {
        return spec_storage_ ? spec_storage_->TryGetSpecHostName(index, out_host) : false;
    }
    [[nodiscard]] bool TryGetSpecSize(size_t index, uint64_t &out_size) const noexcept {
        return spec_storage_ ? spec_storage_->TryGetSpecSize(index, out_size) : false;
    }
    [[nodiscard]] bool TryGetSpecUriSize(size_t index, size_t &out_size) const noexcept {
        return spec_storage_ ? spec_storage_->TryGetSpecUriSize(index, out_size) : false;
    }
    [[nodiscard]] bool TryHasSpecParam(size_t index, std::string_view key, bool &out_has_param) const noexcept {
        return spec_storage_ ? spec_storage_->TryHasSpecParam(index, key, out_has_param) : false;
    }
    [[nodiscard]] const LocationSpecStorage *spec_storage() const noexcept { return spec_storage_.get(); }
    // The view borrows either the spec storage or scratch.
    [[nodiscard]] std::string_view SpecUriView(size_t index, std::string &scratch) const;
    [[nodiscard]] std::string SpecUriString(size_t index) const;
    void AppendSpecUri(size_t index, std::string &out) const;
    [[nodiscard]] bool HasSpecChecksum(size_t index) const noexcept { return !SpecChecksum(index).empty(); }
    [[nodiscard]] std::string_view SpecChecksum(size_t index) const noexcept {
        return extended_key_meta_.value ? extended_key_meta_.value->spec_checksums.Get(index) : std::string_view("");
    }
    [[nodiscard]] CacheLocation CloneMetadataWithoutSpecs() const;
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
        return spec_size_overflow_ ? SpecCount() : packed_sizes_ >> kSpecSizeShift;
    }
    [[nodiscard]] int64_t create_time() const { return create_time_; }
    [[nodiscard]] size_t EstimateMemUsage() const {
        size_t usage =
            sizeof(CacheLocation) + sizeof(void *) * 2 + (spec_storage_ ? spec_storage_->EstimateMemUsage() : 0);
        if (extended_key_meta_.value) {
            const ExtendedKeyMeta::Payload &payload = *extended_key_meta_.value;
            usage += sizeof(payload) + EstimateStringPayloadCharge(payload.key_meta) +
                     EstimateStringPayloadCharge(payload.allocation_session_id) +
                     payload.spec_checksums.EstimateMemUsage();
        }
        if (id_) {
            usage += id_is_interned_ ? id_->size()
                                     : sizeof(std::string) + sizeof(void *) * 2 + EstimateStringPayloadCharge(*id_);
        }
        if (const std::shared_ptr<const KvMetaObjectUserData> user_data = object_user_data()) {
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

    struct SpecChecksums {
        std::vector<uint32_t> offsets;
        std::string data;

        std::string_view Get(size_t index) const noexcept;
        void Append(size_t index, size_t count, std::string_view checksum);
        size_t EstimateMemUsage() const noexcept;
    };

    void SetSpecs(LocationSpec *specs, size_t count);
    void SetSpecChecksums(SpecChecksums &&checksums);

    // Store nonzero one-byte tags inline. Copies own their other metadata independently.
    struct ExtendedKeyMeta {
        struct Payload {
            uint64_t write_epoch{0};
            std::string key_meta;
            std::string allocation_session_id;
            std::shared_ptr<const KvMetaObjectUserData> user_data;
            SpecChecksums spec_checksums;
        };
        std::unique_ptr<Payload> value;
        Payload &Ensure() {
            if (!value) {
                value = std::make_unique<Payload>();
            }
            return *value;
        }
        void DropIfEmpty() {
            if (value && value->key_meta.empty() && value->allocation_session_id.empty() && !value->user_data &&
                !value->write_epoch && value->spec_checksums.offsets.empty()) {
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

    void ToRapidWriter(rapidjson::Writer<rapidjson::StringBuffer> &writer) const noexcept;
    bool FromRapidValue(const rapidjson::Value &rapid_value);

    static constexpr uint64_t kSpecSizeShift = 48;
    static constexpr uint64_t kValidatedTotalSizeMask = (uint64_t{1} << kSpecSizeShift) - 1;
    static constexpr uint64_t kUnknownValidatedTotalSize = kValidatedTotalSizeMask;
    static constexpr uint64_t kMaxStoredSpecSize = std::numeric_limits<uint16_t>::max();
    void ClearValidatedTotalSize() { packed_sizes_ |= kValidatedTotalSizeMask; }

    InternedLocationId id_;
    int64_t create_time_ = 0;
    std::shared_ptr<const LocationSpecStorage> spec_storage_;
    // Pack the spec count and validated total size. Spec changes invalidate the total,
    // and recovered locations revalidate their URIs because the hint is not serialized.
    uint64_t packed_sizes_ = kUnknownValidatedTotalSize;
    ExtendedKeyMeta extended_key_meta_;
    CacheLocationStatus status_ = CacheLocationStatus::CLS_NEW;
    DataStorageType type_ = DataStorageType::DATA_STORAGE_TYPE_UNKNOWN;
    bool id_is_interned_ = false;
    bool spec_size_overflow_ = false;
    char inline_key_meta_ = '\0';
};

static_assert(sizeof(CacheLocation) == 64);

using CacheLocationConstPtr = std::shared_ptr<const CacheLocation>;
using CacheLocationVector = std::vector<CacheLocationConstPtr>;
using CacheLocationMap = std::unordered_map<std::string, CacheLocationConstPtr>;
using CacheLocationMapVector = std::vector<CacheLocationMap>;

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

    std::vector<size_t> offsets{0};
    CacheLocationVector values;

    void Clear(size_t key_capacity = 0, size_t location_capacity = 0) {
        offsets.clear();
        offsets.reserve(key_capacity + 1);
        offsets.push_back(0);
        values.clear();
        values.reserve(location_capacity);
    }

    [[nodiscard]] size_t size() const { return offsets.empty() ? 0 : offsets.size() - 1; }
    [[nodiscard]] bool empty() const { return size() == 0; }
    [[nodiscard]] bool IsValid(size_t expected_key_count) const {
        if (offsets.size() != expected_key_count + 1 || offsets.empty() || offsets.front() != 0 ||
            offsets.back() != values.size()) {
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

    void FinishKey() { offsets.push_back(values.size()); }
    void AppendBatch(CompactLocationsPerKey &&batch) {
        const size_t base = values.size();
        values.insert(
            values.end(), std::make_move_iterator(batch.values.begin()), std::make_move_iterator(batch.values.end()));
        for (size_t i = 1; i < batch.offsets.size(); ++i) {
            offsets.push_back(base + batch.offsets[i]);
        }
    }
};

} // namespace kv_cache_manager
