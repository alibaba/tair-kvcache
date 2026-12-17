#include "kv_cache_manager/meta/spec_storage/event_report_spec_storage.h"

#include <array>
#include <cstdint>
#include <functional>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <utility>

#include "kv_cache_manager/common/standard_uri.h"

namespace kv_cache_manager {
namespace {

constexpr std::string_view kEventReportPrefix = "event_report://";
constexpr size_t kShardCount = 256;
constexpr size_t kMaxEntriesPerShard = 1024;
constexpr size_t kMaxInternedUriBytes = 512;
constexpr size_t kMaxInternedTotalUriBytes = 4096;
constexpr size_t kSweepInterval = 64;

class EventReportSpecStorage final : public LocationSpecStorage {
public:
    explicit EventReportSpecStorage(std::vector<LocationSpecEntry> entries) : entries_(std::move(entries)) {
        parsed_.reserve(entries_.size());
        for (const LocationSpecEntry &entry : entries_) {
            ParsedSpec meta{};
            std::string_view host;
            if (StandardUri::ExtractHostName(entry.uri, host)) {
                meta.size_valid = true;
                StandardUri::ExtractValidParamAs<uint64_t>(entry.uri, "size", meta.size);
                const std::pair<std::string_view, int64_t> host_port = StandardUri::ExtractHostPortOrEmpty(entry.uri);
                if (host_port.second == 0) {
                    meta.host_valid = true;
                    meta.host_offset = static_cast<uint16_t>(host.data() - entry.uri.data());
                    meta.host_len = static_cast<uint16_t>(host.size());
                }
            }
            parsed_.push_back(meta);
        }
    }

    size_t SpecCount() const noexcept override { return entries_.size(); }
    uint32_t SpecNameId(size_t index) const noexcept override { return entries_[index].name_id; }
    void AppendSpecUri(size_t index, std::string &out) const override { out.append(entries_[index].uri); }
    std::string_view SpecUriView(size_t index, std::string &) const override { return entries_[index].uri; }
    bool TryGetSpecUriSize(size_t index, size_t &out_size) const noexcept override {
        out_size = entries_[index].uri.size();
        return true;
    }
    bool TryGetSpecHostName(size_t index, std::string_view &out_host) const noexcept override {
        const ParsedSpec &meta = parsed_[index];
        if (!meta.host_valid) {
            return false;
        }
        out_host = std::string_view(entries_[index].uri).substr(meta.host_offset, meta.host_len);
        return true;
    }
    bool TryGetSpecSize(size_t index, uint64_t &out_size) const noexcept override {
        const ParsedSpec &meta = parsed_[index];
        if (!meta.size_valid) {
            return false;
        }
        out_size = meta.size;
        return true;
    }
    size_t EstimateMemUsage() const noexcept override { return 0; }

private:
    struct ParsedSpec {
        uint64_t size = 0;
        uint16_t host_offset = 0;
        uint16_t host_len = 0;
        bool host_valid = false;
        bool size_valid = false;
    };

    std::vector<LocationSpecEntry> entries_;
    std::vector<ParsedSpec> parsed_;
};

class EventReportSpecPool {
public:
    std::shared_ptr<const EventReportSpecStorage> TryIntern(const std::vector<LocationSpecEntry> &entries);

private:
    using Key = std::vector<LocationSpecEntry>;
    struct KeyHash {
        size_t operator()(const Key &key) const noexcept {
            size_t hash = key.size();
            for (const LocationSpecEntry &entry : key) {
                const size_t entry_hash = std::hash<std::string>{}(entry.uri) ^ std::hash<uint32_t>{}(entry.name_id);
                hash ^= entry_hash + 0x9e3779b9 + (hash << 6) + (hash >> 2);
            }
            return hash;
        }
    };
    using Entries = std::unordered_map<Key, std::weak_ptr<const EventReportSpecStorage>, KeyHash>;
    struct Shard {
        std::shared_mutex mutex;
        Entries entries;
        size_t full_misses = 0;
    };
    std::array<Shard, kShardCount> shards_;
};

std::shared_ptr<const EventReportSpecStorage>
EventReportSpecPool::TryIntern(const std::vector<LocationSpecEntry> &entries) {
    Shard &shard = shards_[KeyHash{}(entries) & (kShardCount - 1)];
    Entries &pool_entries = shard.entries;
    {
        std::shared_lock lock(shard.mutex);
        const Entries::const_iterator found = pool_entries.find(entries);
        if (found != pool_entries.end()) {
            if (std::shared_ptr<const EventReportSpecStorage> live = found->second.lock()) {
                return live;
            }
        }
    }
    std::unique_lock lock(shard.mutex);
    const Entries::iterator found = pool_entries.find(entries);
    if (found != pool_entries.end()) {
        if (std::shared_ptr<const EventReportSpecStorage> live = found->second.lock()) {
            return live;
        }
        pool_entries.erase(found);
    }
    if (pool_entries.size() >= kMaxEntriesPerShard && shard.full_misses == 0) {
        for (Entries::iterator it = pool_entries.begin(); it != pool_entries.end();) {
            if (it->second.expired()) {
                it = pool_entries.erase(it);
            } else {
                ++it;
            }
        }
    }
    if (pool_entries.size() >= kMaxEntriesPerShard) {
        if (++shard.full_misses == kSweepInterval) {
            shard.full_misses = 0;
        }
        return nullptr;
    }
    // Copy exact URI strings to avoid retaining oversized caller buffers in the pool.
    Key compact;
    compact.reserve(entries.size());
    for (const LocationSpecEntry &entry : entries) {
        compact.push_back(LocationSpecEntry{entry.name_id, std::string(entry.uri)});
    }
    std::shared_ptr<const EventReportSpecStorage> storage = std::make_shared<const EventReportSpecStorage>(compact);
    pool_entries.emplace(std::move(compact), storage);
    return storage;
}

} // namespace

std::shared_ptr<const LocationSpecStorage>
TryCreateEventReportSpecStorage(const std::vector<LocationSpecEntry> &entries) {
    if (entries.empty()) {
        return nullptr;
    }
    size_t total_uri_bytes = 0;
    for (const LocationSpecEntry &entry : entries) {
        if (entry.uri.size() > kMaxInternedUriBytes ||
            entry.uri.compare(0, kEventReportPrefix.size(), kEventReportPrefix) != 0) {
            return nullptr;
        }
        total_uri_bytes += entry.uri.size();
        if (total_uri_bytes > kMaxInternedTotalUriBytes) {
            return nullptr;
        }
    }
    static EventReportSpecPool *const pool = new EventReportSpecPool;
    return pool->TryIntern(entries);
}

} // namespace kv_cache_manager
