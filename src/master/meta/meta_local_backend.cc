#include "src/master/meta/meta_local_backend.h"

#include <algorithm>
#include <climits>
#include <limits>
#include <new>
#include <optional>
#include <random>
#include <unordered_set>
#include <utility>

#include "src/master/common/cache/lru_cache.h"
#include "src/master/common/logger.h"
#include "src/master/common/standard_uri.h"
#include "src/master/config/meta_cache_sizing.h"
#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/data_storage/storage_config.h"

namespace kv_cache_manager {

namespace {

// A group sampler can hold the cache briefly beyond backend Close(). Entries
// keep a raw helper pointer, so its lifetime must also cover that final release.
const Cache::CacheItemHelper kItemHelper(CacheEntryRole::kMisc, MetaMemCacheItem::Deleter);

constexpr size_t kEntryOverhead = sizeof(LRUHandle) - 1 + sizeof(KeyType);
constexpr size_t kMaxRetainedCompactReadKeys = 16384;

ssize_t UsageDelta(const size_t before, const size_t after) {
    return after >= before ? static_cast<ssize_t>(after - before) : -static_cast<ssize_t>(before - after);
}

size_t EstimatePropertyEntryUsage(const std::string &name, const std::string &value) {
    return sizeof(void *) * 4 + name.capacity() + value.capacity();
}

struct CompactReadScratch {
    bool in_use = false;
    std::vector<std::string_view> key_views;
    std::vector<Cache::Handle *> handles;
    std::vector<int64_t> revisit_intervals;
    Cache::BatchOperationScratch cache_batch;
};

thread_local CompactReadScratch tls_compact_read_scratch;

class CompactReadScratchLease {
public:
    explicit CompactReadScratchLease(size_t key_count) {
        if (key_count <= kMaxRetainedCompactReadKeys && !tls_compact_read_scratch.in_use) {
            scratch_ = &tls_compact_read_scratch;
            scratch_->in_use = true;
            uses_thread_local_ = true;
        } else {
            local_.emplace();
            scratch_ = &*local_;
        }
    }

    ~CompactReadScratchLease() {
        if (uses_thread_local_) {
            scratch_->in_use = false;
        }
    }

    CompactReadScratch &get() noexcept { return *scratch_; }

private:
    std::optional<CompactReadScratch> local_;
    CompactReadScratch *scratch_ = nullptr;
    bool uses_thread_local_ = false;
};

constexpr size_t kColdShardSelectionBuffer = 32;
constexpr size_t kMaxSampleReserveCount = 65536;

// Selects up to `limit` coldest non-empty shards in a single O(num_shards) pass
// using a bounded max-heap instead of allocating and sorting all shards every round.
// Optional `sorted_skip_shards` (strictly ascending shard IDs) is skipped via a
// linear two-pointer scan with zero hash-table overhead.
// Ties on `access_time` keep ascending `shard_id` order (matching full std::sort),
// because shards are scanned in ascending order and `access_time >= cutoff` skips
// larger IDs while the max-heap evicts larger `(access_time, shard_id)` pairs first.
std::vector<std::pair<int64_t, uint32_t>>
SelectColdestShards(const std::atomic<int64_t> *shard_oldest_access_time,
                    size_t num_shards,
                    size_t limit,
                    ReclaimShardPartition partition,
                    const std::vector<uint32_t> *sorted_skip_shards = nullptr) {
    if (limit == 0 || num_shards == 0) {
        return {};
    }
    std::vector<std::pair<int64_t, uint32_t>> heap;
    heap.reserve(limit);
    int64_t cutoff = INT64_MAX;
    size_t skip_idx = 0;
    const size_t skip_size = sorted_skip_shards ? sorted_skip_shards->size() : 0;
    for (size_t s = partition.index; s < num_shards; s += partition.count) {
        if (skip_idx < skip_size && (*sorted_skip_shards)[skip_idx] == s) {
            ++skip_idx;
            continue;
        }
        const int64_t access_time = shard_oldest_access_time[s].load(std::memory_order_relaxed);
        if (access_time >= cutoff) {
            continue;
        }
        if (heap.size() < limit) {
            heap.emplace_back(access_time, s);
            if (heap.size() == limit) {
                std::make_heap(heap.begin(), heap.end());
                cutoff = heap.front().first;
            }
        } else {
            std::pop_heap(heap.begin(), heap.end());
            heap.back() = {access_time, s};
            std::push_heap(heap.begin(), heap.end());
            cutoff = heap.front().first;
        }
    }
    std::sort(heap.begin(), heap.end());
    return heap;
}

template <typename VisitShardFn>
ErrorCode VisitShardList(const std::vector<std::pair<int64_t, uint32_t>> &shards,
                         int64_t per_round_count,
                         int64_t &remaining,
                         VisitShardFn &&visit_shard) {
    for (const auto &entry : shards) {
        if (remaining <= 0) {
            break;
        }
        const size_t batch = static_cast<size_t>(std::min(per_round_count, remaining));
        size_t visited = 0;
        const ErrorCode ec = visit_shard(entry.second, batch, visited);
        if (ec != EC_OK) {
            return ec;
        }
        remaining -= static_cast<int64_t>(visited);
    }
    return EC_OK;
}

// Visits up to `count` entries across the coldest shards, taking at most
// `ceil(count / num_rounds)` entries per shard. The first pass selects
// `num_rounds + kColdShardSelectionBuffer` coldest shards so occasional
// concurrent empties or slight sparsity are absorbed without a second scan;
// in the dense case `VisitShardList` stops as soon as `remaining == 0`.
// If sparse shards still leave `remaining > 0`, a bounded-heap second pass
// selects only `remaining + kColdShardSelectionBuffer` coldest unvisited shards
// (skipping visited IDs via two-pointer scan) instead of sorting all shards.
template <typename VisitShardFn>
ErrorCode VisitColdestShards(const std::atomic<int64_t> *shard_oldest_access_time,
                             size_t num_shards,
                             size_t sample_times,
                             int64_t count,
                             VisitShardFn &&visit_shard,
                             ReclaimShardPartition partition = {}) {
    const size_t owned = (num_shards + partition.count - 1 - partition.index) / partition.count;
    sample_times = (sample_times + partition.count - 1) / partition.count;
    const size_t num_rounds = std::min({sample_times, owned, static_cast<size_t>(count)});
    if (num_rounds == 0) {
        return EC_OK;
    }
    const int64_t per_round_count = (count + static_cast<int64_t>(num_rounds) - 1) / static_cast<int64_t>(num_rounds);
    const size_t initial_limit = std::min(owned, num_rounds + kColdShardSelectionBuffer);

    const auto top_shards = SelectColdestShards(shard_oldest_access_time, num_shards, initial_limit, partition);
    if (top_shards.empty()) {
        return EC_OK;
    }

    int64_t remaining = count;
    if (const ErrorCode ec = VisitShardList(top_shards, per_round_count, remaining, visit_shard); ec != EC_OK) {
        return ec;
    }

    if (remaining > 0 && top_shards.size() == initial_limit && initial_limit < owned) {
        std::vector<uint32_t> skipped_shards;
        skipped_shards.reserve(top_shards.size());
        for (const auto &entry : top_shards) {
            skipped_shards.push_back(entry.second);
        }
        std::sort(skipped_shards.begin(), skipped_shards.end());

        const size_t remaining_shards = owned - skipped_shards.size();
        const size_t fallback_limit =
            std::min(remaining_shards, static_cast<size_t>(remaining) + kColdShardSelectionBuffer);
        const auto extra_shards =
            SelectColdestShards(shard_oldest_access_time, num_shards, fallback_limit, partition, &skipped_shards);
        return VisitShardList(extra_shards, per_round_count, remaining, visit_shard);
    }
    return EC_OK;
}

} // namespace

size_t LocalLocationStore::EstimateMapEntryUsage(const LocationId &location_id, const CacheLocationConstPtr &location) {
    return sizeof(void *) * 4 + location_id.size() + sizeof(CacheLocationConstPtr) + location->EstimateMemUsage();
}

size_t LocalLocationStore::Size(const LocalItemExtra *extra) const {
    if (extra && extra->multiple_locations) {
        return extra->multiple_locations->size();
    }
    return inline_location_ ? 1 : 0;
}

size_t LocalLocationStore::EstimateUsage(const LocalItemExtra *extra) const {
    if (extra && extra->multiple_locations) {
        size_t usage = sizeof(CacheLocationMap);
        for (const auto &[location_id, location] : *extra->multiple_locations) {
            usage += EstimateMapEntryUsage(location_id, location);
        }
        return usage;
    }
    return inline_location_ ? inline_location_->EstimateMemUsage() : 0;
}

const CacheLocationConstPtr *LocalLocationStore::Find(const LocationId &location_id,
                                                      const LocalItemExtra *extra) const {
    if (extra && extra->multiple_locations) {
        const auto it = extra->multiple_locations->find(location_id);
        return it == extra->multiple_locations->end() ? nullptr : &it->second;
    }
    return inline_location_ && inline_location_->id() == location_id ? &inline_location_ : nullptr;
}

void LocalLocationStore::CopyTo(CacheLocationMap &out, const LocalItemExtra *extra) const {
    out.clear();
    out.reserve(Size(extra));
    ForEach(extra, [&out](const LocationId &location_id, const CacheLocationConstPtr &location) {
        out.emplace(location_id, location);
    });
}

ssize_t LocalLocationStore::Merge(const CacheLocationMap &locations,
                                  std::unique_ptr<LocalItemExtra> &extra,
                                  CacheLocationVector *retired_locations) {
    if (Empty(extra.get()) && locations.size() > 1) {
        if (!extra) {
            extra = std::make_unique<LocalItemExtra>();
        }
        extra->multiple_locations = std::make_unique<CacheLocationMap>();
        extra->multiple_locations->reserve(locations.size());
        size_t usage = sizeof(CacheLocationMap);
        for (const auto &[location_id, location] : locations) {
            assert(location && location_id == location->id());
            extra->multiple_locations->emplace(location_id, location);
            usage += EstimateMapEntryUsage(location_id, location);
        }
        return static_cast<ssize_t>(usage);
    }
    ssize_t delta = 0;
    for (const auto &[location_id, location] : locations) {
        delta += UpsertImpl(location_id, location, extra, retired_locations);
    }
    return delta;
}

ssize_t LocalLocationStore::Upsert(const LocationId &location_id,
                                   CacheLocationConstPtr location,
                                   std::unique_ptr<LocalItemExtra> &extra,
                                   CacheLocationVector *retired_locations) {
    return UpsertImpl(location_id, std::move(location), extra, retired_locations);
}

ssize_t LocalLocationStore::UpsertImpl(const LocationId &location_id,
                                       CacheLocationConstPtr location,
                                       std::unique_ptr<LocalItemExtra> &extra,
                                       CacheLocationVector *retired_locations) {
    assert(location && location_id == location->id());
    if (extra && extra->multiple_locations) {
        auto [it, inserted] = extra->multiple_locations->try_emplace(location_id, std::move(location));
        if (inserted) {
            return static_cast<ssize_t>(EstimateMapEntryUsage(it->first, it->second));
        }
        const size_t old_usage = it->second->EstimateMemUsage();
        if (retired_locations) {
            assert(retired_locations->size() < retired_locations->capacity());
            retired_locations->push_back(std::move(it->second));
        }
        const size_t new_usage = location->EstimateMemUsage();
        it->second = std::move(location);
        return UsageDelta(old_usage, new_usage);
    }

    if (!inline_location_) {
        const ssize_t delta = static_cast<ssize_t>(location->EstimateMemUsage());
        inline_location_ = std::move(location);
        return delta;
    }
    if (inline_location_->id() == location_id) {
        const size_t old_usage = inline_location_->EstimateMemUsage();
        if (retired_locations) {
            assert(retired_locations->size() < retired_locations->capacity());
            retired_locations->push_back(std::move(inline_location_));
        }
        const size_t new_usage = location->EstimateMemUsage();
        inline_location_ = std::move(location);
        return UsageDelta(old_usage, new_usage);
    }

    // Transition inline -> map: the two known entries let us compute the after
    // usage in O(1) without scanning anything.
    const size_t before = inline_location_->EstimateMemUsage();
    const size_t after = sizeof(CacheLocationMap) + EstimateMapEntryUsage(inline_location_->id(), inline_location_) +
                         EstimateMapEntryUsage(location_id, location);
    if (!extra) {
        extra = std::make_unique<LocalItemExtra>();
    }
    extra->multiple_locations = std::make_unique<CacheLocationMap>();
    extra->multiple_locations->reserve(2);
    LocationId previous_id = inline_location_->id();
    extra->multiple_locations->emplace(std::move(previous_id), std::move(inline_location_));
    extra->multiple_locations->emplace(location_id, std::move(location));
    return UsageDelta(before, after);
}

ssize_t LocalLocationStore::NormalizeAfterErase(LocalItemExtra *extra) {
    if (extra->multiple_locations->size() > 1) {
        return 0;
    }
    if (extra->multiple_locations->empty()) {
        // The map container itself is no longer accounted for.
        extra->multiple_locations.reset();
        return -static_cast<ssize_t>(sizeof(CacheLocationMap));
    }

    // Collapse the single remaining entry back into the inline slot: it switches
    // from a map-entry footprint (plus the container) to an inline footprint.
    auto node = extra->multiple_locations->extract(extra->multiple_locations->begin());
    const size_t before = sizeof(CacheLocationMap) + EstimateMapEntryUsage(node.key(), node.mapped());
    const size_t after = node.mapped()->EstimateMemUsage();
    inline_location_ = std::move(node.mapped());
    extra->multiple_locations.reset();
    return UsageDelta(before, after);
}

ssize_t LocalLocationStore::Erase(const LocationIdVector &location_ids,
                                  LocalItemExtra *extra,
                                  CacheLocationVector *retired_locations) {
    ssize_t delta = 0;
    if (extra && extra->multiple_locations) {
        for (const auto &location_id : location_ids) {
            auto it = extra->multiple_locations->find(location_id);
            if (it != extra->multiple_locations->end()) {
                delta -= static_cast<ssize_t>(EstimateMapEntryUsage(it->first, it->second));
                if (retired_locations) {
                    retired_locations->push_back(std::move(it->second));
                }
                extra->multiple_locations->erase(it);
            }
        }
        delta += NormalizeAfterErase(extra);
    } else if (inline_location_) {
        for (const auto &location_id : location_ids) {
            if (inline_location_->id() == location_id) {
                delta -= static_cast<ssize_t>(inline_location_->EstimateMemUsage());
                if (retired_locations) {
                    retired_locations->push_back(std::move(inline_location_));
                }
                inline_location_.reset();
                break;
            }
        }
    }
    return delta;
}

PropertyMap &LocalPropertyStore::EnsureExtraProperties(std::unique_ptr<LocalItemExtra> &extra) {
    if (!extra) {
        extra = std::make_unique<LocalItemExtra>();
    }
    if (!extra->extra_properties) {
        extra->extra_properties = std::make_unique<PropertyMap>();
    }
    return *extra->extra_properties;
}

ssize_t LocalPropertyStore::ErasePrevKeyFallback(LocalItemExtra *extra) {
    if (!extra || !extra->extra_properties) {
        return 0;
    }
    const auto it = extra->extra_properties->find(PROPERTY_PREV_BLOCK_KEY);
    if (it == extra->extra_properties->end()) {
        return 0;
    }
    ssize_t delta = -static_cast<ssize_t>(EstimatePropertyEntryUsage(it->first, it->second));
    extra->extra_properties->erase(it);
    if (extra->extra_properties->empty()) {
        delta -= static_cast<ssize_t>(sizeof(PropertyMap));
        extra->extra_properties.reset();
    }
    return delta;
}

ssize_t LocalPropertyStore::UpsertExtraProperty(const std::string &name,
                                                const std::string &value,
                                                std::unique_ptr<LocalItemExtra> &extra) {
    const bool created = !extra || !extra->extra_properties;
    PropertyMap &map = EnsureExtraProperties(extra);
    auto [it, inserted] = map.try_emplace(name, value);
    if (inserted) {
        ssize_t delta = static_cast<ssize_t>(EstimatePropertyEntryUsage(it->first, it->second));
        if (created) {
            delta += static_cast<ssize_t>(sizeof(PropertyMap));
        }
        return delta;
    }
    const size_t old_capacity = it->second.capacity();
    it->second = value;
    return UsageDelta(old_capacity, it->second.capacity());
}

ssize_t LocalPropertyStore::Merge(const PropertyMap &properties, std::unique_ptr<LocalItemExtra> &extra) {
    ssize_t delta = 0;
    for (const auto &[name, value] : properties) {
        if (name != PROPERTY_PREV_BLOCK_KEY) {
            delta += UpsertExtraProperty(name, value, extra);
            continue;
        }

        if (value.empty()) {
            delta += ErasePrevKeyFallback(extra.get());
            prev_key_state_ = PrevKeyState::kEmpty;
            continue;
        }

        KeyType parsed = 0;
        if (StringUtil::StrToInt64(value.c_str(), parsed) && std::to_string(parsed) == value) {
            delta += ErasePrevKeyFallback(extra.get());
            prev_key_ = parsed;
            prev_key_state_ = PrevKeyState::kCanonical;
            continue;
        }

        prev_key_state_ = PrevKeyState::kAbsent;
        delta += UpsertExtraProperty(name, value, extra);
    }
    return delta;
}

void LocalPropertyStore::CopySelected(const std::vector<std::string> &field_names,
                                      PropertyMap &out,
                                      const LocalItemExtra *extra) const {
    for (const auto &name : field_names) {
        if (name == PROPERTY_PREV_BLOCK_KEY) {
            if (prev_key_state_ == PrevKeyState::kEmpty) {
                out[name] = {};
                continue;
            }
            if (prev_key_state_ == PrevKeyState::kCanonical) {
                out[name] = std::to_string(prev_key_);
                continue;
            }
        }
        if (extra && extra->extra_properties) {
            const auto it = extra->extra_properties->find(name);
            if (it != extra->extra_properties->end()) {
                out[name] = it->second;
            }
        }
    }
}

void LocalPropertyStore::CopyAll(PropertyMap &out, const LocalItemExtra *extra) const {
    if (extra && extra->extra_properties) {
        out = *extra->extra_properties;
    } else {
        out.clear();
    }
    if (prev_key_state_ == PrevKeyState::kEmpty) {
        out[PROPERTY_PREV_BLOCK_KEY] = {};
    } else if (prev_key_state_ == PrevKeyState::kCanonical) {
        out[PROPERTY_PREV_BLOCK_KEY] = std::to_string(prev_key_);
    }
}

size_t LocalPropertyStore::EstimateUsage(const LocalItemExtra *extra) const {
    if (!extra || !extra->extra_properties) {
        return 0;
    }
    size_t usage = sizeof(PropertyMap);
    for (const auto &[name, value] : *extra->extra_properties) {
        usage += EstimatePropertyEntryUsage(name, value);
    }
    return usage;
}

size_t MetaMemCacheItem::EstimateLocationGrowth(const LocationId &id,
                                                const CacheLocationConstPtr &location,
                                                bool include_inline_conversion,
                                                bool preserve_key_meta) const {
    const CacheLocationConstPtr *previous = FindLocation(id);
    if (previous) {
        const size_t before = (*previous)->EstimateMemUsage();
        // Snapshot replacement preserves the old key metadata even when the reporter omits it.
        if (preserve_key_meta && (*previous)->cache_key_meta() != location->cache_key_meta()) {
            CacheLocation replacement(*location);
            replacement.set_cache_key_meta((*previous)->cache_key_meta());
            const size_t after = replacement.EstimateMemUsage();
            return after > before ? after - before : 0;
        }
        const size_t after = location->EstimateMemUsage();
        return after > before ? after - before : 0;
    }
    size_t growth = location->EstimateMemUsage();
    const size_t count = LocationCount();
    if (count > 0) {
        growth += sizeof(void *) * 4 + id.size() + sizeof(CacheLocationConstPtr);
        if (count == 1 && include_inline_conversion) {
            locations_.ForEach(extra_.get(), [&](const LocationId &old_id, const CacheLocationConstPtr &) {
                growth += sizeof(void *) * 4 + old_id.size() + sizeof(CacheLocationConstPtr);
            });
            growth += sizeof(CacheLocationMap) + (extra_ ? 0 : sizeof(LocalItemExtra));
        }
    }
    return growth;
}

size_t MetaMemCacheItem::EstimateMergeGrowth(const CacheLocationMap &locations,
                                             const PropertyMap &properties,
                                             bool preserve_key_meta) const {
    // Sum positive field growth conservatively; do not offset additions with unrelated shrinkage.
    size_t growth = 0;
    const bool single_location = LocationCount() == 1;
    bool include_inline_conversion = true;
    for (const CacheLocationMap::value_type &entry : locations) {
        growth += EstimateLocationGrowth(entry.first, entry.second, include_inline_conversion, preserve_key_meta);
        if (single_location && include_inline_conversion && !FindLocation(entry.first)) {
            include_inline_conversion = false;
        }
    }
    if (LocationsEmpty() && locations.size() > 1) {
        growth += sizeof(CacheLocationMap) + (extra_ ? 0 : sizeof(LocalItemExtra));
        for (const CacheLocationMap::value_type &entry : locations) {
            growth += sizeof(void *) * 4 + entry.first.size() + sizeof(CacheLocationConstPtr);
        }
    }
    bool needs_property_map = false;
    for (const PropertyMap::value_type &entry : properties) {
        KeyType parsed = 0;
        if (entry.first == PROPERTY_PREV_BLOCK_KEY &&
            (entry.second.empty() ||
             (StringUtil::StrToInt64(entry.second.c_str(), parsed) && std::to_string(parsed) == entry.second))) {
            continue;
        }
        if (extra_ && extra_->extra_properties) {
            const PropertyMap::const_iterator previous = extra_->extra_properties->find(entry.first);
            if (previous != extra_->extra_properties->end()) {
                if (entry.second.size() > previous->second.capacity()) {
                    growth += entry.second.size() - previous->second.capacity();
                }
                continue;
            }
        }
        growth += EstimatePropertyEntryUsage(entry.first, entry.second);
        needs_property_map = true;
    }
    if (needs_property_map && (!extra_ || !extra_->extra_properties)) {
        growth += sizeof(PropertyMap) + (extra_ ? 0 : sizeof(LocalItemExtra));
    }
    return growth;
}

SingleLocationRmwScratch::~SingleLocationRmwScratch() { ReleaseRetainedHandles(); }

void SingleLocationRmwScratch::ReleaseRetainedHandles() noexcept {
    if (!retained_handle_owner) {
        return;
    }
    retained_handle_owner->ReleaseBatchWithScratch(handles.data(), handles.size(), &cache_batch);
    std::fill(handles.begin(), handles.end(), nullptr);
    retained_handle_owner = nullptr;
}

std::string MetaLocalBackend::GetStorageType() noexcept { return "local"; }

ErrorCode MetaLocalBackend::Init(const std::string &instance_id,
                                 const std::shared_ptr<MetaStorageBackendConfig> &config) noexcept {
    if (instance_id.empty()) {
        KVCM_LOG_ERROR("fail to init meta local backend, invalid empty instance id");
        return EC_BADARGS;
    }
    if (!config) {
        KVCM_LOG_ERROR("fail to init meta local backend, invalid nullptr config");
        return EC_BADARGS;
    }

    StandardUri uri;
    const auto &storage_uri = config->GetStorageUri();
    if (!storage_uri.empty() && (!uri.Parse(storage_uri) || !uri.Valid())) {
        KVCM_LOG_ERROR("invalid storage URI for local index, instance[%s]", instance_id.c_str());
        return EC_BADARGS;
    }
    const auto &budget = config->GetCacheBudget();
    const auto sizing = budget ? std::optional<MetaCacheSizing>{budget->sizing()}
                               : ResolveMetaCacheSizing(uri, nullptr, ReadHostMemoryBytes());
    if (!sizing) {
        return EC_BADARGS;
    }
    const auto capacity = sizing->capacity_mib;
    const auto num_shard_bits = sizing->shard_bits;
    int32_t num_item_mutex_shard_bits = META_LOCAL_BACKEND_DEFAULT_NUM_ITEM_MUTEX_SHARD_BITS;
    sample_times_ = META_LOCAL_BACKEND_DEFAULT_SAMPLE_TIMES;
    uri.GetParamAs("num_item_mutex_shard_bits", num_item_mutex_shard_bits);
    uri.GetParamAs("sample_times", sample_times_);
    if (capacity == 0 || capacity > std::numeric_limits<size_t>::max() / kCacheMiB || num_shard_bits < 0 ||
        num_item_mutex_shard_bits < 0 || num_item_mutex_shard_bits > 24 || sample_times_ == 0) {
        KVCM_LOG_ERROR("invalid local backend parameters, capacity[%lu] num_shard_bits[%d] "
                       "num_item_mutex_shard_bits[%d] sample_times[%zu], instance[%s]",
                       capacity,
                       num_shard_bits,
                       num_item_mutex_shard_bits,
                       sample_times_,
                       instance_id.c_str());
        return EC_BADARGS;
    }

    const size_t capacity_bytes = sizing->EffectiveCapacityBytes();
    shard_mask_ = (1 << num_shard_bits) - 1;
    item_mutex_shard_mask_ = (uint32_t{1} << num_item_mutex_shard_bits) - 1;
    item_mutexes_.reset(new (std::nothrow) std::shared_mutex[item_mutex_shard_mask_ + 1]);
    if (!item_mutexes_) {
        KVCM_LOG_ERROR("fail to allocate item mutex shards, instance[%s] bits[%d]",
                       instance_id.c_str(),
                       num_item_mutex_shard_bits);
        return EC_ERROR;
    }
    // Reclaim sampling and oldest-age metrics require the physical LRU list to preserve strict access order.
    cache_ = NewLRUCache(capacity_bytes,
                         num_shard_bits,
                         /*strict_capacity_limit=*/true,
                         /*no_evict_on_insert=*/true,
                         /*high_pri_pool_ratio=*/0.0);
    if (!cache_) {
        KVCM_LOG_ERROR("fail to create LRUCache");
        return EC_ERROR;
    }

    // Initialize per-shard oldest access time tracking.
    size_t num_shards = shard_mask_ + 1;
    shard_oldest_access_time_ = std::make_unique<std::atomic<int64_t>[]>(num_shards);
    for (size_t i = 0; i < num_shards; ++i) {
        shard_oldest_access_time_[i].store(INT64_MAX, std::memory_order_relaxed);
    }
    // Register tail-change callback: whenever a shard's LRU tail changes,
    // read the tail item's last_access_time and store it in the atomic array.
    cache_->SetTailChangeCallback([this](uint32_t shard_id, Cache::ObjectPtr tail_value) {
        if (tail_value == nullptr) {
            shard_oldest_access_time_[shard_id].store(INT64_MAX, std::memory_order_relaxed);
        } else {
            auto *item = static_cast<MetaMemCacheItem *>(tail_value);
            int64_t access_time = item->GetLastAccessTime();
            shard_oldest_access_time_[shard_id].store(access_time, std::memory_order_relaxed);
        }
    });

    KVCM_LOG_INFO("local backend init ok, instance[%s] capacity_bytes[%zu] num_shard_bits[%d] "
                  "num_item_mutex_shard_bits[%d] sample_times[%zu]",
                  instance_id.c_str(),
                  capacity_bytes,
                  num_shard_bits,
                  num_item_mutex_shard_bits,
                  sample_times_);
    BindCacheBudget(budget);
    return EC_OK;
}

void MetaLocalBackend::BindCacheBudget(const std::shared_ptr<MetaCacheBudget> &budget) {
    sampled_usage_bytes_ = budget ? budget->Bind(cache_) : nullptr;
}

ErrorCode MetaLocalBackend::Open() noexcept {
    if (!cache_) {
        KVCM_LOG_ERROR("Cache is not initialized");
        return EC_ERROR;
    }
    KVCM_LOG_INFO("local backend open ok");
    return EC_OK;
}

ErrorCode MetaLocalBackend::Close() noexcept {
    if (cache_) {
        cache_->SetTailChangeCallback(nullptr);
    }
    sampled_usage_bytes_.reset();
    cache_.reset();
    KVCM_LOG_INFO("local backend close ok");
    return EC_OK;
}

// ---------------------------------------------------------------------------
// Private helpers
// ---------------------------------------------------------------------------

ErrorCode MetaLocalBackend::CheckWriteCapacity(KeyType key,
                                               const CacheLocationMap &locations,
                                               const PropertyMap &properties,
                                               bool replace) noexcept {
    const size_t growth = EstimateWriteGrowth(key, locations, properties, replace, /*preserve_key_meta=*/false);
    return growth <= cache_->GetAvailableCapacity(KeyToView(key)) ? EC_OK : EC_NOSPC;
}

bool MetaLocalBackend::EstimateRecoveryGrowth(KeyType key,
                                              const CacheLocationMap &locations,
                                              size_t &growth,
                                              bool &resident) const noexcept {
    if (!cache_) {
        return false;
    }
    growth = EstimateWriteGrowth(key, locations, {}, false, /*preserve_key_meta=*/true, &resident);
    return true;
}

size_t MetaLocalBackend::EstimateColdRecoveryGrowth(const CacheLocationMap &stored,
                                                    const PropertyMap &properties,
                                                    const CacheLocationMap &incoming) noexcept {
    // EnsureKeyInCache installs the full old record before Upsert can shrink any of its fields.
    MetaMemCacheItem item;
    item.MergeLocations(stored);
    item.MergeProperties(properties);
    return kEntryOverhead + item.Size() + item.EstimateMergeGrowth(incoming, {}, /*preserve_key_meta=*/true);
}

size_t MetaLocalBackend::EstimateWriteGrowth(KeyType key,
                                             const CacheLocationMap &locations,
                                             const PropertyMap &properties,
                                             bool replace,
                                             bool preserve_key_meta,
                                             bool *resident) const noexcept {
    const size_t replacement_size =
        replace ? sizeof(MetaMemCacheItem) + MetaMemCacheItem().EstimateMergeGrowth(locations, properties) : 0;
    size_t growth = 0;
    auto estimate = [&](Cache::ObjectPtr value, size_t, const Cache::CacheItemHelper *) -> ssize_t {
        const MetaMemCacheItem &item = *static_cast<MetaMemCacheItem *>(value);
        std::shared_lock lock(ItemMutex(key));
        if (replace) {
            const size_t before = item.Size();
            const size_t after = replacement_size;
            growth = after > before ? after - before : 0;
        } else {
            growth = item.EstimateMergeGrowth(locations, properties, preserve_key_meta);
        }
        return 0;
    };
    const bool found = cache_->ApplyToEntryNoTouch(KeyToView(key), std::ref(estimate));
    if (resident) {
        *resident = found;
    }
    if (!found) {
        growth = replace ? replacement_size
                         : sizeof(MetaMemCacheItem) + MetaMemCacheItem().EstimateMergeGrowth(locations, properties);
        growth += kEntryOverhead;
    }
    return growth;
}

size_t MetaLocalBackend::GetMaxEntrySize() const noexcept {
    if (!cache_) {
        return 0;
    }
    return PerShardCapacity(cache_->GetCapacity(), static_cast<size_t>(shard_mask_) + 1);
}

bool MetaLocalBackend::EstimateEntrySize(const CacheLocationMap &locations,
                                         const PropertyMap &properties,
                                         size_t &out_entry_bytes) const noexcept {
    out_entry_bytes =
        kEntryOverhead + sizeof(MetaMemCacheItem) + MetaMemCacheItem().EstimateMergeGrowth(locations, properties);
    return true;
}

ErrorCode MetaLocalBackend::CreateAndInsert(std::string_view key_sv,
                                            const CacheLocationMap &locations,
                                            const PropertyMap &properties) {
    MetaMemCacheItem *item = MetaMemCacheItem::Create(locations, properties);
    item->TouchAccessTime();
    size_t charge = item->Size();
    // We must pass &handle (not nullptr) so that when strict_capacity_limit
    // is enabled and capacity is exceeded, Insert returns EC_NOSPC instead
    // of silently discarding the entry with EC_OK.
    Cache::Handle *handle = nullptr;
    ErrorCode ret = cache_->Insert(key_sv, item, &kItemHelper, charge, &handle);
    if (ret != EC_OK) {
        MetaMemCacheItem::Deleter(item, nullptr);
    } else if (handle) {
        cache_->Release(handle);
    }
    return ret;
}

ErrorCode MetaLocalBackend::CreateAndInsertIfAbsent(std::string_view key_sv,
                                                    const CacheLocationMap &locations,
                                                    const PropertyMap &properties) {
    MetaMemCacheItem *item = MetaMemCacheItem::Create(locations, properties);
    item->TouchAccessTime();
    size_t charge = item->Size();
    Cache::Handle *handle = nullptr;
    ErrorCode ret = cache_->InsertIfAbsent(key_sv, item, &kItemHelper, charge, &handle);
    if (ret != EC_OK && ret != EC_EXIST) {
        MetaMemCacheItem::Deleter(item, nullptr);
    } else if (handle) {
        cache_->Release(handle);
    }
    return ret;
}

ErrorCode MetaLocalBackend::UpdateHandleInPlace(KeyType key,
                                                Cache::Handle *handle,
                                                const CacheLocationMap &locations,
                                                const PropertyMap &properties,
                                                bool check_capacity,
                                                CacheLocationVector *retired_locations) {
    assert(handle != nullptr);
    MetaMemCacheItem *existing = static_cast<MetaMemCacheItem *>(cache_->Value(handle));
    const size_t available = check_capacity ? cache_->GetAvailableCapacity(KeyToView(key)) : 0;
    ssize_t charge_delta = 0;
    {
        std::unique_lock<std::shared_mutex> lock(ItemMutex(key));
        if (check_capacity && existing->EstimateMergeGrowth(locations, properties) > available) {
            return EC_NOSPC;
        }
        existing->TouchAccessTime();
        charge_delta += existing->MergeLocations(locations, retired_locations);
        charge_delta += existing->MergeProperties(properties);
    }
    if (charge_delta != 0) {
        cache_->AdjustCharge(handle, charge_delta);
    }
    return EC_OK;
}

ErrorCode MetaLocalBackend::UpdateHandleInPlaceSingleLocation(KeyType key,
                                                              Cache::Handle *handle,
                                                              const LocationId &location_id,
                                                              CacheLocationConstPtr location,
                                                              CacheLocationVector *retired_locations) {
    assert(handle != nullptr);
    MetaMemCacheItem *existing = static_cast<MetaMemCacheItem *>(cache_->Value(handle));
    const size_t available = cache_->GetAvailableCapacity(KeyToView(key));
    ssize_t charge_delta = 0;
    {
        std::unique_lock<std::shared_mutex> lock(ItemMutex(key));
        if (existing->EstimateLocationGrowth(location_id, location, true) > available) {
            return EC_NOSPC;
        }
        existing->TouchAccessTime();
        charge_delta = existing->UpsertLocation(location_id, std::move(location), retired_locations);
    }
    if (charge_delta != 0) {
        cache_->AdjustCharge(handle, charge_delta);
    }
    return EC_OK;
}

ErrorCode MetaLocalBackend::CreateAndInsertSingleLocation(std::string_view key_sv,
                                                          const LocationId &location_id,
                                                          CacheLocationConstPtr location) {
    MetaMemCacheItem *item = MetaMemCacheItem::CreateSingleLocation(location_id, std::move(location));
    item->TouchAccessTime();
    const size_t charge = item->Size();
    Cache::Handle *handle = nullptr;
    const ErrorCode ec = cache_->Insert(key_sv, item, &kItemHelper, charge, &handle);
    if (ec != EC_OK) {
        MetaMemCacheItem::Deleter(item, nullptr);
    } else if (handle) {
        cache_->Release(handle);
    }
    return ec;
}

ErrorCode MetaLocalBackend::UpsertSingleLocationForOneKey(KeyType key,
                                                          const LocationId &location_id,
                                                          const CacheLocationConstPtr &location) {
    const std::string_view key_view = KeyToView(key);
    Cache::Handle *handle = cache_->Lookup(key_view);
    if (handle) {
        const ErrorCode ec = UpdateHandleInPlaceSingleLocation(key, handle, location_id, location);
        cache_->Release(handle);
        return ec;
    }
    return CreateAndInsertSingleLocation(key_view, location_id, location);
}

// ---------------------------------------------------------------------------
// Per-key helpers
// ---------------------------------------------------------------------------

ErrorCode MetaLocalBackend::UpsertForOneKey(KeyType key,
                                            const CacheLocationMap &locations,
                                            const PropertyMap &properties,
                                            bool check_capacity,
                                            MutationDelta *delta) {
    const std::string_view key_sv = KeyToView(key);
    if (auto *handle = cache_->Lookup(key_sv)) {
        const auto release = [this](Cache::Handle *held) { cache_->Release(held); };
        std::unique_ptr<Cache::Handle, decltype(release)> guard(handle, release);
        if (delta) {
            delta->existed = true;
        }
        const auto update_ec =
            UpdateHandleInPlace(key, handle, locations, properties, check_capacity, delta ? &delta->retired : nullptr);
        if (update_ec != EC_OK) {
            KVCM_LOG_ERROR("local backend fail to update key[%ld] in upsert, ec[%d]", key, update_ec);
        }
        return update_ec;
    }
    ErrorCode insert_ec = CreateAndInsert(key_sv, locations, properties);
    if (insert_ec != EC_OK) {
        KVCM_LOG_ERROR("local backend fail to insert key[%ld] in upsert, ec[%d]", key, insert_ec);
        return insert_ec;
    }
    return EC_OK;
}

ErrorCode MetaLocalBackend::DeleteForOneKey(KeyType key) { return cache_->Erase(KeyToView(key)) ? EC_OK : EC_NOENT; }

ErrorCode MetaLocalBackend::DeleteLocationsForOneKey(KeyType key,
                                                     const LocationIdVector &location_ids,
                                                     CacheLocationVector *retired_locations) {
    std::string_view key_sv = KeyToView(key);
    Cache::Handle *handle = cache_->Lookup(key_sv);
    if (!handle) {
        return EC_NOENT;
    }
    MetaMemCacheItem *item = static_cast<MetaMemCacheItem *>(cache_->Value(handle));
    item->TouchAccessTime();
    ssize_t charge_delta = 0;
    {
        std::unique_lock<std::shared_mutex> lock(ItemMutex(key));
        charge_delta = item->EraseLocations(location_ids, retired_locations);
    }
    if (charge_delta != 0) {
        cache_->AdjustCharge(handle, charge_delta);
    }
    cache_->Release(handle);
    return EC_OK;
}

ErrorCode MetaLocalBackend::WriteWithDelta(
    KeyType key, const CacheLocationMap &locations, const PropertyMap &properties, bool replace, MutationDelta &delta) {
    delta.retired.clear();
    delta.existed = false;
    if (!replace) {
        delta.retired.reserve(locations.size());
        return UpsertForOneKey(key, locations, properties, true, &delta);
    }
    const auto ec = GetForOneKeyForMaintenance(key, nullptr, nullptr, &delta.retired);
    if (ec != EC_OK && ec != EC_NOENT) {
        return ec;
    }
    delta.existed = ec == EC_OK;
    const auto capacity = CheckWriteCapacity(key, locations, properties, true);
    return capacity == EC_OK ? CreateAndInsert(KeyToView(key), locations, properties) : capacity;
}

ErrorCode MetaLocalBackend::DeleteWithDelta(KeyType key, const LocationIdVector *location_ids, MutationDelta &delta) {
    delta.retired.clear();
    if (location_ids) {
        delta.retired.reserve(location_ids->size());
        const auto ec = DeleteLocationsForOneKey(key, *location_ids, &delta.retired);
        delta.existed = ec == EC_OK;
        return ec;
    }
    const auto ec = GetForOneKeyForMaintenance(key, nullptr, nullptr, &delta.retired);
    delta.existed = ec == EC_OK;
    return ec == EC_OK ? DeleteForOneKey(key) : ec;
}

// ---------------------------------------------------------------------------
// Write operations (unconditional)
// ---------------------------------------------------------------------------

std::vector<ErrorCode> MetaLocalBackend::Put(RequestContext * /*request_context*/,
                                             const KeyTypeVec &keys,
                                             const CacheLocationMapVector &locations,
                                             const PropertyMapVector &properties) noexcept {
    std::vector<ErrorCode> results(keys.size(), EC_OK);
    for (size_t i = 0; i < keys.size(); ++i) {
        results[i] = CheckWriteCapacity(keys[i], locations[i], properties[i], true);
        if (results[i] == EC_OK) {
            results[i] = CreateAndInsert(KeyToView(keys[i]), locations[i], properties[i]);
        }
    }
    return results;
}

std::vector<ErrorCode> MetaLocalBackend::PutIfAbsent(RequestContext * /*request_context*/,
                                                     const KeyTypeVec &keys,
                                                     const CacheLocationMapVector &locations,
                                                     const PropertyMapVector &properties) noexcept {
    std::vector<ErrorCode> results(keys.size(), EC_OK);
    for (size_t i = 0; i < keys.size(); ++i) {
        results[i] = CreateAndInsertIfAbsent(KeyToView(keys[i]), locations[i], properties[i]);
    }
    return results;
}

ErrorCode MetaLocalBackend::CompareAndUpsertLocations(RequestContext *request_context,
                                                      KeyType key,
                                                      const CacheLocationMap &expected,
                                                      const CacheLocationMap &replacement) noexcept {
    if (expected.empty() || expected.size() != replacement.size()) {
        return EC_BADARGS;
    }
    const KeyVector keys{key};
    LocationIdsPerKey ids(1);
    for (const auto &[id, row] : expected) {
        if (!row || !replacement.count(id)) {
            return EC_BADARGS;
        }
        ids[0].push_back(id);
    }
    LocationsPerKey current;
    const auto read = GetLocationsForMaintenance(request_context, keys, ids, current);
    for (size_t i = 0; i < ids[0].size(); ++i) {
        if (read[0][i] != EC_OK || !current[0][i] || !current[0][i]->Equals(*expected.at(ids[0][i]))) {
            return EC_MISMATCH;
        }
    }
    return Upsert(request_context, keys, {replacement}, {{}})[0];
}

std::vector<ErrorCode> MetaLocalBackend::Upsert(RequestContext * /*request_context*/,
                                                const KeyTypeVec &keys,
                                                const CacheLocationMapVector &locations,
                                                const PropertyMapVector &properties) noexcept {
    std::vector<ErrorCode> results(keys.size(), EC_OK);
    bool has_duplicate_keys = false;
    bool keys_are_sorted = true;
    for (size_t i = 1; i < keys.size(); ++i) {
        has_duplicate_keys = has_duplicate_keys || keys[i] == keys[i - 1];
        keys_are_sorted = keys_are_sorted && keys[i - 1] <= keys[i];
    }
    if (!has_duplicate_keys && !keys_are_sorted) {
        std::unordered_set<KeyType> seen_keys;
        seen_keys.reserve(keys.size());
        for (const KeyType key : keys) {
            if (!seen_keys.insert(key).second) {
                has_duplicate_keys = true;
                break;
            }
        }
    }
    if (has_duplicate_keys) {
        // Preserve the historical request-order merge semantics for the
        // general backend API. ReportEvent supplies sorted unique keys and
        // therefore stays on the batched-LRU fast path below.
        for (size_t i = 0; i < keys.size(); ++i) {
            results[i] = UpsertForOneKey(keys[i], locations[i], properties[i], true);
        }
        return results;
    }

    std::vector<std::string_view> key_views(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        key_views[i] = KeyToView(keys[i]);
    }
    std::vector<Cache::Handle *> handles(keys.size(), nullptr);
    cache_->LookupBatch(key_views.data(), key_views.size(), handles.data());
    const size_t missing_count = static_cast<size_t>(std::count(handles.begin(), handles.end(), nullptr));
    if (missing_count > 0 && missing_count < handles.size()) {
        // Updating every hit before inserting every miss reorders a mixed
        // request. Besides partial-field merge semantics, order is observable
        // under strict capacity because in-place charge growth is admitted
        // differently from a new insertion. Preserve the original per-key
        // behavior for this uncommon shape. Existing handles were already
        // acquired in one batch, but are updated/released at their original
        // position so a preceding insert still observes the preceding cache
        // charge. All-hit updates and all-miss creates retain the fully
        // batched-LRU fast paths below.
        for (size_t i = 0; i < keys.size(); ++i) {
            if (handles[i]) {
                results[i] = UpdateHandleInPlace(keys[i], handles[i], locations[i], properties[i], true);
                cache_->Release(handles[i]);
            } else {
                results[i] = CreateAndInsert(key_views[i], locations[i], properties[i]);
            }
        }
        return results;
    }

    if (missing_count == 0) {
        for (size_t i = 0; i < keys.size(); ++i) {
            results[i] = UpdateHandleInPlace(keys[i], handles[i], locations[i], properties[i], true);
        }
        cache_->ReleaseBatch(handles.data(), handles.size());
        return results;
    }

    // The mixed shape returned above, so every handle is null here. Avoid a
    // pointless ReleaseBatch shard-group allocation and retain ordered insert
    // semantics for the all-new-key path.
    assert(missing_count == handles.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        results[i] = CreateAndInsert(key_views[i], locations[i], properties[i]);
    }
    return results;
}

std::vector<ErrorCode> MetaLocalBackend::UpsertSingleLocations(RequestContext * /*request_context*/,
                                                               const KeyTypeVec &keys,
                                                               const LocationIdRefVector &location_ids,
                                                               const CacheLocationVector &locations) noexcept {
    SingleLocationRmwScratch scratch;
    PrepareSingleLocationRmwScratch(keys.size(), scratch);
    std::vector<ErrorCode> results;
    results.reserve(keys.size());
    UpsertSingleLocationsInto(nullptr, keys, location_ids, locations, results, scratch);
    return results;
}

void MetaLocalBackend::PrepareSingleLocationRmwScratch(size_t max_count, SingleLocationRmwScratch &scratch) noexcept {
    scratch.ReleaseRetainedHandles();
    scratch.retired_locations.clear();
    scratch.key_views.reserve(max_count);
    scratch.handles.reserve(max_count);
    scratch.retired_locations.reserve(max_count);
    cache_->PrepareBatchOperationScratch(max_count, &scratch.cache_batch);
}

void MetaLocalBackend::UpsertSingleLocationsInto(RequestContext * /*request_context*/,
                                                 const KeyTypeVec &keys,
                                                 const LocationIdRefVector &location_ids,
                                                 const CacheLocationVector &locations,
                                                 std::vector<ErrorCode> &results,
                                                 SingleLocationRmwScratch &scratch) noexcept {
    if (keys.size() != location_ids.size() || keys.size() != locations.size()) {
        results.assign(keys.size(), EC_BADARGS);
        return;
    }
    if (keys.empty()) {
        results.clear();
        return;
    }
    results.assign(keys.size(), EC_OK);
    for (size_t i = 0; i < keys.size(); ++i) {
        if (location_ids[i] == nullptr || !locations[i] || locations[i]->id() != *location_ids[i]) {
            // The method is a batch write: do not report EC_OK for valid-looking
            // entries when a malformed sibling prevents the batch from being
            // applied. This also matches the generic backend adapter.
            results.assign(keys.size(), EC_BADARGS);
            return;
        }
    }

    bool has_duplicate_keys = false;
    bool keys_are_sorted = true;
    for (size_t i = 1; i < keys.size(); ++i) {
        has_duplicate_keys = has_duplicate_keys || keys[i] == keys[i - 1];
        keys_are_sorted = keys_are_sorted && keys[i - 1] <= keys[i];
    }
    if (!has_duplicate_keys && !keys_are_sorted) {
        std::unordered_set<KeyType> seen_keys;
        seen_keys.reserve(keys.size());
        for (const KeyType key : keys) {
            if (!seen_keys.insert(key).second) {
                has_duplicate_keys = true;
                break;
            }
        }
    }
    if (has_duplicate_keys) {
        for (size_t i = 0; i < keys.size(); ++i) {
            results[i] = UpsertSingleLocationForOneKey(keys[i], *location_ids[i], locations[i]);
        }
        return;
    }

    scratch.key_views.resize(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        scratch.key_views[i] = KeyToView(keys[i]);
    }
    scratch.handles.assign(keys.size(), nullptr);
    cache_->LookupBatchWithScratch(
        scratch.key_views.data(), scratch.key_views.size(), scratch.handles.data(), &scratch.cache_batch);
    const size_t missing_count =
        static_cast<size_t>(std::count(scratch.handles.begin(), scratch.handles.end(), nullptr));
    if (missing_count == 0) {
        for (size_t i = 0; i < keys.size(); ++i) {
            results[i] = UpdateHandleInPlaceSingleLocation(keys[i], scratch.handles[i], *location_ids[i], locations[i]);
        }
        cache_->ReleaseBatchWithScratch(scratch.handles.data(), scratch.handles.size(), &scratch.cache_batch);
        return;
    }
    if (missing_count == scratch.handles.size()) {
        for (size_t i = 0; i < keys.size(); ++i) {
            results[i] = CreateAndInsertSingleLocation(scratch.key_views[i], *location_ids[i], locations[i]);
        }
        return;
    }

    // Preserve request order for the mixed hit/miss shape. Capacity admission
    // can observe whether an earlier item was inserted or grew in place.
    for (size_t i = 0; i < keys.size(); ++i) {
        if (scratch.handles[i]) {
            results[i] = UpdateHandleInPlaceSingleLocation(keys[i], scratch.handles[i], *location_ids[i], locations[i]);
            cache_->Release(scratch.handles[i]);
        } else {
            results[i] = CreateAndInsertSingleLocation(scratch.key_views[i], *location_ids[i], locations[i]);
        }
    }
}

void MetaLocalBackend::UpsertSingleLocationsUsingRetainedHandlesInto(RequestContext * /*request_context*/,
                                                                     const KeyTypeVec &keys,
                                                                     const LocationIdRefVector &location_ids,
                                                                     CacheLocationVector &locations,
                                                                     const std::vector<size_t> &read_indices,
                                                                     std::vector<ErrorCode> &results,
                                                                     SingleLocationRmwScratch &scratch) noexcept {
    auto fail_and_release = [&results, &scratch, &keys](ErrorCode ec) {
        results.assign(keys.size(), ec);
        scratch.ReleaseRetainedHandles();
    };
    if (keys.size() != location_ids.size() || keys.size() != locations.size() || keys.size() != read_indices.size()) {
        fail_and_release(EC_BADARGS);
        return;
    }
    if (keys.empty()) {
        results.clear();
        scratch.ReleaseRetainedHandles();
        return;
    }
    if (scratch.retained_handle_owner != cache_.get()) {
        fail_and_release(EC_BADARGS);
        return;
    }

    results.assign(keys.size(), EC_OK);
    size_t previous_read_index = 0;
    for (size_t i = 0; i < keys.size(); ++i) {
        const size_t read_index = read_indices[i];
        if (read_index >= scratch.handles.size() || read_index >= scratch.key_views.size() ||
            (i > 0 && read_index <= previous_read_index) || location_ids[i] == nullptr || !locations[i] ||
            locations[i]->id() != *location_ids[i] || scratch.key_views[read_index] != KeyToView(keys[i])) {
            fail_and_release(EC_BADARGS);
            return;
        }
        previous_read_index = read_index;
    }

    // A modifier may skip some read hits. Release those before inserting new
    // keys so pinned, unrelated entries cannot change strict-capacity behavior.
    size_t selected_position = 0;
    for (size_t read_index = 0; read_index < scratch.handles.size(); ++read_index) {
        if (selected_position < read_indices.size() && read_indices[selected_position] == read_index) {
            ++selected_position;
            continue;
        }
        if (scratch.handles[read_index]) {
            cache_->Release(scratch.handles[read_index]);
            scratch.handles[read_index] = nullptr;
        }
    }

    for (size_t i = 0; i < keys.size(); ++i) {
        Cache::Handle *handle = scratch.handles[read_indices[i]];
        if (handle) {
            results[i] = UpdateHandleInPlaceSingleLocation(
                keys[i], handle, *location_ids[i], std::move(locations[i]), &scratch.retired_locations);
        } else {
            results[i] = CreateAndInsertSingleLocation(
                scratch.key_views[read_indices[i]], *location_ids[i], std::move(locations[i]));
        }
    }
    scratch.ReleaseRetainedHandles();
}

std::vector<ErrorCode> MetaLocalBackend::Delete(RequestContext * /*request_context*/, const KeyTypeVec &keys) noexcept {
    std::vector<ErrorCode> results(keys.size(), EC_OK);
    for (size_t i = 0; i < keys.size(); ++i) {
        results[i] = DeleteForOneKey(keys[i]);
    }
    return results;
}

std::vector<ErrorCode> MetaLocalBackend::DeleteLocations(RequestContext * /*request_context*/,
                                                         const KeyTypeVec &keys,
                                                         const LocationIdsPerKey &location_ids) noexcept {
    std::vector<ErrorCode> results(keys.size(), EC_OK);
    for (size_t i = 0; i < keys.size(); ++i) {
        if (location_ids[i].empty()) {
            continue;
        }
        results[i] = DeleteLocationsForOneKey(keys[i], location_ids[i]);
    }
    return results;
}

// ---------------------------------------------------------------------------
// Write operations (PutIfAbsent + conditional with previous_error_codes)
// ---------------------------------------------------------------------------

std::vector<ErrorCode> MetaLocalBackend::Put(RequestContext *request_context,
                                             const KeyTypeVec &keys,
                                             const CacheLocationMapVector &locations,
                                             const PropertyMapVector &properties,
                                             const std::vector<ErrorCode> &previous_error_codes) noexcept {
    std::vector<ErrorCode> results(keys.size(), EC_OK);
    for (size_t i = 0; i < keys.size(); ++i) {
        results[i] = (previous_error_codes[i] == EC_OK)
                         ? CreateAndInsert(KeyToView(keys[i]), locations[i], properties[i])
                         : previous_error_codes[i];
    }
    return results;
}

std::vector<ErrorCode> MetaLocalBackend::PutIfAbsent(RequestContext *request_context,
                                                     const KeyTypeVec &keys,
                                                     const CacheLocationMapVector &locations,
                                                     const PropertyMapVector &properties,
                                                     const std::vector<ErrorCode> &previous_error_codes) noexcept {
    std::vector<ErrorCode> results(keys.size(), EC_OK);
    for (size_t i = 0; i < keys.size(); ++i) {
        results[i] = (previous_error_codes[i] == EC_OK)
                         ? CreateAndInsertIfAbsent(KeyToView(keys[i]), locations[i], properties[i])
                         : previous_error_codes[i];
    }
    return results;
}

std::vector<ErrorCode> MetaLocalBackend::Upsert(RequestContext *request_context,
                                                const KeyTypeVec &keys,
                                                const CacheLocationMapVector &locations,
                                                const PropertyMapVector &properties,
                                                const std::vector<ErrorCode> &previous_error_codes) noexcept {
    std::vector<ErrorCode> results(keys.size(), EC_OK);
    for (size_t i = 0; i < keys.size(); ++i) {
        results[i] = (previous_error_codes[i] == EC_OK) ? UpsertForOneKey(keys[i], locations[i], properties[i], false)
                                                        : previous_error_codes[i];
    }
    return results;
}

std::vector<ErrorCode> MetaLocalBackend::Delete(RequestContext *request_context,
                                                const KeyTypeVec &keys,
                                                const std::vector<ErrorCode> &previous_error_codes) noexcept {
    std::vector<ErrorCode> results(keys.size(), EC_OK);
    for (size_t i = 0; i < keys.size(); ++i) {
        results[i] = (previous_error_codes[i] == EC_OK) ? DeleteForOneKey(keys[i]) : previous_error_codes[i];
    }
    return results;
}

std::vector<ErrorCode> MetaLocalBackend::DeleteLocations(RequestContext *request_context,
                                                         const KeyTypeVec &keys,
                                                         const LocationIdsPerKey &location_ids,
                                                         const std::vector<ErrorCode> &previous_error_codes) noexcept {
    std::vector<ErrorCode> results(keys.size(), EC_OK);
    for (size_t i = 0; i < keys.size(); ++i) {
        if (location_ids[i].empty()) {
            results[i] = previous_error_codes[i];
            continue;
        }
        results[i] = (previous_error_codes[i] == EC_OK) ? DeleteLocationsForOneKey(keys[i], location_ids[i])
                                                        : previous_error_codes[i];
    }
    return results;
}

// ---------------------------------------------------------------------------
// Read operations
// ---------------------------------------------------------------------------

ErrorCode MetaLocalBackend::GetForOneKeyForMaintenance(KeyType key,
                                                       CacheLocationMap *out_location_map,
                                                       std::vector<LocationId> *out_location_ids,
                                                       CacheLocationVector *out_values) {
    ErrorCode result = EC_OK;
    const bool found = cache_->ApplyToEntryNoTouch(
        KeyToView(key),
        [&](Cache::ObjectPtr value, size_t /*charge*/, const Cache::CacheItemHelper * /*helper*/) -> ssize_t {
            if (value == nullptr) {
                result = EC_ERROR;
                return 0;
            }
            const auto *item = static_cast<const MetaMemCacheItem *>(value);
            std::shared_lock lock(ItemMutex(key));
            if (out_location_map) {
                item->CopyLocations(*out_location_map);
            }
            if (out_location_ids) {
                out_location_ids->reserve(item->LocationCount());
                item->ForEachLocation([out_location_ids](const LocationId &location_id, const CacheLocationConstPtr &) {
                    out_location_ids->push_back(location_id);
                });
            }
            if (out_values) {
                item->ForEachLocation([out_values](const LocationId &, const CacheLocationConstPtr &location) {
                    out_values->push_back(location);
                });
            }
            return 0;
        });
    return found ? result : EC_NOENT;
}

std::vector<ErrorCode>
MetaLocalBackend::PeekLocationValues(const KeyTypeVec &keys,
                                     CompactLocationsPerKey &out_locations,
                                     const std::function<bool(const CacheLocation &)> &prefix_filter) {
    out_locations.Clear(keys.size(), keys.size());
    std::vector<ErrorCode> results(keys.size(), EC_NOENT);
    auto &values = out_locations.values;
    size_t i = 0;
    // Reuse one callback for the batch. A normal Lookup would promote the entry in the LRU.
    const auto append = [&](Cache::ObjectPtr value, size_t, const Cache::CacheItemHelper *) -> ssize_t {
        if (!value) {
            results[i] = EC_ERROR;
            return 0;
        }
        std::shared_lock lock(ItemMutex(keys[i]));
        static_cast<const MetaMemCacheItem *>(value)->ForEachLocation(
            [&values](const LocationId &, const CacheLocationConstPtr &location) { values.push_back(location); });
        results[i] = EC_OK;
        return 0;
    };
    const std::function<ssize_t(Cache::ObjectPtr, size_t, const Cache::CacheItemHelper *)> visit = std::cref(append);
    for (; i < keys.size(); ++i) {
        const size_t begin = values.size();
        cache_->ApplyToEntryNoTouch(KeyToView(keys[i]), visit);
        if (prefix_filter) {
            const auto end = std::remove_if(values.begin() + begin, values.end(), [&](const auto &location) {
                return !location || !prefix_filter(*location);
            });
            values.erase(end, values.end());
            if (values.size() == begin) {
                out_locations.offsets.resize(keys.size() + 1, begin);
                break;
            }
        }
        out_locations.FinishKey();
    }
    return results;
}

template <bool kNeedStoredTime, typename OnHit, typename OnMiss>
void MetaLocalBackend::BatchLookupItems(
    const KeyType *keys, size_t key_count, std::vector<ErrorCode> &results, OnHit &&on_hit, OnMiss &&on_miss) noexcept {
    if (key_count == 0) {
        return;
    }
    CompactReadScratchLease scratch_lease(key_count);
    auto &scratch = scratch_lease.get();
    auto &revisit_intervals = scratch.revisit_intervals;
    revisit_intervals.clear();
    if (revisit_histogram_) {
        revisit_intervals.reserve(key_count);
    }
    auto &key_views = scratch.key_views;
    key_views.resize(key_count);
    for (size_t i = 0; i < key_count; ++i) {
        key_views[i] = KeyToView(keys[i]);
    }
    auto &handles = scratch.handles;
    handles.assign(key_count, nullptr);
    cache_->PrepareBatchOperationScratch(key_count, &scratch.cache_batch);
    cache_->LookupBatchWithScratch(key_views.data(), key_count, handles.data(), &scratch.cache_batch);

    const int64_t access_time_us = TimestampUtil::GetCurrentTimeUs();
    for (size_t i = 0; i < key_count; ++i) {
        Cache::Handle *handle = handles[i];
        if (!handle) {
            results[i] = EC_NOENT;
            on_miss(i);
            continue;
        }
        auto *item = static_cast<MetaMemCacheItem *>(cache_->Value(handle));
        int64_t stored_time = 0;
        if (kNeedStoredTime || revisit_histogram_) {
            stored_time = item->GetLastAccessTime();
            if (revisit_histogram_ && stored_time > 0 && stored_time <= access_time_us) {
                revisit_intervals.push_back(access_time_us - stored_time);
            }
        }
        item->TouchAccessTime(access_time_us);
        if constexpr (kNeedStoredTime) {
            on_hit(i, item, stored_time);
        } else {
            on_hit(i, item);
        }
    }
    cache_->ReleaseBatchWithScratch(handles.data(), handles.size(), &scratch.cache_batch);
    if (revisit_histogram_) {
        revisit_histogram_->ObserveBatch(revisit_intervals);
    }
}

std::vector<ErrorCode> MetaLocalBackend::Get(RequestContext * /*request_context*/,
                                             const KeyTypeVec &keys,
                                             CacheLocationMapVector &out_locations,
                                             PropertyMapVector &out_properties) noexcept {
    std::vector<ErrorCode> results(keys.size(), EC_OK);
    out_locations.resize(keys.size());
    out_properties.resize(keys.size());
    BatchLookupItems<true>(
        keys.data(),
        keys.size(),
        results,
        [this, &keys, &out_locations, &out_properties](size_t i, MetaMemCacheItem *item, int64_t stored_time) {
            std::shared_lock lock(ItemMutex(keys[i]));
            item->CopyLocations(out_locations[i]);
            item->CopyAllProperties(out_properties[i]);
            out_properties[i][PROPERTY_LRU_TIME] = std::to_string(stored_time);
        },
        [](size_t) {});
    return results;
}

std::vector<ErrorCode> MetaLocalBackend::GetLocations(RequestContext * /*request_context*/,
                                                      const KeyTypeVec &keys,
                                                      CacheLocationMapVector &out_locations) noexcept {
    std::vector<ErrorCode> results(keys.size(), EC_OK);
    out_locations.resize(keys.size());
    BatchLookupItems(
        keys.data(),
        keys.size(),
        results,
        [this, &keys, &out_locations](size_t i, MetaMemCacheItem *item) {
            std::shared_lock lock(ItemMutex(keys[i]));
            item->CopyLocations(out_locations[i]);
        },
        [](size_t) {});
    return results;
}

std::vector<ErrorCode> MetaLocalBackend::GetLocationValues(RequestContext * /*request_context*/,
                                                           const KeyTypeVec &keys,
                                                           LocationsPerKey &out_locations) noexcept {
    std::vector<ErrorCode> results(keys.size(), EC_OK);
    out_locations.clear();
    out_locations.resize(keys.size());
    BatchLookupItems(
        keys.data(),
        keys.size(),
        results,
        [this, &keys, &out_locations](size_t i, MetaMemCacheItem *item) {
            std::shared_lock lock(ItemMutex(keys[i]));
            auto &values = out_locations[i];
            values.reserve(item->LocationCount());
            item->ForEachLocation(
                [&values](const LocationId &, const CacheLocationConstPtr &location) { values.push_back(location); });
        },
        [](size_t) {});
    return results;
}

std::vector<ErrorCode> MetaLocalBackend::GetLocationValuesCompact(RequestContext * /*request_context*/,
                                                                  const KeyType *keys,
                                                                  size_t key_count,
                                                                  CompactLocationsPerKey &out_locations) noexcept {
    std::vector<ErrorCode> results(key_count, EC_OK);
    if (key_count != 0 && keys == nullptr) {
        out_locations.Clear(key_count, key_count);
        results.assign(key_count, EC_BADARGS);
        for (size_t i = 0; i < key_count; ++i) {
            out_locations.FinishKey();
        }
        return results;
    }
    const size_t location_capacity = key_count <= std::numeric_limits<size_t>::max() / 4 ? key_count * 4 : key_count;
    out_locations.Clear(key_count, location_capacity);
    BatchLookupItems(
        keys,
        key_count,
        results,
        [this, keys, &out_locations](size_t i, MetaMemCacheItem *item) {
            {
                std::shared_lock lock(ItemMutex(keys[i]));
                item->ForEachLocation([&out_locations](const LocationId &, const CacheLocationConstPtr &location) {
                    out_locations.values.push_back(location);
                });
            }
            out_locations.FinishKey();
        },
        [&out_locations](size_t) { out_locations.FinishKey(); });
    return results;
}

std::vector<std::vector<ErrorCode>> MetaLocalBackend::GetLocations(RequestContext *request_context,
                                                                   const KeyTypeVec &keys,
                                                                   const LocationIdsPerKey &location_ids,
                                                                   LocationsPerKey &out_locations) noexcept {
    std::vector<ErrorCode> ignored_key_error_codes;
    return GetLocationsWithKeyStatus(request_context, keys, location_ids, out_locations, ignored_key_error_codes);
}

std::vector<std::vector<ErrorCode>>
MetaLocalBackend::GetLocationsWithKeyStatus(RequestContext * /*request_context*/,
                                            const KeyTypeVec &keys,
                                            const LocationIdsPerKey &location_ids,
                                            LocationsPerKey &out_locations,
                                            std::vector<ErrorCode> &out_key_error_codes) noexcept {
    assert(keys.size() == location_ids.size());
    std::vector<std::vector<ErrorCode>> results(keys.size());
    out_key_error_codes.assign(keys.size(), EC_OK);
    out_locations.assign(keys.size(), CacheLocationVector{});

    // Targeted RMW commonly reads thousands of one-location keys at once.
    // Group the LRU lookups/releases by cache shard instead of taking the same
    // shard mutex once per key. Handles remain pinned while the immutable
    // CacheLocation pointers are projected below, matching the compact query
    // path's lifetime contract.
    std::vector<std::string_view> key_views(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        key_views[i] = KeyToView(keys[i]);
    }
    std::vector<Cache::Handle *> handles(keys.size(), nullptr);
    cache_->LookupBatch(key_views.data(), key_views.size(), handles.data());
    const int64_t access_time_us = TimestampUtil::GetCurrentTimeUs();
    for (size_t i = 0; i < keys.size(); ++i) {
        out_locations[i].resize(location_ids[i].size());

        Cache::Handle *handle = handles[i];
        if (!handle) {
            out_key_error_codes[i] = EC_NOENT;
            results[i].assign(location_ids[i].size(), EC_NOENT);
            continue;
        }
        auto *item = static_cast<MetaMemCacheItem *>(cache_->Value(handle));
        item->TouchAccessTime(access_time_us);
        results[i].resize(location_ids[i].size());
        {
            std::shared_lock lock(ItemMutex(keys[i]));
            for (size_t j = 0; j < location_ids[i].size(); ++j) {
                const auto *location = item->FindLocation(location_ids[i][j]);
                if (location) {
                    out_locations[i][j] = *location;
                    results[i][j] = EC_OK;
                } else {
                    results[i][j] = EC_NOENT;
                }
            }
        }
    }
    cache_->ReleaseBatch(handles.data(), handles.size());
    return results;
}

std::vector<ErrorCode>
MetaLocalBackend::GetSingleLocationsWithKeyStatus(RequestContext * /*request_context*/,
                                                  const KeyTypeVec &keys,
                                                  const LocationIdRefVector &location_ids,
                                                  CacheLocationVector &out_locations,
                                                  std::vector<ErrorCode> &out_key_error_codes) noexcept {
    SingleLocationRmwScratch scratch;
    PrepareSingleLocationRmwScratch(keys.size(), scratch);
    std::vector<ErrorCode> results;
    results.reserve(keys.size());
    GetSingleLocationsWithKeyStatusInto(
        nullptr, keys, location_ids, out_locations, out_key_error_codes, results, scratch);
    return results;
}

void MetaLocalBackend::GetSingleLocationsWithKeyStatusInto(RequestContext *request_context,
                                                           const KeyTypeVec &keys,
                                                           const LocationIdRefVector &location_ids,
                                                           CacheLocationVector &out_locations,
                                                           std::vector<ErrorCode> &out_key_error_codes,
                                                           std::vector<ErrorCode> &results,
                                                           SingleLocationRmwScratch &scratch,
                                                           bool retain_handles) noexcept {
    GetSingleLocationsWithKeyStatusIntoImpl(request_context,
                                            keys,
                                            location_ids,
                                            &out_locations,
                                            nullptr,
                                            out_key_error_codes,
                                            results,
                                            scratch,
                                            retain_handles);
}

void MetaLocalBackend::GetSingleLocationViewsWithKeyStatusInto(RequestContext *request_context,
                                                               const KeyTypeVec &keys,
                                                               const LocationIdRefVector &location_ids,
                                                               CacheLocationViewVector &out_locations,
                                                               std::vector<ErrorCode> &out_key_error_codes,
                                                               std::vector<ErrorCode> &results,
                                                               SingleLocationRmwScratch &scratch) noexcept {
    GetSingleLocationsWithKeyStatusIntoImpl(request_context,
                                            keys,
                                            location_ids,
                                            nullptr,
                                            &out_locations,
                                            out_key_error_codes,
                                            results,
                                            scratch,
                                            /*retain_handles=*/true);
}

void MetaLocalBackend::GetSingleLocationsWithKeyStatusIntoImpl(RequestContext * /*request_context*/,
                                                               const KeyTypeVec &keys,
                                                               const LocationIdRefVector &location_ids,
                                                               CacheLocationVector *out_owned_locations,
                                                               CacheLocationViewVector *out_borrowed_locations,
                                                               std::vector<ErrorCode> &out_key_error_codes,
                                                               std::vector<ErrorCode> &results,
                                                               SingleLocationRmwScratch &scratch,
                                                               bool retain_handles) noexcept {
    scratch.ReleaseRetainedHandles();
    assert((out_owned_locations == nullptr) != (out_borrowed_locations == nullptr));
    if (out_owned_locations) {
        out_owned_locations->assign(keys.size(), CacheLocationConstPtr{});
    }
    if (out_borrowed_locations) {
        out_borrowed_locations->assign(keys.size(), nullptr);
    }
    out_key_error_codes.assign(keys.size(), EC_OK);
    if (keys.size() != location_ids.size()) {
        out_key_error_codes.assign(keys.size(), EC_BADARGS);
        results.assign(keys.size(), EC_BADARGS);
        return;
    }
    if (keys.empty()) {
        results.clear();
        return;
    }
    results.assign(keys.size(), EC_NOENT);
    scratch.key_views.resize(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        if (location_ids[i] == nullptr) {
            out_key_error_codes.assign(keys.size(), EC_BADARGS);
            results.assign(keys.size(), EC_BADARGS);
            return;
        }
        scratch.key_views[i] = KeyToView(keys[i]);
    }
    scratch.handles.assign(keys.size(), nullptr);
    cache_->LookupBatchWithScratch(
        scratch.key_views.data(), scratch.key_views.size(), scratch.handles.data(), &scratch.cache_batch);
    const int64_t access_time_us = TimestampUtil::GetCurrentTimeUs();
    for (size_t i = 0; i < keys.size(); ++i) {
        Cache::Handle *handle = scratch.handles[i];
        if (!handle) {
            out_key_error_codes[i] = EC_NOENT;
            continue;
        }
        auto *item = static_cast<MetaMemCacheItem *>(cache_->Value(handle));
        item->TouchAccessTime(access_time_us);
        std::shared_lock lock(ItemMutex(keys[i]));
        const auto *location = item->FindLocation(*location_ids[i]);
        if (location) {
            if (out_borrowed_locations) {
                (*out_borrowed_locations)[i] = location->get();
            } else {
                (*out_owned_locations)[i] = *location;
            }
            results[i] = EC_OK;
        }
    }
    if (retain_handles) {
        scratch.retained_handle_owner = cache_.get();
    } else {
        cache_->ReleaseBatchWithScratch(scratch.handles.data(), scratch.handles.size(), &scratch.cache_batch);
    }
}

std::vector<std::vector<ErrorCode>>
MetaLocalBackend::GetLocationsForMaintenance(RequestContext * /*request_context*/,
                                             const KeyTypeVec &keys,
                                             const LocationIdsPerKey &location_ids,
                                             LocationsPerKey &out_locations) noexcept {
    if (keys.size() != location_ids.size()) {
        out_locations.clear();
        return {};
    }
    std::vector<std::vector<ErrorCode>> results(keys.size());
    out_locations.resize(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        results[i].assign(location_ids[i].size(), EC_NOENT);
        out_locations[i].resize(location_ids[i].size());
        const bool found = cache_->ApplyToEntryNoTouch(
            KeyToView(keys[i]),
            [&](Cache::ObjectPtr value, size_t /*charge*/, const Cache::CacheItemHelper * /*helper*/) -> ssize_t {
                if (value == nullptr) {
                    std::fill(results[i].begin(), results[i].end(), EC_ERROR);
                    return 0;
                }
                const auto *item = static_cast<const MetaMemCacheItem *>(value);
                std::shared_lock lock(ItemMutex(keys[i]));
                for (size_t j = 0; j < location_ids[i].size(); ++j) {
                    const auto *location = item->FindLocation(location_ids[i][j]);
                    if (location) {
                        results[i][j] = EC_OK;
                        out_locations[i][j] = *location;
                    }
                }
                return 0;
            });
        if (!found) {
            std::fill(results[i].begin(), results[i].end(), EC_NOENT);
        }
    }
    return results;
}

std::vector<ErrorCode> MetaLocalBackend::GetLocationIds(RequestContext * /*request_context*/,
                                                        const KeyTypeVec &keys,
                                                        LocationIdsPerKey &out_location_ids) noexcept {
    std::vector<ErrorCode> results(keys.size(), EC_OK);
    out_location_ids.resize(keys.size());
    BatchLookupItems(
        keys.data(),
        keys.size(),
        results,
        [this, &keys, &out_location_ids](size_t i, MetaMemCacheItem *item) {
            std::shared_lock lock(ItemMutex(keys[i]));
            auto &ids = out_location_ids[i];
            ids.reserve(item->LocationCount());
            item->ForEachLocation(
                [&ids](const LocationId &location_id, const CacheLocationConstPtr &) { ids.push_back(location_id); });
        },
        [](size_t) {});
    return results;
}

std::vector<ErrorCode> MetaLocalBackend::GetLocationsForMaintenance(RequestContext * /*request_context*/,
                                                                    const KeyTypeVec &keys,
                                                                    CacheLocationMapVector &out_locations) noexcept {
    out_locations.assign(keys.size(), CacheLocationMap{});
    std::vector<ErrorCode> results(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        results[i] = GetForOneKeyForMaintenance(keys[i], &out_locations[i], nullptr);
    }
    return results;
}

std::vector<ErrorCode> MetaLocalBackend::GetLocationIdsForMaintenance(RequestContext * /*request_context*/,
                                                                      const KeyTypeVec &keys,
                                                                      LocationIdsPerKey &out_location_ids) noexcept {
    std::vector<ErrorCode> results(keys.size(), EC_OK);
    out_location_ids.resize(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        results[i] = GetForOneKeyForMaintenance(keys[i], nullptr, &out_location_ids[i]);
    }
    return results;
}

std::vector<ErrorCode> MetaLocalBackend::DeleteLocationsForMaintenance(RequestContext * /*request_context*/,
                                                                       const KeyTypeVec &keys,
                                                                       const LocationIdsPerKey &location_ids) noexcept {
    return DeleteLocationsForMaintenance(nullptr, keys, location_ids, std::vector<ErrorCode>(keys.size(), EC_OK));
}

std::vector<ErrorCode>
MetaLocalBackend::DeleteLocationsForMaintenance(RequestContext * /*request_context*/,
                                                const KeyTypeVec &keys,
                                                const LocationIdsPerKey &location_ids,
                                                const std::vector<ErrorCode> &previous_error_codes) noexcept {
    if (keys.size() != location_ids.size() || keys.size() != previous_error_codes.size()) {
        return {};
    }
    std::vector<ErrorCode> results(keys.size(), EC_OK);
    for (size_t i = 0; i < keys.size(); ++i) {
        if (previous_error_codes[i] != EC_OK && previous_error_codes[i] != EC_NOENT) {
            results[i] = previous_error_codes[i];
            continue;
        }
        if (location_ids[i].empty()) {
            continue;
        }
        const bool found = cache_->ApplyToEntryNoTouch(
            KeyToView(keys[i]),
            [&](Cache::ObjectPtr value, size_t /*charge*/, const Cache::CacheItemHelper * /*helper*/) -> ssize_t {
                if (value == nullptr) {
                    results[i] = EC_ERROR;
                    return 0;
                }
                auto *item = static_cast<MetaMemCacheItem *>(value);
                std::unique_lock lock(ItemMutex(keys[i]));
                return item->EraseLocations(location_ids[i]);
            });
        if (!found) {
            results[i] = EC_NOENT;
        }
    }
    return results;
}

std::vector<ErrorCode> MetaLocalBackend::GetLocationMapsForMaintenance(RequestContext * /*request_context*/,
                                                                       const KeyTypeVec &keys,
                                                                       CacheLocationMapVector &out_locations) noexcept {
    out_locations.assign(keys.size(), CacheLocationMap{});
    std::vector<ErrorCode> results(keys.size(), EC_ERROR);
    if (!cache_) {
        return results;
    }
    for (size_t i = 0; i < keys.size(); ++i) {
        results[i] = GetForOneKeyForMaintenance(keys[i], &out_locations[i], nullptr);
    }
    return results;
}

std::vector<ErrorCode> MetaLocalBackend::GetProperties(RequestContext * /*request_context*/,
                                                       const KeyTypeVec &keys,
                                                       const std::vector<std::string> &field_names,
                                                       PropertyMapVector &out_properties) noexcept {
    std::vector<ErrorCode> results(keys.size(), EC_OK);
    out_properties.resize(keys.size());
    const bool include_lru_time =
        std::find(field_names.begin(), field_names.end(), PROPERTY_LRU_TIME) != field_names.end();
    BatchLookupItems<true>(
        keys.data(),
        keys.size(),
        results,
        [this, &keys, &field_names, &out_properties, include_lru_time](
            size_t i, MetaMemCacheItem *item, int64_t stored_time) {
            std::shared_lock lock(ItemMutex(keys[i]));
            item->CopySelectedProperties(field_names, out_properties[i]);
            if (include_lru_time) {
                out_properties[i][PROPERTY_LRU_TIME] = std::to_string(stored_time);
            }
        },
        [](size_t) {});
    return results;
}

std::vector<ErrorCode> MetaLocalBackend::Exists(RequestContext * /*request_context*/,
                                                const KeyTypeVec &keys,
                                                std::vector<bool> &out_is_exist_vec) noexcept {
    std::vector<ErrorCode> results(keys.size(), EC_OK);
    out_is_exist_vec.resize(keys.size(), false);

    for (size_t i = 0; i < keys.size(); ++i) {
        out_is_exist_vec[i] = cache_->Exists(KeyToView(keys[i]));
    }
    return results;
}

std::vector<ErrorCode> MetaLocalBackend::ExistsLocation(RequestContext * /*request_context*/,
                                                        const KeyTypeVec &keys,
                                                        std::vector<bool> &out_exists) noexcept {
    std::vector<ErrorCode> results(keys.size(), EC_OK);
    out_exists.resize(keys.size(), false);
    for (size_t i = 0; i < keys.size(); ++i) {
        std::string_view key_sv = KeyToView(keys[i]);
        Cache::Handle *handle = cache_->Lookup(key_sv);
        if (!handle) {
            results[i] = EC_NOENT;
            continue;
        }
        auto *item = static_cast<MetaMemCacheItem *>(cache_->Value(handle));
        {
            std::shared_lock lock(ItemMutex(keys[i]));
            out_exists[i] = !item->LocationsEmpty();
        }
        cache_->Release(handle);
    }
    return results;
}

ErrorCode MetaLocalBackend::ListKeys(RequestContext * /*request_context*/,
                                     const std::string &cursor,
                                     const int64_t limit,
                                     std::string &out_next_cursor,
                                     std::vector<KeyType> &out_keys) noexcept {
    // Treat cursor as shard_id; SCAN_BASE_CURSOR ("0") means start from shard 0.
    int64_t start_shard = 0;
    if (!StringUtil::StrToInt64(cursor.c_str(), start_shard) || start_shard < 0 || start_shard > shard_mask_) {
        return EC_BADARGS;
    }

    uint32_t num_shards = shard_mask_ + 1;
    int64_t collected = 0;

    for (uint32_t i = static_cast<uint32_t>(start_shard); i < num_shards; ++i) {
        cache_->ApplyToSingleShard(i,
                                   [&](const std::string_view &key,
                                       Cache::ObjectPtr /*value*/,
                                       size_t /*charge*/,
                                       const Cache::CacheItemHelper * /*helper*/) {
                                       if (key.size() == sizeof(KeyType)) {
                                           out_keys.push_back(ViewToKey(key));
                                           ++collected;
                                       }
                                   });

        // Check after finishing the entire shard — never truncate mid-shard.
        if (collected >= limit) {
            // Point the next cursor to the following shard for continuation.
            uint32_t next_shard = i + 1;
            out_next_cursor = (next_shard >= num_shards) ? SCAN_BASE_CURSOR : std::to_string(next_shard);
            return EC_OK;
        }
    }

    // All shards exhausted without reaching the limit.
    out_next_cursor = SCAN_BASE_CURSOR;
    return EC_OK;
}

ErrorCode MetaLocalBackend::ScanLocationsForMaintenance(RequestContext * /*request_context*/,
                                                        const std::string &cursor,
                                                        const int64_t limit,
                                                        MaintenanceScanBatch &out) noexcept {
    out.Clear();

    int64_t start_shard = 0;
    if (!StringUtil::StrToInt64(cursor.c_str(), start_shard) || start_shard < 0 || start_shard > shard_mask_) {
        return EC_BADARGS;
    }

    const uint32_t num_shards = shard_mask_ + 1;
    int64_t collected = 0;
    for (uint32_t shard_id = static_cast<uint32_t>(start_shard); shard_id < num_shards; ++shard_id) {
        std::vector<KeyType> shard_keys;
        cache_->ApplyToSingleShard(shard_id,
                                   [&](const std::string_view &key,
                                       Cache::ObjectPtr /*value*/,
                                       size_t /*charge*/,
                                       const Cache::CacheItemHelper * /*helper*/) {
                                       if (key.size() != sizeof(KeyType)) {
                                           return;
                                       }
                                       shard_keys.push_back(ViewToKey(key));
                                   });

        // ApplyToSingleShard owns the LRU shard mutex. Copy each item only
        // after that iteration lock has been released; ApplyToEntryNoTouch
        // then pins the exact shard operation without promoting the entry.
        for (const KeyType key : shard_keys) {
            CacheLocationMap locations;
            const ErrorCode ec = GetForOneKeyForMaintenance(key, &locations, nullptr);
            out.keys.push_back(key);
            out.locations.emplace_back(std::move(locations));
            out.location_results.push_back(ec);
            ++collected;
        }

        if (collected >= limit) {
            const uint32_t next_shard = shard_id + 1;
            out.next_cursor = (next_shard >= num_shards) ? SCAN_BASE_CURSOR : std::to_string(next_shard);
            return EC_OK;
        }
    }

    out.next_cursor = SCAN_BASE_CURSOR;
    return EC_OK;
}

ErrorCode MetaLocalBackend::RandomSample(RequestContext * /*request_context*/,
                                         const int64_t count,
                                         std::vector<KeyType> &out_keys) noexcept {
    if (!cache_) {
        KVCM_LOG_ERROR("local backend not inited");
        return EC_ERROR;
    }
    if (count <= 0) {
        return EC_OK;
    }

    static thread_local std::mt19937 rng(std::random_device{}());
    std::uniform_int_distribution<uint32_t> dist(0, shard_mask_);
    uint32_t shard_id = dist(rng);
    uint32_t shard_collect_count = 0;
    size_t key_collect_count = 0;
    while (key_collect_count < count && shard_collect_count <= shard_mask_) {
        key_collect_count += CollectOldestKeysFromShard(shard_id, count - key_collect_count, out_keys);
        ++shard_collect_count;
        shard_id = (shard_id + 1) & shard_mask_;
    }

    return EC_OK;
}

ErrorCode MetaLocalBackend::SampleReclaimKeys(RequestContext * /*request_context*/,
                                              const int64_t count,
                                              std::vector<KeyType> &out_keys) noexcept {
    out_keys.clear();
    if (!cache_) {
        KVCM_LOG_ERROR("local backend not inited");
        return EC_ERROR;
    }
    if (count <= 0) {
        return EC_OK;
    }

    // Pre-allocate outside shard locks to avoid vector reallocation/copy under
    // LRUCacheShard::mutex_, capped to guard this noexcept path against huge counts.
    out_keys.reserve(std::min<size_t>(static_cast<size_t>(count), kMaxSampleReserveCount));
    return VisitColdestShards(shard_oldest_access_time_.get(),
                              shard_mask_ + 1,
                              sample_times_,
                              count,
                              [this, &out_keys](uint32_t shard_id, size_t batch, size_t &visited) -> ErrorCode {
                                  visited = CollectOldestKeysFromShard(shard_id, batch, out_keys);
                                  return EC_OK;
                              });
}

ErrorCode MetaLocalBackend::SampleReclaimCandidates(RequestContext *context,
                                                    const int64_t count,
                                                    ReclaimCandidateVector &out_candidates,
                                                    bool require_read_success) noexcept {
    return SampleReclaimPartition(context, count, out_candidates, require_read_success, {});
}

ErrorCode MetaLocalBackend::SampleReclaimPartition(RequestContext *,
                                                   int64_t count,
                                                   ReclaimCandidateVector &out_candidates,
                                                   bool require_read_success,
                                                   ReclaimShardPartition partition) noexcept {
    out_candidates.clear();
    if (partition.count == 0 || partition.index >= partition.count) {
        return EC_BADARGS;
    }
    if (!cache_) {
        KVCM_LOG_ERROR("local backend not inited");
        return EC_ERROR;
    }
    if (count <= 0) {
        return EC_OK;
    }

    // Pre-allocate outside shard locks to avoid vector reallocation/copy under
    // LRUCacheShard::mutex_, capped to guard this noexcept path against huge counts.
    out_candidates.reserve(std::min<size_t>(static_cast<size_t>(count), kMaxSampleReserveCount));
    const ErrorCode ec = VisitColdestShards(
        shard_oldest_access_time_.get(),
        shard_mask_ + 1,
        sample_times_,
        count,
        [this, &out_candidates, require_read_success](uint32_t shard_id, size_t batch, size_t &visited) -> ErrorCode {
            return CollectOldestCandidatesFromShard(shard_id, batch, require_read_success, out_candidates, visited);
        },
        partition);
    if (ec != EC_OK) {
        out_candidates.clear();
    }
    return ec;
}

std::vector<ErrorCode>
MetaLocalBackend::GetLastAccessTimesForMaintenance(RequestContext * /*request_context*/,
                                                   const KeyTypeVec &keys,
                                                   std::vector<int64_t> &out_last_access_times) noexcept {
    out_last_access_times.assign(keys.size(), 0);
    std::vector<ErrorCode> results(keys.size(), EC_NOENT);
    if (!cache_) {
        std::fill(results.begin(), results.end(), EC_ERROR);
        return results;
    }

    for (size_t i = 0; i < keys.size(); ++i) {
        const bool found = cache_->ApplyToEntryNoTouch(
            KeyToView(keys[i]),
            [&results, &out_last_access_times, i](
                Cache::ObjectPtr value, size_t /*charge*/, const Cache::CacheItemHelper * /*helper*/) -> ssize_t {
                if (value == nullptr) {
                    results[i] = EC_ERROR;
                    return 0;
                }
                const auto *item = static_cast<const MetaMemCacheItem *>(value);
                out_last_access_times[i] = item->GetLastAccessTime();
                results[i] = EC_OK;
                return 0;
            });
        if (!found) {
            results[i] = EC_NOENT;
        }
    }
    return results;
}

size_t MetaLocalBackend::TouchKeysForMaintenance(const KeyTypeVec &keys) noexcept {
    if (!cache_) {
        return 0;
    }
    size_t touched = 0;
    for (const KeyType key : keys) {
        auto *handle = cache_->Lookup(KeyToView(key));
        if (!handle) {
            continue;
        }
        if (auto *item = static_cast<MetaMemCacheItem *>(cache_->Value(handle)); item) {
            // Bypass GetProperties so maintenance does not record a revisit.
            // Lookup/Release also promotes the entry in the shared metadata LRU.
            item->TouchAccessTime(TimestampUtil::GetCurrentTimeUs());
            ++touched;
        }
        cache_->Release(handle);
    }
    return touched;
}

// return OK to avoid error in MetaIndexer::PersistMetaData()
ErrorCode MetaLocalBackend::PutMetaData(const FieldMap & /*field_maps*/) noexcept { return EC_OK; }

ErrorCode MetaLocalBackend::GetMetaData(FieldMap & /*field_maps*/) noexcept { return EC_NOENT; }

ErrorCode MetaLocalBackend::DeleteMetaData() noexcept { return EC_OK; }

size_t MetaLocalBackend::GetMemUsage() const noexcept {
    // Both instance and aggregate metrics use the same sample. Zero is a valid reading.
    if (const auto usage = sampled_usage_bytes_.lock()) {
        return usage->load(std::memory_order_relaxed);
    }
    return cache_ ? cache_->GetUsage() : 0;
}

bool MetaLocalBackend::GetCacheHashSeed(uint32_t &out_hash_seed) const noexcept {
    if (!cache_) {
        return false;
    }
    out_hash_seed = cache_->GetHashSeed();
    return true;
}

int64_t MetaLocalBackend::GetOldestAccessTime() const noexcept {
    if (!cache_) {
        return INT64_MAX;
    }
    int64_t oldest = INT64_MAX;
    size_t num_shards = shard_mask_ + 1;
    for (size_t s = 0; s < num_shards; ++s) {
        oldest = std::min(oldest, shard_oldest_access_time_[s].load(std::memory_order_relaxed));
    }
    return oldest;
}

size_t MetaLocalBackend::CollectOldestKeysFromShard(uint32_t shard_id, size_t count, std::vector<KeyType> &out_keys) {
    return cache_->ApplyToOldestKeyValuesInShard(
        shard_id, count, [&out_keys](const std::string_view &key_sv, Cache::ObjectPtr /*value*/) {
            if (key_sv.size() == sizeof(KeyType)) {
                out_keys.push_back(ViewToKey(key_sv));
            }
        });
}

ErrorCode MetaLocalBackend::CollectOldestCandidatesFromShard(uint32_t shard_id,
                                                             size_t count,
                                                             bool require_read_success,
                                                             ReclaimCandidateVector &out_candidates,
                                                             size_t &out_visited) {
    // Keep lambda capture to a single reference (8 B) so it fits inside
    // std::function's small-buffer optimization without per-shard heap allocation.
    struct CandidateCollector {
        ReclaimCandidateVector &out;
        bool require_read_success;
        bool read_error = false;
    };
    CandidateCollector collector{out_candidates, require_read_success};
    auto callback = [&collector](const std::string_view &key_sv, Cache::ObjectPtr value) {
        if (collector.read_error || key_sv.size() != sizeof(KeyType)) {
            return;
        }
        if (value != nullptr) {
            const auto *item = static_cast<const MetaMemCacheItem *>(value);
            collector.out.push_back({ViewToKey(key_sv), item->GetLastAccessTime()});
            return;
        }
        if (collector.require_read_success) {
            collector.read_error = true;
            return;
        }
        collector.out.push_back({ViewToKey(key_sv), 0});
    };
    static_assert(sizeof(callback) <= sizeof(void *) * 2,
                  "Candidate collector callback should stay within std::function SBO");
    out_visited = cache_->ApplyToOldestKeyValuesInShard(shard_id, count, callback);
    return collector.read_error ? EC_ERROR : EC_OK;
}

} // namespace kv_cache_manager
