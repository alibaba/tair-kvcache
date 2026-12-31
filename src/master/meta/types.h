#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "src/master/common/error_code.h"
#include "src/master/meta/cache_location.h"

namespace kv_cache_manager {

// =============================================================================
// Common type aliases used across the meta module.
//
// These aliases used to be scattered across MetaIndexer / MetaStorageBackend /
// MetaStorageBackendManager etc. as nested `using` declarations, which forced
// every consumer to spell `MetaIndexer::KeyVector`, `MetaStorageBackend::FieldMap`
// and so on. Centralising them in this single header gives the meta module a
// stable, dependency-free vocabulary that other components can rely on.
//
// Do **not** put aliases that are tightly coupled to a specific class
// (e.g. `BlockCacheLocationsMeta::location_map_t`) here - keep them next to
// the owning class. This file is intended for primitives that span the whole
// module.
// =============================================================================

// ---------- Storage primitives ----------
using KeyType = int64_t;
using KeyVector = std::vector<KeyType>;
// Alias preserved for backwards compatibility with existing call sites that
// still reference the old `KeyTypeVec` spelling.
using KeyTypeVec = KeyVector;

// A key selected for LRU reclamation together with the access timestamp used
// to rank it. A zero timestamp means that the backend could not provide a
// usable value; callers preserve the historical best-effort behavior by
// treating such candidates as the oldest entries.
struct ReclaimCandidate {
    KeyType key = 0;
    int64_t last_access_time_us = 0;
};
using ReclaimCandidateVector = std::vector<ReclaimCandidate>;

using FieldMap = std::map<std::string, std::string>;
using FieldMapVec = std::vector<FieldMap>;

// ---------- Property primitives ----------
using PropertyMap = FieldMap;
using PropertyMapVector = std::vector<PropertyMap>;

// ---------- Location primitives ----------
using LocationId = std::string;
using LocationIdVector = std::vector<LocationId>;
// Borrowed ids used by the pure-local one-location RMW fast path. The owner
// (normally a MetaSearcher task vector) must outlive the synchronous call.
using LocationIdRefVector = std::vector<const LocationId *>;
using LocationIdsPerKey = std::vector<LocationIdVector>;
using LocationsPerKey = std::vector<CacheLocationVector>;
// Non-owning immutable values used only by the synchronous pure-local RMW
// path. The retained cache handles and metadata shard locks keep the backing
// MetaMemCacheItem (and its location map) alive until the matching write or
// explicit handle release. These views must never escape that interval.
using CacheLocationViewVector = std::vector<const CacheLocation *>;

// Keep the backend cursor opaque. Zero shards selects ordinary ListKeys.
struct IdleReclaimScan {
    std::string cursor = "0";
    int32_t shard = 0;
    int32_t shard_count = -1;
};

// A maintenance scan reads keys and locations from the backend selected by
// MetaStorageBackendManager without updating online access/LRU state. The
// three vectors are always index-aligned when the scan succeeds.
struct MaintenanceScanBatch {
    std::string next_cursor;
    KeyVector keys;
    CacheLocationMapVector locations;
    std::vector<ErrorCode> location_results;

    void Clear() {
        next_cursor.clear();
        keys.clear();
        locations.clear();
        location_results.clear();
    }
};

// ---------- Read-Modify-Write helpers ----------
enum class LocationDeleteCheck {
    kNone,
    kAdmission,
    kTrim
};

// Request-local counts, in keys. Export once after releasing all index locks.
struct DeleteAdmissionFailures {
    size_t key_conflict = 0;
    size_t target_mismatch = 0;
    size_t pre_sync = 0;
    size_t primary_read = 0;
};

// Action codes shared by both block-level and location-level RMW modifiers.
enum ModifierAction {
    MA_OK = 1,
    MA_FAIL = 2,
    MA_SKIP = 3,
    MA_DELETE = 4
};
using ModifierResult = std::pair<ModifierAction, ErrorCode>;
using LocationModifierResult = std::pair<ModifierAction, std::vector<ErrorCode>>;

// Lightweight block-level modifier: only sees the existing location id list
// (no location values are deserialized). The modifier can produce new
// CacheLocations to be written via the output CacheLocationMap.
using BlockIdsOnlyModifierFunc = std::function<ModifierResult(const LocationIdVector & /*existing_location_ids*/,
                                                              ErrorCode /*get_ec*/,
                                                              size_t /*key_index*/,
                                                              PropertyMap & /*upsert_property_map*/,
                                                              CacheLocationMap & /*out_new_locations*/)>;

// Read the complete location map under the same shard lock as the mutation.
// Required when the operation must include every currently live replica or
// copy metadata from a source while atomically admitting a new replica.
using AllLocationsModifierFunc = std::function<ModifierResult(const CacheLocationMap &,
                                                             ErrorCode,
                                                             size_t,
                                                             PropertyMap &,
                                                             CacheLocationMap &)>;

// Location-level modifier: sees one key's requested locations at a time.
// Backend only reads/writes the specified location fields.
// Contract enforced by MetaIndexer before invoking the modifier:
// - `get_ecs.size() == loc_ids.size() == locs.size()`
// - Whenever `get_ecs[i] == EC_OK`, `locs[i]` is non-null and
//   `locs[i]->id() == loc_ids[i]`. Malformed backend reads are downgraded to
//   `EC_MISMATCH` (with `locs[i]` reset) before the modifier runs.
using LocationModifierFunc = std::function<LocationModifierResult(const std::vector<ErrorCode> & /*get_ecs*/,
                                                                  const LocationIdVector & /*loc_ids*/,
                                                                  size_t /*key_index*/,
                                                                  CacheLocationVector & /*locs*/,
                                                                  PropertyMap & /*upsert_property_map*/)>;

// Allocation-light targeted-upsert modifier for the common one-location-per-
// key ReportEvent shape. `existing_location` is a borrowed immutable view
// protected by the synchronous RMW's retained cache handle and shard lock;
// `out_location` receives the independently-owned replacement when MA_OK is
// returned. MA_DELETE is not supported by this specialized path.
using SingleLocationModifierFunc = std::function<ModifierResult(ErrorCode /*get_ec*/,
                                                                const LocationId & /*location_id*/,
                                                                size_t /*key_index*/,
                                                                const CacheLocation * /*existing_location*/,
                                                                CacheLocationConstPtr & /*out_location*/)>;

// ---------- Batch primitives ----------
// Single-batch view consumed by MetaStorageBackendManager. Fields with suffix
// `[j]` are parallel arrays indexed by position within the batch.
struct BatchMetaData {
    std::vector<int32_t> batch_shard_indexs; // shard mutex indices in this batch
    std::vector<int32_t> batch_indexs;       // raw index in the original KeyVector
    KeyVector batch_keys;                    // keys in this batch
    CacheLocationMapVector batch_locations;  // optional per-key CacheLocations
    LocationIdsPerKey batch_location_ids;    // optional per-key location ids
    PropertyMapVector batch_properties;      // optional per-key properties
    // Sorted positions in batch_keys that require strict Secondary admission.
    // Ordinary batches keep this empty and perform no dynamic allocation.
    std::vector<size_t> batch_secondary_admission_indices;

    // Ensure batch_locations and batch_properties are sized to match batch_keys.
    void EnsureLocationsAndPropertiesResized() {
        if (batch_locations.empty()) {
            batch_locations.resize(batch_keys.size());
        }
        if (batch_properties.empty()) {
            batch_properties.resize(batch_keys.size());
        }
    }
};

} // namespace kv_cache_manager
