#include "src/master/manager/meta_searcher.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <sstream>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "src/master/common/logger.h"
#include "src/master/common/request_context.h"
#include "src/master/common/standard_uri.h"
#include "src/master/common/string_util.h"
#include "src/master/common/timestamp_util.h"
#include "src/master/config/instance_info.h"
#include "src/master/data_storage/snapshot_uri_utils.h"
#include "src/master/data_storage/storage_config.h"
#include "src/master/manager/replication_audit.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/metadata_replica_store.h"
#include "src/master/metrics/metrics_collector.h"

namespace kv_cache_manager {

namespace {

void LogErrorCodes(const std::string &operation_name,
                   const std::vector<ErrorCode> &error_codes,
                   const kv_cache_manager::MetaSearcher::KeyVector &keys) {
    for (size_t i = 0; i < keys.size(); i++) {
        if (i >= error_codes.size()) {
            KVCM_LOG_WARN(
                "error_codes size %ld < keys size %ld in %s", error_codes.size(), keys.size(), operation_name.c_str());
            break;
        }
        if (error_codes[i] != ErrorCode::EC_OK && error_codes[i] != ErrorCode::EC_NOENT) {
            KVCM_LOG_WARN("%s failed, keys[%lu](%lu) return %d", operation_name.c_str(), i, keys[i], error_codes[i]);
        }
    }
}

bool TryGetLocationSpecSize(std::string_view uri_string, std::uint64_t &size) {
    size = 0;
    std::string_view hostname;
    if (!StandardUri::ExtractHostName(uri_string, hostname)) {
        return false;
    }
    StandardUri::ExtractParamAs<std::uint64_t>(uri_string, "size", size);
    return true;
}

std::uint64_t GetLocationSpecsSize(const CacheLocation &location) {
    std::uint64_t total = 0;
    if (location.GetValidatedTotalSize(total)) {
        return total;
    }
    std::string scratch;
    for (size_t i = 0; i < location.SpecCount(); ++i) {
        std::uint64_t size = 0;
        if (!location.TryGetSpecSize(i, size)) {
            size = 0;
            StandardUri::ExtractValidParamAs<std::uint64_t>(location.SpecUriView(i, scratch), "size", size);
        }
        total += size;
    }
    return total;
}

void ApplyStorageUsageChange(MetaIndexer *meta_indexer,
                             DataStorageType type,
                             std::uint64_t old_size,
                             std::uint64_t new_size) {
    if (new_size >= old_size) {
        meta_indexer->AddStorageUsageByType(type, new_size - old_size);
    } else {
        meta_indexer->SubStorageUsageByType(type, old_size - new_size);
    }
}

// Keep unique batches on the original delete path. Repeated inputs are
// grouped by key and non-empty location id before calling that path once.
struct LocationDeleteBatch {
    struct Target {
        size_t input_key_index;
        size_t input_location_index;
        size_t key_index = 0;
        size_t location_index = 0;
    };

    KeyVector keys;
    std::vector<Target> targets;
};

LocationDeleteBatch BuildLocationDeleteBatch(const KeyVector &input_keys, const LocationIdsPerKey &ids) {
    LocationDeleteBatch batch;
    KeyVector sorted_keys(input_keys);
    std::sort(sorted_keys.begin(), sorted_keys.end());
    bool repeated = std::adjacent_find(sorted_keys.begin(), sorted_keys.end()) != sorted_keys.end();
    std::vector<std::string_view> sorted_ids;
    for (const auto &row : ids) {
        if (repeated) {
            break;
        }
        if (row.size() < 2) {
            continue;
        }
        sorted_ids.clear();
        for (const auto &id : row) {
            if (!id.empty()) {
                sorted_ids.push_back(id);
            }
        }
        std::sort(sorted_ids.begin(), sorted_ids.end());
        repeated = std::adjacent_find(sorted_ids.begin(), sorted_ids.end()) != sorted_ids.end();
    }
    if (!repeated) {
        return batch;
    }

    for (size_t i = 0; i < ids.size(); ++i) {
        for (size_t j = 0; j < ids[i].size(); ++j) {
            batch.targets.push_back({i, j});
        }
    }
    std::sort(batch.targets.begin(),
              batch.targets.end(),
              [&](const LocationDeleteBatch::Target &lhs, const LocationDeleteBatch::Target &rhs) {
                  return std::tie(input_keys[lhs.input_key_index], ids[lhs.input_key_index][lhs.input_location_index]) <
                         std::tie(input_keys[rhs.input_key_index], ids[rhs.input_key_index][rhs.input_location_index]);
              });
    std::string_view previous_id;
    size_t location_index = 0;
    for (auto &target : batch.targets) {
        const auto key = input_keys[target.input_key_index];
        const auto &id = ids[target.input_key_index][target.input_location_index];
        if (batch.keys.empty() || batch.keys.back() != key) {
            batch.keys.push_back(key);
            location_index = 0;
        } else if (id.empty() || id != previous_id) {
            // Empty ids retain their original per-slot semantics.
            ++location_index;
        }
        target.key_index = batch.keys.size() - 1;
        target.location_index = location_index;
        previous_id = id;
    }
    return batch;
}

ErrorCode RejectLocationDeleteBatch(const LocationIdsPerKey &input_ids,
                                    std::vector<std::vector<ErrorCode>> &out_results) {
    out_results.resize(input_ids.size());
    for (size_t i = 0; i < input_ids.size(); ++i) {
        out_results[i].assign(input_ids[i].size(), EC_BADARGS);
    }
    return EC_BADARGS;
}

bool IsExpectedForceDeleteError(ErrorCode batch_ec,
                                const LocationIdsPerKey &input_ids,
                                const std::vector<std::vector<ErrorCode>> &results) {
    // ReadModifyWriteLocation aggregates key-level misses into EC_ERROR or EC_PARTIAL_OK.
    if ((batch_ec != EC_ERROR && batch_ec != EC_PARTIAL_OK && batch_ec != EC_NOENT) ||
        results.size() != input_ids.size()) {
        return false;
    }
    for (size_t i = 0; i < results.size(); ++i) {
        const std::vector<ErrorCode> &row = results[i];
        if (row.size() != input_ids[i].size() ||
            std::any_of(row.begin(), row.end(), [](ErrorCode ec) { return ec != EC_OK && ec != EC_NOENT; })) {
            return false;
        }
    }
    return true;
}

ErrorCode RestoreLocationDeleteResults(const LocationDeleteBatch &batch,
                                       const LocationIdsPerKey &input_ids,
                                       ErrorCode batch_ec,
                                       const std::vector<std::vector<ErrorCode>> &results,
                                       std::vector<std::vector<ErrorCode>> &out_results) {
    // Admission can reject the entire batch before allocating any rows.
    if (batch_ec != EC_OK && results.empty() && !batch.targets.empty()) {
        out_results.clear();
        return batch_ec;
    }
    out_results.resize(input_ids.size());
    for (size_t i = 0; i < input_ids.size(); ++i) {
        out_results[i].assign(input_ids[i].size(), EC_ERROR);
    }
    size_t restored = 0;
    for (const auto &target : batch.targets) {
        if (target.input_key_index >= out_results.size() ||
            target.input_location_index >= out_results[target.input_key_index].size()) {
            continue;
        }
        if (target.key_index < results.size() && target.location_index < results[target.key_index].size()) {
            out_results[target.input_key_index][target.input_location_index] =
                results[target.key_index][target.location_index];
            ++restored;
        }
    }
    if (batch_ec != EC_OK || restored == batch.targets.size()) {
        return batch_ec;
    }
    return restored == 0 ? EC_ERROR : EC_PARTIAL_OK;
}

struct StorageUsageChange {
    std::uint64_t old_size = 0;
    std::uint64_t new_size = 0;
    bool has_old = false;
};

template <typename SpecAccessor>
ErrorCode
ValidateConsistentSnapshotVersion(size_t spec_count, SpecAccessor spec_at, std::uint64_t *out_total_size = nullptr) {
    if (spec_count == 0) {
        return EC_BADARGS;
    }
    bool has_snapshot_version = false;
    std::string snapshot_version;
    bool has_unversioned_spec = false;
    std::uint64_t total_size = 0;
    std::unordered_set<std::string_view> spec_names;
    if (spec_count > 1) {
        spec_names.reserve(spec_count);
    }
    for (size_t spec_index = 0; spec_index < spec_count; ++spec_index) {
        const auto &spec = spec_at(spec_index);
        const DataStorageUri uri(spec.uri());
        if (spec.name().empty() || (spec_count > 1 && !spec_names.insert(std::string_view(spec.name())).second) ||
            !uri.Valid()) {
            return EC_BADARGS;
        }
        std::uint64_t spec_size = 0;
        uri.GetParamAs<std::uint64_t>("size", spec_size);
        if (spec_size > std::numeric_limits<std::uint64_t>::max() - total_size) {
            return EC_BADARGS;
        }
        total_size += spec_size;
        const size_t version_param_count =
            SnapshotUriUtils::CountUriParam(spec.uri(), SnapshotUriUtils::kSnapshotVersionParam) +
            SnapshotUriUtils::CountUriParam(spec.uri(), SnapshotUriUtils::kLegacySnapshotVersionParam);
        if (version_param_count == 0) {
            if (has_snapshot_version) {
                return EC_BADARGS;
            }
            has_unversioned_spec = true;
            continue;
        }
        SnapshotUriInfo info;
        if (has_unversioned_spec || version_param_count != 1 || !SnapshotUriUtils::ParseSnapshotUriInfo(uri, info)) {
            return EC_BADARGS;
        }
        if (!has_snapshot_version) {
            snapshot_version = std::move(info.version);
            has_snapshot_version = true;
        } else if (info.version != snapshot_version) {
            return EC_BADARGS;
        }
    }
    if (out_total_size) {
        *out_total_size = total_size;
    }
    return EC_OK;
}

ErrorCode ValidateConsistentSnapshotVersion(const std::vector<LocationSpec> &specs,
                                            std::uint64_t *out_total_size = nullptr) {
    return ValidateConsistentSnapshotVersion(
        specs.size(), [&specs](size_t index) -> const LocationSpec & { return specs[index]; }, out_total_size);
}

ErrorCode ValidateConsistentSnapshotVersion(const MetaSearcher::MergeLocationSpecsTask &task,
                                            std::uint64_t *out_total_size = nullptr) {
    return ValidateConsistentSnapshotVersion(
        task.SpecCount(), [&task](size_t index) -> const LocationSpec & { return task.SpecAt(index); }, out_total_size);
}

void MergeLocationSpecsByName(std::vector<LocationSpec> &merged_specs,
                              const MetaSearcher::MergeLocationSpecsTask &task) {
    // Snapshot generations are reconciliation/cleanup tags, not a visibility
    // fence. After a KVCM restart, a new delta may use a fresh generation while
    // untouched specs still carry an older one. Preserve those specs and
    // overwrite only names present in this delta. Normalize any legacy
    // duplicate names in place with the same last-value-wins behavior the old
    // std::map implementation provided.
    size_t unique_count = 0;
    for (size_t i = 0; i < merged_specs.size(); ++i) {
        auto duplicate =
            std::find_if(merged_specs.begin(),
                         merged_specs.begin() + unique_count,
                         [&merged_specs, i](const auto &spec) { return spec.name() == merged_specs[i].name(); });
        if (duplicate != merged_specs.begin() + unique_count) {
            *duplicate = std::move(merged_specs[i]);
            continue;
        }
        if (i != unique_count) {
            merged_specs[unique_count] = std::move(merged_specs[i]);
        }
        ++unique_count;
    }
    merged_specs.resize(unique_count);

    for (size_t spec_index = 0; spec_index < task.SpecCount(); ++spec_index) {
        const auto &spec = task.SpecAt(spec_index);
        auto existing = std::find_if(merged_specs.begin(), merged_specs.end(), [&spec](const auto &candidate) {
            return candidate.name() == spec.name();
        });
        if (existing == merged_specs.end()) {
            merged_specs.push_back(spec);
        } else {
            LocationSpec replacement = spec;
            if (existing->has_checksum() && !replacement.has_checksum()) {
                replacement.set_checksum(existing->checksum());
            }
            *existing = std::move(replacement);
        }
    }
    std::sort(merged_specs.begin(), merged_specs.end(), [](const auto &lhs, const auto &rhs) {
        return lhs.name() < rhs.name();
    });
}

bool CanReuseWinner(const CacheLocation &winner) {
    const size_t count = winner.SpecCount();
    if (winner.id().empty() || winner.status() != CacheLocationStatus::CLS_SERVING || winner.spec_size() != count) {
        return false;
    }
    for (size_t i = 1; i < count; ++i) {
        if (winner.SpecName(i - 1) >= winner.SpecName(i)) {
            return false;
        }
    }
    return true;
}

template <typename IncludesSpec>
bool WinnerPreservesCacheKeyMeta(const CacheLocation &winner, const IncludesSpec &includes_spec) {
    if (winner.cache_key_meta().empty()) {
        return true;
    }
    for (size_t i = 0; i < winner.SpecCount(); ++i) {
        if (includes_spec(winner.SpecName(i))) {
            return true;
        }
    }
    return false;
}

struct LocationSpecRef {
    const CacheLocation *location;
    size_t index;

    const std::string &Name() const { return location->SpecName(index); }
};

void AppendLocationSpecs(const CacheLocation &location, std::vector<LocationSpecRef> &specs) {
    for (size_t i = 0; i < location.SpecCount(); ++i) {
        specs.push_back({&location, i});
    }
}

template <typename IncludesSpec>
CacheLocationConstPtr MergeSelectedLocationSpecs(CacheLocationValueView candidates,
                                                 const CacheLocationConstPtr &winner,
                                                 const SelectLocationPolicy &policy,
                                                 IncludesSpec includes_spec,
                                                 CacheLocationVector *out_merge_sources = nullptr) {
    // 收集器只装真正参与合并的候选；任何提前返回（miss）都保持空槽。
    if (out_merge_sources != nullptr) {
        out_merge_sources->clear();
    }
    if (!winner || !winner->HasSpecs()) {
        return nullptr;
    }

    // Defer collecting the last match so a sole winner needs no spec vector.
    const CacheLocation *pending_location = nullptr;
    std::vector<LocationSpecRef> unique_specs;
    // 旁路候选池：先收 winner + 同 storage 候选，最终只保留实际贡献了 spec 的 location；
    // 未参与合并的健康全副本不能混入，否则会触发冗余复制。
    CacheLocationVector merge_candidate_pool;
    for (const CacheLocationConstPtr &candidate : candidates) {
        if (!candidate || (candidate != winner && !policy.IsSameDataStorage(*candidate, *winner))) {
            continue;
        }
        if (out_merge_sources != nullptr) {
            merge_candidate_pool.push_back(candidate);
        }
        if (pending_location) {
            AppendLocationSpecs(*pending_location, unique_specs);
        }
        pending_location = candidate.get();
    }
    if (!pending_location) {
        return nullptr;
    }
    if (unique_specs.empty() && pending_location == winner.get() && CanReuseWinner(*winner) &&
        WinnerPreservesCacheKeyMeta(*winner, includes_spec)) {
        if (out_merge_sources != nullptr) {
            out_merge_sources->push_back(winner);
        }
        return winner;
    }
    AppendLocationSpecs(*pending_location, unique_specs);
    // Freeze per-spec draining state before sorting.
    std::unordered_map<const CacheLocation *, std::vector<bool>> draining;
    if (policy.HasDrainingReadPreference()) {
        for (const auto &ref : unique_specs) {
            if (draining.count(ref.location) == 0) {
                policy.DrainingSpecFlags(*ref.location, draining[ref.location]);
            }
        }
    }
    // Prefer a non-draining provider for a duplicate spec name, then the selected replica.
    // Break ties for missing specs by location ID.
    std::stable_sort(unique_specs.begin(),
                     unique_specs.end(),
                     [&winner, &draining](const LocationSpecRef &lhs, const LocationSpecRef &rhs) {
                         if (lhs.Name() != rhs.Name()) {
                             return lhs.Name() < rhs.Name();
                         }
                         if (!draining.empty()) {
                             const bool lhs_draining = draining.at(lhs.location)[lhs.index];
                             const bool rhs_draining = draining.at(rhs.location)[rhs.index];
                             if (lhs_draining != rhs_draining) {
                                 return !lhs_draining;
                             }
                         }
                         if (lhs.location == winner.get() || rhs.location == winner.get()) {
                             return lhs.location == winner.get() && rhs.location != winner.get();
                         }
                         return lhs.location->id() < rhs.location->id();
                     });
    unique_specs.erase(
        std::unique(unique_specs.begin(),
                    unique_specs.end(),
                    [](const LocationSpecRef &lhs, const LocationSpecRef &rhs) { return lhs.Name() == rhs.Name(); }),
        unique_specs.end());

    // 旁路只保留实际贡献了最终 spec 的 location：按去重后 spec 的来源过滤候选池，
    // 未贡献 spec 的同 storage 健康副本不进入复制源。
    if (out_merge_sources != nullptr) {
        std::unordered_set<const CacheLocation *> contributors;
        contributors.reserve(unique_specs.size());
        for (const LocationSpecRef &spec : unique_specs) {
            contributors.insert(spec.location);
        }
        for (const CacheLocationConstPtr &candidate : merge_candidate_pool) {
            if (contributors.count(candidate.get()) > 0) {
                out_merge_sources->push_back(candidate);
            }
        }
    }

    std::optional<std::string_view> contributor_meta;
    std::vector<LocationSpec> specs;
    specs.reserve(unique_specs.size());
    for (const LocationSpecRef &spec : unique_specs) {
        if (includes_spec(spec.Name())) {
            const std::string_view meta = spec.location->cache_key_meta();
            if (!contributor_meta) {
                contributor_meta = meta;
            } else if (*contributor_meta != meta) {
                // Different producers supplied different returned specs for this block.
                contributor_meta = std::string_view("");
            }
        }
        specs.push_back(spec.location->CopyLocationSpec(spec.index));
    }
    auto result = std::make_shared<CacheLocation>();
    result->set_id(winner->id() + "_merged");
    result->set_status(CacheLocationStatus::CLS_SERVING);
    result->set_type(winner->type());
    result->set_cache_key_meta(contributor_meta.value_or(""));
    result->set_spec_size(specs.size());
    result->set_location_specs(std::move(specs));
    return result;
}

void PreclassifyDrainingCandidates(SelectLocationPolicy &policy,
                                   const CompactLocationsPerKey &locations,
                                   std::size_t key_limit) {
    if (key_limit == 0 || !policy.WantsDrainingPreclassify()) {
        return;
    }
    std::vector<const CacheLocation *> candidates;
    for (std::size_t i = 0; i < key_limit; ++i) {
        for (const CacheLocationConstPtr &location : locations[i]) {
            if (location && location->status() == CLS_SERVING && location->HasSpecs()) {
                candidates.push_back(location.get());
            }
        }
    }
    policy.PreclassifyDraining(candidates);
}

CacheLocationConstPtr SelectAndMergeValidLocations(SelectLocationPolicy *policy,
                                                   CacheLocationValueView locations,
                                                   const std::vector<std::string> &requested_specs,
                                                   CacheLocationVector *out_merge_sources = nullptr) {
    std::vector<std::string> unused_prune_ids;
    const CacheLocationConstPtr winner = policy->SelectForMatch(locations, nullptr, unused_prune_ids);
    CacheLocationConstPtr merged = MergeSelectedLocationSpecs(
        locations,
        winner,
        *policy,
        [&](const std::string &name) {
            return requested_specs.empty() ||
                   std::find(requested_specs.begin(), requested_specs.end(), name) != requested_specs.end();
        },
        out_merge_sources);
    if (!merged) {
        return std::make_shared<CacheLocation>();
    }
    return merged;
}

size_t FindRequestedSpecIndex(const CacheLocation &loc, std::string_view requested_spec_name) {
    const size_t count = loc.SpecCount();
    for (size_t i = 0; i < count; ++i) {
        if (requested_spec_name.empty() || loc.SpecName(i) == requested_spec_name) {
            return i;
        }
    }
    return count;
}

bool MatchesRequestedSpec(const CacheLocation &loc, std::string_view requested_spec_name) {
    return requested_spec_name.empty() || FindRequestedSpecIndex(loc, requested_spec_name) < loc.SpecCount();
}

// Borrow contiguous matches, including a sole survivor. Copy pointers only when there is a gap.
template <typename Predicate>
CacheLocationValueView
FilterLocations(CacheLocationValueView locations, Predicate matches, CacheLocationVector &scratch) {
    scratch.clear();
    CacheLocationValueView::const_iterator first = locations.end();
    CacheLocationValueView::const_iterator end = first;
    for (CacheLocationValueView::const_iterator it = locations.begin(); it != locations.end(); ++it) {
        if (!matches(*it)) {
            continue;
        }
        if (first == locations.end()) {
            first = it;
        } else if (it != end && scratch.empty()) {
            scratch.assign(first, end);
        }
        if (!scratch.empty()) {
            scratch.push_back(*it);
        }
        end = it + 1;
    }
    return scratch.empty() ? CacheLocationValueView(first, end)
                           : CacheLocationValueView(scratch.begin(), scratch.end());
}

CacheLocationConstPtr SelectBackendLocation(CacheLocationValueView locations,
                                            DataStorageType target_type,
                                            std::string_view requested_spec_name,
                                            SelectLocationPolicy *policy,
                                            CacheLocationVector &scratch,
                                            CacheLocationVector *out_merge_sources = nullptr) {
    // 早退（无候选 / 无 winner）即 miss，收集器必须保持空槽。
    if (out_merge_sources != nullptr) {
        out_merge_sources->clear();
    }
    const CacheLocationValueView candidates = FilterLocations(
        locations,
        [target_type, requested_spec_name](const CacheLocationConstPtr &location) {
            return location && location->type() == target_type && MatchesRequestedSpec(*location, requested_spec_name);
        },
        scratch);
    if (candidates.empty()) {
        return nullptr;
    }

    std::vector<std::string> unused_prune_ids;
    const CacheLocationConstPtr winner = policy->SelectForMatch(candidates, nullptr, unused_prune_ids);
    if (!winner || winner->id().empty()) {
        return nullptr;
    }
    return MergeSelectedLocationSpecs(
        candidates,
        winner,
        *policy,
        [&](const std::string &name) { return requested_spec_name.empty() || requested_spec_name == name; },
        out_merge_sources);
}

std::string ExtractPeerAddrFromLocation(const CacheLocation &loc, std::string_view requested_spec_name) {
    const size_t index = FindRequestedSpecIndex(loc, requested_spec_name);
    if (index == loc.SpecCount()) {
        return {};
    }
    std::string scratch;
    StandardUri uri(loc.SpecUriView(index, scratch));
    if (!uri.Valid() || uri.GetHostName().empty()) {
        return {};
    }
    return uri.GetHostName() + ":" + std::to_string(uri.GetPort());
}

struct V6DPeerSelection {
    std::string peer_addr;
    std::vector<size_t> covered_indices;
};

V6DPeerSelection
SelectV6DByCoverage(const std::vector<size_t> &candidate_indices,
                    const std::unordered_map<size_t, std::vector<std::string>> &remote_peer_candidates) {
    std::unordered_map<std::string, std::vector<size_t>> addr_to_indices;
    for (size_t ci : candidate_indices) {
        auto it = remote_peer_candidates.find(ci);
        if (it == remote_peer_candidates.end()) {
            continue;
        }
        for (const auto &addr : it->second) {
            addr_to_indices[addr].push_back(ci);
        }
    }
    if (addr_to_indices.empty()) {
        return {};
    }
    V6DPeerSelection best;
    for (auto &[addr, indices] : addr_to_indices) {
        if (indices.size() > best.covered_indices.size() ||
            (indices.size() == best.covered_indices.size() && (best.peer_addr.empty() || addr < best.peer_addr))) {
            best.peer_addr = addr;
            best.covered_indices = indices;
        }
    }
    return best;
}

V6DPeerSelection
SelectV6DByCombinedPrefix(const std::vector<bool> &base_hits,
                          const std::unordered_map<size_t, std::vector<std::string>> &remote_peer_candidates) {
    size_t first_required_index = 0;
    while (first_required_index < base_hits.size() && base_hits[first_required_index]) {
        ++first_required_index;
    }

    auto first_required_candidates = remote_peer_candidates.end();
    if (first_required_index < base_hits.size()) {
        first_required_candidates = remote_peer_candidates.find(first_required_index);
    }
    if (first_required_index == base_hits.size() || first_required_candidates == remote_peer_candidates.end() ||
        first_required_candidates->second.empty()) {
        // Every peer has the same combined prefix when all keys are base hits
        // or no peer can cover the first base miss. Preserve the existing
        // tie-break by choosing the peer with the most V6D hits inside that
        // guaranteed prefix, then by peer address.
        std::vector<size_t> guaranteed_prefix_indices;
        guaranteed_prefix_indices.reserve(first_required_index);
        for (size_t key_index = 0; key_index < first_required_index; ++key_index) {
            guaranteed_prefix_indices.push_back(key_index);
        }
        return SelectV6DByCoverage(guaranteed_prefix_indices, remote_peer_candidates);
    }

    // Only peers covering the first base miss can extend the guaranteed
    // prefix. A peer absent there always loses to every peer present there.
    std::map<std::string, std::vector<bool>> peer_hits;
    for (const auto &peer_address : first_required_candidates->second) {
        peer_hits.try_emplace(peer_address, base_hits.size(), false);
    }
    for (const auto &[key_index, peer_addresses] : remote_peer_candidates) {
        for (const auto &peer_address : peer_addresses) {
            auto peer_it = peer_hits.find(peer_address);
            if (peer_it != peer_hits.end()) {
                peer_it->second[key_index] = true;
            }
        }
    }

    V6DPeerSelection best;
    size_t best_prefix_size = 0;
    for (const auto &[peer_address, hits] : peer_hits) {
        std::vector<size_t> peer_covered_indices;
        size_t prefix_size = 0;
        for (size_t key_index = 0; key_index < base_hits.size(); ++key_index) {
            if (!base_hits[key_index] && !hits[key_index]) {
                break;
            }
            ++prefix_size;
            if (hits[key_index]) {
                peer_covered_indices.push_back(key_index);
            }
        }
        if (peer_covered_indices.empty()) {
            continue;
        }
        if (prefix_size > best_prefix_size ||
            (prefix_size == best_prefix_size && peer_covered_indices.size() > best.covered_indices.size()) ||
            (prefix_size == best_prefix_size && peer_covered_indices.size() == best.covered_indices.size() &&
             (best.peer_addr.empty() || peer_address < best.peer_addr))) {
            best_prefix_size = prefix_size;
            best.peer_addr = peer_address;
            best.covered_indices = std::move(peer_covered_indices);
        }
    }
    return best;
}

V6DPeerSelection
SelectV6DByIncrementalCoverage(const std::vector<bool> &base_hits,
                               const std::unordered_map<size_t, std::vector<std::string>> &remote_peer_candidates) {
    std::map<std::string, std::vector<size_t>> peer_to_indices;
    for (const auto &[key_index, peer_addresses] : remote_peer_candidates) {
        for (const auto &peer_address : peer_addresses) {
            peer_to_indices[peer_address].push_back(key_index);
        }
    }

    V6DPeerSelection best;
    size_t best_incremental_hit_count = 0;
    for (auto &[peer_address, peer_covered_indices] : peer_to_indices) {
        const size_t incremental_hit_count =
            std::count_if(peer_covered_indices.begin(), peer_covered_indices.end(), [&base_hits](size_t key_index) {
                return !base_hits[key_index];
            });
        if (incremental_hit_count > best_incremental_hit_count ||
            (incremental_hit_count == best_incremental_hit_count &&
             peer_covered_indices.size() > best.covered_indices.size()) ||
            (incremental_hit_count == best_incremental_hit_count &&
             peer_covered_indices.size() == best.covered_indices.size() &&
             (best.peer_addr.empty() || peer_address < best.peer_addr))) {
            best_incremental_hit_count = incremental_hit_count;
            best.peer_addr = peer_address;
            best.covered_indices = peer_covered_indices;
        }
    }
    return best;
}

// prune 的期望值必须取自探测时持有的快照，而不是提交时的当前值。排空复制会就地改写源
// location：id、create_time、分片个数与分片名都不变，只有 URI 变了。若 prune 只按 id 提交，
// 一个持有旧快照的读请求在排空节点退出后探测失败，就会把已采纳新地址的行整行删掉，
// 连从未搬迁的健康分片一起丢失。带上快照后，删除 CAS 只在当前记录仍与快照一致时才执行。
// 序列化只发生在确认缺失、即将被 prune 的 location 上，正常读路径不付出这个开销。
template <typename Candidates>
std::vector<std::string> PruneExpectations(const Candidates &candidates,
                                           const std::vector<std::string> &prune_loc_ids) {
    std::vector<std::string> values;
    values.reserve(prune_loc_ids.size());
    for (const auto &id : prune_loc_ids) {
        std::string value;
        for (const auto &loc : candidates) {
            if (loc && loc->id() == id) {
                value = loc->ToJsonString();
                break;
            }
        }
        // 找不到对应快照时留空：executor 对空期望值一律拒绝删除，方向安全。
        values.push_back(std::move(value));
    }
    return values;
}

using SelectedStorageTypeMask = std::array<bool, static_cast<size_t>(DataStorageType::COUNT)>;

bool IsVisibleOnStandby(const CacheLocation &location, std::string &scratch) {
    // Reporter liveness and committed snapshot versions are local to the primary.
    if (IsEventReportStorageType(location.type())) {
        return false;
    }
    if (location.status() != CLS_SERVING) {
        return true; // GetCacheMeta exposes the actual state, including in-flight writes.
    }
    const size_t count = location.SpecCount();
    if (location.id().empty() || count == 0 || location.type() == DataStorageType::DATA_STORAGE_TYPE_UNKNOWN ||
        ToIndex(location.type()) >= ToIndex(DataStorageType::COUNT)) {
        return false;
    }
    for (size_t i = 0; i < count; ++i) {
        size_t size = 0;
        if (location.TryGetSpecUriSize(i, size) ? size == 0 : location.SpecUriView(i, scratch).empty()) {
            return false;
        }
    }
    return true;
}

bool IsValidMatchLocation(const CacheLocationConstPtr &loc,
                          const CheckLocDataExistFunc &check_loc_data_exist,
                          const MetaSearcher::StorageLocationExistResult *storage_exist_result,
                          std::vector<std::string> &out_prune_loc_ids,
                          const SelectedStorageTypeMask *selected_event_report_types = nullptr) {
    if (!loc || loc->status() != CacheLocationStatus::CLS_SERVING) {
        return false;
    }
    const bool is_event_report = IsEventReportStorageType(loc->type());
    if (is_event_report) {
        const size_t type_index = ToIndex(loc->type());
        // Only explicit backend selectors can match reported replicas.
        if (!selected_event_report_types || type_index >= selected_event_report_types->size() ||
            !(*selected_event_report_types)[type_index]) {
            return false;
        }
    }
    if (storage_exist_result && !is_event_report) {
        const auto state = storage_exist_result->GetState(loc.get());
        if (state == MetaSearcher::StorageLocationExistState::MISSING) {
            out_prune_loc_ids.push_back(loc->id());
            return false;
        }
        if (state == MetaSearcher::StorageLocationExistState::UNKNOWN) {
            return false;
        }
    } else if (check_loc_data_exist && !check_loc_data_exist(*loc)) {
        if (!is_event_report) {
            out_prune_loc_ids.push_back(loc->id());
        }
        return false;
    }
    return true;
}

CacheLocationValueView FilterValidLocations(CacheLocationValueView locations,
                                            const CheckLocDataExistFunc &check_loc_data_exist,
                                            std::vector<std::string> &out_prune_loc_ids,
                                            CacheLocationVector &scratch,
                                            const MetaSearcher::StorageLocationExistResult *storage_exist_result) {
    out_prune_loc_ids.clear();
    return FilterLocations(
        locations,
        [&](const CacheLocationConstPtr &loc) {
            return IsValidMatchLocation(loc, check_loc_data_exist, storage_exist_result, out_prune_loc_ids);
        },
        scratch);
}

// out_source_candidates 非空时抄出「真正参与合并」的真实候选（winner + 同 storage 候选）。
// 合并会生成 id 带 "_merged" 后缀的合成 location，元数据索引里并不存在，副本复制必须拿
// 真实候选回查源；未命中 / 被选点策略拒绝的 key 保持空槽。
CacheLocationConstPtr SelectAndMergeForMatch(SelectLocationPolicy *policy,
                                             CacheLocationValueView locations,
                                             const CheckLocDataExistFunc &check_loc_data_exist,
                                             std::vector<std::string> &out_prune_loc_ids,
                                             const std::vector<std::string> &requested_specs,
                                             CacheLocationVector &scratch,
                                             const MetaSearcher::StorageLocationExistResult *storage_exist_result,
                                             CacheLocationVector *out_source_candidates = nullptr) {
    const CacheLocationValueView valid =
        FilterValidLocations(locations, check_loc_data_exist, out_prune_loc_ids, scratch, storage_exist_result);
    if (out_source_candidates != nullptr) {
        out_source_candidates->clear();
    }
    if (valid.empty()) {
        return std::make_shared<CacheLocation>();
    }
    return SelectAndMergeValidLocations(policy, valid, requested_specs, out_source_candidates);
}

bool HasAnyServingLocation(CacheLocationValueView locations) {
    for (const CacheLocationConstPtr &loc : locations) {
        if (loc && loc->status() == CacheLocationStatus::CLS_SERVING && !IsEventReportStorageType(loc->type()) &&
            loc->HasSpecs()) {
            return true;
        }
    }
    return false;
}

void AppendServingNonEventReportLocations(CacheLocationValueView locations,
                                          std::vector<const CacheLocation *> &out_candidates) {
    for (const CacheLocationConstPtr &loc : locations) {
        if (loc && loc->status() == CacheLocationStatus::CLS_SERVING && !IsEventReportStorageType(loc->type())) {
            out_candidates.push_back(loc.get());
        }
    }
}

using MediumViewSet = std::unordered_set<std::string_view>;

constexpr size_t WordCountForBits(size_t bit_count) noexcept { return bit_count == 0 ? 0 : 1 + (bit_count - 1) / 64; }

// Measures the union of concurrently executing callback intervals. Summing
// per-worker durations would turn the existing wall-time metric into CPU time
// and could make it exceed the enclosing request latency.
class ConcurrentWallTimer {
public:
    class Scope {
    public:
        explicit Scope(ConcurrentWallTimer *timer) noexcept : timer_(timer) { timer_->Begin(); }
        ~Scope() { timer_->End(); }

        Scope(const Scope &) = delete;
        Scope &operator=(const Scope &) = delete;

    private:
        ConcurrentWallTimer *timer_;
    };

    [[nodiscard]] Scope Measure() noexcept { return Scope(this); }
    [[nodiscard]] int64_t elapsed_us() const noexcept { return elapsed_us_.load(std::memory_order_relaxed); }

private:
    void Begin() noexcept {
        const int64_t now = TimestampUtil::GetCurrentTimeUs();
        if (active_.fetch_add(1, std::memory_order_acq_rel) == 0) {
            interval_start_us_.store(now, std::memory_order_release);
        }
    }

    void End() noexcept {
        const int64_t now = TimestampUtil::GetCurrentTimeUs();
        const int64_t interval_start = interval_start_us_.load(std::memory_order_acquire);
        if (active_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            elapsed_us_.fetch_add(std::max<int64_t>(now - interval_start, 0), std::memory_order_relaxed);
        }
    }

private:
    std::atomic<size_t> active_{0};
    std::atomic<int64_t> interval_start_us_{0};
    std::atomic<int64_t> elapsed_us_{0};
};

MediumViewSet BuildMediumViewSet(const std::vector<std::string> &medium_filter) {
    MediumViewSet mediums;
    mediums.reserve(medium_filter.size());
    for (const auto &medium : medium_filter) {
        mediums.emplace(medium);
    }
    return mediums;
}

bool IsMediumMatched(const StandardUri &uri, const MediumViewSet &medium_set) {
    if (medium_set.empty()) {
        return true;
    }
    std::string_view medium(uri.GetPath());
    if (!medium.empty() && medium.front() == '/') {
        medium.remove_prefix(1);
    }
    return medium_set.find(medium) != medium_set.end();
}

bool IsReporterMediumMatched(std::string_view medium, const MediumViewSet &medium_set) {
    return medium_set.empty() || medium_set.find(medium) != medium_set.end();
}

template <typename Visitor>
void VisitHostSpecsForOneKey(const CacheLocationValueView &locations,
                             const CheckLocDataExistFunc &check_location,
                             const MetaSearcher::HostCacheQueryCallbacks *callbacks,
                             const MediumViewSet &medium_set,
                             bool visit_spec_names,
                             size_t value_base_offset,
                             std::vector<size_t> *tair_value_indices,
                             Visitor &&visitor) {
    std::string uri_scratch;
    size_t value_index = value_base_offset;
    for (const CacheLocationConstPtr &location : locations) {
        const size_t index = value_index++;
        if (!location || location->status() != CLS_SERVING || location->SpecCount() == 0) {
            continue;
        }
        const CacheLocation &loc = *location;
        if (!IsEventReportStorageType(loc.type())) {
            if (tair_value_indices && loc.type() == DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL) {
                tair_value_indices->push_back(index);
            }
            continue;
        }

        const bool check_event_report = callbacks && callbacks->check_event_report_location;
        MetaSearcher::HostCacheLocationInfo location_info;
        if (check_event_report) {
            if (!callbacks->check_event_report_location(loc, location_info)) {
                continue;
            }
        } else if (check_location && !check_location(loc)) {
            continue;
        }

        bool has_reporter_identity = location_info.has_reporter_identity;
        if (!has_reporter_identity) {
            std::string_view storage_type;
            has_reporter_identity = SnapshotUriUtils::ParseEventReportLocationIdView(
                loc.id(), storage_type, location_info.reporter_medium, location_info.reporter_host);
        }
        const bool is_vineyard = loc.type() == DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2;
        if (has_reporter_identity) {
            if (!IsReporterMediumMatched(location_info.reporter_medium, medium_set) ||
                location_info.reporter_host.empty()) {
                continue;
            }
            // The request checker already scans every EventReport URI while
            // applying the reporter generation fence. Reuse that result.
            const bool specs_already_validated = check_event_report && location_info.has_reporter_identity;
            const auto visit_logical_hosts = [&](std::string_view spec_name) {
                if (location_info.logical_hosts && !location_info.logical_hosts->empty()) {
                    for (const std::string &logical_host : *location_info.logical_hosts) {
                        visitor(logical_host, spec_name, is_vineyard, location_info.reporter_host, false);
                    }
                    return;
                }
                visitor(location_info.reporter_host, spec_name, is_vineyard, location_info.reporter_host, false);
            };
            if (!visit_spec_names) {
                if (specs_already_validated) {
                    visit_logical_hosts(std::string_view{});
                    continue;
                }
                for (size_t i = 0; i < loc.SpecCount(); ++i) {
                    if (StandardUri(loc.SpecUriView(i, uri_scratch)).Valid()) {
                        visit_logical_hosts(std::string_view{});
                        break;
                    }
                }
                continue;
            }
            for (size_t i = 0; i < loc.SpecCount(); ++i) {
                if (!specs_already_validated && !StandardUri(loc.SpecUriView(i, uri_scratch)).Valid()) {
                    continue;
                }
                visit_logical_hosts(std::string_view(loc.SpecName(i)));
            }
            continue;
        }

        for (size_t i = 0; i < loc.SpecCount(); ++i) {
            std::string_view host;
            if (medium_set.empty() && loc.TryGetSpecHostName(i, host)) {
                if (!host.empty()) {
                    visitor(host, loc.SpecName(i), false, host, true);
                }
                continue;
            }
            const StandardUri uri(loc.SpecUriView(i, uri_scratch));
            if (!uri.Valid() || !IsMediumMatched(uri, medium_set)) {
                continue;
            }
            const std::string host_port = uri.GetHostPort();
            if (!host_port.empty()) {
                visitor(host_port, loc.SpecName(i), false, host_port, true);
            }
        }
    }
}

void BuildHostsForOneKey(const CacheLocationValueView &locations,
                         const CheckLocDataExistFunc &check_location,
                         const MetaSearcher::HostCacheQueryCallbacks *callbacks,
                         const MediumViewSet &medium_set,
                         std::vector<std::string> &hosts) {
    VisitHostSpecsForOneKey(
        locations,
        check_location,
        callbacks,
        medium_set,
        false,
        0,
        nullptr,
        [&hosts](std::string_view host, std::string_view, bool, std::string_view, bool) { hosts.emplace_back(host); });
    std::sort(hosts.begin(), hosts.end());
    hosts.erase(std::unique(hosts.begin(), hosts.end()), hosts.end());
}

void BuildCandidatePresenceForOneKey(const CacheLocationValueView &locations,
                                     const CheckLocDataExistFunc &check_location,
                                     const MetaSearcher::HostCacheQueryCallbacks *callbacks,
                                     const MediumViewSet &medium_set,
                                     const std::vector<std::string> &candidate_hosts,
                                     std::uint64_t *presence_words) {
    VisitHostSpecsForOneKey(
        locations,
        check_location,
        callbacks,
        medium_set,
        false,
        0,
        nullptr,
        [&candidate_hosts, presence_words](std::string_view host, std::string_view, bool, std::string_view, bool) {
            const auto it = std::lower_bound(candidate_hosts.begin(),
                                             candidate_hosts.end(),
                                             host,
                                             [](const std::string &candidate, std::string_view value) {
                                                 return std::string_view(candidate) < value;
                                             });
            if (it != candidate_hosts.end() && std::string_view(*it) == host) {
                const size_t index = static_cast<size_t>(it - candidate_hosts.begin());
                presence_words[index / 64] |= std::uint64_t{1} << (index % 64);
            }
        });
}

class SpecBits {
public:
    void Set(size_t bit) {
        const size_t word = bit / 64;
        const std::uint64_t mask = std::uint64_t{1} << (bit % 64);
        if (word == 0) {
            low_ |= mask;
        } else {
            if (extra_.size() < word) {
                extra_.resize(word);
            }
            extra_[word - 1] |= mask;
        }
    }

    void OrWith(const SpecBits &other) {
        low_ |= other.low_;
        if (extra_.size() < other.extra_.size()) {
            extra_.resize(other.extra_.size());
        }
        for (size_t i = 0; i < other.extra_.size(); ++i) {
            extra_[i] |= other.extra_[i];
        }
    }

    // The last extra word always contains a set bit.
    bool Any() const { return low_ != 0 || !extra_.empty(); }

    bool ContainsBit(size_t bit) const {
        const size_t word = bit / 64;
        const std::uint64_t mask = std::uint64_t{1} << (bit % 64);
        return word == 0 ? (low_ & mask) != 0 : word <= extra_.size() && (extra_[word - 1] & mask) != 0;
    }

    bool ContainsAll(const SpecBits &required) const {
        if ((low_ & required.low_) != required.low_ || extra_.size() < required.extra_.size()) {
            return false;
        }
        for (size_t i = 0; i < required.extra_.size(); ++i) {
            if ((extra_[i] & required.extra_[i]) != required.extra_[i]) {
                return false;
            }
        }
        return true;
    }

    void Reset() {
        low_ = 0;
        extra_.clear();
    }

private:
    std::uint64_t low_ = 0;
    std::vector<std::uint64_t> extra_;
};

// Only canonical F<group>_N<node> and L<group>_N<node> names denote shards.
// An empty result denotes a secondary shard, which cannot supply a match.
std::string_view CrossNodeSpecName(std::string_view name) {
    const auto is_id = [](std::string_view id) {
        return !id.empty() && (id.size() == 1 || id.front() != '0') &&
               id.find_first_not_of("0123456789") == std::string_view::npos;
    };
    const size_t suffix = name.find("_N");
    if (suffix == std::string_view::npos || (name.front() != 'F' && name.front() != 'L') ||
        !is_id(name.substr(1, suffix - 1)) || !is_id(name.substr(suffix + 2))) {
        return name;
    }
    return name.substr(suffix + 2) == "0" ? name.substr(0, suffix) : std::string_view{};
}

constexpr size_t kSecondaryShard = std::numeric_limits<size_t>::max();

// Both paths look up physical names in sorted order. Assign aliases the same
// required bit once per query, without parsing names during block scans.
template <typename Name>
std::vector<size_t> CrossNodeSpecBits(const std::vector<Name> &names) {
    std::map<std::string_view, size_t> logical_bits;
    std::vector<size_t> bits;
    bits.reserve(names.size());
    for (const auto &name : names) {
        const auto logical = CrossNodeSpecName(name);
        if (logical.empty()) {
            bits.push_back(kSecondaryShard);
        } else {
            bits.push_back(logical_bits.try_emplace(logical, logical_bits.size()).first->second);
        }
    }
    return bits;
}

struct SpecCodec {
    SpecCodec(const std::vector<const LocationSpecGroup *> &full_groups,
              const std::vector<const LocationSpecGroup *> &state_groups,
              bool cross_node_tp)
        : grouped(!full_groups.empty()) {
        if (!grouped) {
            return;
        }
        for (const std::vector<const LocationSpecGroup *> *groups : {&full_groups, &state_groups}) {
            for (const LocationSpecGroup *group : *groups) {
                names.insert(names.end(), group->spec_names().begin(), group->spec_names().end());
            }
        }
        std::sort(names.begin(), names.end());
        names.erase(std::unique(names.begin(), names.end()), names.end());
        if (cross_node_tp) {
            cross_node_bits = CrossNodeSpecBits(names);
        }
        const auto encode_required = [this](const std::vector<const LocationSpecGroup *> &groups, SpecBits &required) {
            for (const LocationSpecGroup *group : groups) {
                for (const std::string &name : group->spec_names()) {
                    size_t bit = 0;
                    if (TryEncode(name, bit)) {
                        required.Set(bit);
                    }
                }
            }
        };
        encode_required(full_groups, full_required);
        encode_required(state_groups, state_required);
    }

    bool TryEncode(std::string_view name, size_t &out_bit, bool include_secondary = false) const {
        if (!grouped) {
            out_bit = 0;
            return true;
        }
        const std::vector<std::string_view>::const_iterator it = std::lower_bound(names.begin(), names.end(), name);
        if (it == names.end() || *it != name) {
            return false;
        }
        out_bit = static_cast<size_t>(it - names.begin());
        if (!cross_node_bits.empty()) {
            out_bit = cross_node_bits[out_bit];
        }
        return out_bit != kSecondaryShard || include_secondary;
    }

    bool grouped;
    std::vector<std::string_view> names;
    std::vector<size_t> cross_node_bits;
    SpecBits full_required;
    SpecBits state_required;
};

std::vector<size_t> SelectTopHostIndicesByLocal(const std::vector<MetaSearcher::HostCacheMatch> &host_matches,
                                                size_t top_k_host_count) {
    if (top_k_host_count == 0) {
        return {};
    }
    std::vector<size_t> host_indices;
    host_indices.reserve(host_matches.size());
    for (size_t i = 0; i < host_matches.size(); ++i) {
        host_indices.push_back(i);
    }
    const size_t selected_count = std::min(top_k_host_count, host_indices.size());
    std::partial_sort(host_indices.begin(),
                      host_indices.begin() + selected_count,
                      host_indices.end(),
                      [&host_matches](size_t lhs, size_t rhs) {
                          if (host_matches[lhs].local != host_matches[rhs].local) {
                              return host_matches[lhs].local > host_matches[rhs].local;
                          }
                          return host_matches[lhs].host_ip_port < host_matches[rhs].host_ip_port;
                      });
    host_indices.resize(selected_count);
    return host_indices;
}

template <typename Value>
using HostValues = std::vector<std::pair<std::string_view, Value>>;

struct HostKeyProjection {
    // Views borrow from compact or the request callbacks; GetHostPort() results live in the deque.
    HostValues<SpecBits> hosts;
    std::unique_ptr<std::deque<std::string>> owned_fallback_hosts;
    std::vector<size_t> tair_value_indices;
};

struct PeerKeyProjection {
    HostValues<SpecBits> peers;
    HostValues<std::vector<std::string_view>> local_peers;
};

template <typename Value>
Value &AppendHostValue(HostValues<Value> &entries, std::string_view host) {
    if (entries.empty() || entries.back().first != host) {
        entries.emplace_back(host, Value{});
    }
    return entries.back().second;
}

template <typename Value, typename Merge>
void SortAndMergeHosts(HostValues<Value> &entries, Merge merge) {
    using Entry = typename HostValues<Value>::value_type;
    std::sort(entries.begin(), entries.end(), [](const Entry &lhs, const Entry &rhs) { return lhs.first < rhs.first; });
    size_t count = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        if (count > 0 && entries[count - 1].first == entries[i].first) {
            merge(entries[count - 1].second, entries[i].second);
        } else {
            if (count != i) {
                entries[count] = std::move(entries[i]);
            }
            ++count;
        }
    }
    entries.resize(count);
}

template <typename Value>
const Value *FindHostValue(const HostValues<Value> &entries, std::string_view host) {
    using Entry = typename HostValues<Value>::value_type;
    const typename HostValues<Value>::const_iterator it =
        std::lower_bound(entries.begin(), entries.end(), host, [](const Entry &entry, std::string_view value) {
            return entry.first < value;
        });
    return it != entries.end() && it->first == host ? &it->second : nullptr;
}

void BuildHostProjection(const CompactLocationsPerKey &compact,
                         size_t key,
                         const CheckLocDataExistFunc &check_location,
                         const MetaSearcher::HostCacheQueryCallbacks *callbacks,
                         const MediumViewSet &medium_set,
                         const SpecCodec &codec,
                         bool collect_tair,
                         HostKeyProjection &projection,
                         PeerKeyProjection *peer_projection) {
    VisitHostSpecsForOneKey(
        compact[key],
        check_location,
        callbacks,
        medium_set,
        codec.grouped,
        compact.offsets[key],
        collect_tair ? &projection.tair_value_indices : nullptr,
        [&](std::string_view host, std::string_view name, bool is_vineyard, std::string_view reporter, bool temporary) {
            size_t bit = 0;
            if (!codec.TryEncode(name, bit, collect_tair)) {
                // Ignore auxiliary specs outside the query's required groups so hosts
                // carrying only ignored specs do not occupy Top-K candidate slots.
                return;
            }
            if (temporary) {
                if (!projection.owned_fallback_hosts) {
                    projection.owned_fallback_hosts = std::make_unique<std::deque<std::string>>();
                }
                host = projection.owned_fallback_hosts->emplace_back(host);
                reporter = host;
            }
            auto &specs = AppendHostValue(projection.hosts, host);
            if (bit == kSecondaryShard) {
                // An empty entry distinguishes a known secondary from an unseen
                // reporter when filling spare Top-K slots with Tair matches.
                return;
            }
            specs.Set(bit);
            if (is_vineyard && peer_projection) {
                AppendHostValue(peer_projection->peers, reporter).Set(bit);
                std::vector<std::string_view> &local = AppendHostValue(peer_projection->local_peers, host);
                if (local.empty() || local.back() != reporter) {
                    local.push_back(reporter);
                }
            }
        });
    const auto merge_specs = [](SpecBits &lhs, const SpecBits &rhs) { lhs.OrWith(rhs); };
    SortAndMergeHosts(projection.hosts, merge_specs);
    if (peer_projection) {
        SortAndMergeHosts(peer_projection->peers, merge_specs);
        SortAndMergeHosts(peer_projection->local_peers,
                          [](std::vector<std::string_view> &lhs, const std::vector<std::string_view> &rhs) {
                              lhs.insert(lhs.end(), rhs.begin(), rhs.end());
                          });
    }
}

void RemoveSecondaryOnlyHosts(const std::vector<HostKeyProjection> &projection, std::vector<std::string> &candidates) {
    std::unordered_map<std::string_view, bool> has_primary;
    for (const auto &key : projection) {
        for (const auto &[host, specs] : key.hosts) {
            has_primary[host] |= specs.Any();
        }
    }
    candidates.erase(std::remove_if(candidates.begin(),
                                    candidates.end(),
                                    [&](const std::string &host) {
                                        const auto it = has_primary.find(host);
                                        return it != has_primary.end() && !it->second;
                                    }),
                     candidates.end());
}

int64_t ComputePrefixMatchBlocks(const std::vector<SpecBits> &specs_by_key, bool use_eagle_pop) {
    int64_t prefix_len = 0;
    for (const SpecBits &specs : specs_by_key) {
        if (!specs.Any()) {
            break;
        }
        ++prefix_len;
    }
    if (use_eagle_pop) {
        prefix_len = std::max<int64_t>(prefix_len - 1, 0);
    }
    return prefix_len;
}

ErrorCode ClassifySpecGroups(RequestContext *request_context,
                             const std::vector<LocationSpecGroup> &location_spec_groups,
                             char state_category,
                             bool cross_node_tp,
                             std::vector<const LocationSpecGroup *> &full_groups,
                             std::vector<const LocationSpecGroup *> &state_groups) {
    full_groups.clear();
    state_groups.clear();
    for (const auto &group : location_spec_groups) {
        const auto &group_name = group.name();
        const char category = group_name.empty() ? '?' : group_name.front();
        if (category == 'F') {
            full_groups.push_back(&group);
        } else if (category == state_category) {
            state_groups.push_back(&group);
        } else {
            // Grouped prefix match evaluates only F and its state category
            // (L for Mamba, W for SWA). Other registered groups (e.g. draft or
            // auxiliary pools) do not constrain prefix matching.
            continue;
        }
    }
    const auto has_required_specs = [cross_node_tp](const auto &groups) {
        if (!cross_node_tp) {
            return !groups.empty();
        }
        for (const auto *group : groups) {
            for (const auto &name : group->spec_names()) {
                if (!CrossNodeSpecName(name).empty()) {
                    return true;
                }
            }
        }
        return false;
    };
    if (!has_required_specs(full_groups) || !has_required_specs(state_groups)) {
        const std::string error_msg =
            "both F and " + std::string(1, state_category) + " location spec groups are required";
        request_context->error_tracer()->AddErrorMsg(error_msg);
        KVCM_LOG_WARN("%s", error_msg.c_str());
        return EC_BADARGS;
    }
    return EC_OK;
}

// Mamba requires one complete state at the resume point; SWA requires a
// complete trailing window. Near the prompt start, all available history
// suffices. Scan each position at most once, even when windows overlap.
template <typename HasState>
int64_t FindLastCompleteWindow(size_t prefix_len, size_t window_blocks, HasState &&has_state) {
    size_t run_end = prefix_len;
    size_t run_length = 0;
    for (size_t offset = prefix_len; offset > 0; --offset) {
        if (!has_state(offset - 1)) {
            run_end = offset - 1;
            run_length = 0;
        } else if (++run_length >= std::min(window_blocks, run_end)) {
            return static_cast<int64_t>(run_end);
        }
    }
    return 0;
}

int64_t ComputeGroupedPrefixMatchBlocks(const std::vector<SpecBits> &specs_by_key,
                                        bool use_eagle_pop,
                                        const SpecCodec &codec,
                                        size_t window_blocks) {
    size_t full_prefix_len = 0;
    for (; full_prefix_len < specs_by_key.size(); ++full_prefix_len) {
        if (!specs_by_key[full_prefix_len].ContainsAll(codec.full_required)) {
            break;
        }
    }
    if (use_eagle_pop && full_prefix_len > 0) {
        --full_prefix_len;
    }
    return FindLastCompleteWindow(full_prefix_len, window_blocks, [&](size_t index) {
        return specs_by_key[index].ContainsAll(codec.state_required);
    });
}

void CollectHostSpecs(std::string_view host,
                      const std::vector<HostKeyProjection> &projection,
                      std::vector<SpecBits> &specs) {
    for (size_t i = 0; i < projection.size(); ++i) {
        const SpecBits *local = FindHostValue(projection[i].hosts, host);
        if (local) {
            specs[i] = *local;
        } else {
            specs[i].Reset();
        }
    }
}

std::vector<SpecBits> BuildBaseSpecs(const CompactLocationsPerKey &compact,
                                     const std::vector<HostKeyProjection> &projection,
                                     const CheckLocDataExistFunc &check_location,
                                     const MetaSearcher::HostCacheQueryCallbacks *callbacks,
                                     const SpecCodec &codec,
                                     SelectLocationPolicy *policy) {
    const bool use_batch = callbacks && callbacks->check_storage_locations_exist;
    MetaSearcher::StorageLocationExistResult storage_exist_result;
    if (use_batch) {
        std::vector<const CacheLocation *> candidates;
        for (const HostKeyProjection &key : projection) {
            for (size_t idx : key.tair_value_indices) {
                candidates.push_back(compact.values[idx].get());
            }
        }
        if (!candidates.empty()) {
            storage_exist_result = callbacks->check_storage_locations_exist(candidates);
        }
    }

    SpecBits all_required = codec.full_required;
    all_required.OrWith(codec.state_required);
    std::vector<SpecBits> base_specs(projection.size());
    std::vector<std::string> unused_prune_ids;
    // Eligibility depends only on single-location type/authority in shipped policies.
    std::optional<std::string_view> last_direct_host;
    std::string last_authority_prefix;
    std::string uri_scratch;
    bool last_eligible = false;
    for (size_t i = 0; i < projection.size(); ++i) {
        for (size_t idx : projection[i].tair_value_indices) {
            if (codec.grouped ? base_specs[i].ContainsAll(all_required) : base_specs[i].Any()) {
                break;
            }
            const CacheLocationConstPtr &loc = compact.values[idx];
            if (!(use_batch ? storage_exist_result.IsPresent(loc.get()) : !check_location || check_location(*loc))) {
                continue;
            }
            if (loc->id().empty()) {
                continue;
            }
            std::string_view host;
            const bool direct = loc->TryGetSpecHostName(0, host);
            const std::string_view first_uri = direct ? std::string_view{} : loc->SpecUriView(0, uri_scratch);
            const bool cached =
                direct ? last_direct_host == host
                       : !last_authority_prefix.empty() &&
                             first_uri.compare(0, last_authority_prefix.size(), last_authority_prefix) == 0;
            bool eligible = last_eligible;
            if (!cached) {
                const CacheLocationValueView single(compact.values.begin() + static_cast<ptrdiff_t>(idx),
                                                    compact.values.begin() + static_cast<ptrdiff_t>(idx + 1));
                const CacheLocationConstPtr winner = policy->SelectForMatch(single, nullptr, unused_prune_ids);
                eligible = winner && !winner->id().empty();
                if (direct) {
                    last_direct_host = host;
                    last_authority_prefix.clear();
                    last_eligible = eligible;
                } else if (StandardUri::ExtractHostName(first_uri, host)) {
                    const size_t delimiter = first_uri.find_first_of("/?", first_uri.find("://") + 3);
                    if (delimiter != std::string_view::npos) {
                        last_direct_host.reset();
                        last_authority_prefix.assign(first_uri, 0, delimiter + 1);
                        last_eligible = eligible;
                    }
                }
            }
            if (!eligible) {
                continue;
            }
            for (size_t j = 0; j < loc->SpecCount(); ++j) {
                size_t bit = 0;
                if (codec.TryEncode(loc->SpecName(j), bit)) {
                    base_specs[i].Set(bit);
                }
            }
        }
    }
    return base_specs;
}

// Keep the block/spec mapping explicit, just as requested_spec_names does in
// GetCacheLocationsByBackend. Full groups each use one PREFIX selection;
// all missing Linear/SWA spec positions share one COVERAGE selection.
void AddPeerSpecs(std::string_view host,
                  const std::vector<HostKeyProjection> &projection,
                  const std::vector<PeerKeyProjection> &peer_projection,
                  const std::unordered_set<std::string_view> &local_peers,
                  const std::vector<const LocationSpecGroup *> &groups,
                  const SpecCodec &codec,
                  size_t block_count,
                  LocationSelectStrategy strategy,
                  std::vector<SpecBits> &combined) {
    struct QueryPosition {
        size_t block;
        size_t bit;
    };
    std::vector<QueryPosition> positions;
    std::vector<bool> base_hits;
    std::unordered_map<size_t, std::vector<std::string>> candidates;
    const auto add_position = [&](size_t block, size_t bit, const SpecBits *local) {
        if (local && local->ContainsBit(bit)) {
            return;
        }
        const size_t index = positions.size();
        positions.push_back({block, bit});
        base_hits.push_back(combined[block].ContainsBit(bit));
        for (const std::pair<std::string_view, SpecBits> &peer : peer_projection[block].peers) {
            if (local_peers.find(peer.first) == local_peers.end() && peer.second.ContainsBit(bit)) {
                candidates[index].emplace_back(peer.first);
            }
        }
    };
    for (const LocationSpecGroup *group : groups) {
        std::vector<size_t> bits;
        if (group) {
            for (const std::string &name : group->spec_names()) {
                size_t bit = 0;
                if (codec.TryEncode(name, bit)) {
                    bits.push_back(bit);
                }
            }
        }
        for (size_t block = 0; block < block_count; ++block) {
            const SpecBits *local = FindHostValue(projection[block].hosts, host);
            if (!group) {
                add_position(block, 0, local);
                continue;
            }
            for (size_t bit : bits) {
                add_position(block, bit, local);
            }
        }
    }
    const V6DPeerSelection selection = strategy == LocationSelectStrategy::LSS_V6D_PREFIX
                                           ? SelectV6DByCombinedPrefix(base_hits, candidates)
                                           : SelectV6DByIncrementalCoverage(base_hits, candidates);
    for (size_t index : selection.covered_indices) {
        const QueryPosition &position = positions[index];
        combined[position.block].Set(position.bit);
    }
}

int64_t
ComputeHostMatch(const std::vector<SpecBits> &specs, bool use_eagle_pop, const SpecCodec &codec, size_t window_blocks) {
    return codec.grouped ? ComputeGroupedPrefixMatchBlocks(specs, use_eagle_pop, codec, window_blocks)
                         : ComputePrefixMatchBlocks(specs, use_eagle_pop);
}

int64_t ComputeRemoteHostMatch(std::string_view host,
                               const std::vector<HostKeyProjection> &projection,
                               const std::vector<PeerKeyProjection> &peer_projection,
                               const std::vector<SpecBits> &base_specs,
                               bool use_eagle_pop,
                               const std::vector<const LocationSpecGroup *> &full_groups,
                               const std::vector<const LocationSpecGroup *> &state_groups,
                               const SpecCodec &codec,
                               size_t window_blocks,
                               std::vector<SpecBits> &combined) {
    CollectHostSpecs(host, projection, combined);
    for (size_t i = 0; i < combined.size(); ++i) {
        combined[i].OrWith(base_specs[i]);
    }
    if (!peer_projection.empty()) {
        std::unordered_set<std::string_view> local_peers;
        for (const PeerKeyProjection &key : peer_projection) {
            const std::vector<std::string_view> *peers = FindHostValue(key.local_peers, host);
            if (peers) {
                local_peers.insert(peers->begin(), peers->end());
            }
        }
        const auto add_peers =
            [&](const std::vector<const LocationSpecGroup *> &groups, size_t blocks, LocationSelectStrategy strategy) {
                AddPeerSpecs(host, projection, peer_projection, local_peers, groups, codec, blocks, strategy, combined);
            };
        if (!codec.grouped) {
            add_peers({nullptr}, combined.size(), LocationSelectStrategy::LSS_V6D_PREFIX);
        } else {
            for (const LocationSpecGroup *group : full_groups) {
                add_peers({group}, combined.size(), LocationSelectStrategy::LSS_V6D_PREFIX);
            }
            size_t full_prefix = 0;
            while (full_prefix < combined.size() && combined[full_prefix].ContainsAll(codec.full_required)) {
                ++full_prefix;
            }
            if (use_eagle_pop && full_prefix > 0) {
                --full_prefix;
            }
            add_peers(state_groups, full_prefix, LocationSelectStrategy::LSS_V6D_COVERAGE);
        }
    }
    return ComputeHostMatch(combined, use_eagle_pop, codec, window_blocks);
}

ErrorCode PrefixMatchByHostWithRemote(MetaIndexer *meta_indexer,
                                      const CheckLocDataExistFunc &check_location,
                                      RequestContext *request_context,
                                      const MetaSearcher::KeyVector &keys,
                                      bool use_eagle_pop,
                                      const std::vector<std::string> &medium_filter,
                                      const std::vector<const LocationSpecGroup *> &full_groups,
                                      const std::vector<const LocationSpecGroup *> &state_groups,
                                      std::vector<MetaSearcher::HostCacheMatch> &out_matches,
                                      const MetaSearcher::HostCacheQueryCallbacks *callbacks,
                                      size_t top_k_host_count,
                                      const std::vector<DataStorageType> &backend_types,
                                      SelectLocationPolicy *policy,
                                      size_t window_blocks = 1,
                                      bool cross_node_tp = false) {
    const bool use_tair =
        std::find(backend_types.begin(), backend_types.end(), DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL) !=
        backend_types.end();
    const bool enable_p2p =
        std::find(backend_types.begin(), backend_types.end(), DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2) !=
        backend_types.end();
    if (use_tair && !policy) {
        request_context->error_tracer()->AddErrorMsg("Tair host evaluation requires a location selection policy");
        return EC_BADARGS;
    }
    auto *service_metrics_collector = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(service_metrics_collector, MetaSearcherIndexerGet);
    CompactLocationsPerKey compact;
    const MetaIndexer::Result result = meta_indexer->GetLocationValues(request_context, keys, compact);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(service_metrics_collector, MetaSearcherIndexerGet);
    LogErrorCodes("PrefixMatchByHostWithRemote", result.error_codes, keys);
    size_t key_count = 0;
    while (key_count < keys.size() && result.error_codes[key_count] == EC_OK) {
        ++key_count;
    }
    if (key_count < keys.size() && result.error_codes[key_count] != EC_NOENT) {
        request_context->error_tracer()->AddErrorMsg("prefix match metadata read failed");
        return result.error_codes[key_count];
    }
    if (key_count == 0) {
        return EC_OK;
    }

    const SpecCodec codec(full_groups, state_groups, cross_node_tp);
    std::vector<HostKeyProjection> projection(key_count);
    std::vector<PeerKeyProjection> peer_projection;
    if (enable_p2p) {
        peer_projection.resize(key_count);
    }
    const MediumViewSet mediums = BuildMediumViewSet(medium_filter);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(service_metrics_collector, MetaSearcherHostProjection);
    const bool projected = meta_indexer->ParallelForQuery(key_count, [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) {
            BuildHostProjection(compact,
                                i,
                                check_location,
                                callbacks,
                                mediums,
                                codec,
                                use_tair,
                                projection[i],
                                enable_p2p ? &peer_projection[i] : nullptr);
        }
    });
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(service_metrics_collector, MetaSearcherHostProjection);
    if (!projected) {
        request_context->error_tracer()->AddErrorMsg("parallel host cache projection failed");
        return EC_ERROR;
    }

    std::vector<MetaSearcher::HostCacheMatch> matches;
    for (const std::pair<std::string_view, SpecBits> &entry : projection.front().hosts) {
        if (cross_node_tp && !entry.second.Any()) {
            continue;
        }
        matches.push_back({std::string(entry.first), 0, 0});
    }
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(service_metrics_collector, MetaSearcherHostPrefixReduce);
    const bool reduced = meta_indexer->ParallelForQuery(matches.size(), [&](size_t begin, size_t end) {
        std::vector<SpecBits> scratch(key_count);
        for (size_t i = begin; i < end; ++i) {
            CollectHostSpecs(matches[i].host_ip_port, projection, scratch);
            matches[i].local = ComputeHostMatch(scratch, use_eagle_pop, codec, window_blocks);
            matches[i].global = matches[i].local;
        }
    });
    if (!reduced) {
        request_context->error_tracer()->AddErrorMsg("parallel host prefix reduction failed");
        return EC_ERROR;
    }
    const auto selected = SelectTopHostIndicesByLocal(matches, top_k_host_count);
    const auto list_candidate_hosts =
        callbacks && callbacks->list_candidate_hosts ? &callbacks->list_candidate_hosts : nullptr;
    const bool needs_tair_candidates = use_tair && list_candidate_hosts && matches.size() < top_k_host_count;
    const bool use_base_specs = use_tair && (!selected.empty() || needs_tair_candidates);
    const std::vector<SpecBits> base_specs =
        use_base_specs ? BuildBaseSpecs(compact, projection, check_location, callbacks, codec, policy)
                       : std::vector<SpecBits>(key_count);
    const auto remote_match = [&](std::string_view host, std::vector<SpecBits> &scratch) {
        return ComputeRemoteHostMatch(host,
                                      projection,
                                      peer_projection,
                                      base_specs,
                                      use_eagle_pop,
                                      full_groups,
                                      state_groups,
                                      codec,
                                      window_blocks,
                                      scratch);
    };
    if (!selected.empty()) {
        const bool evaluated = meta_indexer->ParallelForQuery(selected.size(), [&](size_t begin, size_t end) {
            std::vector<SpecBits> scratch(key_count);
            for (size_t i = begin; i < end; ++i) {
                MetaSearcher::HostCacheMatch &match = matches[selected[i]];
                match.global = remote_match(match.host_ip_port, scratch);
            }
        });
        if (!evaluated) {
            request_context->error_tracer()->AddErrorMsg("parallel remote host evaluation failed");
            return EC_ERROR;
        }
    }
    if (needs_tair_candidates && base_specs.front().Any()) {
        std::vector<std::string> candidates = (*list_candidate_hosts)(medium_filter);
        candidates.erase(std::remove_if(candidates.begin(),
                                        candidates.end(),
                                        [&projection, cross_node_tp](const std::string &host) {
                                            const auto *first = FindHostValue(projection.front().hosts, host);
                                            return first && (!cross_node_tp || first->Any());
                                        }),
                         candidates.end());
        if (cross_node_tp && !candidates.empty()) {
            RemoveSecondaryOnlyHosts(projection, candidates);
        }
        std::mt19937_64 random(std::hash<std::string>{}(request_context->trace_id()));
        std::shuffle(candidates.begin(), candidates.end(), random);
        const size_t available_slots = top_k_host_count - matches.size();
        size_t added = 0;
        std::vector<SpecBits> scratch(key_count);
        for (const std::string &host : candidates) {
            if (added == available_slots) {
                break;
            }
            const int64_t global = remote_match(host, scratch);
            if (global > 0) {
                matches.push_back({host, 0, global});
                ++added;
            }
        }
        std::sort(matches.begin(), matches.end(), [](const auto &lhs, const auto &rhs) {
            return lhs.host_ip_port < rhs.host_ip_port;
        });
    }
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(service_metrics_collector, MetaSearcherHostPrefixReduce);
    for (auto &match : matches) {
        if (match.local > 0 || match.global > 0) {
            out_matches.push_back(std::move(match));
        }
    }
    return EC_OK;
}

ErrorCode PrefixMatchByHostLocalOnly(MetaIndexer *meta_indexer,
                                     const CheckLocDataExistFunc &check_loc_data_exist,
                                     RequestContext *request_context,
                                     const MetaSearcher::KeyVector &keys,
                                     bool use_eagle_pop,
                                     const std::vector<std::string> &medium_filter,
                                     std::vector<MetaSearcher::HostCacheMatch> &out_matches,
                                     const MetaSearcher::HostCacheQueryCallbacks *callbacks) {
    auto *service_metrics_collector = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
    const MediumViewSet medium_set = BuildMediumViewSet(medium_filter);
    std::vector<std::string> candidate_hosts;
    std::unique_ptr<std::atomic<std::size_t>[]> prefix_stops;
    std::size_t presence_word_count = 0;
    ConcurrentWallTimer projection_wall_timer;

    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(service_metrics_collector, MetaSearcherIndexerGet);
    const auto visitor =
        [&keys,
         &check_loc_data_exist,
         callbacks,
         &medium_set,
         &candidate_hosts,
         &prefix_stops,
         &presence_word_count,
         &projection_wall_timer](std::size_t begin, const CompactLocationsPerKey &locations, std::size_t valid_count) {
            auto projection_scope = projection_wall_timer.Measure();
            std::size_t first_local_index = 0;
            if (begin == 0) {
                BuildHostsForOneKey(locations[0], check_loc_data_exist, callbacks, medium_set, candidate_hosts);
                if (candidate_hosts.empty()) {
                    return size_t{0};
                }
                presence_word_count = WordCountForBits(candidate_hosts.size());
                prefix_stops = std::make_unique<std::atomic<std::size_t>[]>(candidate_hosts.size());
                for (std::size_t i = 0; i < candidate_hosts.size(); ++i) {
                    prefix_stops[i].store(keys.size(), std::memory_order_relaxed);
                }
                first_local_index = 1;
            }

            std::vector<std::uint64_t> presence_words(presence_word_count, 0);
            for (std::size_t local_index = first_local_index; local_index < valid_count; ++local_index) {
                const std::size_t key_index = begin + local_index;
                bool any_host_needs_key = false;
                for (std::size_t host_index = 0; host_index < candidate_hosts.size(); ++host_index) {
                    if (key_index < prefix_stops[host_index].load(std::memory_order_relaxed)) {
                        any_host_needs_key = true;
                        break;
                    }
                }
                if (!any_host_needs_key) {
                    // Prefix stops are monotonic. Once every candidate has
                    // stopped at or before this key, no later key in this
                    // ordered callback range can change the result.
                    break;
                }

                std::fill(presence_words.begin(), presence_words.end(), 0);
                BuildCandidatePresenceForOneKey(locations[local_index],
                                                check_loc_data_exist,
                                                callbacks,
                                                medium_set,
                                                candidate_hosts,
                                                presence_words.data());
                for (std::size_t host_index = 0; host_index < candidate_hosts.size(); ++host_index) {
                    std::size_t current = prefix_stops[host_index].load(std::memory_order_relaxed);
                    if (key_index >= current) {
                        continue;
                    }
                    const std::uint64_t bit = std::uint64_t{1} << (host_index % 64);
                    if ((presence_words[host_index / 64] & bit) != 0) {
                        continue;
                    }
                    while (key_index < current &&
                           !prefix_stops[host_index].compare_exchange_weak(
                               current, key_index, std::memory_order_relaxed, std::memory_order_relaxed)) {}
                }
            }

            bool every_host_stopped = true;
            std::size_t last_required_key = 0;
            for (std::size_t host_index = 0; host_index < candidate_hosts.size(); ++host_index) {
                const std::size_t stop = prefix_stops[host_index].load(std::memory_order_relaxed);
                if (stop == keys.size()) {
                    every_host_stopped = false;
                    break;
                }
                last_required_key = std::max(last_required_key, stop);
            }
            return every_host_stopped ? last_required_key : keys.size();
        };
    const MetaIndexer::PrefixLocationResult result =
        meta_indexer->VisitLocationValuesForPrefix(request_context, keys, visitor);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(service_metrics_collector, MetaSearcherIndexerGet);
    KVCM_METRICS_COLLECTOR_SET_METRICS(
        service_metrics_collector, meta_searcher, host_projection_time_us, projection_wall_timer.elapsed_us());
    const std::size_t valid_key_count = result.valid_key_count;
    if (valid_key_count < keys.size() && result.terminal_ec != EC_OK) {
        KVCM_LOG_DEBUG("prefix match by host end because Get keys[%lu](%lu) return %d",
                       valid_key_count,
                       keys[valid_key_count],
                       result.terminal_ec);
        if (result.terminal_ec != ErrorCode::EC_NOENT) {
            request_context->error_tracer()->AddErrorMsg("prefix match metadata read failed");
            return result.terminal_ec;
        }
    }
    if (candidate_hosts.empty() || valid_key_count == 0) {
        return EC_OK;
    }

    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(service_metrics_collector, MetaSearcherHostPrefixReduce);
    out_matches.reserve(candidate_hosts.size());
    for (std::size_t host_index = 0; host_index < candidate_hosts.size(); ++host_index) {
        int64_t prefix_len =
            static_cast<int64_t>(std::min(valid_key_count, prefix_stops[host_index].load(std::memory_order_relaxed)));
        if (use_eagle_pop) {
            prefix_len = std::max<int64_t>(prefix_len - 1, 0);
        }
        if (prefix_len > 0) {
            out_matches.push_back(
                MetaSearcher::HostCacheMatch{std::move(candidate_hosts[host_index]), prefix_len, prefix_len});
        }
    }
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(service_metrics_collector, MetaSearcherHostPrefixReduce);
    return EC_OK;
}

ErrorCode PrefixMatchWithGroupsByHostLocalOnly(MetaIndexer *meta_indexer,
                                               const CheckLocDataExistFunc &check_loc_data_exist,
                                               RequestContext *request_context,
                                               const MetaSearcher::KeyVector &keys,
                                               bool use_eagle_pop,
                                               const std::vector<std::string> &medium_filter,
                                               const std::vector<const LocationSpecGroup *> &full_groups,
                                               const std::vector<const LocationSpecGroup *> &state_groups,
                                               std::vector<MetaSearcher::HostCacheMatch> &out_matches,
                                               const MetaSearcher::HostCacheQueryCallbacks *callbacks,
                                               size_t window_blocks,
                                               bool cross_node_tp) {
    auto *service_metrics_collector = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
    const MediumViewSet medium_set = BuildMediumViewSet(medium_filter);

    std::vector<std::string> required_spec_names;
    auto append_required_names = [&required_spec_names](const std::vector<const LocationSpecGroup *> &groups) {
        for (const auto *group : groups) {
            required_spec_names.insert(
                required_spec_names.end(), group->spec_names().begin(), group->spec_names().end());
        }
    };
    append_required_names(full_groups);
    append_required_names(state_groups);
    std::sort(required_spec_names.begin(), required_spec_names.end());
    required_spec_names.erase(std::unique(required_spec_names.begin(), required_spec_names.end()),
                              required_spec_names.end());
    const auto cross_node_bits = cross_node_tp ? CrossNodeSpecBits(required_spec_names) : std::vector<size_t>{};
    const size_t spec_word_count = WordCountForBits(required_spec_names.size());
    std::vector<std::uint64_t> full_required(spec_word_count, 0);
    std::vector<std::uint64_t> state_required(spec_word_count, 0);
    auto build_required_mask = [&](const std::vector<const LocationSpecGroup *> &groups,
                                   std::vector<std::uint64_t> &mask) {
        for (const auto *group : groups) {
            for (const auto &spec_name : group->spec_names()) {
                const auto it = std::lower_bound(required_spec_names.begin(), required_spec_names.end(), spec_name);
                assert(it != required_spec_names.end() && *it == spec_name);
                const size_t physical = static_cast<size_t>(it - required_spec_names.begin());
                const size_t index = cross_node_tp ? cross_node_bits[physical] : physical;
                if (index == kSecondaryShard) {
                    continue;
                }
                mask[index / 64] |= std::uint64_t{1} << (index % 64);
            }
        }
    };
    build_required_mask(full_groups, full_required);
    build_required_mask(state_groups, state_required);

    std::vector<std::string> candidate_hosts;
    std::unique_ptr<std::atomic<std::size_t>[]> full_prefix_stops;
    std::vector<std::uint64_t> state_present_words;
    std::size_t state_key_word_count = 0;
    std::atomic<bool> projection_invalid(false);
    ConcurrentWallTimer projection_wall_timer;

    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(service_metrics_collector, MetaSearcherIndexerGet);
    const auto visitor = [&keys,
                          &check_loc_data_exist,
                          callbacks,
                          &medium_set,
                          &candidate_hosts,
                          &required_spec_names,
                          &cross_node_bits,
                          &full_required,
                          &state_required,
                          &full_prefix_stops,
                          &state_present_words,
                          &state_key_word_count,
                          &projection_invalid,
                          &projection_wall_timer,
                          spec_word_count](
                             std::size_t begin, const CompactLocationsPerKey &locations, std::size_t valid_count) {
        auto projection_scope = projection_wall_timer.Measure();
        if (begin == 0) {
            BuildHostsForOneKey(locations[0], check_loc_data_exist, callbacks, medium_set, candidate_hosts);
            if (candidate_hosts.empty()) {
                return size_t{0};
            }
            if (spec_word_count > std::numeric_limits<size_t>::max() / candidate_hosts.size()) {
                projection_invalid.store(true, std::memory_order_relaxed);
                return size_t{0};
            }
            full_prefix_stops = std::make_unique<std::atomic<std::size_t>[]>(candidate_hosts.size());
            for (std::size_t i = 0; i < candidate_hosts.size(); ++i) {
                full_prefix_stops[i].store(keys.size(), std::memory_order_relaxed);
            }
            state_key_word_count = WordCountForBits(keys.size());
            if (state_key_word_count > std::numeric_limits<size_t>::max() / candidate_hosts.size()) {
                projection_invalid.store(true, std::memory_order_relaxed);
                return size_t{0};
            }
            state_present_words.assign(state_key_word_count * candidate_hosts.size(), 0);
        }

        std::vector<std::uint64_t> seen_words(candidate_hosts.size() * spec_word_count, 0);
        std::vector<std::uint8_t> host_present(candidate_hosts.size(), 0);
        for (std::size_t local_index = 0; local_index < valid_count; ++local_index) {
            const std::size_t key_index = begin + local_index;
            bool any_host_needs_key = false;
            for (size_t host_index = 0; host_index < candidate_hosts.size(); ++host_index) {
                if (key_index < full_prefix_stops[host_index].load(std::memory_order_relaxed)) {
                    any_host_needs_key = true;
                    break;
                }
            }
            if (!any_host_needs_key) {
                break;
            }
            std::fill(seen_words.begin(), seen_words.end(), 0);
            std::fill(host_present.begin(), host_present.end(), 0);
            VisitHostSpecsForOneKey(
                locations[local_index],
                check_loc_data_exist,
                callbacks,
                medium_set,
                true,
                0,
                nullptr,
                [&candidate_hosts, &required_spec_names, &cross_node_bits, &seen_words, &host_present, spec_word_count](
                    std::string_view host, std::string_view spec_name, bool, std::string_view, bool) {
                    const auto host_it = std::lower_bound(candidate_hosts.begin(),
                                                          candidate_hosts.end(),
                                                          host,
                                                          [](const std::string &candidate, std::string_view value) {
                                                              return std::string_view(candidate) < value;
                                                          });
                    if (host_it == candidate_hosts.end() || std::string_view(*host_it) != host) {
                        return;
                    }
                    const size_t host_index = static_cast<size_t>(host_it - candidate_hosts.begin());
                    host_present[host_index] = 1;
                    const auto spec_it = std::lower_bound(required_spec_names.begin(),
                                                          required_spec_names.end(),
                                                          spec_name,
                                                          [](const std::string &candidate, std::string_view value) {
                                                              return std::string_view(candidate) < value;
                                                          });
                    if (spec_it == required_spec_names.end() || std::string_view(*spec_it) != spec_name) {
                        return;
                    }
                    const size_t physical = static_cast<size_t>(spec_it - required_spec_names.begin());
                    const size_t spec_index = cross_node_bits.empty() ? physical : cross_node_bits[physical];
                    if (spec_index == kSecondaryShard) {
                        return;
                    }
                    seen_words[host_index * spec_word_count + spec_index / 64] |= std::uint64_t{1} << (spec_index % 64);
                });

            for (size_t host_index = 0; host_index < candidate_hosts.size(); ++host_index) {
                bool has_full = host_present[host_index] != 0;
                bool has_state = has_full;
                for (size_t word = 0; word < spec_word_count && (has_full || has_state); ++word) {
                    const auto seen = seen_words[host_index * spec_word_count + word];
                    has_full = has_full && (seen & full_required[word]) == full_required[word];
                    has_state = has_state && (seen & state_required[word]) == state_required[word];
                }
                if (has_state) {
                    state_present_words[host_index * state_key_word_count + key_index / 64] |= std::uint64_t{1}
                                                                                               << (key_index % 64);
                }
                if (!has_full) {
                    std::size_t current = full_prefix_stops[host_index].load(std::memory_order_relaxed);
                    while (key_index < current &&
                           !full_prefix_stops[host_index].compare_exchange_weak(
                               current, key_index, std::memory_order_relaxed, std::memory_order_relaxed)) {}
                }
            }
        }

        bool every_host_stopped = true;
        std::size_t last_required_key = 0;
        for (std::size_t host_index = 0; host_index < candidate_hosts.size(); ++host_index) {
            const std::size_t stop = full_prefix_stops[host_index].load(std::memory_order_relaxed);
            if (stop == keys.size()) {
                every_host_stopped = false;
                break;
            }
            last_required_key = std::max(last_required_key, stop);
        }
        return every_host_stopped ? last_required_key : keys.size();
    };
    const MetaIndexer::PrefixLocationResult result =
        meta_indexer->VisitLocationValuesForPrefix(request_context, keys, visitor);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(service_metrics_collector, MetaSearcherIndexerGet);
    KVCM_METRICS_COLLECTOR_SET_METRICS(
        service_metrics_collector, meta_searcher, host_projection_time_us, projection_wall_timer.elapsed_us());
    if (projection_invalid.load(std::memory_order_relaxed)) {
        request_context->error_tracer()->AddErrorMsg("grouped host/spec flag matrix size overflow");
        return EC_ERROR;
    }
    const std::size_t valid_key_count = result.valid_key_count;
    if (valid_key_count < keys.size() && result.terminal_ec != EC_OK) {
        KVCM_LOG_DEBUG("prefix match with groups by host end because Get keys[%lu](%lu) return %d",
                       valid_key_count,
                       keys[valid_key_count],
                       result.terminal_ec);
        if (result.terminal_ec != ErrorCode::EC_NOENT) {
            request_context->error_tracer()->AddErrorMsg("grouped prefix match metadata read failed");
            return result.terminal_ec;
        }
    }
    if (candidate_hosts.empty() || valid_key_count == 0) {
        return EC_OK;
    }

    std::vector<int64_t> prefix_lengths(candidate_hosts.size(), 0);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(service_metrics_collector, MetaSearcherHostPrefixReduce);
    const bool reduce_ok = meta_indexer->ParallelForQuery(
        candidate_hosts.size(),
        [&full_prefix_stops,
         &state_present_words,
         state_key_word_count,
         valid_key_count,
         &prefix_lengths,
         use_eagle_pop,
         window_blocks](std::size_t begin, std::size_t end) {
            for (std::size_t host_index = begin; host_index < end; ++host_index) {
                size_t full_prefix_len =
                    std::min(valid_key_count, full_prefix_stops[host_index].load(std::memory_order_relaxed));
                if (use_eagle_pop && full_prefix_len > 0) {
                    --full_prefix_len;
                }
                if (window_blocks > 1) {
                    prefix_lengths[host_index] =
                        FindLastCompleteWindow(full_prefix_len, window_blocks, [&](size_t index) {
                            return (state_present_words[host_index * state_key_word_count + index / 64] &
                                    (std::uint64_t{1} << (index % 64))) != 0;
                        });
                    continue;
                }
                // Preserve the word-wise last-state search for Mamba and one-block SWA.
                while (full_prefix_len > 0) {
                    const size_t last_index = full_prefix_len - 1;
                    const size_t word_index = last_index / 64;
                    const unsigned used_bits = static_cast<unsigned>(last_index % 64) + 1;
                    const std::uint64_t prefix_mask = used_bits == 64 ? std::numeric_limits<std::uint64_t>::max()
                                                                      : (std::uint64_t{1} << used_bits) - 1;
                    const std::uint64_t present =
                        state_present_words[host_index * state_key_word_count + word_index] & prefix_mask;
                    if (present != 0) {
                        const size_t highest_bit = 63U - static_cast<size_t>(__builtin_clzll(present));
                        prefix_lengths[host_index] = static_cast<int64_t>(word_index * 64 + highest_bit + 1);
                        break;
                    }
                    full_prefix_len = word_index * 64;
                }
            }
        });
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(service_metrics_collector, MetaSearcherHostPrefixReduce);
    if (!reduce_ok) {
        request_context->error_tracer()->AddErrorMsg("parallel grouped host prefix reduction failed");
        return EC_ERROR;
    }
    out_matches.reserve(candidate_hosts.size());
    for (std::size_t i = 0; i < candidate_hosts.size(); ++i) {
        if (prefix_lengths[i] > 0) {
            out_matches.push_back(
                MetaSearcher::HostCacheMatch{std::move(candidate_hosts[i]), prefix_lengths[i], prefix_lengths[i]});
        }
    }
    return EC_OK;
}

} // namespace

MetaSearcher::MetaSearcher(const std::shared_ptr<MetaIndexer> &meta_indexer) : meta_indexer_(meta_indexer) {}

MetaSearcher::MetaSearcher(const std::shared_ptr<MetaIndexer> &meta_indexer,
                           CheckLocDataExistFunc check_loc_data_exist,
                           SubmitDelReqFunc submit_del_req)
    : meta_indexer_(meta_indexer)
    , check_loc_data_exist_func_(check_loc_data_exist)
    , submit_del_req_func_(submit_del_req) {}

MetaSearcher::MetaSearcher(const MetadataReplicaStore &replica, const std::string &instance_id)
    : replica_(&replica), replica_instance_(instance_id) {}

MetaSearcher::~MetaSearcher() = default;

ErrorCode MetaSearcher::ReadLocationValues(RequestContext *context,
                                           const KeyVector &keys,
                                           CompactLocationsPerKey &locations,
                                           std::vector<ErrorCode> &errors,
                                           bool prefix_only) const {
    if (!replica_) {
        errors = meta_indexer_->GetLocationValues(context, keys, locations).error_codes;
        return EC_OK;
    }
    std::string scratch;
    if (prefix_only) {
        return replica_->ReadLocations(replica_instance_, keys, locations, errors, [&](const CacheLocation &location) {
            return location.status() == CLS_SERVING && IsVisibleOnStandby(location, scratch);
        });
    }
    const auto ec = replica_->ReadLocations(replica_instance_, keys, locations, errors);
    if (ec != EC_OK) {
        return ec;
    }
    for (auto &location : locations.values) {
        if (location && !IsVisibleOnStandby(*location, scratch)) {
            location.reset();
        }
    }
    return EC_OK;
}

std::string MetaSearcher::BatchErrorCodeToStr(const std::vector<std::vector<ErrorCode>> &batch_results) {
    std::stringstream result_stream;

    result_stream << "[";
    for (size_t idx = 0; idx < batch_results.size(); idx++) {
        if (idx > 0) {
            result_stream << ", ";
        }
        result_stream << "[";
        for (size_t j = 0; j < batch_results[idx].size(); j++) {
            if (j > 0) {
                result_stream << ", ";
            }
            result_stream << batch_results[idx][j];
        }
        result_stream << "]";
    }
    result_stream << "]";

    return result_stream.str();
}

ErrorCode MetaSearcher::PrefixMatchBestLocationImpl(RequestContext *request_context,
                                                    const KeyVector &keys,
                                                    CacheLocationVector &out_locations,
                                                    SelectLocationPolicy *policy,
                                                    const std::vector<std::string> &requested_specs,
                                                    const CheckLocDataExistFunc &check_loc_data_exist,
                                                    const CheckStorageLocationsExistFunc &check_storage_locations_exist,
                                                    LocationsPerKey *out_source_candidates) const {
    out_locations.clear();
    if (out_source_candidates != nullptr) {
        out_source_candidates->clear();
        out_source_candidates->resize(keys.size());
    }

    auto *service_metrics_collector = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(service_metrics_collector, MetaSearcherIndexerGet);
    CompactLocationsPerKey locations;
    std::vector<ErrorCode> errors;
    const auto read_ec = ReadLocationValues(request_context, keys, locations, errors, /*prefix_only=*/true);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(service_metrics_collector, MetaSearcherIndexerGet);
    if (read_ec != EC_OK) {
        return read_ec;
    }

    std::size_t prefix_limit = 0;
    while (prefix_limit < keys.size() && errors[prefix_limit] == ErrorCode::EC_OK &&
           HasAnyServingLocation(locations[prefix_limit])) {
        ++prefix_limit;
    }
    out_locations.reserve(prefix_limit);
    PreclassifyDrainingCandidates(*policy, locations, prefix_limit);

    StorageLocationExistResult storage_exist_result;
    if (check_storage_locations_exist && prefix_limit > 0) {
        std::vector<const CacheLocation *> candidates;
        for (std::size_t idx = 0; idx < prefix_limit; ++idx) {
            AppendServingNonEventReportLocations(locations[idx], candidates);
        }
        if (!candidates.empty()) {
            storage_exist_result = check_storage_locations_exist(candidates);
        }
    }

    const CheckLocDataExistFunc &effective_check_loc_data_exist =
        check_loc_data_exist ? check_loc_data_exist : check_loc_data_exist_func_;
    KeyVector prune_keys;
    std::vector<std::vector<std::string>> prune_loc_ids_vec;
    std::vector<std::vector<std::string>> prune_loc_values_vec;
    CacheLocationVector scratch;
    std::size_t i = 0;
    for (; i != keys.size(); ++i) {
        if (errors[i] != ErrorCode::EC_OK) {
            KVCM_LOG_DEBUG("prefix match end because Get keys[%lu](%lu) return %d", i, keys[i], errors[i]);
            break;
        }

        const CacheLocationValueView candidates = locations[i];
        if (candidates.empty()) {
            KVCM_LOG_DEBUG("prefix match end because keys[%lu](%lu) no location", i, keys[i]);
            break;
        }
        std::vector<std::string> prune_loc_ids;
        CacheLocationConstPtr merged =
            SelectAndMergeForMatch(policy,
                                   candidates,
                                   effective_check_loc_data_exist,
                                   prune_loc_ids,
                                   requested_specs,
                                   scratch,
                                   check_storage_locations_exist ? &storage_exist_result : nullptr,
                                   out_source_candidates != nullptr ? &(*out_source_candidates)[i] : nullptr);
        if (!prune_loc_ids.empty()) {
            prune_keys.emplace_back(keys[i]);
            prune_loc_ids_vec.emplace_back(prune_loc_ids);
            prune_loc_values_vec.emplace_back(PruneExpectations(candidates, prune_loc_ids));
        }
        if (!merged->HasSpecs()) {
            // miss 即中断前缀：该 key 没有 served 结果，收集槽必须留空。
            if (out_source_candidates != nullptr) {
                (*out_source_candidates)[i].clear();
            }
            KVCM_LOG_DEBUG("prefix match end because keys[%lu] no serving location", i);
            break;
        }
        out_locations.push_back(std::move(merged));
    }

    if (!prune_keys.empty() && i < keys.size()) {
        const std::size_t tail_start = i + 1;
        if (check_storage_locations_exist && prefix_limit < keys.size()) {
            std::vector<const CacheLocation *> tail_candidates;
            for (std::size_t idx = std::max(tail_start, prefix_limit); idx < keys.size(); ++idx) {
                if (errors[idx] == ErrorCode::EC_OK && !locations[idx].empty()) {
                    AppendServingNonEventReportLocations(locations[idx], tail_candidates);
                }
            }
            if (!tail_candidates.empty()) {
                storage_exist_result.Merge(check_storage_locations_exist(tail_candidates));
            }
        }
        for (i = tail_start; i != keys.size(); ++i) {
            if (errors[i] != ErrorCode::EC_OK) {
                continue;
            }
            const CacheLocationValueView candidates = locations[i];
            if (candidates.empty()) {
                continue;
            }
            std::vector<std::string> prune_loc_ids;
            if (check_storage_locations_exist) {
                for (const CacheLocationConstPtr &loc : candidates) {
                    if (loc && loc->status() == CacheLocationStatus::CLS_SERVING &&
                        !IsEventReportStorageType(loc->type()) && storage_exist_result.IsMissing(loc.get())) {
                        prune_loc_ids.push_back(loc->id());
                    }
                }
            } else {
                const CacheLocationConstPtr suffix_loc =
                    policy->SelectForMatch(candidates, effective_check_loc_data_exist, prune_loc_ids);
                if (!suffix_loc || suffix_loc->id().empty()) {
                    KVCM_LOG_DEBUG("no serving location for suffix key[%ld]", keys[i]);
                }
            }
            if (!prune_loc_ids.empty()) {
                prune_keys.emplace_back(keys[i]);
                prune_loc_values_vec.emplace_back(PruneExpectations(candidates, prune_loc_ids));
                prune_loc_ids_vec.emplace_back(std::move(prune_loc_ids));
            }
        }
    }

    if (!prune_keys.empty() && submit_del_req_func_) {
        submit_del_req_func_(prune_keys, prune_loc_ids_vec, prune_loc_values_vec, false);
    }

    return EC_OK;
}

ErrorCode MetaSearcher::PrefixMatch(RequestContext *request_context,
                                    const KeyVector &keys,
                                    const BlockMask &input_mask,
                                    CacheLocationVector &out_locations,
                                    SelectLocationPolicy *policy,
                                    const std::vector<std::string> &requested_specs,
                                    const CheckLocDataExistFunc &check_loc_data_exist,
                                    const CheckStorageLocationsExistFunc &check_storage_locations_exist,
                                    LocationsPerKey *out_source_candidates) const {
    assert(policy != nullptr);
    SPAN_TRACER(request_context);
    const auto *mask = std::get_if<BlockMaskVector>(&input_mask);
    const bool unmasked = mask ? mask->empty() : std::get<BlockMaskOffset>(input_mask) == 0;
    if (unmasked && !keys.empty()) {
        return PrefixMatchBestLocationImpl(request_context,
                                           keys,
                                           out_locations,
                                           policy,
                                           requested_specs,
                                           check_loc_data_exist,
                                           check_storage_locations_exist,
                                           out_source_candidates);
    }

    KeyVector query_keys;
    // 被 mask 的 key 不进查询，impl 的下标因此与原始 keys 错位；旁路出参必须按
    // 原始 keys 对齐，这里同步记下「查询下标 -> 原始下标」的映射。
    std::vector<size_t> query_to_original_index;
    for (size_t i = 0; i < keys.size(); ++i) {
        if (!IsIndexInMaskRange(input_mask, i)) {
            query_keys.push_back(keys[i]);
            if (out_source_candidates != nullptr) {
                query_to_original_index.push_back(i);
            }
        }
    }
    if (out_source_candidates != nullptr) {
        out_source_candidates->clear();
        out_source_candidates->resize(keys.size());
    }

    if (query_keys.empty()) {
        KVCM_LOG_DEBUG("prefix match end because query_keys is empty");
        return EC_OK;
    }
    // TODO: need to confirm shard lock range
    // TODO: use smaller batch if many prefix missed a lot
    LocationsPerKey query_source_candidates;
    ErrorCode ec = PrefixMatchBestLocationImpl(request_context,
                                               query_keys,
                                               out_locations,
                                               policy,
                                               requested_specs,
                                               check_loc_data_exist,
                                               check_storage_locations_exist,
                                               out_source_candidates != nullptr ? &query_source_candidates : nullptr);
    if (out_source_candidates != nullptr) {
        // impl 只填命中的未 mask 前缀；散射回原始下标，其余 key 保持空 vector。
        for (size_t i = 0; i < query_source_candidates.size() && i < query_to_original_index.size(); ++i) {
            (*out_source_candidates)[query_to_original_index[i]] = std::move(query_source_candidates[i]);
        }
    }
    return ec;
}

ErrorCode MetaSearcher::BatchGetBestLocation(RequestContext *request_context,
                                             const KeyVector &keys,
                                             CacheLocationVector &out_locations,
                                             SelectLocationPolicy *policy,
                                             const std::vector<std::string> &requested_specs,
                                             const CheckLocDataExistFunc &check_loc_data_exist,
                                             const CheckStorageLocationsExistFunc &check_storage_locations_exist,
                                             LocationsPerKey *out_source_candidates) const {
    assert(policy != nullptr);
    SPAN_TRACER(request_context);
    out_locations.clear();
    out_locations.reserve(keys.size());
    if (out_source_candidates != nullptr) {
        out_source_candidates->clear();
        out_source_candidates->resize(keys.size());
    }
    ServiceMetricsCollector *service_metrics_collector =
        dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
    std::int64_t candidate_check_us = 0;
    std::int64_t select_merge_us = 0;
    CompactLocationsPerKey locations;
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(service_metrics_collector, MetaSearcherIndexerGet);
    std::vector<ErrorCode> errors;
    const auto read_ec = ReadLocationValues(request_context, keys, locations, errors);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(service_metrics_collector, MetaSearcherIndexerGet);
    if (read_ec != EC_OK) {
        return read_ec;
    }
    PreclassifyDrainingCandidates(*policy, locations, locations.size());

    StorageLocationExistResult storage_exist_result;
    if (check_storage_locations_exist) {
        const std::int64_t batch_check_begin_us = service_metrics_collector ? TimestampUtil::GetSteadyTimeUs() : 0;
        std::vector<const CacheLocation *> candidates;
        for (size_t i = 0; i < keys.size(); ++i) {
            if (errors[i] == ErrorCode::EC_NOENT) {
                continue;
            }
            if (errors[i] != ErrorCode::EC_OK) {
                break;
            }
            AppendServingNonEventReportLocations(locations[i], candidates);
        }
        if (!candidates.empty()) {
            storage_exist_result = check_storage_locations_exist(candidates);
        }
        if (service_metrics_collector) {
            candidate_check_us += TimestampUtil::GetSteadyTimeUs() - batch_check_begin_us;
        }
    }

    const CheckLocDataExistFunc &effective_check_loc_data_exist =
        check_loc_data_exist ? check_loc_data_exist : check_loc_data_exist_func_;
    KeyVector prune_keys;
    std::vector<std::vector<std::string>> prune_loc_ids_vec;
    std::vector<std::vector<std::string>> prune_loc_values_vec;
    // Misses need a position but no distinct state. Share only within this batch.
    CacheLocationConstPtr miss;
    auto append_miss = [&] {
        if (!miss) {
            miss = std::make_shared<const CacheLocation>();
        }
        out_locations.push_back(miss);
    };
    CacheLocationVector scratch;
    for (size_t i = 0; i < keys.size(); ++i) {
        if (errors[i] == ErrorCode::EC_NOENT) {
            append_miss();
            continue;
        }
        if (errors[i] != ErrorCode::EC_OK) {
            KVCM_LOG_WARN("get key failed, key[%lu](%lu), error_code: %d", i, keys[i], errors[i]);
            break;
        }

        const CacheLocationValueView candidates = locations[i];
        if (candidates.empty()) {
            append_miss();
            continue;
        }
        std::vector<std::string> prune_loc_ids;
        const std::int64_t check_begin_us = service_metrics_collector ? TimestampUtil::GetSteadyTimeUs() : 0;
        const CacheLocationValueView valid =
            FilterValidLocations(candidates,
                                 effective_check_loc_data_exist,
                                 prune_loc_ids,
                                 scratch,
                                 check_storage_locations_exist ? &storage_exist_result : nullptr);
        const std::int64_t select_begin_us = service_metrics_collector ? TimestampUtil::GetSteadyTimeUs() : 0;
        if (service_metrics_collector) {
            candidate_check_us += select_begin_us - check_begin_us;
        }
        CacheLocationConstPtr merged;
        if (!valid.empty()) {
            // 收集器在合并处按「真正参与合并的候选」填充；valid 可能借 scratch，
            // 但收集发生在 SelectAndMergeValidLocations 内部、scratch 复用之前。
            merged =
                SelectAndMergeValidLocations(policy,
                                             valid,
                                             requested_specs,
                                             out_source_candidates != nullptr ? &(*out_source_candidates)[i] : nullptr);
            if (service_metrics_collector) {
                select_merge_us += TimestampUtil::GetSteadyTimeUs() - select_begin_us;
            }
        }
        if (!prune_loc_ids.empty()) {
            prune_keys.emplace_back(keys[i]);
            prune_loc_ids_vec.emplace_back(prune_loc_ids);
            prune_loc_values_vec.emplace_back(PruneExpectations(candidates, prune_loc_ids));
        }
        if (!merged || !merged->HasSpecs()) {
            // miss：该 key 没有 served 结果，收集槽留空。
            if (out_source_candidates != nullptr) {
                (*out_source_candidates)[i].clear();
            }
            append_miss();
            continue;
        }
        out_locations.push_back(std::move(merged));
    }

    if (!prune_keys.empty() && submit_del_req_func_) {
        submit_del_req_func_(prune_keys, prune_loc_ids_vec, prune_loc_values_vec, false);
    }

    if (out_locations.size() != keys.size()) {
        return EC_ERROR;
    }
    KVCM_METRICS_COLLECTOR_SET_METRICS(
        service_metrics_collector, meta_searcher, candidate_check_time_us, candidate_check_us);
    KVCM_METRICS_COLLECTOR_SET_METRICS(service_metrics_collector, meta_searcher, select_merge_time_us, select_merge_us);
    return EC_OK;
}

ErrorCode
MetaSearcher::BatchGetBestLocationByBackend(RequestContext *request_context,
                                            const KeyVector &keys,
                                            LocationsPerKey &out_locations,
                                            SelectLocationPolicy *policy,
                                            const std::vector<BackendSelector> &selectors,
                                            const std::vector<std::string> &requested_spec_names,
                                            const BlockMask &input_mask,
                                            const CheckLocDataExistFunc &check_loc_data_exist,
                                            const CheckStorageLocationsExistFunc &check_storage_locations_exist,
                                            const std::string &audit_instance_id,
                                            LocationsPerKey *out_source_candidates) const {
    assert(policy != nullptr);
    SPAN_TRACER(request_context);
    out_locations.clear();
    out_locations.resize(keys.size());
    if (out_source_candidates != nullptr) {
        out_source_candidates->clear();
        out_source_candidates->resize(keys.size());
    }
    if (!requested_spec_names.empty() &&
        (requested_spec_names.size() != keys.size() ||
         std::any_of(requested_spec_names.begin(), requested_spec_names.end(), [](const std::string &name) {
             return name.empty();
         }))) {
        request_context->error_tracer()->AddErrorMsg(
            "requested_spec_names must be empty or contain one non-empty name per key");
        return EC_BADARGS;
    }
    const bool has_implicit_empty_mask =
        std::holds_alternative<BlockMaskVector>(input_mask) && std::get<BlockMaskVector>(input_mask).empty();
    if (!has_implicit_empty_mask && !IsBlockMaskValid(input_mask, keys.size())) {
        return EC_BADARGS;
    }

    // A masked block is already available to the caller.  Do not send it to
    // the metadata backend, but preserve the request's positional response
    // shape so callers can safely correlate each entry with the original key.
    KeyVector query_keys;
    std::vector<size_t> query_to_output_index;
    query_keys.reserve(keys.size());
    query_to_output_index.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        if (IsIndexInMaskRange(input_mask, i)) {
            continue;
        }
        query_keys.push_back(keys[i]);
        query_to_output_index.push_back(i);
    }
    if (query_keys.empty()) {
        return EC_OK;
    }
    auto *service_metrics_collector = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(service_metrics_collector, MetaSearcherIndexerGet);
    CompactLocationsPerKey locations;
    std::vector<ErrorCode> errors;
    const auto read_ec = ReadLocationValues(request_context, query_keys, locations, errors);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(service_metrics_collector, MetaSearcherIndexerGet);
    if (read_ec != EC_OK) {
        return read_ec;
    }

    // Retain the pre-prune locations only during a diagnostic experiment.
    // Once missing metadata is pruned, subsequent misses have a key but no address.
    CompactLocationsPerKey audit_locations;
    if (ReplicationAuditWanted(audit_instance_id)) {
        audit_locations = locations;
    }

    StorageLocationExistResult storage_exist_result;
    if (check_storage_locations_exist) {
        std::vector<const CacheLocation *> candidates;
        for (size_t i = 0; i < query_keys.size(); ++i) {
            const auto ec = errors[i];
            if (ec == EC_NOENT) {
                continue;
            }
            if (ec != EC_OK) {
                break;
            }
            AppendServingNonEventReportLocations(locations[i], candidates);
        }
        if (!candidates.empty()) {
            storage_exist_result = check_storage_locations_exist(candidates);
        }
    }

    SelectedStorageTypeMask selected_event_report_types{};
    for (const auto &selector : selectors) {
        if (IsEventReportStorageType(selector.backend_type)) {
            const size_t type_index = ToIndex(selector.backend_type);
            if (type_index < selected_event_report_types.size()) {
                selected_event_report_types[type_index] = true;
            }
        }
    }

    const CheckLocDataExistFunc &effective_check_loc_data_exist =
        check_loc_data_exist ? check_loc_data_exist : check_loc_data_exist_func_;
    KeyVector prune_keys;
    std::vector<std::vector<std::string>> prune_loc_ids_vec;
    std::vector<std::vector<std::string>> prune_loc_values_vec;
    size_t valid_key_count = query_keys.size();
    const StorageLocationExistResult *exist_result = check_storage_locations_exist ? &storage_exist_result : nullptr;
    for (size_t i = 0; i < query_keys.size(); ++i) {
        const ErrorCode ec = errors[i];
        if (ec != EC_OK && ec != EC_NOENT) {
            KVCM_LOG_WARN("get key failed, key[%lu](%lu), error_code: %d", i, query_keys[i], errors[i]);
            valid_key_count = i;
            break;
        }
        std::vector<std::string> prune_loc_ids;
        std::vector<std::string> prune_loc_values;
        for (size_t j = locations.offsets[i]; j < locations.offsets[i + 1]; ++j) {
            CacheLocationConstPtr &loc = locations.values[j];
            const size_t ids_before = prune_loc_ids.size();
            if (ec == EC_NOENT ||
                !IsValidMatchLocation(
                    loc, effective_check_loc_data_exist, exist_result, prune_loc_ids, &selected_event_report_types)) {
                // 快照必须在 reset 之前取：reset 之后就拿不到探测时的那份 location 了。
                if (prune_loc_ids.size() > ids_before && loc) {
                    prune_loc_values.push_back(loc->ToJsonString());
                }
                loc.reset();
            }
        }
        if (!prune_loc_ids.empty()) {
            prune_keys.emplace_back(query_keys[i]);
            prune_loc_values_vec.emplace_back(std::move(prune_loc_values));
            prune_loc_ids_vec.emplace_back(std::move(prune_loc_ids));
        }
    }

    PreclassifyDrainingCandidates(*policy, locations, valid_key_count);

    auto needs_base_hits = [](const BackendSelector &selector) {
        return selector.backend_type == DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2 &&
               (selector.strategy == LocationSelectStrategy::LSS_V6D_PREFIX ||
                selector.strategy == LocationSelectStrategy::LSS_V6D_COVERAGE);
    };
    std::vector<BackendSelector> ordered_selectors = selectors;
    std::stable_partition(ordered_selectors.begin(),
                          ordered_selectors.end(),
                          [&needs_base_hits](const BackendSelector &selector) { return !needs_base_hits(selector); });

    std::vector<bool> base_hits(query_keys.size(), false);
    CacheLocationVector scratch;
    for (const auto &selector : ordered_selectors) {
        DataStorageType target_type = selector.backend_type;

        if (needs_base_hits(selector)) {
            // --- event report cross-key selection ---
            bool is_prefix = (selector.strategy == LocationSelectStrategy::LSS_V6D_PREFIX);

            // Candidate enumeration
            std::unordered_map<size_t, std::vector<std::string>> remote_peer_candidates;
            using PeerLocations = std::unordered_map<size_t, CacheLocationConstPtr>;
            std::unordered_map<std::string, PeerLocations> locations_by_peer;

            for (size_t i = 0; i < valid_key_count; ++i) {
                const std::string_view requested_spec_name =
                    requested_spec_names.empty() ? std::string_view{} : requested_spec_names[query_to_output_index[i]];
                std::vector<std::string> vineyard_addrs;

                for (const CacheLocationConstPtr &loc : locations[i]) {
                    if (!loc || loc->type() != target_type) {
                        continue;
                    }
                    if (!MatchesRequestedSpec(*loc, requested_spec_name)) {
                        continue;
                    }
                    std::string addr = ExtractPeerAddrFromLocation(*loc, requested_spec_name);
                    if (addr.empty()) {
                        continue;
                    }
                    if (locations_by_peer[addr].try_emplace(i, loc).second) {
                        vineyard_addrs.push_back(std::move(addr));
                    }
                }

                if (is_prefix && !base_hits[i] && vineyard_addrs.empty()) {
                    break;
                }
                if (vineyard_addrs.empty()) {
                    continue;
                }

                remote_peer_candidates[i] = std::move(vineyard_addrs);
            }

            // Select best peer
            V6DPeerSelection selection;
            if (is_prefix) {
                selection = SelectV6DByCombinedPrefix(base_hits, remote_peer_candidates);
            } else {
                selection = SelectV6DByIncrementalCoverage(base_hits, remote_peer_candidates);
            }

            // Populate results for covered keys
            const std::unordered_map<std::string, PeerLocations>::const_iterator peer =
                locations_by_peer.find(selection.peer_addr);
            if (peer != locations_by_peer.end()) {
                for (size_t idx : selection.covered_indices) {
                    const PeerLocations::const_iterator loc_it = peer->second.find(idx);
                    if (loc_it == peer->second.end()) {
                        continue;
                    }
                    out_locations[query_to_output_index[idx]].push_back(loc_it->second);
                    if (out_source_candidates != nullptr) {
                        // 事件上报分支直接服务真实 location（不合并），同样计入收集器。
                        (*out_source_candidates)[query_to_output_index[idx]].push_back(loc_it->second);
                    }
                }
            }

        } else {
            // --- Per-key selection that does not depend on base hits ---
            for (size_t i = 0; i < valid_key_count; ++i) {
                const std::string_view requested_spec_name =
                    requested_spec_names.empty() ? std::string_view{} : requested_spec_names[query_to_output_index[i]];
                // 收集器只装本 selector 真正合并的候选；miss 时 merge_sources 为空。
                CacheLocationVector merge_sources;
                CacheLocationConstPtr merged =
                    SelectBackendLocation(locations[i],
                                          target_type,
                                          requested_spec_name,
                                          policy,
                                          scratch,
                                          out_source_candidates != nullptr ? &merge_sources : nullptr);
                if (!merged) {
                    continue;
                }
                out_locations[query_to_output_index[i]].push_back(std::move(merged));
                if (out_source_candidates != nullptr) {
                    // 多个 selector 可为同一 key 各贡献一份合并结果，收集器按贡献累加。
                    CacheLocationVector &dst = (*out_source_candidates)[query_to_output_index[i]];
                    dst.insert(dst.end(), merge_sources.begin(), merge_sources.end());
                }
                base_hits[i] = true;
            }
        }
    }

    if (ReplicationAuditWanted(audit_instance_id)) {
        for (size_t i = 0; i < valid_key_count; ++i) {
            const auto &selected = out_locations[query_to_output_index[i]];
            bool has_unavailable = false;
            for (const auto &loc : audit_locations[i]) {
                has_unavailable |=
                    loc && (storage_exist_result.IsMissing(loc.get()) || storage_exist_result.IsUnknown(loc.get()));
            }
            if (!selected.empty() && !has_unavailable) {
                continue; // Ordinary successful reads do not need verbose logs.
            }
            LogReplicationAudit(
                "lookup_result",
                audit_instance_id,
                query_keys[i],
                request_context->trace_id(),
                [&](ReplicationAuditWriter &writer) {
                    AuditString(writer, "result", selected.empty() ? "miss" : "hit_with_unavailable_location");
                    AuditString(writer, "metadata_result", errors[i] == EC_NOENT ? "no_entry" : "ok");
                    AuditString(writer,
                                "requested_spec",
                                requested_spec_names.empty() ? "" : requested_spec_names[query_to_output_index[i]]);
                    writer.Key("candidates");
                    writer.StartArray();
                    for (const auto &loc : audit_locations[i]) {
                        if (!loc) {
                            continue;
                        }
                        writer.StartObject();
                        AuditString(writer, "location_id", loc->id());
                        writer.Key("location_status");
                        writer.Int(static_cast<int>(loc->status()));
                        const bool ordinary_serving =
                            loc->status() == CLS_SERVING && !IsEventReportStorageType(loc->type());
                        AuditString(writer,
                                    "storage_probe",
                                    !ordinary_serving || !check_storage_locations_exist ? "not_probed"
                                    : storage_exist_result.IsMissing(loc.get())         ? "missing"
                                    : storage_exist_result.IsUnknown(loc.get())         ? "unknown"
                                                                                        : "might_exist");
                        AuditSpecs(writer, "specs", *loc);
                        writer.Key("confirmed_missing_uris");
                        writer.StartArray();
                        const auto missing = storage_exist_result.audit_missing_uris.find(loc.get());
                        if (missing != storage_exist_result.audit_missing_uris.end()) {
                            for (const auto &uri : missing->second) {
                                writer.StartObject();
                                AuditUri(writer, StandardUri(uri));
                                writer.EndObject();
                            }
                        }
                        writer.EndArray();
                        writer.EndObject();
                    }
                    writer.EndArray();
                    writer.Key("selected");
                    writer.StartArray();
                    for (const auto &loc : selected) {
                        writer.StartObject();
                        AuditString(writer, "location_id", loc->id());
                        AuditSpecs(writer, "specs", *loc);
                        writer.EndObject();
                    }
                    writer.EndArray();
                });
        }
    }

    if (!prune_keys.empty() && submit_del_req_func_) {
        submit_del_req_func_(prune_keys, prune_loc_ids_vec, prune_loc_values_vec, false);
    }

    return valid_key_count == query_keys.size() ? EC_OK : EC_ERROR;
}

ErrorCode MetaSearcher::ReverseRollSlideWindowMatch(RequestContext *request_context,
                                                    const KeyVector &keys,
                                                    int32_t sw_size,
                                                    CacheLocationVector &out_locations,
                                                    SelectLocationPolicy *policy,
                                                    const std::vector<std::string> &requested_specs,
                                                    const CheckLocDataExistFunc &check_loc_data_exist,
                                                    const CheckStorageLocationsExistFunc &check_storage_locations_exist,
                                                    LocationsPerKey *out_source_candidates) const {
    assert(policy != nullptr);
    SPAN_TRACER(request_context);
    assert(keys.size() >= sw_size);
    assert(sw_size > 0);
    // TODO: error handle
    out_locations.clear();
    out_locations.reserve(keys.size());
    for (size_t idx = 0; idx < keys.size(); ++idx) {
        out_locations.push_back(std::make_shared<CacheLocation>());
    }
    if (out_source_candidates != nullptr) {
        out_source_candidates->clear();
        out_source_candidates->resize(keys.size());
    }
    auto *service_metrics_collector = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(service_metrics_collector, MetaSearcherIndexerGet);
    CompactLocationsPerKey locations;
    std::vector<ErrorCode> errors;
    const auto read_ec = ReadLocationValues(request_context, keys, locations, errors);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(service_metrics_collector, MetaSearcherIndexerGet);
    if (read_ec != EC_OK) {
        return read_ec;
    }
    PreclassifyDrainingCandidates(*policy, locations, locations.size());

    StorageLocationExistResult storage_exist_result;
    std::vector<bool> key_storage_checked;
    if (check_storage_locations_exist) {
        key_storage_checked.assign(keys.size(), false);
    }

    const CheckLocDataExistFunc &effective_check_loc_data_exist =
        check_loc_data_exist ? check_loc_data_exist : check_loc_data_exist_func_;
    bool is_match = false;
    CacheLocationVector temp_sw_locations;
    temp_sw_locations.reserve(sw_size);
    // 与 temp_sw_locations 同步攒当前窗口的真实候选；窗口失败即整体作废，
    // 只有命中窗口才落到出参，因此未命中的 key 保持空 vector。
    LocationsPerKey temp_sw_candidates;
    if (out_source_candidates != nullptr) {
        temp_sw_candidates.resize(sw_size);
    }
    KeyVector prune_keys;
    std::vector<std::vector<std::string>> prune_loc_ids_vec;
    std::vector<std::vector<std::string>> prune_loc_values_vec;
    CacheLocationVector scratch;
    for (int base = keys.size() - sw_size; base >= 0;) {
        for (int offset = 0; offset < sw_size; ++offset) {
            const size_t idx = static_cast<size_t>(base + offset);
            if (errors[idx] != ErrorCode::EC_OK ||
                (check_storage_locations_exist && !HasAnyServingLocation(locations[idx]))) {
                base -= sw_size - offset;
                is_match = false;
                break;
            }
            is_match = true;
        }
        if (!is_match) {
            continue;
        }
        if (check_storage_locations_exist) {
            // Batch-check only the current candidate window so a tail hit avoids
            // probing unvisited prefix keys while still checking each key at most once.
            std::vector<const CacheLocation *> window_candidates;
            for (int offset = 0; offset < sw_size; ++offset) {
                const size_t idx = static_cast<size_t>(base + offset);
                if (!key_storage_checked[idx]) {
                    key_storage_checked[idx] = true;
                    AppendServingNonEventReportLocations(locations[idx], window_candidates);
                }
            }
            if (!window_candidates.empty()) {
                storage_exist_result.Merge(check_storage_locations_exist(window_candidates));
            }
        }
        for (size_t offset = 0; offset < sw_size; ++offset) {
            const CacheLocationValueView candidates = locations[base + offset];
            if (candidates.empty()) {
                temp_sw_locations.clear();
                base -= sw_size - offset;
                is_match = false;
                break;
            }
            std::vector<std::string> prune_loc_ids;
            CacheLocationConstPtr merged =
                SelectAndMergeForMatch(policy,
                                       candidates,
                                       effective_check_loc_data_exist,
                                       prune_loc_ids,
                                       requested_specs,
                                       scratch,
                                       check_storage_locations_exist ? &storage_exist_result : nullptr,
                                       out_source_candidates != nullptr ? &temp_sw_candidates[offset] : nullptr);
            if (!prune_loc_ids.empty()) {
                prune_keys.emplace_back(keys[base + offset]);
                prune_loc_ids_vec.emplace_back(prune_loc_ids);
                prune_loc_values_vec.emplace_back(PruneExpectations(candidates, prune_loc_ids));
            }
            if (!merged || !merged->HasSpecs()) {
                temp_sw_locations.clear();
                base -= sw_size - offset;
                is_match = false;
                break;
            }
            temp_sw_locations.push_back(std::move(merged));
        }
        if (is_match) {
            std::move(temp_sw_locations.begin(), temp_sw_locations.end(), out_locations.begin() + base);
            if (out_source_candidates != nullptr) {
                // 命中窗口的每个 offset 本轮都已重新赋值，直接覆盖到对齐 keys 的下标。
                for (size_t offset = 0; offset < static_cast<size_t>(sw_size); ++offset) {
                    (*out_source_candidates)[base + offset] = std::move(temp_sw_candidates[offset]);
                }
            }
            break;
        }
    }

    if (!prune_keys.empty() && submit_del_req_func_) {
        submit_del_req_func_(prune_keys, prune_loc_ids_vec, prune_loc_values_vec, false);
    }

    return EC_OK;
}

ErrorCode MetaSearcher::PrefixMatchByHost(RequestContext *request_context,
                                          const KeyVector &keys,
                                          bool use_eagle_pop,
                                          const std::vector<std::string> &medium_filter,
                                          std::vector<HostCacheMatch> &out_matches,
                                          const HostCacheQueryCallbacks *callbacks,
                                          size_t top_k_host_count,
                                          const std::vector<DataStorageType> &backend_types,
                                          SelectLocationPolicy *policy) const {
    SPAN_TRACER(request_context);
    out_matches.clear();
    if (keys.empty()) {
        return EC_OK;
    }
    if (top_k_host_count == 0 || backend_types.empty()) {
        return PrefixMatchByHostLocalOnly(meta_indexer_.get(),
                                          check_loc_data_exist_func_,
                                          request_context,
                                          keys,
                                          use_eagle_pop,
                                          medium_filter,
                                          out_matches,
                                          callbacks);
    }

    return PrefixMatchByHostWithRemote(meta_indexer_.get(),
                                       check_loc_data_exist_func_,
                                       request_context,
                                       keys,
                                       use_eagle_pop,
                                       medium_filter,
                                       {},
                                       {},
                                       out_matches,
                                       callbacks,
                                       top_k_host_count,
                                       backend_types,
                                       policy);
}

ErrorCode MetaSearcher::PrefixMatchWithMambaByHost(RequestContext *request_context,
                                                   const KeyVector &keys,
                                                   bool use_eagle_pop,
                                                   const std::vector<std::string> &medium_filter,
                                                   const std::vector<LocationSpecGroup> &location_spec_groups,
                                                   std::vector<HostCacheMatch> &out_matches,
                                                   const HostCacheQueryCallbacks *callbacks,
                                                   size_t top_k_host_count,
                                                   const std::vector<DataStorageType> &backend_types,
                                                   SelectLocationPolicy *policy,
                                                   bool cross_node_tp) const {
    return PrefixMatchWithGroupsByHost(request_context,
                                       keys,
                                       use_eagle_pop,
                                       medium_filter,
                                       location_spec_groups,
                                       out_matches,
                                       callbacks,
                                       top_k_host_count,
                                       backend_types,
                                       policy,
                                       'L',
                                       1,
                                       cross_node_tp);
}

ErrorCode MetaSearcher::PrefixMatchWithSwaByHost(RequestContext *request_context,
                                                 const KeyVector &keys,
                                                 size_t window_blocks,
                                                 bool use_eagle_pop,
                                                 const std::vector<std::string> &medium_filter,
                                                 const std::vector<LocationSpecGroup> &location_spec_groups,
                                                 std::vector<HostCacheMatch> &out_matches,
                                                 const HostCacheQueryCallbacks *callbacks,
                                                 size_t top_k_host_count,
                                                 const std::vector<DataStorageType> &backend_types,
                                                 SelectLocationPolicy *policy) const {
    return PrefixMatchWithGroupsByHost(request_context,
                                       keys,
                                       use_eagle_pop,
                                       medium_filter,
                                       location_spec_groups,
                                       out_matches,
                                       callbacks,
                                       top_k_host_count,
                                       backend_types,
                                       policy,
                                       'W',
                                       window_blocks);
}

ErrorCode MetaSearcher::PrefixMatchWithGroupsByHost(RequestContext *request_context,
                                                    const KeyVector &keys,
                                                    bool use_eagle_pop,
                                                    const std::vector<std::string> &medium_filter,
                                                    const std::vector<LocationSpecGroup> &location_spec_groups,
                                                    std::vector<HostCacheMatch> &out_matches,
                                                    const HostCacheQueryCallbacks *callbacks,
                                                    size_t top_k_host_count,
                                                    const std::vector<DataStorageType> &backend_types,
                                                    SelectLocationPolicy *policy,
                                                    char state_category,
                                                    size_t window_blocks,
                                                    bool cross_node_tp) const {
    SPAN_TRACER(request_context);
    out_matches.clear();
    if (keys.empty()) {
        return EC_OK;
    }

    std::vector<const LocationSpecGroup *> full_groups;
    std::vector<const LocationSpecGroup *> state_groups;
    auto ec = ClassifySpecGroups(
        request_context, location_spec_groups, state_category, cross_node_tp, full_groups, state_groups);
    if (ec != EC_OK) {
        return ec;
    }
    if (top_k_host_count == 0 || backend_types.empty()) {
        return PrefixMatchWithGroupsByHostLocalOnly(meta_indexer_.get(),
                                                    check_loc_data_exist_func_,
                                                    request_context,
                                                    keys,
                                                    use_eagle_pop,
                                                    medium_filter,
                                                    full_groups,
                                                    state_groups,
                                                    out_matches,
                                                    callbacks,
                                                    window_blocks,
                                                    cross_node_tp);
    }
    return PrefixMatchByHostWithRemote(meta_indexer_.get(),
                                       check_loc_data_exist_func_,
                                       request_context,
                                       keys,
                                       use_eagle_pop,
                                       medium_filter,
                                       full_groups,
                                       state_groups,
                                       out_matches,
                                       callbacks,
                                       top_k_host_count,
                                       backend_types,
                                       policy,
                                       window_blocks,
                                       cross_node_tp);
}

ErrorCode MetaSearcher::BatchGetLocation(RequestContext *request_context,
                                         const KeyVector &keys,
                                         const BlockMask &input_mask,
                                         std::vector<CacheLocationMap> &out_location_maps) {
    out_location_maps.clear();

    KeyVector query_keys;
    for (size_t idx = 0; idx < keys.size(); idx++) {
        if (IsIndexInMaskRange(input_mask, idx)) {
            continue;
        }
        query_keys.push_back(keys[idx]);
    }
    if (query_keys.empty()) {
        return EC_OK;
    }

    if (replica_) {
        CompactLocationsPerKey locations;
        std::vector<ErrorCode> errors;
        const auto ec = ReadLocationValues(request_context, query_keys, locations, errors);
        if (ec != EC_OK) {
            return ec;
        }
        out_location_maps.resize(query_keys.size());
        for (size_t i = 0; i < query_keys.size(); ++i) {
            for (const auto &location : locations[i]) {
                if (location) {
                    out_location_maps[i].emplace(location->id(), location);
                }
            }
        }
        return EC_OK;
    }
    auto *service_metrics_collector = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(service_metrics_collector, MetaSearcherIndexerGet);
    auto result = meta_indexer_->GetLocations(request_context, query_keys, out_location_maps);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(service_metrics_collector, MetaSearcherIndexerGet);
    for (size_t idx = 0; idx < query_keys.size(); idx++) {
        if (result.error_codes[idx] != ErrorCode::EC_OK && result.error_codes[idx] != ErrorCode::EC_NOENT) {
            KVCM_LOG_WARN(
                "get key failed, key[%lu](%lu), error_code: %d", idx, query_keys[idx], result.error_codes[idx]);
        }
    }
    return EC_OK;
}

ErrorCode MetaSearcher::BatchGetRawMeta(RequestContext *request_context,
                                        const KeyVector &keys,
                                        CacheLocationMapVector &out_location_maps,
                                        PropertyMapVector &out_properties,
                                        std::vector<ErrorCode> &out_error_codes) {
    out_location_maps.clear();
    out_properties.clear();
    out_error_codes.clear();

    if (keys.empty()) {
        return EC_OK;
    }

    auto *service_metrics_collector = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(service_metrics_collector, MetaSearcherIndexerGet);
    auto result = meta_indexer_->Get(request_context, keys, out_location_maps, out_properties);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(service_metrics_collector, MetaSearcherIndexerGet);
    out_error_codes = std::move(result.error_codes);
    for (size_t idx = 0; idx < keys.size() && idx < out_error_codes.size(); idx++) {
        if (out_error_codes[idx] != ErrorCode::EC_OK && out_error_codes[idx] != ErrorCode::EC_NOENT) {
            KVCM_LOG_WARN("get raw meta failed, key[%lu](%lu), error_code: %d", idx, keys[idx], out_error_codes[idx]);
        }
    }
    return EC_OK;
}

ErrorCode MetaSearcher::BatchAddLocation(RequestContext *request_context,
                                         const KeyVector &keys,
                                         const CacheLocationVector &locations,
                                         std::vector<AddLocationResult> &out_results,
                                         const LocationIdVector &metadata_source_ids,
                                         bool reserve_part_checksum) {
    out_results.assign(keys.size(), AddLocationResult{});
    if (keys.size() != locations.size() ||
        (!metadata_source_ids.empty() && metadata_source_ids.size() != keys.size())) {
        for (auto &result : out_results) {
            result.ec = EC_BADARGS;
        }
        return EC_BADARGS;
    }
    std::vector<std::pair<DataStorageType, std::uint64_t>> loc_sz(keys.size());

    const int64_t batch_create_time = TimestampUtil::GetCurrentTimeUs();
    auto modifier = [&locations, &out_results, &keys, &loc_sz, batch_create_time, reserve_part_checksum](
                        const LocationIdVector &existing_location_ids,
                        ErrorCode get_ec,
                        size_t index,
                        PropertyMap &upsert_property_map,
                        CacheLocationMap &out_new_locations,
                        const CacheLocation *metadata_source = nullptr) -> ModifierResult {
        if (get_ec != ErrorCode::EC_OK && get_ec != ErrorCode::EC_NOENT) {
            KVCM_LOG_WARN("load location failed, key[%lu](%lu) return %d", index, keys[index], get_ec);
            return {ModifierAction::MA_FAIL, get_ec};
        }

        // first time this block_key is created: record prev_key
        if (get_ec == EC_NOENT) {
            std::string prev_key = index > 0 ? std::to_string(keys[index - 1]) : std::string();
            upsert_property_map[PROPERTY_PREV_BLOCK_KEY] = prev_key;
        }

        // generate a unique location_id that does not collide with existing ones
        const std::unordered_set<std::string> existing_id_set(existing_location_ids.begin(),
                                                              existing_location_ids.end());
        std::string location_id;
        do {
            location_id = StringUtil::GenerateRandomString(8);
        } while (existing_id_set.count(location_id) > 0);

        // build the new CacheLocation with status = CLS_WRITING
        auto new_loc = std::make_shared<CacheLocation>(*locations[index]);
        if (metadata_source) {
            new_loc->set_cache_key_meta(metadata_source->cache_key_meta());
            new_loc->set_allocation_session_id(metadata_source->allocation_session_id());
        }
        new_loc->set_id(location_id);
        new_loc->set_status(CLS_WRITING);
        if (reserve_part_checksum && new_loc->SpecCount() == 1) {
            new_loc->ReservePartChecksum();
        }
        new_loc->set_create_time(batch_create_time);
        out_new_locations[location_id] = std::move(new_loc);

        // compute storage size for usage tracking
        const std::uint64_t sz = GetLocationSpecsSize(*locations[index]);
        loc_sz[index] = std::make_pair(locations[index]->type(), sz);

        out_results[index].location_id = std::move(location_id);
        return {ModifierAction::MA_OK, ErrorCode::EC_OK};
    };

    auto *service_metrics_collector = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(service_metrics_collector, MetaSearcherIndexerReadModifyWriteBlock);
    auto result =
        metadata_source_ids.empty()
            ? meta_indexer_->ReadModifyWriteBlock(request_context, keys, modifier)
            : meta_indexer_->ReadModifyWriteAllLocations(
                  request_context,
                  keys,
                  [&](const CacheLocationMap &existing,
                      ErrorCode ec,
                      size_t index,
                      PropertyMap &properties,
                      CacheLocationMap &replacements) -> ModifierResult {
                      if (ec != EC_OK) {
                          return {MA_FAIL, ec};
                      }
                      const auto source = existing.find(metadata_source_ids[index]);
                      if (source == existing.end() || !source->second || source->second->status() != CLS_SERVING) {
                          return {MA_FAIL, EC_NOENT};
                      }
                      LocationIdVector ids;
                      ids.reserve(existing.size());
                      for (const auto &[id, location] : existing) {
                          ids.push_back(id);
                      }
                      // Admission and metadata inheritance share the shard fence
                      // with UpdateCacheKeyMeta. Never replay the migration's old
                      // source metadata snapshot after a completed update.
                      return modifier(ids, ec, index, properties, replacements, source->second.get());
                  });
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(service_metrics_collector, MetaSearcherIndexerReadModifyWriteBlock);

    ErrorCode aggregate_ec = result.ec;
    if (result.error_codes.size() != keys.size()) {
        KVCM_LOG_ERROR(
            "BatchAddLocation result size mismatch, expect: %lu, actual: %lu", keys.size(), result.error_codes.size());
        for (auto &add_result : out_results) {
            add_result.ec = ErrorCode::EC_MISMATCH;
        }
        aggregate_ec = ErrorCode::EC_MISMATCH;
    } else {
        for (std::size_t i = 0; i < keys.size(); ++i) {
            out_results[i].ec = result.error_codes[i];
            if (out_results[i].ec == ErrorCode::EC_OK && out_results[i].location_id.empty()) {
                KVCM_LOG_ERROR("BatchAddLocation returned EC_OK with empty location id, key[%lu](%lu)", i, keys[i]);
                out_results[i].ec = ErrorCode::EC_MISMATCH;
                aggregate_ec = ErrorCode::EC_MISMATCH;
            }
        }
    }

    // update the usage of each storage type
    for (std::size_t i = 0; i < keys.size(); i++) {
        if (out_results[i].ec == ErrorCode::EC_OK) {
            meta_indexer_->AddStorageUsageByType(loc_sz[i].first, loc_sz[i].second);
        }
    }

    if (aggregate_ec != ErrorCode::EC_OK) {
        std::vector<ErrorCode> per_key_ec;
        per_key_ec.reserve(out_results.size());
        for (const auto &add_result : out_results) {
            per_key_ec.push_back(add_result.ec);
        }
        LogErrorCodes("meta_indexer_->ReadModifyWriteBlock", per_key_ec, keys);
    }
    return aggregate_ec;
}

ErrorCode MetaSearcher::BatchAdoptReplicaSpecs(RequestContext *request_context,
                                               const KeyVector &keys,
                                               const std::vector<AdoptReplicaTask> &tasks,
                                               std::vector<AdoptReplicaResult> &out_results) {
    out_results.assign(keys.size(), AdoptReplicaResult{});
    if (keys.size() != tasks.size()) {
        for (auto &result : out_results) {
            result.ec = ErrorCode::EC_BADARGS;
        }
        return ErrorCode::EC_BADARGS;
    }
    // 两行同 key、同一次 targeted RMW：本地后端在一次 MergeLocations 内、Redis 在一次
    // 携带该 key 全部 field 的 HSET 内落地，因此不存在「一行已写、另一行未写」的持久态。
    LocationIdsPerKey location_ids(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        location_ids[i] = {tasks[i].src_location_id, tasks[i].dst_location_id};
    }

    auto modifier = [&](const std::vector<ErrorCode> &get_ecs,
                        const LocationIdVector &loc_ids,
                        size_t key_index,
                        CacheLocationVector &locs,
                        PropertyMap &upsert_property_map) -> LocationModifierResult {
        (void)loc_ids;
        (void)upsert_property_map;
        const auto fail = [](ErrorCode ec) -> LocationModifierResult { return {MA_FAIL, {ec, ec}}; };
        const auto &task = tasks[key_index];
        if (task.dst_location_id.empty() || task.src_location_id.empty()) {
            return fail(ErrorCode::EC_BADARGS);
        }
        if (get_ecs.size() != 2 || locs.size() != 2 || !locs[0] || get_ecs[0] != ErrorCode::EC_OK) {
            return fail(ErrorCode::EC_NOENT);
        }
        const CacheLocation &source = *locs[0];
        if (source.status() != CLS_SERVING || source.create_time() != task.src_create_time) {
            return fail(ErrorCode::EC_MISMATCH);
        }
        out_results[key_index].source_spec_count = source.SpecCount();
        // 只有 EC_NOENT 才意味着目标行确实不存在。其他非 OK 读取码是硬错误，
        // 绝不能当成「已退休」而报成功——那会让一次从未发生的复制被记为成功。
        if (get_ecs[1] != ErrorCode::EC_OK) {
            if (get_ecs[1] != ErrorCode::EC_NOENT) {
                return fail(get_ecs[1]);
            }
            // 目标行已不在：必须正面证明交换确已落地，即每个被搬名字都存在于源上、且已不再
            // 持有旧地址。仅凭目标缺失推断采纳是错的：目标也可能从未建成或已被回滚删除。
            // 名字不在源上同样不能算已采纳——无从证明它被搬过，而且源此时不覆盖整个 block。
            std::vector<LocationSpec> idempotent_evidence;
            idempotent_evidence.reserve(task.moved_specs.size());
            for (const auto &moved : task.moved_specs) {
                size_t src_at = SIZE_MAX;
                for (size_t i = 0; i < source.SpecCount(); ++i) {
                    if (source.SpecNameId(i) != moved.name_id()) {
                        continue;
                    }
                    if (src_at != SIZE_MAX) {
                        return fail(ErrorCode::EC_MISMATCH); // 源上重名，身份不唯一
                    }
                    src_at = i;
                }
                if (src_at == SIZE_MAX || source.SpecUriString(src_at) == moved.uri()) {
                    return fail(ErrorCode::EC_NOENT);
                }
                idempotent_evidence.push_back(source.CopyLocationSpec(src_at));
            }
            out_results[key_index].already_adopted = true;
            out_results[key_index].adopted_specs = std::move(idempotent_evidence);
            return {MA_SKIP, {ErrorCode::EC_OK, ErrorCode::EC_OK}};
        }
        if (!locs[1]) {
            return fail(ErrorCode::EC_MISMATCH);
        }
        const CacheLocation &target = *locs[1];
        // WRITING = 尚未交换；DELETING = 交换已落地、tombstone 待退休。两者都可继续。
        if (target.status() != CLS_WRITING && target.status() != CLS_DELETING) {
            return fail(ErrorCode::EC_MISMATCH);
        }
        if (task.force_swap) {
            // 收敛写入：不分类，按证据写出交换后的一对行。对已交换的一侧幂等，
            // 对未交换的一侧完成收敛。源的分片个数与顺序保持不变。
            if (task.replacement_specs.empty() || task.replacement_specs.size() != task.moved_specs.size() ||
                task.moved_specs.empty() || target.SpecCount() != task.moved_specs.size()) {
                return fail(ErrorCode::EC_BADARGS);
            }
            // 跳过分类不等于跳过校验。两行必须整体处于交换前或交换后的形状之一：
            //   交换前 —— 目标 WRITING 持新地址、源持旧地址；
            //   交换后 —— 目标 DELETING 持被放弃的旧地址、源持新地址。
            // 并发 trim 或整 key 删除把仍持新地址的目标翻成 DELETING，以及源已被合法写入
            // 更新到第三个地址，都落在两种形状之外，一律拒绝：绝不从被他人改写的行采纳，
            // 也绝不把更新的合法写入覆盖回证据里的地址。
            bool force_all_pre = true;
            bool force_all_post = true;
            for (const auto &moved : task.moved_specs) {
                const auto replacement =
                    std::find_if(task.replacement_specs.begin(),
                                 task.replacement_specs.end(),
                                 [&moved](const LocationSpec &spec) { return spec.name_id() == moved.name_id(); });
                if (replacement == task.replacement_specs.end()) {
                    return fail(ErrorCode::EC_MISMATCH);
                }
                size_t src_at = SIZE_MAX;
                size_t dst_at = SIZE_MAX;
                for (size_t i = 0; i < source.SpecCount(); ++i) {
                    if (source.SpecNameId(i) == moved.name_id()) {
                        if (src_at != SIZE_MAX) {
                            return fail(ErrorCode::EC_MISMATCH);
                        }
                        src_at = i;
                    }
                }
                for (size_t d = 0; d < target.SpecCount(); ++d) {
                    if (target.SpecNameId(d) == moved.name_id()) {
                        if (dst_at != SIZE_MAX) {
                            return fail(ErrorCode::EC_MISMATCH);
                        }
                        dst_at = d;
                    }
                }
                if (src_at == SIZE_MAX || dst_at == SIZE_MAX) {
                    return fail(ErrorCode::EC_MISMATCH);
                }
                const std::string src_uri = source.SpecUriString(src_at);
                const std::string dst_uri = target.SpecUriString(dst_at);
                const bool pre =
                    target.status() == CLS_WRITING && src_uri == moved.uri() && dst_uri == replacement->uri();
                const bool post =
                    target.status() == CLS_DELETING && src_uri == replacement->uri() && dst_uri == moved.uri();
                if (!pre && !post) {
                    return fail(ErrorCode::EC_MISMATCH);
                }
                if (pre) {
                    // 交换必须用量中性。本分支原样沿用两侧的 validated 总量，因此必须自行
                    // 校验同名分片字节数相等，不能依赖证据曾经通过过普通路径的校验。
                    std::string force_scratch;
                    std::uint64_t src_size = 0;
                    std::uint64_t dst_size = 0;
                    if (!source.TryGetSpecSize(src_at, src_size)) {
                        src_size = 0;
                        StandardUri::ExtractValidParamAs<std::uint64_t>(
                            source.SpecUriView(src_at, force_scratch), "size", src_size);
                    }
                    if (!target.TryGetSpecSize(dst_at, dst_size)) {
                        dst_size = 0;
                        StandardUri::ExtractValidParamAs<std::uint64_t>(
                            target.SpecUriView(dst_at, force_scratch), "size", dst_size);
                    }
                    if (src_size == 0 || src_size != dst_size) {
                        return fail(ErrorCode::EC_MISMATCH);
                    }
                }
                force_all_pre &= pre;
                force_all_post &= post;
            }
            if (!force_all_pre && !force_all_post) {
                return fail(ErrorCode::EC_MISMATCH); // 混合形状说明有并发写入
            }
            std::uint64_t force_source_total = 0;
            const bool force_source_validated = source.GetValidatedTotalSize(force_source_total);
            std::vector<LocationSpec> forced_specs;
            forced_specs.reserve(source.SpecCount());
            std::vector<LocationSpec> forced_adopted;
            for (size_t i = 0; i < source.SpecCount(); ++i) {
                const std::uint32_t name_id = source.SpecNameId(i);
                const auto it = std::find_if(task.replacement_specs.begin(),
                                             task.replacement_specs.end(),
                                             [name_id](const LocationSpec &spec) { return spec.name_id() == name_id; });
                if (it == task.replacement_specs.end()) {
                    forced_specs.push_back(source.CopyLocationSpec(i));
                    continue;
                }
                forced_adopted.push_back(*it);
                forced_specs.push_back(*it);
            }
            if (forced_adopted.size() != task.replacement_specs.size()) {
                return fail(ErrorCode::EC_MISMATCH);
            }
            auto forced_source = std::make_shared<CacheLocation>(source.CloneMetadataWithoutSpecs());
            forced_source->set_location_specs(std::move(forced_specs));
            forced_source->set_spec_size(forced_source->SpecCount());
            if (force_source_validated) {
                forced_source->set_validated_total_size(force_source_total);
            }
            std::uint64_t force_target_total = 0;
            const bool force_target_validated = target.GetValidatedTotalSize(force_target_total);
            auto forced_tombstone = std::make_shared<CacheLocation>(target.CloneMetadataWithoutSpecs());
            forced_tombstone->set_location_specs(std::vector<LocationSpec>(task.moved_specs));
            forced_tombstone->set_spec_size(forced_tombstone->SpecCount());
            if (force_target_validated) {
                forced_tombstone->set_validated_total_size(force_target_total);
            }
            forced_tombstone->set_status(CLS_DELETING);
            locs[0] = std::move(forced_source);
            locs[1] = std::move(forced_tombstone);
            out_results[key_index].rewritten_spec_count = forced_adopted.size();
            out_results[key_index].adopted_specs = std::move(forced_adopted);
            out_results[key_index].modifier_applied = true;
            out_results[key_index].tombstone_bytes = GetLocationSpecsSize(target);
            return {MA_OK, {ErrorCode::EC_OK, ErrorCode::EC_OK}};
        }
        if (task.moved_specs.empty() || target.SpecCount() != task.moved_specs.size()) {
            return fail(ErrorCode::EC_BADARGS);
        }

        // 按 name_id 定位，不能用下标：dst_specs 按 create_groups（以 size 为键的
        // unordered_map）迭代序追加，与源的分片顺序无关。
        const size_t moved_count = task.moved_specs.size();
        std::vector<size_t> src_index(moved_count, SIZE_MAX);
        std::vector<size_t> dst_index(moved_count, SIZE_MAX);
        for (size_t m = 0; m < moved_count; ++m) {
            const std::uint32_t name_id = task.moved_specs[m].name_id();
            for (size_t i = 0; i < source.SpecCount(); ++i) {
                if (source.SpecNameId(i) == name_id) {
                    if (src_index[m] != SIZE_MAX) {
                        return fail(ErrorCode::EC_MISMATCH); // 源上重名，身份不唯一
                    }
                    src_index[m] = i;
                }
            }
            for (size_t d = 0; d < target.SpecCount(); ++d) {
                if (target.SpecNameId(d) == name_id) {
                    if (dst_index[m] != SIZE_MAX) {
                        return fail(ErrorCode::EC_MISMATCH);
                    }
                    dst_index[m] = d;
                }
            }
            for (size_t k = 0; k < m; ++k) {
                if (task.moved_specs[k].name_id() == name_id) {
                    return fail(ErrorCode::EC_BADARGS); // 任务内重名
                }
            }
            if (src_index[m] == SIZE_MAX || dst_index[m] == SIZE_MAX) {
                return fail(ErrorCode::EC_MISMATCH);
            }
        }

        // 逐 spec 分类：PENDING = 目标仍为 WRITING、源仍持旧地址、目标持新地址；
        // DONE = 交换已落地（目标为 DELETING、源持新地址、tombstone 持被放弃的旧地址）。
        // 状态必须一并锁定：入口放宽到 WRITING||DELETING 只是为了让 DONE 重放能过。
        // 并发 trim 或整 key 删除会把仍持新地址的目标翻成 DELETING，若不锁状态就会被判为
        // PENDING 而采纳进源，而那条删除流水线随后会物理释放源刚引用的新地址。
        // 混合状态说明有并发写入，拒绝整批。
        bool all_pending = true;
        bool all_done = true;
        std::string scratch;
        for (size_t m = 0; m < moved_count; ++m) {
            const std::string &old_uri = task.moved_specs[m].uri();
            const std::string src_uri = source.SpecUriString(src_index[m]);
            const std::string dst_uri = target.SpecUriString(dst_index[m]);
            const bool pending = target.status() == CLS_WRITING && src_uri == old_uri && dst_uri != old_uri;
            // 交换已落地：源持新地址（不等于旧地址），tombstone 持被放弃的旧地址。
            // 两者本就不同，不能要求它们相等。
            const bool done = target.status() == CLS_DELETING && src_uri != old_uri && dst_uri == old_uri;
            if (!pending && !done) {
                return fail(ErrorCode::EC_MISMATCH);
            }
            all_pending &= pending;
            all_done &= done;
            if (pending) {
                // 交换必须用量中性：两侧同名分片的字节数须相等。
                std::uint64_t src_size = 0;
                std::uint64_t dst_size = 0;
                if (!source.TryGetSpecSize(src_index[m], src_size)) {
                    src_size = 0;
                    StandardUri::ExtractValidParamAs<std::uint64_t>(
                        source.SpecUriView(src_index[m], scratch), "size", src_size);
                }
                if (!target.TryGetSpecSize(dst_index[m], dst_size)) {
                    dst_size = 0;
                    StandardUri::ExtractValidParamAs<std::uint64_t>(
                        target.SpecUriView(dst_index[m], scratch), "size", dst_size);
                }
                if (src_size == 0 || src_size != dst_size) {
                    return fail(ErrorCode::EC_MISMATCH);
                }
            }
        }
        if (all_done) {
            out_results[key_index].already_adopted = true;
            out_results[key_index].tombstone_bytes = GetLocationSpecsSize(target);
            std::vector<LocationSpec> done_evidence;
            done_evidence.reserve(moved_count);
            for (size_t m = 0; m < moved_count; ++m) {
                done_evidence.push_back(source.CopyLocationSpec(src_index[m]));
            }
            out_results[key_index].adopted_specs = std::move(done_evidence);
            return {MA_SKIP, {ErrorCode::EC_OK, ErrorCode::EC_OK}};
        }
        if (!all_pending) {
            return fail(ErrorCode::EC_MISMATCH);
        }

        out_results[key_index].tombstone_bytes = GetLocationSpecsSize(target);

        // 源：按源自身的分片顺序重建，只把被搬名字换成目标的新 spec（携带新 URI 与 checksum）。
        // 顺序与个数都不变，因此 CanReuseWinner 快路径与覆盖度判定均不受影响。
        std::uint64_t source_total = 0;
        const bool source_validated = source.GetValidatedTotalSize(source_total);
        std::vector<LocationSpec> adopted;
        adopted.reserve(source.SpecCount());
        std::vector<LocationSpec> new_specs;
        new_specs.reserve(source.SpecCount());
        for (size_t i = 0; i < source.SpecCount(); ++i) {
            size_t moved_at = SIZE_MAX;
            for (size_t m = 0; m < moved_count; ++m) {
                if (src_index[m] == i) {
                    moved_at = m;
                    break;
                }
            }
            if (moved_at == SIZE_MAX) {
                new_specs.push_back(source.CopyLocationSpec(i));
                continue;
            }
            LocationSpec replacement = target.CopyLocationSpec(dst_index[moved_at]);
            adopted.push_back(replacement);
            new_specs.push_back(std::move(replacement));
        }
        auto new_source = std::make_shared<CacheLocation>(source.CloneMetadataWithoutSpecs());
        new_source->set_location_specs(std::move(new_specs));
        new_source->set_spec_size(new_source->SpecCount());
        if (source_validated) {
            new_source->set_validated_total_size(source_total);
        }

        // 目标：成为 tombstone，持有被放弃的旧地址。置 DELETING 有两个作用：触发
        // requires_secondary_admission 使整个 payload 强制入队持久备份；并被写存在性
        // 计数排除，不会把 block 误判为已缓存。它引用的旧地址无任何其他行引用，
        // 因此任何清理路径删除它都不会伤及活数据。
        std::uint64_t target_total = 0;
        const bool target_validated = target.GetValidatedTotalSize(target_total);
        auto tombstone = std::make_shared<CacheLocation>(target.CloneMetadataWithoutSpecs());
        tombstone->set_location_specs(std::vector<LocationSpec>(task.moved_specs));
        tombstone->set_spec_size(tombstone->SpecCount());
        if (target_validated) {
            tombstone->set_validated_total_size(target_total);
        }
        tombstone->set_status(CLS_DELETING);

        locs[0] = std::move(new_source);
        locs[1] = std::move(tombstone);
        out_results[key_index].rewritten_spec_count = moved_count;
        out_results[key_index].adopted_specs = std::move(adopted);
        out_results[key_index].modifier_applied = true;
        return {MA_OK, {ErrorCode::EC_OK, ErrorCode::EC_OK}};
    };

    auto *service_metrics_collector = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(service_metrics_collector, MetaSearcherIndexerReadModifyWriteLocation);
    const bool replay = std::any_of(tasks.begin(), tasks.end(), [](const auto &task) { return task.force_swap; });
    auto result = replay ? meta_indexer_->RewriteExistingLocations(request_context, keys, location_ids, modifier)
                         : meta_indexer_->ReadModifyWriteTargetLocations(request_context, keys, location_ids, modifier);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(service_metrics_collector, MetaSearcherIndexerReadModifyWriteLocation);

    if (result.per_location_error_codes.size() != keys.size()) {
        KVCM_LOG_ERROR("BatchAdoptReplicaSpecs result size mismatch, expect: %lu, actual: %lu",
                       keys.size(),
                       result.per_location_error_codes.size());
        for (auto &out_result : out_results) {
            out_result.ec = ErrorCode::EC_MISMATCH;
        }
        return ErrorCode::EC_MISMATCH;
    }
    for (size_t i = 0; i < keys.size(); ++i) {
        const auto &slot = result.per_location_error_codes[i];
        // 两行同属一个 key payload，但目标槽可能携带独立的读取错误；任一槽非 OK 即失败，
        // 不能只看源槽，否则目标-only 的错误会被报成成功采纳。
        if (slot.size() != 2) {
            out_results[i].ec = ErrorCode::EC_MISMATCH;
        } else if (slot[0] != ErrorCode::EC_OK) {
            out_results[i].ec = slot[0];
        } else {
            out_results[i].ec = slot[1];
        }
        if (out_results[i].ec != ErrorCode::EC_OK) {
            // 计数与幂等标记归零，但 modifier_applied / adopted_specs / tombstone_bytes
            // 必须保留：写结果不确定时交换可能已落地，调用方要靠它们判别，绝不能据此
            // 走「未生效」的物理清理路径去释放源已引用的活 GA。
            out_results[i].rewritten_spec_count = 0;
            out_results[i].already_adopted = false;
        }
    }
    // The swap is usage-neutral; only metadata retirement deducts the tombstone's bytes.
    if (result.ec != ErrorCode::EC_OK) {
        KVCM_LOG_WARN("meta_indexer_->ReadModifyWriteTargetLocations failed, ec: %d", result.ec);
    }
    return result.ec;
}

namespace {

void ClassifyAddLocationRollbackItems(const KeyVector &keys,
                                      const std::vector<MetaSearcher::AddLocationResult> &add_results,
                                      MetaSearcher::AddLocationRollbackPlan &out_plan,
                                      KeyVector &uncertain_keys,
                                      std::vector<std::string> &uncertain_location_ids,
                                      std::vector<size_t> &uncertain_indices) {
    for (size_t i = 0; i < keys.size(); ++i) {
        const auto &add_result = add_results[i];
        if (add_result.ec == EC_OK && !add_result.location_id.empty()) {
            out_plan.pipeline_keys.push_back(keys[i]);
            out_plan.pipeline_location_ids.push_back(add_result.location_id);
        } else if (!add_result.location_id.empty()) {
            // location id 已生成但写结果失败/未知：先做幂等元数据删除，确认无引用后才能删 URI。
            uncertain_keys.push_back(keys[i]);
            uncertain_location_ids.push_back(add_result.location_id);
            uncertain_indices.push_back(i);
        } else {
            out_plan.direct_delete_indices.push_back(i);
        }
    }
}

} // namespace

size_t MetaSearcher::ClassifyAddLocationRollback(const KeyVector &keys,
                                                 const std::vector<AddLocationResult> &add_results,
                                                 AddLocationRollbackPlan &out_plan) {
    out_plan = {};
    KeyVector uncertain_keys;
    std::vector<std::string> uncertain_location_ids;
    std::vector<size_t> uncertain_indices;
    ClassifyAddLocationRollbackItems(
        keys, add_results, out_plan, uncertain_keys, uncertain_location_ids, uncertain_indices);
    return uncertain_keys.size();
}

ErrorCode MetaSearcher::ReconcileAddLocationRollback(RequestContext *request_context,
                                                     const KeyVector &keys,
                                                     const std::vector<AddLocationResult> &add_results,
                                                     AddLocationRollbackPlan &out_plan) {
    const auto ec = PrepareAddLocationRollback(request_context, keys, add_results, out_plan);
    if (ec == EC_OK) {
        SyncAddLocationRollback(request_context, keys, out_plan);
    }
    return ec;
}

ErrorCode MetaSearcher::PrepareAddLocationRollback(RequestContext *request_context,
                                                   const KeyVector &keys,
                                                   const std::vector<AddLocationResult> &add_results,
                                                   AddLocationRollbackPlan &out_plan) {
    out_plan = {};
    if (keys.size() != add_results.size()) {
        KVCM_LOG_ERROR("ReconcileAddLocationRollback input size mismatch, keys[%lu], results[%lu]",
                       keys.size(),
                       add_results.size());
        return EC_BADARGS;
    }

    KeyVector uncertain_keys;
    std::vector<std::string> uncertain_location_ids;
    std::vector<size_t> uncertain_indices;
    ClassifyAddLocationRollbackItems(
        keys, add_results, out_plan, uncertain_keys, uncertain_location_ids, uncertain_indices);

    if (uncertain_keys.empty()) {
        return EC_OK;
    }

    LocationIdsPerKey location_ids_per_key;
    location_ids_per_key.reserve(uncertain_location_ids.size());
    for (const auto &location_id : uncertain_location_ids) {
        location_ids_per_key.push_back({location_id});
        // If Redis creates a key but the first cache insert fails, HDEL removes only the location field.
        // On local EC_NOENT, MaybeReclaimEmptyKeys skips the key. Redis may retain only prev_block_key, with no data
        // URI.
    }
    std::vector<std::vector<ErrorCode>> delete_results;
    const ErrorCode delete_ec = BatchDeleteLocations(request_context,
                                                     uncertain_keys,
                                                     location_ids_per_key,
                                                     delete_results,
                                                     {},
                                                     /*adjust_storage_usage=*/false,
                                                     /*adjust_reclaimed_key_count=*/false,
                                                     /*maintenance_no_touch=*/false,
                                                     /*force_delete_on_noent=*/true);
    const size_t invalid_result_count =
        std::count_if(delete_results.begin(), delete_results.end(), [](const auto &per_location_results) {
            return per_location_results.size() != 1;
        });
    if (delete_results.size() != uncertain_keys.size() || invalid_result_count != 0) {
        KVCM_LOG_WARN("ReconcileAddLocationRollback metadata delete returned unexpected result shape, expected %zu, "
                      "got %zu, invalid inner result count %zu, ec %d; retaining URIs",
                      uncertain_keys.size(),
                      delete_results.size(),
                      invalid_result_count,
                      delete_ec);
        return EC_OK;
    }

    for (size_t i = 0; i < delete_results.size(); ++i) {
        const ErrorCode per_location_ec = delete_results[i].front();
        if (per_location_ec != EC_OK && per_location_ec != EC_NOENT) {
            KVCM_LOG_WARN("ReconcileAddLocationRollback metadata delete failed, key[%lu](%lu), location_id %s, ec %d",
                          i,
                          uncertain_keys[i],
                          uncertain_location_ids[i].c_str(),
                          per_location_ec);
        } else {
            out_plan.pending_sync_indices.push_back(uncertain_indices[i]);
            if (meta_indexer_->ShouldDeferRollbackSync()) {
                out_plan.pending_sync_ids.push_back(std::move(location_ids_per_key[i]));
            }
        }
    }
    return EC_OK;
}

void MetaSearcher::SyncAddLocationRollback(RequestContext *request_context,
                                           const KeyVector &keys,
                                           AddLocationRollbackPlan &plan) {
    if (plan.pending_sync_indices.empty()) {
        return;
    }
    KeyVector sync_keys;
    sync_keys.reserve(plan.pending_sync_indices.size());
    for (size_t i : plan.pending_sync_indices) {
        sync_keys.push_back(keys[i]);
    }
    // A best-effort delete can be dropped before admission. Check the IDs unique to this
    // attempt so a later retry on the same key cannot authorize releasing a stale URI.
    std::vector<bool> confirmed_by_key;
    const bool all_confirmed =
        meta_indexer_->CanSyncBeforeRelease() &&
        (plan.pending_sync_ids.empty() ? meta_indexer_->Sync(sync_keys)
                                       : meta_indexer_->SyncDeletedLocations(
                                             request_context, sync_keys, plan.pending_sync_ids, &confirmed_by_key));
    size_t retained = 0;
    for (size_t i = 0; i < sync_keys.size(); ++i) {
        if (all_confirmed || (i < confirmed_by_key.size() && confirmed_by_key[i])) {
            plan.direct_delete_indices.push_back(plan.pending_sync_indices[i]);
        } else {
            ++retained;
        }
    }
    if (retained != 0) {
        KVCM_LOG_WARN("Failed to confirm rollback metadata, retaining URIs, key_count[%zu]", retained);
    }
    plan.pending_sync_indices.clear();
    plan.pending_sync_ids.clear();
}

template <typename Task>
class MetaSearcher::LocationSpecsTaskView {
public:
    explicit LocationSpecsTaskView(const std::vector<std::vector<Task>> &nested_tasks) : nested_tasks_(&nested_tasks) {}

    LocationSpecsTaskView(const std::vector<size_t> &offsets, std::vector<Task> &flat_tasks)
        : offsets_(&offsets), flat_tasks_(&flat_tasks) {}

    [[nodiscard]] bool Valid(size_t key_count) const noexcept {
        if (nested_tasks_) {
            return nested_tasks_->size() == key_count;
        }
        if (!offsets_ || !flat_tasks_ || offsets_->size() != key_count + 1 || offsets_->front() != 0 ||
            offsets_->back() != flat_tasks_->size()) {
            return false;
        }
        return std::is_sorted(offsets_->begin(), offsets_->end());
    }

    [[nodiscard]] size_t Size(size_t key_index) const noexcept {
        if (nested_tasks_) {
            return (*nested_tasks_)[key_index].size();
        }
        return (*offsets_)[key_index + 1] - (*offsets_)[key_index];
    }

    [[nodiscard]] const Task &At(size_t key_index, size_t task_index) const noexcept {
        if (nested_tasks_) {
            return (*nested_tasks_)[key_index][task_index];
        }
        return (*flat_tasks_)[(*offsets_)[key_index] + task_index];
    }

    void
    SetLocationSpecs(size_t key_index, size_t task_index, CacheLocation &location, std::string_view retained_checksum) {
        const Task &task = At(key_index, task_index);
        if (task.borrowed_spec_storage && task.prevalidated_total_size && retained_checksum.empty()) {
            location.set_spec_storage(*task.borrowed_spec_storage);
            return;
        }
        if (task.SpecCount() == 1) {
            LocationSpec spec = CopyOrConsumeSpec(key_index, task_index, 0);
            if (!retained_checksum.empty() && !spec.has_checksum()) {
                spec.set_checksum(retained_checksum);
            }
            location.push_location_spec(std::move(spec));
            return;
        }
        std::vector<LocationSpec> specs;
        specs.reserve(task.SpecCount());
        for (size_t i = 0; i < task.SpecCount(); ++i) {
            specs.push_back(CopyOrConsumeSpec(key_index, task_index, i));
        }
        location.set_location_specs(std::move(specs));
    }

private:
    // Consume validated flat specs but retain their name IDs for per-item failures.
    // Nested and unvalidated tasks remain retryable.
    [[nodiscard]] LocationSpec CopyOrConsumeSpec(size_t key_index, size_t task_index, size_t spec_index) {
        if (!flat_tasks_) {
            return At(key_index, task_index).SpecAt(spec_index);
        }
        Task &task = (*flat_tasks_)[(*offsets_)[key_index] + task_index];
        if (!task.prevalidated_total_size.has_value()) {
            return task.SpecAt(spec_index);
        }
        LocationSpec &source = task.MutableSpecAt(spec_index);
        const uint32_t retained_name_id = source.name_id();
        LocationSpec result = std::move(source);
        source.set_name_id(retained_name_id);
        return result;
    }

    const std::vector<std::vector<Task>> *nested_tasks_ = nullptr;
    const std::vector<size_t> *offsets_ = nullptr;
    std::vector<Task> *flat_tasks_ = nullptr;
};

ErrorCode
MetaSearcher::BatchReplaceLocationSpecs(RequestContext *request_context,
                                        const KeyVector &keys,
                                        const std::vector<std::vector<ReplaceLocationSpecsTask>> &tasks_per_key,
                                        std::vector<ErrorCode> &out_per_key_ec,
                                        AcquireMetadataWriteLeaseFunc acquire_write_lease) {
    return BatchReplaceLocationSpecsImpl(request_context,
                                         keys,
                                         LocationSpecsTaskView<ReplaceLocationSpecsTask>(tasks_per_key),
                                         out_per_key_ec,
                                         std::move(acquire_write_lease));
}

ErrorCode MetaSearcher::BatchReplaceLocationSpecsFlat(RequestContext *request_context,
                                                      const KeyVector &keys,
                                                      const std::vector<size_t> &task_offsets,
                                                      std::vector<ReplaceLocationSpecsTask> &flat_tasks,
                                                      std::vector<ErrorCode> &out_per_key_ec,
                                                      AcquireMetadataWriteLeaseFunc acquire_write_lease) {
    return BatchReplaceLocationSpecsImpl(request_context,
                                         keys,
                                         LocationSpecsTaskView<ReplaceLocationSpecsTask>(task_offsets, flat_tasks),
                                         out_per_key_ec,
                                         std::move(acquire_write_lease));
}

std::vector<std::vector<int32_t>> MetaSearcher::GetWriteBatches(const KeyVector &keys) const {
    return meta_indexer_->GetWriteBatches(keys);
}

ErrorCode MetaSearcher::ValidateReplaceLocationSpecsTask(const ReplaceLocationSpecsTask &task,
                                                         std::uint64_t &out_total_size) {
    out_total_size = 0;
    if (task.ResolvedLocationId().empty() || task.SpecCount() == 0) {
        return EC_BADARGS;
    }
    if (task.prevalidated_total_size.has_value()) {
        out_total_size = task.prevalidated_total_size->value();
        return EC_OK;
    }
    return ValidateConsistentSnapshotVersion(task.specs, &out_total_size);
}

ErrorCode MetaSearcher::BatchReplaceLocationSpecsImpl(RequestContext *request_context,
                                                      const KeyVector &keys,
                                                      LocationSpecsTaskView<ReplaceLocationSpecsTask> tasks,
                                                      std::vector<ErrorCode> &out_per_key_ec,
                                                      AcquireMetadataWriteLeaseFunc acquire_write_lease) {
    if (!tasks.Valid(keys.size())) {
        return EC_BADARGS;
    }
    out_per_key_ec.assign(keys.size(), ErrorCode::EC_OK);
    if (keys.empty()) {
        return EC_OK;
    }

    bool has_duplicate_keys = false;
    if (std::is_sorted(keys.begin(), keys.end())) {
        has_duplicate_keys = std::adjacent_find(keys.begin(), keys.end()) != keys.end();
    } else {
        std::unordered_set<int64_t> seen_keys;
        seen_keys.reserve(keys.size());
        for (const int64_t key : keys) {
            if (!seen_keys.insert(key).second) {
                has_duplicate_keys = true;
                break;
            }
        }
    }
    if (has_duplicate_keys) {
        std::fill(out_per_key_ec.begin(), out_per_key_ec.end(), EC_BADARGS);
        return EC_BADARGS;
    }

    LocationIdsPerKey location_ids_per_key(keys.size());
    std::vector<size_t> usage_offsets(keys.size() + 1, 0);
    for (size_t key_index = 0; key_index < keys.size(); ++key_index) {
        usage_offsets[key_index + 1] = usage_offsets[key_index] + tasks.Size(key_index);
    }
    std::vector<StorageUsageChange> usage_changes(usage_offsets.back());
    for (size_t key_index = 0; key_index < keys.size(); ++key_index) {
        auto &location_ids = location_ids_per_key[key_index];
        location_ids.reserve(tasks.Size(key_index));
        std::unordered_set<std::string_view> seen_location_ids;
        if (tasks.Size(key_index) > 1) {
            seen_location_ids.reserve(tasks.Size(key_index));
        }
        for (size_t task_index = 0; task_index < tasks.Size(key_index); ++task_index) {
            const auto &task = tasks.At(key_index, task_index);
            const auto &location_id = task.ResolvedLocationId();
            std::uint64_t incoming_size = 0;
            if ((tasks.Size(key_index) > 1 && !seen_location_ids.insert(location_id).second) ||
                ValidateReplaceLocationSpecsTask(task, incoming_size) != EC_OK) {
                std::fill(out_per_key_ec.begin(), out_per_key_ec.end(), EC_BADARGS);
                return EC_BADARGS;
            }
            location_ids.push_back(location_id);
            usage_changes[usage_offsets[key_index] + task_index].new_size = incoming_size;
        }
    }

    const int64_t batch_create_time = TimestampUtil::GetCurrentTimeUs();
    bool write_lease_attempted = false;
    ErrorCode write_lease_ec = EC_OK;
    MetadataWriteLease write_lease;
    const LocationModifierFunc modifier = [&keys,
                                           &tasks,
                                           &usage_offsets,
                                           &usage_changes,
                                           &acquire_write_lease,
                                           &write_lease_attempted,
                                           &write_lease_ec,
                                           &write_lease,
                                           batch_create_time](const std::vector<ErrorCode> &get_ecs,
                                                              const LocationIdVector &location_ids,
                                                              size_t key_index,
                                                              CacheLocationVector &locations,
                                                              PropertyMap &) -> LocationModifierResult {
        if (acquire_write_lease && !write_lease_attempted) {
            std::tie(write_lease_ec, write_lease) = acquire_write_lease();
            write_lease_attempted = true;
        }
        if (write_lease_ec != EC_OK) {
            return {ModifierAction::MA_FAIL, std::vector<ErrorCode>(location_ids.size(), write_lease_ec)};
        }
        std::vector<ErrorCode> modifier_ecs(location_ids.size(), ErrorCode::EC_OK);
        bool updated = false;
        for (size_t location_index = 0; location_index < location_ids.size(); ++location_index) {
            if (location_index >= tasks.Size(key_index) || location_index >= get_ecs.size() ||
                location_index >= locations.size()) {
                modifier_ecs[location_index] = ErrorCode::EC_ERROR;
                continue;
            }
            const ErrorCode get_ec = get_ecs[location_index];
            if (get_ec != ErrorCode::EC_OK && get_ec != ErrorCode::EC_NOENT) {
                modifier_ecs[location_index] = get_ec;
                KVCM_LOG_WARN("load location failed, key[%lu](%lu), location_id: %s, return %d",
                              key_index,
                              keys[key_index],
                              location_ids[location_index].c_str(),
                              get_ec);
                continue;
            }

            const auto &task = tasks.At(key_index, location_index);
            auto &usage = usage_changes[usage_offsets[key_index] + location_index];
            auto new_location = std::make_shared<CacheLocation>();
            const CacheLocationConstPtr &previous = locations[location_index];
            if (get_ec == ErrorCode::EC_OK && previous) {
                if (previous->type() != task.type) {
                    modifier_ecs[location_index] = ErrorCode::EC_BADARGS;
                    continue;
                }
                if (!previous->GetValidatedTotalSize(usage.old_size)) {
                    usage.old_size = GetLocationSpecsSize(*previous);
                }
                usage.has_old = true;
                new_location->set_cache_key_meta(previous->cache_key_meta());
                new_location->set_allocation_session_id(previous->allocation_session_id());
            }
            if (const InternedLocationId *interned_location_id = task.ResolvedInternedLocationId()) {
                // New locations and legacy owned-id locations converge to the
                // request's canonical reporter/medium id on the next write.
                new_location->set_id(*interned_location_id, task.location_id_retained);
            } else {
                new_location->set_id(get_ec == ErrorCode::EC_OK && previous ? previous->id() : task.location_id);
            }

            tasks.SetLocationSpecs(key_index, location_index, *new_location, {});
            new_location->set_type(task.type);
            new_location->set_status(task.status);
            new_location->set_spec_size(new_location->SpecCount());
            // A snapshot refreshes the same reporter-owned location, not its lifetime.
            new_location->set_create_time(IsEventReportStorageType(task.type) && usage.has_old ? previous->create_time()
                                                                                               : batch_create_time);
            new_location->set_validated_total_size(usage.new_size);
            locations[location_index] = std::move(new_location);
            updated = true;
        }
        if (!updated) {
            return {ModifierAction::MA_SKIP, std::move(modifier_ecs)};
        }
        return {ModifierAction::MA_OK, std::move(modifier_ecs)};
    };

    auto *service_metrics_collector = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(service_metrics_collector, MetaSearcherIndexerReadModifyWriteLocation);
    const MetaIndexer::LocationResult result =
        meta_indexer_->ReadModifyWriteTargetLocations(request_context, keys, location_ids_per_key, modifier);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(service_metrics_collector, MetaSearcherIndexerReadModifyWriteLocation);

    bool malformed_result = result.per_location_error_codes.size() != keys.size();
    if (malformed_result) {
        KVCM_LOG_ERROR("BatchReplaceLocationSpecs result size mismatch, keys[%zu], results[%zu]",
                       keys.size(),
                       result.per_location_error_codes.size());
    }
    for (size_t key_index = 0; key_index < keys.size(); ++key_index) {
        ErrorCode key_ec = ErrorCode::EC_OK;
        const size_t expected_location_count = tasks.Size(key_index);
        if (key_index >= result.per_location_error_codes.size() ||
            result.per_location_error_codes[key_index].size() != expected_location_count) {
            key_ec = ErrorCode::EC_MISMATCH;
            malformed_result = true;
        } else {
            const auto &location_ecs = result.per_location_error_codes[key_index];
            for (size_t location_index = 0; location_index < expected_location_count; ++location_index) {
                const ErrorCode location_ec = location_ecs[location_index];
                if (location_ec != ErrorCode::EC_OK) {
                    if (key_ec == ErrorCode::EC_OK) {
                        key_ec = location_ec;
                    }
                    continue;
                }
                const auto &usage = usage_changes[usage_offsets[key_index] + location_index];
                if (usage.has_old) {
                    ApplyStorageUsageChange(
                        meta_indexer_.get(), tasks.At(key_index, location_index).type, usage.old_size, usage.new_size);
                } else {
                    meta_indexer_->AddStorageUsageByType(tasks.At(key_index, location_index).type, usage.new_size);
                }
            }
        }
        out_per_key_ec[key_index] = key_ec;
    }
    if (result.ec != ErrorCode::EC_OK) {
        KVCM_LOG_WARN("meta_indexer_->ReadModifyWriteTargetLocations failed, ec: %d", result.ec);
    }
    return malformed_result ? ErrorCode::EC_MISMATCH : result.ec;
}

ErrorCode MetaSearcher::BatchMergeLocationSpecs(RequestContext *request_context,
                                                const KeyVector &keys,
                                                const std::vector<std::vector<MergeLocationSpecsTask>> &tasks_per_key,
                                                std::vector<ErrorCode> &out_per_key_ec,
                                                AcquireMetadataWriteLeaseFunc acquire_write_lease) {
    return BatchMergeLocationSpecsImpl(request_context,
                                       keys,
                                       LocationSpecsTaskView<MergeLocationSpecsTask>(tasks_per_key),
                                       out_per_key_ec,
                                       std::move(acquire_write_lease));
}

ErrorCode MetaSearcher::BatchMergeLocationSpecsFlat(RequestContext *request_context,
                                                    const KeyVector &keys,
                                                    const std::vector<size_t> &task_offsets,
                                                    std::vector<MergeLocationSpecsTask> &flat_tasks,
                                                    std::vector<ErrorCode> &out_per_key_ec,
                                                    AcquireMetadataWriteLeaseFunc acquire_write_lease,
                                                    int64_t *location_delta) {
    return BatchMergeLocationSpecsImpl(request_context,
                                       keys,
                                       LocationSpecsTaskView<MergeLocationSpecsTask>(task_offsets, flat_tasks),
                                       out_per_key_ec,
                                       std::move(acquire_write_lease),
                                       location_delta);
}

ErrorCode MetaSearcher::BatchMergeLocationSpecsImpl(RequestContext *request_context,
                                                    const KeyVector &keys,
                                                    LocationSpecsTaskView<MergeLocationSpecsTask> tasks,
                                                    std::vector<ErrorCode> &out_per_key_ec,
                                                    AcquireMetadataWriteLeaseFunc acquire_write_lease,
                                                    int64_t *location_delta) {
    if (!tasks.Valid(keys.size())) {
        return EC_BADARGS;
    }
    out_per_key_ec.assign(keys.size(), ErrorCode::EC_OK);
    if (keys.empty()) {
        return EC_OK;
    }

    bool has_duplicate_keys = false;
    if (std::is_sorted(keys.begin(), keys.end())) {
        has_duplicate_keys = std::adjacent_find(keys.begin(), keys.end()) != keys.end();
    } else {
        std::unordered_set<int64_t> seen_keys;
        seen_keys.reserve(keys.size());
        for (const int64_t key : keys) {
            if (!seen_keys.insert(key).second) {
                has_duplicate_keys = true;
                break;
            }
        }
    }
    if (has_duplicate_keys) {
        std::fill(out_per_key_ec.begin(), out_per_key_ec.end(), EC_BADARGS);
        return EC_BADARGS;
    }

    bool use_single_location_fast_path = meta_indexer_->SupportsSingleLocationRmw();
    for (size_t key_index = 0; key_index < keys.size() && use_single_location_fast_path; ++key_index) {
        use_single_location_fast_path = tasks.Size(key_index) == 1;
    }
    LocationIdsPerKey location_ids_per_key(use_single_location_fast_path ? 0 : keys.size());
    LocationIdRefVector single_location_ids;
    if (use_single_location_fast_path) {
        single_location_ids.reserve(keys.size());
    }
    // Keep the incoming and final usage in one request-shaped allocation.
    // The dominant pure-local ReportEvent shape has exactly one location per
    // key, so its usage index is the key index and needs no offsets array.
    // Multi-location callers retain the generic flattened-offset layout.
    std::vector<size_t> usage_offsets(use_single_location_fast_path ? 0 : keys.size() + 1, 0);
    std::vector<StorageUsageChange> usage_changes;
    usage_changes.reserve(keys.size());
    for (size_t key_index = 0; key_index < keys.size(); ++key_index) {
        const size_t task_count = tasks.Size(key_index);
        std::unordered_set<std::string_view> seen_location_ids;
        if (task_count > 1) {
            seen_location_ids.reserve(task_count);
        }
        if (!use_single_location_fast_path) {
            location_ids_per_key[key_index].reserve(task_count);
        }
        for (size_t task_index = 0; task_index < task_count; ++task_index) {
            const auto &task = tasks.At(key_index, task_index);
            const auto &task_location_id = task.ResolvedLocationId();
            std::uint64_t incoming_size = 0;
            const ErrorCode validation_ec = task.prevalidated_total_size.has_value()
                                                ? (task.SpecsEmpty() ? EC_BADARGS : EC_OK)
                                                : ValidateConsistentSnapshotVersion(task, &incoming_size);
            if (task.prevalidated_total_size.has_value()) {
                incoming_size = task.prevalidated_total_size->value();
            }
            if (task_location_id.empty() ||
                (task_count > 1 && !seen_location_ids.insert(std::string_view(task_location_id)).second) ||
                validation_ec != EC_OK) {
                std::fill(out_per_key_ec.begin(), out_per_key_ec.end(), EC_BADARGS);
                return EC_BADARGS;
            }
            if (use_single_location_fast_path) {
                single_location_ids.push_back(&task_location_id);
            } else {
                location_ids_per_key[key_index].push_back(task_location_id);
            }
            usage_changes.push_back(StorageUsageChange{0, incoming_size, false});
        }
        if (!use_single_location_fast_path) {
            usage_offsets[key_index + 1] = usage_offsets[key_index] + task_count;
        }
    }

    const int64_t batch_create_time = TimestampUtil::GetCurrentTimeUs();
    bool write_lease_attempted = false;
    ErrorCode write_lease_ec = EC_OK;
    MetadataWriteLease write_lease;
    auto ensure_write_lease = [&acquire_write_lease, &write_lease_attempted, &write_lease_ec, &write_lease]() {
        if (acquire_write_lease && !write_lease_attempted) {
            std::tie(write_lease_ec, write_lease) = acquire_write_lease();
            write_lease_attempted = true;
        }
        return write_lease_ec;
    };

    auto merge_one_location =
        [&keys, &tasks, &usage_offsets, &usage_changes, use_single_location_fast_path, batch_create_time](
            ErrorCode get_ec,
            const LocationId &location_id,
            size_t key_index,
            size_t location_index,
            const CacheLocation *existing_location,
            CacheLocationConstPtr &out_location) -> ErrorCode {
        if (key_index >= keys.size() || location_index >= tasks.Size(key_index)) {
            return EC_MISMATCH;
        }
        const auto &task = tasks.At(key_index, location_index);
        const auto &task_location_id = task.ResolvedLocationId();
        if (location_id != task_location_id) {
            return EC_MISMATCH;
        }

        if (get_ec != EC_OK && get_ec != EC_NOENT) {
            KVCM_LOG_WARN("load target location failed, key[%lu](%lu), location_id[%s], return[%d]",
                          key_index,
                          keys[key_index],
                          task_location_id.c_str(),
                          get_ec);
            return get_ec;
        }

        const size_t usage_index =
            use_single_location_fast_path ? key_index : usage_offsets[key_index] + location_index;
        auto &usage = usage_changes[usage_index];
        const std::uint64_t incoming_size = usage.new_size;
        std::shared_ptr<CacheLocation> new_location;
        bool final_specs_validated = true;
        if (get_ec == EC_OK) {
            if (!existing_location || existing_location->type() != task.type) {
                return existing_location ? ErrorCode::EC_BADARGS : ErrorCode::EC_MISMATCH;
            }
            std::uint64_t replaced_old_size = 0;
            bool has_legacy_duplicate_names = false;
            const size_t old_count = existing_location->SpecCount();
            std::uint64_t cached_single_spec_size = 0;
            const bool has_cached_single_spec_size =
                old_count == 1 && existing_location->GetValidatedTotalSize(cached_single_spec_size);
            std::string uri_scratch;
            bool old_size_overflow = false;
            for (size_t old_index = 0; old_index < old_count; ++old_index) {
                const std::string &old_name = existing_location->SpecName(old_index);
                std::uint64_t old_spec_size = cached_single_spec_size;
                const bool old_spec_validated =
                    has_cached_single_spec_size ||
                    TryGetLocationSpecSize(existing_location->SpecUriView(old_index, uri_scratch), old_spec_size);
                if (old_spec_size > std::numeric_limits<std::uint64_t>::max() - usage.old_size) {
                    old_size_overflow = true;
                    break;
                }
                usage.old_size += old_spec_size;
                bool replaces_old_spec = false;
                for (size_t spec_index = 0; spec_index < task.SpecCount(); ++spec_index) {
                    if (task.SpecAt(spec_index).name() == old_name) {
                        replaces_old_spec = true;
                        break;
                    }
                }
                if (!replaces_old_spec && !old_spec_validated) {
                    final_specs_validated = false;
                }
                if (replaces_old_spec) {
                    if (old_spec_size > std::numeric_limits<std::uint64_t>::max() - replaced_old_size) {
                        old_size_overflow = true;
                        break;
                    }
                    replaced_old_size += old_spec_size;
                }
                for (size_t prior = 0; !has_legacy_duplicate_names && prior < old_index; ++prior) {
                    has_legacy_duplicate_names = existing_location->SpecName(prior) == old_name;
                }
            }
            if (old_size_overflow) {
                return EC_BADARGS;
            }
            usage.has_old = true;
            const bool replaces_only_spec =
                old_count == 1 && task.SpecCount() == 1 && existing_location->SpecName(0) == task.SpecAt(0).name();
            if (replaces_only_spec) {
                // Replace the sole ReportEvent spec without materializing the old URI.
                new_location = std::make_shared<CacheLocation>();
                new_location->set_cache_key_meta(existing_location->cache_key_meta());
                new_location->set_allocation_session_id(existing_location->allocation_session_id());
                if (const InternedLocationId *interned_location_id = task.ResolvedInternedLocationId()) {
                    new_location->set_id(*interned_location_id, task.location_id_retained);
                } else {
                    new_location->set_id(existing_location->id());
                }
                tasks.SetLocationSpecs(key_index, location_index, *new_location, existing_location->SpecChecksum(0));
            } else {
                new_location = std::make_shared<CacheLocation>(existing_location->CloneMetadataWithoutSpecs());
                if (const InternedLocationId *interned_location_id = task.ResolvedInternedLocationId()) {
                    new_location->set_id(*interned_location_id, task.location_id_retained);
                }
                std::vector<LocationSpec> merged_specs;
                merged_specs.reserve(old_count + task.SpecCount());
                for (size_t i = 0; i < old_count; ++i) {
                    merged_specs.push_back(existing_location->CopyLocationSpec(i));
                }
                MergeLocationSpecsByName(merged_specs, task);
                new_location->set_location_specs(std::move(merged_specs));
            }
            if (has_legacy_duplicate_names) {
                usage.new_size = 0;
                final_specs_validated = true;
                for (size_t i = 0; i < new_location->SpecCount(); ++i) {
                    std::uint64_t merged_spec_size = 0;
                    if (!TryGetLocationSpecSize(new_location->SpecUriView(i, uri_scratch), merged_spec_size)) {
                        final_specs_validated = false;
                    }
                    if (merged_spec_size > std::numeric_limits<std::uint64_t>::max() - usage.new_size) {
                        return EC_BADARGS;
                    }
                    usage.new_size += merged_spec_size;
                }
            } else {
                const std::uint64_t retained_size = usage.old_size - replaced_old_size;
                if (incoming_size > std::numeric_limits<std::uint64_t>::max() - retained_size) {
                    return EC_BADARGS;
                }
                usage.new_size = retained_size + incoming_size;
            }
        } else {
            new_location = std::make_shared<CacheLocation>();
            if (const InternedLocationId *interned_location_id = task.ResolvedInternedLocationId()) {
                new_location->set_id(*interned_location_id, task.location_id_retained);
            } else {
                new_location->set_id(task.location_id);
            }
            tasks.SetLocationSpecs(key_index, location_index, *new_location, {});
            usage.new_size = incoming_size;
        }
        new_location->set_type(task.type);
        new_location->set_status(task.status);
        // Repeated ADDs and spec updates keep the first observation time.
        new_location->set_create_time(IsEventReportStorageType(task.type) && usage.has_old
                                          ? existing_location->create_time()
                                          : batch_create_time);
        new_location->set_spec_size(new_location->SpecCount());
        if (final_specs_validated) {
            new_location->set_validated_total_size(usage.new_size);
        }
        out_location = std::move(new_location);
        return EC_OK;
    };

    auto modifier = [&tasks, &keys, &ensure_write_lease, &merge_one_location](
                        const std::vector<ErrorCode> &get_ecs,
                        const LocationIdVector &location_ids,
                        size_t key_index,
                        CacheLocationVector &locations,
                        PropertyMap & /*upsert_property_map*/) -> LocationModifierResult {
        if (location_ids.empty()) {
            return {ModifierAction::MA_SKIP, {}};
        }
        const ErrorCode lease_ec = ensure_write_lease();
        if (lease_ec != EC_OK) {
            return {ModifierAction::MA_FAIL, std::vector<ErrorCode>(location_ids.size(), lease_ec)};
        }
        if (key_index >= keys.size() || get_ecs.size() != location_ids.size() ||
            locations.size() != location_ids.size() || tasks.Size(key_index) != location_ids.size()) {
            return {ModifierAction::MA_FAIL, std::vector<ErrorCode>(location_ids.size(), EC_MISMATCH)};
        }

        std::vector<ErrorCode> modifier_ecs(location_ids.size(), ErrorCode::EC_OK);
        bool updated = false;
        for (size_t location_index = 0; location_index < location_ids.size(); ++location_index) {
            modifier_ecs[location_index] = merge_one_location(get_ecs[location_index],
                                                              location_ids[location_index],
                                                              key_index,
                                                              location_index,
                                                              locations[location_index].get(),
                                                              locations[location_index]);
            updated = updated || modifier_ecs[location_index] == EC_OK;
        }
        if (!updated) {
            return {ModifierAction::MA_SKIP, std::move(modifier_ecs)};
        }
        return {ModifierAction::MA_OK, std::move(modifier_ecs)};
    };

    auto single_modifier = [&tasks, &keys, &ensure_write_lease, &merge_one_location](
                               ErrorCode get_ec,
                               const LocationId &location_id,
                               size_t key_index,
                               const CacheLocation *existing_location,
                               CacheLocationConstPtr &out_location) -> ModifierResult {
        const ErrorCode lease_ec = ensure_write_lease();
        if (lease_ec != EC_OK) {
            return {ModifierAction::MA_FAIL, lease_ec};
        }
        if (key_index >= keys.size() || tasks.Size(key_index) != 1) {
            return {ModifierAction::MA_FAIL, EC_MISMATCH};
        }
        const ErrorCode ec = merge_one_location(get_ec, location_id, key_index, 0, existing_location, out_location);
        return {ec == EC_OK ? ModifierAction::MA_OK : ModifierAction::MA_SKIP, ec};
    };

    auto *service_metrics_collector = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(service_metrics_collector, MetaSearcherIndexerReadModifyWriteLocation);
    if (use_single_location_fast_path) {
        auto result = meta_indexer_->ReadModifyWriteSingleTargetLocations(
            request_context, keys, single_location_ids, single_modifier);
        KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(service_metrics_collector, MetaSearcherIndexerReadModifyWriteLocation);

        bool malformed_result = result.error_codes.size() != keys.size();
        if (malformed_result) {
            KVCM_LOG_ERROR("BatchMergeLocationSpecs flat result size mismatch, keys[%zu], results[%zu]",
                           keys.size(),
                           result.error_codes.size());
        }
        for (size_t key_index = 0; key_index < keys.size(); ++key_index) {
            const ErrorCode key_ec =
                key_index < result.error_codes.size() ? result.error_codes[key_index] : EC_MISMATCH;
            out_per_key_ec[key_index] = key_ec;
            if (key_ec == EC_OK) {
                const auto &usage = usage_changes[key_index];
                const auto &task = tasks.At(key_index, 0);
                if (usage.has_old) {
                    ApplyStorageUsageChange(meta_indexer_.get(), task.type, usage.old_size, usage.new_size);
                } else {
                    meta_indexer_->AddStorageUsageByType(task.type, usage.new_size);
                    if (location_delta) {
                        ++*location_delta;
                    }
                }
            }
        }
        ErrorCode final_ec = result.ec;
        if (result.ec != EC_OK) {
            KVCM_LOG_WARN("meta_indexer_->ReadModifyWriteSingleTargetLocations failed, ec: %d", result.ec);
        }
        if (malformed_result) {
            final_ec = final_ec == EC_OK ? EC_MISMATCH : (final_ec == EC_MISMATCH ? EC_MISMATCH : EC_PARTIAL_OK);
        }
        return final_ec;
    }

    auto result = meta_indexer_->ReadModifyWriteTargetLocations(request_context, keys, location_ids_per_key, modifier);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(service_metrics_collector, MetaSearcherIndexerReadModifyWriteLocation);

    bool malformed_result = result.per_location_error_codes.size() != keys.size();
    if (malformed_result) {
        KVCM_LOG_ERROR("BatchMergeLocationSpecs fused result size mismatch, keys[%zu], results[%zu]",
                       keys.size(),
                       result.per_location_error_codes.size());
    }
    for (size_t key_index = 0; key_index < keys.size(); ++key_index) {
        ErrorCode key_ec = EC_OK;
        const size_t expected_location_count = tasks.Size(key_index);
        if (key_index >= result.per_location_error_codes.size() ||
            result.per_location_error_codes[key_index].size() != expected_location_count) {
            key_ec = EC_MISMATCH;
            malformed_result = true;
        } else {
            for (size_t location_index = 0; location_index < expected_location_count; ++location_index) {
                const ErrorCode location_ec = result.per_location_error_codes[key_index][location_index];
                if (location_ec != EC_OK) {
                    if (key_ec == EC_OK) {
                        key_ec = location_ec;
                    }
                    continue;
                }
                const auto &usage = usage_changes[usage_offsets[key_index] + location_index];
                const auto &task = tasks.At(key_index, location_index);
                if (usage.has_old) {
                    ApplyStorageUsageChange(meta_indexer_.get(), task.type, usage.old_size, usage.new_size);
                } else {
                    meta_indexer_->AddStorageUsageByType(task.type, usage.new_size);
                    if (location_delta) {
                        ++*location_delta;
                    }
                }
            }
        }
        out_per_key_ec[key_index] = key_ec;
    }

    ErrorCode final_ec = result.ec;
    if (result.ec != EC_OK) {
        KVCM_LOG_WARN("meta_indexer_->ReadModifyWriteTargetLocations failed, ec: %d", result.ec);
    }
    if (malformed_result) {
        if (final_ec == EC_OK) {
            final_ec = EC_MISMATCH;
        } else if (final_ec != EC_MISMATCH) {
            final_ec = EC_PARTIAL_OK;
        }
    }
    return final_ec;
}

ErrorCode MetaSearcher::BatchDeleteLocationSpecs(RequestContext *request_context,
                                                 const KeyVector &keys,
                                                 const std::vector<std::vector<DeleteLocationSpecsTask>> &tasks_per_key,
                                                 std::vector<std::vector<ErrorCode>> &out_batch_results,
                                                 std::vector<std::vector<bool>> *out_missing_targets,
                                                 AcquireMetadataWriteLeaseFunc acquire_write_lease,
                                                 DeletedLocationAgeStats *out_create_age_stats,
                                                 int64_t *location_delta) {
    if (out_create_age_stats) {
        *out_create_age_stats = {};
    }
    if (keys.size() != tasks_per_key.size()) {
        return EC_BADARGS;
    }
    out_batch_results.clear();
    out_batch_results.resize(keys.size());
    if (out_missing_targets) {
        out_missing_targets->clear();
        out_missing_targets->resize(keys.size());
    }

    std::unordered_set<int64_t> seen_keys;
    bool invalid_input = false;
    for (size_t key_index = 0; key_index < keys.size(); ++key_index) {
        out_batch_results[key_index].assign(tasks_per_key[key_index].size(), ErrorCode::EC_OK);
        if (out_missing_targets) {
            (*out_missing_targets)[key_index].assign(tasks_per_key[key_index].size(), false);
        }
        if (!seen_keys.insert(keys[key_index]).second) {
            invalid_input = true;
        }
        std::unordered_set<std::string_view> seen_location_ids;
        if (tasks_per_key[key_index].size() > 1) {
            seen_location_ids.reserve(tasks_per_key[key_index].size());
        }
        for (const auto &task : tasks_per_key[key_index]) {
            const auto &location_id = task.ResolvedLocationId();
            if (location_id.empty() || !seen_location_ids.insert(location_id).second) {
                invalid_input = true;
            }
        }
    }
    if (invalid_input) {
        for (auto &per_key_results : out_batch_results) {
            std::fill(per_key_results.begin(), per_key_results.end(), EC_BADARGS);
        }
        return EC_BADARGS;
    }

    // 每个 DeleteLocationSpecsTask 需要独立返回结果。一个 key 下的 location
    // 必须唯一；否则多个 RMW 槽会从同一旧值计算并发生 last-write-wins 丢更新。
    KeyVector flat_keys;
    LocationIdsPerKey flat_location_ids;
    std::vector<std::pair<size_t, size_t>> flat_to_original_task_indices;
    struct DeletedSpecs {
        DataStorageType type = DataStorageType::DATA_STORAGE_TYPE_UNKNOWN;
        bool whole_location = false;
        std::uint64_t bytes = 0;
    };
    std::vector<DeletedSpecs> deletions;
    std::vector<std::uint8_t> flat_missing_targets;
    for (size_t i = 0; i < keys.size(); ++i) {
        for (size_t task_index = 0; task_index < tasks_per_key[i].size(); ++task_index) {
            flat_keys.push_back(keys[i]);
            flat_location_ids.push_back({tasks_per_key[i][task_index].ResolvedLocationId()});
            flat_to_original_task_indices.push_back({i, task_index});
            deletions.emplace_back();
            flat_missing_targets.push_back(0);
        }
    }
    if (flat_keys.empty()) {
        return EC_OK;
    }

    // Age candidates are captured under the existing RMW shard lock, then
    // admitted only after the corresponding metadata delete succeeds.
    std::vector<int64_t> deleted_location_ages(out_create_age_stats ? flat_keys.size() : 0, -1);

    // 每条 flat task 独立处理：NOENT 视为幂等成功；spec_names 为空返回 BADARGS；
    // 删除后无剩余 specs 则删除整个 location，否则 COW 更新 location_specs。
    bool write_lease_attempted = false;
    ErrorCode write_lease_ec = EC_OK;
    MetadataWriteLease write_lease;
    auto modifier = [&keys,
                     &tasks_per_key,
                     &flat_to_original_task_indices,
                     &deletions,
                     &flat_missing_targets,
                     &deleted_location_ages,
                     &acquire_write_lease,
                     &write_lease_attempted,
                     &write_lease_ec,
                     &write_lease](const std::vector<ErrorCode> &get_ecs,
                                   const LocationIdVector &loc_ids,
                                   size_t key_index,
                                   CacheLocationVector &locs,
                                   PropertyMap &upsert_property_map) -> LocationModifierResult {
        (void)upsert_property_map;
        if (acquire_write_lease && !write_lease_attempted) {
            std::tie(write_lease_ec, write_lease) = acquire_write_lease();
            write_lease_attempted = true;
        }
        if (write_lease_ec != EC_OK) {
            return {ModifierAction::MA_FAIL, std::vector<ErrorCode>(loc_ids.size(), write_lease_ec)};
        }
        std::vector<ErrorCode> modifier_ecs(loc_ids.size(), ErrorCode::EC_OK);
        if (loc_ids.size() != 1 || key_index >= flat_to_original_task_indices.size()) {
            modifier_ecs.assign(loc_ids.size(), ErrorCode::EC_ERROR);
            return {ModifierAction::MA_FAIL, std::move(modifier_ecs)};
        }

        const auto [original_key_index, original_task_index] = flat_to_original_task_indices[key_index];
        const auto &task = tasks_per_key[original_key_index][original_task_index];
        if (task.spec_names.empty() || std::any_of(task.spec_names.begin(),
                                                   task.spec_names.end(),
                                                   [](const std::string &name) { return name.empty(); })) {
            modifier_ecs[0] = ErrorCode::EC_BADARGS;
            return {ModifierAction::MA_SKIP, std::move(modifier_ecs)};
        }
        const ErrorCode ec = get_ecs.empty() ? ErrorCode::EC_ERROR : get_ecs[0];
        const std::string &loc_id = loc_ids[0];

        if (ec != ErrorCode::EC_OK) {
            if (ec == ErrorCode::EC_NOENT) {
                flat_missing_targets[key_index] = 1;
            }
            modifier_ecs[0] = ec == ErrorCode::EC_NOENT ? ErrorCode::EC_OK : ec;
            if (ec != ErrorCode::EC_NOENT) {
                KVCM_LOG_WARN("load location failed, key[%lu](%lu), location_id: %s, return %d",
                              original_key_index,
                              keys[original_key_index],
                              loc_id.c_str(),
                              ec);
            }
            return {ModifierAction::MA_SKIP, std::move(modifier_ecs)};
        }

        if (locs.empty() || !locs[0]) {
            flat_missing_targets[key_index] = 1;
            modifier_ecs[0] = ErrorCode::EC_OK;
            return {ModifierAction::MA_SKIP, std::move(modifier_ecs)};
        }

        std::uint64_t validated_total_size = 0;
        const bool old_specs_validated = locs[0]->GetValidatedTotalSize(validated_total_size);
        std::unordered_set<std::string> delete_spec_names(task.spec_names.begin(), task.spec_names.end());
        std::vector<LocationSpec> kept_specs;
        const size_t count = locs[0]->SpecCount();
        kept_specs.reserve(count);
        std::string uri_scratch;
        std::uint64_t deleted_specs_size = 0;
        for (size_t i = 0; i < count; ++i) {
            if (delete_spec_names.count(locs[0]->SpecName(i)) == 0) {
                kept_specs.push_back(locs[0]->CopyLocationSpec(i));
            } else {
                std::uint64_t size = 0;
                if (!locs[0]->TryGetSpecSize(i, size)) {
                    size = 0;
                    StandardUri::ExtractValidParamAs<std::uint64_t>(locs[0]->SpecUriView(i, uri_scratch), "size", size);
                }
                deleted_specs_size += size;
            }
        }
        if (kept_specs.size() == count) {
            return {ModifierAction::MA_SKIP, std::move(modifier_ecs)};
        }

        deletions[key_index] = {locs[0]->type(), kept_specs.empty(), deleted_specs_size};
        if (kept_specs.empty()) {
            if (!deleted_location_ages.empty() && locs[0]->create_time() > 0) {
                const int64_t now_us = TimestampUtil::GetCurrentTimeUs();
                if (now_us >= locs[0]->create_time()) {
                    deleted_location_ages[key_index] = now_us - locs[0]->create_time();
                }
            }
            return {ModifierAction::MA_DELETE, std::move(modifier_ecs)};
        }

        auto new_loc = std::make_shared<CacheLocation>(locs[0]->CloneMetadataWithoutSpecs());
        if (const InternedLocationId *interned_location_id = task.ResolvedInternedLocationId()) {
            new_loc->set_id(*interned_location_id, task.location_id_retained);
        }
        new_loc->set_location_specs(std::move(kept_specs));
        new_loc->set_spec_size(new_loc->SpecCount());
        if (old_specs_validated && deleted_specs_size <= validated_total_size) {
            new_loc->set_validated_total_size(validated_total_size - deleted_specs_size);
        }
        locs[0] = std::move(new_loc);
        return {ModifierAction::MA_OK, std::move(modifier_ecs)};
    };

    auto *service_metrics_collector = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(service_metrics_collector, MetaSearcherIndexerReadModifyWriteLocation);
    auto result =
        meta_indexer_->ReadModifyWriteLocation(request_context, flat_keys, flat_location_ids, modifier, true, false);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(service_metrics_collector, MetaSearcherIndexerReadModifyWriteLocation);

    // ReadModifyWriteLocation 返回 flat 维度结果，这里映射回原始 key/task 维度。
    bool malformed_result = result.per_location_error_codes.size() != flat_to_original_task_indices.size();
    if (malformed_result) {
        KVCM_LOG_ERROR("BatchDeleteLocationSpecs result size mismatch, tasks[%zu], results[%zu]",
                       flat_to_original_task_indices.size(),
                       result.per_location_error_codes.size());
    }
    for (size_t i = 0; i < flat_to_original_task_indices.size(); ++i) {
        const auto [original_key_index, original_task_index] = flat_to_original_task_indices[i];
        ErrorCode ec = ErrorCode::EC_MISMATCH;
        if (i < result.per_location_error_codes.size() && result.per_location_error_codes[i].size() == 1) {
            ec = result.per_location_error_codes[i][0];
        } else {
            malformed_result = true;
        }
        out_batch_results[original_key_index][original_task_index] = ec;
        if (out_missing_targets) {
            (*out_missing_targets)[original_key_index][original_task_index] = flat_missing_targets[i] != 0;
        }
    }

    // 只有实际删除了 specs 且 RMW 成功时，才扣减 storage usage。
    __int128 create_age_sum = 0;
    for (size_t i = 0; i < flat_to_original_task_indices.size(); ++i) {
        const auto [original_key_index, original_task_index] = flat_to_original_task_indices[i];
        if (out_batch_results[original_key_index][original_task_index] == ErrorCode::EC_OK &&
            deletions[i].type != DataStorageType::DATA_STORAGE_TYPE_UNKNOWN) {
            meta_indexer_->SubStorageUsageByType(deletions[i].type, deletions[i].bytes);
            if (location_delta && deletions[i].whole_location) {
                --*location_delta;
            }
            if (out_create_age_stats && deleted_location_ages[i] >= 0) {
                const int64_t age_us = deleted_location_ages[i];
                auto &stats = *out_create_age_stats;
                stats.min_us = stats.count == 0 ? age_us : std::min(stats.min_us, age_us);
                stats.max_us = std::max(stats.max_us, age_us);
                ++stats.count;
                create_age_sum += age_us;
            }
        }
    }
    if (out_create_age_stats && out_create_age_stats->count > 0) {
        out_create_age_stats->avg_us = static_cast<int64_t>(create_age_sum / out_create_age_stats->count);
    }

    if (result.ec != ErrorCode::EC_OK) {
        KVCM_LOG_WARN("meta_indexer_->ReadModifyWriteLocation failed, ec: %d", result.ec);
    }
    return malformed_result ? ErrorCode::EC_MISMATCH : result.ec;
}

ErrorCode MetaSearcher::BatchUpdateLocationStatus(RequestContext *request_context,
                                                  const KeyVector &keys,
                                                  const std::vector<std::vector<LocationUpdateTask>> &batch_tasks,
                                                  std::vector<std::vector<ErrorCode>> &out_batch_results) {

    if (keys.size() != batch_tasks.size()) {
        return EC_BADARGS;
    }
    out_batch_results.clear();
    out_batch_results.resize(keys.size());

    LocationIdsPerKey location_ids_per_key(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        location_ids_per_key[i].reserve(batch_tasks[i].size());
        for (const auto &task : batch_tasks[i]) {
            location_ids_per_key[i].push_back(task.location_id);
        }
    }

    // Per-key modifier: OK slots flip to new_status and report EC_OK so the
    // upsert ec eventually lands on them; NOENT slots are reported as EC_OK
    // (idempotent no-op); hard errors are surfaced verbatim per slot.
    auto modifier = [&keys, &batch_tasks](const std::vector<ErrorCode> &get_ecs,
                                          const LocationIdVector &loc_ids,
                                          size_t key_index,
                                          CacheLocationVector &locs,
                                          PropertyMap &upsert_property_map) -> LocationModifierResult {
        (void)upsert_property_map;
        std::vector<ErrorCode> modifier_ecs(loc_ids.size(), ErrorCode::EC_OK);
        bool updated = false;
        for (size_t loc_index = 0; loc_index < loc_ids.size(); ++loc_index) {
            const ErrorCode ec = get_ecs[loc_index];
            const std::string &loc_id = loc_ids[loc_index];
            if (ec != ErrorCode::EC_OK) {
                modifier_ecs[loc_index] = ec;
                if (ec != ErrorCode::EC_NOENT) {
                    KVCM_LOG_WARN("load location failed, key[%lu](%lu), location_id: %s, return %d",
                                  key_index,
                                  keys[key_index],
                                  loc_id.c_str(),
                                  ec);
                }
                continue;
            }
            updated = true;
            // COW: copy the location, modify the copy, replace the pointer
            auto new_loc = std::make_shared<CacheLocation>(*locs[loc_index]);
            new_loc->set_status(batch_tasks[key_index][loc_index].new_status);
            new_loc->set_location_spec_checksums(batch_tasks[key_index][loc_index].spec_checksums);
            locs[loc_index] = std::move(new_loc);
        }
        if (!updated) {
            // do not need to update status, skip and return ok
            return {ModifierAction::MA_SKIP, std::move(modifier_ecs)};
        }
        return {ModifierAction::MA_OK, std::move(modifier_ecs)};
    };

    auto *service_metrics_collector = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(service_metrics_collector, MetaSearcherIndexerReadModifyWriteLocation);
    auto result =
        meta_indexer_->ReadModifyWriteLocation(request_context, keys, location_ids_per_key, modifier, true, false);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(service_metrics_collector, MetaSearcherIndexerReadModifyWriteLocation);
    out_batch_results = std::move(result.per_location_error_codes);

    if (result.ec != ErrorCode::EC_OK) {
        KVCM_LOG_WARN("meta_indexer_->ReadModifyWriteLocation failed, ec: %d", result.ec);
    }
    return result.ec;
}

ErrorCode MetaSearcher::BatchCASLocationStatus(RequestContext *request_context,
                                               const KeyVector &keys,
                                               const std::vector<std::vector<LocationCASTask>> &batch_tasks,
                                               std::vector<std::vector<ErrorCode>> &out_batch_results,
                                               bool fill_missing_cache,
                                               LocationDeleteCheck delete_check) {

    if (keys.size() != batch_tasks.size()) {
        return EC_BADARGS;
    }
    out_batch_results.clear();
    out_batch_results.resize(keys.size());

    LocationIdsPerKey location_ids_per_key(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        location_ids_per_key[i].reserve(batch_tasks[i].size());
        for (const auto &task : batch_tasks[i]) {
            location_ids_per_key[i].push_back(task.location_id);
        }
    }

    // Per-key CAS modifier: OK slot whose status matches old_status flips to
    // new_status (slot ec EC_OK -> participates in upsert); status mismatch
    // yields EC_MISMATCH; NOENT is idempotent EC_OK; hard errors surface as-is.
    auto modifier = [&keys, &batch_tasks](const std::vector<ErrorCode> &get_ecs,
                                          const LocationIdVector &loc_ids,
                                          size_t key_index,
                                          CacheLocationVector &locs,
                                          PropertyMap &upsert_property_map) -> LocationModifierResult {
        (void)upsert_property_map;
        std::vector<ErrorCode> modifier_ecs(loc_ids.size(), ErrorCode::EC_OK);
        bool updated = false;
        for (size_t loc_index = 0; loc_index < loc_ids.size(); ++loc_index) {
            const ErrorCode ec = get_ecs[loc_index];
            const std::string &loc_id = loc_ids[loc_index];
            if (ec != ErrorCode::EC_OK) {
                modifier_ecs[loc_index] = ec;
                if (ec != ErrorCode::EC_NOENT) {
                    KVCM_LOG_WARN("load location failed, key[%lu](%lu), location_id: %s, return %d",
                                  key_index,
                                  keys[key_index],
                                  loc_id.c_str(),
                                  ec);
                }
                continue;
            }
            const auto &task = batch_tasks[key_index][loc_index];
            if ((task.expected_location && !locs[loc_index]->Equals(*task.expected_location)) ||
                (!task.expected_location_value.empty() &&
                 locs[loc_index]->ToJsonString() != task.expected_location_value) ||
                locs[loc_index]->status() != task.old_status) {
                modifier_ecs[loc_index] = ErrorCode::EC_MISMATCH;
            } else {
                updated = true;
                // COW: copy the location, modify the copy, replace the pointer
                auto new_loc = std::make_shared<CacheLocation>(*locs[loc_index]);
                new_loc->set_status(task.new_status);
                locs[loc_index] = std::move(new_loc);
            }
        }
        if (!updated) {
            // do not need to update status, skip and return ok
            return {ModifierAction::MA_SKIP, std::move(modifier_ecs)};
        }
        return {ModifierAction::MA_OK, std::move(modifier_ecs)};
    };

    auto *service_metrics_collector = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(service_metrics_collector, MetaSearcherIndexerReadModifyWriteLocation);
    auto result = meta_indexer_->ReadModifyWriteLocation(
        request_context, keys, location_ids_per_key, modifier, true, fill_missing_cache, delete_check);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(service_metrics_collector, MetaSearcherIndexerReadModifyWriteLocation);
    out_batch_results = std::move(result.per_location_error_codes);

    if (result.ec != ErrorCode::EC_OK) {
        KVCM_LOG_WARN("meta_indexer_->ReadModifyWriteLocation failed, ec: %d", result.ec);
    }
    return result.ec;
}

ErrorCode MetaSearcher::BatchCADLocationStatus(RequestContext *request_context,
                                               const KeyVector &keys,
                                               const std::vector<std::vector<LocationCADTask>> &batch_tasks,
                                               std::vector<std::vector<ErrorCode>> &out_batch_results) {
    if (keys.size() != batch_tasks.size()) {
        return EC_BADARGS;
    }
    out_batch_results.clear();
    out_batch_results.resize(keys.size());

    std::vector<std::vector<std::pair<DataStorageType, std::uint64_t>>> locs_sz(keys.size());
    LocationIdsPerKey location_ids_per_key(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        locs_sz[i].resize(batch_tasks[i].size());
        location_ids_per_key[i].reserve(batch_tasks[i].size());
        for (const auto &task : batch_tasks[i]) {
            location_ids_per_key[i].push_back(task.location_id);
        }
    }

    auto batch = BuildLocationDeleteBatch(keys, location_ids_per_key);
    if (!batch.targets.empty()) {
        std::vector<std::vector<LocationCADTask>> unique_tasks(batch.keys.size());
        for (const auto &target : batch.targets) {
            const auto &task = batch_tasks[target.input_key_index][target.input_location_index];
            auto &tasks = unique_tasks[target.key_index];
            if (target.location_index == tasks.size()) {
                tasks.push_back(task);
            } else if (tasks[target.location_index].expect_status != task.expect_status) {
                return RejectLocationDeleteBatch(location_ids_per_key, out_batch_results);
            }
        }
        std::vector<std::vector<ErrorCode>> results;
        const auto ec = BatchCADLocationStatus(request_context, batch.keys, unique_tasks, results);
        return RestoreLocationDeleteResults(batch, location_ids_per_key, ec, results, out_batch_results);
    }

    // Per-key CAD modifier: each slot is gated by a status match. Matching
    // OK slots stay EC_OK (delete will be dispatched, payload size captured
    // for usage replay); mismatches yield EC_MISMATCH; missing locations
    // retain EC_NOENT; hard errors surface verbatim.
    auto modifier = [&keys, &batch_tasks, &locs_sz](const std::vector<ErrorCode> &get_ecs,
                                                    const LocationIdVector &loc_ids,
                                                    size_t key_index,
                                                    CacheLocationVector &locs,
                                                    PropertyMap &upsert_property_map) -> LocationModifierResult {
        (void)upsert_property_map;
        std::vector<ErrorCode> modifier_ecs(loc_ids.size(), ErrorCode::EC_OK);
        bool updated = false;
        for (size_t loc_index = 0; loc_index < loc_ids.size(); ++loc_index) {
            const ErrorCode ec = get_ecs[loc_index];
            const std::string &loc_id = loc_ids[loc_index];
            if (ec != ErrorCode::EC_OK) {
                modifier_ecs[loc_index] = ec;
                if (ec != ErrorCode::EC_NOENT) {
                    KVCM_LOG_WARN("load location failed, key[%lu](%lu), location_id: %s, return %d",
                                  key_index,
                                  keys[key_index],
                                  loc_id.c_str(),
                                  ec);
                }
                continue;
            }
            if (!locs[loc_index] || locs[loc_index]->status() != batch_tasks[key_index][loc_index].expect_status) {
                modifier_ecs[loc_index] = ErrorCode::EC_MISMATCH;
                continue;
            }
            updated = true;
            // compute storage size before deletion for usage tracking
            const std::uint64_t sz = GetLocationSpecsSize(*locs[loc_index]);
            locs_sz[key_index][loc_index] = std::make_pair(locs[loc_index]->type(), sz);
        }
        if (!updated) {
            // do not need to update status, skip and return ok
            return {ModifierAction::MA_SKIP, std::move(modifier_ecs)};
        }
        return {ModifierAction::MA_DELETE, std::move(modifier_ecs)};
    };

    auto *service_metrics_collector = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(service_metrics_collector, MetaSearcherIndexerReadModifyWriteLocation);
    auto result =
        meta_indexer_->ReadModifyWriteLocation(request_context, keys, location_ids_per_key, modifier, true, false);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(service_metrics_collector, MetaSearcherIndexerReadModifyWriteLocation);
    out_batch_results = std::move(result.per_location_error_codes);

    // update the usage of each storage type
    for (std::size_t i = 0; i < keys.size(); ++i) {
        if (i >= out_batch_results.size()) {
            continue;
        }
        for (std::size_t j = 0; j < batch_tasks[i].size(); ++j) {
            if (j < out_batch_results[i].size() && out_batch_results[i][j] == ErrorCode::EC_OK) {
                meta_indexer_->SubStorageUsageByType(locs_sz[i][j].first, locs_sz[i][j].second);
            }
        }
    }

    if (result.ec != ErrorCode::EC_OK) {
        KVCM_LOG_WARN("meta_indexer_->ReadModifyWriteLocation failed, ec: %d", result.ec);
    }
    return result.ec;
}

ErrorCode MetaSearcher::BatchDeleteLocations(RequestContext *request_context,
                                             const KeyVector &keys,
                                             const LocationIdsPerKey &location_ids_per_key,
                                             std::vector<std::vector<ErrorCode>> &out_per_location_ec,
                                             const std::vector<std::vector<std::string>> &expected_location_values,
                                             bool adjust_storage_usage,
                                             bool adjust_reclaimed_key_count,
                                             bool maintenance_no_touch,
                                             bool force_delete_on_noent,
                                             const std::vector<std::vector<CacheLocationConstPtr>> *expected_locations,
                                             bool allow_whole_key_delete) {
    const bool check_expected_values = !expected_location_values.empty();
    const bool check_expected_locations = expected_locations != nullptr && !expected_locations->empty();
    if (check_expected_values && check_expected_locations) {
        return EC_BADARGS;
    }
    if (force_delete_on_noent &&
        (check_expected_values || check_expected_locations || maintenance_no_touch || adjust_storage_usage)) {
        KVCM_LOG_ERROR("BatchDeleteLocations incompatible force_delete_on_noent options, check_expected_values[%d] "
                       "maintenance_no_touch[%d] adjust_storage_usage[%d]",
                       check_expected_values || check_expected_locations,
                       maintenance_no_touch,
                       adjust_storage_usage);
        return RejectLocationDeleteBatch(location_ids_per_key, out_per_location_ec);
    }
    if (keys.size() != location_ids_per_key.size()) {
        return EC_BADARGS;
    }
    if (check_expected_values) {
        if (expected_location_values.size() != location_ids_per_key.size()) {
            return EC_BADARGS;
        }
        for (size_t i = 0; i < location_ids_per_key.size(); ++i) {
            if (expected_location_values[i].size() != location_ids_per_key[i].size()) {
                return EC_BADARGS;
            }
        }
    }
    if (check_expected_locations) {
        if (expected_locations->size() != location_ids_per_key.size()) {
            return EC_BADARGS;
        }
        for (size_t i = 0; i < location_ids_per_key.size(); ++i) {
            if ((*expected_locations)[i].size() != location_ids_per_key[i].size()) {
                return EC_BADARGS;
            }
        }
    }
    out_per_location_ec.clear();
    out_per_location_ec.resize(keys.size());

    const LocationDeleteBatch batch = BuildLocationDeleteBatch(keys, location_ids_per_key);
    if (!batch.targets.empty()) {
        LocationIdsPerKey unique_ids(batch.keys.size());
        std::vector<std::vector<std::string>> unique_values(check_expected_values ? batch.keys.size() : 0);
        std::vector<std::vector<CacheLocationConstPtr>> unique_locations(check_expected_locations ? batch.keys.size()
                                                                                                  : 0);
        for (const LocationDeleteBatch::Target &target : batch.targets) {
            const LocationId &id = location_ids_per_key[target.input_key_index][target.input_location_index];
            LocationIdVector &ids = unique_ids[target.key_index];
            if (target.location_index == ids.size()) {
                ids.push_back(id);
                if (check_expected_values) {
                    unique_values[target.key_index].push_back(
                        expected_location_values[target.input_key_index][target.input_location_index]);
                }
                if (check_expected_locations) {
                    unique_locations[target.key_index].push_back(
                        (*expected_locations)[target.input_key_index][target.input_location_index]);
                }
            } else if (check_expected_values &&
                       unique_values[target.key_index][target.location_index] !=
                           expected_location_values[target.input_key_index][target.input_location_index]) {
                return RejectLocationDeleteBatch(location_ids_per_key, out_per_location_ec);
            } else if (check_expected_locations) {
                const auto &lhs = unique_locations[target.key_index][target.location_index];
                const auto &rhs = (*expected_locations)[target.input_key_index][target.input_location_index];
                if (static_cast<bool>(lhs) != static_cast<bool>(rhs) || (lhs && !lhs->Equals(*rhs))) {
                    return RejectLocationDeleteBatch(location_ids_per_key, out_per_location_ec);
                }
            }
        }
        std::vector<std::vector<ErrorCode>> results;
        const ErrorCode ec = BatchDeleteLocations(request_context,
                                                  batch.keys,
                                                  unique_ids,
                                                  results,
                                                  unique_values,
                                                  adjust_storage_usage,
                                                  adjust_reclaimed_key_count,
                                                  maintenance_no_touch,
                                                  force_delete_on_noent,
                                                  check_expected_locations ? &unique_locations : nullptr,
                                                  allow_whole_key_delete);
        return RestoreLocationDeleteResults(batch, location_ids_per_key, ec, results, out_per_location_ec);
    }

    std::vector<std::vector<std::pair<DataStorageType, std::uint64_t>>> locs_sz(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        locs_sz[i].resize(location_ids_per_key[i].size());
    }

    auto modifier = [&keys,
                     &locs_sz,
                     &expected_location_values,
                     expected_locations,
                     check_expected_values,
                     check_expected_locations,
                     force_delete_on_noent](const std::vector<ErrorCode> &get_ecs,
                                            const LocationIdVector &loc_ids,
                                            size_t key_index,
                                            CacheLocationVector &locs,
                                            PropertyMap & /*upsert_property_map*/) -> LocationModifierResult {
        std::vector<ErrorCode> modifier_ecs(loc_ids.size(), ErrorCode::EC_OK);
        bool any_to_delete = false;
        for (size_t k = 0; k < loc_ids.size(); ++k) {
            const ErrorCode ec = get_ecs[k];
            if (force_delete_on_noent && ec == ErrorCode::EC_NOENT && !loc_ids[k].empty()) {
                // A failed add may have reached persistent storage before the cache insert failed.
                modifier_ecs[k] = ErrorCode::EC_OK;
                any_to_delete = true;
                continue;
            }
            if (ec == ErrorCode::EC_NOENT || loc_ids[k].empty()) {
                modifier_ecs[k] = (ec != ErrorCode::EC_OK) ? ec : ErrorCode::EC_NOENT;
                continue;
            }
            if (ec != ErrorCode::EC_OK) {
                KVCM_LOG_WARN("location load failed, key[%lu](%lu), loc_id: %s, return %d",
                              key_index,
                              keys[key_index],
                              loc_ids[k].c_str(),
                              ec);
                modifier_ecs[k] = ec;
                continue;
            }
            if ((check_expected_values &&
                 (!locs[k] || locs[k]->ToJsonString() != expected_location_values[key_index][k])) ||
                (check_expected_locations && (!locs[k] || !(*expected_locations)[key_index][k] ||
                                              !locs[k]->Equals(*(*expected_locations)[key_index][k])))) {
                // The stable location id was refreshed after the cleanup
                // scan. Treat the old delete request as stale.
                modifier_ecs[k] = ErrorCode::EC_MISMATCH;
                continue;
            }
            any_to_delete = true;
            const std::uint64_t sz = GetLocationSpecsSize(*locs[k]);
            locs_sz[key_index][k] = std::make_pair(locs[k]->type(), sz);
        }
        if (!any_to_delete) {
            return {ModifierAction::MA_SKIP, std::move(modifier_ecs)};
        }
        return {ModifierAction::MA_DELETE, std::move(modifier_ecs)};
    };

    ServiceMetricsCollector *service_metrics_collector =
        dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(service_metrics_collector, MetaSearcherIndexerReadModifyWriteLocation);
    MetaIndexer::LocationResult result =
        maintenance_no_touch
            ? meta_indexer_->ReadModifyWriteLocationsForMaintenance(request_context,
                                                                    keys,
                                                                    location_ids_per_key,
                                                                    modifier,
                                                                    adjust_reclaimed_key_count,
                                                                    allow_whole_key_delete)
            : meta_indexer_->ReadModifyWriteLocation(
                  request_context, keys, location_ids_per_key, modifier, adjust_reclaimed_key_count, false);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(service_metrics_collector, MetaSearcherIndexerReadModifyWriteLocation);
    out_per_location_ec = std::move(result.per_location_error_codes);

    if (adjust_storage_usage) {
        for (size_t i = 0; i < keys.size(); ++i) {
            if (i >= out_per_location_ec.size()) {
                continue;
            }
            for (size_t k = 0; k < location_ids_per_key[i].size(); ++k) {
                if (k >= out_per_location_ec[i].size()) {
                    continue;
                }
                if (out_per_location_ec[i][k] == ErrorCode::EC_OK && !location_ids_per_key[i][k].empty()) {
                    meta_indexer_->SubStorageUsageByType(locs_sz[i][k].first, locs_sz[i][k].second);
                }
            }
        }
    }

    if (result.ec != ErrorCode::EC_OK &&
        !(force_delete_on_noent && IsExpectedForceDeleteError(result.ec, location_ids_per_key, out_per_location_ec))) {
        KVCM_LOG_WARN("meta_indexer_->ReadModifyWriteLocation failed, ec: %d", result.ec);
    }
    return result.ec;
}

ErrorCode
MetaSearcher::VisitAllLocations(RequestContext *request_context, size_t scan_batch_size, LocationVisitor visitor) {
    if (!visitor) {
        return EC_BADARGS;
    }
    if (scan_batch_size == 0) {
        scan_batch_size = 1000;
    }

    bool has_failure = false;
    std::string cursor = SCAN_BASE_CURSOR;
    do {
        std::string next_cursor;
        KeyVector keys;
        if (auto ec = meta_indexer_->Scan(request_context, cursor, scan_batch_size, next_cursor, keys); ec != EC_OK) {
            KVCM_LOG_WARN("VisitAllLocations: scan failed, ec %d", ec);
            return ec;
        }
        if (!keys.empty()) {
            CacheLocationMapVector location_maps;
            auto get_result = meta_indexer_->GetLocations(request_context, keys, location_maps);
            if (get_result.ec != EC_OK && get_result.ec != EC_PARTIAL_OK) {
                KVCM_LOG_WARN("VisitAllLocations: GetLocations failed, ec %d", get_result.ec);
                return get_result.ec;
            }
            if (get_result.ec == EC_PARTIAL_OK) {
                has_failure = true;
            }
            for (size_t i = 0; i < keys.size(); ++i) {
                if (i >= location_maps.size() || i >= get_result.error_codes.size() ||
                    get_result.error_codes[i] != EC_OK) {
                    has_failure = true;
                    continue;
                }
                for (const auto &[location_id, location] : location_maps[i]) {
                    if (location) {
                        visitor(keys[i], location_id, *location);
                    }
                }
            }
        }
        cursor = next_cursor;
    } while (cursor != SCAN_BASE_CURSOR);

    return has_failure ? EC_PARTIAL_OK : EC_OK;
}

ErrorCode MetaSearcher::CleanupLocationsByPredicate(RequestContext *request_context,
                                                    DataStorageType storage_type,
                                                    size_t scan_batch_size,
                                                    LocationCleanupPredicate should_delete,
                                                    std::function<bool()> should_abort,
                                                    AcquireMetadataWriteLeaseFunc acquire_cleanup_lease) {
    if (!should_delete) {
        return EC_BADARGS;
    }
    if (scan_batch_size == 0) {
        scan_batch_size = 1000;
    }

    bool has_failure = false;
    std::string cursor = SCAN_BASE_CURSOR;
    do {
        if (should_abort && should_abort()) {
            KVCM_LOG_INFO("CleanupLocationsByPredicate: aborted by caller");
            return EC_OK;
        }
        std::string next_cursor;
        KeyVector keys;
        if (auto ec = meta_indexer_->Scan(request_context, cursor, scan_batch_size, next_cursor, keys); ec != EC_OK) {
            KVCM_LOG_WARN("CleanupLocationsByPredicate: scan failed, ec %d", ec);
            return ec;
        }
        if (!keys.empty()) {
            CacheLocationMapVector location_maps;
            auto get_result = meta_indexer_->GetLocations(request_context, keys, location_maps);
            if (get_result.ec != EC_OK && get_result.ec != EC_PARTIAL_OK) {
                KVCM_LOG_WARN("CleanupLocationsByPredicate: GetLocations failed, ec %d", get_result.ec);
                return get_result.ec;
            }
            if (get_result.ec == EC_PARTIAL_OK) {
                has_failure = true;
            }
            LocationIdsPerKey delete_location_ids(keys.size());
            std::vector<std::vector<std::string>> expected_location_values(keys.size());
            bool has_deletes = false;
            for (size_t i = 0; i < keys.size(); ++i) {
                if (i >= location_maps.size() || i >= get_result.error_codes.size() ||
                    get_result.error_codes[i] != EC_OK) {
                    has_failure = true;
                    continue;
                }
                for (const auto &[location_id, location] : location_maps[i]) {
                    if (!location || location->type() != storage_type) {
                        continue;
                    }
                    if (should_delete(keys[i], location_id, *location)) {
                        delete_location_ids[i].push_back(location_id);
                        expected_location_values[i].push_back(location->ToJsonString());
                        has_deletes = true;
                    }
                }
            }
            if (has_deletes) {
                // Callers without a lifecycle lease historically cancel only at
                // scan-batch boundaries.  Lease-aware cleanup rechecks here so
                // a lifecycle change during the scan cannot reach the delete.
                if (acquire_cleanup_lease && should_abort && should_abort()) {
                    KVCM_LOG_INFO("CleanupLocationsByPredicate: aborted before delete");
                    return EC_OK;
                }
                if (acquire_cleanup_lease) {
                    auto [lease_ec, cleanup_lease] = acquire_cleanup_lease();
                    if (lease_ec == EC_MISMATCH || lease_ec == EC_NODE_NOT_REGISTERED ||
                        lease_ec == EC_INSTANCE_NOT_EXIST) {
                        KVCM_LOG_INFO("CleanupLocationsByPredicate: lifecycle changed before delete, ec %d", lease_ec);
                        return EC_OK;
                    }
                    if (lease_ec != EC_OK) {
                        KVCM_LOG_WARN("CleanupLocationsByPredicate: failed to acquire cleanup lease, ec %d", lease_ec);
                        return lease_ec;
                    }

                    KeyVector delete_keys;
                    LocationIdsPerKey compact_location_ids;
                    std::vector<std::vector<std::string>> compact_expected_values;
                    delete_keys.reserve(keys.size());
                    compact_location_ids.reserve(keys.size());
                    compact_expected_values.reserve(keys.size());
                    for (size_t i = 0; i < keys.size(); ++i) {
                        if (delete_location_ids[i].empty()) {
                            continue;
                        }
                        delete_keys.push_back(keys[i]);
                        compact_location_ids.push_back(std::move(delete_location_ids[i]));
                        compact_expected_values.push_back(std::move(expected_location_values[i]));
                    }
                    std::vector<std::vector<ErrorCode>> per_location_ec;
                    const ErrorCode delete_ec = BatchDeleteLocations(request_context,
                                                                     delete_keys,
                                                                     compact_location_ids,
                                                                     per_location_ec,
                                                                     compact_expected_values,
                                                                     /*adjust_storage_usage=*/true,
                                                                     /*adjust_reclaimed_key_count=*/true,
                                                                     /*maintenance_no_touch=*/false,
                                                                     /*force_delete_on_noent=*/false);
                    if (delete_ec != EC_OK) {
                        has_failure = true;
                    }
                    for (const auto &per_key_ec : per_location_ec) {
                        for (const ErrorCode location_ec : per_key_ec) {
                            if (location_ec != EC_OK && location_ec != EC_NOENT && location_ec != EC_MISMATCH) {
                                has_failure = true;
                            }
                        }
                    }
                } else {
                    if (!submit_del_req_func_) {
                        KVCM_LOG_WARN("CleanupLocationsByPredicate: reclaimer submit callback is unavailable");
                        return EC_ERROR;
                    }
                    submit_del_req_func_(keys, delete_location_ids, expected_location_values, true);
                }
            }
        }
        cursor = next_cursor;
    } while (cursor != SCAN_BASE_CURSOR);

    return has_failure ? EC_PARTIAL_OK : EC_OK;
}

ErrorCode MetaSearcher::CleanupLocationsByHost(RequestContext *request_context,
                                               const std::string &host_suffix,
                                               DataStorageType storage_type,
                                               size_t scan_batch_size,
                                               std::function<bool()> should_abort,
                                               AcquireMetadataWriteLeaseFunc acquire_cleanup_lease) {
    if (host_suffix.empty()) {
        return EC_BADARGS;
    }
    if (scan_batch_size == 0) {
        scan_batch_size = 1000;
    }

    bool has_failure = false;
    std::string cursor = SCAN_BASE_CURSOR;
    do {
        if (should_abort && should_abort()) {
            KVCM_LOG_INFO("CleanupLocationsByHost: aborted by caller (host_suffix=%s)", host_suffix.c_str());
            return EC_OK;
        }
        std::string next_cursor;
        KeyVector keys;
        if (auto ec = meta_indexer_->Scan(request_context, cursor, scan_batch_size, next_cursor, keys); ec != EC_OK) {
            KVCM_LOG_WARN("CleanupLocationsByHost: scan failed, ec %d", ec);
            has_failure = true;
            break;
        }
        if (!keys.empty()) {
            CacheLocationMapVector location_maps;
            auto get_result = meta_indexer_->GetLocations(request_context, keys, location_maps);
            if (get_result.ec == EC_OK || get_result.ec == EC_PARTIAL_OK) {
                if (get_result.ec == EC_PARTIAL_OK) {
                    has_failure = true;
                }
                LocationIdsPerKey delete_loc_ids(keys.size());
                std::vector<std::vector<std::string>> expected_location_values(keys.size());
                bool has_any_location = false;
                for (size_t i = 0; i < keys.size(); ++i) {
                    if (get_result.ec == EC_PARTIAL_OK && get_result.error_codes[i] != EC_OK) {
                        continue;
                    }
                    for (const auto &kv : location_maps[i]) {
                        const std::string &loc_id = kv.first;
                        if (!kv.second) {
                            has_failure = true;
                            continue;
                        }
                        const CacheLocation &loc = *kv.second;
                        if (loc.type() == storage_type && loc_id.size() >= host_suffix.size() &&
                            loc_id.compare(loc_id.size() - host_suffix.size(), host_suffix.size(), host_suffix) == 0) {
                            delete_loc_ids[i].push_back(loc_id);
                            expected_location_values[i].push_back(loc.ToJsonString());
                            has_any_location = true;
                        }
                    }
                }
                if (has_any_location) {
                    MetadataWriteLease cleanup_lease;
                    if (acquire_cleanup_lease) {
                        auto [lease_ec, lease] = acquire_cleanup_lease();
                        if (lease_ec == EC_MISMATCH) {
                            KVCM_LOG_INFO("CleanupLocationsByHost: lifecycle changed before delete "
                                          "(host_suffix=%s)",
                                          host_suffix.c_str());
                            return EC_OK;
                        }
                        if (lease_ec != EC_OK) {
                            KVCM_LOG_WARN("CleanupLocationsByHost: failed to acquire cleanup lease, ec %d", lease_ec);
                            return lease_ec;
                        }
                        cleanup_lease = std::move(lease);
                    } else if (should_abort && should_abort()) {
                        KVCM_LOG_INFO("CleanupLocationsByHost: aborted before delete (host_suffix=%s)",
                                      host_suffix.c_str());
                        return EC_OK;
                    }
                    KeyVector delete_keys;
                    LocationIdsPerKey compact_delete_loc_ids;
                    std::vector<std::vector<std::string>> compact_expected_location_values;
                    delete_keys.reserve(keys.size());
                    compact_delete_loc_ids.reserve(keys.size());
                    compact_expected_location_values.reserve(keys.size());
                    for (size_t i = 0; i < keys.size(); ++i) {
                        if (delete_loc_ids[i].empty()) {
                            continue;
                        }
                        delete_keys.push_back(keys[i]);
                        compact_delete_loc_ids.push_back(std::move(delete_loc_ids[i]));
                        compact_expected_location_values.push_back(std::move(expected_location_values[i]));
                    }
                    std::vector<std::vector<ErrorCode>> per_location_ec;
                    const ErrorCode del_ec = BatchDeleteLocations(request_context,
                                                                  delete_keys,
                                                                  compact_delete_loc_ids,
                                                                  per_location_ec,
                                                                  compact_expected_location_values,
                                                                  /*adjust_storage_usage=*/true,
                                                                  /*adjust_reclaimed_key_count=*/true,
                                                                  /*maintenance_no_touch=*/false,
                                                                  /*force_delete_on_noent=*/false);
                    if (del_ec != EC_OK) {
                        KVCM_LOG_WARN("CleanupLocationsByHost: BatchDeleteLocations failed, ec %d", del_ec);
                        has_failure = true;
                    } else {
                        for (size_t i = 0; i < per_location_ec.size(); ++i) {
                            for (const auto &loc_ec : per_location_ec[i]) {
                                if (loc_ec != EC_OK && loc_ec != EC_NOENT && loc_ec != EC_MISMATCH) {
                                    KVCM_LOG_WARN(
                                        "CleanupLocationsByHost: delete location failed for key index %zu, ec %d",
                                        i,
                                        loc_ec);
                                    has_failure = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            } else {
                KVCM_LOG_WARN("CleanupLocationsByHost: GetLocations failed, ec %d", get_result.ec);
                has_failure = true;
            }
        }
        cursor = next_cursor;
    } while (cursor != SCAN_BASE_CURSOR);

    return has_failure ? EC_PARTIAL_OK : EC_OK;
}

} // namespace kv_cache_manager
