#include "select_location_policy.h"

#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kv_cache_manager/common/standard_uri.h"

namespace kv_cache_manager {

namespace {
bool IsExcludedFromWriteCount(CacheLocationStatus status) {
    return status == CacheLocationStatus::CLS_NOT_FOUND || status == CacheLocationStatus::CLS_DELETING;
}
} // namespace

CacheLocationConstPtr WeightSLPolicy::SelectForMatch(CacheLocationValueView locations,
                                                     CheckLocDataExistFunc check_loc_data_exist,
                                                     std::vector<std::string> &out_prune_loc_ids) const {
    CacheLocationConstPtr first_location;
    int32_t first_weight = 0;
    bool selecting_draining = true;
    std::vector<CacheLocationConstPtr> serving_locations;
    std::vector<uint32_t> weights;
    out_prune_loc_ids.clear();
    for (const CacheLocationConstPtr &location : locations) {
        if (!location || location->status() != CacheLocationStatus::CLS_SERVING) {
            continue;
        }
        if (check_loc_data_exist && !check_loc_data_exist(*location)) {
            if (!IsEventReportStorageType(location->type())) {
                out_prune_loc_ids.emplace_back(location->id());
            }
            continue;
        }
        const int32_t weight = GetWeight(*location);
        if (weight <= 0) {
            continue;
        }
        const bool draining = IsDrainingForRead(*location);
        if (draining && !selecting_draining) {
            continue;
        }
        if (!draining && selecting_draining) {
            // A readable normal replica supersedes the draining fallback pool.
            first_location.reset();
            serving_locations.clear();
            weights.clear();
            selecting_draining = false;
        }
        if (!first_location) {
            first_location = location;
            first_weight = weight;
            continue;
        }
        if (serving_locations.empty()) {
            serving_locations.reserve(locations.size());
            weights.reserve(locations.size());
            serving_locations.push_back(first_location);
            weights.push_back(first_weight);
        }
        serving_locations.push_back(location);
        weights.push_back(weight);
    }
    if (!first_location) {
        return std::make_shared<CacheLocation>();
    }
    if (serving_locations.empty()) {
        return first_location;
    }
    thread_local std::mt19937 rng(std::random_device{}());
    std::discrete_distribution<uint32_t> dist(weights.begin(), weights.end());
    return serving_locations[dist(rng)];
}

bool WeightSLPolicy::ExistsForWrite(const CacheLocationMap &location_map,
                                    CheckLocDataExistFunc check_loc_data_exist,
                                    std::vector<std::string> &out_prune_loc_ids) const {
    bool exists = false;
    out_prune_loc_ids.clear();
    for (const auto &kv : location_map) {
        if (!kv.second || IsExcludedFromWriteCount(kv.second->status())) {
            continue;
        }
        if (kv.second->status() == CacheLocationStatus::CLS_SERVING && check_loc_data_exist &&
            !check_loc_data_exist(*kv.second)) {
            if (!IsEventReportStorageType(kv.second->type())) {
                out_prune_loc_ids.emplace_back(kv.first);
            }
            continue;
        }
        if (!exists && GetWeight(*kv.second) > 0) {
            exists = true;
        }
    }
    return exists;
}

bool WeightSLPolicy::ExistsForWrite(const CacheLocationMap &location_map,
                                    const std::vector<std::string> &requested_spec_names,
                                    CheckLocDataExistFunc check_loc_data_exist,
                                    std::vector<std::string> &out_prune_loc_ids) const {
    // If no specific spec names requested, fall back to block-level check
    if (requested_spec_names.empty()) {
        return ExistsForWrite(location_map, check_loc_data_exist, out_prune_loc_ids);
    }
    // Check if any single eligible location covers all requested specs.
    // Use linear search on location_specs (typically 2-4 elements) instead of
    // building a hash set — avoids heap allocation and string copies.
    bool exists = false;
    out_prune_loc_ids.clear();
    for (const auto &kv : location_map) {
        if (!kv.second || IsExcludedFromWriteCount(kv.second->status())) {
            continue;
        }
        if (kv.second->status() == CacheLocationStatus::CLS_SERVING && check_loc_data_exist &&
            !check_loc_data_exist(*kv.second)) {
            if (!IsEventReportStorageType(kv.second->type())) {
                out_prune_loc_ids.emplace_back(kv.first);
            }
            continue;
        }
        if (exists) {
            continue;
        }
        if (GetWeight(*kv.second) <= 0) {
            continue;
        }
        const auto &loc_specs = kv.second->location_specs();
        bool covers_all = std::all_of(
            requested_spec_names.begin(), requested_spec_names.end(), [&loc_specs](const std::string &name) {
                return std::any_of(
                    loc_specs.begin(), loc_specs.end(), [&name](const auto &spec) { return spec.name() == name; });
            });
        if (covers_all) {
            exists = true;
        }
    }
    return exists;
}

bool WeightSLPolicy::ExistsForWriteWithMinCount(const CacheLocationMap &location_map,
                                                int32_t min_count,
                                                const std::vector<std::string> &requested_spec_names,
                                                CheckLocDataExistFunc check_loc_data_exist,
                                                std::vector<std::string> &out_prune_loc_ids) const {
    out_prune_loc_ids.clear();
    int32_t count = 0;
    for (const auto &kv : location_map) {
        if (!kv.second || IsExcludedFromWriteCount(kv.second->status())) {
            continue;
        }
        if (check_loc_data_exist && kv.second->status() == CacheLocationStatus::CLS_SERVING &&
            !check_loc_data_exist(*kv.second)) {
            if (!IsEventReportStorageType(kv.second->type())) {
                out_prune_loc_ids.emplace_back(kv.first);
            }
            continue;
        }
        if (count >= min_count) {
            continue;
        }
        if (GetWeight(*kv.second) == 0) {
            continue;
        }
        const auto &loc_specs = kv.second->location_specs();
        bool covers_all = std::all_of(
            requested_spec_names.begin(), requested_spec_names.end(), [&loc_specs](const std::string &name) {
                return std::any_of(
                    loc_specs.begin(), loc_specs.end(), [&name](const auto &spec) { return spec.name() == name; });
            });
        if (covers_all) {
            ++count;
        }
    }
    return count >= min_count;
}

uint32_t StaticWeightSLPolicy::GetWeight(const CacheLocation &location) const {
    const DataStorageType type = location.type();
    uint32_t weight = StorageTypeWeights::DEFAULT;
    // 如果枚举值对应数组索引可用，就直接取
    if (static_cast<size_t>(type) < std::size(storage_weights_)) {
        weight = storage_weights_[static_cast<size_t>(type)];
    }
    return weight;
}

uint32_t NamedStorageWeightedSLPolicy::GetWeight(const CacheLocation &location) const {
    if (location.location_specs().empty()) {
        return 0;
    }
    const std::pair<std::string_view, int64_t> host_port =
        StandardUri::ExtractHostPortOrEmpty(location.location_specs().front().uri());
    const WeightMap::const_iterator iter =
        host_port.second == 0 ? weight_map_.find(host_port.first)
                              : weight_map_.find(std::string(host_port.first) + ":" + std::to_string(host_port.second));
    return iter == weight_map_.end() ? 0 : iter->second;
}

bool SelectLocationPolicy::IsSameDataStorage(const CacheLocation &candidate, const CacheLocation &reference) const {
    if (&candidate == &reference) {
        return true;
    }
    if (candidate.type() != reference.type()) {
        return false;
    }
    if (candidate.location_specs().empty() || reference.location_specs().empty()) {
        return candidate.location_specs().empty() == reference.location_specs().empty();
    }
    return StandardUri::ExtractHostPortOrEmpty(candidate.location_specs().front().uri()) ==
           StandardUri::ExtractHostPortOrEmpty(reference.location_specs().front().uri());
}

} // namespace kv_cache_manager
