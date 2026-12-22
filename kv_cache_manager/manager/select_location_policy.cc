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

bool CoversAllSpecs(const CacheLocation &location, const std::vector<std::string> &names) {
    return std::all_of(names.begin(), names.end(), [&location](const std::string &name) {
        for (size_t i = 0; i < location.SpecCount(); ++i) {
            if (location.SpecName(i) == name) {
                return true;
            }
        }
        return false;
    });
}

std::pair<std::string_view, int64_t> GetSpecHostPort(const CacheLocation &location, std::string &scratch) {
    std::string_view host;
    if (location.TryGetSpecHostName(0, host)) {
        return {host, 0};
    }
    return StandardUri::ExtractHostPortOrEmpty(location.SpecUriView(0, scratch));
}
} // namespace

void SelectLocationPolicy::PreclassifyDraining(const std::vector<const CacheLocation *> &locations) {
    if (!classify_draining_batch_ || locations.empty()) {
        return;
    }
    std::vector<std::vector<bool>> flags;
    classify_draining_batch_(locations, flags);
    if (flags.size() != locations.size()) {
        return; // 形状不符：不缓存，访问器退回逐个判定
    }
    for (std::size_t i = 0; i < locations.size(); ++i) {
        if (locations[i] == nullptr) {
            continue;
        }
        if (flags[i].size() != locations[i]->SpecCount()) {
            flags[i].assign(locations[i]->SpecCount(), false);
        }
        draining_cache_[locations[i]->id()] = std::move(flags[i]);
    }
}

const std::vector<bool> *SelectLocationPolicy::EnsureDrainingFlags(const CacheLocation &location) const {
    const auto cached = draining_cache_.find(location.id());
    if (cached != draining_cache_.end() && cached->second.size() == location.SpecCount()) {
        return &cached->second;
    }
    std::vector<bool> flags;
    if (classify_draining_batch_) {
        // 未预分类的入口（如 host cache 路径）退回单元素批量调用，语义一致。
        const std::vector<const CacheLocation *> one{&location};
        std::vector<std::vector<bool>> out;
        classify_draining_batch_(one, out);
        if (out.size() == 1) {
            flags = std::move(out[0]);
        }
    } else if (is_draining_location_) {
        is_draining_location_(location, &flags);
    }
    if (flags.size() != location.SpecCount()) {
        flags.assign(location.SpecCount(), false); // 判定不了：保守方向是不动手
    }
    // unordered_map 插入不会失效已有元素的引用，故返回指针在后续插入后仍有效。
    std::vector<bool> &slot = draining_cache_[location.id()];
    slot = std::move(flags);
    return &slot;
}

bool SelectLocationPolicy::IsDrainingForRead(const CacheLocation &location) const {
    if (!classify_draining_batch_ && !is_draining_location_) {
        return false;
    }
    const std::vector<bool> *flags = EnsureDrainingFlags(location);
    return std::any_of(flags->begin(), flags->end(), [](bool draining) { return draining; });
}

bool SelectLocationPolicy::DrainingSpecFlags(const CacheLocation &location, std::vector<bool> &out_flags) const {
    if (!classify_draining_batch_ && !is_draining_location_) {
        out_flags.assign(location.SpecCount(), false);
        return false;
    }
    const std::vector<bool> *flags = EnsureDrainingFlags(location);
    out_flags = *flags;
    return std::any_of(out_flags.begin(), out_flags.end(), [](bool draining) { return draining; });
}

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
        if (CoversAllSpecs(*kv.second, requested_spec_names)) {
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
        if (CoversAllSpecs(*kv.second, requested_spec_names)) {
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
    if (!location.HasSpecs()) {
        return 0;
    }
    std::string scratch;
    const std::pair<std::string_view, int64_t> host_port = GetSpecHostPort(location, scratch);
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
    if (!candidate.HasSpecs() || !reference.HasSpecs()) {
        return candidate.HasSpecs() == reference.HasSpecs();
    }
    std::string candidate_scratch;
    std::string reference_scratch;
    return GetSpecHostPort(candidate, candidate_scratch) == GetSpecHostPort(reference, reference_scratch);
}

} // namespace kv_cache_manager
