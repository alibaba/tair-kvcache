#pragma once

#include <algorithm>
#include <array>
#include <functional>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>

#include "src/master/meta/cache_location.h"

namespace kv_cache_manager {

using CheckLocDataExistFunc = std::function<bool(const CacheLocation &loc)>;

class SelectLocationPolicy {
public:
    using IsDrainingSpecFunc = std::function<bool(DataStorageType, const LocationSpec &)>;
    // Read preference only: draining replicas remain valid for fallback and are not pruned.
    void SetIsDrainingSpecFunc(IsDrainingSpecFunc check) { is_draining_spec_ = std::move(check); }
    bool IsDrainingForRead(DataStorageType type, const LocationSpec &spec) const {
        return is_draining_spec_ && is_draining_spec_(type, spec);
    }
    using DrainingSpecsFunc = std::function<std::vector<int64_t>(const CacheLocation &)>;
    void SetDrainingSpecsFunc(DrainingSpecsFunc fn) {
        draining_specs_ = std::move(fn);
        draining_cache_.clear();
    }
    bool HasDrainingReadPreference() const { return bool(draining_specs_) || bool(is_draining_spec_); }
    bool IsDrainingForRead(const CacheLocation &location, size_t index) const {
        if (!HasDrainingReadPreference())
            return false;
        auto it = draining_cache_.find(&location);
        if (it == draining_cache_.end()) {
            std::vector<int64_t> deadlines;
            if (draining_specs_)
                deadlines = draining_specs_(location);
            else {
                for (size_t i = 0; i < location.SpecCount(); ++i)
                    deadlines.push_back(IsDrainingForRead(location.type(), location.CopyLocationSpec(i)) ? -1 : 0);
            }
            it = draining_cache_.emplace(&location, std::move(deadlines)).first;
        }
        return index < it->second.size() && it->second[index] != 0;
    }
    bool IsDrainingForRead(const CacheLocation &location) const {
        if (!HasDrainingReadPreference())
            return false;
        for (size_t i = 0; i < location.SpecCount(); ++i)
            if (IsDrainingForRead(location, i))
                return true;
        return false;
    }
    void ClearDrainingReadCache() const { draining_cache_.clear(); }

    // for match : select best location
    virtual CacheLocationConstPtr SelectForMatch(CacheLocationValueView locations,
                                                 CheckLocDataExistFunc check_loc_data_exist,
                                                 std::vector<std::string> &out_prune_loc_ids) const = 0;

    // for write : return true if exists means that not need write again
    virtual bool ExistsForWrite(const CacheLocationMap &location_map,
                                CheckLocDataExistFunc check_loc_data_exist,
                                std::vector<std::string> &out_prune_loc_ids) const = 0;
    // For spec-group writes, returns true if one eligible location covers all requested specs.
    virtual bool ExistsForWrite(const CacheLocationMap &location_map,
                                const std::vector<std::string> &requested_spec_names,
                                CheckLocDataExistFunc check_loc_data_exist,
                                std::vector<std::string> &out_prune_loc_ids) const = 0;

    // Returns true if candidate belongs to the same data storage
    // as reference (same type and first spec's host and port).
    bool IsSameDataStorage(const CacheLocation &candidate, const CacheLocation &reference) const;

    virtual ~SelectLocationPolicy() = default;

private:
    IsDrainingSpecFunc is_draining_spec_;
    DrainingSpecsFunc draining_specs_;
    mutable std::unordered_map<const CacheLocation *, std::vector<int64_t>> draining_cache_;
};

class WeightSLPolicy : public SelectLocationPolicy {
public:
    CacheLocationConstPtr SelectForMatch(CacheLocationValueView locations,
                                         CheckLocDataExistFunc check_loc_data_exist,
                                         std::vector<std::string> &out_prune_loc_ids) const override;
    bool ExistsForWrite(const CacheLocationMap &location_map,
                        CheckLocDataExistFunc check_loc_data_exist,
                        std::vector<std::string> &out_prune_loc_ids) const override;
    bool ExistsForWrite(const CacheLocationMap &location_map,
                        const std::vector<std::string> &requested_spec_names,
                        CheckLocDataExistFunc check_loc_data_exist,
                        std::vector<std::string> &out_prune_loc_ids) const override;
    bool ExistsForWriteWithMinCount(const CacheLocationMap &location_map,
                                    int32_t min_count,
                                    const std::vector<std::string> &requested_spec_names,
                                    CheckLocDataExistFunc check_loc_data_exist,
                                    std::vector<std::string> &out_prune_loc_ids) const;

protected:
    virtual uint32_t GetWeight(const CacheLocation &location) const = 0;
};

/*
StaticWeightSLPolicy : 作为默认策略, 不解析uri, 不同类型存储后端权重固定
DynamicWeightSLPoliy : 不解析uri, 如果有某个存储后端挂掉了, 支持动态传入weight
NamedStorageWeightedSLPolicy : 解析uri, 如果有相同类型的多个存储后端(比如多个3fs),
                               支持根据解析得到的unique_name做选择
*/

class StaticWeightSLPolicy : public WeightSLPolicy {
public:
    using WeightArray = std::array<uint32_t, static_cast<std::size_t>(DataStorageType::COUNT)>;

protected:
    uint32_t GetWeight(const CacheLocation &location) const override;
    struct StorageTypeWeights {
        static constexpr uint32_t NFS = 5;
        static constexpr uint32_t MOONCAKE = 3;
        static constexpr uint32_t THREEFS = 3;
        static constexpr uint32_t TAIR_MEMPOOL = 3;
        static constexpr uint32_t TAIR_MEMPOOL_SSD = 3;
        static constexpr uint32_t DEFAULT = 1;
        static constexpr uint32_t VCNS_HF3FS = THREEFS;
        static constexpr uint32_t EVENT_REPORT = 10;
    };

protected:
    // Order follows DataStorageType enum.
    inline static WeightArray default_storage_weights_{
        StorageTypeWeights::DEFAULT,
        StorageTypeWeights::THREEFS,
        StorageTypeWeights::MOONCAKE,
        StorageTypeWeights::TAIR_MEMPOOL,
        StorageTypeWeights::NFS,
        StorageTypeWeights::VCNS_HF3FS,
        StorageTypeWeights::DEFAULT,
        StorageTypeWeights::EVENT_REPORT,
        StorageTypeWeights::EVENT_REPORT,
        StorageTypeWeights::TAIR_MEMPOOL_SSD,
    };

    WeightArray &storage_weights_ = default_storage_weights_;
};

class DynamicWeightSLPoliy : public StaticWeightSLPolicy {
public:
    explicit DynamicWeightSLPoliy(WeightArray weight_array) : weight_array_(weight_array) {
        storage_weights_ = weight_array_;
    }

private:
    WeightArray weight_array_;
};

class NamedStorageWeightedSLPolicy : public WeightSLPolicy {
public:
    // support transparent find
    using WeightMap = std::map<std::string, uint32_t, std::less<>>;

    explicit NamedStorageWeightedSLPolicy(WeightMap &&weight_map) : weight_map_(std::move(weight_map)) {}

private:
    uint32_t GetWeight(const CacheLocation &location) const override;

private:
    WeightMap weight_map_;
};

} // namespace kv_cache_manager
