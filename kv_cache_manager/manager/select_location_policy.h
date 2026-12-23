#pragma once

#include <algorithm>
#include <array>
#include <functional>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "kv_cache_manager/meta/cache_location.h"

namespace kv_cache_manager {

using CheckLocDataExistFunc = std::function<bool(const CacheLocation &loc)>;

class SelectLocationPolicy {
public:
    // 一次判定整个 location：返回是否有任一 spec 落在排空节点上；out_spec_flags 非空时
    // 顺带填出每个 spec 的判定（长度恒为 SpecCount()），供合并按 spec 取用。
    // 按 location 而非按 spec 调用，实现才能用 specs 批量接口：既不必逐 spec 深拷贝
    // LocationSpec，也不必为每个 spec 单独发一次 URI 查询。
    using IsDrainingLocationFunc =
        std::function<bool(const CacheLocation &location, std::vector<bool> *out_spec_flags)>;
    // Read preference only: draining replicas remain valid for fallback and are not pruned.
    void SetIsDrainingLocationFunc(IsDrainingLocationFunc check) { is_draining_location_ = std::move(check); }

    // 可选批量分类器：一次判定一批 location，out_flags 逐项对齐、每项长度为该 location 的
    // SpecCount()。实现可据此按 storage 归并后端查询——后端可能用锁保护自己的缓存节点态、
    // 并以共享快照返回，逐 location 调用会把「取快照」的固定开销放大到候选数量级。
    using ClassifyDrainingBatchFunc = std::function<void(const std::vector<const CacheLocation *> &locations,
                                                         std::vector<std::vector<bool>> &out_flags)>;
    void SetClassifyDrainingBatchFunc(ClassifyDrainingBatchFunc classify) {
        classify_draining_batch_ = std::move(classify);
    }
    bool WantsDrainingPreclassify() const { return static_cast<bool>(classify_draining_batch_); }
    bool HasDrainingReadPreference() const { return is_draining_location_ || classify_draining_batch_; }
    // 在候选全集已知处调用一次，把判定缓存到本 policy；之后两个访问器只读缓存。
    void PreclassifyDraining(const std::vector<const CacheLocation *> &locations);

    bool IsDrainingForRead(const CacheLocation &location) const;
    // 合并用：一次取回该 location 每个 spec 的判定，避免逐 spec 调用。
    bool DrainingSpecFlags(const CacheLocation &location, std::vector<bool> &out_flags) const;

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
    // 未预分类的 location 走这里补算并缓存。policy 每请求新建、只在顺序循环中使用，
    // 故缓存无需加锁（与 backend 记忆化同一理由）。
    const std::vector<bool> *EnsureDrainingFlags(const CacheLocation &location) const;

    IsDrainingLocationFunc is_draining_location_;
    ClassifyDrainingBatchFunc classify_draining_batch_;
    // 按 location id 而非对象地址缓存：候选可能是临时对象，地址会被后续对象复用，
    // 用指针作键会让新 location 命中上一个对象的判定。
    mutable std::unordered_map<std::string, std::vector<bool>> draining_cache_;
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
