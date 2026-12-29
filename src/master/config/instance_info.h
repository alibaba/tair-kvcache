#pragma once

#include <algorithm>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "src/master/common/jsonizable.h"
#include "src/master/config/model_deployment.h"

namespace kv_cache_manager {

class MetaCacheBudget;

class LocationSpecInfo : public Jsonizable {
public:
    LocationSpecInfo() = default;
    LocationSpecInfo(const std::string &name, int64_t size) : name_(name), size_(size) {}
    ~LocationSpecInfo() override = default;

    friend bool operator==(const LocationSpecInfo &lhs, const LocationSpecInfo &rhs) {
        return lhs.name_ == rhs.name_ && lhs.size_ == rhs.size_;
    }

    friend bool operator!=(const LocationSpecInfo &lhs, const LocationSpecInfo &rhs) { return !(lhs == rhs); }

    void ToRapidWriter(rapidjson::Writer<rapidjson::StringBuffer> &writer) const noexcept override {
        Put(writer, "name", name_);
        Put(writer, "size", size_);
    }

    bool FromRapidValue(const rapidjson::Value &rapid_value) override {
        KVCM_JSON_GET_DEFAULT_MACRO(rapid_value, "name", name_, std::string(""));
        KVCM_JSON_GET_DEFAULT_MACRO(rapid_value, "size", size_, int64_t(0));
        return true;
    }
    bool ValidateRequiredFields(std::string &invalid_fields) const {
        bool valid = true;
        std::string local_invalid_fields;
        if (name_.empty()) {
            valid = false;
            local_invalid_fields += "{name}";
        }
        if (!valid) {
            invalid_fields += "{LocationSpecInfo: " + local_invalid_fields + "}";
        }
        return valid;
    }
    const std::string &name() const { return name_; }
    int64_t size() const { return size_; }

    void set_name(const std::string &name) { name_ = name; }
    void set_size(int64_t size) { size_ = size; }

private:
    std::string name_;
    int64_t size_ = 0;
};

class LocationSpecGroup : public Jsonizable {
public:
    LocationSpecGroup() = default;
    LocationSpecGroup(const std::string &name, const std::vector<std::string> &spec_names)
        : name_(name), spec_names_(spec_names) {
        SortSpecNames();
    }
    ~LocationSpecGroup() override = default;

    friend bool operator==(const LocationSpecGroup &lhs, const LocationSpecGroup &rhs) {
        return lhs.name_ == rhs.name_ && lhs.spec_names_ == rhs.spec_names_;
    }

    friend bool operator!=(const LocationSpecGroup &lhs, const LocationSpecGroup &rhs) { return !(lhs == rhs); }

    void ToRapidWriter(rapidjson::Writer<rapidjson::StringBuffer> &writer) const noexcept override {
        Put(writer, "name", name_);
        Put(writer, "spec_names", spec_names_);
    }

    bool FromRapidValue(const rapidjson::Value &rapid_value) override {
        KVCM_JSON_GET_DEFAULT_MACRO(rapid_value, "name", name_, std::string(""));
        KVCM_JSON_GET_DEFAULT_MACRO(rapid_value, "spec_names", spec_names_, std::vector<std::string>());
        SortSpecNames();
        return true;
    }
    bool ValidateRequiredFields(std::string &invalid_fields) const {
        bool valid = true;
        std::string local_invalid_fields;
        if (name_.empty()) {
            valid = false;
            local_invalid_fields += "{name}";
        }
        if (!valid) {
            invalid_fields += "{LocationSpecGroup: " + local_invalid_fields + "}";
        }
        return valid;
    }
    const std::string &name() const { return name_; }
    const std::vector<std::string> &spec_names() const { return spec_names_; }

    void set_name(const std::string &name) { name_ = name; }
    void set_spec_names(const std::vector<std::string> &spec_names) {
        spec_names_ = spec_names;
        SortSpecNames();
    }

private:
    void SortSpecNames() {
        // to use binary search
        std::sort(spec_names_.begin(), spec_names_.end());
    }

private:
    std::string name_;
    std::vector<std::string> spec_names_;
};

class InstanceInfo : public Jsonizable {
public:
    enum class State {
        kServing,
        kDeleting
    };

    InstanceInfo() = default;
    InstanceInfo(const std::string &quota_group_name,
                 const std::string &instance_group_name,
                 const std::string &instance_id,
                 int32_t block_size,
                 const std::vector<LocationSpecInfo> &location_spec_infos,
                 const ModelDeployment &model_deployment,
                 const std::vector<LocationSpecGroup> &location_spec_groups = {},
                 int32_t default_query_type = 0)
        : quota_group_name_(quota_group_name)
        , instance_group_name_(instance_group_name)
        , instance_id_(instance_id)
        , block_size_(block_size)
        , location_spec_infos_(location_spec_infos)
        , model_deployment_(model_deployment)
        , location_spec_groups_(location_spec_groups)
        , default_query_type_(default_query_type) {
        SortLocationSpecGroups();
    };
    ~InstanceInfo() override;

    bool FromRapidValue(const rapidjson::Value &rapid_value) override;

    void ToRapidWriter(rapidjson::Writer<rapidjson::StringBuffer> &writer) const noexcept override;
    std::string ToString() const;

    const std::string &quota_group_name() const { return quota_group_name_; }
    const std::string &instance_group_name() const { return instance_group_name_; }
    const std::string &instance_id() const { return instance_id_; }
    int32_t block_size() const { return block_size_; }
    const std::vector<LocationSpecInfo> &location_spec_infos() const { return location_spec_infos_; }
    const ModelDeployment &model_deployment() const { return model_deployment_; }
    const std::vector<LocationSpecGroup> &location_spec_groups() const { return location_spec_groups_; }
    int32_t default_query_type() const { return default_query_type_; }
    State state() const { return state_; }
    const std::string &idle_removal_id() const { return idle_removal_id_; }
    const std::shared_ptr<MetaCacheBudget> &cache_budget() const { return cache_budget_; }
    bool has_prepared_storage() const { return prepared_storage_; }
    void BindPreparedStorage() { prepared_storage_ = true; }
    bool has_index_binding() const { return cache_budget_ || nonlocal_index_bound_; }
    void set_cache_budget(std::shared_ptr<MetaCacheBudget> budget) {
        cache_budget_ = std::move(budget);
        nonlocal_index_bound_ = false;
    }
    void BindNonLocalIndex() {
        cache_budget_.reset();
        nonlocal_index_bound_ = true;
    }
    void set_quota_group_name(const std::string &quota_group_name) { quota_group_name_ = quota_group_name; }
    void set_instance_group_name(const std::string &instance_group_name) { instance_group_name_ = instance_group_name; }
    void set_instance_id(const std::string &instance_id) { instance_id_ = instance_id; }
    void set_block_size(int32_t block_size) { block_size_ = block_size; }
    void set_location_spec_infos(const std::vector<LocationSpecInfo> &location_spec_infos) {
        location_spec_infos_ = location_spec_infos;
    }
    void set_model_deployment(const ModelDeployment &model_deployment) { model_deployment_ = model_deployment; }
    void set_location_spec_groups(const std::vector<LocationSpecGroup> &location_spec_groups) {
        location_spec_groups_ = location_spec_groups;
        SortLocationSpecGroups();
    }
    void set_default_query_type(int32_t default_query_type) { default_query_type_ = default_query_type; }
    void set_state(State state) { state_ = state; }
    void set_idle_removal_id(const std::string &id) { idle_removal_id_ = id; }
    // Returns field names that differ from the given values.
    // Returns empty vector if all fields match.
    [[nodiscard]] std::vector<std::string> MismatchFields(int32_t block_size,
                                                          const std::vector<LocationSpecInfo> &location_spec_infos,
                                                          const ModelDeployment &model_deployment,
                                                          const std::vector<LocationSpecGroup> &location_spec_groups,
                                                          int32_t default_query_type = 0) const {
        std::vector<std::string> mismatched;
        if (block_size_ != block_size) {
            mismatched.emplace_back("block_size");
        }
        if (location_spec_infos_ != location_spec_infos) {
            mismatched.emplace_back("location_spec_infos");
        }
        if (model_deployment_ != model_deployment) {
            mismatched.emplace_back("model_deployment");
        }
        auto sorted_location_spec_groups = location_spec_groups;
        std::sort(sorted_location_spec_groups.begin(),
                  sorted_location_spec_groups.end(),
                  [](const auto &a, const auto &b) { return a.name() < b.name(); });
        if (location_spec_groups_ != sorted_location_spec_groups) {
            mismatched.emplace_back("location_spec_groups");
        }
        if (default_query_type_ != default_query_type) {
            mismatched.emplace_back("default_query_type");
        }
        return mismatched;
    }

private:
    void SortLocationSpecGroups();

private:
    std::string quota_group_name_;
    std::string instance_group_name_;
    std::string instance_id_;
    int32_t block_size_;
    std::vector<LocationSpecInfo> location_spec_infos_;
    ModelDeployment model_deployment_;
    std::vector<LocationSpecGroup> location_spec_groups_;
    int32_t default_query_type_{0};
    State state_{State::kServing};
    std::string idle_removal_id_;
    // Shared with a pending removal. Rebuilt from the group at recovery, never serialized.
    std::shared_ptr<MetaCacheBudget> cache_budget_;
    // A non-local index has no LRU budget but still blocks backend changes until released.
    bool nonlocal_index_bound_{false};
    // Survives a failed index open and its retries. The registered disk was prepared before publication.
    bool prepared_storage_{false};
};

using InstanceInfoConstPtr = std::shared_ptr<const InstanceInfo>;

} // namespace kv_cache_manager
