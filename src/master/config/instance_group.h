#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "src/master/common/jsonizable.h"
#include "src/master/config/cache_config.h"
#include "src/master/config/instance_group_quota.h"

namespace kv_cache_manager {

class GroupCacheBudget;

class InstanceGroup : public Jsonizable {
public:
    static constexpr int64_t kDefaultEmptyInstanceIdleTimeoutSeconds = 0;

    ~InstanceGroup() override;

    bool FromRapidValue(const rapidjson::Value &rapid_value) override;

    void ToRapidWriter(rapidjson::Writer<rapidjson::StringBuffer> &writer) const noexcept override;
    bool ValidateRequiredFields(std::string &invalid_fields) const;

public:
    const std::string &name() const { return name_; }
    const std::vector<std::string> &storage_candidates() const { return storage_candidates_; }
    const std::string &global_quota_group_name() const { return global_quota_group_name_; }
    int64_t max_instance_count() const { return max_instance_count_; }
    int64_t empty_instance_idle_timeout_seconds() const {
        return empty_instance_idle_timeout_seconds_.value_or(kDefaultEmptyInstanceIdleTimeoutSeconds);
    }
    bool has_empty_instance_idle_timeout_seconds() const { return empty_instance_idle_timeout_seconds_.has_value(); }
    const InstanceGroupQuota &quota() const { return quota_; }
    CacheConfigConstPtr cache_config() const { return cache_config_; }
    const std::shared_ptr<GroupCacheBudget> &cache_budget() const { return cache_budget_; }
    void set_cache_budget(const std::shared_ptr<GroupCacheBudget> &budget) { cache_budget_ = budget; }
    const std::string &user_data() const { return user_data_; }
    int64_t version() const { return version_; }
    // Setters
    void set_name(const std::string &name) { name_ = name; }
    void set_storage_candidates(const std::vector<std::string> &storage_candidates) {
        storage_candidates_ = storage_candidates;
    }
    void set_global_quota_group_name(const std::string &global_quota_group_name) {
        global_quota_group_name_ = global_quota_group_name;
    }
    void set_max_instance_count(int64_t max_instance_count) { max_instance_count_ = max_instance_count; }
    void set_empty_instance_idle_timeout_seconds(int64_t seconds) { empty_instance_idle_timeout_seconds_ = seconds; }
    void set_quota(const InstanceGroupQuota &quota) { quota_ = quota; }
    void set_cache_config(const std::shared_ptr<CacheConfig> &cache_config) { cache_config_ = cache_config; }
    void set_user_data(const std::string &user_data) { user_data_ = user_data; }
    void set_version(int64_t version) { version_ = version; }
    bool adaptive_reclaim_enabled() const { return adaptive_reclaim_enabled_; }
    void set_adaptive_reclaim_enabled(bool value) { adaptive_reclaim_enabled_ = value; }
    bool gc_deleting_cleanup_enabled() const { return gc_deleting_cleanup_enabled_; }
    void set_gc_deleting_cleanup_enabled(bool value) { gc_deleting_cleanup_enabled_ = value; }
    double adaptive_reclaim_locations_scale() const { return adaptive_reclaim_locations_scale_; }
    void set_adaptive_reclaim_locations_scale(double value) { adaptive_reclaim_locations_scale_ = value; }
    double adaptive_reclaim_bytes_scale() const { return adaptive_reclaim_bytes_scale_; }
    void set_adaptive_reclaim_bytes_scale(double value) { adaptive_reclaim_bytes_scale_ = value; }
    double adaptive_reclaim_decay_factor() const { return adaptive_reclaim_decay_factor_; }
    void set_adaptive_reclaim_decay_factor(double value) { adaptive_reclaim_decay_factor_ = value; }
    const std::string &extra_info() const { return extra_info_; }
    void set_extra_info(const std::string &extra_info) { extra_info_ = extra_info; }
    const std::vector<std::string> &event_report_storage_candidates() const { return event_report_storage_candidates_; }
    void set_event_report_storage_candidates(const std::vector<std::string> &candidates) {
        event_report_storage_candidates_ = candidates;
    }

    // Revisit interval histogram bucket boundaries (parsed, validated).
    // Empty vector means "use server-level default".
    const std::vector<double> &revisit_interval_buckets() const { return parsed_revisit_interval_buckets_; }

    // Set from raw config string. Parses and validates immediately.
    // On parse failure, logs a warning and stores empty vector (fallback to default).
    void set_revisit_interval_buckets(const std::string &buckets_str);

    // Raw string for JSON serialization (preserves original config text).
    const std::string &revisit_interval_buckets_raw() const { return revisit_interval_buckets_str_; }

private:
    std::string name_;
    std::vector<std::string> storage_candidates_;
    std::string global_quota_group_name_;
    int64_t max_instance_count_;
    std::optional<int64_t> empty_instance_idle_timeout_seconds_;
    InstanceGroupQuota quota_;
    std::shared_ptr<CacheConfig> cache_config_;
    // Runtime only. Shared by all local indexes, including those bound before a group update.
    std::shared_ptr<GroupCacheBudget> cache_budget_;
    std::string user_data_;
    int64_t version_;
    bool adaptive_reclaim_enabled_{true};
    bool gc_deleting_cleanup_enabled_{true};
    double adaptive_reclaim_locations_scale_{0.0};
    double adaptive_reclaim_bytes_scale_{0.0};
    double adaptive_reclaim_decay_factor_{0.0};
    std::string extra_info_;
    std::vector<std::string> event_report_storage_candidates_;
    std::string revisit_interval_buckets_str_;            // raw string for JSON wire format
    std::vector<double> parsed_revisit_interval_buckets_; // parsed, validated boundaries
};

} // namespace kv_cache_manager
