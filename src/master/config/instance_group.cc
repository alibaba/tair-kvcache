#include "src/master/config/instance_group.h"

#include <cmath>

#include "src/master/common/logger.h"
#include "src/master/common/string_util.h"

namespace kv_cache_manager {

InstanceGroup::~InstanceGroup() = default;

bool InstanceGroup::FromRapidValue(const rapidjson::Value &rapid_value) {
    cache_budget_.reset();
    KVCM_JSON_GET_MACRO(rapid_value, "name", name_);
    KVCM_JSON_GET_MACRO(rapid_value, "storage_candidates", storage_candidates_);
    KVCM_JSON_GET_MACRO(rapid_value, "global_quota_group_name", global_quota_group_name_);
    KVCM_JSON_GET_MACRO(rapid_value, "max_instance_count", max_instance_count_);
    int64_t idle_seconds;
    KVCM_JSON_GET_DEFAULT_MACRO(
        rapid_value, "empty_instance_idle_timeout_seconds", idle_seconds, kDefaultEmptyInstanceIdleTimeoutSeconds);
    if (idle_seconds < 0) {
        return false;
    }
    set_empty_instance_idle_timeout_seconds(idle_seconds);
    KVCM_JSON_GET_MACRO(rapid_value, "quota", quota_);
    KVCM_JSON_GET_MACRO(rapid_value, "cache_config", cache_config_);
    KVCM_JSON_GET_MACRO(rapid_value, "user_data", user_data_);
    KVCM_JSON_GET_MACRO(rapid_value, "version", version_);
    KVCM_JSON_GET_DEFAULT_MACRO(rapid_value, "extra_info", extra_info_, std::string(""));
    KVCM_JSON_GET_DEFAULT_MACRO(
        rapid_value, "event_report_storage_candidates", event_report_storage_candidates_, std::vector<std::string>());
    const auto parse_scale = [&](const char *field, double &target) {
        target = 0.0;
        const auto it = rapid_value.FindMember(field);
        if (it == rapid_value.MemberEnd()) {
            return true;
        }
        if (!it->value.IsNumber()) {
            return false;
        }
        const double value = it->value.GetDouble();
        if (!std::isfinite(value) || value < 0.0) {
            return false;
        }
        target = value;
        return true;
    };
    if (!parse_scale("adaptive_reclaim_locations_scale", adaptive_reclaim_locations_scale_) ||
        !parse_scale("adaptive_reclaim_bytes_scale", adaptive_reclaim_bytes_scale_)) {
        return false;
    }
    adaptive_reclaim_decay_factor_ = 0.0;
    if (const auto it = rapid_value.FindMember("adaptive_reclaim_decay_factor"); it != rapid_value.MemberEnd()) {
        if (!it->value.IsNumber()) {
            return false;
        }
        const double value = it->value.GetDouble();
        if (!std::isfinite(value) || (value != 0.0 && (value < 0.5 || value > 1.0))) {
            return false;
        }
        adaptive_reclaim_decay_factor_ = value;
    }
    adaptive_reclaim_enabled_ = true;
    if (const auto it = rapid_value.FindMember("adaptive_reclaim_enabled"); it != rapid_value.MemberEnd()) {
        if (!it->value.IsBool()) {
            return false;
        }
        adaptive_reclaim_enabled_ = it->value.GetBool();
    }
    KVCM_JSON_GET_DEFAULT_MACRO(rapid_value, "gc_deleting_cleanup_enabled", gc_deleting_cleanup_enabled_, true);
    std::string buckets_str;
    KVCM_JSON_GET_DEFAULT_MACRO(rapid_value, "revisit_interval_buckets", buckets_str, std::string(""));
    set_revisit_interval_buckets(buckets_str);
    return true;
}

void InstanceGroup::ToRapidWriter(rapidjson::Writer<rapidjson::StringBuffer> &writer) const noexcept {
    Put(writer, "name", name_);
    Put(writer, "storage_candidates", storage_candidates_);
    Put(writer, "global_quota_group_name", global_quota_group_name_);
    Put(writer, "max_instance_count", max_instance_count_);
    if (empty_instance_idle_timeout_seconds() != kDefaultEmptyInstanceIdleTimeoutSeconds) {
        Put(writer, "empty_instance_idle_timeout_seconds", empty_instance_idle_timeout_seconds());
    }
    Put(writer, "quota", quota_);
    Put(writer, "cache_config", cache_config_);
    Put(writer, "user_data", user_data_);
    Put(writer, "version", version_);
    Put(writer, "extra_info", extra_info_);
    if (adaptive_reclaim_locations_scale_ > 0.0) {
        Put(writer, "adaptive_reclaim_locations_scale", adaptive_reclaim_locations_scale_);
    }
    if (adaptive_reclaim_bytes_scale_ > 0.0) {
        Put(writer, "adaptive_reclaim_bytes_scale", adaptive_reclaim_bytes_scale_);
    }
    if (adaptive_reclaim_decay_factor_ > 0.0) {
        Put(writer, "adaptive_reclaim_decay_factor", adaptive_reclaim_decay_factor_);
    }
    if (!adaptive_reclaim_enabled_) {
        Put(writer, "adaptive_reclaim_enabled", false);
    }
    if (!gc_deleting_cleanup_enabled_) {
        Put(writer, "gc_deleting_cleanup_enabled", false);
    }
    Put(writer, "event_report_storage_candidates", event_report_storage_candidates_);
    Put(writer, "revisit_interval_buckets", revisit_interval_buckets_str_);
}

bool InstanceGroup::ValidateRequiredFields(std::string &invalid_fields) const {
    bool valid = true;
    std::string local_invalid_fields;
    if (empty_instance_idle_timeout_seconds() < 0) {
        valid = false;
        local_invalid_fields += "{empty_instance_idle_timeout_seconds}";
    }
    if (name_.empty()) {
        valid = false;
        local_invalid_fields += "{name}";
    }
    if (storage_candidates_.empty()) {
        valid = false;
        local_invalid_fields += "{storage_candidates}";
    }
    if (global_quota_group_name_.empty()) {
        valid = false;
        local_invalid_fields += "{global_quota_group_name}";
    }
    if (!quota_.ValidateRequiredFields(local_invalid_fields)) {
        valid = false;
    }
    if (cache_config_ == nullptr) {
        valid = false;
        local_invalid_fields += "{cache_config}";
    } else if (!cache_config_->ValidateRequiredFields(local_invalid_fields)) {
        valid = false;
    }
    // Reject non-empty but invalid revisit_interval_buckets.
    // raw string is non-empty but parsed vector is empty → user provided invalid config.
    // Empty raw string is fine (means "use server default").
    if (!revisit_interval_buckets_str_.empty() && parsed_revisit_interval_buckets_.empty()) {
        valid = false;
        local_invalid_fields += "{revisit_interval_buckets}";
    }

    if (!std::isfinite(adaptive_reclaim_locations_scale_) || adaptive_reclaim_locations_scale_ < 0.0) {
        valid = false;
        local_invalid_fields += "{adaptive_reclaim_locations_scale}";
    }
    if (!std::isfinite(adaptive_reclaim_bytes_scale_) || adaptive_reclaim_bytes_scale_ < 0.0) {
        valid = false;
        local_invalid_fields += "{adaptive_reclaim_bytes_scale}";
    }
    if (!std::isfinite(adaptive_reclaim_decay_factor_) ||
        (adaptive_reclaim_decay_factor_ != 0.0 &&
         (adaptive_reclaim_decay_factor_ < 0.5 || adaptive_reclaim_decay_factor_ > 1.0))) {
        valid = false;
        local_invalid_fields += "{adaptive_reclaim_decay_factor}";
    }

    if (!valid) {
        invalid_fields += "{InstanceGroup: " + local_invalid_fields + "}";
    }
    return valid;
}

void InstanceGroup::set_revisit_interval_buckets(const std::string &buckets_str) {
    revisit_interval_buckets_str_ = buckets_str;
    if (buckets_str.empty()) {
        parsed_revisit_interval_buckets_.clear();
        return;
    }
    parsed_revisit_interval_buckets_ = StringUtil::ParseBucketBoundaries(buckets_str);
    if (parsed_revisit_interval_buckets_.empty()) {
        KVCM_LOG_WARN("InstanceGroup [%s]: invalid revisit_interval_buckets '%s', will use server default",
                      name_.c_str(),
                      buckets_str.c_str());
    }
}

} // namespace kv_cache_manager
