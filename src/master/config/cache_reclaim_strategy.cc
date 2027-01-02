#include "src/master/config/cache_reclaim_strategy.h"

namespace kv_cache_manager {

CacheReclaimStrategy::~CacheReclaimStrategy() = default;

bool CacheReclaimStrategy::FromRapidValue(const rapidjson::Value &rapid_value) {
    KVCM_JSON_GET_MACRO(rapid_value, "storage_unique_name", storage_unique_name_);
    KVCM_JSON_GET_MACRO(rapid_value, "reclaim_policy", reclaim_policy_);
    KVCM_JSON_GET_MACRO(rapid_value, "trigger_strategy", trigger_strategy_);
    KVCM_JSON_GET_MACRO(rapid_value, "trigger_period_seconds", trigger_period_seconds_);
    KVCM_JSON_GET_MACRO(rapid_value, "reclaim_step_size", reclaim_step_size_);
    KVCM_JSON_GET_MACRO(rapid_value, "reclaim_step_percentage", reclaim_step_percentage_);
    KVCM_JSON_GET_MACRO(rapid_value, "delay_before_delete_ms", delay_before_delete_ms_);
    KVCM_JSON_GET_DEFAULT_MACRO(rapid_value,
                                "instance_reclaim_budget_policy",
                                instance_reclaim_budget_policy_,
                                InstanceReclaimBudgetPolicy::GROUP_LRU);
    uint64_t batch_size = 0;
    KVCM_JSON_GET_DEFAULT_MACRO(rapid_value, "group_lru_location_read_batch_size", batch_size, uint64_t{0});
    if (batch_size > kMaxGroupLruLocationReadBatchSize) {
        return false;
    }
    set_group_lru_location_read_batch_size(static_cast<uint32_t>(batch_size));
    uint64_t max_slices = 0;
    KVCM_JSON_GET_DEFAULT_MACRO(rapid_value, "max_slices_per_group", max_slices, uint64_t{0});
    if (max_slices > kMaxSlicesPerGroup) {
        return false;
    }
    set_max_slices_per_group(static_cast<uint32_t>(max_slices));
    return true;
}

void CacheReclaimStrategy::ToRapidWriter(rapidjson::Writer<rapidjson::StringBuffer> &writer) const noexcept {
    Put(writer, "storage_unique_name", storage_unique_name_);
    Put(writer, "reclaim_policy", reclaim_policy_);
    Put(writer, "trigger_strategy", trigger_strategy_);
    Put(writer, "trigger_period_seconds", trigger_period_seconds_);
    Put(writer, "reclaim_step_size", reclaim_step_size_);
    Put(writer, "reclaim_step_percentage", reclaim_step_percentage_);
    Put(writer, "delay_before_delete_ms", delay_before_delete_ms_);
    Put(writer, "instance_reclaim_budget_policy", instance_reclaim_budget_policy_);
    Put(writer, "group_lru_location_read_batch_size", group_lru_location_read_batch_size_);
    Put(writer, "max_slices_per_group", max_slices_per_group_);
}

bool CacheReclaimStrategy::ValidateRequiredFields(std::string &invalid_fields) const {
    bool valid = true;
    std::string local_invalid_fields;
    if (storage_unique_name_.empty()) {
        valid = false;
        local_invalid_fields += "{storage_unique_name}";
    }
    if (instance_reclaim_budget_policy_ != InstanceReclaimBudgetPolicy::USAGE_PROPORTIONAL &&
        instance_reclaim_budget_policy_ != InstanceReclaimBudgetPolicy::FIXED_PER_INSTANCE &&
        instance_reclaim_budget_policy_ != InstanceReclaimBudgetPolicy::GROUP_LRU) {
        valid = false;
        local_invalid_fields += "{instance_reclaim_budget_policy}";
    }
    if (instance_reclaim_budget_policy_ == InstanceReclaimBudgetPolicy::GROUP_LRU &&
        reclaim_policy_ != ReclaimPolicy::POLICY_LRU && reclaim_policy_ != ReclaimPolicy::POLICY_UNSPECIFIED) {
        valid = false;
        local_invalid_fields += "{GROUP_LRU requires POLICY_LRU or POLICY_UNSPECIFIED}";
    }
    if (group_lru_location_read_batch_size_ == 0 ||
        group_lru_location_read_batch_size_ > kMaxGroupLruLocationReadBatchSize) {
        valid = false;
        local_invalid_fields += "{group_lru_location_read_batch_size}";
    }
    if (max_slices_per_group_ == 0 || max_slices_per_group_ > kMaxSlicesPerGroup) {
        valid = false;
        local_invalid_fields += "{max_slices_per_group}";
    }
    if (!valid) {
        invalid_fields += "{CacheReclaimStrategy: " + local_invalid_fields + "}";
    }
    return valid;
}
} // namespace kv_cache_manager
