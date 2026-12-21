#include "src/master/config/cache_config.h"

namespace kv_cache_manager {

CacheConfig::~CacheConfig() = default;

bool CacheConfig::FromRapidValue(const rapidjson::Value &rapid_value) {
    KVCM_JSON_GET_MACRO(rapid_value, "reclaim_strategy", reclaim_strategy_);
    KVCM_JSON_GET_MACRO(rapid_value, "cache_prefer_strategy", cache_prefer_strategy_);
    KVCM_JSON_GET_MACRO(rapid_value, "meta_indexer_config", meta_indexer_config_);
    KVCM_JSON_GET_MACRO(rapid_value, "migration_config", migration_config_);
    KVCM_JSON_GET_DEFAULT_MACRO(rapid_value, "cell_size", cell_size_, uint32_t{0});
    KVCM_JSON_GET_DEFAULT_MACRO(rapid_value, "cell_prefer_policy", cell_prefer_policy_, std::string{});
    return true;
}

void CacheConfig::ToRapidWriter(rapidjson::Writer<rapidjson::StringBuffer> &writer) const noexcept {
    Put(writer, "reclaim_strategy", reclaim_strategy_);
    Put(writer, "cache_prefer_strategy", cache_prefer_strategy_);
    Put(writer, "meta_indexer_config", meta_indexer_config_);
    Put(writer, "migration_config", migration_config_);
    Put(writer, "cell_size", cell_size_);
    Put(writer, "cell_prefer_policy", cell_prefer_policy_);
}
bool CacheConfig::ValidateRequiredFields(std::string &invalid_fields) const {
    bool valid = true;
    std::string local_invalid_fields;
    if (cache_prefer_strategy_ == CachePreferStrategy::CPS_UNSPECIFIED) {
        valid = false;
        local_invalid_fields += "{cache_prefer_strategy}";
    }
    if (reclaim_strategy_ == nullptr) {
        valid = false;
        local_invalid_fields += "{reclaim_strategy}";
    } else if (!reclaim_strategy_->ValidateRequiredFields(local_invalid_fields)) {
        valid = false;
    }
    if (meta_indexer_config_ == nullptr) {
        valid = false;
        local_invalid_fields += "{meta_indexer_config}";
    } else if (!meta_indexer_config_->ValidateRequiredFields(local_invalid_fields)) {
        valid = false;
    }
    if (!migration_config_.ValidateRequiredFields(local_invalid_fields)) {
        valid = false;
    }
    if (cell_size_ > 64) {
        valid = false;
        local_invalid_fields += "{cell_size}";
    }
    if (!cell_prefer_policy_.empty() && cell_prefer_policy_ != "best_effort" && cell_prefer_policy_ != "strict") {
        valid = false;
        local_invalid_fields += "{cell_prefer_policy}";
    }
    if (!valid) {
        invalid_fields += "{CacheConfig: " + local_invalid_fields + "}";
    }
    return valid;
}
} // namespace kv_cache_manager
