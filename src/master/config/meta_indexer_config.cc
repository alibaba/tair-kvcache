#include "src/master/config/meta_indexer_config.h"

#include "src/master/common/string_util.h"

namespace kv_cache_manager {

MetaIndexerConfig::~MetaIndexerConfig() = default;

// Keep the raw endpoint, credentials and all non-capacity options (including repeats).
// A cleanup retry must never be redirected to a different persistent store.
std::string MetaIndexerConfig::WithoutCapacityParams(const std::string &uri, std::string *capacity_query) {
    const auto query = uri.find('?');
    if (query == std::string::npos) {
        return uri;
    }
    auto result = uri.substr(0, query);
    char separator = '?';
    for (const auto &field : StringUtil::Split(uri.substr(query + 1), "&")) {
        const auto key = field.substr(0, field.find('='));
        if (key != "capacity" && key != "group_index_capacity_ratio" && key != "index_capacity_ratio") {
            result += separator;
            result += field;
            separator = '&';
        } else if (capacity_query) {
            *capacity_query += capacity_query->empty() ? '?' : '&';
            *capacity_query += field;
        }
    }
    return result;
}

std::string MetaIndexerConfig::ReplicationConfigJson() const {
    const auto &storage = GetMetaStorageBackendConfig();
    if (!storage || storage->GetStorageType() != "cached" || !storage->GetMemoryPrimary()) {
        return ToJsonString();
    }
    // Group capacity is applied through the shared budget, independently of the stored records.
    MetaIndexerConfig copy(*this);
    copy.meta_storage_backend_config_ = std::make_shared<MetaStorageBackendConfig>(*storage);
    copy.meta_storage_backend_config_->SetStorageUri(WithoutCapacityParams(storage->GetStorageUri()));
    return copy.ToJsonString();
}

} // namespace kv_cache_manager
