#include "src/master/meta/utils.h"

#include <utility>

#include "src/master/common/logger.h"
#include "src/master/common/string_util.h"
#include "src/master/meta/cache_location.h"
#include "src/master/meta/common.h"

namespace kv_cache_manager {

std::uint64_t GetLocationSpecsSize(const CacheLocation &location) {
    std::uint64_t total = 0;
    if (location.GetValidatedTotalSize(total)) {
        return total;
    }
    std::string scratch;
    for (size_t i = 0; i < location.SpecCount(); ++i) {
        std::uint64_t size = 0;
        if (!location.TryGetSpecSize(i, size)) {
            size = 0;
            StandardUri::ExtractValidParamAs<std::uint64_t>(location.SpecUriView(i, scratch), "size", size);
        }
        total += size;
    }
    return total;
}

FieldMap RedisLocationCodec::SerializeToFieldMap(const CacheLocationMap &locations, PropertyMap properties) const {
    for (const auto &[loc_id, loc_ptr] : locations) {
        auto [it, inserted] = properties.try_emplace(PROPERTY_LOCATION_PREFIX + loc_id);
        if (inserted && loc_ptr) {
            it->second = loc_ptr->ToJsonString();
        }
    }
    return properties;
}

bool RedisLocationCodec::DeserializeLocation(const LocationId &id,
                                             const std::string &value,
                                             CacheLocation &out_location) const {
    if (value.empty()) {
        out_location.set_id(id);
        return true;
    }
    return out_location.FromJsonString(value);
}

ErrorCode RedisLocationCodec::DeserializeFieldMap(const FieldMap &field_map,
                                                  CacheLocationMap &out_locations,
                                                  PropertyMap *out_properties) const {
    for (const auto &[field_name, field_value] : field_map) {
        if (field_name.rfind(PROPERTY_LOCATION_PREFIX, 0) != 0) {
            if (out_properties) {
                out_properties->insert_or_assign(field_name, field_value);
            }
            continue;
        }
        const std::string loc_id = field_name.substr(PROPERTY_LOCATION_PREFIX.size());
        auto location = std::make_shared<CacheLocation>();
        if (!DeserializeLocation(loc_id, field_value, *location)) {
            return EC_CORRUPTION;
        }
        out_locations[loc_id] = std::move(location);
    }
    return EC_OK;
}

void ExtractLocationIds(const FieldMap &field_map, std::vector<LocationId> &out_location_ids) {
    for (const auto &[field_name, field_value] : field_map) {
        if (field_name.rfind(PROPERTY_LOCATION_PREFIX, 0) == 0) {
            out_location_ids.push_back(field_name.substr(PROPERTY_LOCATION_PREFIX.size()));
        }
    }
}

std::vector<std::string> AppendPrefixToKeys(const std::string &cache_key_prefix, const KeyTypeVec &keys) {
    std::vector<std::string> keys_with_prefix;
    keys_with_prefix.reserve(keys.size());
    for (const KeyType &key : keys) {
        keys_with_prefix.emplace_back(cache_key_prefix + std::to_string(key));
    }
    return keys_with_prefix;
}

bool StripPrefixInKeys(const std::string &cache_key_prefix,
                       const std::string &instance_id,
                       const std::vector<std::string> &keys_with_prefix,
                       KeyTypeVec &out_keys) {
    out_keys.clear();
    out_keys.reserve(keys_with_prefix.size());
    for (const std::string &key_with_prefix : keys_with_prefix) {
        if (key_with_prefix.size() < cache_key_prefix.size() ||
            key_with_prefix.compare(0, cache_key_prefix.size(), cache_key_prefix) != 0) {
            KVCM_LOG_ERROR("strip prefix invalid key[%s], expected prefix[%s], instance[%s]",
                           key_with_prefix.c_str(),
                           cache_key_prefix.c_str(),
                           instance_id.c_str());
            out_keys.clear();
            return false;
        }
        const std::string key_str = key_with_prefix.substr(cache_key_prefix.size());
        KeyType key = 0;
        if (!StringUtil::StrToInt64(key_str.c_str(), key)) {
            KVCM_LOG_ERROR("strip prefix invalid key[%s], can not convert to int64, instance[%s]",
                           key_with_prefix.c_str(),
                           instance_id.c_str());
            out_keys.clear();
            return false;
        }
        out_keys.emplace_back(key);
    }
    return true;
}

} // namespace kv_cache_manager
