#include "src/master/meta/meta_redis_backend.h"

#include "src/master/common/logger.h"
#include "src/master/common/request_context.h"
#include "src/master/common/string_util.h"
#include "src/master/common/timestamp_util.h"
#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/meta/common.h"
#include "src/master/meta/utils.h"
#include "src/master/metrics/metrics_collector.h"

namespace kv_cache_manager {

MetaRedisBackend::~MetaRedisBackend() { [[maybe_unused]] ErrorCode _ = Close(); }

std::string MetaRedisBackend::GetStorageType() noexcept { return META_REDIS_BACKEND_TYPE_STR; }

std::shared_ptr<RedisClient> MetaRedisBackend::CreateRedisClient() const {
    return std::make_shared<RedisClient>(storage_uri_, RedisClient::ConnectionType::kMetaStorage);
}

ErrorCode MetaRedisBackend::Init(const std::string &instance_id,
                                 const std::shared_ptr<MetaStorageBackendConfig> &config) noexcept {
    if (instance_id.empty()) {
        KVCM_LOG_ERROR("fail to init meta redis backend, invalid empty instance id");
        return EC_BADARGS;
    }
    instance_id_ = instance_id;
    cache_key_prefix_ = "kvcache:instance_" + instance_id_ + ":cache_";
    metadata_key_ = "kvcache:instance_" + instance_id_ + ":metadata";

    if (!config) {
        KVCM_LOG_ERROR("fail to init meta redis backend, invalid nullptr config");
        return EC_BADARGS;
    }

    if (config->GetStorageUri().empty()) {
        KVCM_LOG_ERROR("fail to init meta redis backend, invalid empty storage uri, instance[%s]",
                       instance_id_.c_str());
        return EC_BADARGS;
    }

    storage_uri_ = StandardUri::FromUri(config->GetStorageUri());
    int64_t tmp_timeout_ms = 0;
    storage_uri_.GetParamAs("timeout_ms", tmp_timeout_ms);
    if (tmp_timeout_ms > 0) {
        timeout_ms_ = tmp_timeout_ms;
    }
    int64_t db_index = 0;
    storage_uri_.GetParamAs("db", db_index);

    KVCM_LOG_INFO("meta redis backend init successfully, instance[%s], storage uri[%s], timeout ms[%ld], redis db[%ld]",
                  instance_id_.c_str(),
                  config->GetStorageUri().c_str(),
                  timeout_ms_,
                  db_index);
    return EC_OK;
}

ErrorCode MetaRedisBackend::Open() noexcept {
    constexpr int32_t DEFAULT_CLIENT_MIN_POOL_SIZE = 0;
    const int32_t client_max_pool_size = GetRedisClientMaxPoolSize(storage_uri_);
    int32_t client_min_pool_size = DEFAULT_CLIENT_MIN_POOL_SIZE;
    int64_t tmp_client_min_pool_size = 0;
    storage_uri_.GetParamAs("client_min_pool_size", tmp_client_min_pool_size);
    if (tmp_client_min_pool_size > 0) {
        client_min_pool_size = tmp_client_min_pool_size;
    }

    client_pool_ = std::make_shared<DynamicClientPool<RedisClient>>(
        [this]() -> std::shared_ptr<RedisClient> {
            auto client = this->CreateRedisClient();
            if (!client || !client->Open()) {
                return nullptr;
            }
            return client;
        },
        client_min_pool_size,
        client_max_pool_size);
    if (!client_pool_->Initialize()) {
        KVCM_LOG_ERROR("meta redis client_pool init faild");
        return EC_ERROR;
    }
    KVCM_LOG_INFO("meta redis backend open successfully, redis client pool size min[%d], max[%d], instance[%s]",
                  client_min_pool_size,
                  client_max_pool_size,
                  instance_id_.c_str());
    return EC_OK;
}

ErrorCode MetaRedisBackend::Close() noexcept {
    client_pool_.reset();
    KVCM_LOG_INFO("meta redis backend close successfully, instance[%s]", instance_id_.c_str());
    return EC_OK;
}

// ---------------------------------------------------------------------------
// Write operations
// ---------------------------------------------------------------------------

std::vector<ErrorCode> MetaRedisBackend::Put(RequestContext *request_context,
                                             const KeyTypeVec &keys,
                                             const CacheLocationMapVector &locations,
                                             const PropertyMapVector &properties) noexcept {
    const int64_t serde_begin = TimestampUtil::GetCurrentTimeUs();
    FieldMapVec field_maps(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        field_maps[i] = codec_.SerializeToFieldMap(locations[i], properties[i]);
    }
    const int64_t serde_us = TimestampUtil::GetCurrentTimeUs() - serde_begin;
    auto *service_metrics_collector =
        request_context ? dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector()) : nullptr;
    KVCM_METRICS_COLLECTOR_SET_METRICS(service_metrics_collector, meta_searcher, index_serialize_time_us, serde_us);

    auto handle = client_pool_->AcquireClient(timeout_ms_);
    if (!handle) {
        KVCM_INTERVAL_LOG_WARN(10, "put fail, fail to acquire redis client, instance[%s]", instance_id_.c_str());
        return std::vector<ErrorCode>(keys.size(), EC_TIMEOUT);
    }
    std::vector<std::string> full_keys = AppendPrefixToKeys(cache_key_prefix_, keys);
    return handle->Set(full_keys, field_maps);
}

std::vector<ErrorCode> MetaRedisBackend::Upsert(RequestContext *request_context,
                                                const KeyTypeVec &keys,
                                                const CacheLocationMapVector &locations,
                                                const PropertyMapVector &properties) noexcept {
    const int64_t serde_begin = TimestampUtil::GetCurrentTimeUs();
    FieldMapVec field_maps(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        field_maps[i] = codec_.SerializeToFieldMap(locations[i], properties[i]);
    }
    const int64_t serde_us = TimestampUtil::GetCurrentTimeUs() - serde_begin;
    auto *service_metrics_collector =
        request_context ? dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector()) : nullptr;
    KVCM_METRICS_COLLECTOR_SET_METRICS(service_metrics_collector, meta_searcher, index_serialize_time_us, serde_us);

    auto handle = client_pool_->AcquireClient(timeout_ms_);
    if (!handle) {
        KVCM_INTERVAL_LOG_WARN(10, "upsert fail, fail to acquire redis client, instance[%s]", instance_id_.c_str());
        return std::vector<ErrorCode>(keys.size(), EC_TIMEOUT);
    }
    std::vector<std::string> full_keys = AppendPrefixToKeys(cache_key_prefix_, keys);
    return handle->Upsert(full_keys, field_maps);
}

std::vector<ErrorCode> MetaRedisBackend::Delete(RequestContext * /*request_context*/, const KeyTypeVec &keys) noexcept {
    auto handle = client_pool_->AcquireClient(timeout_ms_);
    if (!handle) {
        KVCM_INTERVAL_LOG_WARN(10, "delete fail, fail to acquire redis client, instance[%s]", instance_id_.c_str());
        return std::vector<ErrorCode>(keys.size(), EC_TIMEOUT);
    }
    std::vector<std::string> full_keys = AppendPrefixToKeys(cache_key_prefix_, keys);
    return handle->Delete(full_keys);
}

std::vector<ErrorCode> MetaRedisBackend::DeleteLocations(RequestContext * /*request_context*/,
                                                         const KeyTypeVec &keys,
                                                         const LocationIdsPerKey &location_ids) noexcept {
    // Convert location ids to field names with PROPERTY_LOCATION_PREFIX for Redis DeleteFields.
    std::vector<std::vector<std::string>> field_names_vec(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        field_names_vec[i].reserve(location_ids[i].size());
        for (const auto &loc_id : location_ids[i]) {
            field_names_vec[i].push_back(PROPERTY_LOCATION_PREFIX + loc_id);
        }
    }

    auto handle = client_pool_->AcquireClient(timeout_ms_);
    if (!handle) {
        KVCM_INTERVAL_LOG_WARN(
            10, "delete locations fail, fail to acquire redis client, instance[%s]", instance_id_.c_str());
        return std::vector<ErrorCode>(keys.size(), EC_TIMEOUT);
    }
    std::vector<std::string> full_keys = AppendPrefixToKeys(cache_key_prefix_, keys);
    return handle->DeleteFields(full_keys, field_names_vec);
}

// ---------------------------------------------------------------------------
// Read operations
// ---------------------------------------------------------------------------

std::vector<ErrorCode> MetaRedisBackend::Get(RequestContext *request_context,
                                             const KeyTypeVec &keys,
                                             CacheLocationMapVector &out_locations,
                                             PropertyMapVector &out_properties) noexcept {
    const std::vector<std::string> full_keys = AppendPrefixToKeys(cache_key_prefix_, keys);
    FieldMapVec field_maps;
    std::vector<ErrorCode> results;
    {
        ClientPool<RedisClient>::ClientHandle handle = client_pool_->AcquireClient(timeout_ms_);
        if (!handle) {
            KVCM_INTERVAL_LOG_WARN(10, "get fail, fail to acquire redis client, instance[%s]", instance_id_.c_str());
            return std::vector<ErrorCode>(keys.size(), EC_TIMEOUT);
        }
        results = handle->GetAllFields(full_keys, field_maps);
    }

    const int64_t serde_begin = TimestampUtil::GetCurrentTimeUs();
    out_locations.resize(keys.size());
    out_properties.resize(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        if (results[i] != EC_OK) {
            continue;
        }
        ErrorCode ec = codec_.DeserializeFieldMap(field_maps[i], out_locations[i], &out_properties[i]);
        if (ec != EC_OK) {
            KVCM_LOG_ERROR("get deserialize failed, key[%ld], instance[%s]", keys[i], instance_id_.c_str());
            results[i] = ec;
        }
    }
    const int64_t serde_us = TimestampUtil::GetCurrentTimeUs() - serde_begin;
    auto *service_metrics_collector =
        request_context ? dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector()) : nullptr;
    KVCM_METRICS_COLLECTOR_SET_METRICS(service_metrics_collector, meta_searcher, index_deserialize_time_us, serde_us);
    return results;
}

std::vector<ErrorCode> MetaRedisBackend::GetLocations(RequestContext *request_context,
                                                      const KeyTypeVec &keys,
                                                      CacheLocationMapVector &out_locations) noexcept {
    auto handle = client_pool_->AcquireClient(timeout_ms_);
    if (!handle) {
        KVCM_INTERVAL_LOG_WARN(
            10, "get locations fail, fail to acquire redis client, instance[%s]", instance_id_.c_str());
        return std::vector<ErrorCode>(keys.size(), EC_TIMEOUT);
    }
    std::vector<std::string> full_keys = AppendPrefixToKeys(cache_key_prefix_, keys);
    FieldMapVec field_maps;
    std::vector<ErrorCode> results = handle->GetAllFields(full_keys, field_maps);

    const int64_t serde_begin = TimestampUtil::GetCurrentTimeUs();
    out_locations.resize(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        if (results[i] != EC_OK) {
            continue;
        }
        ErrorCode ec = codec_.DeserializeFieldMap(field_maps[i], out_locations[i], nullptr);
        if (ec != EC_OK) {
            KVCM_LOG_ERROR("get locations deserialize failed, key[%ld], instance[%s]", keys[i], instance_id_.c_str());
            results[i] = ec;
        }
    }
    const int64_t serde_us = TimestampUtil::GetCurrentTimeUs() - serde_begin;
    auto *service_metrics_collector =
        request_context ? dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector()) : nullptr;
    KVCM_METRICS_COLLECTOR_SET_METRICS(service_metrics_collector, meta_searcher, index_deserialize_time_us, serde_us);
    return results;
}

std::vector<std::vector<ErrorCode>> MetaRedisBackend::GetLocations(RequestContext *request_context,
                                                                   const KeyTypeVec &keys,
                                                                   const LocationIdsPerKey &location_ids,
                                                                   LocationsPerKey &out_locations) noexcept {
    assert(keys.size() == location_ids.size());

    // Build per-key field names to fetch only requested locations.
    std::vector<std::vector<std::string>> field_names_vec(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        field_names_vec[i].reserve(location_ids[i].size());
        for (const auto &loc_id : location_ids[i]) {
            field_names_vec[i].push_back(PROPERTY_LOCATION_PREFIX + loc_id);
        }
    }

    auto handle = client_pool_->AcquireClient(timeout_ms_);
    if (!handle) {
        KVCM_INTERVAL_LOG_WARN(
            10, "get locations by id fail, fail to acquire redis client, instance[%s]", instance_id_.c_str());
        std::vector<std::vector<ErrorCode>> results(keys.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            results[i].assign(location_ids[i].size(), EC_TIMEOUT);
        }
        return results;
    }
    std::vector<std::string> full_keys = AppendPrefixToKeys(cache_key_prefix_, keys);
    FieldMapVec field_maps;
    std::vector<ErrorCode> key_results = handle->Get(full_keys, field_names_vec, field_maps);

    const int64_t serde_begin = TimestampUtil::GetCurrentTimeUs();
    std::vector<std::vector<ErrorCode>> results(keys.size());
    out_locations.resize(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        out_locations[i].resize(location_ids[i].size());
        if (key_results[i] != EC_OK) {
            results[i].assign(location_ids[i].size(), key_results[i]);
            continue;
        }
        results[i].resize(location_ids[i].size());
        for (size_t j = 0; j < location_ids[i].size(); ++j) {
            auto it = field_maps[i].find(field_names_vec[i][j]);
            if (it == field_maps[i].end() || it->second.empty()) {
                results[i][j] = EC_NOENT;
                continue;
            }
            auto location = std::make_shared<CacheLocation>();
            if (!codec_.DeserializeLocation(location_ids[i][j], it->second, *location)) {
                results[i][j] = EC_CORRUPTION;
                continue;
            }
            out_locations[i][j] = std::move(location);
            results[i][j] = EC_OK;
        }
    }
    const int64_t serde_us = TimestampUtil::GetCurrentTimeUs() - serde_begin;
    auto *service_metrics_collector =
        request_context ? dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector()) : nullptr;
    KVCM_METRICS_COLLECTOR_SET_METRICS(service_metrics_collector, meta_searcher, index_deserialize_time_us, serde_us);
    return results;
}

std::vector<ErrorCode> MetaRedisBackend::GetLocationIds(RequestContext * /*request_context*/,
                                                        const KeyTypeVec &keys,
                                                        LocationIdsPerKey &out_location_ids) noexcept {
    auto handle = client_pool_->AcquireClient(timeout_ms_);
    if (!handle) {
        KVCM_INTERVAL_LOG_WARN(
            10, "get location ids fail, fail to acquire redis client, instance[%s]", instance_id_.c_str());
        return std::vector<ErrorCode>(keys.size(), EC_TIMEOUT);
    }
    std::vector<std::string> full_keys = AppendPrefixToKeys(cache_key_prefix_, keys);
    std::vector<std::vector<std::string>> raw_field_names_vec;
    std::vector<ErrorCode> results =
        handle->GetFieldNamesWithPrefix(full_keys, PROPERTY_LOCATION_PREFIX, raw_field_names_vec);

    out_location_ids.resize(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        if (results[i] != EC_OK) {
            continue;
        }
        out_location_ids[i].reserve(raw_field_names_vec[i].size());
        for (const auto &field_name : raw_field_names_vec[i]) {
            if (field_name.size() > PROPERTY_LOCATION_PREFIX.size() &&
                field_name.rfind(PROPERTY_LOCATION_PREFIX, 0) == 0) {
                out_location_ids[i].push_back(field_name.substr(PROPERTY_LOCATION_PREFIX.size()));
            }
        }
    }
    return results;
}

std::vector<ErrorCode> MetaRedisBackend::GetProperties(RequestContext * /*request_context*/,
                                                       const KeyTypeVec &keys,
                                                       const std::vector<std::string> &field_names,
                                                       PropertyMapVector &out_properties) noexcept {
    auto handle = client_pool_->AcquireClient(timeout_ms_);
    if (!handle) {
        KVCM_INTERVAL_LOG_WARN(
            10, "get properties fail, fail to acquire redis client, instance[%s]", instance_id_.c_str());
        return std::vector<ErrorCode>(keys.size(), EC_TIMEOUT);
    }
    std::vector<std::string> full_keys = AppendPrefixToKeys(cache_key_prefix_, keys);
    FieldMapVec field_maps;
    std::vector<ErrorCode> results = handle->Get(full_keys, field_names, field_maps);

    out_properties.resize(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        if (results[i] != EC_OK) {
            continue;
        }
        // Properties are stored as plain fields (no PROPERTY_LOCATION_PREFIX).
        out_properties[i] = std::move(field_maps[i]);
    }
    return results;
}

// ---------------------------------------------------------------------------
// Key-level operations
// ---------------------------------------------------------------------------

std::vector<ErrorCode> MetaRedisBackend::Exists(RequestContext * /*request_context*/,
                                                const KeyTypeVec &keys,
                                                std::vector<bool> &out_is_exist_vec) noexcept {
    auto handle = client_pool_->AcquireClient(timeout_ms_);
    if (!handle) {
        KVCM_INTERVAL_LOG_WARN(10, "exists fail, fail to acquire redis client, instance[%s]", instance_id_.c_str());
        return std::vector<ErrorCode>(keys.size(), EC_TIMEOUT);
    }
    std::vector<std::string> full_keys = AppendPrefixToKeys(cache_key_prefix_, keys);
    return handle->Exists(full_keys, out_is_exist_vec);
}

std::vector<ErrorCode> MetaRedisBackend::ExistsLocation(RequestContext * /*request_context*/,
                                                        const KeyTypeVec &keys,
                                                        std::vector<bool> &out_exists) noexcept {
    auto handle = client_pool_->AcquireClient(timeout_ms_);
    if (!handle) {
        KVCM_INTERVAL_LOG_WARN(
            10, "exists location fail, fail to acquire redis client, instance[%s]", instance_id_.c_str());
        return std::vector<ErrorCode>(keys.size(), EC_TIMEOUT);
    }
    std::vector<std::string> full_keys = AppendPrefixToKeys(cache_key_prefix_, keys);
    return handle->ExistsFieldWithPrefix(full_keys, PROPERTY_LOCATION_PREFIX, out_exists);
}

ErrorCode MetaRedisBackend::ListKeys(RequestContext * /*request_context*/,
                                     const std::string &cursor,
                                     const int64_t limit,
                                     std::string &out_next_cursor,
                                     KeyTypeVec &out_keys) noexcept {
    return ScanKeys(std::nullopt, cursor, limit, out_next_cursor, out_keys);
}

ErrorCode MetaRedisBackend::GetScanShardCount(int32_t &out_shard_count) noexcept {
    out_shard_count = 0;
    ClientPool<RedisClient>::ClientHandle handle = client_pool_->AcquireClient(timeout_ms_);
    return handle ? handle->GetClusterNodeCount(out_shard_count) : EC_TIMEOUT;
}

ErrorCode MetaRedisBackend::ListKeysInShard(RequestContext * /*request_context*/,
                                            int32_t shard_idx,
                                            const std::string &cursor,
                                            int64_t limit,
                                            std::string &out_next_cursor,
                                            KeyTypeVec &out_keys) noexcept {
    return ScanKeys(shard_idx, cursor, limit, out_next_cursor, out_keys);
}

ErrorCode MetaRedisBackend::ScanKeys(std::optional<int32_t> shard_idx,
                                     const std::string &cursor,
                                     int64_t limit,
                                     std::string &out_next_cursor,
                                     KeyTypeVec &out_keys) noexcept {
    out_keys.clear();
    std::vector<std::string> full_keys;
    {
        ClientPool<RedisClient>::ClientHandle handle = client_pool_->AcquireClient(timeout_ms_);
        if (!handle) {
            KVCM_INTERVAL_LOG_WARN(10, "list keys failed to acquire redis client, instance[%s]", instance_id_.c_str());
            return EC_TIMEOUT;
        }
        const ErrorCode ec =
            shard_idx ? handle->IScan(*shard_idx, cache_key_prefix_, cursor, limit, out_next_cursor, full_keys)
                      : handle->Scan(cache_key_prefix_, cursor, limit, out_next_cursor, full_keys);
        if (ec != EC_OK) {
            return ec;
        }
    }
    return StripPrefixInKeys(cache_key_prefix_, instance_id_, full_keys, out_keys) ? EC_OK : EC_ERROR;
}

ErrorCode MetaRedisBackend::ProbeIdleReclaimKeys(RequestContext * /*request_context*/,
                                                 const std::string &cursor,
                                                 std::string &next_cursor,
                                                 bool &has_keys) noexcept {
    auto handle = client_pool_->AcquireClient(timeout_ms_);
    if (!handle) {
        return EC_TIMEOUT;
    }
    std::vector<std::string> keys;
    const auto ec = handle->Scan(
        EscapeRedisScanPrefix(cache_key_prefix_), cursor, 256, next_cursor, keys, /*idle_reclaim_timeout_ms=*/2000);
    has_keys = !keys.empty();
    return ec;
}

ErrorCode MetaRedisBackend::ScanLocationsForMaintenance(RequestContext *request_context,
                                                        const std::string &cursor,
                                                        const int64_t limit,
                                                        MaintenanceScanBatch &out) noexcept {
    MaintenanceScanBatch batch;
    ErrorCode ec = ListKeys(request_context, cursor, limit, batch.next_cursor, batch.keys);
    if (ec != EC_OK) {
        out.Clear();
        return ec;
    }
    if (!batch.keys.empty()) {
        batch.location_results = GetLocations(request_context, batch.keys, batch.locations);
    }
    if (batch.locations.size() != batch.keys.size() || batch.location_results.size() != batch.keys.size()) {
        KVCM_LOG_ERROR("maintenance scan result shape mismatch, instance[%s] keys[%zu] locations[%zu] results[%zu]",
                       instance_id_.c_str(),
                       batch.keys.size(),
                       batch.locations.size(),
                       batch.location_results.size());
        out.Clear();
        return EC_ERROR;
    }
    out = std::move(batch);
    return EC_OK;
}

ErrorCode MetaRedisBackend::RandomSample(RequestContext * /*request_context*/,
                                         const int64_t count,
                                         KeyTypeVec &out_keys) noexcept {
    out_keys.clear();
    auto handle = client_pool_->AcquireClient(timeout_ms_);
    if (!handle) {
        KVCM_INTERVAL_LOG_WARN(10, "random fail, fail to acquire redis client, instance[%s]", instance_id_.c_str());
        return EC_TIMEOUT;
    }
    std::vector<std::string> full_keys;
    ErrorCode ec = handle->Rand(cache_key_prefix_, count, full_keys);
    if (ec != EC_OK) {
        KVCM_LOG_ERROR("random fail, rand redis fail, instance[%s]", instance_id_.c_str());
        return ec;
    }
    if (!StripPrefixInKeys(cache_key_prefix_, instance_id_, full_keys, out_keys)) {
        KVCM_LOG_ERROR("random fail, strip key prefix fail, instance[%s]", instance_id_.c_str());
        out_keys.clear();
        return EC_ERROR;
    }
    return EC_OK;
}

ErrorCode MetaRedisBackend::SampleReclaimKeys(RequestContext * /*request_context*/,
                                              const int64_t count,
                                              KeyTypeVec &out_keys) noexcept {
    return RandomSample(nullptr, count, out_keys);
}

ErrorCode MetaRedisBackend::SampleReclaimCandidates(RequestContext *request_context,
                                                    const int64_t count,
                                                    ReclaimCandidateVector &out_candidates,
                                                    bool require_read_success) noexcept {
    out_candidates.clear();
    if (count <= 0) {
        return EC_OK;
    }
    KeyTypeVec keys;
    const ErrorCode sample_ec = RandomSample(request_context, count, keys);
    if (sample_ec != EC_OK || keys.empty()) {
        return sample_ec;
    }

    PropertyMapVector properties;
    const std::vector<ErrorCode> property_results =
        GetProperties(request_context, keys, {PROPERTY_LRU_TIME}, properties);
    if (require_read_success) {
        if (property_results.size() != keys.size() || properties.size() != keys.size()) {
            return EC_ERROR;
        }
        for (const auto ec : property_results) {
            if (ec != EC_OK && ec != EC_NOENT) {
                return ec;
            }
        }
    }
    bool all_properties_available = property_results.size() == keys.size() && properties.size() == keys.size();
    if (all_properties_available) {
        for (const ErrorCode ec : property_results) {
            if (ec != EC_OK) {
                all_properties_available = false;
                break;
            }
        }
    }

    out_candidates.reserve(keys.size());
    if (!require_read_success && !all_properties_available) {
        KVCM_INTERVAL_LOG_WARN(10,
                               "sample reclaim candidate properties unavailable, use zero lru time, instance[%s]",
                               instance_id_.c_str());
        for (const KeyType key : keys) {
            out_candidates.push_back({key, 0});
        }
        return EC_OK;
    }

    for (size_t i = 0; i < keys.size(); ++i) {
        // A missing LRU field maps to EC_NOENT, just like a missing key.
        // Keep the candidate at time zero; later Location reads exclude keys
        // that actually disappeared, without an additional existence query.
        int64_t last_access_time_us = 0;
        const auto it = properties[i].find(PROPERTY_LRU_TIME);
        if (it == properties[i].end() || !StringUtil::StrToInt64(it->second.c_str(), last_access_time_us)) {
            KVCM_INTERVAL_LOG_WARN(
                10, "sample reclaim candidate has missing or malformed lru time, instance[%s]", instance_id_.c_str());
            last_access_time_us = 0;
        }
        out_candidates.push_back({keys[i], last_access_time_us});
    }
    return EC_OK;
}

// ---------------------------------------------------------------------------
// Metadata
// ---------------------------------------------------------------------------

ErrorCode MetaRedisBackend::BindIdleMetadata(const std::string &registration, uint64_t epoch, bool pending) noexcept {
    auto handle = client_pool_->AcquireClient(timeout_ms_);
    if (!handle) {
        return EC_TIMEOUT;
    }
    metadata_fence_ = {registration, std::to_string(epoch)};
    bool ok = false;
    handle->BatchWrite({metadata_fence_.Command(metadata_key_, pending ? "resume" : "bind")}, ok);
    return ok ? EC_OK : EC_ERROR;
}

ErrorCode MetaRedisBackend::PutMetaData(const FieldMap &field_map) noexcept {
    auto handle = client_pool_->AcquireClient(timeout_ms_);
    if (!handle) {
        KVCM_INTERVAL_LOG_WARN(
            10, "put metadata fail, fail to acquire redis client, instance[%s]", instance_id_.c_str());
        return EC_TIMEOUT;
    }
    if (!metadata_fence_.registration.empty()) {
        bool ok = false;
        handle->BatchWrite({metadata_fence_.Command(metadata_key_, "put", field_map)}, ok);
        return ok ? EC_OK : EC_ERROR;
    }
    auto error_codes = handle->Set({metadata_key_}, {field_map});
    assert(error_codes.size() == 1);
    return error_codes[0];
}

ErrorCode MetaRedisBackend::GetMetaData(FieldMap &out_field_map) noexcept {
    auto handle = client_pool_->AcquireClient(timeout_ms_);
    if (!handle) {
        KVCM_INTERVAL_LOG_WARN(10, "get fail, fail to acquire redis client, instance[%s]", instance_id_.c_str());
        return EC_TIMEOUT;
    }
    FieldMapVec maps;
    auto error_codes = handle->GetAllFields({metadata_key_}, maps);
    assert(error_codes.size() == 1);
    if (error_codes[0] == EC_OK) {
        assert(maps.size() == 1);
        out_field_map = std::move(maps[0]);
    }
    return error_codes[0];
}

ErrorCode MetaRedisBackend::DeleteMetaData() noexcept {
    auto handle = client_pool_->AcquireClient(timeout_ms_);
    if (!handle) {
        return EC_TIMEOUT;
    }
    if (!metadata_fence_.registration.empty()) {
        bool ok = false;
        handle->BatchWrite({metadata_fence_.Command(metadata_key_, "delete")}, ok);
        return ok ? EC_OK : EC_ERROR;
    }
    const auto results = handle->Delete({metadata_key_});
    if (results.size() != 1) {
        return EC_ERROR;
    }
    return results[0] == EC_NOENT ? EC_OK : results[0];
}

} // namespace kv_cache_manager
