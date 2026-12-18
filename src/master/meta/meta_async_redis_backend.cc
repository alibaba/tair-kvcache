#include "src/master/meta/meta_async_redis_backend.h"

#include <algorithm>
#include <chrono>
#include <exception>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "src/master/common/bounded_parallel.h"
#include "src/master/common/env_util.h"
#include "src/master/common/logger.h"
#include "src/master/common/request_context.h"
#include "src/master/common/string_util.h"
#include "src/master/common/timestamp_util.h"
#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/meta/cache_location.h"
#include "src/master/meta/common.h"
#include "src/master/meta/utils.h"
#include "src/master/metrics/metrics_collector.h"

namespace kv_cache_manager {

namespace {

bool AcceptPreviousWriteResult(WriteOpType type, ErrorCode ec) noexcept {
    return ec == EC_OK || ((type == WriteOpType::kDelete || type == WriteOpType::kDeleteLocations) && ec == EC_NOENT);
}

} // namespace

MetaAsyncRedisBackend::~MetaAsyncRedisBackend() { [[maybe_unused]] ErrorCode _ = Close(); }

std::string MetaAsyncRedisBackend::GetStorageType() noexcept { return META_ASYNC_REDIS_BACKEND_TYPE_STR; }

// ---------------------------------------------------------------------------
// Init / Open / Close
// ---------------------------------------------------------------------------

std::shared_ptr<RedisClient> MetaAsyncRedisBackend::CreateRedisClient() const {
    return std::make_shared<RedisClient>(storage_uri_, RedisClient::ConnectionType::kMetaStorage);
}

autil::ThreadPtr MetaAsyncRedisBackend::CreateConsumerThread(int queue_id) {
    return autil::Thread::createThread([this, queue_id] { ConsumerLoop(queue_id); }, "kvcm_consumer");
}

ErrorCode MetaAsyncRedisBackend::Init(const std::string &instance_id,
                                      const std::shared_ptr<MetaStorageBackendConfig> &config) noexcept {
    if (instance_id.empty()) {
        KVCM_LOG_ERROR("fail to init meta async redis backend, invalid empty instance id");
        return EC_BADARGS;
    }
    instance_id_ = instance_id;
    cache_key_prefix_ = "kvcache:instance_" + instance_id_ + ":cache_";
    metadata_key_ = "kvcache:instance_" + instance_id_ + ":metadata";

    if (!config) {
        KVCM_LOG_ERROR("fail to init meta async redis backend, invalid nullptr config");
        return EC_BADARGS;
    }
    if (config->GetStorageUri().empty()) {
        KVCM_LOG_ERROR("fail to init meta async redis backend, invalid empty storage uri, instance[%s]",
                       instance_id_.c_str());
        return EC_BADARGS;
    }

    storage_uri_ = StandardUri::FromUri(config->GetStorageUri());
    memory_primary_ = config->GetMemoryPrimary();

    auto parse_config_param = [&](const char *key, auto &target) {
        int64_t value = static_cast<int64_t>(target);
        storage_uri_.GetParamAs(key, value);
        target = static_cast<std::remove_reference_t<decltype(target)>>(value);
    };
    parse_config_param("timeout_ms", timeout_ms_);
    parse_config_param("async_queue_count", queue_count_);
    parse_config_param("async_max_batch", max_batch_size_);
    parse_config_param("async_wait_us", batch_wait_timeout_us_);
    parse_config_param("async_max_size", queue_max_size_);
    parse_config_param("async_enqueue_timeout_ms", enqueue_timeout_ms_);
    parse_config_param("async_sync_timeout_ms", sync_timeout_ms_);
    parse_config_param("async_drain_ms", drain_timeout_ms_);
    constexpr int32_t kDefaultOpenConcurrency = 8;
    open_concurrency_ =
        EnvUtil::GetEnv("kvcm.meta_async_redis.open_concurrency",
                        EnvUtil::GetEnv("kvcm_meta_async_redis_open_concurrency", kDefaultOpenConcurrency));
    if (open_concurrency_ <= 0 || open_concurrency_ > 64) {
        KVCM_LOG_WARN(
            "invalid async Redis open concurrency[%d], using default[%d]", open_concurrency_, kDefaultOpenConcurrency);
        open_concurrency_ = kDefaultOpenConcurrency;
    }

    constexpr int32_t kMaxQueueCount = 2048;
    if (queue_count_ <= 0 || queue_count_ > kMaxQueueCount || max_batch_size_ <= 0 || batch_wait_timeout_us_ <= 0 ||
        queue_max_size_ <= 0 || enqueue_timeout_ms_ < 0 || sync_timeout_ms_ <= 0 || drain_timeout_ms_ <= 0) {
        KVCM_LOG_ERROR("fail to init meta async redis backend, invalid async config, instance[%s], queue_count[%d], "
                       "max_batch[%ld], wait_timeout_us[%ld], max_size[%ld], enqueue_timeout_ms[%ld], "
                       "sync_timeout_ms[%ld], drain_timeout_ms[%ld]",
                       instance_id_.c_str(),
                       queue_count_,
                       max_batch_size_,
                       batch_wait_timeout_us_,
                       queue_max_size_,
                       enqueue_timeout_ms_,
                       sync_timeout_ms_,
                       drain_timeout_ms_);
        return EC_BADARGS;
    }

    KVCM_LOG_INFO("meta async redis backend init ok, instance[%s], queue_count[%d], max_batch[%ld], "
                  "wait_timeout_us[%ld], max_size[%ld], enqueue_timeout_ms[%ld], sync_timeout_ms[%ld], "
                  "drain_timeout_ms[%ld]",
                  instance_id_.c_str(),
                  queue_count_,
                  max_batch_size_,
                  batch_wait_timeout_us_,
                  queue_max_size_,
                  enqueue_timeout_ms_,
                  sync_timeout_ms_,
                  drain_timeout_ms_);
    return EC_OK;
}

ErrorCode MetaAsyncRedisBackend::Open() noexcept {
    if (is_running_.load(std::memory_order_acquire)) {
        return EC_OK;
    }
    try {
        consumer_clients_.resize(queue_count_);
        const auto open_ec = RunBoundedParallel(queue_count_, open_concurrency_, [this](size_t i) {
            auto client = CreateRedisClient();
            if (!client || !client->Open()) {
                KVCM_LOG_ERROR("async redis backend open failed, cannot create consumer client[%zu], instance[%s]",
                               i,
                               instance_id_.c_str());
                return EC_ERROR;
            }
            // Preallocated slots let workers publish their own clients without locking.
            consumer_clients_[i] = std::move(client);
            return EC_OK;
        });
        if (open_ec != EC_OK) {
            KVCM_LOG_ERROR("async redis backend open failed during consumer connection startup, instance[%s], "
                           "open concurrency[%d], ec[%d]",
                           instance_id_.c_str(),
                           open_concurrency_,
                           open_ec);
            CleanupResources();
            return EC_ERROR;
        }

        constexpr int32_t DEFAULT_CLIENT_MIN_POOL_SIZE = 0;
        const int32_t client_max_pool_size = GetRedisClientMaxPoolSize(storage_uri_);
        int32_t client_min_pool_size = DEFAULT_CLIENT_MIN_POOL_SIZE;
        int64_t tmp_client_min_pool_size = 0;
        storage_uri_.GetParamAs("client_min_pool_size", tmp_client_min_pool_size);
        if (tmp_client_min_pool_size > 0) {
            client_min_pool_size = tmp_client_min_pool_size;
        }
        read_client_pool_ = std::make_shared<DynamicClientPool<RedisClient>>(
            [this]() -> std::shared_ptr<RedisClient> {
                auto client = this->CreateRedisClient();
                if (!client || !client->Open()) {
                    return nullptr;
                }
                return client;
            },
            client_min_pool_size,
            client_max_pool_size);
        if (!read_client_pool_->Initialize()) {
            KVCM_LOG_ERROR("async redis backend open failed, read_client_pool init failed, instance[%s]",
                           instance_id_.c_str());
            CleanupResources();
            return EC_ERROR;
        }

        queues_.resize(queue_count_);
        for (int i = 0; i < queue_count_; ++i) {
            queues_[i] = std::make_unique<MpscWriteQueue>();
        }
        consumer_threads_.reserve(queue_count_);
        is_running_.store(true, std::memory_order_release);
        for (int i = 0; i < queue_count_; ++i) {
            auto consumer = CreateConsumerThread(i);
            if (!consumer) {
                KVCM_LOG_ERROR(
                    "async redis backend consumer startup failed, instance[%s], consumer[%d]", instance_id_.c_str(), i);
                [[maybe_unused]] const auto ec = Close();
                return EC_ERROR;
            }
            consumer_threads_.push_back(std::move(consumer));
        }

        KVCM_LOG_INFO("meta async redis backend open ok, instance[%s], %d consumer threads started, "
                      "read client pool size min[%d], max[%d], open concurrency[%d]",
                      instance_id_.c_str(),
                      queue_count_,
                      client_min_pool_size,
                      client_max_pool_size,
                      open_concurrency_);
        return EC_OK;
    } catch (const std::exception &e) {
        KVCM_LOG_ERROR("async redis backend open threw, instance[%s], error[%s]", instance_id_.c_str(), e.what());
    } catch (...) {
        KVCM_LOG_ERROR("async redis backend open threw, instance[%s]", instance_id_.c_str());
    }
    // Consumers must stop before their queues and clients can be released.
    if (is_running_.load(std::memory_order_acquire)) {
        [[maybe_unused]] const auto ec = Close();
    } else {
        CleanupResources();
    }
    return EC_ERROR;
}

ErrorCode MetaAsyncRedisBackend::Close() noexcept {
    if (!is_running_.exchange(false, std::memory_order_acq_rel)) {
        return EC_OK;
    }

    for (auto &q : queues_) {
        if (q) {
            q->NotifyConsumer();
        }
    }

    for (auto &t : consumer_threads_) {
        t->join();
    }
    consumer_threads_.clear();

    CleanupResources();

    KVCM_LOG_INFO("meta async redis backend closed, instance[%s]", instance_id_.c_str());
    return EC_OK;
}

void MetaAsyncRedisBackend::CleanupResources() noexcept {
    for (auto &client : consumer_clients_) {
        if (client) {
            client->Close();
        }
    }
    consumer_clients_.clear();

    read_client_pool_.reset();
    queues_.clear();
}

int MetaAsyncRedisBackend::GetQueueIndexForKey(KeyType key) const noexcept {
    return static_cast<int>(HashKey(key) % queue_count_);
}

// ==================== Write Operations (async enqueue) ====================

bool MetaAsyncRedisBackend::ReserveQueueCapacity(int queue_id, int64_t key_count, bool best_effort_backup) {
    const int64_t capacity_key_count = std::max<int64_t>(key_count, 1);
    const bool reserved =
        best_effort_backup
            ? queues_[queue_id]->TryReserve(capacity_key_count, queue_max_size_)
            : queues_[queue_id]->WaitAndReserve(capacity_key_count, queue_max_size_, enqueue_timeout_ms_ * 1000);
    if (!reserved && best_effort_backup) {
        (key_count ? stats_dropped_key_count_ : stats_dropped_metadata_count_)
            .fetch_add(key_count ? key_count : 1, std::memory_order_relaxed);
    }
    if (!reserved && !best_effort_backup) {
        KVCM_INTERVAL_LOG_WARN(10,
                               "async redis enqueue timeout, queue[%d] key_size[%ld] incoming_keys[%ld], instance[%s]",
                               queue_id,
                               queues_[queue_id]->GetKeySize(),
                               capacity_key_count,
                               instance_id_.c_str());
    }
    return reserved;
}

std::vector<ErrorCode> MetaAsyncRedisBackend::EnqueueWriteOp(RequestContext *request_context,
                                                             WriteOpType type,
                                                             const KeyTypeVec &keys,
                                                             const FieldMapVec *field_maps,
                                                             const CacheLocationMapVector *locations,
                                                             const LocationIdsPerKey *location_ids,
                                                             const std::vector<ErrorCode> *previous_error_codes,
                                                             bool force_enqueue) noexcept {
    if (keys.empty()) {
        return {};
    }
    const int64_t enqueue_begin_us = TimestampUtil::GetSteadyTimeUs();

    std::unordered_map<int, std::vector<size_t>> queue_to_indices;
    for (size_t i = 0; i < keys.size(); ++i) {
        if (previous_error_codes && !AcceptPreviousWriteResult(type, (*previous_error_codes)[i])) {
            continue;
        }
        queue_to_indices[GetQueueIndexForKey(keys[i])].push_back(i);
    }

    int64_t enqueue_timeout_key_count = 0;
    const bool best_effort_backup = memory_primary_ && previous_error_codes;
    std::vector<ErrorCode> error_codes =
        previous_error_codes ? *previous_error_codes : std::vector<ErrorCode>(keys.size(), EC_OK);
    for (auto &[qi, indices] : queue_to_indices) {
        const int64_t incoming_key_count = static_cast<int64_t>(indices.size());
        if (!force_enqueue && !ReserveQueueCapacity(qi, incoming_key_count, best_effort_backup)) {
            enqueue_timeout_key_count += incoming_key_count;
            for (size_t idx : indices) {
                error_codes[idx] = EC_TIMEOUT;
            }
            continue;
        }

        WriteOp sub_op;
        sub_op.type = type;
        sub_op.keys.reserve(indices.size());
        if (field_maps) {
            sub_op.field_maps.reserve(indices.size());
            sub_op.locations.reserve(indices.size());
        }
        if (location_ids) {
            sub_op.field_names_vec.reserve(indices.size());
        }
        for (size_t idx : indices) {
            sub_op.keys.push_back(keys[idx]);
            if (field_maps) {
                sub_op.field_maps.push_back((*field_maps)[idx]);
                sub_op.locations.push_back((*locations)[idx]);
            }
            if (location_ids) {
                auto &field_names = sub_op.field_names_vec.emplace_back();
                field_names.reserve((*location_ids)[idx].size());
                for (const auto &location_id : (*location_ids)[idx]) {
                    field_names.push_back(PROPERTY_LOCATION_PREFIX + location_id);
                }
            }
        }

        if (force_enqueue) {
            queues_[qi]->PushUnbounded(QueueItem{std::move(sub_op)}, incoming_key_count);
        } else {
            queues_[qi]->PushReserved(QueueItem{std::move(sub_op)}, incoming_key_count);
        }
        for (size_t idx : indices) {
            error_codes[idx] = EC_OK;
        }
    }

    const int64_t enqueue_time_us = TimestampUtil::GetSteadyTimeUs() - enqueue_begin_us;

    if (request_context) {
        auto *mc = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
        KVCM_METRICS_COLLECTOR_SET_METRICS(
            mc, meta_indexer, async_enqueue_timeout_key_count, enqueue_timeout_key_count);
        KVCM_METRICS_COLLECTOR_SET_METRICS(mc, meta_indexer, async_enqueue_time_us, enqueue_time_us);
    }

    return error_codes;
}

std::vector<ErrorCode> MetaAsyncRedisBackend::Put(RequestContext *request_context,
                                                  const KeyTypeVec &keys,
                                                  const CacheLocationMapVector &locations,
                                                  const PropertyMapVector &properties) noexcept {
    return EnqueueWriteOp(request_context, WriteOpType::kPut, keys, &properties, &locations, nullptr, nullptr);
}

std::vector<ErrorCode> MetaAsyncRedisBackend::Put(RequestContext *request_context,
                                                  const KeyTypeVec &keys,
                                                  const CacheLocationMapVector &locations,
                                                  const PropertyMapVector &properties,
                                                  const std::vector<ErrorCode> &previous_error_codes) noexcept {
    return EnqueueWriteOp(
        request_context, WriteOpType::kPut, keys, &properties, &locations, nullptr, &previous_error_codes);
}

std::vector<ErrorCode> MetaAsyncRedisBackend::Upsert(RequestContext *request_context,
                                                     const KeyTypeVec &keys,
                                                     const CacheLocationMapVector &locations,
                                                     const PropertyMapVector &properties) noexcept {
    return EnqueueWriteOp(request_context, WriteOpType::kUpsert, keys, &properties, &locations, nullptr, nullptr);
}

std::vector<ErrorCode> MetaAsyncRedisBackend::Upsert(RequestContext *request_context,
                                                     const KeyTypeVec &keys,
                                                     const CacheLocationMapVector &locations,
                                                     const PropertyMapVector &properties,
                                                     const std::vector<ErrorCode> &previous_error_codes) noexcept {
    return EnqueueWriteOp(
        request_context, WriteOpType::kUpsert, keys, &properties, &locations, nullptr, &previous_error_codes);
}

std::vector<ErrorCode> MetaAsyncRedisBackend::ForceUpsert(RequestContext * /*request_context*/,
                                                          const KeyTypeVec &keys,
                                                          const CacheLocationMapVector &locations,
                                                          const PropertyMapVector &properties) noexcept {
    // Preserve the ordinary admission attempt's per-request timeout metrics;
    // the force path is already observable through the real queue size.
    return EnqueueWriteOp(nullptr, WriteOpType::kUpsert, keys, &properties, &locations, nullptr, nullptr, true);
}

std::vector<ErrorCode> MetaAsyncRedisBackend::ForceDelete(RequestContext * /*request_context*/,
                                                          const KeyTypeVec &keys) noexcept {
    return EnqueueWriteOp(nullptr, WriteOpType::kDelete, keys, nullptr, nullptr, nullptr, nullptr, true);
}

std::vector<ErrorCode> MetaAsyncRedisBackend::Delete(RequestContext *request_context, const KeyTypeVec &keys) noexcept {
    return EnqueueWriteOp(request_context, WriteOpType::kDelete, keys, nullptr, nullptr, nullptr, nullptr);
}

std::vector<ErrorCode> MetaAsyncRedisBackend::Delete(RequestContext *request_context,
                                                     const KeyTypeVec &keys,
                                                     const std::vector<ErrorCode> &previous_error_codes) noexcept {
    return EnqueueWriteOp(
        request_context, WriteOpType::kDelete, keys, nullptr, nullptr, nullptr, &previous_error_codes);
}

std::vector<ErrorCode> MetaAsyncRedisBackend::DeleteLocations(RequestContext *request_context,
                                                              const KeyTypeVec &keys,
                                                              const LocationIdsPerKey &location_ids) noexcept {
    return EnqueueWriteOp(
        request_context, WriteOpType::kDeleteLocations, keys, nullptr, nullptr, &location_ids, nullptr);
}

std::vector<ErrorCode>
MetaAsyncRedisBackend::DeleteLocations(RequestContext *request_context,
                                       const KeyTypeVec &keys,
                                       const LocationIdsPerKey &location_ids,
                                       const std::vector<ErrorCode> &previous_error_codes) noexcept {
    return EnqueueWriteOp(
        request_context, WriteOpType::kDeleteLocations, keys, nullptr, nullptr, &location_ids, &previous_error_codes);
}

// ==================== Read Operations (sync passthrough) ====================

std::vector<ErrorCode> MetaAsyncRedisBackend::Get(RequestContext *request_context,
                                                  const KeyTypeVec &keys,
                                                  CacheLocationMapVector &out_locations,
                                                  PropertyMapVector &out_properties) noexcept {
    const std::vector<std::string> full_keys = AppendPrefixToKeys(cache_key_prefix_, keys);
    FieldMapVec field_maps;
    std::vector<ErrorCode> results;
    {
        ClientPool<RedisClient>::ClientHandle handle = read_client_pool_->AcquireClient(timeout_ms_);
        if (!handle) {
            KVCM_INTERVAL_LOG_WARN(
                10, "async redis get fail, fail to acquire read client, instance[%s]", instance_id_.c_str());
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
            KVCM_LOG_ERROR("async redis get deserialize failed, key[%ld], instance[%s]", keys[i], instance_id_.c_str());
            results[i] = ec;
        }
    }
    const int64_t serde_us = TimestampUtil::GetCurrentTimeUs() - serde_begin;
    auto *service_metrics_collector =
        request_context ? dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector()) : nullptr;
    KVCM_METRICS_COLLECTOR_SET_METRICS(service_metrics_collector, meta_searcher, index_deserialize_time_us, serde_us);
    return results;
}

std::vector<ErrorCode> MetaAsyncRedisBackend::GetLocations(RequestContext *request_context,
                                                           const KeyTypeVec &keys,
                                                           CacheLocationMapVector &out_locations) noexcept {
    auto handle = read_client_pool_->AcquireClient(timeout_ms_);
    if (!handle) {
        KVCM_INTERVAL_LOG_WARN(
            10, "async redis get locations fail, fail to acquire read client, instance[%s]", instance_id_.c_str());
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
            KVCM_LOG_ERROR(
                "async redis get locations deserialize failed, key[%ld], instance[%s]", keys[i], instance_id_.c_str());
            results[i] = ec;
        }
    }
    const int64_t serde_us = TimestampUtil::GetCurrentTimeUs() - serde_begin;
    auto *service_metrics_collector =
        request_context ? dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector()) : nullptr;
    KVCM_METRICS_COLLECTOR_SET_METRICS(service_metrics_collector, meta_searcher, index_deserialize_time_us, serde_us);
    return results;
}

std::vector<std::vector<ErrorCode>> MetaAsyncRedisBackend::GetLocations(RequestContext *request_context,
                                                                        const KeyTypeVec &keys,
                                                                        const LocationIdsPerKey &location_ids,
                                                                        LocationsPerKey &out_locations) noexcept {
    std::vector<std::vector<std::string>> field_names_vec(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        field_names_vec[i].reserve(location_ids[i].size());
        for (const auto &loc_id : location_ids[i]) {
            field_names_vec[i].push_back(PROPERTY_LOCATION_PREFIX + loc_id);
        }
    }

    auto handle = read_client_pool_->AcquireClient(timeout_ms_);
    if (!handle) {
        KVCM_INTERVAL_LOG_WARN(10,
                               "async redis get locations by id fail, fail to acquire read client, instance[%s]",
                               instance_id_.c_str());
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

std::vector<ErrorCode> MetaAsyncRedisBackend::GetLocationIds(RequestContext * /*request_context*/,
                                                             const KeyTypeVec &keys,
                                                             LocationIdsPerKey &out_location_ids) noexcept {
    auto handle = read_client_pool_->AcquireClient(timeout_ms_);
    if (!handle) {
        KVCM_INTERVAL_LOG_WARN(
            10, "async redis get location ids fail, fail to acquire read client, instance[%s]", instance_id_.c_str());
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

std::vector<ErrorCode> MetaAsyncRedisBackend::GetProperties(RequestContext * /*request_context*/,
                                                            const KeyTypeVec &keys,
                                                            const std::vector<std::string> &field_names,
                                                            PropertyMapVector &out_properties) noexcept {
    auto handle = read_client_pool_->AcquireClient(timeout_ms_);
    if (!handle) {
        KVCM_INTERVAL_LOG_WARN(
            10, "async redis get properties fail, fail to acquire read client, instance[%s]", instance_id_.c_str());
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
        out_properties[i] = std::move(field_maps[i]);
    }
    return results;
}

std::vector<ErrorCode> MetaAsyncRedisBackend::Exists(RequestContext * /*request_context*/,
                                                     const KeyTypeVec &keys,
                                                     std::vector<bool> &out_is_exist_vec) noexcept {
    auto handle = read_client_pool_->AcquireClient(timeout_ms_);
    if (!handle) {
        KVCM_INTERVAL_LOG_WARN(
            10, "async redis exists fail, fail to acquire read client, instance[%s]", instance_id_.c_str());
        return std::vector<ErrorCode>(keys.size(), EC_TIMEOUT);
    }
    std::vector<std::string> full_keys = AppendPrefixToKeys(cache_key_prefix_, keys);
    return handle->Exists(full_keys, out_is_exist_vec);
}

std::vector<ErrorCode> MetaAsyncRedisBackend::ExistsLocation(RequestContext * /*request_context*/,
                                                             const KeyTypeVec &keys,
                                                             std::vector<bool> &out_exists) noexcept {
    auto handle = read_client_pool_->AcquireClient(timeout_ms_);
    if (!handle) {
        KVCM_INTERVAL_LOG_WARN(
            10, "async redis exists location fail, fail to acquire read client, instance[%s]", instance_id_.c_str());
        return std::vector<ErrorCode>(keys.size(), EC_TIMEOUT);
    }
    std::vector<std::string> full_keys = AppendPrefixToKeys(cache_key_prefix_, keys);
    return handle->ExistsFieldWithPrefix(full_keys, PROPERTY_LOCATION_PREFIX, out_exists);
}

ErrorCode MetaAsyncRedisBackend::ListKeys(RequestContext * /*request_context*/,
                                          const std::string &cursor,
                                          const int64_t limit,
                                          std::string &out_next_cursor,
                                          KeyTypeVec &out_keys) noexcept {
    return ScanKeys(std::nullopt, cursor, limit, out_next_cursor, out_keys);
}

ErrorCode MetaAsyncRedisBackend::GetScanShardCount(int32_t &out_shard_count) noexcept {
    out_shard_count = 0;
    ClientPool<RedisClient>::ClientHandle handle = read_client_pool_->AcquireClient(timeout_ms_);
    return handle ? handle->GetClusterNodeCount(out_shard_count) : EC_TIMEOUT;
}

ErrorCode MetaAsyncRedisBackend::ListKeysInShard(RequestContext * /*request_context*/,
                                                 int32_t shard_idx,
                                                 const std::string &cursor,
                                                 int64_t limit,
                                                 std::string &out_next_cursor,
                                                 KeyTypeVec &out_keys) noexcept {
    return ScanKeys(shard_idx, cursor, limit, out_next_cursor, out_keys);
}

ErrorCode MetaAsyncRedisBackend::ScanKeys(std::optional<int32_t> shard_idx,
                                          const std::string &cursor,
                                          int64_t limit,
                                          std::string &out_next_cursor,
                                          KeyTypeVec &out_keys) noexcept {
    out_keys.clear();
    std::vector<std::string> full_keys;
    {
        ClientPool<RedisClient>::ClientHandle handle = read_client_pool_->AcquireClient(timeout_ms_);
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

ErrorCode MetaAsyncRedisBackend::ProbeIdleReclaimKeys(RequestContext * /*request_context*/,
                                                      const std::string &cursor,
                                                      std::string &next_cursor,
                                                      bool &has_keys) noexcept {
    auto handle = read_client_pool_->AcquireClient(timeout_ms_);
    if (!handle) {
        return EC_TIMEOUT;
    }
    std::vector<std::string> keys;
    const auto ec = handle->Scan(
        EscapeRedisScanPrefix(cache_key_prefix_), cursor, 256, next_cursor, keys, /*idle_reclaim_timeout_ms=*/2000);
    has_keys = !keys.empty();
    return ec;
}

ErrorCode MetaAsyncRedisBackend::ScanLocationsForMaintenance(RequestContext *request_context,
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
        KVCM_LOG_ERROR(
            "async redis maintenance scan shape mismatch, instance[%s] keys[%zu] locations[%zu] results[%zu]",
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

ErrorCode MetaAsyncRedisBackend::RandomSample(RequestContext * /*request_context*/,
                                              const int64_t count,
                                              KeyTypeVec &out_keys) noexcept {
    out_keys.clear();
    auto handle = read_client_pool_->AcquireClient(timeout_ms_);
    if (!handle) {
        KVCM_INTERVAL_LOG_WARN(
            10, "async redis random sample fail, fail to acquire read client, instance[%s]", instance_id_.c_str());
        return EC_TIMEOUT;
    }
    std::vector<std::string> full_keys;
    ErrorCode ec = handle->Rand(cache_key_prefix_, count, full_keys);
    if (ec != EC_OK) {
        return ec;
    }
    if (!StripPrefixInKeys(cache_key_prefix_, instance_id_, full_keys, out_keys)) {
        out_keys.clear();
        return EC_ERROR;
    }
    return EC_OK;
}

ErrorCode MetaAsyncRedisBackend::SampleReclaimKeys(RequestContext * /*request_context*/,
                                                   const int64_t count,
                                                   KeyTypeVec &out_keys) noexcept {
    return RandomSample(nullptr, count, out_keys);
}

ErrorCode MetaAsyncRedisBackend::SampleReclaimCandidates(RequestContext *request_context,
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
        // EC_NOENT also means that the optional LRU field is absent. Preserve
        // the batch-wide fallback without treating that expected case as a read failure.
        const bool read_failed = property_results.size() != keys.size() || properties.size() != keys.size() ||
                                 std::any_of(property_results.begin(), property_results.end(), [](ErrorCode ec) {
                                     return ec != EC_OK && ec != EC_NOENT;
                                 });
        if (read_failed && ShouldLogReclaimLruWarning(keys.size())) {
            KVCM_LOG_WARN("async redis sample reclaim candidate properties unavailable, use zero lru time, "
                          "instance[%s], sampled[%zu], warn_interval_s[30]",
                          instance_id_.c_str(),
                          keys.size());
        }
        for (const KeyType key : keys) {
            out_candidates.push_back({key, 0});
        }
        return EC_OK;
    }

    size_t missing_lru_count = 0;
    size_t malformed_lru_count = 0;
    for (size_t i = 0; i < keys.size(); ++i) {
        // A missing LRU field maps to EC_NOENT, just like a missing key.
        // Keep the candidate at time zero; later Location reads exclude keys
        // that actually disappeared, without an additional existence query.
        int64_t last_access_time_us = 0;
        const auto it = properties[i].find(PROPERTY_LRU_TIME);
        if (it == properties[i].end()) {
            // Redis need not persist the in-memory LRU timestamp.
            ++missing_lru_count;
        } else if (!StringUtil::StrToInt64(it->second.c_str(), last_access_time_us)) {
            ++malformed_lru_count;
            last_access_time_us = 0;
        }
        out_candidates.push_back({keys[i], last_access_time_us});
    }
    if (malformed_lru_count > 0 && ShouldLogReclaimLruWarning(keys.size(), missing_lru_count, malformed_lru_count)) {
        KVCM_LOG_WARN("async redis sample reclaim candidates have malformed lru time, use zero for invalid timestamps, "
                      "instance[%s], sampled[%zu], missing[%zu], malformed[%zu], warn_interval_s[30]",
                      instance_id_.c_str(),
                      keys.size(),
                      missing_lru_count,
                      malformed_lru_count);
    }
    return EC_OK;
}

// KVCM_PERIOD_LOG_WARN shares its warning budget across all instances.
bool MetaAsyncRedisBackend::ShouldLogReclaimLruWarning(size_t sampled_count,
                                                       size_t missing_lru_count,
                                                       size_t malformed_lru_count) noexcept {
    if (!LoggerBroker::IsLevelEnable(Logger::LEVEL_WARN)) {
        return false;
    }
    constexpr int64_t kWarningPeriodUs = 30 * 1000 * 1000;
    size_t suppressed_warnings = 0;
    size_t suppressed_sampled = 0;
    size_t suppressed_missing = 0;
    size_t suppressed_malformed = 0;
    {
        std::lock_guard<std::mutex> lock(reclaim_lru_warning_mutex_);
        const int64_t now_us = TimestampUtil::GetSteadyTimeUs();
        if (now_us < next_reclaim_lru_warning_time_us_) {
            ++suppressed_reclaim_lru_warning_count_;
            suppressed_reclaim_lru_sampled_count_ += sampled_count;
            suppressed_reclaim_lru_missing_count_ += missing_lru_count;
            suppressed_reclaim_lru_malformed_count_ += malformed_lru_count;
            return false;
        }
        next_reclaim_lru_warning_time_us_ = now_us + kWarningPeriodUs;
        suppressed_warnings = std::exchange(suppressed_reclaim_lru_warning_count_, 0);
        suppressed_sampled = std::exchange(suppressed_reclaim_lru_sampled_count_, 0);
        suppressed_missing = std::exchange(suppressed_reclaim_lru_missing_count_, 0);
        suppressed_malformed = std::exchange(suppressed_reclaim_lru_malformed_count_, 0);
    }
    if (suppressed_warnings > 0) {
        KVCM_LOG_WARN("async redis reclaim LRU warnings suppressed, instance[%s], warn_interval_s[30], "
                      "suppressed_warnings[%zu], suppressed_sampled[%zu], suppressed_missing[%zu], "
                      "suppressed_malformed[%zu]",
                      instance_id_.c_str(),
                      suppressed_warnings,
                      suppressed_sampled,
                      suppressed_missing,
                      suppressed_malformed);
    }
    return true;
}

ErrorCode
MetaAsyncRedisBackend::BindIdleMetadata(const std::string &registration, uint64_t epoch, bool pending) noexcept {
    auto handle = read_client_pool_->AcquireClient(timeout_ms_);
    if (!handle) {
        return EC_TIMEOUT;
    }
    metadata_fence_ = {registration, std::to_string(epoch)};
    bool ok = false;
    handle->BatchWrite({metadata_fence_.Command(metadata_key_, pending ? "resume" : "bind")}, ok);
    return ok ? EC_OK : EC_ERROR;
}

ErrorCode MetaAsyncRedisBackend::PutMetaData(const FieldMap &field_map) noexcept {
    if (memory_primary_) {
        if (!ReserveQueueCapacity(0, 0, true)) {
            return EC_TIMEOUT;
        }
        WriteOp op;
        op.type = WriteOpType::kPutMetaData;
        op.field_maps = {field_map};
        queues_[0]->PushReserved(QueueItem{std::move(op)}, 1);
        return EC_OK;
    }
    auto handle = read_client_pool_->AcquireClient(timeout_ms_);
    if (!handle) {
        KVCM_INTERVAL_LOG_WARN(
            10, "async redis put metadata fail, fail to acquire client, instance[%s]", instance_id_.c_str());
        return EC_TIMEOUT;
    }
    if (!metadata_fence_.registration.empty()) {
        bool ok = false;
        handle->BatchWrite({metadata_fence_.Command(metadata_key_, "put", field_map)}, ok);
        return ok ? EC_OK : EC_ERROR;
    }
    auto error_codes = handle->Set({metadata_key_}, {field_map});
    if (error_codes.empty()) {
        return EC_ERROR;
    }
    return error_codes[0];
}

ErrorCode MetaAsyncRedisBackend::GetMetaData(FieldMap &out_field_map) noexcept {
    auto handle = read_client_pool_->AcquireClient(timeout_ms_);
    if (!handle) {
        KVCM_INTERVAL_LOG_WARN(
            10, "async redis get metadata fail, fail to acquire client, instance[%s]", instance_id_.c_str());
        return EC_TIMEOUT;
    }
    FieldMapVec maps;
    auto error_codes = handle->GetAllFields({metadata_key_}, maps);
    if (error_codes.empty()) {
        return EC_ERROR;
    }
    if (error_codes[0] == EC_OK && !maps.empty()) {
        out_field_map = std::move(maps[0]);
    }
    return error_codes[0];
}

ErrorCode MetaAsyncRedisBackend::DeleteMetaData() noexcept {
    auto handle = read_client_pool_->AcquireClient(timeout_ms_);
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

// ==================== Sync ====================

bool MetaAsyncRedisBackend::Sync(const KeyTypeVec &keys) noexcept {
    if (keys.empty()) {
        return true;
    }

    std::unordered_set<int> touched_queues;
    for (const auto &key : keys) {
        touched_queues.insert(GetQueueIndexForKey(key));
    }

    return SyncQueues(std::vector<int>(touched_queues.begin(), touched_queues.end()));
}

bool MetaAsyncRedisBackend::SyncAll() noexcept {
    std::vector<int> queue_indices;
    queue_indices.reserve(queues_.size());
    for (size_t i = 0; i < queues_.size(); ++i) {
        queue_indices.push_back(static_cast<int>(i));
    }
    return SyncQueues(queue_indices);
}

bool MetaAsyncRedisBackend::SyncQueues(const std::vector<int> &queue_indices) noexcept {
    if (!is_running_.load(std::memory_order_acquire)) {
        return false;
    }

    auto barrier_ctx = std::make_shared<BarrierContext>();
    barrier_ctx->remain.store(static_cast<int>(queue_indices.size()), std::memory_order_release);

    for (const int qi : queue_indices) {
        SyncBarrierItem item;
        item.barrier_ctx = barrier_ctx;
        queues_[qi]->PushBarrier(std::move(item));
    }

    return barrier_ctx->Wait(std::chrono::milliseconds{sync_timeout_ms_});
}

// ==================== Metrics ====================

MetaStorageBackend::AsyncWriteStats MetaAsyncRedisBackend::GetAsyncWriteStats() noexcept {
    AsyncWriteStats stats;

    // Compute live queue sizes
    int64_t max_size = 0;
    int64_t sum_size = 0;
    for (const auto &q : queues_) {
        int64_t s = q ? q->GetKeySize() : 0;
        sum_size += s;
        if (s > max_size) {
            max_size = s;
        }
    }
    stats.max_async_queue_size = max_size;
    stats.avg_async_queue_size = queues_.empty() ? 0 : sum_size / static_cast<int64_t>(queues_.size());

    // CAS reset: read and reset accumulated counters
    stats.flush_key_count = stats_flush_key_count_.exchange(0, std::memory_order_relaxed);
    int64_t flush_count = stats_batch_flush_count_.exchange(0, std::memory_order_relaxed);
    int64_t total_flush_time_us = stats_batch_flush_time_us_.exchange(0, std::memory_order_relaxed);
    stats.batch_flush_time_us = flush_count > 0 ? total_flush_time_us / flush_count : 0;
    stats.pipeline_error_count = stats_pipeline_error_count_.exchange(0, std::memory_order_relaxed);
    stats.dropped_key_count = stats_dropped_key_count_.exchange(0, std::memory_order_relaxed);
    stats.dropped_metadata_count = stats_dropped_metadata_count_.exchange(0, std::memory_order_relaxed);
    return stats;
}

// ==================== Consumer Thread ====================

void MetaAsyncRedisBackend::ConsumerLoop(int queue_id) {
    KVCM_LOG_INFO("async redis consumer[%d] started, instance[%s]", queue_id, instance_id_.c_str());

    while (is_running_.load(std::memory_order_acquire)) {
        int64_t taken_keys = 0;
        auto items = queues_[queue_id]->PopBatchWait(max_batch_size_, batch_wait_timeout_us_, taken_keys);
        if (items.empty()) {
            continue;
        }
        BatchFlush(queue_id, items, taken_keys);
    }

    DrainQueue(queue_id);
    KVCM_LOG_INFO("async redis consumer[%d] stopped, instance[%s]", queue_id, instance_id_.c_str());
}

void MetaAsyncRedisBackend::CompileWriteOp(WriteOp &op, std::vector<CmdArgs> &cmds) {
    std::vector<std::string> full_keys = AppendPrefixToKeys(cache_key_prefix_, op.keys);

    if (!op.field_maps.empty()) {
        for (size_t i = 0; i < op.keys.size(); ++i) {
            op.field_maps[i] = codec_.SerializeToFieldMap(op.locations[i], std::move(op.field_maps[i]));
        }
    }

    switch (op.type) {
    case WriteOpType::kPut:
        RedisClient::BuildSetCmds(full_keys, op.field_maps, cmds);
        break;
    case WriteOpType::kUpsert:
        RedisClient::BuildHashSetCmds(full_keys, op.field_maps, cmds);
        break;
    case WriteOpType::kDelete:
        RedisClient::BuildDeleteCmds(full_keys, cmds);
        break;
    case WriteOpType::kDeleteLocations:
        RedisClient::BuildHashDeleteCmds(full_keys, op.field_names_vec, cmds);
        break;
    case WriteOpType::kPutMetaData:
        if (metadata_fence_.registration.empty()) {
            RedisClient::BuildSetCmds({metadata_key_}, op.field_maps, cmds);
        } else {
            cmds.push_back(metadata_fence_.Command(metadata_key_, "put", op.field_maps.front()));
        }
        break;
    }
    op.locations.clear();
    op.field_maps.clear();
}

void MetaAsyncRedisBackend::BatchFlush(int queue_id, std::vector<QueueItem> &items, int64_t total_keys) {
    const int64_t flush_begin_us = TimestampUtil::GetSteadyTimeUs();
    RedisClient *client = consumer_clients_[queue_id].get();

    std::vector<CmdArgs> all_cmds;
    all_cmds.reserve(static_cast<size_t>(total_keys) * 2);
    struct BarrierRecord {
        std::shared_ptr<BarrierContext> ctx;
        size_t cmd_begin;
        size_t cmd_end;
        int64_t key_count;
    };
    std::vector<BarrierRecord> barriers;
    size_t segment_cmd_begin = 0;
    int64_t segment_key_count = 0;

    for (auto &item : items) {
        if (std::holds_alternative<WriteOp>(item)) {
            segment_key_count += static_cast<int64_t>(std::get<WriteOp>(item).keys.size());
            CompileWriteOp(std::get<WriteOp>(item), all_cmds);
        } else {
            auto &barrier = std::get<SyncBarrierItem>(item);
            barriers.push_back({barrier.barrier_ctx, segment_cmd_begin, all_cmds.size(), segment_key_count});
            segment_cmd_begin = all_cmds.size();
            segment_key_count = 0;
        }
    }
    // trailing_key_count: keys from WriteOps after the last barrier
    const int64_t trailing_key_count = segment_key_count;
    const size_t trailing_cmd_begin = segment_cmd_begin;
    // Queue capacity includes control messages; successful-key metrics do not.
    total_keys = trailing_key_count;
    for (const auto &b : barriers) {
        total_keys += b.key_count;
    }

    if (all_cmds.empty()) {
        for (auto &b : barriers) {
            if (b.ctx) {
                b.ctx->Fence();
            }
        }
        return;
    }

    bool all_ok = false;
    auto error_codes = client->BatchWrite(all_cmds, all_ok);

    if (!all_ok) {
        KVCM_LOG_ERROR("async redis consumer[%d] pipeline fail, cmds[%zu], instance[%s]",
                       queue_id,
                       all_cmds.size(),
                       instance_id_.c_str());
        stats_pipeline_error_count_.fetch_add(1, std::memory_order_relaxed);

        if (error_codes.size() != all_cmds.size()) {
            for (auto &b : barriers) {
                if (b.ctx) {
                    b.ctx->SetFailed();
                }
            }
        } else {
            auto segment_all_ok = [&](size_t begin, size_t end) {
                for (size_t i = begin; i < end; ++i) {
                    if (error_codes[i] != EC_OK) {
                        return false;
                    }
                }
                return true;
            };

            int64_t ok_key_count = 0;
            for (auto &b : barriers) {
                if (!b.ctx) {
                    continue;
                }
                if (segment_all_ok(b.cmd_begin, b.cmd_end)) {
                    b.ctx->Fence();
                    ok_key_count += b.key_count;
                } else {
                    b.ctx->SetFailed();
                }
            }
            if (segment_all_ok(trailing_cmd_begin, all_cmds.size())) {
                ok_key_count += trailing_key_count;
            }
            if (ok_key_count > 0) {
                stats_flush_key_count_.fetch_add(ok_key_count, std::memory_order_relaxed);
            }
        }
    } else {
        stats_flush_key_count_.fetch_add(total_keys, std::memory_order_relaxed);
        for (auto &b : barriers) {
            if (b.ctx) {
                b.ctx->Fence();
            }
        }
    }

    stats_batch_flush_count_.fetch_add(1, std::memory_order_relaxed);
    stats_batch_flush_time_us_.fetch_add(TimestampUtil::GetSteadyTimeUs() - flush_begin_us, std::memory_order_relaxed);
}

void MetaAsyncRedisBackend::DrainQueue(int queue_id) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(drain_timeout_ms_);

    while (std::chrono::steady_clock::now() < deadline) {
        int64_t taken_keys = 0;
        auto items = queues_[queue_id]->PopBatch(max_batch_size_, taken_keys);
        if (items.empty()) {
            break;
        }
        BatchFlush(queue_id, items, taken_keys);
    }

    size_t dropped_write_op_count = 0;
    size_t dropped_key_count = 0;
    size_t dropped_metadata_count = 0;
    size_t dropped_barrier_count = 0;
    while (true) {
        int64_t remaining_keys = 0;
        auto remaining = queues_[queue_id]->PopBatch(queue_max_size_, remaining_keys);
        if (remaining.empty()) {
            break;
        }
        for (auto &item : remaining) {
            if (std::holds_alternative<WriteOp>(item)) {
                ++dropped_write_op_count;
                dropped_key_count += std::get<WriteOp>(item).keys.size();
                dropped_metadata_count += std::get<WriteOp>(item).type == WriteOpType::kPutMetaData;
                continue;
            }
            ++dropped_barrier_count;
            auto &barrier = std::get<SyncBarrierItem>(item);
            if (barrier.barrier_ctx) {
                barrier.barrier_ctx->SetFailed();
            }
        }
    }
    if (dropped_write_op_count > 0 || dropped_barrier_count > 0) {
        if (dropped_write_op_count > 0) {
            stats_dropped_key_count_.fetch_add(dropped_key_count, std::memory_order_relaxed);
            stats_dropped_metadata_count_.fetch_add(dropped_metadata_count, std::memory_order_relaxed);
        }
        KVCM_LOG_WARN("async redis consumer[%d] drain timeout, dropped write ops[%zu] keys[%zu], "
                      "sync barriers[%zu], instance[%s]",
                      queue_id,
                      dropped_write_op_count,
                      dropped_key_count,
                      dropped_barrier_count,
                      instance_id_.c_str());
    }
}

} // namespace kv_cache_manager
