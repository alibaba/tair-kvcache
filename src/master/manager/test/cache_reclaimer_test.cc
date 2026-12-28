#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "src/master/common/cache/advanced_cache.h"
#include "src/master/common/error_code.h"
#include "src/master/common/logger.h"
#include "src/master/common/string_util.h"
#include "src/master/common/timestamp_util.h"
#include "src/master/common/unittest.h"
#include "src/master/config/cache_config.h"
#include "src/master/config/cache_reclaim_strategy.h"
#include "src/master/config/instance_group.h"
#include "src/master/config/instance_group_quota.h"
#include "src/master/config/instance_info.h"
#include "src/master/config/kv_meta_instance.h"
#include "src/master/config/meta_cache_sizing.h"
#include "src/master/config/meta_indexer_config.h"
#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/config/migration_strategy.h"
#include "src/master/config/model_deployment.h"
#include "src/master/config/quota_config.h"
#include "src/master/config/registry_manager.h"
#include "src/master/config/trigger_strategy.h"
#include "src/master/data_storage/data_storage_backend.h"
#include "src/master/data_storage/data_storage_manager.h"
#include "src/master/data_storage/dummy_backend.h"
#include "src/master/data_storage/storage_config.h"
#include "src/master/event/event_manager.h"
#include "src/master/manager/cache_reclaimer.h"
#include "src/master/manager/meta_searcher.h"
#include "src/master/manager/meta_searcher_manager.h"
#include "src/master/manager/migration_manager.h"
#include "src/master/manager/schedule_plan_executor.h"
#include "src/master/manager/write_location_manager.h"
#include "src/master/meta/cache_location.h"
#include "src/master/meta/common.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/meta_indexer_manager.h"
#include "src/master/meta/meta_local_backend.h"
#include "src/master/meta/meta_storage_backend_manager.h"
#include "src/master/metrics/metrics_registry.h"
#include "stub.h"

using namespace kv_cache_manager;

bool VecContains(const std::vector<std::int64_t> &vec, const std::int64_t v) {
    return std::any_of(vec.cbegin(), vec.cend(), [v](const std::int64_t &e) { return e == v; });
}

std::vector<CacheLocationMap>
MakeServingLocationMaps(const std::size_t count, const DataStorageType type = DataStorageType::DATA_STORAGE_TYPE_NFS) {
    std::vector<CacheLocationMap> maps;
    maps.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const std::string location_id = "serving_location_" + std::to_string(i);
        maps.push_back(CacheLocationMap{
            {location_id,
             std::make_shared<CacheLocation>(
                 location_id, CacheLocationStatus::CLS_SERVING, type, 0, std::vector<LocationSpec>{})},
        });
    }
    return maps;
}

CacheLocationConstPtr MakeCacheLocation(const std::string &location_id,
                                        const CacheLocationStatus status,
                                        const DataStorageType type,
                                        const std::string &uri,
                                        const std::int64_t create_time = 0) {
    std::vector<LocationSpec> specs;
    if (!uri.empty()) {
        specs.emplace_back("test_spec", uri);
    }
    auto location = std::make_shared<CacheLocation>(location_id, status, type, specs.size(), std::move(specs));
    location->set_create_time(create_time);
    return location;
}

class TypedTestBackend : public DataStorageBackend {
public:
    TypedTestBackend(std::shared_ptr<MetricsRegistry> metrics_registry, DataStorageType type)
        : DataStorageBackend(std::move(metrics_registry)), type_(type) {}

    StorageCapacitySnapshot GetStorageCapacity() const override {
        ++capacity_reads;
        return snapshot;
    }
    mutable std::atomic<int> capacity_reads{0};
    StorageCapacitySnapshot snapshot;
    DataStorageType GetType() override { return type_; }
    bool Available() override { return true; }
    double GetStorageUsageRatio(const std::string &trace_id) const override {
        static_cast<void>(trace_id);
        return 0.0;
    }
    ErrorCode DoOpen(const StorageConfig &config, const std::string &trace_id) override {
        static_cast<void>(config);
        static_cast<void>(trace_id);
        return EC_OK;
    }
    ErrorCode Close() override { return EC_OK; }
    std::vector<std::pair<ErrorCode, DataStorageUri>> Create(const std::vector<std::string> &keys,
                                                             size_t size_per_key,
                                                             const std::string &trace_id,
                                                             std::function<void()> cb) override {
        static_cast<void>(size_per_key);
        static_cast<void>(trace_id);
        static_cast<void>(cb);
        return std::vector<std::pair<ErrorCode, DataStorageUri>>(keys.size(), {EC_OK, DataStorageUri{}});
    }
    std::vector<ErrorCode> Delete(const std::vector<DataStorageUri> &storage_uris,
                                  const std::string &trace_id,
                                  std::function<void()> cb) override {
        static_cast<void>(trace_id);
        static_cast<void>(cb);
        return std::vector<ErrorCode>(storage_uris.size(), EC_OK);
    }
    std::vector<bool> Exist(const std::vector<DataStorageUri> &storage_uris) override {
        return std::vector<bool>(storage_uris.size(), true);
    }
    std::vector<ErrorCode> Lock(const std::vector<DataStorageUri> &storage_uris) override {
        return std::vector<ErrorCode>(storage_uris.size(), EC_OK);
    }
    std::vector<ErrorCode> UnLock(const std::vector<DataStorageUri> &storage_uris) override {
        return std::vector<ErrorCode>(storage_uris.size(), EC_OK);
    }

private:
    DataStorageType type_;
};

/* ---------------- RegistryManager_ListInstanceGroup_stub ---------------- */

using ins_group_ptr_vec = std::vector<std::shared_ptr<const InstanceGroup>>;
ErrorCode list_ins_group_result;
ins_group_ptr_vec instance_groups;
int list_ins_group_call_counter;
std::vector<std::chrono::steady_clock::time_point> list_ins_group_call_times;
std::mutex list_ins_group_mut;

std::shared_ptr<InstanceGroup> InstanceGroupFactory() {
    const auto instance_group = std::make_shared<InstanceGroup>();

    // set basic instance group properties
    instance_group->set_name("default_test_group");
    instance_group->set_storage_candidates({"3fs_storage_01"});
    instance_group->set_global_quota_group_name("default_quota_group");
    instance_group->set_max_instance_count(100);
    instance_group->set_user_data(R"({"description": "Default instance group for KV Cache Manager"})");
    instance_group->set_version(1);

    // set quota configuration
    QuotaConfig quota_config;
    quota_config.set_capacity(10737418240LL); // 10GB
    quota_config.set_storage_type(DataStorageType::DATA_STORAGE_TYPE_HF3FS);

    InstanceGroupQuota quota;
    quota.set_capacity(10737418240LL); // 10GB
    quota.set_quota_config({quota_config});
    instance_group->set_quota(quota);

    // set cache configuration
    // create trigger strategy
    TriggerStrategy trigger_strategy;
    trigger_strategy.set_used_size(1073741824); // 1GB
    trigger_strategy.set_used_percentage(0.8);

    // create reclaim strategy
    const auto reclaim_strategy = std::make_shared<CacheReclaimStrategy>();
    reclaim_strategy->set_storage_unique_name("3fs_storage_01");
    // Existing tests exercise the legacy/proportional paths explicitly;
    // Group LRU tests select the new application default separately.
    reclaim_strategy->set_instance_reclaim_budget_policy(InstanceReclaimBudgetPolicy::USAGE_PROPORTIONAL);
    reclaim_strategy->set_reclaim_policy(ReclaimPolicy::POLICY_LRU);
    reclaim_strategy->set_trigger_strategy(trigger_strategy);
    reclaim_strategy->set_trigger_period_seconds(60);
    reclaim_strategy->set_reclaim_step_size(1073741824); // 1GB
    reclaim_strategy->set_reclaim_step_percentage(10);
    reclaim_strategy->set_delay_before_delete_ms(1000);

    // create meta storage backend config
    const auto meta_storage_backend_config = std::make_shared<MetaStorageBackendConfig>();
    meta_storage_backend_config->SetStorageType("local");
    meta_storage_backend_config->SetStorageUri("file:///tmp/meta_storage");

    // create meta indexer config
    const auto meta_indexer_config = std::make_shared<MetaIndexerConfig>();
    meta_indexer_config->SetMaxKeyCount(1000000);
    meta_indexer_config->SetMutexShardNum(16);
    meta_indexer_config->SetBatchKeySize(16);
    meta_indexer_config->SetMetaStorageBackendConfig(meta_storage_backend_config);

    // create cache config
    const auto cache_config = std::make_shared<CacheConfig>();
    cache_config->set_cache_prefer_strategy(CachePreferStrategy::CPS_PREFER_3FS);
    cache_config->set_reclaim_strategy(reclaim_strategy);
    cache_config->set_meta_indexer_config(meta_indexer_config);

    instance_group->set_cache_config(cache_config);
    return instance_group;
}

std::pair<ErrorCode, ins_group_ptr_vec> RegistryManager_ListInstanceGroup_stub(void *obj, RequestContext *rc) {
    std::lock_guard<std::mutex> lock(list_ins_group_mut);
    ++list_ins_group_call_counter;
    list_ins_group_call_times.push_back(std::chrono::steady_clock::now());
    return std::make_pair(list_ins_group_result, instance_groups);
}

/* ---------------- RegistryManager_ListInstanceInfo_stub ---------------- */

using ins_info_ptr_vec = std::vector<std::shared_ptr<const InstanceInfo>>;
ErrorCode list_ins_info_result;
ins_info_ptr_vec instance_infos;

std::shared_ptr<InstanceInfo> InstanceInfoFactory() {
    ModelDeployment model_deployment;
    model_deployment.set_model_name("test_model");
    model_deployment.set_dtype("test_dtype");
    model_deployment.set_use_mla(false);
    model_deployment.set_tp_size(2);
    model_deployment.set_dp_size(4);
    model_deployment.set_pp_size(2);
    model_deployment.set_lora_name("test_lora_name");
    model_deployment.set_extra("test_extra");
    model_deployment.set_user_data("test_user_data");

    const auto instance_info = std::make_shared<InstanceInfo>();
    instance_info->set_instance_id("test_instance_id");
    instance_info->set_instance_group_name("default_test_group");
    instance_info->set_quota_group_name("default_quota_group");
    instance_info->set_block_size(8);
    LocationSpecInfo spec_info{"test", 1024};
    instance_info->set_location_spec_infos({spec_info});
    instance_info->set_model_deployment(model_deployment);
    return instance_info;
}

std::shared_ptr<InstanceInfo> KvMetaInstanceInfoFactory() {
    ModelDeployment deployment;
    deployment.set_model_name(std::string(kKvMetaModelName));
    deployment.set_dtype(std::string(kKvMetaDtype));
    deployment.set_tp_size(1);
    deployment.set_dp_size(1);
    deployment.set_pp_size(1);
    deployment.set_extra(std::string(kKvMetaDeploymentExtra));
    return std::make_shared<InstanceInfo>(
        "default_quota_group",
        "default_test_group",
        std::string(kKvMetaInternalInstancePrefix) + "656d62",
        1,
        std::vector<LocationSpecInfo>{LocationSpecInfo(std::string(kKvMetaValueSpecName), 1)},
        deployment,
        std::vector<LocationSpecGroup>{},
        1);
}

std::pair<ErrorCode, ins_info_ptr_vec>
RegistryManager_ListInstanceInfo_stub(void *obj, RequestContext *rc, const std::string &ig) {
    ins_info_ptr_vec iv;
    for (const auto &i : instance_infos) {
        if (!i // nullptr is reserved for testing purpose
            || i->instance_group_name() == ig) {
            iv.emplace_back(i);
        }
    }
    return std::make_pair(list_ins_info_result, iv);
}

/* ---------------- SchedulePlanExecutor_SubmitAsync_stub ---------------- */

std::chrono::milliseconds spe_submit_delay{0};
PlanExecuteResult del_result;
bool spe_submit_accepted;
bool spe_submit_auto_complete;
bool spe_submit_invalid_future;
std::map<std::string, bool> spe_submit_accepted_by_instance;
std::function<void(const CacheLocationDelRequest &)> spe_submit_accepted_callback;
std::vector<CacheLocationDelRequest> submitted_del_requests;
std::vector<std::chrono::steady_clock::time_point> rejected_del_request_times;
std::vector<std::shared_ptr<std::promise<PlanExecuteResult>>> submitted_del_promises;
std::mutex submitted_del_requests_mutex;
using spe_submit_async_loc = AsyncDeleteSubmitResult (SchedulePlanExecutor::*)(const CacheLocationDelRequest &,
                                                                               ScheduleTaskClass);

AsyncDeleteSubmitResult SchedulePlanExecutor_SubmitAsync_stub(void *obj,
                                                              const CacheLocationDelRequest &request,
                                                              ScheduleTaskClass /*admission_class*/) {
    const auto promise = std::make_shared<std::promise<PlanExecuteResult>>();
    bool accepted = spe_submit_accepted;
    std::function<void(const CacheLocationDelRequest &)> accepted_callback;
    {
        std::lock_guard<std::mutex> lock(submitted_del_requests_mutex);
        submitted_del_requests.emplace_back(request);
        const auto accepted_it = spe_submit_accepted_by_instance.find(request.instance_id);
        if (accepted_it != spe_submit_accepted_by_instance.end()) {
            accepted = accepted_it->second;
        }
        accepted_callback = spe_submit_accepted_callback;
        if (accepted && !spe_submit_auto_complete) {
            submitted_del_promises.emplace_back(promise);
        }
    }
    std::this_thread::sleep_for(spe_submit_delay);
    if (!accepted) {
        std::lock_guard<std::mutex> lock(submitted_del_requests_mutex);
        rejected_del_request_times.push_back(std::chrono::steady_clock::now());
        return {};
    }
    if (accepted_callback) {
        accepted_callback(request);
    }
    if (spe_submit_invalid_future) {
        return AsyncDeleteSubmitResult{true, {}};
    }
    auto future = promise->get_future();
    if (spe_submit_auto_complete) {
        promise->set_value(del_result);
    }
    return AsyncDeleteSubmitResult{true, std::move(future)};
}

/* ---------------- MetaIndexerManager_GetMetaIndexer_stub ---------------- */

// the dummy meta_indexer that the meta_indexer_manager would return
std::shared_ptr<MetaIndexer> dummy_meta_indexer;
std::map<std::string, std::shared_ptr<MetaIndexer>> meta_indexers_by_instance;
std::map<const void *, std::string> instance_id_by_meta_indexer;

std::shared_ptr<MetaIndexer> MetaIndexerManager_GetMetaIndexer_stub(void *obj, const std::string &i) {
    const auto it = meta_indexers_by_instance.find(i);
    if (it != meta_indexers_by_instance.end()) {
        return it->second;
    }
    return dummy_meta_indexer;
}

/* ---------------- MetaIndexer_GetProperties_stub ---------------- */

std::chrono::milliseconds mi_getprop_delay{0};
ErrorCode get_result;
PropertyMapVector get_out_properties;
std::atomic<int> mi_getprop_call_count{0};

MetaIndexer::Result MetaIndexer_GetProperties_stub(void *obj,
                                                   RequestContext *rc,
                                                   const KeyVector &k,
                                                   const std::vector<std::string> &p,
                                                   PropertyMapVector &out_properties) noexcept {
    ++mi_getprop_call_count;
    if (get_result == ErrorCode::EC_OK) {
        if (k.size() == get_out_properties.size()) {
            out_properties = get_out_properties;
        } else {
            out_properties = PropertyMapVector(k.size());
        }
    } else {
        out_properties = PropertyMapVector(k.size());
    }
    std::this_thread::sleep_for(mi_getprop_delay);
    MetaIndexer::Result result(k.size());
    result.ec = get_result;
    if (get_result != ErrorCode::EC_OK) {
        std::fill(result.error_codes.begin(), result.error_codes.end(), get_result);
    }
    return result;
}

/* ---------------- MetaIndexer_RandomSample_stub ---------------- */

std::chrono::milliseconds mi_randsample_delay{0};
ErrorCode random_sample_result;
KeyVector random_sample_keys;

ErrorCode
MetaIndexer_RandomSample_stub(void *obj, RequestContext *rc, const std::size_t c, KeyVector &out_keys) noexcept {
    if (random_sample_result == ErrorCode::EC_OK) {
        if (c == random_sample_keys.size()) {
            out_keys = random_sample_keys;
        } else if (c == 11) {
            // special case
            out_keys = random_sample_keys;
        } else {
            out_keys = KeyVector(c);
        }
    }
    std::this_thread::sleep_for(mi_randsample_delay);
    return random_sample_result;
}

/* ---------------- MetaIndexer_SampleReclaimCandidates_stub ---------------- */

std::chrono::milliseconds mi_sample_reclaim_delay{0};
ErrorCode sample_reclaim_result;
std::vector<ErrorCode> sample_reclaim_results;
std::vector<std::chrono::milliseconds> mi_sample_reclaim_delays;
std::size_t sample_reclaim_call_count;
KeyVector sample_reclaim_keys;
int sample_reclaim_call_counter;
std::mutex sample_reclaim_requests_mutex;
std::vector<std::pair<std::string, std::int64_t>> sample_reclaim_requests;

ErrorCode MetaIndexer_SampleReclaimCandidates_stub(void *obj,
                                                   RequestContext *rc,
                                                   const std::int64_t c,
                                                   ReclaimCandidateVector &out_candidates,
                                                   bool /*require_read_success*/,
                                                   bool /*index_only*/,
                                                   ReclaimShardPartition = {}) noexcept {
    ErrorCode result = sample_reclaim_result;
    std::chrono::milliseconds delay = mi_sample_reclaim_delay;
    {
        std::lock_guard<std::mutex> lock(sample_reclaim_requests_mutex);
        const auto it = instance_id_by_meta_indexer.find(obj);
        ++sample_reclaim_call_counter;
        sample_reclaim_requests.emplace_back(it == instance_id_by_meta_indexer.end() ? std::string{} : it->second, c);
        const std::size_t call_index = sample_reclaim_call_count++;
        if (call_index < sample_reclaim_results.size()) {
            result = sample_reclaim_results[call_index];
        }
        if (call_index < mi_sample_reclaim_delays.size()) {
            delay = mi_sample_reclaim_delays[call_index];
        }
    }
    if (result == ErrorCode::EC_OK) {
        KeyVector sampled_keys;
        if (c == static_cast<std::int64_t>(sample_reclaim_keys.size())) {
            sampled_keys = sample_reclaim_keys;
        } else if (c == 11) {
            // special case
            sampled_keys = sample_reclaim_keys;
        } else {
            sampled_keys = KeyVector(c);
        }
        out_candidates.clear();
        out_candidates.reserve(sampled_keys.size());
        const bool properties_available =
            get_result == ErrorCode::EC_OK && sampled_keys.size() == get_out_properties.size();
        for (size_t i = 0; i < sampled_keys.size(); ++i) {
            int64_t last_access_time_us = 0;
            if (properties_available) {
                const auto it = get_out_properties[i].find(PROPERTY_LRU_TIME);
                if (it != get_out_properties[i].end()) {
                    StringUtil::StrToInt64(it->second.c_str(), last_access_time_us);
                }
            }
            out_candidates.push_back({sampled_keys[i], last_access_time_us});
        }
    }
    std::this_thread::sleep_for(delay);
    std::this_thread::sleep_for(mi_getprop_delay);
    return result;
}

/* ---------------- MetaIndexer KeyCount stubs ---------------- */

std::size_t key_count;
std::size_t max_key_count;
std::map<const void *, std::size_t> key_count_by_meta_indexer;

size_t MetaIndexer_GetKeyCount_stub(void *obj) noexcept {
    const auto it = key_count_by_meta_indexer.find(obj);
    return it == key_count_by_meta_indexer.end() ? key_count : it->second;
}

size_t MetaIndexer_GetMaxKeyCount_stub(void *obj) noexcept { return max_key_count; }

void MetaIndexer_PersistMetaData_stub(void *obj) noexcept {}

/* ---------------- MetaSearcherManager_GetMetaSearcher_stub ---------------- */

// the dummy meta_searcher that the meta_searcher_manager would return
std::shared_ptr<MetaSearcher> dummy_meta_searcher;

std::shared_ptr<MetaSearcher> MetaSearcherManager_GetMetaSearcher_stub(void *obj, const std::string &i) {
    return dummy_meta_searcher;
}

/* ---------------- MetaSearcher_BatchGetLocation_stub ---------------- */

std::chrono::milliseconds ms_batchgetloc_delay{0};
ErrorCode batch_get_loc_result;
std::vector<CacheLocationMap> batch_get_loc_out_maps;
int batch_get_loc_call_counter;

ErrorCode MetaSearcher_BatchGetLocation_stub(void *obj,
                                             RequestContext *rc,
                                             const std::vector<std::int64_t> &kv,
                                             const BlockMask &bm,
                                             std::vector<CacheLocationMap> &out_loc_maps) {
    ++batch_get_loc_call_counter;
    if (batch_get_loc_result == ErrorCode::EC_OK) {
        out_loc_maps = batch_get_loc_out_maps;
    }
    std::this_thread::sleep_for(ms_batchgetloc_delay);
    return batch_get_loc_result;
}

std::vector<MigrationManager::MigrationRequest> captured_copy_reqs;
std::vector<std::vector<MigrationManager::MigrationRequest>> captured_copy_req_batches;
std::vector<MigrationManager::CopyConcurrencyLimit> captured_copy_limits;
std::string captured_copy_trace;
std::vector<std::int64_t> captured_mark_keys;
std::string captured_mark_target;

struct GroupLruTestBackend {
    KeyVector keys;
    std::map<std::int64_t, std::string> times;
    std::map<std::int64_t, std::deque<std::string>> time_versions;
    std::map<std::int64_t, CacheLocationMap> locations;
    std::size_t cursor{0};
    std::size_t sampling_calls{0};
    bool last_index_only{false};
    std::set<uint32_t> partitions;
    std::size_t fail_sampling_call{0};
    ErrorCode property_error{ErrorCode::EC_OK};
    ErrorCode location_error{ErrorCode::EC_OK};
    bool short_location_result{false};
    std::chrono::milliseconds sampling_delay{0};
    std::chrono::milliseconds location_delay{0};
    std::function<void()> sampling_hook;
};
std::mutex group_lru_test_mutex;
std::map<std::string, GroupLruTestBackend> group_lru_test_backends;
std::function<void()> group_lru_location_read_hook;
std::vector<std::string> group_lru_location_reads;
std::vector<KeyVector> group_lru_read_keys;

std::atomic<std::size_t> group_lru_eligibility_warnings{0};
void CountGroupLruEligibilityWarnings(int level, const char *, int, const char *, const char *format, ...) {
    if (level == Logger::LEVEL_WARN &&
        std::string_view(format).find("Group LRU eligibility read exceeded") != std::string_view::npos) {
        ++group_lru_eligibility_warnings;
    }
}

ErrorCode GroupLruSample_stub(void *obj,
                              RequestContext *request_context,
                              std::int64_t count,
                              ReclaimCandidateVector &candidates,
                              bool require_read_success,
                              bool index_only,
                              ReclaimShardPartition partition = {}) noexcept {
    if (!require_read_success) {
        return MetaIndexer_SampleReclaimCandidates_stub(
            obj, request_context, count, candidates, false, index_only, partition);
    }
    std::chrono::milliseconds delay{0};
    std::function<void()> sampling_hook;
    ErrorCode ec = ErrorCode::EC_OK;
    {
        std::lock_guard<std::mutex> lock(group_lru_test_mutex);
        const auto &id = instance_id_by_meta_indexer.at(obj);
        auto &backend = group_lru_test_backends.at(id);
        delay = backend.sampling_delay;
        sampling_hook = backend.sampling_hook;
        ++backend.sampling_calls;
        backend.last_index_only = index_only;
        backend.partitions.insert(partition.index);
        if (backend.sampling_calls == backend.fail_sampling_call) {
            ec = ErrorCode::EC_ERROR;
        }
        candidates.clear();
        if (ec == ErrorCode::EC_OK && backend.property_error != ErrorCode::EC_NOENT) {
            ec = backend.property_error;
        }
        for (std::size_t i = 0; i < std::min(static_cast<std::size_t>(count), backend.keys.size()); ++i) {
            const auto key = backend.keys[backend.cursor++ % backend.keys.size()];
            if (ec != ErrorCode::EC_OK || backend.property_error == ErrorCode::EC_NOENT) {
                continue;
            }
            std::string value;
            if (const auto it = backend.times.find(key); it != backend.times.end()) {
                value = it->second;
            }
            auto &versions = backend.time_versions[key];
            if (!versions.empty()) {
                value = versions.front();
                if (versions.size() > 1) {
                    versions.pop_front();
                }
            }
            int64_t time = 0;
            if (!StringUtil::StrToInt64(value.c_str(), time)) {
                time = 0;
            }
            candidates.push_back({key, time});
        }
    }
    if (sampling_hook) {
        sampling_hook();
    }
    std::this_thread::sleep_for(delay);
    return ec;
}

MetaIndexer::Result
GroupLruLocations_stub(void *obj, RequestContext *, const KeyVector &keys, CacheLocationMapVector &maps) noexcept {
    MetaIndexer::Result result(keys.size());
    std::chrono::milliseconds delay{0};
    {
        std::lock_guard<std::mutex> lock(group_lru_test_mutex);
        const auto &id = instance_id_by_meta_indexer.at(obj);
        auto &backend = group_lru_test_backends.at(id);
        delay = backend.location_delay;
        group_lru_location_reads.push_back(id);
        group_lru_read_keys.push_back(keys);
        maps.assign(keys.size(), CacheLocationMap{});
        for (std::size_t i = 0; i < keys.size(); ++i) {
            result.error_codes[i] = backend.location_error;
            if (const auto it = backend.locations.find(keys[i]); it != backend.locations.end()) {
                maps[i] = it->second;
            }
        }
        if (backend.short_location_result && !maps.empty()) {
            maps.pop_back();
        }
        result.ec = backend.location_error;
    }
    if (group_lru_location_read_hook) {
        group_lru_location_read_hook();
    }
    std::this_thread::sleep_for(delay);
    return result;
}

class CacheReclaimerTest : public TESTBASE {
public:
    void SetUp() override {
        // set up stubs
        stub_.set(ADDR(RegistryManager, ListInstanceGroup), RegistryManager_ListInstanceGroup_stub);
        stub_.set(ADDR(RegistryManager, ListInstanceInfo), RegistryManager_ListInstanceInfo_stub);
        stub_.set(static_cast<spe_submit_async_loc>(ADDR(SchedulePlanExecutor, SubmitAsync)),
                  SchedulePlanExecutor_SubmitAsync_stub);
        stub_.set(ADDR(MetaIndexerManager, GetMetaIndexer), MetaIndexerManager_GetMetaIndexer_stub);
        stub_.set(ADDR(MetaIndexer, GetProperties), MetaIndexer_GetProperties_stub);
        stub_.set(ADDR(MetaIndexer, RandomSample), MetaIndexer_RandomSample_stub);
        stub_.set(ADDR(MetaIndexer, SampleReclaimCandidates), MetaIndexer_SampleReclaimCandidates_stub);
        stub_.set(ADDR(MetaIndexer, GetKeyCount), MetaIndexer_GetKeyCount_stub);
        stub_.set(ADDR(MetaIndexer, GetMaxKeyCount), MetaIndexer_GetMaxKeyCount_stub);
        stub_.set(ADDR(MetaIndexer, PersistMetaData), MetaIndexer_PersistMetaData_stub);
        stub_.set(ADDR(MetaSearcherManager, GetMetaSearcher), MetaSearcherManager_GetMetaSearcher_stub);
        stub_.set(ADDR(MetaSearcher, BatchGetLocation), MetaSearcher_BatchGetLocation_stub);

        // set up the global testing facilities
        list_ins_group_result = ErrorCode::EC_OK;
        list_ins_group_call_counter = 0;
        list_ins_group_call_times.clear();
        instance_groups.emplace_back(InstanceGroupFactory());

        list_ins_info_result = ErrorCode::EC_OK;
        instance_infos.emplace_back(InstanceInfoFactory());

        meta_indexers_by_instance.clear();
        instance_id_by_meta_indexer.clear();
        key_count_by_meta_indexer.clear();
        group_lru_test_backends.clear();
        group_lru_location_read_hook = {};
        group_lru_location_reads.clear();
        group_lru_read_keys.clear();
        {
            std::lock_guard<std::mutex> lock(sample_reclaim_requests_mutex);
            sample_reclaim_requests.clear();
            sample_reclaim_results.clear();
            mi_sample_reclaim_delays.clear();
            sample_reclaim_call_count = 0;
        }
        dummy_meta_indexer = std::make_shared<MetaIndexer>();
        dummy_meta_searcher = std::make_shared<MetaSearcher>(nullptr);

        del_result = {ErrorCode::EC_OK, ""};
        spe_submit_accepted = true;
        spe_submit_auto_complete = true;
        spe_submit_invalid_future = false;
        captured_copy_reqs.clear();
        captured_copy_req_batches.clear();
        captured_copy_limits.clear();
        captured_copy_trace.clear();
        captured_mark_keys.clear();
        captured_mark_target.clear();
        spe_submit_accepted_by_instance.clear();
        spe_submit_accepted_callback = {};
        get_result = ErrorCode::EC_OK;
        mi_getprop_call_count.store(0);
        random_sample_result = ErrorCode::EC_OK;
        sample_reclaim_result = ErrorCode::EC_OK;
        batch_get_loc_result = ErrorCode::EC_OK;
        sample_reclaim_call_counter = 0;
        batch_get_loc_call_counter = 0;

        key_count = 1;
        max_key_count = 16;

        spe_submit_delay = std::chrono::milliseconds{0};
        mi_getprop_delay = std::chrono::milliseconds{0};
        mi_randsample_delay = std::chrono::milliseconds{0};
        mi_sample_reclaim_delay = std::chrono::milliseconds{0};
        ms_batchgetloc_delay = std::chrono::milliseconds{0};

        request_context_ = std::make_shared<RequestContext>("cache_reclaimer_test_trace");

        // set up our target being tested
        mr_ = std::make_shared<MetricsRegistry>();
        em_ = std::make_shared<EventManager>();
        rm_ = std::make_shared<RegistryManager>("", mr_);
        mim_ = std::make_shared<MetaIndexerManager>();
        msm_ = std::make_shared<MetaSearcherManager>(rm_, mim_);
        dsm_ = std::make_shared<DataStorageManager>(mr_);
        spe_ = std::make_shared<SchedulePlanExecutor>(0, mim_, dsm_, mr_);
        mm_ = std::make_shared<MigrationManager>(spe_, mim_, dsm_, mr_, em_, rm_);

        SetUpReclaimer(nullptr);
    }

    void SetUpReclaimer(std::shared_ptr<WriteLocationManager> writes, CacheReclaimerAsyncDeleteConfig config = {}) {
        cache_reclaimer_ =
            std::make_unique<CacheReclaimer>(10, 100, 1, 10, 16, rm_, mim_, msm_, spe_, mr_, em_, writes, config, mm_);

        // avoid nullptr issue when testing methods that involve metrics
        // counter but no need to start the working thread
        cache_reclaimer_->METRICS_(cache_reclaimer, reclaim_cron_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, reclaim_cron_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, reclaim_job_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, reclaim_job_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, block_submit_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, block_submit_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, location_submit_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, location_submit_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, block_del_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, block_del_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, location_del_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, location_del_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, credit_timeout_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, credit_timeout_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, pending_limit_reject_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, pending_limit_reject_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, duplicate_pending_location_filtered_count) = mr_->GetCounter(
            SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, duplicate_pending_location_filtered_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, maintenance_touch_key_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, maintenance_touch_key_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, reclaim_no_progress_backoff_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, reclaim_no_progress_backoff_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, delete_submit_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, delete_submit_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, delete_complete_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, delete_complete_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, delete_fail_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, delete_fail_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, migration_copy_submitted_total) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, migration_copy_submitted_total));
        cache_reclaimer_->METRICS_(cache_reclaimer, migration_mark_submitted_total) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, migration_mark_submitted_total));
        cache_reclaimer_->METRICS_(cache_reclaimer, fair_plan_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, fair_plan_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, fair_planned_batch_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, fair_planned_batch_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, fair_planned_sample_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, fair_planned_sample_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, fair_zero_weight_skip_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, fair_zero_weight_skip_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, fair_plan_truncated_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, fair_plan_truncated_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, fair_plan_truncated_instance_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, fair_plan_truncated_instance_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, fair_item_capped_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, fair_item_capped_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, fair_sampling_size_normalized_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, fair_sampling_size_normalized_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, fair_rotation_resume_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, fair_rotation_resume_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, fair_rotation_advance_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, fair_rotation_advance_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, group_lru_plan_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, group_lru_plan_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, group_lru_partial_plan_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, group_lru_partial_plan_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, group_lru_plan_failure_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, group_lru_plan_failure_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, group_lru_eligible_instance_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, group_lru_eligible_instance_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, group_lru_started_instance_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, group_lru_started_instance_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, group_lru_collected_instance_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, group_lru_collected_instance_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, group_lru_skipped_instance_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, group_lru_skipped_instance_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, group_lru_failed_instance_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, group_lru_failed_instance_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, group_lru_sampled_key_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, group_lru_sampled_key_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, group_lru_unique_sampled_key_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, group_lru_unique_sampled_key_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, group_lru_eligibility_read_key_count) = mr_->GetCounter(
            SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, group_lru_eligibility_read_key_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, group_lru_eligibility_read_batch_count) = mr_->GetCounter(
            SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, group_lru_eligibility_read_batch_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, group_lru_candidate_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, group_lru_candidate_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, group_lru_selected_block_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, group_lru_selected_block_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, group_lru_submitted_block_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, group_lru_submitted_block_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, group_lru_invalid_time_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, group_lru_invalid_time_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, group_lru_delete_request_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, group_lru_delete_request_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, group_lru_request_limit_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, group_lru_request_limit_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, group_lru_watermark_stop_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, group_lru_watermark_stop_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, group_lru_scope_change_stop_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, group_lru_scope_change_stop_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, group_lru_backpressure_stop_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, group_lru_backpressure_stop_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, group_lru_deadline_count) =
            mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, group_lru_deadline_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, group_lru_collect_duration_us) =
            mr_->GetGauge(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, group_lru_collect_duration_us));
        cache_reclaimer_->METRICS_(cache_reclaimer, group_lru_sort_duration_us) =
            mr_->GetGauge(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, group_lru_sort_duration_us));
        cache_reclaimer_->METRICS_(cache_reclaimer, group_lru_submit_duration_us) =
            mr_->GetGauge(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, group_lru_submit_duration_us));

        cache_reclaimer_->METRICS_(cache_reclaimer, reclaim_cron_duration_us) =
            mr_->GetGauge(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, reclaim_cron_duration_us));
        cache_reclaimer_->METRICS_(cache_reclaimer, reclaim_job_duration_us) =
            mr_->GetGauge(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, reclaim_job_duration_us));
        cache_reclaimer_->METRICS_(cache_reclaimer, reclaim_lru_sample_duration_us) =
            mr_->GetGauge(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, reclaim_lru_sample_duration_us));
        cache_reclaimer_->METRICS_(cache_reclaimer, reclaim_lru_batch_duration_us) =
            mr_->GetGauge(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, reclaim_lru_batch_duration_us));
        cache_reclaimer_->METRICS_(cache_reclaimer, reclaim_lru_filter_duration_us) =
            mr_->GetGauge(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, reclaim_lru_filter_duration_us));
        cache_reclaimer_->METRICS_(cache_reclaimer, reclaim_lru_submit_duration_us) =
            mr_->GetGauge(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, reclaim_lru_submit_duration_us));
        cache_reclaimer_->METRICS_(cache_reclaimer, reclaim_batch_lru_age_min_us) =
            mr_->GetGauge(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, reclaim_batch_lru_age_min_us));
        cache_reclaimer_->METRICS_(cache_reclaimer, reclaim_batch_lru_age_max_us) =
            mr_->GetGauge(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, reclaim_batch_lru_age_max_us));
        cache_reclaimer_->METRICS_(cache_reclaimer, reclaim_batch_lru_age_avg_us) =
            mr_->GetGauge(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, reclaim_batch_lru_age_avg_us));
        cache_reclaimer_->METRICS_(cache_reclaimer, reclaim_batch_create_age_min_us) =
            mr_->GetGauge(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, reclaim_batch_create_age_min_us));
        cache_reclaimer_->METRICS_(cache_reclaimer, reclaim_batch_create_age_max_us) =
            mr_->GetGauge(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, reclaim_batch_create_age_max_us));
        cache_reclaimer_->METRICS_(cache_reclaimer, reclaim_batch_create_age_avg_us) =
            mr_->GetGauge(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, reclaim_batch_create_age_avg_us));
        cache_reclaimer_->METRICS_(cache_reclaimer, pending_delete_handler_count) =
            mr_->GetGauge(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, pending_delete_handler_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, pending_location_count) =
            mr_->GetGauge(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, pending_location_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, pending_delete_bytes) =
            mr_->GetGauge(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, pending_delete_bytes));
        cache_reclaimer_->METRICS_(cache_reclaimer, credited_delete_bytes) =
            mr_->GetGauge(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, credited_delete_bytes));
        cache_reclaimer_->METRICS_(cache_reclaimer, predicted_deleted_key_count) =
            mr_->GetGauge(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, predicted_deleted_key_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, oldest_pending_request_age_ms) =
            mr_->GetGauge(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, oldest_pending_request_age_ms));
        cache_reclaimer_->METRICS_(cache_reclaimer, fair_effective_instance_count) =
            mr_->GetGauge(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, fair_effective_instance_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, fair_planned_instance_count) =
            mr_->GetGauge(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, fair_planned_instance_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, fair_sampled_instance_count) =
            mr_->GetGauge(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, fair_sampled_instance_count));
        cache_reclaimer_->METRICS_(cache_reclaimer, fair_submitted_instance_count) =
            mr_->GetGauge(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, fair_submitted_instance_count));
    }

    void TearDown() override {
        cache_reclaimer_->Stop();
        // The destructor joins sampling workers that can still be using the stubs after Stop().
        cache_reclaimer_.reset();
        mm_->Stop();

        instance_groups.clear();
        instance_infos.clear();

        meta_indexers_by_instance.clear();
        instance_id_by_meta_indexer.clear();
        key_count_by_meta_indexer.clear();
        dummy_meta_indexer.reset();
        dummy_meta_searcher.reset();

        {
            std::lock_guard<std::mutex> lock(submitted_del_requests_mutex);
            submitted_del_requests.clear();
            rejected_del_request_times.clear();
            submitted_del_promises.clear();
            spe_submit_accepted_by_instance.clear();
            spe_submit_accepted_callback = {};
        }
        captured_copy_reqs.clear();
        captured_copy_req_batches.clear();
        captured_copy_limits.clear();
        captured_copy_trace.clear();
        captured_mark_keys.clear();
        captured_mark_target.clear();

        get_out_properties.clear();
        random_sample_keys.clear();
        sample_reclaim_keys.clear();
        batch_get_loc_out_maps.clear();
        sample_reclaim_call_counter = 0;
        batch_get_loc_call_counter = 0;
        {
            std::lock_guard<std::mutex> lock(sample_reclaim_requests_mutex);
            sample_reclaim_requests.clear();
            sample_reclaim_results.clear();
            mi_sample_reclaim_delays.clear();
            sample_reclaim_call_count = 0;
        }

        stub_.reset(ADDR(RegistryManager, ListInstanceGroup));
        stub_.reset(ADDR(RegistryManager, ListInstanceInfo));
        stub_.reset(static_cast<spe_submit_async_loc>(ADDR(SchedulePlanExecutor, SubmitAsync)));
        stub_.reset(ADDR(MetaIndexerManager, GetMetaIndexer));
        stub_.reset(ADDR(MetaIndexer, GetProperties));
        stub_.reset(ADDR(MetaIndexer, RandomSample));
        stub_.reset(ADDR(MetaIndexer, SampleReclaimCandidates));
        stub_.reset(ADDR(MetaIndexer, SampleReclaimKeys));
        stub_.reset(ADDR(MetaIndexer, GetLocationMapsForMaintenance));
        stub_.reset(ADDR(MetaIndexer, GetKeyCount));
        stub_.reset(ADDR(MetaIndexer, GetMaxKeyCount));
        stub_.reset(ADDR(MetaIndexer, PersistMetaData));
        stub_.reset(ADDR(MetaSearcherManager, GetMetaSearcher));
        stub_.reset(ADDR(MetaSearcher, BatchGetLocation));
    }

    template <typename Predicate>
    bool WaitUntil(Predicate predicate, std::chrono::milliseconds timeout = std::chrono::milliseconds(1000)) {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while (std::chrono::steady_clock::now() < deadline) {
            if (predicate()) {
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return predicate();
    }

    void EnableAsyncMigration(const std::shared_ptr<InstanceGroup> &instance_group,
                              const std::shared_ptr<InstanceInfo> &instance_info) {
        ASSERT_NE(nullptr, instance_group);
        ASSERT_NE(nullptr, instance_info);
        ASSERT_NE(nullptr, instance_group->cache_config());
        rm_->data_storage_manager_ = dsm_;
        rm_->instance_group_configs_[instance_group->name()] = instance_group;
        rm_->instance_infos_[instance_info->instance_id()] = instance_info;
        for (const auto &strategy : instance_group->cache_config()->migration_strategies()) {
            if (!strategy) {
                continue;
            }
            if (dsm_->storage_map_.count(strategy->source_storage_name()) == 0) {
                dsm_->storage_map_[strategy->source_storage_name()] =
                    std::make_shared<TypedTestBackend>(mr_, DataStorageType::DATA_STORAGE_TYPE_NFS);
            }
            if (dsm_->storage_map_.count(strategy->target_storage_name()) == 0) {
                dsm_->storage_map_[strategy->target_storage_name()] =
                    std::make_shared<TypedTestBackend>(mr_, DataStorageType::DATA_STORAGE_TYPE_NFS);
            }
        }
        mm_->Start();
    }

    bool WaitForAsyncMigrationIdle(std::chrono::milliseconds timeout = std::chrono::milliseconds(3000)) {
        return WaitUntil([this]() { return mm_->PendingAsyncMigrationPrepareCountForTest() == 0; }, timeout);
    }

    std::vector<CacheLocationDelRequest> SubmittedDelRequestsSnapshot() {
        std::lock_guard<std::mutex> lock(submitted_del_requests_mutex);
        return submitted_del_requests;
    }

    void ClearSubmittedDelRequests() {
        std::lock_guard<std::mutex> lock(submitted_del_requests_mutex);
        submitted_del_requests.clear();
    }

    bool HasSubmittedDelRequests() {
        std::lock_guard<std::mutex> lock(submitted_del_requests_mutex);
        return !submitted_del_requests.empty();
    }

    bool HasNoSubmittedDelRequests() {
        std::lock_guard<std::mutex> lock(submitted_del_requests_mutex);
        return submitted_del_requests.empty();
    }

    std::size_t SubmittedDelRequestCount() {
        std::lock_guard<std::mutex> lock(submitted_del_requests_mutex);
        return submitted_del_requests.size();
    }

    std::vector<std::pair<std::string, std::int64_t>> SampleReclaimRequestsSnapshot() {
        std::lock_guard<std::mutex> lock(sample_reclaim_requests_mutex);
        return sample_reclaim_requests;
    }

    void ClearSampleReclaimRequests() {
        std::lock_guard<std::mutex> lock(sample_reclaim_requests_mutex);
        sample_reclaim_requests.clear();
        sample_reclaim_call_count = 0;
    }

    std::shared_ptr<MetaIndexer>
    AddMetaIndexerForInstance(const std::string &instance_id,
                              const std::uint64_t nfs_usage,
                              const std::optional<std::size_t> instance_key_count = std::nullopt) {
        auto meta_indexer = std::make_shared<MetaIndexer>();
        meta_indexer->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, nfs_usage);
        meta_indexers_by_instance[instance_id] = meta_indexer;
        instance_id_by_meta_indexer[meta_indexer.get()] = instance_id;
        if (instance_key_count.has_value()) {
            key_count_by_meta_indexer[meta_indexer.get()] = *instance_key_count;
        }
        return meta_indexer;
    }

    bool WaitUntilSubmittedDelRequests(std::chrono::milliseconds timeout = std::chrono::milliseconds(1000)) {
        return WaitUntil([this] { return HasSubmittedDelRequests(); }, timeout);
    }

    void CompleteSubmittedDelete(const std::size_t index, const PlanExecuteResult &result) {
        std::shared_ptr<std::promise<PlanExecuteResult>> promise;
        {
            std::lock_guard<std::mutex> lock(submitted_del_requests_mutex);
            ASSERT_LT(index, submitted_del_promises.size());
            promise = submitted_del_promises[index];
        }
        promise->set_value(result);
    }

    void ReplaceReclaimer(const CacheReclaimerAsyncDeleteConfig &config) {
        cache_reclaimer_->Stop();
        DeleteLimits limits;
        limits.reclaimer_per_group_type = {config.pending_location_limit_per_group_type,
                                           config.pending_bytes_limit_per_group_type};
        limits.sources[0] = {config.pending_delete_handler_limit, {0, config.pending_bytes_limit}};
        limits.retry_memory_bytes = config.free_busy_retry_memory_limit_bytes;
        spe_ = std::make_shared<SchedulePlanExecutor>(1, mim_, dsm_, mr_, 1, limits);
        cache_reclaimer_ =
            std::make_unique<CacheReclaimer>(10, 100, 10, 10, 16, rm_, mim_, msm_, spe_, mr_, em_, nullptr, config);
    }

    DeleteDemand NonPaceDemand(const std::string &group, DataStorageType type, uint64_t count, uint64_t bytes) {
        auto loc = MakeCacheLocation("target", CLS_SERVING, type, "nfs://store/key");
        DeleteDemand demand;
        auto cost = spe_->Deletes().Describe(*loc, 0, DeleteSource::Reclaimer, group, demand);
        cost.size = {count, bytes};
        demand.Add(cost);
        return demand;
    }

    bool FilterLocations(const std::shared_ptr<const InstanceInfo> &instance_info,
                         const std::vector<std::int64_t> &batch,
                         const CacheReclaimer::WaterLevelExceed &water_level_exceed,
                         std::vector<std::vector<std::string>> &location_ids,
                         CacheReclaimer::AgeStats &create_age_stats) {
        CacheReclaimer::BytesByStorageType bytes_by_type{};
        CacheReclaimer::CountsByStorageType location_counts_by_type{};
        std::uint64_t predicted_deleted_keys = 0;
        return cache_reclaimer_->FilterLocID(request_context_.get(),
                                             instance_info,
                                             batch,
                                             water_level_exceed,
                                             location_ids,
                                             bytes_by_type,
                                             location_counts_by_type,
                                             predicted_deleted_keys,
                                             create_age_stats);
    }

    int ListInstanceGroupCallCount() {
        std::lock_guard<std::mutex> lock(list_ins_group_mut);
        return list_ins_group_call_counter;
    }

    template <typename Sample>
    void CheckSamplingResumesAfterWorkerContention(std::mutex &sampling_mutex, Sample sample) {
        auto &reclaimer = *cache_reclaimer_;
        reclaimer.future_timeout_ms_ = 2000;
        reclaimer.active_filter_tasks_ = reclaimer.workers_.size() - 1;
        std::unique_lock<std::mutex> first_read(sampling_mutex);
        auto result = std::async(std::launch::async, std::move(sample));
        EXPECT_TRUE(WaitUntil([&] { return reclaimer.in_flight_sampling_tasks_ == 1; }));

        // Model a peer claiming the last slot before the driver sees the first result.
        ++reclaimer.active_filter_tasks_;
        first_read.unlock();
        EXPECT_TRUE(WaitUntil([&] { return reclaimer.in_flight_sampling_tasks_ == 0; }));
        EXPECT_EQ(std::future_status::timeout, result.wait_for(std::chrono::milliseconds(10)));
        reclaimer.FinishTask(true);
        EXPECT_TRUE(result.get());
        reclaimer.active_filter_tasks_ = 0;
    }

    void DelayGroupLruSamplingUntilPeerCollected(const std::string &instance_id) {
        const auto sampled = cache_reclaimer_->METRICS_(cache_reclaimer, group_lru_sampled_key_count);
        const auto sampled_before = sampled.Get();
        group_lru_test_backends.at(instance_id).sampling_hook = [this, sampled, sampled_before] {
            // This atomic counter advances only after the collector gets a
            // peer's ready Future, not merely when that peer enters its stub.
            EXPECT_TRUE(WaitUntil([sampled, sampled_before] { return sampled.Get() > sampled_before; }));
        };
    }

    std::shared_ptr<InstanceGroup> SetUpGroupLruScenario(const std::vector<std::string> &ids = {"a", "b"}) {
        // Existing scheduling/ordering cases specify their own small S/B
        // budgets. Default-ratio behavior is covered separately below.
        cache_reclaimer_->group_lru_config_.min_sampling_ratio = 1;
        stub_.set(ADDR(MetaIndexer, SampleReclaimCandidates), GroupLruSample_stub);
        stub_.set(ADDR(MetaIndexer, GetLocationMapsForMaintenance), GroupLruLocations_stub);
        cache_reclaimer_->job_state_flag_ = true;
        cache_reclaimer_->sampling_size_per_task_.store(2);
        EXPECT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 10));
        EXPECT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 2));
        spe_submit_auto_complete = false;
        max_key_count = 1000000;
        instance_infos.clear();
        for (std::size_t i = 0; i < ids.size(); ++i) {
            auto info = InstanceInfoFactory();
            info->set_instance_id(ids[i]);
            instance_infos.push_back(info);
            AddMetaIndexerForInstance(ids[i], 10000, 32);
            auto &data = group_lru_test_backends[ids[i]];
            for (std::int64_t key = 1; key <= 32; ++key) {
                data.keys.push_back(key);
                data.times[key] = std::to_string(1000 + i * 1000 + key);
                data.locations[key] = {{"loc",
                                        MakeCacheLocation("loc",
                                                          CacheLocationStatus::CLS_SERVING,
                                                          DataStorageType::DATA_STORAGE_TYPE_NFS,
                                                          "nfs://store/key?size=1")}};
            }
        }
        auto group = InstanceGroupFactory();
        group->quota_.set_capacity(100);
        group->quota_.quota_config_.clear();
        group->cache_config_->reclaim_strategy_->set_instance_reclaim_budget_policy(
            InstanceReclaimBudgetPolicy::GROUP_LRU);
        group->cache_config_->reclaim_strategy_->set_delay_before_delete_ms(1000);
        instance_groups = {group};
        rm_->instance_group_configs_[group->name()] = group;
        return group;
    }

    std::shared_ptr<GroupCacheBudget> MakeEnabledIndexBudget() {
        MetaCacheSizing sizing{1, 0};
        sizing.enable_index_watermarks = true;
        return std::make_shared<GroupCacheBudget>(sizing);
    }

    std::shared_ptr<Cache> BindIndexLru(std::size_t i, const std::shared_ptr<GroupCacheBudget> &group) {
        auto info = std::make_shared<InstanceInfo>(*instance_infos.at(i));
        auto budget = std::make_shared<MetaCacheBudget>(group);
        auto cache = NewLRUCache(group->CapacityBytes(), 0);
        budget->Bind(cache);
        info->set_cache_budget(budget);
        instance_infos[i] = info;
        return cache;
    }

    void SetGroupLruKeys(const std::string &id, std::int64_t count, std::int64_t rejected = 0) {
        auto &backend = group_lru_test_backends.at(id);
        const auto locations = backend.locations.at(1);
        backend.keys.clear();
        backend.locations.clear();
        for (std::int64_t key = 1; key <= count; ++key) {
            backend.keys.push_back(key);
            backend.times[key] = std::to_string(key);
            if (key > rejected) {
                backend.locations[key] = locations;
            }
        }
    }

    void ExpectGroupLruReadMetrics(std::size_t unique_keys, std::size_t read_keys, std::size_t batches) {
        EXPECT_EQ(unique_keys, cache_reclaimer_->get_cache_reclaimer_group_lru_unique_sampled_key_count_metrics());
        EXPECT_EQ(read_keys, cache_reclaimer_->get_cache_reclaimer_group_lru_eligibility_read_key_count_metrics());
        EXPECT_EQ(batches, cache_reclaimer_->get_cache_reclaimer_group_lru_eligibility_read_batch_count_metrics());
    }

    void CheckGroupLruReads(std::size_t rejected, std::size_t screened, std::size_t selected) {
        // Keep asserting the exact original serial window boundaries in fallback mode.
        const auto group = SetUpGroupLruScenario({"a"});
        group->cache_config()->reclaim_strategy()->set_max_slices_per_group(1);
        cache_reclaimer_->group_lru_config_.min_sampling_ratio = 4;
        cache_reclaimer_->batching_size_ = 1000;
        cache_reclaimer_->sampling_size_per_task_ = 0;
        SetGroupLruKeys("a", 4000, rejected);
        EXPECT_EQ(selected > 0, cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);

        const auto batches = (screened + 255) / 256;
        ASSERT_EQ(batches, group_lru_read_keys.size());
        for (std::size_t i = 0; i < batches; ++i) {
            const auto &keys = group_lru_read_keys[i];
            ASSERT_EQ(std::min<std::size_t>(256, screened - 256 * i), keys.size());
            for (std::size_t j = 0; j < keys.size(); ++j) {
                EXPECT_EQ(256 * i + j + 1, keys[j]);
            }
        }
        EXPECT_EQ(4000, cache_reclaimer_->get_cache_reclaimer_group_lru_sampled_key_count_metrics());
        ExpectGroupLruReadMetrics(4000, screened, batches);
        EXPECT_EQ(screened - rejected, cache_reclaimer_->get_cache_reclaimer_group_lru_candidate_count_metrics());
        EXPECT_EQ(selected, cache_reclaimer_->get_cache_reclaimer_group_lru_selected_block_count_metrics());
        EXPECT_EQ(selected, cache_reclaimer_->GetPredictedDeletedKeys(group->name()));
        const auto blocks = GroupLruSubmittedBlocks();
        ASSERT_EQ(selected, blocks.size());
        for (std::size_t i = 0; i < selected; ++i) {
            EXPECT_EQ(static_cast<std::int64_t>(rejected + i + 1), blocks[i].second);
        }
    }

    std::vector<std::pair<std::string, std::int64_t>> GroupLruSubmittedBlocks() {
        std::vector<std::pair<std::string, std::int64_t>> result;
        for (const auto &request : SubmittedDelRequestsSnapshot()) {
            for (std::size_t i = 0; i < request.block_keys.size(); ++i) {
                if (!request.location_ids[i].empty()) {
                    result.emplace_back(request.instance_id, request.block_keys[i]);
                }
            }
        }
        return result;
    }

    MetaLocalBackend *
    UseRealLocalReclaimBackend(const std::string &id,
                               KeyType rejected_prefix = 0,
                               bool event_report_prefix = false,
                               const std::function<CacheLocationConstPtr(KeyType)> &make_location = {}) {
        stub_.reset(ADDR(MetaIndexer, SampleReclaimCandidates));
        stub_.reset(ADDR(MetaIndexer, GetLocationMapsForMaintenance));
        auto &indexer = meta_indexers_by_instance.at(id);
        indexer->backend_manager_ = std::make_unique<MetaStorageBackendManager>();
        auto backend = std::make_unique<MetaLocalBackend>();
        auto *local = backend.get();
        auto config = std::make_shared<MetaStorageBackendConfig>();
        config->SetStorageUri("local://?capacity=64&num_shard_bits=0&sample_times=1");
        EXPECT_EQ(EC_OK, local->Init(id, config));
        indexer->backend_manager_->persistent_backend_ = std::move(backend);
        EXPECT_EQ(EC_OK, indexer->backend_manager_->Open());
        for (KeyType key = 1; key <= 32; ++key) {
            CacheLocationConstPtr location;
            if (make_location) {
                location = make_location(key);
            } else {
                const bool rejected = key <= rejected_prefix;
                const auto status = rejected && !event_report_prefix ? CLS_DELETING : CLS_SERVING;
                const auto type = rejected && event_report_prefix ? DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2
                                                                  : DataStorageType::DATA_STORAGE_TYPE_NFS;
                location = MakeCacheLocation("loc", status, type, "nfs://store/key?size=1");
            }
            EXPECT_EQ(std::vector<ErrorCode>{EC_OK},
                      local->Put(nullptr, {key}, {{{"loc", location}}}, PropertyMapVector(1)));
            EXPECT_TRUE(local->cache_->ApplyToEntryNoTouch(
                MetaLocalBackend::KeyToView(key),
                [key](Cache::ObjectPtr value, size_t, const Cache::CacheItemHelper *) -> ssize_t {
                    static_cast<MetaMemCacheItem *>(value)->last_access_time_.store(key * 100);
                    return 0;
                }));
        }
        local->shard_oldest_access_time_[0].store(100);
        return local;
    }

    std::array<double, 6> GroupLruAgeMetrics() {
        return {cache_reclaimer_->get_cache_reclaimer_reclaim_batch_lru_age_min_us_metrics(),
                cache_reclaimer_->get_cache_reclaimer_reclaim_batch_lru_age_max_us_metrics(),
                cache_reclaimer_->get_cache_reclaimer_reclaim_batch_lru_age_avg_us_metrics(),
                cache_reclaimer_->get_cache_reclaimer_reclaim_batch_create_age_min_us_metrics(),
                cache_reclaimer_->get_cache_reclaimer_reclaim_batch_create_age_max_us_metrics(),
                cache_reclaimer_->get_cache_reclaimer_reclaim_batch_create_age_avg_us_metrics()};
    }

    std::shared_ptr<InstanceGroup> SetUpFairRotationScenario() {
        cache_reclaimer_->job_state_flag_ = true;
        spe_submit_auto_complete = false;
        instance_infos.clear();
        for (const auto &[id, usage] :
             std::vector<std::pair<std::string, std::uint64_t>>{{"large", 600}, {"medium", 300}, {"small", 100}}) {
            auto instance = InstanceInfoFactory();
            instance->set_instance_id(id);
            instance_infos.push_back(instance);
            AddMetaIndexerForInstance(id, usage);
        }

        auto group = InstanceGroupFactory();
        group->quota_.set_capacity(1200);
        group->quota_.quota_config_.clear();
        group->cache_config_->reclaim_strategy_->trigger_strategy_.set_used_percentage(0.8);
        instance_groups = {group};
        EXPECT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 100));
        EXPECT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 10));
        // One task per Instance, with duplicate sampled keys collapsing to a single victim.
        // Its 50-byte credit covers the 40-byte gap; official usage stays fixed between rounds.
        cache_reclaimer_->sampling_size_per_task_.store(1000);
        batch_get_loc_out_maps = {CacheLocationMap{
            {"fifty_bytes",
             MakeCacheLocation("fifty_bytes",
                               CacheLocationStatus::CLS_SERVING,
                               DataStorageType::DATA_STORAGE_TYPE_NFS,
                               "nfs://store/key?size=50")},
        }};
        return group;
    }

    static CacheReclaimer::FairReclaimPlan MakeFairRotationPlan(const std::vector<std::string> &ids) {
        CacheReclaimer::FairReclaimPlan plan;
        for (const auto &id : ids) {
            CacheReclaimer::FairReclaimPlanItem item;
            item.instance_id = id;
            item.batch_size = 1;
            item.sampling_size = 10;
            plan.items.push_back(std::move(item));
        }
        return plan;
    }

    std::vector<std::string> FairRotationOrder(const std::string &group) const {
        const auto it = cache_reclaimer_->fair_rotation_by_group_.find(group);
        if (it == cache_reclaimer_->fair_rotation_by_group_.end()) {
            return {};
        }
        const auto &ids = it->second.instance_ids;
        return {ids.begin(), ids.end()};
    }

    Stub stub_;
    std::unique_ptr<CacheReclaimer> cache_reclaimer_;
    std::shared_ptr<RegistryManager> rm_;
    std::shared_ptr<MetaIndexerManager> mim_;
    std::shared_ptr<MetaSearcherManager> msm_;
    std::shared_ptr<DataStorageManager> dsm_;
    std::shared_ptr<SchedulePlanExecutor> spe_;
    std::shared_ptr<MetricsRegistry> mr_;
    std::shared_ptr<EventManager> em_;
    std::shared_ptr<MigrationManager> mm_;
    std::shared_ptr<RequestContext> request_context_;
};

TEST_F(CacheReclaimerTest, TestStartStop) {
    stub_.reset(ADDR(RegistryManager, ListInstanceGroup));
    stub_.reset(ADDR(RegistryManager, ListInstanceInfo));
    stub_.reset(static_cast<spe_submit_async_loc>(ADDR(SchedulePlanExecutor, SubmitAsync)));
    stub_.reset(ADDR(MetaIndexerManager, GetMetaIndexer));
    stub_.reset(ADDR(MetaIndexer, GetProperties));
    stub_.reset(ADDR(MetaIndexer, RandomSample));
    stub_.reset(ADDR(MetaIndexer, SampleReclaimCandidates));
    stub_.reset(ADDR(MetaIndexer, GetKeyCount));
    stub_.reset(ADDR(MetaIndexer, GetMaxKeyCount));
    stub_.reset(ADDR(MetaIndexer, PersistMetaData));
    stub_.reset(ADDR(MetaSearcherManager, GetMetaSearcher));
    stub_.reset(ADDR(MetaSearcher, BatchGetLocation));

    {
        // test the normal start and stop case
        ASSERT_FALSE(cache_reclaimer_->IsRunning());
        ASSERT_FALSE(cache_reclaimer_->IsPaused());
        ASSERT_TRUE(cache_reclaimer_->reclaim_threads_.empty());

        ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());
        ASSERT_TRUE(cache_reclaimer_->IsRunning());
        ASSERT_FALSE(cache_reclaimer_->IsPaused());
        ASSERT_FALSE(cache_reclaimer_->reclaim_threads_.empty());

        std::this_thread::sleep_for(std::chrono::milliseconds(100));

        cache_reclaimer_->Stop();
        ASSERT_FALSE(cache_reclaimer_->IsRunning());
        ASSERT_FALSE(cache_reclaimer_->IsPaused());
        ASSERT_TRUE(cache_reclaimer_->reclaim_threads_.empty());
    }

    {
        // test multiple (sequential) calls on start and stop
        ASSERT_FALSE(cache_reclaimer_->IsRunning());
        ASSERT_TRUE(cache_reclaimer_->reclaim_threads_.empty());

        // round 1
        ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());
        ASSERT_TRUE(cache_reclaimer_->IsRunning());
        ASSERT_FALSE(cache_reclaimer_->reclaim_threads_.empty());

        std::this_thread::sleep_for(std::chrono::milliseconds(100));

        cache_reclaimer_->Stop();
        ASSERT_FALSE(cache_reclaimer_->IsRunning());
        ASSERT_TRUE(cache_reclaimer_->reclaim_threads_.empty());

        // round 2
        ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());
        ASSERT_TRUE(cache_reclaimer_->IsRunning());
        ASSERT_FALSE(cache_reclaimer_->reclaim_threads_.empty());

        std::this_thread::sleep_for(std::chrono::milliseconds(100));

        cache_reclaimer_->Stop();
        ASSERT_FALSE(cache_reclaimer_->IsRunning());
        ASSERT_TRUE(cache_reclaimer_->reclaim_threads_.empty());
    }

    {
        // test the case that all the dependencies are given as nullptr
        auto cache_reclaimer = std::make_unique<CacheReclaimer>(
            1000, 100, 100, 100, 16, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        ASSERT_EQ(ErrorCode::EC_ERROR, cache_reclaimer->Start());
        ASSERT_FALSE(cache_reclaimer->IsRunning());
        ASSERT_TRUE(cache_reclaimer->reclaim_threads_.empty());
    }

    {
        // test the case that RegisterManager is nullptr
        auto cache_reclaimer =
            std::make_unique<CacheReclaimer>(1000, 100, 100, 100, 16, nullptr, mim_, msm_, spe_, mr_, em_, nullptr);
        ASSERT_EQ(ErrorCode::EC_ERROR, cache_reclaimer->Start());
        ASSERT_FALSE(cache_reclaimer->IsRunning());
        ASSERT_TRUE(cache_reclaimer->reclaim_threads_.empty());
    }

    {
        // test the case that MetaIndexerManager is nullptr
        auto cache_reclaimer =
            std::make_unique<CacheReclaimer>(1000, 100, 100, 100, 16, rm_, nullptr, msm_, spe_, mr_, em_, nullptr);
        ASSERT_EQ(ErrorCode::EC_ERROR, cache_reclaimer->Start());
        ASSERT_FALSE(cache_reclaimer->IsRunning());
        ASSERT_TRUE(cache_reclaimer->reclaim_threads_.empty());
    }

    {
        // test the case that MetaSearcherManager is nullptr
        auto cache_reclaimer =
            std::make_unique<CacheReclaimer>(1000, 100, 100, 100, 16, rm_, mim_, nullptr, spe_, mr_, em_, nullptr);
        ASSERT_EQ(ErrorCode::EC_ERROR, cache_reclaimer->Start());
        ASSERT_FALSE(cache_reclaimer->IsRunning());
        ASSERT_TRUE(cache_reclaimer->reclaim_threads_.empty());
    }

    {
        // test the case that SchedulePlanExecutor is nullptr
        auto cache_reclaimer =
            std::make_unique<CacheReclaimer>(1000, 100, 100, 100, 16, rm_, mim_, msm_, nullptr, mr_, em_, nullptr);
        ASSERT_EQ(ErrorCode::EC_ERROR, cache_reclaimer->Start());
        ASSERT_FALSE(cache_reclaimer->IsRunning());
        ASSERT_TRUE(cache_reclaimer->reclaim_threads_.empty());
    }

    {
        // test the case that MetricsRegistry is nullptr
        auto cache_reclaimer =
            std::make_unique<CacheReclaimer>(1000, 100, 100, 100, 16, rm_, mim_, msm_, spe_, nullptr, em_, nullptr);
        ASSERT_EQ(ErrorCode::EC_ERROR, cache_reclaimer->Start());
        ASSERT_FALSE(cache_reclaimer->IsRunning());
        ASSERT_TRUE(cache_reclaimer->reclaim_threads_.empty());
    }

    {
        // test the case that MetricsRegistry is nullptr
        auto cache_reclaimer =
            std::make_unique<CacheReclaimer>(1000, 100, 100, 100, 16, rm_, mim_, msm_, spe_, mr_, nullptr, nullptr);
        ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer->Start());
        ASSERT_TRUE(cache_reclaimer->IsRunning());
        ASSERT_FALSE(cache_reclaimer->reclaim_threads_.empty());
    }
}

TEST_F(CacheReclaimerTest, DestroyWhileWorkersEnterWait) {
    // Workers start in the constructor, even when Start() is never called.
    for (int i = 0; i < 64; ++i) {
        CacheReclaimer reclaimer(1000, 100, 100, 100, 4, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    }
}

TEST_F(CacheReclaimerTest, TestFastExiting) {
    cache_reclaimer_->SetSleepIntervalMs(request_context_.get(), 1000);

    const auto start_tp = std::chrono::steady_clock::now();

    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());
    ASSERT_TRUE(cache_reclaimer_->IsRunning());
    ASSERT_FALSE(cache_reclaimer_->reclaim_threads_.empty());

    std::this_thread::sleep_for(std::chrono::milliseconds(8));

    cache_reclaimer_->Stop();
    const auto stop_tp = std::chrono::steady_clock::now();

    ASSERT_FALSE(cache_reclaimer_->IsRunning());
    ASSERT_TRUE(cache_reclaimer_->reclaim_threads_.empty());
    ASSERT_GT(std::chrono::milliseconds(100), stop_tp - start_tp);
}

TEST_F(CacheReclaimerTest, TestPauseResume) {
    sample_reclaim_keys = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    get_out_properties = {
        {
            {PROPERTY_LRU_TIME, "0"},
        },
        {
            {PROPERTY_LRU_TIME, "1"},
        },
        {
            {PROPERTY_LRU_TIME, "2"},
        },
        {
            {PROPERTY_LRU_TIME, "3"},
        },
        {
            {PROPERTY_LRU_TIME, "4"},
        },
        {
            {PROPERTY_LRU_TIME, "5"},
        },
        {
            {PROPERTY_LRU_TIME, "6"},
        },
        {
            {PROPERTY_LRU_TIME, "7"},
        },
        {
            {PROPERTY_LRU_TIME, "8"},
        },
        {
            {PROPERTY_LRU_TIME, "9"},
        },
    };

    // update the trigger strategy to trigger the reclaiming
    // so that the reclaiming method shall be entered
    dummy_meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 4096);

    // use instance 0 from setup()
    // construct instance 1
    const auto ins_info = InstanceInfoFactory();
    ins_info->set_instance_id("test_instance_id_2");
    instance_infos.emplace_back(ins_info);

    instance_groups.clear();
    const auto ins_group = InstanceGroupFactory();
    ins_group->quota_.set_capacity(2048);
    instance_groups.emplace_back(ins_group);

    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), sample_reclaim_keys.size()));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 2));
    batch_get_loc_out_maps = MakeServingLocationMaps(cache_reclaimer_->GetBatchingSize(request_context_.get()));

    {
        cache_reclaimer_->Pause();
        ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());

        std::this_thread::sleep_for(std::chrono::milliseconds(16));
        ASSERT_TRUE(cache_reclaimer_->IsRunning()); // the worker thread should still be running
        ASSERT_TRUE(cache_reclaimer_->IsPaused());  // the worker thread is in paused state
        ASSERT_TRUE(HasNoSubmittedDelRequests());
    }

    {
        cache_reclaimer_->Resume();
        ASSERT_TRUE(cache_reclaimer_->IsRunning()); // the worker thread should still be running
        ASSERT_FALSE(cache_reclaimer_->IsPaused()); // the worker thread is not in paused state

        ASSERT_TRUE(WaitUntilSubmittedDelRequests());
        const auto requests = SubmittedDelRequestsSnapshot();
        ASSERT_FALSE(requests.empty());
        const auto &req = requests.back();
        ASSERT_EQ(2, req.block_keys.size());
        ASSERT_TRUE(VecContains(req.block_keys, 0));
        ASSERT_TRUE(VecContains(req.block_keys, 1));
    }
}

TEST_F(CacheReclaimerTest, TestDoubleStarts) {
    // calling Start() while reclaimer job is running should be prohibited
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());
    ASSERT_TRUE(cache_reclaimer_->IsRunning());
    ASSERT_FALSE(cache_reclaimer_->reclaim_threads_.empty());
    const auto tid0 = cache_reclaimer_->reclaim_threads_.front().get_id();

    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    ASSERT_EQ(ErrorCode::EC_EXIST, cache_reclaimer_->Start());
    ASSERT_TRUE(cache_reclaimer_->IsRunning());
    ASSERT_FALSE(cache_reclaimer_->reclaim_threads_.empty());
    const auto tid1 = cache_reclaimer_->reclaim_threads_.front().get_id();

    // thread id should not change
    ASSERT_EQ(tid0, tid1);
}

TEST_F(CacheReclaimerTest, TestDoubleStops) {
    {
        // test stop while not started
        cache_reclaimer_->Stop();
        ASSERT_FALSE(cache_reclaimer_->IsRunning());
        ASSERT_TRUE(cache_reclaimer_->reclaim_threads_.empty());
    }

    {
        // test double stops, which is allowed and should work fine
        // the 2nd call (and the after, if any) should have no effect
        ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());
        ASSERT_TRUE(cache_reclaimer_->IsRunning());

        std::this_thread::sleep_for(std::chrono::milliseconds(100));

        // 1st stop
        cache_reclaimer_->Stop();
        ASSERT_FALSE(cache_reclaimer_->IsRunning());
        ASSERT_TRUE(cache_reclaimer_->reclaim_threads_.empty());

        // 2nd stop
        cache_reclaimer_->Stop();
        ASSERT_FALSE(cache_reclaimer_->IsRunning());
        ASSERT_TRUE(cache_reclaimer_->reclaim_threads_.empty());
    }
}

TEST_F(CacheReclaimerTest, TestWorkerConfigValues) {
    cache_reclaimer_ = std::make_unique<CacheReclaimer>(
        1000, 100, 100, 100, 16, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);

    {
        // default values
        ASSERT_EQ(1000, cache_reclaimer_->GetSamplingSize(request_context_.get()));
        ASSERT_EQ(100, cache_reclaimer_->GetBatchingSize(request_context_.get()));
        ASSERT_EQ(100, cache_reclaimer_->GetSleepIntervalMs(request_context_.get()));
    }

    {
        // sampling size boundary
        constexpr std::size_t limit = 1 << 16;

        ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 0));
        ASSERT_EQ(0, cache_reclaimer_->GetSamplingSize(request_context_.get()));

        ASSERT_EQ(ErrorCode::EC_OK,
                  cache_reclaimer_->SetSamplingSize(request_context_.get(), std::numeric_limits<std::size_t>::min()));
        ASSERT_EQ(std::numeric_limits<std::size_t>::min(), cache_reclaimer_->GetSamplingSize(request_context_.get()));

        ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), limit - 1));
        ASSERT_EQ(limit - 1, cache_reclaimer_->GetSamplingSize(request_context_.get()));

        ASSERT_EQ(ErrorCode::EC_OUT_OF_RANGE, cache_reclaimer_->SetSamplingSize(request_context_.get(), limit));
        ASSERT_EQ(limit - 1, cache_reclaimer_->GetSamplingSize(request_context_.get()));

        ASSERT_EQ(ErrorCode::EC_OUT_OF_RANGE, cache_reclaimer_->SetSamplingSize(request_context_.get(), -1));
        ASSERT_EQ(limit - 1, cache_reclaimer_->GetSamplingSize(request_context_.get()));

        ASSERT_EQ(ErrorCode::EC_OUT_OF_RANGE,
                  cache_reclaimer_->SetSamplingSize(request_context_.get(), std::numeric_limits<std::size_t>::max()));
        ASSERT_EQ(limit - 1, cache_reclaimer_->GetSamplingSize(request_context_.get()));
    }

    {
        // batching size boundary
        constexpr std::size_t limit = 1 << 16;

        ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 0));
        ASSERT_EQ(0, cache_reclaimer_->GetBatchingSize(request_context_.get()));

        ASSERT_EQ(ErrorCode::EC_OK,
                  cache_reclaimer_->SetBatchingSize(request_context_.get(), std::numeric_limits<std::size_t>::min()));
        ASSERT_EQ(std::numeric_limits<std::size_t>::min(), cache_reclaimer_->GetBatchingSize(request_context_.get()));

        ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), limit - 1));
        ASSERT_EQ(limit - 1, cache_reclaimer_->GetBatchingSize(request_context_.get()));

        ASSERT_EQ(ErrorCode::EC_OUT_OF_RANGE, cache_reclaimer_->SetBatchingSize(request_context_.get(), limit));
        ASSERT_EQ(limit - 1, cache_reclaimer_->GetBatchingSize(request_context_.get()));

        ASSERT_EQ(ErrorCode::EC_OUT_OF_RANGE, cache_reclaimer_->SetBatchingSize(request_context_.get(), -1));
        ASSERT_EQ(limit - 1, cache_reclaimer_->GetBatchingSize(request_context_.get()));

        ASSERT_EQ(ErrorCode::EC_OUT_OF_RANGE,
                  cache_reclaimer_->SetBatchingSize(request_context_.get(), std::numeric_limits<std::size_t>::max()));
        ASSERT_EQ(limit - 1, cache_reclaimer_->GetBatchingSize(request_context_.get()));
    }

    {
        // sleep time boundary
        cache_reclaimer_->SetSleepIntervalMs(request_context_.get(), 0);
        ASSERT_EQ(0, cache_reclaimer_->GetSleepIntervalMs(request_context_.get()));

        cache_reclaimer_->SetSleepIntervalMs(request_context_.get(), std::numeric_limits<std::uint32_t>::max());
        ASSERT_EQ(std::numeric_limits<std::uint32_t>::max(),
                  cache_reclaimer_->GetSleepIntervalMs(request_context_.get()));

        cache_reclaimer_->SetSleepIntervalMs(request_context_.get(), -1);
        ASSERT_EQ(static_cast<uint32_t>(-1), cache_reclaimer_->GetSleepIntervalMs(request_context_.get()));
    }
}

TEST_F(CacheReclaimerTest, TestWorkerConfigWhenRunning) {
    cache_reclaimer_->SetSleepIntervalMs(request_context_.get(), 0); // no sleeping
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());
    for (int i = 0; i != 32738; ++i) {
        ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), i));
        ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), i));
        cache_reclaimer_->SetSleepIntervalMs(request_context_.get(), 0);

        ASSERT_EQ(i, cache_reclaimer_->GetSamplingSize(request_context_.get()));
        ASSERT_EQ(i, cache_reclaimer_->GetBatchingSize(request_context_.get()));
        ASSERT_EQ(0, cache_reclaimer_->GetSleepIntervalMs(request_context_.get()));
    }
}

TEST_F(CacheReclaimerTest, TestCopyControl) {
    ASSERT_FALSE(std::is_default_constructible<CacheReclaimer>::value);
    ASSERT_FALSE(std::is_copy_constructible<CacheReclaimer>::value);
    ASSERT_FALSE(std::is_copy_assignable<CacheReclaimer>::value);
    ASSERT_FALSE(std::is_move_constructible<CacheReclaimer>::value);
    ASSERT_FALSE(std::is_move_assignable<CacheReclaimer>::value);
    ASSERT_FALSE(std::is_swappable<CacheReclaimer>::value);
}

TEST_F(CacheReclaimerTest, TestRegistryManagerListInstanceGroupUnexpectedReturn) {
    list_ins_group_result = ErrorCode::EC_ERROR;

    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());

    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    ASSERT_TRUE(cache_reclaimer_->IsRunning()); // the worker thread should still be running
}

TEST_F(CacheReclaimerTest, TestNullInstanceGroup) {
    instance_groups.emplace_back(nullptr);

    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());

    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    ASSERT_TRUE(cache_reclaimer_->IsRunning()); // the worker thread should still be running
}

TEST_F(CacheReclaimerTest, TestRegistryManagerListInstanceInfoUnexpectedReturn) {
    list_ins_info_result = ErrorCode::EC_ERROR;

    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());

    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    ASSERT_TRUE(cache_reclaimer_->IsRunning()); // the worker thread should still be running
}

TEST_F(CacheReclaimerTest, TestNullInstanceInfo) {
    // craft a case that can trigger the actual reclaiming
    // so that the reclaiming method shall be entered
    dummy_meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 4096);
    instance_groups.clear();
    const auto ins_group = InstanceGroupFactory();
    ins_group->quota_.set_capacity(2048);
    instance_groups.emplace_back(ins_group);

    instance_infos.emplace_back(nullptr);

    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());

    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    ASSERT_TRUE(cache_reclaimer_->IsRunning()); // the worker thread should still be running
}

TEST_F(CacheReclaimerTest, TestNullCacheConfig) {
    instance_groups.clear();
    const auto ins_group = InstanceGroupFactory();
    ins_group->set_cache_config(nullptr);
    instance_groups.emplace_back(ins_group);

    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());

    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    ASSERT_TRUE(cache_reclaimer_->IsRunning()); // the worker thread should still be running
}

TEST_F(CacheReclaimerTest, TestNullReclaimStrategy) {
    instance_groups.clear();
    const auto ins_group = InstanceGroupFactory();
    ins_group->cache_config_->set_reclaim_strategy(nullptr);
    instance_groups.emplace_back(ins_group);

    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());

    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    ASSERT_TRUE(cache_reclaimer_->IsRunning()); // the worker thread should still be running
}

TEST_F(CacheReclaimerTest, TestNullMetaIndexer) {
    dummy_meta_indexer = nullptr;

    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());

    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    ASSERT_TRUE(cache_reclaimer_->IsRunning()); // the worker thread should still be running
}

TEST_F(CacheReclaimerTest, TestNullMetaSearcher) {
    dummy_meta_searcher = nullptr;

    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());

    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    ASSERT_TRUE(cache_reclaimer_->IsRunning()); // the worker thread should still be running
}

TEST_F(CacheReclaimerTest, TestTriggerReclaiming04) {
    // instance 0 block byte size = 1024, key count = 1
    // instance 1 block byte size = 1024, key count = 1
    // (1024 * 1 + 1024 * 1) / 2048 > 0.8
    // should trigger reclaiming by the used_percentage strategy
    dummy_meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 1024); // x2 instances

    // use instance 0 from setup()

    // construct instance 1
    const auto ins_info = InstanceInfoFactory();
    ins_info->set_instance_id("test_instance_id_2");
    instance_infos.emplace_back(ins_info);

    const auto ins_group = InstanceGroupFactory();
    ins_group->quota_.set_capacity(2048);
    cache_reclaimer_->job_state_flag_ = true;
    auto wle = cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                                     ins_group->name(),
                                                     ins_group->quota(),
                                                     ins_group->cache_config()->reclaim_strategy(),
                                                     instance_infos);
    ASSERT_TRUE(CacheReclaimer::IsTriggerReclaiming(wle));
    ASSERT_TRUE(wle->CheckGroupWaterLevelExceed());
    ASSERT_FALSE(wle->CheckStorageTypeWaterLevelExceed());
    ASSERT_TRUE(wle->GetGeneralWaterLevelExceed());
    ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_UNKNOWN));
    ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS));
    ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE));
    ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL));
    ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_NFS));
    ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS));
}

TEST_F(CacheReclaimerTest, TestTriggerReclaiming05) {
    // instance 0 block byte size = 1024, key count = 1
    // (1024 * 1) / 2048 < 0.8
    // should *not* trigger reclaiming by the used_percentage strategy
    dummy_meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 1024);

    // use instance 0 from setup()

    const auto ins_group = InstanceGroupFactory();
    ins_group->quota_.set_capacity(2048);
    cache_reclaimer_->job_state_flag_ = true;
    auto wle = cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                                     ins_group->name(),
                                                     ins_group->quota(),
                                                     ins_group->cache_config()->reclaim_strategy(),
                                                     instance_infos);
    ASSERT_FALSE(CacheReclaimer::IsTriggerReclaiming(wle));
}

TEST_F(CacheReclaimerTest, TestTriggerReclaiming06) {
    // instance 0 block byte size = 1024, key count = 1
    // (double)(1024 * 1) / 2048.0 is very close to 0.5
    // should trigger reclaiming by the used_percentage strategy
    dummy_meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 1024);

    // use instance 0 from setup()

    const auto ins_group = InstanceGroupFactory();
    ins_group->quota_.set_capacity(2048);
    ins_group->cache_config_->reclaim_strategy_->trigger_strategy_.set_used_percentage(0.5);
    cache_reclaimer_->job_state_flag_ = true;
    auto wle = cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                                     ins_group->name(),
                                                     ins_group->quota(),
                                                     ins_group->cache_config()->reclaim_strategy(),
                                                     instance_infos);
    ASSERT_TRUE(CacheReclaimer::IsTriggerReclaiming(wle));
    ASSERT_TRUE(wle->CheckGroupWaterLevelExceed());
    ASSERT_FALSE(wle->CheckStorageTypeWaterLevelExceed());
    ASSERT_TRUE(wle->GetGeneralWaterLevelExceed());
    ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_UNKNOWN));
    ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS));
    ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE));
    ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL));
    ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_NFS));
    ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS));
}

TEST_F(CacheReclaimerTest, TestTriggerReclaiming07) {
    // instance 0 block byte size = 1024, key count = 1
    // instance 1 block byte size = 1024, key count = 1
    // (1024 * 1 + 1024 * 1) / 2048 < 1.2
    // should *not* trigger reclaiming by the used_percentage strategy
    dummy_meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 1024); // x2 instances

    // use instance 0 from setup()

    // construct instance 1
    const auto ins_info = InstanceInfoFactory();
    ins_info->set_instance_id("test_instance_id_2");
    instance_infos.emplace_back(ins_info);

    const auto ins_group = InstanceGroupFactory();
    ins_group->quota_.set_capacity(2048);
    ins_group->cache_config_->reclaim_strategy_->trigger_strategy_.set_used_percentage(1.2);
    cache_reclaimer_->job_state_flag_ = true;
    auto wle = cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                                     ins_group->name(),
                                                     ins_group->quota(),
                                                     ins_group->cache_config()->reclaim_strategy(),
                                                     instance_infos);
    ASSERT_FALSE(CacheReclaimer::IsTriggerReclaiming(wle));
}

TEST_F(CacheReclaimerTest, TestTriggerReclaiming08) {
    // instance 0 block byte size = 1024, key count = 1
    // instance 1 block byte size = 1024, key count = 1
    // instance 2 block byte size = 1024, key count = 1
    // (1024 * 1 + 1024 * 1 + 1024 * 1) / 2048 > 1.2
    // should trigger reclaiming by the used_percentage strategy
    dummy_meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 1024); // x3 instances

    // use instance 0 from setup()

    // construct instance 1 and 2
    {
        const auto ins_info = InstanceInfoFactory();
        ins_info->set_instance_id("test_instance_id_2");
        instance_infos.emplace_back(ins_info);
    }

    {
        const auto ins_info = InstanceInfoFactory();
        ins_info->set_instance_id("test_instance_id3");
        instance_infos.emplace_back(ins_info);
    }

    const auto ins_group = InstanceGroupFactory();
    ins_group->quota_.set_capacity(2048);
    ins_group->cache_config_->reclaim_strategy_->trigger_strategy_.set_used_percentage(1.2);
    cache_reclaimer_->job_state_flag_ = true;
    auto wle = cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                                     ins_group->name(),
                                                     ins_group->quota(),
                                                     ins_group->cache_config()->reclaim_strategy(),
                                                     instance_infos);
    ASSERT_TRUE(CacheReclaimer::IsTriggerReclaiming(wle));
    ASSERT_TRUE(wle->CheckGroupWaterLevelExceed());
    ASSERT_FALSE(wle->CheckStorageTypeWaterLevelExceed());
    ASSERT_TRUE(wle->GetGeneralWaterLevelExceed());
    ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_UNKNOWN));
    ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS));
    ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE));
    ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL));
    ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_NFS));
    ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS));
}

TEST_F(CacheReclaimerTest, TestTriggerReclaiming09) {
    // instance 0 block byte size = 1024, key count = 16, max key count = 32
    // instance 1 block byte size = 1024, key count = 16, max key count = 32
    // (16 + 16) / (32 + 32) < 0.8
    // should not trigger reclaiming by the used_percentage strategy
    dummy_meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 1024); // x2 instances
    key_count = 16;
    max_key_count = 32;

    // use instance 0 from setup()

    // construct instance 1
    const auto ins_info = InstanceInfoFactory();
    ins_info->set_instance_id("test_instance_id_2");
    instance_infos.emplace_back(ins_info);

    const auto &ins_group = instance_groups.at(0);
    cache_reclaimer_->job_state_flag_ = true;
    auto wle = cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                                     ins_group->name(),
                                                     ins_group->quota(),
                                                     ins_group->cache_config()->reclaim_strategy(),
                                                     instance_infos);
    ASSERT_FALSE(CacheReclaimer::IsTriggerReclaiming(wle));
}

TEST_F(CacheReclaimerTest, TestTriggerReclaiming10) {
    // instance 0 block byte size = 1024, key count = 32, max key count = 32
    // instance 1 block byte size = 1024, key count = 32, max key count = 32
    // (double)((32 + 32) / (32 + 32)) is very close to 1.0
    // should trigger reclaiming by the used_percentage strategy
    dummy_meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 1024); // x2 isntances
    key_count = 32;
    max_key_count = 32;

    // use instance 0 from setup()

    // construct instance 1
    const auto ins_info = InstanceInfoFactory();
    ins_info->set_instance_id("test_instance_id_2");
    instance_infos.emplace_back(ins_info);

    const auto ins_group = InstanceGroupFactory();
    ins_group->cache_config_->reclaim_strategy_->trigger_strategy_.set_used_percentage(1.0);
    cache_reclaimer_->job_state_flag_ = true;
    auto wle = cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                                     ins_group->name(),
                                                     ins_group->quota(),
                                                     ins_group->cache_config()->reclaim_strategy(),
                                                     instance_infos);
    ASSERT_TRUE(CacheReclaimer::IsTriggerReclaiming(wle));
    ASSERT_TRUE(wle->CheckGroupWaterLevelExceed());
    ASSERT_FALSE(wle->CheckStorageTypeWaterLevelExceed());
    ASSERT_TRUE(wle->GetGeneralWaterLevelExceed());
    ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_UNKNOWN));
    ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS));
    ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE));
    ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL));
    ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_NFS));
    ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS));
}

TEST_F(CacheReclaimerTest, TestTriggerReclaiming11) {
    // instance 0 block byte size = 1024, key count = 32, max key count = 32
    // instance 1 block byte size = 1024, key count = 32, max key count = 32
    // (double)((32 + 32) / (32 + 32)) > 0.8
    // should trigger reclaiming by the used_percentage strategy
    dummy_meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 1024); // x2 instances
    key_count = 32;
    max_key_count = 32;

    // use instance 0 from setup()

    // construct instance 1
    const auto ins_info = InstanceInfoFactory();
    ins_info->set_instance_id("test_instance_id_2");
    instance_infos.emplace_back(ins_info);

    const auto &ins_group = instance_groups.at(0);
    cache_reclaimer_->job_state_flag_ = true;
    auto wle = cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                                     ins_group->name(),
                                                     ins_group->quota(),
                                                     ins_group->cache_config()->reclaim_strategy(),
                                                     instance_infos);
    ASSERT_TRUE(CacheReclaimer::IsTriggerReclaiming(wle));
    ASSERT_TRUE(wle->CheckGroupWaterLevelExceed());
    ASSERT_FALSE(wle->CheckStorageTypeWaterLevelExceed());
    ASSERT_TRUE(wle->GetGeneralWaterLevelExceed());
    ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_UNKNOWN));
    ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS));
    ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE));
    ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL));
    ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_NFS));
    ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS));
}

TEST_F(CacheReclaimerTest, TestTriggerReclaiming15) {
    // test empty instance info list
    // should *not* trigger reclaiming

    const auto ins_group = InstanceGroupFactory();
    ins_group->quota_.set_capacity(2048);
    instance_infos.clear();
    cache_reclaimer_->job_state_flag_ = true;
    auto wle = cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                                     ins_group->name(),
                                                     ins_group->quota(),
                                                     ins_group->cache_config()->reclaim_strategy(),
                                                     instance_infos);
    ASSERT_FALSE(CacheReclaimer::IsTriggerReclaiming(wle));
}

TEST_F(CacheReclaimerTest, TestTriggerReclaiming16) {
    // test edge cases: divide by zero, negative quota

    // use instance 0 from setup()

    // construct instance 1
    const auto ins_info = InstanceInfoFactory();
    ins_info->set_instance_id("test_instance_id_2");
    instance_infos.emplace_back(ins_info);

    dummy_meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 1024); // x2 isntances

    {
        // instance 0 block byte size = 1024, key count = 32, max key count = 0
        // instance 1 block byte size = 1024, key count = 32, max key count = 0
        // (double)((32 + 32) / (0 + 0)) = inf > 0.8
        // should trigger reclaiming when group_used_key_count > 0

        key_count = 32;
        max_key_count = 0;

        const auto &ins_group = instance_groups.at(0);
        cache_reclaimer_->job_state_flag_ = true;
        auto wle = cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                                         ins_group->name(),
                                                         ins_group->quota(),
                                                         ins_group->cache_config()->reclaim_strategy(),
                                                         instance_infos);
        ASSERT_TRUE(CacheReclaimer::IsTriggerReclaiming(wle));
        ASSERT_TRUE(wle->CheckGroupWaterLevelExceed());
        ASSERT_FALSE(wle->CheckStorageTypeWaterLevelExceed());
        ASSERT_TRUE(wle->GetGeneralWaterLevelExceed());
        ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_UNKNOWN));
        ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS));
        ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE));
        ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL));
        ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_NFS));
        ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS));
    }

    {
        // instance 0 block byte size = 1024, key count = 0, max key count = 0
        // instance 1 block byte size = 1024, key count = 0, max key count = 0
        // (double)((0 + 0) / (0 + 0))
        // should *not* trigger reclaiming when group_used_key_count = 0

        key_count = 0;
        max_key_count = 0;

        const auto &ins_group = instance_groups.at(0);
        cache_reclaimer_->job_state_flag_ = true;
        auto wle = cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                                         ins_group->name(),
                                                         ins_group->quota(),
                                                         ins_group->cache_config()->reclaim_strategy(),
                                                         instance_infos);
        ASSERT_FALSE(CacheReclaimer::IsTriggerReclaiming(wle));
    }

    {
        // instance 0 block byte size = 1024, key count = 32, max key count = 32
        // instance 1 block byte size = 1024, key count = 32, max key count = 32
        // group quota capacity set to zero
        // should trigger reclaiming when group_used_byte_size > 0

        key_count = 32;
        max_key_count = 32;

        const auto ins_group = InstanceGroupFactory();
        ins_group->quota_.set_capacity(0);
        cache_reclaimer_->job_state_flag_ = true;
        auto wle = cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                                         ins_group->name(),
                                                         ins_group->quota(),
                                                         ins_group->cache_config()->reclaim_strategy(),
                                                         instance_infos);
        ASSERT_TRUE(CacheReclaimer::IsTriggerReclaiming(wle));
        ASSERT_TRUE(wle->CheckGroupWaterLevelExceed());
        ASSERT_FALSE(wle->CheckStorageTypeWaterLevelExceed());
        ASSERT_TRUE(wle->GetGeneralWaterLevelExceed());
        ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_UNKNOWN));
        ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS));
        ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE));
        ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL));
        ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_NFS));
        ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS));
    }

    {
        // instance 0 storage usage = 1024, key count = 0, max key count = 32
        // instance 1 storage usage = 1024, key count = 0, max key count = 32
        // group quota capacity set to zero
        // Byte and key-count water levels are independent, so positive official
        // storage usage still triggers reclaiming when the key count is zero.

        key_count = 0;
        max_key_count = 32;

        const auto ins_group = InstanceGroupFactory();
        ins_group->quota_.set_capacity(0);
        cache_reclaimer_->job_state_flag_ = true;
        auto wle = cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                                         ins_group->name(),
                                                         ins_group->quota(),
                                                         ins_group->cache_config()->reclaim_strategy(),
                                                         instance_infos);
        ASSERT_TRUE(CacheReclaimer::IsTriggerReclaiming(wle));
        ASSERT_TRUE(wle->GetGeneralWaterLevelExceed());
    }

    {
        // instance 0 block byte size = 1024, key count = 32, max key count = 32
        // instance 1 block byte size = 1024, key count = 32, max key count = 32
        // group quota capacity set to -1
        // should trigger reclaiming when group_used_byte_size > 0

        key_count = 32;
        max_key_count = 32;

        const auto ins_group = InstanceGroupFactory();
        ins_group->quota_.set_capacity(-1);
        cache_reclaimer_->job_state_flag_ = true;
        auto wle = cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                                         ins_group->name(),
                                                         ins_group->quota(),
                                                         ins_group->cache_config()->reclaim_strategy(),
                                                         instance_infos);
        ASSERT_TRUE(CacheReclaimer::IsTriggerReclaiming(wle));
        ASSERT_TRUE(wle->CheckGroupWaterLevelExceed());
        ASSERT_FALSE(wle->CheckStorageTypeWaterLevelExceed());
        ASSERT_TRUE(wle->GetGeneralWaterLevelExceed());
        ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_UNKNOWN));
        ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS));
        ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE));
        ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL));
        ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_NFS));
        ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS));
    }

    {
        // instance 0 storage usage = 1024, key count = 0, max key count = 32
        // instance 1 storage usage = 1024, key count = 0, max key count = 32
        // group quota capacity set to -1
        // Unlimited group bytes leave the independent key and type limits active.

        key_count = 0;
        max_key_count = 32;

        const auto ins_group = InstanceGroupFactory();
        ins_group->quota_.set_capacity(-1);
        cache_reclaimer_->job_state_flag_ = true;
        auto wle = cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                                         ins_group->name(),
                                                         ins_group->quota(),
                                                         ins_group->cache_config()->reclaim_strategy(),
                                                         instance_infos);
        ASSERT_FALSE(CacheReclaimer::IsTriggerReclaiming(wle));
        ASSERT_FALSE(wle->GetGeneralWaterLevelExceed());
    }
}

TEST_F(CacheReclaimerTest, TestTriggerReclaiming17) {
    key_count = 2;

    // use instance 0 from setup()

    // construct instance 1
    const auto ins_info = InstanceInfoFactory();
    ins_info->set_instance_id("test_instance_id_2");
    instance_infos.emplace_back(ins_info);

    dummy_meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 1024);      // x2 instances
    dummy_meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE, 1024); // x2 instances

    {
        // instance 0 block byte size = 1024, key count = 2
        // instance 1 block byte size = 1024, key count = 2
        // (1024 * 2 + 1024 * 2 + 512 * 2) / 10240 < 0.9, total waterlevel not exceed
        // (512 + 512) / 1024 > 0.9, waterlevel exceed

        dummy_meta_indexer->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS, 0);
        dummy_meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS, 512); // x2 instances

        const auto ins_group = InstanceGroupFactory();
        ins_group->quota_.set_capacity(10240);
        QuotaConfig qc(1024, DataStorageType::DATA_STORAGE_TYPE_HF3FS);
        ins_group->quota_.set_quota_config({qc});
        ins_group->cache_config_->reclaim_strategy_->trigger_strategy_.set_used_percentage(0.9);
        cache_reclaimer_->job_state_flag_ = true;
        auto wle = cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                                         ins_group->name(),
                                                         ins_group->quota(),
                                                         ins_group->cache_config()->reclaim_strategy(),
                                                         instance_infos);
        ASSERT_TRUE(CacheReclaimer::IsTriggerReclaiming(wle));
        ASSERT_TRUE(wle->CheckGroupWaterLevelExceed());
        ASSERT_TRUE(wle->CheckStorageTypeWaterLevelExceed());
        ASSERT_FALSE(wle->GetGeneralWaterLevelExceed());
        ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_UNKNOWN));
        ASSERT_TRUE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS));
        ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE));
        ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL));
        ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_NFS));
        ASSERT_TRUE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS));
    }

    {
        // instance 0 block byte size = 1024, key count = 2
        // instance 1 block byte size = 1024, key count = 2
        // (1024 * 2 + 1024 * 2 + 128 * 2) / 10240 < 0.9, total waterlevel not exceed
        // (128 + 128) / 1024 < 0.9, waterlevel not exceed

        dummy_meta_indexer->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS, 0);
        dummy_meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS, 128); // x2 instances

        const auto ins_group = InstanceGroupFactory();
        ins_group->quota_.set_capacity(10240);
        QuotaConfig qc(1024, DataStorageType::DATA_STORAGE_TYPE_HF3FS);
        ins_group->quota_.set_quota_config({qc});
        ins_group->cache_config_->reclaim_strategy_->trigger_strategy_.set_used_percentage(0.9);
        cache_reclaimer_->job_state_flag_ = true;
        auto wle = cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                                         ins_group->name(),
                                                         ins_group->quota(),
                                                         ins_group->cache_config()->reclaim_strategy(),
                                                         instance_infos);
        ASSERT_FALSE(CacheReclaimer::IsTriggerReclaiming(wle));
    }

    {
        // instance 0 block byte size = 1024, key count = 2
        // instance 1 block byte size = 1024, key count = 2
        // instance 2 block byte size = 1024, key count = 2
        // (1024 * 2 + 1024 * 2 + 512 * 2) / 5120 > 0.9, total waterlevel exceed
        // (512 + 512) / 1024 > 0.9, waterlevel exceed

        // construct another instance
        const auto ins_info3 = InstanceInfoFactory();
        ins_info3->set_instance_id("test_instance_id_3");
        instance_infos.emplace_back(ins_info3);

        dummy_meta_indexer->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS, 0);
        dummy_meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS, 512); // x2 instances

        const auto ins_group = InstanceGroupFactory();
        ins_group->quota_.set_capacity(5120);
        QuotaConfig qc(1024, DataStorageType::DATA_STORAGE_TYPE_HF3FS);
        ins_group->quota_.set_quota_config({qc});
        ins_group->cache_config_->reclaim_strategy_->trigger_strategy_.set_used_percentage(0.9);
        cache_reclaimer_->job_state_flag_ = true;
        auto wle = cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                                         ins_group->name(),
                                                         ins_group->quota(),
                                                         ins_group->cache_config()->reclaim_strategy(),
                                                         instance_infos);
        ASSERT_TRUE(CacheReclaimer::IsTriggerReclaiming(wle));
        ASSERT_TRUE(wle->CheckGroupWaterLevelExceed());
        ASSERT_TRUE(wle->CheckStorageTypeWaterLevelExceed());
        ASSERT_TRUE(wle->GetGeneralWaterLevelExceed());
        ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_UNKNOWN));
        ASSERT_TRUE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS));
        ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE));
        ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL));
        ASSERT_FALSE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_NFS));
        ASSERT_TRUE(wle->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS));
    }
}

TEST_F(CacheReclaimerTest, TestEventReportUsageDoesNotTriggerByteWaterLevel) {
    dummy_meta_indexer->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, 90);
    dummy_meta_indexer->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, 90);

    const auto instance_group = InstanceGroupFactory();
    instance_group->quota_.set_capacity(100);
    instance_group->quota_.set_quota_config({
        QuotaConfig(100, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5),
        QuotaConfig(100, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2),
    });
    instance_group->cache_config_->reclaim_strategy_->trigger_strategy_.set_used_percentage(0.8);
    key_count = 0;
    max_key_count = 100;

    cache_reclaimer_->job_state_flag_ = true;
    const auto water_level = cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                                                   instance_group->name(),
                                                                   instance_group->quota(),
                                                                   instance_group->cache_config()->reclaim_strategy(),
                                                                   instance_infos);
    ASSERT_NE(nullptr, water_level);
    EXPECT_FALSE(water_level->GetGroupBytesWaterLevelExceed());
    EXPECT_FALSE(water_level->GetGeneralWaterLevelExceed());
    EXPECT_FALSE(water_level->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5));
    EXPECT_FALSE(water_level->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2));
}

TEST_F(CacheReclaimerTest, TestEventReportUsageDoesNotInflateMixedGroupByteWaterLevel) {
    dummy_meta_indexer->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, 40);
    dummy_meta_indexer->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, 40);

    const auto instance_group = InstanceGroupFactory();
    instance_group->quota_.set_capacity(100);
    instance_group->cache_config_->reclaim_strategy_->trigger_strategy_.set_used_percentage(0.8);
    key_count = 0;
    max_key_count = 100;
    cache_reclaimer_->job_state_flag_ = true;

    auto water_level = cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                                             instance_group->name(),
                                                             instance_group->quota(),
                                                             instance_group->cache_config()->reclaim_strategy(),
                                                             instance_infos);
    ASSERT_NE(nullptr, water_level);
    EXPECT_FALSE(water_level->GetGroupBytesWaterLevelExceed());
    EXPECT_FALSE(CacheReclaimer::IsTriggerReclaiming(water_level));

    dummy_meta_indexer->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, 80);
    water_level = cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                                        instance_group->name(),
                                                        instance_group->quota(),
                                                        instance_group->cache_config()->reclaim_strategy(),
                                                        instance_infos);
    ASSERT_NE(nullptr, water_level);
    EXPECT_TRUE(water_level->GetGroupBytesWaterLevelExceed());
    EXPECT_TRUE(CacheReclaimer::IsTriggerReclaiming(water_level));
}

TEST_F(CacheReclaimerTest, TestTairMempoolDramAndSsdUseIndependentTypeWaterLevels) {
    dummy_meta_indexer->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, 90);
    dummy_meta_indexer->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD, 10);

    const auto instance_group = InstanceGroupFactory();
    instance_group->quota_.set_capacity(1000);
    instance_group->quota_.set_quota_config({
        QuotaConfig(100, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL),
        QuotaConfig(100, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD),
    });
    instance_group->cache_config_->reclaim_strategy_->trigger_strategy_.set_used_percentage(0.8);
    key_count = 0;
    max_key_count = 100;

    cache_reclaimer_->job_state_flag_ = true;
    const auto water_level = cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                                                   instance_group->name(),
                                                                   instance_group->quota(),
                                                                   instance_group->cache_config()->reclaim_strategy(),
                                                                   instance_infos);
    ASSERT_NE(nullptr, water_level);
    EXPECT_FALSE(water_level->GetGeneralWaterLevelExceed());
    EXPECT_TRUE(water_level->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL));
    EXPECT_FALSE(water_level->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD));
}

TEST_F(CacheReclaimerTest, UnlimitedBytesStillEnforcesTypeAndKeyWaterLevels) {
    dummy_meta_indexer->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, 2000);
    dummy_meta_indexer->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD, 10);
    const auto group = InstanceGroupFactory();
    group->quota_.set_capacity(-1);
    group->quota_.set_quota_config({QuotaConfig(100, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL),
                                    QuotaConfig(100, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD)});
    key_count = 0;
    max_key_count = 100;
    cache_reclaimer_->job_state_flag_ = true;
    auto water = cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                                       group->name(),
                                                       cache_reclaimer_->GetReclaimQuota(*group),
                                                       group->cache_config()->reclaim_strategy(),
                                                       instance_infos);
    ASSERT_NE(nullptr, water);
    EXPECT_FALSE(water->GetGroupBytesWaterLevelExceed());
    EXPECT_FALSE(water->GetGroupKeysWaterLevelExceed());
    EXPECT_TRUE(water->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL));
    EXPECT_FALSE(water->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD));
    key_count = 100;
    water = cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                                  group->name(),
                                                  cache_reclaimer_->GetReclaimQuota(*group),
                                                  group->cache_config()->reclaim_strategy(),
                                                  instance_infos);
    EXPECT_TRUE(water->GetGroupKeysWaterLevelExceed());
    EXPECT_FALSE(water->GetGroupBytesWaterLevelExceed());
}

TEST_F(CacheReclaimerTest, UnknownAutoQuotaSkipsEvictionAndLastKnownQuotaEnforcesIt) {
    const auto type = DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL;
    dummy_meta_indexer->SetStorageUsageByType(type, 2000);
    auto group = InstanceGroupFactory();
    group->set_storage_candidates({"dram"});
    QuotaConfig automatic(0, type);
    automatic.set_mode("auto");
    automatic.set_ratio(1.0);
    group->set_quota(InstanceGroupQuota(-1, {automatic}));
    rm_->instance_group_configs_[group->name()] = group;
    rm_->data_storage_manager_ = dsm_;
    auto dram_backend = std::make_shared<TypedTestBackend>(mr_, type);
    dsm_->storage_map_["dram"] = dram_backend;
    key_count = 0;
    max_key_count = 100;
    cache_reclaimer_->job_state_flag_ = true;
    auto check = [&]() {
        return cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                                     group->name(),
                                                     cache_reclaimer_->GetReclaimQuota(*group),
                                                     group->cache_config()->reclaim_strategy(),
                                                     instance_infos);
    };
    auto water = check();
    ASSERT_NE(nullptr, water);
    EXPECT_FALSE(CacheReclaimer::IsTriggerReclaiming(water));
    dram_backend->snapshot = {100, 1000, EC_ERROR};
    water = check();
    EXPECT_TRUE(water->GetWaterLevelExceedByType(type));
    dram_backend->snapshot = {100, 1001, EC_OK};
    water = check();
    EXPECT_TRUE(water->GetWaterLevelExceedByType(type));
    EXPECT_FALSE(water->GetGroupBytesWaterLevelExceed());
    dram_backend->snapshot.capacity = 0;
    water = check();
    EXPECT_TRUE(water->GetWaterLevelExceedByType(type));
}

TEST_F(CacheReclaimerTest, TestInsufficientSampledKeys) {
    sample_reclaim_keys = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    get_out_properties = {
        {
            {PROPERTY_LRU_TIME, "0"},
        },
        {
            {PROPERTY_LRU_TIME, "1"},
        },
        {
            {PROPERTY_LRU_TIME, "2"},
        },
        {
            {PROPERTY_LRU_TIME, "3"},
        },
        {
            {PROPERTY_LRU_TIME, "4"},
        },
        {
            {PROPERTY_LRU_TIME, "5"},
        },
        {
            {PROPERTY_LRU_TIME, "6"},
        },
        {
            {PROPERTY_LRU_TIME, "7"},
        },
        {
            {PROPERTY_LRU_TIME, "8"},
        },
        {
            {PROPERTY_LRU_TIME, "9"},
        },
    };

    // update the trigger strategy to trigger the reclaiming
    // so that the reclaiming method shall be entered
    dummy_meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 4096);

    // use instance 0 from setup()
    // construct instance 1
    const auto ins_info = InstanceInfoFactory();
    ins_info->set_instance_id("test_instance_id_2");
    instance_infos.emplace_back(ins_info);

    instance_groups.clear();
    const auto ins_group = InstanceGroupFactory();
    ins_group->quota_.set_capacity(2048);
    instance_groups.emplace_back(ins_group);

    // Fair mode normalizes sampling_size from 10 to batching_size 100.
    // Use 11-key sampling tasks so the stub returns only the 10 available
    // keys for each full task, exercising the insufficient-sample path.
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), sample_reclaim_keys.size()));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 100));
    cache_reclaimer_->sampling_size_per_task_.store(11);
    batch_get_loc_out_maps = MakeServingLocationMaps(sample_reclaim_keys.size());
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());

    // main thread sleeps for 10ms to ensure the worker thread do
    // reclaiming at least once (not 100% but should have reasonable
    // high probability)
    ASSERT_TRUE(WaitUntilSubmittedDelRequests());
    ASSERT_TRUE(cache_reclaimer_->IsRunning()); // the worker thread should still be running

    cache_reclaimer_->Stop();
    // all blocks should be submitted when sampled keys are insufficient
    const auto requests = SubmittedDelRequestsSnapshot();
    ASSERT_FALSE(requests.empty());
    const auto &req = requests.back();
    ASSERT_EQ(10, req.block_keys.size());
    for (std::int64_t i = 0; i != 10; ++i) {
        ASSERT_TRUE(VecContains(req.block_keys, i));
    }
    ASSERT_EQ(req.block_keys.size(), req.location_ids.size());
}

TEST_F(CacheReclaimerTest, TestReclaimByLRU00) {
    sample_reclaim_keys = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    get_out_properties = {
        {
            {PROPERTY_LRU_TIME, "0"},
        },
        {
            {PROPERTY_LRU_TIME, "1"},
        },
        {
            {PROPERTY_LRU_TIME, "2"},
        },
        {
            {PROPERTY_LRU_TIME, "3"},
        },
        {
            {PROPERTY_LRU_TIME, "4"},
        },
        {
            {PROPERTY_LRU_TIME, "5"},
        },
        {
            {PROPERTY_LRU_TIME, "6"},
        },
        {
            {PROPERTY_LRU_TIME, "7"},
        },
        {
            {PROPERTY_LRU_TIME, "8"},
        },
        {
            {PROPERTY_LRU_TIME, "9"},
        },
    };

    // update the trigger strategy to trigger the reclaiming
    // so that the reclaiming method shall be entered
    dummy_meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 4096);

    // use instance 0 from setup()
    // construct instance 1
    const auto ins_info = InstanceInfoFactory();
    ins_info->set_instance_id("test_instance_id_2");
    instance_infos.emplace_back(ins_info);

    instance_groups.clear();
    const auto ins_group = InstanceGroupFactory();
    ins_group->quota_.set_capacity(2048);
    instance_groups.emplace_back(ins_group);

    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), sample_reclaim_keys.size()));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 2));
    batch_get_loc_out_maps = MakeServingLocationMaps(cache_reclaimer_->GetBatchingSize(request_context_.get()));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());

    ASSERT_TRUE(WaitUntilSubmittedDelRequests());
    ASSERT_TRUE(cache_reclaimer_->IsRunning()); // the worker thread should still be running

    cache_reclaimer_->Stop();

    const auto requests = SubmittedDelRequestsSnapshot();
    ASSERT_FALSE(requests.empty());
    const auto &req = requests.back();
    ASSERT_EQ(2, req.block_keys.size());
    ASSERT_TRUE(VecContains(req.block_keys, 0));
    ASSERT_TRUE(VecContains(req.block_keys, 1));
}

TEST_F(CacheReclaimerTest, TestReclaimByLRU01) {
    sample_reclaim_keys = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    get_out_properties = {
        {
            {PROPERTY_LRU_TIME, "9"}, // block key id -> 0
        },
        {
            {PROPERTY_LRU_TIME, "2"}, // block key id -> 1
        },
        {
            {PROPERTY_LRU_TIME, "128"}, // block key id -> 2
        },
        {
            {PROPERTY_LRU_TIME, "31"}, // block key id -> 3
        },
        {
            {PROPERTY_LRU_TIME, "6"}, // block key id -> 4
        },
        {
            {PROPERTY_LRU_TIME, "4"}, // block key id -> 5
        },
        {
            {PROPERTY_LRU_TIME, "5"}, // block key id -> 6
        },
        {
            {PROPERTY_LRU_TIME, "8"}, // block key id -> 7
        },
        {
            {PROPERTY_LRU_TIME, "100"}, // block key id -> 8
        },
        {
            {PROPERTY_LRU_TIME, "8"}, // block key id -> 9
        },
    };

    // update the trigger strategy to trigger the reclaiming
    // so that the reclaiming method shall be entered
    dummy_meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 4096);

    // use instance 0 from setup()
    // construct instance 1
    const auto ins_info = InstanceInfoFactory();
    ins_info->set_instance_id("test_instance_id_2");
    instance_infos.emplace_back(ins_info);

    instance_groups.clear();
    const auto ins_group = InstanceGroupFactory();
    ins_group->quota_.set_capacity(2048);
    instance_groups.emplace_back(ins_group);

    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), sample_reclaim_keys.size()));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 3));
    batch_get_loc_out_maps = MakeServingLocationMaps(cache_reclaimer_->GetBatchingSize(request_context_.get()));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());

    ASSERT_TRUE(WaitUntilSubmittedDelRequests());
    ASSERT_TRUE(cache_reclaimer_->IsRunning()); // the worker thread should still be running

    cache_reclaimer_->Stop();

    const auto requests = SubmittedDelRequestsSnapshot();
    ASSERT_FALSE(requests.empty());
    const auto &req = requests.back();
    ASSERT_EQ(3, req.block_keys.size());
    // the 3 keys with minimal time point should be included
    ASSERT_TRUE(VecContains(req.block_keys, 1)); // time point -> 2
    ASSERT_TRUE(VecContains(req.block_keys, 5)); // time point -> 4
    ASSERT_TRUE(VecContains(req.block_keys, 6)); // time point -> 5
}

TEST_F(CacheReclaimerTest, TestReclaimByLRU02) {
    sample_reclaim_keys = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    get_out_properties = {
        {
            {PROPERTY_LRU_TIME, "9"}, // block key id -> 0
        },
        {
            {PROPERTY_LRU_TIME, "8"}, // block key id -> 1
        },
        {
            {PROPERTY_LRU_TIME, "128"}, // block key id -> 2
        },
        {
            {PROPERTY_LRU_TIME, "31"}, // block key id -> 3
        },
        {
            {PROPERTY_LRU_TIME, "6"}, // block key id -> 4
        },
        {
            {PROPERTY_LRU_TIME, "4"}, // block key id -> 5
        },
        {
            {PROPERTY_LRU_TIME, "5"}, // block key id -> 6
        },
        {
            {PROPERTY_LRU_TIME, "8"}, // block key id -> 7
        },
        {
            {PROPERTY_LRU_TIME, "100"}, // block key id -> 8
        },
        {
            {PROPERTY_LRU_TIME, "2"}, // block key id -> 9
        },
    };

    // update the trigger strategy to trigger the reclaiming
    // so that the reclaiming method shall be entered
    dummy_meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 4096);

    // use instance 0 from setup()
    // construct instance 1
    const auto ins_info = InstanceInfoFactory();
    ins_info->set_instance_id("test_instance_id_2");
    instance_infos.emplace_back(ins_info);

    instance_groups.clear();
    const auto ins_group = InstanceGroupFactory();
    ins_group->quota_.set_capacity(2048);
    instance_groups.emplace_back(ins_group);

    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), sample_reclaim_keys.size()));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 3));
    batch_get_loc_out_maps = MakeServingLocationMaps(cache_reclaimer_->GetBatchingSize(request_context_.get()));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());

    ASSERT_TRUE(WaitUntilSubmittedDelRequests());
    ASSERT_TRUE(cache_reclaimer_->IsRunning()); // the worker thread should still be running

    cache_reclaimer_->Stop();

    const auto requests = SubmittedDelRequestsSnapshot();
    ASSERT_FALSE(requests.empty());
    const auto &req = requests.back();
    ASSERT_EQ(3, req.block_keys.size());
    // the 3 keys with minimal time point should be included
    ASSERT_TRUE(VecContains(req.block_keys, 9)); // time point -> 2
    ASSERT_TRUE(VecContains(req.block_keys, 5)); // time point -> 4
    ASSERT_TRUE(VecContains(req.block_keys, 6)); // time point -> 5
}

TEST_F(CacheReclaimerTest, TestReclaimByLRU03) {
    sample_reclaim_keys = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    get_out_properties = {
        {
            {PROPERTY_LRU_TIME, "2"}, // block key id -> 0
        },
        {
            {PROPERTY_LRU_TIME, "8"}, // block key id -> 1
        },
        {
            {PROPERTY_LRU_TIME, "128"}, // block key id -> 2
        },
        {
            {PROPERTY_LRU_TIME, "31"}, // block key id -> 3
        },
        {
            {PROPERTY_LRU_TIME, "6"}, // block key id -> 4
        },
        {
            {PROPERTY_LRU_TIME, "4"}, // block key id -> 5
        },
        {
            {PROPERTY_LRU_TIME, "5"}, // block key id -> 6
        },
        {
            {PROPERTY_LRU_TIME, "8"}, // block key id -> 7
        },
        {
            {PROPERTY_LRU_TIME, "100"}, // block key id -> 8
        },
        {
            {PROPERTY_LRU_TIME, "9"}, // block key id -> 9
        },
    };

    // update the trigger strategy to trigger the reclaiming
    // so that the reclaiming method shall be entered
    dummy_meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 4096);

    // use instance 0 from setup()
    // construct instance 1
    const auto ins_info = InstanceInfoFactory();
    ins_info->set_instance_id("test_instance_id_2");
    instance_infos.emplace_back(ins_info);

    instance_groups.clear();
    const auto ins_group = InstanceGroupFactory();
    ins_group->quota_.set_capacity(2048);
    instance_groups.emplace_back(ins_group);

    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), sample_reclaim_keys.size()));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 0));
    batch_get_loc_out_maps = std::vector<CacheLocationMap>(sample_reclaim_keys.size(), CacheLocationMap{});
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());

    std::this_thread::sleep_for(std::chrono::milliseconds(16));
    ASSERT_TRUE(cache_reclaimer_->IsRunning()); // the worker thread should still be running

    cache_reclaimer_->Stop();

    ASSERT_TRUE(HasNoSubmittedDelRequests());
}

TEST_F(CacheReclaimerTest, TestReclaimByLRU04) {
    sample_reclaim_keys = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    get_out_properties = {
        {
            {PROPERTY_LRU_TIME, "9"}, // block key id -> 0
        },
        {
            {PROPERTY_LRU_TIME, "8"}, // block key id -> 1
        },
        {
            {PROPERTY_LRU_TIME, "128"}, // block key id -> 2
        },
        {
            {PROPERTY_LRU_TIME, "31"}, // block key id -> 3
        },
        {
            {PROPERTY_LRU_TIME, "6"}, // block key id -> 4
        },
        {
            {PROPERTY_LRU_TIME, "4"}, // block key id -> 5
        },
        {
            {PROPERTY_LRU_TIME, "5"}, // block key id -> 6
        },
        {
            {PROPERTY_LRU_TIME, "8"}, // block key id -> 7
        },
        {
            {PROPERTY_LRU_TIME, "100"}, // block key id -> 8
        },
        {
            {PROPERTY_LRU_TIME, "2"}, // block key id -> 9
        },
    };

    // update the trigger strategy to trigger the reclaiming
    // so that the reclaiming method shall be entered
    dummy_meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 4096);

    // use instance 0 from setup()
    // construct instance 1
    const auto ins_info = InstanceInfoFactory();
    ins_info->set_instance_id("test_instance_id_2");
    instance_infos.emplace_back(ins_info);

    instance_groups.clear();
    const auto ins_group = InstanceGroupFactory();
    ins_group->quota_.set_capacity(2048);
    instance_groups.emplace_back(ins_group);

    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), sample_reclaim_keys.size()));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 1));
    batch_get_loc_out_maps = MakeServingLocationMaps(cache_reclaimer_->GetBatchingSize(request_context_.get()));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());

    ASSERT_TRUE(WaitUntilSubmittedDelRequests());
    ASSERT_TRUE(cache_reclaimer_->IsRunning()); // the worker thread should still be running

    cache_reclaimer_->Stop();

    const auto requests = SubmittedDelRequestsSnapshot();
    ASSERT_FALSE(requests.empty());
    const auto &req = requests.back();
    ASSERT_EQ(1, req.block_keys.size());
    // the 1 keys with minimal time point should be included
    ASSERT_TRUE(VecContains(req.block_keys, 9)); // time point -> 2
}

TEST_F(CacheReclaimerTest, TestCandidateTimestampFailureDegradesToZeroWithoutGetPropertiesCall) {
    sample_reclaim_keys = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    get_result = ErrorCode::EC_ERROR;
    cache_reclaimer_->sampling_size_.store(sample_reclaim_keys.size());
    cache_reclaimer_->sampling_size_per_task_.store(sample_reclaim_keys.size());

    ReclaimCandidateVector candidates;
    ASSERT_TRUE(cache_reclaimer_->DoKeySampling(request_context_, instance_infos.front(), candidates));
    ASSERT_EQ(sample_reclaim_keys.size(), candidates.size());
    for (size_t i = 0; i < candidates.size(); ++i) {
        EXPECT_EQ(sample_reclaim_keys[i], candidates[i].key);
        EXPECT_EQ(0, candidates[i].last_access_time_us);
    }
    EXPECT_EQ(0, mi_getprop_call_count.load());
}

TEST_F(CacheReclaimerTest, TestMetaIndexerSampleReclaimCandidatesFailure) {
    // configure the SampleReclaimCandidates stub to return an error
    sample_reclaim_result = ErrorCode::EC_ERROR;

    // update the trigger strategy to trigger the reclaiming

    // use instance 0 from setup()
    // construct instance 1
    const auto ins_info = InstanceInfoFactory();
    ins_info->set_instance_id("test_instance_id_2");
    instance_infos.emplace_back(ins_info);

    instance_groups.clear();
    const auto ins_group = InstanceGroupFactory();
    ins_group->quota_.set_capacity(2048);
    instance_groups.emplace_back(ins_group);

    batch_get_loc_out_maps = std::vector<CacheLocationMap>(sample_reclaim_keys.size(), CacheLocationMap{});
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());

    std::this_thread::sleep_for(std::chrono::milliseconds(16));
    ASSERT_TRUE(cache_reclaimer_->IsRunning()); // the worker thread should still be running

    cache_reclaimer_->Stop();

    // no deletion requests should be submitted when SampleReclaim fails
    ASSERT_TRUE(HasNoSubmittedDelRequests());
}

TEST_F(CacheReclaimerTest, TestMetaIndexerSampleKeys00) {
    // test case that sampled keys size and properties size not match
    sample_reclaim_keys = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}; // size is 10
    get_out_properties = {
        {
            {PROPERTY_LRU_TIME, "9"}, // size is 1
        },
    };

    // update the trigger strategy to trigger the reclaiming

    // use instance 0 from setup()
    // construct instance 1
    const auto ins_info = InstanceInfoFactory();
    ins_info->set_instance_id("test_instance_id_2");
    instance_infos.emplace_back(ins_info);

    instance_groups.clear();
    const auto ins_group = InstanceGroupFactory();
    ins_group->quota_.set_capacity(2048);
    instance_groups.emplace_back(ins_group);

    batch_get_loc_out_maps = std::vector<CacheLocationMap>(sample_reclaim_keys.size(), CacheLocationMap{});
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());

    std::this_thread::sleep_for(std::chrono::milliseconds(16));
    ASSERT_TRUE(cache_reclaimer_->IsRunning()); // the worker thread should still be running

    cache_reclaimer_->Stop();

    // no deletion requests should be submitted
    ASSERT_TRUE(HasNoSubmittedDelRequests());
}

TEST_F(CacheReclaimerTest, TestMetaIndexerSampleKeys01) {
    // test case that properties size match but has wrong field
    sample_reclaim_keys = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}; // size is 10
    get_out_properties = {
        {
            {PROPERTY_HIT_COUNT, "0"}, // wrong field
        },
        {
            {PROPERTY_LRU_TIME, "1"},
        },
        {
            {PROPERTY_LRU_TIME, "2"},
        },
        {
            {PROPERTY_LRU_TIME, "3"},
        },
        {
            {PROPERTY_LRU_TIME, "4"},
        },
        {
            {PROPERTY_LRU_TIME, "5"},
        },
        {
            {PROPERTY_LRU_TIME, "6"},
        },
        {
            {PROPERTY_LRU_TIME, "7"},
        },
        {
            {PROPERTY_LRU_TIME, "8"},
        },
        {
            {PROPERTY_LRU_TIME, "9"},
        },
    };

    // update the trigger strategy to trigger the reclaiming

    // use instance 0 from setup()
    // construct instance 1
    const auto ins_info = InstanceInfoFactory();
    ins_info->set_instance_id("test_instance_id_2");
    instance_infos.emplace_back(ins_info);

    instance_groups.clear();
    const auto ins_group = InstanceGroupFactory();
    ins_group->quota_.set_capacity(2048);
    instance_groups.emplace_back(ins_group);

    batch_get_loc_out_maps = std::vector<CacheLocationMap>(sample_reclaim_keys.size(), CacheLocationMap{});
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());

    std::this_thread::sleep_for(std::chrono::milliseconds(16));
    ASSERT_TRUE(cache_reclaimer_->IsRunning()); // the worker thread should still be running

    cache_reclaimer_->Stop();

    // no deletion requests should be submitted
    ASSERT_TRUE(HasNoSubmittedDelRequests());
}

TEST_F(CacheReclaimerTest, TestSchedulePlanExecutorDelFailure) {
    // set up test data
    sample_reclaim_keys = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    get_out_properties = {
        {
            {PROPERTY_LRU_TIME, "0"},
        },
        {
            {PROPERTY_LRU_TIME, "1"},
        },
        {
            {PROPERTY_LRU_TIME, "2"},
        },
        {
            {PROPERTY_LRU_TIME, "3"},
        },
        {
            {PROPERTY_LRU_TIME, "4"},
        },
        {
            {PROPERTY_LRU_TIME, "5"},
        },
        {
            {PROPERTY_LRU_TIME, "6"},
        },
        {
            {PROPERTY_LRU_TIME, "7"},
        },
        {
            {PROPERTY_LRU_TIME, "8"},
        },
        {
            {PROPERTY_LRU_TIME, "9"},
        },
    };

    // configure the SchedulePlanExecutor stub to return an error
    del_result = {ErrorCode::EC_ERROR, "unknown"};

    // update the trigger strategy to trigger the reclaiming
    dummy_meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 4096);

    // use instance 0 from setup()
    // construct instance 1
    const auto ins_info = InstanceInfoFactory();
    ins_info->set_instance_id("test_instance_id_2");
    instance_infos.emplace_back(ins_info);

    instance_groups.clear();
    const auto ins_group = InstanceGroupFactory();
    ins_group->quota_.set_capacity(2048);
    instance_groups.emplace_back(ins_group);

    batch_get_loc_out_maps = MakeServingLocationMaps(cache_reclaimer_->GetBatchingSize(request_context_.get()));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());

    ASSERT_TRUE(WaitUntilSubmittedDelRequests());
    ASSERT_TRUE(cache_reclaimer_->IsRunning()); // the worker thread should still be running

    cache_reclaimer_->Stop();
}

TEST_F(CacheReclaimerTest, TestEmptyInstanceGroups) {
    // clear all instance groups
    instance_groups.clear();

    // the mocking sample keys are set but should never be accessed
    sample_reclaim_keys = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    get_out_properties = {
        {
            {PROPERTY_LRU_TIME, "0"},
        },
        {
            {PROPERTY_LRU_TIME, "1"},
        },
        {
            {PROPERTY_LRU_TIME, "2"},
        },
        {
            {PROPERTY_LRU_TIME, "3"},
        },
        {
            {PROPERTY_LRU_TIME, "4"},
        },
        {
            {PROPERTY_LRU_TIME, "5"},
        },
        {
            {PROPERTY_LRU_TIME, "6"},
        },
        {
            {PROPERTY_LRU_TIME, "7"},
        },
        {
            {PROPERTY_LRU_TIME, "8"},
        },
        {
            {PROPERTY_LRU_TIME, "9"},
        },
    };

    batch_get_loc_out_maps = std::vector<CacheLocationMap>(sample_reclaim_keys.size(), CacheLocationMap{});
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());

    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    ASSERT_TRUE(cache_reclaimer_->IsRunning()); // the worker thread should still be running

    cache_reclaimer_->Stop();

    // no deletion requests should be submitted when there are no instance groups
    ASSERT_TRUE(HasNoSubmittedDelRequests());
}

TEST_F(CacheReclaimerTest, TestEmptyInstanceInfos) {
    // clear all instance infos
    instance_infos.clear();

    // the mocking sample keys are set but should never be accessed
    sample_reclaim_keys = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    get_out_properties = {
        {
            {PROPERTY_LRU_TIME, "0"},
        },
        {
            {PROPERTY_LRU_TIME, "1"},
        },
        {
            {PROPERTY_LRU_TIME, "2"},
        },
        {
            {PROPERTY_LRU_TIME, "3"},
        },
        {
            {PROPERTY_LRU_TIME, "4"},
        },
        {
            {PROPERTY_LRU_TIME, "5"},
        },
        {
            {PROPERTY_LRU_TIME, "6"},
        },
        {
            {PROPERTY_LRU_TIME, "7"},
        },
        {
            {PROPERTY_LRU_TIME, "8"},
        },
        {
            {PROPERTY_LRU_TIME, "9"},
        },
    };

    // update the trigger strategy to trigger the reclaiming

    // use instance 0 from setup()
    // construct instance 1
    const auto ins_info = InstanceInfoFactory();
    ins_info->set_instance_id("test_instance_id_2");
    instance_infos.emplace_back(ins_info);

    instance_groups.clear();
    const auto ins_group = InstanceGroupFactory();
    ins_group->quota_.set_capacity(2048);
    instance_groups.emplace_back(ins_group);

    batch_get_loc_out_maps = std::vector<CacheLocationMap>(sample_reclaim_keys.size(), CacheLocationMap{});
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());

    std::this_thread::sleep_for(std::chrono::milliseconds(16));
    ASSERT_TRUE(cache_reclaimer_->IsRunning()); // the worker thread should still be running

    cache_reclaimer_->Stop();

    // no deletion requests should be submitted when there are no instance infos
    ASSERT_TRUE(HasNoSubmittedDelRequests());
}

TEST_F(CacheReclaimerTest, TestMultipleInstanceGroups) {
    dummy_meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 4096);

    // create multiple instance groups
    instance_groups.clear();

    // first instance group
    const auto ins_group1 = InstanceGroupFactory();
    ins_group1->set_name("test_group_1");
    ins_group1->quota_.set_capacity(512);
    instance_groups.emplace_back(ins_group1);

    // second instance group
    const auto ins_group2 = InstanceGroupFactory();
    ins_group2->set_name("test_group_2");
    ins_group2->quota_.set_capacity(512);
    instance_groups.emplace_back(ins_group2);

    // create instance infos for both groups
    instance_infos.clear();

    // instance info for first group
    const auto ins_info1 = InstanceInfoFactory();
    ins_info1->set_instance_id("test_instance_id_1");
    ins_info1->set_instance_group_name("test_group_1");
    instance_infos.emplace_back(ins_info1);

    // instance info for second group
    const auto ins_info2 = InstanceInfoFactory();
    ins_info2->set_instance_id("test_instance_id_2");
    ins_info2->set_instance_group_name("test_group_2");
    instance_infos.emplace_back(ins_info2);

    // set up test data
    sample_reclaim_keys = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    get_out_properties = {
        {
            {PROPERTY_LRU_TIME, "0"},
        },
        {
            {PROPERTY_LRU_TIME, "1"},
        },
        {
            {PROPERTY_LRU_TIME, "2"},
        },
        {
            {PROPERTY_LRU_TIME, "3"},
        },
        {
            {PROPERTY_LRU_TIME, "4"},
        },
        {
            {PROPERTY_LRU_TIME, "5"},
        },
        {
            {PROPERTY_LRU_TIME, "6"},
        },
        {
            {PROPERTY_LRU_TIME, "7"},
        },
        {
            {PROPERTY_LRU_TIME, "8"},
        },
        {
            {PROPERTY_LRU_TIME, "9"},
        },
    };

    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), sample_reclaim_keys.size()));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 5));
    batch_get_loc_out_maps = MakeServingLocationMaps(cache_reclaimer_->GetBatchingSize(request_context_.get()));
    cache_reclaimer_->SetSleepIntervalMs(request_context_.get(), 0);
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());

    ASSERT_TRUE(cache_reclaimer_->IsRunning()); // the worker thread should still be running
    ASSERT_TRUE(WaitUntil([this] {
        bool found_instance_1 = false;
        bool found_instance_2 = false;
        for (const auto &req : SubmittedDelRequestsSnapshot()) {
            found_instance_1 = found_instance_1 || req.instance_id == "test_instance_id_1";
            found_instance_2 = found_instance_2 || req.instance_id == "test_instance_id_2";
        }
        return found_instance_1 && found_instance_2;
    }));

    cache_reclaimer_->Stop();

    // deletion requests should be submitted for both instance groups
    const auto requests = SubmittedDelRequestsSnapshot();
    ASSERT_FALSE(requests.empty());

    // check that we have requests for both instances
    bool found_instance_1 = false;
    bool found_instance_2 = false;

    for (const auto &req : requests) {
        if (req.instance_id == "test_instance_id_1") {
            found_instance_1 = true;
        } else if (req.instance_id == "test_instance_id_2") {
            found_instance_2 = true;
        }
    }

    ASSERT_TRUE(found_instance_1);
    ASSERT_TRUE(found_instance_2);
}

TEST_F(CacheReclaimerTest, TestKeyCountEdgeCases) {
    sample_reclaim_keys = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    get_out_properties = {
        {
            {PROPERTY_LRU_TIME, "0"},
        },
        {
            {PROPERTY_LRU_TIME, "1"},
        },
        {
            {PROPERTY_LRU_TIME, "2"},
        },
        {
            {PROPERTY_LRU_TIME, "3"},
        },
        {
            {PROPERTY_LRU_TIME, "4"},
        },
        {
            {PROPERTY_LRU_TIME, "5"},
        },
        {
            {PROPERTY_LRU_TIME, "6"},
        },
        {
            {PROPERTY_LRU_TIME, "7"},
        },
        {
            {PROPERTY_LRU_TIME, "8"},
        },
        {
            {PROPERTY_LRU_TIME, "9"},
        },
    };

    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), sample_reclaim_keys.size()));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), sample_reclaim_keys.size()));

    // usage size not zero so key count is tested
    dummy_meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 4096);

    {
        // test with zero key count
        key_count = 0;
        max_key_count = 100;

        // update the trigger strategy to trigger the reclaiming based on percentage
        instance_groups.clear();
        const auto &ins_group = InstanceGroupFactory();
        ins_group->cache_config_->reclaim_strategy_->trigger_strategy_.set_used_percentage(0.01); // 1%
        instance_groups.emplace_back(ins_group);

        batch_get_loc_out_maps = MakeServingLocationMaps(sample_reclaim_keys.size());
        ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());

        std::this_thread::sleep_for(std::chrono::milliseconds(16));
        ASSERT_TRUE(cache_reclaimer_->IsRunning()); // the worker thread should still be running

        cache_reclaimer_->Stop();

        // with zero key count, the percentage usage would be 0%, so no reclaiming should happen
        ASSERT_TRUE(HasNoSubmittedDelRequests());
    }

    {
        // test with max key count equal to key count (100% usage)
        key_count = 100;
        max_key_count = 100;

        // update the trigger strategy to trigger at 90%
        instance_groups.clear();
        const auto &ins_group = InstanceGroupFactory();
        ins_group->cache_config_->reclaim_strategy_->trigger_strategy_.set_used_percentage(0.9); // 90%
        instance_groups.emplace_back(ins_group);

        // clear requests from previous test
        ClearSubmittedDelRequests();

        batch_get_loc_out_maps = MakeServingLocationMaps(sample_reclaim_keys.size());
        ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());

        ASSERT_TRUE(WaitUntilSubmittedDelRequests());
        ASSERT_TRUE(cache_reclaimer_->IsRunning()); // the worker thread should still be running

        cache_reclaimer_->Stop();

        // with 100% key usage and trigger at 90%, reclaiming should happen
        ASSERT_TRUE(HasSubmittedDelRequests());
    }

    {
        // test with zero max key count (divide by zero)
        key_count = 100;
        max_key_count = 0;

        // update the trigger strategy to trigger at 90%
        instance_groups.clear();
        const auto &ins_group = InstanceGroupFactory();
        ins_group->cache_config_->reclaim_strategy_->trigger_strategy_.set_used_percentage(0.9); // 90%
        instance_groups.emplace_back(ins_group);

        // clear requests from previous test
        ClearSubmittedDelRequests();

        batch_get_loc_out_maps = MakeServingLocationMaps(sample_reclaim_keys.size());
        ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());

        ASSERT_TRUE(WaitUntilSubmittedDelRequests());
        ASSERT_TRUE(cache_reclaimer_->IsRunning()); // the worker thread should still be running

        cache_reclaimer_->Stop();

        // group max key count is zero, reclaiming should happen
        ASSERT_TRUE(HasSubmittedDelRequests());
    }
}

TEST_F(CacheReclaimerTest, TestCronJobAdaptiveSleepInterval) {
    sample_reclaim_keys = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    get_out_properties = {
        {
            {PROPERTY_LRU_TIME, "0"},
        },
        {
            {PROPERTY_LRU_TIME, "1"},
        },
        {
            {PROPERTY_LRU_TIME, "2"},
        },
        {
            {PROPERTY_LRU_TIME, "3"},
        },
        {
            {PROPERTY_LRU_TIME, "4"},
        },
        {
            {PROPERTY_LRU_TIME, "5"},
        },
        {
            {PROPERTY_LRU_TIME, "6"},
        },
        {
            {PROPERTY_LRU_TIME, "7"},
        },
        {
            {PROPERTY_LRU_TIME, "8"},
        },
        {
            {PROPERTY_LRU_TIME, "9"},
        },
    };

    // update the trigger strategy to trigger the reclaiming
    // so that the reclaiming method shall be entered
    dummy_meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 4096);

    // use instance 0 from setup()
    // construct instance 1
    const auto ins_info = InstanceInfoFactory();
    ins_info->set_instance_id("test_instance_id_2");
    instance_infos.emplace_back(ins_info);

    instance_groups.clear();
    const auto ins_group = InstanceGroupFactory();
    ins_group->quota_.set_capacity(2048);
    instance_groups.emplace_back(ins_group);

    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), sample_reclaim_keys.size()));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 1));
    batch_get_loc_out_maps = MakeServingLocationMaps(cache_reclaimer_->GetBatchingSize(request_context_.get()));
    const auto initial_sleep_interval = std::chrono::milliseconds(100);
    cache_reclaimer_->SetSleepIntervalMs(request_context_.get(),
                                         static_cast<std::uint32_t>(initial_sleep_interval.count()));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());

    // The worker should first sleep for initial_sleep_interval, do one
    // reclaiming round, then reduce its sleep interval to 0 and immediately
    // enter following rounds. Use a two-phase wait so the test does not depend
    // on absolute scheduler timing, while still requiring the second round to
    // arrive before the original sleep interval would have elapsed again.
    ASSERT_TRUE(WaitUntilSubmittedDelRequests(initial_sleep_interval + std::chrono::milliseconds(1000)));
    ASSERT_TRUE(WaitUntil([this] { return ListInstanceGroupCallCount() > 1 && SubmittedDelRequestCount() > 1; },
                          initial_sleep_interval / 2));
    cache_reclaimer_->Stop(); // join the worker thread

    ASSERT_LT(1, ListInstanceGroupCallCount());
    ASSERT_LT(1, SubmittedDelRequestCount());
}

TEST_F(CacheReclaimerTest, TestCronJobAdaptiveSleepIntervalRecovery) {
    sample_reclaim_keys = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    get_out_properties = {
        {
            {PROPERTY_LRU_TIME, "0"},
        },
        {
            {PROPERTY_LRU_TIME, "1"},
        },
        {
            {PROPERTY_LRU_TIME, "2"},
        },
        {
            {PROPERTY_LRU_TIME, "3"},
        },
        {
            {PROPERTY_LRU_TIME, "4"},
        },
        {
            {PROPERTY_LRU_TIME, "5"},
        },
        {
            {PROPERTY_LRU_TIME, "6"},
        },
        {
            {PROPERTY_LRU_TIME, "7"},
        },
        {
            {PROPERTY_LRU_TIME, "8"},
        },
        {
            {PROPERTY_LRU_TIME, "9"},
        },
    };

    {
        // update the trigger strategy to trigger the reclaiming
        // so that the reclaiming method shall be entered
        dummy_meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 4096);

        // use instance 0 from setup()
        // construct instance 1
        const auto ins_info = InstanceInfoFactory();
        ins_info->set_instance_id("test_instance_id_2");
        instance_infos.emplace_back(ins_info);

        instance_groups.clear();
        const auto ins_group = InstanceGroupFactory();
        ins_group->quota_.set_capacity(2048);
        instance_groups.emplace_back(ins_group);
    }

    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), sample_reclaim_keys.size()));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 1));
    batch_get_loc_out_maps = MakeServingLocationMaps(cache_reclaimer_->GetBatchingSize(request_context_.get()));
    // Measure the interval between rounds without extra registry refreshes from idle drivers.
    cache_reclaimer_->group_lru_config_.cron_thread_count = 1;
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());

    ASSERT_TRUE(WaitUntilSubmittedDelRequests());
    {
        std::lock_guard<std::mutex> lock(list_ins_group_mut);
        instance_groups = {InstanceGroupFactory()};
        list_ins_group_call_counter = 0;
        list_ins_group_call_times.clear();
    }

    // Measure the worker's interval even if the test thread misses several rounds.
    EXPECT_TRUE(WaitUntil([this] { return ListInstanceGroupCallCount() >= 2; }));
    cache_reclaimer_->Stop();
    ASSERT_GE(list_ins_group_call_times.size(), 2u);
    EXPECT_GE(list_ins_group_call_times[1] - list_ins_group_call_times[0], std::chrono::milliseconds(10));
}

TEST_F(CacheReclaimerTest, TestGenTraceID) {
    int i = 32768;
    while (i-- != 0) {
        const auto trace_id = CacheReclaimer::GenTraceID();
        ASSERT_EQ(trace_id.size(), CacheReclaimer::kTraceIDPrefix.size() + 16);
    }
}

template <typename T>
std::size_t GetFwdListSize(const std::forward_list<T> &fwd_list) {
    std::size_t size = 0;
    for (auto it = fwd_list.cbegin(); it != fwd_list.cend(); ++it) {
        ++size;
    }
    return size;
}

TEST_F(CacheReclaimerTest, TestHandleDelRes00) {
    // test empty list
    cache_reclaimer_->delete_handlers_.clear();
    cache_reclaimer_->HandleDelRes();
}

TEST_F(CacheReclaimerTest, TestHandleDelRes01) {
    // test one handler only
    const auto promise = std::make_shared<std::promise<PlanExecuteResult>>();
    auto fut = promise->get_future();

    cache_reclaimer_->delete_handlers_.clear();
    const auto now = std::chrono::steady_clock::now();
    cache_reclaimer_->delete_handlers_.emplace_front(request_context_,
                                                     "test_instance",
                                                     "test_instance_group",
                                                     2,
                                                     3,
                                                     std::vector<CacheReclaimer::PendingBlockLocation>{},
                                                     CacheReclaimer::BytesByStorageType{},
                                                     CacheReclaimer::CountsByStorageType{},
                                                     0,
                                                     now,
                                                     now + std::chrono::hours(1),
                                                     std::move(fut));

    cache_reclaimer_->HandleDelRes();
    ASSERT_FALSE(cache_reclaimer_->delete_handlers_.empty());
    ASSERT_EQ(1, GetFwdListSize(cache_reclaimer_->delete_handlers_));

    promise->set_value(PlanExecuteResult{ErrorCode::EC_OK, "ok"});

    cache_reclaimer_->HandleDelRes();
    ASSERT_TRUE(cache_reclaimer_->delete_handlers_.empty());

    ASSERT_EQ(2, mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, block_del_count)).Get());
    ASSERT_EQ(3, mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, location_del_count)).Get());
}

TEST_F(CacheReclaimerTest, TestHandleDelRes02) {
    // test multiple handlers
    cache_reclaimer_->delete_handlers_.clear();
    std::vector<std::shared_ptr<std::promise<PlanExecuteResult>>> promises;
    for (int i = 0; i != 16; ++i) {
        const auto promise = std::make_shared<std::promise<PlanExecuteResult>>();
        promises.emplace_back(promise);

        auto fut = promise->get_future();
        const auto now = std::chrono::steady_clock::now();
        cache_reclaimer_->delete_handlers_.emplace_front(request_context_,
                                                         "test_instance" + std::to_string(i),
                                                         "test_instance_group" + std::to_string(i),
                                                         0,
                                                         0,
                                                         std::vector<CacheReclaimer::PendingBlockLocation>{},
                                                         CacheReclaimer::BytesByStorageType{},
                                                         CacheReclaimer::CountsByStorageType{},
                                                         0,
                                                         now,
                                                         now + std::chrono::hours(1),
                                                         std::move(fut));
    }

    cache_reclaimer_->HandleDelRes();
    ASSERT_FALSE(cache_reclaimer_->delete_handlers_.empty());
    ASSERT_EQ(16, GetFwdListSize(cache_reclaimer_->delete_handlers_));

    for (int i = 0; i != 4; ++i) {
        promises[i]->set_value(PlanExecuteResult{ErrorCode::EC_OK, "ok"});
    }

    for (int i = 6; i != 8; ++i) {
        promises[i]->set_value(PlanExecuteResult{ErrorCode::EC_ERROR, "not ok"});
    }

    for (int i = 12; i != 16; ++i) {
        promises[i]->set_value(PlanExecuteResult{ErrorCode::EC_OK, "ok"});
    }

    cache_reclaimer_->HandleDelRes();
    ASSERT_FALSE(cache_reclaimer_->delete_handlers_.empty());
    ASSERT_EQ(16 - 4 - 2 - 4, GetFwdListSize(cache_reclaimer_->delete_handlers_));

    for (int i = 0; i != 16; ++i) {
        try {
            promises[i]->set_value(PlanExecuteResult{ErrorCode::EC_OK, "ok"});
        } catch (...) {}
    }

    cache_reclaimer_->HandleDelRes();
    ASSERT_TRUE(cache_reclaimer_->delete_handlers_.empty());
}

TEST_F(CacheReclaimerTest, TestHandleDelRes03) {
    // test promise set exception
    const auto promise = std::make_shared<std::promise<PlanExecuteResult>>();
    auto fut = promise->get_future();

    cache_reclaimer_->delete_handlers_.clear();
    const auto now = std::chrono::steady_clock::now();
    cache_reclaimer_->delete_handlers_.emplace_front(request_context_,
                                                     "test_instance",
                                                     "test_instance_group",
                                                     0,
                                                     0,
                                                     std::vector<CacheReclaimer::PendingBlockLocation>{},
                                                     CacheReclaimer::BytesByStorageType{},
                                                     CacheReclaimer::CountsByStorageType{},
                                                     0,
                                                     now,
                                                     now + std::chrono::hours(1),
                                                     std::move(fut));

    try {
        throw std::runtime_error("test exception");
    } catch (...) {
        promise->set_exception(std::current_exception());
    }

    cache_reclaimer_->HandleDelRes();
    ASSERT_FALSE(cache_reclaimer_->delete_handlers_.empty());
    ASSERT_FALSE(cache_reclaimer_->delete_handlers_.front().credit_enabled_);
}

TEST_F(CacheReclaimerTest, TestHandleDelRes04) {
    // test invalid future
    const auto promise = std::make_shared<std::promise<PlanExecuteResult>>();
    auto fut = promise->get_future();

    promise->set_value(PlanExecuteResult{ErrorCode::EC_OK, "ok"});
    fut.get(); // fut is not valid anymore

    cache_reclaimer_->delete_handlers_.clear();
    const auto now = std::chrono::steady_clock::now();
    cache_reclaimer_->delete_handlers_.emplace_front(request_context_,
                                                     "test_instance",
                                                     "test_instance_group",
                                                     0,
                                                     0,
                                                     std::vector<CacheReclaimer::PendingBlockLocation>{},
                                                     CacheReclaimer::BytesByStorageType{},
                                                     CacheReclaimer::CountsByStorageType{},
                                                     0,
                                                     now,
                                                     now + std::chrono::hours(1),
                                                     std::move(fut));

    cache_reclaimer_->HandleDelRes();
    ASSERT_FALSE(cache_reclaimer_->delete_handlers_.empty());
    ASSERT_FALSE(cache_reclaimer_->delete_handlers_.front().credit_enabled_);
}

TEST_F(CacheReclaimerTest, TestAsyncDeleteStateIsInstanceIsolatedAndReleasedOnTerminalFuture) {
    spe_submit_auto_complete = false;
    cache_reclaimer_->job_state_flag_ = true;

    CacheReclaimer::BytesByStorageType bytes_by_type{};
    CacheReclaimer::CountsByStorageType counts_by_type{};
    const auto nfs_idx = ToIndex(DataStorageType::DATA_STORAGE_TYPE_NFS);
    bytes_by_type[nfs_idx] = 100;
    counts_by_type[nfs_idx] = 1;
    CacheLocationDelRequest request{
        .instance_id = "ignored_by_reclaimer",
        .block_keys = {7},
        .location_ids = {{"same_location"}},
    };

    const auto instance_1 = InstanceInfoFactory();
    request.demand = NonPaceDemand(instance_1->instance_group_name(), DataStorageType::DATA_STORAGE_TYPE_NFS, 1, 100);
    ASSERT_TRUE(
        cache_reclaimer_->SubmitDelReq(request_context_, instance_1, request, bytes_by_type, counts_by_type, 1));
    ASSERT_EQ(1, SubmittedDelRequestCount());
    ASSERT_EQ(1, cache_reclaimer_->pending_locations_.size());
    ASSERT_EQ(100, cache_reclaimer_->credited_delete_bytes_by_group_.at(instance_1->instance_group_name())[nfs_idx]);
    ASSERT_EQ(1, cache_reclaimer_->predicted_deleted_keys_by_group_.at(instance_1->instance_group_name()));
    ASSERT_EQ(1, cache_reclaimer_->pending_delete_handler_count_);
    ASSERT_EQ(100, cache_reclaimer_->pending_delete_bytes_);

    // The same instance/block/location is pending before Executor CAS and must not be submitted again.
    ASSERT_FALSE(
        cache_reclaimer_->SubmitDelReq(request_context_, instance_1, request, bytes_by_type, counts_by_type, 1));
    ASSERT_EQ(1, SubmittedDelRequestCount());

    // The same block/location in another instance remains independent.
    const auto instance_2 = InstanceInfoFactory();
    instance_2->set_instance_id("second_instance");
    ASSERT_TRUE(
        cache_reclaimer_->SubmitDelReq(request_context_, instance_2, request, bytes_by_type, counts_by_type, 1));
    ASSERT_EQ(2, SubmittedDelRequestCount());
    ASSERT_EQ(2, cache_reclaimer_->pending_locations_.size());
    ASSERT_EQ(200, cache_reclaimer_->credited_delete_bytes_by_group_.at(instance_1->instance_group_name())[nfs_idx]);
    ASSERT_EQ(2, cache_reclaimer_->pending_delete_handler_count_);
    // Direct submissions bypass the cron's end-of-batch metrics refresh.
    cache_reclaimer_->UpdateAsyncDeleteMetrics();
    const MetricsTags credit_tags{{"instance_group", instance_1->instance_group_name()},
                                  {"storage_type", ToString(DataStorageType::DATA_STORAGE_TYPE_NFS)}};
    EXPECT_EQ(
        200,
        mr_->GetGauge(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, credited_delete_bytes), credit_tags).Get());

    CompleteSubmittedDelete(0, PlanExecuteResult{ErrorCode::EC_PARTIAL_OK, "partial"});
    CompleteSubmittedDelete(1, PlanExecuteResult{ErrorCode::EC_ERROR, "failed"});
    cache_reclaimer_->HandleDelRes();

    EXPECT_TRUE(cache_reclaimer_->delete_handlers_.empty());
    EXPECT_TRUE(cache_reclaimer_->pending_locations_.empty());
    EXPECT_TRUE(cache_reclaimer_->credited_delete_bytes_by_group_.empty());
    EXPECT_TRUE(cache_reclaimer_->predicted_deleted_keys_by_group_.empty());
    EXPECT_TRUE(cache_reclaimer_->pending_quota_by_group_type_.empty());
    EXPECT_EQ(0, cache_reclaimer_->pending_delete_handler_count_);
    EXPECT_EQ(0, cache_reclaimer_->pending_delete_bytes_);
    EXPECT_EQ(
        0,
        mr_->GetGauge(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, credited_delete_bytes), credit_tags).Get());
}

TEST_F(CacheReclaimerTest, TestImmediateDeleteCompletionDuringConcurrentHarvestLeavesNoPendingState) {
    auto &reclaimer = *cache_reclaimer_;
    reclaimer.job_state_flag_ = true;
    spe_submit_auto_complete = true;
    const auto instance = InstanceInfoFactory();
    const auto slots = spe_->Deletes().RemainingRequests(DeleteSource::Reclaimer);
    const auto type = DataStorageType::DATA_STORAGE_TYPE_NFS;
    CacheReclaimer::BytesByStorageType bytes{};
    CacheReclaimer::CountsByStorageType counts{};
    bytes[ToIndex(type)] = 64;
    counts[ToIndex(type)] = 1;
    CacheLocationDelRequest request{.block_keys = {0}, .location_ids = {{"loc"}}};
    request.demand = NonPaceDemand(instance->instance_group_name(), type, 1, 64);

    std::atomic<bool> done{false};
    std::thread collector([&] {
        while (!done) {
            reclaimer.HandleDelRes();
            std::this_thread::yield();
        }
    });
    constexpr int kRequests = 256;
    for (int key = 1; key <= kRequests; ++key) {
        request.block_keys.front() = key;
        EXPECT_TRUE(reclaimer.SubmitDelReq(request_context_, instance, request, bytes, counts, 1));
        if (key == kRequests / 2) {
            EXPECT_TRUE(WaitUntil([&] { return reclaimer.get_cache_reclaimer_delete_complete_count_metrics() > 0; }));
        }
    }
    done = true;
    collector.join();
    reclaimer.HandleDelRes();
    EXPECT_EQ(kRequests, reclaimer.get_cache_reclaimer_delete_complete_count_metrics());
    EXPECT_TRUE(reclaimer.delete_handlers_.empty());
    EXPECT_TRUE(reclaimer.pending_locations_.empty());
    EXPECT_TRUE(reclaimer.credited_delete_bytes_by_group_.empty());
    EXPECT_TRUE(reclaimer.predicted_deleted_keys_by_group_.empty());
    EXPECT_TRUE(reclaimer.pending_quota_by_group_type_.empty());
    EXPECT_EQ(0, reclaimer.pending_delete_handler_count_);
    EXPECT_EQ(0, reclaimer.pending_delete_bytes_);
    EXPECT_EQ(slots, spe_->Deletes().RemainingRequests(DeleteSource::Reclaimer));
}

TEST_F(CacheReclaimerTest, TestFilterLocationCreditsNormalizeTypeAndPredictKeysConservatively) {
    const auto instance = InstanceInfoFactory();
    batch_get_loc_out_maps = {
        CacheLocationMap{
            {"hf3fs",
             MakeCacheLocation("hf3fs",
                               CacheLocationStatus::CLS_SERVING,
                               DataStorageType::DATA_STORAGE_TYPE_HF3FS,
                               "nfs://store/hf3fs?size=10")},
            {"vcns",
             MakeCacheLocation("vcns",
                               CacheLocationStatus::CLS_SERVING,
                               DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS,
                               "nfs://store/vcns?size=20")},
        },
        CacheLocationMap{
            {"unknown_size",
             MakeCacheLocation("unknown_size",
                               CacheLocationStatus::CLS_SERVING,
                               DataStorageType::DATA_STORAGE_TYPE_NFS,
                               "nfs://store/unknown?size=not-a-number")},
            {"active_writer",
             MakeCacheLocation("active_writer",
                               CacheLocationStatus::CLS_WRITING,
                               DataStorageType::DATA_STORAGE_TYPE_NFS,
                               "nfs://store/writing?size=40")},
        },
    };

    std::vector<std::vector<std::string>> location_ids;
    CacheReclaimer::BytesByStorageType bytes_by_type{};
    CacheReclaimer::CountsByStorageType counts_by_type{};
    std::uint64_t predicted_keys = 0;
    CacheReclaimer::AgeStats create_age_stats;
    ASSERT_TRUE(cache_reclaimer_->FilterLocID(request_context_.get(),
                                              instance,
                                              {10, 11},
                                              CacheReclaimer::WaterLevelExceed{},
                                              location_ids,
                                              bytes_by_type,
                                              counts_by_type,
                                              predicted_keys,
                                              create_age_stats));

    const auto hf3fs_idx = ToIndex(DataStorageType::DATA_STORAGE_TYPE_HF3FS);
    const auto vcns_idx = ToIndex(DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS);
    const auto nfs_idx = ToIndex(DataStorageType::DATA_STORAGE_TYPE_NFS);
    ASSERT_EQ(2, location_ids.size());
    EXPECT_EQ(2, location_ids[0].size());
    EXPECT_EQ(1, location_ids[1].size());
    EXPECT_EQ(30, bytes_by_type[hf3fs_idx]);
    EXPECT_EQ(2, counts_by_type[hf3fs_idx]);
    EXPECT_EQ(0, bytes_by_type[vcns_idx]);
    EXPECT_EQ(0, counts_by_type[vcns_idx]);
    EXPECT_EQ(0, bytes_by_type[nfs_idx]);
    EXPECT_EQ(1, counts_by_type[nfs_idx]);
    EXPECT_EQ(1, predicted_keys);

    // Pending is scoped by instance_id: it is filtered in the same instance but not another one.
    batch_get_loc_out_maps = {batch_get_loc_out_maps.front()};
    cache_reclaimer_->pending_locations_.insert({instance->instance_id(), 10, "hf3fs"});
    ASSERT_TRUE(cache_reclaimer_->FilterLocID(request_context_.get(),
                                              instance,
                                              {10},
                                              CacheReclaimer::WaterLevelExceed{},
                                              location_ids,
                                              bytes_by_type,
                                              counts_by_type,
                                              predicted_keys,
                                              create_age_stats));
    EXPECT_EQ(1, location_ids.front().size());
    EXPECT_EQ("vcns", location_ids.front().front());
    EXPECT_EQ(0, predicted_keys);

    const auto other_instance = InstanceInfoFactory();
    other_instance->set_instance_id("other_instance");
    ASSERT_TRUE(cache_reclaimer_->FilterLocID(request_context_.get(),
                                              other_instance,
                                              {10},
                                              CacheReclaimer::WaterLevelExceed{},
                                              location_ids,
                                              bytes_by_type,
                                              counts_by_type,
                                              predicted_keys,
                                              create_age_stats));
    EXPECT_EQ(2, location_ids.front().size());
    EXPECT_EQ(1, predicted_keys);
}

TEST_F(CacheReclaimerTest, TestFilterLocationExcludesEventReportStorage) {
    const auto instance = InstanceInfoFactory();
    batch_get_loc_out_maps = {
        CacheLocationMap{
            {"event_l1p5",
             MakeCacheLocation("event_l1p5",
                               CacheLocationStatus::CLS_SERVING,
                               DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
                               "nfs://reporter/l1p5?size=10")},
            {"event_l2",
             MakeCacheLocation("event_l2",
                               CacheLocationStatus::CLS_SERVING,
                               DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                               "nfs://reporter/l2?size=20")},
        },
        CacheLocationMap{
            {"event_l2",
             MakeCacheLocation("event_l2",
                               CacheLocationStatus::CLS_SERVING,
                               DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                               "nfs://reporter/l2?size=20")},
            {"nfs",
             MakeCacheLocation("nfs",
                               CacheLocationStatus::CLS_SERVING,
                               DataStorageType::DATA_STORAGE_TYPE_NFS,
                               "nfs://store/nfs?size=30")},
        },
    };

    CacheReclaimer::WaterLevelExceed water_level;
    water_level.SetGroupBytesWaterLevelExceed(true);
    std::vector<std::vector<std::string>> location_ids;
    CacheReclaimer::BytesByStorageType bytes_by_type{};
    CacheReclaimer::CountsByStorageType counts_by_type{};
    std::uint64_t predicted_keys = 0;
    CacheReclaimer::AgeStats create_age_stats;
    ASSERT_TRUE(cache_reclaimer_->FilterLocID(request_context_.get(),
                                              instance,
                                              {10, 11},
                                              water_level,
                                              location_ids,
                                              bytes_by_type,
                                              counts_by_type,
                                              predicted_keys,
                                              create_age_stats));

    ASSERT_EQ(2, location_ids.size());
    EXPECT_TRUE(location_ids[0].empty());
    ASSERT_EQ(1, location_ids[1].size());
    EXPECT_EQ("nfs", location_ids[1][0]);
    EXPECT_EQ(0, bytes_by_type[ToIndex(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5)]);
    EXPECT_EQ(0, bytes_by_type[ToIndex(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2)]);
    EXPECT_EQ(0, counts_by_type[ToIndex(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5)]);
    EXPECT_EQ(0, counts_by_type[ToIndex(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2)]);
    EXPECT_EQ(30, bytes_by_type[ToIndex(DataStorageType::DATA_STORAGE_TYPE_NFS)]);
    EXPECT_EQ(1, counts_by_type[ToIndex(DataStorageType::DATA_STORAGE_TYPE_NFS)]);
    EXPECT_EQ(0, predicted_keys);
}

TEST_F(CacheReclaimerTest, TestCreditDeadlineDisablesCreditButKeepsPendingAndHardQuota) {
    CacheReclaimerAsyncDeleteConfig config;
    config.inflight_delete_timeout_ms = 1;
    config.pending_delete_handler_limit = 1;
    ReplaceReclaimer(config);
    cache_reclaimer_->job_state_flag_ = true;
    spe_submit_auto_complete = false;

    CacheReclaimer::BytesByStorageType bytes_by_type{};
    CacheReclaimer::CountsByStorageType counts_by_type{};
    const auto type_idx = ToIndex(DataStorageType::DATA_STORAGE_TYPE_NFS);
    bytes_by_type[type_idx] = 64;
    counts_by_type[type_idx] = 1;
    const auto instance = InstanceInfoFactory();
    CacheLocationDelRequest request{
        .block_keys = {1},
        .location_ids = {{"deadline_location"}},
    };
    request.demand = NonPaceDemand(instance->instance_group_name(), DataStorageType::DATA_STORAGE_TYPE_NFS, 1, 64);
    ASSERT_TRUE(cache_reclaimer_->SubmitDelReq(request_context_, instance, request, bytes_by_type, counts_by_type, 1));

    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    cache_reclaimer_->HandleDelRes();
    ASSERT_FALSE(cache_reclaimer_->delete_handlers_.empty());
    EXPECT_FALSE(cache_reclaimer_->delete_handlers_.front().credit_enabled_);
    EXPECT_TRUE(cache_reclaimer_->credited_delete_bytes_by_group_.empty());
    EXPECT_TRUE(cache_reclaimer_->predicted_deleted_keys_by_group_.empty());
    EXPECT_EQ(1, cache_reclaimer_->pending_locations_.size());
    EXPECT_EQ(1, cache_reclaimer_->pending_delete_handler_count_);
    EXPECT_EQ(64, cache_reclaimer_->pending_delete_bytes_);
    EXPECT_EQ(1,
              cache_reclaimer_->pending_quota_by_group_type_
                  .at({instance->instance_group_name(), DataStorageType::DATA_STORAGE_TYPE_NFS})
                  .location_count);

    CacheLocationDelRequest second_request{
        .block_keys = {2},
        .location_ids = {{"second_location"}},
    };
    second_request.demand =
        NonPaceDemand(instance->instance_group_name(), DataStorageType::DATA_STORAGE_TYPE_NFS, 1, 64);
    EXPECT_FALSE(
        cache_reclaimer_->SubmitDelReq(request_context_, instance, second_request, bytes_by_type, counts_by_type, 1));
    EXPECT_EQ(1, SubmittedDelRequestCount());

    CompleteSubmittedDelete(0, PlanExecuteResult{ErrorCode::EC_OK, ""});
    cache_reclaimer_->HandleDelRes();
    EXPECT_TRUE(cache_reclaimer_->delete_handlers_.empty());
    EXPECT_TRUE(cache_reclaimer_->pending_locations_.empty());
    EXPECT_TRUE(cache_reclaimer_->pending_quota_by_group_type_.empty());
    EXPECT_EQ(0, cache_reclaimer_->pending_delete_handler_count_);
    EXPECT_EQ(0, cache_reclaimer_->pending_delete_bytes_);
}

TEST_F(CacheReclaimerTest, BusyBacksOffAllThreeSourcesOnTheSameEndpointOnly) {
    DeleteLimits limits;
    limits.reclaimer_per_group_type = {8, 800};
    auto admission = std::make_shared<DeleteAdmission>(limits, dsm_, mr_);
    auto submit = [&](DeleteSource source, const std::string &storage, const std::string &endpoint, DeleteSize size) {
        DeleteDemand demand;
        demand.Add({storage, endpoint, size});
        return admission->TryReserve(source, demand);
    };
    auto first = submit(DeleteSource::Reclaimer, "dram", "endpoint/a", {4, 400});
    auto other = submit(DeleteSource::GC, "ssd", "endpoint/a", {4, 400});
    ASSERT_TRUE(first && other);
    const MetricsTags used{{"cluster", "endpoint/a"}, {"quota", "used"}};
    const MetricsTags effective{{"cluster", "endpoint/a"}, {"quota", "effective"}};
    auto used_locations = mr_->GetGauge("delete_admission.cluster_locations", used);
    auto used_bytes = mr_->GetGauge("delete_admission.cluster_bytes", used);
    auto effective_locations = mr_->GetGauge("delete_admission.cluster_locations", effective);
    auto effective_bytes = mr_->GetGauge("delete_admission.cluster_bytes", effective);
    EXPECT_EQ(8, used_locations.Get());
    EXPECT_EQ(800, used_bytes.Get());
    first->Feedback("dram", 1);
    other->Feedback("ssd", 60000); // both leases pre-date the drop
    EXPECT_EQ(7, effective_locations.Get());
    EXPECT_EQ(760, effective_bytes.Get());
    EXPECT_FALSE(submit(DeleteSource::Trim, "ssd", "endpoint/a", {1, 100}));
    EXPECT_TRUE(submit(DeleteSource::Trim, "ssd2", "endpoint/b", {8, 800}));
    first->Finish();
    other->Finish();
    EXPECT_EQ(0, used_locations.Get());
    EXPECT_EQ(0, used_bytes.Get());

    std::this_thread::sleep_for(std::chrono::milliseconds(3));
    EXPECT_FALSE(submit(DeleteSource::GC, "ssd", "endpoint/a", {8, 760}));
    EXPECT_FALSE(submit(DeleteSource::Trim, "dram", "endpoint/a", {2, 761}));
    auto single = submit(DeleteSource::Trim, "ssd", "endpoint/a", {1, 780});
    ASSERT_TRUE(single);
    single->Feedback("ssd", 0);
    single->Finish();
    EXPECT_TRUE(submit(DeleteSource::Reclaimer, "dram", "endpoint/a", {8, 800}));
    EXPECT_EQ(8, effective_locations.Get());
    EXPECT_EQ(800, effective_bytes.Get());
}

TEST_F(CacheReclaimerTest, GroupSwitchChangesNewSelectionsAndKeepsTheOriginalReservation) {
    struct AdaptiveTestBackend : DummyBackend {
        using DummyBackend::DummyBackend;
        StorageReclaimCapacity cap{true, 2, 50ULL << 30, std::chrono::steady_clock::now()};
        bool SupportsAdaptiveReclaim() const override { return true; }
        StorageReclaimCapacity GetReclaimCapacity() const override { return cap; }
    };
    dsm_->storage_map_["ssd"] = std::make_shared<AdaptiveTestBackend>(mr_);
    auto group = InstanceGroupFactory();
    auto instance = InstanceInfoFactory();
    rm_->instance_group_configs_[group->name()] = group;
    group->set_adaptive_reclaim_enabled(true);
    group->set_adaptive_reclaim_locations_scale(0.5);
    const auto type = DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD;
    batch_get_loc_out_maps = {{{"a", MakeCacheLocation("a", CLS_SERVING, type, "pace://ssd/1?size=8")},
                               {"b", MakeCacheLocation("b", CLS_SERVING, type, "pace://ssd/2?size=8")}}};
    std::vector<std::vector<std::string>> ids;
    CacheReclaimer::BytesByStorageType bytes{};
    CacheReclaimer::CountsByStorageType counts{};
    CacheReclaimer::AgeStats ages;
    uint64_t keys = 0;
    CacheLocationDelRequest selection;
    auto select = [&] {
        return cache_reclaimer_->FilterLocIDImpl(
            request_context_.get(), instance, {1}, {}, ids, bytes, counts, keys, ages, false, false, &selection);
    };
    ASSERT_TRUE(select());
    ASSERT_EQ(1u, ids.at(0).size());
    auto &admission = spe_->Deletes();
    auto pending = admission.TryReserve(DeleteSource::Reclaimer, selection.demand);
    ASSERT_TRUE(pending && pending->protocol);

    group->set_adaptive_reclaim_enabled(false);
    ASSERT_TRUE(select());
    EXPECT_EQ(2u, ids.at(0).size());
    EXPECT_GT(selection.demand.retry_bytes, 0u);
    auto fixed = admission.TryReserve(DeleteSource::Reclaimer, selection.demand);
    ASSERT_TRUE(fixed && fixed->protocol);
    EXPECT_FALSE(fixed->protocol->on_feedback);
    EXPECT_TRUE(pending->Active());
    group->set_adaptive_reclaim_enabled(true);
    ASSERT_TRUE(select());
    EXPECT_TRUE(ids.at(0).empty());
    pending->Finish();
    ASSERT_TRUE(select());
    EXPECT_EQ(1u, ids.at(0).size());
}

TEST_F(CacheReclaimerTest, FreeBusyMemoryFiltersBeforeAdmissionAndWorkerPermitsAreShared) {
    struct AdaptiveTestBackend : DummyBackend {
        using DummyBackend::DummyBackend;
        bool SupportsAdaptiveReclaim() const override { return true; }
    };
    const auto type = DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD;
    auto a = MakeCacheLocation("a", CLS_SERVING, type, "pace://ssd/1?size=8");
    auto b = MakeCacheLocation("b", CLS_SERVING, type, "pace://ssd/2?size=8");
    CacheReclaimerAsyncDeleteConfig config;
    config.free_busy_retry_memory_limit_bytes =
        FreeBusyTask::RecordBytes(*a, InstanceInfoFactory()->instance_id().size());
    ReplaceReclaimer(config);
    dsm_->storage_map_["ssd"] = std::make_shared<AdaptiveTestBackend>(mr_);
    auto skipped =
        mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, free_busy_budget_skip_location_count));
    cache_reclaimer_->METRICS_(cache_reclaimer, free_busy_budget_skip_location_count) = skipped;
    batch_get_loc_out_maps = {{{"a", a}, {"b", b}}};
    std::vector<std::vector<std::string>> ids;
    CacheReclaimer::BytesByStorageType bytes{};
    CacheReclaimer::CountsByStorageType counts{};
    CacheReclaimer::AgeStats ages;
    uint64_t keys = 0;
    CacheLocationDelRequest selection;
    auto instance = InstanceInfoFactory();
    auto select = [&] {
        return cache_reclaimer_->FilterLocIDImpl(
            request_context_.get(), instance, {1}, {}, ids, bytes, counts, keys, ages, false, false, &selection);
    };
    ASSERT_TRUE(select());
    ASSERT_EQ(1u, ids.at(0).size());
    EXPECT_EQ(1u, skipped.Get());
    auto resources = cache_reclaimer_->free_busy_resources_;
    ASSERT_TRUE(resources->Reserve(selection.demand.retry_bytes));
    EXPECT_FALSE(resources->Reserve(1));
    ASSERT_TRUE(select());
    EXPECT_TRUE(ids.at(0).empty());
    EXPECT_EQ(0u, selection.demand.retry_bytes);
    EXPECT_EQ(3u, skipped.Get());
    resources->reserved.fetch_sub(config.free_busy_retry_memory_limit_bytes);
    for (const size_t n : {2, 8}) {
        for (size_t i = 0; i < n / 2; ++i) {
            EXPECT_TRUE(resources->TryStartRetry(n));
        }
        EXPECT_FALSE(resources->TryStartRetry(n));
        resources->executing_retries.fetch_sub(n / 2);
    }
}

TEST_F(CacheReclaimerTest, DefaultFreeBusyBudgetAdmitsMultipleGroupsOfTwentySpecLocations) {
    CacheReclaimerAsyncDeleteConfig config;
    std::vector<LocationSpec> specs;
    for (int i = 0; i < 20; ++i) {
        specs.emplace_back("tp" + std::to_string(i),
                           "pace://test-cluster/" + std::to_string(1000000000000000000ULL + i) +
                               "?media_type=5&node_id=1234&range_id=12&size=1048576");
    }
    const CacheLocation location(
        "12345678", CLS_SERVING, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, specs.size(), specs);
    // The shared 1 GiB budget covers four typical 40k-Location adaptive storage windows.
    constexpr uint64_t kTypicalAdaptiveWindowLocations = 40000;
    const auto group_bytes = FreeBusyTask::RecordBytes(location, 30) * kTypicalAdaptiveWindowLocations;
    FreeBusyResources budget(config.free_busy_retry_memory_limit_bytes);
    for (int i = 0; i < 4; ++i) {
        ASSERT_TRUE(budget.Reserve(group_bytes));
    }
    ASSERT_TRUE(budget.Reserve(config.free_busy_retry_memory_limit_bytes - 4 * group_bytes));
    EXPECT_FALSE(budget.Reserve(1));
}

TEST_F(CacheReclaimerTest, TestInvalidFutureDisablesCreditButKeepsPendingAndQuota) {
    cache_reclaimer_->job_state_flag_ = true;
    spe_submit_invalid_future = true;

    CacheReclaimer::BytesByStorageType bytes_by_type{};
    CacheReclaimer::CountsByStorageType counts_by_type{};
    const auto type_idx = ToIndex(DataStorageType::DATA_STORAGE_TYPE_NFS);
    bytes_by_type[type_idx] = 32;
    counts_by_type[type_idx] = 1;
    const auto instance = InstanceInfoFactory();
    CacheLocationDelRequest request{
        .block_keys = {2},
        .location_ids = {{"invalid_future_location"}},
    };
    request.demand = NonPaceDemand(instance->instance_group_name(), DataStorageType::DATA_STORAGE_TYPE_NFS, 1, 32);
    ASSERT_TRUE(cache_reclaimer_->SubmitDelReq(request_context_, instance, request, bytes_by_type, counts_by_type, 1));
    cache_reclaimer_->HandleDelRes();

    ASSERT_FALSE(cache_reclaimer_->delete_handlers_.empty());
    EXPECT_FALSE(cache_reclaimer_->delete_handlers_.front().credit_enabled_);
    EXPECT_TRUE(cache_reclaimer_->credited_delete_bytes_by_group_.empty());
    EXPECT_EQ(1, cache_reclaimer_->pending_locations_.size());
    EXPECT_EQ(1, cache_reclaimer_->pending_delete_handler_count_);
    EXPECT_EQ(32, cache_reclaimer_->pending_delete_bytes_);
}

TEST_F(CacheReclaimerTest, TestBackpressureCropsOnlySaturatedGroupTypeAndProcessLimitStopsAll) {
    CacheReclaimerAsyncDeleteConfig config;
    config.pending_delete_handler_limit = 2;
    config.pending_location_limit_per_group_type = 1;
    config.pending_bytes_limit_per_group_type = 1024;
    ReplaceReclaimer(config);

    const auto instance = InstanceInfoFactory();
    auto occupy_hf3fs = [&](uint64_t bytes) {
        return spe_->Deletes().TryReserve(
            DeleteSource::Reclaimer,
            NonPaceDemand(instance->instance_group_name(), DataStorageType::DATA_STORAGE_TYPE_HF3FS, 1, bytes));
    };
    auto hf3fs = occupy_hf3fs(1);
    ASSERT_TRUE(hf3fs);
    batch_get_loc_out_maps = {CacheLocationMap{
        {"hf3fs",
         MakeCacheLocation("hf3fs",
                           CacheLocationStatus::CLS_SERVING,
                           DataStorageType::DATA_STORAGE_TYPE_HF3FS,
                           "nfs://store/hf3fs?size=10")},
        {"nfs",
         MakeCacheLocation("nfs",
                           CacheLocationStatus::CLS_SERVING,
                           DataStorageType::DATA_STORAGE_TYPE_NFS,
                           "nfs://store/nfs?size=20")},
    }};

    std::vector<std::vector<std::string>> location_ids;
    CacheReclaimer::BytesByStorageType bytes_by_type{};
    CacheReclaimer::CountsByStorageType counts_by_type{};
    std::uint64_t predicted_keys = 0;
    CacheReclaimer::AgeStats create_age_stats;
    ASSERT_TRUE(cache_reclaimer_->FilterLocID(request_context_.get(),
                                              instance,
                                              {1},
                                              CacheReclaimer::WaterLevelExceed{},
                                              location_ids,
                                              bytes_by_type,
                                              counts_by_type,
                                              predicted_keys,
                                              create_age_stats));
    ASSERT_EQ(1, location_ids.size());
    ASSERT_EQ(1, location_ids.front().size());
    EXPECT_EQ("nfs", location_ids.front().front());
    EXPECT_EQ(0, bytes_by_type[ToIndex(DataStorageType::DATA_STORAGE_TYPE_HF3FS)]);
    EXPECT_EQ(20, bytes_by_type[ToIndex(DataStorageType::DATA_STORAGE_TYPE_NFS)]);
    EXPECT_EQ(0, predicted_keys);
    const MetricsTags hf3fs_limit_tags{{"instance_group", instance->instance_group_name()},
                                       {"storage_type", ToString(DataStorageType::DATA_STORAGE_TYPE_HF3FS)}};
    EXPECT_GT(mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, pending_limit_reject_count),
                              hf3fs_limit_tags)
                  .Get(),
              0);

    hf3fs->Finish();
    hf3fs = occupy_hf3fs(config.pending_bytes_limit_per_group_type);
    ASSERT_TRUE(hf3fs);
    ASSERT_TRUE(cache_reclaimer_->FilterLocID(request_context_.get(),
                                              instance,
                                              {1},
                                              CacheReclaimer::WaterLevelExceed{},
                                              location_ids,
                                              bytes_by_type,
                                              counts_by_type,
                                              predicted_keys,
                                              create_age_stats));
    ASSERT_EQ(1, location_ids.front().size());
    EXPECT_EQ("nfs", location_ids.front().front());

    auto other_request = spe_->Deletes().TryReserve(DeleteSource::Reclaimer, {});
    ASSERT_TRUE(other_request);
    ASSERT_TRUE(cache_reclaimer_->FilterLocID(request_context_.get(),
                                              instance,
                                              {1},
                                              CacheReclaimer::WaterLevelExceed{},
                                              location_ids,
                                              bytes_by_type,
                                              counts_by_type,
                                              predicted_keys,
                                              create_age_stats));
    ASSERT_EQ(1, location_ids.size());
    EXPECT_TRUE(location_ids.front().empty());
    EXPECT_EQ(0, create_age_stats.min_us);
    EXPECT_EQ(0, create_age_stats.max_us);
    EXPECT_EQ(0, create_age_stats.avg_us);

    other_request->Finish();
    hf3fs->Finish();
    DeleteDemand byte_limit;
    byte_limit.size = {1, config.pending_bytes_limit};
    auto all_bytes = spe_->Deletes().TryReserve(DeleteSource::Reclaimer, byte_limit);
    ASSERT_TRUE(all_bytes);
    ASSERT_TRUE(cache_reclaimer_->FilterLocID(request_context_.get(),
                                              instance,
                                              {1},
                                              CacheReclaimer::WaterLevelExceed{},
                                              location_ids,
                                              bytes_by_type,
                                              counts_by_type,
                                              predicted_keys,
                                              create_age_stats));
    ASSERT_EQ(1, location_ids.size());
    EXPECT_TRUE(location_ids.front().empty());
}

TEST_F(CacheReclaimerTest, TestEmptyAndRejectedRequestsLeaveNoAsyncDeleteState) {
    cache_reclaimer_->job_state_flag_ = true;
    const auto instance = InstanceInfoFactory();
    CacheReclaimer::BytesByStorageType bytes_by_type{};
    CacheReclaimer::CountsByStorageType counts_by_type{};

    EXPECT_FALSE(cache_reclaimer_->SubmitDelReq(
        request_context_, instance, CacheLocationDelRequest{}, bytes_by_type, counts_by_type, 0));
    EXPECT_EQ(0, SubmittedDelRequestCount());
    EXPECT_TRUE(cache_reclaimer_->delete_handlers_.empty());
    EXPECT_TRUE(cache_reclaimer_->pending_locations_.empty());

    spe_submit_accepted = false;
    CacheLocationDelRequest request{
        .block_keys = {1},
        .location_ids = {{"rejected_location"}},
    };
    request.demand = NonPaceDemand(instance->instance_group_name(), DataStorageType::DATA_STORAGE_TYPE_NFS, 1, 0);
    counts_by_type[ToIndex(DataStorageType::DATA_STORAGE_TYPE_NFS)] = 1;
    spe_->Deletes().SetPaused(true);
    EXPECT_FALSE(cache_reclaimer_->SubmitDelReq(request_context_, instance, request, bytes_by_type, counts_by_type, 0));
    EXPECT_EQ(0, SubmittedDelRequestCount());
    EXPECT_EQ(0, cache_reclaimer_->get_cache_reclaimer_pending_limit_reject_count_metrics());
    spe_->Deletes().SetPaused(false);

    EXPECT_FALSE(cache_reclaimer_->SubmitDelReq(request_context_, instance, request, bytes_by_type, counts_by_type, 0));
    EXPECT_EQ(1, SubmittedDelRequestCount());
    EXPECT_TRUE(cache_reclaimer_->delete_handlers_.empty());
    EXPECT_TRUE(cache_reclaimer_->pending_locations_.empty());
    EXPECT_TRUE(cache_reclaimer_->pending_quota_by_group_type_.empty());
    EXPECT_EQ(0, cache_reclaimer_->pending_delete_handler_count_);
}

TEST_F(CacheReclaimerTest, TestAllocateFairBudgetUsesDeterministicLargestRemainder) {
    std::vector<std::size_t> allocations;
    ASSERT_TRUE(CacheReclaimer::AllocateFairBudget(200, {80, 20}, {"large", "small"}, allocations));
    EXPECT_EQ((std::vector<std::size_t>{160, 40}), allocations);

    // All three raw shares are 1 1/3. The extra slot goes to the
    // lexicographically smallest instance_id, independent of input order.
    ASSERT_TRUE(CacheReclaimer::AllocateFairBudget(4, {1, 1, 1}, {"c", "a", "b"}, allocations));
    EXPECT_EQ((std::vector<std::size_t>{1, 2, 1}), allocations);
}

TEST_F(CacheReclaimerTest, TestBuildFairPlanAllocatesGroupBudgetByUsage) {
    const auto large = InstanceInfoFactory();
    large->set_instance_id("large");
    const auto small = InstanceInfoFactory();
    small->set_instance_id("small");
    AddMetaIndexerForInstance(large->instance_id(), 80);
    AddMetaIndexerForInstance(small->instance_id(), 20);

    CacheReclaimer::WaterLevelExceed water_level;
    water_level.SetGroupBytesWaterLevelExceed(true);
    CacheReclaimer::FairReclaimPlan plan;
    ASSERT_TRUE(
        cache_reclaimer_->BuildFairReclaimPlan(request_context_.get(), water_level, {large, small}, 1000, 100, plan));

    EXPECT_EQ(CacheReclaimer::FairWeightDimension::GROUP_BYTES, plan.weight_dimension);
    EXPECT_EQ(2, plan.effective_instance_count);
    EXPECT_EQ(200, plan.group_batch_size);
    EXPECT_EQ(2000, plan.group_sampling_size);
    ASSERT_EQ(2, plan.items.size());
    EXPECT_EQ("large", plan.items[0].instance_id);
    EXPECT_EQ(160, plan.items[0].raw_batch_size);
    EXPECT_EQ(1600, plan.items[0].raw_sampling_size);
    EXPECT_EQ(100, plan.items[0].batch_size);
    EXPECT_EQ(1000, plan.items[0].sampling_size);
    EXPECT_EQ("small", plan.items[1].instance_id);
    EXPECT_EQ(40, plan.items[1].raw_batch_size);
    EXPECT_EQ(400, plan.items[1].raw_sampling_size);
    EXPECT_EQ(40, plan.items[1].batch_size);
    EXPECT_EQ(400, plan.items[1].sampling_size);
    EXPECT_EQ(1, plan.capped_item_count);
}

TEST_F(CacheReclaimerTest, TestBuildFairPlanDoesNotPropagateSamplingRoundingIntoBatch) {
    const auto dominant = InstanceInfoFactory();
    dominant->set_instance_id("dominant");
    const auto small_a = InstanceInfoFactory();
    small_a->set_instance_id("small_a");
    const auto small_b = InstanceInfoFactory();
    small_b->set_instance_id("small_b");
    AddMetaIndexerForInstance(dominant->instance_id(), 1000);
    AddMetaIndexerForInstance(small_a->instance_id(), 3);
    AddMetaIndexerForInstance(small_b->instance_id(), 3);

    CacheReclaimer::WaterLevelExceed water_level;
    water_level.SetGroupBytesWaterLevelExceed(true);
    CacheReclaimer::FairReclaimPlan plan;
    ASSERT_TRUE(cache_reclaimer_->BuildFairReclaimPlan(
        request_context_.get(), water_level, {dominant, small_a, small_b}, 1000, 100, plan));

    ASSERT_EQ(3, plan.items.size());
    EXPECT_EQ("dominant", plan.items[0].instance_id);
    EXPECT_EQ(298, plan.items[0].raw_batch_size);
    EXPECT_EQ(2982, plan.items[0].raw_sampling_size);
    EXPECT_EQ(100, plan.items[0].batch_size);
    EXPECT_EQ(1000, plan.items[0].sampling_size);
    EXPECT_EQ("small_a", plan.items[1].instance_id);
    EXPECT_EQ(1, plan.items[1].raw_batch_size);
    EXPECT_EQ(9, plan.items[1].raw_sampling_size);
    EXPECT_EQ(1, plan.items[1].batch_size);
    EXPECT_EQ(9, plan.items[1].sampling_size);
    EXPECT_EQ("small_b", plan.items[2].instance_id);
    EXPECT_EQ(1, plan.items[2].batch_size);
    EXPECT_EQ(9, plan.items[2].sampling_size);
    EXPECT_EQ(1, plan.capped_item_count);

    const auto equal_dominant = InstanceInfoFactory();
    equal_dominant->set_instance_id("equal_dominant");
    AddMetaIndexerForInstance(equal_dominant->instance_id(), 500);
    std::vector<std::shared_ptr<const InstanceInfo>> equal_tiny_instances;
    equal_tiny_instances.reserve(4);
    for (const std::string instance_id : {"tiny_a", "tiny_b", "tiny_c", "tiny_d"}) {
        auto instance = InstanceInfoFactory();
        instance->set_instance_id(instance_id);
        AddMetaIndexerForInstance(instance_id, 2);
        equal_tiny_instances.push_back(std::move(instance));
    }
    std::vector<std::shared_ptr<const InstanceInfo>> equal_instances{equal_dominant};
    equal_instances.insert(equal_instances.end(), equal_tiny_instances.begin(), equal_tiny_instances.end());
    ASSERT_TRUE(
        cache_reclaimer_->BuildFairReclaimPlan(request_context_.get(), water_level, equal_instances, 1000, 100, plan));

    ASSERT_EQ(5, plan.items.size());
    EXPECT_EQ("tiny_a", plan.items[1].instance_id);
    EXPECT_EQ(2, plan.items[1].batch_size);
    EXPECT_EQ(20, plan.items[1].sampling_size);
    EXPECT_EQ("tiny_d", plan.items[4].instance_id);
    EXPECT_EQ(2, plan.items[4].batch_size);
    EXPECT_EQ(19, plan.items[4].sampling_size);
    EXPECT_EQ(1, plan.capped_item_count);
}

TEST_F(CacheReclaimerTest, TestBuildFairPlanAppliesRatioGuardOnlyWhenHardSampleCapClips) {
    const auto first = InstanceInfoFactory();
    first->set_instance_id("first");
    const auto second = InstanceInfoFactory();
    second->set_instance_id("second");
    AddMetaIndexerForInstance(first->instance_id(), 1);
    AddMetaIndexerForInstance(second->instance_id(), 1);

    CacheReclaimer::WaterLevelExceed water_level;
    water_level.SetGroupBytesWaterLevelExceed(true);
    CacheReclaimer::FairReclaimPlan plan;
    ASSERT_TRUE(cache_reclaimer_->BuildFairReclaimPlan(
        request_context_.get(), water_level, {first, second}, 100000, 100, plan));

    ASSERT_EQ(2, plan.items.size());
    for (const auto &item : plan.items) {
        EXPECT_EQ(100, item.raw_batch_size);
        EXPECT_EQ(100000, item.raw_sampling_size);
        EXPECT_EQ(65, item.batch_size);
        EXPECT_EQ(CacheReclaimer::kSizeLimit - 1, item.sampling_size);
    }
    EXPECT_EQ(2, plan.capped_item_count);

    ASSERT_TRUE(cache_reclaimer_->BuildFairReclaimPlan(
        request_context_.get(), water_level, {first}, CacheReclaimer::kSizeLimit, 1, plan));
    ASSERT_EQ(1, plan.items.size());
    EXPECT_EQ(1, plan.items.front().raw_batch_size);
    EXPECT_EQ(CacheReclaimer::kSizeLimit, plan.items.front().raw_sampling_size);
    EXPECT_EQ(1, plan.items.front().batch_size);
    EXPECT_EQ(CacheReclaimer::kSizeLimit - 1, plan.items.front().sampling_size);
    EXPECT_EQ(1, plan.capped_item_count);
}

TEST_F(CacheReclaimerTest, TestBuildFairPlanExcludesEventReportAndSumsReclaimableByteWeights) {
    const auto mixed = InstanceInfoFactory();
    mixed->set_instance_id("mixed");
    const auto ordinary = InstanceInfoFactory();
    ordinary->set_instance_id("ordinary");
    const auto reporter_only = InstanceInfoFactory();
    reporter_only->set_instance_id("reporter_only");

    auto mixed_indexer = AddMetaIndexerForInstance(mixed->instance_id(), 60);
    AddMetaIndexerForInstance(ordinary->instance_id(), 20);
    auto reporter_indexer = AddMetaIndexerForInstance(reporter_only->instance_id(), 0);
    mixed_indexer->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE, 20);
    mixed_indexer->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, 1000);
    reporter_indexer->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, 10000);

    CacheReclaimer::WaterLevelExceed group_water_level;
    group_water_level.SetGroupBytesWaterLevelExceed(true);
    CacheReclaimer::FairReclaimPlan plan;
    ASSERT_TRUE(cache_reclaimer_->BuildFairReclaimPlan(
        request_context_.get(), group_water_level, {reporter_only, ordinary, mixed}, 1000, 100, plan));

    EXPECT_EQ(CacheReclaimer::FairWeightDimension::GROUP_BYTES, plan.weight_dimension);
    EXPECT_EQ(2, plan.effective_instance_count);
    EXPECT_EQ(1, plan.zero_weight_instance_count);
    ASSERT_EQ(2, plan.items.size());
    EXPECT_EQ("mixed", plan.items[0].instance_id);
    EXPECT_EQ(80, plan.items[0].weight);
    EXPECT_EQ(160, plan.items[0].raw_batch_size);
    EXPECT_EQ("ordinary", plan.items[1].instance_id);
    EXPECT_EQ(20, plan.items[1].weight);
    EXPECT_EQ(40, plan.items[1].raw_batch_size);

    CacheReclaimer::WaterLevelExceed multi_type_water_level;
    multi_type_water_level.SetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_NFS, true);
    multi_type_water_level.SetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE, true);
    ASSERT_TRUE(cache_reclaimer_->BuildFairReclaimPlan(
        request_context_.get(), multi_type_water_level, {reporter_only, ordinary, mixed}, 1000, 100, plan));
    EXPECT_EQ(CacheReclaimer::FairWeightDimension::STORAGE_TYPE_BYTES, plan.weight_dimension);
    EXPECT_EQ(2, plan.effective_instance_count);
    EXPECT_EQ(1, plan.zero_weight_instance_count);
    ASSERT_EQ(2, plan.items.size());
    EXPECT_EQ("mixed", plan.items[0].instance_id);
    EXPECT_EQ(80, plan.items[0].weight);
    EXPECT_EQ("ordinary", plan.items[1].instance_id);
    EXPECT_EQ(20, plan.items[1].weight);

    CacheReclaimer::WaterLevelExceed reporter_type_water_level;
    reporter_type_water_level.SetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, true);
    EXPECT_FALSE(cache_reclaimer_->BuildFairReclaimPlan(
        request_context_.get(), reporter_type_water_level, {reporter_only, mixed}, 1000, 100, plan));
    EXPECT_EQ(CacheReclaimer::FairWeightDimension::STORAGE_TYPE_BYTES, plan.weight_dimension);
    EXPECT_EQ(2, plan.zero_weight_instance_count);
}

TEST_F(CacheReclaimerTest, TestBuildFairPlanUsesPerInstanceKeyCountWeight) {
    const auto key_heavy = InstanceInfoFactory();
    key_heavy->set_instance_id("key_heavy");
    const auto byte_heavy = InstanceInfoFactory();
    byte_heavy->set_instance_id("byte_heavy");
    AddMetaIndexerForInstance(key_heavy->instance_id(), 20, 80);
    AddMetaIndexerForInstance(byte_heavy->instance_id(), 80, 20);

    CacheReclaimer::WaterLevelExceed water_level;
    water_level.SetGroupKeysWaterLevelExceed(true);
    CacheReclaimer::FairReclaimPlan plan;
    ASSERT_TRUE(cache_reclaimer_->BuildFairReclaimPlan(
        request_context_.get(), water_level, {byte_heavy, key_heavy}, 1000, 100, plan));

    EXPECT_EQ(CacheReclaimer::FairWeightDimension::GROUP_KEYS, plan.weight_dimension);
    ASSERT_EQ(2, plan.items.size());
    EXPECT_EQ("key_heavy", plan.items[0].instance_id);
    EXPECT_EQ(80, plan.items[0].weight);
    EXPECT_EQ(160, plan.items[0].raw_batch_size);
    EXPECT_EQ(1600, plan.items[0].raw_sampling_size);
    EXPECT_EQ("byte_heavy", plan.items[1].instance_id);
    EXPECT_EQ(20, plan.items[1].weight);
    EXPECT_EQ(40, plan.items[1].raw_batch_size);
    EXPECT_EQ(400, plan.items[1].raw_sampling_size);
}

TEST_F(CacheReclaimerTest, TestBuildFairPlanHonorsWeightDimensionPriority) {
    const auto nfs_heavy = InstanceInfoFactory();
    nfs_heavy->set_instance_id("nfs_heavy");
    const auto total_bytes_heavy = InstanceInfoFactory();
    total_bytes_heavy->set_instance_id("total_bytes_heavy");
    AddMetaIndexerForInstance(nfs_heavy->instance_id(), 80, 100);
    auto total_bytes_indexer = AddMetaIndexerForInstance(total_bytes_heavy->instance_id(), 20, 1);
    total_bytes_indexer->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE, 180);

    CacheReclaimer::WaterLevelExceed all_dimensions;
    all_dimensions.SetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_NFS, true);
    all_dimensions.SetGroupBytesWaterLevelExceed(true);
    all_dimensions.SetGroupKeysWaterLevelExceed(true);
    CacheReclaimer::FairReclaimPlan plan;
    ASSERT_TRUE(cache_reclaimer_->BuildFairReclaimPlan(
        request_context_.get(), all_dimensions, {total_bytes_heavy, nfs_heavy}, 100, 10, plan));
    EXPECT_EQ(CacheReclaimer::FairWeightDimension::STORAGE_TYPE_BYTES, plan.weight_dimension);
    ASSERT_EQ(2, plan.items.size());
    EXPECT_EQ("nfs_heavy", plan.items[0].instance_id);
    EXPECT_EQ(80, plan.items[0].weight);
    EXPECT_EQ("total_bytes_heavy", plan.items[1].instance_id);
    EXPECT_EQ(20, plan.items[1].weight);

    CacheReclaimer::WaterLevelExceed group_dimensions;
    group_dimensions.SetGroupBytesWaterLevelExceed(true);
    group_dimensions.SetGroupKeysWaterLevelExceed(true);
    ASSERT_TRUE(cache_reclaimer_->BuildFairReclaimPlan(
        request_context_.get(), group_dimensions, {nfs_heavy, total_bytes_heavy}, 100, 10, plan));
    EXPECT_EQ(CacheReclaimer::FairWeightDimension::GROUP_BYTES, plan.weight_dimension);
    ASSERT_EQ(2, plan.items.size());
    EXPECT_EQ("total_bytes_heavy", plan.items[0].instance_id);
    EXPECT_EQ(200, plan.items[0].weight);
    EXPECT_EQ("nfs_heavy", plan.items[1].instance_id);
    EXPECT_EQ(80, plan.items[1].weight);
}

TEST_F(CacheReclaimerTest, TestBuildFairPlanUsesExceededStorageTypeAndSkipsZeroWeight) {
    const auto large_nfs = InstanceInfoFactory();
    large_nfs->set_instance_id("large_nfs");
    const auto small_nfs = InstanceInfoFactory();
    small_nfs->set_instance_id("small_nfs");
    const auto mooncake_only = InstanceInfoFactory();
    mooncake_only->set_instance_id("mooncake_only");

    auto large_indexer = AddMetaIndexerForInstance(large_nfs->instance_id(), 80);
    auto small_indexer = AddMetaIndexerForInstance(small_nfs->instance_id(), 20);
    auto mooncake_indexer = AddMetaIndexerForInstance(mooncake_only->instance_id(), 0);
    large_indexer->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE, 1);
    small_indexer->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE, 1000);
    mooncake_indexer->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE, 10000);

    CacheReclaimer::WaterLevelExceed water_level;
    water_level.SetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_NFS, true);
    CacheReclaimer::FairReclaimPlan plan;
    ASSERT_TRUE(cache_reclaimer_->BuildFairReclaimPlan(
        request_context_.get(), water_level, {small_nfs, mooncake_only, large_nfs}, 1000, 100, plan));

    EXPECT_EQ(CacheReclaimer::FairWeightDimension::STORAGE_TYPE_BYTES, plan.weight_dimension);
    EXPECT_EQ(2, plan.effective_instance_count);
    EXPECT_EQ(1, plan.zero_weight_instance_count);
    ASSERT_EQ(2, plan.items.size());
    EXPECT_EQ("large_nfs", plan.items[0].instance_id);
    EXPECT_EQ(80, plan.items[0].weight);
    EXPECT_EQ("small_nfs", plan.items[1].instance_id);
    EXPECT_EQ(20, plan.items[1].weight);
}

TEST_F(CacheReclaimerTest, TestBuildFairPlanAllowsLargeGroupBudgetAndKeepsConfiguredRequestLimits) {
    std::vector<std::shared_ptr<const InstanceInfo>> many_instances;
    many_instances.reserve(66);
    for (std::size_t i = 0; i != 66; ++i) {
        auto instance = InstanceInfoFactory();
        instance->set_instance_id("instance_" + std::to_string(i));
        AddMetaIndexerForInstance(instance->instance_id(), 1);
        many_instances.push_back(instance);
    }

    CacheReclaimer::WaterLevelExceed water_level;
    water_level.SetGroupBytesWaterLevelExceed(true);
    CacheReclaimer::FairReclaimPlan plan;
    ASSERT_TRUE(
        cache_reclaimer_->BuildFairReclaimPlan(request_context_.get(), water_level, many_instances, 1000, 100, plan));
    EXPECT_EQ(66000, plan.group_sampling_size);
    EXPECT_EQ(6600, plan.group_batch_size);
    ASSERT_EQ(66, plan.items.size());
    for (const auto &item : plan.items) {
        EXPECT_EQ(1000, item.sampling_size);
        EXPECT_EQ(100, item.batch_size);
    }

    meta_indexers_by_instance[many_instances.front()->instance_id()]->SetStorageUsageByType(
        DataStorageType::DATA_STORAGE_TYPE_NFS, std::numeric_limits<std::uint64_t>::max());
    ASSERT_TRUE(
        cache_reclaimer_->BuildFairReclaimPlan(request_context_.get(), water_level, many_instances, 1000, 100, plan));
    ASSERT_EQ(1, plan.items.size());
    EXPECT_EQ("instance_0", plan.items.front().instance_id);
    EXPECT_GT(plan.items.front().raw_batch_size, 100);
    EXPECT_GT(plan.items.front().raw_sampling_size, 1000);
    EXPECT_EQ(100, plan.items.front().batch_size);
    EXPECT_EQ(1000, plan.items.front().sampling_size);
    EXPECT_EQ(10, plan.items.front().sampling_size / plan.items.front().batch_size);
    EXPECT_EQ(1, plan.capped_item_count);

    const auto dominant = InstanceInfoFactory();
    dominant->set_instance_id("dominant");
    const auto tiny = InstanceInfoFactory();
    tiny->set_instance_id("tiny");
    AddMetaIndexerForInstance(dominant->instance_id(), std::numeric_limits<std::uint64_t>::max());
    AddMetaIndexerForInstance(tiny->instance_id(), 1);
    ASSERT_TRUE(cache_reclaimer_->BuildFairReclaimPlan(
        request_context_.get(), water_level, {dominant, tiny}, 65535, 100, plan));
    ASSERT_EQ(1, plan.items.size());
    EXPECT_GT(plan.items.front().raw_sampling_size, CacheReclaimer::kSizeLimit - 1);
    EXPECT_EQ(100, plan.items.front().batch_size);
    EXPECT_EQ(CacheReclaimer::kSizeLimit - 1, plan.items.front().sampling_size);
}

TEST_F(CacheReclaimerTest, TestBuildFairPlanNormalizesSamplingAndDoesNotForceMinimumBatch) {
    const auto dominant = InstanceInfoFactory();
    dominant->set_instance_id("dominant");
    const auto tiny = InstanceInfoFactory();
    tiny->set_instance_id("tiny");
    AddMetaIndexerForInstance(dominant->instance_id(), 1000);
    AddMetaIndexerForInstance(tiny->instance_id(), 1);

    CacheReclaimer::WaterLevelExceed water_level;
    water_level.SetGroupBytesWaterLevelExceed(true);
    CacheReclaimer::FairReclaimPlan plan;
    ASSERT_TRUE(
        cache_reclaimer_->BuildFairReclaimPlan(request_context_.get(), water_level, {dominant, tiny}, 1, 1, plan));
    EXPECT_EQ(2, plan.effective_instance_count);
    ASSERT_EQ(1, plan.items.size());
    EXPECT_EQ("dominant", plan.items.front().instance_id);
    EXPECT_EQ(2, plan.items.front().raw_batch_size);
    EXPECT_EQ(1, plan.items.front().batch_size);

    ASSERT_TRUE(
        cache_reclaimer_->BuildFairReclaimPlan(request_context_.get(), water_level, {dominant, tiny}, 100, 500, plan));
    EXPECT_TRUE(plan.sampling_size_normalized);
    EXPECT_EQ(500, plan.normalized_sampling_size);
    EXPECT_EQ(plan.group_batch_size, plan.group_sampling_size);
    for (const auto &item : plan.items) {
        EXPECT_GE(item.sampling_size, item.batch_size);
    }
}

TEST_F(CacheReclaimerTest, TestBuildFairPlanRejectsZeroAndOverflowingGroupBudgets) {
    const auto first = InstanceInfoFactory();
    first->set_instance_id("first");
    AddMetaIndexerForInstance(first->instance_id(), 1);

    CacheReclaimer::WaterLevelExceed water_level;
    water_level.SetGroupBytesWaterLevelExceed(true);
    CacheReclaimer::FairReclaimPlan plan;
    EXPECT_FALSE(cache_reclaimer_->BuildFairReclaimPlan(request_context_.get(), water_level, {first}, 0, 1, plan));
    EXPECT_FALSE(cache_reclaimer_->BuildFairReclaimPlan(request_context_.get(), water_level, {first}, 1, 0, plan));

    const auto second = InstanceInfoFactory();
    second->set_instance_id("second");
    AddMetaIndexerForInstance(second->instance_id(), 1);
    constexpr std::size_t kMaxSize = std::numeric_limits<std::size_t>::max();
    EXPECT_FALSE(cache_reclaimer_->BuildFairReclaimPlan(
        request_context_.get(), water_level, {first, second}, kMaxSize, kMaxSize, plan));
    EXPECT_FALSE(cache_reclaimer_->BuildFairReclaimPlan(
        request_context_.get(), water_level, {first, second}, kMaxSize, 1, plan));
}

TEST_F(CacheReclaimerTest, TestWaterLevelCreditsUseSaturatingSubtraction) {
    EXPECT_EQ(0, CacheReclaimer::SaturatingSub(1, 2));
    EXPECT_EQ(0, CacheReclaimer::SaturatingSub(0, std::numeric_limits<std::uint64_t>::max()));
    EXPECT_EQ(3, CacheReclaimer::SaturatingSub(5, 2));

    const auto instance_group = InstanceGroupFactory();
    instance_group->quota_.set_capacity(100);
    instance_group->quota_.quota_config_.clear();
    QuotaConfig nfs_quota;
    nfs_quota.set_storage_type(DataStorageType::DATA_STORAGE_TYPE_NFS);
    nfs_quota.set_capacity(100);
    instance_group->quota_.quota_config_.push_back(nfs_quota);
    instance_group->cache_config_->reclaim_strategy_->trigger_strategy_.set_used_percentage(0.8);
    dummy_meta_indexer->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 90);
    key_count = 79;
    max_key_count = 100;

    CacheReclaimer::BytesByStorageType credit{};
    credit[ToIndex(DataStorageType::DATA_STORAGE_TYPE_NFS)] = 20;
    cache_reclaimer_->credited_delete_bytes_by_group_[instance_group->name()] = credit;
    cache_reclaimer_->predicted_deleted_keys_by_group_[instance_group->name()] =
        std::numeric_limits<std::uint64_t>::max();
    cache_reclaimer_->job_state_flag_ = true;
    const auto water_level = cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                                                   instance_group->name(),
                                                                   instance_group->quota(),
                                                                   instance_group->cache_config()->reclaim_strategy(),
                                                                   instance_infos);
    ASSERT_NE(nullptr, water_level);
    EXPECT_FALSE(water_level->CheckGroupWaterLevelExceed());

    // A byte credit that saturates effective bytes at zero must not
    // suppress an independently exceeded key-count water level.
    credit[ToIndex(DataStorageType::DATA_STORAGE_TYPE_NFS)] = std::numeric_limits<std::uint64_t>::max();
    cache_reclaimer_->credited_delete_bytes_by_group_[instance_group->name()] = credit;
    cache_reclaimer_->predicted_deleted_keys_by_group_[instance_group->name()] = 0;
    key_count = 90;
    const auto key_water_level =
        cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                              instance_group->name(),
                                              instance_group->quota(),
                                              instance_group->cache_config()->reclaim_strategy(),
                                              instance_infos);
    ASSERT_NE(nullptr, key_water_level);
    EXPECT_TRUE(key_water_level->GetGeneralWaterLevelExceed());
    EXPECT_FALSE(key_water_level->GetGroupBytesWaterLevelExceed());
    EXPECT_TRUE(key_water_level->GetGroupKeysWaterLevelExceed());

    // The symmetric case must still evaluate byte usage when predicted
    // key credit saturates the effective key count at zero.
    credit.fill(0);
    cache_reclaimer_->credited_delete_bytes_by_group_[instance_group->name()] = credit;
    cache_reclaimer_->predicted_deleted_keys_by_group_[instance_group->name()] =
        std::numeric_limits<std::uint64_t>::max();
    const auto byte_water_level =
        cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                              instance_group->name(),
                                              instance_group->quota(),
                                              instance_group->cache_config()->reclaim_strategy(),
                                              instance_infos);
    ASSERT_NE(nullptr, byte_water_level);
    EXPECT_TRUE(byte_water_level->GetGeneralWaterLevelExceed());
    EXPECT_TRUE(byte_water_level->GetGroupBytesWaterLevelExceed());
    EXPECT_FALSE(byte_water_level->GetGroupKeysWaterLevelExceed());

    // A zero-capacity storage type is satisfied once its effective usage
    // has saturated to zero; otherwise credit could never stop eviction.
    instance_group->quota_.quota_config_.front().set_capacity(0);
    credit[ToIndex(DataStorageType::DATA_STORAGE_TYPE_NFS)] = std::numeric_limits<std::uint64_t>::max();
    cache_reclaimer_->credited_delete_bytes_by_group_[instance_group->name()] = credit;
    const auto zero_effective_usage =
        cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                              instance_group->name(),
                                              instance_group->quota(),
                                              instance_group->cache_config()->reclaim_strategy(),
                                              instance_infos);
    ASSERT_NE(nullptr, zero_effective_usage);
    EXPECT_FALSE(zero_effective_usage->CheckGroupWaterLevelExceed());
}

TEST_F(CacheReclaimerTest, TestSameGroupRechecksCreditBeforeSubmittingNextInstance) {
    cache_reclaimer_->job_state_flag_ = true;
    spe_submit_auto_complete = false;
    sample_reclaim_keys = {1};
    get_out_properties = {{{PROPERTY_LRU_TIME, "1"}}};
    batch_get_loc_out_maps = {CacheLocationMap{
        {"fifty_bytes",
         MakeCacheLocation("fifty_bytes",
                           CacheLocationStatus::CLS_SERVING,
                           DataStorageType::DATA_STORAGE_TYPE_NFS,
                           "nfs://store/key?size=50")},
    }};
    dummy_meta_indexer->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 60);

    const auto instance_1 = InstanceInfoFactory();
    const auto instance_2 = InstanceInfoFactory();
    instance_2->set_instance_id("same_group_second_instance");
    instance_infos = {instance_1, instance_2};

    const auto group = InstanceGroupFactory();
    group->quota_.set_capacity(100);
    group->cache_config_->reclaim_strategy_->trigger_strategy_.set_used_percentage(0.8);
    group->cache_config_->reclaim_strategy_->set_delay_before_delete_ms(1000);
    group->cache_config_->reclaim_strategy_->set_instance_reclaim_budget_policy(
        InstanceReclaimBudgetPolicy::FIXED_PER_INSTANCE);
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 1));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 1));

    const auto result = cache_reclaimer_->TryReclaimOnGroup(request_context_, group);
    EXPECT_TRUE(result.water_level_exceeded);
    EXPECT_TRUE(result.made_progress);
    EXPECT_EQ(1, SubmittedDelRequestCount());
    EXPECT_EQ(instance_1->instance_id(), SubmittedDelRequestsSnapshot().front().instance_id);
}

TEST_F(CacheReclaimerTest, TestRealLocalEventReportPrefixYieldsAcrossBoundedRounds) {
    const auto group = SetUpGroupLruScenario({"a"});
    auto *backend = UseRealLocalReclaimBackend("a", 5, true);
    cache_reclaimer_->sampling_size_.store(3);
    cache_reclaimer_->batching_size_.store(1);
    cache_reclaimer_->group_lru_config_.max_sampling_size = 3;
    EXPECT_EQ(0, cache_reclaimer_->get_cache_reclaimer_maintenance_touch_key_count_metrics());
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ(3, cache_reclaimer_->get_cache_reclaimer_maintenance_touch_key_count_metrics());
    EXPECT_TRUE(GroupLruSubmittedBlocks().empty());
    KeyVector order;
    ASSERT_EQ(EC_OK, backend->SampleReclaimKeys(nullptr, 3, order));
    EXPECT_EQ((KeyVector{4, 5, 6}), order);

    // The prefix exceeds the entire per-round budget. Rejected keys yield,
    // so the next round reaches ordinary cold data without a
    // persistent scan cursor or a larger scan cap.
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ(5, cache_reclaimer_->get_cache_reclaimer_maintenance_touch_key_count_metrics());
    const auto selected = GroupLruSubmittedBlocks();
    ASSERT_EQ(1, selected.size());
    EXPECT_EQ(6, selected[0].second);
    std::vector<int64_t> times;
    ASSERT_EQ(std::vector<ErrorCode>(7, EC_OK),
              backend->GetLastAccessTimesForMaintenance(nullptr, {1, 2, 3, 4, 5, 6, 7}, times));
    for (size_t i = 0; i < 5; ++i) {
        EXPECT_GT(times[i], (i + 1) * 100);
    }
    EXPECT_EQ(600, times[5]);
    EXPECT_EQ(700, times[6]);
}

TEST_F(CacheReclaimerTest, TestYoungOrphanWritesYieldToServingKeysAfterFailover) {
    // The new leader has no sessions for the previous leader's in-flight writes.
    SetUpReclaimer(std::make_shared<WriteLocationManager>());
    const auto group = SetUpGroupLruScenario({"a"});
    const auto now_us = TimestampUtil::GetCurrentTimeUs();
    UseRealLocalReclaimBackend("a", 0, false, [now_us](KeyType key) {
        return MakeCacheLocation("loc",
                                 key <= 3 ? CLS_WRITING : CLS_SERVING,
                                 DataStorageType::DATA_STORAGE_TYPE_NFS,
                                 "nfs://store/key?size=1",
                                 now_us);
    });
    cache_reclaimer_->sampling_size_.store(3);
    cache_reclaimer_->batching_size_.store(1);
    cache_reclaimer_->group_lru_config_.max_sampling_size = 3;

    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_TRUE(GroupLruSubmittedBlocks().empty());
    EXPECT_EQ(3, cache_reclaimer_->get_cache_reclaimer_maintenance_touch_key_count_metrics());
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ((std::vector<std::pair<std::string, std::int64_t>>{{"a", 4}}), GroupLruSubmittedBlocks());
}

TEST_F(CacheReclaimerTest, TestRealLocalOrdinaryRejectedPrefixYieldsAcrossBoundedRounds) {
    const auto group = SetUpGroupLruScenario({"a"});
    auto *backend = UseRealLocalReclaimBackend("a", 5);
    cache_reclaimer_->sampling_size_.store(3);
    cache_reclaimer_->batching_size_.store(1);
    cache_reclaimer_->group_lru_config_.max_sampling_size = 3;

    // Ordinary locations in CLS_DELETING must yield too, not keep blocking
    // the same cold prefix merely because they are not EventReport-only.
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ(3, cache_reclaimer_->get_cache_reclaimer_maintenance_touch_key_count_metrics());
    EXPECT_TRUE(GroupLruSubmittedBlocks().empty());
    KeyVector order;
    ASSERT_EQ(EC_OK, backend->SampleReclaimKeys(nullptr, 3, order));
    EXPECT_EQ((KeyVector{4, 5, 6}), order);

    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    const auto selected = GroupLruSubmittedBlocks();
    ASSERT_EQ(1, selected.size());
    EXPECT_EQ(6, selected[0].second);
    std::vector<int64_t> times;
    ASSERT_EQ(std::vector<ErrorCode>(7, EC_OK),
              backend->GetLastAccessTimesForMaintenance(nullptr, {1, 2, 3, 4, 5, 6, 7}, times));
    for (size_t i = 0; i < 5; ++i) {
        EXPECT_GT(times[i], (i + 1) * 100);
    }
    // Neither a selected victim nor an unscanned key is a maintenance touch.
    EXPECT_EQ(5, cache_reclaimer_->get_cache_reclaimer_maintenance_touch_key_count_metrics());
    EXPECT_EQ(600, times[5]);
    EXPECT_EQ(700, times[6]);
}

TEST_F(CacheReclaimerTest, PaceQuotaAndCooldownPreserveColdKeysForTheNextLruSample) {
    struct AdaptiveTestBackend : DummyBackend {
        using DummyBackend::DummyBackend;
        bool SupportsAdaptiveReclaim() const override { return true; }
    };
    dsm_->storage_map_["store"] = std::make_shared<AdaptiveTestBackend>(mr_);
    const auto group = SetUpGroupLruScenario({"a"});
    auto &admission = spe_->Deletes();
    auto *backend = UseRealLocalReclaimBackend("a", 0, false, [&](KeyType key) {
        const auto bytes = key == 1 ? admission.limits.reclaimer_per_group_type.bytes + 1 : 1;
        return MakeCacheLocation("loc",
                                 CLS_SERVING,
                                 DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL,
                                 "pace://store/" + std::to_string(key) + "?size=" + std::to_string(bytes));
    });
    cache_reclaimer_->sampling_size_.store(3);
    cache_reclaimer_->batching_size_.store(3);
    cache_reclaimer_->group_lru_config_.max_sampling_size = 3;

    DeleteDemand occupied;
    occupied.Add({"store", "storage/store", {1, admission.limits.reclaimer_per_group_type.bytes}});
    auto gc = admission.TryReserve(DeleteSource::GC, occupied);
    ASSERT_TRUE(gc);
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    std::vector<int64_t> times;
    ASSERT_EQ(std::vector<ErrorCode>(3, EC_OK), backend->GetLastAccessTimesForMaintenance(nullptr, {1, 2, 3}, times));
    EXPECT_GT(times[0], 100); // Key 1 exceeds even the empty cluster's hard limit.
    EXPECT_EQ(200, times[1]);
    EXPECT_EQ(300, times[2]);

    gc->Feedback("store", 60000);
    gc->Finish();
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    KeyVector order;
    ASSERT_EQ(EC_OK, backend->SampleReclaimKeys(nullptr, 2, order));
    EXPECT_EQ((KeyVector{2, 3}), order);
    ASSERT_EQ(std::vector<ErrorCode>(2, EC_OK), backend->GetLastAccessTimesForMaintenance(nullptr, {2, 3}, times));
    EXPECT_EQ((std::vector<int64_t>{200, 300}), times);

    // Reset the cooldown without depending on timer resolution.
    admission.SetPaused(true);
    admission.SetPaused(false);
    cache_reclaimer_->batching_size_.store(1);
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    const auto selected = GroupLruSubmittedBlocks();
    ASSERT_EQ(1u, selected.size());
    EXPECT_EQ(2, selected.front().second);
}

TEST_F(CacheReclaimerTest, GroupLruRefillsFromTheSampleWhenTheColdestClusterIsCoolingDown) {
    struct AdaptiveTestBackend : DummyBackend {
        using DummyBackend::DummyBackend;
        bool SupportsAdaptiveReclaim() const override { return true; }
    };
    dsm_->storage_map_["cooling"] = std::make_shared<AdaptiveTestBackend>(mr_);
    dsm_->storage_map_["ready"] = std::make_shared<AdaptiveTestBackend>(mr_);
    const auto group = SetUpGroupLruScenario({"a"});
    // Reuse key 3 from the first window, then read the next window once for keys 4 and 5.
    group->cache_config()->reclaim_strategy()->set_group_lru_location_read_batch_size(3);
    auto *local = UseRealLocalReclaimBackend("a", 0, false, [](KeyType key) {
        const std::string storage = key <= 3 ? "cooling" : "ready";
        return MakeCacheLocation("loc",
                                 CLS_SERVING,
                                 DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL,
                                 "pace://" + storage + "/" + std::to_string(key) + "?size=1");
    });
    DeleteDemand demand;
    demand.Add({"cooling", "storage/cooling", {1, 1}});
    auto gc = spe_->Deletes().TryReserve(DeleteSource::GC, demand);
    ASSERT_TRUE(gc);
    gc->Feedback("cooling", 60000);
    gc->Finish();

    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ((std::vector<std::pair<std::string, std::int64_t>>{{"a", 4}, {"a", 5}}), GroupLruSubmittedBlocks());
    EXPECT_EQ(2, cache_reclaimer_->get_cache_reclaimer_group_lru_selected_block_count_metrics());
    ExpectGroupLruReadMetrics(10, 6, 2);
    KeyVector order;
    ASSERT_EQ(EC_OK, local->SampleReclaimKeys(nullptr, 3, order));
    EXPECT_EQ((KeyVector{1, 2, 3}), order);
    std::vector<int64_t> times;
    ASSERT_EQ(std::vector<ErrorCode>(3, EC_OK), local->GetLastAccessTimesForMaintenance(nullptr, order, times));
    EXPECT_EQ((std::vector<int64_t>{100, 200, 300}), times);
}

TEST_F(CacheReclaimerTest, DisabledPacingPreservesColdKeysWhenRetryMemoryIsFull) {
    struct AdaptiveTestBackend : DummyBackend {
        using DummyBackend::DummyBackend;
        bool SupportsAdaptiveReclaim() const override { return true; }
    };
    dsm_->storage_map_["pace_store"] = std::make_shared<AdaptiveTestBackend>(mr_);
    const auto group = SetUpGroupLruScenario({"a"});
    group->set_adaptive_reclaim_enabled(false);
    auto *local = UseRealLocalReclaimBackend("a", 0, false, [](KeyType key) {
        if (key == 1) {
            return MakeCacheLocation(
                "loc", CLS_SERVING, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, "pace://pace_store/1?size=1");
        }
        return MakeCacheLocation("loc", CLS_SERVING, DataStorageType::DATA_STORAGE_TYPE_NFS, "nfs://store/key?size=1");
    });
    auto &admission = spe_->Deletes();
    DeleteDemand occupied;
    occupied.retry_bytes = admission.resources->memory_limit;
    auto gc = admission.TryReserve(DeleteSource::GC, occupied);
    ASSERT_TRUE(gc);

    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ((std::vector<std::pair<std::string, std::int64_t>>{{"a", 2}, {"a", 3}}), GroupLruSubmittedBlocks());
    KeyVector order;
    ASSERT_EQ(EC_OK, local->SampleReclaimKeys(nullptr, 1, order));
    EXPECT_EQ((KeyVector{1}), order);
    std::vector<int64_t> times;
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, local->GetLastAccessTimesForMaintenance(nullptr, {1}, times));
    EXPECT_EQ((std::vector<int64_t>{100}), times);
}

TEST_F(CacheReclaimerTest, GroupLruRefillsOnlyWholeKeysDeferredByPaceRetryMemory) {
    struct AdaptiveTestBackend : DummyBackend {
        using DummyBackend::DummyBackend;
        bool SupportsAdaptiveReclaim() const override { return true; }
    };
    dsm_->storage_map_["pace_store"] = std::make_shared<AdaptiveTestBackend>(mr_);
    const auto group = SetUpGroupLruScenario({"a"});
    auto &locations = group_lru_test_backends.at("a").locations;
    const auto pace = DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL;
    locations[1].emplace("pace", MakeCacheLocation("pace", CLS_SERVING, pace, "pace://pace_store/1?size=1"));
    locations[2] = {{"pace", MakeCacheLocation("pace", CLS_SERVING, pace, "pace://pace_store/2?size=1")}};
    auto &admission = spe_->Deletes();
    DeleteDemand occupied;
    occupied.retry_bytes = admission.resources->memory_limit;
    auto gc = admission.TryReserve(DeleteSource::GC, occupied);
    ASSERT_TRUE(gc);

    // Key 1 still has an eligible NFS Location. Only key 2 gives its place to key 3.
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ((std::vector<std::pair<std::string, std::int64_t>>{{"a", 1}, {"a", 3}}), GroupLruSubmittedBlocks());
    const auto requests = SubmittedDelRequestsSnapshot();
    ASSERT_EQ(2u, requests.size());
    EXPECT_EQ((std::vector<std::vector<std::string>>{{"loc"}}), requests.front().location_ids);
}

TEST_F(CacheReclaimerTest, TestGroupLruRefillRespectsReducedBudgetAfterReadFailure) {
    struct AdaptiveTestBackend : DummyBackend {
        using DummyBackend::DummyBackend;
        bool SupportsAdaptiveReclaim() const override { return true; }
    };
    dsm_->storage_map_["pace_store"] = std::make_shared<AdaptiveTestBackend>(mr_);
    const auto group = SetUpGroupLruScenario();
    group->cache_config()->reclaim_strategy()->set_group_lru_location_read_batch_size(4);
    auto &a = group_lru_test_backends.at("a");
    for (int key = 1; key <= 10; ++key) {
        a.times[key] = std::to_string(10 * key);
        if (key >= 2 && key <= 4) {
            a.locations[key] = {{"pace",
                                 MakeCacheLocation("pace",
                                                   CLS_SERVING,
                                                   DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL,
                                                   "pace://pace_store/" + std::to_string(key) + "?size=1")}};
        }
    }
    auto &b = group_lru_test_backends.at("b");
    b.times[1] = "45";
    b.location_error = EC_ERROR;
    auto &admission = spe_->Deletes();
    DeleteDemand occupied;
    occupied.retry_bytes = admission.resources->memory_limit;
    auto gc = admission.TryReserve(DeleteSource::GC, occupied);
    ASSERT_TRUE(gc);

    // A1 was accepted, A2..4 deferred. Losing B during refill reduces the total
    // budget from four to two, so only A5 can still be submitted.
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ((std::vector<std::pair<std::string, std::int64_t>>{{"a", 1}, {"a", 5}}), GroupLruSubmittedBlocks());
    ExpectGroupLruReadMetrics(20, 8, 3);
}

TEST_F(CacheReclaimerTest, TestGroupLruRefillUsesTrimmedColdCandidatesBeforeAdvancingCursor) {
    struct AdaptiveTestBackend : DummyBackend {
        using DummyBackend::DummyBackend;
        bool SupportsAdaptiveReclaim() const override { return true; }
    };
    dsm_->storage_map_["pace_store"] = std::make_shared<AdaptiveTestBackend>(mr_);
    const auto group = SetUpGroupLruScenario();
    group->cache_config()->reclaim_strategy()->set_max_slices_per_group(1);
    group->cache_config()->reclaim_strategy()->set_group_lru_location_read_batch_size(2);
    auto &a = group_lru_test_backends.at("a");
    for (int key = 1; key <= 10; ++key) {
        a.times[key] = std::to_string(10 * key);
    }
    a.locations[1] = {
        {"pace",
         MakeCacheLocation(
             "pace", CLS_SERVING, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, "pace://pace_store/1?size=1")}};
    auto &b = group_lru_test_backends.at("b");
    b.times[1] = "35";
    b.location_error = EC_ERROR;
    auto &admission = spe_->Deletes();
    DeleteDemand occupied;
    occupied.retry_bytes = admission.resources->memory_limit;
    auto gc = admission.TryReserve(DeleteSource::GC, occupied);
    ASSERT_TRUE(gc);

    // Window 0 selects A1, A2; Window 1 selects A3, then B1 fails and shrinks target
    // from 4 to 2, trimming A3. When A1 is deferred by retry memory at submission,
    // refill=1 must consume the already-checked colder A3 without advancing past it to A4.
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ((std::vector<std::pair<std::string, std::int64_t>>{{"a", 2}, {"a", 3}}), GroupLruSubmittedBlocks());
    ExpectGroupLruReadMetrics(20, 4, 3);
}

TEST_F(CacheReclaimerTest, TestGroupLruRefillDrainsTrimmedCandidatesThenContinuesWindowScan) {
    struct AdaptiveTestBackend : DummyBackend {
        using DummyBackend::DummyBackend;
        bool SupportsAdaptiveReclaim() const override { return true; }
    };
    dsm_->storage_map_["pace_store"] = std::make_shared<AdaptiveTestBackend>(mr_);
    const auto group = SetUpGroupLruScenario();
    group->cache_config()->reclaim_strategy()->set_max_slices_per_group(1);
    group->cache_config()->reclaim_strategy()->set_group_lru_location_read_batch_size(2);
    auto &a = group_lru_test_backends.at("a");
    for (int key = 1; key <= 10; ++key) {
        a.times[key] = std::to_string(10 * key);
    }
    for (int key : {1, 2}) {
        a.locations[key] = {{"pace",
                             MakeCacheLocation("pace",
                                               CLS_SERVING,
                                               DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL,
                                               "pace://pace_store/" + std::to_string(key) + "?size=1")}};
    }
    auto &b = group_lru_test_backends.at("b");
    b.times[1] = "35";
    b.location_error = EC_ERROR;
    auto &admission = spe_->Deletes();
    DeleteDemand occupied;
    occupied.retry_bytes = admission.resources->memory_limit;
    auto gc = admission.TryReserve(DeleteSource::GC, occupied);
    ASSERT_TRUE(gc);

    // Both A1 and A2 are deferred (refill=2): refill drains trimmed A3 first and then scans Window 2 for A4.
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ((std::vector<std::pair<std::string, std::int64_t>>{{"a", 3}, {"a", 4}}), GroupLruSubmittedBlocks());
    ExpectGroupLruReadMetrics(20, 6, 4);
}

TEST_F(CacheReclaimerTest, TestMaintenanceTouchCounterCountsOnlyExistingRejectedKeys) {
    SetUpGroupLruScenario({"a"});
    UseRealLocalReclaimBackend("a", 1);
    std::vector<std::vector<std::string>> location_ids;
    CacheReclaimer::BytesByStorageType bytes_by_type{};
    CacheReclaimer::CountsByStorageType counts_by_type{};
    std::uint64_t predicted_keys = 0;
    CacheReclaimer::AgeStats create_age_stats;
    const auto filter = [&](const KeyVector &keys) {
        return cache_reclaimer_->FilterLocIDImpl(request_context_.get(),
                                                 instance_infos.front(),
                                                 keys,
                                                 CacheReclaimer::WaterLevelExceed{},
                                                 location_ids,
                                                 bytes_by_type,
                                                 counts_by_type,
                                                 predicted_keys,
                                                 create_age_stats,
                                                 false,
                                                 true);
    };

    // Key 1 is rejected, key 2 is deletable, and key 99 is missing. Only
    // one of the two rejected keys actually exists and can be touched.
    ASSERT_TRUE(filter({1, 2, 99}));
    ASSERT_EQ(3, location_ids.size());
    EXPECT_TRUE(location_ids[0].empty());
    EXPECT_FALSE(location_ids[1].empty());
    EXPECT_TRUE(location_ids[2].empty());
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_maintenance_touch_key_count_metrics());
    ASSERT_TRUE(filter({2, 99}));
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_maintenance_touch_key_count_metrics());
    // Count successful touch operations, not distinct keys or deleted keys.
    ASSERT_TRUE(filter({1}));
    EXPECT_EQ(2, cache_reclaimer_->get_cache_reclaimer_maintenance_touch_key_count_metrics());
}

TEST_F(CacheReclaimerTest, TestGroupLruDefaultRatioExpandsSamplesWithoutChangingBatch) {
    const auto group = SetUpGroupLruScenario();
    cache_reclaimer_->group_lru_config_ = CacheReclaimerGroupLruConfig{};
    CacheReclaimer::WaterLevelExceed scope;
    scope.SetGroupBytesWaterLevelExceed(true);
    CacheReclaimer::GroupLruPlan plan;
    ASSERT_TRUE(cache_reclaimer_->BuildGroupLruPlan(
        request_context_.get(), group->name(), scope, instance_infos, 100, 100, plan));
    EXPECT_EQ(800, plan.sampling_size);
    EXPECT_EQ(200, plan.theoretical_batch_size);
    EXPECT_EQ(200, CacheReclaimer::GroupLruBatchSize(plan, plan.sampling_size));
    // Explicitly larger shared sampling baselines remain effective.
    ASSERT_TRUE(cache_reclaimer_->BuildGroupLruPlan(
        request_context_.get(), group->name(), scope, instance_infos, 2000, 100, plan));
    EXPECT_EQ(4000, plan.sampling_size);
    CacheReclaimer::FairReclaimPlan fair;
    ASSERT_TRUE(cache_reclaimer_->BuildFairReclaimPlan(request_context_.get(), scope, instance_infos, 100, 100, fair));
    EXPECT_EQ(200, fair.group_sampling_size);
    EXPECT_EQ(200, fair.group_batch_size);
}

TEST_F(CacheReclaimerTest, TestGroupLruSamplingRatioZeroAndOverflowRejected) {
    const auto group = SetUpGroupLruScenario();
    CacheReclaimer::WaterLevelExceed scope;
    scope.SetGroupKeysWaterLevelExceed(true);
    CacheReclaimer::GroupLruPlan plan;
    for (const auto ratio : {std::size_t{0}, std::numeric_limits<std::size_t>::max()}) {
        cache_reclaimer_->group_lru_config_.min_sampling_ratio = ratio;
        if (ratio == 0) {
            EXPECT_EQ(ErrorCode::EC_BADARGS, cache_reclaimer_->Start());
        }
        EXPECT_FALSE(cache_reclaimer_->BuildGroupLruPlan(
            request_context_.get(), group->name(), scope, instance_infos, 100, 2, plan));
    }
}

TEST_F(CacheReclaimerTest, TestGroupLruLargerSampleKeepsNewInstanceOutOfTopBatch) {
    const auto group = SetUpGroupLruScenario();
    // Equal configured baselines formerly selected the entire sample pool.
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 10));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 10));
    cache_reclaimer_->group_lru_config_.min_sampling_ratio = 5;
    const auto result = cache_reclaimer_->TryReclaimOnGroup(request_context_, group);
    ASSERT_TRUE(result.made_progress);
    const auto blocks = GroupLruSubmittedBlocks();
    // Each Instance supplies 32 distinct keys; at 5:1 select only 12 of 64,
    // not 20 based on the requested (partly duplicate) sample count of 100.
    ASSERT_EQ(12, blocks.size());
    for (const auto &[id, key] : blocks) {
        EXPECT_EQ("a", id);
        EXPECT_LE(key, 12);
    }
}

TEST_F(CacheReclaimerTest, TestEmptyLocalPartitionsDoNotDuplicateTheOnlyShard) {
    const auto group = SetUpGroupLruScenario({"a"});
    UseRealLocalReclaimBackend("a");
    cache_reclaimer_->group_lru_config_.min_sampling_ratio = 4;
    cache_reclaimer_->sampling_size_ = 1024;
    cache_reclaimer_->batching_size_ = 256;
    // Four partitions share one nonempty shard. Only its owner can return keys.
    ASSERT_EQ(4u, cache_reclaimer_->LocalPartitions(1024, 4));
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ(32u, cache_reclaimer_->get_cache_reclaimer_group_lru_sampled_key_count_metrics());
    ExpectGroupLruReadMetrics(32, 32, 1);
    const auto blocks = GroupLruSubmittedBlocks();
    ASSERT_EQ(8u, blocks.size());
    for (size_t i = 0; i < blocks.size(); ++i) {
        EXPECT_EQ(i + 1, blocks[i].second);
    }
}

TEST_F(CacheReclaimerTest, TestParallelLocalColdPrefixAndAlignedTail) {
    const auto group = SetUpGroupLruScenario({"a"});
    auto indexer = mim_->GetMetaIndexer("a");
    indexer->backend_manager_ = std::make_unique<MetaStorageBackendManager>();
    indexer->backend_manager_->persistent_backend_ = std::make_unique<MetaLocalBackend>();
    indexer->backend_manager_->recover_state_ = MetaStorageBackendManager::RecoverState::kRunning;
    cache_reclaimer_->group_lru_config_.min_sampling_ratio = 4;
    group->cache_config()->reclaim_strategy()->set_max_slices_per_group(6);
    cache_reclaimer_->batching_size_ = 1000;
    SetGroupLruKeys("a", 4000, 1);
    const auto driver = std::this_thread::get_id();
    std::atomic<size_t> worker_reads{0}, driver_reads{0}, worker_samples{0};
    group_lru_test_backends.at("a").sampling_hook = [&] {
        if (std::this_thread::get_id() != driver)
            ++worker_samples;
    };
    group_lru_location_read_hook = [&] {
        if (std::this_thread::get_id() == driver)
            ++driver_reads;
        else
            ++worker_reads;
    };
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ(4u, worker_samples.load());
    EXPECT_EQ((std::set<uint32_t>{0, 1, 2, 3}), group_lru_test_backends.at("a").partitions);
    EXPECT_GE(worker_reads.load(), 4u);
    EXPECT_EQ(1u, driver_reads.load());
    EXPECT_EQ(24u, group_lru_read_keys.back().size());
    ExpectGroupLruReadMetrics(4000, 1024, worker_reads + 1);
    const auto blocks = GroupLruSubmittedBlocks();
    ASSERT_EQ(1000u, blocks.size());
    for (size_t i = 0; i < blocks.size(); ++i)
        EXPECT_EQ(i + 2, blocks[i].second);
}

TEST_F(CacheReclaimerTest, TestParallelMandatoryPrefixReadsOnlyNeededKeys) {
    const auto group = SetUpGroupLruScenario({"a"});
    group->cache_config()->reclaim_strategy()->set_max_slices_per_group(4);
    cache_reclaimer_->group_lru_config_.min_sampling_ratio = 4;
    cache_reclaimer_->batching_size_ = 1000;
    cache_reclaimer_->sampling_size_per_task_ = 0;
    SetGroupLruKeys("a", 4000);
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    ExpectGroupLruReadMetrics(4000, 1000, 4);
    EXPECT_EQ(1000u, GroupLruSubmittedBlocks().size());
}

TEST_F(CacheReclaimerTest, TestParallelGroupCanSelectEveryVictimFromOneInstance) {
    const auto group = SetUpGroupLruScenario({"a", "b", "c", "d"});
    cache_reclaimer_->group_lru_config_.min_sampling_ratio = 4;
    cache_reclaimer_->batching_size_ = 64;
    cache_reclaimer_->sampling_size_per_task_ = 0;
    for (const auto &id : {"a", "b", "c", "d"}) {
        SetGroupLruKeys(id, 256);
        for (auto &[key, time] : group_lru_test_backends.at(id).times) {
            if (id[0] != 'a')
                time = std::to_string(key + 1000);
        }
    }
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    const auto blocks = GroupLruSubmittedBlocks();
    ASSERT_EQ(256u, blocks.size());
    for (size_t i = 0; i < blocks.size(); ++i)
        EXPECT_EQ(std::make_pair(std::string("a"), int64_t(i + 1)), blocks[i]);
    EXPECT_EQ((std::vector<std::string>{"a"}), group_lru_location_reads);
}

TEST_F(CacheReclaimerTest, TestParallelReadFailureDropsAllFragmentsOnce) {
    const auto group = SetUpGroupLruScenario({"a", "b"});
    cache_reclaimer_->group_lru_config_.min_sampling_ratio = 2;
    cache_reclaimer_->batching_size_ = 256;
    cache_reclaimer_->sampling_size_per_task_ = 0;
    SetGroupLruKeys("a", 512);
    SetGroupLruKeys("b", 512);
    group_lru_test_backends.at("a").short_location_result = true;
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    const auto blocks = GroupLruSubmittedBlocks();
    ASSERT_EQ(256u, blocks.size());
    for (const auto &block : blocks)
        EXPECT_EQ("b", block.first);
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_group_lru_failed_instance_count_metrics());
}

TEST_F(CacheReclaimerTest, TestParallelDeadlineKeepsOnlyFullyCheckedInstances) {
    const auto group = SetUpGroupLruScenario();
    cache_reclaimer_->group_lru_config_.min_sampling_ratio = 2;
    cache_reclaimer_->batching_size_ = 256;
    cache_reclaimer_->sampling_size_per_task_ = 0;
    cache_reclaimer_->future_timeout_ms_ = 150;
    SetGroupLruKeys("a", 512);
    SetGroupLruKeys("b", 64);
    auto &slow = group_lru_test_backends.at("a");
    for (auto &[key, time] : slow.times) {
        time = std::to_string(key + 1000);
    }
    slow.location_delay = std::chrono::milliseconds(220);
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    const auto blocks = GroupLruSubmittedBlocks();
    ASSERT_EQ(32u, blocks.size());
    for (const auto &block : blocks) {
        EXPECT_EQ("b", block.first);
    }
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_group_lru_failed_instance_count_metrics());
    EXPECT_EQ("a", cache_reclaimer_->GroupRotation(group->name()).timed_out_instance);
}

TEST_F(CacheReclaimerTest, TestGroupSliceLimitChangesOnNextRegistrySnapshot) {
    const auto original = SetUpGroupLruScenario();
    const auto peer = InstanceGroupFactory();
    peer->set_name("peer");
    const auto updated = InstanceGroupFactory();
    updated->set_version(original->version() + 1);
    for (const auto &group : {original, peer, updated}) {
        group->set_quota(original->quota());
        const auto &strategy = group->cache_config()->reclaim_strategy();
        strategy->set_instance_reclaim_budget_policy(InstanceReclaimBudgetPolicy::GROUP_LRU);
        strategy->set_group_lru_location_read_batch_size(1);
    }
    original->cache_config()->reclaim_strategy()->set_max_slices_per_group(1);
    peer->cache_config()->reclaim_strategy()->set_max_slices_per_group(2);
    updated->cache_config()->reclaim_strategy()->set_max_slices_per_group(6);
    instance_groups.push_back(peer);
    auto info = InstanceInfoFactory();
    info->set_instance_id("b");
    info->set_instance_group_name(peer->name());
    instance_infos[1] = info;
    for (const auto &id : {"a", "b"}) {
        SetGroupLruKeys(id, 1024);
        auto indexer = mim_->GetMetaIndexer(id);
        indexer->backend_manager_ = std::make_unique<MetaStorageBackendManager>();
        indexer->backend_manager_->persistent_backend_ = std::make_unique<MetaLocalBackend>();
        indexer->backend_manager_->recover_state_ = MetaStorageBackendManager::RecoverState::kRunning;
    }

    // Use one driver so worker contention cannot lower either group's configured limit.
    cache_reclaimer_->job_state_flag_ = false;
    cache_reclaimer_->group_lru_config_.cron_thread_count = 1;
    cache_reclaimer_->sampling_size_ = 1024;
    spe_submit_auto_complete = true;
    group_lru_test_backends.at("a").sampling_hook = [&] {
        // Replace the Registry entry between sampling and eligibility reads.
        std::lock_guard<std::mutex> lock(list_ins_group_mut);
        instance_groups.front() = updated;
    };
    std::thread::id reader;
    group_lru_location_read_hook = [&] {
        std::lock_guard<std::mutex> lock(group_lru_test_mutex);
        reader = std::this_thread::get_id();
    };
    std::map<std::string, std::vector<size_t>> partitions;
    spe_submit_accepted_callback = [&](const auto &request) {
        auto &seen = group_lru_test_backends.at(request.instance_id).partitions;
        partitions[request.instance_id].push_back(seen.size());
        // A two-key target with one-key windows only reads on the driver at K=1.
        EXPECT_EQ(seen.size() == 1, reader == std::this_thread::get_id());
        seen.clear();
        if (partitions["a"].size() == 2 && partitions["b"].size() == 2)
            cache_reclaimer_->Pause();
    };
    ASSERT_EQ(EC_OK, cache_reclaimer_->Start());
    const bool finished = WaitUntil([this] { return cache_reclaimer_->IsPaused(); }, std::chrono::seconds(3));
    cache_reclaimer_->Stop();
    cache_reclaimer_->HandleDelRes();
    ASSERT_TRUE(finished);
    EXPECT_EQ((std::vector<size_t>{1, 4}), partitions["a"]);
    EXPECT_EQ((std::vector<size_t>{2, 2}), partitions["b"]);
}

TEST_F(CacheReclaimerTest, TestBlockedGroupDoesNotDelayPeerOrReenter) {
    SetUpGroupLruScenario();
    auto info = InstanceInfoFactory();
    info->set_instance_id("b");
    info->set_instance_group_name("fast");
    instance_infos[1] = info;
    auto fast = InstanceGroupFactory();
    fast->set_name("fast");
    fast->quota_.set_capacity(100);
    fast->quota_.quota_config_.clear();
    fast->cache_config_->reclaim_strategy_->set_instance_reclaim_budget_policy(InstanceReclaimBudgetPolicy::GROUP_LRU);
    instance_groups.push_back(fast);
    rm_->instance_group_configs_[fast->name()] = fast;
    cache_reclaimer_->job_state_flag_ = false;
    cache_reclaimer_->sampling_size_per_task_ = 0;
    cache_reclaimer_->future_timeout_ms_ = 3000;
    spe_submit_auto_complete = true;
    std::promise<void> release;
    auto signal = release.get_future().share();
    std::atomic<int> blocked{0}, submitted{0};
    group_lru_test_backends.at("a").sampling_hook = [&] {
        ++blocked;
        signal.wait();
    };
    spe_submit_accepted_callback = [&](const auto &request) {
        if (request.instance_id == "b" && blocked.load()) {
            ++submitted;
        }
    };
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());
    const bool progressed = WaitUntil([&] { return submitted >= 2; });
    cache_reclaimer_->Pause();
    release.set_value();
    cache_reclaimer_->WaitForIdle();
    cache_reclaimer_->Stop();
    cache_reclaimer_->HandleDelRes();
    EXPECT_TRUE(progressed);
    EXPECT_EQ(1, blocked.load());
    for (const auto &request : SubmittedDelRequestsSnapshot()) {
        EXPECT_EQ("b", request.instance_id);
    }
    EXPECT_TRUE(cache_reclaimer_->delete_handlers_.empty());
    EXPECT_TRUE(cache_reclaimer_->pending_locations_.empty());
    EXPECT_TRUE(cache_reclaimer_->pending_quota_by_group_type_.empty());
    EXPECT_EQ(0, cache_reclaimer_->GetPredictedDeletedKeys("fast"));
}

TEST_F(CacheReclaimerTest, TestPauseDrainsInFlightGroupRefresh) {
    // Block ListInstanceGroup before the driver can claim its first Group.
    std::unique_lock<std::mutex> block_list(list_ins_group_mut);
    ASSERT_EQ(EC_OK, cache_reclaimer_->Start());
    ASSERT_TRUE(WaitUntil([this] {
        std::lock_guard<std::mutex> lock(cache_reclaimer_->schedule_mutex_);
        return cache_reclaimer_->refreshing_;
    }));

    cache_reclaimer_->Pause();
    auto idle = std::async(std::launch::async, [this] { cache_reclaimer_->WaitForIdle(); });
    EXPECT_EQ(std::future_status::timeout, idle.wait_for(std::chrono::milliseconds(10)));
    block_list.unlock();
    EXPECT_EQ(std::future_status::ready, idle.wait_for(std::chrono::seconds(1)));
    cache_reclaimer_->Stop();
    EXPECT_EQ(1, ListInstanceGroupCallCount());
}

TEST_F(CacheReclaimerTest, TestPauseDrainsLateSamplingReferencesAndRejectsOldAdmission) {
    auto &admission = spe_->Deletes();
    const auto old = admission.Generation();
    cache_reclaimer_->job_state_flag_ = true;
    std::promise<void> entered, release;
    auto go = release.get_future().share();
    auto captured = std::make_shared<int>(1);
    std::weak_ptr<int> weak = captured;
    auto task = cache_reclaimer_->SubmitSamplingTask([&, go, ref = std::move(captured)] {
        entered.set_value();
        go.wait();
        return CacheReclaimer::SamplingResult{};
    });
    entered.get_future().wait();
    admission.SetPaused(true);
    cache_reclaimer_->Pause();
    auto idle = std::async(std::launch::async, [&] {
        cache_reclaimer_->WaitForIdle();
        return weak.expired();
    });
    EXPECT_FALSE(weak.expired());
    EXPECT_EQ(std::future_status::timeout, idle.wait_for(std::chrono::milliseconds(10)));
    release.set_value();
    EXPECT_TRUE(idle.get());
    task.get();
    admission.SetPaused(false);
    const auto first_tick =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(cache_reclaimer_->sleep_interval_ms_.load());
    cache_reclaimer_->Resume();
    EXPECT_GE(cache_reclaimer_->next_refresh_, first_tick);
    auto demand = NonPaceDemand("group", DataStorageType::DATA_STORAGE_TYPE_NFS, 1, 1);
    DeleteBlockReason reason = DeleteBlockReason::Limit;
    EXPECT_FALSE(admission.TryReserve(DeleteSource::Reclaimer, demand, &reason, old));
    EXPECT_EQ(DeleteBlockReason::Inactive, reason);
    EXPECT_TRUE(admission.TryReserve(DeleteSource::Reclaimer, demand, nullptr, admission.Generation()));
}

TEST_F(CacheReclaimerTest, TestPruneDoesNotDropInFlightGroup) {
    auto &slots = cache_reclaimer_->slots_;
    slots["late"].in_flight = true;
    cache_reclaimer_->GroupRotation("late").instance_ids.push_back("a");
    cache_reclaimer_->PruneFairRotationStates({});
    ASSERT_EQ(1u, slots.count("late"));
    ASSERT_EQ(1u, cache_reclaimer_->group_lru_rotation_by_group_.count("late"));
    slots.at("late").in_flight = false;
    cache_reclaimer_->PruneFairRotationStates({});
    EXPECT_TRUE(slots.empty());
    EXPECT_TRUE(cache_reclaimer_->group_lru_rotation_by_group_.empty());
}

TEST_F(CacheReclaimerTest, TestGroupLruStopsAfterEnoughColdKeys) { CheckGroupLruReads(0, 1024, 1000); }

TEST_F(CacheReclaimerTest, TestGroupLruReadsAnotherBatchAfterRejections) { CheckGroupLruReads(100, 1280, 1000); }

TEST_F(CacheReclaimerTest, TestGroupLruLowEligibilityDoesNotScaleBudgetTwice) { CheckGroupLruReads(3600, 4000, 400); }

TEST_F(CacheReclaimerTest, TestGroupLruAllIneligibleSkipsAdmission) {
    CheckGroupLruReads(4000, 4000, 0);
    EXPECT_TRUE(HasNoSubmittedDelRequests());
}

TEST_F(CacheReclaimerTest, TestGroupLruUsesActualDistinctSamplesForBudget) {
    const auto group = SetUpGroupLruScenario({"a"});
    group->cache_config()->reclaim_strategy()->set_max_slices_per_group(4);
    cache_reclaimer_->group_lru_config_.min_sampling_ratio = 4;
    cache_reclaimer_->batching_size_ = 1000;
    cache_reclaimer_->sampling_size_per_task_ = 0;
    SetGroupLruKeys("a", 3200);
    auto &keys = group_lru_test_backends.at("a").keys;
    for (int i = 1; i <= 400; ++i) {
        keys.push_back(i);
    }
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ(3600, cache_reclaimer_->get_cache_reclaimer_group_lru_sampled_key_count_metrics());
    ExpectGroupLruReadMetrics(3200, 800, 4);
    ASSERT_EQ(4, group_lru_read_keys.size());
    EXPECT_EQ(800, GroupLruSubmittedBlocks().size());
}

TEST_F(CacheReclaimerTest, TestGroupLruStopsWithinInterleavedWindow) {
    const auto group = SetUpGroupLruScenario({"a", "b", "c"});
    auto &rotation = cache_reclaimer_->group_lru_rotation_by_group_[group->name()];
    rotation.instance_ids = {"c", "a", "b"};
    rotation.prioritize_location_waiter = true;
    cache_reclaimer_->sampling_size_ = 2;
    cache_reclaimer_->batching_size_ = 1;
    SetGroupLruKeys("a", 2, 1);
    SetGroupLruKeys("b", 1);
    SetGroupLruKeys("c", 1);
    group_lru_test_backends.at("c").times[1] = "3";
    // A1 (rejected), B1, A2, C1. A2 cannot overtake B1, and the warm waiter C needs no read.
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ((std::vector<std::string>{"a", "b"}), group_lru_location_reads);
    EXPECT_EQ((std::vector<KeyVector>{{1, 2}, {1}}), group_lru_read_keys);
    ExpectGroupLruReadMetrics(4, 3, 2);
    EXPECT_EQ((std::vector<std::pair<std::string, std::int64_t>>{{"b", 1}, {"a", 2}}), GroupLruSubmittedBlocks());
    EXPECT_EQ(3, cache_reclaimer_->get_cache_reclaimer_group_lru_collected_instance_count_metrics());
    EXPECT_EQ(0, cache_reclaimer_->get_cache_reclaimer_group_lru_partial_plan_count_metrics());
}

TEST_F(CacheReclaimerTest, TestGroupLruWaiterEntersRequiredPrefixAfterRejections) {
    const auto group = SetUpGroupLruScenario({"a", "b", "c"});
    auto &rotation = cache_reclaimer_->group_lru_rotation_by_group_[group->name()];
    rotation.instance_ids = {"b", "a", "c"};
    rotation.prioritize_location_waiter = true;
    cache_reclaimer_->sampling_size_ = 4;
    cache_reclaimer_->sampling_size_per_task_ = 0;
    SetGroupLruKeys("a", 4, 2);
    group_lru_test_backends.at("b").keys.resize(2);
    group_lru_test_backends.at("c").keys.resize(2);
    group_lru_test_backends.at("c").times[1] = "5";

    // A1..4 initially fill the required prefix. Rejecting A1 and A2 brings C1 and B1
    // into it. Read the waiter B first, but still submit C1 before B1.
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ((std::vector<std::string>{"a", "b", "c"}), group_lru_location_reads);
    EXPECT_EQ((std::vector<std::pair<std::string, std::int64_t>>{{"a", 3}, {"a", 4}, {"c", 1}, {"b", 1}}),
              GroupLruSubmittedBlocks());
}

TEST_F(CacheReclaimerTest, TestGroupLruCandidatePoolBoundsWindowSize) {
    using Pool = CacheReclaimer::GroupLruCandidatePool;
    EXPECT_EQ(256u, Pool(0, 4).window_size);
    EXPECT_EQ(1u, Pool(1, 4).window_size);
    EXPECT_EQ(65536u, Pool(std::numeric_limits<std::size_t>::max(), 4).window_size);
}

TEST_F(CacheReclaimerTest, TestGroupLruInterleavedWindowsMatchFullFilter) {
    const auto group = SetUpGroupLruScenario();
    group->cache_config()->reclaim_strategy()->set_max_slices_per_group(1);
    cache_reclaimer_->sampling_size_per_task_ = 0;
    SetGroupLruKeys("a", 400, 17);
    SetGroupLruKeys("b", 400, 3);
    CacheReclaimer::WaterLevelExceed scope;
    scope.SetGroupBytesWaterLevelExceed(true);
    CacheReclaimer::GroupLruPlan plan;
    ASSERT_TRUE(cache_reclaimer_->BuildGroupLruPlan(
        request_context_.get(), group->name(), scope, instance_infos, 400, 200, plan));
    const auto &strategy = group->cache_config()->reclaim_strategy();
    CacheReclaimer::GroupLruCandidatePool pool(strategy->group_lru_location_read_batch_size(),
                                               strategy->max_slices_per_group());
    const auto &selected = pool.selected;
    ASSERT_TRUE(cache_reclaimer_->CollectGroupLruCandidates(request_context_, scope, plan, pool));
    EXPECT_EQ(400, pool.stats.target);
    EXPECT_EQ(800, pool.stats.unique_sampled_keys);
    EXPECT_EQ(512, pool.stats.eligibility_read_keys);
    EXPECT_EQ(4, pool.stats.eligibility_read_batches);
    EXPECT_EQ((std::vector<std::string>{"a", "b", "a", "b"}), group_lru_location_reads);
    ASSERT_EQ(400, selected.size());
    // Timestamp equals key. Resolve ties by Instance, then skip the protected prefixes.
    std::size_t pos = 0;
    for (int key = 1; key <= 400 && pos < selected.size(); ++key) {
        for (std::size_t i = 0; i < plan.items.size() && pos < selected.size(); ++i) {
            if (group_lru_test_backends.at(plan.items[i].instance_info->instance_id()).locations.count(key)) {
                EXPECT_EQ(i, selected[pos].candidate.instance_index);
                EXPECT_EQ(key, selected[pos].candidate.block_key);
                ++pos;
            }
        }
    }
    EXPECT_EQ(selected.size(), pos);

    // A larger window coalesces interleaved reads without changing the cold prefix.
    strategy->set_group_lru_location_read_batch_size(512);
    group_lru_location_reads.clear();
    CacheReclaimer::GroupLruCandidatePool larger(strategy->group_lru_location_read_batch_size(),
                                                 strategy->max_slices_per_group());
    ASSERT_TRUE(cache_reclaimer_->CollectGroupLruCandidates(request_context_, scope, plan, larger));
    EXPECT_EQ((std::vector<std::string>{"a", "b"}), group_lru_location_reads);
    EXPECT_EQ(512, larger.stats.eligibility_read_keys);
    EXPECT_EQ(2, larger.stats.eligibility_read_batches);
    ASSERT_EQ(selected.size(), larger.selected.size());
    for (std::size_t i = 0; i < selected.size(); ++i) {
        EXPECT_EQ(selected[i].candidate.instance_index, larger.selected[i].candidate.instance_index);
        EXPECT_EQ(selected[i].candidate.block_key, larger.selected[i].candidate.block_key);
    }
}

TEST_F(CacheReclaimerTest, TestGroupLruLateReadFailureDropsOnlyFailedInstance) {
    const auto group = SetUpGroupLruScenario();
    group->cache_config()->reclaim_strategy()->set_max_slices_per_group(1);
    cache_reclaimer_->sampling_size_ = 400;
    cache_reclaimer_->batching_size_ = 200;
    SetGroupLruKeys("a", 400);
    SetGroupLruKeys("b", 400);
    // Equal timestamps interleave A and B across windows. Reject A's second
    // batch after its first 128 keys have already been selected.
    group_lru_location_read_hook = [] { group_lru_test_backends.at("a").short_location_result = true; };
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ((std::vector<std::string>{"a", "b", "a", "b"}), group_lru_location_reads);
    // Count both reads for A, even though its failed second batch invalidates its first.
    ExpectGroupLruReadMetrics(800, 512, 4);
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_group_lru_failed_instance_count_metrics());
    EXPECT_EQ(256, cache_reclaimer_->get_cache_reclaimer_group_lru_candidate_count_metrics());
    const auto blocks = GroupLruSubmittedBlocks();
    ASSERT_EQ(200, blocks.size());
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        EXPECT_EQ("b", blocks[i].first);
        EXPECT_EQ(i + 1, blocks[i].second);
    }
    EXPECT_FALSE(cache_reclaimer_->group_lru_rotation_by_group_.at(group->name()).timed_out_instance);
}

TEST_F(CacheReclaimerTest, TestGroupLruEffectiveCandidatesPreserveOneKeyProgress) {
    const auto group = SetUpGroupLruScenario({"a"});
    auto &backend = group_lru_test_backends.at("a");
    backend.keys = {1, 1, 2, 3};
    backend.locations.erase(2);
    backend.locations.erase(3);
    cache_reclaimer_->group_lru_config_.min_sampling_ratio = 10;
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    const auto blocks = GroupLruSubmittedBlocks();
    ASSERT_EQ(1, blocks.size());
    EXPECT_EQ(1, blocks.front().second);
}

TEST_F(CacheReclaimerTest, TestGroupLruLocalSamplerUsesOneTaskPerInstance) {
    const auto group = SetUpGroupLruScenario();
    cache_reclaimer_->group_lru_config_.min_sampling_ratio = 10;
    for (const auto &id : {"a", "b"}) {
        auto &indexer = meta_indexers_by_instance.at(id);
        indexer->backend_manager_ = std::make_unique<MetaStorageBackendManager>();
        indexer->backend_manager_->persistent_backend_ = std::make_unique<MetaLocalBackend>();
        ASSERT_TRUE(indexer->PreferSingleTaskReclaimSampling());
    }
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ(1, group_lru_test_backends.at("a").sampling_calls);
    EXPECT_EQ(1, group_lru_test_backends.at("b").sampling_calls);
}

TEST_F(CacheReclaimerTest, TestGroupLruSamplingCombinesBaseAndKeyWeightsNotBytes) {
    const auto group = SetUpGroupLruScenario();
    AddMetaIndexerForInstance("a", 10000, 1);
    AddMetaIndexerForInstance("b", 100, 9);
    CacheReclaimer::WaterLevelExceed scope;
    scope.SetGroupBytesWaterLevelExceed(true);
    CacheReclaimer::GroupLruPlan plan;
    ASSERT_TRUE(cache_reclaimer_->BuildGroupLruPlan(
        request_context_.get(), group->name(), scope, instance_infos, 100, 10, plan));
    ASSERT_EQ(2, plan.items.size());
    EXPECT_EQ("a", plan.items[0].instance_info->instance_id());
    EXPECT_EQ(60, plan.items[0].sampling_size);
    EXPECT_EQ(140, plan.items[1].sampling_size);
    EXPECT_EQ(200, plan.sampling_size);
    EXPECT_EQ(20, CacheReclaimer::GroupLruBatchSize(plan, plan.sampling_size));
    EXPECT_EQ(6, CacheReclaimer::GroupLruBatchSize(plan, 60));
    EXPECT_EQ(1, CacheReclaimer::GroupLruBatchSize(plan, 1));
    EXPECT_EQ(0, CacheReclaimer::GroupLruBatchSize(plan, 0));
    AddMetaIndexerForInstance("a", 10000, 0);
    AddMetaIndexerForInstance("b", 100, 0);
    ASSERT_TRUE(cache_reclaimer_->BuildGroupLruPlan(
        request_context_.get(), group->name(), scope, instance_infos, 100, 10, plan));
    EXPECT_EQ(100, plan.items[0].sampling_size);
    EXPECT_EQ(100, plan.items[1].sampling_size);
}

TEST_F(CacheReclaimerTest, TestGroupLruPlanZeroOverflowAndClamping) {
    const auto group = SetUpGroupLruScenario();
    CacheReclaimer::WaterLevelExceed scope;
    scope.SetGroupKeysWaterLevelExceed(true);
    CacheReclaimer::GroupLruPlan plan;
    for (const auto &[sampling, batch] :
         std::vector<std::pair<std::size_t, std::size_t>>{{0, 10},
                                                          {10, 0},
                                                          {std::numeric_limits<std::size_t>::max(), 1},
                                                          {1, std::numeric_limits<std::size_t>::max()}}) {
        EXPECT_FALSE(cache_reclaimer_->BuildGroupLruPlan(
            request_context_.get(), group->name(), scope, instance_infos, sampling, batch, plan));
    }
    ASSERT_TRUE(
        cache_reclaimer_->BuildGroupLruPlan(request_context_.get(), group->name(), scope, instance_infos, 1, 10, plan));
    EXPECT_EQ(20, plan.sampling_size);
    EXPECT_EQ(20, CacheReclaimer::GroupLruBatchSize(plan, plan.sampling_size));
    cache_reclaimer_->group_lru_config_.max_sampling_size = 0;
    EXPECT_FALSE(cache_reclaimer_->BuildGroupLruPlan(
        request_context_.get(), group->name(), scope, instance_infos, 100, 10, plan));
    cache_reclaimer_->group_lru_config_.max_sampling_size = 200000;
    instance_infos.resize(1);
    ASSERT_TRUE(cache_reclaimer_->BuildGroupLruPlan(
        request_context_.get(), group->name(), scope, instance_infos, 100000, 10000, plan));
    EXPECT_EQ((1u << 16) - 1, plan.sampling_size);
    EXPECT_EQ(6553, CacheReclaimer::GroupLruBatchSize(plan, plan.sampling_size));
}

TEST_F(CacheReclaimerTest, TestGroupLruScopeExcludesZeroAndEventReportOnlyUsage) {
    const auto group = SetUpGroupLruScenario({"a", "b", "c"});
    AddMetaIndexerForInstance("b", 0, 32)
        ->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, 1000);
    AddMetaIndexerForInstance("c", 0, 0);
    CacheReclaimer::WaterLevelExceed scope;
    scope.SetGroupBytesWaterLevelExceed(true);
    CacheReclaimer::GroupLruPlan plan;
    ASSERT_TRUE(
        cache_reclaimer_->BuildGroupLruPlan(request_context_.get(), group->name(), scope, instance_infos, 10, 2, plan));
    ASSERT_EQ(1, plan.items.size());
    EXPECT_EQ("a", plan.items.front().instance_info->instance_id());
    scope.SetGroupBytesWaterLevelExceed(false);
    scope.SetGroupKeysWaterLevelExceed(true);
    ASSERT_TRUE(
        cache_reclaimer_->BuildGroupLruPlan(request_context_.get(), group->name(), scope, instance_infos, 10, 2, plan));
    EXPECT_EQ(2, plan.items.size());
    scope.SetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, true);
    EXPECT_FALSE(
        cache_reclaimer_->BuildGroupLruPlan(request_context_.get(), group->name(), scope, instance_infos, 10, 2, plan));
}

TEST_F(CacheReclaimerTest, TestGroupLruLargeGroupUsesIndependentAggregateCap) {
    std::vector<std::string> ids;
    for (int i = 0; i < 512; ++i) {
        ids.push_back("instance_" + std::to_string(i));
    }
    const auto group = SetUpGroupLruScenario(ids);
    CacheReclaimer::WaterLevelExceed scope;
    scope.SetGroupBytesWaterLevelExceed(true);
    CacheReclaimer::GroupLruPlan plan;
    ASSERT_TRUE(cache_reclaimer_->BuildGroupLruPlan(
        request_context_.get(), group->name(), scope, instance_infos, 1000, 100, plan));
    EXPECT_FALSE(plan.partial);
    EXPECT_EQ(512, plan.items.size());
    EXPECT_EQ(65536, plan.sampling_size);
    EXPECT_EQ(6553, CacheReclaimer::GroupLruBatchSize(plan, plan.sampling_size));
    for (const auto &item : plan.items) {
        EXPECT_EQ(128, item.sampling_size);
    }
}

TEST_F(CacheReclaimerTest, TestGroupLruOversizedGroupRotatesCoveredSubset) {
    const auto group = SetUpGroupLruScenario({"a", "b", "c"});
    cache_reclaimer_->group_lru_config_.max_sampling_size = 2;
    cache_reclaimer_->sampling_size_per_task_ = 0;
    for (int round = 0; round < 6; ++round) {
        EXPECT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    }
    EXPECT_EQ(6, cache_reclaimer_->get_cache_reclaimer_group_lru_partial_plan_count_metrics());
    EXPECT_EQ(0, cache_reclaimer_->get_cache_reclaimer_group_lru_plan_failure_count_metrics());
    for (const auto &id : {"a", "b", "c"}) {
        EXPECT_EQ(4, group_lru_test_backends.at(id).sampling_calls) << id;
    }
}

TEST_F(CacheReclaimerTest, TestGroupLruAllVictimsMayComeFromSmallColdInstance) {
    const auto group = SetUpGroupLruScenario();
    AddMetaIndexerForInstance("a", 10000, 1000);
    AddMetaIndexerForInstance("b", 100, 10);
    for (auto &[key, time] : group_lru_test_backends.at("b").times) {
        time = std::to_string(key);
    }
    EXPECT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ((std::vector<std::pair<std::string, std::int64_t>>{{"b", 1}, {"b", 2}, {"b", 3}, {"b", 4}}),
              GroupLruSubmittedBlocks());
    const auto requests = SubmittedDelRequestsSnapshot();
    ASSERT_EQ(2, requests.size());
    EXPECT_EQ(2, requests[0].block_keys.size());
    EXPECT_EQ(2, requests[1].block_keys.size());
}

TEST_F(CacheReclaimerTest, TestGroupLruPreservesInterleavedOrderAndInstanceKeyIdentity) {
    const auto group = SetUpGroupLruScenario();
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 2));
    group_lru_test_backends.at("a").keys = {1, 2};
    group_lru_test_backends.at("b").keys = {1, 2};
    group_lru_test_backends.at("a").times = {{1, "1"}, {2, "3"}};
    group_lru_test_backends.at("b").times = {{1, "2"}, {2, "4"}};
    EXPECT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ((std::vector<std::pair<std::string, std::int64_t>>{{"a", 1}, {"b", 1}, {"a", 2}, {"b", 2}}),
              GroupLruSubmittedBlocks());
    EXPECT_EQ(4, SubmittedDelRequestCount());
    EXPECT_EQ(4, cache_reclaimer_->get_cache_reclaimer_group_lru_candidate_count_metrics());
}

TEST_F(CacheReclaimerTest, TestGroupLruDuplicateUsesNewerTimeAndInvalidTimeRemainsZero) {
    const auto group = SetUpGroupLruScenario();
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 5));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 4));
    group_lru_test_backends.at("a").keys = {1, 2};
    group_lru_test_backends.at("a").time_versions[1] = {"1", "100"};
    group_lru_test_backends.at("a").times[2] = "50";
    group_lru_test_backends.at("b").keys = {1, 2, 3};
    group_lru_test_backends.at("b").times = {{2, "bad"}, {3, "-10"}};
    EXPECT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ((std::vector<std::pair<std::string, std::int64_t>>{{"b", 1}, {"b", 2}, {"b", 3}, {"a", 2}}),
              GroupLruSubmittedBlocks());
    EXPECT_GT(cache_reclaimer_->get_cache_reclaimer_group_lru_invalid_time_count_metrics(), 0);
}

TEST_F(CacheReclaimerTest, TestGroupLruAgeMetricsUseFinalAcceptedLocations) {
    const auto group = SetUpGroupLruScenario({"a"});
    group->cache_config()->reclaim_strategy()->set_max_slices_per_group(1);
    cache_reclaimer_->sampling_size_per_task_ = 0;
    cache_reclaimer_->sampling_size_ = 5;
    cache_reclaimer_->batching_size_ = 3;
    auto &data = group_lru_test_backends.at("a");
    data.keys = {1, 2, 3, 4, 5};
    const auto before = TimestampUtil::GetCurrentTimeUs();
    for (const auto key : data.keys) {
        data.times[key] = std::to_string(before - 1000000 + key * 100);
    }
    data.locations[2] = {{"first",
                          MakeCacheLocation("first",
                                            CacheLocationStatus::CLS_SERVING,
                                            DataStorageType::DATA_STORAGE_TYPE_NFS,
                                            "nfs://key?size=1",
                                            before - 300)},
                         {"second",
                          MakeCacheLocation("second",
                                            CacheLocationStatus::CLS_SERVING,
                                            DataStorageType::DATA_STORAGE_TYPE_NFS,
                                            "nfs://key?size=1",
                                            before - 500)}};
    data.locations[3] = {{"third",
                          MakeCacheLocation("third",
                                            CacheLocationStatus::CLS_SERVING,
                                            DataStorageType::DATA_STORAGE_TYPE_NFS,
                                            "nfs://key?size=1",
                                            before - 100)}};
    // Eligibility selects key 1 in the first window, then key 1 becomes pending
    // before admission so final filtering drops it without re-reading Meta.
    group->cache_config_->reclaim_strategy_->set_group_lru_location_read_batch_size(2);
    group_lru_location_read_hook = [this] {
        if (group_lru_location_reads.size() == 2) {
            cache_reclaimer_->pending_locations_.insert(CacheReclaimer::PendingLocationKey{"a", 1, "loc"});
        }
    };
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    const auto elapsed = TimestampUtil::GetCurrentTimeUs() - before;
    EXPECT_EQ((std::vector<std::pair<std::string, std::int64_t>>{{"a", 2}, {"a", 3}}), GroupLruSubmittedBlocks());
    const auto ages = GroupLruAgeMetrics();
    // LRU counts two blocks; creation age counts their three Locations.
    const std::array<double, 6> expected = {999700, 999800, 999750, 100, 500, 300};
    for (std::size_t i = 0; i < ages.size(); ++i) {
        EXPECT_GE(ages[i], expected[i]) << i;
        EXPECT_LE(ages[i], expected[i] + elapsed) << i;
    }
    EXPECT_DOUBLE_EQ(100, ages[1] - ages[0]);
    EXPECT_DOUBLE_EQ(400, ages[4] - ages[3]);
    EXPECT_DOUBLE_EQ((ages[3] + ages[4]) / 2, ages[5]);
}

TEST_F(CacheReclaimerTest, TestGroupLruAgeMetricsKeepLastAcceptedRequestWhenLaterRequestRejected) {
    const auto group = SetUpGroupLruScenario();
    cache_reclaimer_->sampling_size_per_task_ = 0;
    cache_reclaimer_->sampling_size_ = 2;
    const auto before = TimestampUtil::GetCurrentTimeUs();
    group_lru_test_backends.at("a").keys = {1, 2};
    group_lru_test_backends.at("b").keys = {1, 2};
    group_lru_test_backends.at("a").times = {{1, std::to_string(before - 400)}, {2, std::to_string(before - 200)}};
    group_lru_test_backends.at("b").times = {{1, std::to_string(before - 300)}, {2, std::to_string(before - 100)}};
    for (const auto &id : {"a", "b"}) {
        for (const auto key : {1, 2}) {
            group_lru_test_backends.at(id).locations[key] = {{"loc",
                                                              MakeCacheLocation("loc",
                                                                                CacheLocationStatus::CLS_SERVING,
                                                                                DataStorageType::DATA_STORAGE_TYPE_NFS,
                                                                                "nfs://key?size=1",
                                                                                before - key * 1000)}};
        }
    }
    spe_submit_accepted_by_instance["b"] = false;
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    const auto elapsed = TimestampUtil::GetCurrentTimeUs() - before;
    ASSERT_EQ(4, SubmittedDelRequestCount());
    const auto ages = GroupLruAgeMetrics();
    // A1 -> rejected B1 -> A2 -> rejected B2: report A2, not B2 or a round average.
    for (std::size_t i = 0; i < ages.size(); ++i) {
        const double expected = i < 3 ? 200 : 2000;
        EXPECT_GE(ages[i], expected);
        EXPECT_LE(ages[i], expected + elapsed);
    }
    spe_submit_accepted = false;
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ(ages, GroupLruAgeMetrics());
}

TEST_F(CacheReclaimerTest, TestGroupLruAgeMetricsResetWhenAcceptedBatchHasNoValidTimes) {
    const auto group = SetUpGroupLruScenario({"a"});
    cache_reclaimer_->sampling_size_per_task_ = 0;
    cache_reclaimer_->sampling_size_ = 2;
    auto &data = group_lru_test_backends.at("a");
    data.keys = {1, 2};
    for (const auto key : data.keys) {
        data.locations[key] = {{"loc",
                                MakeCacheLocation("loc",
                                                  CacheLocationStatus::CLS_SERVING,
                                                  DataStorageType::DATA_STORAGE_TYPE_NFS,
                                                  "nfs://key?size=1",
                                                  1000)}};
    }
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    for (const auto age : GroupLruAgeMetrics()) {
        ASSERT_GT(age, 0);
    }
    data.keys = {3, 4};
    data.times[3] = "invalid";
    data.times.erase(4);
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ((std::array<double, 6>{}), GroupLruAgeMetrics());
    EXPECT_EQ(4, GroupLruSubmittedBlocks().size());
}

TEST_F(CacheReclaimerTest, DisabledIndexWatermarksKeepUsageAndOrdinaryQuotaReclaim) {
    const auto group = SetUpGroupLruScenario({"a"});
    const auto ssd = DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD;
    group->quota_.set_capacity(-1);
    group->quota_.set_quota_config({QuotaConfig(100, ssd)});
    group->cache_config_->reclaim_strategy_->trigger_strategy_.set_used_percentage(0.8);
    const auto indexer = AddMetaIndexerForInstance("a", 0, 1);
    auto &data = group_lru_test_backends.at("a");
    data.keys = {1};
    data.locations[1] = {{"loc", MakeCacheLocation("loc", CLS_SERVING, ssd, "pace://ssd/1?size=1")}};
    cache_reclaimer_->sampling_size_per_task_ = 0;

    const MetaCacheSizing defaults{1, 0};
    const auto budget = std::make_shared<GroupCacheBudget>(defaults);
    group->set_cache_budget(budget);
    const auto cache = BindIndexLru(0, budget);
    const auto charge = 95 * kCacheMiB / 100;
    ASSERT_EQ(EC_OK, cache->Insert("index", nullptr, &kNoopCacheItemHelper, charge));
    budget->Refresh();
    EXPECT_GE(cache->GetUsage(), charge);
    EXPECT_EQ(cache->GetUsage(), budget->UsageBytes());
    EXPECT_FALSE(budget->WriteStopped());
    EXPECT_FALSE(budget->ShouldReclaim());
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).water_level_exceeded);
    EXPECT_EQ(0u, data.sampling_calls);

    indexer->SetStorageUsageByType(ssd, 80);
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_FALSE(data.last_index_only);
    budget->Refresh();
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    ASSERT_EQ(1u, SubmittedDelRequestCount());
    indexer->SetStorageUsageByType(ssd, 79);
    CompleteSubmittedDelete(0, {EC_OK, ""});
    cache_reclaimer_->HandleDelRes();

    // Disabling during an index round must survive its final completion callback.
    auto enabled = defaults;
    enabled.enable_index_watermarks = true;
    budget->Update(enabled);
    ASSERT_TRUE(budget->WriteStopped());
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_TRUE(data.last_index_only);
    budget->Update(defaults);
    CompleteSubmittedDelete(1, {EC_OK, ""});
    cache_reclaimer_->HandleDelRes();
    EXPECT_FALSE(budget->WriteStopped());
    EXPECT_FALSE(budget->ShouldReclaim());
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ(2u, SubmittedDelRequestCount());
}

TEST_F(CacheReclaimerTest, IndexRoundWaitsForLastDeleteAndBacksOffOnFailure) {
    const auto group = SetUpGroupLruScenario();
    group->quota_.set_capacity(-1);
    // Persistent counters have not recovered yet, but both local indexes contain data.
    AddMetaIndexerForInstance("a", 0, 0);
    AddMetaIndexerForInstance("b", 0, 0);
    cache_reclaimer_->sampling_size_per_task_ = 0;
    SetGroupLruKeys("a", 2);
    SetGroupLruKeys("b", 2);
    group_lru_test_backends.at("a").times[1] = "3";
    const auto budget = MakeEnabledIndexBudget();
    group->set_cache_budget(budget);
    auto a = BindIndexLru(0, budget);
    auto b = BindIndexLru(1, budget);
    const auto charge = CapacityBytes(kCacheMiB, budget->Sizing().index_reclaim_ratio) / 64 + 1;
    const auto populate = [&](const std::shared_ptr<Cache> &cache) {
        for (int i = 1; i <= 32; ++i) {
            ASSERT_EQ(EC_OK, cache->Insert(std::to_string(i), nullptr, &kNoopCacheItemHelper, charge));
        }
    };
    populate(a);
    budget->Refresh();
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).water_level_exceeded);

    // Both LRUs are below 60% individually. Together they are just over it.
    populate(b);
    budget->Refresh();
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    const auto submitted = GroupLruSubmittedBlocks();
    ASSERT_EQ(4u, submitted.size());
    EXPECT_EQ("b", submitted.front().first);
    EXPECT_EQ(1, submitted.front().second);
    const auto first_round = SubmittedDelRequestCount();
    ASSERT_GT(first_round, 1u);
    const auto reads = group_lru_read_keys.size();
    for (std::size_t i = 1; i < first_round; ++i) {
        CompleteSubmittedDelete(i, {EC_OK, ""});
    }
    cache_reclaimer_->HandleDelRes();
    budget->Refresh(); // A concurrent periodic scan cannot start another round.
    ASSERT_TRUE(budget->ShouldReclaim());
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ(reads, group_lru_read_keys.size());

    // Mock deletes do not reduce usage. Continue without waiting for the next periodic scan.
    CompleteSubmittedDelete(0, {EC_OK, ""});
    cache_reclaimer_->HandleDelRes();
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    const auto second_round = SubmittedDelRequestCount();
    ASSERT_GT(second_round, first_round);
    for (std::size_t i = first_round; i < second_round; ++i) {
        CompleteSubmittedDelete(i, {EC_ERROR, "failed"});
    }
    cache_reclaimer_->HandleDelRes();
    EXPECT_FALSE(budget->ShouldReclaim());
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    budget->Refresh();
    EXPECT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
}

TEST_F(CacheReclaimerTest, IndexRoundSurvivesPeerHarvestWhileAdmittingBatches) {
    const auto group = SetUpGroupLruScenario({"a"});
    group->quota_.set_capacity(-1);
    cache_reclaimer_->sampling_size_per_task_ = 0;
    cache_reclaimer_->batching_size_ = 1;
    SetGroupLruKeys("a", 2);
    const auto budget = MakeEnabledIndexBudget();
    group->set_cache_budget(budget);
    const auto cache = BindIndexLru(0, budget);
    ASSERT_EQ(EC_OK, cache->Insert("index", nullptr, &kNoopCacheItemHelper, 7 * kCacheMiB / 10));
    budget->Refresh();
    const auto sample = budget->ReclaimSample();
    spe_submit_accepted_callback = [&](const auto &) {
        if (SubmittedDelRequestCount() != 2) {
            return;
        }
        // The second batch is still inside SubmitAsync. A peer finishes the
        // first and publishes an unrelated group's delete in the meantime.
        CompleteSubmittedDelete(0, {EC_OK, ""});
        std::thread peer([&] {
            cache_reclaimer_->HandleDelRes();
            auto other = InstanceInfoFactory();
            other->set_instance_id("peer");
            other->set_instance_group_name("other");
            CacheReclaimer::BytesByStorageType bytes{};
            CacheReclaimer::CountsByStorageType counts{};
            const auto type = DataStorageType::DATA_STORAGE_TYPE_NFS;
            bytes[ToIndex(type)] = 64;
            counts[ToIndex(type)] = 1;
            CacheLocationDelRequest request{.block_keys = {3}, .location_ids = {{"peer_loc"}}};
            request.demand = NonPaceDemand("other", type, 1, 64);
            EXPECT_TRUE(cache_reclaimer_->SubmitDelReq(request_context_, other, request, bytes, counts, 1));
        });
        peer.join();
        EXPECT_EQ(sample, budget->ReclaimSample());
        ASSERT_EQ(1u, cache_reclaimer_->index_rounds_.count(budget));
        EXPECT_EQ(1u, cache_reclaimer_->index_rounds_.at(budget).pending);
    };
    const auto result = cache_reclaimer_->TryReclaimOnGroup(request_context_, group);
    spe_submit_accepted_callback = {};
    ASSERT_TRUE(result.made_progress);
    ASSERT_EQ(3u, SubmittedDelRequestCount());
    CompleteSubmittedDelete(1, {EC_ERROR, "failed"});
    cache_reclaimer_->HandleDelRes();
    // The first success forces a refresh without waiting for the other group.
    EXPECT_TRUE(budget->ShouldReclaim());
    EXPECT_NE(sample, budget->ReclaimSample());
    EXPECT_TRUE(cache_reclaimer_->index_rounds_.empty());
    EXPECT_EQ(1u, cache_reclaimer_->pending_delete_handler_count_);
    CompleteSubmittedDelete(2, {EC_OK, ""});
    cache_reclaimer_->HandleDelRes();
    EXPECT_EQ(0u, cache_reclaimer_->pending_locations_.size());
}

TEST_F(CacheReclaimerTest, TimedOutIndexDeleteDoesNotSettleNewSample) {
    CacheReclaimerAsyncDeleteConfig config;
    config.inflight_delete_timeout_ms = 1;
    ReplaceReclaimer(config);
    const auto group = SetUpGroupLruScenario({"a"});
    group->quota_.set_capacity(-1);
    group->cache_config_->reclaim_strategy_->set_delay_before_delete_ms(0);
    cache_reclaimer_->sampling_size_per_task_ = 0;
    SetGroupLruKeys("a", 1);
    const auto budget = MakeEnabledIndexBudget();
    group->set_cache_budget(budget);
    const auto cache = BindIndexLru(0, budget);
    ASSERT_EQ(EC_OK, cache->Insert("index", nullptr, &kNoopCacheItemHelper, 7 * kCacheMiB / 10));
    budget->Refresh();
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    ASSERT_TRUE(WaitUntil([&] {
        cache_reclaimer_->HandleDelRes();
        return cache_reclaimer_->index_rounds_.empty();
    }));
    EXPECT_FALSE(budget->ShouldReclaim());
    EXPECT_EQ(1u, cache_reclaimer_->pending_locations_.size());
    EXPECT_EQ(1u, cache_reclaimer_->pending_delete_handler_count_);

    budget->Refresh();
    const auto next_sample = budget->ReclaimSample();
    ASSERT_NE(0u, next_sample);
    CompleteSubmittedDelete(0, {EC_OK, ""});
    cache_reclaimer_->HandleDelRes();
    EXPECT_EQ(next_sample, budget->ReclaimSample());
    EXPECT_EQ(0u, cache_reclaimer_->pending_locations_.size());
    EXPECT_TRUE(cache_reclaimer_->pending_quota_by_group_type_.empty());
}

TEST_F(CacheReclaimerTest, IndexRoundRefreshesPartialDeletesAndDefersWithoutProgress) {
    const auto group = SetUpGroupLruScenario({"a"});
    group->quota_.set_capacity(-1);
    cache_reclaimer_->sampling_size_per_task_ = 0;
    SetGroupLruKeys("a", 2);
    const auto budget = MakeEnabledIndexBudget();
    group->set_cache_budget(budget);
    const auto cache = BindIndexLru(0, budget);
    ASSERT_EQ(EC_OK, cache->Insert("1", nullptr, &kNoopCacheItemHelper, kCacheMiB / 5));
    ASSERT_EQ(EC_OK, cache->Insert("2", nullptr, &kNoopCacheItemHelper, 3 * kCacheMiB / 4));
    budget->Refresh();
    ASSERT_TRUE(budget->WriteStopped());
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    ASSERT_EQ(1u, SubmittedDelRequestCount());

    // Only one key was removed. Usage is below the resume threshold but still above the reclaim threshold.
    ASSERT_TRUE(cache->Erase("1"));
    CompleteSubmittedDelete(0, {EC_PARTIAL_OK, "one delete failed"});
    cache_reclaimer_->HandleDelRes();
    EXPECT_EQ(cache->GetUsage(), budget->UsageBytes());
    EXPECT_FALSE(budget->WriteStopped());
    EXPECT_TRUE(budget->ShouldReclaim());

    // A partial result alone does not guarantee any space was freed.
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    ASSERT_EQ(2u, SubmittedDelRequestCount());
    CompleteSubmittedDelete(1, {EC_PARTIAL_OK, "no progress"});
    cache_reclaimer_->HandleDelRes();
    EXPECT_FALSE(budget->ShouldReclaim());
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    budget->Refresh();
    EXPECT_TRUE(budget->ShouldReclaim());
}

TEST_F(CacheReclaimerTest, IndexRoundLimitsGroupKeysAndDeleteRequestSize) {
    const auto group = SetUpGroupLruScenario({"a"});
    group->quota_.set_capacity(-1);
    cache_reclaimer_->sampling_size_per_task_ = 0;
    cache_reclaimer_->batching_size_ = 2000;
    SetGroupLruKeys("a", 10001);
    const auto budget = MakeEnabledIndexBudget();
    group->set_cache_budget(budget);
    const auto cache = BindIndexLru(0, budget);
    ASSERT_EQ(EC_OK, cache->Insert("index", nullptr, &kNoopCacheItemHelper, 3 * kCacheMiB / 4));
    budget->Refresh();
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    const auto requests = SubmittedDelRequestsSnapshot();
    ASSERT_EQ(10u, requests.size());
    for (const auto &request : requests) {
        EXPECT_EQ(1000u, request.block_keys.size());
    }
}

TEST_F(CacheReclaimerTest, IndexWatermarkKeepsIndexerSamplingWeightsAndBatchBudget) {
    const auto group = SetUpGroupLruScenario();
    group->quota_.set_capacity(-1);
    AddMetaIndexerForInstance("a", 0, 90);
    AddMetaIndexerForInstance("b", 0, 10);
    const auto budget = MakeEnabledIndexBudget();
    group->set_cache_budget(budget);
    const auto a = BindIndexLru(0, budget);
    const auto b = BindIndexLru(1, budget);
    for (int i = 0; i < 10; ++i) {
        ASSERT_EQ(EC_OK, (i ? b : a)->Insert(std::to_string(i), nullptr, &kNoopCacheItemHelper, 75 * kCacheMiB / 1000));
    }
    budget->Refresh();
    ASSERT_FALSE(budget->WriteStopped());
    const auto scope = cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                                             group->name(),
                                                             group->quota(),
                                                             group->cache_config()->reclaim_strategy(),
                                                             instance_infos,
                                                             budget);
    ASSERT_NE(nullptr, scope);
    ASSERT_TRUE(scope->index_water_level_exceed);
    EXPECT_FALSE(scope->GetGroupKeysWaterLevelExceed());
    CacheReclaimer::GroupLruPlan lru;
    ASSERT_TRUE(cache_reclaimer_->BuildGroupLruPlan(
        request_context_.get(), group->name(), *scope, instance_infos, 100, 10, lru));
    ASSERT_EQ(2, lru.items.size());
    EXPECT_EQ("a", lru.items[0].instance_info->instance_id());
    EXPECT_EQ(70u, lru.items[0].sampling_size);
    EXPECT_EQ(30u, lru.items[1].sampling_size);
    EXPECT_EQ(10u, lru.theoretical_batch_size);

    CacheReclaimer::FairReclaimPlan fair;
    ASSERT_TRUE(cache_reclaimer_->BuildFairReclaimPlan(request_context_.get(), *scope, instance_infos, 100, 10, fair));
    ASSERT_EQ(2, fair.items.size());
    EXPECT_EQ("a", fair.items[0].instance_id);
    EXPECT_EQ(90u, fair.items[0].weight);
    EXPECT_EQ(10u, fair.items[1].weight);
    EXPECT_EQ(10u, fair.group_batch_size);
    EXPECT_EQ(9u, fair.items[0].batch_size);
    EXPECT_EQ(1u, fair.items[1].batch_size);
    ASSERT_TRUE(cache_reclaimer_->BuildFairReclaimPlan(
        request_context_.get(), *scope, instance_infos, 100, 10, fair, /*equal_weights=*/true));
    ASSERT_EQ(2u, fair.items.size());
    EXPECT_EQ(5u, fair.items[0].batch_size);
    EXPECT_EQ(5u, fair.items[1].batch_size);

    // The ordinary storage round still uses its own quota and per-instance budget.
    group->quota_.set_capacity(100);
    AddMetaIndexerForInstance("a", 90, 90);
    AddMetaIndexerForInstance("b", 10, 10);
    const auto storage = cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                                               group->name(),
                                                               group->quota(),
                                                               group->cache_config()->reclaim_strategy(),
                                                               instance_infos,
                                                               nullptr);
    ASSERT_NE(nullptr, storage);
    EXPECT_TRUE(storage->GetGroupBytesWaterLevelExceed());
    EXPECT_FALSE(storage->index_water_level_exceed);
    ASSERT_TRUE(cache_reclaimer_->BuildGroupLruPlan(
        request_context_.get(), group->name(), *storage, instance_infos, 100, 10, lru));
    EXPECT_EQ(20u, lru.theoretical_batch_size);
}

TEST_F(CacheReclaimerTest, IndexWatermarkPreemptsSsdQuotaUntilIndexUsageDropsBelowThreshold) {
    const auto group = SetUpGroupLruScenario({"a"});
    const auto dram = DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL;
    const auto ssd = DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD;
    group->quota_.set_capacity(-1);
    group->quota_.set_quota_config({QuotaConfig(100, ssd)});
    group->cache_config_->reclaim_strategy_->trigger_strategy_.set_used_percentage(0.8);
    const auto indexer = AddMetaIndexerForInstance("a", 0, 1);
    indexer->SetStorageUsageByType(ssd, 95);
    indexer->SetStorageUsageByType(dram, 1);
    // The SSD quota is exceeded, but only a DRAM location is available locally.
    auto &data = group_lru_test_backends.at("a");
    data.keys = {1};
    data.locations[1] = {{"loc", MakeCacheLocation("loc", CLS_SERVING, dram, "pace://dram/1?size=1")}};

    const auto budget = MakeEnabledIndexBudget();
    group->set_cache_budget(budget);
    const auto cache = BindIndexLru(0, budget);
    cache_reclaimer_->sampling_size_per_task_ = 0;
    ASSERT_EQ(EC_OK, cache->Insert("base", nullptr, &kNoopCacheItemHelper, 3 * kCacheMiB / 4));
    budget->Refresh();
    ASSERT_TRUE(budget->ShouldReclaim());
    ASSERT_FALSE(budget->WriteStopped());
    // Rejected submission is backpressure, not a lack of eligible local victims.
    spe_submit_accepted = false;
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_TRUE(data.last_index_only);
    EXPECT_TRUE(budget->ShouldReclaim());
    ASSERT_EQ(1u, SubmittedDelRequestCount());
    ClearSubmittedDelRequests();
    spe_submit_accepted = true;

    ASSERT_EQ(EC_OK, cache->Insert("one", nullptr, &kNoopCacheItemHelper, kCacheMiB / 10));
    ASSERT_EQ(EC_OK, cache->Insert("two", nullptr, &kNoopCacheItemHelper, kCacheMiB / 10));
    budget->Refresh();
    ASSERT_TRUE(budget->WriteStopped());
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ((std::vector<std::pair<std::string, std::int64_t>>{{"a", 1}}), GroupLruSubmittedBlocks());
    EXPECT_TRUE(data.last_index_only);
    ASSERT_TRUE(budget->ShouldReclaim());

    cache->Erase("two");
    budget->Refresh();
    ASSERT_TRUE(budget->WriteStopped()); // 85% is still above the resume watermark.
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    cache->Erase("one");
    CompleteSubmittedDelete(0, {EC_OK, ""});
    cache_reclaimer_->HandleDelRes();
    ASSERT_FALSE(budget->WriteStopped());
    ASSERT_TRUE(budget->ShouldReclaim()); // 75% resumes writes but still needs index reclamation.
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_TRUE(data.last_index_only);

    cache->Erase("base");
    CompleteSubmittedDelete(1, {EC_OK, ""});
    cache_reclaimer_->HandleDelRes();
    ASSERT_FALSE(budget->ShouldReclaim());
    // Only the ordinary storage quota remains.
    data.keys = {2};
    data.locations[2] = {{"loc", MakeCacheLocation("loc", CLS_SERVING, ssd, "pace://ssd/2?size=1")}};
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_FALSE(data.last_index_only);
    EXPECT_EQ((std::vector<std::pair<std::string, std::int64_t>>{{"a", 1}, {"a", 1}, {"a", 2}}),
              GroupLruSubmittedBlocks());
}

TEST_F(CacheReclaimerTest, ReportOnlyIndexIsSampledOncePerRefreshEvenBeforeWriteStop) {
    const auto group = SetUpGroupLruScenario({"a"});
    group->quota_.set_capacity(-1);
    cache_reclaimer_->sampling_size_per_task_ = 0;
    auto &data = group_lru_test_backends.at("a");
    data.keys = {1};
    const auto type = DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2;
    data.locations[1] = {{"rep", MakeCacheLocation("rep", CLS_SERVING, type, "event_report://rep/host?size=1")}};
    const auto budget = MakeEnabledIndexBudget();
    group->set_cache_budget(budget);
    const auto cache = BindIndexLru(0, budget);
    ASSERT_EQ(EC_OK, cache->Insert("index", nullptr, &kNoopCacheItemHelper, 7 * kCacheMiB / 10));
    for (std::size_t scan = 1; scan <= 2; ++scan) {
        budget->Refresh();
        ASSERT_FALSE(budget->WriteStopped());
        // Another group can keep the cron loop running without an idle delay.
        for (int turn = 0; turn < 5; ++turn) {
            EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
        }
        EXPECT_EQ(scan, data.sampling_calls);
        EXPECT_FALSE(budget->ShouldReclaim());
        EXPECT_FALSE(HasSubmittedDelRequests());
    }
}

TEST_F(CacheReclaimerTest, StoppedIndexWithOnlyReportedLocationsFallsBackToPersistentSsdQuota) {
    const auto group = SetUpGroupLruScenario({"a"});
    const auto ssd = DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD;
    group->quota_.set_capacity(-1);
    group->quota_.set_quota_config({QuotaConfig(100, ssd)});
    const auto indexer = AddMetaIndexerForInstance("a", 0, 2);
    const auto budget = MakeEnabledIndexBudget();
    group->set_cache_budget(budget);
    const auto cache = BindIndexLru(0, budget);
    ASSERT_EQ(EC_OK, cache->Insert("index", nullptr, &kNoopCacheItemHelper, 95 * kCacheMiB / 100));
    budget->Refresh();
    ASSERT_TRUE(budget->WriteStopped());

    // Use independent stores so only sampling the persistent layer can find key 2.
    stub_.reset(ADDR(MetaIndexer, SampleReclaimCandidates));
    stub_.reset(ADDR(MetaIndexer, GetLocationMapsForMaintenance));
    cache_reclaimer_->sampling_size_per_task_ = 0;
    auto local = std::make_unique<MetaLocalBackend>();
    auto persistent = std::make_unique<MetaLocalBackend>();
    auto config = std::make_shared<MetaStorageBackendConfig>();
    config->SetStorageUri("local://?capacity=1&num_shard_bits=0&sample_times=1");
    for (auto *backend : {local.get(), persistent.get()}) {
        ASSERT_EQ(EC_OK, backend->Init("a", config));
        ASSERT_EQ(EC_OK, backend->Open());
    }
    const auto reported = MakeCacheLocation("reporter",
                                            CLS_SERVING,
                                            DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
                                            "event_report://reporter/hbm?size=1");
    const auto cold = MakeCacheLocation("ssd", CLS_SERVING, ssd, "pace://ssd/2?size=1");
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
              local->Put(nullptr, {1}, {{{"reporter", reported}}}, PropertyMapVector(1)));
    // The legacy and proportional policies fetch persistent locations via MetaSearcher.
    batch_get_loc_out_maps = {{{"ssd", cold}, {"reporter", reported}}};
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
              persistent->Put(nullptr, {2}, batch_get_loc_out_maps, PropertyMapVector(1)));
    indexer->backend_manager_ = std::make_unique<MetaStorageBackendManager>();
    indexer->backend_manager_->cache_backend_ = std::move(local);
    indexer->backend_manager_->persistent_backend_ = std::move(persistent);
    indexer->backend_manager_->recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover);

    for (const auto policy : {InstanceReclaimBudgetPolicy::GROUP_LRU,
                              InstanceReclaimBudgetPolicy::USAGE_PROPORTIONAL,
                              InstanceReclaimBudgetPolicy::FIXED_PER_INSTANCE}) {
        SCOPED_TRACE(static_cast<int>(policy));
        group->cache_config_->reclaim_strategy_->set_instance_reclaim_budget_policy(policy);
        const auto before = SubmittedDelRequestCount();
        indexer->SetStorageUsageByType(ssd, 50);
        budget->Refresh();
        const auto idle = cache_reclaimer_->TryReclaimOnGroup(request_context_, group);
        EXPECT_TRUE(idle.water_level_exceeded);
        EXPECT_FALSE(idle.made_progress);
        ASSERT_EQ(before, SubmittedDelRequestCount());
        ASSERT_FALSE(budget->ShouldReclaim());
        const auto touched = cache_reclaimer_->get_cache_reclaimer_maintenance_touch_key_count_metrics();
        EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
        EXPECT_EQ(touched, cache_reclaimer_->get_cache_reclaimer_maintenance_touch_key_count_metrics());

        // An empty sample defers the index only. Quota work can start before the next refresh.
        indexer->SetStorageUsageByType(ssd, 95);
        ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
        EXPECT_EQ(touched, cache_reclaimer_->get_cache_reclaimer_maintenance_touch_key_count_metrics());
        CompleteSubmittedDelete(before, {EC_OK, ""});
        cache_reclaimer_->HandleDelRes();

        // Refresh re-arms the index. A second empty sample falls back in the very same round.
        budget->Refresh();
        ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
        EXPECT_GT(cache_reclaimer_->get_cache_reclaimer_maintenance_touch_key_count_metrics(), touched);
        const auto requests = SubmittedDelRequestsSnapshot();
        ASSERT_EQ(before + 2, requests.size());
        for (auto i = before; i < requests.size(); ++i) {
            EXPECT_EQ((KeyVector{2}), requests[i].block_keys);
            EXPECT_EQ((std::vector<std::vector<std::string>>{{"ssd"}}), requests[i].location_ids);
        }
        EXPECT_FALSE(budget->ShouldReclaim());
        EXPECT_TRUE(budget->WriteStopped());
        CompleteSubmittedDelete(before + 1, {EC_OK, ""});
        cache_reclaimer_->HandleDelRes();
    }
}

TEST_F(CacheReclaimerTest, IndexWatermarkRecheckedBeforeSubmittingGroupLruBatch) {
    const auto group = SetUpGroupLruScenario();
    group->quota_.set_capacity(-1);
    cache_reclaimer_->sampling_size_per_task_ = 0;
    const auto budget = MakeEnabledIndexBudget();
    group->set_cache_budget(budget);
    auto cache = BindIndexLru(0, budget);
    ASSERT_EQ(EC_OK, cache->Insert("index", nullptr, &kNoopCacheItemHelper, 3 * kCacheMiB / 4));
    budget->Refresh();
    group_lru_location_read_hook = [cache, budget] {
        cache->Erase("index");
        budget->Refresh();
    };
    const auto result = cache_reclaimer_->TryReclaimOnGroup(request_context_, group);
    EXPECT_TRUE(result.water_level_exceeded);
    EXPECT_FALSE(result.made_progress);
    EXPECT_FALSE(HasSubmittedDelRequests());
    // The original storage trigger remains independent of the index watermark.
    group->quota_.set_capacity(100);
    EXPECT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
}

TEST_F(CacheReclaimerTest, IndexWatermarkHonorsProportionalAndFixedInstancePolicies) {
    const auto group = SetUpFairRotationScenario();
    cache_reclaimer_->sampling_size_per_task_ = 0;
    group->quota_.set_capacity(-1);
    const auto budget = MakeEnabledIndexBudget();
    group->set_cache_budget(budget);
    // The empty LRU must not take all the sampling slots from the one still being restored.
    max_key_count = 1000000;
    AddMetaIndexerForInstance("large", 600, 10000);
    const auto empty = BindIndexLru(0, budget);
    const auto cache = BindIndexLru(1, budget);
    AddMetaIndexerForInstance("medium", 300, 0);
    AddMetaIndexerForInstance("small", 100, 0);
    ASSERT_EQ(EC_OK, cache->Insert("index", nullptr, &kNoopCacheItemHelper, 95 * kCacheMiB / 100));
    for (const auto policy :
         {InstanceReclaimBudgetPolicy::USAGE_PROPORTIONAL, InstanceReclaimBudgetPolicy::FIXED_PER_INSTANCE}) {
        group->cache_config_->reclaim_strategy_->set_instance_reclaim_budget_policy(policy);
        budget->Refresh();
        ASSERT_TRUE(budget->WriteStopped());
        const auto before = SubmittedDelRequestCount();
        EXPECT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
        ASSERT_EQ(before + 1, SubmittedDelRequestCount());
        EXPECT_EQ("medium", SubmittedDelRequestsSnapshot().back().instance_id);
        CompleteSubmittedDelete(before, {EC_OK, ""});
        cache_reclaimer_->HandleDelRes();
    }
}

TEST_F(CacheReclaimerTest, CapacityChangeTakesEffectOnNextGroupRound) {
    const auto group = SetUpGroupLruScenario();
    const auto type = DataStorageType::DATA_STORAGE_TYPE_NFS;
    const auto backend = std::make_shared<TypedTestBackend>(mr_, type);
    backend->snapshot = {100, 1000, EC_OK};
    dsm_->storage_map_["pool"] = backend;
    rm_->data_storage_manager_ = dsm_;
    group->set_storage_candidates({"pool"});
    QuotaConfig automatic(0, type);
    automatic.set_mode("auto");
    automatic.set_ratio(1.0);
    group->set_quota(InstanceGroupQuota(-1, {automatic}));

    spe_submit_accepted_callback = [backend](const CacheLocationDelRequest &) { backend->snapshot.capacity = 100000; };
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_GT(SubmittedDelRequestCount(), 1);
    EXPECT_EQ(1, backend->capacity_reads.load());
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).water_level_exceeded);
    EXPECT_EQ(2, backend->capacity_reads.load());
}

TEST_F(CacheReclaimerTest, TestGroupLruStopsImmediatelyOnAcceptedCredit) {
    const auto group = SetUpGroupLruScenario();
    AddMetaIndexerForInstance("a", 50, 32);
    AddMetaIndexerForInstance("b", 50, 32);
    group->quota_.set_capacity(124);
    EXPECT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ(1, SubmittedDelRequestCount());
    EXPECT_EQ("a", SubmittedDelRequestsSnapshot().front().instance_id);
    EXPECT_EQ(2,
              cache_reclaimer_->credited_delete_bytes_by_group_.at(
                  group->name())[static_cast<std::size_t>(DataStorageType::DATA_STORAGE_TYPE_NFS)]);
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_group_lru_watermark_stop_count_metrics());
    const auto ages = GroupLruAgeMetrics();
    EXPECT_GT(ages[0], 0);
    EXPECT_DOUBLE_EQ(1, ages[1] - ages[0]);
    EXPECT_DOUBLE_EQ(ages[0], ages[2]);
    EXPECT_DOUBLE_EQ(0, ages[3]);
    EXPECT_DOUBLE_EQ(0, ages[4]);
    EXPECT_DOUBLE_EQ(0, ages[5]);
}

TEST_F(CacheReclaimerTest, TestGroupLruStopsOnScopeChangeWithGroupStillOverWatermark) {
    const auto group = SetUpGroupLruScenario();
    AddMetaIndexerForInstance("a", 50, 32);
    AddMetaIndexerForInstance("b", 50, 32);
    group->quota_.set_capacity(50);
    QuotaConfig type_quota;
    type_quota.set_storage_type(DataStorageType::DATA_STORAGE_TYPE_NFS);
    type_quota.set_capacity(124);
    group->quota_.quota_config_.push_back(type_quota);
    EXPECT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ(1, SubmittedDelRequestCount());
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_group_lru_scope_change_stop_count_metrics());
    EXPECT_EQ(0, cache_reclaimer_->get_cache_reclaimer_group_lru_watermark_stop_count_metrics());
}

TEST_F(CacheReclaimerTest, TestParallelGroupLruRejectedRequestConsumesOnlyAttempt) {
    const auto group = SetUpGroupLruScenario({"a", "b", "c", "d"});
    group->cache_config()->reclaim_strategy()->set_group_lru_location_read_batch_size(2);
    group->cache_config()->reclaim_strategy()->set_max_slices_per_group(4);
    cache_reclaimer_->group_lru_config_.max_delete_requests_per_round = 1;
    cache_reclaimer_->sampling_size_per_task_ = 0;
    spe_submit_accepted = false;
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    ExpectGroupLruReadMetrics(40, 8, 4);
    const auto requests = SubmittedDelRequestsSnapshot();
    ASSERT_EQ(1u, requests.size());
    EXPECT_EQ("a", requests.front().instance_id);
    EXPECT_EQ((KeyVector{1, 2}), requests.front().block_keys);
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_group_lru_request_limit_count_metrics());
    EXPECT_TRUE(cache_reclaimer_->pending_locations_.empty());
}

TEST_F(CacheReclaimerTest, TestGroupLruRejectedRequestsConsumeAttemptLimitNotCredit) {
    const auto group = SetUpGroupLruScenario();
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 2));
    group_lru_test_backends.at("a").times = {{1, "1"}, {2, "3"}};
    group_lru_test_backends.at("b").times = {{1, "2"}, {2, "4"}};
    group_lru_test_backends.at("a").keys = {1, 2};
    group_lru_test_backends.at("b").keys = {1, 2};
    spe_submit_accepted_by_instance["a"] = false;
    cache_reclaimer_->group_lru_config_.max_delete_requests_per_round = 2;
    EXPECT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ(2, SubmittedDelRequestCount());
    EXPECT_EQ(1, cache_reclaimer_->pending_delete_handler_count_);
    EXPECT_EQ(1,
              cache_reclaimer_->credited_delete_bytes_by_group_.at(
                  group->name())[static_cast<std::size_t>(DataStorageType::DATA_STORAGE_TYPE_NFS)]);
    EXPECT_EQ(2, cache_reclaimer_->get_cache_reclaimer_group_lru_delete_request_count_metrics());
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_group_lru_request_limit_count_metrics());
}

TEST_F(CacheReclaimerTest, TestGroupLruFailedShardDiscardsWholeInstanceAndShrinksBatch) {
    const auto group = SetUpGroupLruScenario();
    group_lru_test_backends.at("a").fail_sampling_call = 2;
    EXPECT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ((std::vector<std::pair<std::string, std::int64_t>>{{"b", 1}, {"b", 2}}), GroupLruSubmittedBlocks());
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_group_lru_failed_instance_count_metrics());
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_group_lru_partial_plan_count_metrics());
}

TEST_F(CacheReclaimerTest, TestGroupLruBulkReadFailureIsNotMissingLruTime) {
    const auto group = SetUpGroupLruScenario({"a", "b", "c"});
    group_lru_test_backends.at("a").property_error = ErrorCode::EC_ERROR;
    group_lru_test_backends.at("b").location_error = ErrorCode::EC_ERROR;
    EXPECT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ((std::vector<std::pair<std::string, std::int64_t>>{{"c", 1}, {"c", 2}}), GroupLruSubmittedBlocks());
    EXPECT_EQ(2, cache_reclaimer_->get_cache_reclaimer_group_lru_failed_instance_count_metrics());
    EXPECT_EQ(0, cache_reclaimer_->get_cache_reclaimer_group_lru_invalid_time_count_metrics());
    EXPECT_FALSE(cache_reclaimer_->group_lru_rotation_by_group_.at(group->name()).timed_out_instance);
}

TEST_F(CacheReclaimerTest, TestGroupLruSamplingDeadlineStopsReadsAndRetainsRealInflightCount) {
    const auto group = SetUpGroupLruScenario();
    cache_reclaimer_->sampling_size_per_task_ = 0;
    cache_reclaimer_->future_timeout_ms_ = 100;
    // Keep the sampler in flight until the assertions finish, even if the
    // collecting thread is descheduled past the sampling deadline.
    std::promise<void> release_sampling;
    const auto sampling_released = release_sampling.get_future().share();
    group_lru_test_backends.at("a").sampling_hook = [sampling_released] { sampling_released.wait(); };
    cache_reclaimer_->METRICS_(cache_reclaimer, group_lru_sort_duration_us) = -1;
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ(-1, cache_reclaimer_->get_cache_reclaimer_group_lru_sort_duration_us_metrics());
    EXPECT_EQ(0, cache_reclaimer_->get_cache_reclaimer_group_lru_failed_instance_count_metrics());
    ExpectGroupLruReadMetrics(0, 0, 0);
    EXPECT_TRUE(group_lru_location_reads.empty());
    EXPECT_TRUE(HasNoSubmittedDelRequests());
    EXPECT_FALSE(cache_reclaimer_->group_lru_rotation_by_group_.at(group->name()).timed_out_instance);
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_group_lru_deadline_count_metrics());
    EXPECT_GE(cache_reclaimer_->in_flight_sampling_tasks_.load(), 1);
    EXPECT_LE(cache_reclaimer_->in_flight_sampling_tasks_.load(), cache_reclaimer_->workers_.size());
    release_sampling.set_value();
    EXPECT_TRUE(WaitUntil([this] { return cache_reclaimer_->in_flight_sampling_tasks_.load() == 0; }));
}

TEST_F(CacheReclaimerTest, TestGroupLruSlowInstanceDoesNotBlockHealthySamplingFragments) {
    const auto group = SetUpGroupLruScenario();
    cache_reclaimer_->sampling_size_per_task_ = 1;
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 32));
    cache_reclaimer_->future_timeout_ms_ = 200;
    std::promise<void> release_sampling;
    const auto sampling_released = release_sampling.get_future().share();
    group_lru_test_backends.at("a").sampling_hook = [sampling_released] { sampling_released.wait(); };
    const auto slow_task_limit = cache_reclaimer_->workers_.size() / 2;

    // B needs more fragments than fit in one wave, while A's first fragment
    // outlives the deadline. Free workers must keep processing B, not wait for
    // A or get filled with more of A's blocked fragments.
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_TRUE(group_lru_location_reads.empty());
    EXPECT_TRUE(HasNoSubmittedDelRequests());
    {
        std::lock_guard<std::mutex> lock(group_lru_test_mutex);
        EXPECT_EQ(slow_task_limit, group_lru_test_backends.at("a").sampling_calls);
        EXPECT_EQ(32, group_lru_test_backends.at("b").sampling_calls);
    }
    EXPECT_EQ(0, cache_reclaimer_->get_cache_reclaimer_group_lru_collected_instance_count_metrics());
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_group_lru_partial_plan_count_metrics());
    EXPECT_EQ(slow_task_limit, cache_reclaimer_->in_flight_sampling_tasks_.load());
    release_sampling.set_value();
    EXPECT_TRUE(WaitUntil([this] { return cache_reclaimer_->in_flight_sampling_tasks_.load() == 0; }));
}

TEST_F(CacheReclaimerTest, TestGroupLruLocationTimeoutYieldsForOneRound) {
    const auto group = SetUpGroupLruScenario();
    group_lru_eligibility_warnings = 0;
    stub_.set(ADDR(LoggerBroker, Log), CountGroupLruEligibilityWarnings);
    cache_reclaimer_->sampling_size_per_task_ = 0;
    const auto sampling_timeout_ms = cache_reclaimer_->future_timeout_ms_.load();
    cache_reclaimer_->future_timeout_ms_ = 100;
    auto &rotation = cache_reclaimer_->group_lru_rotation_by_group_[group->name()];
    auto &a = group_lru_test_backends.at("a");
    a.location_delay = std::chrono::milliseconds(200);

    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ((std::vector<std::string>{"a"}), group_lru_location_reads);
    EXPECT_EQ((std::deque<std::string>{"b", "a"}), rotation.instance_ids);
    EXPECT_EQ("a", rotation.timed_out_instance);
    EXPECT_TRUE(HasNoSubmittedDelRequests());
    ExpectGroupLruReadMetrics(20, 10, 1);
    const auto expected_warnings = LoggerBroker::IsLevelEnable(Logger::LEVEL_WARN) ? 1u : 0u;
    EXPECT_EQ(expected_warnings, group_lru_eligibility_warnings.load());

    // A is still coldest. Skipping its eligibility read (not its sampling)
    // allows B to make progress with its own two-key budget.
    cache_reclaimer_->future_timeout_ms_ = sampling_timeout_ms;
    DelayGroupLruSamplingUntilPeerCollected("b");
    group_lru_location_reads.clear();
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ(2, a.sampling_calls);
    ExpectGroupLruReadMetrics(30, 20, 2);
    EXPECT_EQ((std::vector<std::string>{"b"}), group_lru_location_reads);
    EXPECT_EQ((std::vector<std::pair<std::string, std::int64_t>>{{"b", 11}, {"b", 12}}), GroupLruSubmittedBlocks());
    EXPECT_FALSE(rotation.timed_out_instance);
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_group_lru_failed_instance_count_metrics());
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_group_lru_deadline_count_metrics());
    EXPECT_EQ(2, cache_reclaimer_->get_cache_reclaimer_group_lru_partial_plan_count_metrics());

    group_lru_test_backends.at("b").sampling_hook = {};
    cache_reclaimer_->future_timeout_ms_ = 100;
    group_lru_location_reads.clear();
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ((std::vector<std::string>{"a"}), group_lru_location_reads);
    EXPECT_EQ("a", rotation.timed_out_instance);
    ExpectGroupLruReadMetrics(50, 30, 3);
    EXPECT_EQ(2, cache_reclaimer_->get_cache_reclaimer_group_lru_deadline_count_metrics());
    EXPECT_EQ(expected_warnings, group_lru_eligibility_warnings.load());
}

TEST_F(CacheReclaimerTest, TestGroupLruTimeoutDoesNotExcludeOnlyNonemptySample) {
    const auto group = SetUpGroupLruScenario();
    auto &rotation = cache_reclaimer_->group_lru_rotation_by_group_[group->name()];
    rotation.timed_out_instance = "a";
    group_lru_test_backends.at("b").keys.clear();
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ((std::vector<std::pair<std::string, std::int64_t>>{{"a", 1}, {"a", 2}}), GroupLruSubmittedBlocks());
    EXPECT_FALSE(rotation.timed_out_instance);
}

TEST_F(CacheReclaimerTest, TestGroupLruTimeoutDiscardsIncompleteInstance) {
    const auto group = SetUpGroupLruScenario({"a"});
    group->cache_config()->reclaim_strategy()->set_max_slices_per_group(1);
    cache_reclaimer_->sampling_size_ = 600;
    cache_reclaimer_->batching_size_ = 300;
    cache_reclaimer_->sampling_size_per_task_ = 0;
    cache_reclaimer_->future_timeout_ms_ = 100;
    SetGroupLruKeys("a", 600);
    // Delay only the second read, after 256 keys have already qualified.
    group_lru_location_read_hook = [] {
        group_lru_test_backends.at("a").location_delay = std::chrono::milliseconds(200);
    };
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ(2, group_lru_read_keys.size());
    EXPECT_TRUE(HasNoSubmittedDelRequests());
    EXPECT_EQ(0, cache_reclaimer_->get_cache_reclaimer_group_lru_candidate_count_metrics());
    EXPECT_EQ("a", cache_reclaimer_->group_lru_rotation_by_group_.at(group->name()).timed_out_instance);
}

TEST_F(CacheReclaimerTest, TestGroupLruTimeoutRetainsOnlyFullyCheckedInstances) {
    const auto group = SetUpGroupLruScenario({"a", "b", "c"});
    group->cache_config()->reclaim_strategy()->set_max_slices_per_group(1);
    cache_reclaimer_->sampling_size_ = 400;
    cache_reclaimer_->batching_size_ = 200;
    cache_reclaimer_->sampling_size_per_task_ = 0;
    cache_reclaimer_->future_timeout_ms_ = 100;
    SetGroupLruKeys("a", 400);
    SetGroupLruKeys("b", 50);
    SetGroupLruKeys("c", 400);
    // The first window checks all of B and 103 keys each from A and C.
    // A times out in the second window, leaving only B's 50 keys in the budget.
    group_lru_location_read_hook = [] {
        group_lru_test_backends.at("a").location_delay = std::chrono::milliseconds(200);
    };
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ((std::vector<std::string>{"a", "b", "c", "a"}), group_lru_location_reads);
    ExpectGroupLruReadMetrics(850, 384, 4);
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_group_lru_collected_instance_count_metrics());
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_group_lru_failed_instance_count_metrics());
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_group_lru_deadline_count_metrics());
    EXPECT_EQ(50, cache_reclaimer_->get_cache_reclaimer_group_lru_candidate_count_metrics());
    const auto submitted = GroupLruSubmittedBlocks();
    ASSERT_EQ(25, submitted.size());
    for (std::size_t i = 0; i < submitted.size(); ++i) {
        EXPECT_EQ("b", submitted[i].first);
        EXPECT_EQ(i + 1, submitted[i].second);
    }
}

TEST_F(CacheReclaimerTest, TestGroupLruEmptySampleKeepsLastSortDuration) {
    const auto group = SetUpGroupLruScenario({"a"});
    group_lru_test_backends.at("a").keys.clear();
    cache_reclaimer_->METRICS_(cache_reclaimer, group_lru_sort_duration_us) = -1;
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ(-1, cache_reclaimer_->get_cache_reclaimer_group_lru_sort_duration_us_metrics());
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_group_lru_collected_instance_count_metrics());
    EXPECT_TRUE(group_lru_location_reads.empty());
}

TEST_F(CacheReclaimerTest, TestGroupLruResumesPartialSampleAfterWorkerContention) {
    const auto group = SetUpGroupLruScenario({"a"});
    CheckSamplingResumesAfterWorkerContention(group_lru_test_mutex, [&] {
        return cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress;
    });
    EXPECT_EQ(5u, group_lru_test_backends.at("a").sampling_calls);
}

TEST_F(CacheReclaimerTest, TestGroupLruUsesCompleteSampleWhenAnotherInstanceLosesWorker) {
    const auto group = SetUpGroupLruScenario();
    auto &reclaimer = *cache_reclaimer_;
    reclaimer.future_timeout_ms_ = 1000;
    reclaimer.active_filter_tasks_ = reclaimer.workers_.size() - 1;
    // With two keys per task, a gets one task and b gets three.
    reclaimer.sampling_size_ = 4;
    key_count_by_meta_indexer[meta_indexers_by_instance.at("a").get()] = 1;
    group_lru_test_backends.at("b").sampling_hook = [&] { reclaimer.active_filter_tasks_ = reclaimer.workers_.size(); };
    const auto result = reclaimer.TryReclaimOnGroup(request_context_, group);
    reclaimer.active_filter_tasks_ = 0;
    EXPECT_TRUE(result.made_progress);
    EXPECT_EQ((std::vector<std::string>{"a"}), group_lru_location_reads);
    EXPECT_EQ(1u, group_lru_test_backends.at("b").sampling_calls);
}

TEST_F(CacheReclaimerTest, TestGroupLruSaturatedPoolDoesNotAdvanceSamplingQueue) {
    const auto group = SetUpGroupLruScenario();
    cache_reclaimer_->in_flight_sampling_tasks_ = cache_reclaimer_->workers_.size();
    cache_reclaimer_->METRICS_(cache_reclaimer, group_lru_sort_duration_us) = -1;
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    cache_reclaimer_->in_flight_sampling_tasks_ = 0;
    EXPECT_EQ(-1, cache_reclaimer_->get_cache_reclaimer_group_lru_sort_duration_us_metrics());
    EXPECT_EQ(0, group_lru_test_backends.at("a").sampling_calls);
    EXPECT_EQ((std::deque<std::string>{"a", "b"}),
              cache_reclaimer_->group_lru_rotation_by_group_.at(group->name()).instance_ids);
    EXPECT_TRUE(HasNoSubmittedDelRequests());
}

TEST_F(CacheReclaimerTest, TestGroupLruPriorityWaiterSamplingTimeoutYieldsNextRound) {
    const auto group = SetUpGroupLruScenario();
    cache_reclaimer_->sampling_size_per_task_ = 0;
    const auto sampling_timeout_ms = cache_reclaimer_->future_timeout_ms_.load();
    cache_reclaimer_->future_timeout_ms_ = 100;
    auto &rotation = cache_reclaimer_->group_lru_rotation_by_group_[group->name()];
    rotation.instance_ids = {"a", "b"};
    rotation.prioritize_location_waiter = true;
    // With A still sampling, B is the only complete sample. It should not
    // lose its turn to a stale Location timeout when the deadline expires.
    rotation.timed_out_instance = "b";
    std::promise<void> release_sampling;
    const auto sampling_released = release_sampling.get_future().share();
    group_lru_test_backends.at("a").sampling_hook = [sampling_released] { sampling_released.wait(); };

    // The protected waiter cannot complete this round. It must not retain
    // priority forever while B repeatedly completes sampling without a read.
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_group_lru_deadline_count_metrics());
    EXPECT_GE(cache_reclaimer_->in_flight_sampling_tasks_.load(), 1);
    release_sampling.set_value();
    ASSERT_TRUE(WaitUntil([this] { return cache_reclaimer_->in_flight_sampling_tasks_.load() == 0; }));
    EXPECT_TRUE(group_lru_location_reads.empty());
    EXPECT_TRUE(HasNoSubmittedDelRequests());
    EXPECT_EQ((std::deque<std::string>{"b", "a"}), rotation.instance_ids);
    EXPECT_TRUE(rotation.prioritize_location_waiter);
    EXPECT_FALSE(rotation.timed_out_instance);

    cache_reclaimer_->future_timeout_ms_ = sampling_timeout_ms;
    group_lru_test_backends.at("a").sampling_hook = {};
    // B's next sample is in the required prefix, but A is still colder.
    group_lru_test_backends.at("b").times[11] = "1012";
    DelayGroupLruSamplingUntilPeerCollected("b");
    EXPECT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    ASSERT_FALSE(group_lru_location_reads.empty());
    EXPECT_EQ("b", group_lru_location_reads.front());
    EXPECT_FALSE(rotation.prioritize_location_waiter);
    const auto blocks = GroupLruSubmittedBlocks();
    ASSERT_FALSE(blocks.empty());
    EXPECT_EQ("a", blocks.front().first);
}

TEST_F(CacheReclaimerTest, TestGroupLruPriorityWaiterSamplingFailureReleasesReadyPeers) {
    const auto group = SetUpGroupLruScenario();
    cache_reclaimer_->sampling_size_per_task_ = 0;
    auto &rotation = cache_reclaimer_->group_lru_rotation_by_group_[group->name()];
    rotation.instance_ids = {"a", "b"};
    rotation.prioritize_location_waiter = true;
    group_lru_test_backends.at("a").fail_sampling_call = 1;

    EXPECT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ((std::vector<std::pair<std::string, std::int64_t>>{{"b", 1}, {"b", 2}}), GroupLruSubmittedBlocks());
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_group_lru_failed_instance_count_metrics());
    ASSERT_FALSE(group_lru_location_reads.empty());
    EXPECT_TRUE(std::all_of(
        group_lru_location_reads.begin(), group_lru_location_reads.end(), [](const auto &id) { return id == "b"; }));
}

TEST_F(CacheReclaimerTest, TestGroupLruRemovedWaiterPreservesNextLocationPriority) {
    const auto group = SetUpGroupLruScenario();
    cache_reclaimer_->sampling_size_per_task_ = 0;
    auto &rotation = cache_reclaimer_->group_lru_rotation_by_group_[group->name()];
    rotation.instance_ids = {"removed", "b", "a"};
    rotation.prioritize_location_waiter = true;
    rotation.timed_out_instance = "removed";
    // B1 ties A1, so A1 sorts first but the waiter B must be read first.
    group_lru_test_backends.at("b").times[1] = "1001";
    group_lru_test_backends.at("a").location_error = ErrorCode::EC_ERROR;
    DelayGroupLruSamplingUntilPeerCollected("b");

    EXPECT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    ASSERT_FALSE(group_lru_location_reads.empty());
    EXPECT_EQ((std::vector<std::string>{"b", "a"}), group_lru_location_reads);
    EXPECT_EQ(10, cache_reclaimer_->get_cache_reclaimer_group_lru_candidate_count_metrics());
    EXPECT_EQ((std::deque<std::string>{"b", "a"}), rotation.instance_ids);
    EXPECT_EQ((std::vector<std::pair<std::string, std::int64_t>>{{"b", 1}, {"b", 2}}), GroupLruSubmittedBlocks());
}

TEST_F(CacheReclaimerTest, TestGroupLruSaturatedPoolPreservesLocationWaiter) {
    const auto group = SetUpGroupLruScenario();
    auto &rotation = cache_reclaimer_->group_lru_rotation_by_group_[group->name()];
    rotation.instance_ids = {"b", "a"};
    rotation.prioritize_location_waiter = true;
    rotation.timed_out_instance = "a";
    cache_reclaimer_->in_flight_sampling_tasks_ = cache_reclaimer_->workers_.size();
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    cache_reclaimer_->in_flight_sampling_tasks_ = 0;
    EXPECT_EQ((std::deque<std::string>{"b", "a"}), rotation.instance_ids);
    EXPECT_TRUE(rotation.prioritize_location_waiter);
    EXPECT_EQ("a", rotation.timed_out_instance);
    EXPECT_TRUE(group_lru_location_reads.empty());
    EXPECT_TRUE(HasNoSubmittedDelRequests());
}

TEST_F(CacheReclaimerTest, TestParallelPauseCountsOnlyIssuedEligibilityReads) {
    const auto group = SetUpGroupLruScenario({"a"});
    group->cache_config()->reclaim_strategy()->set_max_slices_per_group(4);
    group->cache_config()->reclaim_strategy()->set_group_lru_location_read_batch_size(2);
    cache_reclaimer_->batching_size_ = 8;
    cache_reclaimer_->sampling_size_per_task_ = 0;
    group_lru_location_read_hook = [this] { cache_reclaimer_->Pause(); };
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    ASSERT_FALSE(group_lru_read_keys.empty());
    ExpectGroupLruReadMetrics(10, 2 * group_lru_read_keys.size(), group_lru_read_keys.size());
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_group_lru_failed_instance_count_metrics());
    EXPECT_TRUE(HasNoSubmittedDelRequests());
}

TEST_F(CacheReclaimerTest, TestPauseBeforeSerialEligibilityReadDoesNotFailInstance) {
    SetUpGroupLruScenario({"a"});
    CacheReclaimer::GroupLruPlan plan;
    plan.items.push_back({instance_infos.front(), 1});
    CacheReclaimer::GroupLruCandidatePool pool(1, 1);
    pool.samples.push_back({0, 1, 1});
    pool.stats.target = 1;
    pool.states.resize(1);
    pool.states.front().collected = true;
    pool.deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    cache_reclaimer_->Pause();
    EXPECT_FALSE(cache_reclaimer_->FilterGroupLruCandidates(request_context_, {}, plan, pool));
    EXPECT_FALSE(pool.states.front().failed);
    EXPECT_EQ(0u, pool.stats.eligibility_read_batches);
    EXPECT_TRUE(group_lru_read_keys.empty());
}

TEST_F(CacheReclaimerTest, TestGroupLruStopDuringEligibilityRead) {
    const auto group = SetUpGroupLruScenario();
    group_lru_location_read_hook = [this] { cache_reclaimer_->job_state_flag_ = false; };
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ(1, group_lru_read_keys.size());
    ExpectGroupLruReadMetrics(20, 10, 1);
    EXPECT_TRUE(HasNoSubmittedDelRequests());
    EXPECT_EQ(0, cache_reclaimer_->get_cache_reclaimer_group_lru_candidate_count_metrics());
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_group_lru_failed_instance_count_metrics());
    EXPECT_FALSE(cache_reclaimer_->group_lru_rotation_by_group_.at(group->name()).timed_out_instance);
}

TEST_F(CacheReclaimerTest, TestGroupLruPauseDuringCollectionDoesNotSubmitPartialResults) {
    const auto group = SetUpGroupLruScenario();
    group_lru_location_read_hook = [reclaimer = cache_reclaimer_.get()] { reclaimer->Pause(); };
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_TRUE(HasNoSubmittedDelRequests());
    EXPECT_EQ(0, cache_reclaimer_->pending_delete_handler_count_);
    EXPECT_EQ(0, cache_reclaimer_->get_cache_reclaimer_group_lru_collected_instance_count_metrics());
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_group_lru_failed_instance_count_metrics());
    EXPECT_EQ((std::deque<std::string>{"b", "a"}),
              cache_reclaimer_->group_lru_rotation_by_group_.at(group->name()).instance_ids);
}

TEST_F(CacheReclaimerTest, GroupLruDiscardsPrefetchedLocationsAfterEpochChange) {
    const auto group = SetUpGroupLruScenario({"a"});
    cache_reclaimer_->SetPrimaryEpochProvider([] { return uint64_t{1}; });
    group_lru_location_read_hook = [this] { cache_reclaimer_->SetPrimaryEpochProvider([] { return uint64_t{2}; }); };
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_FALSE(group_lru_location_reads.empty());
    EXPECT_TRUE(HasNoSubmittedDelRequests());

    group_lru_location_read_hook = {};
    EXPECT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
}

TEST_F(CacheReclaimerTest, TestGroupLruFullPendingBudgetAvoidsSampling) {
    const auto group = SetUpGroupLruScenario();
    std::vector<std::shared_ptr<DeleteReservation>> occupied;
    const auto slots = spe_->Deletes().RemainingRequests(DeleteSource::Reclaimer);
    for (uint64_t i = 0; i < slots; ++i) {
        occupied.push_back(spe_->Deletes().TryReserve(DeleteSource::Reclaimer, {}));
        ASSERT_TRUE(occupied.back());
    }
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ(0, group_lru_test_backends.at("a").sampling_calls);
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_group_lru_backpressure_stop_count_metrics());
}

TEST_F(CacheReclaimerTest, TestGroupLruFiltersProtectedLocationsBeforeTopBAndCreditsOnlyDeletedKeys) {
    const auto group = SetUpGroupLruScenario();
    auto &data = group_lru_test_backends.at("a");
    const auto reporter = MakeCacheLocation("reporter",
                                            CacheLocationStatus::CLS_SERVING,
                                            DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                                            "nfs://reporter/key?size=10");
    data.locations[1] = {{"reporter", reporter}};
    cache_reclaimer_->pending_locations_.insert({"a", 2, "loc"});
    data.locations[3] = {{"copy_target",
                          MakeCacheLocation("copy_target",
                                            CacheLocationStatus::CLS_WRITING,
                                            DataStorageType::DATA_STORAGE_TYPE_NFS,
                                            "nfs://store/target?size=1")}};
    mm_->DebugInsertActiveCopyTask("a", 3, "copy_target");
    data.locations[4].emplace("reporter", reporter);
    EXPECT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ((std::vector<std::pair<std::string, std::int64_t>>{{"a", 4}, {"a", 5}, {"a", 6}, {"a", 7}}),
              GroupLruSubmittedBlocks());
    EXPECT_EQ(3, cache_reclaimer_->GetPredictedDeletedKeys(group->name()));
    for (const auto &request : SubmittedDelRequestsSnapshot()) {
        for (const auto &locations : request.location_ids) {
            EXPECT_EQ((std::vector<std::string>{"loc"}), locations);
        }
    }
}

TEST_F(CacheReclaimerTest, TestGroupLruZeroTimeCandidatesStillRequireDeletableLocations) {
    const auto group = SetUpGroupLruScenario();
    auto &missing = group_lru_test_backends.at("a");
    missing.times.clear();
    missing.locations.clear();
    missing.location_error = ErrorCode::EC_NOENT;
    group_lru_test_backends.at("b").times.clear();
    cache_reclaimer_->pending_locations_.insert({"b", 1, "loc"});

    EXPECT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ((std::vector<std::pair<std::string, std::int64_t>>{{"b", 2}, {"b", 3}, {"b", 4}, {"b", 5}}),
              GroupLruSubmittedBlocks());
    EXPECT_EQ(4, cache_reclaimer_->GetPredictedDeletedKeys(group->name()));
}

TEST_F(CacheReclaimerTest, TestGroupLruPendingQuotaIsAppliedAfterGlobalOrdering) {
    const auto group = SetUpGroupLruScenario();
    for (auto &[key, time] : group_lru_test_backends.at("b").times) {
        time = std::to_string(key);
    }
    auto quota = spe_->Deletes().TryReserve(DeleteSource::Reclaimer,
                                            NonPaceDemand(group->name(),
                                                          DataStorageType::DATA_STORAGE_TYPE_NFS,
                                                          spe_->Deletes().limits.reclaimer_per_group_type.locations - 1,
                                                          0));
    ASSERT_TRUE(quota);
    EXPECT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ((std::vector<std::pair<std::string, std::int64_t>>{{"b", 1}}), GroupLruSubmittedBlocks());
    EXPECT_EQ(4, cache_reclaimer_->get_cache_reclaimer_group_lru_selected_block_count_metrics());
}

TEST_F(CacheReclaimerTest, TestGroupLruDoesNotRefillOutsideTopBAfterLocationChanges) {
    const auto group = SetUpGroupLruScenario();
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 1));
    // Interleave an ineligible B key between A's two coldest keys so B's read
    // runs after A's eligibility read has cached a:1 and a:2.
    group_lru_test_backends.at("a").times[1] = "1";
    group_lru_test_backends.at("b").times[1] = "2";
    group_lru_test_backends.at("a").times[2] = "3";
    group_lru_test_backends.at("b").locations[1].clear();
    group_lru_location_read_hook = [this] {
        // Mark the selected A keys pending after discovery and before admission.
        if (group_lru_location_reads.back() == "b") {
            cache_reclaimer_->pending_locations_.insert(CacheReclaimer::PendingLocationKey{"a", 1, "loc"});
            cache_reclaimer_->pending_locations_.insert(CacheReclaimer::PendingLocationKey{"a", 2, "loc"});
        }
    };
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_TRUE(HasNoSubmittedDelRequests());
    EXPECT_EQ(2, cache_reclaimer_->get_cache_reclaimer_group_lru_selected_block_count_metrics());
}

TEST_F(CacheReclaimerTest, TestGroupLruReusesEligibilityLocationsAndRespectsPending) {
    const auto group = SetUpGroupLruScenario({"a", "b"});
    cache_reclaimer_->sampling_size_per_task_ = 0;
    cache_reclaimer_->sampling_size_ = 2;
    cache_reclaimer_->batching_size_ = 2;
    SetGroupLruKeys("a", 2);
    SetGroupLruKeys("b", 2);
    // Cold order: a:1 (t=1), b:1 (t=2), a:2 (t=3), b:2 (t=4).
    group_lru_test_backends.at("a").times[1] = "1";
    group_lru_test_backends.at("b").times[1] = "2";
    group_lru_test_backends.at("a").times[2] = "3";
    group_lru_test_backends.at("b").times[2] = "4";
    group_lru_location_read_hook = [this] {
        // After instance "a" finishes eligibility screening (so a:1 is already
        // cached as eligible), mark a:1 pending before admission runs.
        if (group_lru_location_reads.back() == "b") {
            cache_reclaimer_->pending_locations_.insert(CacheReclaimer::PendingLocationKey{"a", 1, "loc"});
        }
    };
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ((std::vector<std::string>{"a", "b"}), group_lru_location_reads);
    EXPECT_EQ((std::vector<std::pair<std::string, std::int64_t>>{{"b", 1}, {"a", 2}, {"b", 2}}),
              GroupLruSubmittedBlocks());
}

TEST_F(CacheReclaimerTest, TestGroupLruReusesKeepBothColdReplicaProtection) {
    const auto group = SetUpGroupLruScenario();
    auto migration = std::make_shared<MigrationStrategy>();
    migration->set_source_storage_name("hot");
    migration->set_target_storage_name("cold");
    group->cache_config_->set_migration_strategies({migration});
    group_lru_test_backends.at("a").locations[1] = {
        {"hot",
         MakeCacheLocation(
             "hot", CacheLocationStatus::CLS_SERVING, DataStorageType::DATA_STORAGE_TYPE_NFS, "nfs://hot/key?size=1")},
        {"cold",
         MakeCacheLocation("cold",
                           CacheLocationStatus::CLS_SERVING,
                           DataStorageType::DATA_STORAGE_TYPE_NFS,
                           "nfs://cold/key?size=1")},
    };
    // Exercise the eviction path only; migration scheduling has separate coverage.
    EXPECT_TRUE(
        cache_reclaimer_
            ->TryReclaimOnGroupLru(request_context_, group, group->quota(), instance_infos, group->cache_budget())
            .made_progress);
    const auto requests = SubmittedDelRequestsSnapshot();
    ASSERT_FALSE(requests.empty());
    ASSERT_EQ(1, requests[0].block_keys.front());
    EXPECT_EQ((std::vector<std::string>{"hot"}), requests[0].location_ids.front());
    EXPECT_EQ(3, cache_reclaimer_->GetPredictedDeletedKeys(group->name()));
}

TEST_F(CacheReclaimerTest, TestGroupLruPolicySwitchPreservesInflightCredit) {
    const auto group = SetUpGroupLruScenario();
    AddMetaIndexerForInstance("a", 50, 32);
    AddMetaIndexerForInstance("b", 50, 32);
    group->quota_.set_capacity(124);
    EXPECT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    const auto credit = cache_reclaimer_->credited_delete_bytes_by_group_.at(group->name());
    for (const auto mode :
         {InstanceReclaimBudgetPolicy::USAGE_PROPORTIONAL, InstanceReclaimBudgetPolicy::FIXED_PER_INSTANCE}) {
        group->cache_config_->reclaim_strategy_->set_instance_reclaim_budget_policy(mode);
        EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
        EXPECT_TRUE(cache_reclaimer_->group_lru_rotation_by_group_.empty());
        EXPECT_EQ(credit, cache_reclaimer_->credited_delete_bytes_by_group_.at(group->name()));
        EXPECT_EQ(1, cache_reclaimer_->pending_delete_handler_count_);
    }
}

TEST_F(CacheReclaimerTest, TestFairRotationKeepsWaitingOrderAcrossPlanChanges) {
    const std::string group = "rotation_group";
    auto plan = MakeFairRotationPlan({"a", "b", "c"});
    EXPECT_EQ((std::vector<std::size_t>{0, 1, 2}), cache_reclaimer_->PrepareFairExecutionOrder(group, plan));
    cache_reclaimer_->fair_rotation_by_group_[group].instance_ids = {"b", "c", "a"};

    // A new largest Instance joins last; fresh ranking does not overtake waiting IDs.
    plan = MakeFairRotationPlan({"new_largest", "a", "b", "c"});
    plan.items[2].batch_size = 7;
    const auto order = cache_reclaimer_->PrepareFairExecutionOrder(group, plan);
    EXPECT_EQ((std::vector<std::size_t>{2, 3, 1, 0}), order);
    EXPECT_EQ((std::vector<std::string>{"b", "c", "a", "new_largest"}), FairRotationOrder(group));
    ASSERT_FALSE(order.empty());
    EXPECT_EQ(7, plan.items[order.front()].batch_size);

    // Absence covers deletion, missing Indexer and zero final budget alike.
    plan = MakeFairRotationPlan({"new_largest", "a", "c"});
    EXPECT_EQ((std::vector<std::size_t>{2, 1, 0}), cache_reclaimer_->PrepareFairExecutionOrder(group, plan));
    EXPECT_EQ((std::vector<std::string>{"c", "a", "new_largest"}), FairRotationOrder(group));

    plan = MakeFairRotationPlan({"b", "new_largest", "a", "c"});
    EXPECT_EQ((std::vector<std::size_t>{3, 2, 1, 0}), cache_reclaimer_->PrepareFairExecutionOrder(group, plan));
    const auto waiting_order = FairRotationOrder(group);
    EXPECT_EQ((std::vector<std::string>{"c", "a", "new_largest", "b"}), waiting_order);
    EXPECT_TRUE(cache_reclaimer_->PrepareFairExecutionOrder(group, MakeFairRotationPlan({})).empty());
    EXPECT_EQ(waiting_order, FairRotationOrder(group));
}

TEST_F(CacheReclaimerTest, TestFairRotationIsolatesGroupsAndPrunesDeletedGroups) {
    const auto group = InstanceGroupFactory();
    const auto plan = MakeFairRotationPlan({"a", "b"});
    EXPECT_EQ((std::vector<std::size_t>{0, 1}), cache_reclaimer_->PrepareFairExecutionOrder(group->name(), plan));
    EXPECT_EQ((std::vector<std::size_t>{0, 1}), cache_reclaimer_->PrepareFairExecutionOrder("deleted_group", plan));
    cache_reclaimer_->fair_rotation_by_group_[group->name()].instance_ids = {"b", "a"};
    EXPECT_EQ((std::vector<std::string>{"a", "b"}), FairRotationOrder("deleted_group"));

    cache_reclaimer_->PruneFairRotationStates({group, nullptr});
    EXPECT_EQ(1, cache_reclaimer_->fair_rotation_by_group_.size());
    EXPECT_EQ((std::vector<std::string>{"b", "a"}), FairRotationOrder(group->name()));
    EXPECT_TRUE(FairRotationOrder("deleted_group").empty());
    cache_reclaimer_->PruneFairRotationStates({});
    EXPECT_TRUE(cache_reclaimer_->fair_rotation_by_group_.empty());
}

TEST_F(CacheReclaimerTest, TestFairRotationServesSmallInstanceAcrossCreditLimitedRounds) {
    const auto group = SetUpFairRotationScenario();
    const std::vector<std::string> expected_order = {"large", "medium", "small", "large", "medium", "small"};
    for (std::size_t round = 0; round < expected_order.size(); ++round) {
        const auto result = cache_reclaimer_->TryReclaimOnGroup(request_context_, group);
        EXPECT_TRUE(result.water_level_exceeded);
        EXPECT_TRUE(result.made_progress);
        const auto requests = SubmittedDelRequestsSnapshot();
        ASSERT_EQ(round + 1, requests.size());
        EXPECT_EQ(expected_order[round], requests.back().instance_id);
        EXPECT_EQ(50,
                  cache_reclaimer_->credited_delete_bytes_by_group_.at(
                      group->name())[static_cast<std::size_t>(DataStorageType::DATA_STORAGE_TYPE_NFS)]);
        EXPECT_EQ(1, cache_reclaimer_->pending_delete_handler_count_);

        const auto waiting_order = FairRotationOrder(group->name());
        for (int idle_round = 0; idle_round < 2; ++idle_round) {
            const auto idle = cache_reclaimer_->TryReclaimOnGroup(request_context_, group);
            EXPECT_FALSE(idle.water_level_exceeded);
            EXPECT_FALSE(idle.made_progress);
            EXPECT_EQ(waiting_order, FairRotationOrder(group->name()));
            EXPECT_EQ(round + 1, SampleReclaimRequestsSnapshot().size());
        }
        // Clearing in-flight credit exposes the same pressure without changing usage ranks.
        CompleteSubmittedDelete(round, {ErrorCode::EC_OK, ""});
        cache_reclaimer_->HandleDelRes();
    }
    EXPECT_EQ(6, cache_reclaimer_->get_cache_reclaimer_fair_rotation_advance_count_metrics());
    EXPECT_EQ(4, cache_reclaimer_->get_cache_reclaimer_fair_rotation_resume_count_metrics());
    EXPECT_EQ(6, cache_reclaimer_->get_cache_reclaimer_fair_plan_truncated_count_metrics());
}

TEST_F(CacheReclaimerTest, TestFairRotationUsesFreshBudgetWithoutResettingWaitingOrder) {
    const auto group = SetUpFairRotationScenario();
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    CompleteSubmittedDelete(0, {ErrorCode::EC_OK, ""});
    cache_reclaimer_->HandleDelRes();

    // The waiting medium Instance now has a different budget, not last round's 90 samples.
    meta_indexers_by_instance.at("large")->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 200);
    meta_indexers_by_instance.at("medium")->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 700);
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    auto samples = SampleReclaimRequestsSnapshot();
    ASSERT_EQ(2, samples.size());
    EXPECT_EQ(std::make_pair(std::string{"medium"}, std::int64_t{100}), samples.back());
    CompleteSubmittedDelete(1, {ErrorCode::EC_OK, ""});
    cache_reclaimer_->HandleDelRes();

    // Swapping the large ranks again cannot move the still-waiting small Instance back.
    meta_indexers_by_instance.at("large")->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 700);
    meta_indexers_by_instance.at("medium")->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 200);
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    samples = SampleReclaimRequestsSnapshot();
    ASSERT_EQ(3, samples.size());
    EXPECT_EQ(std::make_pair(std::string{"small"}, std::int64_t{30}), samples.back());
    ASSERT_EQ(3, SubmittedDelRequestCount());
    EXPECT_EQ("small", SubmittedDelRequestsSnapshot().back().instance_id);
}

TEST_F(CacheReclaimerTest, TestFairRotationContinuesMultipleItemsAndResumesAtNextItem) {
    const auto group = SetUpFairRotationScenario();
    group->quota_.set_capacity(1150); // 80-byte gap requires two 50-byte requests.
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    auto requests = SubmittedDelRequestsSnapshot();
    ASSERT_EQ(2, requests.size());
    EXPECT_EQ("large", requests[0].instance_id);
    EXPECT_EQ("medium", requests[1].instance_id);
    EXPECT_EQ((std::vector<std::string>{"small", "large", "medium"}), FairRotationOrder(group->name()));

    CompleteSubmittedDelete(0, {ErrorCode::EC_OK, ""});
    CompleteSubmittedDelete(1, {ErrorCode::EC_OK, ""});
    cache_reclaimer_->HandleDelRes();
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    requests = SubmittedDelRequestsSnapshot();
    ASSERT_EQ(4, requests.size());
    EXPECT_EQ("small", requests[2].instance_id);
    EXPECT_EQ("large", requests[3].instance_id);
    EXPECT_EQ((std::vector<std::string>{"medium", "small", "large"}), FairRotationOrder(group->name()));
    EXPECT_EQ(4, SampleReclaimRequestsSnapshot().size());
}

TEST_F(CacheReclaimerTest, TestFairRotationSamplingFailureYieldsToWaitingInstances) {
    const auto group = SetUpFairRotationScenario();
    sample_reclaim_results = {ErrorCode::EC_ERROR, ErrorCode::EC_OK};
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    const auto samples = SampleReclaimRequestsSnapshot();
    ASSERT_EQ(2, samples.size());
    EXPECT_EQ("large", samples[0].first);
    EXPECT_EQ("medium", samples[1].first);
    ASSERT_EQ(1, SubmittedDelRequestCount());
    EXPECT_EQ("medium", SubmittedDelRequestsSnapshot().front().instance_id);
    EXPECT_EQ((std::vector<std::string>{"small", "large", "medium"}), FairRotationOrder(group->name()));
    EXPECT_EQ(2, cache_reclaimer_->get_cache_reclaimer_fair_rotation_advance_count_metrics());

    CompleteSubmittedDelete(0, {ErrorCode::EC_OK, ""});
    cache_reclaimer_->HandleDelRes();
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ("small", SubmittedDelRequestsSnapshot().back().instance_id);
}

TEST_F(CacheReclaimerTest, TestFairRotationRejectedRequestYieldsWithoutAddingCredit) {
    const auto group = SetUpFairRotationScenario();
    spe_submit_accepted_by_instance["large"] = false;
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    const auto attempts = SubmittedDelRequestsSnapshot();
    ASSERT_EQ(2, attempts.size());
    EXPECT_EQ("large", attempts[0].instance_id);
    EXPECT_EQ("medium", attempts[1].instance_id);
    EXPECT_EQ(1, cache_reclaimer_->pending_delete_handler_count_);
    EXPECT_EQ(50,
              cache_reclaimer_->credited_delete_bytes_by_group_.at(
                  group->name())[static_cast<std::size_t>(DataStorageType::DATA_STORAGE_TYPE_NFS)]);
    EXPECT_EQ((std::vector<std::string>{"small", "large", "medium"}), FairRotationOrder(group->name()));

    CompleteSubmittedDelete(0, {ErrorCode::EC_OK, ""});
    cache_reclaimer_->HandleDelRes();
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ("small", SubmittedDelRequestsSnapshot().back().instance_id);
}

TEST_F(CacheReclaimerTest, TestFairRotationEmptyVictimsAreBoundedAndDoNotCountAsProgress) {
    const auto group = SetUpFairRotationScenario();
    batch_get_loc_out_maps = {CacheLocationMap{}};
    const auto result = cache_reclaimer_->TryReclaimOnGroup(request_context_, group);
    EXPECT_TRUE(result.water_level_exceeded);
    EXPECT_FALSE(result.made_progress);
    EXPECT_EQ(3, SampleReclaimRequestsSnapshot().size());
    EXPECT_TRUE(HasNoSubmittedDelRequests());
    EXPECT_EQ(0, cache_reclaimer_->pending_delete_handler_count_);
    EXPECT_TRUE(cache_reclaimer_->credited_delete_bytes_by_group_.empty());
    EXPECT_EQ(3, cache_reclaimer_->get_cache_reclaimer_fair_rotation_advance_count_metrics());
    EXPECT_EQ((std::vector<std::string>{"large", "medium", "small"}), FairRotationOrder(group->name()));
}

TEST_F(CacheReclaimerTest, TestFairRotationRetainsPositionWhenPlanningCannotProceed) {
    const auto group = SetUpFairRotationScenario();
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    CompleteSubmittedDelete(0, {ErrorCode::EC_OK, ""});
    cache_reclaimer_->HandleDelRes();
    const auto waiting_order = FairRotationOrder(group->name());

    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 0));
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ(waiting_order, FairRotationOrder(group->name()));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 100));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 0));
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ(waiting_order, FairRotationOrder(group->name()));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 10));
    list_ins_info_result = ErrorCode::EC_ERROR;
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ(waiting_order, FairRotationOrder(group->name()));
    EXPECT_EQ(1, SampleReclaimRequestsSnapshot().size());
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_fair_rotation_advance_count_metrics());

    list_ins_info_result = ErrorCode::EC_OK;
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ("medium", SubmittedDelRequestsSnapshot().back().instance_id);
}

TEST_F(CacheReclaimerTest, TestFairRotationDropsZeroBudgetAndAppendsReeligibleInstance) {
    const auto group = SetUpFairRotationScenario();
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    CompleteSubmittedDelete(0, {ErrorCode::EC_OK, ""});
    cache_reclaimer_->HandleDelRes();
    meta_indexers_by_instance.at("large")->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 699);
    meta_indexers_by_instance.at("small")->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 1);
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ((std::vector<std::string>{"large", "medium"}), FairRotationOrder(group->name()));
    ASSERT_EQ(2, SampleReclaimRequestsSnapshot().size());
    EXPECT_EQ("medium", SampleReclaimRequestsSnapshot().back().first);

    CompleteSubmittedDelete(1, {ErrorCode::EC_OK, ""});
    cache_reclaimer_->HandleDelRes();
    meta_indexers_by_instance.at("large")->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 600);
    meta_indexers_by_instance.at("small")->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 100);
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ((std::vector<std::string>{"medium", "small", "large"}), FairRotationOrder(group->name()));
    EXPECT_EQ("large", SubmittedDelRequestsSnapshot().back().instance_id);
}

TEST_F(CacheReclaimerTest, TestFairRotationPausePreservesPositionAndStopClearsOnlyQueue) {
    const auto group = SetUpFairRotationScenario();
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    const auto waiting_order = FairRotationOrder(group->name());
    const auto credited_bytes = cache_reclaimer_->credited_delete_bytes_by_group_;
    const auto pending_count = cache_reclaimer_->pending_locations_.size();
    cache_reclaimer_->Pause();
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    cache_reclaimer_->Resume();
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ(waiting_order, FairRotationOrder(group->name()));
    EXPECT_EQ(credited_bytes, cache_reclaimer_->credited_delete_bytes_by_group_);
    EXPECT_EQ(pending_count, cache_reclaimer_->pending_locations_.size());

    CompleteSubmittedDelete(0, {ErrorCode::EC_OK, ""});
    cache_reclaimer_->HandleDelRes();
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ("medium", SubmittedDelRequestsSnapshot().back().instance_id);
    cache_reclaimer_->Stop();
    EXPECT_TRUE(cache_reclaimer_->fair_rotation_by_group_.empty());
    EXPECT_EQ(credited_bytes, cache_reclaimer_->credited_delete_bytes_by_group_);
    EXPECT_EQ(pending_count, cache_reclaimer_->pending_locations_.size());
    EXPECT_EQ(1, cache_reclaimer_->pending_delete_handler_count_);
}

TEST_F(CacheReclaimerTest, TestFairRotationPolicySwitchResetsQueueWithoutResettingCredit) {
    const auto group = SetUpFairRotationScenario();
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    const auto credited_bytes = cache_reclaimer_->credited_delete_bytes_by_group_;
    const auto predicted_keys = cache_reclaimer_->predicted_deleted_keys_by_group_;
    const auto pending_count = cache_reclaimer_->pending_locations_.size();
    group->cache_config_->reclaim_strategy_->set_instance_reclaim_budget_policy(
        InstanceReclaimBudgetPolicy::FIXED_PER_INSTANCE);
    EXPECT_FALSE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_TRUE(cache_reclaimer_->fair_rotation_by_group_.empty());
    EXPECT_EQ(credited_bytes, cache_reclaimer_->credited_delete_bytes_by_group_);
    EXPECT_EQ(predicted_keys, cache_reclaimer_->predicted_deleted_keys_by_group_);
    EXPECT_EQ(pending_count, cache_reclaimer_->pending_locations_.size());
    EXPECT_EQ(1, cache_reclaimer_->pending_delete_handler_count_);

    group->cache_config_->reclaim_strategy_->set_instance_reclaim_budget_policy(
        InstanceReclaimBudgetPolicy::USAGE_PROPORTIONAL);
    CompleteSubmittedDelete(0, {ErrorCode::EC_OK, ""});
    cache_reclaimer_->HandleDelRes();
    ASSERT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    EXPECT_EQ("large", SubmittedDelRequestsSnapshot().back().instance_id);
}

TEST_F(CacheReclaimerTest, OnlyCompleteKvMetaInstancesAreExcludedFromReclaim) {
    cache_reclaimer_->job_state_flag_ = true;
    dummy_meta_indexer->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS, 90);
    auto malformed_reserved = InstanceInfoFactory();
    malformed_reserved->set_instance_id(std::string(kKvMetaInternalInstancePrefix) + "future-format");

    const auto group = InstanceGroupFactory();
    group->quota_.set_capacity(100);
    group->quota_.quota_config_.front().set_capacity(100);
    group->cache_config_->reclaim_strategy_->trigger_strategy_.set_used_percentage(0.8);

    instance_infos = {KvMetaInstanceInfoFactory()};
    const auto kv_meta_only = cache_reclaimer_->TryReclaimOnGroup(request_context_, group);
    EXPECT_FALSE(kv_meta_only.water_level_exceeded);
    EXPECT_FALSE(kv_meta_only.made_progress);
    EXPECT_EQ(0, sample_reclaim_call_counter);
    EXPECT_EQ(0, batch_get_loc_call_counter);
    EXPECT_TRUE(captured_copy_reqs.empty());

    // A caller-selected ordinary instance name must not change legacy
    // maintenance behavior merely because it shares KVMeta's prefix.
    instance_infos = {malformed_reserved};
    const auto ordinary_result = cache_reclaimer_->TryReclaimOnGroup(request_context_, group);
    EXPECT_TRUE(ordinary_result.water_level_exceeded);
    EXPECT_GT(sample_reclaim_call_counter, 0);
}

TEST_F(CacheReclaimerTest, TestFairReclaimUsesWeightedBudgetAndStopsAfterAcceptedCredit) {
    cache_reclaimer_->job_state_flag_ = true;
    spe_submit_auto_complete = false;
    get_out_properties.clear();
    batch_get_loc_out_maps = {CacheLocationMap{
        {"thirty_bytes",
         MakeCacheLocation("thirty_bytes",
                           CacheLocationStatus::CLS_SERVING,
                           DataStorageType::DATA_STORAGE_TYPE_NFS,
                           "nfs://store/key?size=30")},
    }};

    const auto small = InstanceInfoFactory();
    small->set_instance_id("small");
    const auto large = InstanceInfoFactory();
    large->set_instance_id("large");
    AddMetaIndexerForInstance(small->instance_id(), 20);
    AddMetaIndexerForInstance(large->instance_id(), 80);
    // Deliberately put the small Instance first; fair execution must
    // reorder by contribution.
    instance_infos = {small, large};

    const auto group = InstanceGroupFactory();
    group->quota_.set_capacity(100);
    group->cache_config_->reclaim_strategy_->trigger_strategy_.set_used_percentage(0.8);
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 100));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 10));

    const auto result = cache_reclaimer_->TryReclaimOnGroup(request_context_, group);
    EXPECT_TRUE(result.water_level_exceeded);
    EXPECT_TRUE(result.made_progress);
    ASSERT_EQ(1, SubmittedDelRequestCount());
    EXPECT_EQ("large", SubmittedDelRequestsSnapshot().front().instance_id);

    std::int64_t large_sampling_count = 0;
    std::int64_t small_sampling_count = 0;
    for (const auto &[instance_id, sampling_count] : SampleReclaimRequestsSnapshot()) {
        if (instance_id == "large") {
            large_sampling_count += sampling_count;
        } else if (instance_id == "small") {
            small_sampling_count += sampling_count;
        }
    }
    EXPECT_EQ(100, large_sampling_count);
    EXPECT_EQ(0, small_sampling_count);
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_fair_plan_count_metrics());
    EXPECT_EQ(2, cache_reclaimer_->get_cache_reclaimer_fair_effective_instance_count_metrics());
    EXPECT_EQ(2, cache_reclaimer_->get_cache_reclaimer_fair_planned_instance_count_metrics());
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_fair_sampled_instance_count_metrics());
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_fair_submitted_instance_count_metrics());
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_fair_plan_truncated_count_metrics());
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_fair_plan_truncated_instance_count_metrics());
}

TEST_F(CacheReclaimerTest, TestFairReclaimContinuesUntilAcceptedCreditRestoresWaterLevel) {
    cache_reclaimer_->job_state_flag_ = true;
    spe_submit_auto_complete = false;
    sample_reclaim_keys = {1};
    batch_get_loc_out_maps = {CacheLocationMap{
        {"six_bytes",
         MakeCacheLocation("six_bytes",
                           CacheLocationStatus::CLS_SERVING,
                           DataStorageType::DATA_STORAGE_TYPE_NFS,
                           "nfs://store/key?size=6")},
    }};

    const auto instance_a = InstanceInfoFactory();
    instance_a->set_instance_id("a");
    const auto instance_b = InstanceInfoFactory();
    instance_b->set_instance_id("b");
    const auto instance_c = InstanceInfoFactory();
    instance_c->set_instance_id("c");
    AddMetaIndexerForInstance(instance_a->instance_id(), 30);
    AddMetaIndexerForInstance(instance_b->instance_id(), 30);
    AddMetaIndexerForInstance(instance_c->instance_id(), 30);
    instance_infos = {instance_c, instance_b, instance_a};

    const auto group = InstanceGroupFactory();
    group->quota_.set_capacity(100);
    group->cache_config_->reclaim_strategy_->trigger_strategy_.set_used_percentage(0.8);
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 100));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 10));
    cache_reclaimer_->sampling_size_per_task_.store(11);

    const auto result = cache_reclaimer_->TryReclaimOnGroup(request_context_, group);
    EXPECT_TRUE(result.water_level_exceeded);
    EXPECT_TRUE(result.made_progress);
    const auto requests = SubmittedDelRequestsSnapshot();
    ASSERT_EQ(2, requests.size());
    EXPECT_EQ("a", requests[0].instance_id);
    EXPECT_EQ("b", requests[1].instance_id);

    std::map<std::string, std::int64_t> sampled_by_instance;
    for (const auto &[instance_id, sampling_count] : SampleReclaimRequestsSnapshot()) {
        sampled_by_instance[instance_id] += sampling_count;
    }
    EXPECT_EQ(100, sampled_by_instance["a"]);
    EXPECT_EQ(100, sampled_by_instance["b"]);
    EXPECT_EQ(0, sampled_by_instance["c"]);
    EXPECT_EQ(2, cache_reclaimer_->get_cache_reclaimer_fair_sampled_instance_count_metrics());
    EXPECT_EQ(2, cache_reclaimer_->get_cache_reclaimer_fair_submitted_instance_count_metrics());
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_fair_plan_truncated_count_metrics());
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_fair_plan_truncated_instance_count_metrics());
}

TEST_F(CacheReclaimerTest, TestFairReclaimStopsWhenTriggerScopeChanges) {
    cache_reclaimer_->job_state_flag_ = true;
    spe_submit_auto_complete = false;
    sample_reclaim_keys = {1};
    batch_get_loc_out_maps = {CacheLocationMap{
        {"twenty_one_bytes",
         MakeCacheLocation("twenty_one_bytes",
                           CacheLocationStatus::CLS_SERVING,
                           DataStorageType::DATA_STORAGE_TYPE_NFS,
                           "nfs://store/key?size=21")},
    }};

    const auto instance_a = InstanceInfoFactory();
    instance_a->set_instance_id("a");
    const auto instance_b = InstanceInfoFactory();
    instance_b->set_instance_id("b");
    AddMetaIndexerForInstance(instance_a->instance_id(), 50);
    AddMetaIndexerForInstance(instance_b->instance_id(), 50);
    instance_infos = {instance_b, instance_a};

    const auto group = InstanceGroupFactory();
    group->quota_.set_capacity(50);
    group->quota_.quota_config_.clear();
    QuotaConfig nfs_quota;
    nfs_quota.set_storage_type(DataStorageType::DATA_STORAGE_TYPE_NFS);
    nfs_quota.set_capacity(100);
    group->quota_.quota_config_.push_back(nfs_quota);
    group->cache_config_->reclaim_strategy_->trigger_strategy_.set_used_percentage(0.8);
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 1));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 1));

    const auto result = cache_reclaimer_->TryReclaimOnGroup(request_context_, group);
    EXPECT_TRUE(result.water_level_exceeded);
    EXPECT_TRUE(result.made_progress);
    ASSERT_EQ(1, SubmittedDelRequestCount());
    EXPECT_EQ("a", SubmittedDelRequestsSnapshot().front().instance_id);

    const auto current_water_level = cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                                                           group->name(),
                                                                           group->quota(),
                                                                           group->cache_config()->reclaim_strategy(),
                                                                           instance_infos);
    ASSERT_NE(nullptr, current_water_level);
    EXPECT_TRUE(current_water_level->GetGroupBytesWaterLevelExceed());
    EXPECT_FALSE(current_water_level->CheckStorageTypeWaterLevelExceed());
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_fair_sampled_instance_count_metrics());
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_fair_plan_truncated_count_metrics());
    EXPECT_EQ((std::vector<std::string>{"b", "a"}), FairRotationOrder(group->name()));

    // The next plan uses Group bytes instead of type bytes, without resetting the waiter.
    EXPECT_TRUE(cache_reclaimer_->TryReclaimOnGroup(request_context_, group).made_progress);
    const auto requests = SubmittedDelRequestsSnapshot();
    ASSERT_EQ(2, requests.size());
    EXPECT_EQ("b", requests.back().instance_id);
}

TEST_F(CacheReclaimerTest, TestFairReclaimStopsWhenStorageTypeBecomesExceeded) {
    cache_reclaimer_->job_state_flag_ = true;
    spe_submit_auto_complete = false;
    sample_reclaim_keys = {1};
    batch_get_loc_out_maps = {CacheLocationMap{
        {"one_byte",
         MakeCacheLocation("one_byte",
                           CacheLocationStatus::CLS_SERVING,
                           DataStorageType::DATA_STORAGE_TYPE_NFS,
                           "nfs://store/key?size=1")},
    }};

    const auto instance_a = InstanceInfoFactory();
    instance_a->set_instance_id("a");
    const auto instance_b = InstanceInfoFactory();
    instance_b->set_instance_id("b");
    const auto indexer_a = AddMetaIndexerForInstance(instance_a->instance_id(), 50);
    const auto indexer_b = AddMetaIndexerForInstance(instance_b->instance_id(), 50);
    instance_infos = {instance_b, instance_a};

    const auto group = InstanceGroupFactory();
    group->quota_.set_capacity(100);
    group->quota_.set_quota_config({QuotaConfig(1000, DataStorageType::DATA_STORAGE_TYPE_NFS)});
    group->cache_config_->reclaim_strategy_->trigger_strategy_.set_used_percentage(0.8);
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 1));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 1));

    spe_submit_accepted_callback = [indexer_a, indexer_b](const CacheLocationDelRequest &) {
        indexer_a->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 500);
        indexer_b->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 500);
    };

    const auto result = cache_reclaimer_->TryReclaimOnGroup(request_context_, group);
    EXPECT_TRUE(result.water_level_exceeded);
    EXPECT_TRUE(result.made_progress);
    ASSERT_EQ(1, SubmittedDelRequestCount());
    EXPECT_EQ("a", SubmittedDelRequestsSnapshot().front().instance_id);

    const auto current_water_level = cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                                                           group->name(),
                                                                           group->quota(),
                                                                           group->cache_config()->reclaim_strategy(),
                                                                           instance_infos);
    ASSERT_NE(nullptr, current_water_level);
    EXPECT_TRUE(current_water_level->GetGroupBytesWaterLevelExceed());
    EXPECT_TRUE(current_water_level->GetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_NFS));
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_fair_sampled_instance_count_metrics());
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_fair_plan_truncated_count_metrics());
}

TEST_F(CacheReclaimerTest, TestFairReclaimStopsWhenGroupBytesBecomesExceededDuringKeyCountPlan) {
    cache_reclaimer_->job_state_flag_ = true;
    spe_submit_auto_complete = false;
    sample_reclaim_keys = {1};
    batch_get_loc_out_maps = {CacheLocationMap{
        {"one_byte",
         MakeCacheLocation("one_byte",
                           CacheLocationStatus::CLS_SERVING,
                           DataStorageType::DATA_STORAGE_TYPE_NFS,
                           "nfs://store/key?size=1")},
    }};

    const auto instance_a = InstanceInfoFactory();
    instance_a->set_instance_id("a");
    const auto instance_b = InstanceInfoFactory();
    instance_b->set_instance_id("b");
    const auto indexer_a = AddMetaIndexerForInstance(instance_a->instance_id(), 1, 90);
    const auto indexer_b = AddMetaIndexerForInstance(instance_b->instance_id(), 1, 90);
    instance_infos = {instance_b, instance_a};
    max_key_count = 100;

    const auto group = InstanceGroupFactory();
    group->quota_.set_capacity(1000);
    group->quota_.set_quota_config({QuotaConfig(10000, DataStorageType::DATA_STORAGE_TYPE_NFS)});
    group->cache_config_->reclaim_strategy_->trigger_strategy_.set_used_percentage(0.8);
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 1));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 1));

    spe_submit_accepted_callback = [indexer_a, indexer_b](const CacheLocationDelRequest &) {
        indexer_a->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 500);
        indexer_b->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 500);
    };

    const auto result = cache_reclaimer_->TryReclaimOnGroup(request_context_, group);
    EXPECT_TRUE(result.water_level_exceeded);
    EXPECT_TRUE(result.made_progress);
    ASSERT_EQ(1, SubmittedDelRequestCount());
    EXPECT_EQ("a", SubmittedDelRequestsSnapshot().front().instance_id);

    const auto current_water_level = cache_reclaimer_->GetWaterLevelExceed(request_context_.get(),
                                                                           group->name(),
                                                                           group->quota(),
                                                                           group->cache_config()->reclaim_strategy(),
                                                                           instance_infos);
    ASSERT_NE(nullptr, current_water_level);
    EXPECT_TRUE(current_water_level->GetGroupKeysWaterLevelExceed());
    EXPECT_TRUE(current_water_level->GetGroupBytesWaterLevelExceed());
    EXPECT_FALSE(current_water_level->CheckStorageTypeWaterLevelExceed());
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_fair_sampled_instance_count_metrics());
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_fair_plan_truncated_count_metrics());
}

TEST_F(CacheReclaimerTest, TestFairReclaimPauseDoesNotReportWaterLevelTruncation) {
    cache_reclaimer_->job_state_flag_ = true;
    spe_submit_auto_complete = false;
    sample_reclaim_keys = {1};
    batch_get_loc_out_maps = {CacheLocationMap{
        {"one_byte",
         MakeCacheLocation("one_byte",
                           CacheLocationStatus::CLS_SERVING,
                           DataStorageType::DATA_STORAGE_TYPE_NFS,
                           "nfs://store/key?size=1")},
    }};

    const auto instance_a = InstanceInfoFactory();
    instance_a->set_instance_id("a");
    const auto instance_b = InstanceInfoFactory();
    instance_b->set_instance_id("b");
    AddMetaIndexerForInstance(instance_a->instance_id(), 50);
    AddMetaIndexerForInstance(instance_b->instance_id(), 50);
    instance_infos = {instance_b, instance_a};

    const auto group = InstanceGroupFactory();
    group->quota_.set_capacity(10);
    group->cache_config_->reclaim_strategy_->trigger_strategy_.set_used_percentage(0.8);
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 1));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 1));
    spe_submit_accepted_callback = [this](const CacheLocationDelRequest &) { cache_reclaimer_->Pause(); };

    const auto result = cache_reclaimer_->TryReclaimOnGroup(request_context_, group);
    EXPECT_TRUE(result.water_level_exceeded);
    EXPECT_TRUE(result.made_progress);
    EXPECT_TRUE(cache_reclaimer_->IsPaused());
    EXPECT_EQ(1, SubmittedDelRequestCount());
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_fair_sampled_instance_count_metrics());
    EXPECT_EQ(0, cache_reclaimer_->get_cache_reclaimer_fair_plan_truncated_count_metrics());
}

TEST_F(CacheReclaimerTest, TestFairUnsupportedPoliciesFallBackToLRU) {
    cache_reclaimer_->job_state_flag_ = true;
    sample_reclaim_keys = {1};
    batch_get_loc_out_maps = {CacheLocationMap{
        {"one_byte",
         MakeCacheLocation("one_byte",
                           CacheLocationStatus::CLS_SERVING,
                           DataStorageType::DATA_STORAGE_TYPE_NFS,
                           "nfs://store/key?size=1")},
    }};
    AddMetaIndexerForInstance(instance_infos.front()->instance_id(), 100);

    const auto group = InstanceGroupFactory();
    group->quota_.set_capacity(10);
    group->cache_config_->reclaim_strategy_->trigger_strategy_.set_used_percentage(0.8);
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 1));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 1));

    for (const auto policy : {ReclaimPolicy::POLICY_LFU, ReclaimPolicy::POLICY_TTL}) {
        group->cache_config_->reclaim_strategy_->set_reclaim_policy(policy);
        const std::size_t submitted_before = SubmittedDelRequestCount();
        const auto result = cache_reclaimer_->TryReclaimOnGroup(request_context_, group);
        EXPECT_TRUE(result.water_level_exceeded);
        EXPECT_TRUE(result.made_progress);
        EXPECT_EQ(submitted_before + 1, SubmittedDelRequestCount());
        cache_reclaimer_->HandleDelRes();
    }
}

TEST_F(CacheReclaimerTest, TestFairReclaimContinuesAfterRejectedSubmission) {
    cache_reclaimer_->job_state_flag_ = true;
    spe_submit_auto_complete = false;
    spe_submit_accepted_by_instance["a"] = false;
    sample_reclaim_keys = {1};
    batch_get_loc_out_maps = {CacheLocationMap{
        {"fifty_bytes",
         MakeCacheLocation("fifty_bytes",
                           CacheLocationStatus::CLS_SERVING,
                           DataStorageType::DATA_STORAGE_TYPE_NFS,
                           "nfs://store/key?size=50")},
    }};

    const auto instance_a = InstanceInfoFactory();
    instance_a->set_instance_id("a");
    const auto instance_b = InstanceInfoFactory();
    instance_b->set_instance_id("b");
    AddMetaIndexerForInstance(instance_a->instance_id(), 60);
    AddMetaIndexerForInstance(instance_b->instance_id(), 60);
    instance_infos = {instance_b, instance_a};

    const auto group = InstanceGroupFactory();
    group->quota_.set_capacity(100);
    group->cache_config_->reclaim_strategy_->trigger_strategy_.set_used_percentage(0.8);
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 1));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 1));

    const auto result = cache_reclaimer_->TryReclaimOnGroup(request_context_, group);
    EXPECT_TRUE(result.water_level_exceeded);
    EXPECT_TRUE(result.made_progress);
    const auto requests = SubmittedDelRequestsSnapshot();
    ASSERT_EQ(2, requests.size());
    EXPECT_EQ("a", requests[0].instance_id);
    EXPECT_EQ("b", requests[1].instance_id);
    EXPECT_EQ(2, cache_reclaimer_->get_cache_reclaimer_fair_sampled_instance_count_metrics());
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_fair_submitted_instance_count_metrics());
    EXPECT_EQ(1, cache_reclaimer_->pending_delete_handler_count_);
}

TEST_F(CacheReclaimerTest, TestFairReclaimContinuesAfterSamplingFailure) {
    cache_reclaimer_->job_state_flag_ = true;
    spe_submit_auto_complete = false;
    sample_reclaim_results = {ErrorCode::EC_ERROR, ErrorCode::EC_OK};
    sample_reclaim_keys = {1};
    batch_get_loc_out_maps = {CacheLocationMap{
        {"fifty_bytes",
         MakeCacheLocation("fifty_bytes",
                           CacheLocationStatus::CLS_SERVING,
                           DataStorageType::DATA_STORAGE_TYPE_NFS,
                           "nfs://store/key?size=50")},
    }};

    const auto instance_a = InstanceInfoFactory();
    instance_a->set_instance_id("a");
    const auto instance_b = InstanceInfoFactory();
    instance_b->set_instance_id("b");
    AddMetaIndexerForInstance(instance_a->instance_id(), 60);
    AddMetaIndexerForInstance(instance_b->instance_id(), 60);
    instance_infos = {instance_b, instance_a};

    const auto group = InstanceGroupFactory();
    group->quota_.set_capacity(100);
    group->cache_config_->reclaim_strategy_->trigger_strategy_.set_used_percentage(0.8);
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 1));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 1));

    const auto result = cache_reclaimer_->TryReclaimOnGroup(request_context_, group);
    EXPECT_TRUE(result.water_level_exceeded);
    EXPECT_TRUE(result.made_progress);
    const auto sampled = SampleReclaimRequestsSnapshot();
    ASSERT_EQ(2, sampled.size());
    EXPECT_EQ("a", sampled[0].first);
    EXPECT_EQ("b", sampled[1].first);
    ASSERT_EQ(1, SubmittedDelRequestCount());
    EXPECT_EQ("b", SubmittedDelRequestsSnapshot().front().instance_id);
}

TEST_F(CacheReclaimerTest, TestFairReclaimSnapshotsRuntimeBudgetForCurrentPlan) {
    cache_reclaimer_->job_state_flag_ = true;
    spe_submit_auto_complete = false;
    sample_reclaim_keys = {1};
    batch_get_loc_out_maps = {CacheLocationMap{
        {"one_byte",
         MakeCacheLocation("one_byte",
                           CacheLocationStatus::CLS_SERVING,
                           DataStorageType::DATA_STORAGE_TYPE_NFS,
                           "nfs://store/key?size=1")},
    }};

    const auto instance_a = InstanceInfoFactory();
    instance_a->set_instance_id("a");
    const auto instance_b = InstanceInfoFactory();
    instance_b->set_instance_id("b");
    AddMetaIndexerForInstance(instance_a->instance_id(), 50);
    AddMetaIndexerForInstance(instance_b->instance_id(), 50);
    instance_infos = {instance_b, instance_a};

    const auto group = InstanceGroupFactory();
    group->quota_.set_capacity(10);
    group->cache_config_->reclaim_strategy_->trigger_strategy_.set_used_percentage(0.8);
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 10));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 1));

    ErrorCode sampling_update_result = ErrorCode::EC_ERROR;
    ErrorCode batching_update_result = ErrorCode::EC_ERROR;
    std::size_t accepted_count = 0;
    spe_submit_accepted_callback = [&](const CacheLocationDelRequest &) {
        if (accepted_count++ == 0) {
            sampling_update_result = cache_reclaimer_->SetSamplingSize(request_context_.get(), 100);
            batching_update_result = cache_reclaimer_->SetBatchingSize(request_context_.get(), 10);
        }
    };

    const auto first_result = cache_reclaimer_->TryReclaimOnGroup(request_context_, group);
    EXPECT_TRUE(first_result.made_progress);
    EXPECT_EQ(ErrorCode::EC_OK, sampling_update_result);
    EXPECT_EQ(ErrorCode::EC_OK, batching_update_result);
    std::map<std::string, std::int64_t> first_round_sampling;
    for (const auto &[instance_id, sampling_count] : SampleReclaimRequestsSnapshot()) {
        first_round_sampling[instance_id] += sampling_count;
    }
    EXPECT_EQ(10, first_round_sampling["a"]);
    EXPECT_EQ(10, first_round_sampling["b"]);

    spe_submit_accepted_callback = {};
    ClearSampleReclaimRequests();
    const auto second_result = cache_reclaimer_->TryReclaimOnGroup(request_context_, group);
    EXPECT_TRUE(second_result.water_level_exceeded);
    std::map<std::string, std::int64_t> second_round_sampling;
    for (const auto &[instance_id, sampling_count] : SampleReclaimRequestsSnapshot()) {
        second_round_sampling[instance_id] += sampling_count;
    }
    EXPECT_EQ(100, second_round_sampling["a"]);
    EXPECT_EQ(100, second_round_sampling["b"]);
}

TEST_F(CacheReclaimerTest, TestBudgetPolicySwitchAppliesNextRoundAndPreservesInFlightState) {
    cache_reclaimer_->job_state_flag_ = true;
    spe_submit_auto_complete = false;
    sample_reclaim_keys = {1};
    batch_get_loc_out_maps = {CacheLocationMap{
        {"one_byte",
         MakeCacheLocation("one_byte",
                           CacheLocationStatus::CLS_SERVING,
                           DataStorageType::DATA_STORAGE_TYPE_NFS,
                           "nfs://store/key?size=1")},
    }};

    const auto small = InstanceInfoFactory();
    small->set_instance_id("small");
    const auto large = InstanceInfoFactory();
    large->set_instance_id("large");
    AddMetaIndexerForInstance(small->instance_id(), 20);
    AddMetaIndexerForInstance(large->instance_id(), 80);
    instance_infos = {small, large};

    const auto group = InstanceGroupFactory();
    group->quota_.set_capacity(10);
    group->cache_config_->reclaim_strategy_->trigger_strategy_.set_used_percentage(0.8);
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 100));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 10));

    const auto reclaim_strategy = group->cache_config()->reclaim_strategy();
    spe_submit_accepted_callback = [reclaim_strategy](const CacheLocationDelRequest &request) {
        if (request.instance_id == "large") {
            reclaim_strategy->set_instance_reclaim_budget_policy(InstanceReclaimBudgetPolicy::FIXED_PER_INSTANCE);
        }
    };

    const auto first_result = cache_reclaimer_->TryReclaimOnGroup(request_context_, group);
    EXPECT_TRUE(first_result.made_progress);
    EXPECT_EQ(InstanceReclaimBudgetPolicy::FIXED_PER_INSTANCE, reclaim_strategy->instance_reclaim_budget_policy());
    const auto first_requests = SubmittedDelRequestsSnapshot();
    ASSERT_EQ(2, first_requests.size());
    EXPECT_EQ("large", first_requests[0].instance_id);
    EXPECT_EQ("small", first_requests[1].instance_id);
    std::map<std::string, std::int64_t> fair_sampling;
    for (const auto &[instance_id, sampling_count] : SampleReclaimRequestsSnapshot()) {
        fair_sampling[instance_id] += sampling_count;
    }
    EXPECT_EQ(100, fair_sampling["large"]);
    EXPECT_EQ(40, fair_sampling["small"]);
    EXPECT_EQ((std::vector<std::string>{"large", "small"}), FairRotationOrder(group->name()));

    const std::uint64_t delete_handler_count = cache_reclaimer_->pending_delete_handler_count_;
    const std::size_t pending_location_count = cache_reclaimer_->pending_locations_.size();
    const auto credited_bytes = cache_reclaimer_->credited_delete_bytes_by_group_;
    const auto predicted_keys = cache_reclaimer_->predicted_deleted_keys_by_group_;

    spe_submit_accepted_callback = {};
    ClearSampleReclaimRequests();
    const auto second_result = cache_reclaimer_->TryReclaimOnGroup(request_context_, group);
    EXPECT_TRUE(second_result.water_level_exceeded);
    const auto legacy_sampling = SampleReclaimRequestsSnapshot();
    ASSERT_EQ(2, legacy_sampling.size());
    EXPECT_EQ(std::make_pair(std::string{"small"}, std::int64_t{100}), legacy_sampling[0]);
    EXPECT_EQ(std::make_pair(std::string{"large"}, std::int64_t{100}), legacy_sampling[1]);
    EXPECT_EQ(1, cache_reclaimer_->get_cache_reclaimer_fair_plan_count_metrics());
    EXPECT_EQ(delete_handler_count, cache_reclaimer_->pending_delete_handler_count_);
    EXPECT_EQ(pending_location_count, cache_reclaimer_->pending_locations_.size());
    EXPECT_EQ(credited_bytes, cache_reclaimer_->credited_delete_bytes_by_group_);
    EXPECT_EQ(predicted_keys, cache_reclaimer_->predicted_deleted_keys_by_group_);
    EXPECT_TRUE(cache_reclaimer_->fair_rotation_by_group_.empty());
}

TEST_F(CacheReclaimerTest, TestFixedPerInstanceBudgetPolicyUsesLegacyOrderAndBudget) {
    cache_reclaimer_->job_state_flag_ = true;
    spe_submit_auto_complete = false;
    get_out_properties.clear();
    batch_get_loc_out_maps = {CacheLocationMap{
        {"thirty_bytes",
         MakeCacheLocation("thirty_bytes",
                           CacheLocationStatus::CLS_SERVING,
                           DataStorageType::DATA_STORAGE_TYPE_NFS,
                           "nfs://store/key?size=30")},
    }};

    const auto small = InstanceInfoFactory();
    small->set_instance_id("small");
    const auto large = InstanceInfoFactory();
    large->set_instance_id("large");
    AddMetaIndexerForInstance(small->instance_id(), 20);
    AddMetaIndexerForInstance(large->instance_id(), 80);
    instance_infos = {small, large};

    const auto group = InstanceGroupFactory();
    group->quota_.set_capacity(100);
    group->cache_config_->reclaim_strategy_->trigger_strategy_.set_used_percentage(0.8);
    group->cache_config_->reclaim_strategy_->set_instance_reclaim_budget_policy(
        InstanceReclaimBudgetPolicy::FIXED_PER_INSTANCE);
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 100));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 10));

    const auto result = cache_reclaimer_->TryReclaimOnGroup(request_context_, group);
    EXPECT_TRUE(result.water_level_exceeded);
    EXPECT_TRUE(result.made_progress);
    ASSERT_EQ(1, SubmittedDelRequestCount());
    EXPECT_EQ("small", SubmittedDelRequestsSnapshot().front().instance_id);

    std::int64_t small_sampling_count = 0;
    std::int64_t large_sampling_count = 0;
    for (const auto &[instance_id, sampling_count] : SampleReclaimRequestsSnapshot()) {
        if (instance_id == "small") {
            small_sampling_count += sampling_count;
        } else if (instance_id == "large") {
            large_sampling_count += sampling_count;
        }
    }
    EXPECT_EQ(100, small_sampling_count);
    EXPECT_EQ(0, large_sampling_count);
    EXPECT_EQ(0, cache_reclaimer_->get_cache_reclaimer_fair_plan_count_metrics());
}

TEST_F(CacheReclaimerTest, TestReclaimCronHandlesReadyFutureBeforeReadingOfficialUsage) {
    sample_reclaim_keys = {1};
    get_out_properties = {{{PROPERTY_LRU_TIME, "1"}}};
    batch_get_loc_out_maps = MakeServingLocationMaps(1);
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 1));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 1));
    cache_reclaimer_->SetSleepIntervalMs(request_context_.get(), 1);

    dummy_meta_indexer->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 100);
    const auto group = InstanceGroupFactory();
    group->quota_.set_capacity(100);
    group->cache_config_->reclaim_strategy_->trigger_strategy_.set_used_percentage(0.8);
    instance_groups = {group};

    CacheReclaimer::BytesByStorageType bytes_by_type{};
    CacheReclaimer::CountsByStorageType counts_by_type{};
    bytes_by_type[ToIndex(DataStorageType::DATA_STORAGE_TYPE_NFS)] = 30;
    counts_by_type[ToIndex(DataStorageType::DATA_STORAGE_TYPE_NFS)] = 1;
    std::promise<PlanExecuteResult> completed_promise;
    auto completed_future = completed_promise.get_future();
    completed_promise.set_value(PlanExecuteResult{ErrorCode::EC_OK, ""});
    const auto now = std::chrono::steady_clock::now();
    std::forward_list<CacheReclaimer::DeleteHandler> staged;
    staged.emplace_front(request_context_,
                         instance_infos.front()->instance_id(),
                         group->name(),
                         1,
                         1,
                         std::vector<CacheReclaimer::PendingBlockLocation>{{999, "old"}},
                         bytes_by_type,
                         counts_by_type,
                         0,
                         now,
                         now + std::chrono::hours(1),
                         std::move(completed_future));
    cache_reclaimer_->AddDeleteHandlerState(staged);

    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());
    ASSERT_TRUE(WaitUntilSubmittedDelRequests());
    cache_reclaimer_->Stop();
    EXPECT_EQ(0, cache_reclaimer_->pending_locations_.count({instance_infos.front()->instance_id(), 999, "old"}));
    EXPECT_GT(SubmittedDelRequestCount(), 0);
}

TEST_F(CacheReclaimerTest, TestPausedCronStillReleasesTerminalFutureState) {
    CacheReclaimer::BytesByStorageType bytes_by_type{};
    CacheReclaimer::CountsByStorageType counts_by_type{};
    const auto nfs_idx = ToIndex(DataStorageType::DATA_STORAGE_TYPE_NFS);
    bytes_by_type[nfs_idx] = 16;
    counts_by_type[nfs_idx] = 1;

    std::promise<PlanExecuteResult> promise;
    auto future = promise.get_future();
    promise.set_value(PlanExecuteResult{ErrorCode::EC_OK, ""});
    const auto now = std::chrono::steady_clock::now();
    std::forward_list<CacheReclaimer::DeleteHandler> staged;
    staged.emplace_front(request_context_,
                         instance_infos.front()->instance_id(),
                         instance_groups.front()->name(),
                         1,
                         1,
                         std::vector<CacheReclaimer::PendingBlockLocation>{{1, "paused"}},
                         bytes_by_type,
                         counts_by_type,
                         1,
                         now,
                         now + std::chrono::hours(1),
                         std::move(future));
    cache_reclaimer_->AddDeleteHandlerState(staged);
    // Direct state setup bypasses the cron's end-of-batch metrics refresh.
    cache_reclaimer_->UpdateAsyncDeleteMetrics();
    ASSERT_EQ(1, cache_reclaimer_->get_cache_reclaimer_pending_delete_handler_count_metrics());
    cache_reclaimer_->SetSleepIntervalMs(request_context_.get(), 1);
    cache_reclaimer_->Pause();

    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());
    ASSERT_TRUE(WaitUntil(
        [this] { return cache_reclaimer_->get_cache_reclaimer_pending_delete_handler_count_metrics() == 0; }));
    cache_reclaimer_->Stop();

    EXPECT_TRUE(cache_reclaimer_->pending_locations_.empty());
    EXPECT_TRUE(cache_reclaimer_->credited_delete_bytes_by_group_.empty());
    EXPECT_TRUE(cache_reclaimer_->pending_quota_by_group_type_.empty());
    EXPECT_EQ(0, cache_reclaimer_->pending_delete_handler_count_);
    EXPECT_EQ(0, cache_reclaimer_->pending_delete_bytes_);
}

TEST_F(CacheReclaimerTest, TestReclaimCronBacksOffWhenExecutorRejects) {
    sample_reclaim_keys = {1};
    get_out_properties = {{{PROPERTY_LRU_TIME, "1"}}};
    batch_get_loc_out_maps = MakeServingLocationMaps(1);
    dummy_meta_indexer->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 100);
    const auto group = InstanceGroupFactory();
    group->quota_.set_capacity(10);
    instance_groups = {group};
    spe_submit_accepted = false;
    const auto polling_interval = std::chrono::milliseconds(80);
    cache_reclaimer_->SetSleepIntervalMs(request_context_.get(), static_cast<std::uint32_t>(polling_interval.count()));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 1));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 1));

    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());
    ASSERT_TRUE(WaitUntil([this] {
        // Notifications without a state change must not shorten the backoff.
        cache_reclaimer_->cv_job_state_.notify_one();
        return SubmittedDelRequestCount() >= 2;
    }));
    cache_reclaimer_->Stop();

    // Observe the interval on the cron thread itself. The test thread can be
    // descheduled across several rounds without changing the assertion.
    ASSERT_GE(list_ins_group_call_times.size(), 2);
    ASSERT_GE(rejected_del_request_times.size(), list_ins_group_call_times.size() - 1);
    for (std::size_t i = 1; i < list_ins_group_call_times.size(); ++i) {
        EXPECT_GE(list_ins_group_call_times[i] - rejected_del_request_times[i - 1], polling_interval);
    }
    EXPECT_GT(cache_reclaimer_->get_cache_reclaimer_reclaim_no_progress_backoff_count_metrics(), 0);
}

TEST_F(CacheReclaimerTest, TestReclaimCronKeepsPositiveBackoffWhenPollingIntervalIsZero) {
    sample_reclaim_keys = {1};
    get_out_properties = {{{PROPERTY_LRU_TIME, "1"}}};
    batch_get_loc_out_maps = MakeServingLocationMaps(1);
    dummy_meta_indexer->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 100);
    const auto group = InstanceGroupFactory();
    group->quota_.set_capacity(10);
    instance_groups = {group};
    spe_submit_accepted = false;
    cache_reclaimer_->SetSleepIntervalMs(request_context_.get(), 0);
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 1));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 1));

    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->Start());
    ASSERT_TRUE(WaitUntilSubmittedDelRequests(std::chrono::seconds(1)));
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    cache_reclaimer_->Stop();

    EXPECT_LT(ListInstanceGroupCallCount(), 100);
    EXPECT_GT(cache_reclaimer_->get_cache_reclaimer_reclaim_no_progress_backoff_count_metrics(), 0);
}

TEST_F(CacheReclaimerTest, TestTryReclaimReportsNoProgressForPendingOrMissingVictim) {
    cache_reclaimer_->job_state_flag_ = true;
    sample_reclaim_keys = {1};
    get_out_properties = {{{PROPERTY_LRU_TIME, "1"}}};
    dummy_meta_indexer->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 100);
    const auto group = InstanceGroupFactory();
    group->quota_.set_capacity(10);
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 1));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 1));

    batch_get_loc_out_maps = {CacheLocationMap{
        {"pending",
         MakeCacheLocation("pending",
                           CacheLocationStatus::CLS_SERVING,
                           DataStorageType::DATA_STORAGE_TYPE_NFS,
                           "nfs://store/pending?size=1")},
    }};
    cache_reclaimer_->pending_locations_.insert({instance_infos.front()->instance_id(), 1, "pending"});
    auto result = cache_reclaimer_->TryReclaimOnGroup(request_context_, group);
    EXPECT_TRUE(result.water_level_exceeded);
    EXPECT_FALSE(result.made_progress);
    EXPECT_EQ(0, SubmittedDelRequestCount());

    cache_reclaimer_->pending_locations_.clear();
    batch_get_loc_out_maps = {CacheLocationMap{
        {"deleting",
         MakeCacheLocation("deleting",
                           CacheLocationStatus::CLS_DELETING,
                           DataStorageType::DATA_STORAGE_TYPE_NFS,
                           "nfs://store/deleting?size=1")},
    }};
    result = cache_reclaimer_->TryReclaimOnGroup(request_context_, group);
    EXPECT_TRUE(result.water_level_exceeded);
    EXPECT_FALSE(result.made_progress);
    EXPECT_EQ(0, SubmittedDelRequestCount());
}

TEST_F(CacheReclaimerTest, TestDoKeySampling) {
    sample_reclaim_keys = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    get_out_properties = {
        {
            {PROPERTY_LRU_TIME, "0"},
        },
        {
            {PROPERTY_LRU_TIME, "1"},
        },
        {
            {PROPERTY_LRU_TIME, "2"},
        },
        {
            {PROPERTY_LRU_TIME, "3"},
        },
        {
            {PROPERTY_LRU_TIME, "4"},
        },
        {
            {PROPERTY_LRU_TIME, "5"},
        },
        {
            {PROPERTY_LRU_TIME, "6"},
        },
        {
            {PROPERTY_LRU_TIME, "7"},
        },
        {
            {PROPERTY_LRU_TIME, "8"},
        },
        {
            {PROPERTY_LRU_TIME, "9"},
        },
    };

    {
        cache_reclaimer_->sampling_size_.store(sample_reclaim_keys.size());
        cache_reclaimer_->sampling_size_per_task_.store(100);

        ReclaimCandidateVector candidates;
        ASSERT_TRUE(cache_reclaimer_->DoKeySampling(request_context_, instance_infos.front(), candidates));
        ASSERT_EQ(sample_reclaim_keys.size(), candidates.size());
        for (size_t i = 0; i < candidates.size(); ++i) {
            EXPECT_EQ(sample_reclaim_keys[i], candidates[i].key);
            EXPECT_EQ(static_cast<int64_t>(i), candidates[i].last_access_time_us);
        }
    }

    {
        cache_reclaimer_->sampling_size_.store(0);
        cache_reclaimer_->sampling_size_per_task_.store(100);

        ReclaimCandidateVector candidates;
        ASSERT_FALSE(cache_reclaimer_->DoKeySampling(request_context_, instance_infos.front(), candidates));
    }

    {
        cache_reclaimer_->sampling_size_.store(sample_reclaim_keys.size());
        cache_reclaimer_->sampling_size_per_task_.store(0); // 0 means single thread key sampling

        ReclaimCandidateVector candidates;
        ASSERT_TRUE(cache_reclaimer_->DoKeySampling(request_context_, instance_infos.front(), candidates));
        ASSERT_EQ(sample_reclaim_keys.size(), candidates.size());
    }
    {
        // sampling_size <= sampling_size_per_task means single thread key sampling
        cache_reclaimer_->sampling_size_.store(1000);
        cache_reclaimer_->sampling_size_per_task_.store(1000);

        ReclaimCandidateVector candidates;
        ASSERT_TRUE(cache_reclaimer_->DoKeySampling(request_context_, instance_infos.front(), candidates));
        ASSERT_EQ(1000, candidates.size());
    }

    {
        // Keep an explicit non-default value that spans multiple sampling tasks.
        ClearSampleReclaimRequests();
        cache_reclaimer_->sampling_size_.store(1000);
        cache_reclaimer_->sampling_size_per_task_.store(100);

        ReclaimCandidateVector candidates;
        ASSERT_TRUE(cache_reclaimer_->DoKeySampling(request_context_, instance_infos.front(), candidates));
        ASSERT_EQ(1000, candidates.size());
        const auto requests = SampleReclaimRequestsSnapshot();
        ASSERT_EQ(10, requests.size());
        for (const auto &request : requests) {
            EXPECT_EQ(100, request.second);
        }
    }

    {
        cache_reclaimer_->sampling_size_.store(999);
        cache_reclaimer_->sampling_size_per_task_.store(99);

        ReclaimCandidateVector candidates;
        ASSERT_TRUE(cache_reclaimer_->DoKeySampling(request_context_, instance_infos.front(), candidates));
        ASSERT_EQ(999, candidates.size());
    }

    {
        cache_reclaimer_->sampling_size_.store(1001);
        cache_reclaimer_->sampling_size_per_task_.store(100);

        ReclaimCandidateVector candidates;
        ASSERT_TRUE(cache_reclaimer_->DoKeySampling(request_context_, instance_infos.front(), candidates));
        ASSERT_EQ(1001, candidates.size());
    }

    {
        cache_reclaimer_->sampling_size_.store(1);
        cache_reclaimer_->sampling_size_per_task_.store(999);

        ReclaimCandidateVector candidates;
        ASSERT_TRUE(cache_reclaimer_->DoKeySampling(request_context_, instance_infos.front(), candidates));
        ASSERT_EQ(1, candidates.size());
    }

    {
        // test less sampled keys returnd
        cache_reclaimer_->sampling_size_.store(100);
        cache_reclaimer_->sampling_size_per_task_.store(11); // trigger the specially crafted case
        // 100 = 11 * 9 + 1
        // 9 + 1 sampling tasks would be despatched
        // the specially crafted size 11 would cause the mock func return 10 sampled keys
        // 10 * 9 + 1 = 91

        ReclaimCandidateVector candidates;
        ASSERT_TRUE(cache_reclaimer_->DoKeySampling(request_context_, instance_infos.front(), candidates));
        ASSERT_EQ(91, candidates.size());
    }
}

TEST_F(CacheReclaimerTest, TestLocalSamplingPartitionsPreserveLegacyBudgets) {
    std::shared_ptr<MetaIndexer> indexer = mim_->GetMetaIndexer(instance_infos.front()->instance_id());
    ASSERT_NE(nullptr, indexer);
    indexer->backend_manager_ = std::make_unique<MetaStorageBackendManager>();
    indexer->backend_manager_->persistent_backend_ = std::make_unique<MetaLocalBackend>();
    indexer->backend_manager_->cache_backend_ = std::make_unique<MetaLocalBackend>();
    cache_reclaimer_->job_state_flag_ = true;
    cache_reclaimer_->sampling_size_.store(1000);
    cache_reclaimer_->sampling_size_per_task_.store(100);

    for (const bool recovered : {false, true}) {
        indexer->backend_manager_->recover_state_.store(recovered ? MetaStorageBackendManager::RecoverState::kRunning
                                                                  : MetaStorageBackendManager::RecoverState::kRecover);
        for (const bool bounded : {false, true}) {
            ClearSampleReclaimRequests();
            ReclaimCandidateVector candidates;
            ASSERT_TRUE(cache_reclaimer_->DoKeySamplingWithSize(
                request_context_, instance_infos.front(), 1000, bounded, candidates));
            EXPECT_EQ(1000, candidates.size());
            const auto requests = SampleReclaimRequestsSnapshot();
            ASSERT_EQ(recovered ? 2 : 10, requests.size());
            for (const auto &request : requests) {
                EXPECT_EQ(recovered ? 500 : 100, request.second);
            }
        }
    }

    // Both fair sampling and fixed-budget / migration sampling use the round's group limit.
    const auto group = InstanceGroupFactory();
    group->cache_config()->reclaim_strategy()->set_max_slices_per_group(1);
    const CacheReclaimer::RoundContext round{
        cache_reclaimer_->reclaim_generation_.load(), spe_->Deletes().Generation(), group};
    for (const bool bounded : {false, true}) {
        ClearSampleReclaimRequests();
        ReclaimCandidateVector candidates;
        CacheReclaimer::round_ = &round;
        const bool sampled = cache_reclaimer_->DoKeySamplingWithSize(
            request_context_, instance_infos.front(), 1000, bounded, candidates);
        CacheReclaimer::round_ = nullptr;
        ASSERT_TRUE(sampled);
        EXPECT_EQ(1000u, candidates.size());
        const auto requests = SampleReclaimRequestsSnapshot();
        ASSERT_EQ(1u, requests.size());
        EXPECT_EQ(1000, requests.front().second);
    }
}

TEST_F(CacheReclaimerTest, TestKeySamplingResumesAfterWorkerContention) {
    cache_reclaimer_->job_state_flag_ = true;
    cache_reclaimer_->sampling_size_ = 2;
    cache_reclaimer_->sampling_size_per_task_ = 1;
    for (const bool bounded : {false, true}) {
        ReclaimCandidateVector candidates;
        CheckSamplingResumesAfterWorkerContention(sample_reclaim_requests_mutex, [&] {
            return cache_reclaimer_->DoKeySamplingWithSize(
                request_context_, instance_infos.front(), 2, bounded, candidates);
        });
        EXPECT_EQ(2u, candidates.size());
    }
}

TEST_F(CacheReclaimerTest, TestFairKeySamplingSubmitsBoundedWaves) {
    cache_reclaimer_->Stop();
    cache_reclaimer_ = std::make_unique<CacheReclaimer>(5, 1, 1, 10, 2, rm_, mim_, msm_, spe_, mr_, em_, nullptr);
    cache_reclaimer_->job_state_flag_ = true;
    sample_reclaim_keys = {1};
    get_out_properties = {{{PROPERTY_LRU_TIME, "1"}}};
    mi_sample_reclaim_delay = std::chrono::milliseconds(300);

    ReclaimCandidateVector candidates;
    auto sampling_future = std::async(std::launch::async, [&] {
        return cache_reclaimer_->DoKeySamplingWithSize(request_context_, instance_infos.front(), 5, true, candidates);
    });

    // Before the first tasks can finish, only one wave (two tasks) may
    // be admitted. An unbounded submission would report five in-flight
    // tasks and leave three queued.
    EXPECT_TRUE(WaitUntil(
        [this] {
            std::lock_guard<std::mutex> lock(cache_reclaimer_->task_queue_mutex_);
            return cache_reclaimer_->in_flight_sampling_tasks_.load() == 2 && cache_reclaimer_->task_queue_.empty();
        },
        std::chrono::milliseconds(200)));
    EXPECT_TRUE(sampling_future.get());
    EXPECT_EQ(5, candidates.size());
}

TEST_F(CacheReclaimerTest, TestFairKeySamplingFailureClearsPartialWaveResults) {
    cache_reclaimer_->Stop();
    cache_reclaimer_ = std::make_unique<CacheReclaimer>(5, 1, 1, 10, 2, rm_, mim_, msm_, spe_, mr_, em_, nullptr);
    cache_reclaimer_->job_state_flag_ = true;
    sample_reclaim_keys = {1};
    sample_reclaim_results = {
        ErrorCode::EC_OK,
        ErrorCode::EC_OK,
        ErrorCode::EC_ERROR,
        ErrorCode::EC_OK,
    };

    ReclaimCandidateVector candidates = {{999, 999}};
    EXPECT_FALSE(
        cache_reclaimer_->DoKeySamplingWithSize(request_context_, instance_infos.front(), 5, true, candidates));
    EXPECT_TRUE(candidates.empty());
    ASSERT_TRUE(WaitUntil([this] { return cache_reclaimer_->in_flight_sampling_tasks_.load() == 0; }));
    // Cancellation may reach the other worker in the failed wave before it calls the indexer.
    const auto request_count = SampleReclaimRequestsSnapshot().size();
    EXPECT_GE(request_count, 3u);
    EXPECT_LE(request_count, 4u);
}

TEST_F(CacheReclaimerTest, TestFairKeySamplingTimeoutClearsPartialWaveResults) {
    cache_reclaimer_->Stop();
    cache_reclaimer_ = std::make_unique<CacheReclaimer>(2, 1, 1, 10, 1, rm_, mim_, msm_, spe_, mr_, em_, nullptr);
    cache_reclaimer_->job_state_flag_ = true;
    cache_reclaimer_->future_timeout_ms_.store(50);
    sample_reclaim_keys = {1};
    mi_sample_reclaim_delays = {
        std::chrono::milliseconds{0},
        std::chrono::milliseconds{500},
    };

    ReclaimCandidateVector candidates = {{999, 999}};
    const auto begin = std::chrono::steady_clock::now();
    EXPECT_FALSE(
        cache_reclaimer_->DoKeySamplingWithSize(request_context_, instance_infos.front(), 2, true, candidates));
    const auto elapsed = std::chrono::steady_clock::now() - begin;
    EXPECT_LT(elapsed, std::chrono::milliseconds{300});
    EXPECT_TRUE(candidates.empty());
    EXPECT_EQ(2, SampleReclaimRequestsSnapshot().size());

    ASSERT_TRUE(WaitUntil([this] { return cache_reclaimer_->in_flight_sampling_tasks_.load() == 0; },
                          std::chrono::milliseconds{1000}));
}

TEST_F(CacheReclaimerTest, TestDoKeySamplingFutureTimeout_SampleReclaimCandidatesHangs) {
    // when SampleReclaimCandidates blocks longer than the future timeout,
    // DoKeySampling should return false instead of blocking forever
    sample_reclaim_keys = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    get_out_properties = {
        {{PROPERTY_LRU_TIME, "0"}},
        {{PROPERTY_LRU_TIME, "1"}},
        {{PROPERTY_LRU_TIME, "2"}},
        {{PROPERTY_LRU_TIME, "3"}},
        {{PROPERTY_LRU_TIME, "4"}},
        {{PROPERTY_LRU_TIME, "5"}},
        {{PROPERTY_LRU_TIME, "6"}},
        {{PROPERTY_LRU_TIME, "7"}},
        {{PROPERTY_LRU_TIME, "8"}},
        {{PROPERTY_LRU_TIME, "9"}},
    };

    // set a very short future timeout (50ms) and a long sample delay (500ms)
    cache_reclaimer_->future_timeout_ms_.store(50);
    mi_sample_reclaim_delay = std::chrono::milliseconds{500};

    // use multi-thread path: sampling_size > sampling_size_per_task
    cache_reclaimer_->sampling_size_.store(10);
    cache_reclaimer_->sampling_size_per_task_.store(5);

    ReclaimCandidateVector candidates;

    const auto t0 = std::chrono::steady_clock::now();
    ASSERT_FALSE(cache_reclaimer_->DoKeySampling(request_context_, instance_infos.front(), candidates));
    const auto elapsed = std::chrono::steady_clock::now() - t0;

    // should return within the timeout budget (~50ms), not wait for the full 500ms task
    ASSERT_LT(elapsed, std::chrono::milliseconds(300));

    // in-flight counter was incremented for 2 tasks
    ASSERT_GT(cache_reclaimer_->in_flight_sampling_tasks_.load(), 0u);

    // wait for background tasks to finish naturally
    while (cache_reclaimer_->in_flight_sampling_tasks_.load() > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

TEST_F(CacheReclaimerTest, TestDoKeySamplingFutureTimeout_CandidateTimestampReadHangs) {
    // The backend's timestamp read remains covered by the combined candidate
    // call and must not let DoKeySampling block past its future timeout.
    // DoKeySampling should return false instead of blocking forever
    sample_reclaim_keys = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    get_out_properties = {
        {{PROPERTY_LRU_TIME, "0"}},
        {{PROPERTY_LRU_TIME, "1"}},
        {{PROPERTY_LRU_TIME, "2"}},
        {{PROPERTY_LRU_TIME, "3"}},
        {{PROPERTY_LRU_TIME, "4"}},
        {{PROPERTY_LRU_TIME, "5"}},
        {{PROPERTY_LRU_TIME, "6"}},
        {{PROPERTY_LRU_TIME, "7"}},
        {{PROPERTY_LRU_TIME, "8"}},
        {{PROPERTY_LRU_TIME, "9"}},
    };

    // set a very short future timeout (50ms) and a long timestamp read delay (500ms)
    cache_reclaimer_->future_timeout_ms_.store(50);
    mi_getprop_delay = std::chrono::milliseconds{500};

    // use multi-thread path so the candidate calls are bounded by futures
    cache_reclaimer_->sampling_size_.store(10);
    cache_reclaimer_->sampling_size_per_task_.store(5);
    cache_reclaimer_->batching_size_.store(1);

    ReclaimCandidateVector candidates;
    ASSERT_FALSE(cache_reclaimer_->DoKeySampling(request_context_, instance_infos.front(), candidates));

    // wait for background tasks to finish naturally
    while (cache_reclaimer_->in_flight_sampling_tasks_.load() > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

TEST_F(CacheReclaimerTest, TestDoKeySamplingFutureTimeout_NoTimeoutOnFastTasks) {
    // when tasks complete quickly, DoKeySampling should succeed normally
    // even with a timeout configured
    sample_reclaim_keys = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    get_out_properties = {
        {{PROPERTY_LRU_TIME, "0"}},
        {{PROPERTY_LRU_TIME, "1"}},
        {{PROPERTY_LRU_TIME, "2"}},
        {{PROPERTY_LRU_TIME, "3"}},
        {{PROPERTY_LRU_TIME, "4"}},
        {{PROPERTY_LRU_TIME, "5"}},
        {{PROPERTY_LRU_TIME, "6"}},
        {{PROPERTY_LRU_TIME, "7"}},
        {{PROPERTY_LRU_TIME, "8"}},
        {{PROPERTY_LRU_TIME, "9"}},
    };

    // set a reasonable future timeout (5000ms) and no delay
    cache_reclaimer_->future_timeout_ms_.store(5000);
    mi_sample_reclaim_delay = std::chrono::milliseconds{0};
    mi_getprop_delay = std::chrono::milliseconds{0};

    // use multi-thread path
    cache_reclaimer_->sampling_size_.store(10);
    cache_reclaimer_->sampling_size_per_task_.store(5);

    ReclaimCandidateVector candidates;
    ASSERT_TRUE(cache_reclaimer_->DoKeySampling(request_context_, instance_infos.front(), candidates));
    ASSERT_EQ(10u, candidates.size());

    // all tasks completed, in-flight should be zero
    ASSERT_EQ(0u, cache_reclaimer_->in_flight_sampling_tasks_.load());
}

TEST_F(CacheReclaimerTest, TestDoKeySamplingFutureTimeout_DeadlineBoundsAllFutures) {
    // verify that the total wait is bounded by a single deadline, not
    // N * timeout (where N is the number of worker tasks)
    sample_reclaim_keys = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    get_out_properties = {
        {{PROPERTY_LRU_TIME, "0"}},
        {{PROPERTY_LRU_TIME, "1"}},
        {{PROPERTY_LRU_TIME, "2"}},
        {{PROPERTY_LRU_TIME, "3"}},
        {{PROPERTY_LRU_TIME, "4"}},
        {{PROPERTY_LRU_TIME, "5"}},
        {{PROPERTY_LRU_TIME, "6"}},
        {{PROPERTY_LRU_TIME, "7"}},
        {{PROPERTY_LRU_TIME, "8"}},
        {{PROPERTY_LRU_TIME, "9"}},
    };

    // 100ms timeout, 500ms delay; 5 worker tasks should all time out
    // but total wait should be ~100ms, not 5 * 100ms
    cache_reclaimer_->future_timeout_ms_.store(100);
    mi_sample_reclaim_delay = std::chrono::milliseconds{500};

    cache_reclaimer_->sampling_size_.store(10);
    cache_reclaimer_->sampling_size_per_task_.store(2); // 5 tasks

    ReclaimCandidateVector candidates;

    const auto t0 = std::chrono::steady_clock::now();
    ASSERT_FALSE(cache_reclaimer_->DoKeySampling(request_context_, instance_infos.front(), candidates));
    const auto elapsed = std::chrono::steady_clock::now() - t0;

    // should be bounded by ~100ms deadline, not 500ms (5 tasks * 100ms)
    ASSERT_LT(elapsed, std::chrono::milliseconds(300));

    // wait for background tasks to finish
    while (cache_reclaimer_->in_flight_sampling_tasks_.load() > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

TEST_F(CacheReclaimerTest, TestDoKeySamplingFutureTimeout_WorkerSaturationGuard) {
    // when all workers are occupied by timed-out tasks, subsequent
    // DoKeySampling calls should fail fast without submitting more work
    sample_reclaim_keys = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    get_out_properties = {
        {{PROPERTY_LRU_TIME, "0"}},
        {{PROPERTY_LRU_TIME, "1"}},
        {{PROPERTY_LRU_TIME, "2"}},
        {{PROPERTY_LRU_TIME, "3"}},
        {{PROPERTY_LRU_TIME, "4"}},
        {{PROPERTY_LRU_TIME, "5"}},
        {{PROPERTY_LRU_TIME, "6"}},
        {{PROPERTY_LRU_TIME, "7"}},
        {{PROPERTY_LRU_TIME, "8"}},
        {{PROPERTY_LRU_TIME, "9"}},
    };

    // simulate saturated worker pool by setting in_flight >= workers_.size()
    cache_reclaimer_->in_flight_sampling_tasks_.store(cache_reclaimer_->workers_.size());

    cache_reclaimer_->future_timeout_ms_.store(5000);
    mi_sample_reclaim_delay = std::chrono::milliseconds{0};
    cache_reclaimer_->sampling_size_.store(10);
    cache_reclaimer_->sampling_size_per_task_.store(5);

    ReclaimCandidateVector candidates;

    // should immediately return false without submitting new work
    const auto t0 = std::chrono::steady_clock::now();
    ASSERT_FALSE(cache_reclaimer_->DoKeySampling(request_context_, instance_infos.front(), candidates));
    const auto elapsed = std::chrono::steady_clock::now() - t0;
    ASSERT_LT(elapsed, std::chrono::milliseconds(50));

    // restore
    cache_reclaimer_->in_flight_sampling_tasks_.store(0);
}

TEST_F(CacheReclaimerTest, TestDupKeys) {
    {
        const ReclaimCandidateVector candidates = {
            {0, 1}, {0, 1}, {2, 2}, {3, 3}, {4, 4}, {5, 5}, {6, 6}, {7, 7}, {8, 8}, {9, 9}};
        cache_reclaimer_->sampling_size_.store(candidates.size());
        cache_reclaimer_->sampling_size_per_task_.store(100);
        cache_reclaimer_->batching_size_.store(candidates.size());

        std::vector<std::int64_t> batch;
        CacheReclaimer::AgeStats lru_age_stats;
        ASSERT_TRUE(cache_reclaimer_->MakeBatchByLRU(
            request_context_.get(), instance_infos.front(), candidates, batch, lru_age_stats));
        ASSERT_EQ(9, batch.size());
        // ages: now_us-1, now_us-2, ..., now_us-9 → min=now_us-9, max=now_us-1, diff=8
        EXPECT_GT(lru_age_stats.min_us, 0);
        EXPECT_GT(lru_age_stats.max_us, 0);
        EXPECT_GT(lru_age_stats.avg_us, 0);
        EXPECT_LE(lru_age_stats.min_us, lru_age_stats.avg_us);
        EXPECT_LE(lru_age_stats.avg_us, lru_age_stats.max_us);
        EXPECT_EQ(lru_age_stats.max_us - lru_age_stats.min_us, 8);
    }

    {
        const ReclaimCandidateVector candidates = {
            {1, 0}, {1, 1}, {1, 2}, {1, 3}, {1, 4}, {1, 5}, {1, 6}, {1, 7}, {1, 8}, {1, 9}};
        cache_reclaimer_->sampling_size_.store(candidates.size());
        cache_reclaimer_->sampling_size_per_task_.store(100);
        cache_reclaimer_->batching_size_.store(2);

        std::vector<std::int64_t> batch;
        CacheReclaimer::AgeStats lru_age_stats;
        ASSERT_TRUE(cache_reclaimer_->MakeBatchByLRU(
            request_context_.get(), instance_infos.front(), candidates, batch, lru_age_stats));
        ASSERT_EQ(1, batch.size());
        // Repeated key 1 keeps timestamp 9, including when an earlier read returned zero.
        EXPECT_GT(lru_age_stats.min_us, 0);
        EXPECT_EQ(lru_age_stats.max_us, lru_age_stats.min_us);
        EXPECT_EQ(lru_age_stats.avg_us, lru_age_stats.min_us);
    }

    {
        const ReclaimCandidateVector candidates = {
            {1, 9}, {1, 9}, {1, 9}, {1, 9}, {1, 9}, {1, 9}, {1, 9}, {2, 10}, {1, 9}, {1, 9}};
        cache_reclaimer_->sampling_size_.store(candidates.size());
        cache_reclaimer_->sampling_size_per_task_.store(100);
        cache_reclaimer_->batching_size_.store(2);

        std::vector<std::int64_t> batch;
        CacheReclaimer::AgeStats lru_age_stats;
        ASSERT_TRUE(cache_reclaimer_->MakeBatchByLRU(
            request_context_.get(), instance_infos.front(), candidates, batch, lru_age_stats));
        ASSERT_EQ(2, batch.size());
        // keys={1*7,2,1,1}, tp={9*7,10,9,9}; sorted → key=1(tp=9) then key=2(tp=10)
        // ages: now_us-9 and now_us-10 → min=now_us-10, max=now_us-9, diff=1
        EXPECT_GT(lru_age_stats.min_us, 0);
        EXPECT_GT(lru_age_stats.max_us, 0);
        EXPECT_GT(lru_age_stats.avg_us, 0);
        EXPECT_LE(lru_age_stats.min_us, lru_age_stats.avg_us);
        EXPECT_LE(lru_age_stats.avg_us, lru_age_stats.max_us);
        EXPECT_EQ(lru_age_stats.max_us - lru_age_stats.min_us, 1);
    }
}

// 活跃迁移任务不影响 FilterLocID 的驱逐选择；HasMigrationTask 只用于防重复迁移提交。
TEST_F(CacheReclaimerTest, TestFilterLocIDDoesNotSkipActiveMigrationTask) {
    const auto ins_info = InstanceInfoFactory();

    // seed 一个活跃迁移任务，使 HasMigrationTask(42) 为真（43 无）。
    mm_->DebugInsertActiveCopyTask(ins_info->instance_id(), 42, "");
    ASSERT_TRUE(mm_->HasMigrationTask(ins_info->instance_id(), 42));
    ASSERT_FALSE(mm_->HasMigrationTask(ins_info->instance_id(), 43));

    auto make_serving_map = [](const std::string &loc_id) {
        CacheLocationMap m;
        auto loc =
            std::make_shared<CacheLocation>(loc_id,
                                            CacheLocationStatus::CLS_SERVING,
                                            DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                            1,
                                            std::vector<LocationSpec>{LocationSpec("TP0", "dummy://d/" + loc_id)});
        m.emplace(loc_id, loc);
        return m;
    };

    // case 1: 仅 group 级（general）水位超阈值 -> 收集所有可驱逐 location。
    {
        batch_get_loc_out_maps = {make_serving_map("loc_a"), make_serving_map("loc_b")};
        batch_get_loc_result = ErrorCode::EC_OK;

        CacheReclaimer::WaterLevelExceed wl;
        wl.SetGroupBytesWaterLevelExceed(true);
        ASSERT_FALSE(wl.CheckStorageTypeWaterLevelExceed());

        std::vector<std::vector<std::string>> out;
        CacheReclaimer::AgeStats age_stats;
        ASSERT_TRUE(FilterLocations(ins_info, {42, 43}, wl, out, age_stats));
        ASSERT_EQ(2u, out.size());
        ASSERT_EQ(1u, out[0].size()) << "active migration task should not suppress eviction";
        ASSERT_EQ("loc_a", out[0][0]);
        ASSERT_EQ(1u, out[1].size());
        ASSERT_EQ("loc_b", out[1][0]);
    }

    // case 2: 某存储类型水位超阈值 -> 同样不因活跃迁移任务跳过。
    {
        batch_get_loc_out_maps = {make_serving_map("loc_a"), make_serving_map("loc_b")};
        batch_get_loc_result = ErrorCode::EC_OK;

        CacheReclaimer::WaterLevelExceed wl;
        wl.SetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_DUMMY, true);
        ASSERT_TRUE(wl.CheckStorageTypeWaterLevelExceed());

        std::vector<std::vector<std::string>> out;
        CacheReclaimer::AgeStats age_stats;
        ASSERT_TRUE(FilterLocations(ins_info, {42, 43}, wl, out, age_stats));
        ASSERT_EQ(2u, out.size());
        ASSERT_EQ(1u, out[0].size()) << "migrating block not protected in storage-type eviction zone";
        ASSERT_EQ("loc_a", out[0][0]);
        ASSERT_EQ(1u, out[1].size());
        ASSERT_EQ("loc_b", out[1][0]);
    }
}

TEST_F(CacheReclaimerTest, TestOrphanWritingRespectsConfiguredGrace) {
    constexpr int64_t hour_us = 3600LL * 1000 * 1000;
    CacheReclaimerAsyncDeleteConfig config;
    config.orphan_writing_grace_period_ms = 2 * hour_us / 1000;
    SetUpReclaimer(std::make_shared<WriteLocationManager>(), config);
    const auto now_us = TimestampUtil::GetCurrentTimeUs();
    auto writing = [](int64_t created) {
        return MakeCacheLocation("w", CLS_WRITING, DataStorageType::DATA_STORAGE_TYPE_NFS, "nfs://store/w", created);
    };
    batch_get_loc_out_maps = {
        {{"w", writing(now_us - 2 * hour_us)}},
        {{"w", writing(now_us - hour_us)},
         {"s", MakeCacheLocation("s", CLS_SERVING, DataStorageType::DATA_STORAGE_TYPE_NFS, "nfs://store/s")}},
        {{"w", writing(0)}},
        {{"w", writing(now_us + hour_us)}},
    };

    CacheReclaimer::WaterLevelExceed wl;
    wl.SetGroupBytesWaterLevelExceed(true);
    std::vector<std::vector<std::string>> out;
    CacheReclaimer::AgeStats ages;
    ASSERT_TRUE(FilterLocations(InstanceInfoFactory(), {1, 2, 3, 4}, wl, out, ages));
    EXPECT_EQ((std::vector<std::vector<std::string>>{{"w"}, {"s"}, {}, {}}), out);
}

TEST_F(CacheReclaimerTest, TestFilterLocIDSkipsActiveWritingLocations) {
    auto write_location_manager = std::make_shared<WriteLocationManager>();
    SetUpReclaimer(write_location_manager);

    const auto ins_info = InstanceInfoFactory();
    mm_->DebugInsertActiveCopyTask(ins_info->instance_id(), 42, "migration_writing");
    MigrationManager::MigrationRequest preparing_req;
    preparing_req.instance_id = ins_info->instance_id();
    preparing_req.block_key = 45;
    preparing_req.src_storage_name = "hot_01";
    preparing_req.dst_storage_name = "cold_01";
    {
        std::lock_guard<std::mutex> lock(mm_->task_mutex_);
        ASSERT_TRUE(mm_->ReservePreparingTaskLocked(preparing_req));
    }
    write_location_manager->Put(
        "write_session", {44}, {"client_writing"}, 60, [](std::unique_ptr<WriteLocationManager::WriteLocationInfo>) {});

    auto make_writing_map = [](const std::string &loc_id) {
        CacheLocationMap m;
        auto loc =
            std::make_shared<CacheLocation>(loc_id,
                                            CacheLocationStatus::CLS_WRITING,
                                            DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                            1,
                                            std::vector<LocationSpec>{LocationSpec("TP0", "dummy://d/" + loc_id)});
        loc->set_create_time(1); // Old enough to exercise the session and copy fences.
        m.emplace(loc_id, loc);
        return m;
    };

    batch_get_loc_out_maps = {make_writing_map("migration_writing"),
                              make_writing_map("orphan_writing"),
                              make_writing_map("client_writing"),
                              make_writing_map("preparing_writing")};
    batch_get_loc_result = ErrorCode::EC_OK;

    CacheReclaimer::WaterLevelExceed wl;
    wl.SetGroupBytesWaterLevelExceed(true);

    std::vector<std::vector<std::string>> out;
    CacheReclaimer::AgeStats age_stats;
    ASSERT_TRUE(FilterLocations(ins_info, {42, 43, 44, 45}, wl, out, age_stats));
    ASSERT_EQ(4u, out.size());
    EXPECT_TRUE(out[0].empty()) << "active copy target should not be treated as orphan";
    ASSERT_EQ(1u, out[1].size());
    EXPECT_EQ("orphan_writing", out[1][0]);
    EXPECT_TRUE(out[2].empty()) << "active client write location should not be treated as orphan";
    EXPECT_TRUE(out[3].empty()) << "preparing copy target should be protected before location id is bound";
}

TEST_F(CacheReclaimerTest, TestFilterLocIDAllowsSourceAndAbandonedCopyTargetWithoutActiveTask) {
    const auto ins_info = InstanceInfoFactory();
    const int64_t source_create_time = 123;
    auto source = std::make_shared<CacheLocation>(
        "persistent_source",
        CacheLocationStatus::CLS_SERVING,
        DataStorageType::DATA_STORAGE_TYPE_DUMMY,
        1,
        std::vector<LocationSpec>{LocationSpec("TP0", "dummy://hot/persistent_source")});
    source->set_create_time(source_create_time);
    auto target = std::make_shared<CacheLocation>(
        "persistent_target",
        CacheLocationStatus::CLS_WRITING,
        DataStorageType::DATA_STORAGE_TYPE_DUMMY,
        1,
        std::vector<LocationSpec>{LocationSpec("TP0", "dummy://cold/persistent_target")});
    target->set_create_time(source_create_time);

    CacheLocationMap loc_map;
    loc_map.emplace(source->id(), source);
    loc_map.emplace(target->id(), target);
    batch_get_loc_out_maps = {loc_map};
    batch_get_loc_result = ErrorCode::EC_OK;

    CacheReclaimer::WaterLevelExceed wl;
    wl.SetGroupBytesWaterLevelExceed(true);
    std::vector<std::vector<std::string>> out;
    CacheReclaimer::AgeStats age_stats;
    ASSERT_TRUE(FilterLocations(ins_info, {46}, wl, out, age_stats));
    ASSERT_EQ(1u, out.size());
    // Without a write-session manager, ordinary WRITING eligibility cannot
    // be established. Removing CopyGuard must not weaken that existing rule.
    EXPECT_EQ((std::vector<std::string>{"persistent_source"}), out[0]);

    auto write_location_manager = std::make_shared<WriteLocationManager>();
    cache_reclaimer_ = std::make_unique<CacheReclaimer>(10,
                                                        100,
                                                        1,
                                                        10,
                                                        16,
                                                        rm_,
                                                        mim_,
                                                        msm_,
                                                        spe_,
                                                        mr_,
                                                        em_,
                                                        write_location_manager,
                                                        CacheReclaimerAsyncDeleteConfig{},
                                                        mm_);
    ASSERT_TRUE(FilterLocations(ins_info, {46}, wl, out, age_stats));
    ASSERT_EQ(1u, out.size());
    EXPECT_EQ((std::set<std::string>{"persistent_source", "persistent_target"}),
              (std::set<std::string>(out[0].begin(), out[0].end())));
}

// 活跃副本复制的源 location 被围栏：它的分片地址正被就地改写，水位选择不得选中它。
// 同一 block 的兄弟 SERVING 行照常参选。
TEST_F(CacheReclaimerTest, TestFilterLocIDSkipsActiveReplicaSwapSource) {
    const auto ins_info = InstanceInfoFactory();
    auto source = std::make_shared<CacheLocation>(
        "persistent_source",
        CacheLocationStatus::CLS_SERVING,
        DataStorageType::DATA_STORAGE_TYPE_DUMMY,
        1,
        std::vector<LocationSpec>{LocationSpec("TP0", "dummy://hot/persistent_source")});
    auto sibling =
        std::make_shared<CacheLocation>("sibling",
                                        CacheLocationStatus::CLS_SERVING,
                                        DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                        1,
                                        std::vector<LocationSpec>{LocationSpec("TP0", "dummy://hot/sibling")});
    CacheLocationMap loc_map;
    loc_map.emplace(source->id(), source);
    loc_map.emplace(sibling->id(), sibling);
    batch_get_loc_out_maps = {loc_map};
    batch_get_loc_result = ErrorCode::EC_OK;

    MigrationManager::MigrationRequest replica_req;
    replica_req.instance_id = ins_info->instance_id();
    replica_req.block_key = 47;
    replica_req.src_location_id = "persistent_source";
    replica_req.src_storage_name = "hot_01";
    replica_req.dst_storage_name = "hot_01";
    replica_req.is_replica_request = true;
    {
        std::lock_guard<std::mutex> lock(mm_->task_mutex_);
        ASSERT_TRUE(mm_->ReservePreparingTaskLocked(replica_req));
    }

    CacheReclaimer::WaterLevelExceed wl;
    wl.SetGroupBytesWaterLevelExceed(true);
    std::vector<std::vector<std::string>> out;
    CacheReclaimer::AgeStats age_stats;
    ASSERT_TRUE(FilterLocations(ins_info, {47}, wl, out, age_stats));
    ASSERT_EQ(1u, out.size());
    EXPECT_EQ((std::vector<std::string>{"sibling"}), out[0]);
}

/* -------- keep_both 分层淘汰优先级（多副本保冷弃热）stub + test -------- */
namespace {
std::shared_ptr<const InstanceGroup> g_cold_ig;
std::pair<ErrorCode, std::shared_ptr<const InstanceGroup>>
RegistryManager_GetInstanceGroup_cold_stub(void * /*obj*/, RequestContext * /*rc*/, const std::string & /*ig*/) {
    return {ErrorCode::EC_OK, g_cold_ig};
}
} // namespace

// 多层存储 keep_both 配套：总水位超限时，对同时有冷/热副本的 block 只淘汰热(源)副本、保留冷副本；
// 仅热副本的 block 维持正常淘汰。
TEST_F(CacheReclaimerTest, TestFilterLocIDKeepColdEvictHot) {
    // 构建带 target_storage=cold_01 的迁移策略的 IG，并通过 stub 让 GetInstanceGroup 返回它。
    auto ig = InstanceGroupFactory();
    {
        auto cfg = std::make_shared<CacheConfig>();
        auto strategy = std::make_shared<MigrationStrategy>();
        strategy->set_source_storage_name("hot_01");
        strategy->set_target_storage_name("cold_01");
        cfg->set_migration_strategies({strategy});
        ig->set_cache_config(cfg);
    }
    g_cold_ig = ig;
    stub_.set(ADDR(RegistryManager, GetInstanceGroup), RegistryManager_GetInstanceGroup_cold_stub);

    const auto ins_info = InstanceInfoFactory();

    auto make_loc = [](const std::string &loc_id, const std::string &storage) {
        return std::make_shared<CacheLocation>(
            loc_id,
            CacheLocationStatus::CLS_SERVING,
            DataStorageType::DATA_STORAGE_TYPE_DUMMY,
            1,
            std::vector<LocationSpec>{LocationSpec("TP0", "dummy://" + storage + "/" + loc_id)});
    };
    // block 0: 冷+热 双副本; block 1: 仅热副本
    CacheLocationMap m0;
    m0.emplace("hot_a", make_loc("hot_a", "hot_01"));
    m0.emplace("cold_a", make_loc("cold_a", "cold_01"));
    CacheLocationMap m1;
    m1.emplace("hot_b", make_loc("hot_b", "hot_01"));
    batch_get_loc_out_maps = {std::move(m0), std::move(m1)};
    batch_get_loc_result = ErrorCode::EC_OK;

    CacheReclaimer::WaterLevelExceed wl;
    wl.SetGroupBytesWaterLevelExceed(true); // 总水位超限分支
    ASSERT_FALSE(wl.CheckStorageTypeWaterLevelExceed());

    std::vector<std::vector<std::string>> out;
    CacheReclaimer::AgeStats age_stats;
    ASSERT_TRUE(FilterLocations(ins_info, {0, 1}, wl, out, age_stats));
    ASSERT_EQ(2u, out.size());
    // block 0 多副本 -> 只淘汰热副本 hot_a，保留 cold_a
    ASSERT_EQ(1u, out[0].size()) << "multi-replica block should evict only the hot copy";
    ASSERT_EQ("hot_a", out[0][0]);
    // block 1 仅热副本 -> 正常淘汰
    ASSERT_EQ(1u, out[1].size());
    ASSERT_EQ("hot_b", out[1][0]);

    stub_.reset(ADDR(RegistryManager, GetInstanceGroup));
    g_cold_ig.reset();
}

TEST_F(CacheReclaimerTest, TestFilterLocIDPendingColdDoesNotCompleteCoverage) {
    auto ig = InstanceGroupFactory();
    {
        auto cfg = std::make_shared<CacheConfig>();
        auto strategy = std::make_shared<MigrationStrategy>();
        strategy->set_source_storage_name("hot_01");
        strategy->set_target_storage_name("cold_01");
        cfg->set_migration_strategies({strategy});
        ig->set_cache_config(cfg);
    }
    g_cold_ig = ig;
    stub_.set(ADDR(RegistryManager, GetInstanceGroup), RegistryManager_GetInstanceGroup_cold_stub);

    const auto ins_info = InstanceInfoFactory();
    constexpr std::int64_t block_key = 0;
    auto hot_loc = std::make_shared<CacheLocation>("hot_full",
                                                   CacheLocationStatus::CLS_SERVING,
                                                   DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                                   2,
                                                   std::vector<LocationSpec>{
                                                       LocationSpec("TP0", "dummy://hot_01/hot_full/tp0"),
                                                       LocationSpec("TP1", "dummy://hot_01/hot_full/tp1"),
                                                   });
    auto pending_cold = std::make_shared<CacheLocation>(
        "cold_pending",
        CacheLocationStatus::CLS_SERVING,
        DataStorageType::DATA_STORAGE_TYPE_DUMMY,
        1,
        std::vector<LocationSpec>{LocationSpec("TP0", "dummy://cold_01/cold_pending/tp0")});
    auto available_cold = std::make_shared<CacheLocation>(
        "cold_available",
        CacheLocationStatus::CLS_SERVING,
        DataStorageType::DATA_STORAGE_TYPE_DUMMY,
        1,
        std::vector<LocationSpec>{LocationSpec("TP1", "dummy://cold_01/cold_available/tp1")});
    batch_get_loc_out_maps = {CacheLocationMap{
        {"hot_full", hot_loc},
        {"cold_pending", pending_cold},
        {"cold_available", available_cold},
    }};
    cache_reclaimer_->pending_locations_.insert({ins_info->instance_id(), block_key, "cold_pending"});

    CacheReclaimer::WaterLevelExceed water_level;
    water_level.SetGroupBytesWaterLevelExceed(true);
    std::vector<std::vector<std::string>> location_ids;
    CacheReclaimer::AgeStats age_stats;
    ASSERT_TRUE(FilterLocations(ins_info, {block_key}, water_level, location_ids, age_stats));
    ASSERT_EQ(1, location_ids.size());
    EXPECT_TRUE(location_ids.front().empty())
        << "a cold location pending deletion must not complete coverage for hot eviction";

    stub_.reset(ADDR(RegistryManager, GetInstanceGroup));
    g_cold_ig.reset();
}

TEST_F(CacheReclaimerTest, TestFilterLocIDDoesNotEvictHotWhenColdSpecsIncomplete) {
    auto ig = InstanceGroupFactory();
    {
        auto cfg = std::make_shared<CacheConfig>();
        auto strategy = std::make_shared<MigrationStrategy>();
        strategy->set_source_storage_name("hot_01");
        strategy->set_target_storage_name("cold_01");
        cfg->set_migration_strategies({strategy});
        ig->set_cache_config(cfg);
    }
    g_cold_ig = ig;
    stub_.set(ADDR(RegistryManager, GetInstanceGroup), RegistryManager_GetInstanceGroup_cold_stub);

    const auto ins_info = InstanceInfoFactory();
    auto hot_loc = std::make_shared<CacheLocation>("hot_full",
                                                   CacheLocationStatus::CLS_SERVING,
                                                   DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                                   2,
                                                   std::vector<LocationSpec>{
                                                       LocationSpec("TP0", "dummy://hot_01/hot_full/tp0"),
                                                       LocationSpec("TP1", "dummy://hot_01/hot_full/tp1"),
                                                   });
    auto partial_cold_loc = std::make_shared<CacheLocation>(
        "cold_partial",
        CacheLocationStatus::CLS_SERVING,
        DataStorageType::DATA_STORAGE_TYPE_DUMMY,
        1,
        std::vector<LocationSpec>{LocationSpec("TP0", "dummy://cold_01/cold_partial/tp0")});
    // A reporter may use the migration target name as its URI host and carry
    // the otherwise missing spec. It is not an ordinary cold-tier replica and
    // must not make the hot location eligible for physical reclamation.
    auto event_report_loc = std::make_shared<CacheLocation>(
        "event_report#mem#cold_01:9600",
        CacheLocationStatus::CLS_SERVING,
        DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
        1,
        std::vector<LocationSpec>{LocationSpec("TP1", "event_report://cold_01:9600/mem?size=1")});

    CacheLocationMap loc_map;
    loc_map.emplace("hot_full", hot_loc);
    loc_map.emplace("cold_partial", partial_cold_loc);
    loc_map.emplace("event_report", event_report_loc);
    batch_get_loc_out_maps = {std::move(loc_map)};
    batch_get_loc_result = ErrorCode::EC_OK;

    CacheReclaimer::WaterLevelExceed wl;
    wl.SetGroupBytesWaterLevelExceed(true);

    std::vector<std::vector<std::string>> out;
    CacheReclaimer::AgeStats age_stats;
    ASSERT_TRUE(FilterLocations(ins_info, {0}, wl, out, age_stats));
    ASSERT_EQ(1u, out.size());
    EXPECT_TRUE(out[0].empty()) << "hot location should stay until cold tier covers all of its specs";

    stub_.reset(ADDR(RegistryManager, GetInstanceGroup));
    g_cold_ig.reset();
}

TEST_F(CacheReclaimerTest, TestFilterLocIDDoesNotPreserveColdOrphanWriting) {
    auto write_location_manager = std::make_shared<WriteLocationManager>();
    cache_reclaimer_ = std::make_unique<CacheReclaimer>(10,
                                                        100,
                                                        1,
                                                        10,
                                                        16,
                                                        rm_,
                                                        mim_,
                                                        msm_,
                                                        spe_,
                                                        mr_,
                                                        em_,
                                                        write_location_manager,
                                                        CacheReclaimerAsyncDeleteConfig{},
                                                        mm_);

    auto ig = InstanceGroupFactory();
    {
        auto cfg = std::make_shared<CacheConfig>();
        auto strategy = std::make_shared<MigrationStrategy>();
        strategy->set_source_storage_name("hot_01");
        strategy->set_target_storage_name("cold_01");
        cfg->set_migration_strategies({strategy});
        ig->set_cache_config(cfg);
    }
    g_cold_ig = ig;
    stub_.set(ADDR(RegistryManager, GetInstanceGroup), RegistryManager_GetInstanceGroup_cold_stub);

    const auto ins_info = InstanceInfoFactory();
    auto make_loc = [](const std::string &loc_id, const std::string &storage, CacheLocationStatus status) {
        return std::make_shared<CacheLocation>(
            loc_id,
            status,
            DataStorageType::DATA_STORAGE_TYPE_DUMMY,
            1,
            std::vector<LocationSpec>{LocationSpec("TP0", "dummy://" + storage + "/" + loc_id)});
    };

    CacheLocationMap loc_map;
    loc_map.emplace("hot_serving", make_loc("hot_serving", "hot_01", CacheLocationStatus::CLS_SERVING));
    auto orphan = make_loc("cold_orphan", "cold_01", CacheLocationStatus::CLS_WRITING);
    orphan->set_create_time(1);
    loc_map.emplace("cold_orphan", orphan);
    batch_get_loc_out_maps = {std::move(loc_map)};
    batch_get_loc_result = ErrorCode::EC_OK;

    CacheReclaimer::WaterLevelExceed wl;
    wl.SetGroupBytesWaterLevelExceed(true);

    std::vector<std::vector<std::string>> out;
    CacheReclaimer::AgeStats age_stats;
    ASSERT_TRUE(FilterLocations(ins_info, {0}, wl, out, age_stats));
    ASSERT_EQ(1u, out.size());
    ASSERT_EQ(2u, out[0].size());
    std::sort(out[0].begin(), out[0].end());
    EXPECT_EQ("cold_orphan", out[0][0]);
    EXPECT_EQ("hot_serving", out[0][1]);

    stub_.reset(ADDR(RegistryManager, GetInstanceGroup));
    g_cold_ig.reset();
}

/* ---------------- increment B: migration strategy stubs ---------------- */

namespace {
CacheLocationConstPtr
MakeLocWithStatus(const std::string &id, const std::string &storage, const CacheLocationStatus status) {
    return std::make_shared<CacheLocation>(
        id,
        status,
        DataStorageType::DATA_STORAGE_TYPE_DUMMY,
        1,
        std::vector<LocationSpec>{LocationSpec("TP0", "dummy://" + storage + "/p_" + id)});
}

CacheLocationConstPtr MakeServingLoc(const std::string &id, const std::string &storage) {
    return MakeLocWithStatus(id, storage, CacheLocationStatus::CLS_SERVING);
}
} // namespace

// 按请求 key 构造对齐的 location map（不依赖 batch 顺序）：
//   10,20,21,22,30 -> 仅在 hot_01
//   11             -> hot_01 + cold_01(目标已有副本)
//   12             -> 仅在 other_storage(非源)
//   13             -> hot_01 + cold_01(目标已有 WRITING location)
//   40             -> 仅在 hot_02
ErrorCode MigrateTest_BatchGetLocation_stub(void *obj,
                                            RequestContext *rc,
                                            const std::vector<std::int64_t> &kv,
                                            const BlockMask &bm,
                                            std::vector<CacheLocationMap> &out_loc_maps) {
    ++batch_get_loc_call_counter;
    out_loc_maps.clear();
    for (const auto k : kv) {
        CacheLocationMap m;
        switch (k) {
        case 10:
        case 20:
        case 21:
        case 22:
        case 30:
            m.emplace("src_" + std::to_string(k), MakeServingLoc("src_" + std::to_string(k), "hot_01"));
            break;
        case 40:
            m.emplace("src_" + std::to_string(k), MakeServingLoc("src_" + std::to_string(k), "hot_02"));
            break;
        case 50:
            m.emplace("src_50", MakeServingLoc("src_50", "hot_vcns"));
            break;
        case 60:
        case 61:
            // Location ids are scoped by block key. Reusing one here lets the
            // pending-snapshot test detect an incorrect cross-block flattened set.
            m.emplace("shared_src", MakeServingLoc("shared_src", "hot_01"));
            break;
        case 62:
            m.emplace("src_62", MakeServingLoc("src_62", "hot_01"));
            m.emplace("dst_62", MakeServingLoc("dst_62", "cold_01"));
            break;
        case 11:
            m.emplace("src_11", MakeServingLoc("src_11", "hot_01"));
            m.emplace("dst_11", MakeServingLoc("dst_11", "cold_01"));
            break;
        case 13:
            m.emplace("src_13", MakeServingLoc("src_13", "hot_01"));
            m.emplace("dst_13", MakeLocWithStatus("dst_13", "cold_01", CacheLocationStatus::CLS_WRITING));
            break;
        case 12:
            m.emplace("oth_12", MakeServingLoc("oth_12", "other_storage"));
            break;
        default:
            break;
        }
        out_loc_maps.emplace_back(std::move(m));
    }
    return ErrorCode::EC_OK;
}

namespace {
std::mutex async_prepare_read_mutex;
std::condition_variable async_prepare_read_cv;
bool async_prepare_read_started = false;
bool release_async_prepare_read = false;

ErrorCode BlockingMigrateTest_BatchGetLocation_stub(void *obj,
                                                    RequestContext *rc,
                                                    const std::vector<std::int64_t> &kv,
                                                    const BlockMask &bm,
                                                    std::vector<CacheLocationMap> &out_loc_maps) {
    {
        std::unique_lock<std::mutex> lock(async_prepare_read_mutex);
        async_prepare_read_started = true;
        async_prepare_read_cv.notify_all();
        async_prepare_read_cv.wait(lock, []() { return release_async_prepare_read; });
    }
    return MigrateTest_BatchGetLocation_stub(obj, rc, kv, bm, out_loc_maps);
}
} // namespace

std::vector<ErrorCode> MigrationManager_BatchSubmit_stub(void *obj,
                                                         const std::string &trace_id,
                                                         std::vector<MigrationManager::MigrationRequest> requests,
                                                         MigrationManager::CopyConcurrencyLimit copy_limit,
                                                         bool lifecycle_lock_held) {
    static_cast<void>(obj);
    static_cast<void>(lifecycle_lock_held);
    captured_copy_trace = trace_id;
    captured_copy_reqs = requests;
    captured_copy_req_batches.emplace_back(requests);
    captured_copy_limits.emplace_back(std::move(copy_limit));
    return std::vector<ErrorCode>(requests.size(), ErrorCode::EC_OK);
}

namespace {
std::vector<MigrationManager::MigrationRequest> limited_copy_accepted_reqs;
std::vector<ErrorCode> limited_copy_results;

// This dispatch fixture stubs metadata and does not exercise actual backend
// submission. Model the BatchSubmit group gate separately from its candidate
// input; the real gate/byte-credit path is covered in MigrationManagerTest.
std::vector<ErrorCode>
MigrationManager_BatchSubmitWithGroupLimit_stub(void *obj,
                                                const std::string &trace_id,
                                                std::vector<MigrationManager::MigrationRequest> requests,
                                                MigrationManager::CopyConcurrencyLimit copy_limit,
                                                bool lifecycle_lock_held) {
    MigrationManager_BatchSubmit_stub(obj, trace_id, requests, copy_limit, lifecycle_lock_held);
    auto *manager = static_cast<MigrationManager *>(obj);
    const auto active = manager->ActiveTaskCountForGroup(copy_limit.instance_group_name);
    auto available = copy_limit.enabled()
                         ? (copy_limit.max_concurrency > active ? copy_limit.max_concurrency - active : 0)
                         : SIZE_MAX;
    limited_copy_accepted_reqs.clear();
    limited_copy_results.assign(requests.size(), EC_OUT_OF_LIMIT);
    for (size_t i = 0; i < requests.size(); ++i) {
        if (copy_limit.enabled() && requests[i].instance_group_name != copy_limit.instance_group_name) {
            limited_copy_results[i] = EC_BADARGS;
            continue;
        }
        if (available == 0) {
            continue;
        }
        limited_copy_results[i] = EC_OK;
        limited_copy_accepted_reqs.push_back(requests[i]);
        --available;
    }
    return limited_copy_results;
}
} // namespace

ErrorCode MigrationManager_MarkForTieredWrite_stub(void *obj,
                                                   const std::string &instance_id,
                                                   const std::vector<std::int64_t> &block_keys,
                                                   const std::string &dst_storage_name,
                                                   int64_t timeout_ms) {
    static_cast<void>(obj);
    static_cast<void>(instance_id);
    static_cast<void>(timeout_ms);
    captured_mark_keys = block_keys;
    captured_mark_target = dst_storage_name;
    return ErrorCode::EC_OK;
}

std::vector<std::int64_t> captured_async_prepare_keys;
std::vector<std::vector<std::string>> captured_async_prepare_pending_locations;

bool MigrationManager_SubmitAsyncMigrationPrepare_stub(void *obj, MigrationManager::AsyncMigrationPrepareJob job) {
    static_cast<void>(obj);
    captured_async_prepare_keys = std::move(job.block_keys);
    captured_async_prepare_pending_locations = std::move(job.pending_location_ids_by_block);
    return true;
}

static MigrationStrategy
MakeStrategy(const std::string &src, const std::string &dst, bool copy_enabled, bool mark_enabled) {
    MigrationStrategy strategy;
    strategy.set_source_storage_name(src);
    strategy.set_target_storage_name(dst);
    strategy.set_trigger_threshold(0.5);
    MigrationMethods methods;
    methods.set_copy(MigrationCopyMethod(copy_enabled));
    methods.set_mark(MigrationMarkMethod(mark_enabled));
    strategy.set_methods(methods);
    strategy.set_retention(MigrationRetention::MIGRATION_RETENTION_DELETE_SOURCE);
    return strategy;
}

TEST_F(CacheReclaimerTest, TestAsyncMigrationPrepareDispatch) {
    stub_.set(ADDR(MigrationManager, BatchSubmit), MigrationManager_BatchSubmitWithGroupLimit_stub);
    stub_.set(ADDR(MigrationManager, MarkForTieredWrite), MigrationManager_MarkForTieredWrite_stub);

    cache_reclaimer_->job_state_flag_ = true; // 让 IsRunning() 为真，无需启动 cron 线程

    const auto ins_info = InstanceInfoFactory();
    stub_.set(ADDR(MetaSearcher, BatchGetLocation), MigrateTest_BatchGetLocation_stub);
    const auto configure_strategy = [&](const MigrationStrategy &strategy, const std::size_t copy_limit) {
        auto instance_group = InstanceGroupFactory();
        auto config = std::make_shared<CacheConfig>();
        config->set_reclaim_strategy(instance_group->cache_config()->reclaim_strategy());
        config->set_meta_indexer_config(instance_group->cache_config()->meta_indexer_config());
        config->set_migration_copy_max_concurrency(static_cast<int64_t>(copy_limit));
        // Async Prepare does not imply ASYNC_REQUIRED Copy: use the SYNC limit.
        config->set_migration_async_copy_max_concurrency(static_cast<int64_t>(copy_limit + 16));
        config->set_migration_strategies({std::make_shared<MigrationStrategy>(strategy)});
        instance_group->set_cache_config(config);
        EnableAsyncMigration(instance_group, ins_info);
    };

    // ---- 场景 A：准入过滤（仅 copy）----
    {
        captured_copy_reqs.clear();
        captured_copy_req_batches.clear();
        const std::vector<std::int64_t> batch = {10, 11, 12, 13};

        const auto strategy = MakeStrategy("hot_01", "cold_01", /*copy*/ true, /*mark*/ false);
        configure_strategy(strategy, 5);
        ASSERT_TRUE(cache_reclaimer_->SubmitMigrationPrepareJob(request_context_, ins_info, strategy, batch));
        ASSERT_TRUE(WaitForAsyncMigrationIdle());

        // 仅 block 10 合格：11 目标已有 SERVING 副本，12 不在源 storage 上，13 目标已有 WRITING location
        ASSERT_EQ(1u, captured_copy_reqs.size());
        ASSERT_EQ(10, captured_copy_reqs[0].block_key);
        ASSERT_EQ("src_10", captured_copy_reqs[0].src_location_id);
        ASSERT_EQ("hot_01", captured_copy_reqs[0].src_storage_name);
        ASSERT_EQ("cold_01", captured_copy_reqs[0].dst_storage_name);
    }

    // A source already accepted by async deletion is excluded even while its
    // metadata still reports SERVING before the delete worker publishes DELETING.
    {
        captured_copy_reqs.clear();
        captured_copy_req_batches.clear();
        const std::vector<std::int64_t> batch = {10};
        cache_reclaimer_->pending_locations_.insert({ins_info->instance_id(), 10, "src_10"});

        const auto strategy = MakeStrategy("hot_01", "cold_01", /*copy*/ true, /*mark*/ false);
        configure_strategy(strategy, 1);
        ASSERT_TRUE(cache_reclaimer_->SubmitMigrationPrepareJob(request_context_, ins_info, strategy, batch));
        ASSERT_TRUE(WaitForAsyncMigrationIdle());

        EXPECT_TRUE(captured_copy_reqs.empty());
        cache_reclaimer_->pending_locations_.erase({ins_info->instance_id(), 10, "src_10"});
    }

    // ---- 场景 B：并发预算上限 ----
    {
        captured_copy_reqs.clear();
        captured_copy_req_batches.clear();
        const std::vector<std::int64_t> batch = {20, 21, 22};

        const auto strategy = MakeStrategy("hot_01", "cold_01", /*copy*/ true, /*mark*/ false);
        configure_strategy(strategy, 2);
        ASSERT_TRUE(cache_reclaimer_->SubmitMigrationPrepareJob(request_context_, ins_info, strategy, batch));
        ASSERT_TRUE(WaitForAsyncMigrationIdle());

        // 候选不能按 slot 数提前截断；全部 3 项交给 BatchSubmit 的 group
        // 硬准入，只有 2 项成功，第三项明确返回 EC_OUT_OF_LIMIT。
        ASSERT_EQ(3u, captured_copy_reqs.size());
        ASSERT_FALSE(captured_copy_limits.empty());
        ASSERT_TRUE(captured_copy_limits.back().enabled());
        ASSERT_EQ(ins_info->instance_group_name(), captured_copy_limits.back().instance_group_name);
        ASSERT_EQ(2u, captured_copy_limits.back().max_concurrency);
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OUT_OF_LIMIT}), limited_copy_results);
        ASSERT_EQ(2u, limited_copy_accepted_reqs.size());
        for (const auto &req : limited_copy_accepted_reqs) {
            ASSERT_TRUE(req.block_key == 20 || req.block_key == 21 || req.block_key == 22);
            ASSERT_EQ("hot_01", req.src_storage_name);
        }
    }

    // ---- 场景 C：mark 路径 ----
    {
        captured_copy_reqs.clear();
        captured_copy_req_batches.clear();
        captured_mark_keys.clear();
        const std::vector<std::int64_t> batch = {30};

        const auto strategy = MakeStrategy("hot_01", "cold_01", /*copy*/ false, /*mark*/ true);
        configure_strategy(strategy, 1);
        ASSERT_TRUE(cache_reclaimer_->SubmitMigrationPrepareJob(request_context_, ins_info, strategy, batch));
        ASSERT_TRUE(WaitForAsyncMigrationIdle());

        ASSERT_TRUE(captured_copy_reqs.empty());
        ASSERT_EQ(1u, captured_mark_keys.size());
        ASSERT_EQ(30, captured_mark_keys[0]);
        ASSERT_EQ("cold_01", captured_mark_target);
    }

    // ---- 场景 D：copy + mark 互斥分发，copy 优先；硬准入拒绝的候选回落 mark ----
    {
        captured_copy_reqs.clear();
        captured_copy_req_batches.clear();
        captured_mark_keys.clear();
        captured_mark_target.clear();
        const std::vector<std::int64_t> batch = {20, 21, 22};

        const auto strategy = MakeStrategy("hot_01", "cold_01", /*copy*/ true, /*mark*/ true);
        configure_strategy(strategy, 2);
        ASSERT_TRUE(cache_reclaimer_->SubmitMigrationPrepareJob(request_context_, ins_info, strategy, batch));
        ASSERT_TRUE(WaitForAsyncMigrationIdle());

        ASSERT_EQ(3u, captured_copy_reqs.size());
        ASSERT_FALSE(captured_copy_limits.empty());
        ASSERT_TRUE(captured_copy_limits.back().enabled());
        ASSERT_EQ(ins_info->instance_group_name(), captured_copy_limits.back().instance_group_name);
        ASSERT_EQ(2u, captured_copy_limits.back().max_concurrency);
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OUT_OF_LIMIT}), limited_copy_results);
        ASSERT_EQ(2u, limited_copy_accepted_reqs.size());
        ASSERT_EQ(1u, captured_mark_keys.size());
        ASSERT_EQ(22, captured_mark_keys.front());
        std::vector<std::int64_t> copied_keys;
        for (const auto &req : limited_copy_accepted_reqs) {
            copied_keys.push_back(req.block_key);
            ASSERT_FALSE(VecContains(captured_mark_keys, req.block_key));
        }
        ASSERT_TRUE(VecContains(copied_keys, 20) || VecContains(captured_mark_keys, 20));
        ASSERT_TRUE(VecContains(copied_keys, 21) || VecContains(captured_mark_keys, 21));
        ASSERT_TRUE(VecContains(copied_keys, 22) || VecContains(captured_mark_keys, 22));
        ASSERT_EQ("cold_01", captured_mark_target);
    }

    stub_.reset(ADDR(MetaSearcher, BatchGetLocation));
    stub_.reset(ADDR(MigrationManager, BatchSubmit));
    stub_.reset(ADDR(MigrationManager, MarkForTieredWrite));
}

TEST_F(CacheReclaimerTest, TestReclaimAdmissionExcludesVictimFromSameRoundMigration) {
    stub_.set(ADDR(MigrationManager, SubmitAsyncMigrationPrepare), MigrationManager_SubmitAsyncMigrationPrepare_stub);
    cache_reclaimer_->job_state_flag_ = true;
    captured_async_prepare_keys.clear();
    captured_async_prepare_pending_locations.clear();

    const auto ins_info = InstanceInfoFactory();
    instance_infos = {ins_info};
    auto instance_group = InstanceGroupFactory();
    auto config = std::make_shared<CacheConfig>();
    config->set_reclaim_strategy(instance_group->cache_config()->reclaim_strategy());
    config->reclaim_strategy()->set_instance_reclaim_budget_policy(InstanceReclaimBudgetPolicy::USAGE_PROPORTIONAL);
    config->set_meta_indexer_config(instance_group->cache_config()->meta_indexer_config());
    config->set_migration_copy_max_concurrency(1);
    const auto strategy = MakeStrategy("hot_01", "cold_01", /*copy*/ true, /*mark*/ false);
    config->set_migration_strategies({std::make_shared<MigrationStrategy>(strategy)});
    instance_group->set_cache_config(config);

    QuotaConfig quota_config;
    quota_config.set_capacity(100);
    quota_config.set_storage_type(DataStorageType::DATA_STORAGE_TYPE_NFS);
    InstanceGroupQuota quota;
    quota.set_capacity(100);
    quota.set_quota_config({quota_config});
    instance_group->set_quota(quota);
    EnableAsyncMigration(instance_group, ins_info);

    dummy_meta_indexer->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 90);
    sample_reclaim_keys = {10};
    get_out_properties = {{{PROPERTY_LRU_TIME, "1"}}};
    batch_get_loc_out_maps = {CacheLocationMap{
        {"src_10",
         MakeCacheLocation("src_10",
                           CacheLocationStatus::CLS_SERVING,
                           DataStorageType::DATA_STORAGE_TYPE_NFS,
                           "dummy://hot_01/src_10?size=50")},
    }};
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 1));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 1));

    const auto result = cache_reclaimer_->TryReclaimOnGroup(request_context_, instance_group);

    EXPECT_TRUE(result.water_level_exceeded);
    EXPECT_TRUE(result.made_progress);
    EXPECT_EQ(1, SubmittedDelRequestCount());
    EXPECT_EQ(1, cache_reclaimer_->pending_locations_.count({ins_info->instance_id(), 10, "src_10"}));
    EXPECT_EQ((std::vector<std::int64_t>{10}), captured_async_prepare_keys);
    ASSERT_EQ(1u, captured_async_prepare_pending_locations.size());
    EXPECT_EQ((std::vector<std::string>{"src_10"}), captured_async_prepare_pending_locations.front());

    stub_.reset(ADDR(MigrationManager, SubmitAsyncMigrationPrepare));
}

TEST_F(CacheReclaimerTest, TestFairReclaimStillRunsMigrationBelowReclaimThreshold) {
    stub_.set(ADDR(MigrationManager, SubmitAsyncMigrationPrepare), MigrationManager_SubmitAsyncMigrationPrepare_stub);
    cache_reclaimer_->job_state_flag_ = true;
    captured_async_prepare_keys.clear();
    captured_async_prepare_pending_locations.clear();

    const auto ins_info = InstanceInfoFactory();
    instance_infos = {ins_info};
    auto instance_group = InstanceGroupFactory();
    auto config = std::make_shared<CacheConfig>();
    config->set_reclaim_strategy(instance_group->cache_config()->reclaim_strategy());
    config->reclaim_strategy()->set_instance_reclaim_budget_policy(InstanceReclaimBudgetPolicy::USAGE_PROPORTIONAL);
    config->set_meta_indexer_config(instance_group->cache_config()->meta_indexer_config());
    config->set_migration_copy_max_concurrency(1);
    const auto strategy = MakeStrategy("hot_01", "cold_01", /*copy*/ true, /*mark*/ false);
    config->set_migration_strategies({std::make_shared<MigrationStrategy>(strategy)});
    instance_group->set_cache_config(config);

    QuotaConfig quota_config;
    quota_config.set_capacity(100);
    quota_config.set_storage_type(DataStorageType::DATA_STORAGE_TYPE_NFS);
    InstanceGroupQuota quota;
    quota.set_capacity(100);
    quota.set_quota_config({quota_config});
    instance_group->set_quota(quota);
    EnableAsyncMigration(instance_group, ins_info);

    // 60% is above the migration threshold (50%) but below the
    // reclaim threshold (80%).
    dummy_meta_indexer->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 60);
    sample_reclaim_keys = {10};
    get_out_properties = {{{PROPERTY_LRU_TIME, "1"}}};
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 1));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 1));

    const auto result = cache_reclaimer_->TryReclaimOnGroup(request_context_, instance_group);

    EXPECT_FALSE(result.water_level_exceeded);
    EXPECT_FALSE(result.made_progress);
    EXPECT_EQ(0, SubmittedDelRequestCount());
    EXPECT_EQ((std::vector<std::int64_t>{10}), captured_async_prepare_keys);
    ASSERT_EQ(1u, captured_async_prepare_pending_locations.size());
    EXPECT_TRUE(captured_async_prepare_pending_locations.front().empty());

    stub_.reset(ADDR(MigrationManager, SubmitAsyncMigrationPrepare));
}

TEST_F(CacheReclaimerTest, TestAsyncMigrationPendingSnapshotRemainsBlockScoped) {
    stub_.set(ADDR(MetaSearcher, BatchGetLocation), MigrateTest_BatchGetLocation_stub);
    stub_.set(ADDR(MigrationManager, BatchSubmit), MigrationManager_BatchSubmit_stub);
    cache_reclaimer_->job_state_flag_ = true;

    const auto ins_info = InstanceInfoFactory();
    const auto strategy = MakeStrategy("hot_01", "cold_01", /*copy*/ true, /*mark*/ false);
    auto instance_group = InstanceGroupFactory();
    auto config = std::make_shared<CacheConfig>();
    config->set_reclaim_strategy(instance_group->cache_config()->reclaim_strategy());
    config->set_meta_indexer_config(instance_group->cache_config()->meta_indexer_config());
    config->set_migration_copy_max_concurrency(3);
    config->set_migration_strategies({std::make_shared<MigrationStrategy>(strategy)});
    instance_group->set_cache_config(config);
    EnableAsyncMigration(instance_group, ins_info);

    // block 60 and 61 deliberately reuse the same location id. Only block 60 is pending,
    // so flattening pending ids across blocks would incorrectly remove block 61's source.
    cache_reclaimer_->pending_locations_.insert({ins_info->instance_id(), 60, "shared_src"});
    // A pending target must also be removed from the fresh snapshot so block 62 can be copied again.
    cache_reclaimer_->pending_locations_.insert({ins_info->instance_id(), 62, "dst_62"});

    captured_copy_reqs.clear();
    ASSERT_TRUE(cache_reclaimer_->SubmitMigrationPrepareJob(request_context_, ins_info, strategy, {60, 61, 62}));
    ASSERT_TRUE(WaitForAsyncMigrationIdle());

    ASSERT_EQ(2u, captured_copy_reqs.size());
    EXPECT_EQ(61, captured_copy_reqs[0].block_key);
    EXPECT_EQ(62, captured_copy_reqs[1].block_key);

    stub_.reset(ADDR(MetaSearcher, BatchGetLocation));
    stub_.reset(ADDR(MigrationManager, BatchSubmit));
}

TEST_F(CacheReclaimerTest, TestAsyncMigrationPrepareCoalescesAndRevalidatesStrategy) {
    const auto ins_info = InstanceInfoFactory();
    const auto strategy = MakeStrategy("hot_01", "cold_01", /*copy*/ true, /*mark*/ false);
    auto instance_group = InstanceGroupFactory();
    auto config = std::make_shared<CacheConfig>();
    config->set_reclaim_strategy(instance_group->cache_config()->reclaim_strategy());
    config->set_meta_indexer_config(instance_group->cache_config()->meta_indexer_config());
    config->set_migration_copy_max_concurrency(2);
    config->set_migration_strategies({std::make_shared<MigrationStrategy>(strategy)});
    instance_group->set_cache_config(config);
    EnableAsyncMigration(instance_group, ins_info);

    std::mutex mutex;
    std::condition_variable cv;
    bool blocker_started = false;
    bool release_blocker = false;
    ASSERT_TRUE(spe_->SubmitTask([&]() {
        std::unique_lock<std::mutex> lock(mutex);
        blocker_started = true;
        cv.notify_all();
        cv.wait(lock, [&]() { return release_blocker; });
    }));
    bool started = false;
    {
        std::unique_lock<std::mutex> lock(mutex);
        started = cv.wait_for(lock, std::chrono::seconds(3), [&]() { return blocker_started; });
    }

    MigrationManager::AsyncMigrationPrepareJob job;
    job.trace_id = request_context_->trace_id();
    job.instance_group_name = instance_group->name();
    job.instance_id = ins_info->instance_id();
    job.source_storage_name = strategy.source_storage_name();
    job.target_storage_name = strategy.target_storage_name();
    job.block_keys = {10};
    job.pending_location_ids_by_block = {{}};
    const bool first_accepted = mm_->SubmitAsyncMigrationPrepare(job);
    const bool duplicate_accepted = mm_->SubmitAsyncMigrationPrepare(job);
    const auto pending_for_group = mm_->PendingAsyncMigrationPrepareCountForGroup(instance_group->name());

    // Job 只保存 route identity；排队期间 route 被删除后，worker 必须使用最新配置并放弃分发。
    config->set_migration_strategies({});
    {
        std::lock_guard<std::mutex> lock(mutex);
        release_blocker = true;
    }
    cv.notify_all();
    const bool became_idle = WaitForAsyncMigrationIdle();

    EXPECT_TRUE(started);
    EXPECT_TRUE(first_accepted);
    EXPECT_FALSE(duplicate_accepted);
    EXPECT_EQ(1u, pending_for_group);
    EXPECT_TRUE(became_idle);
    EXPECT_TRUE(captured_copy_reqs.empty());
}

TEST_F(CacheReclaimerTest, TestAsyncMigrationPrepareRejectsAmbiguousRoute) {
    stub_.set(ADDR(MetaSearcher, BatchGetLocation), MigrateTest_BatchGetLocation_stub);
    stub_.set(ADDR(MigrationManager, BatchSubmit), MigrationManager_BatchSubmit_stub);
    stub_.set(ADDR(MigrationManager, MarkForTieredWrite), MigrationManager_MarkForTieredWrite_stub);

    const auto ins_info = InstanceInfoFactory();
    const auto copy_strategy = MakeStrategy("hot_01", "cold_01", /*copy*/ true, /*mark*/ false);
    auto mark_strategy = MakeStrategy("hot_01", "cold_01", /*copy*/ false, /*mark*/ true);
    mark_strategy.set_trigger_threshold(0.7);

    auto instance_group = InstanceGroupFactory();
    auto config = std::make_shared<CacheConfig>();
    config->set_reclaim_strategy(instance_group->cache_config()->reclaim_strategy());
    config->set_meta_indexer_config(instance_group->cache_config()->meta_indexer_config());
    config->set_migration_copy_max_concurrency(1);
    // Direct mutation deliberately bypasses config validation to cover recovered legacy data.
    config->set_migration_strategies(
        {std::make_shared<MigrationStrategy>(copy_strategy), std::make_shared<MigrationStrategy>(mark_strategy)});
    instance_group->set_cache_config(config);
    EnableAsyncMigration(instance_group, ins_info);

    MigrationManager::AsyncMigrationPrepareJob job;
    job.trace_id = request_context_->trace_id();
    job.instance_group_name = instance_group->name();
    job.instance_id = ins_info->instance_id();
    job.source_storage_name = mark_strategy.source_storage_name();
    job.target_storage_name = mark_strategy.target_storage_name();
    job.block_keys = {10};
    job.pending_location_ids_by_block = {{}};

    captured_copy_reqs.clear();
    captured_mark_keys.clear();
    ASSERT_TRUE(mm_->SubmitAsyncMigrationPrepare(std::move(job)));
    ASSERT_TRUE(WaitForAsyncMigrationIdle());
    EXPECT_TRUE(captured_copy_reqs.empty());
    EXPECT_TRUE(captured_mark_keys.empty());

    stub_.reset(ADDR(MetaSearcher, BatchGetLocation));
    stub_.reset(ADDR(MigrationManager, BatchSubmit));
    stub_.reset(ADDR(MigrationManager, MarkForTieredWrite));
}

TEST_F(CacheReclaimerTest, TestMigrationManagerStopWaitsForRunningAsyncPrepare) {
    const auto ins_info = InstanceInfoFactory();
    const auto strategy = MakeStrategy("hot_01", "cold_01", /*copy*/ true, /*mark*/ false);
    auto instance_group = InstanceGroupFactory();
    auto config = std::make_shared<CacheConfig>();
    config->set_reclaim_strategy(instance_group->cache_config()->reclaim_strategy());
    config->set_meta_indexer_config(instance_group->cache_config()->meta_indexer_config());
    config->set_migration_copy_max_concurrency(1);
    config->set_migration_strategies({std::make_shared<MigrationStrategy>(strategy)});
    instance_group->set_cache_config(config);
    EnableAsyncMigration(instance_group, ins_info);

    {
        std::lock_guard<std::mutex> lock(async_prepare_read_mutex);
        async_prepare_read_started = false;
        release_async_prepare_read = false;
    }
    stub_.set(ADDR(MetaSearcher, BatchGetLocation), BlockingMigrateTest_BatchGetLocation_stub);

    MigrationManager::AsyncMigrationPrepareJob job;
    job.trace_id = request_context_->trace_id();
    job.instance_group_name = instance_group->name();
    job.instance_id = ins_info->instance_id();
    job.source_storage_name = strategy.source_storage_name();
    job.target_storage_name = strategy.target_storage_name();
    job.block_keys = {10};
    job.pending_location_ids_by_block = {{}};
    const bool accepted = mm_->SubmitAsyncMigrationPrepare(std::move(job));

    bool read_started = false;
    {
        std::unique_lock<std::mutex> lock(async_prepare_read_mutex);
        read_started =
            async_prepare_read_cv.wait_for(lock, std::chrono::seconds(3), []() { return async_prepare_read_started; });
    }

    std::future<void> stop_future;
    bool stop_waited_for_prepare = false;
    if (read_started) {
        stop_future = std::async(std::launch::async, [this]() { mm_->Stop(); });
        stop_waited_for_prepare = stop_future.wait_for(std::chrono::milliseconds(100)) == std::future_status::timeout;
    }

    // Always release the injected I/O wait before making fatal assertions or leaving the test.
    {
        std::lock_guard<std::mutex> lock(async_prepare_read_mutex);
        release_async_prepare_read = true;
    }
    async_prepare_read_cv.notify_all();

    bool stop_completed = false;
    if (stop_future.valid()) {
        stop_completed = stop_future.wait_for(std::chrono::seconds(3)) == std::future_status::ready;
    }

    EXPECT_TRUE(accepted);
    EXPECT_TRUE(read_started);
    EXPECT_TRUE(stop_waited_for_prepare);
    EXPECT_TRUE(stop_completed);
}

TEST_F(CacheReclaimerTest, TestQueuedAsyncMigrationFromPreviousGenerationIsDiscarded) {
    stub_.set(ADDR(MetaSearcher, BatchGetLocation), MigrateTest_BatchGetLocation_stub);
    stub_.set(ADDR(MigrationManager, BatchSubmit), MigrationManager_BatchSubmit_stub);

    const auto ins_info = InstanceInfoFactory();
    const auto strategy = MakeStrategy("hot_01", "cold_01", /*copy*/ true, /*mark*/ false);
    auto instance_group = InstanceGroupFactory();
    auto config = std::make_shared<CacheConfig>();
    config->set_reclaim_strategy(instance_group->cache_config()->reclaim_strategy());
    config->set_meta_indexer_config(instance_group->cache_config()->meta_indexer_config());
    config->set_migration_copy_max_concurrency(1);
    config->set_migration_strategies({std::make_shared<MigrationStrategy>(strategy)});
    instance_group->set_cache_config(config);
    EnableAsyncMigration(instance_group, ins_info);

    std::mutex mutex;
    std::condition_variable cv;
    bool blocker_started = false;
    bool release_blocker = false;
    ASSERT_TRUE(spe_->SubmitTask([&]() {
        std::unique_lock<std::mutex> lock(mutex);
        blocker_started = true;
        cv.notify_all();
        cv.wait(lock, [&]() { return release_blocker; });
    }));
    bool started = false;
    {
        std::unique_lock<std::mutex> lock(mutex);
        started = cv.wait_for(lock, std::chrono::seconds(3), [&]() { return blocker_started; });
    }

    MigrationManager::AsyncMigrationPrepareJob job;
    job.trace_id = request_context_->trace_id();
    job.instance_group_name = instance_group->name();
    job.instance_id = ins_info->instance_id();
    job.source_storage_name = strategy.source_storage_name();
    job.target_storage_name = strategy.target_storage_name();
    job.block_keys = {10};
    job.pending_location_ids_by_block = {{}};

    const bool old_job_accepted = mm_->SubmitAsyncMigrationPrepare(job);
    mm_->Stop();
    const bool post_stop_accepted = mm_->SubmitAsyncMigrationPrepare(job);
    mm_->Start();
    const bool new_job_accepted = mm_->SubmitAsyncMigrationPrepare(job);

    {
        std::lock_guard<std::mutex> lock(mutex);
        release_blocker = true;
    }
    cv.notify_all();
    const bool became_idle = WaitForAsyncMigrationIdle();

    EXPECT_TRUE(started);
    EXPECT_TRUE(old_job_accepted);
    EXPECT_FALSE(post_stop_accepted);
    EXPECT_TRUE(new_job_accepted);
    EXPECT_TRUE(became_idle);
    ASSERT_EQ(1u, captured_copy_req_batches.size())
        << "only the job submitted in the current manager generation may dispatch";
    ASSERT_EQ(1u, captured_copy_req_batches[0].size());
    EXPECT_EQ(10, captured_copy_req_batches[0][0].block_key);

    stub_.reset(ADDR(MetaSearcher, BatchGetLocation));
    stub_.reset(ADDR(MigrationManager, BatchSubmit));
}

TEST_F(CacheReclaimerTest, TestExecutorStopCancelsQueuedAsyncMigrationPrepare) {
    const auto ins_info = InstanceInfoFactory();
    const auto strategy = MakeStrategy("hot_01", "cold_01", /*copy*/ true, /*mark*/ false);
    auto instance_group = InstanceGroupFactory();
    auto config = std::make_shared<CacheConfig>();
    config->set_reclaim_strategy(instance_group->cache_config()->reclaim_strategy());
    config->set_meta_indexer_config(instance_group->cache_config()->meta_indexer_config());
    config->set_migration_copy_max_concurrency(1);
    config->set_migration_strategies({std::make_shared<MigrationStrategy>(strategy)});
    instance_group->set_cache_config(config);
    EnableAsyncMigration(instance_group, ins_info);

    std::mutex mutex;
    std::condition_variable cv;
    bool blocker_started = false;
    bool release_blocker = false;
    ASSERT_TRUE(spe_->SubmitTask([&]() {
        std::unique_lock<std::mutex> lock(mutex);
        blocker_started = true;
        cv.notify_all();
        cv.wait(lock, [&]() { return release_blocker; });
    }));
    bool started = false;
    {
        std::unique_lock<std::mutex> lock(mutex);
        started = cv.wait_for(lock, std::chrono::seconds(3), [&]() { return blocker_started; });
    }

    MigrationManager::AsyncMigrationPrepareJob job;
    job.trace_id = request_context_->trace_id();
    job.instance_group_name = instance_group->name();
    job.instance_id = ins_info->instance_id();
    job.source_storage_name = strategy.source_storage_name();
    job.target_storage_name = strategy.target_storage_name();
    job.block_keys = {10};
    job.pending_location_ids_by_block = {{}};
    const bool accepted = mm_->SubmitAsyncMigrationPrepare(std::move(job));

    auto stop_future = std::async(std::launch::async, [this]() { spe_->Stop(); });
    const bool pending_released = WaitForAsyncMigrationIdle();
    {
        std::lock_guard<std::mutex> lock(mutex);
        release_blocker = true;
    }
    cv.notify_all();
    const bool stop_completed = stop_future.wait_for(std::chrono::seconds(3)) == std::future_status::ready;

    EXPECT_TRUE(started);
    EXPECT_TRUE(accepted);
    EXPECT_TRUE(pending_released);
    EXPECT_TRUE(stop_completed);
    EXPECT_TRUE(captured_copy_reqs.empty());
}

TEST_F(CacheReclaimerTest, TestPendingLocationSnapshotIsScopedByInstanceAndBlock) {
    cache_reclaimer_->pending_locations_.insert({"instance_a", 9, "before"});
    cache_reclaimer_->pending_locations_.insert({"instance_a", 10, "location_b"});
    cache_reclaimer_->pending_locations_.insert({"instance_a", 10, "location_a"});
    cache_reclaimer_->pending_locations_.insert({"instance_a", 11, "location_c"});
    cache_reclaimer_->pending_locations_.insert({"instance_b", 10, "other_instance"});

    const auto snapshot = cache_reclaimer_->SnapshotPendingLocations("instance_a", {10, 12, 11});

    ASSERT_EQ(3u, snapshot.size());
    EXPECT_EQ((std::vector<std::string>{"location_a", "location_b"}), snapshot[0]);
    EXPECT_TRUE(snapshot[1].empty());
    EXPECT_EQ((std::vector<std::string>{"location_c"}), snapshot[2]);
}

TEST_F(CacheReclaimerTest, TestTryMigrateOnGroupAccountsForPendingPrepareAcrossTicks) {
    stub_.set(ADDR(MetaSearcher, BatchGetLocation), MigrateTest_BatchGetLocation_stub);
    stub_.set(ADDR(MigrationManager, BatchSubmit), MigrationManager_BatchSubmit_stub);
    cache_reclaimer_->job_state_flag_ = true;
    rm_->data_storage_manager_ = dsm_;

    auto instance_group = InstanceGroupFactory();
    QuotaConfig quota_config;
    quota_config.set_capacity(1000);
    quota_config.set_storage_type(DataStorageType::DATA_STORAGE_TYPE_NFS);
    InstanceGroupQuota quota;
    quota.set_capacity(1000);
    quota.set_quota_config({quota_config});
    instance_group->set_quota(quota);

    const auto strategy = MakeStrategy("hot_01", "cold_01", /*copy*/ true, /*mark*/ false);
    auto config = std::make_shared<CacheConfig>();
    config->set_reclaim_strategy(instance_group->cache_config()->reclaim_strategy());
    config->set_meta_indexer_config(instance_group->cache_config()->meta_indexer_config());
    config->set_migration_copy_max_concurrency(2);
    config->set_migration_strategies({std::make_shared<MigrationStrategy>(strategy)});
    instance_group->set_cache_config(config);

    auto make_instance = [&](const std::string &id) {
        auto info = InstanceInfoFactory();
        info->set_instance_id(id);
        info->set_instance_group_name(instance_group->name());
        EnableAsyncMigration(instance_group, info);
        return info;
    };
    const auto first_instance = make_instance("pending_tick_first");
    const auto second_instance = make_instance("pending_tick_second");
    const auto third_instance = make_instance("pending_tick_third");

    dummy_meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 800);
    sample_reclaim_keys = {10};
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 1));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 1));

    std::mutex mutex;
    std::condition_variable cv;
    bool blocker_started = false;
    bool release_blocker = false;
    ASSERT_TRUE(spe_->SubmitTask([&]() {
        std::unique_lock<std::mutex> lock(mutex);
        blocker_started = true;
        cv.notify_all();
        cv.wait(lock, [&]() { return release_blocker; });
    }));
    bool started = false;
    {
        std::unique_lock<std::mutex> lock(mutex);
        started = cv.wait_for(lock, std::chrono::seconds(3), [&]() { return blocker_started; });
    }

    cache_reclaimer_->TryMigrateOnGroup(request_context_, instance_group, instance_group->quota(), {first_instance});
    const auto pending_after_first_tick = mm_->PendingAsyncMigrationPrepareCountForGroup(instance_group->name());

    sample_reclaim_call_counter = 0;
    cache_reclaimer_->TryMigrateOnGroup(
        request_context_, instance_group, instance_group->quota(), {second_instance, third_instance});
    const auto pending_after_second_tick = mm_->PendingAsyncMigrationPrepareCountForGroup(instance_group->name());
    const auto sampled_on_second_tick = sample_reclaim_call_counter;

    sample_reclaim_call_counter = 0;
    cache_reclaimer_->TryMigrateOnGroup(request_context_, instance_group, instance_group->quota(), {third_instance});
    const auto pending_after_full_tick = mm_->PendingAsyncMigrationPrepareCountForGroup(instance_group->name());
    const auto sampled_when_full = sample_reclaim_call_counter;

    {
        std::lock_guard<std::mutex> lock(mutex);
        release_blocker = true;
    }
    cv.notify_all();
    const bool became_idle = WaitForAsyncMigrationIdle();

    EXPECT_TRUE(started);
    EXPECT_EQ(1u, pending_after_first_tick);
    EXPECT_EQ(2u, pending_after_second_tick);
    EXPECT_EQ(1, sampled_on_second_tick) << "only one remaining copy slot may enqueue one instance prepare job";
    EXPECT_EQ(2u, pending_after_full_tick);
    EXPECT_EQ(0, sampled_when_full) << "a full pending budget must prune before candidate sampling";
    EXPECT_TRUE(became_idle);

    stub_.reset(ADDR(MetaSearcher, BatchGetLocation));
    stub_.reset(ADDR(MigrationManager, BatchSubmit));
}

TEST_F(CacheReclaimerTest, TestTryMigrateOnGroupReusesSampledBatchAcrossStrategies) {
    stub_.set(ADDR(MetaSearcher, BatchGetLocation), MigrateTest_BatchGetLocation_stub);
    stub_.set(ADDR(MigrationManager, BatchSubmit), MigrationManager_BatchSubmit_stub);

    cache_reclaimer_->job_state_flag_ = true;
    rm_->data_storage_manager_ = dsm_;

    auto register_nfs_storage = [this](const std::string &name) {
        auto spec = std::make_shared<NfsStorageSpec>();
        spec->set_root_path(GetPrivateTestRuntimeDataPath() + name + "/");
        spec->set_key_count_per_file(1);
        StorageConfig storage_config(DataStorageType::DATA_STORAGE_TYPE_NFS, name, spec);
        ASSERT_EQ(ErrorCode::EC_OK, dsm_->RegisterStorage(request_context_.get(), name, storage_config));
    };
    register_nfs_storage("hot_01");
    register_nfs_storage("hot_02");

    auto ins_group = InstanceGroupFactory();
    {
        QuotaConfig quota_config;
        quota_config.set_capacity(1000);
        quota_config.set_storage_type(DataStorageType::DATA_STORAGE_TYPE_NFS);
        InstanceGroupQuota quota;
        quota.set_capacity(1000);
        quota.set_quota_config({quota_config});
        ins_group->set_quota(quota);

        auto cfg = std::make_shared<CacheConfig>();
        cfg->set_reclaim_strategy(ins_group->cache_config()->reclaim_strategy());
        cfg->set_meta_indexer_config(ins_group->cache_config()->meta_indexer_config());
        cfg->set_migration_copy_max_concurrency(2);
        cfg->set_migration_strategies({
            std::make_shared<MigrationStrategy>(MakeStrategy("hot_01", "cold_01", /*copy*/ true, /*mark*/ false)),
            std::make_shared<MigrationStrategy>(MakeStrategy("hot_02", "cold_02", /*copy*/ true, /*mark*/ false)),
        });
        ins_group->set_cache_config(cfg);
        rm_->instance_group_configs_[ins_group->name()] = ins_group;
    }
    const auto ins_info = InstanceInfoFactory();
    EnableAsyncMigration(ins_group, ins_info);

    dummy_meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 800);
    key_count = 2;
    max_key_count = 16;
    sample_reclaim_keys = {10, 40};
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 2));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 2));

    captured_copy_reqs.clear();
    captured_copy_req_batches.clear();
    captured_copy_limits.clear();
    cache_reclaimer_->TryMigrateOnGroup(request_context_, ins_group, ins_group->quota(), {ins_info});
    ASSERT_TRUE(WaitForAsyncMigrationIdle());

    ASSERT_EQ(1, sample_reclaim_call_counter);
    ASSERT_EQ(2, batch_get_loc_call_counter); // 每条 route 在 worker 中 fresh read；采样批次只构建一次
    ASSERT_EQ(2u, captured_copy_req_batches.size());
    ASSERT_EQ(1u, captured_copy_req_batches[0].size());
    ASSERT_EQ(10, captured_copy_req_batches[0][0].block_key);
    ASSERT_EQ("hot_01", captured_copy_req_batches[0][0].src_storage_name);
    ASSERT_EQ(1u, captured_copy_req_batches[1].size());
    ASSERT_EQ(40, captured_copy_req_batches[1][0].block_key);
    ASSERT_EQ("hot_02", captured_copy_req_batches[1][0].src_storage_name);
    ASSERT_EQ(2u, captured_copy_limits.size());
    for (const auto &limit : captured_copy_limits) {
        ASSERT_EQ(ins_group->name(), limit.instance_group_name);
        ASSERT_EQ(2u, limit.max_concurrency);
    }

    stub_.reset(ADDR(MetaSearcher, BatchGetLocation));
    stub_.reset(ADDR(MigrationManager, BatchSubmit));
}

// 水位低于 trigger_threshold 时 TryMigrateOnGroup 不下发任何 copy/mark。
TEST_F(CacheReclaimerTest, TestTryMigrateOnGroupSkipsBelowThreshold) {
    stub_.set(ADDR(MetaSearcher, BatchGetLocation), MigrateTest_BatchGetLocation_stub);
    stub_.set(ADDR(MigrationManager, BatchSubmit), MigrationManager_BatchSubmit_stub);
    stub_.set(ADDR(MigrationManager, MarkForTieredWrite), MigrationManager_MarkForTieredWrite_stub);

    cache_reclaimer_->job_state_flag_ = true;
    rm_->data_storage_manager_ = dsm_;

    auto spec = std::make_shared<NfsStorageSpec>();
    spec->set_root_path(GetPrivateTestRuntimeDataPath() + "hot_01/");
    spec->set_key_count_per_file(1);
    StorageConfig storage_config(DataStorageType::DATA_STORAGE_TYPE_NFS, "hot_01", spec);
    ASSERT_EQ(ErrorCode::EC_OK, dsm_->RegisterStorage(request_context_.get(), "hot_01", storage_config));

    auto ins_group = InstanceGroupFactory();
    {
        QuotaConfig quota_config;
        quota_config.set_capacity(1000);
        quota_config.set_storage_type(DataStorageType::DATA_STORAGE_TYPE_NFS);
        InstanceGroupQuota quota;
        quota.set_capacity(1000);
        quota.set_quota_config({quota_config});
        ins_group->set_quota(quota);

        auto cfg = std::make_shared<CacheConfig>();
        cfg->set_reclaim_strategy(ins_group->cache_config()->reclaim_strategy());
        cfg->set_meta_indexer_config(ins_group->cache_config()->meta_indexer_config());
        cfg->set_migration_strategies({
            std::make_shared<MigrationStrategy>(MakeStrategy("hot_01", "cold_01", /*copy*/ true, /*mark*/ true)),
        });
        ins_group->set_cache_config(cfg);
    }

    // 用量 200 / 容量 1000 = 0.2 < threshold 0.5 -> 水位门控早返回。
    dummy_meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 200);
    sample_reclaim_keys = {10};
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 1));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 1));

    captured_copy_reqs.clear();
    captured_copy_req_batches.clear();
    captured_mark_keys.clear();
    cache_reclaimer_->TryMigrateOnGroup(request_context_, ins_group, ins_group->quota(), {InstanceInfoFactory()});

    ASSERT_TRUE(captured_copy_reqs.empty());
    ASSERT_TRUE(captured_copy_req_batches.empty());
    ASSERT_TRUE(captured_mark_keys.empty());
    ASSERT_EQ(0, sample_reclaim_call_counter); // 未触发采样
    ASSERT_EQ(0, batch_get_loc_call_counter);

    stub_.reset(ADDR(MetaSearcher, BatchGetLocation));
    stub_.reset(ADDR(MigrationManager, BatchSubmit));
    stub_.reset(ADDR(MigrationManager, MarkForTieredWrite));
}

// quota 中不含源 storage 对应 type 时（capacity<=0），TryMigrateOnGroup 跳过该 strategy。
TEST_F(CacheReclaimerTest, TestTryMigrateOnGroupSkipsWhenNoCapacity) {
    stub_.set(ADDR(MetaSearcher, BatchGetLocation), MigrateTest_BatchGetLocation_stub);
    stub_.set(ADDR(MigrationManager, BatchSubmit), MigrationManager_BatchSubmit_stub);
    stub_.set(ADDR(MigrationManager, MarkForTieredWrite), MigrationManager_MarkForTieredWrite_stub);

    cache_reclaimer_->job_state_flag_ = true;
    rm_->data_storage_manager_ = dsm_;

    auto spec = std::make_shared<NfsStorageSpec>();
    spec->set_root_path(GetPrivateTestRuntimeDataPath() + "hot_01/");
    spec->set_key_count_per_file(1);
    StorageConfig storage_config(DataStorageType::DATA_STORAGE_TYPE_NFS, "hot_01", spec);
    ASSERT_EQ(ErrorCode::EC_OK, dsm_->RegisterStorage(request_context_.get(), "hot_01", storage_config));

    auto ins_group = InstanceGroupFactory();
    {
        // quota 不为 NFS 类型设置 capacity -> capacity=0 -> 早返回。
        InstanceGroupQuota quota;
        quota.set_capacity(0);
        quota.set_quota_config({});
        ins_group->set_quota(quota);

        auto cfg = std::make_shared<CacheConfig>();
        cfg->set_reclaim_strategy(ins_group->cache_config()->reclaim_strategy());
        cfg->set_meta_indexer_config(ins_group->cache_config()->meta_indexer_config());
        cfg->set_migration_strategies({
            std::make_shared<MigrationStrategy>(MakeStrategy("hot_01", "cold_01", /*copy*/ true, /*mark*/ true)),
        });
        ins_group->set_cache_config(cfg);
    }

    dummy_meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 800);
    sample_reclaim_keys = {10};
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 1));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 1));

    captured_copy_reqs.clear();
    captured_copy_req_batches.clear();
    captured_mark_keys.clear();
    cache_reclaimer_->TryMigrateOnGroup(request_context_, ins_group, ins_group->quota(), {InstanceInfoFactory()});

    ASSERT_TRUE(captured_copy_reqs.empty());
    ASSERT_TRUE(captured_copy_req_batches.empty());
    ASSERT_TRUE(captured_mark_keys.empty());
    ASSERT_EQ(0, sample_reclaim_call_counter);
    ASSERT_EQ(0, batch_get_loc_call_counter);

    stub_.reset(ADDR(MetaSearcher, BatchGetLocation));
    stub_.reset(ADDR(MigrationManager, BatchSubmit));
    stub_.reset(ADDR(MigrationManager, MarkForTieredWrite));
}

// VCNS_HF3FS 在水位/用量统计上归并到 HF3FS；迁移策略查 source type quota 时也应一致归并。
TEST_F(CacheReclaimerTest, TestTryMigrateOnGroupNormalizesVcnsSourceTypeForQuota) {
    stub_.set(ADDR(MetaSearcher, BatchGetLocation), MigrateTest_BatchGetLocation_stub);
    stub_.set(ADDR(MigrationManager, BatchSubmit), MigrationManager_BatchSubmit_stub);

    cache_reclaimer_->job_state_flag_ = true;
    rm_->data_storage_manager_ = dsm_;

    dsm_->storage_map_["hot_vcns"] =
        std::make_shared<TypedTestBackend>(mr_, DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS);

    auto ins_group = InstanceGroupFactory();
    {
        QuotaConfig quota_config;
        quota_config.set_capacity(1000);
        quota_config.set_storage_type(DataStorageType::DATA_STORAGE_TYPE_HF3FS);
        InstanceGroupQuota quota;
        quota.set_capacity(1000);
        quota.set_quota_config({quota_config});
        ins_group->set_quota(quota);

        auto cfg = std::make_shared<CacheConfig>();
        cfg->set_reclaim_strategy(ins_group->cache_config()->reclaim_strategy());
        cfg->set_meta_indexer_config(ins_group->cache_config()->meta_indexer_config());
        cfg->set_migration_strategies({
            std::make_shared<MigrationStrategy>(MakeStrategy("hot_vcns", "cold_01", /*copy*/ true, /*mark*/ false)),
        });
        ins_group->set_cache_config(cfg);
    }
    const auto ins_info = InstanceInfoFactory();
    EnableAsyncMigration(ins_group, ins_info);

    dummy_meta_indexer->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS, 800);
    sample_reclaim_keys = {50};
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetSamplingSize(request_context_.get(), 1));
    ASSERT_EQ(ErrorCode::EC_OK, cache_reclaimer_->SetBatchingSize(request_context_.get(), 1));

    captured_copy_reqs.clear();
    captured_copy_req_batches.clear();
    cache_reclaimer_->TryMigrateOnGroup(request_context_, ins_group, ins_group->quota(), {ins_info});
    ASSERT_TRUE(WaitForAsyncMigrationIdle());

    ASSERT_EQ(1, sample_reclaim_call_counter);
    ASSERT_EQ(1, batch_get_loc_call_counter);
    ASSERT_EQ(1u, captured_copy_reqs.size());
    ASSERT_EQ(50, captured_copy_reqs[0].block_key);
    ASSERT_EQ("hot_vcns", captured_copy_reqs[0].src_storage_name);

    stub_.reset(ADDR(MetaSearcher, BatchGetLocation));
    stub_.reset(ADDR(MigrationManager, BatchSubmit));
}

// BOTH 方法下 copy 提交部分失败时，失败的 block 应回落到 mark（与 Admin BOTH 对齐）。
// 用一个让第 2 个 copy request 失败的 stub 验证回落行为。
namespace {
std::vector<ErrorCode> BatchSubmit_PartialFail_stub(void * /*obj*/,
                                                    const std::string &trace_id,
                                                    std::vector<MigrationManager::MigrationRequest> requests,
                                                    MigrationManager::CopyConcurrencyLimit /*copy_limit*/,
                                                    bool /*lifecycle_lock_held*/) {
    captured_copy_trace = trace_id;
    captured_copy_reqs = requests;
    captured_copy_req_batches.emplace_back(requests);
    std::vector<ErrorCode> results(requests.size(), ErrorCode::EC_OK);
    // 让第 2 个(index 1)失败
    if (results.size() > 1) {
        results[1] = ErrorCode::EC_ERROR;
    }
    return results;
}
} // namespace

TEST_F(CacheReclaimerTest, TestAsyncMigrationCopyFailureFallsBackToMark) {
    cache_reclaimer_->job_state_flag_ = true;
    const auto ins_info = InstanceInfoFactory();
    captured_copy_reqs.clear();
    captured_copy_req_batches.clear();
    captured_mark_keys.clear();
    captured_mark_target.clear();

    stub_.set(ADDR(MetaSearcher, BatchGetLocation), MigrateTest_BatchGetLocation_stub);
    // 用部分失败的 BatchSubmit stub
    stub_.set(ADDR(MigrationManager, BatchSubmit), BatchSubmit_PartialFail_stub);
    stub_.set(ADDR(MigrationManager, MarkForTieredWrite), MigrationManager_MarkForTieredWrite_stub);

    // batch = {20, 21, 22}：全部合格，group copy slots 足够。
    const std::vector<std::int64_t> batch = {20, 21, 22};
    const auto strategy = MakeStrategy("hot_01", "cold_01", /*copy*/ true, /*mark*/ true);
    auto instance_group = InstanceGroupFactory();
    auto config = std::make_shared<CacheConfig>();
    config->set_reclaim_strategy(instance_group->cache_config()->reclaim_strategy());
    config->set_meta_indexer_config(instance_group->cache_config()->meta_indexer_config());
    config->set_migration_copy_max_concurrency(5);
    config->set_migration_strategies({std::make_shared<MigrationStrategy>(strategy)});
    instance_group->set_cache_config(config);
    EnableAsyncMigration(instance_group, ins_info);

    ASSERT_TRUE(cache_reclaimer_->SubmitMigrationPrepareJob(request_context_, ins_info, strategy, batch));
    ASSERT_TRUE(WaitForAsyncMigrationIdle());

    // 3 个都进 copy；BatchSubmit 返回 [OK, ERROR, OK]
    ASSERT_EQ(3u, captured_copy_reqs.size());
    // 失败的 index 1 (block_key=21) 应回落到 mark
    ASSERT_EQ(1u, captured_mark_keys.size());
    ASSERT_EQ(21, captured_mark_keys[0]);
    ASSERT_EQ("cold_01", captured_mark_target);

    stub_.reset(ADDR(MetaSearcher, BatchGetLocation));
    stub_.reset(ADDR(MigrationManager, BatchSubmit));
    stub_.reset(ADDR(MigrationManager, MarkForTieredWrite));
}

// multi-cold union：多个 cold SERVING location 联合覆盖 hot 的多 specs 时允许删除 hot。
TEST_F(CacheReclaimerTest, TestFilterLocIDMultiColdUnionCoversHot) {
    auto ig = InstanceGroupFactory();
    {
        auto cfg = std::make_shared<CacheConfig>();
        auto strategy = std::make_shared<MigrationStrategy>();
        strategy->set_source_storage_name("hot_01");
        strategy->set_target_storage_name("cold_01");
        cfg->set_migration_strategies({strategy});
        ig->set_cache_config(cfg);
    }
    g_cold_ig = ig;
    stub_.set(ADDR(RegistryManager, GetInstanceGroup), RegistryManager_GetInstanceGroup_cold_stub);
    const auto ins_info = InstanceInfoFactory();

    auto hot_loc = std::make_shared<CacheLocation>("hot_full",
                                                   CacheLocationStatus::CLS_SERVING,
                                                   DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                                   2,
                                                   std::vector<LocationSpec>{
                                                       LocationSpec("TP0", "dummy://hot_01/hot_full/tp0"),
                                                       LocationSpec("TP1", "dummy://hot_01/hot_full/tp1"),
                                                   });
    auto cold_a =
        std::make_shared<CacheLocation>("cold_a",
                                        CacheLocationStatus::CLS_SERVING,
                                        DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                        1,
                                        std::vector<LocationSpec>{LocationSpec("TP0", "dummy://cold_01/cold_a/tp0")});
    auto cold_b =
        std::make_shared<CacheLocation>("cold_b",
                                        CacheLocationStatus::CLS_SERVING,
                                        DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                        1,
                                        std::vector<LocationSpec>{LocationSpec("TP1", "dummy://cold_01/cold_b/tp1")});

    CacheLocationMap loc_map;
    loc_map.emplace("hot_full", hot_loc);
    loc_map.emplace("cold_a", cold_a);
    loc_map.emplace("cold_b", cold_b);
    batch_get_loc_out_maps = {std::move(loc_map)};
    batch_get_loc_result = ErrorCode::EC_OK;

    CacheReclaimer::WaterLevelExceed wl;
    wl.SetGroupBytesWaterLevelExceed(true);

    std::vector<std::vector<std::string>> out;
    CacheReclaimer::AgeStats age_stats;
    ASSERT_TRUE(FilterLocations(ins_info, {0}, wl, out, age_stats));
    ASSERT_EQ(1u, out.size());
    ASSERT_EQ(1u, out[0].size()) << "hot should be evicted when cold union covers all specs";
    ASSERT_EQ("hot_full", out[0][0]);

    stub_.reset(ADDR(RegistryManager, GetInstanceGroup));
    g_cold_ig.reset();
}

// storage-type eviction zone 下不保冷：硬驱逐时 keep-cold-evict-hot 不生效。
TEST_F(CacheReclaimerTest, TestFilterLocIDStorageTypeEvictionIgnoresCold) {
    auto ig = InstanceGroupFactory();
    {
        auto cfg = std::make_shared<CacheConfig>();
        auto strategy = std::make_shared<MigrationStrategy>();
        strategy->set_source_storage_name("hot_01");
        strategy->set_target_storage_name("cold_01");
        cfg->set_migration_strategies({strategy});
        ig->set_cache_config(cfg);
    }
    g_cold_ig = ig;
    stub_.set(ADDR(RegistryManager, GetInstanceGroup), RegistryManager_GetInstanceGroup_cold_stub);
    const auto ins_info = InstanceInfoFactory();

    auto make_loc = [](const std::string &loc_id, const std::string &storage) {
        return std::make_shared<CacheLocation>(
            loc_id,
            CacheLocationStatus::CLS_SERVING,
            DataStorageType::DATA_STORAGE_TYPE_DUMMY,
            1,
            std::vector<LocationSpec>{LocationSpec("TP0", "dummy://" + storage + "/" + loc_id)});
    };
    CacheLocationMap m;
    m.emplace("hot_a", make_loc("hot_a", "hot_01"));
    m.emplace("cold_a", make_loc("cold_a", "cold_01"));
    batch_get_loc_out_maps = {std::move(m)};
    batch_get_loc_result = ErrorCode::EC_OK;

    CacheReclaimer::WaterLevelExceed wl;
    wl.SetWaterLevelExceedByType(DataStorageType::DATA_STORAGE_TYPE_DUMMY, true);
    ASSERT_TRUE(wl.CheckStorageTypeWaterLevelExceed());

    std::vector<std::vector<std::string>> out;
    CacheReclaimer::AgeStats age_stats;
    ASSERT_TRUE(FilterLocations(ins_info, {0}, wl, out, age_stats));
    ASSERT_EQ(1u, out.size());
    ASSERT_EQ(2u, out[0].size()) << "storage-type eviction should not preserve cold";

    stub_.reset(ADDR(RegistryManager, GetInstanceGroup));
    g_cold_ig.reset();
}

// WRITING 状态的冷副本不算覆盖：迁移中的半成品不能作为删除热副本的依据。
TEST_F(CacheReclaimerTest, TestFilterLocIDWritingColdDoesNotProtectHot) {
    auto ig = InstanceGroupFactory();
    {
        auto cfg = std::make_shared<CacheConfig>();
        auto strategy = std::make_shared<MigrationStrategy>();
        strategy->set_source_storage_name("hot_01");
        strategy->set_target_storage_name("cold_01");
        cfg->set_migration_strategies({strategy});
        ig->set_cache_config(cfg);
    }
    g_cold_ig = ig;
    stub_.set(ADDR(RegistryManager, GetInstanceGroup), RegistryManager_GetInstanceGroup_cold_stub);
    const auto ins_info = InstanceInfoFactory();

    // hot: SERVING, cold: WRITING(迁移中半成品)
    auto hot_loc =
        std::make_shared<CacheLocation>("hot_a",
                                        CacheLocationStatus::CLS_SERVING,
                                        DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                        1,
                                        std::vector<LocationSpec>{LocationSpec("TP0", "dummy://hot_01/hot_a")});
    auto cold_writing =
        std::make_shared<CacheLocation>("cold_w",
                                        CacheLocationStatus::CLS_WRITING,
                                        DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                        1,
                                        std::vector<LocationSpec>{LocationSpec("TP0", "dummy://cold_01/cold_w")});

    CacheLocationMap loc_map;
    loc_map.emplace("hot_a", hot_loc);
    loc_map.emplace("cold_w", cold_writing);
    batch_get_loc_out_maps = {std::move(loc_map)};
    batch_get_loc_result = ErrorCode::EC_OK;

    CacheReclaimer::WaterLevelExceed wl;
    wl.SetGroupBytesWaterLevelExceed(true);

    std::vector<std::vector<std::string>> out;
    CacheReclaimer::AgeStats age_stats;
    ASSERT_TRUE(FilterLocations(ins_info, {0}, wl, out, age_stats));
    ASSERT_EQ(1u, out.size());
    // WRITING cold 不算覆盖 → has_cold=false → keep_cold_evict_hot=false → hot 正常被选
    ASSERT_EQ(1u, out[0].size());
    ASSERT_EQ("hot_a", out[0][0]);

    stub_.reset(ADDR(RegistryManager, GetInstanceGroup));
    g_cold_ig.reset();
}

TEST_F(CacheReclaimerTest, TestHandleDelResUsesReadySignalAndHandlesBrokenPromise) {
    // 1. Handler with an explicit lock-free ready signal transitions pending -> reaped.
    {
        auto promise = std::make_shared<std::promise<PlanExecuteResult>>();
        auto fut = promise->get_future();
        auto ready = std::make_shared<std::atomic<bool>>(false);

        cache_reclaimer_->delete_handlers_.clear();
        const auto now = std::chrono::steady_clock::now();
        cache_reclaimer_->delete_handlers_.emplace_front(request_context_,
                                                         "test_instance",
                                                         "test_instance_group",
                                                         4,
                                                         5,
                                                         std::vector<CacheReclaimer::PendingBlockLocation>{},
                                                         CacheReclaimer::BytesByStorageType{},
                                                         CacheReclaimer::CountsByStorageType{},
                                                         0,
                                                         now,
                                                         now + std::chrono::hours(1),
                                                         std::move(fut),
                                                         ready);

        // Even if promise were not ready, ready=false keeps the handler pending without wait_for(0).
        cache_reclaimer_->HandleDelRes();
        ASSERT_EQ(1, GetFwdListSize(cache_reclaimer_->delete_handlers_));

        promise->set_value(PlanExecuteResult{ErrorCode::EC_OK, "ok"});
        ready->store(true, std::memory_order_release);

        cache_reclaimer_->HandleDelRes();
        ASSERT_TRUE(cache_reclaimer_->delete_handlers_.empty());
        ASSERT_EQ(4, mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, block_del_count)).Get());
        ASSERT_EQ(5, mr_->GetCounter(SCOPED_METRICS_NAME_(CacheReclaimer, cache_reclaimer, location_del_count)).Get());
    }

    // 2. Broken promise with ready=true is handled safely without erasing pending state.
    {
        std::future<PlanExecuteResult> fut;
        auto ready = std::make_shared<std::atomic<bool>>(false);
        {
            std::promise<PlanExecuteResult> broken_promise;
            fut = broken_promise.get_future();
        }
        ready->store(true, std::memory_order_release);

        const auto now = std::chrono::steady_clock::now();
        cache_reclaimer_->delete_handlers_.emplace_front(request_context_,
                                                         "test_instance_broken",
                                                         "test_instance_group",
                                                         1,
                                                         1,
                                                         std::vector<CacheReclaimer::PendingBlockLocation>{},
                                                         CacheReclaimer::BytesByStorageType{},
                                                         CacheReclaimer::CountsByStorageType{},
                                                         0,
                                                         now,
                                                         now + std::chrono::hours(1),
                                                         std::move(fut),
                                                         ready);

        cache_reclaimer_->HandleDelRes();
        ASSERT_EQ(1, GetFwdListSize(cache_reclaimer_->delete_handlers_));
        EXPECT_FALSE(cache_reclaimer_->delete_handlers_.front().credit_enabled_);
        EXPECT_TRUE(cache_reclaimer_->delete_handlers_.front().outcome_unknown_reported_);
        cache_reclaimer_->delete_handlers_.clear();
    }
}

TEST_F(CacheReclaimerTest, TestSubmitSamplingTaskSignalsReadyOnCompletionAndDrop) {
    // 1. Normal completion signals ready after promise value is published.
    {
        auto ready = std::make_shared<std::atomic<bool>>(false);
        auto fut = cache_reclaimer_->SubmitSamplingTask(
            []() {
                CacheReclaimer::SamplingResult result;
                result.ec = ErrorCode::EC_OK;
                result.candidates.push_back({42, 100});
                return result;
            },
            ready);

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (!ready->load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ASSERT_TRUE(ready->load(std::memory_order_acquire));
        const auto sampled = fut.get();
        EXPECT_EQ(ErrorCode::EC_OK, sampled.ec);
        ASSERT_EQ(1u, sampled.candidates.size());
        EXPECT_EQ(42, sampled.candidates[0].key);
    }

    // 2. Dropped task (worker_stop_ == true) still releases promise and signals ready.
    {
        const bool prev_stop = cache_reclaimer_->worker_stop_.exchange(true);
        auto ready = std::make_shared<std::atomic<bool>>(false);
        auto fut = cache_reclaimer_->SubmitSamplingTask([]() { return CacheReclaimer::SamplingResult{}; }, ready);
        cache_reclaimer_->worker_stop_.store(prev_stop);

        EXPECT_TRUE(ready->load(std::memory_order_acquire));
        EXPECT_FALSE(fut.valid());
        EXPECT_EQ(0u, cache_reclaimer_->in_flight_sampling_tasks_.load());
    }
}

TEST_F(CacheReclaimerTest, TestPendingLocationIndexInlineAndSpillLifecycle) {
    CacheReclaimer::PendingLocationIndex index;
    EXPECT_TRUE(index.empty());
    EXPECT_EQ(0u, index.size());
    EXPECT_FALSE(static_cast<bool>(index.Snapshot("inst_a", {10, 20})));

    // Inline-1 insertion, duplicate rejection, and multi-location spill into extra.
    EXPECT_TRUE(index.insert({"inst_a", 10, "loc_c"}).second);
    EXPECT_FALSE(index.insert({"inst_a", 10, "loc_c"}).second);
    EXPECT_TRUE(index.insert({"inst_a", 10, "loc_a"}).second);
    EXPECT_TRUE(index.insert({"inst_a", 10, "loc_b"}).second);
    EXPECT_FALSE(index.insert({"inst_a", 10, "loc_b"}).second);
    EXPECT_TRUE(index.insert({"inst_a", 20, ""}).second);
    EXPECT_FALSE(index.insert({"inst_a", 20, ""}).second);
    EXPECT_TRUE(index.insert({"inst_b", 10, "loc_a"}).second);
    EXPECT_EQ(5u, index.size());

    // Snapshot returns sorted locations for spilled blocks and stays scoped by instance.
    const auto inst_a = index.Snapshot("inst_a", {10, 20});
    ASSERT_TRUE(static_cast<bool>(inst_a));
    std::vector<std::string> snap_10;
    inst_a.SnapshotBlock(10, snap_10);
    EXPECT_EQ((std::vector<std::string>{"loc_a", "loc_b", "loc_c"}), snap_10);
    std::vector<std::string> snap_20{"stale"};
    inst_a.SnapshotBlock(20, snap_20);
    EXPECT_EQ((std::vector<std::string>{""}), snap_20);
    EXPECT_TRUE(inst_a.Contains(10, "loc_a"));
    EXPECT_TRUE(inst_a.Contains(20, ""));
    EXPECT_FALSE(inst_a.Contains(10, "missing"));

    // Erasing the inline `first` slot promotes from `extra`; erasing missing is a no-op.
    EXPECT_EQ(0u, index.erase({"inst_a", 10, "missing"}));
    EXPECT_EQ(1u, index.erase({"inst_a", 10, "loc_c"}));
    EXPECT_EQ(4u, index.size());
    EXPECT_EQ(0u, index.count({"inst_a", 10, "loc_c"}));
    EXPECT_EQ(1u, index.count({"inst_a", 10, "loc_a"}));
    EXPECT_EQ(1u, index.count({"inst_a", 10, "loc_b"}));

    // Erasing all entries in an instance prunes the empty instance bucket.
    EXPECT_EQ(1u, index.erase({"inst_a", 10, "loc_a"}));
    EXPECT_EQ(1u, index.erase({"inst_a", 10, "loc_b"}));
    EXPECT_EQ(1u, index.erase({"inst_a", 20, ""}));
    EXPECT_FALSE(static_cast<bool>(index.Snapshot("inst_a", {10, 20})));
    EXPECT_EQ(1u, index.size());
    EXPECT_EQ(1u, index.count({"inst_b", 10, "loc_a"}));

    // InsertBatch reports duplicates via callback; EraseBatch prunes the instance when empty.
    std::vector<std::string> duplicates;
    const std::vector<CacheReclaimer::PendingBlockLocation> batch{
        {10, "loc_a"},
        {10, "loc_b"},
        {30, "loc_x"},
    };
    index.InsertBatch("inst_b", batch, [&](const CacheReclaimer::PendingBlockLocation &dup) {
        duplicates.push_back(dup.location_id);
    });
    EXPECT_EQ((std::vector<std::string>{"loc_a"}), duplicates);
    EXPECT_EQ(3u, index.size());
    index.EraseBatch("inst_b", batch);
    EXPECT_TRUE(index.empty());
    EXPECT_FALSE(static_cast<bool>(index.Snapshot("inst_b", {10, 30})));
}

TEST_F(CacheReclaimerTest, TestPendingLocationIndexInsertBatchDoesNotShrinkBuckets) {
    CacheReclaimer::PendingLocationIndex index;
    const std::string instance_id = "inst_steady";

    constexpr int64_t kWarmupBlocks = 2048;
    constexpr int64_t kRetainedBlocks = 512;
    constexpr int64_t kBatchSize = 256;

    std::vector<CacheReclaimer::PendingBlockLocation> initial_batch;
    initial_batch.reserve(kWarmupBlocks);
    for (int64_t k = 0; k < kWarmupBlocks; ++k) {
        initial_batch.push_back({k, "loc"});
    }
    index.InsertBatch(instance_id, initial_batch, [](const CacheReclaimer::PendingBlockLocation &) {
        ADD_FAILURE() << "unexpected duplicate during warmup";
    });

    const auto bucket_count = [&] {
        size_t total = 0;
        for (const auto &shard : index.shards_) {
            total += shard.by_instance.at(instance_id).bucket_count();
        }
        return total;
    };
    const size_t peak_buckets = bucket_count();
    ASSERT_GE(peak_buckets, static_cast<size_t>(kWarmupBlocks));

    // Drain below peak capacity, then run steady-state insert/erase batches.
    // Unconditional unordered_map::reserve(size + batch) would shrink buckets and rehash on libstdc++.
    std::vector<CacheReclaimer::PendingBlockLocation> drain_batch(initial_batch.begin(),
                                                                  initial_batch.end() - kRetainedBlocks);
    index.EraseBatch(instance_id, drain_batch);
    ASSERT_EQ(static_cast<size_t>(kRetainedBlocks), index.size());
    EXPECT_EQ(peak_buckets, bucket_count());

    int64_t next_key = kWarmupBlocks;
    for (int round = 0; round < 16; ++round) {
        std::vector<CacheReclaimer::PendingBlockLocation> batch;
        batch.reserve(kBatchSize);
        for (int64_t i = 0; i < kBatchSize; ++i) {
            batch.push_back({next_key++, "loc"});
        }
        index.InsertBatch(instance_id, batch, [](const CacheReclaimer::PendingBlockLocation &) {
            ADD_FAILURE() << "unexpected duplicate during steady state";
        });
        EXPECT_EQ(peak_buckets, bucket_count());
        index.EraseBatch(instance_id, batch);
        EXPECT_EQ(peak_buckets, bucket_count());
    }
}

TEST_F(CacheReclaimerTest, TestGroupLruRecoveryCapsSamplingRatioAndSplitsTasks) {
    const auto group = SetUpGroupLruScenario({"big", "empty"});
    cache_reclaimer_->group_lru_config_ = CacheReclaimerGroupLruConfig{};
    AddMetaIndexerForInstance("big", 10000, 10000);
    AddMetaIndexerForInstance("empty", 0, 0);

    auto make_cached_backend = [](MetaStorageBackendManager::RecoverState state) {
        auto mgr = std::make_unique<MetaStorageBackendManager>();
        mgr->persistent_backend_ = std::make_unique<MetaLocalBackend>();
        mgr->cache_backend_ = std::make_unique<MetaLocalBackend>();
        mgr->recover_state_.store(state, std::memory_order_release);
        return mgr;
    };

    // An empty recovering instance (usage == 0) must not cap steady-state sampling.
    meta_indexers_by_instance.at("big")->backend_manager_ =
        make_cached_backend(MetaStorageBackendManager::RecoverState::kRunning);
    meta_indexers_by_instance.at("empty")->backend_manager_ =
        make_cached_backend(MetaStorageBackendManager::RecoverState::kRecover);
    ASSERT_FALSE(meta_indexers_by_instance.at("big")->IsRecovering());
    ASSERT_TRUE(meta_indexers_by_instance.at("empty")->IsRecovering());

    CacheReclaimer::WaterLevelExceed scope;
    scope.SetGroupBytesWaterLevelExceed(true);
    CacheReclaimer::GroupLruPlan plan;
    ASSERT_TRUE(cache_reclaimer_->BuildGroupLruPlan(
        request_context_.get(), group->name(), scope, instance_infos, 100, 1000, plan));
    EXPECT_EQ(1u, plan.eligible_instance_count);
    EXPECT_EQ(4000u, plan.normalized_sampling_size);
    EXPECT_EQ(4000u, plan.sampling_size);

    // When the active instance is recovering, cap sampling ratio to 125% (1250) even if configured higher.
    meta_indexers_by_instance.at("big")->backend_manager_ =
        make_cached_backend(MetaStorageBackendManager::RecoverState::kRecover);
    ASSERT_TRUE(meta_indexers_by_instance.at("big")->IsRecovering());
    ASSERT_FALSE(meta_indexers_by_instance.at("big")->PreferSingleTaskReclaimSampling());
    ASSERT_TRUE(cache_reclaimer_->BuildGroupLruPlan(
        request_context_.get(), group->name(), scope, instance_infos, 4000, 1000, plan));
    EXPECT_EQ(1250u, plan.normalized_sampling_size);
    EXPECT_EQ(1250u, plan.sampling_size);
    EXPECT_EQ(1000u, CacheReclaimer::GroupLruBatchSize(plan, 1250));
    EXPECT_EQ(900u, CacheReclaimer::GroupLruBatchSize(plan, 1125));

    // Recovering instance splits the 1250 sample budget into 5 tasks of 250 despite per_task=1000.
    cache_reclaimer_->sampling_size_.store(100);
    cache_reclaimer_->sampling_size_per_task_.store(1000);
    cache_reclaimer_->batching_size_.store(1000);
    auto &big_backend = group_lru_test_backends.at("big");
    big_backend.keys.clear();
    big_backend.times.clear();
    big_backend.locations.clear();
    for (std::int64_t k = 1; k <= 2000; ++k) {
        const std::string loc_id = "loc_" + std::to_string(k);
        big_backend.keys.push_back(k);
        big_backend.times[k] = std::to_string(k);
        big_backend.locations[k] = {
            {loc_id,
             MakeCacheLocation(
                 loc_id, CacheLocationStatus::CLS_SERVING, DataStorageType::DATA_STORAGE_TYPE_NFS, "nfs://s/k?size=10")}};
    }
    big_backend.cursor = 0;
    big_backend.sampling_calls = 0;

    const auto max_slices = group->cache_config()->reclaim_strategy()->max_slices_per_group();
    CacheReclaimer::GroupLruCandidatePool pool(256, max_slices);
    ASSERT_TRUE(cache_reclaimer_->CollectGroupLruCandidates(request_context_, scope, plan, pool));
    EXPECT_EQ(5u, big_backend.sampling_calls);
    EXPECT_EQ(1250u, pool.stats.unique_sampled_keys);
    EXPECT_EQ(1000u, pool.selected.size());

    // per_task == 0 continues to disable task splitting even while recovering.
    cache_reclaimer_->sampling_size_per_task_.store(0);
    big_backend.cursor = 0;
    big_backend.sampling_calls = 0;
    CacheReclaimer::GroupLruCandidatePool single_task_pool(256, max_slices);
    ASSERT_TRUE(cache_reclaimer_->CollectGroupLruCandidates(request_context_, scope, plan, single_task_pool));
    EXPECT_EQ(1u, big_backend.sampling_calls);
    EXPECT_EQ(1250u, single_task_pool.stats.unique_sampled_keys);

    // Disabling recovery caps with 0 restores full 4x sampling budget.
    cache_reclaimer_->group_lru_config_.recover_sampling_ratio_pct = 0;
    ASSERT_TRUE(cache_reclaimer_->BuildGroupLruPlan(
        request_context_.get(), group->name(), scope, instance_infos, 100, 1000, plan));
    EXPECT_EQ(4000u, plan.normalized_sampling_size);

    // Invalid recovery ratio pct in (0, 100) is rejected.
    cache_reclaimer_->group_lru_config_.recover_sampling_ratio_pct = 50;
    EXPECT_FALSE(cache_reclaimer_->BuildGroupLruPlan(
        request_context_.get(), group->name(), scope, instance_infos, 100, 1000, plan));
}
