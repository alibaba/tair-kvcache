#include "src/master/manager/cache_manager.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <charconv>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "src/master/common/bounded_parallel.h"
#include "src/master/common/env_util.h"
#include "src/master/common/jsonizable.h"
#include "src/master/common/logger.h"
#include "src/master/common/loop_thread.h"
#include "src/master/common/request_context.h"
#include "src/master/common/standard_uri.h"
#include "src/master/common/string_util.h"
#include "src/master/config/instance_group.h"
#include "src/master/config/instance_info.h"
#include "src/master/config/kv_meta_instance.h"
#include "src/master/config/meta_cache_sizing.h"
#include "src/master/config/registry_manager.h"
#include "src/master/data_storage/data_storage_uri.h"
#include "src/master/data_storage/event_report_backend.h"
#include "src/master/event/event_manager.h"
#include "src/master/event/spec_events/optimizer_event.h"
#include "src/master/manager/cache_manager_metrics_recorder.h"
#include "src/master/manager/cache_reclaimer.h"
#include "src/master/manager/data_storage_selector.h"
#include "src/master/manager/event_report_cleanup_util.h"
#include "src/master/manager/hash_util.h"
#include "src/master/manager/meta_searcher_manager.h"
#include "src/master/manager/migration_manager.h"
#include "src/master/manager/reclaimer_task_supervisor.h"
#include "src/master/manager/replication_audit.h"
#include "src/master/manager/replication_trigger.h"
#include "src/master/manager/schedule_plan_executor.h"
#include "src/master/manager/select_location_policy.h"
#include "src/master/meta/cache_location.h"
#include "src/master/meta/common.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/meta_indexer_manager.h"
#include "src/master/meta/meta_rocks_backend.h"
#include "src/master/meta/metadata_replica_store.h"
#include "src/master/meta/types.h"
#include "src/master/metrics/metrics_collector.h"
#include "src/master/metrics/metrics_lifecycle.h"
#include "src/master/metrics/metrics_registry.h"
#include "src/master/protocol/protobuf/meta_service.pb.h"

namespace kv_cache_manager {

#define PREFIX_LOG(LEVEL, format, args...)                                                                             \
    do {                                                                                                               \
        KVCM_LOG_##LEVEL("trace_id [%s] instance [%s] | " format, trace_id.c_str(), instance_id.c_str(), ##args);      \
    } while (0)

#define RETURN_IF_EC_NOT_OK(ec)                                                                                        \
    do {                                                                                                               \
        if ((ec) != EC_OK) {                                                                                           \
            return ec;                                                                                                 \
        }                                                                                                              \
    } while (0)

#define RETURN_IF_EC_NOT_OK_WITH_TYPE(ec, Type)                                                                        \
    do {                                                                                                               \
        if ((ec) != EC_OK) {                                                                                           \
            return {ec, Type()};                                                                                       \
        }                                                                                                              \
    } while (0)

#define RETURN_IF_EC_NOT_OK_WITH_LOG(LEVEL, ec, format, args...)                                                       \
    do {                                                                                                               \
        if ((ec) != EC_OK) {                                                                                           \
            PREFIX_LOG(LEVEL, format, ##args);                                                                         \
            return ec;                                                                                                 \
        }                                                                                                              \
    } while (0)

#define RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(LEVEL, ec, Type, format, args...)                                            \
    do {                                                                                                               \
        if ((ec) != EC_OK) {                                                                                           \
            PREFIX_LOG(LEVEL, format, ##args);                                                                         \
            return {ec, Type()};                                                                                       \
        }                                                                                                              \
    } while (0)

CacheManager::InstanceRemovalGuard::InstanceRemovalGuard(MetricsLifecycle &lifecycle, const std::string &instance_id)
    : lifecycle_(lifecycle), instance_id_(instance_id) {
    std::lock_guard lock(lifecycle_.instance_removal_mut_);
    acquired_ = lifecycle_.removing_instance_ids_.insert(instance_id_).second;
}
CacheManager::InstanceRemovalGuard::~InstanceRemovalGuard() {
    if (acquired_) {
        std::lock_guard lock(lifecycle_.instance_removal_mut_);
        lifecycle_.removing_instance_ids_.erase(instance_id_);
    }
}

namespace {

constexpr char kKvMetaApiRequired[] = "KVMeta instances require the KVMeta API";

std::string_view GetBatchSpecUri(const CacheLocation *location,
                                 size_t i,
                                 std::string &scratch,
                                 std::optional<std::deque<std::string>> &owned_uris) {
    const std::string_view uri = location->SpecUriView(i, scratch);
    if (!scratch.empty() && uri.data() == scratch.data()) {
        if (!owned_uris) {
            owned_uris.emplace();
        }
        owned_uris->push_back(std::move(scratch));
        scratch.clear();
        return owned_uris->back();
    }
    return uri;
}

MetaSearcher::StorageLocationExistResult
CheckStorageLocationsExist(DataStorageManager &storage_manager, const std::vector<const CacheLocation *> &locations) {
    struct StorageBatch {
        StorageBatch(DataStorageManager &manager, std::string_view name)
            : storage_name(name), supports_specs(manager.SupportsMightExistSpecs(name)) {}

        std::string_view storage_name;
        bool supports_specs;
        std::vector<const LocationSpecStorage *> storages;
        std::vector<const CacheLocation *> storage_locations;
        std::vector<std::string_view> uris;
        std::vector<std::pair<const CacheLocation *, size_t>> uri_location_ends;
    };
    if (locations.empty()) {
        return {};
    }
    std::optional<StorageBatch> single_batch;
    using StorageBatches = std::unordered_map<std::string_view, StorageBatch>;
    StorageBatches other_batches;
    const auto get_batch = [&](std::string_view host) -> StorageBatch & {
        if (!single_batch) {
            StorageBatch &batch = single_batch.emplace(storage_manager, host);
            if (batch.supports_specs) {
                batch.storages.reserve(locations.size());
                batch.storage_locations.reserve(locations.size());
            } else {
                size_t total_specs = 0;
                for (const CacheLocation *location : locations) {
                    total_specs += location->SpecCount();
                }
                batch.uris.reserve(total_specs);
                batch.uri_location_ends.reserve(locations.size());
            }
            return batch;
        }
        if (host == single_batch->storage_name) {
            return *single_batch;
        }
        return other_batches.try_emplace(host, storage_manager, host).first->second;
    };

    std::optional<std::deque<std::string>> owned_uris;
    std::string scratch;
    for (const CacheLocation *location : locations) {
        StorageBatch *batch = nullptr;
        const size_t spec_count = location->SpecCount();
        for (size_t i = 0; i < spec_count; ++i) {
            std::string_view host;
            if (!batch && location->TryGetSpecHostName(i, host)) {
                batch = &get_batch(host);
                if (batch->supports_specs) {
                    batch->storages.push_back(location->spec_storage());
                    batch->storage_locations.push_back(location);
                    break;
                }
                batch->uris.push_back(GetBatchSpecUri(location, i, scratch, owned_uris));
                continue;
            }
            const std::string_view uri = GetBatchSpecUri(location, i, scratch, owned_uris);
            if (!StandardUri::ExtractHostName(uri, host)) {
                continue;
            }
            if (!batch) {
                // The first valid spec selects the backend for the entire location.
                batch = &get_batch(host);
                if (batch->supports_specs) {
                    batch->storages.push_back(location->spec_storage());
                    batch->storage_locations.push_back(location);
                    break;
                }
            }
            batch->uris.push_back(uri);
        }
        if (batch && !batch->supports_specs) {
            batch->uri_location_ends.emplace_back(location, batch->uris.size());
        }
    }

    MetaSearcher::StorageLocationExistResult probe_result;
    const auto check_size = [](std::string_view storage_name, size_t expected, size_t actual) {
        if (actual != expected) {
            KVCM_INTERVAL_LOG_WARN(10,
                                   "storage MightExist shape mismatch, storage[%.*s] inputs[%zu] results[%zu]",
                                   static_cast<int>(storage_name.size()),
                                   storage_name.data(),
                                   expected,
                                   actual);
            return false;
        }
        return true;
    };
    const auto probe = [&](const StorageBatch &batch) {
        const std::string_view name = batch.storage_name;
        if (!batch.storages.empty()) {
            const std::vector<bool> result = storage_manager.MightExistSpecs(name, batch.storages);
            if (!check_size(name, batch.storages.size(), result.size())) {
                probe_result.unknown.insert(batch.storage_locations.begin(), batch.storage_locations.end());
                return;
            }
            const bool audit = ReplicationAuditEnabled();
            for (size_t k = 0; k < result.size(); ++k) {
                if (!result[k]) {
                    probe_result.missing.insert(batch.storage_locations[k]);
                    // 快路径只给 location 级 miss；审计开启时对该 miss location 的 spec URIs
                    // 补一次 URI 级 MightExist 填 confirmed_missing_uris（未开审计零开销）。
                    if (audit && batch.storages[k] != nullptr) {
                        const LocationSpecStorage *storage = batch.storages[k];
                        const size_t spec_count = storage->SpecCount();
                        std::vector<std::string> uri_scratch(spec_count);
                        std::vector<std::string_view> uris;
                        uris.reserve(spec_count);
                        for (size_t i = 0; i < spec_count; ++i) {
                            uris.push_back(storage->SpecUriView(i, uri_scratch[i]));
                        }
                        const std::vector<bool> uri_result = storage_manager.MightExist(name, uris);
                        auto &missing_uris = probe_result.audit_missing_uris[batch.storage_locations[k]];
                        for (size_t i = 0; i < uris.size() && i < uri_result.size(); ++i) {
                            if (!uri_result[i]) {
                                missing_uris.emplace_back(uris[i]);
                            }
                        }
                    }
                }
            }
            return;
        }
        if (batch.uris.empty()) {
            return;
        }
        const std::vector<bool> result = storage_manager.MightExist(name, batch.uris);
        const bool valid_size = check_size(name, batch.uris.size(), result.size());
        size_t begin = 0;
        for (const std::pair<const CacheLocation *, size_t> &range : batch.uri_location_ends) {
            const size_t end = range.second;
            if (!valid_size) {
                probe_result.unknown.insert(range.first);
            } else if (std::find(result.begin() + begin, result.begin() + end, false) != result.begin() + end) {
                probe_result.missing.insert(range.first);
                // 这里拿不到 instance_id，只能用全局开关；实例过滤在记录处生效。
                if (ReplicationAuditEnabled()) {
                    auto &missing_uris = probe_result.audit_missing_uris[range.first];
                    for (size_t i = begin; i < end; ++i) {
                        if (!result[i]) {
                            missing_uris.emplace_back(batch.uris[i]);
                        }
                    }
                }
            }
            begin = end;
        }
    };
    if (single_batch) {
        probe(*single_batch);
    }
    for (const StorageBatches::value_type &entry : other_batches) {
        probe(entry.second);
    }
    return probe_result;
}

template <typename Predicate>
MetaSearcher::StorageLocationExistResult CheckOrdinaryServingLocationsExist(
    DataStorageManager *storage_manager, const std::vector<CacheLocationMap> &location_maps, Predicate &&should_check) {
    if (!storage_manager) {
        return {};
    }
    std::vector<const CacheLocation *> candidates;
    for (const auto &location_map : location_maps) {
        for (const auto &[id, location] : location_map) {
            if (location && location->status() == CacheLocationStatus::CLS_SERVING &&
                !IsEventReportStorageType(location->type()) && should_check(*location)) {
                candidates.push_back(location.get());
            }
        }
    }
    return candidates.empty() ? MetaSearcher::StorageLocationExistResult{}
                              : CheckStorageLocationsExist(*storage_manager, candidates);
}

CheckLocDataExistFunc
MakePrecheckedWriteLocDataExistFunc(const CheckLocDataExistFunc &event_check_loc_data_exist,
                                    const MetaSearcher::StorageLocationExistResult &storage_exist_result) {
    return [&event_check_loc_data_exist, &storage_exist_result](const CacheLocation &loc) -> bool {
        if (!IsEventReportStorageType(loc.type())) {
            return storage_exist_result.IsPresent(&loc);
        }
        return event_check_loc_data_exist(loc);
    };
}

std::vector<std::string>
FilterConfirmedMissingPruneIds(const CacheLocationMap &location_map,
                               const std::vector<std::string> &unavailable_loc_ids,
                               const MetaSearcher::StorageLocationExistResult &storage_exist_result,
                               std::vector<std::string> *out_values = nullptr) {
    if (unavailable_loc_ids.empty()) {
        return unavailable_loc_ids;
    }
    // prune 必须携带探测时的 location 快照作为删除期望值。排空复制会就地改写源
    // （只换 URI，id 与 create_time 不变），无期望值的 prune 会让持有旧快照的写请求
    // 删掉已采纳新地址的整行并释放活 GA。序列化只发生在即将被 prune 的 location 上。
    const auto snapshot_of = [&location_map](const std::string &loc_id) {
        const auto it = location_map.find(loc_id);
        return it != location_map.end() && it->second ? it->second->ToJsonString() : std::string();
    };
    if (storage_exist_result.unknown.empty()) {
        if (out_values != nullptr) {
            out_values->reserve(unavailable_loc_ids.size());
            for (const auto &loc_id : unavailable_loc_ids) {
                out_values->push_back(snapshot_of(loc_id));
            }
        }
        return unavailable_loc_ids;
    }
    std::vector<std::string> confirmed;
    confirmed.reserve(unavailable_loc_ids.size());
    if (out_values != nullptr) {
        out_values->reserve(unavailable_loc_ids.size());
    }
    for (const auto &loc_id : unavailable_loc_ids) {
        const auto it = location_map.find(loc_id);
        if (it != location_map.end() && it->second && storage_exist_result.IsMissing(it->second.get())) {
            confirmed.push_back(loc_id);
            if (out_values != nullptr) {
                out_values->push_back(it->second->ToJsonString());
            }
        }
    }
    return confirmed;
}

template <typename T>
bool WaitForOtherOwners(const std::shared_ptr<T> &owner, int64_t timeout_seconds = 5) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_seconds);
    while (owner.use_count() > 1) {
        if (std::chrono::steady_clock::now() >= deadline) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

bool CollectTrimResult(std::future<PlanExecuteResult> future,
                       const std::string &trace_id,
                       const std::string &instance_id,
                       bool &has_error) {
    const PlanExecuteResult result = future.get();
    if (result.status == EC_OK) {
        return false;
    }

    has_error = true;
    if (!result.error_logged) {
        KVCM_LOG_WARN("trace_id [%s] instance [%s] | trim cache delete failed, ec[%d], message[%s]",
                      trace_id.c_str(),
                      instance_id.c_str(),
                      result.status,
                      result.error_message.c_str());
    }
    return result.status != EC_PARTIAL_OK;
}

struct ReporterIdentityView {
    std::string_view base_host;
    std::optional<uint64_t> engine_rank;
};

bool ParseReporterIdentity(std::string_view host_ip_port, ReporterIdentityView &out) {
    out = {};
    if (host_ip_port.empty()) {
        return false;
    }
    const size_t separator = host_ip_port.find('@');
    if (separator == std::string_view::npos) {
        out.base_host = host_ip_port;
        return true;
    }
    if (separator == 0 || separator + 1 >= host_ip_port.size() ||
        host_ip_port.find('@', separator + 1) != std::string_view::npos) {
        return false;
    }
    const std::string_view rank_text = host_ip_port.substr(separator + 1);
    if (rank_text.size() > 1 && rank_text.front() == '0') {
        return false;
    }
    uint64_t rank = 0;
    const auto [end, ec] = std::from_chars(rank_text.data(), rank_text.data() + rank_text.size(), rank);
    if (ec != std::errc{} || end != rank_text.data() + rank_text.size()) {
        return false;
    }
    out.base_host = host_ip_port.substr(0, separator);
    out.engine_rank = rank;
    return true;
}

CacheManager::KeyVector GenKeyVector(const CacheManager::TokenIdsVector &tokens, int64_t block_size) {
    std::vector<int64_t> block_keys;
    size_t total_blocks = tokens.size() / block_size;

    int64_t hash = 0;
    for (int index = 0; index < total_blocks; index++) {
        auto pos = index * block_size;
        hash = hashInt64Array(hash, &tokens[pos], &tokens[pos + block_size]);
        block_keys.push_back(hash);
    }
    return block_keys;
}

inline std::pair<kv_cache_manager::ErrorCode, bool>
IsSpecNameInSpecGroup(const std::string &trace_id,
                      const std::string &instance_id,
                      std::string_view spec_name,
                      std::string_view group_name,
                      const std::vector<kv_cache_manager::LocationSpecGroup> &location_spec_groups) {
    // we have sorted location_spec_groups before
    auto it_group = std::lower_bound(location_spec_groups.begin(),
                                     location_spec_groups.end(),
                                     group_name,
                                     [](const auto &location_spec_group, std::string_view group_name) {
                                         return location_spec_group.name() < group_name;
                                     });
    if (it_group == location_spec_groups.end() || it_group->name() != group_name) {
        PREFIX_LOG(WARN, "not find group [%s]", group_name.data());
        return {EC_ERROR, false};
    }
    const auto &group = *it_group;
    auto it_spec_name = std::lower_bound(
        group.spec_names().begin(),
        group.spec_names().end(),
        spec_name,
        [](const std::string &src_spec_name, std::string_view dst_spec_name) { return src_spec_name < dst_spec_name; });
    if (it_spec_name == group.spec_names().end() || *it_spec_name != spec_name) {
        PREFIX_LOG(DEBUG, "not find spec_name [%s] in group [%s]", spec_name.data(), group_name.data());
        return {EC_OK, false};
    }
    return {EC_OK, true};
}
class DeltaMutationGuard {
public:
    struct LeaseInfo {
        std::string snapshot_version;
        uint64_t lifecycle_generation = 0;
    };
    DeltaMutationGuard(std::shared_ptr<EventReportBackend> backend, ReporterSnapshotKey reporter_key)
        : backend_(std::move(backend)), reporter_key_(std::move(reporter_key)) {}
    DeltaMutationGuard(const DeltaMutationGuard &) = delete;
    DeltaMutationGuard &operator=(const DeltaMutationGuard &) = delete;

    ~DeltaMutationGuard() {
        if (lease_) {
            backend_->EndDeltaMutation(
                reporter_key_, lease_->lifecycle_generation, lease_->snapshot_version, location_delta);
        }
    }

    ErrorCode Acquire(const LeaseInfo *&out_lease, bool &out_created_generation) {
        out_lease = nullptr;
        if (snapshot_wait_failure_) {
            out_created_generation = false;
            return *snapshot_wait_failure_;
        }
        if (lease_) {
            out_lease = &*lease_;
            out_created_generation = false;
            return EC_OK;
        }
        LeaseInfo lease;
        const ErrorCode ec = backend_->BeginDeltaMutation(
            reporter_key_, lease.snapshot_version, &lease.lifecycle_generation, &out_created_generation);
        if (ec != EC_OK) {
            out_created_generation = false;
            if (ec == EC_SNAPSHOT_IN_PROGRESS) {
                snapshot_wait_failure_ = ec;
            }
            return ec;
        }
        lease_.emplace(std::move(lease));
        out_lease = &*lease_;
        return EC_OK;
    }

    // Both metadata batches update this request-local count before the lease is released.
    int64_t location_delta = 0;

    void AdoptLifecycleGeneration(uint64_t lifecycle_generation) {
        if (lease_) {
            lease_->lifecycle_generation = lifecycle_generation;
        }
    }

private:
    std::shared_ptr<EventReportBackend> backend_;
    ReporterSnapshotKey reporter_key_;
    std::optional<LeaseInfo> lease_;
    std::optional<ErrorCode> snapshot_wait_failure_;
};

bool GetSpecHostName(const CacheLocation &location, size_t index, std::string &scratch, std::string_view &host) {
    return location.TryGetSpecHostName(index, host) ||
           StandardUri::ExtractHostName(location.SpecUriView(index, scratch), host);
}

// 共享 helper：收集目标 storage 上指定 status 的 location 联合覆盖的 spec name 集合。
// 一次 O(L·S) 扫描。exclude_loc_ids 用于排除 stale location。
std::unordered_set<std::string> CollectCoveredSpecNames(const CacheLocationMap &loc_map,
                                                        const std::string &storage_name,
                                                        std::initializer_list<CacheLocationStatus> statuses,
                                                        const std::vector<std::string> &exclude_loc_ids = {}) {
    std::string scratch;
    std::unordered_set<std::string> covered;
    for (const auto &[loc_id, loc_ptr] : loc_map) {
        if (!loc_ptr || std::find(statuses.begin(), statuses.end(), loc_ptr->status()) == statuses.end()) {
            continue;
        }
        if (!exclude_loc_ids.empty() &&
            std::find(exclude_loc_ids.begin(), exclude_loc_ids.end(), loc_id) != exclude_loc_ids.end()) {
            continue;
        }
        for (size_t i = 0; i < loc_ptr->SpecCount(); ++i) {
            std::string_view host;
            if (GetSpecHostName(*loc_ptr, i, scratch, host) && host == storage_name) {
                covered.insert(loc_ptr->SpecName(i));
            }
        }
    }
    return covered;
}

// 判断目标 storage 上是否有 SERVING/WRITING location（联合）覆盖 requested specs。
// requested_spec_names 空时只判"有任何 spec 在该 storage 上"。
bool HasServingOrWritingLocOnStorage(const CacheLocationMap &loc_map,
                                     const std::string &storage_name,
                                     const std::vector<std::string> &requested_spec_names = {},
                                     const std::vector<std::string> &exclude_loc_ids = {}) {
    const auto covered = CollectCoveredSpecNames(
        loc_map, storage_name, {CacheLocationStatus::CLS_SERVING, CacheLocationStatus::CLS_WRITING}, exclude_loc_ids);
    if (requested_spec_names.empty()) {
        return !covered.empty();
    }
    return std::all_of(requested_spec_names.begin(), requested_spec_names.end(), [&covered](const auto &name) {
        return covered.count(name) > 0;
    });
}

const CacheLocation *FindLocationById(const CacheLocationMap &loc_map, const std::string &location_id) {
    auto it = loc_map.find(location_id);
    if (it == loc_map.end()) {
        return nullptr;
    }
    return it->second.get();
}

bool LocationHasSpecOnStorage(const CacheLocation &loc, const std::string &storage_name) {
    std::string scratch;
    for (size_t i = 0; i < loc.SpecCount(); ++i) {
        std::string_view host;
        if (GetSpecHostName(loc, i, scratch, host) && host == storage_name) {
            return true;
        }
    }
    return false;
}

// Only replica requirements that distinguish HF3FS from VCNS need this lookup.
// Keep Location::type() unchanged for existing data-plane and validity checks.
std::optional<DataStorageType> GetReplicaStorageType(const CacheLocation &location,
                                                     const std::shared_ptr<DataStorageManager> &storage_manager) {
    if (ToBaseType(location.type()) != DataStorageType::DATA_STORAGE_TYPE_HF3FS) {
        return location.type();
    }
    if (!storage_manager || !location.HasSpecs()) {
        return std::nullopt;
    }
    std::string scratch;
    std::string_view host;
    if (!StandardUri::ExtractHostName(location.SpecUriView(0, scratch), host) || host.empty()) {
        return std::nullopt;
    }
    const std::shared_ptr<DataStorageBackend> backend = storage_manager->GetDataStorageBackend(std::string(host));
    if (!backend) {
        return std::nullopt;
    }
    return backend->GetStorageConfig().type();
}

std::vector<std::string> BuildAllLocationSpecNames(const std::shared_ptr<const InstanceInfo> &instance_info) {
    std::vector<std::string> spec_names;
    if (instance_info == nullptr) {
        return spec_names;
    }
    spec_names.reserve(instance_info->location_spec_infos().size());
    for (const auto &spec_info : instance_info->location_spec_infos()) {
        spec_names.push_back(spec_info.name());
    }
    return spec_names;
}

std::vector<uint32_t> ResolveSpecNameIds(const std::vector<LocationSpecInfo> &spec_infos) {
    std::vector<uint32_t> name_ids;
    name_ids.reserve(spec_infos.size());
    for (const LocationSpecInfo &info : spec_infos) {
        name_ids.push_back(SpecNameTable::Default().Intern(info.name()));
    }
    return name_ids;
}

bool LocationsCoverFullBlockOnStorage(const CacheLocationMap &loc_map,
                                      const std::string &storage_name,
                                      const std::shared_ptr<const InstanceInfo> &instance_info) {
    if (instance_info == nullptr || instance_info->location_spec_infos().empty()) {
        return false;
    }
    const std::unordered_set<std::string> covered =
        CollectCoveredSpecNames(loc_map, storage_name, {CacheLocationStatus::CLS_SERVING});
    return std::all_of(instance_info->location_spec_infos().begin(),
                       instance_info->location_spec_infos().end(),
                       [&covered](const LocationSpecInfo &info) { return covered.count(info.name()) != 0; });
}

MigrationMarkClearPolicy GetMigrationMarkClearPolicy(RequestContext *request_context,
                                                     const std::shared_ptr<RegistryManager> &registry_manager,
                                                     const std::shared_ptr<const InstanceInfo> &instance_info) {
    if (registry_manager == nullptr || instance_info == nullptr) {
        return MigrationMarkClearPolicy::CLEAR_ON_NEXT_WRITE_SUCCESS;
    }
    auto [ec, instance_group] =
        registry_manager->GetInstanceGroup(request_context, instance_info->instance_group_name());
    if (ec != EC_OK || instance_group == nullptr || instance_group->cache_config() == nullptr) {
        return MigrationMarkClearPolicy::CLEAR_ON_NEXT_WRITE_SUCCESS;
    }
    return instance_group->cache_config()->migration_mark_clear_policy();
}

bool IsTieredMigrationEnabled(RequestContext *request_context,
                              const std::shared_ptr<RegistryManager> &registry_manager,
                              const std::shared_ptr<const InstanceInfo> &instance_info) {
    if (registry_manager == nullptr || instance_info == nullptr) {
        return false;
    }
    auto [ec, instance_group] =
        registry_manager->GetInstanceGroup(request_context, instance_info->instance_group_name());
    return ec == EC_OK && instance_group != nullptr && instance_group->cache_config() != nullptr &&
           !instance_group->cache_config()->migration_strategies().empty();
}

const char *StorageTargetAdmissionStatusName(StorageTargetAdmissionStatus status) {
    switch (status) {
    case StorageTargetAdmissionStatus::kAllowed:
        return "allowed";
    case StorageTargetAdmissionStatus::kNotFound:
        return "not_found";
    case StorageTargetAdmissionStatus::kUnavailable:
        return "unavailable";
    case StorageTargetAdmissionStatus::kGroupQuotaExceeded:
        return "group_quota_exceeded";
    case StorageTargetAdmissionStatus::kStorageTypeQuotaExceeded:
        return "storage_type_quota_exceeded";
    case StorageTargetAdmissionStatus::kReadError:
        return "read_error";
    }
    return "unknown";
}

// 只把 target 可用且 quota 未超限的 valid Mark 交给写入过滤逻辑。target 被注销时按查询
// 快照精确清标；unavailable/quota 满属于瞬时状态，保留 Mark 并让本次调用使用普通 write 判定。
void ResolveUsableTieredWriteTargets(RequestContext *request_context,
                                     const std::string &instance_id,
                                     const std::string &instance_group_name,
                                     const CacheManager::KeyVector &keys,
                                     const std::vector<MigrationManager::MarkQueryResult> &mark_results,
                                     const std::shared_ptr<DataStorageManager> &data_storage_manager,
                                     const std::shared_ptr<DataStorageSelector> &data_storage_selector,
                                     const std::shared_ptr<MigrationManager> &migration_manager,
                                     std::vector<std::string> &out_targets) {
    const size_t result_count = std::min({keys.size(), mark_results.size(), out_targets.size()});
    std::vector<std::string> unique_targets;
    std::unordered_map<std::string, std::size_t> target_indexes;
    for (size_t i = 0; i < result_count; ++i) {
        const auto &mark = mark_results[i];
        if (mark.HasValidMark() && target_indexes.emplace(mark.target, unique_targets.size()).second) {
            unique_targets.push_back(mark.target);
        }
    }

    std::vector<StorageTargetAdmissionResult> admissions;
    if (data_storage_selector != nullptr) {
        admissions =
            data_storage_selector->CheckExplicitWriteTargets(request_context, instance_group_name, unique_targets);
    }
    for (size_t i = 0; i < result_count; ++i) {
        const auto &mark = mark_results[i];
        if (!mark.HasValidMark()) {
            continue;
        }
        StorageTargetAdmissionResult admission;
        if (const auto it = target_indexes.find(mark.target);
            it != target_indexes.end() && it->second < admissions.size()) {
            admission = admissions[it->second];
        } else if (data_storage_manager != nullptr) {
            const auto backend = data_storage_manager->GetDataStorageBackend(mark.target);
            if (backend == nullptr) {
                admission.status = StorageTargetAdmissionStatus::kNotFound;
                admission.ec = EC_NOENT;
            } else if (!backend->Writable()) {
                admission.status = StorageTargetAdmissionStatus::kUnavailable;
                admission.ec = EC_NOENT;
            } else {
                admission.status = StorageTargetAdmissionStatus::kAllowed;
                admission.ec = EC_OK;
                admission.type = backend->GetType();
            }
        }
        if (admission.Allowed()) {
            out_targets[i] = mark.target;
            continue;
        }

        bool cleared = false;
        if (admission.status == StorageTargetAdmissionStatus::kNotFound && migration_manager != nullptr) {
            cleared =
                migration_manager->ClearTieredWriteMarkIfMatch(instance_id, keys[i], mark.target, mark.deadline_ms);
        }
        KVCM_LOG_WARN("trace_id [%s] instance [%s] block [%ld] tiered target storage [%s] rejected: %s; "
                      "conditional mark clear [%s], use ordinary write policy",
                      request_context->trace_id().c_str(),
                      instance_id.c_str(),
                      keys[i],
                      mark.target.c_str(),
                      StorageTargetAdmissionStatusName(admission.status),
                      cleared ? "succeeded" : "skipped");
    }
}

} // namespace

CacheManager::CacheManager(std::shared_ptr<MetricsRegistry> metrics_registry,
                           std::shared_ptr<RegistryManager> registry_manager,
                           std::shared_ptr<MetricsLifecycle> metrics_lifecycle)
    : meta_indexer_manager_(std::make_shared<MetaIndexerManager>())
    , write_location_manager_(std::make_shared<WriteLocationManager>())
    , meta_searcher_manager_(std::make_shared<MetaSearcherManager>(registry_manager, meta_indexer_manager_))
    , data_storage_selector_(std::make_shared<DataStorageSelector>(meta_indexer_manager_, registry_manager))
    , metrics_registry_(std::move(metrics_registry))
    , registry_manager_(std::move(registry_manager))
    , metrics_lifecycle_(metrics_lifecycle ? std::move(metrics_lifecycle) : std::make_shared<MetricsLifecycle>())
    , metrics_recorder_(std::make_shared<CacheManagerMetricsRecorder>(
          meta_indexer_manager_, write_location_manager_, registry_manager_, metrics_lifecycle_)) {}

CacheManager::~CacheManager() {
    JoinIdleInstanceReclaim();
    index_budget_monitor_.reset();
    if (schedule_plan_executor_) {
        schedule_plan_executor_->Deletes().SetPaused(true);
    }
    if (cache_garbage_collector_) {
        // Stop admitting new GC work before detaching legacy EventReport
        // callbacks and joining the shared maintenance loop.
        cache_garbage_collector_->RequestStop();
    }
    ClearEventCleanupCallbacks();
    if (cache_garbage_collector_) {
        cache_garbage_collector_->Join();
        cache_garbage_collector_.reset();
    }
    StopRecoverRetryLoop();
    DeactivateEventCleanupCallbacks();
    if (write_location_manager_) {
        write_location_manager_->Stop();
        write_location_manager_.reset();
    }
    if (cache_reclaimer_) {
        cache_reclaimer_->Stop();
        cache_reclaimer_.reset();
    }
    if (replication_trigger_) {
        // 先停打标与复制提交，再让 migration_manager_ / schedule_plan_executor_ 收口：
        // ReplicationTrigger 持有 MigrationManager 的 shared_ptr，晚于它销毁会把依赖一起拖住。
        replication_trigger_->Stop();
        replication_trigger_.reset();
    }
    reclaimer_task_supervisor_.reset();
    if (migration_manager_) {
        migration_manager_->Stop();
    }
    // Reset alone cannot join workers while other managers retain the executor.
    if (schedule_plan_executor_) {
        schedule_plan_executor_->Stop();
        schedule_plan_executor_.reset();
    }
}

bool CacheManager::Init(int32_t schedule_plan_executor_thread_count,
                        uint64_t cache_reclaimer_key_sampling_size_total,
                        uint64_t cache_reclaimer_key_sampling_size_per_task,
                        uint64_t cache_reclaimer_del_batch_size,
                        uint32_t cache_reclaimer_idle_interval_ms,
                        uint32_t cache_reclaimer_worker_size,
                        CacheReclaimerAsyncDeleteConfig cache_reclaimer_async_delete_config,
                        uint32_t schedule_plan_migration_worker_budget,
                        uint32_t meta_query_worker_count,
                        std::size_t meta_query_parallel_threshold,
                        std::size_t meta_query_chunk_size,
                        CacheGarbageCollector::Config cache_gc_config,
                        CacheReclaimerGroupLruConfig group_lru_config,
                        WriteLocationManager::Config write_location_manager_config,
                        std::optional<DeleteLimits> configured_limits) {
    if (schedule_plan_executor_thread_count <= 1 || schedule_plan_migration_worker_budget == 0 ||
        schedule_plan_migration_worker_budget >= static_cast<uint32_t>(schedule_plan_executor_thread_count)) {
        KVCM_LOG_ERROR("invalid schedule executor budget: worker_count=%d migration_worker_budget=%u",
                       schedule_plan_executor_thread_count,
                       schedule_plan_migration_worker_budget);
        return false;
    }
    if (!write_location_manager_->Configure(write_location_manager_config)) {
        KVCM_LOG_ERROR("failed to configure write location manager: session_shard_count=%zu location_shard_count=%zu",
                       write_location_manager_config.session_shard_count,
                       write_location_manager_config.location_shard_count);
        return false;
    }
    if (meta_query_worker_count == 0 || meta_query_worker_count > 64 || meta_query_parallel_threshold == 0 ||
        meta_query_chunk_size == 0 || meta_query_chunk_size > meta_query_parallel_threshold ||
        !meta_indexer_manager_->ConfigureQueryExecutor(
            meta_query_worker_count, meta_query_parallel_threshold, meta_query_chunk_size)) {
        KVCM_LOG_ERROR("invalid meta query executor config: workers=%u threshold=%zu chunk_size=%zu",
                       meta_query_worker_count,
                       meta_query_parallel_threshold,
                       meta_query_chunk_size);
        return false;
    }
    DeleteLimits limits = configured_limits.value_or(DeleteLimits{});
    if (!configured_limits) {
        limits.sources[0].requests = cache_reclaimer_async_delete_config.pending_delete_handler_limit;
        limits.sources[0].size.bytes = cache_reclaimer_async_delete_config.pending_bytes_limit;
        limits.sources[1].requests = cache_gc_config.max_inflight_delete_requests;
        limits.compatibility_sources = limits.sources;
        limits.reclaimer_per_group_type = {cache_reclaimer_async_delete_config.pending_location_limit_per_group_type,
                                           cache_reclaimer_async_delete_config.pending_bytes_limit_per_group_type};
        limits.initial_backoff_ms = cache_reclaimer_async_delete_config.free_busy_initial_backoff_ms;
        limits.retry_memory_bytes = cache_reclaimer_async_delete_config.free_busy_retry_memory_limit_bytes;
    }
    const auto primary_epoch_provider = [guard = primary_epoch_guard_] { return guard->Capture(); };
    schedule_plan_executor_ = std::make_shared<SchedulePlanExecutor>(schedule_plan_executor_thread_count,
                                                                     meta_indexer_manager_,
                                                                     registry_manager_->data_storage_manager(),
                                                                     metrics_registry_,
                                                                     schedule_plan_migration_worker_budget,
                                                                     limits);
    event_manager_ = std::make_shared<EventManager>();
    if (!event_manager_) {
        KVCM_LOG_WARN("create EventManager failed");
    }
    if (!event_manager_->Init()) {
        KVCM_LOG_ERROR("event_manager init failed");
    }

    schedule_plan_executor_->SetPrimaryEpochProvider(primary_epoch_provider);
    migration_manager_ = std::make_shared<MigrationManager>(schedule_plan_executor_,
                                                            meta_indexer_manager_,
                                                            registry_manager_->data_storage_manager(),
                                                            metrics_registry_,
                                                            event_manager_,
                                                            registry_manager_,
                                                            data_storage_selector_);
    // Invariant: migration_manager_ is always constructed here. Feature enablement is a per
    // instance-group property (IsTieredMigrationEnabled), never expressed via pointer nullness.
    assert(migration_manager_ != nullptr);
    migration_manager_->SetPrimaryEpochProvider(primary_epoch_provider);

    // A strong capture would keep both managers alive through an ownership cycle.
    schedule_plan_executor_->SetCopyFenceSnapshotReader(
        [weak_migration_manager = std::weak_ptr<MigrationManager>(migration_manager_)](const std::string &instance_id,
                                                                                       const KeyVector &keys) {
            const auto migration_manager = weak_migration_manager.lock();
            return migration_manager ? migration_manager->SnapshotCopyLocationFences(instance_id, keys)
                                     : CopyLocationFenceSnapshot{};
        });

    // 副本复制触发器同样无条件构造，开关由 kvcm.replication.enabled 决定（关闭时 Start 直接返回，
    // 读热路径钩子只付一次 relaxed load）。它依赖 migration_manager_ 提交，构造顺序不可颠倒。
    replication_trigger_ = std::make_shared<ReplicationTrigger>(
        migration_manager_, registry_manager_->data_storage_manager(), metrics_registry_);

    // GC skips config validation when disabled. Watermark eviction still needs the minimum grace.
    cache_reclaimer_async_delete_config.orphan_writing_grace_period_ms =
        std::max(kMinCacheGcOrphanWritingGracePeriodMs, cache_gc_config.orphan_writing_grace_period_ms);
    cache_garbage_collector_ = std::make_shared<CacheGarbageCollector>(std::move(cache_gc_config),
                                                                       registry_manager_,
                                                                       meta_indexer_manager_,
                                                                       registry_manager_->data_storage_manager(),
                                                                       schedule_plan_executor_,
                                                                       metrics_registry_,
                                                                       migration_manager_);
    cache_garbage_collector_->SetPrimaryEpochProvider(primary_epoch_provider);
    if (cache_garbage_collector_->Validate() != EC_OK) {
        KVCM_LOG_ERROR("CacheManager init failed: invalid CacheGarbageCollector config");
        return false;
    }

    cache_reclaimer_ = std::make_shared<CacheReclaimer>(cache_reclaimer_key_sampling_size_total,
                                                        cache_reclaimer_key_sampling_size_per_task,
                                                        cache_reclaimer_del_batch_size,
                                                        cache_reclaimer_idle_interval_ms,
                                                        cache_reclaimer_worker_size,
                                                        registry_manager_,
                                                        meta_indexer_manager_,
                                                        meta_searcher_manager_,
                                                        schedule_plan_executor_,
                                                        metrics_registry_,
                                                        event_manager_,
                                                        write_location_manager_,
                                                        std::move(cache_reclaimer_async_delete_config),
                                                        migration_manager_,
                                                        group_lru_config);
    cache_reclaimer_->SetPrimaryEpochProvider(primary_epoch_provider);
    if (cache_reclaimer_->Start() != EC_OK) {
        KVCM_LOG_ERROR("CacheManager init failed");
        return false;
    }
    // Sampling must continue while reclaim is paused, stalled on storage or running back-to-back batches.
    constexpr int64_t kSampleIntervalUs = std::chrono::microseconds(std::chrono::seconds(5)).count();
    index_budget_monitor_ = LoopThread::CreateLoopThread(
        [registry = registry_manager_]() {
            if (!registry) {
                return;
            }
            auto [ec, groups] = registry->ListInstanceGroup(nullptr);
            if (ec != EC_OK) {
                return;
            }
            for (const auto &group : groups) {
                if (group && group->cache_budget()) {
                    group->cache_budget()->Refresh();
                }
            }
        },
        kSampleIntervalUs,
        "index_budget");
    reclaimer_task_supervisor_ = std::make_unique<ReclaimerTaskSupervisor>(schedule_plan_executor_);
    reclaimer_task_supervisor_->Start();
    write_location_manager_->Start();
    metrics_recorder_->Start();
    KVCM_LOG_INFO("CacheManager init OK");
    return true;
}

std::string CacheManager::GetExtraInfo(RequestContext *request_context, const std::string &instance_id) {
    auto instance_info = registry_manager_->GetInstanceInfo(request_context, instance_id);
    if (!instance_info) {
        return "";
    }
    auto group_name = instance_info->instance_group_name();
    auto [ec, group] = registry_manager_->GetInstanceGroup(request_context, group_name);
    if (ec == EC_OK && group) {
        return group->extra_info();
    }
    return "";
}

void CacheManager::SetRevisitHistogramConfig(const std::vector<double> &boundaries) {
    if (meta_indexer_manager_ && metrics_registry_ && !boundaries.empty()) {
        meta_indexer_manager_->SetRevisitHistogramConfig(metrics_registry_, boundaries);
        KVCM_LOG_INFO("Set revisit histogram config with %zu boundaries", boundaries.size());
    }
}

std::pair<ErrorCode, std::string>
CacheManager::RegisterInstance(RequestContext *request_context,
                               const std::string &instance_group,
                               const std::string &instance_id,
                               int32_t block_size,
                               const std::vector<LocationSpecInfo> &location_spec_infos,
                               const ModelDeployment &model_deployment,
                               const std::vector<LocationSpecGroup> &location_spec_groups,
                               QueryType default_query_type) {
    SPAN_TRACER(request_context);
    std::shared_lock<std::shared_mutex> lifecycle_guard(metrics_lifecycle_->mut_);
    // Meta and Admin registration share this path. Check under the same lock as searcher creation.
    if (!RecordIdleInstanceAccess(instance_id)) {
        return {EC_INSTANCE_NOT_EXIST, {}};
    }
    const auto &trace_id = request_context->trace_id();
    auto instance_info = registry_manager_->GetInstanceInfo(request_context, instance_id);
    if (instance_info) {
        auto mismatched = instance_info->MismatchFields(block_size,
                                                        location_spec_infos,
                                                        model_deployment,
                                                        location_spec_groups,
                                                        static_cast<int32_t>(default_query_type));
        if (instance_info->instance_group_name() != instance_group) {
            mismatched.insert(mismatched.begin(), "instance_group_name");
        }
        if (!mismatched.empty()) {
            auto mismatched_str = StringUtil::Join(mismatched, ", ");
            request_context->error_tracer()->AddErrorMsg(
                "register instance failed: instance_id '" + instance_id +
                "' already exists with different configuration, mismatched fields: [" + mismatched_str + "]");
            PREFIX_LOG(
                WARN, "register instance failed: duplicate instance, mismatched fields: [%s]", mismatched_str.c_str());
            return {EC_DUPLICATE_ENTITY, {}};
        }
        auto ec = TryCreateMetaSearcher(request_context, instance_id);
        RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(WARN, ec, std::string, "register instance failed with errorcode: %d", ec);
        PREFIX_LOG(INFO, "register instance OK");
        return {ec, GetStorageConfigStr(request_context, instance_id)};
    }
    if (auto store = replica_store_.lock(); store && store->IsRetiring(instance_id)) {
        request_context->error_tracer()->AddErrorMsg("previous replica is still closing, retry registration");
        return {EC_MISMATCH, {}};
    }
    std::shared_ptr<const InstanceGroup> prepared_group;
    std::shared_ptr<std::mutex> instance_mutex;
    std::unique_lock<std::mutex> registration;
    if (nacos_replica_registry_) {
        // A restart can lose the in-memory retirement list. The group may also
        // use a different directory from the replica. Clear only a new binding,
        // before publishing it, never a concurrent registration or a retry.
        instance_mutex = meta_searcher_manager_->GetInstanceMutex(instance_id);
        registration = std::unique_lock<std::mutex>(*instance_mutex);
        if (registry_manager_->GetRemovingInstanceInfo(instance_id)) {
            request_context->error_tracer()->AddErrorMsg("register instance failed: instance removal pending");
            return {EC_ERROR, {}};
        }
        const auto retired = registry_manager_->ReplicaRetirements();
        if (std::find(retired.begin(), retired.end(), instance_id) != retired.end()) {
            request_context->error_tracer()->AddErrorMsg(
                "previous replica history is still in use, retry registration");
            return {EC_MISMATCH, {}};
        }
        if (!registry_manager_->GetInstanceInfo(request_context, instance_id)) {
            prepared_group = registry_manager_->GetInstanceGroupConfig(instance_group);
            if (!prepared_group) {
                request_context->error_tracer()->AddErrorMsg("register instance failed: instance group not found");
                return {EC_NOENT, {}};
            }
            const auto cache = prepared_group->cache_config();
            const auto index = cache ? cache->meta_indexer_config() : nullptr;
            const auto backend = index ? index->GetMetaStorageBackendConfig() : nullptr;
            if (backend && backend->GetMemoryPrimary() && backend->GetStorageType() == META_CACHED_BACKEND_TYPE_STR &&
                StandardUri::FromUri(backend->GetStorageUri()).GetParam("persistent_type") ==
                    META_ROCKS_BACKEND_TYPE_STR) {
                const auto ec = MetaRocksBackend::ClearRetiredInstance(instance_id, backend);
                RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(WARN, ec, std::string, "failed to clear old replica, ec[%d]", ec);
            }
        }
    }
    auto ec = registry_manager_->RegisterInstance(request_context,
                                                  instance_group,
                                                  instance_id,
                                                  block_size,
                                                  location_spec_infos,
                                                  model_deployment,
                                                  location_spec_groups,
                                                  static_cast<int32_t>(default_query_type),
                                                  prepared_group);
    if (registration.owns_lock()) {
        registration.unlock();
    }
    RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(WARN, ec, std::string, "register instance failed with errorcode: %d", ec);
    ec = TryCreateMetaSearcher(request_context, instance_id);
    RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(WARN, ec, std::string, "register instance failed with errorcode: %d", ec);
    PREFIX_LOG(INFO, "register instance OK");
    return {ec, GetStorageConfigStr(request_context, instance_id)};
}

ErrorCode CacheManager::RemoveInstance(RequestContext *request_context,
                                       const std::string & /*instance_group*/,
                                       const std::string &instance_id) {
    SPAN_TRACER(request_context);
    const auto primary_epoch = CapturePrimaryEpoch();
    if (primary_epoch == 0) {
        return EC_SERVICE_NOT_LEADER;
    }
    InstanceRemovalGuard instance_removal_guard(*metrics_lifecycle_, instance_id);
    if (!instance_removal_guard.acquired()) {
        request_context->error_tracer()->AddErrorMsg("instance removal already in progress: " + instance_id);
        KVCM_LOG_WARN("[%s] remove instance already in progress, instance[%s]",
                      request_context->trace_id().c_str(),
                      instance_id.c_str());
        return EC_EXIST;
    }
    std::shared_lock<std::shared_mutex> removal_guard(metrics_lifecycle_->removal_mut_);
    std::unique_lock<std::shared_mutex> lifecycle_guard(metrics_lifecycle_->mut_);
    const auto &trace_id = request_context->trace_id();

    // Retire already removed persistent metadata; retry only the registry tail.
    if (registry_manager_->IsInstanceRemovalRetired(instance_id)) {
        if (!PrimaryEpochIsCurrent(primary_epoch)) {
            return EC_SERVICE_NOT_LEADER;
        }
        const auto ec = registry_manager_->CompleteRemoveInstance(instance_id);
        if (ec == EC_OK && idle_reclaim_supported_) {
            idle_activities_.Erase(instance_id);
        }
        return ec;
    }

    // drain 活跃迁移 copy 后再 trim，避免 trim 与 backend copy 竞态。
    // （trim 把 active copy 的 WRITING 目标 CAS→DELETING 删掉 / copy 成功后 promote 的 SERVING 目标被 trim 删）。
    // 步骤：draining gate（阻止该 instance 所有新 Copy，覆盖 reclaimer + admin 两路）
    //       → cancel 活跃 copy → 有界等待完成 → 删除并 trim。
    // RAII guard 保证 EndDraining 在任何出口（含宏 return）都执行，避免 draining set 泄漏。
    // 不暂停全局 Reclaimer：删除一个 instance 不应阻塞其他 instance，也不能覆盖 Server 生命周期的暂停状态。
    struct DrainGuard {
        CacheManager *mgr;
        std::string instance_id;
        bool active = false;
        ~DrainGuard() {
            if (active) {
                if (auto mm = mgr->migration_manager()) {
                    mm->EndDrainingInstance(instance_id);
                }
            }
        }
    } drain_guard{this, instance_id, false};

    if (migration_manager_ != nullptr) {
        migration_manager_->BeginDrainingInstance(instance_id); // 契约保证：happens-before 所有后续提交
        drain_guard.active = true;
        const auto active_keys = migration_manager_->GetActiveBlockKeysForInstance(instance_id);
        if (!active_keys.empty()) {
            migration_manager_->BatchCancel(instance_id, active_keys);
            // 有界等待：running/cancelling 任务由 monitor 在 copy future 完成后清理；快照中的
            // preparing 任务则已被置为 kPrepareCancelling，由提交线程在下一安全边界回滚。
            // draining gate 与锁内 reservation 保证快照不漏掉已准入任务，故无需重复 Cancel。
            // 未解决交换的围栏不参与等待：取消对它返回 busy，等它收敛会拖到超时。它在
            // indexer 摘除之后放弃——在那之前放弃会让 orphan-WRITING 淘汰释放活地址。
            constexpr int kDrainTimeoutMs = 5000;
            constexpr int kPollIntervalMs = 50;
            int waited_ms = 0;
            while (waited_ms < kDrainTimeoutMs) {
                if (!migration_manager_->HasDrainableCopyTask(instance_id)) {
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(kPollIntervalMs));
                waited_ms += kPollIntervalMs;
            }
            if (migration_manager_->HasDrainableCopyTask(instance_id)) {
                KVCM_LOG_WARN("[%s] RemoveInstance drain timeout (%dms) for instance %s",
                              trace_id.c_str(),
                              kDrainTimeoutMs,
                              instance_id.c_str());
                return EC_TIMEOUT;
            }
        }
    }

    if (!PrimaryEpochIsCurrent(primary_epoch)) {
        return EC_SERVICE_NOT_LEADER;
    }
    // A failed registration can leave a durable record without an indexer. Verify that
    // cleanup can open its backend before a deletion marker would block group repairs.
    if (!meta_indexer_manager_->GetMetaIndexer(instance_id) &&
        registry_manager_->GetInstanceInfo(request_context, instance_id)) {
        const auto prepare = meta_searcher_manager_->CreateRegisteredIndexer(request_context, instance_id, false);
        RETURN_IF_EC_NOT_OK_WITH_LOG(WARN, prepare, "remove instance failed: prepare index for cleanup");
    }
    if (!PrimaryEpochIsCurrent(primary_epoch)) {
        return EC_SERVICE_NOT_LEADER;
    }
    auto ec = registry_manager_->BeginRemoveInstance(request_context, instance_id);
    if (ec != EC_OK) {
        // A failed registry write may already have persisted the deletion
        // intent. Do not leave its old searcher available to new requests.
        if (registry_manager_->GetRemovingInstanceInfo(instance_id)) {
            auto searcher = meta_searcher_manager_->ExtractMetaSearcher(instance_id);
            lifecycle_guard.unlock();
            if (!WaitForOtherOwners(searcher)) {
                meta_searcher_manager_->RestoreRetiringMetaSearcher(instance_id, std::move(searcher));
                RETURN_IF_EC_NOT_OK_WITH_LOG(WARN, EC_TIMEOUT, "remove instance failed: searcher drain timeout");
            }
            lifecycle_guard.lock();
            InvalidateInstanceMetrics(instance_id);
        }
        RETURN_IF_EC_NOT_OK_WITH_LOG(WARN, ec, "remove instance failed");
    }

    const auto removing_info = registry_manager_->GetRemovingInstanceInfo(instance_id);
    const bool is_kv_meta = removing_info && IsKvMetaInstance(*removing_info);
    auto meta_searcher = meta_searcher_manager_->ExtractMetaSearcher(instance_id);
    lifecycle_guard.unlock();
    if (!WaitForOtherOwners(meta_searcher)) {
        meta_searcher_manager_->RestoreRetiringMetaSearcher(instance_id, std::move(meta_searcher));
        RETURN_IF_EC_NOT_OK_WITH_LOG(WARN, EC_TIMEOUT, "remove instance failed: searcher drain timeout");
    }
    meta_searcher.reset();
    lifecycle_guard.lock();

    InvalidateInstanceMetrics(instance_id);
    if (!PrimaryEpochIsCurrent(primary_epoch)) {
        return EC_SERVICE_NOT_LEADER;
    }

    const bool retain_history = !is_kv_meta && registry_manager_->CanRetainReplicaHistoryOnRemoval(instance_id);
    auto meta_indexer = meta_indexer_manager_->ExtractMetaIndexer(instance_id, retain_history);
    bool from_replica = false;
    if (!meta_indexer) {
        if (auto isolated = deleting_replicas_.extract(instance_id)) {
            from_replica = true;
            meta_indexer = std::move(isolated.mapped());
        }
    }
    if (!meta_indexer) {
        ec = meta_searcher_manager_->CreateRegisteredIndexer(request_context, instance_id, /*removing=*/true);
        RETURN_IF_EC_NOT_OK_WITH_LOG(WARN, ec, "remove instance failed: create meta indexer");
        meta_indexer = meta_indexer_manager_->ExtractMetaIndexer(instance_id, retain_history);
    }
    if (!meta_indexer) {
        RETURN_IF_EC_NOT_OK_WITH_LOG(WARN, EC_ERROR, "remove instance failed: extract meta indexer");
    }

    // indexer 已摘除：reclaim 与 GC 再也取不到它，不可能按 orphan-WRITING 资格释放目标
    // 持有的地址。此时放弃未解决交换的围栏才是安全的；在摘除之前放弃会开一个活地址被
    // 物理释放的窗口，且 BeginRemoveInstance 失败时该窗口会长期存在。放弃必须早于下面的
    // trim：trim 走同一个受围栏约束的准入，围栏仍在会让这些行被跳过而泄漏。
    if (migration_manager_ != nullptr) {
        migration_manager_->AbandonUnresolvedReplicaSwaps(instance_id);
    }

    // Storage removal and replacement remain excluded while trim runs.
    lifecycle_guard.unlock();
    constexpr size_t kMaxTrimRounds = 5;
    std::optional<KeyType> previous_residual;
    const char *failure_reason = "scan remaining cache";
    if (is_kv_meta && !WaitForOtherOwners(meta_indexer, /*timeout_seconds*/ 30)) {
        ec = EC_TIMEOUT;
        failure_reason = "indexer drain timeout";
    }
    if (!is_kv_meta) {
        // A FreeBusy retry can still hold a delete lease after dropping its strong indexer reference.
        const auto drain_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (meta_indexer.use_count() > 1 || schedule_plan_executor_->HasActiveDeletes(instance_id)) {
            if (std::chrono::steady_clock::now() >= drain_deadline) {
                ec = EC_TIMEOUT;
                failure_reason = "indexer or active delete drain timeout";
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }
    // This exceptional KVMeta removal retires metadata only. Fixed-block trim
    // cannot establish that an object's DMA stopped, so never free its remote
    // allocations here (including SERVING objects still held by readers).
    for (size_t trim_round = 1; ec == EC_OK && !is_kv_meta && trim_round <= kMaxTrimRounds; ++trim_round) {
        if (!PrimaryEpochIsCurrent(primary_epoch)) {
            ec = EC_SERVICE_NOT_LEADER;
            break;
        }
        ec = TrimCacheWithIndexer(request_context, instance_id, meta_indexer, true);
        if (ec != EC_OK) {
            failure_reason = "trim cache";
            break;
        }
        if (!WaitForOtherOwners(meta_indexer, /*timeout_seconds*/ 30)) {
            ec = EC_TIMEOUT;
            failure_reason = "indexer drain timeout";
            break;
        }
        if (!PrimaryEpochIsCurrent(primary_epoch)) {
            ec = EC_SERVICE_NOT_LEADER;
            break;
        }

        KeyVector remaining;
        std::string cursor = SCAN_BASE_CURSOR;
        do {
            std::string next_cursor;
            ec = meta_indexer->Scan(request_context, cursor, 256, next_cursor, remaining);
            cursor = std::move(next_cursor);
        } while (ec == EC_OK && remaining.empty() && cursor != SCAN_BASE_CURSOR);
        if (ec != EC_OK || remaining.empty()) {
            break;
        }
        bool deleted_empty_keys = false;
        CacheLocationMapVector locations;
        ec = meta_indexer->GetLocations(request_context, remaining, locations).ec;
        if (ec == EC_OK) {
            KeyVector empty_keys;
            for (size_t i = 0; i < remaining.size(); ++i) {
                if (locations[i].empty()) {
                    empty_keys.push_back(remaining[i]);
                }
            }
            if (!empty_keys.empty()) {
                ec = PrimaryEpochIsCurrent(primary_epoch) ? meta_indexer->Delete(request_context, empty_keys).ec
                                                          : EC_SERVICE_NOT_LEADER;
                deleted_empty_keys = ec == EC_OK;
            }
        }
        if (ec != EC_OK) {
            break;
        }
        if (!deleted_empty_keys && previous_residual == remaining.front()) {
            ec = EC_ERROR;
            failure_reason = "trim made no progress";
            break;
        }
        if (trim_round == kMaxTrimRounds) {
            KVCM_LOG_WARN("[%s] remove instance trim round limit reached, instance[%s], rounds[%zu], "
                          "first_residual_key[%lld], sampled_residual_count[%zu]",
                          trace_id.c_str(),
                          instance_id.c_str(),
                          trim_round,
                          static_cast<long long>(remaining.front()),
                          remaining.size());
            ec = EC_ERROR;
            failure_reason = "trim round limit reached";
            break;
        }
        previous_residual = deleted_empty_keys ? std::nullopt : std::optional<KeyType>(remaining.front());
    }

    if (ec == EC_OK && !PrimaryEpochIsCurrent(primary_epoch)) {
        ec = EC_SERVICE_NOT_LEADER;
    }
    if (ec == EC_OK) {
        ec = is_kv_meta ? meta_indexer->RetireKvMeta(request_context) : meta_indexer->Retire();
        failure_reason = "delete metadata";
        if (ec == EC_OK && is_kv_meta) {
            KVCM_LOG_WARN("[%s] KVMeta instance [%s] metadata retired; remote allocations retained for safety, "
                          "manual storage cleanup required",
                          trace_id.c_str(),
                          instance_id.c_str());
        }
    }
    if (ec != EC_OK) {
        if (ec == EC_SERVICE_NOT_LEADER) {
            failure_reason = "leadership changed";
        }
        if (from_replica) {
            lifecycle_guard.lock();
            deleting_replicas_.emplace(instance_id, std::move(meta_indexer));
        } else if (!meta_indexer_manager_->RestoreMetaIndexer(instance_id, meta_indexer, retain_history)) {
            RETURN_IF_EC_NOT_OK_WITH_LOG(
                ERROR, EC_ERROR, "remove instance failed: restore meta indexer, instance[%s]", instance_id.c_str());
        }
        RETURN_IF_EC_NOT_OK_WITH_LOG(WARN, ec, "remove instance failed: %s", failure_reason);
    }
    meta_indexer.reset();

    // Keep registration out until the tombstone and draining gate are retired.
    lifecycle_guard.lock();
    if (!PrimaryEpochIsCurrent(primary_epoch)) {
        return EC_SERVICE_NOT_LEADER;
    }
    ec = registry_manager_->CompleteRemoveInstance(instance_id);
    RETURN_IF_EC_NOT_OK_WITH_LOG(WARN, ec, "remove instance failed: complete registry removal");
    if (idle_reclaim_supported_) {
        idle_activities_.Erase(instance_id);
    }
    PREFIX_LOG(INFO, "remove instance OK");
    return ec;
}

void CacheManager::InvalidateInstanceMetrics(const std::string &instance_id) const {
    if (instance_id.empty()) {
        return;
    }

    // RemoveInstance holds a unique lifecycle lock during this purge,
    // so no producer (recorder publish span,
    // reporter ReportInterval, MetaServiceMetricsBase slow path) can
    // register new instance_id-tagged metrics during the steps below

    // 1) prune the recorder snapshot so the reporter cannot recreate
    //    entries on its next cycle
    if (metrics_recorder_) {
        metrics_recorder_->RemoveInstance(instance_id);
    }
    // 2) remove existing metrics entries from the registry
    if (metrics_registry_) {
        metrics_registry_->RemoveByTagFilter({{"instance_id", instance_id}});
    }
    // 3) evict cached per-instance collectors so subsequent requests
    //    do not resurrect entries through stale handles
    if (on_instance_removed_) {
        on_instance_removed_(instance_id);
    }
}

std::pair<ErrorCode, InstanceInfoConstPtr> CacheManager::GetInstanceInfo(RequestContext *request_context,
                                                                         const std::string &instance_id) {
    SPAN_TRACER(request_context);
    const auto &trace_id = request_context->trace_id();
    InstanceInfoConstPtr info_ptr = registry_manager_->GetInstanceInfo(request_context, instance_id);
    if (info_ptr == nullptr) {
        PREFIX_LOG(DEBUG, "get instance info failed");
        return {EC_INSTANCE_NOT_EXIST, nullptr};
    }
    return {EC_OK, info_ptr};
}

std::pair<ErrorCode, std::vector<InstanceInfoConstPtr>> ListInstanceInfo(RequestContext *request_context,
                                                                         const std::string &instance_group) {
    SPAN_TRACER(request_context);
    return {EC_OK, std::vector<InstanceInfoConstPtr>()};
}

std::pair<ErrorCode, CacheMetaVecWrapper> CacheManager::GetCacheMeta(RequestContext *request_context,
                                                                     const std::string &instance_id,
                                                                     const KeyVector &keys,
                                                                     const TokenIdsVector &tokens,
                                                                     const BlockMask &block_mask,
                                                                     int32_t detail_level /*TODO*/,
                                                                     MetadataReplicaStore *replica) {
    SPAN_TRACER(request_context);
    const std::string &trace_id = request_context->trace_id();
    auto *service_metrics_collector = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
    auto [ec, meta_searcher] = CheckInputAndGetMetaSearcher(request_context, instance_id, keys, tokens, replica);
    RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(DEBUG, ec, CacheMetaVecWrapper, "get cache meta failed");
    std::vector<CacheLocationMap> location_maps;
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(service_metrics_collector, ManagerBatchGetLocation);
    if (!keys.empty()) {
        KVCM_METRICS_COLLECTOR_SET_METRICS(service_metrics_collector, manager, request_key_count, keys.size());
        ec = meta_searcher->BatchGetLocation(request_context, keys, block_mask, location_maps);
    } else {
        auto [ec_temp, block_size] = GetBlockSize(request_context, instance_id);
        RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(DEBUG, ec_temp, CacheMetaVecWrapper, "get cache meta failed");
        auto gen_keys = GenKeyVector(tokens, block_size);
        KVCM_METRICS_COLLECTOR_SET_METRICS(service_metrics_collector, manager, request_key_count, gen_keys.size());
        ec = meta_searcher->BatchGetLocation(request_context, gen_keys, block_mask, location_maps);
    }
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(service_metrics_collector, ManagerBatchGetLocation);
    RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(DEBUG, ec, CacheMetaVecWrapper, "get cache meta failed: BatchGetLocation fail");
    // TODO, 现在BatchGetLocation接口还未返回 location properties 信息, 先置空
    // 另外现在BatchGetLocation接口返回的是一个block key对应的location map, 和proto定义不同,
    // 先临时只返回map里的第一个 location(不管是不是在serving状态), 将serving状态保存在meta里 这里现在非常 ugly
    CacheLocationVector cache_locations;
    std::vector<std::string> metas;
    for (CacheLocationMap &location_map : location_maps) {
        std::map<std::string, std::string> meta;
        auto iter = location_map.begin();
        if (iter != location_map.end() && iter->second) {
            cache_locations.push_back(iter->second);
            meta["id"] = cache_locations.back()->id();
        } else {
            auto not_found_loc = std::make_shared<CacheLocation>();
            not_found_loc->set_status(CacheLocationStatus::CLS_NOT_FOUND);
            cache_locations.push_back(std::move(not_found_loc));
        }
        meta["status"] = CacheLocation::CacheLocationStatusToString(cache_locations.back()->status());
        metas.push_back(Jsonizable::ToJsonString(meta));
    }

    return {ec, CacheMetaVecWrapper(std::move(metas), std::move(cache_locations))};
}

std::pair<ErrorCode, CacheMetaDetailVec> CacheManager::GetCacheMetaDetail(RequestContext *request_context,
                                                                          const std::string &instance_id,
                                                                          const KeyVector &keys,
                                                                          const TokenIdsVector &tokens,
                                                                          const BlockMask &block_mask,
                                                                          int32_t detail_level /*reserved*/) {
    SPAN_TRACER(request_context);
    (void)detail_level;
    const std::string &trace_id = request_context->trace_id();
    auto *service_metrics_collector = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
    auto [ec, meta_searcher] = CheckInputAndGetMetaSearcher(request_context, instance_id, keys, tokens);
    RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(DEBUG, ec, CacheMetaDetailVec, "get cache meta detail failed");

    KeyVector all_keys;
    if (!keys.empty()) {
        all_keys = keys;
    } else {
        auto [ec_temp, block_size] = GetBlockSize(request_context, instance_id);
        RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(DEBUG, ec_temp, CacheMetaDetailVec, "get cache meta detail failed");
        all_keys = GenKeyVector(tokens, block_size);
    }

    KeyVector query_keys;
    std::vector<size_t> request_indices;
    query_keys.reserve(all_keys.size());
    request_indices.reserve(all_keys.size());
    for (size_t idx = 0; idx < all_keys.size(); ++idx) {
        if (IsIndexInMaskRange(block_mask, idx)) {
            continue;
        }
        query_keys.push_back(all_keys[idx]);
        request_indices.push_back(idx);
    }
    if (query_keys.empty()) {
        return {EC_OK, CacheMetaDetailVec()};
    }

    CacheLocationMapVector location_maps;
    PropertyMapVector properties;
    std::vector<ErrorCode> per_key_ecs;
    KVCM_METRICS_COLLECTOR_SET_METRICS(service_metrics_collector, manager, request_key_count, query_keys.size());
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(service_metrics_collector, ManagerBatchGetLocation);
    ec = meta_searcher->BatchGetRawMeta(request_context, query_keys, location_maps, properties, per_key_ecs);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(service_metrics_collector, ManagerBatchGetLocation);
    RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(DEBUG, ec, CacheMetaDetailVec, "get cache meta detail failed: BatchGetRawMeta");

    CacheMetaDetailVec details;
    details.reserve(query_keys.size());
    for (size_t idx = 0; idx < query_keys.size(); ++idx) {
        CacheKeyMetaDetail item;
        item.request_index = request_indices[idx];
        item.block_key = query_keys[idx];

        if (idx >= per_key_ecs.size()) {
            item.error_code = EC_MISMATCH;
            details.push_back(std::move(item));
            continue;
        }
        if (per_key_ecs[idx] != EC_OK && per_key_ecs[idx] != EC_NOENT) {
            item.error_code = per_key_ecs[idx];
            details.push_back(std::move(item));
            continue;
        }
        if (idx >= location_maps.size() || idx >= properties.size()) {
            item.error_code = EC_MISMATCH;
            details.push_back(std::move(item));
            continue;
        }
        item.properties = properties[idx];

        const bool key_not_found = per_key_ecs[idx] == ErrorCode::EC_NOENT || location_maps[idx].empty();
        if (key_not_found) {
            CacheLocationMetaDetail not_found;
            not_found.status = CacheLocationStatus::CLS_NOT_FOUND;
            item.locations.push_back(std::move(not_found));
            details.push_back(std::move(item));
            continue;
        }

        std::vector<std::string> location_ids;
        location_ids.reserve(location_maps[idx].size());
        for (const auto &[location_id, location] : location_maps[idx]) {
            if (location) {
                location_ids.push_back(location_id);
            }
        }
        std::sort(location_ids.begin(), location_ids.end());
        for (const auto &location_id : location_ids) {
            const auto location_iter = location_maps[idx].find(location_id);
            if (location_iter == location_maps[idx].end() || !location_iter->second) {
                continue;
            }
            const auto &raw_location = *location_iter->second;
            CacheLocationMetaDetail location_detail;
            location_detail.location_id = raw_location.id().empty() ? location_id : raw_location.id();
            location_detail.status = raw_location.status();
            location_detail.type = raw_location.type();
            location_detail.spec_size = static_cast<int32_t>(raw_location.spec_size());
            location_detail.create_time = raw_location.create_time();
            location_detail.location_specs.reserve(raw_location.SpecCount());
            for (size_t i = 0; i < raw_location.SpecCount(); ++i) {
                location_detail.location_specs.push_back(raw_location.CopyLocationSpec(i));
            }
            item.locations.push_back(std::move(location_detail));
        }
        if (item.locations.empty()) {
            CacheLocationMetaDetail not_found;
            not_found.status = CacheLocationStatus::CLS_NOT_FOUND;
            item.locations.push_back(std::move(not_found));
        }
        details.push_back(std::move(item));
    }

    const auto first_item_error =
        std::find_if(details.begin(), details.end(), [](const auto &item) { return item.error_code != EC_OK; });
    if (first_item_error != details.end() &&
        std::all_of(details.begin(), details.end(), [](const auto &item) { return item.error_code != EC_OK; })) {
        return {first_item_error->error_code, std::move(details)};
    }
    return {EC_OK, std::move(details)};
}

ErrorCode CacheManager::PerformCacheLocationQuery(RequestContext *request_context,
                                                  ServiceMetricsCollector *service_metrics_collector,
                                                  MetaSearcher *meta_searcher,
                                                  const std::string &instance_id,
                                                  QueryType query_type,
                                                  const KeyVector &keys,
                                                  const TokenIdsVector &tokens,
                                                  const BlockMask &block_mask,
                                                  int32_t sw_size,
                                                  KeyVector &generated_keys,
                                                  CacheLocationVector &cache_locations,
                                                  const std::vector<std::string> &requested_specs,
                                                  LocationsPerKey *out_source_candidates) const {
    SPAN_TRACER(request_context);
    const std::string &trace_id = request_context->trace_id();
    if (keys.empty()) {
        auto [ec, block_size] = GetBlockSize(request_context, instance_id);
        RETURN_IF_EC_NOT_OK_WITH_LOG(WARN, ec, "get block_size failed");
        generated_keys = GenKeyVector(tokens, block_size);
    }
    const auto &effective_keys = keys.empty() ? generated_keys : keys;
    KVCM_METRICS_COLLECTOR_SET_METRICS(service_metrics_collector, manager, request_key_count, effective_keys.size());
    return GetCacheLocationByQueryType(meta_searcher,
                                       request_context,
                                       instance_id,
                                       query_type,
                                       effective_keys,
                                       block_mask,
                                       sw_size,
                                       cache_locations,
                                       requested_specs,
                                       out_source_candidates);
}

std::pair<ErrorCode, CacheLocationViewVecWrapper>
CacheManager::GetCacheLocation(RequestContext *request_context,
                               const std::string &instance_id,
                               QueryType query_type,
                               const KeyVector &keys,
                               const TokenIdsVector &tokens,
                               const BlockMask &block_mask,
                               int32_t sw_size,
                               const std::vector<std::string> &location_spec_names,
                               MetadataReplicaStore *replica) {
    SPAN_TRACER(request_context);
    const std::string &trace_id = request_context->trace_id();
    auto *service_metrics_collector = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
    auto [ec, meta_searcher] = CheckInputAndGetMetaSearcher(request_context, instance_id, keys, tokens, replica);
    RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(WARN, ec, CacheLocationViewVecWrapper, "check input or get meta searcher failed");
    if (query_type == QueryType::QT_UNSPECIFIED) {
        RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(WARN, EC_ERROR, CacheLocationViewVecWrapper, "unknown query type");
    }
    auto query_scope = (query_type == QueryType::QT_BATCH_GET)
                           ? KVCM_METRICS_COLLECTOR_CHRONO_SCOPE(service_metrics_collector, ManagerBatchGet)
                           : KVCM_METRICS_COLLECTOR_CHRONO_SCOPE(service_metrics_collector, ManagerPrefixMatch);
    CacheLocationVector cache_locations;
    KeyVector generated_keys;
    // 副本复制旁路：收集真正参与合并的真实候选，按原始 query_keys 逐项对齐。仅当触发器
    // 运行中且确有 storage 排空时才收集，否则传 nullptr，查询链路完全跳过（零开销）。
    LocationsPerKey source_candidates;
    ec = PerformCacheLocationQuery(
        request_context,
        service_metrics_collector,
        meta_searcher.get(),
        instance_id,
        query_type,
        keys,
        tokens,
        block_mask,
        sw_size,
        generated_keys,
        cache_locations,
        location_spec_names,
        !replica && replication_trigger_ && replication_trigger_->WantSourceCandidates() ? &source_candidates : nullptr);
    query_scope = ChronoScopeGuard{};
    // prefix_match_len: count actual hits (non-empty id), not total returned entries.
    // BatchGet/ReverseRollSW pad misses with empty CacheLocation objects.
    {
        size_t match_len = 0;
        for (const auto &loc : cache_locations) {
            if (loc && !loc->id().empty()) {
                ++match_len;
            }
        }
        KVCM_METRICS_COLLECTOR_SET_METRICS(service_metrics_collector, manager, prefix_match_len, match_len);
    }
    RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(WARN, ec, CacheLocationViewVecWrapper, "get cache location failed");
    const auto &query_keys = keys.empty() ? generated_keys : keys;
    // accumulate hit/query block counters for hit-rate monitoring (only on success)
    if (service_metrics_collector) {
        size_t query_count = query_keys.size();
        size_t hit_count = 0;
        if (query_type == QueryType::QT_PREFIX_MATCH) {
            // PrefixMatch only returns matched blocks; size() == hit count
            hit_count = cache_locations.size();
        } else {
            // BatchGet / ReverseRollSW pad misses with empty CacheLocation
            for (const auto &loc : cache_locations) {
                if (loc && !loc->id().empty()) {
                    ++hit_count;
                }
            }
        }
        Counter query_counter, hit_counter;
        COPY_METRICS_(service_metrics_collector, manager, get_cache_location_query_block_counter, query_counter);
        COPY_METRICS_(service_metrics_collector, manager, get_cache_location_hit_block_counter, hit_counter);
        query_counter += query_count;
        hit_counter += hit_count;
    }
    // 副本复制打标：必须在 FilterLocationSpecByName 之前，排空判定要看到完整的 spec 集合；
    // 也必须在下面 std::move(cache_locations) 交出所有权之前。钩子自身完全非阻塞。
    // 用真实候选而非 cache_locations：合并结果的 "_merged" id 在元数据里不存在，
    // 且 QT_PREFIX_MATCH 只返回命中前缀，与 query_keys 并不逐项对齐。
    if (!replica && replication_trigger_) {
        replication_trigger_->OnCacheLocationBatchServed(instance_id, query_keys, source_candidates, trace_id);
    }
    FilterLocationSpecByName(cache_locations, location_spec_names);

    if (!replica && event_manager_) {
        auto cache_get_event = std::make_shared<CacheGetEvent>(instance_id);
        cache_get_event->SetEventTriggerTime();
        cache_get_event->set_trace_id(request_context->trace_id());
        cache_get_event->SetAddtionalArgs(
            QueryTypeToString(query_type), query_keys, tokens, block_mask, sw_size, location_spec_names);
        event_manager_->Publish(cache_get_event);
    }
    return {ec, CacheLocationViewVecWrapper(std::move(cache_locations))};
}

ErrorCode CacheManager::ReportOptimizerEvent(RequestContext *request_context,
                                             const std::string &instance_id,
                                             const KeyVector &keys,
                                             const TokenIdsVector &tokens,
                                             int64_t input_token_len,
                                             int64_t timestamp_ns,
                                             const std::vector<std::string> &location_spec_names) {
    SPAN_TRACER(request_context);
    const std::string &trace_id = request_context->trace_id();
    if (instance_id.empty() || (keys.empty() && tokens.empty()) || input_token_len < 0 || timestamp_ns < 0) {
        request_context->error_tracer()->AddErrorMsg("invalid optimizer event");
        return EC_BADARGS;
    }

    auto [ec, block_size] = GetBlockSize(request_context, instance_id);
    RETURN_IF_EC_NOT_OK_WITH_LOG(WARN, ec, "get block_size failed");

    KeyVector query_keys = keys;
    if (query_keys.empty()) {
        query_keys = GenKeyVector(tokens, block_size);
    }

    if (!EnqueueOptimizerEvent(trace_id,
                               instance_id,
                               block_size,
                               query_keys,
                               tokens.empty() ? input_token_len : static_cast<int64_t>(tokens.size()),
                               timestamp_ns,
                               location_spec_names)) {
        request_context->error_tracer()->AddErrorMsg("optimizer event publisher is unavailable");
        return EC_ERROR;
    }
    return EC_OK;
}

bool CacheManager::EnqueueOptimizerEvent(const std::string &trace_id,
                                         const std::string &instance_id,
                                         int32_t block_size,
                                         const KeyVector &keys,
                                         int64_t input_token_len,
                                         int64_t timestamp_ns,
                                         const std::vector<std::string> &location_spec_names) {
    if (!event_manager_) {
        return false;
    }
    auto publisher = event_manager_->GetPublisher("optimizer_event_publisher");
    if (!publisher) {
        return false;
    }
    const auto epoch = publisher->CaptureEpoch();
    if (epoch == 0) {
        return true;
    }
    auto event = std::make_shared<CacheGetEvent>(instance_id);
    event->set_capture_epoch(epoch);
    if (timestamp_ns == 0) {
        event->SetEventTriggerTime();
    } else {
        event->SetEventTriggerTimeUs(timestamp_ns / 1000);
    }
    event->set_trace_id(trace_id);
    event->set_optimizer_observation(true);
    event->set_block_size(block_size);
    event->set_input_token_len(input_token_len);
    event->SetAddtionalArgs(
        QueryTypeToString(QueryType::QT_PREFIX_MATCH), keys, {}, BlockMask(), 0, location_spec_names);
    return publisher->Publish(event);
}

void CacheManager::FillEmptyLocationSpecs(const InstanceInfoConstPtr &instance_info,
                                          std::vector<uint32_t> &spec_name_ids,
                                          CacheLocationVector &locations) {
    for (CacheLocationConstPtr &location : locations) {
        if (!location || location->spec_size() == 0) {
            if (spec_name_ids.empty() && !instance_info->location_spec_infos().empty()) {
                spec_name_ids = ResolveSpecNameIds(instance_info->location_spec_infos());
            }
            auto mutable_loc =
                location ? std::make_shared<CacheLocation>(*location) : std::make_shared<CacheLocation>();
            mutable_loc->set_spec_size(spec_name_ids.size());
            std::vector<LocationSpec> specs;
            specs.reserve(mutable_loc->SpecCount() + spec_name_ids.size());
            for (size_t i = 0; i < mutable_loc->SpecCount(); ++i) {
                specs.push_back(mutable_loc->CopyLocationSpec(i));
            }
            for (const uint32_t name_id : spec_name_ids) {
                specs.emplace_back(name_id, std::string{});
            }
            mutable_loc->set_location_specs(std::move(specs));
            location = std::move(mutable_loc);
        }
    }
}

std::pair<ErrorCode, BatchLocationsView>
CacheManager::GetCacheLocationsByBackend(RequestContext *request_context,
                                         const std::string &instance_id,
                                         QueryType query_type,
                                         const KeyVector &keys,
                                         const TokenIdsVector &tokens,
                                         const BlockMask &block_mask,
                                         int32_t sw_size,
                                         const std::vector<std::string> &location_spec_names,
                                         const std::vector<BackendSelector> &backend_selectors,
                                         MetadataReplicaStore *replica) {
    SPAN_TRACER(request_context);
    const std::string &trace_id = request_context->trace_id();
    auto *service_metrics_collector = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
    auto [ec, meta_searcher] = CheckInputAndGetMetaSearcher(request_context, instance_id, keys, tokens, replica);
    RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(WARN, ec, BatchLocationsView, "check input or get meta searcher failed");
    if (query_type != QueryType::QT_BATCH_GET) {
        request_context->error_tracer()->AddErrorMsg("GetCacheLocationsByBackend only supports QT_BATCH_GET");
        RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(
            WARN, EC_BADARGS, BatchLocationsView, "GetCacheLocationsByBackend only supports QT_BATCH_GET");
    }

    auto policy =
        replica ? std::make_unique<StaticWeightSLPolicy>() : genSelectLocationPolicy(request_context, instance_id);
    if (policy == nullptr) {
        request_context->error_tracer()->AddErrorMsg("gen select location policy failed");
        RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(WARN, EC_ERROR, BatchLocationsView, "gen select location policy failed");
    }

    KeyVector query_keys = keys;
    if (keys.empty()) {
        auto [ec_temp, block_size] = GetBlockSize(request_context, instance_id);
        RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(WARN, ec_temp, BatchLocationsView, "get block_size failed");
        query_keys = GenKeyVector(tokens, block_size);
    }

    const bool has_implicit_empty_mask =
        std::holds_alternative<BlockMaskVector>(block_mask) && std::get<BlockMaskVector>(block_mask).empty();
    if (!has_implicit_empty_mask && !IsBlockMaskValid(block_mask, query_keys.size())) {
        request_context->error_tracer()->AddErrorMsg("block_mask must match the number of query keys");
        RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(
            WARN, EC_BADARGS, BatchLocationsView, "block_mask must match the number of query keys");
    }

    if (!location_spec_names.empty()) {
        if (location_spec_names.size() != query_keys.size() ||
            std::any_of(location_spec_names.begin(), location_spec_names.end(), [](const std::string &name) {
                return name.empty();
            })) {
            request_context->error_tracer()->AddErrorMsg(
                "location_spec_names must be empty or contain one non-empty name per query key");
            RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(
                WARN, EC_BADARGS, BatchLocationsView, "invalid per-key location_spec_names");
        }
    }

    auto query_scope = KVCM_METRICS_COLLECTOR_CHRONO_SCOPE(service_metrics_collector, ManagerBatchGet);
    KVCM_METRICS_COLLECTOR_SET_METRICS(service_metrics_collector, manager, request_key_count, query_keys.size());

    if (backend_selectors.empty()) {
        request_context->error_tracer()->AddErrorMsg("backend_selectors must not be empty");
        RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(WARN, EC_BADARGS, BatchLocationsView, "backend_selectors must not be empty");
    }
    std::unordered_set<DataStorageType> selected_backend_types;
    for (const auto &selector : backend_selectors) {
        if (replica && IsEventReportStorageType(selector.backend_type)) {
            request_context->error_tracer()->AddErrorMsg("event report visibility requires the leader");
            return {EC_UNIMPLEMENTED, BatchLocationsView{}};
        }
        const auto backend_index = ToIndex(selector.backend_type);
        if (selector.backend_type == DataStorageType::DATA_STORAGE_TYPE_UNKNOWN ||
            backend_index >= ToIndex(DataStorageType::COUNT)) {
            request_context->error_tracer()->AddErrorMsg("backend selector has invalid backend_type");
            RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(
                WARN, EC_BADARGS, BatchLocationsView, "backend selector has invalid backend_type");
        }
        if (!selected_backend_types.insert(selector.backend_type).second) {
            request_context->error_tracer()->AddErrorMsg("backend selector contains duplicate backend_type");
            RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(
                WARN, EC_BADARGS, BatchLocationsView, "backend selector contains duplicate backend_type");
        }
        switch (selector.strategy) {
        case LocationSelectStrategy::LSS_WEIGHTED_RANDOM:
            break;
        case LocationSelectStrategy::LSS_V6D_PREFIX:
        case LocationSelectStrategy::LSS_V6D_COVERAGE:
            if (selector.backend_type == DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2) {
                break;
            }
            [[fallthrough]];
        default:
            request_context->error_tracer()->AddErrorMsg("backend selector has invalid strategy for backend_type");
            RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(
                WARN, EC_BADARGS, BatchLocationsView, "backend selector has invalid strategy for backend_type");
        }
    }

    LocationsPerKey locations_per_key;
    // 副本复制旁路：合并结果的 "_merged" id 在元数据里不存在，触发器要用真实候选。
    // 仅当触发器运行中且确有 storage 排空时才收集，否则传 nullptr，查询函数完全跳过。
    LocationsPerKey source_candidates;
    ec = meta_searcher->BatchGetBestLocationByBackend(
        request_context,
        query_keys,
        locations_per_key,
        policy.get(),
        backend_selectors,
        location_spec_names,
        block_mask,
        replica ? CheckLocDataExistFunc{} : GetRequestCheckLocDataExistFunc(instance_id),
        replica ? MetaSearcher::CheckStorageLocationsExistFunc{} : GetCheckStorageLocationsExistFunc(),
        instance_id,
        !replica && replication_trigger_ && replication_trigger_->WantSourceCandidates() ? &source_candidates : nullptr);
    query_scope = ChronoScopeGuard{};
    // prefix_match_len: count keys with at least one hit (non-empty id).
    // Miss keys have empty CacheLocation objects with no id.
    {
        size_t match_len = 0;
        for (const auto &key_locs : locations_per_key) {
            for (const auto &loc : key_locs) {
                if (loc && !loc->id().empty()) {
                    ++match_len;
                    break;
                }
            }
        }
        KVCM_METRICS_COLLECTOR_SET_METRICS(service_metrics_collector, manager, prefix_match_len, match_len);
    }
    RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(WARN, ec, BatchLocationsView, "batch get multi locations failed");

    auto instance_info = registry_manager_->GetInstanceInfo(request_context, instance_id);
    if (instance_info == nullptr) {
        request_context->error_tracer()->AddErrorMsg("instance not found");
        RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(WARN, EC_INSTANCE_NOT_EXIST, BatchLocationsView, "instance not found");
    }
    std::vector<uint32_t> spec_name_ids;
    for (CacheLocationVector &key_locs : locations_per_key) {
        FillEmptyLocationSpecs(instance_info, spec_name_ids, key_locs);
    }
    // 副本复制打标：本入口不经过 GetCacheLocation，需要自己的钩子。同 GetCacheLocation
    // 一样，必须在逐 key 的 FilterLocationSpecByName 之前（排空判定要看到完整的 spec
    // 集合），也必须在下面 std::move(key_locs) 交出所有权之前。钩子自身完全非阻塞。
    // 打标用合并前的真实候选：locations_per_key 里的 "_merged" id 无法回查源 location。
    if (!replica && replication_trigger_) {
        replication_trigger_->OnCacheLocationBatchServed(instance_id, query_keys, source_candidates, trace_id);
    }
    if (!location_spec_names.empty()) {
        for (size_t i = 0; i < locations_per_key.size(); ++i) {
            FilterLocationSpecByName(locations_per_key[i], {location_spec_names[i]});
        }
    }

    if (!replica && event_manager_) {
        auto cache_get_event = std::make_shared<CacheGetEvent>(instance_id);
        cache_get_event->SetEventTriggerTime();
        cache_get_event->set_trace_id(request_context->trace_id());
        cache_get_event->SetAddtionalArgs(
            QueryTypeToString(query_type), query_keys, tokens, block_mask, sw_size, location_spec_names);
        event_manager_->Publish(cache_get_event);
    }

    BatchLocationsView result;
    result.reserve(locations_per_key.size());
    for (auto &key_locs : locations_per_key) {
        result.emplace_back(std::move(key_locs));
    }
    return {EC_OK, std::move(result)};
}

std::pair<ErrorCode, int64_t> CacheManager::GetCacheLocationLen(RequestContext *request_context,
                                                                const std::string &instance_id,
                                                                QueryType query_type,
                                                                const KeyVector &keys,
                                                                const TokenIdsVector &tokens,
                                                                int32_t sw_size,
                                                                MetadataReplicaStore *replica) {
    SPAN_TRACER(request_context);
    const std::string &trace_id = request_context->trace_id();
    auto *service_metrics_collector = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
    auto [ec, meta_searcher] = CheckInputAndGetMetaSearcher(request_context, instance_id, keys, tokens, replica);
    RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(WARN, ec, int64_t, "check input or get meta searcher failed");
    if (query_type == QueryType::QT_UNSPECIFIED) {
        RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(WARN, EC_ERROR, int64_t, "unknown query type");
    }
    CacheLocationVector cache_locations;
    KeyVector generated_keys;
    ec = PerformCacheLocationQuery(request_context,
                                   service_metrics_collector,
                                   meta_searcher.get(),
                                   instance_id,
                                   query_type,
                                   keys,
                                   tokens,
                                   BlockMask(),
                                   sw_size,
                                   generated_keys,
                                   cache_locations);
    RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(WARN, ec, int64_t, "get cache location length failed");
    int64_t cache_location_len = 0;
    switch (query_type) {
    case QueryType::QT_BATCH_GET:
    case QueryType::QT_REVERSE_ROLL_SW_MATCH: {
        std::string scratch;
        for (const auto &loc_ptr : cache_locations) {
            if (!loc_ptr) {
                continue;
            }
            bool has_valid_uri = false;
            for (size_t i = 0; i < loc_ptr->SpecCount(); ++i) {
                if (!loc_ptr->SpecUriView(i, scratch).empty()) {
                    has_valid_uri = true;
                    break;
                }
            }
            if (has_valid_uri) {
                cache_location_len++;
            }
        }
        break;
    }
    case QueryType::QT_PREFIX_MATCH: {
        cache_location_len = static_cast<int64_t>(cache_locations.size());
        break;
    }
    default:
        break;
    }
    if (!replica && event_manager_) {
        auto cache_get_event = std::make_shared<CacheGetEvent>(instance_id);
        cache_get_event->SetEventTriggerTime();
        cache_get_event->set_trace_id(request_context->trace_id());
        const auto &query_keys = keys.empty() ? generated_keys : keys;
        cache_get_event->SetAddtionalArgs(QueryTypeToString(query_type), query_keys, tokens, BlockMask(), sw_size, {});
        event_manager_->Publish(cache_get_event);
    }
    return {ec, cache_location_len};
}

struct CacheManager::ExistingKeyMetaRefresh {
    const std::vector<std::string> &input_metas;
    const std::string &target;
    KeyVector keys;

    void Collect(const KeyVector &input_keys, const std::vector<CacheLocationMap> &locations) {
        for (size_t i = 0; i < locations.size(); ++i) {
            if (input_metas[i] != target) {
                continue;
            }
            for (const auto &[id, location] : locations[i]) {
                if (location && (location->status() == CLS_SERVING || location->status() == CLS_WRITING) &&
                    location->cache_key_meta() != target) {
                    keys.push_back(input_keys[i]);
                    break;
                }
            }
        }
    }
};

// Cover the gap before WRITING exists in the index. Acquire once per batch,
// never across backend I/O. Waking a competing caller is unnecessary: the
// existing write mask already represents parts being written by another caller.
struct CacheManager::PartWriteAdmission {
    explicit PartWriteAdmission(MetaSearcher &searcher) : owner(searcher) {}
    PartWriteAdmission(const PartWriteAdmission &) = delete;
    PartWriteAdmission &operator=(const PartWriteAdmission &) = delete;

    void Claim(const KeyVector &keys,
               const std::vector<const std::vector<std::string> *> &specs_by_slot,
               BlockMaskVector &skip) {
        held.reserve(keys.size());
        std::lock_guard lock(owner.pending_parts_mutex_);
        for (size_t i = 0; i < keys.size(); ++i) {
            const auto &specs = *specs_by_slot[i];
            if (specs.size() != 1) {
                continue;
            }
            auto [it, inserted] = owner.pending_parts_.emplace(keys[i], specs.front());
            if (inserted) {
                held.push_back(it);
            } else {
                skip[i] = true;
            }
        }
    }

    ~PartWriteAdmission() {
        if (!held.empty()) {
            std::lock_guard lock(owner.pending_parts_mutex_);
            for (auto it : held) {
                owner.pending_parts_.erase(it);
            }
        }
    }

    MetaSearcher &owner;
    std::vector<MetaSearcher::PendingParts::iterator> held;
};

std::pair<ErrorCode, StartWriteCacheInfo>
CacheManager::StartWriteCache(RequestContext *request_context,
                              const std::string &instance_id,
                              const KeyVector &keys,
                              const TokenIdsVector &tokens,
                              const std::vector<std::string> &location_spec_group_names,
                              int64_t write_timeout_seconds,
                              int32_t min_replica_count,
                              std::optional<StorageReplicaRequirement> storage_replica_requirement,
                              const std::vector<std::string> &cache_key_metas,
                              const std::string &refresh_existing_key_meta,
                              bool reserve_part_checksum) {
    SPAN_TRACER(request_context);
    const auto primary_epoch = CapturePrimaryEpoch();
    if (primary_epoch == 0) {
        return {EC_SERVICE_NOT_LEADER, StartWriteCacheInfo{}};
    }
    if (const auto ec = CheckFixedBlockInstance(request_context, instance_id); ec != EC_OK) {
        return {ec, StartWriteCacheInfo{}};
    }
    const std::shared_ptr<MetaIndexer> operation_indexer = meta_indexer_manager_->GetMetaIndexer(instance_id);

    const std::string &trace_id = request_context->trace_id();
    std::optional<DataStorageType> target_storage_type;
    std::vector<DataStorageType> excluded_storage_types;
    if (storage_replica_requirement) {
        const auto &requirement = *storage_replica_requirement;
        const auto invalid_requirement = [&](const char *message) {
            request_context->error_tracer()->AddErrorMsg(message);
            return std::make_pair(EC_BADARGS, StartWriteCacheInfo{});
        };
        if (min_replica_count != 0) {
            return invalid_requirement("storage_replica_requirement requires min_replica_count=0");
        }
        if (requirement.min_location_count <= 0) {
            return invalid_requirement("storage_replica_requirement.min_location_count must be positive");
        }
        const bool has_type = requirement.storage_type != DataStorageType::DATA_STORAGE_TYPE_UNKNOWN;
        if (has_type && !requirement.excluded_storage_types.empty()) {
            return invalid_requirement("storage_type and excluded_storage_types are mutually exclusive");
        }
        if (!has_type && requirement.excluded_storage_types.empty()) {
            return invalid_requirement("storage_type or nonempty excluded_storage_types is required");
        }
        if (requirement.storage_type >= DataStorageType::COUNT) {
            return invalid_requirement("storage_replica_requirement.storage_type is unknown");
        }
        if (IsEventReportStorageType(requirement.storage_type)) {
            return invalid_requirement("storage_replica_requirement.storage_type cannot target EventReport");
        }
        // Validate every input item, but bound all downstream membership scans by the enum size.
        std::array<bool, static_cast<size_t>(DataStorageType::COUNT)> seen_types{};
        for (const auto type : requirement.excluded_storage_types) {
            if (type <= DataStorageType::DATA_STORAGE_TYPE_UNKNOWN || type >= DataStorageType::COUNT) {
                return invalid_requirement("excluded_storage_types contains an unspecified or unknown type");
            }
            if (!seen_types[static_cast<size_t>(type)]) {
                seen_types[static_cast<size_t>(type)] = true;
                excluded_storage_types.push_back(type);
            }
        }
        if (has_type) {
            target_storage_type = requirement.storage_type;
        }
        min_replica_count = requirement.min_location_count;
    }
    auto *service_metrics_collector = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
    if (!location_spec_group_names.empty() || !cache_key_metas.empty()) {
        // The group names are per *block*. A token-only request carries no
        // block keys (they are generated from the tokens below), so the block
        // count must come from the tokens in that case -- otherwise a valid
        // token-only request with group names is always rejected against a
        // key count of 0.
        size_t block_count = keys.size();
        if (block_count == 0 && !tokens.empty()) {
            auto [ec_bs, block_size] = GetBlockSize(request_context, instance_id);
            RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(WARN, ec_bs, StartWriteCacheInfo, "start write cache failed");
            block_count = tokens.size() / block_size;
        }
        if (!location_spec_group_names.empty()) {
            auto check_ec =
                CheckLocationSpecGroupNames(request_context, instance_id, block_count, location_spec_group_names);
            RETURN_IF_EC_NOT_OK_WITH_TYPE(check_ec, StartWriteCacheInfo);
        }
        if (!cache_key_metas.empty() &&
            (cache_key_metas.size() != block_count ||
             std::any_of(cache_key_metas.begin(), cache_key_metas.end(), [](const auto &meta) {
                 return meta.size() > CacheLocation::kMaxCacheKeyMetaBytes;
             }))) {
            request_context->error_tracer()->AddErrorMsg("invalid cache_key_metas count or entry size");
            return {EC_BADARGS, StartWriteCacheInfo()};
        }
    }
    if (!refresh_existing_key_meta.empty() &&
        (cache_key_metas.empty() || refresh_existing_key_meta.size() > CacheLocation::kMaxCacheKeyMetaBytes)) {
        request_context->error_tracer()->AddErrorMsg("invalid refresh_existing_key_meta");
        return {EC_BADARGS, StartWriteCacheInfo()};
    }
    auto [ec, meta_searcher] = CheckInputAndGetMetaSearcher(request_context, instance_id, keys, tokens);
    RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(WARN, ec, StartWriteCacheInfo, "start write cache failed");
    CacheLocationVector new_locations;
    BlockMask block_mask;
    KeyVector new_keys;
    std::vector<std::string_view> new_location_spec_group_names;
    std::vector<std::string> new_keys_tiered_targets;
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(service_metrics_collector, ManagerFilterWriteCache);
    KeyVector generated_keys;
    if (keys.empty()) {
        auto [ec_temp, block_size] = GetBlockSize(request_context, instance_id);
        RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(WARN, ec_temp, StartWriteCacheInfo, "start write cache failed");
        generated_keys = GenKeyVector(tokens, block_size);
    }
    const auto &query_keys = keys.empty() ? generated_keys : keys;
    KVCM_METRICS_COLLECTOR_SET_METRICS(service_metrics_collector, manager, request_key_count, query_keys.size());
    ExistingKeyMetaRefresh refresh{cache_key_metas, refresh_existing_key_meta, {}};
    // Default (0) and explicit single-copy writes compete for the same part.
    // Preserve independent storage targets, top-ups and distinct placement constraints.
    const bool single_copy =
        !target_storage_type && min_replica_count <= 1 &&
        std::all_of(excluded_storage_types.begin(), excluded_storage_types.end(), IsEventReportStorageType);
    PartWriteAdmission admission(*meta_searcher);
    const auto filter_ec = FilterWriteCache(request_context,
                                           instance_id,
                                           meta_searcher.get(),
                                           query_keys,
                                           new_keys,
                                           location_spec_group_names,
                                           new_location_spec_group_names,
                                           block_mask,
                                           min_replica_count,
                                           new_keys_tiered_targets,
                                           target_storage_type,
                                           excluded_storage_types,
                                           refresh.target.empty() ? nullptr : &refresh,
                                           single_copy ? &admission : nullptr);
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(service_metrics_collector, ManagerFilterWriteCache);
    RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(WARN, filter_ec, StartWriteCacheInfo, "filter write cache failed");

    if (!refresh.keys.empty()) {
        if (!PrimaryEpochIsCurrent(primary_epoch)) {
            return {EC_SERVICE_NOT_LEADER, StartWriteCacheInfo{}};
        }
        // Revalidate the live locations under the index lock before replacing their metadata.
        const auto refresh_ec =
            operation_indexer ? operation_indexer->UpdateCacheKeyMeta(request_context, refresh.keys, refresh.target).ec
                              : EC_INSTANCE_NOT_EXIST;
        if (refresh_ec != EC_OK) {
            PREFIX_LOG(WARN,
                       "failed to refresh metadata on live replicas of %zu keys, ec [%d]",
                       refresh.keys.size(),
                       refresh_ec);
        }
    }

    std::vector<std::string> location_ids;
    std::string write_session_id = StringUtil::GenerateRandomString(32);
    if (new_keys.empty()) {
        // if no new keys, delete this write_session_id as soon as possible
        write_timeout_seconds = 10; // seconds
    } else {
        RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(WARN, ec, StartWriteCacheInfo, "start write cache failed");
        // As in TrimCache, allow two batches per worker. Already allocated requests
        // must still enqueue their rollback, so throttle before allocating more URIs.
        const auto pending = meta_searcher->pending_write_rollbacks_.load(std::memory_order_relaxed);
        if (pending != 0 && pending >= 2 * schedule_plan_executor_->GetWorkerCount()) {
            request_context->error_tracer()->AddErrorMsg("write rollback backlog full");
            return {EC_OUT_OF_LIMIT, StartWriteCacheInfo{}};
        }
        KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(service_metrics_collector, GenWriteLocation);
        std::vector<std::string_view> new_key_metas;
        if (!cache_key_metas.empty()) {
            new_key_metas.reserve(new_keys.size());
            for (size_t i = 0; i < cache_key_metas.size(); ++i) {
                if (!IsIndexInMaskRange(block_mask, i)) {
                    new_key_metas.push_back(cache_key_metas[i]);
                }
            }
        }
        using Clock = std::chrono::steady_clock;
        const bool sample = !trace_id.empty() && std::hash<std::string>{}(trace_id) % 1024 == 0;
        const auto allocate_begin = sample ? Clock::now() : Clock::time_point{};
        ec = GenWriteLocation(request_context,
                              instance_id,
                              new_keys,
                              new_location_spec_group_names,
                              new_keys_tiered_targets,
                              new_locations,
                              target_storage_type,
                              excluded_storage_types,
                              new_key_metas);
        const auto allocate_end = sample ? Clock::now() : Clock::time_point{};
        KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(service_metrics_collector, GenWriteLocation);
        RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(WARN, ec, StartWriteCacheInfo, "start write cache failed");
        if (!PrimaryEpochIsCurrent(primary_epoch)) {
            return {EC_SERVICE_NOT_LEADER, StartWriteCacheInfo{}};
        }
        KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(service_metrics_collector, ManagerBatchAddLocation);
        std::vector<MetaSearcher::AddLocationResult> add_results;
        const auto index_begin = sample ? Clock::now() : Clock::time_point{};
        ec = meta_searcher->BatchAddLocation(
            request_context, new_keys, new_locations, add_results, {}, reserve_part_checksum);
        KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(service_metrics_collector, ManagerBatchAddLocation);
        if (sample) {
            using Micros = std::chrono::microseconds;
            const auto index_us = std::chrono::duration_cast<Micros>(Clock::now() - index_begin).count();
            const auto allocate_us = std::chrono::duration_cast<Micros>(allocate_end - allocate_begin).count();
            PREFIX_LOG(INFO,
                       "StartWriteCache request_id[%s] keys[%zu] new_keys[%zu] allocate_us[%ld] index_us[%ld] ec[%d]",
                       request_context->request_id().c_str(),
                       query_keys.size(),
                       new_keys.size(),
                       allocate_us,
                       index_us,
                       ec);
        }
        if (ec != EC_OK) {
            RollbackAddLocations(request_context,
                                 instance_id,
                                 meta_searcher,
                                 std::move(new_keys),
                                 std::move(new_locations),
                                 add_results,
                                 primary_epoch);
            // A refused part batch yields no write session, even when some
            // locations had to be rolled back. Preserve mixed failure causes.
            if ((ec == EC_ERROR || (!admission.held.empty() && ec == EC_PARTIAL_OK)) &&
                std::any_of(add_results.begin(), add_results.end(), [](const auto &r) { return r.ec == EC_NOSPC; }) &&
                std::all_of(add_results.begin(), add_results.end(), [](const auto &r) {
                    return r.ec == EC_OK || r.ec == EC_NOSPC;
                })) {
                ec = EC_NOSPC;
            }
        } else {
            location_ids.reserve(add_results.size());
            for (const auto &add_result : add_results) {
                location_ids.push_back(add_result.location_id);
            }
            RecordWriteBytesForLocations(new_locations); // 记录写入量
        }
        RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(WARN, ec, StartWriteCacheInfo, "start write cache failed");
    }
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(service_metrics_collector, PutWriteLocationManager);
    constexpr int64_t kMaxWriteTimeoutSeconds = 1800;
    std::unordered_set<std::string> write_location_spec_names;
    for (const auto &location : new_locations) {
        if (location == nullptr) {
            continue;
        }
        for (size_t i = 0; i < location->SpecCount(); ++i) {
            write_location_spec_names.insert(location->SpecName(i));
        }
    }
    if (!PrimaryEpochIsCurrent(primary_epoch)) {
        return {EC_SERVICE_NOT_LEADER, StartWriteCacheInfo{}};
    }
    const uint64_t write_generation = schedule_plan_executor_->Deletes().Generation();
    write_location_manager_->Put(
        write_session_id,
        instance_id,
        std::move(new_keys),
        std::move(location_ids),
        std::move(write_location_spec_names),
        std::min(kMaxWriteTimeoutSeconds, write_timeout_seconds),
        [this, trace_id, instance_id, write_session_id, primary_epoch, write_generation](
            std::unique_ptr<WriteLocationManager::WriteLocationInfo> write_location_info) {
            if (!PrimaryEpochIsCurrent(primary_epoch) ||
                !schedule_plan_executor_->Deletes().Accepting(write_generation)) {
                return;
            }
            RequestContext temp_request_context(trace_id + "_timeout_callback");
            BlockMaskOffset succeed_block = 0;
            auto ec = this->FinishWriteCache(
                &temp_request_context,
                instance_id,
                write_session_id,
                succeed_block,
                CacheManager::FinishWriteCacheOptions::WithWriteLocationInfo(std::move(write_location_info)));
            static_cast<void>(ec);
        });
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(service_metrics_collector, PutWriteLocationManager);
    if (event_manager_) {
        auto start_write_event = std::make_shared<StartWriteCacheEvent>(instance_id);
        start_write_event->SetEventTriggerTime();
        start_write_event->SetAddtionalArgs(
            write_session_id, query_keys, tokens, block_mask, location_spec_group_names, write_timeout_seconds);
        event_manager_->Publish(start_write_event);
    }
    return {EC_OK,
            StartWriteCacheInfo(std::move(write_session_id),
                                std::move(block_mask),
                                CacheLocationViewVecWrapper(std::move(new_locations)))};
}

struct CacheManager::WriteRollback {
    explicit WriteRollback(std::shared_ptr<MetaSearcher> owner) : searcher(std::move(owner)) {
        searcher->pending_write_rollbacks_.fetch_add(1, std::memory_order_relaxed);
    }
    ~WriteRollback() { searcher->pending_write_rollbacks_.fetch_sub(1, std::memory_order_relaxed); }
    WriteRollback(const WriteRollback &) = delete;
    WriteRollback &operator=(const WriteRollback &) = delete;

    std::shared_ptr<MetaSearcher> searcher;
    KeyVector keys;
    CacheLocationVector locations;
    MetaSearcher::AddLocationRollbackPlan plan;
};

void CacheManager::RollbackAddLocations(RequestContext *request_context,
                                        const std::string &instance_id,
                                        const std::shared_ptr<MetaSearcher> &searcher,
                                        KeyVector keys,
                                        CacheLocationVector locations,
                                        const std::vector<MetaSearcher::AddLocationResult> &add_results,
                                        uint64_t primary_epoch) {
    const std::string &trace_id = request_context->trace_id();
    if (keys.size() != locations.size() || keys.size() != add_results.size()) {
        PREFIX_LOG(ERROR,
                   "rollback add locations size mismatch, keys[%lu], locations[%lu], results[%lu]",
                   keys.size(),
                   locations.size(),
                   add_results.size());
        return;
    }
    if (!PrimaryEpochIsCurrent(primary_epoch)) {
        return;
    }
    const auto &indexer = searcher->meta_indexer_;
    const bool defer = indexer->ShouldDeferRollbackSync();
    MetaSearcher::AddLocationRollbackPlan plan;
    if (searcher->PrepareAddLocationRollback(request_context, keys, add_results, plan) != EC_OK) {
        PREFIX_LOG(ERROR, "rollback add locations reconcile failed, key_count[%lu]", keys.size());
        return;
    }
    if (!defer) {
        searcher->SyncAddLocationRollback(request_context, keys, plan);
    }
    if (!PrimaryEpochIsCurrent(primary_epoch)) {
        return;
    }
    CacheLocationDelRequest rollback{.instance_id = instance_id, .block_keys = std::move(plan.pipeline_keys)};
    rollback.location_ids.reserve(plan.pipeline_location_ids.size());
    for (const auto &location_id : plan.pipeline_location_ids) {
        rollback.location_ids.push_back({location_id});
    }
    if (schedule_plan_executor_) {
        rollback.generation = schedule_plan_executor_->Deletes().Generation();
    }

    const auto storage = registry_manager_->data_storage_manager();
    if (!defer) {
        if (!rollback.block_keys.empty()) {
            reclaimer_task_supervisor_->Submit(trace_id, std::move(rollback));
        }
        DeleteRollbackUris(request_context,
                           instance_id,
                           keys,
                           locations,
                           plan.direct_delete_indices,
                           storage,
                           *primary_epoch_guard_,
                           primary_epoch);
        return;
    }

    // Keep the original searcher through cancellation or the final URI delete.
    // The executor copies callbacks on dequeue, so move the batch only once.
    auto batch = std::make_shared<WriteRollback>(searcher);
    batch->keys = std::move(keys);
    batch->locations = std::move(locations);
    batch->plan.direct_delete_indices = std::move(plan.direct_delete_indices);
    batch->plan.pending_sync_indices = std::move(plan.pending_sync_indices);
    batch->plan.pending_sync_ids = std::move(plan.pending_sync_ids);
    auto cleanup = [batch,
                    instance_id,
                    trace_id,
                    storage,
                    manager = meta_indexer_manager_,
                    guard = primary_epoch_guard_,
                    primary_epoch] {
        RequestContext context(trace_id);
        batch->searcher->SyncAddLocationRollback(&context, batch->keys, batch->plan);
        if (manager->GetMetaIndexer(instance_id) != batch->searcher->meta_indexer_) {
            return;
        }
        DeleteRollbackUris(&context,
                           instance_id,
                           batch->keys,
                           batch->locations,
                           batch->plan.direct_delete_indices,
                           storage,
                           *guard,
                           primary_epoch);
    };
    if (!schedule_plan_executor_->SubmitWriteRollback(primary_epoch, indexer, rollback, std::move(cleanup))) {
        PREFIX_LOG(WARN, "failed to schedule write rollback, key_count[%zu]", batch->keys.size());
    }
}

void CacheManager::DeleteRollbackUris(RequestContext *request_context,
                                      const std::string &instance_id,
                                      const KeyVector &keys,
                                      const CacheLocationVector &locations,
                                      const std::vector<size_t> &indices,
                                      const std::shared_ptr<DataStorageManager> &storage,
                                      const PrimaryEpochGuard &guard,
                                      uint64_t primary_epoch) {
    const std::string &trace_id = request_context->trace_id();
    std::map<std::string, std::vector<DataStorageUri>> direct_delete_uris;
    auto queue_uri_delete = [&](size_t index) {
        if (!locations[index]) {
            PREFIX_LOG(WARN, "rollback add location has null location, key[%lu](%lu)", index, keys[index]);
            return;
        }
        std::string scratch;
        for (size_t i = 0; i < locations[index]->SpecCount(); ++i) {
            const std::string_view text = locations[index]->SpecUriView(i, scratch);
            DataStorageUri uri(text);
            if (!uri.Valid()) {
                PREFIX_LOG(WARN,
                           "rollback add location has invalid uri, key[%lu](%lu), uri[%s]",
                           index,
                           keys[index],
                           std::string(text).c_str());
                continue;
            }
            direct_delete_uris[uri.GetHostName()].push_back(std::move(uri));
        }
    };
    for (const size_t index : indices) {
        queue_uri_delete(index);
    }
    if (direct_delete_uris.empty()) {
        return;
    }

    if (!storage) {
        PREFIX_LOG(ERROR, "rollback add locations failed: data storage manager not found");
        return;
    }
    // 已确认元数据无引用的项直接释放其已分配 URI。
    for (const auto &[storage_name, uris] : direct_delete_uris) {
        if (!guard.IsCurrent(primary_epoch)) {
            return;
        }
        const auto delete_results = storage->Delete(request_context, storage_name, uris, nullptr);
        if (delete_results.size() != uris.size()) {
            PREFIX_LOG(WARN,
                       "rollback data uri result size mismatch, storage[%s], expect[%lu], actual[%lu]",
                       storage_name.c_str(),
                       uris.size(),
                       delete_results.size());
        }
        const size_t result_count = std::min(delete_results.size(), uris.size());
        for (size_t i = 0; i < result_count; ++i) {
            if (delete_results[i] != EC_OK && delete_results[i] != EC_NOENT) {
                PREFIX_LOG(WARN,
                           "rollback data uri failed, storage[%s], uri[%s], ec[%d]",
                           storage_name.c_str(),
                           uris[i].ToUriString().c_str(),
                           delete_results[i]);
            }
        }
    }
}

ErrorCode CacheManager::FinishWriteCache(RequestContext *request_context,
                                         const std::string &instance_id,
                                         const std::string &write_session_id,
                                         const BlockMask &success_block_mask,
                                         CacheManager::FinishWriteCacheOptions options) {
    SPAN_TRACER(request_context);
    const std::string &trace_id = request_context->trace_id();
    auto *service_metrics_collector = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
    const bool has_checksum_batches = !options.checksum_batches.empty();
    size_t expected_key_count = 0;
    std::vector<std::string> checksum_spec_names;
    if (has_checksum_batches) {
        expected_key_count = options.checksum_batches.front().checksums.size();
        checksum_spec_names.reserve(options.checksum_batches.size());
        std::unordered_set<std::string> seen_spec_names;
        for (const auto &batch : options.checksum_batches) {
            if (batch.location_spec_name.empty() || !seen_spec_names.insert(batch.location_spec_name).second) {
                RETURN_IF_EC_NOT_OK_WITH_LOG(WARN,
                                             EC_BADARGS,
                                             "checksum location spec name is empty or duplicated: %s",
                                             batch.location_spec_name.c_str());
            }
            if (batch.checksums.size() != expected_key_count) {
                RETURN_IF_EC_NOT_OK_WITH_LOG(WARN,
                                             EC_BADARGS,
                                             "checksum batch size (%zu) does not match peer batch size (%zu)",
                                             batch.checksums.size(),
                                             expected_key_count);
            }
            checksum_spec_names.push_back(batch.location_spec_name);
        }
    }
    auto meta_searcher = meta_searcher_manager_->GetMetaSearcher(instance_id);
    if (!meta_searcher) {
        request_context->error_tracer()->AddErrorMsg("instance not exist");
        RETURN_IF_EC_NOT_OK_WITH_LOG(WARN, EC_INSTANCE_NOT_EXIST, "finish write cache failed: meta searcher not found");
    }
    WriteLocationManager::WriteLocationInfo location_info;
    if (options.write_location_info_internal != nullptr) {
        location_info = std::move(*options.write_location_info_internal);
    } else {
        // Validate every caller-controlled dimension and consume atomically. A
        // malformed request remains available for a corrected retry; otherwise
        // its timeout callback remains responsible for cleanup.
        const auto expected_checksum_count =
            has_checksum_batches ? std::make_optional(expected_key_count) : std::nullopt;
        const auto take_result = write_location_manager_->GetAndDeleteForFinish(write_session_id,
                                                                                instance_id,
                                                                                success_block_mask,
                                                                                expected_checksum_count,
                                                                                checksum_spec_names,
                                                                                location_info);
        if (take_result == WriteLocationManager::TakeResult::NOT_FOUND) {
            request_context->error_tracer()->AddErrorMsg("write_session_id has been deleted");
            RETURN_IF_EC_NOT_OK_WITH_LOG(
                WARN, EC_ERROR, "finish write cache failed: write_session_id not found: %s", write_session_id.c_str());
        }
        if (take_result == WriteLocationManager::TakeResult::INSTANCE_ID_MISMATCH) {
            RETURN_IF_EC_NOT_OK_WITH_LOG(
                WARN, EC_BADARGS, "write session does not belong to instance: %s", instance_id.c_str());
        }
        if (take_result == WriteLocationManager::TakeResult::BLOCK_MASK_MISMATCH) {
            RETURN_IF_EC_NOT_OK_WITH_LOG(
                WARN, EC_BADARGS, "invalid block mask, mask type: %zu", success_block_mask.index());
        }
        if (take_result == WriteLocationManager::TakeResult::KEY_COUNT_MISMATCH) {
            RETURN_IF_EC_NOT_OK_WITH_LOG(
                WARN, EC_BADARGS, "checksums size (%zu) does not match write session key count", expected_key_count);
        }
        if (take_result == WriteLocationManager::TakeResult::SPEC_NAME_MISMATCH) {
            RETURN_IF_EC_NOT_OK_WITH_LOG(
                WARN, EC_BADARGS, "checksum names contain a spec not allocated by this write session");
        }
    }
    if (!IsBlockMaskValid(success_block_mask, location_info.keys.size())) {
        RETURN_IF_EC_NOT_OK_WITH_LOG(WARN,
                                     EC_BADARGS,
                                     "invalid block mask, mask type: %zu, size: %zu",
                                     success_block_mask.index(),
                                     location_info.keys.size());
    }

    if (has_checksum_batches && expected_key_count != location_info.keys.size()) {
        RETURN_IF_EC_NOT_OK_WITH_LOG(WARN,
                                     EC_BADARGS,
                                     "checksum batch size (%zu) does not match keys size (%zu)",
                                     expected_key_count,
                                     location_info.keys.size());
    }
    std::vector<KeyType> success_batch_keys;
    std::vector<std::string> success_batch_location_ids;
    std::vector<std::vector<MetaSearcher::LocationUpdateTask>> success_batch_update_tasks;
    CacheLocationDelRequest failed_del_request{.instance_id = instance_id, .delay = std::chrono::seconds(0)};
    if (schedule_plan_executor_) {
        failed_del_request.generation = schedule_plan_executor_->Deletes().Generation();
    }

    for (size_t block_key_idx = 0; block_key_idx < location_info.keys.size(); block_key_idx++) {
        if (IsIndexInMaskRange(success_block_mask, block_key_idx)) {
            // success
            success_batch_keys.push_back(location_info.keys[block_key_idx]);
            success_batch_location_ids.push_back(location_info.location_ids[block_key_idx]);
            MetaSearcher::LocationUpdateTask task{
                .location_id = location_info.location_ids[block_key_idx],
                .new_status = CacheLocationStatus::CLS_SERVING,
            };
            task.spec_checksums.reserve(options.checksum_batches.size());
            for (auto &batch : options.checksum_batches) {
                task.spec_checksums.push_back({batch.location_spec_name, std::move(batch.checksums[block_key_idx])});
            }
            success_batch_update_tasks.emplace_back();
            success_batch_update_tasks.back().push_back(std::move(task));
        } else {
            // failed
            failed_del_request.block_keys.push_back(location_info.keys[block_key_idx]);
            failed_del_request.location_ids.push_back({location_info.location_ids[block_key_idx]});
        }
    }

    ErrorCode ec = ErrorCode::EC_OK;
    KVCM_METRICS_COLLECTOR_SET_METRICS(
        service_metrics_collector, manager, request_key_count, success_batch_keys.size());
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_BEGIN(service_metrics_collector, ManagerBatchUpdateLocation);
    std::vector<std::vector<ErrorCode>> out_batch_results;
    if (!success_batch_keys.empty()) {
        ec = meta_searcher->BatchUpdateLocationStatus(
            request_context, success_batch_keys, success_batch_update_tasks, out_batch_results);
        if (ec != EC_OK) {
            std::string detail_ec_str = MetaSearcher::BatchErrorCodeToStr(out_batch_results);
            PREFIX_LOG(WARN, "update location status failed, ec: %d, ec_batches: %s", ec, detail_ec_str.c_str());
            // A local capacity refusal happens before mutation. The session
            // was consumed, so hand these exact IDs to the abort path. Never
            // infer non-publication from an aggregate or a timeout.
            if (out_batch_results.size() == success_batch_keys.size()) {
                size_t refused = 0;
                for (size_t i = 0; i < out_batch_results.size(); ++i) {
                    const auto &row = out_batch_results[i];
                    if (row.size() == 1 && row.front() == EC_NOSPC) {
                        ++refused;
                        failed_del_request.block_keys.push_back(success_batch_keys[i]);
                        failed_del_request.location_ids.push_back({success_batch_location_ids[i]});
                    }
                }
                if (ec == EC_ERROR && refused == success_batch_keys.size()) {
                    ec = EC_NOSPC;
                }
            }
        }
    }
    KVCM_METRICS_COLLECTOR_CHRONO_MARK_END(service_metrics_collector, ManagerBatchUpdateLocation);

    // 多层存储 Mark 消费完成：仅当本次 target location 成功 SERVING 后，按配置策略清标。
    // 仅处理启用了 tiered migration（配置了 migration_strategies）的 instance group，与
    // FilterWriteCache 的 mark 消费入口保持对称；非分层 group 无 mark 可清（admin 旁路打的标由 timeout 兜底）。
    const auto instance_info = registry_manager_->GetInstanceInfo(request_context, instance_id);
    if (!success_batch_keys.empty() && IsTieredMigrationEnabled(request_context, registry_manager_, instance_info)) {
        KeyVector mark_candidate_keys;
        std::vector<std::string> mark_candidate_location_ids;
        for (size_t i = 0; i < success_batch_keys.size(); ++i) {
            if (i >= out_batch_results.size() || out_batch_results[i].empty() ||
                out_batch_results[i][0] != ErrorCode::EC_OK) {
                continue;
            }
            mark_candidate_keys.push_back(success_batch_keys[i]);
            mark_candidate_location_ids.push_back(success_batch_location_ids[i]);
        }
        if (!mark_candidate_keys.empty()) {
            std::vector<MigrationManager::MarkQueryResult> tiered_targets;
            const auto mark_query_ec =
                migration_manager_->BatchGetTieredWriteTargets(instance_id, mark_candidate_keys, tiered_targets);
            if (mark_query_ec != EC_OK) {
                PREFIX_LOG(WARN,
                           "tiered mark query partially failed after write, ec %d; valid keys will still be cleared",
                           mark_query_ec);
            }
            std::vector<CacheLocationMap> loc_maps;
            static const BlockMask empty_block_mask = static_cast<size_t>(0);
            const auto get_loc_ec =
                meta_searcher->BatchGetLocation(request_context, mark_candidate_keys, empty_block_mask, loc_maps);
            if (get_loc_ec == EC_OK && loc_maps.size() == mark_candidate_keys.size()) {
                for (size_t i = 0; i < mark_candidate_keys.size(); ++i) {
                    if (i >= tiered_targets.size() || !tiered_targets[i].HasValidMark()) {
                        continue;
                    }
                    const auto *loc = FindLocationById(loc_maps[i], mark_candidate_location_ids[i]);
                    if (loc == nullptr || loc->status() != CacheLocationStatus::CLS_SERVING ||
                        !LocationHasSpecOnStorage(*loc, tiered_targets[i].target)) {
                        continue;
                    }
                    const auto clear_policy =
                        GetMigrationMarkClearPolicy(request_context, registry_manager_, instance_info);
                    if (clear_policy == MigrationMarkClearPolicy::CLEAR_ON_NEXT_WRITE_SUCCESS ||
                        (clear_policy == MigrationMarkClearPolicy::CLEAR_ON_FULL_BLOCK_COVERED &&
                         LocationsCoverFullBlockOnStorage(loc_maps[i], tiered_targets[i].target, instance_info))) {
                        // 按 target+deadline 条件清除，避免清掉后续同 block 新 mark。
                        migration_manager_->ClearTieredWriteMarkIfMatch(instance_id,
                                                                        mark_candidate_keys[i],
                                                                        tiered_targets[i].target,
                                                                        tiered_targets[i].deadline_ms);
                    }
                }
            } else {
                PREFIX_LOG(
                    WARN,
                    "skip tiered mark clear because reloading finished locations failed, ec %d, got %zu, want %zu",
                    get_loc_ec,
                    loc_maps.size(),
                    mark_candidate_keys.size());
            }
        }
    }

    if (!failed_del_request.block_keys.empty()) {
        reclaimer_task_supervisor_->Submit(request_context->trace_id(), std::move(failed_del_request));
        // no need to wait delete finish here
    }
    auto finish_write_event = std::make_shared<FinishWriteCacheEvent>(instance_id);
    finish_write_event->SetEventTriggerTime();
    finish_write_event->SetAddtionalArgs(write_session_id, success_block_mask);
    if (event_manager_) {
        event_manager_->Publish(finish_write_event);
    }
    return ec;
}

ErrorCode CacheManager::RemoveCache(RequestContext *request_context,
                                    const std::string &instance_id,
                                    const KeyVector &keys,
                                    const TokenIdsVector &tokens,
                                    const BlockMask &block_mask /*TODO*/) {
    SPAN_TRACER(request_context);
    const std::string &trace_id = request_context->trace_id();
    RETURN_IF_EC_NOT_OK(CheckFixedBlockInstance(request_context, instance_id));
    assert(schedule_plan_executor_);
    if (keys.empty() && tokens.empty()) {
        RETURN_IF_EC_NOT_OK_WITH_LOG(WARN, EC_BADARGS, "remove cache failed: empty input");
    }
    CacheMetaDelRequest request;
    request.instance_id = instance_id;
    if (!keys.empty()) {
        request.block_keys = keys;
    } else {
        auto [ec, block_size] = GetBlockSize(request_context, instance_id);
        RETURN_IF_EC_NOT_OK_WITH_LOG(WARN, ec, "remove cache failed");
        auto gen_keys = GenKeyVector(tokens, block_size);
        request.block_keys = std::move(gen_keys);
    }
    return reclaimer_task_supervisor_->Submit(trace_id, std::move(request));
}

ErrorCode CacheManager::TrimCache(RequestContext *request_context,
                                  const std::string &instance_id,
                                  const proto::meta::TrimStrategy &trim_strategy,
                                  std::int32_t begin_ts,
                                  std::int32_t end_ts) const noexcept {
    SPAN_TRACER(request_context);
    const std::string &trace_id = request_context->trace_id();

    if (trim_strategy != proto::meta::TS_REMOVE_ALL_CACHE) {
        PREFIX_LOG(WARN, "trim strategy not implemented");
        return ErrorCode::EC_UNIMPLEMENTED;
    }

    const auto meta_indexer = meta_indexer_manager_->GetMetaIndexer(instance_id);
    if (meta_indexer == nullptr) {
        PREFIX_LOG(WARN, "meta indexer is nullptr");
        return ErrorCode::EC_INSTANCE_NOT_EXIST;
    }

    return TrimCacheWithIndexer(request_context, instance_id, meta_indexer, false);
}

ErrorCode CacheManager::TrimCacheWithIndexer(RequestContext *request_context,
                                             const std::string &instance_id,
                                             const std::shared_ptr<MetaIndexer> &meta_indexer,
                                             bool detached_indexer) const noexcept {
    const std::string &trace_id = request_context->trace_id();
    RETURN_IF_EC_NOT_OK(CheckFixedBlockInstance(request_context, instance_id));

    const auto primary_epoch = CapturePrimaryEpoch();
    // A Trim keeps its original submission window across all pages, even during a group update.
    const auto &admission = schedule_plan_executor_->Deletes();
    bool adaptive = false;
    ReclaimScale scale;
    if (!detached_indexer) {
        const auto group =
            registry_manager_->GetInstanceGroupConfig(registry_manager_->GetInstanceGroupName(instance_id));
        adaptive = group ? group->adaptive_reclaim_enabled() : true;
        scale = ReclaimWindowScale(group.get());
    }
    constexpr std::size_t limit = 256;
    const auto generation = admission.Generation();
    std::deque<std::future<PlanExecuteResult>> inflight;
    bool has_error = false;
    bool stop_submit = false;
    std::string cursor = SCAN_BASE_CURSOR;
    do {
        if (!PrimaryEpochIsCurrent(primary_epoch) || (!detached_indexer && !admission.Accepting(generation))) {
            has_error = true;
            break;
        }
        std::string next_cursor;

        CacheMetaDelRequest request;
        request.instance_id = instance_id;

        if (const ErrorCode ec = meta_indexer->Scan(request_context, cursor, limit, next_cursor, request.block_keys);
            ec != ErrorCode::EC_OK) {
            // TODO (rui): cache reclaimer should reclaim the dangling blocks
            PREFIX_LOG(WARN, "trim cache scan failed, ec[%d]", ec);
            has_error = true;
            break;
        }

        if (!request.block_keys.empty()) {
            auto collect_fixed = [&](std::future<PlanExecuteResult> future) {
                inflight.push_back(std::move(future));
                if (inflight.size() < 2 * schedule_plan_executor_->GetWorkerCount()) {
                    return true;
                }
                const bool stop = CollectTrimResult(std::move(inflight.front()), trace_id, instance_id, has_error);
                inflight.pop_front();
                return !stop;
            };
            if (detached_indexer) {
                // RemoveInstance owns the detached indexer and cannot revalidate it through the registry.
                stop_submit = !collect_fixed(schedule_plan_executor_->Submit(request, meta_indexer));
            } else {
                auto collect = [&](std::future<PlanExecuteResult> future) {
                    if (!adaptive) {
                        return collect_fixed(std::move(future));
                    }
                    inflight.push_back(std::move(future));
                    bool keep_going = true;
                    for (auto it = inflight.begin(); it != inflight.end();) {
                        if (it->wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
                            ++it;
                            continue;
                        }
                        if (CollectTrimResult(std::move(*it), trace_id, instance_id, has_error)) {
                            keep_going = false;
                        }
                        it = inflight.erase(it);
                    }
                    return keep_going;
                };
                if (schedule_plan_executor_->SubmitTrimPage(
                        request_context, request, meta_indexer, generation, collect, scale, adaptive) != EC_OK) {
                    has_error = true;
                    stop_submit = true;
                }
            }
        }
        cursor = std::move(next_cursor);
    } while (!stop_submit && cursor != SCAN_BASE_CURSOR);

    while (!inflight.empty()) {
        CollectTrimResult(std::move(inflight.front()), trace_id, instance_id, has_error);
        inflight.pop_front();
    }

    const bool synced = meta_indexer->SyncAll();
    if (!synced) {
        PREFIX_LOG(WARN, "trim cache metadata sync failed");
    }
    if (has_error || !synced || !PrimaryEpochIsCurrent(primary_epoch) ||
        (!detached_indexer && !admission.Accepting(generation))) {
        return EC_ERROR;
    }

    return meta_indexer->TrimResidues(request_context, limit);
}
void CacheManager::PauseReclaimer() {
    if (schedule_plan_executor_) {
        schedule_plan_executor_->Deletes().SetPaused(true);
    }
    if (cache_reclaimer_) {
        cache_reclaimer_->Pause();
    }
    if (write_location_manager_) {
        write_location_manager_->SetExpirationPaused(true);
    }
}
void CacheManager::ResumeReclaimer() {
    if (schedule_plan_executor_) {
        schedule_plan_executor_->Deletes().SetPaused(false);
    }
    if (cache_reclaimer_) {
        cache_reclaimer_->Resume();
    }
    if (write_location_manager_) {
        write_location_manager_->SetExpirationPaused(false);
    }
}

void CacheManager::SetCleanupDrainTimeoutMs(int64_t timeout_ms) noexcept {
    cleanup_drain_timeout_ms_.store(std::max<int64_t>(0, timeout_ms), std::memory_order_relaxed);
}

int64_t CacheManager::GetCleanupDrainTimeoutMs() const noexcept {
    return cleanup_drain_timeout_ms_.load(std::memory_order_relaxed);
}

ErrorCode CacheManager::StartCacheGarbageCollector() {
    return cache_garbage_collector_ ? cache_garbage_collector_->Start() : EC_ERROR;
}

void CacheManager::RequestStopCacheGarbageCollector() {
    if (cache_garbage_collector_) {
        cache_garbage_collector_->RequestStop();
    }
}

void CacheManager::JoinCacheGarbageCollector() {
    if (cache_garbage_collector_) {
        cache_garbage_collector_->Join();
    }
}

void CacheManager::StartMigrationManager() { migration_manager_->Start(); }
void CacheManager::StopMigrationManager() { migration_manager_->Stop(); }
// 两个 facade 都做空指针保护：Init 失败时 leader 回调仍可能被触发。
void CacheManager::StartReplicationTrigger() {
    if (replication_trigger_) {
        replication_trigger_->Start();
    }
}
void CacheManager::StopReplicationTrigger() {
    if (replication_trigger_) {
        replication_trigger_->Stop();
    }
}

void CacheManager::SetPrimaryEpochProvider(PrimaryEpochGuard::Provider provider) {
    primary_epoch_guard_->SetProvider(std::move(provider));
}

uint64_t CacheManager::CapturePrimaryEpoch() const noexcept { return primary_epoch_guard_->Capture(); }

bool CacheManager::PrimaryEpochIsCurrent(uint64_t epoch) const noexcept {
    return primary_epoch_guard_->IsCurrent(epoch);
}

bool CacheManager::SetPrimaryTasksPaused(bool paused) {
    const bool expiration_idle = write_location_manager_->SetExpirationPaused(paused);
    const bool workers_idle = schedule_plan_executor_->SetWorkersPaused(paused);
    return expiration_idle && workers_idle;
}

void CacheManager::StopPrimaryCallbacks() {
    StopRecoverRetryLoop();
    ClearEventCleanupCallbacks();
    DeactivateEventCleanupCallbacks();
    if (write_location_manager_) {
        write_location_manager_->Stop();
    }
}

ErrorCode CacheManager::ResumePrimaryCallbacks() {
    try {
        if (!write_location_manager_) {
            return EC_ERROR;
        }
        write_location_manager_->Stop();
        write_location_manager_->ClearSessionsWithoutCallbacks();
        write_location_manager_->Start();
        ActivateEventCleanupCallbacks();
        return EC_OK;
    } catch (...) {
        return EC_ERROR;
    }
}

CacheManager::MigrateCacheResult CacheManager::MigrateCache(RequestContext *request_context,
                                                            const std::string &trace_id,
                                                            const std::string &instance_id,
                                                            const std::string &src_name,
                                                            const std::string &dst_name,
                                                            bool do_copy,
                                                            bool do_mark,
                                                            const std::vector<int64_t> &explicit_block_keys,
                                                            int64_t sample_count) {
    // 薄 facade：只做前置校验（依赖、instance、target storage 和 migration strategy），
    // 迁移编排（候选/meta/admission/dispatch/计数）下沉 MigrationManager::MigrateCache。
    MigrateCacheResult result;

    if (migration_manager_ == nullptr || meta_indexer_manager_ == nullptr) {
        result.ec = EC_ERROR;
        result.message = "migration manager not available";
        return result;
    }
    if (const auto ec = CheckFixedBlockInstance(request_context, instance_id); ec != EC_OK) {
        result.ec = ec;
        result.message = kKvMetaApiRequired;
        return result;
    }
    // instance 存在性前置（保持错误优先级：instance → target storage → migration strategy）。
    auto meta_indexer = meta_indexer_manager_->GetMetaIndexer(instance_id);
    if (meta_indexer == nullptr) {
        result.ec = EC_INSTANCE_NOT_EXIST;
        result.message = "instance not found: " + instance_id;
        return result;
    }

    // target storage 必须已注册：COPY 需在其上分配空间，MARK 需要它可被写路径满足。
    // 否则会静默降级（写回落热层）并留下永不被满足的 mark。上层直接拒绝，避免误导性的 accepted。
    {
        auto data_storage_manager = registry_manager_->data_storage_manager();
        if (data_storage_manager == nullptr || data_storage_manager->GetDataStorageBackend(dst_name) == nullptr) {
            result.ec = EC_BADARGS;
            result.message = "target storage not registered: " + dst_name;
            return result;
        }
    }

    // Admin Copy 与 Reclaimer 共享 instance group 级并发上限。这里取得 group 配置并传给
    // MigrationManager；最终的原子检查在 BatchSubmit 内完成，避免并发入口的 TOCTOU。
    const auto group_name = registry_manager_->GetInstanceGroupName(instance_id);
    auto [group_ec, instance_group] = registry_manager_->GetInstanceGroup(request_context, group_name);
    if (group_ec != EC_OK || instance_group == nullptr || instance_group->cache_config() == nullptr) {
        result.ec = group_ec == EC_OK ? EC_BADARGS : group_ec;
        result.message = "instance group or cache config not found: " + group_name;
        return result;
    }
    const auto cache_config = instance_group->cache_config();
    const auto configured_copy_concurrency = cache_config->effective_migration_copy_max_concurrency();
    const std::size_t copy_max_concurrency =
        configured_copy_concurrency > 0 ? static_cast<std::size_t>(configured_copy_concurrency) : 0;
    int64_t mark_timeout_ms = MigrationMarkMethod::kDefaultTimeoutMs;

    // IsTieredMigrationEnabled 以“group 至少有一条 migration strategy”作为写路径消费 Mark 的
    // group 级开关，因此无 strategy 时打标会成为“成功的 no-op”，这里直接拒绝。Admin 显式 target
    // 不受 strategy route 约束；精确匹配到 enabled Mark route 只影响下方 timeout 的选择。
    if (do_mark) {
        const bool has_migration_strategy = !cache_config->migration_strategies().empty();
        if (!has_migration_strategy) {
            result.ec = EC_BADARGS;
            result.message = "MARK/BOTH requires a migration strategy configured on the instance group: " + instance_id;
            return result;
        }

        // Admin 保留显式指定任意已注册 target 的能力。精确匹配到启用 Mark 的 strategy 时复用其
        // timeout；没有匹配 route 时仍允许迁移，并使用默认 timeout。
        for (const auto &strategy : cache_config->migration_strategies()) {
            if (strategy != nullptr && strategy->source_storage_name() == src_name &&
                strategy->target_storage_name() == dst_name && strategy->methods().mark().enabled()) {
                mark_timeout_ms = strategy->methods().mark().timeout_ms();
                break;
            }
        }
    }

    // 前置通过 → 委派编排。meta_indexer 已取得并校验，直接传入避免二次查找。
    const auto domain = migration_manager_->MigrateCache(request_context,
                                                         trace_id,
                                                         group_name,
                                                         instance_id,
                                                         meta_indexer,
                                                         src_name,
                                                         dst_name,
                                                         do_copy,
                                                         do_mark,
                                                         explicit_block_keys,
                                                         sample_count,
                                                         copy_max_concurrency,
                                                         mark_timeout_ms);
    result.ec = domain.ec;
    result.accepted = domain.accepted;
    result.rejected = domain.rejected;
    result.message = domain.message;
    return result;
}

void CacheManager::FilterLocationSpecByName(CacheLocationVector &locations,
                                            const std::vector<std::string> &location_spec_names) {
    if (location_spec_names.empty()) {
        return;
    }

    const std::unordered_set<std::string> names_set(location_spec_names.begin(), location_spec_names.end());
    for (auto &loc_ptr : locations) {
        if (!loc_ptr) {
            continue;
        }
        std::vector<LocationSpec> new_specs;
        new_specs.reserve(loc_ptr->SpecCount());
        for (size_t i = 0; i < loc_ptr->SpecCount(); ++i) {
            if (names_set.count(loc_ptr->SpecName(i)) == 0) {
                continue;
            }
            new_specs.push_back(loc_ptr->CopyLocationSpec(i));
        }
        auto new_loc = std::make_shared<CacheLocation>(loc_ptr->CloneMetadataWithoutSpecs());
        new_loc->set_location_specs(std::move(new_specs));
        new_loc->set_spec_size(new_loc->SpecCount());
        loc_ptr = std::move(new_loc);
    }
}

ErrorCode CacheManager::CheckLocationSpecGroupNames(RequestContext *request_context,
                                                    const std::string &instance_id,
                                                    size_t key_count,
                                                    const std::vector<std::string> &location_spec_group_names) {
    const std::string &trace_id = request_context->trace_id();
    if (key_count != location_spec_group_names.size()) {
        PREFIX_LOG(WARN,
                   "location_spec_group_names size not match, expect[%zu], real[%zu]",
                   key_count,
                   location_spec_group_names.size());
        return EC_ERROR;
    }
    auto instance_info = registry_manager_->GetInstanceInfo(request_context, instance_id);
    if (!instance_info) {
        return EC_OK;
    }
    const auto &groups = instance_info->location_spec_groups();
    std::set<std::string_view> checked;
    for (const auto &group_name : location_spec_group_names) {
        if (group_name.empty() || !checked.insert(group_name).second) {
            continue;
        }
        auto it = std::lower_bound(
            groups.begin(), groups.end(), group_name, [](const LocationSpecGroup &g, const std::string_view &name) {
                return g.name() < name;
            });
        if (it == groups.end() || it->name() != group_name) {
            PREFIX_LOG(WARN, "location_spec_group_name [%s] not found in registered groups", group_name.c_str());
            return EC_BADARGS;
        }
    }
    return EC_OK;
}

ErrorCode CacheManager::FilterWriteCache(RequestContext *request_context,
                                         const std::string &instance_id,
                                         MetaSearcher *meta_searcher,
                                         const KeyVector &keys,
                                         KeyVector &new_keys,
                                         const std::vector<std::string> &location_spec_group_names,
                                         std::vector<std::string_view> &new_location_spec_group_names,
                                         BlockMask &block_mask,
                                         int32_t min_replica_count,
                                         std::vector<std::string> &new_keys_tiered_targets,
                                         std::optional<DataStorageType> target_storage_type,
                                         const std::vector<DataStorageType> &excluded_storage_types,
                                         ExistingKeyMetaRefresh *refresh,
                                         PartWriteAdmission *admission) {
    if (target_storage_type || !excluded_storage_types.empty() || min_replica_count > 1 ||
        (admission && !location_spec_group_names.empty())) {
        return FilterWriteCacheWithMinReplica(request_context,
                                              instance_id,
                                              meta_searcher,
                                              keys,
                                              new_keys,
                                              location_spec_group_names,
                                              new_location_spec_group_names,
                                              block_mask,
                                              std::max(1, min_replica_count),
                                              new_keys_tiered_targets,
                                              target_storage_type,
                                              excluded_storage_types,
                                              refresh,
                                              admission);
    }
    SPAN_TRACER(request_context);
    const std::string &trace_id = request_context->trace_id();
    static const BlockMask empty_block_mask = static_cast<size_t>(0);
    const auto instance_info = registry_manager_->GetInstanceInfo(request_context, instance_id);
    const bool tiered_migration_enabled = IsTieredMigrationEnabled(request_context, registry_manager_, instance_info);
    const auto all_spec_names = BuildAllLocationSpecNames(instance_info);
    BlockMaskVector skip_write_flags(keys.size());
    if (admission && all_spec_names.size() == 1) {
        // With one registered spec, omitting the group still requests that part.
        admission->Claim(
            keys, std::vector<const std::vector<std::string> *>(keys.size(), &all_spec_names), skip_write_flags);
    }
    std::vector<CacheLocationMap> location_maps;
    auto ec = meta_searcher->BatchGetLocation(request_context, keys, empty_block_mask, location_maps);
    RETURN_IF_EC_NOT_OK_WITH_LOG(WARN, ec, "BatchGetLocation failed");
    assert(keys.size() == location_maps.size());
    auto policy = genSelectLocationPolicy(request_context,
                                          instance_id,
                                          /*allow_unavailable_storages=*/false,
                                          /*for_read=*/false);
    if (!policy) {
        return EC_ERROR;
    }

    const auto event_check_loc_data_exist = GetRequestCheckLocDataExistFunc(instance_id);
    const auto storage_manager = registry_manager_ ? registry_manager_->data_storage_manager() : nullptr;
    const auto storage_exist_result = CheckOrdinaryServingLocationsExist(
        storage_manager.get(), location_maps, [](const CacheLocation &) { return true; });
    const CheckLocDataExistFunc check_loc_data_exist =
        MakePrecheckedWriteLocDataExistFunc(event_check_loc_data_exist, storage_exist_result);
    const auto submit_del_req = GetSubmitDelReqFunc(instance_id);
    KeyVector prune_keys;
    std::vector<std::vector<std::string>> prune_loc_ids_vec;
    std::vector<std::vector<std::string>> prune_loc_values_vec;

    auto requestedSpecNames = [&](size_t i) -> const std::vector<std::string> * {
        if (!instance_info || i >= location_spec_group_names.size() || location_spec_group_names[i].empty()) {
            return nullptr;
        }
        const auto &groups = instance_info->location_spec_groups();
        auto it =
            std::lower_bound(groups.begin(),
                             groups.end(),
                             location_spec_group_names[i],
                             [](const LocationSpecGroup &g, const std::string_view &name) { return g.name() < name; });
        if (it == groups.end() || it->name() != location_spec_group_names[i]) {
            return nullptr;
        }
        return &it->spec_names();
    };
    auto existsForWrite =
        [&](size_t i, const CacheLocationMap &m, std::vector<std::string> &out_prune_loc_ids) -> bool {
        const auto *spec_names = requestedSpecNames(i);
        if (spec_names == nullptr) {
            return policy->ExistsForWrite(m, check_loc_data_exist, out_prune_loc_ids);
        }
        return policy->ExistsForWrite(m, *spec_names, check_loc_data_exist, out_prune_loc_ids);
    };

    // Single pass: decide whether each block can skip this write.
    // 多层存储 Mark 消费：批量预取各 block 的冷层目标（一次元数据读，避免逐块往返）。
    // 命中（target 非空）时仅在目标冷 storage 尚无 SERVING/WRITING 副本时纳入待写集合，
    // 并记录其目标冷 storage，由 GenWriteLocation 按 block 路由到冷层。
    std::vector<std::string> tiered_target_per_key(location_maps.size());
    if (tiered_migration_enabled) {
        std::vector<MigrationManager::MarkQueryResult> mark_results;
        const auto mark_query_ec = migration_manager_->BatchGetTieredWriteTargets(instance_id, keys, mark_results);
        if (mark_query_ec != EC_OK) {
            PREFIX_LOG(WARN,
                       "tiered mark query partially failed, ec %d; failed keys use ordinary write policy",
                       mark_query_ec);
        }
        ResolveUsableTieredWriteTargets(request_context,
                                        instance_id,
                                        instance_info->instance_group_name(),
                                        keys,
                                        mark_results,
                                        registry_manager_->data_storage_manager(),
                                        data_storage_selector_,
                                        migration_manager_,
                                        tiered_target_per_key);
    }
    for (size_t i = 0; i < location_maps.size(); ++i) {
        if (skip_write_flags[i]) {
            continue;
        }
        std::vector<std::string> unavailable_loc_ids;
        skip_write_flags[i] = existsForWrite(i, location_maps[i], unavailable_loc_ids);
        std::vector<std::string> confirmed_prune_values;
        auto confirmed_prune_loc_ids = FilterConfirmedMissingPruneIds(
            location_maps[i], unavailable_loc_ids, storage_exist_result, &confirmed_prune_values);
        if (!confirmed_prune_loc_ids.empty()) {
            prune_keys.emplace_back(keys[i]);
            prune_loc_values_vec.emplace_back(std::move(confirmed_prune_values));
            prune_loc_ids_vec.emplace_back(std::move(confirmed_prune_loc_ids));
        }
        if (!tiered_target_per_key[i].empty()) {
            const auto *spec_names = requestedSpecNames(i);
            if (spec_names == nullptr && !all_spec_names.empty()) {
                spec_names = &all_spec_names;
            }
            skip_write_flags[i] =
                spec_names == nullptr
                    ? HasServingOrWritingLocOnStorage(
                          location_maps[i], tiered_target_per_key[i], {}, unavailable_loc_ids)
                    : HasServingOrWritingLocOnStorage(
                          location_maps[i], tiered_target_per_key[i], *spec_names, unavailable_loc_ids);
        }
    }
    if (refresh) {
        refresh->Collect(keys, location_maps);
    }
    if (!prune_keys.empty() && submit_del_req) {
        submit_del_req(prune_keys, prune_loc_ids_vec, prune_loc_values_vec, false);
    }

    // Find the first write and check whether all blocks that need writing form a suffix.
    size_t first_write_idx = location_maps.size();
    bool writes_form_suffix = true;
    for (size_t i = 0; i < location_maps.size(); ++i) {
        if (!skip_write_flags[i]) {
            if (first_write_idx == location_maps.size()) {
                first_write_idx = i;
            }
        } else if (first_write_idx != location_maps.size()) {
            // Found a skipped block after a block that needs writing, so writes do not form a suffix.
            writes_form_suffix = false;
            break;
        }
    }
    if (writes_form_suffix) {
        block_mask = static_cast<BlockMaskOffset>(first_write_idx);
        new_keys.insert(new_keys.end(), keys.begin() + first_write_idx, keys.end());
        new_keys_tiered_targets.insert(new_keys_tiered_targets.end(),
                                       tiered_target_per_key.begin() + first_write_idx,
                                       tiered_target_per_key.end());
        if (!location_spec_group_names.empty()) {
            new_location_spec_group_names.insert(new_location_spec_group_names.end(),
                                                 location_spec_group_names.begin() + first_write_idx,
                                                 location_spec_group_names.end());
        }
        return EC_OK;
    }
    block_mask = BlockMaskVector(location_maps.size(), false);
    for (size_t i = 0; i < location_maps.size(); ++i) {
        if (skip_write_flags[i]) {
            std::get<BlockMaskVector>(block_mask)[i] = true;
        } else {
            new_keys.push_back(keys[i]);
            new_keys_tiered_targets.push_back(tiered_target_per_key[i]);
            if (!location_spec_group_names.empty()) {
                new_location_spec_group_names.push_back(location_spec_group_names[i]);
            }
        }
    }
    return EC_OK;
}

ErrorCode CacheManager::FilterWriteCacheWithMinReplica(RequestContext *request_context,
                                                       const std::string &instance_id,
                                                       MetaSearcher *meta_searcher,
                                                       const KeyVector &keys,
                                                       KeyVector &new_keys,
                                                       const std::vector<std::string> &location_spec_group_names,
                                                       std::vector<std::string_view> &new_location_spec_group_names,
                                                       BlockMask &block_mask,
                                                       int32_t min_replica_count,
                                                       std::vector<std::string> &new_keys_tiered_targets,
                                                       std::optional<DataStorageType> target_storage_type,
                                                       const std::vector<DataStorageType> &excluded_storage_types,
                                                       ExistingKeyMetaRefresh *refresh,
                                                       PartWriteAdmission *admission) {
    SPAN_TRACER(request_context);
    const std::string &trace_id = request_context->trace_id();
    static const BlockMask empty_block_mask = static_cast<size_t>(0);
    // Resolve once before reading the index. Two different group names can
    // refer to the same part. Keep the owning instance alive for the batch.
    const auto instance_info = registry_manager_->GetInstanceInfo(request_context, instance_id);
    const auto all_spec_names = BuildAllLocationSpecNames(instance_info);
    static const std::vector<std::string> empty_spec_names;
    std::vector<const std::vector<std::string> *> specs_by_slot;
    BlockMaskVector skip_write_flags(keys.size());
    if (instance_info && !location_spec_group_names.empty()) {
        const auto &groups = instance_info->location_spec_groups();
        specs_by_slot.assign(keys.size(), &empty_spec_names);
        for (size_t i = 0; i < keys.size() && i < location_spec_group_names.size(); ++i) {
            const auto &name = location_spec_group_names[i];
            if (name.empty()) {
                continue;
            }
            const auto it = std::lower_bound(
                groups.begin(), groups.end(), name, [](const LocationSpecGroup &g, const std::string &n) {
                    return g.name() < n;
                });
            if (it != groups.end() && it->name() == name) {
                specs_by_slot[i] = &it->spec_names();
            }
        }
    } else if (admission && all_spec_names.size() == 1) {
        specs_by_slot.assign(keys.size(), &all_spec_names);
    }
    if (admission && !specs_by_slot.empty()) {
        admission->Claim(keys, specs_by_slot, skip_write_flags);
    }
    std::vector<CacheLocationMap> location_maps;
    auto ec = meta_searcher->BatchGetLocation(request_context, keys, empty_block_mask, location_maps);
    RETURN_IF_EC_NOT_OK_WITH_LOG(WARN, ec, "BatchGetLocation failed");
    assert(keys.size() == location_maps.size());
    auto policy = genSelectLocationPolicy(request_context,
                                          instance_id,
                                          /*allow_unavailable_storages=*/false,
                                          /*for_read=*/false);
    if (!policy) {
        return EC_ERROR;
    }

    auto *weight_policy = dynamic_cast<WeightSLPolicy *>(policy.get());
    const auto event_check_loc_data_exist = GetRequestCheckLocDataExistFunc(instance_id);
    const auto submit_del_req = GetSubmitDelReqFunc(instance_id);
    KeyVector prune_keys;
    std::vector<std::vector<std::string>> prune_loc_ids_vec;
    std::vector<std::vector<std::string>> prune_loc_values_vec;

    const bool tiered_migration_enabled =
        !target_storage_type && IsTieredMigrationEnabled(request_context, registry_manager_, instance_info);

    const auto excludes_type = [&](DataStorageType type) {
        return std::find(excluded_storage_types.begin(), excluded_storage_types.end(), type) !=
               excluded_storage_types.end();
    };
    const bool distinguish_hf3fs_types =
        (target_storage_type && ToBaseType(*target_storage_type) == DataStorageType::DATA_STORAGE_TYPE_HF3FS) ||
        (excludes_type(DataStorageType::DATA_STORAGE_TYPE_HF3FS) !=
         excludes_type(DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS));
    const bool filter_storage_types = target_storage_type.has_value() || !excluded_storage_types.empty();
    const auto isCountedLocation = [&](const CacheLocation &location) -> bool {
        if (!filter_storage_types) {
            return true;
        }
        const auto type = distinguish_hf3fs_types
                              ? GetReplicaStorageType(location, registry_manager_->data_storage_manager())
                              : std::optional<DataStorageType>{location.type()};
        return type && (!target_storage_type || *type == *target_storage_type) && !excludes_type(*type);
    };

    const auto storage_manager = registry_manager_ ? registry_manager_->data_storage_manager() : nullptr;
    const auto storage_exist_result =
        CheckOrdinaryServingLocationsExist(storage_manager.get(), location_maps, isCountedLocation);
    const CheckLocDataExistFunc check_loc_data_exist =
        MakePrecheckedWriteLocDataExistFunc(event_check_loc_data_exist, storage_exist_result);

    auto existsForWrite =
        [&](size_t i, const CacheLocationMap &m, std::vector<std::string> &out_prune_loc_ids) -> bool {
        const auto *spec_names = specs_by_slot.empty() ? &empty_spec_names : specs_by_slot[i];
        CacheLocationMap target_locations;
        const CacheLocationMap *counted_locations = &m;
        if (filter_storage_types) {
            for (const auto &[id, location] : m) {
                if (!location) {
                    continue;
                }
                if (isCountedLocation(*location)) {
                    target_locations.emplace(id, location);
                }
            }
            counted_locations = &target_locations;
        }
        if (weight_policy) {
            return weight_policy->ExistsForWriteWithMinCount(
                *counted_locations, min_replica_count, *spec_names, check_loc_data_exist, out_prune_loc_ids);
        }
        return policy->ExistsForWrite(*counted_locations, *spec_names, check_loc_data_exist, out_prune_loc_ids);
    };

    std::vector<std::string> tiered_target_per_key(location_maps.size());
    std::vector<std::string> tiered_target_to_write(location_maps.size());
    if (tiered_migration_enabled) {
        std::vector<MigrationManager::MarkQueryResult> mark_results;
        const auto mark_query_ec = migration_manager_->BatchGetTieredWriteTargets(instance_id, keys, mark_results);
        if (mark_query_ec != EC_OK) {
            PREFIX_LOG(WARN,
                       "tiered mark query partially failed, ec %d; failed keys use ordinary min-replica policy",
                       mark_query_ec);
        }
        ResolveUsableTieredWriteTargets(request_context,
                                        instance_id,
                                        instance_info->instance_group_name(),
                                        keys,
                                        mark_results,
                                        registry_manager_->data_storage_manager(),
                                        data_storage_selector_,
                                        migration_manager_,
                                        tiered_target_per_key);
    }
    // Exclusion applies to this request's destination, not to the persisted Mark.
    if (!excluded_storage_types.empty()) {
        const auto storage_manager = registry_manager_->data_storage_manager();
        for (auto &target : tiered_target_per_key) {
            if (target.empty()) {
                continue;
            }
            const auto backend = storage_manager->GetDataStorageBackend(target);
            if (backend && excludes_type(backend->GetStorageConfig().type())) {
                target.clear();
            }
        }
    }
    for (size_t i = 0; i < location_maps.size(); ++i) {
        if (skip_write_flags[i]) {
            continue;
        }
        std::vector<std::string> unavailable_loc_ids;
        skip_write_flags[i] = existsForWrite(i, location_maps[i], unavailable_loc_ids);
        std::vector<std::string> confirmed_prune_values;
        auto confirmed_prune_loc_ids = FilterConfirmedMissingPruneIds(
            location_maps[i], unavailable_loc_ids, storage_exist_result, &confirmed_prune_values);
        if (!confirmed_prune_loc_ids.empty()) {
            prune_keys.emplace_back(keys[i]);
            prune_loc_values_vec.emplace_back(std::move(confirmed_prune_values));
            prune_loc_ids_vec.emplace_back(std::move(confirmed_prune_loc_ids));
        }
        if (!tiered_target_per_key[i].empty()) {
            const auto *spec_names = specs_by_slot.empty() ? &empty_spec_names : specs_by_slot[i];
            if (spec_names->empty() && !all_spec_names.empty()) {
                spec_names = &all_spec_names;
            }
            const bool target_satisfied =
                spec_names->empty() ? HasServingOrWritingLocOnStorage(
                                          location_maps[i], tiered_target_per_key[i], {}, unavailable_loc_ids)
                                    : HasServingOrWritingLocOnStorage(
                                          location_maps[i], tiered_target_per_key[i], *spec_names, unavailable_loc_ids);
            if (!target_satisfied) {
                skip_write_flags[i] = false;
                tiered_target_to_write[i] = tiered_target_per_key[i];
            }
        }
    }
    if (refresh) {
        refresh->Collect(keys, location_maps);
    }
    if (!prune_keys.empty() && submit_del_req) {
        submit_del_req(prune_keys, prune_loc_ids_vec, prune_loc_values_vec, false);
    }

    size_t first_write_idx = location_maps.size();
    bool writes_form_suffix = true;
    for (size_t i = 0; i < location_maps.size(); ++i) {
        if (!skip_write_flags[i]) {
            if (first_write_idx == location_maps.size()) {
                first_write_idx = i;
            }
        } else if (first_write_idx != location_maps.size()) {
            writes_form_suffix = false;
            break;
        }
    }
    if (writes_form_suffix) {
        block_mask = static_cast<BlockMaskOffset>(first_write_idx);
        new_keys.insert(new_keys.end(), keys.begin() + first_write_idx, keys.end());
        new_keys_tiered_targets.insert(new_keys_tiered_targets.end(),
                                       tiered_target_to_write.begin() + first_write_idx,
                                       tiered_target_to_write.end());
        if (!location_spec_group_names.empty()) {
            new_location_spec_group_names.insert(new_location_spec_group_names.end(),
                                                 location_spec_group_names.begin() + first_write_idx,
                                                 location_spec_group_names.end());
        }
        return EC_OK;
    }
    block_mask = BlockMaskVector(location_maps.size(), false);
    for (size_t i = 0; i < location_maps.size(); ++i) {
        if (skip_write_flags[i]) {
            std::get<BlockMaskVector>(block_mask)[i] = true;
        } else {
            new_keys.push_back(keys[i]);
            new_keys_tiered_targets.push_back(tiered_target_to_write[i]);
            if (!location_spec_group_names.empty()) {
                new_location_spec_group_names.push_back(location_spec_group_names[i]);
            }
        }
    }
    return EC_OK;
}

ErrorCode
CacheManager::CreateInSingleBatch(RequestContext *request_context,
                                  const std::string &instance_id,
                                  const CacheManager::KeyVector &keys,
                                  const std::vector<std::string_view> &location_spec_group_names,
                                  const std::shared_ptr<const InstanceInfo> &instance_info,
                                  const std::shared_ptr<DataStorageManager> &data_storage_manager,
                                  const std::string &unique_name,
                                  std::vector<DataStorageUri> &allocated_uris,
                                  std::vector<std::vector<std::pair<size_t, const LocationSpecInfo *>>> &key_to_uris,
                                  bool &is_create_success,
                                  int64_t common_size) {
    SPAN_TRACER(request_context);
    const std::string &trace_id = request_context->trace_id();
    std::vector<std::string> merged_block_keys;
    std::vector<size_t> merged_keys_idx;
    std::vector<const LocationSpecInfo *> spec_info_mapping;
    merged_block_keys.reserve(instance_info->location_spec_infos().size() * keys.size());
    merged_keys_idx.reserve(instance_info->location_spec_infos().size() * keys.size());
    spec_info_mapping.reserve(instance_info->location_spec_infos().size() * keys.size());

    for (const auto &spec_info : instance_info->location_spec_infos()) {
        if (location_spec_group_names.empty()) {
            for (size_t i = 0; i < keys.size(); i++) {
                std::string block_key = instance_id + "/" + spec_info.name() + "/" + StringUtil::Uint64ToHex(keys[i]);
                merged_block_keys.push_back(block_key);
                merged_keys_idx.push_back(i);
                spec_info_mapping.push_back(&spec_info);
            }
        } else {
            for (size_t i = 0; i < keys.size(); i++) {
                auto [ec, found] = IsSpecNameInSpecGroup(trace_id,
                                                         instance_id,
                                                         spec_info.name(),
                                                         location_spec_group_names[i],
                                                         instance_info->location_spec_groups());
                RETURN_IF_EC_NOT_OK_WITH_LOG(WARN, ec, "IsSpecNameInSpecGroup failed");
                if (found) {
                    std::string block_key =
                        instance_id + "/" + spec_info.name() + "/" + StringUtil::Uint64ToHex(keys[i]);
                    merged_block_keys.push_back(block_key);
                    merged_keys_idx.push_back(i);
                    spec_info_mapping.push_back(&spec_info);
                }
            }
        }
    }

    std::vector<std::pair<ErrorCode, DataStorageUri>> results = data_storage_manager->Create(
        request_context, unique_name, merged_block_keys, common_size, []() { /* do nothing */ });

    for (size_t i = 0; i < results.size(); i++) {
        if (results[i].first == ErrorCode::EC_OK) {
            allocated_uris.push_back(results[i].second);
            if (i < merged_keys_idx.size()) {
                key_to_uris[merged_keys_idx[i]].push_back({allocated_uris.size() - 1, spec_info_mapping[i]});
            }
        }
    }
    // TODO: move check to another function
    if (results.size() != merged_block_keys.size()) {
        is_create_success = false;
        PREFIX_LOG(WARN,
                   "create data storage fail, results size:%ld, request size: %ld",
                   results.size(),
                   merged_block_keys.size());
    }
    for (auto &result : results) {
        if (result.first != ErrorCode::EC_OK) {
            is_create_success = false;
            PREFIX_LOG(WARN, "create data storage fail, ec_code: %d", result.first);
            break;
        }
    }
    return EC_OK;
}

ErrorCode CacheManager::CreateBySpec(RequestContext *request_context,
                                     const std::string &instance_id,
                                     const CacheManager::KeyVector &keys,
                                     const std::vector<std::string_view> &location_spec_group_names,
                                     const std::shared_ptr<const InstanceInfo> &instance_info,
                                     const std::shared_ptr<DataStorageManager> &data_storage_manager,
                                     const std::string &unique_name,
                                     std::vector<DataStorageUri> &allocated_uris,
                                     std::vector<std::vector<std::pair<size_t, const LocationSpecInfo *>>> &key_to_uris,
                                     bool &is_create_success) {
    // avoid use file across tp ranks
    SPAN_TRACER(request_context);
    const std::string &trace_id = request_context->trace_id();
    std::vector<DataStorageCreateRequest> requests;
    std::vector<std::vector<size_t>> request_keys_idx;
    std::vector<const LocationSpecInfo *> request_specs;
    for (const auto &spec_info : instance_info->location_spec_infos()) {
        std::vector<std::string> block_keys;
        std::vector<size_t> keys_idx;
        block_keys.reserve(keys.size());
        keys_idx.reserve(keys.size());
        if (location_spec_group_names.empty()) {
            for (size_t i = 0; i < keys.size(); i++) {
                std::string block_key = instance_id + "/" + spec_info.name() + "/" + StringUtil::Uint64ToHex(keys[i]);
                block_keys.push_back(block_key);
                keys_idx.push_back(i);
            }
        } else {
            for (size_t i = 0; i < keys.size(); i++) {
                auto [ec, found] = IsSpecNameInSpecGroup(trace_id,
                                                         instance_id,
                                                         spec_info.name(),
                                                         location_spec_group_names[i],
                                                         instance_info->location_spec_groups());
                RETURN_IF_EC_NOT_OK_WITH_LOG(WARN, ec, "IsSpecNameInSpecGroup failed");
                if (found) {
                    std::string block_key =
                        instance_id + "/" + spec_info.name() + "/" + StringUtil::Uint64ToHex(keys[i]);
                    block_keys.push_back(block_key);
                    keys_idx.push_back(i);
                }
            }
        }

        if (block_keys.empty()) {
            continue;
        }
        // Set the writer while building the group so the batch adapter can reuse the key vectors.
        requests.push_back(
            {std::move(block_keys), static_cast<size_t>(spec_info.size()), request_context->allocation_session_id()});
        request_keys_idx.push_back(std::move(keys_idx));
        request_specs.push_back(&spec_info);
    }
    if (requests.empty()) {
        return EC_OK;
    }

    const auto batch_results = data_storage_manager->CreateBatch(request_context, unique_name, requests, nullptr);
    if (batch_results.size() != requests.size()) {
        is_create_success = false;
        PREFIX_LOG(WARN,
                   "create data storage fail, batch results size:%zu, request size: %zu",
                   batch_results.size(),
                   requests.size());
    }
    // Inspect every response so parallel successes and excess returned URIs are
    // retained for rollback even when another request failed.
    for (size_t batch = 0; batch < batch_results.size(); ++batch) {
        const auto &results = batch_results[batch];
        for (size_t i = 0; i < results.size(); i++) {
            if (results[i].first == ErrorCode::EC_OK) {
                allocated_uris.push_back(results[i].second);
                if (batch < request_keys_idx.size() && i < request_keys_idx[batch].size()) {
                    key_to_uris[request_keys_idx[batch][i]].push_back(
                        {allocated_uris.size() - 1, request_specs[batch]});
                }
            }
        }
        if (batch < requests.size() && results.size() != requests[batch].keys.size()) {
            is_create_success = false;
            PREFIX_LOG(WARN,
                       "create data storage fail, results size:%zu, request size: %zu",
                       results.size(),
                       requests[batch].keys.size());
        }
        for (const auto &result : results) {
            if (result.first != ErrorCode::EC_OK) {
                is_create_success = false;
                PREFIX_LOG(WARN, "create data storage fail, ec_code: %d", result.first);
                break;
            }
        }
    }
    return EC_OK;
}

ErrorCode CacheManager::GenWriteLocationOnStorage(RequestContext *request_context,
                                                  const std::string &instance_id,
                                                  const CacheManager::KeyVector &keys,
                                                  const std::vector<std::string_view> &location_spec_group_names,
                                                  const std::shared_ptr<const InstanceInfo> &instance_info,
                                                  const std::shared_ptr<DataStorageManager> &data_storage_manager,
                                                  const std::string &storage_name,
                                                  DataStorageType storage_type,
                                                  CacheLocationVector &out_locations,
                                                  const std::vector<std::string_view> &cache_key_metas) {
    SPAN_TRACER(request_context);
    const std::string &trace_id = request_context->trace_id();

    if (!location_spec_group_names.empty() && location_spec_group_names.size() != keys.size()) {
        return EC_BADARGS;
    }

    if (keys.empty()) {
        return EC_OK;
    }

    const std::vector<LocationSpecInfo> &spec_infos = instance_info->location_spec_infos();
    const std::vector<uint32_t> spec_name_ids = ResolveSpecNameIds(spec_infos);
    std::vector<DataStorageUri> allocated_uris;
    allocated_uris.reserve(spec_infos.size() * keys.size());
    std::vector<std::vector<std::pair<size_t, const LocationSpecInfo *>>> key_to_uris(keys.size());
    bool is_create_success = true;

    const bool merge =
        spec_infos.empty() || std::all_of(spec_infos.begin() + 1, spec_infos.end(), [&](const LocationSpecInfo &spec) {
            return spec.size() == spec_infos.front().size();
        });
    const int64_t common_size = merge && !spec_infos.empty() ? spec_infos.front().size() : 0;

    if (merge) {
        auto ec = CreateInSingleBatch(request_context,
                                      instance_id,
                                      keys,
                                      location_spec_group_names,
                                      instance_info,
                                      data_storage_manager,
                                      storage_name,
                                      allocated_uris,
                                      key_to_uris,
                                      is_create_success,
                                      common_size);
        RETURN_IF_EC_NOT_OK_WITH_LOG(WARN, ec, "CreateInSingleBatch failed");
    } else {
        auto ec = CreateBySpec(request_context,
                               instance_id,
                               keys,
                               location_spec_group_names,
                               instance_info,
                               data_storage_manager,
                               storage_name,
                               allocated_uris,
                               key_to_uris,
                               is_create_success);
        RETURN_IF_EC_NOT_OK_WITH_LOG(WARN, ec, "CreateBySpec failed");
    }

    if (!is_create_success) {
        request_context->error_tracer()->AddErrorMsg("some internal error when GenWriteLocation");
        auto error_codes =
            data_storage_manager->Delete(request_context, storage_name, allocated_uris, []() { /* do nothing */ });
        for (size_t i = 0; i < error_codes.size(); i++) {
            if (i >= allocated_uris.size()) {
                PREFIX_LOG(WARN,
                           "wrong error code num from Delete, results size:%ld, request size: %ld",
                           error_codes.size(),
                           allocated_uris.size());
                break;
            }
            if (error_codes[i] != ErrorCode::EC_OK) {
                PREFIX_LOG(WARN,
                           "delete data uri failed, storage unique name: %s, uri: %s",
                           storage_name.c_str(),
                           allocated_uris[i].ToUriString().c_str());
            }
        }
        return EC_ERROR;
    }

    for (size_t i = 0; i < key_to_uris.size(); ++i) {
        const std::vector<std::pair<size_t, const LocationSpecInfo *>> &uris = key_to_uris[i];
        auto cache_location = std::make_shared<CacheLocation>();
        if (!cache_key_metas.empty()) {
            cache_location->set_cache_key_meta(cache_key_metas[i]);
        }
        cache_location->set_allocation_session_id(request_context->allocation_session_id());
        cache_location->set_type(storage_type);
        std::vector<LocationSpec> specs;
        specs.reserve(uris.size());
        for (const std::pair<size_t, const LocationSpecInfo *> &entry : uris) {
            const uint32_t name_id = spec_name_ids[entry.second - spec_infos.data()];
            specs.emplace_back(name_id, allocated_uris[entry.first].ToUriString());
        }
        cache_location->set_location_specs(std::move(specs));
        cache_location->set_spec_size(uris.size());
        out_locations.push_back(std::move(cache_location));
    }
    return EC_OK;
}

ErrorCode CacheManager::GenWriteLocation(RequestContext *request_context,
                                         const std::string &instance_id,
                                         const CacheManager::KeyVector &keys,
                                         const std::vector<std::string_view> &location_spec_group_names,
                                         const std::vector<std::string> &tiered_targets,
                                         CacheLocationVector &new_locations,
                                         std::optional<DataStorageType> target_storage_type,
                                         const std::vector<DataStorageType> &excluded_storage_types,
                                         const std::vector<std::string_view> &cache_key_metas) {
    SPAN_TRACER(request_context);
    const std::string &trace_id = request_context->trace_id();

    if (keys.empty()) {
        PREFIX_LOG(INFO, "new keys empty, no need to generate write location");
        return EC_OK;
    }

    auto data_storage_manager = registry_manager_->data_storage_manager();
    if (data_storage_manager == nullptr) {
        request_context->error_tracer()->AddErrorMsg("data storage manager not found");
        RETURN_IF_EC_NOT_OK_WITH_LOG(WARN, EC_ERROR, "data storage manager not found");
    }

    auto instance_info = registry_manager_->GetInstanceInfo(request_context, instance_id);
    if (instance_info == nullptr) {
        request_context->error_tracer()->AddErrorMsg("instance not found");
        RETURN_IF_EC_NOT_OK_WITH_LOG(WARN, EC_INSTANCE_NOT_EXIST, "instance not found");
    }

    // Filtering has removed pure hits. Check once for the remaining batch, including explicit tiered targets.
    if (RegistryManager::IndexWriteStopped(*instance_info)) {
        request_context->error_tracer()->AddErrorMsg("instance group index memory reached the stop-write watermark");
        return EC_OUT_OF_LIMIT;
    }

    // 按目标 storage 对 keys 分组：Mark 命中且目标 storage 存在 -> 路由到冷层；未命中 -> 默认 storage。
    // FilterWriteCache 已验证 target；若 backend 在两阶段之间消失，拒绝本次写并由重试重新过滤，
    // 不能 fallback 默认层，否则可能重复写一个原本已满足普通写条件的 block。
    const bool has_tiered = tiered_targets.size() == keys.size();
    std::map<std::string, std::vector<size_t>> indices_by_storage;
    std::map<std::string, DataStorageType> type_by_storage;
    std::vector<size_t> default_indices;
    for (size_t i = 0; i < keys.size(); ++i) {
        if (has_tiered && !tiered_targets[i].empty()) {
            const auto backend = data_storage_manager->GetDataStorageBackend(tiered_targets[i]);
            if (backend != nullptr) {
                indices_by_storage[tiered_targets[i]].push_back(i);
                type_by_storage[tiered_targets[i]] = backend->GetType();
                continue;
            }
            PREFIX_LOG(WARN,
                       "tiered target storage [%s] disappeared after filtering, reject write instead of falling "
                       "back to default storage",
                       tiered_targets[i].c_str());
            return EC_NOENT;
        }
        default_indices.push_back(i);
    }
    if (!default_indices.empty()) {
        const auto select_result = data_storage_selector_->SelectCacheWriteDataStorageBackend(
            request_context, instance_info->instance_group_name(), target_storage_type, excluded_storage_types);
        RETURN_IF_EC_NOT_OK_WITH_LOG(WARN, select_result.ec, "select storage backend failed");
        for (const auto idx : default_indices) {
            indices_by_storage[select_result.name].push_back(idx);
        }
        type_by_storage[select_result.name] = select_result.type;
    }

    // 输出与 keys 同序对齐（CacheLocationVector 为 shared_ptr 向量，先填空）
    new_locations.resize(keys.size());
    auto collect_location_uris = [&](const CacheLocationVector &locations,
                                     std::map<std::string, std::vector<DataStorageUri>> &uris_by_storage) {
        for (const auto &location : locations) {
            if (location == nullptr) {
                continue;
            }
            std::string scratch;
            for (size_t i = 0; i < location->SpecCount(); ++i) {
                const std::string_view text = location->SpecUriView(i, scratch);
                DataStorageUri uri(text);
                if (!uri.Valid() || uri.GetHostName().empty()) {
                    PREFIX_LOG(WARN, "skip rollback invalid generated uri: %s", std::string(text).c_str());
                    continue;
                }
                uris_by_storage[uri.GetHostName()].push_back(std::move(uri));
            }
        }
    };
    auto rollback_generated_locations = [&](const CacheLocationVector *extra_locations = nullptr) {
        std::map<std::string, std::vector<DataStorageUri>> uris_by_storage;
        collect_location_uris(new_locations, uris_by_storage);
        if (extra_locations != nullptr) {
            collect_location_uris(*extra_locations, uris_by_storage);
        }
        for (const auto &[storage_name, uris] : uris_by_storage) {
            const auto results =
                data_storage_manager->Delete(request_context, storage_name, uris, []() { /* do nothing */ });
            if (results.size() != uris.size()) {
                PREFIX_LOG(WARN,
                           "rollback generated locations on storage %s returned %zu results, request size %zu",
                           storage_name.c_str(),
                           results.size(),
                           uris.size());
            }
            for (const auto ec : results) {
                if (ec != EC_OK) {
                    PREFIX_LOG(
                        WARN, "rollback generated location on storage %s failed, ec %d", storage_name.c_str(), ec);
                }
            }
        }
        new_locations.clear();
    };
    const bool has_sgn = !location_spec_group_names.empty();
    for (const auto &[storage_name, indices] : indices_by_storage) {
        KeyVector sub_keys;
        std::vector<std::string_view> sub_sgn;
        std::vector<std::string_view> sub_key_metas;
        if (!cache_key_metas.empty()) {
            sub_key_metas.reserve(indices.size());
        }
        sub_keys.reserve(indices.size());
        if (has_sgn) {
            sub_sgn.reserve(indices.size());
        }
        for (size_t idx : indices) {
            sub_keys.push_back(keys[idx]);
            if (!cache_key_metas.empty()) {
                sub_key_metas.push_back(cache_key_metas[idx]);
            }
            if (has_sgn) {
                sub_sgn.push_back(location_spec_group_names[idx]);
            }
        }
        CacheLocationVector sub_locations;
        auto ec = GenWriteLocationOnStorage(request_context,
                                            instance_id,
                                            sub_keys,
                                            sub_sgn,
                                            instance_info,
                                            data_storage_manager,
                                            storage_name,
                                            type_by_storage[storage_name],
                                            sub_locations,
                                            sub_key_metas);
        if (ec != EC_OK) {
            rollback_generated_locations(&sub_locations);
            RETURN_IF_EC_NOT_OK_WITH_LOG(WARN, ec, "GenWriteLocationOnStorage failed");
        }
        if (sub_locations.size() != indices.size()) {
            PREFIX_LOG(WARN,
                       "sub_locations size %zu != indices size %zu for storage %s",
                       sub_locations.size(),
                       indices.size(),
                       storage_name.c_str());
            rollback_generated_locations(&sub_locations);
            return EC_ERROR;
        }
        for (size_t j = 0; j < indices.size(); ++j) {
            new_locations[indices[j]] = std::move(sub_locations[j]);
        }
    }
    return EC_OK;
}

void CacheManager::RecordWriteBytesForLocations(const CacheLocationVector &locations) {
    if (metrics_registry_ == nullptr) {
        return;
    }
    if (locations.empty()) {
        return;
    }
    auto data_storage_manager = registry_manager_->data_storage_manager();
    if (data_storage_manager == nullptr) {
        return;
    }
    std::map<std::string, std::uint64_t> bytes_by_storage;
    std::string cached_host;
    std::uint64_t *cached_bytes = nullptr;
    std::string scratch;
    for (const CacheLocationConstPtr &location : locations) {
        if (location == nullptr) {
            continue;
        }
        for (size_t i = 0; i < location->SpecCount(); ++i) {
            std::string_view host;
            std::uint64_t size = 0;
            const bool has_host = location->TryGetSpecHostName(i, host);
            const bool has_size = location->TryGetSpecSize(i, size);
            if (!has_host || !has_size) {
                const std::string_view uri_view = location->SpecUriView(i, scratch);
                if (!has_host && !StandardUri::ExtractHostName(uri_view, host)) {
                    continue;
                }
                if (!has_size) {
                    size = 0;
                    StandardUri::ExtractValidParamAs<std::uint64_t>(uri_view, "size", size);
                }
            }
            if (host.empty() || size == 0) {
                continue;
            }
            if (cached_bytes == nullptr || host != cached_host) {
                cached_host.assign(host.data(), host.size());
                cached_bytes = &bytes_by_storage[cached_host];
            }
            *cached_bytes += size;
        }
    }
    for (const auto &[unique_name, bytes] : bytes_by_storage) {
        data_storage_manager->RecordWriteBytes(unique_name, bytes);
    }
}

namespace {

std::shared_ptr<DataStorageBackend> LookupEventReportBackend(const std::shared_ptr<RegistryManager> &registry_manager,
                                                             const std::string &instance_id,
                                                             DataStorageType requested_type,
                                                             bool require_available = false) {
    if (!registry_manager || !registry_manager->data_storage_manager()) {
        return nullptr;
    }
    if (!IsEventReportStorageType(requested_type)) {
        return nullptr;
    }
    std::string group_name = registry_manager->GetInstanceGroupName(instance_id);
    if (group_name.empty()) {
        return nullptr;
    }
    auto ig = registry_manager->GetInstanceGroupConfig(group_name);
    if (!ig || ig->event_report_storage_candidates().empty()) {
        return nullptr;
    }
    auto dsm = registry_manager->data_storage_manager();
    for (const auto &candidate_name : ig->event_report_storage_candidates()) {
        auto backend = dsm->GetDataStorageBackend(candidate_name);
        auto *event_backend = dynamic_cast<EventReportBackend *>(backend.get());
        if (event_backend && event_backend->GetStorageType() == requested_type &&
            (!require_available || event_backend->Available())) {
            return backend;
        }
    }
    return nullptr;
}

bool IsCurrentEventReportBackend(const std::shared_ptr<RegistryManager> &registry_manager,
                                 const std::string &instance_id,
                                 DataStorageType requested_type,
                                 const std::shared_ptr<EventReportBackend> &expected_backend) {
    if (!expected_backend || expected_backend->GetStorageType() != requested_type) {
        return false;
    }
    // Match the same first-available-candidate rule used by ReportEvent and
    // GetHostCacheState. Merely remaining in the candidate list is not enough:
    // an older backend incarnation must never clean metadata owned by the
    // backend that currently wins routing for this storage tier.
    const auto current = LookupEventReportBackend(registry_manager, instance_id, requested_type, true);
    return current.get() == expected_backend.get();
}

bool ParseInt64(const std::string &s, int64_t &out) {
    if (s.empty() || s.front() == '+') {
        return false;
    }

    const bool negative = s.front() == '-';
    const char *begin = s.data() + (negative ? 1 : 0);
    const char *end = s.data() + s.size();
    if (begin == end) {
        return false;
    }

    uint64_t magnitude = 0;
    constexpr uint64_t kMaxMagnitude = std::numeric_limits<uint64_t>::max();
    for (const char *cursor = begin; cursor != end; ++cursor) {
        const unsigned char ch = static_cast<unsigned char>(*cursor);
        if (ch < '0' || ch > '9') {
            return false;
        }
        const uint64_t digit = ch - '0';
        if (magnitude > (kMaxMagnitude - digit) / 10) {
            return false;
        }
        magnitude = magnitude * 10 + digit;
    }

    constexpr uint64_t kSignBit = uint64_t{1} << 63;
    if (negative) {
        if (magnitude > kSignBit) {
            return false;
        }
        out = magnitude == kSignBit ? std::numeric_limits<int64_t>::min() : -static_cast<int64_t>(magnitude);
        return true;
    }

    // vLLM serializes its external block hash as an unsigned uint64 decimal.
    // Preserve that 64-bit pattern when KVCM stores and queries signed int64
    // keys instead of rejecting values above INT64_MAX.
    out = magnitude < kSignBit ? static_cast<int64_t>(magnitude)
                               : std::numeric_limits<int64_t>::min() + static_cast<int64_t>(magnitude - kSignBit);
    return true;
}

struct ValidatedEventLocationSpec {
    uint32_t name_id = 0;
    std::string_view raw_uri;
    std::string_view checksum;
    // Canonical ReportEvent URIs never need the heavyweight StandardUri
    // object. Allocate it only for the compatibility fallback so the common
    // validation result stays small and cheap to move through inline storage.
    std::unique_ptr<DataStorageUri> parsed_uri;
    CanonicalSnapshotUriAppendInfo canonical_uri;
    std::uint64_t size = 0;
    std::string versioned_uri;
    bool is_canonical_uri = false;

    bool AddPrevalidatedSnapshotVersion(const std::string &version) {
        if (is_canonical_uri) {
            return SnapshotUriUtils::AddPrevalidatedSnapshotVersionToCanonicalUri(
                raw_uri, canonical_uri, version, versioned_uri);
        }
        if (!parsed_uri) {
            return false;
        }
        versioned_uri = parsed_uri->ToUriStringWithExtraParam(SnapshotUriUtils::kSnapshotVersionParam, version);
        return !versioned_uri.empty();
    }
};

bool ValidateEventLocationSpec(const proto::meta::LocationSpec &spec, ValidatedEventLocationSpec &out) {
    out = {};
    if (spec.name().empty()) {
        return false;
    }
    out.raw_uri = spec.uri();
    out.checksum = spec.checksum();
    if (SnapshotUriUtils::ParseCanonicalUriForSnapshotAppend(out.raw_uri, out.canonical_uri)) {
        out.is_canonical_uri = true;
        out.size = out.canonical_uri.size;
        return true;
    }
    out.parsed_uri = std::make_unique<DataStorageUri>(spec.uri());
    if (!out.parsed_uri->Valid() || SnapshotUriUtils::HasEventReportInternalUriMetadata(*out.parsed_uri)) {
        return false;
    }
    out.parsed_uri->GetParamAs<std::uint64_t>("size", out.size);
    return true;
}

class ValidatedEventLocationSpecs {
public:
    void Push(ValidatedEventLocationSpec &&spec, size_t max_spec_count) {
        if (many_.empty() && !one_) {
            one_.emplace(std::move(spec));
            return;
        }
        if (one_) {
            many_.reserve(max_spec_count < 2 ? 2 : max_spec_count);
            many_.push_back(std::move(*one_));
            one_.reset();
        }
        many_.push_back(std::move(spec));
    }

    [[nodiscard]] size_t Size() const noexcept { return many_.size() + (one_ ? 1 : 0); }
    [[nodiscard]] ValidatedEventLocationSpec &At(size_t index) noexcept {
        return index < many_.size() ? many_[index] : *one_;
    }

private:
    std::optional<ValidatedEventLocationSpec> one_;
    std::vector<ValidatedEventLocationSpec> many_;
};

bool IsEventReportLocationReadable(const CacheLocation &location,
                                   bool strict_query_visibility,
                                   const std::string &committed_version) {
    if (location.SpecCount() == 0) {
        return false;
    }
    bool contains_readable_version = !strict_query_visibility;
    std::string scratch;
    const bool uri_structure_prevalidated = location.HasValidatedLocationSpecs();
    for (size_t i = 0; i < location.SpecCount(); ++i) {
        const std::string_view uri = location.SpecUriView(i, scratch);
        std::string_view snapshot_version;
        if (!SnapshotUriUtils::InspectSnapshotUriForVisibility(uri, snapshot_version, uri_structure_prevalidated)) {
            return false;
        }
        if (!snapshot_version.empty() && strict_query_visibility &&
            snapshot_version == std::string_view(committed_version)) {
            contains_readable_version = true;
        }
    }
    // Delta merge is spec-granular. A post-snapshot ADD may refresh one spec
    // in a stable location while an untouched sibling still carries an older
    // generation. The committed spec keeps that location readable; a
    // location composed entirely of candidate/older/legacy specs is fenced
    // until the candidate commits or the attempt fails back to soft mode.
    return contains_readable_version;
}

} // namespace

ErrorCode CacheManager::ValidateReportEventRequest(const std::string &trace_id,
                                                   const proto::meta::ReportEventRequest &request,
                                                   proto::meta::Status &response_status,
                                                   DataStorageType &requested_type) {
    const std::string &instance_id = request.instance_id();
    const std::string &host_ip_port = request.host_ip_port();
    ReporterIdentityView reporter_identity;
    if (instance_id.empty() || !SnapshotUriUtils::IsValidLocationIdComponent(host_ip_port) ||
        !ParseReporterIdentity(host_ip_port, reporter_identity)) {
        KVCM_LOG_WARN("trace_id [%s] | ReportEvent: invalid instance_id or host_ip_port", trace_id.c_str());
        response_status.set_code(proto::meta::INVALID_ARGUMENT);
        response_status.set_message("invalid instance_id or host_ip_port");
        return EC_BADARGS;
    }
    if (request.events_size() == 0) {
        response_status.set_code(proto::meta::OK);
        return EC_OK;
    }

    bool has_snapshot_event = false;
    bool has_delta_event = false;
    bool has_host_down_event = false;
    int snapshot_event_count = 0;
    for (const proto::meta::EventItem &event : request.events()) {
        if (event.event_type() == proto::meta::EVENT_BLOCK_SNAPSHOT) {
            has_snapshot_event = true;
            ++snapshot_event_count;
        }
        has_delta_event = has_delta_event || event.event_type() == proto::meta::EVENT_BLOCK_ADD ||
                          event.event_type() == proto::meta::EVENT_BLOCK_DELETE;
        has_host_down_event = has_host_down_event || event.event_type() == proto::meta::EVENT_HOST_DOWN;
    }
    if (has_snapshot_event && has_delta_event) {
        response_status.set_code(proto::meta::INVALID_ARGUMENT);
        response_status.set_message("snapshot and delta mutations must use separate ReportEvent requests");
        return EC_BADARGS;
    }
    if (snapshot_event_count > 1) {
        response_status.set_code(proto::meta::INVALID_ARGUMENT);
        response_status.set_message("a ReportEvent request may contain only one complete snapshot");
        return EC_BADARGS;
    }
    if (has_host_down_event && request.events_size() != 1) {
        response_status.set_code(proto::meta::INVALID_ARGUMENT);
        response_status.set_message("host-down must be the only event in a ReportEvent request");
        return EC_BADARGS;
    }

    switch (request.storage_type()) {
    case proto::meta::ST_EVENT_REPORT_L1P5:
        requested_type = DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5;
        break;
    case proto::meta::ST_EVENT_REPORT_L2:
        requested_type = DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2;
        break;
    case proto::meta::ST_UNSPECIFIED:
        KVCM_LOG_WARN("trace_id [%s] | ReportEvent: storage_type is required but not specified", trace_id.c_str());
        response_status.set_code(proto::meta::INVALID_ARGUMENT);
        response_status.set_message("storage_type is required");
        return EC_BADARGS;
    default:
        // Validate the wire enum before converting to uint8_t-backed DataStorageType;
        // unknown values such as 263 would otherwise truncate to the L1P5 value.
        KVCM_LOG_WARN("trace_id [%s] | ReportEvent: unsupported event-report storage_type [%d]",
                      trace_id.c_str(),
                      static_cast<int>(request.storage_type()));
        response_status.set_code(proto::meta::INVALID_ARGUMENT);
        response_status.set_message("unsupported event-report storage_type: " +
                                    std::to_string(static_cast<int>(request.storage_type())));
        return EC_BADARGS;
    }

    return EC_OK;
}

// Stack-local RPC state; queued cleanup captures only CacheManager and backend ownership.
class CacheManager::ReportEventProcessor {
public:
    ReportEventProcessor(CacheManager &manager,
                         RequestContext &request_context,
                         const proto::meta::ReportEventRequest &request,
                         proto::meta::ReportEventResponse &response,
                         proto::meta::Status &response_status,
                         DataStorageType requested_type)
        : manager_(manager)
        , request_context_(request_context)
        , request_(request)
        , response_(response)
        , trace_id_(request_context.trace_id())
        , instance_id_(request.instance_id())
        , host_ip_port_(request.host_ip_port())
        , response_status_(response_status)
        , events_size_(request.events_size())
        , event_count_(static_cast<size_t>(events_size_))
        , requested_type_(requested_type) {}

    ErrorCode Run() {
        const ErrorCode prepare_ec = PrepareContext();
        if (prepare_ec != EC_OK) {
            return prepare_ec;
        }
        per_item_ec_.assign(events_size_, EC_OK);
        delta_mutations_.emplace(event_backend_, reporter_key_);
        medium_states_.reserve(register_mediums_.size() + 1);
        delta_locations_.reserve(events_size_);
        delta_spec_mutations_.reserve(events_size_);
        snapshot_attempt_.emplace(event_backend_, reporter_key_, request_snapshot_version_);

        // Preserve event admission order before the metadata write phases.
        PrepareEvents();
        BuildDeltaTasks();
        ApplyHeartbeat();
        ApplyDeltaAdds();
        ApplyDeltaDeletes();
        ApplySnapshot();
        CommitSnapshot();
        ApplyHostDown();
        PropagateDeltaFailures();
        return FinishResponse();
    }

private:
    using SpecStorageMap = std::unordered_multimap<size_t, std::shared_ptr<const LocationSpecStorage>>;

    struct RequestMediumState {
        InternedLocationId location_id;
        bool location_id_retained = false;
        bool registration_ensured = false;
    };
    struct SnapshotCommitTask {
        ReporterSnapshotKey reporter_key;
        std::string version;
        uint64_t attempt_epoch;
        int event_index;
    };
    struct DeltaSpecMutation {
        bool is_add = false;
        int event_index = 0;
        LocationSpec spec;
        std::string_view delete_spec_name;
        std::uint64_t size = 0;
        size_t next = std::numeric_limits<size_t>::max();
        std::string_view SpecName() const noexcept { return is_add ? std::string_view(spec.name()) : delete_spec_name; }
    };
    struct DeltaEventMutation {
        std::uint32_t event_index = 0;
        std::uint32_t next = std::numeric_limits<std::uint32_t>::max();
        bool materialized = false;
    };
    struct DeltaLocationMutation {
        int64_t block_key = 0;
        const InternedLocationId *location_id = nullptr;
        size_t first_spec = std::numeric_limits<size_t>::max();
        size_t last_spec = std::numeric_limits<size_t>::max();
        size_t spec_count = 0;
        // Store the sole event inline; repeated mutations share retry dependencies
        // across the separate ADD and DELETE persistence phases.
        std::uint32_t first_event_index = std::numeric_limits<std::uint32_t>::max();
        std::uint32_t first_extra_event = std::numeric_limits<std::uint32_t>::max();
        std::uint32_t last_extra_event = std::numeric_limits<std::uint32_t>::max();
        bool first_event_materialized = false;
        bool location_id_retained = false;
    };
    struct ValidatedSnapshotBlock {
        int64_t block_key;
        const proto::meta::BlockSnapshotItem *source;
        const std::string *medium;
        std::uint64_t total_size;
        size_t spec_offset;
    };

    struct SnapshotAttemptGuard {
        SnapshotAttemptGuard(const std::shared_ptr<EventReportBackend> &backend,
                             const ReporterSnapshotKey &reporter_key,
                             const std::string &version)
            : backend(backend), reporter_key(reporter_key), version(version) {}
        std::shared_ptr<EventReportBackend> backend;
        const ReporterSnapshotKey &reporter_key;
        const std::string &version;
        bool active = false;
        void Abort() {
            if (active) {
                backend->AbortSnapshotVersion(reporter_key, version);
                active = false;
            }
        }
        ~SnapshotAttemptGuard() { Abort(); }
    };
    static constexpr size_t kInvalidDeltaIndex = std::numeric_limits<size_t>::max();
    static constexpr std::uint32_t kInvalidDeltaEventIndex = std::numeric_limits<std::uint32_t>::max();
    static constexpr size_t kLegacySnapshotUri = std::numeric_limits<size_t>::max();
    static constexpr size_t kMaxCachedSpecNames = 1024;

    ErrorCode PrepareContext() {
        event_backend_holder_ =
            LookupEventReportBackend(manager_.registry_manager_, instance_id_, requested_type_, true);
        event_backend_ = std::dynamic_pointer_cast<EventReportBackend>(event_backend_holder_);
        if (!event_backend_) {
            KVCM_LOG_WARN("trace_id [%s] | ReportEvent: EventReportBackend not found for instance [%s] type [%d]",
                          trace_id_.c_str(),
                          instance_id_.c_str(),
                          static_cast<int>(requested_type_));
            response_status_.set_code(proto::meta::INSTANCE_NOT_EXIST);
            response_status_.set_message("EventReportBackend not found for instance: " + instance_id_ +
                                         ", type: " + ToString(requested_type_));
            return EC_INSTANCE_NOT_EXIST;
        }
        if (event_backend_->GetStorageType() != requested_type_) {
            KVCM_LOG_WARN("trace_id [%s] | ReportEvent: storage_type mismatch for instance [%s], "
                          "requested [%d] but backend is [%d]",
                          trace_id_.c_str(),
                          instance_id_.c_str(),
                          static_cast<int>(requested_type_),
                          static_cast<int>(event_backend_->GetStorageType()));
            response_status_.set_code(proto::meta::INVALID_ARGUMENT);
            response_status_.set_message("storage_type mismatch");
            return EC_BADARGS;
        }

        reporter_key_ = ReporterSnapshotKey{instance_id_, host_ip_port_};
        RefreshSnapshotResponse(false);

        event_report_gc_cleanup_ =
            manager_.cache_garbage_collector_ && manager_.cache_garbage_collector_->IsEventReportCleanupEnabled();
        ConfigureCleanupCallback();

        meta_searcher_ = manager_.meta_searcher_manager_->GetMetaSearcher(instance_id_);
        if (!meta_searcher_) {
            KVCM_LOG_WARN("trace_id [%s] | ReportEvent: meta searcher not found for instance [%s]",
                          trace_id_.c_str(),
                          instance_id_.c_str());
            response_status_.set_code(proto::meta::INSTANCE_NOT_EXIST);
            response_status_.set_message("meta searcher not found for instance: " + instance_id_);
            return EC_INSTANCE_NOT_EXIST;
        }

        instance_info_ = manager_.registry_manager_->GetInstanceInfo(&request_context_, instance_id_);
        if (!instance_info_) {
            KVCM_LOG_WARN("trace_id [%s] | ReportEvent: instance info not found for instance [%s]",
                          trace_id_.c_str(),
                          instance_id_.c_str());
            response_status_.set_code(proto::meta::INSTANCE_NOT_EXIST);
            response_status_.set_message("instance info not found for instance: " + instance_id_);
            return EC_INSTANCE_NOT_EXIST;
        }
        index_write_stopped_ = RegistryManager::IndexWriteStopped(*instance_info_);
        spec_name_ids_.reserve(std::min(kMaxCachedSpecNames, instance_info_->location_spec_infos().size()));
        for (const LocationSpecInfo &spec_info : instance_info_->location_spec_infos()) {
            uint32_t name_id = 0;
            ResolveEventSpecNameId(spec_info.name(), name_id);
        }

        return EC_OK;
    }

    bool ResolveEventSpecNameId(std::string_view name, uint32_t &out_id) {
        if (name.empty() || name.size() > SpecNameTable::kMaxEventReportSpecNameBytes) {
            return false;
        }
        const std::unordered_map<std::string_view, uint32_t>::const_iterator it = spec_name_ids_.find(name);
        if (it != spec_name_ids_.end()) {
            out_id = it->second;
            return true;
        }
        SpecNameTable &table = SpecNameTable::Default();
        if (!table.TryIntern(name, out_id)) {
            return false;
        }
        if (spec_name_ids_.size() < kMaxCachedSpecNames) {
            spec_name_ids_.emplace(table.Resolve(out_id), out_id);
        }
        return true;
    }

    void ConfigureCleanupCallback() {
        CacheManager *const manager = &manager_;
        if (event_report_gc_cleanup_) {
            // Periodic GC discovers cleanup from backend state; no per-event scan is queued.
            if (event_backend_->IsCleanupCallbackSet()) {
                event_backend_->SetCleanupCallback(nullptr);
            }
        } else if (!event_backend_->IsCleanupCallbackSet()) {
            const std::weak_ptr<EventReportBackend> weak_backend = event_backend_;
            const std::shared_ptr<EventCleanupCallbackState> callback_state = manager_.event_cleanup_callback_state_;
            event_backend_->SetCleanupCallback(
                [manager, requested_type_ = requested_type_, weak_backend, callback_state](
                    const std::string &cleanup_instance, const std::string &down_host, uint64_t generation) {
                    std::shared_lock<std::shared_mutex> callback_lease(callback_state->mutex);
                    if (!callback_state->accepting) {
                        return;
                    }
                    const uint64_t callback_epoch = callback_state->epoch;
                    const auto primary_epoch = manager->CapturePrimaryEpoch();
                    if (!manager->PrimaryEpochIsCurrent(primary_epoch)) {
                        return;
                    }
                    std::shared_ptr<EventReportBackend> cleanup_backend = weak_backend.lock();
                    if (!cleanup_backend) {
                        return;
                    }
                    const auto cleanup = [manager,
                                          cleanup_instance,
                                          down_host,
                                          generation,
                                          requested_type_ = requested_type_,
                                          cleanup_backend,
                                          callback_state,
                                          callback_epoch,
                                          primary_epoch] {
                        std::shared_lock<std::shared_mutex> task_lease(callback_state->mutex);
                        if (!callback_state->accepting || callback_state->epoch != callback_epoch ||
                            !manager->PrimaryEpochIsCurrent(primary_epoch)) {
                            return;
                        }
                        manager->CleanupHostLocations(
                            cleanup_instance, down_host, generation, requested_type_, cleanup_backend);
                    };
                    if (!manager->schedule_plan_executor_ || !manager->schedule_plan_executor_->SubmitTask(cleanup)) {
                        KVCM_LOG_WARN(
                            "ReportEvent liveness cleanup queue unavailable; skipping metadata cleanup for host [%s]",
                            down_host.c_str());
                    }
                });
        }
    }

    void RefreshSnapshotResponse(bool force_snapshot_required) {
        const std::string committed = event_backend_->GetSnapshotVersion(reporter_key_);
        response_.set_committed_snapshot_version(committed);
        response_.set_snapshot_required(committed.empty() || force_snapshot_required);
    }

    // Keep the last medium's stable map entry to avoid repeated hash probes.
    RequestMediumState &GetMediumState(const std::string &medium) {
        if (last_medium_state_ != nullptr && last_medium_ == medium) {
            return *last_medium_state_;
        }
        const std::unordered_map<std::string, RequestMediumState>::iterator it =
            medium_states_.try_emplace(medium).first;
        last_medium_ = it->first;
        last_medium_state_ = &it->second;
        return *last_medium_state_;
    }

    RequestMediumState &GetMediumStateWithLocationId(const std::string &medium) {
        RequestMediumState &state = GetMediumState(medium);
        if (!state.location_id) {
            state.location_id = LocationIdInterner::Default().Intern(
                event_backend_->BuildLocationId(medium, host_ip_port_), &state.location_id_retained);
        }
        return state;
    }

    template <typename Task>
    static bool MatchesSpecStorage(const Task &task, const LocationSpecStorage &storage) {
        if (task.SpecCount() != storage.SpecCount()) {
            return false;
        }
        std::string scratch;
        for (size_t i = 0; i < task.SpecCount(); ++i) {
            const LocationSpec &spec = task.SpecAt(i);
            if (spec.name_id() != storage.SpecNameId(i) || spec.uri() != storage.SpecUriView(i, scratch)) {
                return false;
            }
        }
        return true;
    }

    template <typename Task>
    const std::shared_ptr<const LocationSpecStorage> *ResolveSpecStorage(const Task &task) {
        constexpr size_t kMaxCachedSpecStorages = 256;
        if (task.SpecCount() == 0) {
            return nullptr;
        }
        size_t hash = task.SpecCount();
        for (size_t i = 0; i < task.SpecCount(); ++i) {
            const LocationSpec &spec = task.SpecAt(i);
            if (spec.has_checksum()) {
                return nullptr;
            }
            const size_t entry_hash = std::hash<std::string>{}(spec.uri()) ^ spec.name_id();
            hash ^= entry_hash + 0x9e3779b9U + (hash << 6) + (hash >> 2);
        }
        const std::pair<SpecStorageMap::iterator, SpecStorageMap::iterator> range = spec_storages_.equal_range(hash);
        for (SpecStorageMap::iterator it = range.first; it != range.second; ++it) {
            if (MatchesSpecStorage(task, *it->second)) {
                return &it->second;
            }
        }
        if (spec_storages_.size() >= kMaxCachedSpecStorages) {
            return nullptr;
        }
        std::vector<LocationSpecEntry> entries;
        entries.reserve(task.SpecCount());
        for (size_t i = 0; i < task.SpecCount(); ++i) {
            const LocationSpec &spec = task.SpecAt(i);
            entries.push_back({spec.name_id(), spec.uri()});
        }
        std::shared_ptr<const LocationSpecStorage> storage = CreateLocationSpecStorage(std::move(entries));
        if (!storage || storage->EstimateMemUsage() != 0) {
            return nullptr;
        }
        return &spec_storages_.emplace(hash, std::move(storage))->second;
    }

    void PrepareRegistrationItems() {
        if (registration_items_prepared_) {
            return;
        }
        registration_items_prepared_ = true;
        for (int event_index = 0; event_index < events_size_; ++event_index) {
            const proto::meta::EventItem &event = request_.events(event_index);
            if (event.event_type() != proto::meta::EVENT_NODE_REGISTER || !event.has_node_register()) {
                continue;
            }
            const bool valid_mediums = std::all_of(
                event.node_register().mediums().begin(),
                event.node_register().mediums().end(),
                [](const std::string &medium) { return SnapshotUriUtils::IsValidLocationIdComponent(medium); });
            if (!valid_mediums) {
                per_item_ec_[event_index] = EC_BADARGS;
                continue;
            }
            for (const std::string &medium : event.node_register().mediums()) {
                if (std::find(register_mediums_.begin(), register_mediums_.end(), medium) == register_mediums_.end()) {
                    register_mediums_.push_back(medium);
                }
            }
        }
        medium_states_.reserve(register_mediums_.size() + 1);
    }

    ErrorCode EnsureNodeMedium(const std::string &medium, RequestMediumState &medium_state) {
        if (medium_state.registration_ensured) {
            return EC_OK;
        }
        const ErrorCode ec = event_backend_->EnsureNodeRegistered(instance_id_, host_ip_port_, {medium});
        if (ec == EC_OK) {
            node_registration_ensured_ = true;
            medium_state.registration_ensured = true;
        }
        return ec;
    }

    ErrorCode EnsureNodeMediums(const std::vector<std::string> &mediums) {
        std::vector<std::string> missing_mediums;
        missing_mediums.reserve(mediums.size());
        for (const std::string &medium : mediums) {
            if (!GetMediumState(medium).registration_ensured) {
                missing_mediums.push_back(medium);
            }
        }
        if (node_registration_ensured_ && missing_mediums.empty()) {
            return EC_OK;
        }
        const ErrorCode ec = event_backend_->EnsureNodeRegistered(instance_id_, host_ip_port_, missing_mediums);
        if (ec == EC_OK) {
            node_registration_ensured_ = true;
            for (const std::string &medium : missing_mediums) {
                GetMediumState(medium).registration_ensured = true;
            }
        }
        return ec;
    }

    static size_t HashDeltaLocation(int64_t block_key, const InternedLocationId &location_id) {
        size_t hash = std::hash<int64_t>{}(block_key);
        hash ^= std::hash<const void *>{}(location_id.get()) + 0x9e3779b9U + (hash << 6) + (hash >> 2);
        return hash;
    }

    std::pair<size_t, size_t> FindDeltaLocation(int64_t block_key, const InternedLocationId &location_id) const {
        size_t slot = HashDeltaLocation(block_key, location_id) & delta_slot_mask_;
        while (delta_location_slots_[slot] != kInvalidDeltaIndex) {
            const size_t location_index = delta_location_slots_[slot];
            const DeltaLocationMutation &location = delta_locations_[location_index];
            if (location.block_key == block_key && location.location_id->get() == location_id.get()) {
                return std::pair<size_t, size_t>{slot, location_index};
            }
            slot = (slot + 1) & delta_slot_mask_;
        }
        return std::pair<size_t, size_t>{slot, kInvalidDeltaIndex};
    }

    void BuildDeltaLocationIndex() {
        size_t delta_slot_count = 8;
        const size_t max_delta_slot_count = std::numeric_limits<size_t>::max() / 2;
        while (event_count_ > delta_slot_count / 2 && delta_slot_count <= max_delta_slot_count) {
            delta_slot_count <<= 1;
        }
        delta_location_slots_.assign(delta_slot_count, kInvalidDeltaIndex);
        delta_slot_mask_ = delta_slot_count - 1;
        for (size_t location_index = 0; location_index < delta_locations_.size(); ++location_index) {
            const DeltaLocationMutation &location = delta_locations_[location_index];
            size_t slot = HashDeltaLocation(location.block_key, *location.location_id) & delta_slot_mask_;
            while (delta_location_slots_[slot] != kInvalidDeltaIndex) {
                slot = (slot + 1) & delta_slot_mask_;
            }
            delta_location_slots_[slot] = location_index;
        }
    }

    size_t AppendDeltaLocation(int64_t block_key, const InternedLocationId &location_id) {
        if (!delta_locations_.empty()) {
            const DeltaLocationMutation &previous = delta_locations_.back();
            if (block_key < previous.block_key ||
                (block_key == previous.block_key && *location_id < **previous.location_id)) {
                delta_locations_sorted_ = false;
            }
        }
        const size_t location_index = delta_locations_.size();
        delta_locations_.push_back(DeltaLocationMutation{block_key, &location_id});
        return location_index;
    }

    std::pair<size_t, size_t>
    RecordDeltaEvent(int64_t block_key, const RequestMediumState &medium_state, int event_index) {
        const InternedLocationId &location_id = medium_state.location_id;
        size_t location_index = kInvalidDeltaIndex;
        if (delta_locations_.empty()) {
            location_index = AppendDeltaLocation(block_key, location_id);
        } else {
            const DeltaLocationMutation &last = delta_locations_.back();
            if (last.block_key == block_key && last.location_id->get() == location_id.get()) {
                location_index = delta_locations_.size() - 1;
            } else if (delta_location_slots_.empty() &&
                       (last.block_key < block_key ||
                        (last.block_key == block_key && **last.location_id < *location_id))) {
                location_index = AppendDeltaLocation(block_key, location_id);
            } else {
                if (delta_location_slots_.empty()) {
                    BuildDeltaLocationIndex();
                }
                const std::pair<size_t, size_t> indexed = FindDeltaLocation(block_key, location_id);
                const size_t slot = indexed.first;
                location_index = indexed.second;
                if (location_index == kInvalidDeltaIndex) {
                    location_index = AppendDeltaLocation(block_key, location_id);
                    delta_location_slots_[slot] = location_index;
                }
            }
        }
        DeltaLocationMutation &location = delta_locations_[location_index];
        if (location.first_event_index == kInvalidDeltaEventIndex) {
            location.location_id_retained = medium_state.location_id_retained;
            location.first_event_index = static_cast<std::uint32_t>(event_index);
            return {location_index, kInvalidDeltaIndex};
        }
        if (delta_event_mutations_.empty()) {
            // uint32_t covers protobuf event indexes. Allocate extra dependencies
            // only for repeated block/location mutations.
            delta_event_mutations_.reserve(event_count_);
        }
        const std::uint32_t event_mutation_index = static_cast<std::uint32_t>(delta_event_mutations_.size());
        delta_event_mutations_.push_back(
            DeltaEventMutation{static_cast<std::uint32_t>(event_index), kInvalidDeltaEventIndex, false});
        if (location.first_extra_event == kInvalidDeltaEventIndex) {
            location.first_extra_event = event_mutation_index;
        } else {
            delta_event_mutations_[location.last_extra_event].next = event_mutation_index;
        }
        location.last_extra_event = event_mutation_index;
        return {location_index, event_mutation_index};
    }

    int StoppedRetryRoot(int event) {
        int root = event;
        while (stopped_retry_parents_[root] != root) {
            root = stopped_retry_parents_[root];
        }
        while (event != root) {
            const int next = stopped_retry_parents_[event];
            stopped_retry_parents_[event] = root;
            event = next;
        }
        return root;
    }

    void ApplyDeltaSpec(DeltaLocationMutation &location,
                        int event_index,
                        bool is_add,
                        LocationSpec spec,
                        std::string_view delete_spec_name,
                        std::uint64_t size) {
        has_materialized_delta_add_ = has_materialized_delta_add_ || is_add;
        has_materialized_delta_delete_ = has_materialized_delta_delete_ || !is_add;
        const std::string_view target_name = is_add ? std::string_view(spec.name()) : delete_spec_name;
        for (size_t index = location.first_spec; index != kInvalidDeltaIndex;
             index = delta_spec_mutations_[index].next) {
            DeltaSpecMutation &mutation = delta_spec_mutations_[index];
            if (mutation.SpecName() != target_name) {
                continue;
            }
            if (index_write_stopped_) {
                // A retry replays a whole event. Join only events sharing a spec, including
                // transitive overlaps through multi-spec events. The newest event is a root.
                if (stopped_retry_parents_.empty()) {
                    stopped_retry_parents_.resize(event_count_);
                    std::iota(stopped_retry_parents_.begin(), stopped_retry_parents_.end(), 0);
                }
                stopped_retry_parents_[StoppedRetryRoot(mutation.event_index)] = event_index;
            }
            // An ADD without checksum retains an earlier ADD's checksum in this batch.
            if (is_add && mutation.is_add && mutation.spec.has_checksum() && !spec.has_checksum()) {
                spec.set_checksum(mutation.spec.checksum());
            }
            mutation.is_add = is_add;
            mutation.event_index = event_index;
            mutation.spec = std::move(spec);
            mutation.delete_spec_name = delete_spec_name;
            mutation.size = size;
            return;
        }
        const size_t mutation_index = delta_spec_mutations_.size();
        delta_spec_mutations_.push_back(
            DeltaSpecMutation{is_add, event_index, std::move(spec), delete_spec_name, size, kInvalidDeltaIndex});
        if (location.first_spec == kInvalidDeltaIndex) {
            location.first_spec = mutation_index;
        } else {
            delta_spec_mutations_[location.last_spec].next = mutation_index;
        }
        location.last_spec = mutation_index;
        ++location.spec_count;
    }

    bool BuildSnapshotTask(const ValidatedSnapshotBlock &block,
                           const std::string &version,
                           MetaSearcher::ReplaceLocationSpecsTask &task) {
        task = {{}, requested_type_, CacheLocationStatus::CLS_SERVING, {}};
        const RequestMediumState &state = GetMediumStateWithLocationId(*block.medium);
        task.borrowed_interned_location_id = &state.location_id;
        task.location_id_retained = state.location_id_retained;
        task.prevalidated_total_size = MetaSearcher::PrevalidatedTotalSize(block.total_size);
        task.specs.reserve(block.source->specs_size());
        for (int spec_index = 0; spec_index < block.source->specs_size(); ++spec_index) {
            const proto::meta::LocationSpec &source = block.source->specs(spec_index);
            const CanonicalSnapshotUriAppendInfo &info = snapshot_spec_infos_[block.spec_offset + spec_index];
            std::string versioned_uri;
            if (info.insertion_offset != kLegacySnapshotUri) {
                if (!SnapshotUriUtils::AddPrevalidatedSnapshotVersionToCanonicalUri(
                        source.uri(), info, version, versioned_uri)) {
                    return false;
                }
            } else {
                const DataStorageUri uri(source.uri());
                versioned_uri =
                    uri.ToUriStringWithExtraParam(SnapshotUriUtils::kSnapshotVersionParam, version);
                if (versioned_uri.empty()) {
                    return false;
                }
            }
            uint32_t name_id = 0;
            if (!ResolveEventSpecNameId(source.name(), name_id)) {
                return false;
            }
            LocationSpec spec(name_id, std::move(versioned_uri));
            spec.set_checksum(source.checksum());
            task.specs.push_back(std::move(spec));
        }
        return true;
    }

    void HandleNodeRegister(int i) {
        const proto::meta::EventItem &item = request_.events(i);

        PrepareRegistrationItems();
        if (!item.has_node_register()) {
            per_item_ec_[i] = EC_BADARGS;
            return;
        }
        if (per_item_ec_[i] != EC_OK) {
            return;
        }
        if (!registration_applied_) {
            register_ec_ = event_backend_->RegisterNode(instance_id_, host_ip_port_, register_mediums_);
            registration_applied_ = true;
            if (register_ec_ == EC_OK) {
                node_registration_ensured_ = true;
                for (const std::string &medium : register_mediums_) {
                    GetMediumState(medium).registration_ensured = true;
                }
                mutation_lifecycle_generation_ = event_backend_->GetNodeGeneration(instance_id_, host_ip_port_);
                delta_mutations_->AdoptLifecycleGeneration(mutation_lifecycle_generation_);
            }
        }
        per_item_ec_[i] = register_ec_;
        return;
    }

    void CollectHeartbeat(int i) {
        const proto::meta::EventItem &item = request_.events(i);

        if (!item.has_heartbeat()) {
            per_item_ec_[i] = EC_BADARGS;
            return;
        }
        has_heartbeat_ = true;
        valid_heartbeat_indices_.push_back(i);
        heartbeat_status_.clear();
        for (const google::protobuf::MapPair<std::string, std::string> &kv : item.heartbeat().system_status()) {
            heartbeat_status_[kv.first] = kv.second;
        }
        return;
    }

    void PrepareDeltaAdd(int i) {
        const proto::meta::EventItem &item = request_.events(i);

        if (!item.has_block_add()) {
            per_item_ec_[i] = EC_BADARGS;
            return;
        }
        const proto::meta::BlockAddEventParams &params = item.block_add();
        int64_t block_key = 0;
        if (!ParseInt64(params.block_key(), block_key) ||
            !SnapshotUriUtils::IsValidLocationIdComponent(params.medium()) || params.specs_size() == 0) {
            per_item_ec_[i] = EC_BADARGS;
            return;
        }

        ValidatedEventLocationSpecs specs;
        std::unordered_set<uint32_t> seen_spec_ids;
        if (params.specs_size() > 1) {
            seen_spec_ids.reserve(params.specs_size());
        }
        std::uint64_t event_total_size = 0;
        for (const proto::meta::LocationSpec &spec : params.specs()) {
            ValidatedEventLocationSpec validated_spec;
            if (!ValidateEventLocationSpec(spec, validated_spec) ||
                validated_spec.size > std::numeric_limits<std::uint64_t>::max() - event_total_size ||
                !ResolveEventSpecNameId(spec.name(), validated_spec.name_id) ||
                (params.specs_size() > 1 && !seen_spec_ids.insert(validated_spec.name_id).second)) {
                per_item_ec_[i] = EC_BADARGS;
                break;
            }
            event_total_size += validated_spec.size;
            specs.Push(std::move(validated_spec), params.specs_size());
        }
        if (per_item_ec_[i] != EC_OK) {
            return;
        }
        RequestMediumState &medium_state = GetMediumStateWithLocationId(params.medium());
        // Record dependencies before admission so retries preserve event order
        // even when a later REGISTER allows related mutations to succeed.
        const std::pair<size_t, size_t> indices = RecordDeltaEvent(block_key, medium_state, i);
        const size_t location_mutation_index = indices.first;
        const size_t event_mutation_index = indices.second;
        DeltaLocationMutation &location_mutation = delta_locations_[location_mutation_index];
        if (index_write_stopped_) {
            // Fold names only. A rejected ADD must not register the reporter or create a generation.
            for (size_t n = 0; n < specs.Size(); ++n) {
                ApplyDeltaSpec(location_mutation, i, true, LocationSpec(specs.At(n).name_id, {}), {}, 0);
            }
            return;
        }
        const ErrorCode ensure_node_ec = EnsureNodeMedium(params.medium(), medium_state);
        if (ensure_node_ec != EC_OK) {
            per_item_ec_[i] = ensure_node_ec;
            return;
        }

        const DeltaMutationGuard::LeaseInfo *lease = nullptr;
        bool created_generation = false;
        const ErrorCode fence_ec = delta_mutations_->Acquire(lease, created_generation);
        if (fence_ec != EC_OK) {
            per_item_ec_[i] = fence_ec;
            return;
        }
        mutation_lifecycle_generation_ = lease->lifecycle_generation;
        if (created_generation) {
            request_created_generation_ = true;
        }
        if (!delta_snapshot_version_validated_) {
            if (!SnapshotUriUtils::IsValidSnapshotVersionToken(lease->snapshot_version)) {
                per_item_ec_[i] = EC_BADARGS;
                return;
            }
            delta_snapshot_version_validated_ = true;
        }
        for (size_t spec_index = 0; spec_index < specs.Size(); ++spec_index) {
            if (!specs.At(spec_index).AddPrevalidatedSnapshotVersion(lease->snapshot_version)) {
                per_item_ec_[i] = EC_BADARGS;
                break;
            }
        }
        if (per_item_ec_[i] != EC_OK) {
            return;
        }
        for (size_t spec_index = 0; spec_index < specs.Size(); ++spec_index) {
            ValidatedEventLocationSpec &spec = specs.At(spec_index);
            LocationSpec versioned_spec(spec.name_id, std::move(spec.versioned_uri));
            if (!spec.checksum.empty()) {
                versioned_spec.set_checksum(spec.checksum);
            }
            ApplyDeltaSpec(location_mutation, i, true, std::move(versioned_spec), std::string_view{}, spec.size);
        }
        if (event_mutation_index == kInvalidDeltaIndex) {
            location_mutation.first_event_materialized = true;
        } else {
            delta_event_mutations_[event_mutation_index].materialized = true;
        }
        return;
    }

    void PrepareDeltaDelete(int i) {
        const proto::meta::EventItem &item = request_.events(i);

        if (!item.has_block_delete()) {
            per_item_ec_[i] = EC_BADARGS;
            return;
        }
        const proto::meta::BlockDeleteEventParams &params = item.block_delete();
        int64_t block_key = 0;
        if (!ParseInt64(params.block_key(), block_key) ||
            !SnapshotUriUtils::IsValidLocationIdComponent(params.medium()) || params.spec_names_size() == 0) {
            per_item_ec_[i] = EC_BADARGS;
            return;
        }
        std::unordered_set<std::string_view> seen_spec_names;
        if (params.spec_names_size() > 1) {
            seen_spec_names.reserve(params.spec_names_size());
        }
        for (const std::string &spec_name : params.spec_names()) {
            if (spec_name.empty() || spec_name.size() > SpecNameTable::kMaxEventReportSpecNameBytes ||
                (params.spec_names_size() > 1 && !seen_spec_names.insert(spec_name).second)) {
                per_item_ec_[i] = EC_BADARGS;
                return;
            }
        }
        RequestMediumState &medium_state = GetMediumStateWithLocationId(params.medium());
        const std::pair<size_t, size_t> indices = RecordDeltaEvent(block_key, medium_state, i);
        const size_t location_mutation_index = indices.first;
        const size_t event_mutation_index = indices.second;
        DeltaLocationMutation &location_mutation = delta_locations_[location_mutation_index];
        const ErrorCode ensure_node_ec = EnsureNodeMedium(params.medium(), medium_state);
        if (ensure_node_ec != EC_OK) {
            per_item_ec_[i] = ensure_node_ec;
            return;
        }

        const DeltaMutationGuard::LeaseInfo *lease = nullptr;
        bool created_generation = false;
        const ErrorCode fence_ec = delta_mutations_->Acquire(lease, created_generation);
        if (fence_ec != EC_OK) {
            per_item_ec_[i] = fence_ec;
            return;
        }
        mutation_lifecycle_generation_ = lease->lifecycle_generation;
        if (created_generation) {
            request_created_generation_ = true;
        }
        for (const std::string &spec_name : params.spec_names()) {
            ApplyDeltaSpec(location_mutation, i, false, LocationSpec(), spec_name, 0);
        }
        if (event_mutation_index == kInvalidDeltaIndex) {
            location_mutation.first_event_materialized = true;
        } else {
            delta_event_mutations_[event_mutation_index].materialized = true;
        }
        return;
    }

    ErrorCode CheckRecoverySnapshot() {
        const auto indexer = manager_.meta_indexer_manager_->GetMetaIndexer(instance_id_);
        if (!indexer || !indexer->RecoveredReporter(requested_type_, host_ip_port_)) {
            snapshot_hint_ = "Group index writes paused. Cannot verify prior locations for this reporter. "
                             "Retry the full snapshot after index usage reaches the resume watermark.";
            return EC_OUT_OF_LIMIT;
        }
        auto &group = instance_info_->cache_budget()->Group();
        recovery_lock_ = group.TryLockSnapshotRecovery();
        if (!recovery_lock_.owns_lock()) {
            snapshot_hint_ = "Another reporter is recovering this group. Retry the complete snapshot later.";
            return EC_SNAPSHOT_IN_PROGRESS;
        }
        // Bound the cold-record reads without materializing a second snapshot. The real token is
        // allocated only after admission, so rejected requests cannot invalidate pending cleanup.
        const std::string version(SnapshotUriUtils::kSnapshotVersionHexLength, '0');
        const size_t available = group.SnapshotGrowthLimit();
        const size_t batch_size = indexer->GetRecoveryBatchKeySize();
        size_t growth = 0;
        KeyVector keys;
        CacheLocationMapVector locations;
        for (size_t i = 0; i < snapshot_keys_.size(); ++i) {
            keys.push_back(snapshot_keys_[i]);
            locations.emplace_back();
            for (size_t j = snapshot_block_offsets_[i]; j < snapshot_block_offsets_[i + 1]; ++j) {
                MetaSearcher::ReplaceLocationSpecsTask task;
                if (!BuildSnapshotTask(snapshot_blocks_[j], version, task)) {
                    return EC_BADARGS;
                }
                auto location = std::make_shared<CacheLocation>();
                location->set_id(*task.ResolvedInternedLocationId(), task.location_id_retained);
                location->set_type(task.type);
                location->set_location_specs(std::move(task.specs));
                locations.back().emplace(task.ResolvedLocationId(), std::move(location));
            }
            if (keys.size() < batch_size && i + 1 < snapshot_keys_.size()) {
                continue;
            }
            size_t bytes = 0;
            if (!indexer->EstimateRecoveryGrowth(&request_context_, keys, locations, bytes)) {
                snapshot_hint_ = "Group index writes paused. Cannot verify recovery growth. "
                                 "Retry the complete snapshot later.";
                return EC_ERROR;
            }
            if (bytes > available - growth) {
                snapshot_hint_ = "Group index writes paused. Estimated snapshot growth exceeds the recovery budget. "
                                 "Report removals with DELETE or wait for reclamation before retrying.";
                return EC_OUT_OF_LIMIT;
            }
            growth += bytes;
            keys.clear();
            locations.clear();
        }
        return EC_OK;
    }

    void PrepareSnapshot(int i) {
        const proto::meta::EventItem &item = request_.events(i);

        if (!item.has_block_snapshot()) {
            per_item_ec_[i] = EC_BADARGS;
            return;
        }
        const proto::meta::BlockSnapshotEventParams &params = item.block_snapshot();
        snapshot_blocks_.reserve(params.blocks_size());
        size_t snapshot_spec_count = 0;
        for (const proto::meta::BlockSnapshotItem &block : params.blocks()) {
            snapshot_spec_count += block.specs_size();
        }
        snapshot_spec_infos_.reserve(snapshot_spec_count);
        std::uint64_t snapshot_total_size = 0;
        for (const proto::meta::BlockSnapshotItem &block : params.blocks()) {
            int64_t block_key = 0;
            const std::string &block_medium = block.medium().empty() ? params.medium() : block.medium();
            if (!ParseInt64(block.block_key(), block_key) ||
                !SnapshotUriUtils::IsValidLocationIdComponent(block_medium) || block.specs_size() == 0) {
                per_item_ec_[i] = EC_BADARGS;
                break;
            }
            const size_t spec_offset = snapshot_spec_infos_.size();
            std::uint64_t block_total_size = 0;
            std::unordered_set<uint32_t> seen_spec_ids;
            if (block.specs_size() > 1) {
                seen_spec_ids.reserve(block.specs_size());
            }
            for (const proto::meta::LocationSpec &spec : block.specs()) {
                ValidatedEventLocationSpec validated_spec;
                if (!ValidateEventLocationSpec(spec, validated_spec) ||
                    validated_spec.size > std::numeric_limits<std::uint64_t>::max() - snapshot_total_size ||
                    !ResolveEventSpecNameId(spec.name(), validated_spec.name_id) ||
                    (block.specs_size() > 1 && !seen_spec_ids.insert(validated_spec.name_id).second)) {
                    per_item_ec_[i] = EC_BADARGS;
                    break;
                }
                snapshot_total_size += validated_spec.size;
                block_total_size += validated_spec.size;
                CanonicalSnapshotUriAppendInfo info = validated_spec.canonical_uri;
                if (!validated_spec.is_canonical_uri) {
                    info.insertion_offset = kLegacySnapshotUri;
                }
                snapshot_has_compatibility_uris_ =
                    snapshot_has_compatibility_uris_ || !validated_spec.is_canonical_uri ||
                    validated_spec.raw_uri.find('?') < validated_spec.raw_uri.find("://") + 3;
                snapshot_spec_infos_.push_back(info);
            }
            if (per_item_ec_[i] != EC_OK) {
                break;
            }
            snapshot_blocks_.push_back(
                ValidatedSnapshotBlock{block_key, &block, &block_medium, block_total_size, spec_offset});
        }
        if (per_item_ec_[i] != EC_OK) {
            return;
        }
        // Preserve the previous map's key order and each key's input
        // medium order, including which location error is returned first.
        const auto key_less = [](const auto &left, const auto &right) { return left.block_key < right.block_key; };
        if (!std::is_sorted(snapshot_blocks_.begin(), snapshot_blocks_.end(), key_less)) {
            std::stable_sort(snapshot_blocks_.begin(), snapshot_blocks_.end(), key_less);
        }
        std::unordered_set<std::string_view> seen_mediums;
        for (size_t group_begin = 0; group_begin < snapshot_blocks_.size();) {
            size_t group_end = group_begin + 1;
            while (group_end < snapshot_blocks_.size() &&
                   snapshot_blocks_[group_end].block_key == snapshot_blocks_[group_begin].block_key) {
                ++group_end;
            }
            if (group_end - group_begin > 1) {
                seen_mediums.clear();
                seen_mediums.reserve(group_end - group_begin);
                for (size_t block_index = group_begin; block_index < group_end; ++block_index) {
                    if (!seen_mediums.insert(*snapshot_blocks_[block_index].medium).second) {
                        per_item_ec_[i] = EC_BADARGS;
                        break;
                    }
                }
            }
            if (per_item_ec_[i] != EC_OK) {
                break;
            }
            group_begin = group_end;
        }
        if (per_item_ec_[i] != EC_OK) {
            return;
        }

        std::vector<std::string> snapshot_mediums;
        for (const ValidatedSnapshotBlock &block : snapshot_blocks_) {
            if (std::find(snapshot_mediums.begin(), snapshot_mediums.end(), *block.medium) == snapshot_mediums.end()) {
                snapshot_mediums.push_back(*block.medium);
            }
        }
        const ErrorCode ensure_node_ec = EnsureNodeMediums(snapshot_mediums);
        if (ensure_node_ec != EC_OK) {
            per_item_ec_[i] = ensure_node_ec;
            return;
        }

        snapshot_keys_.reserve(snapshot_blocks_.size());
        snapshot_block_offsets_.reserve(snapshot_blocks_.size() + 1);
        for (size_t block_index = 0; block_index < snapshot_blocks_.size(); ++block_index) {
            const ValidatedSnapshotBlock &block = snapshot_blocks_[block_index];
            if (snapshot_keys_.empty() || snapshot_keys_.back() != block.block_key) {
                snapshot_keys_.push_back(block.block_key);
                snapshot_block_offsets_.push_back(block_index);
            }
        }
        snapshot_block_offsets_.push_back(snapshot_blocks_.size());
        snapshot_batches_ = meta_searcher_->GetWriteBatches(snapshot_keys_);

        uint64_t retry_after_ms = 0;
        auto begin = [&](uint64_t generation) {
            return event_backend_->BeginSnapshot(reporter_key_,
                                                 request_snapshot_version_,
                                                 retry_after_ms,
                                                 &mutation_lifecycle_generation_,
                                                 snapshot_blocks_.size(),
                                                 index_write_stopped_,
                                                 generation);
        };
        ErrorCode begin_ec = begin(0);
        if (begin_ec == EC_OUT_OF_LIMIT) {
            const auto generation = event_backend_->SnapshotRecoveryGeneration(reporter_key_);
            if (generation != 0) {
                begin_ec = CheckRecoverySnapshot();
                if (begin_ec == EC_OK) {
                    begin_ec = begin(generation);
                }
            }
        }
        if (begin_ec != EC_OK) {
            per_item_ec_[i] = begin_ec;
            if (begin_ec == EC_OUT_OF_LIMIT && !snapshot_hint_) {
                snapshot_hint_ = "Group index writes paused. The snapshot must reduce this reporter's location count. "
                                 "Report removals with DELETE or retry after writes resume.";
            } else if (begin_ec == EC_SNAPSHOT_RATE_LIMITED) {
                response_.set_retry_after_ms(retry_after_ms);
            }
            return;
        }
        snapshot_attempt_->active = true;
        if (!SnapshotUriUtils::IsValidSnapshotVersionToken(request_snapshot_version_)) {
            per_item_ec_[i] = EC_BADARGS;
            snapshot_attempt_->Abort();
            request_snapshot_version_.clear();
            return;
        }

        snapshot_commit_task_ = SnapshotCommitTask{
            reporter_key_, request_snapshot_version_, event_backend_->GetSnapshotAttemptEpoch(reporter_key_), i};
        return;
    }

    void PrepareEvents() {
        for (int i = 0; i < events_size_; ++i) {
            const proto::meta::EventItem &item = request_.events(i);
            switch (item.event_type()) {
            case proto::meta::EVENT_NODE_REGISTER:
                HandleNodeRegister(i);
                break;
            case proto::meta::EVENT_HEARTBEAT:
                CollectHeartbeat(i);
                break;
            case proto::meta::EVENT_HOST_DOWN:
                if (!item.has_host_down()) {
                    per_item_ec_[i] = EC_BADARGS;
                } else {
                    has_host_down_ = true;
                }
                break;
            case proto::meta::EVENT_BLOCK_ADD:
                PrepareDeltaAdd(i);
                break;
            case proto::meta::EVENT_BLOCK_DELETE:
                PrepareDeltaDelete(i);
                break;
            case proto::meta::EVENT_BLOCK_SNAPSHOT:
                PrepareSnapshot(i);
                break;
            default:
                per_item_ec_[i] = EC_BADARGS;
                break;
            }
        }
    }

    void BuildDeltaTasks() {
        merge_task_offsets_.assign(1, 0);
        if (!delta_locations_sorted_) {
            ordered_delta_location_indices_.resize(delta_locations_.size());
            for (size_t i = 0; i < delta_locations_.size(); ++i) {
                ordered_delta_location_indices_[i] = i;
            }
            std::sort(ordered_delta_location_indices_.begin(),
                      ordered_delta_location_indices_.end(),
                      [this](size_t lhs_index, size_t rhs_index) {
                          const DeltaLocationMutation &lhs = delta_locations_[lhs_index];
                          const DeltaLocationMutation &rhs = delta_locations_[rhs_index];
                          return lhs.block_key != rhs.block_key ? lhs.block_key < rhs.block_key
                                                                : **lhs.location_id < **rhs.location_id;
                      });
        }

        if (has_materialized_delta_add_ && !index_write_stopped_) {
            add_keys_aggr_.reserve(delta_locations_.size());
            merge_tasks_.reserve(delta_locations_.size());
            merge_task_offsets_.reserve(delta_locations_.size() + 1);
        }
        if (has_materialized_delta_delete_) {
            del_keys_aggr_.reserve(delta_locations_.size());
            delete_tasks_.reserve(delta_locations_.size());
        }

        for (size_t block_begin = 0; block_begin < delta_locations_.size();) {
            const int64_t block_key = delta_locations_[DeltaLocationIndexAt(block_begin)].block_key;
            size_t block_end = block_begin + 1;
            while (block_end < delta_locations_.size() &&
                   delta_locations_[DeltaLocationIndexAt(block_end)].block_key == block_key) {
                ++block_end;
            }
            std::vector<MetaSearcher::DeleteLocationSpecsTask> block_delete_tasks;
            const size_t add_task_begin = merge_tasks_.size();
            for (size_t location_position = block_begin; location_position < block_end; ++location_position) {
                DeltaLocationMutation &location = delta_locations_[DeltaLocationIndexAt(location_position)];
                MetaSearcher::MergeLocationSpecsTask add_task{
                    {},
                    requested_type_,
                    CacheLocationStatus::CLS_SERVING,
                    {},
                };
                add_task.borrowed_interned_location_id = location.location_id;
                add_task.location_id_retained = location.location_id_retained;
                std::uint64_t add_task_total_size = 0;
                bool add_task_size_overflow = false;
                MetaSearcher::DeleteLocationSpecsTask delete_task{{}, {}};
                delete_task.borrowed_interned_location_id = location.location_id;
                delete_task.location_id_retained = location.location_id_retained;
                for (size_t mutation_index = location.first_spec; mutation_index != kInvalidDeltaIndex;
                     mutation_index = delta_spec_mutations_[mutation_index].next) {
                    DeltaSpecMutation &mutation = delta_spec_mutations_[mutation_index];
                    if (mutation.is_add) {
                        if (index_write_stopped_) {
                            per_item_ec_[mutation.event_index] = EC_OUT_OF_LIMIT;
                            continue;
                        }
                        if (mutation.size > std::numeric_limits<std::uint64_t>::max() - add_task_total_size) {
                            add_task_size_overflow = true;
                        } else {
                            add_task_total_size += mutation.size;
                        }
                        add_task.PushReportEventSpec(std::move(mutation.spec), location.spec_count);
                    } else {
                        if (delete_task.spec_names.empty()) {
                            delete_task.spec_names.reserve(location.spec_count);
                        }
                        delete_task.spec_names.emplace_back(mutation.delete_spec_name);
                    }
                }
                if (add_task.specs.size() > 1) {
                    std::sort(add_task.specs.begin(), add_task.specs.end(), [](const auto &lhs, const auto &rhs) {
                        return lhs.name() < rhs.name();
                    });
                }
                std::sort(delete_task.spec_names.begin(), delete_task.spec_names.end());
                if (!add_task.SpecsEmpty()) {
                    // A pathological overflow falls back to the strict validator,
                    // which rejects the task without trusting a wrapped total.
                    if (!add_task_size_overflow) {
                        add_task.prevalidated_total_size = MetaSearcher::PrevalidatedTotalSize(add_task_total_size);
                        add_task.borrowed_spec_storage = ResolveSpecStorage(add_task);
                    }
                    merge_tasks_.push_back(std::move(add_task));
                }
                if (!delete_task.spec_names.empty()) {
                    if (block_delete_tasks.empty()) {
                        block_delete_tasks.reserve(block_end - block_begin);
                    }
                    block_delete_tasks.push_back(std::move(delete_task));
                }
            }
            if (merge_tasks_.size() != add_task_begin) {
                add_keys_aggr_.push_back(block_key);
                merge_task_offsets_.push_back(merge_tasks_.size());
            }
            if (!block_delete_tasks.empty()) {
                del_keys_aggr_.push_back(block_key);
                delete_tasks_.push_back(std::move(block_delete_tasks));
            }
            block_begin = block_end;
        }
    }

    size_t DeltaLocationIndexAt(size_t position) const {
        return ordered_delta_location_indices_.empty() ? position : ordered_delta_location_indices_[position];
    }

    std::pair<size_t, size_t> FindDeltaBlockRange(int64_t block_key) const {
        size_t lower = 0;
        size_t upper = delta_locations_.size();
        while (lower < upper) {
            const size_t middle = lower + (upper - lower) / 2;
            if (delta_locations_[DeltaLocationIndexAt(middle)].block_key < block_key) {
                lower = middle + 1;
            } else {
                upper = middle;
            }
        }
        const size_t block_begin = lower;
        upper = delta_locations_.size();
        while (lower < upper) {
            const size_t middle = lower + (upper - lower) / 2;
            if (delta_locations_[DeltaLocationIndexAt(middle)].block_key <= block_key) {
                lower = middle + 1;
            } else {
                upper = middle;
            }
        }
        assert(block_begin < lower && delta_locations_[DeltaLocationIndexAt(block_begin)].block_key == block_key);
        return std::pair<size_t, size_t>{block_begin, lower};
    }

    bool DeltaSpecParticipates(const DeltaLocationMutation &location,
                               const std::string &spec_name,
                               size_t key_index,
                               bool add_phase) const {
        const std::string &location_id = **location.location_id;
        if (add_phase) {
            for (size_t i = merge_task_offsets_[key_index]; i < merge_task_offsets_[key_index + 1]; ++i) {
                const MetaSearcher::MergeLocationSpecsTask &task = merge_tasks_[i];
                if (task.ResolvedLocationId() != location_id) {
                    continue;
                }
                for (size_t spec_index = 0; spec_index < task.SpecCount(); ++spec_index) {
                    if (task.SpecAt(spec_index).name() == spec_name) {
                        return true;
                    }
                }
                return false;
            }
        } else {
            for (const MetaSearcher::DeleteLocationSpecsTask &task : delete_tasks_[key_index]) {
                if (task.ResolvedLocationId() == location_id) {
                    return std::find(task.spec_names.begin(), task.spec_names.end(), spec_name) !=
                           task.spec_names.end();
                }
            }
        }
        return false;
    }

    void MarkDeltaEventFailure(const DeltaLocationMutation &location,
                               int event_index,
                               bool materialized,
                               size_t key_index,
                               bool add_phase,
                               ErrorCode ec) {
        if (!materialized || per_item_ec_[event_index] != EC_OK) {
            return;
        }
        const proto::meta::EventItem &event = request_.events(event_index);
        if (event.event_type() == proto::meta::EVENT_BLOCK_ADD && event.has_block_add()) {
            for (const proto::meta::LocationSpec &spec : event.block_add().specs()) {
                if (DeltaSpecParticipates(location, spec.name(), key_index, add_phase)) {
                    per_item_ec_[event_index] = ec;
                    return;
                }
            }
        } else if (event.event_type() == proto::meta::EVENT_BLOCK_DELETE && event.has_block_delete()) {
            for (const std::string &name : event.block_delete().spec_names()) {
                if (DeltaSpecParticipates(location, name, key_index, add_phase)) {
                    per_item_ec_[event_index] = ec;
                    return;
                }
            }
        }
    }

    void MarkDeltaPhaseFailure(int64_t block_key, size_t key_index, bool add_phase, ErrorCode ec) {
        const std::pair<size_t, size_t> range = FindDeltaBlockRange(block_key);
        for (size_t position = range.first; position < range.second; ++position) {
            const DeltaLocationMutation &location = delta_locations_[DeltaLocationIndexAt(position)];
            if (location.first_event_index != kInvalidDeltaEventIndex) {
                MarkDeltaEventFailure(location,
                                      static_cast<int>(location.first_event_index),
                                      location.first_event_materialized,
                                      key_index,
                                      add_phase,
                                      ec);
            }
            for (std::uint32_t index = location.first_extra_event; index != kInvalidDeltaEventIndex;
                 index = delta_event_mutations_[index].next) {
                const DeltaEventMutation &event = delta_event_mutations_[index];
                MarkDeltaEventFailure(
                    location, static_cast<int>(event.event_index), event.materialized, key_index, add_phase, ec);
            }
        }
    }

    void ApplyHeartbeat() {
        if (has_heartbeat_) {
            const ErrorCode ec = event_backend_->OnHeartbeat(instance_id_, host_ip_port_, heartbeat_status_);
            if (ec != EC_OK) {
                for (const int event_index : valid_heartbeat_indices_) {
                    per_item_ec_[event_index] = ec;
                }
            } else {
                // Heartbeat recovery fences old cleanup. This request's admitted
                // mutations and lease drain must adopt the recovered lifecycle.
                mutation_lifecycle_generation_ = event_backend_->GetNodeGeneration(instance_id_, host_ip_port_);
                delta_mutations_->AdoptLifecycleGeneration(mutation_lifecycle_generation_);
            }
        }
    }

    // MetaSearcher acquires this synchronously after reading, before its first mutation.
    std::pair<ErrorCode, MetaSearcher::MetadataWriteLease> AcquireWriteLease() {
        EventReportBackend::LifecycleMutationLease lease;
        const ErrorCode ec =
            event_backend_->AcquireLifecycleMutationLease(reporter_key_, mutation_lifecycle_generation_, lease);
        return std::make_pair(ec, std::static_pointer_cast<void>(std::move(lease)));
    }

    void ApplyDeltaAdds() {
        if (!add_keys_aggr_.empty()) {
            std::vector<ErrorCode> per_key_ec;
            const ErrorCode batch_ec = meta_searcher_->BatchMergeLocationSpecsFlat(
                &request_context_,
                add_keys_aggr_,
                merge_task_offsets_,
                merge_tasks_,
                per_key_ec,
                [this] { return AcquireWriteLease(); },
                &delta_mutations_->location_delta);
            if (batch_ec != EC_OK) {
                KVCM_LOG_DEBUG("ReportEvent ADD batch returned ec [%d]; preserving per-key errors", batch_ec);
            }

            for (size_t k = 0; k < add_keys_aggr_.size(); ++k) {
                ErrorCode key_ec = (k < per_key_ec.size()) ? per_key_ec[k] : EC_ERROR;
                if (key_ec == EC_OK) {
                    continue;
                }
                MarkDeltaPhaseFailure(add_keys_aggr_[k], k, true, key_ec);
            }
        }
    }

    void ApplyDeltaDeletes() {
        if (!del_keys_aggr_.empty()) {
            std::vector<std::vector<ErrorCode>> per_location_ec;
            std::vector<std::vector<bool>> missing_delete_targets;
            size_t delete_target_count = 0;
            for (const std::vector<MetaSearcher::DeleteLocationSpecsTask> &tasks : delete_tasks_) {
                delete_target_count += tasks.size();
            }
            MetaSearcher::DeletedLocationAgeStats create_age_stats;
            const ErrorCode batch_ec = meta_searcher_->BatchDeleteLocationSpecs(
                &request_context_,
                del_keys_aggr_,
                delete_tasks_,
                per_location_ec,
                &missing_delete_targets,
                [this] { return AcquireWriteLease(); },
                &create_age_stats,
                &delta_mutations_->location_delta);
            if (batch_ec != EC_OK && batch_ec != EC_NOENT) {
                KVCM_LOG_DEBUG("ReportEvent DELETE batch returned ec [%d]; preserving per-location errors", batch_ec);
            }

            if (create_age_stats.count > 0) {
                for (const std::shared_ptr<MetricsCollector> &collector :
                     request_context_.GetMetricsCollectorsVehicle().GetMetricsCollectors()) {
                    EventReportMetricsCollector *event_collector =
                        dynamic_cast<EventReportMetricsCollector *>(collector.get());
                    if (event_collector && !event_collector->GetLocationLifetimeMetricsTags().empty()) {
                        event_collector->SetLocationLifetimeSample(
                            {create_age_stats.min_us, create_age_stats.max_us, create_age_stats.avg_us});
                        break;
                    }
                }
            }

            for (size_t k = 0; k < del_keys_aggr_.size(); ++k) {
                ErrorCode key_ec = EC_OK;
                if (k < per_location_ec.size() && per_location_ec[k].size() == delete_tasks_[k].size()) {
                    for (const ErrorCode &loc_ec : per_location_ec[k]) {
                        if (loc_ec != EC_OK && loc_ec != EC_NOENT) {
                            key_ec = loc_ec;
                            break;
                        }
                    }
                } else {
                    key_ec = EC_ERROR;
                }
                if (key_ec == EC_OK) {
                    continue;
                }
                MarkDeltaPhaseFailure(del_keys_aggr_[k], k, false, key_ec);
            }
            size_t missing_block_count = 0;
            for (const std::vector<bool> &missing_per_key : missing_delete_targets) {
                missing_block_count +=
                    static_cast<size_t>(std::count(missing_per_key.begin(), missing_per_key.end(), true));
            }
            if (missing_block_count > 0) {
                KVCM_LOG_DEBUG("trace_id [%s] | EVENT_BLOCK_DELETE: attempted to delete %zu non-existent block(s) "
                               "(block_key + medium) out of %zu unique target(s); treated as idempotent success, "
                               "instance [%s], host [%s], storage_type [%s]",
                               trace_id_.c_str(),
                               missing_block_count,
                               delete_target_count,
                               instance_id_.c_str(),
                               host_ip_port_.c_str(),
                               ToString(requested_type_).c_str());
            }
        }
    }

    void ApplySnapshot() {
        if (snapshot_commit_task_ && !snapshot_blocks_.empty()) {
            const int event_index = snapshot_commit_task_->event_index;
            // Compatibility spellings retain the full task validation before any write.
            // Canonical URIs reuse the compact parse results without reparsing.
            if (snapshot_has_compatibility_uris_) {
                for (ValidatedSnapshotBlock &block : snapshot_blocks_) {
                    bool requires_strict_validation = false;
                    for (int spec_index = 0; spec_index < block.source->specs_size(); ++spec_index) {
                        const std::string &uri = block.source->specs(spec_index).uri();
                        requires_strict_validation =
                            requires_strict_validation ||
                            snapshot_spec_infos_[block.spec_offset + spec_index].insertion_offset ==
                                kLegacySnapshotUri ||
                            uri.find('?') < uri.find("://") + 3;
                    }
                    if (!requires_strict_validation) {
                        continue;
                    }
                    MetaSearcher::ReplaceLocationSpecsTask task;
                    if (!BuildSnapshotTask(block, request_snapshot_version_, task)) {
                        per_item_ec_[event_index] = EC_BADARGS;
                        break;
                    }
                    task.prevalidated_total_size.reset();
                    per_item_ec_[event_index] = MetaSearcher::ValidateReplaceLocationSpecsTask(task, block.total_size);
                    if (per_item_ec_[event_index] != EC_OK) {
                        break;
                    }
                }
            }
            const bool preflight_failed = per_item_ec_[event_index] != EC_OK;
            size_t first_failed_key = snapshot_keys_.size();
            KeyVector keys;
            std::vector<size_t> task_offsets;
            std::vector<MetaSearcher::ReplaceLocationSpecsTask> tasks;
            std::vector<ErrorCode> per_key_ec;
            bool lease_attempted = false;
            ErrorCode lease_ec = EC_OK;
            MetaSearcher::MetadataWriteLease snapshot_write_lease;
            auto acquire_snapshot_write_lease = [&] {
                if (!lease_attempted) {
                    std::tie(lease_ec, snapshot_write_lease) = AcquireWriteLease();
                    lease_attempted = true;
                }
                return std::make_pair(lease_ec, snapshot_write_lease);
            };
            for (size_t batch_index = 0; !preflight_failed && batch_index < snapshot_batches_.size(); ++batch_index) {
                const std::vector<int32_t> &indices = snapshot_batches_[batch_index];
                keys.clear();
                keys.reserve(indices.size());
                task_offsets.assign(1, 0);
                task_offsets.reserve(indices.size() + 1);
                tasks.clear();
                tasks.reserve(indices.size());
                bool task_build_failed = false;
                for (const int32_t global_index : indices) {
                    keys.push_back(snapshot_keys_[global_index]);
                    for (size_t block_index = snapshot_block_offsets_[global_index];
                         block_index < snapshot_block_offsets_[global_index + 1];
                         ++block_index) {
                        MetaSearcher::ReplaceLocationSpecsTask task;
                        if (!BuildSnapshotTask(snapshot_blocks_[block_index], request_snapshot_version_, task)) {
                            per_item_ec_[event_index] = EC_BADARGS;
                            task_build_failed = true;
                            break;
                        }
                        task.borrowed_spec_storage = ResolveSpecStorage(task);
                        tasks.push_back(std::move(task));
                    }
                    if (task_build_failed) {
                        break;
                    }
                    task_offsets.push_back(tasks.size());
                }
                if (task_build_failed) {
                    break;
                }
                const ErrorCode replace_ec = meta_searcher_->BatchReplaceLocationSpecsFlat(
                    &request_context_, keys, task_offsets, tasks, per_key_ec, acquire_snapshot_write_lease);
                for (size_t key_index = 0; key_index < keys.size(); ++key_index) {
                    const ErrorCode key_ec = key_index < per_key_ec.size() ? per_key_ec[key_index] : EC_ERROR;
                    const size_t global_index = indices[key_index];
                    if (key_ec != EC_OK && global_index < first_failed_key) {
                        first_failed_key = global_index;
                        per_item_ec_[event_index] = key_ec;
                    }
                }
                if (replace_ec != EC_OK && per_item_ec_[event_index] == EC_OK) {
                    per_item_ec_[event_index] = replace_ec;
                }
            }
        }
    }

    void CommitSnapshot() {
        CacheManager *const manager = &manager_;
        if (snapshot_commit_task_) {
            const SnapshotCommitTask &task = *snapshot_commit_task_;
            bool snapshot_failed = per_item_ec_[task.event_index] != EC_OK;
            // Commit after writes are accepted and mirrored locally;
            // async Redis consumers need not have flushed their queues.
            if (!snapshot_failed) {
                const ErrorCode commit_ec = event_backend_->CommitSnapshotVersionIfGeneration(
                    task.reporter_key, task.version, mutation_lifecycle_generation_);
                if (commit_ec == EC_OK) {
                    snapshot_attempt_->active = false;
                } else {
                    KVCM_LOG_ERROR(
                        "trace_id [%s] | EVENT_BLOCK_SNAPSHOT: failed to publish host [%s] token [%s], ec [%d]",
                        trace_id_.c_str(),
                        task.reporter_key.host_ip_port.c_str(),
                        task.version.c_str(),
                        commit_ec);
                    per_item_ec_[task.event_index] = commit_ec;
                    snapshot_failed = true;
                }
            }
            if (snapshot_failed) {
                if (per_item_ec_[task.event_index] == EC_OK) {
                    per_item_ec_[task.event_index] = EC_ERROR;
                }
                snapshot_attempt_->Abort();
            } else if (!event_report_gc_cleanup_ && manager_.schedule_plan_executor_) {
                const std::shared_ptr<EventReportBackend> cleanup_backend = event_backend_;
                const auto primary_epoch = manager_.CapturePrimaryEpoch();
                const std::shared_ptr<EventCleanupCallbackState> cleanup_state = manager_.event_cleanup_callback_state_;
                uint64_t cleanup_epoch = 0;
                {
                    std::shared_lock<std::shared_mutex> cleanup_lease(cleanup_state->mutex);
                    if (cleanup_state->accepting) {
                        cleanup_epoch = cleanup_state->epoch;
                    }
                }
                if (!manager_.schedule_plan_executor_->SubmitTask(
                        [manager,
                         reporter_key_ = task.reporter_key,
                         version = task.version,
                         attempt_epoch = task.attempt_epoch,
                         lifecycle_generation = mutation_lifecycle_generation_ = mutation_lifecycle_generation_,
                         requested_type_ = requested_type_,
                         cleanup_backend,
                         cleanup_state,
                         cleanup_epoch,
                         primary_epoch] {
                            std::shared_lock<std::shared_mutex> cleanup_lease(cleanup_state->mutex);
                            if (!cleanup_state->accepting || cleanup_state->epoch != cleanup_epoch ||
                                !manager->PrimaryEpochIsCurrent(primary_epoch)) {
                                return;
                            }
                            const ErrorCode cleanup_ec = manager->CleanupStaleSnapshotLocations(reporter_key_,
                                                                                                version,
                                                                                                requested_type_,
                                                                                                cleanup_backend,
                                                                                                attempt_epoch,
                                                                                                lifecycle_generation);
                            if (cleanup_ec != EC_OK) {
                                KVCM_LOG_DEBUG("ReportEvent snapshot cleanup returned ec [%d]", cleanup_ec);
                            }
                        })) {
                    KVCM_LOG_WARN(
                        "trace_id [%s] | EVENT_BLOCK_SNAPSHOT: failed to submit stale-data scan for host [%s]",
                        trace_id_.c_str(),
                        task.reporter_key.host_ip_port.c_str());
                }
            }
        }
    }

    void ApplyHostDown() {
        CacheManager *const manager = &manager_;
        if (has_host_down_) {
            uint64_t gen_at_trigger = 0;
            const ErrorCode host_down_ec =
                event_backend_->UnregisterNodeForHostDown(instance_id_, host_ip_port_, gen_at_trigger);
            if (host_down_ec != EC_OK) {
                per_item_ec_[0] = host_down_ec;
            }
            const char *cleanup_mode = "none";
            if (host_down_ec == EC_OK) {
                if (event_report_gc_cleanup_) {
                    // Periodic GC observes the generation-checked tombstone;
                    // no per-event scan task is submitted.
                    cleanup_mode = "periodic_gc";
                } else {
                    const auto primary_epoch = manager_.CapturePrimaryEpoch();
                    const std::shared_ptr<EventCleanupCallbackState> cleanup_state =
                        manager_.event_cleanup_callback_state_;
                    uint64_t cleanup_epoch = 0;
                    {
                        std::shared_lock<std::shared_mutex> cleanup_lease(cleanup_state->mutex);
                        if (cleanup_state->accepting) {
                            cleanup_epoch = cleanup_state->epoch;
                        }
                    }
                    const auto cleanup = [manager,
                                          instance_id_ = instance_id_,
                                          host_ip_port_ = host_ip_port_,
                                          gen_at_trigger,
                                          requested_type_ = requested_type_,
                                          event_backend_ = event_backend_,
                                          cleanup_state,
                                          cleanup_epoch,
                                          primary_epoch] {
                        std::shared_lock<std::shared_mutex> cleanup_lease(cleanup_state->mutex);
                        if (!cleanup_state->accepting || cleanup_state->epoch != cleanup_epoch ||
                            !manager->PrimaryEpochIsCurrent(primary_epoch)) {
                            return;
                        }
                        manager->CleanupHostLocations(
                            instance_id_, host_ip_port_, gen_at_trigger, requested_type_, event_backend_);
                    };
                    bool cleanup_dispatched =
                        manager_.schedule_plan_executor_ && manager_.schedule_plan_executor_->SubmitTask(cleanup);
                    if (!cleanup_dispatched) {
                        KVCM_LOG_WARN("trace_id [%s] | HOST_DOWN: cleanup queue unavailable for host [%s], "
                                      "instance [%s], gen=%" PRIu64 "; running inline",
                                      trace_id_.c_str(),
                                      host_ip_port_.c_str(),
                                      instance_id_.c_str(),
                                      gen_at_trigger);
                        cleanup();
                        cleanup_mode = "legacy_inline";
                    } else {
                        cleanup_mode = "legacy_async";
                    }
                }
                KVCM_LOG_INFO("trace_id [%s] | HOST_DOWN: host [%s] removed from node table, cleanup_mode=%s "
                              "(gen=%" PRIu64 ")",
                              trace_id_.c_str(),
                              host_ip_port_.c_str(),
                              cleanup_mode,
                              gen_at_trigger);
            } else {
                KVCM_LOG_WARN("trace_id [%s] | HOST_DOWN: failed to end lifecycle for host [%s], "
                              "instance [%s], ec=%d",
                              trace_id_.c_str(),
                              host_ip_port_.c_str(),
                              instance_id_.c_str(),
                              host_down_ec);
            }
        }
    }

    void PropagateDeltaFailures() {
        if (index_write_stopped_) {
            // Independent DELETEs keep their actual outcome. Only folded events need
            // a shared retry result, even when some deletes have already succeeded.
            for (size_t i = 0; i < stopped_retry_parents_.size(); ++i) {
                ErrorCode &failure = per_item_ec_[StoppedRetryRoot(static_cast<int>(i))];
                if (failure == EC_OK) {
                    failure = per_item_ec_[i];
                }
            }
            for (size_t i = 0; i < stopped_retry_parents_.size(); ++i) {
                if (per_item_ec_[i] == EC_OK) {
                    per_item_ec_[i] = per_item_ec_[stopped_retry_parents_[i]];
                }
            }
            return;
        }
        for (const DeltaLocationMutation &location : delta_locations_) {
            ErrorCode group_failure = location.first_event_index != kInvalidDeltaEventIndex
                                          ? per_item_ec_[location.first_event_index]
                                          : EC_OK;
            for (std::uint32_t index = location.first_extra_event;
                 group_failure == EC_OK && index != kInvalidDeltaEventIndex;
                 index = delta_event_mutations_[index].next) {
                group_failure = per_item_ec_[delta_event_mutations_[index].event_index];
            }
            if (group_failure == EC_OK) {
                continue;
            }
            if (location.first_event_index != kInvalidDeltaEventIndex &&
                per_item_ec_[location.first_event_index] == EC_OK) {
                per_item_ec_[location.first_event_index] = group_failure;
            }
            for (std::uint32_t index = location.first_extra_event; index != kInvalidDeltaEventIndex;
                 index = delta_event_mutations_[index].next) {
                ErrorCode &ec = per_item_ec_[delta_event_mutations_[index].event_index];
                if (ec == EC_OK) {
                    ec = group_failure;
                }
            }
        }
    }

    static proto::meta::ErrorCode MapError(ErrorCode ec) {
        switch (ec) {
        case EC_OK:
            return proto::meta::OK;
        case EC_BADARGS:
            return proto::meta::INVALID_ARGUMENT;
        case EC_UNIMPLEMENTED:
            return proto::meta::UNSUPPORTED;
        case EC_INSTANCE_NOT_EXIST:
            return proto::meta::INSTANCE_NOT_EXIST;
        case EC_NODE_NOT_REGISTERED:
            return proto::meta::NODE_NOT_REGISTERED;
        case EC_SNAPSHOT_IN_PROGRESS:
            return proto::meta::SNAPSHOT_IN_PROGRESS;
        case EC_SNAPSHOT_RATE_LIMITED:
            return proto::meta::SNAPSHOT_RATE_LIMITED;
        case EC_SNAPSHOT_REQUIRED:
            return proto::meta::SNAPSHOT_REQUIRED;
        case EC_OUT_OF_LIMIT:
            return proto::meta::REACH_MAX_ENTITY_CAPACITY;
        default:
            return proto::meta::INTERNAL_ERROR;
        }
    }

    ErrorCode FinishResponse() {
        bool any_failure = false;
        ErrorCode first_failure = EC_OK;
        for (const ErrorCode ec : per_item_ec_) {
            if (ec != EC_OK) {
                any_failure = true;
                if (first_failure == EC_OK) {
                    first_failure = ec;
                }
            }
        }

        RefreshSnapshotResponse(request_created_generation_);
        if (any_failure) {
            std::map<std::pair<proto::meta::ReportEventType, proto::meta::ErrorCode>, size_t> failure_counts;
            size_t failed_item_count = 0;
            for (int i = 0; i < request_.events_size(); ++i) {
                if (per_item_ec_[i] == EC_OK) {
                    continue;
                }
                ++failed_item_count;
                ++failure_counts[{request_.events(i).event_type(), MapError(per_item_ec_[i])}];
            }
            std::string failure_summary;
            for (const std::pair<const std::pair<proto::meta::ReportEventType, proto::meta::ErrorCode>, size_t> &entry :
                 failure_counts) {
                const std::pair<proto::meta::ReportEventType, proto::meta::ErrorCode> &event_and_error = entry.first;
                const size_t count = entry.second;
                if (!failure_summary.empty()) {
                    failure_summary.append(", ");
                }
                const int event_type = static_cast<int>(event_and_error.first);
                const std::string event_type_name = proto::meta::ReportEventType_IsValid(event_type)
                                                        ? proto::meta::ReportEventType_Name(event_and_error.first)
                                                        : "EVENT_UNKNOWN(" + std::to_string(event_type) + ")";
                failure_summary.append(event_type_name)
                    .append(":")
                    .append(proto::meta::ErrorCode_Name(event_and_error.second))
                    .append("=")
                    .append(std::to_string(count));
            }
            KVCM_LOG_WARN("trace_id [%s] | ReportEvent partial failure: failed_items [%zu/%d], summary [%s], "
                          "instance [%s], host [%s], storage_type [%s]",
                          trace_id_.c_str(),
                          failed_item_count,
                          request_.events_size(),
                          failure_summary.c_str(),
                          instance_id_.c_str(),
                          host_ip_port_.c_str(),
                          ToString(requested_type_).c_str());
            for (const ErrorCode ec : per_item_ec_) {
                response_.add_item_results(MapError(ec));
            }
            response_status_.set_code(MapError(first_failure));
            std::string message = "ReportEvent partially failed; see item_results";
            if (snapshot_hint_) {
                message.append(". ").append(snapshot_hint_);
            } else if (index_write_stopped_ &&
                       std::find(per_item_ec_.begin(), per_item_ec_.end(), EC_OUT_OF_LIMIT) != per_item_ec_.end()) {
                message.append(". Group index writes paused at the stop watermark. Report removals with DELETE "
                               "or wait for index usage to reach the resume watermark before retrying.");
            }
            if (std::find(per_item_ec_.begin(), per_item_ec_.end(), EC_NOSPC) != per_item_ec_.end()) {
                message.append(". Index capacity exhausted. Check the key limit and local shard capacity "
                               "before retrying.");
            }
            response_status_.set_message(std::move(message));
            return EC_PARTIAL_OK;
        }
        response_status_.set_code(proto::meta::OK);
        return EC_OK;
    }

    // Borrow the caller and RPC inputs for this stack-local processor only.
    CacheManager &manager_;
    RequestContext &request_context_;
    const proto::meta::ReportEventRequest &request_;
    proto::meta::ReportEventResponse &response_;
    const std::string &trace_id_;
    const std::string &instance_id_;
    const std::string &host_ip_port_;
    proto::meta::Status &response_status_;
    const int events_size_;
    const size_t event_count_;

    DataStorageType requested_type_ = DataStorageType::DATA_STORAGE_TYPE_UNKNOWN;
    std::shared_ptr<DataStorageBackend> event_backend_holder_;
    std::shared_ptr<EventReportBackend> event_backend_;
    ReporterSnapshotKey reporter_key_;
    bool request_created_generation_ = false;
    bool event_report_gc_cleanup_ = false;
    bool index_write_stopped_ = false;
    const char *snapshot_hint_ = nullptr;
    std::unique_lock<std::mutex> recovery_lock_;
    std::shared_ptr<MetaSearcher> meta_searcher_;
    std::shared_ptr<const InstanceInfo> instance_info_;
    std::unordered_map<std::string_view, uint32_t> spec_name_ids_;
    std::vector<ErrorCode> per_item_ec_;
    std::optional<DeltaMutationGuard> delta_mutations_;
    uint64_t mutation_lifecycle_generation_ = 0;
    bool delta_snapshot_version_validated_ = false;

    bool has_heartbeat_ = false;
    bool has_host_down_ = false;
    std::vector<int> valid_heartbeat_indices_;
    std::vector<std::string> register_mediums_;
    std::map<std::string, std::string> heartbeat_status_;
    bool registration_items_prepared_ = false;
    bool registration_applied_ = false;
    ErrorCode register_ec_ = EC_OK;
    bool node_registration_ensured_ = false;
    std::unordered_map<std::string, RequestMediumState> medium_states_;
    SpecStorageMap spec_storages_;
    std::string_view last_medium_;
    RequestMediumState *last_medium_state_ = nullptr;

    std::vector<DeltaLocationMutation> delta_locations_;
    std::vector<DeltaSpecMutation> delta_spec_mutations_;
    std::vector<DeltaEventMutation> delta_event_mutations_;
    std::vector<int> stopped_retry_parents_;
    bool has_materialized_delta_add_ = false;
    bool has_materialized_delta_delete_ = false;
    size_t delta_slot_mask_ = 0;
    std::vector<size_t> delta_location_slots_;
    bool delta_locations_sorted_ = true;

    std::vector<ValidatedSnapshotBlock> snapshot_blocks_;
    std::vector<CanonicalSnapshotUriAppendInfo> snapshot_spec_infos_;
    KeyVector snapshot_keys_;
    std::vector<size_t> snapshot_block_offsets_;
    std::vector<std::vector<int32_t>> snapshot_batches_;
    bool snapshot_has_compatibility_uris_ = false;
    std::string request_snapshot_version_;
    std::optional<SnapshotAttemptGuard> snapshot_attempt_;
    std::optional<SnapshotCommitTask> snapshot_commit_task_;

    std::vector<size_t> ordered_delta_location_indices_;
    KeyVector add_keys_aggr_;
    std::vector<MetaSearcher::MergeLocationSpecsTask> merge_tasks_;
    std::vector<size_t> merge_task_offsets_;
    KeyVector del_keys_aggr_;
    std::vector<std::vector<MetaSearcher::DeleteLocationSpecsTask>> delete_tasks_;
};

ErrorCode CacheManager::ReportEvent(RequestContext *request_context,
                                    const proto::meta::ReportEventRequest *request,
                                    proto::meta::ReportEventResponse *response) {
    SPAN_TRACER(request_context);
    proto::meta::Status &status = *response->mutable_header()->mutable_status();
    DataStorageType storage_type = DataStorageType::DATA_STORAGE_TYPE_UNKNOWN;
    const ErrorCode validation_ec =
        ValidateReportEventRequest(request_context->trace_id(), *request, status, storage_type);
    if (validation_ec != EC_OK) {
        return validation_ec;
    }
    if (const auto ec = CheckFixedBlockInstance(request_context, request->instance_id()); ec != EC_OK) {
        status.set_code(ToPbError<proto::meta::ErrorCode>(ec));
        status.set_message(kKvMetaApiRequired);
        return ec;
    }
    if (request->events_size() == 0) {
        return EC_OK;
    }
    ReportEventProcessor processor(*this, *request_context, *request, *response, status, storage_type);
    return processor.Run();
}

void CacheManager::CleanupHostLocations(const std::string &instance_id,
                                        const std::string &host_ip_port,
                                        uint64_t cleanup_generation,
                                        DataStorageType storage_type,
                                        const std::shared_ptr<EventReportBackend> &expected_backend) {
    const auto primary_epoch = CapturePrimaryEpoch();
    if (!PrimaryEpochIsCurrent(primary_epoch)) {
        return;
    }
    if (!IsCurrentEventReportBackend(registry_manager_, instance_id, storage_type, expected_backend)) {
        KVCM_LOG_INFO("CleanupHostLocations: skipping stale backend incarnation for host [%s] instance [%s]",
                      host_ip_port.c_str(),
                      instance_id.c_str());
        return;
    }
    const auto &event_backend = expected_backend;

    uint64_t current_gen = event_backend->GetNodeGeneration(instance_id, host_ip_port);
    if (current_gen != cleanup_generation) {
        KVCM_LOG_INFO("CleanupHostLocations: skipping stale cleanup for host [%s] instance [%s] "
                      "(trigger_gen=%" PRIu64 ", current_gen=%" PRIu64 " — node re-registered)",
                      host_ip_port.c_str(),
                      instance_id.c_str(),
                      cleanup_generation,
                      current_gen);
        return;
    }

    auto meta_searcher = meta_searcher_manager_->GetMetaSearcher(instance_id);
    if (!meta_searcher) {
        KVCM_LOG_WARN("CleanupHostLocations: meta searcher not found for instance [%s]", instance_id.c_str());
        return;
    }

    RequestContext cleanup_ctx("cleanup_host_" + host_ip_port);
    const std::string host_suffix = event_backend->HostSuffix(host_ip_port);

    auto backend_is_current =
        [this, primary_epoch, registry_manager = registry_manager_, instance_id, storage_type, event_backend] {
            return PrimaryEpochIsCurrent(primary_epoch) &&
                   IsCurrentEventReportBackend(registry_manager, instance_id, storage_type, event_backend);
        };
    auto abort_if_reregistered =
        [event_backend, instance_id, host_ip_port, cleanup_generation, backend_is_current]() -> bool {
        return !backend_is_current() ||
               event_backend->GetNodeGeneration(instance_id, host_ip_port) != cleanup_generation;
    };
    auto acquire_cleanup_lease = [event_backend, instance_id, host_ip_port, cleanup_generation, backend_is_current] {
        EventReportBackend::LifecycleMutationLease lease;
        if (!backend_is_current()) {
            return std::make_pair(EC_MISMATCH, MetaSearcher::MetadataWriteLease{});
        }
        const ErrorCode ec =
            event_backend->AcquireLifecycleCleanupLease({instance_id, host_ip_port}, cleanup_generation, lease);
        // Keep the global lock order DataStorageManager -> backend lifecycle.
        // Re-entering backend_is_current() while holding this lease would
        // invert UnRegisterStorage's DataStorageManager -> Close order.
        return std::make_pair(ec, std::static_pointer_cast<void>(std::move(lease)));
    };

    auto ec = meta_searcher->CleanupLocationsByHost(&cleanup_ctx,
                                                    host_suffix,
                                                    storage_type,
                                                    /*scan_batch_size=*/1000,
                                                    abort_if_reregistered,
                                                    acquire_cleanup_lease);

    if (ec == EC_OK) {
        KVCM_LOG_INFO("CleanupHostLocations: finished cleaning host [%s] from instance [%s]",
                      host_ip_port.c_str(),
                      instance_id.c_str());
    } else {
        KVCM_LOG_WARN("CleanupHostLocations: finished with partial failures for host [%s] instance [%s]",
                      host_ip_port.c_str(),
                      instance_id.c_str());
    }
}

ErrorCode CacheManager::CleanupStaleSnapshotLocations(const ReporterSnapshotKey &reporter_key,
                                                      const std::string &snapshot_version,
                                                      DataStorageType storage_type,
                                                      const std::shared_ptr<EventReportBackend> &event_backend,
                                                      uint64_t snapshot_attempt_epoch,
                                                      uint64_t lifecycle_generation) {
    const auto primary_epoch = CapturePrimaryEpoch();
    if (!PrimaryEpochIsCurrent(primary_epoch)) {
        return EC_OK;
    }
    if (!IsCurrentEventReportBackend(registry_manager_, reporter_key.instance_id, storage_type, event_backend)) {
        return EC_OK;
    }
    if (!event_backend || snapshot_version.empty() || event_backend->GetStorageType() != storage_type ||
        event_backend->GetSnapshotVersion(reporter_key) != snapshot_version ||
        (snapshot_attempt_epoch != 0 &&
         event_backend->GetSnapshotAttemptEpoch(reporter_key) != snapshot_attempt_epoch)) {
        return EC_OK;
    }
    auto meta_searcher = meta_searcher_manager_->GetMetaSearcher(reporter_key.instance_id);
    if (!meta_searcher) {
        KVCM_LOG_WARN("CleanupStaleSnapshotLocations: meta searcher not found for instance [%s]",
                      reporter_key.instance_id.c_str());
        return EC_NOENT;
    }

    const auto scan_begin = std::chrono::steady_clock::now();
    RequestContext cleanup_ctx("reclaim_snapshot_" + reporter_key.host_ip_port);
    auto should_delete = [this, primary_epoch, event_backend, reporter_key, snapshot_attempt_epoch](
                             int64_t, const std::string &location_id, const CacheLocation &location) {
        if (!PrimaryEpochIsCurrent(primary_epoch)) {
            return false;
        }
        if (snapshot_attempt_epoch != 0 &&
            event_backend->GetSnapshotAttemptEpoch(reporter_key) != snapshot_attempt_epoch) {
            return false;
        }
        std::string medium;
        std::string reporter_host;
        return event_backend->ParseLocationId(location_id, medium, reporter_host) &&
               reporter_host == reporter_key.host_ip_port &&
               IsSnapshotLocationStaleForCleanup(
                   event_backend.get(), reporter_key.instance_id, location, /*preserve_in_flight=*/true);
    };
    auto backend_is_current =
        [this, primary_epoch, registry_manager = registry_manager_, reporter_key, storage_type, event_backend] {
            return PrimaryEpochIsCurrent(primary_epoch) &&
                   IsCurrentEventReportBackend(registry_manager, reporter_key.instance_id, storage_type, event_backend);
        };
    auto should_abort = [event_backend, reporter_key, snapshot_attempt_epoch, backend_is_current] {
        return !backend_is_current() || (snapshot_attempt_epoch != 0 && event_backend->GetSnapshotAttemptEpoch(
                                                                            reporter_key) != snapshot_attempt_epoch);
    };
    if (lifecycle_generation == 0) {
        lifecycle_generation = event_backend->GetNodeGeneration(reporter_key.instance_id, reporter_key.host_ip_port);
    }
    auto acquire_cleanup_lease = [event_backend,
                                  reporter_key,
                                  snapshot_version,
                                  snapshot_attempt_epoch,
                                  lifecycle_generation,
                                  backend_is_current] {
        EventReportBackend::LifecycleMutationLease lease;
        if (!backend_is_current()) {
            return std::make_pair(EC_MISMATCH, MetaSearcher::MetadataWriteLease{});
        }
        const ErrorCode ec = event_backend->AcquireSnapshotCleanupLease(
            reporter_key, lifecycle_generation, snapshot_version, snapshot_attempt_epoch, lease);
        // Do not query DataStorageManager again while holding the backend
        // lifecycle lease; storage unregister takes those locks in the
        // opposite (global-manager then backend) order.
        return std::make_pair(ec, std::static_pointer_cast<void>(std::move(lease)));
    };
    const ErrorCode ec = meta_searcher->CleanupLocationsByPredicate(&cleanup_ctx,
                                                                    storage_type,
                                                                    /*scan_batch_size=*/1000,
                                                                    std::move(should_delete),
                                                                    std::move(should_abort),
                                                                    std::move(acquire_cleanup_lease));
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - scan_begin).count();
    KVCM_LOG_INFO("SnapshotReclaimer: scanned instance [%s] host [%s] token [%s] in [%" PRId64 "] ms, ec [%d]",
                  reporter_key.instance_id.c_str(),
                  reporter_key.host_ip_port.c_str(),
                  snapshot_version.c_str(),
                  static_cast<int64_t>(elapsed_ms),
                  ec);
    if (metrics_registry_) {
        const MetricsTags metrics_tags = {
            {"instance_id", reporter_key.instance_id},
            {"host", reporter_key.host_ip_port},
            {"type", ToString(storage_type)},
        };
        REPORT_DYNAMIC_GAUGE_(metrics_registry_,
                              "event_report.snapshot_cleanup_scan_latency_ms",
                              metrics_tags,
                              static_cast<double>(elapsed_ms));
    }
    return ec;
}

ErrorCode CacheManager::TryCreateMetaSearcher(RequestContext *request_context, const std::string &instance_id) {
    SPAN_TRACER(request_context);
    if (idle_reclaim_supported_ &&
        !RememberIdleInstance(registry_manager_->GetInstanceInfo(request_context, instance_id))) {
        return EC_INSTANCE_NOT_EXIST;
    }
    const std::string &trace_id = request_context->trace_id();
    const auto check_loc_data_exist = GetCheckLocDataExistFunc(instance_id);
    const auto submit_del_req = GetSubmitDelReqFunc(instance_id);
    ErrorCode failure = EC_ERROR;
    auto meta_searcher = meta_searcher_manager_->TryCreateMetaSearcher(
        request_context, instance_id, check_loc_data_exist, submit_del_req, &failure);
    if (!meta_searcher) {
        RETURN_IF_EC_NOT_OK_WITH_LOG(WARN, failure, "create meta searcher failed");
    }
    PREFIX_LOG(INFO, "create meta searcher success");
    return EC_OK;
}

ErrorCode CacheManager::CheckFixedBlockInstance(RequestContext *request_context, const std::string &instance_id) const {
    // Ordinary caller-selected prefixes are allowed; only the complete object
    // schema is isolated. Avoid another registry lookup on the usual KV path.
    if (!HasKvMetaInternalInstanceId(instance_id)) {
        return EC_OK;
    }
    auto instance = registry_manager_->GetInstanceInfo(request_context, instance_id);
    if (!instance) {
        instance = registry_manager_->GetRemovingInstanceInfo(instance_id);
    }
    if (instance && IsKvMetaInstance(*instance)) {
        request_context->error_tracer()->AddErrorMsg(kKvMetaApiRequired);
        return EC_BADARGS;
    }
    return EC_OK;
}

std::pair<ErrorCode, std::shared_ptr<MetaSearcher>>
CacheManager::CheckInputAndGetMetaSearcher(RequestContext *request_context,
                                           const std::string &instance_id,
                                           const KeyVector &keys,
                                           const TokenIdsVector &tokens,
                                           MetadataReplicaStore *replica) const {
    SPAN_TRACER(request_context);
    const std::string &trace_id = request_context->trace_id();
    if (replica) {
        if (!registry_manager_ || !registry_manager_->IsRecoverComplete()) {
            return {EC_SERVICE_NOT_LEADER, nullptr};
        }
        const auto instance = registry_manager_->GetInstanceInfo(request_context, instance_id);
        if (!instance || IsKvMetaInstance(*instance)) {
            return {EC_INSTANCE_NOT_EXIST, nullptr};
        }
        if (keys.empty() && tokens.empty()) {
            return {EC_BADARGS, nullptr};
        }
        return {EC_OK, std::shared_ptr<MetaSearcher>(new MetaSearcher(*replica, instance_id))};
    }
    if (const auto ec = CheckFixedBlockInstance(request_context, instance_id); ec != EC_OK) {
        return {ec, nullptr};
    }
    auto meta_searcher = meta_searcher_manager_->GetMetaSearcher(instance_id);
    if (!meta_searcher) {
        PREFIX_LOG(WARN, "meta searcher not found");
        request_context->error_tracer()->AddErrorMsg("instance not exist");
        return {EC_INSTANCE_NOT_EXIST, nullptr};
    }
    if (keys.empty() && tokens.empty()) {
        PREFIX_LOG(WARN, "empty input");
        request_context->error_tracer()->AddErrorMsg("empty input");
        return {EC_BADARGS, nullptr};
    }
    return {EC_OK, meta_searcher};
}

std::pair<ErrorCode, int64_t> CacheManager::GetBlockSize(RequestContext *request_context,
                                                         const std::string &instance_id) const {
    SPAN_TRACER(request_context);
    const std::string &trace_id = request_context->trace_id();
    auto instance_info = registry_manager_->GetInstanceInfo(request_context, instance_id);
    if (!instance_info) {
        RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(WARN, EC_INSTANCE_NOT_EXIST, int64_t, "instance not found");
    };
    int64_t block_size = instance_info->block_size();
    if (block_size <= 0) {
        request_context->error_tracer()->AddErrorMsg("tokens size per block error");
        RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(WARN, EC_BADARGS, int64_t, "tokens size per block error [%ld]", block_size);
    };
    return {EC_OK, block_size};
}

std::string CacheManager::GetStorageConfigStr(RequestContext *request_context, const std::string &instance_id) const {
    SPAN_TRACER(request_context);
    const auto &trace_id = request_context->trace_id();
    auto all_configs = registry_manager_->data_storage_manager()->ListStorageConfig();
    auto instance_info = registry_manager_->GetInstanceInfo(request_context, instance_id);
    if (instance_info == nullptr) {
        PREFIX_LOG(WARN, "instance not found");
        return {};
    }
    const auto &instance_group_name = instance_info->instance_group_name();
    auto [ec, instance_group] = registry_manager_->GetInstanceGroup(request_context, instance_group_name);
    if (instance_group == nullptr) {
        PREFIX_LOG(WARN, "instance group not found: %s", instance_group_name.c_str());
        return {};
    }
    // storage_candidates only describes normal write placement. Tiered migration may move data to a
    // source/target storage that is intentionally not a normal write candidate, but workers still need
    // the corresponding SDK config to read copied data or write data directed by a migration mark.
    std::set<std::string_view> accessible_storage_names(instance_group->storage_candidates().begin(),
                                                        instance_group->storage_candidates().end());
    const auto cache_config = instance_group->cache_config();
    if (cache_config != nullptr) {
        for (const auto &strategy : cache_config->migration_strategies()) {
            if (strategy == nullptr) {
                continue;
            }
            accessible_storage_names.insert(strategy->source_storage_name());
            accessible_storage_names.insert(strategy->target_storage_name());
        }
    }
    // TODO : try optimize these copy operation
    std::vector<const StorageConfig *> result;
    for (const auto &config : all_configs) {
        // dummy backend is server-internal (testing only);
        // clients have no SDK for it and would fail on init
        if (config.type() == DataStorageType::DATA_STORAGE_TYPE_DUMMY) {
            continue;
        }
        if (accessible_storage_names.find(config.global_unique_name()) != accessible_storage_names.end()) {
            result.push_back(&config);
        }
    }
    return Jsonizable::ToJsonString(result);
}

ErrorCode CacheManager::GetCacheLocationByQueryType(MetaSearcher *meta_searcher,
                                                    RequestContext *request_context,
                                                    const std::string &instance_id,
                                                    QueryType query_type,
                                                    const KeyVector &keys,
                                                    const BlockMask &block_mask,
                                                    int32_t sw_size,
                                                    CacheLocationVector &cache_locations,
                                                    const std::vector<std::string> &requested_specs,
                                                    LocationsPerKey *out_source_candidates) const {
    SPAN_TRACER(request_context);
    const std::string &trace_id = request_context->trace_id();
    const bool replica = meta_searcher->replica_ != nullptr;
    auto policy =
        replica ? std::make_unique<StaticWeightSLPolicy>() : genSelectLocationPolicy(request_context, instance_id);
    if (policy == nullptr) {
        return EC_ERROR;
    }
    const auto check_loc_data_exist = replica ? CheckLocDataExistFunc{} : GetRequestCheckLocDataExistFunc(instance_id);
    const auto check_storage_locations_exist =
        replica ? MetaSearcher::CheckStorageLocationsExistFunc{} : GetCheckStorageLocationsExistFunc();
    LocationsPerKey *source_candidates = replica ? nullptr : out_source_candidates;
    ErrorCode ec = EC_ERROR;
    switch (query_type) {
    case QueryType::QT_BATCH_GET: {
        ec = meta_searcher->BatchGetBestLocation(request_context,
                                                 keys,
                                                 cache_locations,
                                                 policy.get(),
                                                 requested_specs,
                                                 check_loc_data_exist,
                                                 check_storage_locations_exist,
                                                 source_candidates);
        break;
    }
    case QueryType::QT_PREFIX_MATCH: {
        ec = meta_searcher->PrefixMatch(request_context,
                                        keys,
                                        block_mask,
                                        cache_locations,
                                        policy.get(),
                                        requested_specs,
                                        check_loc_data_exist,
                                        check_storage_locations_exist,
                                        source_candidates);
        break;
    }
    case QueryType::QT_REVERSE_ROLL_SW_MATCH: {
        if (sw_size <= 0 || keys.size() < static_cast<size_t>(sw_size)) {
            request_context->error_tracer()->AddErrorMsg("QT_REVERSE_ROLL_SW_MATCH bad args");
            RETURN_IF_EC_NOT_OK_WITH_LOG(WARN, EC_BADARGS, "bad keys size: %zu, %d", keys.size(), sw_size);
        }
        ec = meta_searcher->ReverseRollSlideWindowMatch(request_context,
                                                        keys,
                                                        sw_size,
                                                        cache_locations,
                                                        policy.get(),
                                                        requested_specs,
                                                        check_loc_data_exist,
                                                        check_storage_locations_exist,
                                                        source_candidates);
        break;
    }
    default:
        return EC_BADARGS;
    }
    if (ec == EC_OK && query_type != QueryType::QT_PREFIX_MATCH) {
        auto instance_info = registry_manager_->GetInstanceInfo(request_context, instance_id);
        if (instance_info == nullptr) {
            request_context->error_tracer()->AddErrorMsg("instance not found");
            RETURN_IF_EC_NOT_OK_WITH_LOG(WARN, EC_INSTANCE_NOT_EXIST, "instance not found");
        }
        if (query_type == QueryType::QT_REVERSE_ROLL_SW_MATCH) {
            std::vector<uint32_t> spec_name_ids;
            FillEmptyLocationSpecs(instance_info, spec_name_ids, cache_locations);
        }
    }
    return ec;
}

ErrorCode CacheManager::ValidateHotReplica(const std::vector<MetadataReplicationOrigin> &origins,
                                           bool verify_persistent_catalog,
                                           const std::vector<std::string> &retired) const {
    if (!registry_manager_ || !registry_manager_->IsRecoverComplete()) {
        return EC_TIMEOUT;
    }
    if (origins.empty() || (!nacos_replica_registry_ && !registry_manager_->ListRemovingInstanceInfos().empty())) {
        return EC_MISMATCH;
    }
    RequestContext context("validate-hot-replica");
    const auto [groups_ec, groups] = registry_manager_->ListInstanceGroup(&context);
    if (groups_ec != EC_OK) {
        return groups_ec;
    }
    std::map<std::string, std::shared_ptr<const InstanceInfo>> instances;
    for (const auto &group : groups) {
        const auto [ec, registered] = registry_manager_->ListInstanceInfo(&context, group->name());
        if (ec != EC_OK) {
            return ec;
        }
        for (const auto &instance : registered) {
            if (!instance || !instances.emplace(instance->instance_id(), instance).second) {
                return EC_MISMATCH;
            }
        }
    }
    if (verify_persistent_catalog) {
        RegistryManager::InstanceCatalog persisted_instances;
        RegistryManager::GroupCatalog persisted_groups;
        std::map<std::string, StorageConfig> persisted_storages;
        std::vector<std::string> observed;
        const auto ec = registry_manager_->ReadPersistentInstanceCatalog(
            persisted_instances, persisted_groups, &persisted_storages, &observed);
        if (ec != EC_OK) {
            return ec;
        }
        if (!retired.empty()) {
            if (observed != retired) {
                return EC_MISMATCH;
            }
            for (const auto &id : retired) {
                instances.erase(id);
            }
        }
        if (persisted_instances.size() != instances.size() ||
            registry_manager_->RefreshReplicaGroupCapacities(persisted_groups) != EC_OK) {
            return EC_MISMATCH;
        }
        for (const auto &[id, instance] : instances) {
            const auto found = persisted_instances.find(id);
            if (found == persisted_instances.end() || found->second->ToJsonString() != instance->ToJsonString()) {
                return EC_MISMATCH;
            }
        }
        const auto [storage_ec, storages] = registry_manager_->ListStorage(&context);
        if (storage_ec != EC_OK || storages.size() != persisted_storages.size()) {
            return storage_ec == EC_OK ? EC_MISMATCH : storage_ec;
        }
        for (const auto &storage : storages) {
            const auto found = persisted_storages.find(storage.global_unique_name());
            if (found == persisted_storages.end() || found->second.ToJsonString() != storage.ToJsonString()) {
                return EC_MISMATCH;
            }
        }
    }
    if (instances.size() != origins.size()) {
        return EC_MISMATCH;
    }
    std::unordered_set<std::string> seen;
    const auto &source = origins.front();
    for (const auto &origin : origins) {
        const auto found = instances.find(origin.instance_id);
        if (found == instances.end() || !seen.insert(origin.instance_id).second || origin.group_id.empty() ||
            origin.source_id.empty() || origin.history_id.empty() || origin.instance_generation.empty() ||
            origin.baseline_id.empty() || origin.leader_epoch == 0 || origin.lane_count == 0 ||
            origin.hash_version != 1 || origin.registration_fingerprint.empty() || origin.group_id != source.group_id ||
            origin.source_id != source.source_id || origin.history_id != source.history_id ||
            origin.baseline_id != source.baseline_id || origin.leader_epoch != source.leader_epoch) {
            return EC_MISMATCH;
        }
        const auto &instance = found->second;
        const auto group = registry_manager_->GetInstanceGroupConfig(instance->instance_group_name());
        const auto cache = group ? group->cache_config() : nullptr;
        const auto config = cache ? cache->meta_indexer_config() : nullptr;
        const auto storage = config ? config->GetMetaStorageBackendConfig() : nullptr;
        if (!storage || IsKvMetaInstance(*instance) || storage->GetStorageType() != META_CACHED_BACKEND_TYPE_STR ||
            !storage->GetMemoryPrimary()) {
            return EC_CONFIG_ERROR;
        }
        const auto uri = StandardUri::FromUri(storage->GetStorageUri());
        if (!uri.Valid() || uri.GetParam("persistent_type") != META_ROCKS_BACKEND_TYPE_STR ||
            (!uri.GetParam("cache_type").empty() && uri.GetParam("cache_type") != META_LOCAL_BACKEND_TYPE_STR) ||
            !MetaIndexerManager::MatchesRegistration(*instance, *config, origin.registration_fingerprint)) {
            return EC_MISMATCH;
        }
    }
    return EC_OK;
}

ErrorCode CacheManager::AdoptHotReplica(MetadataReplicaStore &store,
                                        const std::vector<MetadataReplicationOrigin> &origins,
                                        bool *fully_adopted,
                                        const std::vector<std::string> &retired) {
    if (fully_adopted) {
        *fully_adopted = false;
    }
    std::lock_guard recover_guard(recover_run_mutex_);
    auto ec = ValidateHotReplica(origins, true, retired);
    if (ec != EC_OK) {
        return ec;
    }
    if (meta_indexer_manager_->GetIndexerSize() != 0) {
        return EC_EXIST;
    }
    std::vector<MetadataReplicationOrigin> current;
    ec = store.GetHotOrigins(current, /*include_deleting=*/true);
    std::vector<MetadataReplicationOrigin> deleting;
    if (nacos_replica_registry_) {
        for (auto it = current.begin(); it != current.end();) {
            const auto pending = registry_manager_->GetRemovingInstanceInfo(it->instance_id);
            if (!pending) {
                ++it;
                continue;
            }
            const auto group = registry_manager_->GetInstanceGroupConfig(pending->instance_group_name());
            const auto config = group && group->cache_config() ? group->cache_config()->meta_indexer_config() : nullptr;
            auto original = *pending;
            original.set_state(InstanceInfo::State::kServing);
            original.set_idle_removal_id({});
            if (!config || !MetaIndexerManager::MatchesRegistration(original, *config, it->registration_fingerprint)) {
                return EC_MISMATCH;
            }
            deleting.push_back(*it);
            it = current.erase(it);
        }
    }
    if (!retired.empty()) {
        current.erase(std::remove_if(current.begin(), current.end(), [&](const auto &origin) {
                          return std::find(retired.begin(), retired.end(), origin.instance_id) != retired.end();
                      }),
                      current.end());
    }
    if (ec != EC_OK || current.size() != origins.size()) {
        return ec == EC_OK ? EC_MISMATCH : ec;
    }
    std::map<std::string, MetadataReplicationOrigin> expected;
    for (const auto &origin : origins) {
        expected.emplace(origin.instance_id, origin);
    }
    for (const auto &origin : current) {
        const auto found = expected.find(origin.instance_id);
        if (found == expected.end()) {
            return EC_MISMATCH;
        }
        const auto &match = found->second;
        if (origin.source_id != match.source_id || origin.history_id != match.history_id ||
            origin.instance_generation != match.instance_generation || origin.leader_epoch != match.leader_epoch ||
            origin.group_id != match.group_id || origin.baseline_id != match.baseline_id ||
            origin.lane_count != match.lane_count || origin.hash_version != match.hash_version ||
            origin.registration_fingerprint != match.registration_fingerprint) {
            return EC_MISMATCH;
        }
    }
    RequestContext context("adopt-hot-replica");
    std::unordered_set<std::shared_ptr<GroupCacheBudget>> budgets;
    for (const auto &origin : origins) {
        const auto instance = registry_manager_->GetInstanceInfo(&context, origin.instance_id);
        const auto group =
            instance ? registry_manager_->GetInstanceGroupConfig(instance->instance_group_name()) : nullptr;
        if (!group || !group->cache_config()) {
            return EC_MISMATCH;
        }
        pending_hot_runtimes_.push_back(std::make_unique<MetadataStoreRuntime>());
        auto &runtime = *pending_hot_runtimes_.back();
        ec = store.TakeHotRuntime(origin.instance_id, runtime);
        if (ec != EC_OK) {
            return ec;
        }
        ec = meta_indexer_manager_->AdoptHotMetaIndexer(
            group->cache_config()->meta_indexer_config(), group->revisit_interval_buckets(), instance, runtime);
        if (ec != EC_OK) {
            return ec;
        }
        pending_hot_runtimes_.pop_back();
        if (group->cache_budget()) {
            budgets.insert(group->cache_budget());
        }
        ec = TryCreateMetaSearcher(&context, origin.instance_id);
        if (ec != EC_OK) {
            return ec;
        }
    }
    // Keep the removal evidence without publishing a searcher or including it in the next replication stream.
    for (const auto &copy : deleting) {
        const auto pending = registry_manager_->GetRemovingInstanceInfo(copy.instance_id);
        const auto group = pending ? registry_manager_->GetInstanceGroupConfig(pending->instance_group_name()) : nullptr;
        if (!group || !group->cache_config()) {
            return EC_MISMATCH;
        }
        pending_hot_runtimes_.push_back(std::make_unique<MetadataStoreRuntime>());
        auto &runtime = *pending_hot_runtimes_.back();
        auto index = std::make_shared<MetaIndexer>(pending);
        ec = store.TakeHotRuntime(copy.instance_id, runtime, /*for_removal=*/true);
        if (ec == EC_OK) {
            ec = index->InitFromHotRuntime(group->cache_config()->meta_indexer_config(), runtime);
        }
        if (ec != EC_OK) {
            return ec;
        }
        deleting_replicas_.emplace(copy.instance_id, std::move(index));
        pending_hot_runtimes_.pop_back();
    }
    // A failed catalog read before transfer must leave the entire frozen copy eligible for retry.
    if (!retired.empty()) {
        registry_manager_->DiscardRetired(retired);
        store.DiscardRetired(retired);
    }
    // Sample once per group before serving, including data received while on standby.
    for (const auto &budget : budgets) {
        budget->Refresh();
    }
    if (fully_adopted) {
        *fully_adopted = true;
    }
    return ValidateHotReplica(origins, true);
}

ErrorCode CacheManager::DoRecoverOnce() {
    // Cleanup must wait for all instance workers.
    std::lock_guard<std::mutex> recover_guard(recover_run_mutex_);
    ActivateEventCleanupCallbacks();
    if (!registry_manager_) {
        KVCM_LOG_ERROR("CacheManager do recover failed, registry_manager is nullptr");
        return EC_ERROR;
    }
    std::atomic<size_t> error_count{0};
    std::vector<std::string> instance_ids;
    auto request_context = std::make_shared<RequestContext>("cache_manager_recover_trace");
    auto [ec1, instance_groups] = registry_manager_->ListInstanceGroup(request_context.get());
    if (ec1 != EC_OK) {
        KVCM_LOG_WARN("CacheManager ListInstanceGroup failed when recover, ec[%d], will retry later", ec1);
        return EC_ERROR;
    }
    for (const auto &instance_group : instance_groups) {
        std::string group_name = instance_group->name();
        auto [ec2, instance_infos] = registry_manager_->ListInstanceInfo(request_context.get(), group_name);
        if (ec2 != EC_OK) {
            KVCM_LOG_WARN("CacheManager ListInstanceInfo failed when recover, skip. ec[%d] instance_group name[%s]",
                          ec2,
                          group_name.c_str());
            ++error_count;
            continue;
        }
        for (const auto &instance_info : instance_infos) {
            instance_ids.push_back(instance_info->instance_id());
        }
    }

    constexpr int32_t kDefaultRecoverConcurrency = 8;
    int32_t concurrency = EnvUtil::GetEnv<int32_t>(
        "kvcm.cache_manager.recover_instance_concurrency",
        EnvUtil::GetEnv<int32_t>("kvcm_cache_manager_recover_instance_concurrency", kDefaultRecoverConcurrency));
    if (concurrency <= 0 || concurrency > 64) {
        KVCM_LOG_WARN(
            "invalid recover_instance_concurrency[%d], using default[%d]", concurrency, kDefaultRecoverConcurrency);
        concurrency = kDefaultRecoverConcurrency;
    }
    const auto begin = std::chrono::steady_clock::now();
    std::atomic<size_t> completed{0};
    const auto workers_ec = RunBoundedParallel(instance_ids.size(), concurrency, [&](size_t index) {
        const auto &instance_id = instance_ids[index];
        try {
            RequestContext instance_context("cache_manager_recover_trace/" + instance_id);
            std::shared_lock<std::shared_mutex> lifecycle_guard(metrics_lifecycle_->mut_);
            // Recheck under the removal fence; never re-register a stale snapshot.
            const auto instance_info = registry_manager_->GetInstanceInfo(&instance_context, instance_id);
            if (instance_info) {
                const auto ec = TryCreateMetaSearcher(&instance_context, instance_id);
                if (ec != EC_OK) {
                    ++error_count;
                    KVCM_LOG_WARN(
                        "CacheManager recover instance failed, ec[%d] instance_id[%s]", ec, instance_id.c_str());
                }
            } else {
                KVCM_LOG_INFO("CacheManager recover skipped removed instance[%s]", instance_id.c_str());
            }
        } catch (const std::exception &e) {
            ++error_count;
            KVCM_LOG_ERROR(
                "CacheManager recover instance threw, instance_id[%s], error[%s]", instance_id.c_str(), e.what());
        } catch (...) {
            ++error_count;
            KVCM_LOG_ERROR("CacheManager recover instance threw, instance_id[%s]", instance_id.c_str());
        }
        const auto elapsed =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - begin).count();
        const size_t done = completed.fetch_add(1, std::memory_order_relaxed) + 1;
        KVCM_LOG_INFO("CacheManager recover progress[%zu/%zu], instance_id[%s], elapsed_ms[%ld]",
                      done,
                      instance_ids.size(),
                      instance_id.c_str(),
                      static_cast<int64_t>(elapsed));
        // Keep recovering other instances after a failure.
        return EC_OK;
    });
    if (workers_ec != EC_OK) {
        ++error_count;
        KVCM_LOG_ERROR("CacheManager recovery workers failed, ec[%d], completed[%zu/%zu]",
                       workers_ec,
                       completed.load(),
                       instance_ids.size());
    }

    for (const auto &pending : registry_manager_->ListRemovingInstanceInfos()) {
        const char *next_action = idle_reclaim_supported_ && !pending->idle_removal_id().empty()
                                      ? "idle instance reclaim will retry cleanup"
                                      : "RemoveInstance must be retried to complete cleanup";
        KVCM_LOG_WARN("CacheManager recover deferred instance removal, instance_id[%s], instance_group[%s]; "
                      "%s",
                      pending->instance_id().c_str(),
                      pending->instance_group_name().c_str(),
                      next_action);
    }

    // CacheManager recover is only complete when RegistryManager recover is also complete
    if (!registry_manager_->IsRecoverComplete()) {
        KVCM_LOG_WARN("CacheManager recover waiting for RegistryManager recover to complete");
        ++error_count;
    }

    KVCM_LOG_INFO("CacheManager do recover once done, error_count[%zu]", error_count.load());
    return error_count.load() > 0 ? EC_ERROR : EC_OK;
}

ErrorCode CacheManager::DoRecover() {
    auto ec = DoRecoverOnce();
    if (ec == EC_OK) {
        return EC_OK;
    }
    KVCM_LOG_WARN("CacheManager DoRecover partially failed, starting retry loop in background");
    StartRecoverRetryLoop();
    return EC_OK;
}

void CacheManager::StartRecoverRetryLoop() {
    StopRecoverRetryLoop();
    recover_retry_stop_.store(false);
    recover_retry_thread_ = std::thread([this]() {
        while (!recover_retry_stop_.load()) {
            for (int i = 0; i < 100 && !recover_retry_stop_.load(); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            if (recover_retry_stop_.load()) {
                break;
            }
            KVCM_LOG_INFO("CacheManager recover retry loop executing...");
            auto ec = DoRecoverOnce();
            if (ec == EC_OK) {
                KVCM_LOG_INFO("CacheManager recover retry loop completed successfully, stopping retry");
                break;
            }
        }
    });
}

void CacheManager::StopRecoverRetryLoop() {
    recover_retry_stop_.store(true);
    if (recover_retry_thread_.joinable()) {
        recover_retry_thread_.join();
    }
}
void CacheManager::ClearEventCleanupCallbacks() {
    if (!registry_manager_ || !registry_manager_->data_storage_manager()) {
        return;
    }
    auto dsm = registry_manager_->data_storage_manager();
    for (const auto &name : dsm->GetAllStorageNames()) {
        auto backend = dsm->GetDataStorageBackend(name);
        auto event_backend = std::dynamic_pointer_cast<EventReportBackend>(std::move(backend));
        if (event_backend) {
            event_backend->SetCleanupCallback(nullptr);
        }
    }
}

void CacheManager::DeactivateEventCleanupCallbacks() {
    if (!event_cleanup_callback_state_) {
        return;
    }
    std::unique_lock<std::shared_mutex> callback_fence(event_cleanup_callback_state_->mutex);
    event_cleanup_callback_state_->accepting = false;
    ++event_cleanup_callback_state_->epoch;
}

void CacheManager::ActivateEventCleanupCallbacks() {
    if (!event_cleanup_callback_state_) {
        return;
    }
    std::unique_lock<std::shared_mutex> callback_fence(event_cleanup_callback_state_->mutex);
    event_cleanup_callback_state_->accepting = !event_cleanup_callback_state_->suspended;
}

void CacheManager::SuspendEventCleanupCallbacks(bool suspended) {
    std::unique_lock<std::shared_mutex> callback_fence(event_cleanup_callback_state_->mutex);
    event_cleanup_callback_state_->suspended = suspended;
    event_cleanup_callback_state_->accepting = !suspended;
    if (suspended) {
        ++event_cleanup_callback_state_->epoch;
    }
}

ErrorCode CacheManager::DoCleanup() {
    PauseReclaimer();
    if (cache_garbage_collector_) {
        cache_garbage_collector_->Stop();
    }
    StopRecoverRetryLoop();

    const auto drain_budget = std::chrono::milliseconds(cleanup_drain_timeout_ms_.load(std::memory_order_relaxed));
    const auto drain_deadline = std::chrono::steady_clock::now() + drain_budget;
    auto remaining_drain_budget = [&]() {
        const auto now = std::chrono::steady_clock::now();
        if (now >= drain_deadline) {
            return std::chrono::milliseconds::zero();
        }
        return std::chrono::duration_cast<std::chrono::milliseconds>(drain_deadline - now);
    };

    // Pause and drain in-flight write-timeout callbacks before dropping local
    // write sessions. Do not invoke remote abort callbacks during demotion;
    // orphaned CLS_WRITING entries are collected by CacheGarbageCollector on
    // the new leader after the grace period.
    if (write_location_manager_) {
        if (!write_location_manager_->DrainExpiration(remaining_drain_budget())) {
            KVCM_LOG_WARN("Timed out draining write expiration callbacks during CacheManager::DoCleanup");
        }
        write_location_manager_->ClearSessionsWithoutCallbacks();
    }
    if (schedule_plan_executor_) {
        if (!schedule_plan_executor_->CancelPendingDeletesAndDrain(remaining_drain_budget())) {
            KVCM_LOG_WARN("Timed out draining scheduled delete tasks during CacheManager::DoCleanup");
        }
        if (!schedule_plan_executor_->DrainDeferredPrunes(remaining_drain_budget())) {
            KVCM_LOG_WARN("Timed out draining deferred prune tasks during CacheManager::DoCleanup");
        }
    }
    // Join retry before locking: it may be waiting to enter DoRecoverOnce.
    std::lock_guard<std::mutex> recover_guard(recover_run_mutex_);
    ClearEventCleanupCallbacks();
    DeactivateEventCleanupCallbacks();
    {
        std::unique_lock lifecycle_guard(metrics_lifecycle_->mut_);
        // New requests must bind fresh lifetime handles after recovery. Late
        // requests retain detached handles and cannot recreate purged series.
        if (meta_indexer_manager_ && on_instance_removed_) {
            for (const auto &[instance_id, indexer] : meta_indexer_manager_->GetIndexers()) {
                on_instance_removed_(instance_id);
            }
        }
        if (meta_searcher_manager_) {
            meta_searcher_manager_->DoCleanup();
        }
        if (metrics_registry_) {
            for (const auto &name : {SCOPED_METRICS_NAME_(CacheManagerInstanceMetricsCollector,
                                                          cache_manager_instance,
                                                          event_report_location_lifetime_min_us),
                                     SCOPED_METRICS_NAME_(CacheManagerInstanceMetricsCollector,
                                                          cache_manager_instance,
                                                          event_report_location_lifetime_max_us),
                                     SCOPED_METRICS_NAME_(CacheManagerInstanceMetricsCollector,
                                                          cache_manager_instance,
                                                          event_report_location_lifetime_avg_us)}) {
                if (auto data = metrics_registry_->GetMetricsData(name)) {
                    data->RemoveByTagFilter({});
                }
            }
        }
    }
    if (meta_indexer_manager_) {
        meta_indexer_manager_->DoCleanup();
    }
    pending_hot_runtimes_.clear();
    deleting_replicas_.clear();
    if (metrics_recorder_) {
        metrics_recorder_->DoCleanup();
    }
    if (data_storage_selector_) {
        data_storage_selector_->DoCleanup();
    }

    return EC_OK;
}

std::unique_ptr<SelectLocationPolicy> CacheManager::genSelectLocationPolicy(RequestContext *request_context,
                                                                            const std::string &instance_id,
                                                                            bool allow_unavailable_storages,
                                                                            bool for_read) const {
    const auto &trace_id = request_context->trace_id();
    const auto storage_manager = registry_manager_->data_storage_manager();
    const auto all_storages = storage_manager->GetAllStorageNames();
    const auto all_available_storages = storage_manager->GetAvailableStorages();
    const auto configure_read_preference =
        [&](std::unique_ptr<SelectLocationPolicy> policy) -> std::unique_ptr<SelectLocationPolicy> {
        if (!for_read ||
            std::none_of(all_available_storages.begin(), all_available_storages.end(), [](const auto &backend) {
                return IsTairMempoolStorageType(backend->GetType()) && backend->HasDrainingNodes();
            })) {
            return policy;
        }
        // 按 storage 归并：一次请求内，同一 storage 的全部候选只问后端一次。
        // 后端可能用锁保护自己的缓存节点态并以共享快照返回，逐 location 调用会把
        // 「取快照」的固定开销（加锁、共享所有权计数、结果分配）放大到候选数量级；
        // 而 specs 接口本就接受多个 storage 并逐 spec 展平，正是为批量设计的。
        // policy 每请求新建、只在顺序循环中使用，故 backend 记忆化无需加锁。
        policy
            ->SetClassifyDrainingBatchFunc(
                [storage_manager, backends = std::map<std::string, std::shared_ptr<DataStorageBackend>, std::less<>>{}](
                    const std::vector<const CacheLocation *> &locations,
                    std::vector<std::vector<bool>> &out_flags) mutable {
                    out_flags.assign(locations.size(), std::vector<bool>{});
                    for (std::size_t i = 0; i < locations.size(); ++i) {
                        if (locations[i] != nullptr) {
                            out_flags[i].assign(locations[i]->SpecCount(), false);
                        }
                    }
                    // host 可能借 scratch，scratch 必须活到分组用完：deque 保证已有元素引用不失效。
                    std::deque<std::string> host_scratch;
                    std::map<std::string_view, std::vector<std::size_t>, std::less<>> by_storage;
                    for (std::size_t i = 0; i < locations.size(); ++i) {
                        const CacheLocation *location = locations[i];
                        if (location == nullptr || location->SpecCount() == 0 ||
                            !IsTairMempoolStorageType(location->type())) {
                            continue;
                        }
                        std::string_view host;
                        if (!location->TryGetSpecHostName(0, host)) {
                            host_scratch.emplace_back();
                            if (!StandardUri::ExtractHostName(location->SpecUriView(0, host_scratch.back()), host)) {
                                continue;
                            }
                        }
                        by_storage[host].push_back(i);
                    }
                    for (const auto &[host, indexes] : by_storage) {
                        auto cached = backends.find(host);
                        if (cached == backends.end()) {
                            std::string name(host);
                            auto backend = storage_manager->GetDataStorageBackend(name);
                            cached = backends.emplace(std::move(name), std::move(backend)).first;
                        }
                        const auto &backend = cached->second;
                        // 每个 storage 只问一次「有没有节点在排空」；没有就整组保持全 false。
                        if (!backend || !backend->HasDrainingNodes()) {
                            continue;
                        }
                        const auto apply = [&indexes, &locations, &out_flags](const std::vector<int64_t> &deadlines,
                                                                              const std::vector<std::size_t> &begins,
                                                                              std::size_t total) {
                            if (deadlines.size() != total) {
                                return; // 形状不符：判定不了，保持全 false
                            }
                            for (std::size_t r = 0; r < indexes.size(); ++r) {
                                auto &flags = out_flags[indexes[r]];
                                for (std::size_t i = 0; i < flags.size(); ++i) {
                                    // 非零即排空，-1 表示排空但截止时间未知。
                                    flags[i] = deadlines[begins[r] + i] != 0;
                                }
                            }
                        };
                        // 全组都能借出 spec storage 且后端支持时，一次 specs 调用覆盖整组。
                        std::vector<const LocationSpecStorage *> storages;
                        std::vector<std::size_t> begins;
                        std::size_t total = 0;
                        bool all_borrowed = backend->SupportsGetDrainingDeadlineMsSpecs();
                        for (const std::size_t index : indexes) {
                            const LocationSpecStorage *spec_storage = locations[index]->spec_storage();
                            if (spec_storage == nullptr) {
                                all_borrowed = false;
                                break;
                            }
                            storages.push_back(spec_storage);
                            begins.push_back(total);
                            total += locations[index]->SpecCount();
                        }
                        if (all_borrowed) {
                            apply(backend->GetDrainingDeadlineMsSpecs(storages), begins, total);
                            continue;
                        }
                        // 回退：后端不支持 specs，或组内有 location 借不出 spec storage。
                        // 仍按 location 批量查一次 URI，不逐 spec 深拷贝。
                        for (const std::size_t index : indexes) {
                            const CacheLocation *location = locations[index];
                            const std::size_t spec_count = location->SpecCount();
                            std::deque<std::string> uri_scratch;
                            std::vector<std::string_view> uris;
                            uris.reserve(spec_count);
                            for (std::size_t i = 0; i < spec_count; ++i) {
                                uri_scratch.emplace_back();
                                uris.push_back(location->SpecUriView(i, uri_scratch.back()));
                            }
                            const auto deadlines = backend->GetDrainingDeadlineMs(uris);
                            if (deadlines.size() != spec_count) {
                                continue;
                            }
                            auto &flags = out_flags[index];
                            for (std::size_t i = 0; i < spec_count; ++i) {
                                flags[i] = deadlines[i] != 0;
                            }
                        }
                    }
                });
        return policy;
    };
    if (all_available_storages.size() >= all_storages.size()) {
        return configure_read_preference(std::make_unique<StaticWeightSLPolicy>());
    }
    auto instance_info = registry_manager_->GetInstanceInfo(request_context, instance_id);
    if (instance_info == nullptr) {
        request_context->error_tracer()->AddErrorMsg("instance not found");
        PREFIX_LOG(WARN, "instance not found");
        return nullptr;
    }
    const auto &instance_group_name = instance_info->instance_group_name();
    auto [ec, instance_group] = registry_manager_->GetInstanceGroup(request_context, instance_group_name);
    if (instance_group == nullptr) {
        request_context->error_tracer()->AddErrorMsg("instance group not found");
        PREFIX_LOG(WARN, "instance group not found: %s", instance_group_name.c_str());
        return nullptr;
    }
    const auto &storage_candadates = instance_group->storage_candidates();
    std::vector<std::shared_ptr<DataStorageBackend>> group_storages;
    std::vector<std::shared_ptr<DataStorageBackend>> group_available_storages;
    group_storages.reserve(all_available_storages.size());
    group_available_storages.reserve(group_storages.size());
    for (const auto &candadate : storage_candadates) {
        if (auto iter = std::find_if(
                all_storages.begin(), all_storages.end(), [&candadate](const auto &name) { return candadate == name; });
            iter != all_storages.end()) {
            if (auto storage_backend = registry_manager_->data_storage_manager()->GetDataStorageBackend(*iter);
                storage_backend != nullptr) {
                group_storages.push_back(storage_backend);
            }
        }
        if (auto iter = std::find_if(all_available_storages.begin(),
                                     all_available_storages.end(),
                                     [&candadate](const auto &backend) {
                                         return candadate == backend->GetStorageConfig().global_unique_name();
                                     });
            iter != all_available_storages.end()) {
            group_available_storages.push_back(*iter);
        }
    }
    if (group_available_storages.size() >= group_storages.size()) {
        return configure_read_preference(std::make_unique<StaticWeightSLPolicy>());
    }
    if (group_available_storages.empty()) {
        if (allow_unavailable_storages) {
            // Host cache queries can still use local and V6D data. An empty
            // named policy excludes every base storage without changing shared weights.
            return configure_read_preference(
                std::make_unique<NamedStorageWeightedSLPolicy>(NamedStorageWeightedSLPolicy::WeightMap{}));
        }
        request_context->error_tracer()->AddErrorMsg("all storages are unavailable");
        KVCM_INTERVAL_LOG_WARN(10, "all storages are unavailable!");
        return nullptr;
    }
    std::array<uint32_t, static_cast<std::size_t>(DataStorageType::COUNT)> data_storage_counts{};
    bool is_all_type_only_one = true;
    for (const auto &storage : group_storages) {
        size_t idx = static_cast<size_t>(storage->GetType());
        if (++data_storage_counts[idx] > 1) {
            is_all_type_only_one = false;
            break;
        }
    }
    if (is_all_type_only_one) {
        StaticWeightSLPolicy::WeightArray weight_array{};
        for (const auto &storage : group_available_storages) {
            size_t idx = static_cast<size_t>(storage->GetType());
            weight_array[idx] = 1;
        }
        return configure_read_preference(std::make_unique<DynamicWeightSLPoliy>(weight_array));
    }

    NamedStorageWeightedSLPolicy::WeightMap weight_map;
    for (const auto &storage : group_available_storages) {
        weight_map[storage->GetStorageConfig().global_unique_name()] = 1;
    }
    return configure_read_preference(std::make_unique<NamedStorageWeightedSLPolicy>(std::move(weight_map)));
}

namespace {
bool CheckOrdinaryStorageLocationExist(DataStorageManager &storage_manager, const CacheLocation &loc) {
    const size_t spec_count = loc.SpecCount();
    std::optional<std::deque<std::string>> owned_uris;
    std::string scratch;
    std::vector<std::string_view> storage_uris;
    std::string_view storage_name;
    for (size_t i = 0; i < spec_count; ++i) {
        std::string_view host;
        if (storage_uris.empty() && loc.TryGetSpecHostName(i, host)) {
            storage_name = host;
            if (storage_manager.SupportsMightExistSpecs(storage_name)) {
                const std::vector<bool> result = storage_manager.MightExistSpecs(storage_name, {loc.spec_storage()});
                return result.size() == 1 && result[0];
            }
            storage_uris.reserve(spec_count);
            storage_uris.push_back(GetBatchSpecUri(&loc, i, scratch, owned_uris));
            continue;
        }
        const std::string_view uri = GetBatchSpecUri(&loc, i, scratch, owned_uris);
        if (!StandardUri::ExtractHostName(uri, host)) {
            continue;
        }
        if (storage_uris.empty()) {
            storage_name = host;
            if (storage_manager.SupportsMightExistSpecs(storage_name)) {
                const std::vector<bool> result = storage_manager.MightExistSpecs(storage_name, {loc.spec_storage()});
                return result.size() == 1 && result[0];
            }
            storage_uris.reserve(spec_count);
        }
        storage_uris.push_back(uri);
    }
    if (storage_uris.empty()) {
        return true;
    }

    const std::vector<bool> result = storage_manager.MightExist(storage_name, storage_uris);
    return result.size() == storage_uris.size() &&
           std::all_of(result.cbegin(), result.cend(), [](bool value) { return value; });
}
} // namespace

CheckLocDataExistFunc CacheManager::GetCheckLocDataExistFunc(const std::string &instance_id) const {
    return [this, instance_id](const CacheLocation &loc) -> bool {
        if (!registry_manager_ || !registry_manager_->data_storage_manager()) {
            return true;
        }

        if (IsEventReportStorageType(loc.type())) {
            auto event_backend_holder = LookupEventReportBackend(registry_manager_, instance_id, loc.type(), true);
            auto *event_backend = dynamic_cast<EventReportBackend *>(event_backend_holder.get());
            if (!event_backend || loc.type() != event_backend->GetStorageType()) {
                return false;
            }
            std::string reporter_medium;
            std::string reporter_host;
            if (!event_backend->ParseLocationId(loc.id(), reporter_medium, reporter_host)) {
                return false;
            }
            bool strict_query_visibility = false;
            std::string committed_version;
            if (!event_backend->GetQueryVisibilityState(
                    {instance_id, reporter_host}, strict_query_visibility, committed_version)) {
                return false;
            }
            return IsEventReportLocationReadable(loc, strict_query_visibility, committed_version);
        }

        return CheckOrdinaryStorageLocationExist(*registry_manager_->data_storage_manager(), loc);
    };
}

CheckLocDataExistFunc CacheManager::GetRequestCheckLocDataExistFunc(const std::string &instance_id) const {
    struct EventVisibilitySnapshot {
        std::once_flag initialize_once;
        std::shared_ptr<EventReportBackend> backend;
        EventReportBackend::QueryVisibilitySnapshot reporters;
    };
    struct RequestEventVisibilityState {
        std::shared_ptr<RegistryManager> registry_manager;
        std::string instance_id;
        // Indexed by ToIndex(DataStorageType) so each EventReport storage tier lazily
        // captures its snapshot on first encounter without hardcoding enum values.
        std::array<EventVisibilitySnapshot, static_cast<size_t>(DataStorageType::COUNT)> snapshots_by_type;
    };
    auto state = std::make_shared<RequestEventVisibilityState>();
    state->registry_manager = registry_manager_;
    state->instance_id = instance_id;

    // Capture only a single shared_ptr to keep the closure small and avoid copying
    // instance_id strings when CheckLocDataExistFunc is passed by value per key in write filters.
    return [state = std::move(state)](const CacheLocation &loc) -> bool {
        if (!state->registry_manager || !state->registry_manager->data_storage_manager()) {
            return true;
        }

        if (IsEventReportStorageType(loc.type())) {
            const size_t type_index = ToIndex(loc.type());
            if (type_index >= state->snapshots_by_type.size()) {
                return false;
            }
            auto &snapshot = state->snapshots_by_type[type_index];
            // Lazily capture the visibility snapshot once per EventReport storage tier after
            // metadata I/O, avoiding snapshots for tiers never encountered by this request.
            std::call_once(snapshot.initialize_once, [&state, &snapshot, storage_type = loc.type()] {
                auto backend_holder =
                    LookupEventReportBackend(state->registry_manager, state->instance_id, storage_type, true);
                auto event_backend = std::dynamic_pointer_cast<EventReportBackend>(std::move(backend_holder));
                if (!event_backend || event_backend->GetStorageType() != storage_type) {
                    return;
                }
                event_backend->GetQueryVisibilitySnapshot(state->instance_id, snapshot.reporters);
                snapshot.backend = std::move(event_backend);
            });
            if (!snapshot.backend) {
                return false;
            }
            std::string_view reporter_medium;
            std::string_view reporter_host;
            if (!snapshot.backend->ParseLocationIdView(loc.id(), reporter_medium, reporter_host)) {
                return false;
            }
            const auto reporter_it = snapshot.reporters.find(reporter_host);
            if (reporter_it == snapshot.reporters.end()) {
                return false;
            }
            return IsEventReportLocationReadable(
                loc, reporter_it->second.strict, reporter_it->second.committed_version);
        }

        return CheckOrdinaryStorageLocationExist(*state->registry_manager->data_storage_manager(), loc);
    };
}

MetaSearcher::CheckStorageLocationsExistFunc CacheManager::GetCheckStorageLocationsExistFunc() const {
    auto storage_manager = registry_manager_ ? registry_manager_->data_storage_manager() : nullptr;
    return [storage_manager = std::move(storage_manager)](const std::vector<const CacheLocation *> &locations) {
        return storage_manager ? CheckStorageLocationsExist(*storage_manager, locations)
                               : MetaSearcher::StorageLocationExistResult{};
    };
}

MetaSearcher::HostCacheQueryCallbacks
CacheManager::GetHostCacheStateQueryCallbacks(const std::string &instance_id) const {
    struct ReporterVisibilityEntry {
        std::string reporter;
        EventReportBackend::QueryVisibilityState state;
        std::vector<std::string> logical_hosts;
    };
    struct EventVisibilitySnapshot {
        std::shared_ptr<EventReportBackend> backend;
        std::vector<ReporterVisibilityEntry> reporters;
    };
    struct EventVisibilitySnapshots {
        std::once_flag initialize_once;
        std::array<EventVisibilitySnapshot, static_cast<size_t>(DataStorageType::COUNT)> by_storage_type;
    };
    auto event_snapshots = std::make_shared<EventVisibilitySnapshots>();
    auto initialize_event_snapshots = [registry_manager = registry_manager_, instance_id, event_snapshots] {
        if (!registry_manager || !registry_manager->data_storage_manager()) {
            return;
        }
        const std::string group_name = registry_manager->GetInstanceGroupName(instance_id);
        const auto instance_group = registry_manager->GetInstanceGroupConfig(group_name);
        const auto storage_manager = registry_manager->data_storage_manager();
        if (!instance_group || !storage_manager) {
            return;
        }
        for (const std::string &candidate_name : instance_group->event_report_storage_candidates()) {
            std::shared_ptr<EventReportBackend> event_backend =
                std::dynamic_pointer_cast<EventReportBackend>(storage_manager->GetDataStorageBackend(candidate_name));
            if (!event_backend) {
                continue;
            }
            const size_t type_index = ToIndex(event_backend->GetStorageType());
            if (type_index >= event_snapshots->by_storage_type.size() ||
                event_snapshots->by_storage_type[type_index].backend) {
                continue;
            }
            EventVisibilitySnapshot &snapshot = event_snapshots->by_storage_type[type_index];
            snapshot.backend = std::move(event_backend);
            EventReportBackend::QueryVisibilitySnapshot reporters;
            snapshot.backend->GetQueryVisibilitySnapshot(instance_id, reporters);
            snapshot.reporters.reserve(reporters.size());
            // Preserve the map's sorted, unique reporter order for lower_bound and ranked hosts.
            while (!reporters.empty()) {
                EventReportBackend::QueryVisibilitySnapshot::node_type node = reporters.extract(reporters.begin());
                snapshot.reporters.push_back({std::move(node.key()), std::move(node.mapped()), {}});
            }
        }

        std::unordered_map<std::string_view, std::vector<std::string>> ranked_hosts_by_base;
        const EventVisibilitySnapshot &l1p5 =
            event_snapshots->by_storage_type[ToIndex(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5)];
        for (const ReporterVisibilityEntry &entry : l1p5.reporters) {
            ReporterIdentityView identity;
            if (ParseReporterIdentity(entry.reporter, identity) && identity.engine_rank.has_value()) {
                ranked_hosts_by_base[identity.base_host].push_back(entry.reporter);
            }
        }
        for (size_t i = 0; i < event_snapshots->by_storage_type.size(); ++i) {
            for (ReporterVisibilityEntry &entry : event_snapshots->by_storage_type[i].reporters) {
                ReporterIdentityView identity;
                if (i == ToIndex(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2) &&
                    ParseReporterIdentity(entry.reporter, identity) && !identity.engine_rank.has_value()) {
                    const decltype(ranked_hosts_by_base)::const_iterator ranked_it =
                        ranked_hosts_by_base.find(identity.base_host);
                    if (ranked_it != ranked_hosts_by_base.end()) {
                        entry.logical_hosts = ranked_it->second;
                    }
                }
                if (entry.logical_hosts.empty()) {
                    entry.logical_hosts.push_back(entry.reporter);
                }
            }
        }
    };

    MetaSearcher::HostCacheQueryCallbacks callbacks;
    callbacks.check_storage_locations_exist = GetCheckStorageLocationsExistFunc();
    callbacks.check_event_report_location =
        [event_snapshots, initialize_event_snapshots](const CacheLocation &location,
                                                      MetaSearcher::HostCacheLocationInfo &out_info) -> bool {
        out_info = {};
        // Capture visibility after metadata I/O. Reporter vectors stay read-only after call_once,
        // so logical_hosts pointers remain stable for the entire query.
        std::call_once(event_snapshots->initialize_once, initialize_event_snapshots);
        const size_t type_index = ToIndex(location.type());
        if (type_index >= event_snapshots->by_storage_type.size()) {
            return false;
        }
        const EventVisibilitySnapshot &snapshot = event_snapshots->by_storage_type[type_index];
        std::string_view reporter_medium;
        std::string_view reporter_host;
        if (!snapshot.backend ||
            !snapshot.backend->ParseLocationIdView(location.id(), reporter_medium, reporter_host)) {
            return false;
        }
        const std::vector<ReporterVisibilityEntry>::const_iterator reporter_it = std::lower_bound(
            snapshot.reporters.begin(),
            snapshot.reporters.end(),
            reporter_host,
            [](const ReporterVisibilityEntry &entry, std::string_view host) { return entry.reporter < host; });
        if (reporter_it == snapshot.reporters.end() || reporter_it->reporter != reporter_host) {
            return false;
        }
        if (!IsEventReportLocationReadable(location, reporter_it->state.strict, reporter_it->state.committed_version)) {
            return false;
        }
        out_info.has_reporter_identity = true;
        out_info.reporter_medium = reporter_medium;
        out_info.reporter_host = reporter_host;
        out_info.logical_hosts = &reporter_it->logical_hosts;
        return true;
    };
    callbacks.list_candidate_hosts = [event_snapshots,
                                      initialize_event_snapshots](const std::vector<std::string> &medium_filter) {
        std::call_once(event_snapshots->initialize_once, initialize_event_snapshots);
        std::set<std::string> hosts;
        for (const EventVisibilitySnapshot &snapshot : event_snapshots->by_storage_type) {
            for (const ReporterVisibilityEntry &entry : snapshot.reporters) {
                const EventReportBackend::QueryVisibilityState &state = entry.state;
                if (!medium_filter.empty() && std::find_first_of(state.mediums.begin(),
                                                                 state.mediums.end(),
                                                                 medium_filter.begin(),
                                                                 medium_filter.end()) == state.mediums.end()) {
                    continue;
                }
                hosts.insert(entry.logical_hosts.begin(), entry.logical_hosts.end());
            }
        }
        return std::vector<std::string>(hosts.begin(), hosts.end());
    };
    return callbacks;
}

SubmitDelReqFunc CacheManager::GetSubmitDelReqFunc(const std::string &instance_id) const {
    return [this, instance_id](const std::vector<std::int64_t> &blk_keys,
                               const std::vector<std::vector<std::string>> &loc_ids,
                               const std::vector<std::vector<std::string>> &expected_location_values,
                               bool metadata_only) -> void {
        const auto primary_epoch = CapturePrimaryEpoch();
        if (!PrimaryEpochIsCurrent(primary_epoch)) {
            return;
        }
        CacheLocationDelRequest request;
        request.instance_id = instance_id;
        request.delay = std::chrono::seconds(0);
        request.block_keys = blk_keys;
        request.location_ids = loc_ids;
        request.expected_location_values = expected_location_values;
        request.metadata_only = metadata_only;
        // The preflight cannot substitute for validation under the CAS shard lock.
        request.authoritative_read = true;
        if (reclaimer_task_supervisor_ && PrimaryEpochIsCurrent(primary_epoch)) {
            // 准入含持久预读与 Sync，不能在请求线程执行；投递到有界后台准入。
            reclaimer_task_supervisor_->SubmitDeferred(instance_id, std::move(request));
            KVCM_LOG_DEBUG("meta data del request submitted to reclaimer supervisor");
        } else {
            KVCM_LOG_WARN("meta data del request dropped: reclaimer supervisor is unavailable");
        }
    };
}

std::pair<ErrorCode, std::vector<CacheManager::HostCacheMatch>>
CacheManager::GetHostCacheState(RequestContext *request_context,
                                const std::string &instance_id,
                                QueryType query_type,
                                const KeyVector &block_cache_keys,
                                const std::vector<std::string> &medium_filter,
                                size_t top_k_host_count,
                                const std::vector<DataStorageType> &backend_types) {
    SPAN_TRACER(request_context);
    const std::string &trace_id = request_context->trace_id();
    auto *service_metrics_collector = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());

    if (const auto ec = CheckFixedBlockInstance(request_context, instance_id); ec != EC_OK) {
        return {ec, {}};
    }
    for (const auto type : backend_types) {
        if (type != DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL &&
            type != DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2) {
            request_context->error_tracer()->AddErrorMsg("unsupported backend_type for GetHostCacheState");
            return {EC_BADARGS, {}};
        }
    }
    const bool use_tair =
        std::find(backend_types.begin(), backend_types.end(), DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL) !=
        backend_types.end();

    auto meta_searcher = meta_searcher_manager_->GetMetaSearcher(instance_id);
    if (!meta_searcher) {
        RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(WARN,
                                          EC_INSTANCE_NOT_EXIST,
                                          std::vector<HostCacheMatch>,
                                          "meta searcher not found for instance: %s",
                                          instance_id.c_str());
    }

    auto instance_info = registry_manager_->GetInstanceInfo(request_context, instance_id);
    if (!instance_info) {
        request_context->error_tracer()->AddErrorMsg("instance not found");
        RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(
            WARN, EC_INSTANCE_NOT_EXIST, std::vector<HostCacheMatch>, "instance not found");
    }
    if (query_type == QueryType::QT_UNSPECIFIED) {
        query_type = static_cast<QueryType>(instance_info->default_query_type());
        if (query_type == QueryType::QT_UNSPECIFIED) {
            RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(WARN, EC_ERROR, std::vector<HostCacheMatch>, "unknown query type");
        }
    }
    const bool use_eagle_pop = instance_info->model_deployment().use_eagle_pop();
    const bool cross_node_tp = query_type == QueryType::QT_PREFIX_MATCH_WITH_MAMBA_CROSS_NODE_TP;
    if (query_type != QueryType::QT_PREFIX_MATCH && query_type != QueryType::QT_PREFIX_MATCH_WITH_MAMBA &&
        !cross_node_tp && query_type != QueryType::QT_PREFIX_MATCH_WITH_SWA) {
        RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(WARN,
                                          EC_BADARGS,
                                          std::vector<HostCacheMatch>,
                                          "unsupported query type for GetHostCacheState: %s",
                                          QueryTypeToString(query_type).c_str());
    }

    size_t window_blocks = 0;
    if (query_type == QueryType::QT_PREFIX_MATCH_WITH_SWA) {
        const int64_t window_tokens = instance_info->model_deployment().sliding_window_tokens();
        const int64_t block_size = instance_info->block_size();
        if (window_tokens <= 0 || block_size <= 0) {
            request_context->error_tracer()->AddErrorMsg("SWA requires positive sliding_window_tokens and block_size");
            return {EC_BADARGS, {}};
        }
        window_blocks = static_cast<size_t>(1 + (window_tokens - 1) / block_size);
    }

    EnqueueOptimizerEvent(trace_id, instance_id, instance_info->block_size(), block_cache_keys, 0, 0, {});
    PREFIX_LOG(DEBUG, "GetHostCacheState query_type [%s]", QueryTypeToString(query_type).c_str());

    KVCM_METRICS_COLLECTOR_SET_METRICS(service_metrics_collector, manager, request_key_count, block_cache_keys.size());
    auto query_scope = KVCM_METRICS_COLLECTOR_CHRONO_SCOPE(service_metrics_collector, ManagerPrefixMatch);
    const auto query_callbacks = GetHostCacheStateQueryCallbacks(instance_id);
    auto policy = top_k_host_count > 0 && use_tair
                      ? genSelectLocationPolicy(request_context, instance_id, /*allow_unavailable_storages=*/true)
                      : nullptr;
    if (top_k_host_count > 0 && use_tair && !policy) {
        return {EC_ERROR, {}};
    }
    std::vector<MetaSearcher::HostCacheMatch> host_matches;
    ErrorCode ec = EC_ERROR;
    switch (query_type) {
    case QueryType::QT_PREFIX_MATCH: {
        ec = meta_searcher->PrefixMatchByHost(request_context,
                                              block_cache_keys,
                                              use_eagle_pop,
                                              medium_filter,
                                              host_matches,
                                              &query_callbacks,
                                              top_k_host_count,
                                              backend_types,
                                              policy.get());
        break;
    }
    case QueryType::QT_PREFIX_MATCH_WITH_MAMBA:
    case QueryType::QT_PREFIX_MATCH_WITH_MAMBA_CROSS_NODE_TP: {
        ec = meta_searcher->PrefixMatchWithMambaByHost(request_context,
                                                       block_cache_keys,
                                                       use_eagle_pop,
                                                       medium_filter,
                                                       instance_info->location_spec_groups(),
                                                       host_matches,
                                                       &query_callbacks,
                                                       top_k_host_count,
                                                       backend_types,
                                                       policy.get(),
                                                       cross_node_tp);
        break;
    }
    case QueryType::QT_PREFIX_MATCH_WITH_SWA: {
        ec = meta_searcher->PrefixMatchWithSwaByHost(request_context,
                                                     block_cache_keys,
                                                     window_blocks,
                                                     use_eagle_pop,
                                                     medium_filter,
                                                     instance_info->location_spec_groups(),
                                                     host_matches,
                                                     &query_callbacks,
                                                     top_k_host_count,
                                                     backend_types,
                                                     policy.get());
        break;
    }
    default:
        assert(false);
    }
    query_scope = ChronoScopeGuard{};
    RETURN_IF_EC_NOT_OK_WITH_TYPE_LOG(
        WARN, ec, std::vector<HostCacheMatch>, "get host cache state failed for instance: %s", instance_id.c_str());

    std::vector<HostCacheMatch> result;
    result.reserve(host_matches.size());
    for (const auto &match : host_matches) {
        result.push_back(HostCacheMatch{match.host_ip_port, match.local, match.global});
    }

    return {EC_OK, std::move(result)};
}

} // namespace kv_cache_manager
