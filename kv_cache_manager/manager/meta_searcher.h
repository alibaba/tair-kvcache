#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "kv_cache_manager/common/error_code.h"
#include "kv_cache_manager/common/request_context.h"
#include "kv_cache_manager/data_storage/snapshot_uri_utils.h"
#include "kv_cache_manager/manager/select_location_policy.h"
#include "kv_cache_manager/meta/cache_location.h"
#include "kv_cache_manager/meta/types.h"

namespace kv_cache_manager {

using SubmitDelReqFunc = std::function<void(const std::vector<std::int64_t> &blk_keys,
                                            const std::vector<std::vector<std::string>> &loc_ids,
                                            const std::vector<std::vector<std::string>> &expected_location_values,
                                            // Skip physical URI deletion for
                                            // externally owned metadata.
                                            bool metadata_only)>;

class MetaIndexer;
class LocationSpecGroup;
class CacheManager;

enum class LocationSelectStrategy : int32_t {
    LSS_UNSPECIFIED = 0,
    LSS_V6D_PREFIX = 1,   // 对应 v6d 侧，best_effort = false
    LSS_V6D_COVERAGE = 2, // 对应 v6d 侧，best_effort = true
    LSS_WEIGHTED_RANDOM = 3,
};

struct BackendSelector {
    DataStorageType backend_type;
    LocationSelectStrategy strategy;
};

class MetaSearcher {
public:
    using MetadataWriteLease = std::shared_ptr<void>;
    using AcquireMetadataWriteLeaseFunc = std::function<std::pair<ErrorCode, MetadataWriteLease>()>;
    using KeyType = int64_t;
    using KeyVector = std::vector<KeyType>;
    using UriType = std::string;
    using UriVector = std::vector<UriType>;

    struct HostCacheMatch {
        std::string host_ip_port;
        int64_t local;
        int64_t global;
    };

    struct HostCacheLocationInfo {
        // When true, the checker has already parsed the EventReport location
        // id and validated every spec URI while applying query visibility.
        bool has_reporter_identity = false;
        // Views borrow the immutable source held by the current projection
        // and are never retained in output.
        std::string_view reporter_medium;
        std::string_view reporter_host;
        // Optional request-owned projection of one physical reporter onto one
        // or more schedulable engine identities. Shared L2 reporters use this
        // to contribute their specs to every active ranked L1P5 engine without
        // duplicating the stored CacheLocation or its physical Vineyard URI.
        const std::vector<std::string> *logical_hosts = nullptr;
    };
    using CheckEventReportLocationFunc =
        std::function<bool(const CacheLocation &location, HostCacheLocationInfo &out_info)>;
    using ListHostCacheCandidateHostsFunc =
        std::function<std::vector<std::string>(const std::vector<std::string> &medium_filter)>;
    using MissingStorageLocations = std::unordered_set<const CacheLocation *>;
    // The caller supplies ordinary storage candidates. Returned pointers identify missing candidates.
    using FindMissingStorageLocationsFunc =
        std::function<MissingStorageLocations(const std::vector<const CacheLocation *> &locations)>;
    enum class StorageLocationExistState : uint8_t {
        PRESENT,
        MISSING,
        UNKNOWN,
    };

    struct StorageLocationExistResult {
        std::unordered_set<const CacheLocation *> missing;
        std::unordered_set<const CacheLocation *> unknown;
        // Only for opt-in diagnostics: one missing GA can invalidate a multi-spec location.
        std::unordered_map<const CacheLocation *, std::vector<std::string>> audit_missing_uris;

        StorageLocationExistState GetState(const CacheLocation *loc) const {
            if (missing.empty() && unknown.empty()) {
                return StorageLocationExistState::PRESENT;
            }
            if (missing.count(loc) != 0) {
                return StorageLocationExistState::MISSING;
            }
            if (unknown.count(loc) != 0) {
                return StorageLocationExistState::UNKNOWN;
            }
            return StorageLocationExistState::PRESENT;
        }

        bool IsPresent(const CacheLocation *loc) const { return GetState(loc) == StorageLocationExistState::PRESENT; }
        bool IsMissing(const CacheLocation *loc) const { return !missing.empty() && missing.count(loc) != 0; }
        bool IsUnknown(const CacheLocation *loc) const { return !unknown.empty() && unknown.count(loc) != 0; }

        void Merge(const StorageLocationExistResult &other) {
            missing.insert(other.missing.begin(), other.missing.end());
            unknown.insert(other.unknown.begin(), other.unknown.end());
            for (const auto &entry : other.audit_missing_uris) {
                auto &uris = audit_missing_uris[entry.first];
                uris.insert(uris.end(), entry.second.begin(), entry.second.end());
            }
        }
    };

    // The caller supplies ordinary storage candidates. Returned sets identify confirmed missing
    // candidates (eligible for pruning) and unknown candidates (excluded from hits, never pruned).
    using CheckStorageLocationsExistFunc =
        std::function<StorageLocationExistResult(const std::vector<const CacheLocation *> &locations)>;
    struct HostCacheQueryCallbacks {
        CheckEventReportLocationFunc check_event_report_location;
        ListHostCacheCandidateHostsFunc list_candidate_hosts;
        FindMissingStorageLocationsFunc find_missing_storage_locations;
        CheckStorageLocationsExistFunc check_storage_locations_exist;
    };

    explicit MetaSearcher(const std::shared_ptr<MetaIndexer> &meta_manager);
    MetaSearcher(const std::shared_ptr<MetaIndexer> &meta_indexer,
                 CheckLocDataExistFunc check_loc_data_exist,
                 SubmitDelReqFunc submit_del_req);
    ~MetaSearcher();

    static std::string BatchErrorCodeToStr(const std::vector<std::vector<ErrorCode>> &batch_results);

    // 下列查询的完整重载带可选出参 out_source_candidates：非空时额外输出「真正参与
    // 合并/被服务」的真实候选 location（winner 加上 policy.IsSameDataStorage 的同 storage
    // 候选，即 MergeSelectedLocationSpecs 实际合并的集合），供副本复制按真实 location id
    // 回查元数据 —— 合并生成的合成 location id 带 "_merged" 后缀，元数据索引里并不存在。
    // 输出按原始入参 keys 逐项对齐，未命中或被 mask 的 key 对应空 vector；出参为空时
    // 完全跳过收集，读热路径零额外开销。
    ErrorCode PrefixMatch(RequestContext *request_context,
                          const KeyVector &keys,
                          const BlockMask &input_mask,
                          CacheLocationVector &out_locations,
                          SelectLocationPolicy *policy) const;
    ErrorCode PrefixMatch(RequestContext *request_context,
                          const KeyVector &keys,
                          const BlockMask &input_mask,
                          CacheLocationVector &out_locations,
                          SelectLocationPolicy *policy,
                          const CheckLocDataExistFunc &check_loc_data_exist) const;
    ErrorCode PrefixMatch(RequestContext *request_context,
                          const KeyVector &keys,
                          const BlockMask &input_mask,
                          CacheLocationVector &out_locations,
                          SelectLocationPolicy *policy,
                          const CheckLocDataExistFunc &check_loc_data_exist,
                          const CheckStorageLocationsExistFunc &check_storage_locations_exist,
                          const std::vector<std::string> &requested_specs = {},
                          LocationsPerKey *out_source_candidates = nullptr) const;
    ErrorCode BatchGetBestLocation(RequestContext *request_context,
                                   const KeyVector &keys,
                                   CacheLocationVector &out_locations,
                                   SelectLocationPolicy *policy) const;
    ErrorCode BatchGetBestLocation(RequestContext *request_context,
                                   const KeyVector &keys,
                                   CacheLocationVector &out_locations,
                                   SelectLocationPolicy *policy,
                                   const CheckLocDataExistFunc &check_loc_data_exist) const;
    ErrorCode BatchGetBestLocation(RequestContext *request_context,
                                   const KeyVector &keys,
                                   CacheLocationVector &out_locations,
                                   SelectLocationPolicy *policy,
                                   const CheckLocDataExistFunc &check_loc_data_exist,
                                   const CheckStorageLocationsExistFunc &check_storage_locations_exist,
                                   const std::vector<std::string> &requested_specs = {},
                                   LocationsPerKey *out_source_candidates = nullptr) const;
    ErrorCode BatchGetBestLocationByBackend(RequestContext *request_context,
                                            const KeyVector &keys,
                                            LocationsPerKey &out_locations,
                                            SelectLocationPolicy *policy,
                                            const std::vector<BackendSelector> &selectors,
                                            const std::vector<std::string> &requested_spec_names = {},
                                            const BlockMask &input_mask = BlockMask{}) const {
        return BatchGetBestLocationByBackend(
            request_context, keys, out_locations, policy, selectors, requested_spec_names, input_mask, {});
    }
    ErrorCode
    BatchGetBestLocationByBackend(RequestContext *request_context,
                                  const KeyVector &keys,
                                  LocationsPerKey &out_locations,
                                  SelectLocationPolicy *policy,
                                  const std::vector<BackendSelector> &selectors,
                                  const std::vector<std::string> &requested_spec_names,
                                  const BlockMask &input_mask,
                                  const FindMissingStorageLocationsFunc &find_missing_storage_locations) const;
    ErrorCode
    BatchGetBestLocationByBackend(RequestContext *request_context,
                                  const KeyVector &keys,
                                  LocationsPerKey &out_locations,
                                  SelectLocationPolicy *policy,
                                  const std::vector<BackendSelector> &selectors,
                                  const std::vector<std::string> &requested_spec_names,
                                  const BlockMask &input_mask,
                                  const CheckLocDataExistFunc &check_loc_data_exist,
                                  const FindMissingStorageLocationsFunc &find_missing_storage_locations) const;
    ErrorCode
    BatchGetBestLocationByBackendWithStorageCheck(RequestContext *request_context,
                                                  const KeyVector &keys,
                                                  LocationsPerKey &out_locations,
                                                  SelectLocationPolicy *policy,
                                                  const std::vector<BackendSelector> &selectors,
                                                  const std::vector<std::string> &requested_spec_names,
                                                  const BlockMask &input_mask,
                                                  const CheckLocDataExistFunc &check_loc_data_exist,
                                                  const CheckStorageLocationsExistFunc &check_storage_locations_exist,
                                                  const std::string &audit_instance_id = "",
                                                  LocationsPerKey *out_source_candidates = nullptr) const;
    ErrorCode ReverseRollSlideWindowMatch(RequestContext *request_context,
                                          const KeyVector &keys,
                                          int32_t sw_size,
                                          CacheLocationVector &out_locations,
                                          SelectLocationPolicy *policy) const;
    ErrorCode ReverseRollSlideWindowMatch(RequestContext *request_context,
                                          const KeyVector &keys,
                                          int32_t sw_size,
                                          CacheLocationVector &out_locations,
                                          SelectLocationPolicy *policy,
                                          const CheckLocDataExistFunc &check_loc_data_exist) const;
    ErrorCode ReverseRollSlideWindowMatch(RequestContext *request_context,
                                          const KeyVector &keys,
                                          int32_t sw_size,
                                          CacheLocationVector &out_locations,
                                          SelectLocationPolicy *policy,
                                          const CheckLocDataExistFunc &check_loc_data_exist,
                                          const CheckStorageLocationsExistFunc &check_storage_locations_exist,
                                          const std::vector<std::string> &requested_specs = {},
                                          LocationsPerKey *out_source_candidates = nullptr) const;
    ErrorCode PrefixMatchByHost(RequestContext *request_context,
                                const KeyVector &keys,
                                bool use_eagle_pop,
                                const std::vector<std::string> &medium_filter,
                                std::vector<HostCacheMatch> &out_matches) const {
        return PrefixMatchByHost(request_context, keys, use_eagle_pop, medium_filter, out_matches, nullptr);
    }
    ErrorCode PrefixMatchByHost(RequestContext *request_context,
                                const KeyVector &keys,
                                bool use_eagle_pop,
                                const std::vector<std::string> &medium_filter,
                                std::vector<HostCacheMatch> &out_matches,
                                const HostCacheQueryCallbacks *callbacks,
                                size_t top_k_host_count = 0,
                                const std::vector<DataStorageType> &backend_types = {},
                                SelectLocationPolicy *policy = nullptr) const;
    ErrorCode PrefixMatchWithMambaByHost(RequestContext *request_context,
                                         const KeyVector &keys,
                                         bool use_eagle_pop,
                                         const std::vector<std::string> &medium_filter,
                                         const std::vector<LocationSpecGroup> &location_spec_groups,
                                         std::vector<HostCacheMatch> &out_matches) const {
        return PrefixMatchWithMambaByHost(
            request_context, keys, use_eagle_pop, medium_filter, location_spec_groups, out_matches, nullptr);
    }
    ErrorCode PrefixMatchWithMambaByHost(RequestContext *request_context,
                                         const KeyVector &keys,
                                         bool use_eagle_pop,
                                         const std::vector<std::string> &medium_filter,
                                         const std::vector<LocationSpecGroup> &location_spec_groups,
                                         std::vector<HostCacheMatch> &out_matches,
                                         const HostCacheQueryCallbacks *callbacks,
                                         size_t top_k_host_count = 0,
                                         const std::vector<DataStorageType> &backend_types = {},
                                         SelectLocationPolicy *policy = nullptr,
                                         bool cross_node_tp = false) const;
    ErrorCode PrefixMatchWithSwaByHost(RequestContext *request_context,
                                       const KeyVector &keys,
                                       size_t window_blocks,
                                       bool use_eagle_pop,
                                       const std::vector<std::string> &medium_filter,
                                       const std::vector<LocationSpecGroup> &location_spec_groups,
                                       std::vector<HostCacheMatch> &out_matches) const {
        return PrefixMatchWithSwaByHost(request_context,
                                        keys,
                                        window_blocks,
                                        use_eagle_pop,
                                        medium_filter,
                                        location_spec_groups,
                                        out_matches,
                                        nullptr);
    }
    ErrorCode PrefixMatchWithSwaByHost(RequestContext *request_context,
                                       const KeyVector &keys,
                                       size_t window_blocks,
                                       bool use_eagle_pop,
                                       const std::vector<std::string> &medium_filter,
                                       const std::vector<LocationSpecGroup> &location_spec_groups,
                                       std::vector<HostCacheMatch> &out_matches,
                                       const HostCacheQueryCallbacks *callbacks,
                                       size_t top_k_host_count = 0,
                                       const std::vector<DataStorageType> &backend_types = {},
                                       SelectLocationPolicy *policy = nullptr) const;
    ErrorCode BatchGetLocation(RequestContext *request_context,
                               const KeyVector &keys,
                               const BlockMask &input_mask,
                               std::vector<CacheLocationMap> &out_location_maps);
    struct AddLocationResult {
        ErrorCode ec = EC_UNKNOWN;
        // EC_OK 时是可供业务使用的 location id；失败时若非空，仅可作为回滚定位符。
        std::string location_id;
    };
    ErrorCode BatchGetRawMeta(RequestContext *request_context,
                              const KeyVector &keys,
                              CacheLocationMapVector &out_location_maps,
                              PropertyMapVector &out_properties,
                              std::vector<ErrorCode> &out_error_codes);
    ErrorCode BatchAddLocation(RequestContext *request_context,
                               const KeyVector &keys,
                               const CacheLocationVector &locations,
                               std::vector<AddLocationResult> &out_results,
                               const LocationIdVector &metadata_source_ids = {});
    struct AdoptReplicaTask {
        std::string src_location_id;
        std::string dst_location_id;
        int64_t src_create_time = 0;
        // 待交换的 spec，身份是 (name_id, uri) 二元组：uri 必须是源当前持有的旧地址。
        // 源上同名但 URI 已变的 spec 不是本次搬走的那一份，不能换。
        std::vector<LocationSpec> moved_specs;
        // Replay uses the original adoption evidence and a conditional persistent update.
        bool force_swap = false;
        std::vector<LocationSpec> replacement_specs;
    };
    struct AdoptReplicaResult {
        ErrorCode ec = EC_UNKNOWN;
        // A payload was built; a later error need not mean the swap was rejected.
        bool modifier_applied = false;
        // 实际换入新地址的 spec 数。重放时为 0 且 already_adopted 为真。
        size_t rewritten_spec_count = 0;
        // 写入后源持有的 spec 总数。交换不改变分片个数。
        size_t source_spec_count = 0;
        // 源已持有目标的新地址，本次未写入任何内容。
        bool already_adopted = false;
        // 换入源的新 spec（name + 新 uri），供审计记录真实采纳结果，而非请求意图。
        std::vector<LocationSpec> adopted_specs;
        uint64_t tombstone_bytes = 0;
    };
    // 每 key 一个 task。一次 targeted RMW 在同一分片锁内把源与目标两行的 spec 集合交换：
    // 源换入目标的新 GA 地址，目标换成源被放弃的旧地址并成为 tombstone。源保留 id、
    // create_time、CLS_SERVING、分片个数与分片顺序，因此写入后源单独覆盖整个 block。
    //
    // 不变量：任意时刻每个已分配 GA 恰好被一行元数据引用。写前源引用旧 GA、目标引用新 GA；
    // 写后源引用新 GA、目标引用被放弃的旧 GA。因此任何既有清理路径对目标行都是正确的。
    //
    // DELETING requires backup admission in memory-primary mode and excludes the tombstone from write hits.
    // tombstone 持有的是被放弃的旧地址，没有任何其他行引用它们。本代码绝不提交其物理删除；
    // operator 的整 key 删除仍会选中 DELETING 行，该交互见 replication_audit 文档的残留说明。
    //
    // Tombstone retirement checks the full row and handles accounting; the swap is usage-neutral.
    ErrorCode BatchAdoptReplicaSpecs(RequestContext *request_context,
                                     const KeyVector &keys,
                                     const std::vector<AdoptReplicaTask> &tasks,
                                     std::vector<AdoptReplicaResult> &out_results);
    struct AddLocationRollbackPlan {
        // Confirmed-successful items (EC_OK + non-empty location id). The
        // caller submits these to the standard location delete pipeline.
        KeyVector pipeline_keys;
        std::vector<std::string> pipeline_location_ids;
        // Indices into the original batch whose metadata is confirmed to hold
        // no reference (or was never written). The caller may delete their
        // allocated URIs directly.
        std::vector<size_t> direct_delete_indices;
    };
    // Reconciles a failed BatchAddLocation batch into a rollback plan.
    // Confirmed-successful items are routed to the standard delete pipeline;
    // uncertain items (location id generated but write result failed/unknown)
    // are idempotently deleted from metadata and synced before their URIs may
    // be released. Whenever an item's metadata state cannot be confirmed, its
    // URI is retained (not added to direct_delete_indices).
    ErrorCode ReconcileAddLocationRollback(RequestContext *request_context,
                                           const KeyVector &keys,
                                           const std::vector<AddLocationResult> &add_results,
                                           AddLocationRollbackPlan &out_plan);
    // Metadata-free classification used when no MetaSearcher is available:
    // confirmed-successful items go to pipeline_* and items without a location
    // id go to direct_delete_indices, while uncertain items stay unclassified
    // so their URIs are retained. Returns the number of uncertain items.
    static size_t ClassifyAddLocationRollback(const KeyVector &keys,
                                              const std::vector<AddLocationResult> &add_results,
                                              AddLocationRollbackPlan &out_plan);
    class PrevalidatedTotalSize {
    public:
        [[nodiscard]] std::uint64_t value() const noexcept { return value_; }

    private:
        friend class CacheManager;
        explicit PrevalidatedTotalSize(std::uint64_t value) noexcept : value_(value) {}

        std::uint64_t value_ = 0;
    };
    struct ReplaceLocationSpecsTask {
        std::string location_id;
        DataStorageType type;
        CacheLocationStatus status;
        std::vector<LocationSpec> specs;
        InternedLocationId interned_location_id;
        const InternedLocationId *borrowed_interned_location_id = nullptr;
        std::optional<PrevalidatedTotalSize> prevalidated_total_size;
        bool location_id_retained = false;
        // ReportEvent owns the matching checksum-free storage until the synchronous batch returns.
        const std::shared_ptr<const LocationSpecStorage> *borrowed_spec_storage = nullptr;

        [[nodiscard]] size_t SpecCount() const noexcept { return specs.size(); }
        [[nodiscard]] const LocationSpec &SpecAt(size_t index) const noexcept { return specs[index]; }
        [[nodiscard]] LocationSpec &MutableSpecAt(size_t index) noexcept { return specs[index]; }

        [[nodiscard]] const std::string &ResolvedLocationId() const noexcept {
            const auto *interned = ResolvedInternedLocationId();
            return interned ? **interned : location_id;
        }
        [[nodiscard]] const InternedLocationId *ResolvedInternedLocationId() const noexcept {
            if (interned_location_id) {
                return &interned_location_id;
            }
            return borrowed_interned_location_id && *borrowed_interned_location_id ? borrowed_interned_location_id
                                                                                   : nullptr;
        }
    };
    std::vector<std::vector<int32_t>> GetWriteBatches(const KeyVector &keys) const;
    static ErrorCode ValidateReplaceLocationSpecsTask(const ReplaceLocationSpecsTask &task,
                                                      std::uint64_t &out_total_size);
    // Replaces existing specs or creates the stable location in one metadata
    // read-modify-write operation per batch. Keys and location ids within a
    // key must be unique. Every task requires non-empty, uniquely named specs
    // with valid URIs and cannot mix versioned/unversioned specs or multiple
    // snapshot versions. When supplied, the write-lease callback is invoked
    // once after the metadata read and before the first mutation; the returned
    // lease is retained until the operation returns.
    ErrorCode BatchReplaceLocationSpecs(RequestContext *request_context,
                                        const KeyVector &keys,
                                        const std::vector<std::vector<ReplaceLocationSpecsTask>> &tasks_per_key,
                                        std::vector<ErrorCode> &out_per_key_ec,
                                        AcquireMetadataWriteLeaseFunc acquire_write_lease = nullptr);
    // The flat form reuses ReportEvent's validated sizes and can consume its
    // task URIs. Generic tasks keep strict validation and copy/retry semantics,
    // as in BatchMergeLocationSpecsFlat. Metadata RMW/counting is unchanged.
    ErrorCode BatchReplaceLocationSpecsFlat(RequestContext *request_context,
                                            const KeyVector &keys,
                                            const std::vector<size_t> &task_offsets,
                                            std::vector<ReplaceLocationSpecsTask> &flat_tasks,
                                            std::vector<ErrorCode> &out_per_key_ec,
                                            AcquireMetadataWriteLeaseFunc acquire_write_lease = nullptr);
    struct MergeLocationSpecsTask {
        std::string location_id;
        DataStorageType type;
        CacheLocationStatus status;
        std::vector<LocationSpec> specs;
        // ReportEvent fully validates and parses every input URI before it
        // acquires the reporter mutation fence. Supplying this value lets its
        // internal merge path reuse the already computed aggregate size
        // instead of parsing every versioned URI a second time. Other callers
        // must leave it empty and receive the normal strict validation.
        std::optional<PrevalidatedTotalSize> prevalidated_total_size;
        InternedLocationId interned_location_id;
        // ReportEvent owns one canonical id per medium for the duration of
        // the synchronous Batch* call. Borrow it here so a 20K-key request
        // does not perform 20K atomic shared_ptr increments/decrements merely
        // to route tasks. A persisted CacheLocation still takes ownership.
        const InternedLocationId *borrowed_interned_location_id = nullptr;
        // ReportEvent overwhelmingly carries one spec per block. Keep that
        // value inline so a 20K-block request does not allocate 20K one-item
        // vectors; generic/multi-spec callers continue using specs unchanged.
        std::optional<LocationSpec> inline_spec;
        bool location_id_retained = false;
        // ReportEvent owns the matching checksum-free storage until the synchronous batch returns.
        const std::shared_ptr<const LocationSpecStorage> *borrowed_spec_storage = nullptr;

        [[nodiscard]] const std::string &ResolvedLocationId() const noexcept {
            const auto *interned = ResolvedInternedLocationId();
            return interned ? **interned : location_id;
        }
        [[nodiscard]] const InternedLocationId *ResolvedInternedLocationId() const noexcept {
            if (interned_location_id) {
                return &interned_location_id;
            }
            return borrowed_interned_location_id && *borrowed_interned_location_id ? borrowed_interned_location_id
                                                                                   : nullptr;
        }
        [[nodiscard]] size_t SpecCount() const noexcept { return specs.size() + (inline_spec ? 1 : 0); }
        [[nodiscard]] bool SpecsEmpty() const noexcept { return SpecCount() == 0; }
        [[nodiscard]] const LocationSpec &SpecAt(size_t index) const noexcept {
            return index < specs.size() ? specs[index] : *inline_spec;
        }
        [[nodiscard]] LocationSpec &MutableSpecAt(size_t index) noexcept {
            return index < specs.size() ? specs[index] : *inline_spec;
        }
        void PushReportEventSpec(LocationSpec &&spec, size_t max_spec_count) {
            if (specs.empty() && !inline_spec) {
                inline_spec.emplace(std::move(spec));
                return;
            }
            if (inline_spec) {
                specs.reserve(max_spec_count < 2 ? 2 : max_spec_count);
                specs.push_back(std::move(*inline_spec));
                inline_spec.reset();
            }
            specs.push_back(std::move(spec));
        }
    };
    // Keys and location ids within a key must be unique. Every task requires
    // non-empty, uniquely named specs with valid URIs and cannot mix
    // versioned/unversioned specs or multiple snapshot versions. The block
    // existence state and every requested target location are read
    // together, then merged in one targeted RMW phase. The optional write
    // lease is acquired once after that read and before the first mutation;
    // it is retained through the upsert so a concurrent lifecycle change can
    // fence work that was admitted under an older reporter generation.
    ErrorCode BatchMergeLocationSpecs(RequestContext *request_context,
                                      const KeyVector &keys,
                                      const std::vector<std::vector<MergeLocationSpecsTask>> &tasks_per_key,
                                      std::vector<ErrorCode> &out_per_key_ec,
                                      AcquireMetadataWriteLeaseFunc acquire_write_lease = nullptr);
    // Allocation-light equivalent used by ReportEvent. Tasks for key i are
    // stored in [task_offsets[i], task_offsets[i + 1]); offsets must start at
    // zero, be nondecreasing, and end at flat_tasks.size(). URI ownership in
    // CacheManager-prevalidated tasks can be consumed during the synchronous
    // call; their spec names remain available for per-item failure mapping.
    // Non-prevalidated flat tasks retain the generic copy semantics.
    ErrorCode BatchMergeLocationSpecsFlat(RequestContext *request_context,
                                          const KeyVector &keys,
                                          const std::vector<size_t> &task_offsets,
                                          std::vector<MergeLocationSpecsTask> &flat_tasks,
                                          std::vector<ErrorCode> &out_per_key_ec,
                                          AcquireMetadataWriteLeaseFunc acquire_write_lease = nullptr);
    // Per-call statistics of successfully removed whole locations. count is
    // used for the batch average/empty check; it is not a cumulative metric.
    struct DeletedLocationAgeStats {
        size_t count = 0;
        int64_t min_us = 0;
        int64_t max_us = 0;
        int64_t avg_us = 0;
    };
    struct DeleteLocationSpecsTask {
        std::string location_id;
        std::vector<std::string> spec_names;
        InternedLocationId interned_location_id;
        const InternedLocationId *borrowed_interned_location_id = nullptr;
        bool location_id_retained = false;

        [[nodiscard]] const std::string &ResolvedLocationId() const noexcept {
            const auto *interned = ResolvedInternedLocationId();
            return interned ? **interned : location_id;
        }
        [[nodiscard]] const InternedLocationId *ResolvedInternedLocationId() const noexcept {
            if (interned_location_id) {
                return &interned_location_id;
            }
            return borrowed_interned_location_id && *borrowed_interned_location_id ? borrowed_interned_location_id
                                                                                   : nullptr;
        }
    };
    // Missing block/location targets are idempotent EC_OK. Keys and location
    // ids within a key must be unique, and every task must name at least one
    // non-empty spec. When requested, out_missing_targets mirrors
    // tasks_per_key and marks missing block/location no-ops; an existing
    // location with only missing spec_names is not marked. The optional write
    // lease is acquired once after the metadata read and before the first
    // mutation. Optional age statistics include only successful whole-location
    // deletions with a valid creation timestamp, never partial-spec/no-op deletes.
    ErrorCode BatchDeleteLocationSpecs(RequestContext *request_context,
                                       const KeyVector &keys,
                                       const std::vector<std::vector<DeleteLocationSpecsTask>> &tasks_per_key,
                                       std::vector<std::vector<ErrorCode>> &out_batch_results,
                                       std::vector<std::vector<bool>> *out_missing_targets = nullptr,
                                       AcquireMetadataWriteLeaseFunc acquire_write_lease = nullptr,
                                       DeletedLocationAgeStats *out_create_age_stats = nullptr);
    struct LocationUpdateTask {
        std::string location_id;
        CacheLocationStatus new_status;
        using SpecChecksum = CacheLocation::SpecChecksumUpdate;
        // Optional independently stored spec payload checksums. Unnamed specs
        // and empty values leave existing checksums untouched.
        std::vector<SpecChecksum> spec_checksums;
    };
    ErrorCode BatchUpdateLocationStatus(RequestContext *request_context,
                                        const KeyVector &keys,
                                        const std::vector<std::vector<LocationUpdateTask>> &batch_tasks,
                                        std::vector<std::vector<ErrorCode>> &out_batch_results);
    struct LocationCASTask {
        std::string location_id;
        CacheLocationStatus old_status;
        CacheLocationStatus new_status;
        // Optional exact serialized value or structural snapshot checked inside
        // the metadata RMW. This closes the gap between a cleanup scan and its
        // status CAS when a stable location id is refreshed by a newer snapshot.
        std::string expected_location_value;
        CacheLocationConstPtr expected_location;
    };
    ErrorCode BatchCASLocationStatus(RequestContext *request_context,
                                     const KeyVector &keys,
                                     const std::vector<std::vector<LocationCASTask>> &batch_tasks,
                                     std::vector<std::vector<ErrorCode>> &out_batch_results,
                                     bool fill_missing_cache = false,
                                     LocationDeleteCheck delete_check = LocationDeleteCheck::kNone);
    struct LocationCADTask {
        std::string location_id;
        CacheLocationStatus expect_status;
    };
    // Duplicate non-empty (key, location_id) targets with identical conditions
    // execute and account once; results retain the input shape. Conflicting
    // conditions reject the whole batch with EC_BADARGS before any mutation.
    ErrorCode BatchCADLocationStatus(RequestContext *request_context,
                                     const KeyVector &keys,
                                     const std::vector<std::vector<LocationCADTask>> &batch_tasks,
                                     std::vector<std::vector<ErrorCode>> &out_batch_results);
    // Duplicate non-empty (key, location_id) targets with identical conditions
    // execute and account once; results retain the input shape. Conflicting
    // conditions reject the whole batch with EC_BADARGS before any mutation.
    ErrorCode BatchDeleteLocations(RequestContext *request_context,
                                   const KeyVector &keys,
                                   const LocationIdsPerKey &location_ids_per_key,
                                   std::vector<std::vector<ErrorCode>> &out_per_location_ec,
                                   const std::vector<std::vector<std::string>> &expected_location_values,
                                   bool adjust_storage_usage,
                                   bool adjust_reclaimed_key_count,
                                   bool maintenance_no_touch,
                                   bool force_delete_on_noent,
                                   const std::vector<std::vector<CacheLocationConstPtr>> *expected_locations = nullptr,
                                   bool allow_whole_key_delete = true);
    using LocationVisitor =
        std::function<void(KeyType block_key, const std::string &location_id, const CacheLocation &location)>;
    ErrorCode VisitAllLocations(RequestContext *request_context, size_t scan_batch_size, LocationVisitor visitor);
    using LocationCleanupPredicate =
        std::function<bool(KeyType block_key, const std::string &location_id, const CacheLocation &location)>;
    // Returning true from should_abort is a successful cancellation and therefore
    // returns EC_OK; it is not a storage or scan failure.
    ErrorCode CleanupLocationsByPredicate(RequestContext *request_context,
                                          DataStorageType storage_type,
                                          size_t scan_batch_size,
                                          LocationCleanupPredicate should_delete,
                                          std::function<bool()> should_abort = nullptr,
                                          AcquireMetadataWriteLeaseFunc acquire_cleanup_lease = nullptr);
    ErrorCode CleanupLocationsByHost(RequestContext *request_context,
                                     const std::string &host_suffix,
                                     DataStorageType storage_type,
                                     size_t scan_batch_size = 1000,
                                     std::function<bool()> should_abort = nullptr,
                                     AcquireMetadataWriteLeaseFunc acquire_cleanup_lease = nullptr);

private:
    ErrorCode PrefixMatchWithGroupsByHost(RequestContext *request_context,
                                          const KeyVector &keys,
                                          bool use_eagle_pop,
                                          const std::vector<std::string> &medium_filter,
                                          const std::vector<LocationSpecGroup> &location_spec_groups,
                                          std::vector<HostCacheMatch> &out_matches,
                                          const HostCacheQueryCallbacks *callbacks,
                                          size_t top_k_host_count,
                                          const std::vector<DataStorageType> &backend_types,
                                          SelectLocationPolicy *policy,
                                          char state_category,
                                          size_t window_blocks,
                                          bool cross_node_tp = false) const;
    template <typename Task>
    class LocationSpecsTaskView;

    ErrorCode BatchReplaceLocationSpecsImpl(RequestContext *request_context,
                                            const KeyVector &keys,
                                            LocationSpecsTaskView<ReplaceLocationSpecsTask> tasks,
                                            std::vector<ErrorCode> &out_per_key_ec,
                                            AcquireMetadataWriteLeaseFunc acquire_write_lease);

    ErrorCode BatchMergeLocationSpecsImpl(RequestContext *request_context,
                                          const KeyVector &keys,
                                          LocationSpecsTaskView<MergeLocationSpecsTask> tasks,
                                          std::vector<ErrorCode> &out_per_key_ec,
                                          AcquireMetadataWriteLeaseFunc acquire_write_lease);

    struct StorageTypeWeights {
        static constexpr size_t NFS = 5;          // NFS存储权重较高
        static constexpr size_t MOONCAKE = 3;     // Mooncake存储权重中等
        static constexpr size_t THREEFS = 3;      // 3FS存储权重较低
        static constexpr size_t TAIR_MEMPOOL = 3; // Tair存储权重最低
        static constexpr size_t DEFAULT = 1;      // 默认权重
    };
    struct MetaSearcherMetrics {
        int64_t index_serialize_time_us = 0;
        int64_t index_deserialize_time_us = 0;
    };

    // out_source_candidates 按本函数的 keys（已去掉 mask 的查询列表）对齐，只填命中
    // 前缀；由 PrefixMatch 负责散射回原始 key 下标。
    ErrorCode PrefixMatchBestLocationImpl(RequestContext *request_context,
                                          const KeyVector &keys,
                                          CacheLocationVector &out_locations,
                                          SelectLocationPolicy *policy,
                                          const CheckLocDataExistFunc &check_loc_data_exist,
                                          const CheckStorageLocationsExistFunc &check_storage_locations_exist,
                                          const std::vector<std::string> &requested_specs,
                                          LocationsPerKey *out_source_candidates = nullptr) const;

    std::shared_ptr<MetaIndexer> meta_indexer_;
    CheckLocDataExistFunc check_loc_data_exist_func_;
    SubmitDelReqFunc submit_del_req_func_;
};

} // namespace kv_cache_manager
