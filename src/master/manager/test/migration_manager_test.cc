#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <limits>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#include "src/master/common/env_util.h"
#include "src/master/common/request_context.h"
#include "src/master/common/string_util.h"
#include "src/master/common/unittest.h"
#include "src/master/config/cache_config.h"
#include "src/master/config/instance_group.h"
#include "src/master/config/instance_info.h"
#include "src/master/config/meta_indexer_config.h"
#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/config/registry_manager.h"
#include "src/master/data_storage/data_storage_manager.h"
#include "src/master/data_storage/data_storage_uri.h"
#include "src/master/data_storage/dummy_backend.h"
#include "src/master/event/event_manager.h"
#include "src/master/event/event_publisher.h"
#include "src/master/manager/data_storage_selector.h"
#include "src/master/manager/meta_searcher.h"
#include "src/master/manager/migration_manager.h"
#include "src/master/manager/schedule_plan_executor.h"
#include "src/master/meta/cache_location.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/meta_indexer_manager.h"
#include "src/master/meta/meta_local_backend.h"
#include "src/master/metrics/metrics_registry.h"
#include "stub.h"

using namespace kv_cache_manager;

TEST(MigrationCopyBatchConfigTest, ReadsAliasesOnceAndDefaultsInvalidLimits) {
    const ScopedEnv uri_env("KVCM_MIGRATION_COPY_BATCH_MAX_URIS", "6");
    const ScopedEnv bytes_env("KVCM_MIGRATION_COPY_BATCH_MAX_BYTES", "4096");
    const ScopedEnv uri_alias("kvcm.migration.copy_batch_max_uris", nullptr);
    const ScopedEnv bytes_alias("kvcm.migration.copy_batch_max_bytes", nullptr);
    const MigrationManager fallback(nullptr, nullptr, nullptr);
    EXPECT_EQ(6u, fallback.copy_batch_max_uris_);
    EXPECT_EQ(4096u, fallback.copy_batch_max_bytes_);

    const ScopedEnv uri_override("kvcm.migration.copy_batch_max_uris", "64");
    const ScopedEnv bytes_override("kvcm.migration.copy_batch_max_bytes", "8192");
    const MigrationManager overridden(nullptr, nullptr, nullptr);
    EXPECT_EQ(64u, overridden.copy_batch_max_uris_);
    EXPECT_EQ(8192u, overridden.copy_batch_max_bytes_);
    EXPECT_EQ(6u, fallback.copy_batch_max_uris_);
    EXPECT_EQ(4096u, fallback.copy_batch_max_bytes_);

    const ScopedEnv bad_uri("kvcm.migration.copy_batch_max_uris", "65");
    const ScopedEnv bad_bytes("kvcm.migration.copy_batch_max_bytes", "4GiB");
    const MigrationManager invalid(nullptr, nullptr, nullptr);
    EXPECT_EQ(64u, invalid.copy_batch_max_uris_);
    EXPECT_EQ(4294967296ULL, invalid.copy_batch_max_bytes_);
}

namespace {
class FaultyUpsertBackend : public MetaLocalBackend {
public:
    void FailNextUpsertAfterCommit(ErrorCode ec) { reply_error_ = ec; }
    void ArmDropAllUpserts(ErrorCode ec = EC_ERROR) { drop_error_.store(ec, std::memory_order_relaxed); }
    void DisarmDropAllUpserts() { drop_error_.store(EC_OK, std::memory_order_relaxed); }

    std::vector<ErrorCode> Upsert(RequestContext *request_context,
                                  const KeyTypeVec &keys,
                                  const CacheLocationMapVector &locations,
                                  const PropertyMapVector &properties) noexcept override {
        const auto drop_error = drop_error_.load(std::memory_order_relaxed);
        if (drop_error != EC_OK) {
            return std::vector<ErrorCode>(keys.size(), drop_error);
        }
        auto results = MetaLocalBackend::Upsert(request_context, keys, locations, properties);
        if (reply_error_ != EC_OK) {
            std::fill(results.begin(), results.end(), reply_error_);
            reply_error_ = EC_OK;
        }
        return results;
    }

private:
    ErrorCode reply_error_ = EC_OK;
    std::atomic<ErrorCode> drop_error_{EC_OK};
};

class RetirementReplyBackend : public MetaLocalBackend {
public:
    std::vector<ErrorCode>
    DeleteLocations(RequestContext *context, const KeyTypeVec &keys, const LocationIdsPerKey &ids) noexcept override {
        if (drop_delete) {
            replies.insert(replies.end(), keys.size(), EC_OK);
            return std::vector<ErrorCode>(keys.size(), EC_OK);
        }
        LocationsPerKey locations;
        const auto before = GetLocationsForMaintenance(context, keys, ids, locations);
        auto results = MetaLocalBackend::DeleteLocationsForMaintenance(context, keys, ids);
        for (size_t i = 0; i < keys.size(); ++i) {
            if (results[i] == EC_OK &&
                std::all_of(before[i].begin(), before[i].end(), [](ErrorCode ec) { return ec == EC_NOENT; })) {
                results[i] = EC_NOENT;
            }
        }
        if (lose_next_reply) {
            lose_next_reply = false;
            std::fill(results.begin(), results.end(), EC_TIMEOUT);
        }
        replies.insert(replies.end(), results.begin(), results.end());
        return results;
    }

    std::vector<ErrorCode> DeleteLocationsForMaintenance(RequestContext *context,
                                                         const KeyTypeVec &keys,
                                                         const LocationIdsPerKey &ids) noexcept override {
        return DeleteLocations(context, keys, ids);
    }

    ErrorCode CompareAndUpsertLocations(RequestContext *context,
                                        KeyType key,
                                        const CacheLocationMap &expected,
                                        const CacheLocationMap &replacement) noexcept override {
        ++conditional_writes;
        if (delete_before_compare) {
            delete_before_compare = false;
            EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, MetaLocalBackend::Delete(context, {key}));
        }
        return MetaLocalBackend::CompareAndUpsertLocations(context, key, expected, replacement);
    }

    bool lose_next_reply = false;
    bool drop_delete = false;
    bool delete_before_compare = false;
    size_t conditional_writes = 0;
    std::vector<ErrorCode> replies;
};

std::vector<LocationSpec> CopySourceSpecs(const CacheLocation &location) {
    std::vector<LocationSpec> specs;
    specs.reserve(location.SpecCount());
    for (size_t i = 0; i < location.SpecCount(); ++i) {
        specs.push_back(location.CopyLocationSpec(i));
    }
    return specs;
}

ErrorCode BatchAddLocationForTest(MetaSearcher *meta_searcher,
                                  RequestContext *request_context,
                                  const KeyVector &keys,
                                  const CacheLocationVector &locations,
                                  std::vector<std::string> &out_location_ids) {
    std::vector<MetaSearcher::AddLocationResult> results;
    const ErrorCode ec = meta_searcher->BatchAddLocation(request_context, keys, locations, results);
    out_location_ids.clear();
    out_location_ids.reserve(results.size());
    for (const auto &result : results) {
        out_location_ids.push_back(result.location_id);
    }
    return ec;
}

std::atomic<int> g_promotion_sync_call_count{0};

bool FailFirstPromotionSyncStub(void * /*obj*/, const KeyVector & /*keys*/) noexcept {
    return g_promotion_sync_call_count.fetch_add(1, std::memory_order_acq_rel) > 0;
}

} // namespace

namespace cleanup_submission_stub {
using SubmitMethod = bool (SchedulePlanExecutor::*)(const CacheLocationDelRequest &, ScheduleTaskClass);
std::vector<CacheLocationDelRequest> requests;
bool accepted = true;
bool admit_inline = false;

bool Submit(void *executor, const CacheLocationDelRequest &request, ScheduleTaskClass task_class) {
    EXPECT_EQ(ScheduleTaskClass::kMigrationContinuation, task_class);
    requests.push_back(request);
    if (admit_inline) {
        EXPECT_EQ(EC_OK, static_cast<SchedulePlanExecutor *>(executor)->Submit(request).get().status);
    }
    return accepted;
}

void Install(Stub &stub, bool accept = true, bool run_inline = false) {
    requests.clear();
    accepted = accept;
    admit_inline = run_inline;
    stub.set(static_cast<SubmitMethod>(&SchedulePlanExecutor::SubmitNonBlocking), Submit);
}
} // namespace cleanup_submission_stub

namespace replica_resolution_stub {
using SubmitTaskMethod = bool (SchedulePlanExecutor::*)(ScheduleTaskClass,
                                                        std::function<void()>,
                                                        std::chrono::microseconds,
                                                        std::function<void()>);
std::function<void()> queued_pass;
std::size_t scheduled_passes = 0;
std::function<void()> before_sync;

bool CapturePass(void *,
                 ScheduleTaskClass task_class,
                 std::function<void()> pass,
                 std::chrono::microseconds,
                 std::function<void()>) {
    EXPECT_EQ(ScheduleTaskClass::kSystem, task_class);
    ++scheduled_passes;
    queued_pass = std::move(pass);
    return true;
}

bool Sync(void *, const KeyVector &) noexcept {
    if (before_sync) {
        auto pause = std::move(before_sync);
        before_sync = {};
        pause();
    }
    return true;
}
} // namespace replica_resolution_stub

namespace destination_specs_capture_stub {
std::vector<std::vector<uint32_t>> g_name_ids;

void Reset() { g_name_ids.clear(); }

ErrorCode BatchAddLocation_stub(void * /*obj*/,
                                RequestContext * /*request_context*/,
                                const KeyVector &keys,
                                const CacheLocationVector &locations,
                                std::vector<MetaSearcher::AddLocationResult> &out_results,
                                const LocationIdVector & /*metadata_source_ids*/) {
    for (const CacheLocationConstPtr &location : locations) {
        EXPECT_EQ(location->spec_size(), location->SpecCount());
        std::vector<uint32_t> &names = g_name_ids.emplace_back();
        std::vector<LocationSpecEntry> entries;
        entries.reserve(location->SpecCount());
        for (size_t i = 0; i < location->SpecCount(); ++i) {
            names.push_back(location->SpecNameId(i));
            entries.push_back({names.back(), DataStorageUri(location->SpecUriString(i)).ToUriString()});
        }
        const std::shared_ptr<const LocationSpecStorage> compact = CreateLocationSpecStorage(std::move(entries));
        EXPECT_EQ(sizeof(CacheLocation) + sizeof(void *) * 2 + (compact ? compact->EstimateMemUsage() : 0),
                  location->EstimateMemUsage());
    }
    out_results.assign(keys.size(), {});
    for (size_t i = 0; i < out_results.size(); ++i) {
        out_results[i].ec = EC_OK;
        out_results[i].location_id = "captured_dst_" + std::to_string(i);
    }
    return EC_OK;
}
} // namespace destination_specs_capture_stub

namespace prepared_batch_allocation_stub {
int g_create_batch_calls = 0;
std::vector<DataStorageCreateRequest> g_requests;
DataStorageBatchCreateResult g_results;
std::vector<DataStorageUri> g_deleted_uris;
std::function<void(DataStorageBatchCreateResult &)> g_reply;

void Reset(std::function<void(DataStorageBatchCreateResult &)> reply) {
    g_create_batch_calls = 0;
    g_requests.clear();
    g_results.clear();
    g_deleted_uris.clear();
    g_reply = std::move(reply);
}

DataStorageBatchCreateResult CreateBatch_stub(void * /*obj*/,
                                               RequestContext * /*rc*/,
                                               const std::string &name,
                                               const std::vector<DataStorageCreateRequest> &requests,
                                               std::function<void()> /*cb*/) {
    EXPECT_EQ("cold_01", name);
    ++g_create_batch_calls;
    g_requests = requests;
    g_results.assign(requests.size(), {});
    for (size_t i = 0; i < requests.size(); ++i) {
        const auto &request = requests[i];
        for (const auto &key : request.keys) {
            g_results[i].emplace_back(
                EC_OK, DataStorageUri("dummy://" + name + "/" + key + "?size=" + std::to_string(request.size_per_key)));
        }
    }
    g_reply(g_results);
    return g_results;
}

std::vector<ErrorCode> Delete_stub(void * /*obj*/,
                                   RequestContext * /*rc*/,
                                   const std::string &name,
                                   const std::vector<DataStorageUri> &uris,
                                   std::function<void()> /*cb*/) {
    EXPECT_EQ("cold_01", name);
    g_deleted_uris.insert(g_deleted_uris.end(), uris.begin(), uris.end());
    return std::vector<ErrorCode>(uris.size(), EC_OK);
}

bool WasDeleted(const DataStorageUri &uri) {
    return std::any_of(g_deleted_uris.begin(), g_deleted_uris.end(), [&](const DataStorageUri &deleted) {
        return deleted.ToUriString() == uri.ToUriString();
    });
}
} // namespace prepared_batch_allocation_stub

// ---- batch Create 返回 shape 测试存根 ----
// DataStorageBackend::Create 的契约是 keys/results 按下标一一对应；这里分别制造短返回和长返回，
// 并记录所有成功返回的 URI，验证 shape 异常时调用方不会采用任何结果且会全部回滚。
namespace create_result_shape_stub {
enum class Shape {
    kShort,
    kLong,
};

Shape g_shape = Shape::kShort;
std::vector<DataStorageUri> g_created_uris;
std::vector<DataStorageUri> g_deleted_uris;

void Reset(Shape shape) {
    g_shape = shape;
    g_created_uris.clear();
    g_deleted_uris.clear();
}

std::vector<std::pair<ErrorCode, DataStorageUri>> Create_stub(void * /*obj*/,
                                                              RequestContext * /*rc*/,
                                                              const std::string &name,
                                                              const std::vector<std::string> &keys,
                                                              size_t size,
                                                              std::function<void()> /*cb*/) {
    const std::size_t result_count = g_shape == Shape::kShort ? (keys.empty() ? 0 : keys.size() - 1) : keys.size() + 1;
    std::vector<std::pair<ErrorCode, DataStorageUri>> results;
    results.reserve(result_count);
    for (std::size_t i = 0; i < result_count; ++i) {
        const std::string key = i < keys.size() ? keys[i] : "unexpected_extra_" + std::to_string(i);
        DataStorageUri uri("dummy://" + name + "/" + key + "?size=" + std::to_string(size));
        g_created_uris.push_back(uri);
        results.emplace_back(EC_OK, std::move(uri));
    }
    return results;
}

std::vector<ErrorCode> Delete_stub(void * /*obj*/,
                                   RequestContext * /*rc*/,
                                   const std::string & /*name*/,
                                   const std::vector<DataStorageUri> &uris,
                                   std::function<void()> /*cb*/) {
    g_deleted_uris.insert(g_deleted_uris.end(), uris.begin(), uris.end());
    return std::vector<ErrorCode>(uris.size(), EC_OK);
}

bool WasDeleted(const DataStorageUri &created) {
    return std::any_of(g_deleted_uris.begin(), g_deleted_uris.end(), [&](const DataStorageUri &deleted) {
        return deleted.ToUriString() == created.ToUriString();
    });
}
} // namespace create_result_shape_stub

// ---- prepared BatchSubmit 逐项 Create 失败测试存根 ----
// 返回数量严格对齐，但第二项失败，验证普通 per-item failure 不会扩大成整组失败。
namespace prepared_batch_partial_create_stub {
int g_create_calls = 0;
std::vector<std::size_t> g_create_key_counts;

void Reset() {
    g_create_calls = 0;
    g_create_key_counts.clear();
}

std::vector<std::pair<ErrorCode, DataStorageUri>> Create_stub(void * /*obj*/,
                                                              RequestContext * /*rc*/,
                                                              const std::string &name,
                                                              const std::vector<std::string> &keys,
                                                              size_t size,
                                                              std::function<void()> /*cb*/) {
    ++g_create_calls;
    g_create_key_counts.push_back(keys.size());
    std::vector<std::pair<ErrorCode, DataStorageUri>> results;
    results.reserve(keys.size());
    for (std::size_t i = 0; i < keys.size(); ++i) {
        if (i == 1) {
            results.emplace_back(EC_ERROR, DataStorageUri{});
            continue;
        }
        results.emplace_back(EC_OK,
                             DataStorageUri("dummy://" + name + "/" + keys[i] + "?size=" + std::to_string(size)));
    }
    return results;
}
} // namespace prepared_batch_partial_create_stub

namespace mark_query_result_stub {
ErrorCode g_aggregate_ec = EC_OK;
std::vector<ErrorCode> g_per_key_ecs;
PropertyMapVector g_properties;

void Reset() {
    g_aggregate_ec = EC_OK;
    g_per_key_ecs.clear();
    g_properties.clear();
}

MetaIndexer::Result GetProperties_stub(void * /*obj*/,
                                       RequestContext * /*rc*/,
                                       const KeyVector & /*keys*/,
                                       const std::vector<std::string> & /*property_names*/,
                                       PropertyMapVector &out_properties) noexcept {
    out_properties = g_properties;
    MetaIndexer::Result result(g_aggregate_ec);
    result.error_codes = g_per_key_ecs;
    return result;
}
} // namespace mark_query_result_stub

namespace preparing_reservation_stub {
MigrationManager *g_manager = nullptr;
std::vector<std::pair<std::string, int64_t>> g_expected_reservations;
bool g_all_reserved_before_create = true;
bool g_all_block_scoped_targets_protected = true;
bool g_cancel_first_reservation_on_create = false;
std::optional<ErrorCode> g_cancel_result;
int g_create_calls = 0;
std::vector<std::size_t> g_create_key_counts;
std::vector<DataStorageUri> g_deleted_uris;
std::vector<std::shared_ptr<std::promise<PlanExecuteResult>>> g_pending_copy_promises;
std::optional<int64_t> g_fail_admission_key;

void Reset() {
    g_manager = nullptr;
    g_expected_reservations.clear();
    g_all_reserved_before_create = true;
    g_all_block_scoped_targets_protected = true;
    g_cancel_first_reservation_on_create = false;
    g_cancel_result.reset();
    g_create_calls = 0;
    g_create_key_counts.clear();
    g_deleted_uris.clear();
    g_pending_copy_promises.clear();
    g_fail_admission_key.reset();
}

std::vector<std::pair<ErrorCode, DataStorageUri>> Create_stub(void * /*obj*/,
                                                              RequestContext * /*rc*/,
                                                              const std::string & /*name*/,
                                                              const std::vector<std::string> &keys,
                                                              size_t size,
                                                              std::function<void()> /*cb*/) {
    ++g_create_calls;
    g_create_key_counts.push_back(keys.size());
    for (const auto &[instance_id, block_key] : g_expected_reservations) {
        g_all_reserved_before_create =
            g_all_reserved_before_create && g_manager != nullptr && g_manager->HasMigrationTask(instance_id, block_key);
        // Create 发生在 BatchAddLocation 之前，此时 reservation 还没有 id；任意非空候选 id 都应受
        // (instance, block) 临时保护，否则 publish->bind 窗口仍会被 Reclaimer 穿透。
        g_all_block_scoped_targets_protected =
            g_all_block_scoped_targets_protected && g_manager != nullptr &&
            g_manager->HasActiveCopyTargetLocation(instance_id, block_key, "future_location_probe");
    }
    if (g_cancel_first_reservation_on_create && g_create_calls == 1 && g_manager != nullptr &&
        !g_expected_reservations.empty()) {
        const auto &[instance_id, block_key] = g_expected_reservations.front();
        g_cancel_result = g_manager->Cancel(instance_id, block_key);
    }

    std::vector<std::pair<ErrorCode, DataStorageUri>> results;
    results.reserve(keys.size());
    for (const auto &key : keys) {
        results.emplace_back(EC_OK, DataStorageUri("dummy://cold_01/" + key + "?size=" + std::to_string(size)));
    }
    return results;
}

std::vector<ErrorCode> Delete_stub(void * /*obj*/,
                                   RequestContext * /*rc*/,
                                   const std::string & /*name*/,
                                   const std::vector<DataStorageUri> &uris,
                                   std::function<void()> /*cb*/) {
    g_deleted_uris.insert(g_deleted_uris.end(), uris.begin(), uris.end());
    return std::vector<ErrorCode>(uris.size(), EC_OK);
}

MetaIndexer::Result ReadModifyWriteAllLocationsFail_stub(void * /*obj*/,
                                                         RequestContext * /*rc*/,
                                                         const KeyVector &keys,
                                                         const AllLocationsModifierFunc & /*modifier*/) noexcept {
    MetaIndexer::Result result(EC_ERROR);
    result.error_codes.assign(keys.size(), EC_ERROR);
    return result;
}

MetaIndexer::Result RevokeAndFailAdd(void *obj,
                                     RequestContext *context,
                                     const KeyVector &keys,
                                     const AllLocationsModifierFunc &modifier) noexcept {
    g_manager->SetPrimaryEpochProvider([] { return uint64_t{8}; });
    return ReadModifyWriteAllLocationsFail_stub(obj, context, keys, modifier);
}

MetaIndexer::Result ReadModifyWriteAllLocationsPartialFail_stub(void *obj,
                                                                RequestContext *rc,
                                                                const KeyVector &keys,
                                                                const AllLocationsModifierFunc &modifier) noexcept {
    // Exercise real shard locking and source validation. Inject a failure only
    // after admission has produced a rollback-only destination location ID.
    const auto fail_selected = [&](const CacheLocationMap &existing,
                                   ErrorCode ec,
                                   size_t index,
                                   PropertyMap &properties,
                                   CacheLocationMap &locations) -> ModifierResult {
        const auto result = modifier(existing, ec, index, properties, locations);
        if (result.first == MA_OK && g_fail_admission_key == keys[index]) {
            return {MA_FAIL, EC_NOSPC};
        }
        return result;
    };
    return static_cast<MetaIndexer *>(obj)->ReadModifyWriteBlockImpl(rc, keys, {}, fail_selected);
}

using CopySubmitLocation = std::future<PlanExecuteResult> (SchedulePlanExecutor::*)(const CacheLocationCopyRequest &);

std::future<PlanExecuteResult> CopySubmitInvalid_stub(void * /*obj*/, const CacheLocationCopyRequest & /*request*/) {
    return {};
}

std::future<PlanExecuteResult> CopySubmitPending_stub(void * /*obj*/, const CacheLocationCopyRequest & /*request*/) {
    auto promise = std::make_shared<std::promise<PlanExecuteResult>>();
    auto future = promise->get_future();
    g_pending_copy_promises.push_back(std::move(promise));
    return future;
}
} // namespace preparing_reservation_stub

namespace async_admission_stub {
std::vector<int64_t> g_submitted_blocks;
std::vector<std::shared_ptr<std::promise<PlanExecuteResult>>> g_pending_promises;

void Reset() {
    g_submitted_blocks.clear();
    g_pending_promises.clear();
}

bool SupportsAsyncCopy_stub(void * /*obj*/, const std::string & /*storage_name*/) { return true; }

AsyncCopyExecuteSubmitResult SubmitAsyncCopy_stub(void * /*obj*/,
                                                  const CacheLocationCopyRequest &request,
                                                  const std::string &operation_id,
                                                  const AsyncCopyOptions & /*options*/) {
    AsyncCopyExecuteSubmitResult result;
    result.submit_result.status = EC_OK;
    result.submit_result.accepted = true;
    result.submit_result.operation_id = operation_id;
    auto promise = std::make_shared<std::promise<PlanExecuteResult>>();
    result.future = promise->get_future();
    g_pending_promises.push_back(std::move(promise));
    g_submitted_blocks.push_back(request.block_key);
    return result;
}
} // namespace async_admission_stub

namespace async_submission_accounting_stub {
MigrationManager *manager = nullptr;
std::string instance;
int64_t block_key = 0;
bool cancel_on_submit = false;
bool acceptance_unknown = false;
bool accepted = false;
size_t calls = 0;
size_t expected_active = 1;
AsyncCopyCompletion *defer_completion = nullptr;

AsyncCopySubmitResult CopyAsync(void *,
                                RequestContext *,
                                const std::string &,
                                const std::vector<DataStorageUri> &,
                                const std::vector<DataStorageUri> &,
                                const std::string &operation_id,
                                const AsyncCopyOptions &,
                                AsyncCopyCompletion completion) {
    ++calls;
    EXPECT_EQ(expected_active, manager->ActiveTaskCount());
    EXPECT_EQ(expected_active, manager->GetStats().async_copy_inflight_operations);
    if (cancel_on_submit) {
        EXPECT_EQ(EC_OK, manager->Cancel(instance, block_key));
    }
    AsyncCopySubmitResult result;
    result.operation_id = operation_id;
    result.status = accepted ? EC_OK : EC_OUT_OF_LIMIT;
    result.accepted = accepted;
    result.acceptance_unknown = acceptance_unknown;
    result.detail = "local coordinator admission";
    if (accepted && defer_completion) {
        *defer_completion = std::move(completion);
    } else if (accepted) {
        AsyncCopyBatchResult failure;
        failure.status = EC_ERROR;
        completion(std::move(failure));
    }
    return result;
}

AsyncCopyExecuteSubmitResult AcceptedWithoutFuture(void *,
                                                   const CacheLocationCopyRequest &,
                                                   const std::string &operation_id,
                                                   const AsyncCopyOptions &) {
    AsyncCopyExecuteSubmitResult result;
    result.submit_result.status = EC_OK;
    result.submit_result.accepted = true;
    result.submit_result.operation_id = operation_id;
    return result;
}

} // namespace async_submission_accounting_stub

// ---- submission 并发与锁域测试存根 ----
// 第一笔 migration Create 可由测试精确卡住；后续 Create 仍可进入，用来区分“共享 lifecycle
// barrier + 短准入锁”和旧的全函数互斥锁。所有状态都在同一 mutex 下访问，避免测试自身 data race。
namespace submission_concurrency_stub {
std::mutex g_mutex;
std::condition_variable g_cv;
bool g_block_first_create = false;
bool g_first_create_entered = false;
bool g_release_first_create = false;
bool g_fail_first_create = false;
int g_create_calls = 0;

void Reset(bool block_first_create = true, bool fail_first_create = false) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_block_first_create = block_first_create;
    g_first_create_entered = false;
    g_release_first_create = false;
    g_fail_first_create = fail_first_create;
    g_create_calls = 0;
}

bool WaitForFirstCreate(std::chrono::milliseconds timeout = std::chrono::seconds(5)) {
    std::unique_lock<std::mutex> lock(g_mutex);
    return g_cv.wait_for(lock, timeout, []() { return g_first_create_entered; });
}

void ReleaseFirstCreate() {
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        g_release_first_create = true;
    }
    g_cv.notify_all();
}

int CreateCallCount() {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_create_calls;
}

std::vector<std::pair<ErrorCode, DataStorageUri>> Create_stub(void * /*obj*/,
                                                              RequestContext * /*rc*/,
                                                              const std::string &name,
                                                              const std::vector<std::string> &keys,
                                                              size_t size,
                                                              std::function<void()> /*cb*/) {
    {
        std::unique_lock<std::mutex> lock(g_mutex);
        const int call_index = ++g_create_calls;
        if (g_block_first_create && call_index == 1) {
            g_first_create_entered = true;
            g_cv.notify_all();
            g_cv.wait(lock, []() { return g_release_first_create; });
        }
        if (g_fail_first_create && call_index == 1) {
            return std::vector<std::pair<ErrorCode, DataStorageUri>>(keys.size(), {EC_ERROR, DataStorageUri{}});
        }
    }

    std::vector<std::pair<ErrorCode, DataStorageUri>> results;
    results.reserve(keys.size());
    for (const auto &key : keys) {
        results.emplace_back(EC_OK, DataStorageUri("dummy://" + name + "/" + key + "?size=" + std::to_string(size)));
    }
    return results;
}
} // namespace submission_concurrency_stub

class CaptureEventPublisher : public EventPublisher {
public:
    bool Init(const std::string & /*config*/) override { return true; }
    bool Publish(const std::shared_ptr<BaseEvent> &event) override {
        events.push_back(event);
        return true;
    }
    bool Stop() override { return true; }

    std::vector<std::shared_ptr<BaseEvent>> events;
};

class RecordingAllocationBackend : public DummyBackend {
public:
    using DummyBackend::DummyBackend;
    DataStorageType GetType() override { return reported_type; }
    DataStorageCreateResult CreateWithSession(const std::vector<std::string> &keys,
                                              size_t size_per_key,
                                              const std::string &trace_id,
                                              std::function<void()> cb,
                                              const std::string &session_id) override {
        sessions.push_back(session_id);
        if (sessions.size() == fail_on_call) {
            return DataStorageCreateResult(keys.size(), {EC_ERROR, DataStorageUri{}});
        }
        return Create(keys, size_per_key, trace_id, std::move(cb));
    }

    DataStorageType reported_type = DataStorageType::DATA_STORAGE_TYPE_DUMMY;
    size_t fail_on_call = 0;
    std::vector<std::string> sessions;
};

class MigrationManagerTest : public TESTBASE {
public:
    void SetUp() override {
        metrics_registry_ = std::make_shared<MetricsRegistry>();
        meta_manager_ = std::make_shared<MetaIndexerManager>();
        data_storage_manager_ = std::make_shared<DataStorageManager>(metrics_registry_);
        schedule_plan_executor_ =
            std::make_shared<SchedulePlanExecutor>(2, meta_manager_, data_storage_manager_, metrics_registry_);
    }

    void TearDown() override {}

    void AdmitMigrationCleanupInline(Stub &stub, const std::shared_ptr<MigrationManager> &manager) {
        schedule_plan_executor_->SetCopyFenceSnapshotReader(
            [owner = std::weak_ptr<MigrationManager>(manager)](const std::string &instance_id, const KeyVector &keys) {
                auto active_manager = owner.lock();
                return active_manager ? active_manager->SnapshotCopyLocationFences(instance_id, keys)
                                      : CopyLocationFenceSnapshot{};
            });
        cleanup_submission_stub::Install(stub, true, true);
    }

    std::shared_ptr<MetaStorageBackendConfig> ConstructMetaStorageBackendConfig() {
        auto cfg = std::make_shared<MetaStorageBackendConfig>();
        std::string local_path = GetPrivateTestRuntimeDataPath() + "migration_meta_backend";
        cfg->SetStorageUri("file://" + local_path);
        std::error_code ec;
        if (std::filesystem::exists(local_path, ec)) {
            std::remove(local_path.c_str());
        }
        return cfg;
    }

    bool CreateMetaIndexer(const std::string &instance_id) {
        auto meta_indexer_config = std::make_shared<MetaIndexerConfig>();
        meta_indexer_config->meta_storage_backend_config_ = ConstructMetaStorageBackendConfig();
        meta_indexer_config->mutex_shard_num_ = 32;
        meta_indexer_config->max_key_count_ = 10000;
        return meta_manager_->CreateMetaIndexer(instance_id, meta_indexer_config, {}, nullptr) == ErrorCode::EC_OK;
    }

    // 必须在写入任何数据之前替换后端，否则已写入的 location 会随旧后端一起丢失。
    FaultyUpsertBackend *ReplaceWithFaultyUpsertBackend() {
        auto backend_config = ConstructMetaStorageBackendConfig();
        auto backend = std::make_unique<FaultyUpsertBackend>();
        EXPECT_EQ(EC_OK, backend->Init(kInstance, backend_config));
        EXPECT_EQ(EC_OK, backend->Open());
        auto backend_raw = backend.get();
        auto indexer = meta_manager_->GetMetaIndexer(kInstance);
        indexer->backend_manager_->persistent_backend_->Close();
        indexer->backend_manager_->persistent_backend_ = std::move(backend);
        indexer->backend_manager_->cache_backend_.reset();
        return backend_raw;
    }

    bool CreateDummyStorage(const std::string &name,
                            const std::string &root,
                            std::shared_ptr<RecordingAllocationBackend> backend = nullptr,
                            int keys_per_file = 1) {
        auto spec = std::make_shared<DummyStorageSpec>();
        spec->set_root_path(root);
        spec->set_key_count_per_file(keys_per_file);
        StorageConfig config;
        config.set_type(DataStorageType::DATA_STORAGE_TYPE_DUMMY);
        config.set_global_unique_name(name);
        config.set_storage_spec(spec);
        if (backend) {
            if (backend->Open(config, "test_trace_id") != EC_OK) {
                return false;
            }
            return data_storage_manager_->storage_map_.emplace(name, std::move(backend)).second;
        }
        auto rc = std::make_shared<RequestContext>("test_trace_id");
        return data_storage_manager_->RegisterStorage(rc.get(), name, config) == ErrorCode::EC_OK;
    }

    // 在指定 instance 的 hot 存储上创建一个 SERVING 源 location，可选写入真实源文件内容。
    std::string CreateSourceLocationForInstance(const std::string &instance_id,
                                                int64_t block_key,
                                                const std::string &hot_storage,
                                                bool write_file,
                                                const std::string &content,
                                                int64_t create_time = 0,
                                                std::optional<std::string> checksum = std::nullopt,
                                                std::string_view key_meta = {},
                                                const std::string &session_id = {}) {
        auto rc = std::make_shared<RequestContext>("create_source");
        std::string key = instance_id + "/TP0/" + StringUtil::Uint64ToHex(block_key);
        auto results = data_storage_manager_->Create(rc.get(), hot_storage, {key}, content.size(), nullptr);
        EXPECT_EQ(1u, results.size());
        EXPECT_EQ(ErrorCode::EC_OK, results[0].first);
        DataStorageUri src_uri = results[0].second;

        if (write_file) {
            std::filesystem::path p = src_uri.GetPath();
            std::error_code ec;
            std::filesystem::create_directories(p.parent_path(), ec);
            std::ofstream ofs(p);
            ofs << content;
        }

        MetaSearcher meta_searcher(meta_manager_->GetMetaIndexer(instance_id));
        auto loc =
            std::make_shared<CacheLocation>(DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                            1,
                                            std::vector<LocationSpec>{LocationSpec("TP0", src_uri.ToUriString())});
        if (create_time != 0) {
            loc->set_create_time(create_time);
        }
        if (checksum.has_value()) {
            EXPECT_TRUE(loc->set_location_spec_checksum("TP0", *checksum));
        }
        loc->set_cache_key_meta(key_meta);
        loc->set_allocation_session_id(session_id);
        std::vector<std::string> ids;
        EXPECT_EQ(ErrorCode::EC_OK, BatchAddLocationForTest(&meta_searcher, rc.get(), {block_key}, {loc}, ids));
        EXPECT_EQ(1u, ids.size());
        // BatchAddLocation 写入 CLS_WRITING，CAS 到 SERVING 模拟一个已就绪的源副本。
        std::vector<std::vector<MetaSearcher::LocationCASTask>> cas{
            {MetaSearcher::LocationCASTask{ids[0], CLS_WRITING, CLS_SERVING}}};
        std::vector<std::vector<ErrorCode>> cas_results;
        EXPECT_EQ(ErrorCode::EC_OK, meta_searcher.BatchCASLocationStatus(rc.get(), {block_key}, cas, cas_results));
        return ids[0];
    }

    // 绝大多数用例使用默认测试 instance，保留原 helper 以免测试调用面膨胀。
    std::string CreateSourceLocation(int64_t block_key,
                                     const std::string &hot_storage,
                                     bool write_file,
                                     const std::string &content,
                                     int64_t create_time = 0,
                                     std::optional<std::string> checksum = std::nullopt) {
        return CreateSourceLocationForInstance(
            kInstance, block_key, hot_storage, write_file, content, create_time, checksum);
    }

    // 副本复制用例专用：源与目标是同一个 storage，而 BatchSubmit 按 instance/spec/block 生成
    // dst key。若源 location 也用这个 key，DummyBackend::Create 会返回与源完全相同的 URI，
    // 失败回滚就会连带删掉源端（Create 忽略 key、每次分配全新目标空间的后端不存在该问题）。
    // 因此这里给源 location 换一个独立 key，让 src/dst URI 天然不同。
    std::string CreateReplicationSourceLocation(int64_t block_key,
                                                const std::string &storage,
                                                const std::string &tag,
                                                bool write_file) {
        auto rc = std::make_shared<RequestContext>("create_replication_source");
        const std::string key = "replication_src/" + tag + "/" + StringUtil::Uint64ToHex(block_key);
        auto results = data_storage_manager_->Create(rc.get(), storage, {key}, 4, nullptr);
        EXPECT_EQ(1u, results.size());
        EXPECT_EQ(ErrorCode::EC_OK, results[0].first);
        const DataStorageUri src_uri = results[0].second;
        if (write_file) {
            const std::filesystem::path path = src_uri.GetPath();
            std::error_code ec;
            std::filesystem::create_directories(path.parent_path(), ec);
            std::ofstream ofs(path);
            ofs << "data";
        }
        MetaSearcher meta_searcher(meta_manager_->GetMetaIndexer(kInstance));
        auto loc =
            std::make_shared<CacheLocation>(DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                            1,
                                            std::vector<LocationSpec>{LocationSpec("TP0", src_uri.ToUriString())});
        std::vector<std::string> ids;
        EXPECT_EQ(ErrorCode::EC_OK, BatchAddLocationForTest(&meta_searcher, rc.get(), {block_key}, {loc}, ids));
        EXPECT_EQ(1u, ids.size());
        std::vector<std::vector<ErrorCode>> cas_results;
        EXPECT_EQ(
            ErrorCode::EC_OK,
            meta_searcher.BatchCASLocationStatus(rc.get(),
                                                 {block_key},
                                                 {{MetaSearcher::LocationCASTask{ids[0], CLS_WRITING, CLS_SERVING}}},
                                                 cas_results));
        return ids.empty() ? std::string() : ids[0];
    }

    // 多 spec 的排空源：TP0..TP{spec_count-1}，每个 spec 一份真实 dummy 数据。
    // 用于「只搬走其中一部分 spec」的收窄用例。
    std::string CreateMultiSpecReplicationSource(int64_t block_key,
                                                 const std::string &storage,
                                                 size_t spec_count,
                                                 const std::string &tag) {
        auto rc = std::make_shared<RequestContext>("create_multi_spec_replication_source");
        std::vector<std::string> keys;
        keys.reserve(spec_count);
        for (size_t i = 0; i < spec_count; ++i) {
            keys.push_back("replication_src/" + tag + "/" + StringUtil::Uint64ToHex(block_key) + "/" +
                           std::to_string(i));
        }
        auto results = data_storage_manager_->Create(rc.get(), storage, keys, 4, nullptr);
        // 本函数有返回值，不能用 ASSERT_*（其失败分支是裸 return）。数量或状态不符时
        // 先记录失败并返回空串，避免随后索引 results[i] / ids[0] 越界掩盖原始错误。
        if (results.size() != spec_count) {
            ADD_FAILURE() << "Create returned " << results.size() << " results, expected " << spec_count;
            return {};
        }
        std::vector<LocationSpec> specs;
        specs.reserve(spec_count);
        for (size_t i = 0; i < spec_count; ++i) {
            if (results[i].first != ErrorCode::EC_OK) {
                ADD_FAILURE() << "Create failed at spec " << i << " ec " << static_cast<int>(results[i].first);
                return {};
            }
            const DataStorageUri uri = results[i].second;
            const std::filesystem::path path = uri.GetPath();
            std::error_code ec;
            std::filesystem::create_directories(path.parent_path(), ec);
            std::ofstream ofs(path);
            ofs << "data";
            specs.emplace_back("TP" + std::to_string(i), uri.ToUriString());
        }
        MetaSearcher meta_searcher(meta_manager_->GetMetaIndexer(kInstance));
        auto loc = std::make_shared<CacheLocation>(DataStorageType::DATA_STORAGE_TYPE_DUMMY, spec_count, specs);
        std::vector<std::string> ids;
        const ErrorCode add_ec = BatchAddLocationForTest(&meta_searcher, rc.get(), {block_key}, {loc}, ids);
        if (add_ec != ErrorCode::EC_OK || ids.size() != 1) {
            ADD_FAILURE() << "BatchAddLocation failed ec " << static_cast<int>(add_ec) << " ids " << ids.size();
            return {};
        }
        std::vector<std::vector<ErrorCode>> cas_results;
        EXPECT_EQ(
            ErrorCode::EC_OK,
            meta_searcher.BatchCASLocationStatus(rc.get(),
                                                 {block_key},
                                                 {{MetaSearcher::LocationCASTask{ids[0], CLS_WRITING, CLS_SERVING}}},
                                                 cas_results));
        return ids[0];
    }

    // 查询某 block_key 下某 location_id 的状态，不存在返回 CLS_NOT_FOUND。
    CacheLocationStatus GetLocationStatus(int64_t block_key, const std::string &location_id) {
        auto rc = std::make_shared<RequestContext>("get_status");
        MetaSearcher meta_searcher(meta_manager_->GetMetaIndexer(kInstance));
        std::vector<CacheLocationMap> maps;
        BlockMask empty_mask;
        meta_searcher.BatchGetLocation(rc.get(), {block_key}, empty_mask, maps);
        if (maps.empty()) {
            return CLS_NOT_FOUND;
        }
        auto it = maps[0].find(location_id);
        return (it == maps[0].end() || !it->second) ? CLS_NOT_FOUND : it->second->status();
    }

    CacheLocationConstPtr GetLocation(int64_t block_key, const std::string &location_id) {
        auto rc = std::make_shared<RequestContext>("get_location");
        MetaSearcher meta_searcher(meta_manager_->GetMetaIndexer(kInstance));
        std::vector<CacheLocationMap> maps;
        BlockMask empty_mask;
        meta_searcher.BatchGetLocation(rc.get(), {block_key}, empty_mask, maps);
        if (maps.empty()) {
            return nullptr;
        }
        auto it = maps[0].find(location_id);
        return (it == maps[0].end()) ? nullptr : it->second;
    }

    MigrationManager::MigrationRequest MakePreparedAllocationRequest(int64_t block_key,
                                                                     const std::vector<size_t> &sizes,
                                                                     const std::string &session = {}) {
        MigrationManager::MigrationRequest request;
        request.instance_id = kInstance;
        request.block_key = block_key;
        request.src_storage_name = "hot_01";
        request.dst_storage_name = "cold_01";
        for (size_t i = 0; i < sizes.size(); ++i) {
            const auto spec_name = "TP" + std::to_string(i);
            request.src_specs.emplace_back(spec_name,
                                           "dummy://hot_01/" + std::to_string(block_key) + "/" + spec_name +
                                               "?size=" + std::to_string(sizes[i]));
            request.src_specs.back().set_checksum("checksum-" + spec_name);
        }
        // Only metadata is needed. These tests stop at allocation and Copy submission.
        RequestContext rc("allocation_source");
        MetaSearcher searcher(meta_manager_->GetMetaIndexer(kInstance));
        auto source = std::make_shared<CacheLocation>(
            DataStorageType::DATA_STORAGE_TYPE_DUMMY, sizes.size(), request.src_specs);
        source->set_allocation_session_id(session);
        LocationIdVector ids;
        EXPECT_EQ(EC_OK, BatchAddLocationForTest(&searcher, &rc, {block_key}, {source}, ids));
        if (ids.size() != 1) {
            ADD_FAILURE() << "source metadata was not created";
            return request;
        }
        const MetaSearcher::LocationCASTask make_serving{ids.front(), CLS_WRITING, CLS_SERVING};
        std::vector<std::vector<ErrorCode>> cas_results;
        EXPECT_EQ(EC_OK, searcher.BatchCASLocationStatus(&rc, {block_key}, {{make_serving}}, cas_results));
        request.src_location_id = ids.front();
        if (const auto persisted = GetLocation(block_key, request.src_location_id)) {
            request.src_create_time = persisted->create_time();
            request.allocation_session_id = persisted->allocation_session_id();
        }
        return request;
    }

    MigrationManager::MigrationRequest MakeSizedAsyncMigrationRequest(int64_t block_key, uint64_t bytes) {
        MigrationManager::MigrationRequest request;
        request.instance_group_name = "byte-slot-group";
        request.instance_id = kInstance;
        request.block_key = block_key;
        request.src_storage_name = "hot_01";
        request.dst_storage_name = "cold_01";
        request.copy_execution_mode = MigrationCopyExecutionMode::ASYNC_REQUIRED;
        request.copy_max_inflight_bytes = 100 * 1024 * 1024;
        request.src_specs.emplace_back(
            "TP0", "dummy://hot_01/source_" + std::to_string(block_key) + "?size=" + std::to_string(bytes));

        // Real source metadata, without allocating large payloads.
        RequestContext rc("byte_slot_source");
        MetaSearcher searcher(meta_manager_->GetMetaIndexer(kInstance));
        auto source = std::make_shared<CacheLocation>(DataStorageType::DATA_STORAGE_TYPE_DUMMY, 1, request.src_specs);
        std::vector<std::string> ids;
        EXPECT_EQ(EC_OK, BatchAddLocationForTest(&searcher, &rc, {block_key}, {source}, ids));
        if (ids.size() != 1) {
            ADD_FAILURE() << "source metadata was not created";
            return request;
        }
        std::vector<std::vector<ErrorCode>> cas_results;
        EXPECT_EQ(
            EC_OK,
            searcher.BatchCASLocationStatus(
                &rc, {block_key}, {{MetaSearcher::LocationCASTask{ids[0], CLS_WRITING, CLS_SERVING}}}, cas_results));
        const auto persisted = GetLocation(block_key, ids[0]);
        EXPECT_NE(nullptr, persisted);
        if (persisted) {
            request.src_location_id = persisted->id();
            request.src_create_time = persisted->create_time();
        }
        return request;
    }

    size_t LocationCount(int64_t block_key) {
        auto rc = std::make_shared<RequestContext>("loc_count");
        MetaSearcher meta_searcher(meta_manager_->GetMetaIndexer(kInstance));
        std::vector<CacheLocationMap> maps;
        BlockMask empty_mask;
        meta_searcher.BatchGetLocation(rc.get(), {block_key}, empty_mask, maps);
        return maps.empty() ? 0 : maps[0].size();
    }

    std::string GetRawTieredWriteTarget(int64_t block_key) {
        std::shared_ptr<MetaIndexer> indexer = meta_manager_->GetMetaIndexer(kInstance);
        if (indexer == nullptr) {
            return {};
        }
        RequestContext rc("get_raw_tiered_write_target");
        PropertyMapVector props;
        indexer->GetProperties(&rc, {block_key}, {MigrationManager::PROPERTY_TIERED_WRITE_TARGET}, props);
        if (props.empty()) {
            return {};
        }
        auto iter = props[0].find(MigrationManager::PROPERTY_TIERED_WRITE_TARGET);
        return iter == props[0].end() ? std::string() : iter->second;
    }

    void SetRawMark(int64_t block_key, const std::string &target, std::optional<std::string> deadline) {
        std::shared_ptr<MetaIndexer> indexer = meta_manager_->GetMetaIndexer(kInstance);
        ASSERT_TRUE(indexer);
        auto modifier = [&target, &deadline](const LocationIdVector & /*existing*/,
                                             ErrorCode get_ec,
                                             size_t /*idx*/,
                                             PropertyMap &upsert_property_map,
                                             CacheLocationMap & /*out_new*/) -> ModifierResult {
            if (get_ec != EC_OK) {
                return {MA_FAIL, get_ec};
            }
            upsert_property_map[MigrationManager::PROPERTY_TIERED_WRITE_TARGET] = target;
            if (deadline.has_value()) {
                upsert_property_map[MigrationManager::PROPERTY_TIERED_WRITE_DEADLINE_MS] = *deadline;
            }
            return {MA_OK, EC_OK};
        };
        RequestContext rc("set_raw_tiered_write_mark");
        ASSERT_EQ(EC_OK, indexer->ReadModifyWriteBlock(&rc, {block_key}, modifier).ec);
    }

    void DeleteLocationMeta(int64_t block_key, const std::string &location_id) {
        auto rc = std::make_shared<RequestContext>("delete_location_meta");
        MetaSearcher meta_searcher(meta_manager_->GetMetaIndexer(kInstance));
        std::vector<std::vector<ErrorCode>> results;
        ASSERT_EQ(ErrorCode::EC_OK,
                  meta_searcher.BatchDeleteLocations(
                      rc.get(), {block_key}, {{location_id}}, results, {}, true, true, false, false));
    }

    template <typename Pred>
    bool WaitFor(Pred pred, int timeout_ms = 5000) {
        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (std::chrono::steady_clock::now() < deadline) {
            if (pred()) {
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return pred();
    }

    // 旧的无条件 ClearTieredWriteMark 已删除，测试用 helper 模拟：
    // 先查 mark 拿到 target+deadline，再做 match-clear。
    void ClearMarkForTest(MigrationManager &mgr, const std::string &instance_id, int64_t block_key) {
        std::vector<MigrationManager::MarkQueryResult> results;
        mgr.BatchGetTieredWriteTargets(instance_id, {block_key}, results);
        if (!results.empty() && results[0].HasValidMark()) {
            mgr.ClearTieredWriteMarkIfMatch(instance_id, block_key, results[0].target, results[0].deadline_ms);
        }
    }

    std::shared_ptr<RegistryManager> MakeTargetQuotaRegistry(const std::string &group_name,
                                                            const InstanceGroupQuota &quota) {
        auto registry = std::make_shared<RegistryManager>("", metrics_registry_);
        registry->data_storage_manager_ = data_storage_manager_;
        auto group = std::make_shared<InstanceGroup>();
        group->set_name(group_name);
        group->set_quota(quota);
        registry->instance_group_configs_[group_name] = group;
        auto info = std::make_shared<InstanceInfo>();
        info->set_instance_id(kInstance);
        info->set_instance_group_name(group_name);
        registry->instance_infos_[kInstance] = info;
        return registry;
    }

    void CheckParallelPreparedTargetQuota(bool fail_first_create) {
        ASSERT_TRUE(CreateMetaIndexer(kInstance));
        ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "target_quota_hot/"));
        ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "target_quota_cold_01/"));
        ASSERT_TRUE(CreateDummyStorage("cold_02", GetPrivateTestRuntimeDataPath() + "target_quota_cold_02/"));
        auto first_req = MakeSizedAsyncMigrationRequest(831, 4);
        auto second_req = MakeSizedAsyncMigrationRequest(832, 4);
        first_req.copy_execution_mode = MigrationCopyExecutionMode::SYNC;
        second_req.copy_execution_mode = MigrationCopyExecutionMode::SYNC;
        // Different targets share the group and the normalized type byte quotas.
        second_req.dst_storage_name = "cold_02";
        const auto &group_name = first_req.instance_group_name;
        auto registry = MakeTargetQuotaRegistry(group_name, InstanceGroupQuota(fail_first_create ? -1 : 12, {}));
        auto selector = std::make_shared<DataStorageSelector>(meta_manager_, registry);
        MigrationManager mgr(
            schedule_plan_executor_, meta_manager_, data_storage_manager_, nullptr, nullptr, registry, selector);
        mgr.DebugEnableCopySubmissionsForTest();
        const auto indexer = meta_manager_->GetMetaIndexer(kInstance);
        ASSERT_EQ(8u, indexer->GetStorageUsage());
        const MigrationManager::CopyConcurrencyLimit limit(group_name, 2);

        submission_concurrency_stub::Reset(true, fail_first_create);
        Stub stub;
        stub.set(ADDR(DataStorageManager, Create), submission_concurrency_stub::Create_stub);
        auto first = std::async(std::launch::async, [&]() {
            return mgr.BatchSubmit("target_quota_first", {first_req}, limit);
        });
        const bool first_entered = submission_concurrency_stub::WaitForFirstCreate();
        if (!first_entered) {
            submission_concurrency_stub::ReleaseFirstCreate();
            first.wait();
            FAIL() << "First batch did not reach Create";
        }
        if (fail_first_create) {
            // Add a type limit while the first batch is preparing under an unlimited quota.
            auto updated = std::make_shared<InstanceGroup>();
            updated->set_name(group_name);
            updated->set_quota(InstanceGroupQuota(-1, {{12, DataStorageType::DATA_STORAGE_TYPE_DUMMY}}));
            std::unique_lock lock(registry->mutex_);
            registry->instance_group_configs_[group_name] = std::move(updated);
        }
        auto second = std::async(std::launch::async, [&]() {
            return mgr.BatchSubmit("target_quota_second", {second_req}, limit);
        });
        const auto second_status = second.wait_for(std::chrono::seconds(5));
        const int create_calls_before_release = submission_concurrency_stub::CreateCallCount();
        EXPECT_EQ(8u, indexer->GetStorageUsage()); // No target location has been charged yet.
        submission_concurrency_stub::ReleaseFirstCreate();
        const auto first_results = first.get();
        const auto second_results = second.get();

        ASSERT_EQ(std::future_status::ready, second_status) << "Second admission waited for slow Create";
        EXPECT_EQ(1, create_calls_before_release);
        EXPECT_EQ((std::vector<ErrorCode>{EC_NOSPC}), second_results);
        EXPECT_EQ((std::vector<ErrorCode>{fail_first_create ? EC_ERROR : EC_OK}), first_results);
        if (fail_first_create) {
            EXPECT_EQ(8u, indexer->GetStorageUsage());
            EXPECT_FALSE(mgr.HasMigrationTask(kInstance, first_req.block_key));
            EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), mgr.BatchSubmit("target_quota_retry", {second_req}, limit));
            EXPECT_EQ(2, submission_concurrency_stub::CreateCallCount());
        } else {
            EXPECT_EQ((std::vector<ErrorCode>{EC_NOSPC}), mgr.BatchSubmit("target_quota_full", {second_req}, limit));
            EXPECT_EQ(EC_NOSPC, mgr.MarkForTieredWrite(kInstance, {second_req.block_key}, second_req.dst_storage_name));
            EXPECT_EQ(1, submission_concurrency_stub::CreateCallCount());
        }
        EXPECT_EQ(12u, indexer->GetStorageUsage());
    }

    void CheckDispatchByteAdmission(bool through_async_prepare) {
        ASSERT_TRUE(CreateMetaIndexer(kInstance));
        ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "dispatch_byte_hot/"));
        ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "dispatch_byte_cold/"));
        constexpr uint64_t kMiB = 1024 * 1024;
        struct Scenario {
            uint64_t existing_mib;
            uint64_t first_mib;
            uint64_t second_mib;
            bool both;
            bool first_admitted;
            bool existing_mark = false;
            bool mark_read_error = false;
        };
        const std::vector<Scenario> scenarios{
            {0, 128, 64, false, false},
            {40, 80, 32, false, false},
            {0, 32, 32, false, true},
            {0, 128, 64, true, false},
            {0, 32, 32, true, true},
            {0, 128, 64, true, false, true},
            {0, 128, 64, true, false, true, true},
        };
        int64_t base_key = 8900;
        for (const auto &scenario : scenarios) {
            SCOPED_TRACE(base_key);
            SCOPED_TRACE(through_async_prepare);
            const auto first = MakeSizedAsyncMigrationRequest(base_key + 1, scenario.first_mib * kMiB);
            const auto second = MakeSizedAsyncMigrationRequest(base_key + 2, scenario.second_mib * kMiB);
            const auto &accepted = scenario.first_admitted ? first : second;
            const auto &rejected = scenario.first_admitted ? second : first;
            const bool has_existing = scenario.existing_mib != 0;
            const size_t max_concurrency = has_existing ? 2 : 1;
            const MigrationManager::CopyConcurrencyLimit limit{"byte-slot-group", max_concurrency};

            auto strategy = std::make_shared<MigrationStrategy>();
            strategy->set_source_storage_name("hot_01");
            strategy->set_target_storage_name("cold_01");
            strategy->mutable_methods().mutable_copy().set_enabled(true);
            strategy->mutable_methods().mutable_mark().set_enabled(scenario.both);
            auto config = std::make_shared<CacheConfig>();
            config->set_migration_strategies({strategy});
            config->set_migration_async_copy_max_concurrency(max_concurrency);
            config->set_migration_copy_execution_mode(MigrationCopyExecutionMode::ASYNC_REQUIRED);
            config->set_migration_copy_max_inflight_bytes(100 * kMiB);
            auto group = std::make_shared<InstanceGroup>();
            group->set_name(limit.instance_group_name);
            group->set_cache_config(config);
            auto registry = std::make_shared<RegistryManager>("", metrics_registry_);
            registry->instance_group_configs_[limit.instance_group_name] = group;
            auto info = std::make_shared<InstanceInfo>();
            info->set_instance_id(kInstance);
            info->set_instance_group_name(limit.instance_group_name);
            registry->instance_infos_[kInstance] = info;

            preparing_reservation_stub::Reset();
            async_admission_stub::Reset();
            Stub stub;
            stub.set(ADDR(DataStorageManager, SupportsAsyncCopy), async_admission_stub::SupportsAsyncCopy_stub);
            stub.set(ADDR(DataStorageManager, Create), preparing_reservation_stub::Create_stub);
            stub.set(ADDR(SchedulePlanExecutor, SubmitAsyncCopy), async_admission_stub::SubmitAsyncCopy_stub);
            MigrationManager mgr(
                schedule_plan_executor_, meta_manager_, data_storage_manager_, nullptr, nullptr, registry);
            mgr.DebugEnableCopySubmissionsForTest();
            if (has_existing) {
                const auto existing = MakeSizedAsyncMigrationRequest(base_key, scenario.existing_mib * kMiB);
                ASSERT_EQ(std::vector<ErrorCode>({EC_OK}), mgr.BatchSubmit("existing", {existing}, limit));
            }
            if (scenario.existing_mark) {
                SetRawMark(
                    rejected.block_key, "existing_target", std::to_string(TimestampUtil::GetCurrentTimeMs() + 60000));
            }
            // Repeated inputs must not turn an accepted COPY into a MARK fallback.
            const std::vector<int64_t> batch{first.block_key, second.block_key, second.block_key, first.block_key};
            MigrationManager::DispatchBatchResult result;
            {
                Stub mark_stub;
                if (scenario.mark_read_error) {
                    mark_query_result_stub::Reset();
                    mark_query_result_stub::g_aggregate_ec = EC_ERROR;
                    mark_query_result_stub::g_per_key_ecs.assign(batch.size(), EC_ERROR);
                    mark_query_result_stub::g_properties.assign(batch.size(), {});
                    mark_stub.set(ADDR(MetaIndexer, GetProperties), mark_query_result_stub::GetProperties_stub);
                }
                if (through_async_prepare) {
                    MigrationManager::AsyncMigrationPrepareJob job;
                    job.trace_id = "prepare_byte_admission";
                    job.instance_group_name = limit.instance_group_name;
                    job.instance_id = kInstance;
                    job.source_storage_name = "hot_01";
                    job.target_storage_name = "cold_01";
                    job.block_keys = batch;
                    job.pending_location_ids_by_block.resize(batch.size());
                    bool dispatched = false;
                    job.on_dispatched = [&](const auto &dispatch) {
                        result = dispatch;
                        dispatched = true;
                    };
                    // Exercise Reclaimer's real fresh-read/config/remaining-slot
                    // entry, not only BatchSubmit with hand-assembled requests.
                    mgr.RunAsyncMigrationPrepare(std::move(job), mgr.copy_submission_generation_.load());
                    EXPECT_TRUE(dispatched);
                } else {
                    MigrationManager::DispatchBatchParams params;
                    params.do_copy = true;
                    params.do_mark = scenario.both;
                    params.dedup_marks = true;
                    params.max_copy_slots = 1;
                    params.copy_limit = limit;
                    params.copy_execution_mode = MigrationCopyExecutionMode::ASYNC_REQUIRED;
                    params.copy_max_inflight_bytes = 100 * kMiB;
                    RequestContext rc("dispatch_byte_locations");
                    MetaSearcher searcher(meta_manager_->GetMetaIndexer(kInstance));
                    std::vector<CacheLocationMap> maps;
                    BlockMask mask;
                    ASSERT_EQ(EC_OK, searcher.BatchGetLocation(&rc, batch, mask, maps));
                    result = mgr.DispatchMigrationBatch(
                        "dispatch_byte_admission", kInstance, "hot_01", "cold_01", batch, maps, params);
                }
            }
            EXPECT_EQ(1, result.copy_submitted);
            EXPECT_EQ(1, result.copy_failed);
            const bool expect_mark = scenario.both && !scenario.existing_mark && !scenario.mark_read_error;
            EXPECT_EQ(expect_mark ? 1 : 0, result.mark_submitted);
            EXPECT_TRUE(mgr.HasMigrationTask(kInstance, accepted.block_key));
            EXPECT_FALSE(mgr.HasMigrationTask(kInstance, rejected.block_key));
            EXPECT_EQ(max_concurrency, mgr.ActiveTaskCountForGroup(limit.instance_group_name));
            ASSERT_EQ(max_concurrency, async_admission_stub::g_submitted_blocks.size());
            EXPECT_EQ(accepted.block_key, async_admission_stub::g_submitted_blocks.back());
            EXPECT_EQ(max_concurrency, preparing_reservation_stub::g_create_calls);
            for (const auto count : preparing_reservation_stub::g_create_key_counts) {
                EXPECT_EQ(1u, count); // Rejected candidates allocate no destination.
            }
            const auto accepted_mib = scenario.first_admitted ? scenario.first_mib : scenario.second_mib;
            EXPECT_EQ((scenario.existing_mib + accepted_mib) * kMiB, mgr.GetStats().async_copy_inflight_bytes);
            EXPECT_EQ("", GetRawTieredWriteTarget(accepted.block_key));
            EXPECT_EQ(scenario.existing_mark ? "existing_target" : (expect_mark ? "cold_01" : ""),
                      GetRawTieredWriteTarget(rejected.block_key));
            base_key += 10;
        }
    }

    void
    CheckDefaultAsyncCopyAdmission(uint64_t bytes_per_copy, size_t expected_admitted, bool check_mode_switch = false) {
        ASSERT_TRUE(CreateMetaIndexer(kInstance));
        ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "default_limit_hot/"));
        ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "default_limit_cold/"));
        const std::string group_name = "default-limit-group";
        auto strategy = std::make_shared<MigrationStrategy>();
        strategy->set_source_storage_name("hot_01");
        strategy->set_target_storage_name("cold_01");
        strategy->set_retention(MigrationRetention::MIGRATION_RETENTION_KEEP_BOTH);
        strategy->mutable_methods().mutable_copy().set_enabled(true);
        auto config = std::make_shared<CacheConfig>();
        config->set_migration_strategies({strategy});
        config->set_migration_copy_execution_mode(MigrationCopyExecutionMode::ASYNC_REQUIRED);
        // Leave async concurrency and bytes unset: exercise the production
        // config -> prepare -> dispatch -> BatchSubmit path, including >uint32_t values.
        auto group = std::make_shared<InstanceGroup>();
        group->set_name(group_name);
        group->set_cache_config(config);
        auto registry = std::make_shared<RegistryManager>("", metrics_registry_);
        registry->instance_group_configs_[group_name] = group;
        auto info = std::make_shared<InstanceInfo>();
        info->set_instance_id(kInstance);
        info->set_instance_group_name(group_name);
        registry->instance_infos_[kInstance] = info;

        std::vector<int64_t> keys;
        for (size_t i = 0; i <= expected_admitted; ++i) {
            const auto request = MakeSizedAsyncMigrationRequest(10000 + i, bytes_per_copy);
            keys.push_back(request.block_key);
        }
        preparing_reservation_stub::Reset();
        async_admission_stub::Reset();
        Stub stub;
        stub.set(ADDR(DataStorageManager, SupportsAsyncCopy), async_admission_stub::SupportsAsyncCopy_stub);
        stub.set(ADDR(DataStorageManager, Create), preparing_reservation_stub::Create_stub);
        stub.set(ADDR(SchedulePlanExecutor, SubmitAsyncCopy), async_admission_stub::SubmitAsyncCopy_stub);
        stub.set(static_cast<preparing_reservation_stub::CopySubmitLocation>(ADDR(SchedulePlanExecutor, Submit)),
                 preparing_reservation_stub::CopySubmitPending_stub);
        MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_, nullptr, nullptr, registry);
        mgr.DebugEnableCopySubmissionsForTest();
        const auto dispatch = [&](const std::vector<int64_t> &batch) {
            MigrationManager::AsyncMigrationPrepareJob job;
            job.trace_id = "default_limit_prepare";
            job.instance_group_name = group_name;
            job.instance_id = kInstance;
            job.source_storage_name = "hot_01";
            job.target_storage_name = "cold_01";
            job.block_keys = batch;
            job.pending_location_ids_by_block.resize(batch.size());
            MigrationManager::DispatchBatchResult result;
            bool dispatched = false;
            job.on_dispatched = [&](const auto &value) {
                result = value;
                dispatched = true;
            };
            mgr.RunAsyncMigrationPrepare(std::move(job), mgr.copy_submission_generation_.load());
            EXPECT_TRUE(dispatched);
            return result;
        };

        const auto first = dispatch(keys);
        EXPECT_EQ(expected_admitted, first.copy_submitted);
        EXPECT_EQ(1, first.copy_failed);
        EXPECT_EQ(expected_admitted, mgr.ActiveTaskCountForGroup(group_name));
        EXPECT_EQ(expected_admitted, async_admission_stub::g_submitted_blocks.size());
        ASSERT_EQ(1u, preparing_reservation_stub::g_create_key_counts.size());
        EXPECT_EQ(expected_admitted, preparing_reservation_stub::g_create_key_counts.front());
        EXPECT_EQ(1u, LocationCount(keys.back())); // Rejected candidate has no target allocation/metadata.
        EXPECT_FALSE(mgr.HasMigrationTask(kInstance, keys.back()));
        EXPECT_EQ(expected_admitted * bytes_per_copy, mgr.GetStats().async_copy_inflight_bytes);

        const auto published_id = mgr.GetActiveTaskDstLocation(kInstance, keys.front());
        mgr.OnTaskSuccess(kInstance, keys.front());
        EXPECT_EQ(CLS_SERVING, GetLocationStatus(keys.front(), published_id));
        EXPECT_EQ(expected_admitted - 1, mgr.GetStats().async_copy_inflight_operations);
        EXPECT_EQ((expected_admitted - 1) * bytes_per_copy, mgr.GetStats().async_copy_inflight_bytes);

        // A repeated completion must not release another operation's credit.
        mgr.OnTaskSuccess(kInstance, keys.front());
        EXPECT_EQ(1u, mgr.GetStats().copy_completed);
        EXPECT_EQ((expected_admitted - 1) * bytes_per_copy, mgr.GetStats().async_copy_inflight_bytes);
        const auto refill = dispatch({keys.back()});
        EXPECT_EQ(1, refill.copy_submitted);
        EXPECT_EQ(0, refill.copy_failed);
        EXPECT_TRUE(mgr.HasMigrationTask(kInstance, keys.back()));
        EXPECT_EQ(expected_admitted, mgr.ActiveTaskCountForGroup(group_name));
        EXPECT_EQ(expected_admitted, mgr.GetStats().async_copy_inflight_operations);
        EXPECT_EQ(expected_admitted * bytes_per_copy, mgr.GetStats().async_copy_inflight_bytes);
        EXPECT_EQ(expected_admitted + 1, async_admission_stub::g_submitted_blocks.size());

        if (!check_mode_switch) {
            return;
        }
        const auto sync_key = keys.back() + 1;
        const auto async_key = sync_key + 1;
        const auto refill_key = async_key + 1;
        for (const auto key : {sync_key, async_key, refill_key}) {
            MakeSizedAsyncMigrationRequest(key, bytes_per_copy);
        }
        config->set_migration_copy_max_concurrency(2);
        config->set_migration_async_copy_max_concurrency(3);
        config->set_migration_copy_execution_mode(MigrationCopyExecutionMode::SYNC);
        EXPECT_EQ(0, dispatch({sync_key}).copy_submitted);
        EXPECT_EQ(expected_admitted, mgr.ActiveTaskCountForGroup(group_name));
        EXPECT_EQ(expected_admitted, mgr.GetStats().async_copy_inflight_operations);
        // Switching mode does not drain/cancel old work. Finish all but one
        // async task, then let a SYNC task consume the second shared slot.
        for (size_t i = 1; i < expected_admitted; ++i) {
            mgr.OnTaskSuccess(kInstance, keys[i]);
        }
        EXPECT_EQ(1u, mgr.ActiveTaskCountForGroup(group_name));
        EXPECT_EQ(1, dispatch({sync_key}).copy_submitted);
        EXPECT_EQ(2u, mgr.ActiveTaskCountForGroup(group_name));
        EXPECT_EQ(1u, mgr.GetStats().async_copy_inflight_operations);
        EXPECT_EQ(bytes_per_copy, mgr.GetStats().async_copy_inflight_bytes);
        EXPECT_EQ(1u, preparing_reservation_stub::g_pending_copy_promises.size());

        config->set_migration_copy_execution_mode(MigrationCopyExecutionMode::ASYNC_REQUIRED);
        const auto mixed = dispatch({async_key, refill_key});
        EXPECT_EQ(1, mixed.copy_submitted);
        EXPECT_EQ(1, mixed.copy_failed); // Existing SYNC task also consumes an async-mode slot.
        EXPECT_EQ(3u, mgr.ActiveTaskCountForGroup(group_name));
        EXPECT_EQ(2u, mgr.GetStats().async_copy_inflight_operations);
        EXPECT_EQ(2 * bytes_per_copy, mgr.GetStats().async_copy_inflight_bytes);
        EXPECT_EQ(1u, LocationCount(refill_key));

        config->set_migration_copy_execution_mode(MigrationCopyExecutionMode::SYNC);
        EXPECT_EQ(0, dispatch({refill_key}).copy_submitted);
        mgr.OnTaskSuccess(kInstance, keys.back());
        EXPECT_EQ(0, dispatch({refill_key}).copy_submitted); // Still exactly at the SYNC limit.
        mgr.OnTaskSuccess(kInstance, sync_key);
        EXPECT_EQ(1, dispatch({refill_key}).copy_submitted);
        EXPECT_EQ(2u, mgr.ActiveTaskCountForGroup(group_name));
        EXPECT_EQ(1u, mgr.GetStats().async_copy_inflight_operations);
        EXPECT_EQ(bytes_per_copy, mgr.GetStats().async_copy_inflight_bytes);
        EXPECT_EQ(2, config->migration_copy_max_concurrency());
        EXPECT_EQ(3, config->migration_async_copy_max_concurrency());
    }

    std::shared_ptr<MetaIndexerManager> meta_manager_;
    std::shared_ptr<DataStorageManager> data_storage_manager_;
    std::shared_ptr<MetricsRegistry> metrics_registry_;
    std::shared_ptr<SchedulePlanExecutor> schedule_plan_executor_;
    const std::string kInstance = "test_instance";
};

// ============ Mark 路径 ============

TEST_F(MigrationManagerTest, TestSelectExplicitMigrationKeysDeduplicatesInOrder) {
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    RequestContext rc("select_explicit_keys");

    auto [ec, keys] = mgr.SelectMigrationCandidateKeys(
        &rc, "select_explicit_keys", {11, 12, 11, 13, 12}, 0, /*meta_indexer*/ nullptr);

    ASSERT_EQ(ErrorCode::EC_OK, ec);
    ASSERT_EQ((std::vector<int64_t>{11, 12, 13}), keys);
}

TEST_F(MigrationManagerTest, TestBatchGetTieredWriteTargetsPreservesPartialResults) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    mark_query_result_stub::Reset();
    mark_query_result_stub::g_aggregate_ec = EC_PARTIAL_OK;
    mark_query_result_stub::g_per_key_ecs = {EC_OK, EC_ERROR, EC_OK};
    mark_query_result_stub::g_properties = {
        {{MigrationManager::PROPERTY_TIERED_WRITE_TARGET, "cold_01"},
         {MigrationManager::PROPERTY_TIERED_WRITE_DEADLINE_MS, "9999999999999"}},
        {},
        {},
    };
    Stub stub;
    stub.set(ADDR(MetaIndexer, GetProperties), mark_query_result_stub::GetProperties_stub);

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_, metrics_registry_);
    std::vector<MigrationManager::MarkQueryResult> results;
    ASSERT_EQ(EC_PARTIAL_OK, mgr.BatchGetTieredWriteTargets(kInstance, {1, 2, 3}, results));

    ASSERT_EQ(3u, results.size());
    ASSERT_EQ(MigrationManager::MarkQueryState::kValid, results[0].state);
    ASSERT_EQ(EC_OK, results[0].ec);
    ASSERT_EQ("cold_01", results[0].target);
    ASSERT_EQ(9999999999999LL, results[0].deadline_ms);
    ASSERT_EQ(MigrationManager::MarkQueryState::kReadError, results[1].state);
    ASSERT_EQ(EC_ERROR, results[1].ec);
    ASSERT_TRUE(results[1].target.empty());
    ASSERT_EQ(MigrationManager::MarkQueryState::kNoMark, results[2].state);
    ASSERT_EQ(EC_OK, results[2].ec);
    ASSERT_TRUE(results[2].target.empty());
    ASSERT_EQ(1u, metrics_registry_->GetCounter("migration.mark_query_errors_total").Get());
}

TEST_F(MigrationManagerTest, TestBatchGetTieredWriteTargetsReportsAllReadFailures) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    mark_query_result_stub::Reset();
    mark_query_result_stub::g_aggregate_ec = EC_ERROR;
    mark_query_result_stub::g_per_key_ecs = {EC_ERROR, EC_ERROR};
    mark_query_result_stub::g_properties = {{}, {}};
    Stub stub;
    stub.set(ADDR(MetaIndexer, GetProperties), mark_query_result_stub::GetProperties_stub);

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_, metrics_registry_);
    std::vector<MigrationManager::MarkQueryResult> results;
    ASSERT_EQ(EC_ERROR, mgr.BatchGetTieredWriteTargets(kInstance, {1, 2}, results));

    ASSERT_EQ(2u, results.size());
    for (const auto &result : results) {
        ASSERT_EQ(MigrationManager::MarkQueryState::kReadError, result.state);
        ASSERT_EQ(EC_ERROR, result.ec);
        ASSERT_TRUE(result.target.empty());
    }
    ASSERT_EQ(2u, metrics_registry_->GetCounter("migration.mark_query_errors_total").Get());
}

TEST_F(MigrationManagerTest, TestBatchGetTieredWriteTargetsDistinguishesBlockNotFound) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    mark_query_result_stub::Reset();
    // MetaIndexer 把 EC_NOENT 计入 aggregate partial；mark query 将其显式保留为状态，
    // 但不视为存储读取故障，因此对调用方返回 EC_OK。
    mark_query_result_stub::g_aggregate_ec = EC_PARTIAL_OK;
    mark_query_result_stub::g_per_key_ecs = {EC_NOENT, EC_OK};
    mark_query_result_stub::g_properties = {{}, {}};
    Stub stub;
    stub.set(ADDR(MetaIndexer, GetProperties), mark_query_result_stub::GetProperties_stub);

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_, metrics_registry_);
    std::vector<MigrationManager::MarkQueryResult> results;
    ASSERT_EQ(EC_OK, mgr.BatchGetTieredWriteTargets(kInstance, {1, 2}, results));

    ASSERT_EQ(2u, results.size());
    ASSERT_EQ(MigrationManager::MarkQueryState::kBlockNotFound, results[0].state);
    ASSERT_EQ(EC_NOENT, results[0].ec);
    ASSERT_EQ(MigrationManager::MarkQueryState::kNoMark, results[1].state);
    ASSERT_EQ(EC_OK, results[1].ec);
    ASSERT_EQ(0u, metrics_registry_->GetCounter("migration.mark_query_errors_total").Get());
}

TEST_F(MigrationManagerTest, TestBatchGetTieredWriteTargetsRejectsMisalignedOutput) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    mark_query_result_stub::Reset();
    mark_query_result_stub::g_aggregate_ec = EC_OK;
    mark_query_result_stub::g_per_key_ecs = {EC_OK, EC_OK};
    mark_query_result_stub::g_properties = {{{MigrationManager::PROPERTY_TIERED_WRITE_TARGET, "stale"}}};
    Stub stub;
    stub.set(ADDR(MetaIndexer, GetProperties), mark_query_result_stub::GetProperties_stub);

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_, metrics_registry_);
    MigrationManager::MarkQueryResult stale;
    stale.state = MigrationManager::MarkQueryState::kValid;
    stale.target = "must_be_cleared";
    std::vector<MigrationManager::MarkQueryResult> results(2, stale);
    ASSERT_EQ(EC_ERROR, mgr.BatchGetTieredWriteTargets(kInstance, {1, 2}, results));

    ASSERT_EQ(2u, results.size());
    for (const auto &result : results) {
        ASSERT_EQ(MigrationManager::MarkQueryState::kReadError, result.state);
        ASSERT_EQ(EC_ERROR, result.ec);
        ASSERT_TRUE(result.target.empty());
    }
    ASSERT_EQ(2u, metrics_registry_->GetCounter("migration.mark_query_errors_total").Get());
}

TEST_F(MigrationManagerTest, TestMalformedDeadlinesAreTreatedAsNoMarkAndCleared) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "malformed_mark_hot/"));
    const std::vector<std::optional<std::string>> malformed_deadlines = {
        std::nullopt,
        std::string(),
        "not-a-number",
        "0",
        "-1",
        "99999999999999999999",
        "-99999999999999999999",
    };
    std::vector<int64_t> block_keys;
    for (size_t i = 0; i < malformed_deadlines.size(); ++i) {
        const int64_t block_key = static_cast<int64_t>(100 + i);
        CreateSourceLocation(block_key, "hot_01", false, "x");
        SetRawMark(block_key, "cold_01", malformed_deadlines[i]);
        block_keys.push_back(block_key);
    }

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    std::vector<MigrationManager::MarkQueryResult> results;
    ASSERT_EQ(EC_OK, mgr.BatchGetTieredWriteTargets(kInstance, block_keys, results));

    ASSERT_EQ(block_keys.size(), results.size());
    for (size_t i = 0; i < block_keys.size(); ++i) {
        EXPECT_EQ(MigrationManager::MarkQueryState::kNoMark, results[i].state);
        EXPECT_EQ(EC_OK, results[i].ec);
        EXPECT_TRUE(results[i].target.empty());
        EXPECT_EQ(0, results[i].deadline_ms);
        EXPECT_TRUE(GetRawTieredWriteTarget(block_keys[i]).empty());
    }
}

TEST_F(MigrationManagerTest, TestMalformedCleanupDoesNotClearValidRefresh) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "malformed_refresh_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "malformed_refresh_cold/"));
    CreateSourceLocation(200, "hot_01", false, "x");
    SetRawMark(200, "cold_01", std::string("invalid"));

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    ASSERT_FALSE(mgr.ClearTieredWriteMarkIfMatch(kInstance, 200, "cold_01", 0));
    ASSERT_EQ("cold_01", GetRawTieredWriteTarget(200));
    // 模拟查询已拿到 malformed target 后，另一线程把它刷新成同 target 的合法 Mark。
    ASSERT_EQ(EC_OK, mgr.MarkForTieredWrite(kInstance, {200}, "cold_01", 10000));
    ASSERT_FALSE(mgr.ClearTieredWriteMarkIfMatchInternal(kInstance, 200, "cold_01", 0));

    std::vector<MigrationManager::MarkQueryResult> results;
    ASSERT_EQ(EC_OK, mgr.BatchGetTieredWriteTargets(kInstance, {200}, results));
    ASSERT_EQ(1u, results.size());
    ASSERT_TRUE(results[0].HasValidMark());
    ASSERT_EQ("cold_01", results[0].target);
    ASSERT_GT(results[0].deadline_ms, 0);
}

TEST_F(MigrationManagerTest, TestMarkForTieredWriteRejectsDeadlineOverflow) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "mark_overflow_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "mark_overflow_cold/"));
    CreateSourceLocation(201, "hot_01", false, "x");

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    ASSERT_EQ(EC_BADARGS, mgr.MarkForTieredWrite(kInstance, {201}, "cold_01", std::numeric_limits<int64_t>::max()));
    ASSERT_TRUE(GetRawTieredWriteTarget(201).empty());
    ASSERT_EQ(0u, mgr.GetStats().marks_added);
}

TEST_F(MigrationManagerTest, TestMarkLifecycle) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "ml_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "ml_cold/"));
    // 持久化方案：打标前 block 必须已存在（有 location），否则 MA_SKIP 不打标。
    CreateSourceLocation(1, "hot_01", false, "a");
    CreateSourceLocation(2, "hot_01", false, "b");
    CreateSourceLocation(3, "hot_01", false, "c");

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);

    ASSERT_FALSE(mgr.IsMarkedForTieredWrite(kInstance, 1));

    ASSERT_EQ(ErrorCode::EC_OK, mgr.MarkForTieredWrite(kInstance, {1, 2, 3}, "cold_01"));
    ASSERT_TRUE(mgr.IsMarkedForTieredWrite(kInstance, 1));
    ASSERT_TRUE(mgr.IsMarkedForTieredWrite(kInstance, 2));
    ASSERT_EQ("cold_01", mgr.GetTieredWriteTarget(kInstance, 2));
    ASSERT_EQ("cold_01", mgr.GetTieredWriteTarget(kInstance, 3));

    // property-only RMW 合并语义回归：打标只写属性，不破坏已有 location。
    ASSERT_EQ(1u, LocationCount(1));
    ASSERT_EQ(1u, LocationCount(2));
    ASSERT_EQ(1u, LocationCount(3));

    ClearMarkForTest(mgr, kInstance, 2);
    ASSERT_FALSE(mgr.IsMarkedForTieredWrite(kInstance, 2));
    ASSERT_TRUE(mgr.IsMarkedForTieredWrite(kInstance, 1));
    ASSERT_EQ("", mgr.GetTieredWriteTarget(kInstance, 2));
    ASSERT_EQ(1u, LocationCount(2)); // 清标同样不破坏 location

    auto stats = mgr.GetStats();
    ASSERT_EQ(3u, stats.marks_added);
    ASSERT_EQ(1u, stats.marks_cleared);
    ASSERT_EQ(2u, stats.active_marks); // best-effort = added - cleared
}

// match-clear 不会清掉同 block 上后来打的新 mark（不同 target 或 deadline）。
TEST_F(MigrationManagerTest, TestClearMarkDoesNotClobberNewerMark) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "clobber_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "clobber_cold_01/"));
    ASSERT_TRUE(CreateDummyStorage("cold_02", GetPrivateTestRuntimeDataPath() + "clobber_cold_02/"));
    CreateSourceLocation(1, "hot_01", false, "x");

    auto event_publisher = std::make_shared<CaptureEventPublisher>();
    auto event_manager = std::make_shared<EventManager>();
    ASSERT_TRUE(event_manager->Init());
    ASSERT_TRUE(event_manager->RegisterPublisher("capture", event_publisher));
    MigrationManager mgr(
        schedule_plan_executor_, meta_manager_, data_storage_manager_, metrics_registry_, event_manager);
    mgr.Start();

    // 打 mark A: target=cold_01
    ASSERT_EQ(ErrorCode::EC_OK, mgr.MarkForTieredWrite(kInstance, {1}, "cold_01"));
    ASSERT_TRUE(mgr.IsMarkedForTieredWrite(kInstance, 1));
    // 快照 mark A 的 target+deadline（模拟 Copy 提交时的快照）
    std::vector<MigrationManager::MarkQueryResult> snap;
    mgr.BatchGetTieredWriteTargets(kInstance, {1}, snap);
    ASSERT_EQ("cold_01", snap[0].target);
    const auto old_deadline = snap[0].deadline_ms;
    ASSERT_GT(old_deadline, 0);

    // 覆盖：打 mark B: target=cold_02（模拟新一轮迁移打了不同目标的 mark）
    ASSERT_EQ(ErrorCode::EC_OK, mgr.MarkForTieredWrite(kInstance, {1}, "cold_02"));
    ASSERT_EQ("cold_02", mgr.GetTieredWriteTarget(kInstance, 1));

    // 用 mark A 的快照做 match-clear → 不应匹配（当前 mark 是 B）
    ASSERT_FALSE(mgr.ClearTieredWriteMarkIfMatch(kInstance, 1, "cold_01", old_deadline));
    // mark B 应该存活
    ASSERT_TRUE(mgr.IsMarkedForTieredWrite(kInstance, 1));
    ASSERT_EQ("cold_02", mgr.GetTieredWriteTarget(kInstance, 1));

    mgr.Stop();
}

// 部分 key 因 block 不存在被 MA_SKIP 时，marks_added / expiry / event 只计实际成功数，
// 不按 request 全量计——否则 active_marks(added-cleared) 会单调膨胀。
TEST_F(MigrationManagerTest, TestMarkStatsOnlyCountActualSuccess) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "mark_stats_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "mark_stats_cold/"));
    // 只创建 key 1 和 3 的 block；key 2 不存在 → MA_SKIP
    CreateSourceLocation(1, "hot_01", false, "a");
    CreateSourceLocation(3, "hot_01", false, "c");

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    ASSERT_EQ(ErrorCode::EC_OK, mgr.MarkForTieredWrite(kInstance, {1, 2, 3}, "cold_01"));

    // key 1, 3 成功打标；key 2 被 MA_SKIP
    ASSERT_TRUE(mgr.IsMarkedForTieredWrite(kInstance, 1));
    ASSERT_FALSE(mgr.IsMarkedForTieredWrite(kInstance, 2)); // 不存在，未打标
    ASSERT_TRUE(mgr.IsMarkedForTieredWrite(kInstance, 3));

    auto stats = mgr.GetStats();
    ASSERT_EQ(2u, stats.marks_added); // actual=2, not request=3
    ASSERT_EQ(0u, stats.marks_cleared);
    ASSERT_EQ(2u, stats.active_marks); // 2-0=2, 不会有幽灵 +1

    // 清掉全部两个成功的 mark → active 归零
    ClearMarkForTest(mgr, kInstance, 1);
    ClearMarkForTest(mgr, kInstance, 3);
    stats = mgr.GetStats();
    ASSERT_EQ(2u, stats.marks_added);
    ASSERT_EQ(2u, stats.marks_cleared);
    ASSERT_EQ(0u, stats.active_marks); // 完全收敛，无漂移
}

// 打标到未注册的 target storage 应失败（EC_NOENT）且不写入任何 mark，
// 避免产生"永不被满足、只能等超时"的孤儿标记。覆盖 reclaimer 打标路径。
TEST_F(MigrationManagerTest, TestMarkForTieredWriteRejectsUnregisteredTarget) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "mark_badtarget_hot/"));
    CreateSourceLocation(1, "hot_01", false, "a");

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    ASSERT_EQ(ErrorCode::EC_NOENT, mgr.MarkForTieredWrite(kInstance, {1}, "unregistered_cold"));
    ASSERT_FALSE(mgr.IsMarkedForTieredWrite(kInstance, 1));
    ASSERT_EQ("", mgr.GetTieredWriteTarget(kInstance, 1));

    auto stats = mgr.GetStats();
    ASSERT_EQ(0u, stats.marks_added);
}

TEST_F(MigrationManagerTest, TestMarkConsumedEventIncludesTargetStorage) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "mark_event_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "mark_event_cold/"));
    CreateSourceLocation(4, "hot_01", false, "d");

    auto event_manager = std::make_shared<EventManager>();
    ASSERT_TRUE(event_manager->Init());
    auto publisher = std::make_shared<CaptureEventPublisher>();
    ASSERT_TRUE(event_manager->RegisterPublisher("capture", publisher));
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_, nullptr, event_manager);

    ASSERT_EQ(ErrorCode::EC_OK, mgr.MarkForTieredWrite(kInstance, {4}, "cold_01"));
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    ClearMarkForTest(mgr, kInstance, 4);

    bool found = false;
    for (const auto &event : publisher->events) {
        if (!event || event->event_type() != "MigrationMarkConsumed") {
            continue;
        }
        found = true;
        rapidjson::Document doc;
        doc.Parse(event->ToJsonString().c_str());
        ASSERT_FALSE(doc.HasParseError());
        ASSERT_TRUE(doc.HasMember("dst_storage"));
        ASSERT_TRUE(doc["dst_storage"].IsString());
        ASSERT_STREQ("cold_01", doc["dst_storage"].GetString());
    }
    ASSERT_TRUE(found);
}

TEST_F(MigrationManagerTest, TestMarkExpiresLazilyOnLookup) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "mark_lazy_expire_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "mark_lazy_expire_cold/"));
    CreateSourceLocation(5, "hot_01", false, "e");

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    ASSERT_EQ(ErrorCode::EC_OK, mgr.MarkForTieredWrite(kInstance, {5}, "cold_01", /*timeout_ms*/ 50));
    ASSERT_TRUE(mgr.IsMarkedForTieredWrite(kInstance, 5));
    std::this_thread::sleep_for(std::chrono::milliseconds(80));

    ASSERT_FALSE(mgr.IsMarkedForTieredWrite(kInstance, 5));
    ASSERT_EQ("", GetRawTieredWriteTarget(5));
}

TEST_F(MigrationManagerTest, TestMarkExpiresByBackgroundCleanup) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "mark_bg_expire_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "mark_bg_expire_cold/"));
    CreateSourceLocation(6, "hot_01", false, "f");
    CreateSourceLocation(60, "hot_01", false, "later");

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_, metrics_registry_);
    ASSERT_EQ(EC_OK, mgr.MarkForTieredWrite(kInstance, {60}, "cold_01", 60000));
    mgr.Start();
    ASSERT_EQ(EC_OK, mgr.MarkForTieredWrite(kInstance, {6}, "cold_01", 10));
    ASSERT_TRUE(WaitFor([&]() { return GetRawTieredWriteTarget(6).empty(); }));
    mgr.Stop();
    EXPECT_EQ("cold_01", GetRawTieredWriteTarget(60));
    EXPECT_EQ(1u, mgr.GetStats().marks_cleared);
    EXPECT_EQ(1u, metrics_registry_->GetCounter("migration.marks_expired_total").Get());
    EXPECT_EQ(0u, metrics_registry_->GetCounter("migration.marks_consumed_total").Get());
}

TEST_F(MigrationManagerTest, TestExpiredCleanupDoesNotClearRefreshedMark) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "mark_refresh_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "mark_refresh_cold/"));
    CreateSourceLocation(7, "hot_01", false, "g");

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.Start();
    ASSERT_EQ(ErrorCode::EC_OK, mgr.MarkForTieredWrite(kInstance, {7}, "cold_01", /*timeout_ms*/ 1));
    ASSERT_EQ(ErrorCode::EC_OK, mgr.MarkForTieredWrite(kInstance, {7}, "cold_01", /*timeout_ms*/ 10000));
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    ASSERT_TRUE(mgr.IsMarkedForTieredWrite(kInstance, 7));
    ASSERT_EQ("cold_01", mgr.GetTieredWriteTarget(kInstance, 7));
    mgr.Stop();
}

// ============ Submit 参数校验 ============

TEST_F(MigrationManagerTest, TestSubmitNonExistInstance) {
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    MigrationManager::MigrationRequest req;
    req.instance_id = "no_such_instance";
    req.block_key = 1;
    req.src_location_id = "loc";
    req.src_storage_name = "hot_01";
    req.dst_storage_name = "cold_01";
    ASSERT_EQ(ErrorCode::EC_INSTANCE_NOT_EXIST, mgr.Submit("t", req));
    ASSERT_FALSE(mgr.HasMigrationTask(req.instance_id, req.block_key));
    ASSERT_EQ(0u, mgr.ActiveTaskCount());
}

TEST_F(MigrationManagerTest, TestSubmitBadArgs) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    MigrationManager::MigrationRequest req;
    req.instance_id = kInstance;
    req.block_key = 1;
    // 缺 src_location_id / storages
    ASSERT_EQ(ErrorCode::EC_BADARGS, mgr.Submit("t", req));
    ASSERT_FALSE(mgr.HasMigrationTask(req.instance_id, req.block_key));
    ASSERT_EQ(0u, mgr.ActiveTaskCount());
}

TEST_F(MigrationManagerTest, TestAsyncSubmitRequiresPreparedSourceGroupAndByteLimit) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    const auto valid = MakeSizedAsyncMigrationRequest(30, 7);
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    // No registered storage is needed: missing async inputs are rejected before
    // target lookup, reservation, allocation or metadata mutation.
    for (int missing = 0; missing < 3; ++missing) {
        SCOPED_TRACE(missing);
        auto request = valid;
        if (missing == 0) {
            request.src_specs.clear();
        } else if (missing == 1) {
            request.instance_group_name.clear();
        } else {
            request.copy_max_inflight_bytes = 0;
        }
        EXPECT_EQ(EC_BADARGS, mgr.Submit("missing_async_input", request));
        EXPECT_EQ(std::vector<ErrorCode>{EC_BADARGS}, mgr.BatchSubmit("missing_batch_async_input", {request}));
        EXPECT_EQ(0u, mgr.ActiveTaskCount());
        EXPECT_EQ(0u, mgr.GetStats().async_copy_inflight_operations);
        EXPECT_EQ(0u, mgr.GetStats().copy_submitted);
        EXPECT_EQ(0u, mgr.GetStats().copy_completed);
        EXPECT_EQ(0u, mgr.GetStats().copy_failed);
        EXPECT_EQ(1u, LocationCount(valid.block_key));
    }
}

TEST_F(MigrationManagerTest, TestAsyncRejectedSubmissionCleansUpWithoutTerminalAccounting) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "rejected_async_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "rejected_async_cold/"));
    Stub stub;
    stub.set(ADDR(DataStorageManager, SupportsAsyncCopy), async_admission_stub::SupportsAsyncCopy_stub);
    stub.set(ADDR(DataStorageManager, CopyAsync), async_submission_accounting_stub::CopyAsync);
    for (int rejection = 0; rejection < 3; ++rejection) {
        SCOPED_TRACE(rejection);
        auto event_manager = std::make_shared<EventManager>();
        ASSERT_TRUE(event_manager->Init());
        auto publisher = std::make_shared<CaptureEventPublisher>();
        ASSERT_TRUE(event_manager->RegisterPublisher("capture", publisher));
        auto metrics = std::make_shared<MetricsRegistry>();
        MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_, metrics, event_manager);
        mgr.DebugEnableCopySubmissionsForTest();
        auto request = MakeSizedAsyncMigrationRequest(31 + rejection, 7);
        request.copy_max_inflight_bytes = 7;
        async_submission_accounting_stub::manager = &mgr;
        async_submission_accounting_stub::instance = request.instance_id;
        async_submission_accounting_stub::block_key = request.block_key;
        async_submission_accounting_stub::cancel_on_submit = rejection == 1;
        async_submission_accounting_stub::acceptance_unknown = rejection == 2;
        async_submission_accounting_stub::accepted = false;
        async_submission_accounting_stub::calls = 0;
        EXPECT_EQ(EC_OUT_OF_LIMIT, mgr.Submit("local_rejection", request));
        EXPECT_EQ(1u, async_submission_accounting_stub::calls);
        EXPECT_EQ(0u, mgr.ActiveTaskCount());
        EXPECT_EQ(0u, mgr.GetStats().async_copy_inflight_operations);
        EXPECT_EQ(0u, mgr.GetStats().async_copy_inflight_bytes);
        EXPECT_EQ(0u, mgr.GetStats().copy_submitted);
        EXPECT_EQ(0u, mgr.GetStats().copy_completed);
        EXPECT_EQ(0u, mgr.GetStats().copy_failed);
        EXPECT_EQ(0u, mgr.GetStats().copy_cancelled);
        EXPECT_EQ(0u, metrics->GetCounter("migration.tasks_submitted_total").Get());
        for (const auto &status : {"success", "failed", "cancelled"}) {
            EXPECT_EQ(0u, metrics->GetCounter("migration.tasks_completed_total", {{"status", status}}).Get());
        }
        EXPECT_TRUE(publisher->events.empty());
        ASSERT_TRUE(WaitFor([&]() { return LocationCount(request.block_key) == 1; }));
        EXPECT_EQ(CLS_SERVING, GetLocationStatus(request.block_key, request.src_location_id));

        // The rejection returned the full byte credit and duplicate reservation:
        // the same request can be accepted next, with one submitted/failed pair.
        async_submission_accounting_stub::cancel_on_submit = false;
        async_submission_accounting_stub::acceptance_unknown = false;
        async_submission_accounting_stub::accepted = true;
        ASSERT_EQ(EC_OK, mgr.Submit("accepted_after_rejection", request));
        mgr.OnTaskFailed(request.instance_id, request.block_key, EC_ERROR);
        mgr.OnTaskFailed(request.instance_id, request.block_key, EC_ERROR);
        EXPECT_EQ(1u, mgr.GetStats().copy_submitted);
        EXPECT_EQ(1u, mgr.GetStats().copy_failed);
        EXPECT_EQ(0u, mgr.GetStats().async_copy_inflight_bytes);
        ASSERT_EQ(2u, publisher->events.size());
        EXPECT_EQ("MigrationSubmitted", publisher->events[0]->event_type());
        EXPECT_EQ("MigrationCompleted", publisher->events[1]->event_type());
        EXPECT_EQ(1u, metrics->GetCounter("migration.tasks_submitted_total").Get());
        EXPECT_EQ(1u, metrics->GetCounter("migration.tasks_completed_total", {{"status", "failed"}}).Get());
        ASSERT_TRUE(WaitFor([&]() { return LocationCount(request.block_key) == 1; }));
    }
}

TEST_F(MigrationManagerTest, TestNativeCopyCompletionWakesMonitorWithoutWaitingForEarlierCopy) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "ready_async_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "ready_async_cold/"));
    auto event_manager = std::make_shared<EventManager>();
    ASSERT_TRUE(event_manager->Init());
    auto publisher = std::make_shared<CaptureEventPublisher>();
    ASSERT_TRUE(event_manager->RegisterPublisher("capture", publisher));
    Stub stub;
    stub.set(ADDR(DataStorageManager, SupportsAsyncCopy), async_admission_stub::SupportsAsyncCopy_stub);
    stub.set(ADDR(DataStorageManager, CopyAsync), async_submission_accounting_stub::CopyAsync);
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_, nullptr, event_manager);
    mgr.Start();

    const auto first = MakeSizedAsyncMigrationRequest(37, 7);
    const auto second = MakeSizedAsyncMigrationRequest(38, 7);
    AsyncCopyCompletion complete_first;
    using namespace async_submission_accounting_stub;
    manager = &mgr;
    instance = kInstance;
    block_key = first.block_key;
    cancel_on_submit = false;
    acceptance_unknown = false;
    accepted = true;
    defer_completion = &complete_first;
    const auto first_ec = mgr.Submit("deferred", first);
    defer_completion = nullptr;
    ASSERT_EQ(EC_OK, first_ec);
    ASSERT_TRUE(complete_first);
    EXPECT_EQ(0u, mgr.GetStats().copy_failed);

    block_key = second.block_key;
    expected_active = 2;
    const auto second_ec = mgr.Submit("inline", second);
    expected_active = 1;
    ASSERT_EQ(EC_OK, second_ec);
    ASSERT_TRUE(WaitFor([&]() { return mgr.GetStats().copy_failed == 1; }));
    EXPECT_TRUE(mgr.HasMigrationTask(kInstance, first.block_key));
    EXPECT_FALSE(mgr.HasMigrationTask(kInstance, second.block_key));
    EXPECT_EQ(7u, mgr.GetStats().async_copy_inflight_bytes);

    // The only work left is pending completion. No new submission wakes the monitor.
    AsyncCopyBatchResult failure;
    failure.status = EC_ERROR;
    complete_first(std::move(failure));
    ASSERT_TRUE(WaitFor([&]() { return mgr.GetStats().copy_failed == 2; }));
    mgr.Stop();
    EXPECT_EQ(0u, mgr.GetStats().async_copy_inflight_bytes);
    ASSERT_EQ(4u, publisher->events.size());
    EXPECT_EQ("MigrationSubmitted", publisher->events[0]->event_type());
    EXPECT_EQ("MigrationSubmitted", publisher->events[1]->event_type());
    EXPECT_EQ("MigrationCompleted", publisher->events[2]->event_type());
    EXPECT_EQ("MigrationCompleted", publisher->events[3]->event_type());
}

TEST_F(MigrationManagerTest, TestAsyncAcceptedMissingFutureAccounting) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "async_accounting_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "async_accounting_cold/"));
    auto event_manager = std::make_shared<EventManager>();
    ASSERT_TRUE(event_manager->Init());
    auto publisher = std::make_shared<CaptureEventPublisher>();
    ASSERT_TRUE(event_manager->RegisterPublisher("capture", publisher));
    MigrationManager mgr(
        schedule_plan_executor_, meta_manager_, data_storage_manager_, metrics_registry_, event_manager);
    mgr.DebugEnableCopySubmissionsForTest();
    auto request = MakeSizedAsyncMigrationRequest(36, 7);
    Stub stub;
    stub.set(ADDR(DataStorageManager, SupportsAsyncCopy), async_admission_stub::SupportsAsyncCopy_stub);
    stub.set(ADDR(SchedulePlanExecutor, SubmitAsyncCopy), async_submission_accounting_stub::AcceptedWithoutFuture);
    EXPECT_EQ(EC_ERROR, mgr.Submit("handoff_boundary", request));
    EXPECT_EQ(1u, mgr.GetStats().copy_submitted);
    EXPECT_EQ(1u, mgr.GetStats().copy_failed);
    EXPECT_EQ(1u, mgr.GetStats().async_copy_unknown);
    EXPECT_EQ(0u, mgr.GetStats().copy_cancelled);
    EXPECT_EQ(0u, mgr.ActiveTaskCount());
    EXPECT_EQ(0u, mgr.GetStats().async_copy_inflight_bytes);
    ASSERT_EQ(2u, publisher->events.size());
    EXPECT_EQ("MigrationSubmitted", publisher->events[0]->event_type());
    EXPECT_EQ("MigrationCompleted", publisher->events[1]->event_type());
    ASSERT_TRUE(WaitFor([&]() { return LocationCount(request.block_key) == 1; }));
    EXPECT_EQ(CLS_SERVING, GetLocationStatus(request.block_key, request.src_location_id));
}

TEST_F(MigrationManagerTest, TestDestinationLocationSpecsPreserveNameIdsAndCharge) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "spec_move_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "spec_move_cold/"));

    std::vector<uint32_t> spec_names;
    for (size_t i = 0; i < 3; ++i) {
        spec_names.push_back(SpecNameTable::Default().Intern("TP" + std::to_string(i)));
    }
    auto make_request = [this, &spec_names](int64_t block_key) {
        MigrationManager::MigrationRequest request;
        request.instance_id = kInstance;
        request.block_key = block_key;
        request.src_location_id = "source_location";
        request.src_storage_name = "hot_01";
        request.dst_storage_name = "cold_01";
        request.src_specs.reserve(3);
        for (size_t i = 0; i < 3; ++i) {
            request.src_specs.emplace_back(spec_names[i], "dummy://hot_01/source_" + std::to_string(i) + "?size=1");
        }
        return request;
    };

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    destination_specs_capture_stub::Reset();
    Stub stub;
    stub.set(ADDR(MetaSearcher, BatchAddLocation), destination_specs_capture_stub::BatchAddLocation_stub);

    ASSERT_EQ(EC_OK, mgr.Submit("single", make_request(10)));
    const auto batch_results = mgr.BatchSubmit("batch", {make_request(11)});
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), batch_results);

    ASSERT_EQ(2u, destination_specs_capture_stub::g_name_ids.size());
    for (const std::vector<uint32_t> &names : destination_specs_capture_stub::g_name_ids) {
        EXPECT_EQ(spec_names, names);
    }
}

TEST_F(MigrationManagerTest, TestSubmitSourceNotFound) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "snf_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "snf_cold/"));
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    MigrationManager::MigrationRequest req;
    req.instance_id = kInstance;
    req.block_key = 999;
    req.src_location_id = "not_exist";
    req.src_storage_name = "hot_01";
    req.dst_storage_name = "cold_01";
    ASSERT_EQ(ErrorCode::EC_NOENT, mgr.Submit("t", req));
    ASSERT_FALSE(mgr.HasMigrationTask(req.instance_id, req.block_key));
    ASSERT_EQ(0u, mgr.ActiveTaskCount());
}

TEST_F(MigrationManagerTest, TestSubmitRejectedBeforeStart) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "before_start_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "before_start_cold/"));

    const int64_t block_key = 99;
    const std::string src_loc = CreateSourceLocation(block_key, "hot_01", true, "before-start-copy");
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);

    MigrationManager::MigrationRequest req;
    req.instance_id = kInstance;
    req.block_key = block_key;
    req.src_location_id = src_loc;
    req.src_storage_name = "hot_01";
    req.dst_storage_name = "cold_01";

    ASSERT_EQ(ErrorCode::EC_ERROR, mgr.Submit("before_start_submit", req));
    ASSERT_FALSE(mgr.HasMigrationTask(kInstance, block_key));
    ASSERT_EQ(0u, mgr.ActiveTaskCount());
    ASSERT_EQ(1u, LocationCount(block_key));
    ASSERT_EQ(CLS_SERVING, GetLocationStatus(block_key, src_loc));
}

// ============ 状态流转（手动驱动 OnTaskSuccess/OnTaskFailed） ============

TEST_F(MigrationManagerTest, TestSubmitThenSuccessDeleteSource) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "succ_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "succ_cold/"));

    int64_t block_key = 100;
    std::string src_loc = CreateSourceLocation(block_key, "hot_01", true, "kvcache-bytes");
    ASSERT_FALSE(src_loc.empty());
    ASSERT_EQ(1u, LocationCount(block_key)); // 仅源 location

    auto manager = std::make_shared<MigrationManager>(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    auto &mgr = *manager;
    mgr.DebugEnableCopySubmissionsForTest();
    ASSERT_EQ(ErrorCode::EC_OK, mgr.MarkForTieredWrite(kInstance, {block_key}, "cold_01"));
    ASSERT_TRUE(mgr.IsMarkedForTieredWrite(kInstance, block_key));

    MigrationManager::MigrationRequest req;
    req.instance_id = kInstance;
    req.block_key = block_key;
    req.src_location_id = src_loc;
    req.src_storage_name = "hot_01";
    req.dst_storage_name = "cold_01";
    req.retention = MigrationRetention::MIGRATION_RETENTION_DELETE_SOURCE;

    ASSERT_EQ(ErrorCode::EC_OK, mgr.Submit("t", req));

    // 提交后：活跃任务存在，目标 location 已建（CLS_WRITING）。
    ASSERT_TRUE(mgr.HasMigrationTask(kInstance, block_key));
    ASSERT_EQ(1u, mgr.ActiveTaskCount());
    std::string dst_loc = mgr.GetActiveTaskDstLocation(kInstance, block_key);
    ASSERT_FALSE(dst_loc.empty());
    ASSERT_EQ(2u, LocationCount(block_key)); // 源 + 目标
    ASSERT_EQ(CLS_WRITING, GetLocationStatus(block_key, dst_loc));
    ASSERT_EQ(CLS_SERVING, GetLocationStatus(block_key, src_loc));

    Stub cleanup_stub;
    AdmitMigrationCleanupInline(cleanup_stub, manager);
    mgr.OnTaskSuccess(kInstance, block_key);
    ASSERT_EQ(1u, cleanup_submission_stub::requests.size());

    // 目标提升为 SERVING，活跃任务清除。
    ASSERT_EQ(CLS_SERVING, GetLocationStatus(block_key, dst_loc));
    ASSERT_FALSE(mgr.HasMigrationTask(kInstance, block_key));
    ASSERT_EQ(0u, mgr.ActiveTaskCount());
    ASSERT_FALSE(mgr.IsMarkedForTieredWrite(kInstance, block_key));

    // delete_source：源端删除任务异步提交，等待源 location 消失。
    ASSERT_TRUE(WaitFor([&]() { return GetLocationStatus(block_key, src_loc) == CLS_NOT_FOUND; }));

    auto stats = mgr.GetStats();
    ASSERT_EQ(1u, stats.copy_submitted);
    ASSERT_EQ(1u, stats.copy_completed);
}

TEST_F(MigrationManagerTest, TestMigrationPreservesChecksumAndKeepsEmptyAbsent) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "checksum_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "checksum_cold/"));

    for (const auto &checksum : {std::string("crc64:0000deadbeef"), std::string{}}) {
        const int64_t block_key = checksum.empty() ? 102 : 101;
        const std::string key_meta = checksum.empty() ? "" : "P";
        const std::string src_loc = CreateSourceLocationForInstance(
            kInstance, block_key, "hot_01", true, "checksum-data", 0, checksum, key_meta);
        const auto source = GetLocation(block_key, src_loc);
        ASSERT_NE(nullptr, source);
        ASSERT_EQ(1u, source->SpecCount());
        ASSERT_EQ(!checksum.empty(), source->HasSpecChecksum(0));
        ASSERT_EQ(checksum, source->SpecChecksum(0));

        MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
        mgr.DebugEnableCopySubmissionsForTest();
        MigrationManager::MigrationRequest req;
        req.instance_id = kInstance;
        req.block_key = block_key;
        req.src_location_id = src_loc;
        req.src_storage_name = "hot_01";
        req.dst_storage_name = "cold_01";
        req.retention = MigrationRetention::MIGRATION_RETENTION_KEEP_BOTH;

        ASSERT_EQ(ErrorCode::EC_OK, mgr.Submit("checksum_migration", req));
        const std::string dst_loc = mgr.GetActiveTaskDstLocation(kInstance, block_key);
        ASSERT_FALSE(dst_loc.empty());

        const auto writing_destination = GetLocation(block_key, dst_loc);
        ASSERT_NE(nullptr, writing_destination);
        ASSERT_EQ(1u, writing_destination->SpecCount());
        EXPECT_EQ(!checksum.empty(), writing_destination->HasSpecChecksum(0));
        EXPECT_EQ(checksum, writing_destination->SpecChecksum(0));

        mgr.OnTaskSuccess(kInstance, block_key);
        const auto serving_destination = GetLocation(block_key, dst_loc);
        ASSERT_NE(nullptr, serving_destination);
        EXPECT_EQ(CLS_SERVING, serving_destination->status());
        EXPECT_EQ(key_meta, serving_destination->cache_key_meta());
        ASSERT_EQ(1u, serving_destination->SpecCount());
        EXPECT_EQ(!checksum.empty(), serving_destination->HasSpecChecksum(0));
        EXPECT_EQ(checksum, serving_destination->SpecChecksum(0));
    }
}

TEST_F(MigrationManagerTest, MigrationRefreshesMetadataAfterAdmissionAndKeepsUpdatesDuringCopy) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "meta_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "meta_cold/"));
    const int64_t key = 103;
    const auto src_id = CreateSourceLocationForInstance(kInstance, key, "hot_01", true, "data", 0, "", "D");
    const auto source = GetLocation(key, src_id);
    ASSERT_NE(nullptr, source);
    MigrationManager::MigrationRequest req;
    req.instance_id = kInstance;
    req.block_key = key;
    req.src_location_id = src_id;
    req.src_storage_name = "hot_01";
    req.dst_storage_name = "cold_01";
    req.retention = MigrationRetention::MIGRATION_RETENTION_KEEP_BOTH;
    req.src_specs = CopySourceSpecs(*source);
    req.src_create_time = source->create_time();
    req.src_cache_key_meta = "D"; // Slow admission snapshot predates consumption.
    RequestContext ctx("consume_during_migration");
    const auto indexer = meta_manager_->GetMetaIndexer(kInstance);
    ASSERT_EQ(EC_OK, indexer->UpdateCacheKeyMeta(&ctx, {key}, "P").ec);
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    ASSERT_EQ(EC_OK, mgr.Submit("migration", req));
    const auto dst_id = mgr.GetActiveTaskDstLocation(kInstance, key);
    ASSERT_FALSE(dst_id.empty());
    EXPECT_EQ("D", source->cache_key_meta());
    EXPECT_EQ("P", GetLocation(key, dst_id)->cache_key_meta());
    ASSERT_EQ(EC_OK, indexer->UpdateCacheKeyMeta(&ctx, {key}, "next").ec);
    mgr.OnTaskSuccess(kInstance, key);
    EXPECT_EQ("next", GetLocation(key, src_id)->cache_key_meta());
    EXPECT_EQ("next", GetLocation(key, dst_id)->cache_key_meta());
}

// Copy 只允许消费与自身 destination 一致的 mark。写往 cold_02 的 Copy
// 即使成功，也不能清掉仍要求写往 cold_01 的独立迁移意图。
TEST_F(MigrationManagerTest, TestSubmitSuccessDoesNotClearMarkForDifferentTarget) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "mark_mismatch_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "mark_mismatch_cold_01/"));
    ASSERT_TRUE(CreateDummyStorage("cold_02", GetPrivateTestRuntimeDataPath() + "mark_mismatch_cold_02/"));

    const int64_t block_key = 150;
    const std::string src_loc = CreateSourceLocation(block_key, "hot_01", true, "data");
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();

    ASSERT_EQ(ErrorCode::EC_OK, mgr.MarkForTieredWrite(kInstance, {block_key}, "cold_01"));
    ASSERT_EQ("cold_01", mgr.GetTieredWriteTarget(kInstance, block_key));

    MigrationManager::MigrationRequest req;
    req.instance_id = kInstance;
    req.block_key = block_key;
    req.src_location_id = src_loc;
    req.src_storage_name = "hot_01";
    req.dst_storage_name = "cold_02";
    req.retention = MigrationRetention::MIGRATION_RETENTION_KEEP_BOTH;
    ASSERT_EQ(ErrorCode::EC_OK, mgr.Submit("mark_target_mismatch", req));

    const std::string dst_loc = mgr.GetActiveTaskDstLocation(kInstance, block_key);
    ASSERT_FALSE(dst_loc.empty());
    mgr.OnTaskSuccess(kInstance, block_key);

    ASSERT_EQ(CLS_SERVING, GetLocationStatus(block_key, dst_loc));
    ASSERT_EQ("cold_01", mgr.GetTieredWriteTarget(kInstance, block_key));
    ASSERT_EQ(0u, mgr.GetStats().marks_cleared);
}

TEST_F(MigrationManagerTest, TestSubmitThenSuccessKeepBoth) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "kb_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "kb_cold/"));

    int64_t block_key = 200;
    std::string src_loc = CreateSourceLocation(block_key, "hot_01", true, "data");
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    MigrationManager::MigrationRequest req;
    req.instance_id = kInstance;
    req.block_key = block_key;
    req.src_location_id = src_loc;
    req.src_storage_name = "hot_01";
    req.dst_storage_name = "cold_01";
    req.retention = MigrationRetention::MIGRATION_RETENTION_KEEP_BOTH;
    ASSERT_EQ(ErrorCode::EC_OK, mgr.Submit("t", req));
    std::string dst_loc = mgr.GetActiveTaskDstLocation(kInstance, block_key);

    mgr.OnTaskSuccess(kInstance, block_key);
    ASSERT_EQ(CLS_SERVING, GetLocationStatus(block_key, dst_loc));
    // keep_both：源端不删，双副本保留。
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    ASSERT_EQ(CLS_SERVING, GetLocationStatus(block_key, src_loc));
    ASSERT_EQ(2u, LocationCount(block_key));
}

// 副本复制入口：源与目标是同一个 storage（副本落在其中的不同后端节点）。
// 入口必须强制 KEEP_BOTH —— 即使调用方传了 DELETE_SOURCE，源端也不能被删。
TEST_F(MigrationManagerTest, TestSubmitReplicaBatchKeepsSourceOnSameStorage) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("pace_01", GetPrivateTestRuntimeDataPath() + "replication_same/"));

    const int64_t block_key = 900;
    const std::string src_loc = CreateReplicationSourceLocation(block_key, "pace_01", "keep", true);
    ASSERT_FALSE(src_loc.empty());
    const auto src_location = GetLocation(block_key, src_loc);
    ASSERT_NE(nullptr, src_location);

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_, metrics_registry_);
    mgr.DebugEnableCopySubmissionsForTest();

    MigrationManager::MigrationRequest request;
    request.instance_id = kInstance;
    request.block_key = block_key;
    request.src_location_id = src_loc;
    request.src_storage_name = "pace_01";
    request.dst_storage_name = "pace_01";                                      // 同 storage：加副本，不是迁移
    request.retention = MigrationRetention::MIGRATION_RETENTION_DELETE_SOURCE; // 故意传错，入口必须改写
    request.copy_execution_mode = MigrationCopyExecutionMode::SYNC;
    request.src_specs = CopySourceSpecs(*src_location);
    request.src_create_time = src_location->create_time();

    const auto results =
        mgr.SubmitReplicaBatch("replication", {request}, MigrationManager::CopyConcurrencyLimit("", 4));
    ASSERT_EQ(1u, results.size());
    ASSERT_EQ(ErrorCode::EC_OK, results[0]);

    const std::string dst_loc = mgr.GetActiveTaskDstLocation(kInstance, block_key);
    ASSERT_FALSE(dst_loc.empty());
    ASSERT_NE(src_loc, dst_loc);
    ASSERT_EQ(CLS_WRITING, GetLocationStatus(block_key, dst_loc));
    // 复制流量进独立指标维度，不污染无 tag 的迁移序列。
    ASSERT_EQ(1u, metrics_registry_->GetCounter("migration.tasks_submitted_total", {{"kind", "replication"}}).Get());
    ASSERT_EQ(0u, metrics_registry_->GetCounter("migration.tasks_submitted_total").Get());

    mgr.OnTaskSuccess(kInstance, block_key);

    // 单 location 模型：新地址换入源，目标成为 tombstone 后被仅删元数据地退休，
    // 终态只剩源这一个 location，且它仍持有全部分片。
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    ASSERT_EQ(CLS_SERVING, GetLocationStatus(block_key, src_loc));
    ASSERT_EQ(1u, LocationCount(block_key));
    ASSERT_EQ(CLS_NOT_FOUND, GetLocationStatus(block_key, dst_loc));
    ASSERT_FALSE(mgr.HasMigrationTask(kInstance, block_key));
    ASSERT_EQ(1u,
              metrics_registry_
                  ->GetCounter("migration.tasks_completed_total", {{"status", "success"}, {"kind", "replication"}})
                  .Get());
    ASSERT_EQ(0u, metrics_registry_->GetCounter("migration.tasks_completed_total", {{"status", "success"}}).Get());
}

// 部分搬迁的完成路径：一次 targeted RMW 把被搬分片的新 GA 地址换入源，目标成为持有
// 被放弃旧地址的 DELETING tombstone，随后仅删元数据地退休。终态只剩源这一个 location，
// 它仍持有全部分片、id 与 create_time 不变、分片顺序不变。源不再引用排空节点，
// 去重键必须释放，否则同一窗口内第二个 provider 的搬迁被抑制。
TEST_F(MigrationManagerTest, TestPartialReplicaCompletionAdoptsSpecsIntoSource) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("pace_01", GetPrivateTestRuntimeDataPath() + "replication_partial/"));

    const int64_t block_key = 910;
    const std::string src_loc = CreateMultiSpecReplicationSource(block_key, "pace_01", 3, "partial");
    ASSERT_FALSE(src_loc.empty());
    const auto src_location = GetLocation(block_key, src_loc);
    ASSERT_NE(nullptr, src_location);
    ASSERT_EQ(3u, src_location->SpecCount());
    const int64_t src_create_time = src_location->create_time();
    const std::string old_tp1_uri = src_location->SpecUriString(1);
    const auto indexer = meta_manager_->GetMetaIndexer(kInstance);
    const uint64_t usage_before = indexer->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_DUMMY);

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_, metrics_registry_);
    mgr.DebugEnableCopySubmissionsForTest();
    std::vector<std::tuple<std::string, int64_t, std::string>> released;
    mgr.SetReplicaMarkReleaseCallback(
        [&released](const std::string &instance, int64_t key, const std::string &loc, uint64_t) {
            released.emplace_back(instance, key, loc);
        });

    MigrationManager::MigrationRequest request;
    request.instance_id = kInstance;
    request.block_key = block_key;
    request.src_location_id = src_loc;
    request.src_storage_name = "pace_01";
    request.dst_storage_name = "pace_01";
    request.copy_execution_mode = MigrationCopyExecutionMode::SYNC;
    // 只搬 TP1：TP0、TP2 所在节点未排空。
    request.src_specs = {src_location->CopyLocationSpec(1)};
    request.src_create_time = src_create_time;

    const auto results =
        mgr.SubmitReplicaBatch("replication", {request}, MigrationManager::CopyConcurrencyLimit("", 4));
    ASSERT_EQ(1u, results.size());
    ASSERT_EQ(ErrorCode::EC_OK, results[0]);
    const std::string dst_loc = mgr.GetActiveTaskDstLocation(kInstance, block_key);
    ASSERT_FALSE(dst_loc.empty());
    ASSERT_EQ(CLS_WRITING, GetLocationStatus(block_key, dst_loc));
    const auto dst_before = GetLocation(block_key, dst_loc);
    ASSERT_NE(nullptr, dst_before);
    ASSERT_EQ(1u, dst_before->SpecCount());
    const std::string new_tp1_uri = dst_before->SpecUriString(0);
    ASSERT_NE(old_tp1_uri, new_tp1_uri);
    // 在途：源仍持旧地址，目标持新地址，两份分配都计费。
    ASSERT_EQ(2u, LocationCount(block_key));
    EXPECT_EQ(usage_before + 4, indexer->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_DUMMY));

    mgr.OnTaskSuccess(kInstance, block_key);

    // 终态：只有一个 location，源持有全部分片，被搬分片指向新地址。
    ASSERT_EQ(1u, LocationCount(block_key));
    ASSERT_EQ(CLS_SERVING, GetLocationStatus(block_key, src_loc));
    ASSERT_EQ(CLS_NOT_FOUND, GetLocationStatus(block_key, dst_loc));
    const auto adopted = GetLocation(block_key, src_loc);
    ASSERT_NE(nullptr, adopted);
    EXPECT_EQ(src_loc, adopted->id());
    EXPECT_EQ(src_create_time, adopted->create_time());
    ASSERT_EQ(3u, adopted->SpecCount());
    EXPECT_EQ(3u, adopted->spec_size());
    EXPECT_EQ("TP0", adopted->SpecName(0));
    EXPECT_EQ("TP1", adopted->SpecName(1));
    EXPECT_EQ("TP2", adopted->SpecName(2));
    EXPECT_EQ(src_location->SpecUriString(0), adopted->SpecUriString(0));
    EXPECT_EQ(new_tp1_uri, adopted->SpecUriString(1));
    EXPECT_EQ(src_location->SpecUriString(2), adopted->SpecUriString(2));
    // 用量回到复制前：交换用量中性，退休 tombstone 扣减一次它的字节。
    EXPECT_EQ(usage_before, indexer->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_DUMMY));
    // 去重键释放一次，且只针对本源 location。
    ASSERT_EQ(1u, released.size());
    EXPECT_EQ(std::make_tuple(std::string(kInstance), block_key, src_loc), released[0]);
    EXPECT_FALSE(mgr.HasMigrationTask(kInstance, block_key));
    ASSERT_EQ(1u,
              metrics_registry_
                  ->GetCounter("migration.tasks_completed_total", {{"status", "success"}, {"kind", "replication"}})
                  .Get());
}

// 全部 spec 都被搬走：终态同样只有一个 location，源持有全部新地址。
// 单 location 模型下不存在「源被完全取代仍粘性保留标记」的例外——源在两种情形下
// 都不再持有被搬走的旧地址，因此都释放去重键。
TEST_F(MigrationManagerTest, TestFullReplicaCompletionAdoptsAllSpecs) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("pace_01", GetPrivateTestRuntimeDataPath() + "replication_full/"));

    const int64_t block_key = 911;
    const std::string src_loc = CreateMultiSpecReplicationSource(block_key, "pace_01", 2, "full");
    ASSERT_FALSE(src_loc.empty());
    const auto src_location = GetLocation(block_key, src_loc);
    ASSERT_NE(nullptr, src_location);
    ASSERT_EQ(2u, src_location->SpecCount());
    const auto indexer = meta_manager_->GetMetaIndexer(kInstance);
    const uint64_t usage_before = indexer->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_DUMMY);

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_, metrics_registry_);
    mgr.DebugEnableCopySubmissionsForTest();
    size_t release_calls = 0;
    mgr.SetReplicaMarkReleaseCallback(
        [&release_calls](const std::string &, int64_t, const std::string &, uint64_t) { ++release_calls; });

    MigrationManager::MigrationRequest request;
    request.instance_id = kInstance;
    request.block_key = block_key;
    request.src_location_id = src_loc;
    request.src_storage_name = "pace_01";
    request.dst_storage_name = "pace_01";
    request.copy_execution_mode = MigrationCopyExecutionMode::SYNC;
    request.src_specs = CopySourceSpecs(*src_location);
    request.src_create_time = src_location->create_time();

    const auto results =
        mgr.SubmitReplicaBatch("replication", {request}, MigrationManager::CopyConcurrencyLimit("", 4));
    ASSERT_EQ(1u, results.size());
    ASSERT_EQ(ErrorCode::EC_OK, results[0]);
    const std::string dst_loc = mgr.GetActiveTaskDstLocation(kInstance, block_key);
    ASSERT_FALSE(dst_loc.empty());
    const auto dst_before = GetLocation(block_key, dst_loc);
    ASSERT_NE(nullptr, dst_before);
    ASSERT_EQ(2u, dst_before->SpecCount());

    mgr.OnTaskSuccess(kInstance, block_key);

    ASSERT_EQ(1u, LocationCount(block_key));
    ASSERT_EQ(CLS_SERVING, GetLocationStatus(block_key, src_loc));
    ASSERT_EQ(CLS_NOT_FOUND, GetLocationStatus(block_key, dst_loc));
    const auto adopted = GetLocation(block_key, src_loc);
    ASSERT_NE(nullptr, adopted);
    ASSERT_EQ(2u, adopted->SpecCount());
    EXPECT_EQ(dst_before->SpecUriString(0), adopted->SpecUriString(0));
    EXPECT_EQ(dst_before->SpecUriString(1), adopted->SpecUriString(1));
    EXPECT_EQ(src_location->create_time(), adopted->create_time());
    EXPECT_EQ(usage_before, indexer->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_DUMMY));
    EXPECT_EQ(1u, release_calls);
    EXPECT_FALSE(mgr.HasMigrationTask(kInstance, block_key));
}

// 重放完成回调：交换与退休都已落地后再来一次 OnTaskSuccess，不得把源改回旧地址，
// 也不得重复扣减用量。活跃任务表已移除该任务，故第二次回调直接返回。
TEST_F(MigrationManagerTest, TestReplicaCompletionReplayDoesNotRewriteSource) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("pace_01", GetPrivateTestRuntimeDataPath() + "replication_replay/"));

    const int64_t block_key = 912;
    const std::string src_loc = CreateMultiSpecReplicationSource(block_key, "pace_01", 2, "replay");
    ASSERT_FALSE(src_loc.empty());
    const auto src_location = GetLocation(block_key, src_loc);
    ASSERT_NE(nullptr, src_location);
    const auto indexer = meta_manager_->GetMetaIndexer(kInstance);
    const uint64_t usage_before = indexer->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_DUMMY);

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_, metrics_registry_);
    mgr.DebugEnableCopySubmissionsForTest();
    MigrationManager::MigrationRequest request;
    request.instance_id = kInstance;
    request.block_key = block_key;
    request.src_location_id = src_loc;
    request.src_storage_name = "pace_01";
    request.dst_storage_name = "pace_01";
    request.copy_execution_mode = MigrationCopyExecutionMode::SYNC;
    request.src_specs = {src_location->CopyLocationSpec(1)};
    request.src_create_time = src_location->create_time();
    const auto results =
        mgr.SubmitReplicaBatch("replication", {request}, MigrationManager::CopyConcurrencyLimit("", 4));
    ASSERT_EQ(1u, results.size());
    ASSERT_EQ(ErrorCode::EC_OK, results[0]);
    const std::string dst_loc = mgr.GetActiveTaskDstLocation(kInstance, block_key);
    ASSERT_FALSE(dst_loc.empty());
    const std::string new_uri = GetLocation(block_key, dst_loc)->SpecUriString(0);

    mgr.OnTaskSuccess(kInstance, block_key);
    ASSERT_EQ(1u, LocationCount(block_key));
    const uint64_t usage_after = indexer->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_DUMMY);
    EXPECT_EQ(usage_before, usage_after);
    EXPECT_EQ(new_uri, GetLocation(block_key, src_loc)->SpecUriString(1));

    // 重放：任务已不在活跃表，回调直接返回，元数据与用量都不变。
    mgr.OnTaskSuccess(kInstance, block_key);
    EXPECT_EQ(1u, LocationCount(block_key));
    EXPECT_EQ(new_uri, GetLocation(block_key, src_loc)->SpecUriString(1));
    EXPECT_EQ(usage_after, indexer->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_DUMMY));
}

class CachedReplicaRetirementTest : public MigrationManagerTest {
protected:
    void SetUp() override {
        MigrationManagerTest::SetUp();
        ASSERT_TRUE(CreateMetaIndexer(kInstance));
        const auto config = ConstructMetaStorageBackendConfig();
        auto primary = std::make_unique<RetirementReplyBackend>();
        ASSERT_EQ(EC_OK, primary->Init(kInstance, config));
        ASSERT_EQ(EC_OK, primary->Open());
        auto mirror = std::make_unique<MetaLocalBackend>();
        ASSERT_EQ(EC_OK, mirror->Init(kInstance + "_mirror", config));
        ASSERT_EQ(EC_OK, mirror->Open());

        indexer_ = meta_manager_->GetMetaIndexer(kInstance);
        auto &backends = *indexer_->backend_manager_;
        backends.persistent_backend_->Close();
        primary_ = primary.get();
        backends.persistent_backend_ = std::move(primary);
        backends.cache_backend_ = std::move(mirror);
        backends.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning, std::memory_order_release);
        manager_ = std::make_unique<MigrationManager>(schedule_plan_executor_, meta_manager_, data_storage_manager_);

        copy_.instance_id = kInstance;
        copy_.block_key = 1;
        copy_.src_location_id = "source";
        copy_.dst_location_id = "target";
        copy_.src_create_time = 100;
        copy_.moved_specs = {{"TP0", "dummy://storage/old?size=4"}};
        evidence_.adopted_specs = {{"TP0", "dummy://storage/new?size=4"}};
        evidence_.tombstone_bytes = 4;
        auto source =
            std::make_shared<CacheLocation>(copy_.src_location_id, CLS_SERVING, kType, 1, evidence_.adopted_specs);
        source->set_create_time(copy_.src_create_time);
        auto tombstone =
            std::make_shared<CacheLocation>(copy_.dst_location_id, CLS_DELETING, kType, 1, copy_.moved_specs);
        CacheLocationMapVector locations{{{source->id(), source}, {tombstone->id(), tombstone}}};
        PropertyMapVector properties(1);
        ASSERT_EQ(EC_OK, indexer_->Put(&context_, {copy_.block_key}, locations, properties).ec);
        indexer_->AddStorageUsageByType(kType, 8);
    }

    bool Resolve() {
        MetaSearcher searcher(indexer_);
        return manager_->ResolveReplicaSwap(searcher, indexer_, &context_, copy_, evidence_) ==
               MigrationManager::ReplicaSwapResolution::kResolved;
    }

    CacheLocationMap BeforeSwap() const {
        auto source = std::make_shared<CacheLocation>(copy_.src_location_id, CLS_SERVING, kType, 1, copy_.moved_specs);
        source->set_create_time(copy_.src_create_time);
        auto target =
            std::make_shared<CacheLocation>(copy_.dst_location_id, CLS_WRITING, kType, 1, evidence_.adopted_specs);
        return {{source->id(), source}, {target->id(), target}};
    }

    void ExpectRetired(uint64_t expected_usage = 4) {
        CacheLocationMapVector authority;
        ASSERT_EQ(EC_OK, indexer_->GetLocationsFromPrimary(&context_, {copy_.block_key}, authority).ec);
        ASSERT_EQ(1u, authority.size());
        ASSERT_EQ(1u, authority[0].count(copy_.src_location_id));
        EXPECT_EQ(0u, authority[0].count(copy_.dst_location_id));
        EXPECT_EQ(nullptr, GetLocation(copy_.block_key, copy_.dst_location_id));
        const auto source = GetLocation(copy_.block_key, copy_.src_location_id);
        ASSERT_NE(nullptr, source);
        EXPECT_EQ(evidence_.adopted_specs[0].uri(), source->SpecUriString(0));
        EXPECT_EQ(expected_usage, indexer_->GetStorageUsageByType(kType));
    }

    static constexpr auto kType = DataStorageType::DATA_STORAGE_TYPE_DUMMY;
    RequestContext context_{"retire_replica"};
    std::shared_ptr<MetaIndexer> indexer_;
    RetirementReplyBackend *primary_ = nullptr;
    std::unique_ptr<MigrationManager> manager_;
    MigrationManager::CopyTaskContext copy_;
    MetaSearcher::AdoptReplicaResult evidence_;
};

TEST_F(CachedReplicaRetirementTest, OldEpochCannotRetireConfirmedSwap) {
    manager_->SetPrimaryEpochProvider([] { return uint64_t{2}; });
    EXPECT_FALSE(Resolve());
    EXPECT_TRUE(primary_->replies.empty());
    EXPECT_EQ(CLS_DELETING, GetLocationStatus(copy_.block_key, copy_.dst_location_id));
    EXPECT_EQ(8u, indexer_->GetStorageUsageByType(kType));
}

TEST_F(CachedReplicaRetirementTest, OldEpochCannotReplaySwapWhenHotViewIsAhead) {
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, primary_->Upsert(&context_, {copy_.block_key}, {BeforeSwap()}, {{}}));
    manager_->SetPrimaryEpochProvider([] { return uint64_t{2}; });
    EXPECT_FALSE(Resolve());
    EXPECT_EQ(0u, primary_->conditional_writes);
    EXPECT_TRUE(primary_->replies.empty());
}

TEST_F(CachedReplicaRetirementTest, DoesNotReplayRowsDeletedFromPrimary) {
    const KeyVector keys{copy_.block_key};
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, primary_->Delete(&context_, keys));
    ASSERT_NE(nullptr, GetLocation(copy_.block_key, copy_.src_location_id));
    ASSERT_NE(nullptr, GetLocation(copy_.block_key, copy_.dst_location_id));

    EXPECT_FALSE(Resolve());
    CacheLocationMapVector stored;
    ASSERT_EQ(std::vector<ErrorCode>{EC_NOENT}, primary_->GetLocations(&context_, keys, stored));
    ASSERT_EQ(1u, stored.size());
    EXPECT_TRUE(stored[0].empty());
    EXPECT_EQ(8u, indexer_->GetStorageUsageByType(kType));
}

TEST_F(CachedReplicaRetirementTest, DoesNotRecreateRetiredTargetFromStaleHotPair) {
    const KeyVector keys{copy_.block_key};
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, primary_->DeleteLocations(&context_, keys, {{copy_.dst_location_id}}));
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
              indexer_->backend_manager_->cache_backend_->Upsert(&context_, keys, {BeforeSwap()}, {{}}));

    EXPECT_FALSE(Resolve());
    CacheLocationMapVector stored;
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, primary_->GetLocations(&context_, keys, stored));
    ASSERT_EQ(1u, stored[0].size());
    EXPECT_EQ(evidence_.adopted_specs[0].uri(), stored[0].at(copy_.src_location_id)->SpecUriString(0));
    EXPECT_FALSE(stored[0].count(copy_.dst_location_id));
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), primary_->replies);
}

TEST_F(CachedReplicaRetirementTest, DoesNotReplayWhenPrimaryRowsDisappearAfterValidation) {
    const KeyVector keys{copy_.block_key};
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, primary_->Upsert(&context_, keys, {BeforeSwap()}, {{}}));
    primary_->delete_before_compare = true;

    EXPECT_FALSE(Resolve());
    EXPECT_EQ(1u, primary_->conditional_writes);
    CacheLocationMapVector stored;
    ASSERT_EQ(std::vector<ErrorCode>{EC_NOENT}, primary_->GetLocations(&context_, keys, stored));
    EXPECT_TRUE(stored[0].empty());
    EXPECT_EQ(8u, indexer_->GetStorageUsageByType(kType));
}

TEST_F(CachedReplicaRetirementTest, ReplaysMatchingPrimaryRowsWhenHotViewIsAhead) {
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, primary_->Upsert(&context_, {copy_.block_key}, {BeforeSwap()}, {{}}));

    ASSERT_TRUE(Resolve());
    EXPECT_EQ(1u, primary_->conditional_writes);
    ExpectRetired();
}

TEST_F(CachedReplicaRetirementTest, RetiresOnceAndDoesNotChargeReplay) {
    ASSERT_TRUE(Resolve());
    ExpectRetired();
    ASSERT_TRUE(Resolve());
    ExpectRetired();
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), primary_->replies);
}

TEST_F(CachedReplicaRetirementTest, ClearsHotTombstoneAfterLostPrimaryDeleteReply) {
    primary_->lose_next_reply = true;
    ASSERT_TRUE(Resolve());
    ExpectRetired();
    EXPECT_EQ((std::vector<ErrorCode>{EC_TIMEOUT}), primary_->replies);
}

TEST_F(CachedReplicaRetirementTest, KeepsFenceAndUsageUntilAsyncDeleteIsConfirmed) {
    manager_->DebugEnableCopySubmissionsForTest();
    const auto generation = manager_->copy_submission_generation_.load();
    size_t mark_releases = 0;
    manager_->SetReplicaMarkReleaseCallback(
        [&](const std::string &, int64_t, const std::string &, uint64_t) { ++mark_releases; });
    copy_.is_replica_request = true;
    copy_.copy_task_id = 1;
    {
        std::lock_guard lock(manager_->task_mutex_);
        ASSERT_TRUE(manager_->InsertActiveTaskLocked(copy_));
    }
    primary_->drop_delete = true;
    manager_->OnTaskSuccess(kInstance, copy_.block_key);
    ASSERT_TRUE(manager_->HasMigrationTask(kInstance, copy_.block_key));
    EXPECT_EQ(CLS_DELETING, GetLocationStatus(copy_.block_key, copy_.dst_location_id));
    EXPECT_EQ(8u, indexer_->GetStorageUsageByType(kType));
    EXPECT_EQ(2u, indexer_->GetLocationCount());
    EXPECT_EQ(0u, mark_releases);
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}), primary_->replies);

    primary_->drop_delete = false;
    primary_->lose_next_reply = true;
    {
        std::lock_guard lock(manager_->task_mutex_);
        manager_->active_tasks_by_instance_.at(kInstance).at(copy_.block_key).next_resolve_attempt = {};
    }
    manager_->ProcessUnresolvedReplicaSwaps(generation);
    EXPECT_FALSE(manager_->HasMigrationTask(kInstance, copy_.block_key));
    EXPECT_EQ(1u, mark_releases);
    ExpectRetired();
    ASSERT_TRUE(Resolve());
    ExpectRetired();
    EXPECT_EQ(1u, indexer_->GetLocationCount());
}

TEST_F(CachedReplicaRetirementTest, ResolvesHotTombstoneWhenPrimaryAlreadyDeletedIt) {
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              primary_->DeleteLocations(&context_, {copy_.block_key}, {{copy_.dst_location_id}}));
    ASSERT_EQ(CLS_DELETING, GetLocationStatus(copy_.block_key, copy_.dst_location_id));
    ASSERT_EQ(8u, indexer_->GetStorageUsageByType(kType));

    ASSERT_TRUE(Resolve());
    ExpectRetired();
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), primary_->replies);
}

TEST_F(CachedReplicaRetirementTest, ReleasesUnresolvedSlotOnlyAfterBothOriginalRowsAreGone) {
    manager_->DebugEnableCopySubmissionsForTest();
    const auto generation = manager_->copy_submission_generation_.load();
    size_t mark_releases = 0;
    manager_->SetReplicaMarkReleaseCallback(
        [&](const std::string &, int64_t, const std::string &, uint64_t) { ++mark_releases; });
    copy_.copy_task_id = 1;
    copy_.state = MigrationManager::CopyTaskState::kUnresolvedReplica;
    copy_.replica_swap_unresolved = true;
    copy_.replica_evidence = evidence_;
    {
        std::lock_guard lock(manager_->task_mutex_);
        ASSERT_TRUE(manager_->InsertActiveTaskLocked(copy_));
    }
    const KeyVector keys{copy_.block_key};
    const LocationIdsPerKey ids{{copy_.src_location_id, copy_.dst_location_id}};
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
              indexer_->backend_manager_->cache_backend_->DeleteLocationsForMaintenance(&context_, keys, ids));
    manager_->ProcessUnresolvedReplicaSwaps(generation);
    ASSERT_TRUE(manager_->HasMigrationTask(kInstance, copy_.block_key));

    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, primary_->Delete(&context_, keys));
    auto fresh = std::make_shared<CacheLocation>(
        "fresh", CLS_SERVING, kType, 1, std::vector<LocationSpec>{{"TP0", "dummy://storage/fresh?size=4"}});
    CacheLocationMapVector maps{{{fresh->id(), fresh}}};
    PropertyMapVector properties(1);
    ASSERT_EQ(EC_OK, indexer_->Put(&context_, keys, maps, properties).ec);
    {
        std::lock_guard lock(manager_->task_mutex_);
        manager_->active_tasks_by_instance_.at(kInstance).at(copy_.block_key).next_resolve_attempt = {};
    }
    manager_->ProcessUnresolvedReplicaSwaps(generation);
    EXPECT_FALSE(manager_->HasMigrationTask(kInstance, copy_.block_key));
    EXPECT_EQ(0u, mark_releases);
    EXPECT_EQ(8u, indexer_->GetStorageUsageByType(kType));
    EXPECT_TRUE(primary_->replies.empty());
    ASSERT_EQ(1u, LocationCount(copy_.block_key));
    EXPECT_NE(nullptr, GetLocation(copy_.block_key, fresh->id()));
}

TEST_F(CachedReplicaRetirementTest, ReleasesAbortedSwapOnlyAfterTargetIsAbsentAndSourceIsUnchanged) {
    manager_->DebugEnableCopySubmissionsForTest();
    const auto generation = manager_->copy_submission_generation_.load();
    size_t mark_releases = 0;
    manager_->SetReplicaMarkReleaseCallback(
        [&](const std::string &, int64_t, const std::string &, uint64_t) { ++mark_releases; });
    const KeyVector keys{copy_.block_key};
    const LocationIdsPerKey target_ids{{copy_.dst_location_id}};
    auto source = std::make_shared<CacheLocation>(copy_.src_location_id, CLS_SERVING, kType, 1, copy_.moved_specs);
    source->set_create_time(copy_.src_create_time);
    auto target =
        std::make_shared<CacheLocation>(copy_.dst_location_id, CLS_WRITING, kType, 1, evidence_.adopted_specs);
    CacheLocationMapVector before{{{source->id(), source}, {target->id(), target}}};
    PropertyMapVector properties(1);
    ASSERT_EQ(EC_OK, indexer_->Put(&context_, keys, before, properties).ec);
    copy_.copy_task_id = 1;
    copy_.state = MigrationManager::CopyTaskState::kUnresolvedReplica;
    copy_.replica_swap_unresolved = true;
    copy_.replica_evidence = evidence_;
    {
        std::lock_guard lock(manager_->task_mutex_);
        ASSERT_TRUE(manager_->InsertActiveTaskLocked(copy_));
    }
    const auto resolve_due = [&]() {
        {
            std::lock_guard lock(manager_->task_mutex_);
            manager_->active_tasks_by_instance_.at(kInstance).at(copy_.block_key).next_resolve_attempt = {};
        }
        manager_->ProcessUnresolvedReplicaSwaps(generation);
    };
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
              indexer_->backend_manager_->cache_backend_->DeleteLocationsForMaintenance(&context_, keys, target_ids));
    resolve_due();
    ASSERT_TRUE(manager_->HasMigrationTask(kInstance, copy_.block_key));
    EXPECT_EQ(0u, mark_releases);

    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, primary_->DeleteLocations(&context_, keys, target_ids));
    auto replacement = std::make_shared<CacheLocation>(*source);
    replacement->set_create_time(copy_.src_create_time + 1);
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, primary_->Upsert(&context_, keys, {{{source->id(), replacement}}}, {{}}));
    resolve_due();
    ASSERT_TRUE(manager_->HasMigrationTask(kInstance, copy_.block_key));
    EXPECT_EQ(0u, mark_releases);

    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, primary_->Upsert(&context_, keys, {{{source->id(), source}}}, {{}}));
    resolve_due();
    EXPECT_FALSE(manager_->HasMigrationTask(kInstance, copy_.block_key));
    EXPECT_EQ(1u, mark_releases);
    EXPECT_EQ(nullptr, GetLocation(copy_.block_key, copy_.dst_location_id));
    const auto remaining = GetLocation(copy_.block_key, copy_.src_location_id);
    ASSERT_NE(nullptr, remaining);
    EXPECT_TRUE(remaining->Equals(*source));
    EXPECT_EQ(8u, indexer_->GetStorageUsageByType(kType));
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), primary_->replies);
}

TEST_F(CachedReplicaRetirementTest, MissingHotTombstoneDoesNotConfirmRetirement) {
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              indexer_->backend_manager_->cache_backend_->DeleteLocationsForMaintenance(
                  &context_, {copy_.block_key}, {{copy_.dst_location_id}}));
    ASSERT_EQ(nullptr, GetLocation(copy_.block_key, copy_.dst_location_id));

    EXPECT_FALSE(Resolve());
    EXPECT_TRUE(primary_->replies.empty());
    EXPECT_EQ(8u, indexer_->GetStorageUsageByType(kType));
}

TEST_F(CachedReplicaRetirementTest, RetiresOnlyTargetFieldWhenHotSourceDisappears) {
    const auto tombstone = GetLocation(copy_.block_key, copy_.dst_location_id);
    ASSERT_NE(nullptr, tombstone);
    primary_->lose_next_reply = true;
    ASSERT_EQ((std::vector<ErrorCode>{EC_TIMEOUT}),
              primary_->DeleteLocations(&context_, {copy_.block_key}, {{copy_.dst_location_id}}));
    // The last hot row need not be the last persistent row.
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              indexer_->backend_manager_->cache_backend_->DeleteLocationsForMaintenance(
                  &context_, {copy_.block_key}, {{copy_.src_location_id}}));

    ASSERT_TRUE(manager_->RetireReplicaTombstone(indexer_, &context_, copy_, tombstone, evidence_));
    CacheLocationMapVector authority;
    ASSERT_EQ(EC_OK, indexer_->GetLocationsFromPrimary(&context_, {copy_.block_key}, authority).ec);
    ASSERT_EQ(1u, authority.size());
    EXPECT_EQ(1u, authority[0].count(copy_.src_location_id));
    EXPECT_EQ(nullptr, GetLocation(copy_.block_key, copy_.dst_location_id));
    EXPECT_EQ(4u, indexer_->GetStorageUsageByType(kType));
}

TEST_F(CachedReplicaRetirementTest, ConfirmsAbsenceWithoutGuessingDebitAfterUnmirroredLostReply) {
    indexer_->backend_manager_->cache_backend_.reset();
    primary_->lose_next_reply = true;

    ASSERT_TRUE(Resolve());
    ExpectRetired(8);
    EXPECT_EQ((std::vector<ErrorCode>{EC_TIMEOUT}), primary_->replies);
}

// An error outside the former allowlist can follow a committed swap.
TEST_F(MigrationManagerTest, TestReplicaAdoptAmbiguousWriteRetiresOnlyAfterDurableProof) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    auto faulty = ReplaceWithFaultyUpsertBackend();
    ASSERT_NE(nullptr, faulty);
    ASSERT_TRUE(CreateDummyStorage("pace_01", GetPrivateTestRuntimeDataPath() + "replication_noop/"));

    const int64_t block_key = 913;
    const std::string src_loc = CreateMultiSpecReplicationSource(block_key, "pace_01", 2, "noop");
    ASSERT_FALSE(src_loc.empty());
    const auto src_location = GetLocation(block_key, src_loc);
    ASSERT_NE(nullptr, src_location);
    ASSERT_EQ(2u, src_location->SpecCount());
    const auto indexer = meta_manager_->GetMetaIndexer(kInstance);
    const uint64_t usage_before = indexer->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_DUMMY);

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_, metrics_registry_);
    mgr.DebugEnableCopySubmissionsForTest();
    size_t release_calls = 0;
    mgr.SetReplicaMarkReleaseCallback(
        [&release_calls](const std::string &, int64_t, const std::string &, uint64_t) { ++release_calls; });

    MigrationManager::MigrationRequest request;
    request.instance_id = kInstance;
    request.block_key = block_key;
    request.src_location_id = src_loc;
    request.src_storage_name = "pace_01";
    request.dst_storage_name = "pace_01";
    request.copy_execution_mode = MigrationCopyExecutionMode::SYNC;
    request.src_specs = {src_location->CopyLocationSpec(1)};
    request.src_create_time = src_location->create_time();
    const auto results =
        mgr.SubmitReplicaBatch("replication", {request}, MigrationManager::CopyConcurrencyLimit("", 4));
    ASSERT_EQ(1u, results.size());
    ASSERT_EQ(ErrorCode::EC_OK, results[0]);
    const std::string dst_loc = mgr.GetActiveTaskDstLocation(kInstance, block_key);
    ASSERT_FALSE(dst_loc.empty());
    const std::string new_uri = GetLocation(block_key, dst_loc)->SpecUriString(0);
    const uint64_t usage_inflight = indexer->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_DUMMY);
    ASSERT_EQ(usage_before + 4, usage_inflight);

    faulty->FailNextUpsertAfterCommit(EC_CORRUPTION);
    mgr.OnTaskSuccess(kInstance, block_key);

    // 交换已落地并被权威读回证明：源持新地址，tombstone 已退休，用量回到搬迁前。
    ASSERT_EQ(1u, LocationCount(block_key));
    EXPECT_EQ(new_uri, GetLocation(block_key, src_loc)->SpecUriString(1));
    EXPECT_EQ(usage_before, indexer->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_DUMMY));
    EXPECT_EQ(1u, release_calls);
    EXPECT_FALSE(mgr.HasMigrationTask(kInstance, block_key));
}

// 采纳写被丢弃且持续失败：交换在两个视图都不落地，收敛写入也失败。此时必须保留活跃围栏
// 与粘性去重标记——移除围栏会让 reclaim 按 orphan-WRITING 资格物理释放目标持有的新地址。
// 取消也不得把围栏当成在途拷贝：MarkCancelling 返回 busy，条目留在表内。
TEST_F(MigrationManagerTest, QueuedReplicaResolutionCannotEnterTheNextLeaderTerm) {
    auto manager = std::make_shared<MigrationManager>(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    Stub stub;
    stub.set(static_cast<replica_resolution_stub::SubmitTaskMethod>(&SchedulePlanExecutor::SubmitTask),
             replica_resolution_stub::CapturePass);
    manager->Start();
    manager->ScheduleUnresolvedReplicaResolution(manager->copy_submission_generation_.load());
    auto old_pass = std::move(replica_resolution_stub::queued_pass);
    ASSERT_TRUE(old_pass);
    manager->Stop();
    manager->Start();

    MigrationManager::CopyTaskContext ctx;
    ctx.instance_id = kInstance;
    ctx.block_key = 914;
    ctx.replica_swap_unresolved = true;
    ctx.state = MigrationManager::CopyTaskState::kUnresolvedReplica;
    {
        std::lock_guard lock(manager->task_mutex_);
        ASSERT_TRUE(manager->InsertActiveTaskLocked(ctx));
    }

    old_pass();
    EXPECT_TRUE(manager->HasMigrationTask(kInstance, ctx.block_key));
    manager->ScheduleUnresolvedReplicaResolution(manager->copy_submission_generation_.load());
    auto current_pass = std::move(replica_resolution_stub::queued_pass);
    ASSERT_TRUE(current_pass);
    current_pass();
    EXPECT_FALSE(manager->HasMigrationTask(kInstance, ctx.block_key));
}

TEST_F(MigrationManagerTest, UnresolvedReplicaTasksShareOneScanChain) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    const auto indexer = meta_manager_->GetMetaIndexer(kInstance);
    const KeyVector keys{914, 915};
    auto source = std::make_shared<CacheLocation>("source",
                                                  CLS_SERVING,
                                                  DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                                  1,
                                                  std::vector<LocationSpec>{{"TP0", "dummy://storage/source?size=4"}});
    CacheLocationMapVector maps(keys.size(), {{"source", source}});
    PropertyMapVector props(keys.size());
    RequestContext rc("resolver_coalescing");
    ASSERT_EQ(EC_OK, indexer->Put(&rc, keys, maps, props).ec);
    auto manager = std::make_shared<MigrationManager>(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    Stub stub;
    stub.set(static_cast<replica_resolution_stub::SubmitTaskMethod>(&SchedulePlanExecutor::SubmitTask),
             replica_resolution_stub::CapturePass);
    replica_resolution_stub::scheduled_passes = 0;
    replica_resolution_stub::queued_pass = {};
    manager->Start();
    const auto generation = manager->copy_submission_generation_.load();

    for (const auto key : keys) {
        MigrationManager::CopyTaskContext task;
        task.instance_id = kInstance;
        task.block_key = key;
        task.src_location_id = "source";
        task.dst_location_id = "target";
        task.replica_swap_unresolved = true;
        task.state = MigrationManager::CopyTaskState::kUnresolvedReplica;
        {
            std::lock_guard lock(manager->task_mutex_);
            ASSERT_TRUE(manager->InsertActiveTaskLocked(task));
        }
        manager->ScheduleUnresolvedReplicaResolution(generation);
    }
    EXPECT_EQ(1u, replica_resolution_stub::scheduled_passes);
    auto pass = std::move(replica_resolution_stub::queued_pass);
    ASSERT_TRUE(pass);
    pass();
    EXPECT_EQ(2u, replica_resolution_stub::scheduled_passes);
    EXPECT_EQ(2u, manager->ActiveTaskCount());

    manager->AbandonUnresolvedReplicaSwaps(kInstance);
    pass = std::move(replica_resolution_stub::queued_pass);
    ASSERT_TRUE(pass);
    pass();
    EXPECT_FALSE(replica_resolution_stub::queued_pass);
    EXPECT_EQ(2u, replica_resolution_stub::scheduled_passes);
}

TEST_F(MigrationManagerTest, StopWaitsForAdmittedReplicaResolution) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    auto manager = std::make_shared<MigrationManager>(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    manager->Start();

    MigrationManager::CopyTaskContext ctx;
    ctx.instance_id = kInstance;
    ctx.block_key = 914;
    ctx.src_location_id = "source";
    ctx.dst_location_id = "target";
    ctx.replica_swap_unresolved = true;
    ctx.state = MigrationManager::CopyTaskState::kUnresolvedReplica;
    ctx.moved_specs = {{"TP0", "dummy://storage/old?size=4"}};
    ctx.replica_evidence.adopted_specs = {{"TP0", "dummy://storage/new?size=4"}};
    {
        std::lock_guard lock(manager->task_mutex_);
        ASSERT_TRUE(manager->InsertActiveTaskLocked(ctx));
    }

    std::promise<void> entered_sync;
    auto entered = entered_sync.get_future();
    std::promise<void> resume_sync;
    auto resume = resume_sync.get_future();
    replica_resolution_stub::before_sync = [&]() {
        entered_sync.set_value();
        resume.wait();
    };
    Stub stub;
    stub.set(ADDR(MetaIndexer, Sync), replica_resolution_stub::Sync);
    auto resolve = std::async(std::launch::async, [&]() {
        manager->ProcessUnresolvedReplicaSwaps(manager->copy_submission_generation_.load());
    });
    const bool entered_before_stop = entered.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
    auto stop = std::async(std::launch::async, [&]() { manager->Stop(); });
    const bool stop_started = WaitFor([&]() { return !manager->accepting_copy_submissions_.load(); });
    EXPECT_TRUE(entered_before_stop);
    EXPECT_TRUE(stop_started);
    EXPECT_EQ(std::future_status::timeout, stop.wait_for(std::chrono::milliseconds(50)));
    EXPECT_TRUE(manager->HasMigrationTask(kInstance, ctx.block_key));
    resume_sync.set_value();
    resolve.get();
    stop.get();
    replica_resolution_stub::before_sync = {};
    EXPECT_FALSE(manager->HasMigrationTask(kInstance, ctx.block_key));
}

TEST_F(MigrationManagerTest, TestUnresolvedReplicaSwapRetainsFenceAndMark) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    auto faulty = ReplaceWithFaultyUpsertBackend();
    ASSERT_NE(nullptr, faulty);
    ASSERT_TRUE(CreateDummyStorage("pace_01", GetPrivateTestRuntimeDataPath() + "replication_unresolved/"));

    const int64_t block_key = 914;
    const std::string src_loc = CreateMultiSpecReplicationSource(block_key, "pace_01", 2, "unresolved");
    ASSERT_FALSE(src_loc.empty());
    const auto src_location = GetLocation(block_key, src_loc);
    ASSERT_NE(nullptr, src_location);
    const auto indexer = meta_manager_->GetMetaIndexer(kInstance);
    const uint64_t usage_before = indexer->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_DUMMY);

    std::atomic<size_t> release_calls{0};
    auto manager = std::make_shared<MigrationManager>(
        schedule_plan_executor_, meta_manager_, data_storage_manager_, metrics_registry_);
    auto &mgr = *manager;
    mgr.DebugEnableCopySubmissionsForTest();
    mgr.SetReplicaMarkReleaseCallback(
        [&release_calls](const std::string &, int64_t, const std::string &, uint64_t) { ++release_calls; });

    MigrationManager::MigrationRequest request;
    request.instance_id = kInstance;
    request.block_key = block_key;
    request.src_location_id = src_loc;
    request.src_storage_name = "pace_01";
    request.dst_storage_name = "pace_01";
    request.copy_execution_mode = MigrationCopyExecutionMode::SYNC;
    request.src_specs = {src_location->CopyLocationSpec(1)};
    request.src_create_time = src_location->create_time();
    const auto results =
        mgr.SubmitReplicaBatch("replication", {request}, MigrationManager::CopyConcurrencyLimit("", 4));
    ASSERT_EQ(1u, results.size());
    ASSERT_EQ(ErrorCode::EC_OK, results[0]);
    const std::string dst_loc = mgr.GetActiveTaskDstLocation(kInstance, block_key);
    ASSERT_FALSE(dst_loc.empty());
    const uint64_t usage_inflight = indexer->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_DUMMY);
    // 源围栏自准入占位起即生效：副本复制会就地改写源的分片地址。
    EXPECT_TRUE(mgr.HasActiveCopySourceLocation(kInstance, block_key, src_loc));
    EXPECT_FALSE(mgr.HasActiveCopySourceLocation(kInstance, block_key, dst_loc));
    EXPECT_FALSE(mgr.HasActiveCopySourceLocation(kInstance, block_key, ""));
    EXPECT_FALSE(mgr.HasActiveCopySourceLocation(kInstance, block_key + 1, src_loc));

    faulty->ArmDropAllUpserts(EC_NOSPC);
    mgr.OnTaskSuccess(kInstance, block_key);

    // A pre-write capacity rejection can carry a payload but cannot authorize cleanup by error code alone.
    EXPECT_EQ(2u, LocationCount(block_key));
    EXPECT_EQ(src_location->SpecUriString(1), GetLocation(block_key, src_loc)->SpecUriString(1));
    EXPECT_EQ(CLS_WRITING, GetLocationStatus(block_key, dst_loc));
    EXPECT_EQ(usage_inflight, indexer->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_DUMMY));
    EXPECT_EQ(0u, release_calls.load());
    ASSERT_TRUE(mgr.HasMigrationTask(kInstance, block_key));
    // 活跃围栏仍保护源与目标，取消不得把围栏标成可物理清理的 cancelling。
    EXPECT_TRUE(mgr.HasActiveCopySourceLocation(kInstance, block_key, src_loc));
    EXPECT_TRUE(mgr.HasActiveCopyTargetLocation(kInstance, block_key, dst_loc));
    std::uint64_t unresolved_task_id = 0;
    {
        std::lock_guard lock(mgr.task_mutex_);
        unresolved_task_id = mgr.active_tasks_by_instance_.at(kInstance).at(block_key).copy_task_id;
    }
    ASSERT_NE(0u, unresolved_task_id);
    const auto fences = mgr.SnapshotCopyLocationFences(kInstance, {block_key});
    EXPECT_TRUE(fences.at(block_key).FencesDelete(dst_loc, unresolved_task_id));
    const auto cancel_ecs = mgr.BatchCancel(kInstance, {block_key});
    ASSERT_EQ(1u, cancel_ecs.size());
    EXPECT_TRUE(mgr.HasMigrationTask(kInstance, block_key));
    EXPECT_EQ(CLS_WRITING, GetLocationStatus(block_key, dst_loc));

    // 恢复写入后由后台收敛推进：交换落地、tombstone 退休、标记释放、围栏移除。
    faulty->DisarmDropAllUpserts();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (release_calls.load() == 0 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    EXPECT_FALSE(mgr.HasMigrationTask(kInstance, block_key));
    EXPECT_FALSE(mgr.HasActiveCopySourceLocation(kInstance, block_key, src_loc));
    EXPECT_EQ(1u, LocationCount(block_key));
    EXPECT_EQ(usage_before, indexer->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_DUMMY));
    EXPECT_EQ(1u, release_calls.load());
}

// 放弃未解决的交换：instance 即将整体消失，收敛已无意义。放弃必须在 BatchCancel 之前，
// 否则围栏会被标成 cancelling 并由取消收尾物理删除 tombstone。
TEST_F(MigrationManagerTest, TestAbandonUnresolvedReplicaSwapsClearsFenceWithoutDelete) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    auto faulty = ReplaceWithFaultyUpsertBackend();
    ASSERT_NE(nullptr, faulty);
    ASSERT_TRUE(CreateDummyStorage("pace_01", GetPrivateTestRuntimeDataPath() + "replication_abandon/"));

    const int64_t block_key = 915;
    const std::string src_loc = CreateMultiSpecReplicationSource(block_key, "pace_01", 2, "abandon");
    ASSERT_FALSE(src_loc.empty());
    const auto src_location = GetLocation(block_key, src_loc);
    ASSERT_NE(nullptr, src_location);

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_, metrics_registry_);
    mgr.DebugEnableCopySubmissionsForTest();
    size_t release_calls = 0;
    mgr.SetReplicaMarkReleaseCallback(
        [&release_calls](const std::string &, int64_t, const std::string &, uint64_t) { ++release_calls; });

    MigrationManager::MigrationRequest request;
    request.instance_id = kInstance;
    request.block_key = block_key;
    request.src_location_id = src_loc;
    request.src_storage_name = "pace_01";
    request.dst_storage_name = "pace_01";
    request.copy_execution_mode = MigrationCopyExecutionMode::SYNC;
    request.src_specs = {src_location->CopyLocationSpec(1)};
    request.src_create_time = src_location->create_time();
    const auto results =
        mgr.SubmitReplicaBatch("replication", {request}, MigrationManager::CopyConcurrencyLimit("", 4));
    ASSERT_EQ(1u, results.size());
    ASSERT_EQ(ErrorCode::EC_OK, results[0]);
    const std::string dst_loc = mgr.GetActiveTaskDstLocation(kInstance, block_key);
    ASSERT_FALSE(dst_loc.empty());

    faulty->ArmDropAllUpserts();
    mgr.OnTaskSuccess(kInstance, block_key);
    ASSERT_TRUE(mgr.HasMigrationTask(kInstance, block_key));

    mgr.AbandonUnresolvedReplicaSwaps(kInstance);
    EXPECT_FALSE(mgr.HasMigrationTask(kInstance, block_key));
    EXPECT_TRUE(mgr.GetActiveBlockKeysForInstance(kInstance).empty());
    // 放弃只清围栏，不动元数据、不释放去重键：整个 instance 随后被删除。
    EXPECT_EQ(2u, LocationCount(block_key));
    EXPECT_EQ(CLS_WRITING, GetLocationStatus(block_key, dst_loc));
    EXPECT_EQ(0u, release_calls);
    faulty->DisarmDropAllUpserts();
}

// 副本复制跨 storage 的请求必须逐项拒绝：本入口只服务同一 storage 内的副本复制，
// config/migration_strategy.cc 对 source==target 的校验保持不变。
TEST_F(MigrationManagerTest, TestSubmitReplicaBatchRejectsCrossStorage) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("pace_01", GetPrivateTestRuntimeDataPath() + "replication_cross_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "replication_cross_cold/"));

    const int64_t block_key = 905;
    const std::string src_loc = CreateReplicationSourceLocation(block_key, "pace_01", "cross", true);
    ASSERT_FALSE(src_loc.empty());
    const auto src_location = GetLocation(block_key, src_loc);
    ASSERT_NE(nullptr, src_location);

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();

    auto make_request = [&](const std::string &dst_storage) {
        MigrationManager::MigrationRequest request;
        request.instance_id = kInstance;
        request.block_key = block_key;
        request.src_location_id = src_loc;
        request.src_storage_name = "pace_01";
        request.dst_storage_name = dst_storage;
        request.copy_execution_mode = MigrationCopyExecutionMode::SYNC;
        request.src_specs = CopySourceSpecs(*src_location);
        request.src_create_time = src_location->create_time();
        return request;
    };

    const auto results = mgr.SubmitReplicaBatch(
        "replication", {make_request("cold_01"), make_request("")}, MigrationManager::CopyConcurrencyLimit("", 4));
    ASSERT_EQ(2u, results.size());
    ASSERT_EQ(ErrorCode::EC_BADARGS, results[0]);
    ASSERT_EQ(ErrorCode::EC_BADARGS, results[1]);
    ASSERT_EQ(0u, mgr.ActiveTaskCount());
    ASSERT_EQ(1u, LocationCount(block_key)); // 源端未被触碰，也没有目标半成品
    ASSERT_EQ(CLS_SERVING, GetLocationStatus(block_key, src_loc));
}

// 副本复制的并发额度独立于真实迁移：迁移任务不占用复制额度，复制任务也不占用迁移 group 额度。
TEST_F(MigrationManagerTest, TestReplicaConcurrencyIsIndependentFromMigration) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("pace_01", GetPrivateTestRuntimeDataPath() + "replication_limit/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "replication_limit_cold/"));

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();

    auto make_replication_request = [&](int64_t block_key) {
        const std::string src_loc = CreateReplicationSourceLocation(block_key, "pace_01", "limit", true);
        const auto src_location = GetLocation(block_key, src_loc);
        EXPECT_NE(nullptr, src_location);
        MigrationManager::MigrationRequest request;
        request.instance_id = kInstance;
        request.block_key = block_key;
        request.src_location_id = src_loc;
        request.src_storage_name = "pace_01";
        request.dst_storage_name = "pace_01";
        request.copy_execution_mode = MigrationCopyExecutionMode::SYNC;
        if (src_location != nullptr) {
            request.src_specs = CopySourceSpecs(*src_location);
            request.src_create_time = src_location->create_time();
        }
        return request;
    };

    // 副本入口忽略调用方的组名，但仍按并发额度拒绝第三个 block。
    const MigrationManager::CopyConcurrencyLimit replica_limit("replication_limit_group", 2);
    const auto results = mgr.SubmitReplicaBatch(
        "replication",
        {make_replication_request(910), make_replication_request(911), make_replication_request(912)},
        replica_limit);
    ASSERT_EQ(3u, results.size());
    ASSERT_EQ(ErrorCode::EC_OK, results[0]);
    ASSERT_EQ(ErrorCode::EC_OK, results[1]);
    ASSERT_EQ(ErrorCode::EC_OUT_OF_LIMIT, results[2]);
    ASSERT_EQ(2u, mgr.ActiveReplicaCount());

    // 真实迁移的 group 预算看不到复制任务（复制请求的 group 名恒为空）。
    ASSERT_EQ(0u, mgr.ActiveTaskCountForGroup("replication_limit_group"));
    ASSERT_EQ(2u, mgr.ActiveTaskCount());

    // 迁移任务提交后，复制额度也不受它影响。
    const int64_t migration_block_key = 920;
    const std::string migration_src = CreateSourceLocation(migration_block_key, "pace_01", true, "data");
    const auto migration_src_location = GetLocation(migration_block_key, migration_src);
    ASSERT_NE(nullptr, migration_src_location);
    MigrationManager::MigrationRequest migration_request;
    migration_request.instance_group_name = "replication_limit_group";
    migration_request.instance_id = kInstance;
    migration_request.block_key = migration_block_key;
    migration_request.src_location_id = migration_src;
    migration_request.src_storage_name = "pace_01";
    migration_request.dst_storage_name = "cold_01";
    migration_request.src_specs = CopySourceSpecs(*migration_src_location);
    migration_request.src_create_time = migration_src_location->create_time();
    const auto migration_results = mgr.BatchSubmit(
        "migration", {migration_request}, MigrationManager::CopyConcurrencyLimit("replication_limit_group", 1));
    ASSERT_EQ(1u, migration_results.size());
    ASSERT_EQ(ErrorCode::EC_OK, migration_results[0]);
    ASSERT_EQ(1u, mgr.ActiveTaskCountForGroup("replication_limit_group"));
    ASSERT_EQ(2u, mgr.ActiveReplicaCount());

    // 复制额度仍是 2 已满：再来一个复制请求依旧被拒，迁移不占它的 slot。
    const auto rejected = mgr.SubmitReplicaBatch(
        "replication", {make_replication_request(913)}, MigrationManager::CopyConcurrencyLimit("", 2));
    ASSERT_EQ(1u, rejected.size());
    ASSERT_EQ(ErrorCode::EC_OUT_OF_LIMIT, rejected[0]);
}

// 副本复制绝不打 tiered-write 标：目标与源同 storage 时，打标会让写路径
// HasServingOrWritingLocOnStorage 判成「目标副本已存在」而静默压掉真实写入。
// 成功与失败两条收尾路径都必须保持无标。
TEST_F(MigrationManagerTest, TestSubmitReplicaBatchNeverMarksTieredWrite) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("pace_01", GetPrivateTestRuntimeDataPath() + "replication_nomark/"));

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();

    auto submit_replication = [&](int64_t block_key, const std::string &tag, bool write_file) {
        const std::string src_loc = CreateReplicationSourceLocation(block_key, "pace_01", tag, write_file);
        EXPECT_FALSE(src_loc.empty());
        const auto src_location = GetLocation(block_key, src_loc);
        EXPECT_NE(nullptr, src_location);
        MigrationManager::MigrationRequest request;
        request.instance_id = kInstance;
        request.block_key = block_key;
        request.src_location_id = src_loc;
        request.src_storage_name = "pace_01";
        request.dst_storage_name = "pace_01";
        request.copy_execution_mode = MigrationCopyExecutionMode::SYNC;
        if (src_location != nullptr) {
            request.src_specs = CopySourceSpecs(*src_location);
            request.src_create_time = src_location->create_time();
        }
        const auto results = mgr.SubmitReplicaBatch("replication", {request}, {});
        EXPECT_EQ(1u, results.size());
        return std::make_pair(results.empty() ? ErrorCode::EC_ERROR : results[0], src_loc);
    };

    // 成功收尾：新地址采纳进源，目标 tombstone 被退休，终态只剩源；全程无标。
    const int64_t ok_block_key = 930;
    const auto ok_submitted = submit_replication(ok_block_key, "ok", true);
    ASSERT_EQ(ErrorCode::EC_OK, ok_submitted.first);
    const std::string ok_dst_loc = mgr.GetActiveTaskDstLocation(kInstance, ok_block_key);
    ASSERT_FALSE(ok_dst_loc.empty());
    mgr.OnTaskSuccess(kInstance, ok_block_key);
    ASSERT_EQ(CLS_NOT_FOUND, GetLocationStatus(ok_block_key, ok_dst_loc));
    ASSERT_EQ(CLS_SERVING, GetLocationStatus(ok_block_key, ok_submitted.second));
    ASSERT_EQ(1u, LocationCount(ok_block_key));
    ASSERT_TRUE(GetRawTieredWriteTarget(ok_block_key).empty());
    ASSERT_FALSE(mgr.IsMarkedForTieredWrite(kInstance, ok_block_key));

    // 失败收尾：DispatchMigrationBatch 的「copy 失败回落 mark」不适用于本入口，
    // 目标半成品被清掉，源端保留，同样无标。
    const int64_t failed_block_key = 931;
    const auto failed = submit_replication(failed_block_key, "failed", true);
    ASSERT_EQ(ErrorCode::EC_OK, failed.first);
    const std::string failed_dst_loc = mgr.GetActiveTaskDstLocation(kInstance, failed_block_key);
    ASSERT_FALSE(failed_dst_loc.empty());
    mgr.OnTaskFailed(kInstance, failed_block_key, ErrorCode::EC_IO_ERROR);
    ASSERT_TRUE(WaitFor([&]() { return GetLocationStatus(failed_block_key, failed_dst_loc) == CLS_NOT_FOUND; }));
    ASSERT_EQ(CLS_SERVING, GetLocationStatus(failed_block_key, failed.second));
    ASSERT_TRUE(GetRawTieredWriteTarget(failed_block_key).empty());
    ASSERT_FALSE(mgr.IsMarkedForTieredWrite(kInstance, failed_block_key));

    const auto stats = mgr.GetStats();
    ASSERT_EQ(0u, stats.marks_added);
    ASSERT_EQ(0u, stats.marks_cleared);
    ASSERT_EQ(1u, stats.copy_completed);
    ASSERT_EQ(1u, stats.copy_failed);
}

TEST_F(MigrationManagerTest, TestSubmitThenSuccessSourceLost) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "lost_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "lost_cold/"));

    int64_t block_key = 250;
    std::string src_loc = CreateSourceLocation(block_key, "hot_01", true, "data");
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    MigrationManager::MigrationRequest req;
    req.instance_id = kInstance;
    req.block_key = block_key;
    req.src_location_id = src_loc;
    req.src_storage_name = "hot_01";
    req.dst_storage_name = "cold_01";
    req.retention = MigrationRetention::MIGRATION_RETENTION_DELETE_SOURCE;
    ASSERT_EQ(ErrorCode::EC_OK, mgr.Submit("t", req));
    std::string dst_loc = mgr.GetActiveTaskDstLocation(kInstance, block_key);
    ASSERT_EQ(CLS_WRITING, GetLocationStatus(block_key, dst_loc));

    // Copy 字节完成后、收尾前源 location 已被其他路径删掉，目标副本应作废。
    DeleteLocationMeta(block_key, src_loc);
    ASSERT_EQ(CLS_NOT_FOUND, GetLocationStatus(block_key, src_loc));

    mgr.OnTaskSuccess(kInstance, block_key);

    ASSERT_FALSE(mgr.HasMigrationTask(kInstance, block_key));
    ASSERT_EQ(0u, mgr.ActiveTaskCount());
    ASSERT_TRUE(WaitFor([&]() { return GetLocationStatus(block_key, dst_loc) == CLS_NOT_FOUND; }));
    auto stats = mgr.GetStats();
    ASSERT_EQ(1u, stats.copy_submitted);
    ASSERT_EQ(0u, stats.copy_completed);
    ASSERT_EQ(1u, stats.copy_failed);
}

// Submit 时 PrepareCopyTask 应记录 src_create_time。当源 location 的 create_time 与记录不匹配时
// (id 复用场景),OnTaskSuccess 应按 source_lost 处理并清理目标半成品。
// 验证方式:创建带非零 create_time 的源,Submit,保留源但手动篡改活跃任务中的 src_create_time
// 使其不匹配→OnTaskSuccess 应判 source_lost。
TEST_F(MigrationManagerTest, TestSubmitThenSuccessSourceCreateTimeMismatch) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "reuse_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "reuse_cold/"));

    int64_t block_key = 260;
    const int64_t original_create_time = 1000;
    std::string src_loc = CreateSourceLocation(block_key, "hot_01", true, "data", original_create_time);
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    MigrationManager::MigrationRequest req;
    req.instance_id = kInstance;
    req.block_key = block_key;
    req.src_location_id = src_loc;
    req.src_storage_name = "hot_01";
    req.dst_storage_name = "cold_01";
    req.retention = MigrationRetention::MIGRATION_RETENTION_DELETE_SOURCE;
    ASSERT_EQ(ErrorCode::EC_OK, mgr.Submit("t", req));
    std::string dst_loc = mgr.GetActiveTaskDstLocation(kInstance, block_key);
    ASSERT_EQ(CLS_WRITING, GetLocationStatus(block_key, dst_loc));

    // 源仍在(id 命中 + SERVING),但篡改活跃任务的 src_create_time 使其不匹配——
    // 模拟"id 被复用、新 location 的 create_time 和记录不同"。
    {
        std::lock_guard<std::mutex> lock(mgr.task_mutex_);
        auto &tasks = mgr.active_tasks_by_instance_[kInstance];
        auto it = tasks.find(block_key);
        ASSERT_TRUE(it != tasks.end());
        it->second.src_create_time = original_create_time + 9999; // 篡改：不等于源实际的 1000
    }

    mgr.OnTaskSuccess(kInstance, block_key);

    // IsSourceLocationServing 找到了 src_loc(id + SERVING),但 create_time 不匹配 → source_lost。
    ASSERT_FALSE(mgr.HasMigrationTask(kInstance, block_key));
    ASSERT_EQ(0u, mgr.ActiveTaskCount());
    ASSERT_TRUE(WaitFor([&]() { return GetLocationStatus(block_key, dst_loc) == CLS_NOT_FOUND; }));
    // 源不应被删(retention DELETE_SOURCE 只在 promote 成功后执行,这里走 source_lost)。
    ASSERT_EQ(CLS_SERVING, GetLocationStatus(block_key, src_loc));
    ASSERT_EQ(1u, mgr.GetStats().copy_failed);
}

// create_time=0 边界：源和 ctx 都默认 0，0==0 应视为匹配并正常 promote。
TEST_F(MigrationManagerTest, TestSubmitThenSuccessSourceCreateTimeZeroMatches) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "ct0_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "ct0_cold/"));

    int64_t block_key = 270;
    // create_time=0(默认,不设)
    std::string src_loc = CreateSourceLocation(block_key, "hot_01", true, "data");
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    MigrationManager::MigrationRequest req;
    req.instance_id = kInstance;
    req.block_key = block_key;
    req.src_location_id = src_loc;
    req.src_storage_name = "hot_01";
    req.dst_storage_name = "cold_01";
    req.retention = MigrationRetention::MIGRATION_RETENTION_KEEP_BOTH;
    ASSERT_EQ(ErrorCode::EC_OK, mgr.Submit("t", req));

    mgr.OnTaskSuccess(kInstance, block_key);

    // create_time 两边都 0 → 匹配 → 正常 promote,不走 source_lost
    std::string dst_loc = mgr.GetActiveTaskDstLocation(kInstance, block_key);
    ASSERT_FALSE(mgr.HasMigrationTask(kInstance, block_key));
    ASSERT_EQ(1u, mgr.GetStats().copy_completed);
    ASSERT_EQ(0u, mgr.GetStats().copy_failed);
    ASSERT_EQ(CLS_SERVING, GetLocationStatus(block_key, src_loc));
}

TEST_F(MigrationManagerTest, TestSubmitThenFail) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "fail_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "fail_cold/"));

    int64_t block_key = 300;
    std::string src_loc = CreateSourceLocation(block_key, "hot_01", true, "data");
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    ASSERT_EQ(ErrorCode::EC_OK, mgr.MarkForTieredWrite(kInstance, {block_key}, "cold_01"));
    ASSERT_TRUE(mgr.IsMarkedForTieredWrite(kInstance, block_key));
    MigrationManager::MigrationRequest req;
    req.instance_id = kInstance;
    req.block_key = block_key;
    req.src_location_id = src_loc;
    req.src_storage_name = "hot_01";
    req.dst_storage_name = "cold_01";
    ASSERT_EQ(ErrorCode::EC_OK, mgr.Submit("t", req));
    std::string dst_loc = mgr.GetActiveTaskDstLocation(kInstance, block_key);

    mgr.OnTaskFailed(kInstance, block_key, ErrorCode::EC_IO_ERROR);

    // 活跃任务清除；目标半成品异步删除；源端保留。
    ASSERT_FALSE(mgr.HasMigrationTask(kInstance, block_key));
    ASSERT_EQ(0u, mgr.ActiveTaskCount());
    ASSERT_TRUE(WaitFor([&]() { return GetLocationStatus(block_key, dst_loc) == CLS_NOT_FOUND; }));
    ASSERT_EQ(CLS_SERVING, GetLocationStatus(block_key, src_loc));
    ASSERT_TRUE(mgr.IsMarkedForTieredWrite(kInstance, block_key));
    ASSERT_EQ(1u, mgr.GetStats().copy_failed);
}

// ============ Cancel 任务状态机（认领 + 延迟收尾） ============

// Cancel 只标 cancelling、不立即清理；任务与 WRITING 目标保留（slot 保护）；待完成回调收尾。
TEST_F(MigrationManagerTest, TestCancelDefersCleanupAndKeepsSlot) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "cancel_defer_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "cancel_defer_cold/"));

    const int64_t block_key = 700;
    const std::string src_loc = CreateSourceLocation(block_key, "hot_01", true, "data");
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    MigrationManager::MigrationRequest req;
    req.instance_id = kInstance;
    req.block_key = block_key;
    req.src_location_id = src_loc;
    req.src_storage_name = "hot_01";
    req.dst_storage_name = "cold_01";
    ASSERT_EQ(ErrorCode::EC_OK, mgr.Submit("t", req));
    const std::string dst_loc = mgr.GetActiveTaskDstLocation(kInstance, block_key);
    ASSERT_EQ(CLS_WRITING, GetLocationStatus(block_key, dst_loc));

    // Cancel：标记 cancelling，不删不移除。
    ASSERT_EQ(ErrorCode::EC_OK, mgr.Cancel(kInstance, block_key));
    ASSERT_TRUE(mgr.HasMigrationTask(kInstance, block_key));                     // slot 保留
    ASSERT_TRUE(mgr.HasActiveCopyTargetLocation(kInstance, block_key, dst_loc)); // 目标仍被保护
    ASSERT_EQ(CLS_WRITING, GetLocationStatus(block_key, dst_loc));               // 目标未删

    // cancelling 期间同 block 不接受新提交（slot 占用）。
    ASSERT_EQ(ErrorCode::EC_EXIST, mgr.Submit("t2", req));

    // 幂等：重复 Cancel 仍 OK。
    ASSERT_EQ(ErrorCode::EC_OK, mgr.Cancel(kInstance, block_key));
}

// Cancel 后 copy 成功：不 promote、不删源，删 WRITING 目标，记 cancelled 终态。
TEST_F(MigrationManagerTest, TestCancelThenSuccessDiscardsTarget) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "cancel_succ_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "cancel_succ_cold/"));

    const int64_t block_key = 701;
    const std::string src_loc = CreateSourceLocation(block_key, "hot_01", true, "data");
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    MigrationManager::MigrationRequest req;
    req.instance_id = kInstance;
    req.block_key = block_key;
    req.src_location_id = src_loc;
    req.src_storage_name = "hot_01";
    req.dst_storage_name = "cold_01";
    req.retention = MigrationRetention::MIGRATION_RETENTION_DELETE_SOURCE;
    ASSERT_EQ(ErrorCode::EC_OK, mgr.Submit("t", req));
    const std::string dst_loc = mgr.GetActiveTaskDstLocation(kInstance, block_key);

    ASSERT_EQ(ErrorCode::EC_OK, mgr.Cancel(kInstance, block_key));
    // 完成回调认领到 cancelling → 走取消收尾。
    mgr.OnTaskSuccess(kInstance, block_key);

    ASSERT_FALSE(mgr.HasMigrationTask(kInstance, block_key));
    // 目标未提升为 SERVING，而是被删（WRITING->DELETING，异步消失）。
    ASSERT_TRUE(WaitFor([&]() { return GetLocationStatus(block_key, dst_loc) == CLS_NOT_FOUND; }));
    ASSERT_NE(CLS_SERVING, GetLocationStatus(block_key, dst_loc));
    // 源端不动。
    ASSERT_EQ(CLS_SERVING, GetLocationStatus(block_key, src_loc));
    // 记 cancelled 终态，非 completed。
    const auto stats = mgr.GetStats();
    ASSERT_EQ(1u, stats.copy_cancelled);
    ASSERT_EQ(0u, stats.copy_completed);
}

// Cancel 后 copy 失败：仍按 cancelled 收尾（用户意图优先），不计 failed。
TEST_F(MigrationManagerTest, TestCancelThenFailCountsCancelled) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "cancel_fail_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "cancel_fail_cold/"));

    const int64_t block_key = 702;
    const std::string src_loc = CreateSourceLocation(block_key, "hot_01", true, "data");
    auto manager = std::make_shared<MigrationManager>(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    auto &mgr = *manager;
    mgr.DebugEnableCopySubmissionsForTest();
    MigrationManager::MigrationRequest req;
    req.instance_id = kInstance;
    req.block_key = block_key;
    req.src_location_id = src_loc;
    req.src_storage_name = "hot_01";
    req.dst_storage_name = "cold_01";
    ASSERT_EQ(ErrorCode::EC_OK, mgr.Submit("t", req));
    const std::string dst_loc = mgr.GetActiveTaskDstLocation(kInstance, block_key);

    ASSERT_EQ(ErrorCode::EC_OK, mgr.Cancel(kInstance, block_key));
    Stub cleanup_stub;
    AdmitMigrationCleanupInline(cleanup_stub, manager);
    mgr.OnTaskFailed(kInstance, block_key, ErrorCode::EC_IO_ERROR);
    ASSERT_EQ(1u, cleanup_submission_stub::requests.size());

    ASSERT_FALSE(mgr.HasMigrationTask(kInstance, block_key));
    ASSERT_TRUE(WaitFor([&]() { return GetLocationStatus(block_key, dst_loc) == CLS_NOT_FOUND; }));
    const auto stats = mgr.GetStats();
    ASSERT_EQ(1u, stats.copy_cancelled);
    ASSERT_EQ(0u, stats.copy_failed);
}

// 完成已认领(kCompleting)后 Cancel 太晚：返回 EC_EXIST，迁移照常完成。
TEST_F(MigrationManagerTest, TestCancelWhileCompletingIsTooLate) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "cancel_late_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "cancel_late_cold/"));

    const int64_t block_key = 703;
    const std::string src_loc = CreateSourceLocation(block_key, "hot_01", true, "data");
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    MigrationManager::MigrationRequest req;
    req.instance_id = kInstance;
    req.block_key = block_key;
    req.src_location_id = src_loc;
    req.src_storage_name = "hot_01";
    req.dst_storage_name = "cold_01";
    req.retention = MigrationRetention::MIGRATION_RETENTION_DELETE_SOURCE;
    ASSERT_EQ(ErrorCode::EC_OK, mgr.Submit("t", req));
    const std::string dst_loc = mgr.GetActiveTaskDstLocation(kInstance, block_key);

    // 直接把状态置 kCompleting，模拟 monitor 正在收尾的窗口（测试经 -fno-access-control 访问私有）。
    {
        std::lock_guard<std::mutex> lock(mgr.task_mutex_);
        mgr.active_tasks_by_instance_[kInstance][block_key].state = MigrationManager::CopyTaskState::kCompleting;
    }
    ASSERT_EQ(ErrorCode::EC_EXIST, mgr.Cancel(kInstance, block_key)); // 太晚

    // 复位为 kRunning 让完成路径正常收尾（验证迁移照常完成）。
    {
        std::lock_guard<std::mutex> lock(mgr.task_mutex_);
        mgr.active_tasks_by_instance_[kInstance][block_key].state = MigrationManager::CopyTaskState::kRunning;
    }
    mgr.OnTaskSuccess(kInstance, block_key);
    ASSERT_EQ(CLS_SERVING, GetLocationStatus(block_key, dst_loc)); // 正常提升
    ASSERT_FALSE(mgr.HasMigrationTask(kInstance, block_key));
    ASSERT_EQ(1u, mgr.GetStats().copy_completed);
}

// Cancel 不存在的任务返回 EC_NOENT。
TEST_F(MigrationManagerTest, TestCancelNonExistentReturnsNoent) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    ASSERT_EQ(ErrorCode::EC_NOENT, mgr.Cancel(kInstance, 999999));
}

// ============ 端到端 copy 链路（启动监控线程 + DummyBackend 实测） ============

TEST_F(MigrationManagerTest, TestEndToEndCopySuccess) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    std::string hot_root = GetPrivateTestRuntimeDataPath() + "e2e_hot/";
    std::string cold_root = GetPrivateTestRuntimeDataPath() + "e2e_cold/";
    ASSERT_TRUE(CreateDummyStorage("hot_01", hot_root));
    ASSERT_TRUE(CreateDummyStorage("cold_01", cold_root));

    int64_t block_key = 400;
    std::string src_loc = CreateSourceLocation(block_key, "hot_01", true, "real-kvcache-payload");

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.Start();

    MigrationManager::MigrationRequest req;
    req.instance_id = kInstance;
    req.block_key = block_key;
    req.src_location_id = src_loc;
    req.src_storage_name = "hot_01";
    req.dst_storage_name = "cold_01";
    req.retention = MigrationRetention::MIGRATION_RETENTION_DELETE_SOURCE;
    ASSERT_EQ(ErrorCode::EC_OK, mgr.Submit("t", req));

    // 监控线程驱动：copy 完成 -> 目标 SERVING -> 删源 -> 移除活跃任务。
    ASSERT_TRUE(WaitFor([&]() { return mgr.GetStats().copy_completed == 1 && mgr.ActiveTaskCount() == 0; }));

    // 源 location 已删，目标 location SERVING 且 dst 文件已落地。
    ASSERT_TRUE(WaitFor([&]() { return GetLocationStatus(block_key, src_loc) == CLS_NOT_FOUND; }));
    ASSERT_EQ(1u, LocationCount(block_key));

    // 校验目标文件存在且内容一致。
    auto rc = std::make_shared<RequestContext>("verify");
    MetaSearcher meta_searcher(meta_manager_->GetMetaIndexer(kInstance));
    std::vector<CacheLocationMap> maps;
    BlockMask empty_mask;
    meta_searcher.BatchGetLocation(rc.get(), {block_key}, empty_mask, maps);
    ASSERT_EQ(1u, maps[0].size());
    const auto &dst_location = maps[0].begin()->second;
    ASSERT_EQ(CLS_SERVING, dst_location->status());
    DataStorageUri dst_uri(dst_location->SpecUriString(0));
    ASSERT_TRUE(std::filesystem::exists(dst_uri.GetPath()));

    mgr.Stop();
}

TEST_F(MigrationManagerTest, TestEndToEndCopySourceMissing) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "miss_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "miss_cold/"));

    int64_t block_key = 500;
    // 源 location 元数据存在并 SERVING，但不写真实源文件 -> copy 时 EC_NOENT。
    std::string src_loc = CreateSourceLocation(block_key, "hot_01", false, "phantom");

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.Start();

    MigrationManager::MigrationRequest req;
    req.instance_id = kInstance;
    req.block_key = block_key;
    req.src_location_id = src_loc;
    req.src_storage_name = "hot_01";
    req.dst_storage_name = "cold_01";
    ASSERT_EQ(ErrorCode::EC_OK, mgr.Submit("t", req));

    ASSERT_TRUE(WaitFor([&]() { return mgr.GetStats().copy_failed == 1 && mgr.ActiveTaskCount() == 0; }));
    // 源端 location 保留（失败路径不删源）。
    ASSERT_EQ(CLS_SERVING, GetLocationStatus(block_key, src_loc));
    mgr.Stop();
}

// ============ 重复提交 ============

// preparing 与现有 active task 共用一张表，并显式覆盖去重、Reclaimer、
// completion/cancel 以及 preparing->running 的状态转换。
TEST_F(MigrationManagerTest, TestPreparingReservationStateMachine) {
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    MigrationManager::MigrationRequest req;
    req.instance_group_name = "group_a";
    req.instance_id = kInstance;
    req.block_key = 680;
    req.src_location_id = "src_680";
    req.src_storage_name = "hot_01";
    req.dst_storage_name = "cold_01";

    std::uint64_t cancelled_task_id = 0;
    {
        std::lock_guard<std::mutex> lock(mgr.task_mutex_);
        cancelled_task_id = mgr.ReservePreparingTaskLocked(req);
        ASSERT_NE(0u, cancelled_task_id);
        ASSERT_FALSE(mgr.ReservePreparingTaskLocked(req)) << "reserve must atomically reject duplicates";
    }
    ASSERT_TRUE(mgr.HasMigrationTask(kInstance, req.block_key));
    ASSERT_EQ(1u, mgr.ActiveTaskCount());
    ASSERT_EQ(1u, mgr.ActiveTaskCountForGroup("group_a"));
    ASSERT_TRUE(mgr.HasActiveCopyTargetLocation(kInstance, req.block_key, "not_bound_yet"));

    // premature completion 不能认领未提交任务；Cancel 只转取消态，由 Prepare 所有者安全清理。
    mgr.OnTaskSuccess(kInstance, req.block_key);
    mgr.OnTaskFailed(kInstance, req.block_key, EC_ERROR);
    ASSERT_EQ(EC_OK, mgr.Cancel(kInstance, req.block_key));
    ASSERT_EQ(EC_OK, mgr.Cancel(kInstance, req.block_key)) << "preparing cancel must be idempotent";
    ASSERT_TRUE(mgr.HasMigrationTask(kInstance, req.block_key));
    ASSERT_TRUE(mgr.HasActiveCopyTargetLocation(kInstance, req.block_key, "not_bound_yet"));
    const auto cancelling = mgr.SnapshotCopyLocationFences(kInstance, {req.block_key});
    EXPECT_TRUE(cancelling.at(req.block_key).FencesDelete("not_bound_yet", 0));
    EXPECT_FALSE(cancelling.at(req.block_key).FencesDelete("not_bound_yet", cancelled_task_id));
    {
        std::lock_guard<std::mutex> lock(mgr.task_mutex_);
        ASSERT_EQ(MigrationManager::CopyTaskState::kPrepareCancelling,
                  mgr.active_tasks_by_instance_[kInstance][req.block_key].state);
        MigrationManager::CopyTaskContext ignored;
        ignored.instance_id = req.instance_id;
        ignored.block_key = req.block_key;
        ignored.copy_task_id = cancelled_task_id;
        ASSERT_FALSE(mgr.UpdatePreparingTaskLocked(ignored)) << "cancelled prepare must not be overwritten";
        ASSERT_FALSE(mgr.MarkTaskRunningLocked(kInstance, req.block_key));
        EXPECT_FALSE(mgr.RemovePreparingTaskLocked(kInstance, req.block_key, 0));
        ASSERT_TRUE(mgr.RemovePreparingTaskLocked(kInstance, req.block_key, cancelled_task_id));
    }
    ASSERT_FALSE(mgr.HasMigrationTask(kInstance, req.block_key));

    MigrationManager::CopyTaskContext prepared;
    prepared.instance_group_name = req.instance_group_name;
    prepared.instance_id = req.instance_id;
    prepared.block_key = req.block_key;
    prepared.src_location_id = req.src_location_id;
    prepared.src_storage_name = req.src_storage_name;
    prepared.dst_storage_name = req.dst_storage_name;
    prepared.dst_location_id = "dst_680";
    {
        std::lock_guard<std::mutex> lock(mgr.task_mutex_);
        prepared.copy_task_id = mgr.ReservePreparingTaskLocked(req);
        ASSERT_NE(0u, prepared.copy_task_id);
        ASSERT_NE(cancelled_task_id, prepared.copy_task_id);
        ASSERT_TRUE(mgr.UpdatePreparingTaskLocked(prepared));
    }
    const auto successor = mgr.SnapshotCopyLocationFences(kInstance, {req.block_key});
    EXPECT_TRUE(successor.at(req.block_key).FencesDelete("dst_680", cancelled_task_id));
    EXPECT_FALSE(successor.at(req.block_key).FencesDelete("dst_680", prepared.copy_task_id));
    ASSERT_TRUE(mgr.HasActiveCopyTargetLocation(kInstance, req.block_key, "dst_680"));
    ASSERT_FALSE(mgr.HasActiveCopyTargetLocation(kInstance, req.block_key, "other_dst"));

    {
        std::lock_guard<std::mutex> lock(mgr.task_mutex_);
        ASSERT_TRUE(mgr.MarkTaskRunningLocked(kInstance, req.block_key));
        ASSERT_FALSE(mgr.MarkTaskRunningLocked(kInstance, req.block_key));
    }
    ASSERT_EQ(EC_OK, mgr.Cancel(kInstance, req.block_key));
    {
        std::lock_guard<std::mutex> lock(mgr.task_mutex_);
        ASSERT_EQ(MigrationManager::CopyTaskState::kCancelling,
                  mgr.active_tasks_by_instance_[kInstance][req.block_key].state);
        ASSERT_TRUE(mgr.RemoveActiveTaskLocked(kInstance, req.block_key));
    }
    ASSERT_EQ(0u, mgr.ActiveTaskCount());
}

// 单条 Submit 在第一次目标 Create 前就必须让 preparing 对 active-target 查询可见。
TEST_F(MigrationManagerTest, TestSubmitReservesPreparingBeforeCreate) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "reserve_single_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "reserve_single_cold/"));

    const int64_t block_key = 681;
    const std::string src_loc = CreateSourceLocation(block_key, "hot_01", true, "single-reserve");
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();

    preparing_reservation_stub::Reset();
    preparing_reservation_stub::g_manager = &mgr;
    preparing_reservation_stub::g_expected_reservations = {{kInstance, block_key}};
    Stub stub;
    stub.set(ADDR(DataStorageManager, Create), preparing_reservation_stub::Create_stub);

    MigrationManager::MigrationRequest req;
    req.instance_id = kInstance;
    req.block_key = block_key;
    req.src_location_id = src_loc;
    req.src_storage_name = "hot_01";
    req.dst_storage_name = "cold_01";
    ASSERT_EQ(EC_OK, mgr.Submit("preparing_reservation", req));

    ASSERT_GT(preparing_reservation_stub::g_create_calls, 0);
    ASSERT_TRUE(preparing_reservation_stub::g_all_reserved_before_create);
    ASSERT_TRUE(preparing_reservation_stub::g_all_block_scoped_targets_protected);
    const std::string dst_loc = mgr.GetActiveTaskDstLocation(kInstance, block_key);
    ASSERT_FALSE(dst_loc.empty());
    ASSERT_TRUE(mgr.HasActiveCopyTargetLocation(kInstance, block_key, dst_loc));
    ASSERT_FALSE(mgr.HasActiveCopyTargetLocation(kInstance, block_key, "future_location_probe"));
}

// Cancel 与同步 Prepare I/O 并发时只标记 reservation；提交线程返回后必须清目标、释放
// reservation，且绝不能把取消态覆盖成 kRunning 或向 executor 提交 copy。
TEST_F(MigrationManagerTest, TestSubmitCancelDuringPrepareStopsBeforeCopy) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "reserve_cancel_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "reserve_cancel_cold/"));

    const int64_t block_key = 683;
    const std::string src_loc = CreateSourceLocation(block_key, "hot_01", true, "cancel-during-prepare");
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();

    preparing_reservation_stub::Reset();
    preparing_reservation_stub::g_manager = &mgr;
    preparing_reservation_stub::g_expected_reservations = {{kInstance, block_key}};
    preparing_reservation_stub::g_cancel_first_reservation_on_create = true;
    Stub stub;
    stub.set(ADDR(DataStorageManager, Create), preparing_reservation_stub::Create_stub);

    MigrationManager::MigrationRequest req;
    req.instance_id = kInstance;
    req.block_key = block_key;
    req.src_location_id = src_loc;
    req.src_storage_name = "hot_01";
    req.dst_storage_name = "cold_01";
    ASSERT_EQ(EC_ERROR, mgr.Submit("cancel_preparing_reservation", req));
    ASSERT_EQ(std::optional<ErrorCode>(EC_OK), preparing_reservation_stub::g_cancel_result);
    ASSERT_EQ(0u, mgr.GetStats().copy_submitted);
    ASSERT_FALSE(mgr.HasMigrationTask(kInstance, block_key));
    ASSERT_EQ(0u, mgr.ActiveTaskCount());
    ASSERT_TRUE(WaitFor([&]() { return LocationCount(block_key) == 1u; }));
}

// executor 接收失败发生在 kPreparing->kRunning 之后；失败路径仍须删除目标并移除 active entry。
TEST_F(MigrationManagerTest, TestSubmitExecutorFailureReleasesActiveTask) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "reserve_exec_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "reserve_exec_cold/"));

    const int64_t block_key = 682;
    const std::string src_loc = CreateSourceLocation(block_key, "hot_01", true, "executor-failure");
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    Stub stub;
    stub.set(static_cast<preparing_reservation_stub::CopySubmitLocation>(ADDR(SchedulePlanExecutor, Submit)),
             preparing_reservation_stub::CopySubmitInvalid_stub);

    MigrationManager::MigrationRequest req;
    req.instance_id = kInstance;
    req.block_key = block_key;
    req.src_location_id = src_loc;
    req.src_storage_name = "hot_01";
    req.dst_storage_name = "cold_01";
    ASSERT_EQ(EC_ERROR, mgr.Submit("copy_executor_submit_failure", req));
    ASSERT_FALSE(mgr.HasMigrationTask(kInstance, block_key));
    ASSERT_EQ(0u, mgr.ActiveTaskCount());
    ASSERT_TRUE(WaitFor([&]() { return LocationCount(block_key) == 1u; }));
}

TEST_F(MigrationManagerTest, TestSubmitDuplicate) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "dup_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "dup_cold/"));

    int64_t block_key = 700;
    std::string src_loc = CreateSourceLocation(block_key, "hot_01", true, "data");
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    MigrationManager::MigrationRequest req;
    req.instance_id = kInstance;
    req.block_key = block_key;
    req.src_location_id = src_loc;
    req.src_storage_name = "hot_01";
    req.dst_storage_name = "cold_01";
    ASSERT_EQ(ErrorCode::EC_OK, mgr.Submit("t", req));
    // 同 block 重复提交被拒绝。
    ASSERT_EQ(ErrorCode::EC_EXIST, mgr.Submit("t", req));
    ASSERT_EQ(1u, mgr.ActiveTaskCount());
}

// success 用例必须显式证明走了真批量主路径。同尺寸的三个 prepared request 应合并为
// 一次三 key Create，并一次发布三个 WRITING location；不能只凭最终 EC_OK 间接判断。
TEST_F(MigrationManagerTest, TestBatchSubmit) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "batch_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "batch_cold/"));

    std::vector<MigrationManager::MigrationRequest> reqs;
    for (int64_t bk = 800; bk < 803; ++bk) {
        std::string src_loc = CreateSourceLocation(bk, "hot_01", true, "data");
        const auto src = GetLocation(bk, src_loc);
        ASSERT_NE(nullptr, src);
        MigrationManager::MigrationRequest req;
        req.instance_id = kInstance;
        req.block_key = bk;
        req.src_location_id = src_loc;
        req.src_create_time = src->create_time();
        req.src_storage_name = "hot_01";
        req.dst_storage_name = "cold_01";
        req.src_specs = CopySourceSpecs(*src);
        reqs.push_back(req);
    }
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();

    preparing_reservation_stub::Reset();
    preparing_reservation_stub::g_manager = &mgr;
    preparing_reservation_stub::g_expected_reservations = {{kInstance, 800}, {kInstance, 801}, {kInstance, 802}};
    Stub stub;
    stub.set(ADDR(DataStorageManager, Create), preparing_reservation_stub::Create_stub);

    auto results = mgr.BatchSubmit("t", reqs);
    ASSERT_EQ(3u, results.size());
    for (auto ec : results) {
        ASSERT_EQ(ErrorCode::EC_OK, ec);
    }
    ASSERT_EQ(1, preparing_reservation_stub::g_create_calls);
    ASSERT_EQ((std::vector<std::size_t>{3}), preparing_reservation_stub::g_create_key_counts);
    ASSERT_EQ(3u, mgr.ActiveTaskCount());
    for (int64_t block_key = 800; block_key < 803; ++block_key) {
        const std::string dst_location_id = mgr.GetActiveTaskDstLocation(kInstance, block_key);
        ASSERT_FALSE(dst_location_id.empty());
        ASSERT_EQ(2u, LocationCount(block_key));
        ASSERT_EQ(CLS_WRITING, GetLocationStatus(block_key, dst_location_id));
    }
}

// private prepared-request API 不兼容空 src_specs fallback。违反 contract 时必须在
// reservation/backend/meta I/O 前整批返回 EC_BADARGS。
TEST_F(MigrationManagerTest, TestBatchSubmitRejectsEmptySourceSpecsBeforeIo) {
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    preparing_reservation_stub::Reset();
    Stub stub;
    stub.set(ADDR(DataStorageManager, Create), preparing_reservation_stub::Create_stub);

    MigrationManager::MigrationRequest request;
    request.instance_id = kInstance;
    request.block_key = 804;
    request.src_location_id = "src_804";
    request.src_storage_name = "hot_01";
    request.dst_storage_name = "cold_01";

    const auto results = mgr.BatchSubmit("reject_empty_source_specs", {request});
    ASSERT_EQ(1u, results.size());
    ASSERT_EQ(EC_BADARGS, results[0]);
    ASSERT_EQ(0, preparing_reservation_stub::g_create_calls);
    ASSERT_EQ(0u, mgr.ActiveTaskCount());
}

// 实现只持有一份 first_req indexer/target，混合 instance/target 的 batch 不能进入
// Create 或 reservation；private contract 被内部误用时也要安全失败。
TEST_F(MigrationManagerTest, TestBatchSubmitRejectsMixedPreparedBatchBeforeIo) {
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    preparing_reservation_stub::Reset();
    Stub stub;
    stub.set(ADDR(DataStorageManager, Create), preparing_reservation_stub::Create_stub);

    MigrationManager::MigrationRequest first;
    first.instance_id = kInstance;
    first.block_key = 805;
    first.src_location_id = "src_805";
    first.src_storage_name = "hot_01";
    first.dst_storage_name = "cold_01";
    first.src_specs = {LocationSpec("TP0", "dummy://hot_01/src_805?size=4")};
    auto second = first;
    second.instance_id = "other_instance";
    second.block_key = 806;
    second.dst_storage_name = "cold_02";

    const auto results = mgr.BatchSubmit("reject_mixed_prepared_batch", {first, second});
    ASSERT_EQ(2u, results.size());
    ASSERT_EQ(EC_BADARGS, results[0]);
    ASSERT_EQ(EC_BADARGS, results[1]);
    ASSERT_EQ(0, preparing_reservation_stub::g_create_calls);
    ASSERT_EQ(0u, mgr.ActiveTaskCount());
}

// 真批量路径必须在第一次 batch Create 前 reserve 所有 eligible block；批内重复逐项失败，
// 不能中止其他项，也不能多占一个并发 slot。
TEST_F(MigrationManagerTest, TestBatchReservesAllBeforeCreateAndDeduplicates) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "reserve_batch_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "reserve_batch_cold/"));

    auto make_prepared_req = [&](int64_t block_key) {
        const std::string src_loc = CreateSourceLocation(block_key, "hot_01", true, "batch-reserve");
        const auto src = GetLocation(block_key, src_loc);
        EXPECT_NE(nullptr, src);
        MigrationManager::MigrationRequest req;
        req.instance_group_name = "group_a";
        req.instance_id = kInstance;
        req.block_key = block_key;
        req.src_location_id = src_loc;
        req.src_create_time = src == nullptr ? 0 : src->create_time();
        req.src_storage_name = "hot_01";
        req.dst_storage_name = "cold_01";
        if (src != nullptr) {
            req.src_specs = CopySourceSpecs(*src);
        }
        return req;
    };

    auto first = make_prepared_req(810);
    auto duplicate = first;
    auto second = make_prepared_req(811);
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();

    preparing_reservation_stub::Reset();
    preparing_reservation_stub::g_manager = &mgr;
    preparing_reservation_stub::g_expected_reservations = {{kInstance, 810}, {kInstance, 811}};
    Stub stub;
    stub.set(ADDR(DataStorageManager, Create), preparing_reservation_stub::Create_stub);

    auto results = mgr.BatchSubmit("batch_preparing_reservation",
                                   {first, duplicate, second},
                                   MigrationManager::CopyConcurrencyLimit{"group_a", 2});
    ASSERT_EQ(3u, results.size());
    ASSERT_EQ(EC_OK, results[0]);
    ASSERT_EQ(EC_EXIST, results[1]);
    ASSERT_EQ(EC_OK, results[2]);
    ASSERT_GT(preparing_reservation_stub::g_create_calls, 0);
    ASSERT_TRUE(preparing_reservation_stub::g_all_reserved_before_create);
    ASSERT_TRUE(preparing_reservation_stub::g_all_block_scoped_targets_protected);
    ASSERT_EQ(2u, mgr.ActiveTaskCount());
    ASSERT_TRUE(mgr.HasMigrationTask(kInstance, 810));
    ASSERT_TRUE(mgr.HasMigrationTask(kInstance, 811));
    ASSERT_FALSE(mgr.GetActiveTaskDstLocation(kInstance, 810).empty());
    ASSERT_FALSE(mgr.GetActiveTaskDstLocation(kInstance, 811).empty());
}

// batch AddLocation 失败时，目标 URI 必须按逐 key 结果回滚，所有尚未运行的 reservation 必须释放。
TEST_F(MigrationManagerTest, TestBatchAddLocationFailureReleasesPreparingReservations) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "reserve_add_fail_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "reserve_add_fail_cold/"));

    const int64_t block_key = 812;
    const std::string src_loc = CreateSourceLocation(block_key, "hot_01", true, "add-failure");
    const auto src = GetLocation(block_key, src_loc);
    ASSERT_NE(nullptr, src);
    MigrationManager::MigrationRequest req;
    req.instance_group_name = "group_a";
    req.instance_id = kInstance;
    req.block_key = block_key;
    req.src_location_id = src_loc;
    req.src_create_time = src->create_time();
    req.src_storage_name = "hot_01";
    req.dst_storage_name = "cold_01";
    req.src_specs = CopySourceSpecs(*src);

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    Stub stub;
    stub.set(ADDR(MetaIndexer, ReadModifyWriteAllLocations),
             preparing_reservation_stub::ReadModifyWriteAllLocationsFail_stub);

    const auto results = mgr.BatchSubmit("batch_add_location_failure", {req});
    ASSERT_EQ(1u, results.size());
    ASSERT_NE(EC_OK, results[0]);
    ASSERT_FALSE(mgr.HasMigrationTask(kInstance, block_key));
    ASSERT_EQ(0u, mgr.ActiveTaskCount());
    ASSERT_EQ(1u, LocationCount(block_key));
}

TEST_F(MigrationManagerTest, RevokedAddLocationFailureReleasesReservationsWithoutDeletingStorage) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "revoked_add_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "revoked_add_cold/"));
    auto request = MakeSizedAsyncMigrationRequest(813, 7);
    request.copy_execution_mode = MigrationCopyExecutionMode::SYNC;
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    mgr.SetPrimaryEpochProvider([] { return uint64_t{7}; });
    preparing_reservation_stub::Reset();
    preparing_reservation_stub::g_manager = &mgr;
    Stub stub;
    stub.set(ADDR(MetaIndexer, ReadModifyWriteAllLocations), preparing_reservation_stub::RevokeAndFailAdd);
    stub.set(ADDR(DataStorageManager, Create), preparing_reservation_stub::Create_stub);
    stub.set(ADDR(DataStorageManager, Delete), preparing_reservation_stub::Delete_stub);
    const auto results = mgr.BatchSubmit("batch_add_location_revoked", {request});
    EXPECT_EQ(8u, mgr.primary_epoch_guard_.Capture());
    EXPECT_EQ(1, preparing_reservation_stub::g_create_calls);
    EXPECT_EQ(0u, mgr.ActiveTaskCount());
    EXPECT_TRUE(preparing_reservation_stub::g_deleted_uris.empty());
    preparing_reservation_stub::Reset();
    ASSERT_EQ(1u, results.size());
    EXPECT_NE(EC_OK, results.front());
}

// batch AddLocation 部分成功时，成功项继续进入 copy，失败项按其 rollback-only ID 精确清理；
// 不能再把整个 batch 一并判失败或删除成功项的 URI。
TEST_F(MigrationManagerTest, TestBatchAddLocationPartialFailureKeepsSuccessfulCopyAndRollsBackFailedItem) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "reserve_partial_add_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "reserve_partial_add_cold/"));

    std::shared_ptr<MetaIndexer> indexer = meta_manager_->GetMetaIndexer(kInstance);
    ASSERT_NE(nullptr, indexer);
    indexer->batch_key_size_ = 1;

    std::vector<int64_t> block_keys{814, 815};
    // batch_key_size is a soft limit: every key in one mutex shard remains
    // in the same batch. Select two shards using this indexer's runtime hash
    // seed so the injected admission failure cannot hide a successful batch.
    while (indexer->GetMutexShardIndex(block_keys[0]) == indexer->GetMutexShardIndex(block_keys[1])) {
        ++block_keys[1];
    }
    auto make_request = [&](int64_t block_key) {
        const auto src_id = CreateSourceLocation(block_key, "hot_01", true, "data");
        const auto source = GetLocation(block_key, src_id);
        EXPECT_NE(nullptr, source);
        MigrationManager::MigrationRequest req;
        req.instance_group_name = "group_a";
        req.instance_id = kInstance;
        req.block_key = block_key;
        req.src_location_id = src_id;
        req.src_storage_name = "hot_01";
        req.dst_storage_name = "cold_01";
        if (source) {
            req.src_create_time = source->create_time();
            req.src_specs = CopySourceSpecs(*source);
        }
        return req;
    };
    const std::vector<MigrationManager::MigrationRequest> requests{make_request(block_keys[0]),
                                                                   make_request(block_keys[1])};

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_, metrics_registry_, nullptr);
    mgr.DebugEnableCopySubmissionsForTest();
    preparing_reservation_stub::Reset();
    preparing_reservation_stub::g_manager = &mgr;
    preparing_reservation_stub::g_expected_reservations = {{kInstance, block_keys[0]}, {kInstance, block_keys[1]}};
    preparing_reservation_stub::g_fail_admission_key = block_keys[1];
    Stub stub;
    stub.set(ADDR(MetaIndexer, ReadModifyWriteAllLocations),
             preparing_reservation_stub::ReadModifyWriteAllLocationsPartialFail_stub);
    stub.set(ADDR(DataStorageManager, Create), preparing_reservation_stub::Create_stub);
    stub.set(ADDR(DataStorageManager, Delete), preparing_reservation_stub::Delete_stub);
    stub.set(static_cast<preparing_reservation_stub::CopySubmitLocation>(ADDR(SchedulePlanExecutor, Submit)),
             preparing_reservation_stub::CopySubmitPending_stub);

    const auto results = mgr.BatchSubmit("batch_add_location_partial", requests);
    ASSERT_EQ(2u, results.size());
    ASSERT_TRUE((results[0] == EC_OK && results[1] == EC_NOSPC) || (results[1] == EC_OK && results[0] == EC_NOSPC));

    const std::size_t success_index = results[0] == EC_OK ? 0 : 1;
    const std::size_t failed_index = 1 - success_index;
    EXPECT_TRUE(mgr.HasMigrationTask(kInstance, block_keys[success_index]));
    EXPECT_FALSE(mgr.HasMigrationTask(kInstance, block_keys[failed_index]));
    EXPECT_EQ(1u, mgr.ActiveTaskCount());
    EXPECT_EQ(1u, preparing_reservation_stub::g_pending_copy_promises.size());
    EXPECT_EQ(2u, LocationCount(block_keys[success_index])); // live source + successful destination
    EXPECT_EQ(1u, LocationCount(block_keys[failed_index]));  // only the live source survives rollback
    EXPECT_EQ(CLS_SERVING, GetLocationStatus(block_keys[success_index], requests[success_index].src_location_id));
    EXPECT_EQ(CLS_SERVING, GetLocationStatus(block_keys[failed_index], requests[failed_index].src_location_id));
    ASSERT_EQ(1u, preparing_reservation_stub::g_deleted_uris.size());
    EXPECT_NE(std::string::npos,
              preparing_reservation_stub::g_deleted_uris.front().ToUriString().find(
                  StringUtil::Uint64ToHex(block_keys[failed_index])));

    // 统一口径：add 成功项已提交 executor（stub pending future），计入其 4 字节；
    // add 失败项（EC_NOSPC）已回滚且未提交，不计入。
    EXPECT_EQ(
        4u,
        metrics_registry_
            ->GetCounter("data_storage.write_bytes_dispatched_total",
                         {{"type", ToString(DataStorageType::DATA_STORAGE_TYPE_DUMMY)}, {"unique_name", "cold_01"}})
            .Get());
}

// 真批量路径在 Create 阶段收到取消后，同样不能覆盖取消态或提交 copy。
TEST_F(MigrationManagerTest, TestBatchCancelDuringPrepareStopsBeforeCopy) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "reserve_batch_cancel_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "reserve_batch_cancel_cold/"));

    const int64_t block_key = 813;
    const std::string src_loc = CreateSourceLocation(block_key, "hot_01", true, "batch-cancel-prepare");
    const auto src = GetLocation(block_key, src_loc);
    ASSERT_NE(nullptr, src);
    MigrationManager::MigrationRequest req;
    req.instance_group_name = "group_a";
    req.instance_id = kInstance;
    req.block_key = block_key;
    req.src_location_id = src_loc;
    req.src_create_time = src->create_time();
    req.src_storage_name = "hot_01";
    req.dst_storage_name = "cold_01";
    req.src_specs = CopySourceSpecs(*src);

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    preparing_reservation_stub::Reset();
    preparing_reservation_stub::g_manager = &mgr;
    preparing_reservation_stub::g_expected_reservations = {{kInstance, block_key}};
    preparing_reservation_stub::g_cancel_first_reservation_on_create = true;
    Stub stub;
    stub.set(ADDR(DataStorageManager, Create), preparing_reservation_stub::Create_stub);

    const auto results = mgr.BatchSubmit("batch_cancel_preparing", {req});
    ASSERT_EQ(1u, results.size());
    ASSERT_EQ(EC_ERROR, results[0]);
    ASSERT_EQ(std::optional<ErrorCode>(EC_OK), preparing_reservation_stub::g_cancel_result);
    ASSERT_EQ(0u, mgr.GetStats().copy_submitted);
    ASSERT_FALSE(mgr.HasMigrationTask(kInstance, block_key));
    ASSERT_TRUE(WaitFor([&]() { return LocationCount(block_key) == 1u; }));
}

// 一笔 Submit 卡在同步 Create 时，另一个 instance 的 Submit 仍可进入自己的 Create；
// lifecycle shared lock 只与 Stop 互斥，不能重新退化成 Submit 之间的全局串行锁。
TEST_F(MigrationManagerTest, TestSlowCreateDoesNotSerializeOtherInstanceSubmit) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    const std::string other_instance = "parallel_submit_other_instance";
    ASSERT_TRUE(CreateMetaIndexer(other_instance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "parallel_submit_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "parallel_submit_cold/"));

    const std::string first_src = CreateSourceLocation(821, "hot_01", true, "parallel-first");
    const std::string second_src =
        CreateSourceLocationForInstance(other_instance, 822, "hot_01", true, "parallel-second");
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();

    auto make_req = [](const std::string &instance_id, int64_t block_key, const std::string &src_location_id) {
        MigrationManager::MigrationRequest req;
        req.instance_id = instance_id;
        req.block_key = block_key;
        req.src_location_id = src_location_id;
        req.src_storage_name = "hot_01";
        req.dst_storage_name = "cold_01";
        return req;
    };

    submission_concurrency_stub::Reset();
    Stub stub;
    stub.set(ADDR(DataStorageManager, Create), submission_concurrency_stub::Create_stub);
    auto first = std::async(std::launch::async,
                            [&]() { return mgr.Submit("parallel_submit_first", make_req(kInstance, 821, first_src)); });
    const bool first_entered = submission_concurrency_stub::WaitForFirstCreate();
    if (!first_entered) {
        submission_concurrency_stub::ReleaseFirstCreate();
        first.wait();
        EXPECT_TRUE(first_entered);
        return;
    }

    auto second = std::async(std::launch::async, [&]() {
        return mgr.Submit("parallel_submit_second", make_req(other_instance, 822, second_src));
    });
    const auto second_status_before_release = second.wait_for(std::chrono::seconds(5));
    submission_concurrency_stub::ReleaseFirstCreate();
    const auto first_ec = first.get();
    const auto second_ec = second.get();

    ASSERT_EQ(std::future_status::ready, second_status_before_release)
        << "second Submit was serialized behind an unrelated slow Create";
    ASSERT_EQ(EC_OK, first_ec);
    ASSERT_EQ(EC_OK, second_ec);
    ASSERT_EQ(2, submission_concurrency_stub::CreateCallCount());
}

// drain 在慢 Create 期间必须快速关 gate，并用已可见的 preparing reservation 做一次 Cancel。
// Cancel 持久化为 kPrepareCancelling，Create 返回后提交线程应回滚，绝不能进入 executor。
TEST_F(MigrationManagerTest, TestDrainCancelsReservationDuringSlowCreate) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "drain_during_create_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "drain_during_create_cold/"));

    const int64_t block_key = 823;
    const std::string src = CreateSourceLocation(block_key, "hot_01", true, "drain-slow-create");
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();

    MigrationManager::MigrationRequest req;
    req.instance_id = kInstance;
    req.block_key = block_key;
    req.src_location_id = src;
    req.src_storage_name = "hot_01";
    req.dst_storage_name = "cold_01";

    submission_concurrency_stub::Reset();
    Stub stub;
    stub.set(ADDR(DataStorageManager, Create), submission_concurrency_stub::Create_stub);
    auto submit = std::async(std::launch::async, [&]() { return mgr.Submit("drain_during_create", req); });
    const bool create_entered = submission_concurrency_stub::WaitForFirstCreate();
    if (!create_entered) {
        submission_concurrency_stub::ReleaseFirstCreate();
        submit.wait();
        EXPECT_TRUE(create_entered);
        return;
    }

    auto drain = std::async(std::launch::async, [&]() {
        mgr.BeginDrainingInstance(kInstance);
        const auto keys = mgr.GetActiveBlockKeysForInstance(kInstance);
        return std::make_pair(keys, mgr.BatchCancel(kInstance, keys));
    });
    const auto drain_status_before_release = drain.wait_for(std::chrono::seconds(5));
    submission_concurrency_stub::ReleaseFirstCreate();
    const auto drain_result = drain.get();
    const auto submit_ec = submit.get();
    mgr.EndDrainingInstance(kInstance);

    ASSERT_EQ(std::future_status::ready, drain_status_before_release)
        << "BeginDraining was blocked by slow prepare I/O";
    ASSERT_EQ((std::vector<int64_t>{block_key}), drain_result.first);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), drain_result.second);
    ASSERT_EQ(EC_ERROR, submit_ec);
    ASSERT_EQ(0u, mgr.GetStats().copy_submitted);
    ASSERT_FALSE(mgr.HasMigrationTask(kInstance, block_key));
}

// Stop 先关闭 accepting，再通过 lifecycle unique lock 等待已准入 Submit 完整返回。
// 等待期间新请求应快速失败；Stop 不得在慢 Create owner 仍可能回写 active/pending 时提前清表。
TEST_F(MigrationManagerTest, TestStopWaitsForSlowSubmitLifecycle) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "stop_inflight_submit_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "stop_inflight_submit_cold/"));

    const std::string first_src = CreateSourceLocation(824, "hot_01", true, "stop-first");
    const std::string rejected_src = CreateSourceLocation(825, "hot_01", true, "stop-rejected");
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.Start();

    auto make_req = [&](int64_t block_key, const std::string &src_location_id) {
        MigrationManager::MigrationRequest req;
        req.instance_id = kInstance;
        req.block_key = block_key;
        req.src_location_id = src_location_id;
        req.src_storage_name = "hot_01";
        req.dst_storage_name = "cold_01";
        return req;
    };

    submission_concurrency_stub::Reset();
    Stub stub;
    stub.set(ADDR(DataStorageManager, Create), submission_concurrency_stub::Create_stub);
    auto submit =
        std::async(std::launch::async, [&]() { return mgr.Submit("stop_inflight_submit", make_req(824, first_src)); });
    const bool create_entered = submission_concurrency_stub::WaitForFirstCreate();
    if (!create_entered) {
        submission_concurrency_stub::ReleaseFirstCreate();
        submit.wait();
        mgr.Stop();
        EXPECT_TRUE(create_entered);
        return;
    }

    auto stop = std::async(std::launch::async, [&]() { mgr.Stop(); });
    const bool accepting_closed =
        WaitFor([&]() { return !mgr.accepting_copy_submissions_.load(std::memory_order_acquire); });
    const auto stop_status_before_release = stop.wait_for(std::chrono::milliseconds(200));
    const auto rejected_ec = mgr.Submit("stop_rejects_new_submit", make_req(825, rejected_src));
    submission_concurrency_stub::ReleaseFirstCreate();
    const auto submit_ec = submit.get();
    stop.get();

    ASSERT_TRUE(accepting_closed);
    ASSERT_EQ(std::future_status::timeout, stop_status_before_release)
        << "Stop returned while an admitted Submit still owned slow prepare I/O";
    ASSERT_EQ(EC_ERROR, rejected_ec);
    ASSERT_EQ(EC_OK, submit_ec);
    ASSERT_EQ(0u, mgr.ActiveTaskCount());
}

// 缩锁后两个 BatchSubmit 可并发进入准入，但 group slot 的统计与 reservation 必须仍原子；
// 第一批卡在 Create 时，第二批应立即 EC_OUT_OF_LIMIT，且不能进入第二次 Create。
TEST_F(MigrationManagerTest, TestConcurrentBatchSubmitDoesNotOverissueGroupLimit) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "concurrent_limit_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "concurrent_limit_cold/"));

    auto make_req = [&](int64_t block_key) {
        const std::string src = CreateSourceLocation(block_key, "hot_01", true, "group-limit");
        const auto src_location = GetLocation(block_key, src);
        EXPECT_NE(nullptr, src_location);
        MigrationManager::MigrationRequest req;
        req.instance_group_name = "concurrent_limit_group";
        req.instance_id = kInstance;
        req.block_key = block_key;
        req.src_location_id = src;
        req.src_create_time = src_location == nullptr ? 0 : src_location->create_time();
        req.src_storage_name = "hot_01";
        req.dst_storage_name = "cold_01";
        if (src_location != nullptr) {
            req.src_specs = CopySourceSpecs(*src_location);
        }
        return req;
    };
    const auto first_req = make_req(826);
    const auto second_req = make_req(827);
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    const MigrationManager::CopyConcurrencyLimit limit{"concurrent_limit_group", 1};

    submission_concurrency_stub::Reset();
    Stub stub;
    stub.set(ADDR(DataStorageManager, Create), submission_concurrency_stub::Create_stub);
    auto first =
        std::async(std::launch::async, [&]() { return mgr.BatchSubmit("concurrent_limit_first", {first_req}, limit); });
    const bool first_entered = submission_concurrency_stub::WaitForFirstCreate();
    if (!first_entered) {
        submission_concurrency_stub::ReleaseFirstCreate();
        first.wait();
        EXPECT_TRUE(first_entered);
        return;
    }

    auto second = std::async(std::launch::async,
                             [&]() { return mgr.BatchSubmit("concurrent_limit_second", {second_req}, limit); });
    const auto second_status_before_release = second.wait_for(std::chrono::seconds(5));
    const int create_calls_before_release = submission_concurrency_stub::CreateCallCount();
    submission_concurrency_stub::ReleaseFirstCreate();
    const auto first_results = first.get();
    const auto second_results = second.get();

    ASSERT_EQ(std::future_status::ready, second_status_before_release)
        << "group admission was serialized behind slow Create";
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), first_results);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OUT_OF_LIMIT}), second_results);
    ASSERT_EQ(1, create_calls_before_release);
    ASSERT_EQ(1, submission_concurrency_stub::CreateCallCount());
}

TEST_F(MigrationManagerTest, PreparedBatchesShareGroupTargetQuotaBeforeAddLocation) {
    CheckParallelPreparedTargetQuota(false);
}

TEST_F(MigrationManagerTest, PreparedBatchesHonorNewTypeQuotaAndReleaseOnCreateFailure) {
    CheckParallelPreparedTargetQuota(true);
}

TEST_F(MigrationManagerTest, PreparedBatchReleasesTargetQuotaAfterPartialAdd) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "partial_target_quota_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "partial_target_quota_cold/"));
    auto oversized = MakeSizedAsyncMigrationRequest(841, 9);
    auto missing_source = MakeSizedAsyncMigrationRequest(842, 4);
    auto admitted = MakeSizedAsyncMigrationRequest(843, 4);
    auto refill = MakeSizedAsyncMigrationRequest(844, 4);
    for (auto *request : {&oversized, &missing_source, &admitted, &refill}) {
        request->copy_execution_mode = MigrationCopyExecutionMode::SYNC;
    }
    missing_source.src_location_id = "missing_source";
    const auto &group_name = admitted.instance_group_name;
    const auto indexer = meta_manager_->GetMetaIndexer(kInstance);
    ASSERT_EQ(21u, indexer->GetStorageUsage());
    auto registry = MakeTargetQuotaRegistry(group_name, InstanceGroupQuota(29, {}));
    auto selector = std::make_shared<DataStorageSelector>(meta_manager_, registry);
    MigrationManager mgr(
        schedule_plan_executor_, meta_manager_, data_storage_manager_, nullptr, nullptr, registry, selector);
    mgr.DebugEnableCopySubmissionsForTest();
    const MigrationManager::CopyConcurrencyLimit limit(group_name, 2);

    EXPECT_EQ((std::vector<ErrorCode>{EC_NOSPC, EC_NOENT, EC_OK}),
              mgr.BatchSubmit("target_quota_partial", {oversized, missing_source, admitted}, limit));
    EXPECT_EQ(25u, indexer->GetStorageUsage());
    EXPECT_FALSE(mgr.HasMigrationTask(kInstance, oversized.block_key));
    EXPECT_FALSE(mgr.HasMigrationTask(kInstance, missing_source.block_key));
    EXPECT_TRUE(mgr.HasMigrationTask(kInstance, admitted.block_key));
    // Success now counts as metadata usage only. Failure returned its reservation after rollback.
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), mgr.BatchSubmit("target_quota_refill", {refill}, limit));
    EXPECT_EQ(29u, indexer->GetStorageUsage());
}

// 覆盖带 src_specs 的 BatchSubmit 主路径，确保批量 Copy 到 cold_02
// 不会消费 block 上仍指向 cold_01 的 mark。
TEST_F(MigrationManagerTest, TestBatchSubmitSuccessDoesNotClearMarkForDifferentTarget) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "batch_mark_mismatch_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "batch_mark_mismatch_cold_01/"));
    ASSERT_TRUE(CreateDummyStorage("cold_02", GetPrivateTestRuntimeDataPath() + "batch_mark_mismatch_cold_02/"));

    const int64_t block_key = 850;
    const std::string src_loc = CreateSourceLocation(block_key, "hot_01", true, "batch-data");
    const auto src_location = GetLocation(block_key, src_loc);
    ASSERT_NE(nullptr, src_location);

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    ASSERT_EQ(ErrorCode::EC_OK, mgr.MarkForTieredWrite(kInstance, {block_key}, "cold_01"));

    MigrationManager::MigrationRequest req;
    req.instance_id = kInstance;
    req.block_key = block_key;
    req.src_location_id = src_loc;
    req.src_create_time = src_location->create_time();
    req.src_storage_name = "hot_01";
    req.dst_storage_name = "cold_02";
    req.retention = MigrationRetention::MIGRATION_RETENTION_KEEP_BOTH;
    req.src_specs = CopySourceSpecs(*src_location); // 非空：强制走 BatchSubmit 真批量路径。

    auto results = mgr.BatchSubmit("batch_mark_target_mismatch", {req});
    ASSERT_EQ(1u, results.size());
    ASSERT_EQ(ErrorCode::EC_OK, results[0]);

    const std::string dst_loc = mgr.GetActiveTaskDstLocation(kInstance, block_key);
    ASSERT_FALSE(dst_loc.empty());
    mgr.OnTaskSuccess(kInstance, block_key);

    ASSERT_EQ(CLS_SERVING, GetLocationStatus(block_key, dst_loc));
    ASSERT_EQ("cold_01", mgr.GetTieredWriteTarget(kInstance, block_key));
    ASSERT_EQ(0u, mgr.GetStats().marks_cleared);
}

// prepared batch 中每个 item 必须绑定自己的 Mark 快照。三个相邻 item 分别携带
// matching target、different target 和 no-mark，完成回调只能清除第一项，不能按平行下标串位。
TEST_F(MigrationManagerTest, TestBatchSubmitMarkSnapshotsStayAlignedPerItem) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "batch_mark_align_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "batch_mark_align_cold_01/"));
    ASSERT_TRUE(CreateDummyStorage("cold_02", GetPrivateTestRuntimeDataPath() + "batch_mark_align_cold_02/"));

    auto make_prepared_request = [&](int64_t block_key) {
        const std::string src_location_id = CreateSourceLocation(block_key, "hot_01", true, "batch-mark-align");
        const auto src_location = GetLocation(block_key, src_location_id);
        EXPECT_NE(nullptr, src_location);

        MigrationManager::MigrationRequest request;
        request.instance_id = kInstance;
        request.block_key = block_key;
        request.src_location_id = src_location_id;
        request.src_storage_name = "hot_01";
        request.dst_storage_name = "cold_01";
        request.retention = MigrationRetention::MIGRATION_RETENTION_KEEP_BOTH;
        if (src_location != nullptr) {
            request.src_create_time = src_location->create_time();
            request.src_specs = CopySourceSpecs(*src_location);
        }
        return request;
    };

    std::vector<MigrationManager::MigrationRequest> requests;
    for (int64_t block_key : {851, 852, 853}) {
        requests.push_back(make_prepared_request(block_key));
    }

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    ASSERT_EQ(EC_OK, mgr.MarkForTieredWrite(kInstance, {851}, "cold_01")); // 与 Copy 目标匹配。
    ASSERT_EQ(EC_OK, mgr.MarkForTieredWrite(kInstance, {852}, "cold_02")); // 独立迁移意图。

    const auto results = mgr.BatchSubmit("prepared_mark_alignment", std::move(requests));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}), results);

    std::vector<std::string> dst_location_ids;
    for (int64_t block_key : {851, 852, 853}) {
        dst_location_ids.push_back(mgr.GetActiveTaskDstLocation(kInstance, block_key));
        ASSERT_FALSE(dst_location_ids.back().empty());
    }
    for (int64_t block_key : {851, 852, 853}) {
        mgr.OnTaskSuccess(kInstance, block_key);
    }

    ASSERT_EQ(CLS_SERVING, GetLocationStatus(851, dst_location_ids[0]));
    ASSERT_EQ(CLS_SERVING, GetLocationStatus(852, dst_location_ids[1]));
    ASSERT_EQ(CLS_SERVING, GetLocationStatus(853, dst_location_ids[2]));
    ASSERT_EQ("", mgr.GetTieredWriteTarget(kInstance, 851));
    ASSERT_EQ("cold_02", mgr.GetTieredWriteTarget(kInstance, 852));
    ASSERT_EQ("", mgr.GetTieredWriteTarget(kInstance, 853));
    ASSERT_EQ(1u, mgr.GetStats().marks_cleared);
}

// prepared BatchSubmit 的 Create 逐项失败不影响其他 request，且测试必须进入
// 真批量路径，不能再通过空 src_specs fallback 覆盖单条流程。
TEST_F(MigrationManagerTest, TestBatchSubmitPartialFailure) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "batch_pf_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "batch_pf_cold/"));

    std::vector<MigrationManager::MigrationRequest> reqs;
    for (int64_t block_key = 900; block_key <= 902; ++block_key) {
        const std::string src_location_id = CreateSourceLocation(block_key, "hot_01", true, "data0");
        const auto src = GetLocation(block_key, src_location_id);
        ASSERT_NE(nullptr, src);
        MigrationManager::MigrationRequest r;
        r.instance_id = kInstance;
        r.block_key = block_key;
        r.src_location_id = src_location_id;
        r.src_create_time = src->create_time();
        r.src_storage_name = "hot_01";
        r.dst_storage_name = "cold_01";
        r.src_specs = CopySourceSpecs(*src);
        reqs.push_back(std::move(r));
    }

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    prepared_batch_partial_create_stub::Reset();
    Stub stub;
    stub.set(ADDR(DataStorageManager, Create), prepared_batch_partial_create_stub::Create_stub);
    auto results = mgr.BatchSubmit("t", reqs);
    ASSERT_EQ(3u, results.size());
    ASSERT_EQ(ErrorCode::EC_OK, results[0]);
    ASSERT_NE(ErrorCode::EC_OK, results[1]);
    ASSERT_EQ(ErrorCode::EC_OK, results[2]);
    ASSERT_EQ(1, prepared_batch_partial_create_stub::g_create_calls);
    ASSERT_EQ((std::vector<std::size_t>{3}), prepared_batch_partial_create_stub::g_create_key_counts);
    ASSERT_EQ(2u, mgr.ActiveTaskCount());
    ASSERT_TRUE(mgr.HasMigrationTask(kInstance, 900));
    ASSERT_FALSE(mgr.HasMigrationTask(kInstance, 901));
    ASSERT_TRUE(mgr.HasMigrationTask(kInstance, 902));
    ASSERT_EQ(2u, LocationCount(900));
    ASSERT_EQ(1u, LocationCount(901));
    ASSERT_EQ(2u, LocationCount(902));
}

TEST_F(MigrationManagerTest, MixedWritersShareFileButKeepIndividualSessionMetadata) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "packed/", nullptr, 8));
    const std::vector<MigrationManager::MigrationRequest> requests = {
        MakePreparedAllocationRequest(710, {111}, "writer-a"),
        MakePreparedAllocationRequest(711, {111}, "writer-b"),
        MakePreparedAllocationRequest(712, {111}, "writer-a")};
    preparing_reservation_stub::Reset();
    Stub stub;
    stub.set(static_cast<preparing_reservation_stub::CopySubmitLocation>(ADDR(SchedulePlanExecutor, Submit)),
             preparing_reservation_stub::CopySubmitPending_stub);
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}), mgr.BatchSubmit("packed", requests));

    MetaSearcher searcher(meta_manager_->GetMetaIndexer(kInstance));
    RequestContext rc("check_packing");
    BlockMask mask;
    std::vector<CacheLocationMap> maps;
    ASSERT_EQ(EC_OK, searcher.BatchGetLocation(&rc, {710, 711, 712}, mask, maps));
    ASSERT_EQ(requests.size(), maps.size());
    std::string path;
    for (size_t i = 0; i < requests.size(); ++i) {
        ASSERT_EQ(1u, maps[i].erase(requests[i].src_location_id));
        ASSERT_EQ(1u, maps[i].size());
        const auto &dst = maps[i].begin()->second;
        EXPECT_EQ(requests[i].allocation_session_id, dst->allocation_session_id());
        DataStorageUri uri(dst->SpecUriString(0));
        ASSERT_FALSE(uri.GetPath().empty());
        EXPECT_EQ(std::to_string(i), uri.GetParam("blkid"));
        if (i == 0) {
            path = uri.GetPath();
        }
        EXPECT_EQ(path, uri.GetPath());
    }
}

TEST_F(MigrationManagerTest, SourceSessionReachesAllocatorAcrossTwoMigrations) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "writer_hot/"));
    auto cold = std::make_shared<RecordingAllocationBackend>(metrics_registry_);
    auto warm = std::make_shared<RecordingAllocationBackend>(metrics_registry_);
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "writer_cold/", cold));
    ASSERT_TRUE(CreateDummyStorage("warm_01", GetPrivateTestRuntimeDataPath() + "writer_warm/", warm));
    const int64_t key = 720;
    auto source_id =
        CreateSourceLocationForInstance(kInstance, key, "hot_01", true, "payload", 0, std::nullopt, {}, "writer-a");
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.Start();
    MetaSearcher searcher(meta_manager_->GetMetaIndexer(kInstance));
    RequestContext rc("check_writer");
    const std::vector<std::string> names = {"hot_01", "cold_01", "warm_01"};
    for (size_t hop = 1; hop < names.size(); ++hop) {
        // Supply only the source ID so every hop must read the stored writer.
        MigrationManager::MigrationRequest req;
        req.instance_id = kInstance;
        req.block_key = key;
        req.src_location_id = source_id;
        req.src_storage_name = names[hop - 1];
        req.dst_storage_name = names[hop];
        req.retention = MigrationRetention::MIGRATION_RETENTION_DELETE_SOURCE;
        ASSERT_EQ(EC_OK, mgr.Submit("writer", req));
        ASSERT_TRUE(WaitFor([&] { return mgr.GetStats().copy_completed == hop && mgr.ActiveTaskCount() == 0; }));
        ASSERT_TRUE(WaitFor([&] { return GetLocationStatus(key, source_id) == CLS_NOT_FOUND; }));
        BlockMask mask;
        std::vector<CacheLocationMap> maps;
        ASSERT_EQ(EC_OK, searcher.BatchGetLocation(&rc, {key}, mask, maps));
        ASSERT_EQ(1u, maps.size());
        ASSERT_EQ(1u, maps[0].size());
        source_id = maps[0].begin()->first;
        const auto &dst = maps[0].begin()->second;
        ASSERT_EQ(CLS_SERVING, dst->status());
        EXPECT_EQ("writer-a", dst->allocation_session_id());
    }
    mgr.Stop();
    EXPECT_EQ((std::vector<std::string>{"writer-a"}), cold->sessions);
    EXPECT_EQ((std::vector<std::string>{"writer-a"}), warm->sessions);
}

TEST_F(MigrationManagerTest, BatchAllocationPreservesWritersForEqualSizedSpecs) {
    using namespace prepared_batch_allocation_stub;
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    auto backend = std::make_shared<RecordingAllocationBackend>(metrics_registry_);
    backend->reported_type = DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL;
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "writer_grouping/", backend));
    auto first = MakePreparedAllocationRequest(710, {111}, "writer-a");
    auto second = MakePreparedAllocationRequest(711, {111}, "writer-b");
    auto third = MakePreparedAllocationRequest(712, {111}, "writer-a");
    Reset([](auto &) {});
    preparing_reservation_stub::Reset();
    Stub stub;
    stub.set(ADDR(DataStorageManager, CreateBatch), CreateBatch_stub);
    stub.set(ADDR(DataStorageManager, Delete), Delete_stub);
    stub.set(static_cast<preparing_reservation_stub::CopySubmitLocation>(ADDR(SchedulePlanExecutor, Submit)),
             preparing_reservation_stub::CopySubmitPending_stub);
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}), mgr.BatchSubmit("writers", {first, second, third}));
    ASSERT_EQ(2u, g_requests.size());
    EXPECT_EQ("writer-a", g_requests[0].allocation_session_id);
    EXPECT_EQ(2u, g_requests[0].keys.size());
    EXPECT_EQ("writer-b", g_requests[1].allocation_session_id);
    EXPECT_EQ(1u, g_requests[1].keys.size());
}

TEST_F(MigrationManagerTest, DefaultBatchRollsBackFailedWriterAndSubmitsIndependentWriter) {
    using namespace prepared_batch_allocation_stub;
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    auto backend = std::make_shared<RecordingAllocationBackend>(metrics_registry_);
    backend->reported_type = DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL;
    backend->fail_on_call = 2;
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "writer_failure/", backend));
    const auto failed = MakePreparedAllocationRequest(710, {111, 222, 333}, "writer-a");
    const auto kept = MakePreparedAllocationRequest(711, {222}, "writer-b");
    Reset([](auto &) {});
    preparing_reservation_stub::Reset();
    Stub stub;
    stub.set(ADDR(DataStorageManager, Delete), Delete_stub);
    stub.set(static_cast<preparing_reservation_stub::CopySubmitLocation>(ADDR(SchedulePlanExecutor, Submit)),
             preparing_reservation_stub::CopySubmitPending_stub);
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();

    EXPECT_EQ((std::vector<ErrorCode>{EC_ERROR, EC_OK}), mgr.BatchSubmit("writer_failure", {failed, kept}));
    EXPECT_EQ((std::vector<std::string>{"writer-a", "writer-a", "writer-b"}), backend->sessions);
    ASSERT_EQ(1u, g_deleted_uris.size());
    EXPECT_EQ("111", g_deleted_uris.front().GetParam("size"));
    EXPECT_FALSE(mgr.HasMigrationTask(kInstance, failed.block_key));
    EXPECT_EQ(1u, LocationCount(failed.block_key));
    EXPECT_EQ(CLS_SERVING, GetLocationStatus(failed.block_key, failed.src_location_id));
    ASSERT_EQ(1u, preparing_reservation_stub::g_pending_copy_promises.size());
    const auto dst = GetLocation(kept.block_key, mgr.GetActiveTaskDstLocation(kInstance, kept.block_key));
    ASSERT_NE(nullptr, dst);
    EXPECT_EQ("writer-b", dst->allocation_session_id());
    EXPECT_EQ(CLS_WRITING, dst->status());
}

TEST_F(MigrationManagerTest, TestBatchSubmitCreateBatchRollsBackOnlyFailedLocation) {
    using namespace prepared_batch_allocation_stub;
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "batch_allocation_cold/"));
    const auto failed = MakePreparedAllocationRequest(700, {111, 222, 333});
    const auto kept = MakePreparedAllocationRequest(701, {333, 111, 222});
    ASSERT_FALSE(failed.src_location_id.empty());
    ASSERT_FALSE(kept.src_location_id.empty());

    Reset([](auto &results) {
        ASSERT_EQ(3u, results.size());
        ASSERT_EQ(2u, results[1].size());
        results[1][0] = {EC_ERROR, DataStorageUri{}};
    });
    preparing_reservation_stub::Reset();
    Stub stub;
    stub.set(ADDR(DataStorageManager, CreateBatch), CreateBatch_stub);
    stub.set(ADDR(DataStorageManager, Delete), Delete_stub);
    stub.set(static_cast<preparing_reservation_stub::CopySubmitLocation>(ADDR(SchedulePlanExecutor, Submit)),
             preparing_reservation_stub::CopySubmitPending_stub);
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();

    EXPECT_EQ((std::vector<ErrorCode>{EC_ERROR, EC_OK}), mgr.BatchSubmit("allocation_partial", {failed, kept}));
    ASSERT_EQ(1, g_create_batch_calls);
    ASSERT_EQ(3u, g_requests.size());
    const std::vector<size_t> sizes{111, 222, 333};
    const std::vector<size_t> kept_spec_indices{1, 2, 0};
    for (size_t group = 0; group < sizes.size(); ++group) {
        EXPECT_EQ(sizes[group], g_requests[group].size_per_key);
        ASSERT_EQ(2u, g_requests[group].keys.size());
        const auto &kept_spec = kept.src_specs[kept_spec_indices[group]];
        const auto prefix = kInstance + "/" + kept_spec.name() + "/" + StringUtil::Uint64ToHex(kept.block_key) + "_";
        EXPECT_EQ(0u, g_requests[group].keys[1].find(prefix));
    }

    // The first success was already attached to the failed item. The later success has no owner.
    EXPECT_EQ(2u, g_deleted_uris.size());
    EXPECT_TRUE(WasDeleted(g_results[0][0].second));
    EXPECT_TRUE(WasDeleted(g_results[2][0].second));
    EXPECT_EQ(1u, preparing_reservation_stub::g_pending_copy_promises.size());
    EXPECT_EQ(1u, mgr.ActiveTaskCount());
    EXPECT_FALSE(mgr.HasMigrationTask(kInstance, failed.block_key));
    EXPECT_EQ(1u, LocationCount(failed.block_key));
    EXPECT_EQ(CLS_SERVING, GetLocationStatus(failed.block_key, failed.src_location_id));

    const auto dst = GetLocation(kept.block_key, mgr.GetActiveTaskDstLocation(kInstance, kept.block_key));
    ASSERT_NE(nullptr, dst);
    EXPECT_EQ(CLS_WRITING, dst->status());
    ASSERT_EQ(3u, dst->SpecCount());
    for (size_t group = 0; group < sizes.size(); ++group) {
        const auto &entry = g_results[group][1];
        EXPECT_FALSE(WasDeleted(entry.second));
        const auto &kept_spec = kept.src_specs[kept_spec_indices[group]];
        bool found = false;
        for (size_t i = 0; i < dst->SpecCount(); ++i) {
            if (dst->SpecNameId(i) == kept_spec.name_id()) {
                EXPECT_EQ(entry.second.ToUriString(), dst->SpecUriString(i));
                EXPECT_EQ(kept_spec.checksum(), dst->SpecChecksum(i));
                found = true;
            }
        }
        EXPECT_TRUE(found) << kept_spec.name();
    }
}

TEST_F(MigrationManagerTest, TestBatchSubmitCreateBatchMalformedGroupAndSkippedGroup) {
    using namespace prepared_batch_allocation_stub;
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "batch_skipped_cold/"));
    const auto malformed = MakePreparedAllocationRequest(704, {111, 222, 333});
    const auto kept = MakePreparedAllocationRequest(705, {111});
    const auto skipped = MakePreparedAllocationRequest(706, {111, 333});
    const DataStorageUri extra("dummy://cold_01/unexpected_inner?size=222");
    Reset([extra](auto &results) {
        ASSERT_EQ(3u, results.size());
        results[1].emplace_back(EC_OK, extra);
        results[2].clear(); // Default backend behavior after the malformed second group.
    });
    preparing_reservation_stub::Reset();
    Stub stub;
    stub.set(ADDR(DataStorageManager, CreateBatch), CreateBatch_stub);
    stub.set(ADDR(DataStorageManager, Delete), Delete_stub);
    stub.set(static_cast<preparing_reservation_stub::CopySubmitLocation>(ADDR(SchedulePlanExecutor, Submit)),
             preparing_reservation_stub::CopySubmitPending_stub);
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();

    EXPECT_EQ((std::vector<ErrorCode>{EC_ERROR, EC_OK, EC_ERROR}),
              mgr.BatchSubmit("allocation_skipped", {malformed, kept, skipped}));
    ASSERT_EQ(1, g_create_batch_calls);
    ASSERT_EQ(3u, g_results.size());
    ASSERT_EQ(3u, g_results[0].size());
    ASSERT_EQ(2u, g_results[1].size());
    EXPECT_EQ(4u, g_deleted_uris.size());
    EXPECT_TRUE(WasDeleted(g_results[0][0].second));
    EXPECT_TRUE(WasDeleted(g_results[0][2].second));
    EXPECT_TRUE(WasDeleted(g_results[1][0].second));
    EXPECT_TRUE(WasDeleted(extra));
    EXPECT_FALSE(WasDeleted(g_results[0][1].second));
    EXPECT_EQ(1u, mgr.ActiveTaskCount());
    EXPECT_TRUE(mgr.HasMigrationTask(kInstance, kept.block_key));
    EXPECT_EQ(1u, LocationCount(malformed.block_key));
    EXPECT_EQ(2u, LocationCount(kept.block_key));
    EXPECT_EQ(1u, LocationCount(skipped.block_key));
}

TEST_F(MigrationManagerTest, TestBatchSubmitCreateBatchWrongGroupCountRollsBackAll) {
    using namespace prepared_batch_allocation_stub;
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "batch_group_count_cold/"));
    const auto first = MakePreparedAllocationRequest(708, {111});
    const auto second = MakePreparedAllocationRequest(709, {222});
    for (const bool too_many : {false, true}) {
        SCOPED_TRACE(too_many);
        Reset([too_many](auto &results) {
            ASSERT_EQ(2u, results.size());
            if (too_many) {
                results.push_back({{EC_OK, DataStorageUri("dummy://cold_01/unexpected_group?size=333")}});
            } else {
                results.pop_back();
            }
        });
        Stub stub;
        stub.set(ADDR(DataStorageManager, CreateBatch), CreateBatch_stub);
        stub.set(ADDR(DataStorageManager, Delete), Delete_stub);
        MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
        mgr.DebugEnableCopySubmissionsForTest();

        EXPECT_EQ((std::vector<ErrorCode>{EC_ERROR, EC_ERROR}),
                  mgr.BatchSubmit("allocation_group_count", {first, second}));
        ASSERT_EQ(1, g_create_batch_calls);
        ASSERT_EQ(too_many ? 3u : 1u, g_results.size());
        EXPECT_EQ(g_results.size(), g_deleted_uris.size());
        for (const auto &group : g_results) {
            ASSERT_EQ(1u, group.size());
            EXPECT_TRUE(WasDeleted(group.front().second));
        }
        EXPECT_EQ(0u, mgr.ActiveTaskCount());
        EXPECT_EQ(1u, LocationCount(first.block_key));
        EXPECT_EQ(1u, LocationCount(second.block_key));
    }
}

// Batch Create 短返回时无法建立完整的位置映射。整组 request 都必须失败，且实际
// 返回的成功 URI 必须全部删除，不能依赖后面的 per-block spec 数量检查间接兜底。
TEST_F(MigrationManagerTest, TestBatchSubmitShortCreateResultRollsBackWholeGroup) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "shape_short_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "shape_short_cold/"));

    std::vector<MigrationManager::MigrationRequest> requests;
    for (int64_t block_key : {830, 831}) {
        const std::string src_location_id = CreateSourceLocation(block_key, "hot_01", true, "same-size");
        const auto src_location = GetLocation(block_key, src_location_id);
        ASSERT_NE(nullptr, src_location);
        MigrationManager::MigrationRequest request;
        request.instance_id = kInstance;
        request.block_key = block_key;
        request.src_location_id = src_location_id;
        request.src_storage_name = "hot_01";
        request.dst_storage_name = "cold_01";
        request.src_specs = CopySourceSpecs(*src_location);
        requests.push_back(std::move(request));
    }

    create_result_shape_stub::Reset(create_result_shape_stub::Shape::kShort);
    Stub stub;
    stub.set(ADDR(DataStorageManager, Create), create_result_shape_stub::Create_stub);
    stub.set(ADDR(DataStorageManager, Delete), create_result_shape_stub::Delete_stub);

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    const auto results = mgr.BatchSubmit("short_create_result", std::move(requests));

    ASSERT_EQ(2u, results.size());
    ASSERT_EQ(EC_ERROR, results[0]);
    ASSERT_EQ(EC_ERROR, results[1]);
    ASSERT_EQ(1u, create_result_shape_stub::g_created_uris.size());
    ASSERT_EQ(create_result_shape_stub::g_created_uris.size(), create_result_shape_stub::g_deleted_uris.size());
    for (const auto &created : create_result_shape_stub::g_created_uris) {
        ASSERT_TRUE(create_result_shape_stub::WasDeleted(created));
    }
    ASSERT_EQ(1u, LocationCount(830));
    ASSERT_EQ(1u, LocationCount(831));
    ASSERT_EQ(0u, mgr.ActiveTaskCount());
}

// Batch Create 长返回中的额外 URI 没有对应 CreateEntry。不能只采用前 N 个结果；
// 本组全部成功返回（包括 extra）都必须删除，且不得发布任何 WRITING location。
TEST_F(MigrationManagerTest, TestBatchSubmitLongCreateResultDeletesEveryReturnedUri) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "shape_long_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "shape_long_cold/"));

    std::vector<MigrationManager::MigrationRequest> requests;
    for (int64_t block_key : {832, 833}) {
        const std::string src_location_id = CreateSourceLocation(block_key, "hot_01", true, "same-size");
        const auto src_location = GetLocation(block_key, src_location_id);
        ASSERT_NE(nullptr, src_location);
        MigrationManager::MigrationRequest request;
        request.instance_id = kInstance;
        request.block_key = block_key;
        request.src_location_id = src_location_id;
        request.src_storage_name = "hot_01";
        request.dst_storage_name = "cold_01";
        request.src_specs = CopySourceSpecs(*src_location);
        requests.push_back(std::move(request));
    }

    create_result_shape_stub::Reset(create_result_shape_stub::Shape::kLong);
    Stub stub;
    stub.set(ADDR(DataStorageManager, Create), create_result_shape_stub::Create_stub);
    stub.set(ADDR(DataStorageManager, Delete), create_result_shape_stub::Delete_stub);

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    const auto results = mgr.BatchSubmit("long_create_result", std::move(requests));

    ASSERT_EQ(2u, results.size());
    ASSERT_EQ(EC_ERROR, results[0]);
    ASSERT_EQ(EC_ERROR, results[1]);
    ASSERT_EQ(3u, create_result_shape_stub::g_created_uris.size());
    ASSERT_EQ(create_result_shape_stub::g_created_uris.size(), create_result_shape_stub::g_deleted_uris.size());
    for (const auto &created : create_result_shape_stub::g_created_uris) {
        ASSERT_TRUE(create_result_shape_stub::WasDeleted(created));
    }
    ASSERT_EQ(1u, LocationCount(832));
    ASSERT_EQ(1u, LocationCount(833));
    ASSERT_EQ(0u, mgr.ActiveTaskCount());
}

// ActiveTaskCountForInstances 按 instance 集合过滤，跨 group 不抢 slot。
TEST_F(MigrationManagerTest, TestActiveTaskCountForInstancesIsolation) {
    const std::string kInstanceA = "group_a_inst_01";
    const std::string kInstanceB = "group_b_inst_01";

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_, metrics_registry_, nullptr);

    // DebugInsertActiveCopyTask 直接往活跃表插 entry，不走真实 copy 流程，
    // 故无需 storage / Start / DebugEnable —— ActiveTaskCount* 只读内存表。
    mgr.DebugInsertActiveCopyTask(kInstanceA, 100, "dst_a1");
    mgr.DebugInsertActiveCopyTask(kInstanceA, 200, "dst_a2");

    // 全局 = 2
    ASSERT_EQ(2u, mgr.ActiveTaskCount());
    // group A 的 instance 集合 = 2
    ASSERT_EQ(2u, mgr.ActiveTaskCountForInstances({kInstanceA}));
    // group B 的 instance 集合 = 0（B 没有任何 task）
    ASSERT_EQ(0u, mgr.ActiveTaskCountForInstances({kInstanceB}));
    // 两个 group 合 = 全局
    ASSERT_EQ(2u, mgr.ActiveTaskCountForInstances({kInstanceA, kInstanceB}));
}

// ===== 可观测：metrics 计数/gauge + events 发布 smoke =====

TEST_F(MigrationManagerTest, TestMetricsAndEvents) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "m_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "m_cold/"));

    auto event_manager = std::make_shared<EventManager>();
    event_manager->Init();
    // 注入 metrics_registry_ + event_manager（启用可观测）
    MigrationManager mgr(
        schedule_plan_executor_, meta_manager_, data_storage_manager_, metrics_registry_, event_manager);

    // ---- Mark 指标 ----（持久化方案：先建出 block 1/2）
    CreateSourceLocation(1, "hot_01", false, "a");
    CreateSourceLocation(2, "hot_01", false, "b");
    mgr.MarkForTieredWrite(kInstance, {1, 2}, "cold_01");
    ASSERT_DOUBLE_EQ(2.0, metrics_registry_->GetGauge("migration.marks_active").Get());
    ClearMarkForTest(mgr, kInstance, 1);
    ASSERT_EQ(1u, metrics_registry_->GetCounter("migration.marks_consumed_total").Get());
    ASSERT_DOUBLE_EQ(1.0, metrics_registry_->GetGauge("migration.marks_active").Get());

    // ---- Copy 指标：submit + success ----
    mgr.DebugEnableCopySubmissionsForTest();
    const int64_t block_key = 1000;
    const std::string content = "abcdefghij"; // 10 字节
    std::string src_loc = CreateSourceLocation(block_key, "hot_01", true, content);
    MigrationManager::MigrationRequest req;
    req.instance_id = kInstance;
    req.block_key = block_key;
    req.src_location_id = src_loc;
    req.src_storage_name = "hot_01";
    req.dst_storage_name = "cold_01";
    ASSERT_EQ(ErrorCode::EC_OK, mgr.Submit("t", req));
    ASSERT_EQ(1u, metrics_registry_->GetCounter("migration.tasks_submitted_total").Get());
    ASSERT_DOUBLE_EQ(1.0, metrics_registry_->GetGauge("migration.tasks_active").Get());

    mgr.OnTaskSuccess(kInstance, block_key);
    ASSERT_EQ(1u, metrics_registry_->GetCounter("migration.tasks_completed_total", {{"status", "success"}}).Get());
    ASSERT_DOUBLE_EQ(0.0, metrics_registry_->GetGauge("migration.tasks_active").Get());
    ASSERT_EQ(static_cast<uint64_t>(content.size()), metrics_registry_->GetCounter("migration.copy_bytes_total").Get());

    // ---- 失败计数 ----
    const int64_t block_key2 = 1001;
    std::string src_loc2 = CreateSourceLocation(block_key2, "hot_01", true, "xyz");
    MigrationManager::MigrationRequest req2 = req;
    req2.block_key = block_key2;
    req2.src_location_id = src_loc2;
    ASSERT_EQ(ErrorCode::EC_OK, mgr.Submit("t", req2));
    mgr.OnTaskFailed(kInstance, block_key2, ErrorCode::EC_IO_ERROR);
    ASSERT_EQ(1u, metrics_registry_->GetCounter("migration.tasks_completed_total", {{"status", "failed"}}).Get());
    ASSERT_DOUBLE_EQ(0.0, metrics_registry_->GetGauge("migration.tasks_active").Get());
}

TEST_F(MigrationManagerTest, TestCopyWriteBytesRecorded) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "m_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "m_cold/"));

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_, metrics_registry_, nullptr);

    mgr.DebugEnableCopySubmissionsForTest();

    auto get_write_bytes = [&]() {
        return metrics_registry_
            ->GetCounter("data_storage.write_bytes_dispatched_total",
                         {{"type", ToString(DataStorageType::DATA_STORAGE_TYPE_DUMMY)}, {"unique_name", "cold_01"}})
            .Get();
    };

    // 场景1：成功复制
    {
        int64_t block_key = 1000;
        std::string src_loc = CreateSourceLocation(block_key, "hot_01", true, "abcdefghij");

        MigrationManager::MigrationRequest req;
        req.instance_id = kInstance;
        req.block_key = block_key;
        req.src_location_id = src_loc;
        req.src_storage_name = "hot_01";
        req.dst_storage_name = "cold_01";
        ASSERT_EQ(ErrorCode::EC_OK, mgr.Submit("t", req));
        // 统一口径：任务成功提交 executor 即计入（Submit 返回时已发生）
        ASSERT_EQ(10u, get_write_bytes());
        mgr.OnTaskSuccess(kInstance, block_key);
        // 完成回调不再重复计入
        ASSERT_EQ(10u, get_write_bytes());
        ASSERT_EQ(10u, metrics_registry_->GetCounter("migration.copy_bytes_total").Get());
    }

    // 场景2：取消仍计入
    {
        int64_t block_key = 1001;
        std::string src_loc = CreateSourceLocation(block_key, "hot_01", true, "abcdefghij");

        MigrationManager::MigrationRequest req;
        req.instance_id = kInstance;
        req.block_key = block_key;
        req.src_location_id = src_loc;
        req.src_storage_name = "hot_01";
        req.dst_storage_name = "cold_01";
        ASSERT_EQ(ErrorCode::EC_OK, mgr.Submit("t", req));
        ASSERT_EQ(20u, get_write_bytes()); // 提交 executor 即计入，累计：场景1的10 + 本次10
        // copy 进行中用户取消：任务标记 kCancelling，仍留在活跃表
        ASSERT_EQ(ErrorCode::EC_OK, mgr.Cancel(kInstance, block_key));
        // 完成回调认领到 kWasCancelling：不计入也不走主路径（计数在提交时已发生）
        mgr.OnTaskSuccess(kInstance, block_key);
        ASSERT_EQ(20u, get_write_bytes());
        ASSERT_EQ(10u, metrics_registry_->GetCounter("migration.copy_bytes_total").Get()); // 取消不 promote，不涨
    }

    // 场景3: Copy 失败
    {
        int64_t block_key = 1002;
        std::string src_loc = CreateSourceLocation(block_key, "hot_01", true, "abcdefghij");

        MigrationManager::MigrationRequest req;
        req.instance_id = kInstance;
        req.block_key = block_key;
        req.src_location_id = src_loc;
        req.src_storage_name = "hot_01";
        req.dst_storage_name = "cold_01";
        ASSERT_EQ(ErrorCode::EC_OK, mgr.Submit("t", req));
        // copy 失败仍计入：任务已提交 executor，失败属于派发未兑现（累计 20 + 10）
        ASSERT_EQ(30u, get_write_bytes());
        mgr.OnTaskFailed(kInstance, block_key, ErrorCode::EC_IO_ERROR);
        ASSERT_EQ(30u, get_write_bytes()); // 失败回调不再影响计数
        ASSERT_EQ(10u, metrics_registry_->GetCounter("migration.copy_bytes_total").Get());
    }

    // 场景4: 源丢失，仍计入
    {
        int64_t block_key = 1003;
        std::string src_loc = CreateSourceLocation(block_key, "hot_01", true, "abcdefghij");

        MigrationManager::MigrationRequest req;
        req.instance_id = kInstance;
        req.block_key = block_key;
        req.src_location_id = src_loc;
        req.src_storage_name = "hot_01";
        req.dst_storage_name = "cold_01";
        ASSERT_EQ(ErrorCode::EC_OK, mgr.Submit("t", req));
        ASSERT_EQ(40u, get_write_bytes()); // 提交 executor 即计入，累计：30 + 10

        // 破坏源：把源 location 从 SERVING CAS 成 DELETING，模拟 copy 期间源被回收
        auto rc = std::make_shared<RequestContext>("break_source");
        MetaSearcher meta_searcher(meta_manager_->GetMetaIndexer(kInstance));
        std::vector<std::vector<MetaSearcher::LocationCASTask>> cas{
            {MetaSearcher::LocationCASTask{src_loc, CLS_SERVING, CLS_DELETING}}};
        std::vector<std::vector<ErrorCode>> cas_results;
        ASSERT_EQ(ErrorCode::EC_OK, meta_searcher.BatchCASLocationStatus(rc.get(), {block_key}, cas, cas_results));

        // 完成回调：计数已在提交时发生；此处走 source_lost 失败收尾，不再影响计数
        mgr.OnTaskSuccess(kInstance, block_key);
        ASSERT_EQ(40u, get_write_bytes());
        ASSERT_EQ(10u, metrics_registry_->GetCounter("migration.copy_bytes_total").Get()); // 源丢失按失败收尾，不涨
    }
}

// ============ Copy 准入策略：CheckCopyAdmission ============

namespace {

std::shared_ptr<CacheLocation>
MakeLocation(const std::string &id, const std::string &storage_name, CacheLocationStatus status) {
    std::string uri = "dummy://" + storage_name + "/blk?size=8";
    auto loc = std::make_shared<CacheLocation>(
        DataStorageType::DATA_STORAGE_TYPE_DUMMY, 1, std::vector<LocationSpec>{LocationSpec("TP0", uri)});
    loc->set_id(id);
    loc->set_status(status);
    return loc;
}

CacheLocationConstPtr MakeLocationWithSpecs(const std::string &id,
                                            const std::string &storage_name,
                                            CacheLocationStatus status,
                                            const std::vector<std::string> &spec_names) {
    std::vector<LocationSpec> specs;
    specs.reserve(spec_names.size());
    for (const auto &spec_name : spec_names) {
        specs.emplace_back(spec_name, "dummy://" + storage_name + "/blk/" + spec_name + "?size=8");
    }
    auto loc = std::make_shared<CacheLocation>(
        DataStorageType::DATA_STORAGE_TYPE_DUMMY, static_cast<int64_t>(specs.size()), specs);
    loc->set_id(id);
    loc->set_status(status);
    return loc;
}

} // namespace

TEST_F(MigrationManagerTest, TestDispatchSkipsMarkWhenDedupQueryFails) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    mark_query_result_stub::Reset();
    mark_query_result_stub::g_aggregate_ec = EC_ERROR;
    mark_query_result_stub::g_per_key_ecs = {EC_ERROR};
    mark_query_result_stub::g_properties = {{}};
    Stub stub;
    stub.set(ADDR(MetaIndexer, GetProperties), mark_query_result_stub::GetProperties_stub);

    CacheLocationMap loc_map;
    auto src_loc = MakeLocation("loc_src", "hot_01", CLS_SERVING);
    loc_map[src_loc->id()] = src_loc;
    MigrationManager::DispatchBatchParams params;
    params.do_mark = true;
    params.dedup_marks = true;

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_, metrics_registry_);
    mgr.DebugEnableCopySubmissionsForTest();
    const auto result =
        mgr.DispatchMigrationBatch("mark_query_error", kInstance, "hot_01", "cold_01", {1}, {loc_map}, params);

    ASSERT_EQ(0, result.mark_submitted);
    ASSERT_EQ(0u, mgr.GetStats().marks_added);
    ASSERT_EQ(1u, metrics_registry_->GetCounter("migration.mark_query_errors_total").Get());
}

TEST_F(MigrationManagerTest, TestCheckCopyAdmission) {
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    const std::string src = "hot_01";
    const std::string dst = "cold_01";

    // kAccept：源 storage 上有 SERVING 副本，目标 storage 上没有副本。
    {
        CacheLocationMap loc_map;
        auto src_loc = MakeLocation("loc_src", src, CLS_SERVING);
        loc_map[src_loc->id()] = src_loc;
        const auto adm = mgr.CheckCopyAdmission(kInstance, /*block_key*/ 1, loc_map, src, dst);
        ASSERT_EQ(MigrationManager::CopyAdmissionStatus::kAccept, adm.status);
        ASSERT_NE(nullptr, adm.src_location);
        ASSERT_EQ("loc_src", adm.src_location->id());
    }

    // kAlreadyMigrating：block_key 已有活跃 Copy 任务。
    {
        CacheLocationMap loc_map;
        auto src_loc = MakeLocation("loc_src", src, CLS_SERVING);
        loc_map[src_loc->id()] = src_loc;
        mgr.DebugInsertActiveCopyTask(kInstance, /*block_key*/ 2, "loc_dst");
        const auto adm = mgr.CheckCopyAdmission(kInstance, /*block_key*/ 2, loc_map, src, dst);
        ASSERT_EQ(MigrationManager::CopyAdmissionStatus::kAlreadyMigrating, adm.status);
        ASSERT_EQ(nullptr, adm.src_location);
    }

    // kTargetServingExists：目标 storage 已存在 SERVING 副本（即使源也有）。
    {
        CacheLocationMap loc_map;
        auto src_loc = MakeLocation("loc_src", src, CLS_SERVING);
        auto dst_loc = MakeLocation("loc_dst", dst, CLS_SERVING);
        loc_map[src_loc->id()] = src_loc;
        loc_map[dst_loc->id()] = dst_loc;
        const auto adm = mgr.CheckCopyAdmission(kInstance, /*block_key*/ 3, loc_map, src, dst);
        ASSERT_EQ(MigrationManager::CopyAdmissionStatus::kTargetServingExists, adm.status);
        ASSERT_EQ(nullptr, adm.src_location);
    }

    // kTargetWritingExists：目标 storage 上存在 WRITING 副本（可能是其他迁移半成品）。
    {
        CacheLocationMap loc_map;
        auto src_loc = MakeLocation("loc_src", src, CLS_SERVING);
        auto dst_loc = MakeLocation("loc_dst", dst, CLS_WRITING);
        loc_map[src_loc->id()] = src_loc;
        loc_map[dst_loc->id()] = dst_loc;
        const auto adm = mgr.CheckCopyAdmission(kInstance, /*block_key*/ 4, loc_map, src, dst);
        ASSERT_EQ(MigrationManager::CopyAdmissionStatus::kTargetWritingExists, adm.status);
        ASSERT_EQ(nullptr, adm.src_location);
    }

    // kSourceServingNotFound：源 storage 上没有 SERVING 副本（仅 WRITING）。
    {
        CacheLocationMap loc_map;
        auto src_loc = MakeLocation("loc_src", src, CLS_WRITING);
        loc_map[src_loc->id()] = src_loc;
        const auto adm = mgr.CheckCopyAdmission(kInstance, /*block_key*/ 5, loc_map, src, dst);
        ASSERT_EQ(MigrationManager::CopyAdmissionStatus::kSourceServingNotFound, adm.status);
        ASSERT_EQ(nullptr, adm.src_location);
    }
}

TEST_F(MigrationManagerTest, TestCheckCopyAdmissionAllowsPartialTarget) {
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    const std::string src = "hot_01";
    const std::string dst = "cold_01";

    {
        CacheLocationMap loc_map;
        auto src_l1_loc = MakeLocationWithSpecs("loc_src_l1", src, CLS_SERVING, {"tp0_L1", "tp1_L1"});
        auto dst_f0_loc = MakeLocationWithSpecs("loc_dst_f0", dst, CLS_SERVING, {"tp0_F0", "tp1_F0"});
        loc_map[src_l1_loc->id()] = src_l1_loc;
        loc_map[dst_f0_loc->id()] = dst_f0_loc;

        const auto adm = mgr.CheckCopyAdmission(kInstance, /*block_key*/ 6, loc_map, src, dst);
        ASSERT_EQ(MigrationManager::CopyAdmissionStatus::kAccept, adm.status);
        ASSERT_NE(nullptr, adm.src_location);
        ASSERT_EQ("loc_src_l1", adm.src_location->id());
    }

    {
        CacheLocationMap loc_map;
        auto src_l1_loc = MakeLocationWithSpecs("loc_src_l1", src, CLS_SERVING, {"tp0_L1", "tp1_L1"});
        auto dst_l1_loc = MakeLocationWithSpecs("loc_dst_l1", dst, CLS_SERVING, {"tp0_L1", "tp1_L1"});
        loc_map[src_l1_loc->id()] = src_l1_loc;
        loc_map[dst_l1_loc->id()] = dst_l1_loc;

        const auto adm = mgr.CheckCopyAdmission(kInstance, /*block_key*/ 7, loc_map, src, dst);
        ASSERT_EQ(MigrationManager::CopyAdmissionStatus::kTargetServingExists, adm.status);
        ASSERT_EQ(nullptr, adm.src_location);
    }
}

TEST_F(MigrationManagerTest, TestCheckCopyAdmissionTriesNextSourceLocation) {
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    const std::string src = "hot_01";
    const std::string dst = "cold_01";

    CacheLocationMap loc_map;
    auto src_f0_loc = MakeLocationWithSpecs("loc_src_f0", src, CLS_SERVING, {"tp0_F0", "tp1_F0"});
    auto src_l1_loc = MakeLocationWithSpecs("loc_src_l1", src, CLS_SERVING, {"tp0_L1", "tp1_L1"});
    auto dst_f0_loc = MakeLocationWithSpecs("loc_dst_f0", dst, CLS_SERVING, {"tp0_F0", "tp1_F0"});
    loc_map[src_f0_loc->id()] = src_f0_loc;
    loc_map[src_l1_loc->id()] = src_l1_loc;
    loc_map[dst_f0_loc->id()] = dst_f0_loc;

    const auto adm = mgr.CheckCopyAdmission(kInstance, /*block_key*/ 8, loc_map, src, dst);
    ASSERT_EQ(MigrationManager::CopyAdmissionStatus::kAccept, adm.status);
    ASSERT_NE(nullptr, adm.src_location);
    ASSERT_EQ("loc_src_l1", adm.src_location->id());
}

TEST_F(MigrationManagerTest, TestMarkAndBothFallbackWithoutCopyAdmission) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "mark_admission_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "mark_admission_cold/"));

    struct Case {
        bool do_copy;
        bool do_mark;
        size_t slots;
    };
    const std::vector<Case> cases{{false, true, 1}, {true, true, 0}, {true, true, 1}, {true, false, 1}};
    int64_t block_key = 8300;
    for (const auto &test_case : cases) {
        SCOPED_TRACE(block_key);
        const auto source_id = CreateSourceLocation(block_key, "hot_01", false, "data");
        const auto source = GetLocation(block_key, source_id);
        ASSERT_NE(nullptr, source);
        MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
        mgr.DebugEnableCopySubmissionsForTest();

        MigrationManager::DispatchBatchParams params;
        params.do_copy = test_case.do_copy;
        params.do_mark = test_case.do_mark;
        params.max_copy_slots = test_case.slots;
        params.dedup_marks = true;
        // A fresh Copy attempt is rejected by the atomic group concurrency gate.
        params.copy_limit = {"mark-fallback-group", 0};
        CacheLocationMap locations{{source->id(), source}};
        const auto result = mgr.DispatchMigrationBatch(
            "mark_admission", kInstance, "hot_01", "cold_01", {block_key}, {locations}, params);

        EXPECT_EQ(0, result.copy_submitted);
        EXPECT_EQ(test_case.do_copy && test_case.slots > 0 ? 1 : 0, result.copy_failed);
        EXPECT_EQ(test_case.do_mark ? 1 : 0, result.mark_submitted);
        EXPECT_EQ(test_case.do_mark ? "cold_01" : "", GetRawTieredWriteTarget(block_key));
        EXPECT_EQ(1u, LocationCount(block_key));
        EXPECT_FALSE(mgr.HasMigrationTask(kInstance, block_key));
        ++block_key;
    }
}

TEST_F(MigrationManagerTest, TestMarkAdmissionStillRejectsInvalidStructure) {
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    auto source = MakeLocation("source", "hot_01", CLS_SERVING);
    CacheLocationMap locations{{source->id(), source}};

    mgr.DebugInsertActiveCopyTask(kInstance, 1, "active_target");
    EXPECT_EQ(MigrationManager::CopyAdmissionStatus::kAlreadyMigrating,
              mgr.CheckCopyAdmission(kInstance, 1, locations, "hot_01", "cold_01").status);
    EXPECT_EQ(MigrationManager::CopyAdmissionStatus::kSourceServingNotFound,
              mgr.CheckCopyAdmission(kInstance, 2, {}, "hot_01", "cold_01").status);
    locations["target"] = MakeLocation("target", "cold_01", CLS_SERVING);
    EXPECT_EQ(MigrationManager::CopyAdmissionStatus::kTargetServingExists,
              mgr.CheckCopyAdmission(kInstance, 2, locations, "hot_01", "cold_01").status);
    locations["target"] = MakeLocation("target", "cold_01", CLS_WRITING);
    EXPECT_EQ(MigrationManager::CopyAdmissionStatus::kTargetWritingExists,
              mgr.CheckCopyAdmission(kInstance, 2, locations, "hot_01", "cold_01").status);
}

TEST_F(MigrationManagerTest, TestBothMarkFallbackPreservesDedupAndReadErrors) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "mark_fallback_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "mark_fallback_cold/"));
    int64_t block_key = 8400;
    for (bool read_error : {false, true}) {
        SCOPED_TRACE(block_key);
        const auto source_id = CreateSourceLocation(block_key, "hot_01", false, "data");
        const auto source = GetLocation(block_key, source_id);
        ASSERT_NE(nullptr, source);
        SetRawMark(block_key, "existing_target", std::to_string(TimestampUtil::GetCurrentTimeMs() + 60000));

        MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
        mgr.DebugEnableCopySubmissionsForTest();
        MigrationManager::DispatchBatchParams params;
        params.do_copy = true;
        params.do_mark = true;
        params.dedup_marks = true;
        // A fresh Copy rejection must not bypass MARK deduplication or a failed read.
        params.copy_limit = {"mark-fallback-group", 0};
        CacheLocationMap locations{{source->id(), source}};
        {
            Stub stub;
            if (read_error) {
                mark_query_result_stub::Reset();
                mark_query_result_stub::g_aggregate_ec = EC_ERROR;
                mark_query_result_stub::g_per_key_ecs = {EC_ERROR};
                mark_query_result_stub::g_properties = {{}};
                stub.set(ADDR(MetaIndexer, GetProperties), mark_query_result_stub::GetProperties_stub);
            }
            const auto result = mgr.DispatchMigrationBatch(
                "mark_fallback", kInstance, "hot_01", "cold_01", {block_key}, {locations}, params);
            EXPECT_EQ(0, result.copy_submitted);
            EXPECT_EQ(1, result.copy_failed);
            EXPECT_EQ(0, result.mark_submitted);
        }
        EXPECT_EQ("existing_target", GetRawTieredWriteTarget(block_key));
        EXPECT_EQ(0u, mgr.GetStats().marks_added);
        ++block_key;
    }
}

TEST_F(MigrationManagerTest, TestAsyncAdmissionBoundsInflightBytes) {
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    MigrationManager::MigrationRequest request;
    request.instance_group_name = "inflight-reservation-group";
    request.async_operation_id = "inflight-reservation-1";
    request.copy_execution_mode = MigrationCopyExecutionMode::ASYNC_REQUIRED;
    request.copy_max_inflight_bytes = 200;

    ASSERT_TRUE(mgr.ReserveAsyncCopyCredit(request, 100));

    request.async_operation_id = "inflight-reservation-too-large";
    EXPECT_FALSE(mgr.ReserveAsyncCopyCredit(request, 101));

    request.async_operation_id = "inflight-reservation-2";
    ASSERT_TRUE(mgr.ReserveAsyncCopyCredit(request, 100));

    request.async_operation_id = "inflight-reservation-3";
    EXPECT_FALSE(mgr.ReserveAsyncCopyCredit(request, 1));

    const auto stats = mgr.GetStats();
    EXPECT_EQ(2u, stats.async_copy_inflight_operations);
    EXPECT_EQ(200u, stats.async_copy_inflight_bytes);
}

TEST_F(MigrationManagerTest, TestDefaultAsyncConcurrencyLimitAndCompletionRefill) {
    // 1024 * 256 MiB = 256 GiB: concurrency binds while the byte budget still has room.
    CheckDefaultAsyncCopyAdmission(256ULL * 1024 * 1024, 1024);
}

TEST_F(MigrationManagerTest, TestDefaultAsyncByteLimitAndCompletionRefill) {
    // 32 * 32 GiB = 1 TiB: bytes bind while most operation slots remain.
    CheckDefaultAsyncCopyAdmission(32ULL * 1024 * 1024 * 1024, 32, /*check_mode_switch=*/true);
}

TEST_F(MigrationManagerTest, TestBatchByteRejectionDoesNotConsumeRemainingConcurrencySlot) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "byte_slot_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "byte_slot_cold/"));
    constexpr uint64_t kMiB = 1024 * 1024;
    // First with an empty group, then with an existing 40 MiB operation that
    // leaves 60 MiB of byte credit and exactly one concurrency slot available.
    for (bool has_existing_copy : {false, true}) {
        SCOPED_TRACE(has_existing_copy);
        const int64_t first_key = has_existing_copy ? 8600 : 8500;
        const auto existing = MakeSizedAsyncMigrationRequest(first_key, 40 * kMiB);
        const auto large = MakeSizedAsyncMigrationRequest(first_key + 1, (has_existing_copy ? 80 : 128) * kMiB);
        const auto small = MakeSizedAsyncMigrationRequest(first_key + 2, (has_existing_copy ? 32 : 64) * kMiB);
        const MigrationManager::CopyConcurrencyLimit limit{"byte-slot-group", has_existing_copy ? 2u : 1u};

        preparing_reservation_stub::Reset();
        async_admission_stub::Reset();
        Stub stub;
        stub.set(ADDR(DataStorageManager, SupportsAsyncCopy), async_admission_stub::SupportsAsyncCopy_stub);
        stub.set(ADDR(DataStorageManager, Create), preparing_reservation_stub::Create_stub);
        stub.set(ADDR(SchedulePlanExecutor, SubmitAsyncCopy), async_admission_stub::SubmitAsyncCopy_stub);
        MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
        mgr.DebugEnableCopySubmissionsForTest();
        if (has_existing_copy) {
            ASSERT_EQ(std::vector<ErrorCode>({EC_OK}), mgr.BatchSubmit("existing", {existing}, limit));
        }

        const auto results = mgr.BatchSubmit("byte_slots", {large, small, small}, limit);
        EXPECT_EQ(std::vector<ErrorCode>({EC_OUT_OF_LIMIT, EC_OK, EC_EXIST}), results);
        EXPECT_FALSE(mgr.HasMigrationTask(kInstance, large.block_key));
        EXPECT_TRUE(mgr.HasMigrationTask(kInstance, small.block_key));
        EXPECT_EQ(has_existing_copy ? 2u : 1u, mgr.ActiveTaskCount());
        EXPECT_EQ(has_existing_copy ? 2 : 1, preparing_reservation_stub::g_create_calls);
        for (const auto count : preparing_reservation_stub::g_create_key_counts) {
            EXPECT_EQ(1u, count);
        }
        ASSERT_EQ(has_existing_copy ? 2u : 1u, async_admission_stub::g_submitted_blocks.size());
        EXPECT_EQ(small.block_key, async_admission_stub::g_submitted_blocks.back());
        EXPECT_EQ((has_existing_copy ? 72 : 64) * kMiB, mgr.GetStats().async_copy_inflight_bytes);
        EXPECT_EQ(has_existing_copy ? 2u : 1u, mgr.GetStats().async_copy_inflight_operations);
    }
}

TEST_F(MigrationManagerTest, TestDispatchContinuesAfterByteRejectionWithoutExceedingGroupLimits) {
    CheckDispatchByteAdmission(false);
}

TEST_F(MigrationManagerTest, TestAsyncMigrationPrepareContinuesAfterByteRejectionWithoutExceedingGroupLimits) {
    CheckDispatchByteAdmission(true);
}

TEST_F(MigrationManagerTest, TestDispatchWithoutGroupHardLimitStillHonorsSoftSlotCap) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "soft_slot_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "soft_slot_cold/"));
    const auto first = MakeSizedAsyncMigrationRequest(8801, 32 * 1024 * 1024);
    const auto second = MakeSizedAsyncMigrationRequest(8802, 32 * 1024 * 1024);
    preparing_reservation_stub::Reset();
    async_admission_stub::Reset();
    Stub stub;
    stub.set(ADDR(DataStorageManager, SupportsAsyncCopy), async_admission_stub::SupportsAsyncCopy_stub);
    stub.set(ADDR(DataStorageManager, Create), preparing_reservation_stub::Create_stub);
    stub.set(ADDR(SchedulePlanExecutor, SubmitAsyncCopy), async_admission_stub::SubmitAsyncCopy_stub);
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    MigrationManager::DispatchBatchParams params;
    params.do_copy = true;
    params.do_mark = true;
    params.max_copy_slots = 1;
    params.copy_limit = {"byte-slot-group", SIZE_MAX};
    ASSERT_FALSE(params.copy_limit.enabled());
    params.copy_execution_mode = MigrationCopyExecutionMode::ASYNC_REQUIRED;
    params.copy_max_inflight_bytes = 100 * 1024 * 1024;
    const auto source1 = GetLocation(first.block_key, first.src_location_id);
    const auto source2 = GetLocation(second.block_key, second.src_location_id);
    ASSERT_NE(nullptr, source1);
    ASSERT_NE(nullptr, source2);
    const auto result = mgr.DispatchMigrationBatch("soft_slot",
                                                   kInstance,
                                                   "hot_01",
                                                   "cold_01",
                                                   {first.block_key, second.block_key},
                                                   {{{source1->id(), source1}}, {{source2->id(), source2}}},
                                                   params);
    EXPECT_EQ(1, result.copy_submitted);
    EXPECT_EQ(0, result.copy_failed);
    EXPECT_EQ(1, result.mark_submitted);
    EXPECT_EQ(std::vector<int64_t>({first.block_key}), async_admission_stub::g_submitted_blocks);
    EXPECT_EQ(1u, mgr.ActiveTaskCount());
    EXPECT_EQ("", GetRawTieredWriteTarget(first.block_key));
    EXPECT_EQ("cold_01", GetRawTieredWriteTarget(second.block_key));
}

TEST_F(MigrationManagerTest, TestCancelAndCompletionHaveExactlyOneTerminalOwner) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "async_race_cold/"));
    constexpr int64_t block_key = 871;

    MetaSearcher searcher(meta_manager_->GetMetaIndexer(kInstance));
    auto rc = std::make_shared<RequestContext>("async_cancel_completion_race");
    auto target =
        std::make_shared<CacheLocation>(DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                        1,
                                        std::vector<LocationSpec>{LocationSpec("TP0", "dummy://cold_01/race?size=7")});
    std::vector<std::string> target_ids;
    ASSERT_EQ(EC_OK, BatchAddLocationForTest(&searcher, rc.get(), {block_key}, {target}, target_ids));

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    MigrationManager::CopyTaskContext ctx;
    ctx.instance_group_name = "group-race";
    ctx.instance_id = kInstance;
    ctx.block_key = block_key;
    ctx.src_location_id = "source-race";
    ctx.src_create_time = 1;
    ctx.src_storage_name = "hot_01";
    ctx.dst_storage_name = "cold_01";
    ctx.dst_location_id = target_ids[0];
    ctx.copy_execution_mode = MigrationCopyExecutionMode::ASYNC_REQUIRED;
    ctx.async_operation_id = "async-operation-race";
    ctx.async_credit_active = true;
    ctx.total_bytes = 7;
    ctx.submit_time = std::chrono::steady_clock::now();
    ctx.state = MigrationManager::CopyTaskState::kRunning;
    {
        std::lock_guard<std::mutex> lock(mgr.task_mutex_);
        ASSERT_TRUE(mgr.InsertActiveTaskLocked(ctx));
    }
    MigrationManager::MigrationRequest credit;
    credit.instance_group_name = ctx.instance_group_name;
    credit.async_operation_id = ctx.async_operation_id;
    credit.copy_execution_mode = MigrationCopyExecutionMode::ASYNC_REQUIRED;
    credit.copy_max_inflight_bytes = ctx.total_bytes;
    ASSERT_TRUE(mgr.ReserveAsyncCopyCredit(credit, ctx.total_bytes));

    Stub stub;
    cleanup_submission_stub::Install(stub);
    std::atomic<int> ready{0};
    auto cancel = std::async(std::launch::async, [&]() {
        ready.fetch_add(1, std::memory_order_release);
        return mgr.Cancel(kInstance, block_key);
    });
    auto completion = std::async(std::launch::async, [&]() {
        ready.fetch_add(1, std::memory_order_release);
        return mgr.OnTaskFailed(kInstance, block_key, EC_ERROR);
    });
    while (ready.load(std::memory_order_acquire) != 2) {
        std::this_thread::yield();
    }

    const ErrorCode cancel_result = cancel.get();
    EXPECT_TRUE(cancel_result == EC_OK || cancel_result == EC_EXIST || cancel_result == EC_NOENT);
    completion.get();
    EXPECT_FALSE(mgr.HasMigrationTask(kInstance, block_key));
    const auto stats = mgr.GetStats();
    EXPECT_EQ(1u, stats.copy_failed + stats.copy_cancelled);
    EXPECT_EQ(0u, stats.async_copy_inflight_operations);

    mgr.OnTaskFailed(kInstance, block_key, EC_ERROR);
    mgr.OnTaskSuccess(kInstance, block_key);
    EXPECT_EQ(1u, cleanup_submission_stub::requests.size());
}

TEST_F(MigrationManagerTest, TestPromotionSyncFailureEndsMonitorTaskAndPreservesBothCopies) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "async_sync_failure_hot/"));
    constexpr int64_t block_key = 872;
    const std::string source_id = CreateSourceLocation(block_key, "hot_01", false, "payload");
    const auto source = GetLocation(block_key, source_id);
    ASSERT_TRUE(source);

    MetaSearcher searcher(meta_manager_->GetMetaIndexer(kInstance));
    auto rc = std::make_shared<RequestContext>("async_promotion_sync_failure");
    auto target = std::make_shared<CacheLocation>(
        DataStorageType::DATA_STORAGE_TYPE_DUMMY,
        1,
        std::vector<LocationSpec>{LocationSpec("TP0", "dummy://cold/sync-failure?size=7")});
    std::vector<std::string> target_ids;
    ASSERT_EQ(EC_OK, BatchAddLocationForTest(&searcher, rc.get(), {block_key}, {target}, target_ids));

    auto event_manager = std::make_shared<EventManager>();
    ASSERT_TRUE(event_manager->Init());
    auto publisher = std::make_shared<CaptureEventPublisher>();
    ASSERT_TRUE(event_manager->RegisterPublisher("capture", publisher));
    MigrationManager mgr(
        schedule_plan_executor_, meta_manager_, data_storage_manager_, metrics_registry_, event_manager);
    MigrationManager::CopyTaskContext ctx;
    ctx.instance_group_name = "group-sync-failure";
    ctx.instance_id = kInstance;
    ctx.block_key = block_key;
    ctx.src_location_id = source_id;
    ctx.src_create_time = source->create_time();
    ctx.src_storage_name = "hot_01";
    ctx.dst_storage_name = "cold_01";
    ctx.dst_location_id = target_ids[0];
    ctx.retention = MigrationRetention::MIGRATION_RETENTION_DELETE_SOURCE;
    ctx.copy_execution_mode = MigrationCopyExecutionMode::ASYNC_REQUIRED;
    ctx.async_operation_id = "async-operation-sync-failure";
    ctx.async_credit_active = true;
    ctx.total_bytes = 7;
    ctx.submit_time = std::chrono::steady_clock::now();
    ctx.state = MigrationManager::CopyTaskState::kRunning;
    ctx.mark_target = "cold_01";
    ctx.mark_deadline_ms = TimestampUtil::GetCurrentTimeMs() + 60000;
    SetRawMark(block_key, ctx.mark_target, std::to_string(ctx.mark_deadline_ms));
    {
        std::lock_guard<std::mutex> lock(mgr.task_mutex_);
        ASSERT_TRUE(mgr.InsertActiveTaskLocked(ctx));
    }
    MigrationManager::MigrationRequest credit;
    credit.instance_group_name = ctx.instance_group_name;
    credit.async_operation_id = ctx.async_operation_id;
    credit.copy_execution_mode = MigrationCopyExecutionMode::ASYNC_REQUIRED;
    credit.copy_max_inflight_bytes = ctx.total_bytes;
    ASSERT_TRUE(mgr.ReserveAsyncCopyCredit(credit, ctx.total_bytes));

    CacheLocationCopyRequest copy_request;
    const auto ready = mgr.AttachCopyReadiness(copy_request);
    std::promise<PlanExecuteResult> completion;
    Stub stub;
    cleanup_submission_stub::Install(stub);
    g_promotion_sync_call_count.store(0, std::memory_order_release);
    stub.set(ADDR(MetaIndexer, Sync), FailFirstPromotionSyncStub);
    mgr.Start();
    mgr.RecordCopySubmission(ctx, "promotion_sync_failure");
    mgr.RegisterCopyCompletion(ready, ctx, completion.get_future());
    completion.set_value(PlanExecuteResult{EC_OK, ""});
    copy_request.on_ready();
    const bool completed = WaitFor([&]() { return mgr.GetStats().copy_failed == 1; });
    // Leave the monitor running beyond the former promotion retry interval.
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    EXPECT_FALSE(mgr.HasMigrationTask(kInstance, block_key));
    EXPECT_EQ(0u, mgr.GetStats().async_copy_inflight_operations);
    EXPECT_EQ(0u, mgr.GetStats().async_copy_inflight_bytes);
    {
        std::lock_guard lock(mgr.monitor_->mutex);
        EXPECT_TRUE(mgr.monitor_->pending_copies.empty());
        EXPECT_TRUE(mgr.monitor_->ready_copies.empty());
    }
    mgr.Stop();
    ASSERT_TRUE(completed);
    EXPECT_EQ(1, g_promotion_sync_call_count.load());
    EXPECT_FALSE(mgr.HasMigrationTask(kInstance, block_key));
    EXPECT_EQ(CLS_SERVING, GetLocationStatus(block_key, target_ids[0]));
    EXPECT_EQ(CLS_SERVING, GetLocationStatus(block_key, source_id));
    EXPECT_EQ("cold_01", GetRawTieredWriteTarget(block_key));
    EXPECT_TRUE(cleanup_submission_stub::requests.empty());
    const auto stats = mgr.GetStats();
    EXPECT_EQ(1u, stats.copy_submitted);
    EXPECT_EQ(0u, stats.copy_completed);
    EXPECT_EQ(1u, stats.copy_failed);
    EXPECT_EQ(0u, stats.async_copy_unknown);
    EXPECT_EQ(0u, stats.async_copy_inflight_operations);
    EXPECT_EQ(0u, stats.async_copy_inflight_bytes);
    EXPECT_EQ(1u, metrics_registry_->GetCounter("migration.tasks_completed_total", {{"status", "failed"}}).Get());
    ASSERT_EQ(2u, publisher->events.size());
    EXPECT_EQ("MigrationSubmitted", publisher->events[0]->event_type());
    EXPECT_EQ("MigrationCompleted", publisher->events[1]->event_type());
    EXPECT_NE(std::string::npos, publisher->events[1]->ToJsonString().find("promotion_sync_unconfirmed"));

    mgr.OnTaskSuccess(kInstance, block_key);
    mgr.OnTaskFailed(kInstance, block_key, EC_ERROR);
    mgr.OnTaskUnknown(kInstance, block_key, "late_callback");
    EXPECT_EQ(1, g_promotion_sync_call_count.load());
    EXPECT_TRUE(cleanup_submission_stub::requests.empty());
    EXPECT_EQ(2u, publisher->events.size());
    EXPECT_EQ(1u, mgr.GetStats().copy_failed);
    EXPECT_EQ(0u, mgr.GetStats().copy_completed);
    EXPECT_EQ(0u, mgr.GetStats().async_copy_unknown);
}

TEST_F(MigrationManagerTest, TestUnknownSubmitsTargetCleanupOnceWithoutDeletingSource) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "unknown_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "unknown_cold/"));
    constexpr int64_t block_key = 873;
    const auto source_id = CreateSourceLocation(block_key, "hot_01", true, "payload");
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    MigrationManager::MigrationRequest request;
    request.instance_id = kInstance;
    request.block_key = block_key;
    request.src_location_id = source_id;
    request.src_storage_name = "hot_01";
    request.dst_storage_name = "cold_01";
    ASSERT_EQ(EC_OK, mgr.Submit("unknown_cleanup", request));
    const auto target_id = mgr.GetActiveTaskDstLocation(kInstance, block_key);
    {
        std::lock_guard<std::mutex> lock(mgr.task_mutex_);
        mgr.active_tasks_by_instance_[kInstance][block_key].copy_execution_mode =
            MigrationCopyExecutionMode::ASYNC_REQUIRED;
    }
    Stub stub;
    cleanup_submission_stub::Install(stub);
    mgr.OnTaskUnknown(kInstance, block_key, "remote_state_unknown");
    mgr.OnTaskUnknown(kInstance, block_key, "duplicate_callback");
    EXPECT_FALSE(mgr.HasMigrationTask(kInstance, block_key));
    EXPECT_EQ(1u, mgr.GetStats().copy_failed);
    EXPECT_EQ(1u, mgr.GetStats().async_copy_unknown);
    ASSERT_EQ(1u, cleanup_submission_stub::requests.size());
    EXPECT_EQ((KeyVector{block_key}), cleanup_submission_stub::requests.front().block_keys);
    EXPECT_EQ((std::vector<std::vector<std::string>>{{target_id}}),
              cleanup_submission_stub::requests.front().location_ids);
    EXPECT_EQ(CLS_SERVING, GetLocationStatus(block_key, source_id));
}

TEST_F(MigrationManagerTest, TestRejectedCleanupEnqueueEndsCopyWithoutResubmission) {
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    MigrationManager::CopyTaskContext ctx;
    ctx.instance_id = kInstance;
    ctx.block_key = 881;
    ctx.dst_location_id = "rejected-cleanup-target";
    ctx.dst_storage_name = "cold_01";
    ctx.copy_execution_mode = MigrationCopyExecutionMode::ASYNC_REQUIRED;
    ctx.submit_time = std::chrono::steady_clock::now();
    ASSERT_TRUE(mgr.InsertActiveTaskLocked(ctx));
    Stub stub;
    cleanup_submission_stub::Install(stub, false);
    mgr.Start();
    mgr.OnTaskFailed(kInstance, ctx.block_key, EC_ERROR);
    mgr.OnTaskFailed(kInstance, ctx.block_key, EC_ERROR);
    mgr.OnTaskUnknown(kInstance, ctx.block_key, "late_callback");
    mgr.Stop();
    EXPECT_EQ(1u, cleanup_submission_stub::requests.size());
    EXPECT_EQ(0u, mgr.ActiveTaskCount());
    EXPECT_EQ(1u, mgr.GetStats().copy_failed);
    EXPECT_EQ(0u, mgr.GetStats().async_copy_unknown);
}

TEST_F(MigrationManagerTest, TestStopDiscardsOldCompletionWithoutRecoveryOrPromotion) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "stop_async_cold/"));
    constexpr int64_t block_key = 874;
    MetaSearcher searcher(meta_manager_->GetMetaIndexer(kInstance));
    RequestContext rc("stop_async_copy");
    auto target =
        std::make_shared<CacheLocation>(DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                        1,
                                        std::vector<LocationSpec>{LocationSpec("TP0", "dummy://cold_01/stop?size=7")});
    std::vector<std::string> target_ids;
    ASSERT_EQ(EC_OK, BatchAddLocationForTest(&searcher, &rc, {block_key}, {target}, target_ids));
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.Start();
    MigrationManager::CopyTaskContext ctx;
    ctx.instance_group_name = "stop-group";
    ctx.instance_id = kInstance;
    ctx.block_key = block_key;
    ctx.dst_storage_name = "cold_01";
    ctx.dst_location_id = target_ids[0];
    ctx.copy_execution_mode = MigrationCopyExecutionMode::ASYNC_REQUIRED;
    ctx.async_operation_id = "old-leader-operation";
    ctx.async_credit_active = true;
    ctx.total_bytes = 7;
    ctx.submit_time = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lock(mgr.task_mutex_);
        ASSERT_TRUE(mgr.InsertActiveTaskLocked(ctx));
    }
    MigrationManager::MigrationRequest credit;
    credit.instance_group_name = ctx.instance_group_name;
    credit.async_operation_id = ctx.async_operation_id;
    credit.copy_execution_mode = MigrationCopyExecutionMode::ASYNC_REQUIRED;
    credit.copy_max_inflight_bytes = ctx.total_bytes;
    ASSERT_TRUE(mgr.ReserveAsyncCopyCredit(credit, ctx.total_bytes));
    CacheLocationCopyRequest copy_request;
    const auto ready = mgr.AttachCopyReadiness(copy_request);
    std::promise<PlanExecuteResult> completion;
    mgr.RegisterCopyCompletion(ready, ctx, completion.get_future());
    mgr.Stop();
    EXPECT_EQ(0u, mgr.GetStats().async_copy_inflight_operations);
    EXPECT_EQ(CLS_WRITING, GetLocationStatus(block_key, target_ids[0]));
    mgr.Start();
    EXPECT_FALSE(mgr.HasMigrationTask(kInstance, block_key));
    {
        std::lock_guard lock(mgr.task_mutex_);
        ASSERT_TRUE(mgr.InsertActiveTaskLocked(ctx));
    }
    completion.set_value(PlanExecuteResult{EC_OK, ""});
    copy_request.on_ready();
    {
        std::lock_guard lock(mgr.monitor_->mutex);
        EXPECT_TRUE(mgr.monitor_->pending_copies.empty());
        EXPECT_TRUE(mgr.monitor_->ready_copies.empty());
    }
    EXPECT_TRUE(mgr.HasMigrationTask(kInstance, block_key));
    mgr.Stop();
    EXPECT_EQ(0u, mgr.GetStats().copy_completed);
    EXPECT_EQ(0u, mgr.GetStats().copy_failed);
    EXPECT_EQ(CLS_WRITING, GetLocationStatus(block_key, target_ids[0]));
}

TEST_F(MigrationManagerTest, TestCheckCopyAdmissionUnionCoverage) {
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    const std::string src = "hot_01";
    const std::string dst = "cold_01";

    // source 含 tp0, tp1；cold 上 loc_a(tp0, SERVING) + loc_b(tp1, SERVING) 联合覆盖。
    {
        CacheLocationMap loc_map;
        auto src_loc = MakeLocationWithSpecs("loc_src", src, CLS_SERVING, {"tp0", "tp1"});
        auto dst_a = MakeLocationWithSpecs("loc_dst_a", dst, CLS_SERVING, {"tp0"});
        auto dst_b = MakeLocationWithSpecs("loc_dst_b", dst, CLS_SERVING, {"tp1"});
        loc_map[src_loc->id()] = src_loc;
        loc_map[dst_a->id()] = dst_a;
        loc_map[dst_b->id()] = dst_b;
        const auto adm = mgr.CheckCopyAdmission(kInstance, 9, loc_map, src, dst);
        ASSERT_EQ(MigrationManager::CopyAdmissionStatus::kTargetServingExists, adm.status);
    }
    // WRITING 联合覆盖 → kTargetWritingExists
    {
        CacheLocationMap loc_map;
        auto src_loc = MakeLocationWithSpecs("loc_src", src, CLS_SERVING, {"tp0", "tp1"});
        auto dst_a = MakeLocationWithSpecs("loc_dst_a", dst, CLS_WRITING, {"tp0"});
        auto dst_b = MakeLocationWithSpecs("loc_dst_b", dst, CLS_WRITING, {"tp1"});
        loc_map[src_loc->id()] = src_loc;
        loc_map[dst_a->id()] = dst_a;
        loc_map[dst_b->id()] = dst_b;
        const auto adm = mgr.CheckCopyAdmission(kInstance, 10, loc_map, src, dst);
        ASSERT_EQ(MigrationManager::CopyAdmissionStatus::kTargetWritingExists, adm.status);
    }
    // 混合：tp0 SERVING + tp1 WRITING → kTargetWritingExists（SERVING∪WRITING 联合覆盖）
    {
        CacheLocationMap loc_map;
        auto src_loc = MakeLocationWithSpecs("loc_src", src, CLS_SERVING, {"tp0", "tp1"});
        auto dst_a = MakeLocationWithSpecs("loc_dst_a", dst, CLS_SERVING, {"tp0"});
        auto dst_b = MakeLocationWithSpecs("loc_dst_b", dst, CLS_WRITING, {"tp1"});
        loc_map[src_loc->id()] = src_loc;
        loc_map[dst_a->id()] = dst_a;
        loc_map[dst_b->id()] = dst_b;
        const auto adm = mgr.CheckCopyAdmission(kInstance, 11, loc_map, src, dst);
        ASSERT_EQ(MigrationManager::CopyAdmissionStatus::kTargetWritingExists, adm.status);
    }
    // 部分覆盖（只有 tp0，缺 tp1）→ 仍 kAccept
    {
        CacheLocationMap loc_map;
        auto src_loc = MakeLocationWithSpecs("loc_src", src, CLS_SERVING, {"tp0", "tp1"});
        auto dst_a = MakeLocationWithSpecs("loc_dst_a", dst, CLS_SERVING, {"tp0"});
        loc_map[src_loc->id()] = src_loc;
        loc_map[dst_a->id()] = dst_a;
        const auto adm = mgr.CheckCopyAdmission(kInstance, 12, loc_map, src, dst);
        ASSERT_EQ(MigrationManager::CopyAdmissionStatus::kAccept, adm.status);
    }
}

TEST_F(MigrationManagerTest, TestActiveTasksScopedByInstance) {
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    const std::string other_instance = "other_instance";
    const std::string third_instance = "third_instance";
    const int64_t block_key = 2001;

    mgr.DebugInsertActiveCopyTask(kInstance, block_key, "loc_dst_a");
    ASSERT_TRUE(mgr.HasMigrationTask(kInstance, block_key));
    ASSERT_FALSE(mgr.HasMigrationTask(other_instance, block_key));
    ASSERT_EQ("loc_dst_a", mgr.GetActiveTaskDstLocation(kInstance, block_key));
    ASSERT_EQ("", mgr.GetActiveTaskDstLocation(other_instance, block_key));

    mgr.DebugInsertActiveCopyTask(other_instance, block_key, "loc_dst_b");
    ASSERT_TRUE(mgr.HasMigrationTask(kInstance, block_key));
    ASSERT_TRUE(mgr.HasMigrationTask(other_instance, block_key));
    ASSERT_EQ("loc_dst_a", mgr.GetActiveTaskDstLocation(kInstance, block_key));
    ASSERT_EQ("loc_dst_b", mgr.GetActiveTaskDstLocation(other_instance, block_key));
    ASSERT_EQ(2u, mgr.ActiveTaskCount());

    CacheLocationMap loc_map;
    auto src_loc = MakeLocation("loc_src", "hot_01", CLS_SERVING);
    loc_map[src_loc->id()] = src_loc;
    const auto same_instance_adm = mgr.CheckCopyAdmission(kInstance, block_key, loc_map, "hot_01", "cold_01");
    ASSERT_EQ(MigrationManager::CopyAdmissionStatus::kAlreadyMigrating, same_instance_adm.status);
    const auto third_instance_adm = mgr.CheckCopyAdmission(third_instance, block_key, loc_map, "hot_01", "cold_01");
    ASSERT_EQ(MigrationManager::CopyAdmissionStatus::kAccept, third_instance_adm.status);
}

// Stop 必须清空活跃任务表，否则 Leader 重新 Start 后这些 stale 条目会让对应 block
// 永远卡在 HasMigrationTask=true、目标 WRITING location 永远被 HasActiveCopyTargetLocation 保护。
TEST_F(MigrationManagerTest, TestStopDropsActiveTasks) {
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.Start();

    mgr.DebugInsertActiveCopyTask(kInstance, /*block_key*/ 1001, "loc_dst_a");
    mgr.DebugInsertActiveCopyTask(kInstance, /*block_key*/ 1002, "loc_dst_b");
    ASSERT_TRUE(mgr.HasMigrationTask(kInstance, 1001));
    ASSERT_TRUE(mgr.HasActiveCopyTargetLocation(kInstance, 1001, "loc_dst_a"));
    ASSERT_EQ(2u, mgr.ActiveTaskCount());

    mgr.Stop();

    ASSERT_FALSE(mgr.HasMigrationTask(kInstance, 1001));
    ASSERT_FALSE(mgr.HasMigrationTask(kInstance, 1002));
    ASSERT_FALSE(mgr.HasActiveCopyTargetLocation(kInstance, 1001, "loc_dst_a"));
    ASSERT_FALSE(mgr.HasActiveCopyTargetLocation(kInstance, 1002, "loc_dst_b"));
    ASSERT_EQ(0u, mgr.ActiveTaskCount());

    // 重新 Start 后这些 block_key 应该可以再次被识别为"无活跃任务"。
    mgr.Start();
    ASSERT_FALSE(mgr.HasMigrationTask(kInstance, 1001));
    ASSERT_EQ(0u, mgr.ActiveTaskCount());
    mgr.Stop();
}

TEST_F(MigrationManagerTest, TestGetActiveBlockKeysForInstance) {
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    const std::string other_instance = "other_instance";

    // 空 instance → 空列表
    ASSERT_TRUE(mgr.GetActiveBlockKeysForInstance(kInstance).empty());

    mgr.DebugInsertActiveCopyTask(kInstance, 1001, "loc_a");
    mgr.DebugInsertActiveCopyTask(kInstance, 1002, "loc_b");
    mgr.DebugInsertActiveCopyTask(other_instance, 2001, "loc_c");

    auto keys = mgr.GetActiveBlockKeysForInstance(kInstance);
    ASSERT_EQ(2u, keys.size());
    std::sort(keys.begin(), keys.end());
    ASSERT_EQ(1001, keys[0]);
    ASSERT_EQ(1002, keys[1]);

    // other_instance 独立
    auto other_keys = mgr.GetActiveBlockKeysForInstance(other_instance);
    ASSERT_EQ(1u, other_keys.size());
    ASSERT_EQ(2001, other_keys[0]);

    // 不存在的 instance → 空列表
    ASSERT_TRUE(mgr.GetActiveBlockKeysForInstance("no_such").empty());
}

// BatchCancel + GetActiveBlockKeysForInstance 配合实现 drain：
// cancel 后 copy 完成回调清理活跃任务，block keys 列表变空。
TEST_F(MigrationManagerTest, TestDrainInstanceViaBatchCancelAndPoll) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "drain_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "drain_cold/"));

    const int64_t bk1 = 801, bk2 = 802;
    const std::string src1 = CreateSourceLocation(bk1, "hot_01", true, "d1");
    const std::string src2 = CreateSourceLocation(bk2, "hot_01", true, "d2");

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();

    auto submit = [&](int64_t bk, const std::string &src_loc) {
        MigrationManager::MigrationRequest req;
        req.instance_id = kInstance;
        req.block_key = bk;
        req.src_location_id = src_loc;
        req.src_storage_name = "hot_01";
        req.dst_storage_name = "cold_01";
        return mgr.Submit("t", req);
    };
    ASSERT_EQ(ErrorCode::EC_OK, submit(bk1, src1));
    ASSERT_EQ(ErrorCode::EC_OK, submit(bk2, src2));
    ASSERT_EQ(2u, mgr.GetActiveBlockKeysForInstance(kInstance).size());

    // drain: 取 keys → BatchCancel
    const auto keys = mgr.GetActiveBlockKeysForInstance(kInstance);
    mgr.BatchCancel(kInstance, keys);

    // 任务标为 cancelling，仍在活跃表
    ASSERT_EQ(2u, mgr.GetActiveBlockKeysForInstance(kInstance).size());

    // 模拟 copy 完成回调（monitor 线程未启动，手动驱动）
    mgr.OnTaskSuccess(kInstance, bk1);
    mgr.OnTaskFailed(kInstance, bk2, ErrorCode::EC_IO_ERROR);

    // drain 完成：活跃表空
    ASSERT_TRUE(mgr.GetActiveBlockKeysForInstance(kInstance).empty());
    ASSERT_EQ(2u, mgr.GetStats().copy_cancelled);
}

// draining gate 阻止该 instance 的新提交（Submit + BatchSubmit 两路），
// EndDraining 后恢复；其他 instance 不受影响。
TEST_F(MigrationManagerTest, TestDrainingInstanceGateRejectsSubmit) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    const std::string kOther = "other_instance";
    ASSERT_TRUE(CreateMetaIndexer(kOther));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "draingate_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "draingate_cold/"));

    const std::string src1 = CreateSourceLocation(901, "hot_01", true, "d1");
    const std::string src2 = CreateSourceLocation(902, "hot_01", true, "d2");
    const std::string other_src = CreateSourceLocationForInstance(kOther, 903, "hot_01", true, "d3");

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();

    auto make_req = [](const std::string &inst, int64_t bk, const std::string &src) {
        MigrationManager::MigrationRequest req;
        req.instance_id = inst;
        req.block_key = bk;
        req.src_location_id = src;
        req.src_storage_name = "hot_01";
        req.dst_storage_name = "cold_01";
        return req;
    };

    mgr.BeginDrainingInstance(kInstance);

    // draining 中：Submit 被拒，且不建活跃任务
    ASSERT_EQ(ErrorCode::EC_ERROR, mgr.Submit("t", make_req(kInstance, 901, src1)));
    ASSERT_TRUE(mgr.GetActiveBlockKeysForInstance(kInstance).empty());

    // draining 中：BatchSubmit 也被拒（覆盖 admin/reclaimer 两路的共同下游 BatchSubmit）
    auto prepared = make_req(kInstance, 902, src2);
    const auto src2_location = GetLocation(902, src2);
    ASSERT_NE(nullptr, src2_location);
    prepared.src_create_time = src2_location->create_time();
    prepared.src_specs = CopySourceSpecs(*src2_location);
    auto batch_res = mgr.BatchSubmit("t", {prepared});
    ASSERT_EQ(1u, batch_res.size());
    ASSERT_NE(ErrorCode::EC_OK, batch_res[0]);
    ASSERT_TRUE(mgr.GetActiveBlockKeysForInstance(kInstance).empty());

    // 另一个未 drain 的 instance 提交不受影响（draining 是 per-instance）
    ASSERT_EQ(ErrorCode::EC_OK, mgr.Submit("t", make_req(kOther, 903, other_src)));
    ASSERT_EQ(1u, mgr.GetActiveBlockKeysForInstance(kOther).size());

    // EndDraining 后：kInstance 恢复可提交
    mgr.EndDrainingInstance(kInstance);
    ASSERT_EQ(ErrorCode::EC_OK, mgr.Submit("t", make_req(kInstance, 901, src1)));
    ASSERT_EQ(1u, mgr.GetActiveBlockKeysForInstance(kInstance).size());
}

TEST_F(MigrationManagerTest, CopyFenceSnapshotIsScopedAndIndependentOfTaskRemoval) {
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    {
        std::lock_guard lock(mgr.task_mutex_);
        MigrationManager::MigrationRequest preparing;
        preparing.instance_id = kInstance;
        preparing.block_key = 41;
        preparing.src_location_id = "source-preparing";
        ASSERT_TRUE(mgr.ReservePreparingTaskLocked(preparing));

        MigrationManager::CopyTaskContext task;
        task.instance_id = kInstance;
        task.block_key = 42;
        task.src_location_id = "source-bound";
        task.dst_location_id = "target-bound";
        ASSERT_TRUE(mgr.InsertActiveTaskLocked(task));
        task.block_key = 43;
        ASSERT_TRUE(mgr.InsertActiveTaskLocked(task));
        task.instance_id = "another-instance";
        task.block_key = 44;
        ASSERT_TRUE(mgr.InsertActiveTaskLocked(task));
    }

    const KeyVector keys{41, 42, 42, 44};
    const auto snapshot = mgr.SnapshotCopyLocationFences(kInstance, keys);
    ASSERT_EQ(2u, snapshot.size());
    EXPECT_EQ(0u, snapshot.count(43));
    EXPECT_EQ(0u, snapshot.count(44));
    {
        std::lock_guard lock(mgr.task_mutex_);
        EXPECT_TRUE(mgr.RemoveActiveTaskLocked(kInstance, 41));
        EXPECT_TRUE(mgr.RemoveActiveTaskLocked(kInstance, 42));
    }
    EXPECT_TRUE(snapshot.at(41).ProtectsSource("source-preparing"));
    EXPECT_TRUE(snapshot.at(41).ProtectsTarget("not-bound-yet"));
    EXPECT_TRUE(snapshot.at(42).ProtectsSource("source-bound"));
    EXPECT_TRUE(snapshot.at(42).ProtectsTarget("target-bound"));
    EXPECT_FALSE(snapshot.at(42).ProtectsTarget("other-target"));
    EXPECT_TRUE(mgr.SnapshotCopyLocationFences(kInstance, keys).empty());
}

// HasActiveCopyTargetLocation 按 (instance_id, block_key) 作用域判断：
// 两个不同 instance/block 用相同 dst_location_id 时，只有匹配 scope 的那个才应被保护。
TEST_F(MigrationManagerTest, TestHasActiveCopyTargetLocationIsScoped) {
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    const std::string other_instance = "other_instance";
    const std::string shared_dst = "shared_dst_loc"; // 两个 task 复用同一 dst_location_id

    // instance A / block 1 → shared_dst；instance B / block 2 → shared_dst
    mgr.DebugInsertActiveCopyTask(kInstance, /*block_key*/ 1, shared_dst);
    mgr.DebugInsertActiveCopyTask(other_instance, /*block_key*/ 2, shared_dst);

    // 精确匹配 (instance, block, loc) 才为 true
    ASSERT_TRUE(mgr.HasActiveCopyTargetLocation(kInstance, 1, shared_dst));
    ASSERT_TRUE(mgr.HasActiveCopyTargetLocation(other_instance, 2, shared_dst));

    // 同 loc_id 但 scope 不匹配 → false（旧的裸 id 实现在此会误报 true）
    ASSERT_FALSE(mgr.HasActiveCopyTargetLocation(kInstance, 2, shared_dst));              // 错的 block
    ASSERT_FALSE(mgr.HasActiveCopyTargetLocation(other_instance, 1, shared_dst));         // 错的 block
    ASSERT_FALSE(mgr.HasActiveCopyTargetLocation("nonexistent_instance", 1, shared_dst)); // 错的 instance
    ASSERT_FALSE(mgr.HasActiveCopyTargetLocation(kInstance, 1, "different_loc"));         // 错的 loc_id
    ASSERT_FALSE(mgr.HasActiveCopyTargetLocation(kInstance, 1, ""));                      // 空 loc_id
}

TEST_F(MigrationManagerTest, TestSubmitRejectedAfterStop) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("hot_01", GetPrivateTestRuntimeDataPath() + "stopped_hot/"));
    ASSERT_TRUE(CreateDummyStorage("cold_01", GetPrivateTestRuntimeDataPath() + "stopped_cold/"));

    const int64_t block_key = 1003;
    const std::string src_loc = CreateSourceLocation(block_key, "hot_01", true, "stopped-copy");
    ASSERT_EQ(1u, LocationCount(block_key));

    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.Start();
    mgr.Stop();

    MigrationManager::MigrationRequest req;
    req.instance_id = kInstance;
    req.block_key = block_key;
    req.src_location_id = src_loc;
    req.src_storage_name = "hot_01";
    req.dst_storage_name = "cold_01";
    req.retention = MigrationRetention::MIGRATION_RETENTION_DELETE_SOURCE;

    ASSERT_EQ(ErrorCode::EC_ERROR, mgr.Submit("stopped_submit", req));
    ASSERT_FALSE(mgr.HasMigrationTask(kInstance, block_key));
    ASSERT_EQ(0u, mgr.ActiveTaskCount());
    ASSERT_EQ(1u, LocationCount(block_key));
    ASSERT_EQ(CLS_SERVING, GetLocationStatus(block_key, src_loc));
}

TEST_F(MigrationManagerTest, ParallelReplicaPreparationReservesBudgetAtomically) {
    ASSERT_TRUE(CreateMetaIndexer(kInstance));
    ASSERT_TRUE(CreateDummyStorage("replica_budget", GetPrivateTestRuntimeDataPath() + "replica_budget/"));
    const auto first_id = CreateReplicationSourceLocation(90001, "replica_budget", "first", true);
    const auto second_id = CreateReplicationSourceLocation(90002, "replica_budget", "second", true);
    auto request = [&](int64_t key, const std::string &id) {
        MigrationManager::MigrationRequest req;
        req.instance_id = kInstance;
        req.block_key = key;
        req.src_storage_name = req.dst_storage_name = "replica_budget";
        req.src_location_id = id;
        const auto source = GetLocation(key, id);
        req.src_specs = CopySourceSpecs(*source);
        req.src_create_time = source->create_time();
        return req;
    };
    const auto first = request(90001, first_id);
    const auto second = request(90002, second_id);
    MigrationManager mgr(schedule_plan_executor_, meta_manager_, data_storage_manager_);
    mgr.DebugEnableCopySubmissionsForTest();
    submission_concurrency_stub::Reset();
    Stub stub;
    stub.set(ADDR(DataStorageManager, Create), submission_concurrency_stub::Create_stub);
    auto running = std::async(std::launch::async, [&] {
        return mgr.SubmitReplicaBatch("first", {first}, MigrationManager::CopyConcurrencyLimit("", 1));
    });
    const bool entered = submission_concurrency_stub::WaitForFirstCreate();
    EXPECT_TRUE(entered);
    if (entered) {
        EXPECT_EQ(std::vector<ErrorCode>({EC_OUT_OF_LIMIT}),
                  mgr.SubmitReplicaBatch("second", {second}, MigrationManager::CopyConcurrencyLimit("", 1)));
        EXPECT_EQ(1u, mgr.ActiveReplicaCount());
        EXPECT_EQ(1, submission_concurrency_stub::CreateCallCount());
    }
    submission_concurrency_stub::ReleaseFirstCreate();
    running.get();
}

TEST_F(MigrationManagerTest, ReplicaCapacityWaitWakesForOneSlot) {
    MigrationManager manager(schedule_plan_executor_, meta_manager_, data_storage_manager_, metrics_registry_);
    manager.DebugEnableCopySubmissionsForTest();
    std::atomic<bool> trigger_running{true};
    {
        std::lock_guard<std::mutex> lock(manager.task_mutex_);
        MigrationManager::CopyTaskContext task;
        task.instance_id = kInstance;
        task.is_replica_request = true;
        task.block_key = 90001;
        ASSERT_TRUE(manager.InsertActiveTaskLocked(task));
        task.block_key = 90002;
        ASSERT_TRUE(manager.InsertActiveTaskLocked(task));
    }
    auto waiter = std::async(std::launch::async, [&] {
        return manager.AcquireReplicaSlots(2, 32, trigger_running).size();
    });
    EXPECT_EQ(waiter.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
    {
        std::lock_guard<std::mutex> lock(manager.task_mutex_);
        EXPECT_TRUE(manager.RemoveActiveTaskLocked(kInstance, 90001));
    }
    const auto ready = waiter.wait_for(std::chrono::seconds(2));
    trigger_running.store(false);
    manager.WakeReplicaCapacityWaiters();
    EXPECT_EQ(ready, std::future_status::ready);
    EXPECT_EQ(1u, waiter.get());
    EXPECT_EQ(1u, manager.ActiveReplicaCount());
}

TEST_F(MigrationManagerTest, ReplicaCapacityWaitWakesOnStop) {
    MigrationManager manager(schedule_plan_executor_, meta_manager_, data_storage_manager_, metrics_registry_);
    manager.DebugEnableCopySubmissionsForTest();
    std::atomic<bool> trigger_running{true};
    auto held = manager.AcquireReplicaSlots(1, 1, trigger_running);
    ASSERT_EQ(1u, held.size());
    auto waiter = std::async(std::launch::async, [&] {
        return manager.AcquireReplicaSlots(1, 1, trigger_running).size();
    });
    EXPECT_EQ(waiter.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
    manager.Stop();
    if (waiter.wait_for(std::chrono::seconds(2)) != std::future_status::ready) {
        ADD_FAILURE() << "Replica waiter did not wake on stop";
        trigger_running.store(false);
        manager.WakeReplicaCapacityWaiters();
    }
    EXPECT_EQ(0u, waiter.get());
}
