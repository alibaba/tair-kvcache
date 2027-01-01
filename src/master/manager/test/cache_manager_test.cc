#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <set>
#include <shared_mutex>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>

#include "src/master/common/env_util.h"
#include "src/master/common/jsonizable.h"
#include "src/master/common/request_context.h"
#include "src/master/common/string_util.h"
#include "src/master/common/timestamp_util.h"
#include "src/master/common/unittest.h"
#include "src/master/config/instance_group.h"
#include "src/master/config/meta_cache_sizing.h"
#include "src/master/config/migration_strategy.h"
#include "src/master/config/model_deployment.h"
#include "src/master/config/registry_local_backend.h"
#include "src/master/config/registry_manager.h"
#include "src/master/data_storage/data_storage_backend.h"
#include "src/master/data_storage/data_storage_manager.h"
#include "src/master/data_storage/event_report_backend.h"
#include "src/master/event/event_manager.h"
#include "src/master/event/spec_events/optimizer_event.h"
#include "src/master/manager/cache_location_view.h"
#include "src/master/manager/cache_manager.h"
#include "src/master/manager/cache_reclaimer.h"
#include "src/master/manager/meta_searcher.h"
#include "src/master/manager/meta_searcher_manager.h"
#include "src/master/manager/migration_manager.h"
#include "src/master/manager/reclaimer_task_supervisor.h"
#include "src/master/manager/replication_trigger.h"
#include "src/master/manager/schedule_plan_executor.h"
#include "src/master/manager/write_location_manager.h"
#include "src/master/meta/common.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/meta_indexer_manager.h"
#include "src/master/meta/meta_local_backend.h"
#include "src/master/meta/meta_rocks_backend.h"
#include "src/master/meta/utils.h"
#include "src/master/metrics/local_metrics_reporter.h"
#include "src/master/metrics/metrics_collector.h"
#include "src/master/metrics/metrics_lifecycle.h"
#include "src/master/metrics/metrics_registry.h"
#include "src/master/metrics/prometheus_exporter.h"
#include "src/master/service/meta_service_metrics_base.h"
#include "stub.h"

namespace {
static const std::string default_storage_configs(
    "[{\"type\":\"file\",\"is_available\":true,\"global_unique_name\":\"nfs_01\",\"storage_spec\":{"
    "\"root_path\":\"/tmp/nfs/\",\"key_count_per_file\":8}}]");
} // namespace

namespace kv_cache_manager {

namespace {
ErrorCode BatchAddLocationForTest(const std::shared_ptr<MetaSearcher> &meta_searcher,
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
} // namespace

namespace parallel_recover_stub {
struct State {
    std::mutex mutex;
    std::condition_variable cv;
    size_t active = 0;
    size_t max_active = 0;
    size_t calls = 0;
    bool released = false;
    bool fail_first = false;
    bool throw_first = false;
    bool shared_context = false;
    std::set<RequestContext *> active_contexts;
    std::set<std::string> visited;

    bool WaitForActive(size_t count) {
        std::unique_lock<std::mutex> lock(mutex);
        return cv.wait_for(lock, std::chrono::seconds(5), [&] { return active >= count; });
    }
    void Release() {
        std::lock_guard<std::mutex> lock(mutex);
        released = true;
        cv.notify_all();
    }
};
State *state = nullptr;

ErrorCode TryCreate(void *, RequestContext *context, const std::string &instance_id) {
    std::unique_lock<std::mutex> lock(state->mutex);
    const size_t call = ++state->calls;
    state->visited.insert(instance_id);
    if (call == 1 && state->throw_first) {
        throw std::bad_alloc();
    }
    if (call == 1 && state->fail_first) {
        return EC_ERROR;
    }
    ++state->active;
    state->max_active = std::max(state->active, state->max_active);
    if (!state->active_contexts.insert(context).second) {
        state->shared_context = true;
    }
    state->cv.notify_all();
    state->cv.wait(lock, [] { return state->released; });
    state->active_contexts.erase(context);
    --state->active;
    return EC_OK;
}

class BlockingIndexerManager : public MetaIndexerManager {
public:
    State gate;

protected:
    ErrorCode InitMetaIndexer(const std::shared_ptr<MetaIndexer> &indexer,
                              const std::string &instance_id,
                              const std::shared_ptr<MetaIndexerConfig> &config) override {
        {
            std::unique_lock lock(gate.mutex);
            ++gate.calls;
            ++gate.active;
            gate.cv.notify_all();
            gate.cv.wait(lock, [this] { return gate.released; });
            --gate.active;
        }
        return MetaIndexerManager::InitMetaIndexer(indexer, instance_id, config);
    }
};

class FailingSearcherManager : public MetaSearcherManager {
public:
    using MetaSearcherManager::MetaSearcherManager;
    size_t attempts = 0;

protected:
    std::shared_ptr<MetaSearcher> CreateMetaSearcher(const std::shared_ptr<MetaIndexer> &indexer,
                                                     const CheckLocDataExistFunc &check_loc_data_exist,
                                                     const SubmitDelReqFunc &submit_del_req) override {
        if (++attempts == 1) {
            throw std::bad_alloc();
        }
        return MetaSearcherManager::CreateMetaSearcher(indexer, check_loc_data_exist, submit_del_req);
    }
};
} // namespace parallel_recover_stub

namespace mark_query_read_error_stub {
ErrorCode ReadError_stub(void * /*obj*/,
                         const std::string & /*instance_id*/,
                         const std::vector<int64_t> &block_keys,
                         std::vector<MigrationManager::MarkQueryResult> &out) {
    out.assign(block_keys.size(), MigrationManager::MarkQueryResult{});
    for (auto &result : out) {
        result.state = MigrationManager::MarkQueryState::kReadError;
        result.ec = EC_ERROR;
        // 故意携带 stale target，证明调用方依据 state 而不是 target 是否为空做判断。
        result.target = "cold_01";
    }
    return EC_ERROR;
}
} // namespace mark_query_read_error_stub

namespace raw_meta_partial_error_stub {
ErrorCode BatchGetRawMeta_stub(void * /*obj*/,
                               RequestContext * /*request_context*/,
                               const KeyVector &keys,
                               CacheLocationMapVector &out_location_maps,
                               PropertyMapVector &out_properties,
                               std::vector<ErrorCode> &out_error_codes) {
    out_location_maps.assign(keys.size(), {});
    out_properties.assign(keys.size(), {});
    out_error_codes.assign(keys.size(), EC_OK);

    for (size_t idx = 0; idx < keys.size(); ++idx) {
        if (keys[idx] == 22) {
            out_error_codes[idx] = EC_TIMEOUT;
            continue;
        }
        if (keys[idx] == 33) {
            out_error_codes[idx] = EC_NOENT;
            continue;
        }
        auto location = std::make_shared<CacheLocation>("location_ok",
                                                        CacheLocationStatus::CLS_SERVING,
                                                        DataStorageType::DATA_STORAGE_TYPE_NFS,
                                                        1,
                                                        std::vector<LocationSpec>{{"tp0", "file:///tmp/key?size=1"}});
        out_location_maps[idx][location->id()] = std::move(location);
        out_properties[idx][PROPERTY_PREV_BLOCK_KEY] = "";
    }
    return EC_OK;
}
} // namespace raw_meta_partial_error_stub

namespace remove_instance_reclaimer_state_stub {
CacheReclaimer *reclaimer = nullptr;
bool called = false;
bool observed_paused = false;

void Reset(CacheReclaimer *value) {
    reclaimer = value;
    called = false;
    observed_paused = false;
}

ErrorCode
RemoveInstance_stub(void * /*obj*/, RequestContext * /*request_context*/, const std::string & /*instance_id*/) {
    called = true;
    if (reclaimer != nullptr) {
        observed_paused = reclaimer->IsPaused();
    }
    return EC_ERROR;
}
} // namespace remove_instance_reclaimer_state_stub

namespace remove_instance_retire_stub {
ErrorCode Fail(void * /*obj*/) { return EC_ERROR; }
} // namespace remove_instance_retire_stub

namespace event_report_visibility_snapshot_stub {
std::atomic<size_t> snapshot_calls{0};
std::atomic<size_t> per_loc_state_calls{0};

void Reset() {
    snapshot_calls.store(0, std::memory_order_relaxed);
    per_loc_state_calls.store(0, std::memory_order_relaxed);
}

void CountSnapshot(void *obj,
                   const std::string &instance_id,
                   EventReportBackend::QueryVisibilitySnapshot &out_snapshot) {
    snapshot_calls.fetch_add(1, std::memory_order_relaxed);
    out_snapshot.clear();
    const auto *backend = static_cast<const EventReportBackend *>(obj);
    if (!backend->AcceptingReports()) {
        return;
    }
    std::shared_lock<std::shared_mutex> lock(backend->nodes_mutex_);
    const auto instance_it = backend->instance_nodes_.find(instance_id);
    if (instance_it == backend->instance_nodes_.end()) {
        return;
    }
    for (const auto &[host_ip_port, node] : instance_it->second) {
        if (!node || !node->available.load(std::memory_order_relaxed)) {
            continue;
        }
        const auto &lifecycle_fence = *node->lifecycle_fence;
        EventReportBackend::QueryVisibilityState state;
        state.mediums = node->mediums;
        {
            std::lock_guard<std::mutex> state_lock(lifecycle_fence.state_mutex);
            state.strict = lifecycle_fence.snapshot_state.strict_query_visibility;
            state.committed_version = lifecycle_fence.snapshot_state.committed;
        }
        out_snapshot.emplace(host_ip_port, std::move(state));
    }
}

bool CountPerLocState(void * /*obj*/,
                      const ReporterSnapshotKey & /*reporter_key*/,
                      bool & /*out_strict*/,
                      std::string & /*out_committed*/) {
    per_loc_state_calls.fetch_add(1, std::memory_order_relaxed);
    return false;
}
} // namespace event_report_visibility_snapshot_stub

namespace remove_instance_trim_stub {
ErrorCode Fail(void * /*obj*/, RequestContext * /*request_context*/, size_t /*scan_batch_size*/) { return EC_ERROR; }
} // namespace remove_instance_trim_stub

// 捕获 GetCacheLocationsByBackend 的副本复制打标入参。FilterLocationSpecByName 是 COW
// （另建对象再替换指针），因此这里持有的 shared_ptr 在钩子返回后仍指向未过滤的原始
// location，可直接用来断言「打标发生在过滤之前」。
namespace replication_batch_hook_stub {
bool called = false;
std::string instance_id;
KeyVector query_keys;
LocationsPerKey locations_per_key;

void Reset() {
    called = false;
    instance_id.clear();
    query_keys.clear();
    locations_per_key.clear();
}

void OnCacheLocationBatchServed_stub(void * /*obj*/,
                                     const std::string &captured_instance_id,
                                     const KeyVector &captured_query_keys,
                                     const LocationsPerKey &captured_locations,
                                     const std::string & /*trace_id*/) {
    called = true;
    instance_id = captured_instance_id;
    query_keys = captured_query_keys;
    locations_per_key = captured_locations;
}
} // namespace replication_batch_hook_stub

class FailFinalIndexDeleteRegistryBackend : public RegistryLocalBackend {
public:
    ErrorCode DeleteField(const std::string &key, const std::string &field) noexcept override {
        const ErrorCode ec = RegistryLocalBackend::DeleteField(key, field);
        if (fail_once_ && ec == EC_OK && key == "instance" && field == "test_instance") {
            fail_once_ = false;
            return EC_ERROR;
        }
        return ec;
    }

private:
    bool fail_once_ = true;
};

class NoOpDeleteMetaLocalBackend : public MetaLocalBackend {
public:
    void AllowDeletes() { drop_deletes_ = false; }
    size_t dropped_deletes() const { return dropped_deletes_; }

    std::vector<ErrorCode> Delete(RequestContext *request_context, const KeyTypeVec &keys) noexcept override {
        if (drop_deletes_) {
            ++dropped_deletes_;
            return std::vector<ErrorCode>(keys.size(), EC_OK);
        }
        return MetaLocalBackend::Delete(request_context, keys);
    }

private:
    bool drop_deletes_ = true;
    size_t dropped_deletes_ = 0;
};

class MockDataStorageBackend : public DataStorageBackend {
public:
    explicit MockDataStorageBackend(std::shared_ptr<MetricsRegistry> mr) : DataStorageBackend(std::move(mr)) {}
    MOCK_METHOD(DataStorageType, GetType, (), (override));
    MOCK_METHOD(bool, Available, (), (override));
    MOCK_METHOD(double, GetStorageUsageRatio, (const std::string &), (const, override));
    MOCK_METHOD(ErrorCode, DoOpen, (const StorageConfig &, const std::string &), (override));
    MOCK_METHOD(ErrorCode, Close, (), (override));
    MOCK_METHOD((std::vector<std::pair<ErrorCode, DataStorageUri>>),
                Create,
                (const std::vector<std::string> &, size_t, const std::string &, std::function<void()>),
                (override));
    MOCK_METHOD(std::vector<ErrorCode>,
                Delete,
                (const std::vector<DataStorageUri> &, const std::string &, std::function<void()>),
                (override));
    MOCK_METHOD(std::vector<bool>, Exist, (const std::vector<DataStorageUri> &), (override));
    MOCK_METHOD(std::vector<bool>, MightExist, (const std::vector<std::string_view> &), (override));
    MOCK_METHOD(bool, HasDrainingNodes, (), (const, override));
    MOCK_METHOD(std::vector<int64_t>, GetDrainingDeadlineMs, (const std::vector<std::string_view> &), (override));
    MOCK_METHOD(std::vector<ErrorCode>, Lock, (const std::vector<DataStorageUri> &), (override));
    MOCK_METHOD(std::vector<ErrorCode>, UnLock, (const std::vector<DataStorageUri> &), (override));
};

// wraps a real DataStorageBackend but intercepts MightExist() with a
// user-provided function; all other calls are delegated to the real
// backend
class MightExistInterceptor : public DataStorageBackend {
public:
    using MightExistFunc = std::function<std::vector<bool>(const std::vector<std::string_view> &)>;

    MightExistInterceptor(std::shared_ptr<DataStorageBackend> delegate, MightExistFunc fn)
        : DataStorageBackend(delegate->metrics_registry_), delegate_(std::move(delegate)), fn_(std::move(fn)) {
        SetOpen(delegate_->IsOpen());
        SetAvailable(true);
    }

    DataStorageType GetType() override { return delegate_->GetType(); }
    bool Available() override { return IsAvailable() && delegate_->Available(); }
    double GetStorageUsageRatio(const std::string &t) const override { return delegate_->GetStorageUsageRatio(t); }
    const StorageConfig &GetStorageConfig() override { return delegate_->GetStorageConfig(); }
    ErrorCode DoOpen(const StorageConfig &c, const std::string &t) override { return delegate_->DoOpen(c, t); }
    ErrorCode Close() override { return delegate_->Close(); }
    std::vector<std::pair<ErrorCode, DataStorageUri>>
    Create(const std::vector<std::string> &k, size_t s, const std::string &t, std::function<void()> cb) override {
        return delegate_->Create(k, s, t, std::move(cb));
    }
    std::vector<ErrorCode>
    Delete(const std::vector<DataStorageUri> &u, const std::string &t, std::function<void()> cb) override {
        return delegate_->Delete(u, t, std::move(cb));
    }
    std::vector<bool> Exist(const std::vector<DataStorageUri> &u) override { return delegate_->Exist(u); }
    std::vector<bool> MightExist(const std::vector<std::string_view> &u) override { return fn_(u); }
    std::vector<ErrorCode> Lock(const std::vector<DataStorageUri> &u) override { return delegate_->Lock(u); }
    std::vector<ErrorCode> UnLock(const std::vector<DataStorageUri> &u) override { return delegate_->UnLock(u); }

private:
    std::shared_ptr<DataStorageBackend> delegate_;
    MightExistFunc fn_;
};

// A deterministic write gate for ReportEvent ordering tests.  Sleeping in a
// test cannot prove which request acquired the snapshot fence first; blocking
// the persistent Upsert lets the test observe and release that exact point.
class ControllableMetaLocalBackend : public MetaLocalBackend {
public:
    void BlockNextLocationRead() {
        std::lock_guard<std::mutex> lock(control_mutex_);
        block_next_location_read_ = true;
        blocked_location_read_key_.reset();
        blocked_location_read_thread_ = {};
        location_read_entered_ = false;
        release_location_read_ = false;
    }

    void BlockNextLocationReadOnCurrentThread() {
        std::lock_guard<std::mutex> lock(control_mutex_);
        block_next_location_read_ = true;
        blocked_location_read_key_.reset();
        blocked_location_read_thread_ = std::this_thread::get_id();
        location_read_entered_ = false;
        release_location_read_ = false;
    }

    void BlockLocationReadForKey(int64_t key) {
        BlockNextLocationRead();
        std::lock_guard<std::mutex> lock(control_mutex_);
        blocked_location_read_key_ = key;
    }

    bool WaitUntilLocationReadEntered(std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(control_mutex_);
        return control_cv_.wait_for(lock, timeout, [&] { return location_read_entered_; });
    }

    void ReleaseLocationRead() {
        std::lock_guard<std::mutex> lock(control_mutex_);
        release_location_read_ = true;
        control_cv_.notify_all();
    }

    void BlockNextUpsert() {
        std::lock_guard<std::mutex> lock(control_mutex_);
        block_next_upsert_ = true;
        upsert_entered_ = false;
        release_upsert_ = false;
    }

    bool WaitUntilUpsertEntered(std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(control_mutex_);
        return control_cv_.wait_for(lock, timeout, [&] { return upsert_entered_; });
    }

    void ReleaseUpsert() {
        std::lock_guard<std::mutex> lock(control_mutex_);
        release_upsert_ = true;
        control_cv_.notify_all();
    }

    void FailKeyOnNextUpsert(int64_t key) {
        std::lock_guard<std::mutex> lock(control_mutex_);
        fail_key_on_next_upsert_ = key;
    }

    void DropLocationDeletes() { drop_location_deletes_.store(true); }

    std::vector<ErrorCode>
    DeleteLocations(RequestContext *context, const KeyTypeVec &keys, const LocationIdsPerKey &ids) noexcept override {
        if (drop_location_deletes_.load()) {
            return std::vector<ErrorCode>(keys.size(), EC_OK);
        }
        return MetaLocalBackend::DeleteLocations(context, keys, ids);
    }

    void FailSync() {
        std::lock_guard<std::mutex> lock(control_mutex_);
        fail_sync_ = true;
    }

    size_t GetSyncCallCount() {
        std::lock_guard<std::mutex> lock(control_mutex_);
        return sync_call_count_;
    }

    size_t GetSyncAllCallCount() {
        std::lock_guard<std::mutex> lock(control_mutex_);
        return sync_all_call_count_;
    }

    size_t GetListKeysCallCount() {
        std::lock_guard<std::mutex> lock(control_mutex_);
        return list_keys_call_count_;
    }

    bool ListedKeysBeforeSyncAll() {
        std::lock_guard<std::mutex> lock(control_mutex_);
        return listed_keys_before_sync_all_;
    }

    std::vector<ErrorCode> Upsert(RequestContext *request_context,
                                  const KeyTypeVec &keys,
                                  const CacheLocationMapVector &locations,
                                  const PropertyMapVector &properties) noexcept override {
        MaybeBlockUpsert();

        std::optional<int64_t> failed_key;
        {
            std::lock_guard<std::mutex> lock(control_mutex_);
            if (fail_key_on_next_upsert_ &&
                std::find(keys.begin(), keys.end(), *fail_key_on_next_upsert_) != keys.end()) {
                failed_key = fail_key_on_next_upsert_;
                fail_key_on_next_upsert_.reset();
            }
        }
        if (!failed_key.has_value()) {
            return MetaLocalBackend::Upsert(request_context, keys, locations, properties);
        }

        std::vector<ErrorCode> results(keys.size(), EC_ERROR);
        for (size_t i = 0; i < keys.size(); ++i) {
            if (keys[i] == failed_key.value()) {
                continue;
            }
            const auto one_result = MetaLocalBackend::Upsert(request_context,
                                                             KeyTypeVec{keys[i]},
                                                             CacheLocationMapVector{locations[i]},
                                                             PropertyMapVector{properties[i]});
            results[i] = one_result.empty() ? EC_ERROR : one_result.front();
        }
        return results;
    }

    std::vector<std::vector<ErrorCode>> GetLocations(RequestContext *request_context,
                                                     const KeyTypeVec &keys,
                                                     const LocationIdsPerKey &location_ids,
                                                     LocationsPerKey &out_locations) noexcept override {
        MaybeBlockLocationRead(keys.data(), keys.size());
        return MetaLocalBackend::GetLocations(request_context, keys, location_ids, out_locations);
    }

    std::vector<std::vector<ErrorCode>>
    GetLocationsWithKeyStatus(RequestContext *request_context,
                              const KeyTypeVec &keys,
                              const LocationIdsPerKey &location_ids,
                              LocationsPerKey &out_locations,
                              std::vector<ErrorCode> &out_key_error_codes) noexcept override {
        MaybeBlockLocationRead(keys.data(), keys.size());
        return MetaLocalBackend::GetLocationsWithKeyStatus(
            request_context, keys, location_ids, out_locations, out_key_error_codes);
    }

    std::vector<ErrorCode> GetLocations(RequestContext *request_context,
                                        const KeyTypeVec &keys,
                                        CacheLocationMapVector &out_locations) noexcept override {
        MaybeBlockLocationRead(keys.data(), keys.size());
        return MetaLocalBackend::GetLocations(request_context, keys, out_locations);
    }

    std::vector<ErrorCode> GetLocationValues(RequestContext *request_context,
                                             const KeyTypeVec &keys,
                                             LocationsPerKey &out_locations) noexcept override {
        MaybeBlockLocationRead(keys.data(), keys.size());
        return MetaLocalBackend::GetLocationValues(request_context, keys, out_locations);
    }

    std::vector<ErrorCode> GetLocationValuesCompact(RequestContext *request_context,
                                                    const KeyType *keys,
                                                    size_t key_count,
                                                    CompactLocationsPerKey &out_locations) noexcept override {
        MaybeBlockLocationRead(keys, key_count);
        return MetaLocalBackend::GetLocationValuesCompact(request_context, keys, key_count, out_locations);
    }

    bool Sync(const KeyTypeVec &keys) noexcept override {
        {
            std::lock_guard<std::mutex> lock(control_mutex_);
            ++sync_call_count_;
            if (fail_sync_) {
                return false;
            }
        }
        return MetaLocalBackend::Sync(keys);
    }

    bool SyncAll() noexcept override {
        std::lock_guard<std::mutex> lock(control_mutex_);
        ++sync_all_call_count_;
        return true;
    }

    ErrorCode ListKeys(RequestContext *request_context,
                       const std::string &cursor,
                       int64_t limit,
                       std::string &out_next_cursor,
                       KeyTypeVec &out_keys) noexcept override {
        {
            std::lock_guard<std::mutex> lock(control_mutex_);
            ++list_keys_call_count_;
            listed_keys_before_sync_all_ |= sync_all_call_count_ == 0;
        }
        return MetaLocalBackend::ListKeys(request_context, cursor, limit, out_next_cursor, out_keys);
    }

private:
    void MaybeBlockLocationRead(const KeyType *keys, size_t key_count) {
        std::unique_lock<std::mutex> lock(control_mutex_);
        if ((blocked_location_read_key_ &&
             (key_count == 0 || std::find(keys, keys + key_count, *blocked_location_read_key_) == keys + key_count)) ||
            !block_next_location_read_ ||
            (blocked_location_read_thread_ != std::thread::id{} &&
             blocked_location_read_thread_ != std::this_thread::get_id())) {
            return;
        }
        block_next_location_read_ = false;
        blocked_location_read_thread_ = {};
        location_read_entered_ = true;
        control_cv_.notify_all();
        control_cv_.wait(lock, [&] { return release_location_read_; });
    }

    void MaybeBlockUpsert() {
        std::unique_lock<std::mutex> lock(control_mutex_);
        if (!block_next_upsert_) {
            return;
        }
        block_next_upsert_ = false;
        upsert_entered_ = true;
        control_cv_.notify_all();
        control_cv_.wait(lock, [&] { return release_upsert_; });
    }

    std::mutex control_mutex_;
    std::condition_variable control_cv_;
    bool block_next_upsert_ = false;
    bool upsert_entered_ = false;
    bool release_upsert_ = false;
    bool block_next_location_read_ = false;
    std::optional<int64_t> blocked_location_read_key_;
    std::thread::id blocked_location_read_thread_;
    bool location_read_entered_ = false;
    bool release_location_read_ = false;
    std::optional<int64_t> fail_key_on_next_upsert_;
    bool fail_sync_ = false;
    std::atomic<bool> drop_location_deletes_{false};
    size_t sync_call_count_ = 0;
    size_t sync_all_call_count_ = 0;
    size_t list_keys_call_count_ = 0;
    bool listed_keys_before_sync_all_ = false;
};

class DeleteRecordingBackend : public DataStorageBackend {
public:
    explicit DeleteRecordingBackend(std::shared_ptr<DataStorageBackend> delegate)
        : DataStorageBackend(delegate->metrics_registry_), delegate_(std::move(delegate)) {
        SetOpen(delegate_->IsOpen());
        SetAvailable(true);
    }

    DataStorageType GetType() override { return delegate_->GetType(); }
    bool Available() override { return delegate_->Available(); }
    double GetStorageUsageRatio(const std::string &trace_id) const override {
        return delegate_->GetStorageUsageRatio(trace_id);
    }
    const StorageConfig &GetStorageConfig() override { return delegate_->GetStorageConfig(); }
    ErrorCode DoOpen(const StorageConfig &config, const std::string &trace_id) override {
        return delegate_->DoOpen(config, trace_id);
    }
    ErrorCode Close() override { return delegate_->Close(); }
    std::vector<std::pair<ErrorCode, DataStorageUri>> Create(const std::vector<std::string> &keys,
                                                             size_t size_per_key,
                                                             const std::string &trace_id,
                                                             std::function<void()> cb) override {
        return delegate_->Create(keys, size_per_key, trace_id, std::move(cb));
    }
    std::vector<ErrorCode>
    Delete(const std::vector<DataStorageUri> &uris, const std::string &trace_id, std::function<void()> cb) override {
        deleted_uri_count_.fetch_add(uris.size(), std::memory_order_relaxed);
        return delegate_->Delete(uris, trace_id, std::move(cb));
    }
    std::vector<bool> Exist(const std::vector<DataStorageUri> &uris) override { return delegate_->Exist(uris); }
    std::vector<bool> MightExist(const std::vector<std::string_view> &uris) override {
        return delegate_->MightExist(uris);
    }
    std::vector<ErrorCode> Lock(const std::vector<DataStorageUri> &uris) override { return delegate_->Lock(uris); }
    std::vector<ErrorCode> UnLock(const std::vector<DataStorageUri> &uris) override { return delegate_->UnLock(uris); }

    size_t DeletedUriCount() const { return deleted_uri_count_.load(std::memory_order_relaxed); }

private:
    std::shared_ptr<DataStorageBackend> delegate_;
    std::atomic<size_t> deleted_uri_count_{0};
};

class BlockingDeleteBackend : public DataStorageBackend {
public:
    explicit BlockingDeleteBackend(std::shared_ptr<DataStorageBackend> delegate)
        : DataStorageBackend(delegate->metrics_registry_), delegate_(std::move(delegate)) {
        SetOpen(delegate_->IsOpen());
        SetAvailable(true);
    }

    DataStorageType GetType() override { return delegate_->GetType(); }
    bool Available() override { return delegate_->Available(); }
    double GetStorageUsageRatio(const std::string &trace_id) const override {
        return delegate_->GetStorageUsageRatio(trace_id);
    }
    const StorageConfig &GetStorageConfig() override { return delegate_->GetStorageConfig(); }
    ErrorCode DoOpen(const StorageConfig &config, const std::string &trace_id) override {
        return delegate_->DoOpen(config, trace_id);
    }
    ErrorCode Close() override { return delegate_->Close(); }
    std::vector<std::pair<ErrorCode, DataStorageUri>> Create(const std::vector<std::string> &keys,
                                                             size_t size_per_key,
                                                             const std::string &trace_id,
                                                             std::function<void()> cb) override {
        return delegate_->Create(keys, size_per_key, trace_id, std::move(cb));
    }
    std::vector<ErrorCode>
    Delete(const std::vector<DataStorageUri> &uris, const std::string &, std::function<void()>) override {
        std::unique_lock<std::mutex> lock(mutex_);
        ++active_deletes_;
        max_active_deletes_ = std::max(max_active_deletes_, active_deletes_);
        cv_.notify_all();
        cv_.wait(lock, [this] { return released_; });
        --active_deletes_;
        return std::vector<ErrorCode>(uris.size(), EC_OK);
    }
    std::vector<bool> Exist(const std::vector<DataStorageUri> &uris) override { return delegate_->Exist(uris); }
    std::vector<bool> MightExist(const std::vector<std::string_view> &uris) override {
        return delegate_->MightExist(uris);
    }
    std::vector<ErrorCode> Lock(const std::vector<DataStorageUri> &uris) override { return delegate_->Lock(uris); }
    std::vector<ErrorCode> UnLock(const std::vector<DataStorageUri> &uris) override { return delegate_->UnLock(uris); }

    bool WaitForActiveDeletes(size_t count, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(mutex_);
        return cv_.wait_for(lock, timeout, [this, count] { return active_deletes_ >= count; });
    }

    void ReleaseDeletes() {
        std::lock_guard<std::mutex> lock(mutex_);
        released_ = true;
        cv_.notify_all();
    }

    size_t MaxActiveDeletes() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return max_active_deletes_;
    }

private:
    std::shared_ptr<DataStorageBackend> delegate_;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    size_t active_deletes_ = 0;
    size_t max_active_deletes_ = 0;
    bool released_ = false;
};

class CacheManagerTest : public TESTBASE {
public:
    void SetUp() override {
        request_context_.reset(new RequestContext("fake_trace_id"));
        cache_manager_ = createCacheManager();
    }

    void TearDown() override {}

    std::unique_ptr<CacheManager> createCacheManager() {
        metrics_registry_ = std::make_shared<MetricsRegistry>();
        std::shared_ptr<MetricsRegistry> &metrics_registry = metrics_registry_;
        registry_manager_ = std::make_shared<RegistryManager>("", metrics_registry);
        registry_manager_->memory_limit_probe_ = []() -> std::optional<uint64_t> { return 1000 * kCacheMiB; };
        registry_manager_->system_memory_probe_ = []() -> uint64_t { return 1024 * kCacheMiB; };
        std::shared_ptr<InstanceGroup> instance_group = std::make_shared<InstanceGroup>();
        auto meta_indexer_config = std::make_shared<MetaIndexerConfig>();
        instance_group->cache_config_ = std::make_shared<CacheConfig>();
        instance_group->cache_config_->meta_indexer_config_ = meta_indexer_config;
        instance_group->cache_config_->cache_prefer_strategy_ = CachePreferStrategy::CPS_PREFER_3FS;
        auto backend_config = std::make_shared<MetaStorageBackendConfig>();
        backend_config->storage_type_ = META_LOCAL_BACKEND_TYPE_STR;
        meta_indexer_config->meta_storage_backend_config_ = backend_config;

        std::shared_ptr<InstanceInfo> instance_info = std::make_shared<InstanceInfo>(
            "test_quota_group", "default", "test_instance", 64, createLocationSpecInfos(), createModelDeployment());
        EXPECT_TRUE(registry_manager_->Init());
        EXPECT_EQ(EC_OK, registry_manager_->DoRecover({}, "package/etc/default_startup_config.json"));
        registry_manager_->instance_group_configs_["test_group"] = instance_group;
        registry_manager_->instance_infos_["test_instance"] = instance_info;
        std::unique_ptr<CacheManager> cache_manager =
            std::make_unique<CacheManager>(metrics_registry, registry_manager_);

        // Two workers let the trim tests fill both the executor and its queue with eight pages.
        EXPECT_TRUE(cache_manager->Init(/*schedule_plan_executor_thread_count=*/2));

        // Keep room for tests that create additional groups.
        UpdateIndexBackend("local", "local://?capacity=16");
        EXPECT_EQ(EC_OK, cache_manager->DoRecover());

        // 注册 tiered 测试用的冷热 dummy 后端。MarkForTieredWrite 要求 target 已注册，
        // stale location 测试需要真实 backend 以便用 MightExistInterceptor 构造"meta SERVING 但数据已丢"。
        RegisterDummyStorage("hot_01");
        RegisterDummyStorage("cold_01");

        return cache_manager;
    }

    bool RegisterDummyStorage(const std::string &name) {
        auto spec = std::make_shared<DummyStorageSpec>();
        spec->set_root_path(GetPrivateTestRuntimeDataPath() + name + "/");
        spec->set_key_count_per_file(1);
        StorageConfig config;
        config.set_type(DataStorageType::DATA_STORAGE_TYPE_DUMMY);
        config.set_global_unique_name(name);
        config.set_storage_spec(spec);
        auto rc = std::make_shared<RequestContext>("reg_storage");
        auto dsm = registry_manager_->data_storage_manager();
        if (dsm->RegisterStorage(rc.get(), name, config) != EC_OK) {
            return false;
        }
        // 默认让数据 MightExist=true，使仅建 meta location(未真正写数据文件)的 tiered 测试仍视其为有效；
        // 需要模拟"数据已丢"的用例可在测试内覆盖为返回 false 的 interceptor。
        auto original = dsm->storage_map_[name];
        dsm->storage_map_[name] = std::make_shared<MightExistInterceptor>(
            original, [](const std::vector<std::string_view> &uris) { return std::vector<bool>(uris.size(), true); });
        return true;
    }

    bool RegisterNfsStorage(const std::string &name) {
        auto spec = std::make_shared<NfsStorageSpec>();
        spec->set_root_path(GetPrivateTestRuntimeDataPath() + name + "/");
        spec->set_key_count_per_file(1);
        StorageConfig config;
        config.set_type(DataStorageType::DATA_STORAGE_TYPE_NFS);
        config.set_global_unique_name(name);
        config.set_storage_spec(spec);
        auto rc = std::make_shared<RequestContext>("reg_nfs_storage");
        return registry_manager_->data_storage_manager()->RegisterStorage(rc.get(), name, config) == EC_OK;
    }

    ModelDeployment createModelDeployment() {
        ModelDeployment model_deployment;
        model_deployment.set_model_name("fake model");
        model_deployment.set_use_mla(false);
        model_deployment.set_tp_size(4);
        model_deployment.set_dp_size(0);
        model_deployment.set_pp_size(1);
        model_deployment.set_extra("");
        model_deployment.set_user_data("");
        return model_deployment;
    }

    ModelDeployment createModelDeploymentWithEaglePop() {
        ModelDeployment model_deployment = createModelDeployment();
        model_deployment.set_use_eagle_pop(true);
        return model_deployment;
    }

    std::vector<LocationSpecInfo> createLocationSpecInfos() {
        std::vector<LocationSpecInfo> location_spec_infos = {
            LocationSpecInfo("tp0", 512),
            LocationSpecInfo("tp1", 512),
            LocationSpecInfo("tp2", 512),
            LocationSpecInfo("tp3", 512),
        };
        return location_spec_infos;
    }

    void UpdateIndexBackend(const std::string &type, const std::string &uri) {
        const auto current = registry_manager_->GetInstanceGroupConfig("default");
        ASSERT_TRUE(current);
        InstanceGroup updated;
        ASSERT_TRUE(updated.FromJsonString(current->ToJsonString()));
        updated.set_version(current->version() + 1);
        const auto backend = updated.cache_config()->meta_indexer_config()->GetMetaStorageBackendConfig();
        backend->SetStorageType(type);
        backend->SetStorageUri(uri);
        ASSERT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(request_context_.get(), updated, current->version()));
    }

    ErrorCode RegisterIndexInstance(const std::string &id) {
        RequestContext context(id);
        const auto result = cache_manager_->RegisterInstance(&context,
                                                             "default",
                                                             id,
                                                             64,
                                                             createLocationSpecInfos(),
                                                             createModelDeployment(),
                                                             {},
                                                             CacheManager::QueryType::QT_UNSPECIFIED);
        return result.first;
    }

    void EnableTieredMigrationStrategy(const std::string &group_name = "default",
                                       const std::string &source_storage = "hot_01",
                                       const std::string &target_storage = "cold_01",
                                       int64_t mark_timeout_ms = MigrationMarkMethod::kDefaultTimeoutMs) {
        auto iter = registry_manager_->instance_group_configs_.find(group_name);
        ASSERT_TRUE(iter != registry_manager_->instance_group_configs_.end());
        ASSERT_TRUE(iter->second != nullptr);
        ASSERT_TRUE(iter->second->cache_config_ != nullptr);

        auto strategy = std::make_shared<MigrationStrategy>();
        strategy->set_source_storage_name(source_storage);
        strategy->set_target_storage_name(target_storage);
        strategy->set_trigger_threshold(0.01);
        MigrationMethods methods;
        methods.mutable_mark().set_enabled(true);
        methods.mutable_mark().set_timeout_ms(mark_timeout_ms);
        strategy->set_methods(methods);
        strategy->set_retention(MigrationRetention::MIGRATION_RETENTION_DELETE_SOURCE);
        iter->second->cache_config_->set_migration_strategies({strategy});
    }

    static void expectEmptySpec(const CacheLocationView &location) {
        for (size_t i = 0; i < location.SpecCount(); ++i) {
            EXPECT_EQ("", location.SpecUriString(i));
        }
    }
    static void expectNonEmptySpec(const CacheLocationView &location) {
        for (size_t i = 0; i < location.SpecCount(); ++i) {
            EXPECT_NE("", location.SpecUriString(i));
        }
    }

    static std::map<std::string, std::string> SpecUrisByName(const CacheLocation &location) {
        std::map<std::string, std::string> uris;
        for (size_t i = 0; i < location.SpecCount(); ++i) {
            uris[location.SpecName(i)] = location.SpecUriString(i);
        }
        return uris;
    }

    static void CollectSpecUris(const CacheLocationView &location, std::set<std::string> &uris) {
        for (size_t i = 0; i < location.SpecCount(); ++i) {
            uris.insert(location.SpecUriString(i));
        }
    }

    std::shared_ptr<EventReportBackend>
    InstallEventReportBackend(const std::string &storage_name = "event_report_default") {
        const std::string group_name = registry_manager_->GetInstanceGroupName("test_instance");
        auto group = registry_manager_->instance_group_configs_.at(group_name);
        group->set_event_report_storage_candidates({storage_name});

        auto backend = std::make_shared<EventReportBackend>(metrics_registry_);
        StorageConfig config;
        config.set_global_unique_name(storage_name);
        config.set_type(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2);
        auto spec = std::make_shared<EventReportStorageSpec>();
        spec->set_liveness_check_interval_ms(10);
        config.set_storage_spec(spec);
        if (backend->Open(config, "report_event_ordering_test") != EC_OK) {
            return nullptr;
        }
        backend->SetSnapshotMinIntervalMsForTest(0);
        registry_manager_->data_storage_manager_->storage_map_[storage_name] = backend;
        return backend;
    }

    std::string InitializeEventReporter(const std::string &instance_id,
                                        const std::string &host,
                                        proto::meta::StorageType storage_type) {
        proto::meta::ReportEventRequest register_request;
        register_request.set_instance_id(instance_id);
        register_request.set_host_ip_port(host);
        register_request.set_storage_type(storage_type);
        auto *register_event = register_request.add_events();
        register_event->set_event_type(proto::meta::EVENT_NODE_REGISTER);
        register_event->mutable_node_register()->add_mediums("mem");
        register_event->mutable_node_register()->add_mediums("disk");
        proto::meta::ReportEventResponse register_response;
        EXPECT_EQ(EC_OK, cache_manager_->ReportEvent(request_context_.get(), &register_request, &register_response));

        proto::meta::ReportEventRequest snapshot_request;
        snapshot_request.set_instance_id(instance_id);
        snapshot_request.set_host_ip_port(host);
        snapshot_request.set_storage_type(storage_type);
        auto *snapshot_event = snapshot_request.add_events();
        snapshot_event->set_event_type(proto::meta::EVENT_BLOCK_SNAPSHOT);
        snapshot_event->mutable_block_snapshot();
        proto::meta::ReportEventResponse snapshot_response;
        EXPECT_EQ(EC_OK, cache_manager_->ReportEvent(request_context_.get(), &snapshot_request, &snapshot_response));
        EXPECT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(snapshot_response.committed_snapshot_version()));
        return snapshot_response.committed_snapshot_version();
    }

    ControllableMetaLocalBackend *InstallControllableMetaBackend() {
        std::shared_ptr<MetaIndexer> indexer = cache_manager_->meta_indexer_manager_->GetMetaIndexer("test_instance");
        if (!indexer) {
            return nullptr;
        }
        auto config = std::make_shared<MetaStorageBackendConfig>();
        auto controlled = std::make_unique<ControllableMetaLocalBackend>();
        if (controlled->Init("test_instance", config) != EC_OK || controlled->Open() != EC_OK) {
            return nullptr;
        }
        auto *controlled_raw = controlled.get();
        indexer->backend_manager_->persistent_backend_->Close();
        indexer->backend_manager_->persistent_backend_ = std::move(controlled);
        indexer->backend_manager_->cache_backend_.reset();
        return controlled_raw;
    }

    bool WaitForWriteRollbacks(const std::shared_ptr<MetaSearcher> &searcher) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (searcher->pending_write_rollbacks_.load() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return searcher->pending_write_rollbacks_.load() == 0;
    }

    void AddDummyLocationsForTrim(size_t key_count,
                                  const std::string &storage_name,
                                  const std::string &instance_id = "test_instance") {
        auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher(instance_id);
        ASSERT_NE(nullptr, meta_searcher);

        KeyVector keys;
        CacheLocationVector locations;
        keys.reserve(key_count);
        locations.reserve(key_count);
        for (size_t i = 0; i < key_count; ++i) {
            keys.push_back(static_cast<int64_t>(i));
            locations.push_back(std::make_shared<CacheLocation>(
                DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                1,
                std::vector<LocationSpec>{
                    LocationSpec("tp0", "dummy://" + storage_name + "/trim_" + std::to_string(i) + "?size=1")}));
        }
        std::vector<std::string> location_ids;
        ASSERT_EQ(EC_OK, BatchAddLocationForTest(meta_searcher, request_context_.get(), keys, locations, location_ids));
    }

    static proto::meta::ReportEventRequest
    MakeSnapshotRequest(const std::string &host, const std::vector<std::pair<int64_t, std::string>> &key_sources) {
        proto::meta::ReportEventRequest request;
        request.set_instance_id("test_instance");
        request.set_host_ip_port(host);
        request.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);
        auto *event = request.add_events();
        event->set_event_type(proto::meta::EVENT_BLOCK_SNAPSHOT);
        auto *snapshot = event->mutable_block_snapshot();
        for (const auto &[key, source] : key_sources) {
            auto *block = snapshot->add_blocks();
            block->set_block_key(std::to_string(key));
            block->set_medium("mem");
            auto *spec = block->add_specs();
            spec->set_name("tp0");
            spec->set_uri("event_report://" + host + "/mem?source=" + source);
        }
        return request;
    }

    static proto::meta::ReportEventRequest
    MakeAddRequest(const std::string &host, int64_t key, const std::string &source) {
        proto::meta::ReportEventRequest request;
        request.set_instance_id("test_instance");
        request.set_host_ip_port(host);
        request.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);
        auto *event = request.add_events();
        event->set_event_type(proto::meta::EVENT_BLOCK_ADD);
        event->mutable_block_add()->set_block_key(std::to_string(key));
        event->mutable_block_add()->set_medium("mem");
        auto *spec = event->mutable_block_add()->add_specs();
        spec->set_name("tp0");
        spec->set_uri("event_report://" + host + "/mem?source=" + source);
        return request;
    }

    std::pair<ErrorCode, proto::meta::ReportEventResponse>
    CallReportEvent(const proto::meta::ReportEventRequest &request, const std::string &trace_id) {
        RequestContext context(trace_id);
        proto::meta::ReportEventResponse response;
        const ErrorCode ec = cache_manager_->ReportEvent(&context, &request, &response);
        return {ec, std::move(response)};
    }

    BatchLocationsView QueryEventReportLocations(const std::vector<int64_t> &keys,
                                                 const std::vector<std::string> &spec_names = {}) {
        RequestContext context("query_report_event_ordering");
        const auto qt = CacheManager::QueryType::QT_BATCH_GET;
        const std::vector<BackendSelector> selectors = {
            {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_WEIGHTED_RANDOM}};
        auto [ec, locations] = cache_manager_->GetCacheLocationsByBackend(
            &context, "test_instance", qt, keys, {}, BlockMask{}, 0, spec_names, selectors);
        EXPECT_EQ(EC_OK, ec);
        return std::move(locations);
    }

    static void AppendEventReportUris(const CacheLocationViewVecWrapper &locations, std::vector<std::string> &uris) {
        for (const CacheLocationView &location : locations.cache_locations_view()) {
            for (size_t i = 0; i < location.SpecCount(); ++i) {
                std::string uri = location.SpecUriString(i);
                if (uri.rfind("event_report://", 0) == 0) {
                    uris.push_back(std::move(uri));
                }
            }
        }
    }

    std::vector<std::string> QueryEventReportUris(const std::vector<int64_t> &keys) {
        std::vector<std::string> uris;
        for (const auto &entry : QueryEventReportLocations(keys)) {
            AppendEventReportUris(entry, uris);
        }
        return uris;
    }

    std::vector<std::string> QueryRawEventReportUris(int64_t key) {
        auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("test_instance");
        if (!meta_searcher) {
            return {};
        }
        RequestContext context("query_raw_report_event");
        std::vector<CacheLocationMap> location_maps;
        BlockMask mask;
        const ErrorCode ec = meta_searcher->BatchGetLocation(&context, {key}, mask, location_maps);
        if ((ec != EC_OK && ec != EC_PARTIAL_OK) || location_maps.empty()) {
            return {};
        }
        std::vector<std::string> uris;
        for (const auto &[location_id, location] : location_maps.front()) {
            (void)location_id;
            if (!location || location->type() != DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2) {
                continue;
            }
            for (size_t i = 0; i < location->SpecCount(); ++i) {
                uris.push_back(location->SpecUriString(i));
            }
        }
        return uris;
    }

    std::unique_ptr<CacheManager> cache_manager_;
    std::shared_ptr<RegistryManager> registry_manager_;
    std::shared_ptr<RequestContext> request_context_;
    std::shared_ptr<MetricsRegistry> metrics_registry_;
};

TEST_F(CacheManagerTest, TestInitRejectsInvalidMigrationWorkerBudget) {
    const std::vector<std::pair<int32_t, uint32_t>> invalid_configs{
        {1, 1}, // at least one worker must remain available outside migration
        {2, 0},
        {2, 2},
        {2, 3},
    };
    for (const auto &[worker_count, migration_budget] : invalid_configs) {
        auto manager = std::make_unique<CacheManager>(metrics_registry_, registry_manager_);
        EXPECT_FALSE(manager->Init(worker_count,
                                   /*cache_reclaimer_key_sampling_size_total*/ 1000,
                                   /*cache_reclaimer_key_sampling_size_per_task*/ 100,
                                   /*cache_reclaimer_del_batch_size*/ 100,
                                   /*cache_reclaimer_idle_interval_ms*/ 100,
                                   /*cache_reclaimer_worker_size*/ 16,
                                   CacheReclaimerAsyncDeleteConfig{},
                                   migration_budget))
            << "worker_count=" << worker_count << " migration_budget=" << migration_budget;
    }
}

TEST_F(CacheManagerTest, IdleReclaimChecksLeadershipBetweenRemovalStages) {
    const std::string id = "test_instance";
    const auto instance = registry_manager_->instance_infos_.at(id);
    auto group = *registry_manager_->GetInstanceGroupConfig("default");
    const auto version = group.version();
    group.set_version(version + 1);
    group.set_empty_instance_idle_timeout_seconds(1);
    ASSERT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(request_context_.get(), group, version));

    std::weak_ptr<MetaIndexer> indexer = cache_manager_->meta_indexer_manager_->GetMetaIndexer(id);
    enum class LoseLeaseBefore { Mark, Retire, Complete, Never };
    auto stop = LoseLeaseBefore::Mark;
    cache_manager_->EnableIdleInstanceReclaim([&] {
        if (stop == LoseLeaseBefore::Retire) {
            return !registry_manager_->GetRemovingInstanceInfo(id);
        }
        if (stop == LoseLeaseBefore::Complete) {
            return !indexer.expired();
        }
        return stop == LoseLeaseBefore::Never;
    });
    cache_manager_->AllowIdleInstanceReclaim();
    ASSERT_TRUE(cache_manager_->RememberIdleInstance(instance));
    cache_manager_->RunIdleInstanceReclaim();
    {
        std::shared_ptr<CacheManager::IdleInstanceActivity> activity;
        ASSERT_TRUE(cache_manager_->idle_activities_.Get(id, activity));
        std::lock_guard lock(activity->mutex);
        activity->last_access -= std::chrono::seconds(2);
    }

    cache_manager_->RunIdleInstanceReclaim();
    ASSERT_EQ(instance, registry_manager_->GetInstanceInfo(request_context_.get(), id));
    EXPECT_EQ(nullptr, registry_manager_->GetRemovingInstanceInfo(id));
    std::shared_ptr<CacheManager::IdleInstanceActivity> activity;
    ASSERT_TRUE(cache_manager_->idle_activities_.Get(id, activity));
    EXPECT_FALSE(activity->closing);

    stop = LoseLeaseBefore::Retire;
    cache_manager_->RunIdleInstanceReclaim();
    const auto pending = registry_manager_->GetRemovingInstanceInfo(id);
    ASSERT_NE(nullptr, pending);
    EXPECT_FALSE(pending->idle_removal_id().empty());
    EXPECT_EQ(indexer.lock(), cache_manager_->meta_indexer_manager_->GetMetaIndexer(id));
    EXPECT_FALSE(indexer.expired());
    EXPECT_FALSE(cache_manager_->RecordIdleInstanceAccess(id));
    EXPECT_TRUE(activity->closing);

    stop = LoseLeaseBefore::Complete;
    cache_manager_->RunIdleInstanceReclaim();
    EXPECT_TRUE(indexer.expired());
    EXPECT_EQ(pending, registry_manager_->GetRemovingInstanceInfo(id));

    stop = LoseLeaseBefore::Never;
    cache_manager_->RunIdleInstanceReclaim(); // Reopen the pending indexer.
    cache_manager_->RunIdleInstanceReclaim(); // Verify emptiness and complete.
    EXPECT_EQ(nullptr, registry_manager_->GetInstanceInfo(request_context_.get(), id));
    EXPECT_EQ(nullptr, registry_manager_->GetRemovingInstanceInfo(id));
}

TEST_F(CacheManagerTest, IdleInstanceRemovalWaitsForSearcherAndIndexerOwnersAndAllowsReregistration) {
    const std::string id = "test_instance";
    auto instance = registry_manager_->GetInstanceInfo(request_context_.get(), id);
    ASSERT_NE(nullptr, instance);
    cache_manager_->EnableIdleInstanceReclaim();
    cache_manager_->AllowIdleInstanceReclaim();
    ASSERT_EQ(EC_OK, cache_manager_->DoRecoverOnce());
    cache_manager_->RunIdleInstanceReclaim();
    EXPECT_EQ(instance, registry_manager_->GetInstanceInfo(request_context_.get(), id));

    const auto group = registry_manager_->GetInstanceGroupConfig(instance->instance_group_name());
    ASSERT_NE(nullptr, group);
    auto enabled = *group;
    enabled.set_version(group->version() + 1);
    enabled.set_empty_instance_idle_timeout_seconds(1);
    ASSERT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(request_context_.get(), enabled, group->version()));
    cache_manager_->RunIdleInstanceReclaim();

    std::shared_ptr<CacheManager::IdleInstanceActivity> activity;
    ASSERT_TRUE(cache_manager_->idle_activities_.Get(id, activity));
    activity->last_access -= std::chrono::seconds(2);

    // The activity record is not a request lease. Only actual searcher/indexer owners block removal.
    auto searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher(id);
    ASSERT_NE(nullptr, searcher);
    cache_manager_->RunIdleInstanceReclaim();
    EXPECT_EQ(searcher, cache_manager_->meta_searcher_manager_->GetMetaSearcher(id));
    EXPECT_FALSE(activity->closing);
    searcher.reset();

    auto indexer = cache_manager_->meta_indexer_manager_->GetMetaIndexer(id);
    ASSERT_NE(nullptr, indexer);
    cache_manager_->RunIdleInstanceReclaim();
    EXPECT_EQ(indexer, cache_manager_->meta_indexer_manager_->GetMetaIndexer(id));
    EXPECT_FALSE(activity->closing);
    indexer.reset();
    EXPECT_EQ(nullptr, metrics_registry_->GetMetricsData("idle_instance_reclaim.result_count"));
    {
        std::shared_lock lock(cache_manager_->metrics_lifecycle_->mut_);
        auto scan = std::async(std::launch::async, [&] { cache_manager_->RunIdleInstanceReclaim(); });
        const auto status = scan.wait_for(std::chrono::seconds(2));
        lock.unlock();
        scan.get();
        EXPECT_EQ(std::future_status::ready, status);
        EXPECT_FALSE(activity->closing);
        ASSERT_EQ(instance, registry_manager_->GetInstanceInfo(request_context_.get(), id));
    }
    cache_manager_->RunIdleInstanceReclaim();
    EXPECT_EQ(nullptr, registry_manager_->GetInstanceInfo(request_context_.get(), id));
    EXPECT_EQ(nullptr, cache_manager_->meta_indexer_manager_->GetMetaIndexer(id));
    EXPECT_EQ(nullptr, registry_manager_->GetRemovingInstanceInfo(id));
    EXPECT_EQ(1U, metrics_registry_->GetCounter("idle_instance_reclaim.result_count", {{"result", "removed"}}).Get());

    EXPECT_EQ(EC_OK,
              cache_manager_
                  ->RegisterInstance(request_context_.get(),
                                     instance->instance_group_name(),
                                     id,
                                     instance->block_size(),
                                     instance->location_spec_infos(),
                                     instance->model_deployment(),
                                     instance->location_spec_groups(),
                                     CacheManager::QueryType::QT_UNSPECIFIED)
                  .first);
    cache_manager_->RunIdleInstanceReclaim();
    const auto registered_again = registry_manager_->GetInstanceInfo(request_context_.get(), id);
    EXPECT_NE(nullptr, registered_again);
    EXPECT_NE(instance, registered_again);
}

TEST_F(CacheManagerTest, IdleReclaimRestartsObservationWhenGroupIsReenabled) {
    const std::string id = "test_instance";
    auto group = *registry_manager_->GetInstanceGroupConfig("default");
    const auto set_timeout = [&](int64_t seconds) {
        const auto version = group.version();
        group.set_version(version + 1);
        group.set_empty_instance_idle_timeout_seconds(seconds);
        ASSERT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(request_context_.get(), group, version));
    };
    cache_manager_->EnableIdleInstanceReclaim();
    cache_manager_->AllowIdleInstanceReclaim();
    ASSERT_EQ(EC_OK, cache_manager_->DoRecoverOnce());
    std::shared_ptr<CacheManager::IdleInstanceActivity> activity;
    ASSERT_TRUE(cache_manager_->idle_activities_.Get(id, activity));
    for (int i = 0; i < 2; ++i) {
        set_timeout(0);
        cache_manager_->RunIdleInstanceReclaim();
        const auto revision = activity->revision;
        ASSERT_TRUE(cache_manager_->RecordIdleInstanceAccess(id));
        EXPECT_FALSE(activity->observing.load());
        EXPECT_EQ(revision, activity->revision);

        activity->last_access -= std::chrono::seconds(120);
        set_timeout(60);
        const auto enabled_at = std::chrono::steady_clock::now();
        cache_manager_->RunIdleInstanceReclaim();
        EXPECT_TRUE(activity->observing.load());
        EXPECT_GE(activity->last_access, enabled_at);
        EXPECT_EQ(registry_manager_->GetInstanceGroupConfig("default"), activity->group.lock());
        ASSERT_TRUE(cache_manager_->RecordIdleInstanceAccess(id));
        EXPECT_EQ(revision + 1, activity->revision);
        EXPECT_NE(nullptr, registry_manager_->GetInstanceInfo(request_context_.get(), id));
    }
}

TEST_F(CacheManagerTest, IdleInstanceRemovalDiscardsPagedProbeAfterMetadataWrite) {
    class PagedProbeBackend : public MetaLocalBackend {
    public:
        size_t pages_read = 0;
        bool nonempty = false;
        bool sync_ok = true;
        size_t syncs = 0;

        bool SyncAll() noexcept override {
            ++syncs;
            return sync_ok;
        }

        ErrorCode ListKeys(RequestContext *,
                           const std::string &,
                           int64_t,
                           std::string &next_cursor,
                           KeyTypeVec &keys) noexcept override {
            // Later SCAN pages may all be empty after a write behind the cursor.
            next_cursor = std::to_string(++pages_read);
            if (nonempty) {
                keys.push_back(123);
            }
            return EC_OK;
        }
    };

    const std::string id = "test_instance";
    const auto instance = registry_manager_->GetInstanceInfo(request_context_.get(), id);
    ASSERT_NE(nullptr, instance);
    const auto group = registry_manager_->GetInstanceGroupConfig(instance->instance_group_name());
    ASSERT_NE(nullptr, group);
    auto enabled = *group;
    enabled.set_version(group->version() + 1);
    enabled.set_empty_instance_idle_timeout_seconds(1);
    ASSERT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(request_context_.get(), enabled, group->version()));

    cache_manager_->EnableIdleInstanceReclaim();
    cache_manager_->AllowIdleInstanceReclaim();
    ASSERT_EQ(EC_OK, cache_manager_->DoRecoverOnce());
    cache_manager_->RunIdleInstanceReclaim(); // Start the observation window.
    {
        std::shared_ptr<CacheManager::IdleInstanceActivity> activity;
        ASSERT_TRUE(cache_manager_->idle_activities_.Get(id, activity));
        std::lock_guard lock(activity->mutex);
        activity->last_access -= std::chrono::seconds(2);
    }

    auto indexer = cache_manager_->meta_indexer_manager_->GetMetaIndexer(id);
    ASSERT_NE(nullptr, indexer);
    auto backend = std::make_unique<PagedProbeBackend>();
    ASSERT_EQ(EC_OK, backend->Init(id, std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, backend->Open());
    auto *backend_ptr = backend.get();
    ASSERT_EQ(EC_OK, indexer->backend_manager_->persistent_backend_->Close());
    indexer->backend_manager_->persistent_backend_ = std::move(backend);

    cache_manager_->RunIdleInstanceReclaim();
    ASSERT_TRUE(cache_manager_->idle_probe_);
    ASSERT_NE(SCAN_BASE_CURSOR, cache_manager_->idle_probe_->scan.cursor);
    EXPECT_TRUE(indexer->IsIdleReclaimProbeValid());
    const size_t pages_read = backend_ptr->pages_read;

    // Write through the indexer without renewing the instance's activity.
    CacheLocationMapVector locations(1);
    PropertyMapVector properties(1);
    ASSERT_EQ(EC_OK, indexer->Put(request_context_.get(), {123}, locations, properties).ec);
    EXPECT_FALSE(indexer->IsIdleReclaimProbeValid());
    indexer.reset();

    cache_manager_->RunIdleInstanceReclaim();
    EXPECT_FALSE(cache_manager_->idle_probe_);
    EXPECT_EQ(instance, registry_manager_->GetInstanceInfo(request_context_.get(), id));
    const auto retained = cache_manager_->meta_indexer_manager_->GetMetaIndexer(id);
    ASSERT_NE(nullptr, retained);
    EXPECT_EQ(1U, retained->GetKeyCount());
    EXPECT_EQ(pages_read, backend_ptr->pages_read);

    backend_ptr->nonempty = true;
    cache_manager_->RunIdleInstanceReclaim();
    EXPECT_FALSE(retained->IsIdleReclaimProbeValid());
    EXPECT_EQ(pages_read + 1, backend_ptr->pages_read);
    cache_manager_->RunIdleInstanceReclaim();
    EXPECT_EQ(pages_read + 1, backend_ptr->pages_read);
    const auto expire_backoff = [&] {
        std::shared_ptr<CacheManager::IdleInstanceActivity> activity;
        ASSERT_TRUE(cache_manager_->idle_activities_.Get(id, activity));
        EXPECT_GT(activity->next_probe_after, activity->last_access);
        activity->next_probe_after = {};
    };
    expire_backoff();
    cache_manager_->RunIdleInstanceReclaim();
    EXPECT_EQ(pages_read + 2, backend_ptr->pages_read);

    expire_backoff();
    backend_ptr->sync_ok = false;
    const auto syncs = backend_ptr->syncs;
    cache_manager_->RunIdleInstanceReclaim();
    cache_manager_->RunIdleInstanceReclaim();
    EXPECT_EQ(syncs + 1, backend_ptr->syncs);
    EXPECT_EQ(pages_read + 2, backend_ptr->pages_read);
    EXPECT_FALSE(retained->IsIdleReclaimProbeValid());

    expire_backoff();
    backend_ptr->sync_ok = true;
    backend_ptr->nonempty = false;
    cache_manager_->RunIdleInstanceReclaim();
    ASSERT_TRUE(cache_manager_->idle_probe_);
    const auto before_disable = backend_ptr->pages_read;
    // Changing one group must invalidate its probe even if another group remains enabled.
    auto other = enabled;
    other.set_name("other_enabled_group");
    ASSERT_EQ(EC_OK, registry_manager_->CreateInstanceGroup(request_context_.get(), other));
    auto disabled = enabled;
    disabled.set_version(enabled.version() + 1);
    disabled.set_empty_instance_idle_timeout_seconds(0);
    ASSERT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(request_context_.get(), disabled, enabled.version()));
    cache_manager_->RunIdleInstanceReclaim();
    EXPECT_FALSE(cache_manager_->idle_probe_);
    EXPECT_EQ(before_disable, backend_ptr->pages_read);
    EXPECT_FALSE(retained->IsIdleReclaimProbeValid());
    ASSERT_TRUE(cache_manager_->RecordIdleInstanceAccess(id));
    std::shared_ptr<CacheManager::IdleInstanceActivity> activity;
    ASSERT_TRUE(cache_manager_->idle_activities_.Get(id, activity));
    EXPECT_FALSE(activity->observing.load());
}

TEST_F(CacheManagerTest, PendingIdleRemovalBacksOffBeforeRescanButNotRegistryCompletion) {
    class PendingBackend : public MetaLocalBackend {
    public:
        int syncs = 0;
        bool sync_ok = false;
        ErrorCode scan_result = EC_TIMEOUT;
        bool nonempty = true;

        bool SyncAll() noexcept override {
            ++syncs;
            return sync_ok;
        }
        ErrorCode ListKeys(RequestContext *,
                           const std::string &,
                           int64_t,
                           std::string &next_cursor,
                           KeyTypeVec &keys) noexcept override {
            next_cursor = SCAN_BASE_CURSOR;
            if (nonempty) {
                keys.push_back(123);
            }
            return scan_result;
        }
    };

    const std::string id = "test_instance";
    auto instance = registry_manager_->GetInstanceInfo(request_context_.get(), id);
    auto group = registry_manager_->instance_group_configs_.at("default");
    group->set_empty_instance_idle_timeout_seconds(1);
    ASSERT_EQ(EC_OK, registry_manager_->BeginIdleInstanceRemoval(instance, group, "remove-1"));
    auto indexer = cache_manager_->meta_indexer_manager_->GetMetaIndexer(id);
    ASSERT_NE(nullptr, indexer);
    auto backend = std::make_unique<PendingBackend>();
    ASSERT_EQ(EC_OK, backend->Init(id, std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, backend->Open());
    auto *probe = backend.get();
    ASSERT_EQ(EC_OK, indexer->backend_manager_->persistent_backend_->Close());
    indexer->backend_manager_->persistent_backend_ = std::move(backend);
    indexer.reset();

    cache_manager_->EnableIdleInstanceReclaim();
    cache_manager_->AllowIdleInstanceReclaim();
    const auto expect_backoff = [&](int seconds) {
        const auto before = std::chrono::steady_clock::now();
        const int syncs = probe->syncs;
        cache_manager_->RunIdleInstanceReclaim();
        auto &retry = cache_manager_->idle_pending_retry_after_.at("remove-1");
        EXPECT_GE(retry, before + std::chrono::seconds(seconds));
        EXPECT_LE(retry, std::chrono::steady_clock::now() + std::chrono::seconds(seconds));
        cache_manager_->RunIdleInstanceReclaim();
        EXPECT_EQ(syncs + 1, probe->syncs);
        retry = {};
    };
    expect_backoff(30); // SyncAll failed.
    probe->sync_ok = true;
    expect_backoff(30); // Scan timed out.
    probe->scan_result = EC_OK;
    expect_backoff(30); // Residual key.
    probe->nonempty = false;

    struct FailFirstMark : FailFinalIndexDeleteRegistryBackend {
        bool fail_mark = true;
        ErrorCode UpsertField(const std::string &key,
                              const std::string &field,
                              const std::string &value) noexcept override {
            return std::exchange(fail_mark, false) ? EC_IO_ERROR : RegistryLocalBackend::UpsertField(key, field, value);
        }
    };
    registry_manager_->storage_ = std::make_unique<FailFirstMark>();
    ASSERT_EQ(EC_OK, registry_manager_->storage_->Init(StandardUri::FromUri("local://?cluster_name=test")));
    expect_backoff(10); // Mark failed.
    {
        Stub stub;
        stub.set(ADDR(MetaIndexer, Retire), remove_instance_retire_stub::Fail);
        expect_backoff(10);
    }
    cache_manager_->RunIdleInstanceReclaim(); // Final directory deletion failed.
    ASSERT_TRUE(registry_manager_->IsInstanceRemovalRetired(id));
    EXPECT_TRUE(cache_manager_->idle_pending_retry_after_.empty());
    cache_manager_->RunIdleInstanceReclaim();
    EXPECT_EQ(nullptr, registry_manager_->GetRemovingInstanceInfo(id));
    EXPECT_TRUE(cache_manager_->idle_pending_retry_after_.empty());
}

TEST_F(CacheManagerTest, TestRegisterInstance) {
    // register same instance in each round
    {
        size_t round = 20;
        for (int i = 0; i < round; ++i) {
            const int num_threads = 2;
            auto instance_id = std::to_string(rand() % 1000);
            ;
            std::vector<std::thread> threads;
            int32_t block_size = 64;
            for (int j = 0; j < num_threads; ++j) {
                threads.emplace_back([this, &instance_id, block_size]() {
                    auto request_context =
                        std::make_unique<RequestContext>("fake_trace_" + std::to_string(rand() % 1000));
                    auto ret = cache_manager_->RegisterInstance(request_context.get(),
                                                                "default",
                                                                instance_id,
                                                                block_size,
                                                                createLocationSpecInfos(),
                                                                createModelDeployment(),
                                                                std::vector<LocationSpecGroup>(),
                                                                CacheManager::QueryType::QT_UNSPECIFIED);
                    EXPECT_EQ(EC_OK, ret.first);
                });
            }
            for (auto &t : threads) {
                t.join();
            }
        }
    }
    // register diff instance in each round
    {
        size_t round = 20;
        size_t success_count = 0;
        size_t error_count = 0;
        for (int i = 0; i < round; ++i) {
            const int num_threads = 2;
            auto instance_id = std::to_string(rand() % 1000);
            ;
            std::vector<std::thread> threads;
            int32_t block_size = 64;
            for (int j = 0; j < num_threads; ++j) {
                block_size += j;
                threads.emplace_back([&, block_size]() {
                    auto request_context =
                        std::make_unique<RequestContext>("fake_trace_" + std::to_string(rand() % 1000));
                    auto ret = cache_manager_->RegisterInstance(request_context.get(),
                                                                "default",
                                                                instance_id,
                                                                block_size,
                                                                createLocationSpecInfos(),
                                                                createModelDeployment(),
                                                                std::vector<LocationSpecGroup>(),
                                                                CacheManager::QueryType::QT_UNSPECIFIED);
                    if (ret.first == EC_OK) {
                        ++success_count;
                    } else {
                        ++error_count;
                    }
                });
            }
            for (auto &t : threads) {
                t.join();
            }
            std::cout << error_count << std::endl;
            EXPECT_EQ(true, success_count == error_count);
        }
    }
}

TEST_F(CacheManagerTest, RegisterInstanceRetriesLocalInitWithUpdatedGroup) {
    ASSERT_EQ(EC_OK, cache_manager_->RemoveInstance(request_context_.get(), "default", "test_instance"));
    UpdateIndexBackend("local", "local://?capacity=auto&num_shard_bits=auto&sample_times=0");
    ASSERT_NE(EC_OK, RegisterIndexInstance("retry"));
    const auto failed = registry_manager_->GetInstanceInfo(request_context_.get(), "retry");
    ASSERT_TRUE(failed);
    EXPECT_FALSE(registry_manager_->GetInstanceCacheSizing(*failed));
    EXPECT_EQ(nullptr, cache_manager_->meta_indexer_manager()->GetMetaIndexer("retry"));

    // Both instances use the repaired group configuration.
    UpdateIndexBackend("local", "local://?capacity=auto&num_shard_bits=auto&group_index_capacity_ratio=0.4");
    ASSERT_EQ(EC_OK, RegisterIndexInstance("peer"));
    ASSERT_EQ(EC_OK, RegisterIndexInstance("retry"));
    const auto instance = registry_manager_->GetInstanceInfo(request_context_.get(), "retry");
    ASSERT_TRUE(instance);
    const auto sizing = registry_manager_->GetInstanceCacheSizing(*instance);
    ASSERT_TRUE(sizing);
    EXPECT_EQ(400u, sizing->capacity_mib);
    EXPECT_EQ(7, sizing->shard_bits);
}

TEST_F(CacheManagerTest, RegisterInstanceFailedInitAllowsGroupRepairAfterRemoveFailure) {
    ASSERT_EQ(EC_OK, cache_manager_->RemoveInstance(request_context_.get(), "default", "test_instance"));
    UpdateIndexBackend("local", "local://?capacity=auto&num_shard_bits=auto&sample_times=0");
    ASSERT_NE(EC_OK, RegisterIndexInstance("retry"));

    RequestContext remove("remove_before_repair");
    ASSERT_NE(EC_OK, cache_manager_->RemoveInstance(&remove, "default", "retry"));
    ASSERT_TRUE(registry_manager_->GetInstanceInfo(request_context_.get(), "retry"));
    EXPECT_EQ(nullptr, registry_manager_->GetRemovingInstanceInfo("retry"));

    UpdateIndexBackend("local", "local://?capacity=auto&num_shard_bits=auto");
    RequestContext retry("remove_after_repair");
    ASSERT_EQ(EC_OK, cache_manager_->RemoveInstance(&retry, "default", "retry"));
    EXPECT_EQ(nullptr, registry_manager_->GetInstanceInfo(request_context_.get(), "retry"));
    EXPECT_EQ(nullptr, registry_manager_->GetRemovingInstanceInfo("retry"));
}

TEST_F(CacheManagerTest, RecoveredRemovalChecksBudgetOnCleanupAndRetriesAfterRepair) {
    ASSERT_EQ(EC_OK, cache_manager_->RemoveInstance(request_context_.get(), "default", "test_instance"));
    UpdateIndexBackend("local", "local://?capacity=auto&num_shard_bits=auto");
    ASSERT_EQ(EC_OK, RegisterIndexInstance("pending"));
    ASSERT_EQ(EC_OK, registry_manager_->BeginRemoveInstance(request_context_.get(), "pending"));
    ASSERT_EQ(EC_OK, cache_manager_->DoCleanup());
    ASSERT_EQ(EC_OK, registry_manager_->DoCleanup());

    // A failed recovery must not expose pending removals before the entire registry is admitted.
    registry_manager_->SetMaxTotalIndexCapacityRatio(0.70);
    ASSERT_EQ(EC_CONFIG_ERROR, registry_manager_->DoRecover());
    EXPECT_FALSE(registry_manager_->IsRecoverComplete());
    EXPECT_FALSE(registry_manager_->GetInstanceGroupConfig("default"));
    EXPECT_FALSE(registry_manager_->GetRemovingInstanceInfo("pending"));
    EXPECT_EQ(nullptr, cache_manager_->meta_indexer_manager()->GetMetaIndexer("pending"));

    registry_manager_->SetMaxTotalIndexCapacityRatio(0.80);
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    ASSERT_TRUE(registry_manager_->GetRemovingInstanceInfo("pending"));
    ASSERT_EQ(EC_OK, cache_manager_->DoRecoverOnce());
    RequestContext retry("delete_after_repair");
    EXPECT_EQ(EC_OK, cache_manager_->RemoveInstance(&retry, "default", "pending"));
    EXPECT_EQ(nullptr, registry_manager_->GetRemovingInstanceInfo("pending"));
}

TEST_F(CacheManagerTest, RegisterInstanceSharesGroupBudgetAfterRedisInitFailure) {
    ASSERT_EQ(EC_OK, cache_manager_->RemoveInstance(request_context_.get(), "default", "test_instance"));
    UpdateIndexBackend("redis", ""); // The empty URI fails before opening a connection.
    ASSERT_NE(EC_OK, RegisterIndexInstance("retry"));
    ASSERT_TRUE(registry_manager_->GetInstanceInfo(request_context_.get(), "retry"));

    UpdateIndexBackend("local", "local://?capacity=auto&num_shard_bits=auto&group_index_capacity_ratio=0.5");
    ASSERT_EQ(EC_OK, RegisterIndexInstance("peer"));
    // The second instance shares the 500 MiB group limit, even with only 300 MiB unassigned.
    ASSERT_EQ(EC_OK, RegisterIndexInstance("retry"));
    const auto instance = registry_manager_->GetInstanceInfo(request_context_.get(), "retry");
    ASSERT_TRUE(instance);
    const auto sizing = registry_manager_->GetInstanceCacheSizing(*instance);
    ASSERT_TRUE(sizing);
    EXPECT_EQ(500u, sizing->capacity_mib);
    EXPECT_EQ(7, sizing->shard_bits);
    EXPECT_DOUBLE_EQ(0.5, sizing->group_index_capacity_ratio);
}

TEST_F(CacheManagerTest, TestRegisterInstanceRejectsDifferentInstanceGroup) {
    auto [ec, storage_configs] = cache_manager_->RegisterInstance(request_context_.get(),
                                                                  "different_group",
                                                                  "test_instance",
                                                                  64,
                                                                  createLocationSpecInfos(),
                                                                  createModelDeployment(),
                                                                  {},
                                                                  CacheManager::QueryType::QT_UNSPECIFIED);
    EXPECT_EQ(EC_DUPLICATE_ENTITY, ec);
    EXPECT_TRUE(storage_configs.empty());
    const auto existing = registry_manager_->GetInstanceInfo(request_context_.get(), "test_instance");
    ASSERT_NE(nullptr, existing);
    EXPECT_EQ("default", existing->instance_group_name());
    EXPECT_NE(std::string::npos, request_context_->error_tracer()->ToJsonString().find("instance_group_name"));
}

TEST_F(CacheManagerTest, TestRegisterInstanceReturnsTieredMigrationStorageConfigs) {
    const std::string migration_source = "nfs_migration_source";
    const std::string migration_target = "nfs_migration_target";
    ASSERT_TRUE(RegisterNfsStorage(migration_source));
    ASSERT_TRUE(RegisterNfsStorage(migration_target));

    auto [group_ec, instance_group] = registry_manager_->GetInstanceGroup(request_context_.get(), "default");
    ASSERT_EQ(EC_OK, group_ec);
    ASSERT_NE(nullptr, instance_group);
    const auto original_storage_candidates = instance_group->storage_candidates();
    ASSERT_EQ(std::vector<std::string>({"nfs_01"}), original_storage_candidates);

    EnableTieredMigrationStrategy("default", migration_source, migration_target);
    auto [register_ec, storage_configs] = cache_manager_->RegisterInstance(request_context_.get(),
                                                                           "default",
                                                                           "tiered_sdk_config_instance",
                                                                           64,
                                                                           createLocationSpecInfos(),
                                                                           createModelDeployment(),
                                                                           std::vector<LocationSpecGroup>(),
                                                                           CacheManager::QueryType::QT_UNSPECIFIED);
    ASSERT_EQ(EC_OK, register_ec);

    std::vector<std::shared_ptr<StorageConfig>> returned_configs;
    ASSERT_TRUE(Jsonizable::FromJsonString(storage_configs, returned_configs));
    std::set<std::string> returned_storage_names;
    for (const auto &config : returned_configs) {
        ASSERT_NE(nullptr, config);
        returned_storage_names.insert(config->global_unique_name());
    }
    EXPECT_EQ((std::set<std::string>{"nfs_01", migration_source, migration_target}), returned_storage_names);
    EXPECT_EQ(original_storage_candidates, instance_group->storage_candidates());
}

TEST_F(CacheManagerTest, TestRemoveInstance) {
    cache_manager_->RegisterInstance(request_context_.get(),
                                     "default",
                                     "placeholder_id",
                                     64,
                                     createLocationSpecInfos(),
                                     createModelDeployment(),
                                     std::vector<LocationSpecGroup>(),
                                     CacheManager::QueryType::QT_UNSPECIFIED);
    {
        auto [ec, ptr] = cache_manager_->GetInstanceInfo(request_context_.get(), "placeholder_id");
        ASSERT_EQ(ErrorCode::EC_OK, ec);
        ASSERT_NE(nullptr, ptr);
    }

    std::vector<std::int64_t> keys;
    for (std::int64_t i = 0; i < 65; ++i) {
        keys.push_back(i);
    }

    auto [ec0, _info] =
        cache_manager_->StartWriteCache(request_context_.get(), "placeholder_id", keys, {}, {}, 100000000);

    std::weak_ptr<MetaIndexer> removed_indexer =
        cache_manager_->meta_indexer_manager()->GetMetaIndexer("placeholder_id");
    ASSERT_FALSE(removed_indexer.expired());

    auto ec1 = cache_manager_->RemoveInstance(request_context_.get(), "default", "placeholder_id");
    ASSERT_EQ(ErrorCode::EC_OK, ec1);
    BlockMask block_mask = static_cast<std::size_t>(0);

    {
        auto [ec, ptr] = cache_manager_->GetInstanceInfo(request_context_.get(), "placeholder_id");
        ASSERT_NE(ErrorCode::EC_OK, ec);
        ASSERT_EQ(nullptr, ptr);
    }

    EXPECT_EQ(nullptr, cache_manager_->meta_searcher_manager_->GetMetaSearcher("placeholder_id"));
    EXPECT_EQ(nullptr, cache_manager_->meta_indexer_manager()->GetMetaIndexer("placeholder_id"));
    EXPECT_TRUE(removed_indexer.expired());

    auto [ec2, cache_metas] =
        cache_manager_->GetCacheMeta(request_context_.get(), "placeholder_id", keys, {}, block_mask, 0);
    EXPECT_EQ(ErrorCode::EC_INSTANCE_NOT_EXIST, ec2);
    EXPECT_TRUE(cache_metas.cache_locations_view().empty());
    EXPECT_TRUE(cache_metas.metas().empty());
}

TEST_F(CacheManagerTest, TestRegisterSameInstanceRejectedWhileSearcherDrainsAndRetriesAfterRemoval) {
    const std::string instance_id = "lifecycle_instance";
    const auto register_instance = [&]() {
        RequestContext context("register_lifecycle_instance");
        return cache_manager_
            ->RegisterInstance(&context,
                               "default",
                               instance_id,
                               64,
                               createLocationSpecInfos(),
                               createModelDeployment(),
                               std::vector<LocationSpecGroup>(),
                               CacheManager::QueryType::QT_UNSPECIFIED)
            .first;
    };
    ASSERT_EQ(EC_OK, register_instance());

    auto old_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher(instance_id);
    ASSERT_NE(nullptr, old_searcher);
    std::weak_ptr<MetaIndexer> old_indexer = cache_manager_->meta_indexer_manager()->GetMetaIndexer(instance_id);

    auto remove_future = std::async(std::launch::async, [&]() {
        RequestContext context("remove_lifecycle_instance");
        return cache_manager_->RemoveInstance(&context, "default", instance_id);
    });
    for (int i = 0; i < 3000 && registry_manager_->GetInstanceInfo(request_context_.get(), instance_id); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(nullptr, registry_manager_->GetInstanceInfo(request_context_.get(), instance_id));

    std::atomic<bool> register_started{false};
    auto register_future = std::async(std::launch::async, [&]() {
        register_started.store(true, std::memory_order_release);
        return register_instance();
    });
    while (!register_started.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    const auto register_status = register_future.wait_for(std::chrono::seconds(2));
    old_searcher.reset();
    EXPECT_EQ(std::future_status::ready, register_status);
    EXPECT_EQ(EC_ERROR, register_future.get()); // removal tombstone blocks the same ID without holding the global lock
    EXPECT_EQ(EC_OK, remove_future.get());
    EXPECT_EQ(EC_OK, register_instance());
    EXPECT_TRUE(old_indexer.expired());
    EXPECT_NE(nullptr, cache_manager_->meta_searcher_manager_->GetMetaSearcher(instance_id));
    EXPECT_NE(nullptr, cache_manager_->meta_indexer_manager()->GetMetaIndexer(instance_id));
}

TEST_F(CacheManagerTest, TestRemoveInstanceSearcherDrainTimeoutRetainsRetryPath) {
    auto searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("test_instance");
    ASSERT_NE(nullptr, searcher);

    auto remove = std::async(std::launch::async, [this] {
        RequestContext context("remove_searcher_drain_timeout");
        return cache_manager_->RemoveInstance(&context, "default", "test_instance");
    });
    const auto status = remove.wait_for(std::chrono::seconds(7));
    EXPECT_EQ(std::future_status::ready, status);
    EXPECT_EQ(nullptr, cache_manager_->meta_searcher_manager_->GetMetaSearcher("test_instance"));
    EXPECT_NE(nullptr, registry_manager_->GetRemovingInstanceInfo("test_instance"));
    searcher.reset();
    EXPECT_EQ(EC_TIMEOUT, remove.get());

    RequestContext retry("retry_searcher_drain_timeout");
    EXPECT_EQ(EC_OK, cache_manager_->RemoveInstance(&retry, "default", "test_instance"));
    EXPECT_EQ(nullptr, registry_manager_->GetRemovingInstanceInfo("test_instance"));
}

TEST_F(CacheManagerTest, RemoveInstanceCannotRetireMetadataAfterLosingItsEpochDuringDrain) {
    auto epoch = std::make_shared<std::atomic<uint64_t>>(7);
    cache_manager_->SetPrimaryEpochProvider([epoch] { return epoch->load(); });
    auto indexer = cache_manager_->meta_indexer_manager()->GetMetaIndexer("test_instance");
    ASSERT_NE(nullptr, indexer);
    auto remove = std::async(std::launch::async, [this] {
        RequestContext context("remove_indexer_epoch_change");
        return cache_manager_->RemoveInstance(&context, "default", "test_instance");
    });
    for (int i = 0; i < 3000 && cache_manager_->meta_indexer_manager()->GetMetaIndexer("test_instance"); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(nullptr, cache_manager_->meta_indexer_manager()->GetMetaIndexer("test_instance"));
    epoch->store(8);
    indexer.reset();
    EXPECT_NE(EC_OK, remove.get());
    EXPECT_NE(nullptr, cache_manager_->meta_indexer_manager()->GetMetaIndexer("test_instance"));
    EXPECT_NE(nullptr, registry_manager_->GetRemovingInstanceInfo("test_instance"));
    RequestContext retry("retry_removal_on_new_epoch");
    EXPECT_EQ(EC_OK, cache_manager_->RemoveInstance(&retry, "default", "test_instance"));
}

TEST_F(CacheManagerTest, RevokedWriteRollbackCannotDeleteLocationsInNewEpoch) {
    auto searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("test_instance");
    auto location = std::make_shared<CacheLocation>(
        DataStorageType::DATA_STORAGE_TYPE_DUMMY,
        1,
        std::vector<LocationSpec>{LocationSpec("tp0", "dummy://hot_01/revoked?size=1")});
    std::vector<std::string> ids;
    ASSERT_EQ(EC_OK, BatchAddLocationForTest(searcher, request_context_.get(), {42}, {location}, ids));
    ASSERT_EQ(1u, ids.size());
    cache_manager_->SetPrimaryEpochProvider([] { return uint64_t{8}; });
    cache_manager_->RollbackAddLocations(
        request_context_.get(), "test_instance", searcher, {42}, {location}, {{EC_ERROR, ids[0]}}, 7);
    auto indexer = cache_manager_->meta_indexer_manager()->GetMetaIndexer("test_instance");
    CacheLocationMapVector locations;
    ASSERT_EQ(EC_OK, indexer->GetLocations(request_context_.get(), {42}, locations).ec);
    ASSERT_EQ(1u, locations.size());
    EXPECT_EQ(1u, locations.front().count(ids.front()));
}

TEST_F(CacheManagerTest, TestRemoveInstanceIndexerDrainWaitExceedsDefaultTimeout) {
    std::shared_ptr<MetaIndexer> indexer = cache_manager_->meta_indexer_manager()->GetMetaIndexer("test_instance");
    ASSERT_NE(nullptr, indexer);

    auto remove = std::async(std::launch::async, [this] {
        RequestContext context("remove_indexer_drain_wait");
        return cache_manager_->RemoveInstance(&context, "default", "test_instance");
    });
    const auto status = remove.wait_for(std::chrono::seconds(7));
    EXPECT_EQ(std::future_status::timeout, status);
    EXPECT_EQ(nullptr, cache_manager_->meta_indexer_manager()->GetMetaIndexer("test_instance"));
    EXPECT_NE(nullptr, registry_manager_->GetRemovingInstanceInfo("test_instance"));
    indexer.reset();
    EXPECT_EQ(EC_OK, remove.get());
    EXPECT_EQ(nullptr, registry_manager_->GetRemovingInstanceInfo("test_instance"));
}

TEST_F(CacheManagerTest, RemoveInstanceDrainsDeleteLeaseAfterIndexerDetach) {
    AddDummyLocationsForTrim(1, "hot_01");
    auto &executor = *cache_manager_->schedule_plan_executor_;
    auto pending =
        executor.PrepareDeleteTask(CacheMetaDelRequest{"test_instance", {0}}, executor.Deletes().Generation());
    ASSERT_TRUE(pending.needs_physical_delete);
    // FreeBusy holds the lease but only a weak indexer while waiting to retry.
    pending.indexer.reset();
    auto remove = std::async(std::launch::async, [this] {
        RequestContext context("remove_during_delete_backoff");
        return cache_manager_->RemoveInstance(&context, "default", "test_instance");
    });
    auto &manager = *cache_manager_->meta_indexer_manager_;
    for (int i = 0; i < 3000 && manager.GetMetaIndexer("test_instance"); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(nullptr, manager.GetMetaIndexer("test_instance"));
    EXPECT_EQ(std::future_status::timeout, remove.wait_for(std::chrono::milliseconds(50)));
    pending.lease.reset();
    EXPECT_EQ(EC_OK, remove.get());
    EXPECT_FALSE(executor.HasActiveDeletes("test_instance"));
    EXPECT_EQ(nullptr, registry_manager_->GetRemovingInstanceInfo("test_instance"));
}

TEST_F(CacheManagerTest, TestRemoveInstanceAllowsRegistrationDuringTrimButRejectsDuplicateRemoval) {
    AddDummyLocationsForTrim(1, "hot_01");
    auto data_storage_manager = registry_manager_->data_storage_manager();
    auto blocking_backend = std::make_shared<BlockingDeleteBackend>(data_storage_manager->storage_map_.at("hot_01"));
    data_storage_manager->storage_map_["hot_01"] = blocking_backend;

    auto remove_future = std::async(std::launch::async, [this] {
        RequestContext context("remove_during_trim");
        return cache_manager_->RemoveInstance(&context, "default", "test_instance");
    });
    if (!blocking_backend->WaitForActiveDeletes(1, std::chrono::seconds(5))) {
        blocking_backend->ReleaseDeletes();
        EXPECT_EQ(EC_OK, remove_future.get());
        FAIL() << "RemoveInstance did not reach storage deletion";
    }
    EXPECT_EQ(nullptr, cache_manager_->meta_indexer_manager()->GetMetaIndexer("test_instance"));
    RequestContext trim_context("trim_during_remove");
    EXPECT_EQ(
        EC_INSTANCE_NOT_EXIST,
        cache_manager_->TrimCache(&trim_context, "test_instance", proto::meta::TrimStrategy::TS_REMOVE_ALL_CACHE));

    auto register_other = std::async(std::launch::async, [this] {
        RequestContext context("register_other_during_trim");
        return cache_manager_
            ->RegisterInstance(&context,
                               "default",
                               "unrelated_instance",
                               64,
                               createLocationSpecInfos(),
                               createModelDeployment(),
                               std::vector<LocationSpecGroup>(),
                               CacheManager::QueryType::QT_UNSPECIFIED)
            .first;
    });
    const auto other_status = register_other.wait_for(std::chrono::seconds(2));

    auto register_same = std::async(std::launch::async, [this] {
        RequestContext context("register_same_during_trim");
        return cache_manager_
            ->RegisterInstance(&context,
                               "default",
                               "test_instance",
                               64,
                               createLocationSpecInfos(),
                               createModelDeployment(),
                               std::vector<LocationSpecGroup>(),
                               CacheManager::QueryType::QT_UNSPECIFIED)
            .first;
    });
    const auto same_status = register_same.wait_for(std::chrono::seconds(2));

    std::atomic<bool> duplicate_started{false};
    auto duplicate_remove = std::async(std::launch::async, [this, &duplicate_started] {
        duplicate_started.store(true, std::memory_order_release);
        RequestContext context("duplicate_remove_during_trim");
        return cache_manager_->RemoveInstance(&context, "default", "test_instance");
    });
    while (!duplicate_started.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    const auto duplicate_status = duplicate_remove.wait_for(std::chrono::seconds(2));

    blocking_backend->ReleaseDeletes();
    EXPECT_EQ(std::future_status::ready, other_status);
    EXPECT_EQ(EC_OK, register_other.get());
    EXPECT_EQ(std::future_status::ready, same_status);
    EXPECT_NE(EC_OK, register_same.get());
    EXPECT_EQ(std::future_status::ready, duplicate_status);
    EXPECT_EQ(EC_OK, remove_future.get());
    EXPECT_EQ(EC_EXIST, duplicate_remove.get());
}

TEST_F(CacheManagerTest, TestRemoveDistinctInstancesConcurrentlyButBlockStorageMutation) {
    const std::string other_instance = "other_instance";
    ASSERT_EQ(EC_OK,
              cache_manager_
                  ->RegisterInstance(request_context_.get(),
                                     "default",
                                     other_instance,
                                     64,
                                     createLocationSpecInfos(),
                                     createModelDeployment(),
                                     std::vector<LocationSpecGroup>(),
                                     CacheManager::QueryType::QT_UNSPECIFIED)
                  .first);
    AddDummyLocationsForTrim(1, "hot_01");
    AddDummyLocationsForTrim(1, "hot_01", other_instance);

    auto data_storage_manager = registry_manager_->data_storage_manager();
    auto blocking_backend = std::make_shared<BlockingDeleteBackend>(data_storage_manager->storage_map_.at("hot_01"));
    data_storage_manager->storage_map_["hot_01"] = blocking_backend;

    auto remove_first = std::async(std::launch::async, [this] {
        RequestContext context("remove_first_instance");
        return cache_manager_->RemoveInstance(&context, "default", "test_instance");
    });
    if (!blocking_backend->WaitForActiveDeletes(1, std::chrono::seconds(5))) {
        blocking_backend->ReleaseDeletes();
        EXPECT_EQ(EC_OK, remove_first.get());
        FAIL() << "first removal did not reach storage deletion";
    }

    auto remove_second = std::async(std::launch::async, [this, &other_instance] {
        RequestContext context("remove_second_instance");
        return cache_manager_->RemoveInstance(&context, "default", other_instance);
    });
    if (!blocking_backend->WaitForActiveDeletes(2, std::chrono::seconds(5))) {
        blocking_backend->ReleaseDeletes();
        EXPECT_EQ(EC_OK, remove_first.get());
        EXPECT_EQ(EC_OK, remove_second.get());
        FAIL() << "distinct instance removals did not overlap";
    }

    std::atomic<bool> storage_mutation_started{false};
    auto storage_mutation = std::async(std::launch::async, [this, &storage_mutation_started] {
        storage_mutation_started.store(true, std::memory_order_release);
        std::unique_lock<std::shared_mutex> guard(cache_manager_->metrics_lifecycle()->removal_mut_);
    });
    while (!storage_mutation_started.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    EXPECT_EQ(std::future_status::timeout, storage_mutation.wait_for(std::chrono::milliseconds(50)));

    blocking_backend->ReleaseDeletes();
    EXPECT_EQ(EC_OK, remove_first.get());
    EXPECT_EQ(EC_OK, remove_second.get());
    EXPECT_EQ(std::future_status::ready, storage_mutation.wait_for(std::chrono::seconds(2)));
    storage_mutation.get();
}

TEST_F(CacheManagerTest, TestRemoveInstanceRetriesAfterMetadataDeleteFailure) {
    {
        Stub stub;
        stub.set(ADDR(MetaIndexer, Retire), remove_instance_retire_stub::Fail);
        RequestContext ctx("remove_finalize_failure");
        EXPECT_EQ(EC_ERROR, cache_manager_->RemoveInstance(&ctx, "default", "test_instance"));
    }
    ASSERT_NE(nullptr, registry_manager_->GetRemovingInstanceInfo("test_instance"));
    ASSERT_NE(nullptr, cache_manager_->meta_indexer_manager()->GetMetaIndexer("test_instance"));
    EXPECT_EQ(nullptr, cache_manager_->meta_searcher_manager_->GetMetaSearcher("test_instance"));
    EXPECT_NE(EC_OK,
              cache_manager_
                  ->RegisterInstance(request_context_.get(),
                                     "default",
                                     "test_instance",
                                     64,
                                     createLocationSpecInfos(),
                                     createModelDeployment(),
                                     std::vector<LocationSpecGroup>(),
                                     CacheManager::QueryType::QT_UNSPECIFIED)
                  .first);

    RequestContext retry_ctx("remove_finalize_retry");
    EXPECT_EQ(EC_OK, cache_manager_->RemoveInstance(&retry_ctx, "default", "test_instance"));
    EXPECT_EQ(nullptr, registry_manager_->GetRemovingInstanceInfo("test_instance"));
    EXPECT_EQ(nullptr, cache_manager_->meta_indexer_manager()->GetMetaIndexer("test_instance"));
}

TEST_F(CacheManagerTest, TestRemoveInstanceRetainsIndexerAfterTrimFailure) {
    {
        Stub stub;
        stub.set(ADDR(MetaIndexer, TrimResidues), remove_instance_trim_stub::Fail);
        RequestContext ctx("remove_trim_failure");
        EXPECT_EQ(EC_ERROR, cache_manager_->RemoveInstance(&ctx, "default", "test_instance"));
    }
    ASSERT_NE(nullptr, registry_manager_->GetRemovingInstanceInfo("test_instance"));
    ASSERT_NE(nullptr, cache_manager_->meta_indexer_manager()->GetMetaIndexer("test_instance"));
    RequestContext retry_ctx("remove_trim_retry");
    EXPECT_EQ(EC_OK,
              cache_manager_->TrimCache(&retry_ctx, "test_instance", proto::meta::TrimStrategy::TS_REMOVE_ALL_CACHE));
    EXPECT_EQ(EC_OK, cache_manager_->RemoveInstance(&retry_ctx, "default", "test_instance"));
    EXPECT_EQ(nullptr, registry_manager_->GetRemovingInstanceInfo("test_instance"));
}

TEST_F(CacheManagerTest, TestRemoveInstanceRetriesAfterRegistryCompletionFailure) {
    auto backend = std::make_unique<FailFinalIndexDeleteRegistryBackend>();
    ASSERT_EQ(EC_OK, backend->Init(StandardUri::FromUri("local://?cluster_name=test")));
    registry_manager_->storage_ = std::move(backend);
    RequestContext ctx("remove_registry_completion_failure");
    EXPECT_EQ(EC_ERROR, cache_manager_->RemoveInstance(&ctx, "default", "test_instance"));
    ASSERT_NE(nullptr, registry_manager_->GetRemovingInstanceInfo("test_instance"));
    EXPECT_TRUE(registry_manager_->IsInstanceRemovalRetired("test_instance"));
    EXPECT_EQ(nullptr, cache_manager_->meta_indexer_manager()->GetMetaIndexer("test_instance"));

    Stub stub;
    stub.set(ADDR(MetaIndexer, TrimResidues), remove_instance_trim_stub::Fail);
    RequestContext retry_ctx("remove_registry_completion_retry");
    EXPECT_EQ(EC_OK, cache_manager_->RemoveInstance(&retry_ctx, "default", "test_instance"));
    EXPECT_EQ(nullptr, registry_manager_->GetRemovingInstanceInfo("test_instance"));
    EXPECT_EQ(nullptr, cache_manager_->meta_indexer_manager()->GetMetaIndexer("test_instance"));
}

TEST_F(CacheManagerTest, TestRemoveInstanceDeletesEmptyLocationKey) {
    std::shared_ptr<MetaIndexer> indexer = cache_manager_->meta_indexer_manager()->GetMetaIndexer("test_instance");
    ASSERT_NE(nullptr, indexer);
    CacheLocationMapVector locations(1);
    PropertyMapVector properties(1);
    ASSERT_EQ(EC_OK, indexer->Put(request_context_.get(), {123}, locations, properties).ec);
    indexer.reset();

    RequestContext context("remove_empty_location_key");
    EXPECT_EQ(EC_OK, cache_manager_->RemoveInstance(&context, "default", "test_instance"));
    EXPECT_EQ(nullptr, registry_manager_->GetRemovingInstanceInfo("test_instance"));
}

TEST_F(CacheManagerTest, TestRemoveInstanceTrimRoundLimitRetainsRetryPath) {
    std::shared_ptr<MetaIndexer> indexer = cache_manager_->meta_indexer_manager()->GetMetaIndexer("test_instance");
    ASSERT_NE(nullptr, indexer);
    auto backend = std::make_unique<NoOpDeleteMetaLocalBackend>();
    ASSERT_EQ(EC_OK, backend->Init("test_instance", std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, backend->Open());
    auto *backend_ptr = backend.get();
    indexer->backend_manager_->persistent_backend_->Close();
    indexer->backend_manager_->persistent_backend_ = std::move(backend);
    indexer->backend_manager_->cache_backend_.reset();

    CacheLocationMapVector locations(1);
    PropertyMapVector properties(1);
    ASSERT_EQ(EC_OK, indexer->Put(request_context_.get(), {123}, locations, properties).ec);
    indexer.reset();

    RequestContext context("remove_trim_round_limit");
    EXPECT_EQ(EC_ERROR, cache_manager_->RemoveInstance(&context, "default", "test_instance"));
    ASSERT_NE(nullptr, registry_manager_->GetRemovingInstanceInfo("test_instance"));
    ASSERT_NE(nullptr, cache_manager_->meta_indexer_manager()->GetMetaIndexer("test_instance"));
    EXPECT_EQ(5, backend_ptr->dropped_deletes());

    backend_ptr->AllowDeletes();
    RequestContext retry_context("retry_trim_round_limit");
    EXPECT_EQ(EC_OK, cache_manager_->RemoveInstance(&retry_context, "default", "test_instance"));
    EXPECT_EQ(nullptr, registry_manager_->GetRemovingInstanceInfo("test_instance"));
}

TEST_F(CacheManagerTest, TestRemoveInstanceDeletesPersistedMetadataBeforeSameIdRegister) {
    const std::string instance_id = "persistent_remove_instance";
    auto group = registry_manager_->instance_group_configs_.at("default");
    auto indexer_config = group->cache_config_->meta_indexer_config_;
    indexer_config->SetMaxKeyCount(8);
    indexer_config->SetMutexShardNum(8);
    auto backend_config = std::make_shared<MetaStorageBackendConfig>("dummy");
    backend_config->SetStorageUri("file://" + GetPrivateTestRuntimeDataPath() + "persistent_remove");
    indexer_config->SetMetaStorageBackendConfig(backend_config);

    const auto register_instance = [&]() {
        return cache_manager_
            ->RegisterInstance(request_context_.get(),
                               "default",
                               instance_id,
                               64,
                               createLocationSpecInfos(),
                               createModelDeployment(),
                               std::vector<LocationSpecGroup>(),
                               CacheManager::QueryType::QT_UNSPECIFIED)
            .first;
    };
    ASSERT_EQ(EC_OK, register_instance());
    std::shared_ptr<MetaIndexer> indexer = cache_manager_->meta_indexer_manager()->GetMetaIndexer(instance_id);
    ASSERT_NE(nullptr, indexer);
    indexer->key_count_.store(8);
    indexer->PersistMetaData();
    indexer.reset();

    RequestContext remove_context("remove_persisted_metadata");
    ASSERT_EQ(EC_OK, cache_manager_->RemoveInstance(&remove_context, "default", instance_id));
    ASSERT_EQ(EC_OK, register_instance());
    std::shared_ptr<MetaIndexer> fresh_indexer = cache_manager_->meta_indexer_manager()->GetMetaIndexer(instance_id);
    ASSERT_NE(nullptr, fresh_indexer);
    EXPECT_EQ(0, fresh_indexer->GetKeyCount());
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    EXPECT_EQ(EC_OK, fresh_indexer->Put(request_context_.get(), {1}, locations, properties).ec);
}

TEST_F(CacheManagerTest, TestRemoveInstanceTrimsAllPersistedDummyPages) {
    const std::string instance_id = "paged_remove_instance";
    auto group = registry_manager_->instance_group_configs_.at("default");
    auto backend_config = std::make_shared<MetaStorageBackendConfig>("dummy");
    backend_config->SetStorageUri("file://" + GetPrivateTestRuntimeDataPath() + "paged_remove");
    group->cache_config_->meta_indexer_config_->SetMetaStorageBackendConfig(backend_config);

    const auto register_instance = [&]() {
        return cache_manager_
            ->RegisterInstance(request_context_.get(),
                               "default",
                               instance_id,
                               64,
                               createLocationSpecInfos(),
                               createModelDeployment(),
                               std::vector<LocationSpecGroup>(),
                               CacheManager::QueryType::QT_UNSPECIFIED)
            .first;
    };
    ASSERT_EQ(EC_OK, register_instance());
    std::vector<std::int64_t> keys;
    for (std::int64_t key = 0; key < 1400; ++key) {
        keys.push_back(key);
    }
    ASSERT_EQ(EC_OK,
              cache_manager_->StartWriteCache(request_context_.get(), instance_id, keys, {}, {}, 100000000).first);

    RequestContext remove_context("remove_paged_dummy_cache");
    ASSERT_EQ(EC_OK, cache_manager_->RemoveInstance(&remove_context, "default", instance_id));
    ASSERT_EQ(EC_OK, register_instance());
    std::shared_ptr<MetaIndexer> indexer = cache_manager_->meta_indexer_manager()->GetMetaIndexer(instance_id);
    ASSERT_NE(nullptr, indexer);
    KeyVector remaining;
    std::string cursor;
    ASSERT_EQ(EC_OK, indexer->Scan(request_context_.get(), SCAN_BASE_CURSOR, 1, cursor, remaining));
    EXPECT_TRUE(remaining.empty());
}

TEST_F(CacheManagerTest, TestRemoveInstanceDuringMetaRecoveryTransition) {
    class TransitioningScanBackend : public MetaLocalBackend {
    public:
        TransitioningScanBackend(MetaStorageBackendManager &manager, bool &transitioned)
            : manager_(manager), transitioned_(transitioned) {}

        ErrorCode ListKeys(RequestContext *context,
                           const std::string &cursor,
                           int64_t limit,
                           std::string &next_cursor,
                           KeyTypeVec &keys) noexcept override {
            if (cursor == "999999") {
                return MetaLocalBackend::ListKeys(context, saved_cursor_, limit, next_cursor, keys);
            }
            const ErrorCode ec = MetaLocalBackend::ListKeys(context, cursor, limit, next_cursor, keys);
            if (ec == EC_OK && !transitioned_ && cursor == SCAN_BASE_CURSOR && next_cursor != SCAN_BASE_CURSOR) {
                saved_cursor_ = next_cursor;
                next_cursor = "999999";
                manager_.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);
                transitioned_ = true;
            }
            return ec;
        }

    private:
        MetaStorageBackendManager &manager_;
        bool &transitioned_;
        std::string saved_cursor_;
    };

    std::shared_ptr<MetaIndexer> indexer = cache_manager_->meta_indexer_manager_->GetMetaIndexer("test_instance");
    ASSERT_NE(nullptr, indexer);
    auto &backend_manager = *indexer->backend_manager_;
    auto config = std::make_shared<MetaStorageBackendConfig>();
    bool transitioned = false;
    auto persistent = std::make_unique<TransitioningScanBackend>(backend_manager, transitioned);
    auto cache = std::make_unique<MetaLocalBackend>();
    ASSERT_EQ(EC_OK, persistent->Init("test_instance", config));
    ASSERT_EQ(EC_OK, persistent->Open());
    ASSERT_EQ(EC_OK, cache->Init("test_instance", config));
    ASSERT_EQ(EC_OK, cache->Open());
    ASSERT_EQ(EC_OK, backend_manager.persistent_backend_->Close());
    backend_manager.persistent_backend_ = std::move(persistent);
    backend_manager.cache_backend_ = std::move(cache);
    backend_manager.recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover);
    indexer.reset();

    AddDummyLocationsForTrim(1024, "hot_01");
    RequestContext context("remove_during_meta_recovery_transition");
    EXPECT_EQ(EC_OK, cache_manager_->RemoveInstance(&context, "default", "test_instance"));
    EXPECT_TRUE(transitioned);
    EXPECT_EQ(nullptr, registry_manager_->GetRemovingInstanceInfo("test_instance"));
    EXPECT_EQ(nullptr, cache_manager_->meta_indexer_manager_->GetMetaIndexer("test_instance"));
}

TEST_F(CacheManagerTest, TestRemoveInstanceKeepsRegistrationWhileCopyPrepareIsCancelling) {
    const std::string instance_id = "remove_active_copy";
    ASSERT_EQ(EC_OK,
              cache_manager_
                  ->RegisterInstance(request_context_.get(),
                                     "default",
                                     instance_id,
                                     64,
                                     createLocationSpecInfos(),
                                     createModelDeployment(),
                                     {},
                                     CacheManager::QueryType::QT_UNSPECIFIED)
                  .first);
    const auto original = registry_manager_->GetInstanceInfo(request_context_.get(), instance_id);
    auto manager = cache_manager_->migration_manager_;
    MigrationManager::CopyTaskContext task;
    task.instance_id = instance_id;
    task.block_key = 123;
    task.copy_execution_mode = MigrationCopyExecutionMode::ASYNC_REQUIRED;
    task.state = MigrationManager::CopyTaskState::kPreparing;
    {
        std::lock_guard<std::mutex> lock(manager->task_mutex_);
        manager->active_tasks_by_instance_[instance_id][task.block_key] = task;
    }

    // Cancellation does not release a preparation still owned by its submitter.
    // The bounded drain must leave the instance registered until that owner exits.
    EXPECT_EQ(EC_TIMEOUT, cache_manager_->RemoveInstance(request_context_.get(), "default", instance_id));
    EXPECT_EQ(original, registry_manager_->GetInstanceInfo(request_context_.get(), instance_id));
    {
        std::lock_guard<std::mutex> lock(manager->task_mutex_);
        EXPECT_EQ(MigrationManager::CopyTaskState::kPrepareCancelling,
                  manager->active_tasks_by_instance_.at(instance_id).at(task.block_key).state);
        manager->active_tasks_by_instance_.erase(instance_id);
    }
    EXPECT_EQ(EC_OK, cache_manager_->RemoveInstance(request_context_.get(), "default", instance_id));
    EXPECT_EQ(nullptr, registry_manager_->GetInstanceInfo(request_context_.get(), instance_id));
}

// RemoveInstance 的 per-instance draining 不得读写全局 Reclaimer pause 状态。
// Registry stub 在 drain 与删除的边界观察中间状态：false 场景验证删除 A 不会暂停
// 其他 instance；true 场景验证错误返回不会 Resume 掉 Server 生命周期的既有暂停。
TEST_F(CacheManagerTest, TestRemoveInstanceDoesNotChangeGlobalReclaimerPauseState) {
    Stub stub;
    stub.set(ADDR(RegistryManager, BeginRemoveInstance), remove_instance_reclaimer_state_stub::RemoveInstance_stub);

    auto verify_pause_state = [&](bool initially_paused) {
        if (initially_paused) {
            cache_manager_->PauseReclaimer();
        } else {
            cache_manager_->ResumeReclaimer();
        }
        ASSERT_EQ(initially_paused, cache_manager_->cache_reclaimer()->IsPaused());

        remove_instance_reclaimer_state_stub::Reset(cache_manager_->cache_reclaimer().get());
        RequestContext ctx(initially_paused ? "remove_instance_paused" : "remove_instance_running");
        EXPECT_EQ(EC_ERROR, cache_manager_->RemoveInstance(&ctx, "default", "test_instance"));
        EXPECT_TRUE(remove_instance_reclaimer_state_stub::called);
        EXPECT_EQ(initially_paused, remove_instance_reclaimer_state_stub::observed_paused);
        EXPECT_EQ(initially_paused, cache_manager_->cache_reclaimer()->IsPaused());
    };

    verify_pause_state(false);
    verify_pause_state(true);
    cache_manager_->ResumeReclaimer();
}

TEST_F(CacheManagerTest, TestRecover) {
    auto expected = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("test_instance");
    ASSERT_TRUE(meta_searcher);
    ASSERT_TRUE(meta_searcher->meta_indexer_);
    ASSERT_EQ("test_instance", meta_searcher->meta_indexer_->instance_id_);
    std::shared_ptr<MetaIndexer> meta_indexer = cache_manager_->meta_indexer_manager()->GetMetaIndexer("test_instance");
    ASSERT_TRUE(meta_indexer);
    ASSERT_EQ("test_instance", meta_indexer->instance_id_);
}

TEST_F(CacheManagerTest, TestRecoverDoesNotRemovePendingInstance) {
    ASSERT_EQ(EC_OK, registry_manager_->BeginRemoveInstance(request_context_.get(), "test_instance"));
    Stub stub;
    stub.set(ADDR(MetaIndexer, TrimResidues), remove_instance_trim_stub::Fail);

    EXPECT_EQ(EC_OK, cache_manager_->DoRecoverOnce());
    EXPECT_NE(nullptr, registry_manager_->GetRemovingInstanceInfo("test_instance"));
    EXPECT_NE(nullptr, cache_manager_->meta_indexer_manager()->GetMetaIndexer("test_instance"));
}

TEST_F(CacheManagerTest, TestCleanup) {
    auto expected = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    ASSERT_EQ(EC_OK, cache_manager_->DoCleanup());
    ASSERT_EQ(EC_OK, cache_manager_->DoRecover());
    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("test_instance");
    ASSERT_TRUE(meta_searcher);
    ASSERT_TRUE(meta_searcher->meta_indexer_);
    ASSERT_EQ("test_instance", meta_searcher->meta_indexer_->instance_id_);
    std::shared_ptr<MetaIndexer> meta_indexer = cache_manager_->meta_indexer_manager()->GetMetaIndexer("test_instance");
    ASSERT_TRUE(meta_indexer);
    ASSERT_EQ("test_instance", meta_indexer->instance_id_);
}

TEST_F(CacheManagerTest, TestCleanupStopsActiveCacheGarbageCollector) {
    CacheGarbageCollector::Config config;
    config.enabled = true;
    config.scan_interval_ms = 60000;
    config.round_pause_ms = 60000;
    config.scan_batch_size = 1;
    config.orphan_writing_grace_period_ms = kMinCacheGcOrphanWritingGracePeriodMs;

    auto collector = std::make_shared<CacheGarbageCollector>(config,
                                                             cache_manager_->registry_manager_,
                                                             cache_manager_->meta_indexer_manager_,
                                                             cache_manager_->registry_manager_->data_storage_manager(),
                                                             cache_manager_->schedule_plan_executor_,
                                                             cache_manager_->metrics_registry_,
                                                             cache_manager_->migration_manager_);
    cache_manager_->cache_garbage_collector_ = collector;
    ASSERT_EQ(EC_OK, cache_manager_->StartCacheGarbageCollector());
    ASSERT_TRUE(collector->IsRunning());

    ASSERT_EQ(EC_OK, cache_manager_->DoCleanup());
    EXPECT_FALSE(collector->IsRunning());
    EXPECT_EQ(nullptr, cache_manager_->meta_indexer_manager_->GetMetaIndexer("test_instance"));
}

TEST_F(CacheManagerTest, TestDoCleanupDiscardsWriteSessionsWithoutRemoteAbortAndFencesTimeoutCallback) {
    const auto storage = registry_manager_->data_storage_manager();
    auto original = storage->GetDataStorageBackend("hot_01");
    ASSERT_NE(nullptr, original);
    auto recorder = std::make_shared<DeleteRecordingBackend>(original);
    {
        std::unique_lock lock(storage->rw_lock_);
        storage->storage_map_["hot_01"] = recorder;
    }

    auto *ctx = request_context_.get();
    auto [ec, write_info] = cache_manager_->StartWriteCache(ctx, "test_instance", {701, 702}, {}, {}, 60);
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(2u, write_info.locations().cache_locations_view().size());
    ASSERT_EQ(1u, cache_manager_->write_location_manager_->ExpireSize());

    auto indexer = cache_manager_->meta_indexer_manager()->GetMetaIndexer("test_instance");
    ASSERT_NE(nullptr, indexer);

    // DoCleanup() discards write sessions locally without triggering FinishWriteCache(0)
    // or deleting storage URIs.
    ASSERT_EQ(EC_OK, cache_manager_->DoCleanup());
    EXPECT_EQ(0u, cache_manager_->write_location_manager_->ExpireSize());
    EXPECT_EQ(0u, recorder->DeletedUriCount());

    // Persisted CLS_WRITING metadata remains intact for the next leader's GC.
    CacheLocationMapVector persisted;
    ASSERT_EQ(EC_OK, indexer->GetLocations(ctx, {701, 702}, persisted).ec);
    ASSERT_EQ(2u, persisted.size());
    EXPECT_EQ(1u, persisted[0].size());
    EXPECT_EQ(1u, persisted[1].size());
    EXPECT_EQ(CLS_WRITING, persisted[0].begin()->second->status());
    EXPECT_EQ(CLS_WRITING, persisted[1].begin()->second->status());

    // Recover and resume, then verify a timeout callback from an older generation is fenced.
    ASSERT_EQ(EC_OK, cache_manager_->DoRecoverOnce());
    cache_manager_->ResumeReclaimer();
    auto [ec2, write_info2] = cache_manager_->StartWriteCache(ctx, "test_instance", {703}, {}, {}, 0);
    ASSERT_EQ(EC_OK, ec2);
    ASSERT_EQ(1u, write_info2.locations().cache_locations_view().size());
    cache_manager_->PauseReclaimer();
    // Manually invoke DropAll on WriteLocationManager to simulate an already-dequeued
    // timeout callback firing right after leadership loss.
    cache_manager_->write_location_manager_->DoCleanup();
    EXPECT_EQ(0u, recorder->DeletedUriCount());
    CacheLocationMapVector after_fenced;
    auto recovered_indexer = cache_manager_->meta_indexer_manager()->GetMetaIndexer("test_instance");
    ASSERT_NE(nullptr, recovered_indexer);
    ASSERT_EQ(EC_OK, recovered_indexer->GetLocations(ctx, {703}, after_fenced).ec);
    ASSERT_EQ(1u, after_fenced.size());
    ASSERT_EQ(1u, after_fenced[0].size());
    EXPECT_EQ(CLS_WRITING, after_fenced[0].begin()->second->status());
}

TEST_F(CacheManagerTest, TestStartWriteCache) {
    auto expected = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    ASSERT_EQ(expected,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               "test_instance",
                                               64,
                                               createLocationSpecInfos(),
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_UNSPECIFIED));
    std::vector<int64_t> keys{1, 2, 3};
    auto [ec, start_write_cache_info] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", keys, {}, {}, 1000);
    ASSERT_EQ(EC_OK, ec);
    const auto &cache_locations_view = start_write_cache_info.locations().cache_locations_view();
    ASSERT_EQ(0, std::get<BlockMaskOffset>(start_write_cache_info.block_mask()));
    ASSERT_EQ(3, cache_locations_view.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        const auto &cache_location = cache_locations_view[i];
        ASSERT_EQ(kDefaultStorageType, cache_location.type());
        ASSERT_EQ(4, cache_location.spec_size());
        ASSERT_EQ(4u, cache_location.SpecCount());
        for (size_t j = 0; j < cache_location.SpecCount(); ++j) {
            ASSERT_EQ(std::string("tp") + std::to_string(j), cache_location.SpecName(j));
        }
    }
}

TEST_F(CacheManagerTest, IndexWatermarkStopsNewAllocationsAcrossInstancesButPreservesHitsAndFinish) {
    cache_manager_->PauseReclaimer();
    auto *ctx = request_context_.get();
    ASSERT_EQ(EC_OK, RegisterIndexInstance("peer"));
    auto [ec, write] = cache_manager_->StartWriteCache(ctx, "test_instance", {101}, {}, {}, 30);
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(1u, write.locations().cache_locations_view().size());

    // A real index entry exceeds the tiny watermark. The online policy change applies to both live indexes.
    const std::string policy = "local://?capacity=1&index_reclaim_ratio=0.00001"
                               "&index_resume_write_ratio=0.00002&index_stop_write_ratio=0.00003";
    UpdateIndexBackend("local", policy + "&enable_index_watermarks=true");
    const auto group = registry_manager_->GetInstanceGroupConfig("default");
    ASSERT_TRUE(group && group->cache_budget() && group->cache_budget()->WriteStopped());
    ASSERT_EQ(EC_OK,
              cache_manager_->FinishWriteCache(ctx, "test_instance", write.write_session_id(), BlockMaskOffset{1}));
    auto [hit_ec, hit] = cache_manager_->StartWriteCache(ctx, "test_instance", {101}, {}, {}, 30);
    ASSERT_EQ(EC_OK, hit_ec);
    EXPECT_TRUE(hit.locations().cache_locations_view().empty());
    ASSERT_EQ(EC_OK,
              cache_manager_->FinishWriteCache(ctx, "test_instance", hit.write_session_id(), BlockMaskOffset{0}));
    EXPECT_EQ(EC_OUT_OF_LIMIT, cache_manager_->StartWriteCache(ctx, "test_instance", {101, 102}, {}, {}, 30).first);
    EXPECT_EQ(EC_OUT_OF_LIMIT, cache_manager_->StartWriteCache(ctx, "test_instance", {101}, {}, {}, 30, 2).first);
    EXPECT_EQ(EC_OUT_OF_LIMIT, cache_manager_->StartWriteCache(ctx, "peer", {101}, {}, {}, 30).first);

    UpdateIndexBackend("local", policy + "&enable_index_watermarks=false");
    EXPECT_FALSE(group->cache_budget()->WriteStopped());
    EXPECT_FALSE(group->cache_budget()->ShouldReclaim());
    auto [resume_ec, resume] = cache_manager_->StartWriteCache(ctx, "peer", {101}, {}, {}, 30);
    ASSERT_EQ(EC_OK, resume_ec);
    EXPECT_EQ(1u, resume.locations().cache_locations_view().size());
    EXPECT_EQ(EC_OK, cache_manager_->FinishWriteCache(ctx, "peer", resume.write_session_id(), BlockMaskOffset{1}));
}

TEST_F(CacheManagerTest, TestStartWriteCacheRollsBackPartialBatchAdd) {
    auto expected = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    ASSERT_EQ(expected,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               "test_instance",
                                               64,
                                               createLocationSpecInfos(),
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_UNSPECIFIED));

    std::shared_ptr<MetaIndexer> meta_indexer = cache_manager_->meta_indexer_manager_->GetMetaIndexer("test_instance");
    ASSERT_TRUE(meta_indexer);
    meta_indexer->batch_key_size_ = 1;
    meta_indexer->max_key_count_ = 1;

    auto data_storage_manager = registry_manager_->data_storage_manager();
    ASSERT_TRUE(data_storage_manager);
    auto original_backend = data_storage_manager->GetDataStorageBackend("nfs_01");
    ASSERT_TRUE(original_backend);
    auto recording_backend = std::make_shared<DeleteRecordingBackend>(original_backend);
    {
        std::unique_lock<std::shared_mutex> lock(data_storage_manager->rw_lock_);
        data_storage_manager->storage_map_["nfs_01"] = recording_backend;
    }

    std::vector<int64_t> keys{1001, 1002};
    while (meta_indexer->GetMutexShardIndex(keys[0]) == meta_indexer->GetMutexShardIndex(keys[1])) {
        ++keys[1];
    }
    auto [ec, start_write_cache_info] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", keys, {}, {}, 1000);
    EXPECT_EQ(EC_PARTIAL_OK, ec);
    EXPECT_TRUE(start_write_cache_info.locations().cache_locations_view().empty());

    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("test_instance");
    ASSERT_TRUE(meta_searcher);
    std::vector<CacheLocationMap> location_maps;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    bool rollback_completed = false;
    do {
        location_maps.clear();
        BlockMask empty_mask;
        const ErrorCode get_ec =
            meta_searcher->BatchGetLocation(request_context_.get(), keys, empty_mask, location_maps);
        const bool metadata_removed = get_ec == EC_OK && location_maps.size() == keys.size() &&
                                      std::all_of(location_maps.begin(),
                                                  location_maps.end(),
                                                  [](const auto &locations) { return locations.empty(); });
        rollback_completed = metadata_removed && meta_indexer->GetStorageUsage() == 0 &&
                             recording_backend->DeletedUriCount() >= keys.size() * createLocationSpecInfos().size();
        if (!rollback_completed) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    } while (!rollback_completed && std::chrono::steady_clock::now() < deadline);

    EXPECT_TRUE(rollback_completed);
    EXPECT_EQ(keys.size() * createLocationSpecInfos().size(), recording_backend->DeletedUriCount());
}

TEST_F(CacheManagerTest, RocksWriteRollbackHidesFailedLocationsBeforeBackgroundSync) {
    const std::string instance = "rocks_rollback";
    auto *ctx = request_context_.get();
    auto backend = std::make_shared<MetaStorageBackendConfig>(META_CACHED_BACKEND_TYPE_STR);
    backend->SetStorageUri("rocksdb://" + GetPrivateTestRuntimeDataPath() +
                           "rollback?persistent_type=rocksdb&cache_type=local&capacity=16&num_shard_bits=2&"
                           "num_item_mutex_shard_bits=2&rocksdb_async=true&async_queue_count=1&"
                           "async_sync_timeout_ms=15000");
    backend->SetMemoryPrimary(true);
    auto config = std::make_shared<MetaIndexerConfig>(2, 2, 1, backend);
    config->SetPersistMetaDataIntervalTimeMs(0);
    registry_manager_->instance_group_configs_.at("default")->cache_config_->set_meta_indexer_config(config);
    ASSERT_EQ(EC_OK,
              cache_manager_
                  ->RegisterInstance(ctx,
                                     "default",
                                     instance,
                                     64,
                                     createLocationSpecInfos(),
                                     createModelDeployment(),
                                     {},
                                     CacheManager::QueryType::QT_UNSPECIFIED)
                  .first);
    auto searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher(instance);
    auto indexer = cache_manager_->meta_indexer_manager()->GetMetaIndexer(instance);
    ASSERT_TRUE(searcher);
    ASSERT_TRUE(indexer);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (indexer->IsRecovering() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_FALSE(indexer->IsRecovering());
    auto *rocks = dynamic_cast<MetaRocksBackend *>(indexer->backend_manager_->persistent_backend_.get());
    ASSERT_NE(nullptr, rocks);
    ASSERT_TRUE(indexer->ShouldDeferRollbackSync());
    auto [seed_ec, seed] = cache_manager_->StartWriteCache(ctx, instance, {900}, {}, {}, 1000);
    ASSERT_EQ(EC_OK, seed_ec);
    ASSERT_EQ(EC_OK, cache_manager_->FinishWriteCache(ctx, instance, seed.write_session_id(), BlockMaskOffset{1}));
    ASSERT_TRUE(indexer->SyncAll());

    const auto storage = registry_manager_->data_storage_manager();
    auto original = storage->GetDataStorageBackend("nfs_01");
    ASSERT_NE(nullptr, original);
    auto recorder = std::make_shared<DeleteRecordingBackend>(original);
    {
        std::unique_lock lock(storage->rw_lock_);
        storage->storage_map_["nfs_01"] = recorder;
    }
    KeyVector keys{1001, 1002};
    while (indexer->GetMutexShardIndex(keys[0]) == indexer->GetMutexShardIndex(keys[1])) {
        ++keys[1];
    }
    // Leave one free key. The second key fails while the first key's RocksDB write is blocked.
    auto entered = std::make_shared<std::promise<void>>();
    auto once = std::make_shared<std::once_flag>();
    std::promise<void> release;
    const auto gate = release.get_future().share();
    rocks->SetBeforeWriteHookForTesting([entered, once, gate] {
        std::call_once(*once, [&] { entered->set_value(); });
        return gate.wait_for(std::chrono::seconds(10)) == std::future_status::ready ? EC_OK : EC_TIMEOUT;
    });
    auto write = std::async(std::launch::async,
                            [&] { return cache_manager_->StartWriteCache(ctx, instance, keys, {}, {}, 1000); });
    ASSERT_EQ(std::future_status::ready, entered->get_future().wait_for(std::chrono::seconds(3)));
    ASSERT_EQ(std::future_status::ready, write.wait_for(std::chrono::seconds(3)));
    auto [ec, failed] = write.get();
    EXPECT_EQ(EC_PARTIAL_OK, ec);
    EXPECT_TRUE(failed.locations().cache_locations_view().empty());
    EXPECT_EQ(1u, searcher->pending_write_rollbacks_.load());
    const auto read = [&](const KeyVector &query) {
        return cache_manager_->GetCacheLocation(
            ctx, instance, CacheManager::QueryType::QT_PREFIX_MATCH, query, {}, BlockMaskOffset{0}, 0, {});
    };
    auto unrelated_read = std::async(std::launch::async, [&] { return read({900}); });
    ASSERT_EQ(std::future_status::ready, unrelated_read.wait_for(std::chrono::seconds(3)));
    const auto [read_ec, hit] = unrelated_read.get();
    ASSERT_EQ(EC_OK, read_ec);
    EXPECT_EQ(1u, hit.cache_locations_view().size());

    // A retry must not treat a failed WRITING location as an existing replica.
    indexer->max_key_count_ = 10;
    auto [retry_ec, retry] = cache_manager_->StartWriteCache(ctx, instance, keys, {}, {}, 1000);
    ASSERT_EQ(EC_OK, retry_ec);
    EXPECT_EQ(keys.size(), retry.locations().cache_locations_view().size());
    ASSERT_EQ(EC_OK, cache_manager_->FinishWriteCache(ctx, instance, retry.write_session_id(), BlockMaskOffset{2}));
    EXPECT_EQ(keys.size(), read(keys).second.cache_locations_view().size());
    EXPECT_EQ(0u, recorder->DeletedUriCount());
    release.set_value();
    ASSERT_TRUE(WaitForWriteRollbacks(searcher));
    ASSERT_TRUE(indexer->SyncAll());
    EXPECT_EQ(keys.size() * createLocationSpecInfos().size(), recorder->DeletedUriCount());
    EXPECT_EQ(keys.size(), read(keys).second.cache_locations_view().size());
}

TEST_F(CacheManagerTest, RevokedQueuedWriteRollbacksReleaseBackpressureWithoutFreeingStorage) {
    auto *backend = InstallControllableMetaBackend();
    ASSERT_NE(nullptr, backend);
    auto epoch = std::make_shared<std::atomic<uint64_t>>(7);
    cache_manager_->SetPrimaryEpochProvider([epoch] { return epoch->load(); });
    auto searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("test_instance");
    auto indexer = cache_manager_->meta_indexer_manager()->GetMetaIndexer("test_instance");
    // Model cached RocksDB: deletion admission checks Local, while the queued worker owns disk sync.
    auto cache = std::make_unique<MetaLocalBackend>();
    ASSERT_EQ(EC_OK, cache->Init("test_instance", std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, cache->Open());
    auto &manager = *indexer->backend_manager_;
    manager.cache_backend_ = std::move(cache);
    manager.memory_primary_ = true;
    manager.replication_rocks_ = true;
    manager.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);
    auto executor = cache_manager_->schedule_plan_executor();
    executor->SetWorkersPaused(true);
    const auto limit = 2 * executor->GetWorkerCount();
    auto *ctx = request_context_.get();
    for (size_t i = 0; i < limit; ++i) {
        KeyVector keys{static_cast<int64_t>(i)};
        CacheLocationVector locations{std::make_shared<CacheLocation>(
            DataStorageType::DATA_STORAGE_TYPE_DUMMY,
            1,
            std::vector<LocationSpec>{LocationSpec("tp0", "dummy://hot_01/queued?size=1")})};
        std::vector<MetaSearcher::AddLocationResult> results;
        ASSERT_EQ(EC_OK, searcher->BatchAddLocation(ctx, keys, locations, results));
        cache_manager_->RollbackAddLocations(ctx, "test_instance", searcher, keys, locations, results, 7);
    }
    EXPECT_EQ(limit, searcher->pending_write_rollbacks_.load());
    EXPECT_EQ(EC_OUT_OF_LIMIT, cache_manager_->StartWriteCache(ctx, "test_instance", {42}, {}, {}, 1000).first);
    EXPECT_EQ(EC_OK, cache_manager_->GetCacheMeta(ctx, "test_instance", {42}, {}, BlockMaskOffset{0}, 0).first);
    EXPECT_EQ(0u, backend->GetSyncCallCount());
    epoch->store(8);
    executor->SetWorkersPaused(false);
    ASSERT_TRUE(WaitForWriteRollbacks(searcher));
    EXPECT_EQ(0u, backend->GetSyncCallCount());
    EXPECT_EQ(limit, indexer->GetLocationCount());
}

TEST_F(CacheManagerTest, RocksWriteRollbackRetainsBothKnownAndUncertainUrisOnSyncFailure) {
    auto *backend = InstallControllableMetaBackend();
    ASSERT_NE(nullptr, backend);
    const auto storage = registry_manager_->data_storage_manager();
    auto original = storage->GetDataStorageBackend("hot_01");
    ASSERT_NE(nullptr, original);
    auto recorder = std::make_shared<DeleteRecordingBackend>(original);
    {
        std::unique_lock lock(storage->rw_lock_);
        storage->storage_map_["hot_01"] = recorder;
    }
    auto searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("test_instance");
    auto indexer = cache_manager_->meta_indexer_manager()->GetMetaIndexer("test_instance");
    indexer->backend_manager_->replication_rocks_ = true;
    CacheLocationVector locations;
    KeyVector keys{42, 43};
    for (const auto key : keys) {
        locations.push_back(std::make_shared<CacheLocation>(
            DataStorageType::DATA_STORAGE_TYPE_DUMMY,
            1,
            std::vector<LocationSpec>{LocationSpec("tp0", "dummy://hot_01/" + std::to_string(key) + "?size=1")}));
    }
    std::vector<MetaSearcher::AddLocationResult> results;
    ASSERT_EQ(EC_OK, searcher->BatchAddLocation(request_context_.get(), keys, locations, results));
    results.back().ec = EC_ERROR;
    backend->FailSync();
    cache_manager_->RollbackAddLocations(
        request_context_.get(), "test_instance", searcher, keys, locations, results, 1);
    ASSERT_TRUE(WaitForWriteRollbacks(searcher));
    EXPECT_GT(backend->GetSyncCallCount(), 0u);
    EXPECT_EQ(0u, recorder->DeletedUriCount());
}

TEST_F(CacheManagerTest, RocksWriteRollbackRetainsUriWhenSyncSucceedsButDeleteWasDropped) {
    auto *backend = InstallControllableMetaBackend();
    ASSERT_NE(nullptr, backend);
    auto searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("test_instance");
    auto indexer = cache_manager_->meta_indexer_manager()->GetMetaIndexer("test_instance");
    indexer->backend_manager_->replication_rocks_ = true;
    const auto storage = registry_manager_->data_storage_manager();
    auto recorder = std::make_shared<DeleteRecordingBackend>(storage->GetDataStorageBackend("hot_01"));
    {
        std::unique_lock lock(storage->rw_lock_);
        storage->storage_map_["hot_01"] = recorder;
    }
    CacheLocationVector locations{std::make_shared<CacheLocation>(
        DataStorageType::DATA_STORAGE_TYPE_DUMMY,
        1,
        std::vector<LocationSpec>{LocationSpec("tp0", "dummy://hot_01/dropped?size=1")})};
    std::vector<MetaSearcher::AddLocationResult> results;
    ASSERT_EQ(EC_OK, searcher->BatchAddLocation(request_context_.get(), {42}, locations, results));
    results.front().ec = EC_ERROR;
    backend->DropLocationDeletes();
    cache_manager_->RollbackAddLocations(
        request_context_.get(), "test_instance", searcher, {42}, locations, results, 1);
    ASSERT_TRUE(WaitForWriteRollbacks(searcher));
    EXPECT_GT(backend->GetSyncCallCount(), 0u);
    LocationsPerKey found;
    EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{EC_OK}}),
              backend->GetLocations(nullptr, {42}, {{results.front().location_id}}, found));
    EXPECT_EQ(0u, recorder->DeletedUriCount());

    // A failed backup write on a different key left no reference on disk.
    // That key can be released even though the first one still has a reference.
    results.push_back(results.front());
    MetaSearcher::AddLocationRollbackPlan plan;
    ASSERT_EQ(EC_OK, searcher->ReconcileAddLocationRollback(request_context_.get(), {42, 43}, results, plan));
    EXPECT_EQ((std::vector<size_t>{1}), plan.direct_delete_indices);
}

TEST_F(CacheManagerTest, TestStartWriteDuplicateCache) {
    auto expected = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    ASSERT_EQ(expected,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               "test_instance",
                                               64,
                                               createLocationSpecInfos(),
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_UNSPECIFIED));
    {
        std::vector<int64_t> keys{1, 2};
        auto [ec, start_write_cache_info] =
            cache_manager_->StartWriteCache(request_context_.get(), "test_instance", keys, {}, {}, 100000000);
        ASSERT_EQ(EC_OK, ec);
        const auto &cache_locations_view = start_write_cache_info.locations().cache_locations_view();
        ASSERT_EQ(0, std::get<BlockMaskOffset>(start_write_cache_info.block_mask()));
        ASSERT_EQ(2, cache_locations_view.size());
    }
    {
        std::vector<int64_t> keys{1, 2, 3, 4};
        auto [ec, start_write_cache_info] =
            cache_manager_->StartWriteCache(request_context_.get(), "test_instance", keys, {}, {}, 100000000);
        ASSERT_EQ(EC_OK, ec);
        const auto &cache_locations_view = start_write_cache_info.locations().cache_locations_view();
        ASSERT_EQ(2, std::get<BlockMaskOffset>(start_write_cache_info.block_mask()));
        ASSERT_EQ(2, cache_locations_view.size());
    }
    {
        std::vector<int64_t> keys{1, 11, 12, 2};
        auto [ec, start_write_cache_info] =
            cache_manager_->StartWriteCache(request_context_.get(), "test_instance", keys, {}, {}, 100000000);
        ASSERT_EQ(EC_OK, ec);
        const auto &cache_locations_view = start_write_cache_info.locations().cache_locations_view();
        ASSERT_EQ(BlockMaskVector({true, false, false, true}),
                  std::get<BlockMaskVector>(start_write_cache_info.block_mask()));
        ASSERT_EQ(2, cache_locations_view.size());
    }
}

TEST_F(CacheManagerTest, KeyMetaFollowsStoredBlocksThroughFilteredWritesAndQueries) {
    const std::string instance = "key_meta";
    auto *ctx = request_context_.get();
    ASSERT_EQ(EC_OK,
              cache_manager_
                  ->RegisterInstance(ctx,
                                     "default",
                                     instance,
                                     64,
                                     createLocationSpecInfos(),
                                     createModelDeployment(),
                                     {},
                                     CacheManager::QueryType::QT_UNSPECIFIED)
                  .first);
    const std::vector<int64_t> keys{1, 2, 3};
    EXPECT_EQ(EC_BADARGS,
              cache_manager_->StartWriteCache(ctx, instance, keys, {}, {}, 1000, 1, std::nullopt, {"P"}).first);
    EXPECT_EQ(
        EC_BADARGS,
        cache_manager_
            ->StartWriteCache(ctx, instance, keys, {}, {}, 1000, 1, std::nullopt, {"P", std::string(257, 'X'), ""})
            .first);
    // A legacy writer owns the middle key. The new session must preserve that
    // location and align its two newly allocated locations to indices 0 and 2.
    auto [first_ec, first] = cache_manager_->StartWriteCache(ctx, instance, {2}, {}, {}, 1000);
    ASSERT_EQ(EC_OK, first_ec);
    ASSERT_EQ(EC_OK, cache_manager_->FinishWriteCache(ctx, instance, first.write_session_id(), BlockMaskOffset{1}));
    auto [write_ec, write] =
        cache_manager_->StartWriteCache(ctx, instance, keys, {}, {}, 1000, 1, std::nullopt, {"P", "ignored", "D"});
    ASSERT_EQ(EC_OK, write_ec);
    ASSERT_EQ(BlockMaskVector({false, true, false}), std::get<BlockMaskVector>(write.block_mask()));
    ASSERT_EQ(EC_OK, cache_manager_->FinishWriteCache(ctx, instance, write.write_session_id(), BlockMaskOffset{2}));

    auto [match_ec, match] = cache_manager_->GetCacheLocation(
        ctx, instance, CacheManager::QueryType::QT_PREFIX_MATCH, keys, {}, BlockMaskOffset{0}, 0, {});
    ASSERT_EQ(EC_OK, match_ec);
    const auto &locations = match.cache_locations_view();
    ASSERT_EQ(3u, locations.size());
    EXPECT_EQ("P", locations[0].cache_key_meta());
    EXPECT_TRUE(locations[1].cache_key_meta().empty());
    EXPECT_EQ("D", locations[2].cache_key_meta());

    const std::vector<BackendSelector> selectors = {
        {DataStorageType::DATA_STORAGE_TYPE_NFS, LocationSelectStrategy::LSS_WEIGHTED_RANDOM}};
    auto [backend_ec, backend] = cache_manager_->GetCacheLocationsByBackend(
        ctx, instance, CacheManager::QueryType::QT_BATCH_GET, keys, {}, BlockMaskOffset{0}, 0, {}, selectors);
    ASSERT_EQ(EC_OK, backend_ec);
    ASSERT_EQ(keys.size(), backend.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        ASSERT_EQ(1u, backend[i].cache_locations_view().size());
        EXPECT_EQ(locations[i].cache_key_meta(), backend[i].cache_locations_view()[0].cache_key_meta());
    }
}

TEST_F(CacheManagerTest, StartWriteRefreshesExistingReplicaDuringExpansionAndSkip) {
    const std::string instance = "refresh_replica_threshold";
    auto *ctx = request_context_.get();
    ASSERT_EQ(EC_OK,
              cache_manager_
                  ->RegisterInstance(ctx,
                                     "default",
                                     instance,
                                     64,
                                     createLocationSpecInfos(),
                                     createModelDeployment(),
                                     {},
                                     CacheManager::QueryType::QT_UNSPECIFIED)
                  .first);
    auto searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher(instance);
    ASSERT_NE(nullptr, searcher);
    auto [seed_ec, seed] = cache_manager_->StartWriteCache(ctx, instance, {42}, {}, {}, 1000, 1, std::nullopt, {"D"});
    ASSERT_EQ(EC_OK, seed_ec);
    ASSERT_EQ(EC_OK, cache_manager_->FinishWriteCache(ctx, instance, seed.write_session_id(), BlockMaskOffset{1}));

    auto [pending_ec, pending] =
        cache_manager_->StartWriteCache(ctx, instance, {42}, {}, {}, 1000, 2, std::nullopt, {"W"});
    ASSERT_EQ(EC_OK, pending_ec);
    auto [add_ec, add] =
        cache_manager_->StartWriteCache(ctx, instance, {42}, {}, {}, 1000, 3, std::nullopt, {"P"}, "P");
    ASSERT_EQ(EC_OK, add_ec);
    ASSERT_EQ(BlockMask(BlockMaskOffset{0}), add.block_mask());
    std::vector<CacheLocationMap> maps;
    ASSERT_EQ(EC_OK, searcher->BatchGetLocation(ctx, {42}, BlockMaskOffset{0}, maps));
    ASSERT_EQ(1u, maps.size());
    ASSERT_EQ(3u, maps[0].size());
    for (const auto &[id, loc] : maps[0]) {
        EXPECT_EQ("P", loc->cache_key_meta());
    }
    ASSERT_EQ(EC_OK, cache_manager_->FinishWriteCache(ctx, instance, pending.write_session_id(), BlockMaskOffset{1}));
    ASSERT_EQ(EC_OK, cache_manager_->FinishWriteCache(ctx, instance, add.write_session_id(), BlockMaskOffset{1}));

    auto [skip_ec, skip] =
        cache_manager_->StartWriteCache(ctx, instance, {42}, {}, {}, 1000, 3, std::nullopt, {"P"}, "P");
    ASSERT_EQ(EC_OK, skip_ec);
    EXPECT_EQ(BlockMask(BlockMaskOffset{1}), skip.block_mask());
    EXPECT_TRUE(skip.locations().cache_locations_view().empty());
    maps.clear();
    ASSERT_EQ(EC_OK, searcher->BatchGetLocation(ctx, {42}, BlockMaskOffset{0}, maps));
    ASSERT_EQ(1u, maps.size());
    ASSERT_EQ(3u, maps[0].size());
    for (const auto &[id, loc] : maps[0]) {
        EXPECT_EQ("P", loc->cache_key_meta());
    }
    EXPECT_EQ(EC_OK, cache_manager_->FinishWriteCache(ctx, instance, skip.write_session_id(), BlockMaskOffset{0}));
}

TEST_F(CacheManagerTest, StartWriteRefreshIsScopedToInstanceAndPreservesReadSnapshots) {
    auto *ctx = request_context_.get();
    for (const auto &instance : {"consume_meta", "other_meta"}) {
        ASSERT_EQ(EC_OK,
                  cache_manager_
                      ->RegisterInstance(ctx,
                                         "default",
                                         instance,
                                         64,
                                         createLocationSpecInfos(),
                                         createModelDeployment(),
                                         {},
                                         CacheManager::QueryType::QT_UNSPECIFIED)
                      .first);
        auto [ec, write] = cache_manager_->StartWriteCache(ctx, instance, {1}, {}, {}, 1000, 1, std::nullopt, {"D"});
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(EC_OK, cache_manager_->FinishWriteCache(ctx, instance, write.write_session_id(), BlockMaskOffset{1}));
    }
    auto query = [&](const std::string &instance) {
        return cache_manager_->GetCacheLocation(
            ctx, instance, CacheManager::QueryType::QT_BATCH_GET, {1}, {}, BlockMaskOffset{0}, 0, {});
    };
    auto [old_ec, snapshot] = query("consume_meta");
    ASSERT_EQ(EC_OK, old_ec);
    auto [skip_ec, skip] =
        cache_manager_->StartWriteCache(ctx, "consume_meta", {1}, {}, {}, 1000, 1, std::nullopt, {"P"}, "P");
    ASSERT_EQ(EC_OK, skip_ec);
    EXPECT_TRUE(skip.locations().cache_locations_view().empty());
    ASSERT_EQ(EC_OK,
              cache_manager_->FinishWriteCache(ctx, "consume_meta", skip.write_session_id(), BlockMaskOffset{0}));
    auto [ec, current] = query("consume_meta");
    ASSERT_EQ(EC_OK, ec);
    EXPECT_EQ("D", snapshot.cache_locations_view()[0].cache_key_meta());
    EXPECT_EQ("P", current.cache_locations_view()[0].cache_key_meta());
    auto [other_ec, other] = query("other_meta");
    ASSERT_EQ(EC_OK, other_ec);
    EXPECT_EQ("D", other.cache_locations_view()[0].cache_key_meta());
}

// A token-only StartWriteCache (block_keys empty, keys derived from token_ids)
// must accept per-block location_spec_group_names: the size check has to count
// blocks, not the empty block_keys vector. Regression for hybrid connectors,
// which announce per-block spec coverage on token-only writes.
TEST_F(CacheManagerTest, TestStartWriteCacheSpecGroupNamesWithTokenIdsOnly) {
    constexpr int64_t kBlockSize = 4;
    std::vector<LocationSpecInfo> location_spec_infos = {
        LocationSpecInfo("tp0_attn", 512),
        LocationSpecInfo("tp0_state", 512),
    };
    std::vector<LocationSpecGroup> location_spec_groups = {
        LocationSpecGroup("attn", {"tp0_attn"}),
        LocationSpecGroup("full", {"tp0_attn", "tp0_state"}),
    };
    auto expected = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    ASSERT_EQ(expected,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               "token_only_sg",
                                               kBlockSize,
                                               location_spec_infos,
                                               createModelDeployment(),
                                               location_spec_groups,
                                               CacheManager::QueryType::QT_UNSPECIFIED));

    // 3 blocks of tokens, no block_keys: the middle block carries no state.
    CacheManager::TokenIdsVector tokens;
    for (int64_t i = 0; i < 3 * kBlockSize; ++i) {
        tokens.push_back(i);
    }
    const std::vector<std::string> group_names{"full", "attn", "full"};
    auto [ec, info] =
        cache_manager_->StartWriteCache(request_context_.get(), "token_only_sg", {}, tokens, group_names, 100000000);
    ASSERT_EQ(EC_OK, ec);
    const auto &locs = info.locations().cache_locations_view();
    ASSERT_EQ(3u, locs.size());
    // Each block is allocated exactly the specs of its announced group, so the
    // state-less block is never published as holding a state.
    ASSERT_EQ(2, locs[0].spec_size());
    ASSERT_EQ(1, locs[1].spec_size());
    ASSERT_EQ(2, locs[2].spec_size());
    ASSERT_EQ("tp0_attn", locs[1].SpecName(0));

    // A mismatched length must still be rejected.
    auto [ec_bad, info_bad] =
        cache_manager_->StartWriteCache(request_context_.get(), "token_only_sg", {}, tokens, {"full"}, 100000000);
    ASSERT_NE(EC_OK, ec_bad);
}

TEST_F(CacheManagerTest, TestStartWriteCacheRecordWriteBytes) {
    auto expected = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    ASSERT_EQ(expected,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               "test_instance",
                                               64,
                                               createLocationSpecInfos(),
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_UNSPECIFIED));
    // 取出统计的写入量
    auto get_write_bytes = [&]() {
        return metrics_registry_
            ->GetCounter("data_storage.write_bytes_dispatched_total",
                         {{"type", ToString(kDefaultStorageType)}, {"unique_name", "nfs_01"}})
            .Get();
    };
    // 成功写入
    std::vector<int64_t> keys{1, 2, 3};
    auto [ec, start_write_cache_info] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", keys, {}, {}, 1000);
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(3 * 4 * 512, get_write_bytes()); // 验证写入量

    { // 部分写入成功场景，不新增写入量，写入量统计放在 BatchAddLoation 成功之后
        std::shared_ptr<MetaIndexer> meta_indexer =
            cache_manager_->meta_indexer_manager_->GetMetaIndexer("test_instance");
        ASSERT_TRUE(meta_indexer);

        // 先备份原设置
        const auto orig_batch_size = meta_indexer->batch_key_size_;
        const auto orig_max_key_count = meta_indexer->max_key_count_;
        meta_indexer->batch_key_size_ = 1;
        meta_indexer->max_key_count_ = meta_indexer->GetKeyCount() + 1; // 已写入的key_count + 1，确保已经写入的是成功的

        std::vector<int64_t> keys{1001, 1002};
        while (meta_indexer->GetMutexShardIndex(keys[0]) == meta_indexer->GetMutexShardIndex(keys[1])) {
            ++keys[1];
        }

        auto [ec, start_write_cache_info] =
            cache_manager_->StartWriteCache(request_context_.get(), "test_instance", keys, {}, {}, 1000);
        EXPECT_EQ(EC_PARTIAL_OK, ec);
        EXPECT_TRUE(start_write_cache_info.locations().cache_locations_view().empty());
        ASSERT_EQ(3 * 4 * 512, get_write_bytes()); // 验证写入量

        // 恢复现场
        meta_indexer->batch_key_size_ = orig_batch_size;
        meta_indexer->max_key_count_ = orig_max_key_count;
    }

    { // 重复写入
        std::vector<int64_t> keys{1, 2};
        auto [ec, start_write_cache_info] =
            cache_manager_->StartWriteCache(request_context_.get(), "test_instance", keys, {}, {}, 100000000);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(3 * 4 * 512, get_write_bytes()); // 验证写入量
    }
}

// StartWriteCache with min_replica_count > 1 requires n_total >= min_replica_count to skip,
// whereas min_replica_count=1 (default) skips with any 1 replica.
// Also tests spec-group-aware filtering with location_spec_group_names.
TEST_F(CacheManagerTest, TestStartWriteCacheWithMinReplica) {
    auto expected = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    ASSERT_EQ(expected,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               "test_instance",
                                               64,
                                               createLocationSpecInfos(),
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_UNSPECIFIED));

    std::vector<int64_t> keys{1};

    // Scenario A: 0 replicas -> evict writes a new replica.
    std::string evict_session_a;
    {
        auto [ec, info] = cache_manager_->StartWriteCache(
            request_context_.get(), "test_instance", keys, {}, {}, 100000000, /*min_replica_count=*/2);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(0u, std::get<BlockMaskOffset>(info.block_mask()));
        ASSERT_EQ(1u, info.locations().cache_locations_view().size());
        evict_session_a = info.write_session_id();
    }
    {
        BlockMask bm = static_cast<std::size_t>(1);
        ASSERT_EQ(EC_OK,
                  cache_manager_->FinishWriteCache(request_context_.get(), "test_instance", evict_session_a, bm));
    }
    // Scenario B: 1 replica -> StartWriteCache(min=1) skips, StartWriteCache(min=2) still writes.
    {
        auto [ec, info] =
            cache_manager_->StartWriteCache(request_context_.get(), "test_instance", keys, {}, {}, 100000000);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(1u, std::get<BlockMaskOffset>(info.block_mask()));
        ASSERT_EQ(0u, info.locations().cache_locations_view().size());
    }
    std::string evict_session_b;
    {
        auto [ec, info] = cache_manager_->StartWriteCache(
            request_context_.get(), "test_instance", keys, {}, {}, 100000000, /*min_replica_count=*/2);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(0u, std::get<BlockMaskOffset>(info.block_mask()));
        ASSERT_EQ(1u, info.locations().cache_locations_view().size());
        evict_session_b = info.write_session_id();
    }
    {
        BlockMask bm = static_cast<std::size_t>(1);
        ASSERT_EQ(EC_OK,
                  cache_manager_->FinishWriteCache(request_context_.get(), "test_instance", evict_session_b, bm));
    }

    // Scenario C: 2 replicas -> both skip; min<=0 defaults to 2.
    for (int32_t min_replica_count : {2, 0}) {
        auto [ec, info] = cache_manager_->StartWriteCache(
            request_context_.get(), "test_instance", keys, {}, {}, 100000000, min_replica_count);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(1u, std::get<BlockMaskOffset>(info.block_mask()));
        ASSERT_EQ(0u, info.locations().cache_locations_view().size());
    }

    // --- Spec-group-aware filtering ---

    std::vector<LocationSpecInfo> location_spec_infos = {
        LocationSpecInfo("tp0_F0", 512),
        LocationSpecInfo("tp1_F0", 512),
        LocationSpecInfo("tp0_L1", 512),
        LocationSpecInfo("tp1_L1", 512),
    };
    std::vector<LocationSpecGroup> location_spec_groups = {
        LocationSpecGroup("F0L1", {"tp0_F0", "tp1_F0", "tp0_L1", "tp1_L1"}),
        LocationSpecGroup("F0", {"tp0_F0", "tp1_F0"}),
    };
    ASSERT_EQ(expected,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               "test_instance3",
                                               64,
                                               location_spec_infos,
                                               createModelDeployment(),
                                               location_spec_groups,
                                               CacheManager::QueryType::QT_UNSPECIFIED));

    // Scenario D: fresh key, evict with group "F0", min=2 -> needs write; returned location has only F0 specs.
    std::vector<int64_t> keys_sg2{100};
    {
        auto [ec, info] = cache_manager_->StartWriteCache(
            request_context_.get(), "test_instance3", keys_sg2, {}, {"F0"}, 100000000, 2);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(1u, info.locations().cache_locations_view().size());
        const auto &loc = info.locations().cache_locations_view()[0];
        ASSERT_EQ(2, loc.spec_size());
        BlockMask bm = static_cast<std::size_t>(1);
        ASSERT_EQ(
            EC_OK,
            cache_manager_->FinishWriteCache(request_context_.get(), "test_instance3", info.write_session_id(), bm));
    }

    // Scenario E: empty group name falls back to block-level check.
    // key 100 now has 1 replica. evict with empty group, min=2 -> needs 1 more.
    {
        auto [ec, info] =
            cache_manager_->StartWriteCache(request_context_.get(), "test_instance3", keys_sg2, {}, {}, 100000000, 2);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(1u, info.locations().cache_locations_view().size());
    }

    // Scenario F: replicas cover F0 only, query F0L1 -> spec coverage insufficient.
    // Write 2 replicas with group "F0" for key 200 (each covers tp0_F0, tp1_F0 only).
    std::vector<int64_t> keys_sg3{200};
    {
        auto [ec, info] =
            cache_manager_->StartWriteCache(request_context_.get(), "test_instance3", keys_sg3, {}, {"F0"}, 100000000);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(1u, info.locations().cache_locations_view().size());
        ASSERT_EQ(2, info.locations().cache_locations_view()[0].spec_size());
        BlockMask bm = static_cast<std::size_t>(1);
        ASSERT_EQ(
            EC_OK,
            cache_manager_->FinishWriteCache(request_context_.get(), "test_instance3", info.write_session_id(), bm));
    }
    {
        auto [ec, info] = cache_manager_->StartWriteCache(
            request_context_.get(), "test_instance3", keys_sg3, {}, {"F0"}, 100000000, 2);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(1u, info.locations().cache_locations_view().size());
        ASSERT_EQ(2, info.locations().cache_locations_view()[0].spec_size());
        BlockMask bm = static_cast<std::size_t>(1);
        ASSERT_EQ(
            EC_OK,
            cache_manager_->FinishWriteCache(request_context_.get(), "test_instance3", info.write_session_id(), bm));
    }
    // Now key 200 has 2 replicas, each covering F0 (tp0_F0, tp1_F0).
    // evict with group "F0", min=2 -> satisfied, no write needed.
    {
        auto [ec, info] = cache_manager_->StartWriteCache(
            request_context_.get(), "test_instance3", keys_sg3, {}, {"F0"}, 100000000, 2);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(0u, info.locations().cache_locations_view().size());
    }
    // evict with group "F0L1", min=2 -> NOT satisfied.
    // Both replicas only cover tp0_F0 and tp1_F0, missing tp0_L1 and tp1_L1.
    // Even though total replica count is 2 >= min, spec coverage is insufficient.
    {
        auto [ec, info] = cache_manager_->StartWriteCache(
            request_context_.get(), "test_instance3", keys_sg3, {}, {"F0L1"}, 100000000, 2);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(1u, info.locations().cache_locations_view().size());
        const auto &loc = info.locations().cache_locations_view()[0];
        ASSERT_EQ(4, loc.spec_size());
    }
}

TEST_F(CacheManagerTest, TestStorageReplicaRequirementCountsOnlyTargetType) {
    auto group = registry_manager_->instance_group_configs_.at("default");
    group->set_storage_candidates({"nfs_01", "hot_01", "cold_01"});
    group->cache_config_->set_cache_prefer_strategy(CachePreferStrategy::CPS_ALWAYS_3FS);
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    for (int i = 0; i < 100; ++i) {
        const std::string host = "192.168.10." + std::to_string(i + 1) + ":8080";
        ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));
        auto [ec, response] = CallReportEvent(MakeSnapshotRequest(host, {{42, "replica"}}), "storage_replica_seed");
        ASSERT_EQ(EC_OK, ec);
    }
    auto [legacy_ec, legacy] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", {42}, {}, {}, 600, 2);
    ASSERT_EQ(EC_OK, legacy_ec);
    EXPECT_TRUE(legacy.locations().cache_locations_view().empty());

    const CacheManager::StorageReplicaRequirement requirement{DataStorageType::DATA_STORAGE_TYPE_DUMMY, 2};
    std::vector<std::string> sessions;
    for (int i = 0; i < 2; ++i) {
        auto [ec, info] =
            cache_manager_->StartWriteCache(request_context_.get(), "test_instance", {42}, {}, {}, 600, 0, requirement);
        ASSERT_EQ(EC_OK, ec);
        const auto &locations = info.locations().cache_locations_view();
        ASSERT_EQ(1u, locations.size());
        EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_DUMMY, locations[0].type());
        EXPECT_EQ("hot_01", DataStorageUri(locations[0].SpecUriString(0)).GetHostName());
        sessions.push_back(info.write_session_id());
    }
    // Registered WRITING locations satisfy the threshold before Finish.
    auto [writing_ec, writing] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", {42}, {}, {}, 600, 0, requirement);
    ASSERT_EQ(EC_OK, writing_ec);
    EXPECT_TRUE(writing.locations().cache_locations_view().empty());
    for (const auto &session : sessions) {
        ASSERT_EQ(
            EC_OK,
            cache_manager_->FinishWriteCache(request_context_.get(), "test_instance", session, BlockMaskOffset{1}));
    }
    // Once satisfied, exhausted allocation quota must not reject this request.
    auto quota = group->quota();
    quota.set_capacity(0);
    group->set_quota(quota);
    auto [done_ec, done] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", {42}, {}, {}, 600, 0, requirement);
    ASSERT_EQ(EC_OK, done_ec);
    EXPECT_TRUE(done.locations().cache_locations_view().empty());
    auto searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("test_instance");
    std::vector<CacheLocationMap> maps;
    ASSERT_EQ(EC_OK, searcher->BatchGetLocation(request_context_.get(), {42}, BlockMaskOffset{0}, maps));
    ASSERT_EQ(1u, maps.size());
    EXPECT_EQ(102u, maps[0].size());
}

TEST_F(CacheManagerTest, TestStorageReplicaRequirementSkipsDeletingAndPreservesBatchMask) {
    registry_manager_->instance_group_configs_.at("default")->set_storage_candidates({"hot_01", "cold_01"});
    auto searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("test_instance");
    const std::array storages{"hot_01", "cold_01"};
    const std::vector<std::array<CacheLocationStatus, 2>> states{
        {CLS_WRITING, CLS_WRITING},
        {CLS_NOT_FOUND, CLS_NOT_FOUND},
        {CLS_NEW, CLS_NEW},
        {CLS_DELETING, CLS_DELETING},
        {CLS_SERVING, CLS_SERVING},
        {CLS_SERVING, CLS_DELETING},
    };
    const CacheManager::KeyVector keys{900, 901, 902, 903, 904, 905, 906};
    for (size_t i = 0; i < states.size(); ++i) {
        for (size_t replica = 0; replica < storages.size(); ++replica) {
            const auto status = states[i][replica];
            auto loc = std::make_shared<CacheLocation>(
                DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                1,
                std::vector<LocationSpec>{
                    LocationSpec("tp0", std::string("dummy://") + storages[replica] + "/state?size=1")});
            std::vector<std::string> ids;
            ASSERT_EQ(EC_OK, BatchAddLocationForTest(searcher, request_context_.get(), {keys[i + 1]}, {loc}, ids));
            if (status != CLS_WRITING) {
                std::vector<std::vector<ErrorCode>> results;
                ASSERT_EQ(
                    EC_OK,
                    searcher->BatchCASLocationStatus(request_context_.get(),
                                                     {keys[i + 1]},
                                                     {{MetaSearcher::LocationCASTask{ids[0], CLS_WRITING, status}}},
                                                     results));
                ASSERT_EQ(EC_OK, results.at(0).at(0));
            }
        }
    }
    // Legacy min-replica, exact type and exclusion mode share the same state rules.
    const std::vector<std::pair<std::optional<DataStorageType>, std::vector<DataStorageType>>> modes{
        {std::nullopt, {}},
        {DataStorageType::DATA_STORAGE_TYPE_DUMMY, {}},
        {std::nullopt, {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2}},
    };
    for (const auto &[target, excluded] : modes) {
        CacheManager::KeyVector new_keys;
        std::vector<std::string_view> new_groups;
        std::vector<std::string> new_targets;
        BlockMask mask;
        ASSERT_EQ(EC_OK,
                  cache_manager_->FilterWriteCache(request_context_.get(),
                                                   "test_instance",
                                                   searcher.get(),
                                                   keys,
                                                   new_keys,
                                                   {},
                                                   new_groups,
                                                   mask,
                                                   2,
                                                   new_targets,
                                                   target,
                                                   excluded));
        EXPECT_EQ((CacheManager::KeyVector{900, 902, 904, 906}), new_keys);
        ASSERT_TRUE(std::holds_alternative<BlockMaskVector>(mask));
        EXPECT_EQ((BlockMaskVector{false, true, false, true, false, true, false}), std::get<BlockMaskVector>(mask));
    }

    auto [rewrite_ec, rewrite] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", {906}, {}, {}, 600, 2);
    ASSERT_EQ(EC_OK, rewrite_ec);
    EXPECT_EQ(1u, rewrite.locations().cache_locations_view().size());

    ASSERT_EQ(EC_OK,
              cache_manager_
                  ->RegisterInstance(request_context_.get(),
                                     "default",
                                     "storage_replica_other",
                                     64,
                                     createLocationSpecInfos(),
                                     createModelDeployment(),
                                     {},
                                     CacheManager::QueryType::QT_UNSPECIFIED)
                  .first);
    auto [ec, info] = cache_manager_->StartWriteCache(
        request_context_.get(),
        "storage_replica_other",
        {901},
        {},
        {},
        600,
        0,
        CacheManager::StorageReplicaRequirement{DataStorageType::DATA_STORAGE_TYPE_DUMMY, 1});
    ASSERT_EQ(EC_OK, ec);
    EXPECT_EQ(1u, info.locations().cache_locations_view().size());
}

TEST_F(CacheManagerTest, TestExcludedStorageReplicasCountAcrossTypes) {
    auto group = registry_manager_->instance_group_configs_.at("default");
    group->set_storage_candidates({"nfs_01", "hot_01"});
    using Requirement = CacheManager::StorageReplicaRequirement;
    for (auto type : {DataStorageType::DATA_STORAGE_TYPE_NFS, DataStorageType::DATA_STORAGE_TYPE_DUMMY}) {
        auto [ec, info] = cache_manager_->StartWriteCache(
            request_context_.get(), "test_instance", {42}, {}, {}, 600, 0, Requirement{type, 1});
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(1u, info.locations().cache_locations_view().size());
        ASSERT_EQ(EC_OK,
                  cache_manager_->FinishWriteCache(
                      request_context_.get(), "test_instance", info.write_session_id(), BlockMaskOffset{1}));
    }
    Requirement requirement{
        DataStorageType::DATA_STORAGE_TYPE_UNKNOWN,
        2,
        {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2}};
    auto [ec, info] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", {42}, {}, {}, 600, 0, requirement);
    ASSERT_EQ(EC_OK, ec);
    EXPECT_TRUE(info.locations().cache_locations_view().empty());

    // Excluding an existing NFS copy requires one more Dummy copy, and also
    // excludes NFS from allocation despite its first position in the candidate list.
    requirement.excluded_storage_types.push_back(DataStorageType::DATA_STORAGE_TYPE_NFS);
    auto [write_ec, write] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", {42}, {}, {}, 600, 0, requirement);
    ASSERT_EQ(EC_OK, write_ec);
    ASSERT_EQ(1u, write.locations().cache_locations_view().size());
    EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_DUMMY, write.locations().cache_locations_view()[0].type());
    auto [skip_ec, skip] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", {42}, {}, {}, 600, 0, requirement);
    ASSERT_EQ(EC_OK, skip_ec);
    EXPECT_TRUE(skip.locations().cache_locations_view().empty());
}

TEST_F(CacheManagerTest, TestExcludedStorageReplicasHonorMarkOutsideCandidates) {
    auto group = registry_manager_->instance_group_configs_.at("default");
    group->set_storage_candidates({"nfs_01"});
    auto [seed_ec, seed] = cache_manager_->StartWriteCache(request_context_.get(), "test_instance", {42}, {}, {}, 600);
    ASSERT_EQ(EC_OK, seed_ec);
    ASSERT_EQ(EC_OK,
              cache_manager_->FinishWriteCache(
                  request_context_.get(), "test_instance", seed.write_session_id(), BlockMaskOffset{1}));
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    const std::string host = "192.168.10.42:8080";
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));
    ASSERT_EQ(EC_OK, CallReportEvent(MakeSnapshotRequest(host, {{43, "replica"}}), "excluded_mark_seed").first);
    EnableTieredMigrationStrategy("default", "nfs_01", "hot_01");
    ASSERT_EQ(EC_OK, cache_manager_->migration_manager()->MarkForTieredWrite("test_instance", {42, 43}, "hot_01"));
    const CacheManager::StorageReplicaRequirement requirement{
        DataStorageType::DATA_STORAGE_TYPE_UNKNOWN,
        1,
        {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2}};
    auto [ec, info] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", {42, 43}, {}, {}, 600, 0, requirement);
    ASSERT_EQ(EC_OK, ec);
    const auto &locations = info.locations().cache_locations_view();
    ASSERT_EQ(2u, locations.size());
    for (const auto &loc : locations) {
        EXPECT_EQ("hot_01", DataStorageUri(loc.SpecUriString(0)).GetHostName());
    }
    // Both the already-satisfied key and the EventReport-only key use the Mark
    // target, which is intentionally outside ordinary storage_candidates.
    auto [writing_ec, writing] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", {42, 43}, {}, {}, 600, 0, requirement);
    ASSERT_EQ(EC_OK, writing_ec);
    EXPECT_TRUE(writing.locations().cache_locations_view().empty());
    ASSERT_EQ(EC_OK,
              cache_manager_->FinishWriteCache(
                  request_context_.get(), "test_instance", info.write_session_id(), BlockMaskOffset{2}));
    std::vector<MigrationManager::MarkQueryResult> marks;
    ASSERT_EQ(EC_OK, cache_manager_->migration_manager()->BatchGetTieredWriteTargets("test_instance", {42, 43}, marks));
    ASSERT_EQ(2u, marks.size());
    EXPECT_FALSE(marks[0].HasValidMark());
    EXPECT_FALSE(marks[1].HasValidMark());

    // Once the source is gone, the destination alone still satisfies the count.
    auto searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("test_instance");
    std::vector<CacheLocationMap> maps;
    ASSERT_EQ(EC_OK, searcher->BatchGetLocation(request_context_.get(), {42}, BlockMaskOffset{0}, maps));
    for (const auto &[id, loc] : maps.at(0)) {
        if (loc->type() == DataStorageType::DATA_STORAGE_TYPE_NFS) {
            std::vector<std::vector<ErrorCode>> results;
            ASSERT_EQ(
                EC_OK,
                searcher->BatchCASLocationStatus(request_context_.get(),
                                                 {42},
                                                 {{MetaSearcher::LocationCASTask{id, CLS_SERVING, CLS_NOT_FOUND}}},
                                                 results));
            ASSERT_EQ(EC_OK, results.at(0).at(0));
        }
    }
    auto [done_ec, done] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", {42, 43}, {}, {}, 600, 0, requirement);
    ASSERT_EQ(EC_OK, done_ec);
    EXPECT_TRUE(done.locations().cache_locations_view().empty());
}

TEST_F(CacheManagerTest, TestExcludedStorageReplicasKeepBlockedOrExcludedMark) {
    using Requirement = CacheManager::StorageReplicaRequirement;
    auto group = registry_manager_->instance_group_configs_.at("default");
    group->set_storage_candidates({"nfs_01", "hot_01"});
    auto [seed_ec, seed] = cache_manager_->StartWriteCache(request_context_.get(),
                                                           "test_instance",
                                                           {42},
                                                           {},
                                                           {},
                                                           600,
                                                           0,
                                                           Requirement{DataStorageType::DATA_STORAGE_TYPE_NFS, 1});
    ASSERT_EQ(EC_OK, seed_ec);
    ASSERT_EQ(EC_OK,
              cache_manager_->FinishWriteCache(
                  request_context_.get(), "test_instance", seed.write_session_id(), BlockMaskOffset{1}));
    EnableTieredMigrationStrategy("default", "nfs_01", "hot_01");
    ASSERT_EQ(EC_OK, cache_manager_->migration_manager()->MarkForTieredWrite("test_instance", {42}, "hot_01"));

    Requirement excluded{DataStorageType::DATA_STORAGE_TYPE_UNKNOWN, 1, {DataStorageType::DATA_STORAGE_TYPE_DUMMY}};
    auto [skip_ec, skip] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", {42}, {}, {}, 600, 0, excluded);
    ASSERT_EQ(EC_OK, skip_ec);
    EXPECT_TRUE(skip.locations().cache_locations_view().empty());
    excluded.min_location_count = 2;
    auto [ec, info] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", {42}, {}, {}, 600, 0, excluded);
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(1u, info.locations().cache_locations_view().size());
    EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_NFS, info.locations().cache_locations_view()[0].type());
    ASSERT_EQ(EC_OK,
              cache_manager_->FinishWriteCache(
                  request_context_.get(), "test_instance", info.write_session_id(), BlockMaskOffset{1}));

    auto quota = group->quota();
    quota.set_quota_config({QuotaConfig(0, DataStorageType::DATA_STORAGE_TYPE_DUMMY)});
    group->set_quota(quota);
    Requirement blocked{
        DataStorageType::DATA_STORAGE_TYPE_UNKNOWN, 2, {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2}};
    auto [blocked_ec, blocked_info] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", {42}, {}, {}, 600, 0, blocked);
    ASSERT_EQ(EC_OK, blocked_ec);
    EXPECT_TRUE(blocked_info.locations().cache_locations_view().empty());
    blocked.min_location_count = 3;
    auto [fallback_ec, fallback] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", {42}, {}, {}, 600, 0, blocked);
    ASSERT_EQ(EC_OK, fallback_ec);
    ASSERT_EQ(1u, fallback.locations().cache_locations_view().size());
    EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_NFS, fallback.locations().cache_locations_view()[0].type());
    std::vector<MigrationManager::MarkQueryResult> marks;
    ASSERT_EQ(EC_OK, cache_manager_->migration_manager()->BatchGetTieredWriteTargets("test_instance", {42}, marks));
    ASSERT_EQ(1u, marks.size());
    EXPECT_TRUE(marks[0].HasValidMark());
    EXPECT_EQ("hot_01", marks[0].target);
}

class StorageReplicaIdentityTest : public CacheManagerTest {
    class Hf3fsIdentityBackend : public MightExistInterceptor {
    public:
        Hf3fsIdentityBackend(std::shared_ptr<DataStorageBackend> delegate, DataStorageType configured_type)
            : MightExistInterceptor(delegate, [](const auto &uris) { return std::vector<bool>(uris.size(), true); }) {
            config_ = delegate->GetStorageConfig();
            config_.set_type(configured_type);
        }
        DataStorageType GetType() override { return DataStorageType::DATA_STORAGE_TYPE_HF3FS; }
        const StorageConfig &GetStorageConfig() override { return config_; }
    };

public:
    void SetUp() override {
        CacheManagerTest::SetUp();
        auto dsm = registry_manager_->data_storage_manager();
        for (const auto &[name, type] : std::vector<std::pair<std::string, DataStorageType>>{
                 {"hot_01", DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS},
                 {"cold_01", DataStorageType::DATA_STORAGE_TYPE_HF3FS}}) {
            dsm->storage_map_[name] = std::make_shared<Hf3fsIdentityBackend>(dsm->storage_map_.at(name), type);
        }
        registry_manager_->instance_group_configs_.at("default")->set_storage_candidates({"hot_01", "cold_01"});
    }
};

TEST_F(StorageReplicaIdentityTest, CountsConfiguredTypesWithoutChangingLocationProtocol) {
    using Requirement = CacheManager::StorageReplicaRequirement;
    const std::vector<std::pair<Requirement, std::string>> cases{
        {{DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS, 1}, "hot_01"},
        {{DataStorageType::DATA_STORAGE_TYPE_HF3FS, 1}, "cold_01"},
        {{DataStorageType::DATA_STORAGE_TYPE_UNKNOWN, 2, {DataStorageType::DATA_STORAGE_TYPE_HF3FS}}, "hot_01"},
        {{DataStorageType::DATA_STORAGE_TYPE_UNKNOWN, 2, {DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS}}, "cold_01"},
    };
    for (const auto &[requirement, backend] : cases) {
        auto [ec, info] =
            cache_manager_->StartWriteCache(request_context_.get(), "test_instance", {42}, {}, {}, 600, 0, requirement);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(1u, info.locations().cache_locations_view().size());
        const auto &location = info.locations().cache_locations_view()[0];
        EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_HF3FS, location.type());
        EXPECT_EQ(backend, DataStorageUri(location.SpecUriString(0)).GetHostName());
        auto [writing_ec, writing] =
            cache_manager_->StartWriteCache(request_context_.get(), "test_instance", {42}, {}, {}, 600, 0, requirement);
        ASSERT_EQ(EC_OK, writing_ec);
        EXPECT_TRUE(writing.locations().cache_locations_view().empty());
        ASSERT_EQ(EC_OK,
                  cache_manager_->FinishWriteCache(
                      request_context_.get(), "test_instance", info.write_session_id(), BlockMaskOffset{1}));
        auto [skip_ec, skip] =
            cache_manager_->StartWriteCache(request_context_.get(), "test_instance", {42}, {}, {}, 600, 0, requirement);
        ASSERT_EQ(EC_OK, skip_ec);
        EXPECT_TRUE(skip.locations().cache_locations_view().empty());
    }
    auto [old_ec, old] = cache_manager_->StartWriteCache(request_context_.get(), "test_instance", {42}, {}, {}, 600, 4);
    ASSERT_EQ(EC_OK, old_ec);
    EXPECT_TRUE(old.locations().cache_locations_view().empty());
    auto [legacy_ec, legacy] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", {43}, {}, {}, 600);
    ASSERT_EQ(EC_OK, legacy_ec);
    ASSERT_EQ(1u, legacy.locations().cache_locations_view().size());
    EXPECT_EQ("hot_01", DataStorageUri(legacy.locations().cache_locations_view()[0].SpecUriString(0)).GetHostName());
}

TEST_F(StorageReplicaIdentityTest, MarkExclusionsUseConfiguredTypeAndPreserveFinishRules) {
    using Requirement = CacheManager::StorageReplicaRequirement;
    registry_manager_->instance_group_configs_.at("default")->set_storage_candidates({"nfs_01"});
    auto [seed_ec, seed] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", {42, 43}, {}, {}, 600);
    ASSERT_EQ(EC_OK, seed_ec);
    ASSERT_EQ(EC_OK,
              cache_manager_->FinishWriteCache(
                  request_context_.get(), "test_instance", seed.write_session_id(), BlockMaskOffset{2}));
    EnableTieredMigrationStrategy("default", "nfs_01", "hot_01");
    ASSERT_EQ(EC_OK, cache_manager_->migration_manager()->MarkForTieredWrite("test_instance", {42, 43}, "hot_01"));

    Requirement exclude_vcns{
        DataStorageType::DATA_STORAGE_TYPE_UNKNOWN, 1, {DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS}};
    auto [skip_ec, skip] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", {42}, {}, {}, 600, 0, exclude_vcns);
    ASSERT_EQ(EC_OK, skip_ec);
    EXPECT_TRUE(skip.locations().cache_locations_view().empty());
    exclude_vcns.min_location_count = 2;
    auto [fallback_ec, fallback] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", {42}, {}, {}, 600, 0, exclude_vcns);
    ASSERT_EQ(EC_OK, fallback_ec);
    ASSERT_EQ(1u, fallback.locations().cache_locations_view().size());
    EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_NFS, fallback.locations().cache_locations_view()[0].type());
    ASSERT_EQ(EC_OK,
              cache_manager_->FinishWriteCache(
                  request_context_.get(), "test_instance", fallback.write_session_id(), BlockMaskOffset{1}));

    const Requirement exclude_hf3fs{
        DataStorageType::DATA_STORAGE_TYPE_UNKNOWN, 1, {DataStorageType::DATA_STORAGE_TYPE_HF3FS}};
    auto [mark_ec, mark] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", {43}, {}, {}, 600, 0, exclude_hf3fs);
    ASSERT_EQ(EC_OK, mark_ec);
    ASSERT_EQ(1u, mark.locations().cache_locations_view().size());
    EXPECT_EQ("hot_01", DataStorageUri(mark.locations().cache_locations_view()[0].SpecUriString(0)).GetHostName());
    EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_HF3FS, mark.locations().cache_locations_view()[0].type());
    ASSERT_EQ(EC_OK,
              cache_manager_->FinishWriteCache(
                  request_context_.get(), "test_instance", mark.write_session_id(), BlockMaskOffset{1}));
    std::vector<MigrationManager::MarkQueryResult> marks;
    ASSERT_EQ(EC_OK, cache_manager_->migration_manager()->BatchGetTieredWriteTargets("test_instance", {42, 43}, marks));
    ASSERT_EQ(2u, marks.size());
    EXPECT_TRUE(marks[0].HasValidMark());
    EXPECT_FALSE(marks[1].HasValidMark());
}

TEST_F(StorageReplicaIdentityTest, UnresolvedIdentityDoesNotGuessHf3fsOrVcns) {
    auto searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("test_instance");
    auto location = std::make_shared<CacheLocation>(
        DataStorageType::DATA_STORAGE_TYPE_HF3FS,
        1,
        std::vector<LocationSpec>{LocationSpec("tp0", "hf3fs://removed_backend/block?size=1")});
    std::vector<std::string> ids;
    ASSERT_EQ(EC_OK, BatchAddLocationForTest(searcher, request_context_.get(), {42}, {location}, ids));
    using Requirement = CacheManager::StorageReplicaRequirement;
    const std::vector<Requirement> requirements{
        {DataStorageType::DATA_STORAGE_TYPE_HF3FS, 1},
        {DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS, 1},
        {DataStorageType::DATA_STORAGE_TYPE_UNKNOWN, 1, {DataStorageType::DATA_STORAGE_TYPE_HF3FS}},
        {DataStorageType::DATA_STORAGE_TYPE_UNKNOWN, 1, {DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS}},
    };
    for (const auto &requirement : requirements) {
        CacheManager::KeyVector new_keys;
        std::vector<std::string_view> groups;
        std::vector<std::string> targets;
        BlockMask mask;
        const auto target = requirement.storage_type == DataStorageType::DATA_STORAGE_TYPE_UNKNOWN
                                ? std::nullopt
                                : std::optional<DataStorageType>{requirement.storage_type};
        ASSERT_EQ(EC_OK,
                  cache_manager_->FilterWriteCache(request_context_.get(),
                                                   "test_instance",
                                                   searcher.get(),
                                                   {42},
                                                   new_keys,
                                                   {},
                                                   groups,
                                                   mask,
                                                   1,
                                                   targets,
                                                   target,
                                                   requirement.excluded_storage_types));
        EXPECT_EQ((CacheManager::KeyVector{42}), new_keys);
    }
    // An EventReport-only exclusion does not need to distinguish the two identities.
    const Requirement exclude_events{
        DataStorageType::DATA_STORAGE_TYPE_UNKNOWN, 1, {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2}};
    auto [ec, info] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", {42}, {}, {}, 600, 0, exclude_events);
    ASSERT_EQ(EC_OK, ec);
    EXPECT_TRUE(info.locations().cache_locations_view().empty());
}

TEST_F(CacheManagerTest, TestStorageReplicaRequirementValidation) {
    using Requirement = CacheManager::StorageReplicaRequirement;
    const std::vector<std::pair<Requirement, std::string>> invalid{
        {{}, "min_location_count must be positive"},
        {{DataStorageType::DATA_STORAGE_TYPE_DUMMY, 0}, "min_location_count must be positive"},
        {{DataStorageType::DATA_STORAGE_TYPE_DUMMY, -1}, "min_location_count must be positive"},
        {{DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, 1}, "cannot target EventReport"},
        {{DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, 1}, "cannot target EventReport"},
        {{DataStorageType::COUNT, 1}, "storage_type is unknown"},
        {{static_cast<DataStorageType>(255), 1}, "storage_type is unknown"},
        {{DataStorageType::DATA_STORAGE_TYPE_UNKNOWN, 1, {}}, "is required"},
        {{DataStorageType::DATA_STORAGE_TYPE_UNKNOWN, 0, {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2}},
         "min_location_count must be positive"},
        {{DataStorageType::DATA_STORAGE_TYPE_UNKNOWN, 1, {DataStorageType::DATA_STORAGE_TYPE_UNKNOWN}},
         "excluded_storage_types contains an unspecified or unknown type"},
        {{DataStorageType::DATA_STORAGE_TYPE_UNKNOWN, 1, {DataStorageType::COUNT}},
         "excluded_storage_types contains an unspecified or unknown type"},
        {{DataStorageType::DATA_STORAGE_TYPE_DUMMY, 1, {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2}},
         "mutually exclusive"},
    };
    for (const auto &[requirement, message] : invalid) {
        RequestContext context("replica-validation");
        EXPECT_EQ(EC_BADARGS,
                  cache_manager_->StartWriteCache(&context, "test_instance", {42}, {}, {}, 600, 0, requirement).first);
        EXPECT_NE(std::string::npos, context.error_tracer()->ToJsonString().find(message));
    }
    for (int32_t old_count : {-1, 1, 2}) {
        RequestContext context("replica-old-count-validation");
        EXPECT_EQ(EC_BADARGS,
                  cache_manager_
                      ->StartWriteCache(&context,
                                        "test_instance",
                                        {42},
                                        {},
                                        {},
                                        600,
                                        old_count,
                                        Requirement{DataStorageType::DATA_STORAGE_TYPE_DUMMY, 1})
                      .first);
        EXPECT_NE(std::string::npos, context.error_tracer()->ToJsonString().find("requires min_replica_count=0"));
    }
}

TEST_F(CacheManagerTest, TestStorageReplicaRequirementRepeatedExclusions) {
    CacheManager::StorageReplicaRequirement requirement{
        DataStorageType::DATA_STORAGE_TYPE_UNKNOWN,
        1,
        std::vector<DataStorageType>(4096, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2)};
    auto [ec, info] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", {42}, {}, {}, 600, 0, requirement);
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(1u, info.locations().cache_locations_view().size());
    auto [skip_ec, skipped] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", {42}, {}, {}, 600, 0, requirement);
    ASSERT_EQ(EC_OK, skip_ec);
    EXPECT_TRUE(skipped.locations().cache_locations_view().empty());

    // Validate the entire input even after every legal type has been seen.
    for (size_t type = 1; type < static_cast<size_t>(DataStorageType::COUNT); ++type) {
        requirement.excluded_storage_types.push_back(static_cast<DataStorageType>(type));
    }
    requirement.excluded_storage_types.push_back(DataStorageType::COUNT);
    RequestContext context("replica-invalid-exclusion-tail");
    EXPECT_EQ(EC_BADARGS,
              cache_manager_->StartWriteCache(&context, "test_instance", {43}, {}, {}, 600, 0, requirement).first);
    EXPECT_NE(std::string::npos, context.error_tracer()->ToJsonString().find("excluded_storage_types"));
}

TEST_F(CacheManagerTest, TestStorageReplicaRequirementPreservesSpecGroups) {
    registry_manager_->instance_group_configs_.at("default")->set_storage_candidates({"hot_01"});
    ASSERT_EQ(EC_OK,
              cache_manager_
                  ->RegisterInstance(request_context_.get(),
                                     "default",
                                     "storage_specs",
                                     64,
                                     {LocationSpecInfo("tp0_F", 512), LocationSpecInfo("tp0_L", 512)},
                                     createModelDeployment(),
                                     {LocationSpecGroup("F", {"tp0_F"}),
                                      LocationSpecGroup("L", {"tp0_L"}),
                                      LocationSpecGroup("FL", {"tp0_F", "tp0_L"})},
                                     CacheManager::QueryType::QT_UNSPECIFIED)
                  .first);
    const CacheManager::StorageReplicaRequirement requirement{DataStorageType::DATA_STORAGE_TYPE_DUMMY, 1};
    auto [full_ec, full] =
        cache_manager_->StartWriteCache(request_context_.get(), "storage_specs", {42}, {}, {"F"}, 600, 0, requirement);
    ASSERT_EQ(EC_OK, full_ec);
    ASSERT_EQ(1u, full.locations().cache_locations_view().size());
    EXPECT_EQ(1, full.locations().cache_locations_view()[0].spec_size());
    for (const std::vector<std::string> &groups : {std::vector<std::string>{}, std::vector<std::string>{""}}) {
        auto [ec, info] = cache_manager_->StartWriteCache(
            request_context_.get(), "storage_specs", {42}, {}, groups, 600, 0, requirement);
        ASSERT_EQ(EC_OK, ec);
        EXPECT_TRUE(info.locations().cache_locations_view().empty());
    }
    auto [linear_ec, linear] =
        cache_manager_->StartWriteCache(request_context_.get(), "storage_specs", {42}, {}, {"L"}, 600, 0, requirement);
    ASSERT_EQ(EC_OK, linear_ec);
    ASSERT_EQ(1u, linear.locations().cache_locations_view().size());
    EXPECT_EQ("tp0_L", linear.locations().cache_locations_view()[0].SpecName(0));
    auto [both_ec, both] =
        cache_manager_->StartWriteCache(request_context_.get(), "storage_specs", {42}, {}, {"FL"}, 600, 0, requirement);
    ASSERT_EQ(EC_OK, both_ec);
    ASSERT_EQ(1u, both.locations().cache_locations_view().size());
    EXPECT_EQ(2, both.locations().cache_locations_view()[0].spec_size());
}

TEST_F(CacheManagerTest, TestStorageReplicaRequirementKeepsMarkAndFinishRules) {
    auto [seed_ec, seed] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", {42, 43}, {}, {}, 600);
    ASSERT_EQ(EC_OK, seed_ec);
    ASSERT_EQ(EC_OK,
              cache_manager_->FinishWriteCache(
                  request_context_.get(), "test_instance", seed.write_session_id(), BlockMaskOffset{2}));
    EnableTieredMigrationStrategy();
    registry_manager_->instance_group_configs_.at("default")->set_storage_candidates({"hot_01", "cold_01"});
    ASSERT_EQ(EC_OK, cache_manager_->migration_manager()->MarkForTieredWrite("test_instance", {42}, "cold_01"));
    const CacheManager::StorageReplicaRequirement requirement{DataStorageType::DATA_STORAGE_TYPE_DUMMY, 1};
    auto [ec, info] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", {42}, {}, {}, 600, 0, requirement);
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(1u, info.locations().cache_locations_view().size());
    EXPECT_EQ("hot_01", DataStorageUri(info.locations().cache_locations_view()[0].SpecUriString(0)).GetHostName());
    ASSERT_EQ(EC_OK,
              cache_manager_->FinishWriteCache(
                  request_context_.get(), "test_instance", info.write_session_id(), BlockMaskOffset{1}));
    auto [skip_ec, skip] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", {42}, {}, {}, 600, 0, requirement);
    ASSERT_EQ(EC_OK, skip_ec);
    EXPECT_TRUE(skip.locations().cache_locations_view().empty());
    std::vector<MigrationManager::MarkQueryResult> marks;
    ASSERT_EQ(EC_OK, cache_manager_->migration_manager()->BatchGetTieredWriteTargets("test_instance", {42}, marks));
    ASSERT_EQ(1u, marks.size());
    EXPECT_TRUE(marks[0].HasValidMark());
    EXPECT_EQ("cold_01", marks[0].target);

    ASSERT_EQ(EC_OK, cache_manager_->migration_manager()->MarkForTieredWrite("test_instance", {43}, "hot_01"));
    auto [same_ec, same] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", {43}, {}, {}, 600, 0, requirement);
    ASSERT_EQ(EC_OK, same_ec);
    ASSERT_EQ(EC_OK,
              cache_manager_->FinishWriteCache(
                  request_context_.get(), "test_instance", same.write_session_id(), BlockMaskOffset{1}));
    ASSERT_EQ(EC_OK, cache_manager_->migration_manager()->BatchGetTieredWriteTargets("test_instance", {43}, marks));
    ASSERT_EQ(1u, marks.size());
    EXPECT_FALSE(marks[0].HasValidMark());
}

TEST_F(CacheManagerTest, TestStartWriteCacheWithLocationSpecGroup) {
    auto expected = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    std::vector<LocationSpecInfo> location_spec_infos = {
        LocationSpecInfo("tp0_F0", 512),
        LocationSpecInfo("tp1_F0", 512),
        LocationSpecInfo("tp0_L1", 512),
        LocationSpecInfo("tp1_L1", 512),
    };
    std::vector<LocationSpecGroup> location_spec_groups = {
        LocationSpecGroup("F0L1", {"tp0_F0", "tp1_F0", "tp0_L1", "tp1_L1"}),
        LocationSpecGroup("F0", {"tp0_F0", "tp1_F0"}),
    };

    ASSERT_EQ(expected,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               "test_instance2",
                                               64,
                                               location_spec_infos,
                                               createModelDeployment(),
                                               location_spec_groups,
                                               CacheManager::QueryType::QT_UNSPECIFIED));
    // have been sorted
    ASSERT_EQ(
        std::string("F0"),
        cache_manager_->registry_manager_->instance_infos_.at("test_instance2")->location_spec_groups().at(0).name());
    ASSERT_EQ(std::vector<std::string>({"tp0_F0", "tp0_L1", "tp1_F0", "tp1_L1"}),
              cache_manager_->registry_manager_->instance_infos_.at("test_instance2")
                  ->location_spec_groups()
                  .at(1)
                  .spec_names());
    {
        std::vector<int64_t> keys{1, 2, 3};
        auto [ec, start_write_cache_info] =
            cache_manager_->StartWriteCache(request_context_.get(), "test_instance2", keys, {}, {}, 1000);
        ASSERT_EQ(EC_OK, ec);
        const auto &cache_locations_view = start_write_cache_info.locations().cache_locations_view();
        ASSERT_EQ(0, std::get<BlockMaskOffset>(start_write_cache_info.block_mask()));
        ASSERT_EQ(3, cache_locations_view.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            const auto &cache_location = cache_locations_view[i];
            ASSERT_EQ(kDefaultStorageType, cache_location.type());
            ASSERT_EQ(4, cache_location.spec_size());
            ASSERT_EQ(4u, cache_location.SpecCount());
        }
    }
    {
        std::vector<int64_t> keys{11, 12, 13};
        auto [ec, start_write_cache_info] = cache_manager_->StartWriteCache(
            request_context_.get(), "test_instance2", keys, {}, {"F0", "F0", "F0L1"}, 1000);
        ASSERT_EQ(EC_OK, ec);
        const auto &cache_locations_view = start_write_cache_info.locations().cache_locations_view();
        ASSERT_EQ(0, std::get<BlockMaskOffset>(start_write_cache_info.block_mask()));
        ASSERT_EQ(3, cache_locations_view.size());
        for (size_t i = 0; i < 2; ++i) {
            const auto &cache_location = cache_locations_view[i];
            ASSERT_EQ(2, cache_location.spec_size());
            ASSERT_EQ(2u, cache_location.SpecCount());
            ASSERT_EQ(std::string("tp0_F0"), cache_location.SpecName(0));
            ASSERT_EQ(std::string("tp1_F0"), cache_location.SpecName(1));
        }
        {
            const auto &cache_location = cache_locations_view[2];
            ASSERT_EQ(4, cache_location.spec_size());
            ASSERT_EQ(4u, cache_location.SpecCount());
            ASSERT_EQ(std::string("tp0_F0"), cache_location.SpecName(0));
            ASSERT_EQ(std::string("tp1_F0"), cache_location.SpecName(1));
            ASSERT_EQ(std::string("tp0_L1"), cache_location.SpecName(2));
            ASSERT_EQ(std::string("tp1_L1"), cache_location.SpecName(3));
        }
    }
    {
        std::vector<int64_t> keys{22, 22, 23, 24};
        {
            auto [ec, start_write_cache_info] = cache_manager_->StartWriteCache(
                request_context_.get(), "test_instance2", keys, {}, {"F0L1", "F0", "F0L1"}, 1000);
            ASSERT_EQ(EC_ERROR, ec);
        }
        {
            auto [ec, start_write_cache_info] = cache_manager_->StartWriteCache(
                request_context_.get(), "test_instance2", keys, {}, {"F0L1", "F0", "F0L1_notexist"}, 1000);
            ASSERT_EQ(EC_ERROR, ec);
        }
        {
            auto [ec, start_write_cache_info] = cache_manager_->StartWriteCache(
                request_context_.get(), "test_instance2", keys, {}, {"F0", "F0L1", "F0", "F0L1"}, 1000);
            ASSERT_EQ(EC_OK, ec);
            const auto &cache_locations_view = start_write_cache_info.locations().cache_locations_view();
            ASSERT_EQ(0, std::get<BlockMaskOffset>(start_write_cache_info.block_mask()));
            ASSERT_EQ(4, cache_locations_view.size());
            for (size_t i : std::vector<size_t>({0, 2})) {
                const auto &cache_location = cache_locations_view[i];
                ASSERT_EQ(2, cache_location.spec_size());
                ASSERT_EQ(2u, cache_location.SpecCount());
                ASSERT_EQ(std::string("tp0_F0"), cache_location.SpecName(0));
                ASSERT_EQ(std::string("tp1_F0"), cache_location.SpecName(1));
            }
            for (size_t i : std::vector<size_t>({1, 3})) {
                const auto &cache_location = cache_locations_view[i];
                ASSERT_EQ(4, cache_location.spec_size());
                ASSERT_EQ(4u, cache_location.SpecCount());
                ASSERT_EQ(std::string("tp0_F0"), cache_location.SpecName(0));
                ASSERT_EQ(std::string("tp1_F0"), cache_location.SpecName(1));
                ASSERT_EQ(std::string("tp0_L1"), cache_location.SpecName(2));
                ASSERT_EQ(std::string("tp1_L1"), cache_location.SpecName(3));
            }
        }
    }
}

TEST_F(CacheManagerTest, TestWriteCacheTimeout) {
    cache_manager_->reclaimer_task_supervisor_->Stop();
    auto expected = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    ASSERT_EQ(expected,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               "test_instance",
                                               64,
                                               createLocationSpecInfos(),
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_UNSPECIFIED));
    std::vector<int64_t> keys{1, 2};
    auto [ec, start_write_cache_info] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", keys, {}, {}, 1);
    ASSERT_EQ(EC_OK, ec);
    const auto &cache_locations_view = start_write_cache_info.locations().cache_locations_view();
    ASSERT_EQ(0, std::get<BlockMaskOffset>(start_write_cache_info.block_mask()));
    ASSERT_EQ(2, cache_locations_view.size());
    std::this_thread::sleep_for(std::chrono::seconds(6));
    {
        BlockMask block_mask = static_cast<size_t>(2);
        auto ec = cache_manager_->FinishWriteCache(
            request_context_.get(), "test_instance", start_write_cache_info.write_session_id(), block_mask);
        ASSERT_EQ(EC_ERROR, ec);
    }
    ASSERT_EQ(1, cache_manager_->reclaimer_task_supervisor_->cell_queue_.Size());
}

TEST_F(CacheManagerTest, TestGetCacheLocationPrefixMatch) {
    auto expected = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    ASSERT_EQ(expected,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               "test_instance",
                                               64,
                                               createLocationSpecInfos(),
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_UNSPECIFIED));
    std::vector<int64_t> keys{1, 2, 3};
    auto [ec1, start_write_cache_info] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", keys, {}, {}, 100000000);
    ASSERT_EQ(EC_OK, ec1);

    {
        BlockMask block_mask = static_cast<size_t>(0);
        auto [ec, cache_locations] = cache_manager_->GetCacheLocation(request_context_.get(),
                                                                      "test_instance",
                                                                      CacheManager::QueryType::QT_PREFIX_MATCH,
                                                                      keys,
                                                                      {},
                                                                      block_mask,
                                                                      0,
                                                                      {});
        ASSERT_EQ(EC_OK, ec);
        const auto &cache_locations_view = cache_locations.cache_locations_view();
        ASSERT_EQ(0, cache_locations_view.size());
    }
    {
        BlockMask block_mask = static_cast<size_t>(3);
        auto ec = cache_manager_->FinishWriteCache(
            request_context_.get(), "test_instance", start_write_cache_info.write_session_id(), block_mask);
        ASSERT_EQ(EC_OK, ec);
    }
    {
        BlockMask block_mask = static_cast<size_t>(0);
        auto [ec, cache_locations] = cache_manager_->GetCacheLocation(request_context_.get(),
                                                                      "test_instance",
                                                                      CacheManager::QueryType::QT_PREFIX_MATCH,
                                                                      keys,
                                                                      {},
                                                                      block_mask,
                                                                      0,
                                                                      {});
        ASSERT_EQ(EC_OK, ec);
        const auto &cache_locations_view = cache_locations.cache_locations_view();
        ASSERT_EQ(3, cache_locations_view.size());
    }
    {
        std::vector<int64_t> keys{1, 2, 4, 3};
        BlockMask block_mask = static_cast<size_t>(0);
        auto [ec, cache_locations] = cache_manager_->GetCacheLocation(request_context_.get(),
                                                                      "test_instance",
                                                                      CacheManager::QueryType::QT_PREFIX_MATCH,
                                                                      keys,
                                                                      {},
                                                                      block_mask,
                                                                      0,
                                                                      {});
        ASSERT_EQ(EC_OK, ec);
        const auto &cache_locations_view = cache_locations.cache_locations_view();
        ASSERT_EQ(2, cache_locations_view.size());
    }
    {
        BlockMask block_mask = static_cast<size_t>(0);
        auto [ec, cache_locations] = cache_manager_->GetCacheLocation(request_context_.get(),
                                                                      "test_instance",
                                                                      CacheManager::QueryType::QT_PREFIX_MATCH,
                                                                      keys,
                                                                      {},
                                                                      block_mask,
                                                                      0,
                                                                      {"tp0", "tp1", "tp2"});
        ASSERT_EQ(EC_OK, ec);
        const auto &cache_locations_view = cache_locations.cache_locations_view();
        ASSERT_EQ(3, cache_locations_view.size());
        for (auto &cache_location_view : cache_locations_view) {
            ASSERT_EQ(3u, cache_location_view.SpecCount());
        }
    }
}

TEST_F(CacheManagerTest, TestGetCacheLocationHitRateCounters) {
    auto expected = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    ASSERT_EQ(expected,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               "test_instance",
                                               64,
                                               createLocationSpecInfos(),
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_UNSPECIFIED));

    // Write blocks {1, 2, 3}
    std::vector<int64_t> write_keys{1, 2, 3};
    auto [ec1, write_info] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", write_keys, {}, {}, 100000000);
    ASSERT_EQ(EC_OK, ec1);
    BlockMask finish_mask = static_cast<size_t>(3); // all 3 blocks succeeded (offset semantics)
    ASSERT_EQ(EC_OK,
              cache_manager_->FinishWriteCache(
                  request_context_.get(), "test_instance", write_info.write_session_id(), finish_mask));

    // Create a RequestContext with a ServiceMetricsCollector so counters get incremented
    auto svc_collector = std::make_shared<ServiceMetricsCollector>(metrics_registry_);
    ASSERT_TRUE(svc_collector->Init());
    auto metrics_ctx = std::make_unique<RequestContext>("hit_rate_test", svc_collector);

    // Query 1: PrefixMatch with keys {1, 2, 4} → hits {1, 2}, miss at 4
    {
        std::vector<int64_t> query_keys{1, 2, 4};
        BlockMask block_mask = static_cast<size_t>(0);
        auto [ec, result] = cache_manager_->GetCacheLocation(metrics_ctx.get(),
                                                             "test_instance",
                                                             CacheManager::QueryType::QT_PREFIX_MATCH,
                                                             query_keys,
                                                             {},
                                                             block_mask,
                                                             0,
                                                             {});
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(2u, result.cache_locations_view().size()); // 2 hits
    }

    // Query 2: PrefixMatch with keys {1, 2, 3} → all 3 hit
    {
        std::vector<int64_t> query_keys{1, 2, 3};
        BlockMask block_mask = static_cast<size_t>(0);
        auto [ec, result] = cache_manager_->GetCacheLocation(metrics_ctx.get(),
                                                             "test_instance",
                                                             CacheManager::QueryType::QT_PREFIX_MATCH,
                                                             query_keys,
                                                             {},
                                                             block_mask,
                                                             0,
                                                             {});
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(3u, result.cache_locations_view().size()); // 3 hits
    }

    // Verify cumulative counters: query 3+3=6, hit 2+3=5
    Counter query_counter, hit_counter;
    COPY_METRICS_(svc_collector.get(), manager, get_cache_location_query_block_counter, query_counter);
    COPY_METRICS_(svc_collector.get(), manager, get_cache_location_hit_block_counter, hit_counter);
    EXPECT_EQ(6u, query_counter.Get());
    EXPECT_EQ(5u, hit_counter.Get());
}

TEST_F(CacheManagerTest, TestGetCacheLocationHitRateCounters_BatchGet) {
    auto expected = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    ASSERT_EQ(expected,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               "test_instance",
                                               64,
                                               createLocationSpecInfos(),
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_UNSPECIFIED));

    // Write blocks {1, 2, 3}
    std::vector<int64_t> write_keys{1, 2, 3};
    auto [ec1, write_info] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", write_keys, {}, {}, 100000000);
    ASSERT_EQ(EC_OK, ec1);
    BlockMask finish_mask = static_cast<size_t>(3);
    ASSERT_EQ(EC_OK,
              cache_manager_->FinishWriteCache(
                  request_context_.get(), "test_instance", write_info.write_session_id(), finish_mask));

    auto svc_collector = std::make_shared<ServiceMetricsCollector>(metrics_registry_);
    ASSERT_TRUE(svc_collector->Init());
    auto metrics_ctx = std::make_unique<RequestContext>("batch_get_hit_rate_test", svc_collector);

    // BatchGet query: keys {1, 2, 99} → 2 hits (1,2), 1 miss (99)
    {
        std::vector<int64_t> query_keys{1, 2, 99};
        BlockMask block_mask = static_cast<size_t>(0);
        auto [ec, result] = cache_manager_->GetCacheLocation(metrics_ctx.get(),
                                                             "test_instance",
                                                             CacheManager::QueryType::QT_BATCH_GET,
                                                             query_keys,
                                                             {},
                                                             block_mask,
                                                             0,
                                                             {});
        ASSERT_EQ(EC_OK, ec);
        // BatchGet returns all keys; hits have non-empty id, misses have empty id
        ASSERT_EQ(3u, result.cache_locations_view().size());
    }

    Counter query_counter, hit_counter;
    COPY_METRICS_(svc_collector.get(), manager, get_cache_location_query_block_counter, query_counter);
    COPY_METRICS_(svc_collector.get(), manager, get_cache_location_hit_block_counter, hit_counter);
    EXPECT_EQ(3u, query_counter.Get());
    EXPECT_EQ(2u, hit_counter.Get());
}

TEST_F(CacheManagerTest, TestGetCacheLocationHitRateCounters_ErrorPath) {
    auto svc_collector = std::make_shared<ServiceMetricsCollector>(metrics_registry_);
    ASSERT_TRUE(svc_collector->Init());
    auto metrics_ctx = std::make_unique<RequestContext>("error_path_test", svc_collector);

    // Query non-existent instance → should fail and NOT increment counters
    std::vector<int64_t> query_keys{1, 2, 3};
    BlockMask block_mask = static_cast<size_t>(0);
    auto [ec, result] = cache_manager_->GetCacheLocation(metrics_ctx.get(),
                                                         "nonexistent_instance",
                                                         CacheManager::QueryType::QT_PREFIX_MATCH,
                                                         query_keys,
                                                         {},
                                                         block_mask,
                                                         0,
                                                         {});
    EXPECT_NE(EC_OK, ec);

    Counter query_counter, hit_counter;
    COPY_METRICS_(svc_collector.get(), manager, get_cache_location_query_block_counter, query_counter);
    COPY_METRICS_(svc_collector.get(), manager, get_cache_location_hit_block_counter, hit_counter);
    EXPECT_EQ(0u, query_counter.Get());
    EXPECT_EQ(0u, hit_counter.Get());
}

TEST_F(CacheManagerTest, TestGetCacheLocationBatchGet) {
    auto expected = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    ASSERT_EQ(expected,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               "test_instance",
                                               64,
                                               createLocationSpecInfos(),
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_UNSPECIFIED));
    std::vector<int64_t> keys{1, 2, 3, 4};
    auto [ec1, start_write_cache_info] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", keys, {}, {}, 100000000);
    ASSERT_EQ(EC_OK, ec1);
    {
        BlockMask block_mask = static_cast<size_t>(0);
        auto [ec, cache_locations] = cache_manager_->GetCacheLocation(request_context_.get(),
                                                                      "test_instance",
                                                                      CacheManager::QueryType::QT_BATCH_GET,
                                                                      keys,
                                                                      {},
                                                                      block_mask,
                                                                      0,
                                                                      {});
        ASSERT_EQ(EC_OK, ec);
        const auto &cache_locations_view = cache_locations.cache_locations_view();
        ASSERT_EQ(4, cache_locations_view.size());
        for (auto &cache_location : cache_locations_view) {
            ASSERT_EQ(0u, cache_location.SpecCount());
        }
    }
    {
        BlockMask block_mask = static_cast<size_t>(3);
        auto ec = cache_manager_->FinishWriteCache(
            request_context_.get(), "test_instance", start_write_cache_info.write_session_id(), block_mask);
        ASSERT_EQ(EC_OK, ec);
    }
    {
        BlockMask block_mask = static_cast<size_t>(0);
        auto [ec, cache_locations] = cache_manager_->GetCacheLocation(request_context_.get(),
                                                                      "test_instance",
                                                                      CacheManager::QueryType::QT_BATCH_GET,
                                                                      {1, 2, 3, 4},
                                                                      {},
                                                                      block_mask,
                                                                      0,
                                                                      {});
        ASSERT_EQ(EC_OK, ec);
        const auto &cache_locations_view = cache_locations.cache_locations_view();
        ASSERT_EQ(4, cache_locations_view.size());
        for (size_t i = 0; i < 3; i++) {
            ASSERT_EQ(4u, cache_locations_view[i].SpecCount());
            expectNonEmptySpec(cache_locations_view[i]);
        }
        ASSERT_EQ(0u, cache_locations_view[3].SpecCount());
    }
    {
        BlockMask block_mask = static_cast<size_t>(0);
        auto [ec, cache_locations] = cache_manager_->GetCacheLocation(request_context_.get(),
                                                                      "test_instance",
                                                                      CacheManager::QueryType::QT_BATCH_GET,
                                                                      {1, 2, 111, 4},
                                                                      {},
                                                                      block_mask,
                                                                      0,
                                                                      {});
        ASSERT_EQ(EC_OK, ec);
        const auto &cache_locations_view = cache_locations.cache_locations_view();
        ASSERT_EQ(4, cache_locations_view.size());
        for (size_t i = 0; i < 2; i++) {
            ASSERT_EQ(4u, cache_locations_view[i].SpecCount());
            expectNonEmptySpec(cache_locations_view[i]);
        }
        for (size_t i = 2; i < 4; i++) {
            ASSERT_EQ(0u, cache_locations_view[i].SpecCount());
        }
    }
}

TEST_F(CacheManagerTest, TestGetCacheLocationReverseRollSlideWindowMatch) {
    auto expected = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    ASSERT_EQ(expected,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               "test_instance",
                                               64,
                                               createLocationSpecInfos(),
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_UNSPECIFIED));
    std::vector<int64_t> keys{1, 2, 3, 4, 5, 6};
    auto [ec1, start_write_cache_info] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", keys, {}, {}, 100000000);
    ASSERT_EQ(EC_OK, ec1);
    {
        BlockMask block_mask = static_cast<size_t>(0);
        auto [ec, cache_locations] = cache_manager_->GetCacheLocation(request_context_.get(),
                                                                      "test_instance",
                                                                      CacheManager::QueryType::QT_REVERSE_ROLL_SW_MATCH,
                                                                      keys,
                                                                      {},
                                                                      block_mask,
                                                                      2,
                                                                      {});
        ASSERT_EQ(EC_OK, ec);
        const auto &cache_locations_view = cache_locations.cache_locations_view();
        ASSERT_EQ(6, cache_locations_view.size());
        for (const CacheLocationView &cache_location : cache_locations_view) {
            ASSERT_EQ(4u, cache_location.SpecCount());
            expectEmptySpec(cache_location);
        }
    }
    {
        BlockMask block_mask = static_cast<size_t>(5);
        auto ec = cache_manager_->FinishWriteCache(
            request_context_.get(), "test_instance", start_write_cache_info.write_session_id(), block_mask);
        ASSERT_EQ(EC_OK, ec);
    }
    {
        BlockMask block_mask = static_cast<size_t>(0);
        auto [ec, cache_locations] = cache_manager_->GetCacheLocation(request_context_.get(),
                                                                      "test_instance",
                                                                      CacheManager::QueryType::QT_REVERSE_ROLL_SW_MATCH,
                                                                      keys,
                                                                      {},
                                                                      block_mask,
                                                                      3,
                                                                      {});
        ASSERT_EQ(EC_OK, ec);
        const auto &cache_locations_view = cache_locations.cache_locations_view();
        ASSERT_EQ(6, cache_locations_view.size());
        for (const CacheLocationView &location : cache_locations_view) {
            ASSERT_EQ(4u, location.SpecCount());
        }
    }
    {
        BlockMask block_mask = static_cast<size_t>(0);
        auto [ec, cache_locations] = cache_manager_->GetCacheLocation(request_context_.get(),
                                                                      "test_instance",
                                                                      CacheManager::QueryType::QT_REVERSE_ROLL_SW_MATCH,
                                                                      {1, 2, 3, 4, 5, 6, 7},
                                                                      {},
                                                                      block_mask,
                                                                      2,
                                                                      {});
        ASSERT_EQ(EC_OK, ec);
        const auto &cache_locations_view = cache_locations.cache_locations_view();
        ASSERT_EQ(7, cache_locations_view.size());
        for (const CacheLocationView &location : cache_locations_view) {
            ASSERT_EQ(4u, location.SpecCount());
        }

        expectEmptySpec(cache_locations_view[0]);
        expectEmptySpec(cache_locations_view[1]);
        expectEmptySpec(cache_locations_view[2]);
        expectNonEmptySpec(cache_locations_view[3]);
        expectNonEmptySpec(cache_locations_view[4]);
        expectEmptySpec(cache_locations_view[5]);
        expectEmptySpec(cache_locations_view[6]);
    }
    {
        BlockMask block_mask = static_cast<size_t>(0);
        auto [ec, cache_locations] = cache_manager_->GetCacheLocation(request_context_.get(),
                                                                      "test_instance",
                                                                      CacheManager::QueryType::QT_REVERSE_ROLL_SW_MATCH,
                                                                      {1, 2, 3, 10, 5, 6, 7},
                                                                      {},
                                                                      block_mask,
                                                                      2,
                                                                      {});
        ASSERT_EQ(EC_OK, ec);
        const auto &cache_locations_view = cache_locations.cache_locations_view();
        ASSERT_EQ(7, cache_locations_view.size());
        for (const CacheLocationView &location : cache_locations_view) {
            ASSERT_EQ(4u, location.SpecCount());
        }

        expectEmptySpec(cache_locations_view[0]);
        expectNonEmptySpec(cache_locations_view[1]);
        expectNonEmptySpec(cache_locations_view[2]);
        expectEmptySpec(cache_locations_view[3]);
        expectEmptySpec(cache_locations_view[4]);
        expectEmptySpec(cache_locations_view[5]);
        expectEmptySpec(cache_locations_view[6]);
    }
}

TEST_F(CacheManagerTest, TestGetCacheNotExistLocation) {
    auto expected = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    ASSERT_EQ(expected,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               "test_instance",
                                               64,
                                               createLocationSpecInfos(),
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_UNSPECIFIED));
    std::vector<int64_t> keys{1, 2, 3};
    auto [ec1, start_write_cache_info] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", keys, {}, {}, 100000000);
    ASSERT_EQ(EC_OK, ec1);
    {
        BlockMask block_mask = static_cast<size_t>(3);
        auto ec = cache_manager_->FinishWriteCache(
            request_context_.get(), "test_instance", start_write_cache_info.write_session_id(), block_mask);
        ASSERT_EQ(EC_OK, ec);
    }
    {
        std::vector<int64_t> keys{1, 2, 3, 12212};
        BlockMask block_mask = static_cast<size_t>(0);
        auto [ec, cache_locations] = cache_manager_->GetCacheLocation(request_context_.get(),
                                                                      "test_instance",
                                                                      CacheManager::QueryType::QT_PREFIX_MATCH,
                                                                      keys,
                                                                      {},
                                                                      block_mask,
                                                                      0,
                                                                      {});
        ASSERT_EQ(EC_OK, ec);
        const auto &cache_locations_view = cache_locations.cache_locations_view();
        ASSERT_EQ(3, cache_locations_view.size());
    }
}

TEST_F(CacheManagerTest, TestFinishWriteCacheWithBlockMask) {
    auto expected = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    ASSERT_EQ(expected,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               "test_instance",
                                               64,
                                               createLocationSpecInfos(),
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_UNSPECIFIED));
    {
        std::vector<int64_t> keys{1, 2, 3};
        auto [ec1, start_write_cache_info] =
            cache_manager_->StartWriteCache(request_context_.get(), "test_instance", keys, {}, {}, 100000000);
        ASSERT_EQ(EC_OK, ec1);

        {
            BlockMask block_mask = static_cast<size_t>(0);
            auto [ec, cache_locations] = cache_manager_->GetCacheLocation(request_context_.get(),
                                                                          "test_instance",
                                                                          CacheManager::QueryType::QT_PREFIX_MATCH,
                                                                          keys,
                                                                          {},
                                                                          block_mask,
                                                                          0,
                                                                          {});
            ASSERT_EQ(EC_OK, ec);
            const auto &cache_locations_view = cache_locations.cache_locations_view();
            ASSERT_EQ(0, cache_locations_view.size());
        }

        {
            BlockMask block_mask = static_cast<size_t>(2);
            auto ec = cache_manager_->FinishWriteCache(request_context_.get(),
                                                       "test_instance",
                                                       start_write_cache_info.write_session_id(),
                                                       block_mask,
                                                       CacheManager::FinishWriteCacheOptions::WithChecksumBatches({
                                                           {"tp0", {"0x111", "0", "0x333"}},
                                                           {"tp1", {"0xAAA", "", ""}},
                                                       }));
            ASSERT_EQ(EC_OK, ec);
        }

        {
            BlockMask block_mask = static_cast<size_t>(0);
            auto [ec, cache_locations] = cache_manager_->GetCacheLocation(request_context_.get(),
                                                                          "test_instance",
                                                                          CacheManager::QueryType::QT_PREFIX_MATCH,
                                                                          keys,
                                                                          {},
                                                                          block_mask,
                                                                          0,
                                                                          {});
            ASSERT_EQ(EC_OK, ec);
            const auto &cache_locations_view = cache_locations.cache_locations_view();
            ASSERT_EQ(2, cache_locations_view.size());
            ASSERT_GE(cache_locations_view[0].SpecCount(), 2u);
            ASSERT_TRUE(cache_locations_view[0].HasSpecChecksum(0));
            EXPECT_EQ("0x111", cache_locations_view[0].SpecChecksum(0));
            ASSERT_TRUE(cache_locations_view[0].HasSpecChecksum(1));
            EXPECT_EQ("0xAAA", cache_locations_view[0].SpecChecksum(1));
            ASSERT_GE(cache_locations_view[1].SpecCount(), 2u);
            ASSERT_TRUE(cache_locations_view[1].HasSpecChecksum(0));
            EXPECT_EQ("0", cache_locations_view[1].SpecChecksum(0));
            ASSERT_FALSE(cache_locations_view[1].HasSpecChecksum(1));
            EXPECT_EQ("", cache_locations_view[1].SpecChecksum(1));
        }

        {
            BlockMask block_mask = static_cast<size_t>(0);
            auto [ec, cache_metas] =
                cache_manager_->GetCacheMeta(request_context_.get(), "test_instance", keys, {}, block_mask, 0);
            ASSERT_EQ(EC_OK, ec);
            const auto &cache_locations_view = cache_metas.cache_locations_view();
            const auto &metas = cache_metas.metas();
            ASSERT_EQ(3, cache_locations_view.size());
            ASSERT_GE(cache_locations_view[0].SpecCount(), 2u);
            ASSERT_TRUE(cache_locations_view[0].HasSpecChecksum(0));
            EXPECT_EQ("0x111", cache_locations_view[0].SpecChecksum(0));
            ASSERT_TRUE(cache_locations_view[0].HasSpecChecksum(1));
            EXPECT_EQ("0xAAA", cache_locations_view[0].SpecChecksum(1));
            ASSERT_GE(cache_locations_view[1].SpecCount(), 2u);
            ASSERT_TRUE(cache_locations_view[1].HasSpecChecksum(0));
            EXPECT_EQ("0", cache_locations_view[1].SpecChecksum(0));
            ASSERT_FALSE(cache_locations_view[1].HasSpecChecksum(1));
            EXPECT_EQ("", cache_locations_view[1].SpecChecksum(1));
            std::map<std::string, std::string> meta;
            ASSERT_TRUE(Jsonizable::FromJsonString(metas[2], meta));
            ASSERT_TRUE(
                CacheLocation::CacheLocationStatusToString(CacheLocationStatus::CLS_DELETING) == meta.at("status") ||
                CacheLocation::CacheLocationStatusToString(CacheLocationStatus::CLS_NOT_FOUND) == meta.at("status"));
        }
    }

    {
        std::vector<int64_t> keys{4, 5, 6, 7};
        auto [ec1, start_write_cache_info] =
            cache_manager_->StartWriteCache(request_context_.get(), "test_instance", keys, {}, {}, 100000000);
        ASSERT_EQ(EC_OK, ec1);

        {
            BlockMask block_mask = static_cast<size_t>(0);
            auto [ec, cache_locations] = cache_manager_->GetCacheLocation(request_context_.get(),
                                                                          "test_instance",
                                                                          CacheManager::QueryType::QT_PREFIX_MATCH,
                                                                          keys,
                                                                          {},
                                                                          block_mask,
                                                                          0,
                                                                          {});
            ASSERT_EQ(EC_OK, ec);
            const auto &cache_locations_view = cache_locations.cache_locations_view();
            ASSERT_EQ(0, cache_locations_view.size());
        }

        {
            BlockMask block_mask = BlockMaskVector({true, true, false, true});
            auto ec = cache_manager_->FinishWriteCache(
                request_context_.get(), "test_instance", start_write_cache_info.write_session_id(), block_mask);
            ASSERT_EQ(EC_OK, ec);
        }

        {
            BlockMask block_mask = static_cast<size_t>(0);
            auto [ec, cache_locations] = cache_manager_->GetCacheLocation(request_context_.get(),
                                                                          "test_instance",
                                                                          CacheManager::QueryType::QT_PREFIX_MATCH,
                                                                          keys,
                                                                          {},
                                                                          block_mask,
                                                                          0,
                                                                          {});
            ASSERT_EQ(EC_OK, ec);
            const auto &cache_locations_view = cache_locations.cache_locations_view();
            ASSERT_EQ(2, cache_locations_view.size());
        }

        {
            BlockMask block_mask = static_cast<size_t>(0);
            auto [ec, cache_metas] =
                cache_manager_->GetCacheMeta(request_context_.get(), "test_instance", keys, {}, block_mask, 0);
            ASSERT_EQ(EC_OK, ec);
            const auto &cache_locations_view = cache_metas.cache_locations_view();
            const auto &metas = cache_metas.metas();
            ASSERT_EQ(4, cache_locations_view.size());
            std::map<std::string, std::string> meta;
            std::vector<int> pos_vec = {0, 1, 3};
            for (int pos : pos_vec) {
                ASSERT_TRUE(Jsonizable::FromJsonString(metas[pos], meta));
                ASSERT_EQ(CacheLocation::CacheLocationStatusToString(CacheLocationStatus::CLS_SERVING),
                          meta.at("status"));
            }
            ASSERT_TRUE(Jsonizable::FromJsonString(metas[2], meta));
            ASSERT_TRUE(
                CacheLocation::CacheLocationStatusToString(CacheLocationStatus::CLS_DELETING) == meta.at("status") ||
                CacheLocation::CacheLocationStatusToString(CacheLocationStatus::CLS_NOT_FOUND) == meta.at("status"));
        }
    }
}

TEST_F(CacheManagerTest, TestGetCacheMeta) {
    auto expected = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    ASSERT_EQ(expected,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               "test_instance",
                                               64,
                                               createLocationSpecInfos(),
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_UNSPECIFIED));
    std::vector<int64_t> keys{1, 2, 3};
    auto [ec1, start_write_cache_info] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", keys, {}, {}, 100000000);
    ASSERT_EQ(EC_OK, ec1);

    {
        BlockMask block_mask = static_cast<size_t>(0);
        auto [ec, cache_metas] =
            cache_manager_->GetCacheMeta(request_context_.get(), "test_instance", keys, {}, block_mask, 0);
        ASSERT_EQ(EC_OK, ec);
        const auto &cache_locations_view = cache_metas.cache_locations_view();
        const auto &metas = cache_metas.metas();
        ASSERT_EQ(keys.size(), cache_locations_view.size());
        ASSERT_EQ(keys.size(), metas.size());
        for (std::size_t i = 0; i < metas.size(); ++i) {
            std::map<std::string, std::string> meta;
            ASSERT_TRUE(Jsonizable::FromJsonString(metas[i], meta));
            ASSERT_EQ(CacheLocation::CacheLocationStatusToString(CacheLocationStatus::CLS_WRITING), meta.at("status"));
        }
    }
    {
        BlockMask block_mask = static_cast<size_t>(3);
        auto ec = cache_manager_->FinishWriteCache(
            request_context_.get(), "test_instance", start_write_cache_info.write_session_id(), block_mask);
        ASSERT_EQ(EC_OK, ec);
    }
    {
        BlockMask block_mask = static_cast<size_t>(0);
        auto [ec, cache_metas] =
            cache_manager_->GetCacheMeta(request_context_.get(), "test_instance", keys, {}, block_mask, 0);
        ASSERT_EQ(EC_OK, ec);
        const auto &cache_locations_view = cache_metas.cache_locations_view();
        const auto &metas = cache_metas.metas();
        ASSERT_EQ(keys.size(), cache_locations_view.size());
        ASSERT_EQ(keys.size(), metas.size());
        for (std::size_t i = 0; i < metas.size(); ++i) {
            std::map<std::string, std::string> meta;
            ASSERT_TRUE(Jsonizable::FromJsonString(metas[i], meta));
            ASSERT_EQ(CacheLocation::CacheLocationStatusToString(CacheLocationStatus::CLS_SERVING), meta.at("status"));
        }
    }
}

TEST_F(CacheManagerTest, TestGetNotExistCacheMeta) {
    auto expected = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    ASSERT_EQ(expected,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               "test_instance",
                                               64,
                                               createLocationSpecInfos(),
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_UNSPECIFIED));
    std::vector<int64_t> keys{1, 2, 3, 4};
    auto [ec1, start_write_cache_info] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", keys, {}, {}, 100000000);
    ASSERT_EQ(EC_OK, ec1);

    {
        std::vector<int64_t> keys{1, 2, 3, 111111, 4};
        BlockMask block_mask = static_cast<size_t>(0);
        auto [ec, cache_metas] =
            cache_manager_->GetCacheMeta(request_context_.get(), "test_instance", keys, {}, block_mask, 0);
        ASSERT_EQ(EC_OK, ec);
        const auto &cache_locations_view = cache_metas.cache_locations_view();
        const auto &metas = cache_metas.metas();
        ASSERT_EQ(keys.size(), cache_locations_view.size());
        ASSERT_EQ(keys.size(), metas.size());
        std::vector<std::size_t> pos_vec = {0, 1, 2, 4};
        std::map<std::string, std::string> meta;
        ASSERT_TRUE(Jsonizable::FromJsonString(metas[3], meta));
        ASSERT_EQ(CacheLocation::CacheLocationStatusToString(CacheLocationStatus::CLS_NOT_FOUND), meta.at("status"));
        for (std::size_t pos : pos_vec) {
            ASSERT_TRUE(Jsonizable::FromJsonString(metas[pos], meta));
            ASSERT_EQ(CacheLocation::CacheLocationStatusToString(CacheLocationStatus::CLS_WRITING), meta.at("status"));
        }
    }
}

TEST_F(CacheManagerTest, TestGetCacheMetaDetailPreservesPartialResults) {
    Stub stub;
    stub.set(ADDR(MetaSearcher, BatchGetRawMeta), raw_meta_partial_error_stub::BatchGetRawMeta_stub);

    BlockMask block_mask = static_cast<size_t>(0);
    auto [ec, details] =
        cache_manager_->GetCacheMetaDetail(request_context_.get(), "test_instance", {11, 22, 33}, {}, block_mask, 1);

    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(3, details.size());

    EXPECT_EQ(EC_OK, details[0].error_code);
    ASSERT_EQ(1, details[0].locations.size());
    EXPECT_EQ(CacheLocationStatus::CLS_SERVING, details[0].locations[0].status);

    EXPECT_EQ(EC_TIMEOUT, details[1].error_code);
    EXPECT_TRUE(details[1].locations.empty());

    EXPECT_EQ(EC_OK, details[2].error_code);
    ASSERT_EQ(1, details[2].locations.size());
    EXPECT_EQ(CacheLocationStatus::CLS_NOT_FOUND, details[2].locations[0].status);

    auto [all_failed_ec, all_failed_details] =
        cache_manager_->GetCacheMetaDetail(request_context_.get(), "test_instance", {22}, {}, block_mask, 1);
    EXPECT_EQ(EC_TIMEOUT, all_failed_ec);
    ASSERT_EQ(1, all_failed_details.size());
    EXPECT_EQ(EC_TIMEOUT, all_failed_details[0].error_code);
}

TEST_F(CacheManagerTest, TestRemoveCache) {
    auto expected = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    ASSERT_EQ(expected,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               "placeholder_id",
                                               64,
                                               createLocationSpecInfos(),
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_UNSPECIFIED));
    std::vector<int64_t> keys{1, 2, 3};
    auto [ec1, start_write_cache_info] =
        cache_manager_->StartWriteCache(request_context_.get(), "placeholder_id", keys, {}, {}, 100000000);
    ASSERT_EQ(EC_OK, ec1);
    BlockMask block_mask = static_cast<size_t>(0);

    {
        auto [ec, cache_metas] =
            cache_manager_->GetCacheMeta(request_context_.get(), "placeholder_id", keys, {}, block_mask, 0);
        ASSERT_EQ(EC_OK, ec);
        const auto &cache_locations_view = cache_metas.cache_locations_view();
        const auto &metas = cache_metas.metas();
        ASSERT_EQ(3, cache_locations_view.size());
        ASSERT_EQ(3, metas.size());
    }

    {
        auto indexer = cache_manager_->meta_indexer_manager_->GetMetaIndexer("placeholder_id");
        CacheLocationMapVector before;
        ASSERT_EQ(EC_OK, indexer->GetLocations(request_context_.get(), keys, before).ec);
        ASSERT_FALSE(before.front().empty());
        auto migration = cache_manager_->migration_manager();
        migration->DebugInsertActiveCopyTask("placeholder_id", keys.front(), before.front().begin()->first);
        EXPECT_EQ(EC_EXIST,
                  cache_manager_->RemoveCache(request_context_.get(), "placeholder_id", keys, {}, block_mask));
        CacheLocationMapVector after;
        ASSERT_EQ(EC_OK, indexer->GetLocations(request_context_.get(), keys, after).ec);
        ASSERT_EQ(before.size(), after.size());
        for (size_t i = 0; i < before.size(); ++i) {
            ASSERT_EQ(before[i].size(), after[i].size());
            for (const auto &[id, original] : before[i]) {
                EXPECT_TRUE(after[i].at(id)->Equals(*original));
            }
        }
        std::lock_guard lock(migration->task_mutex_);
        ASSERT_TRUE(migration->RemoveActiveTaskLocked("placeholder_id", keys.front()));
    }

    {
        auto ec = cache_manager_->RemoveCache(request_context_.get(), "placeholder_id", keys, {}, block_mask);
        ASSERT_EQ(EC_OK, ec);
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
    }

    {
        auto [ec, cache_metas] =
            cache_manager_->GetCacheMeta(request_context_.get(), "placeholder_id", keys, {}, block_mask, 0);
        ASSERT_EQ(EC_OK, ec);
        const auto &cache_locations_view = cache_metas.cache_locations_view();
        const auto &metas = cache_metas.metas();
        ASSERT_EQ(3, cache_locations_view.size());
        ASSERT_EQ(3, metas.size());
        for (int i = 0; i < 3; ++i) {
            std::map<std::string, std::string> meta;
            ASSERT_TRUE(Jsonizable::FromJsonString(metas[i], meta));
            ASSERT_EQ(CacheLocation::CacheLocationStatusToString(CacheLocationStatus::CLS_NOT_FOUND),
                      meta.at("status"));
        }
    }
}

TEST_F(CacheManagerTest, TestTrimCache) {
    {
        ASSERT_EQ(
            ErrorCode::EC_UNIMPLEMENTED,
            cache_manager_->TrimCache(request_context_.get(), "ins_id_00", proto::meta::TrimStrategy::TS_UNSPECIFIED));
        ASSERT_EQ(ErrorCode::EC_UNIMPLEMENTED,
                  cache_manager_->TrimCache(
                      request_context_.get(), "ins_id_00", proto::meta::TrimStrategy::TS_REMOVE_ALL_META));
        ASSERT_EQ(
            ErrorCode::EC_UNIMPLEMENTED,
            cache_manager_->TrimCache(request_context_.get(), "ins_id_00", proto::meta::TrimStrategy::TS_TIMESTAMP));
    }

    {
        cache_manager_->RegisterInstance(request_context_.get(),
                                         "default",
                                         "placeholder_id",
                                         64,
                                         createLocationSpecInfos(),
                                         createModelDeployment(),
                                         std::vector<LocationSpecGroup>(),
                                         CacheManager::QueryType::QT_UNSPECIFIED);
        std::vector<std::int64_t> keys{1, 2, 3};
        auto [ec0, _info] =
            cache_manager_->StartWriteCache(request_context_.get(), "placeholder_id", keys, {}, {}, 100000000);

        auto ec1 = cache_manager_->TrimCache(
            request_context_.get(), "placeholder_id", proto::meta::TrimStrategy::TS_REMOVE_ALL_CACHE);
        ASSERT_EQ(ErrorCode::EC_OK, ec1);
        BlockMask block_mask = static_cast<std::size_t>(0);

        auto [ec2, cache_metas] =
            cache_manager_->GetCacheMeta(request_context_.get(), "placeholder_id", keys, {}, block_mask, 0);
        const auto &cache_locations_view = cache_metas.cache_locations_view();
        const auto &metas = cache_metas.metas();
        ASSERT_EQ(3, cache_locations_view.size());
        ASSERT_EQ(3, metas.size());
        for (int i = 0; i < 3; ++i) {
            std::map<std::string, std::string> meta;
            ASSERT_TRUE(Jsonizable::FromJsonString(metas[i], meta));
            ASSERT_EQ(CacheLocation::CacheLocationStatusToString(CacheLocationStatus::CLS_NOT_FOUND),
                      meta.at("status"));
        }
    }

    {
        cache_manager_->RegisterInstance(request_context_.get(),
                                         "default",
                                         "placeholder_id",
                                         64,
                                         createLocationSpecInfos(),
                                         createModelDeployment(),
                                         std::vector<LocationSpecGroup>(),
                                         CacheManager::QueryType::QT_UNSPECIFIED);
        std::vector<std::int64_t> keys;
        for (std::int64_t i = 0; i < 65; ++i) {
            keys.push_back(i);
        }

        auto [ec0, _info] =
            cache_manager_->StartWriteCache(request_context_.get(), "placeholder_id", keys, {}, {}, 100000000);

        auto ec1 = cache_manager_->TrimCache(
            request_context_.get(), "placeholder_id", proto::meta::TrimStrategy::TS_REMOVE_ALL_CACHE);
        ASSERT_EQ(ErrorCode::EC_OK, ec1);
        BlockMask block_mask = static_cast<std::size_t>(0);

        auto [ec2, cache_metas] =
            cache_manager_->GetCacheMeta(request_context_.get(), "placeholder_id", keys, {}, block_mask, 0);
        const auto &cache_locations_view = cache_metas.cache_locations_view();
        const auto &metas = cache_metas.metas();
        ASSERT_EQ(65, cache_locations_view.size());
        ASSERT_EQ(65, metas.size());
        for (int i = 0; i < 65; ++i) {
            std::map<std::string, std::string> meta;
            ASSERT_TRUE(Jsonizable::FromJsonString(metas[i], meta));
            ASSERT_EQ(CacheLocation::CacheLocationStatusToString(CacheLocationStatus::CLS_NOT_FOUND),
                      meta.at("status"));
        }
    }
}

TEST_F(CacheManagerTest, TestTrimCacheSyncsMetadataOnceAcrossScanPages) {
    auto *meta_backend = InstallControllableMetaBackend();
    ASSERT_NE(nullptr, meta_backend);
    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("test_instance");
    ASSERT_NE(nullptr, meta_searcher);

    constexpr size_t key_count = 1024;
    KeyVector keys;
    CacheLocationVector locations;
    keys.reserve(key_count);
    locations.reserve(key_count);
    for (size_t i = 0; i < key_count; ++i) {
        keys.push_back(static_cast<int64_t>(i));
        locations.push_back(std::make_shared<CacheLocation>(
            DataStorageType::DATA_STORAGE_TYPE_DUMMY,
            1,
            std::vector<LocationSpec>{LocationSpec("tp0", "dummy://hot_01/trim_" + std::to_string(i) + "?size=1")}));
    }
    std::vector<std::string> location_ids;
    ASSERT_EQ(EC_OK, BatchAddLocationForTest(meta_searcher, request_context_.get(), keys, locations, location_ids));

    EXPECT_EQ(EC_OK,
              cache_manager_->TrimCache(
                  request_context_.get(), "test_instance", proto::meta::TrimStrategy::TS_REMOVE_ALL_CACHE));
    EXPECT_GT(meta_backend->GetListKeysCallCount(), 1u);
    EXPECT_EQ(1u, meta_backend->GetSyncAllCallCount());
}

TEST_F(CacheManagerTest, TestTrimCacheRunsBoundedConcurrentDeletesBeforeSync) {
    auto *meta_backend = InstallControllableMetaBackend();
    ASSERT_NE(nullptr, meta_backend);
    AddDummyLocationsForTrim(2048, "hot_01");

    auto data_storage_manager = registry_manager_->data_storage_manager();
    auto blocking_backend = std::make_shared<BlockingDeleteBackend>(data_storage_manager->storage_map_.at("hot_01"));
    data_storage_manager->storage_map_["hot_01"] = blocking_backend;

    auto trim_future = std::async(std::launch::async, [this] {
        return cache_manager_->TrimCache(
            request_context_.get(), "test_instance", proto::meta::TrimStrategy::TS_REMOVE_ALL_CACHE);
    });

    const size_t worker_count = cache_manager_->schedule_plan_executor_->GetWorkerCount();
    const bool workers_busy = blocking_backend->WaitForActiveDeletes(worker_count, std::chrono::seconds(5));
    size_t waiting_tasks = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (workers_busy && std::chrono::steady_clock::now() < deadline) {
        {
            std::lock_guard<std::mutex> lock(cache_manager_->schedule_plan_executor_->queue_mutex_);
            waiting_tasks = cache_manager_->schedule_plan_executor_->WaitingTaskCountLocked();
        }
        if (waiting_tasks >= worker_count) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const size_t sync_count_while_deleting = meta_backend->GetSyncAllCallCount();
    blocking_backend->ReleaseDeletes();

    EXPECT_TRUE(workers_busy);
    EXPECT_GE(waiting_tasks, worker_count);
    EXPECT_LE(waiting_tasks + worker_count,
              cache_manager_->schedule_plan_executor_->Deletes().limits.sources[2].requests);
    EXPECT_EQ(0u, sync_count_while_deleting);
    EXPECT_EQ(EC_OK, trim_future.get());
    EXPECT_EQ(worker_count, blocking_backend->MaxActiveDeletes());
    EXPECT_EQ(1u, meta_backend->GetSyncAllCallCount());
}

TEST_F(CacheManagerTest, TestTrimCacheContinuesAfterPartialDeleteFailure) {
    auto *meta_backend = InstallControllableMetaBackend();
    ASSERT_NE(nullptr, meta_backend);
    AddDummyLocationsForTrim(2048, "missing_storage");

    EXPECT_EQ(EC_ERROR,
              cache_manager_->TrimCache(
                  request_context_.get(), "test_instance", proto::meta::TrimStrategy::TS_REMOVE_ALL_CACHE));
    EXPECT_GT(meta_backend->GetListKeysCallCount(), 2 * cache_manager_->schedule_plan_executor_->GetWorkerCount());
    EXPECT_EQ(1u, meta_backend->GetSyncAllCallCount());
}

TEST_F(CacheManagerTest, TestTrimCacheStopsSubmittingAfterExecutorFailure) {
    auto *meta_backend = InstallControllableMetaBackend();
    ASSERT_NE(nullptr, meta_backend);
    AddDummyLocationsForTrim(2048, "hot_01");
    cache_manager_->schedule_plan_executor_->Stop();

    EXPECT_EQ(EC_ERROR,
              cache_manager_->TrimCache(
                  request_context_.get(), "test_instance", proto::meta::TrimStrategy::TS_REMOVE_ALL_CACHE));
    EXPECT_EQ(0u, meta_backend->GetListKeysCallCount());
    EXPECT_EQ(1u, meta_backend->GetSyncAllCallCount());
}

TEST_F(CacheManagerTest, TestTrimCacheSkipsPersistentResiduesAfterPartialFailure) {
    auto *persistent = InstallControllableMetaBackend();
    ASSERT_NE(nullptr, persistent);
    const std::shared_ptr<MetaIndexer> indexer = cache_manager_->meta_indexer_manager_->GetMetaIndexer("test_instance");
    ASSERT_NE(nullptr, indexer);

    auto backend_config = std::make_shared<MetaStorageBackendConfig>();
    auto cache = std::make_unique<MetaLocalBackend>();
    ASSERT_EQ(EC_OK, cache->Init("test_instance", backend_config));
    ASSERT_EQ(EC_OK, cache->Open());

    auto &backend_manager = *indexer->backend_manager_;
    backend_manager.cache_backend_ = std::move(cache);
    backend_manager.memory_primary_ = true;
    backend_manager.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);
    AddDummyLocationsForTrim(1024, "missing_storage");

    EXPECT_EQ(EC_ERROR,
              cache_manager_->TrimCache(
                  request_context_.get(), "test_instance", proto::meta::TrimStrategy::TS_REMOVE_ALL_CACHE));
    EXPECT_EQ(0u, persistent->GetListKeysCallCount());
    EXPECT_EQ(1u, persistent->GetSyncAllCallCount());
}

TEST_F(CacheManagerTest, TestTrimCacheSyncsBeforeCleaningPersistentResidueWithEmptyLocal) {
    auto *persistent = InstallControllableMetaBackend();
    ASSERT_NE(nullptr, persistent);
    const std::shared_ptr<MetaIndexer> indexer = cache_manager_->meta_indexer_manager_->GetMetaIndexer("test_instance");
    ASSERT_NE(nullptr, indexer);

    auto backend_config = std::make_shared<MetaStorageBackendConfig>();
    auto cache = std::make_unique<MetaLocalBackend>();
    ASSERT_EQ(EC_OK, cache->Init("test_instance", backend_config));
    ASSERT_EQ(EC_OK, cache->Open());

    auto &backend_manager = *indexer->backend_manager_;
    backend_manager.cache_backend_ = std::move(cache);
    backend_manager.memory_primary_ = true;
    backend_manager.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);

    constexpr KeyType residue_key = 42;
    CacheLocationMapVector locations(1);
    auto residue_location = std::make_shared<CacheLocation>(
        DataStorageType::DATA_STORAGE_TYPE_DUMMY,
        1,
        std::vector<LocationSpec>{LocationSpec("tp0", "dummy://hot_01/trim_residue?size=1")});
    residue_location->set_id("residue");
    locations[0].emplace(residue_location->id(), std::move(residue_location));
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
              persistent->Put(request_context_.get(), {residue_key}, locations, PropertyMapVector(1)));

    EXPECT_EQ(EC_OK,
              cache_manager_->TrimCache(
                  request_context_.get(), "test_instance", proto::meta::TrimStrategy::TS_REMOVE_ALL_CACHE));
    EXPECT_EQ(1u, persistent->GetSyncAllCallCount());
    EXPECT_FALSE(persistent->ListedKeysBeforeSyncAll());

    std::vector<bool> exists;
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, persistent->Exists(request_context_.get(), {residue_key}, exists));
    EXPECT_EQ(std::vector<bool>{false}, exists);
}

TEST_F(CacheManagerTest, TestUnavailableStorage) {
    auto registry_manager = cache_manager_->registry_manager_;
    RequestContext context("TestUnavailableStorage");
    { // nfs_test_01
        std::string config_str =
            R"({"type":"file","global_unique_name":"nfs_test_01","storage_spec":{"root_path":"/tmp/nfs_test_01/","timeout":1000}})";
        StorageConfig config;
        ASSERT_TRUE(config.FromJsonString(config_str));
        ASSERT_EQ(EC_OK, registry_manager->AddStorage(&context, config));
    }
    { // nfs_test_02
        std::string config_str =
            R"({"type":"file","global_unique_name":"nfs_test_02","storage_spec":{"root_path":"/tmp/nfs_test_01/","timeout":1000}})";
        StorageConfig config;
        ASSERT_TRUE(config.FromJsonString(config_str));
        ASSERT_EQ(EC_OK, registry_manager->AddStorage(&context, config));
    }
    { // 3fs_test_01
        std::string config_str =
            R"({"type":"hf3fs","global_unique_name":"3fs_test_01","storage_spec":{"cluster_name":"test_cluster_name","mountpoint":"/3fs/test_mountpoint","root_dir":"test_root_dir","key_count_per_file":2}})";
        StorageConfig config;
        ASSERT_TRUE(config.FromJsonString(config_str));
        ASSERT_EQ(EC_OK, registry_manager->AddStorage(&context, config));
    }
    { // registry instance group
        InstanceGroup instance_group;
        std::string instance_group_str = R"(
{
    "name": "test_group2",
    "storage_candidates":
    [
        "nfs_test_01",
        "nfs_test_02",
        "3fs_test_01"
    ],
    "global_quota_group_name": "test_quota_group2",
    "max_instance_count": 100,
    "quota":
    {
        "capacity": 10737418240,
        "quota_config":
        [
            {
                "capacity": 10737418240,
                "storage_type": "file"
            }
        ]
    },
    "cache_config":
    {
        "reclaim_strategy":
        {
            "storage_unique_name": "",
            "reclaim_policy": 1,
            "trigger_strategy":
            {
                "used_size": 1073741824,
                "used_percentage": 0.8
            },
            "trigger_period_seconds": 60,
            "reclaim_step_size": 1073741824,
            "reclaim_step_percentage": 10,
            "delay_before_delete_ms": 1000
        },
        "cache_prefer_strategy": 2,
        "meta_indexer_config": {}
    },
    "user_data": "{\"description\": \"Test instance group\"}",
    "version": 1
}
)";
        instance_group.FromJsonString(instance_group_str);
        ASSERT_EQ(EC_OK, registry_manager->CreateInstanceGroup(request_context_.get(), instance_group));
    }
    auto expected = std::pair<ErrorCode, std::string>(
        EC_OK,
        "[{\"type\":\"hf3fs\",\"is_available\":true,\"global_unique_name\":\"3fs_test_01\",\"storage_spec\":{\"cluster_"
        "name\":\"test_cluster_name\",\"mountpoint\":\"/3fs/"
        "test_mountpoint\",\"root_dir\":\"test_root_dir\",\"key_count_per_file\":2}},{\"type\":\"file\",\"is_"
        "available\":true,\"global_unique_name\":\"nfs_test_01\",\"storage_spec\":{\"root_path\":\"/tmp/nfs_test_01/"
        "\",\"key_count_per_file\":1}},{\"type\":\"file\",\"is_available\":true,\"global_unique_name\":\"nfs_test_02\","
        "\"storage_spec\":{\"root_path\":\"/tmp/nfs_test_01/\",\"key_count_per_file\":1}}]");
    ASSERT_EQ(expected,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "test_group2",
                                               "test_group2_instance",
                                               64,
                                               createLocationSpecInfos(),
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_UNSPECIFIED));

    auto test_write_and_find_location = [this](int start,
                                               DataStorageType expect_type,
                                               const std::string &expect_sub_path) {
        for (int offset = 0; offset < 10; ++offset) {
            const int64_t i = static_cast<int64_t>(start) + offset;
            std::vector<int64_t> keys{i * 10 + 1, i * 10 + 2, i * 10 + 3, i * 10 + 4};
            auto [ec1, start_write_cache_info] = cache_manager_->StartWriteCache(
                request_context_.get(), "test_group2_instance", keys, {}, {}, 100000000);
            ASSERT_EQ(EC_OK, ec1);
            ASSERT_EQ(4, start_write_cache_info.locations().cache_locations_view().size());
            for (const auto &start_write_location : start_write_cache_info.locations().cache_locations_view()) {
                ASSERT_EQ(expect_type, start_write_location.type());
                ASSERT_TRUE(start_write_location.HasSpecs());
                ASSERT_THAT(start_write_location.SpecUriString(0), HasSubstr(expect_sub_path));
            }
            {
                BlockMask block_mask = static_cast<size_t>(0);
                auto [ec, cache_locations] = cache_manager_->GetCacheLocation(request_context_.get(),
                                                                              "test_group2_instance",
                                                                              CacheManager::QueryType::QT_PREFIX_MATCH,
                                                                              keys,
                                                                              {},
                                                                              block_mask,
                                                                              0,
                                                                              {});
                ASSERT_EQ(EC_OK, ec);
                const auto &cache_locations_view = cache_locations.cache_locations_view();
                ASSERT_EQ(0, cache_locations_view.size());
            }
            {
                BlockMask block_mask = static_cast<size_t>(4);
                auto ec = cache_manager_->FinishWriteCache(request_context_.get(),
                                                           "test_group2_instance",
                                                           start_write_cache_info.write_session_id(),
                                                           block_mask);
                ASSERT_EQ(EC_OK, ec);
            }
            {
                BlockMask block_mask = static_cast<size_t>(0);
                auto [ec, cache_locations] = cache_manager_->GetCacheLocation(request_context_.get(),
                                                                              "test_group2_instance",
                                                                              CacheManager::QueryType::QT_PREFIX_MATCH,
                                                                              keys,
                                                                              {},
                                                                              block_mask,
                                                                              0,
                                                                              {});
                ASSERT_EQ(EC_OK, ec);
                const auto &cache_locations_view = cache_locations.cache_locations_view();
                ASSERT_EQ(4, cache_locations_view.size());
            }
        }
    };

    auto test_match_location = [this](int start, size_t expect_location_size, const std::string &expect_sub_path = "") {
        for (int offset = 0; offset < 10; ++offset) {
            const int64_t i = static_cast<int64_t>(start) + offset;
            std::vector<int64_t> keys{i * 10 + 1, i * 10 + 2, i * 10 + 3, i * 10 + 4};
            BlockMask block_mask = static_cast<size_t>(0);
            auto [ec, cache_locations] = cache_manager_->GetCacheLocation(request_context_.get(),
                                                                          "test_group2_instance",
                                                                          CacheManager::QueryType::QT_PREFIX_MATCH,
                                                                          keys,
                                                                          {},
                                                                          block_mask,
                                                                          0,
                                                                          {});
            ASSERT_EQ(EC_OK, ec);
            const auto &cache_locations_view = cache_locations.cache_locations_view();
            ASSERT_EQ(expect_location_size, cache_locations_view.size());
            for (const auto &cache_location : cache_locations_view) {
                for (size_t j = 0; j < cache_location.SpecCount(); ++j) {
                    ASSERT_THAT(cache_location.SpecUriString(j), HasSubstr(expect_sub_path));
                }
            }
        }
    };

    // PREFER_3FS, use 3fs_test_01
    test_write_and_find_location(0, DataStorageType::DATA_STORAGE_TYPE_HF3FS, "3fs_test_01");
    test_match_location(0, 4, "3fs_test_01");
    // 3fs_test_01 unavailable
    ASSERT_EQ(EC_OK, registry_manager->DisableStorage(request_context_.get(), "3fs_test_01"));
    test_match_location(0, 0); // not match available location
    // use nfs_test_01
    test_write_and_find_location(0, DataStorageType::DATA_STORAGE_TYPE_NFS, "nfs_test_01");
    test_write_and_find_location(10, DataStorageType::DATA_STORAGE_TYPE_NFS, "nfs_test_01");
    test_match_location(0, 4, "nfs_test_01");
    test_match_location(10, 4, "nfs_test_01");
    // nfs_test_01 unavailable
    ASSERT_EQ(EC_OK, registry_manager->DisableStorage(request_context_.get(), "nfs_test_01"));
    test_match_location(0, 0);  // not match available location
    test_match_location(10, 0); // not match available location
    // use nfs_test_02
    test_write_and_find_location(0, DataStorageType::DATA_STORAGE_TYPE_NFS, "nfs_test_02");
    test_write_and_find_location(20, DataStorageType::DATA_STORAGE_TYPE_NFS, "nfs_test_02");
    test_match_location(0, 4, "nfs_test_02");
    test_match_location(10, 0); // not match available location
    test_match_location(20, 4, "nfs_test_02");
    // nfs_test_01 available again
    ASSERT_EQ(EC_OK, registry_manager->EnableStorage(request_context_.get(), "nfs_test_01"));
    test_match_location(10, 4, "nfs_test_01"); // match available location
}

TEST_F(CacheManagerTest, TestStartWriteCacheWithNoAvailableStorage) {
    auto expected = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    ASSERT_EQ(expected,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               "test_instance",
                                               64,
                                               createLocationSpecInfos(),
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_UNSPECIFIED));

    ASSERT_EQ(EC_OK, registry_manager_->DisableStorage(request_context_.get(), "nfs_01"));

    std::vector<int64_t> keys{1, 2, 3, 4};
    auto [ec, start_write_cache_info] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", keys, {}, {}, 100000000);
    EXPECT_EQ(EC_ERROR, ec);
    EXPECT_EQ(0, start_write_cache_info.locations().cache_locations_view().size());
}

TEST_F(CacheManagerTest, TestGetCacheLocationLen) {
    auto expected = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    ASSERT_EQ(expected,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               "test_instance",
                                               64,
                                               createLocationSpecInfos(),
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_UNSPECIFIED));

    std::vector<int64_t> keys{1, 2, 3, 4, 5, 6, 7};
    auto [ec1, start_write_cache_info] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", keys, {}, {}, 100000000);
    ASSERT_EQ(EC_OK, ec1);

    {
        BlockMask block_mask = static_cast<size_t>(5);
        auto ec = cache_manager_->FinishWriteCache(
            request_context_.get(), "test_instance", start_write_cache_info.write_session_id(), block_mask);
        ASSERT_EQ(EC_OK, ec);
    }

    // Test QT_PREFIX_MATCH
    {
        std::vector<int64_t> keys{1, 2, 8, 4, 5, 6};
        BlockMask block_mask = static_cast<size_t>(0);
        auto [ec, cache_location_len] = cache_manager_->GetCacheLocationLen(
            request_context_.get(), "test_instance", CacheManager::QueryType::QT_PREFIX_MATCH, keys, {}, 0);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(2, cache_location_len);
    }

    // Test QT_BATCH_GET
    {
        std::vector<int64_t> keys{1, 2, 8, 4, 5, 9, 6};
        BlockMask block_mask = static_cast<size_t>(0);
        auto [ec, cache_location_len] = cache_manager_->GetCacheLocationLen(
            request_context_.get(), "test_instance", CacheManager::QueryType::QT_BATCH_GET, keys, {}, 0);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(4, cache_location_len);
    }

    // Test QT_REVERSE_ROLL_SW_MATCH
    {
        std::vector<int64_t> keys{1, 2, 3, 8, 5, 9, 6};
        BlockMask block_mask = static_cast<size_t>(0);
        auto [ec, cache_location_len] = cache_manager_->GetCacheLocationLen(
            request_context_.get(), "test_instance", CacheManager::QueryType::QT_REVERSE_ROLL_SW_MATCH, keys, {}, 2);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(2, cache_location_len);
    }
}

TEST_F(CacheManagerTest, TestGetCheckLocDataExistFunc_NullRegistryManager) {
    auto saved = cache_manager_->registry_manager_;
    cache_manager_->registry_manager_ = nullptr;

    auto func = cache_manager_->GetCheckLocDataExistFunc("test_instance");

    CacheLocation loc;
    loc.set_status(CLS_SERVING);
    loc.set_type(DataStorageType::DATA_STORAGE_TYPE_NFS);
    loc.set_location_specs({LocationSpec("tp0", "file://mock_store/path")});
    ASSERT_EQ(func(loc), true);

    cache_manager_->registry_manager_ = saved;
}

TEST_F(CacheManagerTest, TestGetCheckLocDataExistFunc_NullDataStorageManager) {
    // when data_storage_manager() is null, the functor should return true
    auto saved = registry_manager_->data_storage_manager_;
    registry_manager_->data_storage_manager_ = nullptr;

    auto func = cache_manager_->GetCheckLocDataExistFunc("test_instance");

    CacheLocation loc;
    loc.set_status(CLS_SERVING);
    loc.set_type(DataStorageType::DATA_STORAGE_TYPE_NFS);
    loc.set_location_specs({LocationSpec("tp0", "file://mock_store/path")});
    ASSERT_EQ(func(loc), true);

    registry_manager_->data_storage_manager_ = saved;
}

TEST_F(CacheManagerTest, TestGetCheckLocDataExistFunc_EmptyLocationSpecs) {
    // no location specs -> no URIs to check -> returns true
    auto func = cache_manager_->GetCheckLocDataExistFunc("test_instance");

    CacheLocation loc;
    loc.set_status(CLS_SERVING);
    loc.set_type(DataStorageType::DATA_STORAGE_TYPE_NFS);
    ASSERT_EQ(func(loc), true);
}

TEST_F(CacheManagerTest, TestGetCheckLocDataExistFunc_InvalidUri) {
    // invalid URI string (no protocol) -> DataStorageUri::Valid() is
    // false -> no valid URIs collected -> returns true
    auto func = cache_manager_->GetCheckLocDataExistFunc("test_instance");

    CacheLocation loc;
    loc.set_status(CLS_SERVING);
    loc.set_type(DataStorageType::DATA_STORAGE_TYPE_NFS);
    loc.set_location_specs({LocationSpec("tp0", "no_protocol_here")});
    ASSERT_EQ(func(loc), true);
}

TEST_F(CacheManagerTest, ReadSelectionUsesCachedDrainingStateIncludingUnknownDeadline) {
    auto backend = std::make_shared<testing::NiceMock<MockDataStorageBackend>>(metrics_registry_);
    ON_CALL(*backend, Available()).WillByDefault(testing::Return(true));
    ON_CALL(*backend, GetType()).WillByDefault(testing::Return(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL));
    ON_CALL(*backend, HasDrainingNodes()).WillByDefault(testing::Return(true));
    registry_manager_->data_storage_manager_->storage_map_["pace_read_test"] = backend;
    auto policy = cache_manager_->genSelectLocationPolicy(request_context_.get(), "test_instance");
    ASSERT_TRUE(policy);
    // No data-plane or synchronous existence I/O is allowed for read preference.
    EXPECT_CALL(*backend, Exist(_)).Times(0);
    EXPECT_CALL(*backend, MightExist(_)).Times(0);
    EXPECT_CALL(*backend, GetDrainingDeadlineMs(_)).WillRepeatedly([](const auto &uris) {
        // 契约：逐个 URI 返回一个截止时间。批量查询后输入可能多于一个，
        // 固定返回单元素会被长度校验判为「判定不了」。
        std::vector<int64_t> deadlines;
        deadlines.reserve(uris.size());
        for (const auto &uri : uris) {
            deadlines.push_back(uri.find("old") != std::string_view::npos ? -1 : 0);
        }
        return deadlines;
    });
    for (auto type :
         {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD}) {
        const auto old = std::make_shared<CacheLocation>(
            "old", CLS_SERVING, type, 1, std::vector<LocationSpec>{LocationSpec("tp0", "pace://pace_read_test/old")});
        const auto normal = std::make_shared<CacheLocation>(
            "new", CLS_SERVING, type, 1, std::vector<LocationSpec>{LocationSpec("tp0", "pace://pace_read_test/new")});
        CacheLocationVector locations{old, normal};
        std::vector<std::string> pruned;
        for (int i = 0; i < 20; ++i) {
            EXPECT_EQ(normal, policy->SelectForMatch({locations.begin(), locations.end()}, nullptr, pruned));
            EXPECT_TRUE(pruned.empty());
        }
        EXPECT_TRUE(policy->IsDrainingForRead(*old));
        const auto unknown_host = std::make_shared<CacheLocation>(
            "unknown", CLS_SERVING, type, 1, std::vector<LocationSpec>{LocationSpec("tp0", "pace://unknown/old")});
        EXPECT_FALSE(policy->IsDrainingForRead(*unknown_host));
    }
    const auto nfs_location =
        std::make_shared<CacheLocation>("nfs",
                                        CLS_SERVING,
                                        DataStorageType::DATA_STORAGE_TYPE_NFS,
                                        1,
                                        std::vector<LocationSpec>{LocationSpec("tp0", "pace://pace_read_test/old")});
    EXPECT_FALSE(policy->IsDrainingForRead(*nfs_location));
    ON_CALL(*backend, HasDrainingNodes()).WillByDefault(testing::Return(false));
    const auto mempool_location =
        std::make_shared<CacheLocation>("mempool",
                                        CLS_SERVING,
                                        DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL,
                                        1,
                                        std::vector<LocationSpec>{LocationSpec("tp0", "pace://pace_read_test/old")});
    EXPECT_FALSE(policy->IsDrainingForRead(*mempool_location));
}

TEST_F(CacheManagerTest, ReadPreferenceResolvesEachStorageOncePerRequest) {
    auto backend = std::make_shared<testing::NiceMock<MockDataStorageBackend>>(metrics_registry_);
    ON_CALL(*backend, Available()).WillByDefault(testing::Return(true));
    ON_CALL(*backend, GetType()).WillByDefault(testing::Return(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL));
    ON_CALL(*backend, HasDrainingNodes()).WillByDefault(testing::Return(true));
    ON_CALL(*backend, GetDrainingDeadlineMs(_)).WillByDefault([](const auto &uris) {
        // 契约：逐个 URI 返回一个截止时间。批量查询后输入可能多于一个，
        // 固定返回单元素会被长度校验判为「判定不了」。
        std::vector<int64_t> deadlines;
        deadlines.reserve(uris.size());
        for (const auto &uri : uris) {
            deadlines.push_back(uri.find("old") != std::string_view::npos ? -1 : 0);
        }
        return deadlines;
    });
    registry_manager_->data_storage_manager_->storage_map_["pace_memo_test"] = backend;

    const auto old =
        std::make_shared<CacheLocation>("old",
                                        CLS_SERVING,
                                        DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL,
                                        1,
                                        std::vector<LocationSpec>{LocationSpec("tp0", "pace://pace_memo_test/old"),
                                                                  LocationSpec("tp1", "pace://pace_memo_test/old1")});
    const auto normal =
        std::make_shared<CacheLocation>("new",
                                        CLS_SERVING,
                                        DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL,
                                        1,
                                        std::vector<LocationSpec>{LocationSpec("tp0", "pace://pace_memo_test/new")});
    CacheLocationVector locations{old, normal};

    auto policy = cache_manager_->genSelectLocationPolicy(request_context_.get(), "test_instance");
    ASSERT_TRUE(policy);
    std::vector<std::string> pruned;
    for (int i = 0; i < 20; ++i) {
        EXPECT_EQ(normal, policy->SelectForMatch({locations.begin(), locations.end()}, nullptr, pruned));
    }
    ASSERT_TRUE(policy->IsDrainingForRead(*old));

    // The backend was resolved on first use and memoized for this request. Unregistering it must
    // not change the verdict: a per-spec re-lookup would now find nothing and drop the preference.
    registry_manager_->data_storage_manager_->storage_map_.erase("pace_memo_test");
    EXPECT_TRUE(policy->IsDrainingForRead(*old));
    EXPECT_EQ(normal, policy->SelectForMatch({locations.begin(), locations.end()}, nullptr, pruned));

    // The memo is per request, not process-wide: a fresh policy re-resolves and sees no backend.
    auto fresh = cache_manager_->genSelectLocationPolicy(request_context_.get(), "test_instance");
    ASSERT_TRUE(fresh);
    EXPECT_FALSE(fresh->IsDrainingForRead(*old));
}

namespace {
// 支持 specs 批量接口的后端：按 spec 下标给出判定（0 号排空、其余正常），
// 用于验证读偏好走快路径且不再逐 spec 发 URI 查询。
class SpecsCapableDrainingBackend : public MockDataStorageBackend {
public:
    using MockDataStorageBackend::MockDataStorageBackend;
    bool SupportsGetDrainingDeadlineMsSpecs() const noexcept override { return true; }
    std::vector<int64_t> GetDrainingDeadlineMsSpecs(const std::vector<const LocationSpecStorage *> &storages) override {
        ++specs_calls;
        last_input_count = storages.size();
        std::vector<int64_t> deadlines;
        std::string scratch;
        for (const LocationSpecStorage *storage : storages) {
            const std::size_t count = storage != nullptr ? storage->SpecCount() : 0;
            for (std::size_t i = 0; i < count; ++i) {
                // 按 URI 判定，才能只让指定 location 的指定 spec 排空。
                const std::string_view uri = storage->SpecUriView(i, scratch);
                deadlines.push_back(uri.size() >= 2 && uri.substr(uri.size() - 2) == "/a" ? -1 : 0);
            }
        }
        return deadlines;
    }
    int specs_calls = 0;
    std::size_t last_input_count = 0;
};
} // namespace

TEST_F(CacheManagerTest, ReadPreferenceUsesSpecsBatchWithoutPerSpecUriQueries) {
    auto backend = std::make_shared<testing::NiceMock<SpecsCapableDrainingBackend>>(metrics_registry_);
    ON_CALL(*backend, Available()).WillByDefault(testing::Return(true));
    ON_CALL(*backend, GetType()).WillByDefault(testing::Return(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL));
    ON_CALL(*backend, HasDrainingNodes()).WillByDefault(testing::Return(true));
    // 快路径命中时不应再走 URI 查询。
    EXPECT_CALL(*backend, GetDrainingDeadlineMs(_)).Times(0);
    registry_manager_->data_storage_manager_->storage_map_["pace_specs_test"] = backend;

    // 两个 spec：0 号落在排空节点，1 号正常。
    const auto mixed =
        std::make_shared<CacheLocation>("mixed",
                                        CLS_SERVING,
                                        DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL,
                                        2,
                                        std::vector<LocationSpec>{LocationSpec("tp0", "pace://pace_specs_test/a"),
                                                                  LocationSpec("tp1", "pace://pace_specs_test/b")});
    const auto normal =
        std::make_shared<CacheLocation>("normal",
                                        CLS_SERVING,
                                        DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL,
                                        2,
                                        std::vector<LocationSpec>{LocationSpec("tp0", "pace://pace_specs_test/c"),
                                                                  LocationSpec("tp1", "pace://pace_specs_test/d")});

    auto policy = cache_manager_->genSelectLocationPolicy(request_context_.get(), "test_instance");
    ASSERT_TRUE(policy);

    // 一次调用拿回全部 spec 的标记：混合 location 判为排空，且逐 spec 标记正确。
    std::vector<bool> flags;
    EXPECT_TRUE(policy->DrainingSpecFlags(*mixed, flags));
    ASSERT_EQ(2u, flags.size());
    EXPECT_TRUE(flags[0]);
    EXPECT_FALSE(flags[1]);
    EXPECT_TRUE(policy->IsDrainingForRead(*mixed));

    // 判定已缓存：重复访问同一 location 不再产生任何后端调用。
    const int before = backend->specs_calls;
    EXPECT_TRUE(policy->IsDrainingForRead(*mixed));
    EXPECT_EQ(before, backend->specs_calls);

    // 选点仍偏好正常副本；排空副本不被清理。
    CacheLocationVector locations{mixed, normal};
    std::vector<std::string> pruned;
    EXPECT_EQ(normal, policy->SelectForMatch({locations.begin(), locations.end()}, nullptr, pruned));
    EXPECT_TRUE(pruned.empty());
}

TEST_F(CacheManagerTest, ReadPreferenceSkipsClassificationWithoutDrainingBackends) {
    auto backend = std::make_shared<testing::NiceMock<SpecsCapableDrainingBackend>>(metrics_registry_);
    ON_CALL(*backend, Available()).WillByDefault(testing::Return(true));
    ON_CALL(*backend, GetType()).WillByDefault(testing::Return(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL));
    EXPECT_CALL(*backend, HasDrainingNodes()).WillOnce(testing::Return(false));
    EXPECT_CALL(*backend, GetDrainingDeadlineMs(_)).Times(0);
    registry_manager_->data_storage_manager_->storage_map_["ready_storage"] = backend;

    auto policy = cache_manager_->genSelectLocationPolicy(request_context_.get(), "test_instance");
    ASSERT_TRUE(policy);
    EXPECT_FALSE(policy->WantsDrainingPreclassify());
    const auto location = std::make_shared<CacheLocation>(
        "ready",
        CLS_SERVING,
        DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL,
        2,
        std::vector<LocationSpec>{{"tp0", "pace://ready_storage/a"}, {"tp1", "pace://ready_storage/b"}});
    policy->PreclassifyDraining({location.get()});
    EXPECT_FALSE(policy->IsDrainingForRead(*location));
    EXPECT_TRUE(policy->draining_cache_.empty());
    EXPECT_EQ(0, backend->specs_calls);

    auto write_policy = cache_manager_->genSelectLocationPolicy(
        request_context_.get(), "test_instance", /*allow_unavailable_storages=*/false, /*for_read=*/false);
    ASSERT_TRUE(write_policy);
    EXPECT_FALSE(write_policy->WantsDrainingPreclassify());
}

TEST_F(CacheManagerTest, ReadPreferenceBatchesSpecsPerStorage) {
    auto backend = std::make_shared<testing::NiceMock<SpecsCapableDrainingBackend>>(metrics_registry_);
    ON_CALL(*backend, Available()).WillByDefault(testing::Return(true));
    ON_CALL(*backend, GetType()).WillByDefault(testing::Return(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL));
    ON_CALL(*backend, HasDrainingNodes()).WillByDefault(testing::Return(true));
    EXPECT_CALL(*backend, GetDrainingDeadlineMs(_)).Times(0);
    registry_manager_->data_storage_manager_->storage_map_["pace_batch_test"] = backend;

    // 同一 storage 上的 6 个候选，模拟一次多 key 请求展平后的候选全集。
    std::vector<CacheLocationConstPtr> owned;
    std::vector<const CacheLocation *> candidates;
    for (int i = 0; i < 6; ++i) {
        const std::string suffix = i % 2 == 0 ? "/a" : "/c";
        auto location = std::make_shared<CacheLocation>(
            "loc_" + std::to_string(i),
            CLS_SERVING,
            DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL,
            2,
            std::vector<LocationSpec>{LocationSpec("tp0", "pace://pace_batch_test" + suffix),
                                      LocationSpec("tp1", "pace://pace_batch_test/b")});
        candidates.push_back(location.get());
        owned.push_back(std::move(location));
    }

    auto policy = cache_manager_->genSelectLocationPolicy(request_context_.get(), "test_instance");
    ASSERT_TRUE(policy);
    ASSERT_TRUE(policy->WantsDrainingPreclassify());

    // 整组一次 specs 调用，而不是每 location 一次。
    policy->PreclassifyDraining(candidates);
    EXPECT_EQ(1, backend->specs_calls);
    EXPECT_EQ(6u, backend->last_input_count);

    // 之后所有访问都只读缓存：不再产生任何后端调用。
    for (int i = 0; i < 6; ++i) {
        std::vector<bool> flags;
        const bool any = policy->DrainingSpecFlags(*candidates[i], flags);
        ASSERT_EQ(2u, flags.size());
        EXPECT_EQ(i % 2 == 0, any);
        EXPECT_EQ(i % 2 == 0, flags[0]);
        EXPECT_FALSE(flags[1]);
        EXPECT_EQ(i % 2 == 0, policy->IsDrainingForRead(*candidates[i]));
    }
    EXPECT_EQ(1, backend->specs_calls);

    // 未预分类的入口退回单元素批量调用，语义一致。
    const auto late =
        std::make_shared<CacheLocation>("late",
                                        CLS_SERVING,
                                        DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL,
                                        1,
                                        std::vector<LocationSpec>{LocationSpec("tp0", "pace://pace_batch_test/a")});
    EXPECT_TRUE(policy->IsDrainingForRead(*late));
    EXPECT_EQ(2, backend->specs_calls);
    EXPECT_EQ(1u, backend->last_input_count);
}

TEST_F(CacheManagerTest, TestGetCheckLocDataExistFunc_AllExist) {
    // inject a mock backend where MightExist returns all true;
    // the functor should return true
    auto metrics_registry = cache_manager_->metrics_registry_;
    auto mock_backend = std::make_shared<MockDataStorageBackend>(metrics_registry);
    EXPECT_CALL(*mock_backend, MightExist(_)).WillOnce([](const std::vector<std::string_view> &uris) {
        return std::vector<bool>(uris.size(), true);
    });

    auto dsm = registry_manager_->data_storage_manager_;
    dsm->storage_map_["mock_store"] = mock_backend;

    auto func = cache_manager_->GetCheckLocDataExistFunc("test_instance");

    CacheLocation loc;
    loc.set_status(CLS_SERVING);
    loc.set_type(DataStorageType::DATA_STORAGE_TYPE_NFS);
    loc.set_location_specs(
        {LocationSpec("tp0", "file://mock_store/path_a"), LocationSpec("tp1", "file://mock_store/path_b")});
    ASSERT_EQ(func(loc), true);

    dsm->storage_map_.erase("mock_store");
}

TEST_F(CacheManagerTest, TestGetCheckLocDataExistFunc_NoneExist) {
    // inject a mock backend where MightExist returns all false;
    // the functor should return false
    auto metrics_registry = cache_manager_->metrics_registry_;
    auto mock_backend = std::make_shared<MockDataStorageBackend>(metrics_registry);
    EXPECT_CALL(*mock_backend, MightExist(_)).WillOnce([](const std::vector<std::string_view> &uris) {
        return std::vector<bool>(uris.size(), false);
    });

    auto dsm = registry_manager_->data_storage_manager_;
    dsm->storage_map_["mock_store"] = mock_backend;

    auto func = cache_manager_->GetCheckLocDataExistFunc("test_instance");

    CacheLocation loc;
    loc.set_status(CLS_SERVING);
    loc.set_type(DataStorageType::DATA_STORAGE_TYPE_NFS);
    loc.set_location_specs(
        {LocationSpec("tp0", "file://mock_store/path_a"), LocationSpec("tp1", "file://mock_store/path_b")});
    ASSERT_EQ(func(loc), false);

    dsm->storage_map_.erase("mock_store");
}

TEST_F(CacheManagerTest, TestGetCheckLocDataExistFunc_PartialExist) {
    // inject a mock backend where MightExist returns mixed results;
    // std::all_of requires all true, so the functor should return false
    auto metrics_registry = cache_manager_->metrics_registry_;
    auto mock_backend = std::make_shared<MockDataStorageBackend>(metrics_registry);
    EXPECT_CALL(*mock_backend, MightExist(_)).WillOnce([](const std::vector<std::string_view> &uris) {
        std::vector<bool> result(uris.size(), true);
        // mark the last URI as non-existent
        result.back() = false;
        return result;
    });

    auto dsm = registry_manager_->data_storage_manager_;
    dsm->storage_map_["mock_store"] = mock_backend;

    auto func = cache_manager_->GetCheckLocDataExistFunc("test_instance");

    CacheLocation loc;
    loc.set_status(CLS_SERVING);
    loc.set_type(DataStorageType::DATA_STORAGE_TYPE_NFS);
    loc.set_location_specs(
        {LocationSpec("tp0", "file://mock_store/path_a"), LocationSpec("tp1", "file://mock_store/path_b")});
    ASSERT_EQ(func(loc), false);

    dsm->storage_map_.erase("mock_store");
}

TEST_F(CacheManagerTest, TestGetCheckLocDataExistFunc_VerifiesUriPassthrough) {
    auto mock_backend = std::make_shared<MockDataStorageBackend>(cache_manager_->metrics_registry_);
    EXPECT_CALL(*mock_backend, MightExist(_)).WillOnce([](const std::vector<std::string_view> &uris) {
        EXPECT_THAT(uris, testing::ElementsAre("file://user@mock_store:0/path_a?b=2&a=1", "file://other/path_b"));
        return std::vector<bool>{true, true};
    });

    const std::shared_ptr<DataStorageManager> dsm = registry_manager_->data_storage_manager_;
    dsm->storage_map_["mock_store"] = mock_backend;

    const CheckLocDataExistFunc func = cache_manager_->GetCheckLocDataExistFunc("test_instance");

    CacheLocation loc;
    loc.set_status(CLS_SERVING);
    loc.set_type(DataStorageType::DATA_STORAGE_TYPE_NFS);
    loc.set_location_specs({LocationSpec("tp0", "no_protocol"),
                            LocationSpec("tp1", "file://user@mock_store:0/path_a?b=2&a=1"),
                            LocationSpec("tp2", "file://other/path_b")});
    ASSERT_EQ(func(loc), true);

    CacheLocation same_store;
    same_store.set_location_specs({LocationSpec("tp0", "file://user@mock_store:0/path_c")});
    CacheLocation malformed;
    malformed.set_location_specs({LocationSpec("tp0", "file://user@mock_store:0bad/path")});
    CacheLocation second_store;
    second_store.set_location_specs({LocationSpec("tp0", "file://user@mock_store2:0/path_d"),
                                     LocationSpec("tp1", "file://user@mock_store2:0/path_e")});

    auto second_backend = std::make_shared<MockDataStorageBackend>(cache_manager_->metrics_registry_);
    dsm->storage_map_["mock_store2"] = second_backend;
    EXPECT_CALL(*mock_backend,
                MightExist(testing::ElementsAre("file://user@mock_store:0/path_a?b=2&a=1",
                                                "file://other/path_b",
                                                "file://user@mock_store:0/path_c")))
        .WillOnce(testing::Return(std::vector<bool>{true, false, true}));
    EXPECT_CALL(
        *second_backend,
        MightExist(testing::ElementsAre("file://user@mock_store2:0/path_d", "file://user@mock_store2:0/path_e")))
        .WillOnce(testing::Return(std::vector<bool>{true, true}));
    const MetaSearcher::StorageLocationExistResult result =
        cache_manager_->GetCheckStorageLocationsExistFunc()({&loc, &same_store, &malformed, &second_store});
    EXPECT_THAT(result.missing, testing::UnorderedElementsAre(&loc));
    EXPECT_TRUE(result.unknown.empty());

    // Empty input returns empty result without probing backends.
    const MetaSearcher::StorageLocationExistResult empty_result =
        cache_manager_->GetCheckStorageLocationsExistFunc()({});
    EXPECT_TRUE(empty_result.missing.empty());
    EXPECT_TRUE(empty_result.unknown.empty());

    // Interleaved hosts (primary -> extra -> primary) merge into their respective host batches,
    // and a shape mismatch on one host marks only that host's locations unknown.
    EXPECT_CALL(*mock_backend,
                MightExist(testing::ElementsAre("file://user@mock_store:0/path_a?b=2&a=1",
                                                "file://other/path_b",
                                                "file://user@mock_store:0/path_c")))
        .WillOnce(testing::Return(std::vector<bool>{true, true, false}));
    EXPECT_CALL(
        *second_backend,
        MightExist(testing::ElementsAre("file://user@mock_store2:0/path_d", "file://user@mock_store2:0/path_e")))
        .WillOnce(testing::Return(std::vector<bool>{true}));
    const MetaSearcher::StorageLocationExistResult interleaved =
        cache_manager_->GetCheckStorageLocationsExistFunc()({&loc, &second_store, &same_store});
    EXPECT_THAT(interleaved.missing, testing::UnorderedElementsAre(&same_store));
    EXPECT_THAT(interleaved.unknown, testing::UnorderedElementsAre(&second_store));

    EXPECT_EQ(1u, dsm->storage_map_.erase("mock_store"));
    EXPECT_EQ(1u, dsm->storage_map_.erase("mock_store2"));
}

TEST_F(CacheManagerTest, TestMightExistSpecsProbesOncePerLocation) {
    class SpecBackend final : public MockDataStorageBackend {
    public:
        using MockDataStorageBackend::MockDataStorageBackend;
        bool SupportsMightExistSpecs() const noexcept override { return true; }
        MOCK_METHOD(std::vector<bool>, MightExistSpecs, (const std::vector<const LocationSpecStorage *> &), (override));
    };
    class HostStorage final : public LocationSpecStorage {
    public:
        size_t SpecCount() const noexcept override { return 2; }
        uint32_t SpecNameId(size_t index) const noexcept override { return static_cast<uint32_t>(index + 1); }
        void AppendSpecUri(size_t, std::string &) const override { ADD_FAILURE(); }
        bool TryGetSpecHostName(size_t, std::string_view &host) const noexcept override {
            host = "spec_store";
            return true;
        }
        size_t EstimateMemUsage() const noexcept override { return sizeof(*this); }
    };
    auto backend = std::make_shared<SpecBackend>(metrics_registry_);
    const std::shared_ptr<DataStorageManager> dsm = registry_manager_->data_storage_manager_;
    dsm->storage_map_["spec_store"] = backend;
    CacheLocation first;
    first.set_type(DataStorageType::DATA_STORAGE_TYPE_NFS);
    first.set_spec_storage(std::make_shared<HostStorage>());
    CacheLocation second(DataStorageType::DATA_STORAGE_TYPE_NFS, 1, {{"tp0", "file://spec_store/b"}});
    EXPECT_CALL(*backend, MightExist(_)).Times(0);
    EXPECT_CALL(*backend, MightExistSpecs(testing::ElementsAre(first.spec_storage(), second.spec_storage())))
        .WillOnce(testing::Return(std::vector<bool>{true, false}))
        .WillOnce(testing::Return(std::vector<bool>{false}));
    EXPECT_CALL(*backend, MightExistSpecs(testing::ElementsAre(first.spec_storage())))
        .WillOnce(testing::Return(std::vector<bool>{true}))
        .WillOnce(testing::Return(std::vector<bool>{false}));

    const MetaSearcher::CheckStorageLocationsExistFunc batch = cache_manager_->GetCheckStorageLocationsExistFunc();
    const MetaSearcher::StorageLocationExistResult result = batch({&first, &second});
    EXPECT_THAT(result.missing, testing::UnorderedElementsAre(&second));
    EXPECT_TRUE(result.unknown.empty());
    const CheckLocDataExistFunc single = cache_manager_->GetCheckLocDataExistFunc("test_instance");
    EXPECT_TRUE(single(first));
    EXPECT_FALSE(single(first));
    const MetaSearcher::StorageLocationExistResult mismatch = batch({&first, &second});
    EXPECT_TRUE(mismatch.missing.empty());
    EXPECT_THAT(mismatch.unknown, testing::UnorderedElementsAre(&first, &second));
    EXPECT_EQ(1u, dsm->storage_map_.erase("spec_store"));
}

TEST_F(CacheManagerTest, TestGetCheckLocDataExistFunc_UnregisteredBackend) {
    // A missing backend returns no per-URI result and must fail closed.
    auto func = cache_manager_->GetCheckLocDataExistFunc("test_instance");

    CacheLocation loc;
    loc.set_status(CLS_SERVING);
    loc.set_type(DataStorageType::DATA_STORAGE_TYPE_NFS);
    loc.set_location_specs({LocationSpec("tp0", "file://nonexistent_backend/path")});
    EXPECT_FALSE(func(loc));
}

TEST_F(CacheManagerTest, TestGetCheckLocDataExistFunc_ShortBackendResultFailsClosed) {
    auto mock_backend = std::make_shared<MockDataStorageBackend>(cache_manager_->metrics_registry_);
    EXPECT_CALL(*mock_backend, MightExist(_)).WillOnce([](const std::vector<std::string_view> &) {
        return std::vector<bool>{true};
    });
    auto dsm = registry_manager_->data_storage_manager_;
    dsm->storage_map_["short_result_store"] = mock_backend;

    const auto func = cache_manager_->GetCheckLocDataExistFunc("test_instance");
    CacheLocation loc;
    loc.set_status(CLS_SERVING);
    loc.set_type(DataStorageType::DATA_STORAGE_TYPE_NFS);
    loc.set_location_specs({LocationSpec("tp0", "file://short_result_store/path_a"),
                            LocationSpec("tp1", "file://short_result_store/path_b")});
    EXPECT_FALSE(func(loc));

    dsm->storage_map_.erase("short_result_store");
}

TEST(ReportEventContractTest, SnapshotAndResponseFieldNumbersMatchContract) {
    EXPECT_EQ(2, proto::meta::BlockSnapshotItem::descriptor()->FindFieldByName("medium")->number());
    EXPECT_EQ(3, proto::meta::BlockSnapshotItem::descriptor()->FindFieldByName("specs")->number());
    EXPECT_EQ(1, proto::meta::BlockSnapshotEventParams::descriptor()->FindFieldByName("medium")->number());
    EXPECT_EQ(2, proto::meta::BlockSnapshotEventParams::descriptor()->FindFieldByName("blocks")->number());
    EXPECT_EQ(3,
              proto::meta::ReportEventResponse::descriptor()->FindFieldByName("committed_snapshot_version")->number());
    EXPECT_EQ(4, proto::meta::ReportEventResponse::descriptor()->FindFieldByName("retry_after_ms")->number());
    EXPECT_EQ(5, proto::meta::ReportEventResponse::descriptor()->FindFieldByName("snapshot_required")->number());
    EXPECT_EQ(6, proto::meta::ReportEventResponse::descriptor()->FindFieldByName("extra_info")->number());
}

TEST_F(CacheManagerTest, TestLegacyEventCleanupCallbackIsSafeAfterCacheManagerDestruction) {
    auto backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, backend);
    proto::meta::ReportEventRequest request;
    request.set_instance_id("test_instance");
    request.set_host_ip_port("10.0.0.1:9000");
    request.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);
    auto *event = request.add_events();
    event->set_event_type(proto::meta::EVENT_NODE_REGISTER);
    event->mutable_node_register()->add_mediums("mem");
    proto::meta::ReportEventResponse response;
    ASSERT_EQ(EC_OK, cache_manager_->ReportEvent(request_context_.get(), &request, &response));

    EventReportBackend::CleanupCallback copied_callback;
    {
        std::lock_guard<std::mutex> lock(backend->cleanup_cb_mutex_);
        copied_callback = backend->cleanup_callback_;
    }
    ASSERT_TRUE(copied_callback);

    // EventReportBackend invokes a copied callback outside its callback lock.
    // Model that exact shutdown race: CacheManager clears and destroys GC,
    // then the already-copied callback returns without touching either object.
    cache_manager_.reset();
    EXPECT_NO_THROW(copied_callback("test_instance", "10.0.0.1:9000", 1));
    backend->Close();
}

TEST_F(CacheManagerTest, TestGetCheckLocDataExistFunc_MissingEventReportBackendFailsClosed) {
    auto func = cache_manager_->GetCheckLocDataExistFunc("test_instance");

    CacheLocation loc;
    loc.set_id("kvs#event_report_l1p5#mem#192.168.1.100:8080");
    loc.set_status(CLS_SERVING);
    loc.set_type(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5);
    loc.set_location_specs({LocationSpec("tp0", "event_report://cache-node/mem?s_v=01234567")});

    EXPECT_FALSE(func(loc));
}

TEST_F(CacheManagerTest, TestReportEventDeltaAlreadyAdmittedThenSnapshotWins) {
    const std::string host = "192.168.10.1:8080";
    const int64_t key = 9400;
    auto event_backend = InstallEventReportBackend();
    auto *meta_backend = InstallControllableMetaBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_NE(nullptr, meta_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

    auto [baseline_ec, baseline_response] =
        CallReportEvent(MakeSnapshotRequest(host, {{key, "baseline"}}), "ordering_baseline");
    ASSERT_EQ(EC_OK, baseline_ec);
    const std::string baseline_token = baseline_response.committed_snapshot_version();
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(baseline_token));

    meta_backend->BlockNextUpsert();
    auto delta_future = std::async(std::launch::async, [this, host, key] {
        return CallReportEvent(MakeAddRequest(host, key, "delta_before_snapshot"), "ordering_delta_first");
    });
    const bool delta_entered = meta_backend->WaitUntilUpsertEntered(std::chrono::seconds(1));
    if (!delta_entered) {
        meta_backend->ReleaseUpsert();
    }
    ASSERT_TRUE(delta_entered);

    auto snapshot_future = std::async(std::launch::async, [this, host, key] {
        return CallReportEvent(MakeSnapshotRequest(host, {{key, "snapshot_after_delta"}}), "ordering_snapshot_second");
    });
    EXPECT_EQ(std::future_status::timeout, snapshot_future.wait_for(std::chrono::milliseconds(30)));
    EXPECT_EQ(baseline_token, event_backend->GetSnapshotVersion({"test_instance", host}));

    meta_backend->ReleaseUpsert();
    ASSERT_EQ(std::future_status::ready, delta_future.wait_for(std::chrono::seconds(2)));
    const auto [delta_ec, delta_response] = delta_future.get();
    ASSERT_EQ(EC_OK, delta_ec);
    EXPECT_EQ(baseline_token, delta_response.committed_snapshot_version());

    ASSERT_EQ(std::future_status::ready, snapshot_future.wait_for(std::chrono::seconds(2)));
    const auto [snapshot_ec, snapshot_response] = snapshot_future.get();
    ASSERT_EQ(EC_OK, snapshot_ec);
    const std::string snapshot_token = snapshot_response.committed_snapshot_version();
    EXPECT_NE(baseline_token, snapshot_token);

    const auto uris = QueryEventReportUris({key});
    ASSERT_EQ(1u, uris.size());
    EXPECT_NE(std::string::npos, uris[0].find("source=snapshot_after_delta"));
    EXPECT_NE(std::string::npos, uris[0].find("s_v=" + snapshot_token));
}

TEST_F(CacheManagerTest, TestReportEventSnapshotGateThenDeltaInheritsNewTokenAndWins) {
    const std::string host = "192.168.10.2:8080";
    const int64_t key = 9410;
    auto event_backend = InstallEventReportBackend();
    auto *meta_backend = InstallControllableMetaBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_NE(nullptr, meta_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

    auto [baseline_ec, baseline_response] =
        CallReportEvent(MakeSnapshotRequest(host, {{key, "baseline"}}), "gate_baseline");
    ASSERT_EQ(EC_OK, baseline_ec);
    const std::string baseline_token = baseline_response.committed_snapshot_version();

    meta_backend->BlockNextUpsert();
    auto snapshot_future = std::async(std::launch::async, [this, host, key] {
        return CallReportEvent(MakeSnapshotRequest(host, {{key, "snapshot_in_flight"}}), "gate_snapshot_first");
    });
    const bool snapshot_entered = meta_backend->WaitUntilUpsertEntered(std::chrono::seconds(1));
    if (!snapshot_entered) {
        meta_backend->ReleaseUpsert();
    }
    ASSERT_TRUE(snapshot_entered);
    EXPECT_EQ(baseline_token, event_backend->GetSnapshotVersion({"test_instance", host}));

    auto delta_future = std::async(std::launch::async, [this, host, key] {
        return CallReportEvent(MakeAddRequest(host, key, "delta_after_snapshot_gate"), "gate_delta_second");
    });
    EXPECT_EQ(std::future_status::timeout, delta_future.wait_for(std::chrono::milliseconds(30)));

    meta_backend->ReleaseUpsert();
    ASSERT_EQ(std::future_status::ready, snapshot_future.wait_for(std::chrono::seconds(2)));
    const auto [snapshot_ec, snapshot_response] = snapshot_future.get();
    ASSERT_EQ(EC_OK, snapshot_ec);
    const std::string new_token = snapshot_response.committed_snapshot_version();
    EXPECT_NE(baseline_token, new_token);

    ASSERT_EQ(std::future_status::ready, delta_future.wait_for(std::chrono::seconds(2)));
    const auto [delta_ec, delta_response] = delta_future.get();
    ASSERT_EQ(EC_OK, delta_ec);
    EXPECT_EQ(new_token, delta_response.committed_snapshot_version());

    const auto uris = QueryEventReportUris({key});
    ASSERT_EQ(1u, uris.size());
    EXPECT_NE(std::string::npos, uris[0].find("source=delta_after_snapshot_gate"));
    EXPECT_NE(std::string::npos, uris[0].find("s_v=" + new_token));
}

TEST_F(CacheManagerTest, TestReportEventDeltaGateTimeoutReturnsSnapshotInProgressAndCanRetry) {
    const std::string host = "192.168.10.48:8080";
    const int64_t snapshot_key = 94'480;
    const int64_t delta_key = 94'481;
    auto event_backend = InstallEventReportBackend();
    auto *meta_backend = InstallControllableMetaBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_NE(nullptr, meta_backend);
    event_backend->SetSnapshotDeltaDrainTimeoutMsForTest(20);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

    std::string baseline_token;
    ASSERT_EQ(EC_OK, event_backend->BeginDeltaMutation({"test_instance", host}, baseline_token));
    event_backend->EndDeltaMutation({"test_instance", host});
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(baseline_token));

    meta_backend->BlockNextUpsert();
    auto snapshot_future = std::async(std::launch::async, [this, host, snapshot_key] {
        return CallReportEvent(MakeSnapshotRequest(host, {{snapshot_key, "snapshot_in_flight"}}),
                               "delta_timeout_snapshot");
    });
    const bool snapshot_entered = meta_backend->WaitUntilUpsertEntered(std::chrono::seconds(1));
    if (!snapshot_entered) {
        meta_backend->ReleaseUpsert();
    }
    ASSERT_TRUE(snapshot_entered);

    const auto [delta_ec, timed_out_delta] =
        CallReportEvent(MakeAddRequest(host, delta_key, "timed_out_delta"), "delta_timeout_request");
    EXPECT_EQ(EC_PARTIAL_OK, delta_ec);
    EXPECT_EQ(proto::meta::SNAPSHOT_IN_PROGRESS, timed_out_delta.header().status().code());
    ASSERT_EQ(1, timed_out_delta.item_results_size());
    EXPECT_EQ(proto::meta::SNAPSHOT_IN_PROGRESS, timed_out_delta.item_results(0));
    EXPECT_EQ(0u, timed_out_delta.retry_after_ms());
    EXPECT_EQ(baseline_token, timed_out_delta.committed_snapshot_version());

    meta_backend->ReleaseUpsert();
    ASSERT_EQ(std::future_status::ready, snapshot_future.wait_for(std::chrono::seconds(2)));
    const auto [snapshot_ec, snapshot_response] = snapshot_future.get();
    ASSERT_EQ(EC_OK, snapshot_ec);
    const std::string snapshot_token = snapshot_response.committed_snapshot_version();
    EXPECT_NE(baseline_token, snapshot_token);
    EXPECT_TRUE(QueryEventReportUris({delta_key}).empty());

    const auto [retry_ec, retried_delta] =
        CallReportEvent(MakeAddRequest(host, delta_key, "retried_delta"), "delta_timeout_retry");
    ASSERT_EQ(EC_OK, retry_ec);
    EXPECT_EQ(snapshot_token, retried_delta.committed_snapshot_version());
    const auto uris = QueryEventReportUris({delta_key});
    ASSERT_EQ(1u, uris.size());
    EXPECT_NE(std::string::npos, uris.front().find("source=retried_delta"));
    EXPECT_NE(std::string::npos, uris.front().find("s_v=" + snapshot_token));
}

TEST_F(CacheManagerTest, TestHostDownCancelsSnapshotAlreadyWritingMetadata) {
    const std::string host = "192.168.10.43:8080";
    const int64_t key = 94'420;
    auto event_backend = InstallEventReportBackend();
    auto *meta_backend = InstallControllableMetaBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_NE(nullptr, meta_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));
    const auto [baseline_ec, baseline] =
        CallReportEvent(MakeSnapshotRequest(host, {{key, "baseline"}}), "host_down_snapshot_baseline");
    ASSERT_EQ(EC_OK, baseline_ec);
    const std::string baseline_token = baseline.committed_snapshot_version();
    ASSERT_EQ(1u, QueryEventReportUris({key}).size());

    meta_backend->BlockNextLocationRead();
    auto snapshot_future = std::async(std::launch::async, [this, host, key] {
        return CallReportEvent(MakeSnapshotRequest(host, {{key, "must_not_commit"}}), "host_down_snapshot_in_flight");
    });
    const bool snapshot_entered = meta_backend->WaitUntilLocationReadEntered(std::chrono::seconds(1));
    if (!snapshot_entered) {
        meta_backend->ReleaseLocationRead();
    }
    ASSERT_TRUE(snapshot_entered);

    proto::meta::ReportEventRequest host_down;
    host_down.set_instance_id("test_instance");
    host_down.set_host_ip_port(host);
    host_down.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);
    auto *host_down_event = host_down.add_events();
    host_down_event->set_event_type(proto::meta::EVENT_HOST_DOWN);
    host_down_event->mutable_host_down();
    const auto [host_down_ec, host_down_response] = CallReportEvent(host_down, "host_down_during_snapshot");
    ASSERT_EQ(EC_OK, host_down_ec);
    EXPECT_EQ(proto::meta::OK, host_down_response.header().status().code());
    EXPECT_FALSE(event_backend->IsNodeRegistered("test_instance", host));
    EXPECT_TRUE(event_backend->GetSnapshotVersion({"test_instance", host}).empty());

    meta_backend->ReleaseLocationRead();
    ASSERT_EQ(std::future_status::ready, snapshot_future.wait_for(std::chrono::seconds(2)));
    const auto [snapshot_ec, snapshot_response] = snapshot_future.get();
    EXPECT_EQ(EC_PARTIAL_OK, snapshot_ec);
    EXPECT_EQ(proto::meta::NODE_NOT_REGISTERED, snapshot_response.header().status().code());
    EXPECT_TRUE(snapshot_response.committed_snapshot_version().empty());
    EXPECT_TRUE(snapshot_response.snapshot_required());
    EXPECT_TRUE(QueryEventReportUris({key}).empty());

    std::string baseline_uri;
    ASSERT_TRUE(SnapshotUriUtils::AddSnapshotVersionToUri(
        "event_report://physical-cache:9600/mem", baseline_token, baseline_uri));
    EXPECT_EQ((std::vector<bool>{false}), event_backend->MightExist({baseline_uri}));
}

TEST_F(CacheManagerTest, TestHostDownMakesAlreadyAdmittedDeltaInvisibleWithoutDeadlock) {
    const std::string host = "192.168.10.44:8080";
    const int64_t key = 94'421;
    auto event_backend = InstallEventReportBackend();
    auto *meta_backend = InstallControllableMetaBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_NE(nullptr, meta_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));
    const auto [baseline_ec, baseline] =
        CallReportEvent(MakeSnapshotRequest(host, {{key, "baseline"}}), "host_down_delta_baseline");
    ASSERT_EQ(EC_OK, baseline_ec);
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(baseline.committed_snapshot_version()));

    meta_backend->BlockNextLocationRead();
    auto delta_future = std::async(std::launch::async, [this, host, key] {
        return CallReportEvent(MakeAddRequest(host, key, "admitted_before_host_down"), "host_down_delta_in_flight");
    });
    const bool delta_entered = meta_backend->WaitUntilLocationReadEntered(std::chrono::seconds(1));
    if (!delta_entered) {
        meta_backend->ReleaseLocationRead();
    }
    ASSERT_TRUE(delta_entered);

    proto::meta::ReportEventRequest host_down;
    host_down.set_instance_id("test_instance");
    host_down.set_host_ip_port(host);
    host_down.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);
    auto *host_down_event = host_down.add_events();
    host_down_event->set_event_type(proto::meta::EVENT_HOST_DOWN);
    host_down_event->mutable_host_down();
    const auto [host_down_ec, host_down_response] = CallReportEvent(host_down, "host_down_during_delta");
    ASSERT_EQ(EC_OK, host_down_ec);
    EXPECT_EQ(proto::meta::OK, host_down_response.header().status().code());

    meta_backend->ReleaseLocationRead();
    ASSERT_EQ(std::future_status::ready, delta_future.wait_for(std::chrono::seconds(2)));
    const auto [delta_ec, delta_response] = delta_future.get();
    EXPECT_EQ(EC_PARTIAL_OK, delta_ec);
    EXPECT_EQ(proto::meta::NODE_NOT_REGISTERED, delta_response.header().status().code());
    EXPECT_TRUE(delta_response.committed_snapshot_version().empty());
    EXPECT_TRUE(delta_response.snapshot_required());
    EXPECT_FALSE(event_backend->IsNodeRegistered("test_instance", host));
    EXPECT_TRUE(QueryEventReportUris({key}).empty());
}

TEST_F(CacheManagerTest, TestEventCleanupTasksDrainAndRemainFencedAcrossReactivation) {
    const std::string host = "192.168.10.78:8080";
    const int64_t key = 94'478;
    auto event_backend = InstallEventReportBackend();
    auto *meta_backend = InstallControllableMetaBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_NE(nullptr, meta_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));
    ASSERT_EQ(EC_OK, CallReportEvent(MakeSnapshotRequest(host, {{key, "baseline"}}), "cleanup_gate_baseline").first);
    ASSERT_EQ(1u, QueryRawEventReportUris(key).size());
    ASSERT_TRUE(event_backend->IsCleanupCallbackSet());

    // Stop executor workers so the test can deterministically take ownership
    // of the cleanup closure admitted by the backend callback.
    cache_manager_->reclaimer_task_supervisor_->Stop();
    auto &executor = cache_manager_->schedule_plan_executor_;
    executor->stop_.store(true);
    executor->condition_.notify_all();
    for (auto &worker : executor->workers_) {
        if (worker.joinable()) {
            worker.join();
        }
    }
    executor->workers_.clear();
    executor->stop_.store(false);
    {
        std::lock_guard<std::mutex> lock(executor->queue_mutex_);
        for (auto &queue : executor->task_queues_) {
            queue.clear();
        }
    }

    EventReportBackend::CleanupCallback callback;
    {
        std::lock_guard<std::mutex> lock(event_backend->cleanup_cb_mutex_);
        callback = event_backend->cleanup_callback_;
    }
    ASSERT_TRUE(callback);

    auto take_only_queued_task = [&]() {
        std::function<void()> task;
        std::lock_guard<std::mutex> lock(executor->queue_mutex_);
        EXPECT_EQ(1u, executor->WaitingTaskCountLocked());
        for (auto &queue : executor->task_queues_) {
            if (!queue.empty()) {
                task = queue.begin()->task;
                queue.clear();
            }
        }
        return task;
    };

    uint64_t cleanup_generation = 0;
    ASSERT_EQ(EC_OK, event_backend->UnregisterNodeForHostDown("test_instance", host, cleanup_generation));
    callback("test_instance", host, cleanup_generation);
    auto running_cleanup = take_only_queued_task();
    ASSERT_TRUE(running_cleanup);

    // A cleanup already executing must hold the lifetime lease until its
    // metadata access completes. Deactivation therefore waits rather than
    // racing manager cleanup against the raw-this task.
    meta_backend->BlockNextLocationRead();
    auto cleanup_future = std::async(std::launch::async, std::move(running_cleanup));
    ASSERT_TRUE(meta_backend->WaitUntilLocationReadEntered(std::chrono::seconds(1)));
    auto deactivate_future =
        std::async(std::launch::async, [this] { cache_manager_->DeactivateEventCleanupCallbacks(); });
    EXPECT_EQ(std::future_status::timeout, deactivate_future.wait_for(std::chrono::milliseconds(50)));
    meta_backend->ReleaseLocationRead();
    ASSERT_EQ(std::future_status::ready, cleanup_future.wait_for(std::chrono::seconds(2)));
    cleanup_future.get();
    ASSERT_EQ(std::future_status::ready, deactivate_future.wait_for(std::chrono::seconds(2)));
    deactivate_future.get();
    EXPECT_TRUE(QueryRawEventReportUris(key).empty());

    cache_manager_->ActivateEventCleanupCallbacks();
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));
    ASSERT_EQ(EC_OK, CallReportEvent(MakeAddRequest(host, key, "after_reactivate"), "cleanup_gate_delta").first);
    ASSERT_EQ(1u, QueryRawEventReportUris(key).size());

    // A task queued in the old epoch must remain inert after reactivation; a
    // boolean-only gate would incorrectly make it live again here.
    uint64_t stale_cleanup_generation = 0;
    ASSERT_EQ(EC_OK, event_backend->UnregisterNodeForHostDown("test_instance", host, stale_cleanup_generation));
    callback("test_instance", host, stale_cleanup_generation);
    auto stale_queued_cleanup = take_only_queued_task();
    ASSERT_TRUE(stale_queued_cleanup);
    cache_manager_->DeactivateEventCleanupCallbacks();
    cache_manager_->ActivateEventCleanupCallbacks();
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));
    stale_queued_cleanup();
    EXPECT_EQ(1u, QueryRawEventReportUris(key).size());
}

TEST_F(CacheManagerTest, TestOldDeltaCannotCrossReporterLifecycleAfterReregisterAndSnapshot) {
    const std::string host = "192.168.10.45:8080";
    const int64_t key = 94'422;
    int64_t new_key = 94'423;
    auto event_backend = InstallEventReportBackend();
    auto *meta_backend = InstallControllableMetaBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_NE(nullptr, meta_backend);
    std::shared_ptr<MetaIndexer> meta_indexer = cache_manager_->meta_indexer_manager_->GetMetaIndexer("test_instance");
    ASSERT_NE(nullptr, meta_indexer);
    while (meta_indexer->GetMutexShardIndex(key) == meta_indexer->GetMutexShardIndex(new_key)) {
        ++new_key;
    }
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));
    ASSERT_EQ(EC_OK, CallReportEvent(MakeSnapshotRequest(host, {{key, "baseline"}}), "lifecycle_baseline").first);

    // Pause the old request after it entered metadata read I/O but before its
    // modifier can acquire the generation-pinned write lease.
    auto old_delta = std::async(std::launch::async, [this, host, key, meta_backend] {
        meta_backend->BlockNextLocationReadOnCurrentThread();
        return CallReportEvent(MakeAddRequest(host, key, "stale_old_lifecycle"), "old_lifecycle_delta");
    });
    const bool old_delta_entered = meta_backend->WaitUntilLocationReadEntered(std::chrono::seconds(1));
    if (!old_delta_entered) {
        meta_backend->ReleaseLocationRead();
    }
    ASSERT_TRUE(old_delta_entered);

    proto::meta::ReportEventRequest host_down;
    host_down.set_instance_id("test_instance");
    host_down.set_host_ip_port(host);
    host_down.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);
    auto *host_down_event = host_down.add_events();
    host_down_event->set_event_type(proto::meta::EVENT_HOST_DOWN);
    host_down_event->mutable_host_down();
    ASSERT_EQ(EC_OK, CallReportEvent(host_down, "old_lifecycle_host_down").first);

    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));
    const auto [snapshot_ec, snapshot_response] =
        CallReportEvent(MakeSnapshotRequest(host, {{new_key, "new_lifecycle"}}), "new_lifecycle_snapshot");
    ASSERT_EQ(EC_OK, snapshot_ec);
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(snapshot_response.committed_snapshot_version()));

    meta_backend->ReleaseLocationRead();
    ASSERT_EQ(std::future_status::ready, old_delta.wait_for(std::chrono::seconds(2)));
    const auto [old_ec, old_response] = old_delta.get();
    EXPECT_EQ(EC_PARTIAL_OK, old_ec);
    EXPECT_EQ(proto::meta::NODE_NOT_REGISTERED, old_response.header().status().code());

    for (const auto &uri : QueryRawEventReportUris(key)) {
        EXPECT_EQ(std::string::npos, uri.find("source=stale_old_lifecycle"));
    }
    const auto new_uris = QueryRawEventReportUris(new_key);
    ASSERT_EQ(1u, new_uris.size());
    EXPECT_NE(std::string::npos, new_uris.front().find("source=new_lifecycle"));
}

TEST_F(CacheManagerTest, TestReportEventPartialSnapshotFailureKeepsCacheReadableAndRetryConverges) {
    const std::string host = "192.168.10.3:8080";
    const int64_t key_a = 9420;
    const int64_t key_b = 9421;
    auto event_backend = InstallEventReportBackend();
    auto *meta_backend = InstallControllableMetaBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_NE(nullptr, meta_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

    auto [baseline_ec, baseline_response] =
        CallReportEvent(MakeSnapshotRequest(host, {{key_a, "baseline_a"}, {key_b, "baseline_b"}}), "partial_baseline");
    ASSERT_EQ(EC_OK, baseline_ec);
    const std::string baseline_token = baseline_response.committed_snapshot_version();

    meta_backend->FailKeyOnNextUpsert(key_b);
    const auto [failed_ec, failed_response] = CallReportEvent(
        MakeSnapshotRequest(host, {{key_a, "partial_a"}, {key_b, "partial_b"}}), "partial_injected_failure");
    EXPECT_NE(EC_OK, failed_ec);
    EXPECT_EQ(baseline_token, failed_response.committed_snapshot_version());
    EXPECT_EQ(baseline_token, event_backend->GetSnapshotVersion({"test_instance", host}));

    const auto [delta_ec, delta_response] =
        CallReportEvent(MakeAddRequest(host, key_b, "delta_after_failed_snapshot"), "partial_delta_after_abort");
    ASSERT_EQ(EC_OK, delta_ec);
    EXPECT_EQ(baseline_token, delta_response.committed_snapshot_version());

    // Event-report metadata is a soft cache index. Both the partially written
    // snapshot data and the following delta remain useful candidates.
    const auto visible_after_failure = QueryEventReportUris({key_a, key_b});
    ASSERT_EQ(2u, visible_after_failure.size());
    EXPECT_TRUE(std::any_of(visible_after_failure.begin(), visible_after_failure.end(), [](const std::string &uri) {
        return uri.find("source=partial_a") != std::string::npos;
    }));
    EXPECT_TRUE(std::any_of(visible_after_failure.begin(), visible_after_failure.end(), [](const std::string &uri) {
        return uri.find("source=delta_after_failed_snapshot") != std::string::npos;
    }));

    const auto [retry_ec, retry_response] =
        CallReportEvent(MakeSnapshotRequest(host, {{key_a, "retry_a"}, {key_b, "retry_b"}}), "partial_full_retry");
    ASSERT_EQ(EC_OK, retry_ec);
    const std::string retry_token = retry_response.committed_snapshot_version();
    EXPECT_NE(baseline_token, retry_token);

    const auto visible_after_retry = QueryEventReportUris({key_a, key_b});
    ASSERT_EQ(2u, visible_after_retry.size());
    std::set<std::string> retry_sources;
    for (const auto &uri : visible_after_retry) {
        EXPECT_NE(std::string::npos, uri.find("s_v=" + retry_token));
        if (uri.find("source=retry_a") != std::string::npos) {
            retry_sources.insert("retry_a");
        }
        if (uri.find("source=retry_b") != std::string::npos) {
            retry_sources.insert("retry_b");
        }
    }
    EXPECT_EQ((std::set<std::string>{"retry_a", "retry_b"}), retry_sources);
}

TEST_F(CacheManagerTest, TestReportEventSnapshotCommitsWithoutWaitingForPersistentSync) {
    const std::string host = "192.168.10.30:8080";
    const int64_t key = 9425;
    auto event_backend = InstallEventReportBackend();
    auto *meta_backend = InstallControllableMetaBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_NE(nullptr, meta_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

    ASSERT_EQ(0u, meta_backend->GetSyncCallCount());
    const auto [snapshot_ec, snapshot_response] =
        CallReportEvent(MakeSnapshotRequest(host, {{key, "async_snapshot"}}), "async_snapshot_no_sync");
    ASSERT_EQ(EC_OK, snapshot_ec);
    EXPECT_EQ(proto::meta::OK, snapshot_response.header().status().code());
    EXPECT_EQ(0, snapshot_response.item_results_size());
    const std::string committed = snapshot_response.committed_snapshot_version();
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(committed));
    EXPECT_FALSE(snapshot_response.snapshot_required());
    EXPECT_EQ(committed, event_backend->GetSnapshotVersion({"test_instance", host}));
    EXPECT_EQ(0u, meta_backend->GetSyncCallCount());

    const auto visible = QueryEventReportUris({key});
    ASSERT_EQ(1u, visible.size());
    EXPECT_NE(std::string::npos, visible.front().find("source=async_snapshot"));
    EXPECT_NE(std::string::npos, visible.front().find("s_v=" + committed));
}

TEST_F(CacheManagerTest, TestReportEventSameRequestDeltaOrderUsesLastOperationPerSpec) {
    const std::string host = "192.168.10.31:8080";
    const int64_t key = 9426;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

    const auto [baseline_ec, baseline] =
        CallReportEvent(MakeSnapshotRequest(host, {{key, "baseline"}}), "delta_order_baseline");
    ASSERT_EQ(EC_OK, baseline_ec);
    const std::string token = baseline.committed_snapshot_version();

    auto make_delete = [&] {
        auto request = MakeAddRequest(host, key, "placeholder");
        request.clear_events();
        auto *event = request.add_events();
        event->set_event_type(proto::meta::EVENT_BLOCK_DELETE);
        event->mutable_block_delete()->set_block_key(std::to_string(key));
        event->mutable_block_delete()->set_medium("mem");
        event->mutable_block_delete()->add_spec_names("tp0");
        return request;
    };

    auto delete_then_add = make_delete();
    auto add_event = MakeAddRequest(host, key, "last_add").events(0);
    *delete_then_add.add_events() = add_event;
    const auto [delete_add_ec, delete_add_response] = CallReportEvent(delete_then_add, "delta_order_delete_then_add");
    ASSERT_EQ(EC_OK, delete_add_ec);
    EXPECT_EQ(token, delete_add_response.committed_snapshot_version());
    auto visible = QueryEventReportUris({key});
    ASSERT_EQ(1u, visible.size());
    EXPECT_NE(std::string::npos, visible.front().find("source=last_add"));

    auto add_then_delete = MakeAddRequest(host, key, "add_before_delete");
    *add_then_delete.add_events() = make_delete().events(0);
    const auto [add_delete_ec, add_delete_response] = CallReportEvent(add_then_delete, "delta_order_add_then_delete");
    ASSERT_EQ(EC_OK, add_delete_ec);
    EXPECT_EQ(token, add_delete_response.committed_snapshot_version());
    EXPECT_TRUE(QueryEventReportUris({key}).empty());

    auto add_delete_add = MakeAddRequest(host, key, "first_add");
    *add_delete_add.add_events() = make_delete().events(0);
    *add_delete_add.add_events() = MakeAddRequest(host, key, "final_add").events(0);
    const auto [toggle_ec, toggle_response] = CallReportEvent(add_delete_add, "delta_order_add_delete_add");
    ASSERT_EQ(EC_OK, toggle_ec);
    EXPECT_EQ(token, toggle_response.committed_snapshot_version());
    visible = QueryEventReportUris({key});
    ASSERT_EQ(1u, visible.size());
    EXPECT_NE(std::string::npos, visible.front().find("source=final_add"));
    EXPECT_NE(std::string::npos, visible.front().find("s_v=" + token));
}

class ReportEventLifetimeTest : public CacheManagerTest {
public:
    void SetUp() override {
        CacheManagerTest::SetUp();
        backend_ = InstallEventReportBackend();
        ASSERT_NE(nullptr, backend_);
        InitializeEventReporter("test_instance", host_, proto::meta::ST_EVENT_REPORT_L2);
        event_metrics_ = std::make_unique<MetaServiceMetricsBase>(
            metrics_registry_, cache_manager_->GetRegistryManager(), cache_manager_->metrics_lifecycle());
        cache_manager_->SetOnInstanceRemoved(
            [this](const std::string &id) { event_metrics_->InvalidateCollectorCache(id); });
        auto manager = std::shared_ptr<CacheManager>(cache_manager_.get(), [](CacheManager *) {});
        ASSERT_TRUE(reporter_.Init(manager, metrics_registry_, ""));
    }

    void TearDown() override {
        cache_manager_->SetOnInstanceRemoved(nullptr);
        CacheManagerTest::TearDown();
    }

    std::pair<ErrorCode, proto::meta::ReportEventResponse>
    CallReportEvent(const proto::meta::ReportEventRequest &request, const std::string &trace_id) {
        RequestContext context(trace_id);
        event_metrics_->AttachReportEventTypeMetricsCollectors(request, "event_report_l2", &context);
        proto::meta::ReportEventResponse response;
        const auto ec = cache_manager_->ReportEvent(&context, &request, &response);
        for (const auto &collector : context.GetMetricsCollectorsVehicle().GetMetricsCollectors()) {
            reporter_.ReportPerQuery(collector.get());
        }
        return {ec, std::move(response)};
    }

    proto::meta::ReportEventRequest MakeDelete(const KeyVector &keys,
                                               const std::vector<std::string> &specs,
                                               const std::string &instance_id = "test_instance") {
        proto::meta::ReportEventRequest request;
        request.set_instance_id(instance_id);
        request.set_host_ip_port(host_);
        request.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);
        for (const auto key : keys) {
            auto *event = request.add_events();
            event->set_event_type(proto::meta::EVENT_BLOCK_DELETE);
            auto *params = event->mutable_block_delete();
            params->set_block_key(std::to_string(key));
            params->set_medium("mem");
            for (const auto &spec : specs) {
                params->add_spec_names(spec);
            }
        }
        return request;
    }

    void SetCreationTimes(const KeyVector &keys, const std::vector<int64_t> &times) {
        std::shared_ptr<MetaIndexer> indexer = cache_manager_->meta_indexer_manager_->GetMetaIndexer("test_instance");
        const auto result = indexer->ReadModifyWriteLocation(
            request_context_.get(),
            keys,
            LocationIdsPerKey(keys.size(), {backend_->BuildLocationId("mem", host_)}),
            [&times](const auto &ecs, const auto &, size_t index, CacheLocationVector &locations, auto &) {
                auto location = std::make_shared<CacheLocation>(*locations.front());
                location->set_create_time(times[index]);
                locations.front() = std::move(location);
                return LocationModifierResult{MA_OK, ecs};
            },
            true,
            false);
        ASSERT_EQ(EC_OK, result.ec);
    }

    std::optional<double> Metric(const std::string &suffix, const std::string &instance_id = "test_instance") {
        auto data = metrics_registry_->GetMetricsData("cache_manager_instance.event_report_location_lifetime_" +
                                                      suffix + "_us");
        if (!data) {
            return std::nullopt;
        }
        auto gauge = data->GetGauge({{"instance_group", "default"}, {"instance_id", instance_id}});
        return gauge && gauge->GetRaw()->touched.load() ? std::optional<double>(gauge->Get()) : std::nullopt;
    }

    std::unique_ptr<MetaServiceMetricsBase> event_metrics_;
    LocalMetricsReporter reporter_;
    std::shared_ptr<EventReportBackend> backend_;
    const std::string host_ = "192.168.10.91:8080";
};

TEST_F(ReportEventLifetimeTest, PublishesOnlyFinalDeletesAndReplacesLastBatch) {
    const int64_t now = TimestampUtil::GetCurrentTimeUs();
    for (const auto key : {101, 102}) {
        auto add = MakeAddRequest(host_, key, "initial");
        auto *spec = add.mutable_events(0)->mutable_block_add()->add_specs();
        spec->set_name("tp1");
        spec->set_uri("event_report://" + host_ + "/mem?source=tp1");
        ASSERT_EQ(EC_OK, CallReportEvent(add, "lifetime_add").first);
    }
    SetCreationTimes({101, 102}, {now - 1000000, now - 3000000});
    ASSERT_EQ(EC_OK, CallReportEvent(MakeDelete({101, 102}, {"tp0"}), "lifetime_partial_delete").first);
    EXPECT_FALSE(Metric("avg").has_value());

    const auto remove = MakeDelete({101, 102}, {"tp1"});
    ASSERT_EQ(EC_OK, CallReportEvent(remove, "lifetime_final_delete").first);
    const int64_t elapsed = TimestampUtil::GetCurrentTimeUs() - now;
    ASSERT_TRUE(Metric("min").has_value());
    ASSERT_TRUE(Metric("max").has_value());
    ASSERT_TRUE(Metric("avg").has_value());
    EXPECT_GE(*Metric("min"), 1000000);
    EXPECT_LE(*Metric("min"), 1000000 + elapsed);
    EXPECT_GE(*Metric("max"), 3000000);
    EXPECT_LE(*Metric("max"), 3000000 + elapsed);
    EXPECT_GE(*Metric("avg"), 2000000);
    EXPECT_LE(*Metric("avg"), 2000000 + elapsed);

    const auto previous = Metric("avg");
    ASSERT_EQ(EC_OK, CallReportEvent(remove, "lifetime_repeat_delete").first);
    EXPECT_EQ(previous, Metric("avg"));

    ASSERT_EQ(EC_OK, CallReportEvent(MakeAddRequest(host_, 103, "next_batch"), "lifetime_next_add").first);
    SetCreationTimes({103}, {TimestampUtil::GetCurrentTimeUs() - 10000000});
    ASSERT_EQ(EC_OK, CallReportEvent(MakeDelete({103}, {"tp0"}), "lifetime_next_delete").first);
    EXPECT_GE(*Metric("min"), 10000000);
    EXPECT_EQ(Metric("min"), Metric("max"));
    EXPECT_EQ(Metric("min"), Metric("avg"));
}

TEST_F(ReportEventLifetimeTest, IsolatesInstancesAndRemovesOnlyRetiredSeries) {
    const std::string other = "other_instance";
    ASSERT_EQ(EC_OK,
              cache_manager_
                  ->RegisterInstance(request_context_.get(),
                                     "default",
                                     other,
                                     64,
                                     createLocationSpecInfos(),
                                     createModelDeployment(),
                                     std::vector<LocationSpecGroup>(),
                                     CacheManager::QueryType::QT_UNSPECIFIED)
                  .first);
    InitializeEventReporter(other, host_, proto::meta::ST_EVENT_REPORT_L2);

    for (const std::string instance_id : {"test_instance", "other_instance"}) {
        auto add = MakeAddRequest(host_, 101, "isolated");
        add.set_instance_id(instance_id);
        ASSERT_EQ(EC_OK, CallReportEvent(add, "lifetime_instance_add").first);
        ASSERT_EQ(EC_OK, CallReportEvent(MakeDelete({101}, {"tp0"}, instance_id), "lifetime_instance_delete").first);
        ASSERT_TRUE(Metric("avg", instance_id).has_value());
    }
    const auto other_value = Metric("avg", other);
    for (const auto *suffix : {"min", "max", "avg"}) {
        auto data = metrics_registry_->GetMetricsData(
            std::string("cache_manager_instance.event_report_location_lifetime_") + suffix + "_us");
        ASSERT_NE(nullptr, data);
        EXPECT_EQ(2u, data->GetSize());
        for (const auto &[tags, value] : data->GetMetricsValues()) {
            EXPECT_EQ(2u, tags.size());
            EXPECT_EQ("default", tags.at("instance_group"));
        }
    }
    ASSERT_EQ(EC_OK, cache_manager_->RemoveInstance(request_context_.get(), "default", "test_instance"));
    EXPECT_FALSE(Metric("avg").has_value());
    EXPECT_EQ(other_value, Metric("avg", other));
}

TEST_F(ReportEventLifetimeTest, ReportsSuccessfulDeletesWhenAnotherEventFails) {
    ASSERT_EQ(EC_OK, CallReportEvent(MakeAddRequest(host_, 101, "partial_failure"), "lifetime_add").first);
    SetCreationTimes({101}, {TimestampUtil::GetCurrentTimeUs() - 1000000});
    auto request = MakeDelete({101, 102}, {"tp0"});
    request.mutable_events(1)->mutable_block_delete()->set_block_key("invalid");
    EXPECT_NE(EC_OK, CallReportEvent(request, "lifetime_partial_failure").first);
    ASSERT_TRUE(Metric("avg"));
    EXPECT_GE(*Metric("avg"), 1000000);
    EXPECT_EQ(Metric("min"), Metric("max"));
    EXPECT_EQ(Metric("min"), Metric("avg"));
    const auto previous = Metric("avg");
    EXPECT_NE(EC_OK, CallReportEvent(request, "lifetime_partial_failure_retry").first);
    EXPECT_EQ(previous, Metric("avg"));
}

namespace lifetime_test_stub {
std::function<void()> on_drain;

std::vector<int64_t> GetActiveKeys(void *, const std::string &instance_id) {
    if (instance_id == "retiring_instance" && on_drain) {
        on_drain();
    }
    return {};
}

} // namespace lifetime_test_stub

TEST_F(ReportEventLifetimeTest, OtherInstanceRemovalDoesNotBlockDeletionForMetrics) {
    ASSERT_EQ(EC_OK,
              cache_manager_
                  ->RegisterInstance(request_context_.get(),
                                     "default",
                                     "retiring_instance",
                                     64,
                                     createLocationSpecInfos(),
                                     createModelDeployment(),
                                     {},
                                     CacheManager::QueryType::QT_UNSPECIFIED)
                  .first);
    ASSERT_EQ(EC_OK, CallReportEvent(MakeAddRequest(host_, 101, "before_removal"), "lifetime_add").first);
    ASSERT_NE(
        nullptr,
        event_metrics_->GetTypedMetricsCollectorForReportEventType("test_instance", "event_report_l2", "block_delete"));
    std::promise<void> drain_entered;
    std::promise<void> release_drain;
    auto entered = drain_entered.get_future();
    auto released = release_drain.get_future().share();
    lifetime_test_stub::on_drain = [&] {
        drain_entered.set_value();
        released.wait();
    };
    Stub stub;
    stub.set(ADDR(MigrationManager, GetActiveBlockKeysForInstance), lifetime_test_stub::GetActiveKeys);
    auto removal = std::async(std::launch::async, [&] {
        RequestContext context("remove_other_instance");
        return cache_manager_->RemoveInstance(&context, "default", "retiring_instance");
    });
    const auto drain_status = entered.wait_for(std::chrono::seconds(5));
    if (drain_status != std::future_status::ready) {
        release_drain.set_value();
        removal.get();
        lifetime_test_stub::on_drain = {};
        EXPECT_EQ(std::future_status::ready, drain_status);
        return;
    }
    auto deletion = std::async(
        std::launch::async, [&] { return CallReportEvent(MakeDelete({101}, {"tp0"}), "delete_during_other_removal"); });
    const auto deletion_status = deletion.wait_for(std::chrono::seconds(5));
    // Release before assertions/join, so a regression fails without hanging.
    release_drain.set_value();
    EXPECT_EQ(std::future_status::ready, deletion_status);
    EXPECT_EQ(EC_OK, deletion.get().first);
    EXPECT_EQ(EC_OK, removal.get());
    lifetime_test_stub::on_drain = {};
    EXPECT_TRUE(Metric("avg"));
}

TEST_F(ReportEventLifetimeTest, CleanupInvalidatesHandlesAndRecoveryBindsNewSeries) {
    ASSERT_EQ(EC_OK, CallReportEvent(MakeAddRequest(host_, 101, "cleanup"), "lifetime_add").first);
    ASSERT_EQ(EC_OK, CallReportEvent(MakeDelete({101}, {"tp0"}), "lifetime_delete").first);
    ASSERT_TRUE(Metric("avg"));
    auto cached = std::dynamic_pointer_cast<EventReportMetricsCollector>(
        event_metrics_->GetTypedMetricsCollectorForReportEventType("test_instance", "event_report_l2", "block_delete"));
    ASSERT_NE(nullptr, cached);
    EventReportMetricsCollector late_request(*cached);
    late_request.SetLocationLifetimeSample({10, 30, 20});

    ASSERT_EQ(EC_OK, cache_manager_->DoCleanup());
    reporter_.ReportPerQuery(&late_request);
    EXPECT_FALSE(Metric("avg"));
    EXPECT_EQ(std::string::npos,
              PrometheusExporter::Expose(*metrics_registry_)
                  .find("kvcm_cache_manager_instance_event_report_location_lifetime_"));

    ASSERT_EQ(EC_OK, cache_manager_->DoRecoverOnce());
    ASSERT_EQ(EC_OK, CallReportEvent(MakeAddRequest(host_, 102, "recovered"), "lifetime_recovered_add").first);
    ASSERT_EQ(EC_OK, CallReportEvent(MakeDelete({102}, {"tp0"}), "lifetime_recovered_delete").first);
    ASSERT_TRUE(Metric("avg"));
    const auto recovered_value = Metric("avg");
    auto current =
        event_metrics_->GetTypedMetricsCollectorForReportEventType("test_instance", "event_report_l2", "block_delete");
    EXPECT_NE(cached, current);
    reporter_.ReportPerQuery(&late_request);
    EXPECT_EQ(recovered_value, Metric("avg"));
}

TEST_F(CacheManagerTest, TestReportEventFlatFoldMatchesReferenceAcrossBlocksMediaAndSpecs) {
    const std::string host = "192.168.10.81:8080";
    constexpr int64_t first_key = 96'000;
    constexpr size_t key_count = 48;
    constexpr size_t event_count = 768;
    std::vector<std::string> mediums;
    for (size_t i = 0; i < 17; ++i) {
        mediums.push_back("medium_" + std::to_string(i));
    }
    const std::array<std::string, 4> spec_names{"tp0", "tp1", "tp2", "tp3"};

    struct ExpectedSpec {
        std::string raw_uri;
        std::uint64_t size = 0;
    };
    std::map<int64_t, std::map<std::string, std::map<std::string, ExpectedSpec>>> expected;

    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, mediums));

    proto::meta::ReportEventRequest request;
    request.set_instance_id("test_instance");
    request.set_host_ip_port(host);
    request.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);

    std::uint64_t random_state = 0x9e3779b97f4a7c15ULL;
    auto next_random = [&random_state] {
        random_state = random_state * 6364136223846793005ULL + 1442695040888963407ULL;
        return random_state;
    };
    for (size_t event_index = 0; event_index < event_count; ++event_index) {
        const int64_t key = first_key + static_cast<int64_t>(next_random() % key_count);
        const std::string &medium = mediums[next_random() % mediums.size()];
        const size_t first_spec_index = next_random() % spec_names.size();
        const bool is_add = next_random() % 4 != 0;
        auto *event = request.add_events();
        if (is_add) {
            event->set_event_type(proto::meta::EVENT_BLOCK_ADD);
            auto *params = event->mutable_block_add();
            params->set_block_key(std::to_string(key));
            params->set_medium(medium);
            auto add_spec = [&](size_t spec_index) {
                const std::string &name = spec_names[spec_index];
                const std::uint64_t size = next_random() % 97 + 1;
                const std::string raw_uri = "event_report://" + host + "/" + medium + "?source=model_" +
                                            std::to_string(event_index) + "_" + name + "&size=" + std::to_string(size);
                auto *spec = params->add_specs();
                spec->set_name(name);
                spec->set_uri(raw_uri);
                expected[key][medium][name] = ExpectedSpec{raw_uri, size};
            };
            add_spec(first_spec_index);
            if (next_random() % 7 == 0) {
                add_spec((first_spec_index + 1) % spec_names.size());
            }
        } else {
            event->set_event_type(proto::meta::EVENT_BLOCK_DELETE);
            auto *params = event->mutable_block_delete();
            params->set_block_key(std::to_string(key));
            params->set_medium(medium);
            params->add_spec_names(spec_names[first_spec_index]);
            expected[key][medium].erase(spec_names[first_spec_index]);
            if (next_random() % 7 == 0) {
                const std::string &second_name = spec_names[(first_spec_index + 1) % spec_names.size()];
                params->add_spec_names(second_name);
                expected[key][medium].erase(second_name);
            }
        }
    }

    const auto [ec, response] = CallReportEvent(request, "flat_fold_reference_model");
    ASSERT_EQ(EC_OK, ec);
    EXPECT_EQ(proto::meta::OK, response.header().status().code());
    EXPECT_EQ(0, response.item_results_size());
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(response.committed_snapshot_version()));

    std::vector<int64_t> keys;
    keys.reserve(key_count);
    for (size_t i = 0; i < key_count; ++i) {
        keys.push_back(first_key + static_cast<int64_t>(i));
    }
    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("test_instance");
    ASSERT_NE(nullptr, meta_searcher);
    std::vector<CacheLocationMap> location_maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher->BatchGetLocation(request_context_.get(), keys, mask, location_maps));
    ASSERT_EQ(keys.size(), location_maps.size());

    std::uint64_t expected_total_size = 0;
    std::map<std::string, const std::string *> canonical_names;
    for (size_t key_index = 0; key_index < keys.size(); ++key_index) {
        using FlattenedSpecs = std::map<std::pair<std::string, std::string>, std::string>;
        FlattenedSpecs expected_specs;
        FlattenedSpecs actual_specs;
        size_t expected_location_count = 0;
        for (const auto &medium : mediums) {
            const auto expected_medium = expected[keys[key_index]].find(medium);
            if (expected_medium != expected[keys[key_index]].end()) {
                expected_location_count += static_cast<size_t>(!expected_medium->second.empty());
                for (const auto &[name, expected_spec] : expected_medium->second) {
                    std::string versioned_uri;
                    ASSERT_TRUE(SnapshotUriUtils::AddSnapshotVersionToUri(
                        expected_spec.raw_uri, response.committed_snapshot_version(), versioned_uri));
                    expected_specs[{medium, name}] = std::move(versioned_uri);
                    expected_total_size += expected_spec.size;
                }
            }

            const auto location_it = location_maps[key_index].find(event_backend->BuildLocationId(medium, host));
            if (location_it == location_maps[key_index].end()) {
                continue;
            }
            ASSERT_TRUE(location_it->second);
            EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, location_it->second->type());
            const CacheLocation &location = *location_it->second;
            EXPECT_EQ(location.SpecCount(), location.spec_size());
            for (size_t i = 0; i < location.SpecCount(); ++i) {
                const std::string &name = location.SpecName(i);
                if (i > 0) {
                    EXPECT_LE(location.SpecName(i - 1), name);
                }
                actual_specs[{medium, name}] = location.SpecUriString(i);
                const auto [it, inserted] = canonical_names.emplace(name, &name);
                if (!inserted) {
                    EXPECT_EQ(it->second, &name);
                }
            }
        }
        EXPECT_EQ(expected_location_count, location_maps[key_index].size()) << "block key " << keys[key_index];
        EXPECT_EQ(expected_specs, actual_specs) << "block key " << keys[key_index];
    }

    std::shared_ptr<MetaIndexer> meta_indexer = cache_manager_->meta_indexer_manager_->GetMetaIndexer("test_instance");
    ASSERT_NE(nullptr, meta_indexer);
    EXPECT_EQ(expected_total_size,
              meta_indexer->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2));
}

TEST_F(CacheManagerTest, TestReportEventCrossRequestMultiReporterStateMatchesReference) {
    const std::array<std::string, 2> hosts{"192.168.10.85:8080", "192.168.10.86:8080"};
    const std::array<std::string, 5> mediums{"mem", "disk", "hbm", "ssd", "remote"};
    const std::array<std::string, 3> spec_names{"tp0", "tp1", "tp2"};
    constexpr int64_t first_key = 96'200;
    constexpr size_t key_count = 32;
    constexpr size_t round_count = 8;
    constexpr size_t random_events_per_round = 95;

    struct ExpectedSpec {
        std::string versioned_uri;
        std::uint64_t size = 0;
    };
    using ExpectedSpecs = std::map<std::string, ExpectedSpec>;
    using ExpectedLocations = std::map<std::string, ExpectedSpecs>;
    std::map<int64_t, ExpectedLocations> expected;

    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    const std::vector<std::string> registered_mediums(mediums.begin(), mediums.end());
    std::array<std::string, hosts.size()> reporter_versions;
    for (size_t reporter = 0; reporter < hosts.size(); ++reporter) {
        ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", hosts[reporter], registered_mediums));
        const auto [ec, response] =
            CallReportEvent(MakeSnapshotRequest(hosts[reporter], {}), "multi_reporter_initial_snapshot");
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(proto::meta::OK, response.header().status().code());
        ASSERT_EQ(0, response.item_results_size());
        ASSERT_FALSE(response.snapshot_required());
        ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(response.committed_snapshot_version()));
        reporter_versions[reporter] = response.committed_snapshot_version();
    }
    ASSERT_NE(reporter_versions[0], reporter_versions[1]);

    std::uint64_t random_state = 0xd1b54a32d192ed03ULL;
    auto next_random = [&random_state] {
        random_state = random_state * 2862933555777941757ULL + 3037000493ULL;
        return random_state;
    };

    for (size_t round = 0; round < round_count; ++round) {
        const size_t reporter = round % hosts.size();
        const std::string &host = hosts[reporter];
        proto::meta::ReportEventRequest request;
        request.set_instance_id("test_instance");
        request.set_host_ip_port(host);
        request.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);

        auto add_spec = [&](int64_t key,
                            const std::string &medium,
                            const std::string &name,
                            std::uint64_t size,
                            const std::string &source,
                            proto::meta::BlockAddEventParams *params) {
            const std::string raw_uri =
                "event_report://" + host + "/" + medium + "?size=" + std::to_string(size) + "&source=" + source;
            auto *spec = params->add_specs();
            spec->set_name(name);
            spec->set_uri(raw_uri);

            std::string versioned_uri;
            ASSERT_TRUE(SnapshotUriUtils::AddSnapshotVersionToUri(raw_uri, reporter_versions[reporter], versioned_uri));
            const std::string location_id = event_backend->BuildLocationId(medium, host);
            ASSERT_FALSE(location_id.empty());
            expected[key][location_id][name] = ExpectedSpec{std::move(versioned_uri), size};
        };
        auto erase_spec = [&](int64_t key, const std::string &medium, const std::string &name) {
            const std::string location_id = event_backend->BuildLocationId(medium, host);
            auto key_it = expected.find(key);
            if (key_it == expected.end()) {
                return;
            }
            auto location_it = key_it->second.find(location_id);
            if (location_it == key_it->second.end()) {
                return;
            }
            location_it->second.erase(name);
            if (location_it->second.empty()) {
                key_it->second.erase(location_it);
            }
            if (key_it->second.empty()) {
                expected.erase(key_it);
            }
        };

        for (size_t event_index = 0; event_index < random_events_per_round; ++event_index) {
            const int64_t key = first_key + static_cast<int64_t>(next_random() % key_count);
            const std::string &medium = mediums[next_random() % mediums.size()];
            const size_t spec_index = next_random() % spec_names.size();
            const bool is_add = next_random() % 5 != 0;
            auto *event = request.add_events();
            if (is_add) {
                event->set_event_type(proto::meta::EVENT_BLOCK_ADD);
                auto *params = event->mutable_block_add();
                params->set_block_key(std::to_string(key));
                params->set_medium(medium);
                const std::string source = "r" + std::to_string(round) + "_e" + std::to_string(event_index);
                add_spec(key, medium, spec_names[spec_index], next_random() % 251 + 1, source + "_0", params);
                if (next_random() % 5 == 0) {
                    add_spec(key,
                             medium,
                             spec_names[(spec_index + 1) % spec_names.size()],
                             next_random() % 251 + 1,
                             source + "_1",
                             params);
                }
            } else {
                event->set_event_type(proto::meta::EVENT_BLOCK_DELETE);
                auto *params = event->mutable_block_delete();
                params->set_block_key(std::to_string(key));
                params->set_medium(medium);
                params->add_spec_names(spec_names[spec_index]);
                erase_spec(key, medium, spec_names[spec_index]);
                if (next_random() % 5 == 0) {
                    const std::string &second_name = spec_names[(spec_index + 1) % spec_names.size()];
                    params->add_spec_names(second_name);
                    erase_spec(key, medium, second_name);
                }
            }
        }

        // End every reporter request with a write to the same block/location.
        // From round 2 onward this updates one reporter's existing location
        // while the other reporter's location on the same key must survive.
        auto *shared_event = request.add_events();
        shared_event->set_event_type(proto::meta::EVENT_BLOCK_ADD);
        auto *shared_add = shared_event->mutable_block_add();
        shared_add->set_block_key(std::to_string(first_key));
        shared_add->set_medium(mediums[0]);
        add_spec(first_key,
                 mediums[0],
                 spec_names[0],
                 1000 + round,
                 "forced_shared_round_" + std::to_string(round),
                 shared_add);

        const auto [ec, response] =
            CallReportEvent(request, "cross_request_multi_reporter_round_" + std::to_string(round));
        ASSERT_EQ(EC_OK, ec) << "round " << round;
        EXPECT_EQ(proto::meta::OK, response.header().status().code()) << "round " << round;
        EXPECT_EQ(0, response.item_results_size()) << "round " << round;
        EXPECT_FALSE(response.snapshot_required()) << "round " << round;
        EXPECT_EQ(reporter_versions[reporter], response.committed_snapshot_version()) << "round " << round;
        EXPECT_EQ(reporter_versions[reporter], event_backend->GetSnapshotVersion({"test_instance", host}));

        std::vector<int64_t> keys;
        keys.reserve(key_count);
        for (size_t key_offset = 0; key_offset < key_count; ++key_offset) {
            keys.push_back(first_key + static_cast<int64_t>(key_offset));
        }
        auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("test_instance");
        ASSERT_NE(nullptr, meta_searcher);
        std::vector<CacheLocationMap> location_maps;
        BlockMask mask;
        ASSERT_EQ(EC_OK, meta_searcher->BatchGetLocation(request_context_.get(), keys, mask, location_maps));
        ASSERT_EQ(keys.size(), location_maps.size());

        std::uint64_t expected_total_size = 0;
        const ExpectedLocations empty_locations;
        for (size_t key_index = 0; key_index < keys.size(); ++key_index) {
            const auto expected_key_it = expected.find(keys[key_index]);
            const ExpectedLocations &expected_locations =
                expected_key_it == expected.end() ? empty_locations : expected_key_it->second;
            ASSERT_EQ(expected_locations.size(), location_maps[key_index].size())
                << "round " << round << ", key " << keys[key_index];

            std::set<std::string> allowed_visible_uris;
            for (const auto &[location_id, expected_specs] : expected_locations) {
                const auto actual_location_it = location_maps[key_index].find(location_id);
                ASSERT_NE(actual_location_it, location_maps[key_index].end())
                    << "round " << round << ", key " << keys[key_index] << ", location " << location_id;
                ASSERT_TRUE(actual_location_it->second);
                EXPECT_EQ(location_id, actual_location_it->second->id());
                EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, actual_location_it->second->type());
                const CacheLocation &actual = *actual_location_it->second;
                EXPECT_EQ(expected_specs.size(), actual.SpecCount());

                std::map<std::string, std::string> expected_spec_uris;
                for (const auto &[name, expected_spec] : expected_specs) {
                    expected_spec_uris[name] = expected_spec.versioned_uri;
                    allowed_visible_uris.insert(expected_spec.versioned_uri);
                    expected_total_size += expected_spec.size;
                }
                EXPECT_EQ(expected_spec_uris, SpecUrisByName(actual))
                    << "round " << round << ", key " << keys[key_index] << ", location " << location_id;
            }

            const auto visible_uris = QueryEventReportUris({keys[key_index]});
            if (allowed_visible_uris.empty()) {
                EXPECT_TRUE(visible_uris.empty()) << "round " << round << ", key " << keys[key_index];
            } else {
                ASSERT_FALSE(visible_uris.empty()) << "round " << round << ", key " << keys[key_index];
                for (const auto &uri : visible_uris) {
                    EXPECT_TRUE(allowed_visible_uris.count(uri) != 0)
                        << "round " << round << ", key " << keys[key_index] << ", URI " << uri;
                }
            }
        }

        std::shared_ptr<MetaIndexer> meta_indexer =
            cache_manager_->meta_indexer_manager_->GetMetaIndexer("test_instance");
        ASSERT_NE(nullptr, meta_indexer);
        EXPECT_EQ(expected_total_size,
                  meta_indexer->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2))
            << "round " << round;
    }
}

TEST_F(CacheManagerTest, TestReportEventFoldedTotalSizeOverflowFailsWithoutMetadata) {
    const std::string host = "192.168.10.82:8080";
    constexpr int64_t key = 96'100;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

    proto::meta::ReportEventRequest request;
    request.set_instance_id("test_instance");
    request.set_host_ip_port(host);
    request.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);
    auto add_event = [&](const std::string &name, const std::string &size) {
        auto *event = request.add_events();
        event->set_event_type(proto::meta::EVENT_BLOCK_ADD);
        auto *params = event->mutable_block_add();
        params->set_block_key(std::to_string(key));
        params->set_medium("mem");
        auto *spec = params->add_specs();
        spec->set_name(name);
        spec->set_uri("event_report://" + host + "/mem?size=" + size);
    };
    add_event("tp0", "18446744073709551615");
    add_event("tp1", "1");

    const auto [ec, response] = CallReportEvent(request, "folded_total_size_overflow");
    EXPECT_EQ(EC_PARTIAL_OK, ec);
    EXPECT_EQ(proto::meta::INVALID_ARGUMENT, response.header().status().code());
    ASSERT_EQ(2, response.item_results_size());
    EXPECT_EQ(proto::meta::INVALID_ARGUMENT, response.item_results(0));
    EXPECT_EQ(proto::meta::INVALID_ARGUMENT, response.item_results(1));
    EXPECT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(response.committed_snapshot_version()));
    EXPECT_TRUE(response.snapshot_required());
    EXPECT_TRUE(QueryRawEventReportUris(key).empty());

    std::shared_ptr<MetaIndexer> meta_indexer = cache_manager_->meta_indexer_manager_->GetMetaIndexer("test_instance");
    ASSERT_NE(nullptr, meta_indexer);
    EXPECT_EQ(0u, meta_indexer->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2));
}

TEST_F(CacheManagerTest, TestReportEventRejectsMergeThatOverflowsExistingLocation) {
    const std::string host = "192.168.10.83:8080";
    constexpr int64_t key = 96'101;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

    auto make_add = [&](const std::string &name, const std::string &size) {
        proto::meta::ReportEventRequest request;
        request.set_instance_id("test_instance");
        request.set_host_ip_port(host);
        request.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);
        auto *event = request.add_events();
        event->set_event_type(proto::meta::EVENT_BLOCK_ADD);
        auto *params = event->mutable_block_add();
        params->set_block_key(std::to_string(key));
        params->set_medium("mem");
        auto *spec = params->add_specs();
        spec->set_name(name);
        spec->set_uri("event_report://" + host + "/mem?size=" + size);
        return request;
    };

    const auto [initial_ec, initial_response] =
        CallReportEvent(make_add("tp0", "18446744073709551615"), "existing_size_max");
    ASSERT_EQ(EC_OK, initial_ec);
    ASSERT_EQ(proto::meta::OK, initial_response.header().status().code());

    const auto [overflow_ec, overflow_response] =
        CallReportEvent(make_add("tp1", "1"), "existing_plus_new_size_overflow");
    EXPECT_EQ(EC_PARTIAL_OK, overflow_ec);
    EXPECT_EQ(proto::meta::INVALID_ARGUMENT, overflow_response.header().status().code());
    ASSERT_EQ(1, overflow_response.item_results_size());
    EXPECT_EQ(proto::meta::INVALID_ARGUMENT, overflow_response.item_results(0));

    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("test_instance");
    ASSERT_NE(nullptr, meta_searcher);
    std::vector<CacheLocationMap> location_maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher->BatchGetLocation(request_context_.get(), {key}, mask, location_maps));
    ASSERT_EQ(1u, location_maps.size());
    ASSERT_EQ(1u, location_maps[0].size());
    const CacheLocation &stored = *location_maps[0].begin()->second;
    ASSERT_EQ(1u, stored.SpecCount());
    EXPECT_EQ("tp0", stored.SpecName(0));

    std::shared_ptr<MetaIndexer> meta_indexer = cache_manager_->meta_indexer_manager_->GetMetaIndexer("test_instance");
    ASSERT_NE(nullptr, meta_indexer);
    EXPECT_EQ(std::numeric_limits<std::uint64_t>::max(),
              meta_indexer->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2));
}

TEST_F(CacheManagerTest, TestReportEventFoldedDeltaEventsShareFinalWriteFailure) {
    const std::string host = "192.168.10.52:8080";
    const int64_t key = 94'440;
    auto event_backend = InstallEventReportBackend();
    auto *meta_backend = InstallControllableMetaBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_NE(nullptr, meta_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

    auto request = MakeAddRequest(host, key, "final_add");
    auto final_add = request.events(0);
    request.clear_events();
    auto *absorbed_delete = request.add_events();
    absorbed_delete->set_event_type(proto::meta::EVENT_BLOCK_DELETE);
    absorbed_delete->mutable_block_delete()->set_block_key(std::to_string(key));
    absorbed_delete->mutable_block_delete()->set_medium("mem");
    absorbed_delete->mutable_block_delete()->add_spec_names("tp0");
    *request.add_events() = final_add;

    meta_backend->FailKeyOnNextUpsert(key);
    const auto [ec, response] = CallReportEvent(request, "folded_delta_final_write_failure");
    EXPECT_EQ(EC_PARTIAL_OK, ec);
    EXPECT_EQ(proto::meta::INTERNAL_ERROR, response.header().status().code());
    ASSERT_EQ(2, response.item_results_size());
    EXPECT_EQ(proto::meta::INTERNAL_ERROR, response.item_results(0));
    EXPECT_EQ(proto::meta::INTERNAL_ERROR, response.item_results(1));
    EXPECT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(response.committed_snapshot_version()));
    EXPECT_TRUE(response.snapshot_required());
    EXPECT_TRUE(QueryEventReportUris({key}).empty());
}

TEST_F(CacheManagerTest, TestReportEventCapacityFailurePreservesExistingUpdateAndItemMapping) {
    const std::string host = "192.168.10.84:8080";
    constexpr int64_t existing_key = 96'102;
    constexpr int64_t rejected_key = 96'103;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

    std::shared_ptr<MetaIndexer> meta_indexer = cache_manager_->meta_indexer_manager_->GetMetaIndexer("test_instance");
    ASSERT_NE(nullptr, meta_indexer);
    meta_indexer->max_key_count_ = 1;

    const auto [initial_ec, initial_response] =
        CallReportEvent(MakeAddRequest(host, existing_key, "capacity_baseline"), "capacity_baseline");
    ASSERT_EQ(EC_OK, initial_ec);
    ASSERT_EQ(proto::meta::OK, initial_response.header().status().code());
    ASSERT_EQ(1u, meta_indexer->GetKeyCount());

    auto mixed_request = MakeAddRequest(host, existing_key, "capacity_existing_update");
    *mixed_request.add_events() = MakeAddRequest(host, rejected_key, "capacity_rejected_new_key").events(0);
    const auto [mixed_ec, mixed_response] = CallReportEvent(mixed_request, "capacity_mixed_update_and_insert");

    // Both tasks have already built their immutable replacement values before
    // the fused writer applies max_key_count. The existing-key update must
    // remain admissible, and the consumed source task must retain enough
    // identity to map EC_NOSPC back to only the rejected event.
    EXPECT_EQ(EC_PARTIAL_OK, mixed_ec);
    EXPECT_EQ(proto::meta::INTERNAL_ERROR, mixed_response.header().status().code());
    EXPECT_NE(std::string::npos, mixed_response.header().status().message().find("Index capacity exhausted"));
    ASSERT_EQ(2, mixed_response.item_results_size());
    EXPECT_EQ(proto::meta::OK, mixed_response.item_results(0));
    EXPECT_EQ(proto::meta::INTERNAL_ERROR, mixed_response.item_results(1));
    EXPECT_EQ(1u, meta_indexer->GetKeyCount());

    const auto existing_uris = QueryRawEventReportUris(existing_key);
    ASSERT_EQ(1u, existing_uris.size());
    EXPECT_NE(std::string::npos, existing_uris.front().find("source=capacity_existing_update"));
    EXPECT_TRUE(QueryRawEventReportUris(rejected_key).empty());
}

TEST_F(CacheManagerTest, TestReportEventUnsortedDeltaFailureMapsBackToOnlyAffectedBlock) {
    const std::string host = "192.168.10.53:8080";
    constexpr int64_t low_key = 94'441;
    constexpr int64_t middle_key = 94'442;
    constexpr int64_t high_key = 94'443;
    auto event_backend = InstallEventReportBackend();
    auto *meta_backend = InstallControllableMetaBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_NE(nullptr, meta_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

    // Force the fold to build its sorted permutation instead of retaining the
    // input order. Failure ranges are now located lazily in that view.
    auto request = MakeAddRequest(host, high_key, "high");
    *request.add_events() = MakeAddRequest(host, low_key, "low").events(0);
    *request.add_events() = MakeAddRequest(host, middle_key, "middle").events(0);

    meta_backend->FailKeyOnNextUpsert(middle_key);
    const auto [ec, response] = CallReportEvent(request, "unsorted_delta_failure_range");
    EXPECT_EQ(EC_PARTIAL_OK, ec);
    EXPECT_EQ(proto::meta::INTERNAL_ERROR, response.header().status().code());
    ASSERT_EQ(3, response.item_results_size());
    EXPECT_EQ(proto::meta::OK, response.item_results(0));
    EXPECT_EQ(proto::meta::OK, response.item_results(1));
    EXPECT_EQ(proto::meta::INTERNAL_ERROR, response.item_results(2));
    EXPECT_FALSE(QueryEventReportUris({high_key}).empty());
    EXPECT_FALSE(QueryEventReportUris({low_key}).empty());
    EXPECT_TRUE(QueryEventReportUris({middle_key}).empty());
}

TEST_F(CacheManagerTest, TestReportEventDeltaFailureMarksSafeRetryDependencyClosure) {
    const std::string host = "192.168.10.72:8080";
    const int64_t key = 94'472;
    auto event_backend = InstallEventReportBackend();
    auto *meta_backend = InstallControllableMetaBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_NE(nullptr, meta_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

    ASSERT_EQ(EC_OK, CallReportEvent(MakeAddRequest(host, key, "baseline_a"), "retry_closure_baseline").first);

    auto request = MakeAddRequest(host, key, "readd_a");
    auto *spec_b = request.mutable_events(0)->mutable_block_add()->add_specs();
    spec_b->set_name("tp1");
    spec_b->set_uri("event_report://" + host + "/mem?source=add_b");
    auto *delete_a = request.add_events();
    delete_a->set_event_type(proto::meta::EVENT_BLOCK_DELETE);
    delete_a->mutable_block_delete()->set_block_key(std::to_string(key));
    delete_a->mutable_block_delete()->set_medium("mem");
    delete_a->mutable_block_delete()->add_spec_names("tp0");

    // The final ADD phase writes only tp1; tp0's final operation is DELETE.
    // Fail that ADD, then let DELETE succeed. Retrying only event 0 would
    // otherwise resurrect tp0, so both dependent events must be reported as
    // failed and retried in their original order.
    meta_backend->FailKeyOnNextUpsert(key);
    const auto [failed_ec, failed_response] = CallReportEvent(request, "retry_closure_injected_failure");
    EXPECT_EQ(EC_PARTIAL_OK, failed_ec);
    ASSERT_EQ(2, failed_response.item_results_size());
    EXPECT_EQ(proto::meta::INTERNAL_ERROR, failed_response.item_results(0));
    EXPECT_EQ(proto::meta::INTERNAL_ERROR, failed_response.item_results(1));
    EXPECT_TRUE(QueryRawEventReportUris(key).empty());

    const auto [retry_ec, retry_response] = CallReportEvent(request, "retry_closure_retry_all_failed_items");
    EXPECT_EQ(EC_OK, retry_ec);
    EXPECT_EQ(0, retry_response.item_results_size());
    const auto final_uris = QueryRawEventReportUris(key);
    ASSERT_EQ(1u, final_uris.size());
    EXPECT_NE(std::string::npos, final_uris.front().find("source=add_b"));
}

TEST_F(CacheManagerTest, TestReportEventLazilyRestoresReporterWithoutRegisterOrSnapshot) {
    const std::string host = "192.168.10.32:8080";
    const std::string snapshot_host = "192.168.10.132:8080";
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);

    proto::meta::ReportEventRequest heartbeat;
    heartbeat.set_instance_id("test_instance");
    heartbeat.set_host_ip_port(host);
    heartbeat.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);
    heartbeat.add_events()->set_event_type(proto::meta::EVENT_HEARTBEAT);
    heartbeat.mutable_events(0)->mutable_heartbeat();
    const auto [heartbeat_ec, heartbeat_response] = CallReportEvent(heartbeat, "unregistered_heartbeat");
    EXPECT_EQ(EC_OK, heartbeat_ec);
    EXPECT_EQ(proto::meta::OK, heartbeat_response.header().status().code());
    EXPECT_EQ(0, heartbeat_response.item_results_size());
    EXPECT_TRUE(heartbeat_response.committed_snapshot_version().empty());
    EXPECT_TRUE(heartbeat_response.snapshot_required());
    EXPECT_TRUE(event_backend->IsNodeRegistered("test_instance", host));
    EXPECT_TRUE(event_backend->IsNodeAvailable("test_instance", host));

    const auto [first_delta_ec, first_delta] =
        CallReportEvent(MakeAddRequest(host, 9427, "first_delta"), "delta_without_register_or_snapshot");
    ASSERT_EQ(EC_OK, first_delta_ec);
    EXPECT_EQ(proto::meta::OK, first_delta.header().status().code());
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(first_delta.committed_snapshot_version()));
    EXPECT_TRUE(first_delta.snapshot_required());
    auto visible = QueryEventReportUris({9427});
    ASSERT_EQ(1u, visible.size());
    EXPECT_NE(std::string::npos, visible.front().find("source=first_delta"));
    EXPECT_NE(std::string::npos, visible.front().find("s_v=" + first_delta.committed_snapshot_version()));

    const auto [first_snapshot_ec, first_snapshot] =
        CallReportEvent(MakeSnapshotRequest(snapshot_host, {}), "snapshot_without_register");
    ASSERT_EQ(EC_OK, first_snapshot_ec);
    EXPECT_EQ(proto::meta::OK, first_snapshot.header().status().code());
    EXPECT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(first_snapshot.committed_snapshot_version()));
    EXPECT_FALSE(first_snapshot.snapshot_required());
    EXPECT_TRUE(event_backend->IsNodeRegistered("test_instance", snapshot_host));
    EXPECT_TRUE(event_backend->IsNodeAvailable("test_instance", snapshot_host));

    const auto [baseline_ec, baseline] = CallReportEvent(MakeSnapshotRequest(host, {}), "registered_empty_snapshot");
    ASSERT_EQ(EC_OK, baseline_ec);
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(baseline.committed_snapshot_version()));
    EXPECT_NE(first_delta.committed_snapshot_version(), baseline.committed_snapshot_version());
    const auto cleanup_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (std::chrono::steady_clock::now() < cleanup_deadline && !QueryEventReportUris({9427}).empty()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    EXPECT_TRUE(QueryEventReportUris({9427}).empty());

    event_backend->SetNodeUnavailable("test_instance", host);
    const auto [unavailable_delta_ec, unavailable_delta] =
        CallReportEvent(MakeAddRequest(host, 9427, "registered_but_unavailable"), "registered_unavailable_delta");
    ASSERT_EQ(EC_OK, unavailable_delta_ec);
    EXPECT_EQ(baseline.committed_snapshot_version(), unavailable_delta.committed_snapshot_version());
    EXPECT_TRUE(QueryEventReportUris({9427}).empty());

    ASSERT_EQ(EC_OK, event_backend->OnHeartbeat("test_instance", host, {}));
    visible = QueryEventReportUris({9427});
    ASSERT_EQ(1u, visible.size());
    EXPECT_NE(std::string::npos, visible.front().find("source=registered_but_unavailable"));
}

TEST_F(CacheManagerTest, TestReportEventHeartbeatFailureDoesNotOverwriteMalformedItems) {
    const std::string host = "192.168.10.79:8080";
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));
    ASSERT_EQ(EC_OK, event_backend->UnregisterNode("test_instance", host));

    proto::meta::ReportEventRequest request;
    request.set_instance_id("test_instance");
    request.set_host_ip_port(host);
    request.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);
    // This item is structurally invalid and must keep INVALID_ARGUMENT even
    // when the valid heartbeat in the same request fails at the backend.
    request.add_events()->set_event_type(proto::meta::EVENT_HEARTBEAT);
    auto *valid_heartbeat = request.add_events();
    valid_heartbeat->set_event_type(proto::meta::EVENT_HEARTBEAT);
    valid_heartbeat->mutable_heartbeat();

    const auto [ec, response] = CallReportEvent(request, "mixed_invalid_and_tombstoned_heartbeat");
    EXPECT_EQ(EC_PARTIAL_OK, ec);
    EXPECT_EQ(proto::meta::INVALID_ARGUMENT, response.header().status().code());
    ASSERT_EQ(2, response.item_results_size());
    EXPECT_EQ(proto::meta::INVALID_ARGUMENT, response.item_results(0));
    EXPECT_EQ(proto::meta::NODE_NOT_REGISTERED, response.item_results(1));
    EXPECT_FALSE(event_backend->IsNodeRegistered("test_instance", host));
}

TEST_F(CacheManagerTest, TestReportEventSnapshotRequiredOnlyForGenerationCreatingDelta) {
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);

    const std::string add_host = "192.168.10.133:8080";
    proto::meta::ReportEventRequest heartbeat;
    heartbeat.set_instance_id("test_instance");
    heartbeat.set_host_ip_port(add_host);
    heartbeat.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);
    auto *heartbeat_event = heartbeat.add_events();
    heartbeat_event->set_event_type(proto::meta::EVENT_HEARTBEAT);
    heartbeat_event->mutable_heartbeat();
    const auto [heartbeat_ec, heartbeat_response] = CallReportEvent(heartbeat, "snapshot_required_heartbeat");
    ASSERT_EQ(EC_OK, heartbeat_ec);
    EXPECT_TRUE(heartbeat_response.committed_snapshot_version().empty());
    EXPECT_TRUE(heartbeat_response.snapshot_required());

    const auto [first_add_ec, first_add] =
        CallReportEvent(MakeAddRequest(add_host, 94'427, "first_add"), "snapshot_required_first_add");
    ASSERT_EQ(EC_OK, first_add_ec);
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(first_add.committed_snapshot_version()));
    EXPECT_TRUE(first_add.snapshot_required());

    const auto [second_add_ec, second_add] =
        CallReportEvent(MakeAddRequest(add_host, 94'428, "second_add"), "snapshot_required_second_add");
    ASSERT_EQ(EC_OK, second_add_ec);
    EXPECT_EQ(first_add.committed_snapshot_version(), second_add.committed_snapshot_version());
    EXPECT_FALSE(second_add.snapshot_required());

    const std::string delete_host = "192.168.10.134:8080";
    auto first_delete_request = MakeAddRequest(delete_host, 94'429, "placeholder");
    first_delete_request.clear_events();
    auto *delete_event = first_delete_request.add_events();
    delete_event->set_event_type(proto::meta::EVENT_BLOCK_DELETE);
    delete_event->mutable_block_delete()->set_block_key("94429");
    delete_event->mutable_block_delete()->set_medium("mem");
    delete_event->mutable_block_delete()->add_spec_names("tp0");
    const auto [first_delete_ec, first_delete] =
        CallReportEvent(first_delete_request, "snapshot_required_first_delete");
    ASSERT_EQ(EC_OK, first_delete_ec);
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(first_delete.committed_snapshot_version()));
    EXPECT_TRUE(first_delete.snapshot_required());

    const std::string snapshot_host = "192.168.10.135:8080";
    const auto [snapshot_ec, snapshot] =
        CallReportEvent(MakeSnapshotRequest(snapshot_host, {}), "snapshot_required_first_snapshot");
    ASSERT_EQ(EC_OK, snapshot_ec);
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(snapshot.committed_snapshot_version()));
    EXPECT_FALSE(snapshot.snapshot_required());
}

TEST_F(CacheManagerTest, TestReportEventSnapshotWhileUnavailableCommitsButStaysHiddenUntilHeartbeat) {
    const std::string host = "192.168.10.53:8080";
    const int64_t key = 94'441;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

    const auto [baseline_ec, baseline] =
        CallReportEvent(MakeAddRequest(host, key, "before_unavailable"), "snapshot_unavailable_baseline");
    ASSERT_EQ(EC_OK, baseline_ec);
    const std::string baseline_generation = baseline.committed_snapshot_version();
    ASSERT_EQ(1u, QueryEventReportUris({key}).size());

    event_backend->SetNodeUnavailable("test_instance", host);
    ASSERT_FALSE(event_backend->IsNodeAvailable("test_instance", host));
    const auto [snapshot_ec, snapshot] =
        CallReportEvent(MakeSnapshotRequest(host, {{key, "snapshot_while_unavailable"}}), "snapshot_while_unavailable");
    ASSERT_EQ(EC_OK, snapshot_ec);
    const std::string snapshot_generation = snapshot.committed_snapshot_version();
    EXPECT_NE(baseline_generation, snapshot_generation);
    EXPECT_FALSE(snapshot.snapshot_required());
    EXPECT_TRUE(QueryEventReportUris({key}).empty());

    proto::meta::ReportEventRequest heartbeat;
    heartbeat.set_instance_id("test_instance");
    heartbeat.set_host_ip_port(host);
    heartbeat.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);
    auto *heartbeat_event = heartbeat.add_events();
    heartbeat_event->set_event_type(proto::meta::EVENT_HEARTBEAT);
    heartbeat_event->mutable_heartbeat();
    const auto [heartbeat_ec, heartbeat_response] =
        CallReportEvent(heartbeat, "snapshot_unavailable_recovery_heartbeat");
    ASSERT_EQ(EC_OK, heartbeat_ec);
    EXPECT_EQ(snapshot_generation, heartbeat_response.committed_snapshot_version());

    const auto visible = QueryEventReportUris({key});
    ASSERT_EQ(1u, visible.size());
    EXPECT_NE(std::string::npos, visible.front().find("source=snapshot_while_unavailable"));
    EXPECT_NE(std::string::npos, visible.front().find("s_v=" + snapshot_generation));
}

TEST_F(CacheManagerTest, TestReportEventHeartbeatRecoveryCarriesSameRequestMutationsIntoNewLifecycle) {
    const std::string host = "192.168.10.73:8080";
    const int64_t add_key = 94'473;
    const int64_t delete_key = 94'474;
    const int64_t snapshot_key = 94'475;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));
    ASSERT_EQ(EC_OK,
              CallReportEvent(MakeAddRequest(host, delete_key, "delete_baseline"), "recovery_batch_baseline").first);

    event_backend->SetNodeUnavailable("test_instance", host);
    const uint64_t add_old_generation = event_backend->GetNodeGeneration("test_instance", host);
    auto heartbeat_then_add = MakeAddRequest(host, add_key, "heartbeat_then_add");
    const auto add_event = heartbeat_then_add.events(0);
    heartbeat_then_add.clear_events();
    auto *heartbeat = heartbeat_then_add.add_events();
    heartbeat->set_event_type(proto::meta::EVENT_HEARTBEAT);
    (*heartbeat->mutable_heartbeat()->mutable_system_status())["phase"] = "recover_add";
    *heartbeat_then_add.add_events() = add_event;
    const auto [add_ec, add_response] = CallReportEvent(heartbeat_then_add, "recovery_batch_heartbeat_then_add");
    ASSERT_EQ(EC_OK, add_ec);
    EXPECT_EQ(0, add_response.item_results_size());
    EXPECT_GT(event_backend->GetNodeGeneration("test_instance", host), add_old_generation);
    ASSERT_EQ(1u, QueryEventReportUris({add_key}).size());

    event_backend->SetNodeUnavailable("test_instance", host);
    proto::meta::ReportEventRequest delete_then_heartbeat;
    delete_then_heartbeat.set_instance_id("test_instance");
    delete_then_heartbeat.set_host_ip_port(host);
    delete_then_heartbeat.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);
    auto *delete_event = delete_then_heartbeat.add_events();
    delete_event->set_event_type(proto::meta::EVENT_BLOCK_DELETE);
    delete_event->mutable_block_delete()->set_block_key(std::to_string(delete_key));
    delete_event->mutable_block_delete()->set_medium("mem");
    delete_event->mutable_block_delete()->add_spec_names("tp0");
    heartbeat = delete_then_heartbeat.add_events();
    heartbeat->set_event_type(proto::meta::EVENT_HEARTBEAT);
    heartbeat->mutable_heartbeat();
    const auto [delete_ec, delete_response] =
        CallReportEvent(delete_then_heartbeat, "recovery_batch_delete_then_heartbeat");
    ASSERT_EQ(EC_OK, delete_ec);
    EXPECT_EQ(0, delete_response.item_results_size());
    EXPECT_TRUE(QueryEventReportUris({delete_key}).empty());

    CacheGarbageCollector::Config gc_config;
    gc_config.enabled = true;
    gc_config.event_report_cleanup_enabled = true;
    // Disabling Recover cleanup must not route snapshot handling to legacy cleanup.
    gc_config.event_report_cleanup_during_recover_enabled = false;
    auto collector = std::make_shared<CacheGarbageCollector>(gc_config,
                                                             registry_manager_,
                                                             cache_manager_->meta_indexer_manager_,
                                                             registry_manager_->data_storage_manager(),
                                                             cache_manager_->schedule_plan_executor_,
                                                             metrics_registry_,
                                                             cache_manager_->migration_manager_);
    cache_manager_->cache_garbage_collector_ = collector;

    event_backend->SetNodeUnavailable("test_instance", host);
    auto heartbeat_then_snapshot = MakeSnapshotRequest(host, {{snapshot_key, "heartbeat_then_snapshot"}});
    const auto snapshot_event = heartbeat_then_snapshot.events(0);
    heartbeat_then_snapshot.clear_events();
    heartbeat = heartbeat_then_snapshot.add_events();
    heartbeat->set_event_type(proto::meta::EVENT_HEARTBEAT);
    heartbeat->mutable_heartbeat();
    *heartbeat_then_snapshot.add_events() = snapshot_event;
    const auto [snapshot_ec, snapshot_response] =
        CallReportEvent(heartbeat_then_snapshot, "recovery_batch_heartbeat_then_snapshot");
    ASSERT_EQ(EC_OK, snapshot_ec);
    EXPECT_EQ(0, snapshot_response.item_results_size());
    EXPECT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(snapshot_response.committed_snapshot_version()));
    ASSERT_EQ(1u, QueryEventReportUris({snapshot_key}).size());
    EXPECT_EQ(snapshot_response.committed_snapshot_version(),
              event_backend->GetSnapshotVersion({"test_instance", host}));
    EXPECT_FALSE(event_backend->IsCleanupCallbackSet());
}

TEST_F(CacheManagerTest, TestReportEventRegisterThenFirstDeltaInSameRequest) {
    const std::string host = "192.168.10.48:8080";
    const int64_t key = 94'433;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);

    auto request = MakeAddRequest(host, key, "same_request_first_delta");
    const auto add_event = request.events(0);
    request.clear_events();
    auto *register_event = request.add_events();
    register_event->set_event_type(proto::meta::EVENT_NODE_REGISTER);
    register_event->mutable_node_register()->add_mediums("mem");
    *request.add_events() = add_event;
    auto *heartbeat_event = request.add_events();
    heartbeat_event->set_event_type(proto::meta::EVENT_HEARTBEAT);
    (*heartbeat_event->mutable_heartbeat()->mutable_system_status())["phase"] = "boot";

    const auto [ec, response] = CallReportEvent(request, "register_and_first_delta_same_request");
    ASSERT_EQ(EC_OK, ec);
    EXPECT_EQ(proto::meta::OK, response.header().status().code());
    EXPECT_EQ(0, response.item_results_size());
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(response.committed_snapshot_version()));
    EXPECT_TRUE(response.snapshot_required());
    EXPECT_TRUE(event_backend->IsNodeRegistered("test_instance", host));
    EXPECT_TRUE(event_backend->IsNodeAvailable("test_instance", host));

    const auto visible = QueryEventReportUris({key});
    ASSERT_EQ(1u, visible.size());
    EXPECT_NE(std::string::npos, visible.front().find("source=same_request_first_delta"));
    EXPECT_NE(std::string::npos, visible.front().find("s_v=" + response.committed_snapshot_version()));
}

TEST_F(CacheManagerTest, TestReportEventDeltaBeforeExplicitRegisterSucceedsInSameRequest) {
    const std::string host = "192.168.10.50:8080";
    const int64_t key = 94'436;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);

    auto request = MakeAddRequest(host, key, "delta_before_register");
    auto *register_event = request.add_events();
    register_event->set_event_type(proto::meta::EVENT_NODE_REGISTER);
    register_event->mutable_node_register()->add_mediums("mem");
    auto *heartbeat_event = request.add_events();
    heartbeat_event->set_event_type(proto::meta::EVENT_HEARTBEAT);
    (*heartbeat_event->mutable_heartbeat()->mutable_system_status())["phase"] = "boot";

    const auto [ec, response] = CallReportEvent(request, "delta_before_register_same_request");
    ASSERT_EQ(EC_OK, ec);
    EXPECT_EQ(proto::meta::OK, response.header().status().code());
    EXPECT_EQ(0, response.item_results_size());
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(response.committed_snapshot_version()));
    EXPECT_TRUE(response.snapshot_required());
    EXPECT_TRUE(event_backend->IsNodeRegistered("test_instance", host));
    EXPECT_TRUE(event_backend->IsNodeAvailable("test_instance", host));
    const auto visible = QueryEventReportUris({key});
    ASSERT_EQ(1u, visible.size());
    EXPECT_NE(std::string::npos, visible.front().find("source=delta_before_register"));
    EXPECT_NE(std::string::npos, visible.front().find("s_v=" + response.committed_snapshot_version()));
}

TEST_F(CacheManagerTest, TestReportEventAdmissionFailurePropagatesToLaterRelatedMutation) {
    const std::string host = "192.168.10.81:8080";
    const int64_t key = 94'481;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));
    ASSERT_EQ(EC_OK, event_backend->UnregisterNode("test_instance", host));

    auto request = MakeAddRequest(host, key, "must_be_deleted_after_retry");
    auto *register_event = request.add_events();
    register_event->set_event_type(proto::meta::EVENT_NODE_REGISTER);
    register_event->mutable_node_register()->add_mediums("mem");
    auto *delete_event = request.add_events();
    delete_event->set_event_type(proto::meta::EVENT_BLOCK_DELETE);
    delete_event->mutable_block_delete()->set_block_key(std::to_string(key));
    delete_event->mutable_block_delete()->set_medium("mem");
    delete_event->mutable_block_delete()->add_spec_names("tp0");

    const auto [ec, response] = CallReportEvent(request, "admission_failure_dependency_closure");
    EXPECT_EQ(EC_PARTIAL_OK, ec);
    EXPECT_EQ(proto::meta::NODE_NOT_REGISTERED, response.header().status().code());
    ASSERT_EQ(3, response.item_results_size());
    EXPECT_EQ(proto::meta::NODE_NOT_REGISTERED, response.item_results(0));
    EXPECT_EQ(proto::meta::OK, response.item_results(1));
    // The DELETE physically succeeded, but it shares the retry dependency
    // group with the earlier failed ADD. Returning success here would let a
    // caller retry only ADD and reverse the request's last-operation-wins
    // result.
    EXPECT_EQ(proto::meta::NODE_NOT_REGISTERED, response.item_results(2));
    EXPECT_TRUE(QueryEventReportUris({key}).empty());

    proto::meta::ReportEventRequest retry = request;
    retry.clear_events();
    *retry.add_events() = request.events(0);
    *retry.add_events() = request.events(2);
    const auto [retry_ec, retry_response] = CallReportEvent(retry, "admission_failure_dependency_retry");
    EXPECT_EQ(EC_OK, retry_ec);
    EXPECT_EQ(0, retry_response.item_results_size());
    EXPECT_TRUE(QueryEventReportUris({key}).empty());
}

TEST_F(CacheManagerTest, TestReportEventValidatesMultipleRegisterItemsIndependently) {
    const std::string host = "192.168.10.74:8080";
    const int64_t key = 94'476;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);

    auto request = MakeAddRequest(host, key, "valid_register_survives_invalid_sibling");
    const auto add_event = request.events(0);
    request.clear_events();
    auto *valid_register = request.add_events();
    valid_register->set_event_type(proto::meta::EVENT_NODE_REGISTER);
    valid_register->mutable_node_register()->add_mediums("mem");
    auto *invalid_register = request.add_events();
    invalid_register->set_event_type(proto::meta::EVENT_NODE_REGISTER);
    invalid_register->mutable_node_register()->add_mediums("bad#medium");
    *request.add_events() = add_event;

    const auto [ec, response] = CallReportEvent(request, "multiple_register_item_validation");
    EXPECT_EQ(EC_PARTIAL_OK, ec);
    EXPECT_EQ(proto::meta::INVALID_ARGUMENT, response.header().status().code());
    ASSERT_EQ(3, response.item_results_size());
    EXPECT_EQ(proto::meta::OK, response.item_results(0));
    EXPECT_EQ(proto::meta::INVALID_ARGUMENT, response.item_results(1));
    EXPECT_EQ(proto::meta::OK, response.item_results(2));
    EXPECT_TRUE(event_backend->IsNodeRegistered("test_instance", host));
    ASSERT_EQ(1u, QueryEventReportUris({key}).size());
}

TEST_F(CacheManagerTest, TestReportEventCoalescesMultipleValidRegistersIntoOneLifecycle) {
    const std::string host = "192.168.10.82:8080";
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);

    proto::meta::ReportEventRequest request;
    request.set_instance_id("test_instance");
    request.set_host_ip_port(host);
    request.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);
    auto *mem_register = request.add_events();
    mem_register->set_event_type(proto::meta::EVENT_NODE_REGISTER);
    mem_register->mutable_node_register()->add_mediums("mem");
    auto *disk_register = request.add_events();
    disk_register->set_event_type(proto::meta::EVENT_NODE_REGISTER);
    disk_register->mutable_node_register()->add_mediums("disk");
    disk_register->mutable_node_register()->add_mediums("mem");

    const auto [ec, response] = CallReportEvent(request, "multiple_valid_registers_one_lifecycle");
    ASSERT_EQ(EC_OK, ec);
    EXPECT_EQ(proto::meta::OK, response.header().status().code());
    EXPECT_EQ(0, response.item_results_size());
    EXPECT_EQ(1u, event_backend->GetNodeGeneration("test_instance", host));

    const auto [retry_ec, retry_response] = CallReportEvent(request, "multiple_valid_registers_next_request");
    ASSERT_EQ(EC_OK, retry_ec);
    EXPECT_EQ(0, retry_response.item_results_size());
    EXPECT_EQ(2u, event_backend->GetNodeGeneration("test_instance", host));
}

TEST_F(CacheManagerTest, TestReportEventDisabledBackendRejectsReportsAndHidesExistingLocations) {
    const std::string host = "192.168.10.75:8080";
    const int64_t baseline_key = 94'477;
    const int64_t rejected_key = 94'478;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK,
              CallReportEvent(MakeAddRequest(host, baseline_key, "before_disable"), "disable_backend_baseline").first);
    ASSERT_EQ(1u, QueryEventReportUris({baseline_key}).size());

    event_backend->SetAvailable(false);
    EXPECT_TRUE(QueryEventReportUris({baseline_key}).empty());
    const auto [rejected_ec, rejected_response] =
        CallReportEvent(MakeAddRequest(host, rejected_key, "must_not_write"), "disable_backend_reject_report");
    EXPECT_EQ(EC_INSTANCE_NOT_EXIST, rejected_ec);
    EXPECT_EQ(proto::meta::INSTANCE_NOT_EXIST, rejected_response.header().status().code());
    EXPECT_TRUE(QueryRawEventReportUris(rejected_key).empty());

    event_backend->SetAvailable(true);
    ASSERT_EQ(1u, QueryEventReportUris({baseline_key}).size());
}

TEST_F(CacheManagerTest, TestHostCleanupCannotCrossEventBackendIncarnations) {
    const std::string host = "192.168.10.76:8080";
    const int64_t key = 94'479;
    auto old_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, old_backend);
    ASSERT_EQ(EC_OK, CallReportEvent(MakeAddRequest(host, key, "old_incarnation"), "old_incarnation_add").first);
    const uint64_t old_generation = old_backend->GetNodeGeneration("test_instance", host);
    ASSERT_NE(0u, old_generation);
    ASSERT_EQ(EC_OK, old_backend->Close());

    auto new_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, new_backend);
    ASSERT_EQ(EC_OK, CallReportEvent(MakeAddRequest(host, key, "new_incarnation"), "new_incarnation_add").first);
    ASSERT_EQ(old_generation, new_backend->GetNodeGeneration("test_instance", host));

    cache_manager_->CleanupHostLocations(
        "test_instance", host, old_generation, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, old_backend);
    const auto uris = QueryRawEventReportUris(key);
    ASSERT_EQ(1u, uris.size());
    EXPECT_NE(std::string::npos, uris.front().find("source=new_incarnation"));
}

TEST_F(CacheManagerTest, TestHostCleanupUsesTheBackendThatCurrentlyWinsCandidateRouting) {
    const std::string host = "192.168.10.77:8080";
    const int64_t key = 94'480;
    auto old_backend = InstallEventReportBackend("event_report_old_candidate");
    ASSERT_NE(nullptr, old_backend);
    ASSERT_EQ(EC_OK, CallReportEvent(MakeAddRequest(host, key, "old_candidate"), "old_candidate_add").first);
    const uint64_t old_generation = old_backend->GetNodeGeneration("test_instance", host);
    ASSERT_NE(0u, old_generation);

    auto current_backend = InstallEventReportBackend("event_report_current_candidate");
    ASSERT_NE(nullptr, current_backend);
    const std::string group_name = registry_manager_->GetInstanceGroupName("test_instance");
    registry_manager_->instance_group_configs_.at(group_name)
        ->set_event_report_storage_candidates({"event_report_current_candidate", "event_report_old_candidate"});
    ASSERT_EQ(EC_OK, CallReportEvent(MakeAddRequest(host, key, "current_candidate"), "current_candidate_add").first);
    ASSERT_EQ(old_generation, current_backend->GetNodeGeneration("test_instance", host));

    cache_manager_->CleanupHostLocations(
        "test_instance", host, old_generation, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, old_backend);
    const auto uris = QueryRawEventReportUris(key);
    ASSERT_EQ(1u, uris.size());
    EXPECT_NE(std::string::npos, uris.front().find("source=current_candidate"));
}

TEST_F(CacheManagerTest, TestSnapshotCleanupCannotCrossBackendReplacementDuringScan) {
    const std::string host = "192.168.10.78:8080";
    const int64_t key = 94'482;
    auto old_backend = InstallEventReportBackend();
    auto *meta_backend = InstallControllableMetaBackend();
    ASSERT_NE(nullptr, old_backend);
    ASSERT_NE(nullptr, meta_backend);

    const auto [baseline_ec, baseline] =
        CallReportEvent(MakeAddRequest(host, key, "old_snapshot"), "old_snapshot_for_cleanup");
    ASSERT_EQ(EC_OK, baseline_ec);
    const ReporterSnapshotKey reporter_key{"test_instance", host};
    const uint64_t cleanup_generation = old_backend->GetNodeGeneration("test_instance", host);

    std::string cleanup_version;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, old_backend->BeginSnapshot(reporter_key, cleanup_version, retry_after_ms));
    ASSERT_NE(baseline.committed_snapshot_version(), cleanup_version);
    ASSERT_TRUE(old_backend->CommitSnapshotVersion(reporter_key, cleanup_version));
    const uint64_t cleanup_epoch = old_backend->GetSnapshotAttemptEpoch(reporter_key);

    meta_backend->BlockNextLocationRead();
    auto cleanup = std::async(std::launch::async, [&] {
        return cache_manager_->CleanupStaleSnapshotLocations(reporter_key,
                                                             cleanup_version,
                                                             DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                                                             old_backend,
                                                             cleanup_epoch,
                                                             cleanup_generation);
    });
    ASSERT_TRUE(meta_backend->WaitUntilLocationReadEntered(std::chrono::seconds(2)));

    ASSERT_EQ(EC_OK, old_backend->Close());
    auto new_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, new_backend);
    ASSERT_EQ(EC_OK, CallReportEvent(MakeAddRequest(host, key, "new_backend_value"), "new_backend_value_add").first);

    meta_backend->ReleaseLocationRead();
    ASSERT_EQ(std::future_status::ready, cleanup.wait_for(std::chrono::seconds(2)));
    EXPECT_EQ(EC_OK, cleanup.get());
    const auto uris = QueryRawEventReportUris(key);
    ASSERT_EQ(1u, uris.size());
    EXPECT_NE(std::string::npos, uris.front().find("source=new_backend_value"));
}

TEST_F(CacheManagerTest, TestReportEventInvalidFirstDeltaDoesNotCreateVersionButPartialBatchDoes) {
    const std::string host = "192.168.10.49:8080";
    const int64_t invalid_key = 94'434;
    const int64_t valid_key = 94'435;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);

    auto invalid_request = MakeAddRequest(host, invalid_key, "invalid_without_specs");
    invalid_request.mutable_events(0)->mutable_block_add()->clear_specs();
    const auto [invalid_ec, invalid_response] =
        CallReportEvent(invalid_request, "invalid_first_delta_without_snapshot");
    ASSERT_EQ(EC_PARTIAL_OK, invalid_ec);
    EXPECT_EQ(proto::meta::INVALID_ARGUMENT, invalid_response.header().status().code());
    ASSERT_EQ(1, invalid_response.item_results_size());
    EXPECT_EQ(proto::meta::INVALID_ARGUMENT, invalid_response.item_results(0));
    EXPECT_TRUE(invalid_response.committed_snapshot_version().empty());
    EXPECT_TRUE(invalid_response.snapshot_required());
    EXPECT_TRUE(event_backend->GetSnapshotVersion({"test_instance", host}).empty());
    EXPECT_FALSE(event_backend->IsNodeRegistered("test_instance", host));
    EXPECT_TRUE(QueryEventReportUris({invalid_key}).empty());

    auto partial_request = invalid_request;
    *partial_request.add_events() = MakeAddRequest(host, valid_key, "valid_in_partial_first_delta").events(0);
    const auto [partial_ec, partial_response] =
        CallReportEvent(partial_request, "partial_first_delta_without_snapshot");
    ASSERT_EQ(EC_PARTIAL_OK, partial_ec);
    EXPECT_EQ(proto::meta::INVALID_ARGUMENT, partial_response.header().status().code());
    ASSERT_EQ(2, partial_response.item_results_size());
    EXPECT_EQ(proto::meta::INVALID_ARGUMENT, partial_response.item_results(0));
    EXPECT_EQ(proto::meta::OK, partial_response.item_results(1));
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(partial_response.committed_snapshot_version()));
    EXPECT_TRUE(partial_response.snapshot_required());
    EXPECT_EQ(partial_response.committed_snapshot_version(),
              event_backend->GetSnapshotVersion({"test_instance", host}));
    EXPECT_TRUE(event_backend->IsNodeRegistered("test_instance", host));

    EXPECT_TRUE(QueryEventReportUris({invalid_key}).empty());
    const auto visible = QueryEventReportUris({valid_key});
    ASSERT_EQ(1u, visible.size());
    EXPECT_NE(std::string::npos, visible.front().find("source=valid_in_partial_first_delta"));
    EXPECT_NE(std::string::npos, visible.front().find("s_v=" + partial_response.committed_snapshot_version()));
}

TEST_F(CacheManagerTest, TestReportEventFirstDeleteWithoutSnapshotCreatesReusableVersion) {
    const std::string host = "192.168.10.46:8080";
    const int64_t key = 94'430;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);

    auto delete_request = MakeAddRequest(host, key, "placeholder");
    delete_request.clear_events();
    auto *delete_event = delete_request.add_events();
    delete_event->set_event_type(proto::meta::EVENT_BLOCK_DELETE);
    delete_event->mutable_block_delete()->set_block_key(std::to_string(key));
    delete_event->mutable_block_delete()->set_medium("mem");
    const std::string missing_name = "first_delete_unseen_spec";
    delete_event->mutable_block_delete()->add_spec_names(missing_name);

    uint32_t name_id = 0;
    ASSERT_FALSE(SpecNameTable::Default().TryFind(missing_name, name_id));
    const auto [delete_ec, delete_response] = CallReportEvent(delete_request, "first_delete_without_snapshot");
    ASSERT_EQ(EC_OK, delete_ec);
    EXPECT_FALSE(SpecNameTable::Default().TryFind(missing_name, name_id));
    const std::string version = delete_response.committed_snapshot_version();
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(version));
    EXPECT_TRUE(delete_response.snapshot_required());
    EXPECT_TRUE(event_backend->IsNodeRegistered("test_instance", host));
    EXPECT_TRUE(QueryEventReportUris({key}).empty());

    const auto [add_ec, add_response] =
        CallReportEvent(MakeAddRequest(host, key, "after_first_delete"), "delta_after_first_delete");
    ASSERT_EQ(EC_OK, add_ec);
    EXPECT_EQ(version, add_response.committed_snapshot_version());
    const auto visible = QueryEventReportUris({key});
    ASSERT_EQ(1u, visible.size());
    EXPECT_NE(std::string::npos, visible.front().find("source=after_first_delete"));
    EXPECT_NE(std::string::npos, visible.front().find("s_v=" + version));
}

TEST_F(CacheManagerTest, TestReportEventMissingBlockDeletesRemainSuccessfulAsOneBatch) {
    const std::string host = "192.168.10.51:8080";
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

    auto request = MakeAddRequest(host, 94'437, "placeholder");
    request.clear_events();
    for (const int64_t key : {94'437, 94'438, 94'439}) {
        auto *delete_event = request.add_events();
        delete_event->set_event_type(proto::meta::EVENT_BLOCK_DELETE);
        delete_event->mutable_block_delete()->set_block_key(std::to_string(key));
        delete_event->mutable_block_delete()->set_medium("mem");
        delete_event->mutable_block_delete()->add_spec_names("tp0");
    }

    const auto [ec, response] = CallReportEvent(request, "missing_block_delete_batch");
    ASSERT_EQ(EC_OK, ec);
    EXPECT_EQ(proto::meta::OK, response.header().status().code());
    EXPECT_EQ(0, response.item_results_size());
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(response.committed_snapshot_version()));
    EXPECT_TRUE(response.snapshot_required());
    EXPECT_TRUE(QueryEventReportUris({94'437, 94'438, 94'439}).empty());
}

TEST_F(CacheManagerTest, TestReportEventLargeDeltaBatchAcrossRepeatedMediums) {
    const std::string host = "192.168.10.56:8080";
    constexpr int64_t first_key = 95'000;
    constexpr size_t event_count = 512;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);

    auto request = MakeAddRequest(host, first_key, "batch_0");
    for (size_t i = 1; i < event_count; ++i) {
        auto event_request = MakeAddRequest(host, first_key + static_cast<int64_t>(i), "batch_" + std::to_string(i));
        if (i % 2 != 0) {
            event_request.mutable_events(0)->mutable_block_add()->set_medium("disk");
            event_request.mutable_events(0)->mutable_block_add()->mutable_specs(0)->set_uri(
                "event_report://" + host + "/disk?source=batch_" + std::to_string(i));
        }
        *request.add_events() = event_request.events(0);
    }

    const auto [ec, response] = CallReportEvent(request, "large_repeated_medium_delta_batch");
    ASSERT_EQ(EC_OK, ec);
    EXPECT_EQ(proto::meta::OK, response.header().status().code());
    EXPECT_EQ(0, response.item_results_size());
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(response.committed_snapshot_version()));
    EXPECT_TRUE(response.snapshot_required());

    const auto visible = QueryEventReportUris({first_key,
                                               first_key + static_cast<int64_t>(event_count / 2),
                                               first_key + static_cast<int64_t>(event_count - 1)});
    ASSERT_EQ(3u, visible.size());
    EXPECT_TRUE(std::any_of(visible.begin(), visible.end(), [](const auto &uri) {
        return uri.find("source=batch_0") != std::string::npos;
    }));
    EXPECT_TRUE(std::any_of(visible.begin(), visible.end(), [](const auto &uri) {
        return uri.find("source=batch_256") != std::string::npos;
    }));
    EXPECT_TRUE(std::any_of(visible.begin(), visible.end(), [](const auto &uri) {
        return uri.find("source=batch_511") != std::string::npos;
    }));
}

TEST_F(CacheManagerTest, TestReportEventRestartKeepsHistoricalCacheAndAcceptsDeltaWithoutSnapshot) {
    const std::string host = "192.168.10.47:8080";
    const int64_t historical_key = 94'431;
    const int64_t realtime_key = 94'432;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

    const auto [before_ec, before] =
        CallReportEvent(MakeAddRequest(host, historical_key, "before_restart"), "delta_before_restart");
    ASSERT_EQ(EC_OK, before_ec);
    const std::string previous_v = before.committed_snapshot_version();
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(previous_v));
    ASSERT_EQ(1u, QueryEventReportUris({historical_key}).size());

    const StorageConfig storage_config = event_backend->GetStorageConfig();
    ASSERT_EQ(EC_OK, event_backend->Close());
    // A process/configuration restart creates a fresh backend incarnation. A
    // closed object deliberately cannot be reopened because queued callbacks
    // and lifecycle fences are scoped to exactly one incarnation.
    event_backend = std::make_shared<EventReportBackend>(metrics_registry_);
    ASSERT_EQ(EC_OK, event_backend->Open(storage_config, "delta_only_restart"));
    event_backend->SetSnapshotMinIntervalMsForTest(0);
    registry_manager_->data_storage_manager_->storage_map_[storage_config.global_unique_name()] = event_backend;
    EXPECT_TRUE(event_backend->GetSnapshotVersion({"test_instance", host}).empty());
    EXPECT_TRUE(QueryEventReportUris({historical_key}).empty());

    const auto [delta_ec, delta] =
        CallReportEvent(MakeAddRequest(host, realtime_key, "after_restart"), "first_delta_after_restart");
    ASSERT_EQ(EC_OK, delta_ec);
    EXPECT_EQ(proto::meta::OK, delta.header().status().code());
    EXPECT_TRUE(delta.snapshot_required());
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(delta.committed_snapshot_version()));
    EXPECT_NE(previous_v, delta.committed_snapshot_version());
    EXPECT_TRUE(event_backend->IsNodeRegistered("test_instance", host));
    EXPECT_TRUE(event_backend->IsNodeAvailable("test_instance", host));

    const int64_t followup_key = 94'433;
    const auto [followup_ec, followup] =
        CallReportEvent(MakeAddRequest(host, followup_key, "second_after_restart"), "second_delta_after_restart");
    ASSERT_EQ(EC_OK, followup_ec);
    EXPECT_FALSE(followup.snapshot_required());
    EXPECT_EQ(delta.committed_snapshot_version(), followup.committed_snapshot_version());

    const auto visible = QueryEventReportUris({historical_key, realtime_key, followup_key});
    ASSERT_EQ(3u, visible.size());
    EXPECT_TRUE(std::any_of(visible.begin(), visible.end(), [](const std::string &uri) {
        return uri.find("source=before_restart") != std::string::npos;
    }));
    EXPECT_TRUE(std::any_of(visible.begin(), visible.end(), [](const std::string &uri) {
        return uri.find("source=after_restart") != std::string::npos;
    }));
    EXPECT_TRUE(std::any_of(visible.begin(), visible.end(), [](const std::string &uri) {
        return uri.find("source=second_after_restart") != std::string::npos;
    }));
}

TEST_F(CacheManagerTest, TestReportEventReadsLegacyVersionAndPreservesUntouchedSpecsOnDelta) {
    const std::string host = "192.168.10.49:8080";
    const int64_t key = 94'435;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    const std::string legacy_uri = "event_report://physical-cache:9600/mem?s_version=00112233445566778899aabbccddeeff";
    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("test_instance");
    ASSERT_NE(nullptr, meta_searcher);
    std::vector<ErrorCode> merge_results;
    ASSERT_EQ(
        EC_OK,
        meta_searcher->BatchMergeLocationSpecs(request_context_.get(),
                                               {key},
                                               {{{event_backend->BuildLocationId("mem", host),
                                                  DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                                                  CacheLocationStatus::CLS_SERVING,
                                                  {LocationSpec("tp0", legacy_uri), LocationSpec("tp1", legacy_uri)}}}},
                                               merge_results));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), merge_results);
    EXPECT_TRUE(QueryEventReportUris({key}).empty());

    proto::meta::ReportEventRequest heartbeat;
    heartbeat.set_instance_id("test_instance");
    heartbeat.set_host_ip_port(host);
    heartbeat.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);
    auto *event = heartbeat.add_events();
    event->set_event_type(proto::meta::EVENT_HEARTBEAT);
    event->mutable_heartbeat();
    const auto [heartbeat_ec, heartbeat_response] = CallReportEvent(heartbeat, "legacy_version_recovery");
    ASSERT_EQ(EC_OK, heartbeat_ec);
    EXPECT_TRUE(heartbeat_response.snapshot_required());
    EXPECT_EQ(2u, QueryEventReportUris({key}).size());

    const auto [delta_ec, delta] = CallReportEvent(MakeAddRequest(host, key, "new_delta"), "legacy_version_delta");
    ASSERT_EQ(EC_OK, delta_ec);
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(delta.committed_snapshot_version()));
    const auto raw = QueryRawEventReportUris(key);
    ASSERT_EQ(2u, raw.size());
    EXPECT_EQ(1, std::count(raw.begin(), raw.end(), legacy_uri));
    EXPECT_EQ(1, std::count_if(raw.begin(), raw.end(), [&](const auto &uri) {
                  return uri.find("s_v=" + delta.committed_snapshot_version()) != std::string::npos &&
                         uri.find("s_version=") == std::string::npos;
              }));
    EXPECT_EQ(2u, QueryEventReportUris({key}).size());

    // A caller cannot inject either internal field through the newly accepted
    // persisted-metadata format.
    auto forged = MakeAddRequest(host, key, "forged");
    forged.mutable_events(0)->mutable_block_add()->mutable_specs(0)->set_uri(legacy_uri);
    const auto [forged_ec, forged_response] = CallReportEvent(forged, "legacy_version_forged_input");
    EXPECT_EQ(EC_PARTIAL_OK, forged_ec);
    EXPECT_EQ(proto::meta::INVALID_ARGUMENT, forged_response.header().status().code());
    EXPECT_EQ(raw, QueryRawEventReportUris(key));

    event_backend->SetNodeUnavailable("test_instance", host);
    EXPECT_TRUE(QueryEventReportUris({key}).empty());
}

TEST_F(CacheManagerTest, TestReportEventRejectsCanonicalDuplicateSnapshotKeysButAllowsDifferentMedia) {
    const std::string host = "192.168.10.33:8080";
    const int64_t key = 9428;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem", "disk"}));
    const auto [baseline_ec, baseline] =
        CallReportEvent(MakeSnapshotRequest(host, {{key, "baseline"}}), "canonical_duplicate_baseline");
    ASSERT_EQ(EC_OK, baseline_ec);
    const std::string baseline_token = baseline.committed_snapshot_version();

    auto make_snapshot_with_keys = [&](const std::string &first_key,
                                       const std::string &first_medium,
                                       const std::string &second_key,
                                       const std::string &second_medium) {
        proto::meta::ReportEventRequest request;
        request.set_instance_id("test_instance");
        request.set_host_ip_port(host);
        request.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);
        auto *snapshot = request.add_events()->mutable_block_snapshot();
        request.mutable_events(0)->set_event_type(proto::meta::EVENT_BLOCK_SNAPSHOT);
        for (const auto &[block_key, medium, spec_name] :
             {std::tuple<std::string, std::string, std::string>{first_key, first_medium, "tp0"},
              std::tuple<std::string, std::string, std::string>{second_key, second_medium, "tp1"}}) {
            auto *block = snapshot->add_blocks();
            block->set_block_key(block_key);
            block->set_medium(medium);
            auto *spec = block->add_specs();
            spec->set_name(spec_name);
            spec->set_uri("event_report://" + host + "/" + medium + "?source=" + spec_name);
        }
        return request;
    };

    const auto [duplicate_ec, duplicate_response] =
        CallReportEvent(make_snapshot_with_keys(std::to_string(key), "mem", "0" + std::to_string(key), "mem"),
                        "canonical_duplicate_snapshot");
    EXPECT_EQ(EC_PARTIAL_OK, duplicate_ec);
    EXPECT_EQ(proto::meta::INVALID_ARGUMENT, duplicate_response.header().status().code());
    EXPECT_EQ(baseline_token, duplicate_response.committed_snapshot_version());
    EXPECT_FALSE(duplicate_response.snapshot_required());
    EXPECT_EQ(baseline_token, event_backend->GetSnapshotVersion({"test_instance", host}));
    const auto visible_after_rejection = QueryEventReportUris({key});
    ASSERT_EQ(1u, visible_after_rejection.size());
    EXPECT_NE(std::string::npos, visible_after_rejection.front().find("source=baseline"));
    EXPECT_EQ(1u, QueryRawEventReportUris(key).size());

    const auto [different_media_ec, different_media_response] =
        CallReportEvent(make_snapshot_with_keys(std::to_string(key), "mem", "0" + std::to_string(key), "disk"),
                        "same_key_different_media_snapshot");
    ASSERT_EQ(EC_OK, different_media_ec);
    const std::string token = different_media_response.committed_snapshot_version();
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(token));
    const auto visible = QueryEventReportUris({key});
    ASSERT_EQ(2u, visible.size());
    for (const auto &uri : visible) {
        EXPECT_NE(std::string::npos, uri.find("s_v=" + token));
    }
}

TEST_F(CacheManagerTest, TestReportEventSnapshotReplacesCompleteSpecSetPerBlock) {
    const std::string host = "192.168.10.34:8080";
    const int64_t key = 9429;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

    auto make_snapshot = [&](const std::vector<std::pair<std::string, std::string>> &spec_sources) {
        proto::meta::ReportEventRequest request;
        request.set_instance_id("test_instance");
        request.set_host_ip_port(host);
        request.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);
        auto *event = request.add_events();
        event->set_event_type(proto::meta::EVENT_BLOCK_SNAPSHOT);
        auto *block = event->mutable_block_snapshot()->add_blocks();
        block->set_block_key(std::to_string(key));
        block->set_medium("mem");
        for (const auto &[spec_name, source] : spec_sources) {
            auto *spec = block->add_specs();
            spec->set_name(spec_name);
            spec->set_uri("event_report://" + host + "/mem?source=" + source);
        }
        return request;
    };

    const auto [baseline_ec, baseline] =
        CallReportEvent(make_snapshot({{"tp0", "old_tp0"}, {"tp1", "old_tp1"}}), "complete_specs_baseline");
    ASSERT_EQ(EC_OK, baseline_ec);
    const std::string baseline_token = baseline.committed_snapshot_version();
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(baseline_token));

    const auto [replace_ec, replacement] =
        CallReportEvent(make_snapshot({{"tp1", "new_tp1"}, {"tp2", "new_tp2"}}), "complete_specs_replace");
    ASSERT_EQ(EC_OK, replace_ec);
    const std::string replacement_token = replacement.committed_snapshot_version();
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(replacement_token));
    EXPECT_NE(baseline_token, replacement_token);

    const auto visible = QueryEventReportUris({key});
    ASSERT_EQ(2u, visible.size());
    bool found_tp1 = false;
    bool found_tp2 = false;
    for (const auto &uri : visible) {
        EXPECT_EQ(std::string::npos, uri.find("source=old_tp0"));
        EXPECT_EQ(std::string::npos, uri.find("source=old_tp1"));
        EXPECT_NE(std::string::npos, uri.find("s_v=" + replacement_token));
        found_tp1 = found_tp1 || uri.find("source=new_tp1") != std::string::npos;
        found_tp2 = found_tp2 || uri.find("source=new_tp2") != std::string::npos;
    }
    EXPECT_TRUE(found_tp1);
    EXPECT_TRUE(found_tp2);
    EXPECT_EQ(2u, QueryRawEventReportUris(key).size());

    const auto instance_info = registry_manager_->GetInstanceInfo(request_context_.get(), "test_instance");
    ASSERT_NE(nullptr, instance_info);
    const auto snapshot_locations = QueryEventReportLocations({key});
    ASSERT_EQ(1u, snapshot_locations.size());
    ASSERT_EQ(1u, snapshot_locations[0].cache_locations_view().size());
    const std::vector<LocationSpecInfo> &spec_infos = instance_info->location_spec_infos();
    for (const CacheLocationView &location : snapshot_locations[0].cache_locations_view()) {
        for (size_t i = 0; i < location.SpecCount(); ++i) {
            const std::string &name = location.SpecName(i);
            const std::vector<LocationSpecInfo>::const_iterator it =
                std::find_if(spec_infos.begin(), spec_infos.end(), [&](const LocationSpecInfo &info) {
                    return info.name() == name;
                });
            ASSERT_NE(spec_infos.end(), it);
            EXPECT_EQ(&SpecNameTable::Default().Resolve(SpecNameTable::Default().Intern(it->name())), &name);
        }
    }

    auto ambiguous_snapshot = make_snapshot({{"tp0", "ambiguous"}, {"tp1", "normal"}});
    auto *ambiguous_block = ambiguous_snapshot.mutable_events(0)->mutable_block_snapshot()->mutable_blocks(0);
    ambiguous_block->set_block_key(std::to_string(key + 1));
    ambiguous_block->mutable_specs(0)->set_uri("p?q://" + host + "/mem?size=1");
    const auto [ambiguous_ec, ambiguous_response] = CallReportEvent(ambiguous_snapshot, "ambiguous_snapshot_uri");
    EXPECT_EQ(EC_PARTIAL_OK, ambiguous_ec);
    EXPECT_EQ(proto::meta::INVALID_ARGUMENT, ambiguous_response.header().status().code());
    EXPECT_EQ(replacement_token, ambiguous_response.committed_snapshot_version());
    EXPECT_EQ(visible, QueryEventReportUris({key}));
    EXPECT_TRUE(QueryRawEventReportUris(key + 1).empty());
}

TEST_F(CacheManagerTest, TestReportEventRateLimitedSnapshotDoesNotApplyPreparedTasks) {
    const std::string host = "192.168.10.88:8080";
    constexpr int64_t key = 9440;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));
    event_backend->SetSnapshotMinIntervalMsForTest(3'600'000);
    const auto [baseline_ec, baseline] =
        CallReportEvent(MakeSnapshotRequest(host, {{key, "baseline"}}), "rate_limit_prepared_baseline");
    ASSERT_EQ(EC_OK, baseline_ec);
    const auto [limited_ec, limited] = CallReportEvent(
        MakeSnapshotRequest(host, {{key + 1, "new"}, {key, "replacement"}}), "rate_limit_prepared_tasks");
    EXPECT_EQ(EC_PARTIAL_OK, limited_ec);
    EXPECT_GT(limited.retry_after_ms(), 0u);
    EXPECT_EQ(baseline.committed_snapshot_version(), limited.committed_snapshot_version());
    EXPECT_TRUE(QueryRawEventReportUris(key + 1).empty());
    const auto raw = QueryRawEventReportUris(key);
    ASSERT_EQ(1u, raw.size());
    EXPECT_NE(std::string::npos, raw.front().find("source=baseline"));
    EXPECT_NE(std::string::npos,
              raw.front().find(std::string(SnapshotUriUtils::kSnapshotVersionParam) + "=" +
                               baseline.committed_snapshot_version()));
}

TEST_F(CacheManagerTest, TestReportEventPreservesCallerProvidedChecksum) {
    const std::string host = "192.168.10.44:8080";
    const int64_t key = 9444;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

    auto get_tp0_checksum = [&]() -> std::optional<std::string> {
        auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("test_instance");
        if (meta_searcher == nullptr) {
            return std::nullopt;
        }
        std::vector<CacheLocationMap> location_maps;
        BlockMask mask;
        if (meta_searcher->BatchGetLocation(request_context_.get(), {key}, mask, location_maps) != EC_OK ||
            location_maps.size() != 1) {
            return std::nullopt;
        }
        for (const auto &[location_id, location] : location_maps[0]) {
            (void)location_id;
            if (location == nullptr || location->type() != DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2) {
                continue;
            }
            for (size_t i = 0; i < location->SpecCount(); ++i) {
                if (location->SpecName(i) == "tp0") {
                    if (location->HasSpecChecksum(i)) {
                        return std::string(location->SpecChecksum(i));
                    }
                    break;
                }
            }
        }
        return std::nullopt;
    };

    auto add = MakeAddRequest(host, key, "checksum_delta");
    auto *add_spec = add.mutable_events(0)->mutable_block_add()->mutable_specs(0);
    add_spec->set_checksum("");
    ASSERT_EQ(EC_OK, CallReportEvent(add, "caller_checksum_delta").first);
    EXPECT_FALSE(get_tp0_checksum().has_value());

    add_spec->set_checksum("0");
    ASSERT_EQ(EC_OK, CallReportEvent(add, "caller_checksum_nonempty").first);
    ASSERT_EQ(std::optional<std::string>("0"), get_tp0_checksum());

    // BLOCK_ADD is a patch. Omitting checksum while refreshing the same spec
    // must keep the existing checksum.
    auto add_without_checksum = MakeAddRequest(host, key, "checksum_delta_refresh");
    ASSERT_EQ(EC_OK, CallReportEvent(add_without_checksum, "caller_checksum_delta_refresh").first);
    const auto preserved_checksum = get_tp0_checksum();
    ASSERT_TRUE(preserved_checksum.has_value());
    EXPECT_EQ("0", *preserved_checksum);

    add_spec->set_checksum("");
    ASSERT_EQ(EC_OK, CallReportEvent(add, "caller_checksum_empty_patch").first);
    EXPECT_EQ(std::optional<std::string>("0"), get_tp0_checksum());

    // The same patch rule also applies while repeated events are folded inside
    // one RPC.  The second ADD updates the URI but must not discard the value
    // supplied by the first ADD before either mutation reaches MetaSearcher.
    auto batched_add = MakeAddRequest(host, key, "checksum_batch_first");
    auto *batched_first_spec = batched_add.mutable_events(0)->mutable_block_add()->mutable_specs(0);
    batched_first_spec->set_checksum("crc64:0000deadbeef");
    *batched_add.add_events() = MakeAddRequest(host, key, "checksum_batch_last").events(0);
    auto *batched_last_spec = batched_add.mutable_events(1)->mutable_block_add()->mutable_specs(0);
    batched_last_spec->set_checksum("");
    ASSERT_EQ(EC_OK, CallReportEvent(batched_add, "caller_checksum_batched_patch").first);
    const auto batched_checksum = get_tp0_checksum();
    ASSERT_TRUE(batched_checksum.has_value());
    EXPECT_EQ("crc64:0000deadbeef", *batched_checksum);
    const auto visible_after_batched_patch = QueryEventReportUris({key});
    ASSERT_EQ(1u, visible_after_batched_patch.size());
    EXPECT_NE(std::string::npos, visible_after_batched_patch.front().find("source=checksum_batch_last"));

    auto snapshot = MakeSnapshotRequest(host, {{key, "checksum_snapshot"}});
    auto *snapshot_spec = snapshot.mutable_events(0)->mutable_block_snapshot()->mutable_blocks(0)->mutable_specs(0);
    snapshot_spec->set_checksum("sha256:abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789");
    ASSERT_EQ(EC_OK, CallReportEvent(snapshot, "caller_checksum_snapshot").first);
    const auto snapshot_checksum = get_tp0_checksum();
    ASSERT_TRUE(snapshot_checksum.has_value());
    EXPECT_EQ("sha256:abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789", *snapshot_checksum);

    // A full snapshot replaces the complete spec state. Empty checksum here
    // is the explicit clearing mechanism, unlike the patch-style ADD above.
    auto clearing_snapshot = MakeSnapshotRequest(host, {{key, "checksum_snapshot_clear"}});
    auto *empty_spec =
        clearing_snapshot.mutable_events(0)->mutable_block_snapshot()->mutable_blocks(0)->mutable_specs(0);
    empty_spec->set_checksum("");
    ASSERT_EQ(EC_OK, CallReportEvent(clearing_snapshot, "caller_checksum_snapshot_clear").first);
    const auto visible_after_clear = QueryEventReportUris({key});
    ASSERT_EQ(1u, visible_after_clear.size());
    EXPECT_NE(std::string::npos, visible_after_clear.front().find("source=checksum_snapshot_clear"));
    EXPECT_FALSE(get_tp0_checksum().has_value());
}

TEST_F(CacheManagerTest, TestReportEventRejectsDuplicatePhysicalSnapshotItemsWithoutStateChange) {
    const std::string host = "192.168.10.35:8080";
    const int64_t key = 9433;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

    const auto [baseline_ec, baseline] =
        CallReportEvent(MakeSnapshotRequest(host, {{key, "baseline"}}), "physical_duplicate_baseline");
    ASSERT_EQ(EC_OK, baseline_ec);
    const std::string baseline_token = baseline.committed_snapshot_version();

    auto duplicate = MakeSnapshotRequest(host, {});
    auto *snapshot = duplicate.mutable_events(0)->mutable_block_snapshot();
    for (int i = 0; i < 2; ++i) {
        auto *block = snapshot->add_blocks();
        block->set_block_key(std::to_string(key));
        block->set_medium("mem");
        auto *spec = block->add_specs();
        spec->set_name("tp0");
        spec->set_uri("event_report://" + host + "/mem?source=physical_duplicate");
    }

    const auto [duplicate_ec, duplicate_response] = CallReportEvent(duplicate, "physical_duplicate_snapshot");
    EXPECT_EQ(EC_PARTIAL_OK, duplicate_ec);
    EXPECT_EQ(proto::meta::INVALID_ARGUMENT, duplicate_response.header().status().code());
    ASSERT_EQ(1, duplicate_response.item_results_size());
    EXPECT_EQ(proto::meta::INVALID_ARGUMENT, duplicate_response.item_results(0));
    EXPECT_EQ(baseline_token, duplicate_response.committed_snapshot_version());
    EXPECT_FALSE(duplicate_response.snapshot_required());
    EXPECT_EQ(baseline_token, event_backend->GetSnapshotVersion({"test_instance", host}));

    const auto visible_after_rejection = QueryEventReportUris({key});
    ASSERT_EQ(1u, visible_after_rejection.size());
    EXPECT_NE(std::string::npos, visible_after_rejection.front().find("source=baseline"));
    EXPECT_NE(std::string::npos, visible_after_rejection.front().find("s_v=" + baseline_token));
    EXPECT_EQ(1u, QueryRawEventReportUris(key).size());

    const auto [retry_ec, retry] =
        CallReportEvent(MakeSnapshotRequest(host, {{key, "deduplicated"}}), "physical_duplicate_retry");
    ASSERT_EQ(EC_OK, retry_ec);
    EXPECT_NE(baseline_token, retry.committed_snapshot_version());
    const auto visible_after_retry = QueryEventReportUris({key});
    ASSERT_EQ(1u, visible_after_retry.size());
    EXPECT_NE(std::string::npos, visible_after_retry.front().find("source=deduplicated"));
}

TEST_F(CacheManagerTest, TestReportEventRejectsDuplicateSpecNamesWithinSnapshotBlock) {
    const std::string host = "192.168.10.36:8080";
    const int64_t key = 9434;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

    const auto [baseline_ec, baseline] =
        CallReportEvent(MakeSnapshotRequest(host, {{key, "baseline"}}), "duplicate_spec_baseline");
    ASSERT_EQ(EC_OK, baseline_ec);
    const std::string baseline_token = baseline.committed_snapshot_version();

    for (const bool same_uri : {true, false}) {
        SCOPED_TRACE(same_uri ? "same spec name and URI" : "same spec name with conflicting URIs");
        auto duplicate = MakeSnapshotRequest(host, {});
        auto *block = duplicate.mutable_events(0)->mutable_block_snapshot()->add_blocks();
        block->set_block_key(std::to_string(key));
        block->set_medium("mem");
        for (int i = 0; i < 2; ++i) {
            auto *spec = block->add_specs();
            spec->set_name("tp0");
            const std::string source = same_uri || i == 0 ? "duplicate_a" : "duplicate_b";
            spec->set_uri("event_report://" + host + "/mem?source=" + source);
        }

        const auto [duplicate_ec, duplicate_response] =
            CallReportEvent(duplicate, same_uri ? "duplicate_spec_same_uri" : "duplicate_spec_conflicting_uri");
        EXPECT_EQ(EC_PARTIAL_OK, duplicate_ec);
        EXPECT_EQ(proto::meta::INVALID_ARGUMENT, duplicate_response.header().status().code());
        EXPECT_EQ(baseline_token, duplicate_response.committed_snapshot_version());
        EXPECT_FALSE(duplicate_response.snapshot_required());
        EXPECT_EQ(baseline_token, event_backend->GetSnapshotVersion({"test_instance", host}));
        EXPECT_EQ(1u, QueryRawEventReportUris(key).size());
    }

    const auto visible = QueryEventReportUris({key});
    ASSERT_EQ(1u, visible.size());
    EXPECT_NE(std::string::npos, visible.front().find("source=baseline"));
    EXPECT_NE(std::string::npos, visible.front().find("s_v=" + baseline_token));
}

TEST_F(CacheManagerTest, TestReportEventStoresSameSpecAcrossMediaAndDeduplicatesQueryByName) {
    const std::string host = "192.168.10.37:8080";
    const int64_t key = 9435;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem", "disk"}));

    auto snapshot_request = MakeSnapshotRequest(host, {});
    auto *snapshot = snapshot_request.mutable_events(0)->mutable_block_snapshot();
    for (const auto &medium : {"mem", "disk"}) {
        auto *block = snapshot->add_blocks();
        block->set_block_key(std::to_string(key));
        block->set_medium(medium);
        auto *spec = block->add_specs();
        spec->set_name("tp0");
        spec->set_uri("event_report://" + host + "/" + medium + "?source=" + medium);
    }

    const auto [snapshot_ec, response] = CallReportEvent(snapshot_request, "same_key_spec_across_media");
    ASSERT_EQ(EC_OK, snapshot_ec);
    const std::string token = response.committed_snapshot_version();
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(token));

    const auto raw = QueryRawEventReportUris(key);
    ASSERT_EQ(2u, raw.size());
    bool stored_mem = false;
    bool stored_disk = false;
    for (const auto &uri : raw) {
        EXPECT_NE(std::string::npos, uri.find("s_v=" + token));
        stored_mem = stored_mem || uri.find("/mem?") != std::string::npos;
        stored_disk = stored_disk || uri.find("/disk?") != std::string::npos;
    }
    EXPECT_TRUE(stored_mem);
    EXPECT_TRUE(stored_disk);

    // The query path merges locations from the same backend and exposes one
    // value per spec name. The two media are alternative physical copies, not
    // two logical tp0 components.
    const auto visible = QueryEventReportUris({key});
    ASSERT_EQ(1u, visible.size());
    EXPECT_NE(std::string::npos, visible.front().find("s_v=" + token));
    EXPECT_TRUE(visible.front().find("/mem?") != std::string::npos ||
                visible.front().find("/disk?") != std::string::npos);
}

TEST_F(CacheManagerTest, TestReportEventRepeatedPhysicalDeltaUsesSetNotReferenceCountSemantics) {
    const std::string host = "192.168.10.38:8080";
    const int64_t key = 9436;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

    const auto [baseline_ec, baseline] = CallReportEvent(MakeSnapshotRequest(host, {}), "physical_delta_baseline");
    ASSERT_EQ(EC_OK, baseline_ec);
    const std::string token = baseline.committed_snapshot_version();

    const auto [first_add_ec, first_add] =
        CallReportEvent(MakeAddRequest(host, key, "physical_0"), "physical_delta_first_add");
    ASSERT_EQ(EC_OK, first_add_ec);
    EXPECT_EQ(token, first_add.committed_snapshot_version());

    const auto [second_add_ec, second_add] =
        CallReportEvent(MakeAddRequest(host, key, "physical_1"), "physical_delta_second_add");
    ASSERT_EQ(EC_OK, second_add_ec);
    EXPECT_EQ(token, second_add.committed_snapshot_version());
    auto visible = QueryEventReportUris({key});
    ASSERT_EQ(1u, visible.size());
    EXPECT_NE(std::string::npos, visible.front().find("source=physical_1"));
    EXPECT_EQ(1u, QueryRawEventReportUris(key).size());

    auto delete_request = MakeAddRequest(host, key, "unused");
    delete_request.clear_events();
    auto *delete_event = delete_request.add_events();
    delete_event->set_event_type(proto::meta::EVENT_BLOCK_DELETE);
    delete_event->mutable_block_delete()->set_block_key(std::to_string(key));
    delete_event->mutable_block_delete()->set_medium("mem");
    delete_event->mutable_block_delete()->add_spec_names("tp0");
    const auto [delete_ec, deletion] = CallReportEvent(delete_request, "physical_delta_single_delete");
    ASSERT_EQ(EC_OK, delete_ec);
    EXPECT_EQ(token, deletion.committed_snapshot_version());
    EXPECT_TRUE(QueryEventReportUris({key}).empty());
    EXPECT_TRUE(QueryRawEventReportUris(key).empty());
}

TEST_F(CacheManagerTest, TestReportEventSnapshotCommitReclaimsOnlyStaleReporterLocations) {
    const std::string host_a = "192.168.10.4:8080";
    const std::string host_b = "192.168.10.5:8080";
    const int64_t stale_key = 9430;
    const int64_t current_key = 9431;
    const int64_t other_host_key = 9432;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host_a, {"mem"}));
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host_b, {"mem"}));

    const auto [host_a_baseline_ec, host_a_baseline] =
        CallReportEvent(MakeSnapshotRequest(host_a, {{stale_key, "host_a_stale"}, {current_key, "host_a_old_current"}}),
                        "reclaimer_host_a_baseline");
    ASSERT_EQ(EC_OK, host_a_baseline_ec);
    const std::string host_a_old_token = host_a_baseline.committed_snapshot_version();

    const auto [host_b_baseline_ec, host_b_baseline] =
        CallReportEvent(MakeSnapshotRequest(host_b, {{other_host_key, "host_b_current"}}), "reclaimer_host_b_baseline");
    ASSERT_EQ(EC_OK, host_b_baseline_ec);
    const std::string host_b_token = host_b_baseline.committed_snapshot_version();
    ASSERT_NE(host_a_old_token, host_b_token);

    ASSERT_EQ(1u, QueryRawEventReportUris(stale_key).size());
    ASSERT_EQ(1u, QueryRawEventReportUris(current_key).size());
    ASSERT_EQ(1u, QueryRawEventReportUris(other_host_key).size());

    const auto [reconcile_ec, reconcile] = CallReportEvent(
        MakeSnapshotRequest(host_a, {{current_key, "host_a_new_current"}}), "reclaimer_host_a_reconcile");
    ASSERT_EQ(EC_OK, reconcile_ec);
    const std::string host_a_new_token = reconcile.committed_snapshot_version();
    ASSERT_NE(host_a_old_token, host_a_new_token);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (std::chrono::steady_clock::now() < deadline && !QueryRawEventReportUris(stale_key).empty()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    EXPECT_TRUE(QueryRawEventReportUris(stale_key).empty());
    EXPECT_TRUE(QueryEventReportUris({stale_key}).empty());

    // The same cleanup scan must preserve the reporter's current token and
    // every location belonging to a different reporter.
    const auto current_uris = QueryRawEventReportUris(current_key);
    ASSERT_EQ(1u, current_uris.size());
    EXPECT_NE(std::string::npos, current_uris.front().find("source=host_a_new_current"));
    EXPECT_NE(std::string::npos, current_uris.front().find("s_v=" + host_a_new_token));
    const auto other_host_uris = QueryRawEventReportUris(other_host_key);
    ASSERT_EQ(1u, other_host_uris.size());
    EXPECT_NE(std::string::npos, other_host_uris.front().find("source=host_b_current"));
    EXPECT_NE(std::string::npos, other_host_uris.front().find("s_v=" + host_b_token));

    // Re-scanning after the stale location has already gone is idempotent.
    EXPECT_EQ(EC_OK,
              cache_manager_->CleanupStaleSnapshotLocations({"test_instance", host_a},
                                                            host_a_new_token,
                                                            DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                                                            event_backend));
    EXPECT_TRUE(QueryRawEventReportUris(stale_key).empty());
    EXPECT_EQ(1u, QueryRawEventReportUris(current_key).size());
    EXPECT_EQ(1u, QueryRawEventReportUris(other_host_key).size());
}

TEST_F(CacheManagerTest, TestSnapshotCleanupPreservesPostCommitDeltaOnMixedGenerationLocation) {
    const std::string host = "192.168.10.33:8080";
    const int64_t key = 9434;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

    auto baseline_request = MakeSnapshotRequest(host, {});
    auto *block = baseline_request.mutable_events(0)->mutable_block_snapshot()->add_blocks();
    block->set_block_key(std::to_string(key));
    block->set_medium("mem");
    auto *tp0 = block->add_specs();
    tp0->set_name("tp0");
    tp0->set_uri("event_report://" + host + "/mem?source=old_tp0");
    auto *tp1 = block->add_specs();
    tp1->set_name("tp1");
    tp1->set_uri("event_report://" + host + "/mem?source=old_tp1");

    const auto [baseline_ec, baseline] = CallReportEvent(baseline_request, "mixed_generation_baseline");
    ASSERT_EQ(EC_OK, baseline_ec);
    const std::string old_token = baseline.committed_snapshot_version();

    // Publish the next complete generation without touching this block. This
    // models the interval after commit but before the asynchronous cleanup
    // scan has reclaimed an omitted location.
    std::string current_token;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, event_backend->BeginSnapshot({"test_instance", host}, current_token, retry_after_ms));
    ASSERT_NE(old_token, current_token);
    ASSERT_TRUE(event_backend->CommitSnapshotVersion({"test_instance", host}, current_token));

    // A post-commit delta refreshes one spec in the stable location. The other
    // spec legitimately retains its older reconciliation tag.
    const auto [delta_ec, delta] = CallReportEvent(MakeAddRequest(host, key, "new_tp0"), "mixed_generation_delta");
    ASSERT_EQ(EC_OK, delta_ec);
    ASSERT_EQ(current_token, delta.committed_snapshot_version());
    auto before_cleanup = QueryRawEventReportUris(key);
    ASSERT_EQ(2u, before_cleanup.size());

    // Cleanup is location-granular. It must not delete the whole location just
    // because one sibling spec still has the previous generation.
    ASSERT_EQ(
        EC_OK,
        cache_manager_->CleanupStaleSnapshotLocations(
            {"test_instance", host}, current_token, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, event_backend));
    auto cleanup_latency = metrics_registry_->GetMetricsData("event_report.snapshot_cleanup_scan_latency_ms");
    ASSERT_NE(nullptr, cleanup_latency);
    const MetricsTags cleanup_tags = {
        {"instance_id", "test_instance"},
        {"host", host},
        {"type", "event_report_l2"},
    };
    EXPECT_GE(cleanup_latency->GetOrCreateGauge(cleanup_tags).Get(), 0.0);

    const auto after_cleanup = QueryRawEventReportUris(key);
    ASSERT_EQ(2u, after_cleanup.size());
    EXPECT_EQ(1u, std::count_if(after_cleanup.begin(), after_cleanup.end(), [](const std::string &uri) {
                  return uri.find("source=new_tp0") != std::string::npos;
              }));
    EXPECT_EQ(1u, std::count_if(after_cleanup.begin(), after_cleanup.end(), [](const std::string &uri) {
                  return uri.find("source=old_tp1") != std::string::npos;
              }));
    EXPECT_EQ(2u, QueryEventReportUris({key}).size());
}

TEST_F(CacheManagerTest, TestSnapshotCleanupPreservesCurrentDeltaBesideLegacySpec) {
    const std::string host = "192.168.10.32:8080";
    const int64_t key = 9433;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

    std::string current_token;
    ASSERT_EQ(EC_OK, event_backend->BeginDeltaMutation({"test_instance", host}, current_token));
    event_backend->EndDeltaMutation({"test_instance", host});

    std::string current_uri;
    ASSERT_TRUE(SnapshotUriUtils::AddSnapshotVersionToUri(
        "event_report://" + host + "/mem?source=current", current_token, current_uri));
    const std::string legacy_uri = "event_report://" + host + "/mem?source=legacy";

    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("test_instance");
    ASSERT_NE(nullptr, meta_searcher);
    std::vector<ErrorCode> merge_results;
    ASSERT_EQ(EC_OK,
              meta_searcher->BatchMergeLocationSpecs(request_context_.get(),
                                                     {key},
                                                     {{{event_backend->BuildLocationId("mem", host),
                                                        DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                                                        CacheLocationStatus::CLS_SERVING,
                                                        {LocationSpec("tp1", legacy_uri)}}}},
                                                     merge_results));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), merge_results);
    ASSERT_EQ(EC_OK,
              meta_searcher->BatchMergeLocationSpecs(request_context_.get(),
                                                     {key},
                                                     {{{event_backend->BuildLocationId("mem", host),
                                                        DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                                                        CacheLocationStatus::CLS_SERVING,
                                                        {LocationSpec("tp0", current_uri)}}}},
                                                     merge_results));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), merge_results);

    ASSERT_EQ(
        EC_OK,
        cache_manager_->CleanupStaleSnapshotLocations(
            {"test_instance", host}, current_token, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, event_backend));
    EXPECT_EQ(2u, QueryRawEventReportUris(key).size());
    EXPECT_EQ(2u, QueryEventReportUris({key}).size());
}

TEST_F(CacheManagerTest, TestSnapshotCleanupPreservesInFlightStableLocationUntilAbort) {
    const std::string host = "192.168.10.34:8080";
    const int64_t key = 9435;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

    const auto [baseline_ec, baseline] =
        CallReportEvent(MakeSnapshotRequest(host, {{key, "baseline"}}), "cleanup_in_flight_baseline");
    ASSERT_EQ(EC_OK, baseline_ec);
    const std::string committed = baseline.committed_snapshot_version();

    std::string in_flight;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, event_backend->BeginSnapshot({"test_instance", host}, in_flight, retry_after_ms));
    ASSERT_NE(committed, in_flight);
    std::string in_flight_uri;
    ASSERT_TRUE(SnapshotUriUtils::AddSnapshotVersionToUri(
        "event_report://" + host + "/mem?source=in_flight", in_flight, in_flight_uri));

    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("test_instance");
    ASSERT_NE(nullptr, meta_searcher);
    std::vector<ErrorCode> replace_results;
    ASSERT_EQ(EC_OK,
              meta_searcher->BatchReplaceLocationSpecs(request_context_.get(),
                                                       {key},
                                                       {{{event_backend->BuildLocationId("mem", host),
                                                          DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                                                          CacheLocationStatus::CLS_SERVING,
                                                          {LocationSpec("tp0", in_flight_uri)}}}},
                                                       replace_results));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), replace_results);
    ASSERT_EQ(1u, QueryRawEventReportUris(key).size());
    EXPECT_TRUE(QueryEventReportUris({key}).empty());

    ASSERT_EQ(
        EC_OK,
        cache_manager_->CleanupStaleSnapshotLocations(
            {"test_instance", host}, committed, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, event_backend));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    ASSERT_EQ(1u, QueryRawEventReportUris(key).size());

    event_backend->AbortSnapshotVersion({"test_instance", host}, in_flight);
    const auto failed_candidate_visible = QueryEventReportUris({key});
    ASSERT_EQ(1u, failed_candidate_visible.size());
    EXPECT_NE(std::string::npos, failed_candidate_visible.front().find("source=in_flight"));
    ASSERT_EQ(
        EC_OK,
        cache_manager_->CleanupStaleSnapshotLocations(
            {"test_instance", host}, committed, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, event_backend));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (std::chrono::steady_clock::now() < deadline && !QueryRawEventReportUris(key).empty()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    EXPECT_TRUE(QueryRawEventReportUris(key).empty());
}

TEST_F(CacheManagerTest, TestOldSnapshotCleanupDoesNotDeleteLaterAbortedAttemptWrites) {
    const std::string host = "192.168.10.36:8080";
    const int64_t key = 9437;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

    const auto [baseline_ec, baseline] =
        CallReportEvent(MakeSnapshotRequest(host, {{key, "baseline"}}), "cleanup_attempt_epoch_baseline");
    ASSERT_EQ(EC_OK, baseline_ec);
    const ReporterSnapshotKey reporter_key{"test_instance", host};
    const std::string committed = baseline.committed_snapshot_version();
    const uint64_t cleanup_attempt_epoch = event_backend->GetSnapshotAttemptEpoch(reporter_key);
    ASSERT_GT(cleanup_attempt_epoch, 0u);

    std::string failed_attempt;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, event_backend->BeginSnapshot(reporter_key, failed_attempt, retry_after_ms));
    ASSERT_GT(event_backend->GetSnapshotAttemptEpoch(reporter_key), cleanup_attempt_epoch);

    std::string failed_attempt_uri;
    ASSERT_TRUE(SnapshotUriUtils::AddSnapshotVersionToUri(
        "event_report://" + host + "/mem?source=partial_failed_attempt", failed_attempt, failed_attempt_uri));
    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("test_instance");
    ASSERT_NE(nullptr, meta_searcher);
    std::vector<ErrorCode> replace_results;
    ASSERT_EQ(EC_OK,
              meta_searcher->BatchReplaceLocationSpecs(request_context_.get(),
                                                       {key},
                                                       {{{event_backend->BuildLocationId("mem", host),
                                                          DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                                                          CacheLocationStatus::CLS_SERVING,
                                                          {LocationSpec("tp0", failed_attempt_uri)}}}},
                                                       replace_results));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), replace_results);
    event_backend->AbortSnapshotVersion(reporter_key, failed_attempt);

    // The cleanup task belongs to the baseline attempt. Even though the later
    // attempt has aborted and no longer has an in-flight token, its epoch must
    // permanently fence this older cleanup from deleting the partial write.
    ASSERT_EQ(EC_OK,
              cache_manager_->CleanupStaleSnapshotLocations(reporter_key,
                                                            committed,
                                                            DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                                                            event_backend,
                                                            cleanup_attempt_epoch));
    const auto uris = QueryRawEventReportUris(key);
    ASSERT_EQ(1u, uris.size());
    EXPECT_NE(std::string::npos, uris.front().find("source=partial_failed_attempt"));
}

TEST_F(CacheManagerTest, TestSnapshotCleanupCASPreservesLocationRefreshedAfterScan) {
    const std::string host = "192.168.10.35:8080";
    const int64_t key = 9436;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

    const auto [baseline_ec, baseline] =
        CallReportEvent(MakeSnapshotRequest(host, {{key, "baseline"}}), "cleanup_cas_baseline");
    ASSERT_EQ(EC_OK, baseline_ec);
    const std::string baseline_token = baseline.committed_snapshot_version();

    // Publish a new authoritative token without touching this key, leaving the
    // baseline location stale for the cleanup scan below.
    std::string cleanup_token;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, event_backend->BeginSnapshot({"test_instance", host}, cleanup_token, retry_after_ms));
    ASSERT_NE(baseline_token, cleanup_token);
    ASSERT_TRUE(event_backend->CommitSnapshotVersion({"test_instance", host}, cleanup_token));

    std::vector<int64_t> captured_keys;
    std::vector<std::vector<std::string>> captured_location_ids;
    std::vector<std::vector<std::string>> captured_expected_values;
    std::shared_ptr<MetaIndexer> indexer = cache_manager_->meta_indexer_manager()->GetMetaIndexer("test_instance");
    ASSERT_NE(nullptr, indexer);
    MetaSearcher paused_cleanup_searcher(
        indexer,
        [](const CacheLocation &) { return true; },
        [&](const std::vector<int64_t> &keys,
            const std::vector<std::vector<std::string>> &location_ids,
            const std::vector<std::vector<std::string>> &expected_values,
            bool metadata_only) {
            EXPECT_TRUE(metadata_only);
            captured_keys = keys;
            captured_location_ids = location_ids;
            captured_expected_values = expected_values;
        });
    ASSERT_EQ(EC_OK,
              paused_cleanup_searcher.CleanupLocationsByPredicate(
                  request_context_.get(),
                  DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                  1,
                  [&](int64_t block_key, const std::string &location_id, const CacheLocation &location) {
                      if (block_key != key || location_id != event_backend->BuildLocationId("mem", host)) {
                          return false;
                      }
                      SnapshotUriInfo info;
                      return location.SpecCount() == 1 &&
                             SnapshotUriUtils::ParseSnapshotUriInfo(location.SpecUriString(0), info) &&
                             info.version == baseline_token;
                  }));
    ASSERT_EQ((std::vector<int64_t>{key}), captured_keys);
    ASSERT_EQ(1u, captured_location_ids.size());
    ASSERT_EQ(1u, captured_location_ids.front().size());
    ASSERT_EQ(1u, captured_expected_values.size());
    ASSERT_EQ(1u, captured_expected_values.front().size());

    // Before the paused cleanup reaches its conditional delete, the next
    // snapshot refreshes the same stable location with a newer token.
    std::string refreshed_token;
    ASSERT_EQ(EC_OK, event_backend->BeginSnapshot({"test_instance", host}, refreshed_token, retry_after_ms));
    ASSERT_NE(cleanup_token, refreshed_token);
    std::string refreshed_uri;
    ASSERT_TRUE(SnapshotUriUtils::AddSnapshotVersionToUri(
        "event_report://" + host + "/mem?source=refreshed", refreshed_token, refreshed_uri));
    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("test_instance");
    ASSERT_NE(nullptr, meta_searcher);
    std::vector<ErrorCode> replace_results;
    ASSERT_EQ(EC_OK,
              meta_searcher->BatchReplaceLocationSpecs(request_context_.get(),
                                                       {key},
                                                       {{{event_backend->BuildLocationId("mem", host),
                                                          DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                                                          CacheLocationStatus::CLS_SERVING,
                                                          {LocationSpec("tp0", refreshed_uri)}}}},
                                                       replace_results));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), replace_results);
    ASSERT_TRUE(event_backend->CommitSnapshotVersion({"test_instance", host}, refreshed_token));

    CacheLocationDelRequest stale_cleanup_request{
        .instance_id = "test_instance",
        .block_keys = captured_keys,
        .location_ids = captured_location_ids,
        .delay = std::chrono::seconds(0),
        .expected_location_values = captured_expected_values,
        .metadata_only = true,
    };
    const auto cleanup_result = cache_manager_->schedule_plan_executor_->Submit(stale_cleanup_request).get();
    ASSERT_EQ(EC_OK, cleanup_result.status);

    const auto raw_uris = QueryRawEventReportUris(key);
    ASSERT_EQ(1u, raw_uris.size());
    EXPECT_NE(std::string::npos, raw_uris.front().find("source=refreshed"));
    EXPECT_NE(std::string::npos, raw_uris.front().find("s_v=" + refreshed_token));
    ASSERT_EQ(1u, QueryEventReportUris({key}).size());
}

TEST_F(CacheManagerTest, TestReportEventEmptySnapshotCommitsAndReclaimsPreviousBlocks) {
    const std::string host = "192.168.10.6:8080";
    const int64_t key = 9440;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

    const auto [baseline_ec, baseline] =
        CallReportEvent(MakeSnapshotRequest(host, {{key, "baseline"}}), "empty_snapshot_baseline");
    ASSERT_EQ(EC_OK, baseline_ec);
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(baseline.committed_snapshot_version()));
    ASSERT_EQ(1u, QueryEventReportUris({key}).size());

    const auto [empty_ec, empty_snapshot] = CallReportEvent(MakeSnapshotRequest(host, {}), "empty_snapshot_commit");
    ASSERT_EQ(EC_OK, empty_ec);
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(empty_snapshot.committed_snapshot_version()));
    EXPECT_NE(baseline.committed_snapshot_version(), empty_snapshot.committed_snapshot_version());

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (std::chrono::steady_clock::now() < deadline && !QueryRawEventReportUris(key).empty()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    EXPECT_TRUE(QueryRawEventReportUris(key).empty());
    EXPECT_TRUE(QueryEventReportUris({key}).empty());
}

TEST_F(CacheManagerTest, TestSuccessfulSnapshotImmediatelyFencesOmittedOldVersionBeforeCleanup) {
    const std::string host = "192.168.10.60:8080";
    const int64_t old_key = 94'460;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

    const auto [baseline_ec, baseline] =
        CallReportEvent(MakeSnapshotRequest(host, {{old_key, "baseline"}}), "visibility_fence_baseline");
    ASSERT_EQ(EC_OK, baseline_ec);
    ASSERT_EQ(1u, QueryRawEventReportUris(old_key).size());
    ASSERT_EQ(1u, QueryEventReportUris({old_key}).size());

    // Keep the old metadata physically present so this test verifies query
    // fencing rather than the timing of asynchronous cleanup.
    auto saved_executor = cache_manager_->schedule_plan_executor_;
    cache_manager_->schedule_plan_executor_.reset();
    const auto [empty_ec, empty_snapshot] =
        CallReportEvent(MakeSnapshotRequest(host, {}), "visibility_fence_empty_snapshot");
    cache_manager_->schedule_plan_executor_ = std::move(saved_executor);

    ASSERT_EQ(EC_OK, empty_ec);
    ASSERT_NE(baseline.committed_snapshot_version(), empty_snapshot.committed_snapshot_version());
    ASSERT_EQ(1u, QueryRawEventReportUris(old_key).size());
    EXPECT_TRUE(QueryEventReportUris({old_key}).empty());
}

TEST_F(CacheManagerTest, TestGetCheckLocDataExistFunc_EventReportFallbackLookup) {
    // Event report URI hostname is a node IP, not the global_unique_name.
    // The functor should look up the backend via event_report_storage_candidates.
    const std::string instance_id = "my_cluster";
    const std::string instance_group = "my_group";
    const std::string event_report_storage_name = "event_report_" + instance_group;
    const std::string node_host = "192.168.1.100:8080";

    // Register instance so GetInstanceGroupName works
    auto instance_info = std::make_shared<InstanceInfo>(
        "test_quota_group", instance_group, instance_id, 64, createLocationSpecInfos(), createModelDeployment());
    registry_manager_->instance_infos_[instance_id] = instance_info;

    // Create InstanceGroup with event_report_storage_candidates
    auto ig = std::make_shared<InstanceGroup>();
    ig->set_name(instance_group);
    ig->set_storage_candidates({event_report_storage_name});
    ig->set_event_report_storage_candidates({event_report_storage_name});
    ig->set_global_quota_group_name("test_quota_group");
    ig->set_max_instance_count(10);
    ig->set_version(1);
    {
        std::unique_lock lock(registry_manager_->mutex_);
        registry_manager_->instance_group_configs_[instance_group] = ig;
    }

    auto metrics_registry = cache_manager_->metrics_registry_;
    auto event_report_backend = std::make_shared<EventReportBackend>(metrics_registry);

    StorageConfig config;
    config.set_global_unique_name(event_report_storage_name);
    config.set_type(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5);
    auto spec = std::make_shared<EventReportStorageSpec>();
    config.set_storage_spec(spec);
    event_report_backend->Open(config, "test_trace");

    event_report_backend->RegisterNode(instance_id, node_host, {"mem"});

    auto dsm = registry_manager_->data_storage_manager_;
    dsm->storage_map_[event_report_storage_name] = event_report_backend;

    auto func = cache_manager_->GetCheckLocDataExistFunc(instance_id);

    CacheLocation loc;
    loc.set_status(CLS_SERVING);
    loc.set_type(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5);
    loc.set_location_specs({LocationSpec("tp0", "event_report://192.168.1.100:8080/mem?gpu=A100")});
    ASSERT_EQ(func(loc), false);

    dsm->storage_map_.erase(event_report_storage_name);
    std::unique_lock lock(registry_manager_->mutex_);
    registry_manager_->instance_group_configs_.erase(instance_group);
}

TEST_F(CacheManagerTest, TestGetCheckLocDataExistFuncFencesVersionsAfterSuccessfulSnapshot) {
    const std::string host = "192.168.10.35:8080";
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

    const std::string unknown_token = "ffffffff";
    const std::string legacy_uri = "event_report://physical-cache:9600/mem?source=legacy";
    const std::string legacy_version_uri =
        "event_report://physical-cache:9600/mem?s_version=0123456789abcdef0123456789abcdef";
    std::string unknown_uri;
    ASSERT_TRUE(SnapshotUriUtils::AddSnapshotVersionToUri(
        "event_report://physical-cache:9600/mem?source=unknown", unknown_token, unknown_uri));

    CacheLocation location;
    location.set_id(event_backend->BuildLocationId("mem", host));
    location.set_status(CLS_SERVING);
    location.set_type(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2);
    auto check = cache_manager_->GetCheckLocDataExistFunc("test_instance");

    // Before this process has committed a complete snapshot, queries remain
    // soft so restart recovery and realtime-only reporters keep working.
    location.set_location_specs({LocationSpec("tp0", legacy_uri)});
    EXPECT_TRUE(check(location));
    location.set_location_specs({LocationSpec("tp0", unknown_uri)});
    EXPECT_TRUE(check(location));
    location.set_location_specs({LocationSpec("tp0", legacy_version_uri)});
    EXPECT_TRUE(check(location));

    const auto [snapshot_ec, snapshot_response] =
        CallReportEvent(MakeSnapshotRequest(host, {}), "query_filter_baseline");
    ASSERT_EQ(EC_OK, snapshot_ec);
    const std::string token = snapshot_response.committed_snapshot_version();
    std::string current_uri;
    ASSERT_TRUE(SnapshotUriUtils::AddSnapshotVersionToUri(
        "event_report://physical-cache:9600/mem?source=current", token, current_uri));

    location.set_location_specs({LocationSpec("tp0", current_uri), LocationSpec("tp1", current_uri)});
    EXPECT_TRUE(check(location));
    location.set_location_specs({LocationSpec("tp0", current_uri), LocationSpec("tp1", unknown_uri)});
    EXPECT_TRUE(check(location));
    location.set_location_specs({LocationSpec("tp0", current_uri), LocationSpec("tp1", legacy_uri)});
    EXPECT_TRUE(check(location));
    location.set_location_specs({LocationSpec("tp0", current_uri), LocationSpec("tp1", legacy_version_uri)});
    EXPECT_TRUE(check(location));
    location.set_location_specs({LocationSpec("tp0", legacy_version_uri)});
    EXPECT_FALSE(check(location));
    location.set_location_specs({LocationSpec("tp0", legacy_uri)});
    EXPECT_FALSE(check(location));
    location.set_location_specs({LocationSpec("tp0", unknown_uri)});
    EXPECT_FALSE(check(location));
    location.set_location_specs(
        {LocationSpec("tp0", current_uri), LocationSpec("tp1", "event_report://raw/mem?s_v=bad")});
    EXPECT_FALSE(check(location));
    location.set_location_specs({});
    EXPECT_FALSE(check(location));

    // During an admitted snapshot, strict mode continues to recognize only
    // the last committed token. Candidate-only metadata becomes visible on
    // commit, or through soft fallback if the attempt fails.
    const ReporterSnapshotKey reporter_key{"test_instance", host};
    std::string candidate;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, event_backend->BeginSnapshot(reporter_key, candidate, retry_after_ms));
    std::string candidate_uri;
    ASSERT_TRUE(SnapshotUriUtils::AddSnapshotVersionToUri(
        "event_report://physical-cache:9600/mem?source=candidate", candidate, candidate_uri));
    location.set_location_specs({LocationSpec("tp0", current_uri)});
    EXPECT_TRUE(check(location));
    location.set_location_specs({LocationSpec("tp0", candidate_uri)});
    EXPECT_FALSE(check(location));
    location.set_location_specs({LocationSpec("tp0", current_uri), LocationSpec("tp1", candidate_uri)});
    EXPECT_TRUE(check(location));
    location.set_location_specs({LocationSpec("tp0", unknown_uri)});
    EXPECT_FALSE(check(location));

    // An admitted snapshot failure falls back to soft visibility because
    // candidate writes may already have replaced committed metadata in place.
    event_backend->AbortSnapshotVersion(reporter_key, candidate);
    location.set_location_specs({LocationSpec("tp0", legacy_version_uri)});
    EXPECT_TRUE(check(location));
    location.set_location_specs({LocationSpec("tp0", unknown_uri)});
    EXPECT_TRUE(check(location));
    location.set_location_specs({LocationSpec("tp0", legacy_uri)});
    EXPECT_TRUE(check(location));

    // The next successful complete snapshot restores strict visibility and
    // immediately fences every older generation.
    std::string recovered;
    ASSERT_EQ(EC_OK, event_backend->BeginSnapshot(reporter_key, recovered, retry_after_ms));
    ASSERT_TRUE(event_backend->CommitSnapshotVersion(reporter_key, recovered));
    std::string recovered_uri;
    ASSERT_TRUE(SnapshotUriUtils::AddSnapshotVersionToUri(
        "event_report://physical-cache:9600/mem?source=recovered", recovered, recovered_uri));
    location.set_location_specs({LocationSpec("tp0", recovered_uri)});
    EXPECT_TRUE(check(location));
    location.set_location_specs({LocationSpec("tp0", current_uri)});
    EXPECT_FALSE(check(location));
    location.set_location_specs({LocationSpec("tp0", candidate_uri)});
    EXPECT_FALSE(check(location));
    location.set_location_specs({LocationSpec("tp0", unknown_uri)});
    EXPECT_FALSE(check(location));

    event_backend->SetNodeUnavailable("test_instance", host);
    location.set_location_specs({LocationSpec("tp0", recovered_uri)});
    EXPECT_FALSE(check(location));
    ASSERT_EQ(EC_OK, event_backend->OnHeartbeat("test_instance", host, {}));
    EXPECT_TRUE(check(location));
}

TEST_F(CacheManagerTest, TestGetCheckLocDataExistFuncEventReportUriValidationMatrix) {
    const std::string instance_id = "test_instance";
    const std::string host = "192.168.10.37:8080";
    const std::string token = "01234567";
    const std::string upper_token = "ABCDEF01";
    const std::string legacy_token = "0123456789abcdef0123456789ABCDEF";
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode(instance_id, host, {"mem"}));

    CacheLocation location;
    location.set_id(event_backend->BuildLocationId("mem", host));
    location.set_status(CLS_SERVING);
    location.set_type(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2);
    const auto check = cache_manager_->GetCheckLocDataExistFunc(instance_id);

    struct Case {
        const char *name;
        std::vector<std::string> uris;
        bool readable;
    };
    const std::vector<Case> cases{
        {"empty_specs", {}, false},
        {"legacy_without_query", {"event_report://physical-cache:9600/mem"}, true},
        {"legacy_with_other_params", {"event_report://physical-cache:9600/mem?size=4096&offset=0"}, true},
        {"valid_lowercase_version", {"event_report://physical-cache:9600/mem?s_v=" + token}, true},
        {"valid_uppercase_version", {"event_report://physical-cache:9600/mem?s_v=" + upper_token}, true},
        {"valid_legacy_version", {"event_report://physical-cache:9600/mem?s_version=" + legacy_token}, true},
        {"invalid_legacy_version", {"event_report://physical-cache:9600/mem?s_version=01234567"}, false},
        {"duplicate_legacy_version",
         {"event_report://physical-cache:9600/mem?s_version=" + legacy_token + "&s_version=" + legacy_token},
         false},
        {"both_version_fields",
         {"event_report://physical-cache:9600/mem?s_version=" + legacy_token + "&s_v=" + token},
         false},
        {"near_match_param", {"event_report://physical-cache:9600/mem?xs_v=bad&s_v_suffix=bad"}, true},
        {"empty_version", {"event_report://physical-cache:9600/mem?s_v="}, false},
        {"version_without_equals", {"event_report://physical-cache:9600/mem?s_v"}, false},
        {"short_version", {"event_report://physical-cache:9600/mem?s_v=" + std::string(7, 'a')}, false},
        {"long_version", {"event_report://physical-cache:9600/mem?s_v=" + std::string(9, 'a')}, false},
        {"non_hex_version", {"event_report://physical-cache:9600/mem?s_v=0123456g"}, false},
        {"duplicate_same_version", {"event_report://physical-cache:9600/mem?s_v=" + token + "&s_v=" + token}, false},
        {"duplicate_different_version",
         {"event_report://physical-cache:9600/mem?s_v=" + token + "&s_v=" + upper_token},
         false},
        {"invalid_uri", {"not-a-uri"}, false},
        {"invalid_empty_port", {"event_report://physical-cache:/mem"}, false},
        {"invalid_negative_port", {"event_report://physical-cache:-1/mem"}, false},
        {"invalid_text_port", {"event_report://physical-cache:not-a-port/mem"}, false},
        {"invalid_overflow_port", {"event_report://physical-cache:9223372036854775808/mem"}, false},
        {"invalid_userinfo_port", {"event_report://user:secret@physical-cache:not-a-port/mem"}, false},
        {"mixed_versioned_and_legacy",
         {"event_report://physical-cache:9600/mem?s_v=" + token,
          "event_report://physical-cache:9600/mem?source=legacy"},
         true},
        {"mixed_valid_and_malformed",
         {"event_report://physical-cache:9600/mem?s_v=" + token, "event_report://physical-cache:9600/mem?s_v=bad"},
         false},
        {"mixed_valid_and_duplicate",
         {"event_report://physical-cache:9600/mem?s_v=" + token,
          "event_report://physical-cache:9600/mem?s_v=" + token + "&s_v=" + token},
         false},
    };

    for (const auto &test_case : cases) {
        SCOPED_TRACE(test_case.name);
        std::vector<LocationSpec> specs;
        specs.reserve(test_case.uris.size());
        for (size_t i = 0; i < test_case.uris.size(); ++i) {
            specs.emplace_back("tp" + std::to_string(i), test_case.uris[i]);
        }
        location.set_location_specs(std::move(specs));
        EXPECT_EQ(test_case.readable, check(location));
    }

    location.set_location_specs({LocationSpec("tp0", "event_report://physical-cache:9600/mem?s_v=" + token)});
    location.set_id("kvs#event_report_l2#mem");
    EXPECT_FALSE(check(location));
    location.set_id("kvs#event_report_l1p5#mem#" + host);
    EXPECT_FALSE(check(location));
    location.set_id(event_backend->BuildLocationId("mem", "192.168.10.38:8080"));
    EXPECT_FALSE(check(location));
}

TEST_F(CacheManagerTest, TestGetCacheLocationsByBackendEnforcesReporterLifecycleAndBatchOrdering) {
    const std::string host_a = "192.168.10.41:8080";
    const std::string host_b = "192.168.10.42:8080";
    const int64_t current_key = 94'410;
    const int64_t old_key = 94'411;
    const int64_t down_key = 94'412;
    const int64_t missing_key = 94'413;
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host_a, {"mem"}));
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host_b, {"mem"}));

    const auto [first_a_ec, first_a] = CallReportEvent(
        MakeSnapshotRequest(host_a, {{current_key, "a_first"}, {old_key, "a_old"}}), "query_lifecycle_a_first");
    ASSERT_EQ(EC_OK, first_a_ec);
    const std::string first_a_token = first_a.committed_snapshot_version();
    const auto [first_b_ec, first_b] =
        CallReportEvent(MakeSnapshotRequest(host_b, {{down_key, "b_current"}}), "query_lifecycle_b_first");
    ASSERT_EQ(EC_OK, first_b_ec);
    const std::string first_b_token = first_b.committed_snapshot_version();

    auto query_visibility = [&](const std::vector<int64_t> &keys) {
        std::vector<std::vector<std::string>> uris_by_key;
        for (const auto &entry : QueryEventReportLocations(keys)) {
            AppendEventReportUris(entry, uris_by_key.emplace_back());
        }
        return uris_by_key;
    };

    // Positive baseline first: all three committed-token locations are
    // visible through the real GetCacheLocationsByBackend entry point.
    auto visible = query_visibility({current_key, old_key, down_key, missing_key});
    ASSERT_EQ(4u, visible.size());
    ASSERT_EQ(1u, visible[0].size());
    ASSERT_EQ(1u, visible[1].size());
    ASSERT_EQ(1u, visible[2].size());
    EXPECT_TRUE(visible[3].empty());
    EXPECT_NE(std::string::npos, visible[0][0].find("s_v=" + first_a_token));
    EXPECT_NE(std::string::npos, visible[2][0].find("s_v=" + first_b_token));

    // A successful snapshot immediately fences omitted old versions; metadata
    // reclamation remains asynchronous and does not affect query correctness.
    const auto [second_a_ec, second_a] =
        CallReportEvent(MakeSnapshotRequest(host_a, {{current_key, "a_second"}}), "query_lifecycle_a_second");
    ASSERT_EQ(EC_OK, second_a_ec);
    const std::string second_a_token = second_a.committed_snapshot_version();
    ASSERT_NE(first_a_token, second_a_token);
    visible = query_visibility({current_key, old_key, down_key, missing_key});
    ASSERT_EQ(4u, visible.size());
    ASSERT_EQ(1u, visible[0].size());
    EXPECT_TRUE(visible[1].empty());
    ASSERT_EQ(1u, visible[2].size());
    EXPECT_TRUE(visible[3].empty());
    const auto cleanup_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (std::chrono::steady_clock::now() < cleanup_deadline && !QueryRawEventReportUris(old_key).empty()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    ASSERT_TRUE(QueryRawEventReportUris(old_key).empty());
    visible = query_visibility({current_key, old_key, down_key, missing_key});
    ASSERT_EQ(4u, visible.size());
    ASSERT_EQ(1u, visible[0].size());
    EXPECT_TRUE(visible[1].empty());
    ASSERT_EQ(1u, visible[2].size());
    EXPECT_TRUE(visible[3].empty());
    EXPECT_NE(std::string::npos, visible[0][0].find("s_v=" + second_a_token));

    // Only host B is hidden; host A and the batch result ordering are
    // unaffected. Heartbeat recovery restores B's original committed token.
    event_backend->SetNodeUnavailable("test_instance", host_b);
    visible = query_visibility({current_key, old_key, down_key, missing_key});
    ASSERT_EQ(4u, visible.size());
    ASSERT_EQ(1u, visible[0].size());
    EXPECT_TRUE(visible[1].empty());
    EXPECT_TRUE(visible[2].empty());
    EXPECT_TRUE(visible[3].empty());
    ASSERT_EQ(EC_OK, event_backend->OnHeartbeat("test_instance", host_b, {}));
    visible = query_visibility({current_key, old_key, down_key, missing_key});
    ASSERT_EQ(1u, visible[2].size());
    EXPECT_NE(std::string::npos, visible[2][0].find("s_v=" + first_b_token));

    // Same-process unregister creates a tombstone: late events cannot revive
    // the reporter until an explicit REGISTER clears it.
    ASSERT_EQ(EC_OK, event_backend->UnregisterNode("test_instance", host_a));
    visible = query_visibility({current_key, down_key});
    ASSERT_EQ(2u, visible.size());
    EXPECT_TRUE(visible[0].empty());
    ASSERT_EQ(1u, visible[1].size());
    EXPECT_EQ(EC_NODE_NOT_REGISTERED, event_backend->OnHeartbeat("test_instance", host_a, {}));
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host_a, {"mem"}));
    visible = query_visibility({current_key});
    ASSERT_EQ(1u, visible.size());
    ASSERT_EQ(1u, visible[0].size());
    EXPECT_NE(std::string::npos, visible[0][0].find("source=a_second"));

    const auto [delta_ec, delta_response] =
        CallReportEvent(MakeAddRequest(host_a, current_key, "new_lifecycle_delta"), "query_lifecycle_first_delta");
    ASSERT_EQ(EC_OK, delta_ec);
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(delta_response.committed_snapshot_version()));
    EXPECT_NE(second_a_token, delta_response.committed_snapshot_version());
    visible = query_visibility({current_key});
    ASSERT_EQ(1u, visible.size());
    ASSERT_EQ(1u, visible[0].size());
    EXPECT_NE(std::string::npos, visible[0][0].find("source=new_lifecycle_delta"));
    const auto [third_a_ec, third_a] =
        CallReportEvent(MakeSnapshotRequest(host_a, {{current_key, "a_third"}}), "query_lifecycle_a_third");
    ASSERT_EQ(EC_OK, third_a_ec);
    ASSERT_NE(second_a_token, third_a.committed_snapshot_version());
    visible = query_visibility({current_key});
    ASSERT_EQ(1u, visible.size());
    ASSERT_EQ(1u, visible[0].size());
    EXPECT_NE(std::string::npos, visible[0][0].find("source=a_third"));
}

TEST_F(CacheManagerTest, TestGetCheckLocDataExistFunc_EventReportNodeUnavailable) {
    // Start from a known-readable location, then change only node liveness.
    const std::string instance_id = "test_instance";
    const std::string node_host = "192.168.1.200:8080";
    auto event_report_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_report_backend);
    ASSERT_EQ(EC_OK, event_report_backend->RegisterNode(instance_id, node_host, {"mem"}));
    const auto [snapshot_ec, snapshot_response] =
        CallReportEvent(MakeSnapshotRequest(node_host, {}), "unavailable_valid_snapshot");
    ASSERT_EQ(EC_OK, snapshot_ec);
    const std::string token = snapshot_response.committed_snapshot_version();
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(token));

    std::string current_uri;
    ASSERT_TRUE(
        SnapshotUriUtils::AddSnapshotVersionToUri("event_report://physical-cache:9600/mem", token, current_uri));
    auto func = cache_manager_->GetCheckLocDataExistFunc(instance_id);
    CacheLocation loc;
    loc.set_id(event_report_backend->BuildLocationId("mem", node_host));
    loc.set_status(CLS_SERVING);
    loc.set_type(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2);
    loc.set_location_specs({LocationSpec("tp0", current_uri)});

    ASSERT_TRUE(func(loc));
    event_report_backend->SetNodeUnavailable(instance_id, node_host);
    EXPECT_FALSE(func(loc));
    ASSERT_EQ(EC_OK, event_report_backend->OnHeartbeat(instance_id, node_host, {}));
    EXPECT_TRUE(func(loc));
}

TEST_F(CacheManagerTest, TestGetCheckLocDataExistFunc_EventReportNodeUnregistered) {
    const std::string instance_id = "test_instance";
    const std::string node_host = "192.168.1.200:8080";
    auto event_report_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_report_backend);
    ASSERT_EQ(EC_OK, event_report_backend->RegisterNode(instance_id, node_host, {"mem"}));
    const auto [first_snapshot_ec, first_snapshot] =
        CallReportEvent(MakeSnapshotRequest(node_host, {}), "unregistered_valid_snapshot");
    ASSERT_EQ(EC_OK, first_snapshot_ec);
    const std::string first_token = first_snapshot.committed_snapshot_version();
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(first_token));

    std::string first_uri;
    ASSERT_TRUE(
        SnapshotUriUtils::AddSnapshotVersionToUri("event_report://physical-cache:9600/mem", first_token, first_uri));
    auto func = cache_manager_->GetCheckLocDataExistFunc(instance_id);
    CacheLocation loc;
    loc.set_id(event_report_backend->BuildLocationId("mem", node_host));
    loc.set_status(CLS_SERVING);
    loc.set_type(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2);
    loc.set_location_specs({LocationSpec("tp0", first_uri)});
    ASSERT_TRUE(func(loc));

    ASSERT_EQ(EC_OK, event_report_backend->UnregisterNode(instance_id, node_host));
    EXPECT_FALSE(func(loc));

    // Same-process unregister is tombstoned, so only an explicit REGISTER can
    // reuse persisted soft cache metadata. The first delta then establishes
    // a fresh reconciliation generation.
    ASSERT_EQ(EC_NODE_NOT_REGISTERED, event_report_backend->OnHeartbeat(instance_id, node_host, {}));
    ASSERT_EQ(EC_OK, event_report_backend->RegisterNode(instance_id, node_host, {"mem"}));
    EXPECT_TRUE(func(loc));
    std::string committed = "must-be-cleared";
    ASSERT_EQ(EC_OK, event_report_backend->BeginDeltaMutation({instance_id, node_host}, committed));
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(committed));
    EXPECT_NE(first_token, committed);
    event_report_backend->EndDeltaMutation({instance_id, node_host});

    const auto [second_snapshot_ec, second_snapshot] =
        CallReportEvent(MakeSnapshotRequest(node_host, {}), "reregister_new_snapshot");
    ASSERT_EQ(EC_OK, second_snapshot_ec);
    const std::string second_token = second_snapshot.committed_snapshot_version();
    ASSERT_NE(first_token, second_token);
    std::string second_uri;
    ASSERT_TRUE(
        SnapshotUriUtils::AddSnapshotVersionToUri("event_report://physical-cache:9600/mem", second_token, second_uri));
    loc.set_location_specs({LocationSpec("tp0", second_uri)});
    EXPECT_TRUE(func(loc));
    // The successful replacement snapshot restores strict visibility for the
    // new lifecycle, so the old lifecycle's token is fenced immediately.
    loc.set_location_specs({LocationSpec("tp0", first_uri)});
    EXPECT_FALSE(func(loc));
}

TEST_F(CacheManagerTest, TestGetSubmitDelReqFunc_NullExecutor) {
    // when schedule_plan_executor_ is null, calling the functor should
    // not crash
    auto saved = cache_manager_->schedule_plan_executor_;
    cache_manager_->schedule_plan_executor_ = nullptr;

    auto func = cache_manager_->GetSubmitDelReqFunc("test_instance");
    func({1, 2, 3}, {{"loc_a"}, {"loc_b"}, {"loc_c"}}, {}, false);

    cache_manager_->schedule_plan_executor_ = saved;
}

TEST_F(CacheManagerTest, TestGetSubmitDelReqFunc_DeletesLocationMetadata) {
    // end-to-end: write cache entries, then use the del functor to
    // request deletion; verify the location status changes
    auto expected = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    ASSERT_EQ(expected,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               "test_instance",
                                               64,
                                               createLocationSpecInfos(),
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_UNSPECIFIED));

    std::vector<std::int64_t> keys{1001, 1002};
    auto [ec1, start_write_cache_info] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", keys, {}, {}, 100000000);
    ASSERT_EQ(EC_OK, ec1);

    {
        BlockMask block_mask = static_cast<std::size_t>(2);
        auto ec = cache_manager_->FinishWriteCache(
            request_context_.get(), "test_instance", start_write_cache_info.write_session_id(), block_mask);
        ASSERT_EQ(EC_OK, ec);
    }

    // collect location IDs from metadata
    BlockMask block_mask = static_cast<std::size_t>(0);
    std::vector<std::vector<std::string>> loc_ids;
    {
        auto [ec, cache_metas] =
            cache_manager_->GetCacheMeta(request_context_.get(), "test_instance", keys, {}, block_mask, 0);
        ASSERT_EQ(EC_OK, ec);
        const auto &views = cache_metas.cache_locations_view();
        ASSERT_EQ(2u, views.size());
        for (const auto &view : views) {
            std::map<std::string, std::string> meta;
            ASSERT_TRUE(Jsonizable::FromJsonString(cache_metas.metas()[&view - &views[0]], meta));
            ASSERT_EQ(CacheLocation::CacheLocationStatusToString(CacheLocationStatus::CLS_SERVING), meta.at("status"));
            loc_ids.push_back({view.cache_location_.id()});
        }
    }

    // use GetSubmitDelReqFunc to submit a deletion request
    auto del_func = cache_manager_->GetSubmitDelReqFunc("test_instance");
    del_func(keys, loc_ids, {}, false);

    // wait for the async executor to process the request
    std::this_thread::sleep_for(std::chrono::milliseconds(500));

    // verify location statuses changed to DELETING or NOT_FOUND
    {
        auto [ec, cache_metas] =
            cache_manager_->GetCacheMeta(request_context_.get(), "test_instance", keys, {}, block_mask, 0);
        ASSERT_EQ(EC_OK, ec);
        const auto &metas = cache_metas.metas();
        ASSERT_EQ(2u, metas.size());
        for (int i = 0; i < 2; ++i) {
            std::map<std::string, std::string> meta;
            ASSERT_TRUE(Jsonizable::FromJsonString(metas[i], meta));
            auto status = meta.at("status");
            ASSERT_TRUE(status == CacheLocation::CacheLocationStatusToString(CacheLocationStatus::CLS_DELETING) ||
                        status == CacheLocation::CacheLocationStatusToString(CacheLocationStatus::CLS_NOT_FOUND))
                << "expected DELETING or NOT_FOUND, got: " << status;
        }
    }
}

// ---------------------------------------------------------------------
// FilterWriteCache tests: verify the aggressive prune policy feature
// where stale locations (data no longer on storage) are detected via
// MightExist, excluded from the block mask, and submitted for deletion.
// ---------------------------------------------------------------------

TEST_F(CacheManagerTest, TestFilterWriteCache_NoStaleLocations) {
    // baseline: all existing locations have valid data, so behaviour
    // should be the same as before the aggressive prune feature
    auto expected = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    ASSERT_EQ(expected,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               "test_instance",
                                               64,
                                               createLocationSpecInfos(),
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_UNSPECIFIED));

    // write keys {1,2} and finish them as CLS_SERVING
    std::vector<std::int64_t> write_keys{1, 2};
    auto [ec1, swci1] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", write_keys, {}, {}, 100000000);
    ASSERT_EQ(EC_OK, ec1);
    {
        BlockMask bm = static_cast<std::size_t>(2);
        ASSERT_EQ(
            EC_OK,
            cache_manager_->FinishWriteCache(request_context_.get(), "test_instance", swci1.write_session_id(), bm));
    }

    // install interceptor that returns all-true (data exists)
    auto dsm = registry_manager_->data_storage_manager_;
    auto original = dsm->storage_map_["nfs_01"];
    std::atomic<int> might_exist_calls{0};
    std::atomic<size_t> checked_uri_count{0};
    dsm->storage_map_["nfs_01"] = std::make_shared<MightExistInterceptor>(
        original, [&might_exist_calls, &checked_uri_count](const std::vector<std::string_view> &uris) {
            might_exist_calls.fetch_add(1);
            checked_uri_count.fetch_add(uris.size());
            return std::vector<bool>(uris.size(), true);
        });

    // StartWriteCache with {1, 2, 3, 4}; keys 1,2 exist, 3,4 need
    // new writes
    std::vector<std::int64_t> keys{1, 2, 3, 4};
    auto [ec2, swci2] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", keys, {}, {}, 100000000);
    ASSERT_EQ(EC_OK, ec2);

    // contiguous prefix → BlockMaskOffset
    ASSERT_EQ(2u, std::get<BlockMaskOffset>(swci2.block_mask()));
    ASSERT_EQ(2u, swci2.locations().cache_locations_view().size());

    // MightExist should have been batched into 1 call covering both existing CLS_SERVING locations.
    ASSERT_EQ(1, might_exist_calls.load());
    ASSERT_EQ(2u * createLocationSpecInfos().size(), checked_uri_count.load());

    dsm->storage_map_["nfs_01"] = original;
}

TEST_F(CacheManagerTest, TestFilterWriteCache_StaleBreaksPrefix) {
    // one stale location in the middle of what would otherwise be a
    // contiguous prefix; the block mask should become a vector
    auto expected = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    ASSERT_EQ(expected,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               "test_instance",
                                               64,
                                               createLocationSpecInfos(),
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_UNSPECIFIED));

    // This test removes queued executor tasks for direct inspection. Stop the
    // supervisor first so it cannot wait on a packaged task that the test then
    // destroys, which would surface as a nondeterministic broken promise.
    cache_manager_->reclaimer_task_supervisor_->Stop();

    // write keys {1,2,3} and finish as CLS_SERVING
    std::vector<std::int64_t> write_keys{1, 2, 3};
    auto [ec1, swci1] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", write_keys, {}, {}, 100000000);
    ASSERT_EQ(EC_OK, ec1);
    {
        BlockMask bm = static_cast<std::size_t>(3);
        ASSERT_EQ(
            EC_OK,
            cache_manager_->FinishWriteCache(request_context_.get(), "test_instance", swci1.write_session_id(), bm));
    }

    // stop executor workers so we can inspect queued tasks
    auto &executor = cache_manager_->schedule_plan_executor_;
    executor->stop_.store(true);
    executor->condition_.notify_all();
    for (auto &w : executor->workers_) {
        if (w.joinable()) {
            w.join();
        }
    }
    executor->workers_.clear();
    executor->stop_.store(false);
    {
        std::lock_guard<std::mutex> lock(executor->queue_mutex_);
        for (auto &queue : executor->task_queues_) {
            queue.clear();
        }
    }

    // install interceptor: key 1 exists, key 2 stale, key 3 exists
    std::set<std::string> stale_uris;
    CollectSpecUris(swci1.locations().cache_locations_view()[1], stale_uris);
    auto dsm = registry_manager_->data_storage_manager_;
    auto original = dsm->storage_map_["nfs_01"];
    std::atomic<int> call_count{0};
    dsm->storage_map_["nfs_01"] = std::make_shared<MightExistInterceptor>(
        original, [&call_count, &stale_uris](const std::vector<std::string_view> &uris) {
            call_count.fetch_add(1);
            std::vector<bool> results;
            results.reserve(uris.size());
            for (const std::string_view uri : uris) {
                results.push_back(stale_uris.count(std::string(uri)) == 0);
            }
            return results;
        });

    // StartWriteCache with {1, 2, 3, 4}
    std::vector<std::int64_t> keys{1, 2, 3, 4};
    auto [ec2, swci2] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", keys, {}, {}, 100000000);
    ASSERT_EQ(EC_OK, ec2);
    ASSERT_EQ(1, call_count.load());

    // key 2 stale breaks the contiguous prefix → BlockMaskVector
    auto mask = std::get<BlockMaskVector>(swci2.block_mask());
    ASSERT_EQ(4u, mask.size());
    ASSERT_TRUE(mask[0]);  // key 1: valid
    ASSERT_FALSE(mask[1]); // key 2: stale
    ASSERT_TRUE(mask[2]);  // key 3: valid
    ASSERT_FALSE(mask[3]); // key 4: not written yet
    // 2 new write locations: for keys 2 and 4
    ASSERT_EQ(2u, swci2.locations().cache_locations_view().size());

    // a deletion request should have been submitted for the stale
    // location
    {
        std::lock_guard<std::mutex> lock(executor->queue_mutex_);
        ASSERT_EQ(1u, executor->WaitingTaskCountLocked());
    }

    // clean up
    {
        std::lock_guard<std::mutex> lock(executor->queue_mutex_);
        for (auto &queue : executor->task_queues_) {
            queue.clear();
        }
    }
    dsm->storage_map_["nfs_01"] = original;
}

TEST_F(CacheManagerTest, TestFilterWriteCache_AllStale) {
    // all existing locations are stale; block mask should indicate all
    // keys need new writes (offset 0); deletion requests submitted for
    // all stale keys
    auto expected = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    ASSERT_EQ(expected,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               "test_instance",
                                               64,
                                               createLocationSpecInfos(),
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_UNSPECIFIED));

    // This test inspects the queued delete request directly. Stop the
    // supervisor so it cannot concurrently consume a future whose scheduled
    // task is deliberately removed below.
    cache_manager_->reclaimer_task_supervisor_->Stop();

    // write keys {1,2} and finish as CLS_SERVING
    std::vector<std::int64_t> write_keys{1, 2};
    auto [ec1, swci1] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", write_keys, {}, {}, 100000000);
    ASSERT_EQ(EC_OK, ec1);
    {
        BlockMask bm = static_cast<std::size_t>(2);
        ASSERT_EQ(
            EC_OK,
            cache_manager_->FinishWriteCache(request_context_.get(), "test_instance", swci1.write_session_id(), bm));
    }

    // stop executor workers
    auto &executor = cache_manager_->schedule_plan_executor_;
    executor->stop_.store(true);
    executor->condition_.notify_all();
    for (auto &w : executor->workers_) {
        if (w.joinable()) {
            w.join();
        }
    }
    executor->workers_.clear();
    executor->stop_.store(false);
    {
        std::lock_guard<std::mutex> lock(executor->queue_mutex_);
        for (auto &queue : executor->task_queues_) {
            queue.clear();
        }
    }

    // install interceptor: all stale
    auto dsm = registry_manager_->data_storage_manager_;
    auto original = dsm->storage_map_["nfs_01"];
    dsm->storage_map_["nfs_01"] = std::make_shared<MightExistInterceptor>(
        original, [](const std::vector<std::string_view> &uris) { return std::vector<bool>(uris.size(), false); });

    // StartWriteCache with {1, 2, 3}
    std::vector<std::int64_t> keys{1, 2, 3};
    auto [ec2, swci2] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", keys, {}, {}, 100000000);
    ASSERT_EQ(EC_OK, ec2);

    // all stale + one new key → contiguous prefix of not-existing from
    // offset 0
    ASSERT_EQ(0u, std::get<BlockMaskOffset>(swci2.block_mask()));
    // all 3 keys need new write locations
    ASSERT_EQ(3u, swci2.locations().cache_locations_view().size());

    // deletion request submitted for the 2 stale keys
    {
        std::lock_guard<std::mutex> lock(executor->queue_mutex_);
        ASSERT_EQ(1u, executor->WaitingTaskCountLocked());
    }

    {
        std::lock_guard<std::mutex> lock(executor->queue_mutex_);
        for (auto &queue : executor->task_queues_) {
            queue.clear();
        }
    }
    dsm->storage_map_["nfs_01"] = original;
}

TEST_F(CacheManagerTest, TestFilterWriteCache_StaleSuffix) {
    // stale locations are in the suffix (after the first valid prefix);
    // since all entries from first_empty onward are not-existing, the
    // contiguous prefix optimisation (BlockMaskOffset) still applies
    auto expected = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    ASSERT_EQ(expected,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               "test_instance",
                                               64,
                                               createLocationSpecInfos(),
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_UNSPECIFIED));

    // This test removes queued executor tasks for direct inspection. Stop the
    // supervisor first so it cannot wait on a packaged task that the test then
    // destroys, which would surface as a nondeterministic broken promise.
    cache_manager_->reclaimer_task_supervisor_->Stop();

    // write keys {1,2,3} and finish as CLS_SERVING
    std::vector<std::int64_t> write_keys{1, 2, 3};
    auto [ec1, swci1] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", write_keys, {}, {}, 100000000);
    ASSERT_EQ(EC_OK, ec1);
    {
        BlockMask bm = static_cast<std::size_t>(3);
        ASSERT_EQ(
            EC_OK,
            cache_manager_->FinishWriteCache(request_context_.get(), "test_instance", swci1.write_session_id(), bm));
    }

    // stop executor workers
    auto &executor = cache_manager_->schedule_plan_executor_;
    executor->stop_.store(true);
    executor->condition_.notify_all();
    for (auto &w : executor->workers_) {
        if (w.joinable()) {
            w.join();
        }
    }
    executor->workers_.clear();
    executor->stop_.store(false);
    {
        std::lock_guard<std::mutex> lock(executor->queue_mutex_);
        for (auto &queue : executor->task_queues_) {
            queue.clear();
        }
    }

    // install interceptor: key 1 valid, key 2 stale, key 3 stale
    std::set<std::string> valid_uris;
    CollectSpecUris(swci1.locations().cache_locations_view()[0], valid_uris);
    auto dsm = registry_manager_->data_storage_manager_;
    auto original = dsm->storage_map_["nfs_01"];
    std::atomic<int> call_count{0};
    dsm->storage_map_["nfs_01"] = std::make_shared<MightExistInterceptor>(
        original, [&call_count, &valid_uris](const std::vector<std::string_view> &uris) {
            call_count.fetch_add(1);
            std::vector<bool> results;
            results.reserve(uris.size());
            for (const std::string_view uri : uris) {
                results.push_back(valid_uris.count(std::string(uri)) != 0);
            }
            return results;
        });

    // StartWriteCache with {1, 2, 3}; key 1 exists, keys 2,3 stale
    std::vector<std::int64_t> keys{1, 2, 3};
    auto [ec2, swci2] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", keys, {}, {}, 100000000);
    ASSERT_EQ(EC_OK, ec2);
    ASSERT_EQ(1, call_count.load());

    // from offset 1 onward all are not-existing → BlockMaskOffset
    ASSERT_EQ(1u, std::get<BlockMaskOffset>(swci2.block_mask()));
    // 2 new write locations for keys 2,3
    ASSERT_EQ(2u, swci2.locations().cache_locations_view().size());

    // deletion request submitted for stale keys 2,3
    {
        std::lock_guard<std::mutex> lock(executor->queue_mutex_);
        ASSERT_EQ(1u, executor->WaitingTaskCountLocked());
    }

    {
        std::lock_guard<std::mutex> lock(executor->queue_mutex_);
        for (auto &queue : executor->task_queues_) {
            queue.clear();
        }
    }
    dsm->storage_map_["nfs_01"] = original;
}

TEST_F(CacheManagerTest, TestFilterWriteCache_StaleVsNonEmptyBlockMask) {
    // verify that the block mask uses exists_results (data existence)
    // rather than the old !location_maps[i].empty() check; a location
    // map can be non-empty (has CLS_SERVING metadata) yet the data is
    // stale, so it should be marked false in the mask
    auto expected = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    ASSERT_EQ(expected,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               "test_instance",
                                               64,
                                               createLocationSpecInfos(),
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_UNSPECIFIED));

    // write keys {1,2,3,4} and finish as CLS_SERVING
    std::vector<std::int64_t> write_keys{1, 2, 3, 4};
    auto [ec1, swci1] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", write_keys, {}, {}, 100000000);
    ASSERT_EQ(EC_OK, ec1);
    {
        BlockMask bm = static_cast<std::size_t>(4);
        ASSERT_EQ(
            EC_OK,
            cache_manager_->FinishWriteCache(request_context_.get(), "test_instance", swci1.write_session_id(), bm));
    }

    // install interceptor: keys 1,3 valid; keys 2,4 stale
    std::set<std::string> valid_uris;
    for (size_t valid_idx : {0u, 2u}) {
        CollectSpecUris(swci1.locations().cache_locations_view()[valid_idx], valid_uris);
    }
    auto dsm = registry_manager_->data_storage_manager_;
    auto original = dsm->storage_map_["nfs_01"];
    std::atomic<int> call_count{0};
    dsm->storage_map_["nfs_01"] = std::make_shared<MightExistInterceptor>(
        original, [&call_count, &valid_uris](const std::vector<std::string_view> &uris) {
            call_count.fetch_add(1);
            std::vector<bool> results;
            results.reserve(uris.size());
            for (const std::string_view uri : uris) {
                results.push_back(valid_uris.count(std::string(uri)) != 0);
            }
            return results;
        });

    // StartWriteCache with {1, 2, 3, 4}; re-request same keys
    std::vector<std::int64_t> keys{1, 2, 3, 4};
    auto [ec2, swci2] =
        cache_manager_->StartWriteCache(request_context_.get(), "test_instance", keys, {}, {}, 100000000);
    ASSERT_EQ(EC_OK, ec2);
    ASSERT_EQ(1, call_count.load());

    // stale entries produce a non-contiguous pattern → BlockMaskVector
    auto mask = std::get<BlockMaskVector>(swci2.block_mask());
    ASSERT_EQ(4u, mask.size());
    ASSERT_TRUE(mask[0]);  // key 1: valid data
    ASSERT_FALSE(mask[1]); // key 2: stale → needs rewrite
    ASSERT_TRUE(mask[2]);  // key 3: valid data
    ASSERT_FALSE(mask[3]); // key 4: stale → needs rewrite
    // 2 new write locations for stale keys 2 and 4
    ASSERT_EQ(2u, swci2.locations().cache_locations_view().size());

    dsm->storage_map_["nfs_01"] = original;
}

TEST_F(CacheManagerTest, TestStartWriteCacheSpecGroupDedup) {
    auto expected = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    std::vector<LocationSpecInfo> location_spec_infos = {
        LocationSpecInfo("tp0_F0", 512),
        LocationSpecInfo("tp1_F0", 512),
        LocationSpecInfo("tp0_L1", 512),
        LocationSpecInfo("tp1_L1", 512),
    };
    std::vector<LocationSpecGroup> location_spec_groups = {
        LocationSpecGroup("F0", {"tp0_F0", "tp1_F0"}),
        LocationSpecGroup("L1", {"tp0_L1", "tp1_L1"}),
    };
    ASSERT_EQ(expected,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               "test_dedup",
                                               64,
                                               location_spec_infos,
                                               createModelDeployment(),
                                               location_spec_groups,
                                               CacheManager::QueryType::QT_UNSPECIFIED));
    std::vector<int64_t> keys{1, 2, 3};

    // First write: F0 group
    std::string write_session_id_1;
    {
        auto [ec, info] = cache_manager_->StartWriteCache(
            request_context_.get(), "test_dedup", keys, {}, {"F0", "F0", "F0"}, 100000000);
        ASSERT_EQ(EC_OK, ec);
        write_session_id_1 = info.write_session_id();
        ASSERT_EQ(0, std::get<BlockMaskOffset>(info.block_mask()));
        const auto &views = info.locations().cache_locations_view();
        ASSERT_EQ(3, views.size());
        for (size_t i = 0; i < views.size(); ++i) {
            ASSERT_EQ(2, views[i].spec_size()) << "F0 group should have 2 specs at key index " << i;
        }
    }
    // Finish first write successfully
    {
        BlockMask block_mask = static_cast<size_t>(3); // all 3 blocks succeed
        auto ec =
            cache_manager_->FinishWriteCache(request_context_.get(), "test_dedup", write_session_id_1, block_mask);
        ASSERT_EQ(EC_OK, ec);
    }

    // Second write: L1 group for same keys → should NOT be deduped
    std::string write_session_id_2;
    {
        auto [ec, info] = cache_manager_->StartWriteCache(
            request_context_.get(), "test_dedup", keys, {}, {"L1", "L1", "L1"}, 100000000);
        ASSERT_EQ(EC_OK, ec);
        write_session_id_2 = info.write_session_id();
        ASSERT_EQ(0, std::get<BlockMaskOffset>(info.block_mask()))
            << "L1 write should not be deduped by existing F0 locations";
        const auto &views = info.locations().cache_locations_view();
        ASSERT_EQ(3, views.size());
        for (size_t i = 0; i < views.size(); ++i) {
            ASSERT_EQ(2, views[i].spec_size()) << "L1 group should have 2 specs at key index " << i;
        }
    }
    // Finish second write
    {
        BlockMask block_mask = static_cast<size_t>(3);
        auto ec =
            cache_manager_->FinishWriteCache(request_context_.get(), "test_dedup", write_session_id_2, block_mask);
        ASSERT_EQ(EC_OK, ec);
    }

    // Third write: F0 group again → should be fully deduped
    {
        auto [ec, info] = cache_manager_->StartWriteCache(
            request_context_.get(), "test_dedup", keys, {}, {"F0", "F0", "F0"}, 100000000);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(3, std::get<BlockMaskOffset>(info.block_mask())) << "F0 re-write should be fully deduped";
        ASSERT_EQ(0, info.locations().cache_locations_view().size());
    }
}

TEST_F(CacheManagerTest, TestWriteThenReadRoundTripWithSpecGroups) {
    auto expected = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    std::vector<LocationSpecInfo> location_spec_infos = {
        LocationSpecInfo("tp0_F0", 512),
        LocationSpecInfo("tp1_F0", 512),
        LocationSpecInfo("tp0_L1", 512),
        LocationSpecInfo("tp1_L1", 512),
    };
    std::vector<LocationSpecGroup> location_spec_groups = {
        LocationSpecGroup("F0", {"tp0_F0", "tp1_F0"}),
        LocationSpecGroup("L1", {"tp0_L1", "tp1_L1"}),
    };
    ASSERT_EQ(expected,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               "test_roundtrip",
                                               64,
                                               location_spec_infos,
                                               createModelDeployment(),
                                               location_spec_groups,
                                               CacheManager::QueryType::QT_UNSPECIFIED));
    std::vector<int64_t> keys{100, 200, 300};

    // Write F0 group
    {
        auto [ec, info] = cache_manager_->StartWriteCache(request_context_.get(),
                                                          "test_roundtrip",
                                                          keys,
                                                          {},
                                                          {"F0", "F0", "F0"},
                                                          100000000,
                                                          1,
                                                          std::nullopt,
                                                          {"P", "P", "D"});
        ASSERT_EQ(EC_OK, ec);
        BlockMask block_mask = static_cast<size_t>(3);
        ec = cache_manager_->FinishWriteCache(
            request_context_.get(), "test_roundtrip", info.write_session_id(), block_mask);
        ASSERT_EQ(EC_OK, ec);
    }

    // Write L1 group
    {
        auto [ec, info] = cache_manager_->StartWriteCache(request_context_.get(),
                                                          "test_roundtrip",
                                                          keys,
                                                          {},
                                                          {"L1", "L1", "L1"},
                                                          100000000,
                                                          1,
                                                          std::nullopt,
                                                          {"P", "D", ""});
        ASSERT_EQ(EC_OK, ec);
        BlockMask block_mask = static_cast<size_t>(3);
        ec = cache_manager_->FinishWriteCache(
            request_context_.get(), "test_roundtrip", info.write_session_id(), block_mask);
        ASSERT_EQ(EC_OK, ec);
    }

    // Read back via QT_PREFIX_MATCH
    {
        BlockMask block_mask = static_cast<size_t>(0);
        auto [ec, cache_locations] = cache_manager_->GetCacheLocation(request_context_.get(),
                                                                      "test_roundtrip",
                                                                      CacheManager::QueryType::QT_PREFIX_MATCH,
                                                                      keys,
                                                                      {},
                                                                      block_mask,
                                                                      0,
                                                                      {});
        ASSERT_EQ(EC_OK, ec);
        const auto &views = cache_locations.cache_locations_view();
        ASSERT_EQ(3, views.size());
        EXPECT_EQ("P", views[0].cache_key_meta());
        EXPECT_TRUE(views[1].cache_key_meta().empty());
        EXPECT_TRUE(views[2].cache_key_meta().empty());
        for (size_t i = 0; i < views.size(); ++i) {
            // Both F0 and L1 groups are on the same storage type (NFS),
            // so specs from both locations are merged → 4 specs total
            ASSERT_EQ(4u, views[i].SpecCount())
                << "key index " << i << " should have 4 specs merged from same storage type";
            expectNonEmptySpec(views[i]);
        }
    }

    // Read with spec name filter: only F0 specs
    {
        BlockMask block_mask = static_cast<size_t>(0);
        auto [ec, cache_locations] = cache_manager_->GetCacheLocation(request_context_.get(),
                                                                      "test_roundtrip",
                                                                      CacheManager::QueryType::QT_PREFIX_MATCH,
                                                                      keys,
                                                                      {},
                                                                      block_mask,
                                                                      0,
                                                                      {"tp0_F0", "tp1_F0"});
        ASSERT_EQ(EC_OK, ec);
        const auto &views = cache_locations.cache_locations_view();
        ASSERT_EQ(3, views.size());
        EXPECT_EQ("P", views[0].cache_key_meta());
        EXPECT_EQ("P", views[1].cache_key_meta());
        EXPECT_EQ("D", views[2].cache_key_meta());
        for (size_t i = 0; i < views.size(); ++i) {
            // All specs come from NFS (same type), so filtering by F0 spec names
            // should always yield 2 specs
            ASSERT_EQ(2u, views[i].SpecCount()) << "key index " << i << " should have 2 F0 specs after filtering";
        }
    }
}

TEST_F(CacheManagerTest, TestParallelRecoverIsBoundedAndJoinsAllWorkers) {
    ScopedEnv concurrency("kvcm.cache_manager.recover_instance_concurrency", "3");
    ASSERT_EQ(EC_OK, cache_manager_->DoCleanup());
    {
        std::unique_lock<std::shared_mutex> lock(registry_manager_->mutex_);
        for (int i = 0; i < 6; ++i) {
            const auto id = "parallel_instance_" + std::to_string(i);
            registry_manager_->instance_infos_[id] = std::make_shared<InstanceInfo>(
                "test_quota_group", "default", id, 64, createLocationSpecInfos(), createModelDeployment());
        }
    }
    parallel_recover_stub::State state;
    parallel_recover_stub::state = &state;
    Stub stub;
    stub.set(ADDR(CacheManager, TryCreateMetaSearcher), parallel_recover_stub::TryCreate);
    auto recovery = std::async(std::launch::async, [&] { return cache_manager_->DoRecoverOnce(); });
    const bool overlapped = state.WaitForActive(3);
    EXPECT_EQ(std::future_status::timeout, recovery.wait_for(std::chrono::milliseconds(0)));
    state.Release();
    EXPECT_EQ(EC_OK, recovery.get());
    EXPECT_TRUE(overlapped);
    EXPECT_EQ(3, state.max_active);
    EXPECT_EQ(7, state.calls);
    EXPECT_EQ(7, state.visited.size());
    EXPECT_FALSE(state.shared_context);
}

TEST_F(CacheManagerTest, TestParallelRecoverRetainsPartialFailureAndRetriesEveryInstance) {
    ScopedEnv concurrency("kvcm.cache_manager.recover_instance_concurrency", "2");
    ASSERT_EQ(EC_OK, cache_manager_->DoCleanup());
    {
        std::unique_lock<std::shared_mutex> lock(registry_manager_->mutex_);
        registry_manager_->instance_infos_["another_instance"] = std::make_shared<InstanceInfo>(
            "test_quota_group", "default", "another_instance", 64, createLocationSpecInfos(), createModelDeployment());
    }
    parallel_recover_stub::State state;
    state.fail_first = true;
    state.released = true;
    parallel_recover_stub::state = &state;
    Stub stub;
    stub.set(ADDR(CacheManager, TryCreateMetaSearcher), parallel_recover_stub::TryCreate);
    EXPECT_EQ(EC_OK, cache_manager_->DoRecover());
    EXPECT_TRUE(cache_manager_->recover_retry_thread_.joinable());
    cache_manager_->StopRecoverRetryLoop();
    EXPECT_EQ(2, state.calls);
    EXPECT_EQ(2, state.visited.size());

    state.calls = 0;
    state.fail_first = false;
    EXPECT_EQ(EC_OK, cache_manager_->DoRecoverOnce());
    EXPECT_EQ(2, state.calls);
}

TEST_F(CacheManagerTest, TestParallelRecoverAttemptsOtherInstancesAfterException) {
    ScopedEnv concurrency("kvcm.cache_manager.recover_instance_concurrency", "2");
    ASSERT_EQ(EC_OK, cache_manager_->DoCleanup());
    registry_manager_->instance_infos_["another_instance"] = std::make_shared<InstanceInfo>(
        "test_quota_group", "default", "another_instance", 64, createLocationSpecInfos(), createModelDeployment());
    parallel_recover_stub::State state;
    state.throw_first = true;
    state.released = true;
    parallel_recover_stub::state = &state;
    Stub stub;
    stub.set(ADDR(CacheManager, TryCreateMetaSearcher), parallel_recover_stub::TryCreate);
    EXPECT_EQ(EC_ERROR, cache_manager_->DoRecoverOnce());
    EXPECT_EQ(2, state.calls);
    EXPECT_EQ(2, state.visited.size());
    state.calls = 0;
    state.throw_first = false;
    EXPECT_EQ(EC_OK, cache_manager_->DoRecoverOnce());
    EXPECT_EQ(2, state.calls);
}

TEST_F(CacheManagerTest, TestRecoveryRetriesSearcherConstructionAfterRegistryRecovery) {
    ScopedEnv concurrency("kvcm.cache_manager.recover_instance_concurrency", "1");
    auto indexers = std::make_shared<parallel_recover_stub::BlockingIndexerManager>();
    indexers->gate.released = true;
    CacheManager manager(metrics_registry_, registry_manager_);
    manager.meta_indexer_manager_ = indexers;
    manager.meta_searcher_manager_ =
        std::make_shared<parallel_recover_stub::FailingSearcherManager>(registry_manager_, indexers);
    const auto registration = registry_manager_->GetInstanceInfo(request_context_.get(), "test_instance");
    ASSERT_NE(nullptr, registration);
    EXPECT_EQ(EC_ERROR, manager.DoRecoverOnce());
    auto indexer = indexers->GetMetaIndexer("test_instance");
    ASSERT_NE(nullptr, indexer);
    EXPECT_EQ(nullptr, manager.meta_searcher_manager_->GetMetaSearcher("test_instance"));
    EXPECT_EQ(registration, registry_manager_->GetInstanceInfo(request_context_.get(), "test_instance"));
    EXPECT_EQ(EC_OK, manager.DoRecoverOnce());
    auto searcher = manager.meta_searcher_manager_->GetMetaSearcher("test_instance");
    ASSERT_NE(nullptr, searcher);
    EXPECT_EQ(indexer, searcher->meta_indexer_);
    EXPECT_EQ(1, indexers->gate.calls);
}

TEST_F(CacheManagerTest, TestRecoverySnapshotDoesNotRegisterInstancesRemovedBeforeExecution) {
    ScopedEnv concurrency("kvcm.cache_manager.recover_instance_concurrency", "1");
    ASSERT_EQ(EC_OK, cache_manager_->DoCleanup());
    {
        std::unique_lock<std::shared_mutex> lock(registry_manager_->mutex_);
        for (int i = 0; i < 3; ++i) {
            const auto id = "removed_before_recover_" + std::to_string(i);
            registry_manager_->instance_infos_[id] = std::make_shared<InstanceInfo>(
                "test_quota_group", "default", id, 64, createLocationSpecInfos(), createModelDeployment());
        }
    }
    parallel_recover_stub::State state;
    parallel_recover_stub::state = &state;
    Stub stub;
    stub.set(ADDR(CacheManager, TryCreateMetaSearcher), parallel_recover_stub::TryCreate);
    auto recovery = std::async(std::launch::async, [&] { return cache_manager_->DoRecoverOnce(); });
    const bool blocked = state.WaitForActive(1);
    std::string current;
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        if (!state.visited.empty()) {
            current = *state.visited.begin();
        }
    }
    // Simulate the registry no longer containing queued snapshot entries.
    {
        std::unique_lock<std::shared_mutex> lock(registry_manager_->mutex_);
        for (auto it = registry_manager_->instance_infos_.begin(); it != registry_manager_->instance_infos_.end();) {
            if (it->first != current) {
                it = registry_manager_->instance_infos_.erase(it);
            } else {
                ++it;
            }
        }
    }
    state.Release();
    EXPECT_EQ(EC_OK, recovery.get());
    EXPECT_TRUE(blocked);
    EXPECT_EQ(1, state.calls);
    EXPECT_EQ(1, registry_manager_->instance_infos_.size());
}

TEST_F(CacheManagerTest, TestCleanupWaitsForForegroundRecoveryWorkers) {
    ScopedEnv concurrency("kvcm.cache_manager.recover_instance_concurrency", "1");
    auto indexers = std::make_shared<parallel_recover_stub::BlockingIndexerManager>();
    CacheManager manager(metrics_registry_, registry_manager_);
    manager.meta_indexer_manager_ = indexers;
    manager.meta_searcher_manager_ = std::make_shared<MetaSearcherManager>(registry_manager_, indexers);
    auto recovery = std::async(std::launch::async, [&] { return manager.DoRecoverOnce(); });
    const bool blocked = indexers->gate.WaitForActive(1);
    std::promise<void> cleanup_started;
    auto cleanup = std::async(std::launch::async, [&] {
        cleanup_started.set_value();
        return manager.DoCleanup();
    });
    const auto started_status = cleanup_started.get_future().wait_for(std::chrono::seconds(5));
    const auto cleanup_status = cleanup.wait_for(std::chrono::milliseconds(30));
    indexers->gate.Release();
    EXPECT_EQ(EC_OK, recovery.get());
    EXPECT_EQ(EC_OK, cleanup.get());
    EXPECT_TRUE(blocked);
    EXPECT_EQ(std::future_status::ready, started_status);
    EXPECT_EQ(std::future_status::timeout, cleanup_status);
    EXPECT_EQ(1, indexers->gate.calls);
    EXPECT_EQ(nullptr, manager.meta_searcher_manager_->GetMetaSearcher("test_instance"));
    EXPECT_EQ(0, indexers->GetIndexerSize());
}

TEST_F(CacheManagerTest, RecoveryBindsServingIndexOnlyAfterCompleteRegistryAdmission) {
    ASSERT_EQ(EC_OK, RegisterIndexInstance("restored"));
    ASSERT_EQ(EC_OK, cache_manager_->DoCleanup());
    ASSERT_EQ(EC_OK, registry_manager_->DoCleanup());

    // The test group reserves 16 MiB. No instance may appear while that reservation fails.
    registry_manager_->memory_limit_probe_ = []() -> std::optional<uint64_t> { return 16 * kCacheMiB; };
    ASSERT_EQ(EC_CONFIG_ERROR, registry_manager_->DoRecover());
    EXPECT_FALSE(registry_manager_->IsRecoverComplete());
    EXPECT_FALSE(registry_manager_->GetInstanceInfo(request_context_.get(), "restored"));
    EXPECT_EQ(nullptr, cache_manager_->meta_indexer_manager()->GetMetaIndexer("restored"));

    registry_manager_->memory_limit_probe_ = []() -> std::optional<uint64_t> { return 1000 * kCacheMiB; };
    ASSERT_EQ(EC_OK, registry_manager_->DoRecover());
    ASSERT_EQ(EC_OK, cache_manager_->DoRecoverOnce());
    const auto info = registry_manager_->GetInstanceInfo(request_context_.get(), "restored");
    ASSERT_TRUE(info);
    const auto live = registry_manager_->GetInstanceCacheSizing(*info);
    ASSERT_TRUE(live);
    EXPECT_EQ(16u, live->capacity_mib);
}

TEST_F(CacheManagerTest, TestRecoveryAndRegistrationShareSearcherInitialization) {
    ScopedEnv concurrency("kvcm.cache_manager.recover_instance_concurrency", "1");
    auto indexers = std::make_shared<parallel_recover_stub::BlockingIndexerManager>();
    CacheManager manager(metrics_registry_, registry_manager_);
    manager.meta_indexer_manager_ = indexers;
    manager.meta_searcher_manager_ = std::make_shared<MetaSearcherManager>(registry_manager_, indexers);
    auto recovery = std::async(std::launch::async, [&] {
        const auto ec = manager.DoRecoverOnce();
        return std::make_pair(ec, manager.meta_searcher_manager_->GetMetaSearcher("test_instance"));
    });
    const bool blocked = indexers->gate.WaitForActive(1);
    std::promise<void> registration_started;
    auto registration = std::async(std::launch::async, [&] {
        RequestContext context("register_during_recovery");
        registration_started.set_value();
        const auto result = manager.RegisterInstance(&context,
                                                     "default",
                                                     "test_instance",
                                                     64,
                                                     createLocationSpecInfos(),
                                                     createModelDeployment(),
                                                     {},
                                                     CacheManager::QueryType::QT_UNSPECIFIED);
        return std::make_pair(result.first, manager.meta_searcher_manager_->GetMetaSearcher("test_instance"));
    });
    const auto started_status = registration_started.get_future().wait_for(std::chrono::seconds(5));
    const auto registration_status = registration.wait_for(std::chrono::milliseconds(30));
    indexers->gate.Release();
    const auto [recovery_ec, recovered_searcher] = recovery.get();
    const auto [registration_ec, registered_searcher] = registration.get();
    EXPECT_TRUE(blocked);
    EXPECT_EQ(std::future_status::ready, started_status);
    EXPECT_EQ(std::future_status::timeout, registration_status);
    EXPECT_EQ(EC_OK, recovery_ec);
    EXPECT_EQ(EC_OK, registration_ec);
    EXPECT_EQ(1, indexers->gate.calls);
    EXPECT_EQ(1, indexers->GetIndexerSize());
    ASSERT_NE(nullptr, recovered_searcher);
    EXPECT_EQ(recovered_searcher, registered_searcher);
    EXPECT_EQ(indexers->GetMetaIndexer("test_instance"), recovered_searcher->meta_indexer_);
}

TEST_F(CacheManagerTest, TestDoRecoverAfterCleanup) {
    // Cleanup then recover
    ASSERT_EQ(EC_OK, cache_manager_->DoCleanup());
    ASSERT_EQ(EC_OK, cache_manager_->DoRecoverOnce());

    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("test_instance");
    ASSERT_TRUE(meta_searcher);
    ASSERT_TRUE(meta_searcher->meta_indexer_);
    ASSERT_EQ("test_instance", meta_searcher->meta_indexer_->instance_id_);

    // Call again - should be idempotent
    ASSERT_EQ(EC_OK, cache_manager_->DoRecoverOnce());
    meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("test_instance");
    ASSERT_TRUE(meta_searcher);
    ASSERT_EQ("test_instance", meta_searcher->meta_indexer_->instance_id_);
}

TEST_F(CacheManagerTest, TestDoRecoverPreservesRegisteredDefaultQueryType) {
    registry_manager_->instance_infos_["test_instance"]->set_default_query_type(
        static_cast<int32_t>(CacheManager::QueryType::QT_PREFIX_MATCH));

    ASSERT_EQ(EC_OK, cache_manager_->DoCleanup());
    ASSERT_EQ(EC_OK, cache_manager_->DoRecoverOnce());

    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("test_instance");
    ASSERT_TRUE(meta_searcher);
    ASSERT_TRUE(meta_searcher->meta_indexer_);
    ASSERT_EQ("test_instance", meta_searcher->meta_indexer_->instance_id_);

    CacheManager::KeyVector keys = {1};
    auto [ec, hosts] = cache_manager_->GetHostCacheState(
        request_context_.get(), "test_instance", CacheManager::QueryType::QT_UNSPECIFIED, keys);
    EXPECT_EQ(EC_OK, ec);
    EXPECT_TRUE(hosts.empty());
}

TEST_F(CacheManagerTest, TestRecoverRetryLoopLifecycle) {
    // StopRecoverRetryLoop should be safe without active thread
    cache_manager_->StopRecoverRetryLoop();
    cache_manager_->StopRecoverRetryLoop(); // double-stop should not crash

    // StartRecoverRetryLoop + StopRecoverRetryLoop
    cache_manager_->StartRecoverRetryLoop();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_TRUE(cache_manager_->recover_retry_thread_.joinable());
    cache_manager_->StopRecoverRetryLoop(); // should join within ~100ms
    EXPECT_FALSE(cache_manager_->recover_retry_thread_.joinable());

    // DoCleanup should stop retry thread
    cache_manager_->StartRecoverRetryLoop();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    ASSERT_EQ(EC_OK, cache_manager_->DoCleanup());
    EXPECT_TRUE(cache_manager_->recover_retry_stop_.load());
    EXPECT_FALSE(cache_manager_->recover_retry_thread_.joinable());
}

/* ------------ InvalidateInstanceMetrics tests ------------ */

TEST_F(CacheManagerTest, InvalidateInstanceMetricsEmptyIdIsNoOp) {
    auto metrics_registry = std::make_shared<MetricsRegistry>();
    auto rm_registry = std::make_shared<MetricsRegistry>(); // separate for RM internals
    auto rm = std::make_shared<RegistryManager>("", rm_registry);
    rm->Init();
    auto cm = std::make_unique<CacheManager>(metrics_registry, rm);

    metrics_registry->GetCounter("test.counter", {{"instance_id", "inst1"}});
    ASSERT_EQ(1, metrics_registry->GetSize());

    // empty id should be a no-op
    cm->InvalidateInstanceMetrics("");
    ASSERT_EQ(1, metrics_registry->GetSize());
}

TEST_F(CacheManagerTest, InvalidateInstanceMetricsNoCallbackDoesNotCrash) {
    auto metrics_registry = std::make_shared<MetricsRegistry>();
    auto rm_registry = std::make_shared<MetricsRegistry>();
    auto rm = std::make_shared<RegistryManager>("", rm_registry);
    rm->Init();
    auto cm = std::make_unique<CacheManager>(metrics_registry, rm);

    metrics_registry->GetCounter("test.counter", {{"instance_id", "inst1"}});
    ASSERT_EQ(1, metrics_registry->GetSize());

    // no callback set — should not crash, and still purge registry
    ASSERT_NO_FATAL_FAILURE(cm->InvalidateInstanceMetrics("inst1"));
    ASSERT_EQ(0, metrics_registry->GetSize());
}

TEST_F(CacheManagerTest, InvalidateInstanceMetricsPurgesRegistry) {
    auto metrics_registry = std::make_shared<MetricsRegistry>();
    auto rm_registry = std::make_shared<MetricsRegistry>();
    auto rm = std::make_shared<RegistryManager>("", rm_registry);
    rm->Init();
    auto cm = std::make_unique<CacheManager>(metrics_registry, rm);

    metrics_registry->GetCounter("m1", {{"instance_id", "inst1"}});
    metrics_registry->GetGauge("m2", {{"instance_id", "inst1"}, {"extra", "tag"}});
    metrics_registry->GetCounter("m1", {{"instance_id", "inst2"}});
    ASSERT_EQ(3, metrics_registry->GetSize());

    cm->InvalidateInstanceMetrics("inst1");

    // only inst2 remains
    ASSERT_EQ(1, metrics_registry->GetSize());
    std::vector<MetricsRegistry::metrics_tuple_t> all;
    metrics_registry->GetAllMetrics(all);
    ASSERT_EQ(1, all.size());
    auto &[name, tags, _] = all[0];
    ASSERT_EQ("m1", name);
    ASSERT_EQ("inst2", tags.at("instance_id"));
}

TEST_F(CacheManagerTest, InvalidateInstanceMetricsInvokesCallback) {
    auto metrics_registry = std::make_shared<MetricsRegistry>();
    auto rm_registry = std::make_shared<MetricsRegistry>();
    auto rm = std::make_shared<RegistryManager>("", rm_registry);
    rm->Init();
    auto cm = std::make_unique<CacheManager>(metrics_registry, rm);

    std::string received_id;
    int call_count = 0;
    cm->SetOnInstanceRemoved([&](const std::string &id) {
        received_id = id;
        ++call_count;
    });

    cm->InvalidateInstanceMetrics("inst42");
    ASSERT_EQ(1, call_count);
    ASSERT_EQ("inst42", received_id);

    // empty id should not invoke callback
    cm->InvalidateInstanceMetrics("");
    ASSERT_EQ(1, call_count);
}

TEST_F(CacheManagerTest, TestReportEventMutationValidationMatrixHasNoSideEffects) {
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);

    using ConfigureEvent = std::function<void(proto::meta::EventItem *, int64_t, const std::string &)>;
    struct TestCase {
        const char *name;
        ConfigureEvent configure;
    };
    auto configure_valid_add = [](proto::meta::EventItem *event, int64_t key, const std::string &host) {
        event->set_event_type(proto::meta::EVENT_BLOCK_ADD);
        auto *params = event->mutable_block_add();
        params->set_block_key(std::to_string(key));
        params->set_medium("mem");
        auto *spec = params->add_specs();
        spec->set_name("tp0");
        spec->set_uri("event_report://" + host + "/mem");
        return params;
    };
    auto configure_valid_delete = [](proto::meta::EventItem *event, int64_t key) {
        event->set_event_type(proto::meta::EVENT_BLOCK_DELETE);
        auto *params = event->mutable_block_delete();
        params->set_block_key(std::to_string(key));
        params->set_medium("mem");
        params->add_spec_names("tp0");
        return params;
    };
    auto configure_valid_snapshot = [](proto::meta::EventItem *event, int64_t key, const std::string &host) {
        event->set_event_type(proto::meta::EVENT_BLOCK_SNAPSHOT);
        auto *block = event->mutable_block_snapshot()->add_blocks();
        block->set_block_key(std::to_string(key));
        block->set_medium("mem");
        auto *spec = block->add_specs();
        spec->set_name("tp0");
        spec->set_uri("event_report://" + host + "/mem");
        return block;
    };

    const std::vector<TestCase> cases = {
        {"add_non_numeric_key",
         [=](auto *event, int64_t key, const std::string &host) {
             configure_valid_add(event, key, host)->set_block_key("not-a-number");
         }},
        {"add_positive_overflow_key",
         [=](auto *event, int64_t key, const std::string &host) {
             configure_valid_add(event, key, host)->set_block_key("18446744073709551616");
         }},
        {"add_negative_overflow_key",
         [=](auto *event, int64_t key, const std::string &host) {
             configure_valid_add(event, key, host)->set_block_key("-9223372036854775809");
         }},
        {"add_negative_uint64_alias_key",
         [=](auto *event, int64_t key, const std::string &host) {
             configure_valid_add(event, key, host)->set_block_key("-18446744073709551615");
         }},
        {"add_leading_plus_key",
         [=](auto *event, int64_t key, const std::string &host) {
             configure_valid_add(event, key, host)->set_block_key("+1");
         }},
        {"add_leading_space_key",
         [=](auto *event, int64_t key, const std::string &host) {
             configure_valid_add(event, key, host)->set_block_key(" 1");
         }},
        {"add_trailing_space_key",
         [=](auto *event, int64_t key, const std::string &host) {
             configure_valid_add(event, key, host)->set_block_key("1 ");
         }},
        {"add_empty_medium",
         [=](auto *event, int64_t key, const std::string &host) {
             configure_valid_add(event, key, host)->clear_medium();
         }},
        {"add_medium_with_separator",
         [=](auto *event, int64_t key, const std::string &host) {
             configure_valid_add(event, key, host)->set_medium("mem#bad");
         }},
        {"add_deprecated_uri_without_specs",
         [](auto *event, int64_t key, const std::string &host) {
             event->set_event_type(proto::meta::EVENT_BLOCK_ADD);
             auto *params = event->mutable_block_add();
             params->set_block_key(std::to_string(key));
             params->set_medium("mem");
             params->set_uri("event_report://" + host + "/deprecated");
         }},
        {"add_empty_spec_name",
         [=](auto *event, int64_t key, const std::string &host) {
             configure_valid_add(event, key, host)->mutable_specs(0)->clear_name();
         }},
        {"add_duplicate_spec_name",
         [=](auto *event, int64_t key, const std::string &host) {
             auto *params = configure_valid_add(event, key, host);
             *params->add_specs() = params->specs(0);
         }},
        {"add_invalid_uri",
         [=](auto *event, int64_t key, const std::string &host) {
             configure_valid_add(event, key, host)->mutable_specs(0)->set_uri("not-a-uri");
         }},
        {"add_invalid_uri_port",
         [=](auto *event, int64_t key, const std::string &host) {
             configure_valid_add(event, key, host)
                 ->mutable_specs(0)
                 ->set_uri("event_report://cache-node:not-a-port/mem");
         }},
        {"add_total_size_overflow",
         [=](auto *event, int64_t key, const std::string &host) {
             auto *params = configure_valid_add(event, key, host);
             params->mutable_specs(0)->set_uri("event_report://" + host + "/mem?size=18446744073709551615");
             auto *second = params->add_specs();
             second->set_name("tp1");
             second->set_uri("event_report://" + host + "/mem?size=1");
         }},
        {"add_client_snapshot_version",
         [=](auto *event, int64_t key, const std::string &host) {
             configure_valid_add(event, key, host)
                 ->mutable_specs(0)
                 ->set_uri("event_report://" + host + "/mem?s_v=" + std::string(8, 'a'));
         }},
        {"delete_non_numeric_key",
         [=](auto *event, int64_t key, const std::string &) {
             configure_valid_delete(event, key)->set_block_key("not-a-number");
         }},
        {"delete_empty_medium",
         [=](auto *event, int64_t key, const std::string &) { configure_valid_delete(event, key)->clear_medium(); }},
        {"delete_medium_with_separator",
         [=](auto *event, int64_t key, const std::string &) {
             configure_valid_delete(event, key)->set_medium("mem#bad");
         }},
        {"delete_empty_spec_names",
         [=](auto *event, int64_t key, const std::string &) {
             configure_valid_delete(event, key)->clear_spec_names();
         }},
        {"delete_empty_spec_name",
         [=](auto *event, int64_t key, const std::string &) {
             configure_valid_delete(event, key)->set_spec_names(0, "");
         }},
        {"delete_duplicate_spec_name",
         [=](auto *event, int64_t key, const std::string &) {
             configure_valid_delete(event, key)->add_spec_names("tp0");
         }},
        {"delete_duplicate_unknown_spec_name",
         [=](proto::meta::EventItem *event, int64_t key, const std::string &) {
             proto::meta::BlockDeleteEventParams *params = configure_valid_delete(event, key);
             params->add_spec_names("unseen_duplicate");
             params->add_spec_names("unseen_duplicate");
         }},
        {"delete_oversized_spec_name",
         [=](proto::meta::EventItem *event, int64_t key, const std::string &) {
             configure_valid_delete(event, key)
                 ->set_spec_names(0, std::string(SpecNameTable::kMaxEventReportSpecNameBytes + 1, 'x'));
         }},
        {"snapshot_non_numeric_key",
         [=](auto *event, int64_t key, const std::string &host) {
             configure_valid_snapshot(event, key, host)->set_block_key("not-a-number");
         }},
        {"snapshot_empty_medium",
         [=](auto *event, int64_t key, const std::string &host) {
             configure_valid_snapshot(event, key, host)->clear_medium();
         }},
        {"snapshot_medium_with_separator",
         [=](auto *event, int64_t key, const std::string &host) {
             configure_valid_snapshot(event, key, host)->set_medium("mem#bad");
         }},
        {"snapshot_empty_specs",
         [=](auto *event, int64_t key, const std::string &host) {
             configure_valid_snapshot(event, key, host)->clear_specs();
         }},
        {"snapshot_empty_spec_name",
         [=](auto *event, int64_t key, const std::string &host) {
             configure_valid_snapshot(event, key, host)->mutable_specs(0)->clear_name();
         }},
        {"snapshot_duplicate_spec_name",
         [=](auto *event, int64_t key, const std::string &host) {
             auto *block = configure_valid_snapshot(event, key, host);
             *block->add_specs() = block->specs(0);
         }},
        {"snapshot_invalid_uri",
         [=](auto *event, int64_t key, const std::string &host) {
             configure_valid_snapshot(event, key, host)->mutable_specs(0)->set_uri("not-a-uri");
         }},
        {"snapshot_invalid_uri_port",
         [=](auto *event, int64_t key, const std::string &host) {
             configure_valid_snapshot(event, key, host)
                 ->mutable_specs(0)
                 ->set_uri("event_report://cache-node:not-a-port/mem");
         }},
        {"snapshot_total_size_overflow",
         [=](auto *event, int64_t key, const std::string &host) {
             auto *block = configure_valid_snapshot(event, key, host);
             block->mutable_specs(0)->set_uri("event_report://" + host + "/mem?size=18446744073709551615");
             auto *second = block->add_specs();
             second->set_name("tp1");
             second->set_uri("event_report://" + host + "/mem?size=1");
         }},
        {"snapshot_client_snapshot_version",
         [=](auto *event, int64_t key, const std::string &host) {
             configure_valid_snapshot(event, key, host)
                 ->mutable_specs(0)
                 ->set_uri("event_report://" + host + "/mem?s_v=" + std::string(8, 'a'));
         }},
        {"snapshot_duplicate_block_and_medium",
         [=](auto *event, int64_t key, const std::string &host) {
             configure_valid_snapshot(event, key, host);
             auto *duplicate = event->mutable_block_snapshot()->add_blocks();
             *duplicate = event->block_snapshot().blocks(0);
         }},
    };

    for (size_t index = 0; index < cases.size(); ++index) {
        const auto &test_case = cases[index];
        SCOPED_TRACE(test_case.name);
        const std::string host = "192.168.12." + std::to_string(index + 1) + ":8080";
        const int64_t key = 95'000 + static_cast<int64_t>(index);
        ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

        proto::meta::ReportEventRequest request;
        request.set_instance_id("test_instance");
        request.set_host_ip_port(host);
        request.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);
        test_case.configure(request.add_events(), key, host);

        const auto [ec, response] = CallReportEvent(request, test_case.name);
        EXPECT_EQ(EC_PARTIAL_OK, ec);
        EXPECT_EQ(proto::meta::INVALID_ARGUMENT, response.header().status().code());
        ASSERT_EQ(1, response.item_results_size());
        EXPECT_EQ(proto::meta::INVALID_ARGUMENT, response.item_results(0));
        EXPECT_TRUE(response.committed_snapshot_version().empty());
        EXPECT_TRUE(response.snapshot_required());
        EXPECT_TRUE(event_backend->GetSnapshotVersion({"test_instance", host}).empty());
        EXPECT_TRUE(QueryRawEventReportUris(key).empty());
    }
}

TEST_F(CacheManagerTest, TestReportEventEmptySpecIsIsolatedFromCustomSpec) {
    const std::string host = "192.168.12.200:8080";
    const int64_t invalid_key = 95'900;
    const int64_t valid_key = 95'901;
    const std::shared_ptr<EventReportBackend> event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

    proto::meta::ReportEventRequest request = MakeAddRequest(host, invalid_key, "empty_spec");
    request.mutable_events(0)->mutable_block_add()->mutable_specs(0)->clear_name();
    *request.add_events() = MakeAddRequest(host, valid_key, "custom_add").events(0);
    request.mutable_events(1)->mutable_block_add()->mutable_specs(0)->set_name("F");

    const std::pair<ErrorCode, proto::meta::ReportEventResponse> result =
        CallReportEvent(request, "empty_spec_isolated");
    EXPECT_EQ(EC_PARTIAL_OK, result.first);
    const proto::meta::ReportEventResponse &response = result.second;
    EXPECT_EQ(proto::meta::INVALID_ARGUMENT, response.header().status().code());
    ASSERT_EQ(2, response.item_results_size());
    EXPECT_EQ(proto::meta::INVALID_ARGUMENT, response.item_results(0));
    EXPECT_EQ(proto::meta::OK, response.item_results(1));
    EXPECT_TRUE(QueryRawEventReportUris(invalid_key).empty());

    const KeyVector keys{valid_key};
    const auto expect_custom_spec = [&](const std::string &source) {
        const auto rows = QueryEventReportLocations(keys, {"F"});
        ASSERT_EQ(1u, rows.size());
        const CacheLocationViewVec &locations = rows.front().cache_locations_view();
        ASSERT_EQ(1u, locations.size());
        ASSERT_EQ(1u, locations.front().SpecCount());
        EXPECT_EQ("F", locations.front().SpecName(0));
        EXPECT_THAT(locations.front().SpecUriString(0), testing::HasSubstr("source=" + source));
    };
    expect_custom_spec("custom_add");

    request.clear_events();
    proto::meta::EventItem *deletion = request.add_events();
    deletion->set_event_type(proto::meta::EVENT_BLOCK_DELETE);
    deletion->mutable_block_delete()->set_block_key(std::to_string(valid_key));
    deletion->mutable_block_delete()->set_medium("mem");
    deletion->mutable_block_delete()->add_spec_names("F");
    ASSERT_EQ(EC_OK, CallReportEvent(request, "custom_delete").first);
    EXPECT_TRUE(QueryRawEventReportUris(valid_key).empty());

    request = MakeSnapshotRequest(host, {{valid_key, "custom_snapshot"}});
    request.mutable_events(0)->mutable_block_snapshot()->mutable_blocks(0)->mutable_specs(0)->set_name("F");
    ASSERT_EQ(EC_OK, CallReportEvent(request, "custom_snapshot").first);
    expect_custom_spec("custom_snapshot");
}

TEST_F(CacheManagerTest, TestReportEventAcceptsSignedAndUnsignedBlockKeySpellingsWithoutChangingBitPattern) {
    const std::string host = "192.168.12.100:8080";
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

    struct TestCase {
        const char *text;
        int64_t expected_key;
    };
    const std::vector<TestCase> cases = {
        {"0", 0},
        {"9223372036854775807", std::numeric_limits<int64_t>::max()},
        {"-9223372036854775808", std::numeric_limits<int64_t>::min()},
        {"9223372036854775808", std::numeric_limits<int64_t>::min()},
        {"-1", -1},
        {"18446744073709551615", -1},
    };

    for (size_t index = 0; index < cases.size(); ++index) {
        SCOPED_TRACE(cases[index].text);
        auto request = MakeAddRequest(host, 0, "block_key_boundary_" + std::to_string(index));
        request.mutable_events(0)->mutable_block_add()->set_block_key(cases[index].text);
        const auto [ec, response] = CallReportEvent(request, "block_key_boundary");
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(proto::meta::OK, response.header().status().code());
        EXPECT_FALSE(QueryRawEventReportUris(cases[index].expected_key).empty());
    }
}

TEST_F(CacheManagerTest, TestReportEventRejectsMismatchedPayloadsWithoutSideEffects) {
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);

    using ConfigurePayload = std::function<void(proto::meta::EventItem *)>;
    struct TestCase {
        const char *name;
        proto::meta::ReportEventType event_type;
        ConfigurePayload configure_payload;
        bool pre_register;
    };
    const std::vector<TestCase> cases = {
        {"unspecified_without_payload", proto::meta::EVENT_UNSPECIFIED, {}, true},
        {"register_without_payload", proto::meta::EVENT_NODE_REGISTER, {}, false},
        {"register_with_heartbeat_payload",
         proto::meta::EVENT_NODE_REGISTER,
         [](auto *event) { event->mutable_heartbeat(); },
         false},
        {"heartbeat_without_payload", proto::meta::EVENT_HEARTBEAT, {}, true},
        {"heartbeat_with_register_payload",
         proto::meta::EVENT_HEARTBEAT,
         [](auto *event) { event->mutable_node_register()->add_mediums("mem"); },
         true},
        {"host_down_without_payload", proto::meta::EVENT_HOST_DOWN, {}, true},
        {"host_down_with_heartbeat_payload",
         proto::meta::EVENT_HOST_DOWN,
         [](auto *event) { event->mutable_heartbeat(); },
         true},
        {"add_without_payload", proto::meta::EVENT_BLOCK_ADD, {}, true},
        {"delete_without_payload", proto::meta::EVENT_BLOCK_DELETE, {}, true},
        {"snapshot_without_payload", proto::meta::EVENT_BLOCK_SNAPSHOT, {}, true},
    };

    for (size_t index = 0; index < cases.size(); ++index) {
        const auto &test_case = cases[index];
        SCOPED_TRACE(test_case.name);
        const std::string host = "192.168.11." + std::to_string(index + 1) + ":8080";
        if (test_case.pre_register) {
            ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));
        }

        proto::meta::ReportEventRequest request;
        request.set_instance_id("test_instance");
        request.set_host_ip_port(host);
        request.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);
        auto *event = request.add_events();
        event->set_event_type(test_case.event_type);
        if (test_case.configure_payload) {
            test_case.configure_payload(event);
        }

        const auto [ec, response] = CallReportEvent(request, test_case.name);
        EXPECT_EQ(EC_PARTIAL_OK, ec);
        EXPECT_EQ(proto::meta::INVALID_ARGUMENT, response.header().status().code());
        ASSERT_EQ(1, response.item_results_size());
        EXPECT_EQ(proto::meta::INVALID_ARGUMENT, response.item_results(0));
        EXPECT_TRUE(response.committed_snapshot_version().empty());
        EXPECT_TRUE(response.snapshot_required());
        EXPECT_TRUE(event_backend->GetSnapshotVersion({"test_instance", host}).empty());
        EXPECT_EQ(test_case.pre_register, event_backend->IsNodeRegistered("test_instance", host));
    }

    // A malformed REGISTER is isolated to that item. Registration is not a
    // data-plane prerequisite, so a later valid mutation still lazily
    // restores the reporter and is applied.
    const std::string mixed_host = "192.168.11.200:8080";
    const int64_t mixed_key = 95'900;
    proto::meta::ReportEventRequest mixed_request;
    mixed_request.set_instance_id("test_instance");
    mixed_request.set_host_ip_port(mixed_host);
    mixed_request.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);
    auto *bad_register = mixed_request.add_events();
    bad_register->set_event_type(proto::meta::EVENT_NODE_REGISTER);
    bad_register->mutable_heartbeat();
    *mixed_request.add_events() = MakeAddRequest(mixed_host, mixed_key, "must_not_write").events(0);

    const auto [mixed_ec, mixed_response] = CallReportEvent(mixed_request, "mismatched_register_then_delta");
    EXPECT_EQ(EC_PARTIAL_OK, mixed_ec);
    EXPECT_EQ(proto::meta::INVALID_ARGUMENT, mixed_response.header().status().code());
    ASSERT_EQ(2, mixed_response.item_results_size());
    EXPECT_EQ(proto::meta::INVALID_ARGUMENT, mixed_response.item_results(0));
    EXPECT_EQ(proto::meta::OK, mixed_response.item_results(1));
    EXPECT_TRUE(event_backend->IsNodeRegistered("test_instance", mixed_host));
    EXPECT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(
        event_backend->GetSnapshotVersion({"test_instance", mixed_host})));
    EXPECT_FALSE(QueryRawEventReportUris(mixed_key).empty());
}

TEST_F(CacheManagerTest, TestReportEventRejectsRequestShapeBeforeAnySideEffect) {
    auto event_backend = InstallEventReportBackend();
    ASSERT_NE(nullptr, event_backend);
    const std::string host = "192.168.13.1:8080";
    const int64_t key = 96'001;
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

    auto expect_request_rejected = [&](proto::meta::ReportEventRequest request, const char *trace_id) {
        SCOPED_TRACE(trace_id);
        const auto [ec, response] = CallReportEvent(request, trace_id);
        EXPECT_EQ(EC_BADARGS, ec);
        EXPECT_EQ(proto::meta::INVALID_ARGUMENT, response.header().status().code());
        EXPECT_EQ(0, response.item_results_size());
        EXPECT_TRUE(event_backend->GetSnapshotVersion({"test_instance", host}).empty());
        EXPECT_TRUE(QueryRawEventReportUris(key).empty());
    };

    auto snapshot_and_delta = MakeSnapshotRequest(host, {{key, "snapshot"}});
    *snapshot_and_delta.add_events() = MakeAddRequest(host, key, "delta").events(0);
    expect_request_rejected(std::move(snapshot_and_delta), "snapshot_and_delta");

    auto two_snapshots = MakeSnapshotRequest(host, {});
    *two_snapshots.add_events() = MakeSnapshotRequest(host, {}).events(0);
    expect_request_rejected(std::move(two_snapshots), "two_snapshots");

    proto::meta::ReportEventRequest host_down_and_heartbeat;
    host_down_and_heartbeat.set_instance_id("test_instance");
    host_down_and_heartbeat.set_host_ip_port(host);
    host_down_and_heartbeat.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);
    auto *host_down = host_down_and_heartbeat.add_events();
    host_down->set_event_type(proto::meta::EVENT_HOST_DOWN);
    host_down->mutable_host_down();
    auto *heartbeat = host_down_and_heartbeat.add_events();
    heartbeat->set_event_type(proto::meta::EVENT_HEARTBEAT);
    heartbeat->mutable_heartbeat();
    expect_request_rejected(std::move(host_down_and_heartbeat), "host_down_and_heartbeat");
    EXPECT_TRUE(event_backend->IsNodeRegistered("test_instance", host));
    EXPECT_TRUE(event_backend->IsNodeAvailable("test_instance", host));
}

TEST_F(CacheManagerTest, TestReportEventFirstDeltaMetadataFailureReportsFailureAndReusesGeneration) {
    const std::string host = "192.168.13.2:8080";
    const int64_t key = 96'002;
    auto event_backend = InstallEventReportBackend();
    auto *meta_backend = InstallControllableMetaBackend();
    ASSERT_NE(nullptr, event_backend);
    ASSERT_NE(nullptr, meta_backend);
    ASSERT_EQ(EC_OK, event_backend->RegisterNode("test_instance", host, {"mem"}));

    meta_backend->FailKeyOnNextUpsert(key);
    const auto [failed_ec, failed] =
        CallReportEvent(MakeAddRequest(host, key, "first_write_fails"), "first_delta_metadata_failure");
    EXPECT_EQ(EC_PARTIAL_OK, failed_ec);
    EXPECT_EQ(proto::meta::INTERNAL_ERROR, failed.header().status().code());
    ASSERT_EQ(1, failed.item_results_size());
    EXPECT_EQ(proto::meta::INTERNAL_ERROR, failed.item_results(0));
    const std::string generation = failed.committed_snapshot_version();
    EXPECT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(generation));
    EXPECT_TRUE(failed.snapshot_required());
    EXPECT_EQ(generation, event_backend->GetSnapshotVersion({"test_instance", host}));
    EXPECT_TRUE(QueryEventReportUris({key}).empty());

    const auto [retry_ec, retry] =
        CallReportEvent(MakeAddRequest(host, key, "first_write_retry"), "first_delta_metadata_retry");
    ASSERT_EQ(EC_OK, retry_ec);
    EXPECT_EQ(generation, retry.committed_snapshot_version());
    EXPECT_FALSE(retry.snapshot_required());
    const auto visible = QueryEventReportUris({key});
    ASSERT_EQ(1u, visible.size());
    EXPECT_NE(std::string::npos, visible.front().find("source=first_write_retry"));
    EXPECT_NE(std::string::npos, visible.front().find("s_v=" + generation));
}

TEST_F(CacheManagerTest, TestReportEventRejectsInvalidRequestsAndMapsItemErrors) {
    auto add_register_event = [](proto::meta::ReportEventRequest &request) {
        auto *event = request.add_events();
        event->set_event_type(proto::meta::EVENT_NODE_REGISTER);
        event->mutable_node_register()->add_mediums("mem");
    };

    {
        proto::meta::ReportEventRequest request;
        request.set_host_ip_port("10.0.0.30:8080");
        request.set_storage_type(proto::meta::ST_EVENT_REPORT_L1P5);
        add_register_event(request);

        proto::meta::ReportEventResponse response;
        EXPECT_EQ(EC_BADARGS, cache_manager_->ReportEvent(request_context_.get(), &request, &response));
        EXPECT_EQ(proto::meta::INVALID_ARGUMENT, response.header().status().code());
        EXPECT_EQ(0, response.item_results_size());
    }

    {
        proto::meta::ReportEventRequest request;
        request.set_instance_id("test_instance");
        request.set_host_ip_port("10.0.0.30:8080");
        add_register_event(request);

        proto::meta::ReportEventResponse response;
        EXPECT_EQ(EC_BADARGS, cache_manager_->ReportEvent(request_context_.get(), &request, &response));
        EXPECT_EQ(proto::meta::INVALID_ARGUMENT, response.header().status().code());
        EXPECT_EQ("storage_type is required", response.header().status().message());
    }

    {
        proto::meta::ReportEventRequest request;
        request.set_instance_id("test_instance");
        request.set_host_ip_port("10.0.0.30:8080");
        request.set_storage_type(proto::meta::ST_NFS);
        add_register_event(request);

        proto::meta::ReportEventResponse response;
        EXPECT_EQ(EC_BADARGS, cache_manager_->ReportEvent(request_context_.get(), &request, &response));
        EXPECT_EQ(proto::meta::INVALID_ARGUMENT, response.header().status().code());
    }

    {
        proto::meta::ReportEventRequest request;
        request.set_instance_id("test_instance");
        request.set_host_ip_port("10.0.0.30:8080");
        // 263 has the same low byte as ST_EVENT_REPORT_L1P5 (7). It must remain
        // an unsupported open-enum value rather than being truncated and
        // routed to a real backend.
        request.set_storage_type(static_cast<proto::meta::StorageType>(263));
        add_register_event(request);

        proto::meta::ReportEventResponse response;
        EXPECT_EQ(EC_BADARGS, cache_manager_->ReportEvent(request_context_.get(), &request, &response));
        EXPECT_EQ(proto::meta::INVALID_ARGUMENT, response.header().status().code());
        EXPECT_EQ("unsupported event-report storage_type: 263", response.header().status().message());
    }

    {
        proto::meta::ReportEventRequest request;
        request.set_instance_id("missing_instance");
        request.set_host_ip_port("10.0.0.30:8080");
        request.set_storage_type(proto::meta::ST_EVENT_REPORT_L1P5);
        add_register_event(request);

        proto::meta::ReportEventResponse response;
        EXPECT_EQ(EC_INSTANCE_NOT_EXIST, cache_manager_->ReportEvent(request_context_.get(), &request, &response));
        EXPECT_EQ(proto::meta::INSTANCE_NOT_EXIST, response.header().status().code());
    }

    auto event_backend = std::make_shared<EventReportBackend>(cache_manager_->metrics_registry_);
    StorageConfig config;
    config.set_global_unique_name("event_backend_errors");
    config.set_type(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5);
    config.set_storage_spec(std::make_shared<EventReportStorageSpec>());
    ASSERT_EQ(EC_OK, event_backend->Open(config, "test_trace"));
    registry_manager_->data_storage_manager_->storage_map_["event_backend_errors"] = event_backend;
    registry_manager_->instance_group_configs_["default"]->set_event_report_storage_candidates(
        {"event_backend_errors"});

    {
        proto::meta::ReportEventRequest request;
        request.set_instance_id("test_instance");
        request.set_host_ip_port("10.0.0.30#8080");
        request.set_storage_type(proto::meta::ST_EVENT_REPORT_L1P5);
        add_register_event(request);

        proto::meta::ReportEventResponse response;
        EXPECT_EQ(EC_BADARGS, cache_manager_->ReportEvent(request_context_.get(), &request, &response));
        EXPECT_EQ(proto::meta::INVALID_ARGUMENT, response.header().status().code());
        EXPECT_FALSE(event_backend->IsNodeRegistered("test_instance", "10.0.0.30#8080"));
    }

    {
        proto::meta::ReportEventRequest request;
        request.set_instance_id("test_instance");
        request.set_host_ip_port("10.0.0.30:8080");
        request.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);
        add_register_event(request);

        proto::meta::ReportEventResponse response;
        EXPECT_EQ(EC_INSTANCE_NOT_EXIST, cache_manager_->ReportEvent(request_context_.get(), &request, &response));
        EXPECT_EQ(proto::meta::INSTANCE_NOT_EXIST, response.header().status().code());
        EXPECT_FALSE(event_backend->IsNodeAvailable("test_instance", "10.0.0.30:8080"));
    }

    {
        proto::meta::ReportEventRequest request;
        request.set_instance_id("test_instance");
        request.set_host_ip_port("10.0.0.30:8080");
        request.set_storage_type(proto::meta::ST_EVENT_REPORT_L1P5);
        add_register_event(request);

        auto *invalid_add = request.add_events();
        invalid_add->set_event_type(proto::meta::EVENT_BLOCK_ADD);
        invalid_add->mutable_block_add()->set_block_key("100");
        invalid_add->mutable_block_add()->set_medium("mem");

        proto::meta::ReportEventResponse response;
        EXPECT_EQ(EC_PARTIAL_OK, cache_manager_->ReportEvent(request_context_.get(), &request, &response));
        EXPECT_EQ(proto::meta::INVALID_ARGUMENT, response.header().status().code());
        ASSERT_EQ(2, response.item_results_size());
        EXPECT_EQ(proto::meta::OK, response.item_results(0));
        EXPECT_EQ(proto::meta::INVALID_ARGUMENT, response.item_results(1));
        EXPECT_TRUE(event_backend->IsNodeAvailable("test_instance", "10.0.0.30:8080"));
    }

    {
        proto::meta::ReportEventRequest request;
        request.set_instance_id("test_instance");
        request.set_host_ip_port("10.0.0.30:8080");
        request.set_storage_type(proto::meta::ST_EVENT_REPORT_L1P5);
        auto *invalid_add = request.add_events();
        invalid_add->set_event_type(proto::meta::EVENT_BLOCK_ADD);
        invalid_add->mutable_block_add()->set_block_key("101");
        invalid_add->mutable_block_add()->set_medium("mem#invalid");
        auto *spec = invalid_add->mutable_block_add()->add_specs();
        spec->set_name("tp0");
        spec->set_uri("event_report://10.0.0.30:8080/mem");

        proto::meta::ReportEventResponse response;
        EXPECT_EQ(EC_PARTIAL_OK, cache_manager_->ReportEvent(request_context_.get(), &request, &response));
        EXPECT_EQ(proto::meta::INVALID_ARGUMENT, response.header().status().code());
        EXPECT_TRUE(event_backend->GetSnapshotVersion({"test_instance", "10.0.0.30:8080"}).empty());
    }

    {
        proto::meta::ReportEventRequest request;
        request.set_instance_id("test_instance");
        request.set_host_ip_port("10.0.0.30:8080");
        request.set_storage_type(proto::meta::ST_EVENT_REPORT_L1P5);
        auto *snapshot_event = request.add_events();
        snapshot_event->set_event_type(proto::meta::EVENT_BLOCK_SNAPSHOT);
        auto *block = snapshot_event->mutable_block_snapshot()->add_blocks();
        block->set_block_key("102");
        block->set_medium("mem#invalid");
        auto *spec = block->add_specs();
        spec->set_name("tp0");
        spec->set_uri("event_report://10.0.0.30:8080/mem");

        proto::meta::ReportEventResponse response;
        EXPECT_EQ(EC_PARTIAL_OK, cache_manager_->ReportEvent(request_context_.get(), &request, &response));
        EXPECT_EQ(proto::meta::INVALID_ARGUMENT, response.header().status().code());
        EXPECT_TRUE(event_backend->GetSnapshotVersion({"test_instance", "10.0.0.30:8080"}).empty());
    }

    ASSERT_EQ(EC_OK, event_backend->Close());
}

TEST_F(CacheManagerTest, TestReportEventBlockAddMergesLocationSpecs) {
    auto expected_reg = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    const std::string instance_id = "test_report_event_merge";
    std::vector<LocationSpecInfo> location_spec_infos = {
        LocationSpecInfo("linear_0", 512),
        LocationSpecInfo("linear_1", 512),
        LocationSpecInfo("full_3", 512),
    };
    ASSERT_EQ(expected_reg,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               instance_id,
                                               64,
                                               location_spec_infos,
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_UNSPECIFIED));

    auto event_backend = std::make_shared<EventReportBackend>(cache_manager_->metrics_registry_);
    {
        StorageConfig cfg;
        cfg.set_global_unique_name("event_backend_default");
        cfg.set_type(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5);
        cfg.set_storage_spec(std::make_shared<EventReportStorageSpec>());
        event_backend->Open(cfg, "test_trace");
    }
    registry_manager_->data_storage_manager_->storage_map_["event_backend_default"] = event_backend;
    registry_manager_->instance_group_configs_["default"]->set_event_report_storage_candidates(
        {"event_backend_default"});

    const std::string host = "10.0.0.9:8080";
    const std::string snapshot_version = InitializeEventReporter(instance_id, host, proto::meta::ST_EVENT_REPORT_L1P5);
    auto report_specs =
        [&](int64_t key, const std::string &medium, const std::vector<std::vector<LocationSpec>> &spec_groups) {
            proto::meta::ReportEventRequest req;
            req.set_instance_id(instance_id);
            req.set_host_ip_port(host);
            req.set_storage_type(proto::meta::ST_EVENT_REPORT_L1P5);

            for (const auto &specs : spec_groups) {
                auto *ev = req.add_events();
                ev->set_event_type(proto::meta::EVENT_BLOCK_ADD);
                auto *ba = ev->mutable_block_add();
                ba->set_block_key(std::to_string(key));
                ba->set_medium(medium);
                for (const auto &input_spec : specs) {
                    auto *spec = ba->add_specs();
                    spec->set_name(input_spec.name());
                    spec->set_uri(input_spec.uri());
                }
            }

            proto::meta::ReportEventResponse resp;
            ASSERT_EQ(EC_OK, cache_manager_->ReportEvent(request_context_.get(), &req, &resp));
        };

    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher(instance_id);
    ASSERT_NE(nullptr, meta_searcher);

    auto get_location_map = [&](int64_t key) {
        std::vector<CacheLocationMap> location_maps;
        BlockMask mask = static_cast<size_t>(0);
        EXPECT_EQ(EC_OK, meta_searcher->BatchGetLocation(request_context_.get(), {key}, mask, location_maps));
        EXPECT_EQ(1u, location_maps.size());
        return location_maps.empty() ? CacheLocationMap() : location_maps[0];
    };
    auto versioned_uri = [&](const std::string &raw_uri) {
        std::string result;
        EXPECT_TRUE(SnapshotUriUtils::AddSnapshotVersionToUri(raw_uri, snapshot_version, result));
        return result;
    };
    const std::string mem_uri = versioned_uri("event_report://10.0.0.9:8080/mem");
    const std::string disk_uri = versioned_uri("event_report://10.0.0.9:8080/disk");

    // Case 1: one BlockAdd can create one CacheLocation with multiple specs.
    const int64_t multi_spec_key = 9001;
    report_specs(multi_spec_key,
                 "mem",
                 {{LocationSpec("linear_0", "event_report://10.0.0.9:8080/mem"),
                   LocationSpec("linear_1", "event_report://10.0.0.9:8080/mem")}});
    {
        auto location_map = get_location_map(multi_spec_key);
        ASSERT_EQ(1u, location_map.size());
        const std::string location_id = event_backend->BuildLocationId("mem", host);
        auto loc_it = location_map.find(location_id);
        ASSERT_NE(location_map.end(), loc_it);
        ASSERT_TRUE(loc_it->second);
        EXPECT_EQ(2u, loc_it->second->spec_size());
        std::map<std::string, std::string> spec_uris = SpecUrisByName(*loc_it->second);
        ASSERT_EQ(2u, spec_uris.size());
        EXPECT_EQ(mem_uri, spec_uris["linear_0"]);
        EXPECT_EQ(mem_uri, spec_uris["linear_1"]);
    }

    // Case 2: later reports append new specs and overwrite same-name specs.
    report_specs(multi_spec_key, "mem", {{LocationSpec("linear_0", "event_report://10.0.0.9:8080/mem")}});
    report_specs(multi_spec_key, "mem", {{LocationSpec("full_3", "event_report://10.0.0.9:8080/mem")}});
    {
        auto location_map = get_location_map(multi_spec_key);
        ASSERT_EQ(1u, location_map.size());
        const std::string location_id = event_backend->BuildLocationId("mem", host);
        auto loc_it = location_map.find(location_id);
        ASSERT_NE(location_map.end(), loc_it);
        ASSERT_TRUE(loc_it->second);
        EXPECT_EQ(3u, loc_it->second->spec_size());
        std::map<std::string, std::string> spec_uris = SpecUrisByName(*loc_it->second);
        ASSERT_EQ(3u, spec_uris.size());
        EXPECT_EQ(mem_uri, spec_uris["linear_0"]);
        EXPECT_EQ(mem_uri, spec_uris["linear_1"]);
        EXPECT_EQ(mem_uri, spec_uris["full_3"]);
    }

    // Case 3: multiple BlockAdd events for the same key in one request are merged before writing meta.
    const int64_t same_request_key = 9002;
    report_specs(same_request_key,
                 "mem",
                 {{LocationSpec("linear_0", "event_report://10.0.0.9:8080/mem")},
                  {LocationSpec("linear_1", "event_report://10.0.0.9:8080/mem")},
                  {LocationSpec("linear_0", "event_report://10.0.0.9:8080/mem")}});
    {
        auto location_map = get_location_map(same_request_key);
        ASSERT_EQ(1u, location_map.size());
        const std::string location_id = event_backend->BuildLocationId("mem", host);
        auto loc_it = location_map.find(location_id);
        ASSERT_NE(location_map.end(), loc_it);
        ASSERT_TRUE(loc_it->second);
        EXPECT_EQ(2u, loc_it->second->spec_size());
        std::map<std::string, std::string> spec_uris = SpecUrisByName(*loc_it->second);
        ASSERT_EQ(2u, spec_uris.size());
        EXPECT_EQ(mem_uri, spec_uris["linear_0"]);
        EXPECT_EQ(mem_uri, spec_uris["linear_1"]);
    }

    // Case 4: same key with different medium uses different location_id and does not merge into one CacheLocation.
    const int64_t multi_medium_key = 9003;
    report_specs(multi_medium_key, "mem", {{LocationSpec("linear_0", "event_report://10.0.0.9:8080/mem")}});
    report_specs(multi_medium_key, "disk", {{LocationSpec("linear_1", "event_report://10.0.0.9:8080/disk")}});
    {
        auto location_map = get_location_map(multi_medium_key);
        ASSERT_EQ(2u, location_map.size());

        const std::string mem_location_id = event_backend->BuildLocationId("mem", host);
        const std::string disk_location_id = event_backend->BuildLocationId("disk", host);
        auto mem_it = location_map.find(mem_location_id);
        auto disk_it = location_map.find(disk_location_id);
        ASSERT_NE(location_map.end(), mem_it);
        ASSERT_NE(location_map.end(), disk_it);
        ASSERT_TRUE(mem_it->second);
        ASSERT_TRUE(disk_it->second);

        std::map<std::string, std::string> mem_specs = SpecUrisByName(*mem_it->second);
        std::map<std::string, std::string> disk_specs = SpecUrisByName(*disk_it->second);
        ASSERT_EQ(1u, mem_specs.size());
        ASSERT_EQ(1u, disk_specs.size());
        EXPECT_EQ(mem_uri, mem_specs["linear_0"]);
        EXPECT_EQ(disk_uri, disk_specs["linear_1"]);
    }

    // Case 5: all blocks for one reporter/medium in a request retain the same
    // immutable location-id string instead of allocating one copy per block.
    const int64_t interned_key_a = 9004;
    const int64_t interned_key_b = 9005;
    {
        proto::meta::ReportEventRequest req;
        req.set_instance_id(instance_id);
        req.set_host_ip_port(host);
        req.set_storage_type(proto::meta::ST_EVENT_REPORT_L1P5);
        for (const int64_t key : {interned_key_a, interned_key_b}) {
            auto *event = req.add_events();
            event->set_event_type(proto::meta::EVENT_BLOCK_ADD);
            auto *add = event->mutable_block_add();
            add->set_block_key(std::to_string(key));
            add->set_medium("mem");
            auto *spec = add->add_specs();
            spec->set_name("linear_0");
            spec->set_uri("event_report://10.0.0.9:8080/mem");
        }
        proto::meta::ReportEventResponse resp;
        ASSERT_EQ(EC_OK, cache_manager_->ReportEvent(request_context_.get(), &req, &resp));
    }
    const auto interned_a = get_location_map(interned_key_a);
    const auto interned_b = get_location_map(interned_key_b);
    const std::string mem_location_id = event_backend->BuildLocationId("mem", host);
    ASSERT_EQ(1u, interned_a.size());
    ASSERT_EQ(1u, interned_b.size());
    ASSERT_TRUE(interned_a.at(mem_location_id));
    ASSERT_TRUE(interned_b.at(mem_location_id));
    EXPECT_EQ(&interned_a.at(mem_location_id)->id(), &interned_b.at(mem_location_id)->id());
}

TEST_F(CacheManagerTest, TestReportEventL1P5L2BlockAddAreIsolated) {
    auto expected_reg = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    const std::string instance_id = "test_report_event_l1p5_l2";
    std::vector<LocationSpecInfo> location_spec_infos = {
        LocationSpecInfo("linear_0", 512),
        LocationSpecInfo("linear_1", 512),
    };
    ASSERT_EQ(expected_reg,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               instance_id,
                                               64,
                                               location_spec_infos,
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_UNSPECIFIED));

    auto make_backend = [&](const std::string &name, DataStorageType type) {
        auto backend = std::make_shared<EventReportBackend>(cache_manager_->metrics_registry_);
        StorageConfig cfg;
        cfg.set_global_unique_name(name);
        cfg.set_type(type);
        cfg.set_storage_spec(std::make_shared<EventReportStorageSpec>());
        return std::make_pair(backend, backend->Open(cfg, "test_trace"));
    };

    auto l1p5_backend_result = make_backend("event_backend_l1p5", DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5);
    ASSERT_EQ(EC_OK, l1p5_backend_result.second);
    auto l2_backend_result = make_backend("event_backend_l2", DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2);
    ASSERT_EQ(EC_OK, l2_backend_result.second);
    auto l1p5_backend = l1p5_backend_result.first;
    auto l2_backend = l2_backend_result.first;
    registry_manager_->data_storage_manager_->storage_map_["event_backend_l1p5"] = l1p5_backend;
    registry_manager_->data_storage_manager_->storage_map_["event_backend_l2"] = l2_backend;
    registry_manager_->instance_group_configs_["default"]->set_event_report_storage_candidates(
        {"event_backend_l1p5", "event_backend_l2"});

    const std::string host = "10.0.0.11:8080";
    const int64_t key = 9201;
    const std::string l1p5_version = InitializeEventReporter(instance_id, host, proto::meta::ST_EVENT_REPORT_L1P5);
    const std::string l2_version = InitializeEventReporter(instance_id, host, proto::meta::ST_EVENT_REPORT_L2);
    auto report_one = [&](proto::meta::StorageType storage_type, const std::string &spec_name, const std::string &uri) {
        proto::meta::ReportEventRequest req;
        req.set_instance_id(instance_id);
        req.set_host_ip_port(host);
        req.set_storage_type(storage_type);
        auto *ev = req.add_events();
        ev->set_event_type(proto::meta::EVENT_BLOCK_ADD);
        auto *ba = ev->mutable_block_add();
        ba->set_block_key(std::to_string(key));
        ba->set_medium("mem");
        auto *spec = ba->add_specs();
        spec->set_name(spec_name);
        spec->set_uri(uri);
        proto::meta::ReportEventResponse resp;
        ASSERT_EQ(EC_OK, cache_manager_->ReportEvent(request_context_.get(), &req, &resp));
    };

    report_one(proto::meta::ST_EVENT_REPORT_L1P5, "linear_0", "event_report://10.0.0.11:8080/l1p5");
    report_one(proto::meta::ST_EVENT_REPORT_L2, "linear_1", "event_report://10.0.0.11:8080/l2");

    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher(instance_id);
    ASSERT_NE(nullptr, meta_searcher);
    std::vector<CacheLocationMap> location_maps;
    BlockMask mask = static_cast<size_t>(0);
    ASSERT_EQ(EC_OK, meta_searcher->BatchGetLocation(request_context_.get(), {key}, mask, location_maps));
    ASSERT_EQ(1u, location_maps.size());
    const auto &location_map = location_maps[0];
    ASSERT_EQ(2u, location_map.size());

    const std::string l1p5_location_id = l1p5_backend->BuildLocationId("mem", host);
    const std::string l2_location_id = l2_backend->BuildLocationId("mem", host);
    ASSERT_NE(l1p5_location_id, l2_location_id);
    auto l1p5_it = location_map.find(l1p5_location_id);
    auto l2_it = location_map.find(l2_location_id);
    ASSERT_NE(location_map.end(), l1p5_it);
    ASSERT_NE(location_map.end(), l2_it);
    ASSERT_TRUE(l1p5_it->second);
    ASSERT_TRUE(l2_it->second);

    EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, l1p5_it->second->type());
    EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, l2_it->second->type());
    ASSERT_EQ(1u, l1p5_it->second->SpecCount());
    ASSERT_EQ(1u, l2_it->second->SpecCount());
    EXPECT_EQ("linear_0", l1p5_it->second->SpecName(0));
    std::string expected_l1p5_uri;
    ASSERT_TRUE(SnapshotUriUtils::AddSnapshotVersionToUri(
        "event_report://10.0.0.11:8080/l1p5", l1p5_version, expected_l1p5_uri));
    EXPECT_EQ(expected_l1p5_uri, l1p5_it->second->SpecUriString(0));
    EXPECT_EQ("linear_1", l2_it->second->SpecName(0));
    std::string expected_l2_uri;
    ASSERT_TRUE(
        SnapshotUriUtils::AddSnapshotVersionToUri("event_report://10.0.0.11:8080/l2", l2_version, expected_l2_uri));
    EXPECT_EQ(expected_l2_uri, l2_it->second->SpecUriString(0));
}

TEST_F(CacheManagerTest, TestReportEventBlockDeleteRemovesLocationSpecs) {
    auto expected_reg = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    const std::string instance_id = "test_report_event_delete_specs";
    std::vector<LocationSpecInfo> location_spec_infos = {
        LocationSpecInfo("linear_0", 512),
        LocationSpecInfo("linear_1", 512),
        LocationSpecInfo("full_3", 512),
    };
    ASSERT_EQ(expected_reg,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               instance_id,
                                               64,
                                               location_spec_infos,
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_UNSPECIFIED));

    auto event_backend = std::make_shared<EventReportBackend>(cache_manager_->metrics_registry_);
    {
        StorageConfig cfg;
        cfg.set_global_unique_name("event_backend_delete");
        cfg.set_type(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5);
        cfg.set_storage_spec(std::make_shared<EventReportStorageSpec>());
        event_backend->Open(cfg, "test_trace");
    }
    registry_manager_->data_storage_manager_->storage_map_["event_backend_delete"] = event_backend;
    registry_manager_->instance_group_configs_["default"]->set_event_report_storage_candidates(
        {"event_backend_delete"});

    const std::string host = "10.0.0.10:8080";
    InitializeEventReporter(instance_id, host, proto::meta::ST_EVENT_REPORT_L1P5);
    auto report_add = [&](int64_t key, const std::string &medium, const std::vector<LocationSpec> &specs) {
        proto::meta::ReportEventRequest req;
        req.set_instance_id(instance_id);
        req.set_host_ip_port(host);
        req.set_storage_type(proto::meta::ST_EVENT_REPORT_L1P5);
        auto *ev = req.add_events();
        ev->set_event_type(proto::meta::EVENT_BLOCK_ADD);
        auto *ba = ev->mutable_block_add();
        ba->set_block_key(std::to_string(key));
        ba->set_medium(medium);
        for (const auto &input_spec : specs) {
            auto *spec = ba->add_specs();
            spec->set_name(input_spec.name());
            spec->set_uri(input_spec.uri());
        }
        proto::meta::ReportEventResponse resp;
        ASSERT_EQ(EC_OK, cache_manager_->ReportEvent(request_context_.get(), &req, &resp));
    };
    auto report_delete =
        [&](int64_t key, const std::string &medium, const std::vector<std::vector<std::string>> &spec_name_groups) {
            proto::meta::ReportEventRequest req;
            req.set_instance_id(instance_id);
            req.set_host_ip_port(host);
            req.set_storage_type(proto::meta::ST_EVENT_REPORT_L1P5);
            for (const auto &spec_names : spec_name_groups) {
                auto *ev = req.add_events();
                ev->set_event_type(proto::meta::EVENT_BLOCK_DELETE);
                auto *bd = ev->mutable_block_delete();
                bd->set_block_key(std::to_string(key));
                bd->set_medium(medium);
                for (const auto &spec_name : spec_names) {
                    bd->add_spec_names(spec_name);
                }
            }
            proto::meta::ReportEventResponse resp;
            ASSERT_EQ(EC_OK, cache_manager_->ReportEvent(request_context_.get(), &req, &resp));
        };

    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher(instance_id);
    ASSERT_NE(nullptr, meta_searcher);
    auto get_location_map = [&](int64_t key) {
        std::vector<CacheLocationMap> location_maps;
        BlockMask mask = static_cast<size_t>(0);
        EXPECT_EQ(EC_OK, meta_searcher->BatchGetLocation(request_context_.get(), {key}, mask, location_maps));
        EXPECT_EQ(1u, location_maps.size());
        return location_maps.empty() ? CacheLocationMap() : location_maps[0];
    };
    auto get_spec_names = [](const CacheLocationConstPtr &location) {
        std::set<std::string> spec_names;
        if (!location) {
            return spec_names;
        }
        for (size_t i = 0; i < location->SpecCount(); ++i) {
            spec_names.insert(location->SpecName(i));
        }
        return spec_names;
    };

    const int64_t partial_delete_key = 9101;
    report_add(partial_delete_key,
               "mem",
               {LocationSpec("linear_0", "event_report://10.0.0.10:8080/mem"),
                LocationSpec("linear_1", "event_report://10.0.0.10:8080/mem"),
                LocationSpec("full_3", "event_report://10.0.0.10:8080/mem")});

    report_delete(partial_delete_key, "mem", {{"linear_0"}});
    {
        auto location_map = get_location_map(partial_delete_key);
        ASSERT_EQ(1u, location_map.size());
        const auto location_id = event_backend->BuildLocationId("mem", host);
        auto loc_it = location_map.find(location_id);
        ASSERT_NE(location_map.end(), loc_it);
        EXPECT_EQ((std::set<std::string>{"linear_1", "full_3"}), get_spec_names(loc_it->second));
        EXPECT_EQ(2u, loc_it->second->spec_size());
    }

    report_delete(partial_delete_key, "mem", {{"linear_1"}, {"full_3"}});
    {
        auto location_map = get_location_map(partial_delete_key);
        EXPECT_TRUE(location_map.empty());
    }

    const int64_t multi_medium_key = 9103;
    report_add(multi_medium_key, "mem", {LocationSpec("linear_0", "event_report://10.0.0.10:8080/mem")});
    report_add(multi_medium_key, "disk", {LocationSpec("linear_1", "event_report://10.0.0.10:8080/disk")});
    report_delete(multi_medium_key, "mem", {{"linear_0"}});
    {
        auto location_map = get_location_map(multi_medium_key);
        ASSERT_EQ(1u, location_map.size());
        const auto disk_location_id = event_backend->BuildLocationId("disk", host);
        auto disk_it = location_map.find(disk_location_id);
        ASSERT_NE(location_map.end(), disk_it);
        EXPECT_EQ((std::set<std::string>{"linear_1"}), get_spec_names(disk_it->second));
    }
}

TEST_F(CacheManagerTest, TestGetCacheLocationsByBackend) {
    auto expected_reg = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    const std::string instance_id = "test_backend_selectors";
    auto location_spec_infos = createLocationSpecInfos();
    location_spec_infos.emplace_back("full_0", 512);
    location_spec_infos.emplace_back("linear_1", 512);
    location_spec_infos.emplace_back("linear_2", 512);
    location_spec_infos.emplace_back("linear_3", 512);
    ASSERT_EQ(expected_reg,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               instance_id,
                                               64,
                                               location_spec_infos,
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_UNSPECIFIED));

    std::vector<int64_t> all_keys{300, 400, 500, 600, 700};

    // Write NFS locations for a subset of keys (non-contiguous: 300, 500, 700)
    std::vector<int64_t> nfs_keys{300, 500, 700};
    {
        auto [ec, swci] =
            cache_manager_->StartWriteCache(request_context_.get(), instance_id, nfs_keys, {}, {}, 100000000);
        ASSERT_EQ(EC_OK, ec);
        BlockMask bm = static_cast<size_t>(nfs_keys.size());
        ASSERT_EQ(EC_OK,
                  cache_manager_->FinishWriteCache(request_context_.get(), instance_id, swci.write_session_id(), bm));
    }

    // Set up EventReportBackend
    auto metrics_registry = cache_manager_->metrics_registry_;
    auto event_report_backend = std::make_shared<EventReportBackend>(metrics_registry);
    {
        StorageConfig er_config;
        er_config.set_global_unique_name("event_report_default");
        er_config.set_type(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2);
        er_config.set_storage_spec(std::make_shared<EventReportStorageSpec>());
        event_report_backend->Open(er_config, "test_trace");
    }
    auto dsm = registry_manager_->data_storage_manager_;
    dsm->storage_map_["event_report_default"] = event_report_backend;

    // Configure event_report_storage_candidates for the "default" instance group
    registry_manager_->instance_group_configs_["default"]->set_event_report_storage_candidates(
        {"event_report_default"});

    // Inject event report locations via ReportEvent
    struct PeerKeys {
        std::string host;
        std::vector<int64_t> keys;
    };
    std::vector<PeerKeys> peer_data = {
        {"192.168.1.1:8080", {300, 400, 600}},
        {"192.168.1.2:8080", {300, 400, 500, 600}},
        {"192.168.1.3:8080", {300}},
    };
    for (const auto &pd : peer_data) {
        InitializeEventReporter(instance_id, pd.host, proto::meta::ST_EVENT_REPORT_L2);
        proto::meta::ReportEventRequest req;
        req.set_instance_id(instance_id);
        req.set_host_ip_port(pd.host);
        req.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);

        for (int64_t key : pd.keys) {
            auto *ev = req.add_events();
            ev->set_event_type(proto::meta::EVENT_BLOCK_ADD);
            auto *ba = ev->mutable_block_add();
            ba->set_block_key(std::to_string(key));
            ba->set_medium("mem");
            auto *spec = ba->add_specs();
            spec->set_name("tp0");
            spec->set_uri("event_report://" + pd.host + "/mem");
        }

        proto::meta::ReportEventResponse resp;
        ASSERT_EQ(EC_OK, cache_manager_->ReportEvent(request_context_.get(), &req, &resp));
    }

    // --- Test 1: empty backend_selectors → returns EC_BADARGS ---
    {
        BlockMask bm = static_cast<size_t>(0);
        auto [ec, locs] = cache_manager_->GetCacheLocationsByBackend(
            request_context_.get(), instance_id, CacheManager::QueryType::QT_BATCH_GET, all_keys, {}, bm, 0, {}, {});
        ASSERT_EQ(EC_BADARGS, ec);
    }

    // Invalid, incompatible, and duplicate selectors fail closed instead of
    // silently behaving like weighted-random selection or duplicating output.
    for (const auto &selectors : std::vector<std::vector<BackendSelector>>{
             {{DataStorageType::DATA_STORAGE_TYPE_UNKNOWN, LocationSelectStrategy::LSS_WEIGHTED_RANDOM}},
             {{DataStorageType::DATA_STORAGE_TYPE_NFS, LocationSelectStrategy::LSS_UNSPECIFIED}},
             {{DataStorageType::DATA_STORAGE_TYPE_NFS, LocationSelectStrategy::LSS_V6D_PREFIX}},
             {{DataStorageType::DATA_STORAGE_TYPE_NFS, LocationSelectStrategy::LSS_WEIGHTED_RANDOM},
              {DataStorageType::DATA_STORAGE_TYPE_NFS, LocationSelectStrategy::LSS_WEIGHTED_RANDOM}},
         }) {
        BlockMask bm = static_cast<size_t>(0);
        auto [ec, locs] = cache_manager_->GetCacheLocationsByBackend(request_context_.get(),
                                                                     instance_id,
                                                                     CacheManager::QueryType::QT_BATCH_GET,
                                                                     all_keys,
                                                                     {},
                                                                     bm,
                                                                     0,
                                                                     {},
                                                                     selectors);
        EXPECT_EQ(EC_BADARGS, ec);
        EXPECT_TRUE(locs.empty());
    }

    // Invalid masks must fail closed. An omitted protobuf mask is represented
    // as an empty bool vector and remains backward-compatible with no mask.
    const std::vector<BackendSelector> nfs_selectors = {
        {DataStorageType::DATA_STORAGE_TYPE_NFS, LocationSelectStrategy::LSS_WEIGHTED_RANDOM},
    };
    for (const BlockMask &invalid_mask : std::vector<BlockMask>{
             BlockMaskOffset{all_keys.size() + 1},
             BlockMaskVector{true, false},
         }) {
        auto [ec, locs] = cache_manager_->GetCacheLocationsByBackend(request_context_.get(),
                                                                     instance_id,
                                                                     CacheManager::QueryType::QT_BATCH_GET,
                                                                     all_keys,
                                                                     {},
                                                                     invalid_mask,
                                                                     0,
                                                                     {},
                                                                     nfs_selectors);
        EXPECT_EQ(EC_BADARGS, ec);
        EXPECT_TRUE(locs.empty());
    }
    {
        const BlockMask implicit_empty_mask = BlockMaskVector{};
        auto [ec, locs] = cache_manager_->GetCacheLocationsByBackend(request_context_.get(),
                                                                     instance_id,
                                                                     CacheManager::QueryType::QT_BATCH_GET,
                                                                     all_keys,
                                                                     {},
                                                                     implicit_empty_mask,
                                                                     0,
                                                                     {},
                                                                     nfs_selectors);
        EXPECT_EQ(EC_OK, ec);
        EXPECT_EQ(all_keys.size(), locs.size());
    }

    // Masked entries stay positionally aligned but do not expose a remote
    // location. Both vector and prefix-offset forms are supported.
    for (const BlockMask &mask : std::vector<BlockMask>{
             BlockMaskVector{true, false, true, false, true},
             BlockMaskOffset{2},
         }) {
        auto [ec, locs] = cache_manager_->GetCacheLocationsByBackend(request_context_.get(),
                                                                     instance_id,
                                                                     CacheManager::QueryType::QT_BATCH_GET,
                                                                     all_keys,
                                                                     {},
                                                                     mask,
                                                                     0,
                                                                     {},
                                                                     nfs_selectors);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(all_keys.size(), locs.size());
        for (size_t i = 0; i < all_keys.size(); ++i) {
            if (IsIndexInMaskRange(mask, i)) {
                EXPECT_TRUE(locs[i].cache_locations_view().empty());
            }
        }
    }

    // --- Test 2: EVENT_REPORT PREFIX + NFS compose one complete prefix ---
    {
        std::vector<BackendSelector> selectors = {
            {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_PREFIX},
            {DataStorageType::DATA_STORAGE_TYPE_NFS, LocationSelectStrategy::LSS_WEIGHTED_RANDOM},
        };
        BlockMask bm = static_cast<size_t>(0);
        auto [ec, locs] = cache_manager_->GetCacheLocationsByBackend(request_context_.get(),
                                                                     instance_id,
                                                                     CacheManager::QueryType::QT_BATCH_GET,
                                                                     all_keys,
                                                                     {},
                                                                     bm,
                                                                     0,
                                                                     {},
                                                                     selectors);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(5u, locs.size());

        // Both peer_A and peer_B compose a full prefix with NFS. peer_B wins
        // because it covers more keys itself (300,400,500,600).
        // key 300 (index 0): event report + NFS = 2
        {
            const auto &kl = locs[0].cache_locations_view();
            ASSERT_EQ(2u, kl.size());
            EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_NFS, kl[0].type());
            EXPECT_NE(std::string::npos, kl[1].SpecUriString(0).find("192.168.1.2"));
        }
        // key 400 (index 1): event report only = 1 (no NFS for 400)
        {
            const auto &kl = locs[1].cache_locations_view();
            ASSERT_EQ(1u, kl.size());
            EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, kl[0].type());
            EXPECT_NE(std::string::npos, kl[0].SpecUriString(0).find("192.168.1.2"));
        }
        // key 500 (index 2): event report + NFS = 2
        {
            const auto &kl = locs[2].cache_locations_view();
            ASSERT_EQ(2u, kl.size());
            EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_NFS, kl[0].type());
            EXPECT_NE(std::string::npos, kl[1].SpecUriString(0).find("192.168.1.2"));
        }
        // key 600 (index 3): event report only = 1 (no NFS for 600)
        {
            const auto &kl = locs[3].cache_locations_view();
            ASSERT_EQ(1u, kl.size());
            EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, kl[0].type());
            EXPECT_NE(std::string::npos, kl[0].SpecUriString(0).find("192.168.1.2"));
        }
        // key 700 (index 4): NFS only = 1 (no event report peer has this key)
        {
            const auto &kl = locs[4].cache_locations_view();
            ASSERT_EQ(1u, kl.size());
            EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_NFS, kl[0].type());
        }
    }

    // --- Test 3: EVENT_REPORT COVERAGE scores only hits beyond the NFS base ---
    {
        std::vector<BackendSelector> selectors = {
            {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_COVERAGE},
            {DataStorageType::DATA_STORAGE_TYPE_NFS, LocationSelectStrategy::LSS_WEIGHTED_RANDOM},
        };
        BlockMask bm = static_cast<size_t>(0);
        auto [ec, locs] = cache_manager_->GetCacheLocationsByBackend(request_context_.get(),
                                                                     instance_id,
                                                                     CacheManager::QueryType::QT_BATCH_GET,
                                                                     all_keys,
                                                                     {},
                                                                     bm,
                                                                     0,
                                                                     {},
                                                                     selectors);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(5u, locs.size());

        // peer_A and peer_B each add 400 and 600 beyond the NFS base. peer_B
        // wins the tie because it covers more keys itself.
        // key 300 (index 0): event report + NFS = 2
        ASSERT_EQ(2u, locs[0].cache_locations_view().size());
        EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_NFS, locs[0].cache_locations_view()[0].type());
        EXPECT_NE(std::string::npos, locs[0].cache_locations_view()[1].SpecUriString(0).find("192.168.1.2"));
        // key 400 (index 1): event report only = 1
        ASSERT_EQ(1u, locs[1].cache_locations_view().size());
        EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, locs[1].cache_locations_view()[0].type());
        // key 500 (index 2): event report + NFS = 2
        ASSERT_EQ(2u, locs[2].cache_locations_view().size());
        EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_NFS, locs[2].cache_locations_view()[0].type());
        // key 600 (index 3): event report only = 1
        ASSERT_EQ(1u, locs[3].cache_locations_view().size());
        EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, locs[3].cache_locations_view()[0].type());
        // key 700 (index 4): NFS only = 1
        ASSERT_EQ(1u, locs[4].cache_locations_view().size());
        EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_NFS, locs[4].cache_locations_view()[0].type());
    }

    // --- Test 4: NFS WEIGHTED_RANDOM only (only keys 300,500,700 have NFS) ---
    {
        std::vector<BackendSelector> selectors = {
            {DataStorageType::DATA_STORAGE_TYPE_NFS, LocationSelectStrategy::LSS_WEIGHTED_RANDOM},
        };
        BlockMask bm = static_cast<size_t>(0);
        auto [ec, locs] = cache_manager_->GetCacheLocationsByBackend(request_context_.get(),
                                                                     instance_id,
                                                                     CacheManager::QueryType::QT_BATCH_GET,
                                                                     all_keys,
                                                                     {},
                                                                     bm,
                                                                     0,
                                                                     {},
                                                                     selectors);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(5u, locs.size());
        // key 300 (index 0): has NFS
        ASSERT_EQ(1u, locs[0].cache_locations_view().size());
        EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_NFS, locs[0].cache_locations_view()[0].type());
        // key 400 (index 1): no NFS
        EXPECT_TRUE(locs[1].cache_locations_view().empty());
        // key 500 (index 2): has NFS
        ASSERT_EQ(1u, locs[2].cache_locations_view().size());
        EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_NFS, locs[2].cache_locations_view()[0].type());
        // key 600 (index 3): no NFS
        EXPECT_TRUE(locs[3].cache_locations_view().empty());
        // key 700 (index 4): has NFS
        ASSERT_EQ(1u, locs[4].cache_locations_view().size());
        EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_NFS, locs[4].cache_locations_view()[0].type());
    }

    // --- Test 5: NFS at the first key lets PREFIX continue with one peer ---
    // keys = {700, 300, 400}; NFS exists for 700 and 300, not for 400
    {
        std::vector<int64_t> keys_no_er_first = {700, 300, 400};
        std::vector<BackendSelector> selectors = {
            {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_PREFIX},
            {DataStorageType::DATA_STORAGE_TYPE_NFS, LocationSelectStrategy::LSS_WEIGHTED_RANDOM},
        };
        BlockMask bm = static_cast<size_t>(0);
        auto [ec, locs] = cache_manager_->GetCacheLocationsByBackend(request_context_.get(),
                                                                     instance_id,
                                                                     CacheManager::QueryType::QT_BATCH_GET,
                                                                     keys_no_er_first,
                                                                     {},
                                                                     bm,
                                                                     0,
                                                                     {},
                                                                     selectors);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(3u, locs.size());
        // key 700 (index 0): NFS only = 1
        ASSERT_EQ(1u, locs[0].cache_locations_view().size());
        EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_NFS, locs[0].cache_locations_view()[0].type());
        // key 300 (index 1): peer_A + NFS = 2
        ASSERT_EQ(2u, locs[1].cache_locations_view().size());
        EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_NFS, locs[1].cache_locations_view()[0].type());
        EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, locs[1].cache_locations_view()[1].type());
        EXPECT_NE(std::string::npos, locs[1].cache_locations_view()[1].SpecUriString(0).find("192.168.1.1"));
        // key 400 (index 2): peer_A continues the combined prefix
        ASSERT_EQ(1u, locs[2].cache_locations_view().size());
        EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, locs[2].cache_locations_view()[0].type());
        EXPECT_NE(std::string::npos, locs[2].cache_locations_view()[0].SpecUriString(0).find("192.168.1.1"));
    }

    // --- Test 6: COVERAGE skips keys with no event report, NFS fills gaps independently ---
    // keys = {700, 300, 400}; NFS exists for 700 and 300, not for 400
    {
        std::vector<int64_t> keys_gap = {700, 300, 400};
        std::vector<BackendSelector> selectors = {
            {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_COVERAGE},
            {DataStorageType::DATA_STORAGE_TYPE_NFS, LocationSelectStrategy::LSS_WEIGHTED_RANDOM},
        };
        BlockMask bm = static_cast<size_t>(0);
        auto [ec, locs] = cache_manager_->GetCacheLocationsByBackend(request_context_.get(),
                                                                     instance_id,
                                                                     CacheManager::QueryType::QT_BATCH_GET,
                                                                     keys_gap,
                                                                     {},
                                                                     bm,
                                                                     0,
                                                                     {},
                                                                     selectors);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(3u, locs.size());
        // key 700 (index 0): NFS only = 1 (no event report peer)
        ASSERT_EQ(1u, locs[0].cache_locations_view().size());
        EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_NFS, locs[0].cache_locations_view()[0].type());
        // key 300 (index 1): event report + NFS = 2
        ASSERT_EQ(2u, locs[1].cache_locations_view().size());
        // key 400 (index 2): event report only = 1 (no NFS for 400)
        ASSERT_EQ(1u, locs[2].cache_locations_view().size());
        EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, locs[2].cache_locations_view()[0].type());
    }

    // --- Test 7: nonexistent keys → all empty ---
    {
        std::vector<int64_t> bad_keys = {99998, 99999};
        std::vector<BackendSelector> selectors = {
            {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_PREFIX},
            {DataStorageType::DATA_STORAGE_TYPE_NFS, LocationSelectStrategy::LSS_WEIGHTED_RANDOM},
        };
        BlockMask bm = static_cast<size_t>(0);
        auto [ec, locs] = cache_manager_->GetCacheLocationsByBackend(request_context_.get(),
                                                                     instance_id,
                                                                     CacheManager::QueryType::QT_BATCH_GET,
                                                                     bad_keys,
                                                                     {},
                                                                     bm,
                                                                     0,
                                                                     {},
                                                                     selectors);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(2u, locs.size());
        EXPECT_TRUE(locs[0].cache_locations_view().empty());
        EXPECT_TRUE(locs[1].cache_locations_view().empty());
    }

    // --- Test 8: non-empty location_spec_names must align one-to-one with query keys ---
    {
        std::vector<BackendSelector> selectors = {
            {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_COVERAGE},
        };
        BlockMask bm = static_cast<size_t>(0);
        auto [size_ec, size_locs] = cache_manager_->GetCacheLocationsByBackend(request_context_.get(),
                                                                               instance_id,
                                                                               CacheManager::QueryType::QT_BATCH_GET,
                                                                               {300, 400, 300},
                                                                               {},
                                                                               bm,
                                                                               0,
                                                                               {"full_0", "linear_1"},
                                                                               selectors);
        EXPECT_EQ(EC_BADARGS, size_ec);
        EXPECT_TRUE(size_locs.empty());

        auto [empty_ec, empty_locs] = cache_manager_->GetCacheLocationsByBackend(request_context_.get(),
                                                                                 instance_id,
                                                                                 CacheManager::QueryType::QT_BATCH_GET,
                                                                                 {300, 400, 300},
                                                                                 {},
                                                                                 bm,
                                                                                 0,
                                                                                 {"full_0", "", "linear_1"},
                                                                                 selectors);
        EXPECT_EQ(EC_BADARGS, empty_ec);
        EXPECT_TRUE(empty_locs.empty());
    }

    // --- Test 9: non-hybrid attention sends one full spec per key and uses prefix selection ---
    // Current group-aware Vineyard represents each FullAttention object as
    // (block key, full_0), preserving the original query order.
    {
        auto report_full_keys = [&](const std::string &host, const std::vector<int64_t> &keys) {
            proto::meta::ReportEventRequest req;
            req.set_instance_id(instance_id);
            req.set_host_ip_port(host);
            req.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);
            for (int64_t key : keys) {
                auto *ev = req.add_events();
                ev->set_event_type(proto::meta::EVENT_BLOCK_ADD);
                auto *ba = ev->mutable_block_add();
                ba->set_block_key(std::to_string(key));
                ba->set_medium("mem");
                auto *spec = ba->add_specs();
                spec->set_name("full_0");
                spec->set_uri("event_report://" + host + "/mem");
            }
            proto::meta::ReportEventResponse resp;
            ASSERT_EQ(EC_OK, cache_manager_->ReportEvent(request_context_.get(), &req, &resp));
        };

        const std::string full_prefix_host = "192.168.2.3:8080";
        const std::string short_full_host = "192.168.2.4:8080";
        InitializeEventReporter(instance_id, full_prefix_host, proto::meta::ST_EVENT_REPORT_L2);
        InitializeEventReporter(instance_id, short_full_host, proto::meta::ST_EVENT_REPORT_L2);
        report_full_keys(full_prefix_host, {900, 901});
        report_full_keys(short_full_host, {900});

        const std::vector<BackendSelector> selectors = {
            {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_PREFIX},
        };
        BlockMask block_mask = static_cast<size_t>(0);
        auto [ec, locs] = cache_manager_->GetCacheLocationsByBackend(request_context_.get(),
                                                                     instance_id,
                                                                     CacheManager::QueryType::QT_BATCH_GET,
                                                                     {900, 901, 902},
                                                                     {},
                                                                     block_mask,
                                                                     0,
                                                                     {"full_0", "full_0", "full_0"},
                                                                     selectors);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(3u, locs.size());
        for (size_t i = 0; i < 2; ++i) {
            const auto &key_locations = locs[i].cache_locations_view();
            ASSERT_EQ(1u, key_locations.size()) << "query index=" << i;
            ASSERT_EQ(1u, key_locations[0].SpecCount()) << "query index=" << i;
            EXPECT_EQ(1u, key_locations[0].spec_size()) << "query index=" << i;
            EXPECT_EQ("full_0", key_locations[0].SpecName(0)) << "query index=" << i;
            EXPECT_NE(std::string::npos, key_locations[0].SpecUriString(0).find(full_prefix_host))
                << "query index=" << i;
        }
        EXPECT_TRUE(locs[2].cache_locations_view().empty());
    }

    // --- Test 10: mixed-attention Mamba groups share one ordered best-effort query ---
    // Current Vineyard sends all group-aware objects from one lookup in their
    // original order. Different Mamba groups can therefore repeat the same block
    // key and are distinguished only by per-position location_spec_names.
    {
        auto report_specs = [&](const std::string &host, int64_t key, const std::vector<std::string> &spec_names) {
            proto::meta::ReportEventRequest req;
            req.set_instance_id(instance_id);
            req.set_host_ip_port(host);
            req.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);
            auto *ev = req.add_events();
            ev->set_event_type(proto::meta::EVENT_BLOCK_ADD);
            auto *ba = ev->mutable_block_add();
            ba->set_block_key(std::to_string(key));
            ba->set_medium("mem");
            for (const auto &spec_name : spec_names) {
                auto *spec = ba->add_specs();
                spec->set_name(spec_name);
                spec->set_uri("event_report://" + host + "/mem");
            }
            proto::meta::ReportEventResponse resp;
            ASSERT_EQ(EC_OK, cache_manager_->ReportEvent(request_context_.get(), &req, &resp));
        };

        const std::string linear_1_host = "192.168.2.1:8080";
        const std::string remaining_groups_host = "192.168.2.2:8080";
        InitializeEventReporter(instance_id, linear_1_host, proto::meta::ST_EVENT_REPORT_L2);
        InitializeEventReporter(instance_id, remaining_groups_host, proto::meta::ST_EVENT_REPORT_L2);
        report_specs(linear_1_host, 800, {"linear_1"});
        report_specs(linear_1_host, 801, {"linear_1"});
        report_specs(remaining_groups_host, 800, {"linear_2", "linear_3"});
        report_specs(remaining_groups_host, 801, {"linear_3"});

        const std::vector<BackendSelector> selectors = {
            {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_COVERAGE},
        };
        BlockMask block_mask = static_cast<size_t>(0);
        auto [ec, locs] =
            cache_manager_->GetCacheLocationsByBackend(request_context_.get(),
                                                       instance_id,
                                                       CacheManager::QueryType::QT_BATCH_GET,
                                                       {800, 801, 800, 800, 801},
                                                       {},
                                                       block_mask,
                                                       0,
                                                       {"linear_1", "linear_1", "linear_2", "linear_3", "linear_3"},
                                                       selectors);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(5u, locs.size());
        EXPECT_TRUE(locs[0].cache_locations_view().empty());
        EXPECT_TRUE(locs[1].cache_locations_view().empty());

        const std::vector<std::string> expected_specs = {"linear_2", "linear_3", "linear_3"};
        for (size_t i = 0; i < expected_specs.size(); ++i) {
            const auto &key_locations = locs[i + 2].cache_locations_view();
            ASSERT_EQ(1u, key_locations.size()) << "query index=" << i + 2;
            ASSERT_EQ(1u, key_locations[0].SpecCount()) << "query index=" << i + 2;
            EXPECT_EQ(1u, key_locations[0].spec_size()) << "query index=" << i + 2;
            EXPECT_EQ(expected_specs[i], key_locations[0].SpecName(0)) << "query index=" << i + 2;
            EXPECT_NE(std::string::npos, key_locations[0].SpecUriString(0).find(remaining_groups_host))
                << "query index=" << i + 2;
        }
    }

    // --- Test 11: backend-selected queries enforce reporter liveness ---
    {
        for (const auto &peer : peer_data) {
            event_report_backend->SetNodeUnavailable(instance_id, peer.host);
        }
        const std::vector<BackendSelector> selectors = {
            {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_PREFIX},
        };
        BlockMask block_mask = static_cast<size_t>(0);
        auto [hidden_ec, hidden] = cache_manager_->GetCacheLocationsByBackend(request_context_.get(),
                                                                              instance_id,
                                                                              CacheManager::QueryType::QT_BATCH_GET,
                                                                              all_keys,
                                                                              {},
                                                                              block_mask,
                                                                              0,
                                                                              {},
                                                                              selectors);
        ASSERT_EQ(EC_OK, hidden_ec);
        ASSERT_EQ(all_keys.size(), hidden.size());
        for (const auto &location : hidden) {
            EXPECT_TRUE(location.cache_locations_view().empty());
        }

        for (const auto &peer : peer_data) {
            ASSERT_EQ(EC_OK, event_report_backend->OnHeartbeat(instance_id, peer.host, {}));
        }
        auto [restored_ec, restored] = cache_manager_->GetCacheLocationsByBackend(request_context_.get(),
                                                                                  instance_id,
                                                                                  CacheManager::QueryType::QT_BATCH_GET,
                                                                                  all_keys,
                                                                                  {},
                                                                                  block_mask,
                                                                                  0,
                                                                                  {},
                                                                                  selectors);
        ASSERT_EQ(EC_OK, restored_ec);
        ASSERT_EQ(all_keys.size(), restored.size());
        EXPECT_FALSE(restored[0].cache_locations_view().empty());
        EXPECT_FALSE(restored[1].cache_locations_view().empty());
        EXPECT_FALSE(restored[2].cache_locations_view().empty());
        EXPECT_FALSE(restored[3].cache_locations_view().empty());
        EXPECT_TRUE(restored[4].cache_locations_view().empty());
    }

    dsm->storage_map_.erase("event_report_default");
}

// GetCacheLocationsByBackend 不经过 GetCacheLocation，必须自带副本复制打标；打标还要
// 发生在逐 key 的 FilterLocationSpecByName 与 std::move 之前，排空判定才看得到完整的
// spec 集合。钩子收到的是「真正参与合并」的真实 serving 候选（完整 spec、非 "_merged"），
// 而非返回值本身——多候选合并时返回值是合成对象，与源候选指针必然不同。
TEST_F(CacheManagerTest, TestGetCacheLocationsByBackendMarksBeforeSpecFilter) {
    const std::string instance_id = "replication_mark_instance";
    auto expected_reg = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    ASSERT_EQ(expected_reg,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               instance_id,
                                               64,
                                               createLocationSpecInfos(),
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_UNSPECIFIED));

    const std::vector<int64_t> keys{11, 12};
    {
        auto [write_ec, swci] =
            cache_manager_->StartWriteCache(request_context_.get(), instance_id, keys, {}, {}, 100000000);
        ASSERT_EQ(EC_OK, write_ec);
        BlockMask bm = static_cast<size_t>(keys.size());
        ASSERT_EQ(EC_OK,
                  cache_manager_->FinishWriteCache(request_context_.get(), instance_id, swci.write_session_id(), bm));
    }

    replication_batch_hook_stub::Reset();
    Stub stub;
    stub.set(ADDR(ReplicationTrigger, OnCacheLocationBatchServed),
             replication_batch_hook_stub::OnCacheLocationBatchServed_stub);
    // 打开收集开关：生产里由 running_ + 排空快照驱动，这里直接置位两个原子量让查询链路
    // 收集真实候选（钩子被 stub 拦截，不会真正打标）。否则 WantSourceCandidates 为 false，
    // 查询跳过收集，钩子只会收到空候选。
    cache_manager_->replication_trigger_->running_.store(true, std::memory_order_relaxed);
    cache_manager_->replication_trigger_->has_draining_.store(true, std::memory_order_relaxed);

    const std::vector<BackendSelector> selectors = {
        {DataStorageType::DATA_STORAGE_TYPE_NFS, LocationSelectStrategy::LSS_WEIGHTED_RANDOM},
    };
    const BlockMask query_mask = static_cast<size_t>(0);

    // 第一次不带 spec 过滤：打标看到完整 spec 集合，且与返回值是同一批对象。
    auto [ec, locs] = cache_manager_->GetCacheLocationsByBackend(request_context_.get(),
                                                                 instance_id,
                                                                 CacheManager::QueryType::QT_BATCH_GET,
                                                                 keys,
                                                                 {},
                                                                 query_mask,
                                                                 0,
                                                                 {},
                                                                 selectors);
    ASSERT_EQ(EC_OK, ec);
    ASSERT_TRUE(replication_batch_hook_stub::called);
    ASSERT_EQ(instance_id, replication_batch_hook_stub::instance_id);
    ASSERT_EQ(keys, replication_batch_hook_stub::query_keys);
    ASSERT_EQ(keys.size(), replication_batch_hook_stub::locations_per_key.size());
    ASSERT_EQ(keys.size(), locs.size());

    const auto &marked_first = replication_batch_hook_stub::locations_per_key[0];
    ASSERT_EQ(1u, marked_first.size());
    ASSERT_TRUE(marked_first[0] != nullptr);
    const size_t full_spec_count = marked_first[0]->SpecCount();
    ASSERT_GT(full_spec_count, 1u);
    const std::string spec_name = marked_first[0]->SpecName(0);
    ASSERT_FALSE(spec_name.empty());

    for (size_t i = 0; i < keys.size(); ++i) {
        const auto &marked = replication_batch_hook_stub::locations_per_key[i];
        ASSERT_EQ(1u, marked.size()) << "key index=" << i;
        ASSERT_TRUE(marked[0] != nullptr) << "key index=" << i;
        ASSERT_EQ(full_spec_count, marked[0]->SpecCount()) << "key index=" << i;
        ASSERT_EQ(1u, locs[i].cache_locations_view().size()) << "key index=" << i;
        // 钩子收到的是真实 serving 候选（完整 spec、非 "_merged" 合成对象），不再断言与
        // 返回值指针同一：多候选合并时返回值是合成对象，指针必然不同。
        EXPECT_FALSE(marked[0]->id().empty()) << "key index=" << i;
        EXPECT_EQ(marked[0]->id().find("_merged"), std::string::npos) << "key index=" << i;
        EXPECT_EQ(CLS_SERVING, marked[0]->status()) << "key index=" << i;
    }

    // 第二次逐 key 点名一个 spec：manager 层的 FilterLocationSpecByName 是 COW，会另建
    // 对象替换指针，因此「钩子看到的对象 != 返回值里的对象」即证明打标在过滤之前。
    replication_batch_hook_stub::Reset();
    const std::vector<std::string> spec_names(keys.size(), spec_name);
    auto [ec2, locs2] = cache_manager_->GetCacheLocationsByBackend(request_context_.get(),
                                                                   instance_id,
                                                                   CacheManager::QueryType::QT_BATCH_GET,
                                                                   keys,
                                                                   {},
                                                                   query_mask,
                                                                   0,
                                                                   spec_names,
                                                                   selectors);
    ASSERT_EQ(EC_OK, ec2);
    ASSERT_TRUE(replication_batch_hook_stub::called);
    ASSERT_EQ(keys.size(), replication_batch_hook_stub::locations_per_key.size());
    ASSERT_EQ(keys.size(), locs2.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        const auto &marked = replication_batch_hook_stub::locations_per_key[i];
        ASSERT_EQ(1u, marked.size()) << "key index=" << i;
        ASSERT_TRUE(marked[0] != nullptr) << "key index=" << i;
        // 钩子看到的是过滤前的真实候选：完整 spec、非 "_merged"。
        EXPECT_EQ(full_spec_count, marked[0]->SpecCount()) << "key index=" << i;
        EXPECT_EQ(marked[0]->id().find("_merged"), std::string::npos) << "key index=" << i;
        const auto &served = locs2[i].cache_locations_view();
        ASSERT_EQ(1u, served.size()) << "key index=" << i;
        ASSERT_EQ(1u, served[0].SpecCount()) << "key index=" << i;
        EXPECT_EQ(spec_name, served[0].SpecName(0)) << "key index=" << i;
        // 返回值是 COW 过滤后的对象，与钩子看到的真实候选不同：打标在过滤之前。
        ASSERT_NE(marked[0].get(), locs2[i].raw_cache_locations_[0].get()) << "key index=" << i;
    }
}

// =============================================================
// GetHostCacheState — per-host prefix match length
// =============================================================
//
// Data layout:
//   3 hosts: A (10.0.0.1:8080), B (10.0.0.2:8080), C (10.0.0.3:8080)
//   key 100: host_A, host_B, host_C
//   key 200: host_A, host_B
//   key 300: host_B only
//   key 400: host_A, host_B
//   key 500: no host
//
// Query keys = {100, 200, 300, 400, 500}
//   host_A: 100→200→(miss 300) → prefix=2
//   host_B: 100→200→300→400→(miss 500) → prefix=4
//   host_C: 100→(miss 200) → prefix=1
//
TEST_F(CacheManagerTest, TestGetHostCacheStateDoesNotExposeStartWriteBeforeFinish) {
    const std::string instance_id = "test_host_cache_state_writing";
    ASSERT_EQ(std::make_pair(EC_OK, default_storage_configs),
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               instance_id,
                                               64,
                                               createLocationSpecInfos(),
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_PREFIX_MATCH));

    const CacheManager::KeyVector keys = {8999};
    auto [start_ec, write_info] =
        cache_manager_->StartWriteCache(request_context_.get(), instance_id, keys, {}, {}, 100000000);
    ASSERT_EQ(EC_OK, start_ec);

    auto [query_ec, hosts] = cache_manager_->GetHostCacheState(
        request_context_.get(), instance_id, CacheManager::QueryType::QT_PREFIX_MATCH, keys);
    EXPECT_EQ(EC_OK, query_ec);
    EXPECT_TRUE(hosts.empty());

    const BlockMask success_mask = static_cast<size_t>(keys.size());
    EXPECT_EQ(EC_OK,
              cache_manager_->FinishWriteCache(
                  request_context_.get(), instance_id, write_info.write_session_id(), success_mask));
}

TEST_F(CacheManagerTest, TestGetHostCacheStateSnapshotsHostLivenessAfterMetadataRead) {
    auto event_backend = InstallEventReportBackend();
    ASSERT_TRUE(event_backend);
    auto *meta_backend = InstallControllableMetaBackend();
    ASSERT_TRUE(meta_backend);

    const std::string instance_id = "test_instance";
    const std::string host = "10.0.9.1:8080";
    InitializeEventReporter(instance_id, host, proto::meta::ST_EVENT_REPORT_L2);
    proto::meta::ReportEventRequest report;
    report.set_instance_id(instance_id);
    report.set_host_ip_port(host);
    report.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);
    auto *event = report.add_events();
    event->set_event_type(proto::meta::EVENT_BLOCK_ADD);
    event->mutable_block_add()->set_block_key("9001");
    event->mutable_block_add()->set_medium("mem");
    auto *spec = event->mutable_block_add()->add_specs();
    spec->set_name("tp0");
    spec->set_uri("event_report://" + host + "/mem");
    proto::meta::ReportEventResponse report_response;
    ASSERT_EQ(EC_OK, cache_manager_->ReportEvent(request_context_.get(), &report, &report_response));

    meta_backend->BlockNextLocationRead();
    auto query = std::async(std::launch::async, [&] {
        RequestContext context("host_liveness_after_meta_read");
        return cache_manager_->GetHostCacheState(
            &context, instance_id, CacheManager::QueryType::QT_PREFIX_MATCH, {9001});
    });
    const bool read_entered = meta_backend->WaitUntilLocationReadEntered(std::chrono::seconds(2));
    if (!read_entered) {
        meta_backend->ReleaseLocationRead();
        (void)query.get();
        FAIL() << "GetHostCacheState did not enter the controlled metadata read";
    }

    event_backend->SetNodeUnavailable(instance_id, host);
    meta_backend->ReleaseLocationRead();
    auto [ec, hosts] = query.get();
    EXPECT_EQ(EC_OK, ec);
    EXPECT_TRUE(hosts.empty());
}

TEST_F(CacheManagerTest, TestGetHostCacheStateConcurrentWithReportEventAndHostDown) {
    auto event_backend = InstallEventReportBackend();
    ASSERT_TRUE(event_backend);
    const std::string instance_id = "test_instance";
    const std::string host = "10.0.9.2:8080";
    constexpr std::size_t kBlockCount = 384;
    InitializeEventReporter(instance_id, host, proto::meta::ST_EVENT_REPORT_L2);

    auto make_add_request = [&](std::size_t round) {
        proto::meta::ReportEventRequest request;
        request.set_instance_id(instance_id);
        request.set_host_ip_port(host);
        request.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);
        for (std::size_t i = 0; i < kBlockCount; ++i) {
            auto *event = request.add_events();
            event->set_event_type(proto::meta::EVENT_BLOCK_ADD);
            auto *add = event->mutable_block_add();
            add->set_block_key(std::to_string(10000 + i));
            add->set_medium("mem");
            auto *spec = add->add_specs();
            spec->set_name("tp0");
            spec->set_uri("event_report://" + host + "/mem?round=" + std::to_string(round));
        }
        return request;
    };

    auto setup_request = make_add_request(0);
    proto::meta::ReportEventResponse setup_response;
    ASSERT_EQ(EC_OK, cache_manager_->ReportEvent(request_context_.get(), &setup_request, &setup_response));
    CacheManager::KeyVector keys;
    keys.reserve(kBlockCount);
    for (std::size_t i = 0; i < kBlockCount; ++i) {
        keys.push_back(10000 + i);
    }

    std::atomic<bool> start{false};
    std::atomic<bool> writer_done{false};
    std::atomic<std::size_t> failures{0};
    std::thread writer([&] {
        while (!start.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        for (std::size_t round = 1; round <= 12; ++round) {
            auto request = make_add_request(round);
            proto::meta::ReportEventResponse response;
            RequestContext context("concurrent_report_" + std::to_string(round));
            if (cache_manager_->ReportEvent(&context, &request, &response) != EC_OK) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        }
        writer_done.store(true, std::memory_order_release);
    });
    std::thread reader([&] {
        while (!start.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        std::size_t query_count = 0;
        while (!writer_done.load(std::memory_order_acquire) || query_count < 24) {
            RequestContext context("concurrent_host_query_" + std::to_string(query_count));
            auto [ec, hosts] = cache_manager_->GetHostCacheState(
                &context, instance_id, CacheManager::QueryType::QT_PREFIX_MATCH, keys, {"mem"});
            if (ec != EC_OK || hosts.size() != 1 || hosts.front().host_ip_port != host ||
                hosts.front().local != static_cast<int64_t>(kBlockCount)) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
            ++query_count;
        }
    });
    start.store(true, std::memory_order_release);
    writer.join();
    reader.join();
    EXPECT_EQ(0u, failures.load(std::memory_order_relaxed));

    proto::meta::ReportEventRequest host_down;
    host_down.set_instance_id(instance_id);
    host_down.set_host_ip_port(host);
    host_down.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);
    auto *host_down_event = host_down.add_events();
    host_down_event->set_event_type(proto::meta::EVENT_HOST_DOWN);
    host_down_event->mutable_host_down();
    proto::meta::ReportEventResponse host_down_response;
    ASSERT_EQ(EC_OK, cache_manager_->ReportEvent(request_context_.get(), &host_down, &host_down_response));
    auto [ec, hosts] = cache_manager_->GetHostCacheState(
        request_context_.get(), instance_id, CacheManager::QueryType::QT_PREFIX_MATCH, keys);
    EXPECT_EQ(EC_OK, ec);
    EXPECT_TRUE(hosts.empty());
}

TEST_F(CacheManagerTest, TestGetHostCacheStateForV6DAndSubscriberReportingModes) {
    auto make_backend = [&](const std::string &name, DataStorageType type) {
        auto backend = std::make_shared<EventReportBackend>(metrics_registry_);
        StorageConfig config;
        config.set_global_unique_name(name);
        config.set_type(type);
        config.set_storage_spec(std::make_shared<EventReportStorageSpec>());
        EXPECT_EQ(EC_OK, backend->Open(config, "v6d_subscriber_reporting_modes"));
        backend->SetSnapshotMinIntervalMsForTest(0);
        registry_manager_->data_storage_manager_->storage_map_[name] = backend;
        return backend;
    };
    make_backend("reporting_modes_l1p5", DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5);
    make_backend("reporting_modes_l2", DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2);
    registry_manager_->instance_group_configs_["default"]->set_event_report_storage_candidates(
        {"reporting_modes_l1p5", "reporting_modes_l2"});

    auto register_instance = [&](const std::string &instance_id) {
        ASSERT_EQ(std::make_pair(EC_OK, default_storage_configs),
                  cache_manager_->RegisterInstance(request_context_.get(),
                                                   "default",
                                                   instance_id,
                                                   64,
                                                   createLocationSpecInfos(),
                                                   createModelDeployment(),
                                                   std::vector<LocationSpecGroup>(),
                                                   CacheManager::QueryType::QT_PREFIX_MATCH));
    };

    auto report_block = [&](const std::string &instance_id,
                            proto::meta::StorageType storage_type,
                            const std::string &reporter,
                            int64_t key,
                            const std::string &uri) {
        proto::meta::ReportEventRequest request;
        request.set_instance_id(instance_id);
        request.set_host_ip_port(reporter);
        request.set_storage_type(storage_type);
        auto *event = request.add_events();
        event->set_event_type(proto::meta::EVENT_BLOCK_ADD);
        auto *block = event->mutable_block_add();
        block->set_block_key(std::to_string(key));
        block->set_medium("mem");
        auto *spec = block->add_specs();
        spec->set_name("tp0");
        spec->set_uri(uri);
        proto::meta::ReportEventResponse response;
        ASSERT_EQ(EC_OK, cache_manager_->ReportEvent(request_context_.get(), &request, &response));
    };

    auto find_match = [](const std::vector<CacheManager::HostCacheMatch> &matches,
                         const std::string &host) -> const CacheManager::HostCacheMatch * {
        const auto it =
            std::find_if(matches.begin(), matches.end(), [&](const auto &match) { return match.host_ip_port == host; });
        return it == matches.end() ? nullptr : &*it;
    };

    // Case 1: ordinary mode. V6D and subscriber use the same unranked reporter
    // identity, preserving the behavior before multi-engine support.
    {
        const std::string instance_id = "test_v6d_subscriber_ordinary";
        const std::string host = "10.0.8.1:8080";
        register_instance(instance_id);
        InitializeEventReporter(instance_id, host, proto::meta::ST_EVENT_REPORT_L1P5);
        InitializeEventReporter(instance_id, host, proto::meta::ST_EVENT_REPORT_L2);
        report_block(instance_id, proto::meta::ST_EVENT_REPORT_L1P5, host, 100, "event_report://10.0.8.1:9700/mem");
        report_block(instance_id, proto::meta::ST_EVENT_REPORT_L2, host, 200, "event_report://10.0.8.1:9600/mem");

        auto [ec, matches] = cache_manager_->GetHostCacheState(
            request_context_.get(), instance_id, CacheManager::QueryType::QT_PREFIX_MATCH, {100, 200});
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(1u, matches.size());
        EXPECT_EQ(host, matches[0].host_ip_port);
        EXPECT_EQ(2, matches[0].local);
    }

    // Case 2: multi-engine with independent V6D. Both subscriber and V6D use
    // the engine rank, and cache metadata must not leak between ranks.
    {
        const std::string instance_id = "test_v6d_subscriber_multi_engine_independent";
        const std::string base = "10.0.8.2:8080";
        const std::string rank0 = base + "@0";
        const std::string rank1 = base + "@1";
        register_instance(instance_id);
        InitializeEventReporter(instance_id, rank0, proto::meta::ST_EVENT_REPORT_L1P5);
        InitializeEventReporter(instance_id, rank0, proto::meta::ST_EVENT_REPORT_L2);
        InitializeEventReporter(instance_id, rank1, proto::meta::ST_EVENT_REPORT_L1P5);
        InitializeEventReporter(instance_id, rank1, proto::meta::ST_EVENT_REPORT_L2);
        report_block(instance_id, proto::meta::ST_EVENT_REPORT_L1P5, rank0, 100, "event_report://10.0.8.2:9700/mem");
        report_block(instance_id, proto::meta::ST_EVENT_REPORT_L2, rank0, 200, "event_report://10.0.8.2:9600/mem");
        report_block(instance_id, proto::meta::ST_EVENT_REPORT_L1P5, rank1, 100, "event_report://10.0.8.2:9701/mem");
        report_block(instance_id, proto::meta::ST_EVENT_REPORT_L2, rank1, 300, "event_report://10.0.8.2:9601/mem");

        auto [rank0_ec, rank0_matches] = cache_manager_->GetHostCacheState(
            request_context_.get(), instance_id, CacheManager::QueryType::QT_PREFIX_MATCH, {100, 200});
        ASSERT_EQ(EC_OK, rank0_ec);
        ASSERT_EQ(2u, rank0_matches.size());
        ASSERT_NE(nullptr, find_match(rank0_matches, rank0));
        ASSERT_NE(nullptr, find_match(rank0_matches, rank1));
        EXPECT_EQ(2, find_match(rank0_matches, rank0)->local);
        EXPECT_EQ(1, find_match(rank0_matches, rank1)->local);

        auto [rank1_ec, rank1_matches] = cache_manager_->GetHostCacheState(
            request_context_.get(), instance_id, CacheManager::QueryType::QT_PREFIX_MATCH, {100, 300});
        ASSERT_EQ(EC_OK, rank1_ec);
        ASSERT_EQ(2u, rank1_matches.size());
        ASSERT_NE(nullptr, find_match(rank1_matches, rank0));
        ASSERT_NE(nullptr, find_match(rank1_matches, rank1));
        EXPECT_EQ(1, find_match(rank1_matches, rank0)->local);
        EXPECT_EQ(2, find_match(rank1_matches, rank1)->local);
        EXPECT_EQ(nullptr, find_match(rank1_matches, base));

        // An independent V6D on another rank is a remote peer, even on the same base host.
        auto [remote_ec, remote_matches] = cache_manager_->GetHostCacheState(
            request_context_.get(),
            instance_id,
            CacheManager::QueryType::QT_PREFIX_MATCH,
            {100, 200, 300},
            {},
            1,
            {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2});
        ASSERT_EQ(EC_OK, remote_ec);
        ASSERT_NE(nullptr, find_match(remote_matches, rank0));
        ASSERT_NE(nullptr, find_match(remote_matches, rank1));
        EXPECT_EQ(3, find_match(remote_matches, rank0)->global);
        EXPECT_EQ(1, find_match(remote_matches, rank1)->global);

        for (const std::string &invalid_reporter :
             {base + "@", base + "@-1", base + "@rank", base + "@00", base + "@0@1"}) {
            proto::meta::ReportEventRequest request;
            request.set_instance_id(instance_id);
            request.set_host_ip_port(invalid_reporter);
            request.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);
            auto *event = request.add_events();
            event->set_event_type(proto::meta::EVENT_NODE_REGISTER);
            event->mutable_node_register()->add_mediums("mem");
            proto::meta::ReportEventResponse response;
            EXPECT_EQ(EC_BADARGS, cache_manager_->ReportEvent(request_context_.get(), &request, &response));
            EXPECT_EQ(proto::meta::INVALID_ARGUMENT, response.header().status().code());
        }
    }

    // Case 3: multi-engine with shared V6D. Subscriber reporters are ranked,
    // while the shared V6D reporter is projected onto every active rank.
    {
        const std::string instance_id = "test_v6d_subscriber_multi_engine_shared";
        const std::string base = "10.0.8.3:8080";
        const std::string rank0 = base + "@0";
        const std::string rank1 = base + "@1";
        register_instance(instance_id);
        InitializeEventReporter(instance_id, rank0, proto::meta::ST_EVENT_REPORT_L1P5);
        InitializeEventReporter(instance_id, rank1, proto::meta::ST_EVENT_REPORT_L1P5);
        InitializeEventReporter(instance_id, base, proto::meta::ST_EVENT_REPORT_L2);

        const std::string shared_v6d_uri = "event_report://10.0.8.3:9600/mem";
        report_block(instance_id, proto::meta::ST_EVENT_REPORT_L2, base, 100, shared_v6d_uri);
        report_block(instance_id, proto::meta::ST_EVENT_REPORT_L1P5, rank0, 200, "event_report://10.0.8.3:9700/mem");
        report_block(instance_id, proto::meta::ST_EVENT_REPORT_L1P5, rank1, 300, "event_report://10.0.8.3:9701/mem");

        auto [rank0_ec, rank0_matches] = cache_manager_->GetHostCacheState(
            request_context_.get(), instance_id, CacheManager::QueryType::QT_PREFIX_MATCH, {100, 200});
        ASSERT_EQ(EC_OK, rank0_ec);
        ASSERT_EQ(2u, rank0_matches.size());
        ASSERT_NE(nullptr, find_match(rank0_matches, rank0));
        ASSERT_NE(nullptr, find_match(rank0_matches, rank1));
        EXPECT_EQ(2, find_match(rank0_matches, rank0)->local);
        EXPECT_EQ(1, find_match(rank0_matches, rank1)->local);

        auto [rank1_ec, rank1_matches] = cache_manager_->GetHostCacheState(
            request_context_.get(), instance_id, CacheManager::QueryType::QT_PREFIX_MATCH, {100, 300});
        ASSERT_EQ(EC_OK, rank1_ec);
        ASSERT_EQ(2u, rank1_matches.size());
        ASSERT_NE(nullptr, find_match(rank1_matches, rank0));
        ASSERT_NE(nullptr, find_match(rank1_matches, rank1));
        EXPECT_EQ(1, find_match(rank1_matches, rank0)->local);
        EXPECT_EQ(2, find_match(rank1_matches, rank1)->local);
        EXPECT_EQ(nullptr, find_match(rank1_matches, base));

        auto [remote_ec, remote_matches] = cache_manager_->GetHostCacheState(
            request_context_.get(),
            instance_id,
            CacheManager::QueryType::QT_PREFIX_MATCH,
            {100, 200, 300},
            {},
            2,
            {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2});
        ASSERT_EQ(EC_OK, remote_ec);
        ASSERT_EQ(2u, remote_matches.size());
        EXPECT_EQ(2, find_match(remote_matches, rank0)->global);
        EXPECT_EQ(1, find_match(remote_matches, rank1)->global);

        // Query-only rank projection must not duplicate or rewrite the physical
        // shared V6D location returned by the data-access API.
        const std::vector<BackendSelector> selectors = {
            {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_PREFIX},
        };
        BlockMask block_mask = static_cast<size_t>(0);
        auto [location_ec, locations] =
            cache_manager_->GetCacheLocationsByBackend(request_context_.get(),
                                                       instance_id,
                                                       CacheManager::QueryType::QT_BATCH_GET,
                                                       {100},
                                                       {},
                                                       block_mask,
                                                       0,
                                                       {},
                                                       selectors);
        ASSERT_EQ(EC_OK, location_ec);
        ASSERT_EQ(1u, locations.size());
        ASSERT_EQ(1u, locations[0].cache_locations_view().size());
        const auto &shared_location = locations[0].cache_locations_view()[0];
        EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, shared_location.type());
        ASSERT_EQ(1u, shared_location.SpecCount());
        EXPECT_NE(std::string::npos, shared_location.SpecUriString(0).find(shared_v6d_uri));

        // A rank lifecycle is isolated: after rank 0 goes down, shared L2 is only
        // projected onto the still-active rank 1.
        proto::meta::ReportEventRequest rank0_down;
        rank0_down.set_instance_id(instance_id);
        rank0_down.set_host_ip_port(rank0);
        rank0_down.set_storage_type(proto::meta::ST_EVENT_REPORT_L1P5);
        rank0_down.add_events()->set_event_type(proto::meta::EVENT_HOST_DOWN);
        rank0_down.mutable_events(0)->mutable_host_down();
        proto::meta::ReportEventResponse rank0_down_response;
        ASSERT_EQ(EC_OK, cache_manager_->ReportEvent(request_context_.get(), &rank0_down, &rank0_down_response));

        auto [rank_down_ec, rank_down_matches] = cache_manager_->GetHostCacheState(
            request_context_.get(), instance_id, CacheManager::QueryType::QT_PREFIX_MATCH, {100});
        ASSERT_EQ(EC_OK, rank_down_ec);
        ASSERT_EQ(1u, rank_down_matches.size());
        EXPECT_EQ(rank1, rank_down_matches[0].host_ip_port);

        // Shared V6D HOST_DOWN removes only the shared contribution. Rank 1's
        // subscriber metadata remains visible and rank 0's metadata does not
        // leak across the rank boundary.
        proto::meta::ReportEventRequest shared_down;
        shared_down.set_instance_id(instance_id);
        shared_down.set_host_ip_port(base);
        shared_down.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);
        shared_down.add_events()->set_event_type(proto::meta::EVENT_HOST_DOWN);
        shared_down.mutable_events(0)->mutable_host_down();
        proto::meta::ReportEventResponse shared_down_response;
        ASSERT_EQ(EC_OK, cache_manager_->ReportEvent(request_context_.get(), &shared_down, &shared_down_response));

        auto [shared_down_ec, shared_down_matches] = cache_manager_->GetHostCacheState(
            request_context_.get(), instance_id, CacheManager::QueryType::QT_PREFIX_MATCH, {300});
        ASSERT_EQ(EC_OK, shared_down_ec);
        ASSERT_EQ(1u, shared_down_matches.size());
        EXPECT_EQ(rank1, shared_down_matches[0].host_ip_port);
        EXPECT_EQ(1, shared_down_matches[0].local);
    }

    registry_manager_->data_storage_manager_->storage_map_.erase("reporting_modes_l1p5");
    registry_manager_->data_storage_manager_->storage_map_.erase("reporting_modes_l2");
}

TEST_F(CacheManagerTest, TestGetHostCacheState) {
    auto expected_reg = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    const std::string instance_id = "test_host_cache_state_prefix";
    ASSERT_EQ(expected_reg,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               instance_id,
                                               64,
                                               createLocationSpecInfos(),
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_PREFIX_MATCH));

    // Set up EventReportBackend so that location_ids carry host_ip_port
    auto metrics_registry = cache_manager_->metrics_registry_;
    auto event_backend = std::make_shared<EventReportBackend>(metrics_registry);
    {
        StorageConfig cfg;
        cfg.set_global_unique_name("event_backend_default");
        cfg.set_type(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5);
        cfg.set_storage_spec(std::make_shared<EventReportStorageSpec>());
        event_backend->Open(cfg, "test_trace");
    }
    auto dsm = registry_manager_->data_storage_manager_;
    dsm->storage_map_["event_backend_default"] = event_backend;
    registry_manager_->instance_group_configs_["default"]->set_event_report_storage_candidates(
        {"event_backend_default"});

    // Inject cache locations via ReportEvent — each host reports a subset of keys
    struct HostKeys {
        std::string host;
        std::vector<int64_t> keys;
    };
    std::vector<HostKeys> host_data = {
        {"10.0.0.1:8080", {100, 200, 400}},
        {"10.0.0.2:8080", {100, 200, 300, 400}},
        {"10.0.0.3:8080", {100}},
        {"10.0.0.4:8080", {200, 300}},
    };
    for (const auto &hd : host_data) {
        InitializeEventReporter(instance_id, hd.host, proto::meta::ST_EVENT_REPORT_L1P5);
        proto::meta::ReportEventRequest req;
        req.set_instance_id(instance_id);
        req.set_host_ip_port(hd.host);
        req.set_storage_type(proto::meta::ST_EVENT_REPORT_L1P5);

        for (int64_t key : hd.keys) {
            auto *ev = req.add_events();
            ev->set_event_type(proto::meta::EVENT_BLOCK_ADD);
            auto *ba = ev->mutable_block_add();
            ba->set_block_key(std::to_string(key));
            ba->set_medium("mem");
            auto *spec = ba->add_specs();
            spec->set_name("tp0");
            spec->set_uri("event_report://" + hd.host + "/mem");
        }

        proto::meta::ReportEventResponse resp;
        ASSERT_EQ(EC_OK, cache_manager_->ReportEvent(request_context_.get(), &req, &resp));
    }

    // Helper: find a host's local in the result
    auto find_prefix = [](const std::vector<CacheManager::HostCacheMatch> &hosts, const std::string &host) -> int64_t {
        for (const auto &h : hosts) {
            if (h.host_ip_port == host) {
                return h.local;
            }
        }
        return -1; // not found
    };

    // --- Test 1: full query — different prefix lengths per host ---
    // keys = {100, 200, 300, 400, 500}
    //   host_A: prefix=2 (100,200; miss 300)
    //   host_B: prefix=4 (100,200,300,400; miss 500)
    //   host_C: prefix=1 (100; miss 200)
    {
        CacheManager::KeyVector keys = {100, 200, 300, 400, 500};
        auto [ec, hosts] = cache_manager_->GetHostCacheState(
            request_context_.get(), instance_id, CacheManager::QueryType::QT_PREFIX_MATCH, keys);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(3, hosts.size());

        EXPECT_EQ(2, find_prefix(hosts, "10.0.0.1:8080"));
        EXPECT_EQ(4, find_prefix(hosts, "10.0.0.2:8080"));
        EXPECT_EQ(1, find_prefix(hosts, "10.0.0.3:8080"));
    }

    // --- Test 1b: unspecified query type falls back to RegisterInstance.default_query_type ---
    {
        CacheManager::KeyVector keys = {100, 200, 300, 400, 500};
        auto [ec, hosts] = cache_manager_->GetHostCacheState(
            request_context_.get(), instance_id, CacheManager::QueryType::QT_UNSPECIFIED, keys);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(3, hosts.size());

        EXPECT_EQ(2, find_prefix(hosts, "10.0.0.1:8080"));
        EXPECT_EQ(4, find_prefix(hosts, "10.0.0.2:8080"));
        EXPECT_EQ(1, find_prefix(hosts, "10.0.0.3:8080"));
    }

    // --- Test 2: all keys cached by host_B → prefix = full length ---
    // keys = {100, 200, 300, 400}
    //   host_A: prefix=2 (miss 300)
    //   host_B: prefix=4 (all matched)
    //   host_C: prefix=1 (miss 200)
    {
        CacheManager::KeyVector keys = {100, 200, 300, 400};
        auto [ec, hosts] = cache_manager_->GetHostCacheState(
            request_context_.get(), instance_id, CacheManager::QueryType::QT_PREFIX_MATCH, keys);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(3, hosts.size());

        EXPECT_EQ(2, find_prefix(hosts, "10.0.0.1:8080"));
        EXPECT_EQ(4, find_prefix(hosts, "10.0.0.2:8080"));
        EXPECT_EQ(1, find_prefix(hosts, "10.0.0.3:8080"));
    }

    // --- Test 3: single key — all hosts have prefix=1 ---
    {
        CacheManager::KeyVector keys = {100};
        auto [ec, hosts] = cache_manager_->GetHostCacheState(
            request_context_.get(), instance_id, CacheManager::QueryType::QT_PREFIX_MATCH, keys);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(3, hosts.size());

        EXPECT_EQ(1, find_prefix(hosts, "10.0.0.1:8080"));
        EXPECT_EQ(1, find_prefix(hosts, "10.0.0.2:8080"));
        EXPECT_EQ(1, find_prefix(hosts, "10.0.0.3:8080"));
    }

    // --- Test 4: first key not cached by any host → empty response ---
    // keys = {999, 100, 200}
    {
        CacheManager::KeyVector keys = {999, 100, 200};
        auto [ec, hosts] = cache_manager_->GetHostCacheState(
            request_context_.get(), instance_id, CacheManager::QueryType::QT_PREFIX_MATCH, keys);
        ASSERT_EQ(EC_OK, ec);
        EXPECT_EQ(0, hosts.size());
    }

    // --- Test 5: medium filter (only "mem") — should not change results ---
    {
        CacheManager::KeyVector keys = {100, 200, 300, 400, 500};
        auto [ec, hosts] = cache_manager_->GetHostCacheState(
            request_context_.get(), instance_id, CacheManager::QueryType::QT_PREFIX_MATCH, keys, {"mem"});
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(3, hosts.size());

        EXPECT_EQ(2, find_prefix(hosts, "10.0.0.1:8080"));
        EXPECT_EQ(4, find_prefix(hosts, "10.0.0.2:8080"));
        EXPECT_EQ(1, find_prefix(hosts, "10.0.0.3:8080"));
    }

    // --- Test 6: medium filter (non-existent medium "ssd") → no hosts ---
    {
        CacheManager::KeyVector keys = {100, 200};
        auto [ec, hosts] = cache_manager_->GetHostCacheState(
            request_context_.get(), instance_id, CacheManager::QueryType::QT_PREFIX_MATCH, keys, {"ssd"});
        ASSERT_EQ(EC_OK, ec);
        EXPECT_EQ(0, hosts.size());
    }

    // --- Test 7: middle miss stops prefix; later hits do not extend any host ---
    {
        CacheManager::KeyVector keys = {100, 500, 400};
        auto [ec, hosts] = cache_manager_->GetHostCacheState(
            request_context_.get(), instance_id, CacheManager::QueryType::QT_PREFIX_MATCH, keys);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(3, hosts.size());

        EXPECT_EQ(1, find_prefix(hosts, "10.0.0.1:8080"));
        EXPECT_EQ(1, find_prefix(hosts, "10.0.0.2:8080"));
        EXPECT_EQ(1, find_prefix(hosts, "10.0.0.3:8080"));
        EXPECT_EQ(-1, find_prefix(hosts, "10.0.0.4:8080"));
    }

    // --- Test 8: hosts absent from the first key are not returned with prefix=0 ---
    {
        CacheManager::KeyVector keys = {100, 200, 300};
        auto [ec, hosts] = cache_manager_->GetHostCacheState(
            request_context_.get(), instance_id, CacheManager::QueryType::QT_PREFIX_MATCH, keys);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(3, hosts.size());

        EXPECT_EQ(2, find_prefix(hosts, "10.0.0.1:8080"));
        EXPECT_EQ(3, find_prefix(hosts, "10.0.0.2:8080"));
        EXPECT_EQ(1, find_prefix(hosts, "10.0.0.3:8080"));
        EXPECT_EQ(-1, find_prefix(hosts, "10.0.0.4:8080"));
    }

    // --- Test 9: requests above the parallel threshold preserve ordering and
    // prefix semantics. Repeated keys also stress concurrent reads of the same
    // local-cache item rather than only independent LRU shards. ---
    {
        CacheManager::KeyVector keys;
        keys.reserve(384);
        for (std::size_t i = 0; i < 96; ++i) {
            keys.insert(keys.end(), {100, 200, 300, 400});
        }
        auto [ec, hosts] = cache_manager_->GetHostCacheState(
            request_context_.get(), instance_id, CacheManager::QueryType::QT_PREFIX_MATCH, keys);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(3u, hosts.size());
        EXPECT_EQ("10.0.0.1:8080", hosts[0].host_ip_port);
        EXPECT_EQ("10.0.0.2:8080", hosts[1].host_ip_port);
        EXPECT_EQ("10.0.0.3:8080", hosts[2].host_ip_port);
        EXPECT_EQ(2, find_prefix(hosts, "10.0.0.1:8080"));
        EXPECT_EQ(384, find_prefix(hosts, "10.0.0.2:8080"));
        EXPECT_EQ(1, find_prefix(hosts, "10.0.0.3:8080"));
    }

    // --- Test 10: unavailable host is filtered even before metadata cleanup ---
    {
        event_backend->SetNodeUnavailable(instance_id, "10.0.0.2:8080");
        CacheManager::KeyVector keys = {100, 200, 300, 400};
        auto [ec, hosts] = cache_manager_->GetHostCacheState(
            request_context_.get(), instance_id, CacheManager::QueryType::QT_PREFIX_MATCH, keys);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(2, hosts.size());

        EXPECT_EQ(2, find_prefix(hosts, "10.0.0.1:8080"));
        EXPECT_EQ(-1, find_prefix(hosts, "10.0.0.2:8080"));
        EXPECT_EQ(1, find_prefix(hosts, "10.0.0.3:8080"));
    }

    dsm->storage_map_.erase("event_backend_default");
}

class HostCacheStateWithoutP2PTest : public CacheManagerTest {
protected:
    const std::string instance_id_ = "host_state_without_p2p";
    const std::string worker_ = "10.0.9.1:8080";
    const std::string peer_ = "10.0.9.2:8080";
    const std::string tair_name_ = "host_state_tair";
    std::shared_ptr<testing::NiceMock<MockDataStorageBackend>> tair_;
    std::set<std::string> tair_uris_;

    void Prepare(CacheManager::QueryType query_type,
                 const std::vector<LocationSpecInfo> &specs,
                 const std::vector<LocationSpecGroup> &groups = {},
                 int64_t sliding_window_tokens = 0) {
        auto model = createModelDeployment();
        model.set_sliding_window_tokens(sliding_window_tokens);
        ASSERT_EQ(std::make_pair(EC_OK, default_storage_configs),
                  cache_manager_->RegisterInstance(
                      request_context_.get(), "default", instance_id_, 64, specs, model, groups, query_type));
        auto dsm = registry_manager_->data_storage_manager_;
        tair_ = std::make_shared<testing::NiceMock<MockDataStorageBackend>>(metrics_registry_);
        ON_CALL(*tair_, GetType()).WillByDefault(testing::Return(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL));
        ON_CALL(*tair_, Available()).WillByDefault(testing::Return(true));
        ON_CALL(*tair_, DoOpen(_, _)).WillByDefault(testing::Return(EC_OK));
        StorageConfig tair_config;
        tair_config.set_global_unique_name(tair_name_);
        tair_config.set_type(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL);
        ASSERT_EQ(EC_OK, tair_->Open(tair_config, "host_state_tair_test"));
        dsm->storage_map_[tair_name_] = tair_;
        auto group = registry_manager_->instance_group_configs_["default"];
        auto candidates = group->storage_candidates();
        candidates.push_back(tair_name_);
        group->set_storage_candidates(candidates);

        for (auto type : {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
                          DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2}) {
            auto backend = std::make_shared<EventReportBackend>(metrics_registry_);
            StorageConfig config;
            config.set_global_unique_name(type == DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5
                                              ? "host_state_subscriber"
                                              : "host_state_vineyard");
            config.set_type(type);
            config.set_storage_spec(std::make_shared<EventReportStorageSpec>());
            ASSERT_EQ(EC_OK, backend->Open(config, "host_state_tair_test"));
            dsm->storage_map_[config.global_unique_name()] = backend;
        }
        group->set_event_report_storage_candidates({"host_state_subscriber", "host_state_vineyard"});
        InitializeEventReporter(instance_id_, worker_, proto::meta::ST_EVENT_REPORT_L1P5);
        InitializeEventReporter(instance_id_, peer_, proto::meta::ST_EVENT_REPORT_L2);
    }

    void Report(int64_t key, const std::vector<std::string> &specs, bool peer = false) {
        ReportFrom(peer ? peer_ : worker_,
                   peer ? proto::meta::ST_EVENT_REPORT_L2 : proto::meta::ST_EVENT_REPORT_L1P5,
                   key,
                   specs);
    }

    void ReportFrom(const std::string &host,
                    proto::meta::StorageType storage_type,
                    int64_t key,
                    const std::vector<std::string> &specs) {
        proto::meta::ReportEventRequest request;
        request.set_instance_id(instance_id_);
        request.set_host_ip_port(host);
        request.set_storage_type(storage_type);
        auto *event = request.add_events();
        event->set_event_type(proto::meta::EVENT_BLOCK_ADD);
        auto *block = event->mutable_block_add();
        block->set_block_key(std::to_string(key));
        block->set_medium("mem");
        for (const auto &name : specs) {
            auto *spec = block->add_specs();
            spec->set_name(name);
            spec->set_uri("event_report://" + request.host_ip_port() + "/mem");
        }
        proto::meta::ReportEventResponse response;
        ASSERT_EQ(EC_OK, cache_manager_->ReportEvent(request_context_.get(), &request, &response));
    }

    void AddTair(int64_t key, const std::string &name) { AddTairLocation(key, tair_name_, {name}); }

    void AddTairLocation(int64_t key, const std::string &storage, const std::vector<std::string> &names) {
        std::vector<LocationSpec> specs;
        for (const auto &name : names) {
            const std::string uri = "tair://" + storage + "/" + std::to_string(key) + "/" + name;
            ASSERT_TRUE(DataStorageUri(uri).Valid());
            tair_uris_.insert(uri);
            specs.emplace_back(name, uri);
        }
        auto searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher(instance_id_);
        ASSERT_NE(nullptr, searcher);
        auto location =
            std::make_shared<CacheLocation>(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, 1, std::move(specs));
        std::vector<std::string> ids;
        ASSERT_EQ(EC_OK, BatchAddLocationForTest(searcher, request_context_.get(), {key}, {location}, ids));
        ASSERT_EQ(1u, ids.size());
        std::vector<std::vector<MetaSearcher::LocationUpdateTask>> tasks = {{{ids[0], CLS_SERVING}}};
        std::vector<std::vector<ErrorCode>> results;
        ASSERT_EQ(EC_OK, searcher->BatchUpdateLocationStatus(request_context_.get(), {key}, tasks, results));
    }

    void Verify(CacheManager::QueryType query_type) {
        const std::vector<DataStorageType> tair = {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL};
        const std::vector<DataStorageType> p2p = {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2};
        const auto query = [&](size_t count,
                               const std::vector<DataStorageType> &backend_types,
                               int64_t expected_total) {
            auto [ec, matches] = cache_manager_->GetHostCacheState(
                request_context_.get(), instance_id_, query_type, {101, 102, 103, 104}, {"mem"}, count, backend_types);
            ASSERT_EQ(EC_OK, ec);
            ASSERT_EQ(1u, matches.size()); // Neither Tair's address nor a peer missing block 101 is a target.
            EXPECT_EQ(worker_, matches[0].host_ip_port);
            EXPECT_EQ(1, matches[0].local);
            EXPECT_EQ(expected_total, matches[0].global);
        };
        EXPECT_CALL(*tair_, MightExist(_)).Times(0);
        query(0, tair, 1);
        query(1, {}, 1);
        query(1, p2p, 1);
        ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(tair_.get()));

        for (bool readable : {true, false}) {
            EXPECT_CALL(*tair_, MightExist(_)).Times(4).WillRepeatedly([&](const std::vector<std::string_view> &uris) {
                const std::set<std::string> checked_uris(uris.begin(), uris.end());
                EXPECT_EQ(tair_uris_, checked_uris);
                EXPECT_EQ(tair_uris_.size(), uris.size());
                return std::vector<bool>(uris.size(), readable);
            });
            query(1, tair, readable ? 3 : 1);
            query(1, {tair[0], p2p[0]}, readable ? 4 : 1);
            query(1, {p2p[0], tair[0]}, readable ? 4 : 1);
            query(1, {p2p[0], tair[0], p2p[0], tair[0]}, readable ? 4 : 1);
            ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(tair_.get()));
        }
    }
};

TEST_F(HostCacheStateWithoutP2PTest, GetCacheLocationExcludesReportedReplicasBeforeSelection) {
    Prepare(CacheManager::QueryType::QT_UNSPECIFIED, createLocationSpecInfos());
    ON_CALL(*tair_, MightExist(_)).WillByDefault([](const std::vector<std::string_view> &uris) {
        return std::vector<bool>(uris.size(), true);
    });
    AddTair(101, "tp0");
    Report(101, {"tp0", "tp1"});
    Report(101, {"tp0", "tp2"}, /*peer=*/true);
    Report(102, {"tp0"});
    Report(103, {"tp0"}, /*peer=*/true);

    using QueryType = CacheManager::QueryType;
    const KeyVector keys = {101, 102, 103};
    for (const auto qt : {QueryType::QT_BATCH_GET, QueryType::QT_PREFIX_MATCH, QueryType::QT_REVERSE_ROLL_SW_MATCH}) {
        const int32_t sw_size = qt == QueryType::QT_REVERSE_ROLL_SW_MATCH ? 1 : 0;
        auto [ec, result] = cache_manager_->GetCacheLocation(
            request_context_.get(), instance_id_, qt, keys, {}, size_t{0}, sw_size, {});
        ASSERT_EQ(EC_OK, ec);
        const auto &locations = result.cache_locations_view();
        ASSERT_EQ(qt == QueryType::QT_PREFIX_MATCH ? 1u : keys.size(), locations.size());
        EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, locations[0].type());
        ASSERT_EQ(1u, locations[0].SpecCount());
        EXPECT_EQ("tair://" + tair_name_ + "/101/tp0", locations[0].SpecUriString(0));
        for (size_t i = 1; i < locations.size(); ++i) {
            for (size_t j = 0; j < locations[i].SpecCount(); ++j) {
                EXPECT_TRUE(locations[i].SpecUriString(j).empty());
            }
        }
        auto [len_ec, len] =
            cache_manager_->GetCacheLocationLen(request_context_.get(), instance_id_, qt, keys, {}, sw_size);
        ASSERT_EQ(EC_OK, len_ec);
        EXPECT_EQ(1, len);
    }

    // Ordinary misses must not prune the reported locations.
    const std::vector<BackendSelector> selectors = {
        {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, LocationSelectStrategy::LSS_WEIGHTED_RANDOM},
        {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_WEIGHTED_RANDOM}};
    auto [ec, rows] = cache_manager_->GetCacheLocationsByBackend(
        request_context_.get(), instance_id_, QueryType::QT_BATCH_GET, keys, {}, size_t{0}, 0, {}, selectors);
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(3u, rows.size());
    EXPECT_EQ(2u, rows[0].cache_locations_view().size());
    ASSERT_EQ(1u, rows[1].cache_locations_view().size());
    EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, rows[1].cache_locations_view()[0].type());
    ASSERT_EQ(1u, rows[2].cache_locations_view().size());
    EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, rows[2].cache_locations_view()[0].type());
}

TEST_F(HostCacheStateWithoutP2PTest, GetLocationsChecksTairOncePerStorage) {
    Prepare(CacheManager::QueryType::QT_UNSPECIFIED, createLocationSpecInfos());
    const std::string second_store = "second_tair";
    auto second_backend = std::make_shared<testing::NiceMock<MockDataStorageBackend>>(metrics_registry_);
    ON_CALL(*second_backend, Available()).WillByDefault(testing::Return(true));
    registry_manager_->data_storage_manager_->storage_map_[second_store] = second_backend;
    AddTair(101, "tp0");
    AddTairLocation(102, tair_name_, {"tp0", "tp1"});
    AddTairLocation(103, second_store, {"tp0"});

    EXPECT_CALL(*tair_, MightExist(_)).WillOnce([&](const std::vector<std::string_view> &uris) {
        EXPECT_EQ(3u, uris.size());
        std::vector<bool> result;
        for (const std::string_view raw_uri : uris) {
            const DataStorageUri uri(raw_uri);
            EXPECT_EQ(tair_name_, uri.GetHostName());
            result.push_back(uri.GetPath() != "/102/tp1");
        }
        return result;
    });
    EXPECT_CALL(*second_backend, MightExist(_)).WillOnce([&](const std::vector<std::string_view> &uris) {
        EXPECT_THAT(uris, testing::ElementsAre("tair://" + second_store + "/103/tp0"));
        return std::vector<bool>{true};
    });

    const std::vector<BackendSelector> selectors = {
        {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, LocationSelectStrategy::LSS_WEIGHTED_RANDOM}};
    auto [ec, locations] = cache_manager_->GetCacheLocationsByBackend(request_context_.get(),
                                                                      instance_id_,
                                                                      CacheManager::QueryType::QT_BATCH_GET,
                                                                      {101, 102, 103},
                                                                      {},
                                                                      size_t{0},
                                                                      0,
                                                                      {},
                                                                      selectors);
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(3u, locations.size());
    EXPECT_EQ(1u, locations[0].cache_locations_view().size());
    EXPECT_TRUE(locations[1].cache_locations_view().empty());
    EXPECT_EQ(1u, locations[2].cache_locations_view().size());
}

TEST_F(HostCacheStateWithoutP2PTest, GetCacheLocationsByBackendUsesRequestScopedEventVisibilitySnapshot) {
    Prepare(CacheManager::QueryType::QT_UNSPECIFIED, createLocationSpecInfos());
    const std::string peer2 = "192.168.10.22:8080";
    const std::string peer3 = "192.168.10.23:8080";
    InitializeEventReporter(instance_id_, peer2, proto::meta::ST_EVENT_REPORT_L2);
    InitializeEventReporter(instance_id_, peer3, proto::meta::ST_EVENT_REPORT_L2);

    // Report BOTH L1P5 and L2 on the same keys to verify selecting only L2 skips L1P5 snapshotting.
    for (int64_t key : {101, 102, 103}) {
        ReportFrom(worker_, proto::meta::ST_EVENT_REPORT_L1P5, key, {"tp0"});
        ReportFrom(peer_, proto::meta::ST_EVENT_REPORT_L2, key, {"tp0"});
        ReportFrom(peer2, proto::meta::ST_EVENT_REPORT_L2, key, {"tp0"});
        ReportFrom(peer3, proto::meta::ST_EVENT_REPORT_L2, key, {"tp0"});
    }
    AddTair(201, "tp0");
    ON_CALL(*tair_, MightExist(_)).WillByDefault([](const std::vector<std::string_view> &uris) {
        return std::vector<bool>(uris.size(), true);
    });

    const std::vector<BackendSelector> selectors = {
        {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, LocationSelectStrategy::LSS_WEIGHTED_RANDOM},
        {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_PREFIX},
    };

    {
        Stub stub;
        event_report_visibility_snapshot_stub::Reset();
        stub.set(ADDR(EventReportBackend, GetQueryVisibilitySnapshot),
                 event_report_visibility_snapshot_stub::CountSnapshot);
        stub.set(ADDR(EventReportBackend, GetQueryVisibilityState),
                 event_report_visibility_snapshot_stub::CountPerLocState);

        // 3 keys x (1 L1P5 + 3 L2) locations; selecting L2 must take only 1 L2 snapshot (skipping L1P5)
        // and never call per-location GetQueryVisibilityState.
        auto [ec, locations] = cache_manager_->GetCacheLocationsByBackend(request_context_.get(),
                                                                          instance_id_,
                                                                          CacheManager::QueryType::QT_BATCH_GET,
                                                                          {101, 102, 103},
                                                                          {},
                                                                          size_t{0},
                                                                          0,
                                                                          {},
                                                                          selectors);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(3u, locations.size());
        for (const auto &entry : locations) {
            ASSERT_EQ(1u, entry.cache_locations_view().size());
            EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, entry.cache_locations_view()[0].type());
        }
        EXPECT_EQ(0u, event_report_visibility_snapshot_stub::per_loc_state_calls.load());
        EXPECT_EQ(1u, event_report_visibility_snapshot_stub::snapshot_calls.load());

        // Lazy initialization: a request touching no EventReport locations takes zero snapshots.
        event_report_visibility_snapshot_stub::Reset();
        auto [tair_ec, tair_locations] =
            cache_manager_->GetCacheLocationsByBackend(request_context_.get(),
                                                       instance_id_,
                                                       CacheManager::QueryType::QT_BATCH_GET,
                                                       {201},
                                                       {},
                                                       size_t{0},
                                                       0,
                                                       {},
                                                       selectors);
        ASSERT_EQ(EC_OK, tair_ec);
        ASSERT_EQ(1u, tair_locations.size());
        ASSERT_EQ(1u, tair_locations[0].cache_locations_view().size());
        EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, tair_locations[0].cache_locations_view()[0].type());
        EXPECT_EQ(0u, event_report_visibility_snapshot_stub::per_loc_state_calls.load());
        EXPECT_EQ(0u, event_report_visibility_snapshot_stub::snapshot_calls.load());

        // Negative visibility checks: offline reporters and stale strict-snapshot versions must be filtered out.
        auto l2_backend = std::dynamic_pointer_cast<EventReportBackend>(
            registry_manager_->data_storage_manager_->GetDataStorageBackend("host_state_vineyard"));
        ASSERT_NE(nullptr, l2_backend);
        {
            std::shared_lock<std::shared_mutex> lock(l2_backend->nodes_mutex_);
            auto &nodes = l2_backend->instance_nodes_.at(instance_id_);
            nodes.at(peer2)->available.store(false, std::memory_order_relaxed);
            nodes.at(peer3)->available.store(false, std::memory_order_relaxed);
            std::lock_guard<std::mutex> state_lock(nodes.at(peer_)->lifecycle_fence->state_mutex);
            nodes.at(peer_)->lifecycle_fence->snapshot_state.strict_query_visibility = true;
            nodes.at(peer_)->lifecycle_fence->snapshot_state.committed = "a1b2c3d4";
        }
        event_report_visibility_snapshot_stub::Reset();
        auto [stale_ec, stale_locations] =
            cache_manager_->GetCacheLocationsByBackend(request_context_.get(),
                                                       instance_id_,
                                                       CacheManager::QueryType::QT_BATCH_GET,
                                                       {101, 102, 103},
                                                       {},
                                                       size_t{0},
                                                       0,
                                                       {},
                                                       selectors);
        ASSERT_EQ(EC_OK, stale_ec);
        ASSERT_EQ(3u, stale_locations.size());
        for (const auto &entry : stale_locations) {
            EXPECT_TRUE(entry.cache_locations_view().empty());
        }
        EXPECT_EQ(0u, event_report_visibility_snapshot_stub::per_loc_state_calls.load());
        EXPECT_EQ(1u, event_report_visibility_snapshot_stub::snapshot_calls.load());

        // Reporting key 101 under committed version "a1b2c3d4" makes only key 101 visible again.
        // ReportEvent automatically stamps s_v=<committed> onto delta additions.
        ReportFrom(peer_, proto::meta::ST_EVENT_REPORT_L2, 101, {"tp0"});
        event_report_visibility_snapshot_stub::Reset();
        auto [partial_ec, partial_locations] =
            cache_manager_->GetCacheLocationsByBackend(request_context_.get(),
                                                       instance_id_,
                                                       CacheManager::QueryType::QT_BATCH_GET,
                                                       {101, 102, 103},
                                                       {},
                                                       size_t{0},
                                                       0,
                                                       {},
                                                       selectors);
        ASSERT_EQ(EC_OK, partial_ec);
        ASSERT_EQ(3u, partial_locations.size());
        ASSERT_EQ(1u, partial_locations[0].cache_locations_view().size());
        EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                  partial_locations[0].cache_locations_view()[0].type());
        EXPECT_TRUE(partial_locations[1].cache_locations_view().empty());
        EXPECT_TRUE(partial_locations[2].cache_locations_view().empty());
        EXPECT_EQ(0u, event_report_visibility_snapshot_stub::per_loc_state_calls.load());
        EXPECT_EQ(1u, event_report_visibility_snapshot_stub::snapshot_calls.load());

        // Restore peer visibility for the fallback check below.
        {
            std::shared_lock<std::shared_mutex> lock(l2_backend->nodes_mutex_);
            auto &nodes = l2_backend->instance_nodes_.at(instance_id_);
            nodes.at(peer2)->available.store(true, std::memory_order_relaxed);
            nodes.at(peer3)->available.store(true, std::memory_order_relaxed);
            std::lock_guard<std::mutex> state_lock(nodes.at(peer_)->lifecycle_fence->state_mutex);
            nodes.at(peer_)->lifecycle_fence->snapshot_state.strict_query_visibility = false;
            nodes.at(peer_)->lifecycle_fence->snapshot_state.committed.clear();
        }
    }

    auto disabled_backend = std::make_shared<EventReportBackend>(metrics_registry_);
    StorageConfig disabled_cfg;
    disabled_cfg.set_global_unique_name("disabled_vineyard");
    disabled_cfg.set_type(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2);
    disabled_cfg.set_storage_spec(std::make_shared<EventReportStorageSpec>());
    ASSERT_EQ(EC_OK, disabled_backend->Open(disabled_cfg, "disabled_vineyard_test"));
    disabled_backend->SetAvailable(false);
    registry_manager_->data_storage_manager_->storage_map_["disabled_vineyard"] = disabled_backend;

    // All candidates for L2 unavailable: tier is cached as unavailable for the request and all L2 locations
    // fail closed without taking any visibility snapshot.
    {
        registry_manager_->instance_group_configs_["default"]->set_event_report_storage_candidates(
            {"host_state_subscriber", "disabled_vineyard"});
        Stub stub;
        event_report_visibility_snapshot_stub::Reset();
        stub.set(ADDR(EventReportBackend, GetQueryVisibilitySnapshot),
                 event_report_visibility_snapshot_stub::CountSnapshot);
        stub.set(ADDR(EventReportBackend, GetQueryVisibilityState),
                 event_report_visibility_snapshot_stub::CountPerLocState);

        auto [unavailable_ec, unavailable_locations] =
            cache_manager_->GetCacheLocationsByBackend(request_context_.get(),
                                                       instance_id_,
                                                       CacheManager::QueryType::QT_BATCH_GET,
                                                       {101, 102, 103},
                                                       {},
                                                       size_t{0},
                                                       0,
                                                       {},
                                                       selectors);
        ASSERT_EQ(EC_OK, unavailable_ec);
        ASSERT_EQ(3u, unavailable_locations.size());
        for (const auto &entry : unavailable_locations) {
            EXPECT_TRUE(entry.cache_locations_view().empty());
        }
        EXPECT_EQ(0u, event_report_visibility_snapshot_stub::per_loc_state_calls.load());
        EXPECT_EQ(0u, event_report_visibility_snapshot_stub::snapshot_calls.load());
    }

    // Fallback to the first available EventReport candidate when an earlier candidate is disabled.
    registry_manager_->instance_group_configs_["default"]->set_event_report_storage_candidates(
        {"host_state_subscriber", "disabled_vineyard", "host_state_vineyard"});

    auto [fallback_ec, fallback_locations] =
        cache_manager_->GetCacheLocationsByBackend(request_context_.get(),
                                                   instance_id_,
                                                   CacheManager::QueryType::QT_BATCH_GET,
                                                   {101, 102, 103},
                                                   {},
                                                   size_t{0},
                                                   0,
                                                   {},
                                                   selectors);
    ASSERT_EQ(EC_OK, fallback_ec);
    ASSERT_EQ(3u, fallback_locations.size());
    for (const auto &entry : fallback_locations) {
        ASSERT_EQ(1u, entry.cache_locations_view().size());
        EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, entry.cache_locations_view()[0].type());
    }
}

TEST_F(HostCacheStateWithoutP2PTest, WriteFilterAndCacheLocationUseRequestScopedEventVisibilitySnapshot) {
    Prepare(CacheManager::QueryType::QT_UNSPECIFIED, createLocationSpecInfos());
    const std::string peer2 = "192.168.10.32:8080";
    InitializeEventReporter(instance_id_, peer2, proto::meta::ST_EVENT_REPORT_L2);
    for (int64_t key : {101, 102, 103}) {
        ReportFrom(peer_, proto::meta::ST_EVENT_REPORT_L2, key, {"tp0"});
        ReportFrom(peer2, proto::meta::ST_EVENT_REPORT_L2, key, {"tp0"});
        AddTair(key, "tp0");
    }
    // Key 104 only has an offline L2 reporter so StartWriteCache must treat it as missing and schedule a write.
    ReportFrom(peer2, proto::meta::ST_EVENT_REPORT_L2, 104, {"tp0"});
    ON_CALL(*tair_, MightExist(_)).WillByDefault([](const std::vector<std::string_view> &uris) {
        return std::vector<bool>(uris.size(), true);
    });

    Stub stub;
    stub.set(ADDR(EventReportBackend, GetQueryVisibilitySnapshot),
             event_report_visibility_snapshot_stub::CountSnapshot);
    stub.set(ADDR(EventReportBackend, GetQueryVisibilityState),
             event_report_visibility_snapshot_stub::CountPerLocState);

    // 1. StartWriteCache (FilterWriteCache) — only L2 locations exist, so only 1 L2 snapshot is taken.
    event_report_visibility_snapshot_stub::Reset();
    {
        auto [ec, swci] =
            cache_manager_->StartWriteCache(request_context_.get(), instance_id_, {101, 102, 103}, {}, {}, 100000000);
        ASSERT_EQ(EC_OK, ec);
        EXPECT_TRUE(swci.locations().cache_locations_view().empty());
        EXPECT_EQ(0u, event_report_visibility_snapshot_stub::per_loc_state_calls.load());
        EXPECT_EQ(1u, event_report_visibility_snapshot_stub::snapshot_calls.load());
    }

    // 2. StartWriteCache with min_replica_count > 1 (FilterWriteCacheWithMinReplica)
    event_report_visibility_snapshot_stub::Reset();
    {
        auto [ec, swci] = cache_manager_->StartWriteCache(
            request_context_.get(), instance_id_, {101, 102, 103}, {}, {}, 100000000, 2);
        ASSERT_EQ(EC_OK, ec);
        EXPECT_TRUE(swci.locations().cache_locations_view().empty());
        EXPECT_EQ(0u, event_report_visibility_snapshot_stub::per_loc_state_calls.load());
        EXPECT_EQ(1u, event_report_visibility_snapshot_stub::snapshot_calls.load());
    }

    // 3. FilterWriteCache treats offline EventReport locations as missing via the request snapshot.
    auto l2_backend = std::dynamic_pointer_cast<EventReportBackend>(
        registry_manager_->data_storage_manager_->GetDataStorageBackend("host_state_vineyard"));
    ASSERT_NE(nullptr, l2_backend);
    {
        std::shared_lock<std::shared_mutex> lock(l2_backend->nodes_mutex_);
        l2_backend->instance_nodes_.at(instance_id_).at(peer2)->available.store(false, std::memory_order_relaxed);
    }
    event_report_visibility_snapshot_stub::Reset();
    {
        auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher(instance_id_);
        ASSERT_NE(nullptr, meta_searcher);
        CacheManager::KeyVector new_keys;
        std::vector<std::string_view> new_group_names;
        BlockMask block_mask;
        std::vector<std::string> tiered_targets;
        ASSERT_EQ(EC_OK,
                  cache_manager_->FilterWriteCache(request_context_.get(),
                                                   instance_id_,
                                                   meta_searcher.get(),
                                                   {101, 104},
                                                   new_keys,
                                                   {},
                                                   new_group_names,
                                                   block_mask,
                                                   0,
                                                   tiered_targets));
        EXPECT_EQ((CacheManager::KeyVector{104}), new_keys);
        EXPECT_EQ(0u, event_report_visibility_snapshot_stub::per_loc_state_calls.load());
        EXPECT_EQ(1u, event_report_visibility_snapshot_stub::snapshot_calls.load());
    }
    {
        std::shared_lock<std::shared_mutex> lock(l2_backend->nodes_mutex_);
        l2_backend->instance_nodes_.at(instance_id_).at(peer2)->available.store(true, std::memory_order_relaxed);
    }

    // 4. GetCacheLocation (QT_BATCH_GET, QT_PREFIX_MATCH, QT_REVERSE_ROLL_SW_MATCH) & GetCacheLocationLen
    for (auto qt : {CacheManager::QueryType::QT_BATCH_GET,
                    CacheManager::QueryType::QT_PREFIX_MATCH,
                    CacheManager::QueryType::QT_REVERSE_ROLL_SW_MATCH}) {
        event_report_visibility_snapshot_stub::Reset();
        const int32_t sw_size = qt == CacheManager::QueryType::QT_REVERSE_ROLL_SW_MATCH ? 2 : 0;
        auto [ec, locs] = cache_manager_->GetCacheLocation(
            request_context_.get(), instance_id_, qt, {101, 102, 103}, {}, size_t{0}, sw_size, {});
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(3u, locs.cache_locations_view().size());
        EXPECT_EQ(0u, event_report_visibility_snapshot_stub::per_loc_state_calls.load());
        EXPECT_EQ(0u, event_report_visibility_snapshot_stub::snapshot_calls.load());
    }

    event_report_visibility_snapshot_stub::Reset();
    {
        auto [ec, len] = cache_manager_->GetCacheLocationLen(
            request_context_.get(), instance_id_, CacheManager::QueryType::QT_PREFIX_MATCH, {101, 102, 103}, {}, 0);
        ASSERT_EQ(EC_OK, ec);
        EXPECT_EQ(3, len);
        EXPECT_EQ(0u, event_report_visibility_snapshot_stub::per_loc_state_calls.load());
        EXPECT_EQ(0u, event_report_visibility_snapshot_stub::snapshot_calls.load());
    }

    // 5. Explicitly selecting both tiers still captures one snapshot per tier.
    for (int64_t key : {101, 102, 103}) {
        ReportFrom(worker_, proto::meta::ST_EVENT_REPORT_L1P5, key, {"tp0"});
    }
    event_report_visibility_snapshot_stub::Reset();
    {
        const std::vector<BackendSelector> selectors = {
            {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, LocationSelectStrategy::LSS_WEIGHTED_RANDOM},
            {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_WEIGHTED_RANDOM}};
        const auto qt = CacheManager::QueryType::QT_BATCH_GET;
        auto [ec, rows] = cache_manager_->GetCacheLocationsByBackend(
            request_context_.get(), instance_id_, qt, {101, 102, 103}, {}, size_t{0}, 0, {}, selectors);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(3u, rows.size());
        EXPECT_EQ(0u, event_report_visibility_snapshot_stub::per_loc_state_calls.load());
        EXPECT_EQ(2u, event_report_visibility_snapshot_stub::snapshot_calls.load());
    }
}

TEST_F(HostCacheStateWithoutP2PTest, GetCacheLocationLenAndStartWriteCacheBatchOrdinaryStorageExist) {
    Prepare(CacheManager::QueryType::QT_UNSPECIFIED, createLocationSpecInfos());
    const std::string second_tair = "host_state_tair_2";
    auto second_backend = std::make_shared<testing::NiceMock<MockDataStorageBackend>>(metrics_registry_);
    ON_CALL(*second_backend, GetType()).WillByDefault(testing::Return(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL));
    ON_CALL(*second_backend, Available()).WillByDefault(testing::Return(true));
    ON_CALL(*second_backend, DoOpen(_, _)).WillByDefault(testing::Return(EC_OK));
    StorageConfig second_config;
    second_config.set_global_unique_name(second_tair);
    second_config.set_type(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL);
    ASSERT_EQ(EC_OK, second_backend->Open(second_config, "host_state_tair_2_test"));
    registry_manager_->data_storage_manager_->storage_map_[second_tair] = second_backend;
    auto group = registry_manager_->instance_group_configs_["default"];
    auto candidates = group->storage_candidates();
    candidates.push_back(second_tair);
    group->set_storage_candidates(candidates);

    AddTairLocation(101, tair_name_, {"tp0", "tp1"});
    AddTairLocation(102, tair_name_, {"tp0", "tp1"});
    AddTairLocation(103, tair_name_, {"tp0", "tp1"});
    AddTairLocation(102, second_tair, {"tp0", "tp1"});
    AddTairLocation(103, second_tair, {"tp0", "tp1"});

    const auto expect_single_batch_per_storage = [&](bool key102_primary_missing) {
        EXPECT_CALL(*tair_, MightExist(testing::SizeIs(6)))
            .WillOnce([key102_primary_missing](const std::vector<std::string_view> &uris) {
                std::vector<bool> results;
                results.reserve(uris.size());
                for (const std::string_view uri : uris) {
                    const bool is_102 = uri.find("/102/") != std::string_view::npos;
                    results.push_back(!(key102_primary_missing && is_102));
                }
                return results;
            });
        EXPECT_CALL(*second_backend, MightExist(testing::SizeIs(4)))
            .WillOnce(testing::Return(std::vector<bool>{true, true, true, true}));
    };

    // 1. GetCacheLocation (QT_BATCH_GET, QT_PREFIX_MATCH, QT_REVERSE_ROLL_SW_MATCH)
    for (auto qt : {CacheManager::QueryType::QT_BATCH_GET, CacheManager::QueryType::QT_PREFIX_MATCH}) {
        expect_single_batch_per_storage(/*key102_primary_missing=*/false);
        auto [ec, locs] = cache_manager_->GetCacheLocation(
            request_context_.get(), instance_id_, qt, {101, 102, 103}, {}, size_t{0}, 0, {});
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(3u, locs.cache_locations_view().size());
        ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(tair_.get()));
        ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(second_backend.get()));
    }
    {
        // ReverseRollSW (sw_size=2) hits tail window [102, 103] and avoids probing unvisited key 101.
        EXPECT_CALL(*tair_, MightExist(testing::SizeIs(4)))
            .WillOnce(testing::Return(std::vector<bool>{true, true, true, true}));
        EXPECT_CALL(*second_backend, MightExist(testing::SizeIs(4)))
            .WillOnce(testing::Return(std::vector<bool>{true, true, true, true}));
        auto [ec, locs] = cache_manager_->GetCacheLocation(request_context_.get(),
                                                           instance_id_,
                                                           CacheManager::QueryType::QT_REVERSE_ROLL_SW_MATCH,
                                                           {101, 102, 103},
                                                           {},
                                                           size_t{0},
                                                           2,
                                                           {});
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(3u, locs.cache_locations_view().size());
        ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(tair_.get()));
        ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(second_backend.get()));
    }

    // 2. GetCacheLocationLen (QT_PREFIX_MATCH)
    {
        expect_single_batch_per_storage(/*key102_primary_missing=*/false);
        auto [ec, len] = cache_manager_->GetCacheLocationLen(
            request_context_.get(), instance_id_, CacheManager::QueryType::QT_PREFIX_MATCH, {101, 102, 103}, {}, 0);
        ASSERT_EQ(EC_OK, ec);
        EXPECT_EQ(3, len);
        ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(tair_.get()));
        ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(second_backend.get()));
    }

    // 3. StartWriteCache (FilterWriteCache and FilterWriteCacheWithMinReplica)
    {
        expect_single_batch_per_storage(/*key102_primary_missing=*/false);
        auto [ec, swci] =
            cache_manager_->StartWriteCache(request_context_.get(), instance_id_, {101, 102, 103}, {}, {}, 100000000);
        ASSERT_EQ(EC_OK, ec);
        EXPECT_TRUE(swci.locations().cache_locations_view().empty());
        ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(tair_.get()));
        ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(second_backend.get()));
    }
    {
        // FilterWriteCacheWithMinReplica: keys 102 and 103 each have 2 Tair replicas (4 URIs per storage).
        EXPECT_CALL(*tair_, MightExist(testing::SizeIs(4)))
            .WillOnce(testing::Return(std::vector<bool>{true, true, true, true}));
        EXPECT_CALL(*second_backend, MightExist(testing::SizeIs(4)))
            .WillOnce(testing::Return(std::vector<bool>{true, true, true, true}));
        auto [ec, swci] =
            cache_manager_->StartWriteCache(request_context_.get(), instance_id_, {102, 103}, {}, {}, 100000000, 2);
        ASSERT_EQ(EC_OK, ec);
        EXPECT_TRUE(swci.locations().cache_locations_view().empty());
        ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(tair_.get()));
        ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(second_backend.get()));
    }
    {
        // FilterWriteCacheWithMinReplica skips excluded storage types completely during batch Exist.
        auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher(instance_id_);
        ASSERT_NE(nullptr, meta_searcher);
        EXPECT_CALL(*tair_, MightExist(_)).Times(0);
        EXPECT_CALL(*second_backend, MightExist(_)).Times(0);
        CacheManager::KeyVector new_keys;
        std::vector<std::string_view> new_groups;
        BlockMask block_mask;
        std::vector<std::string> tiered_targets;
        ASSERT_EQ(EC_OK,
                  cache_manager_->FilterWriteCacheWithMinReplica(request_context_.get(),
                                                                 instance_id_,
                                                                 meta_searcher.get(),
                                                                 {102, 103},
                                                                 new_keys,
                                                                 {},
                                                                 new_groups,
                                                                 block_mask,
                                                                 1,
                                                                 tiered_targets,
                                                                 std::nullopt,
                                                                 {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL}));
        EXPECT_EQ((CacheManager::KeyVector{102, 103}), new_keys);
        ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(tair_.get()));
        ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(second_backend.get()));
    }

    // 4. Partial missing ordinary location in GetCacheLocation falls back to the surviving replica in 1 batch call.
    {
        expect_single_batch_per_storage(/*key102_primary_missing=*/true);
        auto [ec, locs] = cache_manager_->GetCacheLocation(request_context_.get(),
                                                           instance_id_,
                                                           CacheManager::QueryType::QT_BATCH_GET,
                                                           {101, 102, 103},
                                                           {},
                                                           size_t{0},
                                                           0,
                                                           {});
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(3u, locs.cache_locations_view().size());
        ASSERT_TRUE(locs.cache_locations_view()[1].HasSpecs());
        EXPECT_NE(std::string::npos, locs.cache_locations_view()[1].SpecUriString(0).find(second_tair));
        ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(tair_.get()));
        ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(second_backend.get()));
    }
}

TEST_F(HostCacheStateWithoutP2PTest, ShortMightExistReturnSkipsHitsAndNeverPrunesToDeleting) {
    // Keep background quota eviction from deleting the replicas checked by this read-path test.
    cache_manager_->cache_reclaimer()->Stop();
    Prepare(CacheManager::QueryType::QT_BATCH_GET, {LocationSpecInfo("tp0", 16)});
    ON_CALL(*tair_, Delete(_, _, _))
        .WillByDefault([](const std::vector<DataStorageUri> &uris, const std::string &, std::function<void()> cb) {
            if (cb) {
                cb();
            }
            return std::vector<ErrorCode>(uris.size(), EC_OK);
        });

    const std::vector<int64_t> keys{201, 202, 203};
    for (int64_t key : keys) {
        AddTairLocation(key, tair_name_, {"tp0"});
    }

    auto searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher(instance_id_);
    ASSERT_NE(nullptr, searcher);
    auto get_tair_statuses = [&]() {
        std::vector<std::optional<CacheLocationStatus>> statuses(keys.size(), std::nullopt);
        CacheLocationMapVector maps;
        EXPECT_EQ(EC_OK, searcher->BatchGetLocation(request_context_.get(), keys, BlockMaskOffset{0}, maps));
        for (size_t i = 0; i < keys.size() && i < maps.size(); ++i) {
            for (const auto &[id, loc] : maps[i]) {
                if (loc && loc->type() == DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL) {
                    statuses[i] = loc->status();
                    break;
                }
            }
        }
        return statuses;
    };

    auto expect_miss = [](const CacheLocationView &loc) {
        EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_UNKNOWN, loc.type());
        expectEmptySpec(loc);
    };
    auto expect_hit = [](const CacheLocationView &loc) {
        EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, loc.type());
        ASSERT_TRUE(loc.HasSpecs());
        EXPECT_FALSE(loc.SpecUriString(0).empty());
    };

    // Short return (size 1 != 3): none of the 3 keys may hit, and none may transition to CLS_DELETING or be deleted.
    EXPECT_CALL(*tair_, Delete(_, _, _)).Times(0);

    // 1. Ordinary reads (QT_BATCH_GET, QT_PREFIX_MATCH, QT_REVERSE_ROLL_SW_MATCH) and GetCacheLocationsByBackend.
    {
        EXPECT_CALL(*tair_, MightExist(testing::SizeIs(3))).WillOnce(testing::Return(std::vector<bool>{true}));
        auto [ec, locs] = cache_manager_->GetCacheLocation(
            request_context_.get(), instance_id_, CacheManager::QueryType::QT_BATCH_GET, keys, {}, size_t{0}, 0, {});
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(3u, locs.cache_locations_view().size());
        for (const auto &loc : locs.cache_locations_view()) {
            expect_miss(loc);
        }
    }
    {
        EXPECT_CALL(*tair_, MightExist(testing::SizeIs(3))).WillOnce(testing::Return(std::vector<bool>{true}));
        auto [ec, locs] = cache_manager_->GetCacheLocation(
            request_context_.get(), instance_id_, CacheManager::QueryType::QT_PREFIX_MATCH, keys, {}, size_t{0}, 0, {});
        ASSERT_EQ(EC_OK, ec);
        EXPECT_TRUE(locs.cache_locations_view().empty());
    }
    {
        // ReverseRollSW (sw_size=2) probes tail window [202, 203]; short return marks both unknown,
        // causing offset 0 (key 202) to miss and shifting base past 0 without probing key 201.
        EXPECT_CALL(*tair_, MightExist(testing::SizeIs(2))).WillOnce(testing::Return(std::vector<bool>{true}));
        auto [ec, locs] = cache_manager_->GetCacheLocation(request_context_.get(),
                                                           instance_id_,
                                                           CacheManager::QueryType::QT_REVERSE_ROLL_SW_MATCH,
                                                           keys,
                                                           {},
                                                           size_t{0},
                                                           2,
                                                           {});
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(3u, locs.cache_locations_view().size());
        for (const auto &loc : locs.cache_locations_view()) {
            expect_miss(loc);
        }
    }
    {
        EXPECT_CALL(*tair_, MightExist(testing::SizeIs(3))).WillOnce(testing::Return(std::vector<bool>{true}));
        std::vector<BackendSelector> selectors = {
            {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, LocationSelectStrategy::LSS_WEIGHTED_RANDOM},
        };
        auto [ec, batch] = cache_manager_->GetCacheLocationsByBackend(request_context_.get(),
                                                                      instance_id_,
                                                                      CacheManager::QueryType::QT_BATCH_GET,
                                                                      keys,
                                                                      {},
                                                                      size_t{0},
                                                                      0,
                                                                      {},
                                                                      selectors);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(3u, batch.size());
        for (const auto &per_key : batch) {
            EXPECT_TRUE(per_key.cache_locations_view().empty());
        }
    }

    // 2. Write filters (FilterWriteCache & FilterWriteCacheWithMinReplica): unknown locations are never pruned.
    {
        EXPECT_CALL(*tair_, MightExist(testing::SizeIs(3))).WillOnce(testing::Return(std::vector<bool>{true}));
        CacheManager::KeyVector new_keys;
        std::vector<std::string_view> new_groups;
        BlockMask block_mask;
        std::vector<std::string> tiered_targets;
        ASSERT_EQ(EC_OK,
                  cache_manager_->FilterWriteCache(request_context_.get(),
                                                   instance_id_,
                                                   searcher.get(),
                                                   keys,
                                                   new_keys,
                                                   {},
                                                   new_groups,
                                                   block_mask,
                                                   1,
                                                   tiered_targets));
        EXPECT_EQ(keys, new_keys);
    }
    {
        EXPECT_CALL(*tair_, MightExist(testing::SizeIs(3))).WillOnce(testing::Return(std::vector<bool>{true}));
        CacheManager::KeyVector new_keys;
        std::vector<std::string_view> new_groups;
        BlockMask block_mask;
        std::vector<std::string> tiered_targets;
        ASSERT_EQ(EC_OK,
                  cache_manager_->FilterWriteCacheWithMinReplica(request_context_.get(),
                                                                 instance_id_,
                                                                 searcher.get(),
                                                                 keys,
                                                                 new_keys,
                                                                 {},
                                                                 new_groups,
                                                                 block_mask,
                                                                 1,
                                                                 tiered_targets));
        EXPECT_EQ(keys, new_keys);
    }

    auto statuses_after_short_return = get_tair_statuses();
    ASSERT_EQ(3u, statuses_after_short_return.size());
    for (size_t i = 0; i < 3; ++i) {
        ASSERT_TRUE(statuses_after_short_return[i].has_value());
        EXPECT_EQ(CLS_SERVING, *statuses_after_short_return[i]);
    }
    ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(tair_.get()));

    // 3. Control group: full-length return with exactly one false (key 202) hits 201 & 203 and prunes only 202.
    std::atomic<bool> delete_called{false};
    EXPECT_CALL(*tair_, Delete(testing::SizeIs(1), _, _))
        .WillOnce(
            [&delete_called](const std::vector<DataStorageUri> &uris, const std::string &, std::function<void()> cb) {
                EXPECT_NE(std::string::npos, uris[0].ToUriString().find("/202/"));
                delete_called.store(true, std::memory_order_release);
                if (cb) {
                    cb();
                }
                return std::vector<ErrorCode>{EC_OK};
            });
    EXPECT_CALL(*tair_, MightExist(testing::SizeIs(3))).WillOnce([](const std::vector<std::string_view> &uris) {
        std::vector<bool> results;
        results.reserve(uris.size());
        for (const std::string_view uri : uris) {
            results.push_back(uri.find("/202/") == std::string_view::npos);
        }
        return results;
    });
    {
        auto [ec, locs] = cache_manager_->GetCacheLocation(
            request_context_.get(), instance_id_, CacheManager::QueryType::QT_BATCH_GET, keys, {}, size_t{0}, 0, {});
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(3u, locs.cache_locations_view().size());
        expect_hit(locs.cache_locations_view()[0]);
        expect_miss(locs.cache_locations_view()[1]);
        expect_hit(locs.cache_locations_view()[2]);
    }

    // Wait for the confirmed-missing replica (key 202) to invoke storage Delete and transition to CLS_DELETING / be
    // cleaned up.
    bool key202_pruned = false;
    for (int attempt = 0; attempt < 200; ++attempt) {
        const auto statuses = get_tair_statuses();
        if (delete_called.load(std::memory_order_acquire) &&
            (!statuses[1].has_value() || *statuses[1] == CLS_DELETING)) {
            key202_pruned = true;
            ASSERT_TRUE(statuses[0].has_value());
            EXPECT_EQ(CLS_SERVING, *statuses[0]);
            ASSERT_TRUE(statuses[2].has_value());
            EXPECT_EQ(CLS_SERVING, *statuses[2]);
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    EXPECT_TRUE(key202_pruned);
    ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(tair_.get()));
}

TEST_F(HostCacheStateWithoutP2PTest, SharedStorageDoesNotBecomeALocalHost) {
    Prepare(CacheManager::QueryType::QT_PREFIX_MATCH, createLocationSpecInfos());
    Report(101, {"tp0"});
    AddTair(102, "tp0");
    AddTair(103, "tp0");

    const std::string storage_name = "shared_hf3fs";
    auto backend = std::make_shared<testing::NiceMock<MockDataStorageBackend>>(metrics_registry_);
    registry_manager_->data_storage_manager_->storage_map_[storage_name] = backend;
    auto searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher(instance_id_);
    ASSERT_NE(nullptr, searcher);
    auto location = std::make_shared<CacheLocation>(
        DataStorageType::DATA_STORAGE_TYPE_HF3FS,
        1,
        std::vector<LocationSpec>{LocationSpec("tp0", "hf3fs://" + storage_name + "/block?size=1")});
    std::vector<std::string> ids;
    ASSERT_EQ(EC_OK, BatchAddLocationForTest(searcher, request_context_.get(), {101}, {location}, ids));
    ASSERT_EQ(1u, ids.size());
    std::vector<std::vector<ErrorCode>> results;
    ASSERT_EQ(EC_OK,
              searcher->BatchUpdateLocationStatus(request_context_.get(), {101}, {{{ids[0], CLS_SERVING}}}, results));

    const auto query = [&](size_t top_k, int64_t global) {
        auto [ec, matches] = cache_manager_->GetHostCacheState(request_context_.get(),
                                                               instance_id_,
                                                               CacheManager::QueryType::QT_PREFIX_MATCH,
                                                               {101, 102, 103},
                                                               {},
                                                               top_k,
                                                               {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL});
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(1u, matches.size());
        EXPECT_EQ(worker_, matches[0].host_ip_port);
        EXPECT_EQ(1, matches[0].local);
        EXPECT_EQ(global, matches[0].global);
    };

    EXPECT_CALL(*backend, MightExist(_)).Times(0);
    EXPECT_CALL(*tair_, MightExist(_)).Times(0);
    query(0, 1);
    ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(tair_.get()));
    EXPECT_CALL(*tair_, MightExist(testing::SizeIs(2))).WillOnce(testing::Return(std::vector<bool>{true, true}));
    query(1, 3);
}

TEST_F(HostCacheStateWithoutP2PTest, PureTairUsesAvailableReporterHosts) {
    Prepare(CacheManager::QueryType::QT_PREFIX_MATCH, createLocationSpecInfos());
    AddTair(101, "tp0");
    AddTair(102, "tp0");
    ON_CALL(*tair_, MightExist(_)).WillByDefault([](const std::vector<std::string_view> &uris) {
        return std::vector<bool>(uris.size(), true);
    });

    const auto query = [&](size_t top_k) {
        return cache_manager_->GetHostCacheState(request_context_.get(),
                                                 instance_id_,
                                                 CacheManager::QueryType::QT_PREFIX_MATCH,
                                                 {101, 102},
                                                 {"mem"},
                                                 top_k,
                                                 {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL});
    };
    auto [local_ec, local_matches] = query(0);
    ASSERT_EQ(EC_OK, local_ec);
    EXPECT_TRUE(local_matches.empty());

    auto [ec, matches] = query(2);
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(2u, matches.size());
    EXPECT_EQ((std::set<std::string>{worker_, peer_}),
              (std::set<std::string>{matches[0].host_ip_port, matches[1].host_ip_port}));
    for (const auto &match : matches) {
        EXPECT_EQ(0, match.local);
        EXPECT_EQ(2, match.global);
    }

    auto backend = std::dynamic_pointer_cast<EventReportBackend>(
        registry_manager_->data_storage_manager_->GetDataStorageBackend("host_state_subscriber"));
    ASSERT_NE(nullptr, backend);
    backend->SetNodeUnavailable(instance_id_, worker_);
    auto [peer_ec, peer_matches] = query(2);
    ASSERT_EQ(EC_OK, peer_ec);
    ASSERT_EQ(1u, peer_matches.size());
    EXPECT_EQ(peer_, peer_matches[0].host_ip_port);
    EXPECT_EQ(2, peer_matches[0].global);

    backend = std::dynamic_pointer_cast<EventReportBackend>(
        registry_manager_->data_storage_manager_->GetDataStorageBackend("host_state_vineyard"));
    ASSERT_NE(nullptr, backend);
    backend->SetNodeUnavailable(instance_id_, peer_);
    auto [empty_ec, empty_matches] = query(2);
    ASSERT_EQ(EC_OK, empty_ec);
    EXPECT_TRUE(empty_matches.empty());
}

TEST_F(HostCacheStateWithoutP2PTest, TairFillsOnlySpareTopKSlot) {
    Prepare(CacheManager::QueryType::QT_PREFIX_MATCH, createLocationSpecInfos());
    Report(101, {"tp0"});
    AddTair(101, "tp0");
    AddTair(102, "tp0");
    ON_CALL(*tair_, MightExist(_)).WillByDefault([](const std::vector<std::string_view> &uris) {
        return std::vector<bool>(uris.size(), true);
    });

    const auto query = [&](size_t top_k) {
        return cache_manager_->GetHostCacheState(request_context_.get(),
                                                 instance_id_,
                                                 CacheManager::QueryType::QT_PREFIX_MATCH,
                                                 {101, 102},
                                                 {"mem"},
                                                 top_k,
                                                 {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL});
    };
    auto [one_ec, one_match] = query(1);
    ASSERT_EQ(EC_OK, one_ec);
    ASSERT_EQ(1u, one_match.size());
    EXPECT_EQ(worker_, one_match[0].host_ip_port);
    EXPECT_EQ(1, one_match[0].local);
    EXPECT_EQ(2, one_match[0].global);

    auto [two_ec, two_matches] = query(2);
    ASSERT_EQ(EC_OK, two_ec);
    ASSERT_EQ(2u, two_matches.size());
    EXPECT_EQ((std::set<std::string>{worker_, peer_}),
              (std::set<std::string>{two_matches[0].host_ip_port, two_matches[1].host_ip_port}));
    for (const auto &match : two_matches) {
        EXPECT_EQ(match.host_ip_port == worker_ ? 1 : 0, match.local);
        EXPECT_EQ(2, match.global);
    }

    auto backend = std::dynamic_pointer_cast<EventReportBackend>(
        registry_manager_->data_storage_manager_->GetDataStorageBackend("host_state_vineyard"));
    ASSERT_NE(nullptr, backend);
    backend->SetNodeUnavailable(instance_id_, peer_);
    auto [single_ec, single_match] = query(2);
    ASSERT_EQ(EC_OK, single_ec);
    ASSERT_EQ(1u, single_match.size());
    EXPECT_EQ(worker_, single_match[0].host_ip_port);
}

TEST_F(HostCacheStateWithoutP2PTest, TairCandidateRespectsReporterMediumAndReadability) {
    Prepare(CacheManager::QueryType::QT_PREFIX_MATCH, createLocationSpecInfos());
    const std::string disk_only = "10.0.9.3:8080";
    proto::meta::ReportEventRequest register_request;
    register_request.set_instance_id(instance_id_);
    register_request.set_host_ip_port(disk_only);
    register_request.set_storage_type(proto::meta::ST_EVENT_REPORT_L1P5);
    auto *event = register_request.add_events();
    event->set_event_type(proto::meta::EVENT_NODE_REGISTER);
    event->mutable_node_register()->add_mediums("disk");
    proto::meta::ReportEventResponse response;
    ASSERT_EQ(EC_OK, cache_manager_->ReportEvent(request_context_.get(), &register_request, &response));

    AddTair(101, "tp0");
    ON_CALL(*tair_, MightExist(_)).WillByDefault([](const std::vector<std::string_view> &uris) {
        return std::vector<bool>(uris.size(), true);
    });
    const auto query = [&](const std::vector<std::string> &medium_filter) {
        return cache_manager_->GetHostCacheState(request_context_.get(),
                                                 instance_id_,
                                                 CacheManager::QueryType::QT_PREFIX_MATCH,
                                                 {101},
                                                 medium_filter,
                                                 3,
                                                 {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL});
    };
    auto [mem_ec, mem_matches] = query({"mem"});
    ASSERT_EQ(EC_OK, mem_ec);
    ASSERT_EQ(2u, mem_matches.size());
    EXPECT_EQ((std::set<std::string>{worker_, peer_}),
              (std::set<std::string>{mem_matches[0].host_ip_port, mem_matches[1].host_ip_port}));

    auto [disk_ec, disk_matches] = query({"disk"});
    ASSERT_EQ(EC_OK, disk_ec);
    ASSERT_EQ(3u, disk_matches.size());
    EXPECT_EQ((std::set<std::string>{worker_, peer_, disk_only}),
              (std::set<std::string>{
                  disk_matches[0].host_ip_port, disk_matches[1].host_ip_port, disk_matches[2].host_ip_port}));

    ON_CALL(*tair_, MightExist(_)).WillByDefault([](const std::vector<std::string_view> &uris) {
        return std::vector<bool>(uris.size(), false);
    });
    auto [unreadable_ec, unreadable_matches] = query({"mem"});
    ASSERT_EQ(EC_OK, unreadable_ec);
    EXPECT_TRUE(unreadable_matches.empty());
}

TEST_F(HostCacheStateWithoutP2PTest, OptimizerObservationDoesNotAffectQuery) {
    Prepare(CacheManager::QueryType::QT_PREFIX_MATCH, createLocationSpecInfos());
    class CapturePublisher : public EventPublisher {
    public:
        uint64_t CaptureEpoch() const override { return epoch; }
        uint64_t epoch = 0;
        bool Init(const std::string &) override { return true; }
        bool Stop() override { return true; }
        bool Publish(const std::shared_ptr<BaseEvent> &event) override {
            events.push_back(event);
            return accept;
        }
        bool accept = true;
        std::vector<std::shared_ptr<BaseEvent>> events;
    };
    auto publisher = std::make_shared<CapturePublisher>();
    auto query = [&] {
        return cache_manager_->GetHostCacheState(
            request_context_.get(), instance_id_, CacheManager::QueryType::QT_PREFIX_MATCH, {101, 102});
    };
    auto baseline = query();
    ASSERT_EQ(EC_OK, baseline.first);
    EXPECT_TRUE(publisher->events.empty());
    ASSERT_TRUE(cache_manager_->event_manager()->RegisterPublisher("optimizer_event_publisher", publisher));
    EXPECT_EQ(EC_OK, query().first);
    EXPECT_TRUE(publisher->events.empty());
    publisher->epoch = 1;
    auto observed = query();
    EXPECT_EQ(baseline.first, observed.first);
    EXPECT_EQ(baseline.second.size(), observed.second.size());
    ASSERT_EQ(1u, publisher->events.size());
    auto event = std::dynamic_pointer_cast<CacheGetEvent>(publisher->events.front());
    ASSERT_NE(nullptr, event);
    EXPECT_TRUE(event->optimizer_observation());
    EXPECT_EQ(registry_manager_->GetInstanceInfo(request_context_.get(), instance_id_)->block_size(),
              event->block_size());
    EXPECT_EQ(request_context_->trace_id(), event->trace_id());
    EXPECT_EQ(instance_id_, event->event_source());
    EXPECT_EQ((CacheManager::KeyVector{101, 102}), event->get_keys());
    EXPECT_GT(event->event_trigger_time_us(), 0);
    publisher->epoch = 0;
    EXPECT_EQ(EC_OK, query().first);
    EXPECT_EQ(1u, publisher->events.size());
    publisher->epoch = 1;
    publisher->accept = false;
    EXPECT_EQ(EC_OK, query().first);
    ASSERT_TRUE(cache_manager_->event_manager()->RemovePublisher("optimizer_event_publisher"));
    EXPECT_EQ(EC_OK, query().first);
}

TEST_F(HostCacheStateWithoutP2PTest, TairProjectsSharedVineyardReporterToRankedHosts) {
    Prepare(CacheManager::QueryType::QT_PREFIX_MATCH, createLocationSpecInfos());
    const std::string shared_reporter = "10.0.9.4:8080";
    const std::string rank0 = shared_reporter + "@0";
    const std::string rank1 = shared_reporter + "@1";
    InitializeEventReporter(instance_id_, rank0, proto::meta::ST_EVENT_REPORT_L1P5);
    InitializeEventReporter(instance_id_, rank1, proto::meta::ST_EVENT_REPORT_L1P5);
    InitializeEventReporter(instance_id_, shared_reporter, proto::meta::ST_EVENT_REPORT_L2);
    AddTair(101, "tp0");
    ON_CALL(*tair_, MightExist(_)).WillByDefault([](const std::vector<std::string_view> &uris) {
        return std::vector<bool>(uris.size(), true);
    });

    auto [ec, matches] = cache_manager_->GetHostCacheState(request_context_.get(),
                                                           instance_id_,
                                                           CacheManager::QueryType::QT_PREFIX_MATCH,
                                                           {101},
                                                           {"mem"},
                                                           5,
                                                           {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(4u, matches.size());
    std::set<std::string> hosts;
    for (const auto &match : matches) {
        hosts.insert(match.host_ip_port);
        EXPECT_EQ(0, match.local);
        EXPECT_EQ(1, match.global);
    }
    EXPECT_EQ((std::set<std::string>{worker_, peer_, rank0, rank1}), hosts);
    EXPECT_EQ(0u, hosts.count(shared_reporter));
}

TEST_F(HostCacheStateWithoutP2PTest, CrossNodeMambaCombinesN0WithBareTairSpecsOnlyWhenRequested) {
    using QueryType = CacheManager::QueryType;
    std::vector<LocationSpecInfo> specs;
    std::vector<LocationSpecGroup> groups;
    for (const std::string base : {"F0", "F1", "L2", "L3"}) {
        for (const auto *suffix : {"", "_N0", "_N1"}) {
            const std::string name = base + suffix;
            specs.emplace_back(name, 512);
            groups.emplace_back(name, std::vector<std::string>{name});
        }
    }
    Prepare(QueryType::QT_PREFIX_MATCH_WITH_MAMBA, specs, groups);
    Report(101, {"F0_N0", "F1_N0", "L2_N0", "L3_N0"});
    Report(101, {"F0_N1", "F1_N1", "L2_N1", "L3_N1"}, true);
    Report(102, {"F0_N0", "L2"});
    AddTair(102, "F1");
    Report(103, {"F0_N0", "F1_N0", "L2_N0"});
    AddTair(103, "L3");
    Report(104, {"F0_N0", "L2_N0", "L3_N0"});
    AddTair(104, "F1_N1");
    ON_CALL(*tair_, MightExist(_)).WillByDefault([](const std::vector<std::string_view> &uris) {
        return std::vector<bool>(uris.size(), true);
    });
    for (size_t top_k : {0, 2}) {
        const auto query = [&](QueryType type) {
            return cache_manager_->GetHostCacheState(request_context_.get(),
                                                     instance_id_,
                                                     type,
                                                     {101, 102, 103, 104},
                                                     {"mem"},
                                                     top_k,
                                                     {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL});
        };
        auto [ec, matches] = query(QueryType::QT_PREFIX_MATCH_WITH_MAMBA_CROSS_NODE_TP);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(1u, matches.size());
        EXPECT_EQ(worker_, matches[0].host_ip_port);
        EXPECT_EQ(1, matches[0].local);
        EXPECT_EQ(top_k == 0 ? 1 : 3, matches[0].global);
        for (auto type : {QueryType::QT_UNSPECIFIED, QueryType::QT_PREFIX_MATCH_WITH_MAMBA}) {
            auto [legacy_ec, legacy_matches] = query(type);
            EXPECT_EQ(EC_OK, legacy_ec);
            EXPECT_TRUE(legacy_matches.empty());
        }
    }
}

TEST_F(HostCacheStateWithoutP2PTest, CrossNodeMambaPureTairSkipsKnownSecondaryReporters) {
    using QueryType = CacheManager::QueryType;
    Prepare(QueryType::QT_PREFIX_MATCH_WITH_MAMBA_CROSS_NODE_TP,
            {LocationSpecInfo("F0", 512), LocationSpecInfo("L1", 512), LocationSpecInfo("F0_N1", 512)},
            {LocationSpecGroup("F0", {"F0"}), LocationSpecGroup("L1", {"L1"}), LocationSpecGroup("F0_N1", {"F0_N1"})});
    for (int64_t key : {101, 102}) {
        AddTairLocation(key, tair_name_, {"F0", "L1"});
    }
    Report(102, {"F0_N1"}, true);
    ON_CALL(*tair_, MightExist(_)).WillByDefault([](const std::vector<std::string_view> &uris) {
        return std::vector<bool>(uris.size(), true);
    });
    for (const KeyVector &keys : {KeyVector{101, 102}, KeyVector{102, 101}}) {
        auto [ec, matches] = cache_manager_->GetHostCacheState(request_context_.get(),
                                                               instance_id_,
                                                               QueryType::QT_UNSPECIFIED,
                                                               keys,
                                                               {"mem"},
                                                               2,
                                                               {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL});
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(1u, matches.size());
        EXPECT_EQ(worker_, matches[0].host_ip_port);
        EXPECT_EQ(0, matches[0].local);
        EXPECT_EQ(2, matches[0].global);
    }
}

TEST_F(HostCacheStateWithoutP2PTest, MambaPureTairUsesReporterHosts) {
    Prepare(CacheManager::QueryType::QT_PREFIX_MATCH_WITH_MAMBA,
            {LocationSpecInfo("full", 512), LocationSpecInfo("linear", 512)},
            {LocationSpecGroup("F0", {"full"}), LocationSpecGroup("L0", {"linear"})});
    for (int64_t key : {101, 102}) {
        AddTair(key, "full");
        AddTair(key, "linear");
    }
    ON_CALL(*tair_, MightExist(_)).WillByDefault([](const std::vector<std::string_view> &uris) {
        return std::vector<bool>(uris.size(), true);
    });

    auto [ec, matches] = cache_manager_->GetHostCacheState(request_context_.get(),
                                                           instance_id_,
                                                           CacheManager::QueryType::QT_PREFIX_MATCH_WITH_MAMBA,
                                                           {101, 102},
                                                           {"mem"},
                                                           2,
                                                           {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(2u, matches.size());
    EXPECT_EQ((std::set<std::string>{worker_, peer_}),
              (std::set<std::string>{matches[0].host_ip_port, matches[1].host_ip_port}));
    for (const auto &match : matches) {
        EXPECT_EQ(0, match.local);
        EXPECT_EQ(2, match.global);
    }
}

TEST_F(HostCacheStateWithoutP2PTest, PrefixMatchUsesTairWithoutP2P) {
    Prepare(CacheManager::QueryType::QT_PREFIX_MATCH, createLocationSpecInfos());
    // 请求 101,102,103,104：本地有 101/103，Tair 补 102，只有远端 V6D 有 104。
    // P2P 关闭：local=1，total=3；补缺后能接上本地 103，但不能继续到 104。
    Report(101, {"tp0"});
    Report(103, {"tp0"});
    AddTair(102, "tp0");
    Report(104, {"tp0"}, true);
    Verify(CacheManager::QueryType::QT_PREFIX_MATCH);
}

TEST_F(HostCacheStateWithoutP2PTest, MambaPrefixMatchUsesTairWithoutP2P) {
    Prepare(CacheManager::QueryType::QT_PREFIX_MATCH_WITH_MAMBA,
            {LocationSpecInfo("full", 512), LocationSpecInfo("linear0", 512), LocationSpecInfo("linear1", 512)},
            {LocationSpecGroup("F0", {"full"}),
             LocationSpecGroup("L0", {"linear0"}),
             LocationSpecGroup("L1", {"linear1"})});
    // 一个 Full、两个 Linear：101 本地齐全；102 缺 Full；103/104 缺第二个 Linear。
    // Tair 补 102 的 Full 和 103 的 Linear；104 的 Linear 只有远端 V6D 有。
    // P2P 关闭：Full 前缀到 104，但最后可恢复的完整 state 在 103，local=1、total=3。
    Report(101, {"full", "linear0", "linear1"});
    Report(102, {"linear0", "linear1"});
    Report(103, {"full", "linear0"});
    Report(104, {"full", "linear0"});
    AddTair(102, "full");
    AddTair(103, "linear1");
    Report(104, {"linear1"}, true);
    Verify(CacheManager::QueryType::QT_PREFIX_MATCH_WITH_MAMBA);
}

TEST_F(HostCacheStateWithoutP2PTest, MambaIgnoresWindowGroupForLocalTairAndPeerMatches) {
    // No sliding_window_tokens: Mamba only evaluates the registered F/L groups.
    Prepare(CacheManager::QueryType::QT_PREFIX_MATCH_WITH_MAMBA,
            {LocationSpecInfo("L0", 512),
             LocationSpecInfo("L1", 512),
             LocationSpecInfo("L2", 512),
             LocationSpecInfo("F3", 512),
             LocationSpecInfo("W4", 512)},
            {LocationSpecGroup("L0", {"L0"}),
             LocationSpecGroup("L1", {"L1"}),
             LocationSpecGroup("L2", {"L2"}),
             LocationSpecGroup("F3", {"F3"}),
             LocationSpecGroup("W4", {"W4"})});
    // Local F has a gap at 102; L2 is missing at 103/104. W is sparse
    // and must neither limit a complete F/L match nor fill an F/L gap.
    Report(101, {"F3", "L0", "L1", "L2"});
    Report(102, {"L0", "L1", "L2", "W4"});
    Report(103, {"F3", "L0", "L1"});
    Report(104, {"F3", "L0", "L1", "W4"});
    AddTair(102, "F3");
    AddTair(103, "L2");
    Report(104, {"L2"}, true);

    // local=1; readable Tair extends global to 3; Tair + P2P extends it to 4.
    Verify(CacheManager::QueryType::QT_PREFIX_MATCH_WITH_MAMBA);
    Verify(CacheManager::QueryType::QT_UNSPECIFIED);
}

TEST_F(HostCacheStateWithoutP2PTest, SwaIgnoresAuxiliaryGroupsForLocalTairAndPeerMatches) {
    Prepare(CacheManager::QueryType::QT_PREFIX_MATCH_WITH_SWA,
            {LocationSpecInfo("full", 512),
             LocationSpecInfo("swa", 512),
             LocationSpecInfo("draft", 512),
             LocationSpecInfo("draft_swa", 512)},
            {LocationSpecGroup("Full", {"full"}),
             LocationSpecGroup("WindowSWA", {"swa"}),
             LocationSpecGroup("Draft", {"draft"}),
             LocationSpecGroup("DraftSWA", {"draft_swa"})},
            127);
    // Window is 2 blocks (ceil(127 / 64)). Local F has a gap at 102; local W has a gap at 104.
    // Auxiliary Draft/DraftSWA specs are sparse and must neither block a valid F/W match
    // nor substitute for missing F/W specs.
    Report(101, {"full", "swa"});
    Report(102, {"swa", "draft", "draft_swa"});
    Report(103, {"full", "swa"});
    Report(104, {"full", "draft", "draft_swa"});
    AddTair(102, "full");
    AddTair(103, "swa");
    Report(104, {"swa"}, true);

    // local=1; readable Tair fills 102 full so global reaches 3; Tair + P2P fills 104 swa so global reaches 4.
    Verify(CacheManager::QueryType::QT_PREFIX_MATCH_WITH_SWA);
    Verify(CacheManager::QueryType::QT_UNSPECIFIED);
}

TEST_F(HostCacheStateWithoutP2PTest, SwaAuxiliaryOnlyHostDoesNotCrowdOutTopKForTairCompletion) {
    Prepare(CacheManager::QueryType::QT_PREFIX_MATCH_WITH_SWA,
            {LocationSpecInfo("full", 512), LocationSpecInfo("swa", 512), LocationSpecInfo("draft", 512)},
            {LocationSpecGroup("Full", {"full"}),
             LocationSpecGroup("WindowSWA", {"swa"}),
             LocationSpecGroup("Draft", {"draft"})},
            127);
    const std::string host_a = "10.0.0.1:8080"; // Lexicographically precedes host_b.
    const std::string host_b = "10.0.0.2:8080";
    InitializeEventReporter(instance_id_, host_a, proto::meta::ST_EVENT_REPORT_L1P5);
    InitializeEventReporter(instance_id_, host_b, proto::meta::ST_EVENT_REPORT_L1P5);

    ReportFrom(host_a, proto::meta::ST_EVENT_REPORT_L1P5, 101, {"draft"});
    ReportFrom(host_b, proto::meta::ST_EVENT_REPORT_L1P5, 101, {"full"});
    AddTair(101, "swa");
    ON_CALL(*tair_, MightExist(_)).WillByDefault([](const std::vector<std::string_view> &uris) {
        return std::vector<bool>(uris.size(), true);
    });

    for (auto type : {CacheManager::QueryType::QT_PREFIX_MATCH_WITH_SWA, CacheManager::QueryType::QT_UNSPECIFIED}) {
        auto [ec, matches] = cache_manager_->GetHostCacheState(request_context_.get(),
                                                               instance_id_,
                                                               type,
                                                               {101},
                                                               {"mem"},
                                                               1,
                                                               {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL});
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(1u, matches.size());
        EXPECT_EQ(host_b, matches[0].host_ip_port);
        EXPECT_EQ(0, matches[0].local);
        EXPECT_EQ(1, matches[0].global);
    }

    // When only host_a reports Draft on key 102 and Tair holds both Full and Window,
    // host_a can still be chosen as a pure-Tair fallback candidate.
    ReportFrom(host_a, proto::meta::ST_EVENT_REPORT_L1P5, 102, {"draft"});
    AddTair(102, "full");
    AddTair(102, "swa");
    auto [ec, pure_tair_matches] = cache_manager_->GetHostCacheState(request_context_.get(),
                                                                     instance_id_,
                                                                     CacheManager::QueryType::QT_PREFIX_MATCH_WITH_SWA,
                                                                     {102},
                                                                     {"mem"},
                                                                     1,
                                                                     {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(1u, pure_tair_matches.size());
    EXPECT_EQ(0, pure_tair_matches[0].local);
    EXPECT_EQ(1, pure_tair_matches[0].global);
}

TEST_F(HostCacheStateWithoutP2PTest, SwaRequiresBothFullGroupsBeforeMatchingWindow) {
    Prepare(CacheManager::QueryType::QT_PREFIX_MATCH_WITH_SWA,
            {LocationSpecInfo("full0", 512), LocationSpecInfo("full1", 512), LocationSpecInfo("swa", 512)},
            {LocationSpecGroup("F0", {"full0"}), LocationSpecGroup("F1", {"full1"}), LocationSpecGroup("W0", {"swa"})},
            191);
    // Full0 stops at B7, Full1 at B6. W has a hole at B3 and a complete B4-B6 window.
    const std::vector<std::vector<std::string>> local_specs = {
        {"full0", "full1", "swa"}, // B1
        {"full0", "full1", "swa"}, // B2
        {"full0", "full1"},        // B3
        {"full0", "full1", "swa"}, // B4
        {"full0", "full1", "swa"}, // B5
        {"full0", "full1", "swa"}, // B6
        {"full0", "swa"},          // B7
        {"full1", "swa"},          // B8
    };
    const CacheManager::KeyVector keys = {101, 102, 103, 104, 105, 106, 107, 108};
    for (size_t i = 0; i < keys.size(); ++i) {
        Report(keys[i], local_specs[i]);
    }
    struct Case {
        const char *name;
        int64_t window_tokens;
        bool eagle;
        CacheManager::KeyVector keys;
        int64_t expected;
    };
    const std::vector<Case> cases = {
        {"short history", 191, false, {101, 102}, 2},
        {"two trailing W blocks are insufficient", 191, false, {101, 102, 103, 104, 105}, 2},
        {"complete window after W hole, bounded by both Full groups", 191, false, keys, 6},
        {"Eagle caps Full at B5 before checking W", 191, true, keys, 2},
        {"192 tokens also needs three blocks", 192, true, keys, 2},
        {"128 tokens needs only the B4-B5 window", 128, true, keys, 5},
        {"one block window", 1, true, keys, 5},
        {"large window requires all available history", std::numeric_limits<int64_t>::max(), false, keys, 2},
        {"Full0 is required even when Full1 and W exist", 191, false, {108}, 0},
        {"Full1 is required even when Full0 and W exist", 191, false, {107}, 0},
    };
    auto instance = registry_manager_->instance_infos_.at(instance_id_);
    for (const auto &test : cases) {
        SCOPED_TRACE(test.name);
        auto model = instance->model_deployment();
        model.set_sliding_window_tokens(test.window_tokens);
        model.set_use_eagle_pop(test.eagle);
        instance->set_model_deployment(model);
        for (auto type : {CacheManager::QueryType::QT_UNSPECIFIED, CacheManager::QueryType::QT_PREFIX_MATCH_WITH_SWA}) {
            auto [ec, matches] =
                cache_manager_->GetHostCacheState(request_context_.get(), instance_id_, type, test.keys);
            ASSERT_EQ(EC_OK, ec);
            if (test.expected == 0) {
                EXPECT_TRUE(matches.empty());
            } else {
                ASSERT_EQ(1u, matches.size());
                EXPECT_EQ(worker_, matches[0].host_ip_port);
                EXPECT_EQ(test.expected, matches[0].local);
                EXPECT_EQ(test.expected, matches[0].global);
            }
        }
    }
}

TEST_F(HostCacheStateWithoutP2PTest, SwaSelectsPeersPerFullGroupAndOnePeerForWindow) {
    Prepare(CacheManager::QueryType::QT_PREFIX_MATCH_WITH_SWA,
            {LocationSpecInfo("full0", 512), LocationSpecInfo("full1", 512), LocationSpecInfo("swa", 512)},
            {LocationSpecGroup("F0", {"full0"}), LocationSpecGroup("F1", {"full1"}), LocationSpecGroup("W0", {"swa"})},
            191);
    const CacheManager::KeyVector keys = {101, 102, 103, 104, 105, 106, 107, 108};
    const std::vector<std::vector<std::string>> local_specs = {
        {"full0", "full1", "swa"}, // B1
        {"full0", "full1", "swa"}, // B2
        {"full1", "swa"},          // B3: missing Full0
        {"full0"},                 // B4: missing Full1 and W
        {"full0", "full1", "swa"}, // B5
        {"full0", "full1"},        // B6: missing W
        {"full0", "full1"},        // B7: missing W
        {"full0", "full1", "swa"}, // B8
    };
    for (size_t i = 0; i < keys.size(); ++i) {
        Report(keys[i], local_specs[i]);
    }
    AddTair(103, "full0");
    AddTair(104, "full1");
    AddTair(104, "swa");
    AddTair(106, "swa");

    // Full0 must use peer A, Full1 must use peer B. Neither peer has both Full gaps.
    Report(103, {"full0"}, true);
    Report(104, {"swa"}, true);
    Report(107, {"swa"}, true);
    const std::string peer_b = "10.0.9.3:8080";
    InitializeEventReporter(instance_id_, peer_b, proto::meta::ST_EVENT_REPORT_L2);
    ReportFrom(peer_b, proto::meta::ST_EVENT_REPORT_L2, 104, {"full1"});
    ReportFrom(peer_b, proto::meta::ST_EVENT_REPORT_L2, 106, {"swa"});

    const auto tair = DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL;
    const auto p2p = DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2;
    const auto query = [&](size_t top_k, const std::vector<DataStorageType> &backends, int64_t expected_global) {
        SCOPED_TRACE(testing::PrintToString(backends));
        auto [ec, matches] = cache_manager_->GetHostCacheState(request_context_.get(),
                                                               instance_id_,
                                                               CacheManager::QueryType::QT_UNSPECIFIED,
                                                               keys,
                                                               {"mem"},
                                                               top_k,
                                                               backends);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(1u, matches.size()); // Peers have no B1 and are not candidate hosts.
        EXPECT_EQ(worker_, matches[0].host_ip_port);
        EXPECT_EQ(2, matches[0].local);
        EXPECT_EQ(expected_global, matches[0].global);
    };
    EXPECT_CALL(*tair_, MightExist(_)).Times(0);
    query(0, {tair, p2p}, 2);
    query(1, {}, 2);
    // Full reaches B8 using two peers. W COVERAGE selects A (B4/B7), not B (B6).
    // B3-B5 is complete; B6 remains missing. Combining both W peers would wrongly return 8.
    query(1, {p2p}, 5);
    ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(tair_.get()));

    for (bool readable : {true, false}) {
        SCOPED_TRACE(readable);
        EXPECT_CALL(*tair_, MightExist(_))
            .Times(testing::AtLeast(1))
            .WillRepeatedly([readable](const std::vector<std::string_view> &uris) {
                return std::vector<bool>(uris.size(), readable);
            });
        // Tair alone completes B4-B6. With P2P, A supplies B7 so B6-B8 is complete.
        query(1, {tair}, readable ? 6 : 2);
        query(1, {tair, p2p}, readable ? 8 : 5);
        query(1, {p2p, tair, p2p}, readable ? 8 : 5);
        ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(tair_.get()));
    }
}

TEST_F(HostCacheStateWithoutP2PTest, SwaRejectsInvalidWindowConfiguration) {
    Prepare(CacheManager::QueryType::QT_PREFIX_MATCH_WITH_SWA,
            {LocationSpecInfo("full0", 512), LocationSpecInfo("full1", 512), LocationSpecInfo("swa", 512)},
            {LocationSpecGroup("F0", {"full0"}), LocationSpecGroup("F1", {"full1"}), LocationSpecGroup("W0", {"swa"})},
            191);
    Report(101, {"full0", "full1", "swa"});
    auto instance = registry_manager_->instance_infos_.at(instance_id_);
    // Inject invalid persisted settings to exercise validation at the query boundary.
    for (const auto &[window_tokens, block_size] :
         std::vector<std::pair<int64_t, int32_t>>{{0, 64}, {-1, 64}, {191, 0}, {191, -1}}) {
        SCOPED_TRACE(window_tokens);
        SCOPED_TRACE(block_size);
        auto model = instance->model_deployment();
        model.set_sliding_window_tokens(window_tokens);
        instance->set_model_deployment(model);
        instance->set_block_size(block_size);
        for (auto type : {CacheManager::QueryType::QT_UNSPECIFIED, CacheManager::QueryType::QT_PREFIX_MATCH_WITH_SWA}) {
            auto [ec, matches] = cache_manager_->GetHostCacheState(request_context_.get(), instance_id_, type, {101});
            EXPECT_EQ(EC_BADARGS, ec);
            EXPECT_TRUE(matches.empty());
        }
        auto [ec, matches] = cache_manager_->GetHostCacheState(
            request_context_.get(), instance_id_, CacheManager::QueryType::QT_PREFIX_MATCH, {101});
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(1u, matches.size());
        EXPECT_EQ(1, matches[0].local);
    }
}

TEST_F(HostCacheStateWithoutP2PTest, ZeroLocalMambaUsesTairAndP2P) {
    Prepare(CacheManager::QueryType::QT_PREFIX_MATCH_WITH_MAMBA,
            {LocationSpecInfo("full", 512), LocationSpecInfo("linear", 512)},
            {LocationSpecGroup("F0", {"full"}), LocationSpecGroup("L0", {"linear"})});
    // 本地缺少所有 Linear state，local=0；Tair 补齐 Full 前缀并恢复到 103，
    // P2P 单独只能恢复到 101，与 Tair 联合后可恢复到 104。
    Report(101, {"full"});
    Report(103, {"full"});
    Report(104, {"full"});
    AddTair(102, "full");
    AddTair(103, "linear");
    Report(101, {"linear"}, true);
    Report(104, {"linear"}, true);

    const auto tair = DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL;
    const auto p2p = DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2;
    const auto query = [&](size_t count, const std::vector<DataStorageType> &backends, int64_t expected_global) {
        auto [ec, matches] = cache_manager_->GetHostCacheState(request_context_.get(),
                                                               instance_id_,
                                                               CacheManager::QueryType::QT_PREFIX_MATCH_WITH_MAMBA,
                                                               {101, 102, 103, 104},
                                                               {"mem"},
                                                               count,
                                                               backends);
        ASSERT_EQ(EC_OK, ec);
        if (expected_global == 0) {
            EXPECT_TRUE(matches.empty());
            return;
        }
        ASSERT_EQ(1u, matches.size());
        // 两个候选的 local 都为 0，K=1 按 host 顺序选中 worker。
        EXPECT_EQ(worker_, matches[0].host_ip_port);
        EXPECT_EQ(0, matches[0].local);
        EXPECT_EQ(expected_global, matches[0].global);
    };

    EXPECT_CALL(*tair_, MightExist(_)).Times(0);
    query(0, {tair, p2p}, 0);
    query(1, {}, 0);
    query(1, {p2p}, 1);
    ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(tair_.get()));

    EXPECT_CALL(*tair_, MightExist(_))
        .Times(testing::AtLeast(1))
        .WillRepeatedly([](const std::vector<std::string_view> &uris) { return std::vector<bool>(uris.size(), true); });
    query(1, {tair}, 3);
    query(1, {tair, p2p}, 4);
}

TEST_F(HostCacheStateWithoutP2PTest, P2POnlyPreservesLocalVineyardWithoutBaseStorage) {
    Prepare(CacheManager::QueryType::QT_PREFIX_MATCH, createLocationSpecInfos());
    InitializeEventReporter(instance_id_, worker_, proto::meta::ST_EVENT_REPORT_L2);
    auto local_add = MakeAddRequest(worker_, 101, "local_vineyard");
    local_add.set_instance_id(instance_id_);
    proto::meta::ReportEventResponse response;
    ASSERT_EQ(EC_OK, cache_manager_->ReportEvent(request_context_.get(), &local_add, &response));
    Report(102, {"tp0"}, true);
    AddTair(103, "tp0");
    registry_manager_->instance_group_configs_["default"]->set_storage_candidates({tair_name_});
    ON_CALL(*tair_, Available()).WillByDefault(testing::Return(false));
    EXPECT_CALL(*tair_, MightExist(_)).Times(0);
    for (const auto &types :
         std::vector<std::vector<DataStorageType>>{{}, {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2}}) {
        auto [ec, matches] = cache_manager_->GetHostCacheState(request_context_.get(),
                                                               instance_id_,
                                                               CacheManager::QueryType::QT_PREFIX_MATCH,
                                                               {101, 102, 103},
                                                               {"mem"},
                                                               1,
                                                               types);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(1u, matches.size());
        EXPECT_EQ(worker_, matches[0].host_ip_port);
        EXPECT_EQ(1, matches[0].local);
        EXPECT_EQ(types.empty() ? 1 : 2, matches[0].global);
    }
}

TEST_F(HostCacheStateWithoutP2PTest, RejectsUnsupportedHostCacheBackends) {
    Prepare(CacheManager::QueryType::QT_PREFIX_MATCH, createLocationSpecInfos());
    for (auto type : {DataStorageType::DATA_STORAGE_TYPE_UNKNOWN,
                      DataStorageType::DATA_STORAGE_TYPE_NFS,
                      DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD,
                      DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5}) {
        for (size_t count : {size_t{0}, size_t{1}}) {
            auto [ec, matches] = cache_manager_->GetHostCacheState(request_context_.get(),
                                                                   instance_id_,
                                                                   CacheManager::QueryType::QT_PREFIX_MATCH,
                                                                   {101},
                                                                   {"mem"},
                                                                   count,
                                                                   {type});
            EXPECT_EQ(EC_BADARGS, ec);
            EXPECT_TRUE(matches.empty());
        }
    }
}

TEST_F(HostCacheStateWithoutP2PTest, UnavailableBaseStoragePreservesLocalAndP2P) {
    Prepare(CacheManager::QueryType::QT_PREFIX_MATCH, createLocationSpecInfos());
    registry_manager_->instance_group_configs_["default"]->set_storage_candidates({tair_name_});
    Report(101, {"tp0"});
    Report(103, {"tp0"});
    Report(102, {"tp0"}, true);
    AddTair(104, "tp0");
    ON_CALL(*tair_, MightExist(_)).WillByDefault([](const std::vector<std::string_view> &uris) {
        return std::vector<bool>(uris.size(), true);
    });
    const auto query = [&](size_t count, bool p2p, int64_t expected_global) {
        std::vector<DataStorageType> backend_types = {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL};
        if (p2p) {
            backend_types.push_back(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2);
        }
        auto [ec, matches] = cache_manager_->GetHostCacheState(request_context_.get(),
                                                               instance_id_,
                                                               CacheManager::QueryType::QT_PREFIX_MATCH,
                                                               {101, 102, 103, 104},
                                                               {"mem"},
                                                               count,
                                                               backend_types);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(1u, matches.size());
        EXPECT_EQ(worker_, matches[0].host_ip_port);
        EXPECT_EQ(1, matches[0].local);
        EXPECT_EQ(expected_global, matches[0].global);
    };
    ON_CALL(*tair_, Available()).WillByDefault(testing::Return(false));
    query(0, false, 1);
    query(1, false, 1);
    query(1, true, 3);
    // Ordinary data-access callers must retain their existing failure behavior.
    EXPECT_EQ(nullptr, cache_manager_->genSelectLocationPolicy(request_context_.get(), instance_id_));
    ON_CALL(*tair_, Available()).WillByDefault(testing::Return(true));
    query(1, true, 4);
}

TEST_F(HostCacheStateWithoutP2PTest, UnavailableBaseStoragePreservesMambaLocalAndP2P) {
    Prepare(CacheManager::QueryType::QT_PREFIX_MATCH_WITH_MAMBA,
            {LocationSpecInfo("full", 512), LocationSpecInfo("linear", 512)},
            {LocationSpecGroup("F0", {"full"}), LocationSpecGroup("L0", {"linear"})});
    registry_manager_->instance_group_configs_["default"]->set_storage_candidates({tair_name_});
    Report(101, {"full", "linear"});
    Report(102, {"full"});
    Report(102, {"linear"}, true);
    AddTair(103, "full");
    AddTair(103, "linear");
    ON_CALL(*tair_, MightExist(_)).WillByDefault([](const std::vector<std::string_view> &uris) {
        return std::vector<bool>(uris.size(), true);
    });
    const auto query = [&](bool p2p, int64_t expected_global) {
        std::vector<DataStorageType> backend_types = {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL};
        if (p2p) {
            backend_types.push_back(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2);
        }
        auto [ec, matches] = cache_manager_->GetHostCacheState(request_context_.get(),
                                                               instance_id_,
                                                               CacheManager::QueryType::QT_PREFIX_MATCH_WITH_MAMBA,
                                                               {101, 102, 103},
                                                               {"mem"},
                                                               1,
                                                               backend_types);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(1u, matches.size());
        EXPECT_EQ(worker_, matches[0].host_ip_port);
        EXPECT_EQ(1, matches[0].local);
        EXPECT_EQ(expected_global, matches[0].global);
    };
    ON_CALL(*tair_, Available()).WillByDefault(testing::Return(false));
    query(false, 1);
    query(true, 2);
    ON_CALL(*tair_, Available()).WillByDefault(testing::Return(true));
    query(true, 3);
}

TEST_F(CacheManagerTest, TestGetHostCacheStateP2P) {
    auto expected_reg = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    const std::string instance_id = "test_host_cache_state_single_p2p";
    ASSERT_EQ(expected_reg,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               instance_id,
                                               64,
                                               createLocationSpecInfos(),
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_PREFIX_MATCH));

    auto make_backend = [&](const std::string &name, DataStorageType type) {
        auto backend = std::make_shared<EventReportBackend>(cache_manager_->metrics_registry_);
        StorageConfig cfg;
        cfg.set_global_unique_name(name);
        cfg.set_type(type);
        cfg.set_storage_spec(std::make_shared<EventReportStorageSpec>());
        return std::make_pair(backend, backend->Open(cfg, "test_trace"));
    };
    auto subscriber_backend_result =
        make_backend("host_state_subscriber", DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5);
    auto vineyard_backend_result =
        make_backend("host_state_vineyard", DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2);
    ASSERT_EQ(EC_OK, subscriber_backend_result.second);
    ASSERT_EQ(EC_OK, vineyard_backend_result.second);

    auto dsm = registry_manager_->data_storage_manager_;
    dsm->storage_map_["host_state_subscriber"] = subscriber_backend_result.first;
    dsm->storage_map_["host_state_vineyard"] = vineyard_backend_result.first;
    registry_manager_->instance_group_configs_["default"]->set_event_report_storage_candidates(
        {"host_state_subscriber", "host_state_vineyard"});

    auto report_keys = [&](proto::meta::StorageType type, const std::string &host, const std::vector<int64_t> &keys) {
        InitializeEventReporter(instance_id, host, type);
        proto::meta::ReportEventRequest req;
        req.set_instance_id(instance_id);
        req.set_host_ip_port(host);
        req.set_storage_type(type);
        for (int64_t key : keys) {
            auto *event = req.add_events();
            event->set_event_type(proto::meta::EVENT_BLOCK_ADD);
            auto *block_add = event->mutable_block_add();
            block_add->set_block_key(std::to_string(key));
            block_add->set_medium("mem");
            auto *spec = block_add->add_specs();
            spec->set_name("tp0");
            spec->set_uri("event_report://" + host + "/mem");
        }
        proto::meta::ReportEventResponse resp;
        ASSERT_EQ(EC_OK, cache_manager_->ReportEvent(request_context_.get(), &req, &resp));
    };

    const std::string host_a = "10.0.2.1:8080";
    const std::string host_b = "10.0.2.2:8080";
    const std::string host_c = "10.0.2.3:8080";
    report_keys(proto::meta::ST_EVENT_REPORT_L1P5, host_a, {100, 300});
    report_keys(proto::meta::ST_EVENT_REPORT_L2, host_b, {100, 200, 400});
    report_keys(proto::meta::ST_EVENT_REPORT_L2, host_c, {100, 200, 300});

    auto [ec, hosts] = cache_manager_->GetHostCacheState(
        request_context_.get(),
        instance_id,
        CacheManager::QueryType::QT_PREFIX_MATCH,
        {100, 200, 300, 400, 500},
        {},
        5,
        {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(3u, hosts.size());

    // host A selects B for local-miss keys {200, 400}; host B selects C for {300};
    // host C selects B for {400}. All three stop at the uncached key 500.
    auto expect_match = [&](const std::string &host, int64_t local, int64_t global) {
        auto it =
            std::find_if(hosts.begin(), hosts.end(), [&](const auto &match) { return match.host_ip_port == host; });
        ASSERT_NE(hosts.end(), it);
        EXPECT_EQ(local, it->local);
        EXPECT_EQ(global, it->global);
    };
    expect_match(host_a, 1, 4);
    expect_match(host_b, 2, 4);
    expect_match(host_c, 3, 4);

    // Only the five hosts with the largest local prefix compute P2P. Hosts
    // after the cutoff are still returned in host order with local-only totals.
    const std::vector<int64_t> top5_keys = {1000, 1001, 1002, 1003, 1004, 1005, 1006};
    const std::vector<std::pair<std::string, size_t>> top5_hosts = {
        {"10.0.5.1:8080", 7},
        {"10.0.5.2:8080", 6},
        {"10.0.5.3:8080", 5},
        {"10.0.5.4:8080", 4},
        {"10.0.5.5:8080", 3},
        {"10.0.5.6:8080", 3},
        {"10.0.5.7:8080", 1},
    };
    for (size_t i = 0; i < top5_hosts.size(); ++i) {
        const auto &[host, prefix_len] = top5_hosts[i];
        report_keys(i == 0 ? proto::meta::ST_EVENT_REPORT_L2 : proto::meta::ST_EVENT_REPORT_L1P5,
                    host,
                    std::vector<int64_t>(top5_keys.begin(), top5_keys.begin() + prefix_len));
    }
    const std::string zero_local_host = "10.0.5.8:8080";
    report_keys(proto::meta::ST_EVENT_REPORT_L1P5, zero_local_host, {top5_keys[1]});

    auto [top5_ec, top5_matches] = cache_manager_->GetHostCacheState(
        request_context_.get(),
        instance_id,
        CacheManager::QueryType::QT_PREFIX_MATCH,
        top5_keys,
        {},
        5,
        {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2});
    ASSERT_EQ(EC_OK, top5_ec);
    ASSERT_EQ(top5_hosts.size(), top5_matches.size());
    const std::vector<std::pair<int64_t, int64_t>> expected_top5_matches = {
        {7, 7},
        {6, 7},
        {5, 7},
        {4, 7},
        {3, 7},
        {3, 3},
        {1, 1},
    };
    for (size_t i = 0; i < top5_hosts.size(); ++i) {
        EXPECT_EQ(top5_hosts[i].first, top5_matches[i].host_ip_port);
        EXPECT_EQ(std::get<0>(expected_top5_matches[i]), top5_matches[i].local);
        EXPECT_EQ(std::get<1>(expected_top5_matches[i]), top5_matches[i].global);
    }
    EXPECT_EQ(top5_matches.end(), std::find_if(top5_matches.begin(), top5_matches.end(), [&](const auto &match) {
                  return match.host_ip_port == zero_local_host;
              }));

    auto [top2_ec, top2_matches] = cache_manager_->GetHostCacheState(
        request_context_.get(),
        instance_id,
        CacheManager::QueryType::QT_PREFIX_MATCH,
        top5_keys,
        {},
        2,
        {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2});
    ASSERT_EQ(EC_OK, top2_ec);
    ASSERT_EQ(top5_hosts.size(), top2_matches.size());
    const std::vector<std::pair<int64_t, int64_t>> expected_top2_matches = {
        {7, 7},
        {6, 7},
        {5, 5},
        {4, 4},
        {3, 3},
        {3, 3},
        {1, 1},
    };
    for (size_t i = 0; i < top5_hosts.size(); ++i) {
        EXPECT_EQ(top5_hosts[i].first, top2_matches[i].host_ip_port);
        EXPECT_EQ(std::get<0>(expected_top2_matches[i]), top2_matches[i].local);
        EXPECT_EQ(std::get<1>(expected_top2_matches[i]), top2_matches[i].global);
    }

    auto [top0_ec, top0_matches] = cache_manager_->GetHostCacheState(
        request_context_.get(),
        instance_id,
        CacheManager::QueryType::QT_PREFIX_MATCH,
        top5_keys,
        {},
        0,
        {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2});
    ASSERT_EQ(EC_OK, top0_ec);
    ASSERT_EQ(top5_hosts.size(), top0_matches.size());
    for (size_t i = 0; i < top5_hosts.size(); ++i) {
        EXPECT_EQ(top5_hosts[i].first, top0_matches[i].host_ip_port);
        EXPECT_EQ(static_cast<int64_t>(top5_hosts[i].second), top0_matches[i].local);
        EXPECT_EQ(top0_matches[i].local, top0_matches[i].global);
    }

    auto [default_ec, default_matches] = cache_manager_->GetHostCacheState(
        request_context_.get(), instance_id, CacheManager::QueryType::QT_PREFIX_MATCH, top5_keys);
    ASSERT_EQ(EC_OK, default_ec);
    ASSERT_EQ(top0_matches.size(), default_matches.size());
    for (size_t i = 0; i < top0_matches.size(); ++i) {
        EXPECT_EQ(top0_matches[i].host_ip_port, default_matches[i].host_ip_port);
        EXPECT_EQ(top0_matches[i].local, default_matches[i].local);
        EXPECT_EQ(top0_matches[i].global, default_matches[i].global);
    }

    // Prefix match with Mamba: local and P2P specs jointly complete the blocks,
    // then the merged prefix is evaluated with the Mamba state and Eagle POP rules.
    const std::string mamba_instance_id = "test_host_cache_state_mamba_p2p";
    std::vector<LocationSpecInfo> mamba_location_spec_infos = {
        LocationSpecInfo("F0", 512),
        LocationSpecInfo("L0", 512),
        LocationSpecInfo("L1", 512),
    };
    std::vector<LocationSpecGroup> mamba_location_spec_groups = {
        LocationSpecGroup("F0", {"F0"}),
        LocationSpecGroup("L0", {"L0"}),
        LocationSpecGroup("L1", {"L1"}),
    };
    ASSERT_EQ(expected_reg,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               mamba_instance_id,
                                               64,
                                               mamba_location_spec_infos,
                                               createModelDeploymentWithEaglePop(),
                                               mamba_location_spec_groups,
                                               CacheManager::QueryType::QT_PREFIX_MATCH_WITH_MAMBA));

    const std::string mamba_host = "10.0.3.1:8080";
    const std::string mamba_p2p_host = "10.0.3.2:8080";
    InitializeEventReporter(mamba_instance_id, mamba_host, proto::meta::ST_EVENT_REPORT_L1P5);
    InitializeEventReporter(mamba_instance_id, mamba_p2p_host, proto::meta::ST_EVENT_REPORT_L2);

    auto report_mamba_specs = [&](proto::meta::StorageType type,
                                  const std::string &host,
                                  int64_t key,
                                  const std::vector<std::string> &spec_names) {
        proto::meta::ReportEventRequest req;
        req.set_instance_id(mamba_instance_id);
        req.set_host_ip_port(host);
        req.set_storage_type(type);
        auto *event = req.add_events();
        event->set_event_type(proto::meta::EVENT_BLOCK_ADD);
        auto *block_add = event->mutable_block_add();
        block_add->set_block_key(std::to_string(key));
        block_add->set_medium("mem");
        for (const auto &spec_name : spec_names) {
            auto *spec = block_add->add_specs();
            spec->set_name(spec_name);
            spec->set_uri("event_report://" + host + "/mem");
        }
        proto::meta::ReportEventResponse resp;
        ASSERT_EQ(EC_OK, cache_manager_->ReportEvent(request_context_.get(), &req, &resp));
    };

    report_mamba_specs(proto::meta::ST_EVENT_REPORT_L1P5, mamba_host, 100, {"F0", "L0", "L1"});
    report_mamba_specs(proto::meta::ST_EVENT_REPORT_L1P5, mamba_host, 200, {"F0"});
    report_mamba_specs(proto::meta::ST_EVENT_REPORT_L1P5, mamba_host, 300, {"F0", "L0", "L1"});
    report_mamba_specs(proto::meta::ST_EVENT_REPORT_L1P5, mamba_host, 400, {"F0", "L0"});
    report_mamba_specs(proto::meta::ST_EVENT_REPORT_L2, mamba_p2p_host, 200, {"L0", "L1"});
    report_mamba_specs(proto::meta::ST_EVENT_REPORT_L2, mamba_p2p_host, 400, {"L1"});
    report_mamba_specs(proto::meta::ST_EVENT_REPORT_L2, mamba_p2p_host, 500, {"F0", "L0", "L1"});

    auto [mamba_ec, mamba_hosts] = cache_manager_->GetHostCacheState(
        request_context_.get(),
        mamba_instance_id,
        CacheManager::QueryType::QT_PREFIX_MATCH_WITH_MAMBA,
        {100, 200, 300, 400, 500},
        {},
        5,
        {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2});
    ASSERT_EQ(EC_OK, mamba_ec);
    ASSERT_EQ(1u, mamba_hosts.size());
    EXPECT_EQ(mamba_host, mamba_hosts[0].host_ip_port);
    EXPECT_EQ(3, mamba_hosts[0].local);
    EXPECT_EQ(4, mamba_hosts[0].global);

    // Hybrid P2P uses coverage across missing spec positions. Peer A owns the
    // first two L1 positions, while peer B owns four later positions on
    // only three distinct block keys. Coverage must select B and fetch=3.
    const std::string coverage_instance_id = "test_host_cache_state_mamba_coverage";
    std::vector<LocationSpecInfo> coverage_spec_infos = {
        LocationSpecInfo("F0", 512),
        LocationSpecInfo("L1", 512),
        LocationSpecInfo("L2", 512),
        LocationSpecInfo("L3", 512),
    };
    std::vector<LocationSpecGroup> coverage_spec_groups = {
        LocationSpecGroup("F0", {"F0"}),
        LocationSpecGroup("L1", {"L1"}),
        LocationSpecGroup("L2", {"L2"}),
        LocationSpecGroup("L3", {"L3"}),
    };
    ASSERT_EQ(expected_reg,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               coverage_instance_id,
                                               64,
                                               coverage_spec_infos,
                                               createModelDeployment(),
                                               coverage_spec_groups,
                                               CacheManager::QueryType::QT_PREFIX_MATCH_WITH_MAMBA));

    const std::string coverage_host = "10.0.4.1:8080";
    const std::string prefix_peer = "10.0.4.2:8080";
    const std::string coverage_peer = "10.0.4.3:8080";
    InitializeEventReporter(coverage_instance_id, coverage_host, proto::meta::ST_EVENT_REPORT_L1P5);
    InitializeEventReporter(coverage_instance_id, prefix_peer, proto::meta::ST_EVENT_REPORT_L2);
    InitializeEventReporter(coverage_instance_id, coverage_peer, proto::meta::ST_EVENT_REPORT_L2);

    auto report_coverage_specs = [&](proto::meta::StorageType type,
                                     const std::string &host,
                                     int64_t key,
                                     const std::vector<std::string> &spec_names) {
        proto::meta::ReportEventRequest req;
        req.set_instance_id(coverage_instance_id);
        req.set_host_ip_port(host);
        req.set_storage_type(type);
        auto *event = req.add_events();
        event->set_event_type(proto::meta::EVENT_BLOCK_ADD);
        auto *block_add = event->mutable_block_add();
        block_add->set_block_key(std::to_string(key));
        block_add->set_medium("mem");
        for (const auto &spec_name : spec_names) {
            auto *spec = block_add->add_specs();
            spec->set_name(spec_name);
            spec->set_uri("event_report://" + host + "/mem");
        }
        proto::meta::ReportEventResponse resp;
        ASSERT_EQ(EC_OK, cache_manager_->ReportEvent(request_context_.get(), &req, &resp));
    };

    report_coverage_specs(proto::meta::ST_EVENT_REPORT_L1P5, coverage_host, 100, {"F0", "L1", "L2", "L3"});
    report_coverage_specs(proto::meta::ST_EVENT_REPORT_L1P5, coverage_host, 200, {"F0"});
    report_coverage_specs(proto::meta::ST_EVENT_REPORT_L1P5, coverage_host, 300, {"F0"});
    report_coverage_specs(proto::meta::ST_EVENT_REPORT_L1P5, coverage_host, 400, {"F0", "L1"});
    report_coverage_specs(proto::meta::ST_EVENT_REPORT_L2, prefix_peer, 200, {"L1"});
    report_coverage_specs(proto::meta::ST_EVENT_REPORT_L2, prefix_peer, 300, {"L1"});
    report_coverage_specs(proto::meta::ST_EVENT_REPORT_L2, coverage_peer, 200, {"L2"});
    report_coverage_specs(proto::meta::ST_EVENT_REPORT_L2, coverage_peer, 300, {"L2"});
    report_coverage_specs(proto::meta::ST_EVENT_REPORT_L2, coverage_peer, 400, {"L2", "L3"});

    auto [coverage_ec, coverage_hosts] = cache_manager_->GetHostCacheState(
        request_context_.get(),
        coverage_instance_id,
        CacheManager::QueryType::QT_PREFIX_MATCH_WITH_MAMBA,
        {100, 200, 300, 400},
        {},
        5,
        {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2});
    ASSERT_EQ(EC_OK, coverage_ec);
    ASSERT_EQ(1u, coverage_hosts.size());
    EXPECT_EQ(coverage_host, coverage_hosts[0].host_ip_port);
    EXPECT_EQ(1, coverage_hosts[0].local);
    EXPECT_EQ(4, coverage_hosts[0].global);

    const std::vector<int64_t> mamba_top5_keys = {2000, 2001, 2002, 2003, 2004, 2005, 2006};
    const std::vector<std::pair<std::string, size_t>> mamba_top5_hosts = {
        {"10.0.6.1:8080", 7},
        {"10.0.6.2:8080", 6},
        {"10.0.6.3:8080", 5},
        {"10.0.6.4:8080", 4},
        {"10.0.6.5:8080", 3},
        {"10.0.6.6:8080", 3},
        {"10.0.6.7:8080", 1},
    };
    const std::vector<std::string> all_coverage_specs = {"F0", "L1", "L2", "L3"};
    for (size_t i = 0; i < mamba_top5_hosts.size(); ++i) {
        const auto &[host, prefix_len] = mamba_top5_hosts[i];
        const auto storage_type = i == 0 ? proto::meta::ST_EVENT_REPORT_L2 : proto::meta::ST_EVENT_REPORT_L1P5;
        InitializeEventReporter(coverage_instance_id, host, storage_type);
        for (size_t key_index = 0; key_index < prefix_len; ++key_index) {
            report_coverage_specs(storage_type, host, mamba_top5_keys[key_index], all_coverage_specs);
        }
    }
    const std::string mamba_zero_local_host = "10.0.6.8:8080";
    InitializeEventReporter(coverage_instance_id, mamba_zero_local_host, proto::meta::ST_EVENT_REPORT_L1P5);
    report_coverage_specs(
        proto::meta::ST_EVENT_REPORT_L1P5, mamba_zero_local_host, mamba_top5_keys[1], all_coverage_specs);

    auto [mamba_top5_ec, mamba_top5_matches] = cache_manager_->GetHostCacheState(
        request_context_.get(),
        coverage_instance_id,
        CacheManager::QueryType::QT_PREFIX_MATCH_WITH_MAMBA,
        mamba_top5_keys,
        {},
        5,
        {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2});
    ASSERT_EQ(EC_OK, mamba_top5_ec);
    ASSERT_EQ(mamba_top5_hosts.size(), mamba_top5_matches.size());
    const std::vector<std::pair<int64_t, int64_t>> expected_mamba_top5_matches = {
        {7, 7},
        {6, 7},
        {5, 7},
        {4, 7},
        {3, 7},
        {3, 3},
        {1, 1},
    };
    for (size_t i = 0; i < mamba_top5_hosts.size(); ++i) {
        EXPECT_EQ(mamba_top5_hosts[i].first, mamba_top5_matches[i].host_ip_port);
        EXPECT_EQ(std::get<0>(expected_mamba_top5_matches[i]), mamba_top5_matches[i].local);
        EXPECT_EQ(std::get<1>(expected_mamba_top5_matches[i]), mamba_top5_matches[i].global);
    }
    EXPECT_EQ(mamba_top5_matches.end(),
              std::find_if(mamba_top5_matches.begin(), mamba_top5_matches.end(), [&](const auto &match) {
                  return match.host_ip_port == mamba_zero_local_host;
              }));

    auto [mamba_top2_ec, mamba_top2_matches] = cache_manager_->GetHostCacheState(
        request_context_.get(),
        coverage_instance_id,
        CacheManager::QueryType::QT_PREFIX_MATCH_WITH_MAMBA,
        mamba_top5_keys,
        {},
        2,
        {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2});
    ASSERT_EQ(EC_OK, mamba_top2_ec);
    ASSERT_EQ(mamba_top5_hosts.size(), mamba_top2_matches.size());
    for (size_t i = 0; i < mamba_top5_hosts.size(); ++i) {
        EXPECT_EQ(mamba_top5_hosts[i].first, mamba_top2_matches[i].host_ip_port);
        EXPECT_EQ(std::get<0>(expected_top2_matches[i]), mamba_top2_matches[i].local);
        EXPECT_EQ(std::get<1>(expected_top2_matches[i]), mamba_top2_matches[i].global);
    }

    auto [mamba_top0_ec, mamba_top0_matches] = cache_manager_->GetHostCacheState(
        request_context_.get(),
        coverage_instance_id,
        CacheManager::QueryType::QT_PREFIX_MATCH_WITH_MAMBA,
        mamba_top5_keys,
        {},
        0,
        {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2});
    ASSERT_EQ(EC_OK, mamba_top0_ec);
    ASSERT_EQ(mamba_top5_hosts.size(), mamba_top0_matches.size());
    for (size_t i = 0; i < mamba_top5_hosts.size(); ++i) {
        EXPECT_EQ(mamba_top5_hosts[i].first, mamba_top0_matches[i].host_ip_port);
        EXPECT_EQ(static_cast<int64_t>(mamba_top5_hosts[i].second), mamba_top0_matches[i].local);
        EXPECT_EQ(mamba_top0_matches[i].local, mamba_top0_matches[i].global);
    }

    dsm->storage_map_.erase("host_state_subscriber");
    dsm->storage_map_.erase("host_state_vineyard");
}

TEST_F(CacheManagerTest, TestGetHostCacheStateUnspecifiedWithoutRegisteredQueryType) {
    auto expected_reg = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    const std::string instance_id = "test_host_cache_state_no_query_type";
    ASSERT_EQ(expected_reg,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               instance_id,
                                               64,
                                               createLocationSpecInfos(),
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_UNSPECIFIED));

    CacheManager::KeyVector keys = {100};
    auto [ec, hosts] = cache_manager_->GetHostCacheState(
        request_context_.get(), instance_id, CacheManager::QueryType::QT_UNSPECIFIED, keys);
    EXPECT_EQ(EC_ERROR, ec);
    EXPECT_TRUE(hosts.empty());
}

TEST_F(CacheManagerTest, TestGetHostCacheStatePrefixMatchWithMamba) {
    auto expected_reg = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    const std::string instance_id = "test_host_cache_state_mamba";
    std::vector<LocationSpecInfo> location_spec_infos = {
        LocationSpecInfo("F0", 512),
        LocationSpecInfo("L0", 512),
        LocationSpecInfo("L1", 512),
    };
    std::vector<LocationSpecGroup> location_spec_groups = {
        LocationSpecGroup("F0", {"F0"}),
        LocationSpecGroup("L0", {"L0"}),
        LocationSpecGroup("L1", {"L1"}),
    };
    ASSERT_EQ(expected_reg,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               instance_id,
                                               64,
                                               location_spec_infos,
                                               createModelDeploymentWithEaglePop(),
                                               location_spec_groups,
                                               CacheManager::QueryType::QT_PREFIX_MATCH_WITH_MAMBA));

    auto metrics_registry = cache_manager_->metrics_registry_;
    auto event_backend = std::make_shared<EventReportBackend>(metrics_registry);
    {
        StorageConfig cfg;
        cfg.set_global_unique_name("event_backend_mamba");
        cfg.set_type(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5);
        cfg.set_storage_spec(std::make_shared<EventReportStorageSpec>());
        event_backend->Open(cfg, "test_trace");
    }
    auto dsm = registry_manager_->data_storage_manager_;
    dsm->storage_map_["event_backend_mamba"] = event_backend;
    registry_manager_->instance_group_configs_["default"]->set_event_report_storage_candidates({"event_backend_mamba"});

    auto report_specs = [&](const std::string &host, int64_t key, const std::vector<std::string> &spec_names) {
        proto::meta::ReportEventRequest req;
        req.set_instance_id(instance_id);
        req.set_host_ip_port(host);
        req.set_storage_type(proto::meta::ST_EVENT_REPORT_L1P5);

        auto *ev = req.add_events();
        ev->set_event_type(proto::meta::EVENT_BLOCK_ADD);
        auto *ba = ev->mutable_block_add();
        ba->set_block_key(std::to_string(key));
        ba->set_medium("mem");
        for (const auto &spec_name : spec_names) {
            auto *spec = ba->add_specs();
            spec->set_name(spec_name);
            spec->set_uri("event_report://" + host + "/mem");
        }

        proto::meta::ReportEventResponse resp;
        ASSERT_EQ(EC_OK, cache_manager_->ReportEvent(request_context_.get(), &req, &resp))
            << "host=" << host << " key=" << key << " response=" << resp.DebugString();
    };

    const std::string host_a = "10.0.1.1:8080";
    const std::string host_b = "10.0.1.2:8080";
    const std::string host_c = "10.0.1.3:8080";
    const std::string host_e = "10.0.1.5:8080";
    InitializeEventReporter(instance_id, host_a, proto::meta::ST_EVENT_REPORT_L1P5);
    InitializeEventReporter(instance_id, host_b, proto::meta::ST_EVENT_REPORT_L1P5);
    InitializeEventReporter(instance_id, host_c, proto::meta::ST_EVENT_REPORT_L1P5);
    InitializeEventReporter(instance_id, host_e, proto::meta::ST_EVENT_REPORT_L1P5);

    report_specs(host_a, 100, {"F0", "L0", "L1"});
    report_specs(host_a, 200, {"F0"});
    report_specs(host_a, 300, {"F0"});
    report_specs(host_a, 300, {"L0", "L1"});
    report_specs(host_a, 400, {"F0", "L0"});

    report_specs(host_b, 100, {"F0"});
    report_specs(host_b, 200, {"F0"});
    report_specs(host_b, 300, {"F0"});
    report_specs(host_b, 400, {"F0", "L0", "L1"});

    report_specs(host_c, 100, {"F0"});
    report_specs(host_c, 200, {"F0"});

    report_specs(host_e, 100, {"F0", "L0", "L1"});
    report_specs(host_e, 200, {"F0", "L0", "L1"});
    report_specs(host_e, 300, {"F0", "L0", "L1"});

    const std::string host_d = "10.0.1.4:8080";
    InitializeEventReporter(instance_id, host_d, proto::meta::ST_EVENT_REPORT_L1P5);
    report_specs(host_d, 200, {"F0", "L0", "L1"});
    report_specs(host_d, 300, {"F0", "L0", "L1"});

    auto find_prefix = [](const std::vector<CacheManager::HostCacheMatch> &hosts, const std::string &host) -> int64_t {
        for (const auto &h : hosts) {
            if (h.host_ip_port == host) {
                return h.local;
            }
        }
        return -1;
    };

    CacheManager::KeyVector keys = {100, 200, 300, 400, 500};
    auto [ec, hosts] = cache_manager_->GetHostCacheState(
        request_context_.get(), instance_id, CacheManager::QueryType::QT_PREFIX_MATCH_WITH_MAMBA, keys);
    ASSERT_EQ(EC_OK, ec);

    auto expect_mamba_matches = [&](const std::vector<CacheManager::HostCacheMatch> &matches) {
        EXPECT_EQ(3, find_prefix(matches, host_a));
        EXPECT_EQ(-1, find_prefix(matches, host_b));
        EXPECT_EQ(-1, find_prefix(matches, host_c));
        EXPECT_EQ(-1, find_prefix(matches, host_d));
        EXPECT_EQ(2, find_prefix(matches, host_e));
    };
    expect_mamba_matches(hosts);

    // An explicit request query type takes precedence over the registered default.
    auto [explicit_ec, explicit_hosts] = cache_manager_->GetHostCacheState(
        request_context_.get(), instance_id, CacheManager::QueryType::QT_PREFIX_MATCH, keys);
    ASSERT_EQ(EC_OK, explicit_ec);
    EXPECT_EQ(3, find_prefix(explicit_hosts, host_a));
    EXPECT_EQ(3, find_prefix(explicit_hosts, host_b));
    EXPECT_EQ(1, find_prefix(explicit_hosts, host_c));
    EXPECT_EQ(-1, find_prefix(explicit_hosts, host_d));
    EXPECT_EQ(2, find_prefix(explicit_hosts, host_e));

    auto [fallback_ec, fallback_hosts] = cache_manager_->GetHostCacheState(
        request_context_.get(), instance_id, CacheManager::QueryType::QT_UNSPECIFIED, keys);
    ASSERT_EQ(EC_OK, fallback_ec);
    expect_mamba_matches(fallback_hosts);

    {
        CacheManager::KeyVector break_keys = {100, 500, 400};
        auto [break_ec, break_hosts] = cache_manager_->GetHostCacheState(
            request_context_.get(), instance_id, CacheManager::QueryType::QT_PREFIX_MATCH_WITH_MAMBA, break_keys);
        ASSERT_EQ(EC_OK, break_ec);
        EXPECT_EQ(-1, find_prefix(break_hosts, host_a));
        EXPECT_EQ(-1, find_prefix(break_hosts, host_b));
        EXPECT_EQ(-1, find_prefix(break_hosts, host_c));
        EXPECT_EQ(-1, find_prefix(break_hosts, host_d));
        EXPECT_EQ(-1, find_prefix(break_hosts, host_e));
    }

    {
        CacheManager::KeyVector keys_without_host_d_first = {100, 200, 300};
        auto [absent_ec, absent_hosts] =
            cache_manager_->GetHostCacheState(request_context_.get(),
                                              instance_id,
                                              CacheManager::QueryType::QT_PREFIX_MATCH_WITH_MAMBA,
                                              keys_without_host_d_first);
        ASSERT_EQ(EC_OK, absent_ec);
        EXPECT_EQ(1, find_prefix(absent_hosts, host_a));
        EXPECT_EQ(-1, find_prefix(absent_hosts, host_b));
        EXPECT_EQ(-1, find_prefix(absent_hosts, host_c));
        EXPECT_EQ(-1, find_prefix(absent_hosts, host_d));
        EXPECT_EQ(2, find_prefix(absent_hosts, host_e));
    }

    {
        CacheManager::KeyVector large_keys;
        large_keys.reserve(384);
        for (std::size_t i = 0; i < 128; ++i) {
            large_keys.insert(large_keys.end(), {100, 200, 300});
        }
        auto [large_ec, large_hosts] = cache_manager_->GetHostCacheState(
            request_context_.get(), instance_id, CacheManager::QueryType::QT_PREFIX_MATCH_WITH_MAMBA, large_keys);
        ASSERT_EQ(EC_OK, large_ec);
        EXPECT_EQ(382, find_prefix(large_hosts, host_a));
        EXPECT_EQ(-1, find_prefix(large_hosts, host_b));
        EXPECT_EQ(-1, find_prefix(large_hosts, host_c));
        EXPECT_EQ(-1, find_prefix(large_hosts, host_d));
        EXPECT_EQ(383, find_prefix(large_hosts, host_e));
    }

    dsm->storage_map_.erase("event_backend_mamba");
}
// ===== 多层存储 Mark 消费（写路径）=====

// FilterWriteCache 统一入口：命中 mark 的 block 记录目标冷 storage（未命中为空）
TEST_F(CacheManagerTest, TestFilterWriteCacheTieredMarkPropagation) {
    EnableTieredMigrationStrategy();
    cache_manager_->RegisterInstance(request_context_.get(),
                                     "default",
                                     "placeholder_id",
                                     64,
                                     createLocationSpecInfos(),
                                     createModelDeployment(),
                                     std::vector<LocationSpecGroup>(),
                                     CacheManager::QueryType::QT_UNSPECIFIED);
    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("placeholder_id");
    ASSERT_TRUE(meta_searcher);

    // 持久化打标要求 block 先存在：给 block 1 建一个 location。
    {
        auto loc =
            std::make_shared<CacheLocation>(DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                            1,
                                            std::vector<LocationSpec>{LocationSpec("tp0", "dummy://hot/blk1?size=1")});
        std::vector<std::string> ids;
        ASSERT_EQ(EC_OK, BatchAddLocationForTest(meta_searcher, request_context_.get(), {1}, {loc}, ids));
    }
    cache_manager_->migration_manager()->MarkForTieredWrite("placeholder_id", {1}, "cold_01");

    CacheManager::KeyVector keys = {1, 2};
    CacheManager::KeyVector new_keys;
    std::vector<std::string_view> new_sgn;
    BlockMask block_mask;
    std::vector<std::string> new_targets;
    auto ec = cache_manager_->FilterWriteCache(request_context_.get(),
                                               "placeholder_id",
                                               meta_searcher.get(),
                                               keys,
                                               new_keys,
                                               {},
                                               new_sgn,
                                               block_mask,
                                               1,
                                               new_targets);
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(2u, new_keys.size());
    ASSERT_EQ(new_keys.size(), new_targets.size());
    for (size_t i = 0; i < new_keys.size(); ++i) {
        if (new_keys[i] == 1) {
            ASSERT_EQ("cold_01", new_targets[i]); // 命中 mark -> 目标冷 storage
        } else {
            ASSERT_EQ("", new_targets[i]); // 未命中 -> 空（走默认）
        }
    }
}

TEST_F(CacheManagerTest, TestFilterWriteCacheFallsBackToOrdinaryPolicyOnMarkReadError) {
    EnableTieredMigrationStrategy();
    cache_manager_->RegisterInstance(request_context_.get(),
                                     "default",
                                     "mark_read_error",
                                     64,
                                     createLocationSpecInfos(),
                                     createModelDeployment(),
                                     std::vector<LocationSpecGroup>(),
                                     CacheManager::QueryType::QT_UNSPECIFIED);
    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("mark_read_error");
    ASSERT_TRUE(meta_searcher);

    auto hot_loc = std::make_shared<CacheLocation>(
        DataStorageType::DATA_STORAGE_TYPE_DUMMY,
        1,
        std::vector<LocationSpec>{LocationSpec("tp0", "dummy://hot_01/mark_read_error?size=1")});
    std::vector<std::string> ids;
    ASSERT_EQ(EC_OK, BatchAddLocationForTest(meta_searcher, request_context_.get(), {1}, {hot_loc}, ids));
    ASSERT_EQ(1u, ids.size());
    std::vector<std::vector<MetaSearcher::LocationCASTask>> cas_tasks{
        {MetaSearcher::LocationCASTask{ids[0], CLS_WRITING, CLS_SERVING}}};
    std::vector<std::vector<ErrorCode>> cas_results;
    ASSERT_EQ(EC_OK, meta_searcher->BatchCASLocationStatus(request_context_.get(), {1}, cas_tasks, cas_results));

    Stub stub;
    stub.set(ADDR(MigrationManager, BatchGetTieredWriteTargets), mark_query_read_error_stub::ReadError_stub);
    CacheManager::KeyVector new_keys;
    std::vector<std::string_view> new_sgn;
    BlockMask block_mask;
    std::vector<std::string> new_targets;
    ASSERT_EQ(EC_OK,
              cache_manager_->FilterWriteCache(request_context_.get(),
                                               "mark_read_error",
                                               meta_searcher.get(),
                                               {1},
                                               new_keys,
                                               {},
                                               new_sgn,
                                               block_mask,
                                               1,
                                               new_targets));

    ASSERT_TRUE(new_keys.empty());
    ASSERT_TRUE(new_targets.empty());
}

TEST_F(CacheManagerTest, TestFilterWriteCacheInvalidTieredTargetUsesOrdinaryPolicy) {
    EnableTieredMigrationStrategy();
    cache_manager_->RegisterInstance(request_context_.get(),
                                     "default",
                                     "invalid_tiered_target",
                                     64,
                                     createLocationSpecInfos(),
                                     createModelDeployment(),
                                     std::vector<LocationSpecGroup>(),
                                     CacheManager::QueryType::QT_UNSPECIFIED);
    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("invalid_tiered_target");
    ASSERT_TRUE(meta_searcher);

    auto hot_loc = std::make_shared<CacheLocation>(
        DataStorageType::DATA_STORAGE_TYPE_DUMMY,
        1,
        std::vector<LocationSpec>{LocationSpec("tp0", "dummy://hot_01/invalid_target?size=1")});
    std::vector<std::string> ids;
    ASSERT_EQ(EC_OK, BatchAddLocationForTest(meta_searcher, request_context_.get(), {1}, {hot_loc}, ids));
    ASSERT_EQ(1u, ids.size());
    std::vector<std::vector<MetaSearcher::LocationCASTask>> cas_tasks{
        {MetaSearcher::LocationCASTask{ids[0], CLS_WRITING, CLS_SERVING}}};
    std::vector<std::vector<ErrorCode>> cas_results;
    ASSERT_EQ(EC_OK, meta_searcher->BatchCASLocationStatus(request_context_.get(), {1}, cas_tasks, cas_results));
    ASSERT_EQ(EC_OK, cache_manager_->migration_manager()->MarkForTieredWrite("invalid_tiered_target", {1}, "cold_01"));
    ASSERT_TRUE(cache_manager_->migration_manager()->IsMarkedForTieredWrite("invalid_tiered_target", 1));

    // Mark 创建后 target backend 被注销；hot 副本已满足普通策略，不应 fallback 再写一份 hot。
    ASSERT_EQ(EC_OK, registry_manager_->data_storage_manager()->UnRegisterStorage("cold_01"));
    CacheManager::KeyVector new_keys;
    std::vector<std::string_view> new_sgn;
    BlockMask block_mask;
    std::vector<std::string> new_targets;
    ASSERT_EQ(EC_OK,
              cache_manager_->FilterWriteCache(request_context_.get(),
                                               "invalid_tiered_target",
                                               meta_searcher.get(),
                                               {1},
                                               new_keys,
                                               {},
                                               new_sgn,
                                               block_mask,
                                               1,
                                               new_targets));

    ASSERT_TRUE(new_keys.empty());
    ASSERT_TRUE(new_targets.empty());
    ASSERT_FALSE(cache_manager_->migration_manager()->IsMarkedForTieredWrite("invalid_tiered_target", 1));
}

TEST_F(CacheManagerTest, TestFilterWriteCacheUnavailableTieredTargetUsesOrdinaryPolicyAndKeepsMark) {
    EnableTieredMigrationStrategy();
    cache_manager_->RegisterInstance(request_context_.get(),
                                     "default",
                                     "unavailable_tiered_target",
                                     64,
                                     createLocationSpecInfos(),
                                     createModelDeployment(),
                                     std::vector<LocationSpecGroup>(),
                                     CacheManager::QueryType::QT_UNSPECIFIED);
    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("unavailable_tiered_target");
    ASSERT_TRUE(meta_searcher);

    auto hot_loc = std::make_shared<CacheLocation>(
        DataStorageType::DATA_STORAGE_TYPE_DUMMY,
        1,
        std::vector<LocationSpec>{LocationSpec("tp0", "dummy://hot_01/unavailable_target?size=1")});
    std::vector<std::string> ids;
    ASSERT_EQ(EC_OK, BatchAddLocationForTest(meta_searcher, request_context_.get(), {1}, {hot_loc}, ids));
    std::vector<std::vector<MetaSearcher::LocationCASTask>> cas_tasks{
        {MetaSearcher::LocationCASTask{ids[0], CLS_WRITING, CLS_SERVING}}};
    std::vector<std::vector<ErrorCode>> cas_results;
    ASSERT_EQ(EC_OK, meta_searcher->BatchCASLocationStatus(request_context_.get(), {1}, cas_tasks, cas_results));
    ASSERT_EQ(EC_OK,
              cache_manager_->migration_manager()->MarkForTieredWrite("unavailable_tiered_target", {1}, "cold_01"));
    ASSERT_EQ(EC_OK, registry_manager_->DisableStorage(request_context_.get(), "cold_01"));

    CacheManager::KeyVector new_keys;
    std::vector<std::string_view> new_sgn;
    BlockMask block_mask;
    std::vector<std::string> new_targets;
    ASSERT_EQ(EC_OK,
              cache_manager_->FilterWriteCache(request_context_.get(),
                                               "unavailable_tiered_target",
                                               meta_searcher.get(),
                                               {1},
                                               new_keys,
                                               {},
                                               new_sgn,
                                               block_mask,
                                               1,
                                               new_targets));
    ASSERT_TRUE(new_keys.empty());
    ASSERT_TRUE(new_targets.empty());
    ASSERT_TRUE(cache_manager_->migration_manager()->IsMarkedForTieredWrite("unavailable_tiered_target", 1));
}

TEST_F(CacheManagerTest, TestMigrationTargetsRespectGroupQuota) {
    EnableTieredMigrationStrategy();
    cache_manager_->StartMigrationManager();
    cache_manager_->RegisterInstance(request_context_.get(),
                                     "default",
                                     "migration_target_quota",
                                     64,
                                     createLocationSpecInfos(),
                                     createModelDeployment(),
                                     std::vector<LocationSpecGroup>(),
                                     CacheManager::QueryType::QT_UNSPECIFIED);
    auto default_group = registry_manager_->instance_group_configs_["default"];
    ASSERT_NE(nullptr, default_group);
    default_group->set_quota(InstanceGroupQuota(0, {}));

    EXPECT_EQ(EC_NOSPC,
              cache_manager_->migration_manager()->MarkForTieredWrite("migration_target_quota", {1}, "cold_01"));
    EXPECT_FALSE(cache_manager_->migration_manager()->IsMarkedForTieredWrite("migration_target_quota", 1));

    MigrationManager::MigrationRequest request;
    request.instance_group_name = "default";
    request.instance_id = "migration_target_quota";
    request.block_key = 1;
    request.src_location_id = "source_location";
    request.src_storage_name = "hot_01";
    request.dst_storage_name = "cold_01";
    request.src_specs = {LocationSpec("tp0", "dummy://hot_01/source?size=1")};
    const auto results = cache_manager_->migration_manager()->BatchSubmit("target-quota", {request});
    ASSERT_EQ(1u, results.size());
    EXPECT_EQ(EC_NOSPC, results[0]);
    EXPECT_EQ(0u, cache_manager_->migration_manager()->GetStats().active_copy_tasks);
}

TEST_F(CacheManagerTest, TestFilterWriteCacheWithMinReplicaFallsBackOnMarkReadError) {
    EnableTieredMigrationStrategy();
    ASSERT_TRUE(RegisterDummyStorage("hot_02"));
    cache_manager_->RegisterInstance(request_context_.get(),
                                     "default",
                                     "min_replica_mark_read_error",
                                     64,
                                     createLocationSpecInfos(),
                                     createModelDeployment(),
                                     std::vector<LocationSpecGroup>(),
                                     CacheManager::QueryType::QT_UNSPECIFIED);
    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("min_replica_mark_read_error");
    ASSERT_TRUE(meta_searcher);

    auto make_hot_loc = [](const std::string &uri) {
        return std::make_shared<CacheLocation>(
            DataStorageType::DATA_STORAGE_TYPE_DUMMY, 1, std::vector<LocationSpec>{LocationSpec("tp0", uri)});
    };
    for (const auto &uri : {"dummy://hot_01/mark_read_error_a?size=1", "dummy://hot_02/mark_read_error_b?size=1"}) {
        std::vector<std::string> ids;
        ASSERT_EQ(EC_OK, BatchAddLocationForTest(meta_searcher, request_context_.get(), {1}, {make_hot_loc(uri)}, ids));
        ASSERT_EQ(1u, ids.size());
        std::vector<std::vector<MetaSearcher::LocationCASTask>> cas_tasks{
            {MetaSearcher::LocationCASTask{ids[0], CLS_WRITING, CLS_SERVING}}};
        std::vector<std::vector<ErrorCode>> cas_results;
        ASSERT_EQ(EC_OK, meta_searcher->BatchCASLocationStatus(request_context_.get(), {1}, cas_tasks, cas_results));
    }

    Stub stub;
    stub.set(ADDR(MigrationManager, BatchGetTieredWriteTargets), mark_query_read_error_stub::ReadError_stub);
    CacheManager::KeyVector new_keys;
    std::vector<std::string_view> new_sgn;
    BlockMask block_mask;
    std::vector<std::string> new_targets;
    ASSERT_EQ(EC_OK,
              cache_manager_->FilterWriteCache(request_context_.get(),
                                               "min_replica_mark_read_error",
                                               meta_searcher.get(),
                                               {1},
                                               new_keys,
                                               {},
                                               new_sgn,
                                               block_mask,
                                               2,
                                               new_targets));

    ASSERT_TRUE(new_keys.empty());
    ASSERT_TRUE(new_targets.empty());
}

TEST_F(CacheManagerTest, TestFilterWriteCacheWithMinReplicaInvalidTieredTargetUsesOrdinaryPolicy) {
    EnableTieredMigrationStrategy();
    ASSERT_TRUE(RegisterDummyStorage("hot_02"));
    cache_manager_->RegisterInstance(request_context_.get(),
                                     "default",
                                     "min_replica_invalid_target",
                                     64,
                                     createLocationSpecInfos(),
                                     createModelDeployment(),
                                     std::vector<LocationSpecGroup>(),
                                     CacheManager::QueryType::QT_UNSPECIFIED);
    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("min_replica_invalid_target");
    ASSERT_TRUE(meta_searcher);

    auto add_serving_location = [&](int64_t block_key, const std::string &uri) {
        auto loc = std::make_shared<CacheLocation>(
            DataStorageType::DATA_STORAGE_TYPE_DUMMY, 1, std::vector<LocationSpec>{LocationSpec("tp0", uri)});
        std::vector<std::string> ids;
        ASSERT_EQ(EC_OK, BatchAddLocationForTest(meta_searcher, request_context_.get(), {block_key}, {loc}, ids));
        ASSERT_EQ(1u, ids.size());
        std::vector<std::vector<MetaSearcher::LocationCASTask>> cas_tasks{
            {MetaSearcher::LocationCASTask{ids[0], CLS_WRITING, CLS_SERVING}}};
        std::vector<std::vector<ErrorCode>> cas_results;
        ASSERT_EQ(EC_OK,
                  meta_searcher->BatchCASLocationStatus(request_context_.get(), {block_key}, cas_tasks, cas_results));
    };
    // block 1 已有两个普通副本，block 2 只有一个；min_replica_count=2。
    add_serving_location(1, "dummy://hot_01/min_replica_invalid_1a?size=1");
    add_serving_location(1, "dummy://hot_02/min_replica_invalid_1b?size=1");
    add_serving_location(2, "dummy://hot_01/min_replica_invalid_2?size=1");
    ASSERT_EQ(EC_OK,
              cache_manager_->migration_manager()->MarkForTieredWrite("min_replica_invalid_target", {1, 2}, "cold_01"));

    ASSERT_EQ(EC_OK, registry_manager_->data_storage_manager()->UnRegisterStorage("cold_01"));
    CacheManager::KeyVector new_keys;
    std::vector<std::string_view> new_sgn;
    BlockMask block_mask;
    std::vector<std::string> new_targets;
    ASSERT_EQ(EC_OK,
              cache_manager_->FilterWriteCache(request_context_.get(),
                                               "min_replica_invalid_target",
                                               meta_searcher.get(),
                                               {1, 2},
                                               new_keys,
                                               {},
                                               new_sgn,
                                               block_mask,
                                               2,
                                               new_targets));

    // 失效 Mark 不再强制写：已满足的 block 1 跳过；未满足的 block 2 按普通策略走默认层。
    ASSERT_EQ((CacheManager::KeyVector{2}), new_keys);
    ASSERT_EQ(1u, new_targets.size());
    ASSERT_TRUE(new_targets[0].empty());
    ASSERT_FALSE(cache_manager_->migration_manager()->IsMarkedForTieredWrite("min_replica_invalid_target", 1));
    ASSERT_FALSE(cache_manager_->migration_manager()->IsMarkedForTieredWrite("min_replica_invalid_target", 2));
}

TEST_F(CacheManagerTest, TestFilterWriteCacheSkipsTieredMarkWhenMigrationDisabled) {
    cache_manager_->RegisterInstance(request_context_.get(),
                                     "default",
                                     "tiered_disabled",
                                     64,
                                     createLocationSpecInfos(),
                                     createModelDeployment(),
                                     std::vector<LocationSpecGroup>(),
                                     CacheManager::QueryType::QT_UNSPECIFIED);
    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("tiered_disabled");
    ASSERT_TRUE(meta_searcher);

    auto hot_loc =
        std::make_shared<CacheLocation>(DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                        1,
                                        std::vector<LocationSpec>{LocationSpec("tp0", "dummy://hot_01/blk1?size=1")});
    std::vector<std::string> ids;
    ASSERT_EQ(EC_OK, BatchAddLocationForTest(meta_searcher, request_context_.get(), {1}, {hot_loc}, ids));
    ASSERT_EQ(EC_OK, cache_manager_->migration_manager()->MarkForTieredWrite("tiered_disabled", {1}, "cold_01"));

    CacheManager::KeyVector new_keys;
    std::vector<std::string_view> new_sgn;
    BlockMask block_mask;
    std::vector<std::string> new_targets;
    auto ec = cache_manager_->FilterWriteCache(request_context_.get(),
                                               "tiered_disabled",
                                               meta_searcher.get(),
                                               {1},
                                               new_keys,
                                               {},
                                               new_sgn,
                                               block_mask,
                                               1,
                                               new_targets);
    ASSERT_EQ(EC_OK, ec);
    ASSERT_TRUE(new_keys.empty());
    ASSERT_TRUE(new_targets.empty());
}

TEST_F(CacheManagerTest, TestFilterWriteCacheTieredMarkSkipsExistingTarget) {
    EnableTieredMigrationStrategy();
    cache_manager_->RegisterInstance(request_context_.get(),
                                     "default",
                                     "placeholder_id",
                                     64,
                                     createLocationSpecInfos(),
                                     createModelDeployment(),
                                     std::vector<LocationSpecGroup>(),
                                     CacheManager::QueryType::QT_UNSPECIFIED);
    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("placeholder_id");
    ASSERT_TRUE(meta_searcher);

    auto writing_loc = std::make_shared<CacheLocation>(DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                                       4,
                                                       std::vector<LocationSpec>{
                                                           LocationSpec("tp0", "dummy://cold_01/blk1/tp0?size=1"),
                                                           LocationSpec("tp1", "dummy://cold_01/blk1/tp1?size=1"),
                                                           LocationSpec("tp2", "dummy://cold_01/blk1/tp2?size=1"),
                                                           LocationSpec("tp3", "dummy://cold_01/blk1/tp3?size=1"),
                                                       });
    auto serving_loc = std::make_shared<CacheLocation>(DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                                       4,
                                                       std::vector<LocationSpec>{
                                                           LocationSpec("tp0", "dummy://cold_01/blk2/tp0?size=1"),
                                                           LocationSpec("tp1", "dummy://cold_01/blk2/tp1?size=1"),
                                                           LocationSpec("tp2", "dummy://cold_01/blk2/tp2?size=1"),
                                                           LocationSpec("tp3", "dummy://cold_01/blk2/tp3?size=1"),
                                                       });
    std::vector<std::string> ids;
    ASSERT_EQ(EC_OK,
              BatchAddLocationForTest(meta_searcher, request_context_.get(), {1, 2}, {writing_loc, serving_loc}, ids));
    ASSERT_EQ(2u, ids.size());
    std::vector<std::vector<MetaSearcher::LocationCASTask>> cas_tasks{
        {MetaSearcher::LocationCASTask{ids[1], CLS_WRITING, CLS_SERVING}}};
    std::vector<std::vector<ErrorCode>> cas_results;
    ASSERT_EQ(EC_OK, meta_searcher->BatchCASLocationStatus(request_context_.get(), {2}, cas_tasks, cas_results));
    cache_manager_->migration_manager()->MarkForTieredWrite("placeholder_id", {1, 2}, "cold_01");

    CacheManager::KeyVector keys = {1, 2};
    CacheManager::KeyVector new_keys;
    std::vector<std::string_view> new_sgn;
    BlockMask block_mask;
    std::vector<std::string> new_targets;
    auto ec = cache_manager_->FilterWriteCache(request_context_.get(),
                                               "placeholder_id",
                                               meta_searcher.get(),
                                               keys,
                                               new_keys,
                                               {},
                                               new_sgn,
                                               block_mask,
                                               1,
                                               new_targets);
    ASSERT_EQ(EC_OK, ec);
    ASSERT_TRUE(new_keys.empty());
    ASSERT_TRUE(new_targets.empty());
}

// 冷层 target 有 CLS_SERVING location 但数据已丢（MightExist=false）时，marked write 不应因
// meta 仍 SERVING 就跳过；应视 target 未满足 → block 进待写集并路由回 cold_01。stale 判断复用普通路径
// 的 prune 结果(同一次 Exist)，不额外查后端。
TEST_F(CacheManagerTest, TestFilterWriteCacheTieredStaleTargetTriggersRewrite) {
    EnableTieredMigrationStrategy();
    cache_manager_->RegisterInstance(request_context_.get(),
                                     "default",
                                     "stale_tier_instance",
                                     64,
                                     createLocationSpecInfos(),
                                     createModelDeployment(),
                                     std::vector<LocationSpecGroup>(),
                                     CacheManager::QueryType::QT_UNSPECIFIED);
    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("stale_tier_instance");
    ASSERT_TRUE(meta_searcher);

    // block 1: 冷层 cold_01 上有一个覆盖全 spec 的 SERVING location。
    auto cold_loc = std::make_shared<CacheLocation>(DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                                    4,
                                                    std::vector<LocationSpec>{
                                                        LocationSpec("tp0", "dummy://cold_01/blk1/tp0?size=1"),
                                                        LocationSpec("tp1", "dummy://cold_01/blk1/tp1?size=1"),
                                                        LocationSpec("tp2", "dummy://cold_01/blk1/tp2?size=1"),
                                                        LocationSpec("tp3", "dummy://cold_01/blk1/tp3?size=1"),
                                                    });
    std::vector<std::string> ids;
    ASSERT_EQ(EC_OK, BatchAddLocationForTest(meta_searcher, request_context_.get(), {1}, {cold_loc}, ids));
    ASSERT_EQ(1u, ids.size());
    std::vector<std::vector<MetaSearcher::LocationCASTask>> cas_tasks{
        {MetaSearcher::LocationCASTask{ids[0], CLS_WRITING, CLS_SERVING}}};
    std::vector<std::vector<ErrorCode>> cas_results;
    ASSERT_EQ(EC_OK, meta_searcher->BatchCASLocationStatus(request_context_.get(), {1}, cas_tasks, cas_results));
    cache_manager_->migration_manager()->MarkForTieredWrite("stale_tier_instance", {1}, "cold_01");
    ASSERT_TRUE(cache_manager_->migration_manager()->IsMarkedForTieredWrite("stale_tier_instance", 1));

    // 让 cold_01 的数据 MightExist=false(模拟数据被驱逐/丢失)——此时 meta 仍 SERVING，但数据不在。
    auto dsm = registry_manager_->data_storage_manager_;
    auto original = dsm->storage_map_["cold_01"];
    dsm->storage_map_["cold_01"] = std::make_shared<MightExistInterceptor>(
        original, [](const std::vector<std::string_view> &uris) { return std::vector<bool>(uris.size(), false); });

    CacheManager::KeyVector keys = {1};
    CacheManager::KeyVector new_keys;
    std::vector<std::string_view> new_sgn;
    BlockMask block_mask;
    std::vector<std::string> new_targets;
    auto ec = cache_manager_->FilterWriteCache(request_context_.get(),
                                               "stale_tier_instance",
                                               meta_searcher.get(),
                                               keys,
                                               new_keys,
                                               {},
                                               new_sgn,
                                               block_mask,
                                               1,
                                               new_targets);
    dsm->storage_map_["cold_01"] = original;

    ASSERT_EQ(EC_OK, ec);
    // 关键:stale 冷层 target 被视为未满足 → block 1 需重写且路由回 cold_01(而非误判已满足跳过)。
    ASSERT_EQ(1u, new_keys.size());
    ASSERT_EQ(1, new_keys[0]);
    ASSERT_EQ(1u, new_targets.size());
    ASSERT_EQ("cold_01", new_targets[0]);
}

TEST_F(CacheManagerTest, TestFilterWriteCacheWithMinReplicaUsesTieredMarkTarget) {
    EnableTieredMigrationStrategy();
    cache_manager_->RegisterInstance(request_context_.get(),
                                     "default",
                                     "min_replica_tiered",
                                     64,
                                     createLocationSpecInfos(),
                                     createModelDeployment(),
                                     std::vector<LocationSpecGroup>(),
                                     CacheManager::QueryType::QT_UNSPECIFIED);
    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("min_replica_tiered");
    ASSERT_TRUE(meta_searcher);

    auto hot_loc =
        std::make_shared<CacheLocation>(DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                        1,
                                        std::vector<LocationSpec>{LocationSpec("tp0", "dummy://hot_01/blk1?size=1")});
    std::vector<std::string> ids;
    ASSERT_EQ(EC_OK, BatchAddLocationForTest(meta_searcher, request_context_.get(), {1}, {hot_loc}, ids));
    cache_manager_->migration_manager()->MarkForTieredWrite("min_replica_tiered", {1}, "cold_01");

    CacheManager::KeyVector new_keys;
    std::vector<std::string_view> new_sgn;
    BlockMask block_mask;
    std::vector<std::string> new_targets;
    auto ec = cache_manager_->FilterWriteCache(request_context_.get(),
                                               "min_replica_tiered",
                                               meta_searcher.get(),
                                               {1},
                                               new_keys,
                                               {},
                                               new_sgn,
                                               block_mask,
                                               2,
                                               new_targets);
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(1u, new_keys.size());
    ASSERT_EQ(1, new_keys[0]);
    ASSERT_EQ(1u, new_targets.size());
    ASSERT_EQ("cold_01", new_targets[0]);
}

TEST_F(CacheManagerTest, TestFilterWriteCacheWithMinReplicaHonorsTieredMarkWhenReplicaSatisfied) {
    EnableTieredMigrationStrategy();
    ASSERT_TRUE(RegisterDummyStorage("hot_02"));
    cache_manager_->RegisterInstance(request_context_.get(),
                                     "default",
                                     "min_replica_satisfied_tiered",
                                     64,
                                     createLocationSpecInfos(),
                                     createModelDeployment(),
                                     std::vector<LocationSpecGroup>(),
                                     CacheManager::QueryType::QT_UNSPECIFIED);
    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("min_replica_satisfied_tiered");
    ASSERT_TRUE(meta_searcher);

    auto make_hot_loc = [](const std::string &uri) {
        return std::make_shared<CacheLocation>(
            DataStorageType::DATA_STORAGE_TYPE_DUMMY, 1, std::vector<LocationSpec>{LocationSpec("tp0", uri)});
    };
    std::vector<std::string> ids;
    ASSERT_EQ(EC_OK,
              BatchAddLocationForTest(
                  meta_searcher, request_context_.get(), {1}, {make_hot_loc("dummy://hot_01/blk1_a?size=1")}, ids));
    ASSERT_EQ(1u, ids.size());
    std::vector<std::vector<MetaSearcher::LocationCASTask>> cas_tasks{
        {MetaSearcher::LocationCASTask{ids[0], CLS_WRITING, CLS_SERVING}}};
    std::vector<std::vector<ErrorCode>> cas_results;
    ASSERT_EQ(EC_OK, meta_searcher->BatchCASLocationStatus(request_context_.get(), {1}, cas_tasks, cas_results));

    ids.clear();
    ASSERT_EQ(EC_OK,
              BatchAddLocationForTest(
                  meta_searcher, request_context_.get(), {1}, {make_hot_loc("dummy://hot_02/blk1_b?size=1")}, ids));
    ASSERT_EQ(1u, ids.size());
    cas_tasks = {{MetaSearcher::LocationCASTask{ids[0], CLS_WRITING, CLS_SERVING}}};
    cas_results.clear();
    ASSERT_EQ(EC_OK, meta_searcher->BatchCASLocationStatus(request_context_.get(), {1}, cas_tasks, cas_results));

    cache_manager_->migration_manager()->MarkForTieredWrite("min_replica_satisfied_tiered", {1}, "cold_01");

    CacheManager::KeyVector new_keys;
    std::vector<std::string_view> new_sgn;
    BlockMask block_mask;
    std::vector<std::string> new_targets;
    auto ec = cache_manager_->FilterWriteCache(request_context_.get(),
                                               "min_replica_satisfied_tiered",
                                               meta_searcher.get(),
                                               {1},
                                               new_keys,
                                               {},
                                               new_sgn,
                                               block_mask,
                                               2,
                                               new_targets);
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(1u, new_keys.size());
    ASSERT_EQ(1, new_keys[0]);
    ASSERT_EQ(1u, new_targets.size());
    ASSERT_EQ("cold_01", new_targets[0]);
}

TEST_F(CacheManagerTest, TestFilterWriteCacheTieredMarkChecksSpecGroupOnTarget) {
    EnableTieredMigrationStrategy();
    std::vector<LocationSpecInfo> location_spec_infos = {
        LocationSpecInfo("tp0_F0", 512),
        LocationSpecInfo("tp1_F0", 512),
        LocationSpecInfo("tp0_L1", 512),
        LocationSpecInfo("tp1_L1", 512),
    };
    std::vector<LocationSpecGroup> location_spec_groups = {
        LocationSpecGroup("F0", {"tp0_F0", "tp1_F0"}),
        LocationSpecGroup("L1", {"tp0_L1", "tp1_L1"}),
    };
    auto expected = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    ASSERT_EQ(expected,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               "tiered_spec_group",
                                               64,
                                               location_spec_infos,
                                               createModelDeployment(),
                                               location_spec_groups,
                                               CacheManager::QueryType::QT_UNSPECIFIED));
    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("tiered_spec_group");
    ASSERT_TRUE(meta_searcher);

    auto cold_f0_loc = std::make_shared<CacheLocation>(DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                                       2,
                                                       std::vector<LocationSpec>{
                                                           LocationSpec("tp0_F0", "dummy://cold_01/blk1/tp0_F0?size=1"),
                                                           LocationSpec("tp1_F0", "dummy://cold_01/blk1/tp1_F0?size=1"),
                                                       });
    std::vector<std::string> ids;
    ASSERT_EQ(EC_OK, BatchAddLocationForTest(meta_searcher, request_context_.get(), {1}, {cold_f0_loc}, ids));
    ASSERT_EQ(1u, ids.size());
    cache_manager_->migration_manager()->MarkForTieredWrite("tiered_spec_group", {1}, "cold_01");

    {
        CacheManager::KeyVector new_keys;
        const std::vector<std::string> location_spec_group_names = {"F0"};
        std::vector<std::string_view> new_sgn;
        BlockMask block_mask;
        std::vector<std::string> new_targets;
        auto ec = cache_manager_->FilterWriteCache(request_context_.get(),
                                                   "tiered_spec_group",
                                                   meta_searcher.get(),
                                                   {1},
                                                   new_keys,
                                                   location_spec_group_names,
                                                   new_sgn,
                                                   block_mask,
                                                   1,
                                                   new_targets);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_TRUE(new_keys.empty());
        ASSERT_TRUE(new_targets.empty());
    }

    {
        CacheManager::KeyVector new_keys;
        const std::vector<std::string> location_spec_group_names = {"L1"};
        std::vector<std::string_view> new_sgn;
        BlockMask block_mask;
        std::vector<std::string> new_targets;
        auto ec = cache_manager_->FilterWriteCache(request_context_.get(),
                                                   "tiered_spec_group",
                                                   meta_searcher.get(),
                                                   {1},
                                                   new_keys,
                                                   location_spec_group_names,
                                                   new_sgn,
                                                   block_mask,
                                                   1,
                                                   new_targets);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(1u, new_keys.size());
        ASSERT_EQ(1, new_keys[0]);
        ASSERT_EQ(1u, new_sgn.size());
        ASSERT_EQ("L1", new_sgn[0]);
        ASSERT_EQ(1u, new_targets.size());
        ASSERT_EQ("cold_01", new_targets[0]);
    }
}

class MockBatchBackend : public MockDataStorageBackend {
public:
    using MockDataStorageBackend::MockDataStorageBackend;
    MOCK_METHOD(DataStorageBatchCreateResult,
                CreateBatch,
                (const std::vector<DataStorageCreateRequest> &, const std::string &, std::function<void()>),
                (override));
};

class BatchAllocationTest : public CacheManagerTest {
protected:
    const std::string storage_name_ = "batch_allocation";
    const std::string instance_id_ = "batch_instance";
    std::shared_ptr<MockDataStorageBackend> backend_;
    std::shared_ptr<testing::NiceMock<MockBatchBackend>> batch_backend_;
    std::shared_ptr<InstanceInfo> instance_info_;
    DataStorageType storage_type_ = DataStorageType::DATA_STORAGE_TYPE_NFS;

    void Prepare(const std::vector<LocationSpecInfo> &specs,
                 DataStorageType type = DataStorageType::DATA_STORAGE_TYPE_NFS,
                 const std::vector<LocationSpecGroup> &groups = {},
                 bool use_default_batch = false) {
        storage_type_ = type;
        instance_info_ = std::make_shared<InstanceInfo>(
            "quota", "default", instance_id_, 64, specs, createModelDeployment(), groups);
        if (use_default_batch) {
            batch_backend_.reset();
            backend_ = std::make_shared<testing::NiceMock<MockDataStorageBackend>>(metrics_registry_);
        } else {
            batch_backend_ = std::make_shared<testing::NiceMock<MockBatchBackend>>(metrics_registry_);
            backend_ = batch_backend_;
        }
        ON_CALL(*backend_, Available()).WillByDefault(Return(true));
        ON_CALL(*backend_, GetType()).WillByDefault(Return(type));
        backend_->config_.set_type(type);
        backend_->config_.set_global_unique_name(storage_name_);
        // Allocation policy and backend-specific configuration are opaque to CacheManager.
        registry_manager_->data_storage_manager_->storage_map_[storage_name_] = backend_;
    }

    std::string BlockKey(const LocationSpecInfo &spec, int64_t key) const {
        return instance_id_ + "/" + spec.name() + "/" + StringUtil::Uint64ToHex(key);
    }

    DataStorageUri Uri(const std::string &key, size_t size) const {
        return DataStorageUri("file://" + storage_name_ + "/" + key + "?size=" + std::to_string(size));
    }

    DataStorageCreateResult Succeed(const std::vector<std::string> &keys, size_t size) const {
        DataStorageCreateResult results;
        for (const auto &key : keys) {
            results.emplace_back(EC_OK, Uri(key, size));
        }
        return results;
    }

    DataStorageBatchCreateResult SucceedBatch(const std::vector<DataStorageCreateRequest> &requests) const {
        DataStorageBatchCreateResult batch_result;
        for (const auto &request : requests) {
            batch_result.push_back(Succeed(request.keys, request.size_per_key));
        }
        return batch_result;
    }

    ErrorCode Allocate(const CacheManager::KeyVector &keys,
                       const std::vector<std::string_view> &groups,
                       CacheLocationVector &locations,
                       RequestContext *context = nullptr) {
        return cache_manager_->GenWriteLocationOnStorage(context ? context : request_context_.get(),
                                                         instance_id_,
                                                         keys,
                                                         groups,
                                                         instance_info_,
                                                         registry_manager_->data_storage_manager_,
                                                         storage_name_,
                                                         storage_type_,
                                                         locations);
    }

    void CheckLocations(const CacheManager::KeyVector &keys,
                        const CacheLocationVector &locations,
                        const std::vector<std::vector<LocationSpecInfo>> &expected_specs) const {
        ASSERT_EQ(keys.size(), locations.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            ASSERT_NE(nullptr, locations[i]);
            EXPECT_EQ(storage_type_, locations[i]->type());
            const CacheLocation &location = *locations[i];
            ASSERT_EQ(expected_specs[i].size(), location.SpecCount());
            EXPECT_EQ(location.SpecCount(), location.spec_size());
            for (size_t j = 0; j < location.SpecCount(); ++j) {
                EXPECT_EQ(expected_specs[i][j].name(), location.SpecName(j));
                EXPECT_EQ(Uri(BlockKey(expected_specs[i][j], keys[i]), expected_specs[i][j].size()).ToUriString(),
                          location.SpecUriString(j));
            }
        }
    }

    void CheckRequests(const std::vector<DataStorageCreateRequest> &requests,
                       const std::vector<LocationSpecInfo> &specs,
                       const std::vector<CacheManager::KeyVector> &keys_by_spec) const {
        ASSERT_EQ(specs.size(), requests.size());
        for (size_t i = 0; i < specs.size(); ++i) {
            EXPECT_EQ(specs[i].size(), requests[i].size_per_key);
            std::vector<std::string> expected_keys;
            for (auto key : keys_by_spec[i]) {
                expected_keys.push_back(BlockKey(specs[i], key));
            }
            EXPECT_EQ(expected_keys, requests[i].keys);
        }
    }

    void ExpectRollback(const std::vector<std::string> &expected_deleted) {
        EXPECT_CALL(*backend_, Delete(_, "fake_trace_id", _))
            .WillOnce([expected_deleted](const std::vector<DataStorageUri> &uris, const auto &, auto) {
                std::vector<std::string> deleted;
                for (const auto &uri : uris) {
                    deleted.push_back(uri.ToUriString());
                }
                EXPECT_THAT(deleted, UnorderedElementsAreArray(expected_deleted));
                return std::vector<ErrorCode>(uris.size(), EC_OK);
            });
    }
};

// Single-part client contract. Keep admission, index accounting and publishing real.
class WriteAdmissionTest : public BatchAllocationTest {
protected:
    void SetUp() override {
        BatchAllocationTest::SetUp();
        UpdateIndexBackend("local", "local://?capacity=1&num_shard_bits=0&enable_index_watermarks=false");
        const std::vector<LocationSpecInfo> specs = {{"F", 4096}, {"L", 4096}};
        const std::vector<LocationSpecGroup> groups = {{"F", {"F"}}, {"L", {"L"}}, {"also_F", {"F"}}};
        const auto result = cache_manager_->RegisterInstance(request_context_.get(),
                                                             "default",
                                                             instance_id_,
                                                             1,
                                                             specs,
                                                             createModelDeployment(),
                                                             groups,
                                                             CacheManager::QueryType::QT_UNSPECIFIED);
        ASSERT_EQ(EC_OK, result.first);
        Prepare(specs, DataStorageType::DATA_STORAGE_TYPE_NFS, groups, /*use_default_batch=*/true);
        registry_manager_->instance_group_configs_.at("default")->set_storage_candidates({storage_name_});
        ON_CALL(*backend_, Create(_, _, _, _)).WillByDefault([this](const auto &keys, size_t size, const auto &, auto) {
            return Succeed(keys, size);
        });
        ON_CALL(*backend_, MightExist(_)).WillByDefault([](const auto &uris) {
            return std::vector<bool>(uris.size(), true);
        });
        ON_CALL(*backend_, Delete(_, _, _)).WillByDefault([](const auto &uris, const auto &, auto) {
            return std::vector<ErrorCode>(uris.size(), EC_OK);
        });
        indexer_ = cache_manager_->meta_indexer_manager_->GetMetaIndexer(instance_id_);
        ASSERT_NE(nullptr, indexer_);
        auto *local = dynamic_cast<MetaLocalBackend *>(indexer_->backend_manager_->persistent_backend_.get());
        ASSERT_NE(nullptr, local);
        ASSERT_EQ(0u, local->shard_mask_);
        cache_ = local->cache_;
        ASSERT_NE(nullptr, cache_);
        ASSERT_EQ(0u, cache_->GetUsage());
    }

    void ExpectSettledCounts(size_t count) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while ((indexer_->GetKeyCount() != count || indexer_->GetLocationCount() != count) &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        EXPECT_EQ(count, indexer_->GetKeyCount());
        EXPECT_EQ(count, indexer_->GetLocationCount());
    }

    std::pair<ErrorCode, StartWriteCacheInfo> Start(const KeyVector &keys,
                                                   const std::string &trace = "start",
                                                   const std::string &part = "F",
                                                   int replicas = 1) {
        RequestContext context(trace);
        const CacheManager::StorageReplicaRequirement requirement{
            DataStorageType::DATA_STORAGE_TYPE_UNKNOWN,
            replicas,
            {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2}};
        return cache_manager_->StartWriteCache(&context,
                                               instance_id_,
                                               keys,
                                               {},
                                               std::vector<std::string>(keys.size(), part),
                                               60,
                                               0,
                                               requirement,
                                               {},
                                               {},
                                               /*reserve_part_checksum=*/true);
    }

    ErrorCode Publish(const StartWriteCacheInfo &write) {
        const size_t count = write.locations().cache_locations_view().size();
        std::vector<std::string> checksums(count, std::string(64, 'a'));
        return cache_manager_->FinishWriteCache(
            request_context_.get(),
            instance_id_,
            write.write_session_id(),
            BlockMaskVector(count, true),
            CacheManager::FinishWriteCacheOptions::WithChecksumBatches({{"F", std::move(checksums)}}));
    }

    bool Readable(int64_t key) {
        auto [ec, locations] = cache_manager_->GetCacheLocation(request_context_.get(),
                                                                instance_id_,
                                                                CacheManager::QueryType::QT_PREFIX_MATCH,
                                                                {key},
                                                                {},
                                                                size_t{0},
                                                                0,
                                                                {});
        EXPECT_EQ(EC_OK, ec);
        const auto &views = locations.cache_locations_view();
        if (views.empty()) {
            return false;
        }
        EXPECT_EQ(1u, views.size());
        EXPECT_EQ("F", views.front().SpecName(0));
        EXPECT_EQ(std::string(64, 'a'), views.front().SpecChecksum(0));
        return true;
    }

    enum class WriteMode {
        Default,
        OneCopy,
        ExcludeEvents
    };

    std::pair<ErrorCode, StartWriteCacheInfo>
    StartWithoutChecksum(const KeyVector &keys, const std::string &trace, WriteMode mode) {
        RequestContext context(trace);
        std::optional<CacheManager::StorageReplicaRequirement> filter;
        if (mode == WriteMode::ExcludeEvents) {
            filter = CacheManager::StorageReplicaRequirement{DataStorageType::DATA_STORAGE_TYPE_UNKNOWN,
                                                             1,
                                                             {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
                                                              DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2}};
        }
        return cache_manager_->StartWriteCache(&context,
                                               instance_id_,
                                               keys,
                                               {},
                                               std::vector<std::string>(keys.size(), "F"),
                                               60,
                                               mode == WriteMode::OneCopy ? 1 : 0,
                                               filter);
    }

    void CheckConcurrentStarts(WriteMode first, WriteMode second);

    std::shared_ptr<MetaIndexer> indexer_;
    std::shared_ptr<Cache> cache_;
};

TEST_F(WriteAdmissionTest, SequentialStartSkipsWritingPartAndPublishMakesItReadable) {
    auto [ec, first] = Start({42});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(1u, first.locations().cache_locations_view().size());
    EXPECT_FALSE(Readable(42));
    auto [next_ec, next] = Start({42});
    ASSERT_EQ(EC_OK, next_ec);
    EXPECT_TRUE(IsIndexInMaskRange(next.block_mask(), 0));
    EXPECT_TRUE(next.locations().cache_locations_view().empty());
    EXPECT_EQ(EC_OK,
              cache_manager_->FinishWriteCache(
                  request_context_.get(), instance_id_, next.write_session_id(), BlockMaskOffset{0}));
    ASSERT_EQ(EC_OK, Publish(first));
    EXPECT_TRUE(Readable(42));
}

void WriteAdmissionTest::CheckConcurrentStarts(WriteMode first, WriteMode second) {
    // A has checked the replica count but has not registered its WRITING location yet.
    std::promise<void> entered;
    std::promise<void> release;
    auto resume = release.get_future();
    EXPECT_CALL(*backend_, Create(_, 4096, _, _))
        .Times(testing::Between(1, 2))
        .WillOnce([&](const auto &, size_t size, const auto &, auto) {
            entered.set_value();
            resume.wait_for(std::chrono::seconds(10));
            return DataStorageCreateResult{{EC_OK, Uri("writer_a", size)}};
        })
        .WillRepeatedly(Return(DataStorageCreateResult{{EC_OK, Uri("writer_b", 4096)}}));
    auto a_future = std::async(std::launch::async, [&] { return StartWithoutChecksum({42}, "writer_a", first); });
    const auto state = entered.get_future().wait_for(std::chrono::seconds(5));
    if (state != std::future_status::ready) {
        release.set_value();
        FAIL() << "First writer did not reach storage allocation";
    }
    auto b_future = std::async(std::launch::async, [&] { return StartWithoutChecksum({42}, "writer_b", second); });
    // A future implementation may serialize writers. Always release A before joining B.
    b_future.wait_for(std::chrono::seconds(2));
    release.set_value();
    auto [ec_a, a] = a_future.get();
    auto [ec_b, b] = b_future.get();
    ASSERT_EQ(EC_OK, ec_a);
    ASSERT_EQ(EC_OK, ec_b);
    const size_t count_a = a.locations().cache_locations_view().size();
    const size_t count_b = b.locations().cache_locations_view().size();
    EXPECT_EQ(1u, count_a + count_b) << "key=42 part=F, A=" << count_a << " B=" << count_b;
    EXPECT_EQ(count_a == 0, IsIndexInMaskRange(a.block_mask(), 0));
    EXPECT_EQ(count_b == 0, IsIndexInMaskRange(b.block_mask(), 0));
    auto [ec, rows] = cache_manager_->GetCacheMetaDetail(request_context_.get(), instance_id_, {42}, {}, size_t{0}, 1);
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(1u, rows.size());
    EXPECT_EQ(1u, rows.front().locations.size());
    for (const auto &location : rows.front().locations) {
        EXPECT_EQ(CLS_WRITING, location.status);
        ASSERT_EQ(1u, location.location_specs.size());
        EXPECT_EQ("F", location.location_specs.front().name());
    }
    for (const auto *write : {&a, &b}) {
        EXPECT_EQ(EC_OK,
                  cache_manager_->FinishWriteCache(
                      request_context_.get(), instance_id_, write->write_session_id(), BlockMaskOffset{0}));
    }
}

TEST_F(WriteAdmissionTest, ConcurrentStartsMustNotAllocateSamePartTwice) {
    CheckConcurrentStarts(WriteMode::ExcludeEvents, WriteMode::ExcludeEvents);
}

TEST_F(WriteAdmissionTest, DefaultWritersShareOnePart) {
    CheckConcurrentStarts(WriteMode::Default, WriteMode::Default);
}

TEST_F(WriteAdmissionTest, ExplicitOneCopyWritersShareOnePart) {
    CheckConcurrentStarts(WriteMode::OneCopy, WriteMode::OneCopy);
}

TEST_F(WriteAdmissionTest, DefaultAndFilteredWritersShareOnePart) {
    CheckConcurrentStarts(WriteMode::Default, WriteMode::ExcludeEvents);
}

TEST_F(WriteAdmissionTest, FilteredAndDefaultWritersShareOnePart) {
    CheckConcurrentStarts(WriteMode::ExcludeEvents, WriteMode::Default);
}

TEST_F(WriteAdmissionTest, StorageExclusionsDoNotImplyChecksums) {
    auto [ec, probe] = StartWithoutChecksum({40}, "probe", WriteMode::Default);
    ASSERT_EQ(EC_OK, ec);
    const auto usage = cache_->GetUsage();
    ASSERT_GT(usage, 0u);
    ASSERT_EQ(EC_OK,
              cache_manager_->FinishWriteCache(
                  request_context_.get(), instance_id_, probe.write_session_id(), BlockMaskOffset{1}));
    cache_->SetCapacityWithoutEviction(cache_->GetUsage() + 2 * usage);
    auto [start_ec, write] = StartWithoutChecksum({41, 42}, "legacy", WriteMode::ExcludeEvents);
    ASSERT_EQ(EC_OK, start_ec);
    ASSERT_EQ(2u, write.locations().cache_locations_view().size());
    EXPECT_EQ(EC_OK,
              cache_manager_->FinishWriteCache(
                  request_context_.get(), instance_id_, write.write_session_id(), BlockMaskOffset{2}));
    EXPECT_EQ(cache_->GetCapacity(), cache_->GetUsage());
}

TEST_F(WriteAdmissionTest, DefaultPartBatchReportsCapacityAfterFullRollback) {
    auto [ec, probe] = StartWithoutChecksum({40}, "probe", WriteMode::Default);
    ASSERT_EQ(EC_OK, ec);
    const auto usage = cache_->GetUsage();
    ASSERT_EQ(EC_OK,
              cache_manager_->FinishWriteCache(
                  request_context_.get(), instance_id_, probe.write_session_id(), BlockMaskOffset{1}));
    cache_->SetCapacityWithoutEviction(cache_->GetUsage() + usage);
    auto [start_ec, write] = StartWithoutChecksum({41, 42}, "full", WriteMode::Default);
    EXPECT_EQ(EC_NOSPC, start_ec);
    EXPECT_TRUE(write.locations().cache_locations_view().empty());
    ExpectSettledCounts(1);
}

TEST_F(WriteAdmissionTest, AllChecksumUpdatesRefusedReportCapacityAndAllowRetry) {
    auto [ec, write] = Start({41, 42});
    ASSERT_EQ(EC_OK, ec);
    cache_->SetCapacityWithoutEviction(cache_->GetUsage());
    const auto finish =
        cache_manager_->FinishWriteCache(request_context_.get(),
                                         instance_id_,
                                         write.write_session_id(),
                                         BlockMaskVector{true, true},
                                         CacheManager::FinishWriteCacheOptions::WithChecksumBatches(
                                             {{"F", {std::string(1024, 'a'), std::string(1024, 'b')}}}));
    EXPECT_EQ(EC_NOSPC, finish);
    ExpectSettledCounts(0);
    cache_->SetCapacityWithoutEviction(1 << 20);
    auto [retry_ec, retry] = Start({41, 42});
    ASSERT_EQ(EC_OK, retry_ec);
    ASSERT_EQ(2u, retry.locations().cache_locations_view().size());
    EXPECT_EQ(EC_OK, Publish(retry));
}

TEST_F(WriteAdmissionTest, AcceptedBatchMustHaveRoomToPublishAllSuccessfulParts) {
    // Calibrate from a real write. Keep the limit fixed throughout the two-key transaction.
    auto [probe_ec, probe] = Start({40});
    ASSERT_EQ(EC_OK, probe_ec);
    ASSERT_EQ(EC_OK, Publish(probe));
    ASSERT_TRUE(Readable(40));
    const auto serving = cache_->GetUsage();
    ASSERT_GT(serving, 0u);
    cache_->SetCapacityWithoutEviction(3 * serving - 1);

    auto [start_ec, write] = Start({41, 42});
    if (start_ec != EC_OK) {
        EXPECT_EQ(proto::meta::REACH_MAX_ENTITY_CAPACITY, ToPbError<proto::meta::ErrorCode>(start_ec));
        EXPECT_FALSE(Readable(41));
        EXPECT_FALSE(Readable(42));
        return;
    }
    ASSERT_EQ(2u, write.locations().cache_locations_view().size());
    const size_t free = cache_->GetCapacity() - cache_->GetUsage();
    const auto finish_ec = Publish(write);
    const size_t hits = static_cast<size_t>(Readable(41)) + static_cast<size_t>(Readable(42));
    EXPECT_EQ(EC_OK, finish_ec) << "all true, free before Finish=" << free << ", readable=" << hits << "/2"
                                << ", indexed=" << indexer_->GetKeyCount() << " (includes one control key)";
    EXPECT_EQ(2u, hits) << "Finish returned " << ToPbError<proto::meta::ErrorCode>(finish_ec);
}

TEST_F(WriteAdmissionTest, FinishMustNotLeaveAnUnownedWritingLocation) {
    auto [ec, write] = Start({42});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(1u, write.locations().cache_locations_view().size());
    // Independently force the update path to run without spare space.
    cache_->SetCapacityWithoutEviction(cache_->GetUsage());
    const auto finish_ec = Publish(write);
    if (finish_ec == EC_OK) {
        EXPECT_TRUE(Readable(42));
        return;
    }
    EXPECT_FALSE(Readable(42));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (indexer_->GetLocationCount() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    auto [meta_ec, rows] =
        cache_manager_->GetCacheMetaDetail(request_context_.get(), instance_id_, {42}, {}, size_t{0}, 1);
    ASSERT_EQ(EC_OK, meta_ec);
    ASSERT_EQ(1u, rows.size());
    ASSERT_EQ(1u, rows.front().locations.size());
    const auto &loc = rows.front().locations.front();
    if (loc.status == CLS_NOT_FOUND) {
        EXPECT_EQ(0u, indexer_->GetKeyCount());
        EXPECT_EQ(0u, indexer_->GetLocationCount());
        return;
    }
    const bool owned = cache_manager_->write_location_manager_->HasLocationId(loc.location_id);
    EXPECT_TRUE(loc.status == CLS_DELETING || (loc.status == CLS_WRITING && owned))
        << "status=" << loc.status << ", session owns location=" << owned << ", key_count=" << indexer_->GetKeyCount()
        << ", location_count=" << indexer_->GetLocationCount() << ", index_bytes=" << cache_->GetUsage();
}

TEST_F(WriteAdmissionTest, FullIndexMustReportCapacityToCaller) {
    cache_->SetCapacityWithoutEviction(1);
    auto [ec, write] = Start({42});
    ASSERT_NE(EC_OK, ec);
    EXPECT_TRUE(write.locations().cache_locations_view().empty());
    EXPECT_EQ(proto::meta::REACH_MAX_ENTITY_CAPACITY, ToPbError<proto::meta::ErrorCode>(ec))
        << "StartWriteCache returned " << ec;
    EXPECT_EQ(proto::meta::REACH_MAX_ENTITY_CAPACITY, ToPbError<proto::meta::ErrorCode>(EC_NOSPC));
    EXPECT_EQ(0u, indexer_->GetKeyCount());
    EXPECT_EQ(0u, indexer_->GetLocationCount());
}

TEST_F(WriteAdmissionTest, AliasesInOneBatchSkipOnlyTheRepeatedPart) {
    const CacheManager::StorageReplicaRequirement requirement{
        DataStorageType::DATA_STORAGE_TYPE_UNKNOWN,
        1,
        {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2}};
    auto [ec, write] = cache_manager_->StartWriteCache(
        request_context_.get(), instance_id_, {42, 42, 43}, {}, {"F", "also_F", "F"}, 60, 0, requirement);
    ASSERT_EQ(EC_OK, ec);
    EXPECT_FALSE(IsIndexInMaskRange(write.block_mask(), 0));
    EXPECT_TRUE(IsIndexInMaskRange(write.block_mask(), 1));
    EXPECT_FALSE(IsIndexInMaskRange(write.block_mask(), 2));
    ASSERT_EQ(2u, write.locations().cache_locations_view().size());
    ASSERT_EQ(EC_OK, Publish(write));
    EXPECT_TRUE(Readable(42));
    EXPECT_TRUE(Readable(43));
}

TEST_F(WriteAdmissionTest, ExactCapacityAcceptsBothPartsWithoutGrowthAtFinish) {
    auto [probe_ec, probe] = Start({40});
    ASSERT_EQ(EC_OK, probe_ec);
    ASSERT_EQ(EC_OK, Publish(probe));
    cache_->SetCapacityWithoutEviction(3 * cache_->GetUsage());
    auto [ec, write] = Start({41, 42});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(2u, write.locations().cache_locations_view().size());
    const size_t reserved = cache_->GetUsage();
    EXPECT_EQ(cache_->GetCapacity(), reserved);
    ASSERT_EQ(EC_OK, Publish(write));
    EXPECT_EQ(reserved, cache_->GetUsage());
    EXPECT_TRUE(Readable(41));
    EXPECT_TRUE(Readable(42));
}

TEST_F(WriteAdmissionTest, StorageFailureReleasesAdmissionForRetry) {
    EXPECT_CALL(*backend_, Create(_, 4096, _, _))
        .WillOnce(Return(DataStorageCreateResult{{EC_IO_ERROR, DataStorageUri{}}}))
        .WillOnce(Return(DataStorageCreateResult{{EC_OK, Uri("retry", 4096)}}));
    EXPECT_NE(EC_OK, Start({42}).first);
    auto [ec, retry] = Start({42});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(1u, retry.locations().cache_locations_view().size());
    ASSERT_EQ(EC_OK, Publish(retry));
    EXPECT_TRUE(Readable(42));
}

TEST_F(WriteAdmissionTest, DifferentPartAndExplicitReplicaAreStillAdmitted) {
    auto [first_ec, first] = Start({42});
    ASSERT_EQ(EC_OK, first_ec);
    ASSERT_EQ(1u, first.locations().cache_locations_view().size());
    auto [part_ec, part] = Start({42}, "other_part", "L");
    ASSERT_EQ(EC_OK, part_ec);
    ASSERT_EQ(1u, part.locations().cache_locations_view().size());
    EXPECT_EQ("L", part.locations().cache_locations_view().front().SpecName(0));
    auto [replica_ec, replica] = Start({42}, "replica", "F", 2);
    ASSERT_EQ(EC_OK, replica_ec);
    ASSERT_EQ(1u, replica.locations().cache_locations_view().size());
    EXPECT_EQ(3u, indexer_->GetLocationCount());
    for (const auto *write : {&part, &replica, &first}) {
        EXPECT_EQ(EC_OK,
                  cache_manager_->FinishWriteCache(
                      request_context_.get(), instance_id_, write->write_session_id(), BlockMaskOffset{0}));
    }
}

TEST_F(WriteAdmissionTest, ExplicitPartialPublishKeepsOnlyTrueSlots) {
    auto [ec, write] = Start({40, 41, 42});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(3u, write.locations().cache_locations_view().size());
    const std::string checksum(64, 'a');
    ASSERT_EQ(EC_OK,
              cache_manager_->FinishWriteCache(
                  request_context_.get(),
                  instance_id_,
                  write.write_session_id(),
                  BlockMaskVector{true, false, true},
                  CacheManager::FinishWriteCacheOptions::WithChecksumBatches({{"F", {checksum, "", checksum}}})));
    EXPECT_TRUE(Readable(40));
    EXPECT_FALSE(Readable(41));
    EXPECT_TRUE(Readable(42));
    ExpectSettledCounts(2);
}

TEST_F(WriteAdmissionTest, FailedGrowthReclaimsOnlyTheUnpublishedLocation) {
    auto [ec, write] = Start({41, 42});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(2u, write.locations().cache_locations_view().size());
    // Even after standard checksums are budgeted, a larger update can still hit the hard limit.
    cache_->SetCapacityWithoutEviction(cache_->GetUsage() + 256);
    const auto finish = cache_manager_->FinishWriteCache(
        request_context_.get(),
        instance_id_,
        write.write_session_id(),
        BlockMaskVector{true, true},
        CacheManager::FinishWriteCacheOptions::WithChecksumBatches(
            {{"F", {std::string(64, 'a'), std::string(1024, 'b')}}}));
    EXPECT_EQ(EC_PARTIAL_OK, finish);
    ExpectSettledCounts(1);
    EXPECT_TRUE(Readable(41));
    EXPECT_FALSE(Readable(42));
    cache_->SetCapacityWithoutEviction(1 << 20);
    auto [retry_ec, retry] = Start({41, 42});
    ASSERT_EQ(EC_OK, retry_ec);
    EXPECT_TRUE(IsIndexInMaskRange(retry.block_mask(), 0));
    EXPECT_FALSE(IsIndexInMaskRange(retry.block_mask(), 1));
    ASSERT_EQ(1u, retry.locations().cache_locations_view().size());
    ASSERT_EQ(EC_OK, Publish(retry));
    EXPECT_TRUE(Readable(42));
}

TEST_F(WriteAdmissionTest, CapacityRejectionRollsBackMixedStartAndAllowsRefill) {
    auto [ec, probe] = Start({40});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(EC_OK, Publish(probe));
    cache_->SetCapacityWithoutEviction(2 * cache_->GetUsage());
    auto [rejected, empty] = Start({41, 42});
    EXPECT_EQ(proto::meta::REACH_MAX_ENTITY_CAPACITY, ToPbError<proto::meta::ErrorCode>(rejected));
    EXPECT_TRUE(empty.locations().cache_locations_view().empty());
    ExpectSettledCounts(1);
    EXPECT_TRUE(Readable(40));
    cache_->SetCapacityWithoutEviction(1 << 20);
    auto [retry_ec, retry] = Start({41, 42});
    ASSERT_EQ(EC_OK, retry_ec);
    ASSERT_EQ(2u, retry.locations().cache_locations_view().size());
    EXPECT_EQ(EC_OK, Publish(retry));
}

TEST_F(BatchAllocationTest, MixedSizesForwardTwentySpecRequestsInOneBatchForEveryStorageType) {
    request_context_->set_allocation_session_id("writer-a");
    std::vector<LocationSpecInfo> specs;
    for (int i = 0; i < 20; ++i) {
        specs.emplace_back("tp" + std::to_string(i), (i % 3 + 1) * 512);
    }
    const CacheManager::KeyVector keys = {1, 0xabcdef};
    for (auto type : {DataStorageType::DATA_STORAGE_TYPE_NFS,
                      DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL,
                      DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD}) {
        SCOPED_TRACE(ToString(type));
        Prepare(specs, type);
        ASSERT_EQ(nullptr, backend_->config_.storage_spec());
        EXPECT_CALL(*backend_, Create(_, _, _, _)).Times(0);
        EXPECT_CALL(*batch_backend_, CreateBatch(_, "fake_trace_id", _))
            .WillOnce([&](const auto &requests, const auto &, auto) {
                CheckRequests(requests, specs, std::vector<CacheManager::KeyVector>(specs.size(), keys));
                for (const auto &request : requests) {
                    EXPECT_EQ("writer-a", request.allocation_session_id);
                }
                return SucceedBatch(requests);
            });
        EXPECT_CALL(*backend_, Delete(_, _, _)).Times(0);
        CacheLocationVector locations;
        ASSERT_EQ(EC_OK, Allocate(keys, {}, locations));
        CheckLocations(keys, locations, {specs, specs});
        for (const auto &location : locations) {
            ASSERT_NE(nullptr, location);
            EXPECT_EQ("writer-a", location->allocation_session_id());
        }
    }
}

TEST_F(BatchAllocationTest, EqualSizesRetainExistingSingleCreateFastPath) {
    const std::vector<LocationSpecInfo> specs = {{"tp0", 512}, {"tp1", 512}, {"tp2", 512}};
    const CacheManager::KeyVector keys = {1, 2};
    Prepare(specs);
    std::vector<std::string> expected_keys;
    for (const auto &spec : specs) {
        for (auto key : keys) {
            expected_keys.push_back(BlockKey(spec, key));
        }
    }
    EXPECT_CALL(*batch_backend_, CreateBatch(_, _, _)).Times(0);
    EXPECT_CALL(*backend_, Create(expected_keys, 512, "fake_trace_id", _))
        .WillOnce([&](const auto &merged_keys, size_t size, const auto &, auto) { return Succeed(merged_keys, size); });
    CacheLocationVector locations;
    ASSERT_EQ(EC_OK, Allocate(keys, {}, locations));
    CheckLocations(keys, locations, {specs, specs});
}

TEST_F(BatchAllocationTest, FiltersSpecGroupsBeforeBatchingAndSkipsEmptyRequests) {
    const std::vector<LocationSpecInfo> specs = {{"tp0", 512}, {"tp1", 1024}, {"tp2", 512}, {"tp3", 1024}};
    Prepare(
        specs, DataStorageType::DATA_STORAGE_TYPE_NFS, {{"first", {"tp2", "tp0"}}, {"second", {"tp1"}}, {"empty", {}}});
    EXPECT_CALL(*backend_, Create(_, _, _, _)).Times(0);
    EXPECT_CALL(*backend_, Delete(_, _, _)).Times(0);
    EXPECT_CALL(*batch_backend_, CreateBatch(_, _, _)).WillOnce([&](const auto &requests, const auto &, auto) {
        CheckRequests(requests, {specs[0], specs[1], specs[2]}, {{1}, {2}, {1}});
        return SucceedBatch(requests);
    });
    CacheLocationVector locations;
    ASSERT_EQ(EC_OK, Allocate({1, 2, 3}, {"first", "second", "empty"}, locations));
    CheckLocations({1, 2, 3}, locations, {{specs[0], specs[2]}, {specs[1]}, {}});
    ASSERT_TRUE(testing::Mock::VerifyAndClearExpectations(batch_backend_.get()));

    EXPECT_CALL(*backend_, Create(_, _, _, _)).Times(0);
    EXPECT_CALL(*batch_backend_, CreateBatch(_, _, _)).Times(0);
    locations.clear();
    ASSERT_EQ(EC_OK, Allocate({1, 2}, {"empty", "empty"}, locations));
    CheckLocations({1, 2}, locations, {{}, {}});
    locations.clear();
    ASSERT_EQ(EC_OK, Allocate({}, {}, locations));
    EXPECT_TRUE(locations.empty());
}
TEST_F(BatchAllocationTest, InvalidSpecGroupsAreRejectedBeforeAnyAllocation) {
    for (int64_t second_size : {512, 1024}) {
        SCOPED_TRACE(second_size);
        Prepare({{"tp0", 512}, {"tp1", second_size}}, DataStorageType::DATA_STORAGE_TYPE_NFS, {{"valid", {"tp0"}}});
        EXPECT_CALL(*backend_, Create(_, _, _, _)).Times(0);
        EXPECT_CALL(*batch_backend_, CreateBatch(_, _, _)).Times(0);
        EXPECT_CALL(*backend_, Delete(_, _, _)).Times(0);
        CacheLocationVector locations;
        EXPECT_NE(EC_OK, Allocate({1, 2}, {"valid", "missing"}, locations));
        EXPECT_TRUE(locations.empty());
        EXPECT_EQ(EC_BADARGS, Allocate({1, 2}, {"valid"}, locations));
        EXPECT_TRUE(locations.empty());
        EXPECT_EQ(EC_BADARGS, Allocate({1, 2}, {"valid", "valid", "valid"}, locations));
        EXPECT_TRUE(locations.empty());
    }
}

TEST_F(BatchAllocationTest, FailureAndMalformedBatchResultsRollbackEverySuccessfulUri) {
    enum class ResultShape {
        PartialFailure,
        ShortInner,
        LongInner,
        ShortOuter,
        LongOuter
    };
    const std::vector<LocationSpecInfo> specs = {{"tp0", 512}, {"tp1", 1024}};
    for (auto shape : {ResultShape::PartialFailure,
                       ResultShape::ShortInner,
                       ResultShape::LongInner,
                       ResultShape::ShortOuter,
                       ResultShape::LongOuter}) {
        SCOPED_TRACE(static_cast<int>(shape));
        Prepare(specs);
        DataStorageBatchCreateResult results;
        std::vector<std::string> expected_deleted;
        for (const auto &spec : specs) {
            results.push_back(Succeed({BlockKey(spec, 1), BlockKey(spec, 2)}, spec.size()));
            for (int64_t key : {1, 2}) {
                expected_deleted.push_back(Uri(BlockKey(spec, key), spec.size()).ToUriString());
            }
        }
        switch (shape) {
        case ResultShape::PartialFailure:
            results[0][0] = {EC_ERROR, DataStorageUri{}};
            expected_deleted.erase(expected_deleted.begin());
            break;
        case ResultShape::ShortInner:
            results[0].pop_back();
            expected_deleted.erase(expected_deleted.begin() + 1);
            break;
        case ResultShape::LongInner:
            results[0].emplace_back(EC_OK, Uri("unexpected_inner", 512));
            expected_deleted.push_back(Uri("unexpected_inner", 512).ToUriString());
            break;
        case ResultShape::ShortOuter:
            results.pop_back();
            expected_deleted.resize(2);
            break;
        case ResultShape::LongOuter:
            results.push_back(Succeed({"unexpected_outer_1", "unexpected_outer_2"}, 2048));
            expected_deleted.push_back(Uri("unexpected_outer_1", 2048).ToUriString());
            expected_deleted.push_back(Uri("unexpected_outer_2", 2048).ToUriString());
            break;
        }
        EXPECT_CALL(*backend_, Create(_, _, _, _)).Times(0);
        EXPECT_CALL(*batch_backend_, CreateBatch(_, "fake_trace_id", _)).WillOnce(Return(results));
        ExpectRollback(expected_deleted);
        CacheLocationVector locations;
        EXPECT_EQ(EC_ERROR, Allocate({1, 2}, {}, locations));
        EXPECT_TRUE(locations.empty());
    }
}
TEST_F(BatchAllocationTest, DefaultBackendPreservesPerSpecCreateOrder) {
    const std::vector<LocationSpecInfo> specs = {{"tp0", 512}, {"tp1", 1024}, {"tp2", 512}};
    Prepare(specs, DataStorageType::DATA_STORAGE_TYPE_NFS, {}, true);
    testing::InSequence sequence;
    for (const auto &spec : specs) {
        EXPECT_CALL(*backend_, Create(ElementsAre(BlockKey(spec, 1), BlockKey(spec, 2)), spec.size(), _, _))
            .WillOnce([&](const auto &keys, size_t size, const auto &, auto) { return Succeed(keys, size); });
    }
    CacheLocationVector locations;
    ASSERT_EQ(EC_OK, Allocate({1, 2}, {}, locations));
    CheckLocations({1, 2}, locations, {specs, specs});
}

TEST_F(BatchAllocationTest, DefaultBackendStopsAfterFirstFailureAndRollsBackEarlierSuccesses) {
    const std::vector<LocationSpecInfo> specs = {{"tp0", 512}, {"tp1", 1024}, {"tp2", 2048}};
    Prepare(specs, DataStorageType::DATA_STORAGE_TYPE_NFS, {}, true);
    {
        testing::InSequence sequence;
        EXPECT_CALL(*backend_, Create(_, 512, _, _)).WillOnce([&](const auto &keys, size_t size, const auto &, auto) {
            return Succeed(keys, size);
        });
        EXPECT_CALL(*backend_, Create(_, 1024, _, _))
            .WillOnce(Return(
                DataStorageCreateResult{{EC_ERROR, DataStorageUri{}}, {EC_OK, Uri(BlockKey(specs[1], 2), 1024)}}));
    }
    EXPECT_CALL(*backend_, Create(_, 2048, _, _)).Times(0);
    ExpectRollback({Uri(BlockKey(specs[0], 1), 512).ToUriString(),
                    Uri(BlockKey(specs[0], 2), 512).ToUriString(),
                    Uri(BlockKey(specs[1], 2), 1024).ToUriString()});
    CacheLocationVector locations;
    EXPECT_EQ(EC_ERROR, Allocate({1, 2}, {}, locations));
    EXPECT_TRUE(locations.empty());
}

// GenWriteLocation 按 block 路由：marked block 的 location 落在目标冷 storage
TEST_F(CacheManagerTest, TestGenWriteLocationTieredRouting) {
    cache_manager_->RegisterInstance(request_context_.get(),
                                     "default",
                                     "placeholder_id",
                                     64,
                                     createLocationSpecInfos(),
                                     createModelDeployment(),
                                     std::vector<LocationSpecGroup>(),
                                     CacheManager::QueryType::QT_UNSPECIFIED);
    // cold_01 由 fixture 注册（dummy + MightExist=true）。

    CacheManager::KeyVector new_keys = {1, 2};
    std::vector<std::string_view> new_sgn;
    std::vector<std::string> tiered_targets = {"", "cold_01"}; // block 2 -> 冷层
    CacheLocationVector new_locations;
    auto ec = cache_manager_->GenWriteLocation(
        request_context_.get(), "placeholder_id", new_keys, new_sgn, tiered_targets, new_locations);
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(2u, new_locations.size());
    // block 2 被路由到 cold_01（DUMMY 类型）；block 1 走默认 storage（非 DUMMY）
    ASSERT_TRUE(new_locations[1] != nullptr && new_locations[0] != nullptr);
    ASSERT_EQ(DataStorageType::DATA_STORAGE_TYPE_DUMMY, new_locations[1]->type());
    ASSERT_NE(DataStorageType::DATA_STORAGE_TYPE_DUMMY, new_locations[0]->type());
}

// 全部 block 都有 tiered target 时，不应因为默认 hot storage 不可选而阻断冷层写入。
TEST_F(CacheManagerTest, TestGenWriteLocationAllTieredDoesNotRequireDefaultStorage) {
    auto expected = std::pair<ErrorCode, std::string>(EC_OK, default_storage_configs);
    ASSERT_EQ(expected,
              cache_manager_->RegisterInstance(request_context_.get(),
                                               "default",
                                               "all_tiered_instance",
                                               64,
                                               createLocationSpecInfos(),
                                               createModelDeployment(),
                                               std::vector<LocationSpecGroup>(),
                                               CacheManager::QueryType::QT_UNSPECIFIED));
    // cold_01 由 fixture 注册（dummy + MightExist=true）。
    ASSERT_EQ(EC_OK, registry_manager_->DisableStorage(request_context_.get(), "nfs_01"));

    CacheManager::KeyVector new_keys = {1, 2};
    std::vector<std::string_view> new_sgn;
    std::vector<std::string> tiered_targets = {"cold_01", "cold_01"};
    CacheLocationVector new_locations;
    auto ec = cache_manager_->GenWriteLocation(
        request_context_.get(), "all_tiered_instance", new_keys, new_sgn, tiered_targets, new_locations);

    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(2u, new_locations.size());
    for (const auto &location : new_locations) {
        ASSERT_NE(nullptr, location);
        ASSERT_EQ(DataStorageType::DATA_STORAGE_TYPE_DUMMY, location->type());
        for (size_t i = 0; i < location->SpecCount(); ++i) {
            ASSERT_THAT(location->SpecUriString(i), HasSubstr("dummy://cold_01/"));
        }
    }
}

TEST_F(CacheManagerTest, TestGenWriteLocationMissingTieredTargetDoesNotFallback) {
    cache_manager_->RegisterInstance(request_context_.get(),
                                     "default",
                                     "missing_tiered_target",
                                     64,
                                     createLocationSpecInfos(),
                                     createModelDeployment(),
                                     std::vector<LocationSpecGroup>(),
                                     CacheManager::QueryType::QT_UNSPECIFIED);
    ASSERT_EQ(EC_OK, registry_manager_->data_storage_manager()->UnRegisterStorage("cold_01"));

    CacheLocationVector new_locations;
    ASSERT_EQ(EC_NOENT,
              cache_manager_->GenWriteLocation(
                  request_context_.get(), "missing_tiered_target", {1}, {}, {"cold_01"}, new_locations));
    ASSERT_TRUE(new_locations.empty());
}

// FinishWriteCache 成功把本次 target CacheLocation 置为 SERVING 后清除 tiered-write mark
TEST_F(CacheManagerTest, TestFinishWriteCacheClearsTieredMark) {
    // 清标是 tiered migration 行为，仅对启用了 migration_strategies 的 group 生效。
    EnableTieredMigrationStrategy();
    cache_manager_->RegisterInstance(request_context_.get(),
                                     "default",
                                     "placeholder_id",
                                     64,
                                     createLocationSpecInfos(),
                                     createModelDeployment(),
                                     std::vector<LocationSpecGroup>(),
                                     CacheManager::QueryType::QT_UNSPECIFIED);
    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("placeholder_id");
    ASSERT_TRUE(meta_searcher);
    std::vector<std::string> source_ids;
    {
        auto loc =
            std::make_shared<CacheLocation>(DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                            1,
                                            std::vector<LocationSpec>{LocationSpec("tp0", "dummy://hot/blk1?size=1")});
        ASSERT_EQ(EC_OK, BatchAddLocationForTest(meta_searcher, request_context_.get(), {1}, {loc}, source_ids));
    }
    ASSERT_EQ(1u, source_ids.size());
    cache_manager_->migration_manager()->MarkForTieredWrite("placeholder_id", {1}, "cold_01");
    ASSERT_TRUE(cache_manager_->migration_manager()->IsMarkedForTieredWrite("placeholder_id", 1));

    auto target_loc =
        std::make_shared<CacheLocation>(DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                        1,
                                        std::vector<LocationSpec>{LocationSpec("tp0", "dummy://cold_01/blk1?size=1")});
    std::vector<std::string> target_ids;
    ASSERT_EQ(EC_OK, BatchAddLocationForTest(meta_searcher, request_context_.get(), {1}, {target_loc}, target_ids));
    ASSERT_EQ(1u, target_ids.size());

    auto info = std::make_unique<WriteLocationManager::WriteLocationInfo>();
    info->keys = {1};
    info->location_ids = {target_ids[0]};
    BlockMask success_mask = static_cast<BlockMaskOffset>(1); // 全部成功
    auto ec =
        cache_manager_->FinishWriteCache(request_context_.get(),
                                         "placeholder_id",
                                         "sess_p5",
                                         success_mask,
                                         CacheManager::FinishWriteCacheOptions::WithWriteLocationInfo(std::move(info)));
    ASSERT_EQ(EC_OK, ec);
    ASSERT_FALSE(cache_manager_->migration_manager()->IsMarkedForTieredWrite("placeholder_id", 1));

    std::vector<CacheLocationMap> location_maps;
    BlockMask empty_mask;
    ASSERT_EQ(EC_OK, meta_searcher->BatchGetLocation(request_context_.get(), {1}, empty_mask, location_maps));
    ASSERT_EQ(1u, location_maps.size());
    ASSERT_EQ(2u, location_maps[0].size());
    EXPECT_NE(location_maps[0].end(), location_maps[0].find(source_ids[0]));
    EXPECT_NE(location_maps[0].end(), location_maps[0].find(target_ids[0]));
}

TEST_F(CacheManagerTest, TestAdminMarkUsesMatchingStrategyTimeout) {
    constexpr int64_t kTimeoutMs = 3000;
    EnableTieredMigrationStrategy("default", "hot_01", "cold_01", kTimeoutMs);
    cache_manager_->StartMigrationManager();
    cache_manager_->RegisterInstance(request_context_.get(),
                                     "default",
                                     "admin_mark_timeout_instance",
                                     64,
                                     createLocationSpecInfos(),
                                     createModelDeployment(),
                                     std::vector<LocationSpecGroup>(),
                                     CacheManager::QueryType::QT_UNSPECIFIED);
    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("admin_mark_timeout_instance");
    ASSERT_TRUE(meta_searcher);
    auto source_loc =
        std::make_shared<CacheLocation>(DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                        1,
                                        std::vector<LocationSpec>{LocationSpec("tp0", "dummy://hot_01/blk1?size=1")});
    std::vector<std::string> source_ids;
    ASSERT_EQ(EC_OK, BatchAddLocationForTest(meta_searcher, request_context_.get(), {1}, {source_loc}, source_ids));
    std::vector<std::vector<MetaSearcher::LocationUpdateTask>> status_tasks = {
        {{source_ids[0], CacheLocationStatus::CLS_SERVING}}};
    std::vector<std::vector<ErrorCode>> status_results;
    ASSERT_EQ(EC_OK,
              meta_searcher->BatchUpdateLocationStatus(request_context_.get(), {1}, status_tasks, status_results));

    const auto before = std::chrono::system_clock::now();
    const auto result = cache_manager_->MigrateCache(request_context_.get(),
                                                     "admin-mark-timeout",
                                                     "admin_mark_timeout_instance",
                                                     "hot_01",
                                                     "cold_01",
                                                     false,
                                                     true,
                                                     {1},
                                                     0);
    const auto after = std::chrono::system_clock::now();
    ASSERT_EQ(EC_OK, result.ec);
    ASSERT_EQ(1, result.accepted);
    ASSERT_EQ(0, result.rejected);

    std::vector<MigrationManager::MarkQueryResult> marks;
    ASSERT_EQ(
        EC_OK,
        cache_manager_->migration_manager()->BatchGetTieredWriteTargets("admin_mark_timeout_instance", {1}, marks));
    ASSERT_EQ(1u, marks.size());
    ASSERT_TRUE(marks[0].HasValidMark());
    const auto before_deadline =
        std::chrono::duration_cast<std::chrono::milliseconds>(before.time_since_epoch()).count() + kTimeoutMs;
    const auto after_deadline =
        std::chrono::duration_cast<std::chrono::milliseconds>(after.time_since_epoch()).count() + kTimeoutMs;
    EXPECT_GE(marks[0].deadline_ms, before_deadline);
    EXPECT_LE(marks[0].deadline_ms, after_deadline);
}

TEST_F(CacheManagerTest, TestAdminMarkAllowsUnmatchedTargetWithDefaultTimeout) {
    EnableTieredMigrationStrategy("default", "hot_01", "cold_01", 3000);
    cache_manager_->StartMigrationManager();
    ASSERT_TRUE(RegisterDummyStorage("cold_02"));
    cache_manager_->RegisterInstance(request_context_.get(),
                                     "default",
                                     "admin_mark_unmatched_target",
                                     64,
                                     createLocationSpecInfos(),
                                     createModelDeployment(),
                                     std::vector<LocationSpecGroup>(),
                                     CacheManager::QueryType::QT_UNSPECIFIED);
    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("admin_mark_unmatched_target");
    ASSERT_TRUE(meta_searcher);
    auto source_loc =
        std::make_shared<CacheLocation>(DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                        1,
                                        std::vector<LocationSpec>{LocationSpec("tp0", "dummy://hot_01/blk1?size=1")});
    std::vector<std::string> source_ids;
    ASSERT_EQ(EC_OK, BatchAddLocationForTest(meta_searcher, request_context_.get(), {1}, {source_loc}, source_ids));
    ASSERT_EQ(1u, source_ids.size());
    std::vector<std::vector<MetaSearcher::LocationUpdateTask>> status_tasks = {
        {{source_ids[0], CacheLocationStatus::CLS_SERVING}}};
    std::vector<std::vector<ErrorCode>> status_results;
    ASSERT_EQ(EC_OK,
              meta_searcher->BatchUpdateLocationStatus(request_context_.get(), {1}, status_tasks, status_results));

    const auto before = std::chrono::system_clock::now();
    const auto result = cache_manager_->MigrateCache(request_context_.get(),
                                                     "admin-mark-unmatched-target",
                                                     "admin_mark_unmatched_target",
                                                     "hot_01",
                                                     "cold_02",
                                                     false,
                                                     true,
                                                     {1},
                                                     0);
    const auto after = std::chrono::system_clock::now();
    ASSERT_EQ(EC_OK, result.ec);
    ASSERT_EQ(1, result.accepted);
    ASSERT_EQ(0, result.rejected);

    std::vector<MigrationManager::MarkQueryResult> marks;
    ASSERT_EQ(
        EC_OK,
        cache_manager_->migration_manager()->BatchGetTieredWriteTargets("admin_mark_unmatched_target", {1}, marks));
    ASSERT_EQ(1u, marks.size());
    ASSERT_TRUE(marks[0].HasValidMark());
    EXPECT_EQ("cold_02", marks[0].target);
    const auto before_deadline =
        std::chrono::duration_cast<std::chrono::milliseconds>(before.time_since_epoch()).count() +
        MigrationMarkMethod::kDefaultTimeoutMs;
    const auto after_deadline =
        std::chrono::duration_cast<std::chrono::milliseconds>(after.time_since_epoch()).count() +
        MigrationMarkMethod::kDefaultTimeoutMs;
    EXPECT_GE(marks[0].deadline_ms, before_deadline);
    EXPECT_LE(marks[0].deadline_ms, after_deadline);
}

TEST_F(CacheManagerTest, TestFinishWriteCacheFullBlockPolicyKeepsPartialMark) {
    auto default_group = registry_manager_->instance_group_configs_["default"];
    ASSERT_TRUE(default_group != nullptr);
    default_group->cache_config_->set_migration_mark_clear_policy(
        MigrationMarkClearPolicy::CLEAR_ON_FULL_BLOCK_COVERED);
    // 清标只对启用了 migration_strategies 的 group 生效。
    EnableTieredMigrationStrategy();

    cache_manager_->RegisterInstance(request_context_.get(),
                                     "default",
                                     "full_policy_instance",
                                     64,
                                     createLocationSpecInfos(),
                                     createModelDeployment(),
                                     std::vector<LocationSpecGroup>(),
                                     CacheManager::QueryType::QT_UNSPECIFIED);
    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("full_policy_instance");
    ASSERT_TRUE(meta_searcher);

    auto hot_loc =
        std::make_shared<CacheLocation>(DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                        1,
                                        std::vector<LocationSpec>{LocationSpec("tp0", "dummy://hot_01/blk1?size=1")});
    std::vector<std::string> hot_ids;
    ASSERT_EQ(EC_OK, BatchAddLocationForTest(meta_searcher, request_context_.get(), {1}, {hot_loc}, hot_ids));
    cache_manager_->migration_manager()->MarkForTieredWrite("full_policy_instance", {1}, "cold_01");
    ASSERT_TRUE(cache_manager_->migration_manager()->IsMarkedForTieredWrite("full_policy_instance", 1));

    auto partial_cold_loc = std::make_shared<CacheLocation>(
        DataStorageType::DATA_STORAGE_TYPE_DUMMY,
        1,
        std::vector<LocationSpec>{LocationSpec("tp0", "dummy://cold_01/blk1/tp0?size=1")});
    std::vector<std::string> partial_ids;
    ASSERT_EQ(EC_OK,
              BatchAddLocationForTest(meta_searcher, request_context_.get(), {1}, {partial_cold_loc}, partial_ids));
    auto partial_info = std::make_unique<WriteLocationManager::WriteLocationInfo>();
    partial_info->keys = {1};
    partial_info->location_ids = {partial_ids[0]};
    ASSERT_EQ(EC_OK,
              cache_manager_->FinishWriteCache(
                  request_context_.get(),
                  "full_policy_instance",
                  "sess_partial",
                  static_cast<BlockMaskOffset>(1),
                  CacheManager::FinishWriteCacheOptions::WithWriteLocationInfo(std::move(partial_info))));
    ASSERT_TRUE(cache_manager_->migration_manager()->IsMarkedForTieredWrite("full_policy_instance", 1));

    auto remaining_cold_loc =
        std::make_shared<CacheLocation>(DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                        3,
                                        std::vector<LocationSpec>{
                                            LocationSpec("tp1", "dummy://cold_01/blk1/tp1?size=1"),
                                            LocationSpec("tp2", "dummy://cold_01/blk1/tp2?size=1"),
                                            LocationSpec("tp3", "dummy://cold_01/blk1/tp3?size=1"),
                                        });
    std::vector<std::string> remaining_ids;
    ASSERT_EQ(EC_OK,
              BatchAddLocationForTest(meta_searcher, request_context_.get(), {1}, {remaining_cold_loc}, remaining_ids));
    auto remaining_info = std::make_unique<WriteLocationManager::WriteLocationInfo>();
    remaining_info->keys = {1};
    remaining_info->location_ids = {remaining_ids[0]};
    ASSERT_EQ(EC_OK,
              cache_manager_->FinishWriteCache(
                  request_context_.get(),
                  "full_policy_instance",
                  "sess_remaining",
                  static_cast<BlockMaskOffset>(1),
                  CacheManager::FinishWriteCacheOptions::WithWriteLocationInfo(std::move(remaining_info))));
    ASSERT_FALSE(cache_manager_->migration_manager()->IsMarkedForTieredWrite("full_policy_instance", 1));
}

// FinishWriteCache 的 mark 清理只对启用了 tiered migration 的 instance group 生效，
// 与 FilterWriteCache 的 mark 消费入口对称。未配置 migration_strategies 的 group（例如 admin
// 旁路直接打标）不应在 finish 时清标——这类 mark 由 MigrationManager 的超时线程兜底清理。
// 旧实现用 `migration_manager_ != nullptr`（恒真）当门，会错误地对无策略 group 也清标。
TEST_F(CacheManagerTest, TestFinishWriteCacheSkipsTieredMarkWhenMigrationDisabled) {
    // 注意：默认 "default" group 未启用 migration 策略（未调用 EnableTieredMigrationStrategy）。
    cache_manager_->RegisterInstance(request_context_.get(),
                                     "default",
                                     "tiered_disabled_finish",
                                     64,
                                     createLocationSpecInfos(),
                                     createModelDeployment(),
                                     std::vector<LocationSpecGroup>(),
                                     CacheManager::QueryType::QT_UNSPECIFIED);
    auto meta_searcher = cache_manager_->meta_searcher_manager_->GetMetaSearcher("tiered_disabled_finish");
    ASSERT_TRUE(meta_searcher);

    auto hot_loc =
        std::make_shared<CacheLocation>(DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                        1,
                                        std::vector<LocationSpec>{LocationSpec("tp0", "dummy://hot/blk1?size=1")});
    std::vector<std::string> hot_ids;
    ASSERT_EQ(EC_OK, BatchAddLocationForTest(meta_searcher, request_context_.get(), {1}, {hot_loc}, hot_ids));

    // 通过 admin 旁路直接打标（该 group 无策略）。
    cache_manager_->migration_manager()->MarkForTieredWrite("tiered_disabled_finish", {1}, "cold_01");
    ASSERT_TRUE(cache_manager_->migration_manager()->IsMarkedForTieredWrite("tiered_disabled_finish", 1));

    // 构造一个 finish 后会 SERVING 且覆盖 spec 的冷层 target：旧代码（判空恒真）据此清标，
    // 新代码因该 group 未启用 migration 而跳过整段，mark 应保留。
    auto target_loc =
        std::make_shared<CacheLocation>(DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                        1,
                                        std::vector<LocationSpec>{LocationSpec("tp0", "dummy://cold_01/blk1?size=1")});
    std::vector<std::string> target_ids;
    ASSERT_EQ(EC_OK, BatchAddLocationForTest(meta_searcher, request_context_.get(), {1}, {target_loc}, target_ids));
    ASSERT_EQ(1u, target_ids.size());

    auto info = std::make_unique<WriteLocationManager::WriteLocationInfo>();
    info->keys = {1};
    info->location_ids = {target_ids[0]};
    BlockMask success_mask = static_cast<BlockMaskOffset>(1);
    auto ec =
        cache_manager_->FinishWriteCache(request_context_.get(),
                                         "tiered_disabled_finish",
                                         "sess_disabled",
                                         success_mask,
                                         CacheManager::FinishWriteCacheOptions::WithWriteLocationInfo(std::move(info)));
    ASSERT_EQ(EC_OK, ec);
    // 关键断言：未启用 migration 的 group，finish 不清标。
    ASSERT_TRUE(cache_manager_->migration_manager()->IsMarkedForTieredWrite("tiered_disabled_finish", 1));
}

class SnapshotBatchTest : public CacheManagerTest {
protected:
    void SetUp() override {
        CacheManagerTest::SetUp();
        const std::string group_name = registry_manager_->GetInstanceGroupName("test_instance");
        registry_manager_->instance_group_configs_.at(group_name)
            ->cache_config_->meta_indexer_config_->SetBatchKeySize(2);
        indexer_ = cache_manager_->meta_indexer_manager_->GetMetaIndexer("test_instance");
        ASSERT_NE(nullptr, indexer_);
        indexer_->batch_key_size_ = 2;
        event_backend_ = InstallEventReportBackend();
        ASSERT_NE(nullptr, event_backend_);
        ASSERT_EQ(EC_OK, event_backend_->RegisterNode("test_instance", host_, {"mem", "disk", "ssd"}));
    }

    static void AppendDelete(proto::meta::ReportEventRequest &request, int64_t key, const std::string &spec) {
        auto *event = request.add_events();
        event->set_event_type(proto::meta::EVENT_BLOCK_DELETE);
        auto *remove = event->mutable_block_delete();
        remove->set_block_key(std::to_string(key));
        remove->set_medium("mem");
        remove->add_spec_names(spec);
    }

    void StopIndexWrites() {
        cache_manager_->PauseReclaimer();
        UpdateIndexBackend("local",
                           "local://?capacity=1&enable_index_watermarks=true&index_reclaim_ratio=0.00001"
                           "&index_resume_write_ratio=0.00002&index_stop_write_ratio=0.00003");
        const auto group = registry_manager_->GetInstanceGroupConfig("default");
        ASSERT_TRUE(group && group->cache_budget() && group->cache_budget()->WriteStopped());
    }

    const std::string host_ = "192.168.15.1:8080";
    std::shared_ptr<MetaIndexer> indexer_;
    std::shared_ptr<EventReportBackend> event_backend_;
};

TEST_F(SnapshotBatchTest, IndexWatermarkAllowsOnlySmallerSnapshotsFromTheSameReporter) {
    auto initial = MakeSnapshotRequest(host_, {{101, "one"}, {102, "two"}, {101, "disk"}});
    auto *disk = initial.mutable_events(0)->mutable_block_snapshot()->mutable_blocks(2);
    disk->set_medium("disk");
    disk->mutable_specs(0)->set_uri("event_report://" + host_ + "/disk?source=disk");
    const auto [ec, baseline] = CallReportEvent(initial, "watermark_baseline");
    ASSERT_EQ(EC_OK, ec);
    ASSERT_NO_FATAL_FAILURE(StopIndexWrites());

    const ReporterSnapshotKey reporter{"test_instance", host_};
    const auto epoch = event_backend_->GetSnapshotAttemptEpoch(reporter);
    const auto larger = MakeSnapshotRequest(host_, {{101, "new"}, {102, "two"}, {103, "three"}, {104, "four"}});
    for (const auto &request : {initial, larger}) {
        const auto [result, rejected] = CallReportEvent(request, "watermark_rejected");
        EXPECT_EQ(EC_PARTIAL_OK, result);
        EXPECT_EQ(proto::meta::REACH_MAX_ENTITY_CAPACITY, rejected.header().status().code());
        ASSERT_EQ(1, rejected.item_results_size());
        EXPECT_EQ(proto::meta::REACH_MAX_ENTITY_CAPACITY, rejected.item_results(0));
        EXPECT_NE(std::string::npos, rejected.header().status().message().find("must reduce"));
        EXPECT_EQ(baseline.committed_snapshot_version(), rejected.committed_snapshot_version());
        EXPECT_EQ(epoch, event_backend_->GetSnapshotAttemptEpoch(reporter));
    }
    EXPECT_TRUE(QueryRawEventReportUris(103).empty());
    const std::string other = "192.0.2.2:8080";
    ASSERT_EQ(EC_OK, event_backend_->RegisterNode("test_instance", other, {"mem"}));
    const auto [other_ec, denied] = CallReportEvent(MakeSnapshotRequest(other, {{105, "other"}}), "other_reporter");
    EXPECT_EQ(EC_PARTIAL_OK, other_ec);
    EXPECT_EQ(proto::meta::REACH_MAX_ENTITY_CAPACITY, denied.header().status().code());

    // Dropping one medium reduces the location count even though both keys remain.
    const auto smaller = MakeSnapshotRequest(host_, {{101, "one"}, {102, "two"}});
    ASSERT_EQ(EC_OK, CallReportEvent(smaller, "watermark_shrink").first);
    EXPECT_EQ(2u, QueryEventReportUris({101, 102}).size());
    ASSERT_EQ(EC_OK, CallReportEvent(MakeSnapshotRequest(host_, {}), "watermark_clear").first);
    EXPECT_TRUE(QueryEventReportUris({101, 102}).empty());
}

TEST_F(SnapshotBatchTest, IndexWatermarkTracksDeltaLocationsAndPreservesIndependentDeletesAndHeartbeats) {
    const auto baseline = MakeSnapshotRequest(host_, {{101, "one"}, {102, "two"}});
    ASSERT_EQ(EC_OK, CallReportEvent(baseline, "delta_baseline").first);
    ASSERT_EQ(EC_OK, CallReportEvent(MakeAddRequest(host_, 103, "new"), "delta_add").first);
    ASSERT_EQ(EC_OK, CallReportEvent(MakeAddRequest(host_, 103, "refresh"), "delta_refresh").first);
    ASSERT_NO_FATAL_FAILURE(StopIndexWrites());

    // Refreshing the same location leaves exactly three locations, so only two can be admitted.
    const auto equal = MakeSnapshotRequest(host_, {{101, "one"}, {102, "two"}, {103, "three"}});
    EXPECT_EQ(EC_PARTIAL_OK, CallReportEvent(equal, "delta_equal").first);
    ASSERT_EQ(EC_OK, CallReportEvent(baseline, "delta_shrink").first);

    auto mixed = MakeAddRequest(host_, 104, "blocked");
    AppendDelete(mixed, 102, "tp0");
    auto *heartbeat = mixed.add_events();
    heartbeat->set_event_type(proto::meta::EVENT_HEARTBEAT);
    heartbeat->mutable_heartbeat();
    const auto [ec, response] = CallReportEvent(mixed, "watermark_mixed");
    EXPECT_EQ(EC_PARTIAL_OK, ec);
    EXPECT_NE(std::string::npos, response.header().status().message().find("stop watermark"));
    ASSERT_EQ(3, response.item_results_size());
    EXPECT_EQ(proto::meta::REACH_MAX_ENTITY_CAPACITY, response.item_results(0));
    EXPECT_EQ(proto::meta::OK, response.item_results(1));
    EXPECT_EQ(proto::meta::OK, response.item_results(2));
    EXPECT_TRUE(QueryRawEventReportUris(104).empty());
    EXPECT_TRUE(QueryRawEventReportUris(102).empty());
    const auto one = MakeSnapshotRequest(host_, {{101, "one"}});
    EXPECT_EQ(EC_PARTIAL_OK, CallReportEvent(one, "after_delete_equal").first);

    UpdateIndexBackend("local", "local://?capacity=16");
    EXPECT_EQ(EC_OK, CallReportEvent(MakeAddRequest(host_, 104, "resumed"), "watermark_resumed").first);
    EXPECT_EQ(1u, QueryEventReportUris({104}).size());
}

TEST_F(SnapshotBatchTest, IndexWatermarkAllowsIndependentDeleteAtSameLocationInEitherOrder) {
    const auto baseline = MakeSnapshotRequest(host_, {{101, "one"}, {102, "two"}});
    ASSERT_EQ(EC_OK, CallReportEvent(baseline, "baseline").first);
    ASSERT_NO_FATAL_FAILURE(StopIndexWrites());

    for (bool delete_first : {false, true}) {
        SCOPED_TRACE(delete_first);
        const int64_t key = delete_first ? 102 : 101;
        auto mixed = MakeAddRequest(host_, key, "blocked");
        mixed.mutable_events(0)->mutable_block_add()->mutable_specs(0)->set_name("tp1");
        AppendDelete(mixed, key, "tp0");
        if (delete_first) {
            mixed.mutable_events()->SwapElements(0, 1);
        }

        const auto [ec, response] = CallReportEvent(mixed, "independent_specs");
        EXPECT_EQ(EC_PARTIAL_OK, ec);
        ASSERT_EQ(2, response.item_results_size());
        EXPECT_EQ(proto::meta::REACH_MAX_ENTITY_CAPACITY, response.item_results(delete_first ? 1 : 0));
        EXPECT_EQ(proto::meta::OK, response.item_results(delete_first ? 0 : 1));
        EXPECT_TRUE(QueryRawEventReportUris(key).empty());
    }
}

TEST_F(SnapshotBatchTest, IndexWatermarkChecksOnlyTheFinalOperationOnTheSameSpec) {
    ASSERT_EQ(EC_OK, CallReportEvent(MakeAddRequest(host_, 101, "old"), "baseline").first);
    const auto original = QueryRawEventReportUris(101);
    ASSERT_EQ(1u, original.size());
    ASSERT_NO_FATAL_FAILURE(StopIndexWrites());

    auto request = MakeAddRequest(host_, 101, "new");
    AppendDelete(request, 101, "tp0");
    request.mutable_events()->SwapElements(0, 1);
    const auto [blocked_ec, blocked] = CallReportEvent(request, "delete_then_add");
    EXPECT_EQ(EC_PARTIAL_OK, blocked_ec);
    ASSERT_EQ(2, blocked.item_results_size());
    EXPECT_EQ(proto::meta::REACH_MAX_ENTITY_CAPACITY, blocked.item_results(0));
    EXPECT_EQ(proto::meta::REACH_MAX_ENTITY_CAPACITY, blocked.item_results(1));
    EXPECT_EQ(original, QueryRawEventReportUris(101));

    request.mutable_events()->SwapElements(0, 1);
    const auto [ec, response] = CallReportEvent(request, "add_then_delete");
    EXPECT_EQ(EC_OK, ec);
    EXPECT_EQ(0, response.item_results_size());
    EXPECT_TRUE(QueryRawEventReportUris(101).empty());
}

TEST_F(SnapshotBatchTest, IndexWatermarkKeepsOnlyOverlappingSpecsTogetherForRetry) {
    auto baseline = MakeAddRequest(host_, 101, "old");
    auto *tp2 = baseline.mutable_events(0)->mutable_block_add()->add_specs();
    tp2->set_name("tp2");
    tp2->set_uri("event_report://" + host_ + "/mem?source=other");
    ASSERT_EQ(EC_OK, CallReportEvent(baseline, "baseline").first);
    ASSERT_NO_FATAL_FAILURE(StopIndexWrites());

    auto request = MakeAddRequest(host_, 101, "new");
    auto *tp1 = request.mutable_events(0)->mutable_block_add()->add_specs();
    tp1->set_name("tp1");
    tp1->set_uri("event_report://" + host_ + "/mem?source=added");
    AppendDelete(request, 101, "tp0");
    AppendDelete(request, 101, "tp2");

    // Retrying the whole ADD without DELETE(tp0) would resurrect tp0. DELETE(tp2) is independent.
    const auto [ec, response] = CallReportEvent(request, "mixed_specs");
    EXPECT_EQ(EC_PARTIAL_OK, ec);
    ASSERT_EQ(3, response.item_results_size());
    EXPECT_EQ(proto::meta::REACH_MAX_ENTITY_CAPACITY, response.item_results(0));
    EXPECT_EQ(proto::meta::REACH_MAX_ENTITY_CAPACITY, response.item_results(1));
    EXPECT_EQ(proto::meta::OK, response.item_results(2));
    EXPECT_TRUE(QueryRawEventReportUris(101).empty());

    UpdateIndexBackend("local", "local://?capacity=16");
    request.mutable_events()->RemoveLast();
    ASSERT_EQ(EC_OK, CallReportEvent(request, "retry_failed_items").first);
    const auto visible = QueryRawEventReportUris(101);
    ASSERT_EQ(1u, visible.size());
    EXPECT_NE(std::string::npos, visible.front().find("source=added"));
}

TEST_F(SnapshotBatchTest, RejectsInvalidTailBeforeWritingAnyBatch) {
    const std::pair<ErrorCode, proto::meta::ReportEventResponse> baseline =
        CallReportEvent(MakeSnapshotRequest(host_, {}), "batch_validation_baseline");
    ASSERT_EQ(EC_OK, baseline.first);
    const std::string version = baseline.second.committed_snapshot_version();
    using Mutate = std::function<void(proto::meta::BlockSnapshotEventParams *)>;
    const std::vector<Mutate> mutations{
        [](proto::meta::BlockSnapshotEventParams *params) {
            params->mutable_blocks(4)->mutable_specs(0)->set_uri("invalid_uri");
        },
        [](proto::meta::BlockSnapshotEventParams *params) {
            params->mutable_blocks(4)->mutable_specs(0)->clear_name();
        },
        [](proto::meta::BlockSnapshotEventParams *params) { *params->add_blocks() = params->blocks(0); },
        [](proto::meta::BlockSnapshotEventParams *params) {
            params->mutable_blocks(0)->mutable_specs(0)->set_uri("event_report://node/mem?size=18446744073709551615");
            params->mutable_blocks(4)->mutable_specs(0)->set_uri("event_report://node/mem?size=1");
        },
        [](proto::meta::BlockSnapshotEventParams *params) {
            params->mutable_blocks(4)->mutable_specs(0)->set_uri("event?tag=old://node/mem");
            proto::meta::LocationSpec *spec = params->mutable_blocks(4)->add_specs();
            spec->set_name("tp1");
            spec->set_uri("event_report://node/mem?size=1");
        },
    };
    for (size_t index = 0; index < mutations.size(); ++index) {
        SCOPED_TRACE(index);
        proto::meta::ReportEventRequest request =
            MakeSnapshotRequest(host_, {{101, "a"}, {102, "b"}, {103, "c"}, {104, "d"}, {105, "e"}});
        mutations[index](request.mutable_events(0)->mutable_block_snapshot());
        const std::pair<ErrorCode, proto::meta::ReportEventResponse> result =
            CallReportEvent(request, "batch_invalid_tail");
        EXPECT_NE(EC_OK, result.first);
        EXPECT_EQ(version, result.second.committed_snapshot_version());
        EXPECT_EQ(0u, indexer_->GetKeyCount());
        for (int64_t key = 101; key <= 105; ++key) {
            EXPECT_TRUE(QueryRawEventReportUris(key).empty());
        }
    }
}

TEST_F(SnapshotBatchTest, CommitsOnlyAfterLastBatchAndKeepsAllMediaOfAKeyTogether) {
    ControllableMetaLocalBackend *backend = InstallControllableMetaBackend();
    ASSERT_NE(nullptr, backend);
    const std::pair<ErrorCode, proto::meta::ReportEventResponse> baseline =
        CallReportEvent(MakeSnapshotRequest(host_, {}), "batch_commit_baseline");
    ASSERT_EQ(EC_OK, baseline.first);
    // Batches never split a shard. Pick distinct shards even when the host seed changes.
    KeyVector keys;
    std::set<int32_t> shards;
    for (int64_t key = 101; keys.size() < 3 && key < 4096; ++key) {
        if (shards.insert(indexer_->GetMutexShardIndex(key)).second) {
            keys.push_back(key);
        }
    }
    ASSERT_EQ(3u, keys.size());
    const auto batches = indexer_->GetWriteBatches(keys);
    ASSERT_GT(batches.size(), 1u);
    proto::meta::ReportEventRequest request =
        MakeSnapshotRequest(host_, {{keys[2], "e"}, {keys[0], "a"}, {keys[1], "c"}});
    proto::meta::BlockSnapshotEventParams *params = request.mutable_events(0)->mutable_block_snapshot();
    params->mutable_blocks(1)->clear_medium();
    params->set_medium("mem");
    for (const std::string &medium : {std::string("disk"), std::string("ssd")}) {
        proto::meta::BlockSnapshotItem *block = params->add_blocks();
        *block = params->blocks(1);
        block->set_medium(medium);
    }
    proto::meta::LocationSpec *second_spec = params->mutable_blocks(2)->add_specs();
    second_spec->set_name("tp1");
    second_spec->set_uri("event_report://node/mem?size=3");
    const int64_t blocked_key = keys[batches.back().front()];
    const int64_t written_key = keys[batches.front().front()];
    backend->BlockLocationReadForKey(blocked_key);
    std::future<std::pair<ErrorCode, proto::meta::ReportEventResponse>> pending =
        std::async(std::launch::async, [&] { return CallReportEvent(request, "batch_commit_pending"); });
    const bool blocked = backend->WaitUntilLocationReadEntered(std::chrono::seconds(3));
    if (!blocked) {
        backend->ReleaseLocationRead();
        pending.wait();
    }
    ASSERT_TRUE(blocked);
    EXPECT_EQ(baseline.second.committed_snapshot_version(),
              event_backend_->GetSnapshotVersion({"test_instance", host_}));
    EXPECT_FALSE(QueryRawEventReportUris(written_key).empty());
    EXPECT_TRUE(QueryEventReportUris({written_key}).empty());
    backend->ReleaseLocationRead();
    const std::pair<ErrorCode, proto::meta::ReportEventResponse> result = pending.get();
    ASSERT_EQ(EC_OK, result.first);
    EXPECT_NE(baseline.second.committed_snapshot_version(), result.second.committed_snapshot_version());
    EXPECT_FALSE(result.second.snapshot_required());
    EXPECT_EQ(3u, indexer_->GetKeyCount());
    EXPECT_EQ(5u, indexer_->GetLocationCount());
    EXPECT_EQ(3u, QueryRawEventReportUris(101).size());
    EXPECT_EQ(3u, indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2));
    for (const int64_t key : keys) {
        const std::vector<std::string> uris = QueryRawEventReportUris(key);
        ASSERT_FALSE(uris.empty());
        for (const std::string &uri : uris) {
            EXPECT_NE(std::string::npos, uri.find("s_v=" + result.second.committed_snapshot_version()));
        }
    }
}

TEST_F(SnapshotBatchTest, MiddleBatchFailureAbortsAndFullRetryConverges) {
    ControllableMetaLocalBackend *backend = InstallControllableMetaBackend();
    ASSERT_NE(nullptr, backend);
    const std::pair<ErrorCode, proto::meta::ReportEventResponse> baseline =
        CallReportEvent(MakeSnapshotRequest(host_, {}), "batch_failure_baseline");
    ASSERT_EQ(EC_OK, baseline.first);
    proto::meta::ReportEventRequest request =
        MakeSnapshotRequest(host_, {{101, "a"}, {102, "b"}, {103, "c"}, {104, "d"}, {105, "e"}});
    backend->FailKeyOnNextUpsert(103);
    const std::pair<ErrorCode, proto::meta::ReportEventResponse> failed = CallReportEvent(request, "batch_failure");
    EXPECT_NE(EC_OK, failed.first);
    EXPECT_EQ(baseline.second.committed_snapshot_version(), failed.second.committed_snapshot_version());
    EXPECT_TRUE(QueryRawEventReportUris(103).empty());
    EXPECT_FALSE(QueryEventReportUris({101}).empty());
    EXPECT_FALSE(QueryRawEventReportUris(105).empty());
    const std::pair<ErrorCode, proto::meta::ReportEventResponse> retry = CallReportEvent(request, "batch_retry");
    ASSERT_EQ(EC_OK, retry.first);
    EXPECT_FALSE(retry.second.snapshot_required());
    EXPECT_EQ(5u, indexer_->GetKeyCount());
    for (int64_t key = 101; key <= 105; ++key) {
        const std::vector<std::string> uris = QueryRawEventReportUris(key);
        ASSERT_EQ(1u, uris.size());
        EXPECT_NE(std::string::npos, uris.front().find("s_v=" + retry.second.committed_snapshot_version()));
    }
}

TEST_F(SnapshotBatchTest, SharesSpecStorageAcrossBlocksAndPreservesDeltaChecksums) {
    const auto check_locations = [&](int64_t last_key, const std::string &source, bool expect_shared) {
        LocationsPerKey locations;
        ASSERT_EQ(EC_OK, indexer_->GetLocationValues(request_context_.get(), {101, 102, last_key}, locations).ec);
        ASSERT_EQ(3u, locations.size());
        for (const CacheLocationVector &row : locations) {
            ASSERT_EQ(1u, row.size());
            ASSERT_TRUE(row.front());
            ASSERT_EQ(1u, row.front()->SpecCount());
            EXPECT_NE(std::string::npos, row.front()->SpecUriString(0).find(source));
        }
        std::string first, last;
        if (expect_shared) {
            EXPECT_EQ(locations[0][0]->SpecUriView(0, first).data(), locations[2][0]->SpecUriView(0, last).data());
        } else {
            EXPECT_NE(locations[0][0]->SpecUriView(0, first).data(), locations[2][0]->SpecUriView(0, last).data());
        }
        EXPECT_FALSE(locations[0][0]->HasSpecChecksum(0));
        EXPECT_EQ("crc", locations[1][0]->SpecChecksum(0));
        EXPECT_FALSE(locations[2][0]->HasSpecChecksum(0));
    };

    const std::string snapshot_source = "shared_snapshot_src";
    const std::string delta_source = "shared_delta_src";
    proto::meta::ReportEventRequest snapshot =
        MakeSnapshotRequest(host_, {{101, snapshot_source}, {102, snapshot_source}, {103, snapshot_source}});
    snapshot.mutable_events(0)->mutable_block_snapshot()->mutable_blocks(1)->mutable_specs(0)->set_checksum("crc");
    ASSERT_EQ(EC_OK, CallReportEvent(snapshot, "shared_snapshot").first);
    check_locations(103, snapshot_source, true);

    proto::meta::ReportEventRequest delta = MakeAddRequest(host_, 101, delta_source);
    *delta.add_events() = MakeAddRequest(host_, 102, delta_source).events(0);
    *delta.add_events() = MakeAddRequest(host_, 104, delta_source).events(0);
    ASSERT_EQ(EC_OK, CallReportEvent(delta, "shared_delta").first);
    check_locations(104, delta_source, true);

    // Oversized URIs bypass EventReportSpecPool and must not be shared across blocks to avoid double-charging.
    const std::string oversized_source(513, 'o');
    proto::meta::ReportEventRequest oversized_snapshot =
        MakeSnapshotRequest(host_, {{101, oversized_source}, {102, oversized_source}, {105, oversized_source}});
    oversized_snapshot.mutable_events(0)->mutable_block_snapshot()->mutable_blocks(1)->mutable_specs(0)->set_checksum(
        "crc");
    ASSERT_EQ(EC_OK, CallReportEvent(oversized_snapshot, "oversized_snapshot").first);
    check_locations(105, oversized_source, false);
}

TEST_F(SnapshotBatchTest, CompatibilityUrisKeepNormalizationAcrossBatches) {
    proto::meta::ReportEventRequest request =
        MakeSnapshotRequest(host_, {{105, "e"}, {102, "b"}, {104, "d"}, {101, "a"}, {103, "c"}});
    const std::vector<std::string> raw_uris{
        "event_report://node/mem?size=5&offset=0",
        "event_report://node/mem?size=7&size=9",
        "event_report://node/mem?offset=1&size=11",
        "event_report://node/mem?size=13&empty=",
        "event_report://node/mem?size=17&offset=0",
    };
    for (size_t index = 0; index < raw_uris.size(); ++index) {
        request.mutable_events(0)->mutable_block_snapshot()->mutable_blocks(index)->mutable_specs(0)->set_uri(
            raw_uris[index]);
    }
    const std::pair<ErrorCode, proto::meta::ReportEventResponse> result =
        CallReportEvent(request, "batch_compatibility");
    ASSERT_EQ(EC_OK, result.first);
    for (int index = 0; index < request.events(0).block_snapshot().blocks_size(); ++index) {
        std::string expected;
        ASSERT_TRUE(SnapshotUriUtils::AddSnapshotVersionToUri(
            raw_uris[index], result.second.committed_snapshot_version(), expected));
        const int64_t key = std::stoll(request.events(0).block_snapshot().blocks(index).block_key());
        EXPECT_EQ((std::vector<std::string>{expected}), QueryRawEventReportUris(key));
    }
    EXPECT_EQ(55u, indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2));
}

TEST_F(SnapshotBatchTest, BlockedSnapshotDoesNotFenceOtherShardSnapshotReadOrBatchWrite) {
    registry_manager_->instance_group_configs_.at(registry_manager_->GetInstanceGroupName("test_instance"))
        ->cache_config_->meta_indexer_config_->SetBatchKeySize(16);
    indexer_->batch_key_size_ = 16;
    ControllableMetaLocalBackend *backend = InstallControllableMetaBackend();
    ASSERT_NE(nullptr, backend);

    KeyVector keys;
    std::vector<std::pair<int64_t, std::string>> snapshot_rows;
    for (int64_t key = 10000; key < 11024; ++key) {
        keys.push_back(key);
        snapshot_rows.emplace_back(key, "blocked_snapshot");
    }
    const std::vector<MetaIndexer::IndexBatch> plan = indexer_->MakeBatches(keys);
    ASSERT_GT(plan.size(), 1u);
    int32_t probe_shard = -1;
    for (size_t i = 0; i < 16; ++i) {
        const int32_t shard = indexer_->GetMutexShardIndex(keys[i]);
        if (std::find(plan.front().shard_indices.begin(), plan.front().shard_indices.end(), shard) ==
            plan.front().shard_indices.end()) {
            probe_shard = shard;
            break;
        }
    }
    ASSERT_GE(probe_shard, 0);
    KeyVector probe_keys;
    for (int64_t key = 2000000; probe_keys.size() < 154; ++key) {
        if (indexer_->GetMutexShardIndex(key) == probe_shard) {
            probe_keys.push_back(key);
        }
    }
    const std::string second_host = "192.168.15.2:8080";
    const std::string writer_host = "192.168.15.3:8080";
    ASSERT_EQ(EC_OK, event_backend_->RegisterNode("test_instance", second_host, {"mem"}));
    ASSERT_EQ(EC_OK, event_backend_->RegisterNode("test_instance", writer_host, {"mem"}));
    ASSERT_EQ(EC_OK, CallReportEvent(MakeSnapshotRequest(host_, {}), "isolated_initial_a").first);
    ASSERT_EQ(EC_OK, CallReportEvent(MakeSnapshotRequest(second_host, {}), "isolated_initial_b").first);

    std::vector<std::pair<int64_t, std::string>> writer_rows;
    std::vector<std::pair<int64_t, std::string>> second_rows;
    for (size_t i = 0; i < 51; ++i) {
        writer_rows.emplace_back(probe_keys[i], "old_writer");
        second_rows.emplace_back(probe_keys[103 + i], "second_snapshot");
    }
    writer_rows.emplace_back(probe_keys[102], "stable_query");
    ASSERT_EQ(EC_OK, CallReportEvent(MakeSnapshotRequest(writer_host, writer_rows), "isolated_writer_seed").first);

    proto::meta::ReportEventRequest delta = MakeAddRequest(writer_host, probe_keys[51], "new_writer");
    delta.clear_events();
    for (size_t i = 0; i < 51; ++i) {
        *delta.add_events() = MakeAddRequest(writer_host, probe_keys[51 + i], "new_writer").events(0);
        proto::meta::BlockDeleteEventParams *remove = delta.add_events()->mutable_block_delete();
        delta.mutable_events(delta.events_size() - 1)->set_event_type(proto::meta::EVENT_BLOCK_DELETE);
        remove->set_block_key(std::to_string(probe_keys[i]));
        remove->set_medium("mem");
        remove->add_spec_names("tp0");
    }

    backend->BlockNextUpsert();
    std::future<std::pair<ErrorCode, proto::meta::ReportEventResponse>> first = std::async(std::launch::async, [&] {
        return CallReportEvent(MakeSnapshotRequest(host_, snapshot_rows), "isolated_blocked_snapshot");
    });
    const bool blocked = backend->WaitUntilUpsertEntered(std::chrono::seconds(3));
    if (!blocked) {
        backend->ReleaseUpsert();
        first.wait();
    }
    ASSERT_TRUE(blocked);
    std::future<std::pair<ErrorCode, proto::meta::ReportEventResponse>> second = std::async(std::launch::async, [&] {
        return CallReportEvent(MakeSnapshotRequest(second_host, second_rows), "isolated_other_snapshot");
    });
    std::future<std::pair<ErrorCode, proto::meta::ReportEventResponse>> write =
        std::async(std::launch::async, [&] { return CallReportEvent(delta, "isolated_batch_write"); });
    std::future<std::vector<std::string>> read =
        std::async(std::launch::async, [&] { return QueryEventReportUris({probe_keys[102]}); });
    const std::future_status snapshot_status = second.wait_for(std::chrono::seconds(2));
    const std::future_status write_status = write.wait_for(std::chrono::seconds(2));
    const std::future_status read_status = read.wait_for(std::chrono::seconds(2));
    backend->ReleaseUpsert();
    EXPECT_EQ(std::future_status::ready, snapshot_status);
    EXPECT_EQ(std::future_status::ready, write_status);
    EXPECT_EQ(std::future_status::ready, read_status);
    EXPECT_EQ(EC_OK, first.get().first);
    EXPECT_EQ(EC_OK, second.get().first);
    EXPECT_EQ(EC_OK, write.get().first);
    EXPECT_EQ(1u, read.get().size());
    EXPECT_EQ(1127u, indexer_->GetKeyCount());
    EXPECT_EQ(1127u, indexer_->GetLocationCount());
    for (size_t i = 0; i < 51; ++i) {
        EXPECT_TRUE(QueryEventReportUris({probe_keys[i]}).empty());
        EXPECT_EQ(1u, QueryEventReportUris({probe_keys[51 + i]}).size());
        EXPECT_EQ(1u, QueryEventReportUris({probe_keys[103 + i]}).size());
    }
}

TEST_F(SnapshotBatchTest, ConcurrentOneSpecSnapshotsWithReadsAndDeltasPreserveDataAndLifetime) {
    registry_manager_->instance_group_configs_.at(registry_manager_->GetInstanceGroupName("test_instance"))
        ->cache_config_->meta_indexer_config_->SetMutexShardNum(64);
    registry_manager_->instance_group_configs_.at(registry_manager_->GetInstanceGroupName("test_instance"))
        ->cache_config_->meta_indexer_config_->SetBatchKeySize(64);
    const std::string instance = "snapshot_concurrent";
    const std::pair<ErrorCode, std::string> registered =
        cache_manager_->RegisterInstance(request_context_.get(),
                                         "default",
                                         instance,
                                         64,
                                         {LocationSpecInfo("tp0", 4096)},
                                         {},
                                         {},
                                         CacheManager::QueryType::QT_UNSPECIFIED);
    ASSERT_EQ(EC_OK, registered.first);
    const std::shared_ptr<MetaIndexer> indexer = cache_manager_->meta_indexer_manager_->GetMetaIndexer(instance);
    ASSERT_NE(nullptr, indexer);
    const size_t reporter_count = 8;
    std::vector<std::string> hosts;
    std::vector<proto::meta::ReportEventRequest> requests;
    for (size_t reporter = 0; reporter < reporter_count; ++reporter) {
        hosts.push_back("192.168.16." + std::to_string(reporter + 1) + ":8080");
        std::vector<std::pair<int64_t, std::string>> rows;
        for (int64_t key = 20000; key < 20064; ++key) {
            rows.emplace_back(key, "shared");
        }
        for (int64_t offset = 0; offset < 512; ++offset) {
            rows.emplace_back(30000 + static_cast<int64_t>(reporter) * 1000 + offset, "private");
        }
        requests.push_back(MakeSnapshotRequest(hosts.back(), rows));
        requests.back().set_instance_id(instance);
        ASSERT_EQ(EC_OK, CallReportEvent(requests.back(), "snapshot_seed").first);
    }
    RequestContext audit_context("snapshot_audit");
    LocationsPerKey initial;
    ASSERT_EQ(EC_OK, indexer->GetLocationValues(&audit_context, {20000}, initial).ec);
    ASSERT_EQ(1u, initial.size());
    ASSERT_EQ(reporter_count, initial.front().size());
    std::map<std::string, int64_t> create_times;
    for (const CacheLocationConstPtr &location : initial.front()) {
        create_times.emplace(location->id(), location->create_time());
    }

    const std::string writer_host = "192.168.16.100:8080";
    proto::meta::ReportEventRequest stable = MakeSnapshotRequest(writer_host, {{9000000, "stable"}});
    stable.set_instance_id(instance);
    ASSERT_EQ(EC_OK, CallReportEvent(stable, "stable_seed").first);
    std::promise<void> start;
    const std::shared_future<void> gate = start.get_future().share();
    std::vector<std::future<std::pair<ErrorCode, proto::meta::ReportEventResponse>>> snapshots;
    for (size_t reporter = 0; reporter < reporter_count; ++reporter) {
        snapshots.push_back(std::async(std::launch::async, [&, reporter] {
            gate.wait();
            std::pair<ErrorCode, proto::meta::ReportEventResponse> result{EC_ERROR, {}};
            for (size_t round = 0; round < 3; ++round) {
                result = CallReportEvent(requests[reporter], "concurrent_snapshot");
                if (result.first != EC_OK) {
                    return result;
                }
            }
            return result;
        }));
    }
    std::future<ErrorCode> writer = std::async(std::launch::async, [&] {
        gate.wait();
        for (int64_t round = 0; round < 64; ++round) {
            proto::meta::ReportEventRequest request = MakeAddRequest(writer_host, 9100000 + round, "delta");
            request.set_instance_id(instance);
            if (round != 0) {
                proto::meta::EventItem *event = request.add_events();
                event->set_event_type(proto::meta::EVENT_BLOCK_DELETE);
                event->mutable_block_delete()->set_block_key(std::to_string(9100000 + round - 1));
                event->mutable_block_delete()->set_medium("mem");
                event->mutable_block_delete()->add_spec_names("tp0");
            }
            const std::pair<ErrorCode, proto::meta::ReportEventResponse> result =
                CallReportEvent(request, "concurrent_delta");
            if (result.first != EC_OK) {
                return result.first;
            }
        }
        return EC_OK;
    });
    std::future<ErrorCode> reader = std::async(std::launch::async, [&] {
        gate.wait();
        for (size_t round = 0; round < 128; ++round) {
            RequestContext context("concurrent_read");
            const std::pair<ErrorCode, std::vector<CacheManager::HostCacheMatch>> result =
                cache_manager_->GetHostCacheState(
                    &context, instance, CacheManager::QueryType::QT_PREFIX_MATCH, {9000000}, {}, 0, {});
            if (result.first != EC_OK || result.second.size() != 1 ||
                result.second.front().host_ip_port != writer_host) {
                return EC_ERROR;
            }
        }
        return EC_OK;
    });
    start.set_value();
    std::map<std::string, std::string> versions;
    for (size_t reporter = 0; reporter < reporter_count; ++reporter) {
        const std::pair<ErrorCode, proto::meta::ReportEventResponse> result = snapshots[reporter].get();
        ASSERT_EQ(EC_OK, result.first);
        ASSERT_FALSE(result.second.snapshot_required());
        versions.emplace(event_backend_->BuildLocationId("mem", hosts[reporter]),
                         result.second.committed_snapshot_version());
    }
    EXPECT_EQ(EC_OK, writer.get());
    EXPECT_EQ(EC_OK, reader.get());
    EXPECT_EQ(4162u, indexer->GetKeyCount());
    EXPECT_EQ(4610u, indexer->GetLocationCount());
    LocationsPerKey final;
    ASSERT_EQ(EC_OK, indexer->GetLocationValues(&audit_context, {20000, 9000000, 9100063}, final).ec);
    ASSERT_EQ(3u, final.size());
    ASSERT_EQ(reporter_count, final.front().size());
    for (const CacheLocationConstPtr &location : final.front()) {
        EXPECT_EQ(create_times.at(location->id()), location->create_time());
        ASSERT_EQ(1u, location->SpecCount());
        EXPECT_NE(std::string::npos, location->SpecUriString(0).find("s_v=" + versions.at(location->id())));
    }
    EXPECT_EQ(1u, final[1].size());
    EXPECT_EQ(1u, final[2].size());
}

} // namespace kv_cache_manager
