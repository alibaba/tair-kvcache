#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <unordered_set>

#include "src/master/common/request_context.h"
#include "src/master/common/unittest.h"
#include "src/master/config/instance_group.h"
#include "src/master/config/instance_info.h"
#include "src/master/config/meta_indexer_config.h"
#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/data_storage/data_storage_manager.h"
#include "src/master/data_storage/data_storage_uri.h"
#include "src/master/manager/free_busy.h"
#include "src/master/manager/meta_searcher.h"
#include "src/master/manager/schedule_plan_executor.h"
#include "src/master/meta/cache_location.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/meta_indexer_manager.h"
#include "src/master/meta/meta_local_backend.h"
#include "src/master/metrics/metrics_registry.h"
#include "stub.h"
using namespace kv_cache_manager;
namespace {
class SyncResultBackend : public MetaLocalBackend {
public:
    std::vector<ErrorCode> Upsert(RequestContext *request_context,
                                  const KeyTypeVec &keys,
                                  const CacheLocationMapVector &locations,
                                  const PropertyMapVector &properties,
                                  const std::vector<ErrorCode> &previous_error_codes) noexcept override {
        std::vector<ErrorCode> results = previous_error_codes;
        for (size_t i = 0; i < results.size(); ++i) {
            if (results[i] == EC_OK && (!admit_upserts || rejected_upsert_keys.count(keys[i]) != 0)) {
                results[i] = EC_TIMEOUT;
            }
        }
        return MetaLocalBackend::Upsert(request_context, keys, locations, properties, results);
    }

    std::vector<ErrorCode> ForceUpsert(RequestContext *request_context,
                                       const KeyTypeVec &keys,
                                       const CacheLocationMapVector &locations,
                                       const PropertyMapVector &properties) noexcept override {
        forced_upsert_keys.insert(forced_upsert_keys.end(), keys.begin(), keys.end());
        std::vector<ErrorCode> results(keys.size(), EC_OK);
        for (size_t i = 0; i < keys.size(); ++i) {
            if (rejected_force_upsert_keys.count(keys[i]) != 0) {
                results[i] = EC_TIMEOUT;
            }
        }
        return MetaLocalBackend::Upsert(request_context, keys, locations, properties, results);
    }

    bool Sync(const KeyTypeVec &keys) noexcept override {
        ++sync_calls;
        last_sync_keys = keys;
        return sync_ok;
    }
    bool admit_upserts = true;
    bool sync_ok = false;
    size_t sync_calls = 0;
    std::unordered_set<KeyType> rejected_upsert_keys;
    std::unordered_set<KeyType> rejected_force_upsert_keys;
    KeyVector last_sync_keys;
    KeyVector forced_upsert_keys;
};

std::atomic<bool> sync_entered{false};
std::atomic<bool> sync_completed{false};
std::atomic<bool> release_sync{true};
std::atomic<std::int64_t> sync_delay_ms{0};
std::atomic<std::size_t> sync_thread_hash{0};

// Only the deletion worker writes these entries; tests read them after its Future completes.
std::vector<std::string> physical_delete_warnings;
void CapturePhysicalDeleteWarnings(int level, const char *, int, const char *func, const char *format, ...) {
    if (level != Logger::LEVEL_WARN ||
        (std::string_view(func) != "DoLocationDelTask" && std::string_view(func) != "CompleteTargets")) {
        return;
    }
    char message[4096];
    va_list args;
    va_start(args, format);
    vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    physical_delete_warnings.emplace_back(message);
}

Stub *cas_refresh_stub = nullptr;
std::string location_to_refresh_during_cas;
MetaIndexer::LocationResult RefreshLocationBeforeRmw(void *obj,
                                                     RequestContext *context,
                                                     const KeyVector &keys,
                                                     const LocationIdsPerKey &location_ids,
                                                     const LocationModifierFunc &modifier,
                                                     bool adjust_reclaimed_key_count,
                                                     bool fill_missing_cache) {
    cas_refresh_stub->reset(ADDR(MetaIndexer, ReadModifyWriteLocation));
    MetaIndexer *indexer = static_cast<MetaIndexer *>(obj);
    const LocationModifierFunc refresh = [](const std::vector<ErrorCode> &errors,
                                            const LocationIdVector &,
                                            size_t,
                                            CacheLocationVector &locations,
                                            PropertyMap &) -> LocationModifierResult {
        EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, errors);
        auto writing = std::make_shared<CacheLocation>(*locations.front());
        writing->set_status(CLS_WRITING);
        locations.front() = std::move(writing);
        return {MA_OK, errors};
    };
    const MetaIndexer::LocationResult refreshed = indexer->ReadModifyWriteLocation(
        context, {keys.front()}, {{location_to_refresh_during_cas}}, refresh, true, false);
    EXPECT_EQ(EC_OK, refreshed.ec);
    return indexer->ReadModifyWriteLocation(
        context, keys, location_ids, modifier, adjust_reclaimed_key_count, fill_missing_cache);
}

bool MetaIndexer_Sync_stub(void *obj, const KeyVector &keys) noexcept {
    (void)obj;
    (void)keys;
    sync_thread_hash.store(std::hash<std::thread::id>{}(std::this_thread::get_id()), std::memory_order_relaxed);
    sync_entered.store(true, std::memory_order_release);
    while (!release_sync.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(sync_delay_ms.load(std::memory_order_relaxed)));
    sync_completed.store(true, std::memory_order_release);
    return true;
}

std::shared_ptr<MetaIndexer> MetaIndexerManager_GetMetaIndexer_throw_stub(void *obj, const std::string &instance_id) {
    (void)obj;
    (void)instance_id;
    throw std::runtime_error("injected GetMetaIndexer exception");
}

class RecordingDeleteBackend : public DataStorageBackend {
public:
    explicit RecordingDeleteBackend(const std::string &name = "gc_delete_backend",
                                    DataStorageType type = DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                    bool skip_missing = true)
        : DataStorageBackend(nullptr), skip_missing_(skip_missing) {
        config_.set_type(type);
        config_.set_global_unique_name(name);
        SetOpen(true);
        SetAvailable(true);
    }
    DataStorageType GetType() override { return config_.type(); }
    bool ShouldSkipConfirmedMissingBackendDelete() const override {
        ++policy_queries;
        return skip_missing_;
    }
    bool Available() override { return true; }
    bool Writable() override { return !read_only; }
    bool InReadOnlyMode() override {
        if (on_read_only_check) {
            on_read_only_check();
        }
        return read_only;
    }
    double GetStorageUsageRatio(const std::string &) const override { return 0.0; }
    const StorageConfig &GetStorageConfig() override { return config_; }
    ErrorCode DoOpen(const StorageConfig &, const std::string &) override { return EC_OK; }
    ErrorCode Close() override { return EC_OK; }
    std::vector<std::pair<ErrorCode, DataStorageUri>>
    Create(const std::vector<std::string> &, size_t, const std::string &, std::function<void()>) override {
        return {};
    }
    std::vector<ErrorCode>
    Delete(const std::vector<DataStorageUri> &uris, const std::string &, std::function<void()>) override {
        delete_batches.push_back(uris);
        if (throw_on_delete) {
            throw std::runtime_error("injected storage delete exception");
        }
        if (on_delete) {
            on_delete();
        }
        if (short_result) {
            return {};
        }
        std::vector<ErrorCode> results;
        for (const auto &uri : uris) {
            const auto it = delete_results_by_uri.find(uri.ToUriString());
            results.push_back(it == delete_results_by_uri.end() ? delete_result : it->second);
        }
        return results;
    }
    std::vector<bool> Exist(const std::vector<DataStorageUri> &uris) override {
        return std::vector<bool>(uris.size(), true);
    }
    std::vector<ErrorCode> Lock(const std::vector<DataStorageUri> &uris) override {
        return std::vector<ErrorCode>(uris.size(), EC_OK);
    }
    std::vector<ErrorCode> UnLock(const std::vector<DataStorageUri> &uris) override {
        return std::vector<ErrorCode>(uris.size(), EC_OK);
    }

    const bool skip_missing_;
    mutable size_t policy_queries{0};
    // Emulates a backend whose write path is down (meta-service unavailable):
    // reads keep working, but nothing can be allocated or reclaimed.
    bool read_only{false};
    std::function<void()> on_read_only_check;
    ErrorCode delete_result{EC_OK};
    bool throw_on_delete{false};
    bool short_result{false};
    std::function<void()> on_delete;
    std::map<std::string, ErrorCode> delete_results_by_uri;
    std::vector<std::vector<DataStorageUri>> delete_batches;
};

class SchedulePlanExecutorTestHelper {
public:
    static LocationSpec CreateLocationSpec(const std::string &name = "", const std::string &uri = "") {
        LocationSpec spec(name, uri);
        return spec;
    }

    static CacheLocationConstPtr CreateCacheLocation(DataStorageType type = DataStorageType::DATA_STORAGE_TYPE_NFS,
                                                     size_t spec_size = 1,
                                                     const std::vector<LocationSpec> &specs = {}) {
        return std::make_shared<CacheLocation>(type, spec_size, specs);
    }

    static std::vector<LocationSpec> CreateDefaultLocationSpecs() {
        LocationSpec spec = CreateLocationSpec();
        return {spec};
    }
};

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
} // namespace
class SchedulePlanExecutorTest : public TESTBASE {
public:
    void SetUp() override {
        metrics_registry_ = std::make_shared<MetricsRegistry>();
        meta_manager_ = std::make_shared<MetaIndexerManager>();
        data_storage_manager_ = std::make_shared<DataStorageManager>(metrics_registry_);
    }

    void TearDown() override {}

    std::shared_ptr<MetaStorageBackendConfig> ConstructMetaStorageBackendConfig() {
        auto meta_storage_backend_config = std::make_shared<MetaStorageBackendConfig>();
        std::string local_path = GetPrivateTestRuntimeDataPath() + "meta_local_backend_file_1";
        meta_storage_backend_config->SetStorageUri("file://" + local_path);
        std::error_code ec;
        bool exists = std::filesystem::exists(local_path, ec);
        EXPECT_FALSE(ec) << local_path; // false means correct
        if (exists) {
            std::remove(local_path.c_str());
        }
        return meta_storage_backend_config;
    }

    ErrorCode CreateMetaIndexer(const std::string &instance_id, const std::string &storage_type) {
        auto meta_indexer_config = std::make_shared<MetaIndexerConfig>();
        auto backend_config = ConstructMetaStorageBackendConfig();
        meta_indexer_config->meta_storage_backend_config_ = backend_config;
        meta_indexer_config->mutex_shard_num_ = 32;
        meta_indexer_config->max_key_count_ = 10000;
        return meta_manager_->CreateMetaIndexer(instance_id, meta_indexer_config, {}, nullptr);
    }

    ErrorCode CreateCachedMetaIndexer(const std::string &instance_id, const std::string &path) {
        std::filesystem::remove(path);
        auto backend_config = std::make_shared<MetaStorageBackendConfig>();
        backend_config->SetStorageType(META_CACHED_BACKEND_TYPE_STR);
        backend_config->SetStorageUri("file://" + path + "?persistent_type=dummy&cache_type=local");
        auto meta_indexer_config = std::make_shared<MetaIndexerConfig>();
        meta_indexer_config->meta_storage_backend_config_ = std::move(backend_config);
        meta_indexer_config->mutex_shard_num_ = 32;
        meta_indexer_config->max_key_count_ = 10000;
        return meta_manager_->CreateMetaIndexer(instance_id, meta_indexer_config, {}, nullptr);
    }

    static void WaitForCachedMetaIndexerRunning(const std::shared_ptr<MetaIndexer> &indexer) {
        ASSERT_TRUE(indexer);
        for (int i = 0; i < 100; ++i) {
            if (indexer->backend_manager_->GetRecoverState() == MetaStorageBackendManager::RecoverState::kRunning) {
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        FAIL() << "cached metadata recovery did not finish in time";
    }

    ErrorCode CreateDataStorage() {
        auto nfs_storage_spec = std::make_shared<NfsStorageSpec>();
        nfs_storage_spec->set_root_path("/mnt/nfs");
        nfs_storage_spec->set_key_count_per_file(5);

        StorageConfig nfs_storage_config;
        nfs_storage_config.set_type(DataStorageType::DATA_STORAGE_TYPE_NFS);
        nfs_storage_config.set_global_unique_name("nfs_01");
        nfs_storage_config.set_storage_spec(nfs_storage_spec);
        auto request_context = std::make_shared<RequestContext>("test_trace_id");
        return data_storage_manager_->RegisterStorage(request_context.get(), "nfs_01", nfs_storage_config);
    }

    std::shared_ptr<EventReportBackend> CreateEventReportStorage(const std::string &name) {
        auto spec = std::make_shared<EventReportStorageSpec>();
        spec->set_snapshot_min_interval_ms(0);
        spec->set_heartbeat_timeout_ms(60000);
        spec->set_cleanup_grace_ms(60000);
        StorageConfig config(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, name, spec);
        RequestContext context("create_event_report_storage");
        EXPECT_EQ(EC_OK, data_storage_manager_->RegisterStorage(&context, name, config));
        return std::dynamic_pointer_cast<EventReportBackend>(data_storage_manager_->GetDataStorageBackend(name));
    }
    // 注册一个 Dummy storage（基于文件系统），供 copy 任务做真实文件复制
    bool CreateDummyStorage(const std::string &name, const std::string &root) {
        auto spec = std::make_shared<DummyStorageSpec>();
        spec->set_root_path(root);
        spec->set_key_count_per_file(1);
        StorageConfig config;
        config.set_type(DataStorageType::DATA_STORAGE_TYPE_DUMMY);
        config.set_global_unique_name(name);
        config.set_storage_spec(spec);
        auto request_context = std::make_shared<RequestContext>("test_trace_id");
        return data_storage_manager_->RegisterStorage(request_context.get(), name, config) == ErrorCode::EC_OK;
    }
    static DataStorageUri MakeUri(const std::string &path) {
        DataStorageUri uri;
        uri.SetProtocol("dummy");
        uri.SetPath(path);
        return uri;
    }
    std::shared_ptr<MetaIndexerManager> meta_manager_;
    std::shared_ptr<DataStorageManager> data_storage_manager_;
    std::shared_ptr<MetricsRegistry> metrics_registry_;
    const std::string kTestInstanceName = "test_instance";
};

class BackendGcDeleteTest : public SchedulePlanExecutorTest {
public:
    void SetUp() override {
        SchedulePlanExecutorTest::SetUp();
        ASSERT_EQ(EC_OK, CreateMetaIndexer(kTestInstanceName, "local"));
        indexer = meta_manager_->GetMetaIndexer(kTestInstanceName);
        searcher = std::make_unique<MetaSearcher>(indexer);
        executor = std::make_unique<SchedulePlanExecutor>(1, meta_manager_, data_storage_manager_, metrics_registry_);
    }

    std::shared_ptr<RecordingDeleteBackend>
    AddBackend(const std::string &name, DataStorageType type, bool skip_missing = false) {
        auto backend = std::make_shared<RecordingDeleteBackend>(name, type, skip_missing);
        data_storage_manager_->storage_map_[name] = backend;
        return backend;
    }

    void SetLocation(int64_t key,
                     const std::string &id,
                     DataStorageType type,
                     const std::vector<std::string> &uris,
                     CacheLocationStatus status = CLS_SERVING) {
        std::vector<LocationSpec> specs;
        for (size_t i = 0; i < uris.size(); ++i) {
            specs.emplace_back("tp" + std::to_string(i), uris[i]);
        }
        std::vector<ErrorCode> results;
        ASSERT_EQ(EC_OK, searcher->BatchReplaceLocationSpecs(&context, {key}, {{{id, type, status, specs}}}, results));
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), results);
    }

    CacheLocationMap Locations(int64_t key) {
        CacheLocationMapVector maps;
        EXPECT_EQ(EC_OK, searcher->BatchGetLocation(&context, {key}, {}, maps));
        return maps.empty() ? CacheLocationMap{} : maps.front();
    }

    CacheLocationDelRequest
    Request(int64_t key, const std::vector<std::string> &ids, const std::set<std::string> &missing) {
        const auto locations = Locations(key);
        std::vector<std::string> expected;
        for (const auto &id : ids) {
            expected.push_back(locations.at(id)->ToJsonString());
        }
        return CacheLocationDelRequest{
            .instance_id = kTestInstanceName,
            .block_keys = {key},
            .location_ids = {ids},
            .expected_location_values = {expected},
            .authoritative_read = true,
            .confirmed_missing_uris = missing,
        };
    }

    PlanExecuteResult Run(const CacheLocationDelRequest &request) {
        auto submitted = executor->SubmitAsync(request);
        EXPECT_TRUE(submitted.accepted);
        return submitted.future.get();
    }

    std::vector<std::string> DeletedUris(const RecordingDeleteBackend &backend) {
        std::vector<std::string> uris;
        for (const auto &batch : backend.delete_batches) {
            for (const auto &uri : batch) {
                uris.push_back(uri.ToUriString());
            }
        }
        return uris;
    }

    RequestContext context{"gc_delete_test"};
    std::shared_ptr<MetaIndexer> indexer;
    std::unique_ptr<MetaSearcher> searcher;
    std::unique_ptr<SchedulePlanExecutor> executor;
};

TEST_F(BackendGcDeleteTest, DeferredPruneRejectsStaleGenerationBeforeMetadataAdmission) {
    const auto type = DataStorageType::DATA_STORAGE_TYPE_NFS;
    auto backend = AddBackend("files", type);
    SetLocation(1, "prune", type, {"nfs://files/1"});
    auto request = Request(1, {"prune"}, {});
    request.deferred_prune_generation = executor->Deletes().Generation();

    executor->DrainDeferredPrunes();
    executor->Deletes().SetPaused(false);

    EXPECT_EQ(EC_SERVICE_NOT_LEADER, Run(request).status);
    EXPECT_EQ(CLS_SERVING, Locations(1).at("prune")->status());
    EXPECT_TRUE(DeletedUris(*backend).empty());
}

TEST_F(BackendGcDeleteTest, AdmittedDeferredPruneRejectsStaleGenerationBeforeRelease) {
    const auto type = DataStorageType::DATA_STORAGE_TYPE_NFS;
    auto backend = AddBackend("files", type);
    SetLocation(1, "prune", type, {"nfs://files/1"});
    auto request = Request(1, {"prune"}, {});
    request.deferred_prune_generation = executor->Deletes().Generation();
    auto admitted = executor->PrepareDeleteTask(request);
    ASSERT_EQ(EC_OK, admitted.result.status);
    ASSERT_TRUE(admitted.needs_physical_delete);

    executor->DrainDeferredPrunes();
    executor->Deletes().SetPaused(false);

    EXPECT_EQ(EC_SERVICE_NOT_LEADER, executor->DoLocationDelTask(admitted.actual_task, admitted.indexer).status);
    EXPECT_EQ(CLS_DELETING, Locations(1).at("prune")->status());
    EXPECT_TRUE(DeletedUris(*backend).empty());
}

TEST_F(BackendGcDeleteTest, DemotionDrainsInFlightDeferredPrune) {
    const auto type = DataStorageType::DATA_STORAGE_TYPE_NFS;
    auto backend = AddBackend("files", type);
    SetLocation(1, "prune", type, {"nfs://files/1"});
    auto request = Request(1, {"prune"}, {});
    request.deferred_prune_generation = executor->Deletes().Generation();
    std::promise<void> entered_delete;
    auto entered = entered_delete.get_future();
    std::promise<void> resume_delete;
    auto resume = resume_delete.get_future();
    backend->on_delete = [&]() {
        entered_delete.set_value();
        resume.wait();
    };
    auto submitted = executor->SubmitAsync(request);
    ASSERT_TRUE(submitted.accepted);
    const bool entered_before_drain = entered.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
    auto drain = std::async(std::launch::async, [&]() { executor->DrainDeferredPrunes(); });
    EXPECT_TRUE(entered_before_drain);
    EXPECT_EQ(std::future_status::timeout, drain.wait_for(std::chrono::milliseconds(50)));
    resume_delete.set_value();
    drain.get();
    EXPECT_EQ(EC_OK, submitted.future.get().status);
    EXPECT_EQ((std::vector<std::string>{"nfs://files/1"}), DeletedUris(*backend));
}

TEST_F(BackendGcDeleteTest, CachedTrimRequiresMatchingUnaliasedAndConfirmedPrimaryRows) {
    struct TrimPrimary : MetaLocalBackend {
        std::vector<ErrorCode> Upsert(RequestContext *ctx,
                                      const KeyTypeVec &keys,
                                      const CacheLocationMapVector &locations,
                                      const PropertyMapVector &properties) noexcept override {
            if (drop_upsert) {
                return std::vector<ErrorCode>(keys.size(), EC_OK);
            }
            return MetaLocalBackend::Upsert(ctx, keys, locations, properties);
        }
        bool drop_upsert = false;
    };
    const auto config = std::make_shared<MetaStorageBackendConfig>(META_LOCAL_BACKEND_TYPE_STR);
    auto primary = std::make_unique<TrimPrimary>();
    auto *persistent = primary.get();
    auto hot = std::make_unique<MetaLocalBackend>();
    ASSERT_EQ(EC_OK, primary->Init(kTestInstanceName, config));
    ASSERT_EQ(EC_OK, primary->Open());
    ASSERT_EQ(EC_OK, hot->Init(kTestInstanceName, config));
    ASSERT_EQ(EC_OK, hot->Open());
    auto &manager = *indexer->backend_manager_;
    manager.persistent_backend_->Close();
    manager.persistent_backend_ = std::move(primary);
    manager.cache_backend_ = std::move(hot);
    manager.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);

    const auto storage_type = DataStorageType::DATA_STORAGE_TYPE_NFS;
    auto backend = AddBackend("files", storage_type);
    const auto rows = [storage_type](const std::string &source_uri,
                                     const std::string &target_uri,
                                     CacheLocationStatus target_status) {
        return CacheLocationMap{
            {"source",
             std::make_shared<CacheLocation>(
                 "source", CLS_SERVING, storage_type, 1, std::vector<LocationSpec>{{"tp0", source_uri}})},
            {"target",
             std::make_shared<CacheLocation>(
                 "target", target_status, storage_type, 1, std::vector<LocationSpec>{{"tp0", target_uri}})}};
    };
    const std::string old_uri = "nfs://files/old?size=4";
    const std::string new_uri = "nfs://files/new?size=4";
    const auto before = rows(old_uri, new_uri, CLS_WRITING);
    const auto after = rows(new_uri, old_uri, CLS_DELETING);
    const auto aliased = rows(new_uri, new_uri, CLS_WRITING);
    struct Scenario {
        const char *name;
        const CacheLocationMap &hot_rows;
        const CacheLocationMap &primary_rows;
        bool drop_upsert;
        bool should_delete;
    };
    const std::vector<Scenario> scenarios{{"hot ahead", after, before, false, false},
                                          {"hot behind", before, after, false, false},
                                          {"primary alias", aliased, aliased, false, false},
                                          {"lost status write", before, before, true, false},
                                          {"verified target", before, before, false, true}};
    int64_t key = 40;
    for (const auto &scenario : scenarios) {
        SCOPED_TRACE(scenario.name);
        ++key;
        persistent->drop_upsert = scenario.drop_upsert;
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, persistent->Put(&context, {key}, {scenario.primary_rows}, {{}}));
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
                  manager.cache_backend_->Put(&context, {key}, {scenario.hot_rows}, {{}}));
        const auto &target = scenario.hot_rows.at("target");
        CacheLocationDelRequest request{kTestInstanceName, {key}, {{"target"}}};
        DeleteDemand demand;
        demand.Add(executor->Deletes().Describe(*target, kTestInstanceName.size(), DeleteSource::Trim, {}, demand));
        request.reservation = executor->Deletes().TryReserve(DeleteSource::Trim, demand);
        ASSERT_NE(nullptr, request.reservation);
        request.free_busy = request.reservation->protocol;
        SchedulePlanExecutor::TrimBatch batch{indexer, {{{"target", target}}}};
        const auto result = executor->SubmitLocationDelete(request, ScheduleTaskClass::kSystem, &batch).get();
        CacheLocationMapVector stored;
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, persistent->GetLocations(&context, {key}, stored));
        EXPECT_TRUE(stored[0].at("source")->Equals(*scenario.primary_rows.at("source")));
        if (scenario.should_delete) {
            EXPECT_EQ(EC_OK, result.status) << result.error_message;
            EXPECT_EQ((std::vector<std::string>{new_uri}), DeletedUris(*backend));
            EXPECT_EQ(0u, stored[0].count("target"));
        } else {
            EXPECT_NE(EC_OK, result.status);
            EXPECT_TRUE(DeletedUris(*backend).empty());
            EXPECT_TRUE(stored[0].at("target")->Equals(*scenario.primary_rows.at("target")));
        }
    }
}

TEST_F(BackendGcDeleteTest, CachedDeleteRejectsPrimarySwapAfterPreflight) {
    const auto config = std::make_shared<MetaStorageBackendConfig>(META_LOCAL_BACKEND_TYPE_STR);
    auto primary = std::make_unique<MetaLocalBackend>();
    auto *persistent = primary.get();
    auto hot = std::make_unique<MetaLocalBackend>();
    ASSERT_EQ(EC_OK, primary->Init(kTestInstanceName, config));
    ASSERT_EQ(EC_OK, primary->Open());
    ASSERT_EQ(EC_OK, hot->Init(kTestInstanceName, config));
    ASSERT_EQ(EC_OK, hot->Open());
    auto &manager = *indexer->backend_manager_;
    manager.persistent_backend_->Close();
    manager.persistent_backend_ = std::move(primary);
    manager.cache_backend_ = std::move(hot);
    manager.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);

    const auto storage_type = DataStorageType::DATA_STORAGE_TYPE_NFS;
    const auto backend = AddBackend("files", storage_type);
    const auto row = [storage_type](const std::string &id, CacheLocationStatus status, const std::string &uri) {
        return std::make_shared<CacheLocation>(id, status, storage_type, 1, std::vector<LocationSpec>{{"tp0", uri}});
    };
    const std::string old_uri = "nfs://files/old?size=4";
    const std::string new_uri = "nfs://files/new?size=4";
    const CacheLocationMap before{{"source", row("source", CLS_SERVING, old_uri)},
                                  {"target", row("target", CLS_WRITING, new_uri)}};
    const CacheLocationMap after{{"source", row("source", CLS_SERVING, new_uri)},
                                 {"target", row("target", CLS_DELETING, old_uri)}};
    for (bool explicit_remove : {false, true}) {
        SCOPED_TRACE(explicit_remove ? "RemoveCache" : "deferred prune");
        const int64_t key = explicit_remove ? 51 : 50;
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, persistent->Put(&context, {key}, {before}, {{}}));
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager.cache_backend_->Put(&context, {key}, {before}, {{}}));
        size_t snapshots = 0;
        executor->SetCopyFenceSnapshotReader([&](const std::string &instance, const KeyVector &keys) {
            ++snapshots;
            EXPECT_EQ(kTestInstanceName, instance);
            EXPECT_EQ(KeyVector{key}, keys);
            EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, persistent->Upsert(&context, keys, {after}, {{}}));
            return CopyLocationFenceSnapshot{};
        });
        if (explicit_remove) {
            ErrorCode admission_ec = EC_OK;
            const auto result = executor->Submit(CacheMetaDelRequest{kTestInstanceName, {key}}, &admission_ec).get();
            EXPECT_NE(EC_OK, admission_ec);
            EXPECT_NE(EC_OK, result.status);
        } else {
            EXPECT_NE(EC_OK, Run(Request(key, {"source"}, {})).status);
        }
        EXPECT_EQ(1u, snapshots);
        EXPECT_TRUE(DeletedUris(*backend).empty());
        CacheLocationMapVector stored;
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, persistent->GetLocations(&context, {key}, stored));
        const auto hot_rows = Locations(key);
        for (const auto &[id, expected] : after) {
            EXPECT_TRUE(stored[0].at(id)->Equals(*expected));
            EXPECT_TRUE(hot_rows.at(id)->Equals(*before.at(id)));
        }
        executor->SetCopyFenceSnapshotReader({});
    }
}

TEST_F(BackendGcDeleteTest, DeleteAdmissionSnapshotsFencesOnceAndKeepsExpectedRowsAligned) {
    const auto type = DataStorageType::DATA_STORAGE_TYPE_NFS;
    const auto backend = AddBackend("files", type);
    SetLocation(11, "protected", type, {"nfs://files/protected-11"});
    SetLocation(12, "protected", type, {"nfs://files/protected-12"});
    SetLocation(12, "allowed", type, {"nfs://files/allowed"});
    auto request = Request(11, {"protected"}, {});
    const auto second = Request(12, {"protected", "allowed"}, {});
    request.block_keys.push_back(12);
    request.location_ids.push_back(second.location_ids.front());
    request.expected_location_values.push_back(second.expected_location_values.front());
    size_t snapshots = 0;
    executor->SetCopyFenceSnapshotReader([&](const std::string &instance_id, const KeyVector &keys) {
        ++snapshots;
        EXPECT_EQ(kTestInstanceName, instance_id);
        EXPECT_EQ((KeyVector{11, 12}), keys);
        return CopyLocationFenceSnapshot{{11, {.source_id = "protected"}}, {12, {.target_id = "protected"}}};
    });

    EXPECT_EQ(EC_OK, Run(request).status);
    EXPECT_EQ(1u, snapshots);
    EXPECT_EQ((std::vector<std::string>{"nfs://files/allowed"}), DeletedUris(*backend));
    EXPECT_EQ(1u, Locations(11).count("protected"));
    EXPECT_EQ(1u, Locations(12).count("protected"));
    EXPECT_EQ(0u, Locations(12).count("allowed"));
}

TEST(ActiveDeleteTrackerTest, PreparingNeverRejectsAnotherCasAndOnlyTheWinnerStaysActive) {
    ActiveDeleteTracker tracker;
    using Batch = std::vector<std::vector<MetaSearcher::LocationCASTask>>;
    KeyVector keys{7};
    Batch tasks{{{"a", CLS_SERVING, CLS_DELETING}, {"b", CLS_WRITING, CLS_DELETING}}};
    {
        ActiveDeleteTracker::Lease first(tracker, "instance"), second(tracker, "instance");
        EXPECT_EQ(0u, first.Acquire(keys, tasks));
        EXPECT_EQ(0u, second.Acquire(keys, tasks));
        first.RetainSuccessful({{EC_MISMATCH, EC_OK}});
        EXPECT_TRUE(tracker.Active("instance", 7, "a"));
        EXPECT_TRUE(tracker.Active("instance", 7, "b"));
        EXPECT_FALSE(tracker.Active("other", 7, "a"));
        second.RetainSuccessful({{EC_OK, EC_MISMATCH}});
        ActiveDeleteTracker::Lease replay(tracker, "instance");
        KeyVector replay_keys{7, 8};
        Batch replay_tasks{{{"a", CLS_DELETING, CLS_DELETING}, {"b", CLS_DELETING, CLS_DELETING}},
                           {{"a", CLS_DELETING, CLS_DELETING}}};
        EXPECT_EQ(2u, replay.Acquire(replay_keys, replay_tasks));
        EXPECT_EQ(KeyVector{8}, replay_keys);
        EXPECT_TRUE(tracker.Active("instance", 8, "a"));
    }
    EXPECT_FALSE(tracker.Active("instance", 7, "a"));
    EXPECT_FALSE(tracker.Active("instance", 7, "b"));
    EXPECT_FALSE(tracker.Active("instance", 8, "a"));
}

TEST(ActiveDeleteTrackerTest, EmptyRowsAndIdsDoNotAliasAnUnusedSlot) {
    ActiveDeleteTracker tracker;
    using Batch = std::vector<std::vector<MetaSearcher::LocationCASTask>>;
    KeyVector keys{7};
    {
        ActiveDeleteTracker::Lease empty(tracker, "instance");
        Batch rows(1);
        EXPECT_EQ(0u, empty.Acquire(keys, rows));
        EXPECT_FALSE(tracker.HasActiveDeletes("instance"));
    }
    {
        ActiveDeleteTracker::Lease lease(tracker, "instance");
        Batch tasks{{{"", CLS_DELETING, CLS_DELETING}, {"second", CLS_WRITING, CLS_DELETING}}};
        EXPECT_EQ(0u, lease.Acquire(keys, tasks));
        EXPECT_TRUE(tracker.HasActiveDeletes("instance"));
        EXPECT_FALSE(tracker.HasActiveDeletes("other"));
        lease.RetainSuccessful({{EC_OK, EC_MISMATCH}});
        EXPECT_TRUE(tracker.Active("instance", 7, ""));
        EXPECT_FALSE(tracker.Active("instance", 7, "second"));
    }
    EXPECT_FALSE(tracker.HasActiveDeletes("instance"));
}

TEST(ActiveDeleteTrackerTest, RecreatedReplicaStaysActiveWhenAnEarlierBatchFinishes) {
    ActiveDeleteTracker tracker;
    KeyVector keys{7};
    std::vector<std::vector<MetaSearcher::LocationCASTask>> tasks{{{"a", CLS_SERVING, CLS_DELETING}}};
    auto old = std::make_unique<ActiveDeleteTracker::Lease>(tracker, "instance");
    old->Acquire(keys, tasks);
    old->RetainSuccessful({{EC_OK}});
    // CAD has finished for this replica, while a sibling storage batch is still retrying.
    ActiveDeleteTracker::Lease next(tracker, "instance");
    EXPECT_EQ(0u, next.Acquire(keys, tasks));
    next.RetainSuccessful({{EC_OK}});
    old.reset();
    EXPECT_TRUE(tracker.Active("instance", 7, "a"));
    tasks[0][0].old_status = CLS_DELETING;
    ActiveDeleteTracker::Lease replay(tracker, "instance");
    EXPECT_EQ(1u, replay.Acquire(keys, tasks));
}

TEST_F(BackendGcDeleteTest, TrimAndRemoveSkipOnlyTheInFlightReplica) {
    const auto type = DataStorageType::DATA_STORAGE_TYPE_DUMMY;
    auto backend = AddBackend("files", type);
    SetLocation(1, "active", type, {"dummy://files/1?size=8"});
    auto admitted = executor->PrepareDeleteTask(Request(1, {"active"}, {}));
    ASSERT_TRUE(admitted.needs_physical_delete);
    ASSERT_TRUE(executor->IsLocationDeleteActive(kTestInstanceName, 1, "active"));
    SetLocation(1, "trim", type, {"dummy://files/2?size=8"});
    CacheMetaDelRequest page{kTestInstanceName, {1}};
    auto check_partial = [](std::future<PlanExecuteResult> f) {
        const auto result = f.get();
        EXPECT_EQ(EC_PARTIAL_OK, result.status);
        EXPECT_TRUE(result.error_logged);
        return true;
    };
    ASSERT_EQ(EC_OK,
              executor->SubmitTrimPage(&context, page, indexer, executor->Deletes().Generation(), check_partial));
    EXPECT_EQ(EC_PARTIAL_OK, executor->Submit(page).get().status);
    SetLocation(1, "remove", type, {"dummy://files/3?size=8"});
    EXPECT_EQ(EC_PARTIAL_OK, executor->Submit(page).get().status);
    EXPECT_EQ(1u, Locations(1).size());
    EXPECT_EQ(CLS_DELETING, Locations(1).at("active")->status());
    admitted.lease.reset();
    EXPECT_EQ(EC_OK, executor->Submit(page).get().status);
    EXPECT_THAT(DeletedUris(*backend),
                UnorderedElementsAre("dummy://files/1?size=8", "dummy://files/2?size=8", "dummy://files/3?size=8"));
}

TEST_F(BackendGcDeleteTest, UnreservedLocationDeletesKeepTheirOwnLifecycle) {
    const auto type = DataStorageType::DATA_STORAGE_TYPE_DUMMY;
    auto backend = AddBackend("files", type);
    SetLocation(1, "pending", type, {"dummy://files/1?size=8"}, CLS_WRITING);
    SetLocation(1, "live", type, {"dummy://files/2?size=8"});
    SetLocation(1, "deleting", type, {"dummy://files/3?size=8"}, CLS_DELETING);
    CacheLocationDelRequest request{kTestInstanceName, {1}, {{"pending", "deleting"}}};
    executor->Deletes().SetPaused(true);
    EXPECT_EQ(EC_OK, executor->Submit(request).get().status);
    EXPECT_THAT(DeletedUris(*backend), UnorderedElementsAre("dummy://files/1?size=8"));
    const auto remaining = Locations(1);
    ASSERT_EQ(2u, remaining.size());
    EXPECT_EQ(CLS_SERVING, remaining.at("live")->status());
    EXPECT_EQ(CLS_DELETING, remaining.at("deleting")->status());
    EXPECT_FALSE(executor->IsLocationDeleteActive(kTestInstanceName, 1, "pending"));

    auto cleanup = executor->SubmitAsync(Request(1, {"live"}, {}));
    ASSERT_TRUE(cleanup.accepted);
    EXPECT_EQ(EC_OK, cleanup.future.get().status);
    EXPECT_EQ(0u, Locations(1).count("live"));
}

TEST_F(BackendGcDeleteTest, OnlineDeletesCaptureGenerationBeforeQueueDelayAndCad) {
    const auto type = DataStorageType::DATA_STORAGE_TYPE_DUMMY;
    auto backend = AddBackend("files", type);
    SetLocation(1, "live", type, {"dummy://files/1?size=8"});
    auto request = Request(1, {"live"}, {});
    auto &admission = executor->Deletes();
    request.demand.Add(
        admission.Describe(*Locations(1).at("live"), kTestInstanceName.size(), DeleteSource::GC, {}, request.demand));
    request.reservation = admission.TryReserve(DeleteSource::GC, request.demand);
    ASSERT_TRUE(request.reservation);
    std::promise<void> release;
    auto wait = release.get_future().share();
    ASSERT_TRUE(executor->SubmitTask([wait] { wait.wait(); }));
    EXPECT_TRUE(executor->SubmitNonBlocking(CacheMetaDelRequest{kTestInstanceName, {1}}, ScheduleTaskClass::kSystem));
    auto queued = executor->SubmitAsync(request);
    admission.SetPaused(true);
    CacheMetaDelRequest remove{kTestInstanceName, {1}};
    EXPECT_FALSE(executor->SubmitNonBlocking(remove, ScheduleTaskClass::kSystem));
    EXPECT_FALSE(executor->SubmitAsync(remove).accepted);
    EXPECT_EQ(EC_SERVICE_NOT_LEADER, executor->Submit(remove).get().status);
    admission.SetPaused(false);
    release.set_value();
    ASSERT_TRUE(queued.accepted);
    EXPECT_EQ(EC_SERVICE_NOT_LEADER, queued.future.get().status);
    ASSERT_EQ(CLS_SERVING, Locations(1).at("live")->status());
    request.reservation = admission.TryReserve(DeleteSource::GC, request.demand);
    ASSERT_TRUE(request.reservation);
    request.delay = std::chrono::milliseconds(40);
    auto delayed = executor->Submit(request);
    admission.SetPaused(true);
    admission.SetPaused(false);
    EXPECT_EQ(EC_SERVICE_NOT_LEADER, delayed.get().status);
    EXPECT_TRUE(backend->delete_batches.empty());
    EXPECT_FALSE(executor->IsLocationDeleteActive(kTestInstanceName, 1, "live"));
    backend->on_delete = [&] { admission.SetPaused(true); };
    EXPECT_EQ(EC_SERVICE_NOT_LEADER, executor->Submit(CacheMetaDelRequest{kTestInstanceName, {1}}).get().status);
    EXPECT_EQ(CLS_DELETING, Locations(1).at("live")->status());
}

TEST_F(BackendGcDeleteTest, ExplicitGenerationLocationDeleteIsFencedOnPause) {
    const auto type = DataStorageType::DATA_STORAGE_TYPE_DUMMY;
    auto backend = AddBackend("files", type);
    SetLocation(1, "loc_a", type, {"dummy://files/1?size=8"}, CLS_WRITING);
    SetLocation(2, "loc_b", type, {"dummy://files/2?size=8"}, CLS_WRITING);

    const uint64_t gen = executor->Deletes().Generation();
    CacheLocationDelRequest sync_req{kTestInstanceName, {1}, {{"loc_a"}}};
    sync_req.generation = gen;
    CacheLocationDelRequest async_req{kTestInstanceName, {2}, {{"loc_b"}}};
    async_req.generation = gen;

    executor->Deletes().SetPaused(true);
    EXPECT_EQ(EC_SERVICE_NOT_LEADER, executor->Submit(sync_req).get().status);
    EXPECT_FALSE(executor->SubmitNonBlocking(async_req, ScheduleTaskClass::kSystem));
    EXPECT_TRUE(DeletedUris(*backend).empty());
    EXPECT_EQ(CLS_WRITING, Locations(1).at("loc_a")->status());
    EXPECT_EQ(CLS_WRITING, Locations(2).at("loc_b")->status());
}

TEST_F(BackendGcDeleteTest, CancelPendingDeletesAndDrainEvictsQueuedAndRespectsTimeout) {
    using namespace std::chrono_literals;
    const auto type = DataStorageType::DATA_STORAGE_TYPE_DUMMY;
    auto backend = AddBackend("files", type);
    SetLocation(1, "active_loc", type, {"dummy://files/1?size=8"});
    SetLocation(2, "delayed_loc", type, {"dummy://files/2?size=8"});

    std::promise<void> entered_delete;
    auto entered = entered_delete.get_future();
    std::promise<void> release_delete;
    auto release = release_delete.get_future().share();
    backend->on_delete = [&]() {
        entered_delete.set_value();
        release.wait();
    };

    const uint64_t gen = executor->Deletes().Generation();
    CacheLocationDelRequest active_req{kTestInstanceName, {1}, {{"active_loc"}}};
    active_req.generation = gen;
    auto active_future = executor->Submit(active_req);
    ASSERT_EQ(std::future_status::ready, entered.wait_for(2s));

    CacheLocationDelRequest delayed_req{kTestInstanceName, {2}, {{"delayed_loc"}}, std::chrono::seconds(30)};
    delayed_req.generation = gen;
    auto delayed_future = executor->Submit(delayed_req);

    // Bounded drain must time out while the active generation-scoped delete is still running,
    // while immediately cancelling and evicting the 30s delayed task.
    EXPECT_FALSE(executor->CancelPendingDeletesAndDrain(50ms));
    ASSERT_EQ(std::future_status::ready, delayed_future.wait_for(1s));
    EXPECT_EQ(EC_SERVICE_NOT_LEADER, delayed_future.get().status);
    EXPECT_FALSE(executor->IsLocationDeleteActive(kTestInstanceName, 2, "delayed_loc"));

    // Once the active worker finishes, CancelPendingDeletesAndDrain returns true promptly.
    release_delete.set_value();
    EXPECT_TRUE(executor->CancelPendingDeletesAndDrain(2s));
    ASSERT_EQ(std::future_status::ready, active_future.wait_for(1s));
    EXPECT_EQ(EC_SERVICE_NOT_LEADER, active_future.get().status);
    EXPECT_FALSE(executor->HasActiveDeletes(kTestInstanceName));
}

class RemoveCacheAdmissionTest : public BackendGcDeleteTest {
public:
    uint64_t FailedRequests(const char *reason) const {
        return metrics_registry_->GetCounter("delete_admission.failed_requests", {{"reason", reason}}).Get();
    }

    uint64_t FailedKeys(const char *reason) const {
        return metrics_registry_->GetCounter("delete_admission.failed_keys", {{"reason", reason}}).Get();
    }

    struct Reply {
        using Result = std::pair<ErrorCode, std::future<PlanExecuteResult>>;
        std::promise<Result> promise;
        std::future<Result> result = promise.get_future();
        std::atomic<int> calls{0};
    };

    void SubmitRemove(KeyType key, const std::shared_ptr<Reply> &reply) {
        executor->SubmitRemoveCache(CacheMetaDelRequest{kTestInstanceName, {key}},
                                    [reply](ErrorCode ec, std::future<PlanExecuteResult> physical) {
                                        if (reply->calls.fetch_add(1) == 0) {
                                            reply->promise.set_value({ec, std::move(physical)});
                                        } else {
                                            ADD_FAILURE() << "RemoveCache admission completed twice";
                                        }
                                    });
    }

    struct GatedBackend : MetaLocalBackend {
        bool Sync(const KeyTypeVec &keys) noexcept override {
            // The persistent-primary path drains prior writes before CAS.
            // A memory primary only needs the final barrier.
            if (keys.size() != 1 || keys.front() != 1 || ++calls != gate_at) {
                return true;
            }
            entered.set_value();
            return released.wait_for(std::chrono::seconds(10)) == std::future_status::ready && released.get();
        }
        int gate_at = 2;
        std::atomic<int> calls{0};
        std::promise<void> entered;
        std::promise<bool> release;
        std::future<bool> released = release.get_future();
    };

    void InstallGatedPrimary(GatedBackend *&gate, int gate_at, bool memory_primary = false) {
        auto persistent = std::make_unique<GatedBackend>();
        gate = persistent.get();
        ASSERT_EQ(EC_OK, persistent->Init(kTestInstanceName, std::make_shared<MetaStorageBackendConfig>()));
        ASSERT_EQ(EC_OK, persistent->Open());
        auto &manager = *indexer->backend_manager_;
        manager.cache_backend_.reset(static_cast<MetaLocalBackend *>(manager.persistent_backend_.release()));
        manager.persistent_backend_ = std::move(persistent);
        manager.memory_primary_ = memory_primary;
        gate->gate_at = gate_at;
        manager.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);
    }

    void CheckConcurrentWrite(KeyType written_key) {
        using namespace std::chrono_literals;
        const auto type = DataStorageType::DATA_STORAGE_TYPE_DUMMY;
        const auto backend = AddBackend("files", type);
        GatedBackend *gate = nullptr;
        ASSERT_NO_FATAL_FAILURE(InstallGatedPrimary(gate, 0));
        SetLocation(1, "live", type, {"dummy://files/old?size=8"});
        gate->calls = 0;
        gate->gate_at = 1;
        auto entered = gate->entered.get_future();
        auto reply = std::make_shared<Reply>();
        SubmitRemove(1, reply);
        ASSERT_EQ(std::future_status::ready, entered.wait_for(2s));
        SetLocation(written_key, "live", type, {"dummy://files/new?size=8"});
        gate->release.set_value(true);
        ASSERT_EQ(std::future_status::ready, reply->result.wait_for(2s));
        auto [ec, physical] = reply->result.get();
        const bool conflict = written_key == 1;
        EXPECT_EQ(conflict ? EC_ERROR : EC_OK, ec);
        ASSERT_TRUE(physical.valid());
        ASSERT_EQ(std::future_status::ready, physical.wait_for(2s));
        EXPECT_EQ(ec, physical.get().status);
        EXPECT_EQ(conflict ? 1u : 0u, FailedKeys("key_conflict"));
        EXPECT_EQ(conflict ? 1u : 0u, FailedRequests("key_conflict"));
        EXPECT_EQ(0u, FailedRequests("other"));
        EXPECT_EQ(0u, FailedKeys("target_mismatch"));
        if (conflict) {
            EXPECT_TRUE(backend->delete_batches.empty());
        } else {
            EXPECT_EQ(std::vector<std::string>{"dummy://files/old?size=8"}, DeletedUris(*backend));
        }
        EXPECT_EQ(CLS_SERVING, Locations(written_key).at("live")->status());
    }

    void CheckFinalSync(ErrorCode expected, bool memory_primary = false) {
        using namespace std::chrono_literals;
        GatedBackend *gate = nullptr;
        ASSERT_NO_FATAL_FAILURE(InstallGatedPrimary(gate, memory_primary ? 1 : 2, memory_primary));
        const auto type = DataStorageType::DATA_STORAGE_TYPE_DUMMY;
        const auto backend = AddBackend("files", type);
        SetLocation(1, "live", type, {"dummy://files/1?size=8"});
        gate->calls = 0;
        auto entered = gate->entered.get_future();
        auto reply = std::make_shared<Reply>();
        auto caller = std::async(std::launch::async, [this, reply] { SubmitRemove(1, reply); });
        // A synchronous implementation must fail the test without trapping the caller.
        const auto blocked = entered.wait_for(2s);
        const auto returned = caller.wait_for(2s);
        EXPECT_EQ(std::future_status::ready, blocked);
        EXPECT_EQ(std::future_status::ready, returned);
        if (blocked == std::future_status::ready) {
            EXPECT_EQ(0, reply->calls.load());
            EXPECT_TRUE(executor->IsLocationDeleteActive(kTestInstanceName, 1, "live"));
            EXPECT_EQ(CLS_DELETING, Locations(1).at("live")->status());
            EXPECT_TRUE(backend->delete_batches.empty());
            if (expected == EC_SERVICE_NOT_LEADER) {
                EXPECT_FALSE(executor->CancelPendingDeletesAndDrain(0ms));
                executor->Deletes().SetPaused(false);
            } else if (expected == EC_OK) {
                // Let admission finish but prevent the sole worker from starting physical deletion.
                EXPECT_FALSE(executor->SetWorkersPaused(true));
            }
        }
        gate->release.set_value(expected != EC_ERROR);
        ASSERT_EQ(std::future_status::ready, caller.wait_for(2s));
        caller.get();
        ASSERT_EQ(std::future_status::ready, reply->result.wait_for(2s));
        auto [ec, physical] = reply->result.get();
        EXPECT_EQ(expected, ec);
        EXPECT_EQ(expected == EC_ERROR ? 1u : 0u, FailedRequests("final_sync"));
        EXPECT_EQ(expected == EC_SERVICE_NOT_LEADER ? 1u : 0u, FailedRequests("owner_changed"));
        EXPECT_EQ(0u, FailedRequests("other"));
        EXPECT_EQ(0u, FailedKeys("pre_sync"));
        if (expected == EC_OK) {
            ASSERT_TRUE(physical.valid());
            EXPECT_EQ(std::future_status::timeout, physical.wait_for(0ms));
            EXPECT_TRUE(executor->IsLocationDeleteActive(kTestInstanceName, 1, "live"));
            EXPECT_TRUE(backend->delete_batches.empty());
            executor->SetWorkersPaused(false);
        }
        if (physical.valid()) {
            ASSERT_EQ(std::future_status::ready, physical.wait_for(2s));
            EXPECT_EQ(expected, physical.get().status);
        }
        ASSERT_TRUE(executor->CancelPendingDeletesAndDrain(2s));
        EXPECT_EQ(1, reply->calls.load());
        EXPECT_FALSE(executor->HasActiveDeletes(kTestInstanceName));
        if (expected == EC_OK) {
            EXPECT_EQ(std::vector<std::string>{"dummy://files/1?size=8"}, DeletedUris(*backend));
            EXPECT_TRUE(Locations(1).empty());
        } else {
            EXPECT_TRUE(backend->delete_batches.empty());
            EXPECT_EQ(CLS_DELETING, Locations(1).at("live")->status());
        }
    }
};

TEST_F(RemoveCacheAdmissionTest, ReturnsBeforeSyncAndKeepsLeaseUntilPhysicalDelete) { CheckFinalSync(EC_OK); }

TEST_F(RemoveCacheAdmissionTest, FailedFinalSyncPreventsPhysicalDelete) { CheckFinalSync(EC_ERROR); }

TEST_F(RemoveCacheAdmissionTest, MemoryPrimaryStillWaitsForFinalSync) { CheckFinalSync(EC_OK, true); }

TEST_F(RemoveCacheAdmissionTest, MemoryPrimarySyncFailurePreventsPhysicalDelete) { CheckFinalSync(EC_ERROR, true); }

TEST_F(RemoveCacheAdmissionTest, GenerationChangeDuringFinalSyncPreventsPhysicalDelete) {
    CheckFinalSync(EC_SERVICE_NOT_LEADER);
}

TEST_F(RemoveCacheAdmissionTest, ConcurrentRewriteDuringPreReadReportsKeyConflict) { CheckConcurrentWrite(1); }

TEST_F(RemoveCacheAdmissionTest, ConcurrentWriteToShardPeerDoesNotFailRemoveCache) {
    KeyType peer = 2;
    while (indexer->GetMutexShardIndex(peer) != indexer->GetMutexShardIndex(1)) {
        ++peer;
    }
    CheckConcurrentWrite(peer);
}

TEST_F(RemoveCacheAdmissionTest, ReplacementBeforeCasCannotInheritDeleteWithSameIdAndStatus) {
    const auto type = DataStorageType::DATA_STORAGE_TYPE_DUMMY;
    const auto backend = AddBackend("files", type);
    SetLocation(1, "live", type, {"dummy://files/old?size=8"});
    executor->SetCopyFenceSnapshotReader([&](const std::string &, const KeyVector &) {
        SetLocation(1, "live", type, {"dummy://files/new?size=8"});
        return CopyLocationFenceSnapshot{};
    });
    ErrorCode ec = EC_OK;
    const auto result = executor->Submit(CacheMetaDelRequest{kTestInstanceName, {1}}, &ec).get();
    EXPECT_EQ(EC_EXIST, ec);
    EXPECT_EQ(EC_EXIST, result.status);
    EXPECT_EQ(1u, FailedRequests("conflict"));
    EXPECT_TRUE(backend->delete_batches.empty());
    EXPECT_EQ(CLS_SERVING, Locations(1).at("live")->status());
}

TEST_F(RemoveCacheAdmissionTest, PhysicalDeleteSkipsReplacedDeletingLocation) {
    const auto type = DataStorageType::DATA_STORAGE_TYPE_DUMMY;
    const auto backend = AddBackend("files", type);
    SetLocation(1, "live", type, {"dummy://files/old?size=8"});
    executor->SetWorkersPaused(true);
    ErrorCode ec = EC_ERROR;
    auto physical = executor->Submit(CacheMetaDelRequest{kTestInstanceName, {1}}, &ec);
    EXPECT_EQ(EC_OK, ec);
    SetLocation(1, "live", type, {"dummy://files/new?size=8"}, CLS_DELETING);
    executor->SetWorkersPaused(false);
    EXPECT_EQ(EC_OK, physical.get().status);
    EXPECT_TRUE(backend->delete_batches.empty());
    EXPECT_EQ(CLS_DELETING, Locations(1).at("live")->status());
}

TEST_F(RemoveCacheAdmissionTest, CountsFailedKeysSeparatelyFromTerminalRequestStatus) {
    auto persistent = std::make_unique<SyncResultBackend>();
    auto *primary = persistent.get();
    ASSERT_EQ(EC_OK, primary->Init(kTestInstanceName, std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, primary->Open());
    auto &manager = *indexer->backend_manager_;
    manager.cache_backend_.reset(static_cast<MetaLocalBackend *>(manager.persistent_backend_.release()));
    manager.persistent_backend_ = std::move(persistent);
    manager.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);
    const auto type = DataStorageType::DATA_STORAGE_TYPE_DUMMY;
    const auto backend = AddBackend("files", type);
    SetLocation(1, "live", type, {"dummy://files/1?size=8"});
    SetLocation(2, "live", type, {"dummy://files/2?size=8"});

    // No RPC metrics collector is attached to the scheduler's request context.
    // Keys are deduplicated before the barrier and count separately from requests.
    const CacheMetaDelRequest request{kTestInstanceName, {1, 2, 2}};
    ErrorCode ec = EC_OK;
    primary->sync_ok = false;
    EXPECT_EQ(EC_ERROR, executor->Submit(request, &ec).get().status);
    EXPECT_EQ(EC_ERROR, ec);
    EXPECT_EQ(2u, FailedKeys("pre_sync"));
    EXPECT_EQ(1u, FailedRequests("pre_sync"));
    EXPECT_EQ(0u, FailedRequests("other"));
    EXPECT_EQ(0u, FailedRequests("final_sync"));
    EXPECT_TRUE(backend->delete_batches.empty());

    // Only one persistent target now differs. The successful slot still goes
    // through the final barrier and is the only location released.
    primary->sync_ok = true;
    auto replacement = std::make_shared<CacheLocation>(
        "live", CLS_SERVING, type, 1, std::vector<LocationSpec>{{"tp0", "dummy://files/new?size=8"}});
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, primary->Upsert(&context, {2}, {{{"live", replacement}}}, {{}}, {EC_OK}));
    const auto physical = executor->Submit(request, &ec).get();
    EXPECT_EQ(EC_PARTIAL_OK, ec);
    EXPECT_EQ(EC_OK, physical.status) << physical.error_message;
    EXPECT_EQ(1u, FailedRequests("partial"));
    EXPECT_EQ(1u, FailedRequests("pre_sync"));
    EXPECT_EQ(0u, FailedRequests("other"));
    EXPECT_EQ(1u, FailedKeys("target_mismatch"));
    EXPECT_EQ(0u, FailedRequests("target_mismatch"));
    EXPECT_EQ(0u, FailedKeys("key_conflict"));
    EXPECT_EQ(0u, FailedKeys("primary_read"));
    EXPECT_EQ(2u, FailedKeys("pre_sync"));
    EXPECT_EQ(std::vector<std::string>{"dummy://files/1?size=8"}, DeletedUris(*backend));
    EXPECT_EQ(CLS_SERVING, Locations(2).at("live")->status());
}

TEST_F(RemoveCacheAdmissionTest, DuplicateCannotAcknowledgeAnUnconfirmedDeletingMarker) {
    using namespace std::chrono_literals;
    const auto type = DataStorageType::DATA_STORAGE_TYPE_DUMMY;
    const auto backend = AddBackend("files", type);
    auto persistent = std::make_unique<GatedBackend>();
    auto *gate = persistent.get();
    ASSERT_EQ(EC_OK, persistent->Init(kTestInstanceName, std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, persistent->Open());
    indexer->backend_manager_->persistent_backend_ = std::move(persistent);
    SetLocation(1, "live", type, {"dummy://files/1?size=8"});
    gate->calls = 0;
    auto syncing = gate->entered.get_future();

    // Hold the first caller after reading SERVING, before acquiring its lease.
    // A second caller can now win the CAS and block in the final Sync.
    auto first = std::make_shared<std::atomic<bool>>(true);
    auto snapshot = std::make_shared<std::promise<void>>();
    std::promise<void> resume;
    executor->SetCopyFenceSnapshotReader(
        [first, snapshot, wait = resume.get_future().share()](const std::string &, const KeyVector &) {
            if (first->exchange(false)) {
                snapshot->set_value();
                EXPECT_EQ(std::future_status::ready, wait.wait_for(10s));
            }
            return CopyLocationFenceSnapshot{};
        });
    const auto duplicate = [this] {
        ErrorCode ec = EC_ERROR;
        auto physical = executor->Submit(CacheMetaDelRequest{kTestInstanceName, {1}}, &ec);
        return Reply::Result{ec, std::move(physical)};
    };
    auto stale = std::async(std::launch::async, duplicate);
    if (snapshot->get_future().wait_for(2s) != std::future_status::ready) {
        resume.set_value();
        gate->release.set_value(false);
        FAIL() << "First caller never read SERVING";
    }
    auto winner = std::make_shared<Reply>();
    auto caller = std::async(std::launch::async, [this, winner] { SubmitRemove(1, winner); });
    const auto blocked = syncing.wait_for(2s);
    resume.set_value();
    EXPECT_EQ(std::future_status::ready, blocked);
    // The stale CAS sees EC_MISMATCH even though its aggregate RMW can be OK.
    // A fresh caller sees DELETING at preflight and hits the active lease instead.
    auto replay = std::async(std::launch::async, duplicate);
    for (auto *attempt : {&stale, &replay}) {
        if (attempt->wait_for(2s) == std::future_status::ready) {
            EXPECT_EQ(EC_EXIST, attempt->get().first);
        } else {
            ADD_FAILURE() << "Duplicate waited for another request's Sync";
        }
    }
    EXPECT_EQ(0, winner->calls.load());
    EXPECT_TRUE(executor->IsLocationDeleteActive(kTestInstanceName, 1, "live"));
    gate->release.set_value(false);
    ASSERT_EQ(std::future_status::ready, caller.wait_for(2s));
    caller.get();
    ASSERT_EQ(std::future_status::ready, winner->result.wait_for(2s));
    EXPECT_EQ(EC_ERROR, winner->result.get().first);
    ASSERT_TRUE(executor->CancelPendingDeletesAndDrain(2s));
    EXPECT_EQ(1, winner->calls.load());
    EXPECT_EQ(2u, FailedRequests("conflict"));
    EXPECT_EQ(1u, FailedRequests("final_sync"));
    EXPECT_FALSE(executor->HasActiveDeletes(kTestInstanceName));
    EXPECT_TRUE(backend->delete_batches.empty());
    EXPECT_EQ(CLS_DELETING, Locations(1).at("live")->status());
}

TEST_F(RemoveCacheAdmissionTest, QueuedAdmissionIsBoundedAndCancelledOnDrain) {
    using namespace std::chrono_literals;
    const auto type = DataStorageType::DATA_STORAGE_TYPE_DUMMY;
    const auto backend = AddBackend("files", type);
    SetLocation(1, "one", type, {"dummy://files/1?size=8"});
    SetLocation(2, "two", type, {"dummy://files/2?size=8"});
    ASSERT_EQ(1u, executor->GetWorkerCount());
    ASSERT_TRUE(executor->SetWorkersPaused(true));
    auto queued = std::make_shared<Reply>();
    auto rejected = std::make_shared<Reply>();
    auto caller = std::async(std::launch::async, [this, queued, rejected] {
        SubmitRemove(1, queued);
        SubmitRemove(2, rejected);
    });
    if (caller.wait_for(2s) != std::future_status::ready) {
        executor->SetWorkersPaused(false);
        FAIL() << "Submission waited for a paused worker";
    }
    caller.get();
    EXPECT_EQ(0, queued->calls.load());
    ASSERT_EQ(std::future_status::ready, rejected->result.wait_for(2s));
    EXPECT_EQ(EC_OUT_OF_LIMIT, rejected->result.get().first);
    ASSERT_TRUE(executor->CancelPendingDeletesAndDrain(2s));
    ASSERT_EQ(std::future_status::ready, queued->result.wait_for(2s));
    EXPECT_EQ(EC_SERVICE_NOT_LEADER, queued->result.get().first);
    EXPECT_EQ(CLS_SERVING, Locations(1).at("one")->status());
    EXPECT_EQ(CLS_SERVING, Locations(2).at("two")->status());
    EXPECT_FALSE(executor->HasActiveDeletes(kTestInstanceName));
    EXPECT_TRUE(backend->delete_batches.empty());

    // Cancelling the queued request must also return its admission slot.
    executor->Deletes().SetPaused(false);
    executor->SetWorkersPaused(false);
    auto next = std::make_shared<Reply>();
    SubmitRemove(2, next);
    ASSERT_EQ(std::future_status::ready, next->result.wait_for(2s));
    auto [ec, physical] = next->result.get();
    ASSERT_EQ(EC_OK, ec);
    ASSERT_TRUE(physical.valid());
    ASSERT_EQ(std::future_status::ready, physical.wait_for(2s));
    EXPECT_EQ(EC_OK, physical.get().status);
    EXPECT_EQ(std::vector<std::string>{"dummy://files/2?size=8"}, DeletedUris(*backend));
    EXPECT_EQ(1, queued->calls.load());
    EXPECT_EQ(1, rejected->calls.load());
    EXPECT_EQ(1, next->calls.load());
    EXPECT_EQ(1u, FailedRequests("busy"));
    EXPECT_EQ(1u, FailedRequests("owner_changed"));
    EXPECT_EQ(0u, FailedRequests("other"));
}

TEST_F(RemoveCacheAdmissionTest, QueuedRemovalCannotTargetAReplacementInstance) {
    using namespace std::chrono_literals;
    const auto type = DataStorageType::DATA_STORAGE_TYPE_DUMMY;
    const auto backend = AddBackend("files", type);
    SetLocation(1, "live", type, {"dummy://files/old?size=8"});
    ASSERT_TRUE(executor->SetWorkersPaused(true));
    auto reply = std::make_shared<Reply>();
    SubmitRemove(1, reply);
    ASSERT_EQ(indexer, meta_manager_->ExtractMetaIndexer(kTestInstanceName));
    ASSERT_EQ(EC_OK, CreateMetaIndexer(kTestInstanceName, "local"));
    const auto replacement = meta_manager_->GetMetaIndexer(kTestInstanceName);
    ASSERT_NE(indexer, replacement);
    searcher = std::make_unique<MetaSearcher>(replacement);
    SetLocation(1, "live", type, {"dummy://files/new?size=8"});
    executor->SetWorkersPaused(false);
    ASSERT_EQ(std::future_status::ready, reply->result.wait_for(2s));
    EXPECT_EQ(EC_SERVICE_NOT_LEADER, reply->result.get().first);
    ASSERT_TRUE(executor->CancelPendingDeletesAndDrain(2s));
    EXPECT_EQ(1, reply->calls.load());
    EXPECT_TRUE(backend->delete_batches.empty());
    EXPECT_EQ(CLS_SERVING, Locations(1).at("live")->status());
    searcher = std::make_unique<MetaSearcher>(indexer);
    EXPECT_EQ(CLS_SERVING, Locations(1).at("live")->status());
}

TEST_F(RemoveCacheAdmissionTest, StopCancelsQueuedRemovalExactlyOnce) {
    using namespace std::chrono_literals;
    ASSERT_TRUE(executor->SetWorkersPaused(true));
    auto reply = std::make_shared<Reply>();
    SubmitRemove(1, reply);
    executor->Stop();
    ASSERT_EQ(std::future_status::ready, reply->result.wait_for(2s));
    EXPECT_EQ(EC_ERROR, reply->result.get().first);
    EXPECT_EQ(1, reply->calls.load());
    EXPECT_EQ(0u, executor->pending_remove_cache_.load());
    EXPECT_EQ(1u, FailedRequests("other"));
}

TEST_F(RemoveCacheAdmissionTest, AdmissionExceptionCompletesOnceWithoutPhysicalDelete) {
    using namespace std::chrono_literals;
    const auto type = DataStorageType::DATA_STORAGE_TYPE_DUMMY;
    const auto backend = AddBackend("files", type);
    SetLocation(1, "live", type, {"dummy://files/1?size=8"});
    executor->SetCopyFenceSnapshotReader([](const std::string &, const KeyVector &) -> CopyLocationFenceSnapshot {
        throw std::runtime_error("injected snapshot failure");
    });
    auto reply = std::make_shared<Reply>();
    SubmitRemove(1, reply);
    ASSERT_EQ(std::future_status::ready, reply->result.wait_for(2s));
    EXPECT_EQ(EC_ERROR, reply->result.get().first);
    EXPECT_EQ(1u, FailedRequests("other"));
    ASSERT_TRUE(executor->CancelPendingDeletesAndDrain(2s));
    EXPECT_EQ(1, reply->calls.load());
    EXPECT_FALSE(executor->HasActiveDeletes(kTestInstanceName));
    EXPECT_EQ(CLS_SERVING, Locations(1).at("live")->status());
    EXPECT_TRUE(backend->delete_batches.empty());
}

TEST_F(BackendGcDeleteTest, SubmitRawRejectsStaleGenerationAfterCancelScanDuringSync) {
    using namespace std::chrono_literals;
    struct SyncHookBackend : MetaLocalBackend {
        bool Sync(const KeyTypeVec &keys) noexcept override {
            std::function<void(const KeyTypeVec &)> cb;
            {
                std::lock_guard<std::mutex> lock(mu);
                cb = on_sync;
            }
            if (cb) {
                cb(keys);
            }
            return MetaLocalBackend::Sync(keys);
        }
        void SetOnSync(std::function<void(const KeyTypeVec &)> cb) {
            std::lock_guard<std::mutex> lock(mu);
            on_sync = std::move(cb);
        }
        std::mutex mu;
        std::function<void(const KeyTypeVec &)> on_sync;
    };

    const auto type = DataStorageType::DATA_STORAGE_TYPE_DUMMY;
    auto backend = AddBackend("files", type);
    auto sync_backend = std::make_unique<SyncHookBackend>();
    auto *sync_raw = sync_backend.get();
    ASSERT_EQ(EC_OK, sync_backend->Init(kTestInstanceName, std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, sync_backend->Open());
    indexer->backend_manager_->persistent_backend_ = std::move(sync_backend);
    indexer->backend_manager_->cache_backend_.reset();

    // Case A: worker-thread SubmitAsync blocked inside Sync() while CancelPendingDeletesAndDrain runs.
    SetLocation(10, "async_loc", type, {"dummy://files/10?size=8"});
    std::atomic<bool> hooked_a{false};
    std::promise<void> sync_entered;
    auto sync_entered_future = sync_entered.get_future();
    std::promise<void> sync_release;
    auto sync_release_future = sync_release.get_future().share();
    sync_raw->SetOnSync([&](const KeyTypeVec &keys) {
        if (!keys.empty() && keys[0] == 10 && !hooked_a.exchange(true)) {
            sync_entered.set_value();
            sync_release_future.wait();
        }
    });

    CacheLocationDelRequest async_req{kTestInstanceName, {10}, {{"async_loc"}}, std::chrono::seconds(30)};
    async_req.generation = executor->Deletes().Generation();
    auto submitted = executor->SubmitAsync(async_req, ScheduleTaskClass::kSystem);
    ASSERT_TRUE(submitted.accepted);
    ASSERT_EQ(std::future_status::ready, sync_entered_future.wait_for(2s));

    auto drain = std::async(std::launch::async, [&] { return executor->CancelPendingDeletesAndDrain(2s); });
    // Drain waits for the in-flight admission worker rather than returning early.
    EXPECT_EQ(std::future_status::timeout, drain.wait_for(50ms));
    sync_release.set_value();
    EXPECT_TRUE(drain.get());
    ASSERT_EQ(std::future_status::ready, submitted.future.wait_for(2s));
    EXPECT_EQ(EC_SERVICE_NOT_LEADER, submitted.future.get().status);
    EXPECT_FALSE(executor->HasActiveDeletes(kTestInstanceName));
    EXPECT_TRUE(DeletedUris(*backend).empty());

    // Case B: direct caller-thread Submit(CacheMetaDelRequest) blocked inside Sync()
    // while CancelPendingDeletesAndDrain finishes scanning the queue.
    sync_raw->SetOnSync({});
    executor->Deletes().SetPaused(false);
    SetLocation(11, "sync_loc", type, {"dummy://files/11?size=8"});
    std::atomic<bool> hooked_b{false};
    std::promise<void> sync_entered_b;
    auto sync_entered_b_future = sync_entered_b.get_future();
    std::promise<void> sync_release_b;
    auto sync_release_b_future = sync_release_b.get_future().share();
    sync_raw->SetOnSync([&](const KeyTypeVec &keys) {
        if (!keys.empty() && keys[0] == 11 && !hooked_b.exchange(true)) {
            sync_entered_b.set_value();
            sync_release_b_future.wait();
        }
    });

    auto submit_call = std::async(std::launch::async, [&] {
        return executor->Submit(CacheMetaDelRequest{kTestInstanceName, {11}, std::chrono::seconds(30)}).get();
    });
    ASSERT_EQ(std::future_status::ready, sync_entered_b_future.wait_for(2s));
    EXPECT_TRUE(executor->CancelPendingDeletesAndDrain(500ms));
    sync_release_b.set_value();
    ASSERT_EQ(std::future_status::ready, submit_call.wait_for(2s));
    EXPECT_EQ(EC_SERVICE_NOT_LEADER, submit_call.get().status);
    EXPECT_FALSE(executor->HasActiveDeletes(kTestInstanceName));
    EXPECT_TRUE(DeletedUris(*backend).empty());
    sync_raw->SetOnSync({});
}

TEST_F(BackendGcDeleteTest, ReplayRejectsDifferentBackendTypeBetweenPrecheckAndDispatch) {
    struct ReplayBackend : RecordingDeleteBackend {
        using RecordingDeleteBackend::RecordingDeleteBackend;
        bool SupportsIdempotentDelete(std::string_view) const override {
            if (on_check) {
                on_check();
            }
            return true;
        }
        std::function<void()> on_check;
    };
    const auto type = DataStorageType::DATA_STORAGE_TYPE_NFS;
    auto original = std::make_shared<ReplayBackend>("files", type);
    auto replacement = std::make_shared<ReplayBackend>("files", DataStorageType::DATA_STORAGE_TYPE_DUMMY);
    data_storage_manager_->storage_map_["files"] = original;
    SetLocation(1, "old", type, {"nfs://files/1"}, CLS_DELETING);
    auto request = Request(1, {"old"}, {});
    request.replay_deleting = true;
    auto &admission = executor->Deletes();
    request.demand.Add(
        admission.Describe(*Locations(1).at("old"), kTestInstanceName.size(), DeleteSource::GC, {}, request.demand));
    request.reservation = admission.TryReserve(DeleteSource::GC, request.demand);
    ASSERT_TRUE(request.reservation);
    auto admitted = executor->PrepareDeleteTask(request);
    ASSERT_TRUE(admitted.needs_physical_delete);

    original->on_check = [&] {
        DataStorageManager::PreparedStorage prepared;
        prepared.backend = replacement;
        data_storage_manager_->InstallStorage(std::move(prepared));
    };
    EXPECT_EQ(EC_PARTIAL_OK, executor->DoLocationDelTask(admitted.actual_task, admitted.indexer).status);
    EXPECT_EQ(replacement, data_storage_manager_->GetDataStorageBackend("files"));
    EXPECT_TRUE(original->delete_batches.empty());
    EXPECT_TRUE(replacement->delete_batches.empty());
}

TEST_F(BackendGcDeleteTest, FinalCadRejectsReplacementWhileStorageDeleteRuns) {
    const auto type = DataStorageType::DATA_STORAGE_TYPE_DUMMY;
    auto backend = AddBackend("files", type);
    SetLocation(1, "live", type, {"dummy://files/1?size=8"});
    backend->on_delete = [&] { SetLocation(1, "live", type, {"dummy://files/2?size=12"}, CLS_DELETING); };
    EXPECT_EQ(EC_PARTIAL_OK, executor->Submit(CacheMetaDelRequest{kTestInstanceName, {1}}).get().status);
    EXPECT_EQ("dummy://files/2?size=12", Locations(1).at("live")->SpecUriString(0));
    EXPECT_EQ(12u, indexer->GetStorageUsageByType(type));
}

TEST_F(BackendGcDeleteTest, MalformedKvMetaUriDoesNotContributeReclaimedBytes) {
    const auto type = DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL;
    auto backend = AddBackend("pace_gc", type);
    const std::string valid = "pace://pace_gc/1?node_id=1&size=64";
    const std::string malformed = "pace://pace_gc/2?node_id=bad&size=1024";
    SetLocation(41, "kvmeta:v1:61", type, {valid});
    SetLocation(41, "kvmeta:v1:62", type, {malformed});

    const auto result = Run(Request(41, {"kvmeta:v1:61", "kvmeta:v1:62"}, {}));

    EXPECT_EQ(EC_OK, result.status);
    EXPECT_EQ(2u, result.reclaimed_locations);
    EXPECT_EQ(64u, result.reclaimed_bytes);
    EXPECT_EQ(1u, result.reclaimed_unknown_size_locations);
    EXPECT_EQ(64u, result.physical_deleted_bytes);
    EXPECT_EQ((std::vector<std::string>{valid, malformed}), DeletedUris(*backend));
    EXPECT_TRUE(Locations(41).empty());
}

class FreeBusyDeleteTest : public BackendGcDeleteTest {
public:
    void SetUp() override {
        BackendGcDeleteTest::SetUp();
        resources = std::make_shared<FreeBusyResources>(1 << 20, metrics_registry_);
    }
    uint64_t Retained(const char *reason) const {
        return metrics_registry_->GetCounter("cache_reclaimer.free_busy_retained_location_count", {{"reason", reason}})
            .Get();
    }
    uint64_t Outcomes(const char *outcome) const {
        return metrics_registry_->GetCounter("cache_reclaimer.delete_result_locations", {{"outcome", outcome}}).Get();
    }

    struct ScriptedReply {
        enum Kind {
            kSuccess,
            kError,
            kBusy,
            kTooLarge,
            kRejected,
            kNotSent,
            kReleaseUnconfirmed,
            kCustomItems,
        };
        Kind kind{kSuccess};
        uint64_t retry_after_ms{0};
        bool recovery_confirmed{false};
        std::vector<DataStorageDeleteItemResult> custom_items{};
    };

    struct LegacyIdentityGuardedBackend : RecordingDeleteBackend {
        using RecordingDeleteBackend::RecordingDeleteBackend;
        bool SupportsOrdinaryDelete(const std::string &raw_uri) const override {
            if (raw_uri.find("alloc_generation") == std::string::npos) {
                return true;
            }
            const DataStorageUri parsed(raw_uri);
            return parsed.Valid() && !parsed.HasParam("alloc_generation");
        }
    };

    struct FakeAdaptiveBackend : RecordingDeleteBackend {
        explicit FakeAdaptiveBackend(const std::string &name)
            : RecordingDeleteBackend(name, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL) {}
        std::vector<ScriptedReply> replies;
        std::vector<std::vector<std::string>> calls;
        size_t ordinary_calls = 0;
        bool skip_missing{false};
        bool allow_ordinary_delete{true};
        bool omit_busy_count{false};
        mutable size_t capacity_queries = 0;
        StorageReclaimCapacity capacity{true, 1800, 50ULL << 30, std::chrono::steady_clock::now()};
        bool SupportsAdaptiveReclaim() const override { return true; }
        bool SupportsOrdinaryDelete(const std::string &) const override { return allow_ordinary_delete; }
        bool SupportsIdempotentDelete(std::string_view uri) const override {
            return uri.find("alloc_generation=") != std::string_view::npos;
        }
        StorageReclaimCapacity GetReclaimCapacity() const override {
            ++capacity_queries;
            return capacity;
        }
        bool ShouldSkipConfirmedMissingBackendDelete() const override { return skip_missing; }
        std::function<void()> on_first;
        std::function<void()> on_retry;

        using RecordingDeleteBackend::Delete;
        DataStorageDeleteResult Delete(const std::vector<DataStorageUri> &uris,
                                       const std::string &,
                                       const DataStorageDeleteOptions &options) override {
            DataStorageDeleteResult result;
            result.items.resize(uris.size());
            if (options.can_send && !options.can_send()) {
                for (auto &item : result.items) {
                    item = {DataStorageDeleteOutcome::kRetained, EC_ERROR, nullptr};
                }
                return result;
            }
            auto &call = calls.emplace_back();
            for (const auto &u : uris) {
                call.push_back(u.ToUriString());
            }
            if (calls.size() == 1 && on_first) {
                on_first();
            } else if (calls.size() > 1 && on_retry) {
                on_retry();
            }
            const auto &script = replies.at(calls.size() - 1);
            if (script.kind == ScriptedReply::kNotSent) {
                for (auto &item : result.items) {
                    item = {DataStorageDeleteOutcome::kRetained, EC_ERROR, "backend_unavailable"};
                }
                return result;
            }
            result.requests_sent = 1;
            if (script.kind == ScriptedReply::kCustomItems) {
                result.items = script.custom_items;
                for (const auto &item : result.items) {
                    if (item.outcome == DataStorageDeleteOutcome::kBusy) {
                        result.busy_count = 1;
                    }
                }
                result.retry_after_ms = script.retry_after_ms;
                result.recovery_confirmed = script.recovery_confirmed;
                return result;
            }
            for (auto &item : result.items) {
                switch (script.kind) {
                case ScriptedReply::kSuccess:
                    item = {DataStorageDeleteOutcome::kDeleted, EC_OK, nullptr};
                    result.recovery_confirmed = script.recovery_confirmed;
                    break;
                case ScriptedReply::kError:
                    item = {DataStorageDeleteOutcome::kDeleted, EC_ERROR, nullptr};
                    break;
                case ScriptedReply::kBusy:
                    item = {DataStorageDeleteOutcome::kBusy, EC_ERROR, nullptr};
                    if (!omit_busy_count) {
                        result.busy_count = 1;
                    }
                    result.retry_after_ms = script.retry_after_ms;
                    break;
                case ScriptedReply::kTooLarge:
                    item = {DataStorageDeleteOutcome::kRetained, EC_ERROR, "batch_too_large"};
                    break;
                case ScriptedReply::kRejected:
                    item = {DataStorageDeleteOutcome::kFailed, EC_ERROR, "protocol_rejected"};
                    break;
                case ScriptedReply::kReleaseUnconfirmed:
                    item = {DataStorageDeleteOutcome::kFailed, EC_ERROR, "release_unconfirmed"};
                    break;
                case ScriptedReply::kNotSent:
                case ScriptedReply::kCustomItems:
                    break;
                }
            }
            return result;
        }
        std::vector<ErrorCode>
        Delete(const std::vector<DataStorageUri> &uris, const std::string &, std::function<void()>) override {
            ++ordinary_calls;
            return std::vector<ErrorCode>(uris.size(), EC_OK);
        }
    };
    std::shared_ptr<FakeAdaptiveBackend> Backend(std::string name, std::vector<ScriptedReply> replies) {
        auto backend = std::make_shared<FakeAdaptiveBackend>(name);
        backend->replies = std::move(replies);
        data_storage_manager_->storage_map_[name] = backend;
        return backend;
    }
    std::shared_ptr<LegacyIdentityGuardedBackend> AddLegacyGuardedBackend(const std::string &name) {
        auto backend = std::make_shared<LegacyIdentityGuardedBackend>(name, type);
        data_storage_manager_->storage_map_[name] = backend;
        return backend;
    }
    CacheLocationDelRequest Evict(int64_t key, std::vector<std::string> ids) {
        CacheLocationDelRequest req{kTestInstanceName, {key}, {ids}};
        req.free_busy = std::make_shared<FreeBusyTask>(resources, 1);
        feedback.clear();
        req.free_busy->on_feedback = [this](const std::string &storage, uint64_t busy_ms) {
            auto &entry = feedback[storage];
            entry.first = std::max(entry.first, busy_ms);
            entry.second |= busy_ms == 0;
        };
        for (const auto &id : ids) {
            auto bytes = FreeBusyTask::RecordBytes(*Locations(key).at(id), kTestInstanceName.size());
            EXPECT_TRUE(resources->Reserve(bytes));
            req.free_busy->unassigned += bytes;
        }
        return req;
    }
    std::map<std::string, std::pair<uint64_t, bool>> feedback;
    std::shared_ptr<FreeBusyResources> resources;
    const DataStorageType type = DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL;
};

TEST_F(FreeBusyDeleteTest, NonAdaptiveReplayRequiresOrdinaryDelete) {
    struct ConditionalOnly : FakeAdaptiveBackend {
        using FakeAdaptiveBackend::FakeAdaptiveBackend;
        bool SupportsAdaptiveReclaim() const override { return false; }
    };
    auto backend = std::make_shared<ConditionalOnly>("pool");
    backend->allow_ordinary_delete = false;
    data_storage_manager_->storage_map_["pool"] = backend;
    const std::string uri = "pace://pool/1?alloc_generation=1&node_id=1&size=8";
    SetLocation(1, "old", type, {uri}, CLS_DELETING);
    auto request = Request(1, {"old"}, {});
    request.replay_deleting = true;
    auto &admission = executor->Deletes();
    request.demand.Add(
        admission.Describe(*Locations(1).at("old"), kTestInstanceName.size(), DeleteSource::GC, {}, request.demand));
    request.reservation = admission.TryReserve(DeleteSource::GC, request.demand);
    ASSERT_TRUE(request.reservation);
    ASSERT_FALSE(request.reservation->protocol);
    EXPECT_EQ(EC_OK, Run(request).status);
    EXPECT_TRUE(backend->calls.empty());
    EXPECT_EQ(0u, backend->ordinary_calls);
    EXPECT_EQ(CLS_DELETING, Locations(1).at("old")->status());
}

TEST_F(FreeBusyDeleteTest, MemoryPrimaryReplayRequeuesDeletingAndStopsOnSyncFailure) {
    auto backend = Backend("pool", {});
    SetLocation(1, "old", type, {"pace://pool/1?alloc_generation=1&node_id=1&size=8"}, CLS_DELETING);
    auto &manager = *indexer->backend_manager_;
    auto backup = std::make_unique<SyncResultBackend>();
    ASSERT_EQ(EC_OK, backup->Init(kTestInstanceName, std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, backup->Open());
    backup->admit_upserts = false;
    auto *backup_ptr = backup.get();
    manager.cache_backend_.reset(static_cast<MetaLocalBackend *>(manager.persistent_backend_.release()));
    manager.persistent_backend_ = std::move(backup);
    manager.memory_primary_ = true;
    auto request = Request(1, {"old"}, {});
    request.replay_deleting = true;
    auto &admission = executor->Deletes();
    request.demand.Add(
        admission.Describe(*Locations(1).at("old"), kTestInstanceName.size(), DeleteSource::GC, {}, request.demand));
    request.reservation = admission.TryReserve(DeleteSource::GC, request.demand);
    ASSERT_TRUE(request.reservation);
    request.free_busy = request.reservation->protocol;
    const auto result = Run(request);
    EXPECT_EQ(EC_ERROR, result.status);
    EXPECT_EQ(KeyVector{1}, backup_ptr->forced_upsert_keys);
    EXPECT_EQ(KeyVector{1}, backup_ptr->last_sync_keys);
    EXPECT_EQ(1u, Retained("replay_sync_failed"));
    EXPECT_TRUE(backend->calls.empty());
    EXPECT_EQ(CLS_DELETING, Locations(1).at("old")->status());
    EXPECT_FALSE(executor->HasActiveDeletes(kTestInstanceName));
    EXPECT_EQ(0u, admission.resources->reserved.load());
}

TEST_F(FreeBusyDeleteTest, ReplayRechecksSnapshotsAndReadOnlyStateBeforeWaitingForReaders) {
    auto backend = Backend("pool", {{ScriptedReply::kSuccess}});
    backend->allow_ordinary_delete = false;
    const std::string uri = "pace://pool/1?alloc_generation=1&node_id=1&size=8";
    SetLocation(1, "old", type, {uri}, CLS_DELETING);
    SetLocation(1, "mixed", type, {uri, "pace://pool/2?node_id=1&size=8"}, CLS_DELETING);
    auto &admission = executor->Deletes();
    auto make_request = [&] {
        auto request = Request(1, {"old", "mixed"}, {});
        request.replay_deleting = true;
        request.delay = std::chrono::milliseconds(35);
        for (const auto &[id, location] : Locations(1)) {
            request.demand.Add(
                admission.Describe(*location, kTestInstanceName.size(), DeleteSource::GC, {}, request.demand));
        }
        request.reservation = admission.TryReserve(DeleteSource::GC, request.demand);
        request.free_busy = request.reservation->protocol;
        return request;
    };
    auto stale = make_request();
    stale.expected_location_values[0][0] = "changed";
    EXPECT_EQ(EC_OK, Run(stale).status);
    backend->read_only = true;
    EXPECT_EQ(EC_OK, Run(make_request()).status);
    EXPECT_TRUE(backend->calls.empty());
    EXPECT_EQ(2u, Locations(1).size());
    backend->read_only = false;
    auto request = make_request();
    const auto begin = std::chrono::steady_clock::now();
    auto future = executor->Submit(request);
    EXPECT_TRUE(executor->IsLocationDeleteActive(kTestInstanceName, 1, "old"));
    EXPECT_EQ(EC_OK, future.get().status);
    EXPECT_GE(std::chrono::steady_clock::now() - begin, request.delay);
    EXPECT_EQ((std::vector<std::vector<std::string>>{{uri}}), backend->calls);
    EXPECT_EQ(1u, Locations(1).count("mixed"));
    EXPECT_EQ(0u, Locations(1).count("old"));
    EXPECT_FALSE(executor->IsLocationDeleteActive(kTestInstanceName, 1, "old"));
    EXPECT_EQ(0u, admission.resources->reserved.load());
}

TEST_F(FreeBusyDeleteTest, AdaptiveDeleteAndRetryRejectSameUriWithChangedSpec) {
    const std::string uri = "pace://pool/1?alloc_generation=1&node_id=1&size=8";
    for (bool busy : {false, true}) {
        auto backend = Backend("pool", {{busy ? ScriptedReply::kBusy : ScriptedReply::kSuccess, 1}});
        SetLocation(1, "target", type, {uri});
        backend->on_first = [&] {
            std::vector<ErrorCode> results;
            ASSERT_EQ(
                EC_OK,
                searcher->BatchReplaceLocationSpecs(
                    &context, {1}, {{{"target", type, CLS_DELETING, {LocationSpec("replacement", uri)}}}}, results));
        };
        EXPECT_EQ(busy ? EC_OK : EC_PARTIAL_OK, Run(Evict(1, {"target"})).status);
        EXPECT_EQ(1u, backend->calls.size());
        ASSERT_EQ(1u, Locations(1).size());
        EXPECT_EQ(0u, resources->reserved.load());
    }
}

TEST_F(FreeBusyDeleteTest, StructuredDeleteProtectsTheRegisteredBackendThroughFirstSendAndRetry) {
    SetLocation(1, "missing", type, {"pace://store/1"});
    EXPECT_EQ(EC_PARTIAL_OK, Run(Evict(1, {"missing"})).status);
    EXPECT_TRUE(Locations(1).empty());
    EXPECT_EQ(0u, Retained("backend_unavailable"));

    auto backend =
        Backend("store", {{ScriptedReply::kBusy, 1}, {ScriptedReply::kBusy, 1}, {ScriptedReply::kSuccess, 0, true}});
    auto check_lock = [&] {
        auto reader = std::async(std::launch::async, [&] {
            return std::shared_lock<std::shared_mutex>(data_storage_manager_->rw_lock_, std::try_to_lock).owns_lock();
        });
        EXPECT_TRUE(reader.get());
        auto writer = std::async(std::launch::async, [&] {
            return std::unique_lock<std::shared_mutex>(data_storage_manager_->rw_lock_, std::try_to_lock).owns_lock();
        });
        EXPECT_FALSE(writer.get());
    };
    backend->on_first = check_lock;
    backend->on_retry = check_lock;
    SetLocation(2, "ok", type, {"pace://store/2"});
    EXPECT_EQ(EC_OK, Run(Evict(2, {"ok"})).status);
    EXPECT_TRUE(Locations(2).empty());
    EXPECT_EQ(3u, backend->calls.size());

    backend = Backend("store", {{ScriptedReply::kBusy, 30}, {ScriptedReply::kSuccess}});
    std::shared_ptr<FakeAdaptiveBackend> replacement;
    std::future<void> replace_task;
    backend->on_first = [&] {
        replacement = std::make_shared<FakeAdaptiveBackend>("store");
        replace_task = std::async(std::launch::async, [&] {
            std::unique_lock<std::shared_mutex> lock(data_storage_manager_->rw_lock_);
            data_storage_manager_->storage_map_["store"] = replacement;
        });
    };
    SetLocation(3, "replaced", type, {"pace://store/3"});
    EXPECT_EQ(EC_PARTIAL_OK, Run(Evict(3, {"replaced"})).status);
    if (replace_task.valid()) {
        replace_task.get();
    }
    EXPECT_TRUE(Locations(3).empty());
    EXPECT_EQ(0u, Retained("backend_changed"));
    ASSERT_NE(nullptr, replacement);
    EXPECT_TRUE(replacement->calls.empty());

    auto files = AddBackend("files", DataStorageType::DATA_STORAGE_TYPE_NFS);
    backend = Backend("store", {{ScriptedReply::kSuccess}});
    std::shared_ptr<LegacyIdentityGuardedBackend> legacy_replacement;
    files->on_delete = [&] {
        // WithRegisteredBackend("files", ...) already holds rw_lock_ on this single worker thread.
        legacy_replacement = std::make_shared<LegacyIdentityGuardedBackend>("store", type);
        data_storage_manager_->storage_map_["store"] = legacy_replacement;
    };
    SetLocation(4, "file", DataStorageType::DATA_STORAGE_TYPE_NFS, {"nfs://files/4"});
    SetLocation(4, "identified", type, {"pace://store/4?node_id=7&alloc_generation=5"});
    EXPECT_EQ(EC_PARTIAL_OK, Run(Evict(4, {"file", "identified"})).status);
    EXPECT_EQ(0u, Locations(4).count("file"));
    EXPECT_TRUE(Locations(4).empty());
    EXPECT_EQ(0u, Retained("backend_changed"));
    ASSERT_NE(nullptr, legacy_replacement);
    EXPECT_TRUE(legacy_replacement->delete_batches.empty());

    // Replacing an admitted adaptive backend with a new adaptive backend instance before first Send
    // must skip physical release without leaving the original metadata behind.
    backend = Backend("store", {{ScriptedReply::kSuccess}});
    SetLocation(5, "file", DataStorageType::DATA_STORAGE_TYPE_NFS, {"nfs://files/5"});
    SetLocation(5, "admitted", type, {"pace://store/5?node_id=7&alloc_generation=5"});
    auto admitted_req = Request(5, {"file", "admitted"}, {});
    auto &admission = executor->Deletes();
    for (const auto &id : admitted_req.location_ids.front()) {
        admitted_req.demand.Add(admission.Describe(
            *Locations(5).at(id), kTestInstanceName.size(), DeleteSource::GC, {}, admitted_req.demand));
    }
    admitted_req.reservation = admission.TryReserve(DeleteSource::GC, admitted_req.demand);
    ASSERT_TRUE(admitted_req.reservation);
    admitted_req.free_busy = admitted_req.reservation->protocol;
    std::shared_ptr<FakeAdaptiveBackend> adaptive_replacement;
    files->on_delete = [&] {
        adaptive_replacement = std::make_shared<FakeAdaptiveBackend>("store");
        adaptive_replacement->replies = {{ScriptedReply::kSuccess}};
        data_storage_manager_->storage_map_["store"] = adaptive_replacement;
    };
    EXPECT_EQ(EC_PARTIAL_OK, Run(admitted_req).status);
    files->on_delete = nullptr;
    EXPECT_EQ(0u, Locations(5).count("file"));
    EXPECT_TRUE(Locations(5).empty());
    EXPECT_EQ(0u, Retained("backend_changed"));
    ASSERT_NE(nullptr, adaptive_replacement);
    EXPECT_TRUE(adaptive_replacement->calls.empty());

    // Admission may see a missing backend and select the ordinary reclaim fallback.
    SetLocation(6, "unregistered", type, {"pace://unregistered_store/6?size=4"});
    auto missing_req = Request(6, {"unregistered"}, {});
    missing_req.demand.Add(admission.Describe(
        *Locations(6).at("unregistered"), kTestInstanceName.size(), DeleteSource::GC, {}, missing_req.demand));
    missing_req.reservation = admission.TryReserve(DeleteSource::GC, missing_req.demand);
    ASSERT_TRUE(missing_req.reservation);
    missing_req.free_busy = missing_req.reservation->protocol;
    EXPECT_EQ(EC_PARTIAL_OK, Run(missing_req).status);
    EXPECT_TRUE(Locations(6).empty());
    EXPECT_EQ(0u, Retained("backend_unavailable"));
}

TEST_F(FreeBusyDeleteTest, GcRetriesOnlyPresentSpecsAndSharesTheStorageWithTrim) {
    auto pool = Backend("pool", {{ScriptedReply::kBusy, 1}, {ScriptedReply::kSuccess}});
    pool->skip_missing = true;
    SetLocation(1, "gc", type, {"pace://pool/1", "pace://pool/2"});
    SetLocation(2, "trim", type, {"pace://pool/3"});
    auto &admission = executor->Deletes();
    auto req = Request(1, {"gc"}, {"pace://pool/1"});
    auto gc_cost = admission.Describe(*Locations(1).at("gc"), kTestInstanceName.size(), DeleteSource::GC, {}, {});
    auto trim_cost = admission.Describe(*Locations(2).at("trim"), kTestInstanceName.size(), DeleteSource::Trim, {}, {});
    EXPECT_EQ(gc_cost.bucket, trim_cost.bucket);
    req.demand.Add(gc_cost);
    req.reservation = admission.TryReserve(DeleteSource::GC, req.demand);
    ASSERT_TRUE(req.reservation);
    req.free_busy = req.reservation->protocol;
    ASSERT_TRUE(req.free_busy);
    EXPECT_EQ(EC_OK, Run(req).status);
    EXPECT_EQ((std::vector<std::vector<std::string>>{{"pace://pool/2"}, {"pace://pool/2"}}), pool->calls);
    EXPECT_TRUE(Locations(1).empty());
}

TEST_F(FreeBusyDeleteTest, OrdinaryLocationsUseDeleteEvenWhenTheSameTaskRetriesAnotherStorage) {
    const auto nfs_type = DataStorageType::DATA_STORAGE_TYPE_NFS;
    auto nfs = AddBackend("files", nfs_type, true);
    auto &admission = executor->Deletes();
    std::shared_ptr<FakeAdaptiveBackend> pool;
    for (bool mixed : {false, true}) {
        const int64_t key = mixed ? 2 : 1;
        const std::string file = "nfs://files/" + std::to_string(key);
        SetLocation(key, "file", nfs_type, {"nfs://files/missing", file});
        std::vector<std::string> ids{"file"};
        if (mixed) {
            pool = Backend("pool", {{ScriptedReply::kBusy, 1}, {ScriptedReply::kSuccess}});
            SetLocation(key, "object", type, {"pace://pool/17"});
            ids.push_back("object");
        }
        auto req = Request(key, ids, {"nfs://files/missing"});
        const auto locations = Locations(key);
        for (const auto &id : ids) {
            req.demand.Add(
                admission.Describe(*locations.at(id), kTestInstanceName.size(), DeleteSource::GC, {}, req.demand));
        }
        req.reservation = admission.TryReserve(DeleteSource::GC, req.demand);
        ASSERT_TRUE(req.reservation);
        req.free_busy = req.reservation->protocol;
        EXPECT_EQ(mixed, req.free_busy != nullptr);
        ASSERT_EQ(EC_OK, Run(req).status);
        EXPECT_TRUE(Locations(key).empty());
    }
    EXPECT_EQ((std::vector<std::string>{"nfs://files/1", "nfs://files/2"}), DeletedUris(*nfs));
    EXPECT_EQ((std::vector<std::vector<std::string>>{{"pace://pool/17"}, {"pace://pool/17"}}), pool->calls);
    EXPECT_EQ(0u, pool->ordinary_calls);
}

TEST_F(FreeBusyDeleteTest, ReclaimerKeepsStatusOnlyChecksForOrdinaryLocationsWhenKeyMetadataChanges) {
    const auto nfs_type = DataStorageType::DATA_STORAGE_TYPE_NFS;
    auto files = AddBackend("files", nfs_type);
    auto pool = Backend("pool", {{ScriptedReply::kSuccess}});
    SetLocation(1, "file", nfs_type, {"nfs://files/1"});
    SetLocation(1, "object", type, {"pace://pool/17"});
    const auto locations = Locations(1);
    CacheLocationDelRequest req{kTestInstanceName, {1}, {{"file", "object"}}};
    req.expected_location_values = {{"", locations.at("object")->ToJsonString()}};
    auto &admission = executor->Deletes();
    for (const auto &id : req.location_ids.front()) {
        req.demand.Add(
            admission.Describe(*locations.at(id), kTestInstanceName.size(), DeleteSource::Reclaimer, "g", req.demand));
    }
    req.reservation = admission.TryReserve(DeleteSource::Reclaimer, req.demand);
    ASSERT_TRUE(req.reservation);
    req.free_busy = req.reservation->protocol;

    // Refresh both locations after the executor's read but before the status CAS.
    files->on_read_only_check = [&] { EXPECT_EQ(EC_OK, indexer->UpdateCacheKeyMeta(&context, {1}, "updated").ec); };
    ASSERT_EQ(EC_OK, Run(req).status);
    EXPECT_EQ((std::vector<std::string>{"nfs://files/1"}), DeletedUris(*files));
    EXPECT_TRUE(pool->calls.empty());
    EXPECT_EQ(0u, pool->ordinary_calls);
    const auto remaining = Locations(1);
    ASSERT_EQ(1u, remaining.size());
    EXPECT_EQ(CLS_SERVING, remaining.at("object")->status());
    EXPECT_EQ("updated", remaining.at("object")->cache_key_meta());
}

TEST_F(FreeBusyDeleteTest, NonAdaptiveBackendUsesStaticSourceLimitsWithoutReservingRetryMemory) {
    AddLegacyGuardedBackend("old");
    SetLocation(1, "loc", type, {"pace://old/1?size=10"});
    auto &admission = executor->Deletes();
    auto cost = admission.Describe(*Locations(1).at("loc"), 1, DeleteSource::GC, {}, {});
    EXPECT_FALSE(cost.adaptive_backend);
    EXPECT_EQ(0u, cost.retry_bytes);
    DeleteDemand full;
    full.Add(cost);
    auto lease = admission.TryReserve(DeleteSource::GC, full);
    ASSERT_TRUE(lease);
    EXPECT_FALSE(lease->protocol);
    EXPECT_EQ(0u, admission.resources->reserved.load());
}

TEST_F(FreeBusyDeleteTest, LegacyGuardedBackendSkipsUnsafeFreeAndCleansAdmittedMetadata) {
    auto old = AddLegacyGuardedBackend("old");
    auto current = Backend("current", {{ScriptedReply::kBusy, 1}, {ScriptedReply::kSuccess}});
    auto &admission = executor->Deletes();
    for (const bool mixed : {false, true}) {
        const int64_t key = mixed ? 2 : 1;
        SetLocation(key, "bare", type, {"pace://old/" + std::to_string(key)});
        SetLocation(key, "identified", type, {"pace://old/10", "pace://old/11?node_id=7&alloc_generation=5"});
        SetLocation(key, "malformed", type, {"pace://old/12?alloc_generation="});
        std::vector<std::string> ids{"bare", "identified", "malformed"};
        if (mixed) {
            SetLocation(key, "retry", type, {"pace://current/20"});
            ids.push_back("retry");
        }
        auto req = Request(key, ids, {});
        const auto locations = Locations(key);
        for (const auto &id : ids) {
            req.demand.Add(
                admission.Describe(*locations.at(id), kTestInstanceName.size(), DeleteSource::GC, {}, req.demand));
        }
        req.reservation = admission.TryReserve(DeleteSource::GC, req.demand);
        ASSERT_TRUE(req.reservation);
        req.free_busy = req.reservation->protocol;
        EXPECT_EQ(mixed, req.free_busy != nullptr);
        EXPECT_EQ(EC_PARTIAL_OK, Run(req).status);
        EXPECT_TRUE(Locations(key).empty());
        EXPECT_EQ(0u, admission.resources->reserved.load());
    }
    EXPECT_EQ((std::vector<std::string>{"pace://old/1", "pace://old/2"}), DeletedUris(*old));
    EXPECT_EQ((std::vector<std::vector<std::string>>{{"pace://current/20"}, {"pace://current/20"}}), current->calls);
}

TEST_F(FreeBusyDeleteTest, AdaptiveAndCompatibilityModesShareOutstandingSourceUsage) {
    DeleteLimits limits;
    limits.reclaimer_per_group_type = {2, 20};
    limits.sources[1].size.bytes = 1;
    limits.compatibility_sources[1].requests = 2;
    auto admission = std::make_shared<DeleteAdmission>(limits, data_storage_manager_, metrics_registry_);
    auto pool = Backend("pool", {});
    pool->capacity = {true, 1, 10, std::chrono::steady_clock::now()};
    CacheLocation loc("loc", CLS_SERVING, type, 1, {LocationSpec("spec", "pace://pool/1?size=10")});
    auto reserve = [&](DeleteSource source, const std::string &group, bool enabled) {
        DeleteDemand demand;
        demand.adaptive = enabled;
        const auto cost = admission->Describe(loc, 1, source, group, demand);
        if (!admission->TryAppend(source, demand, cost)) {
            return std::shared_ptr<DeleteReservation>{};
        }
        return admission->TryReserve(source, demand);
    };
    auto pending = reserve(DeleteSource::Reclaimer, "g", true);
    ASSERT_TRUE(pending && pending->protocol);
    const auto bytes = admission->resources->reserved.load();
    EXPECT_GT(bytes, 0u);
    EXPECT_FALSE(reserve(DeleteSource::Reclaimer, "other", true));
    auto first = reserve(DeleteSource::Reclaimer, "g", false);
    auto second = reserve(DeleteSource::Reclaimer, "g", false);
    ASSERT_TRUE(first && second && first->protocol && second->protocol);
    EXPECT_FALSE(first->protocol->on_feedback);
    EXPECT_FALSE(reserve(DeleteSource::Reclaimer, "g", false));
    EXPECT_TRUE(reserve(DeleteSource::Reclaimer, "other", false));
    auto gc = reserve(DeleteSource::GC, "g", false);
    auto gc2 = reserve(DeleteSource::GC, "other", false);
    EXPECT_TRUE(gc && gc2);
    EXPECT_FALSE(reserve(DeleteSource::GC, "g", false));
    EXPECT_EQ(5 * bytes, admission->resources->reserved.load());
    pending->Finish();
    EXPECT_EQ(4 * bytes, admission->resources->reserved.load());
    EXPECT_TRUE(reserve(DeleteSource::Reclaimer, "g", true));
    EXPECT_FALSE(reserve(DeleteSource::GC, "g", true));
    EXPECT_FALSE(reserve(DeleteSource::Reclaimer, "g", false));
    first->Finish();
    EXPECT_TRUE(reserve(DeleteSource::Reclaimer, "g", false));
}

TEST_F(FreeBusyDeleteTest, FixedPacingKeepsConditionalFreeAndDoesNotFeedTheDynamicWindow) {
    auto backend = Backend("current", {{ScriptedReply::kBusy, 1}, {ScriptedReply::kSuccess}});
    backend->allow_ordinary_delete = false;
    const std::string uri = "pace://current/1?alloc_generation=5&node_id=7";
    SetLocation(1, "current", type, {uri});
    auto req = Request(1, {"current"}, {});
    req.demand.adaptive = false;
    auto &admission = executor->Deletes();
    req.demand.Add(admission.Describe(*Locations(1).at("current"), 1, DeleteSource::GC, {}, req.demand));
    ASSERT_TRUE(admission.resources->Reserve(admission.resources->memory_limit));
    DeleteBlockReason blocked;
    EXPECT_FALSE(admission.TryReserve(DeleteSource::GC, req.demand, &blocked));
    EXPECT_EQ(DeleteBlockReason::Memory, blocked);
    EXPECT_EQ(CLS_SERVING, Locations(1).at("current")->status());
    admission.resources->reserved.fetch_sub(admission.resources->memory_limit);
    req.reservation = admission.TryReserve(DeleteSource::GC, req.demand);
    ASSERT_TRUE(req.reservation);
    req.free_busy = req.reservation->protocol;
    ASSERT_TRUE(req.free_busy);
    EXPECT_FALSE(req.free_busy->on_feedback);
    EXPECT_EQ(backend, req.reservation->ExpectedBackend("current").lock());
    EXPECT_EQ(EC_OK, Run(req).status);
    EXPECT_EQ((std::vector<std::vector<std::string>>{{uri}, {uri}}), backend->calls);
    EXPECT_EQ(0u, backend->ordinary_calls);
    EXPECT_TRUE(Locations(1).empty());
    EXPECT_EQ(0u, admission.resources->reserved.load());
    EXPECT_EQ(0u, admission.buckets_.count("storage/current"));
}

TEST_F(FreeBusyDeleteTest, FixedPacingTrimKeepsAllocationIdentity) {
    auto backend = Backend("pool", {{ScriptedReply::kSuccess}});
    backend->allow_ordinary_delete = false;
    const std::string uri = "pace://pool/42?alloc_generation=41&node_id=7";
    SetLocation(1, "target", type, {uri});
    CacheMetaDelRequest page{kTestInstanceName, {1}};
    std::future<PlanExecuteResult> result;
    ASSERT_EQ(EC_OK,
              executor->SubmitTrimPage(
                  &context,
                  page,
                  indexer,
                  executor->Deletes().Generation(),
                  [&](std::future<PlanExecuteResult> value) {
                      result = std::move(value);
                      return true;
                  },
                  {},
                  false));
    ASSERT_TRUE(result.valid());
    EXPECT_EQ(EC_OK, result.get().status);
    EXPECT_TRUE(Locations(1).empty());
    EXPECT_EQ((std::vector<std::vector<std::string>>{{uri}}), backend->calls);
    EXPECT_EQ(0u, backend->ordinary_calls);
    EXPECT_EQ(0u, executor->Deletes().resources->reserved.load());
}

TEST_F(FreeBusyDeleteTest, MalformedLeadingSpecAndEventReportDoNotBypassOrConsumeAdaptiveStorage) {
    auto pool = Backend("pool", {{ScriptedReply::kSuccess}});
    auto &admission = executor->Deletes();

    // EventReport locations whose reporter host collides with an adaptive storage unique name
    // must not consume physical storage admission quota or retry memory.
    CacheLocation event_loc("ev",
                            CLS_SERVING,
                            DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                            1,
                            {LocationSpec("tp0", "event_report://pool/1?size=10")});
    const auto event_cost = admission.Describe(event_loc, kTestInstanceName.size(), DeleteSource::GC, {}, {});
    EXPECT_FALSE(event_cost.adaptive_backend);
    EXPECT_TRUE(event_cost.storage.empty());
    EXPECT_TRUE(event_cost.bucket.empty());
    EXPECT_EQ(0u, event_cost.retry_bytes);

    // Malformed first spec followed by an identified adaptive spec must skip physical release as a whole
    // without falling back to ordinary Delete.
    SetLocation(1, "malformed_first", type, {"pace:///2", "pace://pool/1?node_id=7&alloc_generation=23"});
    auto req = Request(1, {"malformed_first"}, {});
    req.demand.Add(admission.Describe(
        *Locations(1).at("malformed_first"), kTestInstanceName.size(), DeleteSource::GC, {}, req.demand));
    req.reservation = admission.TryReserve(DeleteSource::GC, req.demand);
    ASSERT_TRUE(req.reservation);
    req.free_busy = req.reservation->protocol;
    EXPECT_EQ(EC_PARTIAL_OK, Run(req).status);
    EXPECT_EQ(0u, pool->ordinary_calls);
    EXPECT_TRUE(pool->calls.empty());
    EXPECT_TRUE(Locations(1).empty());
    EXPECT_EQ(1u, Outcomes("storage_failed"));

    // Item-level kBusy without batch-level busy_count still backs off and reports feedback.
    pool->omit_busy_count = true;
    pool->replies = {{ScriptedReply::kBusy, 15}, {ScriptedReply::kSuccess}};
    SetLocation(2, "item_busy", type, {"pace://pool/2?size=4"});
    auto busy_req = Request(2, {"item_busy"}, {});
    busy_req.demand.Add(admission.Describe(
        *Locations(2).at("item_busy"), kTestInstanceName.size(), DeleteSource::GC, {}, busy_req.demand));
    busy_req.reservation = admission.TryReserve(DeleteSource::GC, busy_req.demand);
    ASSERT_TRUE(busy_req.reservation);
    busy_req.free_busy = busy_req.reservation->protocol;
    uint64_t reported_wait = 0;
    const auto orig_fb = busy_req.free_busy->on_feedback;
    busy_req.free_busy->on_feedback = [&](const std::string &storage, uint64_t wait_ms) {
        reported_wait = std::max(reported_wait, wait_ms);
        orig_fb(storage, wait_ms);
    };
    EXPECT_EQ(EC_OK, Run(busy_req).status);
    EXPECT_GE(reported_wait, 15u);
    EXPECT_TRUE(Locations(2).empty());
}

TEST_F(FreeBusyDeleteTest, InvalidLocationRollsBackOnlyItsOwnStagedSpecs) {
    auto pool = Backend("pool", {{ScriptedReply::kSuccess}});
    SetLocation(1, "before", type, {"pace://pool/1"});
    SetLocation(1, "invalid", type, {"pace://pool/2", "pace://other_host/3"});
    SetLocation(1, "after", type, {"pace://pool/4"});
    EXPECT_EQ(EC_PARTIAL_OK, Run(Evict(1, {"before", "invalid", "after"})).status);
    EXPECT_EQ((std::vector<std::vector<std::string>>{{"pace://pool/1", "pace://pool/4"}}), pool->calls);
    EXPECT_TRUE(Locations(1).empty());
    EXPECT_EQ(1u, Outcomes("storage_failed"));
}

TEST_F(FreeBusyDeleteTest, MixedSpecOutcomesRetryOnlyBusySpecsBeforeCleanup) {
    const std::string first_uri = "pace://pool/11";
    const std::string second_uri = "pace://pool/42?alloc_generation=18446744073709551615&node_id=70000";
    const std::string third_uri = "pace://pool/21";
    auto backend = Backend("pool",
                           {{ScriptedReply::kCustomItems,
                             1,
                             false,
                             {{DataStorageDeleteOutcome::kDeleted, EC_OK, nullptr},
                              {DataStorageDeleteOutcome::kBusy, EC_ERROR, nullptr},
                              {DataStorageDeleteOutcome::kDeleted, EC_OK, nullptr}}},
                            {ScriptedReply::kSuccess, 0, true}});
    SetLocation(101, "mixed", type, {first_uri, second_uri});
    SetLocation(101, "independent", type, {third_uri});
    backend->on_retry = [&] {
        auto locs = Locations(101);
        EXPECT_EQ(0u, locs.count("independent"));
        EXPECT_EQ(1u, locs.count("mixed"));
    };
    ASSERT_EQ(EC_OK, Run(Evict(101, {"mixed", "independent"})).status);
    ASSERT_EQ(2u, backend->calls.size());
    EXPECT_EQ((std::vector<std::string>{second_uri}), backend->calls.back());
    EXPECT_TRUE(Locations(101).empty());
    EXPECT_EQ(0u, resources->reserved.load());
}

TEST_F(FreeBusyDeleteTest, CleansMixedLocationWhenOneSpecIsRejectedAndAnotherLaterSucceeds) {
    auto backend = Backend("pool",
                           {{ScriptedReply::kCustomItems,
                             1,
                             false,
                             {{DataStorageDeleteOutcome::kBusy, EC_ERROR, nullptr},
                              {DataStorageDeleteOutcome::kFailed, EC_ERROR, "protocol_rejected"}}},
                            {ScriptedReply::kSuccess}});
    SetLocation(1, "mixed", type, {"pace://pool/1", "pace://pool/2"});
    EXPECT_EQ(EC_PARTIAL_OK, Run(Evict(1, {"mixed"})).status);
    EXPECT_EQ((std::vector<std::vector<std::string>>{{"pace://pool/1", "pace://pool/2"}, {"pace://pool/1"}}),
              backend->calls);
    EXPECT_TRUE(Locations(1).empty());
    EXPECT_EQ(1u, Outcomes("storage_failed"));
    EXPECT_EQ(
        1u,
        metrics_registry_->GetCounter("cache_reclaimer.delete_failed_specs", {{"reason", "protocol_rejected"}}).Get());
    EXPECT_EQ(0u, resources->reserved.load());
}

TEST_F(FreeBusyDeleteTest, MixedFailureSurvivesTargetReplacementDuringBusyBackoff) {
    using Outcome = DataStorageDeleteOutcome;
    auto backend =
        Backend("pool",
                {{ScriptedReply::kCustomItems,
                  1,
                  false,
                  {{Outcome::kFailed, EC_ERROR, "protocol_rejected"}, {Outcome::kBusy, EC_ERROR, nullptr}}}});
    SetLocation(1, "loc", type, {"pace://pool/1", "pace://pool/2"});
    backend->on_first = [&] { SetLocation(1, "loc", type, {"pace://pool/3?size=6"}, CLS_DELETING); };

    EXPECT_EQ(EC_PARTIAL_OK, Run(Evict(1, {"loc"})).status);
    EXPECT_EQ(1u, backend->calls.size());
    EXPECT_EQ("pace://pool/3?size=6", Locations(1).at("loc")->SpecUriString(0));
    EXPECT_EQ(
        1u,
        metrics_registry_->GetCounter("cache_reclaimer.delete_failed_specs", {{"reason", "protocol_rejected"}}).Get());
    EXPECT_EQ(0u, Outcomes("storage_failed"));
    EXPECT_EQ(0u, resources->reserved.load());
}

TEST_F(FreeBusyDeleteTest, UnconfirmedReleaseIsCountedSeparatelyFromSuccessfulCleanup) {
    auto backend = Backend("pool",
                           {{ScriptedReply::kCustomItems,
                             1,
                             false,
                             {{DataStorageDeleteOutcome::kDeleted, EC_OK, nullptr},
                              {DataStorageDeleteOutcome::kBusy, EC_ERROR, nullptr},
                              {DataStorageDeleteOutcome::kDeleted, EC_OK, nullptr}}},
                            {ScriptedReply::kReleaseUnconfirmed}});
    SetLocation(1, "mixed", type, {"pace://pool/1", "pace://pool/2"});
    SetLocation(1, "ok", type, {"pace://pool/3"});
    EXPECT_EQ(EC_PARTIAL_OK, Run(Evict(1, {"mixed", "ok"})).status);
    auto remaining = Locations(1);
    ASSERT_TRUE(remaining.empty());
    EXPECT_EQ(1u, Outcomes("released"));
    ASSERT_EQ(2u, backend->calls.size());
    EXPECT_EQ((std::vector<std::string>{"pace://pool/2"}), backend->calls.back());
    EXPECT_EQ(1u, resources->busy_replies.load());
    EXPECT_EQ(1u, resources->retry_attempts.load());
    EXPECT_FALSE(feedback.at("pool").second);
    EXPECT_EQ(1u, Outcomes("storage_failed"));
    EXPECT_EQ(0u, resources->reserved.load());
}

TEST_F(FreeBusyDeleteTest, RouteRetriesOnlyUndispatchedItemsWithoutBusyFeedback) {
    using Outcome = DataStorageDeleteOutcome;
    const DataStorageDeleteItemResult route{Outcome::kRouteUnavailable, EC_ERROR, "route_unknown"};
    auto backend = Backend("pool",
                           {{ScriptedReply::kCustomItems, 0, false, {route, {Outcome::kDeleted, EC_OK}}},
                            {ScriptedReply::kCustomItems, 0, false, {route}},
                            {ScriptedReply::kCustomItems, 0, false, {route}}});
    const std::string uri = "pace://pool/1?alloc_generation=5&node_id=11&size=8";
    SetLocation(1, "bad", type, {uri});
    SetLocation(1, "ok", type, {"pace://pool/2?size=4"});
    backend->on_retry = [&] { EXPECT_EQ(0u, Locations(1).count("ok")); };
    EXPECT_EQ(EC_PARTIAL_OK, Run(Evict(1, {"bad", "ok"})).status);
    ASSERT_EQ(3u, backend->calls.size());
    EXPECT_EQ((std::vector<std::string>{uri}), backend->calls[1]);
    EXPECT_EQ(backend->calls[1], backend->calls[2]);
    EXPECT_TRUE(feedback.empty());
    EXPECT_TRUE(Locations(1).empty());
    EXPECT_EQ(0u, indexer->GetStorageUsageByType(type));
    EXPECT_EQ(1u, Outcomes("storage_failed"));
    EXPECT_EQ(1u, Outcomes("released"));
}

TEST_F(FreeBusyDeleteTest, RouteRecoveryRetriesWithOriginalIdentity) {
    const DataStorageDeleteItemResult route{DataStorageDeleteOutcome::kRouteUnavailable, EC_ERROR, "route_unknown"};
    auto backend = Backend("pool", {{ScriptedReply::kCustomItems, 0, false, {route}}, {ScriptedReply::kSuccess}});
    const std::string uri = "pace://pool/7?alloc_generation=9&node_id=11&size=8";
    SetLocation(1, "loc", type, {uri});
    EXPECT_EQ(EC_OK, Run(Evict(1, {"loc"})).status);
    EXPECT_EQ((std::vector<std::vector<std::string>>{{uri}, {uri}}), backend->calls);
    EXPECT_TRUE(feedback.empty());
    EXPECT_TRUE(Locations(1).empty());
    EXPECT_EQ(0u, Outcomes("storage_failed"));
    EXPECT_EQ(1u, Outcomes("released"));
}

TEST_F(FreeBusyDeleteTest, DemotionDuringRejectedFreePreventsMetadataDeletion) {
    auto backend = Backend("pool", {{ScriptedReply::kRejected}});
    SetLocation(1, "loc", type, {"pace://pool/7?alloc_generation=9&node_id=11&size=8"});
    backend->on_first = [&] { ++resources->generation; };
    EXPECT_EQ(EC_PARTIAL_OK, Run(Evict(1, {"loc"})).status);
    EXPECT_EQ(CLS_DELETING, Locations(1).at("loc")->status());
    EXPECT_EQ(8u, indexer->GetStorageUsageByType(type));
    EXPECT_EQ(0u, Outcomes("storage_failed"));
    EXPECT_EQ(1u, Retained("cancelled"));
}

TEST_F(FreeBusyDeleteTest, EpochChangeDuringRejectedFreePreventsMetadataDeletion) {
    auto epoch = std::make_shared<std::atomic<uint64_t>>(1);
    executor->SetPrimaryEpochProvider([epoch] { return epoch->load(); });
    auto backend = Backend("pool", {{ScriptedReply::kRejected}});
    SetLocation(1, "loc", type, {"pace://pool/7?alloc_generation=9&node_id=11&size=8"});
    backend->on_first = [epoch] { epoch->store(2); };
    EXPECT_EQ(EC_PARTIAL_OK, Run(Evict(1, {"loc"})).status);
    EXPECT_EQ(CLS_DELETING, Locations(1).at("loc")->status());
    EXPECT_EQ(8u, indexer->GetStorageUsageByType(type));
    EXPECT_EQ(0u, Outcomes("storage_failed"));
    EXPECT_EQ(1u, Retained("cancelled"));
}

TEST_F(FreeBusyDeleteTest, CancelledRetryCannotRetireANewAllocationOrDetachedInstance) {
    auto backend = Backend("pool", {{ScriptedReply::kBusy, 1}});
    const std::string uri = "pace://pool/1?alloc_generation=1&node_id=7&size=8";
    SetLocation(1, "loc", type, {uri});
    backend->on_first = [&] {
        SetLocation(1, "loc", type, {"pace://pool/1?alloc_generation=2&node_id=7&size=6"}, CLS_DELETING);
        ++resources->generation;
    };
    EXPECT_EQ(EC_PARTIAL_OK, Run(Evict(1, {"loc"})).status);
    EXPECT_EQ(1u, backend->calls.size());
    EXPECT_EQ(6u, indexer->GetStorageUsageByType(type));
    EXPECT_EQ(0u, Outcomes("changed"));
    EXPECT_EQ(1u, Retained("cancelled"));

    backend = Backend("pool", {{ScriptedReply::kBusy, 1}});
    SetLocation(2, "loc", type, {uri});
    backend->on_first = [&] {
        EXPECT_EQ(indexer, meta_manager_->ExtractMetaIndexer(kTestInstanceName));
    };
    EXPECT_EQ(EC_PARTIAL_OK, Run(Evict(2, {"loc"})).status);
    EXPECT_EQ(1u, backend->calls.size());
    EXPECT_EQ(1u, Retained("instance_changed"));
    ASSERT_TRUE(meta_manager_->RestoreMetaIndexer(kTestInstanceName, indexer));
    EXPECT_EQ(CLS_DELETING, Locations(2).at("loc")->status());
    EXPECT_EQ(0u, resources->reserved.load());
}

TEST_F(FreeBusyDeleteTest, WholeBatchAndPartialFailuresRetireMetadataInBothPacingModes) {
    using Outcome = DataStorageDeleteOutcome;
    Stub log_stub;
    log_stub.set(ADDR(LoggerBroker, Log), CapturePhysicalDeleteWarnings);
    auto &admission = executor->Deletes();
    for (bool adaptive : {false, true}) {
        for (const auto &failure :
             std::vector<DataStorageDeleteItemResult>{{Outcome::kRouteUnavailable, EC_ERROR, "route_unknown"},
                                                      {Outcome::kFailed, EC_ERROR, "protocol_rejected"},
                                                      {Outcome::kFailed, EC_ERROR, "release_unconfirmed"},
                                                      {Outcome::kBusy, EC_ERROR, nullptr}}) {
            std::vector<DataStorageDeleteItemResult> items(1000, {Outcome::kDeleted, EC_OK, nullptr});
            const bool route = failure.outcome == Outcome::kRouteUnavailable;
            const size_t failed_count = route ? items.size() : 10;
            std::fill_n(items.begin(), failed_count, failure);
            const ScriptedReply reply{ScriptedReply::kCustomItems, route ? 0u : UINT64_MAX, false, std::move(items)};
            auto backend = Backend("pool", std::vector<ScriptedReply>(route ? 3 : 1, reply));
            const auto failed_before = Outcomes("storage_failed");
            const auto released_before = Outcomes("released");
            CacheLocationDelRequest req{kTestInstanceName, {}, {}};
            req.demand.adaptive = adaptive;
            for (int64_t key = 1; key <= 1000; ++key) {
                auto uri = "pace://pool/" + std::to_string(key) +
                           "?alloc_generation=9&node_id=" + (key <= 10 ? "7" : "8") + "&size=8";
                SetLocation(key, "loc", type, {uri});
                req.block_keys.push_back(key);
                req.location_ids.push_back({"loc"});
                req.demand.Add(admission.Describe(
                    *Locations(key).at("loc"), kTestInstanceName.size(), DeleteSource::GC, {}, req.demand));
            }
            req.reservation = admission.TryReserve(DeleteSource::GC, req.demand);
            ASSERT_TRUE(req.reservation);
            req.free_busy = req.reservation->protocol;
            ASSERT_TRUE(req.free_busy);
            physical_delete_warnings.clear();
            EXPECT_EQ(EC_PARTIAL_OK, Run(req).status);
            ASSERT_EQ(1u, physical_delete_warnings.size());
            EXPECT_THAT(physical_delete_warnings.front(),
                        testing::HasSubstr("failed_specs[" + std::to_string(failed_count) + "]"));
            ASSERT_EQ(route ? 3u : 1u, backend->calls.size());
            ASSERT_EQ(1000u, backend->calls.front().size());
            if (route) {
                EXPECT_EQ(backend->calls.front(), backend->calls[1]);
                EXPECT_EQ(backend->calls.front(), backend->calls[2]);
            }
            EXPECT_EQ(failed_before + failed_count, Outcomes("storage_failed"));
            EXPECT_EQ(released_before + 1000 - failed_count, Outcomes("released"));
            EXPECT_EQ(0u, indexer->GetStorageUsageByType(type));
            EXPECT_EQ(0u, admission.resources->reserved.load());
            CacheLocationMapVector maps;
            ASSERT_EQ(EC_OK, searcher->BatchGetLocation(&context, req.block_keys, {}, maps));
            ASSERT_EQ(1000u, maps.size());
            EXPECT_TRUE(std::all_of(maps.begin(), maps.end(), [](const auto &m) { return m.empty(); }));
        }
    }
    EXPECT_EQ(
        Outcomes("storage_failed") * 8,
        metrics_registry_->GetCounter("cache_reclaimer.delete_result_bytes", {{"outcome", "storage_failed"}}).Get());
}

TEST_F(FreeBusyDeleteTest, FailedFreeCannotRetireReplacedAllocation) {
    auto backend = Backend("pool", {{ScriptedReply::kRejected}});
    SetLocation(1, "loc", type, {"pace://pool/7?alloc_generation=1&node_id=8&size=5"});
    backend->on_first = [&] {
        SetLocation(1, "loc", type, {"pace://pool/7?alloc_generation=2&node_id=8&size=6"}, CLS_DELETING);
    };
    EXPECT_EQ(EC_PARTIAL_OK, Run(Evict(1, {"loc"})).status);
    EXPECT_EQ(6u, indexer->GetStorageUsageByType(type));
    EXPECT_EQ(1u, Outcomes("changed"));
    EXPECT_EQ(0u, Outcomes("storage_failed"));
}

TEST_F(FreeBusyDeleteTest, ChangedTargetUriBeforeRetryIsSkippedWithoutDeletingNewAllocation) {
    auto backend = Backend("pool", {{ScriptedReply::kBusy, 1}});
    SetLocation(2, "changed", type, {"pace://pool/5?node_id=7&alloc_generation=1"});
    backend->on_first = [&] {
        SetLocation(2, "changed", type, {"pace://pool/5?node_id=7&alloc_generation=2"}, CLS_DELETING);
    };
    EXPECT_EQ(EC_OK, Run(Evict(2, {"changed"})).status);
    EXPECT_EQ(1u, backend->calls.size());
    EXPECT_EQ(1u, Locations(2).count("changed"));
}

TEST_F(FreeBusyDeleteTest, CapacityWindowTracksBackendLoadAndKeepsConfiguredCeilings) {
    using Clock = std::chrono::steady_clock;
    auto backend = Backend("dram", {});
    auto &admission = executor->Deletes();
    CacheLocation loc("loc", CLS_SERVING, type, 1, {LocationSpec("spec", "pace://dram/1?size=1")});
    const auto reserve = [&](DeleteAdmission &controller, DeleteSize size) {
        auto cost = controller.Describe(loc, 1, DeleteSource::GC, {}, {});
        cost.size = size;
        DeleteDemand demand;
        demand.Add(cost);
        return controller.TryReserve(DeleteSource::GC, demand);
    };
    EXPECT_TRUE(reserve(admission, {1800, 50ULL << 30}));
    EXPECT_FALSE(reserve(admission, {1801, 1}));
    backend->capacity = {true, 7200, 200ULL << 30, Clock::now()};
    auto first = reserve(admission, {7200, 200ULL << 30});
    ASSERT_TRUE(first);
    EXPECT_FALSE(reserve(admission, {1, 1}));
    backend->capacity = {true, 360000, 2000ULL << 30, Clock::now()};
    auto more = reserve(admission, {300000 - 7200, 1800ULL << 30});
    ASSERT_TRUE(more);
    EXPECT_FALSE(reserve(admission, {1, 1}));
    backend->capacity = {true, 1800, 50ULL << 30, Clock::now()};
    more->Finish();
    EXPECT_FALSE(reserve(admission, {1, 1})); // Outstanding work survives a scale-in.
    first->Finish();
    EXPECT_FALSE(reserve(admission, {2, (50ULL << 30) + 1}));
    EXPECT_TRUE(reserve(admission, {1, (50ULL << 30) + 1})); // One indivisible Location fits the hard limit.
    backend->capacity = {true, 72000, 2000ULL << 30, Clock::now()};
    EXPECT_FALSE(reserve(admission, {2, 2ULL << 40}));
    backend->capacity = {true, 73800, 2050ULL << 30, Clock::now()};
    EXPECT_TRUE(reserve(admission, {2, 2ULL << 40}));
    EXPECT_FALSE(reserve(admission, {1, (2ULL << 40) + 1}));
    backend->capacity = {true, UINT64_MAX, UINT64_MAX, Clock::now()};
    EXPECT_TRUE(reserve(admission, admission.limits.reclaimer_per_group_type));
    EXPECT_FALSE(reserve(admission, {admission.limits.reclaimer_per_group_type.locations + 1, 1}));
    backend->capacity = {true, 0, 50ULL << 30, Clock::now()};
    auto probe = reserve(admission, {1, 1});
    ASSERT_TRUE(probe);
    EXPECT_FALSE(reserve(admission, {1, 1}));
    probe->Finish();

    // Zero byte capacity on a reported observation also restricts concurrency to a single probe Location.
    backend->capacity = {true, 100, 0, Clock::now()};
    probe = reserve(admission, {1, 1024});
    ASSERT_TRUE(probe);
    EXPECT_FALSE(reserve(admission, {1, 1}));
    probe->Finish();

    // Unreported capacity imposes no dynamic limit below the hard ceiling.
    backend->capacity = {false, 0, 0, {}};
    EXPECT_TRUE(reserve(admission, admission.limits.reclaimer_per_group_type));

    DeleteDemand disabled;
    disabled.adaptive = false;
    auto cost = admission.Describe(loc, 1, DeleteSource::GC, {}, disabled);
    cost.size = {admission.limits.reclaimer_per_group_type.locations + 1,
                 admission.limits.reclaimer_per_group_type.bytes + 1};
    disabled.Add(cost);
    auto ordinary = admission.TryReserve(DeleteSource::GC, disabled);
    ASSERT_TRUE(ordinary);
    EXPECT_TRUE(ordinary->protocol);
    EXPECT_FALSE(ordinary->protocol->on_feedback);
}

TEST_F(FreeBusyDeleteTest, PerGroupScalesShareStorageUsageAndBusyRecovery) {
    using Clock = std::chrono::steady_clock;
    auto backend = Backend("pool", {});
    backend->capacity = {true, 8, 80, Clock::now()};
    auto &admission = executor->Deletes();
    CacheLocation loc("loc", CLS_SERVING, type, 1, {LocationSpec("spec", "pace://pool/1?size=10")});
    InstanceGroup group;
    group.set_adaptive_reclaim_locations_scale(1.0);
    DeleteDemand large;
    large.scale = ReclaimWindowScale(&group);
    EXPECT_DOUBLE_EQ(1.0, large.scale.bytes);
    auto cost = admission.Describe(loc, 1, DeleteSource::Reclaimer, "g", large);
    cost.size = {8, 80};
    ASSERT_TRUE(admission.TryAppend(DeleteSource::Reclaimer, large, cost));
    auto pending = admission.TryReserve(DeleteSource::Reclaimer, large);
    ASSERT_TRUE(pending);

    // A live update affects new batches only. Another group on the same storage
    // uses the same pending count, even if its scale is different.
    group.set_adaptive_reclaim_locations_scale(0.25);
    group.set_adaptive_reclaim_bytes_scale(0.25);
    DeleteDemand small;
    small.scale = ReclaimWindowScale(&group);
    cost.size = {2, 20};
    EXPECT_FALSE(admission.TryAppend(DeleteSource::GC, small, cost));
    pending->RetainStorageBatches({"pool"});
    pending->Feedback("pool", 100);
    pending->Finish();
    auto &bucket = admission.buckets_.at("storage/pool");
    EXPECT_EQ(7u, bucket.effective.locations);
    EXPECT_EQ(76u, bucket.effective.bytes);
    EXPECT_FALSE(admission.TryAppend(DeleteSource::GC, small, cost));
    bucket.cooldown = bucket.observe = Clock::now();
    cost.size = {2, 21};
    EXPECT_FALSE(admission.TryAppend(DeleteSource::GC, small, cost));
    cost.size = {3, 1};
    EXPECT_FALSE(admission.TryAppend(DeleteSource::GC, small, cost));
    cost.size = {2, 20};
    ASSERT_TRUE(admission.TryAppend(DeleteSource::GC, small, cost));
    EXPECT_FALSE(admission.TryReserve(DeleteSource::Trim, large));
    auto accepted = admission.TryReserve(DeleteSource::GC, small);
    ASSERT_TRUE(accepted);
    accepted->Feedback("pool", 0);
    accepted->Finish();
    EXPECT_TRUE(admission.TryReserve(DeleteSource::Trim, large));

    group.set_adaptive_reclaim_locations_scale(0.0);
    EXPECT_DOUBLE_EQ(1.0, ReclaimWindowScale(&group).locations);
    EXPECT_DOUBLE_EQ(0.25, ReclaimWindowScale(&group).bytes);
    group.set_adaptive_reclaim_bytes_scale(0.0);
    EXPECT_DOUBLE_EQ(1.0, ReclaimWindowScale(&group).bytes);
    EXPECT_DOUBLE_EQ(0.95, ReclaimWindowScale(&group).decay_factor);
    group.set_adaptive_reclaim_decay_factor(0.8);
    EXPECT_DOUBLE_EQ(0.8, ReclaimWindowScale(&group).decay_factor);
    group.set_adaptive_reclaim_decay_factor(0.0);
    EXPECT_DOUBLE_EQ(0.95, ReclaimWindowScale(&group).decay_factor);
}

TEST_F(FreeBusyDeleteTest, ScaleSettingsCanAmplifyBeyondBaselineAndCapWithoutOverflow) {
    auto backend = Backend("pool", {});
    backend->capacity = {true, 100, 1000, std::chrono::steady_clock::now()};
    auto &admission = executor->Deletes();
    const auto reserve = [&](ReclaimScale scale, DeleteSize size) {
        DeleteDemand request;
        request.scale = scale;
        request.Add({"pool", "storage/pool", size, 0, backend, true});
        return admission.TryReserve(DeleteSource::GC, request);
    };
    // Amplifying > 1.0 expands beyond the 100/1000 baseline.
    auto amplified = reserve({3.0, 2.0}, {300, 2000});
    ASSERT_TRUE(amplified);
    EXPECT_FALSE(reserve({3.0, 2.0}, {1, 1}));
    amplified->Finish();

    const auto cap = admission.limits.reclaimer_per_group_type;
    EXPECT_FALSE(reserve({1e30, 0.02}, {2, 21}));
    EXPECT_FALSE(reserve({0.02, 1e30}, {3, 1}));
    auto full = reserve({1e30, 1e30}, cap);
    ASSERT_TRUE(full);
    EXPECT_FALSE(reserve({1e30, 1e30}, {1, 1}));
}

TEST_F(FreeBusyDeleteTest, SmallGroupBusyHalvesStorageUsageRegardlessOfLastAdmissionCheck) {
    using Clock = std::chrono::steady_clock;
    auto backend = Backend("pool", {});
    backend->capacity = {true, 1800, 18000, Clock::now()};
    auto &admission = executor->Deletes();
    const auto demand = [&](double scale, uint64_t count) {
        DeleteDemand request;
        request.scale = {scale, scale};
        request.Add({"pool", "storage/pool", {count, 10 * count}, 0, backend, true});
        return request;
    };
    const auto blocks = [&](const char *source, const char *reason) {
        return metrics_registry_
            ->GetCounter("delete_admission.window_block_count", {{"source", source}, {"reason", reason}})
            .Get();
    };
    const double small_scale = 100.0 / 1800.0;
    auto small = admission.TryReserve(DeleteSource::GC, demand(small_scale, 10));
    auto large = admission.TryReserve(DeleteSource::Reclaimer, demand(1.0, 1190));
    ASSERT_TRUE(small && large);
    EXPECT_FALSE(admission.TryReserve(DeleteSource::GC, demand(small_scale, 1)));
    EXPECT_EQ(1u, blocks("gc", "group"));
    small->Feedback("pool", 60000);
    auto &bucket = admission.buckets_.at("storage/pool");
    EXPECT_EQ(1140u, bucket.effective.locations);
    EXPECT_EQ(11400u, bucket.effective.bytes);
    small->Finish();
    large->Finish();

    EXPECT_FALSE(admission.TryReserve(DeleteSource::Trim, demand(small_scale, 1)));
    EXPECT_EQ(1u, blocks("trim", "cooldown"));
    bucket.cooldown = bucket.observe = Clock::now();
    EXPECT_FALSE(admission.TryReserve(DeleteSource::GC, demand(small_scale, 101)));
    EXPECT_EQ(2u, blocks("gc", "group"));
    EXPECT_FALSE(admission.TryReserve(DeleteSource::Reclaimer, demand(1.0, 1141)));
    EXPECT_EQ(1u, blocks("reclaimer", "recovery"));
    auto second = admission.TryReserve(DeleteSource::GC, demand(small_scale, 10));
    auto rest = admission.TryReserve(DeleteSource::Reclaimer, demand(1.0, 1130));
    ASSERT_TRUE(second && rest);
    second->Feedback("pool", 60000);
    EXPECT_EQ(1083u, bucket.effective.locations);
    EXPECT_EQ(10830u, bucket.effective.bytes);
    admission.SetPaused(true);
    EXPECT_DOUBLE_EQ(0.0, bucket.recovery_scale.locations);
    EXPECT_DOUBLE_EQ(0.0, bucket.recovery_scale.bytes);
}

TEST_F(FreeBusyDeleteTest, BusyAfterGroupUpdateDoesNotRestoreTheReservationsOldWindow) {
    using Clock = std::chrono::steady_clock;
    auto backend = Backend("pool", {});
    backend->capacity = {true, 1800, 18000, Clock::now()};
    auto &admission = executor->Deletes();
    InstanceGroup group;
    group.set_adaptive_reclaim_locations_scale(1.0);
    group.set_adaptive_reclaim_bytes_scale(1.0);
    const auto reserve = [&](uint64_t count) {
        DeleteDemand request;
        request.scale = ReclaimWindowScale(&group);
        request.Add({"pool", "storage/pool", {count, 10 * count}, 0, backend, true});
        return admission.TryReserve(DeleteSource::Reclaimer, request);
    };
    auto previous = reserve(80);
    ASSERT_TRUE(previous);
    group.set_adaptive_reclaim_locations_scale(100.0 / 1800.0);
    group.set_adaptive_reclaim_bytes_scale(1000.0 / 18000.0);
    EXPECT_FALSE(reserve(21));
    previous->Feedback("pool", 60000);
    previous->Finish();
    auto &bucket = admission.buckets_.at("storage/pool");
    EXPECT_EQ(95u, bucket.effective.locations);
    EXPECT_EQ(950u, bucket.effective.bytes);
    bucket.cooldown = bucket.observe = Clock::now();
    auto second_busy = reserve(1);
    ASSERT_TRUE(second_busy);
    second_busy->Feedback("pool", 60000);
    second_busy->Finish();
    EXPECT_EQ(90u, bucket.effective.locations);
    EXPECT_EQ(902u, bucket.effective.bytes);
    bucket.cooldown = bucket.observe = Clock::now();
    for (uint64_t expected : {95u, 100u}) {
        auto fresh = reserve(1);
        ASSERT_TRUE(fresh);
        fresh->Feedback("pool", 0);
        fresh->Finish();
        bucket.observe = Clock::now();
        EXPECT_TRUE(reserve(expected));
        EXPECT_EQ(expected, bucket.effective.locations);
        EXPECT_EQ(expected * 10, bucket.effective.bytes);
        EXPECT_FALSE(reserve(expected + 1));
    }
    EXPECT_EQ(0, bucket.interval.count());
    EXPECT_DOUBLE_EQ(0.0, bucket.recovery_scale.locations);
    EXPECT_DOUBLE_EQ(0.0, bucket.recovery_scale.bytes);
}

TEST_F(FreeBusyDeleteTest, CapacityGrowthRespectsBusyAndRecoveryUsesTheLatestBackendCapacity) {
    using Clock = std::chrono::steady_clock;
    auto pool = Backend("pool", {});
    auto &admission = executor->Deletes();
    const auto demand_for = [&](DeleteSize size) {
        CacheLocation loc("loc", CLS_SERVING, type, 1, {LocationSpec("spec", "pace://pool/1?size=1")});
        auto cost = admission.Describe(loc, 1, DeleteSource::Trim, {}, {});
        cost.size = size;
        DeleteDemand demand;
        demand.Add(cost);
        return demand;
    };
    auto work = demand_for({1800, 50ULL << 30});
    auto small = demand_for({1, 1});
    pool->capacity = {true, 1800, 50ULL << 30, Clock::now()};
    auto first = admission.TryReserve(DeleteSource::Reclaimer, work);
    ASSERT_TRUE(first);
    first->Feedback("pool", 60000);
    first->Finish();
    pool->capacity = {true, 2000, 55ULL << 30, Clock::now()};
    EXPECT_FALSE(admission.TryReserve(DeleteSource::Trim, small));
    auto &bucket = admission.buckets_.at("storage/pool");
    EXPECT_EQ(1710u, bucket.effective.locations);
    EXPECT_EQ(2000u, bucket.baseline.locations);
    bucket.cooldown = bucket.observe = Clock::now();
    for (size_t expected : {1800u, 1895u, 1995u, 2000u}) {
        auto fresh = admission.TryReserve(DeleteSource::GC, small);
        ASSERT_TRUE(fresh);
        fresh->Feedback("pool", 0);
        fresh->Finish();
        bucket.observe = Clock::now();
        ASSERT_TRUE(admission.TryReserve(DeleteSource::Reclaimer, small));
        EXPECT_EQ(expected, bucket.effective.locations);
    }
    EXPECT_EQ(55ULL << 30, bucket.effective.bytes);
    EXPECT_EQ(0, bucket.interval.count());
    EXPECT_TRUE(admission.TryReserve(DeleteSource::Trim, demand_for({2000, 1})));
    EXPECT_FALSE(admission.TryReserve(DeleteSource::Trim, demand_for({2001, 1})));
}

TEST_F(FreeBusyDeleteTest, SmoothDecayFloorsAtHalfOfInitialBaselineAndFactorOneDisablesRateDrop) {
    using Clock = std::chrono::steady_clock;
    auto pool = Backend("pool", {});
    pool->capacity = {true, 1000, 10000, Clock::now()};
    auto &admission = executor->Deletes();
    InstanceGroup group;
    const auto reserve = [&](uint64_t count) {
        DeleteDemand request;
        request.scale = ReclaimWindowScale(&group);
        request.Add({"pool", "storage/pool", {count, 10 * count}, 0, pool, true});
        return admission.TryReserve(DeleteSource::Reclaimer, request);
    };

    // Decay starts from the 1000/10000 baseline (even with only 10 in-flight) and stops at 500/5000.
    std::vector<uint64_t> decayed;
    for (int i = 0; i < 18; ++i) {
        auto lease = reserve(10);
        ASSERT_TRUE(lease);
        lease->RetainStorageBatches({"pool"});
        lease->Feedback("pool", 60000);
        lease->Finish();
        auto &bucket = admission.buckets_.at("storage/pool");
        decayed.push_back(bucket.effective.locations);
        EXPECT_GE(bucket.effective.locations, 500u);
        EXPECT_GE(bucket.effective.bytes, 5000u);
        bucket.cooldown = bucket.observe = Clock::now();
    }
    EXPECT_EQ(950u, decayed[0]);
    EXPECT_EQ(902u, decayed[1]);
    EXPECT_EQ(500u, decayed.back());
    EXPECT_EQ(500u, decayed[decayed.size() - 2]);
    EXPECT_FALSE(reserve(501));

    // Symmetric recovery climbs monotonically back to 1000/10000.
    auto &bucket = admission.buckets_.at("storage/pool");
    uint64_t prev = bucket.effective.locations;
    while (bucket.interval.count() != 0) {
        auto lease = reserve(1);
        ASSERT_TRUE(lease);
        lease->Feedback("pool", 0);
        lease->Finish();
        bucket.observe = Clock::now();
        ASSERT_TRUE(reserve(1));
        EXPECT_GT(bucket.effective.locations, prev);
        prev = bucket.effective.locations;
    }
    EXPECT_EQ(1000u, bucket.effective.locations);
    EXPECT_EQ(10000u, bucket.effective.bytes);

    // Custom decay factor 0.8 also floors at 50% and recovers symmetrically.
    group.set_adaptive_reclaim_decay_factor(0.8);
    for (uint64_t expected : {800u, 640u, 512u, 500u, 500u}) {
        auto lease = reserve(5);
        ASSERT_TRUE(lease);
        lease->RetainStorageBatches({"pool"});
        lease->Feedback("pool", 60000);
        lease->Finish();
        EXPECT_EQ(expected, bucket.effective.locations);
        EXPECT_EQ(expected * 10, bucket.effective.bytes);
        bucket.cooldown = bucket.observe = Clock::now();
    }
    for (uint64_t expected : {625u, 782u, 978u, 1000u}) {
        auto lease = reserve(1);
        ASSERT_TRUE(lease);
        lease->Feedback("pool", 0);
        lease->Finish();
        bucket.observe = Clock::now();
        ASSERT_TRUE(reserve(1));
        EXPECT_EQ(expected, bucket.effective.locations);
    }
    EXPECT_EQ(0, bucket.interval.count());

    // Factor 1.0 disables window decay and cooldown on busy feedback.
    group.set_adaptive_reclaim_decay_factor(1.0);
    auto no_decay = reserve(10);
    ASSERT_TRUE(no_decay);
    no_decay->RetainStorageBatches({"pool"});
    no_decay->Feedback("pool", 60000);
    no_decay->Finish();
    EXPECT_EQ(0, bucket.interval.count());
    EXPECT_TRUE(reserve(1000));
}

TEST_F(FreeBusyDeleteTest, BatchAppenderAndStructuralExpectedLocationsPreserveAdmissionAndRefreshChecks) {
    auto files = AddBackend("files", DataStorageType::DATA_STORAGE_TYPE_NFS);
    auto backend = Backend("pool", {{ScriptedReply::kSuccess}});
    backend->capacity = {true, 2, 100, std::chrono::steady_clock::now()};
    SetLocation(
        1, "nfs_multi", DataStorageType::DATA_STORAGE_TYPE_NFS, {"nfs://files/a?size=4", "nfs://files/b?size=6"});
    SetLocation(1, "pace_1", type, {"pace://pool/1?size=10", "pace://pool/2?size=10"});
    SetLocation(2, "pace_2", type, {"pace://pool/3?size=10"});
    SetLocation(3, "pace_overflow", type, {"pace://pool/4?size=10"});

    auto &admission = executor->Deletes();
    DeleteDemand batch;
    const auto nfs_loc = Locations(1).at("nfs_multi");
    const auto pace_1 = Locations(1).at("pace_1");
    const auto pace_2 = Locations(2).at("pace_2");
    const auto pace_overflow = Locations(3).at("pace_overflow");

    const auto c_nfs = admission.Describe(*nfs_loc, kTestInstanceName.size(), DeleteSource::Reclaimer, "g", batch);
    const auto c_p1 = admission.Describe(*pace_1, kTestInstanceName.size(), DeleteSource::Reclaimer, "g", batch);
    const auto c_p2 = admission.Describe(*pace_2, kTestInstanceName.size(), DeleteSource::Reclaimer, "g", batch);
    const auto c_p3 = admission.Describe(*pace_overflow, kTestInstanceName.size(), DeleteSource::Reclaimer, "g", batch);
    EXPECT_FALSE(c_nfs.adaptive_backend);
    EXPECT_EQ(10u, c_nfs.size.bytes);
    // Both non-adaptive ("files") and adaptive ("pool") lookups are memoized for the batch.
    EXPECT_EQ(2u, batch.describe_cache.size());

    {
        DeleteAdmission::BatchAppender appender(admission, DeleteSource::Reclaimer, batch);
        EXPECT_TRUE(appender.TryAppend(c_nfs));
        EXPECT_TRUE(appender.TryAppend(c_p1));
        EXPECT_TRUE(appender.TryAppend(c_p2));
        DeleteBlockReason reason = DeleteBlockReason::Limit;
        bool fits_alone = false;
        EXPECT_FALSE(appender.TryAppend(c_p3, &reason, &fits_alone));
        EXPECT_EQ(DeleteBlockReason::Busy, reason);
        EXPECT_TRUE(fits_alone);
    }

    CacheLocationDelRequest req{kTestInstanceName, {1, 2}, {{"nfs_multi", "pace_1"}, {"pace_2"}}};
    req.expected_locations = {{nullptr, pace_1}, {pace_2}};
    req.demand = batch;
    req.reservation = admission.TryReserve(DeleteSource::Reclaimer, req.demand);
    ASSERT_TRUE(req.reservation);
    req.free_busy = req.reservation->protocol;

    // While the window is full, rejecting an entire batch queries GetReclaimCapacity() only once.
    backend->capacity_queries = 0;
    DeleteDemand rejected_batch;
    {
        DeleteAdmission::BatchAppender appender(admission, DeleteSource::Reclaimer, rejected_batch);
        EXPECT_FALSE(appender.TryAppend(c_p1));
        EXPECT_FALSE(appender.TryAppend(c_p2));
        EXPECT_FALSE(appender.TryAppend(c_p3));
    }
    EXPECT_EQ(1u, backend->capacity_queries);
    // Refresh pace_2 before admission so structural expected_locations skips it while deleting pace_1 and nfs_multi.
    SetLocation(2, "pace_2", type, {"pace://pool/999?size=10"});
    EXPECT_EQ(EC_OK, Run(req).status);
    EXPECT_TRUE(Locations(1).empty());
    ASSERT_EQ(1u, files->delete_batches.size());
    EXPECT_EQ((std::vector<std::vector<std::string>>{{"pace://pool/1?size=10", "pace://pool/2?size=10"}}),
              backend->calls);
    ASSERT_EQ(1u, Locations(2).count("pace_2"));
    EXPECT_EQ("pace://pool/999?size=10", Locations(2).at("pace_2")->SpecUriString(0));
}

TEST_F(FreeBusyDeleteTest, TrimSplitsOversizedPageByLocationAndRetriesOnlyTheRefusedBatch) {
    DeleteLimits limits;
    limits.reclaimer_per_group_type = {2, 20};
    limits.initial_backoff_ms = 1;
    limits.sources[2].requests = 1;
    executor =
        std::make_unique<SchedulePlanExecutor>(1, meta_manager_, data_storage_manager_, metrics_registry_, 1, limits);
    auto backend = Backend("t", {{ScriptedReply::kBusy, 1}, {ScriptedReply::kSuccess}, {ScriptedReply::kSuccess}});
    for (int64_t key : {1, 2, 3}) {
        SetLocation(key, "target", type, {"pace://t/" + std::to_string(key) + "?size=10"});
    }
    CacheMetaDelRequest page{kTestInstanceName, {1, 2, 3}};
    std::vector<std::future<PlanExecuteResult>> futures;
    EXPECT_EQ(
        EC_OK,
        executor->SubmitTrimPage(
            &context, page, indexer, executor->Deletes().Generation(), [&](std::future<PlanExecuteResult> future) {
                futures.push_back(std::move(future));
                return true;
            }));
    for (auto &future : futures) {
        EXPECT_EQ(EC_OK, future.get().status);
    }
    EXPECT_EQ(2u, futures.size());
    EXPECT_EQ((std::vector<std::vector<std::string>>{{"pace://t/1?size=10", "pace://t/2?size=10"},
                                                     {"pace://t/1?size=10", "pace://t/2?size=10"},
                                                     {"pace://t/3?size=10"}}),
              backend->calls);
    EXPECT_EQ(0u, backend->ordinary_calls);
    for (auto key : page.block_keys) {
        EXPECT_TRUE(Locations(key).empty());
    }
    EXPECT_EQ(1u, executor->Deletes().RemainingRequests(DeleteSource::Trim));
}

TEST_F(FreeBusyDeleteTest, BothTrimModesCanCleanUpAnAlreadyDeletingLocation) {
    executor = std::make_unique<SchedulePlanExecutor>(
        1, meta_manager_, data_storage_manager_, metrics_registry_, 1, DeleteLimits{});
    auto backend = Backend("t", {{ScriptedReply::kSuccess}});
    // A previous task may have stopped before delete. No other task owns either target here.
    SetLocation(1, "target", type, {"pace://t/1"}, CLS_DELETING);
    SetLocation(2, "target", type, {"pace://t/2"}, CLS_DELETING);
    EXPECT_EQ(EC_OK, executor->Submit(CacheMetaDelRequest{kTestInstanceName, {1}}).get().status);
    CacheMetaDelRequest page{kTestInstanceName, {2}};
    auto collect = [](std::future<PlanExecuteResult> future) { return future.get().status == EC_OK; };
    EXPECT_EQ(EC_OK, executor->SubmitTrimPage(&context, page, indexer, executor->Deletes().Generation(), collect));
    EXPECT_EQ(1u, backend->ordinary_calls);
    EXPECT_EQ((std::vector<std::vector<std::string>>{{"pace://t/2"}}), backend->calls);
    EXPECT_TRUE(Locations(1).empty());
    EXPECT_TRUE(Locations(2).empty());
}

TEST_F(FreeBusyDeleteTest, TrimSkipsSameIdReplacementBetweenAdmissionAndFree) {
    auto backend = Backend("pool", {{ScriptedReply::kSuccess}, {ScriptedReply::kSuccess}});
    for (bool adaptive : {false, true}) {
        const std::string original = "pace://pool/7?alloc_generation=1&node_id=8";
        const std::string replacement = "pace://pool/7?alloc_generation=2&node_id=8";
        SetLocation(1, "loc", type, {original});
        SetLocation(2, "loc", type, {"pace://pool/8"});
        // Hold the only worker until the calling thread has replaced the admitted Location.
        std::promise<void> started, release;
        ASSERT_TRUE(executor->SubmitTask([&started, wait = release.get_future().share()] {
            started.set_value();
            wait.wait();
        }));
        started.get_future().wait();
        std::future<PlanExecuteResult> done;
        auto submit = [&](std::future<PlanExecuteResult> future) {
            done = std::move(future);
            return true;
        };
        CacheMetaDelRequest page{kTestInstanceName, {1, 2}};
        EXPECT_EQ(
            EC_OK,
            executor->SubmitTrimPage(&context, page, indexer, executor->Deletes().Generation(), submit, {}, adaptive));
        SetLocation(1, "loc", type, {replacement}, CLS_DELETING);
        release.set_value();
        ASSERT_TRUE(done.valid());
        EXPECT_EQ(EC_OK, done.get().status);
        EXPECT_EQ(replacement, Locations(1).at("loc")->SpecUriString(0));
        EXPECT_TRUE(Locations(2).empty());
    }
    EXPECT_EQ((std::vector<std::vector<std::string>>{{"pace://pool/8"}, {"pace://pool/8"}}), backend->calls);
}

TEST_F(FreeBusyDeleteTest, TrimSkipsChangedLocationsAndDeletesTheRestOfThePage) {
    DeleteLimits limits;
    limits.reclaimer_per_group_type.locations = 2;
    executor =
        std::make_unique<SchedulePlanExecutor>(1, meta_manager_, data_storage_manager_, metrics_registry_, 1, limits);
    auto backend = Backend("t", {{ScriptedReply::kSuccess}, {ScriptedReply::kSuccess}});
    CacheMetaDelRequest page{kTestInstanceName, {1, 2, 3, 4, 5}};
    for (auto key : page.block_keys) {
        SetLocation(key, "target", type, {"pace://t/" + std::to_string(key)});
    }

    size_t batches = 0;
    auto on_submit = [&](std::future<PlanExecuteResult> future) {
        EXPECT_EQ(EC_OK, future.get().status);
        if (++batches == 1) {
            // The page was read before the first batch. Another delete takes key 3,
            // and key 5 gets a new URI before their batches try to mark them.
            SetLocation(3, "target", type, {"pace://t/3"}, CLS_DELETING);
            SetLocation(5, "target", type, {"pace://t/50"});
        }
        return true;
    };
    EXPECT_EQ(EC_OK, executor->SubmitTrimPage(&context, page, indexer, executor->Deletes().Generation(), on_submit));
    EXPECT_EQ(3u, batches);
    EXPECT_EQ((std::vector<std::vector<std::string>>{{"pace://t/1", "pace://t/2"}, {"pace://t/4"}}), backend->calls);
    EXPECT_EQ(CLS_DELETING, Locations(3).at("target")->status());
    EXPECT_TRUE(Locations(4).empty());
    EXPECT_EQ("pace://t/50", Locations(5).at("target")->SpecUriString(0));
    EXPECT_EQ(0u, executor->Deletes().resources->reserved.load());
}

// trim 不受活跃复制围栏约束：拆除路径自有 generation/cancel 收敛，围栏会搁死整页。
TEST_F(FreeBusyDeleteTest, TrimIsExemptFromTheReplicaSwapFence) {
    DeleteLimits limits;
    limits.reclaimer_per_group_type.locations = 2;
    executor =
        std::make_unique<SchedulePlanExecutor>(1, meta_manager_, data_storage_manager_, metrics_registry_, 1, limits);
    auto backend = Backend("t", {{ScriptedReply::kSuccess}, {ScriptedReply::kSuccess}});
    CacheMetaDelRequest page{kTestInstanceName, {1, 2}};
    for (auto key : page.block_keys) {
        SetLocation(key, "target", type, {"pace://t/" + std::to_string(key)});
    }
    size_t fence_calls = 0;
    executor->SetCopyFenceSnapshotReader([&](const std::string &, const KeyVector &) {
        ++fence_calls;
        return CopyLocationFenceSnapshot{{1, {.source_id = "target"}}, {2, {.source_id = "target"}}};
    });
    auto on_submit = [&](std::future<PlanExecuteResult> future) {
        EXPECT_EQ(EC_OK, future.get().status);
        return true;
    };
    EXPECT_EQ(EC_OK, executor->SubmitTrimPage(&context, page, indexer, executor->Deletes().Generation(), on_submit));
    EXPECT_EQ(0u, fence_calls);
    EXPECT_TRUE(Locations(1).empty());
    EXPECT_TRUE(Locations(2).empty());
}

TEST_F(FreeBusyDeleteTest, OrdinaryMetaDeleteBypassesFullClusterAdmission) {
    DeleteLimits limits;
    limits.reclaimer_per_group_type = {1, 10};
    executor =
        std::make_unique<SchedulePlanExecutor>(1, meta_manager_, data_storage_manager_, metrics_registry_, 1, limits);
    auto backend = Backend("t", {});
    SetLocation(1, "target", type, {"pace://t/1?size=10"});
    DeleteDemand full;
    full.Add(
        executor->Deletes().Describe(*Locations(1).at("target"), kTestInstanceName.size(), DeleteSource::GC, {}, full));
    auto occupying = executor->Deletes().TryReserve(DeleteSource::GC, full);
    ASSERT_TRUE(occupying);
    EXPECT_FALSE(executor->Deletes().TryReserve(DeleteSource::Trim, full));
    EXPECT_EQ(EC_OK, executor->Submit(CacheMetaDelRequest{kTestInstanceName, {1}}).get().status);
    EXPECT_EQ(1u, backend->ordinary_calls);
    EXPECT_TRUE(backend->calls.empty());
    EXPECT_TRUE(Locations(1).empty());
}

TEST_F(FreeBusyDeleteTest, FixedTrimTakesAvailablePrefixUnderRetryMemoryPressure) {
    DeleteLimits limits;
    limits.retry_memory_bytes = 30;
    auto admission = std::make_shared<DeleteAdmission>(limits, data_storage_manager_, metrics_registry_);
    DeleteTargetCost target{"t", "", {1, 10}, 10};
    DeleteDemand occupied;
    occupied.Add(target);
    auto gc = admission->TryReserve(DeleteSource::GC, occupied);
    ASSERT_TRUE(gc);
    const std::vector<DeleteTargetCost> page(3, target);
    size_t end = 0;
    std::shared_ptr<DeleteReservation> trim;
    auto reserve = [&](size_t start) {
        return admission->ReserveTrim(page, start, admission->Generation(), end, trim, {}, false);
    };
    auto first = std::async(std::launch::async, reserve, 0);
    if (first.wait_for(std::chrono::seconds(2)) != std::future_status::ready) {
        admission->SetPaused(true);
        FAIL() << "Fixed Trim waited for the whole page";
    }
    ASSERT_EQ(DeleteAdmission::TrimResult::Accepted, first.get());
    ASSERT_EQ(2u, end);

    // GC and the admitted prefix hold the entire budget. The last item waits for GC to finish.
    auto prefix = std::move(trim);
    auto wait_count = metrics_registry_->GetCounter("delete_admission.trim_wait_count");
    auto last = std::async(std::launch::async, reserve, end);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!wait_count.Get() && std::chrono::steady_clock::now() < deadline &&
           last.wait_for(std::chrono::milliseconds(1)) == std::future_status::timeout) {}
    EXPECT_EQ(1u, wait_count.Get());
    gc->Finish();
    ASSERT_EQ(DeleteAdmission::TrimResult::Accepted, last.get());
    EXPECT_EQ(3u, end);
    prefix->Finish();
    trim->Finish();
    EXPECT_EQ(0u, admission->resources->reserved.load());
}

TEST_F(FreeBusyDeleteTest, TrimWaitsForAnIntactPageAndWakesOnDemotion) {
    DeleteLimits limits;
    limits.reclaimer_per_group_type = {3, 30};
    auto admission = std::make_shared<DeleteAdmission>(limits, data_storage_manager_, metrics_registry_);
    DeleteTargetCost target{"t", "storage/m", {1, 10}};
    DeleteDemand occupied;
    occupied.Add(target);
    occupied.Add(target);
    auto gc = admission->TryReserve(DeleteSource::GC, occupied);
    ASSERT_TRUE(gc);
    std::vector<DeleteTargetCost> page(2, target);
    const auto generation = admission->Generation();
    size_t end = 0;
    std::shared_ptr<DeleteReservation> trim;
    auto wait_count = metrics_registry_->GetCounter("delete_admission.trim_wait_count");
    auto wait_us = metrics_registry_->GetCounter("delete_admission.trim_wait_us");
    auto wait_for_blocked = [&](auto &request, uint64_t expected) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (wait_count.Get() < expected && std::chrono::steady_clock::now() < deadline &&
               request.wait_for(std::chrono::milliseconds(1)) == std::future_status::timeout) {}
        EXPECT_EQ(expected, wait_count.Get());
    };
    auto submit = [&] { return admission->ReserveTrim(page, 0, generation, end, trim); };
    auto waiting = std::async(std::launch::async, submit);
    wait_for_blocked(waiting, 1);
    EXPECT_EQ(std::future_status::timeout, waiting.wait_for(std::chrono::milliseconds(10)));
    gc->Finish();
    EXPECT_EQ(DeleteAdmission::TrimResult::Accepted, waiting.get());
    EXPECT_EQ(page.size(), end);
    EXPECT_GT(wait_us.Get(), 0u);
    auto again = std::async(std::launch::async, submit);
    wait_for_blocked(again, 2);
    admission->SetPaused(true);
    EXPECT_EQ(DeleteAdmission::TrimResult::Cancelled, again.get());
    admission->SetPaused(false);
    EXPECT_FALSE(trim->Active());
    trim->Finish();
    page[0].size.bytes = 31;
    EXPECT_EQ(DeleteAdmission::TrimResult::TooLarge,
              admission->ReserveTrim(page, 0, admission->Generation(), end, trim));
    EXPECT_EQ(2u, wait_count.Get());
}

TEST_F(FreeBusyDeleteTest, RetriesOnlyTheRejectedStorageAndLeavesWorkersAvailable) {
    auto first = Backend("a", {{ScriptedReply::kSuccess}});
    auto second = Backend("b", {{ScriptedReply::kBusy, 20}, {ScriptedReply::kSuccess, 0, true}});
    SetLocation(1, "first", type, {"pace://a/11"});
    SetLocation(1, "second", type, {"pace://b/22", "pace://b/33"});
    std::atomic<bool> ran_between{false};
    second->on_first = [&] {
        EXPECT_EQ(0, Locations(1).count("first"));
        EXPECT_EQ(CLS_DELETING, Locations(1).at("second")->status());
        EXPECT_TRUE(executor->SubmitTask([&] { ran_between = true; }));
    };
    auto req = Evict(1, {"first", "second"});
    EXPECT_EQ(EC_OK, Run(req).status);
    EXPECT_TRUE(ran_between.load());
    EXPECT_EQ((std::vector<std::vector<std::string>>{{"pace://a/11"}}), first->calls);
    EXPECT_EQ((std::vector<std::vector<std::string>>{{"pace://b/22", "pace://b/33"}, {"pace://b/22", "pace://b/33"}}),
              second->calls);
    EXPECT_TRUE(Locations(1).empty());
    EXPECT_EQ(0, resources->reserved);
    EXPECT_EQ(0, resources->executing_retries);
    EXPECT_GE(feedback.at("b").first, 20u);
    EXPECT_TRUE(feedback.at("b").second);
}

TEST_F(FreeBusyDeleteTest, RepeatedBusyRetriesAtTheConfiguredCapAndHonorsLongerBackendHints) {
    DeleteLimits limits;
    limits.initial_backoff_ms = 2;
    limits.max_backoff_ms = 4;
    executor =
        std::make_unique<SchedulePlanExecutor>(2, meta_manager_, data_storage_manager_, metrics_registry_, 1, limits);
    const ScriptedReply busy{ScriptedReply::kBusy};
    auto backend = Backend("t", {busy, busy, busy, {ScriptedReply::kBusy, 15}, {ScriptedReply::kSuccess}});
    SetLocation(1, "loc", type, {"pace://t/123"});
    auto req = Request(1, {"loc"}, {});
    auto &admission = executor->Deletes();
    req.demand.Add(admission.Describe(*Locations(1).at("loc"), kTestInstanceName.size(), DeleteSource::GC, {}, {}));
    req.reservation = admission.TryReserve(DeleteSource::GC, req.demand);
    ASSERT_TRUE(req.reservation);
    req.free_busy = req.reservation->protocol;
    ASSERT_TRUE(req.free_busy);
    std::vector<uint64_t> waits;
    const auto report = req.free_busy->on_feedback;
    req.free_busy->on_feedback = [&waits, report](const std::string &storage, uint64_t wait) {
        waits.push_back(wait);
        report(storage, wait);
    };
    ASSERT_EQ(EC_OK, Run(req).status);
    ASSERT_EQ(4u, waits.size());
    EXPECT_EQ(2u, waits[0]);
    for (const auto wait : {waits[1], waits[2]}) {
        EXPECT_GE(wait, 3u);
        EXPECT_LE(wait, 4u);
    }
    EXPECT_EQ(15u, waits[3]);
    EXPECT_EQ(5u, backend->calls.size());
    EXPECT_TRUE(Locations(1).empty());
}

TEST_F(FreeBusyDeleteTest, PendingStorageDefersWholeLocationsButNotHealthyNeighbors) {
    const auto files = DataStorageType::DATA_STORAGE_TYPE_NFS;
    auto healthy = AddBackend("ready", files);
    data_storage_manager_->pending_.try_emplace("opening");
    SetLocation(1, "mixed", files, {"nfs://ready/1", "nfs://opening/1"});
    SetLocation(1, "ok", files, {"nfs://ready/2"});
    EXPECT_EQ(EC_OK, Run(Request(1, {"mixed", "ok"}, {})).status);
    EXPECT_EQ((std::vector<std::string>{"nfs://ready/2"}), DeletedUris(*healthy));
    ASSERT_EQ(1u, Locations(1).count("mixed"));
    EXPECT_EQ(CLS_SERVING, Locations(1).at("mixed")->status());

    data_storage_manager_->pending_.erase("opening");
    auto restored = AddBackend("opening", files);
    EXPECT_EQ(EC_OK, Run(Request(1, {"mixed"}, {})).status);
    EXPECT_EQ((std::vector<std::string>{"nfs://opening/1"}), DeletedUris(*restored));
    EXPECT_TRUE(Locations(1).empty());
}

TEST_F(FreeBusyDeleteTest, OpeningBetweenSelectionAndAdmissionRequiresFreshReservation) {
    data_storage_manager_->pending_.try_emplace("pool");
    SetLocation(1, "loc", type, {"pace://pool/1?node_id=1&alloc_generation=1&size=8"});
    auto reserved = [&] {
        auto req = Request(1, {"loc"}, {});
        auto &admission = executor->Deletes();
        req.demand.Add(
            admission.Describe(*Locations(1).at("loc"), kTestInstanceName.size(), DeleteSource::GC, {}, req.demand));
        req.reservation = admission.TryReserve(DeleteSource::GC, req.demand);
        req.free_busy = req.reservation->protocol;
        return req;
    };
    SetLocation(2, "pending", type, {"pace://pool/2?size=8"});
    EXPECT_EQ(EC_OK, Run(Evict(2, {"pending"})).status);
    EXPECT_EQ(1u, Locations(2).count("pending"));
    auto stale = reserved();
    data_storage_manager_->pending_.erase("pool");
    auto pool = Backend("pool", {{ScriptedReply::kSuccess}});
    EXPECT_EQ(EC_OK, Run(stale).status);
    ASSERT_EQ(1u, Locations(1).count("loc"));
    EXPECT_EQ(16u, indexer->GetStorageUsageByType(type));
    EXPECT_EQ(CLS_SERVING, Locations(1).at("loc")->status());
    EXPECT_EQ(0u, pool->ordinary_calls);
    EXPECT_TRUE(pool->calls.empty());
    EXPECT_EQ(EC_OK, Run(reserved()).status);
    EXPECT_EQ(1u, pool->calls.size());
    EXPECT_TRUE(Locations(1).empty());
}

TEST_F(FreeBusyDeleteTest, TrimAndInstanceRemovalReportPendingStorageBeforeMarkingDeleting) {
    data_storage_manager_->pending_.try_emplace("files");
    const auto files = DataStorageType::DATA_STORAGE_TYPE_NFS;
    SetLocation(1, "file", files, {"nfs://files/1"});
    CacheMetaDelRequest page{kTestInstanceName, {1}};
    auto collect = [](std::future<PlanExecuteResult> future) { return future.get().status == EC_OK; };
    EXPECT_NE(EC_OK, executor->SubmitTrimPage(&context, page, indexer, executor->Deletes().Generation(), collect));
    EXPECT_NE(EC_OK, executor->Submit(page, indexer).get().status);
    ASSERT_EQ(1u, Locations(1).count("file"));
    EXPECT_EQ(CLS_SERVING, Locations(1).at("file")->status());
    data_storage_manager_->pending_.erase("files");
    auto opened = AddBackend("files", files);
    EXPECT_EQ(EC_OK, executor->Submit(page, indexer).get().status);
    EXPECT_EQ((std::vector<std::string>{"nfs://files/1"}), DeletedUris(*opened));
    EXPECT_TRUE(Locations(1).empty());
}

TEST_F(FreeBusyDeleteTest, ReadOnlyBeforeAdmissionDefersButAfterAdmissionOnlyStopsFree) {
    auto backend = Backend("pool", {});
    SetLocation(1, "loc", type, {"pace://pool/7?node_id=1&alloc_generation=1&size=8"});
    backend->read_only = true;
    EXPECT_EQ(EC_OK, Run(Evict(1, {"loc"})).status);
    EXPECT_EQ(CLS_SERVING, Locations(1).at("loc")->status());
    EXPECT_EQ(8u, indexer->GetStorageUsageByType(type));

    backend->read_only = false;
    auto files = AddBackend("files", DataStorageType::DATA_STORAGE_TYPE_NFS);
    SetLocation(1, "file", DataStorageType::DATA_STORAGE_TYPE_NFS, {"nfs://files/1"});
    files->on_delete = [&] { backend->read_only = true; };
    EXPECT_EQ(EC_PARTIAL_OK, Run(Evict(1, {"file", "loc"})).status);
    EXPECT_TRUE(backend->calls.empty());
    EXPECT_TRUE(Locations(1).empty());
    EXPECT_EQ(0u, indexer->GetStorageUsageByType(type));
    EXPECT_EQ(1u, Outcomes("storage_failed"));
}

TEST_F(FreeBusyDeleteTest, ReadOnlyAfterBusyStopsFreeAndCleansTargetsBeforeAndAtExpiry) {
    for (const bool expire : {false, true}) {
        const int64_t key = expire ? 2 : 1;
        auto backend = Backend("t", {{ScriptedReply::kBusy, expire ? UINT64_MAX : 1}, {ScriptedReply::kSuccess}});
        SetLocation(key, "target", type, {"pace://t/" + std::to_string(key) + "?size=8"});
        ASSERT_EQ(8u, indexer->GetStorageUsageByType(type));
        auto req = Evict(key, {"target"});
        // Switch to read-only after Busy. An oversized retry hint takes the expiry path immediately.
        req.free_busy->on_feedback = [backend](const std::string &, uint64_t) { backend->read_only = true; };
        EXPECT_EQ(EC_PARTIAL_OK, Run(req).status);
        EXPECT_EQ(1u, backend->calls.size());
        EXPECT_TRUE(Locations(key).empty());
        EXPECT_EQ(0u, indexer->GetStorageUsageByType(type));
        EXPECT_EQ(0u, resources->reserved.load());
    }
    EXPECT_EQ(0u, Retained("backend_unavailable"));
    EXPECT_EQ(2u, Outcomes("storage_failed"));
}

TEST_F(FreeBusyDeleteTest, ExpiredBusyRetryCleansMetadataAfterBackendRemovalOrReplacement) {
    for (const bool replace : {false, true}) {
        auto original = Backend("t", {{ScriptedReply::kBusy, UINT64_MAX}});
        const int64_t key = replace ? 2 : 1;
        SetLocation(key, "target", type, {"pace://t/101"});
        auto req = Evict(key, {"target"});
        // Feedback runs after the registry read lock is released and before the retry hint expires the batch.
        req.free_busy->on_feedback = [&](const std::string &name, uint64_t) {
            std::unique_lock<std::shared_mutex> lock(data_storage_manager_->rw_lock_);
            if (replace) {
                data_storage_manager_->storage_map_[name] = std::make_shared<FakeAdaptiveBackend>(name);
            } else {
                data_storage_manager_->storage_map_.erase(name);
            }
        };
        EXPECT_EQ(EC_PARTIAL_OK, Run(req).status);
        EXPECT_EQ(1u, original->calls.size());
        EXPECT_TRUE(Locations(key).empty());
        EXPECT_EQ(0u, Retained(replace ? "backend_changed" : "backend_unavailable"));
        EXPECT_EQ(replace ? 2u : 1u, Outcomes("storage_failed"));
        EXPECT_EQ(0u, resources->reserved.load());
    }
}

TEST_F(FreeBusyDeleteTest, RetryCleansBothUnsentAndExpiredTargets) {
    using Outcome = DataStorageDeleteOutcome;
    auto backend =
        Backend("t",
                {{ScriptedReply::kBusy, 1},
                 {ScriptedReply::kCustomItems,
                  0,
                  false,
                  {{Outcome::kRetained, EC_ERROR, nullptr}, {Outcome::kFailed, EC_TIMEOUT, "dispatch_deadline"}}}});
    SetLocation(1, "a", type, {"pace://t/101"});
    SetLocation(1, "b", type, {"pace://t/102"});
    EXPECT_EQ(EC_PARTIAL_OK, Run(Evict(1, {"a", "b"})).status);
    ASSERT_EQ(2u, backend->calls.size());
    EXPECT_TRUE(Locations(1).empty());
    EXPECT_EQ(2u, Outcomes("storage_failed"));
    EXPECT_EQ(0u, Retained("backend_unavailable"));
}

TEST_F(FreeBusyDeleteTest, ExpiryCountsAndRetiresOnlyMatchingTargets) {
    auto backend = Backend("pool", {{ScriptedReply::kBusy, UINT64_MAX}});
    SetLocation(1, "same", type, {"pace://pool/1?size=8"});
    SetLocation(1, "changed", type, {"pace://pool/2?size=8&alloc_generation=1"});
    backend->on_first = [&] {
        SetLocation(1, "changed", type, {"pace://pool/2?size=8&alloc_generation=2"}, CLS_DELETING);
    };
    EXPECT_EQ(EC_PARTIAL_OK, Run(Evict(1, {"same", "changed"})).status);
    EXPECT_EQ(1u, backend->calls.size());
    EXPECT_EQ(1u, Locations(1).size());
    EXPECT_EQ("pace://pool/2?size=8&alloc_generation=2", Locations(1).at("changed")->SpecUriString(0));
    EXPECT_EQ(1u, Outcomes("storage_failed"));
    EXPECT_EQ(0u, Outcomes("changed"));
    EXPECT_EQ(
        1u, metrics_registry_->GetCounter("cache_reclaimer.delete_failed_specs", {{"reason", "busy_deadline"}}).Get());
    EXPECT_EQ(0u, resources->reserved.load());
}

TEST_F(FreeBusyDeleteTest, OversizedRetryHintExpiresBatchButBoundsStorageCooldown) {
    auto backend = Backend("pool", {{ScriptedReply::kBusy, UINT64_MAX}});
    SetLocation(1, "loc", type, {"pace://pool/17"});
    auto req = Request(1, {"loc"}, {});
    auto &admission = executor->Deletes();
    req.demand.Add(admission.Describe(*Locations(1).at("loc"), kTestInstanceName.size(), DeleteSource::GC, {}, {}));
    req.reservation = admission.TryReserve(DeleteSource::GC, req.demand);
    ASSERT_TRUE(req.reservation);
    req.free_busy = req.reservation->protocol;
    ASSERT_EQ(EC_PARTIAL_OK, Run(req).status);
    EXPECT_EQ(1u, backend->calls.size());
    EXPECT_TRUE(Locations(1).empty());
    EXPECT_EQ(1u, Outcomes("storage_failed"));
    const auto &bucket = admission.buckets_.at("storage/pool");
    EXPECT_EQ(std::chrono::seconds(30), bucket.cooldown - bucket.changed);
    EXPECT_EQ(std::chrono::seconds(30), bucket.observe - bucket.cooldown);
}

TEST_F(FreeBusyDeleteTest, SuccessWithoutRecoveryConfirmationCompletesCadWithoutRecoveryFeedback) {
    auto backend = Backend("t", {{ScriptedReply::kSuccess}, {ScriptedReply::kBusy, 1}, {ScriptedReply::kSuccess}});
    SetLocation(1, "first", type, {"pace://t/11"});
    auto first = Evict(1, {"first"});
    EXPECT_EQ(EC_OK, Run(first).status);
    EXPECT_TRUE(Locations(1).empty());
    EXPECT_TRUE(feedback.empty());

    SetLocation(2, "retry", type, {"pace://t/22"});
    auto retry = Evict(2, {"retry"});
    EXPECT_EQ(EC_OK, Run(retry).status);
    EXPECT_TRUE(Locations(2).empty());
    EXPECT_GT(feedback.at("t").first, 0u);
    EXPECT_FALSE(feedback.at("t").second);
    EXPECT_EQ((std::vector<std::vector<std::string>>{{"pace://t/11"}, {"pace://t/22"}, {"pace://t/22"}}),
              backend->calls);
}

TEST_F(FreeBusyDeleteTest, CleansInvalidAndTooLargeTargetsAsWellAsExpiredBusyAndStorageErrors) {
    auto backend = Backend("t",
                           {{ScriptedReply::kTooLarge},
                            {ScriptedReply::kBusy, UINT64_MAX},
                            {ScriptedReply::kBusy, 1},
                            {ScriptedReply::kError}});
    SetLocation(1, "invalid", type, {"pace://t/1", "pace:///2"});
    EXPECT_EQ(EC_PARTIAL_OK, Run(Evict(1, {"invalid"})).status);
    EXPECT_TRUE(backend->calls.empty());
    EXPECT_TRUE(Locations(1).empty());
    for (int key : {2, 3, 4}) {
        SetLocation(key, "target", type, {"pace://t/11", "pace://t/12"});
        EXPECT_EQ(EC_PARTIAL_OK, Run(Evict(key, {"target"})).status);
        EXPECT_TRUE(Locations(key).empty());
        EXPECT_EQ(0, resources->reserved);
    }
    EXPECT_EQ(4, backend->calls.size());
    SetLocation(5, "ordinary", type, {"pace://t/5"});
    EXPECT_EQ(EC_OK, Run(CacheLocationDelRequest{kTestInstanceName, {5}, {{"ordinary"}}}).status);
    EXPECT_EQ(1, backend->ordinary_calls);
    EXPECT_EQ(4, backend->calls.size());

    backend = Backend("t", {{ScriptedReply::kSuccess}});
    SetLocation(6, "bad", type, {"pace://other/0", "pace://t/61"});
    SetLocation(6, "good", type, {"pace://t/62"});
    EXPECT_EQ(EC_PARTIAL_OK, Run(Evict(6, {"bad", "good"})).status);
    EXPECT_EQ((std::vector<std::vector<std::string>>{{"pace://t/62"}}), backend->calls);
    EXPECT_EQ(0, Locations(6).count("good"));
    EXPECT_TRUE(Locations(6).empty());
    EXPECT_EQ(0u, Retained("invalid_uri"));
    EXPECT_EQ(0u, Retained("batch_too_large"));
    EXPECT_EQ(0u, Retained("busy_deadline"));
    EXPECT_EQ(5u, Outcomes("storage_failed"));
}

TEST_F(FreeBusyDeleteTest, TransientMetadataFailureRetriesOnlyCadRegardlessOfFreeResult) {
    struct FaultyCadBackend : MetaLocalBackend {
        using MetaLocalBackend::DeleteLocations;
        std::vector<ErrorCode>
        DeleteLocations(RequestContext *ctx, const KeyTypeVec &keys, const LocationIdsPerKey &ids) noexcept override {
            if (++attempts <= failures) {
                return std::vector<ErrorCode>(keys.size(), EC_TIMEOUT);
            }
            return MetaLocalBackend::DeleteLocations(ctx, keys, ids);
        }
        size_t attempts = 0;
        size_t failures = 1;
    };
    auto writer = std::make_unique<FaultyCadBackend>();
    auto *fault = writer.get();
    ASSERT_EQ(EC_OK, writer->Init(kTestInstanceName, std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, writer->Open());
    indexer->backend_manager_->persistent_backend_ = std::move(writer);
    auto backend =
        Backend("pool", {{ScriptedReply::kRejected}, {ScriptedReply::kReleaseUnconfirmed}, {ScriptedReply::kSuccess}});

    SetLocation(1, "a", type, {"pace://pool/1?alloc_generation=5&node_id=7&size=8"});
    EXPECT_EQ(EC_PARTIAL_OK, Run(Evict(1, {"a"})).status);
    EXPECT_EQ(2u, fault->attempts);
    EXPECT_EQ(1u, backend->calls.size());
    EXPECT_TRUE(Locations(1).empty());
    EXPECT_EQ(0u, indexer->GetStorageUsageByType(type));
    EXPECT_EQ(1u, Outcomes("storage_failed"));
    EXPECT_EQ(0u, Outcomes("cad_failed"));

    fault->attempts = 0;
    fault->failures = 2;
    SetLocation(2, "b", type, {"pace://pool/2?alloc_generation=6&node_id=7&size=8"});
    EXPECT_EQ(EC_PARTIAL_OK, Run(Evict(2, {"b"})).status);
    EXPECT_EQ(2u, fault->attempts);
    EXPECT_EQ(2u, backend->calls.size());
    EXPECT_EQ(CLS_DELETING, Locations(2).at("b")->status());
    EXPECT_EQ(8u, indexer->GetStorageUsageByType(type));
    EXPECT_EQ(1u, Outcomes("storage_failed"));
    EXPECT_EQ(1u, Outcomes("cad_failed"));

    // A temporary metadata error after a successful Free must not cause a second Free.
    fault->attempts = 0;
    fault->failures = 1;
    SetLocation(3, "c", type, {"pace://pool/3?alloc_generation=7&node_id=7&size=8"});
    EXPECT_EQ(EC_OK, Run(Evict(3, {"c"})).status);
    EXPECT_EQ(2u, fault->attempts);
    EXPECT_EQ(3u, backend->calls.size());
    EXPECT_TRUE(Locations(3).empty());
    EXPECT_EQ(8u, indexer->GetStorageUsageByType(type));
    EXPECT_EQ(1u, Outcomes("released"));
    EXPECT_EQ(1u, Outcomes("cad_failed"));
}

TEST_F(FreeBusyDeleteTest, RetriesPrimaryReadOnceBeforeSendingTheOriginalTargets) {
    struct FaultyReadBackend : MetaLocalBackend {
        std::vector<ErrorCode>
        GetLocations(RequestContext *ctx, const KeyTypeVec &keys, CacheLocationMapVector &maps) noexcept override {
            if (ctx && ctx->trace_id() == "reclaim_free_retry" && ++reads <= failures) {
                maps.resize(keys.size());
                return std::vector<ErrorCode>(keys.size(), error);
            }
            return MetaLocalBackend::GetLocations(ctx, keys, maps);
        }
        size_t reads = 0;
        size_t failures = 1;
        ErrorCode error = EC_TIMEOUT;
    };
    auto reader = std::make_unique<FaultyReadBackend>();
    auto *fault = reader.get();
    ASSERT_EQ(EC_OK, reader->Init(kTestInstanceName, std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, reader->Open());
    indexer->backend_manager_->persistent_backend_ = std::move(reader);
    auto backend = Backend(
        "t",
        {{ScriptedReply::kBusy, 1}, {ScriptedReply::kSuccess}, {ScriptedReply::kBusy, 1}, {ScriptedReply::kBusy, 1}});

    SetLocation(1, "a", type, {"pace://t/1", "pace://t/2"});
    EXPECT_EQ(EC_OK, Run(Evict(1, {"a"})).status);
    EXPECT_EQ(2u, fault->reads);
    EXPECT_TRUE(Locations(1).empty());
    EXPECT_EQ((std::vector<std::vector<std::string>>{{"pace://t/1", "pace://t/2"}, {"pace://t/1", "pace://t/2"}}),
              backend->calls);
    EXPECT_EQ(0u, Retained("primary_read"));

    fault->reads = 0;
    fault->failures = 2;
    fault->error = EC_ERROR;
    SetLocation(2, "b", type, {"pace://t/3", "pace://t/4"});
    SetLocation(2, "c", type, {"pace://t/5"});
    EXPECT_EQ(EC_PARTIAL_OK, Run(Evict(2, {"b", "c"})).status);
    EXPECT_EQ(2u, fault->reads);
    EXPECT_EQ(CLS_DELETING, Locations(2).at("b")->status());
    EXPECT_EQ(CLS_DELETING, Locations(2).at("c")->status());
    EXPECT_EQ(2u, Retained("primary_read"));

    fault->reads = 0;
    fault->error = EC_CORRUPTION;
    SetLocation(3, "d", type, {"pace://t/6"});
    EXPECT_EQ(EC_PARTIAL_OK, Run(Evict(3, {"d"})).status);
    EXPECT_EQ(1u, fault->reads);
    EXPECT_EQ(CLS_DELETING, Locations(3).at("d")->status());
    EXPECT_EQ(0u, Outcomes("storage_failed"));
    EXPECT_EQ(3u, Retained("primary_read"));
    EXPECT_EQ(4u, backend->calls.size());
    EXPECT_EQ(1u, resources->retry_attempts);
    EXPECT_EQ(3u, resources->busy_replies);
    EXPECT_EQ(0u, resources->executing_retries);
    EXPECT_EQ(0u, resources->reserved);
}

TEST_F(FreeBusyDeleteTest, GrownLocationStopsBeforeFreeWhenItsUrisCannotBeReserved) {
    auto backend = Backend("t", {{ScriptedReply::kSuccess}});
    SetLocation(1, "big", type, {"pace://t/501"});
    auto req = Evict(1, {"big"});
    const auto held_by_other_tasks = resources->memory_limit - req.free_busy->unassigned;
    ASSERT_TRUE(resources->Reserve(held_by_other_tasks));
    SetLocation(1, "big", type, {"pace://t/501?size=1024"});
    auto submitted = executor->SubmitAsync(req);
    ASSERT_TRUE(submitted.accepted);
    EXPECT_EQ(std::future_status::ready, submitted.future.wait_for(std::chrono::seconds(2)));
    EXPECT_TRUE(Locations(1).empty());
    SetLocation(1, "big", type, {"pace://t/502"}, CLS_DELETING);
    resources->reserved.fetch_sub(held_by_other_tasks);
    EXPECT_EQ(EC_PARTIAL_OK, submitted.future.get().status);
    EXPECT_TRUE(backend->calls.empty());
    EXPECT_EQ("pace://t/502", Locations(1).at("big")->SpecUriString(0));
    EXPECT_EQ(0, resources->busy_replies);
    EXPECT_EQ(0, resources->retry_attempts);
    EXPECT_EQ(0, resources->reserved);
}

TEST_F(FreeBusyDeleteTest, QueuedEvictionCancelledBeforeAdmissionKeepsLocationServing) {
    auto backend = Backend("t", {});
    SetLocation(1, "target", type, {"pace://t/1"});
    auto request = Evict(1, {"target"});
    std::promise<void> started, release;
    auto wait = release.get_future().share();
    ASSERT_TRUE(executor->SubmitTask([&started, wait] {
        started.set_value();
        wait.wait();
    }));
    started.get_future().wait();
    auto submitted = executor->SubmitAsync(request);
    ++resources->generation;
    release.set_value();
    ASSERT_TRUE(submitted.accepted);
    EXPECT_NE(EC_OK, submitted.future.get().status);
    EXPECT_TRUE(backend->calls.empty());
    EXPECT_EQ(CLS_SERVING, Locations(1).at("target")->status());
    EXPECT_EQ(0u, Retained("cancelled"));
}

TEST_F(FreeBusyDeleteTest, UnsentRetryCleansLocationMetadata) {
    auto backend = Backend("t", {{ScriptedReply::kBusy, 1}, {ScriptedReply::kNotSent}});
    SetLocation(1, "target", type, {"pace://t/101"});
    auto request = Evict(1, {"target"});
    EXPECT_EQ(EC_PARTIAL_OK, Run(request).status);
    EXPECT_EQ(2u, backend->calls.size());
    EXPECT_TRUE(Locations(1).empty());
    EXPECT_FALSE(feedback.at("t").second);
    EXPECT_EQ(1u, Outcomes("storage_failed"));
    EXPECT_EQ(0, resources->reserved);
}

TEST_F(FreeBusyDeleteTest, ChangedTargetReturnsItsBudgetWhileSiblingStillRetries) {
    auto backend = Backend("t", {{ScriptedReply::kBusy, 1}, {ScriptedReply::kBusy, 1}, {ScriptedReply::kSuccess}});
    SetLocation(1, "drop", type, {"pace://t/601"});
    SetLocation(1, "keep", type, {"pace://t/602"});
    const auto keep_bytes = FreeBusyTask::RecordBytes(*Locations(1).at("keep"), kTestInstanceName.size());
    backend->on_first = [&] { SetLocation(1, "drop", type, {"pace://t/603"}, CLS_DELETING); };
    backend->on_retry = [&] { EXPECT_EQ(keep_bytes, resources->reserved.load()); };
    EXPECT_EQ(EC_OK, Run(Evict(1, {"drop", "keep"})).status);
    EXPECT_EQ(
        (std::vector<std::vector<std::string>>{{"pace://t/601", "pace://t/602"}, {"pace://t/602"}, {"pace://t/602"}}),
        backend->calls);
    EXPECT_EQ("pace://t/603", Locations(1).at("drop")->SpecUriString(0));
    EXPECT_EQ(0, resources->reserved);
}

TEST_F(FreeBusyDeleteTest, WaitsForLocalRetrySlotAndRechecksBackendIncarnation) {
    auto backend = Backend("t", {{ScriptedReply::kBusy, 2}});
    auto replacement = std::make_shared<RecordingDeleteBackend>("t", type);
    SetLocation(1, "target", type, {"pace://t/1"});
    ASSERT_TRUE(resources->TryStartRetry(executor->GetWorkerCount()));
    // The only worker must run this queued callback while the batch waits for a slot.
    backend->on_first = [&] {
        EXPECT_TRUE(executor->SubmitTask(
            [&] {
                {
                    std::unique_lock<std::shared_mutex> lock(data_storage_manager_->rw_lock_);
                    data_storage_manager_->storage_map_["t"] = replacement;
                }
                --resources->executing_retries;
            },
            std::chrono::milliseconds(15)));
    };
    auto req = Evict(1, {"target"});
    EXPECT_EQ(EC_PARTIAL_OK, Run(req).status);
    EXPECT_EQ(1, backend->calls.size());
    EXPECT_TRUE(replacement->delete_batches.empty());
    EXPECT_TRUE(Locations(1).empty());
    EXPECT_EQ(1, resources->busy_replies);
    EXPECT_EQ(0, resources->reserved);
    EXPECT_EQ(0, resources->executing_retries);
}

TEST_F(FreeBusyDeleteTest, DropsChangedTargetAndCancelsWaitingRetry) {
    auto backend = Backend("t", {{ScriptedReply::kBusy, 10}});
    SetLocation(1, "target", type, {"pace://t/1"});
    backend->on_first = [&] { SetLocation(1, "target", type, {"pace://t/2"}); };
    EXPECT_EQ(EC_OK, Run(Evict(1, {"target"})).status);
    EXPECT_EQ(1, backend->calls.size());
    EXPECT_EQ("pace://t/2", Locations(1).at("target")->SpecUriString(0));
    backend = Backend("t", {{ScriptedReply::kBusy, 10}});
    backend->on_first = [&] { ++resources->generation; };
    EXPECT_EQ(EC_PARTIAL_OK, Run(Evict(1, {"target"})).status);
    EXPECT_EQ(1, backend->calls.size());
    EXPECT_EQ(CLS_DELETING, Locations(1).at("target")->status());
    EXPECT_EQ(0u, Outcomes("storage_failed"));
    EXPECT_EQ(1u, Retained("cancelled"));
    EXPECT_EQ(0, resources->reserved);
}

TEST_F(BackendGcDeleteTest, BackendPolicyHandlesAllAndPartiallyMissingLocations) {
    int64_t key = 100;
    for (const auto type : {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL,
                            DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD,
                            DataStorageType::DATA_STORAGE_TYPE_DUMMY}) {
        for (const bool skip : {false, true}) {
            for (const bool all_missing : {false, true}) {
                SCOPED_TRACE(::testing::Message() << "type=" << static_cast<int>(type) << " skip=" << skip
                                                  << " all_missing=" << all_missing);
                auto backend = AddBackend("pace_gc", type, skip);
                const std::string first = "pace://pace_gc/1?size=2";
                const std::string second = "pace://pace_gc/2?size=3";
                SetLocation(key, "target", type, {first, second});
                SetLocation(key, "replica", type, {"pace://pace_gc/3?size=11"});
                const auto replica = Locations(key).at("replica")->ToJsonString();
                const auto before_usage = indexer->GetStorageUsageByType(type);
                std::set<std::string> missing{first};
                if (all_missing) {
                    missing.insert(second);
                }
                const auto result = Run(Request(key, {"target"}, missing));
                EXPECT_EQ(EC_OK, result.status) << result.error_message;
                const std::vector<std::string> expected =
                    !skip ? std::vector<std::string>{first, second}
                          : (all_missing ? std::vector<std::string>{} : std::vector<std::string>{second});
                EXPECT_EQ(expected, DeletedUris(*backend));
                EXPECT_EQ(1u, backend->policy_queries);
                const auto remaining = Locations(key);
                ASSERT_EQ(1u, remaining.size());
                EXPECT_EQ(replica, remaining.at("replica")->ToJsonString());
                EXPECT_EQ(before_usage - 5, indexer->GetStorageUsageByType(type));
                ++key;
            }
        }
    }
}

TEST_F(BackendGcDeleteTest, MixedStoragesUseTheirOwnPolicyAndOtherBackendsKeepSkipping) {
    const auto type = DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL;
    auto default_backend = AddBackend("pace_default", type);
    auto skip_backend = AddBackend("pace_skip", type, true);
    auto dummy_backend = AddBackend("dummy_gc", DataStorageType::DATA_STORAGE_TYPE_DUMMY, true);
    const std::string missing_default = "pace://pace_default/1?size=2";
    const std::string missing_skip = "pace://pace_skip/2?size=3";
    const std::string existing_skip = "pace://pace_skip/3?size=5";
    const std::string missing_dummy = "dummy://dummy_gc/missing?size=7";
    SetLocation(100, "mixed", type, {missing_default, missing_skip, existing_skip});
    SetLocation(100, "dummy", DataStorageType::DATA_STORAGE_TYPE_DUMMY, {missing_dummy});
    EXPECT_EQ(EC_OK, Run(Request(100, {"mixed", "dummy"}, {missing_default, missing_skip, missing_dummy})).status);
    EXPECT_EQ((std::vector<std::string>{missing_default}), DeletedUris(*default_backend));
    EXPECT_EQ((std::vector<std::string>{existing_skip}), DeletedUris(*skip_backend));
    EXPECT_TRUE(dummy_backend->delete_batches.empty());
    EXPECT_TRUE(Locations(100).empty());
    EXPECT_EQ(0u, indexer->GetStorageUsage());

    // Enabling the optimization never suppresses an ordinary deletion request.
    SetLocation(101, "ordinary", type, {missing_skip});
    EXPECT_EQ(EC_OK, Run(Request(101, {"ordinary"}, {})).status);
    EXPECT_EQ((std::vector<std::string>{existing_skip, missing_skip}), DeletedUris(*skip_backend));
}

TEST_F(BackendGcDeleteTest, ReadOnlyStorageDefersDeleteAndKeepsLocationReadable) {
    const auto type = DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL;
    auto read_only_backend = AddBackend("pace_read_only", type);
    read_only_backend->read_only = true;
    auto healthy_backend = AddBackend("pace_healthy", type);

    // The degraded backend cannot reclaim the GA, so admitting the delete would
    // drop the metadata and leak the space forever. Defer and keep it readable.
    const std::string read_only_uri = "pace://pace_read_only/1?size=5";
    SetLocation(100, "deferred", type, {read_only_uri});
    // Even a GC-confirmed-missing verdict is not actionable while read-only.
    EXPECT_EQ(EC_OK, Run(Request(100, {"deferred"}, {read_only_uri})).status);
    EXPECT_TRUE(read_only_backend->delete_batches.empty());
    ASSERT_EQ(1u, Locations(100).size());
    EXPECT_EQ(CLS_SERVING, Locations(100).at("deferred")->status());
    EXPECT_EQ(5u, indexer->GetStorageUsage());

    // A location spanning both backends is deferred as a whole: reclaiming only
    // the healthy half would still leave the degraded half leaking.
    const std::string mixed_healthy_uri = "pace://pace_healthy/2?size=7";
    SetLocation(101, "mixed", type, {read_only_uri, mixed_healthy_uri});
    EXPECT_EQ(EC_OK, Run(Request(101, {"mixed"}, {})).status);
    EXPECT_TRUE(read_only_backend->delete_batches.empty());
    EXPECT_TRUE(healthy_backend->delete_batches.empty());
    ASSERT_EQ(1u, Locations(101).size());
    EXPECT_EQ(CLS_SERVING, Locations(101).at("mixed")->status());

    // Locations that never touch the degraded backend keep being deleted.
    const std::string healthy_uri = "pace://pace_healthy/3?size=11";
    SetLocation(102, "healthy", type, {healthy_uri});
    EXPECT_EQ(EC_OK, Run(Request(102, {"healthy"}, {})).status);
    EXPECT_EQ((std::vector<std::string>{healthy_uri}), DeletedUris(*healthy_backend));
    EXPECT_TRUE(Locations(102).empty());
}

TEST_F(BackendGcDeleteTest, DisklessTakeoverBlocksPhysicalReleaseButAllowsMetadataCleanup) {
    indexer->backend_manager_->hot_best_effort_backup_ = true;
    const auto type = DataStorageType::DATA_STORAGE_TYPE_DUMMY;
    auto backend = AddBackend("cache", type);
    SetLocation(1, "physical", type, {"dummy://cache/1"});
    auto request = Request(1, {"physical"}, {});
    EXPECT_EQ(EC_ERROR, Run(request).status);
    EXPECT_EQ(EC_ERROR, executor->Submit(CacheMetaDelRequest{kTestInstanceName, {1}}).get().status);
    EXPECT_EQ(CLS_SERVING, Locations(1).at("physical")->status());

    request.metadata_only = true;
    EXPECT_EQ(EC_OK, Run(request).status);
    EXPECT_TRUE(Locations(1).empty());
    SetLocation(2, "external", DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, {"event_report://cache/2"});
    EXPECT_EQ(EC_OK, Run(Request(2, {"external"}, {})).status);
    EXPECT_TRUE(Locations(2).empty());
    EXPECT_TRUE(backend->delete_batches.empty());
}

TEST_F(BackendGcDeleteTest, MetadataOnlySkipsDeleteForBothSettings) {
    const auto type = DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL;
    for (const bool skip : {false, true}) {
        auto backend = AddBackend("pace_gc", type, skip);
        const std::string uri = "pace://pace_gc/1?size=5";
        SetLocation(100, "target", type, {uri});
        auto request = Request(100, {"target"}, {uri});
        request.metadata_only = true;
        EXPECT_EQ(EC_OK, Run(request).status);
        EXPECT_TRUE(backend->delete_batches.empty());
        EXPECT_EQ(0u, backend->policy_queries);
        EXPECT_TRUE(Locations(100).empty());
        EXPECT_EQ(0u, indexer->GetStorageUsage());
    }
}

TEST_F(BackendGcDeleteTest, RefreshedSnapshotAndCasLoserKeepTheirLocationsAndUsage) {
    const auto type = DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL;
    auto backend = AddBackend("pace_gc", type);
    const std::string old_uri = "pace://pace_gc/1?size=5";
    const std::string fresh_uri = "pace://pace_gc/2?size=13";
    SetLocation(100, "target", type, {old_uri});
    const auto stale_request = Request(100, {"target"}, {old_uri});
    SetLocation(100, "target", type, {fresh_uri}); // Same id and SERVING status, different complete value.
    EXPECT_EQ(EC_OK, Run(stale_request).status);
    EXPECT_TRUE(backend->delete_batches.empty());
    EXPECT_EQ(fresh_uri, Locations(100).at("target")->SpecUriString(0));
    EXPECT_EQ(13u, indexer->GetStorageUsage());

    SetLocation(101, "unchanged", type, {old_uri});
    SetLocation(101, "refreshed", type, {fresh_uri});
    auto request = Request(101, {"unchanged", "refreshed"}, {old_uri, fresh_uri});
    Stub cas_stub;
    cas_refresh_stub = &cas_stub;
    location_to_refresh_during_cas = "refreshed";
    cas_stub.set(ADDR(MetaIndexer, ReadModifyWriteLocation), RefreshLocationBeforeRmw);
    const auto result = Run(request);
    cas_refresh_stub = nullptr;
    EXPECT_EQ(EC_OK, result.status);
    EXPECT_EQ((std::vector<std::string>{old_uri}), DeletedUris(*backend));
    const auto remaining = Locations(101);
    ASSERT_EQ(1u, remaining.size());
    EXPECT_EQ(CLS_WRITING, remaining.at("refreshed")->status());
    EXPECT_EQ(26u, indexer->GetStorageUsage());
}

TEST_F(BackendGcDeleteTest, FinalCadKeepsLocationRefreshedDuringBackendDelete) {
    const auto type = DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL;
    auto backend = AddBackend("pace_gc", type);
    const std::string old_uri = "pace://pace_gc/1?size=5";
    const std::string fresh_uri = "pace://pace_gc/2?size=13";
    SetLocation(100, "target", type, {old_uri});
    backend->on_delete = [&] { SetLocation(100, "target", type, {fresh_uri}); };
    EXPECT_EQ(EC_PARTIAL_OK, Run(Request(100, {"target"}, {old_uri})).status);
    EXPECT_EQ((std::vector<std::string>{old_uri}), DeletedUris(*backend));
    EXPECT_EQ(fresh_uri, Locations(100).at("target")->SpecUriString(0));
    EXPECT_EQ(13u, indexer->GetStorageUsage());
}

TEST_F(BackendGcDeleteTest, DeleteResultsPreserveExistingMetadataUsageAndLogContracts) {
    const auto type = DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL;
    Stub log_stub;
    log_stub.set(ADDR(LoggerBroker, Log), CapturePhysicalDeleteWarnings);
    int64_t key = 100;
    for (const auto ec : {EC_OK, EC_NOENT, EC_ERROR, EC_TIMEOUT}) {
        SCOPED_TRACE(static_cast<int>(ec));
        auto backend = AddBackend("pace_gc", type);
        backend->delete_result = ec;
        const std::string uri = "pace://pace_gc/" + std::to_string(key) + "?size=5";
        SetLocation(key, "target", type, {uri});
        physical_delete_warnings.clear();
        const auto result = Run(Request(key, {"target"}, {uri}));
        const bool failed = ec != EC_OK && ec != EC_NOENT;
        EXPECT_EQ(failed ? EC_PARTIAL_OK : EC_OK, result.status);
        EXPECT_EQ(failed, result.error_logged);
        EXPECT_EQ(failed ? 1u : 0u, physical_delete_warnings.size());
        EXPECT_EQ((std::vector<std::string>{uri}), DeletedUris(*backend));
        EXPECT_TRUE(Locations(key).empty());
        EXPECT_EQ(0u, indexer->GetStorageUsage());
        ++key;
    }

    auto backend = AddBackend("pace_gc", type);
    const std::string uri = "pace://pace_gc/200?size=5";
    SetLocation(200, "target", type, {uri});
    backend->short_result = true;
    EXPECT_EQ(EC_PARTIAL_OK, Run(Request(200, {"target"}, {uri})).status);
    EXPECT_TRUE(Locations(200).empty());
    EXPECT_EQ(0u, indexer->GetStorageUsage());

    SetLocation(201, "target", type, {uri});
    backend->throw_on_delete = true;
    const auto result = Run(Request(201, {"target"}, {uri}));
    EXPECT_EQ(EC_ERROR, result.status);
    EXPECT_FALSE(result.error_logged);
    EXPECT_EQ(CLS_DELETING, Locations(201).at("target")->status());
    EXPECT_EQ(5u, indexer->GetStorageUsage());
}

TEST_F(SchedulePlanExecutorTest, TestSubmit) {
    CreateMetaIndexer(kTestInstanceName, "local");
    CreateDataStorage();
    SchedulePlanExecutor executor(2, meta_manager_, data_storage_manager_, metrics_registry_);
    auto request_context = std::make_shared<RequestContext>("test_trace_id");

    int num_task = 10;
    for (int i = 0; i < num_task; i++) {
        // 使用MetaSearcher添加location
        MetaSearcher meta_searcher(meta_manager_->GetMetaIndexer(kTestInstanceName));

        // 创建CacheLocation对象
        CacheLocationConstPtr location1 = SchedulePlanExecutorTestHelper::CreateCacheLocation(
            DataStorageType::DATA_STORAGE_TYPE_NFS,
            1,
            {SchedulePlanExecutorTestHelper::CreateLocationSpec("TP0", "nfs://nfs_01/block" + std::to_string(i * 2))});
        CacheLocationConstPtr location2 = SchedulePlanExecutorTestHelper::CreateCacheLocation(
            DataStorageType::DATA_STORAGE_TYPE_NFS,
            1,
            {SchedulePlanExecutorTestHelper::CreateLocationSpec("TP0",
                                                                "nfs://nfs_01/block" + std::to_string(i * 2 + 1))});

        // 添加location
        std::vector<std::string> location_ids1, location_ids2;
        ASSERT_EQ(ErrorCode::EC_OK,
                  BatchAddLocationForTest(&meta_searcher, request_context.get(), {i * 2}, {location1}, location_ids1));
        ASSERT_EQ(
            ErrorCode::EC_OK,
            BatchAddLocationForTest(&meta_searcher, request_context.get(), {i * 2 + 1}, {location2}, location_ids2));

        // 验证数据已添加
        std::vector<CacheLocationMap> location_maps;
        BlockMask empty_mask;
        ASSERT_EQ(ErrorCode::EC_OK,
                  meta_searcher.BatchGetLocation(request_context.get(), {i * 2}, empty_mask, location_maps));
        ASSERT_FALSE(location_maps.empty());
        ASSERT_EQ(1, location_maps[0].size());
        location_maps.clear();
        ASSERT_EQ(ErrorCode::EC_OK,
                  meta_searcher.BatchGetLocation(request_context.get(), {i * 2 + 1}, empty_mask, location_maps));
        ASSERT_FALSE(location_maps.empty());
        ASSERT_EQ(1, location_maps[0].size());
    }

    std::vector<std::future<PlanExecuteResult>> futures;
    for (int i = 0; i < num_task; i++) {
        CacheMetaDelRequest request{
            .instance_id = "test_instance",
            .block_keys = {i * 2, i * 2 + 1},
        };
        auto future = executor.Submit(request);
        futures.push_back(std::move(future));
    }
    // 等待所有任务完成
    for (int i = 0; i < num_task; i++) {
        auto result = futures[i].get();
        ASSERT_TRUE(result.status == ErrorCode::EC_OK || result.status == ErrorCode::EC_PARTIAL_OK)
            << result.error_message;
    }

    for (int i = 0; i < num_task; i++) {
        MetaSearcher meta_searcher(meta_manager_->GetMetaIndexer(kTestInstanceName));
        std::vector<CacheLocationMap> location_maps;
        BlockMask empty_mask;
        // BatchGetLocation总是返回EC_OK，即使key不存在，所以检查location_maps是否为空
        ASSERT_EQ(ErrorCode::EC_OK,
                  meta_searcher.BatchGetLocation(request_context.get(), {i * 2}, empty_mask, location_maps));
        ASSERT_TRUE(location_maps.empty() || location_maps[0].empty());
        location_maps.clear();
        ASSERT_EQ(ErrorCode::EC_OK,
                  meta_searcher.BatchGetLocation(request_context.get(), {i * 2 + 1}, empty_mask, location_maps));
        ASSERT_TRUE(location_maps.empty() || location_maps[0].empty());
    }
}

TEST_F(SchedulePlanExecutorTest, TestNonExistInstance) {
    CreateMetaIndexer(kTestInstanceName, "local");
    CreateDataStorage();

    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);

    CacheMetaDelRequest request{
        .instance_id = "test_instance_non_exist",
        .block_keys = {1, 2},
    };
    auto result = executor.Submit(request).get();
    ASSERT_EQ(ErrorCode::EC_NOENT, result.status);
}

TEST_F(SchedulePlanExecutorTest, TestStop) {
    CreateMetaIndexer(kTestInstanceName, "local");
    CreateDataStorage();

    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);
    executor.Stop();

    CacheMetaDelRequest request{
        .instance_id = kTestInstanceName,
        .block_keys = {1, 2},
    };
    auto future = executor.Submit(request);
    ASSERT_EQ(ErrorCode::EC_ERROR, future.get().status);
}

TEST_F(SchedulePlanExecutorTest, TestWorkerCountUsesEffectiveThreadCount) {
    SchedulePlanExecutor executor(0, meta_manager_, data_storage_manager_, metrics_registry_);
    EXPECT_EQ(1u, executor.GetWorkerCount());
}
// 测试设置状态为DELETING功能
TEST_F(SchedulePlanExecutorTest, TestSetStatusToDeleting) {
    // 创建 MetaIndexer
    CreateMetaIndexer(kTestInstanceName, "local");
    CreateDataStorage();
    // 创建 SchedulePlanExecutor (DataStorageManager可以为nullptr，因为我们只测试状态设置)
    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);

    // 添加测试数据
    auto request_context = std::make_shared<RequestContext>("test_trace_id");

    // 使用MetaSearcher添加location
    MetaSearcher meta_searcher(meta_manager_->GetMetaIndexer(kTestInstanceName));

    // 创建CacheLocation对象
    CacheLocationConstPtr new_location = SchedulePlanExecutorTestHelper::CreateCacheLocation(
        DataStorageType::DATA_STORAGE_TYPE_NFS,
        1,
        {SchedulePlanExecutorTestHelper::CreateLocationSpec("test_loc", "nfs://nfs_01/block200")});

    // 添加location
    std::vector<std::string> location_ids;
    ASSERT_EQ(ErrorCode::EC_OK,
              BatchAddLocationForTest(&meta_searcher, request_context.get(), {200}, {new_location}, location_ids));

    // 验证数据已添加
    std::vector<CacheLocationMap> location_maps;
    BlockMask empty_mask;
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher.BatchGetLocation(request_context.get(), {200}, empty_mask, location_maps));
    ASSERT_FALSE(location_maps.empty());

    // 提交删除任务
    CacheMetaDelRequest request{
        .instance_id = kTestInstanceName,
        .block_keys = {200},
    };

    // 提交任务后立即检查状态是否变为DELETING (Submit方法会同步设置状态)
    auto future = executor.Submit(request);

    // 检查状态是否已更新为DELETING
    location_maps.clear();
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher.BatchGetLocation(request_context.get(), {200}, empty_mask, location_maps));
    ASSERT_FALSE(location_maps.empty());

    for (const auto &location_map : location_maps) {
        for (const auto &loc_kv : location_map) {
            const auto &location = *loc_kv.second;
            ASSERT_EQ(CacheLocationStatus::CLS_DELETING, location.status())
                << "Location status should be CLS_DELETING after Submit";
        }
    }
    // 等待任务完成 (即使DataStorageManager为nullptr，任务也会完成，只是存储删除会失败)
    future.get();
}

TEST_F(SchedulePlanExecutorTest, TestMemoryPrimaryDeleteRequiresBackupAdmissionAndSync) {
    ASSERT_EQ(EC_OK, CreateMetaIndexer(kTestInstanceName, "local"));
    std::shared_ptr<MetaIndexer> indexer = meta_manager_->GetMetaIndexer(kTestInstanceName);
    auto &manager = *indexer->backend_manager_;
    manager.cache_backend_.reset(static_cast<MetaLocalBackend *>(manager.persistent_backend_.release()));
    auto backup = std::make_unique<SyncResultBackend>();
    ASSERT_EQ(EC_OK, backup->Init(kTestInstanceName, std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, backup->Open());
    auto *backup_ptr = backup.get();
    manager.persistent_backend_ = std::move(backup);
    manager.memory_primary_ = true;
    MetaSearcher searcher(indexer);
    RequestContext context("memory_primary_admission");
    auto location = SchedulePlanExecutorTestHelper::CreateCacheLocation();
    std::vector<std::string> ids;
    ASSERT_EQ(EC_OK, BatchAddLocationForTest(&searcher, &context, {42}, {location}, ids));
    std::vector<std::vector<ErrorCode>> results;
    ASSERT_EQ(EC_OK, searcher.BatchUpdateLocationStatus(&context, {42}, {{{ids[0], CLS_SERVING}}}, results));
    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);
    CacheLocationDelRequest request{kTestInstanceName, {42}, {{ids[0]}}, std::chrono::milliseconds(100)};
    auto failed = executor.PrepareDeleteTask(request);
    EXPECT_FALSE(failed.needs_physical_delete);
    EXPECT_EQ(EC_ERROR, failed.result.status);
    EXPECT_EQ(KeyVector{42}, failed.actual_task.block_keys);
    EXPECT_EQ(1, backup_ptr->sync_calls);
    CacheLocationMapVector local;
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager.GetLocationsFromPrimary(nullptr, {42}, local));
    EXPECT_EQ(CLS_DELETING, local[0].at(ids[0])->status());

    auto second_location = SchedulePlanExecutorTestHelper::CreateCacheLocation();
    std::vector<std::string> second_ids;
    ASSERT_EQ(EC_OK, BatchAddLocationForTest(&searcher, &context, {43}, {second_location}, second_ids));
    ASSERT_EQ(EC_OK, searcher.BatchUpdateLocationStatus(&context, {43}, {{{second_ids[0], CLS_SERVING}}}, results));
    backup_ptr->admit_upserts = false;
    backup_ptr->sync_ok = true;

    CacheLocationDelRequest unadmitted_request{
        kTestInstanceName, {43}, {{second_ids[0]}}, std::chrono::milliseconds(100)};
    auto unadmitted = executor.PrepareDeleteTask(unadmitted_request);
    EXPECT_TRUE(unadmitted.needs_physical_delete);
    EXPECT_EQ(EC_OK, unadmitted.result.status);
    EXPECT_EQ(KeyVector{43}, unadmitted.actual_task.block_keys);
    EXPECT_EQ(2, backup_ptr->sync_calls);
    EXPECT_EQ(KeyVector{43}, backup_ptr->last_sync_keys);
    EXPECT_EQ(KeyVector{43}, backup_ptr->forced_upsert_keys);
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager.GetLocationsFromPrimary(nullptr, {43}, local));
    EXPECT_EQ(CLS_DELETING, local[0].at(second_ids[0])->status());

    manager.force_deleting_async_enqueue_ = false;
    auto disabled_location = SchedulePlanExecutorTestHelper::CreateCacheLocation();
    std::vector<std::string> disabled_ids;
    ASSERT_EQ(EC_OK, BatchAddLocationForTest(&searcher, &context, {44}, {disabled_location}, disabled_ids));
    ASSERT_EQ(EC_OK, searcher.BatchUpdateLocationStatus(&context, {44}, {{{disabled_ids[0], CLS_SERVING}}}, results));
    auto disabled = executor.PrepareDeleteTask(
        CacheLocationDelRequest{kTestInstanceName, {44}, {{disabled_ids[0]}}, std::chrono::milliseconds(100)});
    EXPECT_FALSE(disabled.needs_physical_delete);
    EXPECT_EQ(EC_ERROR, disabled.result.status);
    EXPECT_TRUE(disabled.actual_task.block_keys.empty());
    EXPECT_EQ(2, backup_ptr->sync_calls);
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager.GetLocationsFromPrimary(nullptr, {44}, local));
    EXPECT_EQ(CLS_DELETING, local[0].at(disabled_ids[0])->status());
}

TEST_F(SchedulePlanExecutorTest, TestMemoryPrimaryDeleteForceEnqueuesOnlyUnadmittedKeys) {
    ASSERT_EQ(EC_OK, CreateMetaIndexer(kTestInstanceName, "local"));
    std::shared_ptr<MetaIndexer> indexer = meta_manager_->GetMetaIndexer(kTestInstanceName);
    auto &manager = *indexer->backend_manager_;
    manager.cache_backend_.reset(static_cast<MetaLocalBackend *>(manager.persistent_backend_.release()));
    auto backup = std::make_unique<SyncResultBackend>();
    ASSERT_EQ(EC_OK, backup->Init(kTestInstanceName, std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, backup->Open());
    auto *backup_ptr = backup.get();
    manager.persistent_backend_ = std::move(backup);
    manager.memory_primary_ = true;

    MetaSearcher searcher(indexer);
    RequestContext context("memory_primary_partial_admission");
    std::vector<std::string> ids;
    ASSERT_EQ(EC_OK,
              BatchAddLocationForTest(&searcher,
                                      &context,
                                      {44, 45, 46},
                                      {SchedulePlanExecutorTestHelper::CreateCacheLocation(),
                                       SchedulePlanExecutorTestHelper::CreateCacheLocation(),
                                       SchedulePlanExecutorTestHelper::CreateCacheLocation()},
                                      ids));
    std::vector<std::vector<ErrorCode>> results;
    ASSERT_EQ(
        EC_OK,
        searcher.BatchUpdateLocationStatus(&context,
                                           {44, 45, 46},
                                           {{{ids[0], CLS_SERVING}}, {{ids[1], CLS_SERVING}}, {{ids[2], CLS_SERVING}}},
                                           results));
    backup_ptr->rejected_upsert_keys = {44, 46};
    backup_ptr->rejected_force_upsert_keys.insert(46);
    backup_ptr->sync_ok = true;

    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);
    CacheLocationDelRequest request{
        kTestInstanceName, {44, 45, 46}, {{ids[0]}, {ids[1]}, {ids[2]}}, std::chrono::milliseconds(100)};
    auto admission = executor.PrepareDeleteTask(request);
    EXPECT_TRUE(admission.needs_physical_delete);
    EXPECT_EQ(EC_OK, admission.result.status);
    EXPECT_EQ((KeyVector{44, 45}), admission.actual_task.block_keys);
    EXPECT_EQ(1, backup_ptr->sync_calls);
    EXPECT_EQ((KeyVector{44, 45}), backup_ptr->last_sync_keys);
    EXPECT_THAT(backup_ptr->forced_upsert_keys, UnorderedElementsAre(44, 46));

    CacheLocationMapVector local;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}),
              manager.GetLocationsFromPrimary(nullptr, {44, 45, 46}, local));
    EXPECT_EQ(CLS_DELETING, local[0].at(ids[0])->status());
    EXPECT_EQ(CLS_DELETING, local[1].at(ids[1])->status());
    EXPECT_EQ(CLS_DELETING, local[2].at(ids[2])->status());
}

// 测试一个block_key对应多个location的情况
TEST_F(SchedulePlanExecutorTest, TestMultipleLocationsPerBlockKey) {
    // 创建 MetaIndexer
    CreateMetaIndexer(kTestInstanceName, "local");
    CreateDataStorage();
    // 创建 SchedulePlanExecutor
    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);

    // 添加测试数据，一个block_key对应多个location
    auto request_context = std::make_shared<RequestContext>("test_trace_id");

    // 使用MetaSearcher添加多个location
    MetaSearcher meta_searcher(meta_manager_->GetMetaIndexer(kTestInstanceName));

    // 创建多个CacheLocation对象
    CacheLocationConstPtr location1 = SchedulePlanExecutorTestHelper::CreateCacheLocation(
        DataStorageType::DATA_STORAGE_TYPE_NFS,
        1,
        {SchedulePlanExecutorTestHelper::CreateLocationSpec("TP0", "nfs://nfs_01/block1")});
    CacheLocationConstPtr location2 = SchedulePlanExecutorTestHelper::CreateCacheLocation(
        DataStorageType::DATA_STORAGE_TYPE_NFS,
        1,
        {SchedulePlanExecutorTestHelper::CreateLocationSpec("TP0", "nfs://nfs_01/block2")});
    CacheLocationConstPtr location3 = SchedulePlanExecutorTestHelper::CreateCacheLocation(
        DataStorageType::DATA_STORAGE_TYPE_NFS,
        1,
        {SchedulePlanExecutorTestHelper::CreateLocationSpec("TP0", "nfs://nfs_01/block3")});

    // 分别添加location到同一个block_key
    std::vector<std::string> location_ids1, location_ids2, location_ids3;
    ASSERT_EQ(ErrorCode::EC_OK,
              BatchAddLocationForTest(&meta_searcher, request_context.get(), {400}, {location1}, location_ids1));
    ASSERT_EQ(ErrorCode::EC_OK,
              BatchAddLocationForTest(&meta_searcher, request_context.get(), {400}, {location2}, location_ids2));
    ASSERT_EQ(ErrorCode::EC_OK,
              BatchAddLocationForTest(&meta_searcher, request_context.get(), {400}, {location3}, location_ids3));

    // 验证数据已添加
    std::vector<CacheLocationMap> location_maps;
    BlockMask empty_mask;
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher.BatchGetLocation(request_context.get(), {400}, empty_mask, location_maps));
    ASSERT_FALSE(location_maps.empty());
    ASSERT_EQ(1, location_maps.size());    // 应该只有一个block_key
    ASSERT_EQ(3, location_maps[0].size()); // 但包含三个location

    // 提交删除任务，设置延迟确保在检查状态时任务还没开始执行
    CacheMetaDelRequest request{
        .instance_id = kTestInstanceName,
        .block_keys = {400},
        .delay = std::chrono::milliseconds(1000),
    };

    // 提交任务
    auto future = executor.Submit(request);

    // 检查状态是否已更新为DELETING
    location_maps.clear();
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher.BatchGetLocation(request_context.get(), {400}, empty_mask, location_maps));
    ASSERT_FALSE(location_maps.empty());
    ASSERT_EQ(1, location_maps.size());    // 应该只有一个block_key
    ASSERT_EQ(3, location_maps[0].size()); // 但包含三个location

    // 检查所有location的状态是否都更新为DELETING
    for (const auto &loc_kv : location_maps[0]) {
        const auto &location = *loc_kv.second;
        KVCM_LOG_INFO("Location ID: %s, Status: %d", loc_kv.first.c_str(), location.status());
        ASSERT_EQ(CacheLocationStatus::CLS_DELETING, location.status())
            << "Location status should be CLS_DELETING after Submit";
    }

    // 等待任务完成
    auto result = future.get();
    ASSERT_TRUE(result.status == ErrorCode::EC_OK || result.status == ErrorCode::EC_PARTIAL_OK)
        << "Error message: " << result.error_message;
}
// 活跃复制围栏逐槽拒绝：被围栏的行保持 SERVING，兄弟行照常准入，聚合码仍为 EC_OK。
// 围栏不得改成 get_ecs 上的硬错误——那会把整批（含 trim 页）判成失败。
TEST_F(SchedulePlanExecutorTest, ReplicaSwapFenceSkipsOnlyFencedSlot) {
    CreateMetaIndexer(kTestInstanceName, "local");
    CreateDataStorage();
    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);
    auto request_context = std::make_shared<RequestContext>("test_trace_id");
    MetaSearcher meta_searcher(meta_manager_->GetMetaIndexer(kTestInstanceName));

    const auto fenced = SchedulePlanExecutorTestHelper::CreateCacheLocation(
        DataStorageType::DATA_STORAGE_TYPE_NFS,
        1,
        {SchedulePlanExecutorTestHelper::CreateLocationSpec("TP0", "nfs://nfs_01/fenced")});
    const auto sibling = SchedulePlanExecutorTestHelper::CreateCacheLocation(
        DataStorageType::DATA_STORAGE_TYPE_NFS,
        1,
        {SchedulePlanExecutorTestHelper::CreateLocationSpec("TP0", "nfs://nfs_01/sibling")});
    std::vector<std::string> fenced_ids;
    std::vector<std::string> sibling_ids;
    ASSERT_EQ(ErrorCode::EC_OK,
              BatchAddLocationForTest(&meta_searcher, request_context.get(), {401}, {fenced}, fenced_ids));
    ASSERT_EQ(ErrorCode::EC_OK,
              BatchAddLocationForTest(&meta_searcher, request_context.get(), {401}, {sibling}, sibling_ids));
    ASSERT_EQ(1u, fenced_ids.size());
    ASSERT_EQ(1u, sibling_ids.size());

    executor.SetCopyFenceSnapshotReader([&](const std::string &instance_id, const KeyVector &keys) {
        EXPECT_EQ(kTestInstanceName, instance_id);
        EXPECT_EQ(KeyVector{401}, keys);
        return CopyLocationFenceSnapshot{{401, {.source_id = fenced_ids[0]}}};
    });

    std::vector<CacheLocationMap> before;
    BlockMask empty_mask;
    ASSERT_EQ(ErrorCode::EC_OK, meta_searcher.BatchGetLocation(request_context.get(), {401}, empty_mask, before));
    const auto fenced_status_before = before[0].at(fenced_ids[0])->status();

    CacheLocationDelRequest request;
    request.instance_id = kTestInstanceName;
    request.block_keys = {401};
    request.location_ids = {{fenced_ids[0], sibling_ids[0]}};
    request.delay = std::chrono::milliseconds(1000);
    auto future = executor.Submit(request);

    std::vector<CacheLocationMap> maps;
    ASSERT_EQ(ErrorCode::EC_OK, meta_searcher.BatchGetLocation(request_context.get(), {401}, empty_mask, maps));
    ASSERT_EQ(1u, maps.size());
    ASSERT_EQ(2u, maps[0].size());
    EXPECT_EQ(fenced_status_before, maps[0].at(fenced_ids[0])->status());
    EXPECT_EQ(CacheLocationStatus::CLS_DELETING, maps[0].at(sibling_ids[0])->status());

    const auto result = future.get();
    EXPECT_TRUE(result.status == ErrorCode::EC_OK || result.status == ErrorCode::EC_PARTIAL_OK)
        << "Error message: " << result.error_message;
}

// SubmitMetaDelete 同时服务客户端 RemoveCache，不是纯拆除路径，因此同样受围栏约束。
TEST_F(SchedulePlanExecutorTest, ExplicitMetaDeleteRejectsWholeBatchWhenOneLocationIsFenced) {
    CreateMetaIndexer(kTestInstanceName, "local");
    CreateDataStorage();
    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);
    auto request_context = std::make_shared<RequestContext>("test_trace_id");
    MetaSearcher meta_searcher(meta_manager_->GetMetaIndexer(kTestInstanceName));

    const auto fenced = SchedulePlanExecutorTestHelper::CreateCacheLocation(
        DataStorageType::DATA_STORAGE_TYPE_NFS,
        1,
        {SchedulePlanExecutorTestHelper::CreateLocationSpec("TP0", "nfs://nfs_01/meta_fenced")});
    const auto sibling = SchedulePlanExecutorTestHelper::CreateCacheLocation(
        DataStorageType::DATA_STORAGE_TYPE_NFS,
        1,
        {SchedulePlanExecutorTestHelper::CreateLocationSpec("TP0", "nfs://nfs_01/meta_sibling")});
    std::vector<std::string> fenced_ids;
    std::vector<std::string> sibling_ids;
    ASSERT_EQ(ErrorCode::EC_OK,
              BatchAddLocationForTest(&meta_searcher, request_context.get(), {402}, {fenced}, fenced_ids));
    ASSERT_EQ(ErrorCode::EC_OK,
              BatchAddLocationForTest(&meta_searcher, request_context.get(), {403}, {sibling}, sibling_ids));

    const KeyVector keys{403, 402};
    std::vector<CacheLocationMap> before;
    BlockMask empty_mask;
    ASSERT_EQ(ErrorCode::EC_OK, meta_searcher.BatchGetLocation(request_context.get(), keys, empty_mask, before));

    size_t snapshots = 0;
    executor.SetCopyFenceSnapshotReader([&](const std::string &instance_id, const KeyVector &requested) {
        ++snapshots;
        EXPECT_EQ(kTestInstanceName, instance_id);
        EXPECT_EQ(keys, requested);
        return CopyLocationFenceSnapshot{{402, {.source_id = fenced_ids[0]}}};
    });

    CacheMetaDelRequest request{
        .instance_id = kTestInstanceName,
        .block_keys = keys,
        .delay = std::chrono::milliseconds(1000),
    };
    ErrorCode admission_ec = EC_OK;
    auto future = executor.Submit(request, &admission_ec);
    EXPECT_EQ(EC_EXIST, admission_ec);
    EXPECT_EQ(EC_EXIST, future.get().status);
    EXPECT_EQ(1u, snapshots);

    std::vector<CacheLocationMap> maps;
    ASSERT_EQ(ErrorCode::EC_OK, meta_searcher.BatchGetLocation(request_context.get(), keys, empty_mask, maps));
    ASSERT_EQ(2u, maps.size());
    EXPECT_TRUE(maps[0].at(sibling_ids[0])->Equals(*before[0].at(sibling_ids[0])));
    EXPECT_TRUE(maps[1].at(fenced_ids[0])->Equals(*before[1].at(fenced_ids[0])));
}

// 测试存储删除功能
TEST_F(SchedulePlanExecutorTest, TestStorageDelete) {
    // 创建 NFS 存储配置
    CreateDataStorage();

    // 创建 MetaIndexer
    CreateMetaIndexer(kTestInstanceName, "local");

    // 创建 SchedulePlanExecutor
    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);

    // 添加测试数据，使用NFS URI格式
    auto request_context = std::make_shared<RequestContext>("test_trace_id");

    // 使用MetaSearcher添加location
    MetaSearcher meta_searcher(meta_manager_->GetMetaIndexer(kTestInstanceName));

    // 创建CacheLocation对象
    CacheLocationConstPtr location = SchedulePlanExecutorTestHelper::CreateCacheLocation(
        DataStorageType::DATA_STORAGE_TYPE_NFS,
        1,
        {SchedulePlanExecutorTestHelper::CreateLocationSpec("test_loc", "nfs://nfs_01/test_block_for_storage_delete")});

    // 添加location
    std::vector<std::string> location_ids;
    ASSERT_EQ(ErrorCode::EC_OK,
              BatchAddLocationForTest(&meta_searcher, request_context.get(), {300}, {location}, location_ids));

    // 验证数据已添加
    std::vector<CacheLocationMap> location_maps;
    BlockMask empty_mask;
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher.BatchGetLocation(request_context.get(), {300}, empty_mask, location_maps));
    ASSERT_FALSE(location_maps.empty());
    ASSERT_EQ(1, location_maps[0].size());

    // 提交删除任务
    CacheMetaDelRequest request{
        .instance_id = kTestInstanceName,
        .block_keys = {300},
    };

    auto future = executor.Submit(request);
    auto result = future.get();

    // 验证删除结果 (应该成功，因为我们正确配置了存储)
    ASSERT_TRUE(result.status == ErrorCode::EC_OK || result.status == ErrorCode::EC_PARTIAL_OK)
        << "Error message: " << result.error_message;

    // 验证数据已被删除
    location_maps.clear();
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher.BatchGetLocation(request_context.get(), {300}, empty_mask, location_maps));
    ASSERT_TRUE(location_maps.empty() || location_maps[0].empty());
}

// 测试延迟执行功能
TEST_F(SchedulePlanExecutorTest, TestDelayExecution) {
    // 创建 MetaIndexer
    CreateMetaIndexer(kTestInstanceName, "local");
    CreateDataStorage();

    // 创建 SchedulePlanExecutor
    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);

    // 添加测试数据
    auto request_context = std::make_shared<RequestContext>("test_trace_id");

    // 使用MetaSearcher添加location
    MetaSearcher meta_searcher(meta_manager_->GetMetaIndexer(kTestInstanceName));

    // 创建CacheLocation对象
    CacheLocationConstPtr location = SchedulePlanExecutorTestHelper::CreateCacheLocation(
        DataStorageType::DATA_STORAGE_TYPE_NFS,
        1,
        {SchedulePlanExecutorTestHelper::CreateLocationSpec("test_loc", "nfs://nfs_01/test_block_for_delay")});

    // 添加location
    std::vector<std::string> location_ids;
    ASSERT_EQ(ErrorCode::EC_OK,
              BatchAddLocationForTest(&meta_searcher, request_context.get(), {500}, {location}, location_ids));

    // 验证数据已添加
    std::vector<CacheLocationMap> location_maps;
    BlockMask empty_mask;
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher.BatchGetLocation(request_context.get(), {500}, empty_mask, location_maps));
    ASSERT_FALSE(location_maps.empty());
    ASSERT_EQ(1, location_maps[0].size());

    // 记录开始时间
    auto start_time = std::chrono::steady_clock::now();

    // 提交一个延迟500毫秒的任务
    std::chrono::microseconds delay = std::chrono::milliseconds(500);
    CacheMetaDelRequest request{
        .instance_id = kTestInstanceName,
        .block_keys = {500},
        .delay = delay,
    };

    auto future = executor.Submit(request);

    // 等待任务完成
    auto result = future.get();

    // 验证删除结果
    ASSERT_TRUE(result.status == ErrorCode::EC_OK || result.status == ErrorCode::EC_PARTIAL_OK)
        << "Error message: " << result.error_message;

    // 验证数据已被删除
    location_maps.clear();
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher.BatchGetLocation(request_context.get(), {500}, empty_mask, location_maps));
    ASSERT_TRUE(location_maps.empty() || location_maps[0].empty());

    // 验证任务确实延迟执行了
    auto end_time = std::chrono::steady_clock::now();
    auto execution_duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);

    // 由于系统调度等因素，允许一定的误差范围（如100毫秒）
    ASSERT_GE(execution_duration.count(), delay.count() / 1000 - 10)
        << "Task executed too early, expected delay: " << delay.count() / 1000 - 10
        << "ms, actual execution time: " << execution_duration.count() << "ms";
}

TEST_F(SchedulePlanExecutorTest, OnlineDeleteStopsAfterDetachButExplicitInstanceCleanupStillRuns) {
    ASSERT_EQ(ErrorCode::EC_OK, CreateMetaIndexer(kTestInstanceName, "local"));
    ASSERT_EQ(ErrorCode::EC_OK, CreateDataStorage());
    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);

    const std::shared_ptr<MetaIndexer> indexer = meta_manager_->GetMetaIndexer(kTestInstanceName);
    ASSERT_NE(nullptr, indexer);
    MetaSearcher meta_searcher(indexer);
    auto request_context = std::make_shared<RequestContext>("detach_indexer");
    const auto location = SchedulePlanExecutorTestHelper::CreateCacheLocation(
        DataStorageType::DATA_STORAGE_TYPE_NFS,
        1,
        {SchedulePlanExecutorTestHelper::CreateLocationSpec("test_loc", "nfs://nfs_01/detach_indexer")});
    std::vector<std::string> location_ids;
    ASSERT_EQ(ErrorCode::EC_OK,
              BatchAddLocationForTest(&meta_searcher, request_context.get(), {501}, {location}, location_ids));

    auto future = executor.Submit(CacheMetaDelRequest{
        .instance_id = kTestInstanceName,
        .block_keys = {501},
        .delay = std::chrono::milliseconds(50),
    });
    const auto detached_indexer = meta_manager_->ExtractMetaIndexer(kTestInstanceName);
    EXPECT_EQ(indexer, detached_indexer);
    EXPECT_EQ(nullptr, meta_manager_->GetMetaIndexer(kTestInstanceName));

    EXPECT_EQ(EC_SERVICE_NOT_LEADER, future.get().status);
    CacheLocationMapVector after;
    ASSERT_EQ(EC_OK, meta_searcher.BatchGetLocation(request_context.get(), {501}, {}, after));
    ASSERT_EQ(CLS_DELETING, after.front().at(location_ids.front())->status());
    executor.Deletes().SetPaused(true);
    auto cleanup = executor.Submit(CacheMetaDelRequest{kTestInstanceName, {501}}, detached_indexer).get();
    EXPECT_EQ(1u, cleanup.reclaimed_locations) << cleanup.error_message;
}

// 测试多个延迟任务的执行顺序
TEST_F(SchedulePlanExecutorTest, TestMultipleDelayedTasksExecutionOrder) {
    // 创建 MetaIndexer
    CreateMetaIndexer(kTestInstanceName, "local");
    CreateDataStorage();

    // 创建 SchedulePlanExecutor
    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);

    // 添加测试数据
    auto request_context = std::make_shared<RequestContext>("test_trace_id");

    // 使用MetaSearcher添加location
    MetaSearcher meta_searcher(meta_manager_->GetMetaIndexer(kTestInstanceName));

    for (int i = 0; i < 3; i++) {
        // 创建CacheLocation对象
        CacheLocationConstPtr location = SchedulePlanExecutorTestHelper::CreateCacheLocation(
            DataStorageType::DATA_STORAGE_TYPE_NFS,
            1,
            {SchedulePlanExecutorTestHelper::CreateLocationSpec(
                "test_loc", "nfs://nfs_01/test_block_for_delay_order_" + std::to_string(i))});

        // 添加location
        std::vector<std::string> location_ids;
        ASSERT_EQ(ErrorCode::EC_OK,
                  BatchAddLocationForTest(&meta_searcher, request_context.get(), {600 + i}, {location}, location_ids));

        // 验证数据已添加
        std::vector<CacheLocationMap> location_maps;
        BlockMask empty_mask;
        ASSERT_EQ(ErrorCode::EC_OK,
                  meta_searcher.BatchGetLocation(request_context.get(), {600 + i}, empty_mask, location_maps));
        ASSERT_FALSE(location_maps.empty());
        ASSERT_EQ(1, location_maps[0].size());
    }

    // 记录开始时间
    auto start_time = std::chrono::steady_clock::now();

    // 提交多个不同延迟的任务
    std::vector<std::chrono::microseconds> delays = {
        std::chrono::milliseconds(600), // 最晚执行
        std::chrono::milliseconds(300), // 中间执行
        std::chrono::milliseconds(100)  // 最先执行
    };

    std::vector<std::future<PlanExecuteResult>> futures;
    for (int i = 0; i < 3; i++) {
        CacheMetaDelRequest request{
            .instance_id = kTestInstanceName,
            .block_keys = {600 + i},
            .delay = delays[i],
        };
        futures.push_back(executor.Submit(request));
    }

    // 等待所有任务完成
    for (int i = 0; i < 3; i++) {
        auto result = futures[i].get();
        ASSERT_TRUE(result.status == ErrorCode::EC_OK || result.status == ErrorCode::EC_PARTIAL_OK)
            << "Error message: " << result.error_message;
    }

    // 验证所有数据都已被删除
    for (int i = 0; i < 3; i++) {
        std::vector<CacheLocationMap> location_maps;
        BlockMask empty_mask;
        ASSERT_EQ(ErrorCode::EC_OK,
                  meta_searcher.BatchGetLocation(request_context.get(), {600 + i}, empty_mask, location_maps));
        ASSERT_TRUE(location_maps.empty() || location_maps[0].empty());
    }

    // 验证总执行时间至少等于最长的延迟时间
    auto end_time = std::chrono::steady_clock::now();
    auto execution_duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);

    // 最长的延迟是600ms，加上一些误差范围
    ASSERT_GE(execution_duration.count(), 590)
        << "Tasks executed too quickly, expected at least 590ms, actual: " << execution_duration.count() << "ms";
}

// 测试CacheLocationDelRequest的Submit方法
TEST_F(SchedulePlanExecutorTest, TestSubmitLocationDelRequest) {
    // 创建 MetaIndexer
    CreateMetaIndexer(kTestInstanceName, "local");
    CreateDataStorage();

    // 创建 SchedulePlanExecutor
    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);

    // 添加测试数据，一个block_key对应多个location
    auto request_context = std::make_shared<RequestContext>("test_trace_id");

    // 使用MetaSearcher添加多个location
    MetaSearcher meta_searcher(meta_manager_->GetMetaIndexer(kTestInstanceName));

    // 创建多个CacheLocation对象
    CacheLocationConstPtr location1 = SchedulePlanExecutorTestHelper::CreateCacheLocation(
        DataStorageType::DATA_STORAGE_TYPE_NFS,
        1,
        {SchedulePlanExecutorTestHelper::CreateLocationSpec("TP0", "nfs://nfs_01/block100")});
    CacheLocationConstPtr location2 = SchedulePlanExecutorTestHelper::CreateCacheLocation(
        DataStorageType::DATA_STORAGE_TYPE_NFS,
        1,
        {SchedulePlanExecutorTestHelper::CreateLocationSpec("TP0", "nfs://nfs_01/block101")});
    CacheLocationConstPtr location3 = SchedulePlanExecutorTestHelper::CreateCacheLocation(
        DataStorageType::DATA_STORAGE_TYPE_NFS,
        1,
        {SchedulePlanExecutorTestHelper::CreateLocationSpec("TP0", "nfs://nfs_01/block102")});

    // 分别添加location到同一个block_key
    std::vector<std::string> location_ids1, location_ids2, location_ids3;
    ASSERT_EQ(ErrorCode::EC_OK,
              BatchAddLocationForTest(&meta_searcher, request_context.get(), {700}, {location1}, location_ids1));
    ASSERT_EQ(ErrorCode::EC_OK,
              BatchAddLocationForTest(&meta_searcher, request_context.get(), {700}, {location2}, location_ids2));
    ASSERT_EQ(ErrorCode::EC_OK,
              BatchAddLocationForTest(&meta_searcher, request_context.get(), {700}, {location3}, location_ids3));

    // 验证数据已添加
    std::vector<CacheLocationMap> location_maps;
    BlockMask empty_mask;
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher.BatchGetLocation(request_context.get(), {700}, empty_mask, location_maps));
    ASSERT_FALSE(location_maps.empty());
    ASSERT_EQ(1, location_maps.size());    // 应该只有一个block_key
    ASSERT_EQ(3, location_maps[0].size()); // 但包含三个location

    // 记录原始location IDs
    std::vector<std::string> original_location_ids;
    for (const auto &loc_kv : location_maps[0]) {
        original_location_ids.push_back(loc_kv.first);
    }
    ASSERT_EQ(3, original_location_ids.size());
    const CacheLocationStatus untouched_location_status = location_maps[0].at(original_location_ids[2])->status();

    // 提交删除特定location的任务
    CacheLocationDelRequest request{
        .instance_id = kTestInstanceName,
        .block_keys = {700},
        .location_ids = {std::vector<std::string>{original_location_ids[0],
                                                  original_location_ids[1]}}, // 删除前两个location
        .delay = std::chrono::milliseconds(1000),                             // 添加延迟方便DELETING检查
    };

    // 提交任务
    auto future = executor.Submit(request);

    // 检查状态是否已更新为DELETING
    location_maps.clear();
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher.BatchGetLocation(request_context.get(), {700}, empty_mask, location_maps));
    ASSERT_FALSE(location_maps.empty());
    ASSERT_EQ(1, location_maps.size());    // 应该只有一个block_key
    ASSERT_EQ(3, location_maps[0].size()); // 但包含三个location

    // 检查被标记为删除的location的状态是否都更新为DELETING
    int deleting_count = 0;
    for (const auto &loc_kv : location_maps[0]) {
        const auto &location = *loc_kv.second;
        if (loc_kv.first == original_location_ids[0] || loc_kv.first == original_location_ids[1]) {
            // 这两个应该被标记为DELETING
            ASSERT_EQ(CacheLocationStatus::CLS_DELETING, location.status())
                << "Location " << loc_kv.first << " status should be CLS_DELETING after Submit";
            deleting_count++;
        } else {
            // 其他location应该保持原状态
            ASSERT_NE(CacheLocationStatus::CLS_DELETING, location.status())
                << "Location " << loc_kv.first << " status should not be CLS_DELETING";
        }
    }
    ASSERT_EQ(2, deleting_count); // 应该有两个location被标记为删除

    // 等待任务完成
    auto result = future.get();
    ASSERT_TRUE(result.status == ErrorCode::EC_OK || result.status == ErrorCode::EC_PARTIAL_OK)
        << "Error message: " << result.error_message;

    // 验证被删除的location确实被删除了
    location_maps.clear();
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher.BatchGetLocation(request_context.get(), {700}, empty_mask, location_maps));
    ASSERT_FALSE(location_maps.empty());
    ASSERT_EQ(1, location_maps.size());    // 应该只有一个block_key
    ASSERT_EQ(1, location_maps[0].size()); // 只剩一个location，因为删除了两个

    // 确认剩下的location是第三个
    for (const auto &loc_kv : location_maps[0]) {
        ASSERT_EQ(original_location_ids[2], loc_kv.first) << "Only the third location should remain after deletion";
    }

    // Snapshot cleanup carries the serialized location observed by its scan.
    // If the stable location has since been replaced, the stale cleanup must
    // not mark the refreshed value as deleting.
    CacheLocationDelRequest stale_conditional_request{
        .instance_id = kTestInstanceName,
        .block_keys = {700},
        .location_ids = {{original_location_ids[2]}},
        .delay = std::chrono::seconds(0),
        .expected_location_values = {{"value-observed-before-refresh"}},
    };
    auto stale_result = executor.Submit(stale_conditional_request).get();
    ASSERT_EQ(ErrorCode::EC_OK, stale_result.status);

    location_maps.clear();
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher.BatchGetLocation(request_context.get(), {700}, empty_mask, location_maps));
    ASSERT_EQ(1u, location_maps.size());
    ASSERT_EQ(1u, location_maps[0].size());
    ASSERT_EQ(untouched_location_status, location_maps[0].at(original_location_ids[2])->status());
}

TEST_F(SchedulePlanExecutorTest, TestMetaDeleteDeduplicatesKeys) {
    const std::string instance = "ordinary_duplicate_meta_delete";
    const std::vector<LocationSpecInfo> specs{LocationSpecInfo("tp0", 4096)};
    const std::shared_ptr<InstanceInfo> info = std::make_shared<InstanceInfo>(
        "", "group", instance, 1024, specs, ModelDeployment{}, std::vector<LocationSpecGroup>{}, 0);
    const std::shared_ptr<MetaIndexerConfig> config = std::make_shared<MetaIndexerConfig>();
    ASSERT_EQ(EC_OK, meta_manager_->CreateMetaIndexer(instance, config, {}, info));
    const std::shared_ptr<MetaIndexer> indexer = meta_manager_->GetMetaIndexer(instance);
    ASSERT_NE(nullptr, indexer);
    MetaSearcher searcher(indexer);
    RequestContext context("duplicate_meta_delete");
    const KeyVector keys{1, 2, 3};
    const std::string location_id = "kvs#event_report_l2#mem#127.0.0.1:1";
    std::vector<std::vector<MetaSearcher::ReplaceLocationSpecsTask>> tasks;
    for (const int64_t key : keys) {
        tasks.push_back({MetaSearcher::ReplaceLocationSpecsTask{
            location_id,
            DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
            CLS_SERVING,
            {LocationSpec("tp0", "event_report://127.0.0.1:1/mem?s_v=11111111&size=7&block=" + std::to_string(key))}}});
    }
    std::vector<ErrorCode> seed_results;
    ASSERT_EQ(EC_OK, searcher.BatchReplaceLocationSpecs(&context, keys, tasks, seed_results, nullptr));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}), seed_results);

    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);
    CacheMetaDelRequest request{.instance_id = instance, .block_keys = {2, 1, 2, 1}};
    std::future<PlanExecuteResult> pending = executor.Submit(request);
    ASSERT_TRUE(pending.valid());
    ASSERT_EQ(std::future_status::ready, pending.wait_for(std::chrono::seconds(3)));
    const PlanExecuteResult deleted = pending.get();
    ASSERT_EQ(EC_OK, deleted.status) << deleted.error_message;
    EXPECT_EQ((KeyVector{2, 1, 2, 1}), request.block_keys);

    CacheLocationMapVector locations;
    const MetaIndexer::Result read = indexer->GetLocations(&context, keys, locations);
    ASSERT_EQ((std::vector<ErrorCode>{EC_NOENT, EC_NOENT, EC_OK}), read.error_codes);
    ASSERT_EQ(3u, locations.size());
    EXPECT_TRUE(locations[0].empty());
    EXPECT_TRUE(locations[1].empty());
    EXPECT_EQ(1u, locations[2].count(location_id));
    EXPECT_EQ(1u, indexer->GetKeyCount());
    EXPECT_EQ(1u, indexer->GetLocationCount());
    EXPECT_EQ(7u, indexer->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2));
}

TEST_F(SchedulePlanExecutorTest, TestEventReportLocationDeleteSkipsPhysicalBackend) {
    ASSERT_EQ(EC_OK, CreateMetaIndexer(kTestInstanceName, "local"));

    class CountingDeleteBackend : public DataStorageBackend {
    public:
        CountingDeleteBackend(std::atomic<size_t> &delete_calls, std::atomic<size_t> &deleted_uris)
            : DataStorageBackend(nullptr), delete_calls_(delete_calls), deleted_uris_(deleted_uris) {
            config_.set_type(DataStorageType::DATA_STORAGE_TYPE_DUMMY);
            config_.set_global_unique_name("external_cache");
            SetOpen(true);
            SetAvailable(true);
        }
        DataStorageType GetType() override { return DataStorageType::DATA_STORAGE_TYPE_DUMMY; }
        bool Available() override { return true; }
        double GetStorageUsageRatio(const std::string &) const override { return 0.0; }
        const StorageConfig &GetStorageConfig() override { return config_; }
        ErrorCode DoOpen(const StorageConfig &, const std::string &) override { return EC_OK; }
        ErrorCode Close() override { return EC_OK; }
        std::vector<std::pair<ErrorCode, DataStorageUri>>
        Create(const std::vector<std::string> &, size_t, const std::string &, std::function<void()>) override {
            return {};
        }
        std::vector<ErrorCode>
        Delete(const std::vector<DataStorageUri> &uris, const std::string &, std::function<void()>) override {
            ++delete_calls_;
            deleted_uris_.fetch_add(uris.size(), std::memory_order_relaxed);
            return std::vector<ErrorCode>(uris.size(), EC_OK);
        }
        std::vector<bool> Exist(const std::vector<DataStorageUri> &uris) override {
            return std::vector<bool>(uris.size(), true);
        }
        std::vector<ErrorCode> Lock(const std::vector<DataStorageUri> &uris) override {
            return std::vector<ErrorCode>(uris.size(), EC_OK);
        }
        std::vector<ErrorCode> UnLock(const std::vector<DataStorageUri> &uris) override {
            return std::vector<ErrorCode>(uris.size(), EC_OK);
        }

    private:
        std::atomic<size_t> &delete_calls_;
        std::atomic<size_t> &deleted_uris_;
        StorageConfig config_;
    };

    std::atomic<size_t> delete_calls{0};
    std::atomic<size_t> deleted_uris{0};
    data_storage_manager_->storage_map_["external_cache"] =
        std::make_shared<CountingDeleteBackend>(delete_calls, deleted_uris);

    auto request_context = std::make_shared<RequestContext>("metadata_only_delete");
    MetaSearcher meta_searcher(meta_manager_->GetMetaIndexer(kTestInstanceName));
    const int64_t block_key = 701;
    auto location = SchedulePlanExecutorTestHelper::CreateCacheLocation(
        DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
        1,
        {SchedulePlanExecutorTestHelper::CreateLocationSpec(
            "tp0", "event_report://external_cache/cache/block701?s_v=11111111")});
    std::vector<std::string> location_ids;
    ASSERT_EQ(EC_OK,
              BatchAddLocationForTest(&meta_searcher, request_context.get(), {block_key}, {location}, location_ids));
    ASSERT_EQ(1u, location_ids.size());

    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);
    CacheLocationDelRequest request{
        .instance_id = kTestInstanceName,
        .block_keys = {block_key},
        .location_ids = {{location_ids.front()}},
        .metadata_only = true,
    };
    const auto result = executor.Submit(request).get();
    ASSERT_EQ(EC_OK, result.status);
    EXPECT_EQ(0u, delete_calls.load());

    std::vector<CacheLocationMap> location_maps;
    BlockMask empty_mask;
    ASSERT_EQ(EC_OK, meta_searcher.BatchGetLocation(request_context.get(), {block_key}, empty_mask, location_maps));
    ASSERT_EQ(1u, location_maps.size());
    EXPECT_TRUE(location_maps.front().empty());

    const int64_t control_block_key = 702;
    std::vector<std::string> control_location_ids;
    ASSERT_EQ(EC_OK,
              BatchAddLocationForTest(
                  &meta_searcher, request_context.get(), {control_block_key}, {location}, control_location_ids));
    ASSERT_EQ(1u, control_location_ids.size());
    CacheLocationDelRequest control_request{
        .instance_id = kTestInstanceName,
        .block_keys = {control_block_key},
        .location_ids = {{control_location_ids.front()}},
    };
    const auto control_result = executor.Submit(control_request).get();
    ASSERT_EQ(EC_OK, control_result.status);
    EXPECT_EQ(0u, delete_calls.load());

    const int64_t ordinary_block_key = 703;
    auto ordinary_location = SchedulePlanExecutorTestHelper::CreateCacheLocation(
        DataStorageType::DATA_STORAGE_TYPE_DUMMY,
        1,
        {SchedulePlanExecutorTestHelper::CreateLocationSpec("tp0", "dummy://external_cache/cache/block703")});
    std::vector<std::string> ordinary_location_ids;
    ASSERT_EQ(
        EC_OK,
        BatchAddLocationForTest(
            &meta_searcher, request_context.get(), {ordinary_block_key}, {ordinary_location}, ordinary_location_ids));
    ASSERT_EQ(1u, ordinary_location_ids.size());
    CacheLocationDelRequest ordinary_request{
        .instance_id = kTestInstanceName,
        .block_keys = {ordinary_block_key},
        .location_ids = {{ordinary_location_ids.front()}},
    };
    const auto ordinary_result = executor.Submit(ordinary_request).get();
    ASSERT_EQ(EC_OK, ordinary_result.status);
    EXPECT_EQ(1u, delete_calls.load());
    EXPECT_EQ(1u, deleted_uris.load());

    const int64_t mixed_block_key = 704;
    auto mixed_event_location = SchedulePlanExecutorTestHelper::CreateCacheLocation(
        DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
        1,
        {SchedulePlanExecutorTestHelper::CreateLocationSpec(
            "tp0", "event_report://external_cache/cache/block704?s_v=11111111")});
    auto mixed_ordinary_location = SchedulePlanExecutorTestHelper::CreateCacheLocation(
        DataStorageType::DATA_STORAGE_TYPE_DUMMY,
        1,
        {SchedulePlanExecutorTestHelper::CreateLocationSpec("tp0", "dummy://external_cache/cache/block704")});
    std::vector<std::string> mixed_location_ids;
    ASSERT_EQ(
        EC_OK,
        BatchAddLocationForTest(
            &meta_searcher, request_context.get(), {mixed_block_key}, {mixed_event_location}, mixed_location_ids));
    ASSERT_EQ(
        EC_OK,
        BatchAddLocationForTest(
            &meta_searcher, request_context.get(), {mixed_block_key}, {mixed_ordinary_location}, mixed_location_ids));
    const auto mixed_result = executor
                                  .Submit(CacheMetaDelRequest{
                                      .instance_id = kTestInstanceName,
                                      .block_keys = {mixed_block_key},
                                  })
                                  .get();
    ASSERT_EQ(EC_OK, mixed_result.status);
    EXPECT_EQ(2u, delete_calls.load());
    EXPECT_EQ(2u, deleted_uris.load());
}

TEST_F(SchedulePlanExecutorTest, TestPhysicalDeleteHandlesMissingUrisIdempotentlyAndLogsRealFailures) {
    ASSERT_EQ(EC_OK, CreateMetaIndexer(kTestInstanceName, "local"));

    Stub log_stub;
    physical_delete_warnings.clear();
    log_stub.set(ADDR(LoggerBroker, Log), CapturePhysicalDeleteWarnings);
    auto backend = std::make_shared<RecordingDeleteBackend>();
    data_storage_manager_->storage_map_["gc_delete_backend"] = backend;
    MetaSearcher meta_searcher(meta_manager_->GetMetaIndexer(kTestInstanceName));
    RequestContext context("gc_physical_delete_test");
    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);

    const auto add_location =
        [&](int64_t block_key, const std::vector<std::string> &uris, CacheLocationStatus status = CLS_SERVING) {
            std::vector<LocationSpec> specs;
            for (size_t i = 0; i < uris.size(); ++i) {
                specs.emplace_back("tp" + std::to_string(i), uris[i]);
            }
            const auto location = SchedulePlanExecutorTestHelper::CreateCacheLocation(
                DataStorageType::DATA_STORAGE_TYPE_DUMMY, specs.size(), specs);
            std::vector<std::string> location_ids;
            EXPECT_EQ(EC_OK, BatchAddLocationForTest(&meta_searcher, &context, {block_key}, {location}, location_ids));
            EXPECT_EQ(1u, location_ids.size());
            if (location_ids.empty()) {
                return std::string{};
            }
            // BatchAddLocation always initializes metadata as WRITING.
            std::vector<std::vector<ErrorCode>> update_results;
            EXPECT_EQ(EC_OK,
                      meta_searcher.BatchUpdateLocationStatus(
                          &context, {block_key}, {{{location_ids.front(), status}}}, update_results));
            return location_ids.front();
        };
    const auto expect_location_deleted = [&](int64_t block_key) {
        std::vector<CacheLocationMap> locations;
        BlockMask empty_mask;
        EXPECT_EQ(EC_OK, meta_searcher.BatchGetLocation(&context, {block_key}, empty_mask, locations));
        ASSERT_EQ(1u, locations.size());
        EXPECT_TRUE(locations.front().empty());
    };

    const std::string missing_uri = "dummy://gc_delete_backend/missing?size=1";
    const std::string existing_uri = "dummy://gc_delete_backend/existing?size=1";
    const int64_t mixed_block_key = 710;
    const std::string mixed_location_id = add_location(mixed_block_key, {missing_uri, existing_uri});
    CacheLocationDelRequest mixed_request{
        .instance_id = kTestInstanceName,
        .block_keys = {mixed_block_key},
        .location_ids = {{mixed_location_id}},
        .confirmed_missing_uris = {missing_uri},
    };
    const auto mixed_result = executor.Submit(mixed_request).get();
    ASSERT_EQ(EC_OK, mixed_result.status) << mixed_result.error_message;
    ASSERT_EQ(1u, backend->delete_batches.size());
    ASSERT_EQ(1u, backend->delete_batches.front().size());
    EXPECT_EQ(existing_uri, backend->delete_batches.front().front().ToUriString());
    EXPECT_FALSE(mixed_result.error_logged);
    EXPECT_TRUE(physical_delete_warnings.empty());
    expect_location_deleted(mixed_block_key);

    // When every spec is absent, metadata is still removed without calling Delete.
    const int64_t missing_block_key = 713;
    const std::string missing_location_id = add_location(missing_block_key, {missing_uri});
    const auto missing_result = executor
                                    .Submit(CacheLocationDelRequest{
                                        .instance_id = kTestInstanceName,
                                        .block_keys = {missing_block_key},
                                        .location_ids = {{missing_location_id}},
                                        .confirmed_missing_uris = {missing_uri},
                                    })
                                    .get();
    EXPECT_EQ(EC_OK, missing_result.status);
    EXPECT_EQ(1u, backend->delete_batches.size());
    EXPECT_TRUE(physical_delete_warnings.empty());
    expect_location_deleted(missing_block_key);

    // A mixed GC batch must still physically delete orphan WRITING data.
    const int64_t orphan_block_key = 714;
    const std::string orphan_uri = "dummy://gc_delete_backend/orphan?size=1";
    const std::string orphan_location_id = add_location(orphan_block_key, {orphan_uri}, CLS_WRITING);
    const std::string missing_sibling_id = add_location(orphan_block_key, {missing_uri});
    auto orphan_submission = executor.SubmitAsync(CacheLocationDelRequest{
        .instance_id = kTestInstanceName,
        .block_keys = {orphan_block_key},
        .location_ids = {{orphan_location_id, missing_sibling_id}},
        .authoritative_read = true,
        .confirmed_missing_uris = {missing_uri},
    });
    ASSERT_TRUE(orphan_submission.accepted);
    EXPECT_EQ(EC_OK, orphan_submission.future.get().status);
    ASSERT_EQ(2u, backend->delete_batches.size());
    ASSERT_EQ(1u, backend->delete_batches.back().size());
    EXPECT_EQ(orphan_uri, backend->delete_batches.back().front().ToUriString());
    expect_location_deleted(orphan_block_key);

    // Refresh one Location between the worker's read and CAS. Only the unchanged
    // Location is admitted; its existing spec still needs Delete.
    const int64_t partial_block_key = 715;
    const std::string refreshed_uri = "dummy://gc_delete_backend/refreshed?size=1";
    const std::string unchanged_id = add_location(partial_block_key, {missing_uri, existing_uri});
    const std::string refreshed_id = add_location(partial_block_key, {refreshed_uri});
    CacheLocationMapVector before;
    BlockMask empty_mask;
    ASSERT_EQ(EC_OK, meta_searcher.BatchGetLocation(&context, {partial_block_key}, empty_mask, before));
    ASSERT_EQ(1u, before.size());
    CacheLocationDelRequest partial_request{
        .instance_id = kTestInstanceName,
        .block_keys = {partial_block_key},
        .location_ids = {{unchanged_id, refreshed_id}},
        .expected_location_values = {{before.front().at(unchanged_id)->ToJsonString(),
                                      before.front().at(refreshed_id)->ToJsonString()}},
        .authoritative_read = true,
        .confirmed_missing_uris = {missing_uri, refreshed_uri},
    };
    Stub cas_stub;
    cas_refresh_stub = &cas_stub;
    location_to_refresh_during_cas = refreshed_id;
    cas_stub.set(ADDR(MetaIndexer, ReadModifyWriteLocation), RefreshLocationBeforeRmw);
    auto partial_submission = executor.SubmitAsync(partial_request);
    ASSERT_TRUE(partial_submission.accepted);
    EXPECT_EQ(EC_OK, partial_submission.future.get().status);
    cas_refresh_stub = nullptr;
    ASSERT_EQ(3u, backend->delete_batches.size());
    ASSERT_EQ(1u, backend->delete_batches.back().size());
    EXPECT_EQ(existing_uri, backend->delete_batches.back().front().ToUriString());
    CacheLocationMapVector after;
    ASSERT_EQ(EC_OK, meta_searcher.BatchGetLocation(&context, {partial_block_key}, empty_mask, after));
    ASSERT_EQ(1u, after.size());
    ASSERT_EQ(1u, after.front().size());
    EXPECT_EQ(CLS_WRITING, after.front().at(refreshed_id)->status());
    EXPECT_TRUE(physical_delete_warnings.empty());

    backend->delete_result = EC_NOENT;
    const std::string noent_uri = "dummy://gc_delete_backend/already_deleted?size=1";
    const int64_t noent_block_key = 711;
    const std::string noent_location_id = add_location(noent_block_key, {noent_uri});
    const auto noent_result = executor
                                  .Submit(CacheLocationDelRequest{
                                      .instance_id = kTestInstanceName,
                                      .block_keys = {noent_block_key},
                                      .location_ids = {{noent_location_id}},
                                  })
                                  .get();
    EXPECT_EQ(EC_OK, noent_result.status) << noent_result.error_message;
    EXPECT_FALSE(noent_result.error_logged);
    EXPECT_TRUE(physical_delete_warnings.empty());
    expect_location_deleted(noent_block_key);

    backend->delete_result = EC_ERROR;
    const std::string error_uri = "dummy://gc_delete_backend/error?size=1";
    const std::string timeout_uri = "dummy://gc_delete_backend/timeout?size=1";
    const std::string other_uri = "dummy://gc_other_backend/error?size=1";
    backend->delete_results_by_uri[timeout_uri] = EC_TIMEOUT;
    auto other_backend = std::make_shared<RecordingDeleteBackend>("gc_other_backend");
    other_backend->delete_result = EC_ERROR;
    data_storage_manager_->storage_map_["gc_other_backend"] = other_backend;
    const int64_t error_block_key = 712;
    const std::string error_location_id = add_location(error_block_key, {error_uri, timeout_uri, other_uri});
    const auto error_result = executor
                                  .Submit(CacheLocationDelRequest{
                                      .instance_id = kTestInstanceName,
                                      .block_keys = {error_block_key},
                                      .location_ids = {{error_location_id}},
                                  })
                                  .get();
    EXPECT_EQ(EC_PARTIAL_OK, error_result.status);
    EXPECT_TRUE(error_result.error_logged);
    EXPECT_NE(std::string::npos, error_result.error_message.find("failed[2]"));
    EXPECT_THAT(physical_delete_warnings,
                UnorderedElementsAre(
                    "storage delete failed, instance[" + kTestInstanceName + "] storage[gc_delete_backend] uri[" +
                        error_uri + "] ec[" + std::to_string(EC_ERROR) + "]",
                    "storage delete failed, instance[" + kTestInstanceName + "] storage[gc_delete_backend] uri[" +
                        timeout_uri + "] ec[" + std::to_string(EC_TIMEOUT) + "]",
                    "storage delete failed, instance[" + kTestInstanceName + "] storage[gc_other_backend] uri[" +
                        other_uri + "] ec[" + std::to_string(EC_ERROR) + "]"));
    expect_location_deleted(error_block_key);

    // Worker/admission errors have not been diagnosed by DoLocationDelTask.
    // They must remain visible to GC even though ordinary Delete errors are logged.
    backend->throw_on_delete = true;
    const int64_t exception_block_key = 716;
    const std::string exception_location_id = add_location(exception_block_key, {existing_uri});
    auto exception_submission = executor.SubmitAsync(CacheLocationDelRequest{
        .instance_id = kTestInstanceName,
        .block_keys = {exception_block_key},
        .location_ids = {{exception_location_id}},
    });
    ASSERT_TRUE(exception_submission.accepted);
    const auto exception_result = exception_submission.future.get();
    EXPECT_EQ(EC_ERROR, exception_result.status);
    EXPECT_FALSE(exception_result.error_logged);
    EXPECT_THAT(exception_result.error_message, HasSubstr("injected storage delete exception"));
    EXPECT_EQ(3u, physical_delete_warnings.size());
    const auto admission_error = executor
                                     .Submit(CacheLocationDelRequest{
                                         .instance_id = "missing_instance",
                                         .block_keys = {1},
                                         .location_ids = {{"missing_location"}},
                                     })
                                     .get();
    EXPECT_EQ(EC_NOENT, admission_error.status);
    EXPECT_FALSE(admission_error.error_logged);
}

TEST_F(SchedulePlanExecutorTest, TestEventReportMetadataDeleteRevalidatesTokenOnWorker) {
    ASSERT_EQ(EC_OK, CreateMetaIndexer(kTestInstanceName, "local"));
    auto backend = CreateEventReportStorage("event_report_l2");
    ASSERT_TRUE(backend);

    const ReporterSnapshotKey reporter{kTestInstanceName, "127.0.0.1:8080"};
    ASSERT_EQ(EC_OK, backend->RegisterNode(reporter.instance_id, reporter.host_ip_port, {"mem"}));
    uint64_t lifecycle_generation = 0;
    ASSERT_EQ(EC_OK,
              backend->UnregisterNodeForHostDown(reporter.instance_id, reporter.host_ip_port, lifecycle_generation));

    const KeyVector keys{703};
    const std::string location_id = backend->BuildLocationId("mem", reporter.host_ip_port);
    MetaSearcher meta_searcher(meta_manager_->GetMetaIndexer(kTestInstanceName));
    RequestContext context("event_report_executor_test");
    std::vector<std::vector<MetaSearcher::ReplaceLocationSpecsTask>> replace_tasks = {{
        {location_id,
         backend->GetStorageType(),
         CLS_SERVING,
         {LocationSpec("tp0", "event_report://127.0.0.1:8080/mem?size=11")}},
    }};
    std::vector<ErrorCode> per_key_ec;
    ASSERT_EQ(EC_OK, meta_searcher.BatchReplaceLocationSpecs(&context, keys, replace_tasks, per_key_ec));

    std::vector<CacheLocationMap> locations;
    BlockMask empty_mask;
    ASSERT_EQ(EC_OK, meta_searcher.BatchGetLocation(&context, keys, empty_mask, locations));
    const std::string expected_value = locations.front().at(location_id)->ToJsonString();

    EventReportMetadataDelRequest request{
        .instance_id = kTestInstanceName,
        .block_keys = keys,
        .targets = {{EventReportMetadataDeleteTarget{
            .location_id = location_id,
            .expected_location_value = expected_value,
            .backend_unique_name = "event_report_l2",
            .storage_type = backend->GetStorageType(),
            .expected_backend = backend,
            .cleanup_token =
                EventReportBackend::MaintenanceCleanupToken{
                    .reason = EventReportBackend::MaintenanceCleanupReason::kDownHost,
                    .reporter_key = reporter,
                    .lifecycle_generation = lifecycle_generation,
                },
        }}},
    };

    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);
    std::promise<void> blocker_started;
    std::promise<void> release_blocker;
    const auto release_future = release_blocker.get_future().share();
    ASSERT_TRUE(executor.SubmitTask([&blocker_started, release_future]() {
        blocker_started.set_value();
        release_future.wait();
    }));
    ASSERT_EQ(std::future_status::ready, blocker_started.get_future().wait_for(std::chrono::seconds(1)));
    auto submit_result = executor.SubmitAsync(request);
    ASSERT_TRUE(submit_result.accepted);
    ASSERT_TRUE(submit_result.future.valid());
    EXPECT_EQ(std::future_status::timeout, submit_result.future.wait_for(std::chrono::milliseconds(10)));
    release_blocker.set_value();
    EXPECT_EQ(EC_OK, submit_result.future.get().status);

    locations.clear();
    ASSERT_EQ(EC_OK, meta_searcher.BatchGetLocation(&context, keys, empty_mask, locations));
    ASSERT_EQ(1u, locations.size());
    EXPECT_TRUE(locations.front().empty());
    EXPECT_EQ(1,
              metrics_registry_
                  ->GetCounter("cache_gc.event_report_delete_location_count",
                               {{"reason", "down_host"}, {"status", "deleted"}})
                  .Get());
}

TEST_F(SchedulePlanExecutorTest, TestEventReportMetadataDeleteSkipsStaleLifecycleToken) {
    ASSERT_EQ(EC_OK, CreateMetaIndexer(kTestInstanceName, "local"));
    auto backend = CreateEventReportStorage("event_report_l2_stale");
    ASSERT_TRUE(backend);

    const ReporterSnapshotKey reporter{kTestInstanceName, "127.0.0.2:8080"};
    ASSERT_EQ(EC_OK, backend->RegisterNode(reporter.instance_id, reporter.host_ip_port, {"mem"}));
    uint64_t old_generation = 0;
    ASSERT_EQ(EC_OK, backend->UnregisterNodeForHostDown(reporter.instance_id, reporter.host_ip_port, old_generation));

    const KeyVector keys{704};
    const std::string location_id = backend->BuildLocationId("mem", reporter.host_ip_port);
    MetaSearcher meta_searcher(meta_manager_->GetMetaIndexer(kTestInstanceName));
    RequestContext context("event_report_executor_stale_test");
    std::vector<std::vector<MetaSearcher::ReplaceLocationSpecsTask>> replace_tasks = {{
        {location_id,
         backend->GetStorageType(),
         CLS_SERVING,
         {LocationSpec("tp0", "event_report://127.0.0.2:8080/mem?size=13")}},
    }};
    std::vector<ErrorCode> per_key_ec;
    ASSERT_EQ(EC_OK, meta_searcher.BatchReplaceLocationSpecs(&context, keys, replace_tasks, per_key_ec));
    std::vector<CacheLocationMap> locations;
    BlockMask empty_mask;
    ASSERT_EQ(EC_OK, meta_searcher.BatchGetLocation(&context, keys, empty_mask, locations));
    const std::string expected_value = locations.front().at(location_id)->ToJsonString();

    EventReportMetadataDelRequest request{
        .instance_id = kTestInstanceName,
        .block_keys = keys,
        .targets = {{EventReportMetadataDeleteTarget{
            .location_id = location_id,
            .expected_location_value = expected_value,
            .backend_unique_name = "event_report_l2_stale",
            .storage_type = backend->GetStorageType(),
            .expected_backend = backend,
            .cleanup_token =
                EventReportBackend::MaintenanceCleanupToken{
                    .reason = EventReportBackend::MaintenanceCleanupReason::kDownHost,
                    .reporter_key = reporter,
                    .lifecycle_generation = old_generation,
                },
        }}},
    };

    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);
    std::promise<void> blocker_started;
    std::promise<void> release_blocker;
    const auto release_future = release_blocker.get_future().share();
    ASSERT_TRUE(executor.SubmitTask([&blocker_started, release_future]() {
        blocker_started.set_value();
        release_future.wait();
    }));
    ASSERT_EQ(std::future_status::ready, blocker_started.get_future().wait_for(std::chrono::seconds(1)));
    auto submit_result = executor.SubmitAsync(request);
    ASSERT_TRUE(submit_result.accepted);
    ASSERT_EQ(EC_OK, backend->RegisterNode(reporter.instance_id, reporter.host_ip_port, {"mem"}));
    release_blocker.set_value();
    EXPECT_EQ(EC_OK, submit_result.future.get().status);

    locations.clear();
    ASSERT_EQ(EC_OK, meta_searcher.BatchGetLocation(&context, keys, empty_mask, locations));
    ASSERT_EQ(1u, locations.size());
    EXPECT_EQ(1u, locations.front().count(location_id));
    EXPECT_EQ(1,
              metrics_registry_
                  ->GetCounter("cache_gc.event_report_delete_location_count",
                               {{"reason", "down_host"}, {"status", "mismatch"}})
                  .Get());
}

TEST_F(SchedulePlanExecutorTest, TestEventReportMetadataDeleteRejectsInvalidRequestWithoutFuture) {
    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);
    EventReportMetadataDelRequest request{.instance_id = kTestInstanceName, .block_keys = {1}, .targets = {}};
    auto submit_result = executor.SubmitAsync(request);
    EXPECT_FALSE(submit_result.accepted);
    EXPECT_FALSE(submit_result.future.valid());
}

// 测试CacheLocationDelRequest的Submit方法 - 非存在实例
TEST_F(SchedulePlanExecutorTest, TestSubmitLocationDelRequestNonExistInstance) {
    CreateMetaIndexer(kTestInstanceName, "local");
    CreateDataStorage();

    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);

    CacheLocationDelRequest request{
        .instance_id = "test_instance_non_exist",
        .block_keys = {1, 2},
        .location_ids = {{"loc1"}, {"loc2"}},
        .delay = std::chrono::milliseconds(0),
    };
    auto future = executor.Submit(request);
    auto result = future.get();
    ASSERT_EQ(ErrorCode::EC_NOENT, result.status);
}

// 测试CacheLocationDelRequest的Submit方法 - 延迟执行
TEST_F(SchedulePlanExecutorTest, TestSubmitLocationDelRequestWithDelay) {
    // 创建 MetaIndexer
    CreateMetaIndexer(kTestInstanceName, "local");
    CreateDataStorage();

    // 创建 SchedulePlanExecutor
    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);

    // 添加测试数据
    auto request_context = std::make_shared<RequestContext>("test_trace_id");

    // 使用MetaSearcher添加location
    MetaSearcher meta_searcher(meta_manager_->GetMetaIndexer(kTestInstanceName));

    // 创建CacheLocation对象
    CacheLocationConstPtr location = SchedulePlanExecutorTestHelper::CreateCacheLocation(
        DataStorageType::DATA_STORAGE_TYPE_NFS,
        1,
        {SchedulePlanExecutorTestHelper::CreateLocationSpec("test_loc", "nfs://nfs_01/test_block_for_location_delay")});

    // 添加location
    std::vector<std::string> location_ids;
    ASSERT_EQ(ErrorCode::EC_OK,
              BatchAddLocationForTest(&meta_searcher, request_context.get(), {800}, {location}, location_ids));

    // 验证数据已添加
    std::vector<CacheLocationMap> location_maps;
    BlockMask empty_mask;
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher.BatchGetLocation(request_context.get(), {800}, empty_mask, location_maps));
    ASSERT_FALSE(location_maps.empty());
    ASSERT_EQ(1, location_maps[0].size());

    // 记录原始location ID
    std::string original_location_id = location_maps[0].begin()->first;

    // 记录开始时间
    auto start_time = std::chrono::steady_clock::now();

    // 提交一个延迟500毫秒的任务
    std::chrono::microseconds delay = std::chrono::milliseconds(500);
    CacheLocationDelRequest request{
        .instance_id = kTestInstanceName,
        .block_keys = {800},
        .location_ids = {{original_location_id}}, // 删除特定location
        .delay = delay,
    };

    auto future = executor.Submit(request);

    // 等待任务完成
    auto result = future.get();

    // 验证删除结果
    ASSERT_TRUE(result.status == ErrorCode::EC_OK || result.status == ErrorCode::EC_PARTIAL_OK)
        << "Error message: " << result.error_message;

    // 验证数据已被删除
    location_maps.clear();
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher.BatchGetLocation(request_context.get(), {800}, empty_mask, location_maps));
    ASSERT_TRUE(location_maps.empty() || location_maps[0].empty());

    // 验证任务确实延迟执行了
    auto end_time = std::chrono::steady_clock::now();
    auto execution_duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);

    // 由于系统调度等因素，允许一定的误差范围（如100毫秒）
    ASSERT_GE(execution_duration.count(), delay.count() / 1000 - 100)
        << "Task executed too early, expected delay: " << delay.count() / 1000 - 100
        << "ms, actual execution time: " << execution_duration.count() << "ms";
}

TEST_F(SchedulePlanExecutorTest, TestSubmitAsyncAdmissionRunsOnWorkerAndReturnsQuickly) {
    ASSERT_EQ(ErrorCode::EC_OK, CreateMetaIndexer(kTestInstanceName, "local"));
    ASSERT_EQ(ErrorCode::EC_OK, CreateDataStorage());

    auto request_context = std::make_shared<RequestContext>("async_admission_test");
    MetaSearcher meta_searcher(meta_manager_->GetMetaIndexer(kTestInstanceName));
    auto location = SchedulePlanExecutorTestHelper::CreateCacheLocation(
        DataStorageType::DATA_STORAGE_TYPE_NFS,
        1,
        {SchedulePlanExecutorTestHelper::CreateLocationSpec("test_loc", "nfs://nfs_01/async_admission?size=1")});
    std::vector<std::string> location_ids;
    ASSERT_EQ(ErrorCode::EC_OK,
              BatchAddLocationForTest(&meta_searcher, request_context.get(), {900}, {location}, location_ids));
    ASSERT_EQ(1, location_ids.size());
    std::vector<CacheLocationMap> initial_location_maps;
    BlockMask empty_mask;
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher.BatchGetLocation(request_context.get(), {900}, empty_mask, initial_location_maps));
    ASSERT_EQ(1, initial_location_maps.size());
    const auto initial_status = initial_location_maps.front().at(location_ids.front())->status();

    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);
    std::promise<void> blocker_started;
    std::promise<void> release_blocker;
    auto release_blocker_future = release_blocker.get_future().share();
    ASSERT_TRUE(executor.SubmitTask([&blocker_started, release_blocker_future] {
        blocker_started.set_value();
        release_blocker_future.wait();
    }));
    ASSERT_EQ(std::future_status::ready, blocker_started.get_future().wait_for(std::chrono::seconds(1)));

    CacheLocationDelRequest request{
        .instance_id = kTestInstanceName,
        .block_keys = {900},
        .location_ids = {{location_ids.front()}},
    };
    const auto begin = std::chrono::steady_clock::now();
    auto submit_result = executor.SubmitAsync(request);
    const auto submit_cost = std::chrono::steady_clock::now() - begin;
    ASSERT_TRUE(submit_result.accepted);
    ASSERT_TRUE(submit_result.future.valid());
    EXPECT_LT(std::chrono::duration_cast<std::chrono::milliseconds>(submit_cost).count(), 100);

    std::vector<CacheLocationMap> location_maps;
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher.BatchGetLocation(request_context.get(), {900}, empty_mask, location_maps));
    ASSERT_EQ(initial_status, location_maps.front().at(location_ids.front())->status());

    release_blocker.set_value();
    const auto result = submit_result.future.get();
    EXPECT_TRUE(result.status == ErrorCode::EC_OK || result.status == ErrorCode::EC_PARTIAL_OK) << result.error_message;
}

TEST_F(SchedulePlanExecutorTest, TestSubmitAsyncMetaSelectsAllLocationsAndSkipsDeleting) {
    ASSERT_EQ(ErrorCode::EC_OK, CreateMetaIndexer(kTestInstanceName, "local"));
    ASSERT_EQ(ErrorCode::EC_OK, CreateDataStorage());

    auto request_context = std::make_shared<RequestContext>("async_meta_selection_test");
    MetaSearcher meta_searcher(meta_manager_->GetMetaIndexer(kTestInstanceName));
    std::vector<std::string> location_ids;
    for (int location_idx = 0; location_idx < 2; ++location_idx) {
        auto location = SchedulePlanExecutorTestHelper::CreateCacheLocation(
            DataStorageType::DATA_STORAGE_TYPE_NFS,
            1,
            {SchedulePlanExecutorTestHelper::CreateLocationSpec("test_loc_" + std::to_string(location_idx),
                                                                "nfs://nfs_01/async_meta_selection_" +
                                                                    std::to_string(location_idx) + "?size=1")});
        std::vector<std::string> added_location_ids;
        ASSERT_EQ(
            ErrorCode::EC_OK,
            BatchAddLocationForTest(&meta_searcher, request_context.get(), {903}, {location}, added_location_ids));
        ASSERT_EQ(1, added_location_ids.size());
        location_ids.push_back(added_location_ids.front());
    }

    Stub stub;
    sync_entered.store(false);
    sync_completed.store(false);
    release_sync.store(true);
    sync_delay_ms.store(0);
    sync_thread_hash.store(0);
    stub.set(ADDR(MetaIndexer, Sync), MetaIndexer_Sync_stub);

    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);
    CacheMetaDelRequest request{
        .instance_id = kTestInstanceName,
        .block_keys = {903},
        .delay = std::chrono::seconds(10),
    };
    const auto caller_thread_hash = std::hash<std::thread::id>{}(std::this_thread::get_id());
    auto first_submit_result = executor.SubmitAsync(request);
    ASSERT_TRUE(first_submit_result.accepted);

    const auto sync_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (!sync_completed.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < sync_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_TRUE(sync_completed.load(std::memory_order_acquire));
    EXPECT_NE(caller_thread_hash, sync_thread_hash.load(std::memory_order_relaxed));
    EXPECT_EQ(std::future_status::timeout, first_submit_result.future.wait_for(std::chrono::milliseconds(10)));

    std::vector<CacheLocationMap> location_maps;
    BlockMask empty_mask;
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher.BatchGetLocation(request_context.get(), {903}, empty_mask, location_maps));
    ASSERT_EQ(1, location_maps.size());
    ASSERT_EQ(2, location_maps.front().size());
    for (const auto &location_id : location_ids) {
        ASSERT_EQ(CacheLocationStatus::CLS_DELETING, location_maps.front().at(location_id)->status());
    }

    sync_entered.store(false, std::memory_order_release);
    auto second_submit_result = executor.SubmitAsync(request);
    ASSERT_TRUE(second_submit_result.accepted);
    ASSERT_EQ(std::future_status::ready, second_submit_result.future.wait_for(std::chrono::seconds(1)));
    EXPECT_EQ(ErrorCode::EC_OK, second_submit_result.future.get().status);
    EXPECT_FALSE(sync_entered.load(std::memory_order_acquire));

    executor.Stop();
    ASSERT_EQ(std::future_status::ready, first_submit_result.future.wait_for(std::chrono::seconds(1)));
    EXPECT_EQ(ErrorCode::EC_ERROR, first_submit_result.future.get().status);
    stub.reset(ADDR(MetaIndexer, Sync));
}

TEST_F(SchedulePlanExecutorTest, TestSubmitAsyncMetaAdmissionCancelledOnStop) {
    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);
    std::promise<void> blocker_started;
    std::promise<void> release_blocker;
    auto release_blocker_future = release_blocker.get_future().share();
    ASSERT_TRUE(executor.SubmitTask([&blocker_started, release_blocker_future] {
        blocker_started.set_value();
        release_blocker_future.wait();
    }));
    ASSERT_EQ(std::future_status::ready, blocker_started.get_future().wait_for(std::chrono::seconds(1)));

    const auto submit_begin = std::chrono::steady_clock::now();
    auto submit_result = executor.SubmitAsync(CacheMetaDelRequest{
        .instance_id = kTestInstanceName,
        .block_keys = {904},
    });
    const auto submit_cost = std::chrono::steady_clock::now() - submit_begin;
    ASSERT_TRUE(submit_result.accepted);
    ASSERT_TRUE(submit_result.future.valid());
    EXPECT_LT(std::chrono::duration_cast<std::chrono::milliseconds>(submit_cost).count(), 100);

    std::thread stop_thread([&executor]() { executor.Stop(); });
    const auto future_status = submit_result.future.wait_for(std::chrono::seconds(1));
    release_blocker.set_value();
    stop_thread.join();

    ASSERT_EQ(std::future_status::ready, future_status);
    const auto result = submit_result.future.get();
    EXPECT_EQ(ErrorCode::EC_ERROR, result.status);
    EXPECT_NE(std::string::npos, result.error_message.find("before delete admission"));
}

TEST_F(SchedulePlanExecutorTest, TestSubmitAsyncDelayStartsAfterSyncAndDoesNotOccupyWorker) {
    ASSERT_EQ(ErrorCode::EC_OK, CreateMetaIndexer(kTestInstanceName, "local"));
    ASSERT_EQ(ErrorCode::EC_OK, CreateDataStorage());

    auto request_context = std::make_shared<RequestContext>("async_delay_test");
    MetaSearcher meta_searcher(meta_manager_->GetMetaIndexer(kTestInstanceName));
    auto location = SchedulePlanExecutorTestHelper::CreateCacheLocation(
        DataStorageType::DATA_STORAGE_TYPE_NFS,
        1,
        {SchedulePlanExecutorTestHelper::CreateLocationSpec("test_loc", "nfs://nfs_01/async_delay?size=1")});
    std::vector<std::string> location_ids;
    ASSERT_EQ(ErrorCode::EC_OK,
              BatchAddLocationForTest(&meta_searcher, request_context.get(), {901}, {location}, location_ids));

    Stub stub;
    sync_entered.store(false);
    sync_completed.store(false);
    release_sync.store(true);
    sync_delay_ms.store(150);
    sync_thread_hash.store(0);
    stub.set(ADDR(MetaIndexer, Sync), MetaIndexer_Sync_stub);

    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);
    CacheLocationDelRequest request{
        .instance_id = kTestInstanceName,
        .block_keys = {901},
        .location_ids = {{location_ids.front()}},
        .delay = std::chrono::milliseconds(250),
    };
    const auto caller_thread_hash = std::hash<std::thread::id>{}(std::this_thread::get_id());
    const auto begin = std::chrono::steady_clock::now();
    auto submit_result = executor.SubmitAsync(request);
    const auto submit_cost = std::chrono::steady_clock::now() - begin;
    ASSERT_TRUE(submit_result.accepted);
    EXPECT_LT(std::chrono::duration_cast<std::chrono::milliseconds>(submit_cost).count(), 100);

    const auto sync_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (!sync_entered.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < sync_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_TRUE(sync_entered.load(std::memory_order_acquire));
    EXPECT_NE(caller_thread_hash, sync_thread_hash.load(std::memory_order_relaxed));

    const auto deleting_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    bool deleting = false;
    while (std::chrono::steady_clock::now() < deleting_deadline) {
        std::vector<CacheLocationMap> location_maps;
        BlockMask empty_mask;
        ASSERT_EQ(ErrorCode::EC_OK,
                  meta_searcher.BatchGetLocation(request_context.get(), {901}, empty_mask, location_maps));
        deleting = !location_maps.empty() && !location_maps.front().empty() &&
                   location_maps.front().at(location_ids.front())->status() == CacheLocationStatus::CLS_DELETING;
        if (deleting) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_TRUE(deleting);

    const auto sync_completed_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (!sync_completed.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < sync_completed_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_TRUE(sync_completed.load(std::memory_order_acquire));

    std::promise<void> immediate_task_done;
    auto immediate_task_future = immediate_task_done.get_future();
    ASSERT_TRUE(executor.SubmitTask([&immediate_task_done] { immediate_task_done.set_value(); }));
    EXPECT_EQ(std::future_status::ready, immediate_task_future.wait_for(std::chrono::milliseconds(100)));

    const auto result = submit_result.future.get();
    const auto elapsed = std::chrono::steady_clock::now() - begin;
    EXPECT_TRUE(result.status == ErrorCode::EC_OK || result.status == ErrorCode::EC_PARTIAL_OK) << result.error_message;
    EXPECT_GE(std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count(), 380);
    stub.reset(ADDR(MetaIndexer, Sync));
}

TEST_F(SchedulePlanExecutorTest, TestSubmitAsyncCompletesFailureAndExceptionPaths) {
    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);
    CacheLocationDelRequest request{
        .instance_id = "missing_instance",
        .block_keys = {1},
        .location_ids = {{"location"}},
    };

    auto missing_result = executor.SubmitAsync(request);
    ASSERT_TRUE(missing_result.accepted);
    ASSERT_EQ(std::future_status::ready, missing_result.future.wait_for(std::chrono::seconds(1)));
    EXPECT_EQ(ErrorCode::EC_NOENT, missing_result.future.get().status);

    auto missing_meta_result = executor.SubmitAsync(CacheMetaDelRequest{
        .instance_id = "missing_instance",
        .block_keys = {1},
    });
    ASSERT_TRUE(missing_meta_result.accepted);
    ASSERT_EQ(std::future_status::ready, missing_meta_result.future.wait_for(std::chrono::seconds(1)));
    EXPECT_EQ(ErrorCode::EC_NOENT, missing_meta_result.future.get().status);

    Stub stub;
    stub.set(ADDR(MetaIndexerManager, GetMetaIndexer), MetaIndexerManager_GetMetaIndexer_throw_stub);
    auto exception_result = executor.SubmitAsync(request);
    ASSERT_TRUE(exception_result.accepted);
    ASSERT_EQ(std::future_status::ready, exception_result.future.wait_for(std::chrono::seconds(1)));
    const auto result = exception_result.future.get();
    EXPECT_EQ(ErrorCode::EC_ERROR, result.status);
    EXPECT_NE(std::string::npos, result.error_message.find("injected GetMetaIndexer exception"));

    auto meta_exception_result = executor.SubmitAsync(CacheMetaDelRequest{
        .instance_id = "missing_instance",
        .block_keys = {1},
    });
    ASSERT_TRUE(meta_exception_result.accepted);
    ASSERT_EQ(std::future_status::ready, meta_exception_result.future.wait_for(std::chrono::seconds(1)));
    const auto meta_result = meta_exception_result.future.get();
    EXPECT_EQ(ErrorCode::EC_ERROR, meta_result.status);
    EXPECT_NE(std::string::npos, meta_result.error_message.find("injected GetMetaIndexer exception"));
    stub.reset(ADDR(MetaIndexerManager, GetMetaIndexer));
}

TEST_F(SchedulePlanExecutorTest, TestSubmitAsyncSecondEnqueueFailureCompletesFuture) {
    ASSERT_EQ(ErrorCode::EC_OK, CreateMetaIndexer(kTestInstanceName, "local"));
    ASSERT_EQ(ErrorCode::EC_OK, CreateDataStorage());

    auto request_context = std::make_shared<RequestContext>("async_second_enqueue_test");
    MetaSearcher meta_searcher(meta_manager_->GetMetaIndexer(kTestInstanceName));
    auto location = SchedulePlanExecutorTestHelper::CreateCacheLocation(
        DataStorageType::DATA_STORAGE_TYPE_NFS,
        1,
        {SchedulePlanExecutorTestHelper::CreateLocationSpec("test_loc", "nfs://nfs_01/second_enqueue?size=1")});
    std::vector<std::string> location_ids;
    ASSERT_EQ(ErrorCode::EC_OK,
              BatchAddLocationForTest(&meta_searcher, request_context.get(), {902}, {location}, location_ids));

    Stub stub;
    sync_entered.store(false);
    release_sync.store(false);
    sync_delay_ms.store(0);
    stub.set(ADDR(MetaIndexer, Sync), MetaIndexer_Sync_stub);

    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);
    CacheLocationDelRequest request{
        .instance_id = kTestInstanceName,
        .block_keys = {902},
        .location_ids = {{location_ids.front()}},
        .delay = std::chrono::milliseconds(10),
    };
    auto submit_result = executor.SubmitAsync(request);
    ASSERT_TRUE(submit_result.accepted);

    const auto sync_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (!sync_entered.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < sync_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_TRUE(sync_entered.load(std::memory_order_acquire));
    executor.stop_.store(true);
    executor.condition_.notify_all();
    release_sync.store(true, std::memory_order_release);

    ASSERT_EQ(std::future_status::ready, submit_result.future.wait_for(std::chrono::seconds(1)));
    const auto result = submit_result.future.get();
    EXPECT_EQ(ErrorCode::EC_ERROR, result.status);
    EXPECT_NE(std::string::npos, result.error_message.find("physical delete task"));
    executor.Stop();
    stub.reset(ADDR(MetaIndexer, Sync));
}

TEST_F(SchedulePlanExecutorTest, TestSubmitAsyncRejectedHasNoFuture) {
    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);
    executor.Stop();
    const auto location_submit_result = executor.SubmitAsync(CacheLocationDelRequest{});
    EXPECT_FALSE(location_submit_result.accepted);
    EXPECT_FALSE(location_submit_result.future.valid());
    const auto meta_submit_result = executor.SubmitAsync(CacheMetaDelRequest{});
    EXPECT_FALSE(meta_submit_result.accepted);
    EXPECT_FALSE(meta_submit_result.future.valid());
}

namespace {
std::mutex copy_batch_test_mutex;
std::vector<size_t> copy_batch_test_sizes;
bool copy_batch_test_short = false;
std::vector<ErrorCode> CopyBatchTestBackend(void *,
                                            RequestContext *,
                                            const std::string &,
                                            const std::vector<DataStorageUri> &src,
                                            const std::vector<DataStorageUri> &) {
    std::lock_guard<std::mutex> lock(copy_batch_test_mutex);
    copy_batch_test_sizes.push_back(src.size());
    if (copy_batch_test_short)
        return {};
    std::vector<ErrorCode> results(src.size(), EC_OK);
    for (size_t i = 0; i < src.size(); ++i) {
        if (src[i].GetPath() == "/throws") {
            throw std::runtime_error("injected storage Copy exception");
        }
        if (src[i].GetPath() == "/failed")
            results[i] = EC_ERROR;
    }
    return results;
}
CacheLocationCopyRequest MakeCopyBatchTestRequest(size_t key, std::string instance = "test") {
    CacheLocationCopyRequest request;
    request.instance_id = std::move(instance);
    request.block_key = key;
    request.exec_storage_name = "test";
    request.src_uris = {DataStorageUri("file:///source")};
    request.dst_uris = {DataStorageUri("file:///target")};
    request.total_bytes = 1024;
    return request;
}
} // namespace

TEST_F(SchedulePlanExecutorTest, CopyBatchCoalescesAndSplitsBeforeWorkerAcquisition) {
    Stub stub;
    stub.set(ADDR(DataStorageManager, Copy), CopyBatchTestBackend);
    copy_batch_test_short = false;
    copy_batch_test_sizes.clear();
    SchedulePlanExecutor executor(2, meta_manager_, data_storage_manager_, metrics_registry_, 1);
    std::vector<CacheLocationCopyRequest> requests;
    for (size_t i = 0; i < 65; ++i) {
        auto request = MakeCopyBatchTestRequest(i);
        request.total_bytes = 50ULL * 1024 * 1024;
        requests.push_back(std::move(request));
    }
    auto futures = executor.SubmitCopyBatch(requests);
    for (auto &future : futures)
        ASSERT_EQ(EC_OK, future.get().status);
    std::sort(copy_batch_test_sizes.begin(), copy_batch_test_sizes.end());
    EXPECT_EQ((std::vector<size_t>{1, 64}), copy_batch_test_sizes);
}

TEST_F(SchedulePlanExecutorTest, CopyBatchIsolatesInstancesAndHonoursBytes) {
    Stub stub;
    stub.set(ADDR(DataStorageManager, Copy), CopyBatchTestBackend);
    copy_batch_test_short = false;
    copy_batch_test_sizes.clear();
    SchedulePlanExecutor executor(2, meta_manager_, data_storage_manager_, metrics_registry_, 1);
    std::vector<CacheLocationCopyRequest> requests;
    for (size_t i = 0; i < 5; ++i)
        requests.push_back(MakeCopyBatchTestRequest(i, i == 4 ? "another" : "test"));
    auto futures = executor.SubmitCopyBatch(requests, 32, 2048);
    for (auto &future : futures)
        ASSERT_EQ(EC_OK, future.get().status);
    std::sort(copy_batch_test_sizes.begin(), copy_batch_test_sizes.end());
    EXPECT_EQ((std::vector<size_t>{1, 2, 2}), copy_batch_test_sizes);
}

TEST_F(SchedulePlanExecutorTest, CopyBatchDefaultByteLimitFitsTwoTwoGiBLocations) {
    Stub stub;
    stub.set(ADDR(DataStorageManager, Copy), CopyBatchTestBackend);
    copy_batch_test_short = false;
    copy_batch_test_sizes.clear();
    SchedulePlanExecutor executor(2, meta_manager_, data_storage_manager_, metrics_registry_, 1);
    auto first = MakeCopyBatchTestRequest(1);
    auto second = MakeCopyBatchTestRequest(2);
    auto oversized = MakeCopyBatchTestRequest(3);
    first.total_bytes = second.total_bytes = 2ULL * 1024 * 1024 * 1024;
    oversized.total_bytes = 4294967297ULL;
    auto futures = executor.SubmitCopyBatch({first, second, oversized});
    for (auto &future : futures) {
        EXPECT_EQ(EC_OK, future.get().status);
    }
    std::sort(copy_batch_test_sizes.begin(), copy_batch_test_sizes.end());
    EXPECT_EQ((std::vector<size_t>{1, 2}), copy_batch_test_sizes);
}

TEST_F(SchedulePlanExecutorTest, CopyBatchDoesNotCrossInstanceOrStorageBoundaries) {
    Stub stub;
    stub.set(ADDR(DataStorageManager, Copy), CopyBatchTestBackend);
    copy_batch_test_short = false;
    copy_batch_test_sizes.clear();
    SchedulePlanExecutor executor(2, meta_manager_, data_storage_manager_, metrics_registry_, 1);
    auto first = MakeCopyBatchTestRequest(1, "first");
    auto second = MakeCopyBatchTestRequest(2, "second");
    auto third = second;
    third.exec_storage_name = "another-storage";
    auto futures = executor.SubmitCopyBatch({first, second, third});
    for (auto &future : futures)
        EXPECT_EQ(EC_OK, future.get().status);
    EXPECT_EQ((std::vector<size_t>{1, 1, 1}), copy_batch_test_sizes);
}

TEST_F(SchedulePlanExecutorTest, CopyBatchQueuedStopCompletesEveryLocation) {
    SchedulePlanExecutor executor(2, meta_manager_, data_storage_manager_, metrics_registry_, 1);
    std::promise<void> entered, release;
    auto gate = release.get_future().share();
    ASSERT_TRUE(executor.SubmitTask(ScheduleTaskClass::kMigrationContinuation, [&] {
        entered.set_value();
        gate.wait();
    }));
    entered.get_future().wait();
    std::promise<void> notified;
    auto notification = notified.get_future();
    int notifications = 0;
    auto first = MakeCopyBatchTestRequest(1), second = MakeCopyBatchTestRequest(2);
    first.on_ready = [&] { ++notifications; };
    second.on_ready = [&] {
        ++notifications;
        notified.set_value();
    };
    auto futures = executor.SubmitCopyBatch({first, second});
    std::thread stop([&] { executor.Stop(); });
    const auto ready = notification.wait_for(std::chrono::seconds(1));
    release.set_value();
    stop.join();
    EXPECT_EQ(std::future_status::ready, ready);
    EXPECT_EQ(2, notifications);
    for (auto &future : futures)
        EXPECT_NE(EC_OK, future.get().status);
}

TEST_F(SchedulePlanExecutorTest, CopyBatchFailureDoesNotFailSuccessfulNeighbour) {
    Stub stub;
    stub.set(ADDR(DataStorageManager, Copy), CopyBatchTestBackend);
    copy_batch_test_short = false;
    copy_batch_test_sizes.clear();
    SchedulePlanExecutor executor(2, meta_manager_, data_storage_manager_, metrics_registry_, 1);
    size_t good_notifications = 0, bad_notifications = 0;
    auto good = MakeCopyBatchTestRequest(1), bad = MakeCopyBatchTestRequest(2);
    good.on_ready = [&] { ++good_notifications; };
    bad.on_ready = [&] { ++bad_notifications; };
    bad.src_uris = {DataStorageUri("file:///failed")};
    auto futures = executor.SubmitCopyBatch({good, bad});
    EXPECT_EQ(EC_OK, futures[0].get().status);
    auto failed = futures[1].get();
    EXPECT_NE(EC_OK, failed.status);
    EXPECT_EQ("copy_failed:" + std::to_string(EC_ERROR), failed.error_message);
    EXPECT_FALSE(failed.terminal);
    EXPECT_FALSE(failed.safe_to_reuse_dst);
    executor.Stop();
    EXPECT_EQ(1u, good_notifications);
    EXPECT_EQ(1u, bad_notifications);
    EXPECT_EQ((std::vector<size_t>{2}), copy_batch_test_sizes);
}

TEST_F(SchedulePlanExecutorTest, SingleCopyExceptionNotifiesAfterPromiseDrop) {
    Stub stub;
    stub.set(ADDR(DataStorageManager, Copy), CopyBatchTestBackend);
    copy_batch_test_short = false;
    copy_batch_test_sizes.clear();
    std::promise<void> notified;
    auto notification = notified.get_future();
    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);
    auto request = MakeCopyBatchTestRequest(1);
    request.src_uris = {DataStorageUri("file:///throws")};
    request.on_ready = [&] { notified.set_value(); };
    auto result = executor.Submit(request);
    ASSERT_EQ(std::future_status::ready, notification.wait_for(std::chrono::seconds(5)));
    ASSERT_EQ(std::future_status::ready, result.wait_for(std::chrono::seconds(1)));
    EXPECT_THROW(result.get(), std::future_error);
}

TEST_F(SchedulePlanExecutorTest, SingleCopyFailurePreservesBackendError) {
    Stub stub;
    stub.set(ADDR(DataStorageManager, Copy), CopyBatchTestBackend);
    copy_batch_test_short = false;
    copy_batch_test_sizes.clear();
    SchedulePlanExecutor executor(2, meta_manager_, data_storage_manager_, metrics_registry_, 1);
    auto request = MakeCopyBatchTestRequest(1);
    request.src_uris = {DataStorageUri("file:///failed")};
    auto result = executor.Submit(request).get();
    EXPECT_NE(EC_OK, result.status);
    EXPECT_EQ("copy_failed:" + std::to_string(EC_ERROR), result.error_message);
    EXPECT_FALSE(result.terminal);
    EXPECT_FALSE(result.safe_to_reuse_dst);
}

TEST_F(SchedulePlanExecutorTest, CopyBatchShortReplyIsUnknownAndStoppedBatchCompletes) {
    Stub stub;
    stub.set(ADDR(DataStorageManager, Copy), CopyBatchTestBackend);
    copy_batch_test_short = true;
    copy_batch_test_sizes.clear();
    SchedulePlanExecutor executor(2, meta_manager_, data_storage_manager_, metrics_registry_, 1);
    auto futures = executor.SubmitCopyBatch({MakeCopyBatchTestRequest(1), MakeCopyBatchTestRequest(2)});
    for (auto &future : futures) {
        const auto result = future.get();
        EXPECT_NE(EC_OK, result.status);
        EXPECT_FALSE(result.terminal);
        EXPECT_FALSE(result.safe_to_reuse_dst);
    }
    executor.Stop();
    auto stopped = executor.SubmitCopyBatch({MakeCopyBatchTestRequest(3)});
    EXPECT_NE(EC_OK, stopped[0].get().status);
    copy_batch_test_short = false;
}

// ===== CacheLocationCopyRequest（多层存储迁移 copy 任务）=====

TEST_F(SchedulePlanExecutorTest, TestCopyTaskSuccess) {
    std::string root = GetPrivateTestRuntimeDataPath() + "copy_dummy/";
    ASSERT_TRUE(CreateDummyStorage("dummy_01", root));
    SchedulePlanExecutor executor(2, meta_manager_, data_storage_manager_, metrics_registry_);

    // 准备源文件（含内容），目标父目录尚不存在
    std::string src = root + "src_block";
    std::string dst = root + "cold/dst_block";
    {
        std::ofstream ofs(src);
        ofs << "kvcache-bytes";
    }
    ASSERT_TRUE(std::filesystem::exists(src));

    CacheLocationCopyRequest req{
        .instance_id = kTestInstanceName,
        .block_key = 1001,
        .exec_storage_name = "dummy_01",
        .src_uris = {MakeUri(src)},
        .dst_uris = {MakeUri(dst)},
    };
    auto result = executor.Submit(req).get();
    ASSERT_EQ(ErrorCode::EC_OK, result.status) << result.error_message;
    ASSERT_TRUE(std::filesystem::exists(dst));
    ASSERT_EQ(std::filesystem::file_size(src), std::filesystem::file_size(dst));
}

TEST_F(SchedulePlanExecutorTest, TestCopyTaskSourceMissing) {
    std::string root = GetPrivateTestRuntimeDataPath() + "copy_dummy_miss/";
    ASSERT_TRUE(CreateDummyStorage("dummy_02", root));
    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);

    CacheLocationCopyRequest req{
        .instance_id = kTestInstanceName,
        .block_key = 1002,
        .exec_storage_name = "dummy_02",
        .src_uris = {MakeUri(root + "no_such_src")},
        .dst_uris = {MakeUri(root + "dst")},
    };
    auto result = executor.Submit(req).get();
    // 源端缺失 -> 部分失败（新 PlanExecuteResult 仅 status）
    ASSERT_EQ(ErrorCode::EC_PARTIAL_OK, result.status);
    ASSERT_FALSE(std::filesystem::exists(root + "dst"));
}

TEST_F(SchedulePlanExecutorTest, TestCopyTaskSizeMismatch) {
    std::string root = GetPrivateTestRuntimeDataPath() + "copy_dummy_mismatch/";
    ASSERT_TRUE(CreateDummyStorage("dummy_03", root));
    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);

    CacheLocationCopyRequest req{
        .instance_id = kTestInstanceName,
        .block_key = 1003,
        .exec_storage_name = "dummy_03",
        .src_uris = {MakeUri(root + "a"), MakeUri(root + "b")},
        .dst_uris = {MakeUri(root + "a_dst")}, // 数量不匹配
    };
    auto result = executor.Submit(req).get();
    ASSERT_EQ(ErrorCode::EC_BADARGS, result.status);
}

// Copy 后端返回短 vector（违反 postcondition）时，DoCopyTask 应整体判为失败，
// 防止 MigrationManager promote 不完整目标 location。
TEST_F(SchedulePlanExecutorTest, TestCopyTaskShortResultVector) {
    std::string root = GetPrivateTestRuntimeDataPath() + "copy_dummy_short/";
    ASSERT_TRUE(CreateDummyStorage("dummy_short", root));
    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);

    // 注入一个 Copy 返回短 vector 的 mock 后端（覆盖真实 dummy backend）。
    class ShortCopyBackend : public DataStorageBackend {
    public:
        ShortCopyBackend() : DataStorageBackend(nullptr) {
            SetOpen(true);
            SetAvailable(true);
        }
        DataStorageType GetType() override { return DataStorageType::DATA_STORAGE_TYPE_DUMMY; }
        bool Available() override { return true; }
        double GetStorageUsageRatio(const std::string &) const override { return 0.0; }
        const StorageConfig &GetStorageConfig() override { return config_; }
        ErrorCode DoOpen(const StorageConfig &, const std::string &) override { return EC_OK; }
        ErrorCode Close() override { return EC_OK; }
        std::vector<std::pair<ErrorCode, DataStorageUri>>
        Create(const std::vector<std::string> &, size_t, const std::string &, std::function<void()>) override {
            return {};
        }
        std::vector<ErrorCode>
        Delete(const std::vector<DataStorageUri> &, const std::string &, std::function<void()>) override {
            return {};
        }
        std::vector<bool> Exist(const std::vector<DataStorageUri> &u) override {
            return std::vector<bool>(u.size(), true);
        }
        std::vector<ErrorCode> Lock(const std::vector<DataStorageUri> &u) override {
            return std::vector<ErrorCode>(u.size(), EC_OK);
        }
        std::vector<ErrorCode> UnLock(const std::vector<DataStorageUri> &u) override {
            return std::vector<ErrorCode>(u.size(), EC_OK);
        }
        std::vector<ErrorCode> Copy(const std::vector<DataStorageUri> &src,
                                    const std::vector<DataStorageUri> &,
                                    const std::string &) override {
            // 故意只返回 1 个结果（输入可能 2 或更多）——违反 postcondition
            return {ErrorCode::EC_OK};
        }
        StorageConfig config_;
    };
    data_storage_manager_->storage_map_["dummy_short"] = std::make_shared<ShortCopyBackend>();

    std::string src1 = root + "src1", src2 = root + "src2";
    std::string dst1 = root + "dst1", dst2 = root + "dst2";
    CacheLocationCopyRequest req{
        .instance_id = kTestInstanceName,
        .block_key = 1005,
        .exec_storage_name = "dummy_short",
        .src_uris = {MakeUri(src1), MakeUri(src2)},
        .dst_uris = {MakeUri(dst1), MakeUri(dst2)},
    };
    auto result = executor.Submit(req).get();
    // 短 vector → 整体失败，不应是 EC_OK
    ASSERT_NE(ErrorCode::EC_OK, result.status);
    ASSERT_FALSE(result.error_message.empty());
}

TEST_F(SchedulePlanExecutorTest, TestCopyTaskStopped) {
    std::string root = GetPrivateTestRuntimeDataPath() + "copy_dummy_stop/";
    ASSERT_TRUE(CreateDummyStorage("dummy_04", root));
    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);
    executor.Stop();

    CacheLocationCopyRequest req{
        .instance_id = kTestInstanceName,
        .block_key = 1004,
        .exec_storage_name = "dummy_04",
        .src_uris = {MakeUri(root + "x")},
        .dst_uris = {MakeUri(root + "y")},
    };
    auto result = executor.Submit(req).get();
    ASSERT_EQ(ErrorCode::EC_ERROR, result.status);
}

TEST_F(SchedulePlanExecutorTest, TestQueuedCopyTaskCompletesOnStop) {
    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);
    CacheLocationCopyRequest req{
        .instance_id = kTestInstanceName,
        .block_key = 1006,
        .exec_storage_name = "unused_storage",
        .src_uris = {MakeUri("unused_src")},
        .dst_uris = {MakeUri("unused_dst")},
        .delay = std::chrono::hours(1),
    };

    auto future = executor.Submit(req);
    ASSERT_EQ(std::future_status::timeout, future.wait_for(std::chrono::milliseconds(10)));
    executor.Stop();

    ASSERT_EQ(std::future_status::ready, future.wait_for(std::chrono::seconds(1)));
    const auto result = future.get();
    EXPECT_EQ(ErrorCode::EC_ERROR, result.status);
    EXPECT_NE(std::string::npos, result.error_message.find("before copy task execution"));
}

TEST_F(SchedulePlanExecutorTest, TestMigrationBudgetLeavesWorkerForReclaim) {
    SchedulePlanExecutor executor(4, meta_manager_, data_storage_manager_, metrics_registry_, 2);

    std::mutex mutex;
    std::condition_variable cv;
    bool release_migrations = false;
    int running_migrations = 0;
    int completed_migrations = 0;
    int max_running_migrations = 0;

    bool all_migrations_accepted = true;
    for (int i = 0; i < 4; ++i) {
        all_migrations_accepted &= executor.SubmitTask(ScheduleTaskClass::kMigrationPrepare, [&]() {
            std::unique_lock<std::mutex> lock(mutex);
            ++running_migrations;
            max_running_migrations = std::max(max_running_migrations, running_migrations);
            cv.notify_all();
            cv.wait(lock, [&]() { return release_migrations; });
            --running_migrations;
            ++completed_migrations;
            cv.notify_all();
        });
    }

    bool budget_filled = false;
    {
        std::unique_lock<std::mutex> lock(mutex);
        budget_filled = cv.wait_for(lock, std::chrono::seconds(3), [&]() { return running_migrations == 2; });
    }

    std::promise<void> reclaim_ran;
    auto reclaim_future = reclaim_ran.get_future();
    const bool reclaim_accepted = executor.SubmitTask(ScheduleTaskClass::kReclaim, [&]() { reclaim_ran.set_value(); });
    const bool reclaim_completed =
        reclaim_accepted && reclaim_future.wait_for(std::chrono::seconds(3)) == std::future_status::ready;

    {
        std::lock_guard<std::mutex> lock(mutex);
        release_migrations = true;
    }
    cv.notify_all();
    bool all_migrations_completed = false;
    {
        std::unique_lock<std::mutex> lock(mutex);
        all_migrations_completed =
            cv.wait_for(lock, std::chrono::seconds(3), [&]() { return completed_migrations == 4; });
    }

    EXPECT_TRUE(budget_filled);
    EXPECT_TRUE(all_migrations_accepted);
    EXPECT_TRUE(reclaim_accepted);
    EXPECT_TRUE(reclaim_completed);
    EXPECT_TRUE(all_migrations_completed);
    EXPECT_EQ(2, max_running_migrations);
}

TEST_F(SchedulePlanExecutorTest, TestMigrationBudgetClampAppliesAcrossPrepareAndContinuation) {
    auto run_case = [&](unsigned int requested_budget, int expected_running) {
        auto executor = std::make_unique<SchedulePlanExecutor>(
            2, meta_manager_, data_storage_manager_, metrics_registry_, requested_budget);

        std::mutex mutex;
        std::condition_variable cv;
        bool release_migrations = false;
        int running_migrations = 0;
        int completed_migrations = 0;
        int max_running_migrations = 0;
        auto migration_task = [&]() {
            std::unique_lock<std::mutex> lock(mutex);
            ++running_migrations;
            max_running_migrations = std::max(max_running_migrations, running_migrations);
            cv.notify_all();
            cv.wait(lock, [&]() { return release_migrations; });
            --running_migrations;
            ++completed_migrations;
            cv.notify_all();
        };

        const bool prepare_accepted = executor->SubmitTask(ScheduleTaskClass::kMigrationPrepare, migration_task);
        const bool continuation_accepted =
            executor->SubmitTask(ScheduleTaskClass::kMigrationContinuation, migration_task);

        bool expected_concurrency_reached = false;
        {
            std::unique_lock<std::mutex> lock(mutex);
            expected_concurrency_reached =
                cv.wait_for(lock, std::chrono::seconds(3), [&]() { return running_migrations == expected_running; });
        }

        // With a clamped budget of one, the second worker must remain available for reclaim
        // even though one Prepare and one Continuation are both ready.
        bool reclaim_completed = true;
        if (expected_running == 1) {
            std::promise<void> reclaim_ran;
            auto reclaim_future = reclaim_ran.get_future();
            const bool reclaim_accepted =
                executor->SubmitTask(ScheduleTaskClass::kReclaim, [&]() { reclaim_ran.set_value(); });
            reclaim_completed =
                reclaim_accepted && reclaim_future.wait_for(std::chrono::seconds(3)) == std::future_status::ready;
        }

        {
            std::lock_guard<std::mutex> lock(mutex);
            release_migrations = true;
        }
        cv.notify_all();
        bool all_completed = false;
        {
            std::unique_lock<std::mutex> lock(mutex);
            all_completed = cv.wait_for(lock, std::chrono::seconds(3), [&]() { return completed_migrations == 2; });
        }

        EXPECT_TRUE(prepare_accepted);
        EXPECT_TRUE(continuation_accepted);
        EXPECT_TRUE(expected_concurrency_reached);
        EXPECT_TRUE(reclaim_completed);
        EXPECT_TRUE(all_completed);
        EXPECT_EQ(expected_running, max_running_migrations);
    };

    run_case(/*requested_budget*/ 0, /*expected_running*/ 1);
    run_case(/*requested_budget*/ 99, /*expected_running*/ 2);
    run_case(std::numeric_limits<unsigned int>::max(), /*expected_running*/ 2);
}

TEST_F(SchedulePlanExecutorTest, TestMigrationContinuationPrecedesNewPrepare) {
    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_, 1);

    std::mutex mutex;
    std::condition_variable cv;
    bool system_started = false;
    bool release_system = false;
    std::vector<std::string> execution_order;

    ASSERT_TRUE(executor.SubmitTask([&]() {
        std::unique_lock<std::mutex> lock(mutex);
        system_started = true;
        cv.notify_all();
        cv.wait(lock, [&]() { return release_system; });
    }));
    bool started = false;
    {
        std::unique_lock<std::mutex> lock(mutex);
        started = cv.wait_for(lock, std::chrono::seconds(3), [&]() { return system_started; });
    }

    const bool prepare_accepted = executor.SubmitTask(ScheduleTaskClass::kMigrationPrepare, [&]() {
        std::lock_guard<std::mutex> lock(mutex);
        execution_order.emplace_back("prepare");
        cv.notify_all();
    });
    const bool continuation_accepted = executor.SubmitTask(ScheduleTaskClass::kMigrationContinuation, [&]() {
        std::lock_guard<std::mutex> lock(mutex);
        execution_order.emplace_back("continuation");
        cv.notify_all();
    });

    {
        std::lock_guard<std::mutex> lock(mutex);
        release_system = true;
    }
    cv.notify_all();

    bool both_completed = false;
    {
        std::unique_lock<std::mutex> lock(mutex);
        both_completed = cv.wait_for(lock, std::chrono::seconds(3), [&]() { return execution_order.size() == 2; });
    }
    EXPECT_TRUE(started);
    EXPECT_TRUE(prepare_accepted);
    EXPECT_TRUE(continuation_accepted);
    ASSERT_TRUE(both_completed);
    ASSERT_EQ(2u, execution_order.size());
    EXPECT_EQ("continuation", execution_order[0]);
    EXPECT_EQ("prepare", execution_order[1]);
}

TEST_F(SchedulePlanExecutorTest, TestMigrationExceptionReleasesBudget) {
    SchedulePlanExecutor executor(2, meta_manager_, data_storage_manager_, metrics_registry_, 1);

    std::promise<void> second_ran;
    auto second_future = second_ran.get_future();
    ASSERT_TRUE(executor.SubmitTask(ScheduleTaskClass::kMigrationPrepare,
                                    []() { throw std::runtime_error("injected migration task failure"); }));
    ASSERT_TRUE(executor.SubmitTask(ScheduleTaskClass::kMigrationPrepare, [&]() { second_ran.set_value(); }));

    EXPECT_EQ(std::future_status::ready, second_future.wait_for(std::chrono::seconds(3)));
}

TEST_F(SchedulePlanExecutorTest, TestLocationRefreshWinsBeforeConditionalAsyncAdmission) {
    ASSERT_EQ(ErrorCode::EC_OK, CreateMetaIndexer(kTestInstanceName, "local"));
    ASSERT_EQ(ErrorCode::EC_OK, CreateDataStorage());

    auto request_context = std::make_shared<RequestContext>("finish_before_gc_admission_test");
    MetaSearcher meta_searcher(meta_manager_->GetMetaIndexer(kTestInstanceName));
    auto location = SchedulePlanExecutorTestHelper::CreateCacheLocation(
        DataStorageType::DATA_STORAGE_TYPE_NFS,
        1,
        {SchedulePlanExecutorTestHelper::CreateLocationSpec("test_loc",
                                                            "nfs://nfs_01/finish_before_gc_admission?size=1")});
    std::vector<std::string> location_ids;
    ASSERT_EQ(ErrorCode::EC_OK,
              BatchAddLocationForTest(&meta_searcher, request_context.get(), {912}, {location}, location_ids));
    ASSERT_EQ(1, location_ids.size());

    std::vector<CacheLocationMap> location_maps;
    BlockMask empty_mask;
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher.BatchGetLocation(request_context.get(), {912}, empty_mask, location_maps));
    ASSERT_EQ(1, location_maps.size());
    ASSERT_EQ(1, location_maps.front().size());
    const std::string expected_location_value = location_maps.front().at(location_ids.front())->ToJsonString();

    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);
    std::promise<void> blocker_started;
    std::promise<void> release_blocker;
    const auto release_future = release_blocker.get_future().share();
    ASSERT_TRUE(executor.SubmitTask([&blocker_started, release_future]() {
        blocker_started.set_value();
        release_future.wait_for(std::chrono::seconds(2));
    }));
    ASSERT_EQ(std::future_status::ready, blocker_started.get_future().wait_for(std::chrono::seconds(1)));

    CacheLocationDelRequest request{
        .instance_id = kTestInstanceName,
        .block_keys = {912},
        .location_ids = {{location_ids.front()}},
        .expected_location_values = {{expected_location_value}},
    };
    auto submit_result = executor.SubmitAsync(request);
    ASSERT_TRUE(submit_result.accepted);
    ASSERT_TRUE(submit_result.future.valid());

    std::vector<std::vector<ErrorCode>> update_results;
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher.BatchUpdateLocationStatus(request_context.get(),
                                                      {912},
                                                      {{{location_ids.front(), CacheLocationStatus::CLS_SERVING}}},
                                                      update_results));

    release_blocker.set_value();
    const auto result = submit_result.future.get();
    EXPECT_EQ(ErrorCode::EC_OK, result.status) << result.error_message;

    location_maps.clear();
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher.BatchGetLocation(request_context.get(), {912}, empty_mask, location_maps));
    ASSERT_EQ(1, location_maps.size());
    ASSERT_EQ(1, location_maps.front().size());
    EXPECT_EQ(CacheLocationStatus::CLS_SERVING, location_maps.front().at(location_ids.front())->status());
}

TEST_F(SchedulePlanExecutorTest, DelayedDeleteCannotRemoveReplacementWithSameLocationId) {
    ASSERT_EQ(EC_OK, CreateMetaIndexer(kTestInstanceName, "local"));
    auto storage = std::make_shared<RecordingDeleteBackend>("nfs_01", DataStorageType::DATA_STORAGE_TYPE_NFS, false);
    data_storage_manager_->storage_map_["nfs_01"] = storage;
    auto indexer = meta_manager_->GetMetaIndexer(kTestInstanceName);
    MetaSearcher searcher(indexer);
    RequestContext context("replacement_during_delete");
    auto location = SchedulePlanExecutorTestHelper::CreateCacheLocation(
        DataStorageType::DATA_STORAGE_TYPE_NFS, 1, {LocationSpec("test_loc", "nfs://nfs_01/old?size=1")});
    std::vector<std::string> ids;
    ASSERT_EQ(EC_OK, BatchAddLocationForTest(&searcher, &context, {914}, {location}, ids));
    ASSERT_EQ(1u, ids.size());
    std::vector<std::vector<ErrorCode>> statuses;
    ASSERT_EQ(EC_OK, searcher.BatchUpdateLocationStatus(&context, {914}, {{{ids[0], CLS_SERVING}}}, statuses));

    CacheLocationMapVector before;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              indexer->backend_manager_->persistent_backend_->GetLocations(&context, {914}, before));
    const auto expected = before[0].at(ids[0])->ToJsonString();
    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);
    CacheLocationDelRequest request{
        .instance_id = kTestInstanceName,
        .block_keys = {914},
        .location_ids = {{ids[0]}},
        .delay = std::chrono::milliseconds(200),
        .expected_location_values = {{expected}},
    };
    auto submitted = executor.SubmitAsync(request);
    ASSERT_TRUE(submitted.accepted);
    bool deleting = false;
    for (int retry = 0; retry < 100; ++retry) {
        CacheLocationMapVector current;
        const auto ec = indexer->backend_manager_->persistent_backend_->GetLocations(&context, {914}, current);
        if (ec == std::vector<ErrorCode>{EC_OK} && current[0].at(ids[0])->status() == CLS_DELETING) {
            deleting = true;
            auto replacement = std::make_shared<CacheLocation>(*current[0].at(ids[0]));
            replacement->set_create_time(replacement->create_time() + 1);
            replacement->set_location_specs({LocationSpec("test_loc", "nfs://nfs_01/new?size=1")});
            ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
                      indexer->backend_manager_->persistent_backend_->Upsert(
                          &context, {914}, {{{ids[0], replacement}}}, PropertyMapVector(1)));
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    ASSERT_TRUE(deleting);
    EXPECT_EQ(EC_OK, submitted.future.get().status);
    EXPECT_TRUE(storage->delete_batches.empty());
    CacheLocationMapVector after;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              indexer->backend_manager_->persistent_backend_->GetLocations(&context, {914}, after));
    EXPECT_EQ("nfs://nfs_01/new?size=1", after[0].at(ids[0])->SpecUriString(0));
}

TEST_F(SchedulePlanExecutorTest, TestGcAdmissionOnlyFillsRecoverMissingKeysAndNeverDeletesSkippedTargets) {
    for (const std::string scenario : {"recover_missing",
                                       "recover_deleted",
                                       "running_missing",
                                       "recover_target_missing",
                                       "recover_target_changed"}) {
        SCOPED_TRACE(scenario);
        const std::string instance_id = "cached_gc_" + scenario;
        const std::string persistent_path = GetPrivateTestRuntimeDataPath() + instance_id;
        ASSERT_EQ(EC_OK, CreateCachedMetaIndexer(instance_id, persistent_path));
        const std::shared_ptr<MetaIndexer> indexer = meta_manager_->GetMetaIndexer(instance_id);
        WaitForCachedMetaIndexerRunning(indexer);
        auto &manager = *indexer->backend_manager_;

        auto physical_backend =
            std::make_shared<RecordingDeleteBackend>("nfs_01", DataStorageType::DATA_STORAGE_TYPE_NFS, false);
        data_storage_manager_->storage_map_["nfs_01"] = physical_backend;
        RequestContext context("cached_gc_admission_test");
        MetaSearcher searcher(indexer);
        const int64_t key = 913;
        auto location = SchedulePlanExecutorTestHelper::CreateCacheLocation(
            DataStorageType::DATA_STORAGE_TYPE_NFS, 1, {LocationSpec("default", "nfs://nfs_01/cached_gc?size=1")});
        std::vector<std::string> ids;
        ASSERT_EQ(EC_OK, BatchAddLocationForTest(&searcher, &context, {key}, {location}, ids));
        ASSERT_EQ(1u, ids.size());
        std::vector<std::vector<ErrorCode>> status_results;
        ASSERT_EQ(EC_OK,
                  searcher.BatchUpdateLocationStatus(&context, {key}, {{{ids.front(), CLS_SERVING}}}, status_results));
        ASSERT_EQ((std::vector<std::vector<ErrorCode>>{{EC_OK}}), status_results);
        CacheLocationMapVector original;
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), manager.cache_backend_->GetLocations(nullptr, {key}, original));
        const auto expected = original.front().at(ids.front())->ToJsonString();

        if (scenario == "recover_target_missing") {
            // Emulate a pending persistent deletion: the hot key remains,
            // while its target is already absent. Never bring it back.
            ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
                      manager.cache_backend_->DeleteLocationsForMaintenance(nullptr, {key}, {{ids.front()}}));
        } else if (scenario == "recover_target_changed") {
            auto updated = std::make_shared<CacheLocation>(*original.front().at(ids.front()));
            updated->set_status(CLS_WRITING);
            ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
                      manager.cache_backend_->Upsert(nullptr, {key}, {{{ids.front(), updated}}}, PropertyMapVector(1)));
        } else {
            ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), manager.cache_backend_->Delete(nullptr, {key}));
        }
        manager.recover_state_.store(scenario == "running_missing" ? MetaStorageBackendManager::RecoverState::kRunning
                                                                   : MetaStorageBackendManager::RecoverState::kRecover);
        if (scenario == "recover_deleted") {
            manager.deleted_keys_.insert(key);
        }

        SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);
        CacheLocationDelRequest request{
            .instance_id = instance_id,
            .block_keys = {key},
            .location_ids = {{ids.front()}},
            .expected_location_values = {{expected}},
            .authoritative_read = true,
        };
        auto submitted = executor.SubmitAsync(request);
        ASSERT_TRUE(submitted.accepted);
        const auto result = submitted.future.get();
        ASSERT_EQ(EC_OK, result.status) << result.error_message;

        CacheLocationMapVector persisted;
        const auto persisted_ec = manager.persistent_backend_->GetLocations(nullptr, {key}, persisted);
        if (scenario == "recover_missing") {
            ASSERT_EQ(1u, physical_backend->delete_batches.size());
            EXPECT_TRUE(persisted_ec.front() == EC_NOENT || persisted.front().empty());
        } else {
            EXPECT_TRUE(physical_backend->delete_batches.empty());
            ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), persisted_ec);
            EXPECT_EQ(expected, persisted.front().at(ids.front())->ToJsonString());
            CacheLocationMapVector hot;
            const auto hot_ec = manager.cache_backend_->GetLocations(nullptr, {key}, hot);
            if (scenario == "recover_target_changed") {
                ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), hot_ec);
                EXPECT_EQ(CLS_WRITING, hot.front().at(ids.front())->status());
            } else if (scenario == "recover_target_missing") {
                ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), hot_ec);
                EXPECT_TRUE(hot.front().empty());
            } else {
                EXPECT_EQ((std::vector<ErrorCode>{EC_NOENT}), hot_ec);
            }
        }
    }
}

namespace {
class MemoryAsyncCopyBackend : public DataStorageBackend {
public:
    MemoryAsyncCopyBackend() : DataStorageBackend(nullptr) {}
    DataStorageType GetType() override { return DataStorageType::DATA_STORAGE_TYPE_DUMMY; }
    bool Available() override { return true; }
    double GetStorageUsageRatio(const std::string &) const override { return 0; }
    ErrorCode DoOpen(const StorageConfig &, const std::string &) override { return EC_OK; }
    ErrorCode Close() override { return EC_OK; }
    std::vector<std::pair<ErrorCode, DataStorageUri>>
    Create(const std::vector<std::string> &, size_t, const std::string &, std::function<void()>) override {
        return {};
    }
    std::vector<ErrorCode>
    Delete(const std::vector<DataStorageUri> &uris, const std::string &, std::function<void()>) override {
        return std::vector<ErrorCode>(uris.size(), EC_ERROR);
    }
    std::vector<bool> Exist(const std::vector<DataStorageUri> &uris) override {
        return std::vector<bool>(uris.size(), true);
    }
    std::vector<ErrorCode> Lock(const std::vector<DataStorageUri> &uris) override {
        return std::vector<ErrorCode>(uris.size(), EC_OK);
    }
    std::vector<ErrorCode> UnLock(const std::vector<DataStorageUri> &uris) override {
        return std::vector<ErrorCode>(uris.size(), EC_OK);
    }
    bool SupportsAsyncCopy() const override { return true; }
    AsyncCopySubmitResult CopyAsync(const std::vector<DataStorageUri> &,
                                    const std::vector<DataStorageUri> &,
                                    const std::string &operation_id,
                                    const std::string &,
                                    const AsyncCopyOptions &,
                                    AsyncCopyCompletion completion) override {
        completion_ = std::move(completion);
        AsyncCopySubmitResult accepted;
        accepted.status = EC_OK;
        accepted.accepted = true;
        accepted.operation_id = operation_id;
        return accepted;
    }
    AsyncCopyCompletion completion_;
};
} // namespace

TEST_F(SchedulePlanExecutorTest, TestMemoryAsyncCopyHandoffDoesNotWaitOrRequireAcceptanceChannel) {
    auto backend = std::make_shared<MemoryAsyncCopyBackend>();
    data_storage_manager_->storage_map_["memory_async"] = backend;
    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);
    CacheLocationCopyRequest request{
        .instance_id = kTestInstanceName,
        .block_key = 1,
        .exec_storage_name = "memory_async",
        .src_uris = {DataStorageUri("dummy://memory_async/src?size=128")},
        .dst_uris = {DataStorageUri("dummy://memory_async/dst?size=128")},
    };
    int notifications = 0;
    request.on_ready = [&] { ++notifications; };
    auto submitted = executor.SubmitAsyncCopy(request, "memory-op", AsyncCopyOptions{});
    ASSERT_TRUE(submitted.submit_result.accepted);
    ASSERT_TRUE(submitted.future.valid());
    EXPECT_EQ(0, notifications);
    std::promise<void> worker_ran;
    ASSERT_TRUE(executor.SubmitTask([&worker_ran] { worker_ran.set_value(); }));
    EXPECT_EQ(std::future_status::ready, worker_ran.get_future().wait_for(std::chrono::seconds(1)));

    AsyncCopyBatchResult result;
    result.status = EC_OK;
    result.items.resize(1);
    result.items[0].outcome = AsyncCopyOutcome::kSuccess;
    result.items[0].terminal = true;
    result.items[0].safe_to_reuse_dst = true;
    ASSERT_TRUE(backend->completion_);
    auto completion = std::move(backend->completion_);
    completion(result);
    completion(result); // Executor's promise still resolves once.
    EXPECT_EQ(1, notifications);
    ASSERT_EQ(std::future_status::ready, submitted.future.wait_for(std::chrono::seconds(1)));
    EXPECT_EQ(EC_OK, submitted.future.get().status);
}

TEST_F(SchedulePlanExecutorTest, TestMemoryAsyncCopyDropAndRejectionSignalReadiness) {
    int notifications = 0;
    auto backend = std::make_shared<MemoryAsyncCopyBackend>();
    data_storage_manager_->storage_map_["memory_async"] = backend;
    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);
    auto request = MakeCopyBatchTestRequest(1);
    request.exec_storage_name = "memory_async";
    request.on_ready = [&] { ++notifications; };
    auto submitted = executor.SubmitAsyncCopy(request, "drop", AsyncCopyOptions{});
    ASSERT_TRUE(submitted.submit_result.accepted);
    EXPECT_EQ(0, notifications);
    backend->completion_ = {};
    EXPECT_EQ(1, notifications);
    ASSERT_EQ(std::future_status::ready, submitted.future.wait_for(std::chrono::seconds(1)));
    EXPECT_THROW(submitted.future.get(), std::future_error);

    auto rejected = executor.SubmitAsyncCopy(request, "", AsyncCopyOptions{});
    EXPECT_FALSE(rejected.submit_result.accepted);
    EXPECT_EQ(2, notifications);
    EXPECT_EQ(EC_BADARGS, rejected.future.get().status);
}

TEST_F(SchedulePlanExecutorTest, TestMemoryAsyncCopyShortOrUnknownCompletionCannotSucceed) {
    auto backend = std::make_shared<MemoryAsyncCopyBackend>();
    data_storage_manager_->storage_map_["memory_async"] = backend;
    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);
    CacheLocationCopyRequest request{
        .instance_id = kTestInstanceName,
        .block_key = 2,
        .exec_storage_name = "memory_async",
        .src_uris = {DataStorageUri("dummy://memory_async/src?size=128")},
        .dst_uris = {DataStorageUri("dummy://memory_async/dst?size=128")},
    };
    for (bool short_response : {true, false}) {
        auto submitted = executor.SubmitAsyncCopy(request, "unknown-op", AsyncCopyOptions{});
        ASSERT_TRUE(submitted.submit_result.accepted);
        AsyncCopyBatchResult unknown;
        unknown.status = EC_OK;
        if (!short_response) {
            unknown.items.resize(1); // Missing terminal/safe remains unknown.
        }
        auto completion = std::move(backend->completion_);
        ASSERT_TRUE(completion);
        completion(std::move(unknown));
        ASSERT_EQ(std::future_status::ready, submitted.future.wait_for(std::chrono::seconds(1)));
        auto result = submitted.future.get();
        EXPECT_NE(EC_OK, result.status);
        EXPECT_FALSE(result.terminal);
        EXPECT_FALSE(result.safe_to_reuse_dst);
    }
}

TEST_F(SchedulePlanExecutorTest, TestMemoryAsyncCopyAggregateFailureOverridesSuccessfulItems) {
    auto backend = std::make_shared<MemoryAsyncCopyBackend>();
    data_storage_manager_->storage_map_["memory_async"] = backend;
    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);
    CacheLocationCopyRequest request{
        .instance_id = kTestInstanceName,
        .block_key = 3,
        .exec_storage_name = "memory_async",
        .src_uris = {DataStorageUri("dummy://memory_async/src?size=128")},
        .dst_uris = {DataStorageUri("dummy://memory_async/dst?size=128")},
    };
    for (const auto status : {EC_ERROR, EC_TIMEOUT, EC_PARTIAL_OK, EC_UNKNOWN}) {
        SCOPED_TRACE(static_cast<int>(status));
        auto submitted = executor.SubmitAsyncCopy(request, "aggregate-failure", AsyncCopyOptions{});
        ASSERT_TRUE(submitted.submit_result.accepted);
        AsyncCopyBatchResult completion_result;
        completion_result.status = status;
        completion_result.items.resize(1);
        auto &item = completion_result.items.front();
        item.outcome = AsyncCopyOutcome::kSuccess;
        item.terminal = true;
        item.safe_to_reuse_dst = true;
        ASSERT_TRUE(completion_result.AllSucceeded());
        auto completion = std::move(backend->completion_);
        ASSERT_TRUE(completion);
        completion(std::move(completion_result));
        ASSERT_EQ(std::future_status::ready, submitted.future.wait_for(std::chrono::seconds(1)));
        EXPECT_EQ(status, submitted.future.get().status);
    }
}

TEST_F(SchedulePlanExecutorTest, TestSubmitAsyncSetsReadySignalOnCompletionAndCancellation) {
    ASSERT_EQ(EC_OK, CreateMetaIndexer(kTestInstanceName, "local"));
    SchedulePlanExecutor executor(1, meta_manager_, data_storage_manager_, metrics_registry_);

    // 1. Normal completion transitions ready from false to true deterministically.
    std::promise<void> first_blocker_started;
    std::promise<void> release_first_blocker;
    auto release_first_future = release_first_blocker.get_future().share();
    ASSERT_TRUE(executor.SubmitTask([&first_blocker_started, release_first_future]() {
        first_blocker_started.set_value();
        release_first_future.wait();
    }));
    ASSERT_EQ(std::future_status::ready, first_blocker_started.get_future().wait_for(std::chrono::seconds(1)));

    CacheLocationDelRequest request{
        .instance_id = kTestInstanceName,
        .block_keys = {10001},
        .location_ids = {{"nonexistent_loc"}},
    };
    auto submitted = executor.SubmitAsync(request);
    ASSERT_TRUE(submitted.accepted);
    ASSERT_TRUE(submitted.future.valid());
    ASSERT_NE(nullptr, submitted.ready);
    EXPECT_FALSE(submitted.ready->load(std::memory_order_acquire));
    EXPECT_EQ(std::future_status::timeout, PollAsyncDeleteStatus(submitted.future, submitted.ready));

    release_first_blocker.set_value();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (PollAsyncDeleteStatus(submitted.future, submitted.ready) != std::future_status::ready &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_TRUE(submitted.ready->load(std::memory_order_acquire));
    ASSERT_EQ(std::future_status::ready, PollAsyncDeleteStatus(submitted.future, submitted.ready));
    const auto result = submitted.future.get();
    EXPECT_EQ(EC_OK, result.status) << result.error_message;

    // 2. Stopping the executor cancels a queued task and still signals ready.
    std::promise<void> second_blocker_started;
    std::promise<void> release_second_blocker;
    auto release_second_future = release_second_blocker.get_future().share();
    ASSERT_TRUE(executor.SubmitTask([&second_blocker_started, release_second_future]() {
        second_blocker_started.set_value();
        release_second_future.wait();
    }));
    ASSERT_EQ(std::future_status::ready, second_blocker_started.get_future().wait_for(std::chrono::seconds(1)));

    CacheMetaDelRequest queued_meta_request{
        .instance_id = kTestInstanceName,
        .block_keys = {10002},
    };
    auto cancelled = executor.SubmitAsync(queued_meta_request);
    ASSERT_TRUE(cancelled.accepted);
    ASSERT_TRUE(cancelled.future.valid());
    ASSERT_NE(nullptr, cancelled.ready);
    EXPECT_FALSE(cancelled.ready->load(std::memory_order_acquire));
    EXPECT_EQ(std::future_status::timeout, PollAsyncDeleteStatus(cancelled.future, cancelled.ready));

    std::thread stop_thread([&executor]() { executor.Stop(); });
    const auto cancel_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (PollAsyncDeleteStatus(cancelled.future, cancelled.ready) != std::future_status::ready &&
           std::chrono::steady_clock::now() < cancel_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    release_second_blocker.set_value();
    stop_thread.join();

    ASSERT_TRUE(cancelled.ready->load(std::memory_order_acquire));
    ASSERT_EQ(std::future_status::ready, PollAsyncDeleteStatus(cancelled.future, cancelled.ready));
    EXPECT_EQ(EC_ERROR, cancelled.future.get().status);
}

TEST_F(SchedulePlanExecutorTest, TestPollAsyncDeleteStatusNullReadyFallback) {
    // Pending -> ready transition when ready pointer is null.
    std::promise<PlanExecuteResult> promise;
    auto future = promise.get_future();
    EXPECT_EQ(std::future_status::timeout, PollAsyncDeleteStatus(future, nullptr));
    promise.set_value(PlanExecuteResult{EC_OK, "ok"});
    EXPECT_EQ(std::future_status::ready, PollAsyncDeleteStatus(future, nullptr));
    EXPECT_EQ(EC_OK, future.get().status);

    // Deferred future still reports deferred when ready pointer is null.
    auto deferred = std::async(std::launch::deferred, []() { return PlanExecuteResult{EC_OK, "deferred"}; });
    EXPECT_EQ(std::future_status::deferred, PollAsyncDeleteStatus(deferred, nullptr));
}

TEST_F(SchedulePlanExecutorTest, TestDeleteAdmissionAndRecordBytesSkipSpecMaterialization) {
    struct FastOnlyStorage final : LocationSpecStorage {
        explicit FastOnlyStorage(std::string_view host) : host(host) {}
        std::string_view host;
        size_t SpecCount() const noexcept override { return 2; }
        uint32_t SpecNameId(size_t) const noexcept override { return 0; }
        void AppendSpecUri(size_t, std::string &) const override { ADD_FAILURE() << "unexpected URI materialization"; }
        size_t EstimateMemUsage() const noexcept override { return sizeof(*this); }
        bool TryGetSpecHostName(size_t, std::string_view &out_host) const noexcept override {
            out_host = host;
            return true;
        }
        bool TryGetSpecUriSize(size_t index, size_t &out_size) const noexcept override {
            out_size = index == 0 ? 40u : 48u;
            return true;
        }
    };
    struct AdaptiveStubBackend final : public RecordingDeleteBackend {
        AdaptiveStubBackend() : RecordingDeleteBackend("pace_s", DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL) {}
        bool SupportsAdaptiveReclaim() const override { return true; }
    };

    data_storage_manager_->storage_map_["nfs_s"] =
        std::make_shared<RecordingDeleteBackend>("nfs_s", DataStorageType::DATA_STORAGE_TYPE_NFS);
    data_storage_manager_->storage_map_["pace_s"] = std::make_shared<AdaptiveStubBackend>();

    CacheLocation nfs_loc;
    nfs_loc.set_id("loc_nfs");
    nfs_loc.set_type(DataStorageType::DATA_STORAGE_TYPE_NFS);
    nfs_loc.set_spec_storage(std::make_shared<FastOnlyStorage>("nfs_s"));
    nfs_loc.set_validated_total_size(256);

    DeleteLimits limits;
    const std::shared_ptr<DeleteAdmission> admission =
        std::make_shared<DeleteAdmission>(limits, data_storage_manager_, metrics_registry_);
    DeleteDemand demand;
    const DeleteTargetCost nfs_cost =
        admission->Describe(nfs_loc, kTestInstanceName.size(), DeleteSource::Reclaimer, "g", demand);
    EXPECT_EQ(256u, nfs_cost.size.bytes);
    EXPECT_EQ(0u, nfs_cost.retry_bytes);

    CacheLocation pace_loc;
    pace_loc.set_id("loc_pace");
    pace_loc.set_type(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL);
    pace_loc.set_spec_storage(std::make_shared<FastOnlyStorage>("pace_s"));
    pace_loc.set_validated_total_size(512);
    const uint64_t expected_record_bytes = FreeBusyTask::IdBytes(pace_loc.id(), kTestInstanceName.size(), 40u) +
                                           (sizeof(std::string) + 32 + 2 * 40u) + (sizeof(std::string) + 32 + 2 * 48u);
    EXPECT_EQ(expected_record_bytes, FreeBusyTask::RecordBytes(pace_loc, kTestInstanceName.size()));
    const DeleteTargetCost pace_cost =
        admission->Describe(pace_loc, kTestInstanceName.size(), DeleteSource::Reclaimer, "g", demand);
    EXPECT_EQ(512u, pace_cost.size.bytes);
    EXPECT_EQ("pace_s", pace_cost.storage);
    EXPECT_EQ(expected_record_bytes, pace_cost.retry_bytes);
    demand.Add(pace_cost);
    const auto reservation = admission->TryReserve(DeleteSource::Reclaimer, demand);
    ASSERT_TRUE(reservation);
    EXPECT_TRUE(reservation->UsesAdaptiveBackend(pace_loc));
    EXPECT_FALSE(reservation->UsesAdaptiveBackend(nfs_loc));
}
