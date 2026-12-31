#include <atomic>
#include <chrono>
#include <condition_variable>
#include <future>
#include <gtest/gtest.h>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <unistd.h>

#include "src/master/common/unittest.h"
#include "src/master/data_storage/backend_factory.h"
#include "src/master/data_storage/common_define.h"
#include "src/master/data_storage/data_storage_manager.h"
#include "src/master/data_storage/dummy_backend.h"
#ifdef ENABLE_MOONCAKE
#include "src/master/data_storage/mooncake_backend.h"
#endif
#include "src/master/data_storage/test/storage_recovery.h"
#include "src/master/metrics/metrics_registry.h"
#include "stub.h"

using namespace kv_cache_manager;

namespace {

class RecordingCreateBackend : public DummyBackend {
public:
    using DummyBackend::DummyBackend;

    DataStorageCreateResult Create(const std::vector<std::string> &keys,
                                   size_t size_per_key,
                                   const std::string &trace_id,
                                   std::function<void()> cb) override {
        requests.push_back({keys, size_per_key});
        trace_ids.push_back(trace_id);
        DataStorageCreateResult result;
        if (requests.size() <= scripted_results.size()) {
            result = scripted_results[requests.size() - 1];
        } else {
            for (const auto &key : keys) {
                result.emplace_back(EC_OK,
                                    DataStorageUri("file://backend/" + key + "?size=" + std::to_string(size_per_key)));
            }
        }
        if (cb) {
            cb();
        }
        return result;
    }

    std::vector<DataStorageCreateRequest> requests;
    std::vector<std::string> trace_ids;
    std::vector<DataStorageCreateResult> scripted_results;
};

class RecordingSessionBackend : public RecordingCreateBackend {
public:
    using RecordingCreateBackend::RecordingCreateBackend;

    DataStorageCreateResult CreateWithSession(const std::vector<std::string> &keys,
                                              size_t size_per_key,
                                              const std::string &trace_id,
                                              std::function<void()> cb,
                                              const std::string &session_id) override {
        sessions.push_back(session_id);
        return Create(keys, size_per_key, trace_id, std::move(cb));
    }

    std::vector<std::string> sessions;
};

class CapacityBackend : public DummyBackend {
public:
    using DummyBackend::DummyBackend;
    StorageCapacitySnapshot GetStorageCapacity() const override { return snapshot; }
    StorageCapacitySnapshot snapshot;
};

class RecordingBatchBackend : public RecordingCreateBackend {
public:
    using RecordingCreateBackend::RecordingCreateBackend;

    bool Writable() override { return writable && Available(); }

    DataStorageBatchCreateResult CreateBatch(const std::vector<DataStorageCreateRequest> &requests,
                                             const std::string &trace_id,
                                             std::function<void()> cb) override {
        ++batch_call_count;
        batch_requests = requests;
        batch_trace_id = trace_id;
        if (cb) {
            cb();
        }
        return batch_result;
    }

    size_t batch_call_count = 0;
    bool writable = true;
    std::vector<DataStorageCreateRequest> batch_requests;
    std::string batch_trace_id;
    DataStorageBatchCreateResult batch_result;
};

class BlockingBatchBackend : public RecordingCreateBackend {
public:
    using RecordingCreateBackend::RecordingCreateBackend;

    DataStorageBatchCreateResult CreateBatch(const std::vector<DataStorageCreateRequest> &requests,
                                             const std::string &trace_id,
                                             std::function<void()> cb) override {
        auto worker = std::async(std::launch::async, [this, release = release_worker.get_future()]() {
            worker_started.set_value();
            return release.wait_for(std::chrono::seconds(5));
        });
        worker_released = worker.get() == std::future_status::ready;
        return DataStorageBackend::CreateBatch(requests, trace_id, std::move(cb));
    }

    std::promise<void> worker_started;
    std::promise<void> release_worker;
    bool worker_released = false;
};

struct AsyncCopyLifetimeState {
    AsyncCopyCompletion completion;
    int close_count = 0;
    int destroy_count = 0;
    int copy_count = 0;
};

class LifetimeAsyncBackend : public DummyBackend {
public:
    LifetimeAsyncBackend(const std::shared_ptr<MetricsRegistry> &metrics, std::shared_ptr<AsyncCopyLifetimeState> state)
        : DummyBackend(metrics), state_(std::move(state)) {}
    ~LifetimeAsyncBackend() override { ++state_->destroy_count; }
    bool Available() override { return true; }
    bool SupportsAsyncCopy() const override { return true; }
    ErrorCode Close() override {
        ++state_->close_count;
        return EC_OK;
    }
    AsyncCopySubmitResult CopyAsync(const std::vector<DataStorageUri> &,
                                    const std::vector<DataStorageUri> &,
                                    const std::string &operation_id,
                                    const std::string &,
                                    const AsyncCopyOptions &,
                                    AsyncCopyCompletion completion) override {
        ++state_->copy_count;
        state_->completion = std::move(completion);
        AsyncCopySubmitResult result;
        result.status = EC_OK;
        result.accepted = true;
        result.operation_id = operation_id;
        return result;
    }

private:
    std::shared_ptr<AsyncCopyLifetimeState> state_;
};
} // namespace

class DataStorageManagerTest : public TESTBASE {
public:
    void SetUp() override { metrics_registry_ = std::make_shared<MetricsRegistry>(); }
    void TearDown() override {}
    std::shared_ptr<MetricsRegistry> metrics_registry_;
};

namespace {
struct OpenGate {
    bool Block() {
        {
            std::lock_guard lock(mutex);
            ++waiting;
        }
        entered.notify_one();
        return released.wait_for(std::chrono::seconds(8)) == std::future_status::ready;
    }

    // RestoreStorages can return before all of the Open workers have started.
    bool WaitForBlocked(int count) {
        std::unique_lock lock(mutex);
        return entered.wait_for(lock, std::chrono::seconds(2), [&] { return waiting == count; });
    }

    std::mutex mutex;
    std::condition_variable entered;
    std::promise<void> resume;
    std::promise<void> retry_exited;
    std::shared_future<void> released = resume.get_future();
    std::atomic<int> waiting{0};
    std::atomic<int> closed{0};
};
std::shared_ptr<OpenGate> gate;

class DelayedBackend : public DummyBackend {
public:
    using DummyBackend::DummyBackend;
    ErrorCode DoOpen(const StorageConfig &config, const std::string &trace) override {
        const auto &name = config.global_unique_name();
        if (name == "retry" && trace == "registry_restore") {
            return EC_IO_ERROR;
        }
        if (name != "healthy" && name != "retry" && trace == "registry_restore") {
            blocked = gate;
            if (!blocked->Block()) {
                return EC_TIMEOUT;
            }
        }
        return DummyBackend::DoOpen(config, trace);
    }
    ErrorCode Close() override {
        if (blocked) {
            ++blocked->closed;
        }
        return DummyBackend::Close();
    }
    std::shared_ptr<OpenGate> blocked;
};

std::shared_ptr<DataStorageBackend> NewDelayedBackend(const DataStorageType &,
                                                      std::shared_ptr<MetricsRegistry> metrics) {
    return std::make_shared<DelayedBackend>(metrics);
}
} // namespace

TEST_F(DataStorageManagerTest, RetryLoopExitsAfterRecoveryAndRestartsNextTerm) {
    using namespace std::chrono_literals;
    Stub stub;
    stub.set(CreateStorageBackendExtension, +[](const DataStorageType &type, std::shared_ptr<MetricsRegistry> metrics) {
        // The first attempt is created on the caller, the second on the retry loop.
        if (++gate->waiting == 2) {
            gate->retry_exited.set_value_at_thread_exit();
        }
        return NewDelayedBackend(type, std::move(metrics));
    });
    DataStorageManager manager(metrics_registry_);
    auto spec = std::make_shared<DummyStorageSpec>();
    spec->set_root_path("memory://");
    StorageConfig config(DataStorageType::DATA_STORAGE_TYPE_UNKNOWN, "retry", spec);
    for (int term = 0; term < 2; ++term) {
        gate = std::make_shared<OpenGate>();
        manager.RestoreStorages({config});
        ASSERT_TRUE(manager.retry_loop_);
        ASSERT_TRUE(WaitForStorageOpens(manager, {"retry"}));
        {
            std::unique_lock lock(manager.rw_lock_);
            manager.pending_.at("retry").retry_at = {};
        }
        ASSERT_EQ(std::future_status::ready, gate->retry_exited.get_future().wait_for(2s));
        EXPECT_TRUE(manager.GetDataStorageBackend("retry"));
        EXPECT_EQ(2, gate->waiting);
        EXPECT_EQ(EC_OK, manager.DoCleanup());
        EXPECT_FALSE(manager.retry_loop_);
    }
    gate.reset();
}

TEST_F(DataStorageManagerTest, BlockedOpenCannotHoldPromotionOrPublishAfterMutation) {
    using namespace std::chrono_literals;
    using Clock = std::chrono::steady_clock;
    Stub stub;
    stub.set(CreateStorageBackendExtension, NewDelayedBackend);
    gate = std::make_shared<OpenGate>();
    DataStorageManager manager(metrics_registry_);
    auto config = [](const std::string &name) {
        auto spec = std::make_shared<DummyStorageSpec>();
        spec->set_root_path("memory://");
        return StorageConfig(DataStorageType::DATA_STORAGE_TYPE_UNKNOWN, name, spec);
    };
    const auto begin = Clock::now();
    manager.RestoreStorages(
        {config("delete"), config("update"), config("disable"), config("healthy"), config("retry")});
    EXPECT_LT(Clock::now() - begin, 2s);
    ASSERT_TRUE(WaitForStorageOpens(manager, {"healthy", "retry"}));
    EXPECT_TRUE(manager.GetDataStorageBackend("healthy"));
    ASSERT_TRUE(gate->WaitForBlocked(3)) << gate->waiting;
    EXPECT_EQ(EC_OK, manager.DisableStorage("disable"));
    EXPECT_EQ(EC_OK, manager.UnRegisterStorage("delete"));
    RequestContext ctx("replace");
    DataStorageManager::PreparedStorage candidate;
    ASSERT_EQ(EC_OK, manager.PrepareStorage(&ctx, config("update"), candidate));
    auto replacement = candidate.backend;
    manager.InstallStorage(std::move(candidate));
    {
        std::unique_lock lock(manager.rw_lock_);
        manager.pending_.at("retry").retry_at = {};
    }
    auto wait = [](auto predicate) {
        const auto until = Clock::now() + 2s;
        while (!predicate() && Clock::now() < until) {
            std::this_thread::sleep_for(10ms);
        }
        return bool(predicate());
    };
    EXPECT_TRUE(wait([&] { return manager.GetDataStorageBackend("retry"); }));
    gate->resume.set_value();
    ASSERT_TRUE(wait([&] { return manager.GetDataStorageBackend("disable"); }));
    EXPECT_TRUE(wait([] { return gate->closed == 2; }));
    EXPECT_FALSE(manager.GetDataStorageBackend("disable")->Writable());
    EXPECT_FALSE(manager.GetDataStorageBackend("delete"));
    EXPECT_EQ(replacement, manager.GetDataStorageBackend("update"));
    EXPECT_EQ(EC_OK, manager.DoCleanup());

    gate = std::make_shared<OpenGate>();
    manager.RestoreStorages({config("old")});
    ASSERT_TRUE(gate->WaitForBlocked(1)) << gate->waiting;
    const auto demote = Clock::now();
    EXPECT_EQ(EC_OK, manager.DoCleanup());
    EXPECT_LT(Clock::now() - demote, 1s);
    ASSERT_EQ(EC_OK, manager.RegisterStorage(&ctx, "old", config("old")));
    const auto current = manager.GetDataStorageBackend("old");
    gate->resume.set_value();
    EXPECT_TRUE(wait([] { return gate->closed == 1; }));
    EXPECT_EQ(current, manager.GetDataStorageBackend("old"));
    EXPECT_EQ(EC_OK, manager.DoCleanup());
    gate.reset();
}

TEST_F(DataStorageManagerTest, SaturationIsBoundedAcrossElectionsAndQueuedStaleOpensNeverRun) {
    using namespace std::chrono_literals;
    using Clock = std::chrono::steady_clock;
    constexpr int kWorkerCount = 16;
    Stub stub;
    stub.set(CreateStorageBackendExtension, NewDelayedBackend);
    gate = std::make_shared<OpenGate>();
    auto config = [](const std::string &name) {
        auto spec = std::make_shared<DummyStorageSpec>();
        spec->set_root_path("memory://");
        return StorageConfig(DataStorageType::DATA_STORAGE_TYPE_UNKNOWN, name, spec);
    };
    DataStorageManager manager(metrics_registry_);
    std::vector<StorageConfig> configs;
    for (int i = 0; i < kWorkerCount; ++i) {
        configs.push_back(config("old-" + std::to_string(i)));
    }
    manager.RestoreStorages(configs);
    ASSERT_TRUE(gate->WaitForBlocked(kWorkerCount)) << gate->waiting;
    auto begin = Clock::now();
    ASSERT_EQ(EC_OK, manager.DoCleanup());
    // All workers are still in the SDK. The next term fills the bounded queue.
    manager.RestoreStorages(configs);
    RequestContext ctx("admin");
    DataStorageManager::PreparedStorage rejected;
    EXPECT_EQ(EC_ERROR, manager.PrepareStorage(&ctx, config("overflow"), rejected));
    EXPECT_EQ(EC_OK, manager.DoCleanup());
    manager.RestoreStorages({config("healthy")});
    ASSERT_TRUE(manager.GetStorageConfig("healthy"));
    EXPECT_FALSE(manager.GetDataStorageBackend("healthy"));
    EXPECT_LT(Clock::now() - begin, 2s);
    gate->resume.set_value();
    const auto deadline = Clock::now() + 3s;
    while (gate->closed < kWorkerCount && Clock::now() < deadline) {
        std::this_thread::sleep_for(5ms);
    }
    {
        std::unique_lock lock(manager.rw_lock_);
        manager.pending_.at("healthy").retry_at = {};
    }
    while (!manager.GetDataStorageBackend("healthy") && Clock::now() < deadline) {
        std::this_thread::sleep_for(10ms);
    }
    EXPECT_TRUE(manager.GetDataStorageBackend("healthy"));
    EXPECT_EQ(EC_OK, manager.DoCleanup());
    manager.open_pool_.Stop();
    EXPECT_EQ(kWorkerCount, gate->waiting);
    EXPECT_EQ(kWorkerCount, gate->closed);
    gate.reset();
}

TEST_F(DataStorageManagerTest, DemotionReturnsButDestructionJoinsRunningOpens) {
    using namespace std::chrono_literals;
    Stub stub;
    stub.set(CreateStorageBackendExtension, NewDelayedBackend);
    gate = std::make_shared<OpenGate>();
    auto manager = std::make_unique<DataStorageManager>(metrics_registry_);
    auto spec = std::make_shared<DummyStorageSpec>();
    spec->set_root_path("memory://");
    manager->RestoreStorages({StorageConfig(DataStorageType::DATA_STORAGE_TYPE_UNKNOWN, "old", spec)});
    ASSERT_TRUE(gate->WaitForBlocked(1)) << gate->waiting;
    ASSERT_EQ(EC_OK, manager->DoCleanup());
    std::promise<void> destroying;
    auto exit = std::async(std::launch::async, [&] {
        destroying.set_value();
        manager.reset();
    });
    destroying.get_future().wait();
    EXPECT_EQ(std::future_status::timeout, exit.wait_for(50ms));
    gate->resume.set_value();
    EXPECT_EQ(std::future_status::ready, exit.wait_for(2s));
    exit.get();
    EXPECT_EQ(1, gate->closed);
    gate.reset();
}

TEST_F(DataStorageManagerTest, CapacitySnapshotsReadBackendCacheAndResetOnRemoval) {
    DataStorageManager manager(metrics_registry_);
    auto backend = std::make_shared<CapacityBackend>(metrics_registry_);
    manager.storage_map_["pool"] = backend;
    EXPECT_EQ(-1, manager.GetCapacitySnapshots({"pool"}).at("pool").capacity);
    backend->snapshot = {100, 1000, EC_OK};
    auto snapshot = manager.GetCapacitySnapshots({"pool"}).at("pool");
    EXPECT_EQ(100, snapshot.capacity);
    EXPECT_EQ(1000, snapshot.last_success_time_s);
    EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_DUMMY, snapshot.type);
    backend->snapshot.refresh_code = EC_ERROR;
    const auto failed = manager.GetCapacitySnapshots({"pool"}).at("pool");
    EXPECT_EQ(100, failed.capacity);
    EXPECT_EQ(EC_ERROR, failed.refresh_code);
    backend->snapshot = {0, 1001, EC_OK};
    EXPECT_EQ(0, manager.GetCapacitySnapshots({"pool"}).at("pool").capacity);
    EXPECT_EQ(EC_OK, manager.UnRegisterStorage("pool"));
    EXPECT_TRUE(manager.GetCapacitySnapshots({"pool"}).empty());
    manager.storage_map_["pool"] = std::make_shared<CapacityBackend>(metrics_registry_);
    EXPECT_EQ(-1, manager.GetCapacitySnapshots({"pool"}).at("pool").capacity);
    EXPECT_EQ(EC_OK, manager.DoCleanup());
    EXPECT_TRUE(manager.GetCapacitySnapshots({"pool"}).empty());
}

TEST_F(DataStorageManagerTest, CapacitySnapshotsDistinguishUnsupportedAndInvalidObservations) {
    DataStorageManager manager(metrics_registry_);
    manager.storage_map_["unsupported"] = std::make_shared<DummyBackend>(metrics_registry_);
    auto backend = std::make_shared<CapacityBackend>(metrics_registry_);
    backend->snapshot.refresh_code = EC_OK; // Invalid success with an unknown capacity.
    manager.storage_map_["invalid"] = backend;
    const auto snapshots = manager.GetCapacitySnapshots({"unsupported", "invalid"});
    EXPECT_EQ(EC_UNIMPLEMENTED, snapshots.at("unsupported").refresh_code);
    EXPECT_EQ(-1, snapshots.at("unsupported").capacity);
    EXPECT_EQ(EC_ERROR, snapshots.at("invalid").refresh_code);
    EXPECT_EQ(-1, snapshots.at("invalid").capacity);
}

TEST_F(DataStorageManagerTest, TestSimple) {
    DataStorageManager data_storage_manager(metrics_registry_);
    std::shared_ptr<NfsStorageSpec> spec(new NfsStorageSpec);
    spec->set_key_count_per_file(1);
    spec->set_root_path("/data/");
    StorageConfig storage_config(DataStorageType::DATA_STORAGE_TYPE_NFS, "storage1", spec);
    RequestContext request_context("test");
    // register storage
    ASSERT_EQ(EC_OK, data_storage_manager.RegisterStorage(&request_context, "storage1", storage_config));
    ASSERT_EQ(EC_EXIST, data_storage_manager.RegisterStorage(&request_context, "storage1", storage_config));

    // get all storage name list
    std::vector<std::string> data_storage_names = data_storage_manager.GetAllStorageNames();
    ASSERT_EQ(1, data_storage_names.size());
    ASSERT_EQ("storage1", data_storage_names[0]);

    // get available storages
    std::vector<std::shared_ptr<DataStorageBackend>> data_storage_backends =
        data_storage_manager.GetAvailableStorages();
    ASSERT_EQ(1, data_storage_backends.size());

    // get storage by name
    std::shared_ptr<DataStorageBackend> data_storage_backend = data_storage_manager.GetDataStorageBackend("storage1");
    ASSERT_NE(nullptr, data_storage_backend);
    ASSERT_EQ(nullptr, data_storage_manager.GetDataStorageBackend("storage2"));

    // disable storage
    ASSERT_EQ(EC_OK, data_storage_manager.DisableStorage("storage1"));
    EXPECT_FALSE(data_storage_backend->Available());
    ASSERT_EQ(EC_NOENT, data_storage_manager.DisableStorage("storage2"));
    // Repeated successful health probes cannot reverse an administrative ban.
    for (int i = 0; i < 3; ++i) {
        data_storage_backend->SetAvailable(true);
        EXPECT_FALSE(data_storage_backend->Writable());
    }
    auto disabled_create = data_storage_manager.Create(&request_context, "storage1", {"disabled_key"}, 128, []() {});
    ASSERT_EQ(1u, disabled_create.size());
    EXPECT_EQ(EC_NOENT, disabled_create[0].first);

    // Re-enabling cannot override a failed health probe either.
    data_storage_backend->SetAvailable(false);
    ASSERT_EQ(EC_OK, data_storage_manager.EnableStorage("storage1"));
    EXPECT_FALSE(data_storage_backend->Writable());
    data_storage_backend->SetAvailable(true);
    EXPECT_TRUE(data_storage_backend->Available());
    ASSERT_EQ(EC_NOENT, data_storage_manager.EnableStorage("storage2"));

    // create exist delete
    DataStorageUri storage_uri1("file://storage1/data/key1?size=128");
    EXPECT_EQ((std::vector<bool>{true}), data_storage_manager.MightExist("storage1", {storage_uri1.ToUriString()}));
    EXPECT_TRUE(data_storage_manager.MightExist("storage2", {storage_uri1.ToUriString()}).empty());
    RequestContext requesst_context("test");
    auto uris = data_storage_manager.Create(&requesst_context, "storage1", {"key1"}, 128, []() {});
    ASSERT_EQ(1, uris.size());
    ASSERT_EQ(EC_OK, uris[0].first);
    EXPECT_EQ(storage_uri1.GetProtocol(), uris[0].second.GetProtocol());
    EXPECT_EQ(storage_uri1.GetHostName(), uris[0].second.GetHostName());
    EXPECT_EQ(0u, uris[0].second.GetPath().find("/data/key1.kvcm-"));
    EXPECT_EQ("128", uris[0].second.GetParam("size"));
    // unique name not exist
    uris = data_storage_manager.Create(&requesst_context, "storage2", {"key1"}, 128, []() {});
    ASSERT_EQ(0, uris.size());

    // unregister storage
    ASSERT_EQ(EC_OK, data_storage_manager.UnRegisterStorage("storage1"));
    ASSERT_EQ(EC_NOENT, data_storage_manager.UnRegisterStorage("storage2"));
    data_storage_backends = data_storage_manager.GetAvailableStorages();
    ASSERT_EQ(0, data_storage_backends.size());
}

TEST_F(DataStorageManagerTest, TestCopyRejectsMismatchedUris) {
    DataStorageManager data_storage_manager(metrics_registry_);
    RequestContext request_context("test");
    std::vector<DataStorageUri> src_uris = {DataStorageUri("file://storage1/data/src1?size=128"),
                                            DataStorageUri("file://storage1/data/src2?size=128")};
    std::vector<DataStorageUri> dst_uris = {DataStorageUri("file://storage1/data/dst1?size=128")};

    const auto results = data_storage_manager.Copy(&request_context, "storage1", src_uris, dst_uris);
    ASSERT_EQ(src_uris.size(), results.size());
    for (const auto ec : results) {
        ASSERT_EQ(EC_BADARGS, ec);
    }
}

TEST_F(DataStorageManagerTest, TestAsyncCopyValidationNeedsOnlyFinalCompletion) {
    DataStorageManager manager(metrics_registry_);
    RequestContext context("async-copy");
    const std::vector<DataStorageUri> source{DataStorageUri("file://missing/src?size=128")};
    const std::vector<DataStorageUri> target{DataStorageUri("file://missing/dst?size=128")};
    bool completed = false;
    auto completion = [&](AsyncCopyBatchResult) { completed = true; };

    auto result = manager.CopyAsync(&context, "missing", {}, target, "op", AsyncCopyOptions{}, completion);
    EXPECT_FALSE(result.accepted);
    EXPECT_EQ(EC_BADARGS, result.status);
    result = manager.CopyAsync(&context, "missing", source, target, "op", AsyncCopyOptions{}, {});
    EXPECT_FALSE(result.accepted);
    EXPECT_EQ(EC_BADARGS, result.status);
    result = manager.CopyAsync(&context, "missing", source, target, "op", AsyncCopyOptions{}, completion);
    EXPECT_FALSE(result.accepted);
    EXPECT_EQ(EC_NOENT, result.status);
    EXPECT_FALSE(completed); // Rejection never transfers callback ownership.
}

TEST_F(DataStorageManagerTest, TestAsyncCompletionKeepsBackendAliveAfterUnregister) {
    DataStorageManager manager(metrics_registry_);
    auto state = std::make_shared<AsyncCopyLifetimeState>();
    auto backend = std::make_shared<LifetimeAsyncBackend>(metrics_registry_, state);
    manager.storage_map_["async_source"] = backend;
    const std::weak_ptr<DataStorageBackend> old_backend = backend;
    RequestContext context("async_lifetime");
    const std::vector<DataStorageUri> sources{DataStorageUri("dummy://async_source/source?size=128")};
    const std::vector<DataStorageUri> targets{DataStorageUri("dummy://target/destination?size=128")};
    int completion_count = 0;
    bool alive_during_completion = false;
    const auto submitted = manager.CopyAsync(
        &context, "async_source", sources, targets, "original-operation", {}, [&](AsyncCopyBatchResult result) {
            ++completion_count;
            alive_during_completion = !old_backend.expired();
            EXPECT_EQ(EC_UNKNOWN, result.status);
        });
    ASSERT_TRUE(submitted.accepted);
    EXPECT_EQ(1, state->copy_count);
    ASSERT_TRUE(state->completion);
    auto completion = std::move(state->completion);
    EXPECT_EQ(0, completion_count);

    // Completion is deliberately withheld. Close/UnRegister must finish after
    // local handoff without waiting for the remote operation.
    auto unregister = std::async(std::launch::async, [&] { return manager.UnRegisterStorage("async_source"); });
    const auto unregister_status = unregister.wait_for(std::chrono::seconds(1));
    if (unregister_status != std::future_status::ready) {
        // Release a regressed completion-held lock before joining the test thread.
        completion(AsyncCopyBatchResult{});
        completion = {};
    }
    ASSERT_EQ(EC_OK, unregister.get());
    ASSERT_EQ(std::future_status::ready, unregister_status);
    EXPECT_EQ(1, state->close_count);
    EXPECT_EQ(0, completion_count);

    // Remove every owner except the manager's callback lease. This checks
    // object lifetime, not whether Close proves remote allocation drain.
    backend.reset();
    EXPECT_FALSE(old_backend.expired());
    EXPECT_EQ(0, state->destroy_count);
    completion(AsyncCopyBatchResult{});
    EXPECT_EQ(1, completion_count);
    EXPECT_TRUE(alive_during_completion);
    completion = {};
    EXPECT_TRUE(old_backend.expired());
    EXPECT_EQ(1, state->destroy_count);
}

TEST_F(DataStorageManagerTest, TestAsyncCopyUnknownCannotBePublishedAsSuccess) {
    AsyncCopyBatchResult result;
    result.status = EC_OK; // Status alone is not authoritative.
    result.items.resize(1);
    result.items[0].outcome = AsyncCopyOutcome::kSuccess;
    EXPECT_FALSE(result.AllSucceeded());
    result.items[0].terminal = true;
    EXPECT_FALSE(result.AllSucceeded());
    result.items[0].safe_to_reuse_dst = true;
    EXPECT_TRUE(result.AllSucceeded());
    result.items[0].outcome = AsyncCopyOutcome::kUnknown;
    EXPECT_FALSE(result.AllSucceeded());
}

TEST_F(DataStorageManagerTest, TestOptionalBackendsFollowBuildConfig) {
    DataStorageManager data_storage_manager(metrics_registry_);

#ifdef ENABLE_MOONCAKE
    EXPECT_NE(nullptr, data_storage_manager.CreateStorageBackend(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE));
#else
    EXPECT_EQ(nullptr, data_storage_manager.CreateStorageBackend(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE));
#endif

#ifdef ENABLE_VCNS
    EXPECT_NE(nullptr, data_storage_manager.CreateStorageBackend(DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS));
#else
    EXPECT_EQ(nullptr, data_storage_manager.CreateStorageBackend(DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS));
#endif

    auto pace_ssd_backend =
        data_storage_manager.CreateStorageBackend(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD);
    ASSERT_NE(nullptr, pace_ssd_backend);
    auto pace_ssd_spec = std::make_shared<TairMemPoolStorageSpec>();
    pace_ssd_spec->set_domain("pace.meta");
    pace_ssd_spec->set_timeout(5000);
    pace_ssd_spec->set_media_type(kTairMemPoolMediaTypeSsd);
    StorageConfig pace_ssd_config(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD, "pace_ssd_1", pace_ssd_spec);
    // Do not assert Open(): the open-source stub intentionally returns EC_ERROR,
    // while the internal PACE backend can initialize successfully.
    pace_ssd_backend->config_ = pace_ssd_config;
    EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD, pace_ssd_backend->GetType());
}

TEST_F(DataStorageManagerTest, TestDefaultReclaimCapabilitiesAndStructuredDelete) {
    DataStorageManager manager(metrics_registry_);
    auto dummy = manager.CreateStorageBackend(DataStorageType::DATA_STORAGE_TYPE_DUMMY);
    ASSERT_NE(nullptr, dummy);
    EXPECT_FALSE(dummy->SupportsAdaptiveReclaim());
    EXPECT_FALSE(dummy->GetReclaimCapacity().reported);
    EXPECT_TRUE(dummy->SupportsOrdinaryDelete("dummy://pool/1?guarded=1"));
    EXPECT_EQ(1u, dummy->Delete({DataStorageUri("dummy://pool/1")}, "trace", {}).size());

    const DataStorageUri uri("dummy://pool/key1");
    auto blocked = dummy->Delete({uri}, "trace", DataStorageDeleteOptions{[] { return false; }});
    EXPECT_EQ(0u, blocked.requests_sent);
    ASSERT_EQ(1u, blocked.items.size());
    EXPECT_EQ(DataStorageDeleteOutcome::kRetained, blocked.items[0].outcome);

    struct GuardedDeleteBackend : DummyBackend {
        using DataStorageBackend::Delete;
        using DummyBackend::DummyBackend;
        bool SupportsOrdinaryDelete(const std::string &raw_uri) const override {
            return raw_uri.find("guarded=1") == std::string::npos;
        }
    };
    GuardedDeleteBackend guarded_backend(metrics_registry_);
    EXPECT_TRUE(guarded_backend.SupportsOrdinaryDelete("dummy://pool/1"));
    EXPECT_FALSE(guarded_backend.SupportsOrdinaryDelete("dummy://pool/1?guarded=1"));
    const auto guarded = guarded_backend.Delete(
        {DataStorageUri("dummy://pool/1?guarded=1")}, "trace", DataStorageDeleteOptions{nullptr});
    EXPECT_EQ(0u, guarded.requests_sent);
    ASSERT_EQ(1u, guarded.items.size());
    EXPECT_EQ(DataStorageDeleteOutcome::kRetained, guarded.items[0].outcome);
    EXPECT_STREQ("ordinary_delete_unsupported", guarded.items[0].retain_reason);

    struct ShortDeleteBackend : DummyBackend {
        using DataStorageBackend::Delete;
        using DummyBackend::DummyBackend;
        std::vector<ErrorCode>
        Delete(const std::vector<DataStorageUri> &, const std::string &, std::function<void()>) override {
            return {EC_OK};
        }
    };
    ShortDeleteBackend short_backend(metrics_registry_);
    const auto partial = short_backend.Delete({DataStorageUri("dummy://pool/a"), DataStorageUri("dummy://pool/b")},
                                              "trace",
                                              DataStorageDeleteOptions{nullptr});
    ASSERT_EQ(2u, partial.items.size());
    EXPECT_EQ(DataStorageDeleteOutcome::kDeleted, partial.items[0].outcome);
    EXPECT_EQ(EC_OK, partial.items[0].error);
    EXPECT_EQ(DataStorageDeleteOutcome::kRetained, partial.items[1].outcome);
    EXPECT_STREQ("incomplete_result", partial.items[1].retain_reason);
}

#ifdef ENABLE_MOONCAKE
TEST_F(DataStorageManagerTest, MooncakeCleanupReleasesClientOnceAfterLastUser) {
    int destroys = 0;
    DataStorageManager manager(metrics_registry_);
    auto backend = std::make_shared<MooncakeBackend>(metrics_registry_);
    backend->client_.reset(&destroys, [&destroys](void *) { ++destroys; });
    backend->SetOpen(true);
    backend->SetAvailable(true);
    manager.storage_map_["store"] = backend;

    auto in_flight = backend->GetClient();
    EXPECT_EQ(EC_OK, manager.DoCleanup());
    EXPECT_FALSE(backend->Available());
    EXPECT_EQ(nullptr, backend->GetClient());
    EXPECT_DOUBLE_EQ(0.0, backend->GetStorageUsageRatio("trace"));
    EXPECT_EQ(0, destroys);
    in_flight.reset();
    EXPECT_EQ(1, destroys);
    EXPECT_EQ(EC_OK, backend->Close());
    backend.reset();
    EXPECT_EQ(1, destroys);
}

TEST_F(DataStorageManagerTest, MooncakeCloseInterruptsHealthCheckWait) {
    MooncakeBackend backend(metrics_registry_);
    backend.SetOpen(true);
    bool stopped = false;
    backend.available_thread_ = std::thread([&] {
        stopped = backend.WaitForStop(std::chrono::seconds(5));
        backend.SetAvailable(true);
    });
    EXPECT_EQ(EC_OK, backend.Close());
    EXPECT_TRUE(stopped);
    EXPECT_FALSE(backend.IsAvailable());
}

TEST_F(DataStorageManagerTest, MooncakeAllocationsDoNotReuseRetiredObjectKeys) {
    DataStorageManager manager(metrics_registry_);
    const auto backend = manager.CreateStorageBackend(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE);
    ASSERT_NE(nullptr, backend);
    const std::string block = "instance/tp0/232a";
    const DataStorageUri legacy("mooncake://store/?key=" + block + "&size=1024");
    EXPECT_EQ(block, MooncakeDataStorageItem::FromUri(legacy).key);

    const auto first = backend->Create({block, block}, 1024, "trace", nullptr);
    const auto next = backend->Create({block}, 1024, "trace", nullptr);
    const auto other_worker =
        std::async(std::launch::async, [&] { return backend->Create({block}, 1024, "trace", nullptr); }).get();
    ASSERT_EQ(2u, first.size());
    ASSERT_EQ(1u, next.size());
    ASSERT_EQ(1u, other_worker.size());
    std::set<std::string> keys{block};
    for (const auto *entry : {&first[0], &first[1], &next[0], &other_worker[0]}) {
        ASSERT_EQ(EC_OK, entry->first);
        auto uri = entry->second;
        uri.SetHostName("store");
        const DataStorageUri restored(uri.ToUriString());
        EXPECT_EQ("mooncake", restored.GetProtocol());
        EXPECT_EQ("1024", restored.GetParam("size"));
        const auto key = MooncakeDataStorageItem::FromUri(restored).key;
        EXPECT_FALSE(key.empty());
        EXPECT_EQ(uri.GetParam("key"), key);
        EXPECT_TRUE(keys.insert(key).second);
    }
}
#endif

TEST_F(DataStorageManagerTest, TestConfirmedMissingDeletePolicies) {
    DataStorageManager manager(metrics_registry_);
    std::vector<DataStorageType> skip_types = {
        DataStorageType::DATA_STORAGE_TYPE_NFS,
        DataStorageType::DATA_STORAGE_TYPE_HF3FS,
        DataStorageType::DATA_STORAGE_TYPE_DUMMY,
    };
#ifdef ENABLE_MOONCAKE
    skip_types.push_back(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE);
#endif
#ifdef ENABLE_VCNS
    skip_types.push_back(DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS);
#endif
    for (const auto type : skip_types) {
        const auto backend = manager.CreateStorageBackend(type);
        ASSERT_NE(nullptr, backend);
        EXPECT_TRUE(backend->ShouldSkipConfirmedMissingBackendDelete()) << static_cast<int>(type);
        EXPECT_FALSE(backend->DataStorageBackend::ShouldSkipConfirmedMissingBackendDelete());
    }
    for (const auto type :
         {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD}) {
        const auto backend = manager.CreateStorageBackend(type);
        ASSERT_NE(nullptr, backend);
        EXPECT_FALSE(backend->ShouldSkipConfirmedMissingBackendDelete());
    }
}

TEST_F(DataStorageManagerTest, TestDefaultCreateBatchPreservesGroupsAndOrder) {
    RecordingCreateBackend backend(metrics_registry_);
    const std::vector<DataStorageCreateRequest> requests = {
        {{"first", "second"}, 128}, {{}, 256}, {{"third"}, 256}, {{"fourth"}, 128}};
    size_t callbacks = 0;
    const auto results = backend.CreateBatch(requests, "batch_trace", [&] { ++callbacks; });

    EXPECT_EQ(1u, callbacks);
    ASSERT_EQ(3u, backend.requests.size());
    EXPECT_EQ(requests[0].keys, backend.requests[0].keys);
    EXPECT_EQ(requests[2].keys, backend.requests[1].keys);
    EXPECT_EQ(requests[3].keys, backend.requests[2].keys);
    EXPECT_EQ(128u, backend.requests[0].size_per_key);
    EXPECT_EQ(256u, backend.requests[1].size_per_key);
    EXPECT_EQ(128u, backend.requests[2].size_per_key);
    EXPECT_EQ(std::vector<std::string>(3, "batch_trace"), backend.trace_ids);
    ASSERT_EQ(requests.size(), results.size());
    for (size_t group = 0; group < requests.size(); ++group) {
        ASSERT_EQ(requests[group].keys.size(), results[group].size());
        for (size_t key = 0; key < requests[group].keys.size(); ++key) {
            EXPECT_EQ(EC_OK, results[group][key].first);
            EXPECT_EQ("/" + requests[group].keys[key], results[group][key].second.GetPath());
            EXPECT_EQ(std::to_string(requests[group].size_per_key), results[group][key].second.GetParam("size"));
        }
    }
    EXPECT_TRUE(backend.CreateBatch({}, "empty", [&] { ++callbacks; }).empty());
    EXPECT_EQ(2u, callbacks);
    EXPECT_EQ(3u, backend.requests.size());
}

TEST_F(DataStorageManagerTest, DefaultBatchInheritsSessionAndHonorsPerRequestOverrides) {
    DataStorageManager manager(metrics_registry_);
    auto backend = std::make_shared<RecordingSessionBackend>(metrics_registry_);
    auto spec = std::make_shared<DummyStorageSpec>();
    spec->set_root_path("memory://");
    ASSERT_EQ(EC_OK, backend->Open(StorageConfig(DataStorageType::DATA_STORAGE_TYPE_DUMMY, "storage1", spec), "open"));
    manager.storage_map_["storage1"] = backend;
    RequestContext context("batch_trace");
    context.set_allocation_session_id("writer-a");
    const std::vector<DataStorageCreateRequest> requests = {
        {{"first", "second"}, 128}, {{}, 256, "unused"}, {{"third"}, 256, "writer-b"}, {{"fourth"}, 128}};
    size_t callbacks = 0;
    const auto results = manager.CreateBatch(&context, "storage1", requests, [&] { ++callbacks; });

    EXPECT_EQ(1u, callbacks);
    EXPECT_EQ((std::vector<std::string>{"writer-a", "writer-b", "writer-a"}), backend->sessions);
    EXPECT_TRUE(requests[0].allocation_session_id.empty());
    ASSERT_EQ(requests.size(), results.size());
    for (size_t i = 0; i < requests.size(); ++i) {
        ASSERT_EQ(requests[i].keys.size(), results[i].size());
        for (size_t j = 0; j < results[i].size(); ++j) {
            EXPECT_EQ(EC_OK, results[i][j].first);
            EXPECT_EQ("/" + requests[i].keys[j], results[i][j].second.GetPath());
        }
    }
}

TEST_F(DataStorageManagerTest, DefaultBatchWithoutContextSessionUsesRequestSession) {
    RecordingSessionBackend backend(metrics_registry_);
    size_t callbacks = 0;
    const auto results = backend.CreateBatchWithSession(
        {{{"first"}, 128, "writer-a"}, {{"second"}, 256, "writer-b"}}, "batch", [&] { ++callbacks; }, {});
    EXPECT_EQ(1u, callbacks);
    EXPECT_EQ(2u, results.size());
    EXPECT_EQ((std::vector<std::string>{"writer-a", "writer-b"}), backend.sessions);
}

TEST_F(DataStorageManagerTest, DefaultBatchStopsOnlyTheFailedWriterAndRetainsPartialResults) {
    for (size_t count : {1u, 2u, 3u}) {
        SCOPED_TRACE(count);
        RecordingSessionBackend backend(metrics_registry_);
        backend.scripted_results = {
            DataStorageCreateResult(count, {EC_OK, DataStorageUri("file://backend/allocated")})};
        if (count == 2) {
            backend.scripted_results[0][1] = {EC_IO_ERROR, DataStorageUri{}};
        }
        size_t callbacks = 0;
        const auto results = backend.CreateBatchWithSession(
            {{{"a1", "a2"}, 128}, {{"b"}, 128, "writer-b"}, {{"skip"}, 256, "writer-a"}, {{"c"}, 128, "writer-c"}},
            "batch",
            [&] { ++callbacks; },
            "writer-a");
        EXPECT_EQ(1u, callbacks);
        EXPECT_EQ((std::vector<std::string>{"writer-a", "writer-b", "writer-c"}), backend.sessions);
        ASSERT_EQ(4u, results.size());
        ASSERT_EQ(count, results[0].size());
        EXPECT_EQ("/allocated", results[0][0].second.GetPath());
        ASSERT_EQ(1u, results[1].size());
        EXPECT_EQ("/b", results[1][0].second.GetPath());
        EXPECT_TRUE(results[2].empty());
        ASSERT_EQ(1u, results[3].size());
        EXPECT_EQ("/c", results[3][0].second.GetPath());
    }
}

TEST_F(DataStorageManagerTest, TestDefaultCreateBatchStopsAndPreservesFailureResponses) {
    // Partial failure, short response and excess allocations all stop later
    // requests while preserving every returned URI for the caller's rollback.
    for (size_t returned_count : {1u, 2u, 3u}) {
        SCOPED_TRACE(returned_count);
        RecordingCreateBackend backend(metrics_registry_);
        backend.scripted_results = {
            {{EC_OK, DataStorageUri("file://backend/earlier")}},
            DataStorageCreateResult(returned_count, {EC_OK, DataStorageUri("file://backend/allocated")})};
        if (returned_count == 2) {
            backend.scripted_results[1][1] = {EC_IO_ERROR, DataStorageUri{}};
        }
        size_t callbacks = 0;
        const auto results = backend.CreateBatch(
            {{{"earlier"}, 64}, {{"first", "second"}, 128}, {{"skipped"}, 256}}, "batch", [&] { ++callbacks; });
        EXPECT_EQ(1u, callbacks);
        EXPECT_EQ(2u, backend.requests.size());
        ASSERT_EQ(3u, results.size());
        ASSERT_EQ(1u, results[0].size());
        EXPECT_EQ(EC_OK, results[0][0].first);
        EXPECT_EQ("/earlier", results[0][0].second.GetPath());
        ASSERT_EQ(returned_count, results[1].size());
        for (size_t index = 0; index < returned_count; ++index) {
            EXPECT_EQ(backend.scripted_results[1][index].first, results[1][index].first);
            EXPECT_EQ(backend.scripted_results[1][index].second.ToUriString(), results[1][index].second.ToUriString());
        }
        EXPECT_TRUE(results[2].empty());
    }
}

TEST_F(DataStorageManagerTest, TestCreateBatchForwardsRequestsAndAnnotatesSuccessfulUris) {
    DataStorageManager manager(metrics_registry_);
    auto backend = std::make_shared<RecordingBatchBackend>(metrics_registry_);
    auto spec = std::make_shared<DummyStorageSpec>();
    spec->set_root_path("memory://");
    ASSERT_EQ(EC_OK, backend->Open(StorageConfig(DataStorageType::DATA_STORAGE_TYPE_DUMMY, "storage1", spec), "open"));
    manager.storage_map_["storage1"] = backend;
    backend->batch_result = {
        {{EC_OK, DataStorageUri("file://backend/first")}, {EC_OK, DataStorageUri("file://backend/extra")}},
        {},
        {{EC_IO_ERROR, DataStorageUri("file://failed/second")}}};
    const std::vector<DataStorageCreateRequest> requests = {{{"first"}, 128}, {{}, 256}, {{"second"}, 256, "writer-b"}};
    RequestContext context("batch__kvcm_need_span_tracer");
    context.set_allocation_session_id("writer-a");
    const auto caller = std::this_thread::get_id();
    size_t callbacks = 0;
    const auto results = manager.CreateBatch(&context, "storage1", requests, [&] {
        ++callbacks;
        EXPECT_EQ(caller, std::this_thread::get_id());
    });

    EXPECT_EQ(1u, callbacks);
    EXPECT_EQ(1u, backend->batch_call_count);
    EXPECT_TRUE(backend->requests.empty());
    EXPECT_EQ(context.trace_id(), backend->batch_trace_id);
    ASSERT_EQ(requests.size(), backend->batch_requests.size());
    EXPECT_EQ("writer-a", backend->batch_requests[0].allocation_session_id);
    EXPECT_EQ("writer-b", backend->batch_requests[2].allocation_session_id);
    ASSERT_EQ(backend->batch_result.size(), results.size());
    for (size_t group = 0; group < requests.size(); ++group) {
        EXPECT_EQ(requests[group].keys, backend->batch_requests[group].keys);
        EXPECT_EQ(requests[group].size_per_key, backend->batch_requests[group].size_per_key);
        ASSERT_EQ(backend->batch_result[group].size(), results[group].size());
        for (size_t key = 0; key < results[group].size(); ++key) {
            const auto &[ec, uri] = results[group][key];
            EXPECT_EQ(backend->batch_result[group][key].first, ec);
            EXPECT_EQ(backend->batch_result[group][key].second.GetPath(), uri.GetPath());
            EXPECT_EQ(ec == EC_OK ? "storage1" : "failed", uri.GetHostName());
        }
    }
    const auto collector = backend->GetMetricsCollector();
    ASSERT_NE(nullptr, collector);
    EXPECT_DOUBLE_EQ(2, collector->get_data_storage_create_keys_qps_metrics());
    EXPECT_GE(collector->get_data_storage_create_time_us_metrics(), 0);
    const auto collectors = context.GetMetricsCollectorsVehicle().GetMetricsCollectors();
    ASSERT_EQ(1u, collectors.size());
    EXPECT_EQ(collector, collectors[0]);
    EXPECT_NE(std::string::npos, context.EndAndGetSpanTracerDebugStr().find("CreateBatch"));
}

TEST_F(DataStorageManagerTest, TestCreateBatchCallbackCanReenterStorageMutations) {
    ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
    enum class Outcome {
        Success,
        PartialFailure,
        Missing,
        Disabled,
        EmptyRequests
    };
    for (const auto outcome :
         {Outcome::Success, Outcome::PartialFailure, Outcome::Missing, Outcome::Disabled, Outcome::EmptyRequests}) {
        SCOPED_TRACE(static_cast<int>(outcome));
        const auto check_case = [&] {
            DataStorageManager manager(metrics_registry_);
            auto backend = std::make_shared<RecordingBatchBackend>(metrics_registry_);
            auto spec = std::make_shared<DummyStorageSpec>();
            spec->set_root_path("memory://");
            ASSERT_EQ(EC_OK,
                      backend->Open(StorageConfig(DataStorageType::DATA_STORAGE_TYPE_DUMMY, "storage1", spec), "open"));
            if (outcome != Outcome::Missing) {
                manager.storage_map_["storage1"] = backend;
            }
            if (outcome == Outcome::Disabled) {
                ASSERT_EQ(EC_OK, manager.DisableStorage("storage1"));
            }
            backend->batch_result = {{{EC_OK, DataStorageUri("file://backend/first")}},
                                     {{EC_IO_ERROR, DataStorageUri{}}}};
            if (outcome == Outcome::Success) {
                backend->batch_result[1][0] = {EC_OK, DataStorageUri("file://backend/second")};
            }
            std::vector<DataStorageCreateRequest> requests = {{{"first"}, 128}, {{"second"}, 256}};
            if (outcome == Outcome::EmptyRequests) {
                requests = {{{}, 128}, {{}, 256}};
            }
            RequestContext context("reentrant_batch");
            size_t callbacks = 0;
            const auto results = manager.CreateBatch(&context, "storage1", requests, [&] {
                ++callbacks;
                EXPECT_EQ(outcome == Outcome::Missing ? EC_NOENT : EC_OK, manager.UnRegisterStorage("storage1"));
            });
            EXPECT_EQ(1u, callbacks);
            EXPECT_EQ(outcome == Outcome::Success || outcome == Outcome::PartialFailure ? 1u : 0u,
                      backend->batch_call_count);
            EXPECT_EQ(nullptr, manager.GetDataStorageBackend("storage1"));
            ASSERT_EQ(requests.size(), results.size());
            for (size_t group = 0; group < requests.size(); ++group) {
                ASSERT_EQ(requests[group].keys.size(), results[group].size());
                for (const auto &[ec, uri] : results[group]) {
                    const auto expected_ec = outcome == Outcome::Missing || outcome == Outcome::Disabled
                                                 ? EC_NOENT
                                                 : backend->batch_result[group][0].first;
                    EXPECT_EQ(expected_ec, ec);
                }
            }
        };
        // Bound a reentrant-lock regression without leaving a blocked test thread.
        ASSERT_EXIT(
            {
                ::alarm(5);
                check_case();
                ::_exit(::testing::Test::HasFailure() ? 1 : 0);
            },
            ::testing::ExitedWithCode(0),
            "");
    }
}

TEST_F(DataStorageManagerTest, TestCreateBatchKeepsStorageLockedUntilBackendWorkersFinish) {
    for (const bool unregister : {false, true}) {
        SCOPED_TRACE(unregister ? "UnRegisterStorage" : "DisableStorage");
        DataStorageManager manager(metrics_registry_);
        auto backend = std::make_shared<BlockingBatchBackend>(metrics_registry_);
        auto spec = std::make_shared<DummyStorageSpec>();
        spec->set_root_path("memory://");
        ASSERT_EQ(EC_OK,
                  backend->Open(StorageConfig(DataStorageType::DATA_STORAGE_TYPE_DUMMY, "storage1", spec), "open"));
        manager.storage_map_["storage1"] = backend;
        auto worker_started = backend->worker_started.get_future();
        size_t callback_count = 0;
        std::thread::id allocation_thread;
        std::thread::id callback_thread;
        bool callback_after_worker = false;
        auto allocation = std::async(std::launch::async, [&]() {
            allocation_thread = std::this_thread::get_id();
            RequestContext request_context("batch_trace");
            return manager.CreateBatch(&request_context, "storage1", {{{"first"}, 128}, {{"second"}, 256}}, [&]() {
                ++callback_count;
                callback_thread = std::this_thread::get_id();
                callback_after_worker = backend->worker_released;
            });
        });
        EXPECT_EQ(std::future_status::ready, worker_started.wait_for(std::chrono::seconds(5)));

        std::promise<void> mutation_started;
        auto mutation_started_future = mutation_started.get_future();
        auto mutation = std::async(std::launch::async, [&]() {
            mutation_started.set_value();
            return unregister ? manager.UnRegisterStorage("storage1") : manager.DisableStorage("storage1");
        });
        EXPECT_EQ(std::future_status::ready, mutation_started_future.wait_for(std::chrono::seconds(5)));
        EXPECT_EQ(std::future_status::timeout, mutation.wait_for(std::chrono::milliseconds(100)));

        backend->release_worker.set_value();
        EXPECT_EQ(std::future_status::ready, allocation.wait_for(std::chrono::seconds(5)));
        EXPECT_EQ(std::future_status::ready, mutation.wait_for(std::chrono::seconds(5)));
        const auto results = allocation.get();
        EXPECT_EQ(EC_OK, mutation.get());
        EXPECT_EQ(1u, callback_count);
        EXPECT_EQ(allocation_thread, callback_thread);
        EXPECT_TRUE(callback_after_worker);
        ASSERT_EQ(2u, results.size());
        for (const auto &result : results) {
            ASSERT_EQ(1u, result.size());
            EXPECT_EQ(EC_OK, result[0].first);
            EXPECT_EQ("storage1", result[0].second.GetHostName());
        }
        EXPECT_FALSE(backend->Available());
        EXPECT_EQ(unregister, manager.GetDataStorageBackend("storage1") == nullptr);
    }
}

namespace {
class FailingCloseBackend : public DummyBackend {
public:
    using DummyBackend::DummyBackend;
    ErrorCode Close() override { return EC_ERROR; }
};
} // namespace

TEST_F(DataStorageManagerTest, CleanupDetachesAllStorageMetricsEvenWhenCloseFails) {
    DataStorageManager manager(metrics_registry_);
    auto backend = std::make_shared<FailingCloseBackend>(metrics_registry_);
    manager.storage_map_.emplace("removed", backend);
    const MetricsTags tags{{"unique_name", "removed"}, {"type", "dummy"}};
    auto old_gauge = metrics_registry_->GetGauge("data_storage.healthy_status", tags);
    old_gauge = 1;
    metrics_registry_->GetGauge("data_storage.writable_status", tags) = 1;
    metrics_registry_->GetGauge("data_storage.storage_usage_ratio", tags) = 1;
    metrics_registry_->GetCounter("data_storage.create_counter", tags) += 2;
    metrics_registry_->GetGauge("data_storage.healthy_status", {{"unique_name", "unrelated"}}) = 1;
    EXPECT_EQ(EC_ERROR, manager.DoCleanup());
    EXPECT_TRUE(manager.GetAllStorageNames().empty());
    // A retained handle updates detached memory, never the registry.
    old_gauge = 1;
    for (const auto &name : {"healthy_status", "writable_status", "storage_usage_ratio", "create_counter"}) {
        const auto data = metrics_registry_->GetMetricsData(std::string("data_storage.") + name);
        ASSERT_NE(nullptr, data);
        for (const auto &[series_tags, value] : data->GetMetricsValues()) {
            EXPECT_NE("removed", series_tags.at("unique_name"));
        }
    }
    bool published = false;
    EXPECT_FALSE(manager.PublishMetricsIfCurrent("removed", backend, [&] { published = true; }));
    EXPECT_FALSE(published);
    auto replacement = std::make_shared<DummyBackend>(metrics_registry_);
    manager.storage_map_.emplace("removed", replacement);
    EXPECT_FALSE(manager.PublishMetricsIfCurrent("removed", backend, [&] { published = true; }));
    EXPECT_FALSE(published);
    EXPECT_TRUE(manager.PublishMetricsIfCurrent("removed", replacement, [&] { published = true; }));
    EXPECT_TRUE(published);
}

TEST_F(DataStorageManagerTest, CleanupWaitsForInFlightMetricsPublicationThenPurgesIt) {
    DataStorageManager manager(metrics_registry_);
    auto backend = std::make_shared<DummyBackend>(metrics_registry_);
    manager.storage_map_.emplace("publishing", backend);
    std::promise<void> entered;
    std::promise<void> release;
    auto released = release.get_future().share();
    auto publish = std::async(std::launch::async, [&] {
        return manager.PublishMetricsIfCurrent("publishing", backend, [&] {
            entered.set_value();
            released.wait();
            metrics_registry_->GetGauge("data_storage.storage_usage_ratio", {{"unique_name", "publishing"}}) = 1;
        });
    });
    if (entered.get_future().wait_for(std::chrono::seconds(2)) != std::future_status::ready) {
        release.set_value();
        FAIL() << "publication did not start";
    }
    std::promise<void> cleanup_started;
    auto cleanup = std::async(std::launch::async, [&] {
        cleanup_started.set_value();
        return manager.DoCleanup();
    });
    cleanup_started.get_future().wait();
    EXPECT_EQ(std::future_status::timeout, cleanup.wait_for(std::chrono::milliseconds(20)));
    release.set_value();
    EXPECT_TRUE(publish.get());
    EXPECT_EQ(EC_OK, cleanup.get());
    const auto data = metrics_registry_->GetMetricsData("data_storage.storage_usage_ratio");
    ASSERT_NE(nullptr, data);
    EXPECT_TRUE(data->GetMetricsValues().empty());
}
