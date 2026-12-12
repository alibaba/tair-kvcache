#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <future>
#include <mutex>
#include <rocksdb/db.h>
#include <rocksdb/env.h>
#include <rocksdb/perf_context.h>
#include <thread>
#include <unistd.h>

#include "src/master/common/unittest.h"
#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/meta/common.h"
#include "src/master/meta/meta_rocks_backend.h"
#include "src/master/meta/meta_rocks_codec.h"

namespace kv_cache_manager {
namespace {
using namespace std::chrono_literals;
std::string Root() {
    static std::atomic<unsigned> next{0};
    const char *temporary = std::getenv("TEST_TMPDIR");
    return std::string(temporary ? temporary : "/tmp") + "/rocks-meta-test-" + std::to_string(getpid()) + "-" +
           std::to_string(next++);
}
std::shared_ptr<MetaStorageBackendConfig> Config(const std::string &root, const std::string &parameters = "") {
    auto config = std::make_shared<MetaStorageBackendConfig>("rocksdb");
    config->SetStorageUri("rocksdb://" + root + "?async_sync_timeout_ms=2000" + parameters);
    return config;
}
class MetaRocksBackendTest : public testing::Test {
public:
    static void SetUpTestSuite() {
        // Keep the C++ runtime's TLS cleanup key alive until the shared
        // RocksDB background pools have joined during process shutdown.
        (void)rocksdb::get_perf_context();
        (void)rocksdb::Env::Default();
    }

protected:
    std::string root = Root();
    void TearDown() override {
        std::error_code ignored;
        std::filesystem::remove_all(root, ignored);
    }
};
struct Gate {
    std::mutex mutex;
    std::condition_variable changed;
    bool entered = false, released = false;
    ErrorCode Wait() {
        std::unique_lock<std::mutex> lock(mutex);
        entered = true;
        changed.notify_all();
        changed.wait(lock, [&] { return released; });
        return EC_OK;
    }
    bool Entered() {
        std::unique_lock<std::mutex> lock(mutex);
        return changed.wait_for(lock, 5s, [&] { return entered; });
    }
    void Release() {
        std::lock_guard<std::mutex> lock(mutex);
        released = true;
        changed.notify_all();
    }
};
struct ReleaseOnExit {
    std::shared_ptr<Gate> gate;
    ~ReleaseOnExit() { gate->Release(); }
};
KeyVector KeysInLane(size_t lane, size_t count, size_t lanes) {
    KeyVector keys;
    for (KeyType key = 0; keys.size() < count; ++key) {
        if (HashKey(key) % lanes == lane) {
            keys.push_back(key);
        }
    }
    return keys;
}

FieldMap DatabaseFields(const std::string &root, const std::vector<std::string> &keys) {
    rocksdb::Options options;
    options.merge_operator = rocks_meta_detail::CreateFieldMergeOperator();
    rocksdb::DB *raw = nullptr;
    const auto status = rocksdb::DB::Open(options, root + "/instance-696e7374616e6365", &raw);
    std::unique_ptr<rocksdb::DB> database(raw);
    EXPECT_TRUE(status.ok()) << status.ToString();
    FieldMap fields;
    if (!status.ok()) {
        return fields;
    }
    for (const auto &key : keys) {
        std::string value;
        const auto found = database->Get(rocksdb::ReadOptions{}, key, &value);
        EXPECT_TRUE(found.ok() || found.IsNotFound()) << found.ToString();
        if (found.ok()) {
            fields.emplace(key, std::move(value));
        }
    }
    return fields;
}

void ChangeDatabaseFields(const std::string &root,
                          const FieldMap &updates,
                          const std::vector<std::string> &removed = {}) {
    rocksdb::Options options;
    options.merge_operator = rocks_meta_detail::CreateFieldMergeOperator();
    rocksdb::DB *raw = nullptr;
    const auto status = rocksdb::DB::Open(options, root + "/instance-696e7374616e6365", &raw);
    std::unique_ptr<rocksdb::DB> database(raw);
    ASSERT_TRUE(status.ok()) << status.ToString();
    rocksdb::WriteOptions write;
    write.sync = true;
    for (const auto &[key, value] : updates) {
        ASSERT_TRUE(database->Put(write, key, value).ok());
    }
    for (const auto &key : removed) {
        ASSERT_TRUE(database->Delete(write, key).ok());
    }
}

TEST_F(MetaRocksBackendTest, CloseRetainsDataAndKeepsInstancesIndependent) {
    MetaRocksBackend backend, neighbor;
    ASSERT_EQ(EC_OK, backend.Init("instance", Config(root)));
    ASSERT_EQ(EC_OK, neighbor.Init("neighbor", Config(root)));
    ASSERT_EQ(EC_OK, backend.Open());
    ASSERT_EQ(EC_OK, neighbor.Open());
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Put(nullptr, {7}, {{}}, {{{"BP#value", "kept"}}}));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), neighbor.Put(nullptr, {7}, {{}}, {{{"BP#value", "other"}}}));
    ASSERT_TRUE(backend.SyncAll());
    ASSERT_TRUE(neighbor.SyncAll());
    ASSERT_EQ(EC_OK, backend.Close());
    EXPECT_TRUE(std::filesystem::exists(std::filesystem::path(root) / "instance-696e7374616e6365" / "CURRENT"));
    ASSERT_EQ(EC_OK, backend.Open());
    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.GetProperties(nullptr, {7}, {"BP#value"}, properties));
    EXPECT_EQ("kept", properties[0].at("BP#value"));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), neighbor.GetProperties(nullptr, {7}, {"BP#value"}, properties));
    EXPECT_EQ("other", properties[0].at("BP#value"));
}

TEST_F(MetaRocksBackendTest, QueuedJobsShareWalCommitAndKeepSameKeyOrder) {
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", Config(root)));
    ASSERT_EQ(EC_OK, backend.Open());
    const auto gate = std::make_shared<Gate>();
    const auto grouped = std::make_shared<Gate>();
    ReleaseOnExit release{gate};
    ReleaseOnExit release_grouped{grouped};
    const auto writes = std::make_shared<std::atomic<unsigned>>(0);
    backend.SetBeforeWriteHookForTesting(
        [gate, grouped, writes] { return writes->fetch_add(1) == 0 ? gate->Wait() : grouped->Wait(); });
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Put(nullptr, {1}, {{}}, {{{"BP#old", "gone"}}}));
    ASSERT_TRUE(gate->Entered());
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Upsert(nullptr, {1}, {{}}, {{{"BP#added", "also-gone"}}}));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Delete(nullptr, {1}, {EC_OK}));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Put(nullptr, {1}, {{}}, {{{"BP#fresh", "initial"}}}));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              backend.Upsert(nullptr, {1}, {{}}, {{{"BP#fresh", "last"}, {"BP#after", "kept"}}}));
    auto sync = std::async(std::launch::async, [&] { return backend.SyncAll(); });
    EXPECT_EQ(std::future_status::timeout, sync.wait_for(20ms));
    gate->Release();
    ASSERT_TRUE(grouped->Entered());
    EXPECT_EQ(std::future_status::timeout, sync.wait_for(20ms));
    grouped->Release();
    ASSERT_EQ(std::future_status::ready, sync.wait_for(5s));
    EXPECT_TRUE(sync.get());
    EXPECT_EQ(2u, writes->load());
    EXPECT_EQ(5, backend.GetAsyncWriteStats().flush_key_count);
    ASSERT_EQ(EC_OK, backend.Close());
    ASSERT_EQ(EC_OK, backend.Open());
    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              backend.GetProperties(nullptr, {1}, {"BP#old", "BP#added", "BP#fresh", "BP#after"}, properties));
    EXPECT_EQ((PropertyMap{{"BP#fresh", "last"}, {"BP#after", "kept"}}), properties[0]);
}

TEST_F(MetaRocksBackendTest, SharedBatchKeyLimitCombinesJobsAndAllowsOneOversizedJob) {
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", Config(root, "&async_max_batch=2")));
    ASSERT_EQ(EC_OK, backend.Open());
    const auto gate = std::make_shared<Gate>();
    ReleaseOnExit release{gate};
    const auto writes = std::make_shared<std::atomic<unsigned>>(0);
    backend.SetBeforeWriteHookForTesting([gate, writes] {
        ++(*writes);
        return gate->Wait();
    });
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Put(nullptr, {1}, {{}}, {{{"BP#field", "first"}}}));
    ASSERT_TRUE(gate->Entered());
    for (int value = 0; value < 4; ++value) {
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
                  backend.Upsert(nullptr, {1}, {{}}, {{{"BP#field", std::to_string(value)}}}));
    }
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}),
              backend.Put(nullptr, {2, 3, 4}, {{}, {}, {}}, PropertyMapVector(3, {{"BP#field", "oversized-job"}})));
    gate->Release();
    ASSERT_TRUE(backend.SyncAll());
    EXPECT_EQ(4u, writes->load());
    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK, EC_OK}),
              backend.GetProperties(nullptr, {1, 2, 3, 4}, {"BP#field"}, properties));
    EXPECT_EQ("3", properties[0].at("BP#field"));
    for (size_t i = 1; i < properties.size(); ++i) {
        EXPECT_EQ("oversized-job", properties[i].at("BP#field"));
    }
}

TEST_F(MetaRocksBackendTest, FieldUpdatesConditionsDeleteAndRestart) {
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", Config(root)));
    ASSERT_EQ(EC_OK, backend.Open());
    EXPECT_EQ("rocksdb", backend.GetStorageType());
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              backend.Put(nullptr, {1}, {{}}, {{{"BP#a", "one"}, {"BP#old", "keep"}}}));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Upsert(nullptr, {1}, {{}}, {{{"BP#a", "two"}}}));
    ASSERT_EQ(
        (std::vector<ErrorCode>{EC_OK, EC_TIMEOUT}),
        backend.Upsert(nullptr, {1, 2}, {{}, {}}, {{{"BP#b", "new"}}, {{"BP#a", "reject"}}}, {EC_OK, EC_TIMEOUT}));
    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT}),
              backend.GetProperties(nullptr, {1, 2}, {"BP#a", "BP#b", "BP#old"}, properties));
    EXPECT_EQ((PropertyMap{{"BP#a", "two"}, {"BP#b", "new"}, {"BP#old", "keep"}}), properties[0]);
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), backend.Delete(nullptr, {1, 2}));
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Upsert(nullptr, {1}, {{}}, {{{"BP#fresh", "only"}}}));
    ASSERT_TRUE(backend.SyncAll());
    ASSERT_EQ(EC_OK, backend.Close());
    ASSERT_EQ(EC_OK, backend.Open());
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              backend.GetProperties(nullptr, {1}, {"BP#a", "BP#old", "BP#fresh"}, properties));
    EXPECT_EQ((PropertyMap{{"BP#fresh", "only"}}), properties[0]);
    EXPECT_EQ(EC_OK, backend.Close());
}
TEST_F(MetaRocksBackendTest, AsyncAcknowledgementAndReadsUseTheRealWalBarrier) {
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", Config(root)));
    ASSERT_EQ(EC_OK, backend.Open());
    const auto gate = std::make_shared<Gate>();
    ReleaseOnExit release{gate};
    backend.SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Put(nullptr, {1}, {{}}, {{{"BP#field", "value"}}}));
    ASSERT_TRUE(gate->Entered());
    EXPECT_GT(backend.GetMemUsage(), 0u);
    auto read = std::async(std::launch::async, [&] {
        PropertyMapVector properties;
        const auto errors = backend.GetProperties(nullptr, {1}, {"BP#field"}, properties);
        return std::make_pair(errors, properties);
    });
    EXPECT_EQ(std::future_status::timeout, read.wait_for(20ms));
    gate->Release();
    ASSERT_EQ(std::future_status::ready, read.wait_for(5s));
    const auto result = read.get();
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), result.first);
    EXPECT_EQ((PropertyMapVector{{{"BP#field", "value"}}}), result.second);
}
TEST_F(MetaRocksBackendTest, SynchronousWritesWaitForTheirWalBeyondTheExplicitSyncTimeout) {
    auto config = std::make_shared<MetaStorageBackendConfig>("rocksdb");
    config->SetStorageUri("rocksdb://" + root + "?rocksdb_async=false&async_sync_timeout_ms=20");
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", config));
    ASSERT_EQ(EC_OK, backend.Open());
    const auto gate = std::make_shared<Gate>();
    backend.SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });
    auto write = std::async(std::launch::async,
                            [&] { return backend.Upsert(nullptr, {1}, {{}}, {{{"BP#value", "committed"}}}); });
    ReleaseOnExit release{gate};
    ASSERT_TRUE(gate->Entered());
    EXPECT_EQ(std::future_status::timeout, write.wait_for(60ms));
    EXPECT_FALSE(backend.SyncAll());
    EXPECT_EQ(std::future_status::timeout, write.wait_for(0ms));
    gate->Release();
    ASSERT_EQ(std::future_status::ready, write.wait_for(5s));
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), write.get());
    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.GetProperties(nullptr, {1}, {"BP#value"}, properties));
    EXPECT_EQ("committed", properties[0].at("BP#value"));
    EXPECT_TRUE(backend.SyncAll());
}

TEST_F(MetaRocksBackendTest, ExplicitSyncTimeoutDoesNotAbortPendingReadsOrPoisonLaterWrites) {
    auto config = std::make_shared<MetaStorageBackendConfig>("rocksdb");
    config->SetStorageUri("rocksdb://" + root + "?async_sync_timeout_ms=20");
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", config));
    ASSERT_EQ(EC_OK, backend.Open());
    const auto gate = std::make_shared<Gate>();
    ReleaseOnExit release{gate};
    backend.SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Put(nullptr, {1}, {{}}, {{{"BP#value", "pending"}}}));
    ASSERT_TRUE(gate->Entered());
    EXPECT_FALSE(backend.SyncAll());
    auto read = std::async(std::launch::async, [&] {
        PropertyMapVector properties;
        const auto errors = backend.GetProperties(nullptr, {1}, {"BP#value"}, properties);
        return std::make_pair(errors, properties);
    });
    ReleaseOnExit release_read{gate};
    EXPECT_EQ(std::future_status::timeout, read.wait_for(60ms));
    gate->Release();
    ASSERT_EQ(std::future_status::ready, read.wait_for(5s));
    const auto result = read.get();
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), result.first);
    EXPECT_EQ((PropertyMapVector{{{"BP#value", "pending"}}}), result.second);
    EXPECT_TRUE(backend.SyncAll());
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Upsert(nullptr, {1}, {{}}, {{{"BP#value", "next"}}}));
    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.GetProperties(nullptr, {1}, {"BP#value"}, properties));
    EXPECT_EQ((PropertyMapVector{{{"BP#value", "next"}}}), properties);
    EXPECT_TRUE(backend.SyncAll());
}

TEST_F(MetaRocksBackendTest, ConditionalQueueOverflowReportsOnlyAcceptedBackupDropsAndSyncCanRecover) {
    auto config = Config(root, "&async_max_size=1");
    config->SetMemoryPrimary(true);
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", config));
    ASSERT_EQ(EC_OK, backend.Open());
    const auto gate = std::make_shared<Gate>();
    ReleaseOnExit release{gate};
    backend.SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Put(nullptr, {1}, {{}}, {{{"BP#value", "persisted"}}}));
    ASSERT_TRUE(gate->Entered());
    EXPECT_EQ((std::vector<ErrorCode>{EC_NOENT, EC_TIMEOUT, EC_ERROR}),
              backend.Put(nullptr,
                          {2, 3, 4},
                          CacheLocationMapVector(3),
                          PropertyMapVector(3, {{"BP#value", "not-persisted"}}),
                          {EC_NOENT, EC_OK, EC_ERROR}));
    EXPECT_EQ(1, backend.GetAsyncWriteStats().dropped_key_count);
    EXPECT_EQ(0, backend.GetAsyncWriteStats().dropped_key_count);
    // A direct write and metadata remain strict even for a memory-primary backend.
    EXPECT_EQ((std::vector<ErrorCode>{EC_OUT_OF_LIMIT}), backend.Put(nullptr, {5}, {{}}, {{{"BP#value", "strict"}}}));
    EXPECT_EQ(EC_OUT_OF_LIMIT, backend.PutMetaData({{"key_count", "1"}}));
    EXPECT_EQ(0, backend.GetAsyncWriteStats().dropped_key_count);
    gate->Release();
    EXPECT_TRUE(backend.SyncAll());
    std::vector<bool> exists;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK, EC_OK, EC_OK}),
              backend.Exists(nullptr, {1, 2, 3, 4, 5}, exists));
    EXPECT_EQ((std::vector<bool>{true, false, false, false, false}), exists);
}

TEST_F(MetaRocksBackendTest, LegacyQueueByteLimitDoesNotRejectLargeBackups) {
    auto config = Config(root, "&rocksdb_queue_bytes=1&async_queue_count=2&async_max_size=2");
    config->SetMemoryPrimary(true);
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", config));
    ASSERT_EQ(EC_OK, backend.Open());
    const std::string value(4096, 'x');
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Upsert(nullptr, {1}, {{}}, {{{"BP#value", value}}}, {EC_OK}));
    ASSERT_TRUE(backend.SyncAll());
    EXPECT_EQ(0, backend.GetAsyncWriteStats().dropped_key_count);
    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.GetProperties(nullptr, {1}, {"BP#value"}, properties));
    EXPECT_EQ((PropertyMapVector{{{"BP#value", value}}}), properties);
}

TEST_F(MetaRocksBackendTest, ForcedWritesBypassQueueCapacityAndKeepTheirOrder) {
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", Config(root, "&async_max_size=1")));
    ASSERT_EQ(EC_OK, backend.Open());
    const auto gate = std::make_shared<Gate>();
    ReleaseOnExit release{gate};
    backend.SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Put(nullptr, {1}, {{}}, {{{"BP#value", "removed"}}}));
    ASSERT_TRUE(gate->Entered());
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), backend.ForceUpsert(nullptr, {2}, {{}}, {{{"BP#value", "kept"}}}));
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), backend.ForceDelete(nullptr, {1}));
    gate->Release();
    ASSERT_TRUE(backend.SyncAll());
    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_NOENT, EC_OK}),
              backend.GetProperties(nullptr, {1, 2}, {"BP#value"}, properties));
    EXPECT_EQ("kept", properties[1].at("BP#value"));
}

TEST_F(MetaRocksBackendTest, MetadataDeletionWaitsForWalAndRetainsTheDatabaseDirectory) {
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", Config(root, "&async_max_size=1")));
    ASSERT_EQ(EC_OK, backend.Open());
    ASSERT_EQ(EC_OK, backend.PutMetaData({{"key_count", "1"}}));
    ASSERT_TRUE(backend.SyncAll());
    const auto gate = std::make_shared<Gate>();
    ReleaseOnExit release{gate};
    backend.SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Put(nullptr, {1}, {{}}, {{{"BP#value", "data"}}}));
    ASSERT_TRUE(gate->Entered());
    auto deletion = std::async(std::launch::async, [&] { return backend.DeleteMetaData(); });
    ReleaseOnExit release_deletion{gate};
    EXPECT_EQ(std::future_status::timeout, deletion.wait_for(20ms));
    gate->Release();
    ASSERT_EQ(std::future_status::ready, deletion.wait_for(5s));
    EXPECT_EQ(EC_OK, deletion.get());
    ASSERT_EQ(EC_OK, backend.Close());
    EXPECT_TRUE(std::filesystem::exists(std::filesystem::path(root) / "instance-696e7374616e6365" / "CURRENT"));
    ASSERT_EQ(EC_OK, backend.Open());
    FieldMap metadata;
    EXPECT_EQ(EC_NOENT, backend.GetMetaData(metadata));
}

TEST_F(MetaRocksBackendTest, EmptyLocationDeletesPreserveResultsWithoutConsumingFullQueueCapacity) {
    auto config = Config(root, "&async_max_size=1");
    config->SetMemoryPrimary(true);
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", config));
    ASSERT_EQ(EC_OK, backend.Open());
    const auto gate = std::make_shared<Gate>();
    ReleaseOnExit release{gate};
    backend.SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Put(nullptr, {1}, {{}}, {{{"BP#value", "kept"}}}));
    ASSERT_TRUE(gate->Entered());
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), backend.DeleteLocations(nullptr, {1}, {{}}));
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT}),
              backend.DeleteLocations(nullptr, {1, 2}, {{}, {}}, {EC_OK, EC_NOENT}));
    EXPECT_EQ(0, backend.GetAsyncWriteStats().dropped_key_count);
    gate->Release();
    EXPECT_TRUE(backend.SyncAll());
    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.GetProperties(nullptr, {1}, {"BP#value"}, properties));
    EXPECT_EQ("kept", properties[0].at("BP#value"));
}

TEST_F(MetaRocksBackendTest, WriterIoFailuresRemainVisibleThroughExistingOperations) {
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", Config(root)));
    ASSERT_EQ(EC_OK, backend.Open());
    backend.SetBeforeWriteHookForTesting([] { return EC_IO_ERROR; });
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Put(nullptr, {1}, {{}}, {{{"BP#value", "failed"}}}));
    EXPECT_FALSE(backend.SyncAll());
    PropertyMapVector properties;
    EXPECT_EQ((std::vector<ErrorCode>{EC_IO_ERROR}), backend.GetProperties(nullptr, {1}, {"BP#value"}, properties));
    EXPECT_EQ((std::vector<ErrorCode>{EC_IO_ERROR}),
              backend.ForceUpsert(nullptr, {2}, {{}}, {{{"BP#value", "rejected"}}}));
    EXPECT_EQ(EC_IO_ERROR, backend.PutMetaData({{"key_count", "1"}}));
    EXPECT_EQ(EC_IO_ERROR, backend.Close());
}

TEST_F(MetaRocksBackendTest, InstancePathsAreIndependent) {
    MetaRocksBackend a, b, locked;
    ASSERT_EQ(EC_OK, a.Init("a/../b", Config(root)));
    ASSERT_EQ(EC_OK, b.Init("other", Config(root)));
    ASSERT_EQ(EC_OK, a.Open());
    ASSERT_EQ(EC_OK, b.Open());
    ASSERT_EQ(EC_OK, locked.Init("other", Config(root)));
    EXPECT_NE(EC_OK, locked.Open());
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), b.Put(nullptr, {1}, {{}}, {{{"BP#f", "other"}}}));
    std::vector<bool> exists;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), a.Exists(nullptr, {1}, exists));
    EXPECT_FALSE(exists[0]);
    EXPECT_EQ(EC_OK, a.Close());
    PropertyMapVector properties;
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), b.GetProperties(nullptr, {1}, {"BP#f"}, properties));
    EXPECT_EQ("other", properties[0].at("BP#f"));
}
TEST_F(MetaRocksBackendTest, MissingIdentityIsCorruptionAndConcurrentCloseDoesNotDestroyActiveReaders) {
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", Config(root)));
    ASSERT_EQ(EC_OK, backend.Open());
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              backend.Put(nullptr, {1}, {{}}, {{{"BP#value", std::string(65536, 'x')}}}));
    ASSERT_TRUE(backend.SyncAll());
    std::atomic<bool> started{false};
    auto reader = std::async(std::launch::async, [&] {
        started = true;
        for (unsigned i = 0; i < 100; ++i) {
            PropertyMapVector properties;
            const auto errors = backend.GetProperties(nullptr, {1}, {"BP#value"}, properties);
            if (errors.size() != 1 || (errors[0] != EC_OK && errors[0] != EC_ERROR)) {
                return false;
            }
        }
        return true;
    });
    while (!started) {
        std::this_thread::yield();
    }
    EXPECT_EQ(EC_OK, backend.Close());
    EXPECT_EQ(EC_OK, backend.Open());
    EXPECT_TRUE(reader.get());
    EXPECT_EQ(EC_OK, backend.Close());
    rocksdb::Options options;
    options.merge_operator = rocks_meta_detail::CreateFieldMergeOperator();
    rocksdb::DB *raw = nullptr;
    ASSERT_TRUE(rocksdb::DB::Open(options, root + "/instance-696e7374616e6365", &raw).ok());
    std::unique_ptr<rocksdb::DB> database(raw);
    rocksdb::WriteOptions write;
    write.sync = true;
    ASSERT_TRUE(database->Delete(write, "I").ok());
    database.reset();
    EXPECT_EQ(EC_CORRUPTION, backend.Open());
    ASSERT_TRUE(rocksdb::DB::Open(options, root + "/instance-696e7374616e6365", &raw).ok());
    database.reset(raw);
    ASSERT_TRUE(database->Put(write, "I", "instance").ok());
    database.reset();
    EXPECT_EQ(EC_OK, backend.Open());
}
TEST_F(MetaRocksBackendTest, NativeMergeCorruptionIsStickyForReadsAndScans) {
    const auto config = Config(root);
    {
        MetaRocksBackend backend;
        ASSERT_EQ(EC_OK, backend.Init("instance", config));
        ASSERT_EQ(EC_OK, backend.Open());
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Put(nullptr, {1}, {{}}, {{{"BP#value", "safe"}}}));
        ASSERT_TRUE(backend.SyncAll());
    }
    rocksdb::Options options;
    options.merge_operator = rocks_meta_detail::CreateFieldMergeOperator();
    rocksdb::DB *raw = nullptr;
    ASSERT_TRUE(rocksdb::DB::Open(options, root + "/instance-696e7374616e6365", &raw).ok());
    std::unique_ptr<rocksdb::DB> database(raw);
    rocksdb::WriteOptions write;
    write.sync = true;
    const std::string key("K\x80\0\0\0\0\0\0\1", 9);
    ASSERT_TRUE(database->Merge(write, key, "KFD1malformed-checksum").ok());
    database.reset();
    {
        MetaRocksBackend backend;
        ASSERT_EQ(EC_OK, backend.Init("instance", config));
        ASSERT_EQ(EC_OK, backend.Open());
        PropertyMapVector properties;
        EXPECT_EQ((std::vector<ErrorCode>{EC_CORRUPTION}),
                  backend.GetProperties(nullptr, {1}, {"BP#value"}, properties));
        EXPECT_EQ((std::vector<ErrorCode>{EC_CORRUPTION}), backend.Put(nullptr, {2}, {{}}, {{{"BP#value", "reject"}}}));
    }
    MetaRocksBackend scanning;
    ASSERT_EQ(EC_OK, scanning.Init("instance", config));
    ASSERT_EQ(EC_OK, scanning.Open());
    std::string next;
    KeyVector keys;
    EXPECT_EQ(EC_CORRUPTION, scanning.ListKeys(nullptr, SCAN_BASE_CURSOR, 10, next, keys));
    EXPECT_TRUE(keys.empty());
}
TEST_F(MetaRocksBackendTest, MalformedLocationValueAlsoFencesTheBackend) {
    const auto config = Config(root);
    {
        MetaRocksBackend backend;
        ASSERT_EQ(EC_OK, backend.Init("instance", config));
        ASSERT_EQ(EC_OK, backend.Open());
    }
    rocksdb::Options options;
    options.merge_operator = rocks_meta_detail::CreateFieldMergeOperator();
    rocksdb::DB *raw = nullptr;
    ASSERT_TRUE(rocksdb::DB::Open(options, root + "/instance-696e7374616e6365", &raw).ok());
    std::unique_ptr<rocksdb::DB> database(raw);
    std::string encoded;
    ASSERT_TRUE(rocks_meta_detail::EncodeFields({{"L#broken", "not-location-json"}}, &encoded));
    rocksdb::WriteOptions write;
    write.sync = true;
    ASSERT_TRUE(database->Put(write, std::string("K\x80\0\0\0\0\0\0\1", 9), encoded).ok());
    database.reset();
    for (const bool targeted : {false, true}) {
        MetaRocksBackend backend;
        ASSERT_EQ(EC_OK, backend.Init("instance", config));
        ASSERT_EQ(EC_OK, backend.Open());
        if (targeted) {
            LocationsPerKey locations;
            EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{EC_CORRUPTION}}),
                      backend.GetLocations(nullptr, {1}, {{"broken"}}, locations));
            EXPECT_EQ(nullptr, locations[0][0]);
        } else {
            CacheLocationMapVector locations;
            PropertyMapVector properties;
            EXPECT_EQ((std::vector<ErrorCode>{EC_CORRUPTION}), backend.Get(nullptr, {1}, locations, properties));
            EXPECT_TRUE(locations[0].empty());
        }
        EXPECT_EQ((std::vector<ErrorCode>{EC_CORRUPTION}),
                  backend.ForceUpsert(nullptr, {2}, {{}}, {{{"BP#value", "reject"}}}));
    }
}
TEST_F(MetaRocksBackendTest, NormalAndCompactLocationFormatsRoundTripTransparently) {
    const auto name = std::make_shared<const std::string>("tp0");
    auto location = std::make_shared<CacheLocation>(
        "kvs#event_report_l2#mem#127.0.0.1:11",
        CLS_SERVING,
        DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
        1,
        std::vector<LocationSpec>{LocationSpec(name, "event_report://127.0.0.1:11/mem?s_v=22222222&size=8192")});
    location->set_create_time(0x01000200030004LL);
    for (const bool compact : {false, true}) {
        MetaRocksBackend backend(compact ? RedisLocationCodec(name) : RedisLocationCodec{});
        ASSERT_EQ(EC_OK, backend.Init(compact ? "compact" : "normal", Config(root)));
        ASSERT_EQ(EC_OK, backend.Open());
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
                  backend.Upsert(nullptr, {1}, {{{location->id(), location}}}, {{{"BP#f", "keep"}}}));
        PropertyMapVector fields;
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
                  backend.GetProperties(nullptr, {1}, {PROPERTY_LOCATION_PREFIX + location->id()}, fields));
        ASSERT_FALSE(fields[0].begin()->second.empty());
        EXPECT_EQ(compact ? '\0' : '{', fields[0].begin()->second.front());
        CacheLocationMapVector locations;
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.GetLocations(nullptr, {1}, locations));
        EXPECT_EQ(location->ToJsonString(), locations[0].at(location->id())->ToJsonString());
        LocationsPerKey selected;
        EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{EC_OK, EC_NOENT}}),
                  backend.GetLocations(nullptr, {1}, {{location->id(), "missing"}}, selected));
        EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), backend.DeleteLocations(nullptr, {1}, {{location->id()}}));
        std::vector<bool> exists;
        EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), backend.ExistsLocation(nullptr, {1}, exists));
        EXPECT_FALSE(exists[0]);
        EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), backend.GetProperties(nullptr, {1}, {"BP#f"}, fields));
        EXPECT_EQ("keep", fields[0].at("BP#f"));
    }
}
TEST_F(MetaRocksBackendTest, EmptyFieldsRemainRecoverableAndTargetedReadsMatchRedis) {
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", Config(root)));
    ASSERT_EQ(EC_OK, backend.Open());
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              backend.Put(nullptr, {1}, {{{"nil", nullptr}}}, {{{"BP#empty", ""}, {"BP#nonempty", "value"}}}));
    PropertyMapVector properties;
    EXPECT_EQ((std::vector<ErrorCode>{EC_NOENT}),
              backend.GetProperties(nullptr, {1}, {"BP#empty", "missing"}, properties));
    EXPECT_TRUE(properties[0].empty());
    EXPECT_EQ((std::vector<ErrorCode>{EC_BADARGS}), backend.GetProperties(nullptr, {1}, {}, properties));
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}),
              backend.GetProperties(nullptr, {1}, {"BP#empty", "BP#nonempty"}, properties));
    EXPECT_EQ((PropertyMap{{"BP#nonempty", "value"}}), properties[0]);
    LocationsPerKey targeted;
    EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{EC_NOENT}}),
              backend.GetLocations(nullptr, {1}, {{"nil"}}, targeted));
    ASSERT_TRUE(backend.SyncAll());
    ASSERT_EQ(EC_OK, backend.Close());
    ASSERT_EQ(EC_OK, backend.Open());
    CacheLocationMapVector locations;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Get(nullptr, {1}, locations, properties));
    EXPECT_EQ((PropertyMap{{"BP#empty", ""}, {"BP#nonempty", "value"}}), properties[0]);
    ASSERT_EQ(1u, locations[0].count("nil"));
    EXPECT_EQ("nil", locations[0].at("nil")->id());
}
TEST_F(MetaRocksBackendTest, LastFieldRemovalMetadataAndMaintenanceShapes) {
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", Config(root)));
    ASSERT_EQ(EC_OK, backend.Open());
    // Empty Location bodies are a supported legacy representation.
    auto location = std::make_shared<CacheLocation>();
    location->set_id("empty");
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Put(nullptr, {1}, {{{"empty", location}}}, {{}}));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.DeleteLocations(nullptr, {1}, {{"empty"}}, {EC_NOENT}));
    ASSERT_TRUE(backend.SyncAll());
    ASSERT_EQ(EC_OK, backend.Close());
    ASSERT_EQ(EC_OK, backend.Open());
    std::vector<bool> exists;
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Exists(nullptr, {1}, exists));
    EXPECT_FALSE(exists[0]);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}),
              backend.Put(nullptr,
                          {-1, 0, 2},
                          {{}, {}, {}},
                          {{{PROPERTY_LRU_TIME, "17"}}, {{PROPERTY_LRU_TIME, "bad"}}, {{"BP#f", "v"}}}));
    std::string cursor = SCAN_BASE_CURSOR;
    KeyVector all;
    do {
        MaintenanceScanBatch batch;
        ASSERT_EQ(EC_OK, backend.ScanLocationsForMaintenance(nullptr, cursor, 1, batch));
        EXPECT_EQ(batch.keys.size(), batch.locations.size());
        EXPECT_EQ(batch.keys.size(), batch.location_results.size());
        all.insert(all.end(), batch.keys.begin(), batch.keys.end());
        cursor = batch.next_cursor;
    } while (cursor != SCAN_BASE_CURSOR);
    EXPECT_EQ((KeyVector{-1, 0, 2}), all);
    ReclaimCandidateVector candidates;
    ASSERT_EQ(EC_OK, backend.SampleReclaimCandidates(nullptr, 20, candidates, true));
    ASSERT_EQ(3u, candidates.size());
    for (const auto &candidate : candidates) {
        EXPECT_EQ(candidate.key == -1 ? 17 : 0, candidate.last_access_time_us);
    }
    EXPECT_EQ(EC_OK, backend.PutMetaData({{"key_count", "3"}, {"storage_usage", "100"}}));
    FieldMap metadata;
    EXPECT_EQ(EC_OK, backend.GetMetaData(metadata));
    EXPECT_EQ((FieldMap{{"key_count", "3"}, {"storage_usage", "100"}}), metadata);
    EXPECT_EQ(EC_OK, backend.PutMetaData({{"key_count", "2"}}));
    EXPECT_EQ(EC_OK, backend.GetMetaData(metadata));
    EXPECT_EQ((FieldMap{{"key_count", "2"}}), metadata);
    EXPECT_EQ(EC_OK, backend.DeleteMetaData());
    EXPECT_EQ(EC_NOENT, backend.GetMetaData(metadata));
}
TEST_F(MetaRocksBackendTest, MultipleQueuesKeepDuplicateKeyFieldOrderAndOriginalResultPositions) {
    for (const size_t lanes : {2u, 4u}) {
        SCOPED_TRACE(lanes);
        const auto path = root + "/lanes-" + std::to_string(lanes);
        MetaRocksBackend backend;
        ASSERT_EQ(EC_OK, backend.Init("instance", Config(path, "&async_queue_count=" + std::to_string(lanes))));
        ASSERT_EQ(EC_OK, backend.Open());
        KeyVector keys;
        for (size_t lane = 0; lane < lanes; ++lane) {
            keys.push_back(KeysInLane(lane, 1, lanes)[0]);
        }
        std::reverse(keys.begin(), keys.end());
        const KeyVector repeated{keys[0], keys.back(), keys[0]};
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}),
                  backend.Put(nullptr,
                              repeated,
                              {{}, {}, {}},
                              {{{"BP#old", "first"}}, {{"BP#other", "kept"}}, {{"BP#old", "second"}}}));
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOSPC, EC_OK}),
                  backend.Upsert(nullptr,
                                 repeated,
                                 {{}, {}, {}},
                                 {{{"BP#added", "gone"}}, {{"BP#other", "rejected"}}, {{"BP#added", "last"}}},
                                 {EC_OK, EC_NOSPC, EC_OK}));
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Delete(nullptr, {keys[0]}, {EC_OK}));
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Upsert(nullptr, {keys[0]}, {{}}, {{{"BP#fresh", "only"}}}));
        PropertyMapVector expected;
        for (auto key : keys) {
            if (key == keys[0]) {
                expected.push_back({{"BP#fresh", "only"}});
            } else if (key == keys.back()) {
                expected.push_back({{"BP#other", "kept"}});
            } else {
                ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
                          backend.Put(nullptr, {key}, {{}}, {{{"BP#lane", std::to_string(HashKey(key) % lanes)}}}));
                expected.push_back({{"BP#lane", std::to_string(HashKey(key) % lanes)}});
            }
        }
        ASSERT_TRUE(backend.SyncAll());
        ASSERT_EQ(EC_OK, backend.Close());
        ASSERT_EQ(EC_OK, backend.Open());
        PropertyMapVector actual;
        ASSERT_EQ(
            std::vector<ErrorCode>(keys.size(), EC_OK),
            backend.GetProperties(nullptr, keys, {"BP#old", "BP#added", "BP#fresh", "BP#other", "BP#lane"}, actual));
        EXPECT_EQ(expected, actual);
    }
}

TEST_F(MetaRocksBackendTest, EachQueueUsesTheFullConfiguredKeyCapacity) {
    for (const size_t lanes : {1u, 2u, 4u}) {
        SCOPED_TRACE(lanes);
        MetaRocksBackend backend;
        ASSERT_EQ(EC_OK,
                  backend.Init("instance",
                               Config(root + "/" + std::to_string(lanes),
                                      "&async_queue_count=" + std::to_string(lanes) + "&async_max_size=3")));
        ASSERT_EQ(EC_OK, backend.Open());
        const auto gate = std::make_shared<Gate>();
        ReleaseOnExit release{gate};
        for (size_t lane = 0; lane < lanes; ++lane) {
            backend.SetBeforeWriteHookForTesting(lane, [gate] { return gate->Wait(); });
        }
        KeyVector accepted, rejected;
        for (size_t lane = 0; lane < lanes; ++lane) {
            const auto keys = KeysInLane(lane, 4, lanes);
            const KeyVector batch(keys.begin(), keys.begin() + 3);
            ASSERT_EQ(
                std::vector<ErrorCode>(3, EC_OK),
                backend.Put(nullptr, batch, CacheLocationMapVector(3), PropertyMapVector(3, {{"BP#value", "kept"}})));
            ASSERT_TRUE(gate->Entered());
            EXPECT_EQ((std::vector<ErrorCode>{EC_OUT_OF_LIMIT}),
                      backend.Put(nullptr, {keys.back()}, {{}}, {{{"BP#value", "rejected"}}}));
            accepted.insert(accepted.end(), batch.begin(), batch.end());
            rejected.push_back(keys.back());
        }
        const auto stats = backend.GetAsyncWriteStats();
        EXPECT_EQ(3, stats.max_async_queue_size);
        EXPECT_EQ(3, stats.avg_async_queue_size);
        gate->Release();
        ASSERT_TRUE(backend.SyncAll());
        ASSERT_EQ(EC_OK, backend.Close());
        ASSERT_EQ(EC_OK, backend.Open());
        PropertyMapVector properties;
        ASSERT_EQ(std::vector<ErrorCode>(accepted.size(), EC_OK),
                  backend.GetProperties(nullptr, accepted, {"BP#value"}, properties));
        EXPECT_EQ(PropertyMapVector(accepted.size(), {{"BP#value", "kept"}}), properties);
        std::vector<bool> exists;
        ASSERT_EQ(std::vector<ErrorCode>(rejected.size(), EC_OK), backend.Exists(nullptr, rejected, exists));
        EXPECT_EQ(std::vector<bool>(rejected.size(), false), exists);
    }
}

TEST_F(MetaRocksBackendTest, FullQueueDropsItsBackupWhileAnotherQueueKeepsMakingProgress) {
    auto config = Config(root, "&async_queue_count=2&async_max_size=1");
    config->SetMemoryPrimary(true);
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", config));
    ASSERT_EQ(EC_OK, backend.Open());
    const auto busy = KeysInLane(1, 2, 2);
    const auto free = KeysInLane(0, 1, 2).front();
    const auto gate = std::make_shared<Gate>();
    ReleaseOnExit release{gate};
    backend.SetBeforeWriteHookForTesting(1, [gate] { return gate->Wait(); });
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Put(nullptr, {busy[0]}, {{}}, {{{"BP#value", "first"}}}));
    ASSERT_TRUE(gate->Entered());
    auto progressed = std::make_shared<std::promise<void>>();
    auto progress = progressed->get_future();
    backend.SetBeforeWriteHookForTesting(0, [progressed] {
        progressed->set_value();
        return EC_OK;
    });
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_TIMEOUT}),
              backend.Put(
                  nullptr, {free, busy[1]}, {{}, {}}, PropertyMapVector(2, {{"BP#value", "second"}}), {EC_OK, EC_OK}));
    EXPECT_EQ(std::future_status::ready, progress.wait_for(5s));
    EXPECT_EQ(1, backend.GetAsyncWriteStats().dropped_key_count);
    gate->Release();
    ASSERT_TRUE(backend.SyncAll());
    std::vector<bool> exists;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}), backend.Exists(nullptr, {free, busy[0], busy[1]}, exists));
    EXPECT_EQ((std::vector<bool>{true, true, false}), exists);
}

TEST_F(MetaRocksBackendTest, AnotherQueuesIoFailureDoesNotReturnBeforeThisSynchronousWriteFinishes) {
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", Config(root, "&async_queue_count=2&rocksdb_async=false")));
    ASSERT_EQ(EC_OK, backend.Open());
    const auto gate = std::make_shared<Gate>();
    backend.SetBeforeWriteHookForTesting(0, [gate] { return gate->Wait(); });
    backend.SetBeforeWriteHookForTesting(1, [] { return EC_IO_ERROR; });
    auto pending = std::async(std::launch::async, [&] {
        return backend.Put(nullptr, KeysInLane(0, 1, 2), {{}}, {{{"BP#value", "pending"}}});
    });
    ReleaseOnExit release{gate};
    ASSERT_TRUE(gate->Entered());
    EXPECT_EQ((std::vector<ErrorCode>{EC_IO_ERROR}),
              backend.Put(nullptr, KeysInLane(1, 1, 2), {{}}, {{{"BP#value", "failed"}}}));
    EXPECT_FALSE(backend.SyncAll());
    // Global Sync can report the other queue's failure, but this write must
    // not return while its own WAL operation can still complete later.
    EXPECT_EQ(std::future_status::timeout, pending.wait_for(60ms));
    gate->Release();
    ASSERT_EQ(std::future_status::ready, pending.wait_for(5s));
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), pending.get());
    EXPECT_EQ(EC_IO_ERROR, backend.Close());
}

TEST_F(MetaRocksBackendTest, FailureInOneWriterWakesWaitersForEveryQueue) {
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", Config(root, "&async_queue_count=2")));
    ASSERT_EQ(EC_OK, backend.Open());
    std::future<bool> sync;
    const auto failed = std::make_shared<Gate>();
    const auto blocked = std::make_shared<Gate>();
    ReleaseOnExit release_failed{failed};
    ReleaseOnExit release_blocked{blocked};
    backend.SetBeforeWriteHookForTesting(1, [failed] {
        failed->Wait();
        return EC_IO_ERROR;
    });
    // SyncAll waits for lane zero first; lane one's failure must wake it.
    backend.SetBeforeWriteHookForTesting(0, [blocked] { return blocked->Wait(); });
    for (size_t lane = 0; lane < 2; ++lane) {
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
                  backend.Put(nullptr, KeysInLane(lane, 1, 2), {{}}, {{{"BP#v", "v"}}}));
    }
    ASSERT_TRUE(failed->Entered());
    ASSERT_TRUE(blocked->Entered());
    sync = std::async(std::launch::async, [&] { return backend.SyncAll(); });
    failed->Release();
    const auto state = sync.wait_for(1s);
    blocked->Release();
    ASSERT_EQ(std::future_status::ready, state);
    EXPECT_FALSE(sync.get());
    EXPECT_EQ((std::vector<ErrorCode>{EC_IO_ERROR}),
              backend.Put(nullptr, KeysInLane(0, 1, 2), {{}}, {{{"BP#v", "rejected"}}}));
    EXPECT_EQ(EC_IO_ERROR, backend.PutMetaData({{"key_count", "1"}}));
    EXPECT_EQ(EC_IO_ERROR, backend.Close());
}

TEST_F(MetaRocksBackendTest, QueueCountAndCapacityParametersMustBeValid) {
    for (const auto *parameters : {"&async_queue_count=0",
                                   "&async_queue_count=2049",
                                   "&async_queue_count=bad",
                                   "&async_queue_count=4&async_max_size=0"}) {
        SCOPED_TRACE(parameters);
        MetaRocksBackend backend;
        EXPECT_EQ(EC_BADARGS, backend.Init("instance", Config(root, parameters)));
    }
}

TEST_F(MetaRocksBackendTest, SingleQueuePreservesLegacyFormatAndMultipleQueuesUpgradeWithoutMovingKeys) {
    {
        MetaRocksBackend backend;
        ASSERT_EQ(EC_OK, backend.Init("instance", Config(root, "&async_queue_count=1")));
        ASSERT_EQ(EC_OK, backend.Open());
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Put(nullptr, {9}, {{}}, {{{"BP#v", "legacy"}}}));
        ASSERT_TRUE(backend.SyncAll());
        ASSERT_EQ(EC_OK, backend.Close());
    }
    EXPECT_EQ((FieldMap{{"F", "kvcm-fieldmap-v1"}, {"S", "1"}}), DatabaseFields(root, {"F", "S", "Q", "S/0"}));
    for (const size_t lanes : {2u, 4u, 1u}) {
        SCOPED_TRACE(lanes);
        MetaRocksBackend backend;
        ASSERT_EQ(EC_OK, backend.Init("instance", Config(root, "&async_queue_count=" + std::to_string(lanes))));
        ASSERT_EQ(EC_OK, backend.Open());
        PropertyMapVector found;
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.GetProperties(nullptr, {9}, {"BP#v"}, found));
        EXPECT_EQ((PropertyMap{{"BP#v", "legacy"}}), found[0]);
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Upsert(nullptr, {9}, {{}}, {{{"BP#v", "legacy"}}}));
        ASSERT_TRUE(backend.SyncAll());
        ASSERT_EQ(EC_OK, backend.Close());
        const auto metadata = DatabaseFields(root, {"F", "Q", "S", "S/0", "S/1", "S/2", "S/3"});
        FieldMap expected{{"F", "kvcm-fieldmap-v2"}, {"Q", std::to_string(lanes)}};
        for (size_t lane = 0; lane < lanes; ++lane) {
            expected["S/" + std::to_string(lane)] = HashKey(9) % lanes == lane ? "1" : "0";
        }
        EXPECT_EQ(expected, metadata);
    }
}

TEST_F(MetaRocksBackendTest, MultiQueueRestartRejectsDamagedQueueCountAndSequenceMarkers) {
    const std::vector<FieldMap> invalid{{{"Q", "not-a-count"}},
                                        {{"Q", "0"}},
                                        {{"Q", "2049"}},
                                        {{"S/1", "bad"}},
                                        {{"S/1", "-1"}},
                                        {{"S/1", "18446744073709551616"}}};
    for (size_t i = 0; i < invalid.size() + 2; ++i) {
        SCOPED_TRACE(i);
        const auto path = root + "/corrupt-" + std::to_string(i);
        {
            MetaRocksBackend backend;
            ASSERT_EQ(EC_OK, backend.Init("instance", Config(path, "&async_queue_count=2")));
            ASSERT_EQ(EC_OK, backend.Open());
            ASSERT_EQ(EC_OK, backend.Close());
        }
        if (i >= invalid.size()) {
            ASSERT_NO_FATAL_FAILURE(ChangeDatabaseFields(path, {}, {i == invalid.size() ? "S/1" : "Q"}));
        } else {
            ASSERT_NO_FATAL_FAILURE(ChangeDatabaseFields(path, invalid[i]));
        }
        MetaRocksBackend reopened;
        ASSERT_EQ(EC_OK, reopened.Init("instance", Config(path, "&async_queue_count=4")));
        EXPECT_EQ(EC_CORRUPTION, reopened.Open());
    }
}

TEST_F(MetaRocksBackendTest, InstancePathsPreserveShortNamesAndHashLongByteIdentifiers) {
    const std::string boundary(123, 'a');
    const std::string first(124, 'a');
    const std::string second(124, 'b');
    std::string boundary_directory = "instance-";
    for (size_t i = 0; i < boundary.size(); ++i) {
        boundary_directory += "61";
    }
    const std::vector<std::pair<std::string, std::string>> ids{
        {boundary, boundary_directory},
        {first, "instance-sha256-9c1ed60a6337af7d1659339ef95dccb7c91a55b9eaab349341a7f97198eee519"},
        {second, "instance-sha256-f26c32691b6e2d32aa83604d5c94e8bb1901116e0a9cc389287a536b87edd152"}};
    for (size_t i = 0; i < ids.size(); ++i) {
        MetaRocksBackend backend;
        ASSERT_EQ(EC_OK, backend.Init(ids[i].first, Config(root)));
        ASSERT_EQ(EC_OK, backend.Open());
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
                  backend.Put(nullptr, {7}, {{}}, {{{"BP#identity", std::to_string(i)}}}));
        ASSERT_TRUE(backend.SyncAll());
        ASSERT_EQ(EC_OK, backend.Close());
        const auto &directory = ids[i].second;
        EXPECT_EQ(i == 0 ? 255u : 80u, directory.size());
        EXPECT_TRUE(std::filesystem::is_directory(std::filesystem::path(root) / directory));
    }
    for (size_t i = 0; i < ids.size(); ++i) {
        MetaRocksBackend backend;
        ASSERT_EQ(EC_OK, backend.Init(ids[i].first, Config(root)));
        ASSERT_EQ(EC_OK, backend.Open());
        PropertyMapVector properties;
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.GetProperties(nullptr, {7}, {"BP#identity"}, properties));
        EXPECT_EQ(std::to_string(i), properties[0].at("BP#identity"));
    }
}

TEST_F(MetaRocksBackendTest, UnicodeInstancePathsUseByteLengthAndKeepStoredIdentityChecks) {
    std::string short_id, long_id;
    for (size_t i = 0; i < 41; ++i) {
        short_id += "\xe7\xa7\x9f";
    }
    long_id = short_id + "\xe7\xa7\x9f";
    ASSERT_EQ(123u, short_id.size());
    ASSERT_EQ(126u, long_id.size());
    for (const auto &id : {short_id, long_id}) {
        MetaRocksBackend backend;
        ASSERT_EQ(EC_OK, backend.Init(id, Config(root)));
        ASSERT_EQ(EC_OK, backend.Open());
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Put(nullptr, {8}, {{}}, {{{"BP#id", id}}}));
        ASSERT_TRUE(backend.SyncAll());
        ASSERT_EQ(EC_OK, backend.Close());
        ASSERT_EQ(EC_OK, backend.Open());
        PropertyMapVector properties;
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.GetProperties(nullptr, {8}, {"BP#id"}, properties));
        EXPECT_EQ(id, properties[0].at("BP#id"));
        ASSERT_EQ(EC_OK, backend.Close());
    }
    std::filesystem::path long_path;
    for (const auto &entry : std::filesystem::directory_iterator(root)) {
        if (entry.path().filename().string().find("instance-sha256-") == 0) {
            long_path = entry.path();
        }
    }
    ASSERT_FALSE(long_path.empty());
    rocksdb::Options options;
    options.merge_operator = rocks_meta_detail::CreateFieldMergeOperator();
    rocksdb::DB *raw = nullptr;
    ASSERT_TRUE(rocksdb::DB::Open(options, long_path.string(), &raw).ok());
    std::unique_ptr<rocksdb::DB> database(raw);
    rocksdb::WriteOptions write;
    write.sync = true;
    ASSERT_TRUE(database->Put(write, "I", short_id).ok());
    database.reset();
    MetaRocksBackend mismatched;
    ASSERT_EQ(EC_OK, mismatched.Init(long_id, Config(root)));
    EXPECT_EQ(EC_BADARGS, mismatched.Open());
}

} // namespace
} // namespace kv_cache_manager
