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
bool WaitForQueueToDrain(MetaRocksBackend &backend) {
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    do {
        if (backend.GetAsyncWriteStats().max_async_queue_size == 0) {
            return true;
        }
        std::this_thread::sleep_for(1ms);
    } while (std::chrono::steady_clock::now() < deadline);
    return false;
}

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

TEST_F(MetaRocksBackendTest, CloseRetainsDataWhileRetireRemovesOnlyItsInstanceDirectory) {
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", Config(root)));
    ASSERT_EQ(EC_OK, backend.Open());
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, backend.Put(nullptr, {7}, {{}}, {{{"BP#value", "kept"}}}));
    ASSERT_TRUE(backend.SyncAll());
    const auto path = std::filesystem::path(root) / "instance-696e7374616e6365";
    ASSERT_EQ(EC_OK, backend.Close());
    EXPECT_TRUE(std::filesystem::exists(path / "CURRENT"));
    ASSERT_EQ(EC_OK, backend.Open());
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, backend.Get(nullptr, {7}, locations, properties));
    EXPECT_EQ("kept", properties[0].at("BP#value"));

    MetaRocksBackend neighbor;
    ASSERT_EQ(EC_OK, neighbor.Init("neighbor", Config(root)));
    ASSERT_EQ(EC_OK, neighbor.Open());
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, neighbor.Put(nullptr, {7}, {{}}, {{{"BP#value", "other"}}}));
    ASSERT_TRUE(neighbor.SyncAll());

    ASSERT_EQ(EC_OK, backend.Retire());
    EXPECT_FALSE(std::filesystem::exists(path));
    EXPECT_TRUE(std::filesystem::is_directory(root));
    EXPECT_EQ(EC_OK, backend.Retire());
    EXPECT_EQ(EC_ERROR, backend.Open());
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, neighbor.Get(nullptr, {7}, locations, properties));
    EXPECT_EQ("other", properties[0].at("BP#value"));
}

TEST_F(MetaRocksBackendTest, RetireRetainsTheDatabaseWhenItsWriteBarrierFails) {
    {
        MetaRocksBackend stored;
        ASSERT_EQ(EC_OK, stored.Init("instance", Config(root)));
        ASSERT_EQ(EC_OK, stored.Open());
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, stored.Put(nullptr, {7}, {{}}, {{{"BP#value", "kept"}}}));
        ASSERT_TRUE(stored.SyncAll());
    }
    auto config = Config(root);
    config->SetStorageUri("rocksdb://" + root + "?async_sync_timeout_ms=100");
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", config));
    ASSERT_EQ(EC_OK, backend.Open());
    std::unique_ptr<MetaWriteReservation> pending;
    ASSERT_EQ(EC_OK,
              backend.ReserveStrictWrite(MetaWriteKind::kDelete, nullptr, {7}, nullptr, nullptr, nullptr, &pending));
    ASSERT_NE(nullptr, pending);
    EXPECT_EQ(EC_ERROR, backend.Retire());
    EXPECT_EQ(EC_OK, backend.GetHealth());
    EXPECT_TRUE(std::filesystem::exists(root + "/instance-696e7374616e6365/CURRENT"));
    pending.reset();
    ASSERT_EQ(EC_OK, backend.Close());

    MetaRocksBackend reopened;
    ASSERT_EQ(EC_OK, reopened.Init("instance", Config(root)));
    ASSERT_EQ(EC_OK, reopened.Open());
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, reopened.Get(nullptr, {7}, locations, properties));
    EXPECT_EQ("kept", properties[0].at("BP#value"));
    EXPECT_EQ(EC_OK, reopened.Retire());
}

TEST_F(MetaRocksBackendTest, RetireRetriesCleanupAndRespectsAnOpenDatabaseLock) {
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", Config(root)));
    ASSERT_EQ(EC_OK, backend.Open());
    const auto path = std::filesystem::path(root) / "instance-696e7374616e6365";
    const auto marker = path / "operator-marker";
    ASSERT_TRUE(std::filesystem::create_directory(marker));
    EXPECT_EQ(EC_IO_ERROR, backend.Retire());
    EXPECT_TRUE(std::filesystem::is_directory(marker));
    EXPECT_EQ(EC_ERROR, backend.Open());

    rocksdb::Options options;
    options.create_if_missing = true;
    options.merge_operator = rocks_meta_detail::CreateFieldMergeOperator();
    rocksdb::DB *raw = nullptr;
    const auto status = rocksdb::DB::Open(options, path.string(), &raw);
    std::unique_ptr<rocksdb::DB> other(raw);
    ASSERT_TRUE(status.ok()) << status.ToString();
    ASSERT_TRUE(other->Put(rocksdb::WriteOptions{}, "held", "value").ok());
    ASSERT_TRUE(std::filesystem::remove(marker));

    EXPECT_EQ(EC_IO_ERROR, backend.Retire());
    std::string value;
    ASSERT_TRUE(other->Get(rocksdb::ReadOptions{}, "held", &value).ok());
    EXPECT_EQ("value", value);
    EXPECT_TRUE(std::filesystem::exists(path / "CURRENT"));
    other.reset();
    EXPECT_EQ(EC_OK, backend.Retire());
    EXPECT_FALSE(std::filesystem::exists(path));
}

TEST_F(MetaRocksBackendTest, PublishedJobsShareWalCommitAndKeepSameKeyOrder) {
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

TEST_F(MetaRocksBackendTest, InternalJobLimitBoundsEachWalGroup) {
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", Config(root)));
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
    for (int value = 0; value < 129; ++value) {
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
                  backend.Upsert(nullptr, {1}, {{}}, {{{"BP#field", std::to_string(value)}}}));
    }
    gate->Release();
    ASSERT_TRUE(backend.SyncAll());
    EXPECT_EQ(4u, writes->load());
    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.GetProperties(nullptr, {1}, {"BP#field"}, properties));
    EXPECT_EQ("128", properties[0].at("BP#field"));
}

TEST_F(MetaRocksBackendTest, GroupCommitNeverOvertakesAnUnpublishedReservation) {
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", Config(root)));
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
    const CacheLocationMapVector locations{{}};
    const PropertyMapVector properties{{{"BP#field", "middle"}}};
    std::unique_ptr<MetaWriteReservation> unpublished;
    ASSERT_EQ(
        EC_OK,
        backend.ReserveWrite(MetaWriteKind::kUpsert, nullptr, {1}, &locations, &properties, nullptr, &unpublished));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Upsert(nullptr, {1}, {{}}, {{{"BP#field", "last"}}}));
    auto sync = std::async(std::launch::async, [&] { return backend.SyncAll(); });
    gate->Release();
    int64_t flushed = 0;
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    do {
        flushed += backend.GetAsyncWriteStats().flush_key_count;
        if (flushed != 0) {
            break;
        }
        std::this_thread::sleep_for(1ms);
    } while (std::chrono::steady_clock::now() < deadline);
    EXPECT_EQ(1, flushed);
    EXPECT_EQ(std::future_status::timeout, sync.wait_for(20ms));
    EXPECT_EQ(1u, writes->load());
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), unpublished->Publish({EC_OK}));
    unpublished.reset();
    ASSERT_EQ(std::future_status::ready, sync.wait_for(5s));
    EXPECT_TRUE(sync.get());
    EXPECT_EQ(2u, writes->load());
    PropertyMapVector found;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.GetProperties(nullptr, {1}, {"BP#field"}, found));
    EXPECT_EQ("last", found[0].at("BP#field"));
}

TEST_F(MetaRocksBackendTest, DropPolicyRequiresAsyncMemoryPrimaryAndValidLimits) {
    for (const auto *parameter : {"&async_max_size=0",
                                  "&async_max_size=-1",
                                  "&async_max_size=4294967297",
                                  "&async_max_batch=0",
                                  "&async_max_batch=bad",
                                  "&async_sync_timeout_ms=0",
                                  "&async_sync_timeout_ms=bad",
                                  "&rocksdb_drop_on_queue_full=invalid",
                                  "&rocksdb_drop_on_queue_full=true"}) {
        SCOPED_TRACE(parameter);
        MetaRocksBackend backend;
        EXPECT_EQ(EC_BADARGS, backend.Init("instance", Config(root, parameter)));
    }
    MetaRocksBackend sync;
    auto config = Config(root, "&rocksdb_drop_on_queue_full=true&rocksdb_async=false");
    config->SetMemoryPrimary(true);
    EXPECT_EQ(EC_BADARGS, sync.Init("sync", config));
    MetaRocksBackend asynchronous;
    config = Config(root, "&rocksdb_drop_on_queue_full=true");
    config->SetMemoryPrimary(true);
    EXPECT_EQ(EC_OK, asynchronous.Init("async", config));
    MetaRocksBackend strict;
    EXPECT_EQ(EC_OK, strict.Init("strict", Config(root, "&rocksdb_drop_on_queue_full=false&rocksdb_async=false")));
}

TEST_F(MetaRocksBackendTest, DefaultAdmissionStaysStrictOutsideAsyncMemoryPrimary) {
    struct Mode {
        const char *name;
        bool memory_primary;
        const char *parameters;
    };
    const Mode modes[]{{"persistent", false, ""},
                       {"sync-memory-primary", true, "&rocksdb_async=false"},
                       {"sync-persistent", false, "&rocksdb_async=false"}};
    const CacheLocationMapVector locations{{}};
    const PropertyMapVector properties{{{"BP#field", "value"}}};
    for (const auto &mode : modes) {
        SCOPED_TRACE(mode.name);
        auto config = Config(root, std::string("&async_max_size=1") + mode.parameters);
        config->SetMemoryPrimary(mode.memory_primary);
        MetaRocksBackend backend;
        ASSERT_EQ(EC_OK, backend.Init(mode.name, config));
        ASSERT_EQ(EC_OK, backend.Open());
        std::unique_ptr<MetaWriteReservation> pending, rejected;
        ASSERT_EQ(EC_OK,
                  backend.ReserveWrite(MetaWriteKind::kPut, nullptr, {1}, &locations, &properties, nullptr, &pending));
        EXPECT_EQ(EC_OUT_OF_LIMIT,
                  backend.ReserveWrite(MetaWriteKind::kPut, nullptr, {2}, &locations, &properties, nullptr, &rejected));
        EXPECT_FALSE(rejected);
        EXPECT_EQ(0, backend.GetAsyncWriteStats().dropped_key_count);
        pending.reset();
        EXPECT_TRUE(backend.SyncAll());
    }
}

TEST_F(MetaRocksBackendTest, KeyCapacityIncludesInFlightEntriesAndIsReleasedAfterWrite) {
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", Config(root, "&async_max_size=2")));
    ASSERT_EQ(EC_OK, backend.Open());
    const auto gate = std::make_shared<Gate>();
    ReleaseOnExit release{gate};
    backend.SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), backend.Put(nullptr, {1, 2}, {{}, {}}, {{}, {}}));
    ASSERT_TRUE(gate->Entered());
    EXPECT_EQ(2, backend.GetAsyncWriteStats().max_async_queue_size);
    const CacheLocationMapVector locations{{}};
    const PropertyMapVector properties{{}};
    std::unique_ptr<MetaWriteReservation> rejected;
    EXPECT_EQ(EC_OUT_OF_LIMIT,
              backend.ReserveWrite(MetaWriteKind::kPut, nullptr, {3}, &locations, &properties, nullptr, &rejected));
    EXPECT_FALSE(rejected);
    EXPECT_EQ(EC_OUT_OF_LIMIT, backend.PutMetaData({{"key_count", "2"}}));
    EXPECT_EQ(2, backend.GetAsyncWriteStats().max_async_queue_size);
    gate->Release();
    ASSERT_TRUE(backend.SyncAll());
    EXPECT_EQ(0, backend.GetAsyncWriteStats().max_async_queue_size);
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), backend.Put(nullptr, {3, 4}, {{}, {}}, {{}, {}}));
    EXPECT_TRUE(backend.SyncAll());
    EXPECT_EQ(0, backend.GetAsyncWriteStats().max_async_queue_size);
}

TEST_F(MetaRocksBackendTest, MetadataAndEmptyJobsConsumeOneQueueKeyEach) {
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", Config(root, "&async_max_size=1")));
    ASSERT_EQ(EC_OK, backend.Open());
    const auto gate = std::make_shared<Gate>();
    ReleaseOnExit release{gate};
    backend.SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });
    ASSERT_EQ(EC_OK, backend.PutMetaData({{"key_count", "1"}}));
    ASSERT_TRUE(gate->Entered());
    EXPECT_EQ(1, backend.GetAsyncWriteStats().max_async_queue_size);
    const CacheLocationMapVector locations;
    const PropertyMapVector properties;
    std::unique_ptr<MetaWriteReservation> empty;
    EXPECT_EQ(EC_OUT_OF_LIMIT,
              backend.ReserveWrite(MetaWriteKind::kPut, nullptr, {}, &locations, &properties, nullptr, &empty));
    gate->Release();
    ASSERT_TRUE(backend.SyncAll());
    ASSERT_EQ(EC_OK, backend.ReserveWrite(MetaWriteKind::kPut, nullptr, {}, &locations, &properties, nullptr, &empty));
    EXPECT_EQ(1, backend.GetAsyncWriteStats().max_async_queue_size);
    EXPECT_EQ(EC_OUT_OF_LIMIT, backend.PutMetaData({{"key_count", "1"}}));
    empty.reset();
    EXPECT_TRUE(backend.SyncAll());
    EXPECT_EQ(0, backend.GetAsyncWriteStats().max_async_queue_size);
}

TEST_F(MetaRocksBackendTest, DefaultQueueAccepts102400KeysAcrossMoreThan1024Jobs) {
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", Config(root)));
    ASSERT_EQ(EC_OK, backend.Open());
    KeyVector keys(100000, 1);
    CacheLocationMapVector bulk_locations(keys.size());
    PropertyMapVector bulk_properties(keys.size());
    std::vector<std::unique_ptr<MetaWriteReservation>> reserved;
    reserved.reserve(2401);
    std::unique_ptr<MetaWriteReservation> next;
    ASSERT_EQ(
        EC_OK,
        backend.ReserveWrite(MetaWriteKind::kPut, nullptr, keys, &bulk_locations, &bulk_properties, nullptr, &next));
    reserved.push_back(std::move(next));
    const CacheLocationMapVector locations{{}};
    const PropertyMapVector properties{{}};
    for (int i = 0; i < 2400; ++i) {
        ASSERT_EQ(EC_OK,
                  backend.ReserveWrite(MetaWriteKind::kPut, nullptr, {2}, &locations, &properties, nullptr, &next));
        reserved.push_back(std::move(next));
    }
    const auto stats = backend.GetAsyncWriteStats();
    EXPECT_EQ(102400, stats.max_async_queue_size);
    EXPECT_EQ(102400, stats.avg_async_queue_size);
    EXPECT_EQ(EC_OUT_OF_LIMIT,
              backend.ReserveWrite(MetaWriteKind::kPut, nullptr, {3}, &locations, &properties, nullptr, &next));
    EXPECT_FALSE(next);
    reserved.clear();
    EXPECT_TRUE(backend.SyncAll());
    EXPECT_EQ(0, backend.GetAsyncWriteStats().max_async_queue_size);
}

TEST_F(MetaRocksBackendTest, RemovedParametersAreRejectedEvenWhenSharedValuesMatch) {
    for (const auto *parameter : {"&rocksdb_path=/tmp/removed-path",
                                  "&rocksdb_queue_items=1",
                                  "&rocksdb_sync_timeout_ms=2000",
                                  "&rocksdb_max_batch_keys=204800",
                                  "&rocksdb_max_batch_jobs=64",
                                  "&rocksdb_max_batch_bytes=16777216",
                                  "&rocksdb_queue_items=1&async_max_size=1",
                                  "&rocksdb_max_batch_keys=2&async_max_batch=2",
                                  "&rocksdb_sync_timeout_ms=2000&async_sync_timeout_ms=2000"}) {
        SCOPED_TRACE(parameter);
        MetaRocksBackend backend;
        EXPECT_EQ(EC_BADARGS, backend.Init("instance", Config(root, parameter)));
    }
}

TEST_F(MetaRocksBackendTest, SharedSyncTimeoutHonorsTheQueuedPrefixBarrier) {
    auto config = std::make_shared<MetaStorageBackendConfig>("rocksdb");
    config->SetStorageUri("rocksdb://" + root + "?async_sync_timeout_ms=20");
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", config));
    ASSERT_EQ(EC_OK, backend.Open());
    const CacheLocationMapVector locations{{}};
    const PropertyMapVector properties{{}};
    std::unique_ptr<MetaWriteReservation> pending;
    ASSERT_EQ(EC_OK,
              backend.ReserveWrite(MetaWriteKind::kPut, nullptr, {1}, &locations, &properties, nullptr, &pending));
    auto sync = std::async(std::launch::async, [&] { return backend.SyncAll(); });
    const auto status = sync.wait_for(5s);
    pending.reset();
    ASSERT_EQ(std::future_status::ready, status);
    EXPECT_FALSE(sync.get());
    ASSERT_TRUE(WaitForQueueToDrain(backend));
    EXPECT_TRUE(backend.SyncAll());
}

TEST_F(MetaRocksBackendTest, SynchronousPublicationTimeoutCanCompleteWithoutBackendFailure) {
    auto config = std::make_shared<MetaStorageBackendConfig>("rocksdb");
    config->SetStorageUri("rocksdb://" + root + "?rocksdb_async=false&async_sync_timeout_ms=20");
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", config));
    ASSERT_EQ(EC_OK, backend.Open());
    const auto gate = std::make_shared<Gate>();
    ReleaseOnExit release{gate};
    backend.SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });
    const CacheLocationMapVector locations(1);
    const PropertyMapVector properties{{{"BP#field", "value"}}};
    std::unique_ptr<MetaWriteReservation> reservation;
    ASSERT_EQ(
        EC_OK,
        backend.ReserveWrite(MetaWriteKind::kUpsert, nullptr, {1}, &locations, &properties, nullptr, &reservation));
    auto published = std::async(std::launch::async, [&] { return reservation->Publish({EC_OK}); });
    const bool entered = gate->Entered();
    const auto status = published.wait_for(5s);
    EXPECT_EQ(EC_OK, backend.GetHealth());
    gate->Release();
    ASSERT_TRUE(entered);
    ASSERT_EQ(std::future_status::ready, status);
    EXPECT_EQ((std::vector<ErrorCode>{EC_TIMEOUT}), published.get());
    ASSERT_TRUE(WaitForQueueToDrain(backend));
    ASSERT_TRUE(backend.SyncAll());
    PropertyMapVector restored;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.GetProperties(nullptr, {1}, {"BP#field"}, restored));
    ASSERT_EQ(1, restored.size());
    EXPECT_EQ("value", restored[0].at("BP#field"));
    EXPECT_EQ(EC_OK, backend.GetHealth());
}

TEST_F(MetaRocksBackendTest, DefaultDropPreservesLocalResultsAndDoesNotAllocateASequence) {
    const auto config = Config(root, "&async_max_size=1");
    config->SetMemoryPrimary(true);
    {
        MetaRocksBackend backend;
        ASSERT_EQ(EC_OK, backend.Init("instance", config));
        ASSERT_EQ(EC_OK, backend.Open());
        const auto gate = std::make_shared<Gate>();
        ReleaseOnExit release{gate};
        backend.SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Put(nullptr, {1}, {{}}, {{{"BP#field", "first"}}}));
        ASSERT_TRUE(gate->Entered());
        const CacheLocationMapVector locations(3);
        const PropertyMapVector properties{
            {{"BP#field", "dropped"}}, {{"BP#field", "rejected"}}, {{"BP#field", "timed-out"}}};
        std::unique_ptr<MetaWriteReservation> dropped;
        ASSERT_EQ(
            EC_OK,
            backend.ReserveWrite(MetaWriteKind::kPut, nullptr, {2, 3, 4}, &locations, &properties, nullptr, &dropped));
        ASSERT_TRUE(dropped);
        EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOSPC, EC_TIMEOUT}),
                  dropped->Publish({EC_OK, EC_NOSPC, EC_TIMEOUT}));
        const auto stats = backend.GetAsyncWriteStats();
        EXPECT_EQ(1, stats.dropped_key_count);
        EXPECT_EQ(1, stats.max_async_queue_size);
        EXPECT_EQ(0, stats.pipeline_error_count);
        EXPECT_EQ(0, backend.GetAsyncWriteStats().dropped_key_count);
        EXPECT_EQ(EC_OK, backend.GetHealth());
        gate->Release();
        ASSERT_TRUE(WaitForQueueToDrain(backend));
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Upsert(nullptr, {5}, {{}}, {{{"BP#field", "later"}}}));
        ASSERT_TRUE(WaitForQueueToDrain(backend));
        EXPECT_FALSE(backend.Sync({5}));
        EXPECT_FALSE(backend.SyncAll());
        EXPECT_EQ(EC_OK, backend.GetHealth());
        EXPECT_EQ(EC_OK, backend.Close());
        EXPECT_EQ(EC_OK, backend.Open());
        EXPECT_FALSE(backend.SyncAll());
        EXPECT_EQ(EC_OK, backend.Close());
    }
    rocksdb::Options options;
    options.merge_operator = rocks_meta_detail::CreateFieldMergeOperator();
    rocksdb::DB *raw = nullptr;
    ASSERT_TRUE(rocksdb::DB::Open(options, root + "/instance-696e7374616e6365", &raw).ok());
    std::unique_ptr<rocksdb::DB> database(raw);
    std::string sequence;
    ASSERT_TRUE(database->Get(rocksdb::ReadOptions{}, "S", &sequence).ok());
    EXPECT_EQ("2", sequence);
    database.reset();
    MetaRocksBackend recovered;
    ASSERT_EQ(EC_OK, recovered.Init("instance", config));
    ASSERT_EQ(EC_OK, recovered.Open());
    ASSERT_TRUE(recovered.SyncAll());
    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT, EC_NOENT, EC_NOENT, EC_OK}),
              recovered.GetProperties(nullptr, {1, 2, 3, 4, 5}, {"BP#field"}, properties));
    EXPECT_EQ("first", properties[0].at("BP#field"));
    EXPECT_EQ("later", properties[4].at("BP#field"));
}

TEST_F(MetaRocksBackendTest, RejectedAndAbandonedLocalWritesDoNotReportDrops) {
    MetaRocksBackend backend;
    const auto config = Config(root, "&async_max_size=1");
    config->SetMemoryPrimary(true);
    ASSERT_EQ(EC_OK, backend.Init("instance", config));
    ASSERT_EQ(EC_OK, backend.Open());
    const auto gate = std::make_shared<Gate>();
    ReleaseOnExit release{gate};
    backend.SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Put(nullptr, {1}, {{}}, {{{"BP#field", "kept"}}}));
    ASSERT_TRUE(gate->Entered());
    const CacheLocationMapVector locations{{}};
    const PropertyMapVector properties{{{"BP#field", "rejected"}}};
    std::unique_ptr<MetaWriteReservation> dropped;
    ASSERT_EQ(EC_OK,
              backend.ReserveWrite(MetaWriteKind::kUpsert, nullptr, {2}, &locations, &properties, nullptr, &dropped));
    dropped.reset();
    EXPECT_EQ(0, backend.GetAsyncWriteStats().dropped_key_count);
    ASSERT_EQ(EC_OK,
              backend.ReserveWrite(MetaWriteKind::kUpsert, nullptr, {2}, &locations, &properties, nullptr, &dropped));
    EXPECT_EQ((std::vector<ErrorCode>{EC_NOSPC}), dropped->Publish({EC_NOSPC}));
    EXPECT_EQ(0, backend.GetAsyncWriteStats().dropped_key_count);
    gate->Release();
    EXPECT_TRUE(backend.SyncAll());
}

TEST_F(MetaRocksBackendTest, DirectWritesAndMetadataKeepStrictAdmissionWithDropEnabled) {
    MetaRocksBackend backend;
    const auto config = Config(root, "&rocksdb_drop_on_queue_full=true&async_max_size=1");
    config->SetMemoryPrimary(true);
    ASSERT_EQ(EC_OK, backend.Init("instance", config));
    ASSERT_EQ(EC_OK, backend.Open());
    const auto gate = std::make_shared<Gate>();
    ReleaseOnExit release{gate};
    backend.SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Put(nullptr, {1}, {{}}, {{{"BP#field", "kept"}}}));
    ASSERT_TRUE(gate->Entered());
    const auto rejected = std::vector<ErrorCode>{EC_OUT_OF_LIMIT};
    EXPECT_EQ(rejected, backend.Put(nullptr, {2}, {{}}, {{{"BP#field", "value"}}}));
    EXPECT_EQ(rejected, backend.Upsert(nullptr, {2}, {{}}, {{{"BP#field", "value"}}}));
    EXPECT_EQ(rejected, backend.ForceUpsert(nullptr, {2}, {{}}, {{{"BP#field", "value"}}}));
    EXPECT_EQ(rejected, backend.Delete(nullptr, {1}, {EC_OK}));
    EXPECT_EQ(rejected, backend.DeleteLocations(nullptr, {1}, {{"missing"}}, {EC_OK}));
    EXPECT_EQ(EC_OUT_OF_LIMIT, backend.PutMetaData({{"key_count", "1"}}));
    EXPECT_EQ(EC_OUT_OF_LIMIT, backend.DeleteMetaData());
    const CacheLocationMapVector locations(1);
    const PropertyMapVector properties{{{"BP#field", "value"}}};
    const LocationIdsPerKey location_ids{{"missing"}};
    for (const auto kind :
         {MetaWriteKind::kPut, MetaWriteKind::kUpsert, MetaWriteKind::kDelete, MetaWriteKind::kDeleteLocations}) {
        std::unique_ptr<MetaWriteReservation> reservation;
        EXPECT_EQ(EC_OUT_OF_LIMIT,
                  backend.ReserveStrictWrite(kind, nullptr, {2}, &locations, &properties, &location_ids, &reservation));
        EXPECT_FALSE(reservation);
    }
    EXPECT_EQ(0, backend.GetAsyncWriteStats().dropped_key_count);
    gate->Release();
    ASSERT_TRUE(backend.SyncAll());
    std::unique_ptr<MetaWriteReservation> reservation;
    ASSERT_EQ(EC_OK,
              backend.ReserveStrictWrite(
                  MetaWriteKind::kUpsert, nullptr, {2}, &locations, &properties, nullptr, &reservation));
    ASSERT_TRUE(reservation);
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), reservation->Publish({EC_OK}));
    ASSERT_TRUE(backend.SyncAll());
    PropertyMapVector restored;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.GetProperties(nullptr, {2}, {"BP#field"}, restored));
    ASSERT_EQ(1, restored.size());
    EXPECT_EQ("value", restored[0].at("BP#field"));
}

TEST_F(MetaRocksBackendTest, ByteLimitCanDropReservedBackups) {
    MetaRocksBackend backend;
    const auto config = Config(root, "&rocksdb_drop_on_queue_full=true&rocksdb_queue_bytes=4096");
    config->SetMemoryPrimary(true);
    ASSERT_EQ(EC_OK, backend.Init("instance", config));
    ASSERT_EQ(EC_OK, backend.Open());
    const CacheLocationMapVector locations{{}};
    const PropertyMapVector large{{{"BP#field", std::string(8192, 'x')}}};
    std::unique_ptr<MetaWriteReservation> oversized;
    ASSERT_EQ(EC_OK, backend.ReserveWrite(MetaWriteKind::kPut, nullptr, {2}, &locations, &large, nullptr, &oversized));
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), oversized->Publish({EC_OK}));
    EXPECT_EQ(1, backend.GetAsyncWriteStats().dropped_key_count);
    EXPECT_FALSE(backend.SyncAll());
    EXPECT_EQ(EC_OK, backend.GetHealth());
    EXPECT_EQ(EC_OK, backend.Close());
}

TEST_F(MetaRocksBackendTest, DroppedDeleteCanLeaveAnOlderPersistentRecord) {
    const auto config = Config(root, "&rocksdb_drop_on_queue_full=true&async_max_size=1");
    config->SetMemoryPrimary(true);
    {
        MetaRocksBackend backend;
        ASSERT_EQ(EC_OK, backend.Init("instance", config));
        ASSERT_EQ(EC_OK, backend.Open());
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Put(nullptr, {1}, {{}}, {{{"BP#field", "stale"}}}));
        ASSERT_TRUE(backend.SyncAll());
        const auto gate = std::make_shared<Gate>();
        ReleaseOnExit release{gate};
        backend.SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Put(nullptr, {3}, {{}}, {{{"BP#field", "pending"}}}));
        ASSERT_TRUE(gate->Entered());
        std::unique_ptr<MetaWriteReservation> deletion;
        ASSERT_EQ(EC_OK,
                  backend.ReserveWrite(MetaWriteKind::kDelete, nullptr, {1}, nullptr, nullptr, nullptr, &deletion));
        EXPECT_EQ((std::vector<ErrorCode>{EC_NOENT}), deletion->Publish({EC_NOENT}));
        EXPECT_EQ(1, backend.GetAsyncWriteStats().dropped_key_count);
        gate->Release();
        EXPECT_FALSE(backend.SyncAll());
        EXPECT_EQ(EC_OK, backend.Close());
    }
    MetaRocksBackend reopened;
    ASSERT_EQ(EC_OK, reopened.Init("instance", config));
    ASSERT_EQ(EC_OK, reopened.Open());
    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), reopened.GetProperties(nullptr, {1}, {"BP#field"}, properties));
    EXPECT_EQ("stale", properties[0].at("BP#field"));
}

class MetaRocksDropLoggingTest : public MetaRocksBackendTest {
protected:
    void SetUp() override {
        for (const auto level : {Logger::LEVEL_ERROR, Logger::LEVEL_WARN, Logger::LEVEL_INFO, Logger::LEVEL_DEBUG}) {
            if (LoggerBroker::IsLevelEnable(level)) {
                previous_log_level_ = level;
            }
        }
        console_env_ = std::make_unique<ScopedEnv>("KVCM_LOG_TO_CONSOLE", "1");
        LoggerBroker::DestroyLogger();
        ASSERT_TRUE(LoggerBroker::InitLogger(""));
        LoggerBroker::SetLogLevel(Logger::LEVEL_WARN);
    }
    void TearDown() override {
        LoggerBroker::DestroyLogger();
        console_env_.reset();
        if (previous_log_level_ != Logger::LEVEL_UNSET) {
            LoggerBroker::InitLogger("");
            LoggerBroker::SetLogLevel(previous_log_level_);
        }
        MetaRocksBackendTest::TearDown();
    }

private:
    uint32_t previous_log_level_ = Logger::LEVEL_UNSET;
    std::unique_ptr<ScopedEnv> console_env_;
};
class StdoutCapture {
public:
    StdoutCapture() { testing::internal::CaptureStdout(); }
    ~StdoutCapture() {
        if (active_) {
            (void)testing::internal::GetCapturedStdout();
        }
    }
    std::string Stop() {
        active_ = false;
        return testing::internal::GetCapturedStdout();
    }

private:
    bool active_ = true;
};

TEST_F(MetaRocksDropLoggingTest, ActualDropsWarnImmediatelyAndThrottleIndependentlyPerInstance) {
    const auto config = Config(root, "&async_max_size=1");
    config->SetMemoryPrimary(true);
    MetaRocksBackend first, second;
    ASSERT_EQ(EC_OK, first.Init("drop-logging-first", config));
    const auto key_config = Config(root, "&async_max_size=2");
    key_config->SetMemoryPrimary(true);
    ASSERT_EQ(EC_OK, second.Init("drop-logging-second", key_config));
    ASSERT_EQ(EC_OK, first.Open());
    ASSERT_EQ(EC_OK, second.Open());
    const auto gate = std::make_shared<Gate>();
    ReleaseOnExit release{gate};
    first.SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });
    second.SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });
    const CacheLocationMapVector locations{{}};
    const PropertyMapVector properties{{{"BP#field", "private-payload-must-not-be-logged"}}};
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), first.Put(nullptr, {1}, locations, properties));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
              second.Put(nullptr, {1, 2}, {{}, {}}, {properties[0], properties[0]}));
    ASSERT_TRUE(gate->Entered());

    StdoutCapture capture;
    std::unique_ptr<MetaWriteReservation> dropped;
    ASSERT_EQ(EC_OK, first.ReserveWrite(MetaWriteKind::kPut, nullptr, {2}, &locations, &properties, nullptr, &dropped));
    dropped.reset();
    ASSERT_EQ(EC_OK, first.ReserveWrite(MetaWriteKind::kPut, nullptr, {2}, &locations, &properties, nullptr, &dropped));
    EXPECT_EQ((std::vector<ErrorCode>{EC_NOSPC}), dropped->Publish({EC_NOSPC}));
    dropped.reset();
    for (int i = 0; i < 20; ++i) {
        ASSERT_EQ(EC_OK,
                  first.ReserveWrite(MetaWriteKind::kPut, nullptr, {2}, &locations, &properties, nullptr, &dropped));
        EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), dropped->Publish({EC_OK}));
        dropped.reset();
    }
    ASSERT_EQ(EC_OK,
              second.ReserveWrite(MetaWriteKind::kPut, nullptr, {2}, &locations, &properties, nullptr, &dropped));
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), dropped->Publish({EC_OK}));
    const auto logs = capture.Stop();
    EXPECT_EQ(2, std::count(logs.begin(), logs.end(), '\n')) << logs;
    EXPECT_THAT(logs, HasSubstr("rocksdb persistence backup dropped, memory write accepted"));
    EXPECT_THAT(logs,
                HasSubstr("instance[drop-logging-first] op[put] reason[queue_key_limit] dropped_keys[1] "
                          "dropped_keys_total[1] queue_jobs[1] queue_keys[1/1]"));
    EXPECT_THAT(logs,
                HasSubstr("instance[drop-logging-second] op[put] reason[queue_key_limit] dropped_keys[1] "
                          "dropped_keys_total[1] queue_jobs[1] queue_keys[2/2]"));
    EXPECT_THAT(logs, HasSubstr("queue_bytes["));
    EXPECT_THAT(logs, HasSubstr("incoming_bytes["));
    EXPECT_THAT(logs, HasSubstr("warn_interval_s[30]"));
    EXPECT_THAT(logs, HasSubstr("queue_index[0]"));
    EXPECT_THAT(logs, Not(HasSubstr("private-payload-must-not-be-logged")));
    EXPECT_EQ(20, first.GetAsyncWriteStats().dropped_key_count);
    EXPECT_EQ(0, first.GetAsyncWriteStats().dropped_key_count);
    EXPECT_EQ(1, second.GetAsyncWriteStats().dropped_key_count);
    gate->Release();
    EXPECT_FALSE(first.SyncAll());
    EXPECT_FALSE(second.SyncAll());
}

TEST_F(MetaRocksDropLoggingTest, WarningsDistinguishByteLimitsAndRetainLifetimeDropCounts) {
    const auto config = Config(root, "&rocksdb_queue_bytes=4096");
    config->SetMemoryPrimary(true);
    MetaRocksBackend queued, oversized;
    ASSERT_EQ(EC_OK, queued.Init("drop-queue-bytes", config));
    ASSERT_EQ(EC_OK, oversized.Init("drop-job-bytes", config));
    ASSERT_EQ(EC_OK, queued.Open());
    ASSERT_EQ(EC_OK, oversized.Open());
    const auto gate = std::make_shared<Gate>();
    ReleaseOnExit release{gate};
    queued.SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });
    const CacheLocationMapVector locations{{}};
    const PropertyMapVector properties{{{"BP#field", "value"}}};
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), queued.Put(nullptr, {1}, locations, properties));
    ASSERT_TRUE(gate->Entered());

    const PropertyMapVector large{{{"BP#field", std::string(8192, 'x')}}};
    std::unique_ptr<MetaWriteReservation> dropped;
    LoggerBroker::SetLogLevel(Logger::LEVEL_ERROR);
    ASSERT_EQ(EC_OK,
              oversized.ReserveWrite(MetaWriteKind::kUpsert, nullptr, {2}, &locations, &large, nullptr, &dropped));
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), dropped->Publish({EC_OK}));
    EXPECT_EQ(1, oversized.GetAsyncWriteStats().dropped_key_count);
    EXPECT_EQ(0, oversized.GetAsyncWriteStats().dropped_key_count);
    LoggerBroker::SetLogLevel(Logger::LEVEL_WARN);

    StdoutCapture capture;
    for (int i = 0; i < 32; ++i) {
        std::unique_ptr<MetaWriteReservation> pending;
        ASSERT_EQ(EC_OK,
                  queued.ReserveWrite(MetaWriteKind::kPut, nullptr, {2}, &locations, &properties, nullptr, &pending));
        EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), pending->Publish({EC_OK}));
    }
    ASSERT_EQ(EC_OK,
              oversized.ReserveWrite(MetaWriteKind::kUpsert, nullptr, {2}, &locations, &large, nullptr, &dropped));
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), dropped->Publish({EC_OK}));
    const auto logs = capture.Stop();
    EXPECT_EQ(2, std::count(logs.begin(), logs.end(), '\n')) << logs;
    EXPECT_THAT(logs, HasSubstr("instance[drop-queue-bytes] op[put] reason[queue_byte_limit] dropped_keys[1]"));
    EXPECT_THAT(logs,
                HasSubstr("instance[drop-job-bytes] op[upsert] reason[job_byte_limit] dropped_keys[1] "
                          "dropped_keys_total[2]"));
    EXPECT_THAT(logs, HasSubstr("queue_jobs[0] queue_keys[0/102400] queue_bytes[0/4096]"));
    EXPECT_GT(queued.GetAsyncWriteStats().dropped_key_count, 0);
    EXPECT_EQ(1, oversized.GetAsyncWriteStats().dropped_key_count);
    gate->Release();
    EXPECT_FALSE(queued.SyncAll());
    EXPECT_FALSE(oversized.SyncAll());
}

TEST_F(MetaRocksBackendTest, DropPolicyDoesNotSuppressStickyIoFailures) {
    MetaRocksBackend backend;
    const auto config = Config(root, "&rocksdb_drop_on_queue_full=true&async_max_size=2");
    config->SetMemoryPrimary(true);
    ASSERT_EQ(EC_OK, backend.Init("instance", config));
    ASSERT_EQ(EC_OK, backend.Open());
    backend.SetBeforeWriteHookForTesting([] { return EC_IO_ERROR; });
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
              backend.Put(nullptr, {1, 2}, {{}, {}}, {{{"BP#field", "failed"}}, {{"BP#field", "failed"}}}));
    EXPECT_FALSE(backend.SyncAll());
    EXPECT_EQ(EC_IO_ERROR, backend.GetHealth());
    const CacheLocationMapVector locations{{}};
    const PropertyMapVector properties{{{"BP#field", "not-dropped"}}};
    std::unique_ptr<MetaWriteReservation> rejected;
    EXPECT_EQ(EC_IO_ERROR,
              backend.ReserveWrite(MetaWriteKind::kPut, nullptr, {2}, &locations, &properties, nullptr, &rejected));
    EXPECT_FALSE(rejected);
    const auto stats = backend.GetAsyncWriteStats();
    EXPECT_EQ(1, stats.pipeline_error_count);
    EXPECT_EQ(0, stats.max_async_queue_size);
    EXPECT_EQ(0, stats.dropped_key_count);
    EXPECT_EQ(EC_IO_ERROR, backend.Close());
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
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT}), backend.Delete(nullptr, {1, 2}));
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Upsert(nullptr, {1}, {{}}, {{{"BP#fresh", "only"}}}));
    ASSERT_TRUE(backend.SyncAll());
    ASSERT_EQ(EC_OK, backend.Close());
    ASSERT_EQ(EC_OK, backend.Open());
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              backend.GetProperties(nullptr, {1}, {"BP#a", "BP#old", "BP#fresh"}, properties));
    EXPECT_EQ((PropertyMap{{"BP#fresh", "only"}}), properties[0]);
    EXPECT_EQ(EC_OK, backend.Close());
}
TEST_F(MetaRocksBackendTest, ReservedJobsHaveNoWriteBeforePublicationAndCancellationUnblocksPrefix) {
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", Config(root, "&async_max_size=2")));
    ASSERT_EQ(EC_OK, backend.Open());
    const CacheLocationMapVector locations(2);
    const PropertyMapVector properties(2, {{"BP#field", "value"}});
    std::unique_ptr<MetaWriteReservation> reserved, rejected;
    ASSERT_EQ(EC_OK,
              backend.ReserveWrite(MetaWriteKind::kPut, nullptr, {1, 2}, &locations, &properties, nullptr, &reserved));
    EXPECT_EQ(2, backend.GetAsyncWriteStats().max_async_queue_size);
    EXPECT_EQ(EC_OUT_OF_LIMIT,
              backend.ReserveWrite(MetaWriteKind::kPut, nullptr, {3, 4}, &locations, &properties, nullptr, &rejected));
    auto pending = std::async(std::launch::async, [&] { return backend.SyncAll(); });
    EXPECT_EQ(std::future_status::timeout, pending.wait_for(20ms));
    reserved.reset();
    ASSERT_EQ(std::future_status::ready, pending.wait_for(5s));
    EXPECT_TRUE(pending.get());
    EXPECT_EQ(0, backend.GetAsyncWriteStats().max_async_queue_size);
    std::vector<bool> exists;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), backend.Exists(nullptr, {1, 2}, exists));
    EXPECT_EQ((std::vector<bool>{false, false}), exists);
    ASSERT_EQ(EC_OK,
              backend.ReserveWrite(MetaWriteKind::kPut, nullptr, {3, 4}, &locations, &properties, nullptr, &reserved));
    EXPECT_EQ((std::vector<ErrorCode>{EC_TIMEOUT, EC_NOSPC}), reserved->Publish({EC_TIMEOUT, EC_NOSPC}));
    reserved.reset();
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), backend.Exists(nullptr, {3, 4}, exists));
    EXPECT_EQ((std::vector<bool>{false, false}), exists);
    EXPECT_EQ(0, backend.GetAsyncWriteStats().max_async_queue_size);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), backend.Put(nullptr, {5, 6}, locations, properties));
    ASSERT_TRUE(backend.SyncAll());
    ASSERT_EQ(EC_OK, backend.Close());
    ASSERT_EQ(EC_OK, backend.Open());
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), backend.Exists(nullptr, {5, 6}, exists));
    EXPECT_EQ((std::vector<bool>{true, true}), exists);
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
TEST_F(MetaRocksBackendTest, SynchronousModeWaitsAndFailedWriterIsSticky) {
    {
        MetaRocksBackend backend;
        ASSERT_EQ(EC_OK, backend.Init("sync", Config(root, "&rocksdb_async=false")));
        ASSERT_EQ(EC_OK, backend.Open());
        const auto gate = std::make_shared<Gate>();
        ReleaseOnExit release{gate};
        backend.SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });
        auto write =
            std::async(std::launch::async, [&] { return backend.Upsert(nullptr, {1}, {{}}, {{{"BP#f", "v"}}}); });
        ASSERT_TRUE(gate->Entered());
        EXPECT_EQ(std::future_status::timeout, write.wait_for(20ms));
        gate->Release();
        ASSERT_EQ(std::future_status::ready, write.wait_for(5s));
        EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), write.get());
    }
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("failed", Config(root)));
    ASSERT_EQ(EC_OK, backend.Open());
    backend.SetBeforeWriteHookForTesting([] { return EC_IO_ERROR; });
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Put(nullptr, {1}, {{}}, {{{"BP#f", "v"}}}));
    EXPECT_FALSE(backend.SyncAll());
    EXPECT_EQ(EC_IO_ERROR, backend.GetHealth());
    EXPECT_EQ((std::vector<ErrorCode>{EC_IO_ERROR}), backend.ForceUpsert(nullptr, {2}, {{}}, {{{"BP#f", "new"}}}));
    EXPECT_EQ(EC_IO_ERROR, backend.PutMetaData({{"key_count", "1"}}));
    EXPECT_EQ(EC_IO_ERROR, backend.Close());
}
TEST_F(MetaRocksBackendTest, CloseCancelsUnpublishedReservationsAndNeverBlocksOnThem) {
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", Config(root)));
    ASSERT_EQ(EC_OK, backend.Open());
    const CacheLocationMapVector locations{{}};
    const PropertyMapVector properties{{{"BP#f", "v"}}};
    std::unique_ptr<MetaWriteReservation> reservation;
    ASSERT_EQ(EC_OK,
              backend.ReserveWrite(MetaWriteKind::kPut, nullptr, {1}, &locations, &properties, nullptr, &reservation));
    EXPECT_EQ(EC_ERROR, backend.Close());
    EXPECT_EQ((std::vector<ErrorCode>{EC_ERROR}), reservation->Publish({EC_OK}));
    reservation.reset();
}

TEST_F(MetaRocksBackendTest, CloseFailsPendingSyncBeforeSkippingAnUnpublishedWrite) {
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", Config(root)));
    ASSERT_EQ(EC_OK, backend.Open());
    auto gate = std::make_shared<Gate>();
    ReleaseOnExit release{gate};
    backend.SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Put(nullptr, {1}, {{}}, {{{"BP#f", "first"}}}));
    ASSERT_TRUE(gate->Entered());
    std::unique_ptr<MetaWriteReservation> unpublished;
    ASSERT_EQ(EC_OK,
              backend.ReserveWrite(MetaWriteKind::kDelete, nullptr, {2}, nullptr, nullptr, nullptr, &unpublished));
    auto sync = std::async(std::launch::async, [&] { return backend.SyncAll(); });
    EXPECT_EQ(std::future_status::timeout, sync.wait_for(20ms));
    auto close = std::async(std::launch::async, [&] { return backend.Close(); });
    // The writer is still blocked; an unknown Local change must fail the
    // waiter before cancellation could be mistaken for a durable no-op.
    const auto sync_state = sync.wait_for(1s);
    gate->Release();
    EXPECT_EQ(std::future_status::ready, sync_state);
    EXPECT_FALSE(sync.get());
    EXPECT_EQ(EC_ERROR, close.get());
    EXPECT_EQ((std::vector<ErrorCode>{EC_ERROR}), unpublished->Publish({EC_OK}));
}

TEST_F(MetaRocksBackendTest, ConcurrentCloseCallsDrainOneWriterAndAllowReopen) {
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", Config(root)));
    ASSERT_EQ(EC_OK, backend.Open());
    auto gate = std::make_shared<Gate>();
    ReleaseOnExit release{gate};
    backend.SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Put(nullptr, {1}, {{}}, {{{"BP#f", "durable"}}}));
    ASSERT_TRUE(gate->Entered());
    auto first = std::async(std::launch::async, [&] { return backend.Close(); });
    const auto deadline = std::chrono::steady_clock::now() + 1s;
    while (backend.GetHealth() == EC_OK && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
    const auto closing_health = backend.GetHealth();
    auto second = std::async(std::launch::async, [&] { return backend.Close(); });
    const auto second_state = second.wait_for(20ms);
    gate->Release();
    EXPECT_EQ(EC_ERROR, closing_health);
    EXPECT_EQ(std::future_status::timeout, second_state);
    EXPECT_EQ(EC_OK, first.get());
    EXPECT_EQ(EC_OK, second.get());
    ASSERT_EQ(EC_OK, backend.Open());
    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.GetProperties(nullptr, {1}, {"BP#f"}, properties));
    EXPECT_EQ("durable", properties[0].at("BP#f"));
}
TEST_F(MetaRocksBackendTest, QueueByteBudgetAndInstancePathsAreIndependent) {
    MetaRocksBackend a, b, locked;
    ASSERT_EQ(EC_OK, a.Init("a/../b", Config(root, "&rocksdb_queue_bytes=4096")));
    ASSERT_EQ(EC_OK, b.Init("other", Config(root)));
    ASSERT_EQ(EC_OK, a.Open());
    ASSERT_EQ(EC_OK, b.Open());
    ASSERT_EQ(EC_OK, locked.Init("other", Config(root)));
    EXPECT_NE(EC_OK, locked.Open());
    EXPECT_EQ((std::vector<ErrorCode>{EC_OUT_OF_LIMIT}),
              a.Put(nullptr, {1}, {{}}, {{{"BP#f", std::string(8192, 'x')}}}));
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
        EXPECT_EQ(EC_CORRUPTION, backend.GetHealth());
        EXPECT_EQ((std::vector<ErrorCode>{EC_CORRUPTION}), backend.Put(nullptr, {2}, {{}}, {{{"BP#value", "reject"}}}));
    }
    MetaRocksBackend scanning;
    ASSERT_EQ(EC_OK, scanning.Init("instance", config));
    ASSERT_EQ(EC_OK, scanning.Open());
    std::string next;
    KeyVector keys;
    EXPECT_EQ(EC_CORRUPTION, scanning.ListKeys(nullptr, SCAN_BASE_CURSOR, 10, next, keys));
    EXPECT_TRUE(keys.empty());
    EXPECT_EQ(EC_CORRUPTION, scanning.GetHealth());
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
        EXPECT_EQ(EC_CORRUPTION, backend.GetHealth());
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
    ASSERT_EQ((std::vector<ErrorCode>{EC_NOENT}), backend.DeleteLocations(nullptr, {1}, {{"empty"}}, {EC_NOENT}));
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

TEST_F(MetaRocksBackendTest, IndependentQueueMakesProgressWhileSyncWaitsForEveryUnpublishedPrefix) {
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", Config(root, "&async_queue_count=2")));
    ASSERT_EQ(EC_OK, backend.Open());
    std::future<bool> sync;
    const auto gate = std::make_shared<Gate>();
    ReleaseOnExit release{gate};
    backend.SetBeforeWriteHookForTesting(0, [gate] { return gate->Wait(); });
    const CacheLocationMapVector locations{{}};
    const PropertyMapVector properties{{{"BP#value", "pending"}}};
    std::unique_ptr<MetaWriteReservation> unpublished;
    ASSERT_EQ(EC_OK,
              backend.ReserveStrictWrite(
                  MetaWriteKind::kPut, nullptr, KeysInLane(1, 1, 2), &locations, &properties, nullptr, &unpublished));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              backend.Put(nullptr, KeysInLane(0, 1, 2), {{}}, {{{"BP#value", "independent"}}}));
    ASSERT_TRUE(gate->Entered());
    sync = std::async(std::launch::async, [&] { return backend.SyncAll(); });
    gate->Release();
    EXPECT_EQ(std::future_status::timeout, sync.wait_for(20ms));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), unpublished->Publish({EC_OK}));
    unpublished.reset();
    ASSERT_EQ(std::future_status::ready, sync.wait_for(5s));
    EXPECT_TRUE(sync.get());
}

TEST_F(MetaRocksBackendTest, QueueFullInLaterLaneRejectsAllStrictReservationsWithoutCapacityLeaks) {
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", Config(root, "&async_queue_count=2&async_max_size=2")));
    ASSERT_EQ(EC_OK, backend.Open());
    const auto gate = std::make_shared<Gate>();
    ReleaseOnExit release{gate};
    backend.SetBeforeWriteHookForTesting(1, [gate] { return gate->Wait(); });
    const auto busy_keys = KeysInLane(1, 2, 2);
    const auto free_key = KeysInLane(0, 1, 2)[0];
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Put(nullptr, {busy_keys[0]}, {{}}, {{{"BP#v", "kept"}}}));
    ASSERT_TRUE(gate->Entered());
    const CacheLocationMapVector locations(2);
    const PropertyMapVector properties(2, {{"BP#v", "rejected"}});
    std::unique_ptr<MetaWriteReservation> rejected;
    EXPECT_EQ(EC_OUT_OF_LIMIT,
              backend.ReserveStrictWrite(
                  MetaWriteKind::kPut, nullptr, {free_key, busy_keys[1]}, &locations, &properties, nullptr, &rejected));
    EXPECT_FALSE(rejected);
    EXPECT_EQ(1, backend.GetAsyncWriteStats().max_async_queue_size);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Put(nullptr, {free_key}, {{}}, {{{"BP#v", "accepted"}}}));
    gate->Release();
    ASSERT_TRUE(backend.SyncAll());
    EXPECT_EQ(0, backend.GetAsyncWriteStats().max_async_queue_size);
    PropertyMapVector actual;
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT}),
              backend.GetProperties(nullptr, {free_key, busy_keys[1]}, {"BP#v"}, actual));
    ASSERT_EQ(2u, actual.size());
    EXPECT_EQ((PropertyMap{{"BP#v", "accepted"}}), actual[0]);
}

TEST_F(MetaRocksBackendTest, MultiQueueDropDiscardsTheWholeBackupAndAllocatesNoFreeLaneSequence) {
    auto config = Config(root, "&async_queue_count=2&async_max_size=2&rocksdb_drop_on_queue_full=true");
    config->SetMemoryPrimary(true);
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", config));
    ASSERT_EQ(EC_OK, backend.Open());
    const auto gate = std::make_shared<Gate>();
    ReleaseOnExit release{gate};
    backend.SetBeforeWriteHookForTesting(1, [gate] { return gate->Wait(); });
    const auto busy_keys = KeysInLane(1, 2, 2);
    const auto free_key = KeysInLane(0, 1, 2)[0];
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Put(nullptr, {busy_keys[0]}, {{}}, {{{"BP#v", "kept"}}}));
    ASSERT_TRUE(gate->Entered());
    const CacheLocationMapVector locations(2);
    const PropertyMapVector properties(2, {{"BP#v", "not-persisted"}});
    std::unique_ptr<MetaWriteReservation> dropped;
    ASSERT_EQ(EC_OK,
              backend.ReserveWrite(
                  MetaWriteKind::kPut, nullptr, {free_key, busy_keys[1]}, &locations, &properties, nullptr, &dropped));
    ASSERT_TRUE(dropped);
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOSPC}), dropped->Publish({EC_OK, EC_NOSPC}));
    dropped.reset();
    const auto stats = backend.GetAsyncWriteStats();
    EXPECT_EQ(1, stats.dropped_key_count);
    EXPECT_EQ(1, stats.max_async_queue_size);
    gate->Release();
    EXPECT_FALSE(backend.SyncAll());
    ASSERT_EQ(EC_OK, backend.Close());
    EXPECT_EQ((FieldMap{{"S/0", "0"}, {"S/1", "1"}}), DatabaseFields(root, {"S/0", "S/1"}));
    ASSERT_EQ(EC_OK, backend.Open());
    EXPECT_FALSE(backend.SyncAll());
    PropertyMapVector actual;
    EXPECT_EQ((std::vector<ErrorCode>{EC_NOENT, EC_NOENT}),
              backend.GetProperties(nullptr, {free_key, busy_keys[1]}, {"BP#v"}, actual));
}

TEST_F(MetaRocksBackendTest, MetadataWaitsForOtherQueueBeforePublishingItsSnapshot) {
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", Config(root, "&async_queue_count=2")));
    ASSERT_EQ(EC_OK, backend.Open());
    const CacheLocationMapVector locations{{}};
    const PropertyMapVector properties{{{"BP#v", "before-snapshot"}}};
    std::future<ErrorCode> metadata;
    std::unique_ptr<MetaWriteReservation> unpublished;
    ASSERT_EQ(EC_OK,
              backend.ReserveStrictWrite(
                  MetaWriteKind::kPut, nullptr, KeysInLane(1, 1, 2), &locations, &properties, nullptr, &unpublished));
    metadata = std::async(std::launch::async, [&] { return backend.PutMetaData({{"key_count", "1"}}); });
    EXPECT_EQ(std::future_status::timeout, metadata.wait_for(20ms));
    EXPECT_EQ(1, backend.GetAsyncWriteStats().max_async_queue_size);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), unpublished->Publish({EC_OK}));
    unpublished.reset();
    ASSERT_EQ(std::future_status::ready, metadata.wait_for(5s));
    EXPECT_EQ(EC_OK, metadata.get());
    FieldMap fields;
    ASSERT_EQ(EC_OK, backend.GetMetaData(fields));
    EXPECT_EQ((FieldMap{{"key_count", "1"}}), fields);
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
    EXPECT_EQ(EC_IO_ERROR, backend.GetHealth());
    EXPECT_EQ((std::vector<ErrorCode>{EC_IO_ERROR}),
              backend.Put(nullptr, KeysInLane(0, 1, 2), {{}}, {{{"BP#v", "rejected"}}}));
    EXPECT_EQ(EC_IO_ERROR, backend.PutMetaData({{"key_count", "1"}}));
    EXPECT_EQ(EC_IO_ERROR, backend.Close());
}

TEST_F(MetaRocksBackendTest, CloseCancelsReservationsInAllQueuesAndReleasesConcurrentReads) {
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", Config(root, "&async_queue_count=4")));
    ASSERT_EQ(EC_OK, backend.Open());
    const CacheLocationMapVector locations(4);
    const PropertyMapVector properties(4, {{"BP#v", "unpublished"}});
    KeyVector keys;
    for (size_t lane = 0; lane < 4; ++lane) {
        keys.push_back(KeysInLane(lane, 1, 4)[0]);
    }
    std::unique_ptr<MetaWriteReservation> unpublished;
    ASSERT_EQ(
        EC_OK,
        backend.ReserveStrictWrite(MetaWriteKind::kPut, nullptr, keys, &locations, &properties, nullptr, &unpublished));
    auto reader = std::async(std::launch::async, [&] {
        PropertyMapVector found;
        return backend.GetProperties(nullptr, keys, {"BP#v"}, found);
    });
    auto sync = std::async(std::launch::async, [&] { return backend.SyncAll(); });
    EXPECT_EQ(EC_ERROR, backend.Close());
    ASSERT_EQ(std::future_status::ready, reader.wait_for(5s));
    EXPECT_EQ(std::vector<ErrorCode>(4, EC_ERROR), reader.get());
    ASSERT_EQ(std::future_status::ready, sync.wait_for(5s));
    EXPECT_FALSE(sync.get());
    unpublished.reset();
}

TEST_F(MetaRocksBackendTest, AllUnpublishedQueuePrefixesUseTheConfiguredTimeoutAndRemainHealthy) {
    auto config = std::make_shared<MetaStorageBackendConfig>("rocksdb");
    config->SetStorageUri("rocksdb://" + root + "?async_queue_count=4&async_sync_timeout_ms=20");
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", config));
    ASSERT_EQ(EC_OK, backend.Open());
    KeyVector keys;
    for (size_t lane = 0; lane < 4; ++lane) {
        keys.push_back(KeysInLane(lane, 1, 4)[0]);
    }
    const CacheLocationMapVector locations(4);
    const PropertyMapVector properties(4);
    std::unique_ptr<MetaWriteReservation> unpublished;
    ASSERT_EQ(
        EC_OK,
        backend.ReserveStrictWrite(MetaWriteKind::kPut, nullptr, keys, &locations, &properties, nullptr, &unpublished));
    EXPECT_FALSE(backend.SyncAll());
    EXPECT_EQ(EC_OK, backend.GetHealth());
    ASSERT_EQ(std::vector<ErrorCode>(4, EC_OK), unpublished->Publish(std::vector<ErrorCode>(4, EC_OK)));
    unpublished.reset();
    ASSERT_EQ(EC_OK, backend.Close());
    ASSERT_EQ(EC_OK, backend.Open());
    EXPECT_TRUE(backend.SyncAll());
}

TEST_F(MetaRocksBackendTest, QueueCountRequiresAPositiveKeyAndByteBudgetForEveryLane) {
    for (const auto *parameters : {"&async_queue_count=0",
                                   "&async_queue_count=2049",
                                   "&async_queue_count=bad",
                                   "&async_queue_count=4&async_max_size=3",
                                   "&async_queue_count=4&rocksdb_queue_bytes=3"}) {
        SCOPED_TRACE(parameters);
        MetaRocksBackend backend;
        EXPECT_EQ(EC_BADARGS, backend.Init("instance", Config(root, parameters)));
    }
}

TEST_F(MetaRocksBackendTest, SynchronousTimeoutOnlyRewritesResultsAcceptedByLocal) {
    for (const size_t lanes : {1u, 2u}) {
        for (const auto kind :
             {MetaWriteKind::kPut, MetaWriteKind::kUpsert, MetaWriteKind::kDelete, MetaWriteKind::kDeleteLocations}) {
            SCOPED_TRACE(lanes);
            SCOPED_TRACE(static_cast<int>(kind));
            const auto path = root + "/timeout-" + std::to_string(lanes) + "-" + std::to_string(static_cast<int>(kind));
            auto config = std::make_shared<MetaStorageBackendConfig>("rocksdb");
            config->SetStorageUri(
                "rocksdb://" + path +
                "?rocksdb_async=false&async_sync_timeout_ms=20&async_queue_count=" + std::to_string(lanes));
            MetaRocksBackend backend;
            ASSERT_EQ(EC_OK, backend.Init("instance", config));
            ASSERT_EQ(EC_OK, backend.Open());
            std::future<std::vector<ErrorCode>> publication;
            const auto gate = std::make_shared<Gate>();
            ReleaseOnExit release{gate};
            backend.SetBeforeWriteHookForTesting(0, [gate] { return gate->Wait(); });
            const auto same_lane = KeysInLane(0, 2, lanes);
            const KeyVector keys{same_lane[0], lanes == 1 ? same_lane[1] : KeysInLane(1, 1, lanes)[0]};
            const CacheLocationMapVector locations(2);
            const PropertyMapVector properties(2, {{"BP#v", "persisted-only-if-accepted"}});
            const LocationIdsPerKey ids(2, {"missing"});
            std::unique_ptr<MetaWriteReservation> reservation;
            ASSERT_EQ(EC_OK,
                      backend.ReserveStrictWrite(kind, nullptr, keys, &locations, &properties, &ids, &reservation));
            publication = std::async(std::launch::async, [reservation = std::move(reservation)]() mutable {
                return reservation->Publish({EC_OK, EC_NOENT});
            });
            ASSERT_TRUE(gate->Entered());
            const auto status = publication.wait_for(5s);
            gate->Release();
            ASSERT_EQ(std::future_status::ready, status);
            const bool deleting = kind == MetaWriteKind::kDelete || kind == MetaWriteKind::kDeleteLocations;
            EXPECT_EQ((std::vector<ErrorCode>{EC_TIMEOUT, deleting ? EC_TIMEOUT : EC_NOENT}), publication.get());
            EXPECT_EQ(EC_OK, backend.GetHealth());
            ASSERT_EQ(EC_OK, backend.Close());
            ASSERT_EQ(EC_OK, backend.Open());
            PropertyMapVector actual;
            EXPECT_EQ((std::vector<ErrorCode>{deleting ? EC_NOENT : EC_OK, EC_NOENT}),
                      backend.GetProperties(nullptr, keys, {"BP#v"}, actual));
        }
    }
}

TEST_F(MetaRocksBackendTest, UnevenKeyBudgetsGiveRemainderToLowerLaneWithoutIncreasingTheTotal) {
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", Config(root, "&async_queue_count=2&async_max_size=3")));
    ASSERT_EQ(EC_OK, backend.Open());
    const auto lane0 = KeysInLane(0, 2, 2);
    const auto lane1 = KeysInLane(1, 2, 2);
    const CacheLocationMapVector two_locations(2), one_location(1);
    const PropertyMapVector two_properties(2), one_property(1);
    std::unique_ptr<MetaWriteReservation> first, second, rejected;
    ASSERT_EQ(EC_OK,
              backend.ReserveStrictWrite(
                  MetaWriteKind::kPut, nullptr, lane0, &two_locations, &two_properties, nullptr, &first));
    ASSERT_EQ(EC_OK,
              backend.ReserveStrictWrite(
                  MetaWriteKind::kPut, nullptr, {lane1[0]}, &one_location, &one_property, nullptr, &second));
    const auto stats = backend.GetAsyncWriteStats();
    EXPECT_EQ(2, stats.max_async_queue_size);
    EXPECT_EQ(1, stats.avg_async_queue_size);
    EXPECT_EQ(EC_OUT_OF_LIMIT,
              backend.ReserveStrictWrite(
                  MetaWriteKind::kPut, nullptr, {lane1[1]}, &one_location, &one_property, nullptr, &rejected));
    EXPECT_FALSE(rejected);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), first->Publish({EC_OK, EC_OK}));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), second->Publish({EC_OK}));
    ASSERT_TRUE(backend.SyncAll());
}

TEST_F(MetaRocksBackendTest, ByteBudgetIsDividedAcrossQueuesInsteadOfMultiplied) {
    MetaRocksBackend backend;
    ASSERT_EQ(EC_OK, backend.Init("instance", Config(root, "&async_queue_count=2&rocksdb_queue_bytes=4096")));
    ASSERT_EQ(EC_OK, backend.Open());
    const CacheLocationMapVector locations(1);
    const PropertyMapVector properties(1, {{"BP#large", std::string(3000, 'x')}});
    std::unique_ptr<MetaWriteReservation> rejected;
    for (size_t lane = 0; lane < 2; ++lane) {
        EXPECT_EQ(
            EC_OUT_OF_LIMIT,
            backend.ReserveStrictWrite(
                MetaWriteKind::kPut, nullptr, KeysInLane(lane, 1, 2), &locations, &properties, nullptr, &rejected));
        EXPECT_FALSE(rejected);
        EXPECT_EQ(0, backend.GetAsyncWriteStats().max_async_queue_size);
    }
    EXPECT_TRUE(backend.SyncAll());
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

TEST_F(MetaRocksBackendTest, EmptyLocationDeletesNeverConsumeCapacityOrMarkBackupIncomplete) {
    for (const size_t lanes : {1u, 4u}) {
        for (const bool drop : {false, true}) {
            SCOPED_TRACE(lanes);
            SCOPED_TRACE(drop);
            const auto path = root + "/noop-" + std::to_string(lanes) + (drop ? "-drop" : "-strict");
            auto config =
                Config(path,
                       "&async_queue_count=" + std::to_string(lanes) + "&async_max_size=" + std::to_string(lanes) +
                           "&rocksdb_drop_on_queue_full=" + (drop ? "true" : "false"));
            config->SetMemoryPrimary(true);
            MetaRocksBackend backend;
            ASSERT_EQ(EC_OK, backend.Init("instance", config));
            ASSERT_EQ(EC_OK, backend.Open());
            const auto existing = KeysInLane(0, 3, lanes);
            ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
                      backend.Put(nullptr, {existing[0]}, {{}}, {{{"BP#value", "unchanged"}}}));
            ASSERT_TRUE(backend.SyncAll());
            backend.GetAsyncWriteStats();
            const auto gate = std::make_shared<Gate>();
            ReleaseOnExit release{gate};
            backend.SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });
            KeyVector busy;
            for (size_t lane = 0; lane < lanes; ++lane) {
                busy.push_back(KeysInLane(lane, 2, lanes)[1]);
            }
            ASSERT_EQ(
                std::vector<ErrorCode>(lanes, EC_OK),
                backend.Put(
                    nullptr, busy, CacheLocationMapVector(lanes), PropertyMapVector(lanes, {{"BP#busy", "queued"}})));
            ASSERT_TRUE(gate->Entered());
            const KeyVector keys{existing[0], existing[2], existing[2]};
            const LocationIdsPerKey ids(keys.size());
            EXPECT_EQ(std::vector<ErrorCode>(3, EC_OK), backend.DeleteLocations(nullptr, keys, ids));
            const std::vector<ErrorCode> previous{EC_NOENT, EC_NOSPC, EC_OK};
            EXPECT_EQ(previous, backend.DeleteLocations(nullptr, keys, ids, previous));
            for (const bool strict : {false, true}) {
                std::unique_ptr<MetaWriteReservation> reservation;
                const auto status =
                    strict ? backend.ReserveStrictWrite(
                                 MetaWriteKind::kDeleteLocations, nullptr, keys, nullptr, nullptr, &ids, &reservation)
                           : backend.ReserveWrite(
                                 MetaWriteKind::kDeleteLocations, nullptr, keys, nullptr, nullptr, &ids, &reservation);
                ASSERT_EQ(EC_OK, status);
                ASSERT_TRUE(reservation);
                EXPECT_EQ(previous, reservation->Publish(previous));
            }
            const auto stats = backend.GetAsyncWriteStats();
            EXPECT_EQ(1, stats.max_async_queue_size);
            EXPECT_EQ(0, stats.dropped_key_count);
            gate->Release();
            ASSERT_TRUE(backend.SyncAll());
            ASSERT_EQ(EC_OK, backend.Close());
            FieldMap expected;
            std::vector<std::string> markers;
            for (size_t lane = 0; lane < lanes; ++lane) {
                const auto marker = lanes == 1 ? "S" : "S/" + std::to_string(lane);
                markers.push_back(marker);
                expected[marker] = lane == 0 ? "2" : "1";
            }
            EXPECT_EQ(expected, DatabaseFields(path, markers));
            ASSERT_EQ(EC_OK, backend.Open());
            PropertyMapVector properties;
            EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT}),
                      backend.GetProperties(nullptr, {existing[0], existing[2]}, {"BP#value"}, properties));
            ASSERT_EQ(2u, properties.size());
            EXPECT_EQ((PropertyMap{{"BP#value", "unchanged"}}), properties[0]);
        }
    }
}

TEST_F(MetaRocksBackendTest, MixedEmptyLocationDeletesPreservePositionsAcrossStrictDropAndSuccessfulWrites) {
    for (const size_t lanes : {1u, 4u}) {
        for (const bool drop : {false, true}) {
            SCOPED_TRACE(lanes);
            SCOPED_TRACE(drop);
            const auto path = root + "/mixed-noop-" + std::to_string(lanes) + (drop ? "-drop" : "-strict");
            auto config =
                Config(path,
                       "&async_queue_count=" + std::to_string(lanes) + "&async_max_size=" + std::to_string(lanes * 2) +
                           "&rocksdb_drop_on_queue_full=" + (drop ? "true" : "false"));
            config->SetMemoryPrimary(true);
            const auto first = KeysInLane(0, 6, lanes);
            const auto last = KeysInLane(lanes - 1, 4, lanes);
            const KeyVector targets{first[0], lanes == 1 ? first[1] : last[0]};
            auto location = std::make_shared<CacheLocation>();
            location->set_id("victim");
            MetaRocksBackend backend;
            ASSERT_EQ(EC_OK, backend.Init("instance", config));
            ASSERT_EQ(EC_OK, backend.Open());
            ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
                      backend.Put(nullptr,
                                  targets,
                                  CacheLocationMapVector(2, {{"victim", location}}),
                                  PropertyMapVector(2, {{"BP#keep", "value"}})));
            ASSERT_TRUE(backend.SyncAll());
            const auto gate = std::make_shared<Gate>();
            ReleaseOnExit release{gate};
            backend.SetBeforeWriteHookForTesting(lanes - 1, [gate] { return gate->Wait(); });
            const KeyVector busy = lanes == 1 ? KeyVector{first[2], first[3]} : KeyVector{last[1], last[2]};
            ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
                      backend.Put(nullptr, busy, CacheLocationMapVector(2), PropertyMapVector(2, {{"BP#busy", "v"}})));
            ASSERT_TRUE(gate->Entered());
            const KeyVector keys{first[4], targets[0], first[5], targets[1]};
            const LocationIdsPerKey ids{{}, {"victim"}, {}, {"victim"}};
            const std::vector<ErrorCode> accepted(4, EC_OK);
            EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OUT_OF_LIMIT, EC_OK, EC_OUT_OF_LIMIT}),
                      backend.DeleteLocations(nullptr, keys, ids, accepted));
            std::unique_ptr<MetaWriteReservation> strict;
            EXPECT_EQ(EC_OUT_OF_LIMIT,
                      backend.ReserveStrictWrite(
                          MetaWriteKind::kDeleteLocations, nullptr, keys, nullptr, nullptr, &ids, &strict));
            EXPECT_FALSE(strict);
            std::unique_ptr<MetaWriteReservation> reservation;
            const auto status = backend.ReserveWrite(
                MetaWriteKind::kDeleteLocations, nullptr, keys, nullptr, nullptr, &ids, &reservation);
            ASSERT_EQ(drop ? EC_OK : EC_OUT_OF_LIMIT, status);
            if (drop) {
                ASSERT_TRUE(reservation);
                const std::vector<ErrorCode> previous{EC_OK, EC_OK, EC_NOENT, EC_NOSPC};
                EXPECT_EQ(previous, reservation->Publish(previous));
            } else {
                EXPECT_FALSE(reservation);
            }
            EXPECT_EQ(drop ? 1 : 0, backend.GetAsyncWriteStats().dropped_key_count);
            gate->Release();
            EXPECT_EQ(!drop, backend.SyncAll());
            ASSERT_EQ(EC_OK, backend.Close());
            MetaRocksBackend recovered;
            ASSERT_EQ(EC_OK, recovered.Init("instance", config));
            ASSERT_EQ(EC_OK, recovered.Open());
            CacheLocationMapVector locations;
            ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), recovered.GetLocations(nullptr, targets, locations));
            ASSERT_EQ(2u, locations.size());
            EXPECT_EQ(1u, locations[0].count("victim"));
            EXPECT_EQ(1u, locations[1].count("victim"));
            EXPECT_EQ(accepted, recovered.DeleteLocations(nullptr, keys, ids));
            ASSERT_TRUE(recovered.SyncAll());
            std::vector<bool> exists;
            ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), recovered.ExistsLocation(nullptr, targets, exists));
            EXPECT_EQ((std::vector<bool>{false, false}), exists);
            PropertyMapVector properties;
            ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
                      recovered.GetProperties(nullptr, targets, {"BP#keep"}, properties));
            EXPECT_EQ((PropertyMap{{"BP#keep", "value"}}), properties[0]);
            EXPECT_EQ((PropertyMap{{"BP#keep", "value"}}), properties[1]);
            for (const bool strict_admission : {false, true}) {
                ASSERT_EQ(
                    (std::vector<ErrorCode>{EC_OK, EC_OK}),
                    recovered.Upsert(
                        nullptr, targets, CacheLocationMapVector(2, {{"victim", location}}), PropertyMapVector(2)));
                ASSERT_TRUE(recovered.SyncAll());
                auto input_keys = keys;
                auto input_ids = ids;
                std::unique_ptr<MetaWriteReservation> admitted;
                const auto reserved = strict_admission ? recovered.ReserveStrictWrite(MetaWriteKind::kDeleteLocations,
                                                                                      nullptr,
                                                                                      input_keys,
                                                                                      nullptr,
                                                                                      nullptr,
                                                                                      &input_ids,
                                                                                      &admitted)
                                                       : recovered.ReserveWrite(MetaWriteKind::kDeleteLocations,
                                                                                nullptr,
                                                                                input_keys,
                                                                                nullptr,
                                                                                nullptr,
                                                                                &input_ids,
                                                                                &admitted);
                ASSERT_EQ(EC_OK, reserved);
                ASSERT_TRUE(admitted);
                input_keys.clear();
                input_ids.clear();
                const std::vector<ErrorCode> local{EC_OK, EC_OK, EC_NOENT, EC_NOSPC};
                EXPECT_EQ(local, admitted->Publish(local));
                ASSERT_TRUE(recovered.SyncAll());
                ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), recovered.ExistsLocation(nullptr, targets, exists));
                EXPECT_EQ((std::vector<bool>{false, true}), exists);
                EXPECT_EQ(0, recovered.GetAsyncWriteStats().dropped_key_count);
            }
            ASSERT_EQ(EC_OK, recovered.Close());
        }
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

TEST_F(MetaRocksBackendTest, MalformedFilteredPublicationCancelsActiveReservationsImmediately) {
    for (const size_t lanes : {1u, 4u}) {
        const auto path = root + "/malformed-filter-" + std::to_string(lanes);
        MetaRocksBackend backend;
        ASSERT_EQ(EC_OK, backend.Init("instance", Config(path, "&async_queue_count=" + std::to_string(lanes))));
        ASSERT_EQ(EC_OK, backend.Open());
        const auto first = KeysInLane(0, 4, lanes);
        const KeyVector keys{first[2], first[0], first[3], lanes == 1 ? first[1] : KeysInLane(3, 1, lanes)[0]};
        const LocationIdsPerKey ids{{}, {"victim"}, {}, {"victim"}};
        std::unique_ptr<MetaWriteReservation> reservation;
        ASSERT_EQ(EC_OK,
                  backend.ReserveStrictWrite(
                      MetaWriteKind::kDeleteLocations, nullptr, keys, nullptr, nullptr, &ids, &reservation));
        ASSERT_TRUE(reservation);
        EXPECT_EQ(std::vector<ErrorCode>(4, EC_BADARGS), reservation->Publish({EC_OK}));
        ASSERT_TRUE(backend.SyncAll());
        const auto stats = backend.GetAsyncWriteStats();
        EXPECT_EQ(0, stats.flush_key_count);
        EXPECT_EQ(0, stats.dropped_key_count);
        EXPECT_EQ(0, stats.max_async_queue_size);
        ASSERT_EQ(EC_OK, backend.Close());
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
