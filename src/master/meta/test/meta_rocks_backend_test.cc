#include <atomic>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <future>
#include <mutex>
#include <rocksdb/db.h>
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
    config->SetStorageUri("rocksdb://" + root + "?rocksdb_sync_timeout_ms=2000" + parameters);
    return config;
}
class MetaRocksBackendTest : public testing::Test {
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
    ASSERT_EQ(EC_OK, backend.Init("instance", Config(root, "&rocksdb_queue_items=1")));
    ASSERT_EQ(EC_OK, backend.Open());
    const CacheLocationMapVector locations{{}};
    const PropertyMapVector properties{{{"BP#field", "value"}}};
    std::unique_ptr<MetaWriteReservation> reserved, rejected;
    ASSERT_EQ(EC_OK,
              backend.ReserveWrite(MetaWriteKind::kPut, nullptr, {1}, &locations, &properties, nullptr, &reserved));
    EXPECT_EQ(EC_OUT_OF_LIMIT,
              backend.ReserveWrite(MetaWriteKind::kPut, nullptr, {2}, &locations, &properties, nullptr, &rejected));
    auto pending = std::async(std::launch::async, [&] { return backend.SyncAll(); });
    EXPECT_EQ(std::future_status::timeout, pending.wait_for(20ms));
    reserved.reset();
    ASSERT_EQ(std::future_status::ready, pending.wait_for(5s));
    EXPECT_TRUE(pending.get());
    std::vector<bool> exists;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Exists(nullptr, {1}, exists));
    EXPECT_FALSE(exists[0]);
    ASSERT_EQ(EC_OK,
              backend.ReserveWrite(MetaWriteKind::kPut, nullptr, {2}, &locations, &properties, nullptr, &reserved));
    EXPECT_EQ((std::vector<ErrorCode>{EC_TIMEOUT}), reserved->Publish({EC_TIMEOUT}));
    reserved.reset();
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Exists(nullptr, {2}, exists));
    EXPECT_FALSE(exists[0]);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Put(nullptr, {3}, locations, properties));
    ASSERT_TRUE(backend.SyncAll());
    ASSERT_EQ(EC_OK, backend.Close());
    ASSERT_EQ(EC_OK, backend.Open());
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Exists(nullptr, {3}, exists));
    EXPECT_TRUE(exists[0]);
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
} // namespace
} // namespace kv_cache_manager
