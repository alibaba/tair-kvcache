#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <mutex>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "src/master/common/request_context.h"
#include "src/master/common/unittest.h"
#include "src/master/config/instance_info.h"
#include "src/master/config/meta_indexer_config.h"
#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/meta/common.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/meta_rocks_backend.h"

extern char **environ;
namespace kv_cache_manager {
namespace {
using Clock = std::chrono::steady_clock;
std::shared_ptr<MetaIndexerConfig> RocksConfig(const std::string &root, const std::string &parameters = "") {
    auto storage = std::make_shared<MetaStorageBackendConfig>(META_CACHED_BACKEND_TYPE_STR);
    storage->SetStorageUri("rocksdb://" + root +
                           "?persistent_type=rocksdb&cache_type=local&capacity=16&num_shard_bits=2&"
                           "num_item_mutex_shard_bits=2&rocksdb_async=true&async_sync_timeout_ms=10000" +
                           parameters);
    storage->SetMemoryPrimary(true);
    auto config = std::make_shared<MetaIndexerConfig>(1000, 4, 16, storage);
    config->SetPersistMetaDataIntervalTimeMs(0);
    return config;
}
std::shared_ptr<MetaIndexerConfig>
PersistentPrimarySyncConfig(const std::string &root, size_t queues, size_t timeout_ms = 1000) {
    auto config = RocksConfig(root);
    auto storage = config->GetMetaStorageBackendConfig();
    storage->SetMemoryPrimary(false);
    storage->SetStorageUri("rocksdb://" + root +
                           "?persistent_type=rocksdb&cache_type=local&capacity=128&num_shard_bits=2&"
                           "num_item_mutex_shard_bits=2&rocksdb_async=false&async_sync_timeout_ms=" +
                           std::to_string(timeout_ms) + "&async_queue_count=" + std::to_string(queues));
    return config;
}
KeyVector OneKeyPerQueue(size_t queues) {
    KeyVector keys;
    for (size_t queue = 0; queue < queues; ++queue) {
        KeyType key = 0;
        while (HashKey(key) % queues != queue) {
            ++key;
        }
        keys.push_back(key);
    }
    return keys;
}
BatchMetaData
MakeMetadataBatch(const KeyVector &keys, const CacheLocationMap &locations, const PropertyMap &properties) {
    BatchMetaData batch;
    batch.batch_keys = keys;
    batch.batch_locations.assign(keys.size(), locations);
    batch.batch_properties.assign(keys.size(), properties);
    return batch;
}
testing::AssertionResult WriteSucceededOrTimedOut(const std::vector<ErrorCode> &results, size_t count) {
    if (results.size() != count) {
        return testing::AssertionFailure()
               << "write returned " << results.size() << " results for " << count << " keys";
    }
    for (size_t i = 0; i < results.size(); ++i) {
        if (results[i] != EC_OK && results[i] != EC_TIMEOUT) {
            return testing::AssertionFailure() << "write failed at key " << i << ", error " << results[i];
        }
    }
    return testing::AssertionSuccess();
}
template <typename Backend>
testing::AssertionResult SyncWithinDeadline(Backend &backend) {
    const auto deadline = Clock::now() + std::chrono::seconds(10);
    do {
        const bool synced = backend.SyncAll();
        const auto health = backend.GetHealth();
        if (health != EC_OK) {
            return testing::AssertionFailure() << "backend became unhealthy while syncing, error " << health;
        }
        if (synced) {
            return testing::AssertionSuccess();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    } while (Clock::now() < deadline);
    return testing::AssertionFailure() << "SyncAll did not complete within the retry deadline";
}
CacheLocationConstPtr Location(const std::string &id, const std::string &uri) {
    auto location = std::make_shared<CacheLocation>(id,
                                                    CLS_SERVING,
                                                    DataStorageType::DATA_STORAGE_TYPE_HF3FS,
                                                    1,
                                                    std::vector<LocationSpec>{LocationSpec("default", uri)});
    location->set_create_time(123456789);
    return location;
}
bool Ready(MetaIndexer &indexer) {
    const auto deadline = Clock::now() + std::chrono::seconds(20);
    do {
        const auto health = indexer.GetHealth();
        if (!indexer.IsRecovering() && health == EC_OK) {
            return true;
        }
        if (health != EC_OK && health != EC_TIMEOUT) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    } while (Clock::now() < deadline);
    return false;
}
void ExpectResult(const MetaIndexer::Result &result,
                  const std::vector<ErrorCode> &expected,
                  ErrorCode aggregate = EC_OK) {
    ASSERT_EQ(aggregate, result.ec);
    ASSERT_EQ(expected, result.error_codes);
}
void ExpectLocations(const CacheLocationMapVector &actual, const CacheLocationMapVector &expected) {
    ASSERT_EQ(expected.size(), actual.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_EQ(expected[i].size(), actual[i].size());
        for (const auto &[id, value] : expected[i]) {
            const auto found = actual[i].find(id);
            ASSERT_NE(actual[i].end(), found);
            ASSERT_TRUE(found->second);
            EXPECT_EQ(value->ToJsonString(), found->second->ToJsonString());
        }
    }
}
struct WriteGate {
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
        return changed.wait_for(lock, std::chrono::seconds(5), [&] { return entered; });
    }
    void Release() {
        std::lock_guard<std::mutex> lock(mutex);
        released = true;
        changed.notify_all();
    }
};
struct ReleaseWriteOnExit {
    std::shared_ptr<WriteGate> gate;
    ~ReleaseWriteOnExit() { gate->Release(); }
};
struct ReleaseWriteAndJoinOnExit {
    std::shared_ptr<WriteGate> gate;
    std::thread &worker;
    ~ReleaseWriteAndJoinOnExit() {
        gate->Release();
        if (worker.joinable()) {
            worker.join();
        }
    }
};
class MetaIndexerRocksRecoveryTest : public testing::Test {
protected:
    std::string root;
    void SetUp() override {
        static std::atomic<unsigned> sequence{0};
        const auto *temporary = std::getenv("TEST_TMPDIR");
        root = std::string(temporary ? temporary : "/tmp") + "/native-indexer-rocks-" + std::to_string(getpid()) + "-" +
               std::to_string(sequence++);
    }
    void TearDown() override {
        std::error_code ignored;
        std::filesystem::remove_all(root, ignored);
    }
};
TEST_F(MetaIndexerRocksRecoveryTest, PersistentPrimarySyncTimeoutsConvergeTheServingCache) {
    for (const size_t queues : {1u, 4u}) {
        for (const std::string operation : {"put-existing", "put-new", "upsert", "delete", "delete-locations"}) {
            SCOPED_TRACE(queues);
            SCOPED_TRACE(operation);
            const auto path = root + "/" + operation + "-" + std::to_string(queues);
            MetaIndexer indexer;
            ASSERT_EQ(EC_OK, indexer.Init("persistent-primary-timeout", PersistentPrimarySyncConfig(path, queues)));
            ASSERT_TRUE(Ready(indexer));
            auto *manager = indexer.backend_manager_.get();
            auto *rocks = dynamic_cast<MetaRocksBackend *>(manager->persistent_backend_.get());
            ASSERT_NE(nullptr, rocks);
            const auto keys = OneKeyPerQueue(queues);
            const auto ok = std::vector<ErrorCode>(keys.size(), EC_OK);
            const auto timeout = std::vector<ErrorCode>(keys.size(), EC_TIMEOUT);
            const CacheLocationMap before{{"victim", Location("victim", "before")},
                                          {"keep", Location("keep", "unchanged")}};
            if (operation != "put-new") {
                auto seed = MakeMetadataBatch(keys, before, {{"BP#version", "before"}});
                ASSERT_TRUE(WriteSucceededOrTimedOut(manager->Put(nullptr, seed), keys.size()));
                ASSERT_TRUE(SyncWithinDeadline(*manager));
            }
            const auto gate = std::make_shared<WriteGate>();
            ReleaseWriteOnExit release{gate};
            rocks->SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });
            CacheLocationMap expected;
            std::string version;
            std::vector<ErrorCode> result;
            if (operation == "put-existing" || operation == "put-new") {
                expected = {{"after", Location("after", "replacement")}};
                version = "after";
                auto write = MakeMetadataBatch(keys, expected, {{"BP#version", version}});
                result = manager->Put(nullptr, write);
            } else if (operation == "upsert") {
                const CacheLocationMap changed{{"victim", Location("victim", "updated")}};
                expected = changed;
                expected.emplace("keep", before.at("keep"));
                version = "after";
                auto write = MakeMetadataBatch(keys, changed, {{"BP#version", version}});
                result = manager->Upsert(nullptr, write);
            } else if (operation == "delete") {
                result = manager->Delete(nullptr, keys);
            } else {
                expected = {{"keep", before.at("keep")}};
                version = "before";
                int32_t reclaimed = 99;
                result = manager->Delete(nullptr, keys, LocationIdsPerKey(keys.size(), {"victim"}), reclaimed);
                EXPECT_EQ(0, reclaimed);
            }
            EXPECT_EQ(timeout, result);
            ASSERT_TRUE(gate->Entered());
            EXPECT_NE(EC_IO_ERROR, manager->GetHealth());
            EXPECT_NE(EC_CORRUPTION, manager->GetHealth());
            rocks->SetBeforeWriteHookForTesting({});
            gate->Release();
            ASSERT_TRUE(SyncWithinDeadline(*manager));
            EXPECT_EQ(EC_OK, manager->GetHealth());

            const auto expected_errors = operation == "delete" ? std::vector<ErrorCode>(keys.size(), EC_NOENT) : ok;
            CacheLocationMapVector actual;
            PropertyMapVector properties;
            ASSERT_EQ(expected_errors, manager->Get(nullptr, keys, actual, properties));
            ASSERT_NO_FATAL_FAILURE(ExpectLocations(actual, CacheLocationMapVector(keys.size(), expected)));
            if (operation != "delete") {
                for (const auto &fields : properties) {
                    EXPECT_EQ(version, fields.at("BP#version"));
                }
            }
            ASSERT_EQ(expected_errors, manager->cache_backend_->Get(nullptr, keys, actual, properties));
            ASSERT_NO_FATAL_FAILURE(ExpectLocations(actual, CacheLocationMapVector(keys.size(), expected)));

            const CacheLocationMap latest{{"latest", Location("latest", "newest")}};
            auto newer = MakeMetadataBatch(keys, latest, {{"BP#version", "newest"}});
            ASSERT_TRUE(WriteSucceededOrTimedOut(manager->Put(nullptr, newer), keys.size()));
            ASSERT_TRUE(SyncWithinDeadline(*manager));
            ASSERT_EQ(ok, manager->Get(nullptr, keys, actual, properties));
            ASSERT_NO_FATAL_FAILURE(ExpectLocations(actual, CacheLocationMapVector(keys.size(), latest)));
            for (const auto &fields : properties) {
                EXPECT_EQ("newest", fields.at("BP#version"));
            }
        }
    }
}

TEST_F(MetaIndexerRocksRecoveryTest, TimedOutPersistentWritesCannotRestoreAnOlderServingView) {
    for (const size_t queues : {1u, 4u}) {
        SCOPED_TRACE(queues);
        const auto path = root + "/superseded-timeout-" + std::to_string(queues);
        MetaIndexer indexer;
        ASSERT_EQ(EC_OK, indexer.Init("persistent-primary-order", PersistentPrimarySyncConfig(path, queues)));
        ASSERT_TRUE(Ready(indexer));
        auto *manager = indexer.backend_manager_.get();
        auto *rocks = dynamic_cast<MetaRocksBackend *>(manager->persistent_backend_.get());
        ASSERT_NE(nullptr, rocks);
        const auto keys = OneKeyPerQueue(queues);
        const auto ok = std::vector<ErrorCode>(keys.size(), EC_OK);
        auto seed = MakeMetadataBatch(keys, {{"seed", Location("seed", "before")}}, {{"BP#version", "before"}});
        ASSERT_TRUE(WriteSucceededOrTimedOut(manager->Put(nullptr, seed), keys.size()));
        ASSERT_TRUE(SyncWithinDeadline(*manager));

        const auto gate = std::make_shared<WriteGate>();
        ReleaseWriteOnExit release{gate};
        rocks->SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });
        auto older = MakeMetadataBatch(keys,
                                       {{"stale", Location("stale", "must-not-return")}},
                                       {{"BP#version", "timed-out"}, {"BP#stale", "must-not-return"}});
        EXPECT_EQ(std::vector<ErrorCode>(keys.size(), EC_TIMEOUT), manager->Upsert(nullptr, older));
        ASSERT_TRUE(gate->Entered());
        rocks->SetBeforeWriteHookForTesting({});
        gate->Release();
        // Complete the old WAL without first driving a Manager repair/read.
        ASSERT_TRUE(SyncWithinDeadline(*rocks));
        const CacheLocationMap latest{{"latest", Location("latest", "newest")}};
        auto newer = MakeMetadataBatch(keys, latest, {{"BP#version", "newest"}});
        ASSERT_TRUE(WriteSucceededOrTimedOut(manager->Put(nullptr, newer), keys.size()));
        ASSERT_TRUE(SyncWithinDeadline(*manager));
        EXPECT_EQ(EC_OK, manager->GetHealth());

        CacheLocationMapVector actual;
        PropertyMapVector properties;
        for (MetaStorageBackend *backend :
             {static_cast<MetaStorageBackend *>(manager->cache_backend_.get()), manager->persistent_backend_.get()}) {
            ASSERT_EQ(ok, backend->Get(nullptr, keys, actual, properties));
            ASSERT_NO_FATAL_FAILURE(ExpectLocations(actual, CacheLocationMapVector(keys.size(), latest)));
            for (const auto &fields : properties) {
                EXPECT_EQ("newest", fields.at("BP#version"));
                EXPECT_EQ(0u, fields.count("BP#stale"));
            }
        }
        ASSERT_TRUE(SyncWithinDeadline(*manager));
        ASSERT_EQ(ok, manager->Get(nullptr, keys, actual, properties));
        ASSERT_NO_FATAL_FAILURE(ExpectLocations(actual, CacheLocationMapVector(keys.size(), latest)));
    }
}

TEST_F(MetaIndexerRocksRecoveryTest, SimpleCachedRocksKeepsTheLatestViewAfterSyncTimeout) {
    const std::string instance = "simple-persistent-primary-timeout";
    const std::string id = "kvs#event_report_l2#mem#127.0.0.1:1";
    const auto locations = [&](const std::string &version) {
        auto location = std::make_shared<CacheLocation>(
            id,
            CLS_SERVING,
            DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
            1,
            std::vector<LocationSpec>{
                LocationSpec("default", "event_report://127.0.0.1:1/mem?s_v=" + version + "&size=7")});
        location->set_create_time(123456789);
        return CacheLocationMap{{id, location}};
    };
    for (const size_t queues : {1u, 4u}) {
        SCOPED_TRACE(queues);
        auto info = std::make_shared<InstanceInfo>();
        info->set_instance_id(instance);
        info->set_location_spec_infos({LocationSpecInfo("default", 4096)});
        info->set_disable_write_session(true);
        MetaIndexer indexer(info);
        ASSERT_EQ(
            EC_OK,
            indexer.Init(instance, PersistentPrimarySyncConfig(root + "/simple-" + std::to_string(queues), queues)));
        ASSERT_TRUE(Ready(indexer));
        EXPECT_FALSE(indexer.SupportsWriteSession());
        auto *manager = indexer.backend_manager_.get();
        EXPECT_FALSE(manager->IsMemoryPrimary());
        auto *rocks = dynamic_cast<MetaRocksBackend *>(manager->persistent_backend_.get());
        ASSERT_NE(nullptr, rocks);
        const auto keys = OneKeyPerQueue(queues);
        const auto ok = std::vector<ErrorCode>(keys.size(), EC_OK);
        auto seed = MakeMetadataBatch(keys, locations("11111111"), {});
        ASSERT_TRUE(WriteSucceededOrTimedOut(manager->Put(nullptr, seed), keys.size()));
        ASSERT_TRUE(SyncWithinDeadline(*manager));
        const auto gate = std::make_shared<WriteGate>();
        ReleaseWriteOnExit release{gate};
        rocks->SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });
        const auto changed = locations("22222222");
        auto update = MakeMetadataBatch(keys, changed, {});
        EXPECT_EQ(std::vector<ErrorCode>(keys.size(), EC_TIMEOUT), manager->Upsert(nullptr, update));
        ASSERT_TRUE(gate->Entered());
        rocks->SetBeforeWriteHookForTesting({});
        gate->Release();
        ASSERT_TRUE(SyncWithinDeadline(*manager));
        EXPECT_EQ(EC_OK, manager->GetHealth());
        CacheLocationMapVector actual;
        PropertyMapVector properties;
        ASSERT_EQ(ok, manager->Get(nullptr, keys, actual, properties));
        ASSERT_NO_FATAL_FAILURE(ExpectLocations(actual, CacheLocationMapVector(keys.size(), changed)));
        for (MetaStorageBackend *backend :
             {static_cast<MetaStorageBackend *>(manager->cache_backend_.get()), manager->persistent_backend_.get()}) {
            ASSERT_EQ(ok, backend->Get(nullptr, keys, actual, properties));
            ASSERT_NO_FATAL_FAILURE(ExpectLocations(actual, CacheLocationMapVector(keys.size(), changed)));
        }
    }
}

TEST_F(MetaIndexerRocksRecoveryTest, CapturedPersistentMaintenanceRouteStillKeepsTimeoutViewsConsistent) {
    for (const size_t queues : {1u, 4u}) {
        for (const bool whole_key : {false, true}) {
            SCOPED_TRACE(queues);
            SCOPED_TRACE(whole_key);
            const auto path =
                root + "/maintenance-timeout-" + std::to_string(queues) + (whole_key ? "-whole" : "-part");
            MetaIndexer indexer;
            ASSERT_EQ(EC_OK, indexer.Init("maintenance-timeout", PersistentPrimarySyncConfig(path, queues)));
            ASSERT_TRUE(Ready(indexer));
            auto *manager = indexer.backend_manager_.get();
            EXPECT_FALSE(manager->IsMemoryPrimary());
            EXPECT_TRUE(manager->UseLocalPrimaryForMaintenance());
            auto *rocks = dynamic_cast<MetaRocksBackend *>(manager->persistent_backend_.get());
            ASSERT_NE(nullptr, rocks);
            const auto keys = OneKeyPerQueue(queues);
            const auto ok = std::vector<ErrorCode>(keys.size(), EC_OK);
            const auto timeout = std::vector<ErrorCode>(keys.size(), EC_TIMEOUT);
            CacheLocationMap before{{"victim", Location("victim", "before")}};
            CacheLocationMap expected;
            if (!whole_key) {
                expected = {{"keep", Location("keep", "retained")}};
                before.insert(expected.begin(), expected.end());
            }
            auto seed = MakeMetadataBatch(keys, before, {{"BP#version", "before"}});
            ASSERT_TRUE(WriteSucceededOrTimedOut(manager->Put(nullptr, seed), keys.size()));
            ASSERT_TRUE(SyncWithinDeadline(*manager));
            const auto gate = std::make_shared<WriteGate>();
            ReleaseWriteOnExit release{gate};
            rocks->SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });
            int32_t reclaimed = 99;
            EXPECT_EQ(timeout,
                      manager->DeleteLocationsForMaintenance(
                          nullptr, keys, LocationIdsPerKey(keys.size(), {"victim"}), reclaimed, false));
            EXPECT_EQ(0, reclaimed);
            ASSERT_TRUE(gate->Entered());
            CacheLocationMapVector actual;
            EXPECT_EQ(timeout, manager->GetLocationsFromPrimary(nullptr, keys, actual));
            rocks->SetBeforeWriteHookForTesting({});
            gate->Release();
            ASSERT_TRUE(SyncWithinDeadline(*manager));
            EXPECT_EQ(EC_OK, manager->GetHealth());
            const auto expected_errors = whole_key ? std::vector<ErrorCode>(keys.size(), EC_NOENT) : ok;
            PropertyMapVector properties;
            ASSERT_EQ(expected_errors, manager->Get(nullptr, keys, actual, properties));
            ASSERT_NO_FATAL_FAILURE(ExpectLocations(actual, CacheLocationMapVector(keys.size(), expected)));
            for (MetaStorageBackend *backend : {static_cast<MetaStorageBackend *>(manager->cache_backend_.get()),
                                                manager->persistent_backend_.get()}) {
                ASSERT_EQ(expected_errors, backend->Get(nullptr, keys, actual, properties));
                ASSERT_NO_FATAL_FAILURE(ExpectLocations(actual, CacheLocationMapVector(keys.size(), expected)));
            }
        }
    }
}

TEST_F(MetaIndexerRocksRecoveryTest, TimedOutIndexerWritesKeepCapacityAlignedWithLocal) {
    RequestContext context("indexer-timeout-capacity");
    const KeyVector keys{0, 1, 2, 3};
    for (const size_t queues : {1u, 4u}) {
        SCOPED_TRACE(queues);
        auto config = PersistentPrimarySyncConfig(root + "/capacity-" + std::to_string(queues), queues);
        config->SetMaxKeyCount(keys.size());
        MetaIndexer indexer;
        ASSERT_EQ(EC_OK, indexer.Init("timeout-capacity", config));
        ASSERT_TRUE(Ready(indexer));
        auto *manager = indexer.backend_manager_.get();
        auto *rocks = dynamic_cast<MetaRocksBackend *>(manager->persistent_backend_.get());
        ASSERT_NE(nullptr, rocks);
        CacheLocationMapVector seed(keys.size(), {{"seed", Location("seed", "before")}});
        PropertyMapVector properties(keys.size());
        ASSERT_TRUE(WriteSucceededOrTimedOut(indexer.Put(&context, keys, seed, properties).error_codes, keys.size()));
        ASSERT_TRUE(SyncWithinDeadline(*manager));
        EXPECT_EQ(4u, indexer.GetKeyCount());
        EXPECT_EQ(4u, indexer.GetLocationCount());

        {
            const auto gate = std::make_shared<WriteGate>();
            ReleaseWriteOnExit release{gate};
            rocks->SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });
            ASSERT_NO_FATAL_FAILURE(ExpectResult(indexer.Delete(&context, {keys[0]}), {EC_TIMEOUT}, EC_ERROR));
            ASSERT_TRUE(gate->Entered());
            CacheLocationMapVector hot;
            PropertyMapVector fields;
            EXPECT_EQ(std::vector<ErrorCode>{EC_NOENT}, manager->cache_backend_->Get(nullptr, {keys[0]}, hot, fields));
            EXPECT_EQ(3u, indexer.GetKeyCount());
            EXPECT_EQ(3u, indexer.GetLocationCount());
            rocks->SetBeforeWriteHookForTesting({});
            gate->Release();
            ASSERT_TRUE(SyncWithinDeadline(*manager));
            EXPECT_EQ(3u, indexer.GetKeyCount());
            EXPECT_EQ(3u, indexer.GetLocationCount());
        }

        int modifier_calls = 0;
        const auto added = Location("replacement", "after");
        const LocationModifierFunc add = [&](const std::vector<ErrorCode> &errors,
                                             const LocationIdVector &,
                                             size_t,
                                             CacheLocationVector &locations,
                                             PropertyMap &) {
            ++modifier_calls;
            EXPECT_EQ(std::vector<ErrorCode>{EC_NOENT}, errors);
            locations[0] = added;
            return LocationModifierResult{MA_OK, {EC_OK}};
        };
        {
            const auto gate = std::make_shared<WriteGate>();
            ReleaseWriteOnExit release{gate};
            rocks->SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });
            const auto result = indexer.ReadModifyWriteTargetLocations(&context, {100}, {{"replacement"}}, add);
            ASSERT_EQ(EC_ERROR, result.ec);
            ASSERT_EQ((std::vector<std::vector<ErrorCode>>{{EC_TIMEOUT}}), result.per_location_error_codes);
            ASSERT_TRUE(gate->Entered());
            EXPECT_EQ(1, modifier_calls);
            CacheLocationMapVector hot;
            PropertyMapVector fields;
            ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager->cache_backend_->Get(nullptr, {100}, hot, fields));
            ASSERT_NO_FATAL_FAILURE(ExpectLocations(hot, {{{"replacement", added}}}));
            EXPECT_EQ(4u, indexer.GetKeyCount());
            EXPECT_EQ(4u, indexer.GetLocationCount());
            rocks->SetBeforeWriteHookForTesting({});
            gate->Release();
            ASSERT_TRUE(SyncWithinDeadline(*manager));
            EXPECT_EQ(4u, indexer.GetKeyCount());
            EXPECT_EQ(4u, indexer.GetLocationCount());
        }
        const auto full = indexer.ReadModifyWriteTargetLocations(&context, {101}, {{"replacement"}}, add);
        EXPECT_EQ(EC_ERROR, full.ec);
        EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{EC_NOSPC}}), full.per_location_error_codes);
        EXPECT_EQ(2, modifier_calls);
        EXPECT_EQ(4u, indexer.GetKeyCount());
        EXPECT_EQ(4u, indexer.GetLocationCount());
    }
}

TEST_F(MetaIndexerRocksRecoveryTest, TimedOutLocationChangesCountTheAppliedLocalViewOnce) {
    RequestContext context("indexer-timeout-locations");
    const LocationModifierFunc erase = [](const std::vector<ErrorCode> &errors,
                                          const LocationIdVector &,
                                          size_t,
                                          CacheLocationVector &,
                                          PropertyMap &) { return LocationModifierResult{MA_DELETE, errors}; };
    for (const size_t queues : {1u, 4u}) {
        SCOPED_TRACE(queues);
        MetaIndexer indexer;
        ASSERT_EQ(EC_OK,
                  indexer.Init("timeout-locations",
                               PersistentPrimarySyncConfig(root + "/locations-" + std::to_string(queues), queues)));
        ASSERT_TRUE(Ready(indexer));
        auto *manager = indexer.backend_manager_.get();
        auto *rocks = dynamic_cast<MetaRocksBackend *>(manager->persistent_backend_.get());
        ASSERT_NE(nullptr, rocks);
        const KeyVector key{OneKeyPerQueue(queues).back()};
        for (const std::string operation : {"upsert", "partial", "last", "maintenance"}) {
            SCOPED_TRACE(operation);
            if (operation == "upsert" || operation == "maintenance") {
                CacheLocationMapVector seed{{{"victim", Location("victim", "before")}}};
                PropertyMapVector properties(1);
                ASSERT_TRUE(WriteSucceededOrTimedOut(indexer.Put(&context, key, seed, properties).error_codes, 1));
                ASSERT_TRUE(SyncWithinDeadline(*manager));
                EXPECT_EQ(1u, indexer.GetKeyCount());
                EXPECT_EQ(1u, indexer.GetLocationCount());
            }
            const auto gate = std::make_shared<WriteGate>();
            ReleaseWriteOnExit release{gate};
            rocks->SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });
            size_t expected_keys = 0, expected_locations = 0;
            if (operation == "upsert") {
                const auto result = indexer.ReadModifyWriteBlock(
                    &context,
                    key,
                    [](const LocationIdVector &, ErrorCode error, size_t, PropertyMap &, CacheLocationMap &locations) {
                        if (error != EC_OK) {
                            return ModifierResult{MA_FAIL, error};
                        }
                        locations.emplace("extra", Location("extra", "added"));
                        return ModifierResult{MA_OK, EC_OK};
                    });
                ASSERT_NO_FATAL_FAILURE(ExpectResult(result, {EC_TIMEOUT}, EC_ERROR));
                expected_keys = 1;
                expected_locations = 2;
            } else {
                const LocationIdsPerKey selected{{operation == "last" ? "extra" : "victim"}};
                const auto result =
                    operation == "maintenance"
                        ? indexer.ReadModifyWriteLocationsForMaintenance(&context, key, selected, erase, true)
                        : indexer.ReadModifyWriteLocation(&context, key, selected, erase, true, false);
                ASSERT_EQ(EC_ERROR, result.ec);
                ASSERT_EQ((std::vector<std::vector<ErrorCode>>{{EC_TIMEOUT}}), result.per_location_error_codes);
                if (operation == "partial") {
                    expected_keys = 1;
                    expected_locations = 1;
                }
            }
            ASSERT_TRUE(gate->Entered());
            CacheLocationMapVector hot;
            PropertyMapVector fields;
            ASSERT_EQ(std::vector<ErrorCode>{expected_keys ? EC_OK : EC_NOENT},
                      manager->cache_backend_->Get(nullptr, key, hot, fields));
            ASSERT_EQ(1u, hot.size());
            EXPECT_EQ(expected_locations, hot[0].size());
            EXPECT_EQ(expected_keys, indexer.GetKeyCount());
            EXPECT_EQ(expected_locations, indexer.GetLocationCount());
            rocks->SetBeforeWriteHookForTesting({});
            gate->Release();
            ASSERT_TRUE(SyncWithinDeadline(*manager));
            EXPECT_EQ(expected_keys, indexer.GetKeyCount());
            EXPECT_EQ(expected_locations, indexer.GetLocationCount());
        }
    }
}

TEST_F(MetaIndexerRocksRecoveryTest, RejectedReservationsDoNotChangeIndexerCounters) {
    RequestContext context("indexer-rejected-capacity");
    for (const size_t queues : {1u, 4u}) {
        SCOPED_TRACE(queues);
        auto config =
            RocksConfig(root + "/rejected-" + std::to_string(queues),
                        "&async_queue_count=" + std::to_string(queues) + "&async_max_size=" + std::to_string(queues) +
                            "&rocksdb_drop_on_queue_full=false");
        config->SetMaxKeyCount(4);
        MetaIndexer indexer;
        ASSERT_EQ(EC_OK, indexer.Init("rejected-capacity", config));
        ASSERT_TRUE(Ready(indexer));
        auto *manager = indexer.backend_manager_.get();
        ASSERT_TRUE(SyncWithinDeadline(*manager));
        auto *rocks = dynamic_cast<MetaRocksBackend *>(manager->persistent_backend_.get());
        ASSERT_NE(nullptr, rocks);
        const KeyType first = 0;
        KeyType rejected = 1;
        while (HashKey(rejected) % queues != HashKey(first) % queues) {
            ++rejected;
        }
        const auto gate = std::make_shared<WriteGate>();
        ReleaseWriteOnExit release{gate};
        rocks->SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });
        CacheLocationMapVector seed{{{"first", Location("first", "accepted")}}};
        PropertyMapVector properties(1);
        ASSERT_NO_FATAL_FAILURE(ExpectResult(indexer.Put(&context, {first}, seed, properties), {EC_OK}));
        ASSERT_TRUE(gate->Entered());
        CacheLocationMapVector candidate{{{"rejected", Location("rejected", "not-applied")}}};
        ASSERT_NO_FATAL_FAILURE(
            ExpectResult(indexer.Put(&context, {rejected}, candidate, properties), {EC_OUT_OF_LIMIT}, EC_ERROR));
        CacheLocationMapVector hot;
        PropertyMapVector fields;
        EXPECT_EQ(std::vector<ErrorCode>{EC_NOENT}, manager->cache_backend_->Get(nullptr, {rejected}, hot, fields));
        EXPECT_EQ(1u, indexer.GetKeyCount());
        EXPECT_EQ(1u, indexer.GetLocationCount());
        rocks->SetBeforeWriteHookForTesting({});
        gate->Release();
        ASSERT_TRUE(SyncWithinDeadline(*manager));
        EXPECT_EQ(1u, indexer.GetKeyCount());
        EXPECT_EQ(1u, indexer.GetLocationCount());
    }
}

TEST_F(MetaIndexerRocksRecoveryTest, RecoverRouteTimeoutDoesNotCountAnUnchangedLocalView) {
    RequestContext context("indexer-recover-timeout-counters");
    for (const size_t queues : {1u, 4u}) {
        SCOPED_TRACE(queues);
        MetaIndexer indexer;
        ASSERT_EQ(
            EC_OK,
            indexer.Init("recover-timeout-counters",
                         PersistentPrimarySyncConfig(root + "/recover-counter-" + std::to_string(queues), queues)));
        ASSERT_TRUE(Ready(indexer));
        auto *manager = indexer.backend_manager_.get();
        auto *rocks = dynamic_cast<MetaRocksBackend *>(manager->persistent_backend_.get());
        ASSERT_NE(nullptr, rocks);
        ASSERT_TRUE(SyncWithinDeadline(*manager));
        const auto write_calls = std::make_shared<std::atomic<size_t>>(0);
        rocks->SetBeforeWriteHookForTesting([write_calls] {
            write_calls->fetch_add(1);
            return EC_OK;
        });
        // Recover rejects before writing; a timeout must not imply a Local mutation.
        manager->recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover);
        CacheLocationMapVector candidate{{{"candidate", Location("candidate", "persistent-only")}}};
        PropertyMapVector properties(1);
        const auto result = indexer.Put(&context, {42}, candidate, properties);
        manager->recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);
        ASSERT_NO_FATAL_FAILURE(ExpectResult(result, {EC_TIMEOUT}, EC_ERROR));
        EXPECT_EQ(0u, write_calls->load());
        EXPECT_NE(EC_IO_ERROR, manager->GetHealth());
        EXPECT_NE(EC_CORRUPTION, manager->GetHealth());
        CacheLocationMapVector hot;
        PropertyMapVector fields;
        EXPECT_EQ(std::vector<ErrorCode>{EC_NOENT}, manager->cache_backend_->Get(nullptr, {42}, hot, fields));
        EXPECT_EQ(0u, indexer.GetKeyCount());
        EXPECT_EQ(0u, indexer.GetLocationCount());
        ASSERT_TRUE(SyncWithinDeadline(*manager));
        EXPECT_EQ(0u, write_calls->load());
        EXPECT_EQ(0u, indexer.GetKeyCount());
        EXPECT_EQ(0u, indexer.GetLocationCount());
        rocks->SetBeforeWriteHookForTesting({});
    }
}

TEST_F(MetaIndexerRocksRecoveryTest, MixedNoopCannotConfirmAnEarlierTimedOutPartialDelete) {
    constexpr size_t sync_timeout_ms = 5000;
    RequestContext context("mixed-noop-delete-completion");
    for (const size_t queues : {1u, 4u}) {
        SCOPED_TRACE(queues);
        MetaIndexer indexer;
        ASSERT_EQ(EC_OK,
                  indexer.Init("mixed-noop-delete",
                               PersistentPrimarySyncConfig(
                                   root + "/mixed-noop-" + std::to_string(queues), queues, sync_timeout_ms)));
        ASSERT_TRUE(Ready(indexer));
        auto *manager = indexer.backend_manager_.get();
        auto *rocks = dynamic_cast<MetaRocksBackend *>(manager->persistent_backend_.get());
        ASSERT_NE(nullptr, rocks);
        auto seed = MakeMetadataBatch({42}, {{"victim", Location("victim", "before")}}, {});
        ASSERT_TRUE(WriteSucceededOrTimedOut(manager->Put(&context, seed), 1));
        ASSERT_TRUE(SyncWithinDeadline(*manager));
        std::vector<bool> exists;
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager->cache_backend_->Exists(nullptr, {42}, exists));
        ASSERT_EQ(std::vector<bool>{true}, exists);

        const auto gate = std::make_shared<WriteGate>();
        rocks->SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });
        std::vector<ErrorCode> results;
        int32_t reclaimed = 99;
        MetaStorageBackendManager::WriteOutcome outcome;
        std::atomic<bool> finished{false};
        std::thread worker;
        ReleaseWriteAndJoinOnExit release{gate, worker};
        const auto begin = Clock::now();
        worker = std::thread([&] {
            results = manager->Delete(&context, {42, 42}, {{"victim"}, {}}, reclaimed, &outcome);
            finished.store(true, std::memory_order_release);
        });
        ASSERT_TRUE(gate->Entered());

        bool whole_key_deleted = false;
        const auto deletion_deadline = Clock::now() + std::chrono::seconds(15);
        while (Clock::now() < deletion_deadline && !finished.load(std::memory_order_acquire)) {
            const auto errors = manager->cache_backend_->Exists(nullptr, {42}, exists);
            if (errors == std::vector<ErrorCode>{EC_OK} && exists.size() == 1 && !exists[0]) {
                whole_key_deleted = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        // Reaching the recursive whole-key delete proves the partial WAL wait already timed out.
        ASSERT_TRUE(whole_key_deleted);
        rocks->SetBeforeWriteHookForTesting({});
        gate->Release();
        const auto completion_deadline = Clock::now() + std::chrono::seconds(15);
        while (Clock::now() < completion_deadline && !finished.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        ASSERT_TRUE(finished.load(std::memory_order_acquire));
        worker.join();
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - begin).count();
        // Two WAL timeouts would take at least twice this deadline; the recursive WAL must complete.
        EXPECT_LT(elapsed_ms, static_cast<int64_t>(2 * sync_timeout_ms));
        EXPECT_EQ((std::vector<ErrorCode>{EC_TIMEOUT, EC_OK}), results);
        EXPECT_EQ(0, reclaimed);
        EXPECT_EQ(1, outcome.local_reclaimed_count);
        ASSERT_TRUE(SyncWithinDeadline(*manager));
        CacheLocationMapVector persisted;
        PropertyMapVector properties;
        EXPECT_EQ(std::vector<ErrorCode>{EC_NOENT},
                  manager->persistent_backend_->Get(nullptr, {42}, persisted, properties));
    }
}

TEST_F(MetaIndexerRocksRecoveryTest, QueueOverflowPolicyControlsLocalWritesAndRecoversOnlyPersistedKeys) {
    RequestContext context("native-rocks-queue-overflow");
    const KeyVector keys{1, 2};
    const CacheLocationMapVector expected{{{"first", Location("first", "persisted")}},
                                          {{"second", Location("second", "not-persisted")}}};
    for (const std::string setting : {"", "false", "true"}) {
        const bool drop = setting != "false";
        const std::string instance = setting.empty() ? "default-instance" : setting + "-instance";
        SCOPED_TRACE(instance);
        const auto config =
            RocksConfig(root, "&async_max_size=1" + (setting.empty() ? "" : "&rocksdb_drop_on_queue_full=" + setting));
        {
            MetaIndexer writer;
            ASSERT_EQ(EC_OK, writer.Init(instance, config));
            ASSERT_TRUE(Ready(writer));
            ASSERT_TRUE(writer.SyncAll());
            auto *rocks = dynamic_cast<MetaRocksBackend *>(writer.backend_manager_->persistent_backend_.get());
            ASSERT_NE(nullptr, rocks);
            const auto gate = std::make_shared<WriteGate>();
            ReleaseWriteOnExit release{gate};
            rocks->SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });

            CacheLocationMapVector first{expected[0]};
            PropertyMapVector first_properties{{{"BP#value", "persisted"}}};
            ASSERT_NO_FATAL_FAILURE(ExpectResult(writer.Put(&context, {1}, first, first_properties), {EC_OK}));
            ASSERT_TRUE(gate->Entered());
            CacheLocationMapVector second{expected[1]};
            PropertyMapVector second_properties{{{"BP#value", "not-persisted"}}};
            ASSERT_NO_FATAL_FAILURE(ExpectResult(writer.Put(&context, {2}, second, second_properties),
                                                 {drop ? EC_OK : EC_OUT_OF_LIMIT},
                                                 drop ? EC_OK : EC_ERROR));

            CacheLocationMapVector queried;
            PropertyMapVector properties;
            const std::vector<ErrorCode> errors{EC_OK, drop ? EC_OK : EC_NOENT};
            ASSERT_NO_FATAL_FAILURE(
                ExpectResult(writer.Get(&context, keys, queried, properties), errors, drop ? EC_OK : EC_PARTIAL_OK));
            ASSERT_NO_FATAL_FAILURE(
                ExpectLocations(queried, drop ? expected : CacheLocationMapVector{expected[0], {}}));
            ASSERT_TRUE(writer.backend_manager_->cache_backend_);
            CacheLocationMapVector hot;
            PropertyMapVector hot_properties;
            ASSERT_EQ(errors, writer.backend_manager_->cache_backend_->Get(&context, keys, hot, hot_properties));
            ASSERT_NO_FATAL_FAILURE(ExpectLocations(hot, queried));
            EXPECT_EQ(EC_OK, writer.GetHealth());
            EXPECT_EQ(drop ? 1 : 0, rocks->GetAsyncWriteStats().dropped_key_count);
            EXPECT_EQ(0, rocks->GetAsyncWriteStats().dropped_key_count);

            gate->Release();
            EXPECT_EQ(!drop, writer.SyncAll());
            EXPECT_EQ(EC_OK, writer.GetHealth());
        }
        {
            MetaIndexer recovered;
            ASSERT_EQ(EC_OK, recovered.Init(instance, config));
            ASSERT_TRUE(Ready(recovered));
            CacheLocationMapVector hot;
            PropertyMapVector properties;
            ASSERT_TRUE(recovered.backend_manager_->cache_backend_);
            ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT}),
                      recovered.backend_manager_->cache_backend_->Get(&context, keys, hot, properties));
            ASSERT_NO_FATAL_FAILURE(ExpectLocations(hot, {expected[0], {}}));
            EXPECT_EQ("persisted", properties[0].at("BP#value"));
            CacheLocationMapVector queried;
            ASSERT_NO_FATAL_FAILURE(
                ExpectResult(recovered.Get(&context, keys, queried, properties), {EC_OK, EC_NOENT}, EC_PARTIAL_OK));
            ASSERT_NO_FATAL_FAILURE(ExpectLocations(queried, hot));
            EXPECT_TRUE(recovered.SyncAll());
            EXPECT_EQ(EC_OK, recovered.GetHealth());
        }
    }
}
TEST_F(MetaIndexerRocksRecoveryTest, ProductionFactoryRecoversHotLocationsPropertiesAndDeletesWithoutRevival) {
    RequestContext context("native-rocks-recovery");
    const auto config = RocksConfig(root);
    const KeyVector keys{-3, 0, 19};
    CacheLocationMapVector expected{
        {{"main", Location("main", "first-main")}, {"secondary", Location("secondary", "first-secondary")}},
        {{"middle", Location("middle", "middle-value")}},
        {{"last", Location("last", "last-value")}}};
    const PropertyMapVector expected_properties{
        {{"BP#owner", "first"}, {"BP#stable", "preserved"}}, {{"BP#owner", "middle"}}, {{"BP#owner", "last"}}};
    {
        MetaIndexer writer;
        ASSERT_EQ(EC_OK, writer.Init("instance-a", config));
        ASSERT_TRUE(Ready(writer));
        EXPECT_EQ(META_CACHED_BACKEND_TYPE_STR, writer.GetStorageBackendConfig().first);
        auto locations = expected;
        auto properties = expected_properties;
        ASSERT_NO_FATAL_FAILURE(ExpectResult(writer.Put(&context, keys, locations, properties), {EC_OK, EC_OK, EC_OK}));
        const auto added = Location("added", "added-through-native-rmw");
        const auto modified = writer.ReadModifyWriteBlock(&context,
                                                          {-3},
                                                          [&](const LocationIdVector &,
                                                              ErrorCode error,
                                                              size_t,
                                                              PropertyMap &fields,
                                                              CacheLocationMap &new_locations) {
                                                              if (error != EC_OK) {
                                                                  return ModifierResult{MA_FAIL, error};
                                                              }
                                                              fields["BP#changed"] = "after";
                                                              new_locations.emplace("added", added);
                                                              return ModifierResult{MA_OK, EC_OK};
                                                          });
        ASSERT_NO_FATAL_FAILURE(ExpectResult(modified, {EC_OK}));
        expected[0].emplace("added", added);
        writer.PersistMetaData();
        ASSERT_TRUE(writer.SyncAll());
        EXPECT_EQ(3u, writer.GetKeyCount());
    }
    {
        MetaIndexer recovered;
        ASSERT_EQ(EC_OK, recovered.Init("instance-a", config));
        ASSERT_TRUE(Ready(recovered));
        EXPECT_EQ(3u, recovered.GetKeyCount());
        // Read the actual production local backend to prove recovery populated
        // it; a successful disk fallback alone must not satisfy this regression.
        ASSERT_TRUE(recovered.backend_manager_->cache_backend_);
        EXPECT_EQ(META_LOCAL_BACKEND_TYPE_STR, recovered.backend_manager_->cache_backend_->GetStorageType());
        CacheLocationMapVector hot;
        PropertyMapVector hot_properties;
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}),
                  recovered.backend_manager_->cache_backend_->Get(&context, keys, hot, hot_properties));
        ASSERT_NO_FATAL_FAILURE(ExpectLocations(hot, expected));
        CacheLocationMapVector queried;
        PropertyMapVector queried_properties;
        ASSERT_NO_FATAL_FAILURE(
            ExpectResult(recovered.Get(&context, keys, queried, queried_properties), {EC_OK, EC_OK, EC_OK}));
        ASSERT_NO_FATAL_FAILURE(ExpectLocations(queried, expected));
        EXPECT_EQ("preserved", queried_properties[0].at("BP#stable"));
        EXPECT_EQ("after", queried_properties[0].at("BP#changed"));
        PropertyMapVector selected;
        ASSERT_NO_FATAL_FAILURE(
            ExpectResult(recovered.GetProperties(&context, {-3}, {"BP#owner", "BP#changed"}, selected), {EC_OK}));
        EXPECT_EQ((PropertyMap{{"BP#owner", "first"}, {"BP#changed", "after"}}), selected[0]);
        ASSERT_NO_FATAL_FAILURE(ExpectResult(recovered.Delete(&context, {0}), {EC_OK}));
        const LocationModifierFunc erase = [](const std::vector<ErrorCode> &errors,
                                              const LocationIdVector &,
                                              size_t,
                                              CacheLocationVector &,
                                              PropertyMap &) { return LocationModifierResult{MA_DELETE, errors}; };
        const auto deleted = recovered.ReadModifyWriteLocation(&context, {-3}, {{"secondary"}}, erase, true, false);
        ASSERT_EQ(EC_OK, deleted.ec);
        ASSERT_EQ((std::vector<std::vector<ErrorCode>>{{EC_OK}}), deleted.per_location_error_codes);
        expected[0].erase("secondary");
        recovered.PersistMetaData();
        ASSERT_TRUE(recovered.SyncAll());
        // The same disk root isolates keys and metadata counters by Instance.
        MetaIndexer isolated;
        ASSERT_EQ(EC_OK, isolated.Init("instance-b", config));
        ASSERT_TRUE(Ready(isolated));
        std::vector<bool> exists;
        ASSERT_NO_FATAL_FAILURE(ExpectResult(isolated.Exist(&context, {-3}, exists), {EC_OK}));
        ASSERT_FALSE(exists[0]);
        CacheLocationMapVector own_locations{{{"isolated", Location("isolated", "other-instance")}}};
        PropertyMapVector own_properties{{{"BP#owner", "other-instance"}}};
        ASSERT_NO_FATAL_FAILURE(ExpectResult(isolated.Put(&context, {-3}, own_locations, own_properties), {EC_OK}));
        isolated.PersistMetaData();
        ASSERT_TRUE(isolated.SyncAll());
    }
    {
        MetaIndexer recovered, isolated;
        ASSERT_EQ(EC_OK, recovered.Init("instance-a", config));
        ASSERT_EQ(EC_OK, isolated.Init("instance-b", config));
        ASSERT_TRUE(Ready(recovered));
        ASSERT_TRUE(Ready(isolated));
        CacheLocationMapVector locations;
        PropertyMapVector properties;
        ASSERT_NO_FATAL_FAILURE(ExpectResult(
            recovered.Get(&context, {-3, 0, 19}, locations, properties), {EC_OK, EC_NOENT, EC_OK}, EC_PARTIAL_OK));
        ASSERT_NO_FATAL_FAILURE(ExpectLocations(locations, {expected[0], {}, expected[2]}));
        EXPECT_EQ("after", properties[0].at("BP#changed"));
        EXPECT_EQ(2u, recovered.GetKeyCount());
        ASSERT_NO_FATAL_FAILURE(ExpectResult(isolated.Get(&context, {-3}, locations, properties), {EC_OK}));
        EXPECT_EQ(1u, locations[0].count("isolated"));
        EXPECT_EQ("other-instance", properties[0].at("BP#owner"));
        EXPECT_EQ(1u, isolated.GetKeyCount());
    }
}
TEST_F(MetaIndexerRocksRecoveryTest, RetireWaitsForMetadataDeletionAndRetainsFailedBackend) {
    const auto config = RocksConfig(root);
    FieldMap persisted;
    std::atomic<size_t> writes{0};
    {
        MetaIndexer indexer;
        ASSERT_EQ(EC_OK, indexer.Init("retire-instance", config));
        ASSERT_TRUE(Ready(indexer));
        indexer.PersistMetaData();
        ASSERT_TRUE(indexer.SyncAll());
        auto *manager = indexer.backend_manager_.get();
        ASSERT_EQ(EC_OK, manager->GetMetaData(persisted));
        ASSERT_FALSE(persisted.empty());
        auto *rocks = dynamic_cast<MetaRocksBackend *>(manager->persistent_backend_.get());
        ASSERT_NE(nullptr, rocks);
        rocks->SetBeforeWriteHookForTesting([&] {
            ++writes;
            return EC_IO_ERROR;
        });

        EXPECT_EQ(EC_ERROR, indexer.Retire());
        EXPECT_EQ(1u, writes.load());
        EXPECT_EQ(manager, indexer.backend_manager_.get());
        EXPECT_EQ(EC_IO_ERROR, indexer.GetHealth());
        EXPECT_FALSE(indexer.IsRetiring());
        EXPECT_TRUE(std::filesystem::is_directory(root));
        EXPECT_EQ(EC_ERROR, indexer.Retire());
        EXPECT_EQ(manager, indexer.backend_manager_.get());
    }
    {
        MetaIndexer recovered;
        ASSERT_EQ(EC_OK, recovered.Init("retire-instance", config));
        ASSERT_TRUE(Ready(recovered));
        FieldMap actual;
        ASSERT_EQ(EC_OK, recovered.backend_manager_->GetMetaData(actual));
        EXPECT_EQ(persisted, actual);
        ASSERT_EQ(EC_OK, recovered.Retire());
        EXPECT_EQ(nullptr, recovered.backend_manager_);
        EXPECT_TRUE(std::filesystem::is_empty(root));
    }
    MetaIndexer empty;
    ASSERT_EQ(EC_OK, empty.Init("retire-instance", config));
    ASSERT_TRUE(Ready(empty));
    FieldMap actual;
    EXPECT_EQ(EC_NOENT, empty.backend_manager_->GetMetaData(actual));
}

TEST_F(MetaIndexerRocksRecoveryTest, RetireCleanupFailureKeepsThePreparedBackendForRetry) {
    MetaIndexer indexer;
    ASSERT_EQ(EC_OK, indexer.Init("retire-instance", RocksConfig(root)));
    ASSERT_TRUE(Ready(indexer));
    indexer.PersistMetaData();
    ASSERT_TRUE(indexer.SyncAll());
    auto *manager = indexer.backend_manager_.get();
    const auto entry = std::filesystem::directory_iterator(root);
    ASSERT_NE(std::filesystem::directory_iterator{}, entry);
    const auto path = entry->path();
    const auto marker = path / "operator-marker";
    ASSERT_TRUE(std::filesystem::create_directory(marker));

    EXPECT_EQ(EC_IO_ERROR, indexer.Retire());
    EXPECT_EQ(manager, indexer.backend_manager_.get());
    EXPECT_TRUE(indexer.IsRetiring());
    EXPECT_TRUE(std::filesystem::is_directory(marker));
    EXPECT_FALSE(std::filesystem::exists(path / "CURRENT"));
    EXPECT_EQ(EC_IO_ERROR, indexer.Retire());
    EXPECT_EQ(manager, indexer.backend_manager_.get());

    ASSERT_TRUE(std::filesystem::remove(marker));
    EXPECT_EQ(EC_OK, indexer.Retire());
    EXPECT_EQ(nullptr, indexer.backend_manager_);
    EXPECT_FALSE(std::filesystem::exists(path));
}

TEST_F(MetaIndexerRocksRecoveryTest, FailedRetirementDoesNotRewriteMetadataDuringDestruction) {
    std::filesystem::path path;
    {
        MetaIndexer indexer;
        ASSERT_EQ(EC_OK, indexer.Init("retire-instance", RocksConfig(root)));
        ASSERT_TRUE(Ready(indexer));
        indexer.PersistMetaData();
        ASSERT_TRUE(indexer.SyncAll());
        const auto entry = std::filesystem::directory_iterator(root);
        ASSERT_NE(std::filesystem::directory_iterator{}, entry);
        path = entry->path();
        ASSERT_TRUE(std::filesystem::create_directory(path / "operator-marker"));
        ASSERT_EQ(EC_IO_ERROR, indexer.Retire());
        EXPECT_TRUE(indexer.IsRetiring());
    }
    EXPECT_TRUE(std::filesystem::is_directory(path / "operator-marker"));
    EXPECT_FALSE(std::filesystem::exists(path / "CURRENT"));
}

TEST_F(MetaIndexerRocksRecoveryTest, SynchronizedPrefixSurvivesSigkillWithoutRunningDestructors) {
    constexpr const char *path_variable = "KVCM_ROCKS_RECOVERY_CHILD_PATH";
    constexpr const char *fd_variable = "KVCM_ROCKS_RECOVERY_CHILD_FD";
    if (const char *child_path = std::getenv(path_variable)) {
        RequestContext context("native-rocks-crash-child");
        MetaIndexer writer;
        ASSERT_EQ(EC_OK, writer.Init("crash-instance", RocksConfig(child_path)));
        ASSERT_TRUE(Ready(writer));
        CacheLocationMapVector locations{{{"durable", Location("durable", "wal-recovered")}}};
        PropertyMapVector properties{{{"BP#owner", "durable-child"}}};
        ASSERT_NO_FATAL_FAILURE(ExpectResult(writer.Put(&context, {77}, locations, properties), {EC_OK}));
        writer.PersistMetaData();
        ASSERT_TRUE(writer.SyncAll());
        const char *fd_text = std::getenv(fd_variable);
        ASSERT_NE(nullptr, fd_text);
        const int descriptor = std::atoi(fd_text);
        ASSERT_EQ(1, write(descriptor, "R", 1));
        for (;;) {
            pause();
        }
    }
    int descriptors[2];
    ASSERT_EQ(0, pipe(descriptors));
    std::vector<std::string> environment;
    for (char **entry = environ; *entry; ++entry) {
        const std::string value(*entry);
        if (value.compare(0, std::strlen(path_variable) + 1, std::string(path_variable) + "=") != 0 &&
            value.compare(0, std::strlen(fd_variable) + 1, std::string(fd_variable) + "=") != 0) {
            environment.push_back(value);
        }
    }
    environment.push_back(std::string(path_variable) + "=" + root);
    environment.push_back(std::string(fd_variable) + "=" + std::to_string(descriptors[1]));
    std::vector<char *> variables;
    for (auto &entry : environment) {
        variables.push_back(entry.data());
    }
    variables.push_back(nullptr);
    char executable[] = "/proc/self/exe";
    char filter[] =
        "--gtest_filter=MetaIndexerRocksRecoveryTest.SynchronizedPrefixSurvivesSigkillWithoutRunningDestructors";
    char *arguments[]{executable, filter, nullptr};
    posix_spawn_file_actions_t actions;
    ASSERT_EQ(0, posix_spawn_file_actions_init(&actions));
    ASSERT_EQ(0, posix_spawn_file_actions_addclose(&actions, descriptors[0]));
    pid_t child = -1;
    const auto spawned = posix_spawn(&child, executable, &actions, nullptr, arguments, variables.data());
    posix_spawn_file_actions_destroy(&actions);
    close(descriptors[1]);
    if (spawned != 0) {
        close(descriptors[0]);
        ASSERT_EQ(0, spawned);
        return;
    }
    pollfd ready{descriptors[0], POLLIN, 0};
    int polled;
    do {
        polled = poll(&ready, 1, 30000);
    } while (polled < 0 && errno == EINTR);
    char acknowledgement = 0;
    const auto received = polled > 0 ? read(descriptors[0], &acknowledgement, 1) : -1;
    close(descriptors[0]);
    const int killed = kill(child, SIGKILL);
    int status = 0;
    pid_t waited;
    do {
        waited = waitpid(child, &status, 0);
    } while (waited < 0 && errno == EINTR);
    ASSERT_EQ(1, received) << "child did not finish SyncAll before termination";
    ASSERT_EQ('R', acknowledgement);
    ASSERT_EQ(0, killed);
    ASSERT_EQ(child, waited);
    ASSERT_TRUE(WIFSIGNALED(status));
    ASSERT_EQ(SIGKILL, WTERMSIG(status));
    RequestContext context("native-rocks-crash-recovery");
    MetaIndexer recovered;
    ASSERT_EQ(EC_OK, recovered.Init("crash-instance", RocksConfig(root)));
    ASSERT_TRUE(Ready(recovered));
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_NO_FATAL_FAILURE(ExpectResult(recovered.Get(&context, {77}, locations, properties), {EC_OK}));
    ASSERT_EQ(1u, locations[0].count("durable"));
    EXPECT_EQ("wal-recovered", locations[0].at("durable")->location_specs()[0].uri());
    EXPECT_EQ("durable-child", properties[0].at("BP#owner"));
    EXPECT_EQ(1u, recovered.GetKeyCount());
    // This proves only the explicitly synchronized prefix, not an unpersisted
    // memory acknowledgement or survival of host power loss.
}
TEST_F(MetaIndexerRocksRecoveryTest, FullLaterQueuePreservesAtomicAdmissionBeforeChangingLocal) {
    KeyVector free_lane, busy_lane;
    for (KeyType key = 0; free_lane.empty() || busy_lane.size() < 2; ++key) {
        if (HashKey(key) % 2 == 0 && free_lane.empty()) {
            free_lane.push_back(key);
        } else if (HashKey(key) % 2 == 1 && busy_lane.size() < 2) {
            busy_lane.push_back(key);
        }
    }
    RequestContext context("native-rocks-multiple-queues-overflow");
    for (const bool drop : {false, true}) {
        SCOPED_TRACE(drop);
        const std::string instance = drop ? "drop-instance" : "strict-instance";
        const auto config = RocksConfig(root,
                                        "&async_queue_count=2&async_max_size=2&rocksdb_drop_on_queue_full=" +
                                            std::string(drop ? "true" : "false"));
        {
            MetaIndexer writer;
            ASSERT_EQ(EC_OK, writer.Init(instance, config));
            ASSERT_TRUE(Ready(writer));
            ASSERT_TRUE(writer.SyncAll());
            auto *rocks = dynamic_cast<MetaRocksBackend *>(writer.backend_manager_->persistent_backend_.get());
            ASSERT_NE(nullptr, rocks);
            const auto gate = std::make_shared<WriteGate>();
            ReleaseWriteOnExit release{gate};
            rocks->SetBeforeWriteHookForTesting(1, [gate] { return gate->Wait(); });
            CacheLocationMapVector first{{{"first", Location("first", "persisted")}}};
            PropertyMapVector first_properties{{{"BP#v", "persisted"}}};
            ASSERT_NO_FATAL_FAILURE(
                ExpectResult(writer.Put(&context, {busy_lane[0]}, first, first_properties), {EC_OK}));
            ASSERT_TRUE(gate->Entered());
            const KeyVector requested{free_lane[0], busy_lane[1]};
            CacheLocationMapVector locations{{{"free", Location("free", "new-free")}},
                                             {{"busy", Location("busy", "new-busy")}}};
            const auto expected_locations = locations;
            PropertyMapVector properties(2, {{"BP#v", "new"}});
            ASSERT_NO_FATAL_FAILURE(ExpectResult(writer.Put(&context, requested, locations, properties),
                                                 std::vector<ErrorCode>(2, drop ? EC_OK : EC_OUT_OF_LIMIT),
                                                 drop ? EC_OK : EC_ERROR));
            CacheLocationMapVector hot;
            PropertyMapVector hot_properties;
            ASSERT_EQ(std::vector<ErrorCode>(2, drop ? EC_OK : EC_NOENT),
                      writer.backend_manager_->cache_backend_->Get(&context, requested, hot, hot_properties));
            ASSERT_NO_FATAL_FAILURE(ExpectLocations(hot, drop ? expected_locations : CacheLocationMapVector(2)));
            EXPECT_EQ(drop ? 3u : 1u, writer.GetKeyCount());
            const auto stats = rocks->GetAsyncWriteStats();
            EXPECT_EQ(1, stats.max_async_queue_size);
            EXPECT_EQ(drop ? 2 : 0, stats.dropped_key_count);
            if (drop) {
                for (const bool force_enqueue : {false, true}) {
                    writer.backend_manager_->force_deleting_async_enqueue_ = force_enqueue;
                    BatchMetaData deleting;
                    deleting.batch_keys = requested;
                    deleting.batch_indexs = {0, 1};
                    deleting.batch_locations = hot;
                    deleting.batch_properties = hot_properties;
                    deleting.batch_secondary_admission_indices = {0, 1};
                    for (size_t i = 0; i < hot.size(); ++i) {
                        auto location = std::make_shared<CacheLocation>(*hot[i].begin()->second);
                        location->set_status(CLS_DELETING);
                        deleting.batch_locations[i][location->id()] = std::move(location);
                        deleting.batch_properties[i]["BP#v"] = "must-not-change";
                    }
                    EXPECT_EQ(std::vector<ErrorCode>(2, EC_OUT_OF_LIMIT),
                              writer.backend_manager_->Upsert(&context, deleting));
                    CacheLocationMapVector unchanged;
                    PropertyMapVector unchanged_properties;
                    ASSERT_EQ(std::vector<ErrorCode>(2, EC_OK),
                              writer.backend_manager_->cache_backend_->Get(
                                  &context, requested, unchanged, unchanged_properties));
                    ASSERT_NO_FATAL_FAILURE(ExpectLocations(unchanged, hot));
                    for (const auto &fields : unchanged_properties) {
                        EXPECT_EQ("new", fields.at("BP#v"));
                    }
                    EXPECT_EQ(0, rocks->GetAsyncWriteStats().dropped_key_count);
                    EXPECT_EQ(1, rocks->GetAsyncWriteStats().max_async_queue_size);
                }
            }
            if (!drop) {
                CacheLocationMapVector retry{{{"free", Location("free", "admitted-after-rejection")}}};
                PropertyMapVector retry_properties{{{"BP#v", "retry"}}};
                ASSERT_NO_FATAL_FAILURE(
                    ExpectResult(writer.Put(&context, free_lane, retry, retry_properties), {EC_OK}));
            }
            gate->Release();
            EXPECT_EQ(!drop, writer.SyncAll());
        }
        MetaIndexer recovered;
        ASSERT_EQ(EC_OK, recovered.Init(instance, config));
        ASSERT_TRUE(Ready(recovered));
        CacheLocationMapVector hot;
        PropertyMapVector properties;
        ASSERT_EQ(
            (std::vector<ErrorCode>{drop ? EC_NOENT : EC_OK, EC_NOENT}),
            recovered.backend_manager_->cache_backend_->Get(&context, {free_lane[0], busy_lane[1]}, hot, properties));
        EXPECT_TRUE(recovered.SyncAll());
    }
}

TEST_F(MetaIndexerRocksRecoveryTest, LocalIndexAndCountersRecoverAcrossSingleAndMultipleQueueFormats) {
    KeyVector keys;
    for (KeyType key = 0; keys.size() < 8; ++key) {
        keys.push_back(key);
    }
    CacheLocationMapVector expected;
    for (auto key : keys) {
        const auto id = "location-" + std::to_string(key);
        expected.push_back({{id, Location(id, "persisted-" + std::to_string(key))}});
    }
    RequestContext context("native-rocks-queue-format-recovery");
    size_t previous = 0;
    for (const size_t lanes : {1u, 2u, 4u, 1u}) {
        SCOPED_TRACE(lanes);
        MetaIndexer indexer;
        ASSERT_EQ(EC_OK,
                  indexer.Init("format-instance", RocksConfig(root, "&async_queue_count=" + std::to_string(lanes))));
        ASSERT_TRUE(Ready(indexer));
        if (previous == 0) {
            auto locations = expected;
            PropertyMapVector properties(keys.size(), {{"BP#version", "0"}});
            ASSERT_NO_FATAL_FAILURE(ExpectResult(indexer.Put(&context, keys, locations, properties),
                                                 std::vector<ErrorCode>(keys.size(), EC_OK)));
        } else {
            CacheLocationMapVector hot;
            PropertyMapVector properties;
            ASSERT_EQ(std::vector<ErrorCode>(keys.size(), EC_OK),
                      indexer.backend_manager_->cache_backend_->Get(&context, keys, hot, properties));
            ASSERT_NO_FATAL_FAILURE(ExpectLocations(hot, expected));
            for (const auto &fields : properties) {
                ASSERT_EQ(1u, fields.count("BP#version"));
                EXPECT_EQ(std::to_string(previous), fields.at("BP#version"));
            }
        }
        EXPECT_EQ(keys.size(), indexer.GetKeyCount());
        EXPECT_EQ(keys.size(), indexer.GetLocationCount());
        ++previous;
        ASSERT_NO_FATAL_FAILURE(ExpectResult(
            indexer.ReadModifyWriteBlock(
                &context,
                keys,
                [&](const LocationIdVector &, ErrorCode error, size_t, PropertyMap &fields, CacheLocationMap &) {
                    if (error != EC_OK) {
                        return ModifierResult{MA_FAIL, error};
                    }
                    fields["BP#version"] = std::to_string(previous);
                    return ModifierResult{MA_OK, EC_OK};
                }),
            std::vector<ErrorCode>(keys.size(), EC_OK)));
        indexer.PersistMetaData();
        ASSERT_TRUE(indexer.SyncAll());
    }
}
} // namespace
} // namespace kv_cache_manager
