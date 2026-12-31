#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <future>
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

#include "src/master/common/env_util.h"
#include "src/master/common/request_context.h"
#include "src/master/common/unittest.h"
#include "src/master/config/meta_cache_sizing.h"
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
        if (!indexer.IsRecovering()) {
            return true;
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
TEST_F(MetaIndexerRocksRecoveryTest, MemoryPrimaryOverflowKeepsTheLocalViewAndRecoversOnlyPersistedRecords) {
    ScopedEnv local_cap("KVCM_META_LOCAL_BATCH_KEY_SIZE", "8");
    RequestContext context("native-rocks-queue-overflow");
    const auto config = RocksConfig(root, "&async_max_size=1");
    const CacheLocationMapVector expected{{{"first", Location("first", "persisted")}},
                                          {{"second", Location("second", "not-persisted")}}};
    {
        MetaIndexer writer;
        ASSERT_EQ(EC_OK, writer.Init("instance", config));
        ASSERT_TRUE(Ready(writer));
        EXPECT_EQ(8u, writer.GetEffectiveBatchKeySize(true));
        EXPECT_EQ(8u, writer.GetEffectiveBatchKeySize(false));
        ASSERT_TRUE(writer.SyncAll());
        auto *rocks = dynamic_cast<MetaRocksBackend *>(writer.backend_manager_->persistent_backend_.get());
        ASSERT_NE(nullptr, rocks);
        const auto gate = std::make_shared<WriteGate>();
        ReleaseWriteOnExit release{gate};
        rocks->SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });
        CacheLocationMapVector first{expected[0]}, second{expected[1]};
        PropertyMapVector first_properties{{{"BP#value", "persisted"}}};
        PropertyMapVector second_properties{{{"BP#value", "not-persisted"}}};
        ASSERT_NO_FATAL_FAILURE(ExpectResult(writer.Put(&context, {1}, first, first_properties), {EC_OK}));
        ASSERT_TRUE(gate->Entered());
        ASSERT_NO_FATAL_FAILURE(ExpectResult(writer.Put(&context, {2}, second, second_properties), {EC_OK}));
        CacheLocationMapVector queried;
        PropertyMapVector properties;
        ASSERT_NO_FATAL_FAILURE(ExpectResult(writer.Get(&context, {1, 2}, queried, properties), {EC_OK, EC_OK}));
        ASSERT_NO_FATAL_FAILURE(ExpectLocations(queried, expected));
        EXPECT_EQ(2u, writer.GetKeyCount());
        EXPECT_EQ(1, rocks->GetAsyncWriteStats().dropped_key_count);
        gate->Release();
        // Sync confirms admitted writes; it cannot recreate a dropped backup.
        EXPECT_TRUE(writer.SyncAll());
    }
    MetaIndexer recovered;
    ASSERT_EQ(EC_OK, recovered.Init("instance", config));
    ASSERT_TRUE(Ready(recovered));
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT}),
              recovered.backend_manager_->cache_backend_->Get(&context, {1, 2}, locations, properties));
    ASSERT_NO_FATAL_FAILURE(ExpectLocations(locations, {expected[0], {}}));
    EXPECT_EQ("persisted", properties[0].at("BP#value"));
    EXPECT_TRUE(recovered.SyncAll());
}

TEST_F(MetaIndexerRocksRecoveryTest, AsyncPersistentPrimaryDeleteAdmissionPersistsRecoverableMarker) {
    const auto config = RocksConfig(root, "&async_queue_count=4");
    config->GetMetaStorageBackendConfig()->SetMemoryPrimary(false);
    RequestContext context("persistent-primary-delete-admission");
    const KeyVector keys{11, 22};
    const LocationIdsPerKey ids{{"first"}, {"second"}};
    CacheLocationMapVector expected{{{"first", Location("first", "uri-first")}},
                                    {{"second", Location("second", "uri-second")}}};
    {
        MetaIndexer indexer;
        ASSERT_EQ(EC_OK, indexer.Init("instance", config));
        ASSERT_TRUE(Ready(indexer));
        auto locations = expected;
        PropertyMapVector properties(keys.size());
        ASSERT_NO_FATAL_FAILURE(ExpectResult(indexer.Put(&context, keys, locations, properties), {EC_OK, EC_OK}));
        const auto admitted = indexer.ReadModifyWriteLocation(
            &context,
            keys,
            ids,
            [](const std::vector<ErrorCode> &codes,
               const LocationIdVector &,
               size_t,
               CacheLocationVector &locations,
               PropertyMap &) -> LocationModifierResult {
                if (codes[0] != EC_OK) {
                    return {MA_FAIL, codes};
                }
                auto deleting = std::make_shared<CacheLocation>(*locations[0]);
                deleting->set_status(CLS_DELETING);
                locations[0] = std::move(deleting);
                return {MA_OK, {EC_OK}};
            },
            true,
            false,
            LocationDeleteCheck::kAdmission);
        ASSERT_EQ(EC_OK, admitted.ec);
        EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{EC_OK}, {EC_OK}}), admitted.per_location_error_codes);
        ASSERT_TRUE(indexer.Sync(keys));
        CacheLocationMapVector stored;
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
                  indexer.backend_manager_->GetLocationsFromPrimary(&context, keys, stored));
        for (size_t i = 0; i < keys.size(); ++i) {
            auto deleting = std::make_shared<CacheLocation>(*expected[i].at(ids[i][0]));
            deleting->set_status(CLS_DELETING);
            expected[i][ids[i][0]] = std::move(deleting);
        }
        ASSERT_NO_FATAL_FAILURE(ExpectLocations(stored, expected));
        EXPECT_EQ(2u, indexer.GetKeyCount());
        EXPECT_EQ(2u, indexer.GetLocationCount());
    }
    MetaIndexer recovered;
    ASSERT_EQ(EC_OK, recovered.Init("instance", config));
    ASSERT_TRUE(Ready(recovered));
    CacheLocationMapVector hot;
    ASSERT_NO_FATAL_FAILURE(ExpectResult(recovered.GetLocations(&context, keys, hot), {EC_OK, EC_OK}));
    ASSERT_NO_FATAL_FAILURE(ExpectLocations(hot, expected));
}

TEST_F(MetaIndexerRocksRecoveryTest, MemoryUsageAddsLiveRocksBytesToSampledLocalBytes) {
    RequestContext context("rocks-memory-usage");
    const auto config = PersistentPrimarySyncConfig(root, 4);
    auto group = std::make_shared<GroupCacheBudget>(MetaCacheSizing{128, 2});
    config->GetMetaStorageBackendConfig()->SetCacheBudget(std::make_shared<MetaCacheBudget>(group));
    MetaIndexer indexer;
    ASSERT_EQ(EC_OK, indexer.Init("instance", config));
    ASSERT_TRUE(Ready(indexer));
    auto *rocks = dynamic_cast<MetaRocksBackend *>(indexer.backend_manager_->persistent_backend_.get());
    ASSERT_NE(nullptr, rocks);
    CacheLocationMapVector locations{{{"stored", Location("stored", "committed")}}};
    PropertyMapVector properties{{{"BP#value", "committed"}}};
    ASSERT_NO_FATAL_FAILURE(ExpectResult(indexer.Put(&context, {1}, locations, properties), {EC_OK}));

    ASSERT_GT(rocks->GetMemUsage(), 0u);
    EXPECT_EQ(rocks->GetMemUsage(), indexer.GetMemUsage());
    group->Refresh();
    const auto local = group->UsageBytes();
    ASSERT_GT(local, 0u);
    EXPECT_EQ(local, indexer.backend_manager_->cache_backend_->GetMemUsage());
    EXPECT_EQ(local + rocks->GetMemUsage(), indexer.GetMemUsage());
}

TEST_F(MetaIndexerRocksRecoveryTest, SynchronousPersistentPrimaryReturnsAfterWalAndUpdatesTheServingViewOnce) {
    ScopedEnv local_cap("KVCM_META_LOCAL_BATCH_KEY_SIZE", "8");
    RequestContext context("native-rocks-synchronous-write");
    const auto config = PersistentPrimarySyncConfig(root, 4, 20);
    MetaIndexer indexer;
    ASSERT_EQ(EC_OK, indexer.Init("instance", config));
    ASSERT_TRUE(Ready(indexer));
    EXPECT_EQ(16u, indexer.GetEffectiveBatchKeySize(true));
    EXPECT_EQ(8u, indexer.GetEffectiveBatchKeySize(false));
    auto *rocks = dynamic_cast<MetaRocksBackend *>(indexer.backend_manager_->persistent_backend_.get());
    ASSERT_NE(nullptr, rocks);
    const auto gate = std::make_shared<WriteGate>();
    rocks->SetBeforeWriteHookForTesting([gate] { return gate->Wait(); });
    const CacheLocationMapVector expected{{{"stored", Location("stored", "committed")}}};
    const PropertyMapVector expected_properties{{{"BP#value", "committed"}}};
    auto locations = expected;
    auto properties = expected_properties;
    auto write = std::async(std::launch::async, [&] { return indexer.Put(&context, {1}, locations, properties); });
    ReleaseWriteOnExit release{gate};
    ASSERT_TRUE(gate->Entered());
    EXPECT_EQ(std::future_status::timeout, write.wait_for(std::chrono::milliseconds(60)));
    gate->Release();
    ASSERT_EQ(std::future_status::ready, write.wait_for(std::chrono::seconds(5)));
    ASSERT_NO_FATAL_FAILURE(ExpectResult(write.get(), {EC_OK}));
    CacheLocationMapVector hot;
    PropertyMapVector hot_properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              indexer.backend_manager_->cache_backend_->Get(&context, {1}, hot, hot_properties));
    ASSERT_NO_FATAL_FAILURE(ExpectLocations(hot, expected));
    for (auto &values : hot_properties) {
        values.erase(PROPERTY_LRU_TIME);
    }
    EXPECT_EQ(expected_properties, hot_properties);
    EXPECT_EQ(1u, indexer.GetKeyCount());
    EXPECT_EQ(1u, indexer.GetLocationCount());
    ASSERT_TRUE(indexer.SyncAll());
    EXPECT_EQ(1u, indexer.GetKeyCount());
    EXPECT_EQ(1u, indexer.GetLocationCount());
}

TEST_F(MetaIndexerRocksRecoveryTest, RetiringAnEmptiedInstanceRetainsItsDirectoryAndLeavesItsNeighborIntact) {
    RequestContext context("native-rocks-instance-retirement");
    const auto config = RocksConfig(root);
    {
        MetaIndexer retiring, neighbor;
        ASSERT_EQ(EC_OK, retiring.Init("instance", config));
        ASSERT_EQ(EC_OK, neighbor.Init("neighbor", config));
        ASSERT_TRUE(Ready(retiring));
        ASSERT_TRUE(Ready(neighbor));
        const CacheLocationMapVector expected{{{"stored", Location("stored", "value")}}};
        const PropertyMapVector expected_properties{{{"BP#owner", "same-key"}}};
        auto retiring_locations = expected;
        auto retiring_properties = expected_properties;
        auto neighbor_locations = expected;
        auto neighbor_properties = expected_properties;
        ASSERT_NO_FATAL_FAILURE(
            ExpectResult(retiring.Put(&context, {1}, retiring_locations, retiring_properties), {EC_OK}));
        ASSERT_NO_FATAL_FAILURE(
            ExpectResult(neighbor.Put(&context, {1}, neighbor_locations, neighbor_properties), {EC_OK}));
        ASSERT_NO_FATAL_FAILURE(ExpectResult(retiring.Delete(&context, {1}), {EC_OK}));
        MetaRocksBackend::StorageStats stats;
        ASSERT_TRUE(retiring.GetRocksStorageStats(stats));
        EXPECT_TRUE(stats.available);
        EXPECT_FALSE(stats.persistent_failure);
        EXPECT_EQ(root + "/instance-696e7374616e6365", stats.directory);
        ASSERT_EQ(EC_OK, retiring.Retire());
        EXPECT_FALSE(retiring.GetRocksStorageStats(stats));
        EXPECT_TRUE(stats.directory.empty());
        EXPECT_TRUE(std::filesystem::exists(std::filesystem::path(root) / "instance-696e7374616e6365" / "CURRENT"));
        ASSERT_TRUE(neighbor.SyncAll());
    }
    MetaIndexer retired, neighbor;
    ASSERT_EQ(EC_OK, retired.Init("instance", config));
    ASSERT_EQ(EC_OK, neighbor.Init("neighbor", config));
    ASSERT_TRUE(Ready(retired));
    ASSERT_TRUE(Ready(neighbor));
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_NO_FATAL_FAILURE(ExpectResult(retired.Get(&context, {1}, locations, properties), {EC_NOENT}, EC_ERROR));
    EXPECT_EQ(0u, retired.GetKeyCount());
    ASSERT_NO_FATAL_FAILURE(ExpectResult(neighbor.Get(&context, {1}, locations, properties), {EC_OK}));
    EXPECT_EQ("same-key", properties[0].at("BP#owner"));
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
                                              PropertyMap &) {
            return LocationModifierResult{MA_DELETE, errors};
        };
        const auto deleted = recovered.ReadModifyWriteLocation(&context, {-3}, {{"secondary"}}, erase, true, false);
        ASSERT_EQ(EC_OK, deleted.ec);
        ASSERT_EQ((std::vector<std::vector<ErrorCode>>{{EC_OK}}), deleted.per_location_error_codes);
        expected[0].erase("secondary");
        recovered.PersistMetaData();
        ASSERT_TRUE(recovered.SyncAll());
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
    EXPECT_EQ("wal-recovered", locations[0].at("durable")->SpecUriString(0));
    EXPECT_EQ("durable-child", properties[0].at("BP#owner"));
    EXPECT_EQ(1u, recovered.GetKeyCount());
    // This proves only the explicitly synchronized prefix, not an unpersisted
    // memory acknowledgement or survival of host power loss.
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
