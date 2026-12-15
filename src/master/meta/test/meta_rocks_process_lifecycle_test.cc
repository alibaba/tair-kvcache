#include <cstdlib>
#include <filesystem>
#include <future>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

#include "src/master/common/unittest.h"
#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/meta/meta_rocks_backend.h"

namespace kv_cache_manager {
namespace {

// Keep first use in its own process: the ordinary backend fixture initializes
// RocksDB before starting tests and cannot exercise concurrent singleton setup.
TEST(MetaRocksProcessLifecycleTest, ConcurrentInstancesCloseBeforeProcessExit) {
    const char *temporary = std::getenv("TEST_TMPDIR");
    const std::string root =
        std::string(temporary ? temporary : "/tmp") + "/rocks-process-lifecycle-" + std::to_string(getpid());
    std::promise<void> start;
    const auto ready = start.get_future().share();
    std::vector<std::future<void>> workers;
    for (unsigned i = 0; i < 8; ++i) {
        workers.push_back(std::async(std::launch::async, [&, i] {
            auto config = std::make_shared<MetaStorageBackendConfig>("rocksdb");
            config->SetStorageUri("rocksdb://" + root + "?rocksdb_async=" + (i % 2 ? "true" : "false"));
            MetaRocksBackend backend;
            ASSERT_EQ(EC_OK, backend.Init("instance-" + std::to_string(i), config));
            ready.wait();
            ASSERT_EQ(EC_OK, backend.Open());
            ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.Put(nullptr, {7}, {{}}, {{{"BP#value", "kept"}}}));
            ASSERT_TRUE(backend.SyncAll());
            ASSERT_EQ(EC_OK, backend.Close());
            ASSERT_EQ(EC_OK, backend.Open());
            PropertyMapVector properties;
            ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend.GetProperties(nullptr, {7}, {"BP#value"}, properties));
            ASSERT_EQ(1u, properties.size());
            EXPECT_EQ("kept", properties[0].at("BP#value"));
            EXPECT_EQ(EC_OK, backend.Close());
        }));
    }
    start.set_value();
    for (auto &worker : workers) {
        EXPECT_NO_THROW(worker.get());
    }
    std::filesystem::remove_all(root);
    // Normal process exit must also join the shared RocksDB background pools.
}

} // namespace
} // namespace kv_cache_manager
