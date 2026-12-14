#include <chrono>
#include <gtest/gtest.h>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "src/master/common/unittest.h"
#include "src/master/data_storage/mooncake_backend.h"
#include "src/master/metrics/metrics_registry.h"

using namespace kv_cache_manager;

// Run with --config=mooncake and local Mooncake master and metadata services on ports 50051 and 8080.
class MooncakeBackendTest : public TESTBASE {
public:
    void SetUp() override {
        auto spec = std::make_shared<MooncakeStorageSpec>();
        spec->set_local_hostname("localhost:17812");
        StorageConfig config(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE, "test", spec);
        ASSERT_EQ(EC_OK, backend_.Open(config, "test"));

        provider_ = mooncake_client_create("localhost:17813",
                                           spec->metadata_connstring().c_str(),
                                           spec->protocol().c_str(),
                                           "",
                                           spec->master_server_entry().c_str());
        ASSERT_NE(nullptr, provider_);
        ASSERT_EQ(MOONCAKE_ERROR_OK, mooncake_client_mount_segment(provider_, 512 * 1024 * 1024, "tcp"));
    }

    void TearDown() override {
        EXPECT_EQ(EC_OK, backend_.Close());
        if (provider_) {
            mooncake_client_destroy(provider_);
        }
    }

protected:
    MooncakeBackend backend_{std::make_shared<MetricsRegistry>()};
    client_t provider_ = nullptr;
};

TEST_F(MooncakeBackendTest, TestSimple) {
    std::string payload = "test_data";
    const auto entries = backend_.Create({"test_key"}, payload.size(), "test", nullptr);
    ASSERT_EQ(1u, entries.size());
    ASSERT_EQ(EC_OK, entries.front().first);
    const std::vector<DataStorageUri> uris = {entries.front().second};
    const auto item = MooncakeDataStorageItem::FromUri(uris.front());
    ASSERT_FALSE(item.key.empty());

    const auto client = backend_.GetClient();
    ASSERT_NE(nullptr, client);
    Slice_t slice{payload.data(), payload.size()};
    ASSERT_EQ(MOONCAKE_ERROR_OK, mooncake_client_put(client.get(), item.key.c_str(), &slice, 1, ReplicateConfig_t{}));
    ASSERT_EQ(std::vector<bool>{true}, backend_.Exist(uris));

    // The store may reject removal while the object's lease is active.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    auto result = backend_.Delete(uris, "test", nullptr);
    while (result == std::vector<ErrorCode>{EC_ERROR} && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        result = backend_.Delete(uris, "test", nullptr);
    }
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, result);
    EXPECT_EQ(std::vector<bool>{false}, backend_.Exist(uris));
}
