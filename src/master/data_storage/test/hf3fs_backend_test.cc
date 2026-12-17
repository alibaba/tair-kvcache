#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <memory>

#include "src/master/common/unittest.h"
#include "src/master/data_storage/hf3fs_backend.h"
#include "src/master/metrics/metrics_registry.h"

using namespace kv_cache_manager;

class Hf3fsBackendTest : public TESTBASE {
public:
    void SetUp() override {
        auto root_path = GetPrivateTestRuntimeDataPath();
        std::filesystem::path p(root_path);
        auto parent = p.parent_path().parent_path();
        root_dir_ = p.lexically_relative(parent);
        mountpoint_ = parent.string();
        metrics_registry_ = std::make_shared<MetricsRegistry>();
    }
    void TearDown() override {}

private:
    std::string BuildUri(const std::string &suffix) { return "hf3fs://" + mountpoint_ + "/" + root_dir_ + suffix; }

    void CheckUri(const DataStorageUri &uri, const std::string &key, size_t size, int block = -1) {
        const auto path = std::filesystem::path(mountpoint_) / root_dir_ / key;
        EXPECT_EQ("hf3fs", uri.GetProtocol());
        EXPECT_EQ(0u, uri.GetPath().find(path.string() + ".kvcm-"));
        EXPECT_EQ(std::to_string(size), uri.GetParam("size"));
        EXPECT_EQ(block >= 0, uri.HasParam("blkid"));
        if (block >= 0) {
            EXPECT_EQ(std::to_string(block), uri.GetParam("blkid"));
        }
        EXPECT_EQ(uri.GetPath(), Hf3fsDataStorageItem::FromUri(DataStorageUri(uri.ToUriString())).file_path);
    }

    std::shared_ptr<ThreeFSStorageSpec> GetDefaultStorageSpec() {
        std::shared_ptr<ThreeFSStorageSpec> spec(new ThreeFSStorageSpec);
        spec->set_cluster_name(cluster_name_);
        spec->set_mountpoint(mountpoint_);
        spec->set_root_dir(root_dir_);
        return spec;
    }

private:
    std::string cluster_name_ = "test_cluster";
    std::string mountpoint_;
    std::string root_dir_;
    std::shared_ptr<MetricsRegistry> metrics_registry_;
};

TEST_F(Hf3fsBackendTest, RepeatedAllocationsAreIsolatedAcrossPrimaries) {
    for (int batch_size : {1, 2}) {
        Hf3fsBackend previous(metrics_registry_);
        Hf3fsBackend current(metrics_registry_);
        auto spec = GetDefaultStorageSpec();
        spec->set_key_count_per_file(batch_size);
        spec->set_touch_file_when_create(true);
        StorageConfig config(DataStorageType::DATA_STORAGE_TYPE_HF3FS, "test", spec);
        config.set_check_storage_available_when_open(true);
        ASSERT_EQ(EC_OK, previous.Open(config, "old"));
        ASSERT_EQ(EC_OK, current.Open(config, "new"));
        const std::vector<std::string> keys = {"key1", "key2", "key3"};
        const auto first = previous.Create(keys, 128, "old", nullptr);
        const auto second = current.Create(keys, 128, "new", nullptr);
        ASSERT_EQ(keys.size(), first.size());
        ASSERT_EQ(keys.size(), second.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            const size_t start = i / batch_size * batch_size;
            const int block = batch_size == 1 ? -1 : static_cast<int>(i - start);
            ASSERT_EQ(EC_OK, first[i].first);
            ASSERT_EQ(EC_OK, second[i].first);
            CheckUri(first[i].second, keys[start], 128, block);
            CheckUri(second[i].second, keys[start], 128, block);
            EXPECT_EQ(first[start].second.GetPath(), first[i].second.GetPath());
            EXPECT_EQ(second[start].second.GetPath(), second[i].second.GetPath());
            EXPECT_NE(first[i].second.GetPath(), second[i].second.GetPath());
        }
        const auto &old_path = first.front().second.GetPath();
        const auto &new_path = second.front().second.GetPath();
        ASSERT_TRUE(std::filesystem::exists(old_path));
        ASSERT_TRUE(std::filesystem::exists(new_path));
        std::ofstream(new_path) << "current";
        std::ofstream(old_path) << "late";
        const auto deleted = previous.Delete({first.front().second}, "old", nullptr);
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, deleted);
        if (batch_size == 2) {
            EXPECT_TRUE(std::filesystem::exists(old_path));
            EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, current.Delete({first[1].second}, "new", nullptr));
        }
        EXPECT_FALSE(std::filesystem::exists(old_path));
        EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, previous.Delete({first.front().second}, "old", nullptr));
        std::string contents;
        std::ifstream(new_path) >> contents;
        EXPECT_EQ("current", contents);
    }
}

TEST_F(Hf3fsBackendTest, LegacyFilesRemainReadableAndAreNotDeletedByUnfencedUris) {
    Hf3fsBackend backend(metrics_registry_);
    auto spec = GetDefaultStorageSpec();
    StorageConfig config(DataStorageType::DATA_STORAGE_TYPE_HF3FS, "test", spec);
    ASSERT_EQ(EC_OK, backend.Open(config, "test"));
    const DataStorageUri legacy(BuildUri("key1_5a560a3d977cc6f2?blkid=0&size=128"));
    std::ofstream(legacy.GetPath()) << "legacy";
    ASSERT_EQ(std::vector<bool>{true}, backend.Exist({legacy}));
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, backend.Delete({legacy}, "test", nullptr));
    EXPECT_TRUE(std::filesystem::exists(legacy.GetPath()));
}

TEST_F(Hf3fsBackendTest, TestGetTypeAndAvailableStatus) {
    Hf3fsBackend backend(metrics_registry_);
    auto spec = GetDefaultStorageSpec();
    spec->set_key_count_per_file(2);
    StorageConfig storage_config(DataStorageType::DATA_STORAGE_TYPE_HF3FS, "test", spec);
    ASSERT_FALSE(backend.Available());
    ASSERT_EQ(EC_OK, backend.Open(storage_config, "fake_trace_id_1"));
    ASSERT_TRUE(backend.Available());
    ASSERT_EQ(backend.Close(), EC_OK);
    ASSERT_FALSE(backend.Available());
}

TEST_F(Hf3fsBackendTest, TestCreateWithBatchingAndCallbackInvocation) {
    Hf3fsBackend backend(metrics_registry_);
    auto spec = GetDefaultStorageSpec();
    spec->set_key_count_per_file(2);
    StorageConfig storage_config(DataStorageType::DATA_STORAGE_TYPE_HF3FS, "test", spec);
    ASSERT_EQ(EC_OK, backend.Open(storage_config, "fake_trace_id_2"));
    std::vector<std::string> keys = {"key1", "key2", "key3", "key4", "key5"};
    bool callback_called = false;
    auto callback = [&callback_called]() { callback_called = true; };
    auto results = backend.Create(keys, 100, "fake_trace_id_3", callback);
    ASSERT_TRUE(callback_called);
    ASSERT_EQ(results.size(), keys.size());
    CheckUri(results[0].second, "key1", 100, 0);
    CheckUri(results[1].second, "key1", 100, 1);
    CheckUri(results[2].second, "key3", 100, 0);
    CheckUri(results[3].second, "key3", 100, 1);
    CheckUri(results[4].second, "key5", 100, 0);
    for (size_t i = 0; i < results.size(); ++i) {
        ASSERT_EQ(results[i].first, EC_OK);
    }
}

TEST_F(Hf3fsBackendTest, TestCreateWithBatchSizeOneAndEmptyKeys) {
    Hf3fsBackend backend(metrics_registry_);
    auto spec = GetDefaultStorageSpec();
    spec->set_key_count_per_file(1);
    StorageConfig storage_config(DataStorageType::DATA_STORAGE_TYPE_HF3FS, "test", spec);
    ASSERT_EQ(EC_OK, backend.Open(storage_config, "fake_trace_id_1"));
    bool callback_called = false;
    auto cb = [&callback_called]() { callback_called = true; };
    auto results_empty = backend.Create({}, 100, "fake_trace_id_2", cb);
    ASSERT_TRUE(callback_called);
    ASSERT_TRUE(results_empty.empty());

    std::vector<std::string> keys = {"a", "b"};
    callback_called = false;
    auto results = backend.Create(keys, 100, "fake_trace_id_3", [&callback_called]() { callback_called = true; });
    ASSERT_TRUE(callback_called);
    ASSERT_EQ(results.size(), keys.size());
    CheckUri(results[0].second, "a", 100);
    CheckUri(results[1].second, "b", 100);
}

TEST_F(Hf3fsBackendTest, TestDeleteNotExistFile) {
    Hf3fsBackend backend(metrics_registry_);
    auto spec = GetDefaultStorageSpec();
    spec->set_key_count_per_file(1);
    StorageConfig storage_config(DataStorageType::DATA_STORAGE_TYPE_HF3FS, "test", spec);
    ASSERT_EQ(EC_OK, backend.Open(storage_config, "fake_trace_id_4"));
    std::vector<DataStorageUri> uris;
    uris.emplace_back(BuildUri("not_exist1"));
    uris.emplace_back(BuildUri("not_exist2"));
    auto res = backend.Delete(uris, "fake_trace_id", []() {});
    ASSERT_EQ(res.size(), uris.size());
    for (auto code : res) {
        ASSERT_EQ(code, EC_OK);
    }
}

TEST_F(Hf3fsBackendTest, TestExistAndDelete) {
    Hf3fsBackend backend(metrics_registry_);
    auto spec = GetDefaultStorageSpec();
    spec->set_key_count_per_file(1);
    spec->set_touch_file_when_create(true);
    StorageConfig storage_config(DataStorageType::DATA_STORAGE_TYPE_HF3FS, "test", spec);
    ASSERT_EQ(EC_OK, backend.Open(storage_config, "fake_trace_id_5"));
    std::vector<std::string> keys = {"key1", "key2"};
    auto results = backend.Create(keys, 100, "fake_trace_id_1", []() {});
    ASSERT_EQ(results.size(), keys.size());
    CheckUri(results[0].second, "key1", 100);
    CheckUri(results[1].second, "key2", 100);
    {
        std::vector<DataStorageUri> uris;
        uris.emplace_back(results[0].second);
        uris.emplace_back(results[1].second);
        uris.emplace_back(BuildUri("not_exist_key"));
        auto res = backend.Exist(uris);
        ASSERT_EQ(res.size(), uris.size());
        ASSERT_TRUE(res[0]);
        ASSERT_TRUE(res[1]);
        ASSERT_FALSE(res[2]);
    }
    {
        std::vector<DataStorageUri> uris;
        uris.emplace_back(results[0].second);
        uris.emplace_back(results[1].second);
        uris.emplace_back(BuildUri("not_exist_key2"));
        auto res = backend.Delete(uris, "fake_trace_id_2", []() {});
        ASSERT_EQ(res.size(), uris.size());
        ASSERT_EQ(EC_OK, res[0]);
        ASSERT_EQ(EC_OK, res[1]);
        ASSERT_EQ(EC_OK, res[2]);
    }
}

TEST_F(Hf3fsBackendTest, TestLockAndUnLockReturnOk) {
    Hf3fsBackend backend(metrics_registry_);
    auto spec = GetDefaultStorageSpec();
    spec->set_key_count_per_file(1);
    StorageConfig storage_config(DataStorageType::DATA_STORAGE_TYPE_HF3FS, "test", spec);
    ASSERT_EQ(EC_OK, backend.Open(storage_config, "fake_trace_id_1"));
    std::vector<DataStorageUri> uris(4);
    auto lock_res = backend.Lock(uris);
    auto unlock_res = backend.UnLock(uris);
    ASSERT_EQ(lock_res.size(), uris.size());
    ASSERT_EQ(unlock_res.size(), uris.size());
    for (auto code : lock_res) {
        ASSERT_EQ(code, EC_OK);
    }
    for (auto code : unlock_res) {
        ASSERT_EQ(code, EC_OK);
    }
}

TEST_F(Hf3fsBackendTest, TestCreateHandlesInvalidBatchSize) {
    Hf3fsBackend backend(metrics_registry_);
    auto spec = GetDefaultStorageSpec();
    spec->set_key_count_per_file(0);
    StorageConfig storage_config(DataStorageType::DATA_STORAGE_TYPE_HF3FS, "test", spec);
    ASSERT_EQ(EC_OK, backend.Open(storage_config, "fake_trace_id_2"));
    std::vector<std::string> keys = {"k1", "k2"};
    bool cb_called = false;
    auto results = backend.Create(keys, 50, "fake_trace_id_3", [&cb_called]() { cb_called = true; });
    ASSERT_TRUE(cb_called);
    ASSERT_EQ(results.size(), keys.size());
    CheckUri(results[0].second, "k1", 50);
    CheckUri(results[1].second, "k2", 50);
}

TEST_F(Hf3fsBackendTest, TestCreateSingleKeyBatch) {
    Hf3fsBackend backend(metrics_registry_);
    auto spec = GetDefaultStorageSpec();
    spec->set_key_count_per_file(10);
    StorageConfig storage_config(DataStorageType::DATA_STORAGE_TYPE_HF3FS, "test", spec);
    ASSERT_EQ(EC_OK, backend.Open(storage_config, "fake_trace_id_4"));
    std::vector<std::string> keys = {"singlekey"};
    bool cb_called = false;
    auto results = backend.Create(keys, 10, "fake_trace_id_5", [&cb_called]() { cb_called = true; });
    ASSERT_TRUE(cb_called);
    ASSERT_EQ(results.size(), keys.size());
    CheckUri(results[0].second, "singlekey", 10, 0);
}
