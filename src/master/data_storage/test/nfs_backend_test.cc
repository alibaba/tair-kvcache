#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <memory>

#include "src/master/common/unittest.h"
#include "src/master/data_storage/nfs_backend.h"
#include "src/master/metrics/metrics_registry.h"

using namespace kv_cache_manager;

class NfsBackendTest : public TESTBASE {
public:
    void SetUp() override { metrics_registry_ = std::make_shared<MetricsRegistry>(); }
    void TearDown() override {}
    std::shared_ptr<MetricsRegistry> metrics_registry_;
};

namespace {

void CheckFileUri(const DataStorageUri &uri, const std::string &key_path, size_t size, int block = -1) {
    EXPECT_EQ("file", uri.GetProtocol());
    EXPECT_EQ(0u, uri.GetPath().find(key_path + ".kvcm-"));
    EXPECT_EQ(std::to_string(size), uri.GetParam("size"));
    EXPECT_EQ(block >= 0, uri.HasParam("blkid"));
    if (block >= 0) {
        EXPECT_EQ(std::to_string(block), uri.GetParam("blkid"));
    }
    EXPECT_EQ(uri.GetPath(), DataStorageUri(uri.ToUriString()).GetPath());
}

} // namespace

TEST_F(NfsBackendTest, TestRepeatedAllocationsNeverShareFiles) {
    for (int batch_size : {1, 2}) {
        NfsBackend backend(metrics_registry_);
        auto spec = std::make_shared<NfsStorageSpec>();
        spec->set_key_count_per_file(batch_size);
        spec->set_root_path("/data");
        StorageConfig config(DataStorageType::DATA_STORAGE_TYPE_NFS, "test", spec);
        ASSERT_EQ(EC_OK, backend.Open(config, "test"));
        const std::vector<std::string> keys = {"key1", "key2", "key3", "key4", "key5"};
        const auto first = backend.Create(keys, 128, "test", nullptr);
        const auto second = backend.Create(keys, 128, "test", nullptr);
        ASSERT_EQ(keys.size(), first.size());
        ASSERT_EQ(keys.size(), second.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            const size_t start = i / batch_size * batch_size;
            const int block = batch_size == 1 ? -1 : static_cast<int>(i - start);
            CheckFileUri(first[i].second, "/data/" + keys[start], 128, block);
            EXPECT_EQ(first[start].second.GetPath(), first[i].second.GetPath());
            EXPECT_NE(first[i].second.GetPath(), second[i].second.GetPath());
        }
    }
}

TEST_F(NfsBackendTest, TestCreateRejectsAmbiguousFilePaths) {
    NfsBackend backend(metrics_registry_);
    auto spec = std::make_shared<NfsStorageSpec>();
    spec->set_root_path("/data/");
    spec->set_key_count_per_file(2);
    StorageConfig config(DataStorageType::DATA_STORAGE_TYPE_NFS, "test", spec);
    ASSERT_EQ(EC_OK, backend.Open(config, "test"));
    const std::vector<std::string> invalid_keys = {
        "instance?/spec/key", "instance/spec#name/key", std::string("key\0tail", 8), "instance/../key", "/key"};
    for (const auto &key : invalid_keys) {
        bool called = false;
        auto batch = backend.Create({"peer", key, "normal/with..dots/key"}, 128, "test", [&] { called = true; });
        ASSERT_TRUE(called);
        ASSERT_EQ(3u, batch.size());
        EXPECT_EQ(EC_BADARGS, batch[0].first);
        EXPECT_EQ(EC_BADARGS, batch[1].first);
        EXPECT_FALSE(batch[0].second.Valid());
        EXPECT_FALSE(batch[1].second.Valid());
        ASSERT_EQ(EC_OK, batch[2].first);
        CheckFileUri(batch[2].second, "/data/normal/with..dots/key", 128, 0);
    }
    for (const auto *root : {"relative", "/data/../outside", "/data?query"}) {
        NfsBackend invalid(metrics_registry_);
        spec->set_root_path(root);
        ASSERT_EQ(EC_OK, invalid.Open(config, "test"));
        const auto batch = invalid.Create({"key"}, 128, "test", nullptr);
        ASSERT_EQ(1u, batch.size());
        EXPECT_EQ(EC_BADARGS, batch.front().first);
        EXPECT_FALSE(batch.front().second.Valid());
    }
}

TEST_F(NfsBackendTest, TestDeleteOnlyReclaimsCompleteNewFiles) {
    NfsBackend backend(metrics_registry_);
    auto spec = std::make_shared<NfsStorageSpec>();
    spec->set_key_count_per_file(2);
    const auto root = GetPrivateTestRuntimeDataPath() + "/shared/";
    std::filesystem::create_directories(root);
    spec->set_root_path(root);
    StorageConfig config(DataStorageType::DATA_STORAGE_TYPE_NFS, "test", spec);
    ASSERT_EQ(EC_OK, backend.Open(config, "test"));
    const auto batch = backend.Create({"same", "next", "last"}, 128, "test", nullptr);
    ASSERT_EQ(3u, batch.size());
    const auto &first = batch[0].second;
    const auto &second = batch[1].second;
    const auto &last = batch[2].second;
    const DataStorageUri legacy("file://" + root + "same?size=128");
    std::ofstream(first.GetPath()) << "shared";
    std::ofstream(last.GetPath()) << "last";
    std::ofstream(legacy.GetPath()) << "legacy";
    ASSERT_TRUE(std::filesystem::exists(last.GetPath()));
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK, EC_OK}),
              backend.Delete({first, first, last, legacy}, "test", nullptr));
    EXPECT_TRUE(std::filesystem::exists(first.GetPath()));
    EXPECT_TRUE(std::filesystem::exists(legacy.GetPath()));
    EXPECT_FALSE(std::filesystem::exists(last.GetPath()));
    ASSERT_EQ(EC_OK, backend.Close());
    NfsBackend replacement(metrics_registry_);
    ASSERT_EQ(EC_OK, replacement.Open(config, "test"));
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, replacement.Delete({first}, "test", nullptr));
    auto invalid = second;
    invalid.SetParam("blkid", "2");
    EXPECT_EQ(std::vector<ErrorCode>{EC_BADARGS}, replacement.Delete({invalid}, "test", nullptr));
    EXPECT_TRUE(std::filesystem::exists(first.GetPath()));
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, replacement.Delete({second}, "test", nullptr));
    EXPECT_FALSE(std::filesystem::exists(first.GetPath()));
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, replacement.Delete({second}, "test", nullptr));
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, replacement.Delete({last}, "test", nullptr));
    EXPECT_EQ(1, std::distance(std::filesystem::directory_iterator(root), std::filesystem::directory_iterator{}));
}

TEST_F(NfsBackendTest, TestPackedFileFailureCanBeRetriedWithOneSibling) {
    NfsBackend backend(metrics_registry_);
    auto spec = std::make_shared<NfsStorageSpec>();
    spec->set_key_count_per_file(2);
    const auto root = GetPrivateTestRuntimeDataPath() + "/shared/";
    std::filesystem::create_directories(root);
    spec->set_root_path(root);
    StorageConfig config(DataStorageType::DATA_STORAGE_TYPE_NFS, "test", spec);
    ASSERT_EQ(EC_OK, backend.Open(config, "test"));
    const auto batch = backend.Create({"first", "second"}, 128, "test", nullptr);
    ASSERT_EQ(2u, batch.size());
    const auto &first = batch[0].second;
    const auto &second = batch[1].second;
    // A directory causes unlinkat(..., 0) to fail even when the test runs as root.
    ASSERT_TRUE(std::filesystem::create_directory(first.GetPath()));
    EXPECT_EQ((std::vector<ErrorCode>{EC_IO_ERROR, EC_IO_ERROR, EC_IO_ERROR}),
              backend.Delete({first, second, first}, "test", nullptr));
    EXPECT_EQ(std::vector<ErrorCode>{EC_IO_ERROR}, backend.Delete({second}, "test", nullptr));
    ASSERT_TRUE(std::filesystem::remove(first.GetPath()));
    std::ofstream(first.GetPath()) << "shared";
    ASSERT_TRUE(std::filesystem::exists(first.GetPath()));
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, backend.Delete({second}, "test", nullptr));
    EXPECT_TRUE(std::filesystem::is_empty(root));
}

TEST_F(NfsBackendTest, TestDeleteStaysWithinMountedRoot) {
    NfsBackend backend(metrics_registry_);
    auto spec = std::make_shared<NfsStorageSpec>();
    const std::filesystem::path base(GetPrivateTestRuntimeDataPath());
    const auto root = base / "shared";
    const auto outside = base / "elsewhere";
    spec->set_root_path(root.string());
    spec->set_key_count_per_file(1);
    StorageConfig config(DataStorageType::DATA_STORAGE_TYPE_NFS, "test", spec);
    ASSERT_EQ(EC_OK, backend.Open(config, "test"));
    const auto batch = backend.Create({"key"}, 128, "test", nullptr);
    ASSERT_EQ(1u, batch.size());
    const auto &uri = batch.front().second;
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, backend.Delete({uri}, "test", nullptr));
    std::filesystem::create_directories(root);
    std::filesystem::create_directories(outside);
    std::filesystem::create_directory_symlink(outside, root / "link");
    const auto name = std::filesystem::path(uri.GetPath()).filename();
    std::ofstream(outside / name) << "outside";
    std::ofstream(uri.GetPath()) << "inside";
    auto forged = uri;
    forged.SetPath((root / "link" / name).string());
    EXPECT_NE(EC_OK, backend.Delete({forged}, "test", nullptr).at(0));
    forged.SetPath((root / ".." / "elsewhere" / name).string());
    EXPECT_NE(EC_OK, backend.Delete({forged}, "test", nullptr).at(0));
    EXPECT_TRUE(std::filesystem::exists(outside / name));
    ASSERT_TRUE(std::filesystem::exists(uri.GetPath()));
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, backend.Delete({uri}, "test", nullptr));
    EXPECT_FALSE(std::filesystem::exists(uri.GetPath()));
}

TEST_F(NfsBackendTest, TestGetTypeAndAvailableStatus) {
    NfsBackend backend(metrics_registry_);
    std::shared_ptr<NfsStorageSpec> spec(new NfsStorageSpec);
    spec->set_key_count_per_file(2);
    spec->set_root_path("/data/");
    StorageConfig storage_config(DataStorageType::DATA_STORAGE_TYPE_NFS, "test", spec);
    ASSERT_FALSE(backend.Available());
    ASSERT_EQ(EC_OK, backend.Open(storage_config, "fake_trace_id_1"));
    ASSERT_TRUE(backend.Available());
    ASSERT_EQ(backend.Close(), EC_OK);
    ASSERT_FALSE(backend.Available());
}

TEST_F(NfsBackendTest, TestCreateWithBatchingAndCallbackInvocation) {
    NfsBackend backend(metrics_registry_);
    std::shared_ptr<NfsStorageSpec> spec(new NfsStorageSpec);
    spec->set_key_count_per_file(2);
    spec->set_root_path("/data/");
    StorageConfig storage_config(DataStorageType::DATA_STORAGE_TYPE_NFS, "test", spec);
    ASSERT_EQ(EC_OK, backend.Open(storage_config, "fake_trace_id_1"));
    std::vector<std::string> keys = {"key1", "key2", "key3", "key4", "key5"};
    bool callback_called = false;
    auto callback = [&callback_called]() { callback_called = true; };
    auto results = backend.Create(keys, 100, "fake_trace_id_2", callback);
    ASSERT_TRUE(callback_called);
    ASSERT_EQ(results.size(), keys.size());
    CheckFileUri(results[0].second, "/data/key1", 100, 0);
    CheckFileUri(results[1].second, "/data/key1", 100, 1);
    CheckFileUri(results[2].second, "/data/key3", 100, 0);
    CheckFileUri(results[3].second, "/data/key3", 100, 1);
    CheckFileUri(results[4].second, "/data/key5", 100, 0);
    for (size_t i = 0; i < results.size(); ++i) {
        ASSERT_EQ(results[i].first, EC_OK);
    }
}

TEST_F(NfsBackendTest, TestCreateWithBatchSizeOneAndEmptyKeys) {
    NfsBackend backend(metrics_registry_);
    std::shared_ptr<NfsStorageSpec> spec(new NfsStorageSpec);
    spec->set_key_count_per_file(1);
    spec->set_root_path("/data/");
    StorageConfig storage_config(DataStorageType::DATA_STORAGE_TYPE_NFS, "test", spec);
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
    CheckFileUri(results[0].second, "/data/a", 100);
    CheckFileUri(results[1].second, "/data/b", 100);
}

TEST_F(NfsBackendTest, TestDeleteReturnsOkAndSameSize) {
    NfsBackend backend(metrics_registry_);
    std::shared_ptr<NfsStorageSpec> spec(new NfsStorageSpec);
    spec->set_key_count_per_file(1);
    spec->set_root_path("/data/");
    StorageConfig storage_config(DataStorageType::DATA_STORAGE_TYPE_NFS, "test", spec);
    ASSERT_EQ(EC_OK, backend.Open(storage_config, "fake_trace_id_1"));
    std::vector<DataStorageUri> uris(3);
    auto res = backend.Delete(uris, "fake_trace_id_2", []() {});
    ASSERT_EQ(res.size(), uris.size());
    for (auto code : res) {
        ASSERT_EQ(code, EC_OK);
    }
}

TEST_F(NfsBackendTest, TestExistReturnsTrues) {
    NfsBackend backend(metrics_registry_);
    std::shared_ptr<NfsStorageSpec> spec(new NfsStorageSpec);
    spec->set_key_count_per_file(1);
    spec->set_root_path("/data/");
    StorageConfig storage_config(DataStorageType::DATA_STORAGE_TYPE_NFS, "test", spec);
    ASSERT_EQ(EC_OK, backend.Open(storage_config, "fake_trace_id_1"));
    // TODO(qisa.cb) 没实现
    std::vector<DataStorageUri> uris(5);
    auto res = backend.Exist(uris);
    ASSERT_EQ(res.size(), uris.size());
    for (bool flag : res) {
        ASSERT_TRUE(flag);
    }
}

TEST_F(NfsBackendTest, TestLockAndUnLockReturnOk) {
    NfsBackend backend(metrics_registry_);
    std::shared_ptr<NfsStorageSpec> spec(new NfsStorageSpec);
    spec->set_key_count_per_file(1);
    spec->set_root_path("/data/");
    StorageConfig storage_config(DataStorageType::DATA_STORAGE_TYPE_NFS, "test", spec);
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

TEST_F(NfsBackendTest, TestCreateHandlesInvalidBatchSize) {
    NfsBackend backend(metrics_registry_);
    std::shared_ptr<NfsStorageSpec> spec(new NfsStorageSpec);
    spec->set_key_count_per_file(0); // 0 应该被内部处理为 1
    spec->set_root_path("/root/");
    StorageConfig storage_config(DataStorageType::DATA_STORAGE_TYPE_NFS, "test", spec);
    ASSERT_EQ(EC_OK, backend.Open(storage_config, "fake_trace_id_1"));
    std::vector<std::string> keys = {"k1", "k2"};
    bool cb_called = false;
    auto results = backend.Create(keys, 50, "fake_trace_id_2", [&cb_called]() { cb_called = true; });
    ASSERT_TRUE(cb_called);
    ASSERT_EQ(results.size(), keys.size());
    CheckFileUri(results[0].second, "/root/k1", 50);
    CheckFileUri(results[1].second, "/root/k2", 50);
}

TEST_F(NfsBackendTest, TestCreateSingleKeyBatch) {
    NfsBackend backend(metrics_registry_);
    std::shared_ptr<NfsStorageSpec> spec(new NfsStorageSpec);
    spec->set_key_count_per_file(10);
    spec->set_root_path("/root/");
    StorageConfig storage_config(DataStorageType::DATA_STORAGE_TYPE_NFS, "test", spec);
    ASSERT_EQ(EC_OK, backend.Open(storage_config, "fake_trace_id_1"));
    std::vector<std::string> keys = {"singlekey"};
    bool cb_called = false;
    auto results = backend.Create(keys, 10, "fake_trace_id_2", [&cb_called]() { cb_called = true; });
    ASSERT_TRUE(cb_called);
    ASSERT_EQ(results.size(), keys.size());
    CheckFileUri(results[0].second, "/root/singlekey", 10, 0);
}
