#include <atomic>
#include <chrono>
#include <cstdio>
#include <fcntl.h>
#include <future>
#include <gtest/gtest.h>
#include <memory>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "kv_cache_manager/client/src/internal/config/sdk_config.h"
#include "kv_cache_manager/client/src/internal/sdk/deadline_util.h"
#include "kv_cache_manager/client/src/internal/sdk/sdk_factory.h"
#include "kv_cache_manager/client/src/internal/sdk/sdk_interface.h"
#include "kv_cache_manager/client/src/internal/sdk/sdk_wrapper.h"
#include "kv_cache_manager/client/src/transfer_client_impl.h"
#include "src/master/common/lock_free_thread_pool.h"
#include "src/master/common/unittest.h"
#include "src/master/data_storage/data_storage_uri.h"

using namespace kv_cache_manager;

class SdkWrapperTest : public TESTBASE {
public:
    void SetUp() override {
        client_config_ = CreateTestClientConfig();
        init_params_.role_type = RoleType::WORKER;
        init_params_.regist_span = new RegistSpan();
        auto buffer = malloc(1024 * 1024);
        init_params_.regist_span->base = buffer;
        init_params_.regist_span->size = 1024 * 1024;
        init_params_.self_location_spec_name = "tp0";
        init_params_.storage_configs = CreateTestStorageConfigs();
        root_path_ = GetPrivateTestRuntimeDataPath();
    }

    void TearDown() override {
        free(init_params_.regist_span->base);
        delete init_params_.regist_span;
    }

private:
    std::unique_ptr<ClientConfig> CreateTestClientConfig() {
        auto client_config = std::make_unique<ClientConfig>();
        std::string client_config_str = R"({
            "instance_group": "group",
            "instance_id": "instance",
            "address": [
                "127.0.0.1:8080"
            ],
            "block_size": 128,
            "sdk_config": {
                "thread_num": 8,
                "queue_size": 2000,
                "sdk_backend_configs": [
                    {
                        "type": "file"
                    }
                ],
                "timeout_config": {
                    "put_timeout_ms": 2000,
                    "get_timeout_ms": 2000
                }
            },
            "model_deployment": {
                "model_name": "test_model",
                "dtype": "FP8",
                "use_mla": false,
                "tp_size": 1,
                "dp_size": 1,
                "pp_size": 1
            },
            "location_spec_infos": {
                "tp0": 1024
            }
        })";
        client_config->FromJsonString(client_config_str);
        return client_config;
    }

    std::string CreateTestStorageConfigs() {
        return "["
               // #ifdef ENABLE_HF3FS
               //                R"({
               //             "type": "hf3fs",
               //             "global_unique_name": "3fs_test",
               //             "storage_spec": {
               //                 "cluster_name": "3fs_cluster",
               //                 "mountpoint": "/3fs/stage/3fs",
               //                 "root_dir": "3fs_test/",
               //                 "key_count_per_file": 2
               //             }
               //         },)"
               // #endif
               R"({
            "type": "file",
            "global_unique_name": "nfs_test",
            "storage_spec": {
                "root_path": "/nfs/",
                "key_count_per_file": 2
            }
        }
    ])";
    }

private:
    std::unique_ptr<ClientConfig> client_config_;
    InitParams init_params_;
    std::string root_path_;
};

TEST_F(SdkWrapperTest, RangeOffsetsMustMatchUriCount) {
    SdkWrapper wrapper;
    ASSERT_EQ(ER_OK, wrapper.Init(client_config_, init_params_));
    EXPECT_EQ(ER_INVALID_PARAMS, wrapper.TransferRanges(TransferDirection::Write,
              {DataStorageUri("file://test/data")}, BlockBuffers(1), {}, 0));
    EXPECT_EQ(ER_SERVICE_UNSUPPORTED, wrapper.TransferRanges(TransferDirection::Write,
              {DataStorageUri("pace://pool/1"), DataStorageUri("file://nfs_test/data")}, BlockBuffers(2), {0, 0}, 0));
    EXPECT_EQ(ER_SERVICE_UNSUPPORTED, wrapper.TransferRanges(TransferDirection::Read,
              {DataStorageUri("pace://nfs_test/1")}, BlockBuffers(1), {0}, 0));
}

TEST_F(SdkWrapperTest, TestInit) {
    SdkWrapper sdk_wrapper;
    ASSERT_EQ(ER_OK, sdk_wrapper.Init(client_config_, init_params_));
}

TEST_F(SdkWrapperTest, CompletionPolicyReachesBackendWithoutChangingOrdinaryClients) {
    for (const bool wait : {false, true}) {
        auto config = CreateTestClientConfig();
        SdkWrapper wrapper;
        ASSERT_EQ(ER_OK, wrapper.Init(config, init_params_, nullptr, wait));
        const auto backend = config->sdk_wrapper_config()->GetSdkBackendConfig(DataStorageType::DATA_STORAGE_TYPE_NFS);
        ASSERT_NE(nullptr, backend);
        EXPECT_EQ(wait ? 2000 : 0, backend->completion_wait_timeout_ms());
    }
}

TEST_F(SdkWrapperTest, TestInitWithEmptyWrapperConfig) {
    SdkWrapper sdk_wrapper;
    ASSERT_EQ(ER_INVALID_CLIENT_CONFIG, sdk_wrapper.Init(nullptr, init_params_));
}

TEST_F(SdkWrapperTest, TestInitWithEmptyStorageConfigs) {
    SdkWrapper sdk_wrapper;
    InitParams init_params = init_params_;
    init_params.storage_configs = "[]";
    ASSERT_EQ(ER_INVALID_STORAGE_CONFIG, sdk_wrapper.Init(client_config_, init_params));
}

TEST_F(SdkWrapperTest, TestInitWithInvalidStorageConfigs) {
    SdkWrapper sdk_wrapper;
    InitParams init_params = init_params_;
    init_params.storage_configs = "[invalid json]";
    ASSERT_EQ(ER_INVALID_STORAGE_CONFIG, sdk_wrapper.Init(client_config_, init_params));
}

TEST_F(SdkWrapperTest, TestPrepareSharedMemoryRegistrationOwnsFd) {
    FILE *file = tmpfile();
    ASSERT_NE(file, nullptr);
    ASSERT_EQ(ftruncate(fileno(file), static_cast<off_t>(init_params_.regist_span->size)), 0);

    SharedMemoryRegistration registration;
    registration.base = init_params_.regist_span->base;
    registration.size = init_params_.regist_span->size;
    registration.fd = fileno(file);

    SdkWrapper sdk_wrapper;
    SharedMemoryRegistration prepared_registration;
    ASSERT_EQ(ER_OK, sdk_wrapper.PrepareSharedMemoryRegistration(registration, prepared_registration));
    EXPECT_NE(prepared_registration.fd, registration.fd);
    const int fd_flags = fcntl(prepared_registration.fd, F_GETFD);
    ASSERT_GE(fd_flags, 0);
    EXPECT_NE(fd_flags & FD_CLOEXEC, 0);

    ASSERT_EQ(fclose(file), 0);
    struct stat file_stat {};
    EXPECT_EQ(fstat(prepared_registration.fd, &file_stat), 0);
}

#ifdef __linux__
namespace {
thread_local std::string erdma_fd_path;
} // namespace

extern "C" ssize_t __real_readlink(const char *path, char *target, size_t size);
extern "C" ssize_t __wrap_readlink(const char *path, char *target, size_t size) {
    if (!erdma_fd_path.empty() && erdma_fd_path == path) {
        return std::string_view("anon_inode:[erdma_mem]").copy(target, size);
    }
    return __real_readlink(path, target, size);
}

TEST_F(SdkWrapperTest, TestPrepareSharedMemoryRegistrationAcceptsErdmaBuffer) {
    const auto close_file = [](FILE *f) { fclose(f); };
    std::unique_ptr<FILE, decltype(close_file)> file(tmpfile(), close_file);
    ASSERT_NE(file, nullptr);
    const auto &span = *init_params_.regist_span;
    SharedMemoryRegistration registration{span.base, span.size, fileno(file.get())};
    SdkWrapper wrapper;
    SharedMemoryRegistration prepared;

    // The empty file reports zero size. Simulate only its eRDMA procfs link.
    erdma_fd_path = "/proc/self/fd/" + std::to_string(registration.fd);
    auto ec = wrapper.PrepareSharedMemoryRegistration(registration, prepared);
    erdma_fd_path.clear();

    ASSERT_EQ(ER_OK, ec);
    EXPECT_EQ(registration.size, prepared.size);
}
#endif

TEST_F(SdkWrapperTest, TestDestructorKeepsSharedMemoryFdAliveForRunningTasks) {
    FILE *file = tmpfile();
    ASSERT_NE(file, nullptr);
    ASSERT_EQ(ftruncate(fileno(file), static_cast<off_t>(init_params_.regist_span->size)), 0);

    SharedMemoryRegistration registration;
    registration.base = init_params_.regist_span->base;
    registration.size = init_params_.regist_span->size;
    registration.fd = fileno(file);

    auto sdk_wrapper = std::make_unique<SdkWrapper>();
    SharedMemoryRegistration prepared_registration;
    ASSERT_EQ(ER_OK, sdk_wrapper->PrepareSharedMemoryRegistration(registration, prepared_registration));
    const int owned_fd = prepared_registration.fd;

    sdk_wrapper->wait_task_thread_pool_ = std::make_unique<LockFreeThreadPool>(1, 1, "SdkWrapperTestPool");
    ASSERT_TRUE(sdk_wrapper->wait_task_thread_pool_->start());

    std::promise<void> task_started;
    auto task_started_future = task_started.get_future();
    std::promise<void> allow_task_finish;
    auto allow_task_finish_future = allow_task_finish.get_future().share();
    std::atomic<bool> fd_valid_in_task{false};
    auto task_result = sdk_wrapper->wait_task_thread_pool_->async([&]() {
        task_started.set_value();
        allow_task_finish_future.wait();
        struct stat file_stat {};
        fd_valid_in_task.store(fstat(owned_fd, &file_stat) == 0);
        return ER_OK;
    });
    ASSERT_EQ(task_started_future.wait_for(std::chrono::seconds(1)), std::future_status::ready);

    std::promise<void> destructor_started;
    auto destructor_started_future = destructor_started.get_future();
    std::thread destroyer([&]() {
        destructor_started.set_value();
        sdk_wrapper.reset();
    });
    EXPECT_EQ(destructor_started_future.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    allow_task_finish.set_value();
    destroyer.join();

    EXPECT_EQ(task_result.get(), ER_OK);
    EXPECT_TRUE(fd_valid_in_task.load());
    EXPECT_EQ(fcntl(owned_fd, F_GETFD), -1);
    ASSERT_EQ(fclose(file), 0);
}

TEST_F(SdkWrapperTest, TestPrepareSharedMemoryRegistrationRejectsInvalidValues) {
    SdkWrapper sdk_wrapper;
    SharedMemoryRegistration prepared_registration;
    SharedMemoryRegistration registration;

    registration.fd = 0;
    EXPECT_EQ(ER_INVALID_PARAMS, sdk_wrapper.PrepareSharedMemoryRegistration(registration, prepared_registration));

    registration = SharedMemoryRegistration();
    registration.base = init_params_.regist_span->base;
    EXPECT_EQ(ER_INVALID_PARAMS, sdk_wrapper.PrepareSharedMemoryRegistration(registration, prepared_registration));

    FILE *file = tmpfile();
    ASSERT_NE(file, nullptr);
    registration = SharedMemoryRegistration();
    registration.base = init_params_.regist_span->base;
    registration.size = init_params_.regist_span->size;
    registration.fd = fileno(file);
    EXPECT_EQ(ER_INVALID_PARAMS, sdk_wrapper.PrepareSharedMemoryRegistration(registration, prepared_registration));
    ASSERT_EQ(fclose(file), 0);
}

TEST_F(SdkWrapperTest, TestUpdateTairMempoolSdkConfigWithSharedMemory) {
    FILE *file = tmpfile();
    ASSERT_NE(file, nullptr);
    ASSERT_EQ(ftruncate(fileno(file), static_cast<off_t>(init_params_.regist_span->size)), 0);

    SharedMemoryRegistration registration;
    registration.base = init_params_.regist_span->base;
    registration.size = init_params_.regist_span->size;
    registration.fd = fileno(file);

    SdkWrapper sdk_wrapper;
    SharedMemoryRegistration prepared_registration;
    ASSERT_EQ(ER_OK, sdk_wrapper.PrepareSharedMemoryRegistration(registration, prepared_registration));
    std::vector<SharedMemoryRegistration> host_registrations{prepared_registration};
    std::vector<GpuMemorySpan> gpu_registrations{{reinterpret_cast<void *>(0x1000), 4096, 0}};

    for (const auto type :
         {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD}) {
        SCOPED_TRACE(static_cast<int>(type));
        auto config = std::make_shared<TairMempoolSdkConfig>(type);
        const auto release_state = std::make_shared<GpuMemoryReleaseState>();
        ASSERT_EQ(ER_OK, sdk_wrapper.UpdateTairMempoolSdkConfig(config, host_registrations, gpu_registrations, release_state));
        EXPECT_EQ(config->shm_fd(), prepared_registration.fd);
        EXPECT_EQ(config->shm_size(), registration.size);
        EXPECT_EQ(config->client_base(), registration.base);
        ASSERT_EQ(config->host_memory_spans().size(), 1u);
        EXPECT_EQ(config->host_memory_spans()[0].base, registration.base);
        ASSERT_EQ(config->gpu_memory_spans().size(), 1u);
        EXPECT_EQ(config->gpu_memory_spans()[0].base, reinterpret_cast<void *>(0x1000));
        EXPECT_EQ(config->gpu_memory_spans()[0].size, 4096u);
        EXPECT_EQ(config->gpu_memory_spans()[0].device_id, 0);
        EXPECT_EQ(config->gpu_release_state(), release_state);
    }

    ASSERT_EQ(fclose(file), 0);
}

TEST_F(SdkWrapperTest, TestUpdateTairMempoolSdkConfigCarriesEveryHostSpanInOrder) {
    std::vector<SharedMemoryRegistration> host_registrations;
    for (size_t i = 0; i < 3; ++i) {
        auto *base = static_cast<uint8_t *>(init_params_.regist_span->base) + 4096 * i;
        host_registrations.push_back(SharedMemoryRegistration{base, 4096 * (i + 1), 100 + static_cast<int>(i)});
    }

    SdkWrapper sdk_wrapper;
    auto config = std::make_shared<TairMempoolSdkConfig>(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL);
    ASSERT_EQ(ER_OK, sdk_wrapper.UpdateTairMempoolSdkConfig(config, host_registrations, {}));

    const auto &spans = config->host_memory_spans();
    ASSERT_EQ(spans.size(), host_registrations.size());
    for (size_t i = 0; i < spans.size(); ++i) {
        SCOPED_TRACE(i);
        EXPECT_EQ(spans[i].base, host_registrations[i].base);
        EXPECT_EQ(spans[i].size, host_registrations[i].size);
        EXPECT_EQ(spans[i].fd, host_registrations[i].fd);
    }
    // The legacy single-segment fields mirror the first span.
    EXPECT_EQ(config->shm_fd(), host_registrations.front().fd);
    EXPECT_EQ(config->shm_size(), host_registrations.front().size);
    EXPECT_EQ(config->client_base(), host_registrations.front().base);
}

TEST_F(SdkWrapperTest, TestUpdateTairMempoolSdkConfigWithoutHostSpansClearsLegacyFields) {
    SdkWrapper sdk_wrapper;
    auto config = std::make_shared<TairMempoolSdkConfig>(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL);
    config->set_shm_fd(42);
    config->set_shm_size(1024);
    config->set_client_base(init_params_.regist_span->base);

    ASSERT_EQ(ER_OK, sdk_wrapper.UpdateTairMempoolSdkConfig(config, {}, {}));
    EXPECT_TRUE(config->host_memory_spans().empty());
    EXPECT_EQ(config->shm_fd(), -1);
    EXPECT_EQ(config->shm_size(), 0u);
    EXPECT_EQ(config->client_base(), nullptr);
}

TEST_F(SdkWrapperTest, TestInitOwnsOneFdPerHostSpan) {
    std::vector<FILE *> files;
    std::vector<SharedMemoryRegistration> host_registrations;
    for (size_t i = 0; i < 2; ++i) {
        FILE *file = tmpfile();
        ASSERT_NE(file, nullptr);
        files.push_back(file);
        ASSERT_EQ(ftruncate(fileno(file), 4096), 0);
        auto *base = static_cast<uint8_t *>(init_params_.regist_span->base) + 4096 * i;
        host_registrations.push_back(SharedMemoryRegistration{base, 4096, fileno(file)});
    }

    SdkWrapper sdk_wrapper;
    ASSERT_EQ(ER_OK, sdk_wrapper.Init(client_config_, init_params_, host_registrations));
    ASSERT_EQ(sdk_wrapper.owned_shm_fds_.size(), host_registrations.size());
    for (size_t i = 0; i < host_registrations.size(); ++i) {
        SCOPED_TRACE(i);
        EXPECT_NE(sdk_wrapper.owned_shm_fds_[i], host_registrations[i].fd);
        struct stat file_stat{};
        EXPECT_EQ(fstat(sdk_wrapper.owned_shm_fds_[i], &file_stat), 0);
    }
    for (FILE *file : files) {
        ASSERT_EQ(fclose(file), 0);
    }
}

// TODO: mock mooncake
//  TEST_F(SdkWrapperTest, TestInitWithMooncake) {
//  #ifdef ENABLE_MOONCAKE
//      auto wrapper_config = CreateTestWrapperConfig();
//      auto mooncake_config = std::make_shared<MooncakeSdkConfig>();
//      mooncake_config->set_type(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE);
//      mooncake_config->set_location("*");
//      mooncake_config->set_put_replica_num(2);
//      wrapper_config->sdk_config_map_[DataStorageType::DATA_STORAGE_TYPE_MOONCAKE] = mooncake_config;
//      InitParams init_params;
//      {
//          SdkWrapper sdk_wrapper;
//          ASSERT_FALSE(sdk_wrapper.Init(wrapper_config, init_params));
//      }
//      {
//          SdkWrapper sdk_wrapper;
//          ASSERT_TRUE(sdk_wrapper.Init(wrapper_config, init_params_));
//      }
//      ASSERT_TRUE(false);
//  #else
//      GTEST_SKIP() << "mooncake not enabled, skipping init sdk wrapper with mooncake config";
//  #endif
//  }

TEST_F(SdkWrapperTest, TestPutAndGet) {
    SdkWrapper sdk_wrapper;
    ASSERT_EQ(ER_OK, sdk_wrapper.Init(client_config_, init_params_));
    std::vector<DataStorageUri> remote_uris;
    remote_uris.push_back(DataStorageUri("file://nfs_test/" + root_path_ + "/nfs/0/0/1?blkid=0&size=1024"));
    BlockBuffers local_buffers;
    BlockBuffer buffer;
    local_buffers.push_back(buffer);
    auto actual_remote_uris = std::make_shared<std::vector<DataStorageUri>>();
    ASSERT_EQ(ER_OK, sdk_wrapper.Put(remote_uris, local_buffers, actual_remote_uris));
    ASSERT_EQ(actual_remote_uris->size(), 1);
    ASSERT_EQ(actual_remote_uris->at(0).ToUriString(), remote_uris[0].ToUriString());

    ASSERT_EQ(ER_OK, sdk_wrapper.Get(*actual_remote_uris, local_buffers));
}

TEST_F(SdkWrapperTest, TestValid) {
    SdkWrapper sdk_wrapper;
    std::vector<DataStorageUri> remote_uris;
    remote_uris.push_back(DataStorageUri("file://nfs_test/nfs/0/0/1?blkid=0"));
    BlockBuffers local_buffers;
    ASSERT_EQ(ER_INVALID_PARAMS, sdk_wrapper.Valid(remote_uris, local_buffers));
    BlockBuffer buffer;
    local_buffers.push_back(buffer);
    ASSERT_EQ(ER_OK, sdk_wrapper.Valid(remote_uris, local_buffers));
}

TEST_F(SdkWrapperTest, TestGetSdk) {
    SdkWrapper sdk_wrapper;
    ASSERT_EQ(ER_OK, sdk_wrapper.Init(client_config_, init_params_));
    DataStorageUri remote_uri("file://nfs_test/nfs/0/0/1?blkid=0");
    ASSERT_TRUE(sdk_wrapper.GetSdk(remote_uri));
    remote_uri = DataStorageUri("file://invalid/nfs/1/0/1?blkid=0");
    ASSERT_FALSE(sdk_wrapper.GetSdk(remote_uri));
#if ENABLE_HF3FS && USING_CUDA
    remote_uri = DataStorageUri("3fs://3fs_test/3fs_test/0/1?blkid=0");
    // ASSERT_TRUE(sdk_wrapper.GetSdk(remote_uri));
#endif
    remote_uri = DataStorageUri("invalid:///mnt/nfs/0/0/1?blkid=0");
    ASSERT_FALSE(sdk_wrapper.GetSdk(remote_uri));
}

TEST_F(SdkWrapperTest, TestUpdateMooncakeSdkConfig) {
    SdkWrapper sdk_wrapper;
    RegistSpan span;
    span.base = init_params_.regist_span->base;
    span.size = init_params_.regist_span->size;
    auto sdk_backend_config =
        client_config_->sdk_wrapper_config()->GetSdkBackendConfig(DataStorageType::DATA_STORAGE_TYPE_NFS);
    ASSERT_TRUE(sdk_backend_config);
    ASSERT_EQ(ER_OK, sdk_wrapper.UpdateMooncakeSdkConfig(sdk_backend_config, nullptr, ""));
    ASSERT_EQ(ER_OK, sdk_wrapper.UpdateMooncakeSdkConfig(sdk_backend_config, &span, ""));

    // Mooncake takes exactly the span it is handed: a caller that only fills the
    // multi-segment host list leaves it null, and that must fail loudly instead of
    // silently covering just the first segment.
    auto mooncake_config = std::make_shared<MooncakeSdkConfig>();
    mooncake_config->set_location("*");
    mooncake_config->set_put_replica_num(2);
    ASSERT_EQ(ER_INVALID_PARAMS, sdk_wrapper.UpdateMooncakeSdkConfig(mooncake_config, nullptr, "tp0"));
    EXPECT_EQ(nullptr, mooncake_config->local_mem_ptr());
    EXPECT_EQ(0u, mooncake_config->local_buffer_size());

    ASSERT_EQ(ER_OK, sdk_wrapper.UpdateMooncakeSdkConfig(mooncake_config, &span, "tp0"));
    EXPECT_EQ(mooncake_config->local_mem_ptr(), span.base);
    EXPECT_EQ(mooncake_config->local_buffer_size(), span.size);
    EXPECT_EQ("tp0", mooncake_config->self_location_spec_name());
}

TEST_F(SdkWrapperTest, TestInitMooncakeRequiresOneHostRegion) {
    auto client_config = std::make_unique<ClientConfig>();
    ASSERT_TRUE(client_config->FromJsonString(R"({
        "instance_group": "group",
        "instance_id": "instance",
        "address": ["127.0.0.1:8080"],
        "block_size": 128,
        "sdk_config": {
            "thread_num": 8,
            "queue_size": 2000,
            "sdk_backend_configs": [{"type": "mooncake", "location": "*", "put_replica_num": 1}],
            "timeout_config": {"put_timeout_ms": 2000, "get_timeout_ms": 2000}
        },
        "model_deployment": {
            "model_name": "test_model",
            "dtype": "FP8",
            "use_mla": false,
            "tp_size": 1,
            "dp_size": 1,
            "pp_size": 1
        },
        "location_spec_infos": {"tp0": 1024}
    })"));
    InitParams params = init_params_;
    params.storage_configs = R"([{"type": "mooncake", "global_unique_name": "mooncake_test", "storage_spec": {}}])";

    // No single host region (e.g. a caller that filled several segments): mooncake
    // is rejected while configuring it, so the failure names the real cause and
    // happens before the SDK is created.
    params.regist_span = nullptr;
    {
        SdkWrapper sdk_wrapper;
        EXPECT_EQ(ER_INVALID_PARAMS, sdk_wrapper.Init(client_config, params));
    }
    // With the single region present, configuration passes; creating the SDK is
    // what fails next, and only because this build has no mooncake support.
    params.regist_span = init_params_.regist_span;
    {
        SdkWrapper sdk_wrapper;
        EXPECT_NE(ER_INVALID_PARAMS, sdk_wrapper.Init(client_config, params));
    }
}

// ============================================================================
// Multi-storage test fixture
// ============================================================================
class SdkWrapperMultiStorageTest : public TESTBASE {
public:
    void SetUp() override {
        root_path_ = GetPrivateTestRuntimeDataPath();
        client_config_ = CreateTestClientConfig();
        init_params_.role_type = RoleType::WORKER;
        init_params_.regist_span = new RegistSpan();
        auto buffer = malloc(1024 * 1024);
        init_params_.regist_span->base = buffer;
        init_params_.regist_span->size = 1024 * 1024;
        init_params_.self_location_spec_name = "tp0";
        init_params_.storage_configs = CreateMultiStorageConfigs();
    }

    void TearDown() override {
        free(init_params_.regist_span->base);
        delete init_params_.regist_span;
    }

protected:
    std::unique_ptr<ClientConfig> client_config_;
    InitParams init_params_;
    std::string root_path_;

private:
    std::unique_ptr<ClientConfig> CreateTestClientConfig() {
        auto client_config = std::make_unique<ClientConfig>();
        std::string client_config_str = R"({
            "instance_group": "group",
            "instance_id": "instance",
            "address": ["127.0.0.1:8080"],
            "block_size": 128,
            "sdk_config": {
                "thread_num": 8,
                "queue_size": 2000,
                "sdk_backend_configs": [{"type": "file"}],
                "timeout_config": {
                    "put_timeout_ms": 2000,
                    "get_timeout_ms": 2000
                }
            },
            "model_deployment": {
                "model_name": "test_model",
                "dtype": "FP8",
                "use_mla": false,
                "tp_size": 1,
                "dp_size": 1,
                "pp_size": 1
            },
            "location_spec_infos": {"tp0": 1024}
        })";
        client_config->FromJsonString(client_config_str);
        return client_config;
    }

    std::string CreateMultiStorageConfigs() {
        return "["
               R"({"type":"file","global_unique_name":"nfs_a","storage_spec":{"root_path":")" +
               root_path_ +
               R"(/nfs_a/","key_count_per_file":2}},)"
               R"({"type":"file","global_unique_name":"nfs_b","storage_spec":{"root_path":")" +
               root_path_ +
               R"(/nfs_b/","key_count_per_file":2}})"
               "]";
    }
};

TEST_F(SdkWrapperMultiStorageTest, TestMixedStoragePutAndGet) {
    SdkWrapper sdk_wrapper;
    ASSERT_EQ(ER_OK, sdk_wrapper.Init(client_config_, init_params_));

    // 同 backend 使用同 path（不同 blkid），避免 SDK 内部 SplitByPath 导致重排
    std::vector<DataStorageUri> remote_uris = {
        DataStorageUri("file://nfs_a/" + root_path_ + "/nfs_a/0/0/1?blkid=0&size=1024"),
        DataStorageUri("file://nfs_b/" + root_path_ + "/nfs_b/0/0/1?blkid=1&size=1024"),
        DataStorageUri("file://nfs_a/" + root_path_ + "/nfs_a/0/0/1?blkid=2&size=1024"),
    };
    BlockBuffers local_buffers = {BlockBuffer(), BlockBuffer(), BlockBuffer()};

    auto actual_remote_uris = std::make_shared<std::vector<DataStorageUri>>();
    ASSERT_EQ(ER_OK, sdk_wrapper.Put(remote_uris, local_buffers, actual_remote_uris));

    ASSERT_EQ(actual_remote_uris->size(), 3);
    ASSERT_EQ(actual_remote_uris->at(0).ToUriString(), remote_uris[0].ToUriString());
    ASSERT_EQ(actual_remote_uris->at(1).ToUriString(), remote_uris[1].ToUriString());
    ASSERT_EQ(actual_remote_uris->at(2).ToUriString(), remote_uris[2].ToUriString());

    ASSERT_EQ(ER_OK, sdk_wrapper.Get(*actual_remote_uris, local_buffers));
}

TEST_F(SdkWrapperMultiStorageTest, TestSingleStorageBackwardCompat) {
    SdkWrapper sdk_wrapper;
    ASSERT_EQ(ER_OK, sdk_wrapper.Init(client_config_, init_params_));

    std::vector<DataStorageUri> remote_uris = {
        DataStorageUri("file://nfs_a/" + root_path_ + "/nfs_a/0/0/1?blkid=0&size=1024"),
        DataStorageUri("file://nfs_a/" + root_path_ + "/nfs_a/0/0/1?blkid=1&size=1024"),
    };
    BlockBuffers local_buffers = {BlockBuffer(), BlockBuffer()};

    auto actual_remote_uris = std::make_shared<std::vector<DataStorageUri>>();
    ASSERT_EQ(ER_OK, sdk_wrapper.Put(remote_uris, local_buffers, actual_remote_uris));
    ASSERT_EQ(actual_remote_uris->size(), 2);
    ASSERT_EQ(actual_remote_uris->at(0).ToUriString(), remote_uris[0].ToUriString());
    ASSERT_EQ(actual_remote_uris->at(1).ToUriString(), remote_uris[1].ToUriString());

    ASSERT_EQ(ER_OK, sdk_wrapper.Get(*actual_remote_uris, local_buffers));
}

TEST_F(SdkWrapperMultiStorageTest, TestMixedStorageWithInvalidSdk) {
    SdkWrapper sdk_wrapper;
    ASSERT_EQ(ER_OK, sdk_wrapper.Init(client_config_, init_params_));

    std::vector<DataStorageUri> remote_uris = {
        DataStorageUri("file://nfs_a/" + root_path_ + "/nfs_a/0/0/1?blkid=0&size=1024"),
        DataStorageUri("file://unknown_backend/" + root_path_ + "/unknown/0/0/1?blkid=1&size=1024"),
    };
    BlockBuffers local_buffers = {BlockBuffer(), BlockBuffer()};

    auto actual_remote_uris = std::make_shared<std::vector<DataStorageUri>>();
    ASSERT_EQ(ER_SDK_ERROR_BUFFER_SAFE, sdk_wrapper.Put(remote_uris, local_buffers, actual_remote_uris));
    ASSERT_EQ(ER_SDK_ERROR_BUFFER_SAFE, sdk_wrapper.Get(remote_uris, local_buffers));
}

TEST_F(SdkWrapperMultiStorageTest, TestGroupBySdk) {
    SdkWrapper sdk_wrapper;
    ASSERT_EQ(ER_OK, sdk_wrapper.Init(client_config_, init_params_));

    std::vector<DataStorageUri> remote_uris = {
        DataStorageUri("file://nfs_a/" + root_path_ + "/nfs_a/0/0/1?blkid=0&size=1024"),
        DataStorageUri("file://nfs_b/" + root_path_ + "/nfs_b/0/0/2?blkid=1&size=1024"),
        DataStorageUri("file://nfs_a/" + root_path_ + "/nfs_a/0/0/3?blkid=2&size=1024"),
    };
    BlockBuffers local_buffers = {BlockBuffer(), BlockBuffer(), BlockBuffer()};

    std::vector<SdkWrapper::SdkGroup> groups;
    ASSERT_EQ(ER_OK, sdk_wrapper.GroupBySdk(remote_uris, local_buffers, groups));
    ASSERT_EQ(groups.size(), 2);

    // 第一组 nfs_a: indices 0, 2
    ASSERT_EQ(groups[0].indices.size(), 2);
    ASSERT_EQ(groups[0].indices[0], 0);
    ASSERT_EQ(groups[0].indices[1], 2);
    ASSERT_EQ(groups[0].uris.size(), 2);
    ASSERT_EQ(groups[0].buffers.size(), 2);

    // 第二组 nfs_b: index 1
    ASSERT_EQ(groups[1].indices.size(), 1);
    ASSERT_EQ(groups[1].indices[0], 1);
    ASSERT_EQ(groups[1].uris.size(), 1);
    ASSERT_EQ(groups[1].buffers.size(), 1);
}

// ============================================================================
// ============================================================================

// 可控 fake SDK：记录 Get/Put 调用，可注入延迟；Init 观测 wrapper 注入的静态预算。
struct FakeSdkControl {
    int drain_grace_ms = 0;
    std::atomic<int> get_call_count{0};
    std::atomic<int> put_call_count{0};
    std::atomic<int> get_delay_ms{0}; // Get 内的睡眠时长（模拟慢 I/O）
    std::atomic<int> get_result{static_cast<int>(ER_OK)};
    std::atomic<bool> return_put_uris{false};
    std::shared_future<void> allow_get_return;
    // Init 时观测到的注入预算（TestStaticBudgetInjection 用）：wrapper 应把自身
    // timeout_config 注入 SdkBackendConfig，后端据此自律。
    std::atomic<int> observed_get_budget_ms{0};
    std::atomic<int> observed_put_budget_ms{0};
    std::atomic<int64_t> observed_get_deadline_ms{0};
    std::atomic<int64_t> observed_put_deadline_ms{0};
};

class FakeSdk : public SdkInterface {
public:
    explicit FakeSdk(std::shared_ptr<FakeSdkControl> ctrl) : ctrl_(std::move(ctrl)) {}

    ClientErrorCode Init(const std::shared_ptr<SdkBackendConfig> &sdk_backend_config,
                         const std::shared_ptr<StorageConfig> &) override {
        if (sdk_backend_config) {
            ctrl_->observed_get_budget_ms.store(sdk_backend_config->timeout_config().get_timeout_ms());
            ctrl_->observed_put_budget_ms.store(sdk_backend_config->timeout_config().put_timeout_ms());
        }
        return ER_OK;
    }
    SdkType Type() override { return SdkType::LOCAL_FILE; }
    ClientErrorCode Get(const std::vector<DataStorageUri> &, const BlockBuffers &) override {
        ctrl_->get_call_count.fetch_add(1);
        if (ctrl_->allow_get_return.valid()) {
            ctrl_->allow_get_return.wait_for(std::chrono::seconds(10));
        }
        int delay_ms = ctrl_->get_delay_ms.load();
        if (delay_ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
        }
        return static_cast<ClientErrorCode>(ctrl_->get_result.load());
    }
    ClientErrorCode Put(const std::vector<DataStorageUri> &uris,
                        const BlockBuffers &,
                        std::shared_ptr<std::vector<DataStorageUri>> actual_uris) override {
        ctrl_->put_call_count.fetch_add(1);
        if (ctrl_->return_put_uris.load()) {
            *actual_uris = uris;
        }
        return ER_OK;
    }
    ClientErrorCode GetWithDeadline(const std::vector<DataStorageUri> &uris,
                                    const BlockBuffers &buffers,
                                    int64_t deadline_ms) override {
        ctrl_->observed_get_deadline_ms.store(deadline_ms);
        return Get(uris, buffers);
    }
    ClientErrorCode PutWithDeadline(const std::vector<DataStorageUri> &uris,
                                    const BlockBuffers &buffers,
                                    std::shared_ptr<std::vector<DataStorageUri>> actual_uris,
                                    int64_t deadline_ms) override {
        ctrl_->observed_put_deadline_ms.store(deadline_ms);
        return Put(uris, buffers, std::move(actual_uris));
    }

protected:
    ClientErrorCode Alloc(const std::vector<DataStorageUri> &, std::vector<DataStorageUri> &) override { return ER_OK; }

    std::shared_ptr<FakeSdkControl> ctrl_;
};

// Test-only factory returning FakeSdk for NFS; production code has no test hooks.
class FakeSdkFactory : public SdkFactory {
public:
    explicit FakeSdkFactory(std::shared_ptr<FakeSdkControl> ctrl) : ctrl_(std::move(ctrl)) {}

    std::shared_ptr<SdkInterface> CreateSdk(const DataStorageType &type,
                                            const std::shared_ptr<SdkBackendConfig> &sdk_backend_config,
                                            const std::shared_ptr<StorageConfig> &storage_config) override {
        if (type == DataStorageType::DATA_STORAGE_TYPE_NFS) {
            auto sdk = std::make_shared<FakeSdk>(ctrl_);
            return sdk->Init(sdk_backend_config, storage_config) == ER_OK ? sdk : nullptr;
        }
        return SdkFactory::CreateSdk(type, sdk_backend_config, storage_config);
    }

private:
    std::shared_ptr<FakeSdkControl> ctrl_;
};

// Init wrapper with a fake factory injected (-fno-access-control).
// Caller keeps the returned factory alive for the wrapper's lifetime.
std::unique_ptr<FakeSdkFactory> InitWrapperWithFake(SdkWrapper &wrapper,
                                                    const std::shared_ptr<FakeSdkControl> &ctrl,
                                                    const std::unique_ptr<ClientConfig> &client_config,
                                                    InitParams &init_params,
                                                    ClientErrorCode &ec) {
    auto factory = std::make_unique<FakeSdkFactory>(ctrl);
    wrapper.sdk_factory_ = factory.get();
    ec = wrapper.Init(client_config, init_params);
    return factory;
}

// 覆盖 timeout_config 的 ClientConfig（其余字段与 fixture 一致）。
std::unique_ptr<ClientConfig> MakeClientConfigWithTimeouts(int put_timeout_ms, int get_timeout_ms) {
    auto client_config = std::make_unique<ClientConfig>();
    std::string client_config_str = R"({
        "instance_group": "group",
        "instance_id": "instance",
        "address": ["127.0.0.1:8080"],
        "block_size": 128,
        "sdk_config": {
            "thread_num": 8,
            "queue_size": 2000,
            "sdk_backend_configs": [{"type": "file"}],
            "timeout_config": {
                "put_timeout_ms": )" +
                                    std::to_string(put_timeout_ms) + R"(,
                "get_timeout_ms": )" +
                                    std::to_string(get_timeout_ms) + R"(
            }
        },
        "model_deployment": {
            "model_name": "test_model", "dtype": "FP8", "use_mla": false,
            "tp_size": 1, "dp_size": 1, "pp_size": 1
        },
        "location_spec_infos": {"tp0": 1024}
    })";
    client_config->FromJsonString(client_config_str);
    return client_config;
}

// Wait for a condition to hold (deadline/admission events happen asynchronously).
bool WaitForTrue(const std::function<bool()> &cond, int max_retry = 300) {
    for (int i = 0; i < max_retry; ++i) {
        if (cond()) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return false;
}

class SynchronousFakeSdk : public FakeSdk {
public:
    SynchronousFakeSdk(std::shared_ptr<FakeSdkControl> ctrl, int64_t decision_ms, ReadSafetyQuery query = {})
        : FakeSdk(std::move(ctrl)), decision_ms_(decision_ms), query_(std::move(query)) {}
    bool UsesSynchronousHostRead(const BlockBuffers &) const override { return true; }
    int ReadDrainGraceMs() const override { return ctrl_->drain_grace_ms; }
    SynchronousReadResult GetSynchronousHost(const std::vector<DataStorageUri> &uris,
                                             const BlockBuffers &buffers, int64_t deadline_ms) override {
        return {GetWithDeadline(uris, buffers, deadline_ms), decision_ms_};
    }
    ClientErrorCode GetWithReadSafety(const std::vector<DataStorageUri> &uris, const BlockBuffers &buffers,
                                      int64_t deadline_ms, ReadSafetyQuery &query, int64_t *decision_ms) override {
        if (decision_ms) *decision_ms = decision_ms_;
        query = query_;
        return GetWithDeadline(uris, buffers, deadline_ms);
    }

private:
    int64_t decision_ms_;
    ReadSafetyQuery query_;
};

class SynchronousWriteFake : public FakeSdk {
public:
    explicit SynchronousWriteFake(std::shared_ptr<FakeSdkControl> ctrl) : FakeSdk(std::move(ctrl)) {}
    bool UsesSynchronousHostWrite(const BlockBuffers &) const override { return true; }
    int ReadDrainGraceMs() const override { return ctrl_->drain_grace_ms; }
    SynchronousReadResult PutSynchronousHost(const std::vector<DataStorageUri> &uris, const BlockBuffers &,
                                             std::vector<DataStorageUri> &output, int64_t deadline_ms) override {
        ctrl_->observed_put_deadline_ms.store(deadline_ms);
        ++ctrl_->put_call_count;
        if (reply_.valid()) {
            const auto end = std::chrono::steady_clock::time_point(
                std::chrono::milliseconds(deadline_ms + ReadDrainGraceMs()));
            if (reply_.wait_until(end) == std::future_status::timeout) return {ER_SDK_TIMEOUT, deadline_ms};
        }
        if (gate_.valid()) gate_.wait_for(std::chrono::seconds(10));
        output = uris;
        return result_;
    }

    SynchronousReadResult result_{ER_OK};
    std::shared_future<void> reply_;
    std::shared_future<void> gate_;
};

class PushWriteFake : public FakeSdk {
public:
    using FakeSdk::FakeSdk;
    SdkType Type() override { return SdkType::TAIR_MEMPOOL; }
    bool IsTransparentHostWrite(const BlockBuffers &buffers) const override {
        return transparent_ && buffers.at(0).iovs.at(0).type == MemoryType::CPU;
    }
    ClientErrorCode Put(const std::vector<DataStorageUri> &uris, const BlockBuffers &,
                        std::shared_ptr<std::vector<DataStorageUri>> output) override {
        ++ctrl_->put_call_count;
        if (gate_.valid()) gate_.wait_for(std::chrono::seconds(5));
        *output = uris;
        return result_;
    }
    bool transparent_ = true;
    ClientErrorCode result_ = ER_OK;
    std::shared_future<void> gate_;
};

TEST_F(SdkWrapperTest, TransparentHostPutAllowsReuseWhileWorkerIsStillRunning) {
    TransferClientImpl client;
    client.sdk_wrapper_ = std::make_unique<SdkWrapper>();
    auto &wrapper = *client.sdk_wrapper_;
    ASSERT_EQ(ER_OK, wrapper.Init(MakeClientConfigWithTimeouts(300, 2000), init_params_));
    auto ctrl = std::make_shared<FakeSdkControl>();
    auto backend = std::make_shared<PushWriteFake>(ctrl);
    std::promise<void> release;
    backend->gate_ = release.get_future().share();
    wrapper.sdk_map_["a"] = backend;
    const BlockBuffers source{BlockBuffer{{Iov{MemoryType::CPU, init_params_.regist_span->base, 1024}}}};
    const auto start = SteadyClockMs();
    auto result = client.SaveKvCaches({"file://a/test?blkid=0&size=1024"}, source);
    release.set_value();
    EXPECT_LT(SteadyClockMs() - start, 2000);
    EXPECT_EQ(1, ctrl->put_call_count.load());
    EXPECT_EQ(ER_SDK_TIMEOUT_BUFFER_SAFE, result.first);
    EXPECT_TRUE(result.second.empty());
    wrapper.wait_task_thread_pool_->waitFinish();
}

TEST_F(SdkWrapperTest, TransparentHostPutMapsOnlyEligibleBatchFailures) {
    SdkWrapper wrapper;
    ASSERT_EQ(ER_OK, wrapper.Init(client_config_, init_params_));
    auto ctrl = std::make_shared<FakeSdkControl>();
    auto backend = std::make_shared<PushWriteFake>(ctrl);
    wrapper.sdk_map_["a"] = backend;
    const DataStorageUri a("file://a/test?blkid=0&size=1024"), b("file://b/test?blkid=1&size=1024");
    const BlockBuffer host{{Iov{MemoryType::CPU, init_params_.regist_span->base, 1024}}};
    auto output = std::make_shared<std::vector<DataStorageUri>>();
    backend->result_ = ER_SDK_TIMEOUT;
    EXPECT_EQ(ER_SDK_TIMEOUT_BUFFER_SAFE, wrapper.Put({a}, {host}, output));
    backend->result_ = ER_INVALID_PARAMS;
    EXPECT_EQ(ER_INVALID_PARAMS, wrapper.Put({a}, {host}, output));
    backend->result_ = ER_SDKWRITE_ERROR;
    EXPECT_EQ(ER_SDK_ERROR_BUFFER_SAFE, wrapper.Put({a}, {host}, output));
    EXPECT_EQ(ER_SDKWRITE_ERROR, wrapper.Put({a}, {BlockBuffer{{Iov{MemoryType::GPU}}}}, output));
    ctrl->get_result = ER_SDK_TIMEOUT;
    EXPECT_EQ(ER_SDK_TIMEOUT, wrapper.Get({a}, {host}));

    auto other = std::make_shared<PushWriteFake>(ctrl);
    other->transparent_ = false;
    wrapper.sdk_map_["b"] = other;
    EXPECT_EQ(ER_SDKWRITE_ERROR, wrapper.Put({a, b}, {host, host}, output));
    wrapper.wait_for_completion_ = true;
    EXPECT_EQ(ER_SDKWRITE_ERROR, wrapper.Put({a}, {host}, output));
}

TEST_F(SdkWrapperTest, SaveKvCachesBoundsDrainAndDoesNotPublishLatePut) {
    using namespace std::chrono_literals;
    TransferClientImpl client;
    client.sdk_wrapper_ = std::make_unique<SdkWrapper>();
    auto &wrapper = *client.sdk_wrapper_;
    auto config = MakeClientConfigWithTimeouts(900, 5000);
    config->sdk_wrapper_config()->set_thread_num(2);
    ASSERT_EQ(ER_OK, wrapper.Init(config, init_params_));
    auto a = std::make_shared<FakeSdkControl>();
    auto b = std::make_shared<FakeSdkControl>();
    b->drain_grace_ms = 400;
    std::promise<void> release, fail;
    auto running = std::make_shared<SynchronousWriteFake>(a);
    auto failing = std::make_shared<SynchronousWriteFake>(b);
    running->gate_ = release.get_future().share();
    failing->gate_ = fail.get_future().share();
    failing->result_ = {ER_SDK_ERROR_BUFFER_SAFE};
    wrapper.sdk_map_["a"] = running;
    wrapper.sdk_map_["b"] = failing;
    const UriStrVec uris{"file://a/test?blkid=0&size=1024", "file://b/test?blkid=1&size=1024"};
    const auto start = SteadyClockMs();
    auto result = std::async(std::launch::async, [&] { return client.SaveKvCaches(uris, BlockBuffers(2)); });
    EXPECT_TRUE(WaitForTrue([&] { return a->put_call_count == 1 && b->put_call_count == 1; }));
    fail.set_value();
    const auto io_deadline = a->observed_put_deadline_ms.load();
    EXPECT_GE(io_deadline, start + 500);
    EXPECT_LE(io_deadline, SteadyClockMs() + 500);
    const auto limit = std::chrono::steady_clock::time_point(std::chrono::milliseconds(io_deadline + 400));
    EXPECT_EQ(std::future_status::timeout, result.wait_until(limit - 150ms));
    // An early failure cannot end the wait while a peer is running. B must.
    EXPECT_EQ(std::future_status::ready, result.wait_until(limit + 300ms));
    release.set_value();
    const auto response = result.get();
    EXPECT_EQ(ER_SDK_TIMEOUT, response.first);
    EXPECT_TRUE(response.second.empty());
    wrapper.wait_task_thread_pool_->waitFinish();
}

TEST_F(SdkWrapperTest, SynchronousHostIoRejectsRetiredWrapper) {
    SdkWrapper wrapper;
    ASSERT_EQ(ER_OK, wrapper.Init(client_config_, init_params_));
    auto ctrl = std::make_shared<FakeSdkControl>();
    wrapper.sdk_map_["put"] = std::make_shared<SynchronousWriteFake>(ctrl);
    wrapper.sdk_map_["get"] = std::make_shared<SynchronousFakeSdk>(ctrl, 0);
    const DataStorageUri put("file://put/test?blkid=1&size=1024");
    const DataStorageUri get("file://get/test?blkid=2&size=1024");
    auto actual = std::make_shared<std::vector<DataStorageUri>>();

    // A previous range transfer outlived its completion grace.
    wrapper.completion_unconfirmed_.store(true);
    EXPECT_EQ(ER_SDK_ERROR_BUFFER_SAFE, wrapper.Put({put}, BlockBuffers(1), actual));
    EXPECT_EQ(ER_SDK_ERROR_BUFFER_SAFE, wrapper.Get({get}, BlockBuffers(1)));
    EXPECT_TRUE(actual->empty());
    EXPECT_EQ(0, ctrl->put_call_count.load());
    EXPECT_EQ(0, ctrl->get_call_count.load());
}

TEST_F(SdkWrapperTest, SynchronousPutTimeoutLeavesSingleWorkerAvailableForPutAndGet) {
    SdkWrapper wrapper;
    client_config_->sdk_wrapper_config()->set_thread_num(1);
    ASSERT_EQ(ER_OK, wrapper.Init(client_config_, init_params_));

    auto silent = std::make_shared<FakeSdkControl>();
    silent->drain_grace_ms = 300;
    auto backend = std::make_shared<SynchronousWriteFake>(silent);
    // Keep the peer silent for the whole test. The backend must exit on its own D + G.
    std::promise<void> unanswered;
    backend->reply_ = unanswered.get_future().share();
    wrapper.sdk_map_["silent"] = backend;
    auto healthy = std::make_shared<FakeSdkControl>();
    wrapper.sdk_map_["put"] = std::make_shared<SynchronousWriteFake>(healthy);
    wrapper.sdk_map_["get"] = std::make_shared<SynchronousFakeSdk>(healthy, 0);

    auto actual = std::make_shared<std::vector<DataStorageUri>>();
    const auto deadline = SteadyClockMs() + 900;
    const DataStorageUri blocked("file://silent/test?blkid=0&size=1024");
    EXPECT_EQ(ER_SDK_TIMEOUT, wrapper.Put({blocked}, BlockBuffers(1), actual, deadline));
    EXPECT_TRUE(actual->empty());
    EXPECT_EQ(1, silent->put_call_count.load());
    EXPECT_EQ(deadline - silent->drain_grace_ms, silent->observed_put_deadline_ms.load());

    // Submit immediately, with independent budgets and no waitFinish or manual unblock.
    const DataStorageUri put("file://put/test?blkid=1&size=1024");
    const DataStorageUri get("file://get/test?blkid=2&size=1024");
    EXPECT_EQ(ER_OK, wrapper.Put({put}, BlockBuffers(1), actual));
    EXPECT_EQ(ER_OK, wrapper.Get({get}, BlockBuffers(1)));
    EXPECT_EQ(1, healthy->put_call_count.load());
    EXPECT_EQ(1, healthy->get_call_count.load());
    EXPECT_GT(healthy->observed_put_deadline_ms.load(), deadline);
    EXPECT_GT(healthy->observed_get_deadline_ms.load(), deadline);
    ASSERT_EQ(1u, actual->size());
    EXPECT_EQ(put.ToUriString(), actual->front().ToUriString());
}

TEST_F(SdkWrapperTest, SynchronousPutDrainsLateSuccessButKeepsTimeout) {
    using namespace std::chrono_literals;
    SdkWrapper wrapper;
    ASSERT_EQ(ER_OK, wrapper.Init(client_config_, init_params_));
    auto ctrl = std::make_shared<FakeSdkControl>();
    ctrl->drain_grace_ms = 600;
    auto backend = std::make_shared<SynchronousWriteFake>(ctrl);
    wrapper.sdk_map_["a"] = backend;
    std::promise<void> release;
    backend->gate_ = release.get_future().share();
    const std::vector<DataStorageUri> uris{DataStorageUri("file://a/test?blkid=0&size=1024")};
    auto actual = std::make_shared<std::vector<DataStorageUri>>();
    const auto deadline = SteadyClockMs() + 1000;
    auto result = std::async(std::launch::async, [&] { return wrapper.Put(uris, BlockBuffers(1), actual, deadline); });
    EXPECT_TRUE(WaitForTrue([&] { return ctrl->put_call_count == 1; }));
    EXPECT_EQ(deadline - 600, ctrl->observed_put_deadline_ms.load());
    const auto cutoff = std::chrono::steady_clock::time_point(std::chrono::milliseconds(deadline - 600));
    EXPECT_EQ(std::future_status::timeout, result.wait_until(cutoff + 10ms));
    release.set_value();
    EXPECT_EQ(ER_SDK_TIMEOUT_BUFFER_SAFE, result.get());
    EXPECT_TRUE(actual->empty());
}

TEST_F(SdkWrapperTest, SynchronousPutSkipsQueuedGroupAndWaitsForRunningPeerOnFailure) {
    using namespace std::chrono_literals;
    SdkWrapper wrapper;
    client_config_->sdk_wrapper_config()->set_thread_num(2);
    ASSERT_EQ(ER_OK, wrapper.Init(client_config_, init_params_));
    auto a = std::make_shared<FakeSdkControl>();
    auto b = std::make_shared<FakeSdkControl>();
    auto c = std::make_shared<FakeSdkControl>();
    auto first = std::make_shared<SynchronousWriteFake>(a);
    auto second = std::make_shared<SynchronousWriteFake>(b);
    wrapper.sdk_map_["a"] = first;
    wrapper.sdk_map_["b"] = second;
    wrapper.sdk_map_["c"] = std::make_shared<SynchronousWriteFake>(c);
    std::promise<void> release_a, release_b;
    first->gate_ = release_a.get_future().share();
    second->gate_ = release_b.get_future().share();
    // A made its decision first, but B will report its failure first.
    const auto now = SteadyClockMs();
    first->result_ = {ER_SDKWRITE_ERROR, now - 1};
    second->result_ = {ER_SDK_TIMEOUT_BUFFER_SAFE, now};
    const std::vector<DataStorageUri> uris{DataStorageUri("file://a/test?blkid=0&size=1024"),
                                           DataStorageUri("file://b/test?blkid=1&size=1024"),
                                           DataStorageUri("file://c/test?blkid=2&size=1024")};
    auto actual = std::make_shared<std::vector<DataStorageUri>>();
    auto result = std::async(std::launch::async, [&] { return wrapper.Put(uris, BlockBuffers(3), actual); });
    EXPECT_TRUE(WaitForTrue([&] { return a->put_call_count == 1 && b->put_call_count == 1; }));
    release_b.set_value();
    // Only the worker that reported B's error can run this marker while A is blocked.
    auto marker = wrapper.wait_task_thread_pool_->async([] {});
    EXPECT_EQ(std::future_status::ready, marker.wait_for(1s));
    EXPECT_EQ(std::future_status::timeout, result.wait_for(0ms));
    release_a.set_value();
    EXPECT_EQ(ER_SDKWRITE_ERROR, result.get());
    EXPECT_EQ(0, c->put_call_count.load());
    EXPECT_TRUE(actual->empty());
}

TEST_F(SdkWrapperTest, SynchronousPutChecksWholeBatchBeforeIoAndRestoresOrder) {
    SdkWrapper wrapper;
    ASSERT_EQ(ER_OK, wrapper.Init(client_config_, init_params_));
    auto a = std::make_shared<FakeSdkControl>();
    auto b = std::make_shared<FakeSdkControl>();
    a->drain_grace_ms = 300;
    wrapper.sdk_map_["a"] = std::make_shared<SynchronousWriteFake>(a);
    wrapper.sdk_map_["b"] = std::make_shared<FakeSdk>(b);
    const std::vector<DataStorageUri> uris{DataStorageUri("file://a/test?blkid=0&size=1024"),
                                           DataStorageUri("file://b/test?blkid=1&size=1024"),
                                           DataStorageUri("file://a/test?blkid=2&size=1024")};
    auto actual = std::make_shared<std::vector<DataStorageUri>>();
    EXPECT_EQ(ER_SDK_ERROR_BUFFER_SAFE, wrapper.Put(uris, BlockBuffers(3), actual));
    wrapper.sdk_map_["b"] = std::make_shared<SynchronousWriteFake>(b);
    EXPECT_EQ(ER_SDK_TIMEOUT_BUFFER_SAFE, wrapper.Put(uris, BlockBuffers(3), actual, SteadyClockMs() + 300));
    EXPECT_EQ(0, a->put_call_count.load());
    EXPECT_EQ(0, b->put_call_count.load());
    EXPECT_EQ(ER_OK, wrapper.Put(uris, BlockBuffers(3), actual));
    EXPECT_EQ(a->observed_put_deadline_ms.load(), b->observed_put_deadline_ms.load());
    ASSERT_EQ(uris.size(), actual->size());
    for (size_t i = 0; i < uris.size(); ++i) EXPECT_EQ(uris[i].ToUriString(), actual->at(i).ToUriString());
}

TEST_F(SdkWrapperTest, SynchronousGetCancelsQueuedGroupsOnDeadlineOrPartialAdmission) {
    using namespace std::chrono_literals;
    // One group fits. A larger batch hits a full queue during submission,
    // after the initial capacity check has passed.
    for (const size_t count : {1u, 8u}) {
        SCOPED_TRACE(count);
        auto config = MakeClientConfigWithTimeouts(2000, 10000);
        config->sdk_wrapper_config()->set_thread_num(1);
        config->sdk_wrapper_config()->set_queue_size(1);
        SdkWrapper wrapper;
        ASSERT_EQ(ER_OK, wrapper.Init(config, init_params_));
        auto ctrl = std::make_shared<FakeSdkControl>();
        std::vector<DataStorageUri> uris;
        for (size_t i = 0; i < count; ++i) {
            const auto host = "queued" + std::to_string(i);
            wrapper.sdk_map_[host] = std::make_shared<SynchronousFakeSdk>(ctrl, 0);
            uris.emplace_back("file://" + host + "/test?blkid=0&size=1024");
        }
        std::weak_ptr<SdkInterface> queued_sdk = wrapper.sdk_map_.at("queued0");
        std::promise<void> started, release;
        auto blocker = wrapper.wait_task_thread_pool_->async([&] {
            started.set_value();
            release.get_future().wait_for(10s);
        });
        started.get_future().wait();
        auto result = std::async(std::launch::async, [&] {
            TransferTraceInfo trace;
            trace.read_execution_id = "queued";
            return wrapper.Get(uris, BlockBuffers(count), count == 1 ? SteadyClockMs() + 200 : 0, &trace);
        });
        const auto status = result.wait_for(2s);
        EXPECT_EQ(std::future_status::ready, status);
        if (status == std::future_status::ready) {
            EXPECT_TRUE(wrapper.wait_task_thread_pool_->isFull());
            EXPECT_TRUE(wrapper.read_recovery_.empty());
            wrapper.sdk_map_.erase("queued0");
            EXPECT_TRUE(queued_sdk.expired());
        }
        release.set_value();
        blocker.get();
        EXPECT_EQ(count == 1 ? ER_SDK_TIMEOUT_BUFFER_SAFE : ER_SDK_ERROR_BUFFER_SAFE, result.get());
        wrapper.wait_task_thread_pool_->waitFinish();
        EXPECT_EQ(0, ctrl->get_call_count.load());
    }
}

TEST_F(SdkWrapperTest, SynchronousGetSkipsQueuedGroupWhenRunningPeerFails) {
    using namespace std::chrono_literals;
    auto config = MakeClientConfigWithTimeouts(2000, 10000);
    config->sdk_wrapper_config()->set_thread_num(2);
    config->sdk_wrapper_config()->set_queue_size(3);
    SdkWrapper wrapper;
    ASSERT_EQ(ER_OK, wrapper.Init(config, init_params_));
    auto a = std::make_shared<FakeSdkControl>();
    auto b = std::make_shared<FakeSdkControl>();
    auto c = std::make_shared<FakeSdkControl>();
    std::promise<void> release_a, release_b;
    a->allow_get_return = release_a.get_future().share();
    b->allow_get_return = release_b.get_future().share();
    a->get_result = ER_SDK_TIMEOUT_BUFFER_SAFE;
    wrapper.sdk_map_["a"] = std::make_shared<SynchronousFakeSdk>(a, SteadyClockMs());
    wrapper.sdk_map_["b"] = std::make_shared<SynchronousFakeSdk>(b, 0);
    wrapper.sdk_map_["c"] = std::make_shared<SynchronousFakeSdk>(c, 0);

    // Queue all three groups before either worker can start. B comes first
    // so the caller cannot observe A's failure while B is still in flight.
    auto &pool = *wrapper.wait_task_thread_pool_;
    std::promise<void> start;
    std::atomic<int> blocked{0};
    auto hold = [&, gate = start.get_future().share()] {
        ++blocked;
        gate.wait_for(10s);
    };
    auto first = pool.async([&] { hold(); });
    auto second = pool.async([&] { hold(); });
    EXPECT_TRUE(WaitForTrue([&] { return blocked == 2; }));
    const std::vector<DataStorageUri> uris{DataStorageUri("file://b/test?blkid=0&size=1024"),
                                           DataStorageUri("file://a/test?blkid=1&size=1024"),
                                           DataStorageUri("file://c/test?blkid=2&size=1024")};
    auto result = std::async(std::launch::async, [&] { return wrapper.Get(uris, BlockBuffers(3)); });
    EXPECT_TRUE(WaitForTrue([&] { return pool.isFull(); }));
    start.set_value();
    first.get();
    second.get();
    EXPECT_TRUE(WaitForTrue([&] { return a->get_call_count == 1 && b->get_call_count == 1; }));
    release_a.set_value();
    auto after_c = pool.async([] {});
    EXPECT_EQ(after_c.wait_for(2s), std::future_status::ready);
    EXPECT_EQ(result.wait_for(0s), std::future_status::timeout);
    release_b.set_value();
    EXPECT_EQ(result.get(), ER_SDK_TIMEOUT_BUFFER_SAFE);
    pool.waitFinish();
    EXPECT_EQ(c->get_call_count.load(), 0);
}

TEST_F(SdkWrapperTest, SynchronousGetDrainsRunningGroupAndKeepsItsDecisionAndRecovery) {
    client_config_->sdk_wrapper_config()->set_thread_num(1);
    SdkWrapper wrapper;
    ASSERT_EQ(ER_OK, wrapper.Init(client_config_, init_params_));
    auto running = std::make_shared<FakeSdkControl>();
    auto queued = std::make_shared<FakeSdkControl>();
    std::promise<void> release;
    running->allow_get_return = release.get_future().share();
    running->get_result = ER_SDKREAD_ERROR;
    running->drain_grace_ms = 500;
    bool confirmed = false;
    const auto now = SteadyClockMs();
    const auto deadline = now + 1000;
    wrapper.sdk_map_["running"] =
        std::make_shared<SynchronousFakeSdk>(running, now, [&](int64_t) { return confirmed; });
    wrapper.sdk_map_["queued"] = std::make_shared<SynchronousFakeSdk>(queued, 0);
    const std::vector<DataStorageUri> uris{DataStorageUri("file://running/test?blkid=0&size=1024"),
                                           DataStorageUri("file://queued/test?blkid=1&size=1024")};
    TransferTraceInfo trace;
    trace.read_execution_id = "running";
    auto result = std::async(std::launch::async, [&] { return wrapper.Get(uris, BlockBuffers(2), deadline, &trace); });
    EXPECT_TRUE(WaitForTrue([&] { return running->get_call_count == 1; }));
    const auto io_deadline = deadline - running->drain_grace_ms;
    EXPECT_EQ(io_deadline, running->observed_get_deadline_ms.load());
    const auto during_drain = std::chrono::steady_clock::time_point(std::chrono::milliseconds(io_deadline + 50));
    EXPECT_EQ(std::future_status::timeout, result.wait_until(during_drain));
    release.set_value();
    // The running group's earlier failure outranks the queued group's timeout.
    EXPECT_EQ(ER_SDKREAD_ERROR, result.get());
    wrapper.wait_task_thread_pool_->waitFinish();
    EXPECT_EQ(0, queued->get_call_count.load());
    EXPECT_FALSE(wrapper.QueryReadBufferSafety(trace.read_execution_id, SteadyClockMs() + 1000));
    confirmed = true;
    EXPECT_TRUE(wrapper.QueryReadBufferSafety(trace.read_execution_id, SteadyClockMs() + 1000));
}

TEST_F(SdkWrapperTest, LoadKvCachesBoundsDrainAndRecoversLateGroups) {
    using namespace std::chrono_literals;
    TransferClientImpl client;
    client.sdk_wrapper_ = std::make_unique<SdkWrapper>();
    auto &wrapper = *client.sdk_wrapper_;
    auto config = MakeClientConfigWithTimeouts(2000, 1000);
    ASSERT_EQ(ER_OK, wrapper.Init(config, init_params_));
    auto a = std::make_shared<FakeSdkControl>();
    auto b = std::make_shared<FakeSdkControl>();
    a->drain_grace_ms = 500;
    b->get_result = ER_SDK_TIMEOUT;
    std::promise<void> release_a, release_b;
    a->allow_get_return = release_a.get_future().share();
    b->allow_get_return = release_b.get_future().share();
    bool stopped = false;
    wrapper.sdk_map_["a"] = std::make_shared<SynchronousFakeSdk>(a, 0);
    wrapper.sdk_map_["b"] = std::make_shared<SynchronousFakeSdk>(b, 0, [&](int64_t) { return stopped; });
    const UriStrVec uris{"file://a/test?blkid=0&size=1024", "file://b/test?blkid=1&size=1024"};
    auto trace = std::make_shared<TransferTraceInfo>();
    trace->read_execution_id = "late-host-groups";
    const auto start = SteadyClockMs();
    auto result = std::async(std::launch::async, [&] { return client.LoadKvCaches(uris, BlockBuffers(2), trace); });
    EXPECT_TRUE(WaitForTrue([&] { return a->get_call_count == 1 && b->get_call_count == 1; }));
    const auto io_deadline = a->observed_get_deadline_ms.load();
    EXPECT_EQ(io_deadline, b->observed_get_deadline_ms.load());
    EXPECT_GE(io_deadline, start + 500);
    const auto limit = std::chrono::steady_clock::time_point(std::chrono::milliseconds(io_deadline + 500));
    EXPECT_EQ(std::future_status::timeout, result.wait_until(limit - 100ms));
    // Neither worker can finish until released below. Both share one return deadline.
    EXPECT_EQ(std::future_status::ready, result.wait_until(limit + 300ms));
    auto safe = [&] { return client.QueryReadBufferSafety(trace->read_execution_id, SteadyClockMs() + 100); };
    EXPECT_FALSE(safe());
    release_a.set_value();
    EXPECT_FALSE(safe());
    release_b.set_value();
    EXPECT_EQ(ER_SDK_TIMEOUT, result.get());
    wrapper.wait_task_thread_pool_->waitFinish();
    EXPECT_FALSE(safe());
    stopped = true;
    EXPECT_TRUE(safe());
    EXPECT_FALSE(safe());
}

TEST_F(SdkWrapperTest, SynchronousGetLateWorkerOutlivesDiscardOrMissingTrace) {
    using namespace std::chrono_literals;
    SdkWrapper wrapper;
    ASSERT_EQ(ER_OK, wrapper.Init(client_config_, init_params_));
    const std::vector<DataStorageUri> uris{DataStorageUri("file://slow/test?blkid=0&size=1024")};
    for (bool track : {false, true}) {
        auto slow = std::make_shared<FakeSdkControl>();
        std::promise<void> release;
        slow->allow_get_return = release.get_future().share();
        wrapper.sdk_map_["slow"] = std::make_shared<SynchronousFakeSdk>(slow, 0);
        TransferTraceInfo trace;
        trace.read_execution_id = "discard-running";
        const auto deadline = SteadyClockMs() + 400;
        auto result = std::async(std::launch::async, [&] {
            return wrapper.Get(uris, BlockBuffers(1), deadline, track ? &trace : nullptr);
        });
        EXPECT_TRUE(WaitForTrue([&] { return slow->get_call_count == 1; }));
        const auto limit = std::chrono::steady_clock::time_point(std::chrono::milliseconds(deadline));
        if (result.wait_until(limit + 300ms) == std::future_status::ready) {
            EXPECT_EQ(wrapper.read_recovery_.size(), track ? 1u : 0u);
            if (track) wrapper.DiscardReadRecovery(trace.read_execution_id);
        } else {
            ADD_FAILURE() << "GET blocked on a running group past the caller deadline";
        }
        release.set_value();
        EXPECT_EQ(ER_SDK_TIMEOUT, result.get());
        wrapper.wait_task_thread_pool_->waitFinish();
        EXPECT_TRUE(wrapper.read_recovery_.empty());
    }
}

TEST_F(SdkWrapperTest, SynchronousGetWaitsForBothProvidersAndPreservesUnsafeResult) {
    auto current = std::make_shared<FakeSdkControl>();
    auto legacy = std::make_shared<FakeSdkControl>();
    auto config = MakeClientConfigWithTimeouts(2000, 10000);
    SdkWrapper wrapper;
    ClientErrorCode init_ec = ER_OK;
    auto factory = InitWrapperWithFake(wrapper, current, config, init_params_, init_ec);
    ASSERT_EQ(ER_OK, init_ec);

    const auto now = SteadyClockMs();
    current->get_result = ER_SDK_ERROR_BUFFER_SAFE;
    legacy->get_result = ER_SDK_TIMEOUT;
    wrapper.sdk_map_["current"] = std::make_shared<SynchronousFakeSdk>(current, now);
    wrapper.sdk_map_["legacy"] = std::make_shared<SynchronousFakeSdk>(legacy, now + 1);
    const std::vector<DataStorageUri> uris{DataStorageUri("file://current/test?blkid=0&size=1024"),
                                           DataStorageUri("file://legacy/test?blkid=1&size=1024")};
    const BlockBuffers buffers{BlockBuffer(), BlockBuffer()};
    EXPECT_EQ(wrapper.Get(uris, buffers, 0, nullptr, now - 1), ER_SDK_TIMEOUT_BUFFER_SAFE);
    EXPECT_EQ(current->get_call_count.load(), 0);
    EXPECT_EQ(legacy->get_call_count.load(), 0);
    std::promise<void> release;
    current->allow_get_return = legacy->allow_get_return = release.get_future().share();
    auto result = std::async(std::launch::async, [&] { return wrapper.Get(uris, buffers); });
    EXPECT_TRUE(WaitForTrue([&] { return current->get_call_count == 1 && legacy->get_call_count == 1; }));
    EXPECT_EQ(result.wait_for(std::chrono::milliseconds(0)), std::future_status::timeout);
    release.set_value();
    EXPECT_EQ(result.get(), ER_SDKREAD_ERROR);

    current->get_result = ER_OK;
    EXPECT_EQ(wrapper.Get(uris, buffers), ER_SDK_TIMEOUT);
    EXPECT_TRUE(wrapper.read_recovery_.empty());

    TransferTraceInfo trace;
    trace.read_execution_id = "legacy";
    EXPECT_EQ(wrapper.Get(uris, buffers, 0, &trace), ER_SDK_TIMEOUT);
    EXPECT_TRUE(wrapper.read_recovery_.empty());
    EXPECT_FALSE(wrapper.QueryReadBufferSafety(trace.read_execution_id, SteadyClockMs() + 1000));

    legacy->get_result = ER_SDK_TIMEOUT_BUFFER_SAFE;
    trace.read_execution_id = "safe";
    EXPECT_EQ(wrapper.Get(uris, buffers, 0, &trace), ER_SDK_TIMEOUT_BUFFER_SAFE);
    EXPECT_TRUE(wrapper.read_recovery_.empty());
}

TEST_F(SdkWrapperTest, SynchronousGetRecoversOnlyAfterEveryUnsafeGroupConfirmsStop) {
    auto a = std::make_shared<FakeSdkControl>();
    auto b = std::make_shared<FakeSdkControl>();
    auto config = MakeClientConfigWithTimeouts(2000, 10000);
    SdkWrapper wrapper;
    ClientErrorCode init_ec = ER_OK;
    auto factory = InitWrapperWithFake(wrapper, a, config, init_params_, init_ec);
    ASSERT_EQ(ER_OK, init_ec);

    const auto now = SteadyClockMs();
    const auto deadline = now + 10000;
    int queries_a = 0;
    bool stopped_b = false;
    a->get_result = ER_SDK_TIMEOUT;
    b->get_result = ER_SDKREAD_ERROR;
    wrapper.sdk_map_["a"] = std::make_shared<SynchronousFakeSdk>(a, now + 1, [&](int64_t) {
        ++queries_a;
        return true;
    });
    wrapper.sdk_map_["b"] = std::make_shared<SynchronousFakeSdk>(b, now, [&](int64_t query_deadline) {
        EXPECT_EQ(query_deadline, deadline);
        return stopped_b;
    });
    const std::vector<DataStorageUri> uris{DataStorageUri("file://a/test?blkid=0&size=1024"),
                                           DataStorageUri("file://b/test?blkid=1&size=1024")};
    const BlockBuffers buffers{BlockBuffer(), BlockBuffer()};
    TransferTraceInfo trace;
    // These cases exercise aggregation of two in-flight reads. Do not let
    // a fast failure cancel the other group before it has started.
    auto get_both = [&] {
        const int count = a->get_call_count.load() + 1;
        std::promise<void> release;
        a->allow_get_return = b->allow_get_return = release.get_future().share();
        auto result = std::async(std::launch::async, [&] { return wrapper.Get(uris, buffers, 0, &trace); });
        EXPECT_TRUE(WaitForTrue([&] { return a->get_call_count == count && b->get_call_count == count; }));
        release.set_value();
        return result.get();
    };
    trace.read_execution_id = "late-stop";
    EXPECT_EQ(get_both(), ER_SDKREAD_ERROR);
    EXPECT_FALSE(wrapper.QueryReadBufferSafety(trace.read_execution_id, deadline));
    stopped_b = true;
    EXPECT_TRUE(wrapper.QueryReadBufferSafety(trace.read_execution_id, deadline));
    EXPECT_EQ(queries_a, 1);
    EXPECT_FALSE(wrapper.QueryReadBufferSafety(trace.read_execution_id, deadline));
    EXPECT_TRUE(wrapper.read_recovery_.empty());
    EXPECT_EQ(a->get_call_count.load(), 1);
    EXPECT_EQ(b->get_call_count.load(), 1);

    trace.read_execution_id = "discarded";
    EXPECT_EQ(get_both(), ER_SDKREAD_ERROR);
    ASSERT_EQ(wrapper.read_recovery_.count(trace.read_execution_id), 1u);
    wrapper.DiscardReadRecovery(trace.read_execution_id);
    EXPECT_FALSE(wrapper.QueryReadBufferSafety(trace.read_execution_id, deadline));
    EXPECT_EQ(queries_a, 1);

    // Only the timed-out group needs to confirm. The safe peer's callback
    // would still report false, so retaining it would block recovery.
    stopped_b = false;
    b->get_result = ER_SDK_ERROR_BUFFER_SAFE;
    wrapper.sdk_map_["b"] = std::make_shared<SynchronousFakeSdk>(b, now + 2, [&](int64_t) { return stopped_b; });
    trace.read_execution_id = "timeout";
    EXPECT_EQ(get_both(), ER_SDK_TIMEOUT);
    EXPECT_TRUE(wrapper.QueryReadBufferSafety(trace.read_execution_id, deadline));
    EXPECT_EQ(queries_a, 2);

    // A proof for one group cannot cover another group's missing query.
    stopped_b = true;
    b->get_result = ER_SDKREAD_ERROR;
    wrapper.sdk_map_["a"] = std::make_shared<SynchronousFakeSdk>(a, now + 1);
    trace.read_execution_id = "missing-proof";
    EXPECT_EQ(get_both(), ER_SDK_TIMEOUT);
    EXPECT_TRUE(wrapper.read_recovery_.empty());
    EXPECT_FALSE(wrapper.QueryReadBufferSafety(trace.read_execution_id, deadline));
}

TEST_F(SdkWrapperTest, DiscardedReadCannotPublishRecoveryAfterGetReturns) {
    auto ctrl = std::make_shared<FakeSdkControl>();
    std::promise<void> allow_get_return;
    ctrl->allow_get_return = allow_get_return.get_future().share();
    ctrl->get_result.store(ER_SDKREAD_ERROR);
    auto client_config = MakeClientConfigWithTimeouts(2000, 10000);
    SdkWrapper wrapper;
    ClientErrorCode init_ec = ER_OK;
    auto factory = InitWrapperWithFake(wrapper, ctrl, client_config, init_params_, init_ec);
    ASSERT_EQ(ER_OK, init_ec);

    const std::vector<DataStorageUri> uris{DataStorageUri("file://nfs_test/test?blkid=0&size=1024")};
    const BlockBuffers buffers{BlockBuffer()};
    auto cancelled = std::make_shared<std::atomic<bool>>(false);
    TransferTraceInfo trace;
    trace.read_execution_id = "read";
    trace.read_recovery_cancelled = cancelled;
    auto result = std::async(std::launch::async, [&] { return wrapper.Get(uris, buffers, 0, &trace); });
    EXPECT_TRUE(WaitForTrue([&] { return ctrl->get_call_count.load() == 1; }));

    cancelled->store(true);
    wrapper.DiscardReadRecovery(trace.read_execution_id);
    allow_get_return.set_value();

    EXPECT_EQ(result.get(), ER_SDKREAD_ERROR);
    EXPECT_TRUE(wrapper.read_recovery_.empty());
}

TEST_F(SdkWrapperTest, TransferFailuresAreSafeBeforeDispatchAndAfterCompletedPut) {
    client_config_->sdk_wrapper_config()->set_thread_num(1);
    client_config_->sdk_wrapper_config()->set_queue_size(1);
    auto ctrl = std::make_shared<FakeSdkControl>();
    SdkWrapper wrapper;
    ClientErrorCode init_ec = ER_OK;
    auto factory = InitWrapperWithFake(wrapper, ctrl, client_config_, init_params_, init_ec);
    ASSERT_EQ(ER_OK, init_ec);

    std::promise<void> started, release;
    auto blocker = wrapper.wait_task_thread_pool_->async([&] {
        started.set_value();
        release.get_future().wait_for(std::chrono::seconds(5));
    });
    started.get_future().wait();
    auto queued = wrapper.wait_task_thread_pool_->async([] {});
    EXPECT_TRUE(wrapper.wait_task_thread_pool_->isFull());

    const std::vector<DataStorageUri> uris{DataStorageUri("file://nfs_test/test?blkid=0&size=1024")};
    const BlockBuffers buffers{BlockBuffer()};
    auto actual = std::make_shared<std::vector<DataStorageUri>>();
    EXPECT_EQ(ER_SDK_ERROR_BUFFER_SAFE, wrapper.Get(uris, buffers));
    EXPECT_EQ(ER_SDK_ERROR_BUFFER_SAFE, wrapper.Put(uris, buffers, actual));
    release.set_value();
    blocker.get();
    queued.get();
    EXPECT_EQ(0, ctrl->get_call_count.load());
    EXPECT_EQ(0, ctrl->put_call_count.load());

    // After admission, the backend completes but returns no actual URI.
    EXPECT_EQ(ER_SDK_ERROR_BUFFER_SAFE, wrapper.Put(uris, buffers, actual));
    EXPECT_EQ(1, ctrl->put_call_count.load());
}

// 验证准入修复：排队超过静态预算的任务不得再发起 I/O。
// 方法：get_timeout_ms 调小到 50ms + 占满线程池（8 线程各睡 500ms）→
// 分组任务必然在队列里等过 wrapper deadline → 启动时被准入检查拦下。
TEST_F(SdkWrapperTest, TestAdmissionRejectOnExpiredDeadline) {
    auto ctrl = std::make_shared<FakeSdkControl>();
    auto client_config = MakeClientConfigWithTimeouts(/*put_timeout_ms=*/2000, /*get_timeout_ms=*/50);
    SdkWrapper sdk_wrapper;
    ClientErrorCode init_ec = ER_OK;
    auto fake_factory = InitWrapperWithFake(sdk_wrapper, ctrl, client_config, init_params_, init_ec);
    ASSERT_EQ(ER_OK, init_ec);

    // 占满线程池的全部 8 个线程，每个睡眠 500ms。
    std::vector<std::future<ClientErrorCode>> blockers;
    for (size_t i = 0; i < 8; ++i) {
        blockers.push_back(sdk_wrapper.wait_task_thread_pool_->async([]() -> ClientErrorCode {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            return ER_OK;
        }));
    }

    std::vector<DataStorageUri> remote_uris = {
        DataStorageUri("file://nfs_test/" + root_path_ + "/nfs/0/0/1?blkid=0&size=1024")};
    BlockBuffers local_buffers = {BlockBuffer()};

    auto start = std::chrono::steady_clock::now();
    ClientErrorCode ec = sdk_wrapper.Get(remote_uris, local_buffers);
    int64_t elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();

    // 核心断言：fake SDK 的 Get 从未被调用（I/O 未发起），返回超时，且不等待在飞任务。
    ASSERT_EQ(ER_SDK_TIMEOUT, ec);
    ASSERT_EQ(0, ctrl->get_call_count.load());
    ASSERT_LT(elapsed_ms, 400); // 占位任务要 500ms 才结束；若等待它们则此处必超

    // 回收占位任务，避免线程池析构时等待未完成任务。
    for (auto &f : blockers) {
        f.get();
    }
}

// 验证超时有界返回：fake SDK 睡 1500ms、get_timeout_ms=200 → wrapper 必须在远小于
// fake 睡眠时长内返回（证明没有 drain / 等待 in-flight I/O 的阻塞）。
TEST_F(SdkWrapperTest, TestNoUnboundedWaitOnTimeout) {
    auto ctrl = std::make_shared<FakeSdkControl>();
    ctrl->get_delay_ms.store(1500);
    auto client_config = MakeClientConfigWithTimeouts(/*put_timeout_ms=*/2000, /*get_timeout_ms=*/200);
    SdkWrapper sdk_wrapper;
    ClientErrorCode init_ec = ER_OK;
    auto fake_factory = InitWrapperWithFake(sdk_wrapper, ctrl, client_config, init_params_, init_ec);
    ASSERT_EQ(ER_OK, init_ec);

    std::vector<DataStorageUri> remote_uris = {
        DataStorageUri("file://nfs_test/" + root_path_ + "/nfs/0/0/1?blkid=0&size=1024")};
    BlockBuffers local_buffers = {BlockBuffer()};

    auto start = std::chrono::steady_clock::now();
    ClientErrorCode ec = sdk_wrapper.Get(remote_uris, local_buffers);
    int64_t elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();

    ASSERT_EQ(ER_SDK_TIMEOUT, ec);
    ASSERT_LT(elapsed_ms, 1000); // 若有人改回"等 in-flight 完成"，此断言会立刻变红

    // 等 fake 的睡眠结束，避免线程池/进程退出时任务仍在跑。
    std::this_thread::sleep_for(std::chrono::milliseconds(1600));
}

TEST_F(SdkWrapperTest, CompletionWaitKeepsLateSuccessReusable) {
    SdkWrapper wrapper;
    ASSERT_EQ(ER_OK, wrapper.Init(client_config_, init_params_, nullptr, /*wait_for_completion=*/true));
    std::promise<void> started;
    auto started_future = started.get_future();
    std::promise<void> release;
    auto released = release.get_future().share();
    auto operation = std::async(std::launch::async, [&]() {
        return wrapper.RunWithTimeoutParallel(SdkWrapper::OpType::GET,
                                              {[&]() {
                                                  started.set_value();
                                                  released.wait();
                                                  return ER_OK;
                                              }},
                                              100);
    });
    const bool began = started_future.wait_for(std::chrono::seconds(2)) == std::future_status::ready;
    EXPECT_TRUE(began);
    if (began) {
        EXPECT_EQ(std::future_status::timeout, operation.wait_for(std::chrono::milliseconds(150)));
    }
    release.set_value();
    EXPECT_EQ(ER_OK, operation.get());
    EXPECT_EQ(ER_OK, wrapper.RunWithTimeoutParallel(SdkWrapper::OpType::GET, {[]() { return ER_OK; }}, 100));
}

TEST_F(SdkWrapperTest, RollbackRequiresEveryWriteGroupToHaveStopped) {
    SdkWrapper wrapper;
    ASSERT_EQ(ER_OK, wrapper.Init(client_config_, init_params_, nullptr, /*wait_for_completion=*/true));
    const auto run = [&](ClientErrorCode first, ClientErrorCode second) {
        // The first group completes before the error is collected. Its
        // failure must not prevent us from observing an in-flight peer.
        std::promise<void> started;
        auto peer = started.get_future();
        return wrapper.RunWithTimeoutParallel(SdkWrapper::OpType::PUT,
                                              {[&] {
                                                   EXPECT_EQ(std::future_status::ready, peer.wait_for(std::chrono::seconds(2)));
                                                   return first;
                                               },
                                               [&] {
                                                   started.set_value();
                                                   return second;
                                               }},
                                              3000, 0, nullptr, true);
    };
    EXPECT_EQ(ER_SDK_WRITE_DRAINED, run(ER_OK, ER_SDK_WRITE_DRAINED));
    EXPECT_EQ(ER_SDK_WRITE_TIMEOUT_DRAINED, run(ER_SDK_WRITE_DRAINED, ER_SDK_WRITE_TIMEOUT_DRAINED));
    EXPECT_EQ(ER_SDK_ERROR_BUFFER_SAFE, run(ER_SDK_WRITE_DRAINED, ER_SDK_ERROR_BUFFER_SAFE));
    EXPECT_EQ(ER_SDK_TIMEOUT_BUFFER_SAFE, run(ER_SDK_TIMEOUT_BUFFER_SAFE, ER_SDK_WRITE_DRAINED));
    EXPECT_EQ(ER_SDKWRITE_ERROR, run(ER_SDK_WRITE_DRAINED, ER_SDKWRITE_ERROR));
}

TEST_F(SdkWrapperTest, CompletionWaitDrainsPeersAndPreservesUnknownErrors) {
    SdkWrapper wrapper;
    ASSERT_EQ(ER_OK, wrapper.Init(client_config_, init_params_, nullptr, /*wait_for_completion=*/true));
    std::promise<void> peer_started;
    auto peer_ready = peer_started.get_future().share();
    std::promise<void> release;
    auto released = release.get_future().share();
    auto operation = std::async(std::launch::async, [&]() {
        return wrapper.RunWithTimeoutParallel(SdkWrapper::OpType::PUT,
                                              {[&]() {
                                                   peer_ready.wait_for(std::chrono::seconds(2));
                                                   return ER_SDK_ERROR_BUFFER_SAFE;
                                               },
                                               [&]() {
                                                   peer_started.set_value();
                                                   released.wait();
                                                   return ER_OK;
                                               }},
                                              100);
    });
    const bool began = peer_ready.wait_for(std::chrono::seconds(2)) == std::future_status::ready;
    EXPECT_TRUE(began);
    if (began) {
        EXPECT_EQ(std::future_status::timeout, operation.wait_for(std::chrono::milliseconds(150)));
    }
    release.set_value();
    EXPECT_EQ(ER_SDK_ERROR_BUFFER_SAFE, operation.get());
    EXPECT_EQ(ER_SDK_TIMEOUT,
              wrapper.RunWithTimeoutParallel(SdkWrapper::OpType::PUT, {[]() { return ER_SDK_TIMEOUT; }}, 100));
}

TEST_F(SdkWrapperTest, RangeTimeoutFencesNewSubmissionsAndDestructionJoinsLateAccess) {
    using namespace std::chrono_literals;
    auto wrapper = std::make_unique<SdkWrapper>();
    ASSERT_EQ(ER_OK, wrapper->Init(client_config_, init_params_));
    std::promise<void> started, release;
    auto resume = release.get_future().share();
    std::atomic<int> accesses{0};
    auto timed = std::async(std::launch::async, [&] {
        return wrapper->RunWithTimeoutParallel(SdkWrapper::OpType::GET,
            {[&] {
                started.set_value();
                resume.wait();
                ++accesses;
                return ER_OK;
            }}, 1000, 0, nullptr, true);
    });
    EXPECT_EQ(started.get_future().wait_for(3s), std::future_status::ready);
    if (timed.wait_for(14s) != std::future_status::ready) {
        release.set_value();
        FAIL() << "timeout did not retire wrapper";
    }
    EXPECT_EQ(ER_SDK_TIMEOUT, timed.get());
    EXPECT_TRUE(wrapper->CompletionUnconfirmed());
    EXPECT_EQ(ER_SDK_ERROR_BUFFER_SAFE, wrapper->RunWithTimeoutParallel(
        SdkWrapper::OpType::PUT, {[&] { ++accesses; return ER_OK; }}, 1000));
    auto drained = std::async(std::launch::async, [&] { wrapper.reset(); });
    EXPECT_EQ(std::future_status::timeout, drained.wait_for(100ms));
    EXPECT_EQ(0, accesses.load());
    release.set_value();
    drained.get();
    EXPECT_EQ(1, accesses.load());
}

TEST_F(SdkWrapperTest, CompletionWaitBoundsExceptionDrainWithHungPeer) {
    using namespace std::chrono_literals;
    SdkWrapper wrapper;
    ASSERT_EQ(ER_OK, wrapper.Init(client_config_, init_params_, nullptr, /*wait_for_completion=*/true));
    std::promise<void> peer_started, release;
    auto peer_ready = peer_started.get_future().share();
    auto released = release.get_future().share();
    auto operation = std::async(std::launch::async, [&]() {
        return wrapper.RunWithTimeoutParallel(SdkWrapper::OpType::PUT,
                                              {[peer_ready]() -> ClientErrorCode {
                                                   peer_ready.wait();
                                                   throw std::runtime_error("injected transfer exception");
                                               },
                                               [&]() {
                                                   peer_started.set_value();
                                                   released.wait();
                                                   return ER_OK;
                                               }},
                                              1'000);
    });
    EXPECT_EQ(std::future_status::ready, operation.wait_for(14s));
    EXPECT_TRUE(wrapper.CompletionUnconfirmed());
    release.set_value();
    EXPECT_THROW((void)operation.get(), std::runtime_error);
    EXPECT_EQ(ER_SDK_ERROR_BUFFER_SAFE,
              wrapper.RunWithTimeoutParallel(SdkWrapper::OpType::GET, {[]() { return ER_OK; }}, 1000));
    // After the deadline the peer can still reference the test's release gate.
    wrapper.wait_task_thread_pool_->waitFinish();
}

TEST_F(SdkWrapperTest, SaturatedKvMetaQueueCannotBlockSubmissionPastCompletionDeadline) {
    using namespace std::chrono_literals;
    client_config_->sdk_wrapper_config()->set_thread_num(1);
    client_config_->sdk_wrapper_config()->set_queue_size(1);
    SdkWrapper wrapper;
    ASSERT_EQ(ER_OK, wrapper.Init(client_config_, init_params_, nullptr, /*wait_for_completion=*/true));
    std::promise<void> worker_started, release;
    auto started = worker_started.get_future();
    auto released = release.get_future().share();
    std::atomic<int> io_calls{0};
    auto worker = wrapper.wait_task_thread_pool_->async([&] {
        worker_started.set_value();
        released.wait();
    });
    EXPECT_EQ(std::future_status::ready, started.wait_for(2s));
    auto operation = std::async(std::launch::async, [&]() {
        std::vector<std::function<ClientErrorCode()>> tasks(8, [&]() {
            ++io_calls;
            return ER_OK;
        });
        return wrapper.RunWithTimeoutParallel(SdkWrapper::OpType::PUT, std::move(tasks), 1'000);
    });
    EXPECT_EQ(std::future_status::ready, operation.wait_for(14s));
    EXPECT_TRUE(wrapper.CompletionUnconfirmed());
    release.set_value();
    worker.get();
    EXPECT_EQ(ER_SDK_TIMEOUT, operation.get());
    wrapper.wait_task_thread_pool_->waitFinish();
    EXPECT_EQ(0, io_calls.load());
}

// 验证静态预算注入：wrapper 在 Init 阶段把自身 timeout_config 注入
// SdkBackendConfig，后端（fake 观测面）读到的是同一份预算 —— 这是后端
// "从自身任务起点起算 deadline 并自律"的数据来源。
TEST_F(SdkWrapperTest, TestStaticBudgetInjection) {
    auto ctrl = std::make_shared<FakeSdkControl>();
    SdkWrapper sdk_wrapper;
    ClientErrorCode init_ec = ER_OK;
    auto fake_factory = InitWrapperWithFake(sdk_wrapper, ctrl, client_config_, init_params_, init_ec);
    ASSERT_EQ(ER_OK, init_ec);

    // fixture 的 client_config_：put_timeout_ms=2000, get_timeout_ms=2000。
    ASSERT_EQ(2000, ctrl->observed_get_budget_ms.load());
    ASSERT_EQ(2000, ctrl->observed_put_budget_ms.load());
}

TEST_F(SdkWrapperTest, ReadAndWriteGroupsInheritTheSameParentDeadline) {
    auto first = std::make_shared<FakeSdkControl>();
    auto second = std::make_shared<FakeSdkControl>();
    first->return_put_uris.store(true);
    second->return_put_uris.store(true);
    auto config = MakeClientConfigWithTimeouts(20000, 20000);
    SdkWrapper wrapper;
    ClientErrorCode init_ec = ER_OK;
    auto factory = InitWrapperWithFake(wrapper, first, config, init_params_, init_ec);
    ASSERT_EQ(ER_OK, init_ec);
    wrapper.sdk_map_.emplace("nfs_peer", std::make_shared<FakeSdk>(second));
    const std::vector<DataStorageUri> uris{
        DataStorageUri("file://nfs_test/nfs/0/0/1?blkid=0&size=1024"),
        DataStorageUri("file://nfs_peer/nfs/0/0/2?blkid=1&size=1024"),
        DataStorageUri("file://nfs_test/nfs/0/0/3?blkid=2&size=1024")};
    const BlockBuffers buffers{BlockBuffer(), BlockBuffer(), BlockBuffer()};
    auto actual = std::make_shared<std::vector<DataStorageUri>>();
    const auto deadline = SteadyClockMs() + 10000;

    ASSERT_EQ(ER_OK, wrapper.Get(uris, buffers, deadline));
    ASSERT_EQ(ER_OK, wrapper.Put(uris, buffers, actual, deadline));
    EXPECT_EQ(deadline, first->observed_get_deadline_ms.load());
    EXPECT_EQ(deadline, second->observed_get_deadline_ms.load());
    EXPECT_EQ(deadline, first->observed_put_deadline_ms.load());
    EXPECT_EQ(deadline, second->observed_put_deadline_ms.load());
    ASSERT_EQ(uris.size(), actual->size());
    for (size_t i = 0; i < uris.size(); ++i) {
        EXPECT_EQ(uris[i].ToUriString(), (*actual)[i].ToUriString());
    }
}

TEST_F(SdkWrapperTest, ParentDeadlineDoesNotExtendConfiguredStageCaps) {
    auto ctrl = std::make_shared<FakeSdkControl>();
    ctrl->return_put_uris.store(true);
    SdkWrapper wrapper;
    ClientErrorCode init_ec = ER_OK;
    auto factory = InitWrapperWithFake(wrapper, ctrl, client_config_, init_params_, init_ec);
    ASSERT_EQ(ER_OK, init_ec);
    const std::vector<DataStorageUri> uris{DataStorageUri("file://nfs_test/nfs/0/0/1?blkid=0&size=1024")};
    const BlockBuffers buffers{BlockBuffer()};
    auto actual = std::make_shared<std::vector<DataStorageUri>>();
    const auto parent = SteadyClockMs() + 60000;
    auto began = SteadyClockMs();
    // An expired Host-only budget must not shorten ordinary GETs.
    ASSERT_EQ(ER_OK, wrapper.Get(uris, buffers, 0, nullptr, began - 1));
    EXPECT_EQ(ctrl->observed_get_deadline_ms.load(), 0);
    ASSERT_EQ(ER_OK, wrapper.Get(uris, buffers, parent, nullptr, began - 1));
    EXPECT_GE(ctrl->observed_get_deadline_ms.load(), began + 2000);
    EXPECT_LE(ctrl->observed_get_deadline_ms.load(), SteadyClockMs() + 2000);
    EXPECT_LT(ctrl->observed_get_deadline_ms.load(), parent);
    began = SteadyClockMs();
    ASSERT_EQ(ER_OK, wrapper.Put(uris, buffers, actual, parent));
    EXPECT_GE(ctrl->observed_put_deadline_ms.load(), began + 2000);
    EXPECT_LE(ctrl->observed_put_deadline_ms.load(), SteadyClockMs() + 2000);
    EXPECT_LT(ctrl->observed_put_deadline_ms.load(), parent);
}

// 用于直接调用受保护方法 SplitByPath 的最小实现。
class TestSplitSdk : public SdkInterface {
public:
    ClientErrorCode Init(const std::shared_ptr<SdkBackendConfig> &, const std::shared_ptr<StorageConfig> &) override {
        return ER_OK;
    }
    SdkType Type() override { return SdkType::LOCAL_FILE; }
    ClientErrorCode Get(const std::vector<DataStorageUri> &, const BlockBuffers &) override { return ER_OK; }
    ClientErrorCode Put(const std::vector<DataStorageUri> &,
                        const BlockBuffers &,
                        std::shared_ptr<std::vector<DataStorageUri>>) override {
        return ER_OK;
    }

protected:
    ClientErrorCode Alloc(const std::vector<DataStorageUri> &, std::vector<DataStorageUri> &) override { return ER_OK; }
};

// 验证保序：交错多 path 输入时，每组 indices 记录原始下标。
TEST_F(SdkWrapperTest, TestSplitByPathRecordsIndices) {
    TestSplitSdk sdk;
    std::vector<DataStorageUri> remote_uris = {
        DataStorageUri("file://nfs_test/shared?blkid=0&size=1024"),
        DataStorageUri("file://nfs_test/other?blkid=0&size=1024"),
        DataStorageUri("file://nfs_test/shared?blkid=1&size=1024"),
        DataStorageUri("file://nfs_test/other?blkid=1&size=1024"),
    };
    BlockBuffers local_buffers = {BlockBuffer(), BlockBuffer(), BlockBuffer(), BlockBuffer()};

    auto groups = sdk.SplitByPath(remote_uris, local_buffers);
    ASSERT_EQ(groups.size(), 2);

    const auto &shared = groups.at("/shared");
    ASSERT_EQ(shared.indices.size(), 2);
    ASSERT_EQ(shared.indices[0], 0);
    ASSERT_EQ(shared.indices[1], 2);
    ASSERT_EQ(shared.remote_uris.size(), 2);
    ASSERT_EQ(shared.remote_uris[0].ToUriString(), remote_uris[0].ToUriString());
    ASSERT_EQ(shared.remote_uris[1].ToUriString(), remote_uris[2].ToUriString());
    ASSERT_EQ(shared.local_buffers.size(), 2);

    const auto &other = groups.at("/other");
    ASSERT_EQ(other.indices.size(), 2);
    ASSERT_EQ(other.indices[0], 1);
    ASSERT_EQ(other.indices[1], 3);
    ASSERT_EQ(other.remote_uris[0].ToUriString(), remote_uris[1].ToUriString());
    ASSERT_EQ(other.remote_uris[1].ToUriString(), remote_uris[3].ToUriString());
}

// Run in a subprocess: unsafe cleanup deliberately poisons registration for the
// rest of the process, and must not affect unrelated tests.
TEST_F(SdkWrapperTest, FailedGpuCleanupBlocksNewRegistrations) {
    ASSERT_EXIT(
        {
            KvMetaMemoryRegistrations registrations;
            registrations.gpu.push_back({reinterpret_cast<void *>(0x1000), 4096, 0});
            SdkWrapper wrapper;
            auto config = std::make_shared<TairMempoolSdkConfig>();
            if (wrapper.UpdateTairMempoolSdkConfig(config, {}, registrations.gpu, registrations.gpu_release_state) != ER_OK)
                _exit(1);
            config->gpu_release_state()->MarkUnsafe();
            if (registrations.gpu_release_state->release_safe.load())
                _exit(2);
            KvMetaMemoryRegistrations retry;
            retry.gpu = registrations.gpu;
            if (wrapper.UpdateTairMempoolSdkConfig(config, {}, retry.gpu, retry.gpu_release_state) != ER_INVALID_PARAMS)
                _exit(3);
            KvMetaMemoryRegistrations host_only;
            if (wrapper.UpdateTairMempoolSdkConfig(config, {}, host_only.gpu, host_only.gpu_release_state) != ER_OK)
                _exit(4);
            _exit(0);
        },
        ::testing::ExitedWithCode(0),
        "");
}
