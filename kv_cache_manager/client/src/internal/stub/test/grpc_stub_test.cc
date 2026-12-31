#include <algorithm>
#include <atomic>
#include <future>
#include <grpcpp/grpcpp.h>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <set>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

#include "kv_cache_manager/client/src/internal/stub/grpc_stub.h"
#include "kv_cache_manager/common/logger.h"
#include "kv_cache_manager/common/standard_uri.h"
#include "kv_cache_manager/common/unittest.h"
#include "kv_cache_manager/config/coordination_memory_backend.h"
#include "kv_cache_manager/config/leader_elector.h"
#include "kv_cache_manager/config/model_deployment.h"
#include "kv_cache_manager/config/node_endpoint_info.h"
#include "kv_cache_manager/config/registry_manager.h"
#include "kv_cache_manager/event/event_manager.h"
#include "kv_cache_manager/manager/cache_manager.h"
#include "kv_cache_manager/manager/cache_reclaimer.h"
#include "kv_cache_manager/manager/meta_searcher_manager.h"
#include "kv_cache_manager/manager/reclaimer_task_supervisor.h"
#include "kv_cache_manager/manager/startup_config_loader.h"
#include "kv_cache_manager/metrics/dummy_metrics_reporter.h"
#include "kv_cache_manager/metrics/metrics_registry.h"
#include "kv_cache_manager/service/grpc_service/meta_service_grpc.h"
#include "kv_cache_manager/service/meta_service_impl.h"
#include "kv_cache_manager/service/service_request_executor.h"
using namespace kv_cache_manager;

namespace {
static const std::string default_storage_configs(
    "[{\"type\":\"file\",\"is_available\":true,\"global_unique_name\":\"nfs_01\",\"storage_spec\":{"
    "\"root_path\":\"/tmp/nfs/\",\"key_count_per_file\":8}}]");

template <typename Func>
bool WaitUntil(Func condition, int timeout_ms = 5000, int interval_ms = 100) {
    auto start_time = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - start_time < std::chrono::milliseconds(timeout_ms)) {
        if (condition()) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(interval_ms));
    }
    return false;
}

class ScopedSocket {
public:
    explicit ScopedSocket(int fd) : fd_(fd) {}
    ~ScopedSocket() {
        if (fd_ >= 0) {
            close(fd_);
        }
    }

    ScopedSocket(const ScopedSocket &) = delete;
    ScopedSocket &operator=(const ScopedSocket &) = delete;

    int Get() const { return fd_; }

private:
    int fd_;
};

} // namespace

class GrpcStubTest : public TESTBASE {
public:
    void SetUp() override {
        executor_ = std::make_shared<ServiceRequestExecutor>();
        ASSERT_TRUE(executor_->Init(2));
        StartService();
        InitStub();
    }

    void TearDown() override {
        StopService();
        executor_->CloseAdmission(ServiceRequestExecutor::ShutdownMode::kDrain);
        executor_->Drain();
        executor_->Join();
    }
    static void ExpectLocationsEq(const Locations &a, const Locations &b) {
        EXPECT_EQ(a.size(), b.size());
        size_t location_size = std::min(a.size(), b.size());
        for (size_t i = 0; i < location_size; i++) {
            EXPECT_EQ(a[i].size(), b[i].size());
            size_t spec_size = std::min(a[i].size(), b[i].size());
            for (size_t j = 0; j < spec_size; j++) {
                EXPECT_EQ(a[i][j].spec_name, b[i][j].spec_name);
                EXPECT_EQ(a[i][j].uri, b[i][j].uri);
            }
        }
    }
    static void ExpectLocationsValid(const Locations &locations, size_t location_count) {
        EXPECT_EQ(location_count, locations.size());
        for (auto &location : locations) {
            EXPECT_EQ(2, location.size());
            EXPECT_EQ(location[0].spec_name, "tp0");
            EXPECT_GT(location[0].uri.size(), 0);
            EXPECT_EQ(location[1].spec_name, "tp1");
            EXPECT_GT(location[1].uri.size(), 0);
        }
    }

private:
    int GetFreePort();
    void StartService(int port = -1);
    void StopService() {
        meta_service_->StopAccepting();
        if (rpc_server_) {
            rpc_server_->Shutdown();
        }
        meta_service_->WaitForCalls();
        meta_service_->ShutdownCompletionQueueAndJoin();
        rpc_server_.reset();
    }
    void InitStub();
    ModelDeployment createModelDeployment(int32_t tp_size = 1, int32_t pp_size = 1);
    Stub::LocationSpecInfoMap createLocationSpecInfos(int32_t spec_size = 1);

    int port_;
    std::shared_ptr<MetricsRegistry> metrics_registry_;
    std::shared_ptr<RegistryManager> registry_manager_;
    std::shared_ptr<CacheManager> cache_manager_;
    std::shared_ptr<MetricsReporter> metrics_reporter_;
    std::shared_ptr<MetaServiceImpl> meta_service_impl_;
    std::shared_ptr<MetaServiceGRpc> meta_service_;
    std::shared_ptr<ServiceRequestExecutor> executor_;
    std::unique_ptr<grpc::Server> rpc_server_;
    std::shared_ptr<GrpcStub> stub_;
};

int GrpcStubTest::GetFreePort() {
    int sockfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sockfd == -1) {
        KVCM_LOG_ERROR("create socket fail");
        return -1;
    }

    struct sockaddr_in addr;
    std::memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;

    if (bind(sockfd, (struct sockaddr *)&addr, sizeof(addr)) == -1) {
        KVCM_LOG_ERROR("bind socket fail");
        close(sockfd);
        return -1;
    }

    socklen_t len = sizeof(addr);
    if (getsockname(sockfd, (struct sockaddr *)&addr, &len) == -1) {
        KVCM_LOG_ERROR("getsockname fail");
        close(sockfd);
        return -1;
    }

    int port = ntohs(addr.sin_port);

    close(sockfd);
    return port;
}

void GrpcStubTest::StartService(int port) {
    std::string registry_storage_uri = ""; // TODO
    metrics_registry_ = std::make_shared<MetricsRegistry>();
    registry_manager_ = std::make_shared<RegistryManager>(registry_storage_uri, metrics_registry_);
    registry_manager_->Init();
    cache_manager_ = std::make_shared<CacheManager>(metrics_registry_, registry_manager_);
    cache_manager_->Init();
    StartupConfigLoader loader;
    loader.Init(registry_manager_);
    loader.Load("");
    metrics_reporter_ = std::make_shared<DummyMetricsReporter>();
    metrics_reporter_->Init(cache_manager_, metrics_registry_, "");
    meta_service_impl_ = std::make_shared<MetaServiceImpl>(
        cache_manager_, metrics_reporter_, nullptr, MetaServiceImpl::AccessLogOptions{});
    meta_service_ =
        std::make_shared<MetaServiceGRpc>(metrics_registry_, meta_service_impl_, registry_manager_, executor_);
    meta_service_->Init();
    grpc::ServerBuilder builder;
    port_ = port < 0 ? GetFreePort() : port;
    ASSERT_LT(0, port_);
    std::string server_spec = std::string("0.0.0.0:") + std::to_string(port_);
    builder.AddListeningPort(server_spec, grpc::InsecureServerCredentials());
    builder.RegisterService(meta_service_.get());
    ASSERT_TRUE(meta_service_->PrepareCompletionQueue(builder));
    rpc_server_ = builder.BuildAndStart();
    ASSERT_TRUE(rpc_server_ != nullptr);
    meta_service_->StartAccepting();
    KVCM_LOG_INFO("start service");
}

void GrpcStubTest::InitStub() {
    stub_ = std::make_shared<GrpcStub>(1, 5000);
    ASSERT_EQ(ER_OK, stub_->AddConnection("0.0.0.0:" + std::to_string(port_), 1000));
    KVCM_LOG_INFO("stub connected");
}

ModelDeployment GrpcStubTest::createModelDeployment(int32_t tp_size, int32_t pp_size) {
    ModelDeployment model_deployment;
    model_deployment.set_model_name("test_model");
    model_deployment.set_tp_size(tp_size);
    model_deployment.set_pp_size(pp_size);
    model_deployment.set_dtype("FP8");
    return model_deployment;
}

Stub::LocationSpecInfoMap GrpcStubTest::createLocationSpecInfos(int32_t spec_size) {
    Stub::LocationSpecInfoMap results;
    for (int i = 0; i < spec_size; i++) {
        results.emplace(std::string("tp") + std::to_string(i), 1024);
    }
    return results;
}

TEST_F(GrpcStubTest, TestBadAddress) {
    // Keep an ephemeral loopback port reserved without listening on it. This
    // guarantees connection refusal without racing another process for port_ + 1.
    ScopedSocket unavailable_socket(socket(AF_INET, SOCK_STREAM, 0));
    ASSERT_NE(-1, unavailable_socket.Get());

    struct sockaddr_in addr;
    std::memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    ASSERT_EQ(0, bind(unavailable_socket.Get(), reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)));

    socklen_t len = sizeof(addr);
    ASSERT_EQ(0, getsockname(unavailable_socket.Get(), reinterpret_cast<struct sockaddr *>(&addr), &len));
    const int unavailable_port = ntohs(addr.sin_port);

    stub_ = std::make_shared<GrpcStub>();
    ASSERT_EQ(ER_CONNECT_FAIL, stub_->AddConnection("127.0.0.1:" + std::to_string(unavailable_port), 1000));
}

TEST_F(GrpcStubTest, TestRetry) {
    // 1. 先在存活的服务器上完成所有状态准备
    // call_timeout=10000: 控制retry backoff间隔(initial_backoff≈1.67s)，使断连恢复后能快速完成retry
    stub_ = std::make_shared<GrpcStub>(5, 10000);
    ASSERT_EQ(ER_OK, stub_->AddConnection("0.0.0.0:" + std::to_string(port_), 10000));

    auto expected = std::pair<ClientErrorCode, std::string>(ER_OK, default_storage_configs);
    ASSERT_EQ(expected,
              stub_->RegisterInstance(
                  "trace1", "default", "instance1", 64, createLocationSpecInfos(2), createModelDeployment(2, 1), {}));

    // AsyncService 只能注册到一个 server；重建接入层，保留业务实现和缓存状态。
    auto restartGrpcServer = [this]() {
        executor_ = std::make_shared<ServiceRequestExecutor>();
        ASSERT_TRUE(executor_->Init(2));
        meta_service_ =
            std::make_shared<MetaServiceGRpc>(metrics_registry_, meta_service_impl_, registry_manager_, executor_);
        meta_service_->Init();
        grpc::ServerBuilder builder;
        std::string server_spec = "0.0.0.0:" + std::to_string(port_);
        builder.AddListeningPort(server_spec, grpc::InsecureServerCredentials());
        builder.RegisterService(meta_service_.get());
        ASSERT_TRUE(meta_service_->PrepareCompletionQueue(builder));
        rpc_server_ = builder.BuildAndStart();
        ASSERT_TRUE(rpc_server_ != nullptr);
        meta_service_->StartAccepting();
    };
    auto shutdownGrpcServer = [this]() { StopService(); };
    // gRPC v1.19.1 bug workaround (grpc/grpc#28827):
    // 每次断连后首次RPC会因subchannel状态异常而立即失败，用dummy call触发subchannel重连。
    // 升级到grpc1.45.0+后可以去掉所有dummyCall调用。
    auto dummyCall = [this]() {
        // Some polling engines retry instead of failing immediately. Keep the
        // reconnect probe bounded independently of the RPC under test.
        grpc::ClientContext context;
        context.set_deadline(std::chrono::system_clock::now() + std::chrono::milliseconds(100));
        proto::meta::GetCacheLocationRequest request;
        proto::meta::GetCacheLocationResponse response;
        stub_->GetStub()->GetCacheLocation(&context, request, &response);
    };

    // Helper: 关停server后执行rpcOp，验证RPC被阻塞，再重启server验证retry成功
    auto retryTest = [&](auto rpcOp) {
        shutdownGrpcServer();
        std::atomic<bool> rpc_started{false};
        std::thread t([&]() {
            dummyCall();
            rpc_started.store(true);
            rpcOp();
        });
        for (int i = 0; i < 100; i++) {
            if (rpc_started.load()) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        const bool started_before_restart = rpc_started.load();
        restartGrpcServer();
        t.join();
        EXPECT_TRUE(started_before_restart);
        EXPECT_TRUE(rpc_server_ != nullptr);
    };

    std::string write_session_id;
    Locations target_locations;

    // --- Retry test 1: StartWriteCache ---
    retryTest([&]() {
        auto [success, write_location] = stub_->StartWriteCache("trace2", "instance1", {1, 2, 3, 4}, {}, {}, 1000000);
        EXPECT_EQ(ER_OK, success);
        EXPECT_GT(write_location.locations.size(), 0);
        write_session_id = write_location.write_session_id;
        target_locations = write_location.locations;
    });

    // --- Retry test 2: GetCacheLocation (写入中，应返回空) ---
    retryTest([&]() {
        auto [success, locations] = stub_->GetCacheLocation(
            "trace3", "instance1", QueryType::QT_PREFIX_MATCH, {1, 2, 3, 4}, {}, static_cast<size_t>(0), 0, {});
        EXPECT_EQ(ER_OK, success);
        EXPECT_EQ(Locations({}), locations);
    });

    // --- Retry test 3: FinishWriteCache (部分成功，前2个block成功，后2个失败) ---
    retryTest([&]() {
        BlockMask success_block = BlockMaskVector({true, true, false, false});
        EXPECT_EQ(ER_OK, stub_->FinishWriteCache("trace4", "instance1", write_session_id, success_block, {}));
    });
    target_locations.resize(target_locations.size() - 2);

    // --- Retry test 4: GetCacheLocation (finish后，应返回缓存数据) ---
    retryTest([&]() {
        auto [success, locations] = stub_->GetCacheLocation(
            "trace5", "instance1", QueryType::QT_PREFIX_MATCH, {1, 2, 3, 4}, {}, static_cast<size_t>(0), 0, {});
        EXPECT_EQ(ER_OK, success);
        ExpectLocationsEq(target_locations, locations);
    });

    // --- Retry test 5: GetCacheLocation with offset (应返回子集) ---
    retryTest([&]() {
        auto [success, locations] = stub_->GetCacheLocation(
            "trace6", "instance1", QueryType::QT_PREFIX_MATCH, {1, 2, 3}, {}, static_cast<size_t>(1), 0, {});
        EXPECT_EQ(ER_OK, success);
        ExpectLocationsEq(Locations(target_locations.begin() + 1, target_locations.end()), locations);
    });
}

TEST_F(GrpcStubTest, TestRegisterInstance) {
    auto expected = std::pair<ClientErrorCode, std::string>(ER_OK, default_storage_configs);
    ASSERT_EQ(expected,
              stub_->RegisterInstance(
                  "trace1", "default", "instance1", 64, createLocationSpecInfos(), createModelDeployment(), {}));
    ASSERT_EQ(expected,
              stub_->RegisterInstance(
                  "trace2", "default", "instance2", 64, createLocationSpecInfos(4), createModelDeployment(4), {}));
    ASSERT_EQ(expected,
              stub_->RegisterInstance("trace3",
                                      "default",
                                      "instance3",
                                      64,
                                      createLocationSpecInfos(),
                                      createModelDeployment(),
                                      {},
                                      QueryType::QT_PREFIX_MATCH_WITH_MAMBA));

    auto [ec, instance_info] = stub_->GetInstanceInfo("trace4", "instance3");
    ASSERT_EQ(ER_OK, ec);
    ASSERT_EQ(static_cast<int32_t>(QueryType::QT_PREFIX_MATCH_WITH_MAMBA), instance_info.default_query_type());
}

TEST_F(GrpcStubTest, TestStartWriteCache) {
    auto expected = std::pair<ClientErrorCode, std::string>(ER_OK, default_storage_configs);
    ASSERT_EQ(expected,
              stub_->RegisterInstance(
                  "trace1", "default", "instance1", 64, createLocationSpecInfos(2), createModelDeployment(2, 1), {}));
    {
        auto [success, write_location] = stub_->StartWriteCache("trace2", "instance1", {1, 2, 3, 4}, {}, {}, 1000000);
        ASSERT_EQ(ER_OK, success);
        ASSERT_EQ(0, std::get<BlockMaskOffset>(write_location.block_mask));
        ExpectLocationsValid(write_location.locations, 4);
        ASSERT_FALSE(HasFailure());
    }
    {
        auto [success, write_location] = stub_->StartWriteCache("trace3", "instance1", {1, 2, 3, 4}, {}, {}, 1000000);
        ASSERT_EQ(ER_OK, success);
        ASSERT_EQ(4, std::get<BlockMaskOffset>(write_location.block_mask));
        ASSERT_EQ(Locations({}), write_location.locations);
    }
    {
        auto [success, write_location] =
            stub_->StartWriteCache("trace4", "instance1", {1, 2, 3, 4, 5, 6}, {}, {}, 1000000);
        ASSERT_EQ(ER_OK, success);
        ASSERT_EQ(4, std::get<BlockMaskOffset>(write_location.block_mask));
        ExpectLocationsValid(write_location.locations, 2);
        ASSERT_FALSE(HasFailure());
    }
    {
        auto [success, write_location] = stub_->StartWriteCache("trace4", "instance1", {5, 6, 7, 8}, {}, {}, 1000000);
        ASSERT_EQ(ER_OK, success);
        ASSERT_EQ(2, std::get<BlockMaskOffset>(write_location.block_mask));
        ExpectLocationsValid(write_location.locations, 2);
        ASSERT_FALSE(HasFailure());
    }
    {
        auto [success, write_location] = stub_->StartWriteCache("trace5", "instance1", {5, 55, 66, 6}, {}, {}, 1000000);
        ASSERT_EQ(ER_OK, success);
        ASSERT_EQ(BlockMaskVector({true, false, false, true}), std::get<BlockMaskVector>(write_location.block_mask));
        ExpectLocationsValid(write_location.locations, 2);
        ASSERT_FALSE(HasFailure());
    }
}

TEST_F(GrpcStubTest, StartWriteRefreshesOnlyExistingKeysWithTheRequestedTag) {
    const std::string instance = "skip_key_meta";
    ASSERT_EQ(ER_OK, stub_->RegisterInstance(
        "register", "default", instance, 64, createLocationSpecInfos(2), createModelDeployment(2, 1), {}).first);
    auto [seed_ec, seed] = stub_->StartWriteCache(
        "seed", instance, {1, 3, 4, 5, 6}, {}, {}, 1000, 1, std::nullopt, {"D", "P", "D", "", "D"});
    ASSERT_EQ(ER_OK, seed_ec);
    ASSERT_EQ(ER_OK, stub_->FinishWriteCache("seed_finish", instance, seed.write_session_id, BlockMaskOffset{5}, {}));

    auto [write_ec, write] = stub_->StartWriteCache(
        "mixed", instance, {1, 2, 3, 4, 5}, {}, {}, 1000, 1, std::nullopt, {"P", "P", "D", "", "D"}, "P");
    ASSERT_EQ(ER_OK, write_ec);
    EXPECT_EQ(BlockMask(BlockMaskVector{true, false, true, true, true}), write.block_mask);
    ASSERT_EQ(1u, write.locations.size());
    ASSERT_EQ(ER_OK, stub_->FinishWriteCache("finish", instance, write.write_session_id, BlockMaskOffset{1}, {}));

    std::vector<std::string> metas;
    auto [read_ec, locations] = stub_->GetCacheLocation(
        "read", instance, QueryType::QT_BATCH_GET, {1, 2, 3, 4, 5, 6}, {}, BlockMaskOffset{0}, 0, {}, &metas);
    ASSERT_EQ(ER_OK, read_ec);
    EXPECT_EQ((std::vector<std::string>{"P", "P", "P", "D", "", "D"}), metas);
    ASSERT_EQ(6u, locations.size());
    ExpectLocationsEq(seed.locations, {locations[0], locations[2], locations[3], locations[4], locations[5]});
}

TEST_F(GrpcStubTest, StartWriteRefreshesAnAlreadyWritingReplicaWhenEveryKeyIsSkipped) {
    const std::string instance = "skip_writing_meta";
    ASSERT_EQ(ER_OK, stub_->RegisterInstance(
        "register", "default", instance, 64, createLocationSpecInfos(2), createModelDeployment(2, 1), {}).first);
    auto [seed_ec, seed] = stub_->StartWriteCache("seed", instance, {1}, {}, {}, 1000, 1, std::nullopt, {"D"});
    ASSERT_EQ(ER_OK, seed_ec);
    const std::string tag("P\0", 2);
    auto [skip_ec, skipped] = stub_->StartWriteCache("skip", instance, {1}, {}, {}, 1000, 1, std::nullopt, {tag}, tag);
    ASSERT_EQ(ER_OK, skip_ec);
    EXPECT_EQ(BlockMask(BlockMaskOffset{1}), skipped.block_mask);
    EXPECT_TRUE(skipped.locations.empty());
    ASSERT_EQ(ER_OK, stub_->FinishWriteCache("skip_finish", instance, skipped.write_session_id, BlockMaskOffset{0}, {}));
    ASSERT_EQ(ER_OK, stub_->FinishWriteCache("seed_finish", instance, seed.write_session_id, BlockMaskOffset{1}, {}));
    std::vector<std::string> metas;
    auto [read_ec, locations] = stub_->GetCacheLocation(
        "read", instance, QueryType::QT_BATCH_GET, {1}, {}, BlockMaskOffset{0}, 0, {}, &metas);
    ASSERT_EQ(ER_OK, read_ec);
    EXPECT_EQ((std::vector<std::string>{tag}), metas);
    ExpectLocationsEq(seed.locations, locations);
}

TEST_F(GrpcStubTest, StartWriteRejectsInvalidRefreshMetadata) {
    const std::string instance = "invalid_refresh";
    ASSERT_EQ(ER_OK, stub_->RegisterInstance(
        "register", "default", instance, 64, createLocationSpecInfos(2), createModelDeployment(2, 1), {}).first);
    auto [seed_ec, seed] = stub_->StartWriteCache("seed", instance, {1}, {}, {}, 1000, 1, std::nullopt, {"D"});
    ASSERT_EQ(ER_OK, seed_ec);
    ASSERT_EQ(ER_OK, stub_->FinishWriteCache("seed_finish", instance, seed.write_session_id, BlockMaskOffset{1}, {}));

    EXPECT_EQ(ER_SERVICE_INVALID_ARGUMENT,
              stub_->StartWriteCache("missing_metas", instance, {1}, {}, {}, 1000, 1, std::nullopt, {}, "P").first);
    EXPECT_EQ(ER_SERVICE_INVALID_ARGUMENT,
              stub_->StartWriteCache("oversized", instance, {1}, {}, {}, 1000, 1, std::nullopt, {"P"},
                                     std::string(257, 'x')).first);

    std::vector<std::string> metas;
    auto [read_ec, locations] = stub_->GetCacheLocation(
        "read", instance, QueryType::QT_BATCH_GET, {1}, {}, BlockMaskOffset{0}, 0, {}, &metas);
    ASSERT_EQ(ER_OK, read_ec);
    EXPECT_EQ((std::vector<std::string>{"D"}), metas);
    ExpectLocationsEq(seed.locations, locations);
}

TEST_F(GrpcStubTest, TestStartWriteCacheWithLocationSpecGroup) {
    kv_cache_manager::Stub::LocationSpecInfoMap location_spec_info_map = {
        {"tp0_F0", 1024},
        {"tp1_F0", 1024},
        {"tp0_L1", 1024},
        {"tp1_L1", 1024},
    };
    kv_cache_manager::Stub::LocationSpecGroups location_spec_groups = {
        {"F0L1", {"tp0_F0", "tp1_F0", "tp0_L1", "tp1_L1"}},
        {"F0", {"tp0_F0", "tp1_F0"}},
    };
    auto expected = std::pair<ClientErrorCode, std::string>(ER_OK, default_storage_configs);
    ASSERT_EQ(expected,
              stub_->RegisterInstance("trace1",
                                      "default",
                                      "instance1",
                                      64,
                                      location_spec_info_map,
                                      createModelDeployment(2, 1),
                                      location_spec_groups));
    {
        auto [success, write_location] = stub_->StartWriteCache("trace4", "instance1", {1, 2, 3, 4}, {}, {}, 1000000);
        ASSERT_EQ(ER_OK, success);
        ASSERT_EQ(0, std::get<BlockMaskOffset>(write_location.block_mask));
        ASSERT_EQ(4, write_location.locations.size());
        for (const auto &location : write_location.locations) {
            ASSERT_EQ(4, location.size());
            ASSERT_EQ(std::string("tp0_F0"), location[0].spec_name);
            ASSERT_EQ(std::string("tp0_L1"), location[1].spec_name);
            ASSERT_EQ(std::string("tp1_F0"), location[2].spec_name);
            ASSERT_EQ(std::string("tp1_L1"), location[3].spec_name);
        }
        ASSERT_FALSE(HasFailure());
    }
    {
        auto [success, write_location] =
            stub_->StartWriteCache("trace4", "instance1", {11, 12, 13, 14}, {}, {"F0", "F0L1", "F0", "F0L1"}, 1000000);
        ASSERT_EQ(ER_OK, success);
        ASSERT_EQ(0, std::get<BlockMaskOffset>(write_location.block_mask));
        ASSERT_EQ(4, write_location.locations.size());
        for (size_t i : std::vector<size_t>({1, 3})) {
            const auto &location = write_location.locations[i];
            ASSERT_EQ(4, location.size());
            ASSERT_EQ(std::string("tp0_F0"), location[0].spec_name);
            ASSERT_EQ(std::string("tp0_L1"), location[1].spec_name);
            ASSERT_EQ(std::string("tp1_F0"), location[2].spec_name);
            ASSERT_EQ(std::string("tp1_L1"), location[3].spec_name);
        }
        for (size_t i : std::vector<size_t>({0, 2})) {
            const auto &location = write_location.locations[i];
            ASSERT_EQ(2, location.size());
            ASSERT_EQ(std::string("tp0_F0"), location[0].spec_name);
            ASSERT_EQ(std::string("tp1_F0"), location[1].spec_name);
        }
        ASSERT_FALSE(HasFailure());
    }
    {
        auto [success, write_location] =
            stub_->StartWriteCache("trace4", "instance1", {11, 22, 23, 24}, {}, {"F0", "F0L1", "F0", "F0L1"}, 1000000);
        ASSERT_EQ(ER_OK, success);
        ASSERT_EQ(1, std::get<BlockMaskOffset>(write_location.block_mask));
        ASSERT_EQ(3, write_location.locations.size());
        for (size_t i : std::vector<size_t>({0, 2})) {
            const auto &location = write_location.locations[i];
            ASSERT_EQ(4, location.size());
            ASSERT_EQ(std::string("tp0_F0"), location[0].spec_name);
            ASSERT_EQ(std::string("tp0_L1"), location[1].spec_name);
            ASSERT_EQ(std::string("tp1_F0"), location[2].spec_name);
            ASSERT_EQ(std::string("tp1_L1"), location[3].spec_name);
        }
        {
            const auto &location = write_location.locations[1];
            ASSERT_EQ(2, location.size());
            ASSERT_EQ(std::string("tp0_F0"), location[0].spec_name);
            ASSERT_EQ(std::string("tp1_F0"), location[1].spec_name);
        }
        ASSERT_FALSE(HasFailure());
    }
    { // not exist group
        auto [success, write_location] = stub_->StartWriteCache(
            "trace4", "instance1", {31, 32, 33, 34}, {}, {"F0", "F0L1", "F0", "F0L1_notexist"}, 1000000);
        ASSERT_EQ(ER_SERVICE_INVALID_ARGUMENT, success);
    }
}

TEST_F(GrpcStubTest, TestFinishWriteCacheSuccess) {
    auto expected = std::pair<ClientErrorCode, std::string>(ER_OK, default_storage_configs);
    ASSERT_EQ(expected,
              stub_->RegisterInstance(
                  "trace1", "default", "instance1", 64, createLocationSpecInfos(2), createModelDeployment(2, 1), {}));
    std::string write_session_id;
    {
        auto [success, write_location] = stub_->StartWriteCache("trace2", "instance1", {1, 2, 3, 4}, {}, {}, 1000000);
        ASSERT_EQ(ER_OK, success);
        write_session_id = write_location.write_session_id;
    }
    {
        BlockMask success_block = static_cast<size_t>(4);
        ASSERT_EQ(ER_OK, stub_->FinishWriteCache("trace3", "instance1", write_session_id, success_block, {}));
    }
}

TEST_F(GrpcStubTest, TestFinishWriteCacheFail) {
    auto expected = std::pair<ClientErrorCode, std::string>(ER_OK, default_storage_configs);
    ASSERT_EQ(expected,
              stub_->RegisterInstance(
                  "trace1", "default", "instance1", 64, createLocationSpecInfos(2), createModelDeployment(2, 1), {}));
    std::string write_session_id;
    {
        auto [success, write_location] = stub_->StartWriteCache("trace2", "instance1", {1, 2, 3, 4}, {}, {}, 1000000);
        ASSERT_EQ(ER_OK, success);
        write_session_id = write_location.write_session_id;
    }
    {
        BlockMask success_block = static_cast<size_t>(4);
        ASSERT_EQ(ER_SERVICE_INTERNAL_ERROR,
                  stub_->FinishWriteCache("trace3", "instance1", write_session_id + "_bug", success_block, {}));
    }
    {
        BlockMask success_block = BlockMaskVector(2, true);
        ASSERT_EQ(ER_SERVICE_INVALID_ARGUMENT,
                  stub_->FinishWriteCache("trace4", "instance1", write_session_id, success_block, {}));
    }
    {
        BlockMask success_block = static_cast<size_t>(6);
        ASSERT_EQ(ER_SERVICE_INVALID_ARGUMENT,
                  stub_->FinishWriteCache("trace5", "instance1", write_session_id, success_block, {}));
    }
    {
        // Invalid masks leave the session available for a corrected retry.
        BlockMask success_block = static_cast<size_t>(4);
        ASSERT_EQ(ER_OK, stub_->FinishWriteCache("trace6", "instance1", write_session_id, success_block, {}));
    }
}

TEST_F(GrpcStubTest, TestFinishWriteCacheTimout) {
    auto expected = std::pair<ClientErrorCode, std::string>(ER_OK, default_storage_configs);
    ASSERT_EQ(expected,
              stub_->RegisterInstance(
                  "trace1", "default", "instance1", 64, createLocationSpecInfos(2), createModelDeployment(2, 1), {}));
    std::string write_session_id;
    {
        auto [success, write_location] = stub_->StartWriteCache("trace2", "instance1", {1, 2, 3, 4}, {}, {}, 1);
        ASSERT_EQ(ER_OK, success);
        write_session_id = write_location.write_session_id;
    }
    std::this_thread::sleep_for(std::chrono::seconds(7));
    {
        BlockMask success_block = static_cast<size_t>(4);
        ASSERT_NE(ER_OK, stub_->FinishWriteCache("trace3", "instance1", write_session_id, success_block, {}));
    }
}

TEST_F(GrpcStubTest, TestGetCacheLocationPrefixMatch) {
    auto expected = std::pair<ClientErrorCode, std::string>(ER_OK, default_storage_configs);
    ASSERT_EQ(expected,
              stub_->RegisterInstance(
                  "trace1", "default", "instance1", 64, createLocationSpecInfos(2), createModelDeployment(2, 1), {}));
    std::string write_session_id;
    Locations target_locations;
    {
        auto [success, write_location] = stub_->StartWriteCache(
            "trace2", "instance1", {1, 2, 3, 4}, {}, {}, 1000000, 0, std::nullopt, {"prefill", "decode", "", ""});
        ASSERT_EQ(ER_OK, success);
        write_session_id = write_location.write_session_id;
        target_locations = write_location.locations;
    }
    {
        auto [success, locations] = stub_->GetCacheLocation(
            "trace3", "instance1", QueryType::QT_PREFIX_MATCH, {1, 2, 3, 4}, {}, static_cast<size_t>(0), 0, {});
        ASSERT_EQ(ER_OK, success);
        ASSERT_EQ(Locations({}), locations);
    }
    {
        BlockMask success_block = BlockMaskVector({true, true, false, false});
        ASSERT_EQ(ER_OK, stub_->FinishWriteCache("trace4", "instance1", write_session_id, success_block, {}));
        target_locations.resize(target_locations.size() - 2); // Only the successful blocks
    }
    {
        std::vector<std::string> metas;
        auto [success, locations] = stub_->GetCacheLocation(
            "trace5", "instance1", QueryType::QT_PREFIX_MATCH, {1, 2, 3, 4}, {}, static_cast<size_t>(0), 0, {}, &metas);
        ASSERT_EQ(ER_OK, success);
        EXPECT_EQ((std::vector<std::string>{"prefill", "decode"}), metas);
        ExpectLocationsEq(target_locations, locations);
        ASSERT_FALSE(HasFailure());
    }
    {
        auto [success, locations] = stub_->GetCacheLocation(
            "trace6", "instance1", QueryType::QT_PREFIX_MATCH, {1, 2, 3}, {}, static_cast<size_t>(1), 0, {});
        ASSERT_EQ(ER_OK, success);
        ASSERT_EQ(locations.size(), 1);
        ExpectLocationsEq(Locations({target_locations[1]}), locations);
        ASSERT_FALSE(HasFailure());
    }
    {
        auto [success, locations] = stub_->GetCacheLocation(
            "trace6", "instance1", QueryType::QT_PREFIX_MATCH, {1, 2, 3}, {}, static_cast<size_t>(6), 0, {});
        ASSERT_EQ(ER_OK, success);
        ASSERT_EQ(Locations({}), locations);
    }
    {
        BlockMask block_mask = BlockMaskVector({true, false, false, false});
        auto [success, locations] = stub_->GetCacheLocation(
            "trace6", "instance1", QueryType::QT_PREFIX_MATCH, {1, 2, 3}, {}, block_mask, 0, {});
        ASSERT_EQ(ER_OK, success);
        ExpectLocationsEq(Locations({target_locations[1]}), locations);
        ASSERT_FALSE(HasFailure());
    }
}

TEST_F(GrpcStubTest, TestGetCacheLocationBatchGet) {
    auto expected = std::pair<ClientErrorCode, std::string>(ER_OK, default_storage_configs);
    ASSERT_EQ(expected,
              stub_->RegisterInstance(
                  "trace1", "default", "instance1", 64, createLocationSpecInfos(2), createModelDeployment(2, 1), {}));
    std::string write_session_id;
    Locations target_locations;
    {
        auto [success, write_location] = stub_->StartWriteCache("trace2", "instance1", {1, 2, 3, 4}, {}, {}, 1000000);
        ASSERT_EQ(ER_OK, success);
        write_session_id = write_location.write_session_id;
        target_locations = write_location.locations;
    }
    {
        auto [success, locations] = stub_->GetCacheLocation(
            "trace3", "instance1", QueryType::QT_BATCH_GET, {1, 2, 3, 4}, {}, static_cast<size_t>(0), 0, {});
        ASSERT_EQ(ER_OK, success);
        ASSERT_EQ(Locations({{{"tp0", ""}, {"tp1", ""}},
                             {{"tp0", ""}, {"tp1", ""}},
                             {{"tp0", ""}, {"tp1", ""}},
                             {{"tp0", ""}, {"tp1", ""}}}),
                  locations);
    }
    {
        BlockMask success_block = BlockMaskVector({true, true, true, false});
        ASSERT_EQ(ER_OK, stub_->FinishWriteCache("trace4", "instance1", write_session_id, success_block, {}));
    }
    {
        auto [success, locations] = stub_->GetCacheLocation(
            "trace5", "instance1", QueryType::QT_BATCH_GET, {0, 1, 22, 3, 4}, {}, static_cast<size_t>(0), 0, {});
        ASSERT_EQ(ER_OK, success);
        Locations expected_batch = {{{"tp0", ""}, {"tp1", ""}},
                                    target_locations[0],
                                    {{"tp0", ""}, {"tp1", ""}},
                                    target_locations[2],
                                    {{"tp0", ""}, {"tp1", ""}}};
        ExpectLocationsEq(expected_batch, locations);
        ASSERT_FALSE(HasFailure());
    }
}

TEST_F(GrpcStubTest, TestGetCacheLocationReverseRollSlideWindowMatch) {
    auto expected = std::pair<ClientErrorCode, std::string>(ER_OK, default_storage_configs);
    ASSERT_EQ(expected,
              stub_->RegisterInstance(
                  "trace1", "default", "instance1", 64, createLocationSpecInfos(2), createModelDeployment(2, 1), {}));
    std::string write_session_id;
    Locations target_locations;
    {
        auto [success, write_location] =
            stub_->StartWriteCache("trace2", "instance1", {1, 2, 3, 4, 5, 6}, {}, {}, 1000000);
        ASSERT_EQ(ER_OK, success);
        write_session_id = write_location.write_session_id;
        target_locations = write_location.locations;
    }
    {
        auto [success, locations] = stub_->GetCacheLocation("trace3",
                                                            "instance1",
                                                            QueryType::QT_REVERSE_ROLL_SW_MATCH,
                                                            {1, 2, 3, 4, 5, 6},
                                                            {},
                                                            static_cast<size_t>(0),
                                                            3,
                                                            {});
        ASSERT_EQ(ER_OK, success);
        ASSERT_EQ(Locations({{{"tp0", ""}, {"tp1", ""}},
                             {{"tp0", ""}, {"tp1", ""}},
                             {{"tp0", ""}, {"tp1", ""}},
                             {{"tp0", ""}, {"tp1", ""}},
                             {{"tp0", ""}, {"tp1", ""}},
                             {{"tp0", ""}, {"tp1", ""}}}),
                  locations);
    }
    {
        BlockMask success_block = BlockMaskVector({true, true, true, true, true, false});
        ASSERT_EQ(ER_OK, stub_->FinishWriteCache("trace4", "instance1", write_session_id, success_block, {}));
        // Update target_locations to reflect successful writes
        // Elements 0-4 keep their original values (successful writes)
        // Element 5 becomes empty (failed write)
        target_locations[5] = {};
    }
    {
        auto [success, locations] = stub_->GetCacheLocation("trace5",
                                                            "instance1",
                                                            QueryType::QT_REVERSE_ROLL_SW_MATCH,
                                                            {1, 2, 3, 4, 5, 6},
                                                            {},
                                                            static_cast<size_t>(0),
                                                            3,
                                                            {});
        ASSERT_EQ(ER_OK, success);
        Locations expected_locations_rrsw = {{{"tp0", ""}, {"tp1", ""}},
                                             {{"tp0", ""}, {"tp1", ""}},
                                             target_locations[2],
                                             target_locations[3],
                                             target_locations[4],
                                             {{"tp0", ""}, {"tp1", ""}}};
        ExpectLocationsEq(expected_locations_rrsw, locations);
        ASSERT_FALSE(HasFailure());
    }
    {
        auto [success, locations] = stub_->GetCacheLocation("trace5",
                                                            "instance1",
                                                            QueryType::QT_REVERSE_ROLL_SW_MATCH,
                                                            {1, 2, 3, 4, 6, 7, 8},
                                                            {},
                                                            static_cast<size_t>(0),
                                                            3,
                                                            {});
        ASSERT_EQ(ER_OK, success);
        Locations expected_locations_rrsw2 = {{{"tp0", ""}, {"tp1", ""}},
                                              target_locations[1],
                                              target_locations[2],
                                              target_locations[3],
                                              {{"tp0", ""}, {"tp1", ""}},
                                              {{"tp0", ""}, {"tp1", ""}},
                                              {{"tp0", ""}, {"tp1", ""}}};
        ExpectLocationsEq(expected_locations_rrsw2, locations);
        ASSERT_FALSE(HasFailure());
    }
    {
        auto [success, locations] = stub_->GetCacheLocation("trace5",
                                                            "instance1",
                                                            QueryType::QT_REVERSE_ROLL_SW_MATCH,
                                                            {1, 2, 3, 10, 5, 7, 8},
                                                            {},
                                                            static_cast<size_t>(0),
                                                            3,
                                                            {});
        ASSERT_EQ(ER_OK, success);
        Locations expected_locations_rrsw3 = {target_locations[0],
                                              target_locations[1],
                                              target_locations[2],
                                              {{"tp0", ""}, {"tp1", ""}},
                                              {{"tp0", ""}, {"tp1", ""}},
                                              {{"tp0", ""}, {"tp1", ""}},
                                              {{"tp0", ""}, {"tp1", ""}}};
        ExpectLocationsEq(expected_locations_rrsw3, locations);
        ASSERT_FALSE(HasFailure());
    }
}

TEST_F(GrpcStubTest, TestGetCacheLocationLen) {
    auto expected = std::pair<ClientErrorCode, std::string>(ER_OK, default_storage_configs);
    ASSERT_EQ(expected,
              stub_->RegisterInstance(
                  "trace1", "default", "instance1", 64, createLocationSpecInfos(2), createModelDeployment(2, 1), {}));
    std::string write_session_id;
    {
        auto [success, write_location] = stub_->StartWriteCache("trace2", "instance1", {1, 2, 3, 4}, {}, {}, 1000000);
        ASSERT_EQ(ER_OK, success);
        write_session_id = write_location.write_session_id;
    }
    {
        BlockMask success_block = BlockMaskVector({true, true, false, false});
        ASSERT_EQ(ER_OK, stub_->FinishWriteCache("trace4", "instance1", write_session_id, success_block, {}));
    }
    {
        // After finish, should return 2 (number of successful blocks)
        auto [success, len] =
            stub_->GetCacheLocationLen("trace5", "instance1", QueryType::QT_PREFIX_MATCH, {1, 2, 3, 4}, {}, 0);
        ASSERT_EQ(ER_OK, success);
        ASSERT_EQ(2, len);
    }
}

TEST_F(GrpcStubTest, TestGetCacheMeta) {
    auto expected = std::pair<ClientErrorCode, std::string>(ER_OK, default_storage_configs);
    ASSERT_EQ(expected,
              stub_->RegisterInstance(
                  "trace1", "default", "instance1", 64, createLocationSpecInfos(2), createModelDeployment(2, 1), {}));
    std::string write_session_id;
    Locations target_locations;
    auto meta_pred = [](const std::vector<std::string> &expected, const std::vector<std::string> &metas) -> bool {
        if (expected.size() != metas.size()) {
            KVCM_LOG_ERROR("meta_pred size error, expected [%ld], real [%ld]", expected.size(), metas.size());
            return false;
        }
        for (int i = 0; i < expected.size(); ++i) {
            std::map<std::string, std::string> meta;
            if (!Jsonizable::FromJsonString(metas[i], meta)) {
                KVCM_LOG_ERROR("meta_pred [%d] json error [%s]", i, metas[i].c_str());
                return false;
            }
            auto iter = meta.find("status");
            if (iter == meta.end()) {
                KVCM_LOG_ERROR("meta_pred not find status in meta");
                return false;
            }
            if (expected[i] != iter->second) {
                KVCM_LOG_ERROR(
                    "meta_pred [%d] status expected [%s], real [%s]", i, expected[i].c_str(), iter->second.c_str());
                return false;
            }
        }
        return true;
    };
    {
        auto [success, write_location] = stub_->StartWriteCache("trace2", "instance1", {1, 2, 3, 4}, {}, {}, 1000000);
        ASSERT_EQ(ER_OK, success);
        write_session_id = write_location.write_session_id;
        target_locations = write_location.locations;
    }
    {
        auto [success, meta] =
            stub_->GetCacheMeta("trace3", "instance1", {1, 2, 3, 4}, {}, static_cast<size_t>(0), 100);
        ASSERT_EQ(ER_OK, success);
        ExpectLocationsEq(target_locations, meta.locations);
        ASSERT_FALSE(HasFailure());
        ASSERT_PRED2(meta_pred, std::vector<std::string>(4, "CLS_WRITING"), meta.metas);
    }
    {
        auto [success, meta] =
            stub_->GetCacheMeta("trace4", "instance1", {1, 2, 3, 4, 5}, {}, static_cast<size_t>(0), 100);
        ASSERT_EQ(ER_OK, success);
        Locations extended_target_locations = target_locations;
        extended_target_locations.push_back({});
        ExpectLocationsEq(extended_target_locations, meta.locations);
        ASSERT_FALSE(HasFailure());
        std::vector<std::string> expected(4, "CLS_WRITING");
        expected.push_back("CLS_NOT_FOUND");
        ASSERT_PRED2(meta_pred, expected, meta.metas);
    }
    {
        BlockMask success_block = BlockMaskVector({true, true, false, false});
        ASSERT_EQ(ER_OK, stub_->FinishWriteCache("trace4", "instance1", write_session_id, success_block, {}));
        // Update target_locations to reflect successful writes
        target_locations[2] = {};
        target_locations[3] = {};
    }

    // only 0 1 is success
    Locations expected_locations_after_finished(target_locations);

    {
        bool result = WaitUntil(
            [this, &expected_locations_after_finished, &meta_pred]() {
                auto [success, meta] =
                    stub_->GetCacheMeta("trace3", "instance1", {1, 2, 3, 4}, {}, static_cast<size_t>(0), 100);
                if (success != ER_OK) {
                    return false;
                }
                if (expected_locations_after_finished != meta.locations) {
                    return false;
                }
                if (!meta_pred(
                        std::vector<std::string>({"CLS_SERVING", "CLS_SERVING", "CLS_NOT_FOUND", "CLS_NOT_FOUND"}),
                        meta.metas)) {
                    return false;
                }
                return true;
            },
            5000,
            100);
        ASSERT_TRUE(result);
    }
    expected_locations_after_finished.push_back({});
    {
        bool result = WaitUntil(
            [this, &expected_locations_after_finished, &meta_pred]() {
                auto [success, meta] =
                    stub_->GetCacheMeta("trace3", "instance1", {1, 2, 3, 4, 5}, {}, static_cast<size_t>(0), 100);
                if (success != ER_OK) {
                    return false;
                }
                if (expected_locations_after_finished != meta.locations) {
                    return false;
                }
                if (!meta_pred(std::vector<std::string>(
                                   {"CLS_SERVING", "CLS_SERVING", "CLS_NOT_FOUND", "CLS_NOT_FOUND", "CLS_NOT_FOUND"}),
                               meta.metas)) {
                    return false;
                }
                return true;
            },
            5000,
            100);
        ASSERT_TRUE(result);
    }
}

TEST_F(GrpcStubTest, TestSpanTracer) {
    auto expected = std::pair<ClientErrorCode, std::string>(ER_OK, default_storage_configs);
    ASSERT_EQ(expected,
              stub_->RegisterInstance("trace1__kvcm_need_span_tracer",
                                      "default",
                                      "instance1",
                                      64,
                                      createLocationSpecInfos(2),
                                      createModelDeployment(2, 1),
                                      {}));
    std::string write_session_id;
    Locations target_locations;
    {
        auto [success, write_location] =
            stub_->StartWriteCache("trace2__kvcm_need_span_tracer", "instance1", {1, 2, 3, 4}, {}, {}, 1000000);
        ASSERT_EQ(ER_OK, success);
        write_session_id = write_location.write_session_id;
        target_locations = write_location.locations;
    }
    {
        auto [success, locations] = stub_->GetCacheLocation("trace3__kvcm_need_span_tracer",
                                                            "instance1",
                                                            QueryType::QT_PREFIX_MATCH,
                                                            {1, 2, 3, 4},
                                                            {},
                                                            static_cast<size_t>(0),
                                                            0,
                                                            {});
        ASSERT_EQ(ER_OK, success);
        ASSERT_EQ(Locations({}), locations);
    }
    {
        BlockMask success_block = BlockMaskVector({true, true, false, false});
        ASSERT_EQ(
            ER_OK,
            stub_->FinishWriteCache("trace4__kvcm_need_span_tracer", "instance1", write_session_id, success_block, {}));
        target_locations.resize(target_locations.size() - 2);
    }
    {
        auto [success, locations] = stub_->GetCacheLocation("trace5__kvcm_need_span_tracer",
                                                            "instance1",
                                                            QueryType::QT_PREFIX_MATCH,
                                                            {1, 2, 3, 4},
                                                            {},
                                                            static_cast<size_t>(0),
                                                            0,
                                                            {});
        ASSERT_EQ(ER_OK, success);
        ExpectLocationsEq(target_locations, locations);
        ASSERT_FALSE(HasFailure());
    }
}

TEST_F(GrpcStubTest, FullQueueReturnsServiceBusy) {
    StopService();
    executor_->CloseAdmission();
    executor_->Drain();
    executor_->Join();
    executor_ = std::make_shared<ServiceRequestExecutor>();
    ASSERT_TRUE(executor_->Init(1, 1));
    StartService();
    InitStub();

    std::promise<void> entered;
    std::promise<void> release;
    auto ready = entered.get_future();
    auto gate = release.get_future().share();
    executor_->TrySubmit({[&entered, gate](ServiceRequestExecutor::CompletionToken) {
                              entered.set_value();
                              gate.wait_for(std::chrono::seconds(10));
                          },
                          [](ServiceRequestExecutor::CompletionToken) {}});
    ASSERT_EQ(std::future_status::ready, ready.wait_for(std::chrono::seconds(5)));
    ASSERT_EQ(ServiceRequestExecutor::SubmitResult::kAccepted,
              executor_->TrySubmit(
                  {[](ServiceRequestExecutor::CompletionToken) {}, [](ServiceRequestExecutor::CompletionToken) {}}));
    const auto result = stub_->GetClusterInfo("busy", "");
    release.set_value();
    EXPECT_EQ(ER_SERVICE_BUSY, result.first);
    EXPECT_EQ(1u, executor_->GetSnapshot().rejected);
    executor_->Drain();
    EXPECT_EQ(ER_SERVICE_INTERNAL_ERROR, stub_->GetClusterInfo("recovered", "").first);
}

TEST_F(GrpcStubTest, TestGetClusterInfoNoLeaderElector) {
    // Test-only scenario: MetaServiceImpl was created with leader_elector=nullptr.
    // GetClusterInfo should return SERVICE_NOT_READY which maps to ER_SERVICE_INTERNAL_ERROR.
    auto [ec, info] = stub_->GetClusterInfo("trace1", "");
    ASSERT_EQ(ER_SERVICE_INTERNAL_ERROR, ec);
}

TEST_F(GrpcStubTest, TestGetClusterInfoWithLeaderElector) {
    // Shut down the server created by SetUp (no leader elector).
    StopService();

    // Create a memory-based coordination backend and leader elector.
    auto backend = std::make_shared<CoordinationMemoryBackend>();
    StandardUri uri("memory://");
    ASSERT_EQ(EC_OK, backend->Init(uri));

    auto leader_elector = std::make_shared<LeaderElector>(backend, "test_lock", "node1", 1000, 10);
    leader_elector->SetBecomeLeaderHandler([]() {});
    leader_elector->SetNoLongerLeaderHandler([]() {});
    ASSERT_TRUE(leader_elector->Start());
    ASSERT_TRUE(WaitUntil([&]() { return leader_elector->IsLeader(); }, 5000, 50));

    // Write node endpoint info so GetClusterInfo can read it.
    NodeEndpointInfo node_info("node1", "127.0.0.1", 9001, 9002, 9003, 9004, "test_custom_info");
    ASSERT_EQ(EC_OK, leader_elector->SetSelfNodeInfo(node_info));

    // Recreate MetaServiceImpl with the leader elector.
    meta_service_impl_ = std::make_shared<MetaServiceImpl>(
        cache_manager_, metrics_reporter_, leader_elector, MetaServiceImpl::AccessLogOptions{});
    meta_service_ =
        std::make_shared<MetaServiceGRpc>(metrics_registry_, meta_service_impl_, registry_manager_, executor_);
    meta_service_->Init();

    // Restart gRPC server on the same port.
    grpc::ServerBuilder builder;
    std::string server_spec = "0.0.0.0:" + std::to_string(port_);
    builder.AddListeningPort(server_spec, grpc::InsecureServerCredentials());
    builder.RegisterService(meta_service_.get());
    ASSERT_TRUE(meta_service_->PrepareCompletionQueue(builder));
    rpc_server_ = builder.BuildAndStart();
    ASSERT_TRUE(rpc_server_ != nullptr);
    meta_service_->StartAccepting();

    // Reconnect stub.
    stub_ = std::make_shared<GrpcStub>(1, 5000);
    ASSERT_EQ(ER_OK, stub_->AddConnection("0.0.0.0:" + std::to_string(port_), 1000));

    // Call GetClusterInfo and verify.
    auto [ec, info] = stub_->GetClusterInfo("trace1", "");
    ASSERT_EQ(ER_OK, ec);
    EXPECT_EQ("node1", info.self_node_id);
    EXPECT_FALSE(info.leader_node_id.empty());
    EXPECT_EQ("127.0.0.1", info.leader_endpoint.host);
    EXPECT_EQ(9001, info.leader_endpoint.meta_rpc_port);
    EXPECT_EQ(9002, info.leader_endpoint.meta_http_port);
    EXPECT_EQ("test_custom_info", info.leader_endpoint.custom_info);

    // 使用未注册的 instance_id 调用 GetClusterInfo，应同样成功（fallback 到全局 collector）
    auto [ec2, info2] = stub_->GetClusterInfo("trace2", "not_registered_instance");
    ASSERT_EQ(ER_OK, ec2);
    EXPECT_EQ("node1", info2.self_node_id);
    EXPECT_FALSE(info2.leader_node_id.empty());

    leader_elector->Stop();
}

TEST(GrpcStubMetadataProtocolTest, SendsReplicaBackendAndHostArgumentsAndKeepsMissPositions) {
    class MetadataService final : public proto::meta::MetaService::Service {
    public:
        proto::meta::StartWriteCacheRequest write;
        proto::meta::GetCacheLocationsByBackendRequest backend;
        proto::meta::GetHostCacheStateRequest host;

        grpc::Status StartWriteCache(grpc::ServerContext *, const proto::meta::StartWriteCacheRequest *request,
                                     proto::meta::StartWriteCacheResponse *response) override {
            write = *request;
            response->mutable_header()->mutable_status()->set_code(proto::meta::OK);
            response->mutable_block_mask()->set_offset(request->block_keys_size());
            response->set_write_session_id("session");
            return grpc::Status::OK;
        }
        grpc::Status GetCacheLocationsByBackend(grpc::ServerContext *,
            const proto::meta::GetCacheLocationsByBackendRequest *request,
            proto::meta::GetCacheLocationsByBackendResponse *response) override {
            backend = *request;
            response->mutable_header()->mutable_status()->set_code(proto::meta::OK);
            response->add_key_locations();
            response->add_key_locations();
            auto *location = response->add_key_locations()->add_locations();
            location->set_cache_key_meta(std::string("d\0", 2));
            location->set_type(proto::meta::ST_NFS);
            location->set_spec_size(1);
            auto *spec = location->add_location_specs();
            spec->set_name("tp0");
            spec->set_uri("file://nfs/third?offset=0&size=64");
            return grpc::Status::OK;
        }
        grpc::Status GetCacheLocation(grpc::ServerContext *, const proto::meta::GetCacheLocationRequest *,
                                      proto::meta::GetCacheLocationResponse *response) override {
            response->mutable_header()->mutable_status()->set_code(proto::meta::OK);
            response->add_locations();
            auto *hit = response->add_locations();
            hit->set_cache_key_meta("prefill");
            hit->add_location_specs()->set_uri("file://nfs/block");
            return grpc::Status::OK;
        }
        grpc::Status GetHostCacheState(grpc::ServerContext *, const proto::meta::GetHostCacheStateRequest *request,
                                       proto::meta::GetHostCacheStateResponse *response) override {
            host = *request;
            response->mutable_header()->mutable_status()->set_code(proto::meta::OK);
            auto *match = response->add_hosts();
            match->set_host_ip_port("worker:9000");
            match->set_local(1);
            match->set_global(3);
            return grpc::Status::OK;
        }
    } service;
    grpc::ServerBuilder builder;
    int port = 0;
    builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
    builder.RegisterService(&service);
    auto server = builder.BuildAndStart();
    ASSERT_NE(nullptr, server);
    GrpcStub stub(0, 1000);
    ASSERT_EQ(ER_OK, stub.AddConnection("127.0.0.1:" + std::to_string(port), 1000));
    const std::vector<int64_t> keys{1, 2, 3};
    EXPECT_EQ(ER_OK, stub.StartWriteCache("write", "instance", keys, {}, {}, 600, 3).first);
    EXPECT_EQ(service.write.min_replica_count(), 3);
    EXPECT_FALSE(service.write.has_session_id());
    ASSERT_EQ(ER_OK,
              stub.StartWriteCache(
                      "with-session", "instance", keys, {}, {}, 600, 0, std::nullopt, {"D", "P", "D"}, "P", "writer-42")
                  .first);
    EXPECT_TRUE(service.write.has_session_id());
    EXPECT_EQ("writer-42", service.write.session_id());
    EXPECT_EQ("P", service.write.refresh_existing_key_meta());
    EXPECT_EQ(3, service.write.cache_key_metas_size());
    EXPECT_FALSE(service.write.has_storage_replica_requirement());
    const StorageReplicaRequirement requirement{StorageType::ST_TAIRMEMPOOL, 2};
    ASSERT_EQ(ER_OK, stub.StartWriteCache("target-write", "instance", keys, {}, {}, 600, 0, requirement).first);
    ASSERT_TRUE(service.write.has_storage_replica_requirement());
    EXPECT_EQ(0, service.write.min_replica_count());
    EXPECT_EQ(proto::meta::ST_TAIRMEMPOOL, service.write.storage_replica_requirement().storage_type());
    EXPECT_EQ(2, service.write.storage_replica_requirement().min_location_count());
    EXPECT_EQ(0, service.write.storage_replica_requirement().excluded_storage_types_size());
    const StorageReplicaRequirement excluded{
        StorageType::ST_UNSPECIFIED, 1, {StorageType::ST_EVENT_REPORT_L1P5, StorageType::ST_EVENT_REPORT_L2}};
    ASSERT_EQ(ER_OK, stub.StartWriteCache("exclude-write", "instance", keys, {}, {}, 600, 0, excluded).first);
    EXPECT_EQ(proto::meta::ST_UNSPECIFIED, service.write.storage_replica_requirement().storage_type());
    EXPECT_EQ(1, service.write.storage_replica_requirement().min_location_count());
    ASSERT_EQ(2, service.write.storage_replica_requirement().excluded_storage_types_size());
    EXPECT_EQ(proto::meta::ST_EVENT_REPORT_L1P5, service.write.storage_replica_requirement().excluded_storage_types(0));
    EXPECT_EQ(proto::meta::ST_EVENT_REPORT_L2, service.write.storage_replica_requirement().excluded_storage_types(1));
    for (const auto &invalid :
         std::vector<StorageReplicaRequirement>{{StorageType::ST_UNSPECIFIED, 1, {}},
                                                {StorageType::ST_UNSPECIFIED, 0, {StorageType::ST_EVENT_REPORT_L2}},
                                                {StorageType::ST_UNSPECIFIED, 1, {StorageType::ST_UNSPECIFIED}},
                                                {StorageType::ST_UNSPECIFIED, 1, {static_cast<StorageType>(263)}},
                                                {StorageType::ST_TAIRMEMPOOL, 1, {StorageType::ST_EVENT_REPORT_L2}}}) {
        EXPECT_EQ(ER_INVALID_PARAMS,
                  stub.StartWriteCache("invalid-exclude", "instance", keys, {}, {}, 600, 0, invalid).first);
    }
    EXPECT_EQ(ER_INVALID_PARAMS,
              stub.StartWriteCache("exclude-conflict", "instance", keys, {}, {}, 600, 1, excluded).first);
    for (int old_count : {1, 2}) {
        EXPECT_EQ(ER_INVALID_PARAMS,
                  stub.StartWriteCache("conflict", "instance", keys, {}, {}, 600, old_count, requirement).first);
    }
    for (const auto &invalid : std::vector<StorageReplicaRequirement>{{},
                                                                      {StorageType::ST_TAIRMEMPOOL, 0},
                                                                      {StorageType::ST_TAIRMEMPOOL, -1},
                                                                      {StorageType::ST_EVENT_REPORT_L1P5, 1},
                                                                      {StorageType::ST_EVENT_REPORT_L2, 1},
                                                                      {static_cast<StorageType>(263), 1}}) {
        EXPECT_EQ(ER_INVALID_PARAMS, stub.StartWriteCache("invalid", "instance", keys, {}, {}, 600, 0, invalid).first);
    }
    EXPECT_EQ(service.write.cache_key_metas_size(), 0);
    const std::vector<std::string> metas{"prefill", "", std::string("d\0", 2)};
    EXPECT_EQ(ER_INVALID_PARAMS, stub.StartWriteCache("bad", "instance", keys, {}, {}, 600, 0, std::nullopt, {"d"}).first);
    EXPECT_EQ(ER_OK, stub.StartWriteCache("write", "instance", keys, {}, {}, 600, 3, std::nullopt, metas).first);
    EXPECT_EQ(metas, std::vector<std::string>(service.write.cache_key_metas().begin(),
                                            service.write.cache_key_metas().end()));
    ASSERT_EQ(ER_OK, stub.StartWriteCache("target-meta", "instance", keys, {}, {}, 600, 0, requirement, metas).first);
    ASSERT_TRUE(service.write.has_storage_replica_requirement());
    EXPECT_EQ(proto::meta::ST_TAIRMEMPOOL, service.write.storage_replica_requirement().storage_type());
    EXPECT_EQ(2, service.write.storage_replica_requirement().min_location_count());
    EXPECT_EQ(metas, std::vector<std::string>(service.write.cache_key_metas().begin(),
                                            service.write.cache_key_metas().end()));
    EXPECT_EQ(8, proto::meta::StartWriteCacheRequest::kStorageReplicaRequirementFieldNumber);
    EXPECT_EQ(9, proto::meta::StartWriteCacheRequest::kCacheKeyMetasFieldNumber);
    EXPECT_EQ(10, proto::meta::StartWriteCacheRequest::kRefreshExistingKeyMetaFieldNumber);
    EXPECT_EQ(11, proto::meta::StartWriteCacheRequest::kRefreshSkippedKeyMetaFieldNumber);
    std::vector<std::string> match_metas{"stale"};
    const auto [match_ec, match] = stub.GetCacheLocation(
        "match", "instance", QueryType::QT_BATCH_GET, {1, 2}, {}, BlockMaskOffset{0}, 0, {}, &match_metas);
    ASSERT_EQ(ER_OK, match_ec);
    ASSERT_EQ(2u, match.size());
    EXPECT_EQ((std::vector<std::string>{"", "prefill"}), match_metas);
    std::vector<std::vector<std::string>> backend_metas{{"stale"}};
    const auto [location_ec, locations] = stub.GetCacheLocationsByBackend(
        "backend", "instance", keys, {}, BlockMaskOffset{1}, {},
        StorageType::ST_NFS, BackendSelectStrategy::LSS_WEIGHTED_RANDOM, &backend_metas);
    ASSERT_EQ(ER_OK, location_ec);
    ASSERT_EQ(3u, locations.size());
    EXPECT_EQ((std::vector<std::vector<std::string>>{{}, {}, {std::string("d\0", 2)}}), backend_metas);
    EXPECT_TRUE(locations[0].empty());
    EXPECT_TRUE(locations[1].empty());
    ASSERT_EQ(1u, locations[2].size());
    EXPECT_EQ(locations[2][0].type, StorageType::ST_NFS);
    ASSERT_EQ(1u, locations[2][0].location_specs.size());
    EXPECT_EQ(locations[2][0].location_specs[0].uri, "file://nfs/third?offset=0&size=64");
    EXPECT_EQ(service.backend.instance_id(), "instance");
    EXPECT_EQ(service.backend.query_type(), proto::meta::QT_BATCH_GET);
    EXPECT_EQ(service.backend.block_mask().offset(), 1);
    ASSERT_EQ(service.backend.backend_selectors_size(), 1);
    EXPECT_EQ(service.backend.backend_selectors(0).backend_type(), proto::meta::ST_NFS);
    const auto [host_ec, hosts] = stub.GetHostCacheState(
        "host", "instance", QueryType::QT_PREFIX_MATCH_WITH_MAMBA, keys, {"hbm"}, 2,
        {StorageType::ST_TAIRMEMPOOL, StorageType::ST_EVENT_REPORT_L2});
    ASSERT_EQ(ER_OK, host_ec);
    ASSERT_EQ(1u, hosts.size());
    EXPECT_EQ(hosts[0].host_ip_port, "worker:9000");
    EXPECT_EQ(hosts[0].local, 1);
    EXPECT_EQ(hosts[0].global, 3);
    EXPECT_EQ(service.host.query_type(), proto::meta::QT_PREFIX_MATCH_WITH_MAMBA);
    EXPECT_EQ(service.host.top_k_host_count(), 2);
    ASSERT_EQ(service.host.backend_types_size(), 2);
    EXPECT_EQ(service.host.backend_types(0), proto::meta::ST_TAIRMEMPOOL);
    EXPECT_EQ(service.host.backend_types(1), proto::meta::ST_EVENT_REPORT_L2);
    ASSERT_EQ(service.host.medium_size(), 1);
    EXPECT_EQ(service.host.medium(0), "hbm");
    server->Shutdown();
}

struct PoolTestService final : proto::meta::MetaService::Service {
    PoolTestService() {
        grpc::ServerBuilder builder;
        int port = 0;
        builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
        builder.RegisterService(this);
        server = builder.BuildAndStart();
        address = "127.0.0.1:" + std::to_string(port);
    }
    std::string address;
    std::mutex mutex;
    std::vector<std::string> match_peers, default_peers;
    std::unique_ptr<grpc::Server> server;

#define RECORD_RPC(method, response_type, calls)                                                                       \
    grpc::Status method(grpc::ServerContext *ctx, const proto::meta::method##Request *req,                             \
                        proto::meta::response_type *response) override {                                               \
        std::unique_lock lock(mutex);                                                                                  \
        calls.push_back(ctx->peer());                                                                                  \
        lock.unlock();                                                                                                 \
        if (req->trace_id() == "slow") {                                                                               \
            std::this_thread::sleep_for(std::chrono::milliseconds(600));                                               \
        }                                                                                                              \
        response->mutable_header()->mutable_status()->set_code(proto::meta::OK);                                       \
        return grpc::Status::OK;                                                                                       \
    }
    RECORD_RPC(GetCacheLocation, GetCacheLocationResponse, match_peers)
    RECORD_RPC(GetCacheLocationLen, GetCacheLocationLenResponse, match_peers)
    RECORD_RPC(GetCacheLocationsByBackend, GetCacheLocationsByBackendResponse, match_peers)
    RECORD_RPC(GetHostCacheState, GetHostCacheStateResponse, match_peers)
    RECORD_RPC(RegisterInstance, RegisterInstanceResponse, default_peers)
    RECORD_RPC(GetInstanceInfo, GetInstanceInfoResponse, default_peers)
    RECORD_RPC(GetCacheMeta, GetCacheMetaResponse, default_peers)
    RECORD_RPC(StartWriteCache, StartWriteCacheResponse, default_peers)
    RECORD_RPC(FinishWriteCache, CommonResponse, default_peers)
    RECORD_RPC(RemoveCache, CommonResponse, default_peers)
    RECORD_RPC(GetClusterInfo, GetClusterInfoResponse, default_peers)
#undef RECORD_RPC
};

static void CallMatchMethods(GrpcStub &stub, const std::string &trace_id, ClientErrorCode expected) {
    const auto query = QueryType::QT_PREFIX_MATCH;
    EXPECT_EQ(expected, stub.GetCacheLocation(trace_id, "i", query, {}, {}, {}, 0, {}).first);
    EXPECT_EQ(expected, stub.GetCacheLocationLen(trace_id, "i", query, {}, {}, 0).first);
    EXPECT_EQ(expected, stub.GetCacheLocationsByBackend(trace_id, "i", {}, {}, {}, {}, StorageType::ST_NFS, {}).first);
    EXPECT_EQ(expected, stub.GetHostCacheState(trace_id, "i", query, {}, {}, 1, {}).first);
}

TEST(GrpcStubPoolTest, PoolRoutingAndGlobalSubchannel) {
    PoolTestService service;
    GrpcStub stub, second;
    for (auto *client : {&stub, &second}) {
        ASSERT_EQ(ER_OK, client->AddConnection(service.address, 1000));
        ASSERT_EQ(ER_OK, client->GetClusterInfo("initial", "i").first);
    }
    stub.ExpandConnections(service.address, 1000, 2, 1);
    for (int round = 0; round < 2; ++round) {
        CallMatchMethods(stub, "match", ER_OK);
        EXPECT_EQ(ER_OK, stub.RegisterInstance("default", "group", "i", 16, {}, {}, {}).first);
        EXPECT_EQ(ER_OK, stub.GetInstanceInfo("default", "i").first);
        EXPECT_EQ(ER_OK, stub.GetCacheMeta("default", "i", {}, {}, {}, 0).first);
        EXPECT_EQ(ER_OK, stub.StartWriteCache("default", "i", {}, {}, {}, 60).first);
        EXPECT_EQ(ER_OK, stub.FinishWriteCache("default", "i", "session", {}, {}));
        EXPECT_EQ(ER_OK, stub.RemoveCache("default", "i", {}, {}, {}));
        EXPECT_EQ(ER_OK, stub.GetClusterInfo("default", "i").first);
    }
    service.server->Shutdown();
    const auto &match = service.match_peers;
    const auto &defaults = service.default_peers;
    ASSERT_EQ(8u, match.size());
    ASSERT_EQ(16u, defaults.size());
    EXPECT_EQ(defaults[0], defaults[1]);
    EXPECT_EQ(defaults[0], defaults[2]);
    EXPECT_EQ(4u, (std::set<std::string>{match[0], match[1], defaults[2], defaults[3]}).size());
    EXPECT_TRUE(std::equal(match.begin() + 2, match.end(), match.begin()));
    EXPECT_TRUE(std::equal(defaults.begin() + 4, defaults.end(), defaults.begin() + 2));
}

TEST(GrpcStubPoolTest, MillisecondDeadlineIsNotShortenedByServiceConfig) {
    for (uint32_t ms : {1u, 8u, 9u, 30u, 80u, 100u, 1030u}) {
        SCOPED_TRACE(ms);
        grpc::ClientContext context;
        const auto duration = gpr_time_from_millis(ms, GPR_TIMESPAN);
        const auto earliest = gpr_time_add(gpr_now(GPR_CLOCK_MONOTONIC), duration);
        GrpcStub::SetCallDeadline(context, ms);
        const auto latest = gpr_time_add(gpr_now(GPR_CLOCK_MONOTONIC), duration);
        EXPECT_GE(gpr_time_cmp(context.raw_deadline(), earliest), 0);
        EXPECT_LE(gpr_time_cmp(context.raw_deadline(), latest), 0);
    }

    for (bool split : {false, true}) {
        GrpcStub stub(3, 30, 1030);
        const auto args = stub.BuildChannelArguments(split);
        const auto raw = args.c_channel_args();
        std::string policy;
        for (size_t i = 0; i < raw.num_args; ++i) {
            if (std::string(raw.args[i].key) == GRPC_ARG_SERVICE_CONFIG) {
                ASSERT_EQ(GRPC_ARG_STRING, raw.args[i].type);
                policy = raw.args[i].value.string;
            }
        }
        EXPECT_NE(std::string::npos, policy.find("waitForReady"));
        EXPECT_NE(std::string::npos, policy.find("retryPolicy"));
        EXPECT_EQ(std::string::npos, policy.find(R"("timeout")"));
    }
}

TEST(GrpcStubPoolTest, MethodDeadlinesOnSplitAndSharedConnections) {
    for (bool split : {false, true}) {
        SCOPED_TRACE(split);
        PoolTestService service;
        GrpcStub stub(3, 200, 3000);
        ASSERT_EQ(ER_OK, stub.AddConnection(service.address, 1000));
        stub.ExpandConnections(service.address, 1000, split ? 1 : 0, 0);
        CallMatchMethods(stub, "slow", ER_INVALID_GRPCSTATUS);
        EXPECT_EQ(ER_OK, stub.StartWriteCache("slow", "i", {}, {}, {}, 60).first);
        service.server->Shutdown();
        const auto &peers = service.match_peers;
        ASSERT_EQ(4u, peers.size());
        ASSERT_EQ(1u, service.default_peers.size());
        EXPECT_EQ(split ? 0 : 4, std::count(peers.begin(), peers.end(), service.default_peers.front()));
    }

    PoolTestService service;
    GrpcStub short_timeout(5, 2, 3000), zero_timeout(3, 0);
    ASSERT_EQ(ER_OK, short_timeout.AddConnection(service.address, 1000));
    CallMatchMethods(short_timeout, "slow", ER_INVALID_GRPCSTATUS);
    EXPECT_EQ(100u, zero_timeout.default_call_timeout_);
    EXPECT_EQ(100u, zero_timeout.match_call_timeout_);
}

TEST(GrpcStubPoolTest, DisconnectedPoolFallbackAndIsolation) {
    PoolTestService primary, first, backup;
    ASSERT_TRUE(first.server && backup.server);
    GrpcStub stub(1, 200, 1000);
    ASSERT_EQ(ER_OK, stub.AddConnection(primary.address, 1000));
    stub.ExpandConnections(first.address, 1000, 1, 0);
    const auto deadline = [] { return std::chrono::system_clock::now() + std::chrono::seconds(5); };
    ASSERT_EQ(GRPC_CHANNEL_READY, stub.match_pool_.entries.at(0).channel->GetState(false));
    first.server->Shutdown();
    ASSERT_TRUE(stub.match_pool_.entries.front().channel->WaitForStateChange(GRPC_CHANNEL_READY, deadline()));
    CallMatchMethods(stub, "slow", ER_INVALID_GRPCSTATUS);

    stub.ExpandConnections(backup.address, 1000, 1, 0);
    CallMatchMethods(stub, "match", ER_OK);
    primary.server->Shutdown();
    EXPECT_EQ(4u, primary.match_peers.size());
    ASSERT_TRUE(stub.default_pool_.entries.front().channel->WaitForStateChange(GRPC_CHANNEL_READY, deadline()));
    CallMatchMethods(stub, "still-ready", ER_OK);
    EXPECT_EQ(ER_INVALID_GRPCSTATUS, stub.StartWriteCache("default", "i", {}, {}, {}, 60).first);
    backup.server->Shutdown();
    EXPECT_EQ(8u, backup.match_peers.size());
    EXPECT_TRUE(backup.default_peers.empty());
    stub.RemoveAllConnections();
    EXPECT_EQ(nullptr, stub.GetStub());
    EXPECT_EQ(nullptr, stub.GetMatchStub());
}
