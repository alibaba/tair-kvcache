#include <asio/ip/tcp.hpp>
#include <chrono>
#include <grpcpp/grpcpp.h>
#include <string>

#include "src/master/common/unittest.h"
#include "src/master/config/leader_elector.h"
#include "src/master/config/node_endpoint_info.h"
#include "src/master/config/registry_manager.h"
#include "src/master/manager/cache_manager.h"
#include "src/master/manager/cache_reclaimer.h"
#include "src/master/manager/schedule_plan_executor.h"
#include "src/master/manager/write_location_manager.h"
#include "src/master/protocol/protobuf/admin_service.grpc.pb.h"
#include "src/master/protocol/protobuf/meta_service.grpc.pb.h"
#include "src/master/service/kv_meta_service_impl.h"
#include "src/master/service/server.h"

using namespace kv_cache_manager;

class ServerLifecycleTest : public TESTBASE {
protected:
    void TearDown() override {
        if (rpc_) {
            server_.BeginShutdown();
            rpc_->Shutdown();
            rpc_->Wait();
        }
        server_.Stop();
        server_.Wait();
    }

    bool StartRpcServer(bool enable_kv_meta) {
        ServerConfig config;
        grpc::ServerBuilder builder;
        builder.SetMaxReceiveMessageSize(64);
        builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port_);
        if (!config.Parse("",
                          {{"kvcm.coordination.uri", "memory://"},
                           {"kvcm.service.worker_thread_num", "1"},
                           {"kvcm.service.grpc_cq_thread_num", "1"},
                           {"kvcm.service.admin_rpc_port", "12346"},
                           {"kvcm.service.http_port", "12347"},
                           {"kvcm.service.admin_http_port", "12348"},
                           {"kvcm.kv_meta.enabled", enable_kv_meta ? "true" : "false"}}) ||
            !server_.Init(config) || !server_.RegisterGrpcServices(builder)) {
            return false;
        }
        rpc_ = builder.BuildAndStart();
        return rpc_ && server_.SetBoundGrpcPorts(port_) && server_.Start();
    }

    // Keep leadership deterministic for the admission tests.
    struct TestServer : Server {
        bool StartElection() override { return true; }
    } server_;
    std::unique_ptr<grpc::Server> rpc_;
    int port_ = 0;
};

TEST(ServerStandaloneTest, InitAndStartProvideDefaultListeners) {
    ServerConfig config;
    ASSERT_TRUE(config.Parse("",
                             {{"kvcm.coordination.uri", "memory://"},
                              {"kvcm.service.worker_thread_num", "1"},
                              {"kvcm.service.grpc_cq_thread_num", "1"},
                              {"kvcm.service.io_thread_num", "1"}}));
    Server server;
    ASSERT_TRUE(server.Init(config));
    ASSERT_TRUE(server.Start());
    EXPECT_NE(nullptr, server.rpc_server_);
    EXPECT_EQ(nullptr, server.admin_rpc_server_);
    EXPECT_NE(nullptr, server.meta_http_service_);
    EXPECT_NE(nullptr, server.admin_http_service_);
    NodeEndpointInfo node;
    ASSERT_EQ(EC_OK, server.leader_elector_->GetSelfNodeInfo(node));
    EXPECT_GT(node.meta_rpc_port(), 0);
    EXPECT_EQ(node.meta_rpc_port(), node.admin_rpc_port());
    server.Stop();
    EXPECT_TRUE(server.Wait());
}

TEST_F(ServerLifecycleTest, KvMetaAndFixedBlockMetaSharePrimaryRpcListener) {
    ASSERT_TRUE(StartRpcServer(true));

    EXPECT_NE(nullptr, rpc_);
    EXPECT_NE(nullptr, server_.meta_service_);
    EXPECT_NE(nullptr, server_.kv_meta_service_);
}

TEST_F(ServerLifecycleTest, HostControlsTheSharedMetaAndAdminListener) {
    ASSERT_TRUE(StartRpcServer(false));
    ASSERT_GT(port_, 0);
    EXPECT_FALSE(server_.StartHttpServer());
    EXPECT_FALSE(server_.SetBoundGrpcPorts(port_));
    EXPECT_EQ(nullptr, server_.rpc_server_);
    EXPECT_EQ(nullptr, server_.admin_rpc_server_);
    EXPECT_EQ(nullptr, server_.meta_http_service_);
    EXPECT_EQ(nullptr, server_.admin_http_service_);

    auto channel = grpc::CreateChannel("127.0.0.1:" + std::to_string(port_), grpc::InsecureChannelCredentials());
    const auto deadline = std::chrono::system_clock::now() + std::chrono::seconds(5);
    grpc::ClientContext meta_context;
    meta_context.set_deadline(deadline);
    proto::meta::GetClusterInfoResponse info;
    EXPECT_TRUE(proto::meta::MetaService::NewStub(channel)->GetClusterInfo(&meta_context, {}, &info).ok());

    grpc::ClientContext oversized_context;
    oversized_context.set_deadline(deadline);
    proto::admin::CheckHealthRequest request;
    request.set_trace_id(std::string(128, 'x'));
    proto::admin::CheckHealthResponse health;
    auto admin = proto::admin::AdminService::NewStub(channel);
    EXPECT_EQ(grpc::StatusCode::RESOURCE_EXHAUSTED,
              admin->CheckHealth(&oversized_context, request, &health).error_code());

    ASSERT_TRUE(server_.leader_elector_->WorkLoop());
    grpc::ClientContext discovery_context;
    discovery_context.set_deadline(deadline);
    proto::admin::GetManagerClusterInfoResponse cluster;
    ASSERT_TRUE(admin->GetManagerClusterInfo(&discovery_context, {}, &cluster).ok());
    ASSERT_TRUE(cluster.has_leader_endpoint());
    EXPECT_EQ(port_, cluster.leader_endpoint().meta_rpc_port());
    EXPECT_EQ(port_, cluster.leader_endpoint().admin_rpc_port());
    EXPECT_EQ(0, cluster.leader_endpoint().meta_http_port());
    EXPECT_EQ(0, cluster.leader_endpoint().admin_http_port());

    // Revoking leadership must not shut down the host's listener.
    server_.BeginShutdown();
    grpc::ClientContext admin_context;
    admin_context.set_deadline(deadline);
    EXPECT_TRUE(admin->CheckHealth(&admin_context, {}, &health).ok());
}

TEST(ServerStandaloneTest, HostBindingConfiguredPortPublishesItWithoutSetBoundGrpcPorts) {
    asio::io_context io;
    for (int attempt = 0; attempt < 3; ++attempt) {
        asio::ip::tcp::acceptor reservation(io, {asio::ip::address_v4::loopback(), 0});
        const auto port = reservation.local_endpoint().port();
        ServerConfig config;
        ASSERT_TRUE(config.Parse("",
                                 {{"kvcm.coordination.uri", "memory://"},
                                  {"kvcm.service.worker_thread_num", "1"},
                                  {"kvcm.service.grpc_cq_thread_num", "1"},
                                  {"kvcm.service.rpc_port", std::to_string(port)}}));
        Server server;
        ASSERT_TRUE(server.Init(config));
        grpc::ServerBuilder builder;
        builder.AddListeningPort("127.0.0.1:" + std::to_string(port), grpc::InsecureServerCredentials());
        ASSERT_TRUE(server.RegisterGrpcServices(builder));
        // Hold the port until gRPC is ready to bind, retrying if another listener wins the race.
        reservation.close();
        auto host = builder.BuildAndStart();
        if (!host) {
            continue;
        }
        EXPECT_TRUE(server.Start());
        EXPECT_EQ(port, server.GetRpcListeningPort());
        NodeEndpointInfo node;
        EXPECT_EQ(EC_OK, server.leader_elector_->GetSelfNodeInfo(node));
        EXPECT_EQ(port, node.meta_rpc_port());
        server.BeginShutdown();
        host->Shutdown();
        server.Stop();
        host->Wait();
        server.Wait();
        return;
    }
    FAIL() << "Failed to bind the configured host port";
}

TEST_F(ServerLifecycleTest, AbandonedRegistrationDoesNotPublishPorts) {
    ServerConfig config;
    ASSERT_TRUE(config.Parse("",
                             {{"kvcm.coordination.uri", "memory://"},
                              {"kvcm.service.worker_thread_num", "1"},
                              {"kvcm.service.grpc_cq_thread_num", "1"}}));
    config.SetServicePorts(12345, 0, 12346, 0);
    grpc::ServerBuilder builder;
    ASSERT_TRUE(server_.Init(config));
    ASSERT_TRUE(server_.RegisterGrpcServices(builder));
    NodeEndpointInfo node;
    auto &elector = *server_.leader_elector_;
    EXPECT_EQ(EC_NOENT, elector.GetNodeInfo(elector.GetSelfNodeID(), node));
}

TEST_F(ServerLifecycleTest, HttpStartsOnlyOnceBetweenInitAndStart) {
    EXPECT_FALSE(server_.StartHttpServer());
    ServerConfig config;
    ASSERT_TRUE(config.Parse("", {{"kvcm.service.worker_thread_num", "1"}, {"kvcm.service.io_thread_num", "1"}}));
    ASSERT_TRUE(server_.Init(config));
    ASSERT_TRUE(server_.StartHttpServer());
    EXPECT_FALSE(server_.StartHttpServer());
}

TEST_F(ServerLifecycleTest, DisabledKvMetaDoesNotAlterPrimaryMetaListener) {
    ASSERT_TRUE(StartRpcServer(false));

    EXPECT_NE(nullptr, rpc_);
    EXPECT_NE(nullptr, server_.meta_service_);
    EXPECT_EQ(nullptr, server_.kv_meta_service_);
    EXPECT_EQ(nullptr, server_.kv_meta_manager_);
}

TEST_F(ServerLifecycleTest, LeadershipLossImmediatelyClosesKvMetaAdmission) {
    ASSERT_TRUE(StartRpcServer(true));
    server_.kv_meta_impl_->EnableLeaderOnlyRequests();
    ASSERT_TRUE(server_.kv_meta_impl_->is_accepting_leader_only_requests_.load());

    ASSERT_TRUE(server_.leader_elector_->leadership_lost_handler_);
    server_.leader_elector_->leadership_lost_handler_();

    EXPECT_FALSE(server_.kv_meta_impl_->is_accepting_leader_only_requests_.load());
}

TEST_F(ServerLifecycleTest, ServerInitPropagatesWriteLocationManagerShardConfig) {
    ServerConfig config;
    ASSERT_TRUE(config.Parse("",
                             {{"kvcm.service.rpc_port", "0"},
                              {"kvcm.service.admin_rpc_port", "0"},
                              {"kvcm.write_location_manager.session_shard_count", "37"},
                              {"kvcm.write_location_manager.location_shard_count", "100"}}));
    ASSERT_TRUE(server_.Init(config));
    ASSERT_NE(nullptr, server_.cache_manager_);
    ASSERT_NE(nullptr, server_.cache_manager_->write_location_manager_);
    EXPECT_EQ(64u, server_.cache_manager_->write_location_manager_->session_shard_count());
    EXPECT_EQ(128u, server_.cache_manager_->write_location_manager_->location_shard_count());

    // CacheManager::Init rejects out-of-range WriteLocationManager::Config directly.
    auto metrics = std::make_shared<MetricsRegistry>();
    auto registry = std::make_shared<RegistryManager>("", metrics);
    ASSERT_TRUE(registry->Init());
    CacheManager invalid_cm(metrics, registry);
    EXPECT_FALSE(
        invalid_cm.Init(8, 100, 1000, 1000, 100, 16, {}, 3, 4, 256, 128, {}, {}, WriteLocationManager::Config{0, 128}));
}

TEST_F(ServerLifecycleTest, LeadershipLossImmediatelyPausesDeleteAdmissionReclaimerAndWriteExpiration) {
    ASSERT_TRUE(StartRpcServer(false));
    server_.cache_manager_->ResumeReclaimer();
    const uint64_t gen_before = server_.cache_manager_->schedule_plan_executor()->Deletes().Generation();
    ASSERT_TRUE(server_.cache_manager_->schedule_plan_executor()->Deletes().Accepting(gen_before));
    ASSERT_FALSE(server_.cache_manager_->cache_reclaimer()->IsPaused());

    ASSERT_TRUE(server_.leader_elector_->leadership_lost_handler_);
    server_.leader_elector_->leadership_lost_handler_();

    EXPECT_FALSE(server_.cache_manager_->schedule_plan_executor()->Deletes().Accepting(gen_before));
    EXPECT_TRUE(server_.cache_manager_->cache_reclaimer()->IsPaused());
    {
        std::lock_guard lock(server_.cache_manager_->write_location_manager_->stop_mutex_);
        EXPECT_TRUE(server_.cache_manager_->write_location_manager_->expiration_paused_);
    }
}

TEST_F(ServerLifecycleTest, StaleOnBecomeLeaderAndDoRecoverOnceDoNotReopenPausedAdmissionOrExpiration) {
    ASSERT_TRUE(StartRpcServer(false));
    const uint64_t gen_paused = server_.cache_manager_->schedule_plan_executor()->Deletes().Generation();
    ASSERT_FALSE(server_.cache_manager_->schedule_plan_executor()->Deletes().Accepting(gen_paused));
    ASSERT_TRUE(server_.cache_manager_->cache_reclaimer()->IsPaused());
    {
        std::lock_guard lock(server_.cache_manager_->write_location_manager_->stop_mutex_);
        ASSERT_TRUE(server_.cache_manager_->write_location_manager_->expiration_paused_);
    }

    // Calling OnBecomeLeader() when no promotion is valid must not reopen admission,
    // reclaimer, or write expiration (RunIfCurrentPromotionValid returns false).
    EXPECT_FALSE(server_.OnBecomeLeader());
    EXPECT_FALSE(server_.cache_manager_->schedule_plan_executor()->Deletes().Accepting(gen_paused));
    EXPECT_TRUE(server_.cache_manager_->cache_reclaimer()->IsPaused());
    {
        std::lock_guard lock(server_.cache_manager_->write_location_manager_->stop_mutex_);
        EXPECT_TRUE(server_.cache_manager_->write_location_manager_->expiration_paused_);
    }

    // Background DoRecoverOnce() retries must never unpause write expiration or delete admission.
    EXPECT_EQ(EC_OK, server_.cache_manager_->DoRecoverOnce());
    EXPECT_FALSE(server_.cache_manager_->schedule_plan_executor()->Deletes().Accepting(gen_paused));
    EXPECT_TRUE(server_.cache_manager_->cache_reclaimer()->IsPaused());
    {
        std::lock_guard lock(server_.cache_manager_->write_location_manager_->stop_mutex_);
        EXPECT_TRUE(server_.cache_manager_->write_location_manager_->expiration_paused_);
    }
}
