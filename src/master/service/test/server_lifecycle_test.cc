#include <string>

#include "src/master/common/unittest.h"
#include "src/master/config/leader_elector.h"
#include "src/master/config/registry_manager.h"
#include "src/master/manager/cache_manager.h"
#include "src/master/manager/cache_reclaimer.h"
#include "src/master/manager/schedule_plan_executor.h"
#include "src/master/manager/write_location_manager.h"
#include "src/master/service/kv_meta_service_impl.h"
#include "src/master/service/server.h"
#include "src/master/service/service_request_executor.h"

using namespace kv_cache_manager;

class ServerLifecycleTest : public TESTBASE {
protected:
    void TearDown() override {
        if (server_initialized_) {
            server_.Stop();
        }
    }

    bool StartRpcServer(bool enable_kv_meta) {
        ServerConfig config;
        if (!config.Parse("",
                          {{"kvcm.service.rpc_port", "0"},
                           {"kvcm.service.admin_rpc_port", "0"},
                           {"kvcm.kv_meta.enabled", enable_kv_meta ? "true" : "false"}}) ||
            !server_.Init(config)) {
            return false;
        }
        server_initialized_ = true;
        // Exercise the listener without starting background leader election.
        // The production Start() initializes its request executor first.
        server_.request_executor_ = std::make_shared<ServiceRequestExecutor>();
        return server_.request_executor_->Init(1, 8) && server_.StartRpcServer();
    }

    Server server_;
    bool server_initialized_ = false;
};

TEST_F(ServerLifecycleTest, KvMetaAndFixedBlockMetaSharePrimaryRpcListener) {
    ASSERT_TRUE(StartRpcServer(true));

    EXPECT_NE(nullptr, server_.rpc_server_);
    EXPECT_NE(nullptr, server_.meta_service_);
    EXPECT_NE(nullptr, server_.kv_meta_service_);
    EXPECT_EQ(nullptr, server_.admin_rpc_server_);
}

TEST_F(ServerLifecycleTest, DisabledKvMetaDoesNotAlterPrimaryMetaListener) {
    ASSERT_TRUE(StartRpcServer(false));

    EXPECT_NE(nullptr, server_.rpc_server_);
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
    server_initialized_ = true;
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
