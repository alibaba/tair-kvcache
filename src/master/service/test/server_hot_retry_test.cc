#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>

#include "src/master/common/loop_thread.h"
#include "src/master/common/request_context.h"
#include "src/master/common/unittest.h"
#include "src/master/config/cache_config.h"
#include "src/master/config/coordination_memory_backend.h"
#include "src/master/config/instance_group.h"
#include "src/master/config/instance_info.h"
#include "src/master/config/leader_elector.h"
#include "src/master/config/meta_cache_sizing.h"
#include "src/master/config/node_endpoint_info.h"
#include "src/master/config/registry_manager.h"
#include "src/master/config/registry_nacos_backend.h"
#include "src/master/manager/cache_manager.h"
#include "src/master/manager/schedule_plan_executor.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/meta_indexer_manager.h"
#include "src/master/meta/meta_rocks_backend.h"
#include "src/master/meta/metadata_replica_store.h"
#include "src/master/metrics/metrics_registry.h"
#include "src/master/service/admin_service_impl.h"
#include "src/master/service/meta_service_impl.h"
#include "src/master/service/replication/metadata_replication.h"
#include "src/master/service/replication/metadata_replication_codec.h"
#include "src/master/service/server.h"

namespace kv_cache_manager {
namespace {

class ActivationBackend : public CoordinationMemoryBackend {
public:
    bool SupportsDegradedTakeover() const override { return allow_degraded; }
    ErrorCode PreferReplicaCandidate(const std::string &,
                                     uint64_t epoch,
                                     uint32_t slot,
                                     const ReplicaMember &member,
                                     uint64_t applied,
                                     uint32_t,
                                     bool &preferred) override {
        preferred = epoch == roster.epoch && slot == 1 && member.owner == "candidate-B";
        observed_progress = applied;
        return EC_OK;
    }
    bool allow_degraded = false;
    uint64_t observed_progress = 0;
    ErrorCode ValidateEpochLease(const std::string &, const std::string &owner, uint64_t epoch) override {
        return owner == last_owner && epoch == last_epoch ? EC_OK : EC_MISMATCH;
    }
    ErrorCode GetReplicaReady(const std::string &, bool live_only, ReplicaReady &ready) override {
        if (live_only && roster.remaining_ttl_ms == 0) {
            return EC_NOENT;
        }
        ready = roster;
        return EC_OK;
    }
    ErrorCode PublishReplicaReady(const std::string &key,
                                  const std::string &owner,
                                  uint64_t epoch,
                                  const std::string &payload,
                                  const std::string &,
                                  const std::string &,
                                  const ReplicaActivation &activation) override {
        last_activation = activation;
        return PublishEpochReady(key, owner, epoch, payload);
    }
    ErrorCode GetLastEpochReady(const std::string &,
                                std::string &owner,
                                uint64_t &epoch,
                                std::string &payload,
                                std::string *standby = nullptr) override {
        if (standby) {
            *standby = selected_standby;
        }
        owner = last_owner;
        epoch = last_epoch;
        payload = last_payload;
        return EC_OK;
    }
    ErrorCode PublishEpochReady(const std::string &,
                                const std::string &owner,
                                uint64_t epoch,
                                const std::string &payload) override {
        ++publications;
        if (fail_publication && !persist_failed_publication) {
            return EC_TIMEOUT;
        }
        last_owner = owner;
        last_epoch = epoch;
        last_payload = payload;
        return fail_publication ? EC_TIMEOUT : EC_OK;
    }
    ErrorCode GetEpochReady(const std::string &,
                            std::string &owner,
                            uint64_t &epoch,
                            std::string &payload,
                            int64_t *ttl_ms = nullptr,
                            std::string *standby = nullptr) override {
        if (standby) {
            *standby = selected_standby;
        }
        if (ttl_ms) {
            *ttl_ms = 10000;
        }
        if (ready_readback) {
            owner = last_owner;
            epoch = last_epoch;
            payload = last_payload;
            return ready_readback(owner, epoch, payload);
        }
        return EC_TIMEOUT;
    }
    std::function<ErrorCode(std::string &, uint64_t &, std::string &)> ready_readback;
    ReplicaReady roster;
    ReplicaActivation last_activation;
    bool fail_publication = true;
    bool persist_failed_publication = false;
    int publications = 0;
    std::string selected_standby;
    std::string last_owner = "source-A";
    uint64_t last_epoch = 1;
    std::string last_payload = "history-A\nbaseline";
};

class ServerHotRetryTest : public testing::Test {
protected:
    void SetUp() override { SetUpHotCopy(true); }
    void SetUpHotCopy(bool adopt, bool multi = false) {
        static std::atomic<unsigned> next{0};
        const auto *tmp = std::getenv("TEST_TMPDIR");
        root_ =
            std::string(tmp ? tmp : "/tmp") + "/hot-retry-" + std::to_string(getpid()) + "-" + std::to_string(next++);
        std::ofstream(root_) << "no-disk";
        const std::string uri = "rocksdb://" + root_ + "?capacity=32&num_shard_bits=0&async_queue_count=1";
        std::unordered_map<std::string, std::string> settings{
            {"kvcm.meta_replication.enabled", "true"},
            {"kvcm.meta_replication.group_id", "column"},
            {"kvcm.meta_replication.baseline_id", "baseline"},
            {"kvcm.meta_replication.peer_endpoint", "127.0.0.1:1"},
            {"kvcm.meta_replication.replica_storage_uri", uri},
            {"kvcm.coordination.uri", "redis://127.0.0.1:6379"}};
        if (multi) {
            settings.erase("kvcm.meta_replication.peer_endpoint");
            settings["kvcm.meta_replication.members"] = "127.0.0.1:1,127.0.0.1:2,127.0.0.1:3,127.0.0.1:4";
            settings["kvcm.meta_replication.local_slot"] = "1";
            settings["kvcm.meta_replication.worker_count"] = "3";
            settings["kvcm.service.advertised_host"] = "127.0.0.1";
            settings["kvcm.service.rpc_port"] = "2";
        }
        server_ = std::make_unique<Server>();
        ASSERT_TRUE(server_->config_.Parse("", settings));
        server_->metrics_registry_ = std::make_shared<MetricsRegistry>();
        server_->registry_manager_ = std::make_shared<RegistryManager>("", server_->metrics_registry_);
        ASSERT_TRUE(server_->registry_manager_->Init());
        auto instance = std::make_shared<InstanceInfo>();
        instance->set_instance_id("hot-instance");
        instance->set_instance_group_name("group");
        instance->set_block_size(128);
        instance->set_location_spec_infos({LocationSpecInfo("tp0", 128)});
        auto storage = std::make_shared<MetaStorageBackendConfig>("cached");
        storage->SetMemoryPrimary(true);
        storage->SetStorageUri(uri + "&persistent_type=rocksdb&cache_type=local");
        auto indexer_config = std::make_shared<MetaIndexerConfig>(1000, 4, 16, storage);
        indexer_config->SetPersistMetaDataIntervalTimeMs(0);
        auto group = std::make_shared<InstanceGroup>();
        group->name_ = "group";
        group->cache_config_ = std::make_shared<CacheConfig>();
        group->cache_config_->meta_indexer_config_ = indexer_config;
        group->cache_config_->cache_prefer_strategy_ = CachePreferStrategy::CPS_PREFER_3FS;
        group->cache_config_->reclaim_strategy_ = std::make_shared<CacheReclaimStrategy>();
        group->set_cache_budget(std::make_shared<GroupCacheBudget>(MetaCacheSizing{32, 0}));
        instance->set_cache_budget(std::make_shared<MetaCacheBudget>(group->cache_budget()));
        auto &registry = *server_->registry_manager_;
        registry.instance_group_configs_["group"] = group;
        registry.instance_infos_["hot-instance"] = instance;
        registry.recover_complete_.store(true);
        ASSERT_EQ(EC_OK, registry.storage_->UpsertField("instance_group", "group", group->ToJsonString()));
        ASSERT_EQ(EC_OK, registry.storage_->UpsertField("instance", "hot-instance", "hot-instance"));
        ASSERT_EQ(EC_OK, registry.storage_->UpsertField("hot-instance", "hot-instance", instance->ToJsonString()));
        server_->cache_manager_ =
            std::make_shared<CacheManager>(server_->metrics_registry_, server_->registry_manager_);
        ASSERT_TRUE(server_->cache_manager_->Init());
        server_->cache_manager_->PauseReclaimer();
        backend_ = std::make_shared<ActivationBackend>();
        ASSERT_EQ(EC_OK, backend_->Init(StandardUri("memory://")));
        server_->coordination_backend_ = backend_;
        server_->replication_lock_key_ = "column-lock";
        server_->leader_elector_ = std::make_shared<LeaderElector>(backend_, "column-lock", "candidate-B", 10000, 100);
        server_->leader_elector_->EnableBootTimeLeaseClock();
        server_->meta_impl_ = std::make_shared<MetaServiceImpl>(
            server_->cache_manager_, nullptr, server_->leader_elector_, MetaServiceImpl::AccessLogOptions{});
        server_->admin_impl_ = std::make_shared<AdminServiceImpl>(server_->cache_manager_,
                                                                  nullptr,
                                                                  server_->metrics_registry_,
                                                                  server_->registry_manager_,
                                                                  server_->leader_elector_,
                                                                  false);
        server_->meta_impl_->DisableLeaderOnlyRequests();
        server_->admin_impl_->DisableLeaderOnlyRequests();
        ASSERT_TRUE(server_->InitMetadataReplication());
        origin_ = {"column", "source-A", "history-A", "hot-instance", "generation", "baseline", 1, 1, 1};
        origin_.local_copy_id = multi ? origin_.InitialStandbyIdForSlot(1) : origin_.InitialStandbyId();
        origin_.registration_fingerprint = MetaIndexerManager::RegistrationFingerprint(*instance, *indexer_config);
        ASSERT_EQ(EC_OK, server_->metadata_replica_store_->OpenInstance(origin_));
        ASSERT_EQ(EC_OK,
                  server_->metadata_replica_store_->ApplyBatch(
                      "hot-instance", 0, 1, {{MetadataMutationKind::kUpsert, 7, {{"BP#value", "retained-memory"}}}}));
        if (!adopt) {
            return;
        }
        ASSERT_EQ(EC_OK, server_->cache_manager_->AdoptHotReplica(*server_->metadata_replica_store_, {origin_}));
        server_->metadata_adopted_replica_ =
            std::make_shared<const Server::AdoptedReplica>(Server::AdoptedReplica{{origin_}, {}});
        server_->metadata_retry_adopted_.store(true);
        server_->metadata_bound_source_.store(true);
        server_->metadata_role_.store(Server::MetadataRole::kHotStandby);
    }
    void TearDown() override {
        server_.reset();
        std::error_code ignored;
        std::filesystem::remove_all(root_, ignored);
    }
    void SetPromotionLease(uint64_t epoch) {
        auto &elector = *server_->leader_elector_;
        std::lock_guard lock(elector.transition_mutex_);
        ++elector.lock_epoch_;
        elector.promotion_epoch_ = elector.lock_epoch_;
        elector.granted_epoch_ = epoch;
        elector.lock_acquired_.store(true);
        elector.lease_expiration_time_us_.store(elector.GetLeaseClockTimeUs() + 10000000);
        elector.role_state_.store(RoleState::PROMOTING);
    }
    void FailFirstActivation(uint64_t epoch = 2) {
        SetPromotionLease(epoch);
        ASSERT_FALSE(server_->PromoteMetadataPrimary());
        EXPECT_EQ(Server::MetadataRole::kNeedsRecovery, server_->metadata_role_.load());
        EXPECT_FALSE(server_->metadata_ever_served_.load());
        server_->OnNoLongerLeader();
        EXPECT_EQ(Server::MetadataRole::kHotStandby, server_->metadata_role_.load());
    }
    std::unique_ptr<Server> server_;
    std::shared_ptr<ActivationBackend> backend_;
    MetadataReplicationOrigin origin_;
    std::string root_;
};

class ServerHotStandbyTest : public ServerHotRetryTest {
protected:
    std::string old_session_;
    void SetUp() override { SetUpStandby(false); }
    void SetUpStandby(bool multi) {
        SetUpHotCopy(false, multi);
        ASSERT_FALSE(HasFatalFailure());
        backend_->ready_readback = [](auto &, auto &, auto &) { return EC_OK; };
        proto::replication::OpenSessionRequest request;
        metadata_replication_detail::EncodeOrigin(origin_, *request.mutable_origin());
        if (multi) {
            auto &roster = backend_->roster;
            roster.owner = backend_->last_owner;
            roster.epoch = backend_->last_epoch;
            roster.payload = backend_->last_payload;
            roster.topology = server_->config_.MetaReplicationTopologyId();
            roster.remaining_ttl_ms = 10000;
            roster.members[1] = {"candidate-B", origin_.local_copy_id, "revision-B"};
            roster.members[2] = {"candidate-C", origin_.InitialStandbyIdForSlot(2), "revision-C"};
            request.mutable_target()->set_slot(1);
            request.mutable_target()->set_topology_id(roster.topology);
        }
        proto::replication::OpenSessionResponse response;
        server_->metadata_replication_->OpenSession(request, response);
        ASSERT_EQ(proto::replication::OK, response.status().code());
        old_session_ = response.session_id();
        ASSERT_TRUE(server_->metadata_replication_->AwaitingSourceConfirmation());
        server_->RefreshMetadataRole();
        ASSERT_FALSE(server_->ReadReady());
        ASSERT_FALSE(server_->metadata_campaign_eligible_.load());
        server_->RefreshMetadataRecovery();
        ASSERT_FALSE(server_->metadata_recovery_attempt_active_.load());
        proto::replication::GetProgressRequest confirm;
        confirm.set_instance_id(origin_.instance_id);
        confirm.set_session_id(response.session_id());
        proto::replication::GetProgressResponse progress;
        server_->metadata_replication_->GetProgress(confirm, progress);
        ASSERT_EQ(proto::replication::OK, progress.status().code());
        ASSERT_FALSE(server_->metadata_replication_->AwaitingSourceConfirmation());
        server_->RefreshMetadataRole();
        ASSERT_TRUE(server_->metadata_campaign_eligible_.load());
        ASSERT_TRUE(server_->ValidateMetadataHandoff(origin_));
        ASSERT_TRUE(server_->ReadReady());
    }
};

class MultiStandbyHotRetryTest : public ServerHotStandbyTest {
protected:
    void SetUp() override {
        SetUpStandby(true);
        ASSERT_FALSE(HasFatalFailure());
        backend_->roster.remaining_ttl_ms = 0;
        barrier_ = server_->ReplicaMemoryBarrier({origin_});
        ASSERT_FALSE(barrier_.empty());
    }

    void PrepareFallback() {
        auto &roster = backend_->roster;
        auto &previous = roster.fallback.emplace();
        previous.owner = roster.owner;
        previous.epoch = roster.epoch;
        previous.history = origin_.history_id;
        previous.barrier = barrier_;
        previous.members[1] = roster.members[1];
        roster.members = {};
        roster.owner = "candidate-C";
        roster.primary_slot = 2;
        roster.epoch = 2;
        roster.payload = "history-C\nbaseline";
    }

    void PrepareLiveFallback() {
        PrepareFallback();
        backend_->allow_degraded = true;
        auto &roster = backend_->roster;
        roster.remaining_ttl_ms = 10000;
        roster.fallback->origins[1] = {origin_.source_id, origin_.leader_epoch, origin_.history_id};
        backend_->last_owner = roster.owner;
        backend_->last_epoch = roster.epoch;
        ASSERT_EQ(EC_OK, server_->leader_elector_->SetNodeInfo(
                             roster.owner, NodeEndpointInfo(roster.owner, "127.0.0.1", 3, 0, 0, 0)));
    }

    void ExpectRetainedMemory() {
        auto &store = *server_->metadata_replica_store_;
        std::vector<MetadataReplicationOrigin> copies;
        ASSERT_EQ(EC_OK, store.GetHotOrigins(copies));
        ASSERT_EQ(1u, copies.size());
        EXPECT_EQ(origin_.local_copy_id, copies.front().local_copy_id);
        CacheLocationMapVector locations;
        PropertyMapVector properties;
        ASSERT_EQ(EC_OK, store.Get(origin_.instance_id, {7}, locations, properties));
        ASSERT_EQ(1u, properties.size());
        EXPECT_EQ("retained-memory", properties.front().at("BP#value"));
    }

    void FailPublication() {
        FailFirstActivation(backend_->roster.epoch + 1);
        ASSERT_EQ(1, backend_->publications);
        ASSERT_EQ(barrier_, backend_->last_activation.barrier);
        ASSERT_TRUE(server_->ReplicaMemoryBarrier({origin_}).empty());
        server_->leader_elector_->lock_acquired_.store(false);
        server_->leader_elector_->role_state_.store(RoleState::FOLLOWER);
        server_->metadata_campaign_eligible_.store(false);
        backend_->fail_publication = false;
    }

    void RetryPublication() {
        server_->RefreshMetadataRecovery();
        server_->RefreshMetadataRole();
        ASSERT_TRUE(server_->metadata_campaign_eligible_.load());
        EXPECT_FALSE(server_->ReadReady());
        SetPromotionLease(backend_->roster.epoch + 2);
        ASSERT_TRUE(server_->PromoteMetadataPrimary());
        EXPECT_EQ(2, backend_->publications);
        EXPECT_EQ(barrier_, backend_->last_activation.barrier);
        EXPECT_EQ(backend_->roster.epoch, backend_->last_activation.previous_epoch);
        EXPECT_EQ(backend_->roster.fallback.has_value(), backend_->last_activation.use_fallback);
        EXPECT_EQ(origin_.local_copy_id, backend_->last_activation.copy_id);
        EXPECT_EQ("revision-B", backend_->last_activation.member_revision);
    }

    void PrepareUnregisteredReplacement() {
        auto &roster = backend_->roster;
        roster.remaining_ttl_ms = 10000;
        roster.members[1] = {};
        server_->config_.leader_elector_lease_ms_ = 1;
        server_->metadata_recovery_source_epoch_.store(roster.epoch);
        auto &store = *server_->metadata_replica_store_;
        ASSERT_TRUE(store.ParkForRecovery());
        // The fixture starts with a memory-only copy. Make the disk available for the new baseline.
        ASSERT_TRUE(std::filesystem::remove(root_));
        ASSERT_TRUE(std::filesystem::create_directory(root_));
        auto config = std::make_shared<MetaStorageBackendConfig>("rocksdb");
        config->SetStorageUri("rocksdb://" + root_ + "/source?async_queue_count=1");
        MetaRocksBackend source;
        ASSERT_EQ(EC_OK, source.Init(origin_.instance_id, config));
        ASSERT_EQ(EC_OK, source.Open());
        MetadataCheckpoint checkpoint;
        ASSERT_EQ(EC_OK, source.CreateCheckpoint(root_ + "/checkpoint", checkpoint));
        auto replacement = origin_;
        replacement.local_copy_id = "replacement-B";
        const auto &id = origin_.instance_id;
        ASSERT_EQ(EC_OK, store.BeginRecovery(replacement, {0}, "attempt"));
        ASSERT_EQ(EC_OK, store.LoadRecoveryBaseline(id, "attempt", &checkpoint));
        ASSERT_EQ(EC_OK,
                  store.ReceiveRecoveryBatch(
                      id, "attempt", 0, 1, {{MetadataMutationKind::kUpsert, 7, {{"BP#value", "replacement"}}}}));
        ASSERT_EQ(EC_OK, store.CompleteRecovery(id, "attempt", {1}));
        ASSERT_TRUE(server_->metadata_replication_->RebindReceiver({replacement}, [] { return true; }));
        ASSERT_FALSE(server_->ResolveParkedReplica(true));
    }

    std::string barrier_;
};

TEST_F(MultiStandbyHotRetryTest, LateRegistrationKeepsCompletedReplacementWhileSourceIsLive) {
    PrepareUnregisteredReplacement();
    ASSERT_FALSE(HasFatalFailure());
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    ASSERT_FALSE(server_->ResolveParkedReplica(true));
    ASSERT_TRUE(server_->metadata_replica_store_->HasParkedReplica());
    backend_->roster.members[1] = {"candidate-B", "replacement-B", "replacement-revision"};
    ASSERT_TRUE(server_->ResolveParkedReplica(true));
    EXPECT_FALSE(server_->metadata_replica_store_->HasParkedReplica());
    EXPECT_FALSE(server_->metadata_frozen_fallback_.load());
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ(EC_OK, server_->metadata_replica_store_->Get(origin_.instance_id, {7}, locations, properties));
    ASSERT_EQ(1u, properties.size());
    EXPECT_EQ("replacement", properties.front().at("BP#value"));
}

TEST_F(MultiStandbyHotRetryTest, ExpiredSourceRestoresUnregisteredFallback) {
    PrepareUnregisteredReplacement();
    ASSERT_FALSE(HasFatalFailure());
    backend_->roster.remaining_ttl_ms = 0;
    ASSERT_TRUE(server_->ResolveParkedReplica(true));
    EXPECT_FALSE(server_->metadata_replica_store_->HasParkedReplica());
    EXPECT_TRUE(server_->metadata_frozen_fallback_.load());
    ExpectRetainedMemory();
}

TEST_F(MultiStandbyHotRetryTest, CapacityOnlyRefreshPreservesHotMemoryAndReplicationIdentity) {
    auto &registry = *server_->registry_manager_;
    const auto current = registry.GetInstanceGroupConfig("group");
    InstanceGroup next;
    ASSERT_TRUE(next.FromJsonString(current->ToJsonString()));
    const auto index = next.cache_config()->meta_indexer_config();
    auto storage = index->GetMetaStorageBackendConfig();
    auto uri = storage->GetStorageUri();
    const auto start = uri.find("capacity=32");
    ASSERT_NE(std::string::npos, start);
    uri.replace(start, 11, "capacity=64");
    storage->SetStorageUri(uri);
    next.set_version(current->version() + 1);
    ASSERT_EQ(EC_OK, registry.storage_->UpsertField("instance_group", "group", next.ToJsonString()));
    backend_->roster.remaining_ttl_ms = 10000;
    registry.memory_limit_probe_ = []() -> std::optional<uint64_t> { return 48 * kCacheMiB; };
    ASSERT_FALSE(server_->RefreshRecoveryRegistry());
    server_->RefreshMetadataRole();
    EXPECT_FALSE(server_->metadata_campaign_eligible_.load());
    EXPECT_FALSE(server_->ValidateMetadataHandoff(origin_));
    EXPECT_EQ(current, registry.GetInstanceGroupConfig("group"));
    ExpectRetainedMemory();

    registry.memory_limit_probe_ = []() -> std::optional<uint64_t> { return 1024 * kCacheMiB; };
    ASSERT_TRUE(server_->RefreshRecoveryRegistry());
    server_->RefreshMetadataRole();
    EXPECT_TRUE(server_->metadata_campaign_eligible_.load());
    EXPECT_TRUE(server_->ValidateMetadataHandoff(origin_));
    const auto resized = registry.GetInstanceGroupConfig("group");
    EXPECT_EQ(next.ToJsonString(), resized->ToJsonString());
    EXPECT_EQ(current->cache_budget(), resized->cache_budget());
    EXPECT_EQ(64 * kCacheMiB, resized->cache_budget()->CapacityBytes());
    EXPECT_TRUE(server_->ValidateRecoverySource(origin_));
    EXPECT_EQ(EC_OK, server_->cache_manager_->ValidateHotReplica({origin_}, true));
    std::vector<MetadataReplicationOrigin> copies;
    ASSERT_EQ(EC_OK, server_->metadata_replica_store_->GetHotOrigins(copies));
    ASSERT_EQ(1u, copies.size());
    EXPECT_EQ(origin_.registration_fingerprint, copies.front().registration_fingerprint);
    EXPECT_EQ(barrier_, server_->ReplicaMemoryBarrier(copies));
    EXPECT_EQ(EC_MISMATCH, registry.RefreshReplicaGroupCapacities({{current->name(), current}}));

    RequestContext request("resize");
    const auto instance = registry.GetInstanceInfo(&request, "hot-instance");
    storage->SetStorageUri(uri + "&async_max_batch=99");
    EXPECT_NE(origin_.registration_fingerprint, MetaIndexerManager::RegistrationFingerprint(*instance, *index));
}

TEST_F(MultiStandbyHotRetryTest, PreparedRegistrationCannotSwitchDirectoriesOnOpenOrRetry) {
    auto &registry = *server_->registry_manager_;
    RequestContext request("prepared-directory");
    const auto current = registry.GetInstanceGroupConfig("group");
    ASSERT_EQ(EC_OK, registry.RegisterInstance(&request, "group", "new", 128, {}, {}, {}, 0, current));
    const auto instance = registry.GetInstanceInfo(&request, "new");
    ASSERT_TRUE(instance);
    InstanceGroup next;
    ASSERT_TRUE(next.FromJsonString(current->ToJsonString()));
    next.set_version(current->version() + 1);
    const auto storage = next.cache_config()->meta_indexer_config()->GetMetaStorageBackendConfig();
    const auto original = storage->GetStorageUri();
    storage->SetStorageUri("rocksdb:///different" + original.substr(original.find('?')));
    EXPECT_EQ(EC_MISMATCH, registry.UpdateInstanceGroup(&request, next, current->version()));
    registry.ReleaseFailedIndex(instance);
    EXPECT_EQ(EC_MISMATCH, registry.UpdateInstanceGroup(&request, next, current->version()));
    auto resized = original;
    resized.replace(resized.find("capacity=32"), 11, "capacity=64");
    storage->SetStorageUri(resized);
    ASSERT_EQ(EC_OK, registry.UpdateInstanceGroup(&request, next, current->version()));
    InstanceInfoConstPtr reopened;
    std::shared_ptr<const InstanceGroup> group;
    ASSERT_EQ(EC_OK, registry.PrepareIndexCreation(&request, "new", reopened, group));
    EXPECT_EQ(resized, group->cache_config()->meta_indexer_config()->GetMetaStorageBackendConfig()->GetStorageUri());
}

TEST_F(MultiStandbyHotRetryTest, HandoffToAnotherSlotKeepsInheritedMemoryWithoutGrantingLeadership) {
    PrepareLiveFallback();
    ASSERT_FALSE(HasFatalFailure());
    auto &roster = backend_->roster;
    roster.members[3] = {"candidate-D", "copy-D", "revision-D"};
    roster.handoff_version = 1;
    roster.handoff = CoordinationBackend::ReplicaHandoff{3, "pin", barrier_, 2000};
    server_->RefreshMetadataRole();
    server_->metadata_next_recovery_ = {};
    server_->RefreshMetadataRecovery();
    ExpectRetainedMemory();
    roster.remaining_ttl_ms = 0;
    server_->RefreshMetadataRole();
    EXPECT_FALSE(server_->metadata_campaign_eligible_.load());
    EXPECT_FALSE(server_->leader_elector_->campaign_enabled_.load());
    EXPECT_FALSE(server_->ReadReady());

    roster.handoff.reset();
    ++roster.handoff_version;
    server_->RefreshMetadataRole();
    EXPECT_TRUE(server_->metadata_campaign_eligible_.load());
    EXPECT_TRUE(server_->PreferMetadataCandidate());
}

TEST_F(MultiStandbyHotRetryTest, WindowGapBeforeRegistrationKeepsTheInheritedFallback) {
    PrepareLiveFallback();
    ASSERT_FALSE(HasFatalFailure());
    auto &roster = backend_->roster;
    server_->RefreshMetadataRole();
    server_->metadata_next_recovery_ = {};
    server_->RefreshMetadataRecovery();
    std::vector<MetadataReplicationOrigin> copies;
    ASSERT_EQ(EC_OK, server_->metadata_replica_store_->GetHotOrigins(copies));
    ASSERT_EQ(1u, copies.size());
    ASSERT_EQ(roster.epoch, copies.front().leader_epoch);
    proto::replication::OpenSessionRequest open;
    metadata_replication_detail::EncodeOrigin(copies.front(), *open.mutable_origin());
    open.mutable_target()->set_slot(1);
    open.mutable_target()->set_topology_id(roster.topology);
    open.set_requires_existing_baseline(true);
    proto::replication::OpenSessionResponse response;
    server_->metadata_replication_->OpenSession(open, response);
    ASSERT_EQ(proto::replication::OK, response.status().code());

    open.set_recovery_required(true);
    open.set_replica_process_id(response.replica_process_id());
    open.set_replica_session_id(response.session_id());
    proto::replication::OpenSessionResponse ack;
    server_->metadata_replication_->OpenSession(open, ack);
    ASSERT_EQ(proto::replication::OK, ack.status().code());
    server_->metadata_next_recovery_ = {};
    server_->RefreshMetadataRecovery();
    ExpectRetainedMemory();
    EXPECT_FALSE(server_->ReadReady());

    roster.remaining_ttl_ms = 0;
    server_->RefreshMetadataRole();
    // A prepare RPC may already be running. Let cancellation drain before the next election tick.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (server_->metadata_replication_->RecoveryRunning() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    ASSERT_FALSE(server_->metadata_replication_->RecoveryRunning());
    server_->RefreshMetadataRecovery();
    server_->RefreshMetadataRole();
    EXPECT_TRUE(server_->metadata_campaign_eligible_.load());
    EXPECT_TRUE(server_->PreferMetadataCandidate());
    EXPECT_EQ(1u, backend_->observed_progress);
}

TEST_F(MultiStandbyHotRetryTest, NacosFallbackRebindFencesOldPacketsAndRetainsEligibilityBeforeRegistration) {
    PrepareLiveFallback();
    ASSERT_FALSE(HasFatalFailure());
    auto &roster = backend_->roster;
    roster.fallback->barrier = "higher-position";
    server_->RefreshMetadataRole();
    server_->metadata_next_recovery_ = {};
    server_->RefreshMetadataRecovery();
    ASSERT_FALSE(server_->ReadReady());
    ASSERT_FALSE(server_->metadata_recovery_attempt_active_.load());
    auto &store = *server_->metadata_replica_store_;
    std::vector<MetadataReplicationOrigin> copies;
    ASSERT_EQ(EC_OK, store.GetHotOrigins(copies));
    ASSERT_EQ(1, copies.size());
    const auto &copy = copies.front();
    EXPECT_EQ(origin_.local_copy_id, copy.local_copy_id);
    ASSERT_EQ(roster.epoch, copy.leader_epoch);
    ASSERT_EQ("history-C", copy.history_id);
    ASSERT_EQ((std::vector<uint64_t>{0}), store.GetProgress(copy.instance_id).first);
    proto::replication::ApplyBatchRequest batch;
    batch.set_instance_id(copy.instance_id);
    batch.set_session_id(old_session_);
    batch.set_first_sequence(1);
    metadata_replication_detail::EncodeMutation({MetadataMutationKind::kUpsert, 8, {{"BP#value", "new"}}},
                                                *batch.add_mutations());
    proto::replication::ApplyBatchResponse rejected;
    server_->metadata_replication_->ApplyBatch(batch, rejected);
    EXPECT_EQ(proto::replication::STALE_SESSION, rejected.status().code());
    proto::replication::OpenSessionRequest open;
    metadata_replication_detail::EncodeOrigin(copy, *open.mutable_origin());
    open.mutable_target()->set_slot(1);
    open.mutable_target()->set_topology_id(roster.topology);
    proto::replication::OpenSessionResponse response;
    server_->metadata_replication_->OpenSession(open, response);
    ASSERT_EQ(proto::replication::OK, response.status().code());
    ASSERT_NE(response.session_id(), old_session_);
    batch.set_session_id(response.session_id());
    metadata_replication_detail::EncodeMutation({MetadataMutationKind::kUpsert, 9, {{"BP#value", "newer"}}},
                                                *batch.add_mutations());
    proto::replication::ApplyBatchResponse accepted;
    server_->metadata_replication_->ApplyBatch(batch, accepted);
    ASSERT_EQ(proto::replication::OK, accepted.status().code());
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ(EC_OK, store.Get(copy.instance_id, {7, 8, 9}, locations, properties));
    EXPECT_EQ("retained-memory", properties[0].at("BP#value"));
    EXPECT_EQ("new", properties[1].at("BP#value"));
    EXPECT_EQ("newer", properties[2].at("BP#value"));

    // C dies before registering the replacement. Rank against the original history only.
    roster.remaining_ttl_ms = 0;
    server_->RefreshMetadataRole();
    ASSERT_TRUE(server_->metadata_campaign_eligible_.load());
    EXPECT_TRUE(server_->PreferMetadataCandidate());
    EXPECT_EQ(1, backend_->observed_progress);
    roster.fallback->members[1].revision = "revoked";
    EXPECT_FALSE(server_->PreferMetadataCandidate());
}

TEST_F(MultiStandbyHotRetryTest, NacosFallbackPromotionAllowsLagButRequiresTheRegisteredOrigin) {
    PrepareFallback();
    auto &roster = backend_->roster;
    roster.epoch = 4;
    roster.fallback->origins[1] = {origin_.source_id, origin_.leader_epoch, origin_.history_id};
    roster.fallback->barrier = "different";
    EXPECT_FALSE(server_->MatchesReplicaFallback({origin_}, roster));
    backend_->allow_degraded = true;
    ASSERT_TRUE(server_->MatchesReplicaFallback({origin_}, roster));
    roster.fallback->origins[1].history = "wrong-history";
    EXPECT_FALSE(server_->MatchesReplicaFallback({origin_}, roster));
    roster.fallback->origins[1].history = origin_.history_id;
    server_->RefreshMetadataRole();
    ASSERT_TRUE(server_->metadata_campaign_eligible_.load());
    SetPromotionLease(5);
    backend_->fail_publication = false;
    ASSERT_TRUE(server_->PromoteMetadataPrimary());
    EXPECT_TRUE(backend_->last_activation.use_fallback);
    EXPECT_EQ(origin_.local_copy_id, backend_->last_activation.copy_id);
    EXPECT_EQ(barrier_, backend_->last_activation.barrier);
}

TEST_F(MultiStandbyHotRetryTest, RegisteredDegradedCopyCanReadAndAcceptHandoffUntilRevoked) {
    backend_->allow_degraded = true;
    backend_->roster.remaining_ttl_ms = 10000;
    backend_->roster.members[1].degraded = true;
    server_->RefreshMetadataRole();
    EXPECT_TRUE(server_->metadata_campaign_eligible_.load());
    EXPECT_TRUE(server_->ReadReady());
    EXPECT_TRUE(server_->ValidateMetadataHandoff(origin_));
    backend_->roster.members[1].copy_id = "replacement";
    server_->RefreshMetadataRole();
    EXPECT_FALSE(server_->metadata_campaign_eligible_.load());
    EXPECT_FALSE(server_->ReadReady());
    EXPECT_FALSE(server_->ValidateMetadataHandoff(origin_));
}

TEST_F(MultiStandbyHotRetryTest, RetryPreservesFrozenPositionsForTheNextTakeover) {
    FailPublication();
    ASSERT_FALSE(HasFatalFailure());
    RetryPublication();
}

TEST_F(MultiStandbyHotRetryTest, PinnedRetryMustStillMatchTheHandoffPositions) {
    backend_->roster.handoff = CoordinationBackend::ReplicaHandoff{1, "pin", barrier_, 15000};
    FailPublication();
    ASSERT_FALSE(HasFatalFailure());
    RetryPublication();
    EXPECT_EQ("pin", backend_->last_activation.handoff_id);
}

TEST_F(MultiStandbyHotRetryTest, FallbackRetryRetainsTheUnpublishedHotCopy) {
    PrepareFallback();
    FailPublication();
    ASSERT_FALSE(HasFatalFailure());
    RetryPublication();
}

TEST_F(MultiStandbyHotRetryTest, LaggingFallbackRetainsItsHotCopyAcrossPublicationFailure) {
    PrepareFallback();
    const auto prefix = barrier_.substr(0, barrier_.find(':') + 1);
    ASSERT_EQ(prefix + "1,;", barrier_);
    barrier_ = prefix + "99,;";
    backend_->roster.fallback->barrier = barrier_;
    server_->RefreshMetadataRole();
    ASSERT_TRUE(server_->metadata_campaign_eligible_.load());
    EXPECT_FALSE(server_->ReadReady());
    FailPublication();
    ASSERT_FALSE(HasFatalFailure());
    RetryPublication();
}

TEST_F(MultiStandbyHotRetryTest, FallbackRejectsUninheritedWritesAndDifferentInstanceOrLaneSets) {
    PrepareFallback();
    const auto prefix = barrier_.substr(0, barrier_.find(':') + 1);
    for (const auto &invalid : {prefix + "0,;", prefix + "2,1,;", prefix + "2,;ff:1,;", std::string("ff:2,;"),
                                prefix + "bogus,;"}) {
        backend_->roster.fallback->barrier = invalid;
        server_->RefreshMetadataRole();
        EXPECT_FALSE(server_->metadata_campaign_eligible_.load()) << invalid;
    }
}

TEST_F(MultiStandbyHotRetryTest, ChangedFallbackRevisionRevokesRetryBeforePublication) {
    PrepareFallback();
    FailPublication();
    ASSERT_FALSE(HasFatalFailure());
    backend_->roster.fallback->members[1].revision = "replacement";
    server_->RefreshMetadataRole();
    EXPECT_FALSE(server_->metadata_campaign_eligible_.load());
    SetPromotionLease(4);
    EXPECT_FALSE(server_->PromoteMetadataPrimary());
    EXPECT_EQ(1, backend_->publications);
    EXPECT_FALSE(server_->metadata_retry_adopted_.load());
}

TEST_F(MultiStandbyHotRetryTest, ChangedHandoffPositionsCannotBeReusedByAnAdoptedCandidate) {
    backend_->roster.handoff = CoordinationBackend::ReplicaHandoff{1, "pin", barrier_, 15000};
    FailPublication();
    ASSERT_FALSE(HasFatalFailure());
    backend_->roster.handoff->barrier = "new-positions";
    SetPromotionLease(3);
    EXPECT_FALSE(server_->PromoteMetadataPrimary());
    EXPECT_EQ(1, backend_->publications);
    EXPECT_FALSE(server_->ReadReady());
}

TEST_F(ServerHotStandbyTest, HealthChecksDoNotInterruptCampaignsOrHandoff) {
    server_->RefreshMetadataRecovery();
    EXPECT_TRUE(server_->ValidateMetadataHandoff(origin_));
    {
        std::lock_guard lock(server_->metadata_recovery_mutex_);
        std::async(std::launch::async, [this] { server_->RefreshMetadataRole(); }).get();
    }
    EXPECT_TRUE(server_->leader_elector_->campaign_enabled_.load());
    EXPECT_TRUE(server_->ValidateMetadataHandoff(origin_));
    EXPECT_TRUE(server_->ReadReady());
}

TEST_F(ServerHotStandbyTest, RecoveryWakesRoleMonitorAfterContention) {
    using namespace std::chrono_literals;
    auto first = std::make_shared<std::promise<void>>();
    auto retry = std::make_shared<std::promise<void>>();
    std::unique_lock lock(server_->metadata_recovery_mutex_);
    server_->metadata_read_generation_.store(0);
    server_->metadata_role_thread_ = LoopThread::CreateLoopThread(
        [server = server_.get(), first, retry, ticks = 0]() mutable {
            server->RefreshMetadataRole();
            if (++ticks == 1) {
                first->set_value();
            } else if (ticks == 2) {
                retry->set_value();
            }
        },
        60000000,
        "test-role");
    ASSERT_EQ(std::future_status::ready, first->get_future().wait_for(2s));
    EXPECT_FALSE(server_->ReadReady());
    lock.unlock();
    server_->RefreshMetadataRecovery();
    ASSERT_EQ(std::future_status::ready, retry->get_future().wait_for(2s));
    EXPECT_TRUE(server_->ReadReady());
}

TEST_F(ServerHotStandbyTest, ReadsUseLocalGrantAndNeverConferLeadership) {
    const MetricsTags tags{{"replication_group", "column"}};
    server_->ReportMetadataRole();
    EXPECT_EQ(1, server_->metrics_registry_->GetGauge("meta_replication.read_ready", tags).Get());
    EXPECT_EQ(0, server_->metrics_registry_->GetGauge("meta_replication.accepting_requests", tags).Get());
    int lookups = 0;
    backend_->ready_readback = [&](auto &, auto &, auto &) {
        ++lookups;
        return EC_TIMEOUT;
    };
    EXPECT_NE(0, server_->StandbyReadGeneration());
    EXPECT_TRUE(server_->ReadReady());
    EXPECT_FALSE(server_->meta_impl_->AcceptingLeaderRequests());
    EXPECT_EQ(0, lookups);
    server_->RefreshMetadataRole();
    EXPECT_EQ(1, lookups);
    EXPECT_FALSE(server_->ReadReady());
}

TEST_F(ServerHotStandbyTest, GrantExpiresLocallyAndReceiverRevocationClosesReadsImmediately) {
    server_->metadata_read_deadline_us_.store(server_->leader_elector_->GetLeaseClockTimeUs());
    EXPECT_FALSE(server_->ReadReady());
    EXPECT_TRUE(server_->metadata_campaign_eligible_.load());
    server_->RefreshMetadataRole();
    ASSERT_TRUE(server_->ReadReady());
    server_->metadata_replication_->RevokeReceiver();
    EXPECT_FALSE(server_->ReadReady());
}

TEST_F(ServerHotStandbyTest, ReplacementWithdrawsReadsEvenWhileRecoveryIsBusy) {
    backend_->selected_standby = "replacement-C";
    std::lock_guard lock(server_->metadata_recovery_mutex_);
    std::async(std::launch::async, [this] { server_->RefreshMetadataRole(); }).get();
    EXPECT_FALSE(server_->ReadReady());
}

TEST_F(ServerHotStandbyTest, PromotionClosesReadsBeforeTheNewLeaderIsReady) {
    SetPromotionLease(2);
    EXPECT_FALSE(server_->ReadReady());
}

TEST_F(ServerHotStandbyTest, FailedNacosRegistryClaimPreservesUnadoptedReplica) {
    // The in-memory elector has no bound Nacos lease, so claiming the registry must fail.
    server_->config_.registry_storage_uri_ = "nacos://127.0.0.1:8848";
    server_->registry_manager_->storage_ = std::make_unique<RegistryNacosBackend>();
    SetPromotionLease(2);
    ASSERT_FALSE(server_->PromoteMetadataPrimary());
    EXPECT_EQ(0, backend_->publications);
    EXPECT_FALSE(std::atomic_load(&server_->metadata_adopted_replica_));
    server_->OnNoLongerLeader();
    EXPECT_FALSE(server_->metadata_cleanup_required_.load());
    EXPECT_EQ(Server::MetadataRole::kHotStandby, server_->metadata_role_.load());
    EXPECT_FALSE(server_->ReadReady());
    server_->leader_elector_->lock_acquired_.store(false);
    server_->leader_elector_->role_state_.store(RoleState::FOLLOWER);
    server_->metadata_campaign_eligible_.store(false);
    server_->RefreshMetadataRole();
    EXPECT_TRUE(server_->metadata_campaign_eligible_.load());
}

TEST_F(ServerHotStandbyTest, UnselectedHealthyCopyStartsRecoveryRatherThanCampaigning) {
    backend_->selected_standby = "replacement-C";
    ASSERT_EQ(EC_OK,
              server_->leader_elector_->SetNodeInfo("source-A", NodeEndpointInfo("source-A", "127.0.0.1", 1, 0, 0, 0)));
    server_->RefreshMetadataRecovery();
    EXPECT_FALSE(server_->metadata_campaign_eligible_.load());
    EXPECT_FALSE(server_->leader_elector_->campaign_enabled_.load());
    EXPECT_TRUE(server_->metadata_recovery_attempt_active_.load());
    EXPECT_FALSE(server_->ValidateMetadataHandoff(origin_));
    EXPECT_FALSE(server_->ReadReady());
}

TEST_F(ServerHotRetryTest, LeaseGrantedDuringRecoveryProbeProtectsAdoptedRuntime) {
    backend_->selected_standby = "replacement-C";
    backend_->ready_readback = [this](auto &, auto &, auto &) {
        SetPromotionLease(2);
        return EC_OK;
    };
    server_->RefreshMetadataRecovery();
    EXPECT_TRUE(server_->metadata_retry_adopted_.load());
    EXPECT_FALSE(server_->metadata_cleanup_required_.load());
    EXPECT_EQ(2, server_->leader_elector_->CurrentLeaseEpoch());
    EXPECT_NE(nullptr, server_->cache_manager_->meta_indexer_manager()->GetMetaIndexer("hot-instance"));
}

TEST_F(ServerHotRetryTest, PausedAdmissionIsVisibleWhileTheServingLeaseIsStillValid) {
    SetPromotionLease(2);
    auto &elector = *server_->leader_elector_;
    elector.lease_epoch_snapshot_.store(2);
    elector.serving_epoch_.store(2);
    elector.role_state_.store(RoleState::LEADER);
    server_->metadata_role_.store(Server::MetadataRole::kServing);
    server_->meta_impl_->EnableLeaderOnlyRequests();
    const MetricsTags tags{{"replication_group", "column"}};
    for (bool paused : {false, true, false}) {
        server_->meta_impl_->PauseLeaderOnlyAdmission(paused);
        server_->ReportMetadataRole();
        EXPECT_EQ(!paused, server_->ReadReady());
        EXPECT_EQ(paused ? 0 : 1, server_->metrics_registry_->GetGauge("meta_replication.read_ready", tags).Get());
        EXPECT_EQ(2, server_->metrics_registry_->GetGauge("meta_replication.serving_epoch", tags).Get());
        EXPECT_EQ(paused ? 0 : 1,
                  server_->metrics_registry_->GetGauge("meta_replication.accepting_requests", tags).Get());
    }
}

TEST_F(ServerHotRetryTest, HandoffTimeoutLeavesActiveWorkerAuthorizedAndResumesQueue) {
    using namespace std::chrono_literals;
    SetPromotionLease(2);
    auto &elector = *server_->leader_elector_;
    elector.lease_epoch_snapshot_.store(2);
    elector.serving_epoch_.store(2);
    elector.role_state_.store(RoleState::LEADER);
    server_->config_.meta_handoff_timeout_ms_ = 100;
    auto executor = server_->cache_manager_->schedule_plan_executor();
    auto entered = std::make_shared<std::promise<void>>();
    auto active = entered->get_future();
    std::promise<void> release;
    auto resumed = release.get_future().share();
    ASSERT_TRUE(executor->SubmitTask([entered, resumed] {
        entered->set_value();
        resumed.wait();
    }));
    ASSERT_EQ(std::future_status::ready, active.wait_for(2s));
    std::string message;
    EXPECT_EQ(EC_TIMEOUT, server_->HandoffMetadataPrimary(message));
    EXPECT_NE(std::string::npos, message.find("active background tasks"));
    EXPECT_FALSE(server_->metadata_background_paused_->load());
    release.set_value();
    auto refreshed = std::make_shared<std::promise<void>>();
    auto done = refreshed->get_future();
    ASSERT_TRUE(executor->SubmitTask([refreshed] { refreshed->set_value(); }));
    EXPECT_EQ(std::future_status::ready, done.wait_for(2s));
}

TEST_F(ServerHotRetryTest, RecoveryDoesNotClearMemoryAfterAnUnreadyLeaseHasBeenAccepted) {
    const auto indexer = server_->cache_manager_->meta_indexer_manager()->GetMetaIndexer("hot-instance");
    server_->metadata_retry_adopted_.store(false);
    server_->metadata_cleanup_required_.store(true);
    SetPromotionLease(2);
    ASSERT_TRUE(server_->leader_elector_->IsLeader());
    ASSERT_EQ(0, server_->leader_elector_->ServingEpoch());
    server_->RefreshMetadataRecovery();
    EXPECT_EQ(indexer, server_->cache_manager_->meta_indexer_manager()->GetMetaIndexer("hot-instance"));
    EXPECT_TRUE(server_->metadata_cleanup_required_.load());
    EXPECT_EQ(2, server_->leader_elector_->CurrentLeaseEpoch());
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    RequestContext context("recovery-promotion-exclusion");
    ASSERT_EQ(EC_OK, indexer->Get(&context, {7}, locations, properties).ec);
    EXPECT_EQ("retained-memory", properties[0].at("BP#value"));
}

TEST_F(ServerHotRetryTest, UnservedCandidateRetriesWithTheSameLocalAndANewHistory) {
    auto indexer = server_->cache_manager_->meta_indexer_manager()->GetMetaIndexer("hot-instance");
    auto *local = indexer->backend_manager_->persistent_backend_.get();
    FailFirstActivation();
    ASSERT_FALSE(HasFatalFailure());
    const auto failed_history = server_->metadata_history_id_;
    backend_->fail_publication = false;
    SetPromotionLease(3);
    ASSERT_TRUE(server_->PromoteMetadataPrimary());
    EXPECT_NE(failed_history, server_->metadata_history_id_);
    EXPECT_EQ(2, backend_->publications);
    EXPECT_EQ(Server::MetadataRole::kServing, server_->metadata_role_.load());
    EXPECT_EQ(local, indexer->backend_manager_->persistent_backend_.get());
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    RequestContext context("retry-query");
    ASSERT_EQ(EC_OK, indexer->Get(&context, {7}, locations, properties).ec);
    EXPECT_EQ("retained-memory", properties[0].at("BP#value"));
}

TEST_F(ServerHotRetryTest, UnknownPublishedActivationCanBeRetriedWithoutLosingMemory) {
    backend_->persist_failed_publication = true;
    FailFirstActivation();
    ASSERT_FALSE(HasFatalFailure());
    ASSERT_EQ("candidate-B", backend_->last_owner);
    ASSERT_EQ(2, backend_->last_epoch);
    const auto previous_history = server_->metadata_history_id_;
    const auto previous_buffer = server_->metadata_replication_buffer_;
    backend_->fail_publication = false;
    SetPromotionLease(3);
    ASSERT_TRUE(server_->PromoteMetadataPrimary());
    EXPECT_NE(previous_history, server_->metadata_history_id_);
    EXPECT_NE(previous_buffer, server_->metadata_replication_buffer_);
    EXPECT_EQ(3, backend_->last_epoch);
}

TEST_F(ServerHotRetryTest, LostActivationReplyCanBeConfirmedWithoutRepeatingPromotion) {
    backend_->persist_failed_publication = true;
    backend_->ready_readback = [](auto &, auto &, auto &) { return EC_OK; };
    const auto indexer = server_->cache_manager_->meta_indexer_manager()->GetMetaIndexer("hot-instance");
    SetPromotionLease(2);
    ASSERT_TRUE(server_->PromoteMetadataPrimary());
    EXPECT_EQ(1, backend_->publications);
    EXPECT_EQ(Server::MetadataRole::kServing, server_->metadata_role_.load());
    EXPECT_TRUE(server_->meta_impl_->is_accepting_leader_only_requests_.load());
    EXPECT_TRUE(server_->admin_impl_->is_accepting_leader_only_requests_.load());
    EXPECT_EQ(indexer, server_->cache_manager_->meta_indexer_manager()->GetMetaIndexer("hot-instance"));
}

TEST_F(ServerHotRetryTest, LostActivationReplyCannotBeConfirmedByAnotherEpoch) {
    backend_->persist_failed_publication = true;
    backend_->ready_readback = [](auto &, auto &epoch, auto &) {
        ++epoch;
        return EC_OK;
    };
    SetPromotionLease(2);
    EXPECT_FALSE(server_->PromoteMetadataPrimary());
    EXPECT_EQ(Server::MetadataRole::kNeedsRecovery, server_->metadata_role_.load());
    EXPECT_FALSE(server_->meta_impl_->is_accepting_leader_only_requests_.load());
    EXPECT_FALSE(server_->admin_impl_->is_accepting_leader_only_requests_.load());
    EXPECT_FALSE(server_->meta_impl_->AcceptingLeaderRequests());
    EXPECT_FALSE(server_->admin_impl_->AcceptingLeaderRequests());
}

TEST_F(ServerHotRetryTest, LeaseExpiryDuringActivationReadbackKeepsRequestsClosed) {
    backend_->persist_failed_publication = true;
    backend_->ready_readback = [this](auto &, auto &, auto &) {
        server_->leader_elector_->lease_expiration_time_us_.store(0);
        return EC_OK;
    };
    SetPromotionLease(2);
    EXPECT_FALSE(server_->PromoteMetadataPrimary());
    EXPECT_EQ(Server::MetadataRole::kNeedsRecovery, server_->metadata_role_.load());
    EXPECT_FALSE(server_->meta_impl_->is_accepting_leader_only_requests_.load());
    EXPECT_FALSE(server_->admin_impl_->is_accepting_leader_only_requests_.load());
    EXPECT_FALSE(server_->meta_impl_->AcceptingLeaderRequests());
    EXPECT_FALSE(server_->admin_impl_->AcceptingLeaderRequests());
}

TEST_F(ServerHotRetryTest, InitialStandbyRequiresAnIdentifiedCopyEvenWhenNoReplacementIsRegistered) {
    EXPECT_TRUE(server_->IsSelectedCopy(origin_, "", true));
    EXPECT_FALSE(server_->IsSelectedCopy(origin_, "replacement-C", true));
    origin_.local_copy_id.clear();
    EXPECT_FALSE(server_->IsSelectedCopy(origin_, "", true));
    EXPECT_FALSE(server_->IsSelectedCopy(origin_, "", false));
    origin_.local_copy_id = origin_.source_id;
    EXPECT_TRUE(server_->IsSelectedCopy(origin_, "", true));
    EXPECT_FALSE(server_->IsSelectedCopy(origin_, "", false));
}

TEST_F(ServerHotRetryTest, ReplacementBeforeActivationDisqualifiesTheRetainedCandidate) {
    FailFirstActivation();
    ASSERT_FALSE(HasFatalFailure());
    backend_->selected_standby = "replacement-C";
    backend_->fail_publication = false;
    SetPromotionLease(3);
    EXPECT_FALSE(server_->PromoteMetadataPrimary());
    EXPECT_FALSE(server_->metadata_retry_adopted_.load());
    EXPECT_EQ(1, backend_->publications);
    server_->OnNoLongerLeader();
    EXPECT_EQ(Server::MetadataRole::kNeedsRecovery, server_->metadata_role_.load());
}

TEST_F(ServerHotRetryTest, AnotherActivatedHistoryDisqualifiesTheRetainedCandidate) {
    FailFirstActivation();
    ASSERT_FALSE(HasFatalFailure());
    backend_->last_owner = "other-primary";
    backend_->last_epoch = 3;
    backend_->last_payload = "other-history\nbaseline";
    backend_->fail_publication = false;
    SetPromotionLease(4);
    EXPECT_FALSE(server_->PromoteMetadataPrimary());
    EXPECT_FALSE(server_->metadata_retry_adopted_.load());
    EXPECT_EQ(1, backend_->publications);
    server_->OnNoLongerLeader();
    EXPECT_EQ(Server::MetadataRole::kNeedsRecovery, server_->metadata_role_.load());
}

} // namespace
} // namespace kv_cache_manager
