#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <future>
#include <grpcpp/grpcpp.h>
#include <memory>
#include <optional>
#include <rocksdb/env.h>
#include <rocksdb/perf_context.h>
#include <thread>
#include <unistd.h>
#include <utility>

#include "src/master/common/unittest.h"
#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/meta/cache_location.h"
#include "src/master/meta/common.h"
#include "src/master/meta/meta_rocks_backend.h"
#include "src/master/meta/meta_storage_backend_manager.h"
#include "src/master/meta/metadata_replica_store.h"
#include "src/master/meta/metadata_replication.h"
#include "src/master/meta/utils.h"
#include "src/master/protocol/protobuf/metadata_replication.grpc.pb.h"
#include "src/master/service/replication/metadata_replication.h"
#include "src/master/service/replication/metadata_replication_codec.h"
#include "src/master/service/replication/metadata_replication_grpc.h"

namespace kv_cache_manager {
namespace {

namespace wire = proto::replication;
using namespace std::chrono_literals;

struct PromiseRelease {
    std::promise<void> &promise;
    ~PromiseRelease() {
        try {
            promise.set_value();
        } catch (...) {}
    }
};

template <typename Predicate>
bool WaitUntil(Predicate predicate) {
    const auto deadline = std::chrono::steady_clock::now() + 8s;
    while (std::chrono::steady_clock::now() < deadline) {
        if (predicate()) {
            return true;
        }
        std::this_thread::sleep_for(5ms);
    }
    return predicate();
}

// Hold the old RPC until the other worker reconnects and starts replaying the new session.
class ReconnectingPeer final : public wire::MetadataReplicationService::Service {
public:
    grpc::Status
    GetProgress(grpc::ServerContext *, const wire::GetProgressRequest *, wire::GetProgressResponse *response) override {
        response->mutable_status()->set_code(wire::OK);
        response->add_lanes()->set_lane_id(0);
        response->add_lanes()->set_lane_id(1);
        return grpc::Status::OK;
    }

    grpc::Status OpenSession(grpc::ServerContext *,
                             const wire::OpenSessionRequest *request,
                             wire::OpenSessionResponse *response) override {
        response->mutable_status()->set_code(wire::OK);
        response->set_session_id("reused-session");
        response->set_replica_process_id("peer");
        for (uint32_t lane = 0; lane < request->origin().lane_count(); ++lane) {
            response->add_lanes()->set_lane_id(lane);
        }
        ++opens;
        return grpc::Status::OK;
    }

    grpc::Status ApplyBatch(grpc::ServerContext *,
                            const wire::ApplyBatchRequest *request,
                            wire::ApplyBatchResponse *response) override {
        const auto call = ++applies;
        if (call == 1) {
            old_gate.wait();
            response->mutable_status()->set_code(wire::NEEDS_BOOTSTRAP);
        } else if (call == 2) {
            response->mutable_status()->set_code(wire::STALE_SESSION);
        } else {
            if (call == 3) {
                replay_gate.wait();
            }
            response->mutable_status()->set_code(wire::OK);
            auto *progress = response->mutable_progress();
            progress->set_lane_id(request->lane_id());
            progress->set_memory_sequence(request->first_sequence() + request->mutations_size() - 1);
            progress->set_durable_sequence(progress->memory_sequence());
        }
        return grpc::Status::OK;
    }

    std::atomic<unsigned> opens{0};
    std::atomic<unsigned> applies{0};
    std::promise<void> old_release;
    std::promise<void> replay_release;
    std::shared_future<void> old_gate = old_release.get_future().share();
    std::shared_future<void> replay_gate = replay_release.get_future().share();
};

class FanoutPeer final : public wire::MetadataReplicationService::Service {
public:
    explicit FanoutPeer(bool block) : block_(block) {}

    grpc::Status OpenSession(grpc::ServerContext *,
                             const wire::OpenSessionRequest *request,
                             wire::OpenSessionResponse *response) override {
        if (!available.load()) {
            ++unavailable_calls;
            return grpc::Status(grpc::StatusCode::UNAVAILABLE, "test peer is disconnected");
        }
        response->mutable_status()->set_code(wire::OK);
        if (request->has_target()) {
            *response->mutable_target() = request->target();
        }
        if (request->recovery_required()) {
            ++invalidations;
            return grpc::Status::OK;
        }
        response->set_session_id("fanout-session");
        response->set_replica_process_id("fanout-peer");
        ++opens;
        FillProgress(*response);
        return grpc::Status::OK;
    }

    grpc::Status ApplyBatch(grpc::ServerContext *context,
                            const wire::ApplyBatchRequest *request,
                            wire::ApplyBatchResponse *response) override {
        if (!available.load()) {
            ++unavailable_calls;
            return grpc::Status(grpc::StatusCode::UNAVAILABLE, "test peer is disconnected");
        }
        const auto lane = request->lane_id();
        ++lane_calls[lane];
        if (++applies <= exhausted_attempts.load()) {
            return grpc::Status(grpc::StatusCode::RESOURCE_EXHAUSTED, "no available worker");
        }
        if (block_) {
            while (gate_.wait_for(5ms) != std::future_status::ready) {
                if (context->IsCancelled()) {
                    ++cancelled;
                    return grpc::Status::CANCELLED;
                }
            }
        }
        const auto last = request->first_sequence() + request->mutations_size() - 1;
        memory[lane].store(last);
        response->mutable_status()->set_code(wire::OK);
        response->mutable_progress()->set_lane_id(lane);
        response->mutable_progress()->set_memory_sequence(last);
        return grpc::Status::OK;
    }

    grpc::Status GetProgress(grpc::ServerContext *,
                             const wire::GetProgressRequest *,
                             wire::GetProgressResponse *response) override {
        response->mutable_status()->set_code(wire::OK);
        FillProgress(*response);
        return grpc::Status::OK;
    }

    std::unique_ptr<grpc::Server> Listen(int &port) {
        grpc::ServerBuilder builder;
        builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
        builder.RegisterService(this);
        return builder.BuildAndStart();
    }

    std::array<std::atomic<uint64_t>, 2> memory{};
    std::array<std::atomic<unsigned>, 2> lane_calls{};
    std::atomic<unsigned> opens{0};
    std::atomic<unsigned> exhausted_attempts{0};
    std::atomic<unsigned> applies{0};
    std::atomic<unsigned> cancelled{0};
    std::atomic<unsigned> invalidations{0};
    std::atomic<bool> available{true};
    std::atomic<unsigned> unavailable_calls{0};
    std::promise<void> release;

private:
    template <typename Response> void FillProgress(Response &response) {
        for (uint32_t i = 0; i < memory.size(); ++i) {
            auto *progress = response.add_lanes();
            progress->set_lane_id(i);
            progress->set_memory_sequence(memory[i].load());
        }
    }

    bool block_;
    std::shared_future<void> gate_ = release.get_future().share();
};

class MetadataReplicationGRpcTest : public testing::Test {
public:
    static void SetUpTestSuite() {
        (void)rocksdb::get_perf_context();
        (void)rocksdb::Env::Default();
    }

protected:
    void SetUp() override {
        static std::atomic<unsigned> next{0};
        const auto *temporary = std::getenv("TEST_TMPDIR");
        root_ = std::string(temporary ? temporary : "/tmp") + "/replication-grpc-" + std::to_string(getpid()) + "-" +
                std::to_string(next++);
        origin_ = {"group", "source-process", "history", "instance", "generation", "baseline", 7, 2, 1};
        store_ =
            std::make_shared<MetadataReplicaStore>(MetadataReplicaStore::Options{"rocksdb://" + root_ + "/replica"});
        CreateReceiver();
        StartServer();
        auto config = std::make_shared<MetaStorageBackendConfig>("cached");
        config->SetMemoryPrimary(true);
        config->SetStorageUri("rocksdb://" + root_ + "/source?persistent_type=rocksdb&capacity=64&async_queue_count=2");
        source_ = std::make_unique<MetaStorageBackendManager>();
        ASSERT_EQ(EC_OK, source_->Init(origin_.instance_id, config));
        ASSERT_EQ(EC_OK, source_->Open());
        ASSERT_TRUE(WaitUntil(
            [this] { return source_->GetRecoverState() == MetaStorageBackendManager::RecoverState::kRunning; }));
        uint32_t lanes = 0;
        ASSERT_EQ(EC_OK, source_->PrepareReplicationBaseline(origin_.history_id, lanes));
        ASSERT_EQ(origin_.lane_count, lanes);
    }

    void CreateReceiver(std::optional<uint32_t> local_slot = std::nullopt) {
        MetadataReplicationController::Callbacks callbacks;
        callbacks.validate_source = [this](const auto &origin) {
            return origin.source_id == origin_.source_id && origin.leader_epoch == origin_.leader_epoch;
        };
        callbacks.validate_stream = [this](const auto &, bool confirmed) {
            return stream_authorized_.load() && (confirmed || !stream_only_.load());
        };
        callbacks.open_instance = [this](const auto &origin, const auto &admitted) {
            if (before_open_) {
                before_open_();
            }
            return store_->OpenInstance(origin, admitted);
        };
        callbacks.apply_batch = [this](const auto &instance, auto lane, auto sequence, auto mutations) {
            ++apply_calls_;
            if (before_apply_) {
                before_apply_();
            }
            return store_->ApplyBatch(instance, lane, sequence, std::move(mutations));
        };
        callbacks.get_progress = [this](const auto &instance) { return store_->GetProgress(instance); };
        callbacks.get_backup_status = [this](const auto &instance) { return store_->GetBackupStatus(instance); };
        callbacks.source_accepted = [this](const auto &origin) {
            store_->ConfirmInitialOrigin(origin);
            ++accepted_sources_;
        };
        callbacks.validate_handoff = [this](const auto &) {
            ++handoff_probes_;
            return handoff_eligible_.load();
        };
        MetadataReplicationController::Options options;
        options.group_id = origin_.group_id;
        options.baseline_id = origin_.baseline_id;
        options.local_slot = local_slot;
        if (local_slot) {
            options.topology_id = "test-topology";
        }
        receiver_ = std::make_unique<MetadataReplicationController>(options, std::move(callbacks));
    }

    void TearDown() override {
        if (sender_) {
            sender_->Stop();
        }
        if (source_) {
            source_->SetMutationObserver(nullptr);
            source_->Close();
        }
        if (receiver_) {
            receiver_->Stop();
        }
        StopServer();
        store_->Stop();
        std::error_code ignored;
        std::filesystem::remove_all(root_, ignored);
    }

    void StartServer(grpc::Service *peer = nullptr) {
        grpc::ServerBuilder builder;
        if (!peer) {
            adapter_ = std::make_unique<MetadataReplicationServiceGRpc>(*receiver_);
            peer = adapter_.get();
        }
        builder.AddListeningPort(port_ == 0 ? "127.0.0.1:0" : Endpoint(), grpc::InsecureServerCredentials(), &port_);
        builder.RegisterService(peer);
        server_ = builder.BuildAndStart();
        ASSERT_NE(nullptr, server_);
        ASSERT_GT(port_, 0);
    }

    void StopServer() {
        if (server_) {
            server_->Shutdown();
            server_->Wait();
            server_.reset();
            adapter_.reset();
        }
    }

    std::string Endpoint() const { return "127.0.0.1:" + std::to_string(port_); }

    void PrepareBuffer(size_t records = 1024) {
        buffer_ = std::make_shared<MetadataReplicationBuffer>(MetadataReplicationBuffer::Options{records, 4u << 20});
        ASSERT_EQ(EC_OK, buffer_->RegisterInstance(origin_.instance_id, origin_));
        ASSERT_EQ(EC_OK, source_->SetMutationObserver(buffer_));
    }

    void StartSender(int64_t rpc_timeout_ms = 100) {
        MetadataReplicationController::Options options;
        options.group_id = origin_.group_id;
        options.baseline_id = origin_.baseline_id;
        options.peer_endpoint = Endpoint();
        options.rpc_timeout_ms = rpc_timeout_ms;
        options.retry_interval_ms = 20;
        sender_ = std::make_unique<MetadataReplicationController>(options, MetadataReplicationController::Callbacks{});
        ASSERT_TRUE(sender_->StartSource({origin_.source_id, origin_.leader_epoch}, {{origin_, buffer_}}));
    }

    void StartFanoutSender(int first_port, int second_port, size_t workers) {
        MetadataReplicationBuffer::Options window;
        window.consumer_slots = 2;
        buffer_ = std::make_shared<MetadataReplicationBuffer>(window);
        ASSERT_EQ(EC_OK, buffer_->RegisterInstance(origin_.instance_id, origin_));
        MetadataReplicationController::Options options;
        options.group_id = origin_.group_id;
        options.baseline_id = origin_.baseline_id;
        options.source_peers = {{5, "127.0.0.1:" + std::to_string(first_port)},
                                {1, "127.0.0.1:" + std::to_string(second_port)}};
        options.local_slot = 0;
        options.topology_id = "test-topology";
        options.worker_count = workers;
        options.max_batch_records = 1;
        options.rpc_timeout_ms = 30000;
        options.recovery_work_directory = root_ + "/recovery";
        sender_ = std::make_unique<MetadataReplicationController>(options, MetadataReplicationController::Callbacks{});
        ASSERT_TRUE(sender_->StartSource({origin_.source_id, origin_.leader_epoch}, {{origin_, buffer_}}));
        ASSERT_TRUE(WaitUntil([&] {
            const auto streams = sender_->GetSnapshot();
            return streams.size() == 2 && streams[0].confirmed && streams[1].confirmed;
        }));
    }

    KeyType OtherLaneKey(KeyType key) const {
        KeyType other = key + 1;
        while (HashKey(other) % origin_.lane_count == HashKey(key) % origin_.lane_count) {
            ++other;
        }
        return other;
    }

    bool Streaming() {
        const auto streams = sender_->GetSnapshot();
        return streams.size() == 1 && streams[0].state == MetadataReplicationState::kStreaming;
    }

    void ConfirmSession(const std::string &session_id) {
        auto stub = wire::MetadataReplicationService::NewStub(
            grpc::CreateChannel(Endpoint(), grpc::InsecureChannelCredentials()));
        grpc::ClientContext context;
        wire::GetProgressRequest request;
        request.set_instance_id(origin_.instance_id);
        request.set_session_id(session_id);
        wire::GetProgressResponse response;
        ASSERT_TRUE(stub->GetProgress(&context, request, &response).ok());
        ASSERT_EQ(wire::OK, response.status().code());
    }

    bool CaughtUp() {
        if (!source_->SyncAll()) {
            return false;
        }
        const auto source = buffer_->Stats(origin_.instance_id);
        const auto progress = store_->GetProgress(origin_.instance_id);
        if (progress.first.size() != source.lanes.size() || progress.first.empty()) {
            return false;
        }
        for (const auto &lane : source.lanes) {
            if (progress.first[lane.lane_id] != lane.published_sequence ||
                progress.second[lane.lane_id] != lane.published_sequence) {
                return false;
            }
        }
        return true;
    }

    BatchMetaData Batch(KeyType key, std::vector<std::string> ids, std::string value) {
        BatchMetaData batch;
        batch.batch_keys = {key};
        batch.batch_indexs = {0};
        batch.batch_locations.resize(1);
        batch.batch_properties = {{{"BP#value", std::move(value)}}};
        for (const auto &id : ids) {
            auto location = std::make_shared<CacheLocation>();
            location->set_id(id);
            location->set_status(CLS_SERVING);
            location->set_type(DataStorageType::DATA_STORAGE_TYPE_HF3FS);
            location->set_spec_size(1);
            location->set_location_specs({LocationSpec("default", "file:///cache/" + id)});
            batch.batch_locations[0].emplace(id, std::move(location));
        }
        return batch;
    }

    wire::OpenSessionRequest OpenRequest() const {
        wire::OpenSessionRequest request;
        auto *origin = request.mutable_origin();
        origin->set_protocol_version(metadata_replication_detail::kReplicationProtocolVersion);
        origin->set_group_id(origin_.group_id);
        origin->set_source_id(origin_.source_id);
        origin->set_history_id(origin_.history_id);
        origin->set_instance_id(origin_.instance_id);
        origin->set_instance_generation(origin_.instance_generation);
        origin->set_baseline_id(origin_.baseline_id);
        origin->set_leader_epoch(origin_.leader_epoch);
        origin->set_lane_count(origin_.lane_count);
        origin->set_hash_version(origin_.hash_version);
        origin->set_registration_fingerprint(origin_.registration_fingerprint);
        return request;
    }

    wire::ApplyBatchRequest ApplyRequest(const std::string &session, KeyType key = 7, uint64_t sequence = 1) {
        wire::ApplyBatchRequest request;
        request.set_instance_id(origin_.instance_id);
        request.set_session_id(session);
        request.set_lane_id(HashKey(key) % origin_.lane_count);
        request.set_first_sequence(sequence);
        auto *mutation = request.add_mutations();
        mutation->set_kind(wire::Mutation::PUT);
        mutation->set_key(key);
        auto *field = mutation->add_fields();
        field->set_name("BP#value");
        field->set_value("replicated");
        return request;
    }

    std::string root_;
    MetadataReplicationOrigin origin_;
    int port_ = 0;
    std::atomic<unsigned> apply_calls_{0};
    std::atomic<unsigned> accepted_sources_{0};
    std::atomic<bool> stream_authorized_{true};
    std::atomic<bool> stream_only_{false};
    std::atomic<unsigned> handoff_probes_{0};
    std::atomic<bool> handoff_eligible_{false};
    std::function<void()> before_open_;
    std::function<void()> before_apply_;
    std::shared_ptr<MetadataReplicationBuffer> buffer_;
    std::shared_ptr<MetadataReplicaStore> store_;
    std::unique_ptr<MetaStorageBackendManager> source_;
    std::unique_ptr<MetadataReplicationController> receiver_;
    std::unique_ptr<MetadataReplicationController> sender_;
    std::unique_ptr<ReconnectingPeer> peer_;
    std::unique_ptr<MetadataReplicationServiceGRpc> adapter_;
    std::unique_ptr<grpc::Server> server_;
};

TEST_F(MetadataReplicationGRpcTest, MultiPeerOpenRejectsMissingOrWrongTargetBeforeOpeningTheReplica) {
    StopServer();
    CreateReceiver(5);
    StartServer();
    auto stub = wire::MetadataReplicationService::NewStub(
        grpc::CreateChannel(Endpoint(), grpc::InsecureChannelCredentials()));
    auto request = OpenRequest();
    auto opens = std::make_shared<std::atomic<int>>(0);
    before_open_ = [opens] { ++*opens; };
    const auto send = [&] {
        grpc::ClientContext context;
        context.set_deadline(std::chrono::system_clock::now() + 1s);
        wire::OpenSessionResponse response;
        EXPECT_TRUE(stub->OpenSession(&context, request, &response).ok());
        return response;
    };
    EXPECT_EQ(wire::NEEDS_BOOTSTRAP, send().status().code());
    request.mutable_target()->set_topology_id("test-topology");
    request.mutable_target()->set_slot(4);
    EXPECT_EQ(wire::NEEDS_BOOTSTRAP, send().status().code());
    request.mutable_target()->set_slot(5);
    request.mutable_target()->set_topology_id("other-topology");
    EXPECT_EQ(wire::NEEDS_BOOTSTRAP, send().status().code());
    EXPECT_EQ(0, opens->load());
    request.mutable_target()->set_topology_id("test-topology");
    const auto valid = send();
    ASSERT_EQ(wire::OK, valid.status().code());
    ASSERT_TRUE(valid.has_target());
    EXPECT_EQ(5, valid.target().slot());
    EXPECT_EQ("test-topology", valid.target().topology_id());
    ConfirmSession(valid.session_id());
    std::vector<MetadataReplicationOrigin> origins;
    ASSERT_EQ(EC_OK, store_->GetHotOrigins(origins));
    ASSERT_EQ(1, origins.size());
    EXPECT_EQ(origin_.InitialStandbyIdForSlot(5), origins.front().local_copy_id);
    EXPECT_NE(origin_.InitialStandbyIdForSlot(4), origins.front().local_copy_id);
    EXPECT_NE(origin_.InitialStandbyId(), origins.front().local_copy_id);
    before_open_ = {};
}

TEST_F(MetadataReplicationGRpcTest, TwoMemberTopologyReplicatesToTheOnlyStandbyBySlot) {
    StopServer();
    CreateReceiver(0);
    StartServer();
    MetadataReplicationBuffer::Options window;
    window.consumer_slots = 1;
    buffer_ = std::make_shared<MetadataReplicationBuffer>(window);
    ASSERT_EQ(EC_OK, buffer_->RegisterInstance(origin_.instance_id, origin_));
    MetadataReplicationController::Options options;
    options.group_id = origin_.group_id;
    options.baseline_id = origin_.baseline_id;
    options.source_peers = {{0, Endpoint()}};
    options.local_slot = 1;
    options.topology_id = "test-topology";
    options.worker_count = 1;
    sender_ = std::make_unique<MetadataReplicationController>(options, MetadataReplicationController::Callbacks{});
    ASSERT_TRUE(sender_->StartSource({origin_.source_id, origin_.leader_epoch}, {{origin_, buffer_}}));
    ASSERT_TRUE(WaitUntil([this] { return Streaming(); }));
    buffer_->OnMutations(origin_.instance_id, {{MetadataMutationKind::kPut, 7, {{"BP#value", "replicated"}}}});
    ASSERT_TRUE(WaitUntil([this] {
        const auto memory = store_->GetProgress(origin_.instance_id).first;
        return memory.size() == origin_.lane_count && memory[HashKey(7) % origin_.lane_count] == 1 &&
               buffer_->Stats().buffered_records == 0;
    }));
}

TEST_F(MetadataReplicationGRpcTest, TransientExhaustionRetriesOnlyTheRejectedBatch) {
    FanoutPeer transient(false), persistent(false);
    transient.exhausted_attempts = 1;
    persistent.exhausted_attempts = 2;
    int first_port = 0, second_port = 0;
    const auto first_server = transient.Listen(first_port);
    const auto second_server = persistent.Listen(second_port);
    ASSERT_NE(nullptr, first_server);
    ASSERT_NE(nullptr, second_server);
    ASSERT_NO_FATAL_FAILURE(StartFanoutSender(first_port, second_port, 2));

    const KeyType key = 7;
    const auto lane = HashKey(key) % origin_.lane_count;
    buffer_->OnMutations(origin_.instance_id, {{MetadataMutationKind::kPut, key, {{"BP#value", "value"}}}});
    ASSERT_TRUE(WaitUntil([&] { return transient.memory[lane] == 1 && persistent.memory[lane] == 1; }));
    ASSERT_TRUE(WaitUntil([&] { return buffer_->Stats().buffered_records == 0; }));
    EXPECT_EQ(2, transient.applies.load());
    EXPECT_EQ(1, transient.opens.load());
    EXPECT_EQ(3, persistent.applies.load());
    EXPECT_EQ(2, persistent.opens.load());
    sender_->Stop();
}

TEST_F(MetadataReplicationGRpcTest, SpareWorkerSendsIndependentLanesWithoutStarvingAnotherPeer) {
    FanoutPeer slow(true), fast(false);
    int slow_port = 0, fast_port = 0;
    const auto slow_server = slow.Listen(slow_port);
    const auto fast_server = fast.Listen(fast_port);
    PromiseRelease release{slow.release};
    ASSERT_NE(nullptr, slow_server);
    ASSERT_NE(nullptr, fast_server);
    ASSERT_NO_FATAL_FAILURE(StartFanoutSender(slow_port, fast_port, 3));

    const KeyType key = 7;
    const auto lane = HashKey(key) % origin_.lane_count;
    const auto publish = [&](KeyType k) {
        buffer_->OnMutations(origin_.instance_id, {{MetadataMutationKind::kPut, k, {{"BP#value", "value"}}}});
    };
    publish(key);
    ASSERT_TRUE(WaitUntil([&] { return slow.applies.load() == 1; }));
    publish(OtherLaneKey(key));
    ASSERT_TRUE(WaitUntil([&] { return slow.applies.load() == 2; }));
    // The two blocked RPCs must not overlap either lane or consume the fast peer's worker.
    publish(key);
    publish(key);
    ASSERT_TRUE(WaitUntil([&] { return fast.memory[lane] == 3 && fast.memory[1 - lane] == 1; }));
    EXPECT_EQ(1, slow.lane_calls[0].load());
    EXPECT_EQ(1, slow.lane_calls[1].load());
    EXPECT_EQ(4, buffer_->Stats().buffered_records);
    slow.release.set_value();
    ASSERT_TRUE(WaitUntil([&] { return buffer_->Stats().buffered_records == 0; }));
    EXPECT_EQ(3, slow.memory[lane].load());
    EXPECT_EQ(1, slow.memory[1 - lane].load());
    EXPECT_EQ(4, slow.applies.load());
    EXPECT_EQ(0, slow.invalidations.load());
    sender_->Stop();
}

TEST_F(MetadataReplicationGRpcTest, RecoveryCancelsEveryParallelCallOnlyForTheSelectedPeer) {
    FanoutPeer target(true), healthy(true);
    int target_port = 0, healthy_port = 0;
    const auto target_server = target.Listen(target_port);
    const auto healthy_server = healthy.Listen(healthy_port);
    PromiseRelease release_target{target.release}, release_healthy{healthy.release};
    ASSERT_NE(nullptr, target_server);
    ASSERT_NE(nullptr, healthy_server);
    ASSERT_NO_FATAL_FAILURE(StartFanoutSender(target_port, healthy_port, 4));
    MetadataReplicationController::RecoveryCallbacks callbacks;
    callbacks.validate_primary = [](const auto &) { return true; };
    sender_->SetRecoveryCallbacks(std::move(callbacks));
    buffer_->OnMutations(origin_.instance_id,
                         {{MetadataMutationKind::kPut, 7, {{"BP#value", "a"}}},
                          {MetadataMutationKind::kPut, OtherLaneKey(7), {{"BP#value", "b"}}}});
    ASSERT_TRUE(WaitUntil([&] { return target.applies == 2 && healthy.applies == 2; }));

    wire::PrepareRecoveryRequest request;
    request.set_group_id(origin_.group_id);
    request.set_baseline_id(origin_.baseline_id);
    request.set_receiver_endpoint("127.0.0.1:" + std::to_string(target_port));
    request.set_receiver_process_id("new-process");
    request.set_request_id("recover-target");
    request.mutable_target()->set_topology_id("test-topology");
    request.mutable_target()->set_slot(5);
    wire::PrepareRecoveryResponse response;
    MetadataReplicationServiceGRpc service(*sender_);
    ASSERT_TRUE(service.PrepareRecoveryV2(nullptr, &request, &response).ok());
    ASSERT_EQ(wire::OK, response.status().code());
    ASSERT_TRUE(WaitUntil([&] { return target.cancelled == 2; }));
    healthy.release.set_value();
    ASSERT_TRUE(WaitUntil([&] {
        const auto streams = sender_->GetSnapshot();
        return streams[0].state == MetadataReplicationState::kRecovering &&
               streams[1].memory == std::vector<uint64_t>{1, 1};
    }));
    EXPECT_EQ(0, healthy.cancelled.load());
    EXPECT_EQ(2, healthy.applies.load());
    sender_->Stop();
}

TEST_F(MetadataReplicationGRpcTest, ThreeSourceTargetsContinueWhenOnePeerFallsBehindTheWindow) {
    StopServer();
    CreateReceiver(5);
    StartServer();
    FanoutPeer slow(true), fast(false);
    int slow_port = 0, fast_port = 0;
    const auto slow_server = slow.Listen(slow_port);
    const auto fast_server = fast.Listen(fast_port);
    PromiseRelease release{slow.release};
    ASSERT_NE(nullptr, slow_server);
    ASSERT_NE(nullptr, fast_server);
    const auto slow_endpoint = "127.0.0.1:" + std::to_string(slow_port);
    const auto fast_endpoint = "127.0.0.1:" + std::to_string(fast_port);

    MetadataReplicationBuffer::Options window;
    window.max_records = 2;
    window.consumer_slots = 3;
    buffer_ = std::make_shared<MetadataReplicationBuffer>(window);
    ASSERT_EQ(EC_OK, buffer_->RegisterInstance(origin_.instance_id, origin_));
    MetadataReplicationController::Options options;
    options.group_id = origin_.group_id;
    options.baseline_id = origin_.baseline_id;
    options.source_peers = {{5, Endpoint()}, {2, slow_endpoint}, {3, fast_endpoint}};
    options.local_slot = 4;
    options.topology_id = "test-topology";
    options.worker_count = 3;
    options.rpc_timeout_ms = 10000;
    options.retry_interval_ms = 10;
    sender_ = std::make_unique<MetadataReplicationController>(options, MetadataReplicationController::Callbacks{});
    ASSERT_TRUE(sender_->StartSource({origin_.source_id, origin_.leader_epoch}, {{origin_, buffer_}}));
    ASSERT_EQ(EC_UNIMPLEMENTED, [&] {
        MetadataReplicationController::HandoffTarget target;
        return sender_->CaptureHandoffTarget(origin_.leader_epoch, target);
    }());
    ASSERT_TRUE(WaitUntil([&] {
        const auto streams = sender_->GetSnapshot();
        return streams.size() == 3 && std::all_of(streams.begin(), streams.end(), [](const auto &stream) {
            return stream.state == MetadataReplicationState::kStreaming;
        });
    }));

    const KeyType key = 7;
    const auto lane = HashKey(key) % origin_.lane_count;
    const auto publish = [&](int value) {
        buffer_->OnMutations(origin_.instance_id,
                             {{MetadataMutationKind::kPut, key, {{"BP#value", std::to_string(value)}}}});
    };
    const auto healthy_caught_up = [&](uint64_t sequence) {
        const auto streams = sender_->GetSnapshot();
        return std::count_if(streams.begin(), streams.end(), [&](const auto &stream) {
            return stream.peer_endpoint != slow_endpoint && stream.memory[lane] == sequence;
        }) == 2;
    };
    publish(1);
    ASSERT_TRUE(WaitUntil([&] { return slow.applies.load() == 1 && healthy_caught_up(1); }));
    EXPECT_EQ(1, buffer_->Stats().buffered_records);
    publish(2);
    ASSERT_TRUE(WaitUntil([&] { return healthy_caught_up(2); }));
    publish(3);
    ASSERT_TRUE(WaitUntil([&] { return healthy_caught_up(3); }));
    EXPECT_EQ(0, slow.memory[lane].load());
    EXPECT_EQ(3, fast.memory[lane].load());
    EXPECT_LE(buffer_->Stats().buffered_records, window.max_records);

    slow.release.set_value();
    ASSERT_TRUE(WaitUntil([&] { return slow.invalidations.load() > 0; }));
    publish(4);
    ASSERT_TRUE(WaitUntil([&] { return healthy_caught_up(4); }));
    EXPECT_EQ(1, slow.applies.load());
    const auto streams = sender_->GetSnapshot();
    EXPECT_TRUE(std::any_of(streams.begin(), streams.end(), [&](const auto &stream) {
        return stream.peer_endpoint == slow_endpoint && stream.state == MetadataReplicationState::kNeedsBootstrap;
    }));

    fast.available.store(false);
    publish(5);
    ASSERT_TRUE(WaitUntil([&] {
        const auto memory = store_->GetProgress(origin_.instance_id).first;
        return memory.size() == origin_.lane_count && memory[lane] == 5 && fast.unavailable_calls.load() > 0;
    }));
    EXPECT_EQ(4, fast.memory[lane].load());
    EXPECT_EQ(1, buffer_->Stats().buffered_records);
    fast.available.store(true);
    ASSERT_TRUE(WaitUntil([&] { return healthy_caught_up(5); }));
    EXPECT_EQ(0, buffer_->Stats().buffered_records);
    EXPECT_EQ(0, fast.invalidations.load());

    MetadataReplicationController::HandoffTarget target;
    EXPECT_EQ(EC_NOENT, sender_->CaptureHandoffTarget(origin_.leader_epoch, target, 2));
    ASSERT_EQ(EC_OK, sender_->CaptureHandoffTarget(origin_.leader_epoch, target, 5));
    EXPECT_EQ(5, target.PeerSlot());
    EXPECT_FALSE(target.PeerProcessId().empty());
    EXPECT_EQ(origin_.InitialStandbyIdForSlot(5), target.ReplicaCopyId());
    const auto positions = target.PublishedPositions();
    ASSERT_EQ(1, positions.size());
    EXPECT_EQ(origin_.instance_id, positions.front().first);
    ASSERT_EQ(origin_.lane_count, positions.front().second.size());
    EXPECT_EQ(5, positions.front().second[lane]);
    EXPECT_EQ(EC_NOENT, sender_->CheckHandoffTarget(target));
    handoff_eligible_.store(true);
    ASSERT_TRUE(WaitUntil([&] { return sender_->CheckHandoffTarget(target) == EC_OK; }));
    publish(6);
    EXPECT_EQ(EC_MISMATCH, sender_->CheckHandoffTarget(target));
    sender_->CancelHandoffTarget(target);
    sender_->Stop();
}

TEST_F(MetadataReplicationGRpcTest, CapturedChangesReachReplicaMemoryAndDurableStorage) {
    PrepareBuffer();
    StartSender();
    ASSERT_TRUE(WaitUntil([this] { return Streaming(); }));
    auto put = Batch(7, {"a", "b"}, "initial");
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), source_->Put(nullptr, put));
    ASSERT_TRUE(WaitUntil([this] { return CaughtUp(); }));
    auto upsert = Batch(7, {"c"}, "updated");
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), source_->Upsert(nullptr, upsert));
    int32_t reclaimed = 0;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), source_->Delete(nullptr, {7}, {{"a"}}, reclaimed));
    ASSERT_EQ(0, reclaimed);
    ASSERT_TRUE(WaitUntil([this] { return CaughtUp(); }));
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ(EC_OK, store_->Get("instance", {7}, locations, properties));
    ASSERT_EQ(1u, locations.size());
    EXPECT_EQ(0u, locations[0].count("a"));
    EXPECT_EQ(1u, locations[0].count("b"));
    EXPECT_EQ(1u, locations[0].count("c"));
    EXPECT_EQ("updated", properties[0].at("BP#value"));
    auto only_location = Batch(11, {"only"}, "removed-with-key");
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), source_->Put(nullptr, only_location));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), source_->Delete(nullptr, {11}, {{"only"}}, reclaimed));
    ASSERT_EQ(1, reclaimed);
    ASSERT_TRUE(WaitUntil([this] { return CaughtUp(); }));
    EXPECT_EQ(EC_NOENT, store_->Get("instance", {11}, locations, properties));
    sender_->Stop();
    receiver_->Stop();
    StopServer();
    store_->Stop();
    MetaRocksBackend disk;
    auto config = std::make_shared<MetaStorageBackendConfig>("rocksdb");
    config->SetStorageUri("rocksdb://" + root_ + "/replica?async_queue_count=2");
    ASSERT_EQ(EC_OK, disk.Init("instance", config));
    ASSERT_EQ(EC_OK, disk.Open());
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), disk.Get(nullptr, {7}, locations, properties));
    EXPECT_EQ(0u, locations[0].count("a"));
    EXPECT_EQ(1u, locations[0].count("c"));
    EXPECT_EQ("updated", properties[0].at("BP#value"));
    EXPECT_EQ((std::vector<ErrorCode>{EC_NOENT}), disk.Get(nullptr, {11}, locations, properties));
    std::string history;
    uint64_t position = 0;
    ASSERT_EQ(EC_OK, disk.GetReplicationProgress(HashKey(7) % 2, history, position));
    EXPECT_EQ(origin_.history_id, history);
    EXPECT_EQ(buffer_->Stats("instance").lanes[HashKey(7) % 2].published_sequence, position);
    EXPECT_EQ(EC_OK, disk.Close());
}

TEST_F(MetadataReplicationGRpcTest, HandoffRequiresFreshEligibilityEvenAtEmptyPosition) {
    PrepareBuffer();
    StartSender();
    MetadataReplicationController::HandoffTarget target;
    ASSERT_TRUE(WaitUntil([&] { return sender_->CaptureHandoffTarget(origin_.leader_epoch, target) == EC_OK; }));
    EXPECT_EQ(EC_NOENT, sender_->CheckHandoffTarget(target));
    ASSERT_TRUE(WaitUntil([&] { return handoff_probes_.load() > 0; }));
    EXPECT_EQ(EC_NOENT, sender_->CheckHandoffTarget(target));
    handoff_eligible_.store(true);
    ASSERT_TRUE(WaitUntil([&] { return sender_->CheckHandoffTarget(target) == EC_OK; }));

    // A late publisher invalidates the captured position even after a positive probe.
    buffer_->OnMutations(origin_.instance_id, {{MetadataMutationKind::kPut, 7, {{"BP#value", "late"}}}});
    EXPECT_EQ(EC_MISMATCH, sender_->CheckHandoffTarget(target));
    sender_->CancelHandoffTarget(target);
    EXPECT_EQ(EC_MISMATCH, sender_->CheckHandoffTarget(target));
}

TEST_F(MetadataReplicationGRpcTest, ReceiverRevocationRejectsOldSessionsAndNewHandshakes) {
    auto stub =
        wire::MetadataReplicationService::NewStub(grpc::CreateChannel(Endpoint(), grpc::InsecureChannelCredentials()));
    grpc::ClientContext open_context;
    wire::OpenSessionResponse opened;
    ASSERT_TRUE(stub->OpenSession(&open_context, OpenRequest(), &opened).ok());
    ASSERT_EQ(wire::OK, opened.status().code());
    EXPECT_FALSE(receiver_->HasRecentReceiverContact());
    ConfirmSession(opened.session_id());
    EXPECT_TRUE(receiver_->HasHealthyReceiverStreams());
    EXPECT_TRUE(receiver_->HasRecentReceiverContact());
    EXPECT_NE(0, receiver_->ReceiverReadGeneration());
    receiver_->RevokeReceiver();
    EXPECT_EQ(0, receiver_->ReceiverReadGeneration());
    EXPECT_FALSE(receiver_->HasRecentReceiverContact());
    receiver_->FreezeReceiver();

    grpc::ClientContext apply_context;
    wire::ApplyBatchResponse applied;
    ASSERT_TRUE(stub->ApplyBatch(&apply_context, ApplyRequest(opened.session_id()), &applied).ok());
    EXPECT_EQ(wire::NOT_READY, applied.status().code());
    EXPECT_EQ(0, apply_calls_.load());

    grpc::ClientContext retry_context;
    wire::OpenSessionResponse retried;
    ASSERT_TRUE(stub->OpenSession(&retry_context, OpenRequest(), &retried).ok());
    EXPECT_EQ(wire::NOT_READY, retried.status().code());
    EXPECT_EQ(1, accepted_sources_.load());
}

TEST_F(MetadataReplicationGRpcTest, ReceiverSequenceGapDisqualifiesHotPromotion) {
    auto stub =
        wire::MetadataReplicationService::NewStub(grpc::CreateChannel(Endpoint(), grpc::InsecureChannelCredentials()));
    grpc::ClientContext open_context;
    wire::OpenSessionResponse opened;
    ASSERT_TRUE(stub->OpenSession(&open_context, OpenRequest(), &opened).ok());
    ASSERT_EQ(wire::OK, opened.status().code());
    ConfirmSession(opened.session_id());
    ASSERT_TRUE(receiver_->HasHealthyReceiverStreams());
    const auto before_gap = receiver_->ReceiverReadGeneration();
    grpc::ClientContext apply_context;
    wire::ApplyBatchResponse applied;
    ASSERT_TRUE(stub->ApplyBatch(&apply_context, ApplyRequest(opened.session_id(), 7, 2), &applied).ok());
    EXPECT_EQ(wire::NEEDS_BOOTSTRAP, applied.status().code());
    EXPECT_NE(before_gap, receiver_->ReceiverReadGeneration());
    EXPECT_FALSE(receiver_->HasRecentReceiverContact());
    receiver_->FreezeReceiver();
    EXPECT_FALSE(receiver_->HasHealthyReceiverStreams());
    EXPECT_EQ(0, apply_calls_.load());
}

TEST_F(MetadataReplicationGRpcTest, HealthyReceiverSnapshotSurvivesAnotherSlowHandshakeAndRevocation) {
    auto stub =
        wire::MetadataReplicationService::NewStub(grpc::CreateChannel(Endpoint(), grpc::InsecureChannelCredentials()));
    grpc::ClientContext open_context;
    wire::OpenSessionResponse opened;
    ASSERT_TRUE(stub->OpenSession(&open_context, OpenRequest(), &opened).ok());
    ASSERT_EQ(wire::OK, opened.status().code());
    ConfirmSession(opened.session_id());
    ASSERT_TRUE(receiver_->HasHealthyReceiverStreams({origin_}));
    auto foreign_registration = origin_;
    foreign_registration.registration_fingerprint = "changed";
    EXPECT_FALSE(receiver_->HasHealthyReceiverStreams({foreign_registration}));

    std::promise<void> entered;
    auto entered_future = entered.get_future();
    std::promise<void> release;
    const auto released = release.get_future().share();
    before_open_ = [&] {
        entered.set_value();
        released.wait();
    };
    auto other_origin = origin_;
    other_origin.instance_id = "other-instance";
    auto other = OpenRequest();
    other.mutable_origin()->set_instance_id(other_origin.instance_id);
    auto opening = std::async(std::launch::async, [&] {
        grpc::ClientContext context;
        wire::OpenSessionResponse response;
        const auto status = stub->OpenSession(&context, other, &response);
        return std::make_pair(status.ok(), response.status().code());
    });
    PromiseRelease release_on_exit{release};
    ASSERT_EQ(std::future_status::ready, entered_future.wait_for(2s));
    EXPECT_TRUE(receiver_->HasHealthyReceiverStreams());
    EXPECT_TRUE(receiver_->HasHealthyReceiverStreams({origin_}));
    EXPECT_FALSE(receiver_->HasHealthyReceiverStreams({origin_, other_origin}));
    grpc::ClientContext apply_context;
    wire::ApplyBatchResponse applied;
    ASSERT_TRUE(stub->ApplyBatch(&apply_context, ApplyRequest(opened.session_id()), &applied).ok());
    EXPECT_EQ(wire::OK, applied.status().code());
    grpc::ClientContext progress_context;
    wire::GetProgressRequest query;
    query.set_instance_id(origin_.instance_id);
    query.set_session_id(opened.session_id());
    wire::GetProgressResponse progress;
    ASSERT_TRUE(stub->GetProgress(&progress_context, query, &progress).ok());
    EXPECT_EQ(wire::OK, progress.status().code());
    auto freeze = std::async(std::launch::async, [&] { receiver_->FreezeReceiver(); });
    const auto frozen = freeze.wait_for(1s);
    release.set_value();
    freeze.get();
    const auto result = opening.get();
    EXPECT_EQ(std::future_status::ready, frozen);
    EXPECT_TRUE(result.first);
    EXPECT_EQ(wire::NOT_READY, result.second);
    EXPECT_TRUE(receiver_->HasHealthyReceiverStreams({origin_}));
    EXPECT_FALSE(receiver_->HasHealthyReceiverStreams({origin_, other_origin}));
    EXPECT_EQ(1, accepted_sources_.load());
    EXPECT_TRUE(store_->GetProgress(other_origin.instance_id).first.empty());
}

TEST_F(MetadataReplicationGRpcTest, DelayedApplyFailureCannotRetireReconnectedSessionWithSameId) {
    StopServer();
    peer_ = std::make_unique<ReconnectingPeer>();
    StartServer(peer_.get());
    PromiseRelease release_old{peer_->old_release};
    PromiseRelease release_replay{peer_->replay_release};
    PrepareBuffer();
    StartSender(30000);
    ASSERT_TRUE(WaitUntil([this] { return Streaming(); }));
    const auto other = OtherLaneKey(7);
    buffer_->OnMutations(origin_.instance_id,
                         {{MetadataMutationKind::kPut, 7, {{"BP#value", "a"}}},
                          {MetadataMutationKind::kPut, other, {{"BP#value", "b"}}}});
    ASSERT_TRUE(WaitUntil([this] { return peer_->opens >= 2 && peer_->applies >= 3; }));
    peer_->old_release.set_value();
    // Only the worker handling the delayed failure can dispatch the other replay lane.
    ASSERT_TRUE(WaitUntil([this] { return peer_->applies >= 4; }));
    peer_->replay_release.set_value();
    ASSERT_TRUE(WaitUntil([this] {
        const auto streams = sender_->GetSnapshot();
        return streams.at(0).state == MetadataReplicationState::kStreaming &&
               streams.at(0).memory == std::vector<uint64_t>{1, 1};
    }));
    EXPECT_EQ(2, peer_->opens.load());
}

TEST_F(MetadataReplicationGRpcTest, RestartedSourceIgnoresRetiredBufferAndInFlightOpen) {
    auto entered = std::make_shared<std::promise<void>>();
    auto entered_future = entered->get_future();
    auto release = std::make_shared<std::promise<void>>();
    const auto released = release->get_future().share();
    auto first = std::make_shared<std::atomic<bool>>(true);
    before_open_ = [entered, released, first] {
        if (first->exchange(false)) {
            entered->set_value();
            released.wait();
        }
    };
    PrepareBuffer();
    StartSender(10000);
    PromiseRelease release_on_exit{*release};
    ASSERT_EQ(std::future_status::ready, entered_future.wait_for(2s));
    sender_->StopSource();
    auto replacement = std::make_shared<MetadataReplicationBuffer>();
    ASSERT_EQ(EC_OK, replacement->RegisterInstance(origin_.instance_id, origin_));
    ASSERT_TRUE(sender_->StartSource({origin_.source_id, origin_.leader_epoch}, {{origin_, replacement}}));
    buffer_->OnCaptureFailure(origin_.instance_id);
    release->set_value();
    ASSERT_TRUE(WaitUntil([&] {
        const auto streams = sender_->GetSnapshot();
        return streams.size() == 1 && streams[0].state == MetadataReplicationState::kStreaming;
    }));
    replacement->OnMutations(origin_.instance_id, {{MetadataMutationKind::kPut, 7, {{"BP#value", "new-generation"}}}});
    ASSERT_TRUE(WaitUntil([&] {
        const auto streams = sender_->GetSnapshot();
        return streams.size() == 1 && streams[0].memory[HashKey(7) % origin_.lane_count] == 1;
    }));
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ(EC_OK, store_->Get(origin_.instance_id, {7}, locations, properties));
    EXPECT_EQ("new-generation", properties[0].at("BP#value"));
}

TEST_F(MetadataReplicationGRpcTest, ReceiverFreezeDoesNotWaitForDiskInitializationOrPublishALateSession) {
    std::promise<void> entered;
    auto entered_future = entered.get_future();
    std::promise<void> release;
    const auto released = release.get_future().share();
    before_open_ = [&] {
        entered.set_value();
        released.wait();
    };
    auto stub =
        wire::MetadataReplicationService::NewStub(grpc::CreateChannel(Endpoint(), grpc::InsecureChannelCredentials()));
    auto opening = std::async(std::launch::async, [&] {
        grpc::ClientContext context;
        wire::OpenSessionResponse response;
        const auto status = stub->OpenSession(&context, OpenRequest(), &response);
        return std::make_pair(status.ok(), response.status().code());
    });
    PromiseRelease release_on_exit{release};
    ASSERT_EQ(std::future_status::ready, entered_future.wait_for(2s));
    auto freeze = std::async(std::launch::async, [&] { receiver_->FreezeReceiver(); });
    const auto frozen = freeze.wait_for(1s);
    release.set_value();
    freeze.get();
    const auto result = opening.get();
    EXPECT_EQ(std::future_status::ready, frozen);
    EXPECT_TRUE(result.first);
    EXPECT_EQ(wire::NOT_READY, result.second);
    EXPECT_EQ(0, accepted_sources_.load());
    EXPECT_TRUE(store_->GetProgress(origin_.instance_id).first.empty());
}

TEST_F(MetadataReplicationGRpcTest, ReceiverFreezeDrainsAdmittedMemoryAndRejectsLaterBatches) {
    auto stub =
        wire::MetadataReplicationService::NewStub(grpc::CreateChannel(Endpoint(), grpc::InsecureChannelCredentials()));
    grpc::ClientContext open_context;
    wire::OpenSessionResponse opened;
    ASSERT_TRUE(stub->OpenSession(&open_context, OpenRequest(), &opened).ok());
    ASSERT_EQ(wire::OK, opened.status().code());
    std::promise<void> entered;
    auto entered_future = entered.get_future();
    std::promise<void> release;
    const auto released = release.get_future().share();
    before_apply_ = [&] {
        entered.set_value();
        released.wait();
    };
    auto apply = std::async(std::launch::async, [&] {
        grpc::ClientContext context;
        wire::ApplyBatchResponse response;
        const auto status = stub->ApplyBatch(&context, ApplyRequest(opened.session_id()), &response);
        return std::make_pair(status.ok(), response.status().code());
    });
    PromiseRelease release_on_exit{release};
    ASSERT_EQ(std::future_status::ready, entered_future.wait_for(2s));
    receiver_->RevokeReceiver();
    auto freeze = std::async(std::launch::async, [&] { receiver_->FreezeReceiver(); });
    const auto pending = freeze.wait_for(50ms);
    grpc::ClientContext late_context;
    wire::ApplyBatchResponse late;
    EXPECT_TRUE(stub->ApplyBatch(&late_context, ApplyRequest(opened.session_id(), 9), &late).ok());
    EXPECT_EQ(wire::NOT_READY, late.status().code());
    release.set_value();
    const auto frozen = freeze.wait_for(2s);
    freeze.get();
    const auto result = apply.get();
    EXPECT_EQ(std::future_status::timeout, pending);
    EXPECT_EQ(std::future_status::ready, frozen);
    EXPECT_TRUE(result.first);
    EXPECT_EQ(wire::OK, result.second);
    EXPECT_EQ(1, apply_calls_.load());
    const auto progress = store_->GetProgress(origin_.instance_id);
    EXPECT_EQ(1, progress.first[HashKey(7) % origin_.lane_count]);
}

TEST_F(MetadataReplicationGRpcTest, CachedAuthorizationRejectsBatchWithoutFailingHealthyMemoryStream) {
    auto stub =
        wire::MetadataReplicationService::NewStub(grpc::CreateChannel(Endpoint(), grpc::InsecureChannelCredentials()));
    grpc::ClientContext open_context;
    wire::OpenSessionResponse opened;
    ASSERT_TRUE(stub->OpenSession(&open_context, OpenRequest(), &opened).ok());
    ASSERT_EQ(wire::OK, opened.status().code());
    stream_authorized_.store(false);
    grpc::ClientContext rejected_context;
    wire::ApplyBatchResponse rejected;
    ASSERT_TRUE(stub->ApplyBatch(&rejected_context, ApplyRequest(opened.session_id()), &rejected).ok());
    EXPECT_EQ(wire::NOT_READY, rejected.status().code());
    EXPECT_EQ(0, apply_calls_.load());
    stream_authorized_.store(true);
    grpc::ClientContext accepted_context;
    wire::ApplyBatchResponse accepted;
    ASSERT_TRUE(stub->ApplyBatch(&accepted_context, ApplyRequest(opened.session_id()), &accepted).ok());
    EXPECT_EQ(wire::OK, accepted.status().code());
    EXPECT_EQ(1, apply_calls_.load());
}

TEST_F(MetadataReplicationGRpcTest, CachedLeaseCannotOpenOrConfirmASession) {
    auto stub =
        wire::MetadataReplicationService::NewStub(grpc::CreateChannel(Endpoint(), grpc::InsecureChannelCredentials()));
    stream_only_ = true;
    grpc::ClientContext rejected_context;
    wire::OpenSessionResponse rejected;
    ASSERT_TRUE(stub->OpenSession(&rejected_context, OpenRequest(), &rejected).ok());
    ASSERT_EQ(wire::NOT_READY, rejected.status().code());

    stream_only_ = false;
    grpc::ClientContext context;
    wire::OpenSessionResponse opened;
    ASSERT_TRUE(stub->OpenSession(&context, OpenRequest(), &opened).ok());
    ASSERT_EQ(wire::OK, opened.status().code());
    stream_only_ = true;
    wire::GetProgressRequest query;
    query.set_instance_id(origin_.instance_id);
    query.set_session_id(opened.session_id());
    grpc::ClientContext probe;
    wire::GetProgressResponse progress;
    ASSERT_TRUE(stub->GetProgress(&probe, query, &progress).ok());
    EXPECT_EQ(wire::NOT_READY, progress.status().code());
    grpc::ClientContext batch;
    wire::ApplyBatchResponse reply;
    ASSERT_TRUE(stub->ApplyBatch(&batch, ApplyRequest(opened.session_id()), &reply).ok());
    EXPECT_EQ(wire::NOT_READY, reply.status().code());
    EXPECT_EQ(0, apply_calls_.load());

    stream_only_ = false;
    ConfirmSession(opened.session_id());
    stream_only_ = true;
    ConfirmSession(opened.session_id());
}

TEST_F(MetadataReplicationGRpcTest, ReconnectRejectsChangedRegistrationFingerprint) {
    origin_.registration_fingerprint = "registration-a";
    auto stub =
        wire::MetadataReplicationService::NewStub(grpc::CreateChannel(Endpoint(), grpc::InsecureChannelCredentials()));
    grpc::ClientContext open_context;
    wire::OpenSessionResponse opened;
    ASSERT_TRUE(stub->OpenSession(&open_context, OpenRequest(), &opened).ok());
    ASSERT_EQ(wire::OK, opened.status().code());
    ConfirmSession(opened.session_id());
    auto request = OpenRequest();
    request.mutable_origin()->set_registration_fingerprint("registration-b");
    grpc::ClientContext changed_context;
    wire::OpenSessionResponse changed;
    ASSERT_TRUE(stub->OpenSession(&changed_context, request, &changed).ok());
    EXPECT_EQ(wire::NEEDS_BOOTSTRAP, changed.status().code());
    EXPECT_EQ(1, accepted_sources_.load());
}

TEST_F(MetadataReplicationGRpcTest, UnavailableReplicaDoesNotBlockPrimaryAndReconnectRetainsHistory) {
    PrepareBuffer();
    StartSender();
    ASSERT_TRUE(WaitUntil([this] { return Streaming(); }));
    auto initial = Batch(8, {"a"}, "before");
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), source_->Put(nullptr, initial));
    ASSERT_TRUE(WaitUntil([this] { return CaughtUp(); }));
    StopServer();
    auto write = std::async(std::launch::async, [this] {
        auto batch = Batch(8, {"b"}, "during");
        return source_->Upsert(nullptr, batch);
    });
    ASSERT_EQ(std::future_status::ready, write.wait_for(1s));
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), write.get());
    StartServer();
    ASSERT_TRUE(WaitUntil([this] { return CaughtUp(); }));
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ(EC_OK, store_->Get("instance", {8}, locations, properties));
    EXPECT_EQ(1u, locations[0].count("a"));
    EXPECT_EQ(1u, locations[0].count("b"));
    EXPECT_EQ("during", properties[0].at("BP#value"));
}

TEST_F(MetadataReplicationGRpcTest, DuplicateBatchIsAcknowledgedWithoutReapplying) {
    PrepareBuffer();
    auto batch = Batch(9, {"a"}, "value");
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), source_->Put(nullptr, batch));
    const auto lane = HashKey(9) % 2;
    ASSERT_TRUE(source_->SyncAll());
    const auto captured = buffer_->ReadAfter("instance", lane, 0, 16, 1u << 20);
    ASSERT_EQ(MetadataReplicationReadStatus::kBatch, captured.status);
    ASSERT_EQ(1u, captured.records.size());
    auto stub =
        wire::MetadataReplicationService::NewStub(grpc::CreateChannel(Endpoint(), grpc::InsecureChannelCredentials()));
    grpc::ClientContext open_context;
    wire::OpenSessionResponse opened;
    ASSERT_TRUE(stub->OpenSession(&open_context, OpenRequest(), &opened).ok());
    ASSERT_EQ(wire::OK, opened.status().code());
    wire::ApplyBatchRequest request;
    request.set_instance_id("instance");
    request.set_session_id(opened.session_id());
    request.set_lane_id(lane);
    request.set_first_sequence(1);
    auto *mutation = request.add_mutations();
    mutation->set_kind(wire::Mutation::PUT);
    mutation->set_key(9);
    for (const auto &[name, value] : captured.records[0]->mutation.Fields()) {
        auto *field = mutation->add_fields();
        field->set_name(name);
        field->set_value(value);
    }
    for (int attempt = 0; attempt < 2; ++attempt) {
        grpc::ClientContext context;
        wire::ApplyBatchResponse response;
        ASSERT_TRUE(stub->ApplyBatch(&context, request, &response).ok());
        ASSERT_EQ(wire::OK, response.status().code());
        EXPECT_EQ(1u, response.progress().memory_sequence());
        EXPECT_LE(response.progress().durable_sequence(), response.progress().memory_sequence());
    }
    EXPECT_EQ(1u, apply_calls_.load());
}

TEST_F(MetadataReplicationGRpcTest, BlockedReplicaDiskDoesNotDelayMemoryReplication) {
    PrepareBuffer();
    ASSERT_EQ(EC_OK, store_->OpenInstance(origin_));
    const auto lane = HashKey(14) % origin_.lane_count;
    auto entered = std::make_shared<std::promise<void>>();
    auto entered_future = entered->get_future();
    std::promise<void> release;
    const auto released = release.get_future().share();
    auto signaled = std::make_shared<std::atomic<bool>>(false);
    store_->SetBeforeWriteHookForTesting("instance", lane, [entered, released, signaled] {
        if (!signaled->exchange(true)) {
            entered->set_value();
        }
        released.wait();
        return EC_OK;
    });
    StartSender();
    auto first = Batch(14, {"a"}, "first");
    const auto first_result = source_->Put(nullptr, first);
    const auto disk_started = entered_future.wait_for(2s);
    auto second = Batch(14, {"b"}, "second");
    const auto second_result = source_->Upsert(nullptr, second);
    auto third = Batch(14, {"c"}, "third");
    const auto third_result = source_->Upsert(nullptr, third);
    const bool memory_advanced = WaitUntil([&] {
        const auto streams = sender_->GetSnapshot();
        return streams.size() == 1 && streams[0].state == MetadataReplicationState::kStreaming &&
               streams[0].memory[lane] == 3 && streams[0].durable[lane] == 0 &&
               streams[0].backup.quality == MetadataBackupQuality::kLagging;
    });
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    const auto read = store_->Get("instance", {14}, locations, properties);
    release.set_value();
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), first_result);
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), second_result);
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), third_result);
    EXPECT_EQ(std::future_status::ready, disk_started);
    EXPECT_TRUE(memory_advanced);
    ASSERT_EQ(EC_OK, read);
    EXPECT_EQ(3u, locations[0].size());
    EXPECT_EQ("third", properties[0].at("BP#value"));
    ASSERT_TRUE(WaitUntil([this] { return CaughtUp(); }));
}

TEST_F(MetadataReplicationGRpcTest, ReplicaDiskFailureRemainsObservableWhileMemoryStreams) {
    PrepareBuffer();
    ASSERT_EQ(EC_OK, store_->OpenInstance(origin_));
    const auto lane = HashKey(15) % origin_.lane_count;
    store_->SetBeforeWriteHookForTesting("instance", lane, [] { return EC_IO_ERROR; });
    StartSender();
    auto first = Batch(15, {"a"}, "first");
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), source_->Put(nullptr, first));
    ASSERT_TRUE(WaitUntil([this] {
        const auto streams = sender_->GetSnapshot();
        return streams.size() == 1 && streams[0].state == MetadataReplicationState::kStreaming &&
               streams[0].backup.quality == MetadataBackupQuality::kIoError && streams[0].backup.failed_batches > 0;
    }));
    auto second = Batch(15, {"b"}, "second");
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), source_->Upsert(nullptr, second));
    ASSERT_TRUE(WaitUntil([&] {
        const auto streams = sender_->GetSnapshot();
        return streams.size() == 1 && streams[0].state == MetadataReplicationState::kStreaming &&
               streams[0].memory[lane] == 2 && streams[0].durable[lane] == 0;
    }));
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ(EC_OK, store_->Get("instance", {15}, locations, properties));
    EXPECT_EQ(2u, locations[0].size());
    EXPECT_EQ("second", properties[0].at("BP#value"));
    EXPECT_TRUE(receiver_->HasHealthyReceiverStreams());
}

TEST_F(MetadataReplicationGRpcTest, MissingBackupQualityDefaultsToUnknown) {
    MetadataReplicationController::Callbacks callbacks;
    callbacks.validate_source = [](const auto &) { return true; };
    callbacks.open_instance = [this](const auto &origin, const auto &admitted) {
        return store_->OpenInstance(origin, admitted);
    };
    callbacks.apply_batch = [](const auto &, auto, auto, const auto &) { return EC_OK; };
    callbacks.get_progress = [this](const auto &instance) { return store_->GetProgress(instance); };
    MetadataReplicationController::Options options;
    options.group_id = origin_.group_id;
    options.baseline_id = origin_.baseline_id;
    StopServer();
    receiver_->Stop();
    receiver_ = std::make_unique<MetadataReplicationController>(options, std::move(callbacks));
    StartServer();
    auto stub =
        wire::MetadataReplicationService::NewStub(grpc::CreateChannel(Endpoint(), grpc::InsecureChannelCredentials()));
    grpc::ClientContext context;
    wire::OpenSessionResponse response;
    ASSERT_TRUE(stub->OpenSession(&context, OpenRequest(), &response).ok());
    ASSERT_EQ(wire::OK, response.status().code());
    EXPECT_FALSE(response.has_backup());
    EXPECT_EQ(wire::BACKUP_UNKNOWN, response.backup().quality());
}

TEST_F(MetadataReplicationGRpcTest, MissingWindowStopsReplicationInsteadOfSkippingRecords) {
    PrepareBuffer(2);
    for (int i = 0; i < 3; ++i) {
        auto batch = Batch(10, {"location"}, std::to_string(i));
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), source_->Upsert(nullptr, batch));
    }
    ASSERT_TRUE(source_->SyncAll());
    StartSender();
    ASSERT_TRUE(WaitUntil([this] {
        const auto streams = sender_->GetSnapshot();
        return streams.size() == 1 && streams[0].state == MetadataReplicationState::kNeedsBootstrap;
    }));
    EXPECT_EQ(0u, apply_calls_.load());
    auto later = Batch(10, {"location"}, "still-serving");
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), source_->Upsert(nullptr, later));
}

TEST_F(MetadataReplicationGRpcTest, RejectsForeignBaselineWithoutOpeningReplicaStore) {
    auto request = OpenRequest();
    request.mutable_origin()->set_baseline_id("different-baseline");
    auto stub =
        wire::MetadataReplicationService::NewStub(grpc::CreateChannel(Endpoint(), grpc::InsecureChannelCredentials()));
    grpc::ClientContext context;
    wire::OpenSessionResponse response;
    ASSERT_TRUE(stub->OpenSession(&context, request, &response).ok());
    EXPECT_EQ(wire::NEEDS_BOOTSTRAP, response.status().code());
    EXPECT_TRUE(store_->GetProgress("instance").first.empty());
}

TEST_F(MetadataReplicationGRpcTest, MissingBaselineRejectsEmptyReplicaEvenWithoutAutomaticRecovery) {
    auto request = OpenRequest();
    request.set_requires_existing_baseline(true);
    auto stub =
        wire::MetadataReplicationService::NewStub(grpc::CreateChannel(Endpoint(), grpc::InsecureChannelCredentials()));
    grpc::ClientContext context;
    wire::OpenSessionResponse response;
    ASSERT_TRUE(stub->OpenSession(&context, request, &response).ok());
    EXPECT_EQ(wire::NEEDS_BOOTSTRAP, response.status().code());
    EXPECT_TRUE(store_->GetProgress(origin_.instance_id).first.empty());
    EXPECT_FALSE(receiver_->HasHealthyReceiverStreams());
    EXPECT_EQ(0, accepted_sources_.load());
}

TEST_F(MetadataReplicationGRpcTest, LostFirstReplyDoesNotAuthorizeMemoryOrDiskUntilSourceConfirms) {
    origin_.registration_fingerprint = "registration";
    auto stub =
        wire::MetadataReplicationService::NewStub(grpc::CreateChannel(Endpoint(), grpc::InsecureChannelCredentials()));
    grpc::ClientContext context;
    wire::OpenSessionResponse opened;
    ASSERT_TRUE(stub->OpenSession(&context, OpenRequest(), &opened).ok());
    ASSERT_EQ(wire::OK, opened.status().code());
    // Drop the reply instead of sending a batch or a progress request for this session.
    EXPECT_TRUE(receiver_->AwaitingSourceConfirmation());
    EXPECT_FALSE(receiver_->HasHealthyReceiverStreams({origin_}));
    EXPECT_EQ(0, accepted_sources_.load());
    MetadataReplicationOrigin disk;
    EXPECT_EQ(EC_NOENT, store_->ReadLocalOrigin(origin_.instance_id, disk));

    grpc::ClientContext retry_context;
    wire::OpenSessionResponse retry;
    ASSERT_TRUE(stub->OpenSession(&retry_context, OpenRequest(), &retry).ok());
    ASSERT_EQ(wire::OK, retry.status().code());
    EXPECT_FALSE(receiver_->HasHealthyReceiverStreams());
    ConfirmSession(retry.session_id());
    EXPECT_TRUE(receiver_->HasHealthyReceiverStreams({origin_}));
    EXPECT_FALSE(receiver_->AwaitingSourceConfirmation());
    EXPECT_EQ(1, accepted_sources_.load());
    store_->Stop();
    ASSERT_EQ(EC_OK, store_->ReadLocalOrigin(origin_.instance_id, disk));
    EXPECT_EQ(origin_.InitialStandbyId(), disk.local_copy_id);
}

TEST_F(MetadataReplicationGRpcTest, IdleSourceConfirmsFreshStandbyWithoutAnyWrites) {
    PrepareBuffer();
    StartSender();
    ASSERT_TRUE(
        WaitUntil([this] { return receiver_->HasHealthyReceiverStreams({origin_}) && accepted_sources_.load() == 1; }));
    EXPECT_EQ(0, apply_calls_.load());
}

TEST_F(MetadataReplicationGRpcTest, CaptureFailureDuringFirstOpenRevokesTheReturnedSession) {
    PrepareBuffer();
    before_open_ = [this] { buffer_->OnCaptureFailure(origin_.instance_id); };
    StartSender(10000);
    auto stub =
        wire::MetadataReplicationService::NewStub(grpc::CreateChannel(Endpoint(), grpc::InsecureChannelCredentials()));
    ASSERT_TRUE(WaitUntil([this] { return !store_->GetProgress(origin_.instance_id).first.empty(); }));
    ASSERT_TRUE(WaitUntil([&] {
        grpc::ClientContext context;
        wire::OpenSessionResponse response;
        return stub->OpenSession(&context, OpenRequest(), &response).ok() &&
               response.status().code() == wire::NEEDS_BOOTSTRAP;
    }));
    EXPECT_FALSE(receiver_->HasHealthyReceiverStreams());
    EXPECT_EQ(0, accepted_sources_.load());
    EXPECT_EQ(MetadataReplicationState::kNeedsBootstrap, sender_->GetSnapshot().at(0).state);
}

TEST_F(MetadataReplicationGRpcTest, FirstOpenWithUnacknowledgeableProgressRevokesTheReturnedSession) {
    auto stub =
        wire::MetadataReplicationService::NewStub(grpc::CreateChannel(Endpoint(), grpc::InsecureChannelCredentials()));
    grpc::ClientContext open_context;
    wire::OpenSessionResponse opened;
    ASSERT_TRUE(stub->OpenSession(&open_context, OpenRequest(), &opened).ok());
    ASSERT_EQ(wire::OK, opened.status().code());
    grpc::ClientContext apply_context;
    wire::ApplyBatchResponse applied;
    ASSERT_TRUE(stub->ApplyBatch(&apply_context, ApplyRequest(opened.session_id()), &applied).ok());
    ASSERT_EQ(wire::OK, applied.status().code());
    ASSERT_TRUE(receiver_->HasHealthyReceiverStreams());
    // This source never published the progress advertised by the receiver.
    PrepareBuffer();
    StartSender();
    ASSERT_TRUE(WaitUntil([this] { return !receiver_->HasHealthyReceiverStreams(); }));
    EXPECT_EQ(MetadataReplicationState::kNeedsBootstrap, sender_->GetSnapshot().at(0).state);
}

TEST_F(MetadataReplicationGRpcTest, ReceiverProcessChangeRequiresBootstrap) {
    PrepareBuffer();
    StartSender();
    ASSERT_TRUE(WaitUntil([this] { return Streaming(); }));
    auto initial = Batch(12, {"a"}, "before");
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), source_->Put(nullptr, initial));
    ASSERT_TRUE(WaitUntil([this] { return CaughtUp(); }));
    const auto calls = apply_calls_.load();
    StopServer();
    receiver_->Stop();
    CreateReceiver();
    StartServer();
    auto later = Batch(12, {"b"}, "after");
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), source_->Upsert(nullptr, later));
    ASSERT_TRUE(WaitUntil([this] {
        const auto streams = sender_->GetSnapshot();
        return streams.size() == 1 && streams[0].state == MetadataReplicationState::kNeedsBootstrap;
    }));
    EXPECT_EQ(calls, apply_calls_.load());
    ASSERT_TRUE(WaitUntil([this] { return !receiver_->HasHealthyReceiverStreams(); }));
}

TEST_F(MetadataReplicationGRpcTest, StopSourceCancelsInFlightRpcBeforeItsDeadline) {
    std::promise<void> entered;
    auto entered_future = entered.get_future();
    std::promise<void> release;
    const auto release_future = release.get_future().share();
    before_apply_ = [&entered, release_future] {
        entered.set_value();
        release_future.wait();
    };
    PrepareBuffer();
    StartSender(10000);
    ASSERT_TRUE(WaitUntil([this] { return Streaming(); }));
    auto batch = Batch(13, {"a"}, "blocked");
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), source_->Put(nullptr, batch));
    const auto state = entered_future.wait_for(2s);
    const auto started = std::chrono::steady_clock::now();
    sender_->StopSource();
    sender_->Stop();
    const auto elapsed = std::chrono::steady_clock::now() - started;
    release.set_value();
    EXPECT_EQ(std::future_status::ready, state);
    EXPECT_LT(elapsed, 1s);
    StopServer();
}

} // namespace
} // namespace kv_cache_manager
