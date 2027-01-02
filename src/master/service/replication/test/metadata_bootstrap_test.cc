#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <grpcpp/grpcpp.h>
#include <limits>
#include <mutex>
#include <optional>
#include <random>
#include <thread>
#include <unistd.h>
#include <utility>

#include "src/master/common/unittest.h"
#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/meta/common.h"
#include "src/master/meta/meta_rocks_backend.h"
#include "src/master/meta/metadata_replica_store.h"
#include "src/master/meta/utils.h"
#include "src/master/protocol/protobuf/metadata_replication.grpc.pb.h"
#include "src/master/service/replication/metadata_replication.h"
#include "src/master/service/replication/metadata_replication_codec.h"

namespace kv_cache_manager {
namespace {
namespace wire = proto::replication;
using namespace std::chrono_literals;
using Controller = MetadataReplicationController;

struct PromiseRelease {
    std::promise<void> &promise;
    ~PromiseRelease() {
        try {
            promise.set_value();
        } catch (...) {}
    }
};

class BlockingOpenPeer final : public wire::MetadataReplicationService::Service {
public:
    grpc::Status
    OpenSession(grpc::ServerContext *, const wire::OpenSessionRequest *, wire::OpenSessionResponse *response) override {
        ++calls;
        if (block_next.exchange(false)) {
            entered.set_value();
            gate.wait();
        }
        response->mutable_status()->set_code(wire::NOT_READY);
        return grpc::Status::OK;
    }
    void Release() {
        try {
            release.set_value();
        } catch (...) {}
    }
    std::atomic<unsigned> calls{0};
    std::atomic<bool> block_next{false};
    std::promise<void> entered;
    std::promise<void> release;
    std::shared_future<void> gate = release.get_future().share();
};

struct BlockingPeerCleanup {
    BlockingOpenPeer &peer;
    std::unique_ptr<grpc::Server> &server;
    ~BlockingPeerCleanup() {
        peer.Release();
        if (server) {
            server->Shutdown();
            server->Wait();
        }
    }
};

template <typename Predicate>
bool Wait(Predicate predicate) {
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    while (std::chrono::steady_clock::now() < deadline) {
        if (predicate())
            return true;
        std::this_thread::sleep_for(5ms);
    }
    return predicate();
}

class MetadataBootstrapTest : public testing::Test {
protected:
    void SetUp() override {
        static std::atomic<unsigned> counter{0};
        const auto *temporary = std::getenv("TEST_TMPDIR");
        root_ = std::string(temporary ? temporary : "/tmp") + "/metadata-bootstrap-test-" + std::to_string(getpid()) +
                "-" + std::to_string(counter++);
        origin_ = {"column", "primary", "history", "instance", "generation", "baseline", 7, 2, 1, "config"};
        auto config = std::make_shared<MetaStorageBackendConfig>("rocksdb");
        config->SetMemoryPrimary(true);
        config->SetStorageUri("rocksdb://" + root_ + "/source?rocksdb_async=true&async_queue_count=2");
        rocks_ = std::make_unique<MetaRocksBackend>();
        ASSERT_EQ(EC_OK, rocks_->Init(origin_.instance_id, config));
        ASSERT_EQ(EC_OK, rocks_->Open());
        ASSERT_EQ(EC_OK, rocks_->SubmitRecoveryOrigin(origin_));
        ASSERT_EQ(EC_OK, rocks_->Put(nullptr, {1}, {{}}, {{{"BP#value", "baseline"}}}).front());
        ASSERT_TRUE(rocks_->SyncAll());
        buffer_ = std::make_shared<MetadataReplicationBuffer>(MetadataReplicationBuffer::Options{8, 8192});
        ASSERT_EQ(EC_OK, buffer_->RegisterInstance(origin_.instance_id, origin_));
        buffer_->OnMutations(origin_.instance_id, {{MetadataMutationKind::kPut, 1, {{"BP#value", "baseline"}}}});
        // Keep the large checkpoint fixture independent of production shard defaults.
        store_ = std::make_shared<MetadataReplicaStore>(MetadataReplicaStore::Options{
            "rocksdb://" + root_ + "/target?capacity=16&num_shard_bits=0&num_item_mutex_shard_bits=2"});
        CreateReceiver();
        auto options = Options();
        options.peer_endpoint = "127.0.0.1:1";
        options.max_batch_bytes = 4096;
        sender_ = std::make_unique<Controller>(options, Controller::Callbacks{});
        Controller::RecoveryCallbacks source_recovery;
        source_recovery.validate_primary = [this](const auto &origin) {
            return authorized_.load() && origin.history_id == origin_.history_id;
        };
        source_recovery.select_standby = [this](const auto &, const auto &) {
            ++selections_;
            return allow_selection_.load();
        };
        source_recovery.create_checkpoint = [this](const auto &, const auto &path, auto &out) {
            ++exports_;
            if (before_export_)
                before_export_();
            return rocks_->CreateCheckpoint(path, out);
        };
        sender_->SetRecoveryCallbacks(std::move(source_recovery));
        source_endpoint_ = Serve(*sender_, source_server_);
        ASSERT_TRUE(sender_->StartSource({origin_.source_id, origin_.leader_epoch}, {{origin_, buffer_}}));
    }

    void CreateReceiver(std::optional<uint32_t> slot = std::nullopt) {
        Controller::Callbacks receiver_callbacks;
        receiver_callbacks.validate_source = [this](const auto &) {
            ++open_calls_;
            std::function<void()> hook;
            {
                std::lock_guard lock(hooks_mutex_);
                hook = before_open_;
            }
            if (hook)
                hook();
            return allow_initial_source_.load();
        };
        receiver_callbacks.validate_stream = [this](const auto &, bool) {
            return authorized_.load() && stream_authorized_.load();
        };
        receiver_callbacks.open_instance = [this](const auto &origin, const auto &admitted) {
            ++store_open_calls_;
            return store_->OpenInstance(origin, admitted);
        };
        receiver_callbacks.apply_batch = [this](const auto &id, auto lane, auto first, auto mutations) {
            return store_->ApplyBatch(id, lane, first, std::move(mutations));
        };
        receiver_callbacks.get_progress = [this](const auto &id) { return store_->GetProgress(id); };
        receiver_callbacks.get_backup_status = [this](const auto &id) { return store_->GetBackupStatus(id); };
        auto options = Options();
        options.local_slot = slot;
        if (slot) {
            options.topology_id = "checkpoint-test";
        }
        receiver_ = std::make_unique<Controller>(options, std::move(receiver_callbacks));
        auto receiver_recovery = RecoveryCallbacks();
        receiver_->SetRecoveryCallbacks(std::move(receiver_recovery));
        receiver_endpoint_ = Serve(*receiver_, receiver_server_);
    }

    virtual Controller::Options Options() const {
        Controller::Options options;
        options.group_id = origin_.group_id;
        options.baseline_id = origin_.baseline_id;
        options.rpc_timeout_ms = 200;
        options.retry_interval_ms = 5;
        options.recovery_timeout_ms = 8000;
        options.recovery_work_directory = root_ + "/work";
        options.recovery_target_directory = root_ + "/target";
        options.recovery_bytes_per_second = 0;
        options.recovery_chunk_bytes = 4u << 20;
        return options;
    }

    Controller::RecoveryCallbacks RecoveryCallbacks() {
        Controller::RecoveryCallbacks callbacks;
        callbacks.can_retry_prepare = [this] { return retry_prepare_.load(); };
        callbacks.validate_recovery_source = [this](const auto &origin) {
            return authorized_.load() && origin.history_id == origin_.history_id &&
                   origin.source_id == origin_.source_id && origin.leader_epoch == origin_.leader_epoch;
        };
        callbacks.begin = [this](const auto &origin, const auto &start, const auto &token) {
            return store_->BeginRecovery(origin, start, token);
        };
        callbacks.receive = [this](const auto &id, const auto &token, auto lane, auto first, auto mutations) {
            return store_->ReceiveRecoveryBatch(id, token, lane, first, std::move(mutations));
        };
        callbacks.progress = [this](const auto &id, const auto &token) {
            return store_->GetRecoveryProgress(id, token);
        };
        callbacks.load_baseline =
            [this](const auto &id, const auto &token, const auto *checkpoint, const auto *copy_id) {
                if (checkpoint && inspect_download_)
                    inspect_download_(*checkpoint);
                if (checkpoint && before_load_)
                    before_load_();
                return store_->LoadRecoveryBaseline(id, token, checkpoint, copy_id);
            };
        callbacks.complete = [this](const auto &id, const auto &token, const auto &target) {
            return store_->CompleteRecovery(id, token, target);
        };
        callbacks.cancel = [this](const auto &id, const auto &token) {
            ++cancel_calls_;
            store_->CancelRecovery(id, token);
        };
        return callbacks;
    }

    std::string Serve(Controller &controller, std::unique_ptr<grpc::Server> &server) {
        grpc::ServerBuilder builder;
        int port = 0;
        builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
        builder.RegisterService(controller.grpc_service());
        server = builder.BuildAndStart();
        EXPECT_NE(nullptr, server);
        EXPECT_GT(port, 0);
        return "127.0.0.1:" + std::to_string(port);
    }

    void TearDown() override {
        if (receiver_)
            receiver_->Stop();
        if (sender_)
            sender_->Stop();
        for (auto *server : {source_server_.get(), receiver_server_.get()}) {
            if (server) {
                server->Shutdown();
                server->Wait();
            }
        }
        store_->Stop();
        rocks_->Close();
        std::error_code ignored;
        std::filesystem::remove_all(root_, ignored);
    }

    bool Complete() const { return receiver_->GetRecoverySnapshot().state == Controller::RecoveryState::kComplete; }
    void Update(std::string value) {
        buffer_->OnMutations(origin_.instance_id,
                             {{MetadataMutationKind::kUpsert, 1, {{"BP#value", std::move(value)}}}});
    }
    std::string Value() {
        CacheLocationMapVector locations;
        PropertyMapVector properties;
        if (store_->Get(origin_.instance_id, {1}, locations, properties) != EC_OK || properties.size() != 1)
            return {};
        const auto found = properties.front().find("BP#value");
        return found == properties.front().end() ? std::string{} : found->second;
    }

    std::string root_;
    MetadataReplicationOrigin origin_;
    std::unique_ptr<MetaRocksBackend> rocks_;
    std::shared_ptr<MetadataReplicationBuffer> buffer_;
    std::shared_ptr<MetadataReplicaStore> store_;
    std::unique_ptr<Controller> sender_, receiver_;
    std::unique_ptr<grpc::Server> source_server_, receiver_server_;
    std::string source_endpoint_, receiver_endpoint_;
    std::function<void()> before_export_;
    std::function<void()> before_load_;
    std::function<void(const MetadataCheckpoint &)> inspect_download_;
    std::atomic<unsigned> cancel_calls_{0};
    std::function<void()> before_open_;
    std::mutex hooks_mutex_;
    std::atomic<unsigned> open_calls_{0};
    std::atomic<unsigned> store_open_calls_{0};
    std::atomic<bool> allow_initial_source_{false};
    std::atomic<bool> retry_prepare_{true};
    std::atomic<bool> authorized_{true};
    std::atomic<bool> stream_authorized_{true};
    std::atomic<unsigned> exports_{0};
    std::atomic<unsigned> selections_{0};
    std::atomic<bool> allow_selection_{true};
};

TEST_F(MetadataBootstrapTest, StagingCleanupKeepsTheOriginalDirectoryWhenWorkSymlinkChanges) {
    namespace fs = std::filesystem;
    const fs::path base = root_ + "/volume";
    const fs::path link = root_ + "/staging-link";
    const fs::path other = root_ + "/other";
    ASSERT_TRUE(fs::create_directory(base));
    fs::create_directory_symlink(base, link);
    auto options = Options();
    options.recovery_work_directory = link.string();
    Controller active(options, Controller::Callbacks{});
    active.SetRecoveryCallbacks({});
    ASSERT_FALSE(fs::is_empty(base));
    const auto staging = fs::directory_iterator(base)->path();
    ASSERT_TRUE(fs::is_directory(staging));
    const auto foreign = other / staging.filename() / "receive-live";
    ASSERT_TRUE(fs::create_directories(foreign));
    ASSERT_TRUE(fs::remove(link));
    fs::create_directory_symlink(other, link);

    active.Stop();
    EXPECT_FALSE(fs::exists(staging));
    EXPECT_TRUE(fs::is_directory(foreign));
    EXPECT_TRUE(fs::is_symlink(link));
}

TEST_F(MetadataBootstrapTest, StartupCleansOnlyAbandonedStagingFromTheSameGroupAndBaseline) {
    namespace fs = std::filesystem;
    auto options = Options();
    const fs::path base = root_ + "/staging";
    options.recovery_work_directory = base.string();
    fs::create_directory(base);
    const auto example = fs::directory_iterator(root_ + "/work")->path();
    auto sibling = [&](char suffix) {
        auto name = example.filename().string();
        name.replace(name.size() - 32, 32, 32, suffix);
        return base / name;
    };
    const auto stale = sibling('a');
    const auto legacy = base / ("metadata-bootstrap-" + std::string(32, 'b'));
    const auto foreign = base / "unrelated";
    for (const auto &path : {stale, legacy, foreign}) {
        ASSERT_TRUE(fs::create_directories(path / "receive-partial"));
        fs::permissions(path, fs::perms::owner_all);
    }
    fs::create_directory_symlink(foreign, sibling('c'));
    fs::create_directory_symlink(foreign, stale / "outside");
    for (bool different_group : {true, false}) {
        auto other = options;
        (different_group ? other.group_id : other.baseline_id) += "-other";
        Controller isolated(other, Controller::Callbacks{});
        isolated.SetRecoveryCallbacks({});
        isolated.Stop();
        EXPECT_TRUE(fs::exists(stale));
    }
    Controller active(options, Controller::Callbacks{});
    active.SetRecoveryCallbacks({});
    ASSERT_TRUE(Wait([&] { return !fs::exists(stale); }));
    fs::path live;
    for (const auto &entry : fs::directory_iterator(base)) {
        if (entry.path() != legacy && entry.path() != foreign && !entry.is_symlink())
            live = entry.path();
    }
    ASSERT_FALSE(live.empty());
    ASSERT_TRUE(fs::create_directory(live / "receive-live"));
    Controller restarted(options, Controller::Callbacks{});
    restarted.SetRecoveryCallbacks({});
    restarted.Stop();
    EXPECT_FALSE(fs::exists(stale));
    EXPECT_TRUE(fs::exists(live / "receive-live"));
    EXPECT_TRUE(fs::exists(legacy / "receive-partial"));
    EXPECT_TRUE(fs::exists(foreign / "receive-partial"));
    EXPECT_TRUE(fs::is_symlink(sibling('c')));
}

TEST_F(MetadataBootstrapTest, LegacySourceFailsBeforeInstallingAnyBaseline) {
    BlockingOpenPeer legacy;
    grpc::ServerBuilder builder;
    int port = 0;
    builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
    builder.RegisterService(&legacy);
    auto server = builder.BuildAndStart();
    BlockingPeerCleanup cleanup{legacy, server};
    ASSERT_NE(nullptr, server);
    ASSERT_TRUE(receiver_->StartRecovery("127.0.0.1:" + std::to_string(port), receiver_endpoint_));
    ASSERT_TRUE(Wait([&] { return receiver_->GetRecoverySnapshot().state == Controller::RecoveryState::kFailed; }));
    EXPECT_NE(std::string::npos, receiver_->GetRecoverySnapshot().error.find("incompatible"));
    EXPECT_EQ(MetadataRecoveryFailure::kSource, receiver_->GetRecoverySnapshot().last_failure);
    EXPECT_FALSE(receiver_->HasHealthyReceiverStreams());
    EXPECT_EQ(0, store_open_calls_.load());
}

TEST_F(MetadataBootstrapTest, FrozenHotCopySurvivesRejectedPrepareUntilRetryIsAdmitted) {
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_TRUE(Wait([&] { return Complete() && !receiver_->GetRecoverySnapshot().finishing; }));
    std::vector<MetadataReplicationOrigin> hot;
    ASSERT_EQ(EC_OK, store_->GetHotOrigins(hot));
    ASSERT_TRUE(receiver_->HasHealthyReceiverStreams(hot));
    ASSERT_NE(0, receiver_->ReceiverReadGeneration());

    struct Peer final : wire::MetadataReplicationService::Service {
        MetadataReplicationOrigin origin;
        std::atomic<unsigned> calls{0};
        grpc::Status PrepareRecoveryV2(grpc::ServerContext *,
                                       const wire::PrepareRecoveryRequest *,
                                       wire::PrepareRecoveryResponse *response) override {
            switch (++calls) {
            case 1:
                response->mutable_status()->set_code(wire::NOT_READY);
                return grpc::Status::OK;
            case 2:
                return grpc::Status(grpc::StatusCode::UNAVAILABLE, "source unavailable");
            default:
                response->mutable_status()->set_code(wire::OK);
                response->set_recovery_token("test-token");
                for (int i = 0; i < 2; ++i) {
                    auto *entry = response->add_instances();
                    metadata_replication_detail::EncodeOrigin(origin, *entry->mutable_origin());
                    for (uint32_t lane = 0; lane < origin.lane_count; ++lane)
                        entry->add_start_sequences(0);
                }
                auto *other = response->mutable_instances(1)->mutable_origin();
                other->set_instance_id("other");
                other->set_history_id("different-history");
                return grpc::Status::OK;
            }
        }
    } peer;
    peer.origin = origin_;
    grpc::ServerBuilder builder;
    int port = 0;
    builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
    builder.RegisterService(&peer);
    auto server = builder.BuildAndStart();
    ASSERT_NE(nullptr, server);
    const auto endpoint = "127.0.0.1:" + std::to_string(port);
    const auto resets = std::make_shared<std::atomic<unsigned>>(0);
    const auto reset = [store = store_, resets] {
        ++*resets;
        store->ResetForRecovery();
    };
    ASSERT_FALSE(receiver_->StartRecovery("", receiver_endpoint_, reset));
    EXPECT_TRUE(receiver_->HasHealthyReceiverStreams(hot));
    EXPECT_EQ(0, receiver_->ReceiverReadGeneration());
    retry_prepare_.store(false);
    for (unsigned attempt = 1; attempt <= 3; ++attempt) {
        ASSERT_TRUE(receiver_->StartRecovery(endpoint, receiver_endpoint_, reset));
        ASSERT_TRUE(Wait([&] { return !receiver_->RecoveryRunning(); }));
        EXPECT_EQ(Controller::RecoveryState::kFailed, receiver_->GetRecoverySnapshot().state);
        EXPECT_EQ(attempt, peer.calls.load());
        EXPECT_EQ(0, resets->load());
        EXPECT_EQ(0, receiver_->ReceiverReadGeneration());
        EXPECT_TRUE(receiver_->HasHealthyReceiverStreams(hot));
        EXPECT_EQ("baseline", Value());
    }
    server->Shutdown();
    server->Wait();
    retry_prepare_.store(true);
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_, reset));
    ASSERT_TRUE(Wait([&] { return Complete(); })) << receiver_->GetRecoverySnapshot().error;
    EXPECT_EQ(1, resets->load());
    EXPECT_NE(0, receiver_->ReceiverReadGeneration());
    EXPECT_TRUE(receiver_->HasHealthyReceiverStreams());
    EXPECT_EQ("baseline", Value());
}

TEST_F(MetadataBootstrapTest, LocalFailuresRemainVisibleAcrossRetriesAndRemoteSuccess) {
    using Failure = MetadataRecoveryFailure;
    for (uint64_t attempt = 1; attempt <= 2; ++attempt) {
        EXPECT_FALSE(receiver_->RunLocalRecovery([&] {
            const auto active = receiver_->GetRecoverySnapshot();
            EXPECT_EQ(Controller::RecoveryState::kRunning, active.state);
            EXPECT_EQ(attempt, active.attempts);
            EXPECT_EQ(attempt - 1, active.consecutive_failures);
            return Failure::kNoBaseline;
        }));
        const auto failed = receiver_->GetRecoverySnapshot();
        EXPECT_EQ(Controller::RecoveryState::kFailed, failed.state);
        EXPECT_EQ(attempt, failed.failures);
        EXPECT_EQ(attempt, failed.consecutive_failures);
        EXPECT_EQ(Failure::kNoBaseline, failed.last_failure);
        EXPECT_EQ(0, failed.last_success_timestamp_seconds);
    }
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_TRUE(Wait([&] { return Complete(); }));
    const auto done = receiver_->GetRecoverySnapshot();
    EXPECT_EQ(3, done.attempts);
    EXPECT_EQ(2, done.failures);
    EXPECT_EQ(0, done.consecutive_failures);
    EXPECT_EQ(Failure::kNone, done.last_failure);
    EXPECT_GT(done.last_success_timestamp_seconds, 0);
    EXPECT_GT(done.duration_seconds, 0);
    EXPECT_GT(done.total_bytes, 0);
    EXPECT_EQ(done.total_bytes, done.downloaded_bytes);
}

TEST_F(MetadataBootstrapTest, PrivateDownloadIsRecheckedBeforeReplicaInstallation) {
    auto inspected = std::make_shared<std::atomic<bool>>(false);
    inspect_download_ = [inspected](const MetadataCheckpoint &checkpoint) {
        EXPECT_TRUE(checkpoint.download_lease);
        const auto file = std::filesystem::path(checkpoint.directory) / "CURRENT";
        const auto size = std::filesystem::file_size(file);
        std::ofstream output(file, std::ios::binary);
        output << std::string(size, 'x');
        output.close();
        inspected->store(output.good());
    };
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_TRUE(Wait([&] { return !receiver_->RecoveryRunning(); }));
    EXPECT_TRUE(inspected->load());
    const auto result = receiver_->GetRecoverySnapshot();
    EXPECT_EQ(Controller::RecoveryState::kFailed, result.state);
    EXPECT_EQ(MetadataRecoveryFailure::kLoad, result.last_failure);
    EXPECT_FALSE(receiver_->HasHealthyReceiverStreams());
    EXPECT_TRUE(Value().empty());
}

TEST_F(MetadataBootstrapTest, InsufficientSpaceRejectsSnapshotBeforeDownloadOrInstall) {
    auto options = Options();
    options.recovery_min_free_bytes = std::numeric_limits<uint64_t>::max();
    std::atomic<bool> installed{false};
    Controller limited(options, {});
    limited.SetRecoveryCallbacks(RecoveryCallbacks());
    before_load_ = [&] { installed.store(true); };
    ASSERT_TRUE(limited.StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_TRUE(Wait([&] { return !limited.RecoveryRunning(); }));
    const auto failed = limited.GetRecoverySnapshot();
    EXPECT_EQ(Controller::RecoveryState::kFailed, failed.state);
    EXPECT_EQ(MetadataRecoveryFailure::kDiskSpace, failed.last_failure);
    EXPECT_EQ(1, failed.failures);
    EXPECT_GT(failed.total_bytes, 0);
    EXPECT_EQ(0, failed.downloaded_bytes);
    EXPECT_FALSE(installed.load());
    EXPECT_FALSE(limited.HasHealthyReceiverStreams());
    MetadataCheckpoint tiny{root_, {{"sample", 1, ""}}};
    EXPECT_FALSE(limited.CanInstallCheckpoint(tiny));
    EXPECT_TRUE(receiver_->CanInstallCheckpoint(tiny));
    tiny.files.push_back({"overflow", std::numeric_limits<uint64_t>::max(), ""});
    EXPECT_FALSE(receiver_->CanInstallCheckpoint(tiny));
}

TEST_F(MetadataBootstrapTest, UnusableTargetDirectoryRejectsRecoveryEvenWhenWorkDirectoryHasSpace) {
    auto options = Options();
    std::ofstream(options.recovery_target_directory) << "not a directory";
    ASSERT_TRUE(std::filesystem::is_regular_file(options.recovery_target_directory));
    Controller limited(options, {});
    limited.SetRecoveryCallbacks(RecoveryCallbacks());
    ASSERT_TRUE(limited.StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_TRUE(Wait([&] { return !limited.RecoveryRunning(); }));
    const auto failed = limited.GetRecoverySnapshot();
    EXPECT_EQ(MetadataRecoveryFailure::kDiskSpace, failed.last_failure);
    EXPECT_GT(failed.total_bytes, 0);
    EXPECT_EQ(0, failed.downloaded_bytes);
}

TEST_F(MetadataBootstrapTest, LegacyStreamCannotBypassRecoveryNegotiation) {
    allow_initial_source_.store(true);
    wire::OpenSessionRequest request;
    metadata_replication_detail::EncodeOrigin(origin_, *request.mutable_origin());
    request.mutable_origin()->set_protocol_version(1);
    wire::OpenSessionResponse response;
    auto stub = wire::MetadataReplicationService::NewStub(
        grpc::CreateChannel(receiver_endpoint_, grpc::InsecureChannelCredentials()));
    grpc::ClientContext context;
    ASSERT_TRUE(stub->OpenSession(&context, request, &response).ok());
    EXPECT_EQ(wire::NEEDS_BOOTSTRAP, response.status().code());
    EXPECT_EQ(0, store_open_calls_.load());
    EXPECT_FALSE(receiver_->HasHealthyReceiverStreams());
}

TEST_F(MetadataBootstrapTest, FreshReceiverCannotJoinPublishedSourceWithAnEmptyLocal) {
    allow_initial_source_.store(true);
    auto stub = wire::MetadataReplicationService::NewStub(
        grpc::CreateChannel(receiver_endpoint_, grpc::InsecureChannelCredentials()));
    wire::OpenSessionRequest request;
    metadata_replication_detail::EncodeOrigin(origin_, *request.mutable_origin());
    request.set_requires_existing_baseline(true);
    wire::OpenSessionResponse response;
    grpc::ClientContext context;
    ASSERT_TRUE(stub->OpenSession(&context, request, &response).ok());
    EXPECT_EQ(wire::NEEDS_BOOTSTRAP, response.status().code());
    EXPECT_EQ(0, store_open_calls_.load());
    EXPECT_FALSE(receiver_->HasHealthyReceiverStreams());
}

TEST_F(MetadataBootstrapTest, MultiPeerRecoveryDoesNotPauseHealthyPeerAndResumesPush) {
    sender_->Stop();
    source_server_->Shutdown();
    source_server_->Wait();
    source_server_.reset();
    sender_.reset();
    receiver_->Stop();
    receiver_server_->Shutdown();
    receiver_server_->Wait();
    receiver_server_.reset();
    CreateReceiver(1);

    auto healthy_store = std::make_shared<MetadataReplicaStore>(MetadataReplicaStore::Options{
        "rocksdb://" + root_ + "/healthy?capacity=16&num_shard_bits=0&num_item_mutex_shard_bits=2"});
    Controller::Callbacks healthy_callbacks;
    healthy_callbacks.validate_source = [this](const auto &origin) { return origin.history_id == origin_.history_id; };
    healthy_callbacks.open_instance = [healthy_store](const auto &origin, const auto &admitted) {
        return healthy_store->OpenInstance(origin, admitted);
    };
    healthy_callbacks.apply_batch = [healthy_store](const auto &id, auto lane, auto first, auto mutations) {
        return healthy_store->ApplyBatch(id, lane, first, std::move(mutations));
    };
    healthy_callbacks.get_progress = [healthy_store](const auto &id) { return healthy_store->GetProgress(id); };
    auto healthy_options = Options();
    healthy_options.local_slot = 5;
    healthy_options.topology_id = "checkpoint-test";
    Controller healthy(healthy_options, std::move(healthy_callbacks));
    std::unique_ptr<grpc::Server> healthy_server;
    const auto healthy_endpoint = Serve(healthy, healthy_server);

    auto options = Options();
    options.local_slot = 0;
    options.topology_id = "checkpoint-test";
    options.source_peers = {{1, receiver_endpoint_}, {5, healthy_endpoint}};
    sender_ = std::make_unique<Controller>(options, Controller::Callbacks{});
    auto entered = std::make_shared<std::promise<void>>();
    std::promise<void> release;
    PromiseRelease unlock{release};
    auto exporting = entered->get_future();
    auto gate = release.get_future().share();
    Controller::RecoveryCallbacks recovery;
    recovery.validate_primary = [this](const auto &origin) { return origin.history_id == origin_.history_id; };
    recovery.create_checkpoint = [this, entered, gate](const auto &, const auto &path, auto &checkpoint) {
        entered->set_value();
        gate.wait();
        return rocks_->CreateCheckpoint(path, checkpoint);
    };
    sender_->SetRecoveryCallbacks(std::move(recovery));
    source_endpoint_ = Serve(*sender_, source_server_);
    MetadataReplicationBuffer::Options window;
    window.consumer_slots = 2;
    buffer_ = std::make_shared<MetadataReplicationBuffer>(window);
    ASSERT_EQ(EC_OK, buffer_->RegisterInstance(origin_.instance_id, origin_));
    ASSERT_TRUE(sender_->StartSource({origin_.source_id, origin_.leader_epoch}, {{origin_, buffer_}}));
    ASSERT_TRUE(Wait([&] { return healthy.HasHealthyReceiverStreams(); }));
    auto stub = wire::MetadataReplicationService::NewStub(
        grpc::CreateChannel(source_endpoint_, grpc::InsecureChannelCredentials()));
    const auto prepare = [&](const std::string &endpoint, uint32_t slot) {
        wire::PrepareRecoveryRequest request;
        request.set_group_id(origin_.group_id);
        request.set_baseline_id(origin_.baseline_id);
        request.set_receiver_endpoint(endpoint);
        request.set_receiver_process_id("another-process");
        request.set_request_id("another-recovery");
        request.mutable_target()->set_topology_id("checkpoint-test");
        request.mutable_target()->set_slot(slot);
        grpc::ClientContext context;
        context.set_deadline(std::chrono::system_clock::now() + 1s);
        wire::PrepareRecoveryResponse response;
        EXPECT_TRUE(stub->PrepareRecoveryV2(&context, request, &response).ok());
        return response;
    };
    const auto mismatched = prepare(receiver_endpoint_, 5);
    EXPECT_EQ(wire::INVALID_ARGUMENT, mismatched.status().code());
    EXPECT_TRUE(mismatched.recovery_token().empty());
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_EQ(std::future_status::ready, exporting.wait_for(5s));
    const auto second_export = prepare(healthy_endpoint, 5);
    EXPECT_EQ(wire::NOT_READY, second_export.status().code());
    EXPECT_TRUE(second_export.recovery_token().empty());
    const auto lane = HashKey(1) % origin_.lane_count;
    const auto memory = [&](const auto &store) {
        const auto progress = store->GetProgress(origin_.instance_id);
        return progress.first.empty() ? 0 : progress.first[lane];
    };
    Update("while-exporting");
    ASSERT_TRUE(Wait([&] { return memory(healthy_store) == 1; }));
    EXPECT_TRUE(healthy.HasHealthyReceiverStreams());
    EXPECT_TRUE(receiver_->RecoveryRunning());
    const auto streams = sender_->GetSnapshot();
    EXPECT_TRUE(std::any_of(streams.begin(), streams.end(), [&](const auto &stream) {
        return stream.peer_endpoint == receiver_endpoint_ && stream.state == MetadataReplicationState::kRecovering;
    }));
    release.set_value();
    ASSERT_TRUE(Wait([&] {
        const auto streams = sender_->GetSnapshot();
        return Complete() && std::any_of(streams.begin(), streams.end(), [&](const auto &stream) {
            return stream.peer_endpoint == receiver_endpoint_ && stream.state == MetadataReplicationState::kStreaming;
        });
    }));
    EXPECT_EQ("while-exporting", Value());
    Update("after-recovery");
    ASSERT_TRUE(Wait([&] { return memory(healthy_store) == 2 && memory(store_) == 2; }));
    EXPECT_EQ("after-recovery", Value());
    sender_->StopSource();
    healthy_server->Shutdown();
    healthy_server->Wait();
}

TEST_F(MetadataBootstrapTest, RemoteCheckpointAndNewPeerContinueWithMemoryOnlyChanges) {
    std::promise<void> entered, release;
    PromiseRelease unlock{release};
    auto gate = release.get_future().share();
    before_export_ = [&] {
        entered.set_value();
        gate.wait();
    };
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_EQ(std::future_status::ready, entered.get_future().wait_for(5s));
    Update("during-recovery");
    release.set_value();
    ASSERT_TRUE(Wait([&] { return Complete(); })) << receiver_->GetRecoverySnapshot().error;
    ASSERT_TRUE(Wait([&] { return receiver_->HasHealthyReceiverStreams(); }));
    EXPECT_EQ("during-recovery", Value());
    Update("after-recovery");
    EXPECT_TRUE(Wait([&] { return Value() == "after-recovery"; }));
    EXPECT_EQ(1, exports_.load());
}

TEST_F(MetadataBootstrapTest, CancellationWinsBeforeTerminalSuccessClaim) {
    std::promise<void> entered, release;
    PromiseRelease unlock{release};
    auto gate = release.get_future().share();
    receiver_->SetRecoveryCompletionHookForTesting([&](bool claimed) {
        if (!claimed) {
            entered.set_value();
            gate.wait();
        }
    });
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_EQ(std::future_status::ready, entered.get_future().wait_for(5s));
    EXPECT_TRUE(receiver_->RecoveryRunning());
    receiver_->CancelRecovery();
    EXPECT_GT(cancel_calls_.load(), 0);
    release.set_value();
    ASSERT_TRUE(Wait([&] { return !receiver_->RecoveryRunning(); }));
    EXPECT_EQ(Controller::RecoveryState::kFailed, receiver_->GetRecoverySnapshot().state);
    std::vector<MetadataReplicationOrigin> origins;
    EXPECT_NE(EC_OK, store_->GetHotOrigins(origins));
}

TEST_F(MetadataBootstrapTest, TerminalSuccessClaimWinsBeforeSnapshotPublication) {
    std::promise<void> entered, release;
    PromiseRelease unlock{release};
    auto gate = release.get_future().share();
    receiver_->SetRecoveryCompletionHookForTesting([&](bool claimed) {
        if (claimed) {
            entered.set_value();
            gate.wait();
        }
    });
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_EQ(std::future_status::ready, entered.get_future().wait_for(5s));
    EXPECT_TRUE(receiver_->RecoveryRunning());
    receiver_->CancelRecovery();
    EXPECT_EQ(0, cancel_calls_.load());
    std::vector<MetadataReplicationOrigin> origins;
    EXPECT_EQ(EC_OK, store_->GetHotOrigins(origins));
    release.set_value();
    ASSERT_TRUE(Wait([&] { return !receiver_->RecoveryRunning(); }));
    EXPECT_EQ(Controller::RecoveryState::kComplete, receiver_->GetRecoverySnapshot().state);
    EXPECT_EQ(EC_OK, store_->GetHotOrigins(origins));
}

TEST_F(MetadataBootstrapTest, SourceLossAfterAdmitKeepsCompletedMemoryAvailableForTakeover) {
    std::promise<void> entered, release;
    PromiseRelease unlock{release};
    auto gate = release.get_future().share();
    receiver_->SetRecoveryCompletionHookForTesting([&](bool claimed) {
        if (claimed) {
            entered.set_value();
            gate.wait();
        }
    });
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_EQ(std::future_status::ready, entered.get_future().wait_for(5s));
    authorized_.store(false);
    sender_->StopSource();
    release.set_value();
    ASSERT_TRUE(Wait([&] { return Complete() && !receiver_->GetRecoverySnapshot().finishing; }));
    EXPECT_TRUE(receiver_->GetRecoverySnapshot().finish_unconfirmed);
    EXPECT_TRUE(receiver_->HasHealthyReceiverStreams());
    EXPECT_EQ(0, cancel_calls_.load());
    std::vector<MetadataReplicationOrigin> origins;
    ASSERT_EQ(EC_OK, store_->GetHotOrigins(origins));
    MetadataStoreRuntime runtime;
    ASSERT_EQ(EC_OK, store_->TakeHotRuntime(origin_.instance_id, runtime));
    EXPECT_NE(nullptr, runtime.local);
}

TEST_F(MetadataBootstrapTest, MissingFinishReplyDoesNotDelayMemoryReadyOrDestroyLocal) {
    std::promise<void> entered, release;
    PromiseRelease unlock{release};
    auto gate = release.get_future().share();
    receiver_->SetRecoveryCompletionHookForTesting([&](bool claimed) {
        if (claimed) {
            entered.set_value();
            gate.wait();
        }
    });
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_EQ(std::future_status::ready, entered.get_future().wait_for(5s));
    source_server_->Shutdown();
    source_server_->Wait();
    source_server_.reset();
    release.set_value();
    ASSERT_TRUE(Wait([&] { return Complete() && !receiver_->RecoveryRunning(); }));
    EXPECT_EQ(0, cancel_calls_.load());
    receiver_->CancelRecovery();
    EXPECT_EQ(0, cancel_calls_.load());
    MetadataStoreRuntime runtime;
    ASSERT_EQ(EC_OK, store_->TakeHotRuntime(origin_.instance_id, runtime));
    EXPECT_NE(nullptr, runtime.local);
}

TEST_F(MetadataBootstrapTest, MemoryCompletionDoesNotEndAnOutstandingStandbyRegistration) {
    allow_selection_.store(false);
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_TRUE(Wait([&] { return selections_.load() > 0; }));
    const auto pending = receiver_->GetRecoverySnapshot();
    EXPECT_EQ(Controller::RecoveryState::kComplete, pending.state);
    EXPECT_TRUE(pending.finishing);
    EXPECT_TRUE(receiver_->HasHealthyReceiverStreams());
    allow_selection_.store(true);
    ASSERT_TRUE(Wait([&] { return !receiver_->GetRecoverySnapshot().finishing; }));
    EXPECT_FALSE(receiver_->GetRecoverySnapshot().finish_unconfirmed);
    Update("registered");
    EXPECT_TRUE(Wait([&] { return Value() == "registered"; }));
    EXPECT_EQ(1, exports_.load());
}

TEST_F(MetadataBootstrapTest, UnconfirmedRegistrationKeepsTakeoverMemoryButRequiresALiveStreamForAnActiveSource) {
    allow_selection_.store(false);
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_TRUE(Wait([&] { return selections_.load() > 0; }));
    // The selection may have committed despite a lost reply. The next authority
    // check also fails, so the source never resumes the transport.
    authorized_.store(false);
    ASSERT_TRUE(Wait([&] { return !receiver_->GetRecoverySnapshot().finishing; }));
    const auto recovery = receiver_->GetRecoverySnapshot();
    ASSERT_EQ(Controller::RecoveryState::kComplete, recovery.state);
    ASSERT_TRUE(recovery.finish_unconfirmed);
    std::vector<MetadataReplicationOrigin> hot;
    ASSERT_EQ(EC_OK, store_->GetHotOrigins(hot));
    EXPECT_TRUE(receiver_->HasHealthyReceiverStreams(hot));
    EXPECT_EQ("baseline", Value());

    authorized_.store(true);
    EXPECT_FALSE(receiver_->HasHealthyReceiverStreams(hot, recovery.finish_unconfirmed));
    auto stub = wire::MetadataReplicationService::NewStub(
        grpc::CreateChannel(receiver_endpoint_, grpc::InsecureChannelCredentials()));
    wire::OpenSessionRequest open;
    metadata_replication_detail::EncodeOrigin(origin_, *open.mutable_origin());
    open.set_requires_existing_baseline(true);
    wire::OpenSessionResponse opened;
    grpc::ClientContext open_context;
    ASSERT_TRUE(stub->OpenSession(&open_context, open, &opened).ok());
    ASSERT_EQ(wire::OK, opened.status().code());
    EXPECT_FALSE(receiver_->HasHealthyReceiverStreams(hot, recovery.finish_unconfirmed));
    wire::GetProgressRequest progress;
    progress.set_instance_id(origin_.instance_id);
    progress.set_session_id(opened.session_id());
    wire::GetProgressResponse response;
    grpc::ClientContext context;
    ASSERT_TRUE(stub->GetProgress(&context, progress, &response).ok());
    ASSERT_EQ(wire::OK, response.status().code());
    EXPECT_TRUE(receiver_->HasHealthyReceiverStreams(hot, recovery.finish_unconfirmed));
}

TEST_F(MetadataBootstrapTest, CancellingAnAlreadyCompletedRecoveryPreservesHotRuntime) {
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_TRUE(Wait([&] { return Complete() && receiver_->HasHealthyReceiverStreams(); }));
    receiver_->CancelRecovery();
    std::vector<MetadataReplicationOrigin> origins;
    ASSERT_EQ(EC_OK, store_->GetHotOrigins(origins));
    ASSERT_EQ(1, origins.size());
    MetadataStoreRuntime runtime;
    ASSERT_EQ(EC_OK, store_->TakeHotRuntime(origin_.instance_id, runtime));
    EXPECT_NE(nullptr, runtime.local);
    auto stub = wire::MetadataReplicationService::NewStub(
        grpc::CreateChannel(receiver_endpoint_, grpc::InsecureChannelCredentials()));
    wire::OpenSessionRequest request;
    metadata_replication_detail::EncodeOrigin(origin_, *request.mutable_origin());
    request.set_requires_existing_baseline(true);
    wire::OpenSessionResponse response;
    grpc::ClientContext context;
    ASSERT_TRUE(stub->OpenSession(&context, request, &response).ok());
    EXPECT_NE(wire::OK, response.status().code());
}

TEST_F(MetadataBootstrapTest, HealthyReplacementRejectsOldAddressUntilCurrentPeerIsUnavailable) {
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_TRUE(Wait([&] { return Complete() && receiver_->HasHealthyReceiverStreams(); }));
    ASSERT_TRUE(Wait([&] {
        const auto state = sender_->GetSnapshot();
        return state.size() == 1 && state.front().state == MetadataReplicationState::kStreaming;
    }));
    auto stub = wire::MetadataReplicationService::NewStub(
        grpc::CreateChannel(source_endpoint_, grpc::InsecureChannelCredentials()));
    wire::PrepareRecoveryRequest stale;
    stale.set_group_id(origin_.group_id);
    stale.set_baseline_id(origin_.baseline_id);
    stale.set_receiver_endpoint("127.0.0.1:1");
    stale.set_receiver_process_id("old-node-A");
    stale.set_request_id("late-old-node-request");
    wire::PrepareRecoveryResponse rejected;
    grpc::ClientContext rejected_context;
    ASSERT_TRUE(stub->PrepareRecoveryV2(&rejected_context, stale, &rejected).ok());
    EXPECT_EQ(wire::NOT_READY, rejected.status().code());
    EXPECT_TRUE(receiver_->HasHealthyReceiverStreams());
    Update("healthy-C-kept");
    ASSERT_TRUE(Wait([&] { return Value() == "healthy-C-kept"; }));
    const auto old_endpoint = receiver_endpoint_;
    receiver_->Stop();
    receiver_server_->Shutdown();
    receiver_server_->Wait();
    receiver_server_.reset();
    receiver_.reset();
    store_->Stop();
    store_ =
        std::make_shared<MetadataReplicaStore>(MetadataReplicaStore::Options{"rocksdb://" + root_ + "/replacement"});
    CreateReceiver();
    ASSERT_NE(old_endpoint, receiver_endpoint_);
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_TRUE(Wait([&] { return Complete() && receiver_->HasHealthyReceiverStreams(); }))
        << receiver_->GetRecoverySnapshot().error;
    Update("replacement-A-active");
    EXPECT_TRUE(Wait([&] { return Value() == "replacement-A-active"; }));
}

TEST_F(MetadataBootstrapTest, CancelledReplacementInvalidatesOldPeerAndAllowsItToRejoin) {
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_TRUE(Wait([&] {
        const auto streams = sender_->GetSnapshot();
        return Complete() && streams.size() == 1 && streams.front().state == MetadataReplicationState::kStreaming;
    }));
    stream_authorized_.store(false);
    Update("while-disconnected");
    auto stub = wire::MetadataReplicationService::NewStub(
        grpc::CreateChannel(source_endpoint_, grpc::InsecureChannelCredentials()));
    wire::PrepareRecoveryRequest request;
    request.set_group_id(origin_.group_id);
    request.set_baseline_id(origin_.baseline_id);
    request.set_receiver_endpoint("127.0.0.1:1");
    request.set_receiver_process_id("replacement");
    request.set_request_id("aborted-replacement");
    wire::PrepareRecoveryResponse prepared;
    ASSERT_TRUE(Wait([&] {
        grpc::ClientContext context;
        return stub->PrepareRecoveryV2(&context, request, &prepared).ok() && prepared.status().code() == wire::OK;
    }));
    wire::FinishRecoveryRequest cancel;
    cancel.set_recovery_token(prepared.recovery_token());
    cancel.set_cancel(true);
    wire::FinishRecoveryResponse response;
    grpc::ClientContext context;
    ASSERT_TRUE(stub->FinishRecovery(&context, cancel, &response).ok());
    ASSERT_EQ(wire::OK, response.status().code());
    stream_authorized_.store(true);
    ASSERT_TRUE(Wait([&] { return !receiver_->HasHealthyReceiverStreams(); }));
    receiver_->FreezeReceiver();
    store_->ResetForRecovery();
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_TRUE(Wait([&] { return Complete() && receiver_->HasHealthyReceiverStreams(); }));
    EXPECT_EQ(2, exports_.load());
    Update("after-rejoin");
    EXPECT_TRUE(Wait([&] { return Value() == "after-rejoin"; }));
}

TEST_F(MetadataBootstrapTest, ExplicitCancelSignalsStoreBeforeBlockedBaselineLoaderReturns) {
    std::promise<void> entered, release;
    PromiseRelease unlock{release};
    auto gate = release.get_future().share();
    before_load_ = [&] {
        entered.set_value();
        gate.wait();
    };
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_EQ(std::future_status::ready, entered.get_future().wait_for(5s));
    const auto begin = std::chrono::steady_clock::now();
    receiver_->CancelRecovery();
    EXPECT_LT(std::chrono::steady_clock::now() - begin, 100ms);
    EXPECT_GT(cancel_calls_.load(), 0);
    release.set_value();
    ASSERT_TRUE(Wait([&] { return !receiver_->RecoveryRunning(); }));
    EXPECT_EQ(Controller::RecoveryState::kFailed, receiver_->GetRecoverySnapshot().state);
    EXPECT_EQ(MetadataRecoveryFailure::kCancelled, receiver_->GetRecoverySnapshot().last_failure);
    EXPECT_FALSE(receiver_->HasHealthyReceiverStreams());
}

TEST_F(MetadataBootstrapTest, PullAuthorityFailureSignalsStoreWhileBaselineLoaderIsBlocked) {
    std::promise<void> entered, release;
    PromiseRelease unlock{release};
    auto gate = release.get_future().share();
    before_load_ = [&] {
        entered.set_value();
        gate.wait();
    };
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_EQ(std::future_status::ready, entered.get_future().wait_for(5s));
    authorized_.store(false);
    const bool cancelled_before_load_returned = Wait([&] { return cancel_calls_.load() != 0; });
    release.set_value();
    EXPECT_TRUE(cancelled_before_load_returned);
    ASSERT_TRUE(Wait([&] { return !receiver_->RecoveryRunning(); }));
    EXPECT_EQ(Controller::RecoveryState::kFailed, receiver_->GetRecoverySnapshot().state);
    EXPECT_FALSE(receiver_->HasHealthyReceiverStreams());
}

TEST_F(MetadataBootstrapTest, ReconnectGapRevokesHealthyReplicaAndCanCompleteRecoveryAgain) {
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_TRUE(Wait([&] { return Complete() && receiver_->HasHealthyReceiverStreams(); }));
    auto receiver_stub = wire::MetadataReplicationService::NewStub(
        grpc::CreateChannel(receiver_endpoint_, grpc::InsecureChannelCredentials()));
    wire::OpenSessionRequest old_request;
    metadata_replication_detail::EncodeOrigin(origin_, *old_request.mutable_origin());
    old_request.set_requires_existing_baseline(true);
    wire::OpenSessionResponse old_session;
    grpc::ClientContext old_context;
    ASSERT_TRUE(receiver_stub->OpenSession(&old_context, old_request, &old_session).ok());
    ASSERT_EQ(wire::OK, old_session.status().code());
    stream_authorized_.store(false);
    Update("force-reconnect");
    ASSERT_TRUE(Wait([&] {
        const auto streams = sender_->GetSnapshot();
        return streams.size() == 1 && streams.front().state == MetadataReplicationState::kConnecting;
    }));
    for (int i = 0; i < 32; ++i)
        Update(std::to_string(i));
    stream_authorized_.store(true);
    ASSERT_TRUE(Wait([&] {
        const auto streams = sender_->GetSnapshot();
        return streams.size() == 1 && streams.front().state == MetadataReplicationState::kNeedsBootstrap;
    }));
    ASSERT_TRUE(Wait([&] { return !receiver_->HasHealthyReceiverStreams(); }));
    receiver_->FreezeReceiver();
    store_->ResetForRecovery();
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_TRUE(Wait([&] { return Complete() && receiver_->HasHealthyReceiverStreams(); }))
        << receiver_->GetRecoverySnapshot().error;
    EXPECT_EQ(2, exports_.load());
    old_request.set_recovery_required(true);
    old_request.set_replica_session_id(old_session.session_id());
    old_request.set_replica_process_id(old_session.replica_process_id());
    wire::OpenSessionResponse stale;
    grpc::ClientContext stale_context;
    ASSERT_TRUE(receiver_stub->OpenSession(&stale_context, old_request, &stale).ok());
    EXPECT_EQ(wire::STALE_SESSION, stale.status().code());
    EXPECT_TRUE(receiver_->HasHealthyReceiverStreams());
    Update("after-gap-recovery");
    EXPECT_TRUE(Wait([&] { return Value() == "after-gap-recovery"; }));
}

class MetadataProgressTimeoutTest : public MetadataBootstrapTest {
protected:
    Controller::Options Options() const override {
        auto options = MetadataBootstrapTest::Options();
        options.recovery_timeout_ms = 1200;
        options.recovery_bytes_per_second = 2u << 20;
        options.recovery_chunk_bytes = 64u << 10;
        return options;
    }
};

TEST_F(MetadataProgressTimeoutTest, ContinuousDownloadOutlivesTheIdleTimeoutOnBothPeers) {
    std::mt19937 random(42);
    std::string large(5u << 20, ' ');
    for (auto &c : large)
        c = static_cast<char>(random());
    ASSERT_EQ(EC_OK, rocks_->Put(nullptr, {2}, {{}}, {{{"BP#large", large}}}).front());
    ASSERT_TRUE(rocks_->SyncAll());
    const auto begin = std::chrono::steady_clock::now();
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_TRUE(Wait([&] { return Complete(); })) << receiver_->GetRecoverySnapshot().error;
    EXPECT_GT(std::chrono::steady_clock::now() - begin, std::chrono::milliseconds(Options().recovery_timeout_ms));
    ASSERT_TRUE(Wait([&] { return receiver_->HasHealthyReceiverStreams(); }));
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ(EC_OK, store_->Get(origin_.instance_id, {2}, locations, properties));
    ASSERT_EQ(1u, properties.size());
    EXPECT_EQ(large, properties.front().at("BP#large"));
}

TEST_F(MetadataProgressTimeoutTest, DuplicateBytesAndBogusProgressCannotPinAnExport) {
    auto stub = wire::MetadataReplicationService::NewStub(
        grpc::CreateChannel(source_endpoint_, grpc::InsecureChannelCredentials()));
    wire::PrepareRecoveryRequest request;
    request.set_group_id(origin_.group_id);
    request.set_baseline_id(origin_.baseline_id);
    request.set_receiver_endpoint(receiver_endpoint_);
    request.set_receiver_process_id("recovery-process");
    request.set_request_id("request");
    grpc::ClientContext context;
    wire::PrepareRecoveryResponse prepared;
    ASSERT_TRUE(stub->PrepareRecoveryV2(&context, request, &prepared).ok());
    ASSERT_EQ(wire::OK, prepared.status().code());
    ASSERT_EQ(1, prepared.instances_size());
    wire::RecoveryManifestRequest manifest;
    manifest.set_recovery_token(prepared.recovery_token());
    manifest.set_instance_id(origin_.instance_id);
    wire::RecoveryManifestResponse result;
    ASSERT_TRUE(Wait([&] {
        grpc::ClientContext rpc;
        return stub->GetRecoveryManifest(&rpc, manifest, &result).ok() && result.status().code() == wire::OK;
    }));
    wire::RecoveryFileRequest file;
    file.set_recovery_token(prepared.recovery_token());
    file.set_instance_id(origin_.instance_id);
    for (const auto &entry : result.files()) {
        if (entry.size() > 0) {
            file.set_name(entry.name());
            break;
        }
    }
    ASSERT_FALSE(file.name().empty());
    file.set_max_bytes(1);
    wire::PullRecoveryRequest pull;
    pull.set_recovery_token(prepared.recovery_token());
    pull.set_instance_id(origin_.instance_id);
    pull.set_received_sequence(prepared.instances(0).start_sequences(0));
    const auto until = std::chrono::steady_clock::now() + 3s;
    unsigned reads = 0;
    while (std::chrono::steady_clock::now() < until) {
        grpc::ClientContext read;
        wire::RecoveryFileResponse data;
        ASSERT_TRUE(stub->ReadRecoveryFile(&read, file, &data).ok());
        if (data.status().code() == wire::STALE_SESSION)
            break;
        ASSERT_EQ(wire::OK, data.status().code());
        ASSERT_EQ(1u, data.data().size());
        ++reads;
        pull.set_scanned_keys(reads + 1);
        pull.set_applied_sequence(pull.received_sequence() + reads);
        grpc::ClientContext poll;
        wire::PullRecoveryResponse response;
        ASSERT_TRUE(stub->PullRecovery(&poll, pull, &response).ok());
        if (response.status().code() == wire::STALE_SESSION)
            break;
        ASSERT_EQ(wire::OK, response.status().code());
        std::this_thread::sleep_for(100ms);
    }
    EXPECT_GT(reads, 1u);
    EXPECT_LT(std::chrono::steady_clock::now(), until);
}

TEST_F(MetadataProgressTimeoutTest, LiveInboxTrafficDoesNotKeepAStalledBaselineAlive) {
    std::promise<void> entered, release;
    PromiseRelease unlock{release};
    auto gate = release.get_future().share();
    before_load_ = [&] {
        entered.set_value();
        gate.wait();
    };
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_EQ(std::future_status::ready, entered.get_future().wait_for(5s));
    const auto until = std::chrono::steady_clock::now() + 3s;
    for (int i = 0; cancel_calls_.load() == 0 && std::chrono::steady_clock::now() < until; ++i) {
        Update(std::to_string(i));
        std::this_thread::sleep_for(100ms);
    }
    EXPECT_GT(cancel_calls_.load(), 0u);
    release.set_value();
    ASSERT_TRUE(Wait([&] { return !receiver_->RecoveryRunning(); }));
    EXPECT_EQ(Controller::RecoveryState::kFailed, receiver_->GetRecoverySnapshot().state);
    EXPECT_FALSE(receiver_->HasHealthyReceiverStreams());
}

TEST_F(MetadataBootstrapTest, FourMiBFileChunksIncludeProtobufFramingWithinChannelLimit) {
    const std::string large(5u << 20, 'x');
    ASSERT_EQ(EC_OK, rocks_->Put(nullptr, {2}, {{}}, {{{"BP#large", large}}}).front());
    ASSERT_TRUE(rocks_->SyncAll());
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_TRUE(Wait([&] { return Complete(); })) << receiver_->GetRecoverySnapshot().error;
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ(EC_OK, store_->Get(origin_.instance_id, {2}, locations, properties));
    ASSERT_EQ(1, properties.size());
    EXPECT_EQ(large, properties.front().at("BP#large"));
}

TEST_F(MetadataBootstrapTest, InboxReceiptReleasesSmallSourceWindowBeforeBaselineLoads) {
    std::promise<void> entered, release;
    PromiseRelease unlock{release};
    auto gate = release.get_future().share();
    before_export_ = [&] {
        entered.set_value();
        gate.wait();
    };
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_EQ(std::future_status::ready, entered.get_future().wait_for(5s));
    bool all_received = true;
    for (int i = 0; i < 24; ++i) {
        Update(std::to_string(i));
        all_received = all_received && Wait([&] {
                           const auto stats = buffer_->Stats(origin_.instance_id);
                           return std::all_of(stats.lanes.begin(), stats.lanes.end(), [](const auto &lane) {
                               return lane.acknowledged_sequence == lane.published_sequence;
                           });
                       });
        if (!all_received)
            break;
    }
    const auto progress = store_->GetProgress(origin_.instance_id);
    EXPECT_EQ(origin_.lane_count, progress.first.size());
    EXPECT_TRUE(std::all_of(progress.first.begin(), progress.first.end(), [](auto value) { return value == 0; }));
    EXPECT_FALSE(receiver_->HasHealthyReceiverStreams());
    release.set_value();
    ASSERT_TRUE(all_received);
    ASSERT_TRUE(Wait([&] { return Complete(); })) << receiver_->GetRecoverySnapshot().error;
    EXPECT_EQ("23", Value());
}

TEST_F(MetadataBootstrapTest, RestartedPeerReplaysRetainedWindowWithoutExportingAnotherCheckpoint) {
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    for (const auto *value : {"first-outage", "second-outage"}) {
        ASSERT_TRUE(Wait([&] {
            const auto streams = sender_->GetSnapshot();
            return Complete() && streams.size() == 1 && streams.front().state == MetadataReplicationState::kStreaming &&
                   streams.front().memory == streams.front().published;
        }));
        receiver_->FreezeReceiver();
        store_->ResetForRecovery();
        Update(value);
        ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
        ASSERT_TRUE(Wait([&] { return Complete() && receiver_->HasHealthyReceiverStreams(); }))
            << receiver_->GetRecoverySnapshot().error;
        EXPECT_EQ(value, Value());
        EXPECT_EQ(0, receiver_->GetRecoverySnapshot().total_bytes);
        EXPECT_EQ(0, receiver_->GetRecoverySnapshot().downloaded_bytes);
        EXPECT_EQ(1, exports_.load());
    }
}

TEST_F(MetadataBootstrapTest, OversizedRecordRevokesStreamingPeerAndCanBeRecoveredFromCheckpoint) {
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_TRUE(Wait([&] {
        const auto streams = sender_->GetSnapshot();
        return Complete() && streams.size() == 1 && streams.front().state == MetadataReplicationState::kStreaming &&
               streams.front().memory == streams.front().published;
    }));
    const std::string large(9000, 'x');
    ASSERT_EQ(EC_OK, rocks_->Put(nullptr, {1}, {{}}, {{{"BP#value", large}}}).front());
    ASSERT_TRUE(rocks_->SyncAll());
    Update(large);
    EXPECT_FALSE(buffer_->Stats(origin_.instance_id).capture_failed);
    ASSERT_TRUE(Wait([&] { return !receiver_->HasHealthyReceiverStreams(); }));
    receiver_->FreezeReceiver();
    store_->ResetForRecovery();
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_TRUE(Wait([&] { return Complete() && receiver_->HasHealthyReceiverStreams(); }))
        << receiver_->GetRecoverySnapshot().error;
    EXPECT_EQ(2, exports_.load());
    EXPECT_EQ(large, Value());
    Update("streaming-again");
    EXPECT_TRUE(Wait([&] { return Value() == "streaming-again"; }));
}

TEST_F(MetadataBootstrapTest, UnsendableWindowRecordFallsBackToCheckpointOnRetry) {
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_TRUE(Wait([&] {
        const auto streams = sender_->GetSnapshot();
        return Complete() && streams.size() == 1 && streams.front().state == MetadataReplicationState::kStreaming &&
               streams.front().memory == streams.front().published;
    }));
    receiver_->FreezeReceiver();
    store_->ResetForRecovery();
    Update(std::string(5000, 'x'));
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_TRUE(Wait([&] { return receiver_->GetRecoverySnapshot().state == Controller::RecoveryState::kFailed; }));
    EXPECT_FALSE(receiver_->HasHealthyReceiverStreams());
    store_->ResetForRecovery();
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_TRUE(Wait([&] { return Complete() && receiver_->HasHealthyReceiverStreams(); }))
        << receiver_->GetRecoverySnapshot().error;
    EXPECT_EQ(2, exports_.load());
    Update("streaming-again");
    EXPECT_TRUE(Wait([&] { return Value() == "streaming-again"; }));
}

TEST_F(MetadataBootstrapTest, SameHistoryWithoutEstablishedPeerRequiresSourceCheckpoint) {
    MetadataCheckpoint checkpoint;
    ASSERT_EQ(EC_OK, rocks_->CreateCheckpoint(root_ + "/seed", checkpoint));
    auto config = std::make_shared<MetaStorageBackendConfig>("rocksdb");
    config->SetMemoryPrimary(true);
    config->SetStorageUri("rocksdb://" + root_ + "/target?rocksdb_async=true&async_queue_count=2");
    MetaRocksBackend local;
    ASSERT_EQ(EC_OK, local.Init(origin_.instance_id, config));
    ASSERT_EQ(EC_OK, local.RestoreCheckpoint(checkpoint));
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_TRUE(Wait([&] { return Complete(); })) << receiver_->GetRecoverySnapshot().error;
    EXPECT_EQ("baseline", Value());
    EXPECT_EQ(1, exports_.load());
}

TEST_F(MetadataBootstrapTest, SourceAuthorityLossDoesNotPublishRecoveredReceiver) {
    std::promise<void> entered, release;
    PromiseRelease unlock{release};
    auto gate = release.get_future().share();
    before_export_ = [&] {
        entered.set_value();
        gate.wait();
    };
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_EQ(std::future_status::ready, entered.get_future().wait_for(5s));
    authorized_.store(false);
    sender_->StopSource();
    release.set_value();
    ASSERT_TRUE(Wait([&] { return !receiver_->RecoveryRunning(); }));
    EXPECT_EQ(Controller::RecoveryState::kFailed, receiver_->GetRecoverySnapshot().state);
    EXPECT_FALSE(receiver_->HasHealthyReceiverStreams());
    std::vector<MetadataReplicationOrigin> origins;
    EXPECT_NE(EC_OK, store_->GetHotOrigins(origins));
}

TEST_F(MetadataBootstrapTest, CancellationDoesNotWaitForBlockedSourceDiskOrReviveReceiver) {
    std::promise<void> entered, release;
    PromiseRelease unlock{release};
    std::atomic<bool> first{true};
    auto gate = release.get_future().share();
    before_export_ = [&] {
        if (first.exchange(false)) {
            entered.set_value();
            gate.wait();
        }
    };
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_EQ(std::future_status::ready, entered.get_future().wait_for(5s));
    const auto begin = std::chrono::steady_clock::now();
    receiver_->CancelRecovery();
    EXPECT_LT(std::chrono::steady_clock::now() - begin, 100ms);
    release.set_value();
    ASSERT_TRUE(Wait([&] { return !receiver_->RecoveryRunning(); }));
    EXPECT_EQ(Controller::RecoveryState::kFailed, receiver_->GetRecoverySnapshot().state);
    EXPECT_FALSE(receiver_->HasHealthyReceiverStreams());
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_TRUE(Wait([&] { return Complete(); })) << receiver_->GetRecoverySnapshot().error;
    EXPECT_TRUE(Wait([&] { return receiver_->HasHealthyReceiverStreams(); }));
}

TEST_F(MetadataBootstrapTest, LateOldExportCleanupCannotInvalidateNewSourceRpc) {
    sender_->Stop();
    source_server_->Shutdown();
    source_server_->Wait();
    source_server_.reset();
    sender_.reset();
    BlockingOpenPeer peer;
    grpc::ServerBuilder peer_builder;
    int peer_port = 0;
    peer_builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &peer_port);
    peer_builder.RegisterService(&peer);
    auto peer_server = peer_builder.BuildAndStart();
    ASSERT_NE(nullptr, peer_server);
    BlockingPeerCleanup cleanup{peer, peer_server};
    auto options = Options();
    options.peer_endpoint = "127.0.0.1:" + std::to_string(peer_port);
    options.rpc_timeout_ms = 2000;
    sender_ = std::make_unique<Controller>(options, Controller::Callbacks{});
    std::promise<void> exporting, release_export;
    PromiseRelease unlock_export{release_export};
    auto export_gate = release_export.get_future().share();
    std::string export_directory;
    Controller::RecoveryCallbacks callbacks;
    callbacks.validate_primary = [this](const auto &) { return authorized_.load(); };
    callbacks.create_checkpoint = [&](const auto &, const auto &path, auto &out) {
        export_directory = std::filesystem::path(path).parent_path().string();
        exporting.set_value();
        export_gate.wait();
        return rocks_->CreateCheckpoint(path, out);
    };
    sender_->SetRecoveryCallbacks(std::move(callbacks));
    source_endpoint_ = Serve(*sender_, source_server_);
    ASSERT_TRUE(sender_->StartSource({origin_.source_id, origin_.leader_epoch}, {{origin_, buffer_}}));
    ASSERT_TRUE(receiver_->StartRecovery(source_endpoint_, receiver_endpoint_));
    ASSERT_EQ(std::future_status::ready, exporting.get_future().wait_for(5s));
    sender_->StopSource();
    EXPECT_TRUE(Wait([&] { return !receiver_->RecoveryRunning(); }));
    peer.block_next.store(true);
    ASSERT_TRUE(sender_->StartSource({origin_.source_id, origin_.leader_epoch}, {{origin_, buffer_}}));
    const bool entered = peer.entered.get_future().wait_for(5s) == std::future_status::ready;
    release_export.set_value();
    const bool cleaned = Wait([&] { return !std::filesystem::exists(export_directory); });
    const auto calls = peer.calls.load();
    peer.Release();
    ASSERT_TRUE(entered);
    ASSERT_TRUE(cleaned);
    EXPECT_TRUE(Wait([&] { return peer.calls.load() > calls; }));
    sender_->StopSource();
}

TEST_F(MetadataBootstrapTest, ExportDirectoryFailureDoesNotLeaveSourcePermanentlyPaused) {
    std::vector<std::filesystem::path> directories;
    for (const auto &entry : std::filesystem::directory_iterator(root_ + "/work")) {
        directories.push_back(entry.path());
        ASSERT_TRUE(std::filesystem::remove(entry.path()));
        std::ofstream blocked(entry.path());
        ASSERT_TRUE(blocked.good());
    }
    auto stub = wire::MetadataReplicationService::NewStub(
        grpc::CreateChannel(source_endpoint_, grpc::InsecureChannelCredentials()));
    wire::PrepareRecoveryRequest request;
    request.set_group_id(origin_.group_id);
    request.set_baseline_id(origin_.baseline_id);
    request.set_receiver_endpoint(receiver_endpoint_);
    request.set_receiver_process_id("recovery-process");
    request.set_request_id("request");
    wire::PrepareRecoveryResponse response;
    grpc::ClientContext first;
    EXPECT_FALSE(stub->PrepareRecoveryV2(&first, request, &response).ok());
    const auto streams = sender_->GetSnapshot();
    ASSERT_EQ(1, streams.size());
    EXPECT_NE(MetadataReplicationState::kRecovering, streams.front().state);
    for (const auto &directory : directories) {
        ASSERT_TRUE(std::filesystem::remove(directory));
        ASSERT_TRUE(std::filesystem::create_directory(directory));
    }
    grpc::ClientContext retry;
    response.Clear();
    ASSERT_TRUE(stub->PrepareRecoveryV2(&retry, request, &response).ok());
    EXPECT_EQ(wire::OK, response.status().code());
}

TEST_F(MetadataBootstrapTest, ReceiptCannotAcknowledgeChangesNeverOfferedToThisRecovery) {
    auto stub = wire::MetadataReplicationService::NewStub(
        grpc::CreateChannel(source_endpoint_, grpc::InsecureChannelCredentials()));
    wire::PrepareRecoveryRequest request;
    request.set_group_id(origin_.group_id);
    request.set_baseline_id(origin_.baseline_id);
    request.set_receiver_endpoint(receiver_endpoint_);
    request.set_receiver_process_id("recovery-process");
    request.set_request_id("request");
    wire::PrepareRecoveryResponse prepared;
    grpc::ClientContext prepare_context;
    ASSERT_TRUE(stub->PrepareRecoveryV2(&prepare_context, request, &prepared).ok());
    ASSERT_EQ(wire::OK, prepared.status().code());
    Update("not-yet-offered");
    const auto lane = HashKey(1) % origin_.lane_count;
    const auto before = buffer_->Stats(origin_.instance_id).lanes[lane].acknowledged_sequence;
    wire::PullRecoveryRequest pull;
    pull.set_recovery_token(prepared.recovery_token());
    pull.set_instance_id(origin_.instance_id);
    pull.set_lane_id(lane);
    pull.set_received_sequence(before + 1);
    wire::PullRecoveryResponse response;
    grpc::ClientContext pull_context;
    ASSERT_TRUE(stub->PullRecovery(&pull_context, pull, &response).ok());
    EXPECT_EQ(wire::NEEDS_BOOTSTRAP, response.status().code());
    EXPECT_EQ(before, buffer_->Stats(origin_.instance_id).lanes[lane].acknowledged_sequence);
}

TEST_F(MetadataBootstrapTest, FinishReplyCanBeRetriedWithoutRepeatingPeerSwitch) {
    auto stub = wire::MetadataReplicationService::NewStub(
        grpc::CreateChannel(source_endpoint_, grpc::InsecureChannelCredentials()));
    wire::PrepareRecoveryRequest request;
    request.set_group_id(origin_.group_id);
    request.set_baseline_id(origin_.baseline_id);
    request.set_receiver_endpoint(receiver_endpoint_);
    request.set_receiver_process_id("recovery-process");
    request.set_request_id("request");
    wire::PrepareRecoveryResponse prepared;
    grpc::ClientContext first;
    ASSERT_TRUE(stub->PrepareRecoveryV2(&first, request, &prepared).ok());
    ASSERT_EQ(wire::OK, prepared.status().code());
    wire::FinishRecoveryRequest finish;
    finish.set_recovery_token(prepared.recovery_token());
    allow_selection_.store(false);
    grpc::ClientContext rejected;
    wire::FinishRecoveryResponse refused;
    ASSERT_TRUE(stub->FinishRecovery(&rejected, finish, &refused).ok());
    ASSERT_EQ(wire::NOT_READY, refused.status().code());
    ASSERT_EQ(1, selections_.load());
    allow_selection_.store(true);
    for (int i = 0; i < 2; ++i) {
        grpc::ClientContext context;
        wire::FinishRecoveryResponse response;
        ASSERT_TRUE(stub->FinishRecovery(&context, finish, &response).ok());
        EXPECT_EQ(wire::OK, response.status().code());
        EXPECT_EQ(2, selections_.load());
    }
}

} // namespace
} // namespace kv_cache_manager
