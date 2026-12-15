#include <chrono>
#include <cstddef>
#include <functional>
#include <future>
#include <grpcpp/grpcpp.h>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/master/common/request_context.h"
#include "src/master/common/unittest.h"
#include "src/master/config/cache_config.h"
#include "src/master/config/cache_reclaim_strategy.h"
#include "src/master/config/instance_group.h"
#include "src/master/config/registry_manager.h"
#include "src/master/data_storage/data_storage_backend.h"
#include "src/master/data_storage/data_storage_manager.h"
#include "src/master/manager/cache_manager.h"
#include "src/master/manager/kv_meta_manager.h"
#include "src/master/manager/startup_config_loader.h"
#include "src/master/metrics/metrics_registry.h"
#include "src/master/protocol/protobuf/kv_meta_service.grpc.pb.h"
#include "src/master/protocol/protobuf/meta_service.grpc.pb.h"
#include "src/master/service/grpc_service/kv_meta_service_grpc.h"
#include "src/master/service/grpc_service/meta_service_grpc.h"
#include "src/master/service/kv_meta_service_impl.h"
#include "src/master/service/meta_service_impl.h"
#include "src/master/service/service_request_executor.h"

namespace kv_cache_manager {
namespace {

using namespace std::chrono_literals;

class TestPaceBackend : public DataStorageBackend {
public:
    explicit TestPaceBackend(std::shared_ptr<MetricsRegistry> metrics_registry)
        : DataStorageBackend(std::move(metrics_registry)) {}

    DataStorageType GetType() override { return DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL; }
    bool Available() override { return IsOpen() && IsAvailable(); }
    double GetStorageUsageRatio(const std::string &) const override { return 0.0; }
    ErrorCode DoOpen(const StorageConfig &, const std::string &) override {
        SetOpen(true);
        SetAvailable(true);
        return EC_OK;
    }
    ErrorCode Close() override {
        SetOpen(false);
        SetAvailable(false);
        return EC_OK;
    }
    std::vector<std::pair<ErrorCode, DataStorageUri>> Create(const std::vector<std::string> &keys,
                                                             std::size_t size,
                                                             const std::string &,
                                                             std::function<void()> cb) override {
        std::vector<std::pair<ErrorCode, DataStorageUri>> result;
        result.reserve(keys.size());
        {
            std::lock_guard lock(mutex_);
            for (std::size_t i = 0; i < keys.size(); ++i) {
                DataStorageUri uri;
                uri.SetProtocol(kTairMempoolUriScheme);
                uri.SetPath("/" + std::to_string(next_offset_++));
                uri.SetParam("media_type", "0");
                uri.SetParam("node_id", "1");
                uri.SetParam("range_id", "0");
                uri.SetParam("size", std::to_string(size));
                values_.try_emplace(uri.GetPath(), size, '\0');
                result.emplace_back(EC_OK, std::move(uri));
            }
        }
        if (cb) {
            cb();
        }
        return result;
    }

    std::vector<ErrorCode>
    Delete(const std::vector<DataStorageUri> &storage_uris, const std::string &, std::function<void()> cb) override {
        std::vector<ErrorCode> results;
        {
            std::lock_guard lock(mutex_);
            for (const auto &uri : storage_uris) {
                results.push_back(values_.erase(uri.GetPath()) ? EC_OK : EC_NOENT);
            }
        }
        if (cb) {
            cb();
        }
        return results;
    }
    std::vector<bool> Exist(const std::vector<DataStorageUri> &uris) override {
        std::lock_guard lock(mutex_);
        std::vector<bool> exists;
        for (const auto &uri : uris) {
            exists.push_back(values_.count(uri.GetPath()) != 0);
        }
        return exists;
    }

    void Write(const DataStorageUri &uri, const std::string &bytes) {
        std::lock_guard lock(mutex_);
        values_.at(uri.GetPath()) = bytes;
    }

    std::optional<std::string> Read(const DataStorageUri &uri) {
        std::lock_guard lock(mutex_);
        const auto it = values_.find(uri.GetPath());
        return it == values_.end() ? std::nullopt : std::optional(it->second);
    }
    std::vector<ErrorCode> Lock(const std::vector<DataStorageUri> &uris) override {
        return std::vector<ErrorCode>(uris.size(), EC_OK);
    }
    std::vector<ErrorCode> UnLock(const std::vector<DataStorageUri> &uris) override {
        return std::vector<ErrorCode>(uris.size(), EC_OK);
    }

private:
    std::mutex mutex_;
    std::uint64_t next_offset_ = 1;
    std::unordered_map<std::string, std::string> values_;
};

class KvMetaServiceImplTest : public TESTBASE {
protected:
    void SetUp() override {
        metrics_registry_ = std::make_shared<MetricsRegistry>();
        registry_manager_ = std::make_shared<RegistryManager>("", metrics_registry_);
        ASSERT_TRUE(registry_manager_->Init());
        ASSERT_EQ(EC_OK, registry_manager_->DoRecover());

        cache_manager_ = std::make_shared<CacheManager>(metrics_registry_, registry_manager_);
        ASSERT_TRUE(cache_manager_->Init());

        StartupConfigLoader loader;
        ASSERT_TRUE(loader.Init(registry_manager_));
        ASSERT_TRUE(loader.Load(""));

        auto pace_spec = std::make_shared<TairMemPoolStorageSpec>();
        pace_spec->set_domain("test-pace");
        pace_ = std::make_shared<TestPaceBackend>(metrics_registry_);
        ASSERT_EQ(EC_OK,
                  pace_->Open(StorageConfig(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, kStorageName, pace_spec),
                              setup_context_.trace_id()));
        registry_manager_->data_storage_manager()->storage_map_[kStorageName] = pace_;
        const auto [group_ec, group] = registry_manager_->GetInstanceGroup(&setup_context_, "default");
        ASSERT_EQ(EC_OK, group_ec);
        ASSERT_TRUE(group);
        InstanceGroup updated(*group);
        updated.set_storage_candidates({kStorageName});
        updated.set_version(group->version() + 1);
        ASSERT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(&setup_context_, updated, group->version()));

        kv_meta_manager_ = std::make_shared<KvMetaManager>(cache_manager_, registry_manager_);
        ASSERT_TRUE(kv_meta_manager_->Init());
        ASSERT_EQ(EC_OK, kv_meta_manager_->DoRecover());
        ASSERT_EQ(EC_OK,
                  kv_meta_manager_->RegisterInstance(&setup_context_, "default", kInstanceId, "service-test").first);
        service_ = std::make_shared<KvMetaServiceImpl>(cache_manager_, kv_meta_manager_, nullptr);
    }

    void TearDown() override {
        service_.reset();
        if (kv_meta_manager_) {
            kv_meta_manager_->Shutdown();
        }
        kv_meta_manager_.reset();
        cache_manager_.reset();
        registry_manager_.reset();
        metrics_registry_.reset();
    }

    static constexpr const char *kInstanceId = "embedding-service-instance";
    static constexpr const char *kStorageName = "pace_test";
    RequestContext setup_context_{"kv_meta_service_setup"};
    std::shared_ptr<MetricsRegistry> metrics_registry_;
    std::shared_ptr<RegistryManager> registry_manager_;
    std::shared_ptr<CacheManager> cache_manager_;
    std::shared_ptr<KvMetaManager> kv_meta_manager_;
    std::shared_ptr<TestPaceBackend> pace_;
    std::shared_ptr<KvMetaServiceImpl> service_;
};

class KvMetaFinalizerDispatchTest : public KvMetaServiceImplTest {
protected:
    void SetUp() override {
        ASSERT_NO_FATAL_FAILURE(KvMetaServiceImplTest::SetUp());
        executor_ = std::make_shared<ServiceRequestExecutor>();
        ASSERT_TRUE(executor_->Init(1, 1));
        auto meta_impl =
            std::make_shared<MetaServiceImpl>(cache_manager_, nullptr, nullptr, MetaServiceImpl::AccessLogOptions{});
        meta_ = std::make_unique<MetaServiceGRpc>(metrics_registry_, meta_impl, registry_manager_, executor_);
        kv_meta_ = std::make_unique<KvMetaServiceGRpc>(metrics_registry_, service_);
        meta_->Init();
        kv_meta_->Init();
        grpc::ServerBuilder builder;
        int port = 0;
        builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
        ASSERT_TRUE(meta_->RegisterAsyncServices(builder, 1, kv_meta_.get()));
        server_ = builder.BuildAndStart();
        ASSERT_NE(nullptr, server_);
        meta_->StartAccepting();
        auto channel = grpc::CreateChannel("127.0.0.1:" + std::to_string(port), grpc::InsecureChannelCredentials());
        regular_ = proto::meta::MetaService::NewStub(channel);
        objects_ = proto::kv_meta::MetaService::NewStub(channel);
    }

    void TearDown() override {
        ReleaseWorker();
        if (meta_) {
            meta_->StopAccepting();
        }
        if (server_) {
            server_->Shutdown();
        }
        if (executor_) {
            executor_->CloseAdmission();
            executor_->Drain();
        }
        if (meta_) {
            meta_->WaitForCalls();
            meta_->ShutdownCompletionQueueAndJoin();
        }
        server_.reset();
        meta_.reset();
        kv_meta_.reset();
        KvMetaServiceImplTest::TearDown();
    }

    struct Session {
        std::string key;
        DataStorageUri allocated;
        proto::kv_meta::PutFinishRequest finish;
    };

    static constexpr const char *kBytes = "exact-dispatch-test-payload";

    void StartSession(Session &session, const std::string &key, bool commit) {
        namespace api = proto::kv_meta;
        session.key = key;
        const std::string bytes = kBytes;
        api::PutStartRequest start;
        start.set_trace_id("put-start");
        start.set_instance_id(kInstanceId);
        start.set_write_timeout_seconds(30);
        start.add_keys(key);
        start.add_value_sizes(bytes.size());
        api::PutStartResponse started;
        ASSERT_TRUE(Call(*objects_, &api::MetaService::Stub::PutStart, start, started).ok());
        ASSERT_EQ(api::OK, started.header().status().code());
        ASSERT_FALSE(started.write_session_id().empty());
        ASSERT_EQ(1, started.locations_size());
        ASSERT_EQ(1, started.locations(0).location_specs_size());
        session.allocated = DataStorageUri(started.locations(0).location_specs(0).uri());
        ASSERT_TRUE(pace_->Read(session.allocated).has_value());
        if (commit) {
            pace_->Write(session.allocated, bytes);
        }
        session.finish.set_trace_id("put-finish-" + key);
        session.finish.set_instance_id(kInstanceId);
        session.finish.set_write_session_id(started.write_session_id());
        session.finish.mutable_success_keys()->add_values(commit);
    }

    void CheckResult(const Session &session, bool commit) {
        namespace api = proto::kv_meta;
        api::GetRequest get;
        get.set_trace_id("get");
        get.set_instance_id(kInstanceId);
        get.set_query_type(api::QT_BATCH_GET);
        get.add_keys(session.key);
        api::GetResponse read;
        ASSERT_TRUE(Call(*objects_, &api::MetaService::Stub::Get, get, read).ok());
        ASSERT_EQ(api::OK, read.header().status().code());
        ASSERT_EQ(1, read.hit_mask().values_size());
        EXPECT_EQ(commit, read.hit_mask().values(0));
        if (commit) {
            ASSERT_EQ(1, read.locations_size());
            ASSERT_EQ(1, read.locations(0).location_specs_size());
            EXPECT_EQ(std::string(kBytes), pace_->Read(DataStorageUri(read.locations(0).location_specs(0).uri())));
        } else {
            EXPECT_FALSE(pace_->Read(session.allocated).has_value());
        }
    }

    void BlockWorker() {
        auto entered = std::make_shared<std::promise<void>>();
        auto entered_future = entered->get_future();
        auto release = release_worker_.get_future().share();
        const auto prime_worker = executor_->TrySubmit({
            [entered, release](auto) {
                entered->set_value();
                release.wait();
            },
            [](auto) {},
        });
        ASSERT_EQ(ServiceRequestExecutor::SubmitResult::kAccepted, prime_worker);
        ASSERT_EQ(std::future_status::ready, entered_future.wait_for(5s));
    }

    void CheckFinishWithFullQueue(bool commit) {
        namespace api = proto::kv_meta;
        Session reserved, retry;
        ASSERT_NO_FATAL_FAILURE(StartSession(reserved, "reserved", !commit));
        ASSERT_NO_FATAL_FAILURE(StartSession(retry, "retry", commit));
        ASSERT_NE(reserved.finish.write_session_id(), retry.finish.write_session_id());
        ASSERT_NO_FATAL_FAILURE(BlockWorker());

        using MetaStub = proto::meta::MetaService::Stub;
        proto::meta::GetClusterInfoRequest cluster;
        cluster.set_trace_id("fill-regular-queue");
        auto ordinary = std::async(std::launch::async, [this, &cluster] {
            proto::meta::GetClusterInfoResponse response;
            return Call(*regular_, &MetaStub::GetClusterInfo, cluster, response, 10s);
        });
        EXPECT_TRUE(WaitForQueueDepth(1));
        proto::meta::GetClusterInfoResponse rejected;
        EXPECT_TRUE(Call(*regular_, &MetaStub::GetClusterInfo, cluster, rejected).ok());
        EXPECT_EQ(proto::meta::SERVICE_BUSY, rejected.header().status().code());

        api::CommonResponse finished;
        auto finalizer = std::async(std::launch::async, [this, &reserved, &finished] {
            return Call(*objects_, &api::MetaService::Stub::PutFinish, reserved.finish, finished, 10s);
        });
        EXPECT_TRUE(WaitForQueueDepth(2));
        api::CommonResponse rejected_finish;
        EXPECT_TRUE(Call(*objects_, &api::MetaService::Stub::PutFinish, retry.finish, rejected_finish).ok());
        EXPECT_EQ(api::SERVICE_BUSY, rejected_finish.header().status().code());
        EXPECT_EQ(2u, executor_->GetSnapshot().queued);

        ReleaseWorker();
        EXPECT_TRUE(ordinary.get().ok());
        ASSERT_TRUE(finalizer.get().ok());
        ASSERT_EQ(api::OK, finished.header().status().code());

        ASSERT_NO_FATAL_FAILURE(CheckResult(reserved, !commit));
        EXPECT_TRUE(pace_->Read(retry.allocated).has_value());
        api::CommonResponse retried;
        ASSERT_TRUE(Call(*objects_, &api::MetaService::Stub::PutFinish, retry.finish, retried).ok());
        ASSERT_EQ(api::OK, retried.header().status().code());
        CheckResult(retry, commit);
    }

    void CheckFinishAfterDisconnect(bool commit, bool cancel) {
        Session session;
        ASSERT_NO_FATAL_FAILURE(StartSession(session, "queued", commit));
        ASSERT_NO_FATAL_FAILURE(BlockWorker());
        grpc::ClientContext context;
        context.set_deadline(std::chrono::system_clock::now() + (cancel ? 10s : 750ms));
        auto result = std::async(std::launch::async, [&] {
            proto::kv_meta::CommonResponse response;
            return objects_->PutFinish(&context, session.finish, &response);
        });
        EXPECT_TRUE(WaitForQueueDepth(1));
        if (cancel) {
            context.TryCancel();
        }
        const auto expected = cancel ? grpc::StatusCode::CANCELLED : grpc::StatusCode::DEADLINE_EXCEEDED;
        EXPECT_EQ(expected, result.get().error_code());
        EXPECT_EQ(1u, executor_->GetSnapshot().queued);
        EXPECT_TRUE(pace_->Read(session.allocated).has_value());
        ReleaseWorker();
        executor_->Drain();
        CheckResult(session, commit);
    }

private:
    template <typename Stub, typename Request, typename Response>
    static grpc::Status Call(Stub &stub,
                             grpc::Status (Stub::*method)(grpc::ClientContext *, const Request &, Response *),
                             const Request &request,
                             Response &response,
                             std::chrono::milliseconds timeout = 2s) {
        grpc::ClientContext context;
        context.set_deadline(std::chrono::system_clock::now() + timeout);
        return (stub.*method)(&context, request, &response);
    }

    bool WaitForQueueDepth(std::size_t depth) {
        const auto deadline = std::chrono::steady_clock::now() + 2s;
        do {
            if (executor_->GetSnapshot().queued == depth) {
                return true;
            }
            std::this_thread::sleep_for(1ms);
        } while (std::chrono::steady_clock::now() < deadline);
        return false;
    }

    void ReleaseWorker() {
        if (!worker_released_) {
            release_worker_.set_value();
            worker_released_ = true;
        }
    }

    std::promise<void> release_worker_;
    bool worker_released_ = false;
    std::shared_ptr<ServiceRequestExecutor> executor_;
    std::unique_ptr<KvMetaServiceGRpc> kv_meta_;
    std::unique_ptr<MetaServiceGRpc> meta_;
    std::unique_ptr<grpc::Server> server_;
    std::unique_ptr<proto::meta::MetaService::Stub> regular_;
    std::unique_ptr<proto::kv_meta::MetaService::Stub> objects_;
};

TEST_F(KvMetaFinalizerDispatchTest, CommitsRealSessionOverFullRegularQueue) { CheckFinishWithFullQueue(true); }

TEST_F(KvMetaFinalizerDispatchTest, RollsBackRealSessionOverFullRegularQueue) { CheckFinishWithFullQueue(false); }

TEST_F(KvMetaFinalizerDispatchTest, CommitsAfterQueuedRpcDeadline) { CheckFinishAfterDisconnect(true, false); }

TEST_F(KvMetaFinalizerDispatchTest, RollsBackAfterQueuedRpcDeadline) { CheckFinishAfterDisconnect(false, false); }

TEST_F(KvMetaFinalizerDispatchTest, CommitsAfterQueuedRpcCancellation) { CheckFinishAfterDisconnect(true, true); }

TEST_F(KvMetaFinalizerDispatchTest, RollsBackAfterQueuedRpcCancellation) { CheckFinishAfterDisconnect(false, true); }

TEST_F(KvMetaServiceImplTest, DynamicSizeProtocolIsAlignedAndFinishFailsClosed) {
    proto::kv_meta::PutStartRequest start_request;
    start_request.set_trace_id("put-start");
    start_request.set_instance_id(kInstanceId);
    start_request.add_keys("emb-17");
    start_request.add_keys("emb-33");
    start_request.add_value_sizes(17);
    start_request.add_value_sizes(33);
    start_request.set_write_timeout_seconds(30);
    proto::kv_meta::PutStartResponse start_response;
    RequestContext start_context(start_request.trace_id());
    service_->PutStart(&start_context, &start_request, &start_response);

    ASSERT_EQ(proto::kv_meta::OK, start_response.header().status().code());
    ASSERT_EQ(2, start_response.key_mask().values_size());
    EXPECT_FALSE(start_response.key_mask().values(0));
    EXPECT_FALSE(start_response.key_mask().values(1));
    ASSERT_EQ(2, start_response.locations_size());
    EXPECT_EQ(17, start_response.locations(0).value_size());
    EXPECT_EQ(33, start_response.locations(1).value_size());
    ASSERT_FALSE(start_response.write_session_id().empty());

    proto::kv_meta::PutFinishRequest finish_request;
    finish_request.set_trace_id("put-finish");
    finish_request.set_instance_id(kInstanceId);
    finish_request.set_write_session_id(start_response.write_session_id());

    // An absent mask cannot accidentally commit the session.
    proto::kv_meta::CommonResponse absent_mask_response;
    RequestContext absent_mask_context("finish-absent-mask");
    service_->PutFinish(&absent_mask_context, &finish_request, &absent_mask_response);
    EXPECT_EQ(proto::kv_meta::INVALID_ARGUMENT, absent_mask_response.header().status().code());

    // A present but misaligned mask is rejected without consuming the session.
    finish_request.mutable_success_keys()->add_values(true);
    proto::kv_meta::CommonResponse short_mask_response;
    RequestContext short_mask_context("finish-short-mask");
    service_->PutFinish(&short_mask_context, &finish_request, &short_mask_response);
    EXPECT_EQ(proto::kv_meta::SIZE_MISMATCH, short_mask_response.header().status().code());

    finish_request.mutable_success_keys()->add_values(true);
    proto::kv_meta::CommonResponse finish_response;
    RequestContext finish_context(finish_request.trace_id());
    service_->PutFinish(&finish_context, &finish_request, &finish_response);
    ASSERT_EQ(proto::kv_meta::OK, finish_response.header().status().code());

    proto::kv_meta::GetRequest get_request;
    get_request.set_trace_id("get");
    get_request.set_instance_id(kInstanceId);
    get_request.set_query_type(proto::kv_meta::QT_BATCH_GET);
    get_request.add_keys("emb-17");
    get_request.add_keys("missing");
    get_request.add_keys("emb-33");
    proto::kv_meta::GetResponse get_response;
    RequestContext get_context(get_request.trace_id());
    service_->Get(&get_context, &get_request, &get_response);

    ASSERT_EQ(proto::kv_meta::OK, get_response.header().status().code());
    ASSERT_EQ(3, get_response.locations_size());
    ASSERT_EQ(3, get_response.hit_mask().values_size());
    EXPECT_TRUE(get_response.hit_mask().values(0));
    EXPECT_FALSE(get_response.hit_mask().values(1));
    EXPECT_TRUE(get_response.hit_mask().values(2));
    EXPECT_EQ(17, get_response.locations(0).value_size());
    EXPECT_EQ(0, get_response.locations(1).value_size());
    EXPECT_EQ(33, get_response.locations(2).value_size());

    proto::kv_meta::PutStartRequest wrong_size_request;
    wrong_size_request.set_trace_id("put-existing-wrong-size");
    wrong_size_request.set_instance_id(kInstanceId);
    wrong_size_request.add_keys("emb-17");
    wrong_size_request.add_value_sizes(18);
    wrong_size_request.set_write_timeout_seconds(30);
    proto::kv_meta::PutStartResponse wrong_size_response;
    RequestContext wrong_size_context(wrong_size_request.trace_id());
    service_->PutStart(&wrong_size_context, &wrong_size_request, &wrong_size_response);
    EXPECT_EQ(proto::kv_meta::SIZE_MISMATCH, wrong_size_response.header().status().code());
    EXPECT_TRUE(wrong_size_response.write_session_id().empty());
    EXPECT_TRUE(wrong_size_response.locations().empty());
}

TEST_F(KvMetaServiceImplTest, UserDataPublishesOnlyWithItsSuccessfulObjectGeneration) {
    constexpr auto OK = proto::kv_meta::OK;
    constexpr auto INVALID_ARGUMENT = proto::kv_meta::INVALID_ARGUMENT;
    const auto put = [&](const proto::kv_meta::PutStartRequest &request) {
        proto::kv_meta::PutStartResponse response;
        RequestContext context("put-userdata");
        service_->PutStart(&context, &request, &response);
        return response;
    };
    const auto finish = [&](const std::string &session, bool success) {
        proto::kv_meta::PutFinishRequest request;
        request.set_instance_id(kInstanceId);
        request.set_write_session_id(session);
        request.mutable_success_keys()->add_values(success);
        proto::kv_meta::CommonResponse response;
        RequestContext context("finish-userdata");
        service_->PutFinish(&context, &request, &response);
        return response.header().status().code();
    };
    const auto get = [&] {
        proto::kv_meta::GetRequest request;
        request.set_instance_id(kInstanceId);
        request.add_keys("first");
        request.add_keys("old");
        request.add_keys("failed");
        proto::kv_meta::GetResponse response;
        RequestContext context("get-userdata");
        service_->Get(&context, &request, &response);
        return response;
    };

    proto::kv_meta::PutStartRequest first;
    first.set_instance_id(kInstanceId);
    first.set_write_timeout_seconds(30);
    first.add_keys("first");
    first.add_value_sizes(4096);
    auto *data = first.add_user_data();
    data->set_userdata1(0);
    data->set_userdata2(std::string(257, 'a'));
    EXPECT_EQ(INVALID_ARGUMENT, put(first).header().status().code());
    first.mutable_user_data(0)->set_userdata2("");
    const auto pending = put(first);
    ASSERT_EQ(OK, pending.header().status().code());
    ASSERT_EQ(1, pending.locations_size());
    EXPECT_FALSE(pending.locations(0).has_user_data());
    EXPECT_FALSE(get().hit_mask().values(0));
    ASSERT_EQ(OK, finish(pending.write_session_id(), true));

    proto::kv_meta::PutStartRequest legacy = first;
    legacy.set_keys(0, "old");
    legacy.clear_user_data();
    const auto old = put(legacy);
    ASSERT_EQ(OK, old.header().status().code());
    ASSERT_EQ(OK, finish(old.write_session_id(), true));

    proto::kv_meta::PutStartRequest mixed = first;
    mixed.mutable_user_data(0)->set_userdata1(1009);
    mixed.add_keys("failed");
    mixed.add_value_sizes(4096);
    EXPECT_EQ(INVALID_ARGUMENT, put(mixed).header().status().code());
    mixed.add_user_data()->set_userdata1(2000);
    const auto mixed_pending = put(mixed);
    ASSERT_EQ(OK, mixed_pending.header().status().code());
    ASSERT_EQ(2, mixed_pending.key_mask().values_size());
    EXPECT_TRUE(mixed_pending.key_mask().values(0));
    EXPECT_FALSE(mixed_pending.key_mask().values(1));
    ASSERT_EQ(1, mixed_pending.locations_size());
    ASSERT_EQ(OK, finish(mixed_pending.write_session_id(), false));

    const auto readback = get();
    ASSERT_EQ(OK, readback.header().status().code());
    ASSERT_EQ(3, readback.locations_size());
    const auto &committed = readback.locations(0);
    EXPECT_EQ(4096, committed.value_size());
    ASSERT_TRUE(committed.has_user_data());
    EXPECT_EQ(proto::kv_meta::ObjectUserData::kUserdata1, committed.user_data().userdata1_field_case());
    EXPECT_EQ(0, committed.user_data().userdata1());
    EXPECT_EQ(proto::kv_meta::ObjectUserData::kUserdata2, committed.user_data().userdata2_field_case());
    EXPECT_EQ("", committed.user_data().userdata2());
    EXPECT_EQ(pending.locations(0).location_specs(0).uri(), committed.location_specs(0).uri());
    EXPECT_TRUE(readback.hit_mask().values(1));
    EXPECT_FALSE(readback.locations(1).has_user_data());
    EXPECT_FALSE(readback.hit_mask().values(2));
    EXPECT_FALSE(readback.locations(2).has_user_data());
}

TEST_F(KvMetaServiceImplTest, IndependentLeaderGateRejectsRequests) {
    service_->DisableLeaderOnlyRequests();

    proto::kv_meta::GetRequest request;
    request.set_trace_id("standby-get");
    request.set_instance_id(kInstanceId);
    request.add_keys("key");
    proto::kv_meta::GetResponse response;
    RequestContext context(request.trace_id());
    service_->Get(&context, &request, &response);

    EXPECT_EQ(proto::kv_meta::SERVER_NOT_LEADER, response.header().status().code());
    EXPECT_TRUE(response.locations().empty());

    service_->WaitForAllLeaderOnlyRequestsToComplete();
}

TEST_F(KvMetaServiceImplTest, UnsupportedGetFieldsAreRejectedWithoutManagerMutation) {
    proto::kv_meta::GetRequest get_request;
    get_request.set_trace_id("get-with-meta");
    get_request.set_instance_id(kInstanceId);
    get_request.add_keys("key");
    get_request.add_metas()->set_key("future-filter");
    proto::kv_meta::GetResponse get_response;
    RequestContext get_context(get_request.trace_id());
    service_->Get(&get_context, &get_request, &get_response);
    EXPECT_EQ(proto::kv_meta::UNSUPPORTED, get_response.header().status().code());
}

TEST_F(KvMetaServiceImplTest, OversizedRequestShapesAreRejectedAtTheRpcBoundary) {
    proto::kv_meta::GetRequest get_request;
    get_request.set_instance_id(kInstanceId);
    for (std::size_t i = 0; i <= kv_meta_manager_->limits().max_batch_items; ++i) {
        get_request.add_keys("key-" + std::to_string(i));
    }
    proto::kv_meta::GetResponse get_response;
    RequestContext get_context("oversized-get");
    service_->Get(&get_context, &get_request, &get_response);
    EXPECT_EQ(proto::kv_meta::INVALID_ARGUMENT, get_response.header().status().code());
    EXPECT_TRUE(get_response.locations().empty());

    proto::kv_meta::PutStartRequest start_request;
    start_request.set_instance_id(kInstanceId);
    start_request.add_keys("key");
    start_request.set_write_timeout_seconds(30);
    proto::kv_meta::PutStartResponse start_response;
    RequestContext start_context("misaligned-start");
    service_->PutStart(&start_context, &start_request, &start_response);
    EXPECT_EQ(proto::kv_meta::INVALID_ARGUMENT, start_response.header().status().code());
    EXPECT_TRUE(start_response.write_session_id().empty());

    proto::kv_meta::RemoveRequest remove_request;
    remove_request.set_instance_id(kInstanceId);
    remove_request.add_keys(std::string(kv_meta_manager_->limits().max_key_bytes + 1, 'k'));
    proto::kv_meta::CommonResponse remove_response;
    RequestContext remove_context("oversized-remove");
    service_->Remove(&remove_context, &remove_request, &remove_response);
    EXPECT_EQ(proto::kv_meta::INVALID_ARGUMENT, remove_response.header().status().code());

    proto::kv_meta::PutFinishRequest finish_request;
    finish_request.set_instance_id(kInstanceId);
    finish_request.set_write_session_id("not-looked-up");
    for (std::size_t i = 0; i <= kv_meta_manager_->limits().max_batch_items; ++i) {
        finish_request.mutable_success_keys()->add_values(true);
    }
    proto::kv_meta::CommonResponse finish_response;
    RequestContext finish_context("oversized-finish");
    service_->PutFinish(&finish_context, &finish_request, &finish_response);
    EXPECT_EQ(proto::kv_meta::INVALID_ARGUMENT, finish_response.header().status().code());

    finish_request.mutable_success_keys()->clear_values();
    finish_request.mutable_success_keys()->add_values(true);
    finish_request.set_write_session_id(std::string(kv_meta_manager_->limits().max_write_session_id_bytes + 1, 's'));
    proto::kv_meta::CommonResponse oversized_session_response;
    RequestContext oversized_session_context("oversized-finish-session");
    service_->PutFinish(&oversized_session_context, &finish_request, &oversized_session_response);
    EXPECT_EQ(proto::kv_meta::INVALID_ARGUMENT, oversized_session_response.header().status().code());
}

TEST_F(KvMetaServiceImplTest, RemoveDoesNotFreeAnActiveReservation) {
    proto::kv_meta::PutStartRequest start_request;
    start_request.set_trace_id("active-remove-start");
    start_request.set_instance_id(kInstanceId);
    start_request.add_keys("active-remove");
    start_request.add_value_sizes(17);
    start_request.set_write_timeout_seconds(30);
    proto::kv_meta::PutStartResponse start_response;
    RequestContext start_context(start_request.trace_id());
    service_->PutStart(&start_context, &start_request, &start_response);
    ASSERT_EQ(proto::kv_meta::OK, start_response.header().status().code());

    proto::kv_meta::RemoveRequest remove_request;
    remove_request.set_trace_id("active-remove-request");
    remove_request.set_instance_id(kInstanceId);
    remove_request.add_keys("active-remove");
    proto::kv_meta::CommonResponse remove_response;
    RequestContext remove_context(remove_request.trace_id());
    service_->Remove(&remove_context, &remove_request, &remove_response);
    EXPECT_EQ(proto::kv_meta::WRITE_IN_PROGRESS, remove_response.header().status().code());

    proto::kv_meta::PutFinishRequest finish_request;
    finish_request.set_trace_id("active-remove-finish");
    finish_request.set_instance_id(kInstanceId);
    finish_request.set_write_session_id(start_response.write_session_id());
    finish_request.mutable_success_keys()->add_values(true);
    proto::kv_meta::CommonResponse finish_response;
    RequestContext finish_context(finish_request.trace_id());
    service_->PutFinish(&finish_context, &finish_request, &finish_response);
    EXPECT_EQ(proto::kv_meta::OK, finish_response.header().status().code());
}

TEST_F(KvMetaServiceImplTest, PutStartReportsAnActiveWriterWithoutClaimingACacheHit) {
    proto::kv_meta::PutStartRequest first_request;
    first_request.set_trace_id("active-put-start-first");
    first_request.set_instance_id(kInstanceId);
    first_request.add_keys("active-put-start");
    first_request.add_value_sizes(17);
    first_request.set_write_timeout_seconds(30);
    proto::kv_meta::PutStartResponse first_response;
    RequestContext first_context(first_request.trace_id());
    service_->PutStart(&first_context, &first_request, &first_response);
    ASSERT_EQ(proto::kv_meta::OK, first_response.header().status().code());
    ASSERT_FALSE(first_response.write_session_id().empty());

    proto::kv_meta::PutStartRequest second_request = first_request;
    second_request.set_trace_id("active-put-start-second");
    second_request.set_value_sizes(0, 99);
    proto::kv_meta::PutStartResponse second_response;
    RequestContext second_context(second_request.trace_id());
    service_->PutStart(&second_context, &second_request, &second_response);
    EXPECT_EQ(proto::kv_meta::WRITE_IN_PROGRESS, second_response.header().status().code());
    EXPECT_TRUE(second_response.write_session_id().empty());
    EXPECT_TRUE(second_response.key_mask().values().empty());
    EXPECT_TRUE(second_response.locations().empty());

    // The rejected contender must not consume or mutate the original writer's
    // session. It can still commit normally.
    proto::kv_meta::PutFinishRequest finish_request;
    finish_request.set_trace_id("active-put-start-finish");
    finish_request.set_instance_id(kInstanceId);
    finish_request.set_write_session_id(first_response.write_session_id());
    finish_request.mutable_success_keys()->add_values(true);
    proto::kv_meta::CommonResponse finish_response;
    RequestContext finish_context(finish_request.trace_id());
    service_->PutFinish(&finish_context, &finish_request, &finish_response);
    EXPECT_EQ(proto::kv_meta::OK, finish_response.header().status().code());

    second_request.set_value_sizes(0, 17);
    proto::kv_meta::PutStartResponse committed_response;
    RequestContext committed_context("active-put-start-committed-hit");
    service_->PutStart(&committed_context, &second_request, &committed_response);
    ASSERT_EQ(proto::kv_meta::OK, committed_response.header().status().code());
    ASSERT_EQ(1, committed_response.key_mask().values_size());
    EXPECT_TRUE(committed_response.key_mask().values(0));
    EXPECT_TRUE(committed_response.write_session_id().empty());
    EXPECT_TRUE(committed_response.locations().empty());
}

TEST_F(KvMetaServiceImplTest, InvalidReclaimConfigurationIsReportedAsServiceNotReady) {
    const auto [group_ec, current_group] = registry_manager_->GetInstanceGroup(&setup_context_, "default");
    ASSERT_EQ(EC_OK, group_ec);
    ASSERT_TRUE(current_group);
    ASSERT_TRUE(current_group->cache_config());
    ASSERT_TRUE(current_group->cache_config()->reclaim_strategy());

    auto cache_config = std::make_shared<CacheConfig>();
    ASSERT_TRUE(cache_config->FromJsonString(current_group->cache_config()->ToJsonString()));
    auto unsupported_strategy = std::make_shared<CacheReclaimStrategy>(*cache_config->reclaim_strategy());
    unsupported_strategy->set_reclaim_policy(ReclaimPolicy::POLICY_TTL);
    cache_config->set_reclaim_strategy(unsupported_strategy);
    InstanceGroup updated_group(*current_group);
    updated_group.set_cache_config(cache_config);
    updated_group.set_version(current_group->version() + 1);
    ASSERT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(&setup_context_, updated_group, current_group->version()));

    proto::kv_meta::PutStartRequest request;
    request.set_trace_id("invalid-reclaim-config");
    request.set_instance_id(kInstanceId);
    request.add_keys("new-object");
    request.add_value_sizes(17);
    request.set_write_timeout_seconds(30);
    proto::kv_meta::PutStartResponse response;
    RequestContext context(request.trace_id());
    service_->PutStart(&context, &request, &response);

    EXPECT_EQ(proto::kv_meta::SERVICE_NOT_READY, response.header().status().code());
    EXPECT_TRUE(response.write_session_id().empty());
    EXPECT_TRUE(response.locations().empty());
}

} // namespace
} // namespace kv_cache_manager
