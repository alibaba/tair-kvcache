#include <atomic>
#include <chrono>
#include <future>
#include <httplib.h>
#include <mutex>
#include <thread>
#include <vector>

#include "src/master/common/jsonizable.h"
#include "src/master/common/unittest.h"
#include "src/master/config/coordination_backend.h"
#include "src/master/config/coordination_backend_factory.h"
#include "src/master/config/coordination_nacos_backend.h"
#include "src/master/config/leader_elector.h"
#include "src/master/config/nacos_config_client.h"
#include "src/master/config/registry_storage_backend.h"
#include "src/master/config/registry_storage_backend_factory.h"

namespace kv_cache_manager {
namespace {
using Action = CoordinationBackend::LeaseAction;
using Fields = std::map<std::string, std::string>;

class NacosBackendTest : public TESTBASE {
public:
    void SetUp() override {
        server.new_task_queue = [] { return new httplib::ThreadPool(3); };
        server.Get("/nacos/v1/cs/configs", [this](const httplib::Request &req, httplib::Response &res) {
            ++reads;
            EXPECT_EQ("all", req.get_param_value("show"));
            EXPECT_EQ("ns", req.get_param_value("tenant"));
            auto id = req.get_param_value("dataId");
            std::lock_guard guard(mutex);
            if (unavailable && lose_readback) {
                res.status = 503;
                return;
            }
            auto it = rows.find(id);
            res.set_content(it == rows.end() ? "" : Jsonizable::ToJsonString(it->second), "application/json");
        });
        server.Post("/nacos/v2/cs/config", [this](const httplib::Request &req, httplib::Response &res) {
            EXPECT_EQ("ns", req.get_param_value("namespaceId"));
            EXPECT_EQ("test", req.get_param_value("group"));
            auto id = req.get_param_value("dataId");
            auto expected = req.get_header_value("casMd5");
            EXPECT_EQ(32u, expected.size());
            if (hold_request.exchange(false)) {
                pending.set_value();
                resume.get_future().wait_for(std::chrono::seconds(2));
            }
            std::lock_guard guard(mutex);
            if (reject_write || (enforce_cas && rows.count(id) && rows.at(id).at("md5") != expected)) {
                res.status = 500;
                res.set_content(R"({"code":20005})", "application/json");
                return;
            }
            if (unavailable) {
                res.status = 503;
                return;
            }
            auto token = std::to_string(++revision);
            rows[id] = {{"dataId", id},
                        {"group", "test"},
                        {"content", req.get_param_value("content")},
                        {"md5", std::string(32 - token.size(), '0') + token}};
            if (lose_response.exchange(false)) {
                res.status = 503; // Upstream committed, but the proxy lost the acknowledgement.
                unavailable = lose_readback.load();
                return;
            }
            if (hold_response.exchange(false)) {
                committed.set_value();
                resume.get_future().wait_for(std::chrono::seconds(2));
            }
            now += response_delay.load();
            res.set_content(R"({"code":0,"data":true})", "application/json");
        });
        int port = server.bind_to_any_port("127.0.0.1");
        ASSERT_GT(port, 0);
        uri = "nacos://127.0.0.1:" + std::to_string(port) + "?namespace_id=ns&group=test&cluster_name=ha";
        worker = std::thread([this] { server.listen_after_bind(); });
        server.wait_until_ready();
    }

    void TearDown() override {
        server.stop();
        if (worker.joinable()) {
            worker.join();
        }
    }

    httplib::Server server;
    std::thread worker;
    std::string uri;
    std::mutex mutex;
    std::shared_ptr<CoordinationNacosBackend> MakeBackend() {
        auto backend = std::make_shared<CoordinationNacosBackend>([this] { return now.load(); });
        EXPECT_EQ(EC_OK, backend->Init(StandardUri(uri)));
        return backend;
    }
    std::atomic<int64_t> now{10000};
    std::atomic<int64_t> response_delay{0};
    std::atomic<bool> hold_request{false};
    std::promise<void> pending;
    std::atomic<bool> hold_response{false};
    std::promise<void> committed;
    std::promise<void> resume;
    std::atomic<bool> lose_response{false};
    std::atomic<bool> lose_readback{false};
    std::atomic<bool> unavailable{false};
    std::atomic<bool> reject_write{false};
    std::atomic<int> revision{0};
    std::atomic<int> reads{0};
    bool enforce_cas = true;
    std::map<std::string, Fields> rows;
};

TEST_F(NacosBackendTest, RejectsUnconditionalServer) {
    {
        std::lock_guard guard(mutex);
        enforce_cas = false;
    }
    EXPECT_FALSE(CoordinationBackendFactory::CreateAndInitCoordinationBackend(uri));
}

TEST_F(NacosBackendTest, VersionsAndIsolation) {
    NacosConfigClient client;
    EXPECT_EQ(EC_BADARGS, client.Init(StandardUri("nacos://localhost:8848")));
    ASSERT_EQ(EC_OK, client.Init(StandardUri(uri)));
    NacosConfigClient::Record row;
    ASSERT_EQ(EC_NOENT, client.Read("id/x", row));
    ASSERT_EQ(EC_OK, client.CompareExchange("id/x", "", "a + b & %"));
    ASSERT_EQ(EC_OK, client.Read("id/x", row));
    EXPECT_EQ("a + b & %", row.content);
    EXPECT_EQ(EC_MISMATCH, client.CompareExchange("id/x", "", "duplicate"));
    EXPECT_EQ(EC_OK, client.CompareExchange("id/x", row.version, "second"));
    EXPECT_EQ(EC_MISMATCH, client.CompareExchange("id/x", row.version, "stale"));
    ASSERT_EQ(EC_OK, client.Read("id/x", row));
    EXPECT_EQ("second", row.content);
    EXPECT_EQ(EC_NOENT, client.Read("id.2fx", row));
    EXPECT_EQ(EC_BADARGS, client.CompareExchange("id", "", std::string(102401, 'x')));
    ASSERT_EQ(EC_OK, client.Init(StandardUri(uri + "2")));
    EXPECT_EQ(EC_NOENT, client.Read("id/x", row));
}

TEST_F(NacosBackendTest, SkippedPollAndFailedPublishCannotExtendLease) {
    auto backend = MakeBackend();
    LeaderElector elector(backend, "key", "owner", 30000, 100);
    elector.ConfigureFencedElection([] { return true; }, {});
    const auto wall = TimestampUtil::GetCurrentTimeUs();
    elector.DoWorkLoop(wall);
    elector.ReconcileState();
    ASSERT_GT(elector.ReadyEpoch(), 0u);
    const auto deadline = elector.GetLeaseExpirationTime();
    const auto writes = revision.load();

    now += 5999;
    elector.DoWorkLoop(wall + 5999000);
    EXPECT_EQ(writes, revision.load());
    EXPECT_EQ(deadline, elector.GetLeaseExpirationTime());
    now += 1;
    unavailable = true;
    elector.DoWorkLoop(wall + 6000000);
    EXPECT_TRUE(elector.IsLeader());
    EXPECT_EQ(deadline, elector.GetLeaseExpirationTime());
    unavailable = false;
    now += 999;
    elector.DoWorkLoop(wall + 6999000);
    EXPECT_EQ(writes, revision.load());
    EXPECT_EQ(deadline, elector.GetLeaseExpirationTime());
    now += 1;
    elector.DoWorkLoop(wall + 7000000);
    EXPECT_EQ(writes + 1, revision.load());
    EXPECT_EQ(deadline + 7000000, elector.GetLeaseExpirationTime());

    // Advance only the monotonic clock. No loop tick or wall-clock expiry.
    now += 30000;
    EXPECT_FALSE(elector.IsLeader());
    EXPECT_EQ(0u, elector.ReadyEpoch());
    EXPECT_FALSE(elector.DoCheckLeaseTimeout(wall));
    EXPECT_EQ(-1, elector.GetLeaseExpirationTime());
}

TEST_F(NacosBackendTest, LateSuccessCannotReviveExpiredLease) {
    auto backend = MakeBackend();
    uint64_t epoch = 0;
    ASSERT_EQ(EC_OK, backend->UpdateEpochLease("key", "owner", Action::Acquire, 30000, epoch));
    now += 29000;
    response_delay = 1001;
    const auto writes = revision.load();
    EXPECT_EQ(EC_NOENT, backend->RenewLock("key", "owner", 30000));
    EXPECT_EQ(writes + 1, revision.load());
    EXPECT_FALSE(backend->IsLeaseValid("key"));
    EXPECT_EQ(EC_NOENT, backend->RenewLock("key", "owner", 30000));
}

TEST_F(NacosBackendTest, ReaderRechecksDeadlineAfterConcurrentRenewal) {
    std::atomic<bool> pause{false};
    std::promise<void> sampled;
    std::promise<void> resume_reader;
    CoordinationNacosBackend backend([&] {
        if (pause.exchange(false)) {
            sampled.set_value();
            resume_reader.get_future().wait_for(std::chrono::seconds(5));
        }
        return now.load();
    });
    ASSERT_EQ(EC_OK, backend.Init(StandardUri(uri)));
    ASSERT_EQ(EC_OK, backend.TryLock("key", "owner", 30000));
    now += 29000;
    pause = true;
    auto reader = std::async(std::launch::async, [&] { return backend.IsLeaseValid("key"); });
    ASSERT_EQ(std::future_status::ready, sampled.get_future().wait_for(std::chrono::seconds(2)));
    ASSERT_EQ(EC_OK, backend.RenewLock("key", "owner", 30000));
    now += 1000; // Only the deadline sampled by the reader has expired.
    resume_reader.set_value();
    EXPECT_TRUE(reader.get());
    now += 29000;
    EXPECT_FALSE(backend.IsLeaseValid("key"));
}

TEST_F(NacosBackendTest, ReadersRejectExpiryWhileRenewalIsInFlight) {
    auto backend = MakeBackend();
    ASSERT_EQ(EC_OK, backend->TryLock("a", "owner", 30000));
    ASSERT_EQ(EC_OK, backend->TryLock("b", "owner", 60000));
    now += 29000;
    hold_response = true;
    auto renewal = std::async(std::launch::async, [&] { return backend->RenewLock("a", "owner", 30000); });
    ASSERT_EQ(std::future_status::ready, committed.get_future().wait_for(std::chrono::seconds(2)));
    now += 1000;
    auto readers = std::async(std::launch::async, [&] {
        return !backend->IsLeaseValid("a") && backend->IsLeaseValid("b") && !backend->IsLeaseValid("missing");
    });
    EXPECT_EQ(std::future_status::ready, readers.wait_for(std::chrono::seconds(1)));
    resume.set_value();
    EXPECT_TRUE(readers.get());
    EXPECT_EQ(EC_NOENT, renewal.get());
    EXPECT_FALSE(backend->IsLeaseValid("a"));
    EXPECT_TRUE(backend->IsLeaseValid("b"));
}

TEST_F(NacosBackendTest, ConcurrentReadersAndIndependentEpochs) {
    auto backend = MakeBackend();
    uint64_t first = 0, second = 0;
    ASSERT_EQ(EC_OK, backend->UpdateEpochLease("a", "owner", Action::Acquire, 30000, first));
    std::atomic<bool> done{false};
    std::atomic<int> ready{0};
    std::atomic<int> errors{0};
    std::vector<std::thread> readers;
    for (int i = 0; i < 4; ++i) {
        readers.emplace_back([&] {
            ++ready;
            while (!done.load()) {
                if (!backend->IsLeaseValid("a") || backend->IsLeaseValid("missing")) {
                    ++errors;
                }
                std::this_thread::yield();
            }
        });
    }
    while (ready.load() != 4) {
        std::this_thread::yield();
    }
    EXPECT_EQ(EC_OK, backend->TryLock("b", "owner", 20000));
    for (int i = 0; i < 8; ++i) {
        now += 6000;
        EXPECT_EQ(EC_OK, backend->RenewLock("a", "owner", 30000));
    }
    done = true;
    for (auto &reader : readers) {
        reader.join();
    }
    EXPECT_EQ(0, errors.load());
    EXPECT_FALSE(backend->IsLeaseValid("b"));
    EXPECT_TRUE(backend->IsLeaseValid("a"));
    ASSERT_EQ(EC_OK, backend->Unlock("a", "owner"));
    EXPECT_FALSE(backend->IsLeaseValid("a"));
    ASSERT_EQ(EC_OK, backend->UpdateEpochLease("a", "owner", Action::Acquire, 30000, second));
    ASSERT_GT(second, first);
    EXPECT_EQ(EC_MISMATCH, backend->UpdateEpochLease("a", "owner", Action::Renew, 30000, first));
    EXPECT_EQ(EC_MISMATCH, backend->UpdateEpochLease("a", "owner", Action::Release, 0, first));
    EXPECT_TRUE(backend->IsLeaseValid("a"));
    EXPECT_FALSE(backend->IsLeaseValid("b"));
}

TEST_F(NacosBackendTest, RejectedCasRevokesLeadership) {
    auto backend = MakeBackend();
    LeaderElector elector(backend, "key", "owner", 30000, 100);
    elector.ConfigureFencedElection([] { return true; }, {});
    elector.WorkLoop();
    elector.ReconcileState();
    ASSERT_TRUE(elector.IsLeader());
    reject_write = true;
    now += 6000;
    elector.WorkLoop();
    EXPECT_FALSE(backend->IsLeaseValid("key"));
    EXPECT_FALSE(elector.IsLeader());
    EXPECT_EQ(0u, elector.ReadyEpoch());
    EXPECT_EQ(-1, elector.GetLeaseExpirationTime());
}

TEST_F(NacosBackendTest, FailoverAndRelease) {
    auto a = MakeBackend();
    auto b = MakeBackend();
    EXPECT_EQ(EC_OK, a->CreateValue("columns", "2"));
    EXPECT_EQ(EC_EXIST, b->CreateValue("columns", "3"));
    std::string value;
    ASSERT_EQ(EC_OK, b->GetValue("columns", value));
    EXPECT_EQ("2", value);
    uint64_t first = 0, second = 0;
    ASSERT_EQ(EC_OK, a->SetNodeInfo("a", "endpoint"));
    ASSERT_EQ(EC_OK, a->UpdateEpochLease("key", "a", Action::Acquire, 5000, first));
    int64_t expiration = 0;
    ASSERT_EQ(EC_OK, b->GetLockHolder("key", value, expiration));
    EXPECT_EQ("a", value);
    ASSERT_EQ(EC_OK, b->GetNodeInfo("a", value));
    EXPECT_EQ("endpoint", value);
    ASSERT_EQ(EC_EXIST, b->UpdateEpochLease("key", "b", Action::Acquire, 5000, second));
    EXPECT_EQ(EC_PARTIAL_OK, b->GetLockHolder("key", value, expiration));
    now += 1000;
    ASSERT_EQ(EC_OK, a->UpdateEpochLease("key", "a", Action::Renew, 50, first));
    ASSERT_EQ(EC_OK, b->GetLockHolder("key", value, expiration));
    now += 80;
    EXPECT_EQ(EC_NOENT, a->RenewLock("key", "a", 5000));
    ASSERT_EQ(EC_OK, b->UpdateEpochLease("key", "b", Action::Acquire, 5000, second));
    EXPECT_GT(second, first);
    EXPECT_EQ(EC_MISMATCH, a->UpdateEpochLease("key", "a", Action::Release, 0, first));
    EXPECT_EQ(EC_MISMATCH, b->UpdateEpochLease("key", "b", Action::Renew, 5000, first));
    ASSERT_EQ(EC_OK, b->Unlock("key", "b"));
    ASSERT_EQ(EC_OK, a->UpdateEpochLease("key", "a", Action::Acquire, 5000, first));
    EXPECT_GT(first, second);
}

TEST_F(NacosBackendTest, LostAcknowledgementCannotOverwriteRegistration) {
    auto a = RegistryStorageBackendFactory::CreateAndInitStorageBackend(uri);
    ASSERT_TRUE(a);
    ASSERT_EQ(EC_OK, a->BeginRecovery({}));
    lose_response = true;
    EXPECT_EQ(EC_OK, a->RegisterInstance("instance", "one", "original"));

    // The second commit cannot be confirmed until a later client retry.
    lose_readback = true;
    lose_response = true;
    EXPECT_EQ(EC_IO_ERROR, a->RegisterInstance("instance", "two", "original"));
    unavailable = false;
    auto before = revision.load();
    for (const auto *id : {"one", "two"}) {
        EXPECT_EQ(EC_DUPLICATE_ENTITY, a->RegisterInstance("instance", id, "different"));
        EXPECT_EQ(EC_OK, a->RegisterInstance("instance", id, "original"));
    }
    EXPECT_EQ(before, revision.load());
    auto b = RegistryStorageBackendFactory::CreateAndInitStorageBackend(uri);
    ASSERT_TRUE(b);
    ASSERT_EQ(EC_OK, b->BeginRecovery({}));
    Fields out;
    ASSERT_EQ(EC_OK, b->Load("instance", out));
    EXPECT_EQ((Fields{{"one", "one"}, {"two", "two"}}), out);
    for (const auto *id : {"one", "two"}) {
        ASSERT_EQ(EC_OK, b->Load(id, out));
        EXPECT_EQ("original", out.at(id));
    }
    EXPECT_EQ(EC_MISMATCH, a->RegisterInstance("instance", "two", "original"));
}

TEST_F(NacosBackendTest, InFlightRegistrationCannotOverwriteNewWriter) {
    auto old = RegistryStorageBackendFactory::CreateAndInitStorageBackend(uri);
    auto next = RegistryStorageBackendFactory::CreateAndInitStorageBackend(uri);
    ASSERT_TRUE(old && next);
    ASSERT_EQ(EC_OK, old->BeginRecovery({}));
    hold_request = true;
    auto delayed = std::async(std::launch::async, [&] { return old->RegisterInstance("instance", "abc", "old"); });
    ASSERT_EQ(std::future_status::ready, pending.get_future().wait_for(std::chrono::seconds(2)));
    ASSERT_EQ(EC_OK, next->BeginRecovery({}));
    ASSERT_EQ(EC_OK, next->RegisterInstance("instance", "abc", "new"));
    resume.set_value();
    EXPECT_EQ(EC_MISMATCH, delayed.get());
    Fields out;
    ASSERT_EQ(EC_OK, next->Load("abc", out));
    EXPECT_EQ("new", out.at("abc"));
}

TEST_F(NacosBackendTest, RecoversIndexAndDetailsInOnePass) {
    auto backend = RegistryStorageBackendFactory::CreateAndInitStorageBackend(uri);
    ASSERT_TRUE(backend);
    ASSERT_EQ(EC_OK, backend->BeginRecovery({}));
    Fields expected;
    for (int i = 0; i < 40; ++i) {
        auto id = "test-" + std::to_string(i);
        expected[id] = "detail-" + id;
        ASSERT_EQ(EC_OK, backend->RegisterInstance("instance", id, expected[id]));
    }
    Fields index;
    Fields details;
    reads = 0;
    ASSERT_EQ(EC_OK, backend->LoadInstanceIndex("instance", index, details));
    EXPECT_EQ(16, reads.load());
    EXPECT_EQ(expected, details);
    EXPECT_EQ(expected.size(), index.size());
    ASSERT_EQ(EC_OK, backend->DeleteField("test-0", "test-0"));
    EXPECT_EQ(EC_CONFIG_ERROR, backend->LoadInstanceIndex("instance", index, details));
    ASSERT_EQ(EC_OK, backend->UpsertField("instance", "test-0", "test-0:retired"));
    EXPECT_EQ(EC_OK, backend->LoadInstanceIndex("instance", index, details));
    EXPECT_EQ(39u, details.size());
}

TEST_F(NacosBackendTest, RecoveryFencesPreviousWriterAndRejectsPartialState) {
    auto a = RegistryStorageBackendFactory::CreateAndInitStorageBackend(uri);
    auto b = RegistryStorageBackendFactory::CreateAndInitStorageBackend(uri);
    ASSERT_TRUE(a && b);
    ASSERT_EQ(EC_OK, a->BeginRecovery({}));
    const Fields storage{{"nfs", "path + /?x=1&y=2"}};
    ASSERT_EQ(EC_OK, a->Save("storage", storage));
    ASSERT_EQ(EC_BADARGS, a->RegisterInstance("instance", "storage", "details"));
    ASSERT_EQ(EC_BADARGS, a->RegisterInstance("instance", "too-big", std::string(102400, 'x')));
    ASSERT_EQ(EC_OK, a->RegisterInstance("instance", "abc", "details"));
    bool active = true;
    ASSERT_EQ(EC_OK, b->BeginRecovery([&] { return active; }));
    EXPECT_EQ(EC_MISMATCH, a->Delete("storage"));
    Fields out;
    ASSERT_EQ(EC_OK, b->Load("storage", out));
    EXPECT_EQ(storage, out);
    ASSERT_EQ(EC_OK, b->Load("instance", out));
    EXPECT_EQ(1u, out.size());
    EXPECT_EQ("abc", out.at("abc"));
    EXPECT_EQ(EC_NOENT, b->Load("too-big", out));
    ASSERT_EQ(EC_OK, b->Load("abc", out));
    EXPECT_EQ("details", out.at("abc"));
    ASSERT_EQ(EC_OK, b->DeleteField("instance", "abc"));
    EXPECT_EQ(EC_NOENT, b->Load("instance", out));
    active = false;
    EXPECT_EQ(EC_MISMATCH, b->Delete("storage"));
    {
        std::lock_guard guard(mutex);
        ASSERT_EQ(1u, rows.erase("kvcm-2-ha-registry-v1-0"));
    }
    EXPECT_NE(EC_OK, a->BeginRecovery({}));
}
} // namespace
} // namespace kv_cache_manager
