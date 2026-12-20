#include <chrono>
#include <httplib.h>
#include <mutex>
#include <thread>

#include "src/master/common/jsonizable.h"
#include "src/master/common/unittest.h"
#include "src/master/config/coordination_backend.h"
#include "src/master/config/coordination_backend_factory.h"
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
            EXPECT_EQ("all", req.get_param_value("show"));
            EXPECT_EQ("ns", req.get_param_value("tenant"));
            auto id = req.get_param_value("dataId");
            std::lock_guard guard(mutex);
            auto it = rows.find(id);
            res.set_content(it == rows.end() ? "" : Jsonizable::ToJsonString(it->second), "application/json");
        });
        server.Post("/nacos/v2/cs/config", [this](const httplib::Request &req, httplib::Response &res) {
            EXPECT_EQ("ns", req.get_param_value("namespaceId"));
            EXPECT_EQ("test", req.get_param_value("group"));
            auto id = req.get_param_value("dataId");
            auto expected = req.get_header_value("casMd5");
            EXPECT_EQ(32u, expected.size());
            std::lock_guard guard(mutex);
            if (enforce_cas && rows.count(id) && rows.at(id).at("md5") != expected) {
                res.status = 500;
                res.set_content(R"({"code":20005})", "application/json");
                return;
            }
            auto token = std::to_string(++revision);
            rows[id] = {{"dataId", id},
                        {"group", "test"},
                        {"content", req.get_param_value("content")},
                        {"md5", std::string(32 - token.size(), '0') + token}};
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
    int revision = 0;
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

TEST_F(NacosBackendTest, PollingDoesNotRenewOrPostponeOtherLeases) {
    auto backend = CoordinationBackendFactory::CreateAndInitCoordinationBackend(uri);
    ASSERT_TRUE(backend);
    EXPECT_TRUE(backend->UsesMonotonicClock());
    EXPECT_TRUE(backend->ShouldPollLease("a", false));
    EXPECT_FALSE(backend->ShouldPollLease("a", false));
    EXPECT_TRUE(backend->ShouldPollLease("b", false));
    uint64_t epoch = 0;
    ASSERT_EQ(EC_OK, backend->UpdateEpochLease("a", "owner", Action::Acquire, 30000, epoch));
    EXPECT_FALSE(backend->ShouldPollLease("a", true));
    EXPECT_TRUE(backend->ShouldPollLease("b", true));
    EXPECT_FALSE(backend->ShouldPollLease("b", true));
    ASSERT_EQ(EC_OK, backend->Unlock("a", "owner"));
}

TEST_F(NacosBackendTest, FailoverAndRelease) {
    auto a = CoordinationBackendFactory::CreateAndInitCoordinationBackend(uri);
    auto b = CoordinationBackendFactory::CreateAndInitCoordinationBackend(uri);
    ASSERT_TRUE(a && b);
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
    ASSERT_EQ(EC_OK, a->UpdateEpochLease("key", "a", Action::Renew, 50, first));
    ASSERT_EQ(EC_OK, b->GetLockHolder("key", value, expiration));
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    EXPECT_EQ(EC_NOENT, a->RenewLock("key", "a", 5000));
    ASSERT_EQ(EC_OK, b->UpdateEpochLease("key", "b", Action::Acquire, 5000, second));
    EXPECT_GT(second, first);
    EXPECT_EQ(EC_MISMATCH, a->UpdateEpochLease("key", "a", Action::Release, 0, first));
    EXPECT_EQ(EC_MISMATCH, b->UpdateEpochLease("key", "b", Action::Renew, 5000, first));
    ASSERT_EQ(EC_OK, b->Unlock("key", "b"));
    ASSERT_EQ(EC_OK, a->UpdateEpochLease("key", "a", Action::Acquire, 5000, first));
    EXPECT_GT(first, second);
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
