#include <atomic>
#include <chrono>
#include <future>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "src/master/common/unittest.h"
#include "src/master/data_storage/data_storage_uri.h"
#include "src/master/data_storage/event_report_backend.h"
#include "src/master/data_storage/storage_config.h"
#include "src/master/metrics/metrics_registry.h"

using namespace kv_cache_manager;
using namespace std::chrono_literals;

class EventReportBackendTest : public TESTBASE {
public:
    void SetUp() override { metrics_registry_ = std::make_shared<MetricsRegistry>(); }

    static StorageConfig
    MakeConfig(int64_t hb_timeout_ms = 200,
               int64_t cleanup_grace_ms = 400,
               int64_t check_interval_ms = 50,
               DataStorageType type = DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
               int64_t snapshot_min_interval_ms = EventReportStorageSpec::kDefaultSnapshotMinIntervalMs) {
        auto spec = std::make_shared<EventReportStorageSpec>();
        spec->set_heartbeat_timeout_ms(hb_timeout_ms);
        spec->set_cleanup_grace_ms(cleanup_grace_ms);
        spec->set_liveness_check_interval_ms(check_interval_ms);
        spec->set_snapshot_min_interval_ms(snapshot_min_interval_ms);
        return StorageConfig(type, "event_report_test_group", spec);
    }

    std::shared_ptr<MetricsRegistry> metrics_registry_;
};

ErrorCode BeginSnapshotForRegisteredReporter(EventReportBackend &backend,
                                             const ReporterSnapshotKey &reporter_key,
                                             std::string &out_candidate_version,
                                             uint64_t &out_retry_after_ms) {
    if (!reporter_key.instance_id.empty() && !reporter_key.host_ip_port.empty() &&
        !backend.IsNodeRegistered(reporter_key.instance_id, reporter_key.host_ip_port)) {
        const ErrorCode register_ec =
            backend.RegisterNode(reporter_key.instance_id, reporter_key.host_ip_port, {"mem"});
        if (register_ec != EC_OK) {
            return register_ec;
        }
    }
    return backend.BeginSnapshot(reporter_key, out_candidate_version, out_retry_after_ms);
}

// (1) GetType / Available / Create-Delete EC_UNIMPLEMENTED / GetStorageUsageRatio=1.0
TEST_F(EventReportBackendTest, BasicAccessors) {
    EventReportBackend backend(metrics_registry_);
    ASSERT_FALSE(backend.Available());

    ASSERT_DOUBLE_EQ(1.0, backend.GetStorageUsageRatio("trace"));

    auto create_res = backend.Create({"k1", "k2"}, 64, "trace", []() {});
    ASSERT_EQ(create_res.size(), 2u);
    for (const auto &[ec, uri] : create_res) {
        ASSERT_EQ(ec, ErrorCode::EC_UNIMPLEMENTED);
    }
    DataStorageUri u;
    auto del_res = backend.Delete({u, u}, "trace", []() {});
    ASSERT_EQ(del_res.size(), 2u);
    for (auto ec : del_res) {
        ASSERT_EQ(ec, ErrorCode::EC_UNIMPLEMENTED);
    }

    // After Open(), GetType() returns the configured type
    auto config = MakeConfig();
    std::dynamic_pointer_cast<EventReportStorageSpec>(config.storage_spec())->set_snapshot_delta_drain_timeout_ms(8765);
    ASSERT_EQ(EC_OK, backend.Open(config, "trace"));
    ASSERT_EQ(backend.GetType(), DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5);
    EXPECT_EQ(8765, backend.snapshot_delta_drain_timeout_ms_);
    ASSERT_TRUE(backend.Available());
    ASSERT_EQ(EC_OK, backend.Close());
}

TEST_F(EventReportBackendTest, BuildLocationIdIncludesEventReportType) {
    EventReportBackend l1p5_backend(metrics_registry_);
    ASSERT_EQ(EC_OK, l1p5_backend.Open(MakeConfig(), "trace"));
    const std::string l1p5_location = l1p5_backend.BuildLocationId("mem", "10.0.0.1:8080");
    EXPECT_EQ("kvs#event_report_l1p5#mem#10.0.0.1:8080", l1p5_location);

    EventReportBackend l2_backend(metrics_registry_);
    ASSERT_EQ(EC_OK,
              l2_backend.Open(MakeConfig(200, 400, 50, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2), "trace"));
    const std::string l2_location = l2_backend.BuildLocationId("mem", "10.0.0.1:8080");
    EXPECT_EQ("kvs#event_report_l2#mem#10.0.0.1:8080", l2_location);

    std::string medium;
    std::string host;
    EXPECT_TRUE(l1p5_backend.ParseLocationId(l1p5_location, medium, host));
    EXPECT_EQ("mem", medium);
    EXPECT_EQ("10.0.0.1:8080", host);
    EXPECT_FALSE(l1p5_backend.ParseLocationId(l2_location, medium, host));
    EXPECT_TRUE(l2_backend.ParseLocationId(l2_location, medium, host));
    EXPECT_FALSE(l2_backend.ParseLocationId(l1p5_location, medium, host));
    EXPECT_TRUE(l1p5_backend.BuildLocationId("mem#bad", "10.0.0.1:8080").empty());
    EXPECT_TRUE(l1p5_backend.BuildLocationId("mem", "10.0.0.1#8080").empty());
    EXPECT_FALSE(SnapshotUriUtils::IsValidLocationIdComponent(""));
    EXPECT_FALSE(SnapshotUriUtils::IsValidLocationIdComponent("mem#bad"));
    EXPECT_TRUE(SnapshotUriUtils::IsValidLocationIdComponent("hbm-cache"));
}

TEST_F(EventReportBackendTest, OpenWithWrongSpecTypeFails) {
    EventReportBackend backend(metrics_registry_);
    auto spec = std::make_shared<NfsStorageSpec>();
    spec->set_root_path("/tmp");
    StorageConfig cfg(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, "event_report_test", spec);
    ASSERT_NE(EC_OK, backend.Open(cfg, "trace"));
    ASSERT_FALSE(backend.Available());
}

TEST_F(EventReportBackendTest, OpenStartsLivenessLoopAndCloseStops) {
    EventReportBackend backend(metrics_registry_);
    ASSERT_EQ(EC_OK, backend.Open(MakeConfig(), "trace"));
    ASSERT_TRUE(backend.Available());
    ASSERT_TRUE(backend.liveness_checker_running_.load());
    ASSERT_TRUE(backend.liveness_checker_thread_.joinable());

    DataStorageBackend &backend_base = backend;
    backend_base.SetAvailable(false);
    ASSERT_FALSE(backend.Available());
    backend_base.SetAvailable(true);
    ASSERT_TRUE(backend.Available());
    EXPECT_NE(EC_OK, backend.Open(MakeConfig(), "duplicate_open"));
    EXPECT_TRUE(backend.Available());

    ASSERT_EQ(EC_OK, backend.Close());
    ASSERT_FALSE(backend.Available());
    EXPECT_NE(EC_OK, backend.Open(MakeConfig(), "reopen_retired_backend"));
    EXPECT_FALSE(backend.Available());
    ASSERT_FALSE(backend.liveness_checker_running_.load());
    ASSERT_EQ(EC_OK, backend.Close());
}

TEST_F(EventReportBackendTest, CloseInterruptsLongLivenessWait) {
    EventReportBackend backend(metrics_registry_);
    ASSERT_EQ(EC_OK, backend.Open(MakeConfig(/*hb*/ 5000, /*grace*/ 10000, /*tick*/ 60000), "trace"));

    const auto close_begin = std::chrono::steady_clock::now();
    ASSERT_EQ(EC_OK, backend.Close());
    const auto close_elapsed = std::chrono::steady_clock::now() - close_begin;
    EXPECT_LT(close_elapsed, 2s);
}

TEST_F(EventReportBackendTest, DeltaAndVersionPathsDoNotWaitForGlobalNodeTableLock) {
    EventReportBackend backend(metrics_registry_);
    ASSERT_EQ(EC_OK, backend.Open(MakeConfig(/*hb*/ 5000, /*grace*/ 10000, /*tick*/ 60000), "trace"));
    const ReporterSnapshotKey reporter_key{"test_inst", "10.0.0.1:8080"};
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter_key.instance_id, reporter_key.host_ip_port, {"mem"}));

    std::string initial_version;
    uint64_t lifecycle_generation = 0;
    ASSERT_EQ(EC_OK, backend.BeginDeltaMutation(reporter_key, initial_version, &lifecycle_generation));
    backend.EndDeltaMutation(reporter_key, lifecycle_generation, initial_version);

    std::unique_lock<std::shared_mutex> nodes_guard(backend.nodes_mutex_);
    auto wait_without_node_lock = [&](auto &future) {
        const auto status = future.wait_for(200ms);
        if (status != std::future_status::ready) {
            nodes_guard.unlock();
            future.wait();
        }
        return status;
    };

    auto snapshot_future = std::async(std::launch::async, [&] { return backend.GetSnapshotVersion(reporter_key); });
    ASSERT_EQ(std::future_status::ready, wait_without_node_lock(snapshot_future));
    EXPECT_EQ(initial_version, snapshot_future.get());

    auto begin_future = std::async(std::launch::async, [&] {
        std::string version;
        uint64_t generation = 0;
        const ErrorCode ec = backend.BeginDeltaMutation(reporter_key, version, &generation);
        return std::make_tuple(ec, std::move(version), generation);
    });
    ASSERT_EQ(std::future_status::ready, wait_without_node_lock(begin_future));
    auto [begin_ec, version, generation] = begin_future.get();
    ASSERT_EQ(EC_OK, begin_ec);
    EXPECT_EQ(initial_version, version);
    EXPECT_EQ(lifecycle_generation, generation);

    auto end_future =
        std::async(std::launch::async, [&] { backend.EndDeltaMutation(reporter_key, generation, version); });
    ASSERT_EQ(std::future_status::ready, wait_without_node_lock(end_future));
    end_future.get();
    nodes_guard.unlock();
}

TEST(EventReportBackendSnapshotTest, ReporterStateLockDoesNotBlockOtherReporterDeltas) {
    EventReportBackend backend(nullptr);
    const ReporterSnapshotKey reporter_a{"instance-a", "10.0.0.1:8080"};
    const ReporterSnapshotKey reporter_b{"instance-a", "10.0.0.2:8080"};
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter_a.instance_id, reporter_a.host_ip_port, {"mem"}));
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter_b.instance_id, reporter_b.host_ip_port, {"mem"}));
    const auto fence = backend.FindLifecycleFence(reporter_a);
    std::unique_lock<std::mutex> state_lock(fence->state_mutex);
    auto delta = std::async(std::launch::async, [&] {
        std::string version;
        uint64_t generation = 0;
        const auto ec = backend.BeginDeltaMutation(reporter_b, version, &generation);
        if (ec == EC_OK) {
            EXPECT_EQ(version, backend.GetSnapshotVersion(reporter_b));
            backend.EndDeltaMutation(reporter_b, generation, version);
        }
        return ec;
    });
    const auto status = delta.wait_for(1s);
    state_lock.unlock();
    EXPECT_EQ(std::future_status::ready, status);
    EXPECT_EQ(EC_OK, delta.get());
}

TEST_F(EventReportBackendTest, ReporterStateAndLifecycleMapLocksBlockUntilReleased) {
    EventReportBackend backend(metrics_registry_);
    ASSERT_EQ(EC_OK, backend.Open(MakeConfig(/*hb*/ 5000, /*grace*/ 10000, /*tick*/ 60000), "trace"));
    const ReporterSnapshotKey reporter_key{"test_inst", "10.0.0.1:8080"};
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter_key.instance_id, reporter_key.host_ip_port, {"mem"}));
    const uint64_t lifecycle_generation =
        backend.GetNodeGeneration(reporter_key.instance_id, reporter_key.host_ip_port);
    const auto lifecycle_fence = backend.FindLifecycleFence(reporter_key);
    ASSERT_NE(nullptr, lifecycle_fence);

    std::unique_lock<std::mutex> reporter_state_guard(lifecycle_fence->state_mutex);
    auto snapshot_future = std::async(std::launch::async, [&] { return backend.GetSnapshotVersion(reporter_key); });
    EXPECT_EQ(std::future_status::timeout, snapshot_future.wait_for(50ms));
    reporter_state_guard.unlock();
    EXPECT_TRUE(snapshot_future.get().empty());
    std::unique_lock<std::shared_mutex> lifecycle_guard(backend.lifecycle_fences_mutex_);
    auto lease_future = std::async(std::launch::async, [&] {
        EventReportBackend::LifecycleMutationLease lease;
        return backend.AcquireLifecycleMutationLease(reporter_key, lifecycle_generation, lease);
    });
    EXPECT_EQ(std::future_status::timeout, lease_future.wait_for(50ms));
    lifecycle_guard.unlock();
    EXPECT_EQ(EC_OK, lease_future.get());
}

TEST(EventReportBackendSnapshotTest, LifecycleValidationAndSteadyHeartbeatDoNotWaitForSnapshotState) {
    EventReportBackend backend(nullptr);
    const ReporterSnapshotKey reporter{"instance-a", "10.0.0.1:8080"};
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter.instance_id, reporter.host_ip_port, {"mem"}));
    const auto fence = backend.FindLifecycleFence(reporter);
    const auto generation = fence->generation;
    {
        std::unique_lock<std::mutex> state_lock(fence->state_mutex);
        auto readers = std::async(std::launch::async, [&] {
            EventReportBackend::LifecycleMutationLease lease;
            EXPECT_EQ(EC_OK, backend.AcquireLifecycleMutationLease(reporter, generation, lease));
            lease.reset();
            EXPECT_EQ(EC_NODE_NOT_REGISTERED, backend.AcquireLifecycleMutationLease(reporter, generation + 1, lease));
            EXPECT_EQ(EC_NODE_NOT_REGISTERED, backend.CommitSnapshotVersionIfGeneration(reporter, "", generation + 1));
            EXPECT_EQ(EC_MISMATCH, backend.AcquireLifecycleCleanupLease(reporter, generation, lease));
            EXPECT_EQ(EC_OK, backend.OnHeartbeat(reporter.instance_id, reporter.host_ip_port, {}));
        });
        const auto status = readers.wait_for(1s);
        state_lock.unlock();
        EXPECT_EQ(std::future_status::ready, status);
        readers.get();
    }
    ASSERT_EQ(EC_OK, backend.UnregisterNode(reporter.instance_id, reporter.host_ip_port));
    std::unique_lock<std::mutex> state_lock(fence->state_mutex);
    auto cleanup = std::async(std::launch::async, [&] {
        EventReportBackend::LifecycleMutationLease lease;
        EXPECT_EQ(EC_OK, backend.AcquireLifecycleCleanupLease(reporter, generation, lease));
        lease.reset();
        EXPECT_EQ(EC_MISMATCH, backend.AcquireLifecycleCleanupLease(reporter, generation + 1, lease));
        EXPECT_EQ(EC_NODE_NOT_REGISTERED, backend.AcquireLifecycleMutationLease(reporter, generation, lease));
    });
    const auto status = cleanup.wait_for(1s);
    state_lock.unlock();
    EXPECT_EQ(std::future_status::ready, status);
    cleanup.get();
}

// (2) RegisterNode / UnregisterNode
TEST_F(EventReportBackendTest, RegisterNodeWithMediums) {
    EventReportBackend backend(metrics_registry_);
    ASSERT_EQ(EC_OK, backend.Open(MakeConfig(), "trace"));

    ASSERT_EQ(EC_BADARGS, backend.RegisterNode("test_inst", "", {"mem"}));
    ASSERT_EQ(EC_BADARGS, backend.RegisterNode("", "10.0.0.1:8080", {"mem"}));
    ASSERT_EQ(EC_BADARGS, backend.RegisterNode("test_inst", "10.0.0.1#8080", {"mem"}));
    ASSERT_EQ(EC_BADARGS, backend.RegisterNode("test_inst", "10.0.0.1:8080", {"mem#bad"}));
    ASSERT_EQ(EC_OK, backend.RegisterNode("test_inst", "10.0.0.1:8080", {"mem", "disk"}));
    ASSERT_TRUE(backend.IsNodeAvailable("test_inst", "10.0.0.1:8080"));

    ASSERT_EQ(EC_OK, backend.RegisterNode("test_inst", "10.0.0.1:8080", {"disk", "ssd"}));
    {
        auto &host_map = backend.instance_nodes_["test_inst"];
        auto it = host_map.find("10.0.0.1:8080");
        ASSERT_NE(it, host_map.end());
        ASSERT_EQ(it->second->mediums.size(), 3u); // mem + disk + ssd
    }

    backend.SetNodeUnavailable("test_inst", "10.0.0.1:8080");
    ASSERT_FALSE(backend.IsNodeAvailable("test_inst", "10.0.0.1:8080"));
    ASSERT_EQ(EC_OK, backend.EnsureNodeRegistered("test_inst", "10.0.0.1:8080", {"hbm"}));
    ASSERT_FALSE(backend.IsNodeAvailable("test_inst", "10.0.0.1:8080"));
    ASSERT_EQ(EC_OK, backend.RegisterNode("test_inst", "10.0.0.1:8080", {"mem"}));
    ASSERT_TRUE(backend.IsNodeAvailable("test_inst", "10.0.0.1:8080"));

    ASSERT_EQ(EC_OK, backend.UnregisterNode("test_inst", "10.0.0.1:8080"));
    ASSERT_FALSE(backend.IsNodeAvailable("test_inst", "10.0.0.1:8080"));
    ASSERT_EQ(EC_NODE_NOT_REGISTERED, backend.EnsureNodeRegistered("test_inst", "10.0.0.1:8080", {"mem"}));
    ASSERT_EQ(EC_NODE_NOT_REGISTERED, backend.OnHeartbeat("test_inst", "10.0.0.1:8080", {}));
    ASSERT_EQ(EC_OK, backend.RegisterNode("test_inst", "10.0.0.1:8080", {"mem"}));
    ASSERT_TRUE(backend.IsNodeAvailable("test_inst", "10.0.0.1:8080"));
    ASSERT_EQ(EC_OK, backend.UnregisterNode("test_inst", "10.0.0.1:8080"));
    ASSERT_EQ(EC_NOENT, backend.UnregisterNode("test_inst", "10.0.0.1:8080"));
    ASSERT_EQ(EC_OK, backend.Close());
}

TEST_F(EventReportBackendTest, MightExistTracksRegisteredNodeAvailability) {
    EventReportBackend backend(metrics_registry_);
    ASSERT_EQ(EC_OK, backend.Open(MakeConfig(/*hb*/ 5000, /*grace*/ 10000, /*tick*/ 50), "trace"));

    const std::string instance_id = "test_inst";
    const std::string available_host = "10.0.0.2:8080";
    ASSERT_EQ(EC_OK, backend.RegisterNode(instance_id, available_host, {"mem"}));

    const ReporterSnapshotKey reporter_key{instance_id, available_host};
    std::string committed_token;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, reporter_key, committed_token, retry_after_ms));
    ASSERT_TRUE(backend.CommitSnapshotVersion(reporter_key, committed_token));

    std::string available_uri;
    ASSERT_TRUE(
        SnapshotUriUtils::AddSnapshotVersionToUri("event_report://10.0.0.2:8080/mem", committed_token, available_uri));

    std::string unknown_token_uri;
    ASSERT_TRUE(
        SnapshotUriUtils::AddSnapshotVersionToUri("event_report://10.0.0.3:8080/mem", "ffffffff", unknown_token_uri));

    std::vector<bool> result = backend.MightExist({available_uri, unknown_token_uri, ""});
    ASSERT_EQ(3u, result.size());
    EXPECT_TRUE(result[0]);
    EXPECT_FALSE(result[1]);
    EXPECT_FALSE(result[2]);

    backend.SetNodeUnavailable(instance_id, available_host);
    result = backend.MightExist({available_uri});
    ASSERT_EQ(1u, result.size());
    EXPECT_FALSE(result[0]);

    ASSERT_EQ(EC_OK, backend.OnHeartbeat(instance_id, available_host, {}));
    result = backend.MightExist({available_uri});
    ASSERT_EQ(1u, result.size());
    EXPECT_TRUE(result[0]);

    backend.SetAvailable(false);
    EXPECT_EQ((std::vector<bool>{false}), backend.MightExist({available_uri}));
    EXPECT_EQ(EC_INSTANCE_NOT_EXIST, backend.EnsureNodeRegistered(instance_id, available_host, {"mem"}));
    backend.SetAvailable(true);
    EXPECT_EQ((std::vector<bool>{true}), backend.MightExist({available_uri}));

    ASSERT_EQ(EC_OK, backend.Close());
}

// (3) OnHeartbeat
TEST_F(EventReportBackendTest, OnHeartbeatRefreshesAndRevivesNode) {
    EventReportBackend backend(metrics_registry_);
    ASSERT_EQ(EC_OK, backend.Open(MakeConfig(/*hb*/ 200, /*grace*/ 5000, /*tick*/ 50), "trace"));
    ASSERT_EQ(EC_OK, backend.RegisterNode("test_inst", "10.0.0.3:8080", {"mem"}));
    const uint64_t registered_generation = backend.GetNodeGeneration("test_inst", "10.0.0.3:8080");

    int64_t initial_hb = 0;
    {
        auto &host_map = backend.instance_nodes_["test_inst"];
        auto it = host_map.find("10.0.0.3:8080");
        ASSERT_NE(it, host_map.end());
        initial_hb = it->second->last_heartbeat_ms.load();
        ASSERT_GT(initial_hb, 0);
    }

    std::this_thread::sleep_for(20ms);
    ASSERT_EQ(EC_OK, backend.OnHeartbeat("test_inst", "10.0.0.3:8080", {{"version", "er-0.18"}}));
    ASSERT_EQ(registered_generation, backend.GetNodeGeneration("test_inst", "10.0.0.3:8080"));
    {
        auto &host_map = backend.instance_nodes_["test_inst"];
        auto it = host_map.find("10.0.0.3:8080");
        ASSERT_GT(it->second->last_heartbeat_ms.load(), initial_hb);
        ASSERT_EQ(it->second->last_system_status.at("version"), "er-0.18");
    }

    backend.SetNodeUnavailable("test_inst", "10.0.0.3:8080");
    ASSERT_FALSE(backend.IsNodeAvailable("test_inst", "10.0.0.3:8080"));
    ASSERT_EQ(EC_OK, backend.OnHeartbeat("test_inst", "10.0.0.3:8080", {}));
    ASSERT_GT(backend.GetNodeGeneration("test_inst", "10.0.0.3:8080"), registered_generation);
    {
        auto &host_map = backend.instance_nodes_["test_inst"];
        auto it = host_map.find("10.0.0.3:8080");
        ASSERT_TRUE(it->second->available.load());
        ASSERT_EQ(it->second->unavailable_since_ms.load(), 0);
    }

    ASSERT_EQ(EC_OK, backend.OnHeartbeat("test_inst", "99.99.99.99:8080", {{"x", "y"}}));
    ASSERT_TRUE(backend.IsNodeRegistered("test_inst", "99.99.99.99:8080"));
    ASSERT_TRUE(backend.IsNodeAvailable("test_inst", "99.99.99.99:8080"));
    ASSERT_EQ(backend.instance_nodes_["test_inst"]["99.99.99.99:8080"]->last_system_status.at("x"), "y");

    ASSERT_EQ(EC_OK, backend.Close());
}

TEST_F(EventReportBackendTest, SteadyHeartbeatDoesNotRejectConcurrentLifecycleMutationLease) {
    EventReportBackend backend(metrics_registry_);
    const ReporterSnapshotKey reporter_key{"heartbeat-mutation-lease", "10.0.0.32:8080"};
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter_key.instance_id, reporter_key.host_ip_port, {"mem"}));
    const uint64_t generation = backend.GetNodeGeneration(reporter_key.instance_id, reporter_key.host_ip_port);

    auto &node = *backend.instance_nodes_[reporter_key.instance_id][reporter_key.host_ip_port];
    node.last_heartbeat_ms.store(0, std::memory_order_relaxed);

    // Pin HEARTBEAT after it refreshes the timestamp but before it publishes
    // system status. At that point it still holds its lifecycle lease, so the
    // concurrent mutation below exercises the exact production overlap
    // without relying on scheduler timing or sleeps.
    std::unique_lock<std::mutex> status_gate(node.status_mutex);
    auto heartbeat = std::async(std::launch::async, [&] {
        return backend.OnHeartbeat(reporter_key.instance_id, reporter_key.host_ip_port, {{"load", "1"}});
    });

    const auto deadline = std::chrono::steady_clock::now() + 1s;
    while (node.last_heartbeat_ms.load(std::memory_order_acquire) == 0 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
    const bool heartbeat_reached_status_gate = node.last_heartbeat_ms.load(std::memory_order_acquire) != 0;
    if (!heartbeat_reached_status_gate) {
        status_gate.unlock();
        EXPECT_EQ(EC_OK, heartbeat.get());
        FAIL() << "heartbeat did not reach the status publication gate";
    }

    // A steady heartbeat is a lifecycle reader, not an unfenced operation:
    // lifecycle writers must still wait until its status publication ends.
    const auto lifecycle_fence = backend.GetOrCreateLifecycleFence(reporter_key);
    std::unique_lock<std::shared_mutex> lifecycle_writer(lifecycle_fence->mutex, std::try_to_lock);
    EXPECT_FALSE(lifecycle_writer.owns_lock());

    EventReportBackend::LifecycleMutationLease mutation_lease;
    const ErrorCode mutation_ec = backend.AcquireLifecycleMutationLease(reporter_key, generation, mutation_lease);

    mutation_lease.reset();
    status_gate.unlock();
    EXPECT_EQ(EC_OK, heartbeat.get());
    EXPECT_EQ(EC_OK, mutation_ec);
}

TEST_F(EventReportBackendTest, DataMutationsDoNotRefreshHeartbeat) {
    EventReportBackend backend(metrics_registry_);
    ASSERT_EQ(EC_OK, backend.Open(MakeConfig(/*hb*/ 5000, /*grace*/ 10000, /*tick*/ 50), "trace"));
    const ReporterSnapshotKey reporter_key{"test_inst", "10.0.0.31:8080"};
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter_key.instance_id, reporter_key.host_ip_port, {"mem"}));

    int64_t registered_heartbeat_ms = 0;
    {
        std::shared_lock<std::shared_mutex> lock(backend.nodes_mutex_);
        const auto instance_it = backend.instance_nodes_.find(reporter_key.instance_id);
        ASSERT_NE(backend.instance_nodes_.end(), instance_it);
        const auto host_it = instance_it->second.find(reporter_key.host_ip_port);
        ASSERT_NE(instance_it->second.end(), host_it);
        registered_heartbeat_ms = host_it->second->last_heartbeat_ms.load();
    }

    std::string delta_version;
    ASSERT_EQ(EC_OK, backend.BeginDeltaMutation(reporter_key, delta_version));
    backend.EndDeltaMutation(reporter_key);

    std::string snapshot_version;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, backend.BeginSnapshot(reporter_key, snapshot_version, retry_after_ms));
    backend.AbortSnapshotVersion(reporter_key, snapshot_version);

    {
        std::shared_lock<std::shared_mutex> lock(backend.nodes_mutex_);
        const auto &node = backend.instance_nodes_.at(reporter_key.instance_id).at(reporter_key.host_ip_port);
        EXPECT_EQ(registered_heartbeat_ms, node->last_heartbeat_ms.load());
    }
    ASSERT_EQ(EC_OK, backend.Close());
}

// (5) LivenessCheckerLoop: healthy -> unavailable -> dead
TEST_F(EventReportBackendTest, LivenessLoopHealthyToUnavailableToCleanup) {
    EventReportBackend backend(metrics_registry_);
    ASSERT_EQ(EC_OK, backend.Open(MakeConfig(/*hb*/ 100, /*grace*/ 200, /*tick*/ 20), "trace"));

    std::atomic<int> cleanup_calls{0};
    std::string cleanup_host;
    backend.SetCleanupCallback([&](const std::string & /*instance_id*/, const std::string &host, uint64_t /*gen*/) {
        cleanup_host = host;
        cleanup_calls.fetch_add(1, std::memory_order_release);
    });

    ASSERT_EQ(EC_OK, backend.RegisterNode("test_inst", "10.0.0.4:8080", {"mem"}));
    ASSERT_TRUE(backend.IsNodeAvailable("test_inst", "10.0.0.4:8080"));

    const auto unavailable_deadline = std::chrono::steady_clock::now() + 1s;
    while (std::chrono::steady_clock::now() < unavailable_deadline &&
           backend.IsNodeAvailable("test_inst", "10.0.0.4:8080")) {
        std::this_thread::sleep_for(10ms);
    }
    ASSERT_FALSE(backend.IsNodeAvailable("test_inst", "10.0.0.4:8080"));
    EXPECT_EQ(cleanup_calls.load(), 0);

    const auto cleanup_deadline = std::chrono::steady_clock::now() + 1s;
    while ((backend.IsNodeRegistered("test_inst", "10.0.0.4:8080") ||
            cleanup_calls.load(std::memory_order_acquire) == 0) &&
           std::chrono::steady_clock::now() < cleanup_deadline) {
        std::this_thread::yield();
    }
    ASSERT_FALSE(backend.IsNodeRegistered("test_inst", "10.0.0.4:8080"));
    EXPECT_GE(cleanup_calls.load(std::memory_order_acquire), 1);
    EXPECT_EQ(cleanup_host, "10.0.0.4:8080");

    ASSERT_EQ(EC_OK, backend.Close());
}

// (6) Grace-period recovery
TEST_F(EventReportBackendTest, HeartbeatWithinGraceWindowRecovers) {
    EventReportBackend backend(metrics_registry_);
    ASSERT_EQ(EC_OK, backend.Open(MakeConfig(/*hb*/ 80, /*grace*/ 5000, /*tick*/ 20), "trace"));

    std::atomic<int> cleanup_calls{0};
    backend.SetCleanupCallback([&](const std::string &, const std::string &, uint64_t /*gen*/) { ++cleanup_calls; });

    ASSERT_EQ(EC_OK, backend.RegisterNode("test_inst", "10.0.0.5:8080", {"mem"}));
    const auto unavailable_deadline = std::chrono::steady_clock::now() + 1s;
    while (std::chrono::steady_clock::now() < unavailable_deadline &&
           backend.IsNodeAvailable("test_inst", "10.0.0.5:8080")) {
        std::this_thread::sleep_for(10ms);
    }
    ASSERT_FALSE(backend.IsNodeAvailable("test_inst", "10.0.0.5:8080"));

    ASSERT_EQ(EC_OK, backend.OnHeartbeat("test_inst", "10.0.0.5:8080", {}));
    ASSERT_TRUE(backend.IsNodeAvailable("test_inst", "10.0.0.5:8080"));

    std::this_thread::sleep_for(60ms);
    EXPECT_EQ(cleanup_calls.load(), 0);

    ASSERT_EQ(EC_OK, backend.Close());
}

TEST_F(EventReportBackendTest, LivenessUnregistersBeforeCleanupAndHeartbeatCannotReviveOldSnapshot) {
    EventReportBackend backend(metrics_registry_);
    ASSERT_EQ(EC_OK, backend.Open(MakeConfig(/*hb*/ 100, /*grace*/ 50, /*tick*/ 5), "trace"));
    backend.SetSnapshotMinIntervalMsForTest(0);

    std::promise<void> cleanup_entered;
    std::promise<void> release_cleanup;
    std::promise<void> cleanup_returned;
    auto release_future = release_cleanup.get_future().share();
    std::atomic<bool> first_cleanup{true};
    backend.SetCleanupCallback([&](const std::string &, const std::string &, uint64_t) {
        if (first_cleanup.exchange(false)) {
            cleanup_entered.set_value();
            release_future.wait();
            cleanup_returned.set_value();
        }
    });

    const std::string instance_id = "test_inst";
    const std::string host = "10.0.0.50:8080";
    const ReporterSnapshotKey reporter_key{instance_id, host};
    ASSERT_EQ(EC_OK, backend.RegisterNode(instance_id, host, {"mem"}));
    const uint64_t initial_generation = backend.GetNodeGeneration(instance_id, host);

    std::string token;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, reporter_key, token, retry_after_ms));
    ASSERT_TRUE(backend.CommitSnapshotVersion(reporter_key, token));
    std::string uri;
    ASSERT_TRUE(SnapshotUriUtils::AddSnapshotVersionToUri("event_report://physical-cache:9600/mem", token, uri));
    ASSERT_EQ((std::vector<bool>{true}), backend.MightExist({uri}));

    auto cleanup_entered_future = cleanup_entered.get_future();
    ASSERT_EQ(std::future_status::ready, cleanup_entered_future.wait_for(2s));
    EXPECT_FALSE(backend.IsNodeAvailable(instance_id, host));
    EXPECT_EQ((std::vector<bool>{false}), backend.MightExist({uri}));

    // Expiry is linearized before the callback can delete metadata. A heartbeat
    // arriving while cleanup is running must observe the tombstone instead of
    // reviving a committed version whose metadata may already be gone.
    EXPECT_FALSE(backend.IsNodeRegistered(instance_id, host));
    EXPECT_EQ(initial_generation, backend.GetNodeGeneration(instance_id, host));
    EXPECT_TRUE(backend.GetSnapshotVersion(reporter_key).empty());
    EXPECT_EQ(EC_NODE_NOT_REGISTERED, backend.OnHeartbeat(instance_id, host, {}));

    release_cleanup.set_value();
    ASSERT_EQ(std::future_status::ready, cleanup_returned.get_future().wait_for(1s));
    EXPECT_FALSE(backend.IsNodeRegistered(instance_id, host));
    EXPECT_EQ((std::vector<bool>{false}), backend.MightExist({uri}));

    ASSERT_EQ(EC_OK, backend.RegisterNode(instance_id, host, {"mem"}));
    EXPECT_GT(backend.GetNodeGeneration(instance_id, host), initial_generation);
    EXPECT_TRUE(backend.GetSnapshotVersion(reporter_key).empty());

    ASSERT_EQ(EC_OK, backend.Close());
}

TEST_F(EventReportBackendTest, ConditionalUnregisterCannotRemoveNewGeneration) {
    EventReportBackend backend(metrics_registry_);
    const std::string instance_id = "generation-race";
    const std::string host = "10.0.0.90:8080";
    ASSERT_EQ(EC_OK, backend.RegisterNode(instance_id, host, {"mem"}));
    const uint64_t stale_generation = backend.GetNodeGeneration(instance_id, host);

    // Model the exact liveness window: it selected generation N, then an
    // explicit REGISTER recovered the same host before final unregister.
    ASSERT_EQ(EC_OK, backend.RegisterNode(instance_id, host, {"disk"}));
    ASSERT_GT(backend.GetNodeGeneration(instance_id, host), stale_generation);
    EXPECT_EQ(EC_MISMATCH, backend.UnregisterNodeIfGeneration(instance_id, host, stale_generation));
    EXPECT_TRUE(backend.IsNodeRegistered(instance_id, host));

    const uint64_t current_generation = backend.GetNodeGeneration(instance_id, host);
    EXPECT_EQ(EC_OK, backend.UnregisterNodeIfGeneration(instance_id, host, current_generation));
    EXPECT_FALSE(backend.IsNodeRegistered(instance_id, host));
}

TEST_F(EventReportBackendTest, HostDownAtomicallyCapturesGenerationAndLeavesReregisteredNodeIntact) {
    EventReportBackend backend(metrics_registry_);
    const std::string instance_id = "host-down-generation";
    const std::string host = "10.0.0.91:8080";
    ASSERT_EQ(EC_OK, backend.RegisterNode(instance_id, host, {"mem"}));
    const uint64_t original_generation = backend.GetNodeGeneration(instance_id, host);

    uint64_t host_down_generation = 0;
    ASSERT_EQ(EC_OK, backend.UnregisterNodeForHostDown(instance_id, host, host_down_generation));
    EXPECT_EQ(original_generation, host_down_generation);
    EXPECT_FALSE(backend.IsNodeRegistered(instance_id, host));
    uint64_t repeated_host_down_generation = 0;
    EXPECT_EQ(EC_OK, backend.UnregisterNodeForHostDown(instance_id, host, repeated_host_down_generation));
    EXPECT_EQ(host_down_generation, repeated_host_down_generation);

    ASSERT_EQ(EC_OK, backend.RegisterNode(instance_id, host, {"disk"}));
    const uint64_t restored_generation = backend.GetNodeGeneration(instance_id, host);
    EXPECT_GT(restored_generation, host_down_generation);
    EXPECT_EQ(EC_MISMATCH, backend.UnregisterNodeIfGeneration(instance_id, host, host_down_generation));
    EXPECT_TRUE(backend.IsNodeRegistered(instance_id, host));
}

TEST_F(EventReportBackendTest, CleanupLeaseFencesReregisterThroughFinalDeleteStage) {
    EventReportBackend backend(metrics_registry_);
    const ReporterSnapshotKey reporter_key{"cleanup-generation-race", "10.0.0.92:8080"};
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter_key.instance_id, reporter_key.host_ip_port, {"mem"}));
    const uint64_t cleanup_generation = backend.GetNodeGeneration(reporter_key.instance_id, reporter_key.host_ip_port);

    EventReportBackend::LifecycleMutationLease cleanup_lease;
    EXPECT_EQ(EC_MISMATCH, backend.AcquireLifecycleCleanupLease(reporter_key, cleanup_generation, cleanup_lease));
    uint64_t unregistered_generation = 0;
    ASSERT_EQ(EC_OK,
              backend.UnregisterNodeForHostDown(
                  reporter_key.instance_id, reporter_key.host_ip_port, unregistered_generation));
    ASSERT_EQ(cleanup_generation, unregistered_generation);
    ASSERT_EQ(EC_OK, backend.AcquireLifecycleCleanupLease(reporter_key, cleanup_generation, cleanup_lease));
    auto reregister = std::async(std::launch::async, [&] {
        return backend.RegisterNode(reporter_key.instance_id, reporter_key.host_ip_port, {"disk"});
    });
    EXPECT_EQ(std::future_status::timeout, reregister.wait_for(std::chrono::milliseconds(20)));

    cleanup_lease.reset();
    ASSERT_EQ(std::future_status::ready, reregister.wait_for(std::chrono::seconds(1)));
    ASSERT_EQ(EC_OK, reregister.get());
    EventReportBackend::LifecycleMutationLease stale_cleanup_lease;
    EXPECT_EQ(EC_MISMATCH, backend.AcquireLifecycleCleanupLease(reporter_key, cleanup_generation, stale_cleanup_lease));
}

TEST_F(EventReportBackendTest, LifecycleCleanupLeaseDoesNotBlockUnrelatedReporter) {
    EventReportBackend backend(metrics_registry_);
    const ReporterSnapshotKey reporter_a{"lifecycle-isolation", "10.0.0.93:8080"};
    const ReporterSnapshotKey reporter_b{"lifecycle-isolation", "10.0.0.94:8080"};
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter_a.instance_id, reporter_a.host_ip_port, {"mem"}));
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter_b.instance_id, reporter_b.host_ip_port, {"mem"}));

    const uint64_t generation_a = backend.GetNodeGeneration(reporter_a.instance_id, reporter_a.host_ip_port);
    uint64_t unregistered_generation_a = 0;
    ASSERT_EQ(
        EC_OK,
        backend.UnregisterNodeForHostDown(reporter_a.instance_id, reporter_a.host_ip_port, unregistered_generation_a));
    ASSERT_EQ(generation_a, unregistered_generation_a);
    EventReportBackend::LifecycleMutationLease cleanup_lease_a;
    ASSERT_EQ(EC_OK, backend.AcquireLifecycleCleanupLease(reporter_a, generation_a, cleanup_lease_a));

    auto register_b = std::async(std::launch::async, [&] {
        return backend.RegisterNode(reporter_b.instance_id, reporter_b.host_ip_port, {"disk"});
    });
    ASSERT_EQ(std::future_status::ready, register_b.wait_for(std::chrono::seconds(1)));
    EXPECT_EQ(EC_OK, register_b.get());

    const uint64_t generation_b = backend.GetNodeGeneration(reporter_b.instance_id, reporter_b.host_ip_port);
    EventReportBackend::LifecycleMutationLease mutation_lease_b;
    EXPECT_EQ(EC_OK, backend.AcquireLifecycleMutationLease(reporter_b, generation_b, mutation_lease_b));
}

TEST_F(EventReportBackendTest, GcCleanupLeasesDistinguishBusyFromStaleLifecycle) {
    EventReportBackend backend(metrics_registry_);
    const ReporterSnapshotKey reporter{"gc-cleanup-lease", "10.0.0.95:8080"};
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter.instance_id, reporter.host_ip_port, {"mem"}));
    const uint64_t active_generation = backend.GetNodeGeneration(reporter.instance_id, reporter.host_ip_port);

    EventReportBackend::LifecycleMutationLease lease;
    EXPECT_EQ(EventReportBackend::CleanupLeaseAcquireResult::kBusy,
              backend.AcquireDownLifecycleCleanupLease(reporter, active_generation, lease));

    uint64_t down_generation = 0;
    ASSERT_EQ(EC_OK, backend.UnregisterNodeForHostDown(reporter.instance_id, reporter.host_ip_port, down_generation));

    const auto fence = backend.FindLifecycleFence(reporter);
    ASSERT_TRUE(fence);
    std::promise<void> writer_acquired;
    std::promise<void> release_writer;
    const auto release_writer_future = release_writer.get_future().share();
    auto writer = std::async(std::launch::async, [fence, &writer_acquired, release_writer_future] {
        std::unique_lock<std::shared_mutex> lock(fence->mutex);
        writer_acquired.set_value();
        release_writer_future.wait();
    });
    ASSERT_EQ(std::future_status::ready, writer_acquired.get_future().wait_for(1s));
    EXPECT_EQ(EventReportBackend::CleanupLeaseAcquireResult::kBusy,
              backend.AcquireDownLifecycleCleanupLease(reporter, down_generation, lease));
    release_writer.set_value();
    ASSERT_EQ(std::future_status::ready, writer.wait_for(1s));
    writer.get();

    EXPECT_EQ(EventReportBackend::CleanupLeaseAcquireResult::kAcquired,
              backend.AcquireDownLifecycleCleanupLease(reporter, down_generation, lease));
    lease.reset();
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter.instance_id, reporter.host_ip_port, {"mem"}));
    EXPECT_EQ(EventReportBackend::CleanupLeaseAcquireResult::kStale,
              backend.AcquireDownLifecycleCleanupLease(reporter, down_generation, lease));

    const ReporterSnapshotKey absent_reporter{"gc-cleanup-lease", "10.0.0.96:8080"};
    uint64_t absent_generation = 99;
    EXPECT_EQ(EventReportBackend::CleanupLeaseAcquireResult::kAcquired,
              backend.AcquireAbsentReporterCleanupLease(absent_reporter, absent_generation, lease));
    EXPECT_EQ(0, absent_generation);
    lease.reset();
    ASSERT_EQ(EC_OK, backend.RegisterNode(absent_reporter.instance_id, absent_reporter.host_ip_port, {"mem"}));
    EXPECT_EQ(EventReportBackend::CleanupLeaseAcquireResult::kStale,
              backend.AcquireAbsentReporterCleanupLease(absent_reporter, absent_generation, lease));
}

TEST_F(EventReportBackendTest, EnsureNodeRegisteredMergesNewMediums) {
    EventReportBackend backend(metrics_registry_);
    ASSERT_EQ(EC_OK, backend.EnsureNodeRegistered("medium-merge", "10.0.0.91:8080", {"mem"}));
    const uint64_t generation = backend.GetNodeGeneration("medium-merge", "10.0.0.91:8080");
    ASSERT_EQ(EC_OK, backend.EnsureNodeRegistered("medium-merge", "10.0.0.91:8080", {"disk", "mem"}));
    EXPECT_EQ(generation, backend.GetNodeGeneration("medium-merge", "10.0.0.91:8080"));
    ASSERT_EQ(2u, backend.instance_nodes_["medium-merge"]["10.0.0.91:8080"]->mediums.size());
}

TEST_F(EventReportBackendTest, EnsureNodeRegisteredHandlesConcurrentKnownAndNewMediums) {
    EventReportBackend backend(metrics_registry_);
    const std::string instance_id = "medium-concurrency";
    const std::string host = "10.0.0.95:8080";
    ASSERT_EQ(EC_OK, backend.EnsureNodeRegistered(instance_id, host, {"mem"}));
    const uint64_t generation = backend.GetNodeGeneration(instance_id, host);

    std::atomic<size_t> failures{0};
    std::vector<std::thread> workers;
    for (size_t worker = 0; worker < 12; ++worker) {
        workers.emplace_back([&, worker] {
            const std::string medium = worker % 2 == 0 ? "mem" : "disk";
            for (size_t iteration = 0; iteration < 200; ++iteration) {
                if (backend.EnsureNodeRegistered(instance_id, host, {medium}) != EC_OK) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto &worker : workers) {
        worker.join();
    }

    EXPECT_EQ(0u, failures.load(std::memory_order_relaxed));
    EXPECT_EQ(generation, backend.GetNodeGeneration(instance_id, host));
    const auto &mediums = backend.instance_nodes_[instance_id][host]->mediums;
    EXPECT_EQ((std::set<std::string>{"disk", "mem"}), (std::set<std::string>(mediums.begin(), mediums.end())));
}

// (7) Re-registration after cleanup
TEST_F(EventReportBackendTest, RegisterAfterCleanupCreatesNewEntry) {
    EventReportBackend backend(metrics_registry_);
    ASSERT_EQ(EC_OK, backend.Open(MakeConfig(/*hb*/ 80, /*grace*/ 120, /*tick*/ 20), "trace"));

    std::atomic<int> cleanup_calls{0};
    backend.SetCleanupCallback([&](const std::string &, const std::string &, uint64_t /*gen*/) { ++cleanup_calls; });

    ASSERT_EQ(EC_OK, backend.RegisterNode("test_inst", "10.0.0.6:8080", {"mem"}));
    for (int i = 0; i < 80 && cleanup_calls.load() == 0; ++i) {
        std::this_thread::sleep_for(20ms);
    }
    ASSERT_GE(cleanup_calls.load(), 1);

    const auto cleanup_deadline = std::chrono::steady_clock::now() + 1s;
    while (backend.IsNodeRegistered("test_inst", "10.0.0.6:8080") &&
           std::chrono::steady_clock::now() < cleanup_deadline) {
        std::this_thread::yield();
    }
    ASSERT_FALSE(backend.IsNodeRegistered("test_inst", "10.0.0.6:8080"));

    ASSERT_EQ(EC_OK, backend.RegisterNode("test_inst", "10.0.0.6:8080", {"mem", "disk"}));
    ASSERT_TRUE(backend.IsNodeAvailable("test_inst", "10.0.0.6:8080"));
    {
        std::shared_lock<std::shared_mutex> lock(backend.nodes_mutex_);
        auto instance_it = backend.instance_nodes_.find("test_inst");
        ASSERT_NE(instance_it, backend.instance_nodes_.end());
        auto &host_map = instance_it->second;
        auto it = host_map.find("10.0.0.6:8080");
        ASSERT_NE(it, host_map.end());
        EXPECT_EQ(it->second->mediums.size(), 2u);
    }

    ASSERT_EQ(EC_OK, backend.Close());
}

// (8) EVENT_HOST_DOWN: immediate removal, no cleanup callback
TEST_F(EventReportBackendTest, HostDownRemovesNodeFromTable) {
    EventReportBackend backend(metrics_registry_);
    ASSERT_EQ(EC_OK, backend.Open(MakeConfig(/*hb*/ 200, /*grace*/ 400, /*tick*/ 50), "trace"));

    std::atomic<int> cleanup_calls{0};
    backend.SetCleanupCallback([&](const std::string &, const std::string &, uint64_t /*gen*/) { ++cleanup_calls; });

    ASSERT_EQ(EC_OK, backend.RegisterNode("test_inst", "10.0.0.7:8080", {"mem"}));
    ASSERT_TRUE(backend.IsNodeAvailable("test_inst", "10.0.0.7:8080"));

    backend.SetNodeUnavailable("test_inst", "10.0.0.7:8080");
    ASSERT_FALSE(backend.IsNodeAvailable("test_inst", "10.0.0.7:8080"));
    ASSERT_EQ(EC_OK, backend.UnregisterNode("test_inst", "10.0.0.7:8080"));

    EXPECT_EQ(backend.instance_nodes_["test_inst"].count("10.0.0.7:8080"), 0u);

    std::this_thread::sleep_for(500ms);
    EXPECT_EQ(cleanup_calls.load(), 0);

    ASSERT_EQ(EC_OK, backend.Close());
}

// (9) Generation counter fences stale cleanup
TEST_F(EventReportBackendTest, GenerationBumpsOnReRegistration) {
    EventReportBackend backend(metrics_registry_);
    ASSERT_EQ(EC_OK, backend.Open(MakeConfig(/*hb*/ 200, /*grace*/ 5000, /*tick*/ 50), "trace"));

    const std::string host = "10.0.0.8:8080";
    ASSERT_EQ(0u, backend.GetNodeGeneration("test_inst", host));

    ASSERT_EQ(EC_OK, backend.RegisterNode("test_inst", host, {"mem"}));
    ASSERT_EQ(1u, backend.GetNodeGeneration("test_inst", host));

    backend.SetNodeUnavailable("test_inst", host);
    ASSERT_EQ(EC_OK, backend.UnregisterNode("test_inst", host));
    ASSERT_EQ(1u, backend.GetNodeGeneration("test_inst", host));

    ASSERT_EQ(EC_OK, backend.RegisterNode("test_inst", host, {"mem", "disk"}));
    ASSERT_EQ(2u, backend.GetNodeGeneration("test_inst", host));

    ASSERT_EQ(EC_OK, backend.RegisterNode("test_inst", host, {"ssd"}));
    ASSERT_EQ(3u, backend.GetNodeGeneration("test_inst", host));

    ASSERT_EQ(EC_OK, backend.Close());
}

// (10) Cleanup callback receives correct generation
TEST_F(EventReportBackendTest, LivenessLoopPassesGenerationToCallback) {
    EventReportBackend backend(metrics_registry_);
    ASSERT_EQ(EC_OK, backend.Open(MakeConfig(/*hb*/ 80, /*grace*/ 120, /*tick*/ 20), "trace"));

    std::atomic<uint64_t> received_gen{0};
    backend.SetCleanupCallback(
        [&](const std::string &, const std::string &, uint64_t gen) { received_gen.store(gen); });

    const std::string host = "10.0.0.9:8080";
    ASSERT_EQ(EC_OK, backend.RegisterNode("test_inst", host, {"mem"}));
    uint64_t expected_gen = backend.GetNodeGeneration("test_inst", host);

    for (int i = 0; i < 80 && received_gen.load() == 0; ++i) {
        std::this_thread::sleep_for(20ms);
    }
    EXPECT_EQ(received_gen.load(), expected_gen);

    ASSERT_EQ(EC_OK, backend.Close());
}

TEST_F(EventReportBackendTest, OnHeartbeatPublishesMetricsGauges) {
    EventReportBackend backend(metrics_registry_);
    ASSERT_EQ(EC_OK, backend.Open(MakeConfig(/*hb*/ 5000, /*grace*/ 10000, /*tick*/ 50), "trace"));
    ASSERT_EQ(EC_OK, backend.RegisterNode("test_inst", "10.0.0.10:9600", {"mem"}));

    backend.OnHeartbeat("test_inst",
                        "10.0.0.10:9600",
                        {
                            {"hit_rate", "0.85"},
                            {"active_leases", "5"},
                            {"non_numeric_field", "BOTH_OK"},
                        });

    auto hit_rate_data = metrics_registry_->GetMetricsData("event_report.hit_rate");
    ASSERT_NE(hit_rate_data, nullptr);
    MetricsTags expected_tags = {
        {"instance_id", "test_inst"}, {"host", "10.0.0.10:9600"}, {"type", "event_report_l1p5"}};
    auto gauge = hit_rate_data->GetOrCreateGauge(expected_tags);
    ASSERT_DOUBLE_EQ(0.85, gauge.Get());

    auto leases_data = metrics_registry_->GetMetricsData("event_report.active_leases");
    ASSERT_NE(leases_data, nullptr);
    auto leases_gauge = leases_data->GetOrCreateGauge(expected_tags);
    ASSERT_DOUBLE_EQ(5.0, leases_gauge.Get());

    auto non_numeric = metrics_registry_->GetMetricsData("event_report.non_numeric_field");
    ASSERT_EQ(non_numeric, nullptr);

    backend.OnHeartbeat("test_inst",
                        "10.0.0.10:9600",
                        {
                            {"hit_rate", "0.90"},
                            {"brand_new_metric", "42"},
                        });

    auto new_data = metrics_registry_->GetMetricsData("event_report.brand_new_metric");
    ASSERT_NE(new_data, nullptr);
    auto new_gauge = new_data->GetOrCreateGauge(expected_tags);
    ASSERT_DOUBLE_EQ(42.0, new_gauge.Get());
    ASSERT_DOUBLE_EQ(0.90, gauge.Get());
    EXPECT_FALSE(leases_data->GetGauge(expected_tags).has_value());

    // A non-numeric replacement is also a full-snapshot removal rather than
    // leaving the prior numeric sample visible forever.
    ASSERT_EQ(EC_OK, backend.OnHeartbeat("test_inst", "10.0.0.10:9600", {{"hit_rate", "unknown"}}));
    EXPECT_FALSE(hit_rate_data->GetGauge(expected_tags).has_value());

    // strtod accepts these spellings, but non-finite values are not valid
    // operational gauges and must not poison downstream metric aggregation.
    ASSERT_EQ(EC_OK,
              backend.OnHeartbeat("test_inst", "10.0.0.10:9600", {{"nan_metric", "nan"}, {"inf_metric", "inf"}}));
    EXPECT_EQ(nullptr, metrics_registry_->GetMetricsData("event_report.nan_metric"));
    EXPECT_EQ(nullptr, metrics_registry_->GetMetricsData("event_report.inf_metric"));

    ASSERT_EQ(EC_OK, backend.Close());
}

TEST_F(EventReportBackendTest, MetricsGaugesAreIsolatedByEventReportType) {
    EventReportBackend l1p5_backend(metrics_registry_);
    EventReportBackend l2_backend(metrics_registry_);
    ASSERT_EQ(EC_OK, l1p5_backend.Open(MakeConfig(), "trace"));
    ASSERT_EQ(
        EC_OK,
        l2_backend.Open(MakeConfig(5000, 10000, 50, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2), "trace"));

    const std::string instance_id = "test_inst";
    const std::string host = "10.0.0.10:9600";
    ASSERT_EQ(EC_OK, l1p5_backend.RegisterNode(instance_id, host, {"mem"}));
    ASSERT_EQ(EC_OK, l2_backend.RegisterNode(instance_id, host, {"mem"}));

    ASSERT_EQ(EC_OK, l1p5_backend.OnHeartbeat(instance_id, host, {{"used_bytes", "100"}}));
    ASSERT_EQ(EC_OK, l2_backend.OnHeartbeat(instance_id, host, {{"used_bytes", "200"}}));

    auto data = metrics_registry_->GetMetricsData("event_report.used_bytes");
    ASSERT_NE(data, nullptr);
    MetricsTags l1p5_tags = {{"instance_id", instance_id}, {"host", host}, {"type", "event_report_l1p5"}};
    MetricsTags l2_tags = {{"instance_id", instance_id}, {"host", host}, {"type", "event_report_l2"}};
    ASSERT_DOUBLE_EQ(100.0, data->GetOrCreateGauge(l1p5_tags).Get());
    ASSERT_DOUBLE_EQ(200.0, data->GetOrCreateGauge(l2_tags).Get());

    l1p5_backend.SetNodeUnavailable(instance_id, host);
    ASSERT_DOUBLE_EQ(0.0, data->GetOrCreateGauge(l1p5_tags).Get());
    ASSERT_DOUBLE_EQ(200.0, data->GetOrCreateGauge(l2_tags).Get());

    ASSERT_EQ(EC_OK, l2_backend.UnregisterNode(instance_id, host));
    auto values = data->GetMetricsValues();
    for (const auto &[tags, val] : values) {
        ASSERT_NE(tags, l2_tags) << "l2 gauge should have been removed";
    }
    ASSERT_DOUBLE_EQ(0.0, data->GetOrCreateGauge(l1p5_tags).Get());

    ASSERT_EQ(EC_OK, l1p5_backend.Close());
    ASSERT_EQ(EC_OK, l2_backend.Close());
}

TEST_F(EventReportBackendTest, UnavailableWaitsForHeartbeatPublicationBeforeClearingNewGauges) {
    EventReportBackend backend(metrics_registry_);
    ASSERT_EQ(EC_OK, backend.Open(MakeConfig(60000, 120000, 60000), "trace"));
    const ReporterSnapshotKey reporter{"test_inst", "10.0.0.10:9600"};
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter.instance_id, reporter.host_ip_port, {"mem"}));
    ASSERT_EQ(EC_OK, backend.OnHeartbeat(reporter.instance_id, reporter.host_ip_port, {{"old_metric", "1"}}));
    const auto &info = *backend.instance_nodes_.at(reporter.instance_id).at(reporter.host_ip_port);
    const MetricsTags tags = info.metrics_tags;
    auto old_data = metrics_registry_->GetMetricsData("event_report.old_metric");

    // Hold metric publication after the nodes -> status lock handoff. The
    // unavailable transition must clear the newly published full snapshot.
    std::unique_lock<std::mutex> metrics_lock(metrics_registry_->mutex_);
    auto heartbeat = std::async(std::launch::async, [&] {
        return backend.OnHeartbeat(reporter.instance_id, reporter.host_ip_port, {{"new_metric", "42"}});
    });
    bool publishing = false;
    const auto deadline = std::chrono::steady_clock::now() + 1s;
    while (std::chrono::steady_clock::now() < deadline) {
        std::unique_lock<std::mutex> status_lock(info.status_mutex, std::try_to_lock);
        if (!status_lock.owns_lock()) {
            publishing = true;
            break;
        }
        std::this_thread::yield();
    }
    EXPECT_TRUE(publishing);
    auto unavailable = std::async(std::launch::async,
                                  [&] { backend.SetNodeUnavailable(reporter.instance_id, reporter.host_ip_port); });
    const auto unavailable_deadline = std::chrono::steady_clock::now() + 1s;
    while (info.available.load() && std::chrono::steady_clock::now() < unavailable_deadline) {
        std::this_thread::yield();
    }
    EXPECT_FALSE(info.available.load());
    EXPECT_EQ(std::future_status::timeout, unavailable.wait_for(20ms));
    metrics_lock.unlock();
    EXPECT_EQ(EC_OK, heartbeat.get());
    unavailable.get();

    EXPECT_FALSE(old_data->GetGauge(tags).has_value());
    auto new_data = metrics_registry_->GetMetricsData("event_report.new_metric");
    ASSERT_NE(nullptr, new_data);
    auto gauge = new_data->GetGauge(tags);
    ASSERT_TRUE(gauge.has_value());
    EXPECT_DOUBLE_EQ(0.0, gauge->Get());
    EXPECT_EQ((std::map<std::string, std::string>{{"new_metric", "42"}}), info.last_system_status);
    EXPECT_EQ(tags, info.metrics_tags);
}

TEST(EventReportBackendSnapshotTest, HeartbeatWithoutMetricsReplacesAndClearsStatus) {
    EventReportBackend backend(nullptr);
    const ReporterSnapshotKey reporter{"instance-a", "10.0.0.1:8080"};
    ASSERT_EQ(EC_OK, backend.OnHeartbeat(reporter.instance_id, reporter.host_ip_port, {{"version", "v1"}}));
    const auto &info = *backend.instance_nodes_.at(reporter.instance_id).at(reporter.host_ip_port);
    EXPECT_EQ("v1", info.last_system_status.at("version"));
    ASSERT_EQ(EC_OK, backend.OnHeartbeat(reporter.instance_id, reporter.host_ip_port, {{"load", "2"}}));
    EXPECT_EQ((std::map<std::string, std::string>{{"load", "2"}}), info.last_system_status);
    ASSERT_EQ(EC_OK, backend.OnHeartbeat(reporter.instance_id, reporter.host_ip_port, {}));
    EXPECT_TRUE(info.last_system_status.empty());
}

TEST_F(EventReportBackendTest, SetNodeUnavailableZerosGauges) {
    EventReportBackend backend(metrics_registry_);
    ASSERT_EQ(EC_OK, backend.Open(MakeConfig(/*hb*/ 5000, /*grace*/ 10000, /*tick*/ 50), "trace"));

    ASSERT_EQ(EC_OK, backend.RegisterNode("test_inst", "10.0.0.30:9600", {"mem"}));
    ASSERT_EQ(EC_OK, backend.RegisterNode("test_inst", "10.0.0.31:9600", {"mem"}));

    backend.OnHeartbeat("test_inst", "10.0.0.30:9600", {{"hit_rate", "0.90"}, {"mem_used", "8192"}});
    backend.OnHeartbeat("test_inst", "10.0.0.31:9600", {{"hit_rate", "0.80"}, {"mem_used", "4096"}});

    MetricsTags tags_30 = {{"instance_id", "test_inst"}, {"host", "10.0.0.30:9600"}, {"type", "event_report_l1p5"}};
    MetricsTags tags_31 = {{"instance_id", "test_inst"}, {"host", "10.0.0.31:9600"}, {"type", "event_report_l1p5"}};

    auto hr_data = metrics_registry_->GetMetricsData("event_report.hit_rate");
    ASSERT_NE(hr_data, nullptr);
    ASSERT_DOUBLE_EQ(0.90, hr_data->GetOrCreateGauge(tags_30).Get());
    ASSERT_DOUBLE_EQ(0.80, hr_data->GetOrCreateGauge(tags_31).Get());

    backend.SetNodeUnavailable("test_inst", "10.0.0.30:9600");

    ASSERT_DOUBLE_EQ(0.0, hr_data->GetOrCreateGauge(tags_30).Get());
    auto mu_data = metrics_registry_->GetMetricsData("event_report.mem_used");
    ASSERT_DOUBLE_EQ(0.0, mu_data->GetOrCreateGauge(tags_30).Get());

    ASSERT_DOUBLE_EQ(0.80, hr_data->GetOrCreateGauge(tags_31).Get());
    ASSERT_DOUBLE_EQ(4096, mu_data->GetOrCreateGauge(tags_31).Get());

    backend.SetNodeUnavailable("test_inst", "10.0.0.30:9600");
    ASSERT_DOUBLE_EQ(0.0, hr_data->GetOrCreateGauge(tags_30).Get());

    ASSERT_EQ(EC_OK, backend.Close());
}

TEST_F(EventReportBackendTest, UnregisterNodeCleansUpGauges) {
    EventReportBackend backend(metrics_registry_);
    ASSERT_EQ(EC_OK, backend.Open(MakeConfig(/*hb*/ 5000, /*grace*/ 10000, /*tick*/ 50), "trace"));

    ASSERT_EQ(EC_OK, backend.RegisterNode("test_inst", "10.0.0.20:9600", {"mem"}));
    ASSERT_EQ(EC_OK, backend.RegisterNode("test_inst", "10.0.0.21:9600", {"mem"}));

    backend.OnHeartbeat("test_inst", "10.0.0.20:9600", {{"hit_rate", "0.75"}, {"mem_used", "4096"}});
    backend.OnHeartbeat("test_inst", "10.0.0.21:9600", {{"hit_rate", "0.60"}, {"mem_used", "2048"}});

    MetricsTags tags_20 = {{"instance_id", "test_inst"}, {"host", "10.0.0.20:9600"}, {"type", "event_report_l1p5"}};
    MetricsTags tags_21 = {{"instance_id", "test_inst"}, {"host", "10.0.0.21:9600"}, {"type", "event_report_l1p5"}};

    auto hr_data = metrics_registry_->GetMetricsData("event_report.hit_rate");
    ASSERT_NE(hr_data, nullptr);
    ASSERT_DOUBLE_EQ(0.75, hr_data->GetOrCreateGauge(tags_20).Get());
    ASSERT_DOUBLE_EQ(0.60, hr_data->GetOrCreateGauge(tags_21).Get());

    ASSERT_EQ(EC_OK, backend.UnregisterNode("test_inst", "10.0.0.20:9600"));

    auto hr_values = hr_data->GetMetricsValues();
    for (const auto &[tags, val] : hr_values) {
        ASSERT_NE(tags, tags_20) << "node 20 gauge should have been removed";
    }
    auto mu_data = metrics_registry_->GetMetricsData("event_report.mem_used");
    auto mu_values = mu_data->GetMetricsValues();
    for (const auto &[tags, val] : mu_values) {
        ASSERT_NE(tags, tags_20) << "node 20 gauge should have been removed";
    }

    ASSERT_DOUBLE_EQ(0.60, hr_data->GetOrCreateGauge(tags_21).Get());
    ASSERT_DOUBLE_EQ(2048, mu_data->GetOrCreateGauge(tags_21).Get());

    ASSERT_EQ(EC_OK, backend.Close());
}

TEST_F(EventReportBackendTest, TwoInstancesSameHostIsolated) {
    EventReportBackend backend(metrics_registry_);
    ASSERT_EQ(EC_OK, backend.Open(MakeConfig(/*hb*/ 200, /*grace*/ 5000, /*tick*/ 50), "trace"));

    const std::string host = "10.0.0.50:8080";
    const std::string inst_a = "instance_a";
    const std::string inst_b = "instance_b";

    ASSERT_EQ(EC_OK, backend.RegisterNode(inst_a, host, {"mem"}));
    ASSERT_EQ(EC_OK, backend.RegisterNode(inst_b, host, {"mem", "disk"}));

    ASSERT_TRUE(backend.IsNodeAvailable(inst_a, host));
    ASSERT_TRUE(backend.IsNodeAvailable(inst_b, host));

    ASSERT_EQ(1u, backend.GetNodeGeneration(inst_a, host));
    ASSERT_EQ(1u, backend.GetNodeGeneration(inst_b, host));

    backend.SetNodeUnavailable(inst_a, host);
    ASSERT_FALSE(backend.IsNodeAvailable(inst_a, host));
    ASSERT_TRUE(backend.IsNodeAvailable(inst_b, host));

    ASSERT_EQ(EC_OK, backend.OnHeartbeat(inst_b, host, {{"metric", "42"}}));
    ASSERT_TRUE(backend.IsNodeAvailable(inst_b, host));

    ASSERT_EQ(EC_OK, backend.UnregisterNode(inst_a, host));
    ASSERT_EQ(EC_NOENT, backend.UnregisterNode(inst_a, host));
    ASSERT_TRUE(backend.IsNodeAvailable(inst_b, host));
    ASSERT_EQ(1u, backend.GetNodeGeneration(inst_a, host));

    ASSERT_EQ(EC_OK, backend.RegisterNode(inst_a, host, {"ssd"}));
    ASSERT_EQ(2u, backend.GetNodeGeneration(inst_a, host));
    ASSERT_EQ(1u, backend.GetNodeGeneration(inst_b, host));

    ASSERT_EQ(EC_OK, backend.Close());
}

TEST(EventReportBackendSnapshotTest, UnregisteredReporterCannotCreateDeltaVersion) {
    EventReportBackend backend(nullptr);
    const ReporterSnapshotKey scope{"instance-a", "10.0.0.1:8080"};

    std::string committed;
    EXPECT_EQ(EC_SNAPSHOT_REQUIRED, backend.BeginDeltaMutation(scope, committed));
    EXPECT_TRUE(committed.empty());
    EXPECT_TRUE(backend.GetSnapshotVersion(scope).empty());
}

TEST(EventReportBackendSnapshotTest, RegisteredReporterFirstDeltaCreatesReusableVersion) {
    EventReportBackend backend(nullptr);
    const ReporterSnapshotKey reporter_key{"instance-a", "10.0.0.1:8080"};
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter_key.instance_id, reporter_key.host_ip_port, {"hbm"}));

    std::string first;
    ASSERT_EQ(EC_OK, backend.BeginDeltaMutation(reporter_key, first));
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(first));
    EXPECT_EQ(first, backend.GetSnapshotVersion(reporter_key));
    backend.EndDeltaMutation(reporter_key);

    std::string second;
    ASSERT_EQ(EC_OK, backend.BeginDeltaMutation(reporter_key, second));
    EXPECT_EQ(first, second);
    backend.EndDeltaMutation(reporter_key);

    // An idle delta no longer notifies the CV. A later snapshot must still
    // observe the already-drained count without waiting for a notification.
    std::string candidate;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, backend.BeginSnapshot(reporter_key, candidate, retry_after_ms));
    EXPECT_TRUE(backend.CommitSnapshotVersion(reporter_key, candidate));
}

TEST(EventReportBackendSnapshotTest, ConcurrentFirstDeltasPublishExactlyOneReusableVersion) {
    EventReportBackend backend(nullptr);
    const ReporterSnapshotKey reporter_key{"instance-a", "10.0.0.2:8080"};
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter_key.instance_id, reporter_key.host_ip_port, {"hbm"}));

    constexpr size_t kThreadCount = 32;
    std::atomic<bool> start{false};
    std::vector<ErrorCode> ecs(kThreadCount, EC_ERROR);
    std::vector<std::string> versions(kThreadCount);
    std::vector<std::thread> threads;
    threads.reserve(kThreadCount);
    for (size_t i = 0; i < kThreadCount; ++i) {
        threads.emplace_back([&, i] {
            while (!start.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            ecs[i] = backend.BeginDeltaMutation(reporter_key, versions[i]);
            if (ecs[i] == EC_OK) {
                backend.EndDeltaMutation(reporter_key);
            }
        });
    }
    start.store(true, std::memory_order_release);
    for (auto &thread : threads) {
        thread.join();
    }

    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(versions.front()));
    for (size_t i = 0; i < kThreadCount; ++i) {
        EXPECT_EQ(EC_OK, ecs[i]) << "thread=" << i;
        EXPECT_EQ(versions.front(), versions[i]) << "thread=" << i;
    }
    EXPECT_EQ(versions.front(), backend.GetSnapshotVersion(reporter_key));
}

TEST(EventReportBackendSnapshotTest, SnapshotCommitPublishesOpaqueToken) {
    EventReportBackend backend(nullptr);
    backend.SetSnapshotMinIntervalMsForTest(0);
    const ReporterSnapshotKey scope{"instance-a", "10.0.0.1:8080"};

    std::string candidate;
    uint64_t retry_after_ms = 123;
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, scope, candidate, retry_after_ms));
    EXPECT_EQ(0u, retry_after_ms);
    EXPECT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(candidate));
    EXPECT_TRUE(backend.GetSnapshotVersion(scope).empty());

    EXPECT_TRUE(backend.CommitSnapshotVersion(scope, candidate));
    EXPECT_EQ(candidate, backend.GetSnapshotVersion(scope));

    std::string committed;
    ASSERT_EQ(EC_OK, backend.BeginDeltaMutation(scope, committed));
    EXPECT_EQ(candidate, committed);
    backend.EndDeltaMutation(scope);
}

TEST(EventReportBackendSnapshotTest, ShrinkAdmissionUsesOnlyTheCurrentReporterAndCommittedCount) {
    EventReportBackend backend(nullptr);
    backend.SetSnapshotMinIntervalMsForTest(0);
    const ReporterSnapshotKey reporter{"instance-a", "192.0.2.1:8080"};
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter.instance_id, reporter.host_ip_port, {"mem"}));
    std::string version;
    uint64_t retry_ms = 0;
    const auto shrink = [&](size_t count) {
        return backend.BeginSnapshot(reporter, version, retry_ms, nullptr, count, /*require_shrink=*/true);
    };
    EXPECT_EQ(EC_OUT_OF_LIMIT, shrink(1));
    ASSERT_EQ(EC_OK, backend.BeginSnapshot(reporter, version, retry_ms, nullptr, 80));
    ASSERT_TRUE(backend.CommitSnapshotVersion(reporter, version));
    const auto epoch = backend.GetSnapshotAttemptEpoch(reporter);
    std::string delta;
    ASSERT_EQ(EC_OK, backend.BeginDeltaMutation(reporter, delta));
    EXPECT_EQ(EC_SNAPSHOT_IN_PROGRESS, shrink(20));
    backend.EndDeltaMutation(reporter, 0, delta, -60);
    EXPECT_EQ(EC_OUT_OF_LIMIT, shrink(20));
    EXPECT_EQ(epoch, backend.GetSnapshotAttemptEpoch(reporter));

    ASSERT_EQ(EC_OK, shrink(10));
    backend.AbortSnapshotVersion(reporter, version);
    ASSERT_EQ(EC_OK, shrink(15));
    ASSERT_TRUE(backend.CommitSnapshotVersion(reporter, version));
    EXPECT_EQ(EC_OUT_OF_LIMIT, shrink(15));
    ASSERT_EQ(EC_OK, backend.UnregisterNode(reporter.instance_id, reporter.host_ip_port));
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter.instance_id, reporter.host_ip_port, {"mem"}));
    EXPECT_EQ(EC_OUT_OF_LIMIT, shrink(1));
    ASSERT_EQ(EC_OK, shrink(0));
    ASSERT_TRUE(backend.CommitSnapshotVersion(reporter, version));
}

TEST(EventReportBackendSnapshotTest, RecoveryAdmissionIsFencedAndNeverReissuedByRegistrationOrAbort) {
    EventReportBackend backend(nullptr);
    backend.SetSnapshotMinIntervalMsForTest(0);
    const ReporterSnapshotKey reporter{"instance", "192.0.2.40:8080"};
    auto register_node = [&] { return backend.RegisterNode(reporter.instance_id, reporter.host_ip_port, {"mem"}); };
    ASSERT_EQ(EC_OK, register_node());
    const auto stale = backend.SnapshotRecoveryGeneration(reporter);
    ASSERT_NE(0u, stale);
    ASSERT_EQ(EC_OK, register_node());
    std::string version;
    uint64_t retry = 0;
    auto admit = [&](uint64_t generation) {
        return backend.BeginSnapshot(reporter, version, retry, nullptr, 4, true, generation);
    };
    EXPECT_EQ(EC_OUT_OF_LIMIT, admit(stale));
    const auto generation = backend.SnapshotRecoveryGeneration(reporter);
    ASSERT_NE(0u, generation);
    ASSERT_EQ(EC_OK, admit(generation));
    const auto first = version;
    EXPECT_EQ(EC_SNAPSHOT_IN_PROGRESS, admit(generation));
    backend.AbortSnapshotVersion(reporter, first);
    EXPECT_EQ(EC_OUT_OF_LIMIT, admit(generation));
    ASSERT_EQ(EC_OK, register_node());
    EXPECT_EQ(0u, backend.SnapshotRecoveryGeneration(reporter));
    ASSERT_EQ(EC_OK, backend.UnregisterNode(reporter.instance_id, reporter.host_ip_port));
    ASSERT_EQ(EC_OK, register_node());
    EXPECT_EQ(0u, backend.SnapshotRecoveryGeneration(reporter));
}

TEST(EventReportBackendSnapshotTest, RecoveredSnapshotRestoresCountAndRejectsReplay) {
    EventReportBackend backend(nullptr);
    backend.SetSnapshotMinIntervalMsForTest(0);
    const ReporterSnapshotKey reporter{"instance", "192.0.2.41:8080"};
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter.instance_id, reporter.host_ip_port, {"mem"}));
    const auto generation = backend.SnapshotRecoveryGeneration(reporter);
    std::string version;
    uint64_t retry = 0;
    ASSERT_EQ(EC_OK, backend.BeginSnapshot(reporter, version, retry, nullptr, 2, true, generation));
    ASSERT_TRUE(backend.CommitSnapshotVersion(reporter, version));
    EXPECT_EQ(0u, backend.SnapshotRecoveryGeneration(reporter));
    EXPECT_EQ(EC_OUT_OF_LIMIT, backend.BeginSnapshot(reporter, version, retry, nullptr, 2, true, generation));
    ASSERT_EQ(EC_OK, backend.BeginSnapshot(reporter, version, retry, nullptr, 1, true));
    ASSERT_TRUE(backend.CommitSnapshotVersion(reporter, version));
}

TEST(EventReportBackendSnapshotTest, SnapshotCommitRejectsChangedLifecycleGeneration) {
    EventReportBackend backend(nullptr);
    backend.SetSnapshotMinIntervalMsForTest(0);
    const ReporterSnapshotKey reporter_key{"instance-commit-fence", "10.0.0.71:8080"};
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter_key.instance_id, reporter_key.host_ip_port, {"mem"}));

    std::string candidate;
    uint64_t retry_after_ms = 0;
    uint64_t admitted_generation = 0;
    ASSERT_EQ(EC_OK, backend.BeginSnapshot(reporter_key, candidate, retry_after_ms, &admitted_generation));
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(candidate));
    EXPECT_EQ(SnapshotUriUtils::kSnapshotVersionHexLength, candidate.size());
    ASSERT_NE(0u, admitted_generation);

    // An explicit REGISTER is a lifecycle boundary. A snapshot admitted by
    // the previous lifecycle must not publish after that boundary even if its
    // metadata phase already completed.
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter_key.instance_id, reporter_key.host_ip_port, {"mem"}));
    ASSERT_NE(admitted_generation, backend.GetNodeGeneration(reporter_key.instance_id, reporter_key.host_ip_port));
    EXPECT_EQ(EC_NODE_NOT_REGISTERED,
              backend.CommitSnapshotVersionIfGeneration(reporter_key, candidate, admitted_generation));
    EXPECT_TRUE(backend.GetSnapshotVersion(reporter_key).empty());
    backend.AbortSnapshotVersion(reporter_key, candidate);
}

TEST(EventReportBackendSnapshotTest, SnapshotCleanupLeaseFencesLaterAttemptAdmission) {
    EventReportBackend backend(nullptr);
    backend.SetSnapshotMinIntervalMsForTest(0);
    const ReporterSnapshotKey reporter_key{"instance-cleanup-fence", "10.0.0.72:8080"};
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter_key.instance_id, reporter_key.host_ip_port, {"mem"}));

    std::string committed;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, backend.BeginSnapshot(reporter_key, committed, retry_after_ms));
    ASSERT_TRUE(backend.CommitSnapshotVersion(reporter_key, committed));
    const uint64_t cleanup_generation = backend.GetNodeGeneration(reporter_key.instance_id, reporter_key.host_ip_port);
    const uint64_t cleanup_attempt_epoch = backend.GetSnapshotAttemptEpoch(reporter_key);

    EventReportBackend::LifecycleMutationLease cleanup_lease;
    ASSERT_EQ(EC_OK,
              backend.AcquireSnapshotCleanupLease(
                  reporter_key, cleanup_generation, committed, cleanup_attempt_epoch, cleanup_lease));

    std::promise<void> attempt_started;
    std::string next_candidate;
    auto next_attempt = std::async(std::launch::async, [&] {
        attempt_started.set_value();
        uint64_t retry_ms = 0;
        return backend.BeginSnapshot(reporter_key, next_candidate, retry_ms);
    });
    attempt_started.get_future().wait();
    EXPECT_EQ(std::future_status::timeout, next_attempt.wait_for(20ms));

    // Releasing the old cleanup's final-delete lease lets the next attempt
    // publish its epoch. The same cleanup identity must then be rejected even
    // though the reporter lifecycle generation itself has not changed.
    cleanup_lease.reset();
    ASSERT_EQ(std::future_status::ready, next_attempt.wait_for(1s));
    ASSERT_EQ(EC_OK, next_attempt.get());
    ASSERT_GT(backend.GetSnapshotAttemptEpoch(reporter_key), cleanup_attempt_epoch);

    EventReportBackend::LifecycleMutationLease stale_cleanup_lease;
    EXPECT_EQ(EC_MISMATCH,
              backend.AcquireSnapshotCleanupLease(
                  reporter_key, cleanup_generation, committed, cleanup_attempt_epoch, stale_cleanup_lease));
    EXPECT_FALSE(stale_cleanup_lease);
    backend.AbortSnapshotVersion(reporter_key, next_candidate);
}

TEST(EventReportBackendSnapshotTest, SnapshotCommitAndCleanupWaitForTransientLifecycleWriter) {
    EventReportBackend backend(nullptr);
    backend.SetSnapshotMinIntervalMsForTest(0);
    const ReporterSnapshotKey reporter_key{"instance-transient-writer", "10.0.0.74:8080"};
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter_key.instance_id, reporter_key.host_ip_port, {"mem"}));

    std::string candidate;
    uint64_t retry_after_ms = 0;
    uint64_t lifecycle_generation = 0;
    ASSERT_EQ(EC_OK, backend.BeginSnapshot(reporter_key, candidate, retry_after_ms, &lifecycle_generation));
    const auto lifecycle_fence = backend.GetOrCreateLifecycleFence(reporter_key);
    ASSERT_TRUE(lifecycle_fence);

    {
        std::unique_lock<std::shared_mutex> transient_writer(lifecycle_fence->mutex);
        std::promise<void> call_started;
        auto commit = std::async(std::launch::async, [&] {
            call_started.set_value();
            return backend.CommitSnapshotVersionIfGeneration(reporter_key, candidate, lifecycle_generation);
        });
        call_started.get_future().wait();
        EXPECT_EQ(std::future_status::timeout, commit.wait_for(20ms));
        transient_writer.unlock();
        ASSERT_EQ(std::future_status::ready, commit.wait_for(1s));
        EXPECT_EQ(EC_OK, commit.get());
    }

    const uint64_t attempt_epoch = backend.GetSnapshotAttemptEpoch(reporter_key);
    {
        std::unique_lock<std::shared_mutex> transient_writer(lifecycle_fence->mutex);
        std::promise<void> call_started;
        auto cleanup = std::async(std::launch::async, [&] {
            call_started.set_value();
            EventReportBackend::LifecycleMutationLease lease;
            return backend.AcquireSnapshotCleanupLease(
                reporter_key, lifecycle_generation, candidate, attempt_epoch, lease);
        });
        call_started.get_future().wait();
        EXPECT_EQ(std::future_status::timeout, cleanup.wait_for(20ms));
        transient_writer.unlock();
        ASSERT_EQ(std::future_status::ready, cleanup.wait_for(1s));
        EXPECT_EQ(EC_OK, cleanup.get());
    }
}

TEST(EventReportBackendSnapshotTest, QueryVisibilityIsStrictOnlyAfterSuccessfulSnapshot) {
    EventReportBackend backend(nullptr);
    backend.SetSnapshotMinIntervalMsForTest(0);
    const ReporterSnapshotKey reporter_key{"instance-a", "10.0.0.1:8080"};
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter_key.instance_id, reporter_key.host_ip_port, {"mem"}));

    bool strict = true;
    std::string committed = "stale";
    ASSERT_TRUE(backend.GetQueryVisibilityState(reporter_key, strict, committed));
    EXPECT_FALSE(strict);
    EXPECT_TRUE(committed.empty());

    std::string first;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, backend.BeginSnapshot(reporter_key, first, retry_after_ms));
    ASSERT_TRUE(backend.GetQueryVisibilityState(reporter_key, strict, committed));
    EXPECT_FALSE(strict);
    EXPECT_TRUE(committed.empty());
    ASSERT_TRUE(backend.CommitSnapshotVersion(reporter_key, first));
    ASSERT_TRUE(backend.GetQueryVisibilityState(reporter_key, strict, committed));
    EXPECT_TRUE(strict);
    EXPECT_EQ(first, committed);

    std::string failed;
    ASSERT_EQ(EC_OK, backend.BeginSnapshot(reporter_key, failed, retry_after_ms));
    ASSERT_TRUE(backend.GetQueryVisibilityState(reporter_key, strict, committed));
    EXPECT_TRUE(strict);
    EXPECT_EQ(first, committed);
    backend.AbortSnapshotVersion(reporter_key, failed);
    ASSERT_TRUE(backend.GetQueryVisibilityState(reporter_key, strict, committed));
    EXPECT_FALSE(strict);
    EXPECT_EQ(first, committed);

    std::string recovered;
    ASSERT_EQ(EC_OK, backend.BeginSnapshot(reporter_key, recovered, retry_after_ms));
    ASSERT_TRUE(backend.CommitSnapshotVersion(reporter_key, recovered));
    ASSERT_TRUE(backend.GetQueryVisibilityState(reporter_key, strict, committed));
    EXPECT_TRUE(strict);
    EXPECT_EQ(recovered, committed);
}

TEST(EventReportBackendSnapshotTest, QueryVisibilitySnapshotIsInstanceScopedAndExcludesUnavailableReporters) {
    EventReportBackend backend(nullptr);
    backend.SetSnapshotMinIntervalMsForTest(0);
    const ReporterSnapshotKey soft_reporter{"instance-a", "10.0.0.1:8080"};
    const ReporterSnapshotKey strict_reporter{"instance-a", "10.0.0.2:8080"};
    const ReporterSnapshotKey other_instance{"instance-b", "10.0.0.3:8080"};
    ASSERT_EQ(EC_OK, backend.RegisterNode(soft_reporter.instance_id, soft_reporter.host_ip_port, {"mem"}));
    ASSERT_EQ(EC_OK, backend.RegisterNode(strict_reporter.instance_id, strict_reporter.host_ip_port, {"mem"}));
    ASSERT_EQ(EC_OK, backend.RegisterNode(other_instance.instance_id, other_instance.host_ip_port, {"mem"}));

    std::string soft_version;
    ASSERT_EQ(EC_OK, backend.BeginDeltaMutation(soft_reporter, soft_version));
    backend.EndDeltaMutation(soft_reporter);
    std::string strict_version;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, backend.BeginSnapshot(strict_reporter, strict_version, retry_after_ms));
    ASSERT_TRUE(backend.CommitSnapshotVersion(strict_reporter, strict_version));

    EventReportBackend::QueryVisibilitySnapshot snapshot;
    backend.GetQueryVisibilitySnapshot("instance-a", snapshot);
    ASSERT_EQ(2u, snapshot.size());
    EXPECT_FALSE(snapshot.at(soft_reporter.host_ip_port).strict);
    EXPECT_EQ(soft_version, snapshot.at(soft_reporter.host_ip_port).committed_version);
    EXPECT_TRUE(snapshot.at(strict_reporter.host_ip_port).strict);
    EXPECT_EQ(strict_version, snapshot.at(strict_reporter.host_ip_port).committed_version);
    EXPECT_EQ(0u, snapshot.count(other_instance.host_ip_port));

    std::string next_version;
    ASSERT_EQ(EC_OK, backend.BeginSnapshot(strict_reporter, next_version, retry_after_ms));
    ASSERT_TRUE(backend.CommitSnapshotVersion(strict_reporter, next_version));
    EXPECT_EQ(strict_version, snapshot.at(strict_reporter.host_ip_port).committed_version);

    backend.SetNodeUnavailable(soft_reporter.instance_id, soft_reporter.host_ip_port);
    backend.GetQueryVisibilitySnapshot("instance-a", snapshot);
    ASSERT_EQ(1u, snapshot.size());
    EXPECT_EQ(0u, snapshot.count(soft_reporter.host_ip_port));
    EXPECT_EQ(1u, snapshot.count(strict_reporter.host_ip_port));
    EXPECT_EQ(next_version, snapshot.at(strict_reporter.host_ip_port).committed_version);

    ASSERT_EQ(EC_OK, backend.UnregisterNode(strict_reporter.instance_id, strict_reporter.host_ip_port));
    backend.GetQueryVisibilitySnapshot("instance-a", snapshot);
    EXPECT_TRUE(snapshot.empty());
}

TEST(EventReportBackendSnapshotTest, SnapshotTokensAreUniqueWhileActive) {
    EventReportBackend backend(nullptr);
    backend.SetSnapshotMinIntervalMsForTest(0);
    std::set<std::string> observed;
    std::vector<std::pair<ReporterSnapshotKey, std::string>> active_snapshots;

    for (size_t attempt = 0; attempt < 128; ++attempt) {
        const ReporterSnapshotKey reporter_key{"instance-a", "10.0.0." + std::to_string(attempt + 1) + ":8080"};
        std::string candidate;
        uint64_t retry_after_ms = 0;
        ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, reporter_key, candidate, retry_after_ms));
        ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(candidate));
        EXPECT_EQ(SnapshotUriUtils::kSnapshotVersionHexLength, candidate.size());
        EXPECT_EQ(std::string::npos, candidate.find_first_not_of("0123456789abcdef"));
        EXPECT_TRUE(observed.insert(candidate).second);
        active_snapshots.emplace_back(reporter_key, std::move(candidate));
    }
    EXPECT_EQ(128u, observed.size());
    for (const auto &[reporter_key, candidate] : active_snapshots) {
        backend.AbortSnapshotVersion(reporter_key, candidate);
    }
}

TEST(EventReportBackendSnapshotTest, ConcurrentReportersReserveAndReleaseSnapshotTokens) {
    EventReportBackend backend(nullptr);
    backend.SetSnapshotMinIntervalMsForTest(0);
    constexpr size_t kReporters = 8;
    constexpr size_t kAttempts = 16;
    std::vector<ReporterSnapshotKey> reporters;
    for (size_t i = 0; i < kReporters; ++i) {
        reporters.push_back({"instance-a", "host-" + std::to_string(i)});
        ASSERT_EQ(EC_OK, backend.RegisterNode(reporters.back().instance_id, reporters.back().host_ip_port, {"mem"}));
    }
    std::vector<std::vector<std::string>> tokens(kReporters);
    std::vector<std::thread> threads;
    for (size_t i = 0; i < kReporters; ++i) {
        threads.emplace_back([&, i] {
            for (size_t attempt = 0; attempt < kAttempts; ++attempt) {
                std::string token;
                uint64_t retry_after_ms = 0;
                ASSERT_EQ(EC_OK, backend.BeginSnapshot(reporters[i], token, retry_after_ms));
                tokens[i].push_back(token);
                if (attempt % 2 == 0) {
                    ASSERT_TRUE(backend.CommitSnapshotVersion(reporters[i], token));
                } else {
                    backend.AbortSnapshotVersion(reporters[i], token);
                }
            }
        });
    }
    for (auto &thread : threads) {
        thread.join();
    }
    std::set<std::string> observed;
    for (const auto &reporter_tokens : tokens) {
        observed.insert(reporter_tokens.begin(), reporter_tokens.end());
    }
    EXPECT_EQ(kReporters * kAttempts, observed.size());
    ASSERT_EQ(kReporters, backend.snapshot_token_owners_.size());
    for (const auto &reporter : reporters) {
        EXPECT_EQ(reporter, backend.snapshot_token_owners_.at(backend.GetSnapshotVersion(reporter)));
    }
}

TEST(EventReportBackendSnapshotTest, SnapshotAndDeltaWaitForEachOther) {
    EventReportBackend backend(nullptr);
    backend.SetSnapshotMinIntervalMsForTest(0);
    const ReporterSnapshotKey reporter_key{"instance-a", "10.0.0.1:8080"};

    std::string first;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, reporter_key, first, retry_after_ms));

    std::string concurrent_snapshot;
    EXPECT_EQ(EC_SNAPSHOT_IN_PROGRESS,
              BeginSnapshotForRegisteredReporter(backend, reporter_key, concurrent_snapshot, retry_after_ms));

    std::promise<void> delta_started;
    std::promise<std::pair<ErrorCode, std::string>> delta_result;
    auto delta_result_future = delta_result.get_future();
    std::thread delta_thread([&] {
        delta_started.set_value();
        std::string committed;
        const ErrorCode ec = backend.BeginDeltaMutation(reporter_key, committed);
        delta_result.set_value({ec, committed});
    });
    delta_started.get_future().wait();
    EXPECT_EQ(std::future_status::timeout, delta_result_future.wait_for(20ms));
    EXPECT_TRUE(backend.CommitSnapshotVersion(reporter_key, first));
    const auto delta_status = delta_result_future.wait_for(1s);
    EXPECT_EQ(std::future_status::ready, delta_status);
    if (delta_status != std::future_status::ready) {
        backend.Close();
    }
    const auto [delta_ec, delta_version] = delta_result_future.get();
    EXPECT_EQ(EC_OK, delta_ec);
    EXPECT_EQ(first, delta_version);
    delta_thread.join();

    // Release the delta lease acquired by delta_thread only after a new
    // snapshot has closed the gate and started waiting for it.
    std::promise<void> snapshot_started;
    std::promise<std::tuple<ErrorCode, std::string, uint64_t>> snapshot_result;
    auto snapshot_result_future = snapshot_result.get_future();
    std::thread snapshot_thread([&] {
        snapshot_started.set_value();
        std::string candidate;
        uint64_t retry_ms = 0;
        const ErrorCode ec = BeginSnapshotForRegisteredReporter(backend, reporter_key, candidate, retry_ms);
        snapshot_result.set_value({ec, candidate, retry_ms});
    });
    snapshot_started.get_future().wait();
    EXPECT_EQ(std::future_status::timeout, snapshot_result_future.wait_for(20ms));
    backend.EndDeltaMutation(reporter_key);
    const auto snapshot_status = snapshot_result_future.wait_for(1s);
    EXPECT_EQ(std::future_status::ready, snapshot_status);
    if (snapshot_status != std::future_status::ready) {
        backend.Close();
    }
    const auto [snapshot_ec, candidate, retry_ms] = snapshot_result_future.get();
    EXPECT_EQ(EC_OK, snapshot_ec);
    EXPECT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(candidate));
    EXPECT_EQ(0u, retry_ms);
    snapshot_thread.join();
    backend.AbortSnapshotVersion(reporter_key, candidate);
}

TEST(EventReportBackendSnapshotTest, DeltaWaitTimeoutReturnsSnapshotInProgressWithoutAbortingSnapshot) {
    EventReportBackend backend(nullptr);
    backend.SetSnapshotMinIntervalMsForTest(0);
    backend.SetSnapshotDeltaDrainTimeoutMsForTest(20);
    const ReporterSnapshotKey reporter_key{"instance-a", "10.0.0.1:8080"};

    std::string candidate;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, reporter_key, candidate, retry_after_ms));

    std::string committed = "stale";
    uint64_t lifecycle_generation = std::numeric_limits<uint64_t>::max();
    EXPECT_EQ(EC_SNAPSHOT_IN_PROGRESS, backend.BeginDeltaMutation(reporter_key, committed, &lifecycle_generation));
    EXPECT_TRUE(committed.empty());
    EXPECT_EQ(0u, lifecycle_generation);

    std::string observed_committed;
    std::string observed_in_flight;
    backend.GetSnapshotVersionTokens(reporter_key, observed_committed, observed_in_flight);
    EXPECT_TRUE(observed_committed.empty());
    EXPECT_EQ(candidate, observed_in_flight);

    ASSERT_TRUE(backend.CommitSnapshotVersion(reporter_key, candidate));
    ASSERT_EQ(EC_OK, backend.BeginDeltaMutation(reporter_key, committed));
    EXPECT_EQ(candidate, committed);
    backend.EndDeltaMutation(reporter_key);
}

TEST(EventReportBackendSnapshotTest, AbortUnblocksWaitingDeltaWithoutPublishingCandidate) {
    EventReportBackend backend(nullptr);
    backend.SetSnapshotMinIntervalMsForTest(0);
    const ReporterSnapshotKey reporter_key{"instance-a", "10.0.0.1:8080"};

    std::string first;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, reporter_key, first, retry_after_ms));
    ASSERT_TRUE(backend.CommitSnapshotVersion(reporter_key, first));

    std::string candidate;
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, reporter_key, candidate, retry_after_ms));
    std::string observed_committed;
    std::string observed_in_flight;
    backend.GetSnapshotVersionTokens(reporter_key, observed_committed, observed_in_flight);
    EXPECT_EQ(first, observed_committed);
    EXPECT_EQ(candidate, observed_in_flight);
    std::promise<std::pair<ErrorCode, std::string>> delta_result;
    auto delta_result_future = delta_result.get_future();
    std::thread delta_thread([&] {
        std::string committed;
        const ErrorCode ec = backend.BeginDeltaMutation(reporter_key, committed);
        delta_result.set_value({ec, committed});
    });
    EXPECT_EQ(std::future_status::timeout, delta_result_future.wait_for(20ms));
    backend.AbortSnapshotVersion(reporter_key, candidate);
    backend.GetSnapshotVersionTokens(reporter_key, observed_committed, observed_in_flight);
    EXPECT_EQ(first, observed_committed);
    EXPECT_TRUE(observed_in_flight.empty());
    const auto delta_status = delta_result_future.wait_for(1s);
    EXPECT_EQ(std::future_status::ready, delta_status);
    if (delta_status != std::future_status::ready) {
        backend.Close();
    }
    const auto [delta_ec, committed] = delta_result_future.get();
    EXPECT_EQ(EC_OK, delta_ec);
    EXPECT_EQ(first, committed);
    delta_thread.join();
    backend.EndDeltaMutation(reporter_key);
}

TEST(EventReportBackendSnapshotTest, CommitUnblocksAllWaitingDeltasWithNewToken) {
    EventReportBackend backend(nullptr);
    backend.SetSnapshotMinIntervalMsForTest(0);
    const ReporterSnapshotKey reporter_key{"instance-a", "10.0.0.1:8080"};

    std::string candidate;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, reporter_key, candidate, retry_after_ms));

    constexpr size_t kWaiterCount = 4;
    std::vector<std::future<std::pair<ErrorCode, std::string>>> futures;
    futures.reserve(kWaiterCount);
    for (size_t i = 0; i < kWaiterCount; ++i) {
        futures.push_back(std::async(std::launch::async, [&backend, &reporter_key] {
            std::string committed;
            const ErrorCode ec = backend.BeginDeltaMutation(reporter_key, committed);
            if (ec == EC_OK) {
                backend.EndDeltaMutation(reporter_key);
            }
            return std::make_pair(ec, committed);
        }));
    }
    for (auto &future : futures) {
        EXPECT_EQ(std::future_status::timeout, future.wait_for(20ms));
    }

    ASSERT_TRUE(backend.CommitSnapshotVersion(reporter_key, candidate));
    for (auto &future : futures) {
        ASSERT_EQ(std::future_status::ready, future.wait_for(1s));
        const auto [ec, committed] = future.get();
        EXPECT_EQ(EC_OK, ec);
        EXPECT_EQ(candidate, committed);
    }
}

TEST(EventReportBackendSnapshotTest, SnapshotWaitsUntilEveryAdmittedDeltaDrains) {
    EventReportBackend backend(nullptr);
    backend.SetSnapshotMinIntervalMsForTest(0);
    const ReporterSnapshotKey reporter_key{"instance-a", "10.0.0.1:8080"};

    std::string first;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, reporter_key, first, retry_after_ms));
    ASSERT_TRUE(backend.CommitSnapshotVersion(reporter_key, first));

    constexpr size_t kActiveDeltaCount = 3;
    for (size_t i = 0; i < kActiveDeltaCount; ++i) {
        std::string committed;
        ASSERT_EQ(EC_OK, backend.BeginDeltaMutation(reporter_key, committed));
        ASSERT_EQ(first, committed);
    }

    auto snapshot = std::async(std::launch::async, [&] {
        std::string candidate;
        uint64_t retry_ms = 0;
        const ErrorCode ec = BeginSnapshotForRegisteredReporter(backend, reporter_key, candidate, retry_ms);
        return std::make_tuple(ec, candidate, retry_ms);
    });
    EXPECT_EQ(std::future_status::timeout, snapshot.wait_for(20ms));

    backend.EndDeltaMutation(reporter_key);
    EXPECT_EQ(std::future_status::timeout, snapshot.wait_for(20ms));
    backend.EndDeltaMutation(reporter_key);
    EXPECT_EQ(std::future_status::timeout, snapshot.wait_for(20ms));
    backend.EndDeltaMutation(reporter_key);

    ASSERT_EQ(std::future_status::ready, snapshot.wait_for(1s));
    const auto [ec, candidate, retry_ms] = snapshot.get();
    EXPECT_EQ(EC_OK, ec);
    EXPECT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(candidate));
    EXPECT_EQ(0u, retry_ms);
    EXPECT_TRUE(backend.CommitSnapshotVersion(reporter_key, candidate));
}

TEST(EventReportBackendSnapshotTest, SnapshotDrainTimeoutAbortsCandidateAndReopensWriteGate) {
    EventReportBackend backend(nullptr);
    backend.SetSnapshotMinIntervalMsForTest(0);
    backend.SetSnapshotDeltaDrainTimeoutMsForTest(20);
    const ReporterSnapshotKey reporter_key{"instance-a", "10.0.0.1:8080"};

    std::string committed;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, reporter_key, committed, retry_after_ms));
    ASSERT_TRUE(backend.CommitSnapshotVersion(reporter_key, committed));

    std::string delta_version;
    ASSERT_EQ(EC_OK, backend.BeginDeltaMutation(reporter_key, delta_version));
    ASSERT_EQ(committed, delta_version);

    auto timed_out_snapshot = std::async(std::launch::async, [&] {
        std::string candidate = "stale";
        uint64_t retry_ms = 99;
        const ErrorCode ec = backend.BeginSnapshot(reporter_key, candidate, retry_ms);
        return std::make_tuple(ec, candidate, retry_ms);
    });
    const auto timeout_status = timed_out_snapshot.wait_for(1s);
    if (timeout_status != std::future_status::ready) {
        backend.Close();
    }
    ASSERT_EQ(std::future_status::ready, timeout_status);
    const auto [snapshot_ec, candidate, retry_ms] = timed_out_snapshot.get();
    EXPECT_EQ(EC_SNAPSHOT_IN_PROGRESS, snapshot_ec);
    EXPECT_TRUE(candidate.empty());
    EXPECT_EQ(0u, retry_ms);

    std::string observed_committed;
    std::string observed_in_flight;
    backend.GetSnapshotVersionTokens(reporter_key, observed_committed, observed_in_flight);
    EXPECT_EQ(committed, observed_committed);
    EXPECT_TRUE(observed_in_flight.empty());

    // The timed-out snapshot must not leave the reporter write gate closed.
    std::string later_delta_version;
    ASSERT_EQ(EC_OK, backend.BeginDeltaMutation(reporter_key, later_delta_version));
    EXPECT_EQ(committed, later_delta_version);
    backend.EndDeltaMutation(reporter_key);
    backend.EndDeltaMutation(reporter_key);

    std::string retry_candidate;
    ASSERT_EQ(EC_OK, backend.BeginSnapshot(reporter_key, retry_candidate, retry_after_ms));
    EXPECT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(retry_candidate));
    backend.AbortSnapshotVersion(reporter_key, retry_candidate);
}

TEST(EventReportBackendSnapshotTest, ConcurrentSnapshotsHaveExactlyOneWinner) {
    EventReportBackend backend(nullptr);
    backend.SetSnapshotMinIntervalMsForTest(0);
    const ReporterSnapshotKey reporter_key{"instance-a", "10.0.0.1:8080"};
    constexpr size_t kContenderCount = 12;

    std::promise<void> start;
    auto start_signal = start.get_future().share();
    std::vector<std::future<std::pair<ErrorCode, std::string>>> contenders;
    contenders.reserve(kContenderCount);
    for (size_t i = 0; i < kContenderCount; ++i) {
        contenders.push_back(std::async(std::launch::async, [&] {
            start_signal.wait();
            std::string candidate;
            uint64_t retry_after_ms = 0;
            const ErrorCode ec = BeginSnapshotForRegisteredReporter(backend, reporter_key, candidate, retry_after_ms);
            return std::make_pair(ec, candidate);
        }));
    }
    start.set_value();

    size_t winner_count = 0;
    size_t busy_count = 0;
    std::string winning_token;
    for (auto &contender : contenders) {
        ASSERT_EQ(std::future_status::ready, contender.wait_for(1s));
        const auto [ec, candidate] = contender.get();
        if (ec == EC_OK) {
            ++winner_count;
            winning_token = candidate;
        } else {
            EXPECT_EQ(EC_SNAPSHOT_IN_PROGRESS, ec);
            EXPECT_TRUE(candidate.empty());
            ++busy_count;
        }
    }
    EXPECT_EQ(1u, winner_count);
    EXPECT_EQ(kContenderCount - 1, busy_count);
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(winning_token));
    EXPECT_TRUE(backend.CommitSnapshotVersion(reporter_key, winning_token));
}

TEST(EventReportBackendSnapshotTest, UnregisterCancelsSnapshotWaitingForActiveDelta) {
    EventReportBackend backend(nullptr);
    backend.SetSnapshotMinIntervalMsForTest(0);
    const std::string instance_id = "instance-a";
    const std::string host = "10.0.0.1:8080";
    const ReporterSnapshotKey reporter_key{instance_id, host};
    ASSERT_EQ(EC_OK, backend.RegisterNode(instance_id, host, {"hbm"}));

    std::string first;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, reporter_key, first, retry_after_ms));
    ASSERT_TRUE(backend.CommitSnapshotVersion(reporter_key, first));
    std::string committed;
    ASSERT_EQ(EC_OK, backend.BeginDeltaMutation(reporter_key, committed));

    auto snapshot = std::async(std::launch::async, [&] {
        std::string candidate = "stale";
        uint64_t retry_ms = 99;
        const ErrorCode ec = BeginSnapshotForRegisteredReporter(backend, reporter_key, candidate, retry_ms);
        return std::make_tuple(ec, candidate, retry_ms);
    });
    // A wait timeout alone does not prove the async snapshot has started.
    std::string observed_committed;
    std::string observed_in_flight;
    const auto in_flight_deadline = std::chrono::steady_clock::now() + 1s;
    do {
        backend.GetSnapshotVersionTokens(reporter_key, observed_committed, observed_in_flight);
        if (!observed_in_flight.empty()) {
            break;
        }
        std::this_thread::yield();
    } while (std::chrono::steady_clock::now() < in_flight_deadline);
    EXPECT_FALSE(observed_in_flight.empty());
    EXPECT_EQ(std::future_status::timeout, snapshot.wait_for(20ms));
    ASSERT_EQ(EC_OK, backend.UnregisterNode(instance_id, host));

    ASSERT_EQ(std::future_status::ready, snapshot.wait_for(1s));
    const auto [ec, candidate, retry_ms] = snapshot.get();
    EXPECT_EQ(EC_SNAPSHOT_REQUIRED, ec);
    EXPECT_TRUE(candidate.empty());
    EXPECT_EQ(0u, retry_ms);
    backend.EndDeltaMutation(reporter_key);
}

TEST_F(EventReportBackendTest, AutomaticLivenessCleanupCancelsSnapshotWaitingForActiveDelta) {
    EventReportBackend backend(metrics_registry_);
    ASSERT_EQ(EC_OK, backend.Open(MakeConfig(/*hb*/ 20, /*grace*/ 20, /*tick*/ 5), "liveness_snapshot_wait"));
    backend.SetSnapshotMinIntervalMsForTest(0);
    const ReporterSnapshotKey reporter_key{"instance-a", "10.0.0.60:8080"};
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter_key.instance_id, reporter_key.host_ip_port, {"mem"}));

    std::string committed;
    ASSERT_EQ(EC_OK, backend.BeginDeltaMutation(reporter_key, committed));
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(committed));

    auto snapshot = std::async(std::launch::async, [&] {
        std::string candidate = "stale";
        uint64_t retry_after_ms = 99;
        const ErrorCode ec = backend.BeginSnapshot(reporter_key, candidate, retry_after_ms);
        return std::make_tuple(ec, candidate, retry_after_ms);
    });
    EXPECT_EQ(std::future_status::timeout, snapshot.wait_for(5ms));
    ASSERT_EQ(std::future_status::ready, snapshot.wait_for(2s));
    const auto [ec, candidate, retry_after_ms] = snapshot.get();
    EXPECT_EQ(EC_SNAPSHOT_REQUIRED, ec);
    EXPECT_TRUE(candidate.empty());
    EXPECT_EQ(0u, retry_after_ms);
    EXPECT_FALSE(backend.IsNodeRegistered(reporter_key.instance_id, reporter_key.host_ip_port));
    EXPECT_TRUE(backend.GetSnapshotVersion(reporter_key).empty());

    ASSERT_EQ(EC_OK, backend.Close());
}

TEST(EventReportBackendSnapshotTest, UnregisterUnblocksWaitingDeltaAndRequiresNewSnapshot) {
    EventReportBackend backend(nullptr);
    backend.SetSnapshotMinIntervalMsForTest(0);
    const std::string instance_id = "instance-a";
    const std::string host = "10.0.0.1:8080";
    const ReporterSnapshotKey reporter_key{instance_id, host};
    ASSERT_EQ(EC_OK, backend.RegisterNode(instance_id, host, {"hbm"}));

    std::string first;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, reporter_key, first, retry_after_ms));
    ASSERT_TRUE(backend.CommitSnapshotVersion(reporter_key, first));
    std::string second;
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, reporter_key, second, retry_after_ms));

    auto delta = std::async(std::launch::async, [&] {
        std::string committed = "stale";
        const ErrorCode ec = backend.BeginDeltaMutation(reporter_key, committed);
        return std::make_pair(ec, committed);
    });
    EXPECT_EQ(std::future_status::timeout, delta.wait_for(20ms));
    ASSERT_EQ(EC_OK, backend.UnregisterNode(instance_id, host));
    ASSERT_EQ(std::future_status::ready, delta.wait_for(1s));
    const auto [ec, committed] = delta.get();
    EXPECT_EQ(EC_SNAPSHOT_REQUIRED, ec);
    EXPECT_TRUE(committed.empty());
}

TEST(EventReportBackendSnapshotTest, OtherReporterIsNotBlockedBySnapshot) {
    EventReportBackend backend(nullptr);
    backend.SetSnapshotMinIntervalMsForTest(0);
    const ReporterSnapshotKey reporter_a{"instance-a", "10.0.0.1:8080"};
    const ReporterSnapshotKey reporter_b{"instance-a", "10.0.0.2:8080"};
    uint64_t retry_after_ms = 0;

    std::string token_b;
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, reporter_b, token_b, retry_after_ms));
    ASSERT_TRUE(backend.CommitSnapshotVersion(reporter_b, token_b));

    std::string token_a;
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, reporter_a, token_a, retry_after_ms));
    std::string committed_b;
    EXPECT_EQ(EC_OK, backend.BeginDeltaMutation(reporter_b, committed_b));
    EXPECT_EQ(token_b, committed_b);
    backend.EndDeltaMutation(reporter_b);
    backend.AbortSnapshotVersion(reporter_a, token_a);
}

TEST(EventReportBackendSnapshotTest, AbortNeverPublishesAndWrongTokenCannotCommit) {
    EventReportBackend backend(nullptr);
    backend.SetSnapshotMinIntervalMsForTest(0);
    const ReporterSnapshotKey scope{"instance-a", "10.0.0.1:8080"};

    std::string candidate;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, scope, candidate, retry_after_ms));
    EXPECT_FALSE(backend.CommitSnapshotVersion(scope, std::string(8, 'f')));
    EXPECT_TRUE(backend.GetSnapshotVersion(scope).empty());

    backend.AbortSnapshotVersion(scope, std::string(8, 'e'));
    std::string still_blocked;
    EXPECT_EQ(EC_SNAPSHOT_IN_PROGRESS,
              BeginSnapshotForRegisteredReporter(backend, scope, still_blocked, retry_after_ms));

    backend.AbortSnapshotVersion(scope, candidate);
    EXPECT_TRUE(backend.GetSnapshotVersion(scope).empty());
    EXPECT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, scope, still_blocked, retry_after_ms));
    backend.AbortSnapshotVersion(scope, still_blocked);
}

TEST(EventReportBackendSnapshotTest, SnapshotRateLimitReturnsRetryDelay) {
    EventReportBackend backend(nullptr);
    backend.SetSnapshotMinIntervalMsForTest(30'000);
    const ReporterSnapshotKey scope{"instance-a", "10.0.0.1:8080"};

    std::string first;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, scope, first, retry_after_ms));
    ASSERT_TRUE(backend.CommitSnapshotVersion(scope, first));

    std::string second;
    EXPECT_EQ(EC_SNAPSHOT_RATE_LIMITED, BeginSnapshotForRegisteredReporter(backend, scope, second, retry_after_ms));
    EXPECT_GT(retry_after_ms, 0u);
    EXPECT_LE(retry_after_ms, 30'000u);
    EXPECT_TRUE(second.empty());

    const uint64_t first_retry_after_ms = retry_after_ms;
    std::this_thread::sleep_for(2ms);
    second = "stale";
    retry_after_ms = 0;
    EXPECT_EQ(EC_SNAPSHOT_RATE_LIMITED, BeginSnapshotForRegisteredReporter(backend, scope, second, retry_after_ms));
    EXPECT_TRUE(second.empty());
    EXPECT_GT(retry_after_ms, 0u);
    EXPECT_LE(retry_after_ms, first_retry_after_ms);

    backend.SetSnapshotMinIntervalMsForTest(0);
    EXPECT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, scope, second, retry_after_ms));
    backend.AbortSnapshotVersion(scope, second);
}

TEST_F(EventReportBackendTest, ConfiguredSnapshotRateLimitIsAppliedOnOpen) {
    EventReportBackend backend(metrics_registry_);
    ASSERT_EQ(EC_OK,
              backend.Open(MakeConfig(200, 400, 50, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, 120'000),
                           "configured_snapshot_rate_limit"));

    const ReporterSnapshotKey reporter_key{"instance-a", "10.0.0.1:8080"};
    std::string first;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, reporter_key, first, retry_after_ms));
    ASSERT_TRUE(backend.CommitSnapshotVersion(reporter_key, first));

    std::string second = "stale";
    ASSERT_EQ(EC_SNAPSHOT_RATE_LIMITED,
              BeginSnapshotForRegisteredReporter(backend, reporter_key, second, retry_after_ms));
    EXPECT_TRUE(second.empty());
    EXPECT_GT(retry_after_ms, 100'000u);
    EXPECT_LE(retry_after_ms, 120'000u);
    ASSERT_EQ(EC_OK, backend.Close());
}

TEST(EventReportBackendSnapshotTest, ScopesAreIsolatedByInstanceAndReporterHost) {
    EventReportBackend backend(nullptr);
    backend.SetSnapshotMinIntervalMsForTest(0);
    const ReporterSnapshotKey scope_a{"instance-a", "10.0.0.1:8080"};
    const ReporterSnapshotKey scope_b{"instance-a", "10.0.0.2:8080"};
    const ReporterSnapshotKey scope_c{"instance-b", "10.0.0.1:8080"};

    std::string token_a;
    std::string token_b;
    std::string token_c;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, scope_a, token_a, retry_after_ms));
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, scope_b, token_b, retry_after_ms));
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, scope_c, token_c, retry_after_ms));
    EXPECT_NE(token_a, token_b);
    EXPECT_NE(token_a, token_c);
    EXPECT_NE(token_b, token_c);

    EXPECT_TRUE(backend.CommitSnapshotVersion(scope_a, token_a));
    EXPECT_TRUE(backend.CommitSnapshotVersion(scope_b, token_b));
    EXPECT_TRUE(backend.CommitSnapshotVersion(scope_c, token_c));
    EXPECT_EQ(token_a, backend.GetSnapshotVersion(scope_a));
    EXPECT_EQ(token_b, backend.GetSnapshotVersion(scope_b));
    EXPECT_EQ(token_c, backend.GetSnapshotVersion(scope_c));
}

TEST(EventReportBackendSnapshotTest, UnregisterForcesFullSnapshotAgain) {
    EventReportBackend backend(nullptr);
    backend.SetSnapshotMinIntervalMsForTest(0);
    const std::string instance_id = "instance-a";
    const std::string host = "10.0.0.1:8080";
    const ReporterSnapshotKey scope{instance_id, host};

    std::string rejected_token;
    uint64_t retry_after_ms = 0;
    EXPECT_EQ(EC_SNAPSHOT_REQUIRED, backend.BeginSnapshot(scope, rejected_token, retry_after_ms));
    EXPECT_TRUE(rejected_token.empty());

    ASSERT_EQ(EC_OK, backend.RegisterNode(instance_id, host, {"hbm", "dram"}));
    std::string token;
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, scope, token, retry_after_ms));
    ASSERT_TRUE(backend.CommitSnapshotVersion(scope, token));
    ASSERT_EQ(token, backend.GetSnapshotVersion(scope));

    ASSERT_EQ(EC_OK, backend.UnregisterNode(instance_id, host));
    EXPECT_TRUE(backend.GetSnapshotVersion(scope).empty());
    EXPECT_EQ(EC_SNAPSHOT_REQUIRED, backend.BeginSnapshot(scope, rejected_token, retry_after_ms));
    EXPECT_TRUE(rejected_token.empty());
    std::string committed;
    EXPECT_EQ(EC_SNAPSHOT_REQUIRED, backend.BeginDeltaMutation(scope, committed));
}

TEST(EventReportBackendSnapshotTest, FailedDeltaClearsOutputAndDoesNotCreateACommit) {
    EventReportBackend backend(nullptr);
    std::string committed = "stale-token";

    EXPECT_EQ(EC_BADARGS, backend.BeginDeltaMutation({"", "10.0.0.1:8080"}, committed));
    EXPECT_TRUE(committed.empty());

    committed = "stale-token";
    const ReporterSnapshotKey scope{"instance-a", "10.0.0.1:8080"};
    EXPECT_EQ(EC_SNAPSHOT_REQUIRED, backend.BeginDeltaMutation(scope, committed));
    EXPECT_TRUE(committed.empty());
    EXPECT_TRUE(backend.GetSnapshotVersion(scope).empty());
}

TEST(EventReportBackendSnapshotTest, UnregisterThenReregisterLetsFirstDeltaCreateNewVersion) {
    EventReportBackend backend(nullptr);
    backend.SetSnapshotMinIntervalMsForTest(0);
    const std::string instance_id = "instance-a";
    const std::string host = "10.0.0.1:8080";
    const ReporterSnapshotKey scope{instance_id, host};

    ASSERT_EQ(EC_OK, backend.RegisterNode(instance_id, host, {"hbm", "dram"}));
    std::string first_token;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, scope, first_token, retry_after_ms));
    ASSERT_TRUE(backend.CommitSnapshotVersion(scope, first_token));

    ASSERT_EQ(EC_OK, backend.UnregisterNode(instance_id, host));
    ASSERT_EQ(EC_OK, backend.RegisterNode(instance_id, host, {"hbm", "dram"}));
    EXPECT_TRUE(backend.GetSnapshotVersion(scope).empty());
    std::string committed = "stale-token";
    ASSERT_EQ(EC_OK, backend.BeginDeltaMutation(scope, committed));
    EXPECT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(committed));
    EXPECT_NE(first_token, committed);
    backend.EndDeltaMutation(scope);

    std::string second_token;
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, scope, second_token, retry_after_ms));
    EXPECT_NE(first_token, second_token);
    EXPECT_TRUE(backend.CommitSnapshotVersion(scope, second_token));
}

TEST(EventReportBackendSnapshotTest, StaleDeltaEndCannotDrainReregisteredLifecycle) {
    EventReportBackend backend(nullptr);
    const ReporterSnapshotKey reporter_key{"delta-incarnation", "10.0.0.73:8080"};
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter_key.instance_id, reporter_key.host_ip_port, {"mem"}));
    const auto lifecycle_fence = backend.FindLifecycleFence(reporter_key);
    ASSERT_NE(nullptr, lifecycle_fence);
    const auto active_delta_mutations = [&] {
        std::lock_guard<std::mutex> lock(lifecycle_fence->state_mutex);
        return lifecycle_fence->snapshot_state.active_delta_mutations;
    };

    std::string old_token;
    uint64_t old_generation = 0;
    ASSERT_EQ(EC_OK, backend.BeginDeltaMutation(reporter_key, old_token, &old_generation));
    ASSERT_EQ(1u, active_delta_mutations());

    ASSERT_EQ(EC_OK, backend.UnregisterNode(reporter_key.instance_id, reporter_key.host_ip_port));
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter_key.instance_id, reporter_key.host_ip_port, {"mem"}));
    std::string new_token;
    uint64_t new_generation = 0;
    ASSERT_EQ(EC_OK, backend.BeginDeltaMutation(reporter_key, new_token, &new_generation));
    ASSERT_NE(old_token, new_token);
    ASSERT_NE(old_generation, new_generation);
    ASSERT_EQ(1u, active_delta_mutations());

    backend.EndDeltaMutation(reporter_key, old_generation, old_token);
    EXPECT_EQ(1u, active_delta_mutations());

    backend.EndDeltaMutation(reporter_key, new_generation, new_token);
    EXPECT_EQ(0u, active_delta_mutations());
}

TEST(EventReportBackendSnapshotTest, StableLocationIdHasNoSnapshotGeneration) {
    EventReportBackend backend(nullptr);
    ASSERT_EQ(EC_OK, backend.Open(EventReportBackendTest::MakeConfig(), "snapshot_location_test"));
    const std::string location_id = backend.BuildLocationId("hbm", "10.0.0.1:8080");
    EXPECT_EQ("kvs#event_report_l1p5#hbm#10.0.0.1:8080", location_id);

    std::string medium;
    std::string host;
    EXPECT_TRUE(backend.ParseLocationId(location_id, medium, host));
    EXPECT_EQ("hbm", medium);
    EXPECT_EQ("10.0.0.1:8080", host);
    EXPECT_FALSE(backend.ParseLocationId("kvs#event_report#hbm#snapshot_v=7#10.0.0.1:8080", medium, host));
}

TEST(EventReportBackendSnapshotTest, RegisterAndHeartbeatPreserveCommittedToken) {
    EventReportBackend backend(nullptr);
    backend.SetSnapshotMinIntervalMsForTest(0);
    const std::string instance_id = "instance-a";
    const std::string host = "10.0.0.1:8080";
    const ReporterSnapshotKey reporter_key{instance_id, host};

    ASSERT_EQ(EC_OK, backend.RegisterNode(instance_id, host, {"hbm"}));
    std::string token;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, reporter_key, token, retry_after_ms));
    ASSERT_TRUE(backend.CommitSnapshotVersion(reporter_key, token));

    EXPECT_EQ(EC_OK, backend.RegisterNode(instance_id, host, {"memory"}));
    EXPECT_EQ(EC_OK, backend.OnHeartbeat(instance_id, host, {{"load", "1"}}));
    EXPECT_EQ(token, backend.GetSnapshotVersion(reporter_key));

    std::string committed;
    ASSERT_EQ(EC_OK, backend.BeginDeltaMutation(reporter_key, committed));
    EXPECT_EQ(token, committed);
    backend.EndDeltaMutation(reporter_key);
}

TEST(EventReportBackendSnapshotTest, InvalidInputsDoNotMutateOrReleaseSnapshotState) {
    EventReportBackend backend(nullptr);
    backend.SetSnapshotMinIntervalMsForTest(0);
    const ReporterSnapshotKey reporter_key{"instance-a", "10.0.0.1:8080"};

    std::string candidate = "stale";
    uint64_t retry_after_ms = 99;
    EXPECT_EQ(EC_BADARGS,
              BeginSnapshotForRegisteredReporter(backend, {"", reporter_key.host_ip_port}, candidate, retry_after_ms));
    EXPECT_TRUE(candidate.empty());
    EXPECT_EQ(0u, retry_after_ms);

    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, reporter_key, candidate, retry_after_ms));
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(candidate));
    EXPECT_EQ(SnapshotUriUtils::kSnapshotVersionHexLength, candidate.size());
    EXPECT_FALSE(backend.CommitSnapshotVersion(reporter_key, ""));
    EXPECT_FALSE(backend.CommitSnapshotVersion(reporter_key, std::string(7, 'a')));
    EXPECT_FALSE(backend.CommitSnapshotVersion(reporter_key, std::string(8, 'g')));

    backend.AbortSnapshotVersion(reporter_key, std::string(8, 'f'));
    std::string blocked = "stale";
    retry_after_ms = 99;
    EXPECT_EQ(EC_SNAPSHOT_IN_PROGRESS,
              BeginSnapshotForRegisteredReporter(backend, reporter_key, blocked, retry_after_ms));
    EXPECT_TRUE(blocked.empty());
    EXPECT_EQ(0u, retry_after_ms);

    backend.AbortSnapshotVersion(reporter_key, candidate);
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, reporter_key, candidate, retry_after_ms));
    backend.AbortSnapshotVersion(reporter_key, candidate);
}

TEST(EventReportBackendSnapshotTest, LocationIdParserRejectsMalformedAndLegacyIds) {
    EventReportBackend backend(nullptr);
    ASSERT_EQ(EC_OK, backend.Open(EventReportBackendTest::MakeConfig(), "snapshot_parser_test"));
    std::string medium;
    std::string host;

    const std::string valid = backend.BuildLocationId("hbm-cache", "host.example:8080");
    ASSERT_TRUE(backend.ParseLocationId(valid, medium, host));
    EXPECT_EQ("hbm-cache", medium);
    EXPECT_EQ("host.example:8080", host);

    for (const std::string &invalid : {
             std::string{},
             std::string{"kvs#event_report#"},
             std::string{"kvs#event_report##host:8080"},
             std::string{"kvs#event_report#hbm#"},
             std::string{"kvs#event_report#hbm#host:8080#extra"},
             std::string{"kvs#event_report#hbm#snapshot_v=7#host:8080"},
             std::string{"other#event_report#hbm#host:8080"},
         }) {
        EXPECT_FALSE(backend.ParseLocationId(invalid, medium, host)) << invalid;
    }
}

TEST(EventReportBackendSnapshotTest, UriCarriesOnlyOpaqueSnapshotToken) {
    const std::string token = "00112233";
    const std::string reporter_uri = "vineyard://127.0.0.1:9600/object?size=1024";
    std::string versioned_uri;
    ASSERT_TRUE(SnapshotUriUtils::AddSnapshotVersionToUri(reporter_uri, token, versioned_uri));
    EXPECT_NE(std::string::npos, versioned_uri.find("s_v=" + token));
    EXPECT_EQ(std::string::npos, versioned_uri.find("kvcm_"));

    SnapshotUriInfo info;
    ASSERT_TRUE(SnapshotUriUtils::ParseSnapshotUriInfo(versioned_uri, info));
    EXPECT_EQ(token, info.version);
    EXPECT_TRUE(SnapshotUriUtils::HasEventReportInternalUriMetadata(DataStorageUri(versioned_uri)));

    EXPECT_FALSE(SnapshotUriUtils::ParseSnapshotUriInfo(versioned_uri + "&s_v=" + token, info));
    EXPECT_FALSE(SnapshotUriUtils::AddSnapshotVersionToUri(versioned_uri, token, versioned_uri));
    EXPECT_FALSE(SnapshotUriUtils::IsValidSnapshotVersionToken(""));
    EXPECT_FALSE(SnapshotUriUtils::IsValidSnapshotVersionToken("7"));
    EXPECT_FALSE(SnapshotUriUtils::IsValidSnapshotVersionToken(std::string(8, 'g')));
}

TEST(EventReportBackendSnapshotTest, MightExistRequiresCurrentTokenAndAvailableReporter) {
    EventReportBackend backend(nullptr);
    backend.SetSnapshotMinIntervalMsForTest(0);
    const std::string instance_id = "instance-a";
    const std::string reporter_host = "10.0.0.1:8080";
    const ReporterSnapshotKey reporter_key{instance_id, reporter_host};
    ASSERT_EQ(EC_OK, backend.RegisterNode(instance_id, reporter_host, {"hbm"}));

    std::string token;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, reporter_key, token, retry_after_ms));

    // The URI endpoint may differ from the reporter identity. The opaque
    // token must resolve the owner; URI hostname must not be used for liveness.
    const std::string raw_uri = "event_report://physical-cache:9600/hbm";
    std::string versioned_uri;
    ASSERT_TRUE(SnapshotUriUtils::AddSnapshotVersionToUri(raw_uri, token, versioned_uri));
    ASSERT_TRUE(DataStorageUri(versioned_uri).Valid());

    EXPECT_EQ((std::vector<bool>{false, false}), backend.MightExist({raw_uri, versioned_uri}));

    ASSERT_TRUE(backend.CommitSnapshotVersion(reporter_key, token));
    EXPECT_EQ((std::vector<bool>{true}), backend.MightExist({versioned_uri}));
    const std::string current_last = raw_uri + "?s_v=bad&s_v=" + token;
    const std::string invalid_last = versioned_uri + "&s_v=bad";
    const std::string bare_last = versioned_uri + "&s_v";
    EXPECT_EQ((std::vector<bool>{true, false, false}), backend.MightExist({current_last, invalid_last, bare_last}));

    std::string unknown_uri;
    ASSERT_TRUE(SnapshotUriUtils::AddSnapshotVersionToUri(raw_uri, "ffffffff", unknown_uri));
    EXPECT_EQ((std::vector<bool>{false}), backend.MightExist({unknown_uri}));

    backend.SetNodeUnavailable(instance_id, reporter_host);
    EXPECT_EQ((std::vector<bool>{false}), backend.MightExist({versioned_uri}));

    ASSERT_EQ(EC_OK, backend.OnHeartbeat(instance_id, reporter_host, {}));
    EXPECT_EQ((std::vector<bool>{true}), backend.MightExist({versioned_uri}));

    std::string replacement_token;
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, reporter_key, replacement_token, retry_after_ms));
    ASSERT_TRUE(backend.CommitSnapshotVersion(reporter_key, replacement_token));
    std::string replacement_uri;
    ASSERT_TRUE(SnapshotUriUtils::AddSnapshotVersionToUri(raw_uri, replacement_token, replacement_uri));
    EXPECT_EQ((std::vector<bool>{false, true}), backend.MightExist({versioned_uri, replacement_uri}));

    ASSERT_EQ(EC_OK, backend.UnregisterNode(instance_id, reporter_host));
    EXPECT_EQ((std::vector<bool>{false}), backend.MightExist({replacement_uri}));
}

TEST(EventReportBackendSnapshotTest, VisibilityQueriesDoNotWaitForLifecycleMapLock) {
    EventReportBackend backend(nullptr);
    backend.SetSnapshotMinIntervalMsForTest(0);
    const ReporterSnapshotKey reporter{"instance-a", "10.0.0.1:8080"};
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter.instance_id, reporter.host_ip_port, {"mem"}));
    std::string committed, in_flight;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, backend.BeginSnapshot(reporter, committed, retry_after_ms));
    ASSERT_TRUE(backend.CommitSnapshotVersion(reporter, committed));
    ASSERT_EQ(EC_OK, backend.BeginSnapshot(reporter, in_flight, retry_after_ms));
    std::string committed_uri, in_flight_uri;
    const std::string raw_uri = "event_report://physical-cache:9600/mem";
    ASSERT_TRUE(SnapshotUriUtils::AddSnapshotVersionToUri(raw_uri, committed, committed_uri));
    ASSERT_TRUE(SnapshotUriUtils::AddSnapshotVersionToUri(raw_uri, in_flight, in_flight_uri));

    std::unique_lock<std::shared_mutex> map_lock(backend.lifecycle_fences_mutex_);
    auto queries = std::async(std::launch::async, [&] {
        bool strict = false;
        std::string version;
        EXPECT_TRUE(backend.GetQueryVisibilityState(reporter, strict, version));
        EXPECT_TRUE(strict);
        EXPECT_EQ(committed, version);
        EXPECT_EQ((std::vector<bool>{true, false}), backend.MightExist({committed_uri, in_flight_uri}));
        EventReportBackend::QueryVisibilitySnapshot snapshot;
        backend.GetQueryVisibilitySnapshot(reporter.instance_id, snapshot);
        ASSERT_EQ(1u, snapshot.size());
        EXPECT_EQ(committed, snapshot.at(reporter.host_ip_port).committed_version);
        backend.SetNodeUnavailable(reporter.instance_id, reporter.host_ip_port);
        EXPECT_FALSE(backend.GetQueryVisibilityState(reporter, strict, version));
        EXPECT_EQ((std::vector<bool>{false}), backend.MightExist({committed_uri}));
    });
    const auto status = queries.wait_for(1s);
    map_lock.unlock();
    EXPECT_EQ(std::future_status::ready, status);
    queries.get();
    backend.AbortSnapshotVersion(reporter, in_flight);
}

TEST_F(EventReportBackendTest, MightExistFollowsAutomaticLivenessAndFullReporterLifecycle) {
    EventReportBackend backend(metrics_registry_);
    ASSERT_EQ(EC_OK, backend.Open(MakeConfig(/*hb*/ 80, /*grace*/ 250, /*tick*/ 10), "trace"));
    backend.SetSnapshotMinIntervalMsForTest(0);
    backend.SetCleanupCallback([](const std::string &, const std::string &, uint64_t) {});

    const std::string instance_id = "instance-lifecycle";
    const std::string host = "10.0.0.60:8080";
    const ReporterSnapshotKey reporter_key{instance_id, host};
    ASSERT_EQ(EC_OK, backend.RegisterNode(instance_id, host, {"mem"}));

    std::string first_token;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, reporter_key, first_token, retry_after_ms));
    ASSERT_TRUE(backend.CommitSnapshotVersion(reporter_key, first_token));
    std::string first_uri;
    ASSERT_TRUE(
        SnapshotUriUtils::AddSnapshotVersionToUri("event_report://physical-cache:9600/mem", first_token, first_uri));
    ASSERT_EQ((std::vector<bool>{true}), backend.MightExist({first_uri}));

    const auto wait_until = [](auto predicate, std::chrono::milliseconds timeout) {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while (std::chrono::steady_clock::now() < deadline) {
            if (predicate()) {
                return true;
            }
            std::this_thread::sleep_for(5ms);
        }
        return predicate();
    };

    ASSERT_TRUE(wait_until([&] { return !backend.IsNodeAvailable(instance_id, host); }, 1s));
    EXPECT_TRUE(backend.IsNodeRegistered(instance_id, host));
    EXPECT_EQ((std::vector<bool>{false}), backend.MightExist({first_uri}));

    ASSERT_EQ(EC_OK, backend.OnHeartbeat(instance_id, host, {}));
    EXPECT_EQ((std::vector<bool>{true}), backend.MightExist({first_uri}));

    ASSERT_TRUE(wait_until([&] { return !backend.IsNodeRegistered(instance_id, host); }, 2s));
    EXPECT_EQ((std::vector<bool>{false}), backend.MightExist({first_uri}));

    ASSERT_EQ(EC_OK, backend.RegisterNode(instance_id, host, {"mem"}));
    EXPECT_TRUE(backend.GetSnapshotVersion(reporter_key).empty());
    EXPECT_EQ((std::vector<bool>{false}), backend.MightExist({first_uri}));
    std::string committed = "must-be-cleared";
    ASSERT_EQ(EC_OK, backend.BeginDeltaMutation(reporter_key, committed));
    ASSERT_TRUE(SnapshotUriUtils::IsValidSnapshotVersionToken(committed));
    EXPECT_NE(first_token, committed);
    backend.EndDeltaMutation(reporter_key);

    std::string second_token;
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, reporter_key, second_token, retry_after_ms));
    ASSERT_NE(first_token, second_token);
    ASSERT_TRUE(backend.CommitSnapshotVersion(reporter_key, second_token));
    std::string second_uri;
    ASSERT_TRUE(
        SnapshotUriUtils::AddSnapshotVersionToUri("event_report://physical-cache:9600/mem", second_token, second_uri));
    EXPECT_EQ((std::vector<bool>{false, true}), backend.MightExist({first_uri, second_uri}));

    ASSERT_EQ(EC_OK, backend.Close());
}

TEST(EventReportBackendSnapshotTest, MightExistBatchPreservesOrderAcrossTokenAndLivenessFailures) {
    EventReportBackend backend(nullptr);
    backend.SetSnapshotMinIntervalMsForTest(0);
    const ReporterSnapshotKey reporter_a{"instance-a", "10.0.0.80:8080"};
    const ReporterSnapshotKey reporter_b{"instance-a", "10.0.0.81:8080"};
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter_a.instance_id, reporter_a.host_ip_port, {"mem"}));
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter_b.instance_id, reporter_b.host_ip_port, {"mem"}));

    auto commit = [&](const ReporterSnapshotKey &reporter) {
        std::string token;
        uint64_t retry_after_ms = 0;
        EXPECT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, reporter, token, retry_after_ms));
        EXPECT_TRUE(backend.CommitSnapshotVersion(reporter, token));
        return token;
    };
    const std::string old_a = commit(reporter_a);
    const std::string current_a = commit(reporter_a);
    const std::string current_b = commit(reporter_b);

    auto versioned = [](const std::string &token) {
        std::string uri;
        EXPECT_TRUE(SnapshotUriUtils::AddSnapshotVersionToUri("event_report://physical-cache:9600/mem", token, uri));
        return uri;
    };
    const std::string current_a_uri = versioned(current_a);
    const std::string old_a_uri = versioned(old_a);
    const std::string unknown_uri = versioned("ffffffff");
    const std::string current_b_uri = versioned(current_b);
    const std::string malformed_uri("event_report://physical-cache:9600/mem");
    ASSERT_TRUE(DataStorageUri(current_a_uri).Valid());
    ASSERT_TRUE(DataStorageUri(old_a_uri).Valid());
    ASSERT_TRUE(DataStorageUri(unknown_uri).Valid());
    ASSERT_TRUE(DataStorageUri(current_b_uri).Valid());
    ASSERT_TRUE(DataStorageUri(malformed_uri).Valid());

    backend.SetNodeUnavailable(reporter_b.instance_id, reporter_b.host_ip_port);
    EXPECT_EQ((std::vector<bool>{true, false, false, false, false, true}),
              backend.MightExist({current_a_uri, old_a_uri, unknown_uri, current_b_uri, malformed_uri, current_a_uri}));
}

TEST_F(EventReportBackendTest, MaintenanceProbeUsesCurrentSnapshotAndFailsClosedForMalformedMetadata) {
    EventReportBackend backend(metrics_registry_);
    ASSERT_EQ(EC_OK, backend.Open(MakeConfig(/*hb*/ 5000, /*grace*/ 10000, /*tick*/ 1000), "trace"));
    backend.SetSnapshotMinIntervalMsForTest(0);

    const ReporterSnapshotKey reporter{"instance-a", "10.0.0.90:8080"};
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter.instance_id, reporter.host_ip_port, {"mem"}));
    const std::string location_id = backend.BuildLocationId("mem", reporter.host_ip_port);
    const std::string legacy_uri = "event_report://physical-cache:9600/mem?s_version=0123456789abcdef0123456789abcdef";
    const auto before_snapshot =
        backend.ProbeLocationsForMaintenance({{reporter.instance_id, location_id, {legacy_uri}}});
    ASSERT_EQ(1u, before_snapshot.size());
    EXPECT_EQ(EventReportBackend::MaintenanceCleanupDecision::kUnknown, before_snapshot[0].decision);
    EXPECT_EQ(EventReportBackend::MaintenanceProbeUnknownReason::kSnapshotState, before_snapshot[0].unknown_reason);

    auto commit_snapshot = [&]() {
        std::string token;
        uint64_t retry_after_ms = 0;
        EXPECT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, reporter, token, retry_after_ms));
        EXPECT_TRUE(backend.CommitSnapshotVersion(reporter, token));
        return token;
    };
    const std::string old_version = commit_snapshot();
    const std::string current_version = commit_snapshot();

    auto versioned_uri = [](const std::string &version) {
        std::string uri;
        EXPECT_TRUE(SnapshotUriUtils::AddSnapshotVersionToUri("event_report://physical-cache:9600/mem", version, uri));
        return uri;
    };
    const std::string old_uri = versioned_uri(old_version);
    const std::string current_uri = versioned_uri(current_version);
    const std::string malformed_uri = current_uri + "&s_v=" + current_version;
    const std::string malformed_legacy_uri = "not-a-uri";

    const std::vector<EventReportBackend::MaintenanceLocationProbe> probes{
        {reporter.instance_id, location_id, {current_uri}},
        {reporter.instance_id, location_id, {old_uri}},
        {reporter.instance_id, location_id, {old_uri, current_uri}},
        {reporter.instance_id, location_id, {current_uri, malformed_uri}},
        {reporter.instance_id, location_id, {malformed_uri}},
        {reporter.instance_id, location_id, {"event_report://physical-cache:9600/mem"}},
        {reporter.instance_id, "malformed-location-id", {old_uri}},
        {reporter.instance_id, location_id, {malformed_legacy_uri}},
        {reporter.instance_id, location_id, {malformed_uri, current_uri}},
        {reporter.instance_id, location_id, {legacy_uri}},
        {reporter.instance_id, location_id, {legacy_uri, current_uri}},
        {reporter.instance_id, location_id, {legacy_uri + "&s_version=0123456789abcdef0123456789abcdef"}},
        {reporter.instance_id, location_id, {legacy_uri + "&s_v=" + current_version}},
    };
    const auto results = backend.ProbeLocationsForMaintenance(probes);
    ASSERT_EQ(probes.size(), results.size());
    EXPECT_EQ(EventReportBackend::MaintenanceCleanupDecision::kKeep, results[0].decision);
    EXPECT_EQ(EventReportBackend::MaintenanceCleanupDecision::kDeleteMetadata, results[1].decision);
    EXPECT_EQ(EventReportBackend::MaintenanceCleanupReason::kStaleSnapshot, results[1].token.reason);
    EXPECT_EQ(current_version, results[1].token.committed_version);
    EXPECT_EQ(EventReportBackend::MaintenanceCleanupDecision::kKeep, results[2].decision);
    EXPECT_EQ(EventReportBackend::MaintenanceCleanupDecision::kKeep, results[3].decision);
    EXPECT_EQ(EventReportBackend::MaintenanceCleanupDecision::kUnknown, results[4].decision);
    EXPECT_EQ(EventReportBackend::MaintenanceProbeUnknownReason::kLocationMalformed, results[4].unknown_reason);
    EXPECT_EQ(EventReportBackend::MaintenanceCleanupDecision::kDeleteMetadata, results[5].decision);
    EXPECT_EQ(EventReportBackend::MaintenanceCleanupDecision::kUnknown, results[6].decision);
    EXPECT_EQ(EventReportBackend::MaintenanceProbeUnknownReason::kReporterIdentityMalformed, results[6].unknown_reason);
    EXPECT_EQ(EventReportBackend::MaintenanceCleanupDecision::kUnknown, results[7].decision);
    EXPECT_EQ(EventReportBackend::MaintenanceProbeUnknownReason::kLocationMalformed, results[7].unknown_reason);
    EXPECT_EQ(EventReportBackend::MaintenanceCleanupDecision::kKeep, results[8].decision);
    EXPECT_EQ(EventReportBackend::MaintenanceCleanupDecision::kDeleteMetadata, results[9].decision);
    EXPECT_EQ(EventReportBackend::MaintenanceCleanupReason::kStaleSnapshot, results[9].token.reason);
    EXPECT_EQ(EventReportBackend::MaintenanceCleanupDecision::kKeep, results[10].decision);
    EXPECT_EQ(EventReportBackend::MaintenanceCleanupDecision::kUnknown, results[11].decision);
    EXPECT_EQ(EventReportBackend::MaintenanceCleanupDecision::kUnknown, results[12].decision);

    EventReportBackend::LifecycleMutationLease lease;
    EXPECT_EQ(EventReportBackend::CleanupLeaseAcquireResult::kAcquired,
              backend.AcquireMaintenanceCleanupLease(results[9].token, lease));
    lease.reset();

    std::string next_version;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, reporter, next_version, retry_after_ms));
    const auto in_flight_result = backend.ProbeLocationsForMaintenance(
        {{reporter.instance_id, location_id, {versioned_uri(next_version), malformed_uri}},
         {reporter.instance_id, location_id, {malformed_uri, versioned_uri(next_version)}}});
    ASSERT_EQ(2u, in_flight_result.size());
    EXPECT_EQ(EventReportBackend::MaintenanceCleanupDecision::kKeep, in_flight_result[0].decision);
    EXPECT_EQ(EventReportBackend::MaintenanceCleanupDecision::kKeep, in_flight_result[1].decision);

    const auto candidate_before_abort =
        backend.ProbeLocationsForMaintenance({{reporter.instance_id, location_id, {old_uri}}});
    ASSERT_EQ(1u, candidate_before_abort.size());
    ASSERT_EQ(EventReportBackend::MaintenanceCleanupDecision::kDeleteMetadata, candidate_before_abort[0].decision);
    EXPECT_EQ(EventReportBackend::CleanupLeaseAcquireResult::kStale,
              backend.AcquireMaintenanceCleanupLease(results[1].token, lease));
    ASSERT_EQ(EventReportBackend::CleanupLeaseAcquireResult::kAcquired,
              backend.AcquireMaintenanceCleanupLease(candidate_before_abort[0].token, lease));
    std::promise<void> abort_started;
    auto abort_started_future = abort_started.get_future();
    auto abort_future = std::async(std::launch::async, [&]() {
        abort_started.set_value();
        backend.AbortSnapshotVersion(reporter, next_version);
    });
    abort_started_future.wait();
    EXPECT_EQ(std::future_status::timeout, abort_future.wait_for(20ms));
    lease.reset();
    ASSERT_EQ(std::future_status::ready, abort_future.wait_for(1s));
    abort_future.get();
    const auto soft_result = backend.ProbeLocationsForMaintenance({{reporter.instance_id, location_id, {legacy_uri}}});
    ASSERT_EQ(1u, soft_result.size());
    EXPECT_EQ(EventReportBackend::MaintenanceCleanupDecision::kUnknown, soft_result[0].decision);
    EXPECT_EQ(EventReportBackend::MaintenanceProbeUnknownReason::kSnapshotState, soft_result[0].unknown_reason);
    EXPECT_EQ(EventReportBackend::CleanupLeaseAcquireResult::kStale,
              backend.AcquireMaintenanceCleanupLease(candidate_before_abort[0].token, lease));
    ASSERT_EQ(EC_OK, backend.Close());
}

TEST_F(EventReportBackendTest, MaintenanceCleanupLeaseDoesNotWaitForGlobalNodeTableLock) {
    EventReportBackend backend(metrics_registry_);
    ASSERT_EQ(EC_OK, backend.Open(MakeConfig(/*hb*/ 5000, /*grace*/ 10000, /*tick*/ 60000), "trace"));
    const ReporterSnapshotKey reporter{"instance-a", "10.0.0.93:8080"};
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter.instance_id, reporter.host_ip_port, {"mem"}));
    std::string version;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, backend.BeginSnapshot(reporter, version, retry_after_ms));
    ASSERT_TRUE(backend.CommitSnapshotVersion(reporter, version));
    const auto results = backend.ProbeLocationsForMaintenance({{reporter.instance_id,
                                                                backend.BuildLocationId("mem", reporter.host_ip_port),
                                                                {"event_report://physical-cache:9600/mem"}}});
    ASSERT_EQ(1u, results.size());
    ASSERT_EQ(EventReportBackend::MaintenanceCleanupDecision::kDeleteMetadata, results[0].decision);

    std::unique_lock<std::shared_mutex> nodes_lock(backend.nodes_mutex_);
    auto cleanup = std::async(std::launch::async, [&] {
        EventReportBackend::LifecycleMutationLease lease;
        return backend.AcquireMaintenanceCleanupLease(results[0].token, lease);
    });
    const auto status = cleanup.wait_for(1s);
    nodes_lock.unlock();
    EXPECT_EQ(std::future_status::ready, status);
    EXPECT_EQ(EventReportBackend::CleanupLeaseAcquireResult::kAcquired, cleanup.get());
}

TEST_F(EventReportBackendTest, MaintenanceProbeRespectsUnavailableDownAndRecoveryLifecycle) {
    EventReportBackend backend(metrics_registry_);
    ASSERT_EQ(EC_OK, backend.Open(MakeConfig(/*hb*/ 5000, /*grace*/ 10000, /*tick*/ 1000), "trace"));

    const std::string instance_id = "instance-a";
    const std::string down_host = "10.0.0.91:8080";
    const std::string down_location_id = backend.BuildLocationId("mem", down_host);
    const EventReportBackend::MaintenanceLocationProbe down_probe{
        instance_id, down_location_id, {"event_report://physical-cache:9600/mem"}};
    ASSERT_EQ(EC_OK, backend.RegisterNode(instance_id, down_host, {"mem"}));
    backend.SetNodeUnavailable(instance_id, down_host);
    auto result = backend.ProbeLocationsForMaintenance({down_probe});
    ASSERT_EQ(1u, result.size());
    EXPECT_EQ(EventReportBackend::MaintenanceCleanupDecision::kKeep, result[0].decision);

    uint64_t down_generation = 0;
    ASSERT_EQ(EC_OK, backend.UnregisterNodeForHostDown(instance_id, down_host, down_generation));
    result = backend.ProbeLocationsForMaintenance({down_probe});
    ASSERT_EQ(1u, result.size());
    ASSERT_EQ(EventReportBackend::MaintenanceCleanupDecision::kDeleteMetadata, result[0].decision);
    EXPECT_EQ(EventReportBackend::MaintenanceCleanupReason::kDownHost, result[0].token.reason);
    EXPECT_EQ(down_generation, result[0].token.lifecycle_generation);
    const auto down_token = result[0].token;

    EventReportBackend::LifecycleMutationLease lease;
    EXPECT_EQ(EventReportBackend::CleanupLeaseAcquireResult::kAcquired,
              backend.AcquireMaintenanceCleanupLease(down_token, lease));
    lease.reset();
    ASSERT_EQ(EC_OK, backend.RegisterNode(instance_id, down_host, {"mem"}));
    EXPECT_EQ(EventReportBackend::CleanupLeaseAcquireResult::kStale,
              backend.AcquireMaintenanceCleanupLease(down_token, lease));

    const std::string absent_host = "10.0.0.92:8080";
    const EventReportBackend::MaintenanceLocationProbe absent_probe{
        instance_id,
        backend.BuildLocationId("mem", absent_host),
        {"event_report://physical-cache:9600/mem"},
    };
    backend.ResetMaintenanceRecoveryGrace();
    result = backend.ProbeLocationsForMaintenance({absent_probe});
    ASSERT_EQ(1u, result.size());
    EXPECT_EQ(EventReportBackend::MaintenanceCleanupDecision::kUnknown, result[0].decision);
    EXPECT_EQ(EventReportBackend::MaintenanceProbeUnknownReason::kRecoveryGrace, result[0].unknown_reason);

    backend.maintenance_recovery_deadline_ms_.store(0, std::memory_order_release);
    result = backend.ProbeLocationsForMaintenance({absent_probe});
    ASSERT_EQ(1u, result.size());
    ASSERT_EQ(EventReportBackend::MaintenanceCleanupDecision::kDeleteMetadata, result[0].decision);
    EXPECT_EQ(EventReportBackend::MaintenanceCleanupReason::kRecoveryAbsentHost, result[0].token.reason);
    const auto absent_token = result[0].token;
    EXPECT_EQ(EventReportBackend::CleanupLeaseAcquireResult::kAcquired,
              backend.AcquireMaintenanceCleanupLease(absent_token, lease));
    lease.reset();

    backend.SetAvailable(false);
    backend.SetAvailable(true);
    EXPECT_GT(backend.GetMaintenanceRecoveryGraceRemainingMs(), 0);
    EXPECT_EQ(EventReportBackend::CleanupLeaseAcquireResult::kBusy,
              backend.AcquireMaintenanceCleanupLease(absent_token, lease));
    backend.maintenance_recovery_deadline_ms_.store(0, std::memory_order_release);
    EXPECT_EQ(EventReportBackend::CleanupLeaseAcquireResult::kAcquired,
              backend.AcquireMaintenanceCleanupLease(absent_token, lease));
    lease.reset();

    ASSERT_EQ(EC_OK, backend.RegisterNode(instance_id, absent_host, {"mem"}));
    EXPECT_EQ(EventReportBackend::CleanupLeaseAcquireResult::kStale,
              backend.AcquireMaintenanceCleanupLease(absent_token, lease));

    backend.SetAvailable(false);
    result = backend.ProbeLocationsForMaintenance({down_probe});
    ASSERT_EQ(1u, result.size());
    EXPECT_EQ(EventReportBackend::MaintenanceCleanupDecision::kUnknown, result[0].decision);
    EXPECT_EQ(EventReportBackend::MaintenanceProbeUnknownReason::kBackendUnavailable, result[0].unknown_reason);
    backend.maintenance_recovery_deadline_ms_.store(0, std::memory_order_release);
    backend.SetAvailable(true);
    EXPECT_GT(backend.GetMaintenanceRecoveryGraceRemainingMs(), 0);
    ASSERT_EQ(EC_OK, backend.Close());
}

TEST_F(EventReportBackendTest, MaintenanceBackendLeaseFencesDynamicDisable) {
    EventReportBackend backend(metrics_registry_);
    ASSERT_EQ(EC_OK, backend.Open(MakeConfig(), "trace"));

    EventReportBackend::MaintenanceBackendLease lease;
    ASSERT_EQ(EventReportBackend::CleanupLeaseAcquireResult::kAcquired, backend.AcquireMaintenanceBackendLease(lease));

    std::promise<void> disable_started;
    auto disable = std::async(std::launch::async, [&backend, &disable_started] {
        disable_started.set_value();
        backend.SetAvailable(false);
    });
    ASSERT_EQ(std::future_status::ready, disable_started.get_future().wait_for(1s));
    EXPECT_EQ(std::future_status::timeout, disable.wait_for(20ms));
    lease.reset();
    ASSERT_EQ(std::future_status::ready, disable.wait_for(1s));
    disable.get();
    EXPECT_FALSE(backend.Available());

    EXPECT_EQ(EventReportBackend::CleanupLeaseAcquireResult::kBusy, backend.AcquireMaintenanceBackendLease(lease));
    backend.SetAvailable(true);
    EXPECT_EQ(EventReportBackend::CleanupLeaseAcquireResult::kAcquired, backend.AcquireMaintenanceBackendLease(lease));
    lease.reset();
    ASSERT_EQ(EC_OK, backend.Close());
}

TEST(EventReportBackendSnapshotTest, MightExistUsesTokenOwnerAcrossInstancesAndPreservesCommittedOnAbort) {
    EventReportBackend backend(nullptr);
    backend.SetSnapshotMinIntervalMsForTest(0);
    const std::string shared_reporter = "10.0.0.1:8080";
    const ReporterSnapshotKey reporter_a{"instance-a", shared_reporter};
    const ReporterSnapshotKey reporter_b{"instance-b", shared_reporter};
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter_a.instance_id, shared_reporter, {"hbm"}));
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter_b.instance_id, shared_reporter, {"hbm"}));
    EXPECT_TRUE(backend.IsNodeRegistered(reporter_a.instance_id, shared_reporter));
    EXPECT_TRUE(backend.IsNodeRegistered(reporter_b.instance_id, shared_reporter));
    EXPECT_FALSE(backend.IsNodeRegistered("instance-c", shared_reporter));

    auto commit_snapshot = [&](const ReporterSnapshotKey &reporter_key) {
        std::string token;
        uint64_t retry_after_ms = 0;
        EXPECT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, reporter_key, token, retry_after_ms));
        EXPECT_TRUE(backend.CommitSnapshotVersion(reporter_key, token));
        return token;
    };
    const std::string token_a = commit_snapshot(reporter_a);
    const std::string token_b = commit_snapshot(reporter_b);
    ASSERT_NE(token_a, token_b);

    const std::string raw_uri = "event_report://physical-cache:9600/hbm";
    std::string uri_a;
    std::string uri_b;
    ASSERT_TRUE(SnapshotUriUtils::AddSnapshotVersionToUri(raw_uri, token_a, uri_a));
    ASSERT_TRUE(SnapshotUriUtils::AddSnapshotVersionToUri(raw_uri, token_b, uri_b));
    EXPECT_EQ((std::vector<bool>{true, true}), backend.MightExist({uri_a, uri_b}));

    std::string aborted_token;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, reporter_a, aborted_token, retry_after_ms));
    std::string aborted_uri;
    ASSERT_TRUE(SnapshotUriUtils::AddSnapshotVersionToUri(raw_uri, aborted_token, aborted_uri));
    EXPECT_EQ((std::vector<bool>{true, false}), backend.MightExist({uri_a, aborted_uri}));
    backend.AbortSnapshotVersion(reporter_a, aborted_token);
    EXPECT_EQ((std::vector<bool>{true}), backend.MightExist({uri_a}));

    backend.SetNodeUnavailable(reporter_a.instance_id, shared_reporter);
    EXPECT_TRUE(backend.IsNodeRegistered(reporter_a.instance_id, shared_reporter));
    EXPECT_FALSE(backend.IsNodeAvailable(reporter_a.instance_id, shared_reporter));
    EXPECT_EQ((std::vector<bool>{false, true}), backend.MightExist({uri_a, uri_b}));
    ASSERT_EQ(EC_OK, backend.OnHeartbeat(reporter_a.instance_id, shared_reporter, {}));
    EXPECT_EQ((std::vector<bool>{true, true}), backend.MightExist({uri_a, uri_b}));

    ASSERT_EQ(EC_OK, backend.Close());
    EXPECT_FALSE(backend.IsNodeRegistered(reporter_a.instance_id, shared_reporter));
    EXPECT_EQ((std::vector<bool>{false, false}), backend.MightExist({uri_a, uri_b}));
}

TEST(EventReportBackendSnapshotTest, CloseUnblocksSnapshotAndDeltaWaiters) {
    {
        EventReportBackend backend(nullptr);
        backend.SetSnapshotMinIntervalMsForTest(0);
        const ReporterSnapshotKey reporter_key{"instance-a", "10.0.0.70:8080"};
        ASSERT_EQ(EC_OK, backend.RegisterNode(reporter_key.instance_id, reporter_key.host_ip_port, {"mem"}));
        std::string token;
        uint64_t retry_after_ms = 0;
        ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, reporter_key, token, retry_after_ms));
        ASSERT_TRUE(backend.CommitSnapshotVersion(reporter_key, token));
        std::string committed;
        ASSERT_EQ(EC_OK, backend.BeginDeltaMutation(reporter_key, committed));

        auto waiting_snapshot = std::async(std::launch::async, [&] {
            std::string candidate;
            uint64_t retry_ms = 0;
            return backend.BeginSnapshot(reporter_key, candidate, retry_ms);
        });
        std::string observed_committed;
        std::string observed_in_flight;
        const auto in_flight_deadline = std::chrono::steady_clock::now() + 1s;
        do {
            backend.GetSnapshotVersionTokens(reporter_key, observed_committed, observed_in_flight);
            if (!observed_in_flight.empty()) {
                break;
            }
            std::this_thread::yield();
        } while (std::chrono::steady_clock::now() < in_flight_deadline);
        ASSERT_FALSE(observed_in_flight.empty());
        ASSERT_EQ(std::future_status::timeout, waiting_snapshot.wait_for(0ms));
        ASSERT_EQ(EC_OK, backend.Close());
        ASSERT_EQ(std::future_status::ready, waiting_snapshot.wait_for(1s));
        EXPECT_EQ(EC_INSTANCE_NOT_EXIST, waiting_snapshot.get());
        backend.EndDeltaMutation(reporter_key);
    }

    {
        EventReportBackend backend(nullptr);
        backend.SetSnapshotMinIntervalMsForTest(0);
        const ReporterSnapshotKey reporter_key{"instance-b", "10.0.0.71:8080"};
        ASSERT_EQ(EC_OK, backend.RegisterNode(reporter_key.instance_id, reporter_key.host_ip_port, {"mem"}));
        std::string first;
        uint64_t retry_after_ms = 0;
        ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, reporter_key, first, retry_after_ms));
        ASSERT_TRUE(backend.CommitSnapshotVersion(reporter_key, first));
        std::string second;
        ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, reporter_key, second, retry_after_ms));

        std::promise<void> delta_call_started;
        auto delta_call_started_future = delta_call_started.get_future();
        auto waiting_delta = std::async(std::launch::async, [&] {
            delta_call_started.set_value();
            std::string committed;
            return backend.BeginDeltaMutation(reporter_key, committed);
        });
        ASSERT_EQ(std::future_status::ready, delta_call_started_future.wait_for(1s));
        ASSERT_EQ(std::future_status::timeout, waiting_delta.wait_for(20ms));
        ASSERT_EQ(EC_OK, backend.Close());
        ASSERT_EQ(std::future_status::ready, waiting_delta.wait_for(1s));
        EXPECT_EQ(EC_INSTANCE_NOT_EXIST, waiting_delta.get());
    }
}

TEST_F(EventReportBackendTest, DisableSynchronizesWithReporterWaitTransition) {
    EventReportBackend backend(metrics_registry_);
    ASSERT_EQ(EC_OK, backend.Open(MakeConfig(/*hb*/ 5000, /*grace*/ 10000, /*tick*/ 60000), "disable_wait_transition"));
    const ReporterSnapshotKey reporter_key{"instance-disable", "10.0.0.72:8080"};
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter_key.instance_id, reporter_key.host_ip_port, {"mem"}));
    const auto fence = backend.FindLifecycleFence(reporter_key);

    std::unique_lock<std::mutex> state_lock(fence->state_mutex);
    // Model a waiter that checked availability under state_mutex but has not
    // yet atomically released the mutex and entered condition-variable wait.
    EXPECT_TRUE(backend.AcceptingReports());
    auto disable = std::async(std::launch::async, [&] { backend.SetAvailable(false); });
    const auto deadline = std::chrono::steady_clock::now() + 1s;
    while (backend.IsAvailable() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
    EXPECT_FALSE(backend.IsAvailable());
    EXPECT_EQ(std::future_status::timeout, disable.wait_for(20ms));

    // Do not recheck the predicate here: the notification must survive the
    // check-to-wait window, not merely be observed at the drain timeout.
    const auto wake_status = fence->snapshot_state_cv.wait_for(state_lock, 1s);
    state_lock.unlock();
    EXPECT_EQ(std::cv_status::no_timeout, wake_status);
    EXPECT_EQ(std::future_status::ready, disable.wait_for(1s));
    disable.get();
    ASSERT_EQ(EC_OK, backend.Close());
}

TEST_F(EventReportBackendTest, DisableUnblocksSnapshotAndDeltaWaitersAndReopensGate) {
    EventReportBackend backend(metrics_registry_);
    ASSERT_EQ(EC_OK,
              backend.Open(MakeConfig(/*hb*/ 5000,
                                      /*grace*/ 10000,
                                      /*tick*/ 60000,
                                      DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
                                      /*snapshot_min_interval*/ 0),
                           "disable_while_snapshot_drains"));
    backend.SetSnapshotMinIntervalMsForTest(0);
    const ReporterSnapshotKey reporter_key{"instance-disable", "10.0.0.72:8080"};
    ASSERT_EQ(EC_OK, backend.RegisterNode(reporter_key.instance_id, reporter_key.host_ip_port, {"mem"}));
    std::string first;
    uint64_t retry_after_ms = 0;
    ASSERT_EQ(EC_OK, BeginSnapshotForRegisteredReporter(backend, reporter_key, first, retry_after_ms));
    ASSERT_TRUE(backend.CommitSnapshotVersion(reporter_key, first));
    std::string committed;
    ASSERT_EQ(EC_OK, backend.BeginDeltaMutation(reporter_key, committed));

    std::string candidate;
    auto waiting_snapshot = std::async(std::launch::async, [&] {
        uint64_t retry_ms = 0;
        return backend.BeginSnapshot(reporter_key, candidate, retry_ms);
    });
    std::string observed_committed;
    std::string observed_in_flight;
    const auto in_flight_deadline = std::chrono::steady_clock::now() + 1s;
    do {
        backend.GetSnapshotVersionTokens(reporter_key, observed_committed, observed_in_flight);
        if (!observed_in_flight.empty()) {
            break;
        }
        std::this_thread::yield();
    } while (std::chrono::steady_clock::now() < in_flight_deadline);
    ASSERT_FALSE(observed_in_flight.empty());

    std::string waiting_delta_version;
    auto waiting_delta =
        std::async(std::launch::async, [&] { return backend.BeginDeltaMutation(reporter_key, waiting_delta_version); });
    ASSERT_EQ(std::future_status::timeout, waiting_delta.wait_for(20ms));

    DataStorageBackend &backend_base = backend;
    backend_base.SetAvailable(false);
    ASSERT_EQ(std::future_status::ready, waiting_snapshot.wait_for(1s));
    EXPECT_EQ(EC_INSTANCE_NOT_EXIST, waiting_snapshot.get());
    EXPECT_TRUE(candidate.empty());
    ASSERT_EQ(std::future_status::ready, waiting_delta.wait_for(1s));
    EXPECT_EQ(EC_INSTANCE_NOT_EXIST, waiting_delta.get());
    EXPECT_TRUE(waiting_delta_version.empty());

    backend_base.SetAvailable(true);
    backend.EndDeltaMutation(reporter_key);
    std::string after_reenable;
    ASSERT_EQ(EC_OK, backend.BeginDeltaMutation(reporter_key, after_reenable));
    EXPECT_EQ(first, after_reenable);
    backend.EndDeltaMutation(reporter_key);
    ASSERT_EQ(EC_OK, backend.Close());
}

TEST(EventReportBackendSnapshotTest, SnapshotUriUtilitiesHandleExactParameterBoundaries) {
    const std::string token = "00112233";
    const std::string raw_uri = "event_report://10.0.0.1:8080/mem?size=7&user_s_v=kept&s_v_hint=kept";
    EXPECT_EQ(0u, SnapshotUriUtils::CountUriParam(raw_uri, SnapshotUriUtils::kSnapshotVersionParam));

    std::string versioned_uri;
    ASSERT_TRUE(SnapshotUriUtils::AddSnapshotVersionToUri(raw_uri, token, versioned_uri));
    EXPECT_EQ(1u, SnapshotUriUtils::CountUriParam(versioned_uri, SnapshotUriUtils::kSnapshotVersionParam));
    const DataStorageUri parsed(versioned_uri);
    ASSERT_TRUE(parsed.Valid());
    EXPECT_EQ("7", parsed.GetParam("size"));
    EXPECT_EQ("kept", parsed.GetParam("user_s_v"));
    EXPECT_EQ("kept", parsed.GetParam("s_v_hint"));
    EXPECT_EQ(token, parsed.GetParam(SnapshotUriUtils::kSnapshotVersionParam));

    SnapshotUriInfo info;
    info.version = "stale";
    EXPECT_FALSE(SnapshotUriUtils::ParseSnapshotUriInfo(raw_uri, info));
    EXPECT_TRUE(info.version.empty());
    EXPECT_FALSE(
        SnapshotUriUtils::ParseSnapshotUriInfo("event_report://10.0.0.1:8080/mem?s_v=" + std::string(7, 'a'), info));
    EXPECT_FALSE(
        SnapshotUriUtils::ParseSnapshotUriInfo("event_report://10.0.0.1:8080/mem?s_v=" + std::string(8, 'g'), info));
    EXPECT_FALSE(SnapshotUriUtils::ParseSnapshotUriInfo(versioned_uri + "&s_v=" + token, info));
    versioned_uri = "stale";
    EXPECT_FALSE(SnapshotUriUtils::AddSnapshotVersionToUri("", token, versioned_uri));
    EXPECT_TRUE(versioned_uri.empty());
    versioned_uri = "stale";
    EXPECT_FALSE(SnapshotUriUtils::AddSnapshotVersionToUri(raw_uri, std::string(7, 'a'), versioned_uri));
    EXPECT_TRUE(versioned_uri.empty());

    std::string storage_type = "stale";
    std::string medium = "stale";
    std::string reporter = "stale";
    EXPECT_FALSE(
        SnapshotUriUtils::ParseEventReportLocationId("kvs#event_report_l2##host:8080", storage_type, medium, reporter));
    EXPECT_TRUE(storage_type.empty());
    EXPECT_TRUE(medium.empty());
    EXPECT_TRUE(reporter.empty());
}
