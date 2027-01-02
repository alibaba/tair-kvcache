#include <filesystem>
#include <fstream>

#include "src/master/common/cpu_util.h"
#include "src/master/common/env_util.h"
#include "src/master/common/unittest.h"
#include "src/master/service/server_config.h"

using namespace kv_cache_manager;

class ServerConfigTest : public TESTBASE {
public:
    void SetUp() override {}

    void TearDown() override {}

public:
};

namespace {

std::unordered_map<std::string, std::string> ReplicationSettings() {
    return {{"kvcm.meta_replication.enabled", "true"},
            {"kvcm.coordination.uri", "redis://127.0.0.1:6379"},
            {"kvcm.meta_replication.peer_endpoint", "127.0.0.1:6381"},
            {"kvcm.meta_replication.group_id", "column-0"},
            {"kvcm.meta_replication.baseline_id", "empty-v1"},
            {"kvcm.meta_replication.replica_storage_uri", "rocksdb:///tmp/replica-meta?persistent_type=rocksdb"}};
}

} // namespace

TEST_F(ServerConfigTest, MetadataReplicationIsDisabledByDefault) {
    ServerConfig config;
    ASSERT_TRUE(config.Parse("", {}));
    EXPECT_FALSE(config.MetaReplicationEnabled());
    EXPECT_TRUE(config.MetaRestartLeaseFile().empty());
    EXPECT_TRUE(config.Check());
}

TEST_F(ServerConfigTest, MetadataRestartLeaseFileUsesAnAbsolutePath) {
    ServerConfig config;
    auto settings = ReplicationSettings();
    settings["kvcm.meta_replication.restart_lease_file"] = "/run/kvcm/restart-lease";
    ASSERT_TRUE(config.Parse("", settings));
    ASSERT_TRUE(config.Check());
    EXPECT_EQ("/run/kvcm/restart-lease", config.MetaRestartLeaseFile());

    settings["kvcm.meta_replication.restart_lease_file"] = "restart-lease";
    EXPECT_FALSE(config.Parse("", settings));
    ASSERT_TRUE(config.Parse("", ReplicationSettings()));
    EXPECT_TRUE(config.MetaRestartLeaseFile().empty());
}

TEST_F(ServerConfigTest, MetadataReplicationRequiresExplicitBootstrapAndCoordination) {
    auto settings = ReplicationSettings();
    ServerConfig config;
    ASSERT_TRUE(config.Parse("", settings));
    ASSERT_TRUE(config.Check());
    EXPECT_EQ("column-0", config.MetaReplicationGroupId());
    EXPECT_EQ("empty-v1", config.MetaReplicationBaselineId());
    EXPECT_EQ(64ULL * 1024 * 1024, config.MetaReplicationBufferBytes());
    EXPECT_EQ(2000u, config.MetaHandoffTimeoutMs());
    settings.erase("kvcm.meta_replication.baseline_id");
    ASSERT_TRUE(config.Parse("", settings));
    EXPECT_FALSE(config.Check());
    settings = ReplicationSettings();
    settings["kvcm.coordination.uri"] = "file:///tmp/replication-lock";
    ASSERT_TRUE(config.Parse("", settings));
    EXPECT_FALSE(config.Check());
}

TEST_F(ServerConfigTest, StaticReplicationTopologyAcceptsOneToFiveStandbys) {
    auto settings = ReplicationSettings();
    settings.erase("kvcm.meta_replication.peer_endpoint");
    auto &members = settings["kvcm.meta_replication.members"];
    members = "node0:6380";
    settings["kvcm.meta_replication.local_slot"] = "0";
    settings["kvcm.service.advertised_host"] = "node0";
    settings["kvcm.service.rpc_port"] = "6380";
    ServerConfig config;
    ASSERT_TRUE(config.Parse("", settings));
    EXPECT_FALSE(config.Check());

    for (unsigned standbys = 1; standbys <= 5; ++standbys) {
        SCOPED_TRACE(standbys);
        members += ",node" + std::to_string(standbys) + ":6380";
        settings["kvcm.meta_replication.worker_count"] = std::to_string(standbys);
        ASSERT_TRUE(config.Parse("", settings));
        ASSERT_TRUE(config.Check());
        EXPECT_EQ(standbys + 1, config.MetaReplicationMembers().size());
    }
    members += ",node6:6380";
    settings["kvcm.meta_replication.worker_count"] = "6";
    EXPECT_FALSE(config.Parse("", settings));
}

TEST_F(ServerConfigTest, NacosMetadataReplicationSupportsPeerAndStaticMembers) {
    auto settings = ReplicationSettings();
    settings["kvcm.coordination.uri"] = "nacos://localhost:8848?group=election&cluster_name=test";
    settings["kvcm.registry_storage.uri"] = "nacos://localhost:8848?group=registry&cluster_name=test";
    ServerConfig config;
    auto valid = [&](const auto &options) { return config.Parse("", options) && config.Check(); };
    ASSERT_TRUE(valid(settings));
    EXPECT_FALSE(config.MetaReplicationMulti());
    auto invalid = settings;
    invalid["kvcm.registry_storage.uri"] = "redis://127.0.0.1:6379";
    EXPECT_FALSE(valid(invalid));
    invalid = settings;
    invalid["kvcm.leader_elector.lease_ms"] = "29999";
    EXPECT_FALSE(valid(invalid));
    invalid = settings;
    invalid.erase("kvcm.meta_replication.baseline_id");
    EXPECT_FALSE(valid(invalid));
    invalid = settings;
    invalid["kvcm.meta_replication.replica_storage_uri"] = "local://";
    EXPECT_FALSE(valid(invalid));

    settings.erase("kvcm.meta_replication.peer_endpoint");
    settings["kvcm.meta_replication.members"] = "node0:6380,node1:6381";
    settings["kvcm.meta_replication.local_slot"] = "1";
    settings["kvcm.meta_replication.worker_count"] = "1";
    settings["kvcm.service.advertised_host"] = "node1";
    settings["kvcm.service.rpc_port"] = "6381";
    ASSERT_TRUE(valid(settings));
    EXPECT_TRUE(config.MetaReplicationMulti());
    EXPECT_EQ(2u, config.MetaReplicationMembers().size());
    for (unsigned slot = 2; slot <= 5; ++slot) {
        SCOPED_TRACE(slot);
        settings["kvcm.meta_replication.members"] += ",node" + std::to_string(slot) + ":6380";
        settings["kvcm.meta_replication.worker_count"] = std::to_string(slot);
        EXPECT_TRUE(valid(settings));
    }
}

TEST_F(ServerConfigTest, MetadataReplicationValidatesStaticMultiStandbyTopology) {
    auto settings = ReplicationSettings();
    settings.erase("kvcm.meta_replication.peer_endpoint");
    settings["kvcm.meta_replication.members"] = "node0:6380,node1:6381,node2:6382,node3:6383";
    settings["kvcm.meta_replication.local_slot"] = "2";
    settings["kvcm.meta_replication.worker_count"] = "3";
    settings["kvcm.service.advertised_host"] = "node2";
    settings["kvcm.service.rpc_port"] = "6382";
    ServerConfig config;
    ASSERT_TRUE(config.Parse("", settings));
    ASSERT_TRUE(config.Check());
    ASSERT_TRUE(config.MetaReplicationLocalSlot());
    EXPECT_EQ(2, *config.MetaReplicationLocalSlot());
    EXPECT_EQ(settings["kvcm.meta_replication.members"], config.MetaReplicationTopologyId());

    for (const auto &[key, value] : std::vector<std::pair<std::string, std::string>>{
             {"kvcm.meta_replication.local_slot", "1"},
             {"kvcm.meta_replication.worker_count", "2"},
             {"kvcm.meta_replication.peer_endpoint", "node1:6381"},
             {"kvcm.meta_recovery.enabled", "false"}}) {
        auto invalid = settings;
        invalid[key] = value;
        ASSERT_TRUE(config.Parse("", invalid));
        EXPECT_FALSE(config.Check());
    }
    for (const auto *members : {"node0:6380,node0:6380,node2:6382,node3:6383",
                                "node0:6380,node1:6381,node2:6382,node3:6383,",
                                "node0:6380,node1:6381,node2:0,node3:6383"}) {
        auto invalid = settings;
        invalid["kvcm.meta_replication.members"] = members;
        EXPECT_FALSE(config.Parse("", invalid));
    }
}

TEST_F(ServerConfigTest, MetadataReplicationRejectsKvMetaWhileOrdinaryKvMetaRemainsSupported) {
    ServerConfig config;
    auto settings = ReplicationSettings();
    settings["kvcm.kv_meta.enabled"] = "true";
    ASSERT_TRUE(config.Parse("", settings));
    EXPECT_TRUE(config.IsKvMetaEnabled());
    EXPECT_FALSE(config.Check());

    settings["kvcm.meta_replication.enabled"] = "false";
    ASSERT_TRUE(config.Parse("", settings));
    EXPECT_TRUE(config.IsKvMetaEnabled());
    EXPECT_TRUE(config.Check());
}

TEST_F(ServerConfigTest, ReplicationWindowHasIndependentCountsAndBytes) {
    auto settings = ReplicationSettings();
    ServerConfig config;
    ASSERT_TRUE(config.Parse("", settings));
    EXPECT_EQ(102400u, config.MetaReplicationBufferRecords());
    settings["kvcm.meta_replication.buffer_records"] = "2097152";
    ASSERT_TRUE(config.Parse("", settings));
    ASSERT_TRUE(config.Check());
    EXPECT_EQ(2097152u, config.MetaReplicationBufferRecords());
    EXPECT_EQ(64ULL << 20, config.MetaReplicationBufferBytes());
    settings["kvcm.meta_replication.buffer_records"] = "0";
    ASSERT_TRUE(config.Parse("", settings));
    EXPECT_FALSE(config.Check());
    for (auto value : {"-1", "", "1junk", "4294967296"}) {
        settings["kvcm.meta_replication.buffer_records"] = value;
        EXPECT_FALSE(config.Parse("", settings));
    }
    ASSERT_TRUE(config.Parse("", ReplicationSettings()));
    EXPECT_EQ(102400u, config.MetaReplicationBufferRecords());
}

TEST_F(ServerConfigTest, MetadataReplicationBudgetsAreBoundedAndPositive) {
    for (const auto &[name, value] : std::vector<std::pair<std::string, std::string>>{{"buffer_bytes", "0"},
                                                                                      {"buffer_bytes", "1024"},
                                                                                      {"max_batch_bytes", "0"},
                                                                                      {"max_batch_bytes", "8388609"},
                                                                                      {"max_batch_records", "0"},
                                                                                      {"max_batch_records", "65537"},
                                                                                      {"rpc_timeout_ms", "0"},
                                                                                      {"handoff_timeout_ms", "0"},
                                                                                      {"handoff_timeout_ms", "30001"},
                                                                                      {"retry_interval_ms", "0"},
                                                                                      {"worker_count", "0"},
                                                                                      {"worker_count", "65"}}) {
        auto settings = ReplicationSettings();
        settings["kvcm.meta_replication." + name] = value;
        ServerConfig config;
        ASSERT_TRUE(config.Parse("", settings));
        EXPECT_FALSE(config.Check()) << name << '=' << value;
    }
    for (const auto &value : {"-1", "12junk", "18446744073709551616"}) {
        auto settings = ReplicationSettings();
        settings["kvcm.meta_replication.buffer_bytes"] = value;
        ServerConfig config;
        EXPECT_FALSE(config.Parse("", settings));
    }
}

TEST_F(ServerConfigTest, MetadataRecoveryUsesBoundedBackgroundResources) {
    ServerConfig config;
    auto settings = ReplicationSettings();
    ASSERT_TRUE(config.Parse("", settings));
    ASSERT_TRUE(config.Check());
    EXPECT_TRUE(config.MetaRecoveryEnabled());
    EXPECT_EQ(256ULL * 1024 * 1024, config.MetaRecoveryInboxBytes());
    EXPECT_EQ(300000u, config.MetaRecoveryTimeoutMs());
    EXPECT_EQ(4u, config.MetaRecoveryScanWorkers());
    EXPECT_EQ(1u, config.MetaRecoveryReplayWorkers());
    EXPECT_TRUE(config.MetaRecoveryWorkDirectory().empty());
    EXPECT_EQ(0u, config.MetaRecoveryMinFreeBytes());
    auto reserve = settings;
    reserve["kvcm.meta_replication.replica_storage_uri"] = "rocksdb:///data/unused/../meta?persistent_type=rocksdb";
    reserve["kvcm.meta_recovery.min_free_bytes"] = "8589934592";
    ASSERT_TRUE(config.Parse("", reserve));
    EXPECT_EQ(8ULL << 30, config.MetaRecoveryMinFreeBytes());
    EXPECT_EQ("/data/meta", config.MetaReplicationStorageDirectory());
    for (const auto *invalid : {"-1", "18446744073709551616", "100MB"}) {
        reserve["kvcm.meta_recovery.min_free_bytes"] = invalid;
        EXPECT_FALSE(config.Parse("", reserve));
    }
    auto staging = settings;
    staging["kvcm.meta_recovery.work_directory"] = "relative";
    EXPECT_FALSE(config.Parse("", staging));
    staging["kvcm.meta_recovery.work_directory"] = "/data/kvcm-staging";
    staging["kvcm.meta_recovery.scan_workers"] = "8";
    staging["kvcm.meta_recovery.replay_workers"] = "8";
    ASSERT_TRUE(config.Parse("", staging));
    ASSERT_TRUE(config.Check());
    EXPECT_EQ(8u, config.MetaRecoveryScanWorkers());
    EXPECT_EQ(8u, config.MetaRecoveryReplayWorkers());
    EXPECT_EQ("/data/kvcm-staging", config.MetaRecoveryWorkDirectory());
    auto undersized = settings;
    undersized["kvcm.service.grpc_max_receive_message_bytes"] = "1024";
    ASSERT_TRUE(config.Parse("", undersized));
    EXPECT_FALSE(config.Check());
    for (const auto &[name, value] : std::vector<std::pair<std::string, std::string>>{{"inbox_bytes", "0"},
                                                                                      {"timeout_ms", "0"},
                                                                                      {"retry_interval_ms", "0"},
                                                                                      {"max_snapshot_bytes", "0"},
                                                                                      {"chunk_bytes", "4194305"},
                                                                                      {"bytes_per_second", "0"},
                                                                                      {"scan_batch_size", "65537"},
                                                                                      {"scan_workers", "0"},
                                                                                      {"scan_workers", "9"},
                                                                                      {"replay_workers", "0"},
                                                                                      {"replay_workers", "9"}}) {
        auto invalid = settings;
        invalid["kvcm.meta_recovery." + name] = value;
        ASSERT_TRUE(config.Parse("", invalid));
        EXPECT_FALSE(config.Check()) << name;
    }
    settings["kvcm.meta_recovery.enabled"] = "false";
    ASSERT_TRUE(config.Parse("", settings));
    ASSERT_TRUE(config.Check());
    EXPECT_FALSE(config.MetaRecoveryEnabled());
    EXPECT_TRUE(config.MetaReplicationEnabled());
}

TEST_F(ServerConfigTest, NacosRequiresBothBackends) {
    const std::string nacos = "nacos://localhost:8848?group=test&cluster_name=test";
    const std::string redis = "redis://localhost:6379";
    auto valid = [](const std::string &coordination, const std::string &registry) {
        ServerConfig config;
        std::unordered_map<std::string, std::string> options;
        if (!coordination.empty()) {
            options["kvcm.coordination.uri"] = coordination;
        }
        if (!registry.empty()) {
            options["kvcm.registry_storage.uri"] = registry;
        }
        return config.Parse("", options) && config.Check();
    };
    EXPECT_FALSE(valid(nacos, redis));
    EXPECT_FALSE(valid(redis, nacos));
    EXPECT_FALSE(valid(nacos, ""));
    EXPECT_FALSE(valid("", nacos));
    EXPECT_FALSE(valid("file:///tmp/lock", nacos));
    EXPECT_FALSE(valid("memory://", nacos));
    EXPECT_FALSE(valid(nacos, "local://"));
    EXPECT_FALSE(valid("nacos://localhost:8848?group=test", nacos));
    EXPECT_FALSE(valid(nacos, "nacos://localhost:8848?cluster_name=test"));
    EXPECT_FALSE(valid(nacos + "&password=secret", nacos));
    EXPECT_FALSE(valid(nacos, nacos + "&accessKey=key"));
    EXPECT_FALSE(valid("nacos://user@host:8848?group=g&cluster_name=c", nacos));
    EXPECT_TRUE(valid(nacos, nacos + "-registry"));
    EXPECT_TRUE(valid(redis, redis));
    EXPECT_TRUE(valid("file:///tmp/lock", redis));
    EXPECT_TRUE(valid("memory://", ""));
}

TEST_F(ServerConfigTest, ProcessIdentityAndLeaseDefaults) {
    const std::string nacos = "nacos://localhost:8848?group=test&cluster_name=test";
    const std::string redis = "redis://localhost:6379";
    ServerConfig config;
    auto parse = [&](const std::string &uri) {
        return config.Parse("",
                            {{"kvcm.coordination.uri", uri},
                             {"kvcm.registry_storage.uri", uri},
                             {"kvcm.leader_elector.node_id", "node"}}) &&
               config.Check();
    };
    ASSERT_TRUE(parse(nacos));
    EXPECT_EQ("node", config.GetLeaderElectorNodeId());
    ASSERT_TRUE(config.Check());
    EXPECT_EQ("node", config.GetLeaderElectorNodeId());
    ASSERT_TRUE(parse(redis));
    EXPECT_EQ("node", config.GetLeaderElectorNodeId());
    EXPECT_EQ(30000, config.GetLeaderElectorLeaseMs());
    EXPECT_EQ(100, config.GetLeaderElectorLoopIntervalMs());
    ASSERT_TRUE(config.Parse("", {{"kvcm.coordination.uri", redis}, {"kvcm.leader_elector.lease_ms", "10000"}}));
    ASSERT_TRUE(config.Check());
    EXPECT_EQ(10000, config.GetLeaderElectorLeaseMs());
    for (auto uri : {"file:///tmp/lock", "memory://"}) {
        ASSERT_TRUE(config.Parse("", {{"kvcm.coordination.uri", uri}}));
        ASSERT_TRUE(config.Check());
        EXPECT_EQ(30000, config.GetLeaderElectorLeaseMs());
        EXPECT_TRUE(config.GetLeaderElectorNodeId().empty());
    }
}

TEST_F(ServerConfigTest, NacosLease) {
    ServerConfig config;
    std::unordered_map<std::string, std::string> options{
        {"kvcm.coordination.uri", "nacos://localhost:8848?group=test&cluster_name=test"},
        {"kvcm.registry_storage.uri", "nacos://localhost:8848?group=registry&cluster_name=test"}};
    ASSERT_TRUE(config.Parse("", options));
    EXPECT_TRUE(config.Check());
    EXPECT_EQ(30000, config.GetLeaderElectorLeaseMs());
    const std::string key = "kvcm.leader_elector.lease_ms";
    for (int ttl : {-1, 0, 10000, 20000, 29999, 30000, 40000, 86400000, 86400001}) {
        options[key] = std::to_string(ttl);
        ASSERT_TRUE(config.Parse("", options));
        EXPECT_EQ(ttl, config.GetLeaderElectorLeaseMs());
        EXPECT_EQ(ttl >= 30000 && ttl <= 86400000, config.Check()) << ttl;
    }
    options.erase(key);
    options["kvcm.leader_elector.loop_interval_ms"] = "3001";
    ASSERT_TRUE(config.Parse("", options));
    EXPECT_FALSE(config.Check());
    options.erase("kvcm.leader_elector.loop_interval_ms");
    const auto file = GetTestTempRootPath() + "/lease.conf";
    std::ofstream(file) << key << "=10000\nkvcm.coordination.uri=" << options.at("kvcm.coordination.uri")
                        << "\nkvcm.registry_storage.uri=" << options.at("kvcm.registry_storage.uri") << "\n";
    ASSERT_TRUE(config.Parse(file, {}));
    EXPECT_FALSE(config.Check());
    ASSERT_TRUE(config.Parse(file, {{key, "40000"}}));
    EXPECT_TRUE(config.Check());
    EXPECT_EQ(40000, config.GetLeaderElectorLeaseMs());
    {
        ScopedEnv env("kvcm_leader_elector_lease_ms", "0");
        ASSERT_TRUE(config.Parse(file, {{key, "40000"}}));
        EXPECT_FALSE(config.Check());
        EXPECT_EQ(0, config.GetLeaderElectorLeaseMs());
    }
    std::remove(file.c_str());
    ASSERT_TRUE(config.Parse("", options));
    EXPECT_TRUE(config.Check());
    EXPECT_EQ(30000, config.GetLeaderElectorLeaseMs());
    ASSERT_TRUE(config.Parse("", {}));
    EXPECT_TRUE(config.Check());
    EXPECT_EQ(30000, config.GetLeaderElectorLeaseMs());
}

TEST_F(ServerConfigTest, TestSimple) {
    // empty config is valid (registry_storage_uri is optional, falls back to local backend)
    {
        ServerConfig config;
        std::unordered_map<std::string, std::string> environ;
        ASSERT_TRUE(config.Parse("", environ));
        ASSERT_TRUE(config.Check());
        ASSERT_EQ(64, config.GetSchedulePlanExecutorThreadCount());
        ASSERT_EQ(0, config.GetServiceGrpcMaxThreads());
        ASSERT_EQ(0u, config.GetServiceGrpcMemoryQuotaBytes());
        ASSERT_EQ(16u, config.GetSchedulePlanMigrationWorkerBudget());
        ASSERT_EQ(4u, config.GetMetaQueryWorkerCount());
        ASSERT_EQ(256u, config.GetMetaQueryParallelThreshold());
        ASSERT_EQ(128u, config.GetMetaQueryChunkSize());
        ASSERT_EQ(100, config.GetCacheReclaimerKeySamplingSizeTotal());
        ASSERT_EQ(60000, config.GetCacheReclaimerInflightDeleteTimeoutMs());
        EXPECT_EQ(50, config.GetFreeBusyInitialBackoffMs());
        EXPECT_EQ(5000u, config.GetDeleteLimits().max_backoff_ms);
        EXPECT_EQ(1ULL << 30, config.GetFreeBusyRetryMemoryLimitBytes());
        EXPECT_EQ(1ULL << 30, config.GetDeleteLimits().retry_memory_bytes);
        ASSERT_EQ(300000, config.GetCacheReclaimerPendingLocationLimitPerGroupType());
        ASSERT_EQ(2ULL * 1024 * 1024 * 1024 * 1024, config.GetCacheReclaimerPendingBytesLimitPerGroupType());
        ASSERT_EQ(1024, config.GetCacheReclaimerPendingDeleteHandlerLimit());
        ASSERT_EQ(4ULL * 1024 * 1024 * 1024 * 1024, config.GetCacheReclaimerPendingBytesLimit());
        ASSERT_TRUE(config.IsCacheGcEnabled());
        ASSERT_EQ(100, config.GetCacheGcScanIntervalMs());
        ASSERT_EQ(300000, config.GetCacheGcRoundPauseMs());
        ASSERT_EQ(256, config.GetCacheGcScanBatchSize());
        ASSERT_EQ(3600000, config.GetCacheGcOrphanWritingGracePeriodMs());
        ASSERT_EQ(32, config.GetCacheGcMaxInflightDeleteRequests());
        const DeleteLimits defaults;
        EXPECT_EQ(config.GetCacheGcMaxInflightDeleteRequests(),
                  defaults.sources[static_cast<size_t>(DeleteSource::GC)].requests);
        EXPECT_EQ(config.GetCacheReclaimerPendingLocationLimitPerGroupType(),
                  defaults.reclaimer_per_group_type.locations);
        EXPECT_EQ(config.GetCacheReclaimerPendingBytesLimitPerGroupType(), defaults.reclaimer_per_group_type.bytes);
        ASSERT_TRUE(config.IsCacheGcEventReportCleanupEnabled());
        ASSERT_TRUE(config.IsCacheGcEventReportCleanupDuringRecoverEnabled());
        ASSERT_EQ(256, config.GetCacheGcEventReportActionBatchSize());
        ASSERT_FALSE(config.IsKvMetaEnabled());
    }
    // config_file not exist
    {
        ServerConfig config;
        std::unordered_map<std::string, std::string> environ;
        ASSERT_FALSE(config.Parse(GetPrivateTestDataPath() + "not_exist_config_file.conf", environ));
    }
    // from config_file
    {
        ServerConfig config;
        std::unordered_map<std::string, std::string> environ;
        std::string config_file = GetPrivateTestDataPath() + "server_config_simple.conf";
        ASSERT_TRUE(config.Parse(config_file, environ));
        ASSERT_TRUE(config.Check());
        ASSERT_EQ("redis://127.0.0.1:6379?auth=123456", config.GetRegistryStorageUri());
        ASSERT_EQ(6381, config.GetServiceRpcPort());
        ASSERT_EQ(6382, config.GetServiceHttpPort());
        ASSERT_EQ(2, config.GetServiceIoThreadNum());
        ASSERT_EQ(16, config.GetServiceGrpcMaxThreads());
        ASSERT_EQ(134217728u, config.GetServiceGrpcMemoryQuotaBytes());
        ASSERT_EQ("127.0.0.9", config.GetAdvertisedHost());
        ASSERT_TRUE(config.IsEnableDebugService());
    }
    // from environ
    {
        ServerConfig config;
        std::unordered_map<std::string, std::string> environ;
        environ.insert({"kvcm.service.rpc_port", "6381"});
        environ.insert({"kvcm.service.http_port", "6382"});
        ASSERT_TRUE(config.Parse("", environ));
        ASSERT_TRUE(config.Check()); // registry_storage_uri is optional
        environ.insert({"kvcm.registry_storage.uri", "redis://127.0.0.1:6379?auth=123456"});
        ASSERT_TRUE(config.Parse("", environ));
        ASSERT_TRUE(config.Check());
        ASSERT_EQ("redis://127.0.0.1:6379?auth=123456", config.GetRegistryStorageUri());
        ASSERT_EQ(6381, config.GetServiceRpcPort());
        ASSERT_EQ(6382, config.GetServiceHttpPort());
        ASSERT_EQ(0, config.GetServiceIoThreadNum());
        ASSERT_FALSE(config.IsEnableDebugService());
    }
    // from config_file + environ
    {
        ServerConfig config;
        std::string config_file = GetPrivateTestDataPath() + "server_config_simple.conf";
        std::unordered_map<std::string, std::string> environ;
        environ.insert({"kvcm.service.rpc_port", "7381"});
        ScopedEnv env("kvcm.service.http_port", "7382");
        environ.insert({"kvcm.service.io_thread_num", "4"});
        environ.insert({"kvcm.service.grpc_max_threads", "32"});
        environ.insert({"kvcm.service.grpc_memory_quota_bytes", "268435456"});
        environ.insert({"kvcm.logger.log_level", "3"});
        ASSERT_TRUE(config.Parse(config_file, environ));
        ASSERT_TRUE(config.Check());
        ASSERT_EQ("redis://127.0.0.1:6379?auth=123456", config.GetRegistryStorageUri());
        ASSERT_EQ(7381, config.GetServiceRpcPort());
        ASSERT_EQ(7382, config.GetServiceHttpPort());
        ASSERT_EQ(4, config.GetServiceIoThreadNum());
        ASSERT_EQ(32, config.GetServiceGrpcMaxThreads());
        ASSERT_EQ(268435456u, config.GetServiceGrpcMemoryQuotaBytes());
        ASSERT_TRUE(config.IsEnableDebugService());
        ASSERT_EQ(3, config.GetLogLevel());
    }
}

TEST_F(ServerConfigTest, AdvertisedHostPreservesConfigurationAndEnvironmentOverrides) {
    ServerConfig config;
    ASSERT_TRUE(config.Parse("", {}));
    EXPECT_TRUE(config.GetAdvertisedHost().empty());

    const auto config_file = GetPrivateTestDataPath() + "server_config_simple.conf";
    ASSERT_TRUE(config.Parse(config_file, {{"kvcm.service.advertised_host", "127.0.0.2"}}));
    EXPECT_EQ("127.0.0.2", config.GetAdvertisedHost());

    {
        ScopedEnv env("kvcm_service_advertised_host", "127.0.0.3");
        ASSERT_TRUE(config.Parse(config_file, {}));
        EXPECT_EQ("127.0.0.3", config.GetAdvertisedHost());
        ScopedEnv dotted_env("kvcm.service.advertised_host", "127.0.0.4");
        ASSERT_TRUE(config.Parse(config_file, {}));
        EXPECT_EQ("127.0.0.4", config.GetAdvertisedHost());
    }

    ASSERT_TRUE(config.Parse("", {}));
    EXPECT_TRUE(config.GetAdvertisedHost().empty());
    ASSERT_TRUE(config.Parse(config_file, {{"kvcm.service.advertised_host", ""}}));
    EXPECT_TRUE(config.GetAdvertisedHost().empty());
}

TEST_F(ServerConfigTest, AccessLogPayloadModeDefaultsToMetadata) {
    ServerConfig config;
    ASSERT_TRUE(config.Parse("", {}));
    EXPECT_FALSE(config.IncludeAccessLogPayload());

    ASSERT_TRUE(config.Parse("", {{"kvcm.logger.access_log_payload_mode", "full"}}));
    EXPECT_TRUE(config.IncludeAccessLogPayload());

    ASSERT_TRUE(config.Parse("", {}));
    EXPECT_FALSE(config.IncludeAccessLogPayload());

    ASSERT_TRUE(config.Parse("", {{"kvcm.logger.access_log_payload_mode", "metadata"}}));
    EXPECT_FALSE(config.IncludeAccessLogPayload());
    EXPECT_FALSE(config.Parse("", {{"kvcm.logger.access_log_payload_mode", "unknown"}}));
}

TEST_F(ServerConfigTest, AccessLogPayloadModeEnvironmentOverride) {
    ServerConfig config;
    {
        const ScopedEnv env("kvcm_logger_access_log_payload_mode", "full");
        ASSERT_TRUE(config.Parse("", {{"kvcm.logger.access_log_payload_mode", "metadata"}}));
        EXPECT_TRUE(config.IncludeAccessLogPayload());
    }

    const std::string config_file = GetPrivateTestDataPath() + "server_config_simple.conf";
    ASSERT_TRUE(config.Parse(config_file, {}));
    EXPECT_TRUE(config.IncludeAccessLogPayload());

    const ScopedEnv env("kvcm_logger_access_log_payload_mode", "metadata");
    ASSERT_TRUE(config.Parse(config_file, {}));
    EXPECT_FALSE(config.IncludeAccessLogPayload());
}

TEST_F(ServerConfigTest, LegacyFullAccessLogEnvironmentVariables) {
    ServerConfig config;
    {
        const ScopedEnv env("KVCM_REPORT_EVENT_FULL_ACCESS_LOG", "true");
        ASSERT_TRUE(config.Parse("", {}));
        EXPECT_FALSE(config.IncludeAccessLogPayload());
        EXPECT_TRUE(config.IsReportEventFullAccessLogEnabled());
        EXPECT_FALSE(config.IsGetHostCacheStateFullAccessLogEnabled());
    }

    const ScopedEnv env("KVCM_GET_HOST_CACHE_STATE_FULL_ACCESS_LOG", "true");
    ASSERT_TRUE(config.Parse("", {}));
    EXPECT_FALSE(config.IncludeAccessLogPayload());
    EXPECT_FALSE(config.IsReportEventFullAccessLogEnabled());
    EXPECT_TRUE(config.IsGetHostCacheStateFullAccessLogEnabled());
}

TEST_F(ServerConfigTest, ResolveHttpIoThreadCount) {
    ServerConfig config;
    ASSERT_TRUE(config.Parse("", {}));
    EXPECT_EQ(8u, config.ResolveServiceIoThreadNum(8));

    ASSERT_TRUE(config.Parse("", {{"kvcm.service.io_thread_num", "0"}}));
    EXPECT_EQ(8u, config.ResolveServiceIoThreadNum(8));
    EXPECT_EQ(1u, config.ResolveServiceIoThreadNum(0));

    ASSERT_TRUE(config.Parse("", {{"kvcm.service.io_thread_num", "4"}}));
    EXPECT_EQ(4u, config.ResolveServiceIoThreadNum(8));
}

TEST_F(ServerConfigTest, GrpcMaxThreadsValidation) {
    for (const std::string value : {"-1", "0", "2", "64", "2147483647"}) {
        SCOPED_TRACE(value);
        ServerConfig config;
        ASSERT_TRUE(config.Parse("", {{"kvcm.service.grpc_max_threads", value}}));
        EXPECT_TRUE(config.Check());
        EXPECT_EQ(std::stoi(value), config.GetServiceGrpcMaxThreads());
    }
    for (const std::string value :
         {"", "-2", "-2147483649", "2junk", "abc", "2147483648", "4294967296", "18446744073709551616"}) {
        SCOPED_TRACE(value);
        ServerConfig config;
        EXPECT_FALSE(config.Parse("", {{"kvcm.service.grpc_max_threads", value}}));
    }
    ServerConfig config;
    ASSERT_TRUE(config.Parse("", {{"kvcm.service.grpc_max_threads", "1"}}));
    EXPECT_FALSE(config.Check());
    ASSERT_TRUE(config.Parse("", {}));
    EXPECT_EQ(0, config.GetServiceGrpcMaxThreads());
    EXPECT_TRUE(config.Check());
}

TEST_F(ServerConfigTest, GrpcMaxThreadsEnvironmentOverride) {
    ScopedEnv env("kvcm_service_grpc_max_threads", "8");
    ServerConfig config;
    ASSERT_TRUE(config.Parse(GetPrivateTestDataPath() + "server_config_simple.conf",
                             {{"kvcm.service.grpc_max_threads", "32"}}));
    EXPECT_EQ(8, config.GetServiceGrpcMaxThreads());
    EXPECT_TRUE(config.Check());
}

TEST_F(ServerConfigTest, GrpcMaxReceiveMessageBytes) {
    const std::string key = "kvcm.service.grpc_max_receive_message_bytes";
    ServerConfig config;
    ASSERT_TRUE(config.Parse("", {}));
    EXPECT_EQ(64 * 1024 * 1024, config.GetServiceGrpcMaxReceiveMessageBytes());
    for (const char *value : {"1", "2147483647"}) {
        SCOPED_TRACE(value);
        ASSERT_TRUE(config.Parse("", {{key, value}}));
        EXPECT_EQ(std::stoi(value), config.GetServiceGrpcMaxReceiveMessageBytes());
    }
    for (const char *value : {"", "0", "-1", "16MiB", "2147483648"}) {
        SCOPED_TRACE(value);
        EXPECT_FALSE(config.Parse("", {{key, value}}));
    }
    {
        ScopedEnv env("kvcm_service_grpc_max_receive_message_bytes", "33554432");
        ASSERT_TRUE(config.Parse("", {{key, "1048576"}}));
        EXPECT_EQ(32 * 1024 * 1024, config.GetServiceGrpcMaxReceiveMessageBytes());
    }
    ASSERT_TRUE(config.Parse("", {}));
    EXPECT_EQ(64 * 1024 * 1024, config.GetServiceGrpcMaxReceiveMessageBytes());
}

TEST_F(ServerConfigTest, GrpcMemoryQuotaValidation) {
    for (const std::string value : {"0", "1", "134217728", "4294967296", "9223372036854775807"}) {
        SCOPED_TRACE(value);
        ServerConfig config;
        ASSERT_TRUE(config.Parse("", {{"kvcm.service.grpc_memory_quota_bytes", value}}));
        EXPECT_TRUE(config.Check());
        EXPECT_EQ(std::stoull(value), config.GetServiceGrpcMemoryQuotaBytes());
    }
    for (const std::string value : {"",
                                    "-1",
                                    "-18446744073709551615",
                                    "+1",
                                    "1junk",
                                    "128MiB",
                                    "1.5",
                                    "abc",
                                    "9223372036854775808",
                                    "18446744073709551615",
                                    "18446744073709551616"}) {
        SCOPED_TRACE(value);
        ServerConfig config;
        EXPECT_FALSE(config.Parse("", {{"kvcm.service.grpc_memory_quota_bytes", value}}));
    }
    ServerConfig config;
    ASSERT_TRUE(config.Parse("", {{"kvcm.service.grpc_memory_quota_bytes", "134217728"}}));
    ASSERT_TRUE(config.Parse("", {}));
    EXPECT_EQ(0u, config.GetServiceGrpcMemoryQuotaBytes());
    EXPECT_TRUE(config.Check());
}

TEST_F(ServerConfigTest, GrpcMemoryQuotaEnvironmentOverride) {
    ScopedEnv env("kvcm_service_grpc_memory_quota_bytes", "67108864");
    ServerConfig config;
    ASSERT_TRUE(config.Parse(GetPrivateTestDataPath() + "server_config_simple.conf",
                             {{"kvcm.service.grpc_memory_quota_bytes", "268435456"}}));
    EXPECT_EQ(67108864u, config.GetServiceGrpcMemoryQuotaBytes());
    EXPECT_TRUE(config.Check());
}

TEST_F(ServerConfigTest, HttpReportEventBodyBudgetValidation) {
    const std::string key = "kvcm.service.http_report_event_body_budget_bytes";
    ServerConfig config;
    ASSERT_TRUE(config.Parse("", {}));
    EXPECT_EQ(0u, config.GetHttpReportEventBodyBudgetBytes());
    ASSERT_TRUE(config.Parse("", {{key, "1073741824"}}));
    EXPECT_EQ(1073741824u, config.GetHttpReportEventBodyBudgetBytes());
    for (const char *value : {"", "-1", "+1", "1GiB", "1073741825", "4294967296"}) {
        SCOPED_TRACE(value);
        EXPECT_FALSE(config.Parse("", {{key, value}}));
    }
    ASSERT_TRUE(config.Parse("", {}));
    EXPECT_EQ(0u, config.GetHttpReportEventBodyBudgetBytes());
    ScopedEnv env("kvcm_service_http_report_event_body_budget_bytes", "268435456");
    ASSERT_TRUE(config.Parse("", {{key, "134217728"}}));
    EXPECT_EQ(268435456u, config.GetHttpReportEventBodyBudgetBytes());
}

TEST_F(ServerConfigTest, GrpcCompletionQueueThreads) {
    ServerConfig config;
    ASSERT_TRUE(config.Parse("", {}));
    EXPECT_EQ(0u, config.GetServiceGrpcCqThreadNum());
    EXPECT_EQ(2u, config.ResolveServiceGrpcCqThreadNum(0));
    EXPECT_EQ(2u, config.ResolveServiceGrpcCqThreadNum(1));
    EXPECT_EQ(2u, config.ResolveServiceGrpcCqThreadNum(7));
    EXPECT_EQ(2u, config.ResolveServiceGrpcCqThreadNum(8));
    EXPECT_EQ(2u, config.ResolveServiceGrpcCqThreadNum(11));
    EXPECT_EQ(3u, config.ResolveServiceGrpcCqThreadNum(12));
    EXPECT_EQ(4u, config.ResolveServiceGrpcCqThreadNum(16));
    EXPECT_EQ(8u, config.ResolveServiceGrpcCqThreadNum(32));
    EXPECT_EQ(16u, config.ResolveServiceGrpcCqThreadNum(64));
    EXPECT_EQ(31u, config.ResolveServiceGrpcCqThreadNum(127));
    EXPECT_EQ(32u, config.ResolveServiceGrpcCqThreadNum(128));
    EXPECT_EQ(32u, config.ResolveServiceGrpcCqThreadNum(131));
    EXPECT_EQ(32u, config.ResolveServiceGrpcCqThreadNum(256));
    ASSERT_TRUE(config.Parse("", {{"kvcm.service.grpc_cq_thread_num", "4"}}));
    EXPECT_EQ(4u, config.GetServiceGrpcCqThreadNum());
    EXPECT_EQ(4u, config.ResolveServiceGrpcCqThreadNum(32));
    ASSERT_TRUE(config.Parse("", {{"kvcm.service.grpc_cq_thread_num", "48"}}));
    EXPECT_EQ(48u, config.GetServiceGrpcCqThreadNum());
    EXPECT_EQ(48u, config.ResolveServiceGrpcCqThreadNum(8));
    ASSERT_TRUE(config.Parse("", {{"kvcm.service.grpc_cq_thread_num", "0"}}));
    EXPECT_EQ(0u, config.GetServiceGrpcCqThreadNum());
    EXPECT_EQ(8u, config.ResolveServiceGrpcCqThreadNum(32));
    ASSERT_TRUE(config.Parse("", {}));
    EXPECT_EQ(0u, config.GetServiceGrpcCqThreadNum());
    for (const auto *value : {"-1", "12x", "", "4294967296"}) {
        EXPECT_FALSE(config.Parse("", {{"kvcm.service.grpc_cq_thread_num", value}}));
    }
    {
        ScopedEnv env("kvcm_service_grpc_cq_thread_num", "3");
        ASSERT_TRUE(config.Parse("", {}));
        EXPECT_EQ(3u, config.GetServiceGrpcCqThreadNum());
        EXPECT_EQ(3u, config.ResolveServiceGrpcCqThreadNum(32));
    }
    {
        ScopedEnv env("kvcm_service_grpc_cq_thread_num", "0");
        ASSERT_TRUE(config.Parse("", {{"kvcm.service.grpc_cq_thread_num", "8"}}));
        EXPECT_EQ(0u, config.GetServiceGrpcCqThreadNum());
        EXPECT_EQ(8u, config.ResolveServiceGrpcCqThreadNum(32));
    }
}

TEST_F(ServerConfigTest, WriteLocationManagerShardConfig) {
    ServerConfig config;
    ASSERT_TRUE(config.Parse("", {}));
    EXPECT_TRUE(config.Check());
    EXPECT_EQ(128u, config.GetWriteLocationManagerSessionShardCount());
    EXPECT_EQ(512u, config.GetWriteLocationManagerLocationShardCount());

    ASSERT_TRUE(config.Parse("",
                             {{"kvcm.write_location_manager.session_shard_count", "64"},
                              {"kvcm.write_location_manager.location_shard_count", "256"}}));
    EXPECT_TRUE(config.Check());
    EXPECT_EQ(64u, config.GetWriteLocationManagerSessionShardCount());
    EXPECT_EQ(256u, config.GetWriteLocationManagerLocationShardCount());

    // Non-power-of-2 and boundary values [1, 4096] are accepted.
    ASSERT_TRUE(config.Parse("",
                             {{"kvcm.write_location_manager.session_shard_count", "37"},
                              {"kvcm.write_location_manager.location_shard_count", "100"}}));
    EXPECT_TRUE(config.Check());
    EXPECT_EQ(37u, config.GetWriteLocationManagerSessionShardCount());
    EXPECT_EQ(100u, config.GetWriteLocationManagerLocationShardCount());

    ASSERT_TRUE(config.Parse("",
                             {{"kvcm.write_location_manager.session_shard_count", "1"},
                              {"kvcm.write_location_manager.location_shard_count", "4096"}}));
    EXPECT_TRUE(config.Check());
    EXPECT_EQ(1u, config.GetWriteLocationManagerSessionShardCount());
    EXPECT_EQ(4096u, config.GetWriteLocationManagerLocationShardCount());

    for (const char *key :
         {"kvcm.write_location_manager.session_shard_count", "kvcm.write_location_manager.location_shard_count"}) {
        for (const char *invalid : {"0", "-1", "+64", "12x", "", "4097", "4294967296"}) {
            SCOPED_TRACE(std::string(key) + "=" + invalid);
            EXPECT_FALSE(config.Parse("", {{key, invalid}}));
            EXPECT_EQ(128u, config.GetWriteLocationManagerSessionShardCount());
            EXPECT_EQ(512u, config.GetWriteLocationManagerLocationShardCount());
        }
    }

    ScopedEnv env_session("kvcm_write_location_manager_session_shard_count", "256");
    ScopedEnv env_location("kvcm_write_location_manager_location_shard_count", "1024");
    ASSERT_TRUE(config.Parse("",
                             {{"kvcm.write_location_manager.session_shard_count", "32"},
                              {"kvcm.write_location_manager.location_shard_count", "64"}}));
    EXPECT_TRUE(config.Check());
    EXPECT_EQ(256u, config.GetWriteLocationManagerSessionShardCount());
    EXPECT_EQ(1024u, config.GetWriteLocationManagerLocationShardCount());
}

TEST_F(ServerConfigTest, ServiceRequestExecutorConfig) {
    ServerConfig config;
    ASSERT_TRUE(config.Parse("", {}));
    EXPECT_EQ(0u, config.GetServiceWorkerThreadNum());
    EXPECT_EQ(96u, config.ResolveServiceWorkerThreadNum(64));
    EXPECT_EQ(2u, config.ResolveServiceWorkerThreadNum(0));
    ASSERT_TRUE(config.Parse("", {{"kvcm.service.grpc_max_threads", "8"}}));
    EXPECT_EQ(96u, config.ResolveServiceWorkerThreadNum(64));
    EXPECT_EQ(2048u, config.GetServiceWorkerQueueCapacity());
    EXPECT_EQ("discard_pending", config.GetServiceWorkerShutdownMode());
    ASSERT_TRUE(config.Parse("",
                             {{"kvcm.service.worker_thread_num", "32"},
                              {"kvcm.service.grpc_max_threads", "8"},
                              {"kvcm.service.worker_queue_capacity", "1000"},
                              {"kvcm.service.worker_shutdown_mode", "drain"}}));
    EXPECT_TRUE(config.Check());
    EXPECT_EQ(32u, config.GetServiceWorkerThreadNum());
    EXPECT_EQ(32u, config.ResolveServiceWorkerThreadNum(64));
    EXPECT_EQ(1000u, config.GetServiceWorkerQueueCapacity());
    EXPECT_EQ("drain", config.GetServiceWorkerShutdownMode());
    ASSERT_TRUE(config.Parse("", {}));
    EXPECT_EQ(0u, config.GetServiceWorkerThreadNum());
    EXPECT_EQ(2048u, config.GetServiceWorkerQueueCapacity());
    EXPECT_EQ("discard_pending", config.GetServiceWorkerShutdownMode());
    for (const auto *key : {"kvcm.service.worker_thread_num", "kvcm.service.worker_queue_capacity"}) {
        for (const auto *value : {"-1", "12x", "", "4294967296"}) {
            EXPECT_FALSE(config.Parse("", {{key, value}})) << key << "=" << value;
        }
    }
    EXPECT_FALSE(config.Parse("", {{"kvcm.service.worker_shutdown_mode", "unknown"}}));
    ASSERT_TRUE(config.Parse("", {{"kvcm.service.worker_queue_capacity", "0"}}));
    EXPECT_EQ(0u, config.GetServiceWorkerQueueCapacity());
    {
        ScopedEnv capacity("kvcm_service_worker_queue_capacity", "37");
        ASSERT_TRUE(config.Parse("", {{"kvcm.service.worker_queue_capacity", "9"}}));
        EXPECT_EQ(37u, config.GetServiceWorkerQueueCapacity());
    }
}

TEST_F(ServerConfigTest, WorkerBudgetAndFastPathRatio) {
    ServerConfig config;
    const char *workers = "kvcm.service.worker_thread_num";
    const char *ratio = "kvcm.service.fast_path_ratio";
    const char *capacity = "kvcm.service.fast_path_worker_queue_capacity";
    ASSERT_TRUE(config.Parse("", {}));
    ASSERT_TRUE(config.Check());
    EXPECT_EQ(48u, config.ResolveServiceWorkerThreadNum(32));
    EXPECT_EQ(8u, config.ResolveFastPathWorkerThreadNum(40));
    EXPECT_EQ(10u, config.ResolveFastPathWorkerThreadNum(48));
    EXPECT_EQ(20u, config.ResolveFastPathWorkerThreadNum(96));
    EXPECT_EQ(9u, config.ResolveFastPathWorkerThreadNum(41));
    EXPECT_EQ(1u, config.ResolveFastPathWorkerThreadNum(2));
    EXPECT_EQ(4u, config.ResolveServiceWorkerThreadNum(2.5));
    EXPECT_EQ(6u, config.ResolveServiceWorkerThreadNum(3.5));
    EXPECT_EQ(2u, config.ResolveServiceWorkerThreadNum(0.25));
    EXPECT_EQ(64u, config.GetFastPathWorkerQueueCapacity());
    ASSERT_TRUE(config.Parse("", {{workers, "0"}, {"kvcm.service.grpc_max_threads", "8"}}));
    EXPECT_EQ(48u, config.ResolveServiceWorkerThreadNum(32));
    ASSERT_TRUE(config.Parse("", {{workers, "1"}, {capacity, "0"}}));
    ASSERT_TRUE(config.Check());
    EXPECT_EQ(1u, config.ResolveServiceWorkerThreadNum(32));
    EXPECT_EQ(0u, config.ResolveFastPathWorkerThreadNum(1));
    ASSERT_TRUE(config.Parse("", {{workers, "4"}, {ratio, "0.99"}, {capacity, "7"}}));
    EXPECT_EQ(3u, config.ResolveFastPathWorkerThreadNum(4));
    EXPECT_EQ(7u, config.GetFastPathWorkerQueueCapacity());
    ASSERT_TRUE(config.Parse("", {{ratio, "0.25"}}));
    EXPECT_EQ(10u, config.ResolveFastPathWorkerThreadNum(40));
    ASSERT_TRUE(config.Parse("", {{ratio, "0.14"}}));
    EXPECT_EQ(7u, config.ResolveFastPathWorkerThreadNum(50));
    ASSERT_TRUE(config.Parse("", {{ratio, "0.14000000000000004"}}));
    EXPECT_EQ(8u, config.ResolveFastPathWorkerThreadNum(50));
    ASSERT_TRUE(config.Parse("", {{ratio, "0"}, {capacity, "0"}}));
    EXPECT_TRUE(config.Check());
    EXPECT_EQ(0u, config.ResolveFastPathWorkerThreadNum(40));
    ASSERT_TRUE(config.Parse("", {{capacity, "0"}}));
    EXPECT_EQ(8u, config.ResolveFastPathWorkerThreadNum(40));
    EXPECT_FALSE(config.Check());
    for (const auto *value : {"-1", "1", "1.1", "0.2x", "0,25", "", "nan", "inf", "1e999"}) {
        EXPECT_FALSE(config.Parse("", {{ratio, value}})) << value;
    }
    for (const auto *value : {"-1", "12x", "", "4294967296"}) {
        EXPECT_FALSE(config.Parse("", {{capacity, value}})) << value;
    }
    EXPECT_FALSE(config.Parse("", {{"kvcm.service.fast_path_worker_thread_num", "1"}}));
    ScopedEnv override_ratio("kvcm_service_fast_path_ratio", "0.5");
    ASSERT_TRUE(config.Parse("", {{ratio, "0.2"}}));
    EXPECT_EQ(3u, config.ResolveFastPathWorkerThreadNum(5));
}

TEST_F(ServerConfigTest, WorkerCpuQuotaHonorsAffinityAncestorsAndFractionalLimits) {
    namespace fs = std::filesystem;
    const auto root = fs::path(testing::TempDir()) / "worker-quota";
    fs::create_directories(root / "proc/self");
    fs::create_directories(root / "cg/pod/child");
    std::ofstream(root / "proc/self/mountinfo") << "1 2 0:3 / /cg rw - cgroup2 none rw\n"
                                                << "2 3 0:4 /pod /cpu\\040legacy rw - cgroup cpu rw,cpu,cpuacct";
    std::ofstream(root / "cg/cpu.max") << "max 100000";
    std::ofstream(root / "cg/pod/cpu.max") << "3200000 100000";
    std::ofstream(root / "cg/pod/child/cpu.max") << "max 100000";
    auto limit = [&](double allowed, const char *groups) {
        std::ofstream(root / "proc/self/cgroup") << groups;
        return CpuUtil::LimitByQuota(allowed, root);
    };
    EXPECT_EQ(32, limit(128, "0::/pod/child"));
    EXPECT_EQ(8, limit(8, "0::/pod/child"));
    EXPECT_EQ(128, limit(128, "0::/"));
    std::ofstream(root / "cg/pod/child/cpu.max") << "250000 100000";
    EXPECT_EQ(2.5, limit(128, "0::/pod/child"));

    // Hybrid host with a v1 CPU controller mounted at a subtree with an escaped space.
    fs::create_directories(root / "cpu legacy/child");
    std::ofstream(root / "cpu legacy/child/cpu.cfs_quota_us") << "150000";
    std::ofstream(root / "cpu legacy/child/cpu.cfs_period_us") << "100000";
    EXPECT_EQ(1.5, limit(128, "0::/pod/child\n4:cpu,cpuacct:/pod/child"));
    std::ofstream(root / "cpu legacy/child/cpu.cfs_quota_us") << "-1";
    EXPECT_EQ(8, limit(8, "0::/pod/child\n4:cpu,cpuacct:/pod/child"));
    EXPECT_EQ(8, limit(8, "malformed"));

    std::ofstream(root / "proc/self/mountinfo") << "1 2 0:3 /pod /cg rw - cgroup2 none rw";
    fs::create_directories(root / "cg/worker");
    std::ofstream(root / "cg/worker/cpu.max") << "150000 100000";
    EXPECT_EQ(1.5, limit(128, "0::/pod/worker"));
    EXPECT_EQ(128, limit(128, "0::/pod2/worker"));
    std::ofstream(root / "cg/cpu.max") << "100000 100000";
    EXPECT_EQ(1, limit(128, "0::/pod/worker"));
    fs::remove_all(root);
}

TEST_F(ServerConfigTest, MetricsEnvTagsResolveAtStartup) {
    ScopedEnv workspace("KVCM_TEST_METRICS_WORKSPACE", " workspace_a ");
    ScopedEnv deployment("KVCM_TEST_METRICS_DEPLOYMENT", "deployment_a");
    ScopedEnv empty("KVCM_TEST_METRICS_EMPTY", "");
    ScopedEnv whitespace("KVCM_TEST_METRICS_WHITESPACE", " \t ");
    const std::string mappings = " workspace = KVCM_TEST_METRICS_WORKSPACE , "
                                 "deployment_name=KVCM_TEST_METRICS_DEPLOYMENT,"
                                 "whitespace=KVCM_TEST_METRICS_WHITESPACE,"
                                 "empty=KVCM_TEST_METRICS_EMPTY,missing=KVCM_TEST_METRICS_UNSET";
    for (const auto &type : {"local", "logging", "dummy"}) {
        ServerConfig config;
        ASSERT_TRUE(
            config.Parse("", {{"kvcm.metrics.env_tag_mappings", mappings}, {"kvcm.metrics.reporter_type", type}}));
        ASSERT_TRUE(config.Check());
        EXPECT_EQ(
            (MetricsTags{{"workspace", " workspace_a "}, {"deployment_name", "deployment_a"}, {"whitespace", " \t "}}),
            config.metrics_common_tags());
    }

    ServerConfig config;
    ASSERT_TRUE(config.Parse("", {{"kvcm.metrics.env_tag_mappings", mappings}}));
    setenv("KVCM_TEST_METRICS_DEPLOYMENT", "deployment_b", 1);
    ASSERT_TRUE(config.Check());
    EXPECT_EQ("deployment_a", config.metrics_common_tags().at("deployment_name"));
    // Parsing a fresh configuration must not retain tags from an earlier one.
    ASSERT_TRUE(config.Parse("", {}));
    EXPECT_TRUE(config.metrics_common_tags().empty());
    EXPECT_TRUE(config.prometheus_common_tags().empty());
    ASSERT_TRUE(config.Parse("", {{"kvcm.metrics.env_tag_mappings", ""}}));
    EXPECT_TRUE(config.metrics_common_tags().empty());
    EXPECT_TRUE(config.prometheus_common_tags().empty());
}

TEST_F(ServerConfigTest, MetricsEnvTagCollisionsKeepRawTagsAndReportEffectiveLabels) {
    ScopedEnv first("KVCM_TEST_METRICS_FIRST", "first_value");
    ScopedEnv second("KVCM_TEST_METRICS_SECOND", "second_value");
    ScopedEnv empty("KVCM_TEST_METRICS_EMPTY", "");
    ServerConfig config;
    testing::internal::CaptureStderr();
    const auto parsed = config.Parse(
        "",
        {{"kvcm.metrics.env_tag_mappings",
          "host.name=KVCM_TEST_METRICS_FIRST,host-name=KVCM_TEST_METRICS_SECOND,host_name=KVCM_TEST_METRICS_EMPTY"}});
    const auto errors = testing::internal::GetCapturedStderr();
    ASSERT_TRUE(parsed);
    EXPECT_EQ((MetricsTags{{"host.name", "first_value"}, {"host-name", "second_value"}}), config.metrics_common_tags());
    EXPECT_EQ((MetricsTags{{"host_name", "first_value"}}), config.prometheus_common_tags());
    EXPECT_NE(std::string::npos, errors.find("ERROR:"));
    EXPECT_NE(std::string::npos, errors.find("[host.name] normalizes to duplicate label [host_name]"));
    EXPECT_NE(std::string::npos, errors.find("overwriting value \"second_value\" with \"first_value\""));

    testing::internal::CaptureStderr();
    const auto disabled = config.Parse(
        "",
        {{"kvcm.metrics.enable_prometheus", "false"},
         {"kvcm.metrics.env_tag_mappings", "host.name=KVCM_TEST_METRICS_FIRST,host-name=KVCM_TEST_METRICS_SECOND"}});
    const auto disabled_errors = testing::internal::GetCapturedStderr();
    ASSERT_TRUE(disabled);
    EXPECT_EQ(2, config.metrics_common_tags().size());
    EXPECT_TRUE(config.prometheus_common_tags().empty());
    EXPECT_TRUE(disabled_errors.empty());
}

TEST_F(ServerConfigTest, MetricsEnvTagsUseExistingEnvironmentPrecedence) {
    ScopedEnv workspace("KVCM_TEST_METRICS_WORKSPACE", "workspace_a");
    ScopedEnv underscore("kvcm_metrics_env_tag_mappings", "workspace=KVCM_TEST_METRICS_WORKSPACE");
    ServerConfig config;
    ASSERT_TRUE(config.Parse("", {{"kvcm.metrics.env_tag_mappings", "other=KVCM_TEST_METRICS_WORKSPACE"}}));
    EXPECT_EQ((MetricsTags{{"workspace", "workspace_a"}}), config.metrics_common_tags());
    ScopedEnv dotted("kvcm.metrics.env_tag_mappings", "deployment=KVCM_TEST_METRICS_WORKSPACE");
    ASSERT_TRUE(config.Parse("", {}));
    EXPECT_EQ((MetricsTags{{"deployment", "workspace_a"}}), config.metrics_common_tags());
}

TEST_F(ServerConfigTest, MetricsEnvTagsRejectMalformedAndDuplicateMappings) {
    for (const auto &mappings : {"workspace",
                                 "=ENV",
                                 "workspace=",
                                 "workspace=ENV=OTHER",
                                 "workspace=ENV,workspace=OTHER",
                                 "workspace=ENV,",
                                 ",workspace=ENV",
                                 "workspace=ENV,,deployment=OTHER",
                                 "workspace=ENV, =OTHER"}) {
        ServerConfig config;
        EXPECT_FALSE(config.Parse("", {{"kvcm.metrics.env_tag_mappings", mappings}})) << mappings;
        EXPECT_TRUE(config.metrics_common_tags().empty());
    }
}

TEST_F(ServerConfigTest, MetricsPrefixResolvesWithBackendOverridePrecedence) {
    ServerConfig config;
    ASSERT_TRUE(config.Parse("", {}));
    EXPECT_TRUE(config.metrics_prefix().empty());
    EXPECT_EQ("kvcm", config.prometheus_prefix());

    // Unified prefix applies to metrics_prefix() and Prometheus when no override is set.
    ASSERT_TRUE(config.Parse("", {{"kvcm.metrics.prefix", "kvs_master"}}));
    EXPECT_EQ("kvs_master", config.metrics_prefix());
    EXPECT_EQ("kvs_master", config.prometheus_prefix());

    // Explicit prometheus_prefix takes precedence over unified prefix.
    ASSERT_TRUE(
        config.Parse("", {{"kvcm.metrics.prefix", "kvs_master"}, {"kvcm.metrics.prometheus_prefix", "custom_prom"}}));
    EXPECT_EQ("kvs_master", config.metrics_prefix());
    EXPECT_EQ("custom_prom", config.prometheus_prefix());

    // Explicit prometheus_prefix="kvcm" still overrides unified prefix.
    ASSERT_TRUE(config.Parse("", {{"kvcm.metrics.prefix", "kvs_master"}, {"kvcm.metrics.prometheus_prefix", "kvcm"}}));
    EXPECT_EQ("kvs_master", config.metrics_prefix());
    EXPECT_EQ("kvcm", config.prometheus_prefix());

    // Empty unified prefix falls back to default "kvcm" for Prometheus.
    ASSERT_TRUE(config.Parse("", {{"kvcm.metrics.prefix", ""}}));
    EXPECT_TRUE(config.metrics_prefix().empty());
    EXPECT_EQ("kvcm", config.prometheus_prefix());

    // Clearing a file-level prometheus_prefix override falls back to unified prefix.
    const std::string config_file = GetPrivateTestRuntimeDataPath() + "/metrics_prefix_override.conf";
    {
        std::ofstream out(config_file);
        ASSERT_TRUE(out.is_open());
        out << "kvcm.metrics.prefix=from_file\n";
        out << "kvcm.metrics.prometheus_prefix=file_prom\n";
    }
    ASSERT_TRUE(config.Parse(config_file, {}));
    EXPECT_EQ("from_file", config.metrics_prefix());
    EXPECT_EQ("file_prom", config.prometheus_prefix());

    ASSERT_TRUE(config.Parse(config_file, {{"kvcm.metrics.prometheus_prefix", ""}}));
    EXPECT_EQ("from_file", config.metrics_prefix());
    EXPECT_EQ("from_file", config.prometheus_prefix());

    // Re-parsing without prefix must not retain state from earlier Parse calls.
    ASSERT_TRUE(config.Parse("", {}));
    EXPECT_TRUE(config.metrics_prefix().empty());
    EXPECT_EQ("kvcm", config.prometheus_prefix());
}

TEST_F(ServerConfigTest, MetricsPrefixUsesEnvironmentPrecedence) {
    ServerConfig config;
    {
        ScopedEnv underscore("kvcm_metrics_prefix", "kvs_master");
        ASSERT_TRUE(config.Parse("", {{"kvcm.metrics.prefix", "from_arg"}}));
        EXPECT_EQ("kvs_master", config.metrics_prefix());
        EXPECT_EQ("kvs_master", config.prometheus_prefix());

        // Backend-specific env overrides Prometheus while keeping unified prefix for reporters.
        ScopedEnv prom_override("kvcm_metrics_prometheus_prefix", "prom_only");
        ASSERT_TRUE(config.Parse("", {}));
        EXPECT_EQ("kvs_master", config.metrics_prefix());
        EXPECT_EQ("prom_only", config.prometheus_prefix());
    }
    {
        ScopedEnv underscore("kvcm_metrics_prefix", "from_underscore");
        ScopedEnv dotted("kvcm.metrics.prefix", "from_dotted");
        ASSERT_TRUE(config.Parse("", {}));
        EXPECT_EQ("from_dotted", config.metrics_prefix());
        EXPECT_EQ("from_dotted", config.prometheus_prefix());
    }
}

TEST_F(ServerConfigTest, TestReclaimParallelism) {
    ServerConfig defaults;
    ASSERT_TRUE(defaults.Parse("", {}));
    EXPECT_EQ(4u, defaults.GetCacheReclaimerCronThreadCount());
    EXPECT_EQ(32u, defaults.GetCacheReclaimerWorkerSize());
    ServerConfig configured;
    ASSERT_TRUE(configured.Parse(
        "", {{"kvcm.cache_reclaimer.cron_thread_count", "1"}, {"kvcm.cache_reclaimer.worker_size", "16"}}));
    EXPECT_EQ(1u, configured.GetCacheReclaimerCronThreadCount());
    EXPECT_EQ(16u, configured.GetCacheReclaimerWorkerSize());
    for (const auto &value : {"0", "-1", "1.5", "33", "2x", "18446744073709551616"}) {
        ServerConfig invalid;
        EXPECT_FALSE(invalid.Parse("", {{"kvcm.cache_reclaimer.cron_thread_count", value}}));
    }
}

TEST_F(ServerConfigTest, TestGroupLruLimits) {
    ServerConfig defaults;
    ASSERT_TRUE(defaults.Parse("", {}));
    EXPECT_EQ(65536, defaults.GetCacheReclaimerGroupLruMaxSamplingSize());
    EXPECT_EQ(128, defaults.GetCacheReclaimerGroupLruMaxDeleteRequestsPerRound());
    EXPECT_EQ(4, defaults.GetCacheReclaimerGroupLruMinSamplingRatio());
    EXPECT_EQ(125, defaults.GetCacheReclaimerGroupLruRecoverSamplingRatioPct());
    EXPECT_EQ(250, defaults.GetCacheReclaimerRecoverKeySamplingSizePerTask());
    EXPECT_EQ(100, defaults.GetCacheReclaimerKeySamplingSizeTotal());
    EXPECT_EQ(1000, defaults.GetCacheReclaimerKeySamplingSizePerTask());
    EXPECT_EQ(1000, defaults.GetCacheReclaimerDelBatchSize());
    ServerConfig configured;
    ASSERT_TRUE(configured.Parse("",
                                 {{"kvcm.cache_reclaimer.group_lru_max_sampling_size", "131072"},
                                  {"kvcm.cache_reclaimer.group_lru_max_delete_requests_per_round", "256"},
                                  {"kvcm.cache_reclaimer.group_lru_min_sampling_ratio", "5"},
                                  {"kvcm.cache_reclaimer.group_lru_recover_sampling_ratio_pct", "150"},
                                  {"kvcm.cache_reclaimer.recover_key_sampling_size_per_task", "128"}}));
    ASSERT_TRUE(configured.Check());
    EXPECT_EQ(131072, configured.GetCacheReclaimerGroupLruMaxSamplingSize());
    EXPECT_EQ(256, configured.GetCacheReclaimerGroupLruMaxDeleteRequestsPerRound());
    EXPECT_EQ(5, configured.GetCacheReclaimerGroupLruMinSamplingRatio());
    EXPECT_EQ(150, configured.GetCacheReclaimerGroupLruRecoverSamplingRatioPct());
    EXPECT_EQ(128, configured.GetCacheReclaimerRecoverKeySamplingSizePerTask());
    ServerConfig disabled_recovery_caps;
    ASSERT_TRUE(disabled_recovery_caps.Parse("",
                                             {{"kvcm.cache_reclaimer.group_lru_recover_sampling_ratio_pct", "0"},
                                              {"kvcm.cache_reclaimer.recover_key_sampling_size_per_task", "0"}}));
    ASSERT_TRUE(disabled_recovery_caps.Check());
    EXPECT_EQ(0, disabled_recovery_caps.GetCacheReclaimerGroupLruRecoverSamplingRatioPct());
    EXPECT_EQ(0, disabled_recovery_caps.GetCacheReclaimerRecoverKeySamplingSizePerTask());
    for (const auto &key : {"kvcm.cache_reclaimer.group_lru_max_sampling_size",
                            "kvcm.cache_reclaimer.group_lru_max_delete_requests_per_round",
                            "kvcm.cache_reclaimer.group_lru_min_sampling_ratio"}) {
        for (const auto &value : {"0", "-1", "", "1.5", "100x", "18446744073709551616"}) {
            ServerConfig invalid;
            EXPECT_FALSE(invalid.Parse("", {{key, value}})) << key << "=" << value;
        }
    }
    for (const auto &value : {"1", "99", "-1", "", "1.25", "125x", "18446744073709551616"}) {
        ServerConfig invalid;
        EXPECT_FALSE(invalid.Parse("", {{"kvcm.cache_reclaimer.group_lru_recover_sampling_ratio_pct", value}}))
            << value;
    }
    for (const auto &value : {"-1", "", "1.5", "250x", "18446744073709551616"}) {
        ServerConfig invalid;
        EXPECT_FALSE(invalid.Parse("", {{"kvcm.cache_reclaimer.recover_key_sampling_size_per_task", value}})) << value;
    }
}

TEST_F(ServerConfigTest, TestKvMetaIsOptInOnPrimaryRpcListener) {
    ServerConfig config;
    ASSERT_TRUE(config.Parse("", {{"kvcm.kv_meta.enabled", "true"}}));
    EXPECT_TRUE(config.Check());
    EXPECT_TRUE(config.IsKvMetaEnabled());

    ASSERT_TRUE(config.Parse("", {}));
    EXPECT_TRUE(config.Check());
    EXPECT_FALSE(config.IsKvMetaEnabled());

    for (const auto *value : {"", "TRUE", "1", "yes", "falsex"}) {
        ServerConfig invalid;
        EXPECT_FALSE(invalid.Parse("", {{"kvcm.kv_meta.enabled", value}})) << value;
    }

    ASSERT_TRUE(config.Parse("", {{"kvcm.kv_meta.enabled", "false"}}));
    EXPECT_TRUE(config.Check());
    EXPECT_FALSE(config.IsKvMetaEnabled());
}

TEST_F(ServerConfigTest, TestMetricsReporterType) {
    {
        ServerConfig config;
        EXPECT_EQ("local", config.metrics_reporter_type());
    }
    {
        ServerConfig config;
        std::unordered_map<std::string, std::string> environ;
        ASSERT_TRUE(config.Parse("", environ));
        EXPECT_TRUE(config.Check());
        EXPECT_EQ("local", config.metrics_reporter_type());
    }
    for (const auto &type : {"", "local", "logging"}) {
        ServerConfig config;
        std::unordered_map<std::string, std::string> environ{{"kvcm.metrics.reporter_type", type}};
        ASSERT_TRUE(config.Parse("", environ));
        EXPECT_TRUE(config.Check()) << "type: " << type;
        EXPECT_EQ(type, config.metrics_reporter_type());
    }
    {
        ServerConfig config;
        std::unordered_map<std::string, std::string> environ{{"kvcm.metrics.reporter_type", "logging"}};
        ASSERT_TRUE(config.Parse("", environ));
        EXPECT_EQ("logging", config.metrics_reporter_type());
        ASSERT_TRUE(config.Parse("", {}));
        EXPECT_EQ("local", config.metrics_reporter_type());
    }
    {
        ServerConfig config;
        std::unordered_map<std::string, std::string> environ{{"kvcm.metrics.reporter_type", "unknown"}};
        ASSERT_TRUE(config.Parse("", environ));
        EXPECT_FALSE(config.Check());
    }
}

TEST_F(ServerConfigTest, TestSchedulePlanMigrationWorkerBudget) {
    {
        ServerConfig config;
        std::unordered_map<std::string, std::string> environ{
            {"kvcm.schedule_plan_executor_thread_count", "8"},
            {"kvcm.schedule_plan_migration_worker_budget", "3"},
        };
        ASSERT_TRUE(config.Parse("", environ));
        EXPECT_TRUE(config.Check());
        EXPECT_EQ(8, config.GetSchedulePlanExecutorThreadCount());
        EXPECT_EQ(3u, config.GetSchedulePlanMigrationWorkerBudget());
    }
    {
        ServerConfig config;
        std::unordered_map<std::string, std::string> environ{
            {"kvcm.schedule_plan_executor_thread_count", "8"},
            {"kvcm.schedule_plan_migration_worker_budget", "8"},
        };
        ASSERT_TRUE(config.Parse("", environ));
        EXPECT_FALSE(config.Check());
    }
    {
        ServerConfig config;
        std::unordered_map<std::string, std::string> environ{
            {"kvcm.schedule_plan_executor_thread_count", "8"},
            {"kvcm.schedule_plan_migration_worker_budget", "0"},
        };
        ASSERT_TRUE(config.Parse("", environ));
        EXPECT_FALSE(config.Check());
    }
    {
        ServerConfig config;
        std::unordered_map<std::string, std::string> environ{
            {"kvcm.schedule_plan_migration_worker_budget", "3x"},
        };
        EXPECT_FALSE(config.Parse("", environ));
    }
    {
        ServerConfig config;
        std::unordered_map<std::string, std::string> environ{
            {"kvcm.schedule_plan_migration_worker_budget", "invalid"},
        };
        EXPECT_FALSE(config.Parse("", environ));
    }
}

TEST_F(ServerConfigTest, MaxTotalIndexCapacityRatio) {
    const std::string key = "kvcm.max_total_index_capacity_ratio";
    const std::string config_file = GetPrivateTestRuntimeDataPath() + "/max_total_index_capacity_ratio.conf";
    {
        std::ofstream out(config_file);
        ASSERT_TRUE(out.is_open());
        out << key << "=0.70\n";
    }

    ServerConfig config;
    ASSERT_TRUE(config.Parse(config_file, {}));
    EXPECT_DOUBLE_EQ(0.70, config.GetMaxTotalIndexCapacityRatio());
    ASSERT_TRUE(config.Parse(config_file, {{key, "1"}}));
    EXPECT_DOUBLE_EQ(1.0, config.GetMaxTotalIndexCapacityRatio());
    {
        ScopedEnv env("kvcm_max_total_index_capacity_ratio", "0.65");
        ASSERT_TRUE(config.Parse(config_file, {{key, "0.75"}}));
        EXPECT_DOUBLE_EQ(0.65, config.GetMaxTotalIndexCapacityRatio());
    }
    ASSERT_TRUE(config.Parse("", {}));
    EXPECT_DOUBLE_EQ(0.80, config.GetMaxTotalIndexCapacityRatio());

    for (const auto *value : {"", "0", "-0.1", "1.01", "NaN", "inf", "0.8x", "80%"}) {
        SCOPED_TRACE(value);
        EXPECT_FALSE(config.Parse("", {{key, value}}));
    }
}

TEST_F(ServerConfigTest, TestMetaQueryExecutorConfig) {
    {
        ServerConfig config;
        std::unordered_map<std::string, std::string> environ{
            {"kvcm.meta_query.worker_count", "8"},
            {"kvcm.meta_query.parallel_threshold", "512"},
            {"kvcm.meta_query.chunk_size", "64"},
        };
        ASSERT_TRUE(config.Parse("", environ));
        EXPECT_TRUE(config.Check());
        EXPECT_EQ(8u, config.GetMetaQueryWorkerCount());
        EXPECT_EQ(512u, config.GetMetaQueryParallelThreshold());
        EXPECT_EQ(64u, config.GetMetaQueryChunkSize());
    }
    for (const auto &invalid : std::vector<std::pair<std::string, std::string>>{
             {"kvcm.meta_query.worker_count", "0"},
             {"kvcm.meta_query.worker_count", "65"},
             {"kvcm.meta_query.parallel_threshold", "0"},
             {"kvcm.meta_query.chunk_size", "0"},
         }) {
        ServerConfig config;
        ASSERT_TRUE(config.Parse("", {{invalid.first, invalid.second}}));
        EXPECT_FALSE(config.Check()) << invalid.first << "=" << invalid.second;
    }
    {
        ServerConfig config;
        ASSERT_TRUE(
            config.Parse("", {{"kvcm.meta_query.parallel_threshold", "128"}, {"kvcm.meta_query.chunk_size", "129"}}));
        EXPECT_FALSE(config.Check());
    }
    for (const auto &invalid_value : {"invalid", "12x", "-1", "4294967296"}) {
        ServerConfig config;
        EXPECT_FALSE(config.Parse("", {{"kvcm.meta_query.worker_count", invalid_value}})) << invalid_value;
    }
}

TEST_F(ServerConfigTest, TestCacheReclaimerAsyncDeleteConfig) {
    ServerConfig config;
    std::unordered_map<std::string, std::string> environ{
        {"kvcm.cache_reclaimer.inflight_delete_timeout_ms", "1234"},
        {"kvcm.cache_reclaimer.pending_location_limit_per_group_type", "11"},
        {"kvcm.cache_reclaimer.pending_bytes_limit_per_group_type", "22"},
        {"kvcm.cache_reclaimer.pending_delete_handler_limit", "33"},
        {"kvcm.cache_reclaimer.pending_bytes_limit", "44"},
    };
    ASSERT_TRUE(config.Parse("", environ));
    ASSERT_TRUE(config.Check());
    EXPECT_EQ(1234, config.GetCacheReclaimerInflightDeleteTimeoutMs());
    EXPECT_EQ(11, config.GetCacheReclaimerPendingLocationLimitPerGroupType());
    EXPECT_EQ(22, config.GetCacheReclaimerPendingBytesLimitPerGroupType());
    EXPECT_EQ(33, config.GetCacheReclaimerPendingDeleteHandlerLimit());
    EXPECT_EQ(44, config.GetCacheReclaimerPendingBytesLimit());

    environ["kvcm.cache_reclaimer.pending_delete_handler_limit"] = "0";
    ASSERT_TRUE(config.Parse("", environ));
    EXPECT_FALSE(config.Check());
}

TEST_F(ServerConfigTest, DeleteAdmissionUsesEquivalentLegacyLimitsAndExplicitSourceOverrides) {
    ServerConfig config;
    ASSERT_TRUE(config.Parse("",
                             {{"kvcm.cache_reclaimer.pending_location_limit_per_group_type", "11"},
                              {"kvcm.cache_reclaimer.pending_bytes_limit_per_group_type", "22"},
                              {"kvcm.cache_reclaimer.pending_bytes_limit", "44"},
                              {"kvcm.cache_gc.max_inflight_delete_requests", "5"},
                              {"kvcm.delete_admission.reclaimer_requests", "0"},
                              {"kvcm.delete_admission.trim_bytes", "99"}}));
    auto limits = config.GetDeleteLimits();
    EXPECT_EQ(11u, limits.reclaimer_per_group_type.locations);
    EXPECT_EQ(22u, limits.reclaimer_per_group_type.bytes);
    EXPECT_EQ(44u, limits.sources[0].size.bytes);
    EXPECT_EQ(0u, limits.sources[0].requests);
    EXPECT_EQ(5u, limits.sources[1].requests);
    EXPECT_EQ(32u, limits.sources[2].requests);
    EXPECT_EQ(99u, limits.sources[2].size.bytes);
    EXPECT_EQ(config.GetCacheReclaimerPendingDeleteHandlerLimit(), limits.compatibility_sources[0].requests);
    EXPECT_EQ(config.GetCacheReclaimerPendingBytesLimit(), limits.compatibility_sources[0].size.bytes);
    EXPECT_EQ(config.GetCacheGcMaxInflightDeleteRequests(), limits.compatibility_sources[1].requests);
    ASSERT_TRUE(config.Parse(
        "", {{"kvcm.delete_admission.gc_requests", "7"}, {"kvcm.cache_gc.max_inflight_delete_requests", "2"}}));
    EXPECT_EQ(300000u, config.GetDeleteLimits().reclaimer_per_group_type.locations);
    EXPECT_EQ(2ULL << 40, config.GetDeleteLimits().reclaimer_per_group_type.bytes);
    EXPECT_EQ(7u, config.GetDeleteLimits().sources[1].requests);
    EXPECT_FALSE(config.Parse("", {{"kvcm.delete_admission.trim_locations", "-1"}}));
}

TEST_F(ServerConfigTest, FreeBusyConfig) {
    ServerConfig config;
    EXPECT_TRUE(config.Parse("",
                             {{"kvcm.cache_reclaimer.free_busy_initial_backoff_ms", "100"},
                              {"kvcm.cache_reclaimer.free_busy_max_backoff_ms", "250"},
                              {"kvcm.cache_reclaimer.free_busy_retry_memory_limit_bytes", "4096"}}));
    EXPECT_EQ(100, config.GetFreeBusyInitialBackoffMs());
    EXPECT_EQ(250u, config.GetDeleteLimits().max_backoff_ms);
    EXPECT_EQ(4096, config.GetFreeBusyRetryMemoryLimitBytes());
    EXPECT_EQ(4096u, config.GetDeleteLimits().retry_memory_bytes);
    EXPECT_TRUE(config.Parse("",
                             {{"kvcm.cache_reclaimer.free_busy_initial_backoff_ms", "6000"},
                              {"kvcm.cache_reclaimer.free_busy_max_backoff_ms", "8000"}}));
    EXPECT_EQ(6000u, config.GetDeleteLimits().initial_backoff_ms);
    EXPECT_EQ(8000u, config.GetDeleteLimits().max_backoff_ms);
    EXPECT_TRUE(config.Parse("",
                             {{"kvcm.cache_reclaimer.free_busy_initial_backoff_ms", "1"},
                              {"kvcm.cache_reclaimer.free_busy_max_backoff_ms", "1"}}));
    EXPECT_FALSE(config.Parse("",
                              {{"kvcm.cache_reclaimer.free_busy_initial_backoff_ms", "300"},
                               {"kvcm.cache_reclaimer.free_busy_max_backoff_ms", "250"}}));
    for (const auto value : {"0", "-1", "20ms", "4294967296"}) {
        EXPECT_FALSE(config.Parse("", {{"kvcm.cache_reclaimer.free_busy_max_backoff_ms", value}}));
    }
    for (const auto value : {"0", "-1", "5001", "20ms"}) {
        EXPECT_FALSE(config.Parse("", {{"kvcm.cache_reclaimer.free_busy_initial_backoff_ms", value}}));
    }
    EXPECT_FALSE(config.Parse("", {{"kvcm.cache_reclaimer.free_busy_retry_memory_limit_bytes", "0"}}));
}

TEST_F(ServerConfigTest, TestCacheGcConfig) {
    ServerConfig config;
    std::unordered_map<std::string, std::string> environ{
        {"kvcm.cache_gc.enabled", "true"},
        {"kvcm.cache_gc.scan_interval_ms", "123"},
        {"kvcm.cache_gc.round_pause_ms", "456"},
        {"kvcm.cache_gc.scan_batch_size", "7"},
        {"kvcm.cache_gc.orphan_writing_grace_period_ms", "7200000"},
        {"kvcm.cache_gc.max_inflight_delete_requests", "3"},
        {"kvcm.cache_gc.event_report_cleanup_enabled", "true"},
        {"kvcm.cache_gc.event_report_action_batch_size", "5"},
    };
    ASSERT_TRUE(config.Parse("", environ));
    ASSERT_TRUE(config.Check());
    EXPECT_TRUE(config.IsCacheGcEnabled());
    EXPECT_EQ(123, config.GetCacheGcScanIntervalMs());
    EXPECT_EQ(456, config.GetCacheGcRoundPauseMs());
    EXPECT_EQ(7, config.GetCacheGcScanBatchSize());
    EXPECT_EQ(7200000, config.GetCacheGcOrphanWritingGracePeriodMs());
    EXPECT_EQ(3, config.GetCacheGcMaxInflightDeleteRequests());
    EXPECT_TRUE(config.IsCacheGcEventReportCleanupEnabled());
    EXPECT_EQ(5, config.GetCacheGcEventReportActionBatchSize());

    environ["kvcm.cache_gc.round_pause_ms"] = "0";
    ASSERT_TRUE(config.Parse("", environ));
    EXPECT_TRUE(config.Check());

    environ["kvcm.cache_gc.round_pause_ms"] = "-1";
    ASSERT_TRUE(config.Parse("", environ));
    EXPECT_FALSE(config.Check());

    environ["kvcm.cache_gc.round_pause_ms"] = "456";

    environ["kvcm.cache_gc.orphan_writing_grace_period_ms"] = "3599999";
    ASSERT_TRUE(config.Parse("", environ));
    EXPECT_FALSE(config.Check());

    environ["kvcm.cache_gc.orphan_writing_grace_period_ms"] = "3600000";
    environ["kvcm.cache_gc.scan_batch_size"] = "0";
    ASSERT_TRUE(config.Parse("", environ));
    EXPECT_FALSE(config.Check());

    environ["kvcm.cache_gc.scan_batch_size"] = "9223372036854775808";
    ASSERT_TRUE(config.Parse("", environ));
    EXPECT_FALSE(config.Check());

    environ["kvcm.cache_gc.scan_batch_size"] = "7";
    environ["kvcm.cache_gc.max_inflight_delete_requests"] = "0";
    ASSERT_TRUE(config.Parse("", environ));
    EXPECT_FALSE(config.Check());

    environ["kvcm.cache_gc.max_inflight_delete_requests"] = "3";
    environ["kvcm.cache_gc.event_report_action_batch_size"] = "0";
    ASSERT_TRUE(config.Parse("", environ));
    EXPECT_FALSE(config.Check());

    environ["kvcm.cache_gc.event_report_action_batch_size"] = "8";
    ASSERT_TRUE(config.Parse("", environ));
    EXPECT_TRUE(config.Check());

    environ["kvcm.cache_gc.event_report_action_batch_size"] = "5";
    environ["kvcm.cache_gc.enabled"] = "false";
    ASSERT_TRUE(config.Parse("", environ));
    EXPECT_TRUE(config.Check());
    EXPECT_FALSE(config.IsCacheGcEnabled());
    EXPECT_TRUE(config.IsCacheGcEventReportCleanupEnabled());

    environ["kvcm.cache_gc.event_report_cleanup_enabled"] = "false";
    ASSERT_TRUE(config.Parse("", environ));
    EXPECT_TRUE(config.Check());
}

TEST_F(ServerConfigTest, TestMalformedNumericEnvironmentValueReturnsParseError) {
    ServerConfig config;
    std::unordered_map<std::string, std::string> environ{
        {"kvcm.cache_gc.scan_interval_ms", "not-a-number"},
    };

    EXPECT_FALSE(config.Parse("", environ));
}

TEST_F(ServerConfigTest, TestEventReportCleanupDuringRecoverConfig) {
    ServerConfig config;
    const std::string setting = "kvcm.cache_gc.event_report_cleanup_during_recover_enabled";
    ASSERT_TRUE(config.Parse("", {{setting, "false"}}));
    ASSERT_TRUE(config.Check());
    EXPECT_FALSE(config.IsCacheGcEventReportCleanupDuringRecoverEnabled());
    EXPECT_TRUE(config.IsCacheGcEnabled());
    EXPECT_TRUE(config.IsCacheGcEventReportCleanupEnabled());

    ASSERT_TRUE(config.Parse("", {{setting, "true"}}));
    EXPECT_TRUE(config.IsCacheGcEventReportCleanupDuringRecoverEnabled());
    EXPECT_FALSE(config.Parse("", {{setting, "invalid"}}));

    {
        ScopedEnv env("kvcm_cache_gc_event_report_cleanup_during_recover_enabled", "false");
        ASSERT_TRUE(config.Parse("", {}));
        EXPECT_FALSE(config.IsCacheGcEventReportCleanupDuringRecoverEnabled());
    }
    ASSERT_TRUE(config.Parse("", {}));
    EXPECT_TRUE(config.IsCacheGcEventReportCleanupDuringRecoverEnabled());
}

TEST_F(ServerConfigTest, TestUnderscoreEnvFallback) {
    // 仅设置下划线版本，验证 fallback 生效
    {
        ServerConfig config;
        std::unordered_map<std::string, std::string> environ;
        ScopedEnv env1("kvcm_registry_storage_uri", "redis://127.0.0.1:6379?auth=abc");
        ScopedEnv env2("kvcm_service_rpc_port", "7381");
        ASSERT_TRUE(config.Parse("", environ));
        ASSERT_TRUE(config.Check());
        ASSERT_EQ("redis://127.0.0.1:6379?auth=abc", config.GetRegistryStorageUri());
        ASSERT_EQ(7381, config.GetServiceRpcPort());
    }
    // 同时设置 dotted 和 underscore 版本，验证 dotted 优先
    {
        ServerConfig config;
        std::unordered_map<std::string, std::string> environ;
        ScopedEnv env1("kvcm.registry_storage.uri", "redis://dotted-wins");
        ScopedEnv env2("kvcm_registry_storage_uri", "redis://underscore-loses");
        ASSERT_TRUE(config.Parse("", environ));
        ASSERT_TRUE(config.Check());
        ASSERT_EQ("redis://dotted-wins", config.GetRegistryStorageUri());
    }
}

TEST_F(ServerConfigTest, RedisHealthProbeSwitch) {
    ServerConfig config;
    EXPECT_TRUE(config.redis_health_probe_enabled());
    ASSERT_TRUE(config.Parse("", {{"kvcm.metrics.redis_health_probe_enabled", "true"}}));
    EXPECT_TRUE(config.redis_health_probe_enabled());
    ASSERT_TRUE(config.Parse("", {{"kvcm.metrics.redis_health_probe_enabled", "false"}}));
    EXPECT_FALSE(config.redis_health_probe_enabled());
    ASSERT_TRUE(config.Parse("", {{"kvcm.metrics.redis_health_probe_enabled", "false"}}));
    ASSERT_TRUE(config.Parse("", {}));
    EXPECT_TRUE(config.redis_health_probe_enabled());
    for (const auto &invalid : {"", "1", "TRUE", "invalid"}) {
        EXPECT_FALSE(config.Parse("", {{"kvcm.metrics.redis_health_probe_enabled", invalid}}));
    }
}
