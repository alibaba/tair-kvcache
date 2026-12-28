#include "src/master/common/unittest.h"
#include "src/master/config/cache_config.h"
#include "src/master/config/cache_reclaim_strategy.h"
#include "src/master/config/instance_group.h"
#include "src/master/config/meta_indexer_config.h"
#include "src/master/protocol/protobuf/admin_service.pb.h"
#include "src/master/service/util/manager_message_proto_util.h"
#include "src/master/service/util/proto_message_json_util.h"

namespace kv_cache_manager {

class InstanceGroupTest : public TESTBASE {
public:
    void SetUp() override {}
    void TearDown() override {}
};

TEST_F(InstanceGroupTest, IdleTimeoutPreservesProtoPresenceAndRejectsNegativeValues) {
    proto::admin::InstanceGroup wire;
    InstanceGroup absent;
    ProtoConvert::InstanceGroupFromProto(&wire, absent);
    EXPECT_FALSE(absent.has_empty_instance_idle_timeout_seconds());
    EXPECT_EQ(0, absent.empty_instance_idle_timeout_seconds());

    wire.mutable_empty_instance_idle_timeout_seconds()->set_value(0);
    InstanceGroup disabled;
    ProtoConvert::InstanceGroupFromProto(&wire, disabled);
    EXPECT_TRUE(disabled.has_empty_instance_idle_timeout_seconds());
    EXPECT_EQ(0, disabled.empty_instance_idle_timeout_seconds());

    disabled.set_empty_instance_idle_timeout_seconds(-1);
    std::string invalid;
    EXPECT_FALSE(disabled.ValidateRequiredFields(invalid));
    EXPECT_NE(std::string::npos, invalid.find("{empty_instance_idle_timeout_seconds}"));
}

TEST_F(InstanceGroupTest, DynamicQuotaProtoAndPersistenceRoundTrip) {
    proto::admin::InstanceGroup wire;
    InstanceGroup defaults;
    ProtoConvert::InstanceGroupFromProto(&wire, defaults);
    EXPECT_EQ(0, defaults.quota().capacity());
    EXPECT_TRUE(defaults.quota().quota_config().empty());
    wire.mutable_quota()->set_capacity(0);
    InstanceGroup zero;
    ProtoConvert::InstanceGroupFromProto(&wire, zero);
    EXPECT_EQ(0, zero.quota().capacity());
    wire.mutable_quota()->set_capacity(-1);
    auto *config = wire.mutable_quota()->add_quota_config();
    config->set_storage_type(proto::admin::ST_TAIRMEMPOOL);
    config->set_mode("auto");
    config->set_ratio(0.5);
    InstanceGroup group;
    ProtoConvert::InstanceGroupFromProto(&wire, group);
    InstanceGroupQuota restored;
    ASSERT_TRUE(restored.FromJsonString(group.quota().ToJsonString()));
    group.set_quota(restored);
    proto::admin::InstanceGroup result;
    ProtoConvert::InstanceGroupToProto(group, &result);
    EXPECT_EQ(-1, result.quota().capacity());
    ASSERT_EQ(1, result.quota().quota_config_size());
    EXPECT_EQ("auto", result.quota().quota_config(0).mode());
    EXPECT_DOUBLE_EQ(0.5, result.quota().quota_config(0).ratio());
    config->clear_ratio();
    ProtoConvert::InstanceGroupFromProto(&wire, group);
    EXPECT_DOUBLE_EQ(0.0, group.quota().quota_config().front().ratio());
    config->set_ratio(0);
    ProtoConvert::InstanceGroupFromProto(&wire, group);
    std::string invalid;
    EXPECT_FALSE(group.quota().ValidateRequiredFields(invalid));
}

// --- InstanceGroup set_revisit_interval_buckets ---

TEST_F(InstanceGroupTest, SetValidBuckets) {
    InstanceGroup group;
    group.set_name("test");
    group.set_revisit_interval_buckets("1,5,30,60");
    ASSERT_EQ(group.revisit_interval_buckets().size(), 4);
    EXPECT_DOUBLE_EQ(group.revisit_interval_buckets()[0], 1.0);
    EXPECT_DOUBLE_EQ(group.revisit_interval_buckets()[3], 60.0);
    EXPECT_EQ(group.revisit_interval_buckets_raw(), "1,5,30,60");
}

TEST_F(InstanceGroupTest, SetInvalidBucketsClearsParsed) {
    InstanceGroup group;
    group.set_name("test");
    group.set_revisit_interval_buckets("5,1,30"); // not ascending
    EXPECT_TRUE(group.revisit_interval_buckets().empty());
    EXPECT_EQ(group.revisit_interval_buckets_raw(), "5,1,30"); // raw preserved
}

TEST_F(InstanceGroupTest, SetEmptyBuckets) {
    InstanceGroup group;
    group.set_name("test");
    group.set_revisit_interval_buckets("");
    EXPECT_TRUE(group.revisit_interval_buckets().empty());
}

// --- ValidateRequiredFields revisit_interval_buckets ---

// Helper: validate only the revisit_interval_buckets check in isolation.
// Builds a fully valid InstanceGroup, then sets the buckets to test.
static std::pair<bool, std::string> ValidateBucketsOnly(const std::string &buckets_str) {
    InstanceGroup group;
    group.set_name("test");
    group.set_storage_candidates({"local"});
    group.set_global_quota_group_name("default");
    group.set_max_instance_count(10);
    auto quota = InstanceGroupQuota();
    quota.set_capacity(1024);
    group.set_quota(quota);

    auto reclaim = std::make_shared<CacheReclaimStrategy>();
    reclaim->set_storage_unique_name("local");
    auto meta_config = std::make_shared<MetaIndexerConfig>();
    auto cache_config = std::make_shared<CacheConfig>(CachePreferStrategy::CPS_PREFER_3FS, reclaim, meta_config);
    group.set_cache_config(cache_config);
    group.set_revisit_interval_buckets(buckets_str);

    std::string invalid_fields;
    bool result = group.ValidateRequiredFields(invalid_fields);
    return {result, invalid_fields};
}

TEST_F(InstanceGroupTest, ValidateRejectsInvalidBuckets) {
    auto [valid, invalid_fields] = ValidateBucketsOnly("5,1,30"); // invalid: not ascending
    EXPECT_FALSE(valid);
    EXPECT_NE(invalid_fields.find("revisit_interval_buckets"), std::string::npos);
}

TEST_F(InstanceGroupTest, ValidateAcceptsValidBuckets) {
    auto [valid, invalid_fields] = ValidateBucketsOnly("1,5,30,60");
    EXPECT_TRUE(valid);
}

TEST_F(InstanceGroupTest, ValidateAcceptsEmptyBuckets) {
    auto [valid, invalid_fields] = ValidateBucketsOnly("");
    EXPECT_TRUE(valid);
}

// --- JSON round-trip ---

TEST_F(InstanceGroupTest, JsonRoundTripWithBuckets) {
    std::string json = R"({
        "name": "test_group",
        "storage_candidates": ["local"],
        "global_quota_group_name": "default",
        "max_instance_count": 10,
        "quota": {"capacity": 1024},
        "cache_config": {"meta_indexer_config": {"max_key_count": 1000, "mutex_shard_num": 16, "batch_key_size": 32, "persist_meta_data_interval_time_ms": 1000, "meta_storage_backend_config": {"storage_type": "local"}}},
        "version": 1,
        "revisit_interval_buckets": "1,5,30,60"
    })";

    InstanceGroup parsed;
    ASSERT_TRUE(parsed.FromJsonString(json));
    EXPECT_EQ("test_group", parsed.name());
    EXPECT_EQ("1,5,30,60", parsed.revisit_interval_buckets_raw());
    ASSERT_EQ(parsed.revisit_interval_buckets().size(), 4);
    EXPECT_DOUBLE_EQ(parsed.revisit_interval_buckets()[0], 1.0);
    EXPECT_DOUBLE_EQ(parsed.revisit_interval_buckets()[3], 60.0);
}

TEST_F(InstanceGroupTest, JsonRoundTripWithoutBuckets) {
    std::string json = R"({
        "name": "test_group",
        "storage_candidates": ["local"],
        "global_quota_group_name": "default",
        "max_instance_count": 10,
        "quota": {"capacity": 1024},
        "cache_config": {
            "reclaim_strategy": {"storage_unique_name": "local"},
            "cache_prefer_strategy": 2,
            "meta_indexer_config": {
                "max_key_count": 1000, "mutex_shard_num": 16, "batch_key_size": 32,
                "persist_meta_data_interval_time_ms": 1000, "meta_storage_backend_config": {"storage_type": "local"}
            }
        },
        "version": 1
    })";

    InstanceGroup parsed;
    ASSERT_TRUE(parsed.FromJsonString(json));
    EXPECT_EQ("test_group", parsed.name());
    EXPECT_TRUE(parsed.revisit_interval_buckets_raw().empty());
    EXPECT_TRUE(parsed.revisit_interval_buckets().empty());
    EXPECT_EQ(0, parsed.empty_instance_idle_timeout_seconds());
    parsed.set_empty_instance_idle_timeout_seconds(604800);
    InstanceGroup enabled;
    ASSERT_TRUE(enabled.FromJsonString(parsed.ToJsonString()));
    EXPECT_EQ(604800, enabled.empty_instance_idle_timeout_seconds());
}

TEST_F(InstanceGroupTest, JsonRoundTripInvalidBuckets) {
    std::string json = R"({
        "name": "test_group",
        "storage_candidates": ["local"],
        "global_quota_group_name": "default",
        "max_instance_count": 10,
        "quota": {"capacity": 1024},
        "cache_config": {"meta_indexer_config": {"max_key_count": 1000, "mutex_shard_num": 16, "batch_key_size": 32, "persist_meta_data_interval_time_ms": 1000, "meta_storage_backend_config": {"storage_type": "local"}}},
        "version": 1,
        "revisit_interval_buckets": "5,1,30"
    })";

    InstanceGroup parsed;
    // FromRapidValue is lenient — accepts and preserves raw, but parsed is empty
    ASSERT_TRUE(parsed.FromJsonString(json));
    EXPECT_EQ("5,1,30", parsed.revisit_interval_buckets_raw());
    EXPECT_TRUE(parsed.revisit_interval_buckets().empty());

    // But ValidateRequiredFields should reject it
    std::string invalid_fields;
    EXPECT_FALSE(parsed.ValidateRequiredFields(invalid_fields));
    EXPECT_NE(invalid_fields.find("revisit_interval_buckets"), std::string::npos);
}

// --- Proto round-trip ---

TEST_F(InstanceGroupTest, AdaptiveReclaimPreservesExplicitFalseAndDefaultTrue) {
    static_assert(proto::admin::InstanceGroup::kAdaptiveReclaimLocationsScaleFieldNumber == 16);
    static_assert(proto::admin::InstanceGroup::kAdaptiveReclaimBytesScaleFieldNumber == 17);
    static_assert(proto::admin::InstanceGroup::kAdaptiveReclaimDecayFactorFieldNumber == 18);
    InstanceGroup group;
    EXPECT_TRUE(group.adaptive_reclaim_enabled());
    EXPECT_TRUE(group.gc_deleting_cleanup_enabled());
    EXPECT_DOUBLE_EQ(0.0, group.adaptive_reclaim_decay_factor());
    group.set_name("test_group");
    group.set_storage_candidates({"local"});
    group.set_global_quota_group_name("default");
    group.set_max_instance_count(10);
    InstanceGroupQuota quota;
    quota.set_capacity(1024);
    group.set_quota(quota);
    group.set_version(1);
    InstanceGroup restored;
    for (const bool enabled : {false, true}) {
        group.set_adaptive_reclaim_enabled(enabled);
        group.set_gc_deleting_cleanup_enabled(!enabled);
        group.set_adaptive_reclaim_locations_scale(enabled ? 0.5 : 0.0);
        group.set_adaptive_reclaim_bytes_scale(enabled ? 2.5 : 0.0);
        group.set_adaptive_reclaim_decay_factor(enabled ? 0.8 : 0.0);
        proto::admin::InstanceGroup message;
        ProtoConvert::InstanceGroupToProto(group, &message);
        message.mutable_cache_config()->set_data_storage_strategy(proto::admin::CPS_PREFER_3FS);
        auto *reclaim = message.mutable_cache_config()->mutable_reclaim_strategy();
        reclaim->set_storage_unique_name("local");
        auto *indexer = message.mutable_cache_config()->mutable_meta_indexer_config();
        indexer->set_max_key_count(1000);
        indexer->set_mutex_shard_num(16);
        indexer->set_batch_key_size(32);
        indexer->mutable_meta_storage_backend_config()->set_storage_type("local");
        ProtoConvert::InstanceGroupFromProto(&message, restored);
        EXPECT_EQ(enabled, restored.adaptive_reclaim_enabled());
        EXPECT_EQ(!enabled, restored.gc_deleting_cleanup_enabled());
        EXPECT_DOUBLE_EQ(group.adaptive_reclaim_decay_factor(), restored.adaptive_reclaim_decay_factor());
        std::string invalid_fields;
        EXPECT_TRUE(restored.ValidateRequiredFields(invalid_fields)) << invalid_fields;
        InstanceGroup persisted;
        ASSERT_TRUE(persisted.FromJsonString(restored.ToJsonString())) << restored.ToJsonString();
        EXPECT_EQ(enabled, persisted.adaptive_reclaim_enabled());
        EXPECT_EQ(!enabled, persisted.gc_deleting_cleanup_enabled());
        EXPECT_DOUBLE_EQ(group.adaptive_reclaim_locations_scale(), persisted.adaptive_reclaim_locations_scale());
        EXPECT_DOUBLE_EQ(group.adaptive_reclaim_bytes_scale(), persisted.adaptive_reclaim_bytes_scale());
        EXPECT_DOUBLE_EQ(group.adaptive_reclaim_decay_factor(), persisted.adaptive_reclaim_decay_factor());
    }
    for (const double valid_decay : {0.0, 0.5, 0.95, 1.0}) {
        restored.set_adaptive_reclaim_decay_factor(valid_decay);
        std::string invalid_fields;
        EXPECT_TRUE(restored.ValidateRequiredFields(invalid_fields)) << valid_decay << ": " << invalid_fields;
        InstanceGroup persisted;
        ASSERT_TRUE(persisted.FromJsonString(restored.ToJsonString()));
        EXPECT_DOUBLE_EQ(valid_decay, persisted.adaptive_reclaim_decay_factor());
    }
    for (const double invalid_decay : {-0.1, 0.1, 0.4999, 1.0001, 1.5}) {
        restored.set_adaptive_reclaim_decay_factor(invalid_decay);
        std::string invalid_fields;
        EXPECT_FALSE(restored.ValidateRequiredFields(invalid_fields)) << invalid_decay;
        EXPECT_NE(std::string::npos, invalid_fields.find("adaptive_reclaim_decay_factor"));
    }
    restored.set_adaptive_reclaim_decay_factor(0.0);
    proto::admin::InstanceGroup unset_proto;
    unset_proto.set_name("test_group");
    unset_proto.set_max_instance_count(10);
    unset_proto.set_version(1);
    auto *unset_indexer = unset_proto.mutable_cache_config()->mutable_meta_indexer_config();
    unset_indexer->set_mutex_shard_num(16);
    unset_indexer->mutable_meta_storage_backend_config()->set_storage_type("local");
    restored.set_adaptive_reclaim_enabled(false);
    ProtoConvert::InstanceGroupFromProto(&unset_proto, restored);
    EXPECT_TRUE(restored.adaptive_reclaim_enabled());
    EXPECT_TRUE(restored.gc_deleting_cleanup_enabled());
    std::string invalid = restored.ToJsonString();
    invalid.insert(1, R"("adaptive_reclaim_enabled":"false",)");
    EXPECT_FALSE(group.FromJsonString(invalid));
    std::string negative_scale = restored.ToJsonString();
    negative_scale.insert(1, R"("adaptive_reclaim_locations_scale":-0.5,)");
    EXPECT_FALSE(group.FromJsonString(negative_scale));
    for (const char *bad_decay : {R"("adaptive_reclaim_decay_factor":-0.1,)",
                                  R"("adaptive_reclaim_decay_factor":0.49,)",
                                  R"("adaptive_reclaim_decay_factor":1.05,)",
                                  R"("adaptive_reclaim_decay_factor":"0.95",)"}) {
        std::string bad_json = restored.ToJsonString();
        bad_json.insert(1, bad_decay);
        EXPECT_FALSE(group.FromJsonString(bad_json)) << bad_decay;
    }
}

TEST_F(InstanceGroupTest, ProtoRoundTripWithBuckets) {
    InstanceGroup original;
    original.set_name("test_group");
    original.set_storage_candidates({"local"});
    original.set_global_quota_group_name("default");
    original.set_max_instance_count(10);
    original.set_version(1);
    original.set_revisit_interval_buckets("1,5,30,60");

    // ToProto
    proto::admin::InstanceGroup proto_msg;
    ProtoConvert::InstanceGroupToProto(original, &proto_msg);
    EXPECT_EQ("1,5,30,60", proto_msg.revisit_interval_buckets());

    // FromProto
    InstanceGroup restored;
    ProtoConvert::InstanceGroupFromProto(&proto_msg, restored);
    EXPECT_EQ("test_group", restored.name());
    EXPECT_EQ("1,5,30,60", restored.revisit_interval_buckets_raw());
    ASSERT_EQ(restored.revisit_interval_buckets().size(), 4);
    EXPECT_DOUBLE_EQ(restored.revisit_interval_buckets()[0], 1.0);
    EXPECT_DOUBLE_EQ(restored.revisit_interval_buckets()[3], 60.0);
}

TEST_F(InstanceGroupTest, ProtoRoundTripWithoutBuckets) {
    InstanceGroup original;
    original.set_name("test_group");
    original.set_storage_candidates({"local"});
    original.set_global_quota_group_name("default");
    original.set_max_instance_count(10);
    original.set_version(1);
    // revisit_interval_buckets not set

    proto::admin::InstanceGroup proto_msg;
    ProtoConvert::InstanceGroupToProto(original, &proto_msg);
    EXPECT_TRUE(proto_msg.revisit_interval_buckets().empty());

    InstanceGroup restored;
    ProtoConvert::InstanceGroupFromProto(&proto_msg, restored);
    EXPECT_TRUE(restored.revisit_interval_buckets_raw().empty());
    EXPECT_TRUE(restored.revisit_interval_buckets().empty());
}

TEST_F(InstanceGroupTest, ProtoRoundTripPreservesAsyncCopyHttpTimeouts) {
    InstanceGroup original;
    original.set_name("test_group");
    original.set_storage_candidates({"local"});
    original.set_global_quota_group_name("default");
    original.set_max_instance_count(10);
    original.set_version(1);

    auto cache_config = std::make_shared<CacheConfig>();
    cache_config->set_reclaim_strategy(std::make_shared<CacheReclaimStrategy>());
    cache_config->set_migration_copy_connect_timeout_ms(750);
    cache_config->set_migration_copy_submit_timeout_ms(2500);
    cache_config->set_migration_copy_query_timeout_ms(2800);
    original.set_cache_config(cache_config);

    proto::admin::InstanceGroup proto_msg;
    ProtoConvert::InstanceGroupToProto(original, &proto_msg);
    ASSERT_TRUE(proto_msg.has_cache_config());
    ASSERT_TRUE(proto_msg.cache_config().has_migration_config());
    const auto &migration_config = proto_msg.cache_config().migration_config();
    ASSERT_TRUE(migration_config.has_copy_connect_timeout_ms());
    ASSERT_TRUE(migration_config.has_copy_submit_timeout_ms());
    ASSERT_TRUE(migration_config.has_copy_query_timeout_ms());
    EXPECT_EQ(750, migration_config.copy_connect_timeout_ms().value());
    EXPECT_EQ(2500, migration_config.copy_submit_timeout_ms().value());
    EXPECT_EQ(2800, migration_config.copy_query_timeout_ms().value());

    InstanceGroup restored;
    ProtoConvert::InstanceGroupFromProto(&proto_msg, restored);
    ASSERT_NE(nullptr, restored.cache_config());
    EXPECT_EQ(750, restored.cache_config()->migration_copy_connect_timeout_ms());
    EXPECT_EQ(2500, restored.cache_config()->migration_copy_submit_timeout_ms());
    EXPECT_EQ(2800, restored.cache_config()->migration_copy_query_timeout_ms());

    proto_msg.mutable_cache_config()->mutable_migration_config()->clear_copy_connect_timeout_ms();
    proto_msg.mutable_cache_config()->mutable_migration_config()->clear_copy_submit_timeout_ms();
    proto_msg.mutable_cache_config()->mutable_migration_config()->clear_copy_query_timeout_ms();
    InstanceGroup restored_legacy;
    ProtoConvert::InstanceGroupFromProto(&proto_msg, restored_legacy);
    ASSERT_NE(nullptr, restored_legacy.cache_config());
    EXPECT_EQ(MigrationConfig::kDefaultCopyConnectTimeoutMs,
              restored_legacy.cache_config()->migration_copy_connect_timeout_ms());
    EXPECT_EQ(MigrationConfig::kDefaultCopySubmitTimeoutMs,
              restored_legacy.cache_config()->migration_copy_submit_timeout_ms());
    EXPECT_EQ(MigrationConfig::kDefaultCopyQueryTimeoutMs,
              restored_legacy.cache_config()->migration_copy_query_timeout_ms());
}

TEST_F(InstanceGroupTest, EventReportStorageSpecProtoRoundTripPreservesSnapshotSettings) {
    proto::admin::StorageConfig legacy_proto_config;
    legacy_proto_config.set_global_unique_name("legacy_event_report");
    legacy_proto_config.set_storage_type(proto::admin::ST_EVENT_REPORT_L2);
    legacy_proto_config.mutable_event_report();
    StorageConfig legacy_restored;
    ProtoConvert::StorageFromProto(&legacy_proto_config, legacy_restored);
    auto legacy_spec = std::dynamic_pointer_cast<EventReportStorageSpec>(legacy_restored.storage_spec());
    ASSERT_NE(nullptr, legacy_spec);
    EXPECT_EQ(EventReportStorageSpec::kDefaultSnapshotDeltaDrainTimeoutMs,
              legacy_spec->snapshot_delta_drain_timeout_ms());

    auto spec = std::make_shared<EventReportStorageSpec>();
    spec->set_heartbeat_timeout_ms(1234);
    spec->set_cleanup_grace_ms(5678);
    spec->set_liveness_check_interval_ms(90);
    spec->set_snapshot_min_interval_ms(4321);
    spec->set_snapshot_delta_drain_timeout_ms(8765);
    StorageConfig original(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, "event_report_test", spec);

    proto::admin::StorageConfig proto_config;
    ProtoConvert::StorageConfigToProto(original, &proto_config);
    ASSERT_TRUE(proto_config.has_event_report());
    EXPECT_EQ(4321, proto_config.event_report().snapshot_min_interval_ms());
    EXPECT_EQ(8765, proto_config.event_report().snapshot_delta_drain_timeout_ms());

    StorageConfig restored;
    ProtoConvert::StorageFromProto(&proto_config, restored);
    auto restored_spec = std::dynamic_pointer_cast<EventReportStorageSpec>(restored.storage_spec());
    ASSERT_NE(nullptr, restored_spec);
    EXPECT_EQ(1234, restored_spec->heartbeat_timeout_ms());
    EXPECT_EQ(5678, restored_spec->cleanup_grace_ms());
    EXPECT_EQ(90, restored_spec->liveness_check_interval_ms());
    EXPECT_EQ(4321, restored_spec->snapshot_min_interval_ms());
    EXPECT_EQ(8765, restored_spec->snapshot_delta_drain_timeout_ms());

    proto::admin::StorageConfig invalid_proto_config;
    invalid_proto_config.set_global_unique_name("invalid_event_report");
    invalid_proto_config.set_storage_type(proto::admin::ST_EVENT_REPORT_L2);
    invalid_proto_config.mutable_event_report()->set_snapshot_delta_drain_timeout_ms(-1);
    StorageConfig invalid_restored;
    ProtoConvert::StorageFromProto(&invalid_proto_config, invalid_restored);
    auto invalid_spec = std::dynamic_pointer_cast<EventReportStorageSpec>(invalid_restored.storage_spec());
    ASSERT_NE(nullptr, invalid_spec);
    EXPECT_EQ(-1, invalid_spec->snapshot_delta_drain_timeout_ms());
    std::string invalid_fields;
    EXPECT_FALSE(invalid_restored.ValidateRequiredFields(invalid_fields));
    EXPECT_NE(std::string::npos, invalid_fields.find("snapshot_delta_drain_timeout_ms"));
}

TEST_F(InstanceGroupTest, UnknownProtoStorageTypeFailsClosed) {
    DataStorageType storage_type = DataStorageType::DATA_STORAGE_TYPE_NFS;
    ProtoConvert::DataStorageTypeFromProto(static_cast<proto::admin::StorageType>(263), storage_type);
    EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_UNKNOWN, storage_type);

    proto::admin::CacheLocation proto_location;
    proto_location.set_type(static_cast<proto::admin::StorageType>(263));
    CacheLocation location;
    ProtoConvert::CacheLocationFromProto(&proto_location, location);
    EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_UNKNOWN, location.type());
}

TEST_F(InstanceGroupTest, TairMempoolSsdStorageProtoRoundTripPreservesTypeAndMedia) {
    auto spec = std::make_shared<TairMemPoolStorageSpec>();
    spec->set_domain("pace.meta");
    spec->set_timeout(5000);
    spec->set_service_discovery_url("spectrum://pace-meta");
    spec->set_media_type(kTairMemPoolMediaTypeSsd);
    StorageConfig original(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD, "pace_ssd_1", spec);

    proto::admin::StorageConfig proto_config;
    ProtoConvert::StorageConfigToProto(original, &proto_config);
    ASSERT_TRUE(proto_config.has_tair_mem_pool());
    EXPECT_EQ(proto::admin::ST_TAIRMEMPOOL_SSD, proto_config.storage_type());
    EXPECT_EQ(kTairMemPoolMediaTypeSsd, proto_config.tair_mem_pool().media_type());

    StorageConfig restored;
    ProtoConvert::StorageFromProto(&proto_config, restored);
    EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD, restored.type());
    const auto restored_spec = std::dynamic_pointer_cast<TairMemPoolStorageSpec>(restored.storage_spec());
    ASSERT_NE(nullptr, restored_spec);
    EXPECT_EQ(kTairMemPoolMediaTypeSsd, restored_spec->media_type());
    EXPECT_EQ("spectrum://pace-meta", restored_spec->service_discovery_url());
}

TEST_F(InstanceGroupTest, LegacyTairMempoolProtoWithoutStorageTypeRemainsDramType) {
    proto::admin::StorageConfig legacy;
    legacy.set_global_unique_name("legacy_pace");
    auto *spec = legacy.mutable_tair_mem_pool();
    spec->set_domain("pace.meta");
    spec->set_timeout(5000);
    spec->set_media_type(kTairMemPoolMediaTypeSsd);

    StorageConfig restored;
    ProtoConvert::StorageFromProto(&legacy, restored);
    EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, restored.type());
    const auto restored_spec = std::dynamic_pointer_cast<TairMemPoolStorageSpec>(restored.storage_spec());
    ASSERT_NE(nullptr, restored_spec);
    EXPECT_EQ(kTairMemPoolMediaTypeSsd, restored_spec->media_type());
    EXPECT_FALSE(restored_spec->skip_confirmed_missing_backend_delete());
}

TEST_F(InstanceGroupTest, TairMempoolGcDeletePolicySurvivesProtoAndRegistryRoundTrip) {
    for (const auto type :
         {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD}) {
        for (const bool skip : {false, true}) {
            auto spec = std::make_shared<TairMemPoolStorageSpec>();
            spec->set_domain("pace.meta");
            spec->set_timeout(5000);
            spec->set_media_type(kTairMemPoolMediaTypeSsd);
            spec->set_skip_confirmed_missing_backend_delete(skip);
            StorageConfig original(type, "pace_gc", spec);
            proto::admin::StorageConfig proto_config;
            ProtoConvert::StorageConfigToProto(original, &proto_config);
            EXPECT_EQ(skip, proto_config.tair_mem_pool().skip_confirmed_missing_backend_delete());
            StorageConfig converted;
            ProtoConvert::StorageFromProto(&proto_config, converted);
            StorageConfig restored;
            ASSERT_TRUE(restored.FromJsonString(converted.ToJsonString()));
            EXPECT_EQ(type, restored.type());
            const auto restored_spec = std::dynamic_pointer_cast<TairMemPoolStorageSpec>(restored.storage_spec());
            ASSERT_NE(nullptr, restored_spec);
            EXPECT_EQ(skip, restored_spec->skip_confirmed_missing_backend_delete());
        }
    }
}

TEST_F(InstanceGroupTest, LegacySearchCacheValuesSurviveProtoAndRegistryRoundTrip) {
    proto::admin::CacheConfig request;
    request.mutable_meta_indexer_config()->mutable_meta_storage_backend_config()->set_storage_type("local");
    request.mutable_meta_indexer_config()->set_mutex_shard_num(MetaIndexerConfig::kDefaultMutexShardNum);
    CacheConfig model;
    ProtoConvert::CacheConfigFromProto(&request, model);
    proto::admin::CacheConfig response;
    ProtoConvert::CacheConfigToProto(model, &response);
    ASSERT_TRUE(response.meta_indexer_config().has_meta_cache_policy_config());
    EXPECT_EQ("LRU", response.meta_indexer_config().meta_cache_policy_config().type());
    EXPECT_EQ(0u, response.meta_indexer_config().meta_cache_policy_config().capacity());
    EXPECT_EQ(6, response.meta_indexer_config().meta_cache_policy_config().cache_shard_bits());
    std::string json;
    ASSERT_TRUE(ProtoMessageJsonUtil::ToJson(&response, json));
    rapidjson::Document wire;
    wire.Parse(json.c_str());
    ASSERT_FALSE(wire.HasParseError());
    const rapidjson::Value &legacy = wire["meta_indexer_config"]["meta_cache_policy_config"];
    ASSERT_TRUE(legacy.HasMember("type"));
    EXPECT_STREQ("LRU", legacy["type"].GetString());
    EXPECT_TRUE(legacy.HasMember("capacity"));
    EXPECT_TRUE(legacy.HasMember("cache_shard_bits"));
    EXPECT_TRUE(legacy.HasMember("high_pri_pool_ratio"));

    proto::admin::MetaCachePolicyConfig *policy =
        request.mutable_meta_indexer_config()->mutable_meta_cache_policy_config();
    policy->set_type("LRU");
    policy->set_capacity(3072);
    policy->set_cache_shard_bits(9);
    policy->set_high_pri_pool_ratio(0.25);
    ProtoConvert::CacheConfigFromProto(&request, model);
    CacheConfig restored;
    ASSERT_TRUE(restored.FromJsonString(model.ToJsonString()));
    ProtoConvert::CacheConfigToProto(restored, &response);
    ASSERT_TRUE(response.meta_indexer_config().has_meta_cache_policy_config());
    EXPECT_EQ(3072u, response.meta_indexer_config().meta_cache_policy_config().capacity());
    EXPECT_EQ(9, response.meta_indexer_config().meta_cache_policy_config().cache_shard_bits());
    EXPECT_EQ("LRU", response.meta_indexer_config().meta_cache_policy_config().type());
    EXPECT_DOUBLE_EQ(0.0, response.meta_indexer_config().meta_cache_policy_config().high_pri_pool_ratio());

    policy->set_capacity(0);
    policy->set_cache_shard_bits(0);
    ProtoConvert::CacheConfigFromProto(&request, model);
    ProtoConvert::CacheConfigToProto(model, &response);
    EXPECT_EQ(0u, response.meta_indexer_config().meta_cache_policy_config().capacity());
    EXPECT_EQ(0, response.meta_indexer_config().meta_cache_policy_config().cache_shard_bits());
}

TEST_F(InstanceGroupTest, CacheReclaimBudgetPolicyProtoRoundTripPreservesFixedPerInstance) {
    CacheConfig original;
    auto reclaim_strategy = std::make_shared<CacheReclaimStrategy>();
    reclaim_strategy->set_instance_reclaim_budget_policy(InstanceReclaimBudgetPolicy::FIXED_PER_INSTANCE);
    original.set_reclaim_strategy(reclaim_strategy);

    proto::admin::CacheConfig proto_config;
    ProtoConvert::CacheConfigToProto(original, &proto_config);
    EXPECT_EQ(proto::admin::FIXED_PER_INSTANCE, proto_config.reclaim_strategy().instance_reclaim_budget_policy());

    CacheConfig restored;
    ProtoConvert::CacheConfigFromProto(&proto_config, restored);
    ASSERT_NE(nullptr, restored.reclaim_strategy());
    EXPECT_EQ(InstanceReclaimBudgetPolicy::FIXED_PER_INSTANCE,
              restored.reclaim_strategy()->instance_reclaim_budget_policy());
}

TEST_F(InstanceGroupTest, CacheReclaimBudgetPolicyProtoDefaultsToGroupLru) {
    proto::admin::CacheConfig proto_config;
    proto_config.mutable_reclaim_strategy();

    CacheConfig restored;
    ProtoConvert::CacheConfigFromProto(&proto_config, restored);
    ASSERT_NE(nullptr, restored.reclaim_strategy());
    EXPECT_EQ(InstanceReclaimBudgetPolicy::GROUP_LRU, restored.reclaim_strategy()->instance_reclaim_budget_policy());
}

TEST_F(InstanceGroupTest, GroupLruLocationReadBatchSizeDefaultsAndRoundTrips) {
    CacheReclaimStrategy strategy;
    ASSERT_TRUE(strategy.FromJsonString("{}"));
    EXPECT_EQ(256u, strategy.group_lru_location_read_batch_size());
    ASSERT_TRUE(strategy.FromJsonString(R"({"group_lru_location_read_batch_size": 1024})"));
    CacheReclaimStrategy restored;
    ASSERT_TRUE(restored.FromJsonString(strategy.ToJsonString()));
    EXPECT_EQ(1024u, restored.group_lru_location_read_batch_size());
    ASSERT_TRUE(restored.FromJsonString(R"({"group_lru_location_read_batch_size": 0})"));
    EXPECT_EQ(256u, restored.group_lru_location_read_batch_size());
    EXPECT_FALSE(restored.FromJsonString(R"({"group_lru_location_read_batch_size": -1})"));
    EXPECT_FALSE(restored.FromJsonString(R"({"group_lru_location_read_batch_size": 4294967297})"));

    proto::admin::CacheConfig request;
    request.mutable_reclaim_strategy()->set_storage_unique_name("store");
    for (const auto size : {0u, 1u, 1024u, 65536u, 65537u}) {
        request.mutable_reclaim_strategy()->set_group_lru_location_read_batch_size(size);
        CacheConfig model;
        ProtoConvert::CacheConfigFromProto(&request, model);
        std::string invalid;
        if (size > 65536) {
            EXPECT_FALSE(model.reclaim_strategy()->ValidateRequiredFields(invalid));
            EXPECT_NE(std::string::npos, invalid.find("group_lru_location_read_batch_size"));
            continue;
        }
        ASSERT_TRUE(model.reclaim_strategy()->ValidateRequiredFields(invalid)) << invalid;
        proto::admin::CacheConfig response;
        ProtoConvert::CacheConfigToProto(model, &response);
        EXPECT_EQ(size == 0 ? 256u : size, response.reclaim_strategy().group_lru_location_read_batch_size());
    }
}

TEST_F(InstanceGroupTest, MaxSlicesPerGroupDefaultsAndRoundTrips) {
    CacheReclaimStrategy strategy;
    EXPECT_EQ(32u, strategy.max_slices_per_group());
    ASSERT_TRUE(strategy.FromJsonString("{}"));
    EXPECT_EQ(32u, strategy.max_slices_per_group());
    ASSERT_TRUE(strategy.FromJsonString(R"({"max_slices_per_group": 6})"));
    CacheReclaimStrategy restored;
    ASSERT_TRUE(restored.FromJsonString(strategy.ToJsonString()));
    EXPECT_EQ(6u, restored.max_slices_per_group());
    ASSERT_TRUE(restored.FromJsonString(R"({"max_slices_per_group": 0})"));
    EXPECT_EQ(32u, restored.max_slices_per_group());
    ASSERT_TRUE(restored.FromJsonString(R"({"max_slices_per_group": 64})"));
    EXPECT_EQ(64u, restored.max_slices_per_group());
    EXPECT_FALSE(restored.FromJsonString(R"({"max_slices_per_group": -1})"));
    EXPECT_FALSE(restored.FromJsonString(R"({"max_slices_per_group": 1.5})"));
    EXPECT_FALSE(restored.FromJsonString(R"({"max_slices_per_group": 65})"));
    EXPECT_FALSE(restored.FromJsonString(R"({"max_slices_per_group": 4294967297})"));

    proto::admin::CacheConfig request;
    request.mutable_reclaim_strategy()->set_storage_unique_name("store");
    for (const auto size : {0u, 1u, 4u, 6u, 64u, 65u}) {
        request.mutable_reclaim_strategy()->set_max_slices_per_group(size);
        CacheConfig model;
        ProtoConvert::CacheConfigFromProto(&request, model);
        std::string invalid;
        if (size > 64) {
            EXPECT_FALSE(model.reclaim_strategy()->ValidateRequiredFields(invalid));
            EXPECT_NE(std::string::npos, invalid.find("max_slices_per_group"));
            continue;
        }
        ASSERT_TRUE(model.reclaim_strategy()->ValidateRequiredFields(invalid)) << invalid;
        proto::admin::CacheConfig response;
        ProtoConvert::CacheConfigToProto(model, &response);
        EXPECT_EQ(size == 0 ? 32u : size, response.reclaim_strategy().max_slices_per_group());
    }
}

TEST_F(InstanceGroupTest, CacheReclaimBudgetPolicyJsonDefaultsToGroupLruAndPreservesExplicitModes) {
    CacheReclaimStrategy reclaim_strategy;
    ASSERT_TRUE(reclaim_strategy.FromJsonString("{}"));
    EXPECT_EQ(InstanceReclaimBudgetPolicy::GROUP_LRU, reclaim_strategy.instance_reclaim_budget_policy());

    ASSERT_TRUE(reclaim_strategy.FromJsonString(R"({"instance_reclaim_budget_policy": 1})"));
    EXPECT_EQ(InstanceReclaimBudgetPolicy::FIXED_PER_INSTANCE, reclaim_strategy.instance_reclaim_budget_policy());
    ASSERT_TRUE(reclaim_strategy.FromJsonString(R"({"instance_reclaim_budget_policy": 0})"));
    EXPECT_EQ(InstanceReclaimBudgetPolicy::USAGE_PROPORTIONAL, reclaim_strategy.instance_reclaim_budget_policy());
    ASSERT_TRUE(reclaim_strategy.FromJsonString(R"({"instance_reclaim_budget_policy": 2})"));
    EXPECT_EQ(InstanceReclaimBudgetPolicy::GROUP_LRU, reclaim_strategy.instance_reclaim_budget_policy());
    CacheReclaimStrategy restored;
    ASSERT_TRUE(restored.FromJsonString(reclaim_strategy.ToJsonString()));
    EXPECT_EQ(InstanceReclaimBudgetPolicy::GROUP_LRU, restored.instance_reclaim_budget_policy());
}

TEST_F(InstanceGroupTest, CacheReclaimBudgetPolicyPresencePreservesExplicitZeroOnWire) {
    for (auto mode : {proto::admin::USAGE_PROPORTIONAL, proto::admin::FIXED_PER_INSTANCE, proto::admin::GROUP_LRU}) {
        proto::admin::CacheConfig original;
        original.mutable_reclaim_strategy()->set_instance_reclaim_budget_policy(mode);
        proto::admin::CacheConfig decoded;
        ASSERT_TRUE(decoded.ParseFromString(original.SerializeAsString()));
        ASSERT_EQ(proto::admin::CacheReclaimStrategy::kInstanceReclaimBudgetPolicy,
                  decoded.reclaim_strategy().instance_reclaim_budget_policy_presence_case());
        CacheConfig model;
        ProtoConvert::CacheConfigFromProto(&decoded, model);
        EXPECT_EQ(static_cast<InstanceReclaimBudgetPolicy>(mode),
                  model.reclaim_strategy()->instance_reclaim_budget_policy());
        proto::admin::CacheConfig round_trip;
        ProtoConvert::CacheConfigToProto(model, &round_trip);
        EXPECT_EQ(proto::admin::CacheReclaimStrategy::kInstanceReclaimBudgetPolicy,
                  round_trip.reclaim_strategy().instance_reclaim_budget_policy_presence_case());
        EXPECT_EQ(mode, round_trip.reclaim_strategy().instance_reclaim_budget_policy());
    }
    // An old proto3 client's implicit zero serializes identically to absence.
    proto::admin::CacheConfig old_client;
    old_client.mutable_reclaim_strategy();
    EXPECT_EQ(proto::admin::CacheReclaimStrategy::INSTANCE_RECLAIM_BUDGET_POLICY_PRESENCE_NOT_SET,
              old_client.reclaim_strategy().instance_reclaim_budget_policy_presence_case());
    CacheConfig restored;
    ProtoConvert::CacheConfigFromProto(&old_client, restored);
    EXPECT_EQ(InstanceReclaimBudgetPolicy::GROUP_LRU, restored.reclaim_strategy()->instance_reclaim_budget_policy());
}

TEST_F(InstanceGroupTest, GroupLruRejectsUnsupportedReclaimPoliciesButKeepsLegacyFallback) {
    CacheReclaimStrategy strategy;
    strategy.set_storage_unique_name("nfs_01");
    for (auto policy : {ReclaimPolicy::POLICY_UNSPECIFIED,
                        ReclaimPolicy::POLICY_LRU,
                        ReclaimPolicy::POLICY_LFU,
                        ReclaimPolicy::POLICY_TTL}) {
        strategy.set_reclaim_policy(policy);
        strategy.set_instance_reclaim_budget_policy(InstanceReclaimBudgetPolicy::GROUP_LRU);
        std::string invalid;
        EXPECT_EQ(policy == ReclaimPolicy::POLICY_UNSPECIFIED || policy == ReclaimPolicy::POLICY_LRU,
                  strategy.ValidateRequiredFields(invalid));
        strategy.set_instance_reclaim_budget_policy(InstanceReclaimBudgetPolicy::USAGE_PROPORTIONAL);
        invalid.clear();
        EXPECT_TRUE(strategy.ValidateRequiredFields(invalid));
    }
}

TEST_F(InstanceGroupTest, CacheReclaimBudgetPolicyValidationRejectsUnknownValue) {
    CacheReclaimStrategy reclaim_strategy;
    reclaim_strategy.set_storage_unique_name("nfs_01");
    reclaim_strategy.set_instance_reclaim_budget_policy(static_cast<InstanceReclaimBudgetPolicy>(999));

    std::string invalid_fields;
    EXPECT_FALSE(reclaim_strategy.ValidateRequiredFields(invalid_fields));
    EXPECT_NE(std::string::npos, invalid_fields.find("instance_reclaim_budget_policy"));
}

TEST_F(InstanceGroupTest, TairMempoolHealthTimeoutProtoDefaultsAndRoundTrip) {
    proto::admin::StorageConfig config;
    config.set_global_unique_name("pace_timeouts");
    config.mutable_tair_mem_pool()->set_domain("pace.meta");
    config.mutable_tair_mem_pool()->set_timeout(5);
    StorageConfig restored;
    ProtoConvert::StorageFromProto(&config, restored);
    auto spec = std::dynamic_pointer_cast<TairMemPoolStorageSpec>(restored.storage_spec());
    ASSERT_NE(nullptr, spec);
    EXPECT_EQ(1, spec->health_check_timeout());

    config.mutable_tair_mem_pool()->set_health_check_timeout(2);
    ProtoConvert::StorageFromProto(&config, restored);
    proto::admin::StorageConfig round_trip;
    ProtoConvert::StorageConfigToProto(restored, &round_trip);
    EXPECT_EQ(5, round_trip.tair_mem_pool().timeout());
    EXPECT_EQ(2, round_trip.tair_mem_pool().health_check_timeout());

    config.mutable_tair_mem_pool()->set_health_check_timeout(0);
    ProtoConvert::StorageFromProto(&config, restored);
    spec = std::dynamic_pointer_cast<TairMemPoolStorageSpec>(restored.storage_spec());
    ASSERT_NE(nullptr, spec);
    EXPECT_EQ(1, spec->health_check_timeout());
    std::string invalid_fields;
    EXPECT_TRUE(restored.ValidateRequiredFields(invalid_fields));

    config.mutable_tair_mem_pool()->set_health_check_timeout(-1);
    ProtoConvert::StorageFromProto(&config, restored);
    EXPECT_FALSE(restored.ValidateRequiredFields(invalid_fields));
    EXPECT_NE(std::string::npos, invalid_fields.find("health_check_timeout"));
}

TEST_F(InstanceGroupTest, TairMempoolAllocateConcurrencyProtoDefaultsAndRoundTrip) {
    for (auto storage_type : {proto::admin::ST_TAIRMEMPOOL, proto::admin::ST_TAIRMEMPOOL_SSD}) {
        proto::admin::StorageConfig config;
        config.set_global_unique_name("pace_allocation");
        config.set_storage_type(storage_type);
        auto *proto_spec = config.mutable_tair_mem_pool();
        proto_spec->set_domain("pace.meta");
        proto_spec->set_timeout(5);
        proto_spec->set_media_type(storage_type == proto::admin::ST_TAIRMEMPOOL_SSD ? 5 : 2);

        StorageConfig default_config;
        ProtoConvert::StorageFromProto(&config, default_config);
        const auto default_spec = std::dynamic_pointer_cast<TairMemPoolStorageSpec>(default_config.storage_spec());
        ASSERT_NE(nullptr, default_spec);
        EXPECT_EQ(0, default_spec->allocate_concurrency());

        // A proto3 implicit or explicit zero stays automatic through the round trip.
        for (int32_t concurrency : {0, 1, 8, 64}) {
            proto_spec->set_allocate_concurrency(concurrency);
            StorageConfig restored;
            ProtoConvert::StorageFromProto(&config, restored);
            const auto spec = std::dynamic_pointer_cast<TairMemPoolStorageSpec>(restored.storage_spec());
            ASSERT_NE(nullptr, spec);
            EXPECT_EQ(concurrency, spec->allocate_concurrency());
            std::string invalid_fields;
            EXPECT_TRUE(restored.ValidateRequiredFields(invalid_fields)) << invalid_fields;

            proto::admin::StorageConfig round_trip;
            ProtoConvert::StorageConfigToProto(restored, &round_trip);
            EXPECT_EQ(storage_type, round_trip.storage_type());
            EXPECT_EQ(concurrency, round_trip.tair_mem_pool().allocate_concurrency());
        }

        for (int32_t concurrency : {-1, 65}) {
            proto_spec->set_allocate_concurrency(concurrency);
            StorageConfig restored;
            ProtoConvert::StorageFromProto(&config, restored);
            std::string invalid_fields;
            EXPECT_FALSE(restored.ValidateRequiredFields(invalid_fields));
            EXPECT_NE(std::string::npos, invalid_fields.find("allocate_concurrency"));
        }
    }
}
} // namespace kv_cache_manager
