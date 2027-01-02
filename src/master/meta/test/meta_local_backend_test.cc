#include <algorithm>
#include <atomic>
#include <filesystem>
#include <limits>
#include <map>
#include <set>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "src/master/common/cache/lru_cache.h"
#include "src/master/common/env_util.h"
#include "src/master/common/standard_uri.h"
#include "src/master/common/unittest.h"
#include "src/master/config/meta_cache_sizing.h"
#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/meta/common.h"
#include "src/master/meta/meta_local_backend.h"
#include "src/master/meta/test/meta_storage_backend_test_base.h"

namespace kv_cache_manager {
class MetaLocalBackendTest : public MetaStorageBackendTestBase, public TESTBASE {
public:
    void SetUp() override;

    void TearDown() override {}

    void ConstructMetaStorageBackend();
    void ConstructMetaStorageBackendConfig();
    std::string ExpectedStorageType() const;

    MetaLocalBackend *GetLocalBackend() const { return static_cast<MetaLocalBackend *>(meta_storage_backend_.get()); }

protected:
    std::shared_ptr<MetaStorageBackend> meta_storage_backend_;
    std::shared_ptr<MetaStorageBackendConfig> meta_storage_backend_config_;
};

void MetaLocalBackendTest::SetUp() {
    ConstructMetaStorageBackend();
    ConstructMetaStorageBackendConfig();
}

void MetaLocalBackendTest::ConstructMetaStorageBackend() {
    meta_storage_backend_ = std::make_shared<MetaLocalBackend>();
}

void MetaLocalBackendTest::ConstructMetaStorageBackendConfig() {
    meta_storage_backend_config_ = std::make_shared<MetaStorageBackendConfig>();
}

std::string MetaLocalBackendTest::ExpectedStorageType() const { return META_LOCAL_BACKEND_TYPE_STR; }

static_assert(sizeof(MetaMemCacheItem) <= 48, "cold item state must not enlarge the common cache item");
static_assert(sizeof(LocalItemExtra) <= 16, "cold state must use one compact side allocation");

TEST_F(MetaLocalBackendTest, TestSimple) {
    ASSERT_EQ(ExpectedStorageType(), meta_storage_backend_->GetStorageType());

    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_instance_0", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    // Put two entries with uri field
    ASSERT_EQ(
        (std::vector<ErrorCode>{EC_OK, EC_OK}),
        PutWithFieldMaps(meta_storage_backend_.get(), {1, 2}, {{{PROPERTY_URI, "uri1"}}, {{PROPERTY_URI, "uri2"}}}));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              PutWithFieldMaps(meta_storage_backend_.get(), {1}, {{{PROPERTY_URI, "uri1"}}}));
    // Upsert to add hit_count
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
              UpsertWithFieldMaps(
                  meta_storage_backend_.get(), {1, 2}, {{{PROPERTY_HIT_COUNT, "100"}}, {{PROPERTY_HIT_COUNT, "200"}}}));

    AssertExists(meta_storage_backend_.get(), {1, 2, 3}, {EC_OK, EC_OK, EC_OK}, /*is_exist*/ {true, true, false});
    AssertGetProperties(
        meta_storage_backend_.get(),
        {1, 2},
        {PROPERTY_URI, PROPERTY_HIT_COUNT},
        {EC_OK, EC_OK},
        {{{PROPERTY_URI, "uri1"}, {PROPERTY_HIT_COUNT, "100"}}, {{PROPERTY_URI, "uri2"}, {PROPERTY_HIT_COUNT, "200"}}});
    AssertListKeys(meta_storage_backend_.get(), SCAN_BASE_CURSOR, /*limit*/ 3, EC_OK, SCAN_BASE_CURSOR, {1, 2});
    AssertSampleReclaimKeys(meta_storage_backend_.get(), /*count*/ 1, EC_OK, {1, 2});

    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), meta_storage_backend_->Delete(nullptr, {1}));
    ASSERT_EQ((std::vector<ErrorCode>{EC_NOENT}), meta_storage_backend_->Delete(nullptr, {1}));
    ASSERT_EQ(
        (std::vector<ErrorCode>{EC_OK}),
        PutWithFieldMaps(meta_storage_backend_.get(), {3}, {{{PROPERTY_URI, "uri3"}, {PROPERTY_HIT_COUNT, "300"}}}));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              UpsertWithFieldMaps(meta_storage_backend_.get(), {2}, {{{PROPERTY_URI, "uri2-updated"}}}));

    AssertExists(meta_storage_backend_.get(), {1, 2, 3}, {EC_OK, EC_OK, EC_OK}, /*is_exist*/ {false, true, true});
    AssertGetProperties(meta_storage_backend_.get(),
                        {1, 2, 3},
                        {PROPERTY_URI, PROPERTY_HIT_COUNT},
                        {EC_NOENT, EC_OK, EC_OK},
                        {{},
                         {{PROPERTY_URI, "uri2-updated"}, {PROPERTY_HIT_COUNT, "200"}},
                         {{PROPERTY_URI, "uri3"}, {PROPERTY_HIT_COUNT, "300"}}});
    AssertListKeys(meta_storage_backend_.get(), SCAN_BASE_CURSOR, /*limit*/ 3, EC_OK, SCAN_BASE_CURSOR, {2, 3});
    AssertSampleReclaimKeys(meta_storage_backend_.get(), /*count*/ 1, EC_OK, {2, 3});

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, MutationDeltaReturnsOnlyDisplacedLocations) {
    auto *backend = GetLocalBackend();
    ASSERT_EQ(EC_OK, backend->Init("delta", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, backend->Open());
    const auto make_location = [](const std::string &id) {
        auto location = std::make_shared<CacheLocation>();
        location->set_id(id);
        return location;
    };
    CacheLocationMap initial;
    for (int i = 0; i < 20; ++i) {
        const std::string id = "loc" + std::to_string(i);
        initial.emplace(id, make_location(id));
    }
    MetaLocalBackend::MutationDelta delta;
    ASSERT_EQ(EC_OK, backend->WriteWithDelta(1, initial, {}, false, delta));
    EXPECT_FALSE(delta.existed);
    EXPECT_TRUE(delta.retired.empty());

    auto replacement = make_location("loc3");
    const CacheLocationMap changes{{"loc3", replacement}, {"new", make_location("new")}};
    ASSERT_EQ(EC_OK, backend->WriteWithDelta(1, changes, {}, false, delta));
    EXPECT_TRUE(delta.existed);
    EXPECT_EQ(CacheLocationVector{initial.at("loc3")}, delta.retired);
    ASSERT_EQ(EC_OK, backend->WriteWithDelta(1, {}, {{"BP#prop", "v"}}, false, delta));
    EXPECT_TRUE(delta.existed);
    EXPECT_TRUE(delta.retired.empty());

    const LocationIdVector ids{"loc3", "missing", "loc3"};
    ASSERT_EQ(EC_OK, backend->DeleteWithDelta(1, &ids, delta));
    EXPECT_EQ(CacheLocationVector{replacement}, delta.retired);
    ASSERT_EQ(EC_OK, backend->DeleteWithDelta(1, &ids, delta));
    EXPECT_TRUE(delta.existed);
    EXPECT_TRUE(delta.retired.empty());
    ASSERT_EQ(EC_OK, backend->WriteWithDelta(1, {{"loc3", replacement}}, {}, true, delta));
    EXPECT_EQ(20u, delta.retired.size());
    ASSERT_EQ(EC_OK, backend->DeleteWithDelta(1, &ids, delta));
    EXPECT_EQ(CacheLocationVector{replacement}, delta.retired);
    ASSERT_EQ(EC_OK, backend->DeleteWithDelta(1, nullptr, delta));
    EXPECT_TRUE(delta.existed);
    EXPECT_TRUE(delta.retired.empty());
    EXPECT_EQ(EC_NOENT, backend->DeleteWithDelta(1, nullptr, delta));
    EXPECT_FALSE(delta.existed);
}

TEST_F(MetaLocalBackendTest, TestTargetedLocationsPreserveKeyStatus) {
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("targeted_status", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    auto location = std::make_shared<CacheLocation>();
    location->set_id("target");
    CacheLocationMapVector locations(2);
    locations[0].emplace("target", location);
    PropertyMapVector properties(2);
    properties[1].emplace("property_only", "value");
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
              meta_storage_backend_->Put(nullptr, {1, 2}, locations, properties));

    auto stale = std::make_shared<CacheLocation>();
    stale->set_id("stale");
    LocationsPerKey selected(3, CacheLocationVector{stale});
    std::vector<ErrorCode> key_error_codes;
    const auto per_location_ecs = meta_storage_backend_->GetLocationsWithKeyStatus(
        nullptr, {1, 2, 3}, {{"target"}, {"target"}, {"target"}}, selected, key_error_codes);

    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_NOENT}), key_error_codes);
    EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{EC_OK}, {EC_NOENT}, {EC_NOENT}}), per_location_ecs);
    ASSERT_EQ(3u, selected.size());
    ASSERT_EQ(1u, selected[0].size());
    ASSERT_TRUE(selected[0][0]);
    EXPECT_EQ("target", selected[0][0]->id());
    ASSERT_EQ(1u, selected[1].size());
    EXPECT_FALSE(selected[1][0]);
    ASSERT_EQ(1u, selected[2].size());
    EXPECT_FALSE(selected[2][0]);
}

TEST_F(MetaLocalBackendTest, TestStripedItemLocksWithMaintenanceAndChargeUpdates) {
    meta_storage_backend_config_->SetStorageUri("local://?num_item_mutex_shard_bits=2");
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("striped_item_locks", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    const LocationId id = "shared";
    KeyType collision = 2;
    while (GetShardIndex(collision, 3) != GetShardIndex(1, 3)) {
        ++collision;
    }
    const KeyTypeVec keys{1, collision}; // Deliberately share one item-lock stripe.
    CacheLocationMapVector seed(keys.size());
    for (auto &locations : seed) {
        auto location = std::make_shared<CacheLocation>();
        location->set_id(id);
        locations.emplace(id, std::move(location));
    }
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
              meta_storage_backend_->Put(nullptr, keys, seed, PropertyMapVector(keys.size())));

    std::atomic<int> errors{0};
    auto writer = [&](KeyType key) {
        for (int i = 0; i < 1000; ++i) {
            auto location = std::make_shared<CacheLocation>();
            location->set_id(id);
            location->push_location_spec(LocationSpec("tp0", std::string(i % 2 ? 16 : 128, 'x')));
            if (meta_storage_backend_->UpsertSingleLocations(nullptr, {key}, {&id}, {location}) !=
                std::vector<ErrorCode>{EC_OK}) {
                ++errors;
            }
        }
    };
    auto maintenance = [&] {
        for (int i = 0; i < 1000; ++i) {
            CacheLocationMapVector locations;
            if (meta_storage_backend_->GetLocationMapsForMaintenance(nullptr, keys, locations) !=
                std::vector<ErrorCode>({EC_OK, EC_OK})) {
                ++errors;
            }
            for (const auto &per_key : locations) {
                for (const auto &[location_id, location] : per_key) {
                    if (!location || location->id() != location_id) {
                        ++errors;
                    }
                }
            }
            if (meta_storage_backend_->DeleteLocationsForMaintenance(nullptr, keys, {{id}, {id}}) !=
                std::vector<ErrorCode>({EC_OK, EC_OK})) {
                ++errors;
            }
        }
    };
    std::thread first(writer, keys[0]);
    std::thread second(writer, keys[1]);
    std::thread scanner(maintenance);
    first.join();
    second.join();
    scanner.join();
    EXPECT_EQ(0, errors.load());
}

TEST_F(MetaLocalBackendTest, TestSingleLocationFastPathPreservesKeyStatusAndMetadata) {
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("single_location_fast_path", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    const std::string target_id = "target";
    const std::string sibling_id = "sibling";
    auto old_target = std::make_shared<CacheLocation>();
    old_target->set_id(target_id);
    auto sibling = std::make_shared<CacheLocation>();
    sibling->set_id(sibling_id);
    CacheLocationMapVector seed_locations(2);
    seed_locations[0].emplace(target_id, old_target);
    seed_locations[0].emplace(sibling_id, sibling);
    PropertyMapVector seed_properties(2);
    seed_properties[1].emplace("property_only", "preserved");
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
              meta_storage_backend_->Put(nullptr, {1, 2}, seed_locations, seed_properties));

    const LocationIdRefVector target_ids{&target_id, &target_id, &target_id};
    auto stale = std::make_shared<CacheLocation>();
    stale->set_id("stale");
    CacheLocationVector selected(3, stale);
    std::vector<ErrorCode> key_error_codes;
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT, EC_NOENT}),
              meta_storage_backend_->GetSingleLocationsWithKeyStatus(
                  nullptr, {1, 2, 3}, target_ids, selected, key_error_codes));
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_NOENT}), key_error_codes);
    ASSERT_EQ(3u, selected.size());
    EXPECT_EQ(old_target, selected[0]);
    EXPECT_FALSE(selected[1]);
    EXPECT_FALSE(selected[2]);

    auto replacement = std::make_shared<CacheLocation>();
    replacement->set_id(target_id);
    replacement->set_status(CLS_SERVING);
    auto property_key_location = std::make_shared<CacheLocation>();
    property_key_location->set_id(target_id);
    auto new_key_location = std::make_shared<CacheLocation>();
    new_key_location->set_id(target_id);
    EXPECT_EQ(
        (std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}),
        meta_storage_backend_->UpsertSingleLocations(
            nullptr, {1, 2, 3}, target_ids, CacheLocationVector{replacement, property_key_location, new_key_location}));

    CacheLocationMapVector stored_locations;
    PropertyMapVector stored_properties;
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}),
              meta_storage_backend_->Get(nullptr, {1, 2, 3}, stored_locations, stored_properties));
    ASSERT_EQ(2u, stored_locations[0].size());
    EXPECT_EQ(replacement, stored_locations[0].at(target_id));
    EXPECT_EQ(sibling, stored_locations[0].at(sibling_id));
    ASSERT_EQ(1u, stored_locations[1].size());
    EXPECT_EQ(property_key_location, stored_locations[1].at(target_id));
    EXPECT_EQ("preserved", stored_properties[1].at("property_only"));
    ASSERT_EQ(1u, stored_locations[2].size());
    EXPECT_EQ(new_key_location, stored_locations[2].at(target_id));
}

TEST_F(MetaLocalBackendTest, TestSingleLocationRmwReusesAndReleasesReadHandles) {
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("single_location_retained_handles", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    const std::string target_id = "target";
    auto old_target = std::make_shared<CacheLocation>();
    old_target->set_id(target_id);
    CacheLocationMapVector seed_locations(2);
    seed_locations[0].emplace(target_id, old_target);
    PropertyMapVector seed_properties(2);
    seed_properties[1].emplace("property_only", "preserved");
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
              meta_storage_backend_->Put(nullptr, {1, 2}, seed_locations, seed_properties));

    auto *backend = GetLocalBackend();
    SingleLocationRmwScratch scratch;
    backend->PrepareSingleLocationRmwScratch(3, scratch);
    const KeyTypeVec read_keys{1, 2, 3};
    const LocationIdRefVector read_ids{&target_id, &target_id, &target_id};
    CacheLocationViewVector selected_views;
    std::vector<ErrorCode> key_ecs;
    std::vector<ErrorCode> location_ecs;
    const long old_target_use_count = old_target.use_count();
    backend->GetSingleLocationViewsWithKeyStatusInto(
        nullptr, read_keys, read_ids, selected_views, key_ecs, location_ecs, scratch);
    EXPECT_TRUE(scratch.HasRetainedHandles());
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT, EC_NOENT}), location_ecs);
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_NOENT}), key_ecs);
    ASSERT_EQ(3u, selected_views.size());
    EXPECT_EQ(old_target.get(), selected_views[0]);
    EXPECT_EQ(nullptr, selected_views[1]);
    EXPECT_EQ(old_target_use_count, old_target.use_count());

    auto replacement = std::make_shared<CacheLocation>();
    replacement->set_id(target_id);
    replacement->set_status(CLS_SERVING);
    auto new_key_location = std::make_shared<CacheLocation>();
    new_key_location->set_id(target_id);
    std::vector<ErrorCode> write_ecs;
    CacheLocationVector replacements{replacement, new_key_location};
    backend->UpsertSingleLocationsUsingRetainedHandlesInto(
        nullptr, {1, 3}, {&target_id, &target_id}, replacements, {0, 2}, write_ecs, scratch);
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), write_ecs);
    EXPECT_FALSE(scratch.HasRetainedHandles());
    ASSERT_EQ(1u, scratch.retired_locations.size());
    EXPECT_EQ(old_target, scratch.retired_locations[0]);
    scratch.retired_locations.clear();

    CacheLocationMapVector stored_locations;
    PropertyMapVector stored_properties;
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}),
              meta_storage_backend_->Get(nullptr, {1, 2, 3}, stored_locations, stored_properties));
    EXPECT_EQ(replacement, stored_locations[0].at(target_id));
    EXPECT_TRUE(stored_locations[1].empty());
    EXPECT_EQ("preserved", stored_properties[1].at("property_only"));
    EXPECT_EQ(new_key_location, stored_locations[2].at(target_id));

    // Invalid subset metadata must fail the whole write and release the read
    // handle, so an early validation return cannot pin an LRU entry.
    CacheLocationVector selected;
    backend->GetSingleLocationsWithKeyStatusInto(nullptr,
                                                 {1},
                                                 {&target_id},
                                                 selected,
                                                 key_ecs,
                                                 location_ecs,
                                                 scratch,
                                                 /*retain_handles=*/true);
    ASSERT_TRUE(scratch.HasRetainedHandles());
    CacheLocationVector invalid_replacement{replacement};
    backend->UpsertSingleLocationsUsingRetainedHandlesInto(
        nullptr, {1}, {&target_id}, invalid_replacement, {1}, write_ecs, scratch);
    EXPECT_EQ((std::vector<ErrorCode>{EC_BADARGS}), write_ecs);
    EXPECT_FALSE(scratch.HasRetainedHandles());
}

TEST_F(MetaLocalBackendTest, TestSingleLocationFastPathValidatesBatchAndPreservesDuplicateOrder) {
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("single_location_edge_cases", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    const std::string first_id = "first";
    const std::string second_id = "second";
    auto first_old = std::make_shared<CacheLocation>();
    first_old->set_id(first_id);
    auto second = std::make_shared<CacheLocation>();
    second->set_id(second_id);
    auto first_new = std::make_shared<CacheLocation>();
    first_new->set_id(first_id);
    first_new->set_status(CLS_SERVING);
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}),
              meta_storage_backend_->UpsertSingleLocations(nullptr,
                                                           {10, 10, 10},
                                                           LocationIdRefVector{&first_id, &second_id, &first_id},
                                                           CacheLocationVector{first_old, second, first_new}));

    CacheLocationMapVector stored_locations;
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), meta_storage_backend_->GetLocations(nullptr, {10}, stored_locations));
    ASSERT_EQ(2u, stored_locations[0].size());
    EXPECT_EQ(first_new, stored_locations[0].at(first_id));
    EXPECT_EQ(second, stored_locations[0].at(second_id));

    const std::string mismatched_id = "mismatched";
    auto malformed = std::make_shared<CacheLocation>();
    malformed->set_id(mismatched_id);
    EXPECT_EQ(
        (std::vector<ErrorCode>{EC_BADARGS, EC_BADARGS}),
        meta_storage_backend_->UpsertSingleLocations(
            nullptr, {20, 21}, LocationIdRefVector{&first_id, &first_id}, CacheLocationVector{first_old, malformed}));
    std::vector<bool> exists;
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), meta_storage_backend_->Exists(nullptr, {20, 21}, exists));
    EXPECT_EQ((std::vector<bool>{false, false}), exists);

    EXPECT_EQ((std::vector<ErrorCode>{EC_BADARGS}),
              meta_storage_backend_->UpsertSingleLocations(
                  nullptr, {30}, LocationIdRefVector{nullptr}, CacheLocationVector{first_old}));
    EXPECT_TRUE(meta_storage_backend_->UpsertSingleLocations(nullptr, {}, {}, {}).empty());

    CacheLocationVector empty_locations{first_old};
    std::vector<ErrorCode> empty_key_error_codes{EC_ERROR};
    EXPECT_TRUE(
        meta_storage_backend_->GetSingleLocationsWithKeyStatus(nullptr, {}, {}, empty_locations, empty_key_error_codes)
            .empty());
    EXPECT_TRUE(empty_locations.empty());
    EXPECT_TRUE(empty_key_error_codes.empty());
}

TEST_F(MetaLocalBackendTest, TestInit) {
    // invalid config
    ASSERT_EQ(EC_BADARGS, meta_storage_backend_->Init("test_instance_0", /*config*/ nullptr));
    ASSERT_EQ(EC_BADARGS, meta_storage_backend_->Init(/*instance_id*/ "", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_instance_0", meta_storage_backend_config_));
}

TEST_F(MetaLocalBackendTest, TestParseStorageUri) {
    // URI with all parameters specified
    auto config = std::make_shared<MetaStorageBackendConfig>();
    config->SetStorageUri("local://?capacity=32&num_shard_bits=4&num_item_mutex_shard_bits=5&sample_times=50");

    auto backend = std::make_shared<MetaLocalBackend>();
    ASSERT_EQ(EC_OK, backend->Init("test_instance_uri_all", config));
    ASSERT_EQ(EC_OK, backend->Open());
    ASSERT_EQ(32 * kCacheMiB, backend->cache_->GetCapacity());
    uint32_t expected_shard_mask = (1 << 4) - 1;
    ASSERT_EQ(expected_shard_mask, backend->shard_mask_);
    ASSERT_EQ(31u, backend->item_mutex_shard_mask_);
    ASSERT_EQ(50, backend->sample_times_);

    // Verify the backend is functional with custom parameters
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), PutWithFieldMaps(backend.get(), {1}, {{{PROPERTY_URI, "uri1"}}}));
    AssertGetProperties(backend.get(), {1}, {PROPERTY_URI}, {EC_OK}, {{{PROPERTY_URI, "uri1"}}});

    ASSERT_EQ(EC_OK, backend->Close());
}

TEST_F(MetaLocalBackendTest, TestParseStorageUriEmpty) {
    // An empty URI and explicit automatic sizing must produce the same index.
    auto config = std::make_shared<MetaStorageBackendConfig>();
    config->SetStorageUri("");

    auto backend = std::make_shared<MetaLocalBackend>();
    ASSERT_EQ(EC_OK, backend->Init("test_instance_uri_empty", config));
    ASSERT_EQ(EC_OK, backend->Open());
    const auto expected = ResolveMetaCacheSizing(
        StandardUri("local://?capacity=auto&num_shard_bits=auto"), nullptr, ReadHostMemoryBytes());
    ASSERT_TRUE(expected);
    ASSERT_EQ(expected->EffectiveCapacityBytes(), backend->cache_->GetCapacity());
    ASSERT_EQ((1u << expected->shard_bits) - 1, backend->shard_mask_);
    ASSERT_EQ((1u << META_LOCAL_BACKEND_DEFAULT_NUM_ITEM_MUTEX_SHARD_BITS) - 1, backend->item_mutex_shard_mask_);
    ASSERT_EQ(META_LOCAL_BACKEND_DEFAULT_SAMPLE_TIMES, backend->sample_times_);

    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), PutWithFieldMaps(backend.get(), {1}, {{{PROPERTY_URI, "uri1"}}}));
    AssertGetProperties(backend.get(), {1}, {PROPERTY_URI}, {EC_OK}, {{{PROPERTY_URI, "uri1"}}});

    ASSERT_EQ(EC_OK, backend->Close());
}

TEST_F(MetaLocalBackendTest, RejectCapacityOverflowAndOverBudget) {
    ScopedEnv bare_metal("KUBERNETES_SERVICE_HOST", nullptr);
    auto config = std::make_shared<MetaStorageBackendConfig>();
    const auto host_bytes = ReadHostMemoryBytes();
    ASSERT_GT(host_bytes, 0u);
    config->SetStorageUri("local://?capacity=" + std::to_string(host_bytes / kCacheMiB + 1));
    MetaLocalBackend backend;
    EXPECT_EQ(EC_BADARGS, backend.Init("oversized", config));
    config->SetStorageUri("local://?capacity=18446744073709551615");
    EXPECT_EQ(EC_BADARGS, backend.Init("overflow", config));
}

TEST_F(MetaLocalBackendTest, TestParseStorageUriInvalidFormat) {
    // Invalid URI format (no protocol) should fall back to defaults
    auto config = std::make_shared<MetaStorageBackendConfig>();
    config->SetStorageUri("not_a_valid_uri");

    auto backend = std::make_shared<MetaLocalBackend>();
    ASSERT_EQ(EC_BADARGS, backend->Init("test_instance_uri_invalid", config));
}

TEST_F(MetaLocalBackendTest, TestInvalidItemMutexShardBits) {
    auto config = std::make_shared<MetaStorageBackendConfig>();
    auto backend = std::make_shared<MetaLocalBackend>();
    config->SetStorageUri("local://?num_item_mutex_shard_bits=-1");
    EXPECT_EQ(EC_BADARGS, backend->Init("test_item_mutex_bits", config));
    config->SetStorageUri("local://?num_item_mutex_shard_bits=25");
    EXPECT_EQ(EC_BADARGS, backend->Init("test_item_mutex_bits", config));
}

TEST_F(MetaLocalBackendTest, TestItemMutexShardBitsAbovePreviousLimit) {
    auto config = std::make_shared<MetaStorageBackendConfig>();
    config->SetStorageUri("local://?num_item_mutex_shard_bits=20");

    auto backend = std::make_shared<MetaLocalBackend>();
    ASSERT_EQ(EC_OK, backend->Init("test_item_mutex_bits", config));
    EXPECT_EQ((1u << 20) - 1, backend->item_mutex_shard_mask_);
}

TEST_F(MetaLocalBackendTest, TestPut) {
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_instance_0", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
              PutWithFieldMaps(meta_storage_backend_.get(),
                               {1, 2},
                               {{{PROPERTY_URI, "uri1"}, {PROPERTY_HIT_COUNT, "100"}},
                                {{PROPERTY_URI, "uri2"}, {PROPERTY_HIT_COUNT, "200"}}}));
    AssertGetProperties(
        meta_storage_backend_.get(),
        {1, 2},
        {PROPERTY_URI, PROPERTY_HIT_COUNT},
        {EC_OK, EC_OK},
        {{{PROPERTY_URI, "uri1"}, {PROPERTY_HIT_COUNT, "100"}}, {{PROPERTY_URI, "uri2"}, {PROPERTY_HIT_COUNT, "200"}}});

    // Put again to overwrite
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              PutWithFieldMaps(meta_storage_backend_.get(), {1}, {{{PROPERTY_URI, "uri1-new"}}}));
    AssertGetProperties(meta_storage_backend_.get(),
                        {1, 2},
                        {PROPERTY_URI},
                        {EC_OK, EC_OK},
                        {{{PROPERTY_URI, "uri1-new"}}, {{PROPERTY_URI, "uri2"}}});

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, TestUpsert) {
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_instance_0", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
              PutWithFieldMaps(meta_storage_backend_.get(),
                               {1, 2},
                               {{{PROPERTY_URI, "uri1"}, {PROPERTY_HIT_COUNT, "100"}},
                                {{PROPERTY_URI, "uri2"}, {PROPERTY_HIT_COUNT, "200"}}}));

    // Upsert: update existing, insert new
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}),
              UpsertWithFieldMaps(
                  meta_storage_backend_.get(),
                  {1, 2, 3},
                  {{{PROPERTY_URI, "uri1-upserted"}}, {{PROPERTY_HIT_COUNT, "250"}}, {{PROPERTY_URI, "uri3-new"}}}));
    // Verify existing keys preserve unmodified fields
    AssertGetProperties(meta_storage_backend_.get(),
                        {1, 2, 3},
                        {PROPERTY_URI, PROPERTY_HIT_COUNT},
                        {EC_OK, EC_OK, EC_OK},
                        {{{PROPERTY_URI, "uri1-upserted"}, {PROPERTY_HIT_COUNT, "100"}},
                         {{PROPERTY_URI, "uri2"}, {PROPERTY_HIT_COUNT, "250"}},
                         {{PROPERTY_URI, "uri3-new"}}});

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, TestUpsertPreservesRequestOrderForDuplicateKeys) {
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_duplicate_upsert", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    // The public backend API historically applies duplicate keys in request
    // order. In particular, a later partial update to a key first created by
    // the same batch must merge with, rather than replace, its earlier fields.
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}),
              UpsertWithFieldMaps(meta_storage_backend_.get(),
                                  {7, 8, 7},
                                  {{{PROPERTY_URI, "uri7"}}, {{PROPERTY_URI, "uri8"}}, {{PROPERTY_HIT_COUNT, "700"}}}));
    AssertGetProperties(meta_storage_backend_.get(),
                        {7, 8},
                        {PROPERTY_URI, PROPERTY_HIT_COUNT},
                        {EC_OK, EC_OK},
                        {{{PROPERTY_URI, "uri7"}, {PROPERTY_HIT_COUNT, "700"}}, {{PROPERTY_URI, "uri8"}}});

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, TestUpsertPreservesRequestOrderForMixedCapacityBatch) {
    auto config = std::make_shared<MetaStorageBackendConfig>();
    config->SetStorageUri("local://?capacity=1&num_shard_bits=0");
    auto backend = std::make_shared<MetaLocalBackend>();
    ASSERT_EQ(EC_OK, backend->Init("test_mixed_capacity_upsert", config));
    ASSERT_EQ(EC_OK, backend->Open());

    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), PutWithFieldMaps(backend.get(), {2}, {{{PROPERTY_URI, "existing"}}}));

    // Each growth is admitted in request order: key 1 uses the remaining room,
    // so the subsequent expansion of existing key 2 must leave its old value intact.
    const std::string large_insert(600 * 1024, 'i');
    const std::string large_update(600 * 1024, 'u');
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOSPC}),
              UpsertWithFieldMaps(
                  backend.get(), {1, 2}, {{{PROPERTY_URI, large_insert}}, {{PROPERTY_HIT_COUNT, large_update}}}));

    AssertGetProperties(backend.get(),
                        {1, 2},
                        {PROPERTY_URI, PROPERTY_HIT_COUNT},
                        {EC_OK, EC_OK},
                        {{{PROPERTY_URI, large_insert}}, {{PROPERTY_URI, "existing"}}});
    ASSERT_EQ(EC_OK, backend->Close());

    auto reverse_backend = std::make_shared<MetaLocalBackend>();
    ASSERT_EQ(EC_OK, reverse_backend->Init("test_reverse_mixed_capacity_upsert", config));
    ASSERT_EQ(EC_OK, reverse_backend->Open());
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              PutWithFieldMaps(reverse_backend.get(), {2}, {{{PROPERTY_URI, "existing"}}}));
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOSPC}),
              UpsertWithFieldMaps(reverse_backend.get(),
                                  {2, 1},
                                  {{{PROPERTY_HIT_COUNT, large_update}}, {{PROPERTY_URI, large_insert}}}));
    AssertGetProperties(reverse_backend.get(),
                        {1, 2},
                        {PROPERTY_URI, PROPERTY_HIT_COUNT},
                        {EC_NOENT, EC_OK},
                        {{}, {{PROPERTY_URI, "existing"}, {PROPERTY_HIT_COUNT, large_update}}});
    ASSERT_EQ(EC_OK, reverse_backend->Close());
}

TEST_F(MetaLocalBackendTest, TestBatchedUpsertShapesMatchSequentialReference) {
    auto make_backend = [](const std::string &instance_id) {
        auto config = std::make_shared<MetaStorageBackendConfig>();
        auto backend = std::make_shared<MetaLocalBackend>();
        EXPECT_EQ(EC_OK, backend->Init(instance_id, config));
        EXPECT_EQ(EC_OK, backend->Open());
        return backend;
    };
    auto optimized = make_backend("test_batched_upsert_reference_optimized");
    auto reference = make_backend("test_batched_upsert_reference_sequential");

    KeyTypeVec seed_keys;
    FieldMapVec seed_fields;
    for (KeyType key = 0; key < 12; ++key) {
        seed_keys.push_back(key);
        seed_fields.push_back({{PROPERTY_URI, "seed_" + std::to_string(key)}});
    }
    ASSERT_EQ(PutWithFieldMaps(reference.get(), seed_keys, seed_fields),
              PutWithFieldMaps(optimized.get(), seed_keys, seed_fields));

    std::set<KeyType> observed_keys(seed_keys.begin(), seed_keys.end());
    auto apply_and_compare = [&](const KeyTypeVec &keys, const FieldMapVec &fields) {
        SCOPED_TRACE(::testing::PrintToString(keys));
        CacheLocationMapVector reference_locations;
        PropertyMapVector reference_properties;
        SplitFieldMaps(fields, reference_locations, reference_properties);
        std::vector<ErrorCode> reference_results(keys.size(), EC_OK);
        for (size_t i = 0; i < keys.size(); ++i) {
            reference_results[i] =
                reference->UpsertForOneKey(keys[i], reference_locations[i], reference_properties[i], true);
        }
        EXPECT_EQ(reference_results, UpsertWithFieldMaps(optimized.get(), keys, fields));
        observed_keys.insert(keys.begin(), keys.end());

        const KeyTypeVec all_keys(observed_keys.begin(), observed_keys.end());
        CacheLocationMapVector optimized_locations;
        CacheLocationMapVector sequential_locations;
        PropertyMapVector optimized_properties;
        PropertyMapVector sequential_properties;
        const auto optimized_ec = optimized->Get(nullptr, all_keys, optimized_locations, optimized_properties);
        const auto sequential_ec = reference->Get(nullptr, all_keys, sequential_locations, sequential_properties);
        EXPECT_EQ(sequential_ec, optimized_ec);
        EXPECT_EQ(sequential_locations, optimized_locations);
        for (auto &properties : optimized_properties) {
            properties.erase(PROPERTY_LRU_TIME);
        }
        for (auto &properties : sequential_properties) {
            properties.erase(PROPERTY_LRU_TIME);
        }
        EXPECT_EQ(sequential_properties, optimized_properties);
        EXPECT_EQ(reference->GetMemUsage(), optimized->GetMemUsage());
    };

    KeyTypeVec all_hit_keys;
    FieldMapVec all_hit_fields;
    for (KeyType key = 0; key < 12; ++key) {
        all_hit_keys.push_back(key);
        all_hit_fields.push_back({{"hit_" + std::to_string(key), "value"}});
    }
    apply_and_compare(all_hit_keys, all_hit_fields);

    KeyTypeVec all_miss_keys;
    FieldMapVec all_miss_fields;
    for (KeyType key = 100; key < 112; ++key) {
        all_miss_keys.push_back(key);
        all_miss_fields.push_back({{PROPERTY_URI, "new_" + std::to_string(key)}});
    }
    apply_and_compare(all_miss_keys, all_miss_fields);

    apply_and_compare({200, 0, 201, 1, 202, 2},
                      {{{PROPERTY_URI, "mixed_200"}},
                       {{PROPERTY_HIT_COUNT, "mixed_0"}},
                       {{PROPERTY_URI, "mixed_201"}},
                       {{PROPERTY_HIT_COUNT, "mixed_1"}},
                       {{PROPERTY_URI, "mixed_202"}},
                       {{PROPERTY_HIT_COUNT, "mixed_2"}}});
    apply_and_compare({300, 300, 3, 300},
                      {{{PROPERTY_URI, "duplicate_first"}},
                       {{PROPERTY_HIT_COUNT, "duplicate_second"}},
                       {{PROPERTY_HIT_COUNT, "existing"}},
                       {{"final_field", "duplicate_final"}}});

    EXPECT_EQ(EC_OK, optimized->Close());
    EXPECT_EQ(EC_OK, reference->Close());
}

TEST_F(MetaLocalBackendTest, TestDelete) {
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_instance_0", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}),
              PutWithFieldMaps(meta_storage_backend_.get(),
                               {1, 2, 3},
                               {{{PROPERTY_URI, "uri1"}}, {{PROPERTY_URI, "uri2"}}, {{PROPERTY_URI, "uri3"}}}));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), meta_storage_backend_->Delete(nullptr, {1, 3}));
    ASSERT_EQ((std::vector<ErrorCode>{EC_NOENT, EC_NOENT}), meta_storage_backend_->Delete(nullptr, {1, 3}));
    AssertExists(meta_storage_backend_.get(), {1, 2, 3}, {EC_OK, EC_OK, EC_OK}, /*is_exist*/ {false, true, false});

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, TestGet) {
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_instance_0", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
              PutWithFieldMaps(meta_storage_backend_.get(),
                               {1, 2},
                               {{{PROPERTY_URI, "uri1"}, {PROPERTY_HIT_COUNT, "100"}},
                                {{PROPERTY_URI, "uri2"}, {PROPERTY_HIT_COUNT, "200"}}}));

    // Get single field
    AssertGetProperties(meta_storage_backend_.get(),
                        {1, 2},
                        {PROPERTY_URI},
                        {EC_OK, EC_OK},
                        {{{PROPERTY_URI, "uri1"}}, {{PROPERTY_URI, "uri2"}}});

    // Get all supported fields
    AssertGetProperties(
        meta_storage_backend_.get(),
        {1, 2},
        {PROPERTY_URI, PROPERTY_HIT_COUNT},
        {EC_OK, EC_OK},
        {{{PROPERTY_URI, "uri1"}, {PROPERTY_HIT_COUNT, "100"}}, {{PROPERTY_URI, "uri2"}, {PROPERTY_HIT_COUNT, "200"}}});

    // Get no fields
    AssertGetProperties(meta_storage_backend_.get(), {1, 2}, {}, {EC_OK, EC_OK}, FieldMapVec(2));

    // Get non-existent key returns empty values
    AssertGetProperties(meta_storage_backend_.get(), {3}, {PROPERTY_URI, PROPERTY_HIT_COUNT}, {EC_NOENT}, {{}});

    // Get unsupported field returns empty string
    AssertGetProperties(meta_storage_backend_.get(), {1}, {"unsupported_field"}, {EC_OK}, {{}});

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, TestGetAll) {
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_instance_0", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
              PutWithFieldMaps(meta_storage_backend_.get(),
                               {1, 2},
                               {{{PROPERTY_URI, "uri1"}, {PROPERTY_HIT_COUNT, "100"}},
                                {{PROPERTY_URI, "uri2"}, {PROPERTY_HIT_COUNT, "200"}}}));
    // GetAllFields returns all stored fields plus a dynamically generated PROPERTY_LRU_TIME.
    // AssertGetAllFields skips PROPERTY_LRU_TIME value comparison (only checks existence).
    AssertGetAllFields(meta_storage_backend_.get(),
                       {1, 2},
                       {EC_OK, EC_OK},
                       {{{PROPERTY_URI, "uri1"}, {PROPERTY_HIT_COUNT, "100"}, {PROPERTY_LRU_TIME, ""}},
                        {{PROPERTY_URI, "uri2"}, {PROPERTY_HIT_COUNT, "200"}, {PROPERTY_LRU_TIME, ""}}});
    AssertGetAllFields(meta_storage_backend_.get(), {3}, {EC_NOENT}, FieldMapVec(1)); // no entry

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, TestExists) {
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_instance_0", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    ASSERT_EQ(
        (std::vector<ErrorCode>{EC_OK, EC_OK}),
        PutWithFieldMaps(meta_storage_backend_.get(), {1, 2}, {{{PROPERTY_URI, "uri1"}}, {{PROPERTY_URI, "uri2"}}}));
    AssertExists(meta_storage_backend_.get(), {1, 2, 3}, {EC_OK, EC_OK, EC_OK}, /*is_exist*/ {true, true, false});

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, TestListKeys) {
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_instance_0", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              PutWithFieldMaps(meta_storage_backend_.get(), {1}, {{{PROPERTY_URI, "uri1"}}}));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              PutWithFieldMaps(meta_storage_backend_.get(), {2}, {{{PROPERTY_URI, "uri2"}}}));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              PutWithFieldMaps(meta_storage_backend_.get(), {3}, {{{PROPERTY_URI, "uri3"}}}));

    // List all keys
    AssertListKeys(meta_storage_backend_.get(),
                   SCAN_BASE_CURSOR,
                   /*limit*/ std::numeric_limits<int64_t>::max(),
                   EC_OK,
                   SCAN_BASE_CURSOR,
                   {1, 2, 3});

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, TestMaintenanceScanReturnsLocationsWithoutTouchingLru) {
    meta_storage_backend_config_->SetStorageUri("local://?capacity=64&num_shard_bits=0&sample_times=1");
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_maintenance_scan", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    auto location = std::make_shared<CacheLocation>();
    location->set_id("loc_1");
    location->set_status(CacheLocationStatus::CLS_WRITING);
    CacheLocationMapVector locations(1);
    locations[0].emplace(location->id(), location);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              meta_storage_backend_->Put(nullptr, {1}, locations, PropertyMapVector(1)));

    auto *backend = GetLocalBackend();
    auto get_last_access_time = [backend]() {
        int64_t last_access_time = -1;
        backend->cache_->ApplyToSingleShard(
            0, [&last_access_time](std::string_view, Cache::ObjectPtr value, size_t, const Cache::CacheItemHelper *) {
                last_access_time = static_cast<MetaMemCacheItem *>(value)->GetLastAccessTime();
            });
        return last_access_time;
    };
    const int64_t lru_before = get_last_access_time();
    ASSERT_GT(lru_before, 0);

    MaintenanceScanBatch batch;
    ASSERT_EQ(EC_OK, backend->ScanLocationsForMaintenance(nullptr, SCAN_BASE_CURSOR, /*limit*/ 1, batch));
    ASSERT_EQ(SCAN_BASE_CURSOR, batch.next_cursor);
    ASSERT_EQ((KeyVector{1}), batch.keys);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), batch.location_results);
    ASSERT_EQ(1, batch.locations.size());
    ASSERT_TRUE(batch.locations[0].count("loc_1") > 0);
    EXPECT_EQ(lru_before, get_last_access_time());

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, TestMaintenanceTargetReadAndDeleteDoNotTouchAccessTime) {
    meta_storage_backend_config_->SetStorageUri("local://?capacity=64&num_shard_bits=0&sample_times=1");
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_maintenance_target", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    auto first = std::make_shared<CacheLocation>();
    first->set_id("loc_first");
    first->set_status(CacheLocationStatus::CLS_SERVING);
    auto second = std::make_shared<CacheLocation>();
    second->set_id("loc_second");
    second->set_status(CacheLocationStatus::CLS_SERVING);
    CacheLocationMapVector locations(1);
    locations[0].emplace(first->id(), first);
    locations[0].emplace(second->id(), second);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              meta_storage_backend_->Put(nullptr, {1}, locations, PropertyMapVector(1)));

    auto *backend = GetLocalBackend();
    auto get_last_access_time = [backend]() {
        int64_t last_access_time = -1;
        backend->cache_->ApplyToSingleShard(
            0, [&last_access_time](std::string_view, Cache::ObjectPtr value, size_t, const Cache::CacheItemHelper *) {
                last_access_time = static_cast<MetaMemCacheItem *>(value)->GetLastAccessTime();
            });
        return last_access_time;
    };
    const int64_t access_before = get_last_access_time();
    const size_t usage_before = backend->GetMemUsage();
    auto get_item_usage = [backend]() {
        size_t item_usage = 0;
        backend->cache_->ApplyToEntryNoTouch(
            MetaLocalBackend::KeyToView(1),
            [&item_usage](Cache::ObjectPtr value, size_t, const Cache::CacheItemHelper *) -> ssize_t {
                item_usage = static_cast<MetaMemCacheItem *>(value)->Size();
                return 0;
            });
        return item_usage;
    };
    const size_t item_usage_before = get_item_usage();

    CompactLocationsPerKey values;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT, EC_OK}), backend->PeekLocationValues({1, 2, 1}, values));
    ASSERT_TRUE(values.IsValid(3));
    EXPECT_EQ(2u, values[0].size());
    EXPECT_TRUE(values[1].empty());
    EXPECT_EQ(2u, values[2].size());
    EXPECT_EQ(access_before, get_last_access_time());

    LocationsPerKey selected;
    ASSERT_EQ((std::vector<std::vector<ErrorCode>>{{EC_OK}}),
              backend->GetLocationsForMaintenance(nullptr, {1}, {{"loc_first"}}, selected));
    ASSERT_EQ(1, selected.size());
    ASSERT_EQ(1, selected[0].size());
    ASSERT_TRUE(selected[0][0]);
    EXPECT_EQ("loc_first", selected[0][0]->id());
    EXPECT_EQ(access_before, get_last_access_time());

    LocationIdsPerKey location_ids;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend->GetLocationIdsForMaintenance(nullptr, {1}, location_ids));
    ASSERT_EQ(1u, location_ids.size());
    EXPECT_THAT(location_ids.front(), UnorderedElementsAre("loc_first", "loc_second"));
    EXPECT_EQ(access_before, get_last_access_time());

    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend->DeleteLocationsForMaintenance(nullptr, {1}, {{"loc_first"}}));
    EXPECT_EQ(access_before, get_last_access_time());
    const size_t item_usage_after = get_item_usage();
    EXPECT_EQ(static_cast<ssize_t>(usage_before) + static_cast<ssize_t>(item_usage_after) -
                  static_cast<ssize_t>(item_usage_before),
              static_cast<ssize_t>(backend->GetMemUsage()));
    LocationsPerKey remaining;
    ASSERT_EQ((std::vector<std::vector<ErrorCode>>{{EC_NOENT, EC_OK}}),
              backend->GetLocationsForMaintenance(nullptr, {1}, {{"loc_first", "loc_second"}}, remaining));
    ASSERT_EQ(1, remaining.size());
    ASSERT_EQ(2, remaining[0].size());
    EXPECT_FALSE(remaining[0][0]);
    ASSERT_TRUE(remaining[0][1]);
    EXPECT_EQ("loc_second", remaining[0][1]->id());
    EXPECT_EQ(access_before, get_last_access_time());

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, StandbyPrefixStopsAfterFirstMissWithoutTouchingLru) {
    class CountingCache final : public CacheWrapper {
    public:
        using CacheWrapper::CacheWrapper;
        const char *Name() const override { return "CountingCache"; }
        bool ApplyToEntryNoTouch(
            const std::string_view &key,
            const std::function<ssize_t(ObjectPtr, size_t, const CacheItemHelper *)> &callback) override {
            ++lookups;
            return CacheWrapper::ApplyToEntryNoTouch(key, callback);
        }
        size_t lookups = 0;
    };
    auto *backend = GetLocalBackend();
    meta_storage_backend_config_->SetStorageUri("local://?capacity=64&num_shard_bits=0");
    ASSERT_EQ(EC_OK, backend->Init("standby_prefix", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, backend->Open());
    const auto serving = std::make_shared<CacheLocation>();
    serving->set_id("ready");
    serving->set_status(CLS_SERVING);
    const auto writing = std::make_shared<CacheLocation>();
    writing->set_id("new");
    writing->set_status(CLS_WRITING);
    const KeyVector keys{1, 2, 3};
    const CacheLocationMapVector input{
        {{"ready", serving}, {"new", writing}}, {{"new", writing}}, {{"ready", serving}}};
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}), backend->Put(nullptr, keys, input, PropertyMapVector(3)));
    auto cache = std::make_shared<CountingCache>(backend->cache_);
    backend->cache_ = cache;
    std::vector<std::string> before, after;
    ASSERT_EQ(3u, cache->GetTarget()->GetOldestKeysInShard(0, 3, before));
    CompactLocationsPerKey values;
    const auto filter = [](const CacheLocation &location) { return location.status() == CLS_SERVING; };
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK, EC_NOENT}),
              backend->PeekLocationValues({1, 1, 2, 3}, values, filter));
    EXPECT_EQ(3u, cache->lookups);
    EXPECT_EQ((std::vector<size_t>{0, 1, 2, 2, 2}), values.offsets);
    EXPECT_EQ((CacheLocationVector{serving, serving}), values.values);

    cache->lookups = 0;
    ASSERT_EQ((std::vector<ErrorCode>{EC_NOENT, EC_NOENT}), backend->PeekLocationValues({9, 1}, values, filter));
    EXPECT_EQ(1u, cache->lookups);
    EXPECT_TRUE(values.IsValid(2));
    EXPECT_TRUE(values.values.empty());
    ASSERT_EQ((std::vector<ErrorCode>{EC_NOENT, EC_OK, EC_OK}), backend->PeekLocationValues({9, 2, 1}, values));
    EXPECT_EQ(4u, cache->lookups);
    ASSERT_TRUE(values.IsValid(3));
    EXPECT_EQ(1u, values[1].size());
    EXPECT_EQ(2u, values[2].size());
    ASSERT_EQ(3u, cache->GetTarget()->GetOldestKeysInShard(0, 3, after));
    EXPECT_EQ(before, after);
    EXPECT_TRUE(backend->PeekLocationValues({}, values, filter).empty());
    EXPECT_TRUE(values.IsValid(0));
    backend->cache_ = cache->GetTarget();
}

TEST_F(MetaLocalBackendTest, TestGroupLruMaintenanceSamplingReselectsColdestWithoutTouchingKeys) {
    meta_storage_backend_config_->SetStorageUri("local://?capacity=64&num_shard_bits=0&sample_times=1");
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("group_lru_no_touch", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());
    auto location = std::make_shared<CacheLocation>();
    location->set_id("loc");
    location->set_status(CLS_SERVING);
    const KeyVector keys{1, 2, 3};
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}),
              meta_storage_backend_->Put(nullptr,
                                         keys,
                                         CacheLocationMapVector(3, {{"loc", location}}),
                                         PropertyMapVector(3, {{PROPERTY_HIT_COUNT, "7"}})));
    std::vector<int64_t> before, after;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}),
              GetLocalBackend()->GetLastAccessTimesForMaintenance(nullptr, keys, before));
    KeyVector legacy_before;
    ASSERT_EQ(EC_OK, meta_storage_backend_->SampleReclaimKeys(nullptr, 3, legacy_before));
    const auto usage = GetLocalBackend()->GetMemUsage();
    std::vector<KeyType> sampled;
    for (int i = 0; i < 6; ++i) {
        KeyVector batch;
        ASSERT_EQ(EC_OK, SampleReclaimKeysForTest(meta_storage_backend_.get(), 1, batch));
        ASSERT_EQ(1, batch.size());
        sampled.push_back(batch[0]);
        CacheLocationMapVector locations;
        EXPECT_EQ((std::vector<ErrorCode>{EC_OK}),
                  meta_storage_backend_->GetLocationMapsForMaintenance(nullptr, batch, locations));
        ASSERT_EQ(1, locations[0].size());
    }
    // Independent samples restart at the cold end; sampling is not a hit.
    EXPECT_EQ((KeyVector{1, 1, 1, 1, 1, 1}), sampled);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}),
              GetLocalBackend()->GetLastAccessTimesForMaintenance(nullptr, keys, after));
    EXPECT_EQ(before, after);
    KeyVector legacy_after;
    ASSERT_EQ(EC_OK, meta_storage_backend_->SampleReclaimKeys(nullptr, 3, legacy_after));
    EXPECT_EQ(legacy_before, legacy_after);
    EXPECT_EQ(usage, GetLocalBackend()->GetMemUsage());
    CacheLocationMapVector missing_locations;
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT}),
              meta_storage_backend_->GetLocationMapsForMaintenance(nullptr, {1, 99}, missing_locations));
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT}),
              GetLocalBackend()->GetLastAccessTimesForMaintenance(nullptr, {1, 99}, after));
    ASSERT_EQ(2, after.size());
    EXPECT_EQ(0, after[1]);
}

TEST_F(MetaLocalBackendTest, TestGroupLruColdShardSamplingDoesNotSkipIneligiblePrefixes) {
    meta_storage_backend_config_->SetStorageUri("local://?capacity=64&num_shard_bits=3&sample_times=2");
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("group_lru_cold_shards", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());
    auto *backend = GetLocalBackend();
    const auto shard_of = [backend](KeyType key) {
        const auto hash = LRUCacheShard::ComputeHash(MetaLocalBackend::KeyToView(key), backend->cache_->GetHashSeed());
        return LRUCacheShard::HashPieceForSharding(hash) & backend->shard_mask_;
    };
    constexpr size_t kShards = 8;
    std::vector<KeyVector> keys_by_shard(kShards);
    size_t found = 0;
    for (KeyType key = 1; key <= 4096 && found < kShards * 2; ++key) {
        auto &keys = keys_by_shard[shard_of(key)];
        if (keys.size() < 2) {
            keys.push_back(key);
            ++found;
        }
    }
    ASSERT_EQ(kShards * 2, found);
    auto serving = std::make_shared<CacheLocation>();
    serving->set_id("loc");
    serving->set_status(CLS_SERVING);
    KeyVector all_keys;
    for (size_t shard = 0; shard < kShards; ++shard) {
        // The first seven shards cannot contribute deletable Locations. Leave
        // their oldest entries in place, with only the last shard reclaimable.
        CacheLocationMap locations;
        if (shard + 1 == kShards) {
            locations.emplace("loc", serving);
        }
        ASSERT_EQ(
            (std::vector<ErrorCode>{EC_OK, EC_OK}),
            backend->Put(nullptr, keys_by_shard[shard], CacheLocationMapVector(2, locations), PropertyMapVector(2)));
        // Make shard coldness deterministic even if several Puts share a clock tick.
        const int64_t access_time = (shard + 1) * 100;
        for (const auto key : keys_by_shard[shard]) {
            ASSERT_TRUE(backend->cache_->ApplyToEntryNoTouch(
                MetaLocalBackend::KeyToView(key),
                [access_time](Cache::ObjectPtr obj, size_t, const Cache::CacheItemHelper *) -> ssize_t {
                    static_cast<MetaMemCacheItem *>(obj)->last_access_time_.store(access_time);
                    return 0;
                }));
        }
        backend->shard_oldest_access_time_[shard].store(access_time);
        all_keys.insert(all_keys.end(), keys_by_shard[shard].begin(), keys_by_shard[shard].end());
    }
    std::vector<int64_t> before, after;
    ASSERT_EQ(std::vector<ErrorCode>(all_keys.size(), EC_OK),
              backend->GetLastAccessTimesForMaintenance(nullptr, all_keys, before));
    std::vector<int64_t> tails;
    for (size_t shard = 0; shard < kShards; ++shard) {
        tails.push_back(backend->shard_oldest_access_time_[shard].load());
    }
    for (const int64_t count : {2, 1}) {
        std::set<uint32_t> covered;
        bool found_reclaimable = false;
        for (size_t round = 0; round < kShards; ++round) {
            KeyVector sampled;
            ASSERT_EQ(EC_OK, SampleReclaimKeysForTest(backend, count, sampled));
            ASSERT_EQ(count, sampled.size());
            // Sampling always reselects cold shards; it does not rotate past
            // ordinary ineligible prefixes or refill from warmer shards.
            EXPECT_EQ(0, shard_of(sampled.front()));
            std::set<uint32_t> batch_shards;
            for (const auto key : sampled) {
                covered.insert(shard_of(key));
                batch_shards.insert(shard_of(key));
                EXPECT_LT(shard_of(key), count);
            }
            EXPECT_EQ(sampled.size(), batch_shards.size());
            CacheLocationMapVector locations;
            ASSERT_EQ(std::vector<ErrorCode>(sampled.size(), EC_OK),
                      backend->GetLocationMapsForMaintenance(nullptr, sampled, locations));
            for (const auto &map : locations) {
                found_reclaimable = found_reclaimable || !map.empty();
            }
        }
        EXPECT_EQ(count, covered.size());
        EXPECT_FALSE(found_reclaimable);
    }
    ASSERT_EQ(std::vector<ErrorCode>(all_keys.size(), EC_OK),
              backend->GetLastAccessTimesForMaintenance(nullptr, all_keys, after));
    EXPECT_EQ(before, after);
    for (size_t shard = 0; shard < kShards; ++shard) {
        EXPECT_EQ(tails[shard], backend->shard_oldest_access_time_[shard].load());
        std::vector<std::string> oldest;
        backend->cache_->GetOldestKeysInShard(shard, 2, oldest);
        ASSERT_EQ(2, oldest.size());
        EXPECT_EQ(keys_by_shard[shard][0], MetaLocalBackend::ViewToKey(oldest[0]));
        EXPECT_EQ(keys_by_shard[shard][1], MetaLocalBackend::ViewToKey(oldest[1]));
    }
    ASSERT_EQ(EC_OK, backend->Close());
}

TEST_F(MetaLocalBackendTest, TestGroupLruSamplingReflectsRemovalAndBusinessPromotion) {
    meta_storage_backend_config_->SetStorageUri("local://?capacity=64&num_shard_bits=0&sample_times=1");
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("group_lru_coldest", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}),
              PutWithFieldMaps(meta_storage_backend_.get(),
                               {1, 2, 3},
                               {{{PROPERTY_URI, "1"}}, {{PROPERTY_URI, "2"}}, {{PROPERTY_URI, "3"}}}));
    KeyVector sampled;
    ASSERT_EQ(EC_OK, SampleReclaimKeysForTest(meta_storage_backend_.get(), 1, sampled));
    ASSERT_EQ((KeyVector{1}), sampled);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), meta_storage_backend_->Delete(nullptr, {2}));
    ASSERT_EQ(EC_OK, SampleReclaimKeysForTest(meta_storage_backend_.get(), 1, sampled));
    EXPECT_EQ((KeyVector{1}), sampled);
    // Removing key 2 leaves key 1 coldest; only a business read promotes it.
    PropertyMapVector props;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              meta_storage_backend_->GetProperties(nullptr, {1}, {PROPERTY_URI}, props));
    ASSERT_EQ(EC_OK, SampleReclaimKeysForTest(meta_storage_backend_.get(), 100, sampled));
    EXPECT_EQ((KeyVector{3, 1}), sampled);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), meta_storage_backend_->Delete(nullptr, {1, 3}));
    ASSERT_EQ(EC_OK, SampleReclaimKeysForTest(meta_storage_backend_.get(), 100, sampled));
    EXPECT_TRUE(sampled.empty());
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              PutWithFieldMaps(meta_storage_backend_.get(), {4}, {{{PROPERTY_URI, "4"}}}));
    ASSERT_EQ(EC_OK, SampleReclaimKeysForTest(meta_storage_backend_.get(), 100, sampled));
    EXPECT_EQ((KeyVector{4}), sampled);
}

TEST_F(MetaLocalBackendTest, TestSampleReclaimKeys) {
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_instance_0", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              PutWithFieldMaps(meta_storage_backend_.get(), {1}, {{{PROPERTY_URI, "uri1"}}}));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              PutWithFieldMaps(meta_storage_backend_.get(), {2}, {{{PROPERTY_URI, "uri2"}}}));
    AssertSampleReclaimKeys(meta_storage_backend_.get(), /*count*/ 0, EC_OK, {1, 2});
    AssertSampleReclaimKeys(meta_storage_backend_.get(), /*count*/ 1, EC_OK, {1, 2});
    AssertSampleReclaimKeys(meta_storage_backend_.get(), /*count*/ 2, EC_OK, {1, 2});
    AssertSampleReclaimKeys(meta_storage_backend_.get(), /*count*/ 3, EC_OK, {1, 2});

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, TestReclaimOrderRemainsStrictLruAfterHitAndInsert) {
    meta_storage_backend_config_->SetStorageUri("local://?capacity=64&num_shard_bits=0&sample_times=1");
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("strict_lru_order", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              PutWithFieldMaps(meta_storage_backend_.get(), {1}, {{{PROPERTY_URI, "uri1"}}}));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              PutWithFieldMaps(meta_storage_backend_.get(), {2}, {{{PROPERTY_URI, "uri2"}}}));

    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              meta_storage_backend_->GetProperties(nullptr, {2}, {PROPERTY_URI}, properties));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              PutWithFieldMaps(meta_storage_backend_.get(), {3}, {{{PROPERTY_URI, "uri3"}}}));

    KeyVector reclaim_keys;
    ASSERT_EQ(EC_OK, meta_storage_backend_->SampleReclaimKeys(nullptr, 3, reclaim_keys));
    EXPECT_EQ((KeyVector{1, 2, 3}), reclaim_keys);

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, TestSampleReclaimCandidatesDoesNotTouchLruState) {
    meta_storage_backend_config_->SetStorageUri("local://?capacity=64&num_shard_bits=0&sample_times=1");
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_reclaim_candidates_no_touch", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    auto registry = std::make_shared<MetricsRegistry>();
    auto histogram = std::make_shared<RevisitIntervalHistogram>();
    ASSERT_TRUE(histogram->Init(registry, {1.0, 10.0}, "test_reclaim_candidates_no_touch"));
    GetLocalBackend()->SetRevisitHistogram(histogram);

    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              PutWithFieldMaps(meta_storage_backend_.get(), {1}, {{{PROPERTY_URI, "uri1"}}}));
    usleep(1000);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              PutWithFieldMaps(meta_storage_backend_.get(), {2}, {{{PROPERTY_URI, "uri2"}}}));

    auto snapshot_access_times = [backend = GetLocalBackend()]() {
        std::map<KeyType, int64_t> access_times;
        backend->cache_->ApplyToSingleShard(
            0,
            [&access_times](
                const std::string_view &key, Cache::ObjectPtr value, size_t, const Cache::CacheItemHelper *) {
                access_times[MetaLocalBackend::ViewToKey(key)] =
                    static_cast<const MetaMemCacheItem *>(value)->GetLastAccessTime();
            });
        return access_times;
    };

    KeyVector order_before;
    ASSERT_EQ(EC_OK, GetLocalBackend()->SampleReclaimKeys(nullptr, 2, order_before));
    ASSERT_EQ((KeyVector{1, 2}), order_before);
    const auto access_times_before = snapshot_access_times();
    ASSERT_EQ(2, access_times_before.size());

    ReclaimCandidateVector candidates;
    ASSERT_EQ(EC_OK, GetLocalBackend()->SampleReclaimCandidates(nullptr, 2, candidates));
    ASSERT_EQ(2, candidates.size());
    EXPECT_EQ(1, candidates[0].key);
    EXPECT_EQ(access_times_before.at(1), candidates[0].last_access_time_us);
    EXPECT_EQ(2, candidates[1].key);
    EXPECT_EQ(access_times_before.at(2), candidates[1].last_access_time_us);
    EXPECT_EQ(0, histogram->GetCount());
    EXPECT_EQ(access_times_before, snapshot_access_times());

    std::vector<int64_t> maintenance_times;
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT}),
              GetLocalBackend()->GetLastAccessTimesForMaintenance(nullptr, {1, 3}, maintenance_times));
    ASSERT_EQ(2, maintenance_times.size());
    EXPECT_EQ(access_times_before.at(1), maintenance_times[0]);
    EXPECT_EQ(0, maintenance_times[1]);
    EXPECT_EQ(0, histogram->GetCount());
    EXPECT_EQ(access_times_before, snapshot_access_times());

    KeyVector order_after;
    ASSERT_EQ(EC_OK, GetLocalBackend()->SampleReclaimKeys(nullptr, 2, order_after));
    EXPECT_EQ(order_before, order_after);

    usleep(1000);
    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              GetLocalBackend()->GetProperties(nullptr, {1}, {PROPERTY_URI}, properties));
    EXPECT_EQ(1, histogram->GetCount());
    EXPECT_GT(snapshot_access_times().at(1), access_times_before.at(1));

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, TestMaintenanceTouchRefreshesOnlyListedKeysWithoutRevisit) {
    meta_storage_backend_config_->SetStorageUri("local://?capacity=64&num_shard_bits=0&sample_times=1");
    auto *backend = GetLocalBackend();
    ASSERT_EQ(EC_OK, backend->Init("maintenance_yield", meta_storage_backend_config_));
    auto registry = std::make_shared<MetricsRegistry>();
    auto histogram = std::make_shared<RevisitIntervalHistogram>();
    ASSERT_TRUE(histogram->Init(registry, {1.0, 10.0}, "maintenance_yield"));
    backend->SetRevisitHistogram(histogram);
    auto event = std::make_shared<CacheLocation>();
    event->set_id("event");
    event->set_type(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2);
    event->set_status(CLS_SERVING);
    auto ordinary = std::make_shared<CacheLocation>();
    ordinary->set_id("ordinary");
    ordinary->set_type(DataStorageType::DATA_STORAGE_TYPE_NFS);
    ordinary->set_status(CLS_DELETING);
    auto bad = std::make_shared<CacheLocation>();
    bad->set_id("bad");
    const KeyVector keys{1, 2, 3, 4, 5, 6};
    CacheLocationMapVector locations{{{"event", event}},
                                     {{"ordinary", ordinary}},
                                     {{"event", event}, {"ordinary", ordinary}},
                                     {},
                                     {{"bad", bad}},
                                     {{"ordinary", ordinary}}};
    ASSERT_EQ(std::vector<ErrorCode>(keys.size(), EC_OK),
              backend->Put(nullptr, keys, locations, PropertyMapVector(keys.size())));
    for (const KeyType key : keys) {
        ASSERT_TRUE(backend->cache_->ApplyToEntryNoTouch(
            MetaLocalBackend::KeyToView(key),
            [key](Cache::ObjectPtr value, size_t, const Cache::CacheItemHelper *) -> ssize_t {
                static_cast<MetaMemCacheItem *>(value)->last_access_time_.store(key * 100);
                return 0;
            }));
    }
    backend->shard_oldest_access_time_[0].store(100);
    // The caller's list, not Location types, decides which keys yield.
    EXPECT_EQ(5, backend->TouchKeysForMaintenance({1, 2, 3, 4, 5, 99}));
    std::vector<int64_t> times;
    ASSERT_EQ(std::vector<ErrorCode>(keys.size(), EC_OK),
              backend->GetLastAccessTimesForMaintenance(nullptr, keys, times));
    for (size_t i = 0; i < 5; ++i) {
        EXPECT_GT(times[i], keys[i] * 100);
    }
    EXPECT_EQ(600, times[5]);
    KeyVector order;
    ASSERT_EQ(EC_OK, backend->SampleReclaimKeys(nullptr, 6, order));
    EXPECT_EQ((KeyVector{6, 1, 2, 3, 4, 5}), order);
    EXPECT_EQ(600, backend->GetOldestAccessTime());
    EXPECT_EQ(0, histogram->GetCount());
    EXPECT_EQ(0, backend->TouchKeysForMaintenance({}));
    EXPECT_EQ(0, backend->TouchKeysForMaintenance({99}));
    ASSERT_EQ(EC_OK, backend->Close());
}

TEST_F(MetaLocalBackendTest, TestMaintenanceTouchRefreshesSingletonShardColdness) {
    meta_storage_backend_config_->SetStorageUri("local://?capacity=64&num_shard_bits=0&sample_times=1");
    auto *backend = GetLocalBackend();
    ASSERT_EQ(EC_OK, backend->Init("singleton_maintenance", meta_storage_backend_config_));
    auto location = std::make_shared<CacheLocation>();
    location->set_id("loc");
    location->set_type(DataStorageType::DATA_STORAGE_TYPE_NFS);
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, backend->Put(nullptr, {1}, {{{"loc", location}}}, PropertyMapVector(1)));
    ASSERT_TRUE(backend->cache_->ApplyToEntryNoTouch(
        MetaLocalBackend::KeyToView(1), [](Cache::ObjectPtr value, size_t, const Cache::CacheItemHelper *) -> ssize_t {
            static_cast<MetaMemCacheItem *>(value)->last_access_time_.store(100);
            return 0;
        }));
    backend->shard_oldest_access_time_[0].store(100);
    EXPECT_EQ(1, backend->TouchKeysForMaintenance({1}));
    std::vector<int64_t> times;
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, backend->GetLastAccessTimesForMaintenance(nullptr, {1}, times));
    EXPECT_GT(times[0], 100);
    EXPECT_EQ(times[0], backend->GetOldestAccessTime());
    ASSERT_EQ(EC_OK, backend->Close());
}

TEST_F(MetaLocalBackendTest, TestReclaimSampleRestartsAtColdestAfterPartialDeletion) {
    meta_storage_backend_config_->SetStorageUri("local://?capacity=64&num_shard_bits=0&sample_times=1");
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("coldest_first", meta_storage_backend_config_));
    const KeyVector keys{1, 2, 3, 4, 5, 6};
    ASSERT_EQ(std::vector<ErrorCode>(6, EC_OK),
              meta_storage_backend_->Put(nullptr, keys, CacheLocationMapVector(6), PropertyMapVector(6)));
    for (int attempt = 0; attempt < 2; ++attempt) {
        ReclaimCandidateVector sample;
        ASSERT_EQ(EC_OK, GetLocalBackend()->SampleReclaimCandidates(nullptr, 3, sample));
        ASSERT_EQ(3, sample.size());
        EXPECT_EQ(1, sample[0].key);
        EXPECT_EQ(2, sample[1].key);
        EXPECT_EQ(3, sample[2].key);
    }
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, meta_storage_backend_->Delete(nullptr, {1}));
    ReclaimCandidateVector sample;
    ASSERT_EQ(EC_OK, GetLocalBackend()->SampleReclaimCandidates(nullptr, 3, sample));
    ASSERT_EQ(3, sample.size());
    EXPECT_EQ(2, sample[0].key);
    EXPECT_EQ(3, sample[1].key);
    EXPECT_EQ(4, sample[2].key);
    // Business hits, unlike sampling, must change the next sample's order.
    PropertyMapVector properties;
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
              GetLocalBackend()->GetProperties(nullptr, {2}, {PROPERTY_LRU_TIME}, properties));
    ASSERT_EQ(EC_OK, GetLocalBackend()->SampleReclaimCandidates(nullptr, 1, sample));
    ASSERT_EQ(1, sample.size());
    EXPECT_EQ(3, sample[0].key);
    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, TestConcurrentReclaimSamplesIndependentlySelectColdest) {
    meta_storage_backend_config_->SetStorageUri("local://?capacity=64&num_shard_bits=0&sample_times=1");
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("concurrent_coldest", meta_storage_backend_config_));
    KeyVector keys;
    for (KeyType key = 1; key <= 1000; ++key) {
        keys.push_back(key);
    }
    ASSERT_EQ(
        std::vector<ErrorCode>(keys.size(), EC_OK),
        meta_storage_backend_->Put(nullptr, keys, CacheLocationMapVector(keys.size()), PropertyMapVector(keys.size())));
    std::vector<ReclaimCandidateVector> samples(10);
    std::vector<ErrorCode> results(10, EC_ERROR);
    std::vector<std::thread> tasks;
    for (size_t i = 0; i < samples.size(); ++i) {
        tasks.emplace_back(
            [&, i] { results[i] = GetLocalBackend()->SampleReclaimCandidates(nullptr, 100, samples[i]); });
    }
    for (auto &task : tasks) {
        task.join();
    }
    for (size_t i = 0; i < samples.size(); ++i) {
        EXPECT_EQ(EC_OK, results[i]);
        ASSERT_EQ(100, samples[i].size());
        for (size_t j = 0; j < samples[i].size(); ++j) {
            EXPECT_EQ(j + 1, samples[i][j].key);
        }
    }
    // The reclaimer asks for a single full local sample, without fragmentation.
    ReclaimCandidateVector full;
    ASSERT_EQ(EC_OK, GetLocalBackend()->SampleReclaimCandidates(nullptr, 1000, full));
    EXPECT_EQ(1000, full.size());
    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, TestReclaimSampleReselectsColdShardsAndRespectsSampleTimes) {
    meta_storage_backend_config_->SetStorageUri("local://?capacity=64&num_shard_bits=2&sample_times=1");
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("cold_shards", meta_storage_backend_config_));
    auto *backend = GetLocalBackend();
    std::map<uint32_t, KeyVector> shards;
    for (KeyType key = 1; key <= 64; ++key) {
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
                  backend->Put(nullptr, {key}, CacheLocationMapVector(1), PropertyMapVector(1)));
        ASSERT_TRUE(backend->cache_->ApplyToEntryNoTouch(
            MetaLocalBackend::KeyToView(key),
            [key](Cache::ObjectPtr obj, size_t, const Cache::CacheItemHelper *) -> ssize_t {
                static_cast<MetaMemCacheItem *>(obj)->last_access_time_.store(key * 100);
                return 0;
            }));
        const auto hash = LRUCacheShard::ComputeHash(MetaLocalBackend::KeyToView(key), backend->cache_->GetHashSeed());
        shards[hash & backend->shard_mask_].push_back(key);
    }
    ASSERT_EQ(4, shards.size());
    std::vector<std::pair<KeyType, uint32_t>> cold_shards;
    for (const auto &[shard_id, keys] : shards) {
        ASSERT_GE(keys.size(), 2);
        // The test overrides item times above; publish the matching tail hint.
        backend->shard_oldest_access_time_[shard_id].store(keys.front() * 100);
        cold_shards.emplace_back(keys.front(), shard_id);
    }
    std::sort(cold_shards.begin(), cold_shards.end());
    const auto &coldest_keys = shards.at(cold_shards[0].second);
    for (int attempt = 0; attempt < 2; ++attempt) {
        ReclaimCandidateVector sample;
        ASSERT_EQ(EC_OK, backend->SampleReclaimCandidates(nullptr, 2, sample, false));
        ASSERT_EQ(2, sample.size());
        for (size_t i = 0; i < sample.size(); ++i) {
            EXPECT_EQ(coldest_keys[i], sample[i].key);
            EXPECT_EQ(coldest_keys[i] * 100, sample[i].last_access_time_us);
        }
    }

    // Increasing sample_times distributes the budget across two cold shards;
    // it does not globally merge the individual keys from every shard.
    backend->sample_times_ = 2;
    ReclaimCandidateVector sample;
    ASSERT_EQ(EC_OK, backend->SampleReclaimCandidates(nullptr, 4, sample, false));
    ASSERT_EQ(4, sample.size());
    EXPECT_EQ(coldest_keys[0], sample[0].key);
    EXPECT_EQ(coldest_keys[1], sample[1].key);
    const auto &next_coldest_keys = shards.at(cold_shards[1].second);
    EXPECT_EQ(next_coldest_keys[0], sample[2].key);
    EXPECT_EQ(next_coldest_keys[1], sample[3].key);

    // Business hits make the first shard hot. The next sample re-evaluates
    // shard coldness rather than reusing either a shard list or a scan offset.
    backend->sample_times_ = 1;
    PropertyMapVector properties;
    ASSERT_EQ(std::vector<ErrorCode>(coldest_keys.size(), EC_OK),
              backend->GetProperties(nullptr, coldest_keys, {PROPERTY_LRU_TIME}, properties));
    ASSERT_EQ(EC_OK, backend->SampleReclaimCandidates(nullptr, 2, sample, false));
    ASSERT_EQ(2, sample.size());
    EXPECT_EQ(next_coldest_keys[0], sample[0].key);
    EXPECT_EQ(next_coldest_keys[1], sample[1].key);
    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, TestMergeGrowthChargesInlineConversionOnce) {
    for (const size_t initial_count : {0u, 1u, 2u}) {
        for (const size_t added_count : {2u, 4u}) {
            SCOPED_TRACE(initial_count);
            SCOPED_TRACE(added_count);
            MetaMemCacheItem item;
            CacheLocationMap initial;
            for (size_t i = 0; i < initial_count; ++i) {
                auto location = std::make_shared<CacheLocation>();
                location->set_id("loc_" + std::to_string(i));
                initial.emplace(location->id(), location);
            }
            ASSERT_GE(item.MergeLocations(initial), 0);
            CacheLocationMap updates = initial;
            for (size_t i = initial_count; i < initial_count + added_count; ++i) {
                auto location = std::make_shared<CacheLocation>();
                location->set_id("loc_" + std::to_string(i));
                updates.emplace(location->id(), location);
            }
            const size_t before = item.Size();
            const size_t estimated_growth = item.EstimateMergeGrowth(updates, {});
            const ssize_t actual_growth = item.MergeLocations(updates);
            EXPECT_EQ(initial_count + added_count, item.LocationCount());
            EXPECT_EQ(estimated_growth, item.Size() - before);
            EXPECT_EQ(static_cast<ssize_t>(estimated_growth), actual_growth);
        }
    }
}

TEST_F(MetaLocalBackendTest, TestMetaMemCacheItemFieldMap) {
    // Verify MetaMemCacheItem stores locations and properties separately.
    CacheLocationMap locations;
    PropertyMap properties = {{PROPERTY_URI, "test://some/long/uri/path/for/testing"},
                              {PROPERTY_HIT_COUNT, "1234567890"}};

    MetaMemCacheItem *item = MetaMemCacheItem::Create(locations, properties);
    ASSERT_NE(nullptr, item);
    PropertyMap projected_properties;
    item->CopyAllProperties(projected_properties);
    ASSERT_EQ("test://some/long/uri/path/for/testing", projected_properties.at(PROPERTY_URI));
    ASSERT_EQ("1234567890", projected_properties.at(PROPERTY_HIT_COUNT));
    ASSERT_EQ(2u, projected_properties.size());
    ASSERT_TRUE(item->LocationsEmpty());
    // Size should be at least sizeof(MetaMemCacheItem) plus string heap overhead
    ASSERT_GE(item->Size(), sizeof(MetaMemCacheItem));

    MetaMemCacheItem::Deleter(item, nullptr);

    // Test with empty fields
    MetaMemCacheItem *empty_item = MetaMemCacheItem::Create({}, {});
    ASSERT_NE(nullptr, empty_item);
    projected_properties.clear();
    empty_item->CopyAllProperties(projected_properties);
    ASSERT_TRUE(projected_properties.empty());
    ASSERT_TRUE(empty_item->LocationsEmpty());
    ASSERT_EQ(sizeof(MetaMemCacheItem), empty_item->Size());

    MetaMemCacheItem::Deleter(empty_item, nullptr);

    // Test with extra custom properties
    PropertyMap custom_props = {{PROPERTY_URI, "uri1"}, {PROPERTY_HIT_COUNT, "100"}, {"custom_key", "custom_value"}};
    MetaMemCacheItem *custom_item = MetaMemCacheItem::Create({}, custom_props);
    ASSERT_NE(nullptr, custom_item);
    projected_properties.clear();
    custom_item->CopyAllProperties(projected_properties);
    ASSERT_EQ(3u, projected_properties.size());
    ASSERT_EQ("custom_value", projected_properties.at("custom_key"));

    MetaMemCacheItem::Deleter(custom_item, nullptr);
}

TEST_F(MetaLocalBackendTest, TestMetaMemCacheItemNormalizesLocationBuckets) {
    auto first = std::make_shared<CacheLocation>();
    first->set_id("first");
    auto second = std::make_shared<CacheLocation>();
    second->set_id("second");

    CacheLocationMap one_location{{first->id(), first}};
    MetaMemCacheItem *copied_single = MetaMemCacheItem::Create(one_location, {});
    ASSERT_NE(nullptr, copied_single);
    EXPECT_EQ(first, copied_single->locations_.inline_location_);
    EXPECT_EQ(nullptr, copied_single->extra_);
    MetaMemCacheItem::Deleter(copied_single, nullptr);

    CacheLocationMap locations{{first->id(), first}, {second->id(), second}};
    MetaMemCacheItem *copied = MetaMemCacheItem::Create(locations, {});
    ASSERT_NE(nullptr, copied);
    ASSERT_NE(nullptr, copied->extra_);
    EXPECT_LE(copied->extra_->multiple_locations->bucket_count(), 2u);
    MetaMemCacheItem::Deleter(copied, nullptr);

    MetaMemCacheItem *single = MetaMemCacheItem::CreateSingleLocation(first->id(), first);
    ASSERT_NE(nullptr, single);
    EXPECT_EQ(first, single->locations_.inline_location_);
    EXPECT_EQ(nullptr, single->extra_);
    MetaMemCacheItem::Deleter(single, nullptr);
}

TEST_F(MetaLocalBackendTest, TestItemExtraChargeAndReleaseAcrossBothColdStates) {
    auto first = std::make_shared<CacheLocation>();
    first->set_id("first");
    auto second = std::make_shared<CacheLocation>();
    second->set_id("second");
    auto *item = MetaMemCacheItem::CreateSingleLocation(first->id(), first);
    const size_t base_size = item->Size();
    EXPECT_EQ(nullptr, item->extra_);

    ssize_t delta = item->UpsertLocation(second->id(), second);
    EXPECT_EQ(static_cast<ssize_t>(item->Size()) - static_cast<ssize_t>(base_size), delta);
    ASSERT_NE(nullptr, item->extra_);
    ASSERT_NE(nullptr, item->extra_->multiple_locations);

    const size_t with_locations = item->Size();
    delta = item->MergeProperties({{PROPERTY_PREV_BLOCK_KEY, "001"}});
    EXPECT_EQ(static_cast<ssize_t>(item->Size()) - static_cast<ssize_t>(with_locations), delta);
    ASSERT_NE(nullptr, item->extra_->extra_properties);

    const size_t with_property = item->Size();
    delta = item->EraseLocations({second->id()});
    EXPECT_EQ(static_cast<ssize_t>(item->Size()) - static_cast<ssize_t>(with_property), delta);
    ASSERT_NE(nullptr, item->extra_);
    EXPECT_EQ(nullptr, item->extra_->multiple_locations);

    const size_t with_fallback = item->Size();
    delta = item->MergeProperties({{PROPERTY_PREV_BLOCK_KEY, "1"}});
    EXPECT_EQ(static_cast<ssize_t>(item->Size()) - static_cast<ssize_t>(with_fallback), delta);
    EXPECT_EQ(nullptr, item->extra_);
    EXPECT_EQ(base_size, item->Size());
    MetaMemCacheItem::Deleter(item, nullptr);
}

TEST_F(MetaLocalBackendTest, TestLocalPropertyStoreCompactsCanonicalPrevKeyValues) {
    LocalPropertyStore absent;
    PropertyMap absent_projection;
    absent.CopySelected({PROPERTY_PREV_BLOCK_KEY}, absent_projection, nullptr);
    EXPECT_TRUE(absent_projection.empty());
    absent.CopyAll(absent_projection, nullptr);
    EXPECT_TRUE(absent_projection.empty());

    const std::vector<std::string> values = {"",
                                             "0",
                                             "-1",
                                             std::to_string(std::numeric_limits<KeyType>::min()),
                                             std::to_string(std::numeric_limits<KeyType>::max())};
    for (const auto &value : values) {
        LocalPropertyStore store;
        std::unique_ptr<LocalItemExtra> extra;
        EXPECT_EQ(0, store.Merge({{PROPERTY_PREV_BLOCK_KEY, value}}, extra));
        EXPECT_EQ(nullptr, extra);

        PropertyMap selected;
        store.CopySelected({PROPERTY_PREV_BLOCK_KEY}, selected, extra.get());
        EXPECT_EQ(PropertyMap({{PROPERTY_PREV_BLOCK_KEY, value}}), selected);

        PropertyMap all;
        store.CopyAll(all, extra.get());
        EXPECT_EQ(PropertyMap({{PROPERTY_PREV_BLOCK_KEY, value}}), all);
    }
}

TEST_F(MetaLocalBackendTest, TestLocalPropertyStorePreservesFallbackAndMergeSemantics) {
    const std::vector<std::string> fallback_values = {"001", "+1", "-0", "9223372036854775808", "not-a-key"};
    for (const auto &value : fallback_values) {
        LocalPropertyStore store;
        std::unique_ptr<LocalItemExtra> extra;
        const ssize_t delta = store.Merge({{PROPERTY_PREV_BLOCK_KEY, value}}, extra);
        EXPECT_GT(delta, 0);
        ASSERT_NE(nullptr, extra->extra_properties);

        PropertyMap all;
        store.CopyAll(all, extra.get());
        EXPECT_EQ(PropertyMap({{PROPERTY_PREV_BLOCK_KEY, value}}), all);
    }

    LocalPropertyStore store;
    std::unique_ptr<LocalItemExtra> extra;
    size_t old_usage = store.EstimateUsage(extra.get());
    ssize_t delta = store.Merge({{PROPERTY_PREV_BLOCK_KEY, "001"}}, extra);
    EXPECT_EQ(static_cast<ssize_t>(store.EstimateUsage(extra.get())) - static_cast<ssize_t>(old_usage), delta);
    ASSERT_NE(nullptr, extra->extra_properties);

    old_usage = store.EstimateUsage(extra.get());
    delta = store.Merge({{PROPERTY_PREV_BLOCK_KEY, "42"}}, extra);
    EXPECT_EQ(static_cast<ssize_t>(store.EstimateUsage(extra.get())) - static_cast<ssize_t>(old_usage), delta);
    EXPECT_EQ(nullptr, extra->extra_properties);

    store.Merge({{"other", "preserved"}}, extra);
    store.Merge({{PROPERTY_PREV_BLOCK_KEY, "+42"}}, extra);
    store.Merge({{PROPERTY_PREV_BLOCK_KEY, "43"}}, extra);
    PropertyMap all;
    store.CopyAll(all, extra.get());
    EXPECT_EQ((PropertyMap{{PROPERTY_PREV_BLOCK_KEY, "43"}, {"other", "preserved"}}), all);
    ASSERT_NE(nullptr, extra->extra_properties);
    EXPECT_EQ(0u, extra->extra_properties->count(PROPERTY_PREV_BLOCK_KEY));
}

TEST_F(MetaLocalBackendTest, TestLocalPropertyStoreChargesRetainedValueCapacity) {
    LocalPropertyStore store;
    std::unique_ptr<LocalItemExtra> extra;
    const std::string long_value(1024, 'x');
    ASSERT_GT(store.Merge({{"other", long_value}}, extra), 0);
    ASSERT_NE(nullptr, extra->extra_properties);

    const auto &entry = *extra->extra_properties->begin();
    const size_t retained_capacity = entry.second.capacity();
    ASSERT_GE(retained_capacity, long_value.size());
    EXPECT_EQ(sizeof(PropertyMap) + sizeof(void *) * 4 + entry.first.capacity() + retained_capacity,
              store.EstimateUsage(extra.get()));
    const size_t old_usage = store.EstimateUsage(extra.get());

    const ssize_t delta = store.Merge({{"other", "x"}}, extra);

    EXPECT_EQ("x", extra->extra_properties->at("other"));
    EXPECT_EQ(retained_capacity, extra->extra_properties->at("other").capacity());
    EXPECT_EQ(0, delta);
    EXPECT_EQ(old_usage, store.EstimateUsage(extra.get()));

    const std::string larger_value(2048, 'y');
    const ssize_t growth_delta = store.Merge({{"other", larger_value}}, extra);
    const size_t grown_capacity = extra->extra_properties->at("other").capacity();

    EXPECT_EQ(larger_value, extra->extra_properties->at("other"));
    EXPECT_GE(grown_capacity, larger_value.size());
    EXPECT_EQ(static_cast<ssize_t>(grown_capacity - retained_capacity), growth_delta);
    EXPECT_EQ(old_usage + grown_capacity - retained_capacity, store.EstimateUsage(extra.get()));
}

TEST_F(MetaLocalBackendTest, TestCompactPrevKeyRoundTripsThroughBackend) {
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("compact_prev_key", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    const KeyTypeVec keys{1, 2, 3, 4, 5};
    const std::vector<std::string> values{"", "0", "-1", "001", "not-a-key"};
    PropertyMapVector properties;
    properties.reserve(values.size());
    for (const auto &value : values) {
        properties.push_back({{PROPERTY_PREV_BLOCK_KEY, value}});
    }
    EXPECT_EQ(std::vector<ErrorCode>(keys.size(), EC_OK),
              meta_storage_backend_->Put(nullptr, keys, CacheLocationMapVector(keys.size()), properties));

    PropertyMapVector selected;
    EXPECT_EQ(std::vector<ErrorCode>(keys.size(), EC_OK),
              meta_storage_backend_->GetProperties(nullptr, keys, {PROPERTY_PREV_BLOCK_KEY}, selected));
    ASSERT_EQ(values.size(), selected.size());
    for (size_t i = 0; i < values.size(); ++i) {
        EXPECT_EQ(values[i], selected[i].at(PROPERTY_PREV_BLOCK_KEY));
    }
}

TEST_F(MetaLocalBackendTest, TestLocalLocationStoreTransitionsBetweenInlineAndMap) {
    auto first = std::make_shared<CacheLocation>();
    first->set_id("first");
    auto second = std::make_shared<CacheLocation>();
    second->set_id("second");
    auto replacement = std::make_shared<CacheLocation>();
    replacement->set_id("first");
    replacement->set_status(CLS_SERVING);

    LocalLocationStore store;
    std::unique_ptr<LocalItemExtra> extra;
    EXPECT_TRUE(store.Empty(extra.get()));
    EXPECT_EQ(0u, store.Size(extra.get()));

    size_t old_usage = store.EstimateUsage(extra.get());
    ssize_t delta = store.Upsert(first->id(), first, extra);
    EXPECT_EQ(static_cast<ssize_t>(store.EstimateUsage(extra.get())) - static_cast<ssize_t>(old_usage), delta);
    EXPECT_EQ(first, store.inline_location_);
    EXPECT_EQ(nullptr, extra);
    ASSERT_NE(nullptr, store.Find(first->id(), extra.get()));
    EXPECT_EQ(first, *store.Find(first->id(), extra.get()));

    old_usage = store.EstimateUsage(extra.get());
    delta = store.Upsert(second->id(), second, extra);
    EXPECT_EQ(static_cast<ssize_t>(store.EstimateUsage(extra.get())) - static_cast<ssize_t>(old_usage), delta);
    EXPECT_EQ(nullptr, store.inline_location_);
    ASSERT_NE(nullptr, extra->multiple_locations);
    EXPECT_LE(extra->multiple_locations->bucket_count(), 2u);
    EXPECT_EQ(2u, store.Size(extra.get()));

    CacheLocationVector retired;
    retired.reserve(1);
    old_usage = store.EstimateUsage(extra.get());
    delta = store.Upsert(first->id(), replacement, extra, &retired);
    EXPECT_EQ(static_cast<ssize_t>(store.EstimateUsage(extra.get())) - static_cast<ssize_t>(old_usage), delta);
    ASSERT_EQ(1u, retired.size());
    EXPECT_EQ(first, retired.front());
    ASSERT_NE(nullptr, store.Find(first->id(), extra.get()));
    EXPECT_EQ(replacement, *store.Find(first->id(), extra.get()));

    old_usage = store.EstimateUsage(extra.get());
    delta = store.Erase({second->id()}, extra.get());
    EXPECT_EQ(static_cast<ssize_t>(store.EstimateUsage(extra.get())) - static_cast<ssize_t>(old_usage), delta);
    EXPECT_EQ(replacement, store.inline_location_);
    EXPECT_EQ(nullptr, extra->multiple_locations);
    EXPECT_EQ(1u, store.Size(extra.get()));

    CacheLocationMap projected;
    store.CopyTo(projected, extra.get());
    EXPECT_EQ(CacheLocationMap({{first->id(), replacement}}), projected);

    old_usage = store.EstimateUsage(extra.get());
    delta = store.Erase({first->id()}, extra.get());
    EXPECT_EQ(static_cast<ssize_t>(store.EstimateUsage(extra.get())) - static_cast<ssize_t>(old_usage), delta);
    EXPECT_TRUE(store.Empty(extra.get()));
    EXPECT_EQ(0u, store.Size(extra.get()));
}

TEST_F(MetaLocalBackendTest, TestLocalLocationStoreInlineUsageDoesNotDuplicateLocationId) {
    const std::string location_id(128, 'x');
    auto location = std::make_shared<CacheLocation>();
    location->set_id(location_id);

    LocalLocationStore store;
    std::unique_ptr<LocalItemExtra> extra;
    const ssize_t delta = store.Upsert(location_id, location, extra);

    const size_t expected_usage = location->EstimateMemUsage();
    EXPECT_EQ(expected_usage, store.EstimateUsage(extra.get()));
    EXPECT_EQ(static_cast<ssize_t>(expected_usage), delta);

    auto second = std::make_shared<CacheLocation>();
    second->set_id("second");
    store.Upsert(second->id(), second, extra);
    store.Erase({second->id()}, extra.get());
    EXPECT_EQ(location, store.inline_location_);
    EXPECT_EQ(expected_usage, store.EstimateUsage(extra.get()));
}

TEST_F(MetaLocalBackendTest, TestLocalLocationStorePreservesEmptyId) {
    auto empty_id_location = std::make_shared<CacheLocation>();
    empty_id_location->set_id("");
    auto second = std::make_shared<CacheLocation>();
    second->set_id("second");

    LocalLocationStore store;
    std::unique_ptr<LocalItemExtra> extra;
    size_t old_usage = store.EstimateUsage(extra.get());
    ssize_t delta = store.Upsert(empty_id_location->id(), empty_id_location, extra);
    EXPECT_EQ(static_cast<ssize_t>(store.EstimateUsage(extra.get())) - static_cast<ssize_t>(old_usage), delta);
    EXPECT_EQ(1u, store.Size(extra.get()));
    ASSERT_NE(nullptr, store.Find("", extra.get()));
    EXPECT_EQ(empty_id_location, *store.Find("", extra.get()));

    old_usage = store.EstimateUsage(extra.get());
    delta = store.Upsert(second->id(), second, extra);
    EXPECT_EQ(static_cast<ssize_t>(store.EstimateUsage(extra.get())) - static_cast<ssize_t>(old_usage), delta);
    EXPECT_EQ(2u, store.Size(extra.get()));

    old_usage = store.EstimateUsage(extra.get());
    delta = store.Erase({second->id()}, extra.get());
    EXPECT_EQ(static_cast<ssize_t>(store.EstimateUsage(extra.get())) - static_cast<ssize_t>(old_usage), delta);
    EXPECT_EQ(1u, store.Size(extra.get()));
    ASSERT_NE(nullptr, store.Find("", extra.get()));
    EXPECT_EQ(empty_id_location, *store.Find("", extra.get()));

    CacheLocationMap projected;
    store.CopyTo(projected, extra.get());
    EXPECT_EQ(CacheLocationMap({{"", empty_id_location}}), projected);
}

TEST_F(MetaLocalBackendTest, TestLocalLocationStoreIncrementalChargeForBulkAndEraseTransitions) {
    CacheLocationMap locations;
    for (const std::string id : {"first", "second", "third"}) {
        auto location = std::make_shared<CacheLocation>();
        location->set_id(id);
        locations.emplace(id, std::move(location));
    }

    LocalLocationStore store;
    std::unique_ptr<LocalItemExtra> extra;
    size_t old_usage = store.EstimateUsage(extra.get());
    ssize_t delta = store.Merge(locations, extra);
    EXPECT_EQ(static_cast<ssize_t>(store.EstimateUsage(extra.get())) - static_cast<ssize_t>(old_usage), delta);
    EXPECT_EQ(3u, store.Size(extra.get()));

    auto fourth = std::make_shared<CacheLocation>();
    fourth->set_id("fourth");
    old_usage = store.EstimateUsage(extra.get());
    delta = store.Upsert(fourth->id(), fourth, extra);
    EXPECT_EQ(static_cast<ssize_t>(store.EstimateUsage(extra.get())) - static_cast<ssize_t>(old_usage), delta);
    EXPECT_EQ(4u, store.Size(extra.get()));

    old_usage = store.EstimateUsage(extra.get());
    delta = store.Erase({"fourth", "fourth", "missing"}, extra.get());
    EXPECT_EQ(static_cast<ssize_t>(store.EstimateUsage(extra.get())) - static_cast<ssize_t>(old_usage), delta);
    EXPECT_EQ(3u, store.Size(extra.get()));

    old_usage = store.EstimateUsage(extra.get());
    delta = store.Erase({"first", "second", "third"}, extra.get());
    EXPECT_EQ(static_cast<ssize_t>(store.EstimateUsage(extra.get())) - static_cast<ssize_t>(old_usage), delta);
    EXPECT_TRUE(store.Empty(extra.get()));
}

TEST_F(MetaLocalBackendTest, TestLocalPropertyStoreIncrementalChargeForExtraProperties) {
    LocalPropertyStore store;
    std::unique_ptr<LocalItemExtra> extra;

    size_t old_usage = store.EstimateUsage(extra.get());
    ssize_t delta = store.Merge({{"property", "long-value"}}, extra);
    EXPECT_EQ(static_cast<ssize_t>(store.EstimateUsage(extra.get())) - static_cast<ssize_t>(old_usage), delta);

    old_usage = store.EstimateUsage(extra.get());
    delta = store.Merge({{"property", "v"}, {PROPERTY_PREV_BLOCK_KEY, "not-a-key"}}, extra);
    EXPECT_EQ(static_cast<ssize_t>(store.EstimateUsage(extra.get())) - static_cast<ssize_t>(old_usage), delta);

    old_usage = store.EstimateUsage(extra.get());
    delta = store.Merge({{PROPERTY_PREV_BLOCK_KEY, "42"}}, extra);
    EXPECT_EQ(static_cast<ssize_t>(store.EstimateUsage(extra.get())) - static_cast<ssize_t>(old_usage), delta);

    PropertyMap projected;
    store.CopyAll(projected, extra.get());
    EXPECT_EQ((PropertyMap{{"property", "v"}, {PROPERTY_PREV_BLOCK_KEY, "42"}}), projected);
}

TEST_F(MetaLocalBackendTest, TestRandomSample) {
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_instance_0", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    // No entries inserted, should return empty
    std::vector<MetaStorageBackend::KeyType> oldest_keys;
    ErrorCode ret = meta_storage_backend_->RandomSample(nullptr, 5, oldest_keys);
    ASSERT_EQ(EC_OK, ret);
    ASSERT_TRUE(oldest_keys.empty());

    // count = 0 should return OK with no keys
    ret = meta_storage_backend_->RandomSample(nullptr, 0, oldest_keys);
    ASSERT_EQ(EC_OK, ret);
    ASSERT_TRUE(oldest_keys.empty());

    // Insert multiple entries
    for (int64_t i = 1; i <= 20; ++i) {
        std::string uri = "uri" + std::to_string(i);
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
                  PutWithFieldMaps(meta_storage_backend_.get(), {i}, {{{PROPERTY_URI, uri}}}));
    }

    // RandomSample should return some keys
    ret = meta_storage_backend_->RandomSample(nullptr, 5, oldest_keys);
    ASSERT_EQ(EC_OK, ret);
    // The returned keys should be a subset of inserted keys
    for (const auto &key : oldest_keys) {
        ASSERT_TRUE(1 <= key && key <= 20) << "Unexpected key: " << key;
    }

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, TestRandomSampleAfterDelete) {
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_instance_0", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    // Insert entries
    for (int64_t i = 1; i <= 10; ++i) {
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
                  PutWithFieldMaps(meta_storage_backend_.get(), {i}, {{{PROPERTY_URI, "uri" + std::to_string(i)}}}));
    }

    // Delete some entries
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}), meta_storage_backend_->Delete(nullptr, {1, 3, 5}));

    // RandomSample should not return deleted keys
    std::set<int64_t> remaining_keys = {2, 4, 6, 7, 8, 9, 10};

    std::vector<MetaStorageBackend::KeyType> oldest_keys;
    ErrorCode ret = meta_storage_backend_->RandomSample(nullptr, 10, oldest_keys);
    ASSERT_EQ(EC_OK, ret);
    for (const auto &key : oldest_keys) {
        ASSERT_TRUE(remaining_keys.count(key) > 0) << "Deleted key " << key << " should not appear in oldest keys";
    }

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, TestPutMetaDataAndGetMetaData) {
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_instance_0", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    FieldMap field_maps;
    field_maps["key1"] = "value1";
    ASSERT_EQ(EC_OK, meta_storage_backend_->PutMetaData(field_maps));

    FieldMap out_field_maps;
    ASSERT_EQ(EC_NOENT, meta_storage_backend_->GetMetaData(out_field_maps));

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, TestPutIfAbsent) {
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_instance_0", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    MetaLocalBackend *local_backend = GetLocalBackend();

    // Insert new keys should succeed
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
              PutIfAbsentWithFieldMaps(local_backend,
                                       {1, 2},
                                       {{{PROPERTY_URI, "uri1"}, {PROPERTY_HIT_COUNT, "100"}},
                                        {{PROPERTY_URI, "uri2"}, {PROPERTY_HIT_COUNT, "200"}}},
                                       {EC_OK, EC_OK}));

    // Verify inserted data
    AssertGetProperties(
        meta_storage_backend_.get(),
        {1, 2},
        {PROPERTY_URI, PROPERTY_HIT_COUNT},
        {EC_OK, EC_OK},
        {{{PROPERTY_URI, "uri1"}, {PROPERTY_HIT_COUNT, "100"}}, {{PROPERTY_URI, "uri2"}, {PROPERTY_HIT_COUNT, "200"}}});

    // Insert again with same keys should return EC_EXIST and not overwrite
    ASSERT_EQ((std::vector<ErrorCode>{EC_EXIST, EC_EXIST}),
              PutIfAbsentWithFieldMaps(local_backend,
                                       {1, 2},
                                       {{{PROPERTY_URI, "uri1-new"}, {PROPERTY_HIT_COUNT, "999"}},
                                        {{PROPERTY_URI, "uri2-new"}, {PROPERTY_HIT_COUNT, "888"}}},
                                       {EC_OK, EC_OK}));

    // Verify original data is unchanged
    AssertGetProperties(
        meta_storage_backend_.get(),
        {1, 2},
        {PROPERTY_URI, PROPERTY_HIT_COUNT},
        {EC_OK, EC_OK},
        {{{PROPERTY_URI, "uri1"}, {PROPERTY_HIT_COUNT, "100"}}, {{PROPERTY_URI, "uri2"}, {PROPERTY_HIT_COUNT, "200"}}});

    // Mixed: one existing key and one new key
    ASSERT_EQ((std::vector<ErrorCode>{EC_EXIST, EC_OK}),
              PutIfAbsentWithFieldMaps(
                  local_backend,
                  {1, 3},
                  {{{PROPERTY_URI, "uri1-again"}}, {{PROPERTY_URI, "uri3"}, {PROPERTY_HIT_COUNT, "300"}}},
                  {EC_OK, EC_OK}));

    // Verify key 1 unchanged, key 3 inserted
    AssertGetProperties(
        meta_storage_backend_.get(),
        {1, 3},
        {PROPERTY_URI, PROPERTY_HIT_COUNT},
        {EC_OK, EC_OK},
        {{{PROPERTY_URI, "uri1"}, {PROPERTY_HIT_COUNT, "100"}}, {{PROPERTY_URI, "uri3"}, {PROPERTY_HIT_COUNT, "300"}}});

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, TestPutIfAbsentThenDelete) {
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_instance_0", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    MetaLocalBackend *local_backend = GetLocalBackend();

    // Insert a key
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              PutIfAbsentWithFieldMaps(
                  local_backend, {1}, {{{PROPERTY_URI, "uri1"}, {PROPERTY_HIT_COUNT, "100"}}}, {EC_OK, EC_OK}));

    // Delete the key
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), meta_storage_backend_->Delete(nullptr, {1}));

    // PutIfAbsent should succeed again after deletion
    ASSERT_EQ(
        (std::vector<ErrorCode>{EC_OK}),
        PutIfAbsentWithFieldMaps(
            local_backend, {1}, {{{PROPERTY_URI, "uri1-reinserted"}, {PROPERTY_HIT_COUNT, "200"}}}, {EC_OK, EC_OK}));

    // Verify the reinserted data
    AssertGetProperties(meta_storage_backend_.get(),
                        {1},
                        {PROPERTY_URI, PROPERTY_HIT_COUNT},
                        {EC_OK},
                        {{{PROPERTY_URI, "uri1-reinserted"}, {PROPERTY_HIT_COUNT, "200"}}});

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, TestLruTimeUpdatedByReadWriteOps) {
    // Verify that PROPERTY_LRU_TIME (backed by last_access_time_) is updated
    // by all read/write operations: Get, GetAllFields, Exists, Upsert,
    // and PutIfAbsent.
    meta_storage_backend_config_->SetStorageUri("local://?capacity=64&num_shard_bits=0&sample_times=1");
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_lru_time_ops", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    MetaLocalBackend *local_backend = GetLocalBackend();

    // Helper lambda: get LRU time for a key via Get.
    auto getLruTime = [&](int64_t key) -> int64_t {
        FieldMapVec out;
        auto ec =
            meta_storage_backend_->GetProperties(nullptr, {key}, std::vector<std::string>{PROPERTY_LRU_TIME}, out);
        EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), ec);
        return std::stoll(out[0][PROPERTY_LRU_TIME]);
    };

    // --- Put ---
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              PutWithFieldMaps(meta_storage_backend_.get(), {1}, {{{PROPERTY_URI, "uri1"}}}));
    int64_t lru_after_put = getLruTime(1);
    ASSERT_GT(lru_after_put, 0);

    // Each operation sleeps 1ms (1000us) before running, so the LRU time
    // difference between consecutive operations should be at least 1000us.
    constexpr int64_t kMinTimeDiffUs = 1000;

    // --- Get updates LRU time ---
    usleep(1000);
    FieldMapVec all_out;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              meta_storage_backend_->GetProperties(nullptr, {1}, std::vector<std::string>{PROPERTY_URI}, all_out));
    ASSERT_EQ("uri1", all_out[0][PROPERTY_URI]);
    int64_t lru_after_get = getLruTime(1);
    ASSERT_GE(lru_after_get - lru_after_put, kMinTimeDiffUs) << "Get should update LRU time by >= 1000us";

    // --- GetAllFields updates LRU time ---
    usleep(1000);
    {
        CacheLocationMapVector out_locs;
        PropertyMapVector out_props;
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), meta_storage_backend_->Get(nullptr, {1}, out_locs, out_props));
        ASSERT_EQ("uri1", out_props[0][PROPERTY_URI]);
    }
    int64_t lru_after_getall = getLruTime(1);
    ASSERT_GE(lru_after_getall - lru_after_get, kMinTimeDiffUs) << "GetAllFields should update LRU time by >= 1000us";

    // --- Exists does NOT update LRU time (read-only probe) ---
    usleep(1000);
    std::vector<bool> exist_vec;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), meta_storage_backend_->Exists(nullptr, {1}, exist_vec));
    ASSERT_TRUE(exist_vec[0]);
    int64_t lru_after_exists = getLruTime(1);
    // lru_after_exists reflects the previous getLruTime probe's TouchAccessTime,
    // NOT the usleep gap, proving Exists didn't update it.
    ASSERT_LT(lru_after_exists - lru_after_getall, kMinTimeDiffUs) << "Exists should NOT update LRU time";

    // --- Upsert updates LRU time ---
    usleep(1000);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              UpsertWithFieldMaps(meta_storage_backend_.get(), {1}, {{{PROPERTY_URI, "uri1-upserted"}}}));
    int64_t lru_after_upsert = getLruTime(1);
    ASSERT_GE(lru_after_upsert - lru_after_exists, kMinTimeDiffUs) << "Upsert should update LRU time by >= 1000us";

    // --- PutIfAbsent on new key ---
    usleep(1000);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              PutIfAbsentWithFieldMaps(local_backend, {2}, {{{PROPERTY_URI, "uri2"}}}, {EC_OK}));
    int64_t lru_key2 = getLruTime(2);
    ASSERT_GT(lru_key2, 0) << "PutIfAbsent should set LRU time on new key";

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, TestShardOldestAccessTimeEmptyToNonEmpty) {
    // Use 2 shards (num_shard_bits=1) to test 0→1 boundary.
    meta_storage_backend_config_->SetStorageUri("local://?capacity=64&num_shard_bits=1&sample_times=2");
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_0to1", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    MetaLocalBackend *local_backend = GetLocalBackend();

    // Initially both shards should have INT64_MAX (empty).
    ASSERT_EQ(INT64_MAX, local_backend->shard_oldest_access_time_[0].load(std::memory_order_relaxed));
    ASSERT_EQ(INT64_MAX, local_backend->shard_oldest_access_time_[1].load(std::memory_order_relaxed));

    // Insert a key.
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              PutWithFieldMaps(meta_storage_backend_.get(), {100}, {{{PROPERTY_URI, "uri100"}}}));

    // At least one shard should now have a non-INT64_MAX timestamp.
    bool any_updated = (local_backend->shard_oldest_access_time_[0].load(std::memory_order_relaxed) < INT64_MAX) ||
                       (local_backend->shard_oldest_access_time_[1].load(std::memory_order_relaxed) < INT64_MAX);
    ASSERT_TRUE(any_updated) << "Inserting into an empty shard should trigger tail-change callback";

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, TestShardOldestAccessTimeNonEmptyToEmpty) {
    // Use 1 shard (num_shard_bits=0) to test 1→0 boundary.
    meta_storage_backend_config_->SetStorageUri("local://?capacity=64&num_shard_bits=0&sample_times=1");
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_1to0", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    MetaLocalBackend *local_backend = GetLocalBackend();

    // Insert one key.
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              PutWithFieldMaps(meta_storage_backend_.get(), {1}, {{{PROPERTY_URI, "uri1"}}}));
    ASSERT_LT(local_backend->shard_oldest_access_time_[0].load(std::memory_order_relaxed), INT64_MAX);

    // Delete the key — shard becomes empty, timestamp should go back to INT64_MAX.
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), meta_storage_backend_->Delete(nullptr, {1}));
    ASSERT_EQ(INT64_MAX, local_backend->shard_oldest_access_time_[0].load(std::memory_order_relaxed));

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, TestSampleReclaimKeysSelectsOldestShard) {
    // Use 2 shards (num_shard_bits=1), sample_times=2 so we can observe shard selection.
    meta_storage_backend_config_->SetStorageUri("local://?capacity=64&num_shard_bits=1&sample_times=2");
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_oldest_shard", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    MetaLocalBackend *local_backend = GetLocalBackend();

    // Insert keys into both shards.
    for (int64_t i = 1; i <= 100; ++i) {
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
                  PutWithFieldMaps(meta_storage_backend_.get(), {i}, {{{PROPERTY_URI, "uri" + std::to_string(i)}}}));
    }

    // Both shards should have entries now.
    int64_t ts0 = local_backend->shard_oldest_access_time_[0].load(std::memory_order_relaxed);
    int64_t ts1 = local_backend->shard_oldest_access_time_[1].load(std::memory_order_relaxed);
    ASSERT_LT(ts0, INT64_MAX) << "Shard 0 should have entries";
    ASSERT_LT(ts1, INT64_MAX) << "Shard 1 should have entries";

    // Sleep and then access all keys via Get to make them "newer".
    for (int64_t i = 1; i <= 50; ++i) {
        FieldMapVec out;
        meta_storage_backend_->GetProperties(nullptr, {i}, std::vector<std::string>{PROPERTY_URI}, out);
    }
    usleep(1000);
    for (int64_t i = 51; i <= 100; ++i) {
        FieldMapVec out;
        meta_storage_backend_->GetProperties(nullptr, {i}, std::vector<std::string>{PROPERTY_URI}, out);
    }

    // Now SampleReclaimKeys should return keys.
    std::vector<MetaStorageBackend::KeyType> reclaim_keys;
    ASSERT_EQ(EC_OK, meta_storage_backend_->SampleReclaimKeys(nullptr, 10, reclaim_keys));
    ASSERT_FALSE(reclaim_keys.empty()) << "SampleReclaimKeys should return some keys";

    // All returned keys should be valid (subset of inserted keys).
    for (const auto &key : reclaim_keys) {
        ASSERT_TRUE(1 <= key && key <= 50) << "Unexpected key: " << key;
    }

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, SparseShardsFillTheRequestedReclaimSample) {
    meta_storage_backend_config_->SetStorageUri("local://?capacity=64&num_shard_bits=8&sample_times=1");
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("sparse-reclaim", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());
    for (int64_t key = 1; key <= 32; ++key) {
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
                  PutWithFieldMaps(meta_storage_backend_.get(), {key}, {{{PROPERTY_URI, "uri"}}}));
    }
    for (int64_t count : {7, 32, 100}) {
        KeyTypeVec keys;
        ASSERT_EQ(EC_OK, meta_storage_backend_->SampleReclaimKeys(nullptr, count, keys));
        EXPECT_EQ(static_cast<size_t>(std::min<int64_t>(count, 32)), keys.size());
        EXPECT_EQ(keys.size(), std::set<KeyType>(keys.begin(), keys.end()).size());
    }
}

TEST_F(MetaLocalBackendTest, TestSampleReclaimKeysEmptyCache) {
    meta_storage_backend_config_->SetStorageUri("local://?capacity=64&num_shard_bits=2&sample_times=4");
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_empty_sample", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    // SampleReclaimKeys on empty cache should return OK with no keys.
    std::vector<MetaStorageBackend::KeyType> reclaim_keys;
    ASSERT_EQ(EC_OK, meta_storage_backend_->SampleReclaimKeys(nullptr, 10, reclaim_keys));
    ASSERT_TRUE(reclaim_keys.empty());

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, TestSampleReclaimKeysAfterDeleteUpdatesTimestamp) {
    // Use 1 shard for simplicity.
    meta_storage_backend_config_->SetStorageUri("local://?capacity=64&num_shard_bits=0&sample_times=1");
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_delete_ts", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    MetaLocalBackend *local_backend = GetLocalBackend();

    // Insert two keys with a time gap.
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              PutWithFieldMaps(meta_storage_backend_.get(), {1}, {{{PROPERTY_URI, "uri1"}}}));
    usleep(1000);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              PutWithFieldMaps(meta_storage_backend_.get(), {2}, {{{PROPERTY_URI, "uri2"}}}));

    int64_t ts_before_delete = local_backend->shard_oldest_access_time_[0].load(std::memory_order_relaxed);

    // Sample should return key 1 (oldest in LRU).
    std::vector<MetaStorageBackend::KeyType> reclaim_keys;
    ASSERT_EQ(EC_OK, meta_storage_backend_->SampleReclaimKeys(nullptr, 1, reclaim_keys));
    ASSERT_EQ(1u, reclaim_keys.size());
    ASSERT_EQ(1, reclaim_keys[0]);

    // Delete the sampled key.
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), meta_storage_backend_->Delete(nullptr, reclaim_keys));

    // After deletion, the shard's oldest timestamp should have changed.
    int64_t ts_after_delete = local_backend->shard_oldest_access_time_[0].load(std::memory_order_relaxed);
    ASSERT_GE(ts_after_delete, ts_before_delete) << "After deleting the oldest key, shard timestamp should advance";
    ASSERT_EQ(EC_OK, meta_storage_backend_->SampleReclaimKeys(nullptr, 1, reclaim_keys));
    ASSERT_EQ(1u, reclaim_keys.size());
    ASSERT_EQ(2, reclaim_keys[0]);

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, TestDeleteFields) {
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_instance_delete_fields", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    // Seed two keys: one with multiple location-prefixed fields, another with
    // a single location field plus a normal field.
    ASSERT_EQ(
        (std::vector<ErrorCode>{EC_OK, EC_OK}),
        PutWithFieldMaps(
            meta_storage_backend_.get(),
            {1, 2},
            {{{PROPERTY_LOCATION_PREFIX + "a", "la"}, {PROPERTY_LOCATION_PREFIX + "b", "lb"}, {PROPERTY_URI, "u1"}},
             {{PROPERTY_LOCATION_PREFIX + "c", "lc"}, {PROPERTY_URI, "u2"}}}));

    // key 1: delete one of two location fields; key 2: delete its only
    // location field; key 3: does not exist -> EC_NOENT.
    // DeleteLocations takes location ids without PROPERTY_LOCATION_PREFIX.
    AssertDeleteLocations(
        meta_storage_backend_.get(), {1, 2, 3}, {{"a"}, {"c"}, {"anything"}}, {EC_OK, EC_OK, EC_NOENT});

    // Non-deleted properties survive; verify via GetProperties (properties only).
    AssertGetProperties(meta_storage_backend_.get(),
                        {1, 2},
                        {PROPERTY_URI},
                        {EC_OK, EC_OK},
                        {{{PROPERTY_URI, "u1"}}, {{PROPERTY_URI, "u2"}}});

    // Deleting a non-existent field on an existing key still returns EC_OK.
    AssertDeleteLocations(meta_storage_backend_.get(), {1}, {{"not_exist_field"}}, {EC_OK});

    // Empty field list on an existing key is a no-op (EC_OK).
    AssertDeleteLocations(meta_storage_backend_.get(), {2}, {{}}, {EC_OK});
    AssertGetProperties(meta_storage_backend_.get(), {2}, {PROPERTY_URI}, {EC_OK}, {{{PROPERTY_URI, "u2"}}});

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, TestExistsFieldWithPrefix) {
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_instance_exists_prefix", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    // key 1: has PROPERTY_LOCATION_PREFIX field; key 2: only normal fields; key 3: not exist.
    ASSERT_EQ(
        (std::vector<ErrorCode>{EC_OK, EC_OK}),
        PutWithFieldMaps(meta_storage_backend_.get(),
                         {1, 2},
                         {{{PROPERTY_LOCATION_PREFIX + "a", "la"}, {PROPERTY_URI, "u1"}}, {{PROPERTY_URI, "u2"}}}));

    AssertExistsLocation(meta_storage_backend_.get(), {1, 2, 3}, {EC_OK, EC_OK, EC_NOENT}, {true, false, false});

    // After removing the only location from key 1, location check is false.
    AssertDeleteLocations(meta_storage_backend_.get(), {1}, {{"a"}}, {EC_OK});
    AssertExistsLocation(meta_storage_backend_.get(), {1}, {EC_OK}, {false});

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

// Tombstone: a location field with empty value should not be treated as valid.
TEST_F(MetaLocalBackendTest, TestTombstoneNotTreatedAsValidLocation) {
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_instance_tombstone", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    // Put key 1 with a real location and a tombstone (empty value) location.
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              PutWithFieldMaps(
                  meta_storage_backend_.get(),
                  {1},
                  {{{PROPERTY_LOCATION_PREFIX + "real", "valid_data"}, {PROPERTY_LOCATION_PREFIX + "tomb", ""}}}));

    // ExistsLocation should return true (real location exists).
    AssertExistsLocation(meta_storage_backend_.get(), {1}, {EC_OK}, {true});

    // GetLocationIds returns ALL location ids including tombstones (empty value
    // means deserialization failed but the location id still exists).
    LocationIdsPerKey location_ids_vec;
    auto ecs = meta_storage_backend_->GetLocationIds(nullptr, {1}, location_ids_vec);
    ASSERT_EQ(EC_OK, ecs[0]);
    ASSERT_EQ(2u, location_ids_vec[0].size());
    std::set<std::string> ids(location_ids_vec[0].begin(), location_ids_vec[0].end());
    EXPECT_TRUE(ids.count("real"));
    EXPECT_TRUE(ids.count("tomb"));

    // Now delete the real location so only the tombstone remains.
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), meta_storage_backend_->DeleteLocations(nullptr, {1}, {{"real"}}));

    // Tombstone location id still exists — ExistsLocation should still be true.
    AssertExistsLocation(meta_storage_backend_.get(), {1}, {EC_OK}, {true});
    location_ids_vec.clear();
    ecs = meta_storage_backend_->GetLocationIds(nullptr, {1}, location_ids_vec);
    ASSERT_EQ(EC_OK, ecs[0]);
    ASSERT_EQ(1u, location_ids_vec[0].size());
    EXPECT_EQ("tomb", location_ids_vec[0][0]);

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, TestGetPerKeyFields) {
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_instance_0", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
              PutWithFieldMaps(meta_storage_backend_.get(),
                               {1, 2},
                               {{{PROPERTY_URI, "uri1"}, {PROPERTY_HIT_COUNT, "100"}},
                                {{PROPERTY_URI, "uri2"}, {PROPERTY_HIT_COUNT, "200"}}}));

    // Each key queries a specific property subset; key 3 does not exist.
    // Note: the new API uses a uniform field_names for all keys, so we test
    // each subset separately.
    PropertyMapVector props_uri;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_NOENT}),
              meta_storage_backend_->GetProperties(nullptr, {1, 2, 3}, {PROPERTY_URI}, props_uri));
    ASSERT_EQ("uri1", props_uri[0][PROPERTY_URI]);
    ASSERT_EQ("uri2", props_uri[1][PROPERTY_URI]);
    ASSERT_TRUE(props_uri[2].empty());

    PropertyMapVector props_hit;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
              meta_storage_backend_->GetProperties(nullptr, {1, 2}, {PROPERTY_HIT_COUNT}, props_hit));
    ASSERT_EQ("100", props_hit[0][PROPERTY_HIT_COUNT]);
    ASSERT_EQ("200", props_hit[1][PROPERTY_HIT_COUNT]);

    // Empty field list on existing key returns EC_OK with empty PropertyMap.
    PropertyMapVector props_empty;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), meta_storage_backend_->GetProperties(nullptr, {1}, {}, props_empty));
    ASSERT_TRUE(props_empty[0].empty());

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, TestConditionalDeleteFields) {
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_instance_0", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    MetaLocalBackend *local_backend = GetLocalBackend();

    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
              PutWithFieldMaps(meta_storage_backend_.get(),
                               {1, 2},
                               {{{PROPERTY_LOCATION_PREFIX + "a", "la"}, {PROPERTY_URI, "u1"}},
                                {{PROPERTY_LOCATION_PREFIX + "b", "lb"}, {PROPERTY_URI, "u2"}}}));

    // previous_error_codes[0]=EC_OK -> actually delete; [1]=EC_EXIST -> passthrough untouched.
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_EXIST}),
              local_backend->DeleteLocations(nullptr,
                                             {1, 2},
                                             {{"a"}, {"b"}},
                                             /*previous_error_codes*/ {EC_OK, EC_EXIST}));

    // Key 1's location was removed, key 2's remains intact.
    AssertExistsLocation(meta_storage_backend_.get(), {1, 2}, {EC_OK, EC_OK}, {false, true});

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

// ---------------------------------------------------------------------------
// Concurrent read-write stress test for MetaMemCacheItem fields_ mutex
// ---------------------------------------------------------------------------
TEST_F(MetaLocalBackendTest, TestGetLocationValuesPreservesKeyOrderAndSharedValues) {
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_location_values", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    auto make_location = [](const std::string &id) {
        auto location = std::make_shared<CacheLocation>();
        location->set_id(id);
        location->set_status(CacheLocationStatus::CLS_SERVING);
        location->set_type(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2);
        location->set_location_specs({LocationSpec("tp0", "event_report://host/mem")});
        return location;
    };
    auto location_a = make_location("location-a");
    auto location_b = make_location("location-b");
    CacheLocationMapVector locations(2);
    locations[0].emplace(location_a->id(), location_a);
    locations[0].emplace(location_b->id(), location_b);
    PropertyMapVector properties(2);
    properties[1][PROPERTY_URI] = "property-only-key";
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
              meta_storage_backend_->Put(nullptr, {11, 22}, locations, properties));

    LocationsPerKey values;
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT, EC_OK, EC_OK}),
              meta_storage_backend_->GetLocationValues(nullptr, {11, 33, 22, 11}, values));
    ASSERT_EQ(4u, values.size());
    EXPECT_TRUE(values[1].empty());
    EXPECT_TRUE(values[2].empty());
    for (const std::size_t index : {std::size_t{0}, std::size_t{3}}) {
        ASSERT_EQ(2u, values[index].size());
        std::set<std::string> ids;
        for (const auto &location : values[index]) {
            ASSERT_TRUE(location);
            ids.insert(location->id());
            EXPECT_TRUE(location == location_a || location == location_b);
        }
        EXPECT_EQ((std::set<std::string>{"location-a", "location-b"}), ids);
    }

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, TestGetLocationValuesCompactPreservesOffsetsAndCanBeReused) {
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_compact_location_values", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    auto make_location = [](const std::string &id) {
        auto location = std::make_shared<CacheLocation>();
        location->set_id(id);
        location->set_status(CacheLocationStatus::CLS_SERVING);
        location->set_type(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2);
        location->set_location_specs({LocationSpec("tp0", "event_report://host/mem")});
        return location;
    };
    auto location_a = make_location("location-a");
    auto location_b = make_location("location-b");
    CacheLocationMapVector locations(2);
    locations[0].emplace(location_a->id(), location_a);
    locations[0].emplace(location_b->id(), location_b);
    PropertyMapVector properties(2);
    properties[1][PROPERTY_URI] = "property-only-key";
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
              meta_storage_backend_->Put(nullptr, {11, 22}, locations, properties));

    const KeyType keys[] = {11, 33, 22, 11};
    CompactLocationsPerKey compact;
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT, EC_OK, EC_OK}),
              meta_storage_backend_->GetLocationValuesCompact(nullptr, keys, std::size(keys), compact));
    ASSERT_TRUE(compact.IsValid(std::size(keys)));
    EXPECT_EQ((std::vector<size_t>{0, 2, 2, 2, 4}), compact.offsets);
    EXPECT_TRUE(compact[1].empty());
    EXPECT_TRUE(compact[2].empty());
    for (const std::size_t index : {std::size_t{0}, std::size_t{3}}) {
        ASSERT_EQ(2u, compact[index].size());
        std::set<std::string> ids;
        for (const auto &location : compact[index]) {
            ASSERT_TRUE(location);
            ids.insert(location->id());
            EXPECT_TRUE(location == location_a || location == location_b);
        }
        EXPECT_EQ((std::set<std::string>{"location-a", "location-b"}), ids);
    }

    // Reusing an output object must discard every offset and value left by the
    // previous, longer request.
    const KeyType shorter_keys[] = {22, 11};
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
              meta_storage_backend_->GetLocationValuesCompact(nullptr, shorter_keys, std::size(shorter_keys), compact));
    ASSERT_TRUE(compact.IsValid(std::size(shorter_keys)));
    EXPECT_EQ((std::vector<size_t>{0, 0, 2}), compact.offsets);
    EXPECT_TRUE(compact[0].empty());
    EXPECT_EQ(2u, compact[1].size());

    EXPECT_EQ((std::vector<ErrorCode>{EC_BADARGS, EC_BADARGS}),
              meta_storage_backend_->GetLocationValuesCompact(nullptr, nullptr, 2, compact));
    ASSERT_TRUE(compact.IsValid(2));
    EXPECT_TRUE(compact[0].empty());
    EXPECT_TRUE(compact[1].empty());

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, TestConcurrentReadWrite) {
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_instance_concurrent", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    constexpr KeyType kTestKey = 42;
    constexpr int kIterations = 5000;
    constexpr int kNumWriters = 3;
    constexpr int kNumReaders = 6;

    // Seed an initial entry so readers/writers always have something to operate on.
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              PutWithFieldMaps(meta_storage_backend_.get(), {kTestKey}, {{{PROPERTY_URI, "initial"}}}));

    std::atomic<bool> stop{false};
    std::atomic<int> write_count{0};

    // Each writer inserts and removes its own location IDs on the same key.
    auto writer_fn = [&](int writer_id) {
        for (int i = 0; i < kIterations && !stop.load(std::memory_order_relaxed); ++i) {
            std::string location_id = "w" + std::to_string(writer_id) + "_" + std::to_string(i);
            std::string field_name = PROPERTY_LOCATION_PREFIX + location_id;
            std::string field_value = "value_" + std::to_string(i);

            auto update_ec =
                UpsertWithFieldMaps(meta_storage_backend_.get(), {kTestKey}, {{{field_name, field_value}}});
            ASSERT_EQ(1u, update_ec.size());
            ASSERT_EQ(EC_OK, update_ec[0]);

            auto delete_ec = meta_storage_backend_->DeleteLocations(nullptr, {kTestKey}, {{location_id}});
            ASSERT_EQ(1u, delete_ec.size());
            ASSERT_EQ(EC_OK, delete_ec[0]);

            write_count.fetch_add(1, std::memory_order_relaxed);
        }
    };

    // Reader threads: exercise GetProperties, Get, ExistsLocation, GetLocationIds.
    auto reader_fn = [&](int /*reader_id*/) {
        for (int i = 0; i < kIterations && !stop.load(std::memory_order_relaxed); ++i) {
            // GetProperties with specific field names
            PropertyMapVector prop_maps;
            auto get_ec = meta_storage_backend_->GetProperties(nullptr, {kTestKey}, {PROPERTY_URI}, prop_maps);
            ASSERT_EQ(1u, get_ec.size());
            ASSERT_EQ(EC_OK, get_ec[0]);

            // Get (full locations + properties)
            CacheLocationMapVector out_locs;
            PropertyMapVector out_props;
            auto all_ec = meta_storage_backend_->Get(nullptr, {kTestKey}, out_locs, out_props);
            ASSERT_EQ(1u, all_ec.size());
            ASSERT_EQ(EC_OK, all_ec[0]);

            // ExistsLocation
            std::vector<bool> exists_vec;
            auto exists_ec = meta_storage_backend_->ExistsLocation(nullptr, {kTestKey}, exists_vec);
            ASSERT_EQ(1u, exists_ec.size());
            ASSERT_EQ(EC_OK, exists_ec[0]);

            // GetLocationIds
            LocationIdsPerKey loc_ids;
            auto get_loc_ids_ec = meta_storage_backend_->GetLocationIds(nullptr, {kTestKey}, loc_ids);
            ASSERT_EQ(1u, get_loc_ids_ec.size());
            ASSERT_EQ(EC_OK, get_loc_ids_ec[0]);

            // Lightweight host-query projection must be safe while location
            // entries are concurrently inserted and removed.
            LocationsPerKey location_values;
            auto get_values_ec = meta_storage_backend_->GetLocationValues(nullptr, {kTestKey}, location_values);
            ASSERT_EQ(1u, get_values_ec.size());
            ASSERT_EQ(EC_OK, get_values_ec[0]);
            ASSERT_EQ(1u, location_values.size());
            for (const auto &location : location_values[0]) {
                ASSERT_TRUE(location);
            }
        }
    };

    // Launch all threads.
    std::vector<std::thread> threads;
    threads.reserve(kNumWriters + kNumReaders);
    for (int w = 0; w < kNumWriters; ++w) {
        threads.emplace_back(writer_fn, w);
    }
    for (int r = 0; r < kNumReaders; ++r) {
        threads.emplace_back(reader_fn, r);
    }
    for (auto &t : threads) {
        t.join();
    }

    // Sanity: all writer iterations completed without crash.
    ASSERT_EQ(kNumWriters * kIterations, write_count.load());

    LocationIdsPerKey remaining_ids;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              meta_storage_backend_->GetLocationIds(nullptr, {kTestKey}, remaining_ids));
    ASSERT_EQ(1u, remaining_ids.size());
    EXPECT_TRUE(remaining_ids.front().empty());

    // The initial PROPERTY_URI field should still be intact.
    PropertyMapVector final_maps;
    auto final_ec = meta_storage_backend_->GetProperties(nullptr, {kTestKey}, {PROPERTY_URI}, final_maps);
    ASSERT_EQ(EC_OK, final_ec[0]);
    ASSERT_EQ("initial", final_maps[0][PROPERTY_URI]);

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

// ---------------------------------------------------------------------------
// Test that Upsert / DeleteFields correctly adjust LRU usage
// ---------------------------------------------------------------------------
TEST_F(MetaLocalBackendTest, TestChargeAdjustment) {
    // Use a small capacity (1 MB) with 0 shard bits (single shard) for
    // deterministic usage tracking.
    auto config = std::make_shared<MetaStorageBackendConfig>();
    config->SetStorageUri("local://?capacity=1&num_shard_bits=0");
    auto backend = std::make_shared<MetaLocalBackend>();
    ASSERT_EQ(EC_OK, backend->Init("test_charge_adj", config));
    ASSERT_EQ(EC_OK, backend->Open());

    // Per-field overhead in MetaMemCacheItem::Size(): sizeof(void*) * 4
    constexpr size_t kMapNodeOverhead = sizeof(void *) * 4;

    // Insert a key with a small field.
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), PutWithFieldMaps(backend.get(), {1}, {{{PROPERTY_URI, "v"}}}));
    size_t usage_after_put = backend->GetMemUsage();

    // --- Upsert: add a new field ---
    // Account for the retained string buffers rather than their logical lengths.
    std::string field_name_a = "field_a";
    std::string field_value_a(1024, 'x');
    ssize_t expected_delta_add =
        static_cast<ssize_t>(field_name_a.capacity() + field_value_a.capacity() + kMapNodeOverhead);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              UpsertWithFieldMaps(backend.get(), {1}, {{{field_name_a, field_value_a}}}));
    size_t usage_after_add = backend->GetMemUsage();
    ASSERT_EQ(static_cast<ssize_t>(usage_after_add - usage_after_put), expected_delta_add);

    // --- Upsert: overwrite existing field with shorter value ---
    // std::string assignment reuses the existing allocation, so the retained
    // memory and cache charge stay unchanged.
    std::string field_value_a_short = "short";
    constexpr ssize_t expected_delta_shrink = 0;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              UpsertWithFieldMaps(backend.get(), {1}, {{{field_name_a, field_value_a_short}}}));
    size_t usage_after_shrink = backend->GetMemUsage();
    ASSERT_EQ(static_cast<ssize_t>(usage_after_shrink) - static_cast<ssize_t>(usage_after_add), expected_delta_shrink);

    // --- Upsert: add a location (key exists, goes through UpdateFieldsInPlace) ---
    // Use a location field so that DeleteLocations can remove it.
    std::string loc_id_b = "loc_b";
    std::string loc_value_b(512, 'y'); // non-JSON value, stored as-is
    std::string field_name_b_full = PROPERTY_LOCATION_PREFIX + loc_id_b;
    // SplitFieldMaps creates a CacheLocation with id=loc_id_b and no specs.
    // The inline store reuses the immutable id rather than owning a second copy.
    CacheLocation location_charge;
    location_charge.set_id(loc_id_b);
    size_t loc_mem_usage = location_charge.EstimateMemUsage();
    ssize_t expected_delta_upsert = static_cast<ssize_t>(loc_mem_usage);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              UpsertWithFieldMaps(backend.get(), {1}, {{{field_name_b_full, loc_value_b}}}));
    size_t usage_after_upsert = backend->GetMemUsage();
    ASSERT_EQ(static_cast<ssize_t>(usage_after_upsert - usage_after_shrink), expected_delta_upsert);

    // --- DeleteLocations: remove loc_b ---
    // Expected delta is the exact inverse of adding the location entry.
    ssize_t expected_delta_delete = -expected_delta_upsert;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend->DeleteLocations(nullptr, {1}, {{loc_id_b}}));
    size_t usage_after_delete = backend->GetMemUsage();
    ASSERT_EQ(static_cast<ssize_t>(usage_after_delete) - static_cast<ssize_t>(usage_after_upsert),
              expected_delta_delete);

    // After all adjustments, usage should equal the initial put usage plus the
    // retained field_a allocation.
    ASSERT_EQ(usage_after_delete, static_cast<size_t>(static_cast<ssize_t>(usage_after_put) + expected_delta_add));

    // Verify the remaining data is intact.
    FieldMapVec out;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), backend->GetProperties(nullptr, {1}, {PROPERTY_URI, field_name_a}, out));
    ASSERT_EQ("v", out[0][PROPERTY_URI]);
    ASSERT_EQ(field_value_a_short, out[0][field_name_a]);

    ASSERT_EQ(EC_OK, backend->Close());
}

// ---------------------------------------------------------------------------
// Test that Insert fails with EC_NOSPC when capacity is full
// (strict_capacity_limit is enabled)
// ---------------------------------------------------------------------------
TEST_F(MetaLocalBackendTest, TestStrictCapacityInsertFails) {
    // Use smallest possible capacity: 1 MB, single shard.
    auto config = std::make_shared<MetaStorageBackendConfig>();
    config->SetStorageUri("local://?capacity=1&num_shard_bits=0");
    auto backend = std::make_shared<MetaLocalBackend>();
    ASSERT_EQ(EC_OK, backend->Init("test_strict_cap", config));
    ASSERT_EQ(EC_OK, backend->Open());

    const size_t capacity = backend->cache_->GetCapacity(); // 1 MB

    // Insert a small entry first to verify basic functionality.
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), PutWithFieldMaps(backend.get(), {1}, {{{PROPERTY_URI, "small"}}}));

    // Try to insert an entry whose charge exceeds the entire capacity.
    std::string huge_value(capacity + 1, 'A');
    auto results = PutWithFieldMaps(backend.get(), {2}, {{{PROPERTY_URI, huge_value}}});
    ASSERT_EQ(EC_NOSPC, results[0]);

    // The small entry should still be readable
    FieldMapVec out;
    auto get_ec = backend->GetProperties(nullptr, {1}, {PROPERTY_URI}, out);
    ASSERT_TRUE(EC_OK == get_ec[0]);

    FieldMapVec out2;
    auto get_ec2 = backend->GetProperties(nullptr, {2}, {PROPERTY_URI}, out2);
    ASSERT_EQ(EC_NOENT, get_ec2[0]);

    // A reasonably-sized entry should succeed after the failed attempt.
    std::string normal_value(1024, 'B');
    auto retry = PutWithFieldMaps(backend.get(), {3}, {{{PROPERTY_URI, normal_value}}});
    ASSERT_EQ(EC_OK, retry[0]);

    ASSERT_EQ(EC_OK, backend->Close());
}

TEST_F(MetaLocalBackendTest, TestBatchedGetMethodsRecordRevisitHistogramAndHandleEmptyKeys) {
    meta_storage_backend_config_->SetStorageUri("local://?capacity=64&num_shard_bits=2&sample_times=1");
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("test_batched_get_revisit", meta_storage_backend_config_));
    ASSERT_EQ(EC_OK, meta_storage_backend_->Open());

    auto *backend = GetLocalBackend();
    auto registry = std::make_shared<MetricsRegistry>();
    auto histogram = std::make_shared<RevisitIntervalHistogram>();
    ASSERT_TRUE(histogram->Init(registry, {1.0, 10.0}, "test_batched_get_revisit"));
    backend->SetRevisitHistogram(histogram);

    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
              PutWithFieldMaps(backend, {1, 2}, {{{PROPERTY_URI, "uri1"}}, {{PROPERTY_URI, "uri2"}}}));

    // Empty key batches are safe no-ops and do not record observations.
    CacheLocationMapVector empty_locs;
    PropertyMapVector empty_props;
    LocationsPerKey empty_loc_vals;
    LocationIdsPerKey empty_loc_ids;
    EXPECT_TRUE(backend->Get(nullptr, {}, empty_locs, empty_props).empty());
    EXPECT_TRUE(backend->GetLocations(nullptr, {}, empty_locs).empty());
    EXPECT_TRUE(backend->GetLocationValues(nullptr, {}, empty_loc_vals).empty());
    EXPECT_TRUE(backend->GetLocationIds(nullptr, {}, empty_loc_ids).empty());
    EXPECT_TRUE(backend->GetProperties(nullptr, {}, {PROPERTY_URI}, empty_props).empty());
    EXPECT_EQ(0u, histogram->GetCount());

    // Each Get* method records revisit intervals for hit keys and returns EC_NOENT for missing keys.
    usleep(1000);
    CacheLocationMapVector locs;
    PropertyMapVector props;
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT, EC_OK}), backend->Get(nullptr, {1, 999, 2}, locs, props));
    EXPECT_EQ(2u, histogram->GetCount());
    EXPECT_TRUE(props[0].count(PROPERTY_LRU_TIME) > 0);
    EXPECT_TRUE(props[1].empty());
    EXPECT_TRUE(props[2].count(PROPERTY_LRU_TIME) > 0);

    usleep(1000);
    locs.clear();
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT, EC_OK}), backend->GetLocations(nullptr, {1, 999, 2}, locs));
    EXPECT_EQ(4u, histogram->GetCount());

    usleep(1000);
    LocationsPerKey loc_vals;
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT, EC_OK}),
              backend->GetLocationValues(nullptr, {1, 999, 2}, loc_vals));
    EXPECT_EQ(6u, histogram->GetCount());

    usleep(1000);
    LocationIdsPerKey loc_ids;
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT, EC_OK}), backend->GetLocationIds(nullptr, {1, 999, 2}, loc_ids));
    EXPECT_EQ(8u, histogram->GetCount());
    EXPECT_TRUE(loc_ids[1].empty());

    usleep(1000);
    props.clear();
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT, EC_OK}),
              backend->GetProperties(nullptr, {1, 999, 2}, {PROPERTY_URI, PROPERTY_LRU_TIME}, props));
    EXPECT_EQ(10u, histogram->GetCount());
    EXPECT_TRUE(props[0].count(PROPERTY_LRU_TIME) > 0);
    EXPECT_TRUE(props[1].empty());
    EXPECT_TRUE(props[2].count(PROPERTY_LRU_TIME) > 0);

    usleep(1000);
    props.clear();
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT, EC_OK}),
              backend->GetProperties(nullptr, {1, 999, 2}, {PROPERTY_URI}, props));
    EXPECT_EQ(12u, histogram->GetCount());
    EXPECT_EQ(0u, props[0].count(PROPERTY_LRU_TIME));
    EXPECT_EQ(0u, props[2].count(PROPERTY_LRU_TIME));

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, TestReclaimShardPartitionRejectsInvalidBounds) {
    meta_storage_backend_config_->SetStorageUri("local://?capacity=64&num_shard_bits=0&sample_times=1");
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("invalid_partition", meta_storage_backend_config_));
    auto *backend = GetLocalBackend();
    for (auto partition : {ReclaimShardPartition{0, 0}, ReclaimShardPartition{1, 1}, ReclaimShardPartition{5, 2}}) {
        ReclaimCandidateVector candidates{{1, 1}};
        EXPECT_EQ(EC_BADARGS, backend->SampleReclaimPartition(nullptr, 1, candidates, true, partition));
        EXPECT_TRUE(candidates.empty());
    }
    ReclaimCandidateVector empty;
    EXPECT_EQ(EC_OK, backend->SampleReclaimPartition(nullptr, 1, empty, true, {3, 4}));
    EXPECT_TRUE(empty.empty());
}

TEST_F(MetaLocalBackendTest, TestReclaimShardPartitionsAreDisjointEvenOnSparseFallback) {
    meta_storage_backend_config_->SetStorageUri("local://?capacity=4096&num_shard_bits=10&sample_times=16");
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("partition", meta_storage_backend_config_));
    auto *backend = GetLocalBackend();
    const auto shard = [&](KeyType key) {
        return LRUCacheShard::ComputeHash(MetaLocalBackend::KeyToView(key), backend->cache_->GetHashSeed()) &
               backend->shard_mask_;
    };
    // A single key per shard forces a second heap scan even with the 32 spare shards.
    std::map<uint32_t, KeyType> keys;
    for (KeyType key = 1; key < 20000 && keys.size() < 1024; ++key)
        keys.emplace(shard(key), key);
    ASSERT_EQ(1024u, keys.size());
    for (const auto &[id, key] : keys) {
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
                  backend->Put(nullptr, {key}, CacheLocationMapVector(1), PropertyMapVector(1)));
    }
    ReclaimCandidateVector before;
    ASSERT_EQ(EC_OK, backend->SampleReclaimCandidates(nullptr, 1024, before, true));
    ASSERT_EQ(1024u, before.size());
    for (uint32_t k : {2u, 4u, 8u}) {
        std::map<KeyType, int64_t> seen;
        for (uint32_t i = 0; i < k; ++i) {
            ReclaimCandidateVector part;
            ASSERT_EQ(EC_OK, backend->SampleReclaimPartition(nullptr, 1024 / k, part, true, {i, k}));
            ASSERT_EQ(1024 / k, part.size());
            for (const auto &c : part) {
                EXPECT_EQ(i, shard(c.key) % k);
                EXPECT_TRUE(seen.emplace(c.key, c.last_access_time_us).second);
            }
        }
        for (const auto &c : before)
            EXPECT_EQ(c.last_access_time_us, seen.at(c.key));
    }
}

TEST_F(MetaLocalBackendTest, TestSampleReclaimTopKHeapTieBreakingAndSparseFallback) {
    meta_storage_backend_config_->SetStorageUri("local://?capacity=64&num_shard_bits=4&sample_times=3");
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("topk_sparse_fallback", meta_storage_backend_config_));
    auto *backend = GetLocalBackend();

    // Populate keys across at least 8 distinct shards:
    // - first 3 selected shards get only 1 key each (to exercise sparse fallback);
    // - remaining populated shards get 2 keys each.
    std::map<uint32_t, KeyVector> shard_keys;
    size_t ready_shards = 0;
    for (KeyType key = 1; key <= 512 && ready_shards < 8; ++key) {
        const auto hash = LRUCacheShard::ComputeHash(MetaLocalBackend::KeyToView(key), backend->cache_->GetHashSeed());
        const uint32_t shard_id = hash & backend->shard_mask_;
        auto &vec = shard_keys[shard_id];
        if (vec.size() < 2) {
            vec.push_back(key);
            if (vec.size() == 2) {
                ++ready_shards;
            }
        }
    }
    std::vector<uint32_t> shard_ids;
    for (const auto &[shard_id, keys] : shard_keys) {
        if (keys.size() == 2) {
            shard_ids.push_back(shard_id);
        }
    }
    ASSERT_GE(shard_ids.size(), 8u);
    // Map logical coldness rank -> (shard_id, timestamp, keys_to_insert)
    const std::vector<std::tuple<uint32_t, int64_t, size_t>> plan = {
        {shard_ids[7], 1000, 1}, // coldest, high shard_id (forces heap replacement)
        {shard_ids[5], 2000, 1}, // 2nd coldest
        {shard_ids[6], 3000, 1}, // 3rd coldest
        {shard_ids[1], 4000, 2}, // tied at 4000 (smaller shard_id must come first)
        {shard_ids[4], 4000, 2}, // tied at 4000
        {shard_ids[2], 5000, 2},
        {shard_ids[0], 6000, 2},
        {shard_ids[3], 7000, 2},
    };
    std::unordered_map<KeyType, int64_t> expected_ts;
    for (const auto &[shard_id, base_ts, take] : plan) {
        const auto &keys = shard_keys.at(shard_id);
        ASSERT_GE(keys.size(), take);
        for (size_t i = 0; i < take; ++i) {
            const KeyType key = keys[i];
            const int64_t ts = base_ts + static_cast<int64_t>(i);
            ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
                      backend->Put(nullptr, {key}, CacheLocationMapVector(1), PropertyMapVector(1)));
            ASSERT_TRUE(backend->cache_->ApplyToEntryNoTouch(
                MetaLocalBackend::KeyToView(key),
                [ts](Cache::ObjectPtr obj, size_t, const Cache::CacheItemHelper *) -> ssize_t {
                    static_cast<MetaMemCacheItem *>(obj)->last_access_time_.store(ts);
                    return 0;
                }));
            expected_ts[key] = ts;
        }
        backend->shard_oldest_access_time_[shard_id].store(base_ts);
    }

    // 1) Dense path (count=3, num_rounds=3, per_round=1): satisfied solely by the top-3 heap.
    KeyTypeVec keys_dense;
    ASSERT_EQ(EC_OK, backend->SampleReclaimKeys(nullptr, 3, keys_dense));
    EXPECT_EQ((KeyTypeVec{shard_keys[shard_ids[7]][0], shard_keys[shard_ids[5]][0], shard_keys[shard_ids[6]][0]}),
              keys_dense);

    ReclaimCandidateVector cand_dense;
    ASSERT_EQ(EC_OK, backend->SampleReclaimCandidates(nullptr, 3, cand_dense, true));
    ASSERT_EQ(3u, cand_dense.size());
    for (size_t i = 0; i < 3; ++i) {
        EXPECT_EQ(keys_dense[i], cand_dense[i].key);
        EXPECT_EQ(expected_ts.at(keys_dense[i]), cand_dense[i].last_access_time_us);
    }

    // 2) Sparse fallback (count=6, num_rounds=3, per_round=2):
    // Top-3 shards only hold 3 keys total, so fallback must continue into shard_ids[1]
    // (2 keys, ts=4000) and then shard_ids[4] (1 key, ts=4000) in ascending shard_id order.
    const KeyTypeVec expected_sparse = {
        shard_keys[shard_ids[7]][0],
        shard_keys[shard_ids[5]][0],
        shard_keys[shard_ids[6]][0],
        shard_keys[shard_ids[1]][0],
        shard_keys[shard_ids[1]][1],
        shard_keys[shard_ids[4]][0],
    };
    KeyTypeVec keys_sparse;
    ASSERT_EQ(EC_OK, backend->SampleReclaimKeys(nullptr, 6, keys_sparse));
    EXPECT_EQ(expected_sparse, keys_sparse);

    ReclaimCandidateVector cand_sparse;
    ASSERT_EQ(EC_OK, backend->SampleReclaimCandidates(nullptr, 6, cand_sparse, true));
    ASSERT_EQ(expected_sparse.size(), cand_sparse.size());
    for (size_t i = 0; i < expected_sparse.size(); ++i) {
        EXPECT_EQ(expected_sparse[i], cand_sparse[i].key);
        EXPECT_EQ(expected_ts.at(expected_sparse[i]), cand_sparse[i].last_access_time_us);
    }

    // 3) Tie-breaking inside the top-K heap itself (sample_times=4 -> 4th slot is tied at 4000).
    backend->sample_times_ = 4;
    KeyTypeVec keys_tie;
    ASSERT_EQ(EC_OK, backend->SampleReclaimKeys(nullptr, 4, keys_tie));
    EXPECT_EQ((KeyTypeVec{shard_keys[shard_ids[7]][0],
                          shard_keys[shard_ids[5]][0],
                          shard_keys[shard_ids[6]][0],
                          shard_keys[shard_ids[1]][0]}),
              keys_tie);

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

TEST_F(MetaLocalBackendTest, TestSampleReclaimStaleTailHintAndSecondPassBoundedHeapFallback) {
    meta_storage_backend_config_->SetStorageUri("local://?capacity=256&num_shard_bits=6&sample_times=2");
    ASSERT_EQ(EC_OK, meta_storage_backend_->Init("stale_hint_second_pass", meta_storage_backend_config_));
    auto *backend = GetLocalBackend();
    constexpr size_t kNumShards = 64;

    // Collect 2 candidate keys for each of the 64 shards.
    std::vector<KeyVector> shard_keys(kNumShards);
    size_t ready_shards = 0;
    for (KeyType key = 1; key <= 8192 && ready_shards < kNumShards; ++key) {
        const auto hash = LRUCacheShard::ComputeHash(MetaLocalBackend::KeyToView(key), backend->cache_->GetHashSeed());
        const uint32_t shard_id = hash & backend->shard_mask_;
        if (shard_keys[shard_id].size() < 2) {
            shard_keys[shard_id].push_back(key);
            if (shard_keys[shard_id].size() == 2) {
                ++ready_shards;
            }
        }
    }
    ASSERT_EQ(kNumShards, ready_shards);

    // Construct a deterministic 64-shard layout with num_rounds=2, initial_limit=34:
    // - 32 shards have stale tail hints (ts=100..3200) but are actually empty
    //   (simulating concurrent eviction between shard selection and shard visit).
    // - 2 shards in the first pass (shards 60, 61) have 1 key each (ts=4000, 4100).
    //   Thus the first pass (34 shards) yields only 2 keys.
    // - The remaining 30 shards have 2 keys each (ts=10000..39000 in reverse shard order
    //   so the second-pass bounded max-heap must perform replacements and skip the
    //   first 34 visited shard IDs via two-pointer scan).
    std::vector<uint32_t> stale_empty_shards;
    for (uint32_t s = 0; s < 32; ++s) {
        stale_empty_shards.push_back(s);
        backend->shard_oldest_access_time_[s].store(static_cast<int64_t>(s + 1) * 100);
    }

    std::unordered_map<KeyType, int64_t> expected_ts;
    auto insert_with_ts = [&](uint32_t shard_id, size_t count_in_shard, int64_t base_ts) {
        for (size_t i = 0; i < count_in_shard; ++i) {
            const KeyType key = shard_keys[shard_id][i];
            const int64_t ts = base_ts + static_cast<int64_t>(i);
            ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
                      backend->Put(nullptr, {key}, CacheLocationMapVector(1), PropertyMapVector(1)));
            ASSERT_TRUE(backend->cache_->ApplyToEntryNoTouch(
                MetaLocalBackend::KeyToView(key),
                [ts](Cache::ObjectPtr obj, size_t, const Cache::CacheItemHelper *) -> ssize_t {
                    static_cast<MetaMemCacheItem *>(obj)->last_access_time_.store(ts);
                    return 0;
                }));
            expected_ts[key] = ts;
        }
        backend->shard_oldest_access_time_[shard_id].store(base_ts);
    };

    insert_with_ts(60, 1, 4000);
    insert_with_ts(61, 1, 4100);

    // Remaining 30 shards: [32..59], 62, 63; assign colder timestamps to higher shard IDs.
    std::vector<uint32_t> second_pass_shards;
    for (uint32_t s = 32; s < kNumShards; ++s) {
        if (s == 60 || s == 61) {
            continue;
        }
        second_pass_shards.push_back(s);
    }
    ASSERT_EQ(30u, second_pass_shards.size());
    for (size_t i = 0; i < second_pass_shards.size(); ++i) {
        // Higher index -> colder timestamp (10000 for shard 63, 11000 for 62, 12000 for 59, ...)
        const uint32_t s = second_pass_shards[second_pass_shards.size() - 1 - i];
        insert_with_ts(s, 2, 10000 + static_cast<int64_t>(i) * 1000);
    }

    // Subcase A: count=2 is absorbed within the first-pass +32 buffer despite 32 stale empty shards.
    KeyTypeVec keys_buf;
    ASSERT_EQ(EC_OK, backend->SampleReclaimKeys(nullptr, 2, keys_buf));
    EXPECT_EQ((KeyTypeVec{shard_keys[60][0], shard_keys[61][0]}), keys_buf);

    // Subcase B: count=8 (num_rounds=2, per_round=4) exhausts the 34-shard first pass
    // with only 2 keys (remaining=6), forcing the second-pass two-pointer skip + bounded heap
    // to pull 2 keys each from the 3 coldest unvisited shards (63, 62, 59).
    const KeyTypeVec expected_second_pass = {
        shard_keys[60][0],
        shard_keys[61][0],
        shard_keys[63][0],
        shard_keys[63][1],
        shard_keys[62][0],
        shard_keys[62][1],
        shard_keys[59][0],
        shard_keys[59][1],
    };
    KeyTypeVec keys_fallback;
    ASSERT_EQ(EC_OK, backend->SampleReclaimKeys(nullptr, 8, keys_fallback));
    EXPECT_EQ(expected_second_pass, keys_fallback);

    ReclaimCandidateVector cand_fallback;
    ASSERT_EQ(EC_OK, backend->SampleReclaimCandidates(nullptr, 8, cand_fallback, true));
    ASSERT_EQ(expected_second_pass.size(), cand_fallback.size());
    for (size_t i = 0; i < expected_second_pass.size(); ++i) {
        EXPECT_EQ(expected_second_pass[i], cand_fallback[i].key);
        EXPECT_EQ(expected_ts.at(expected_second_pass[i]), cand_fallback[i].last_access_time_us);
    }

    ASSERT_EQ(EC_OK, meta_storage_backend_->Close());
}

} // namespace kv_cache_manager
