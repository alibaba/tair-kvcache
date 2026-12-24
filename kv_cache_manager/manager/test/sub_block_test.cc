#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "kv_cache_manager/common/env_util.h"
#include "kv_cache_manager/common/request_context.h"
#include "kv_cache_manager/common/standard_uri.h"
#include "kv_cache_manager/common/unittest.h"
#include "kv_cache_manager/config/instance_group.h"
#include "kv_cache_manager/config/meta_storage_backend_config.h"
#include "kv_cache_manager/config/registry_manager.h"
#include "kv_cache_manager/data_storage/data_storage_manager.h"
#include "kv_cache_manager/data_storage/dummy_backend.h"
#include "kv_cache_manager/data_storage/storage_config.h"
#include "kv_cache_manager/manager/cache_manager.h"
#include "kv_cache_manager/manager/cache_reclaimer.h"
#include "kv_cache_manager/manager/hash_util.h"
#include "kv_cache_manager/manager/startup_config_loader.h"
#include "kv_cache_manager/manager/sub_block_util.h"
#include "kv_cache_manager/meta/common.h"
#include "kv_cache_manager/meta/meta_indexer.h"
#include "kv_cache_manager/meta/meta_indexer_manager.h"
#include "kv_cache_manager/meta/meta_local_backend.h"
#include "kv_cache_manager/meta/meta_storage_backend_manager.h"
#include "kv_cache_manager/metrics/metrics_registry.h"
#include "kv_cache_manager/metrics/revisit_interval_histogram.h"

namespace kv_cache_manager {
namespace {
TEST(SubBlockUtilTest, PrintableSignedKeysAndBoundedFifo) {
    EXPECT_TRUE(ParseSubBlocks("").empty());
    EXPECT_TRUE(SerializeSubBlocks({}).empty());
    const std::string raw = "1:-9223372036854775808,1048576:9223372036854775807,600:0";
    EXPECT_EQ(raw, SerializeSubBlocks(ParseSubBlocks(raw)));
    auto entries = ParseSubBlocks("bad,0:4,1048577:2,1:3x,1:9223372036854775808,10:-1,20:2");
    ASSERT_EQ("10:-1,20:2", SerializeSubBlocks(entries));
    EXPECT_EQ(0u, UpsertSubBlockFifo(entries, 30, -1, 2));
    EXPECT_EQ("20:2,30:-1", SerializeSubBlocks(entries));
    KeyVector evicted;
    EXPECT_EQ(1u, UpsertSubBlockFifo(entries, 40, 3, 2, &evicted));
    EXPECT_EQ(KeyVector{2}, evicted);
    EXPECT_EQ("30:-1,40:3", SerializeSubBlocks(entries));
    EXPECT_EQ(2u, UpsertSubBlockFifo(entries, 50, 4, 1, &evicted));
    EXPECT_EQ((KeyVector{2, -1, 3}), evicted);
    EXPECT_EQ("50:4", SerializeSubBlocks(entries));
}
TEST(SubBlockConfigTest, EnvironmentEnablesSubBlocks) {
    ScopedEnv enabled("KVCM_MAX_SUB_BLOCKS_PER_MAIN_BLOCK", "4");
    auto metrics = std::make_shared<MetricsRegistry>();
    auto registry = std::make_shared<RegistryManager>("", metrics);
    ASSERT_TRUE(registry->Init());
    CacheManager manager(metrics, registry);
    EXPECT_EQ(4u, manager.max_sub_blocks_per_main_block_.load());
    ASSERT_TRUE(manager.Init(2));
}
TEST(SubBlockConfigTest, InitRejectsMissingMetricsRegistry) {
    auto registry = std::make_shared<RegistryManager>("", std::make_shared<MetricsRegistry>());
    CacheManager manager(nullptr, registry);
    EXPECT_FALSE(manager.Init(2));
}
class PropertyTrackingBackend : public MetaLocalBackend {
public:
    using MetaLocalBackend::GetLocations;
    using MetaLocalBackend::Upsert;

    std::vector<ErrorCode> GetLocations(RequestContext *context,
                                        const KeyTypeVec &keys,
                                        CacheLocationMapVector &locations) noexcept override {
        ++location_reads;
        return MetaLocalBackend::GetLocations(context, keys, locations);
    }

    std::vector<ErrorCode> Upsert(RequestContext *context,
                                  const KeyTypeVec &keys,
                                  const CacheLocationMapVector &locations,
                                  const PropertyMapVector &properties) noexcept override {
        ++upserts;
        return MetaLocalBackend::Upsert(context, keys, locations, properties);
    }

    std::vector<ErrorCode> GetProperties(RequestContext *context,
                                         const KeyTypeVec &keys,
                                         const std::vector<std::string> &fields,
                                         PropertyMapVector &properties) noexcept override {
        ++reads;
        return MetaLocalBackend::GetProperties(context, keys, fields, properties);
    }

    std::vector<ErrorCode> GetPropertiesForMaintenance(RequestContext *context,
                                                       const KeyTypeVec &keys,
                                                       const std::vector<std::string> &fields,
                                                       PropertyMapVector &properties) noexcept override {
        ++maintenance_reads;
        auto result = MetaLocalBackend::GetPropertiesForMaintenance(context, keys, fields, properties);
        if (after_maintenance_read) {
            after_maintenance_read();
        }
        return result;
    }

    void ResetCounts() {
        location_reads = 0;
        upserts = 0;
        reads = 0;
        maintenance_reads = 0;
    }

    std::atomic<size_t> location_reads{0};
    std::atomic<size_t> upserts{0};
    std::atomic<size_t> reads{0};
    std::atomic<size_t> maintenance_reads{0};
    std::function<void()> after_maintenance_read;
};

class SubBlockDefaultTest : public TESTBASE {
protected:
    using QueryType = CacheManager::QueryType;
    using Query = CacheManager::SubBlockQuery;

    void SetUp() override {
        ScopedEnv no_override("KVCM_MAX_SUB_BLOCKS_PER_MAIN_BLOCK", nullptr);
        auto metrics = std::make_shared<MetricsRegistry>();
        auto registry = std::make_shared<RegistryManager>("", metrics);
        ASSERT_TRUE(registry->Init());
        registry->recover_complete_.store(true);
        manager_ = std::make_unique<CacheManager>(metrics, registry);
        ASSERT_TRUE(manager_->Init(2));
        StartupConfigLoader loader;
        ASSERT_TRUE(loader.Init(registry));
        ASSERT_TRUE(loader.Load(""));
        ASSERT_EQ(EC_OK, manager_->DoRecover());
        ASSERT_NO_FATAL_FAILURE(RegisterTestInstance(instance_));
        indexer_ = manager_->meta_indexer_manager()->GetMetaIndexer(instance_);
        ASSERT_NE(nullptr, indexer_);
    }

    void RegisterTestInstance(const std::string &instance) {
        ModelDeployment model;
        model.set_model_name("sub_block_model");
        model.set_tp_size(1);
        model.set_pp_size(1);
        ASSERT_EQ(EC_OK, manager_->RegisterInstance(&context_,
                                                   "default",
                                                   instance,
                                                   256,
                                                   {{"attn", 512}, {"state", 512}},
                                                   model,
                                                   {{"F", {"attn"}}, {"FL", {"attn", "state"}}},
                                                   QueryType::QT_UNSPECIFIED)
                                 .first);
    }

    PropertyTrackingBackend *TrackPropertyReads() {
        manager_->cache_reclaimer()->Stop();
        auto tracking = std::make_unique<PropertyTrackingBackend>();
        auto config = std::make_shared<MetaStorageBackendConfig>();
        config->SetStorageUri("local://?num_shard_bits=0");
        if (tracking->Init(instance_, config) != EC_OK || tracking->Open() != EC_OK) {
            return nullptr;
        }
        auto *backend = tracking.get();
        indexer_->backend_manager_->persistent_backend_->Close();
        indexer_->backend_manager_->persistent_backend_ = std::move(tracking);
        indexer_->backend_manager_->cache_backend_.reset();
        return backend;
    }

    void UseDummyStorage(int32_t delay_ms, int32_t keys_per_file = 1) {
        manager_->cache_reclaimer()->Stop();
        const auto registry = manager_->GetRegistryManager();
        const auto storage = registry->data_storage_manager();
        const std::string name = "sub_block_files";
        auto spec = std::make_shared<DummyStorageSpec>();
        spec->set_root_path(GetPrivateTestRuntimeDataPath() + name + "/");
        spec->set_key_count_per_file(keys_per_file);
        StorageConfig config;
        config.set_type(DataStorageType::DATA_STORAGE_TYPE_DUMMY);
        config.set_global_unique_name(name);
        config.set_storage_spec(spec);
        ASSERT_EQ(EC_OK, storage->RegisterStorage(&context_, name, config));
        const auto group = registry->instance_group_configs_.at("default");
        group->set_storage_candidates({name});
        group->cache_config()->reclaim_strategy()->set_delay_before_delete_ms(delay_ms);
    }

    CacheLocationMap Locations(KeyType key) {
        CacheLocationMapVector maps;
        EXPECT_EQ(EC_OK, indexer_->GetLocationMapsForMaintenance(&context_, {key}, maps).ec);
        return std::move(maps.at(0));
    }

    std::pair<ErrorCode, StartWriteCacheInfo> Start(const KeyVector &keys,
                                                    const std::vector<SubBlockBindingInfo> &bindings,
                                                    const std::vector<std::string> &groups = {}) {
        return manager_->StartWriteCache(&context_, instance_, keys, {}, groups, 60, 0, std::nullopt, {}, {}, bindings);
    }

    void Write(const KeyVector &keys,
               const std::vector<SubBlockBindingInfo> &bindings = {},
               const std::vector<std::string> &groups = {}) {
        auto [ec, write] = Start(keys, bindings, groups);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(EC_OK,
                  manager_->FinishWriteCache(
                      &context_, instance_, write.write_session_id(), write.locations().cache_locations_view().size()));
    }

    std::string Property(KeyType key) {
        PropertyMapVector properties;
        const auto result = indexer_->GetProperties(&context_, {key}, {PROPERTY_SUB_BLOCKS}, properties);
        EXPECT_EQ(EC_OK, result.ec);
        const auto entry = properties.at(0).find(PROPERTY_SUB_BLOCKS);
        return entry == properties.at(0).end() ? "" : entry->second;
    }

    bool WaitAbsent(const KeyVector &keys) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        do {
            std::vector<bool> exists;
            if (indexer_->Exist(&context_, keys, exists).ec == EC_OK && exists.size() == keys.size() &&
                std::none_of(exists.begin(), exists.end(), [](bool present) { return present; })) {
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        } while (std::chrono::steady_clock::now() < deadline);
        return false;
    }

    Query Read(const KeyVector &keys, const KeyVector &fallback = {}) {
        Query query{fallback, {}};
        EXPECT_EQ(EC_OK, manager_->GetCacheLocation(
            &context_, instance_, QueryType::QT_BATCH_GET, keys, {}, BlockMaskOffset{0}, 0, {}, &query).first);
        return query;
    }

    void ExpectCounter(const std::string &name, uint64_t expected) {
        const auto data = manager_->metrics_registry_->GetMetricsData(name);
        ASSERT_NE(nullptr, data) << name;
        const auto values = data->GetMetricsValues();
        ASSERT_EQ(1u, values.size()) << name;
        EXPECT_TRUE(values.front().first.empty()) << name;
        EXPECT_EQ(expected, Counter(values.front().second).Get()) << name;
    }

    uint64_t LocationBytes(const CacheLocationView &location) {
        uint64_t bytes = 0;
        for (size_t index = 0; index < location.SpecCount(); ++index) {
            uint64_t size = 0;
            StandardUri::ExtractValidParamAs<uint64_t>(location.SpecUriString(index), "size", size);
            bytes += size;
        }
        return bytes;
    }

    RequestContext context_{"sub_block_test"};
    const std::string instance_ = "sub_blocks";
    std::unique_ptr<CacheManager> manager_;
    std::shared_ptr<MetaIndexer> indexer_;
};

class SubBlockTest : public SubBlockDefaultTest {
protected:
    void SetUp() override {
        ASSERT_NO_FATAL_FAILURE(SubBlockDefaultTest::SetUp());
        manager_->SetMaxSubBlocksPerMainBlock(4);
    }
};

TEST_F(SubBlockDefaultTest, KZeroPreservesShapeAndSkipsSubBlockWork) {
    auto *tracking = TrackPropertyReads();
    ASSERT_NE(nullptr, tracking);
    ASSERT_EQ(0u, manager_->max_sub_blocks_per_main_block_.load());

    auto [ec, write] = Start({1, 11, 2, 12}, {{1, 10, 11}, {2, 20, 12}});
    ASSERT_EQ(EC_OK, ec);
    EXPECT_EQ(BlockMask(BlockMaskVector{false, true, false, true}), write.block_mask());
    ASSERT_EQ(2u, write.locations().cache_locations_view().size());
    ASSERT_EQ(EC_OK, manager_->FinishWriteCache(&context_, instance_, write.write_session_id(), BlockMaskOffset{2}));
    EXPECT_TRUE(WaitAbsent({11, 12}));
    EXPECT_EQ(2u, manager_->sub_block_bind_skip());
    EXPECT_EQ(0u, manager_->sub_block_bind_ok());
    ExpectCounter("cache_manager.sub_block_bind_skip_count", 2);
    ExpectCounter("cache_manager.sub_block_bind_ok_count", 0);
    EXPECT_TRUE(Read({1}).matches.empty());
    EXPECT_TRUE(Read({}, {1}).matches.empty());
    ExpectCounter("cache_manager.sub_block_query_miss_count", 0);

    const auto info = manager_->GetRegistryManager()->GetInstanceInfo(&context_, instance_);
    ASSERT_NE(nullptr, info);
    CacheLocationDelRequest request;
    CacheReclaimer::BytesByStorageType bytes{};
    CacheReclaimer::CountsByStorageType counts{};
    uint64_t predicted = 1;
    manager_->cache_reclaimer()->AppendCascadeSubBlocks(&context_, *info, {1}, true, request, bytes, counts, predicted);
    ASSERT_EQ(EC_OK, manager_->RemoveCache(&context_, instance_, {1}, {}, BlockMaskOffset{0}));
    EXPECT_TRUE(WaitAbsent({1}));

    Write({202, 212}, {{202, 20, 212}});
    auto [shape_ec, shape] = manager_->StartWriteCache(&context_,
                                                       instance_,
                                                       {211, 201, 212, 202, 203, 213},
                                                       {},
                                                       {"FL", "F", "F", "FL", "FL", "F"},
                                                       60,
                                                       0,
                                                       std::nullopt,
                                                       {"ignored", "first", "refresh", "refresh", "last", "ignored"},
                                                       "refresh",
                                                       {{201, 10, 211}, {202, 20, 212}, {203, 30, 213}});
    ASSERT_EQ(EC_OK, shape_ec);
    EXPECT_EQ(BlockMask(BlockMaskVector{true, false, true, true, false, true}), shape.block_mask());
    ASSERT_EQ(2u, shape.locations().cache_locations_view().size());
    EXPECT_EQ("first", shape.locations().cache_locations_view()[0].cache_key_meta());
    ASSERT_EQ(EC_OK, manager_->FinishWriteCache(&context_, instance_, shape.write_session_id(), BlockMaskOffset{2}));
    EXPECT_EQ("refresh", Locations(202).begin()->second->cache_key_meta());
    EXPECT_TRUE(WaitAbsent({211, 213}));

    Write({301});
    auto [offset_ec, offset] = Start({311, 301, 312, 302}, {{301, 10, 311}, {301, 20, 312}});
    ASSERT_EQ(EC_OK, offset_ec);
    EXPECT_EQ(BlockMask(BlockMaskOffset{3}), offset.block_mask());
    ASSERT_EQ(1u, offset.locations().cache_locations_view().size());
    ASSERT_EQ(EC_OK, manager_->FinishWriteCache(&context_, instance_, offset.write_session_id(), BlockMaskOffset{1}));
    auto [skip_ec, skipped] = Start({311, 312, 311}, {{301, 10, 311}, {301, 20, 312}});
    ASSERT_EQ(EC_OK, skip_ec);
    EXPECT_EQ(BlockMask(BlockMaskOffset{3}), skipped.block_mask());
    EXPECT_TRUE(skipped.locations().cache_locations_view().empty());
    ASSERT_EQ(EC_OK, manager_->FinishWriteCache(&context_, instance_, skipped.write_session_id(), BlockMaskOffset{0}));
    EXPECT_EQ(0u, tracking->reads.load());
    EXPECT_EQ(0u, tracking->maintenance_reads.load());
}
TEST_F(SubBlockTest, ReadsPreserveCacheKeyMetaForMainAndSubBlocks) {
    auto [ec, write] = manager_->StartWriteCache(&context_,
                                                 instance_,
                                                 {1, 11},
                                                 {},
                                                 {},
                                                 60,
                                                 0,
                                                 std::nullopt,
                                                 {"P", "D"},
                                                 {},
                                                 {{1, 40, 11}});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(2u, write.locations().cache_locations_view().size());
    EXPECT_EQ("P", write.locations().cache_locations_view()[0].cache_key_meta());
    EXPECT_EQ("D", write.locations().cache_locations_view()[1].cache_key_meta());
    ASSERT_EQ(EC_OK, manager_->FinishWriteCache(&context_, instance_, write.write_session_id(), BlockMaskOffset{2}));

    const Query query = Read({1});
    ASSERT_EQ(1u, query.matches.size());
    ASSERT_EQ(1u, query.matches.front().locations.size());
    EXPECT_EQ("D", query.matches.front().locations.front()->cache_key_meta());

    const std::vector<BackendSelector> selectors = {
        {DataStorageType::DATA_STORAGE_TYPE_NFS, LocationSelectStrategy::LSS_WEIGHTED_RANDOM}};
    Query backend_query;
    auto [backend_ec, backend] = manager_->GetCacheLocationsByBackend(
        &context_, instance_, QueryType::QT_BATCH_GET, {1}, {}, BlockMaskOffset{0}, 0, {}, selectors, &backend_query);
    ASSERT_EQ(EC_OK, backend_ec);
    ASSERT_EQ(1u, backend.size());
    ASSERT_EQ(1u, backend[0].cache_locations_view().size());
    EXPECT_EQ("P", backend[0].cache_locations_view()[0].cache_key_meta());
    ASSERT_EQ(1u, backend_query.matches.size());
    ASSERT_EQ(1u, backend_query.matches.front().locations.size());
    EXPECT_EQ("D", backend_query.matches.front().locations.front()->cache_key_meta());
}
TEST_F(SubBlockTest, WriteCommitMetricsTrackFullAndSubOrigins) {
    const KeyVector keys{1001, 1002, 1003, 1004, 1101, 1102, 1103, 1104};
    const std::vector<std::string> metas{"P", "D", "", "other", "P", "D", "", "other"};
    const std::vector<SubBlockBindingInfo> bindings{{1001, 10, 1101},
                                                    {1002, 20, 1102},
                                                    {1003, 30, 1103},
                                                    {1004, 40, 1104}};
    auto [ec, write] = manager_->StartWriteCache(&context_,
                                                 instance_,
                                                 keys,
                                                 {},
                                                 {},
                                                 60,
                                                 0,
                                                 std::nullopt,
                                                 metas,
                                                 {},
                                                 bindings);
    ASSERT_EQ(EC_OK, ec);
    const auto &locations = write.locations().cache_locations_view();
    ASSERT_EQ(keys.size(), locations.size());

    std::array<uint64_t, 6> expected_bytes{};
    for (size_t index = 0; index < locations.size(); ++index) {
        EXPECT_EQ(metas[index], locations[index].cache_key_meta());
        const bool is_sub_block = index >= 4;
        const auto meta = locations[index].cache_key_meta();
        const size_t origin = meta == "P" ? 0 : (meta == "D" ? 1 : 2);
        expected_bytes[(is_sub_block ? 3 : 0) + origin] += LocationBytes(locations[index]);
    }

    ASSERT_EQ(EC_OK, manager_->FinishWriteCache(&context_, instance_, write.write_session_id(), BlockMaskOffset{8}));
    ExpectCounter("cache_manager.write_commit_full_prefill_blocks", 1);
    ExpectCounter("cache_manager.write_commit_full_prefill_bytes", expected_bytes[0]);
    ExpectCounter("cache_manager.write_commit_full_decode_blocks", 1);
    ExpectCounter("cache_manager.write_commit_full_decode_bytes", expected_bytes[1]);
    ExpectCounter("cache_manager.write_commit_full_other_blocks", 2);
    ExpectCounter("cache_manager.write_commit_full_other_bytes", expected_bytes[2]);
    ExpectCounter("cache_manager.write_commit_sub_prefill_blocks", 1);
    ExpectCounter("cache_manager.write_commit_sub_prefill_bytes", expected_bytes[3]);
    ExpectCounter("cache_manager.write_commit_sub_decode_blocks", 1);
    ExpectCounter("cache_manager.write_commit_sub_decode_bytes", expected_bytes[4]);
    ExpectCounter("cache_manager.write_commit_sub_other_blocks", 2);
    ExpectCounter("cache_manager.write_commit_sub_other_bytes", expected_bytes[5]);
}
TEST_F(SubBlockTest, WriteCommitMetricsIgnoreFailedAndTimedOutWrites) {
    auto [failed_ec, failed] = manager_->StartWriteCache(
        &context_, instance_, {1201}, {}, {}, 60, 0, std::nullopt, {"P"}, {}, {});
    ASSERT_EQ(EC_OK, failed_ec);
    ASSERT_EQ(EC_OK, manager_->FinishWriteCache(&context_, instance_, failed.write_session_id(), BlockMaskOffset{0}));

    auto [timeout_ec, timeout] = manager_->StartWriteCache(
        &context_, instance_, {1202}, {}, {}, 60, 0, std::nullopt, {"D"}, {}, {});
    ASSERT_EQ(EC_OK, timeout_ec);
    static_cast<void>(timeout);
    manager_->write_location_manager_->session_id_map_.DropByExpirePoint(std::numeric_limits<int64_t>::max());

    ExpectCounter("cache_manager.write_commit_full_prefill_blocks", 0);
    ExpectCounter("cache_manager.write_commit_full_prefill_bytes", 0);
    ExpectCounter("cache_manager.write_commit_full_decode_blocks", 0);
    ExpectCounter("cache_manager.write_commit_full_decode_bytes", 0);
    EXPECT_TRUE(WaitAbsent({1201, 1202}));
}
TEST_F(SubBlockTest, DuplicateSubBlockBindsCountOnlyExistingStorage) {
    auto [seed_ec, seed] = manager_->StartWriteCache(&context_,
                                                     instance_,
                                                     {1301, 1302},
                                                     {},
                                                     {},
                                                     60,
                                                     0,
                                                     std::nullopt,
                                                     {"P", "P"},
                                                     {},
                                                     {{1301, 10, 1302}});
    ASSERT_EQ(EC_OK, seed_ec);
    ASSERT_EQ(EC_OK, manager_->FinishWriteCache(&context_, instance_, seed.write_session_id(), BlockMaskOffset{2}));

    auto [skipped_ec, skipped] = Start({1301, 1302}, {{1301, 10, 1302}});
    ASSERT_EQ(EC_OK, skipped_ec);
    ASSERT_TRUE(skipped.locations().cache_locations_view().empty());
    ASSERT_EQ(EC_OK, manager_->FinishWriteCache(&context_, instance_, skipped.write_session_id(), BlockMaskOffset{0}));

    auto [pending_ec, pending] = Start({1303, 1302}, {{1303, 20, 1302}}, {"F", "F"});
    ASSERT_EQ(EC_OK, pending_ec);
    ASSERT_EQ(EC_OK, manager_->FinishWriteCache(&context_, instance_, pending.write_session_id(), BlockMaskOffset{1}));

    EXPECT_EQ(3u, manager_->sub_block_bind_ok());
    EXPECT_EQ(2u, manager_->sub_block_bind_dup());
    ExpectCounter("cache_manager.sub_block_bind_ok_count", 3);
    ExpectCounter("cache_manager.sub_block_bind_dup_count", 2);
    ExpectCounter("cache_manager.write_commit_sub_prefill_blocks", 1);
    ExpectCounter("cache_manager.write_commit_sub_prefill_bytes",
                  LocationBytes(seed.locations().cache_locations_view()[1]));
    ExpectCounter("cache_manager.write_commit_sub_decode_blocks", 0);
    ExpectCounter("cache_manager.write_commit_sub_decode_bytes", 0);
}
TEST_F(SubBlockTest, RuntimeDisableHidesBindingsAndStopsNewWork) {
    Write({1, 11}, {{1, 10, 11}});
    ASSERT_EQ(1u, Read({1}).matches.size());
    auto [ec, pending] = Start({12}, {{1, 20, 12}});
    ASSERT_EQ(EC_OK, ec);
    manager_->SetMaxSubBlocksPerMainBlock(0);
    ASSERT_EQ(EC_OK, manager_->FinishWriteCache(&context_, instance_, pending.write_session_id(), BlockMaskOffset{1}));
    EXPECT_EQ("10:11", Property(1));
    EXPECT_TRUE(Read({1}).matches.empty());
    const std::vector<BackendSelector> selectors = {
        {DataStorageType::DATA_STORAGE_TYPE_NFS, LocationSelectStrategy::LSS_WEIGHTED_RANDOM}};
    Query query;
    ASSERT_EQ(EC_OK, manager_->GetCacheLocationsByBackend(
        &context_, instance_, QueryType::QT_BATCH_GET, {1}, {}, BlockMaskOffset{0}, 0, {}, selectors, &query).first);
    EXPECT_TRUE(query.matches.empty());
    manager_->ScheduleFifoEvictedSubBlockDeletes(&context_, instance_, indexer_, {11});
    EXPECT_EQ(0u, manager_->sub_block_fifo_reclaim());
    Write({2, 13}, {{2, 30, 13}});
    EXPECT_TRUE(WaitAbsent({13}));
    ASSERT_EQ(EC_OK, manager_->RemoveCache(&context_, instance_, {1}, {}, BlockMaskOffset{0}));
    EXPECT_TRUE(WaitAbsent({1}));
    EXPECT_EQ(1u, Locations(11).size());

}
TEST_F(SubBlockTest, LazyPropertiesCommitOnlySuccessfulWrites) {
    Write({1});
    EXPECT_TRUE(Property(1).empty());
    EXPECT_TRUE(Read({1}).matches.empty());
    auto [ec, write] = Start({1, 11, 12}, {{1, 600, 11}, {1, 100, 12}});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(2u, write.locations().cache_locations_view().size());
    ASSERT_EQ(EC_OK, manager_->FinishWriteCache(&context_, instance_, write.write_session_id(),
                                                BlockMaskVector{true, false}));
    EXPECT_EQ("600:11", Property(1));
    EXPECT_TRUE(WaitAbsent({12}));
    ASSERT_EQ(1u, Read({1}).matches.size());
    EXPECT_EQ(600, Read({1}).matches[0].binding.sub_block_len);
    ExpectCounter("cache_manager.sub_block_bind_ok_count", 1);
    ExpectCounter("cache_manager.sub_block_bind_skip_count", 1);
    ExpectCounter("cache_manager.sub_block_query_hit_count", 2);
    ExpectCounter("cache_manager.sub_block_query_miss_count", 1);

    Write({2});
    auto [pending_ec, pending] = Start({21}, {{2, 60, 21}});
    ASSERT_EQ(EC_OK, pending_ec);
    Write({21}, {{2, 73, 21}});
    manager_->write_location_manager_->session_id_map_.DropByExpirePoint(std::numeric_limits<int64_t>::max());
    EXPECT_EQ(EC_ERROR, manager_->FinishWriteCache(&context_, instance_, pending.write_session_id(), BlockMaskOffset{1}));
    EXPECT_TRUE(WaitAbsent({21}));
    EXPECT_TRUE(Property(2).empty());
}
TEST_F(SubBlockTest, RebindMovesOnlyChangedFifoEntries) {
    auto *tracking = TrackPropertyReads();
    ASSERT_NE(nullptr, tracking);
    Write({1, 2, 11, 12, 13}, {{1, 10, 11}, {1, 20, 12}, {2, 30, 13}});
    tracking->ResetCounts();
    manager_->BindSubBlocksToMainKeys(&context_, instance_, indexer_, {{1, 20, 12}, {2, 30, 13}});
    EXPECT_EQ(0u, tracking->upserts.load());
    EXPECT_EQ(0u, tracking->location_reads.load());
    EXPECT_EQ(0u, tracking->reads.load());
    EXPECT_EQ(0u, manager_->sub_block_fifo_evict());
    manager_->BindSubBlocksToMainKeys(&context_, instance_, indexer_, {{1, 10, 11}});
    EXPECT_EQ(1u, tracking->upserts.load());
    EXPECT_EQ(1u, tracking->location_reads.load());
    EXPECT_EQ("20:12,10:11", Property(1));
}
TEST_F(SubBlockTest, ConcurrentRebindDropsStaleDeleteWithoutHurtingSiblings) {
    ASSERT_NO_FATAL_FAILURE(UseDummyStorage(1000));
    auto *tracking = TrackPropertyReads();
    ASSERT_NE(nullptr, tracking);
    Write({1, 11, 12, 13, 14}, {{1, 10, 11}, {1, 20, 12}, {1, 30, 13}, {1, 40, 14}});
    tracking->after_maintenance_read = [this, tracking] {
        if (tracking->maintenance_reads.load() != 1) {
            return;
        }
        Write({15}, {{1, 50, 15}});
        EXPECT_EQ("20:12,30:13,40:14,50:15", Property(1));
        EXPECT_EQ(CLS_DELETING, Locations(11).begin()->second->status());
    };
    RequestContext rebind("rebind");
    manager_->BindSubBlocksToMainKeys(&rebind, instance_, indexer_, {{1, 10, 11}});
    tracking->after_maintenance_read = {};
    EXPECT_EQ(CLS_SERVING, Locations(12).begin()->second->status());
}
TEST_F(SubBlockTest, FifoOverflowWaitsForConfiguredDelay) {
    ASSERT_NO_FATAL_FAILURE(UseDummyStorage(250));
    manager_->SetMaxSubBlocksPerMainBlock(2);
    const auto start = std::chrono::steady_clock::now();
    Write({1, 11, 12, 13, 14}, {{1, 10, 11}, {1, 20, 12}, {1, 30, 13}, {1, 40, 14}});
    EXPECT_EQ("30:13,40:14", Property(1));
    EXPECT_EQ(2u, manager_->sub_block_fifo_evict());
    EXPECT_EQ(2u, manager_->sub_block_fifo_reclaim());
    ExpectCounter("cache_manager.sub_block_bind_ok_count", 4);
    ExpectCounter("cache_manager.sub_block_fifo_evict_count", 2);
    ExpectCounter("cache_manager.sub_block_fifo_reclaim_count", 2);
    EXPECT_EQ(CLS_DELETING, Locations(11).begin()->second->status());
    EXPECT_EQ(CLS_DELETING, Locations(12).begin()->second->status());
    ASSERT_TRUE(WaitAbsent({11, 12}));
    EXPECT_GE(std::chrono::steady_clock::now() - start, std::chrono::milliseconds(250));
}
TEST_F(SubBlockTest, FifoPromotesDuplicatesAndReclaimsSkippedBindings) {
    ASSERT_NO_FATAL_FAILURE(UseDummyStorage(250));
    Write({1, 11, 12, 13, 14}, {{1, 10, 11}, {1, 20, 12}, {1, 30, 13}, {1, 40, 14}});
    Write({11}, {{1, 15, 11}});
    EXPECT_EQ("20:12,30:13,40:14,15:11", Property(1));
    Write({15}, {{1, 50, 15}});
    EXPECT_EQ("30:13,40:14,15:11,50:15", Property(1));
    EXPECT_EQ(CLS_DELETING, Locations(12).begin()->second->status());
    ASSERT_TRUE(WaitAbsent({12}));

    manager_->SetMaxSubBlocksPerMainBlock(1);
    Write({2, 22, 23}, {{2, 20, 22}});
    Write({23}, {{2, 30, 23}});
    EXPECT_EQ("30:23", Property(2));
    EXPECT_TRUE(WaitAbsent({22}));
    EXPECT_EQ(2u, manager_->sub_block_fifo_reclaim());

    manager_->SetMaxSubBlocksPerMainBlock(1);
    Write({3, 32}, {{3, 20, 32}});
    const auto old_id = Locations(32).begin()->first;
    Write({33}, {{3, 30, 33}});
    Write({32}, {{3, 25, 32}});
    ASSERT_EQ(CLS_DELETING, Locations(32).at(old_id)->status());
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    ASSERT_EQ(1u, Locations(32).size());
    EXPECT_EQ(CLS_SERVING, Locations(32).begin()->second->status());
    EXPECT_NE(old_id, Locations(32).begin()->first);
}
TEST_F(SubBlockTest, FifoProtectsSharedChildrenAndActiveWriters) {
    ASSERT_NO_FATAL_FAILURE(UseDummyStorage(0));
    manager_->SetMaxSubBlocksPerMainBlock(2);
    Write({1, 2, 11, 12}, {{1, 10, 11}, {1, 20, 12}, {2, 10, 11}});
    Write({13, 14}, {{1, 30, 13}, {2, 40, 14}});
    EXPECT_EQ("20:12,30:13", Property(1));
    EXPECT_EQ("10:11,40:14", Property(2));
    EXPECT_EQ(1u, manager_->sub_block_fifo_evict());
    EXPECT_EQ(0u, manager_->sub_block_fifo_reclaim());
    ExpectCounter("cache_manager.sub_block_fifo_evict_count", 1);
    ExpectCounter("cache_manager.sub_block_fifo_reclaim_count", 0);

    manager_->SetMaxSubBlocksPerMainBlock(1);
    Write({5});
    auto [ec, writer] = Start({52}, {});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
              indexer_->backend_manager_->persistent_backend_->Upsert(
                  &context_, {5}, CacheLocationMapVector(1), {{{PROPERTY_SUB_BLOCKS, "20:52"}}}));
    Write({53}, {{5, 30, 53}});
    EXPECT_EQ(CLS_WRITING, Locations(52).begin()->second->status());
    ASSERT_EQ(EC_OK, manager_->FinishWriteCache(&context_, instance_, writer.write_session_id(), BlockMaskOffset{1}));
    EXPECT_EQ(CLS_SERVING, Locations(52).begin()->second->status());
}
TEST_F(SubBlockTest, CandidateQueriesOnlyPromoteMainBlock) {
    for (bool by_backend : {false, true}) {
        SCOPED_TRACE(by_backend);
        auto *backend = TrackPropertyReads();
        ASSERT_NE(nullptr, backend);
        ASSERT_NO_FATAL_FAILURE(Write({1, 2, 11, 12}, {{1, 10, 11}, {1, 20, 12}}));
        if (by_backend) {
            indexer_->SetQueryExecutor(std::make_shared<QueryExecutor>(2, 2, 1, 4));
        }
        const KeyVector keys{11, 12, 1, 2};
        ASSERT_EQ(keys.size(), backend->TouchKeysForMaintenance(keys));
        auto histogram = std::make_shared<RevisitIntervalHistogram>();
        ASSERT_TRUE(histogram->Init(std::make_shared<MetricsRegistry>(), {1.0}, instance_));
        backend->SetRevisitHistogram(histogram);
        std::vector<int64_t> before, after;
        const std::vector<ErrorCode> found(keys.size(), EC_OK);
        ASSERT_EQ(found, backend->GetLastAccessTimesForMaintenance(nullptr, keys, before));
        for (int attempt = 0; attempt < 3; ++attempt) {
            Query query;
            if (by_backend) {
                const std::vector<BackendSelector> selectors = {
                    {DataStorageType::DATA_STORAGE_TYPE_NFS, LocationSelectStrategy::LSS_WEIGHTED_RANDOM}};
                const auto result = manager_->GetCacheLocationsByBackend(&context_,
                                                                         instance_,
                                                                         QueryType::QT_BATCH_GET,
                                                                         {1},
                                                                         {},
                                                                         BlockMaskOffset{0},
                                                                         0,
                                                                         {},
                                                                         selectors,
                                                                         &query);
                ASSERT_EQ(EC_OK, result.first);
            } else {
                query = Read({1});
            }
            ASSERT_EQ(2u, query.matches.size());
            EXPECT_EQ(11, query.matches[0].binding.sub_block_key);
            EXPECT_EQ(12, query.matches[1].binding.sub_block_key);
        }
        ASSERT_EQ(found, backend->GetLastAccessTimesForMaintenance(nullptr, keys, after));
        EXPECT_EQ(before[0], after[0]);
        EXPECT_EQ(before[1], after[1]);
        EXPECT_GT(after[2], before[2]);
        EXPECT_EQ(before[3], after[3]);
        EXPECT_EQ(3u, histogram->GetCount());
        for (KeyType oldest : {11, 12, 2}) {
            ASSERT_GT(backend->GetMemUsage(), 0u);
            backend->cache_->SetCapacity(backend->GetMemUsage() - 1);
            EXPECT_EQ((std::vector<ErrorCode>{EC_NOENT, EC_OK}),
                      backend->GetLastAccessTimesForMaintenance(nullptr, {oldest, 1}, after));
        }
    }
}

TEST_F(SubBlockTest, PruningMissingCandidateLocationPreservesSurvivingReplica) {
    auto *backend = TrackPropertyReads();
    ASSERT_NE(nullptr, backend);
    ASSERT_NO_FATAL_FAILURE(Write({1, 11}, {{1, 10, 11}}));
    const auto original = Locations(11);
    ASSERT_EQ(1u, original.size());
    ASSERT_NO_FATAL_FAILURE(UseDummyStorage(0));
    const std::string missing_uri = "dummy://sub_block_files" + GetPrivateTestRuntimeDataPath() + "missing";
    auto missing = std::make_shared<CacheLocation>("missing",
                                                   CLS_SERVING,
                                                   DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                                   1,
                                                   std::vector<LocationSpec>{{"attn", missing_uri}});
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, backend->Upsert(&context_, {11}, {{{"missing", missing}}}, {{}}));
    auto histogram = std::make_shared<RevisitIntervalHistogram>();
    ASSERT_TRUE(histogram->Init(std::make_shared<MetricsRegistry>(), {1.0}, instance_));
    backend->SetRevisitHistogram(histogram);
    std::vector<int64_t> before, after;
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, backend->GetLastAccessTimesForMaintenance(nullptr, {11}, before));
    const Query query = Read({}, {1});
    ASSERT_EQ(1u, query.matches.size());
    ASSERT_EQ(1u, query.matches.front().locations.size());
    EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_NFS, query.matches.front().locations.front()->type());
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (Locations(11).count("missing") && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    EXPECT_EQ(original, Locations(11));
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, backend->GetLastAccessTimesForMaintenance(nullptr, {11}, after));
    EXPECT_EQ(before, after);
    EXPECT_EQ(0u, histogram->GetCount());
}

TEST_F(SubBlockTest, QueriesStopAtGapsAndPreserveBackendOffset) {
    Write({1, 2, 3, 11, 12, 13}, {{1, 40, 11}, {2, 600, 12}, {3, 30, 13}},
          {"FL", "F", "FL", "FL", "FL", "FL"});
    Query query{{3}, {}};
    auto [ec, main] = manager_->GetCacheLocation(
        &context_, instance_, QueryType::QT_BATCH_GET, {1, 2, 99, 3}, {}, BlockMaskOffset{0}, 0, {"attn"}, &query);
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(4u, main.cache_locations_view().size());
    ASSERT_EQ(2u, query.matches.size());
    EXPECT_EQ(1, query.matches[0].main_block_index);
    EXPECT_EQ(12, query.matches[0].binding.sub_block_key);
    EXPECT_EQ(0, query.matches[1].main_block_index);
    EXPECT_EQ(11, query.matches[1].binding.sub_block_key);
    EXPECT_TRUE(Read({99, 3}).matches.empty());
    ExpectCounter("cache_manager.sub_block_query_hit_count", 1);
    ExpectCounter("cache_manager.sub_block_query_miss_count", 1);

    const std::vector<BackendSelector> selectors = {
        {DataStorageType::DATA_STORAGE_TYPE_NFS, LocationSelectStrategy::LSS_WEIGHTED_RANDOM}};
    query = {};
    auto [backend_ec, locations] = manager_->GetCacheLocationsByBackend(
        &context_, instance_, QueryType::QT_BATCH_GET, {1, 2}, {}, BlockMaskOffset{1}, 0,
        {"attn", "attn"}, selectors, &query);
    ASSERT_EQ(EC_OK, backend_ec);
    ASSERT_EQ(2u, locations.size());
    EXPECT_TRUE(locations[0].cache_locations_view().empty());
    ASSERT_EQ(1u, query.matches.size());
    EXPECT_EQ(1, query.matches.front().main_block_index);
    EXPECT_EQ(12, query.matches.front().binding.sub_block_key);
    query.fallback_main_keys = {1};
    ASSERT_EQ(EC_OK, manager_->GetCacheLocationsByBackend(
        &context_, instance_, QueryType::QT_BATCH_GET, {}, {}, BlockMaskOffset{0}, 0, {}, selectors, &query).first);
    ASSERT_EQ(1u, query.matches.size());
    EXPECT_EQ(-1, query.matches.front().main_block_index);
    EXPECT_EQ(11, query.matches.front().binding.sub_block_key);
}
TEST_F(SubBlockTest, RemoveAndQuotaReclaimCascadeToBoundChildren) {
    ASSERT_NO_FATAL_FAILURE(UseDummyStorage(0));
    Write({1, 11, 12}, {{1, 10, 11}, {1, 20, 12}});
    ASSERT_EQ(EC_OK, manager_->RemoveCache(&context_, instance_, {1, 11}, {}, BlockMaskOffset{0}));
    ASSERT_TRUE(WaitAbsent({1, 11, 12}));
    const KeyVector tokens(256, 3);
    const KeyType parent = hashInt64Vector(0, tokens);
    Write({parent, 21}, {{parent, 30, 21}});
    ASSERT_EQ(EC_OK, manager_->RemoveCache(&context_, instance_, {}, tokens, BlockMaskOffset{0}));
    ASSERT_TRUE(WaitAbsent({parent, 21}));
    Write({3, 31}, {{3, 40, 31}});
    ASSERT_EQ(EC_OK, manager_->TrimCache(&context_, instance_, proto::meta::TS_REMOVE_ALL_CACHE));
    ASSERT_TRUE(WaitAbsent({3, 31}));

    const auto reclaimer = manager_->cache_reclaimer();
    ASSERT_EQ(EC_OK, reclaimer->SetBatchingSize(&context_, 1));
    const auto group = manager_->GetRegistryManager()->instance_group_configs_.at("default");
    group->set_quota(InstanceGroupQuota(2048, {}));
    group->cache_config()->reclaim_strategy()->set_instance_reclaim_budget_policy(
        InstanceReclaimBudgetPolicy::FIXED_PER_INSTANCE);
    group->cache_config()->reclaim_strategy()->trigger_strategy_.set_used_percentage(0.5);
    Write({5, 51, 52}, {{5, 10, 51}, {5, 20, 52}});
    ASSERT_EQ(EC_OK, reclaimer->Start());
    ASSERT_TRUE(WaitAbsent({5, 51, 52}));
    reclaimer->Stop();

    Write({6, 61, 62}, {{6, 10, 61}, {6, 20, 62}, {99, 20, 62}});
    ASSERT_EQ(EC_OK, manager_->RemoveCache(&context_, instance_, {61}, {}, BlockMaskOffset{0}));
    ASSERT_TRUE(WaitAbsent({61, 99}));
    EXPECT_EQ("10:61,20:62", Property(6));
}
} // namespace
} // namespace kv_cache_manager
