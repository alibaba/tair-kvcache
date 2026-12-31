#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "src/master/common/request_context.h"
#include "src/master/common/string_util.h"
#include "src/master/common/unittest.h"
#include "src/master/config/cache_config.h"
#include "src/master/config/instance_group.h"
#include "src/master/config/instance_info.h"
#include "src/master/config/migration_strategy.h"
#include "src/master/config/model_deployment.h"
#include "src/master/config/registry_manager.h"
#include "src/master/data_storage/data_storage_manager.h"
#include "src/master/data_storage/data_storage_uri.h"
#include "src/master/data_storage/storage_config.h"
#include "src/master/manager/cache_manager.h"
#include "src/master/manager/meta_searcher.h"
#include "src/master/manager/migration_manager.h"
#include "src/master/meta/cache_location.h"
#include "src/master/meta/common.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/meta_indexer_manager.h"
#include "src/master/metrics/metrics_registry.h"
#include "src/master/service/admin_service_impl.h"

using namespace kv_cache_manager;

namespace {
ErrorCode BatchAddLocationForTest(MetaSearcher *meta_searcher,
                                  RequestContext *request_context,
                                  const KeyVector &keys,
                                  const CacheLocationVector &locations,
                                  std::vector<std::string> &out_location_ids) {
    std::vector<MetaSearcher::AddLocationResult> results;
    const ErrorCode ec = meta_searcher->BatchAddLocation(request_context, keys, locations, results);
    out_location_ids.clear();
    out_location_ids.reserve(results.size());
    for (const auto &result : results) {
        out_location_ids.push_back(result.location_id);
    }
    return ec;
}
} // namespace

class AdminServiceImplTest : public TESTBASE {
public:
    void SetUp() override {
        metrics_registry_ = std::make_shared<MetricsRegistry>();
        registry_manager_ = std::make_shared<RegistryManager>("", metrics_registry_);

        auto instance_group = std::make_shared<InstanceGroup>();
        auto meta_indexer_config = std::make_shared<MetaIndexerConfig>();
        instance_group->cache_config_ = std::make_shared<CacheConfig>();
        instance_group->cache_config_->meta_indexer_config_ = meta_indexer_config;
        instance_group->cache_config_->cache_prefer_strategy_ = CachePreferStrategy::CPS_PREFER_3FS;
        auto backend_config = std::make_shared<MetaStorageBackendConfig>();
        backend_config->storage_type_ = META_LOCAL_BACKEND_TYPE_STR;
        meta_indexer_config->meta_storage_backend_config_ = backend_config;

        std::vector<LocationSpecInfo> spec_infos = {LocationSpecInfo("tp0", 512)};
        ModelDeployment md;
        md.set_model_name("m");
        md.set_tp_size(1);
        auto instance_info =
            std::make_shared<InstanceInfo>("test_quota_group", "default", kInstance, 64, spec_infos, md);
        ASSERT_TRUE(registry_manager_->Init());
        ASSERT_EQ(EC_OK, registry_manager_->DoRecover({}, "package/etc/default_startup_config.json"));
        registry_manager_->instance_group_configs_["test_group"] = instance_group;
        registry_manager_->instance_infos_[kInstance] = instance_info;

        cache_manager_ = std::make_shared<CacheManager>(metrics_registry_, registry_manager_);
        ASSERT_TRUE(cache_manager_->Init());
        ASSERT_EQ(EC_OK, cache_manager_->DoRecover());
        cache_manager_->migration_manager()->DebugEnableCopySubmissionsForTest();

        ASSERT_TRUE(RegisterDummyStorage("hot_01"));
        ASSERT_TRUE(RegisterDummyStorage("cold_01"));

        admin_ = std::make_shared<AdminServiceImpl>(cache_manager_,
                                                    /*reporter*/ nullptr,
                                                    metrics_registry_,
                                                    registry_manager_,
                                                    /*leader*/ nullptr,
                                                    /*include_access_log_payload=*/false);
        admin_->EnableLeaderOnlyRequests();

        // MARK/BOTH 要求 group 配置 migration strategy。默认启用，让 MARK/BOTH 用例走正常路径；
        // 需要验证"无 strategy 被拒"的用例可调用 SetDefaultMigrationStrategy(false)。
        SetDefaultMigrationStrategy(true);
        // 大多数既有用例关注迁移准入而非并发限制，给足额度；限流用例单独覆盖 limit=1。
        SetDefaultCopyConcurrency(16);
    }

    void UpdateIndexPolicy(const std::string &type, const std::string &uri) {
        const auto current = registry_manager_->GetInstanceGroupConfig("default");
        ASSERT_TRUE(current);
        InstanceGroup next;
        ASSERT_TRUE(next.FromJsonString(current->ToJsonString()));
        next.set_version(current->version() + 1);
        auto backend = next.cache_config()->meta_indexer_config()->GetMetaStorageBackendConfig();
        backend->SetStorageType(type);
        backend->SetStorageUri(uri);
        RequestContext context("resize");
        ASSERT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(&context, next, current->version()));
    }

    void TearDown() override {}

    // 设置/清除 default group 的 migration strategy（Admin 侧的准入依据）。
    void SetDefaultMigrationStrategy(bool enabled) {
        auto it = registry_manager_->instance_group_configs_.find("default");
        ASSERT_TRUE(it != registry_manager_->instance_group_configs_.end());
        ASSERT_TRUE(it->second != nullptr && it->second->cache_config_ != nullptr);
        if (!enabled) {
            it->second->cache_config_->set_migration_strategies({});
            return;
        }
        auto strategy = std::make_shared<MigrationStrategy>();
        strategy->set_source_storage_name("hot_01");
        strategy->set_target_storage_name("cold_01");
        strategy->set_trigger_threshold(0.01);
        MigrationMethods methods;
        methods.mutable_mark().set_enabled(true);
        methods.mutable_copy().set_enabled(true);
        strategy->set_methods(methods);
        strategy->set_retention(MigrationRetention::MIGRATION_RETENTION_DELETE_SOURCE);
        it->second->cache_config_->set_migration_strategies({strategy});
    }

    void SetDefaultCopyConcurrency(std::size_t max_concurrency) {
        auto it = registry_manager_->instance_group_configs_.find("default");
        ASSERT_TRUE(it != registry_manager_->instance_group_configs_.end());
        ASSERT_TRUE(it->second != nullptr && it->second->cache_config_ != nullptr);
        it->second->cache_config_->set_migration_copy_max_concurrency(static_cast<int64_t>(max_concurrency));
    }

    bool RegisterDummyStorage(const std::string &name) {
        auto spec = std::make_shared<DummyStorageSpec>();
        spec->set_root_path(GetPrivateTestRuntimeDataPath() + name + "/");
        spec->set_key_count_per_file(1);
        StorageConfig config;
        config.set_type(DataStorageType::DATA_STORAGE_TYPE_DUMMY);
        config.set_global_unique_name(name);
        config.set_storage_spec(spec);
        auto rc = std::make_shared<RequestContext>("reg_storage");
        return registry_manager_->data_storage_manager()->RegisterStorage(rc.get(), name, config) == EC_OK;
    }

    // 在 meta 中为 block_key 直接登记一个位于 hot_01 的 SERVING 源 location
    void SeedServingSource(int64_t block_key, std::optional<std::string> checksum = std::nullopt) {
        const std::shared_ptr<MetaIndexer> indexer = cache_manager_->meta_indexer_manager()->GetMetaIndexer(kInstance);
        ASSERT_NE(nullptr, indexer);
        MetaSearcher meta_searcher(indexer);
        auto rc = std::make_shared<RequestContext>("seed");
        std::string uri = "dummy://hot_01/blk_" + StringUtil::Uint64ToHex(block_key) + "?size=16";
        std::vector<LocationSpec> specs{LocationSpec("tp0", uri)};
        if (checksum.has_value()) {
            specs.front().set_checksum(*checksum);
        }
        auto loc = std::make_shared<CacheLocation>(DataStorageType::DATA_STORAGE_TYPE_DUMMY, 1, std::move(specs));
        std::vector<std::string> ids;
        ASSERT_EQ(EC_OK, BatchAddLocationForTest(&meta_searcher, rc.get(), {block_key}, {loc}, ids));
        ASSERT_EQ(1u, ids.size());
        std::vector<std::vector<MetaSearcher::LocationCASTask>> cas{
            {MetaSearcher::LocationCASTask{ids[0], CLS_WRITING, CLS_SERVING}}};
        std::vector<std::vector<ErrorCode>> cas_results;
        ASSERT_EQ(EC_OK, meta_searcher.BatchCASLocationStatus(rc.get(), {block_key}, cas, cas_results));
    }

    // 在 meta 中为 block_key 直接添加一个位于指定 storage 的 CacheLocation。
    // status=CLS_SERVING 时 CAS WRITING->SERVING；status=CLS_WRITING 则保持。
    void SeedLocationOnStorage(int64_t block_key, const std::string &storage_name, CacheLocationStatus status) {
        std::shared_ptr<MetaIndexer> indexer = cache_manager_->meta_indexer_manager()->GetMetaIndexer(kInstance);
        ASSERT_NE(nullptr, indexer);
        MetaSearcher meta_searcher(indexer);
        auto rc = std::make_shared<RequestContext>("seed_dst");
        std::string uri = "dummy://" + storage_name + "/blk_" + StringUtil::Uint64ToHex(block_key) + "?size=16";
        auto loc = std::make_shared<CacheLocation>(
            DataStorageType::DATA_STORAGE_TYPE_DUMMY, 1, std::vector<LocationSpec>{LocationSpec("tp0", uri)});
        std::vector<std::string> ids;
        ASSERT_EQ(EC_OK, BatchAddLocationForTest(&meta_searcher, rc.get(), {block_key}, {loc}, ids));
        ASSERT_EQ(1u, ids.size());
        if (status == CLS_SERVING) {
            std::vector<std::vector<MetaSearcher::LocationCASTask>> cas{
                {MetaSearcher::LocationCASTask{ids[0], CLS_WRITING, CLS_SERVING}}};
            std::vector<std::vector<ErrorCode>> cas_results;
            ASSERT_EQ(EC_OK, meta_searcher.BatchCASLocationStatus(rc.get(), {block_key}, cas, cas_results));
        }
    }

    proto::admin::MigrateCacheRequest MakeReq(proto::admin::MigrationMethod method,
                                              const std::vector<int64_t> &block_keys) {
        proto::admin::MigrateCacheRequest req;
        req.set_trace_id("t");
        req.set_instance_id(kInstance);
        req.set_source_storage_name("hot_01");
        req.set_target_storage_name("cold_01");
        req.set_method(method);
        for (auto k : block_keys) {
            req.add_block_keys(k);
        }
        return req;
    }

    std::shared_ptr<MetricsRegistry> metrics_registry_;
    std::shared_ptr<RegistryManager> registry_manager_;
    std::shared_ptr<CacheManager> cache_manager_;
    std::shared_ptr<AdminServiceImpl> admin_;
    const std::string kInstance = "test_instance";
};

TEST_F(AdminServiceImplTest, GroupCacheSizingReportsPolicyOnlyForLocalIndexes) {
    registry_manager_->SetMaxTotalIndexCapacityRatio(0.90);
    auto get_group = [&]() {
        proto::admin::GetInstanceGroupRequest request;
        request.set_name("default");
        proto::admin::GetInstanceGroupResponse response;
        RequestContext context("group-sizing");
        admin_->GetInstanceGroup(&context, &request, &response);
        EXPECT_EQ(proto::admin::OK, response.header().status().code());
        EXPECT_EQ("default", response.instance_group().name());
        return response;
    };
    RequestContext cleanup("remove-fixture");
    ASSERT_EQ(EC_OK, cache_manager_->RemoveInstance(&cleanup, "default", kInstance));
    const auto defaults = get_group();
    ASSERT_TRUE(defaults.has_cache_sizing());
    EXPECT_FALSE(defaults.cache_sizing().capacity_auto());
    EXPECT_TRUE(defaults.cache_sizing().num_shard_bits_auto());
    EXPECT_EQ(64u, defaults.cache_sizing().capacity_mib());
    EXPECT_FALSE(defaults.cache_sizing().has_num_shard_bits());
    EXPECT_FALSE(defaults.cache_sizing().has_group_index_capacity_ratio());
    EXPECT_DOUBLE_EQ(0.90, defaults.cache_sizing().max_total_index_capacity_ratio());

    UpdateIndexPolicy("local", "local://?capacity=24&num_shard_bits=0");
    const auto fixed = get_group();
    ASSERT_TRUE(fixed.has_cache_sizing());
    EXPECT_FALSE(fixed.cache_sizing().capacity_auto());
    EXPECT_FALSE(fixed.cache_sizing().num_shard_bits_auto());
    EXPECT_EQ(24u, fixed.cache_sizing().capacity_mib());
    EXPECT_TRUE(fixed.cache_sizing().has_num_shard_bits());
    EXPECT_EQ(0, fixed.cache_sizing().num_shard_bits());
    EXPECT_FALSE(fixed.cache_sizing().has_group_index_capacity_ratio());

    UpdateIndexPolicy("cached", "redis://host:6379?cache_type=local&capacity=auto&num_shard_bits=auto");
    const auto automatic = get_group();
    ASSERT_TRUE(automatic.has_cache_sizing());
    EXPECT_TRUE(automatic.cache_sizing().capacity_auto());
    EXPECT_TRUE(automatic.cache_sizing().num_shard_bits_auto());
    EXPECT_FALSE(automatic.cache_sizing().has_capacity_mib());
    EXPECT_FALSE(automatic.cache_sizing().has_num_shard_bits());
    EXPECT_DOUBLE_EQ(0.75, automatic.cache_sizing().group_index_capacity_ratio());
    EXPECT_DOUBLE_EQ(0.90, automatic.cache_sizing().max_total_index_capacity_ratio());

    UpdateIndexPolicy("redis", "redis://host:6379");
    EXPECT_FALSE(get_group().has_cache_sizing());
}

TEST_F(AdminServiceImplTest, InstanceCacheSizingCombinesCurrentGroupPolicyWithLiveLruLimits) {
    // The fixture has already recovered a full-size index. Remove it before imposing a smaller test limit.
    RequestContext cleanup("remove-fixture");
    ASSERT_EQ(EC_OK, cache_manager_->RemoveInstance(&cleanup, "default", kInstance));
    registry_manager_->memory_limit_probe_ = []() -> std::optional<uint64_t> { return 256 * kCacheMiB; };
    UpdateIndexPolicy("local", "local://?capacity=auto&group_index_capacity_ratio=0.5&num_shard_bits=auto");
    const std::string id = "sizing";
    auto get_info = [&]() {
        proto::admin::GetInstanceInfoRequest request;
        request.set_instance_id(id);
        proto::admin::GetInstanceInfoResponse response;
        RequestContext context("instance-sizing");
        admin_->GetInstanceInfo(&context, &request, &response);
        return response;
    };
    const auto missing = get_info();
    EXPECT_NE(proto::admin::OK, missing.header().status().code());
    EXPECT_FALSE(missing.has_cache_sizing());

    RequestContext context("register-sizing");
    ASSERT_EQ(EC_OK,
              registry_manager_->RegisterInstance(
                  &context, "default", id, 64, {LocationSpecInfo("tp0", 512)}, {}, {}, 0));
    const auto pending = get_info();
    ASSERT_EQ(proto::admin::OK, pending.header().status().code());
    EXPECT_EQ(id, pending.instance_info().instance_id());
    EXPECT_FALSE(pending.has_cache_sizing());

    ASSERT_EQ(EC_OK, cache_manager_->TryCreateMetaSearcher(&context, id));
    // Online resizing changes the live LRU limit but keeps its existing shard count.
    UpdateIndexPolicy("local", "local://?capacity=24&num_shard_bits=0");
    const auto live = get_info();
    ASSERT_EQ(proto::admin::OK, live.header().status().code());
    ASSERT_TRUE(live.has_cache_sizing());
    EXPECT_FALSE(live.cache_sizing().capacity_auto());
    EXPECT_FALSE(live.cache_sizing().num_shard_bits_auto());
    EXPECT_FALSE(live.cache_sizing().has_group_index_capacity_ratio());
    EXPECT_EQ(24u, live.cache_sizing().capacity_mib());
    EXPECT_EQ(6, live.cache_sizing().num_shard_bits());
    EXPECT_DOUBLE_EQ(0.80, live.cache_sizing().max_total_index_capacity_ratio());

    // Updating the policy grows the live LRU without changing its shard count.
    UpdateIndexPolicy("local", "local://?group_index_capacity_ratio=0.75&num_shard_bits=2");
    const auto expanded = get_info();
    ASSERT_EQ(proto::admin::OK, expanded.header().status().code());
    ASSERT_TRUE(expanded.has_cache_sizing());
    EXPECT_TRUE(expanded.cache_sizing().capacity_auto());
    EXPECT_DOUBLE_EQ(0.75, expanded.cache_sizing().group_index_capacity_ratio());
    EXPECT_FALSE(expanded.cache_sizing().num_shard_bits_auto());
    EXPECT_EQ(192u, expanded.cache_sizing().capacity_mib());
    EXPECT_EQ(6, expanded.cache_sizing().num_shard_bits());
}

TEST_F(AdminServiceImplTest, TestGetCacheMetaChecksumIsOptIn) {
    constexpr int64_t kBlockKey = 901;
    SeedServingSource(kBlockKey, "0");

    proto::admin::GetCacheMetaRequest request;
    request.set_trace_id("checksum-opt-in");
    request.set_instance_id(kInstance);
    request.add_block_keys(kBlockKey);
    request.mutable_block_mask()->set_offset(0);
    request.set_detail_level(1);

    auto call = [&](bool include_checksums) {
        request.set_include_checksums(include_checksums);
        proto::admin::GetCacheMetaResponse response;
        RequestContext request_context(include_checksums ? "checksum-visible" : "checksum-hidden");
        admin_->GetCacheMeta(&request_context, &request, &response);
        EXPECT_EQ(proto::admin::OK, response.header().status().code());
        return response;
    };

    const auto hidden = call(false);
    ASSERT_EQ(1, hidden.locations_size());
    ASSERT_EQ(1, hidden.locations(0).location_specs_size());
    EXPECT_EQ("", hidden.locations(0).location_specs(0).checksum());

    const auto included = call(true);
    ASSERT_EQ(1, included.locations_size());
    ASSERT_EQ(1, included.locations(0).location_specs_size());
    EXPECT_EQ("0", included.locations(0).location_specs(0).checksum());
}

TEST_F(AdminServiceImplTest, TestInvalidArgs) {
    auto rc = std::make_shared<RequestContext>("t");

    {
        auto req = MakeReq(proto::admin::MIGRATION_METHOD_COPY, {1});
        req.clear_instance_id();
        proto::admin::MigrateCacheResponse resp;
        admin_->MigrateCache(rc.get(), &req, &resp);
        ASSERT_EQ(proto::admin::INVALID_ARGUMENT, resp.header().status().code());
    }
    {
        auto req = MakeReq(proto::admin::MIGRATION_METHOD_COPY, {1});
        req.clear_source_storage_name();
        proto::admin::MigrateCacheResponse resp;
        admin_->MigrateCache(rc.get(), &req, &resp);
        ASSERT_EQ(proto::admin::INVALID_ARGUMENT, resp.header().status().code());
    }
    {
        auto req = MakeReq(proto::admin::MIGRATION_METHOD_COPY, {1});
        req.clear_target_storage_name();
        proto::admin::MigrateCacheResponse resp;
        admin_->MigrateCache(rc.get(), &req, &resp);
        ASSERT_EQ(proto::admin::INVALID_ARGUMENT, resp.header().status().code());
    }
    {
        auto req = MakeReq(proto::admin::MIGRATION_METHOD_UNSPECIFIED, {1});
        proto::admin::MigrateCacheResponse resp;
        admin_->MigrateCache(rc.get(), &req, &resp);
        ASSERT_EQ(proto::admin::INVALID_ARGUMENT, resp.header().status().code());
    }
    {
        auto req = MakeReq(static_cast<proto::admin::MigrationMethod>(999), {1});
        proto::admin::MigrateCacheResponse resp;
        admin_->MigrateCache(rc.get(), &req, &resp);
        ASSERT_EQ(proto::admin::INVALID_ARGUMENT, resp.header().status().code());
    }
}

TEST_F(AdminServiceImplTest, TestExplicitBlockKeysCopy) {
    SeedServingSource(101);
    SeedServingSource(102);
    // 103 不 seed（不在源 storage） -> 应被拒绝

    auto rc = std::make_shared<RequestContext>("t");
    auto req = MakeReq(proto::admin::MIGRATION_METHOD_COPY, {101, 102, 103});
    proto::admin::MigrateCacheResponse resp;
    admin_->MigrateCache(rc.get(), &req, &resp);

    ASSERT_EQ(proto::admin::OK, resp.header().status().code());
    ASSERT_EQ(2, resp.accepted());
    ASSERT_EQ(1, resp.rejected());
    ASSERT_TRUE(cache_manager_->migration_manager()->HasMigrationTask(kInstance, 101));
    ASSERT_TRUE(cache_manager_->migration_manager()->HasMigrationTask(kInstance, 102));
    ASSERT_FALSE(cache_manager_->migration_manager()->HasMigrationTask(kInstance, 103));
}

TEST_F(AdminServiceImplTest, TestExplicitBlockKeysCopyDeduplicatesBeforeConcurrencyAdmission) {
    SetDefaultCopyConcurrency(2);
    SeedServingSource(161);
    SeedServingSource(162);
    SeedServingSource(163);

    auto rc = std::make_shared<RequestContext>("copy_dedup");
    auto req = MakeReq(proto::admin::MIGRATION_METHOD_COPY, {161, 161, 162, 163, 162});
    proto::admin::MigrateCacheResponse resp;
    admin_->MigrateCache(rc.get(), &req, &resp);

    ASSERT_EQ(proto::admin::OK, resp.header().status().code());
    ASSERT_EQ(2, resp.accepted());
    ASSERT_EQ(1, resp.rejected());
    ASSERT_EQ(2u, cache_manager_->migration_manager()->ActiveTaskCountForGroup("default"));
    ASSERT_TRUE(cache_manager_->migration_manager()->HasMigrationTask(kInstance, 161));
    ASSERT_TRUE(cache_manager_->migration_manager()->HasMigrationTask(kInstance, 162));
    ASSERT_FALSE(cache_manager_->migration_manager()->HasMigrationTask(kInstance, 163));
}

TEST_F(AdminServiceImplTest, TestAdminCopyRespectsGroupConcurrencyLimit) {
    SetDefaultCopyConcurrency(1);
    auto config = registry_manager_->instance_group_configs_.at("default")->cache_config_;
    config->set_migration_async_copy_max_concurrency(17);
    config->set_migration_copy_execution_mode(MigrationCopyExecutionMode::SYNC);
    SeedServingSource(111);
    SeedServingSource(112);
    SeedServingSource(113);

    auto rc = std::make_shared<RequestContext>("admin_copy_limit");
    auto req = MakeReq(proto::admin::MIGRATION_METHOD_COPY, {111, 112, 113});
    proto::admin::MigrateCacheResponse resp;
    admin_->MigrateCache(rc.get(), &req, &resp);

    ASSERT_EQ(proto::admin::OK, resp.header().status().code());
    ASSERT_EQ(1, resp.accepted());
    ASSERT_EQ(2, resp.rejected());
    ASSERT_EQ(1u, cache_manager_->migration_manager()->ActiveTaskCountForGroup("default"));
    ASSERT_TRUE(cache_manager_->migration_manager()->HasMigrationTask(kInstance, 111));
    ASSERT_FALSE(cache_manager_->migration_manager()->HasMigrationTask(kInstance, 112));
    ASSERT_FALSE(cache_manager_->migration_manager()->HasMigrationTask(kInstance, 113));
}

TEST_F(AdminServiceImplTest, TestConcurrentAdminCopyCannotOversubscribeGroupLimit) {
    SetDefaultCopyConcurrency(1);
    SeedServingSource(121);
    SeedServingSource(122);

    auto req1 = MakeReq(proto::admin::MIGRATION_METHOD_COPY, {121});
    auto req2 = MakeReq(proto::admin::MIGRATION_METHOD_COPY, {122});
    proto::admin::MigrateCacheResponse resp1;
    proto::admin::MigrateCacheResponse resp2;
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    auto run = [&](proto::admin::MigrateCacheRequest *req, proto::admin::MigrateCacheResponse *resp) {
        RequestContext rc("concurrent_admin_copy");
        ready.fetch_add(1, std::memory_order_release);
        while (!go.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        admin_->MigrateCache(&rc, req, resp);
    };
    std::thread first(run, &req1, &resp1);
    std::thread second(run, &req2, &resp2);
    while (ready.load(std::memory_order_acquire) != 2) {
        std::this_thread::yield();
    }
    go.store(true, std::memory_order_release);
    first.join();
    second.join();

    ASSERT_EQ(proto::admin::OK, resp1.header().status().code());
    ASSERT_EQ(proto::admin::OK, resp2.header().status().code());
    ASSERT_EQ(1, resp1.accepted() + resp2.accepted());
    ASSERT_EQ(1, resp1.rejected() + resp2.rejected());
    ASSERT_EQ(1u, cache_manager_->migration_manager()->ActiveTaskCountForGroup("default"));
}

TEST_F(AdminServiceImplTest, TestAdminAndReclaimerCopyShareGroupConcurrencyLimit) {
    SetDefaultCopyConcurrency(1);
    SeedServingSource(141);
    SeedServingSource(142);

    auto admin_req = MakeReq(proto::admin::MIGRATION_METHOD_COPY, {141});
    proto::admin::MigrateCacheResponse admin_resp;

    // CacheReclaimer 最终也通过带 CopyConcurrencyLimit 的 BatchSubmit 提交任务。这里让该入口与
    // Admin MigrateCache 同时竞争同一个 group slot，验证共享硬限制不会被跨入口穿透。
    MigrationManager::MigrationRequest reclaimer_req;
    reclaimer_req.instance_group_name = "default";
    reclaimer_req.instance_id = kInstance;
    reclaimer_req.block_key = 142;
    reclaimer_req.src_storage_name = "hot_01";
    reclaimer_req.dst_storage_name = "cold_01";
    // Use the actual sampled location, including its identity snapshot.
    // Invented IDs/specs are correctly rejected before competing for a slot.
    MetaSearcher searcher(cache_manager_->meta_indexer_manager()->GetMetaIndexer(kInstance));
    RequestContext sample_context("reclaimer_sample");
    std::vector<CacheLocationMap> sampled;
    ASSERT_EQ(EC_OK, searcher.BatchGetLocation(&sample_context, {142}, {}, sampled));
    ASSERT_EQ(1u, sampled.size());
    ASSERT_EQ(1u, sampled.front().size());
    const auto &source = *sampled.front().begin()->second;
    reclaimer_req.src_location_id = source.id();
    reclaimer_req.src_create_time = source.create_time();
    for (size_t i = 0; i < source.SpecCount(); ++i) {
        reclaimer_req.src_specs.push_back(source.CopyLocationSpec(i));
    }

    std::vector<ErrorCode> reclaimer_results;
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    auto wait_for_start = [&] {
        ready.fetch_add(1, std::memory_order_release);
        while (!go.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
    };

    std::thread admin_thread([&] {
        RequestContext rc("admin_reclaimer_limit_admin");
        wait_for_start();
        admin_->MigrateCache(&rc, &admin_req, &admin_resp);
    });
    std::thread reclaimer_thread([&] {
        wait_for_start();
        reclaimer_results = cache_manager_->migration_manager()->BatchSubmit(
            "admin_reclaimer_limit_reclaimer", {reclaimer_req}, MigrationManager::CopyConcurrencyLimit{"default", 1});
    });
    while (ready.load(std::memory_order_acquire) != 2) {
        std::this_thread::yield();
    }
    go.store(true, std::memory_order_release);
    admin_thread.join();
    reclaimer_thread.join();

    ASSERT_EQ(proto::admin::OK, admin_resp.header().status().code());
    ASSERT_EQ(1u, reclaimer_results.size());
    ASSERT_TRUE(reclaimer_results[0] == EC_OK || reclaimer_results[0] == EC_OUT_OF_LIMIT);
    const int reclaimer_accepted = reclaimer_results[0] == EC_OK ? 1 : 0;
    ASSERT_EQ(1, admin_resp.accepted() + reclaimer_accepted);
    ASSERT_EQ(1, admin_resp.rejected() + (1 - reclaimer_accepted));
    ASSERT_EQ(1u, cache_manager_->migration_manager()->ActiveTaskCountForGroup("default"));
    ASSERT_NE(cache_manager_->migration_manager()->HasMigrationTask(kInstance, 141),
              cache_manager_->migration_manager()->HasMigrationTask(kInstance, 142));
}

TEST_F(AdminServiceImplTest, TestAdminBothFallsBackToMarkWhenCopyLimitReached) {
    SetDefaultCopyConcurrency(1);
    SeedServingSource(131);
    SeedServingSource(132);

    auto rc = std::make_shared<RequestContext>("admin_both_limit");
    auto req = MakeReq(proto::admin::MIGRATION_METHOD_BOTH, {131, 132});
    proto::admin::MigrateCacheResponse resp;
    admin_->MigrateCache(rc.get(), &req, &resp);

    ASSERT_EQ(proto::admin::OK, resp.header().status().code());
    ASSERT_EQ(2, resp.accepted());
    ASSERT_EQ(0, resp.rejected());
    ASSERT_EQ(1u, cache_manager_->migration_manager()->ActiveTaskCountForGroup("default"));
    ASSERT_TRUE(cache_manager_->migration_manager()->HasMigrationTask(kInstance, 131));
    ASSERT_FALSE(cache_manager_->migration_manager()->IsMarkedForTieredWrite(kInstance, 131));
    ASSERT_FALSE(cache_manager_->migration_manager()->HasMigrationTask(kInstance, 132));
    ASSERT_TRUE(cache_manager_->migration_manager()->IsMarkedForTieredWrite(kInstance, 132));
}

TEST_F(AdminServiceImplTest, TestExplicitBlockKeysMark) {
    SeedServingSource(201);
    SeedServingSource(202);

    auto rc = std::make_shared<RequestContext>("t");
    auto req = MakeReq(proto::admin::MIGRATION_METHOD_MARK, {201, 202, 203});
    proto::admin::MigrateCacheResponse resp;
    admin_->MigrateCache(rc.get(), &req, &resp);

    ASSERT_EQ(proto::admin::OK, resp.header().status().code());
    ASSERT_EQ(2, resp.accepted());
    ASSERT_EQ(1, resp.rejected());
    ASSERT_TRUE(cache_manager_->migration_manager()->IsMarkedForTieredWrite(kInstance, 201));
    ASSERT_TRUE(cache_manager_->migration_manager()->IsMarkedForTieredWrite(kInstance, 202));
    ASSERT_FALSE(cache_manager_->migration_manager()->IsMarkedForTieredWrite(kInstance, 203));
    ASSERT_EQ("cold_01", cache_manager_->migration_manager()->GetTieredWriteTarget(kInstance, 201));
}

TEST_F(AdminServiceImplTest, TestExplicitBlockKeysMarkCountsUniqueBlocks) {
    SeedServingSource(211);
    SeedServingSource(212);

    auto rc = std::make_shared<RequestContext>("mark_dedup");
    auto req = MakeReq(proto::admin::MIGRATION_METHOD_MARK, {211, 212, 211, 213, 212});
    proto::admin::MigrateCacheResponse resp;
    admin_->MigrateCache(rc.get(), &req, &resp);

    ASSERT_EQ(proto::admin::OK, resp.header().status().code());
    ASSERT_EQ(2, resp.accepted());
    ASSERT_EQ(1, resp.rejected());
    ASSERT_TRUE(cache_manager_->migration_manager()->IsMarkedForTieredWrite(kInstance, 211));
    ASSERT_TRUE(cache_manager_->migration_manager()->IsMarkedForTieredWrite(kInstance, 212));
    ASSERT_FALSE(cache_manager_->migration_manager()->IsMarkedForTieredWrite(kInstance, 213));
    ASSERT_EQ(2u, cache_manager_->migration_manager()->GetStats().marks_added);
}

// 未配置 migration strategy 的 group，MARK 应被拒绝，避免打标成功但永不被写路径消费的假成功。
TEST_F(AdminServiceImplTest, TestMarkRejectedWhenNoMigrationStrategy) {
    SetDefaultMigrationStrategy(false); // 清除 strategy
    SeedServingSource(801);
    SeedServingSource(802);

    auto rc = std::make_shared<RequestContext>("t");
    auto req = MakeReq(proto::admin::MIGRATION_METHOD_MARK, {801, 802});
    proto::admin::MigrateCacheResponse resp;
    admin_->MigrateCache(rc.get(), &req, &resp);

    ASSERT_EQ(proto::admin::INVALID_ARGUMENT, resp.header().status().code());
    ASSERT_EQ(0, resp.accepted());
    ASSERT_FALSE(cache_manager_->migration_manager()->IsMarkedForTieredWrite(kInstance, 801));
    ASSERT_FALSE(cache_manager_->migration_manager()->IsMarkedForTieredWrite(kInstance, 802));
}

// BOTH 同样要求 strategy（含 mark 分支）。
TEST_F(AdminServiceImplTest, TestBothRejectedWhenNoMigrationStrategy) {
    SetDefaultMigrationStrategy(false);
    SeedServingSource(811);

    auto rc = std::make_shared<RequestContext>("t");
    auto req = MakeReq(proto::admin::MIGRATION_METHOD_BOTH, {811});
    proto::admin::MigrateCacheResponse resp;
    admin_->MigrateCache(rc.get(), &req, &resp);

    ASSERT_EQ(proto::admin::INVALID_ARGUMENT, resp.header().status().code());
    ASSERT_FALSE(cache_manager_->migration_manager()->HasMigrationTask(kInstance, 811));
    ASSERT_FALSE(cache_manager_->migration_manager()->IsMarkedForTieredWrite(kInstance, 811));
}

// COPY-only 不创建 mark，无需 strategy；即使 group 无 strategy 也应正常工作（证明拒绝只作用于 do_mark）。
TEST_F(AdminServiceImplTest, TestCopyAllowedWithoutMigrationStrategy) {
    SetDefaultMigrationStrategy(false);
    SeedServingSource(821);

    auto rc = std::make_shared<RequestContext>("t");
    auto req = MakeReq(proto::admin::MIGRATION_METHOD_COPY, {821});
    proto::admin::MigrateCacheResponse resp;
    admin_->MigrateCache(rc.get(), &req, &resp);

    ASSERT_EQ(proto::admin::OK, resp.header().status().code());
    ASSERT_EQ(1, resp.accepted());
    ASSERT_TRUE(cache_manager_->migration_manager()->HasMigrationTask(kInstance, 821));
}

TEST_F(AdminServiceImplTest, TestExplicitBlockKeysBothPrefersCopy) {
    SeedServingSource(251);
    SeedServingSource(252);

    auto rc = std::make_shared<RequestContext>("t");
    auto req = MakeReq(proto::admin::MIGRATION_METHOD_BOTH, {251, 252});
    proto::admin::MigrateCacheResponse resp;
    admin_->MigrateCache(rc.get(), &req, &resp);

    ASSERT_EQ(proto::admin::OK, resp.header().status().code());
    ASSERT_EQ(2, resp.accepted());
    ASSERT_EQ(0, resp.rejected());
    ASSERT_TRUE(cache_manager_->migration_manager()->HasMigrationTask(kInstance, 251));
    ASSERT_TRUE(cache_manager_->migration_manager()->HasMigrationTask(kInstance, 252));
    ASSERT_FALSE(cache_manager_->migration_manager()->IsMarkedForTieredWrite(kInstance, 251));
    ASSERT_FALSE(cache_manager_->migration_manager()->IsMarkedForTieredWrite(kInstance, 252));
}

TEST_F(AdminServiceImplTest, TestExplicitBlockKeysBothProcessesEachBlockOnce) {
    SetDefaultCopyConcurrency(1);
    SeedServingSource(261);
    SeedServingSource(262);
    SeedServingSource(263);

    auto rc = std::make_shared<RequestContext>("both_dedup");
    auto req = MakeReq(proto::admin::MIGRATION_METHOD_BOTH, {261, 261, 262, 263, 262});
    proto::admin::MigrateCacheResponse resp;
    admin_->MigrateCache(rc.get(), &req, &resp);

    ASSERT_EQ(proto::admin::OK, resp.header().status().code());
    ASSERT_EQ(3, resp.accepted());
    ASSERT_EQ(0, resp.rejected());
    ASSERT_EQ(1u, cache_manager_->migration_manager()->ActiveTaskCountForGroup("default"));
    ASSERT_TRUE(cache_manager_->migration_manager()->HasMigrationTask(kInstance, 261));
    ASSERT_FALSE(cache_manager_->migration_manager()->IsMarkedForTieredWrite(kInstance, 261));
    ASSERT_FALSE(cache_manager_->migration_manager()->HasMigrationTask(kInstance, 262));
    ASSERT_TRUE(cache_manager_->migration_manager()->IsMarkedForTieredWrite(kInstance, 262));
    ASSERT_FALSE(cache_manager_->migration_manager()->HasMigrationTask(kInstance, 263));
    ASSERT_TRUE(cache_manager_->migration_manager()->IsMarkedForTieredWrite(kInstance, 263));
    ASSERT_EQ(2u, cache_manager_->migration_manager()->GetStats().marks_added);
}

TEST_F(AdminServiceImplTest, TestRuleSampling) {
    SeedServingSource(301);
    SeedServingSource(302);

    auto rc = std::make_shared<RequestContext>("t");
    // block_keys 为空 -> 走 rule 采样
    auto req = MakeReq(proto::admin::MIGRATION_METHOD_MARK, {});
    req.mutable_rule()->set_sample_count(100);
    proto::admin::MigrateCacheResponse resp;
    admin_->MigrateCache(rc.get(), &req, &resp);

    ASSERT_EQ(proto::admin::OK, resp.header().status().code());
    // 采样到的 seeded block 都在 hot_01 上 -> 应被接受
    ASSERT_GE(resp.accepted(), 2);
    ASSERT_TRUE(cache_manager_->migration_manager()->IsMarkedForTieredWrite(kInstance, 301));
    ASSERT_TRUE(cache_manager_->migration_manager()->IsMarkedForTieredWrite(kInstance, 302));
}

TEST_F(AdminServiceImplTest, TestRuleSamplingFailureReturnsError) {
    std::shared_ptr<MetaIndexer> indexer = cache_manager_->meta_indexer_manager()->GetMetaIndexer(kInstance);
    ASSERT_NE(nullptr, indexer);
    ASSERT_EQ(EC_OK, indexer->backend_manager_->Close());

    auto rc = std::make_shared<RequestContext>("t");
    auto req = MakeReq(proto::admin::MIGRATION_METHOD_MARK, {});
    req.mutable_rule()->set_sample_count(100);
    proto::admin::MigrateCacheResponse resp;
    admin_->MigrateCache(rc.get(), &req, &resp);

    ASSERT_EQ(proto::admin::INTERNAL_ERROR, resp.header().status().code());
    ASSERT_EQ(0, resp.accepted());
    ASSERT_EQ(0, resp.rejected());
}

TEST_F(AdminServiceImplTest, TestInstanceNotFound) {
    auto rc = std::make_shared<RequestContext>("t");
    auto req = MakeReq(proto::admin::MIGRATION_METHOD_COPY, {1});
    req.set_instance_id("no_such_instance");
    proto::admin::MigrateCacheResponse resp;
    admin_->MigrateCache(rc.get(), &req, &resp);
    ASSERT_EQ(proto::admin::INSTANCE_NOT_EXIST, resp.header().status().code());
}

// target_storage_name 未注册时，MigrateCache 应直接拒绝（COPY 无处分配、MARK 会产生永不被满足的标记）。
// 未注册 target 属于目标无效，不能当作可回落到 mark 的 copy 失败。
// 注：valid target 上"copy 失败→回落 mark"的路径缺确定性注入 hook，记为覆盖缺口（见追踪文档）。
TEST_F(AdminServiceImplTest, TestMigrateCacheRejectsUnregisteredTargetStorage) {
    SeedServingSource(401);
    SeedServingSource(402);

    auto rc = std::make_shared<RequestContext>("t");
    auto req = MakeReq(proto::admin::MIGRATION_METHOD_BOTH, {401, 402});
    req.set_target_storage_name("nonexistent_cold"); // 未注册

    proto::admin::MigrateCacheResponse resp;
    admin_->MigrateCache(rc.get(), &req, &resp);

    ASSERT_EQ(proto::admin::INVALID_ARGUMENT, resp.header().status().code());
    ASSERT_EQ(0, resp.accepted());
    ASSERT_FALSE(cache_manager_->migration_manager()->HasMigrationTask(kInstance, 401));
    ASSERT_FALSE(cache_manager_->migration_manager()->HasMigrationTask(kInstance, 402));
    ASSERT_FALSE(cache_manager_->migration_manager()->IsMarkedForTieredWrite(kInstance, 401));
    ASSERT_FALSE(cache_manager_->migration_manager()->IsMarkedForTieredWrite(kInstance, 402));
}

// 目标 storage 上已存在 SERVING / WRITING 副本时，API 应拒绝该 block（与 CacheReclaimer 一致，
// 由 MigrationManager::CheckCopyAdmission 统一裁决）。
TEST_F(AdminServiceImplTest, TestExplicitBlockKeysRejectsDstAlreadyHasCopy) {
    // 701: 源 SERVING + 目标 SERVING -> kTargetServingExists -> reject
    SeedServingSource(701);
    SeedLocationOnStorage(701, "cold_01", CLS_SERVING);
    // 702: 源 SERVING + 目标 WRITING -> kTargetWritingExists -> reject（旧 admin 实现遗漏）
    SeedServingSource(702);
    SeedLocationOnStorage(702, "cold_01", CLS_WRITING);
    // 703: 仅源 SERVING -> kAccept -> 应被接受
    SeedServingSource(703);

    auto rc = std::make_shared<RequestContext>("t");
    auto req = MakeReq(proto::admin::MIGRATION_METHOD_COPY, {701, 702, 703});
    proto::admin::MigrateCacheResponse resp;
    admin_->MigrateCache(rc.get(), &req, &resp);

    ASSERT_EQ(proto::admin::OK, resp.header().status().code());
    ASSERT_EQ(1, resp.accepted());
    ASSERT_EQ(2, resp.rejected());
    ASSERT_FALSE(cache_manager_->migration_manager()->HasMigrationTask(kInstance, 701));
    ASSERT_FALSE(cache_manager_->migration_manager()->HasMigrationTask(kInstance, 702));
    ASSERT_TRUE(cache_manager_->migration_manager()->HasMigrationTask(kInstance, 703));
}
