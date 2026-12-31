#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <new>

#include "src/master/common/request_context.h"
#include "src/master/common/unittest.h"
#include "src/master/config/cache_config.h"
#include "src/master/config/instance_group.h"
#include "src/master/config/instance_info.h"
#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/config/registry_manager.h"
#include "src/master/manager/meta_searcher_manager.h"
#include "src/master/meta/common.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/meta_indexer_manager.h"
#include "src/master/metrics/metrics_registry.h"

using namespace kv_cache_manager;

namespace {

class SearcherInitializationGate {
public:
    void Enter() {
        std::unique_lock lock(mutex_);
        ++entered_;
        cv_.notify_all();
        cv_.wait(lock, [this] { return released_; });
    }

    bool WaitForEntered(size_t count) {
        std::unique_lock lock(mutex_);
        return cv_.wait_for(lock, std::chrono::seconds(5), [this, count] { return entered_ >= count; });
    }

    void Release() {
        std::lock_guard lock(mutex_);
        released_ = true;
        cv_.notify_all();
    }

private:
    std::mutex mutex_;
    std::condition_variable cv_;
    size_t entered_ = 0;
    bool released_ = false;
};

class ControlledSearchIndexerManager : public MetaIndexerManager {
public:
    std::atomic<size_t> init_count{0};
    std::function<ErrorCode(const std::string &)> initialize;

protected:
    ErrorCode InitMetaIndexer(const std::shared_ptr<MetaIndexer> &indexer,
                              const std::string &instance_id,
                              const std::shared_ptr<MetaIndexerConfig> &config) override {
        init_count.fetch_add(1);
        const auto ec = initialize ? initialize(instance_id) : EC_OK;
        return ec == EC_OK ? MetaIndexerManager::InitMetaIndexer(indexer, instance_id, config) : ec;
    }
};

class FailingSearcherManager : public MetaSearcherManager {
public:
    using MetaSearcherManager::MetaSearcherManager;
    size_t attempts = 0;

protected:
    std::shared_ptr<MetaSearcher> CreateMetaSearcher(const std::shared_ptr<MetaIndexer> &indexer,
                                                     const CheckLocDataExistFunc &check_loc_data_exist,
                                                     const SubmitDelReqFunc &submit_del_req) override {
        if (++attempts == 1) {
            throw std::bad_alloc();
        }
        return MetaSearcherManager::CreateMetaSearcher(indexer, check_loc_data_exist, submit_del_req);
    }
};

CheckLocDataExistFunc dummy_check_loc_data_exist = [](const CacheLocation &) -> bool { return true; };
SubmitDelReqFunc dummy_submit_del_req = [](const std::vector<std::int64_t> &,
                                           const std::vector<std::vector<std::string>> &,
                                           const std::vector<std::vector<std::string>> &,
                                           bool) -> void {};
} // namespace

class MetaSearcherManagerTest : public TESTBASE {
public:
    void SetUp() override {
        registry_manager_ = std::make_shared<RegistryManager>("local://fake", std::make_shared<MetricsRegistry>());
        std::vector<LocationSpecInfo> location_spec_infos = {LocationSpecInfo("tp0", 512),
                                                             LocationSpecInfo("tp1", 512)};
        auto instance_info = std::make_shared<InstanceInfo>(
            "test_quota_group", "test_group", "test_instance", 64, location_spec_infos, ModelDeployment());
        registry_manager_->instance_infos_["test_instance"] = instance_info;
        ASSERT_TRUE(registry_manager_->Init());
        const auto instance_group = MakeLocalGroup("local://?capacity=16");
        RequestContext context("create-group");
        ASSERT_EQ(EC_OK, registry_manager_->CreateInstanceGroup(&context, instance_group));
        meta_searcher_manager_ =
            std::make_unique<MetaSearcherManager>(registry_manager_, std::make_shared<MetaIndexerManager>());
    }

    static InstanceGroup MakeLocalGroup(const std::string &uri) {
        auto backend = std::make_shared<MetaStorageBackendConfig>();
        backend->SetStorageType(META_LOCAL_BACKEND_TYPE_STR);
        backend->SetStorageUri(uri);
        auto index = std::make_shared<MetaIndexerConfig>();
        index->SetMetaStorageBackendConfig(backend);
        auto cache = std::make_shared<CacheConfig>();
        cache->set_meta_indexer_config(index);
        InstanceGroup group;
        group.set_name("test_group");
        group.set_cache_config(cache);
        return group;
    }

    void TearDown() override {}

    std::shared_ptr<ControlledSearchIndexerManager> UseControlledIndexerManager() {
        auto indexers = std::make_shared<ControlledSearchIndexerManager>();
        meta_searcher_manager_ = std::make_unique<MetaSearcherManager>(registry_manager_, indexers);
        return indexers;
    }

    std::shared_ptr<MetaSearcher> CreateSearcher(const std::string &id) {
        RequestContext context("create_" + id);
        return meta_searcher_manager_->TryCreateMetaSearcher(
            &context, id, dummy_check_loc_data_exist, dummy_submit_del_req);
    }

private:
    std::shared_ptr<RegistryManager> registry_manager_;
    std::unique_ptr<MetaSearcherManager> meta_searcher_manager_;
};

TEST_F(MetaSearcherManagerTest, TestDoCleanup) {
    // 1. 创建 MetaSearcher
    std::shared_ptr<RequestContext> request_context(new RequestContext("test_trace_id"));
    auto searcher = meta_searcher_manager_->TryCreateMetaSearcher(
        request_context.get(), "test_instance", dummy_check_loc_data_exist, dummy_submit_del_req);
    ASSERT_NE(searcher, nullptr);

    // 验证可以获取到创建的 MetaSearcher
    auto retrieved_searcher = meta_searcher_manager_->GetMetaSearcher("test_instance");
    ASSERT_EQ(retrieved_searcher, searcher);

    // 2. 调用 DoCleanup
    meta_searcher_manager_->DoCleanup();

    // 3. 验证清理后获取不到 MetaSearcher
    auto after_cleanup_searcher = meta_searcher_manager_->GetMetaSearcher("test_instance");
    ASSERT_EQ(after_cleanup_searcher, nullptr);

    // 4. 再次调用 DoCleanup 应该正常工作
    meta_searcher_manager_->DoCleanup();

    // 5. 清理掉MetaIndexer
    meta_searcher_manager_->meta_indexer_manager_->DoCleanup();

    // 6. 重新创建 MetaSearcher
    auto new_searcher = meta_searcher_manager_->TryCreateMetaSearcher(
        request_context.get(), "test_instance", dummy_check_loc_data_exist, dummy_submit_del_req);
    ASSERT_NE(new_searcher, nullptr);

    // 7. 验证可以获取到新创建的 MetaSearcher
    retrieved_searcher = meta_searcher_manager_->GetMetaSearcher("test_instance");
    ASSERT_EQ(retrieved_searcher, new_searcher);
}

TEST_F(MetaSearcherManagerTest, FirstIndexerUsesGroupConfigAtCreation) {
    RequestContext context("update-before-index-creation");
    ASSERT_EQ(EC_OK,
              registry_manager_->RegisterInstance(
                  &context, "test_group", "fresh", 64, {LocationSpecInfo("tp0", 512)}, ModelDeployment(), {}, 0));
    const auto group = registry_manager_->GetInstanceGroupConfig("test_group");
    ASSERT_TRUE(group);
    const std::string uri = "local://?capacity=32&sample_times=128";
    auto updated = MakeLocalGroup(uri);
    updated.set_version(group->version() + 1);
    ASSERT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(&context, updated, group->version()));

    const auto indexers = UseControlledIndexerManager();
    ASSERT_TRUE(CreateSearcher("fresh"));
    const auto indexer = indexers->GetMetaIndexer("fresh");
    ASSERT_TRUE(indexer);
    EXPECT_EQ(uri, indexer->GetStorageBackendConfig().second);
    const auto backend =
        registry_manager_->GetCacheConfig("test_group")->meta_indexer_config()->GetMetaStorageBackendConfig();
    EXPECT_FALSE(backend->GetCacheBudget());
    const auto instance = registry_manager_->GetInstanceInfo(&context, "fresh");
    ASSERT_TRUE(instance);
    EXPECT_TRUE(registry_manager_->GetInstanceCacheSizing(*instance));
}

TEST_F(MetaSearcherManagerTest, DifferentInstancesInitializeConcurrentlyAndReadersStayAvailable) {
    const auto backend =
        registry_manager_->GetCacheConfig("test_group")->meta_indexer_config()->GetMetaStorageBackendConfig();
    backend->SetStorageUri("local://?group_index_capacity_ratio=0.4");
    auto indexers = UseControlledIndexerManager();
    SearcherInitializationGate gate;
    indexers->initialize = [&](const std::string &) {
        gate.Enter();
        return EC_OK;
    };
    registry_manager_->instance_infos_["second"] = std::make_shared<InstanceInfo>(
        "test_quota_group", "test_group", "second", 64, std::vector<LocationSpecInfo>{}, ModelDeployment());
    auto first = std::async(std::launch::async, [&] { return CreateSearcher("test_instance"); });
    const bool first_entered = gate.WaitForEntered(1);
    auto second = std::async(std::launch::async, [&] { return CreateSearcher("second"); });
    const bool both_entered = gate.WaitForEntered(2);
    auto read =
        std::async(std::launch::async, [&] { return meta_searcher_manager_->GetMetaSearcher("test_instance"); });
    const auto read_status = read.wait_for(std::chrono::seconds(1));
    gate.Release();
    EXPECT_TRUE(first_entered);
    EXPECT_TRUE(both_entered);
    EXPECT_EQ(std::future_status::ready, read_status);
    EXPECT_EQ(nullptr, read.get());
    EXPECT_NE(nullptr, first.get());
    EXPECT_NE(nullptr, second.get());
    EXPECT_EQ(2, indexers->init_count.load());
}

TEST_F(MetaSearcherManagerTest, SameInstanceInitializesOnceAndReturnsSameSearcher) {
    auto indexers = UseControlledIndexerManager();
    SearcherInitializationGate gate;
    indexers->initialize = [&](const std::string &) {
        gate.Enter();
        return EC_OK;
    };
    auto first = std::async(std::launch::async, [&] { return CreateSearcher("test_instance"); });
    const bool entered = gate.WaitForEntered(1);
    auto second = std::async(std::launch::async, [&] { return CreateSearcher("test_instance"); });
    const auto second_status = second.wait_for(std::chrono::milliseconds(50));
    EXPECT_EQ(nullptr, meta_searcher_manager_->GetMetaSearcher("test_instance"));
    gate.Release();
    EXPECT_TRUE(entered);
    EXPECT_EQ(std::future_status::timeout, second_status);
    auto first_searcher = first.get();
    EXPECT_NE(nullptr, first_searcher);
    EXPECT_EQ(first_searcher, second.get());
    EXPECT_EQ(1, indexers->init_count.load());
}

TEST_F(MetaSearcherManagerTest, ExtractWaitsForInFlightInitialization) {
    auto indexers = UseControlledIndexerManager();
    SearcherInitializationGate gate;
    indexers->initialize = [&](const std::string &) {
        gate.Enter();
        return EC_OK;
    };
    auto create = std::async(std::launch::async, [&] { return CreateSearcher("test_instance"); });
    const bool entered = gate.WaitForEntered(1);
    std::promise<void> extract_started;
    auto extract = std::async(std::launch::async, [&] {
        extract_started.set_value();
        return meta_searcher_manager_->ExtractMetaSearcher("test_instance");
    });
    extract_started.get_future().wait();
    const auto extract_status = extract.wait_for(std::chrono::milliseconds(50));
    gate.Release();
    EXPECT_TRUE(entered);
    EXPECT_EQ(std::future_status::timeout, extract_status);
    auto created = create.get();
    EXPECT_NE(nullptr, created);
    EXPECT_EQ(created, extract.get());
    EXPECT_EQ(nullptr, meta_searcher_manager_->GetMetaSearcher("test_instance"));
}

TEST_F(MetaSearcherManagerTest, FailedInitializationDoesNotPublishAndCanRetry) {
    auto indexers = UseControlledIndexerManager();
    indexers->initialize = [](const std::string &) { return EC_ERROR; };
    EXPECT_EQ(nullptr, CreateSearcher("test_instance"));
    EXPECT_EQ(nullptr, meta_searcher_manager_->GetMetaSearcher("test_instance"));
    EXPECT_EQ(nullptr, indexers->GetMetaIndexer("test_instance"));
    indexers->initialize = [](const std::string &) { return EC_OK; };
    EXPECT_NE(nullptr, CreateSearcher("test_instance"));
    EXPECT_EQ(2, indexers->init_count.load());
}

TEST_F(MetaSearcherManagerTest, SearcherConstructionFailureReusesInitializedIndexerOnRetry) {
    auto indexers = std::make_shared<ControlledSearchIndexerManager>();
    meta_searcher_manager_ = std::make_unique<FailingSearcherManager>(registry_manager_, indexers);
    EXPECT_THROW(CreateSearcher("test_instance"), std::bad_alloc);
    auto indexer = indexers->GetMetaIndexer("test_instance");
    ASSERT_NE(nullptr, indexer);
    EXPECT_EQ(nullptr, meta_searcher_manager_->GetMetaSearcher("test_instance"));
    auto searcher = CreateSearcher("test_instance");
    ASSERT_NE(nullptr, searcher);
    EXPECT_EQ(indexer, searcher->meta_indexer_);
    EXPECT_EQ(searcher, CreateSearcher("test_instance"));
    EXPECT_EQ(1, indexers->init_count.load());
}

TEST_F(MetaSearcherManagerTest, ExistingIndexerFromAnotherRegistrationCannotBeReused) {
    auto indexers = std::make_shared<ControlledSearchIndexerManager>();
    meta_searcher_manager_ = std::make_unique<FailingSearcherManager>(registry_manager_, indexers);
    EXPECT_THROW(CreateSearcher("test_instance"), std::bad_alloc);
    auto indexer = indexers->GetMetaIndexer("test_instance");
    ASSERT_NE(nullptr, indexer);
    // Identical values do not make this new registration the same lifecycle.
    registry_manager_->instance_infos_["test_instance"] =
        std::make_shared<InstanceInfo>(*registry_manager_->instance_infos_["test_instance"]);
    EXPECT_EQ(nullptr, CreateSearcher("test_instance"));
    EXPECT_EQ(nullptr, meta_searcher_manager_->GetMetaSearcher("test_instance"));
    EXPECT_EQ(indexer, indexers->GetMetaIndexer("test_instance"));
    EXPECT_EQ(1, indexers->init_count.load());
}

TEST_F(MetaSearcherManagerTest, ExistingIndexerWithChangedConfigurationCannotBeReused) {
    auto indexers = std::make_shared<ControlledSearchIndexerManager>();
    meta_searcher_manager_ = std::make_unique<FailingSearcherManager>(registry_manager_, indexers);
    EXPECT_THROW(CreateSearcher("test_instance"), std::bad_alloc);
    auto config = registry_manager_->instance_group_configs_["test_group"]->cache_config()->meta_indexer_config();
    const auto batch_size = config->GetBatchKeySize();
    config->SetBatchKeySize(batch_size + 1);
    EXPECT_EQ(nullptr, CreateSearcher("test_instance"));
    EXPECT_EQ(nullptr, meta_searcher_manager_->GetMetaSearcher("test_instance"));
    config->SetBatchKeySize(batch_size);
    EXPECT_NE(nullptr, CreateSearcher("test_instance"));
    EXPECT_EQ(1, indexers->init_count.load());
}

TEST_F(MetaSearcherManagerTest, RemovedInstancesDoNotAccumulateMutexEntries) {
    auto indexers = UseControlledIndexerManager();
    for (int i = 0; i < 16; ++i) {
        const auto id = "removed_instance_" + std::to_string(i);
        registry_manager_->instance_infos_[id] = std::make_shared<InstanceInfo>(
            "test_quota_group", "test_group", id, 64, std::vector<LocationSpecInfo>{}, ModelDeployment());
        auto searcher = CreateSearcher(id);
        ASSERT_NE(nullptr, searcher);
        auto indexer = indexers->GetMetaIndexer(id);
        ASSERT_NE(nullptr, indexer);
        EXPECT_EQ(searcher, meta_searcher_manager_->ExtractMetaSearcher(id));
        EXPECT_EQ(indexer, indexers->ExtractMetaIndexer(id));
        registry_manager_->instance_infos_.erase(id);
    }
    EXPECT_LE(meta_searcher_manager_->instance_mutexes_.size(), 1);
}
