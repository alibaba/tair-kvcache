#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "src/master/common/loop_thread.h"
#include "src/master/common/request_context.h"
#include "src/master/common/timestamp_util.h"
#include "src/master/common/unittest.h"
#ifdef KVCM_REAL_REDIS_TEST
#include "src/master/common/test/redis_test_environment.h"
#include "src/master/meta/meta_redis_backend.h"
#endif
#include "src/master/config/cache_config.h"
#include "src/master/config/cache_reclaim_strategy.h"
#include "src/master/config/instance_group.h"
#include "src/master/config/meta_cache_sizing.h"
#include "src/master/config/meta_indexer_config.h"
#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/config/registry_manager.h"
#include "src/master/config/trigger_strategy.h"
#include "src/master/data_storage/data_storage_backend.h"
#include "src/master/data_storage/data_storage_manager.h"
#include "src/master/data_storage/event_report_backend.h"
#include "src/master/manager/cache_manager.h"
#include "src/master/manager/cache_manager_metrics_recorder.h"
#include "src/master/manager/cache_reclaimer.h"
#include "src/master/manager/kv_meta_manager.h"
#include "src/master/meta/cache_location.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/meta_indexer_manager.h"
#include "src/master/meta/meta_local_backend.h"
#include "src/master/meta/meta_storage_backend_manager.h"
#include "src/master/metrics/metrics_registry.h"
#include "src/master/protocol/protobuf/meta_service.pb.h"

namespace kv_cache_manager {

namespace {

class FailingSyncBackend : public MetaLocalBackend {
public:
    bool Sync(const KeyTypeVec &) noexcept override {
        ++attempts;
        return false;
    }
    std::atomic<int> attempts{0};
};

class PolicyChangeOnSyncBackend : public MetaLocalBackend {
public:
    bool Sync(const KeyTypeVec &keys) noexcept override {
        const bool result = MetaLocalBackend::Sync(keys);
        auto callback = std::move(after_sync);
        if (callback) {
            callback();
        }
        return result;
    }

    std::function<void()> after_sync;
};

class RetryDeleteBackend : public MetaLocalBackend {
public:
    std::vector<ErrorCode> Delete(RequestContext *context, const KeyTypeVec &keys) noexcept override {
        if (delete_attempts.fetch_add(1) == 0) {
            return std::vector<ErrorCode>(keys.size(), EC_ERROR);
        }
        return MetaLocalBackend::Delete(context, keys);
    }

    std::atomic<int> delete_attempts{0};
};

class HookLocalBackend : public MetaLocalBackend {
public:
    std::vector<std::vector<ErrorCode>> GetLocations(RequestContext *context,
                                                     const KeyTypeVec &keys,
                                                     const LocationIdsPerKey &ids,
                                                     LocationsPerKey &out) noexcept override {
        auto result = MetaLocalBackend::GetLocations(context, keys, ids, out);
        auto hook = std::move(after_read);
        after_read = nullptr;
        if (hook) {
            hook();
        }
        return result;
    }
    std::vector<ErrorCode> Upsert(RequestContext *context,
                                  const KeyTypeVec &keys,
                                  const CacheLocationMapVector &locations,
                                  const PropertyMapVector &properties) noexcept override {
        ++upsert_calls;
        return MetaLocalBackend::Upsert(context, keys, locations, properties);
    }
    std::function<void()> after_read;
    std::atomic<int> upsert_calls{0};
};

class CountingMaintenanceBackend : public MetaLocalBackend {
public:
    std::vector<ErrorCode> GetLocationMapsForMaintenance(RequestContext *context,
                                                         const KeyTypeVec &keys,
                                                         CacheLocationMapVector &out) noexcept override {
        maintenance_calls.fetch_add(1);
        auto largest = max_batch.load();
        while (largest < keys.size() && !max_batch.compare_exchange_weak(largest, keys.size())) {}
        auto result = MetaLocalBackend::GetLocationMapsForMaintenance(context, keys, out);
        for (std::size_t i = 0; i < keys.size(); ++i) {
            if (std::find(unavailable.begin(), unavailable.end(), keys[i]) != unavailable.end()) {
                out[i].clear();
                result[i] = EC_NOENT;
            }
        }
        for (const auto &locations : out) {
            for (const auto &[id, location] : locations) {
                if (location && location->status() == CLS_DELETING) {
                    ++deleting_reads;
                }
            }
        }
        return result;
    }
    KeyVector unavailable;
    std::atomic<size_t> maintenance_calls{0}, max_batch{0}, deleting_reads{0};
};

class BlockingCommitBackend : public MetaLocalBackend {
public:
    std::vector<ErrorCode> Upsert(RequestContext *context,
                                  const KeyTypeVec &keys,
                                  const CacheLocationMapVector &locations,
                                  const PropertyMapVector &properties) noexcept override {
        if (keys.size() == 1 && keys[0] == blocked_key && !locations[0].empty() &&
            locations[0].begin()->second->status() == CLS_SERVING) {
            std::unique_lock<std::mutex> lock(mutex);
            entered = true;
            condition.notify_all();
            condition.wait(lock, [&]() { return released; });
        }
        return MetaLocalBackend::Upsert(context, keys, locations, properties);
    }
    KeyType blocked_key = 0;
    std::mutex mutex;
    std::condition_variable condition;
    bool entered = false, released = false;
};

class PublishedCommitBackend : public MetaLocalBackend {
public:
    std::vector<ErrorCode> Upsert(RequestContext *context,
                                  const KeyTypeVec &keys,
                                  const CacheLocationMapVector &locations,
                                  const PropertyMapVector &properties) noexcept override {
        const auto result = MetaLocalBackend::Upsert(context, keys, locations, properties);
        bool serving = false;
        for (const auto &map : locations) {
            for (const auto &[_, location] : map) {
                serving = serving || (location && location->status() == CLS_SERVING);
            }
        }
        if (serving && after_publication) {
            after_publication();
        }
        return result;
    }
    std::function<void()> after_publication;
};

class ScriptedScanBackend : public MetaLocalBackend {
public:
    ErrorCode ScanLocationsForMaintenance(RequestContext *context,
                                          const std::string &cursor,
                                          int64_t,
                                          MaintenanceScanBatch &out) noexcept override {
        ++scan_calls;
        const auto page = static_cast<std::size_t>(std::stoul(cursor));
        if (page >= pages.size()) {
            return EC_BADARGS;
        }
        if (page == failing_page) {
            return EC_NOENT;
        }
        out.keys = pages[page];
        if (before_locations) {
            before_locations(page);
        }
        out.location_results = MetaLocalBackend::GetLocationsForMaintenance(context, out.keys, out.locations);
        out.next_cursor = page + 1 == pages.size() ? SCAN_BASE_CURSOR : std::to_string(page + 1);
        return EC_OK;
    }
    std::vector<KeyTypeVec> pages;
    std::size_t failing_page = static_cast<std::size_t>(-1);
    std::function<void(std::size_t)> before_locations;
    int scan_calls = 0;
};

class PartialCommitBackend : public MetaLocalBackend {
public:
    explicit PartialCommitBackend(KeyType failing_key) : failing_key_(failing_key) {}

    std::vector<ErrorCode> Upsert(RequestContext *context,
                                  const KeyTypeVec &keys,
                                  const CacheLocationMapVector &locations,
                                  const PropertyMapVector &properties) noexcept override {
        if (keys.size() != locations.size() || keys.size() != properties.size()) {
            return std::vector<ErrorCode>(keys.size(), EC_BADARGS);
        }
        std::vector<ErrorCode> results;
        for (std::size_t i = 0; i < keys.size(); ++i) {
            bool serving = false;
            for (const auto &[_, location] : locations[i]) {
                serving = serving || (location && location->status() == CLS_SERVING);
            }
            if (serving && keys[i] == failing_key_) {
                if (before_failed_commit) {
                    before_failed_commit();
                }
                results.push_back(EC_IO_ERROR);
                continue;
            }
            const auto result = MetaLocalBackend::Upsert(context, {keys[i]}, {locations[i]}, {properties[i]});
            results.push_back(result.size() == 1 ? result[0] : EC_MISMATCH);
        }
        return results;
    }

    std::function<void()> before_failed_commit;

private:
    KeyType failing_key_;
};

// Models an applied metadata write whose acknowledgement is lost, or a
// rejected write that leaves WRITING. Cleanup can fail independently.
class AmbiguousCommitBackend : public MetaLocalBackend {
public:
    explicit AmbiguousCommitBackend(KeyType failed_key) : failed_key_(failed_key) {}

    std::vector<ErrorCode> Upsert(RequestContext *context,
                                  const KeyTypeVec &keys,
                                  const CacheLocationMapVector &locations,
                                  const PropertyMapVector &properties) noexcept override {
        std::vector<ErrorCode> results;
        bool failed = false;
        for (std::size_t i = 0; i < keys.size(); ++i) {
            bool serving = false;
            for (const auto &[_, location] : locations[i]) {
                serving = serving || (location && location->status() == CLS_SERVING);
            }
            const bool fail = fail_commit.load() && keys[i] == failed_key_ && serving;
            if (!fail || apply_failed_commit) {
                const auto result = MetaLocalBackend::Upsert(context, {keys[i]}, {locations[i]}, {properties[i]});
                if (!fail) {
                    results.push_back(result.size() == 1 ? result[0] : EC_MISMATCH);
                    continue;
                }
            }
            failed = true;
            results.push_back(EC_IO_ERROR);
        }
        return failed && malformed_reply ? std::vector<ErrorCode>{} : results;
    }

    std::vector<ErrorCode>
    DeleteLocations(RequestContext *context, const KeyTypeVec &keys, const LocationIdsPerKey &ids) noexcept override {
        if (block_cleanup.load() &&
            !(allow_foreground_delete.load() && std::this_thread::get_id() == foreground_thread_) &&
            !(allow_gc_delete.load() &&
              std::all_of(keys.begin(), keys.end(), [this](KeyType key) { return key == failed_key_; }))) {
            return std::vector<ErrorCode>(keys.size(), EC_IO_ERROR);
        }
        const auto result = MetaLocalBackend::DeleteLocations(context, keys, ids);
        if (lose_delete_reply_once.exchange(false)) {
            return std::vector<ErrorCode>(keys.size(), EC_IO_ERROR);
        }
        return result;
    }

    std::vector<ErrorCode> Delete(RequestContext *context, const KeyTypeVec &keys) noexcept override {
        if (block_cleanup.load()) {
            for (const auto key : keys) {
                if (!allow_gc_delete.load() || key != failed_key_) {
                    return std::vector<ErrorCode>(keys.size(), EC_IO_ERROR);
                }
            }
        }
        return MetaLocalBackend::Delete(context, keys);
    }

    std::atomic<bool> fail_commit{true};
    bool apply_failed_commit = true;
    bool malformed_reply = false;
    std::atomic<bool> block_cleanup{false};
    std::atomic<bool> allow_foreground_delete{false};
    std::atomic<bool> allow_gc_delete{false};
    std::atomic<bool> lose_delete_reply_once{false};

private:
    const KeyType failed_key_;
    const std::thread::id foreground_thread_{std::this_thread::get_id()};
};

class TestPaceBackend : public DataStorageBackend {
public:
    explicit TestPaceBackend(std::shared_ptr<MetricsRegistry> metrics_registry,
                             DataStorageType type = DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL)
        : DataStorageBackend(std::move(metrics_registry)), type_(type) {}

    DataStorageType GetType() override { return type_; }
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
        ++create_calls_;
        create_count_.fetch_add(keys.size(), std::memory_order_release);
        std::vector<std::pair<ErrorCode, DataStorageUri>> result;
        result.reserve(keys.size());
        for (std::size_t i = 0; i < keys.size(); ++i) {
            if (static_cast<int>(i) == failed_create_index) {
                result.emplace_back(failed_create_error, DataStorageUri{});
                continue;
            }
            DataStorageUri uri;
            uri.SetProtocol(kTairMempoolUriScheme);
            uri.SetPath("/" + std::to_string(next_offset_.fetch_add(1)));
            uri.SetParam("media_type", "0");
            uri.SetParam("node_id", "1");
            uri.SetParam("range_id", "0");
            uri.SetParam("size", std::to_string(size));
            result.emplace_back(EC_OK, std::move(uri));
        }
        if (after_create) {
            after_create();
        }
        if (cb) {
            cb();
        }
        return result;
    }
    std::vector<ErrorCode>
    Delete(const std::vector<DataStorageUri> &uris, const std::string &, std::function<void()> cb) override {
        ++delete_calls_;
        if (before_delete) {
            before_delete();
        }
        delete_count_.fetch_add(uris.size(), std::memory_order_release);
        if (cb) {
            cb();
        }
        return std::vector<ErrorCode>(uris.size(), delete_result);
    }
    std::vector<bool> Exist(const std::vector<DataStorageUri> &uris) override {
        return std::vector<bool>(uris.size(), true);
    }
    std::vector<bool> MightExist(const std::vector<std::string_view> &uris) override {
        return probe ? probe(uris) : std::vector<bool>(uris.size(), true);
    }
    std::function<std::vector<bool>(const std::vector<std::string_view> &)> probe;
    bool SupportsExpiredWriteReclaim(const DataStorageUri &) const override { return allow_expired_reclaim; }
    DataStorageDeleteResult Delete(const std::vector<DataStorageUri> &uris,
                                   const std::string &trace_id,
                                   const DataStorageDeleteOptions &options) override {
        if (!allow_expired_reclaim) {
            return DataStorageBackend::Delete(uris, trace_id, options);
        }
        DataStorageDeleteResult result;
        result.items.resize(uris.size());
        std::lock_guard<std::mutex> lock(reclaim_mutex);
        reclaimed.push_back(uris);
        if (reclaimed.size() == 1 && !uris.empty()) {
            if (throw_on_first_reclaim) {
                // The first allocation was freed, but the caller received no per-item results.
                throw std::runtime_error("injected expiry failure after first release");
            }
            result.items.back() = {DataStorageDeleteOutcome::kBusy, EC_ERROR, nullptr};
        } else if (throw_on_first_reclaim && !reclaimed.front().empty()) {
            const auto released_uri = reclaimed.front().front().ToUriString();
            for (std::size_t i = 0; i < uris.size(); ++i) {
                if (uris[i].ToUriString() == released_uri) {
                    result.items[i].error = EC_NOENT;
                }
            }
        }
        return result;
    }
    bool allow_expired_reclaim = false;
    bool throw_on_first_reclaim = false;
    std::mutex reclaim_mutex;
    std::vector<std::vector<DataStorageUri>> reclaimed;
    std::vector<ErrorCode> Lock(const std::vector<DataStorageUri> &uris) override {
        return std::vector<ErrorCode>(uris.size(), EC_OK);
    }
    std::vector<ErrorCode> UnLock(const std::vector<DataStorageUri> &uris) override {
        return std::vector<ErrorCode>(uris.size(), EC_OK);
    }

    std::size_t delete_count() const { return delete_count_.load(std::memory_order_acquire); }
    std::size_t create_count() const { return create_count_.load(std::memory_order_acquire); }
    std::size_t create_calls() const { return create_calls_.load(std::memory_order_acquire); }
    int failed_create_index{-1};
    ErrorCode failed_create_error{EC_IO_ERROR};
    std::size_t delete_calls() const { return delete_calls_.load(std::memory_order_acquire); }
    std::function<void()> before_delete;
    std::function<void()> after_create;
    ErrorCode delete_result{EC_OK};

private:
    DataStorageType type_;
    std::atomic<std::uint64_t> next_offset_{1};
    std::atomic<std::size_t> create_count_{0};
    std::atomic<std::size_t> create_calls_{0};
    std::atomic<std::size_t> delete_count_{0};
    std::atomic<std::size_t> delete_calls_{0};
};

} // namespace

class KvMetaManagerTest : public TESTBASE {
protected:
    virtual CacheReclaimerAsyncDeleteConfig DeleteConfig() const { return {}; }
    void SetUp() override {
        metrics_registry_ = std::make_shared<MetricsRegistry>();
        registry_manager_ = std::make_shared<RegistryManager>("", metrics_registry_);
        ASSERT_TRUE(registry_manager_->Init());
        ASSERT_EQ(EC_OK, registry_manager_->DoRecover({}, "package/etc/default_startup_config.json"));

        cache_manager_ = std::make_shared<CacheManager>(metrics_registry_, registry_manager_);
        ASSERT_TRUE(cache_manager_->Init(2, 100, 100, 100, 100, 16, DeleteConfig()));
        // These tests replace live backends with test doubles. Join the metrics
        // reader before any replacement can destroy a backend it is sampling.
        cache_manager_->metrics_recorder()->Stop();

        auto pace_spec = std::make_shared<TairMemPoolStorageSpec>();
        pace_spec->set_domain("test-pace");
        pace_backend_ = std::make_shared<TestPaceBackend>(metrics_registry_);
        ASSERT_EQ(
            EC_OK,
            pace_backend_->Open(StorageConfig(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, kStorageName, pace_spec),
                                context_.trace_id()));
        registry_manager_->data_storage_manager()->storage_map_[kStorageName] = pace_backend_;
        const auto [group_ec, group] = registry_manager_->GetInstanceGroup(&context_, "default");
        ASSERT_EQ(EC_OK, group_ec);
        ASSERT_TRUE(group);
        InstanceGroup updated;
        ASSERT_TRUE(updated.FromJsonString(group->ToJsonString()));
        // Concurrent registration tests keep the default index and ten additional groups live.
        const auto backend = updated.cache_config()->meta_indexer_config()->GetMetaStorageBackendConfig();
        backend->SetStorageUri("local://?capacity=8");
        updated.set_storage_candidates({kStorageName});
        updated.set_version(group->version() + 1);
        ASSERT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(&context_, updated, group->version()));

        manager_ = std::make_unique<KvMetaManager>(cache_manager_, registry_manager_);
        ASSERT_TRUE(manager_->Init());
        ASSERT_EQ(EC_OK, manager_->DoRecover());
        ASSERT_EQ(EC_OK, manager_->RegisterInstance(&context_, "default", kDefaultInstance, "emb-test").first);
    }

    void TearDown() override {
        manager_->Shutdown();
        manager_.reset();
        cache_manager_.reset();
        registry_manager_.reset();
        metrics_registry_.reset();
    }

    void CreateGroup(const std::string &group_name,
                     const std::string &instance_id,
                     std::int64_t capacity,
                     double threshold,
                     std::int32_t delete_delay_ms = 0) {
        const auto [ec, default_group] = registry_manager_->GetInstanceGroup(&context_, "default");
        ASSERT_EQ(EC_OK, ec);
        ASSERT_TRUE(default_group && default_group->cache_config() &&
                    default_group->cache_config()->reclaim_strategy());

        auto cache_config = std::make_shared<CacheConfig>();
        ASSERT_TRUE(cache_config->FromJsonString(default_group->cache_config()->ToJsonString()));
        auto strategy = std::make_shared<CacheReclaimStrategy>(*cache_config->reclaim_strategy());
        TriggerStrategy trigger = strategy->trigger_strategy();
        trigger.set_used_percentage(threshold);
        strategy->set_trigger_strategy(trigger);
        strategy->set_reclaim_policy(ReclaimPolicy::POLICY_LRU);
        strategy->set_delay_before_delete_ms(delete_delay_ms);
        cache_config->set_reclaim_strategy(strategy);

        InstanceGroup group(*default_group);
        group.set_name(group_name);
        group.set_global_quota_group_name(group_name + "-quota");
        group.set_storage_candidates({kStorageName});
        group.set_cache_config(cache_config);
        group.set_quota(
            InstanceGroupQuota(capacity, {QuotaConfig(capacity, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL)}));
        group.set_version(1);
        ASSERT_EQ(EC_OK, registry_manager_->CreateInstanceGroup(&context_, group));
        ASSERT_EQ(EC_OK, manager_->RegisterInstance(&context_, group_name, instance_id, "emb-test").first);
    }

    KvMetaManager::StartWriteResult Start(const std::string &instance_id,
                                          const std::vector<std::string> &keys,
                                          const std::vector<std::uint64_t> &sizes,
                                          std::int64_t timeout_seconds = 30) {
        auto [ec, result] = manager_->StartWrite(&context_, instance_id, keys, sizes, timeout_seconds);
        EXPECT_EQ(EC_OK, ec);
        return result;
    }

    void Commit(const std::string &instance_id, const std::string &key, std::uint64_t size) {
        auto start = Start(instance_id, {key}, {size});
        ASSERT_EQ(1u, start.locations.size());
        ASSERT_EQ(EC_OK, manager_->FinishWrite(&context_, instance_id, start.write_session_id, {true}));
    }

    std::shared_ptr<MetaIndexer> Indexer(const std::string &instance_id) {
        return cache_manager_->meta_indexer_manager()->GetMetaIndexer(KvMetaManager::InternalInstanceId(instance_id));
    }

    void CheckFixedBlockApis(const std::string &id, ErrorCode expected) {
        using QueryType = CacheManager::QueryType;
        const KeyVector keys{KvMetaManager::InternalKey("object")};
        const auto batch = QueryType::QT_BATCH_GET;
        const auto prefix = QueryType::QT_PREFIX_MATCH;
        const std::vector<BackendSelector> selectors = {
            {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, LocationSelectStrategy::LSS_WEIGHTED_RANDOM}};
        EXPECT_EQ(expected, cache_manager_->GetCacheLocation(&context_, id, batch, keys, {}, {}, 0, {}).first);
        EXPECT_EQ(
            expected,
            cache_manager_->GetCacheLocationsByBackend(&context_, id, batch, keys, {}, {}, 0, {}, selectors).first);
        EXPECT_EQ(expected, cache_manager_->GetCacheLocationLen(&context_, id, prefix, keys, {}, 0).first);
        EXPECT_EQ(expected, cache_manager_->GetCacheMeta(&context_, id, keys, {}, {}, 0).first);
        EXPECT_EQ(expected, cache_manager_->GetCacheMetaDetail(&context_, id, keys, {}, {}, 0).first);
        EXPECT_EQ(expected, cache_manager_->GetHostCacheState(&context_, id, prefix, keys).first);

        const auto migration = cache_manager_->MigrateCache(
            &context_, context_.trace_id(), id, kStorageName, "nfs_01", true, false, keys, 0);
        EXPECT_EQ(expected, migration.ec);

        proto::meta::ReportEventRequest request;
        request.set_instance_id(id);
        request.set_host_ip_port("127.0.0.1:9000");
        request.set_storage_type(proto::meta::ST_EVENT_REPORT_L2);
        proto::meta::ReportEventResponse empty_response;
        EXPECT_EQ(expected, cache_manager_->ReportEvent(&context_, &request, &empty_response));
        auto *event = request.add_events();
        event->set_event_type(proto::meta::EVENT_NODE_REGISTER);
        event->mutable_node_register()->add_mediums("mem");
        proto::meta::ReportEventResponse response;
        EXPECT_EQ(expected, cache_manager_->ReportEvent(&context_, &request, &response));
        const auto &status = response.header().status();
        if (expected == EC_BADARGS) {
            EXPECT_EQ("KVMeta instances require the KVMeta API", migration.message);
            EXPECT_EQ(proto::meta::INVALID_ARGUMENT, status.code());
            EXPECT_EQ("KVMeta instances require the KVMeta API", status.message());
        }
    }

    void CheckDelayedLocalHit(bool replace) {
        auto backend = std::make_unique<HookLocalBackend>();
        ASSERT_EQ(EC_OK, backend->Init("delayed-local", std::make_shared<MetaStorageBackendConfig>()));
        ASSERT_EQ(EC_OK, backend->Open());
        auto *local = backend.get();
        Indexer(kDefaultInstance)->backend_manager_->persistent_backend_ = std::move(backend);
        Commit(kDefaultInstance, "object", 17);
        std::promise<void> read_done, release;
        auto released = release.get_future();
        local->after_read = [&]() {
            read_done.set_value();
            released.wait();
        };
        auto reader = std::async(std::launch::async, [&]() {
            RequestContext context("delayed_local_hit");
            return manager_->Get(&context, kDefaultInstance, {"object"});
        });
        read_done.get_future().wait();
        const auto removed = manager_->Remove(&context_, kDefaultInstance, {"object"});
        if (replace) {
            Commit(kDefaultInstance, "object", 29);
        }
        release.set_value();
        const auto [ec, values] = reader.get();
        ASSERT_EQ(EC_OK, removed);
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(1u, values.size());
        EXPECT_FALSE(values[0].found);
        EXPECT_TRUE(values[0].location.specs.empty());
        EXPECT_EQ(0u, values[0].location.value_size);
        EXPECT_EQ(replace ? 29u : 0u, Indexer(kDefaultInstance)->GetStorageUsage());
    }

    bool WaitForReclaims(size_t count) {
        return WaitUntil(
            [&]() {
                std::lock_guard<std::mutex> lock(pace_backend_->reclaim_mutex);
                return pace_backend_->reclaimed.size() >= count;
            },
            std::chrono::seconds(5));
    }

    static bool WaitUntil(const std::function<bool()> &predicate, std::chrono::milliseconds timeout) {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while (std::chrono::steady_clock::now() < deadline) {
            if (predicate()) {
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        return predicate();
    }

    static constexpr const char *kDefaultInstance = "embedding-instance";
    static constexpr const char *kStorageName = "pace_test";
    RequestContext context_{"kv_meta_manager_test"};
    std::shared_ptr<MetricsRegistry> metrics_registry_;
    std::shared_ptr<RegistryManager> registry_manager_;
    std::shared_ptr<CacheManager> cache_manager_;
    std::shared_ptr<TestPaceBackend> pace_backend_;
    std::unique_ptr<KvMetaManager> manager_;
};

TEST_F(KvMetaManagerTest, MissingProviderIsAMissAndSameKeyCanBeRewritten) {
    const auto old = Start(kDefaultInstance, {"object"}, {31});
    ASSERT_EQ(EC_OK, manager_->FinishWrite(&context_, kDefaultInstance, old.write_session_id, {true}));
    const auto old_uri = old.locations[0].specs.front().second;
    pace_backend_->probe = [old_uri](const std::vector<std::string_view> &uris) {
        std::vector<bool> result;
        for (const auto &uri : uris) {
            result.push_back(uri != old_uri);
        }
        return result;
    };
    const auto [get_ec, miss] = manager_->Get(&context_, kDefaultInstance, {"object"});
    ASSERT_EQ(EC_OK, get_ec);
    ASSERT_EQ(1, miss.size());
    EXPECT_FALSE(miss[0].found);
    const auto fresh = Start(kDefaultInstance, {"object"}, {31});
    ASSERT_EQ((std::vector<bool>{false}), fresh.key_mask);
    ASSERT_EQ(EC_OK, manager_->FinishWrite(&context_, kDefaultInstance, fresh.write_session_id, {true}));
    EXPECT_NE(old_uri, fresh.locations[0].specs.front().second);
    const auto [ec, hit] = manager_->Get(&context_, kDefaultInstance, {"object"});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_TRUE(hit[0].found);
    EXPECT_EQ(fresh.locations[0].specs.front().second, hit[0].location.specs.front().second);
    EXPECT_EQ(31u, Indexer(kDefaultInstance)->GetStorageUsage());
    EXPECT_EQ(0, pace_backend_->delete_count());
}

TEST_F(KvMetaManagerTest, UnknownTopologyPreservesServingMetadata) {
    const auto initial = Start(kDefaultInstance, {"object"}, {31});
    ASSERT_EQ(EC_OK, manager_->FinishWrite(&context_, kDefaultInstance, initial.write_session_id, {true}));
    pace_backend_->probe = [](const std::vector<std::string_view> &) -> std::vector<bool> {
        throw std::runtime_error("topology unavailable");
    };
    const auto [ec, hit] = manager_->Get(&context_, kDefaultInstance, {"object"});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_TRUE(hit[0].found);
    const auto duplicate = Start(kDefaultInstance, {"object"}, {31});
    EXPECT_EQ((std::vector<bool>{true}), duplicate.key_mask);
    EXPECT_EQ(1, pace_backend_->create_count());
    EXPECT_EQ(0, pace_backend_->delete_count());
}

TEST_F(KvMetaManagerTest, VariableSizesBecomeVisibleOnlyAfterFinish) {
    const std::vector<std::string> keys{"emb-a", "emb-b"};
    auto start = Start(kDefaultInstance, keys, {17, 33});
    ASSERT_EQ((std::vector<bool>{false, false}), start.key_mask);
    ASSERT_EQ(2u, start.locations.size());
    EXPECT_EQ(17u, start.locations[0].value_size);
    EXPECT_EQ(33u, start.locations[1].value_size);

    auto [before_ec, before] = manager_->Get(&context_, kDefaultInstance, keys);
    ASSERT_EQ(EC_OK, before_ec);
    ASSERT_EQ(2u, before.size());
    EXPECT_FALSE(before[0].found);
    EXPECT_FALSE(before[1].found);
    EXPECT_EQ(0u, Indexer(kDefaultInstance)->GetStorageUsage());

    ASSERT_EQ(EC_OK, manager_->FinishWrite(&context_, kDefaultInstance, start.write_session_id, {true, true}));
    auto [after_ec, after] = manager_->Get(&context_, kDefaultInstance, keys);
    ASSERT_EQ(EC_OK, after_ec);
    ASSERT_EQ(2u, after.size());
    ASSERT_TRUE(after[0].found);
    ASSERT_TRUE(after[1].found);
    EXPECT_EQ(17u, after[0].location.value_size);
    EXPECT_EQ(33u, after[1].location.value_size);
    EXPECT_EQ(50u, Indexer(kDefaultInstance)->GetStorageUsage());
}

TEST_F(KvMetaManagerTest, FailedFinishAbortsTheWholeSession) {
    auto start = Start(kDefaultInstance, {"a", "b"}, {11, 19});
    ASSERT_EQ(EC_OK, manager_->FinishWrite(&context_, kDefaultInstance, start.write_session_id, {true, false}));

    auto [ec, values] = manager_->Get(&context_, kDefaultInstance, {"a", "b"});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(2u, values.size());
    EXPECT_FALSE(values[0].found);
    EXPECT_FALSE(values[1].found);
    EXPECT_EQ(0u, Indexer(kDefaultInstance)->GetStorageUsage());
    EXPECT_EQ(2u, pace_backend_->delete_count());
}

TEST_F(KvMetaManagerTest, UncertainFinishReservationsAreRefundedWithoutTouchingOtherObjects) {
    for (const bool applied : {false, true}) {
        for (const bool malformed : {false, true}) {
            SCOPED_TRACE(::testing::Message() << "applied=" << applied << " malformed=" << malformed);
            const std::string name = "uncertain-" + std::to_string(applied) + "-" + std::to_string(malformed);
            CreateGroup(name, name, 1000, 0.8);
            auto backend = std::make_unique<AmbiguousCommitBackend>(KvMetaManager::InternalKey("uncertain"));
            ASSERT_EQ(EC_OK, backend->Init(name, std::make_shared<MetaStorageBackendConfig>()));
            ASSERT_EQ(EC_OK, backend->Open());
            backend->apply_failed_commit = applied;
            backend->malformed_reply = malformed;
            Indexer(name)->backend_manager_->persistent_backend_ = std::move(backend);
            Commit(name, "keep", 100);
            const auto deletes_before = pace_backend_->delete_count();
            const auto start = Start(name, {"confirmed", "uncertain"}, {17, 31});

            EXPECT_NE(EC_OK, manager_->FinishWrite(&context_, name, start.write_session_id, {true, true}));

            EXPECT_EQ(100u, Indexer(name)->GetStorageUsage());
            EXPECT_EQ(deletes_before + 2, pace_backend_->delete_count());
            const auto [ec, values] = manager_->Get(&context_, name, {"keep", "confirmed", "uncertain"});
            ASSERT_EQ(EC_OK, ec);
            ASSERT_EQ(3u, values.size());
            EXPECT_TRUE(values[0].found);
            EXPECT_FALSE(values[1].found);
            EXPECT_FALSE(values[2].found);
        }
    }
}

TEST_F(KvMetaManagerTest, LostCleanupDeleteReplyRefundsOnlyItsReservation) {
    auto backend = std::make_unique<AmbiguousCommitBackend>(KvMetaManager::InternalKey("uncertain"));
    ASSERT_EQ(EC_OK, backend->Init("lost-delete-reply", std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, backend->Open());
    auto *fault = backend.get();
    Indexer(kDefaultInstance)->backend_manager_->persistent_backend_ = std::move(backend);
    Commit(kDefaultInstance, "keep", 100);
    const auto start = Start(kDefaultInstance, {"uncertain"}, {31});
    const auto deletes_before = pace_backend_->delete_count();
    fault->lose_delete_reply_once.store(true);
    EXPECT_NE(EC_OK, manager_->FinishWrite(&context_, kDefaultInstance, start.write_session_id, {true}));
    ASSERT_TRUE(WaitUntil(
        [&]() {
            return Indexer(kDefaultInstance)->GetStorageUsage() == 100 &&
                   pace_backend_->delete_count() > deletes_before;
        },
        std::chrono::seconds(4)));
    const auto [ec, values] = manager_->Get(&context_, kDefaultInstance, {"keep", "uncertain"});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(2u, values.size());
    EXPECT_TRUE(values[0].found);
    EXPECT_FALSE(values[1].found);
}

TEST_F(KvMetaManagerTest, PublicationUsesBatchedMetadataMutations) {
    auto backend = std::make_unique<HookLocalBackend>();
    ASSERT_EQ(EC_OK, backend->Init("batch-publication", std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, backend->Open());
    auto *local = backend.get();
    Indexer(kDefaultInstance)->backend_manager_->persistent_backend_ = std::move(backend);
    std::vector<std::string> keys;
    for (int i = 0; i < 32; ++i) {
        keys.push_back("batch-publish-" + std::to_string(i));
    }
    const auto create_calls = pace_backend_->create_calls();
    const auto start = Start(kDefaultInstance, keys, std::vector<std::uint64_t>(keys.size(), 7));
    ASSERT_EQ(keys.size(), start.locations.size());
    EXPECT_EQ(create_calls + 1, pace_backend_->create_calls());
    RecordProperty("publication_upsert_calls", local->upsert_calls.load());
    EXPECT_LT(local->upsert_calls.load(), static_cast<int>(keys.size()));
    ASSERT_EQ(EC_OK,
              manager_->FinishWrite(
                  &context_, kDefaultInstance, start.write_session_id, std::vector<bool>(keys.size(), true)));
    EXPECT_EQ(keys.size() * 7, Indexer(kDefaultInstance)->GetStorageUsage());
}

TEST_F(KvMetaManagerTest, BatchedPublicationConflictPreservesTheReplacementObject) {
    bool entered = false;
    pace_backend_->after_create = [&]() {
        if (!entered) {
            entered = true;
            Commit(kDefaultInstance, "raced", 13);
        }
    };
    const auto [ec, start] = manager_->StartWrite(&context_, kDefaultInstance, {"new", "raced"}, {7, 7}, 30);
    pace_backend_->after_create = nullptr;
    EXPECT_EQ(EC_EXIST, ec);
    EXPECT_TRUE(start.locations.empty());
    EXPECT_EQ(2u, pace_backend_->delete_count());
    const auto [get_ec, values] = manager_->Get(&context_, kDefaultInstance, {"new", "raced"});
    ASSERT_EQ(EC_OK, get_ec);
    ASSERT_EQ(2u, values.size());
    EXPECT_FALSE(values[0].found);
    EXPECT_TRUE(values[1].found);
    EXPECT_EQ(13u, values[1].location.value_size);
    EXPECT_EQ(13u, Indexer(kDefaultInstance)->GetStorageUsage());
}

TEST_F(KvMetaManagerTest, AllocationBatchesEqualSizesAndPreservesRequestOrder) {
    const auto calls = pace_backend_->create_calls();
    const auto start = Start(kDefaultInstance, {"a", "b", "c"}, {7, 11, 7});
    ASSERT_EQ(3u, start.locations.size());
    EXPECT_EQ(calls + 2, pace_backend_->create_calls());
    EXPECT_EQ(7u, start.locations[0].value_size);
    EXPECT_EQ(11u, start.locations[1].value_size);
    EXPECT_EQ(7u, start.locations[2].value_size);
    ASSERT_EQ(EC_OK, manager_->FinishWrite(&context_, kDefaultInstance, start.write_session_id, {true, true, true}));
    const auto [ec, values] = manager_->Get(&context_, kDefaultInstance, {"a", "b", "c"});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(3u, values.size());
    EXPECT_TRUE(values[0].found && values[1].found && values[2].found);
    EXPECT_EQ(25u, Indexer(kDefaultInstance)->GetStorageUsage());
}

TEST_F(KvMetaManagerTest, PartialAllocationFailureReleasesEveryReturnedPrivateAllocation) {
    pace_backend_->failed_create_index = 1;
    for (const auto failure : {EC_IO_ERROR, EC_NOENT}) {
        pace_backend_->failed_create_error = failure;
        const auto deletes = pace_backend_->delete_count();
        const auto [ec, start] = manager_->StartWrite(&context_, kDefaultInstance, {"a", "b", "c"}, {7, 7, 7}, 30);
        EXPECT_EQ(failure, ec);
        EXPECT_TRUE(start.locations.empty());
        EXPECT_TRUE(start.write_session_id.empty());
        EXPECT_EQ(deletes + 2, pace_backend_->delete_count());
        EXPECT_EQ(0u, Indexer(kDefaultInstance)->GetStorageUsage());
        const auto [get_ec, values] = manager_->Get(&context_, kDefaultInstance, {"a", "b", "c"});
        ASSERT_EQ(EC_OK, get_ec);
        for (const auto &value : values) {
            EXPECT_FALSE(value.found);
        }
    }
}

TEST_F(KvMetaManagerTest, BatchAdmissionFailureReleasesEveryAllocation) {
    Indexer(kDefaultInstance)->max_key_count_ = 1;
    const auto deletes = pace_backend_->delete_count();
    EXPECT_EQ(EC_NOSPC, manager_->StartWrite(&context_, kDefaultInstance, {"a", "b", "c"}, {7, 7, 7}, 30).first);
    EXPECT_EQ(deletes + 3, pace_backend_->delete_count());
    EXPECT_EQ(0u, Indexer(kDefaultInstance)->GetStorageUsage());
    const auto [ec, values] = manager_->Get(&context_, kDefaultInstance, {"a", "b", "c"});
    ASSERT_EQ(EC_OK, ec);
    for (const auto &value : values) {
        EXPECT_FALSE(value.found);
    }
}

TEST_F(KvMetaManagerTest, FullMetadataKeyCountReleasesRejectedPrivateAllocation) {
    Commit(kDefaultInstance, "keep", 100);
    Indexer(kDefaultInstance)->max_key_count_ = 1;
    const auto before_create = pace_backend_->create_count();
    const auto before_delete = pace_backend_->delete_count();
    EXPECT_EQ(EC_NOSPC, manager_->StartWrite(&context_, kDefaultInstance, {"new"}, {31}, 30).first);
    EXPECT_EQ(before_create + 1, pace_backend_->create_count());
    EXPECT_EQ(before_delete + 1, pace_backend_->delete_count());
    EXPECT_EQ(100u, Indexer(kDefaultInstance)->GetStorageUsage());
}

TEST_F(KvMetaManagerTest, KeyCountRejectionAfterCreateReleasesPrivateAllocation) {
    Commit(kDefaultInstance, "keep", 100);
    auto indexer = Indexer(kDefaultInstance);
    indexer->max_key_count_ = 2;
    const auto before_create = pace_backend_->create_count();
    const auto before_delete = pace_backend_->delete_count();
    pace_backend_->after_create = [indexer]() { indexer->max_key_count_ = 1; };
    EXPECT_EQ(EC_NOSPC, manager_->StartWrite(&context_, kDefaultInstance, {"new"}, {31}, 30).first);
    pace_backend_->after_create = nullptr;
    EXPECT_EQ(before_create + 1, pace_backend_->create_count());
    EXPECT_EQ(before_delete + 1, pace_backend_->delete_count());
    EXPECT_EQ(100u, indexer->GetStorageUsage());
}

TEST_F(KvMetaManagerTest, DelayedUncertainFinishCleanupCannotUnderchargeConcurrentRemove) {
    auto backend = std::make_unique<AmbiguousCommitBackend>(KvMetaManager::InternalKey("uncertain"));
    ASSERT_EQ(EC_OK, backend->Init("uncertain-remove", std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, backend->Open());
    auto *failure = backend.get();
    Indexer(kDefaultInstance)->backend_manager_->persistent_backend_ = std::move(backend);
    Commit(kDefaultInstance, "keep", 100);
    failure->block_cleanup.store(true);
    const auto start = Start(kDefaultInstance, {"uncertain"}, {31});

    EXPECT_NE(EC_OK, manager_->FinishWrite(&context_, kDefaultInstance, start.write_session_id, {true}));
    EXPECT_EQ(131u, Indexer(kDefaultInstance)->GetStorageUsage());
    // Background cleanup remains rejected. Only this public Remove can win.
    failure->allow_foreground_delete.store(true);
    EXPECT_EQ(EC_OK, manager_->Remove(&context_, kDefaultInstance, {"uncertain"}));
    EXPECT_EQ(100u, Indexer(kDefaultInstance)->GetStorageUsage());
    EXPECT_EQ(EC_OK, manager_->Remove(&context_, kDefaultInstance, {"uncertain"}));
    EXPECT_EQ(100u, Indexer(kDefaultInstance)->GetStorageUsage());
}

TEST_F(KvMetaManagerTest, ReclaimerSkipsUncertainGenerationUntilCleanupRefundsItsUsage) {
    constexpr const char *name = "uncertain-gc";
    CreateGroup(name, name, 200, 0.5);
    auto backend = std::make_unique<AmbiguousCommitBackend>(KvMetaManager::InternalKey("uncertain"));
    ASSERT_EQ(EC_OK, backend->Init(name, std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, backend->Open());
    auto *failure = backend.get();
    Indexer(name)->backend_manager_->persistent_backend_ = std::move(backend);
    cache_manager_->cache_reclaimer()->SetSleepIntervalMs(&context_, 10);
    ASSERT_TRUE(manager_->ResumeMaintenance());
    ASSERT_TRUE(WaitUntil([&]() { return manager_->recovery_complete_.load(); }, std::chrono::seconds(3)));
    failure->block_cleanup.store(true);
    const auto start = Start(name, {"uncertain"}, {131});
    EXPECT_NE(EC_OK, manager_->FinishWrite(&context_, name, start.write_session_id, {true}));
    ASSERT_TRUE(WaitUntil(
        [&]() {
            return metrics_registry_
                       ->GetCounter("kv_meta.reclaim.stage_count",
                                    {{"instance_group", name}, {"stage", "uncertain_commit"}, {"status", "skipped"}})
                       .Get() >= 5;
        },
        std::chrono::seconds(2)));
    EXPECT_EQ(131u, Indexer(name)->GetStorageUsage());
    EXPECT_EQ(0u, pace_backend_->delete_count());
    failure->block_cleanup.store(false);
    ASSERT_TRUE(WaitUntil([&]() { return Indexer(name)->GetStorageUsage() == 0 && pace_backend_->delete_count() == 1; },
                          std::chrono::seconds(4)));
}

TEST_F(KvMetaManagerTest, ServingPublicationIsChargedBeforeItsReplyCanBeDelayed) {
    auto backend = std::make_unique<PublishedCommitBackend>();
    ASSERT_EQ(EC_OK, backend->Init("published-charge", std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, backend->Open());
    auto *storage = backend.get();
    Indexer(kDefaultInstance)->backend_manager_->persistent_backend_ = std::move(backend);
    const auto start = Start(kDefaultInstance, {"object"}, {131});
    std::promise<void> published, release;
    const auto resumed = release.get_future().share();
    storage->after_publication = [&]() {
        published.set_value();
        resumed.wait();
    };
    auto finished = std::async(std::launch::async, [&]() {
        RequestContext context("published_before_accounting");
        return manager_->FinishWrite(&context, kDefaultInstance, start.write_session_id, {true});
    });
    const bool blocked = published.get_future().wait_for(std::chrono::seconds(2)) == std::future_status::ready;
    const auto charged = Indexer(kDefaultInstance)->GetStorageUsage();
    release.set_value();
    EXPECT_TRUE(blocked);
    EXPECT_EQ(131u, charged);
    EXPECT_EQ(EC_OK, finished.get());
    EXPECT_TRUE(manager_->uncertain_usage_.empty());
}

TEST_F(KvMetaManagerTest, CleanupRefundsOnlyOldReservationAfterLostDeleteReplyAndReplacement) {
    auto backend = std::make_unique<AmbiguousCommitBackend>(KvMetaManager::InternalKey("replaced"));
    ASSERT_EQ(EC_OK, backend->Init("replaced-reservation", std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, backend->Open());
    auto *fault = backend.get();
    Indexer(kDefaultInstance)->backend_manager_->persistent_backend_ = std::move(backend);
    Commit(kDefaultInstance, "keep", 100);
    const auto start = Start(kDefaultInstance, {"replaced"}, {31});
    fault->lose_delete_reply_once.store(true);
    EXPECT_NE(EC_OK, manager_->FinishWrite(&context_, kDefaultInstance, start.write_session_id, {true}));
    fault->fail_commit.store(false);
    Commit(kDefaultInstance, "replaced", 17);
    ASSERT_TRUE(
        WaitUntil([&]() { return Indexer(kDefaultInstance)->GetStorageUsage() == 117; }, std::chrono::seconds(4)));
    const auto [ec, values] = manager_->Get(&context_, kDefaultInstance, {"keep", "replaced"});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(2u, values.size());
    EXPECT_TRUE(values[0].found && values[1].found);
    EXPECT_EQ(17u, values[1].location.value_size);
}

TEST_F(KvMetaManagerTest, RemoveRacingReclaimAdmissionCannotReleaseTheAllocationTwice) {
    constexpr const char *name = "remove-reclaim-owner";
    CreateGroup(name, name, 100, 0.8, 100);
    auto backend = std::make_unique<HookLocalBackend>();
    ASSERT_EQ(EC_OK, backend->Init(name, std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, backend->Open());
    auto *storage = backend.get();
    Indexer(name)->backend_manager_->persistent_backend_ = std::move(backend);
    Commit(name, "object", 90);
    std::promise<void> read, release;
    const auto resumed = release.get_future().share();
    storage->after_read = [&]() {
        read.set_value();
        resumed.wait();
    };
    auto removed = std::async(std::launch::async, [&]() {
        RequestContext context("remove_reclaim_owner");
        return manager_->Remove(&context, name, {"object"});
    });
    const bool blocked = read.get_future().wait_for(std::chrono::seconds(2)) == std::future_status::ready;
    cache_manager_->cache_reclaimer()->SetSleepIntervalMs(&context_, 10);
    const bool started = manager_->ResumeMaintenance();
    const bool marked = WaitUntil(
        [&]() {
            const auto [ec, values] = manager_->Get(&context_, name, {"object"});
            return ec == EC_OK && !values[0].found;
        },
        std::chrono::seconds(2));
    release.set_value();
    EXPECT_TRUE(blocked && started && marked);
    EXPECT_EQ(EC_OK, removed.get());
    EXPECT_TRUE(WaitUntil([&]() { return Indexer(name)->GetStorageUsage() == 0 && pace_backend_->delete_count() == 1; },
                          std::chrono::seconds(2)));
    manager_->DoCleanup();
    EXPECT_EQ(1u, pace_backend_->delete_calls());
    EXPECT_EQ(1u, pace_backend_->delete_count());
}

TEST_F(KvMetaManagerTest, PartialFinishRollbackHonorsReadersOfCommittedKeys) {
    constexpr const char *kGroup = "partial-finish-delay";
    constexpr const char *kInstance = "partial-finish-delay-instance";
    CreateGroup(kGroup, kInstance, 100, 0.8, 100);
    ASSERT_EQ(nullptr, Indexer(kInstance)->backend_manager_->cache_backend_);
    auto indexer = Indexer(kInstance);
    indexer->batch_key_size_ = 1;
    std::string readable = "readable";
    std::string failed = "failed";
    // Select distinct shards using this indexer's configured hash seed rather
    // than assuming two literal keys remain on different shards across builds.
    for (size_t suffix = 0; suffix < 256 && indexer->GetMutexShardIndex(KvMetaManager::InternalKey(readable)) ==
                                                indexer->GetMutexShardIndex(KvMetaManager::InternalKey(failed));
         ++suffix) {
        failed = "failed-" + std::to_string(suffix);
    }
    ASSERT_NE(indexer->GetMutexShardIndex(KvMetaManager::InternalKey(readable)),
              indexer->GetMutexShardIndex(KvMetaManager::InternalKey(failed)));
    if (indexer->GetMutexShardIndex(KvMetaManager::InternalKey(readable)) >
        indexer->GetMutexShardIndex(KvMetaManager::InternalKey(failed))) {
        std::swap(readable, failed);
    }
    // MakeBatches commits the lower shard first. Inject the second failure
    // only after releasing the readable key's shard, so public Get can do
    // its generation-fenced LRU update without a re-entrant lock.
    auto backend = std::make_unique<PartialCommitBackend>(KvMetaManager::InternalKey(failed));
    ASSERT_EQ(EC_OK, backend->Init(kInstance, std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, backend->Open());
    auto *partial_backend = backend.get();
    Indexer(kInstance)->backend_manager_->persistent_backend_ = std::move(backend);
    auto start = Start(kInstance, {readable, failed}, {17, 29});
    ASSERT_EQ(2u, start.locations.size());

    bool reader_observed_serving = false;
    std::chrono::steady_clock::time_point read_time;
    partial_backend->before_failed_commit = [&]() {
        RequestContext reader_context("partial_finish_reader");
        auto [ec, values] = manager_->Get(&reader_context, kInstance, {readable});
        EXPECT_EQ(EC_OK, ec);
        if (ec == EC_OK && values.size() == 1 && values[0].found) {
            reader_observed_serving = true;
            read_time = std::chrono::steady_clock::now();
            EXPECT_EQ(start.locations[0].specs, values[0].location.specs);
            EXPECT_EQ(0u, pace_backend_->delete_count());
        }
    };

    EXPECT_NE(EC_OK, manager_->FinishWrite(&context_, kInstance, start.write_session_id, {true, true}));
    ASSERT_TRUE(reader_observed_serving);
    EXPECT_GE(std::chrono::steady_clock::now() - read_time, std::chrono::milliseconds(80));
    EXPECT_EQ(2u, pace_backend_->delete_count());
    EXPECT_EQ(0u, Indexer(kInstance)->GetStorageUsage());
    auto [ec, values] = manager_->Get(&context_, kInstance, {readable, failed});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(2u, values.size());
    EXPECT_FALSE(values[0].found);
    EXPECT_FALSE(values[1].found);
}

TEST_F(KvMetaManagerTest, CancelledPartialFinishRollbackRetainsReadersMemory) {
    constexpr const char *kGroup = "partial-finish-cancel";
    constexpr const char *kInstance = "partial-finish-cancel-instance";
    CreateGroup(kGroup, kInstance, 100, 0.8, 30000);
    ASSERT_EQ(nullptr, Indexer(kInstance)->backend_manager_->cache_backend_);
    auto indexer = Indexer(kInstance);
    indexer->batch_key_size_ = 1;
    std::string readable = "readable";
    std::string failed = "failed";
    // Select distinct shards using this indexer's configured hash seed rather
    // than assuming two literal keys remain on different shards across builds.
    for (size_t suffix = 0; suffix < 256 && indexer->GetMutexShardIndex(KvMetaManager::InternalKey(readable)) ==
                                                indexer->GetMutexShardIndex(KvMetaManager::InternalKey(failed));
         ++suffix) {
        failed = "failed-" + std::to_string(suffix);
    }
    ASSERT_NE(indexer->GetMutexShardIndex(KvMetaManager::InternalKey(readable)),
              indexer->GetMutexShardIndex(KvMetaManager::InternalKey(failed)));
    if (indexer->GetMutexShardIndex(KvMetaManager::InternalKey(readable)) >
        indexer->GetMutexShardIndex(KvMetaManager::InternalKey(failed))) {
        std::swap(readable, failed);
    }
    // MakeBatches commits the lower shard first. Inject the second failure
    // only after releasing the readable key's shard, so public Get can do
    // its generation-fenced LRU update without a re-entrant lock.
    auto backend = std::make_unique<PartialCommitBackend>(KvMetaManager::InternalKey(failed));
    ASSERT_EQ(EC_OK, backend->Init(kInstance, std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, backend->Open());
    auto *partial_backend = backend.get();
    Indexer(kInstance)->backend_manager_->persistent_backend_ = std::move(backend);
    auto start = Start(kInstance, {readable, failed}, {17, 29});
    ASSERT_EQ(2u, start.locations.size());

    bool reader_observed_serving = false;
    partial_backend->before_failed_commit = [&]() {
        RequestContext reader_context("cancelled_partial_finish_reader");
        auto [ec, values] = manager_->Get(&reader_context, kInstance, {readable});
        EXPECT_EQ(EC_OK, ec);
        reader_observed_serving = ec == EC_OK && values.size() == 1 && values[0].found;
        manager_->CancelMaintenance();
    };

    const auto begin = std::chrono::steady_clock::now();
    EXPECT_NE(EC_OK, manager_->FinishWrite(&context_, kInstance, start.write_session_id, {true, true}));
    EXPECT_TRUE(reader_observed_serving);
    EXPECT_LT(std::chrono::steady_clock::now() - begin, std::chrono::seconds(2));
    EXPECT_EQ(0u, pace_backend_->delete_count());
    EXPECT_EQ(0u, Indexer(kInstance)->GetStorageUsage());
}

TEST_F(KvMetaManagerTest, MissingIndexerDoesNotAuthorizePhysicalDeletion) {
    auto start = Start(kDefaultInstance, {"object"}, {31});
    cache_manager_->meta_indexer_manager()->DoCleanup();
    EXPECT_EQ(EC_INSTANCE_NOT_EXIST,
              manager_->FinishWrite(&context_, kDefaultInstance, start.write_session_id, {true}));
    EXPECT_EQ(0u, pace_backend_->delete_count());
}

TEST_F(KvMetaManagerTest, WriteInProgressHitAndSizeMismatchAreDistinct) {
    auto first = Start(kDefaultInstance, {"same"}, {23});
    EXPECT_EQ(EC_EXIST, manager_->StartWrite(&context_, kDefaultInstance, {"same"}, {23}, 30).first);
    ASSERT_EQ(EC_OK, manager_->FinishWrite(&context_, kDefaultInstance, first.write_session_id, {true}));

    auto [hit_ec, hit] = manager_->StartWrite(&context_, kDefaultInstance, {"same"}, {23}, 30);
    ASSERT_EQ(EC_OK, hit_ec);
    EXPECT_EQ((std::vector<bool>{true}), hit.key_mask);
    EXPECT_TRUE(hit.locations.empty());
    EXPECT_TRUE(hit.write_session_id.empty());
    EXPECT_EQ(EC_MISMATCH, manager_->StartWrite(&context_, kDefaultInstance, {"same"}, {24}, 30).first);
}

TEST_F(KvMetaManagerTest, ExistingInstanceCanReregisterAfterPolicyBecomesInvalid) {
    const auto [group_ec, group] = registry_manager_->GetInstanceGroup(&context_, "default");
    ASSERT_EQ(EC_OK, group_ec);
    ASSERT_TRUE(group && group->cache_config() && group->cache_config()->reclaim_strategy());

    auto cache_config = std::make_shared<CacheConfig>();
    ASSERT_TRUE(cache_config->FromJsonString(group->cache_config()->ToJsonString()));
    auto strategy = std::make_shared<CacheReclaimStrategy>(*cache_config->reclaim_strategy());
    strategy->set_reclaim_policy(ReclaimPolicy::POLICY_TTL);
    cache_config->set_reclaim_strategy(strategy);
    InstanceGroup updated(*group);
    updated.set_cache_config(cache_config);
    updated.set_version(group->version() + 1);
    ASSERT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(&context_, updated, group->version()));

    // Registration is idempotent and must remain available to restarting
    // clients. Only a new allocation depends on the current write policy.
    EXPECT_EQ(EC_OK, manager_->RegisterInstance(&context_, "default", kDefaultInstance, "emb-test").first);
    EXPECT_EQ(EC_CONFIG_ERROR, manager_->StartWrite(&context_, kDefaultInstance, {"new"}, {1}, 30).first);
}

TEST_F(KvMetaManagerTest, MixedPaceTiersAreRejectedInsteadOfStrandingAFullTier) {
    constexpr const char *kSsdStorage = "pace_ssd_test";
    auto ssd_spec = std::make_shared<TairMemPoolStorageSpec>();
    ssd_spec->set_domain("test-pace-ssd");
    ssd_spec->set_media_type(kTairMemPoolMediaTypeSsd);
    auto ssd_backend =
        std::make_shared<TestPaceBackend>(metrics_registry_, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD);
    ASSERT_EQ(
        EC_OK,
        ssd_backend->Open(StorageConfig(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD, kSsdStorage, ssd_spec),
                          context_.trace_id()));
    registry_manager_->data_storage_manager()->storage_map_[kSsdStorage] = std::move(ssd_backend);

    const auto [group_ec, group] = registry_manager_->GetInstanceGroup(&context_, "default");
    ASSERT_EQ(EC_OK, group_ec);
    ASSERT_TRUE(group);
    InstanceGroup updated(*group);
    updated.set_storage_candidates({kStorageName, kSsdStorage});
    updated.set_version(group->version() + 1);
    ASSERT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(&context_, updated, group->version()));

    EXPECT_EQ(EC_CONFIG_ERROR, manager_->StartWrite(&context_, kDefaultInstance, {"new"}, {1}, 30).first);
}

TEST_F(KvMetaManagerTest, StoragePreferenceMustMatchTheSinglePaceTier) {
    const auto [group_ec, group] = registry_manager_->GetInstanceGroup(&context_, "default");
    ASSERT_EQ(EC_OK, group_ec);
    ASSERT_TRUE(group && group->cache_config());

    auto cache_config = std::make_shared<CacheConfig>();
    ASSERT_TRUE(cache_config->FromJsonString(group->cache_config()->ToJsonString()));
    cache_config->set_cache_prefer_strategy(CachePreferStrategy::CPS_ALWAYS_3FS);
    InstanceGroup updated(*group);
    updated.set_cache_config(cache_config);
    updated.set_version(group->version() + 1);
    ASSERT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(&context_, updated, group->version()));

    EXPECT_EQ(EC_CONFIG_ERROR, manager_->StartWrite(&context_, kDefaultInstance, {"new"}, {1}, 30).first);
}

TEST_F(KvMetaManagerTest, RegistrySeparatesBothRegistrationOrdersAndPendingRemoval) {
    const auto [ec, group] = registry_manager_->GetInstanceGroup(&context_, "default");
    ASSERT_EQ(EC_OK, ec);
    ASSERT_TRUE(group);
    InstanceGroup ordinary_group(*group);
    ordinary_group.set_name("ordinary-group");
    ASSERT_EQ(EC_OK, registry_manager_->CreateInstanceGroup(&context_, ordinary_group));
    const auto ordinary = [&](const std::string &group_name, const std::string &id) {
        return registry_manager_->RegisterInstance(
            &context_, group_name, id, 16, {LocationSpecInfo("block", 16)}, ModelDeployment{}, {}, 0);
    };
    EXPECT_EQ(EC_CONFIG_ERROR, ordinary("default", "ordinary-after-object"));
    ASSERT_EQ(EC_OK, ordinary("ordinary-group", "ordinary-first"));
    const auto object =
        registry_manager_->GetInstanceInfo(&context_, KvMetaManager::InternalInstanceId(kDefaultInstance));
    ASSERT_TRUE(object);
    EXPECT_EQ(EC_CONFIG_ERROR,
              registry_manager_->RegisterInstance(&context_,
                                                  "ordinary-group",
                                                  KvMetaManager::InternalInstanceId("object-after-ordinary"),
                                                  object->block_size(),
                                                  object->location_spec_infos(),
                                                  object->model_deployment(),
                                                  object->location_spec_groups(),
                                                  object->default_query_type()));
    ASSERT_EQ(EC_OK,
              registry_manager_->BeginRemoveInstance(&context_, KvMetaManager::InternalInstanceId(kDefaultInstance)));
    EXPECT_EQ(EC_CONFIG_ERROR, ordinary("default", "ordinary-during-removal"));
}

TEST_F(KvMetaManagerTest, RecoveryRejectsPreviouslyMixedGroup) {
    // Emulate a legacy snapshot containing a registration hidden by a lost response.
    auto ordinary = std::make_shared<InstanceInfo>("",
                                                   "default",
                                                   "ordinary",
                                                   16,
                                                   std::vector<LocationSpecInfo>{{"block", 16}},
                                                   ModelDeployment{},
                                                   std::vector<LocationSpecGroup>{},
                                                   0);
    registry_manager_->instance_infos_.emplace("ordinary", ordinary);
    EXPECT_EQ(EC_CONFIG_ERROR, manager_->DoRecover());
    registry_manager_->instance_infos_.erase("ordinary");
    EXPECT_EQ(EC_OK, manager_->DoRecover());
}

TEST_F(KvMetaManagerTest, RegistryAtomicallyRejectsConcurrentMixedRegistration) {
    const auto [ec, group] = registry_manager_->GetInstanceGroup(&context_, "default");
    ASSERT_EQ(EC_OK, ec);
    const auto object =
        registry_manager_->GetInstanceInfo(&context_, KvMetaManager::InternalInstanceId(kDefaultInstance));
    ASSERT_TRUE(group && object);
    for (int attempt = 0; attempt < 10; ++attempt) {
        const std::string group_name = "concurrent-group-" + std::to_string(attempt);
        InstanceGroup empty_group(*group);
        empty_group.set_name(group_name);
        ASSERT_EQ(EC_OK, registry_manager_->CreateInstanceGroup(&context_, empty_group));
        std::promise<void> ready;
        auto gate = ready.get_future().share();
        auto ordinary = std::async(std::launch::async, [&]() {
            RequestContext context("register-ordinary");
            gate.wait();
            return registry_manager_->RegisterInstance(&context,
                                                       group_name,
                                                       group_name + "-ordinary",
                                                       16,
                                                       {LocationSpecInfo("block", 16)},
                                                       ModelDeployment{},
                                                       {},
                                                       0);
        });
        auto generic_object = std::async(std::launch::async, [&]() {
            RequestContext context("register-object");
            gate.wait();
            return registry_manager_->RegisterInstance(&context,
                                                       group_name,
                                                       KvMetaManager::InternalInstanceId(group_name),
                                                       object->block_size(),
                                                       object->location_spec_infos(),
                                                       object->model_deployment(),
                                                       object->location_spec_groups(),
                                                       object->default_query_type());
        });
        ready.set_value();
        const auto ordinary_ec = ordinary.get();
        const auto object_ec = generic_object.get();
        EXPECT_TRUE((ordinary_ec == EC_OK && object_ec == EC_CONFIG_ERROR) ||
                    (ordinary_ec == EC_CONFIG_ERROR && object_ec == EC_OK));
        const auto [list_ec, instances] = registry_manager_->ListInstanceInfo(&context_, group_name);
        ASSERT_EQ(EC_OK, list_ec);
        EXPECT_EQ(1u, instances.size());
    }
}

TEST_F(KvMetaManagerTest, RemoveRetainsAllocationWhenGracePolicyChangesAfterMetadataDeletion) {
    for (const bool missing_strategy : {true, false}) {
        const auto [group_ec, group] = registry_manager_->GetInstanceGroup(&context_, "default");
        ASSERT_EQ(EC_OK, group_ec);
        ASSERT_TRUE(group && group->cache_config() && group->cache_config()->reclaim_strategy());
        auto backend = std::make_unique<PolicyChangeOnSyncBackend>();
        ASSERT_EQ(EC_OK, backend->Init("policy-race", std::make_shared<MetaStorageBackendConfig>()));
        ASSERT_EQ(EC_OK, backend->Open());
        auto *policy_backend = backend.get();
        Indexer(kDefaultInstance)->backend_manager_->persistent_backend_ = std::move(backend);
        Commit(kDefaultInstance, "policy-race", 31);
        const auto before = pace_backend_->delete_count();
        policy_backend->after_sync = [&]() {
            auto config = std::make_shared<CacheConfig>();
            ASSERT_TRUE(config->FromJsonString(group->cache_config()->ToJsonString()));
            if (missing_strategy) {
                config->set_reclaim_strategy(nullptr);
            } else {
                auto strategy = std::make_shared<CacheReclaimStrategy>(*config->reclaim_strategy());
                strategy->set_delay_before_delete_ms(-1);
                config->set_reclaim_strategy(strategy);
            }
            InstanceGroup invalid(*group);
            invalid.set_cache_config(config);
            invalid.set_version(group->version() + 1);
            ASSERT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(&context_, invalid, group->version()));
        };
        EXPECT_EQ(EC_ERROR, manager_->Remove(&context_, kDefaultInstance, {"policy-race"}));
        EXPECT_EQ(before, pace_backend_->delete_count());
        EXPECT_EQ(0u, Indexer(kDefaultInstance)->GetStorageUsage());
        // Restore the valid policy for the next request without freeing the
        // allocation still potentially referenced by an earlier reader.
        InstanceGroup restored(*group);
        restored.set_version(group->version() + 2);
        ASSERT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(&context_, restored, group->version() + 1));
    }
}

TEST_F(KvMetaManagerTest, RemoveRetainsAllocationAndReportsMissingGraceGroup) {
    auto backend = std::make_unique<PolicyChangeOnSyncBackend>();
    ASSERT_EQ(EC_OK, backend->Init("missing-grace-group", std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, backend->Open());
    auto *policy_backend = backend.get();
    Indexer(kDefaultInstance)->backend_manager_->persistent_backend_ = std::move(backend);
    Commit(kDefaultInstance, "group-race", 31);
    const auto before = pace_backend_->delete_count();
    policy_backend->after_sync = [&]() {
        ASSERT_EQ(EC_BADARGS, registry_manager_->RemoveInstanceGroup(&context_, "default"));
        // Admin protects live references. Inject the missing group directly to exercise defensive cleanup.
        std::unique_lock lock(registry_manager_->mutex_);
        registry_manager_->instance_group_configs_.erase("default");
    };

    EXPECT_EQ(EC_ERROR, manager_->Remove(&context_, kDefaultInstance, {"group-race"}));
    EXPECT_EQ(before, pace_backend_->delete_count());
    EXPECT_EQ(0u, Indexer(kDefaultInstance)->GetStorageUsage());
}

TEST_F(KvMetaManagerTest, RemoveIsIdempotentAndUpdatesActualBytes) {
    Commit(kDefaultInstance, "remove", 37);
    ASSERT_EQ(37u, Indexer(kDefaultInstance)->GetStorageUsage());
    EXPECT_EQ(EC_OK, manager_->Remove(&context_, kDefaultInstance, {"remove"}));
    EXPECT_EQ(0u, Indexer(kDefaultInstance)->GetStorageUsage());
    EXPECT_EQ(EC_OK, manager_->Remove(&context_, kDefaultInstance, {"remove"}));

    auto [ec, values] = manager_->Get(&context_, kDefaultInstance, {"remove"});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(1u, values.size());
    EXPECT_FALSE(values[0].found);
}

TEST_F(KvMetaManagerTest, RemoveHonorsTheConfiguredReaderGracePeriod) {
    constexpr const char *kGroup = "remove-delay-group";
    constexpr const char *kInstance = "remove-delay-instance";
    CreateGroup(kGroup, kInstance, 100, 0.8, 100);
    Commit(kInstance, "remove", 17);
    const std::size_t deletes_before = pace_backend_->delete_count();

    const auto begin = std::chrono::steady_clock::now();
    EXPECT_EQ(EC_OK, manager_->Remove(&context_, kInstance, {"remove"}));
    const auto elapsed = std::chrono::steady_clock::now() - begin;

    EXPECT_GE(elapsed, std::chrono::milliseconds(80));
    EXPECT_GT(pace_backend_->delete_count(), deletes_before);
    EXPECT_EQ(0u, Indexer(kInstance)->GetStorageUsage());
}

TEST_F(KvMetaManagerTest, RemoveDoesNotFreeAnActiveWrite) {
    auto start = Start(kDefaultInstance, {"active"}, {23});
    EXPECT_EQ(EC_EXIST, manager_->Remove(&context_, kDefaultInstance, {"active"}));
    EXPECT_EQ(EC_OK, manager_->FinishWrite(&context_, kDefaultInstance, start.write_session_id, {true}));

    auto [ec, values] = manager_->Get(&context_, kDefaultInstance, {"active"});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(1u, values.size());
    EXPECT_TRUE(values[0].found);
    EXPECT_EQ(23u, Indexer(kDefaultInstance)->GetStorageUsage());
}

TEST_F(KvMetaManagerTest, LegacyDeletionCannotReleaseAnObjectWriteSession) {
    auto start = Start(kDefaultInstance, {"active"}, {23});
    const auto internal_id = KvMetaManager::InternalInstanceId(kDefaultInstance);
    EXPECT_EQ(EC_BADARGS, cache_manager_->TrimCache(&context_, internal_id, proto::meta::TS_REMOVE_ALL_CACHE, 0, 0));
    EXPECT_EQ(EC_BADARGS,
              cache_manager_->RemoveCache(&context_, internal_id, {KvMetaManager::InternalKey("active")}, {}, {}));
    EXPECT_EQ(0u, pace_backend_->delete_count());
    ASSERT_TRUE(registry_manager_->GetInstanceInfo(&context_, internal_id));
    EXPECT_FALSE(registry_manager_->GetRemovingInstanceInfo(internal_id));
    ASSERT_EQ(EC_OK, manager_->FinishWrite(&context_, kDefaultInstance, start.write_session_id, {true}));
    const auto [ec, values] = manager_->Get(&context_, kDefaultInstance, {"active"});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(1u, values.size());
    EXPECT_TRUE(values[0].found);
    EXPECT_EQ(23u, Indexer(kDefaultInstance)->GetStorageUsage());
}

TEST_F(KvMetaManagerTest, RemoveInstanceRetainsAllocationsAndFencesLateFinishAfterReregistration) {
    Commit(kDefaultInstance, "serving", 17);
    auto old_write = Start(kDefaultInstance, {"active"}, {23});
    const auto internal_id = KvMetaManager::InternalInstanceId(kDefaultInstance);
    ASSERT_EQ(EC_OK, cache_manager_->RemoveInstance(&context_, "default", internal_id));
    EXPECT_FALSE(registry_manager_->GetInstanceInfo(&context_, internal_id));
    EXPECT_FALSE(registry_manager_->GetRemovingInstanceInfo(internal_id));
    EXPECT_FALSE(Indexer(kDefaultInstance));
    // Neither committed readers nor unknown in-flight writers lose their allocation.
    EXPECT_EQ(0u, pace_backend_->delete_count());

    ASSERT_EQ(EC_OK, manager_->RegisterInstance(&context_, "default", kDefaultInstance, "emb-test").first);
    const auto [empty_ec, empty] = manager_->Get(&context_, kDefaultInstance, {"serving", "active"});
    ASSERT_EQ(EC_OK, empty_ec);
    ASSERT_EQ(2u, empty.size());
    EXPECT_FALSE(empty[0].found);
    EXPECT_FALSE(empty[1].found);
    Commit(kDefaultInstance, "active", 37);
    EXPECT_NE(EC_OK, manager_->FinishWrite(&context_, kDefaultInstance, old_write.write_session_id, {true}));
    const auto [get_ec, values] = manager_->Get(&context_, kDefaultInstance, {"serving", "active"});
    ASSERT_EQ(EC_OK, get_ec);
    ASSERT_EQ(2u, values.size());
    EXPECT_FALSE(values[0].found);
    EXPECT_TRUE(values[1].found);
    EXPECT_EQ(37u, values[1].location.value_size);
    EXPECT_EQ(37u, Indexer(kDefaultInstance)->GetStorageUsage());
    EXPECT_EQ(0u, pace_backend_->delete_count());
}

TEST_F(KvMetaManagerTest, FixedBlockApisCannotMutateTheObjectNamespace) {
    Commit(kDefaultInstance, "object", 31);
    const auto internal_id = KvMetaManager::InternalInstanceId(kDefaultInstance);
    EXPECT_EQ(EC_BADARGS, cache_manager_->StartWriteCache(&context_, internal_id, {123}, {}, {}, 30).first);
    CheckFixedBlockApis(internal_id, EC_BADARGS);
    EXPECT_EQ(31u, Indexer(kDefaultInstance)->GetStorageUsage());
    EXPECT_EQ(0u, pace_backend_->delete_count());
    // Legacy random location IDs must not poison object recovery/readiness.
    ASSERT_EQ(EC_OK, manager_->DoRecover());
    const auto [ec, values] = manager_->Get(&context_, kDefaultInstance, {"object"});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(1u, values.size());
    EXPECT_TRUE(values[0].found);
    EXPECT_EQ(31u, values[0].location.value_size);
}

TEST_F(KvMetaManagerTest, FixedBlockApisAllowOrdinaryInstanceWithKvMetaPrefix) {
    auto backend = std::make_shared<EventReportBackend>(metrics_registry_);
    StorageConfig config(
        DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, "events", std::make_shared<EventReportStorageSpec>());
    ASSERT_EQ(EC_OK, backend->Open(config, context_.trace_id()));
    registry_manager_->data_storage_manager()->storage_map_["events"] = backend;

    const auto [ec, group] = registry_manager_->GetInstanceGroup(&context_, "default");
    ASSERT_EQ(EC_OK, ec);
    ASSERT_TRUE(group);
    InstanceGroup ordinary(*group);
    ordinary.set_name("ordinary");
    ordinary.set_event_report_storage_candidates({"events"});
    ASSERT_EQ(EC_OK, registry_manager_->CreateInstanceGroup(&context_, ordinary));
    const auto id = KvMetaManager::InternalInstanceId("ordinary");
    const auto registration = cache_manager_->RegisterInstance(
        &context_, "ordinary", id, 16, {LocationSpecInfo("block", 16)}, {}, {}, CacheManager::QueryType::QT_BATCH_GET);
    ASSERT_EQ(EC_OK, registration.first);
    CheckFixedBlockApis(id, EC_OK);
}

TEST_F(KvMetaManagerTest, MemoryPrimaryCannotAdmitWritesOrReportRecoveryReady) {
    Commit(kDefaultInstance, "existing", 31);
    const auto [ec, group] = registry_manager_->GetInstanceGroup(&context_, "default");
    ASSERT_EQ(EC_OK, ec);
    auto cache = std::make_shared<CacheConfig>();
    ASSERT_TRUE(cache->FromJsonString(group->cache_config()->ToJsonString()));
    cache->meta_indexer_config()->GetMetaStorageBackendConfig()->SetMemoryPrimary(true);
    InstanceGroup updated(*group);
    updated.set_cache_config(cache);
    updated.set_version(group->version() + 1);
    ASSERT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(&context_, updated, group->version()));
    EXPECT_EQ(EC_CONFIG_ERROR, manager_->RegisterInstance(&context_, "default", "new-instance", "").first);
    EXPECT_EQ(EC_CONFIG_ERROR, manager_->StartWrite(&context_, kDefaultInstance, {"new"}, {17}, 30).first);
    EXPECT_EQ(EC_CONFIG_ERROR, manager_->DoRecover());
    EXPECT_EQ(EC_CONFIG_ERROR, manager_->Get(&context_, kDefaultInstance, {"existing"}).first);
    EXPECT_EQ(31u, Indexer(kDefaultInstance)->GetStorageUsage());
    EXPECT_EQ(0u, pace_backend_->delete_count());
}

TEST_F(KvMetaManagerTest, GenerationComparisonIncludesCreationTime) {
    auto start = Start(kDefaultInstance, {"generation"}, {31});
    const auto internal_key = KvMetaManager::InternalKey("generation");
    const auto location_id = KvMetaManager::StableLocationId("generation");
    LocationsPerKey locations;
    const auto writing_result =
        Indexer(kDefaultInstance)->GetLocations(&context_, {internal_key}, {{location_id}}, locations);
    ASSERT_EQ(EC_OK, writing_result.ec);
    ASSERT_EQ(1u, locations.size());
    ASSERT_EQ(1u, locations[0].size());
    ASSERT_TRUE(locations[0][0]);
    const auto writing_generation = locations[0][0];
    ASSERT_EQ(CLS_WRITING, writing_generation->status());

    ASSERT_EQ(EC_OK, manager_->FinishWrite(&context_, kDefaultInstance, start.write_session_id, {true}));
    locations.clear();
    const auto serving_result =
        Indexer(kDefaultInstance)->GetLocations(&context_, {internal_key}, {{location_id}}, locations);
    ASSERT_EQ(EC_OK, serving_result.ec);
    ASSERT_EQ(1u, locations.size());
    ASSERT_EQ(1u, locations[0].size());
    ASSERT_TRUE(locations[0][0]);
    const auto serving_generation = locations[0][0];
    EXPECT_EQ(CLS_SERVING, serving_generation->status());
    EXPECT_TRUE(KvMetaManager::SameGeneration(*writing_generation, *serving_generation));

    auto replacement = std::make_shared<CacheLocation>(*serving_generation);
    replacement->set_create_time(serving_generation->create_time() + 1);
    EXPECT_FALSE(KvMetaManager::SameGeneration(*serving_generation, *replacement));
}

TEST_F(KvMetaManagerTest, IndexWatermarkStopsNewObjectsAndTriggersReclaimBelowStorageQuota) {
    constexpr const char *kGroup = "index-watermark";
    constexpr const char *kInstance = "index-watermark-instance";
    CreateGroup(kGroup, kInstance, 1000, 0.8);
    const auto pending = Start(kInstance, {"first"}, {17});
    const auto group = registry_manager_->GetInstanceGroupConfig(kGroup);
    ASSERT_TRUE(group && group->cache_budget());
    InstanceGroup updated;
    ASSERT_TRUE(updated.FromJsonString(group->ToJsonString()));
    updated.set_version(group->version() + 1);
    updated.cache_config()->meta_indexer_config()->GetMetaStorageBackendConfig()->SetStorageUri(
        "local://?capacity=1&enable_index_watermarks=true&index_reclaim_ratio=0.00001&index_resume_write_ratio=0.00002"
        "&index_stop_write_ratio=0.00003");
    ASSERT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(&context_, updated, group->version()));
    ASSERT_TRUE(group->cache_budget()->WriteStopped());
    ASSERT_EQ(EC_OK, manager_->FinishWrite(&context_, kInstance, pending.write_session_id, {true}));
    const auto count = pace_backend_->create_count();
    const auto hit = Start(kInstance, {"first"}, {17});
    EXPECT_EQ((std::vector<bool>{true}), hit.key_mask);
    EXPECT_EQ(EC_NOSPC, manager_->StartWrite(&context_, kInstance, {"first", "second"}, {17, 21}, 30).first);
    EXPECT_EQ(count, pace_backend_->create_count());
    Commit(kDefaultInstance, "other-group", 12);

    // Only index pressure can trigger a delete at 17 out of 1000 storage bytes.
    ASSERT_EQ(17u, Indexer(kInstance)->GetStorageUsage());
    cache_manager_->cache_reclaimer()->SetSleepIntervalMs(&context_, 10);
    ASSERT_TRUE(manager_->ResumeMaintenance());
    ASSERT_TRUE(WaitUntil([&]() { return Indexer(kInstance)->GetStorageUsage() == 0; }, std::chrono::seconds(3)));
    // Sample after deletion without waiting for the periodic budget check.
    ASSERT_TRUE(cache_manager_->index_budget_monitor_);
    cache_manager_->index_budget_monitor_->RunOnce();
    ASSERT_TRUE(WaitUntil([&]() { return !group->cache_budget()->WriteStopped(); }, std::chrono::seconds(3)));
    EXPECT_EQ(1u, pace_backend_->delete_count());
    EXPECT_EQ(12u, Indexer(kDefaultInstance)->GetStorageUsage());
    EXPECT_EQ(EC_OK, manager_->StartWrite(&context_, kInstance, {"next"}, {21}, 30).first);
}

TEST_F(KvMetaManagerTest, ReclaimSkipsRegisteredInstanceWithoutIndexer) {
    constexpr const char *kGroup = "partial-registration";
    constexpr const char *kReady = "ready";
    constexpr const char *kMissing = "missing";
    CreateGroup(kGroup, kReady, 100, 0.8);
    // The failed registration happens during service, after startup recovery has completed.
    cache_manager_->cache_reclaimer()->SetSleepIntervalMs(&context_, 10);
    ASSERT_TRUE(manager_->ResumeMaintenance());
    ASSERT_TRUE(WaitUntil([&]() { return manager_->recovery_complete_.load(); }, std::chrono::seconds(3)));
    Commit(kReady, "first", 17);

    // Reproduce a persisted registration whose index initialization failed before publication.
    const auto ready = registry_manager_->GetInstanceInfo(&context_, KvMetaManager::InternalInstanceId(kReady));
    ASSERT_TRUE(ready);
    const auto missing_id = KvMetaManager::InternalInstanceId(kMissing);
    ASSERT_EQ(EC_OK,
              registry_manager_->RegisterInstance(&context_,
                                                  kGroup,
                                                  missing_id,
                                                  ready->block_size(),
                                                  ready->location_spec_infos(),
                                                  ready->model_deployment(),
                                                  ready->location_spec_groups(),
                                                  ready->default_query_type()));
    const auto missing = registry_manager_->GetInstanceInfo(&context_, missing_id);
    ASSERT_TRUE(missing);
    registry_manager_->ReleaseFailedIndex(missing);
    ASSERT_FALSE(Indexer(kMissing));

    const auto budget = registry_manager_->GetInstanceGroupConfig(kGroup)->cache_budget();
    ASSERT_TRUE(budget);
    const auto original = budget->Sizing();
    auto policy = original;
    policy.enable_index_watermarks = true;
    policy.index_reclaim_ratio = 0.00001;
    policy.index_resume_write_ratio = 0.00002;
    policy.index_stop_write_ratio = 0.00003;
    ASSERT_GT(budget->MeasureUsage(), CapacityBytes(budget->CapacityBytes(), policy.index_stop_write_ratio));
    budget->Update(policy);
    const auto storage_empty = [&]() { return Indexer(kReady)->GetStorageUsage() == 0; };
    ASSERT_TRUE(WaitUntil(storage_empty, std::chrono::seconds(3)));
    ASSERT_TRUE(cache_manager_->index_budget_monitor_);
    cache_manager_->index_budget_monitor_->RunOnce();
    ASSERT_TRUE(WaitUntil([&]() { return !budget->WriteStopped(); }, std::chrono::seconds(3)));

    // The healthy member can write again and storage pressure alone can reclaim it.
    budget->Update(original);
    Commit(kReady, "next", 90);
    ASSERT_TRUE(WaitUntil(storage_empty, std::chrono::seconds(3)));
    ASSERT_FALSE(budget->WriteStopped());
    ASSERT_TRUE(registry_manager_->GetInstanceInfo(&context_, missing_id));
    ASSERT_FALSE(Indexer(kMissing));
    ASSERT_EQ(EC_OK, manager_->RegisterInstance(&context_, kGroup, kMissing, "emb-test").first);
    EXPECT_TRUE(Indexer(kMissing));
}

TEST_F(KvMetaManagerTest, StoppedIndexTakesPriorityOverStorageExcess) {
    constexpr const char *kGroup = "stopped-index";
    constexpr const char *kInstance = "stopped-index-instance";
    CreateGroup(kGroup, kInstance, 100, 0.8);
    Commit(kInstance, "first", 45);
    Commit(kInstance, "second", 45);
    const auto budget = registry_manager_->GetInstanceGroupConfig(kGroup)->cache_budget();
    ASSERT_TRUE(budget);
    auto policy = budget->Sizing();
    policy.enable_index_watermarks = true;
    policy.index_reclaim_ratio = 0.00001;
    policy.index_resume_write_ratio = 0.00002;
    policy.index_stop_write_ratio = 0.00003;
    budget->Update(policy);
    ASSERT_TRUE(budget->WriteStopped());

    // Storage is only 10 bytes over target. Index pressure should select both objects in one batch.
    cache_manager_->cache_reclaimer()->SetSleepIntervalMs(&context_, 10);
    ASSERT_EQ(EC_OK, cache_manager_->cache_reclaimer()->SetSamplingSize(&context_, 32));
    ASSERT_EQ(EC_OK, cache_manager_->cache_reclaimer()->SetBatchingSize(&context_, 8));
    ASSERT_TRUE(manager_->ResumeMaintenance());
    const MetricsTags group{{"instance_group", kGroup}};
    ASSERT_TRUE(WaitUntil(
        [&]() { return metrics_registry_->GetCounter("kv_meta.reclaim.submitted_objects_total", group).Get() == 2; },
        std::chrono::seconds(3)));
    const MetricsTags tags{{"instance_group", kGroup}, {"stage", "delete_submit"}, {"status", "success"}};
    EXPECT_EQ(1u, metrics_registry_->GetCounter("kv_meta.reclaim.stage_count", tags).Get());
}

TEST_F(KvMetaManagerTest, CapacityCheckIsSoftAndAllowsOneWriteToCrossTheLimit) {
    constexpr const char *kGroup = "soft-capacity-group";
    constexpr const char *kInstance = "soft-capacity-instance";
    CreateGroup(kGroup, kInstance, 100, 0.8);

    Commit(kInstance, "first", 99);
    // Current usage is below 100, so PutStart is admitted without reserving
    // the requested 4 bytes. The committed usage may therefore become 103.
    Commit(kInstance, "second", 4);
    EXPECT_EQ(103u, Indexer(kInstance)->GetStorageUsage());

    // The next selector snapshot sees the already-crossed limit and rejects.
    EXPECT_EQ(EC_NOSPC, manager_->StartWrite(&context_, kInstance, {"third"}, {1}, 30).first);
}

class KvMetaLimitedReclaimerTest : public KvMetaManagerTest {
protected:
    CacheReclaimerAsyncDeleteConfig DeleteConfig() const override {
        CacheReclaimerAsyncDeleteConfig config;
        config.pending_delete_handler_limit = 1;
        config.pending_location_limit_per_group_type = 1;
        config.pending_bytes_limit_per_group_type = 50;
        config.pending_bytes_limit = 50;
        config.inflight_delete_timeout_ms = 20;
        return config;
    }
};

TEST_F(KvMetaLimitedReclaimerTest, SlowDeleteHonorsLimitsAndExpiresCreditWithoutDuplicateRelease) {
    CreateGroup("limited", "limited-instance", 1000, 0.001);
    Commit("limited-instance", "a", 23);
    Commit("limited-instance", "b", 23);
    std::promise<void> release;
    auto released = release.get_future().share();
    pace_backend_->before_delete = [released]() { released.wait(); };
    cache_manager_->cache_reclaimer()->SetSleepIntervalMs(&context_, 5);
    ASSERT_EQ(EC_OK, cache_manager_->cache_reclaimer()->SetSamplingSize(&context_, 8));
    ASSERT_EQ(EC_OK, cache_manager_->cache_reclaimer()->SetBatchingSize(&context_, 1));
    ASSERT_TRUE(manager_->ResumeMaintenance());
    const MetricsTags tags{{"instance_group", "limited"}};
    const bool timed_out = WaitUntil(
        [&]() {
            // The timeout starts at submission. The delete worker may still be queued.
            return pace_backend_->delete_calls() > 0 &&
                   metrics_registry_
                           ->GetCounter(
                               "kv_meta.reclaim.stage_count",
                               {{"instance_group", "limited"}, {"stage", "delete_timeout"}, {"status", "error"}})
                           .Get() == 1 &&
                   metrics_registry_->GetGauge("kv_meta.reclaim.pending_credit_bytes", tags).Get() == 0;
        },
        std::chrono::seconds(2));
    const auto calls_before_release = pace_backend_->delete_calls();
    EXPECT_EQ(23, metrics_registry_->GetGauge("kv_meta.reclaim.pending_bytes", tags).Get());
    const auto pending_before_release = metrics_registry_->GetGauge("kv_meta.reclaim.pending_requests", tags).Get();
    release.set_value();
    EXPECT_TRUE(timed_out);
    EXPECT_EQ(1u, calls_before_release);
    EXPECT_EQ(1, pending_before_release);
    EXPECT_TRUE(WaitUntil(
        [&]() { return metrics_registry_->GetCounter("kv_meta.reclaim.deleted_objects_total", tags).Get() == 2; },
        std::chrono::seconds(2)));
    EXPECT_EQ(2u, pace_backend_->delete_count());
}

TEST_F(KvMetaManagerTest, EarlierDeadlineInsertedLaterExpiresWithoutExpiringLongWrite) {
    auto long_write = Start(kDefaultInstance, {"long-write"}, {31}, 30);
    auto short_write = Start(kDefaultInstance, {"short-write"}, {17}, 1);
    EXPECT_TRUE(WaitUntil([&]() { return metrics_registry_->GetGauge("kv_meta.active_write_sessions").Get() == 1; },
                          std::chrono::seconds(3)));
    EXPECT_EQ(EC_NOENT, manager_->FinishWrite(&context_, kDefaultInstance, short_write.write_session_id, {true}));
    EXPECT_EQ(EC_OK, manager_->FinishWrite(&context_, kDefaultInstance, long_write.write_session_id, {true}));
    EXPECT_EQ(31u, Indexer(kDefaultInstance)->GetStorageUsage());
    EXPECT_EQ(0, metrics_registry_->GetGauge("kv_meta.active_write_sessions").Get());
}

TEST_F(KvMetaManagerTest, SlowCommitDoesNotSerializeUnrelatedKeysInSameInstance) {
    auto backend = std::make_unique<BlockingCommitBackend>();
    auto *local = backend.get();
    ASSERT_EQ(EC_OK, backend->Init("parallel-write", std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, backend->Open());
    Indexer(kDefaultInstance)->backend_manager_->persistent_backend_ = std::move(backend);
    const std::string slow = "slow-commit";
    std::string fast = "fast-commit";
    // Avoid a legitimate collision in either the outer fence or indexer shards.
    while ((KvMetaManager::InternalKey(slow) & 1023) == (KvMetaManager::InternalKey(fast) & 1023) ||
           Indexer(kDefaultInstance)->GetMutexShardIndex(KvMetaManager::InternalKey(slow)) ==
               Indexer(kDefaultInstance)->GetMutexShardIndex(KvMetaManager::InternalKey(fast))) {
        fast += "x";
    }
    local->blocked_key = KvMetaManager::InternalKey(slow);
    auto a = Start(kDefaultInstance, {slow}, {17});
    auto b = Start(kDefaultInstance, {fast}, {19});
    auto blocked = std::async(std::launch::async, [&]() {
        RequestContext context("blocked-commit");
        return manager_->FinishWrite(&context, kDefaultInstance, a.write_session_id, {true});
    });
    bool entered = false;
    {
        std::unique_lock<std::mutex> lock(local->mutex);
        entered = local->condition.wait_for(lock, std::chrono::seconds(2), [&]() { return local->entered; });
    }
    auto other = std::async(std::launch::async, [&]() {
        RequestContext context("unrelated-commit");
        return manager_->FinishWrite(&context, kDefaultInstance, b.write_session_id, {true});
    });
    const auto status = other.wait_for(std::chrono::seconds(1));
    {
        std::lock_guard<std::mutex> lock(local->mutex);
        local->released = true;
        local->condition.notify_all();
    }
    EXPECT_TRUE(entered);
    EXPECT_EQ(std::future_status::ready, status);
    EXPECT_EQ(EC_OK, blocked.get());
    EXPECT_EQ(EC_OK, other.get());
    EXPECT_EQ(36u, Indexer(kDefaultInstance)->GetStorageUsage());
}

TEST_F(KvMetaManagerTest, PendingKeysAreSkippedBeforeReadingReclaimCandidateMetadata) {
    CreateGroup("pending-filter", "pending-instance", 100000, 0.0001);
    auto backend = std::make_unique<CountingMaintenanceBackend>();
    auto *local = backend.get();
    ASSERT_EQ(EC_OK, backend->Init("pending-filter", std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, backend->Open());
    Indexer("pending-instance")->backend_manager_->persistent_backend_ = std::move(backend);
    for (int i = 0; i < 32; ++i) {
        Commit("pending-instance", "object-" + std::to_string(i), 23);
    }
    std::promise<void> release;
    auto released = release.get_future().share();
    pace_backend_->before_delete = [released]() { released.wait(); };
    cache_manager_->cache_reclaimer()->SetSleepIntervalMs(&context_, 5);
    ASSERT_EQ(EC_OK, cache_manager_->cache_reclaimer()->SetSamplingSize(&context_, 32));
    ASSERT_EQ(EC_OK, cache_manager_->cache_reclaimer()->SetBatchingSize(&context_, 8));
    ASSERT_TRUE(manager_->ResumeMaintenance());
    const bool blocked = WaitUntil([&]() { return pace_backend_->delete_calls() > 0; }, std::chrono::seconds(2));
    for (int i = 32; i < 64; ++i) {
        Commit("pending-instance", "object-" + std::to_string(i), 23);
    }
    const MetricsTags tags{{"instance_group", "pending-filter"}};
    const bool submitted = WaitUntil(
        [&]() { return metrics_registry_->GetCounter("kv_meta.reclaim.submitted_objects_total", tags).Get() == 64; },
        std::chrono::seconds(2));
    const auto repeated_reads = local->deleting_reads.load();
    release.set_value();
    EXPECT_TRUE(blocked);
    EXPECT_TRUE(submitted);
    EXPECT_EQ(0u, repeated_reads);
    EXPECT_TRUE(WaitUntil(
        [&]() { return metrics_registry_->GetCounter("kv_meta.reclaim.deleted_objects_total", tags).Get() == 64; },
        std::chrono::seconds(2)));
}

TEST_F(KvMetaManagerTest, ReclaimerMovesPastAFullSampleOfStaleKeys) {
    constexpr const char *kGroup = "blocked-lru";
    constexpr const char *kInstance = "blocked-lru-instance";
    CreateGroup(kGroup, kInstance, 1000, 0.05);
    auto config = std::make_shared<MetaStorageBackendConfig>();
    config->SetStorageUri("local://?capacity=64&num_shard_bits=0&sample_times=1");
    auto backend = std::make_unique<CountingMaintenanceBackend>();
    auto *local = backend.get();
    ASSERT_EQ(EC_OK, backend->Init("blocked-lru", config));
    ASSERT_EQ(EC_OK, backend->Open());
    Indexer(kInstance)->backend_manager_->persistent_backend_ = std::move(backend);
    for (int i = 0; i < 20; ++i) {
        const std::string key = "stale-" + std::to_string(i);
        Commit(kInstance, key, 1);
        local->unavailable.push_back(KvMetaManager::InternalKey(key));
    }
    Commit(kInstance, "serving", 80);
    ASSERT_EQ(100u, Indexer(kInstance)->GetStorageUsage());

    cache_manager_->cache_reclaimer()->SetSleepIntervalMs(&context_, 10);
    ASSERT_EQ(EC_OK, cache_manager_->cache_reclaimer()->SetSamplingSize(&context_, 1));
    ASSERT_EQ(EC_OK, cache_manager_->cache_reclaimer()->SetBatchingSize(&context_, 1));
    ASSERT_TRUE(manager_->ResumeMaintenance());
    ASSERT_TRUE(WaitUntil([&]() { return Indexer(kInstance)->GetStorageUsage() == 20; }, std::chrono::seconds(3)));
    EXPECT_EQ(1u, pace_backend_->delete_count());
    const MetricsTags tags{{"instance_group", kGroup}};
    EXPECT_GT(metrics_registry_->GetCounter("kv_meta.reclaim.maintenance_touch_keys_total", tags).Get(), 0u);
    const MetricsTags unavailable{{"instance_group", kGroup}, {"reason", "metadata_unavailable"}};
    EXPECT_GE(metrics_registry_->GetCounter("kv_meta.reclaim.rejected_keys_total", unavailable).Get(), 10u);
    EXPECT_GT(metrics_registry_->GetCounter("kv_meta.reclaim.no_progress_rounds_total", tags).Get(), 0u);
    EXPECT_EQ(1000, metrics_registry_->GetGauge("kv_meta.reclaim.capacity_bytes", tags).Get());
}

TEST_F(KvMetaManagerTest, ReclaimerBatchesCandidateReadsAndReportsActualDeletedBytes) {
    CreateGroup("batch-reclaim", "batch-instance", 10000, 0.001);
    auto backend = std::make_unique<CountingMaintenanceBackend>();
    auto *local = backend.get();
    ASSERT_EQ(EC_OK, backend->Init("batch-reclaim", std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, backend->Open());
    Indexer("batch-instance")->backend_manager_->persistent_backend_ = std::move(backend);
    for (int i = 0; i < 32; ++i) {
        Commit("batch-instance", "object-" + std::to_string(i), 20);
    }
    cache_manager_->cache_reclaimer()->SetSleepIntervalMs(&context_, 10);
    ASSERT_EQ(EC_OK, cache_manager_->cache_reclaimer()->SetSamplingSize(&context_, 32));
    ASSERT_EQ(EC_OK, cache_manager_->cache_reclaimer()->SetBatchingSize(&context_, 8));
    ASSERT_TRUE(manager_->ResumeMaintenance());
    const MetricsTags tags{{"instance_group", "batch-reclaim"}};
    ASSERT_TRUE(WaitUntil(
        [&]() { return metrics_registry_->GetCounter("kv_meta.reclaim.deleted_objects_total", tags).Get() == 32; },
        std::chrono::seconds(3)));
    manager_->CancelMaintenance();
    EXPECT_GT(local->max_batch.load(), 1u);
    EXPECT_EQ(640u, metrics_registry_->GetCounter("kv_meta.reclaim.deleted_bytes_total", tags).Get());
    EXPECT_EQ(640u, metrics_registry_->GetCounter("kv_meta.reclaim.physical_deleted_bytes_total", tags).Get());
    EXPECT_EQ(0u, Indexer("batch-instance")->GetStorageUsage());
}

TEST_F(KvMetaManagerTest, LruReclaimerConvergesActualUsageBelowWatermark) {
    constexpr const char *kGroup = "reclaim-group";
    constexpr const char *kInstance = "reclaim-instance";
    CreateGroup(kGroup, kInstance, 100, 0.8);
    Commit(kInstance, "old", 45);
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    Commit(kInstance, "new", 45);
    ASSERT_EQ(90u, Indexer(kInstance)->GetStorageUsage());

    cache_manager_->cache_reclaimer()->SetSleepIntervalMs(&context_, 10);
    ASSERT_EQ(EC_OK, cache_manager_->cache_reclaimer()->SetSamplingSize(&context_, 32));
    ASSERT_EQ(EC_OK, cache_manager_->cache_reclaimer()->SetBatchingSize(&context_, 8));
    ASSERT_TRUE(manager_->ResumeMaintenance());

    ASSERT_TRUE(WaitUntil([&]() { return Indexer(kInstance)->GetStorageUsage() <= 80; }, std::chrono::seconds(3)));
    EXPECT_EQ(45u, Indexer(kInstance)->GetStorageUsage());

    auto [ec, values] = manager_->Get(&context_, kInstance, {"old", "new"});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(2u, values.size());
    EXPECT_EQ(1, static_cast<int>(values[0].found) + static_cast<int>(values[1].found));
}

TEST_F(KvMetaManagerTest, ReclaimerUsesTheSmallerStorageTierQuota) {
    constexpr const char *kGroup = "tier-quota-group";
    constexpr const char *kInstance = "tier-quota-instance";
    CreateGroup(kGroup, kInstance, 100, 0.8);
    const auto [group_ec, group] = registry_manager_->GetInstanceGroup(&context_, kGroup);
    ASSERT_EQ(EC_OK, group_ec);
    ASSERT_TRUE(group);
    InstanceGroup updated(*group);
    updated.set_quota(InstanceGroupQuota(100, {QuotaConfig(50, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL)}));
    updated.set_version(group->version() + 1);
    ASSERT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(&context_, updated, group->version()));
    Commit(kInstance, "object", 45);

    cache_manager_->cache_reclaimer()->SetSleepIntervalMs(&context_, 10);
    ASSERT_EQ(EC_OK, cache_manager_->cache_reclaimer()->SetSamplingSize(&context_, 32));
    ASSERT_EQ(EC_OK, cache_manager_->cache_reclaimer()->SetBatchingSize(&context_, 8));
    ASSERT_TRUE(manager_->ResumeMaintenance());

    ASSERT_TRUE(WaitUntil([&]() { return Indexer(kInstance)->GetStorageUsage() <= 40; }, std::chrono::seconds(3)));
    EXPECT_EQ(0u, Indexer(kInstance)->GetStorageUsage());
}

TEST_F(KvMetaManagerTest, ReclaimerHonorsPhysicalDeleteDelay) {
    constexpr const char *kGroup = "delayed-reclaim-group";
    constexpr const char *kInstance = "delayed-reclaim-instance";
    CreateGroup(kGroup, kInstance, 100, 0.8, 200);
    Commit(kInstance, "old", 45);
    Commit(kInstance, "new", 45);

    cache_manager_->cache_reclaimer()->SetSleepIntervalMs(&context_, 10);
    ASSERT_EQ(EC_OK, cache_manager_->cache_reclaimer()->SetSamplingSize(&context_, 32));
    ASSERT_EQ(EC_OK, cache_manager_->cache_reclaimer()->SetBatchingSize(&context_, 8));
    ASSERT_TRUE(manager_->ResumeMaintenance());

    ASSERT_TRUE(WaitUntil(
        [&]() {
            auto [ec, values] = manager_->Get(&context_, kInstance, {"old", "new"});
            return ec == EC_OK && (!values[0].found || !values[1].found);
        },
        std::chrono::seconds(3)));
    EXPECT_EQ(0u, pace_backend_->delete_count());
    EXPECT_EQ(90u, Indexer(kInstance)->GetStorageUsage());
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    EXPECT_EQ(0u, pace_backend_->delete_count());
    EXPECT_TRUE(WaitUntil([&]() { return pace_backend_->delete_count() > 0; }, std::chrono::seconds(2)));
    EXPECT_TRUE(WaitUntil([&]() { return Indexer(kInstance)->GetStorageUsage() <= 80; }, std::chrono::seconds(2)));
}

TEST_F(KvMetaManagerTest, ReclaimerBatchesInstancesBeforeOneGracePeriod) {
    CreateGroup("multi-reclaim", "reclaim-a", 100, 0.1, 300);
    for (const auto *instance : {"reclaim-b", "reclaim-c"}) {
        ASSERT_EQ(EC_OK, manager_->RegisterInstance(&context_, "multi-reclaim", instance, "test").first);
    }
    for (const auto *instance : {"reclaim-a", "reclaim-b", "reclaim-c"}) {
        Commit(instance, "object", 30);
    }
    auto all_deleted = [&]() {
        return Indexer("reclaim-a")->GetStorageUsage() == 0 && Indexer("reclaim-b")->GetStorageUsage() == 0 &&
               Indexer("reclaim-c")->GetStorageUsage() == 0;
    };
    cache_manager_->cache_reclaimer()->SetSleepIntervalMs(&context_, 10);
    ASSERT_EQ(EC_OK, cache_manager_->cache_reclaimer()->SetSamplingSize(&context_, 32));
    ASSERT_EQ(EC_OK, cache_manager_->cache_reclaimer()->SetBatchingSize(&context_, 8));
    ASSERT_TRUE(manager_->ResumeMaintenance());
    ASSERT_TRUE(WaitUntil(
        [&]() {
            for (const auto *instance : {"reclaim-a", "reclaim-b", "reclaim-c"}) {
                auto [ec, values] = manager_->Get(&context_, instance, {"object"});
                if (ec != EC_OK || values[0].found) {
                    return false;
                }
            }
            return true;
        },
        std::chrono::seconds(3)));
    EXPECT_EQ(0u, pace_backend_->delete_count());
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    EXPECT_EQ(0u, pace_backend_->delete_count());
    ASSERT_TRUE(WaitUntil([&]() { return pace_backend_->delete_count() == 3; }, std::chrono::seconds(3)));
    ASSERT_TRUE(WaitUntil(all_deleted, std::chrono::seconds(2)));
    ASSERT_TRUE(WaitUntil(
        [&]() {
            return metrics_registry_
                       ->GetCounter(
                           "kv_meta.reclaim.stage_count",
                           {{"instance_group", "multi-reclaim"}, {"stage", "delete_complete"}, {"status", "success"}})
                       .Get() == 3;
        },
        std::chrono::seconds(2)));
    manager_->DoCleanup();
    const auto counter = [&](const std::string &stage, const std::string &status) {
        return metrics_registry_
            ->GetCounter("kv_meta.reclaim.stage_count",
                         {{"instance_group", "multi-reclaim"}, {"stage", stage}, {"status", status}})
            .Get();
    };
    EXPECT_EQ(3u, counter("delete_submit", "success"));
    EXPECT_EQ(3u, counter("delete_complete", "success"));
    EXPECT_DOUBLE_EQ(
        90.0,
        metrics_registry_->GetGauge("kv_meta.reclaim.submitted_bytes", {{"instance_group", "multi-reclaim"}}).Get());
}

TEST_F(KvMetaManagerTest, PhysicalDeleteFailureIsDistinctFromLogicalReclaimProgress) {
    CreateGroup("physical-failure", "physical-instance", 100, 0.1);
    Commit("physical-instance", "object", 30);
    pace_backend_->delete_result = EC_IO_ERROR;
    cache_manager_->cache_reclaimer()->SetSleepIntervalMs(&context_, 10);
    ASSERT_TRUE(manager_->ResumeMaintenance());
    ASSERT_TRUE(WaitUntil([&]() { return pace_backend_->delete_calls() > 0; }, std::chrono::seconds(3)));
    ASSERT_TRUE(
        WaitUntil([&]() { return Indexer("physical-instance")->GetStorageUsage() == 0; }, std::chrono::seconds(2)));
    ASSERT_TRUE(WaitUntil(
        [&]() {
            return metrics_registry_
                       ->GetCounter(
                           "kv_meta.reclaim.stage_count",
                           {{"instance_group", "physical-failure"}, {"stage", "delete_complete"}, {"status", "error"}})
                       .Get() == 1;
        },
        std::chrono::seconds(2)));
    const auto [ec, values] = manager_->Get(&context_, "physical-instance", {"object"});
    EXPECT_EQ(EC_OK, ec);
    ASSERT_EQ(1u, values.size());
    EXPECT_FALSE(values[0].found);
    manager_->DoCleanup();
    EXPECT_EQ(0u, Indexer("physical-instance")->GetStorageUsage());
    const auto count = [&](const std::string &stage, const std::string &status) {
        return metrics_registry_
            ->GetCounter("kv_meta.reclaim.stage_count",
                         {{"instance_group", "physical-failure"}, {"stage", stage}, {"status", status}})
            .Get();
    };
    EXPECT_EQ(1u, count("delete_submit", "success"));
    EXPECT_EQ(1u, count("delete_complete", "error"));
}

TEST_F(KvMetaManagerTest, DemotionDuringMultiInstanceGraceRetainsAllAllocations) {
    CreateGroup("multi-cancel", "cancel-a", 100, 0.1, 30000);
    ASSERT_EQ(EC_OK, manager_->RegisterInstance(&context_, "multi-cancel", "cancel-b", "test").first);
    Commit("cancel-a", "object", 45);
    Commit("cancel-b", "object", 45);
    cache_manager_->cache_reclaimer()->SetSleepIntervalMs(&context_, 10);
    ASSERT_TRUE(manager_->ResumeMaintenance());
    ASSERT_TRUE(WaitUntil(
        [&]() {
            auto [a_ec, a] = manager_->Get(&context_, "cancel-a", {"object"});
            auto [b_ec, b] = manager_->Get(&context_, "cancel-b", {"object"});
            return a_ec == EC_OK && b_ec == EC_OK && !a[0].found && !b[0].found;
        },
        std::chrono::seconds(3)));
    manager_->DoCleanup();
    EXPECT_EQ(0u, pace_backend_->delete_calls());
    EXPECT_EQ(0u, pace_backend_->delete_count());
    EXPECT_EQ(45u, Indexer("cancel-a")->GetStorageUsage());
    EXPECT_EQ(45u, Indexer("cancel-b")->GetStorageUsage());
}

TEST_F(KvMetaManagerTest, ExpiredSessionRetriesCleanupWithoutReleasingAllocation) {
    auto backend = std::make_unique<RetryDeleteBackend>();
    ASSERT_EQ(EC_OK, backend->Init("expiry-retry", std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, backend->Open());
    auto *retry_backend = backend.get();
    Indexer(kDefaultInstance)->backend_manager_->persistent_backend_ = std::move(backend);
    auto start = Start(kDefaultInstance, {"expires"}, {29}, 1);
    ASSERT_FALSE(start.write_session_id.empty());
    ASSERT_TRUE(WaitUntil(
        [&]() {
            LocationsPerKey locations;
            const auto result = Indexer(kDefaultInstance)
                                    ->GetLocations(&context_,
                                                   {KvMetaManager::InternalKey("expires")},
                                                   {{KvMetaManager::StableLocationId("expires")}},
                                                   locations);
            return result.per_location_error_codes.size() == 1 && result.per_location_error_codes[0].size() == 1 &&
                   result.per_location_error_codes[0][0] == EC_NOENT;
        },
        std::chrono::seconds(5)));
    EXPECT_EQ(EC_NOENT, manager_->FinishWrite(&context_, kDefaultInstance, start.write_session_id, {true}));
    EXPECT_GE(retry_backend->delete_attempts.load(), 2);
    EXPECT_EQ(0u, Indexer(kDefaultInstance)->GetStorageUsage());
    // The SDK timeout is advisory; the old writer may still hold its address.
    EXPECT_EQ(0u, pace_backend_->delete_count());
}

TEST_F(KvMetaManagerTest, PartialReclaimExceptionDoesNotDelayOtherSessionsOrDeleteRefills) {
    pace_backend_->allow_expired_reclaim = true;
    pace_backend_->throw_on_first_reclaim = true;
    const auto batch = Start(kDefaultInstance, {"replace", "second"}, {29, 29}, 1);
    const auto other = Start(kDefaultInstance, {"other"}, {29}, 1);
    ASSERT_EQ(2u, batch.locations.size());
    ASSERT_EQ(1u, other.locations.size());
    ASSERT_TRUE(WaitForReclaims(1));
    Commit(kDefaultInstance, "replace", 29);
    ASSERT_TRUE(WaitForReclaims(3));
    const auto [ec, hit] = manager_->Get(&context_, kDefaultInstance, {"replace", "second", "other"});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(3u, hit.size());
    ASSERT_TRUE(hit[0].found);
    EXPECT_NE(batch.locations[0].specs.front().second, hit[0].location.specs.front().second);
    EXPECT_FALSE(hit[1].found);
    EXPECT_FALSE(hit[2].found);
    EXPECT_EQ(29u, Indexer(kDefaultInstance)->GetStorageUsage());
    manager_->CancelMaintenance();
    std::lock_guard<std::mutex> lock(pace_backend_->reclaim_mutex);
    const auto &calls = pace_backend_->reclaimed;
    ASSERT_EQ(3u, calls.size());
    ASSERT_EQ(1u, calls[1].size());
    EXPECT_EQ(other.locations[0].specs.front().second, calls[1][0].ToUriString());
    for (const auto i : {0, 2}) {
        ASSERT_EQ(2u, calls[i].size());
        EXPECT_EQ(batch.locations[0].specs.front().second, calls[i][0].ToUriString());
        EXPECT_EQ(batch.locations[1].specs.front().second, calls[i][1].ToUriString());
    }
    EXPECT_EQ(0u, pace_backend_->delete_count());
}

TEST_F(KvMetaManagerTest, ExpiredWritesRetryOnlyBusyAllocationsAfterSameKeyRefill) {
    pace_backend_->allow_expired_reclaim = true;
    const auto start = Start(kDefaultInstance, {"one", "two"}, {31, 31}, 1);
    ASSERT_EQ(2u, start.locations.size());
    ASSERT_TRUE(WaitForReclaims(1));
    Commit(kDefaultInstance, "two", 31);
    EXPECT_EQ(EC_NOENT, manager_->FinishWrite(&context_, kDefaultInstance, start.write_session_id, {true, true}));
    ASSERT_TRUE(WaitForReclaims(2));
    const auto [ec, hit] = manager_->Get(&context_, kDefaultInstance, {"one", "two"});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(2u, hit.size());
    EXPECT_FALSE(hit[0].found);
    ASSERT_TRUE(hit[1].found);
    EXPECT_NE(start.locations[1].specs.front().second, hit[1].location.specs.front().second);
    EXPECT_EQ(31u, Indexer(kDefaultInstance)->GetStorageUsage());
    EXPECT_EQ(0u, pace_backend_->delete_count());
    std::lock_guard<std::mutex> lock(pace_backend_->reclaim_mutex);
    const auto &calls = pace_backend_->reclaimed;
    ASSERT_EQ(2u, calls.size());
    ASSERT_EQ(2u, calls[0].size());
    ASSERT_EQ(1u, calls[1].size());
    EXPECT_EQ(start.locations[0].specs.front().second, calls[0][0].ToUriString());
    EXPECT_EQ(start.locations[1].specs.front().second, calls[0][1].ToUriString());
    EXPECT_EQ(calls[0][1].ToUriString(), calls[1][0].ToUriString());
}

TEST_F(KvMetaManagerTest, ExpiryNeverDispatchesToAReplacementBackendWithTheSameName) {
    pace_backend_->allow_expired_reclaim = true;
    auto start = Start(kDefaultInstance, {"expires"}, {29}, 1);
    ASSERT_FALSE(start.write_session_id.empty());
    auto replacement = std::make_shared<TestPaceBackend>(metrics_registry_);
    ASSERT_EQ(EC_OK, replacement->Open(pace_backend_->GetStorageConfig(), context_.trace_id()));
    replacement->allow_expired_reclaim = true;
    auto storage = registry_manager_->data_storage_manager();
    {
        std::unique_lock<std::shared_mutex> lock(storage->rw_lock_);
        storage->storage_map_[kStorageName] = replacement;
    }
    ASSERT_TRUE(WaitUntil(
        [&]() {
            auto [ec, result] = manager_->StartWrite(&context_, kDefaultInstance, {"expires"}, {29}, 30);
            if (ec != EC_OK) {
                return false;
            }
            return manager_->FinishWrite(&context_, kDefaultInstance, result.write_session_id, {true}) == EC_OK;
        },
        std::chrono::seconds(5)));
    manager_->CancelMaintenance();
    EXPECT_TRUE(replacement->reclaimed.empty());
    EXPECT_TRUE(pace_backend_->reclaimed.empty());
    EXPECT_EQ(0u, replacement->delete_count());
    EXPECT_EQ(0u, pace_backend_->delete_count());
}

TEST_F(KvMetaManagerTest, ExpiredWriteWithoutConfirmedMetadataRemovalIsNeverFreed) {
    auto backend = std::make_unique<FailingSyncBackend>();
    ASSERT_EQ(EC_OK, backend->Init("expiry-sync", std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, backend->Open());
    auto *sync = backend.get();
    Indexer(kDefaultInstance)->backend_manager_->persistent_backend_ = std::move(backend);
    pace_backend_->allow_expired_reclaim = true;
    auto start = Start(kDefaultInstance, {"expires"}, {29}, 1);
    ASSERT_FALSE(start.write_session_id.empty());
    const auto attempts = sync->attempts.load();
    ASSERT_TRUE(WaitUntil([&]() { return sync->attempts.load() > attempts; }, std::chrono::seconds(5)));
    manager_->CancelMaintenance();
    EXPECT_EQ(0u, pace_backend_->delete_count());
    std::lock_guard<std::mutex> lock(pace_backend_->reclaim_mutex);
    EXPECT_TRUE(pace_backend_->reclaimed.empty());
}

TEST_F(KvMetaManagerTest, CancelThenResumeRestartsExpiryAndReclamationWithoutCleanup) {
    CreateGroup("restart-group", "restart-instance", 100, 0.8);
    cache_manager_->cache_reclaimer()->SetSleepIntervalMs(&context_, 10);
    ASSERT_TRUE(manager_->ResumeMaintenance());
    ASSERT_TRUE(WaitUntil([&]() { return manager_->recovery_complete_.load(std::memory_order_acquire); },
                          std::chrono::seconds(3)));
    manager_->CancelMaintenance();
    ASSERT_TRUE(manager_->ResumeMaintenance());
    ASSERT_TRUE(WaitUntil([&]() { return manager_->recovery_complete_.load(std::memory_order_acquire); },
                          std::chrono::seconds(3)));
    auto expired = Start(kDefaultInstance, {"restart-expiry"}, {17}, 1);
    ASSERT_FALSE(expired.write_session_id.empty());
    // WRITING allocations do not count as committed usage, so usage == 0
    // cannot establish that the restarted expiry worker ran.
    ASSERT_TRUE(WaitUntil(
        [&]() {
            std::vector<bool> exists;
            const auto ecs = Indexer(kDefaultInstance)
                                 ->backend_manager_->persistent_backend_->Exists(
                                     &context_, {KvMetaManager::InternalKey("restart-expiry")}, exists);
            return ecs == std::vector<ErrorCode>{EC_OK} && exists == std::vector<bool>{false};
        },
        std::chrono::seconds(4)));
    EXPECT_EQ(EC_NOENT, manager_->FinishWrite(&context_, kDefaultInstance, expired.write_session_id, {true}));
    const auto before = pace_backend_->delete_count();
    Commit("restart-instance", "reclaim-after-restart", 90);
    EXPECT_TRUE(WaitUntil([&]() { return pace_backend_->delete_count() > before; }, std::chrono::seconds(3)));
    EXPECT_TRUE(
        WaitUntil([&]() { return Indexer("restart-instance")->GetStorageUsage() == 0; }, std::chrono::seconds(2)));
}

TEST_F(KvMetaManagerTest, DelayedLocalHitCannotReturnDeletedLocation) { CheckDelayedLocalHit(false); }

TEST_F(KvMetaManagerTest, DelayedLocalHitCannotReturnReplacementGeneration) { CheckDelayedLocalHit(true); }

TEST_F(KvMetaManagerTest, LocalHitsDoNotUpsertMetadata) {
    auto backend = std::make_unique<HookLocalBackend>();
    ASSERT_EQ(EC_OK, backend->Init("local-hit", std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, backend->Open());
    auto *local = backend.get();
    Indexer(kDefaultInstance)->backend_manager_->persistent_backend_ = std::move(backend);
    Commit(kDefaultInstance, "object", 17);
    local->upsert_calls = 0;
    for (int i = 0; i < 10; ++i) {
        const auto [ec, values] = manager_->Get(&context_, kDefaultInstance, {"object"});
        ASSERT_EQ(EC_OK, ec);
        ASSERT_EQ(1u, values.size());
        EXPECT_TRUE(values[0].found);
    }
    EXPECT_EQ(0, local->upsert_calls.load());
}

TEST_F(KvMetaManagerTest, CachedHitsDoNotUpsertPersistentMetadata) {
    auto persistent = std::make_unique<HookLocalBackend>();
    auto cached = std::make_unique<HookLocalBackend>();
    for (auto *backend : {persistent.get(), cached.get()}) {
        ASSERT_EQ(EC_OK, backend->Init("cached-hit", std::make_shared<MetaStorageBackendConfig>()));
        ASSERT_EQ(EC_OK, backend->Open());
    }
    auto *persistent_ptr = persistent.get();
    auto *cached_ptr = cached.get();
    auto &backends = Indexer(kDefaultInstance)->backend_manager_;
    backends->persistent_backend_ = std::move(persistent);
    backends->cache_backend_ = std::move(cached);
    backends->recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);
    Commit(kDefaultInstance, "object", 17);
    persistent_ptr->upsert_calls = cached_ptr->upsert_calls = 0;
    const auto [ec, values] = manager_->Get(&context_, kDefaultInstance, {"object"});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(1u, values.size());
    EXPECT_TRUE(values[0].found);
    EXPECT_EQ(0, persistent_ptr->upsert_calls.load());
    EXPECT_EQ(0, cached_ptr->upsert_calls.load());
}

TEST_F(KvMetaManagerTest, RecoveringHotCacheFillsMissingCommittedKeyOnRead) {
    Commit(kDefaultInstance, "object", 17);
    auto cached = std::make_unique<MetaLocalBackend>();
    ASSERT_EQ(EC_OK, cached->Init("recover-hot-miss", std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, cached->Open());
    auto &backends = Indexer(kDefaultInstance)->backend_manager_;
    backends->cache_backend_ = std::move(cached);
    backends->recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover);
    const auto [ec, values] = manager_->Get(&context_, kDefaultInstance, {"object"});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(1u, values.size());
    EXPECT_TRUE(values[0].found);
    EXPECT_EQ(17u, values[0].location.value_size);
    LocationIdsPerKey ids;
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK},
              backends->cache_backend_->GetLocationIds(&context_, {KvMetaManager::InternalKey("object")}, ids));
    ASSERT_EQ(1u, ids.size());
    EXPECT_EQ(1u, ids[0].size());
}

TEST_F(KvMetaManagerTest, RecoveringHotCacheAllowsGcOfPersistentOnlyKey) {
    constexpr const char *name = "recover-hot-gc";
    CreateGroup(name, name, 100, 0.5);
    Commit(name, "gc-only", 80);
    // Index pressure below the stop watermark must not hide persistent-only keys from storage reclaim.
    const auto budget = registry_manager_->GetInstanceGroupConfig(name)->cache_budget();
    ASSERT_TRUE(budget);
    auto policy = budget->Sizing();
    policy.enable_index_watermarks = true;
    policy.index_reclaim_ratio = 0.00001;
    budget->Update(policy);
    ASSERT_TRUE(budget->ShouldReclaim());
    ASSERT_FALSE(budget->WriteStopped());
    auto cached = std::make_unique<MetaLocalBackend>();
    ASSERT_EQ(EC_OK, cached->Init("recover-hot-gc-cache", std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, cached->Open());
    auto &backends = Indexer(name)->backend_manager_;
    backends->cache_budget_ = std::make_shared<MetaCacheBudget>(budget);
    backends->cache_backend_ = std::move(cached);
    backends->recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover);
    cache_manager_->cache_reclaimer()->SetSleepIntervalMs(&context_, 10);
    ASSERT_EQ(EC_OK, cache_manager_->cache_reclaimer()->SetSamplingSize(&context_, 32));
    ASSERT_TRUE(manager_->ResumeMaintenance());
    ASSERT_TRUE(WaitUntil([&]() { return Indexer(name)->GetStorageUsage() == 0; }, std::chrono::seconds(3)));
    const auto [ec, values] = manager_->Get(&context_, name, {"gc-only"});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(1u, values.size());
    EXPECT_FALSE(values[0].found);
}

TEST_F(KvMetaManagerTest, RecoveryCountsDuplicateKeysAcrossPagesOnlyOnce) {
    auto backend = std::make_unique<ScriptedScanBackend>();
    ASSERT_EQ(EC_OK, backend->Init("duplicate-scan", std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, backend->Open());
    auto *scan = backend.get();
    Indexer(kDefaultInstance)->backend_manager_->persistent_backend_ = std::move(backend);
    Commit(kDefaultInstance, "first", 17);
    Commit(kDefaultInstance, "second", 23);
    scan->pages = {{KvMetaManager::InternalKey("first")},
                   {KvMetaManager::InternalKey("first"), KvMetaManager::InternalKey("second")}};
    Indexer(kDefaultInstance)->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, 999);
    EXPECT_EQ(EC_OK, manager_->DoRecover());
    EXPECT_EQ(2, scan->scan_calls);
    EXPECT_EQ(40u, Indexer(kDefaultInstance)->GetStorageUsage());
    const auto [ec, values] = manager_->Get(&context_, kDefaultInstance, {"first", "second"});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(2u, values.size());
    EXPECT_TRUE(values[0].found);
    EXPECT_TRUE(values[1].found);
}

TEST_F(KvMetaManagerTest, RecoveryContinuesAfterAListedKeyDisappears) {
    auto backend = std::make_unique<ScriptedScanBackend>();
    ASSERT_EQ(EC_OK, backend->Init("vanished-scan", std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, backend->Open());
    auto *scan = backend.get();
    Indexer(kDefaultInstance)->backend_manager_->persistent_backend_ = std::move(backend);
    Commit(kDefaultInstance, "gone", 17);
    Commit(kDefaultInstance, "live", 23);
    scan->pages = {{KvMetaManager::InternalKey("gone")}, {KvMetaManager::InternalKey("live")}};
    scan->before_locations = [&](std::size_t page) {
        if (page == 0) {
            scan->MetaLocalBackend::Delete(&context_, {KvMetaManager::InternalKey("gone")});
        }
    };
    Indexer(kDefaultInstance)->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, 999);
    EXPECT_EQ(EC_OK, manager_->DoRecover());
    EXPECT_EQ(2, scan->scan_calls);
    EXPECT_EQ(23u, Indexer(kDefaultInstance)->GetStorageUsage());
    EXPECT_TRUE(manager_->recovery_complete_.load());
    const auto [ec, values] = manager_->Get(&context_, kDefaultInstance, {"gone", "live"});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(2u, values.size());
    EXPECT_FALSE(values[0].found);
    EXPECT_TRUE(values[1].found);
}

TEST_F(KvMetaManagerTest, IncompleteRecoveryScanCannotPublishUsageOrReadiness) {
    auto backend = std::make_unique<ScriptedScanBackend>();
    ASSERT_EQ(EC_OK, backend->Init("failed-scan", std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, backend->Open());
    auto *scan = backend.get();
    Indexer(kDefaultInstance)->backend_manager_->persistent_backend_ = std::move(backend);
    Commit(kDefaultInstance, "object", 17);
    scan->pages = {{KvMetaManager::InternalKey("object")}, {}};
    scan->failing_page = 1;
    Indexer(kDefaultInstance)->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, 999);
    EXPECT_EQ(EC_NOENT, manager_->DoRecover());
    EXPECT_EQ(2, scan->scan_calls);
    EXPECT_EQ(999u, Indexer(kDefaultInstance)->GetStorageUsage());
    EXPECT_FALSE(manager_->recovery_complete_.load());
    EXPECT_EQ(EC_CONFIG_ERROR, manager_->Get(&context_, kDefaultInstance, {"object"}).first);
}

TEST_F(KvMetaManagerTest, RecoveryDropsIncompleteWritesAndRebuildsUsage) {
    Commit(kDefaultInstance, "committed", 31);
    auto incomplete = Start(kDefaultInstance, {"incomplete"}, {47});
    ASSERT_FALSE(incomplete.write_session_id.empty());
    Indexer(kDefaultInstance)->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, 999);

    manager_->DoCleanup();
    ASSERT_TRUE(manager_->ResumeMaintenance());
    ASSERT_TRUE(WaitUntil([&]() { return manager_->recovery_complete_.load(std::memory_order_acquire); },
                          std::chrono::seconds(3)));
    EXPECT_EQ(31u, Indexer(kDefaultInstance)->GetStorageUsage());

    auto [ec, values] = manager_->Get(&context_, kDefaultInstance, {"committed", "incomplete"});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(2u, values.size());
    EXPECT_TRUE(values[0].found);
    EXPECT_FALSE(values[1].found);
    EXPECT_EQ(0u, pace_backend_->delete_count());

    auto replacement = Start(kDefaultInstance, {"incomplete"}, {47});
    ASSERT_EQ(1u, replacement.locations.size());
    EXPECT_NE(incomplete.locations[0].specs, replacement.locations[0].specs);
    EXPECT_EQ(EC_NOENT, manager_->FinishWrite(&context_, kDefaultInstance, incomplete.write_session_id, {false}));
    EXPECT_EQ(0u, pace_backend_->delete_count());
    EXPECT_EQ(EC_OK, manager_->FinishWrite(&context_, kDefaultInstance, replacement.write_session_id, {true}));
}

TEST_F(KvMetaManagerTest, RecoveryWaitsForTheCompleteRegistry) {
    Commit(kDefaultInstance, "committed", 31);
    Indexer(kDefaultInstance)->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, 999);
    registry_manager_->recover_complete_.store(false);

    EXPECT_EQ(EC_CONFIG_ERROR, manager_->DoRecover());
    EXPECT_EQ(999u, Indexer(kDefaultInstance)->GetStorageUsage());
    EXPECT_EQ(EC_CONFIG_ERROR, manager_->Get(&context_, kDefaultInstance, {"committed"}).first);

    registry_manager_->recover_complete_.store(true);
    EXPECT_EQ(EC_OK, manager_->DoRecover());
    EXPECT_EQ(31u, Indexer(kDefaultInstance)->GetStorageUsage());
    EXPECT_EQ(EC_OK, manager_->Get(&context_, kDefaultInstance, {"committed"}).first);
}

TEST_F(KvMetaManagerTest, FailedDeleteConfirmationNeverReleasesTheAllocation) {
    auto backend = std::make_unique<FailingSyncBackend>();
    ASSERT_EQ(EC_OK, backend->Init("delete-failure", std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_OK, backend->Open());
    Indexer(kDefaultInstance)->backend_manager_->persistent_backend_ = std::move(backend);
    Commit(kDefaultInstance, "object", 31);

    EXPECT_EQ(EC_ERROR, manager_->Remove(&context_, kDefaultInstance, {"object"}));
    EXPECT_EQ(0u, pace_backend_->delete_count());
    EXPECT_EQ(0u, Indexer(kDefaultInstance)->GetStorageUsage());
    auto [ec, values] = manager_->Get(&context_, kDefaultInstance, {"object"});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(1u, values.size());
    EXPECT_FALSE(values[0].found);
}

TEST_F(KvMetaManagerTest, CancelInterruptsRemoveGraceWithoutReleasingReadersMemory) {
    CreateGroup("cancel-remove", "cancel-remove-instance", 100, 0.8, 30000);
    Commit("cancel-remove-instance", "object", 31);
    auto removed = std::async(std::launch::async, [&]() {
        RequestContext context("cancel_remove");
        return manager_->Remove(&context, "cancel-remove-instance", {"object"});
    });
    ASSERT_TRUE(WaitUntil([&]() { return Indexer("cancel-remove-instance")->GetStorageUsage() == 0; },
                          std::chrono::seconds(2)));

    manager_->CancelMaintenance();
    ASSERT_EQ(std::future_status::ready, removed.wait_for(std::chrono::seconds(2)));
    EXPECT_EQ(EC_ERROR, removed.get());
    EXPECT_EQ(0u, pace_backend_->delete_count());
}

TEST_F(KvMetaManagerTest, CancelInterruptsReclaimerGrace) {
    CreateGroup("cancel-reclaim", "cancel-reclaim-instance", 100, 0.8, 30000);
    Commit("cancel-reclaim-instance", "object", 90);
    cache_manager_->cache_reclaimer()->SetSleepIntervalMs(&context_, 10);
    ASSERT_TRUE(manager_->ResumeMaintenance());
    ASSERT_TRUE(WaitUntil(
        [&]() {
            auto [ec, values] = manager_->Get(&context_, "cancel-reclaim-instance", {"object"});
            return ec == EC_OK && !values[0].found;
        },
        std::chrono::seconds(2)));
    EXPECT_EQ(EC_EXIST, manager_->StartWrite(&context_, "cancel-reclaim-instance", {"object"}, {90}, 30).first);

    auto stopped = std::async(std::launch::async, [&]() { manager_->DoCleanup(); });
    ASSERT_EQ(std::future_status::ready, stopped.wait_for(std::chrono::seconds(2)));
    stopped.get();
    EXPECT_EQ(0u, pace_backend_->delete_count());
}

TEST_F(KvMetaManagerTest, RecoveryUnblocksAKeyLeftDeletingWithoutReleasingItsOldAddress) {
    const std::string instance = "recover-deleting-instance";
    CreateGroup("recover-deleting", instance, 100, 0.8, 30000);
    const auto original = Start(instance, {"object"}, {90});
    ASSERT_EQ(1u, original.locations.size());
    ASSERT_EQ(EC_OK, manager_->FinishWrite(&context_, instance, original.write_session_id, {true}));
    cache_manager_->cache_reclaimer()->SetSleepIntervalMs(&context_, 10);
    ASSERT_TRUE(manager_->ResumeMaintenance());
    ASSERT_TRUE(WaitUntil(
        [&]() {
            const auto [ec, objects] = manager_->Get(&context_, instance, {"object"});
            return ec == EC_OK && objects.size() == 1 && !objects[0].found;
        },
        std::chrono::seconds(2)));
    ASSERT_EQ(EC_EXIST, manager_->StartWrite(&context_, instance, {"object"}, {90}, 30).first);
    manager_->DoCleanup();

    ASSERT_TRUE(manager_->ResumeMaintenance());
    ASSERT_TRUE(WaitUntil([&]() { return manager_->recovery_complete_.load(std::memory_order_acquire); },
                          std::chrono::seconds(3)));
    EXPECT_EQ(0u, Indexer(instance)->GetStorageUsage());
    EXPECT_EQ(0u, pace_backend_->delete_count());

    const auto replacement = Start(instance, {"object"}, {90});
    ASSERT_EQ(1u, replacement.locations.size());
    EXPECT_NE(original.locations[0].specs, replacement.locations[0].specs);
}

TEST_F(KvMetaManagerTest, RejectsMalformedRequestsWithoutMutation) {
    EXPECT_EQ(EC_BADARGS, manager_->StartWrite(&context_, kDefaultInstance, {}, {}, 30).first);
    EXPECT_EQ(EC_DUPLICATE_ENTITY, manager_->StartWrite(&context_, kDefaultInstance, {"dup", "dup"}, {1, 1}, 30).first);
    EXPECT_EQ(EC_BADARGS, manager_->StartWrite(&context_, kDefaultInstance, {"key"}, {}, 30).first);
    EXPECT_EQ(EC_OUT_OF_LIMIT, manager_->StartWrite(&context_, kDefaultInstance, {"key"}, {0}, 30).first);
    EXPECT_EQ(EC_BADARGS, manager_->StartWrite(&context_, kDefaultInstance, {"key"}, {1}, 0).first);
    EXPECT_EQ(0u, Indexer(kDefaultInstance)->GetStorageUsage());
}

TEST_F(KvMetaManagerTest, RejectsAReclaimThresholdWithoutHeadroom) {
    const auto [group_ec, group] = registry_manager_->GetInstanceGroup(&context_, "default");
    ASSERT_EQ(EC_OK, group_ec);
    ASSERT_TRUE(group && group->cache_config() && group->cache_config()->reclaim_strategy());

    auto cache_config = std::make_shared<CacheConfig>();
    ASSERT_TRUE(cache_config->FromJsonString(group->cache_config()->ToJsonString()));
    auto strategy = std::make_shared<CacheReclaimStrategy>(*cache_config->reclaim_strategy());
    TriggerStrategy trigger = strategy->trigger_strategy();
    trigger.set_used_percentage(1.0);
    strategy->set_trigger_strategy(trigger);
    cache_config->set_reclaim_strategy(strategy);
    InstanceGroup updated(*group);
    updated.set_cache_config(cache_config);
    updated.set_version(group->version() + 1);
    ASSERT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(&context_, updated, group->version()));

    EXPECT_EQ(EC_CONFIG_ERROR, manager_->StartWrite(&context_, kDefaultInstance, {"no-headroom"}, {1}, 30).first);
}

#ifdef KVCM_REAL_REDIS_TEST
// Dedicated Redis endpoint; unique per-test namespaces, never FLUSHDB.
class HookRedisBackend : public MetaRedisBackend {
public:
    std::vector<std::vector<ErrorCode>> GetLocations(RequestContext *context,
                                                     const KeyTypeVec &keys,
                                                     const LocationIdsPerKey &ids,
                                                     LocationsPerKey &out) noexcept override {
        auto result = MetaRedisBackend::GetLocations(context, keys, ids, out);
        auto hook = std::move(after_read);
        after_read = nullptr;
        if (hook) {
            hook();
        }
        return result;
    }
    std::vector<ErrorCode> Upsert(RequestContext *context,
                                  const KeyTypeVec &keys,
                                  const CacheLocationMapVector &locations,
                                  const PropertyMapVector &properties) noexcept override {
        if (fail_upsert) {
            return std::vector<ErrorCode>(keys.size(), EC_IO_ERROR);
        }
        return MetaRedisBackend::Upsert(context, keys, locations, properties);
    }
    ErrorCode RandomSample(RequestContext *context, int64_t count, KeyTypeVec &out) noexcept override {
        if (!fixed_sample.empty()) {
            // The ordering regression controls candidate coverage, while all
            // location/property reads and writes still use the real Redis.
            out = fixed_sample;
            return EC_OK;
        }
        return MetaRedisBackend::RandomSample(context, count, out);
    }
    std::function<void()> after_read;
    KeyTypeVec fixed_sample;
    bool fail_upsert = false;
};

class KvMetaManagerRedisTest : public KvMetaManagerTest {
protected:
    void SetUp() override {
        KvMetaManagerTest::SetUp();
        if (::testing::Test::HasFatalFailure()) {
            return;
        }
        const char *override_uri = std::getenv("KVCM_TEST_KVMETA_REDIS_URI");
        const std::string uri = override_uri && override_uri[0]
                                    ? override_uri
                                    : redis_test::Uri("test_user:test_password", redis_test::kKvMetaManagerDb);
        auto config = std::make_shared<MetaStorageBackendConfig>();
        config->SetStorageType(META_REDIS_BACKEND_TYPE_STR);
        config->SetStorageUri(uri);
        auto backend = std::make_unique<HookRedisBackend>();
        const std::string name = "kvmeta-lru-test-" + std::to_string(TimestampUtil::GetCurrentTimeUs()) + "-" +
                                 ::testing::UnitTest::GetInstance()->current_test_info()->name();
        ASSERT_EQ(EC_OK, backend->Init(name, config));
        ASSERT_EQ(EC_OK, backend->Open());
        redis_ = backend.get();
        ASSERT_EQ(nullptr, Indexer(kDefaultInstance)->backend_manager_->cache_backend_);
        Indexer(kDefaultInstance)->backend_manager_->persistent_backend_ = std::move(backend);
    }
    std::int64_t Lru(const std::string &key) {
        PropertyMapVector properties;
        const auto ecs =
            redis_->GetProperties(&context_, {KvMetaManager::InternalKey(key)}, {PROPERTY_LRU_TIME}, properties);
        EXPECT_EQ(1u, ecs.size());
        EXPECT_EQ(1u, properties.size());
        if (properties.size() != 1 || properties[0].count(PROPERTY_LRU_TIME) == 0) {
            return -1;
        }
        return std::stoll(properties[0].at(PROPERTY_LRU_TIME));
    }
    void SetLru(const std::string &key, std::int64_t value) {
        ASSERT_EQ(
            std::vector<ErrorCode>{EC_OK},
            redis_->Upsert(
                &context_, {KvMetaManager::InternalKey(key)}, {{}}, {{{PROPERTY_LRU_TIME, std::to_string(value)}}}));
    }
    void ExpectAbsent(const std::string &key) {
        std::vector<bool> exists;
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, redis_->Exists(&context_, {KvMetaManager::InternalKey(key)}, exists));
        EXPECT_EQ(std::vector<bool>{false}, exists);
    }
    HookRedisBackend *redis_ = nullptr;
};

TEST_F(KvMetaManagerRedisTest, RecoveryRemovesPersistedDeletingMetadata) {
    const std::string key = "interrupted-delete";
    const auto original = Start(kDefaultInstance, {key}, {41});
    ASSERT_EQ(1u, original.locations.size());
    ASSERT_EQ(EC_OK, manager_->FinishWrite(&context_, kDefaultInstance, original.write_session_id, {true}));
    Commit(kDefaultInstance, "kept", 32);
    auto indexer = Indexer(kDefaultInstance);
    const KeyVector keys{KvMetaManager::InternalKey(key)};
    const LocationIdsPerKey ids{{KvMetaManager::StableLocationId(key)}};
    auto mark_deleting = [](const std::vector<ErrorCode> &codes,
                            const LocationIdVector &,
                            std::size_t,
                            CacheLocationVector &locations,
                            PropertyMap &) -> LocationModifierResult {
        if (codes != std::vector<ErrorCode>{EC_OK} || locations.size() != 1 || !locations[0]) {
            return {MA_FAIL, {EC_MISMATCH}};
        }
        auto deleting = std::make_shared<CacheLocation>(*locations[0]);
        deleting->set_status(CLS_DELETING);
        locations[0] = std::move(deleting);
        return {MA_OK, {EC_OK}};
    };
    ASSERT_EQ(EC_OK, indexer->ReadModifyWriteLocation(&context_, keys, ids, mark_deleting, true, true).ec);
    ASSERT_TRUE(indexer->Sync(keys));

    manager_->DoCleanup();
    ASSERT_TRUE(manager_->ResumeMaintenance());
    ASSERT_TRUE(WaitUntil([&]() { return manager_->recovery_complete_.load(std::memory_order_acquire); },
                          std::chrono::seconds(3)));
    ExpectAbsent(key);
    EXPECT_EQ(32u, indexer->GetStorageUsage());
    EXPECT_EQ(0u, pace_backend_->delete_count());

    const auto replacement = Start(kDefaultInstance, {key}, {41});
    ASSERT_EQ(1u, replacement.locations.size());
    EXPECT_NE(original.locations[0].specs, replacement.locations[0].specs);
    ASSERT_EQ(EC_OK, manager_->FinishWrite(&context_, kDefaultInstance, replacement.write_session_id, {true}));
    const auto [ec, objects] = manager_->Get(&context_, kDefaultInstance, {key, "kept"});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(2u, objects.size());
    EXPECT_TRUE(objects[0].found && objects[1].found);
    EXPECT_EQ(73u, indexer->GetStorageUsage());
    EXPECT_EQ(0u, pace_backend_->delete_count());
}

TEST_F(KvMetaManagerRedisTest, RemoveAndReregisterSameIdDoesNotExposeRedisObjectsOrSessions) {
    const std::string name = "kvmeta-retire-" + std::to_string(TimestampUtil::GetCurrentTimeUs());
    const char *override_uri = std::getenv("KVCM_TEST_KVMETA_REDIS_URI");
    const std::string uri = override_uri && override_uri[0]
                                ? override_uri
                                : redis_test::Uri("test_user:test_password", redis_test::kKvMetaManagerDb);
    const auto [default_ec, default_group] = registry_manager_->GetInstanceGroup(&context_, "default");
    ASSERT_EQ(EC_OK, default_ec);
    ASSERT_TRUE(default_group && default_group->cache_config());
    auto cache_config = std::make_shared<CacheConfig>();
    ASSERT_TRUE(cache_config->FromJsonString(default_group->cache_config()->ToJsonString()));
    auto meta_config = std::make_shared<MetaIndexerConfig>(*cache_config->meta_indexer_config());
    auto backend_config = std::make_shared<MetaStorageBackendConfig>();
    backend_config->SetStorageType(META_REDIS_BACKEND_TYPE_STR);
    backend_config->SetStorageUri(uri);
    meta_config->SetMetaStorageBackendConfig(backend_config);
    cache_config->set_meta_indexer_config(meta_config);
    InstanceGroup group(*default_group);
    group.set_name(name);
    group.set_global_quota_group_name(name + "-quota");
    group.set_storage_candidates({kStorageName});
    group.set_cache_config(cache_config);
    group.set_quota(InstanceGroupQuota(1000, {QuotaConfig(1000, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL)}));
    group.set_version(1);
    ASSERT_EQ(EC_OK, registry_manager_->CreateInstanceGroup(&context_, group));
    ASSERT_EQ(EC_OK, manager_->RegisterInstance(&context_, name, name, "emb-test").first);
    Commit(name, "old", 17);
    const auto old_session = Start(name, {"writing"}, {23});
    const auto internal_id = KvMetaManager::InternalInstanceId(name);
    ASSERT_EQ(EC_OK, cache_manager_->RemoveInstance(&context_, name, internal_id));
    ASSERT_EQ(EC_OK, manager_->RegisterInstance(&context_, name, name, "emb-test").first);
    const auto [ec, values] = manager_->Get(&context_, name, {"old", "writing"});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(2u, values.size());
    EXPECT_FALSE(values[0].found);
    EXPECT_FALSE(values[1].found);
    EXPECT_NE(EC_OK, manager_->FinishWrite(&context_, name, old_session.write_session_id, {true}));
    Commit(name, "old", 29);
    const auto [new_ec, new_values] = manager_->Get(&context_, name, {"old"});
    ASSERT_EQ(EC_OK, new_ec);
    ASSERT_EQ(1u, new_values.size());
    EXPECT_TRUE(new_values[0].found);
    EXPECT_EQ(29u, new_values[0].location.value_size);
    EXPECT_EQ(EC_OK, cache_manager_->RemoveInstance(&context_, name, internal_id));
}

TEST_F(KvMetaManagerRedisTest, CommitInitializesPersistentLruAndHitAdvancesIt) {
    const auto before_commit = TimestampUtil::GetCurrentTimeUs();
    Commit(kDefaultInstance, "object", 17);
    const auto committed = Lru("object");
    EXPECT_GE(committed, before_commit);
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    auto [ec, values] = manager_->Get(&context_, kDefaultInstance, {"object"});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(1u, values.size());
    EXPECT_TRUE(values[0].found);
    EXPECT_GT(Lru("object"), committed);
    EXPECT_EQ(17u, Indexer(kDefaultInstance)->GetStorageUsage());
}

TEST_F(KvMetaManagerRedisTest, MissWritingAndMaintenanceDoNotTouch) {
    auto writing = Start(kDefaultInstance, {"writing"}, {17});
    Commit(kDefaultInstance, "serving", 23);
    SetLru("serving", 123);
    auto [ec, values] = manager_->Get(&context_, kDefaultInstance, {"absent", "writing"});
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(2u, values.size());
    EXPECT_FALSE(values[0].found);
    EXPECT_FALSE(values[1].found);
    ExpectAbsent("absent");
    EXPECT_EQ(-1, Lru("writing"));
    LocationsPerKey locations;
    const auto read = Indexer(kDefaultInstance)
                          ->backend_manager_->GetLocationsForMaintenance(&context_,
                                                                         {KvMetaManager::InternalKey("serving")},
                                                                         {{KvMetaManager::StableLocationId("serving")}},
                                                                         locations);
    ASSERT_EQ((std::vector<std::vector<ErrorCode>>{{EC_OK}}), read);
    redis_->fixed_sample = {KvMetaManager::InternalKey("serving"), KvMetaManager::InternalKey("writing")};
    ReclaimCandidateVector candidates;
    ASSERT_EQ(EC_OK, Indexer(kDefaultInstance)->SamplePersistentReclaimCandidates(&context_, 32, candidates, true));
    ASSERT_FALSE(candidates.empty());
    EXPECT_EQ(123, Lru("serving"));
}

TEST_F(KvMetaManagerRedisTest, FailedBatchDoesNotTouchEarlierValidHit) {
    Commit(kDefaultInstance, "valid", 17);
    Commit(kDefaultInstance, "corrupt", 23);
    SetLru("valid", 123);
    LocationsPerKey locations;
    ASSERT_EQ((std::vector<std::vector<ErrorCode>>{{EC_OK}}),
              redis_->GetLocations(&context_,
                                   {KvMetaManager::InternalKey("corrupt")},
                                   {{KvMetaManager::StableLocationId("corrupt")}},
                                   locations));
    auto corrupt = std::make_shared<CacheLocation>(*locations[0][0]);
    corrupt->set_spec_size(2);
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
              redis_->Upsert(&context_,
                             {KvMetaManager::InternalKey("corrupt")},
                             {{{KvMetaManager::StableLocationId("corrupt"), corrupt}}},
                             {{}}));
    EXPECT_NE(EC_OK, manager_->Get(&context_, kDefaultInstance, {"valid", "corrupt"}).first);
    EXPECT_EQ(123, Lru("valid"));
}

TEST_F(KvMetaManagerRedisTest, DelayedHitCannotResurrectDeletedMetadata) {
    Commit(kDefaultInstance, "object", 17);
    std::promise<void> read_done, release;
    auto released = release.get_future();
    redis_->after_read = [&]() {
        read_done.set_value();
        released.wait();
    };
    auto reader = std::async(std::launch::async, [&]() {
        RequestContext context("redis_delayed_reader");
        return manager_->Get(&context, kDefaultInstance, {"object"});
    });
    read_done.get_future().wait();
    const auto remove_ec = manager_->Remove(&context_, kDefaultInstance, {"object"});
    release.set_value();
    const auto [ec, values] = reader.get();
    ASSERT_EQ(EC_OK, remove_ec);
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(1u, values.size());
    EXPECT_FALSE(values[0].found);
    EXPECT_TRUE(values[0].location.specs.empty());
    EXPECT_EQ(0u, values[0].location.value_size);
    ExpectAbsent("object");
    EXPECT_EQ(0u, Indexer(kDefaultInstance)->GetStorageUsage());
}

TEST_F(KvMetaManagerRedisTest, DelayedHitCannotTouchReplacementGeneration) {
    Commit(kDefaultInstance, "object", 17);
    std::promise<void> read_done, release;
    auto released = release.get_future();
    redis_->after_read = [&]() {
        read_done.set_value();
        released.wait();
    };
    auto reader = std::async(std::launch::async, [&]() {
        RequestContext context("redis_replaced_reader");
        return manager_->Get(&context, kDefaultInstance, {"object"});
    });
    read_done.get_future().wait();
    const auto remove_ec = manager_->Remove(&context_, kDefaultInstance, {"object"});
    Commit(kDefaultInstance, "object", 29);
    SetLru("object", 123);
    release.set_value();
    const auto [ec, values] = reader.get();
    ASSERT_EQ(EC_OK, remove_ec);
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(1u, values.size());
    EXPECT_FALSE(values[0].found);
    EXPECT_TRUE(values[0].location.specs.empty());
    EXPECT_EQ(0u, values[0].location.value_size);
    EXPECT_EQ(123, Lru("object"));
    EXPECT_EQ(29u, Indexer(kDefaultInstance)->GetStorageUsage());
}

TEST_F(KvMetaManagerRedisTest, AuxiliaryLruWriteFailurePreservesHit) {
    Commit(kDefaultInstance, "object", 17);
    SetLru("object", 123);
    redis_->fail_upsert = true;
    auto [ec, values] = manager_->Get(&context_, kDefaultInstance, {"object"});
    redis_->fail_upsert = false;
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(1u, values.size());
    EXPECT_TRUE(values[0].found);
    EXPECT_EQ(123, Lru("object"));
}

TEST_F(KvMetaManagerRedisTest, RealRedisReclaimerEvictsOldestUntouchedObject) {
    Commit(kDefaultInstance, "a", 30);
    Commit(kDefaultInstance, "b", 30);
    Commit(kDefaultInstance, "c", 30);
    SetLru("a", 100);
    SetLru("b", 200);
    SetLru("c", 300);
    redis_->fixed_sample = {
        KvMetaManager::InternalKey("a"), KvMetaManager::InternalKey("b"), KvMetaManager::InternalKey("c")};
    ASSERT_EQ(EC_OK, manager_->Get(&context_, kDefaultInstance, {"a"}).first);
    const auto [group_ec, group] = registry_manager_->GetInstanceGroup(&context_, "default");
    ASSERT_EQ(EC_OK, group_ec);
    InstanceGroup updated(*group);
    auto config = std::make_shared<CacheConfig>();
    ASSERT_TRUE(config->FromJsonString(group->cache_config()->ToJsonString()));
    auto strategy = std::make_shared<CacheReclaimStrategy>(*config->reclaim_strategy());
    TriggerStrategy trigger = strategy->trigger_strategy();
    trigger.set_used_percentage(0.8);
    strategy->set_trigger_strategy(trigger);
    strategy->set_reclaim_policy(ReclaimPolicy::POLICY_LRU);
    strategy->set_delay_before_delete_ms(0);
    config->set_reclaim_strategy(strategy);
    updated.set_cache_config(config);
    updated.set_quota(InstanceGroupQuota(80, {QuotaConfig(80, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL)}));
    updated.set_version(group->version() + 1);
    ASSERT_EQ(EC_OK, registry_manager_->UpdateInstanceGroup(&context_, updated, group->version()));
    cache_manager_->cache_reclaimer()->SetSleepIntervalMs(&context_, 10);
    ASSERT_EQ(EC_OK, cache_manager_->cache_reclaimer()->SetSamplingSize(&context_, 32));
    ASSERT_EQ(EC_OK, cache_manager_->cache_reclaimer()->SetBatchingSize(&context_, 8));
    ASSERT_TRUE(manager_->ResumeMaintenance());
    ASSERT_TRUE(
        WaitUntil([&]() { return Indexer(kDefaultInstance)->GetStorageUsage() == 60; }, std::chrono::seconds(3)));
    auto [ec, values] = manager_->Get(&context_, kDefaultInstance, {"a", "b", "c"});
    manager_->CancelMaintenance();
    ASSERT_EQ(EC_OK, ec);
    ASSERT_EQ(3u, values.size());
    EXPECT_TRUE(values[0].found);
    EXPECT_FALSE(values[1].found);
    EXPECT_TRUE(values[2].found);
    EXPECT_EQ(1u, pace_backend_->delete_count());
}
#endif

} // namespace kv_cache_manager
